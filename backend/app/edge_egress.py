"""Persistent IP / egress rotation pool for Microsoft Edge TTS.

Reads proxy URLs from ``EDGE_TTS_PROXIES`` (comma- or newline-separated,
supporting ``http://``, ``https://``, ``socks5://``, and optional ``label=url``
entries) or an explicit config list. Always includes ``direct`` (``proxy_url=None``)
as the final fallback.

State (``cooldown_until``, ``banned``, ``last_used``, ``last_error``,
``consecutive_failures``) is persisted atomically to ``edge_egress_state.json``
so restarts never immediately hammer a throttled or banned IP.
"""
from __future__ import annotations

import json
import logging
import os
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from backend.app.providers import get_storage_dir

logger = logging.getLogger(__name__)

EGRESS_STATE_FILENAME = 'edge_egress_state.json'
DIRECT_LABEL = 'direct'

COOLDOWN_403_429_SECONDS = 10 * 60      # 10 minutes
COOLDOWN_1006_REPEAT_SECONDS = 5 * 60   # 5 minutes
COOLDOWN_HARD_BLOCK_SECONDS = 6 * 3600  # 6 hours (banned)
COOLDOWN_TRANSIENT_SECONDS = 60         # 1 minute


@dataclass(frozen=True)
class EgressEntry:
    label: str
    proxy_url: str | None  # None = direct connection

    @property
    def is_direct(self) -> bool:
        return self.proxy_url is None


def _mask_proxy_url(url: str | None) -> str:
    """Hide embedded credentials if a proxy URL carries user:pass@host."""
    if not url:
        return 'direct'
    try:
        parsed = urlparse(url)
        if parsed.username or parsed.password:
            host = parsed.hostname or ''
            port = f':{parsed.port}' if parsed.port else ''
            return f'{parsed.scheme}://***@{host}{port}'
    except Exception:  # noqa: BLE001
        pass
    return url


def parse_egress_entries(raw: str | list[str] | None) -> list[EgressEntry]:
    """Parse EDGE_TTS_PROXIES string or list into EgressEntry items, always ending with direct."""
    tokens: list[str] = []
    if isinstance(raw, str):
        tokens = [tok.strip() for tok in re.split(r'[,\r\n]+', raw) if tok.strip()]
    elif isinstance(raw, list):
        tokens = [str(tok).strip() for tok in raw if str(tok).strip()]

    entries: list[EgressEntry] = []
    seen_urls: set[str] = set()
    for idx, token in enumerate(tokens, 1):
        if '=' in token and not token.startswith(('http://', 'https://', 'socks5://', 'socks4://')):
            label, url = token.split('=', 1)
            label = label.strip() or f'proxy-{idx}'
            url = url.strip()
        else:
            url = token
            label = f'proxy-{idx}'
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        entries.append(EgressEntry(label=label, proxy_url=url))

    # Direct is always included as the last fallback.
    entries.append(EgressEntry(label=DIRECT_LABEL, proxy_url=None))
    return entries


class EdgeEgressPool:
    """Thread-safe LRU egress pool with persistent per-IP cooldowns and bans."""

    def __init__(
        self,
        proxies: str | list[str] | None = None,
        *,
        state_path: Path | None = None,
        read_env: bool = True,
    ) -> None:
        self._lock = threading.Lock()
        self.state_path = state_path or (get_storage_dir('data') / EGRESS_STATE_FILENAME)
        self._read_env = read_env
        self._raw_env: str | None = None
        self._explicit_proxies: list[str] | None = None
        self._entries: list[EgressEntry] = []
        self._state: dict[str, dict[str, Any]] = {}
        self._load_state()
        if proxies is not None:
            self.configure(proxies)
        else:
            self._sync_from_env_locked()

    @staticmethod
    def _fresh_state() -> dict[str, Any]:
        return {
            'cooldown_until': 0.0,
            'banned': False,
            'last_used': 0.0,
            'last_error': '',
            'consecutive_failures': 0,
        }

    def _key_for(self, entry: EgressEntry) -> str:
        return entry.proxy_url if entry.proxy_url is not None else DIRECT_LABEL

    def _load_state(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        saved = raw.get('egresses')
        if isinstance(saved, dict):
            for key, item in saved.items():
                if not isinstance(item, dict):
                    continue
                self._state[str(key)] = {
                    'cooldown_until': float(item.get('cooldown_until') or 0.0),
                    'banned': bool(item.get('banned', False)),
                    'last_used': float(item.get('last_used') or 0.0),
                    'last_error': str(item.get('last_error') or ''),
                    'consecutive_failures': int(item.get('consecutive_failures') or 0),
                }

    def _save_state_locked(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {'egresses': self._state}
            tmp = self.state_path.with_name(f'{self.state_path.name}.tmp')
            tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.debug('[edge_egress] Could not persist egress state: %s', exc)

    def _sync_from_env_locked(self) -> None:
        if self._explicit_proxies is not None:
            return
        raw = os.environ.get('EDGE_TTS_PROXIES', '') if self._read_env else ''
        if raw != self._raw_env or not self._entries:
            self._raw_env = raw
            self._entries = parse_egress_entries(raw)
            for entry in self._entries:
                self._state.setdefault(self._key_for(entry), self._fresh_state())

    def configure(self, proxies: str | list[str]) -> None:
        with self._lock:
            self._explicit_proxies = (
                [proxies] if isinstance(proxies, str) else list(proxies)
            )
            self._entries = parse_egress_entries(proxies)
            for entry in self._entries:
                self._state.setdefault(self._key_for(entry), self._fresh_state())
            self._save_state_locked()

    def reset(self, *, clear_disk: bool = False) -> None:
        with self._lock:
            self._raw_env = None
            self._explicit_proxies = None
            self._entries = []
            self._state.clear()
            if clear_disk:
                try:
                    self.state_path.unlink(missing_ok=True)
                except OSError:
                    pass
            self._sync_from_env_locked()

    def entries(self) -> list[EgressEntry]:
        with self._lock:
            self._sync_from_env_locked()
            return list(self._entries)

    def has_proxies(self) -> bool:
        with self._lock:
            self._sync_from_env_locked()
            return any(not e.is_direct for e in self._entries)

    def proxy_count(self) -> int:
        with self._lock:
            self._sync_from_env_locked()
            return sum(1 for e in self._entries if not e.is_direct)

    def _refresh_entry_locked(self, st: dict[str, Any], now: float) -> None:
        until = float(st.get('cooldown_until') or 0.0)
        if until > 0.0 and now >= until:
            st['cooldown_until'] = 0.0
            st['banned'] = False
            st['last_error'] = ''

    def refresh(self, *, now: float | None = None) -> int:
        """Expire elapsed cooldowns/bans and return count of currently available egresses."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._sync_from_env_locked()
            available = 0
            for entry in self._entries:
                st = self._state.setdefault(self._key_for(entry), self._fresh_state())
                self._refresh_entry_locked(st, ts)
                if not st['banned'] and ts >= float(st.get('cooldown_until') or 0.0):
                    available += 1
            self._save_state_locked()
            return available

    def acquire(
        self,
        *,
        exclude: set[str] | None = None,
        now: float | None = None,
    ) -> EgressEntry | None:
        """Pick an available egress (not banned, cooldown expired), preferring LRU proxies then direct."""
        ts = time.time() if now is None else float(now)
        skip = exclude or set()
        with self._lock:
            self._sync_from_env_locked()
            candidates: list[tuple[int, float, int, EgressEntry]] = []
            for order, entry in enumerate(self._entries):
                key = self._key_for(entry)
                if entry.label in skip or key in skip:
                    continue
                st = self._state.setdefault(key, self._fresh_state())
                self._refresh_entry_locked(st, ts)
                if st['banned'] or ts < float(st.get('cooldown_until') or 0.0):
                    continue
                # Proxies first (0), direct last fallback (1); within each group, LRU then config order.
                candidates.append((1 if entry.is_direct else 0, float(st.get('last_used') or 0.0), order, entry))
            if not candidates:
                return None
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            chosen = candidates[0][3]
            self._state[self._key_for(chosen)]['last_used'] = ts
            self._save_state_locked()
            return chosen

    def release(self, egress: EgressEntry | str, *, now: float | None = None) -> None:
        """Mark egress healthy after a successful request and clear consecutive failures."""
        ts = time.time() if now is None else float(now)
        key = self._key_for(egress) if isinstance(egress, EgressEntry) else str(egress)
        with self._lock:
            st = self._state.setdefault(key, self._fresh_state())
            st['consecutive_failures'] = 0
            st['last_error'] = ''
            st['last_used'] = ts
            if ts >= float(st.get('cooldown_until') or 0.0):
                st['cooldown_until'] = 0.0
                st['banned'] = False
            self._save_state_locked()

    def mark_failed(
        self,
        egress: EgressEntry | str,
        reason: str,
        *,
        hard_block: bool = False,
        now: float | None = None,
    ) -> tuple[str, float]:
        """Apply cooldown/ban policy for `egress` and persist state.

        Policy:
        - hard_block / 403_after_skew / banned -> banned=True, 6h cooldown
        - 403 / 429 / rate_limited -> 10 min cooldown
        - 1006_repeat / 1006 -> 5 min cooldown
        - other -> 1 min cooldown
        """
        ts = time.time() if now is None else float(now)
        key = self._key_for(egress) if isinstance(egress, EgressEntry) else str(egress)
        label = egress.label if isinstance(egress, EgressEntry) else key
        norm = str(reason or '').strip().lower()
        with self._lock:
            st = self._state.setdefault(key, self._fresh_state())
            st['consecutive_failures'] = int(st.get('consecutive_failures') or 0) + 1
            st['last_error'] = norm or 'error'
            if hard_block or norm in ('hard_block', '403_after_skew', 'banned', 'ban'):
                st['banned'] = True
                cooldown_s = float(COOLDOWN_HARD_BLOCK_SECONDS)
                st['cooldown_until'] = ts + cooldown_s
                applied_state = 'banned'
            elif norm in ('403', '429', 'rate_limited', 'rate_limit'):
                cooldown_s = float(COOLDOWN_403_429_SECONDS)
                st['cooldown_until'] = ts + cooldown_s
                applied_state = 'cooldown'
            elif norm in ('1006_repeat', '1006', 'unreachable'):
                cooldown_s = float(COOLDOWN_1006_REPEAT_SECONDS)
                st['cooldown_until'] = ts + cooldown_s
                applied_state = 'cooldown'
            else:
                cooldown_s = float(COOLDOWN_TRANSIENT_SECONDS)
                st['cooldown_until'] = ts + cooldown_s
                applied_state = 'cooldown'
            logger.warning(
                '[edge_egress] egress=%s marked %s (reason=%s, failures=%d, cooldown=%.0fs)',
                label, applied_state, st['last_error'], st['consecutive_failures'], cooldown_s,
            )
            self._save_state_locked()
            return applied_state, cooldown_s

    def soonest_cooldown_remaining(self, *, now: float | None = None) -> float:
        """Seconds until the next cooling/banned egress becomes eligible (0.0 if one is ready)."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._sync_from_env_locked()
            waits: list[float] = []
            for entry in self._entries:
                st = self._state.setdefault(self._key_for(entry), self._fresh_state())
                self._refresh_entry_locked(st, ts)
                rem = max(0.0, float(st.get('cooldown_until') or 0.0) - ts)
                if not st['banned'] and rem <= 0.0:
                    return 0.0
                if rem > 0.0:
                    waits.append(rem)
            return min(waits) if waits else 0.0

    def status(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._sync_from_env_locked()
            items: list[dict[str, Any]] = []
            ready = 0
            cooling = 0
            banned = 0
            for entry in self._entries:
                key = self._key_for(entry)
                st = self._state.setdefault(key, self._fresh_state())
                self._refresh_entry_locked(st, ts)
                rem = max(0.0, float(st.get('cooldown_until') or 0.0) - ts)
                if st['banned'] and rem > 0:
                    state_str = 'banned'
                    banned += 1
                elif rem > 0:
                    state_str = 'cooldown'
                    cooling += 1
                else:
                    state_str = 'ready'
                    ready += 1
                items.append({
                    'label': entry.label,
                    'proxy': _mask_proxy_url(entry.proxy_url),
                    'is_direct': entry.is_direct,
                    'state': state_str,
                    'banned': bool(st['banned']),
                    'cooldown_remaining_s': round(rem, 1),
                    'consecutive_failures': int(st.get('consecutive_failures') or 0),
                    'last_used': float(st.get('last_used') or 0.0),
                    'last_error': str(st.get('last_error') or ''),
                })
            return {
                'has_proxies': any(not e.is_direct for e in self._entries),
                'summary': {'ready': ready, 'cooldown': cooling, 'banned': banned},
                'egresses': items,
            }


_egress_pool: EdgeEgressPool | None = None
_egress_pool_lock = threading.Lock()


def egress_pool() -> EdgeEgressPool:
    """Process-wide EdgeEgressPool instance."""
    global _egress_pool
    with _egress_pool_lock:
        if _egress_pool is None:
            _egress_pool = EdgeEgressPool()
        return _egress_pool


def reset_egress_pool(*, clear_disk: bool = False) -> None:
    """Test hook: reset the cached EdgeEgressPool."""
    global _egress_pool
    with _egress_pool_lock:
        if _egress_pool is not None:
            _egress_pool.reset(clear_disk=clear_disk)
        _egress_pool = None
