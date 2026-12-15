"""Multi-account Gmail/Chrome profile router pool for Gemini Web translation.

Holds up to N signed-in Chrome profile IDs (default 9) with per-account state:
``idle | busy | cooldown | banned``, rolling turn-rate caps (default 6 turns
per 30 min), LRU round-robin acquisition, failover penalties, and JSON
persistence so backend restarts never hammer a cooled-down or flagged account.

Only operates on the user's own already-signed-in Chrome profiles; never stores
credentials or solves CAPTCHAs.
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

from backend.app.providers import get_storage_dir

logger = logging.getLogger(__name__)

DEFAULT_POOL_SIZE = 9
DEFAULT_MAX_TURNS_PER_ACCOUNT = 6
DEFAULT_RATE_WINDOW_MIN = 30

RATE_LIMIT_COOLDOWN_SECONDS = 10 * 60      # 10 minutes
CHALLENGE_COOLDOWN_SECONDS = 6 * 3600      # 6 hours
TRANSIENT_FAIL_COOLDOWN_SECONDS = 2 * 60   # 2 minutes (timeout / zero valid lines)

POOL_STATE_FILENAME = 'gemini_account_pool.json'

HealthCheckFn = Callable[[str], tuple[bool, str]]


class AccountPool:
    """Thread-safe LRU round-robin pool of signed-in Chrome profile IDs."""

    def __init__(
        self,
        profile_ids: list[str] | None = None,
        *,
        state_path: Path | None = None,
        max_turns_per_account: int = DEFAULT_MAX_TURNS_PER_ACCOUNT,
        rate_window_min: int = DEFAULT_RATE_WINDOW_MIN,
        max_pool_size: int = DEFAULT_POOL_SIZE,
    ) -> None:
        self._lock = threading.Lock()
        self._account_locks: dict[str, threading.Lock] = {}
        self.state_path = state_path or (get_storage_dir('data') / POOL_STATE_FILENAME)
        self.max_pool_size = max(1, int(max_pool_size))
        self.max_turns_per_account = max(1, int(max_turns_per_account))
        self.rate_window_min = max(1, int(rate_window_min))
        self._profile_ids: list[str] = []
        self._accounts: dict[str, dict[str, Any]] = {}
        self._load_state()
        if profile_ids is not None:
            self.configure(profile_ids)

    # --- configuration & persistence -----------------------------------------

    def configure(
        self,
        profile_ids: list[str],
        *,
        max_turns_per_account: int | None = None,
        rate_window_min: int | None = None,
    ) -> None:
        with self._lock:
            if max_turns_per_account is not None:
                self.max_turns_per_account = max(1, int(max_turns_per_account))
            if rate_window_min is not None:
                self.rate_window_min = max(1, int(rate_window_min))
            cleaned: list[str] = []
            seen: set[str] = set()
            for raw in profile_ids:
                pid = str(raw or '').strip()
                if pid and pid not in seen:
                    seen.add(pid)
                    cleaned.append(pid)
                if len(cleaned) >= self.max_pool_size:
                    break
            self._profile_ids = cleaned
            for pid in cleaned:
                self._accounts.setdefault(pid, self._fresh_entry())
            self._save_state_locked()

    @staticmethod
    def _fresh_entry() -> dict[str, Any]:
        return {
            'state': 'idle',
            'cooldown_until': 0.0,
            'last_used': 0.0,
            'turn_timestamps': [],
            'fail_reason': '',
            'banned': False,
        }

    def _load_state(self) -> None:
        try:
            raw = json.loads(self.state_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        saved_ids = raw.get('profile_ids')
        if isinstance(saved_ids, list):
            self._profile_ids = [str(p).strip() for p in saved_ids if str(p).strip()][:self.max_pool_size]
        saved_accounts = raw.get('accounts')
        if isinstance(saved_accounts, dict):
            for pid, entry in saved_accounts.items():
                if not isinstance(entry, dict):
                    continue
                state = str(entry.get('state') or 'idle')
                # A previous process's 'busy' slot is no longer running after restart.
                if state == 'busy':
                    state = 'idle'
                turns = entry.get('turn_timestamps')
                self._accounts[str(pid)] = {
                    'state': state if state in ('idle', 'cooldown', 'banned') else 'idle',
                    'cooldown_until': float(entry.get('cooldown_until') or 0.0),
                    'last_used': float(entry.get('last_used') or 0.0),
                    'turn_timestamps': [float(t) for t in turns] if isinstance(turns, list) else [],
                    'fail_reason': str(entry.get('fail_reason') or ''),
                    'banned': bool(entry.get('banned', state == 'banned')),
                }

    def _save_state_locked(self) -> None:
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                'profile_ids': list(self._profile_ids),
                'max_turns_per_account': self.max_turns_per_account,
                'rate_window_min': self.rate_window_min,
                'accounts': self._accounts,
            }
            tmp = self.state_path.with_name(f'{self.state_path.name}.tmp')
            tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.debug('[account_router] Could not persist pool state: %s', exc)

    # --- per-account lock & rate cap -----------------------------------------

    def account_lock(self, profile_id: str) -> threading.Lock:
        """One lock per account so two prompts never run concurrently on the same profile."""
        with self._lock:
            lock = self._account_locks.get(profile_id)
            if lock is None:
                lock = threading.Lock()
                self._account_locks[profile_id] = lock
            return lock

    def _prune_turns_locked(self, entry: dict[str, Any], now: float) -> list[float]:
        cutoff = now - (self.rate_window_min * 60.0)
        kept = [ts for ts in entry.get('turn_timestamps', []) if ts > cutoff]
        entry['turn_timestamps'] = kept
        return kept

    def _refresh_entry_locked(self, entry: dict[str, Any], now: float) -> None:
        self._prune_turns_locked(entry, now)
        if entry['state'] in ('cooldown', 'banned') and now >= float(entry.get('cooldown_until') or 0.0):
            entry['state'] = 'idle'
            entry['cooldown_until'] = 0.0
            entry['fail_reason'] = ''
            entry['banned'] = False

    def is_rate_capped(self, profile_id: str, *, now: float | None = None) -> bool:
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._accounts.get(profile_id)
            if entry is None:
                return False
            kept = self._prune_turns_locked(entry, ts)
            return len(kept) >= self.max_turns_per_account

    def record_turn(self, profile_id: str, *, now: float | None = None) -> int:
        """Record one completed chat turn for `profile_id` and return count in current window."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._accounts.setdefault(profile_id, self._fresh_entry())
            kept = self._prune_turns_locked(entry, ts)
            kept.append(ts)
            entry['last_used'] = ts
            if len(kept) >= self.max_turns_per_account:
                # Cool down until the oldest turn in the rolling window ages out.
                window_expiry = min(kept) + (self.rate_window_min * 60.0)
                if entry['state'] != 'banned':
                    entry['cooldown_until'] = max(float(entry.get('cooldown_until') or 0.0), window_expiry)
                    entry['fail_reason'] = 'rate_cap'
            self._save_state_locked()
            return len(kept)

    # --- acquire / release / failover ----------------------------------------

    def acquire(
        self,
        *,
        health_check: HealthCheckFn | None = None,
        exclude: set[str] | None = None,
        now: float | None = None,
    ) -> str | None:
        """Pick the least-recently-used idle account (round-robin), skipping cooldown/banned/rate-capped.

        If `health_check(profile_id) -> (ok, fail_reason)` is provided, verifies the
        candidate before returning it; unhealthy accounts are marked failed and skipped.
        """
        tried: set[str] = set(exclude or ())
        while True:
            ts = time.time() if now is None else float(now)
            candidate: str | None = None
            with self._lock:
                eligible: list[tuple[float, int, str]] = []
                for order, pid in enumerate(self._profile_ids):
                    if pid in tried:
                        continue
                    entry = self._accounts.setdefault(pid, self._fresh_entry())
                    self._refresh_entry_locked(entry, ts)
                    if entry['state'] != 'idle':
                        continue
                    if len(entry['turn_timestamps']) >= self.max_turns_per_account:
                        continue
                    eligible.append((float(entry.get('last_used') or 0.0), order, pid))
                if not eligible:
                    return None
                eligible.sort(key=lambda item: (item[0], item[1]))
                candidate = eligible[0][2]
                entry = self._accounts[candidate]
                entry['state'] = 'busy'
                entry['last_used'] = ts
                self._save_state_locked()

            if health_check is None:
                return candidate

            try:
                healthy, reason = health_check(candidate)
            except Exception as exc:  # noqa: BLE001
                healthy, reason = False, str(exc) or 'health_check_error'
            if healthy:
                return candidate
            self.mark_failed(candidate, reason or 'challenge', now=ts)
            tried.add(candidate)

    def release(self, profile_id: str, *, now: float | None = None) -> None:
        """Return a healthy account to the pool (moves busy -> idle or cooldown if rate-capped)."""
        ts = time.time() if now is None else float(now)
        with self._lock:
            entry = self._accounts.get(profile_id)
            if entry is None:
                return
            if entry['state'] == 'busy':
                kept = self._prune_turns_locked(entry, ts)
                if len(kept) >= self.max_turns_per_account:
                    entry['state'] = 'cooldown'
                    entry['cooldown_until'] = max(
                        float(entry.get('cooldown_until') or 0.0),
                        min(kept) + (self.rate_window_min * 60.0),
                    )
                    entry['fail_reason'] = 'rate_cap'
                else:
                    entry['state'] = 'idle'
            self._save_state_locked()

    def mark_failed(self, profile_id: str, reason: str, *, now: float | None = None) -> None:
        """Apply penalty policy for `reason`:
        - rate_limit -> 10 min cooldown
        - challenge / ban / login_required -> 6 h cooldown + banned flag
        - parse_fail -> no penalty (returns to idle)
        - timeout / zero_lines / other -> 2 min cooldown so failover moves to next account
        """
        ts = time.time() if now is None else float(now)
        norm = str(reason or '').strip().lower()
        with self._lock:
            entry = self._accounts.setdefault(profile_id, self._fresh_entry())
            if norm in ('parse_fail', 'parse', 'parse_error'):
                if entry['state'] == 'busy':
                    entry['state'] = 'idle'
                entry['fail_reason'] = ''
                self._save_state_locked()
                return
            if norm in ('rate_limit', 'rate_limited', '429', 'limit'):
                entry['state'] = 'cooldown'
                entry['cooldown_until'] = ts + RATE_LIMIT_COOLDOWN_SECONDS
                entry['fail_reason'] = norm
            elif norm in ('challenge', 'ban', 'banned', 'captcha', 'login_required', '403'):
                entry['state'] = 'banned'
                entry['banned'] = True
                entry['cooldown_until'] = ts + CHALLENGE_COOLDOWN_SECONDS
                entry['fail_reason'] = norm
            else:
                entry['state'] = 'cooldown'
                entry['cooldown_until'] = ts + TRANSIENT_FAIL_COOLDOWN_SECONDS
                entry['fail_reason'] = norm or 'error'
            logger.warning(
                '[account_router] Account %s marked %s (reason=%s, until=%.0f)',
                profile_id, entry['state'], entry['fail_reason'], entry['cooldown_until'],
            )
            self._save_state_locked()

    def profile_ids(self) -> list[str]:
        with self._lock:
            return list(self._profile_ids)

    def snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        with self._lock:
            items: list[dict[str, Any]] = []
            for pid in self._profile_ids:
                entry = self._accounts.setdefault(pid, self._fresh_entry())
                self._refresh_entry_locked(entry, ts)
                items.append({
                    'profile_id': pid,
                    'state': entry['state'],
                    'banned': bool(entry.get('banned', False)),
                    'cooldown_remaining_s': max(0.0, float(entry.get('cooldown_until') or 0.0) - ts),
                    'turns_in_window': len(entry.get('turn_timestamps', [])),
                    'max_turns': self.max_turns_per_account,
                    'last_used': float(entry.get('last_used') or 0.0),
                    'fail_reason': str(entry.get('fail_reason') or ''),
                })
            return {
                'pool_size': len(self._profile_ids),
                'max_turns_per_account': self.max_turns_per_account,
                'rate_window_min': self.rate_window_min,
                'accounts': items,
            }


_pool: AccountPool | None = None
_pool_lock = threading.Lock()


def pool() -> AccountPool:
    """Process-wide AccountPool instance."""
    global _pool
    with _pool_lock:
        if _pool is None:
            _pool = AccountPool()
        return _pool


def reset_pool() -> None:
    """Test hook: drop the cached AccountPool."""
    global _pool
    with _pool_lock:
        _pool = None
