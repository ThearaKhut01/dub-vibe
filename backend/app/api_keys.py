"""Secure multi-key API storage and automatic key fallback for online AI providers.

Keys are stored in the Windows Credential Manager (via the keyring package)
under the 'DubVibe Studio' service — never in the frontend, never in plain
files, never returned to the browser. Each provider supports any number of keys,
stored in individual Credential Manager entries so Windows' per-credential size
limit is never hit. The frontend can add keys, delete one or all keys, and see
safe masked hints (e.g. "AIza…7x2Q") plus cooldown status.

When a call fails (429 rate limit, quota/billing 402, invalid key 401/403, or
transient 5xx), the pool cools that key down and falls back to the next stored
key automatically, remembering the last working key for subsequent requests.
"""
from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from collections.abc import Awaitable, Callable
from typing import Any, TypeVar

logger = logging.getLogger(__name__)

PROVIDERS = ('gemini', 'openai', 'codecraft', 'custom')
_SERVICE = 'DubVibe Studio'

_LOCK = threading.Lock()
_T = TypeVar('_T')

# Runtime key health: (provider, key) -> time.monotonic() until which key cools down.
_cooldown_until: dict[tuple[str, str], float] = {}
# Last key that answered successfully for a provider — tried first while healthy.
_preferred_key: dict[str, str] = {}
# Round-robin cursor per provider for load-balanced multi-key calls.
_rr_cursor: dict[str, int] = {}

_COOLDOWN_AUTH_SECONDS = 300.0
_COOLDOWN_QUOTA_SECONDS = 300.0
_COOLDOWN_RATE_LIMIT_SECONDS = 60.0
_COOLDOWN_TRANSIENT_SECONDS = 20.0


def _legacy_account(provider: str) -> str:
    return f'{provider} api key'


def _index_account(provider: str) -> str:
    return f'{provider} api key ids'


def _slot_account(provider: str, key_id: str) -> str:
    return f'{provider} api key:{key_id}'


def _key_id(secret: str) -> str:
    """Stable short identifier derived from the key (safe to send to the UI)."""
    return hashlib.sha256(secret.encode('utf-8')).hexdigest()[:10]


def mask_key(secret: str) -> str:
    """Human-recognizable masked hint (never exposes the full key)."""
    text = (secret or '').strip()
    if not text:
        return ''
    if len(text) >= 12:
        return f'{text[:4]}…{text[-4:]}'
    if len(text) >= 6:
        return f'{text[:2]}…{text[-2:]}'
    return '••••'


def _kr_get(account: str) -> str | None:
    import keyring

    try:
        value = keyring.get_password(_SERVICE, account)
        return str(value) if value else None
    except Exception:
        return None


def _kr_set(account: str, value: str) -> None:
    import keyring

    keyring.set_password(_SERVICE, account, value)


def _kr_delete(account: str) -> None:
    import keyring

    try:
        keyring.delete_password(_SERVICE, account)
    except Exception:
        pass  # already absent


def _read_entries_locked(provider: str) -> list[tuple[str, str]]:
    """Return [(key_id, raw_key), ...] in priority order, reading legacy single key if present."""
    raw_index = _kr_get(_index_account(provider))
    entries: list[tuple[str, str]] = []
    seen_secrets: set[str] = set()
    if raw_index:
        try:
            ids = json.loads(raw_index)
        except Exception:
            ids = []
        if isinstance(ids, list):
            for kid in ids:
                kid_str = str(kid or '').strip()
                if not kid_str:
                    continue
                secret = (_kr_get(_slot_account(provider, kid_str)) or '').strip()
                if secret and secret not in seen_secrets:
                    entries.append((kid_str, secret))
                    seen_secrets.add(secret)
    # Seamless migration/read of a single key stored before multi-key existed.
    legacy = (_kr_get(_legacy_account(provider)) or '').strip()
    if legacy and legacy not in seen_secrets:
        entries.insert(0, (_key_id(legacy), legacy))
    return entries


def _write_entries_locked(provider: str, entries: list[tuple[str, str]]) -> None:
    """Persist the ordered [(key_id, secret), ...] list into per-slot Credential Manager records."""
    ids: list[str] = []
    for kid, secret in entries:
        _kr_set(_slot_account(provider, kid), secret)
        ids.append(kid)
    if ids:
        _kr_set(_index_account(provider), json.dumps(ids))
        # Keep legacy slot synced to the first key for older code paths / tools.
        _kr_set(_legacy_account(provider), entries[0][1])
    else:
        _kr_delete(_index_account(provider))
        _kr_delete(_legacy_account(provider))


def add_key(provider: str, key: str) -> dict[str, Any]:
    """Add one (or newline-separated multiple) API key(s) for a provider without erasing existing ones."""
    if provider not in PROVIDERS:
        raise ValueError(f'Unknown provider: {provider}')
    raw_lines = [line.strip() for line in (key or '').splitlines() if line.strip()]
    if not raw_lines:
        raise ValueError('API key is empty')

    with _LOCK:
        entries = _read_entries_locked(provider)
        by_secret = {secret: kid for kid, secret in entries}
        added: list[dict[str, str]] = []
        for secret in raw_lines:
            existing_id = by_secret.get(secret)
            if existing_id is not None:
                _cooldown_until.pop((provider, secret), None)
                added.append({'id': existing_id, 'hint': mask_key(secret)})
                continue
            kid = _key_id(secret)
            entries.append((kid, secret))
            by_secret[secret] = kid
            _cooldown_until.pop((provider, secret), None)
            added.append({'id': kid, 'hint': mask_key(secret)})
        _write_entries_locked(provider, entries)
        return {
            'added': added,
            'count': len(entries),
            'keys': _format_entries_locked(provider, entries),
        }


def set_key(provider: str, key: str) -> None:
    """Store an API key for `provider` (appends into the provider's key pool)."""
    add_key(provider, key)


def delete_key(provider: str, key_id: str | None = None) -> None:
    """Delete one stored key by `key_id`, or all keys for `provider` when `key_id` is None."""
    if provider not in PROVIDERS:
        raise ValueError(f'Unknown provider: {provider}')

    with _LOCK:
        entries = _read_entries_locked(provider)
        if key_id is None:
            for kid, secret in entries:
                _kr_delete(_slot_account(provider, kid))
                _cooldown_until.pop((provider, secret), None)
            _kr_delete(_index_account(provider))
            _kr_delete(_legacy_account(provider))
            _preferred_key.pop(provider, None)
            return

        target_id = str(key_id).strip()
        kept: list[tuple[str, str]] = []
        for kid, secret in entries:
            if kid == target_id:
                _kr_delete(_slot_account(provider, kid))
                _cooldown_until.pop((provider, secret), None)
                if _preferred_key.get(provider) == secret:
                    _preferred_key.pop(provider, None)
            else:
                kept.append((kid, secret))
        _write_entries_locked(provider, kept)


def get_keys(provider: str) -> list[str]:
    """Return all stored raw keys for `provider` in stored order (backend-only)."""
    if provider not in PROVIDERS:
        return []
    with _LOCK:
        return [secret for _kid, secret in _read_entries_locked(provider)]


def _format_entries_locked(provider: str, entries: list[tuple[str, str]]) -> list[dict[str, Any]]:
    now = time.monotonic()
    preferred = _preferred_key.get(provider)
    formatted: list[dict[str, Any]] = []
    for index, (kid, secret) in enumerate(entries):
        remaining = max(0.0, _cooldown_until.get((provider, secret), 0.0) - now)
        formatted.append({
            'id': kid,
            'hint': mask_key(secret),
            'active': (secret == preferred) if preferred else (index == 0),
            'cooling_down': remaining > 0.5,
            'cooldown_seconds': int(round(remaining)) if remaining > 0.5 else 0,
        })
    return formatted


def list_keys(provider: str) -> list[dict[str, Any]]:
    """Safe metadata for every stored key (masked hints + cooldown status, never raw secrets)."""
    if provider not in PROVIDERS:
        return []
    with _LOCK:
        return _format_entries_locked(provider, _read_entries_locked(provider))


def get_key_by_id(provider: str, key_id: str) -> str | None:
    """Backend-only lookup of one stored key by its safe `key_id`."""
    if provider not in PROVIDERS:
        return None
    target_id = str(key_id or '').strip()
    with _LOCK:
        for kid, secret in _read_entries_locked(provider):
            if kid == target_id:
                return secret
    return None


def _cooldown_for_error(error: BaseException | str) -> float:
    text = str(error or '').lower()
    if any(tok in text for tok in ('401', '403', 'unauthorized', 'invalid_api_key', 'invalid api key', 'api key not valid', 'revoked', 'forbidden')):
        return _COOLDOWN_AUTH_SECONDS
    if any(tok in text for tok in ('402', 'insufficient_quota', 'no remaining allowance', 'billing', 'quota', 'resource_exhausted')):
        return _COOLDOWN_QUOTA_SECONDS
    if any(tok in text for tok in ('429', 'rate limit', 'too many requests')):
        return _COOLDOWN_RATE_LIMIT_SECONDS
    return _COOLDOWN_TRANSIENT_SECONDS


def mark_success(provider: str, key: str) -> None:
    """Record that `key` answered cleanly so subsequent calls reuse it first."""
    if not key:
        return
    with _LOCK:
        _cooldown_until.pop((provider, key), None)
        _preferred_key[provider] = key


def mark_failure(provider: str, key: str, error: BaseException | str) -> None:
    """Cool down a failing key so the next call rotates to another healthy key."""
    if not key:
        return
    duration = _cooldown_for_error(error)
    with _LOCK:
        _cooldown_until[(provider, key)] = time.monotonic() + duration
        if _preferred_key.get(provider) == key:
            _preferred_key.pop(provider, None)


def reset_runtime_state(provider: str | None = None) -> None:
    """Clear runtime cooldowns, preferred-key memory, and round-robin cursors."""
    with _LOCK:
        if provider is None:
            _cooldown_until.clear()
            _preferred_key.clear()
            _rr_cursor.clear()
            return
        for pair in [k for k in _cooldown_until if k[0] == provider]:
            _cooldown_until.pop(pair, None)
        _preferred_key.pop(provider, None)
        _rr_cursor.pop(provider, None)


def healthy_key_count(provider: str) -> int:
    """Count stored keys for `provider` that are not currently cooling down."""
    if provider not in PROVIDERS:
        return 0
    if get_key is not _default_get_key:
        return 1 if get_key(provider) else 0
    with _LOCK:
        now = time.monotonic()
        return sum(
            1 for _kid, secret in _read_entries_locked(provider)
            if _cooldown_until.get((provider, secret), 0.0) <= now
        )


def ordered_keys(provider: str, *, rotate: bool = False) -> list[str]:
    """All stored keys for `provider`, ordered best-first.

    When ``rotate=True`` and multiple healthy keys exist, advances a per-provider
    round-robin cursor so concurrent batches spread load evenly across keys
    instead of hammering key #1 until it hits 429.
    """
    if provider not in PROVIDERS:
        return []
    # Respect tests that monkeypatch `api_keys.get_key` directly.
    if get_key is not _default_get_key:
        single = get_key(provider)
        return [single] if single else []

    with _LOCK:
        keys = [secret for _kid, secret in _read_entries_locked(provider)]
        if not keys:
            return []
        now = time.monotonic()
        preferred = _preferred_key.get(provider)
        ready: list[str] = []
        cooling: list[tuple[float, str]] = []
        for secret in keys:
            until = _cooldown_until.get((provider, secret), 0.0)
            if until > now:
                cooling.append((until, secret))
            else:
                ready.append(secret)
        if rotate and len(ready) >= 2:
            offset = _rr_cursor.get(provider, 0) % len(ready)
            _rr_cursor[provider] = (offset + 1) % len(ready)
            ready = ready[offset:] + ready[:offset]
        elif preferred and preferred in ready:
            ready.remove(preferred)
            ready.insert(0, preferred)
        cooling.sort(key=lambda item: item[0])
        return ready + [secret for _until, secret in cooling]


def has_key(provider: str) -> bool:
    if provider not in PROVIDERS:
        return False
    if get_key is not _default_get_key:
        return bool(get_key(provider))
    return bool(get_keys(provider))


def _default_get_key(provider: str) -> str | None:
    """Backend-only accessor for the best available key. Never exposed via the API."""
    keys = ordered_keys(provider)
    return keys[0] if keys else None


get_key = _default_get_key


def call_with_fallback(
    provider: str,
    fn: Callable[[str], _T],
    *,
    allow_empty: bool = False,
    missing_message: str | None = None,
    rotate: bool = False,
) -> _T:
    """Run `fn(key)` across every stored key for `provider`, falling back on failure."""
    keys = ordered_keys(provider, rotate=rotate)
    if not keys:
        if allow_empty:
            return fn('')
        raise RuntimeError(
            missing_message or f'{provider.capitalize()} API key is not configured (add it in API Settings).'
        )

    last_error: BaseException | None = None
    for index, secret in enumerate(keys):
        try:
            result = fn(secret)
        except Exception as error:
            mark_failure(provider, secret, error)
            last_error = error
            if index + 1 < len(keys):
                logger.info(
                    '%s key %s failed (%s); falling back to next key (%d/%d)',
                    provider, mask_key(secret), error, index + 2, len(keys),
                )
            continue
        mark_success(provider, secret)
        return result
    assert last_error is not None
    raise last_error


async def call_with_fallback_async(
    provider: str,
    fn: Callable[[str], Awaitable[_T]],
    *,
    allow_empty: bool = False,
    missing_message: str | None = None,
    should_abort: Callable[[BaseException], bool] | None = None,
    rotate: bool = False,
) -> _T:
    """Async version of `call_with_fallback` for TTS and async endpoints."""
    keys = ordered_keys(provider, rotate=rotate)
    if not keys:
        if allow_empty:
            return await fn('')
        raise RuntimeError(
            missing_message or f'{provider.capitalize()} API key is not configured (add it in API Settings).'
        )

    last_error: BaseException | None = None
    for index, secret in enumerate(keys):
        try:
            result = await fn(secret)
        except Exception as error:
            if should_abort is not None and should_abort(error):
                raise
            mark_failure(provider, secret, error)
            last_error = error
            if index + 1 < len(keys):
                logger.info(
                    '%s key %s failed (%s); falling back to next key (%d/%d)',
                    provider, mask_key(secret), error, index + 2, len(keys),
                )
            continue
        mark_success(provider, secret)
        return result
    assert last_error is not None
    raise last_error
