"""Unit tests for EdgeEgressPool, IP/egress rotation, 403 clock-skew heal, and Smart Waiting."""
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import pytest
from aiohttp import client_exceptions
from fastapi.testclient import TestClient

from backend.app import edge_egress, main, providers


async def _no_sleep(_seconds: float) -> None:
    return None


def _frame() -> bytes:
    return b'\xff\xf3\x64\xc4' + b'\0' * 140


def _http_err(status: int, *, clock_skew_healed: bool = False) -> client_exceptions.WSServerHandshakeError:
    err = client_exceptions.WSServerHandshakeError(None, (), status=status, message=f'HTTP {status}')
    if clock_skew_healed:
        setattr(err, '_clock_skew_healed', True)
    return err


def test_pool_acquire_release_lru_cooldown_ban_and_persistence(tmp_path: Path):
    state_file = tmp_path / 'edge_egress_state.json'
    pool = edge_egress.EdgeEgressPool(
        ['us=http://p1:8080', 'sg=socks5://p2:1080'],
        state_path=state_file,
        read_env=False,
    )
    t = 1_000_000.0
    # Proxies are preferred over direct (direct is always the last fallback).
    e1 = pool.acquire(now=t)
    assert e1 is not None and e1.label == 'us' and e1.proxy_url == 'http://p1:8080'
    e2 = pool.acquire(now=t + 1)
    assert e2 is not None and e2.label == 'sg' and e2.proxy_url == 'socks5://p2:1080'
    # LRU cycles back to us before touching direct.
    e3 = pool.acquire(now=t + 2)
    assert e3 is not None and e3.label == 'us'

    # Cooldown us (429 -> 10 min) and ban sg (403_after_skew -> 6 h).
    st1, cd1 = pool.mark_failed(e1, '429', now=t + 3)
    assert st1 == 'cooldown' and cd1 == 600.0
    st2, cd2 = pool.mark_failed(e2, '403_after_skew', hard_block=True, now=t + 3)
    assert st2 == 'banned' and cd2 == 6 * 3600.0

    # With both proxies unavailable, direct is acquired as last fallback.
    fallback = pool.acquire(now=t + 4)
    assert fallback is not None and fallback.is_direct and fallback.label == 'direct'

    # Persistence round-trip: fresh pool restores cooldowns & ban from disk.
    pool2 = edge_egress.EdgeEgressPool(
        ['us=http://p1:8080', 'sg=socks5://p2:1080'],
        state_path=state_file,
        read_env=False,
    )
    status = {item['label']: item for item in pool2.status(now=t + 10)['egresses']}
    assert status['us']['state'] == 'cooldown' and status['us']['cooldown_remaining_s'] > 500
    assert status['sg']['state'] == 'banned' and status['sg']['banned'] is True
    assert status['direct']['state'] == 'ready'

    # After 10 min, us recovers while sg stays banned.
    assert pool2.refresh(now=t + 605) == 2
    reacquired = pool2.acquire(now=t + 605)
    assert reacquired is not None and reacquired.label == 'us'
    pool2.release(reacquired, now=t + 606)
    assert {item['label']: item for item in pool2.status(now=t + 606)['egresses']}['us']['consecutive_failures'] == 0


def test_rotation_on_403_and_429_switches_egress_and_succeeds(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pool = edge_egress.EdgeEgressPool(
        ['http://p1:8080', 'http://p2:8080'],
        state_path=tmp_path / 'egress.json',
        read_env=False,
    )
    monkeypatch.setattr(edge_egress, 'egress_pool', lambda: pool)
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _p: True)

    seen_proxies: list[str | None] = []
    outcomes = iter([_http_err(403), _http_err(429), None])

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            seen_proxies.append(kwargs.get('proxy'))

        async def save(self, path: str) -> None:
            err = next(outcomes)
            if err is not None:
                raise err
            Path(path).write_bytes(_frame() * 20)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
    ))

    # p1 failed with 403, p2 failed with 429, direct succeeded as last fallback!
    assert seen_proxies == ['http://p1:8080', 'http://p2:8080', None]
    snap = {e['label']: e for e in pool.status()['egresses']}
    assert snap['proxy-1']['state'] == 'cooldown' and snap['proxy-1']['last_error'] == '403'
    assert snap['proxy-2']['state'] == 'cooldown' and snap['proxy-2']['last_error'] == '429'
    assert snap['direct']['state'] == 'ready'


def test_rotation_on_repeated_1006_closes_socket_and_rotates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pool = edge_egress.EdgeEgressPool(
        ['http://p1:8080', 'http://p2:8080'],
        state_path=tmp_path / 'egress1006.json',
        read_env=False,
    )
    monkeypatch.setattr(edge_egress, 'egress_pool', lambda: pool)
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _p: True)

    dropped: list[str | None] = []
    orig_drop = providers._drop_edge_wss_client

    async def spy_drop(proxy: str | None) -> None:
        dropped.append(proxy)
        await orig_drop(proxy)

    monkeypatch.setattr(providers, '_drop_edge_wss_client', spy_drop)

    seen_proxies: list[str | None] = []
    outcomes = iter([
        providers._EdgeWSSClosedError('closed 1006', close_code=1006),
        providers._EdgeWSSClosedError('closed 1006 again', close_code=1006),
        None,
    ])

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            seen_proxies.append(kwargs.get('proxy'))

        async def save(self, path: str) -> None:
            err = next(outcomes)
            if err is not None:
                raise err
            Path(path).write_bytes(_frame() * 20)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'b.mp3'), 'English',
    ))

    # First 1006 retries p1 once; second 1006 cools p1 (5m), drops its socket, rotates to p2!
    assert seen_proxies == ['http://p1:8080', 'http://p1:8080', 'http://p2:8080']
    assert dropped == ['http://p1:8080']
    snap = {e['label']: e for e in pool.status()['egresses']}
    assert snap['proxy-1']['state'] == 'cooldown' and snap['proxy-1']['last_error'] == '1006_repeat'
    assert snap['proxy-2']['state'] == 'ready'


def test_clock_skew_403_heals_without_penalizing_egress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pool = edge_egress.EdgeEgressPool(
        ['http://p1:8080', 'http://p2:8080'],
        state_path=tmp_path / 'skew.json',
        read_env=False,
    )
    monkeypatch.setattr(edge_egress, 'egress_pool', lambda: pool)
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _p: True)

    seen_proxies: list[str | None] = []
    outcomes = iter([_http_err(403, clock_skew_healed=True), None])

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            seen_proxies.append(kwargs.get('proxy'))

        async def save(self, path: str) -> None:
            err = next(outcomes)
            if err is not None:
                raise err
            Path(path).write_bytes(_frame() * 20)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'skew.mp3'), 'English',
    ))

    # Retried on p1 itself, and p1 was NOT penalized!
    assert seen_proxies == ['http://p1:8080', 'http://p1:8080']
    snap = {e['label']: e for e in pool.status()['egresses']}
    assert snap['proxy-1']['state'] == 'ready' and snap['proxy-1']['consecutive_failures'] == 0


def test_all_egresses_exhausted_raises_rate_limited_for_smart_wait(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    pool = edge_egress.EdgeEgressPool(
        ['http://p1:8080'],
        state_path=tmp_path / 'exhausted.json',
        read_env=False,
    )
    monkeypatch.setattr(edge_egress, 'egress_pool', lambda: pool)
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            pass

        async def save(self, path: str) -> None:
            raise _http_err(429)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))

    with pytest.raises(providers.SpeechRateLimitedError, match='cooling down'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'hello', 'Male Voice A', str(tmp_path / 'ex.mp3'), 'English',
        ))

    # Both proxy-1 and direct are now cooling down.
    snap = pool.status()
    assert snap['summary']['ready'] == 0 and snap['summary']['cooldown'] == 2


def test_empty_proxy_list_keeps_direct_only_and_status_endpoint_works(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.delenv('EDGE_TTS_PROXIES', raising=False)
    pool = edge_egress.EdgeEgressPool(state_path=tmp_path / 'direct.json', read_env=True)
    assert pool.has_proxies() is False
    assert [e.label for e in pool.entries()] == ['direct']

    monkeypatch.setattr(edge_egress, 'egress_pool', lambda: pool)
    resp = TestClient(main.app).get('/api/edge/egress')
    assert resp.status_code == 200
    body = resp.json()
    assert body['has_proxies'] is False
    assert body['summary'] == {'ready': 1, 'cooldown': 0, 'banned': 0}
    assert body['egresses'][0]['label'] == 'direct'
