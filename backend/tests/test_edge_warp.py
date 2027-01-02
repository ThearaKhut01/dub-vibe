"""Edge TTS (WARP): separate proxied engine, routing, cache, retries, reconnect."""
from __future__ import annotations

import asyncio
import sys
import types

import pytest

from backend.app import edge_bridge, edge_warp, providers, tts_service


FRAME = b'\xff\xf3\x64\xc4' + b'\0' * 140


class FakeConnector:
    def __init__(self):
        self.closed = False

    async def close(self):
        self.closed = True


class FakeCommunicate:
    def __init__(self, text, **kwargs):
        self.text = text
        self.kwargs = kwargs
        FakeCommunicate.calls.append((text, kwargs))

    calls: list = []

    async def stream(self):
        if FakeCommunicate.effect is not None:
            result = FakeCommunicate.effect(self.text, self.kwargs)
            if asyncio.iscoroutine(result):
                result = await result
            if isinstance(result, BaseException):
                raise result
            if isinstance(result, bytes):
                yield {'type': 'audio', 'data': result}
                return
        yield {'type': 'audio', 'data': FRAME * 3}

    effect = None


def install_fake_tts(monkeypatch, *, voices=None, effect=None):
    FakeCommunicate.calls = []
    FakeCommunicate.effect = effect
    async def list_voices(connector=None):
        list_voices.connector = connector
        return voices or []
    list_voices.connector = None
    module = types.SimpleNamespace(Communicate=FakeCommunicate, list_voices=list_voices)
    monkeypatch.setitem(sys.modules, 'edge_tts', module)
    monkeypatch.setattr(edge_warp, 'edge_tts', None)
    return module, list_voices


def fake_connector_factory(monkeypatch, store):
    def make(proxy, limit):
        conn = FakeConnector()
        store.append((proxy, limit, conn))
        return conn
    monkeypatch.setattr(edge_warp, 'make_connector', make)


@pytest.fixture(autouse=True)
def _reset(monkeypatch):
    edge_warp.reset_warp_reconnect_state()
    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: True)
    yield
    edge_warp.reset_warp_reconnect_state()


def test_split_chunks_sentence_aware_and_bounded():
    text = 'First sentence. Second sentence! ' + ('ខ្មែរ។ ' * 80)
    chunks = edge_warp.split_chunks(text, 120)
    assert chunks
    assert all(0 < len(c) <= 120 for c in chunks)
    assert '' not in chunks
    assert edge_warp.split_chunks('   \n  ', 100) == []
    assert 'ខ្មែរ។' in chunks[0] or any('ខ្មែរ។' in c for c in chunks)


def test_cache_key_order_and_atomic_cache_reuse(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    out = tmp_path / 'a.mp3'
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=False,
    )
    first = asyncio.run(provider.synthesize('Hello there.', 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file() and out.read_bytes().startswith(b'\xff\xf3')
    assert first['provider'] == 'Edge TTS (WARP)'
    assert len(FakeCommunicate.calls) == 1
    cache_files = list((tmp_path / 'cache').glob('*.mp3'))
    assert len(cache_files) == 1
    expected = edge_warp.cache_key('Hello there.', 'en-US-AriaNeural', '+0%', '+0Hz', '+0%')
    assert cache_files[0].name == f'{expected}.mp3'
    assert not list(out.parent.glob('*.tmp'))

    second = asyncio.run(provider.synthesize('Hello there.', 'en-US-AriaNeural', str(out), 'English'))
    assert len(FakeCommunicate.calls) == 1, 'cache hit must not call the network'
    assert second['cached'] == 1 and second['network'] == 0


def test_shared_connector_limits_global_and_no_proxy_kwarg(tmp_path, monkeypatch):
    import threading
    install_fake_tts(monkeypatch)
    # Use a per-call proxy_port_open so threading? all in one loop; keep simple.
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    active = 0
    peak = 0
    lock = asyncio.Lock()

    def effect(text, kwargs):
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        active -= 1
        return FRAME * 2

    FakeCommunicate.effect = effect
    text = '. '.join(f'Sentence number {i}' for i in range(120)) + '.'
    chunks = edge_warp.split_chunks(text, 100)
    assert len(chunks) > 4
    out = tmp_path / 'long.mp3'
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        concurrency=99, retries=1, reconnect=False, use_cache=False, chunk_chars=100,
    )
    asyncio.run(provider.synthesize(text, 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file() and out.stat().st_size == len(chunks) * len(FRAME) * 2
    assert len(connectors) == 1
    proxy, limit, conn = connectors[0]
    assert proxy == 'socks5://127.0.0.1:40000'
    assert limit == edge_warp.MAX_CONCURRENCY * 2 + 4  # clamped to 8
    assert conn.closed is True
    assert len(FakeCommunicate.calls) == len(chunks)
    for _text, kwargs in FakeCommunicate.calls:
        assert kwargs['connector'] is conn
        assert 'proxy' not in kwargs
        assert kwargs['connect_timeout'] == 15
        assert kwargs['receive_timeout'] == 90
        assert kwargs['max_retries'] == 0


def test_direct_mode_has_no_proxy_or_connector(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    def forbidden(*a, **k):
        raise AssertionError('connector must not be built in direct mode')
    monkeypatch.setattr(edge_warp, 'make_connector', forbidden)
    out = tmp_path / 'direct.mp3'
    provider = edge_warp.EdgeWarpProvider(
        direct=True, cache_dir=tmp_path / 'cache', retries=1, reconnect=False,
    )
    asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file()
    _, kwargs = FakeCommunicate.calls[0]
    assert 'connector' not in kwargs and 'proxy' not in kwargs


def test_closed_proxy_gives_clear_error(tmp_path, monkeypatch):
    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: False)
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
    )
    with pytest.raises(edge_warp.WarpProxyUnavailableError) as info:
        asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(tmp_path / 'x.mp3'), 'English'))
    message = str(info.value)
    assert 'Cloudflare One Client' in message
    assert 'Connected' in message
    assert 'Local proxy' in message
    with pytest.raises(SystemExit) as exit_info:
        edge_warp.require_warp_proxy('socks5://127.0.0.1:40000')
    assert exit_info.value.code == 2


def test_retry_honours_retry_after_on_429_and_exponential_backoff(tmp_path, monkeypatch):
    attempts = {'n': 0}
    slept: list[float] = []

    def effect(text, kwargs):
        attempts['n'] += 1
        if attempts['n'] == 1:
            error = RuntimeError('rate limited')
            error.status = 429
            error.headers = {'Retry-After': '2'}
            return error
        return FRAME * 2

    install_fake_tts(monkeypatch, effect=effect)
    async def fake_sleep(delay):
        slept.append(delay)
    monkeypatch.setattr(edge_warp.asyncio, 'sleep', fake_sleep)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache', retries=5,
    )
    out = tmp_path / 'r.mp3'
    asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(out), 'English'))
    assert attempts['n'] == 2
    assert slept == [2.0]
    assert out.is_file()


def test_exhausted_retries_and_block_detection(tmp_path, monkeypatch):
    attempts = {'n': 0}

    def effect(text, kwargs):
        attempts['n'] += 1
        return RuntimeError('always blocked')
    install_fake_tts(monkeypatch, effect=effect)
    async def no_sleep(delay):
        return None
    monkeypatch.setattr(edge_warp.asyncio, 'sleep', no_sleep)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=3, reconnect=False,
    )
    with pytest.raises(RuntimeError) as info:
        asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(tmp_path / 'x.mp3'), 'English'))
    assert attempts['n'] == 3
    assert 'chunk 1 failed' in str(info.value)
    assert edge_warp.is_block_like(types.SimpleNamespace(status=403))
    assert edge_warp.is_block_like(types.SimpleNamespace(close_code=1006))
    err = type('ConnectionClosedBeforeAudio', (RuntimeError,), {})()
    assert edge_warp.is_block_like(err)
    no_audio = type('NoAudioReceived', (RuntimeError,), {})()
    assert edge_warp.is_block_like(no_audio)
    assert not edge_warp.is_block_like(types.SimpleNamespace(status=500))


def test_transport_cancelled_error_is_retried_not_reported_blank(tmp_path, monkeypatch):
    attempts = {'n': 0}

    def effect(text, kwargs):
        attempts['n'] += 1
        if attempts['n'] == 1:
            return asyncio.CancelledError()
        return FRAME * 2

    install_fake_tts(monkeypatch, effect=effect)

    async def no_sleep(delay):
        return None

    monkeypatch.setattr(edge_warp.asyncio, 'sleep', no_sleep)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    logs: list[str] = []
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=3, reconnect=False, log_fn=logs.append,
    )
    out = tmp_path / 'retry-cancel.mp3'
    result = asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file()
    assert attempts['n'] == 2
    assert result['retries'] == 1
    assert any('ChunkCancelledError' in line for line in logs)


def test_synthesis_error_never_has_blank_chunk_detail():
    error = edge_warp.EdgeWarpSynthesisError([(1, asyncio.CancelledError())], 1)
    text = str(error)
    assert 'chunk 1 failed: CancelledError' in text
    assert not text.endswith(': .')
    assert 'CancelledError' in edge_warp.describe_error(asyncio.CancelledError())


def test_real_outer_cancellation_still_propagates(tmp_path, monkeypatch):
    started = asyncio.Event()

    async def effect(text, kwargs):
        started.set()
        await asyncio.Event().wait()

    install_fake_tts(monkeypatch, effect=effect)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=5, reconnect=False,
    )

    async def scenario():
        task = asyncio.create_task(
            provider.synthesize('Hello.', 'en-US-AriaNeural', str(tmp_path / 'cancel.mp3'), 'English')
        )
        await asyncio.wait_for(started.wait(), timeout=2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


def test_warp_reconnect_after_block_error(tmp_path, monkeypatch):
    calls = {'n': 0}

    def effect(text, kwargs):
        calls['n'] += 1
        if calls['n'] == 1:
            error = type('ConnectionClosedBeforeAudio', (RuntimeError,), {})('closed 1006')
            error.close_code = 1006
            return error
        return FRAME * 2

    install_fake_tts(monkeypatch, effect=effect)
    async def no_sleep(delay):
        return None
    monkeypatch.setattr(edge_warp.asyncio, 'sleep', no_sleep)
    cli_calls = []
    async def fake_run_cli(cli, *args, timeout=25.0):
        cli_calls.append(args)
        return True
    monkeypatch.setattr(edge_warp, 'find_warp_cli', lambda: 'warp-cli')
    monkeypatch.setattr(edge_warp, '_run_cli', fake_run_cli)
    async def fake_trace(proxy):
        return {'warp': 'on', 'loc': 'KH', 'colo': 'SIN', 'ip': '1.2.3.4'}
    monkeypatch.setattr(edge_warp, 'trace_through', fake_trace)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    logs: list[str] = []
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=True, max_reconnects=2, log_fn=logs.append,
    )
    out = tmp_path / 'reconnect.mp3'
    result = asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file()
    assert result['reconnects'] == 1
    assert cli_calls[0] == ('disconnect',) and cli_calls[1] == ('connect',)
    assert any('WARP reconnect OK' in line for line in logs)
    assert edge_warp._last_reconnect > 0


def test_missing_warp_cli_returns_clear_message(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch, effect=lambda text, kwargs: type(
        'ConnectionClosedBeforeAudio', (RuntimeError,), {})('closed'))
    async def no_sleep(delay):
        return None
    monkeypatch.setattr(edge_warp.asyncio, 'sleep', no_sleep)
    monkeypatch.setattr(edge_warp, 'find_warp_cli', lambda: None)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    logs: list[str] = []
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=True, log_fn=logs.append,
    )
    with pytest.raises(RuntimeError) as info:
        asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(tmp_path / 'x.mp3'), 'English'))
    assert any('warp-cli was not found' in line and 'Cloudflare One Client' in line for line in logs)
    assert 'warp-cli was not found' in str(info.value)


def test_list_voices_filter_khmer_through_connector(monkeypatch):
    voices = [
        {'ShortName': 'km-KH-PisethNeural', 'Gender': 'Male', 'Locale': 'km-KH', 'FriendlyName': 'Piseth'},
        {'ShortName': 'km-KH-SreymomNeural', 'Gender': 'Female', 'Locale': 'km-KH', 'FriendlyName': 'Sreymom'},
        {'ShortName': 'en-US-AriaNeural', 'Gender': 'Female', 'Locale': 'en-US', 'FriendlyName': 'Aria'},
    ]
    _, list_voices = install_fake_tts(monkeypatch, voices=voices)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    rows = asyncio.run(edge_warp.list_voices_filtered('km-KH'))
    assert [row['ShortName'] for row in rows] == ['km-KH-PisethNeural', 'km-KH-SreymomNeural']
    assert len(connectors) == 1 and connectors[0][2].closed is True
    assert list_voices.connector is connectors[0][2]


def test_status_route_reports_warp_on_and_off(monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import main

    client = TestClient(main.app)

    async def fake_off():
        return {
            'ok': False, 'engine': 'edge_warp', 'mode': 'proxy',
            'proxy': 'socks5://127.0.0.1:40000', 'proxy_open': False,
            'warp': None, 'warp_on': False,
            'error': 'proxy closed',
        }

    monkeypatch.setattr(edge_warp, 'check_warp_status', fake_off)
    off = client.get('/api/tts/edge-warp/status')
    assert off.status_code == 200
    assert off.json()['ok'] is False and off.json()['warp_on'] is False

    async def fake_on():
        return {
            'ok': True, 'engine': 'edge_warp', 'mode': 'proxy',
            'proxy': 'socks5://127.0.0.1:40000', 'proxy_open': True,
            'warp': 'on', 'warp_on': True, 'loc': 'KH', 'colo': 'SIN', 'ip': '1.2.3.4',
        }

    monkeypatch.setattr(edge_warp, 'check_warp_status', fake_on)
    on = client.get('/api/tts/edge-warp/status')
    assert on.status_code == 200
    assert on.json()['warp_on'] is True and on.json()['warp'] == 'on'


def test_connector_session_shares_one_connector_and_one_preflight(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    checks: list[str] = []

    def counting_port_open(proxy, timeout=1.5):
        checks.append(proxy)
        return True

    monkeypatch.setattr(edge_warp, 'proxy_port_open', counting_port_open)
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=False, use_cache=False,
    )

    async def scenario():
        async with edge_warp.warp_connector_session('socks5://127.0.0.1:40000') as session:
            connector = session.connector
            await provider.synthesize('One line.', 'en-US-AriaNeural', str(tmp_path / '1.mp3'), 'English')
            await provider.synthesize('Two line.', 'en-US-AriaNeural', str(tmp_path / '2.mp3'), 'English')
            assert connector is not None
            assert connector.closed is False
            assert all(kwargs['connector'] is connector for _text, kwargs in FakeCommunicate.calls)
        assert connector.closed is True

    asyncio.run(scenario())
    assert len(connectors) == 1, 'one SOCKS5 connector for the whole run, not one per line'
    assert len(checks) == 1, 'the local proxy is preflighted once per run, not per line'
    assert len(FakeCommunicate.calls) == 2


def test_connector_session_closes_connector_on_error(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: True)

    async def scenario():
        connector_holder = {}
        try:
            async with edge_warp.warp_connector_session('socks5://127.0.0.1:40000') as session:
                connector_holder['connector'] = session.connector
                raise RuntimeError('boom')
        except RuntimeError:
            pass
        assert connector_holder['connector'].closed is True

    asyncio.run(scenario())
    assert len(connectors) == 1


def test_trimmed_edge_clip_is_reused_by_edge_warp_without_provider_call(tmp_path, monkeypatch):
    edge_dir = tmp_path / 'edge'
    edge_dir.mkdir()
    monkeypatch.setattr(tts_service, 'tts_cache_dir', lambda provider: edge_dir)
    monkeypatch.setattr(tts_service, '_frames_without_ffprobe', lambda path: True)
    calls: list[tuple[str, str]] = []

    class FakeWarpProvider:
        async def synthesize(self, text, voice, out_path, language, **options):
            calls.append((text, voice))
            from pathlib import Path
            Path(out_path).write_bytes(FRAME * 20)
            return {}

    monkeypatch.setattr(edge_warp, 'EdgeWarpProvider', FakeWarpProvider)
    text = 'សួស្តី។'
    voice = 'km-KH-PisethNeural'
    first_out = tmp_path / 'first.mp3'

    async def run():
        first = await tts_service._speak(
            'edge_warp', None, text, str(first_out), language_name='Khmer', model=None,
            voice=voice, style=None, speed=1.0, on_rate_limited=None, voice_lock=None,
        )
        assert first == (False, None)
        tts_service._edge_remember(text, voice, 'Khmer', first_out, 1.25)
        second_out = tmp_path / 'second.mp3'
        second = await tts_service._speak(
            'edge_warp', None, text, str(second_out), language_name='Khmer', model=None,
            voice=voice, style=None, speed=1.0, on_rate_limited=None, voice_lock=None,
        )
        return second, second_out

    second, second_out = asyncio.run(run())
    assert second == (True, 1.25)
    assert calls == [(text, voice)], 'saved trimmed clip must not reach the network again'
    assert second_out.read_bytes() == first_out.read_bytes()


def _install_multi_config(monkeypatch, tmp_path, proxies, **overrides):
    cfg = {
        'proxies': proxies,
        'per_egress_concurrency': 2,
        'cache_dir': str(tmp_path / 'cache'),
        'retries': 1,
        'reconnect': False,
    }
    cfg.update(overrides)
    monkeypatch.setattr(edge_warp, 'load_config', lambda: cfg)
    for name in (
        'WARP_PROXY', 'EDGE_WARP_PROXY', 'EDGE_WARP_PROXIES', 'WARP_PROXIES',
        'EDGE_WARP_PER_EGRESS_CONCURRENCY', 'EDGE_WARP_CONFIG',
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv('EDGE_WARP_EGRESS_STATE', str(tmp_path / 'egress_state.json'))
    return cfg


def test_pool_rotates_403_to_healthy_egress_without_consuming_retry(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    _install_multi_config(
        monkeypatch, tmp_path,
        ['warp-a=socks5://127.0.0.1:41001', 'warp-b=socks5://127.0.0.1:41002'],
        retries=1,
    )

    def connector_proxy(kwargs):
        return next(proxy for proxy, _limit, conn in connectors if conn is kwargs['connector'])

    def effect(text, kwargs):
        if connector_proxy(kwargs).endswith('41001'):
            error = RuntimeError('forbidden')
            error.status = 403
            return error
        return FRAME * 2

    FakeCommunicate.effect = effect
    provider = edge_warp.EdgeWarpProvider()
    out = tmp_path / 'rotated.mp3'
    result = asyncio.run(provider.synthesize('Hello.', 'en-US-AriaNeural', str(out), 'English'))
    assert out.is_file()
    assert result['failovers'] == 1
    assert result['retries'] == 1
    assert result['network'] == 1
    used = [connector_proxy(kwargs) for _text, kwargs in FakeCommunicate.calls]
    assert used == ['socks5://127.0.0.1:41001', 'socks5://127.0.0.1:41002']
    assert len(connectors) == 2
    assert all(conn.closed for _proxy, _limit, conn in connectors)
    import json
    saved = json.loads((tmp_path / 'egress_state.json').read_text(encoding='utf-8'))['egresses']
    assert saved['socks5://127.0.0.1:41001']['cooldown_until'] > 0
    assert saved['socks5://127.0.0.1:41001']['last_error'].startswith('403')
    assert saved['socks5://127.0.0.1:41002']['consecutive_failures'] == 0


def test_pool_per_egress_cap_waits_for_a_free_slot(tmp_path):
    entries = edge_warp.parse_egress_specs([
        'a=socks5://127.0.0.1:41001', 'b=socks5://127.0.0.1:41002',
    ])
    pool = edge_warp.WarpEgressPool(
        entries, per_egress_concurrency=1, state_path=tmp_path / 'state.json',
    )

    async def scenario():
        first = await pool.acquire()
        second = await pool.acquire()
        assert {first.label, second.label} == {'a', 'b'}
        third_task = asyncio.create_task(pool.acquire())
        await asyncio.sleep(0)
        assert not third_task.done(), 'third line must wait: 2 egresses x 1 slot both busy'
        pool.report_success(first)
        third = await asyncio.wait_for(third_task, timeout=1.0)
        assert third.label == first.label, 'released egress becomes available again'
        pool.report_success(second)
        pool.report_success(third)
        status = pool.status()
        assert status['summary']['total'] == 2
        assert status['summary']['in_flight'] == 0

    asyncio.run(scenario())


def test_pool_cooldown_persists_across_restart_and_single_egress_never_cools(tmp_path):
    entries = edge_warp.parse_egress_specs([
        'a=socks5://127.0.0.1:41001', 'b=socks5://127.0.0.1:41002',
    ])
    state = tmp_path / 'state.json'
    pool = edge_warp.WarpEgressPool(entries, per_egress_concurrency=1, state_path=state)

    async def fail_a():
        entry = await pool.acquire()
        assert entry.label == 'a'
        error = RuntimeError('rate limited')
        error.status = 429
        applied = pool.report_failure(entry, error)
        assert applied == edge_warp.COOLDOWN_403_429_SECONDS

    asyncio.run(fail_a())
    assert state.is_file()
    restarted = edge_warp.WarpEgressPool(entries, per_egress_concurrency=1, state_path=state)
    status = restarted.status()
    by_label = {item['label']: item for item in status['egresses']}
    assert by_label['a']['state'] == 'cooldown'
    assert by_label['a']['cooldown_remaining_s'] > 0
    assert by_label['b']['state'] == 'ready'
    later = restarted.status(now=__import__('time').time() + edge_warp.COOLDOWN_403_429_SECONDS + 1)
    assert {item['label']: item['state'] for item in later['egresses']}['a'] == 'ready'

    single = edge_warp.WarpEgressPool(entries[:1], per_egress_concurrency=1, state_path=tmp_path / 'single.json')

    async def single_fail():
        entry = await single.acquire()
        error = RuntimeError('rate limited')
        error.status = 429
        assert single.report_failure(entry, error) == 0.0, 'the only egress stays retryable'

    asyncio.run(single_fail())
    assert single.status()['egresses'][0]['state'] == 'ready'


def test_pool_session_skips_closed_proxy_and_uses_open_one(tmp_path, monkeypatch):
    install_fake_tts(monkeypatch)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    _install_multi_config(
        monkeypatch, tmp_path,
        ['warp-a=socks5://127.0.0.1:41001', 'warp-b=socks5://127.0.0.1:41002'],
        retries=1,
    )
    checks: list[str] = []

    def port_open(proxy, timeout=1.5):
        checks.append(proxy)
        return proxy.endswith('41002')

    monkeypatch.setattr(edge_warp, 'proxy_port_open', port_open)
    provider = edge_warp.EdgeWarpProvider(use_cache=False)

    async def scenario():
        async with edge_warp.warp_connector_session() as session:
            assert [entry.label for entry in session.entries] == ['warp-b']
            assert [proxy for proxy, _limit, _conn in connectors] == ['socks5://127.0.0.1:41002']
            await provider.synthesize('Hello.', 'en-US-AriaNeural', str(tmp_path / 'b.mp3'), 'English')

    asyncio.run(scenario())
    assert sorted(checks) == ['socks5://127.0.0.1:41001', 'socks5://127.0.0.1:41002']
    assert len(connectors) == 1 and connectors[0][2].closed is True
    _text, kwargs = FakeCommunicate.calls[0]
    assert kwargs['connector'] is connectors[0][2]


def test_status_reports_pool_egresses_and_top_level_warp(tmp_path, monkeypatch):
    _install_multi_config(
        monkeypatch, tmp_path,
        ['warp-a=socks5://127.0.0.1:41001', 'warp-b=socks5://127.0.0.1:41002'],
    )

    async def fake_trace(proxy):
        return {'warp': 'on', 'loc': 'KH', 'colo': 'SIN', 'ip': '1.2.3.4'}

    monkeypatch.setattr(edge_warp, 'trace_through', fake_trace)
    result = asyncio.run(edge_warp.check_warp_status())
    assert result['ok'] is True and result['warp_on'] is True
    assert result['proxy'] == 'socks5://127.0.0.1:41001'
    pool = result['pool']
    assert pool['summary']['total'] == 2
    assert [item['label'] for item in pool['egresses']] == ['warp-a', 'warp-b']
    assert all(item['ok'] for item in pool['egresses'])
    assert all(item['state'] == 'ready' for item in pool['egresses'])


def test_engine_registration_and_capabilities(monkeypatch):
    assert edge_warp.ENGINE_ID == 'edge_warp'
    assert edge_warp.NAME == 'Edge TTS (WARP)'
    assert tts_service.candidate_providers('edge_warp', 'km', None) == ['edge_warp']
    assert tts_service.candidate_providers('auto', 'km', None) == ['edge', 'voxcpm2', 'voxcpm_onnx']
    assert tts_service.language_supported('edge_warp', 'km') is True
    rows = {row['id']: row for row in providers.get_provider_status()}
    assert rows['edge_warp']['name'] == 'Edge TTS (WARP)'
    assert rows['edge_warp']['mode'] == 'FREE ONLINE'

    from fastapi.testclient import TestClient
    from backend.app import main

    client = TestClient(main.app)
    caps = client.get('/api/tts/capabilities').json()
    assert caps['edge_warp']['label'] == 'Edge TTS (WARP)'
    assert [v['voice'] for v in caps['edge_warp']['voices_by_language']['Khmer']] == [
        'km-KH-PisethNeural', 'km-KH-SreymomNeural',
    ]


def test_parse_egress_specs_recognizes_chrome_bridge():
    entries = edge_warp.parse_egress_specs([
        'chrome-bridge', 'bridge://some-label', 'direct', 'b=socks5://127.0.0.1:40000',
    ])
    assert [entry.label for entry in entries][0] == 'chrome-bridge'
    assert entries[0].is_bridge is True and entries[0].is_direct is False
    assert entries[0].key == edge_bridge.BRIDGE_SPEC
    # All bridge spellings collapse to one egress.
    assert sum(1 for entry in entries if entry.is_bridge) == 1
    assert entries[1].is_direct is True
    assert entries[2].proxy == 'socks5://127.0.0.1:40000' and entries[2].is_bridge is False

    as_dict = edge_warp.parse_egress_specs([{'label': 'my-chrome', 'bridge': True}])
    assert len(as_dict) == 1
    assert as_dict[0].is_bridge is True and as_dict[0].label == 'my-chrome'


def test_bridge_egress_synthesizes_without_proxy_connector(tmp_path, monkeypatch):
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    _install_multi_config(monkeypatch, tmp_path, ['chrome-bridge'], retries=1)
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: True)
    calls = []

    async def fake_bridge(text, voice, rate='+0%', pitch='+0Hz', volume='+0%'):
        calls.append((text, voice, rate, pitch, volume))
        return FRAME * 3

    monkeypatch.setattr(edge_bridge, 'synthesize_via_bridge', fake_bridge)
    provider = edge_warp.EdgeWarpProvider(use_cache=False)
    out = tmp_path / 'bridge.mp3'
    result = asyncio.run(provider.synthesize(
        'Hello from the bridge.', 'en-US-AriaNeural', str(out), 'English',
    ))
    assert out.is_file() and out.read_bytes().startswith(b'\xff\xf3')
    assert calls and calls[0][0] == 'Hello from the bridge.'
    assert calls[0][1] == 'en-US-AriaNeural'
    assert connectors == [], 'bridge egress must not allocate a SOCKS/HTTP connector'
    assert result['network'] == 1


def test_bridge_egress_unavailable_gives_bridge_specific_message(tmp_path, monkeypatch):
    _install_multi_config(monkeypatch, tmp_path, ['chrome-bridge'], retries=1)
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: False)
    provider = edge_warp.EdgeWarpProvider(
        proxy='chrome-bridge', cache_dir=tmp_path / 'cache',
    )
    with pytest.raises(edge_warp.WarpProxyUnavailableError) as info:
        asyncio.run(provider.synthesize(
            'Hello.', 'en-US-AriaNeural', str(tmp_path / 'x.mp3'), 'English',
        ))
    message = str(info.value)
    assert 'Chrome VPN bridge is not connected' in message
    assert 'Launch Chrome bridge' in message


def test_session_with_bridge_and_proxy_shares_only_proxy_connector(tmp_path, monkeypatch):
    connectors = []
    fake_connector_factory(monkeypatch, connectors)
    _install_multi_config(
        monkeypatch, tmp_path,
        ['chrome-bridge', 'warp-a=socks5://127.0.0.1:41001'],
        retries=1,
    )
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: True)
    provider = edge_warp.EdgeWarpProvider(use_cache=False)

    async def scenario():
        async with edge_warp.warp_connector_session() as session:
            assert [entry.label for entry in session.entries] == ['chrome-bridge', 'warp-a']
            assert list(session.connectors) == ['socks5://127.0.0.1:41001']
            assert session.pool is not None
            assert session.pool.status()['summary']['total'] == 2

    asyncio.run(scenario())
    assert len(connectors) == 1 and connectors[0][2].closed is True


def test_status_reports_bridge_egress_health(monkeypatch, tmp_path):
    _install_multi_config(monkeypatch, tmp_path, ['chrome-bridge'], retries=1)
    bridge_state = {
        'running': True, 'host': '127.0.0.1', 'port': 20199, 'url': 'ws://127.0.0.1:20199',
        'worker_count': 1, 'workers': [{
            'worker_id': 'w1', 'country': 'US', 'ip': '9.9.9.9', 'colo': 'LAX',
            'served': 4, 'avg_ms': 310, 'in_flight': 0, 'connected_at': 1.0,
        }],
        'extension_dir': str(tmp_path), 'extension_webstore_url': 'https://example.invalid',
        'error': None,
    }
    monkeypatch.setattr(edge_bridge, 'bridge_status', lambda: bridge_state)
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: True)
    result = asyncio.run(edge_warp.check_warp_status())
    assert result['ok'] is True
    assert result['mode'] == 'bridge'
    assert result['warp'] == 'bridge'
    item = result['pool']['egresses'][0]
    assert item['label'] == 'chrome-bridge'
    assert item['ok'] is True and item['proxy_open'] is True
    assert item['loc'] == 'US' and item['ip'] == '9.9.9.9'

    bridge_state.update({'worker_count': 0, 'workers': [], 'running': False})
    offline = asyncio.run(edge_warp.check_warp_status())
    assert offline['ok'] is False
    assert 'bridge' in (offline['error'] or '').lower()


def test_save_egress_config_persists_pool_and_keeps_other_keys(tmp_path, monkeypatch):
    config_file = tmp_path / 'edge_warp.json'
    config_file.write_text('{"retries": 5, "voice": "km-KH-PisethNeural"}', encoding='utf-8')
    monkeypatch.setattr(edge_warp, 'config_path', lambda: config_file)
    for name in ('EDGE_WARP_PROXIES', 'WARP_PROXIES', 'WARP_PROXY', 'EDGE_WARP_PROXY',
                 'EDGE_WARP_PER_EGRESS_CONCURRENCY'):
        monkeypatch.delenv(name, raising=False)

    view = edge_warp.save_egress_config(
        ['warp-a = socks5://127.0.0.1:40000', 'chrome-bridge', 'direct'], per_egress_concurrency=99,
    )
    assert view['proxies'] == ['warp-a=socks5://127.0.0.1:40000', 'chrome-bridge', 'direct']
    assert view['per_egress_concurrency'] == 8  # clamped to MAX_PER_EGRESS_CONCURRENCY
    import json
    saved = json.loads(config_file.read_text(encoding='utf-8'))
    assert saved['retries'] == 5
    assert saved['voice'] == 'km-KH-PisethNeural'
    assert saved['proxies'] == ['warp-a=socks5://127.0.0.1:40000', 'chrome-bridge', 'direct']
    assert 'proxy' not in saved and 'direct' not in saved

    with pytest.raises(ValueError):
        edge_warp.save_egress_config([])


def test_synthesize_lines_batches_khmer_via_word_boundary_and_cuts_clips(tmp_path, monkeypatch):
    edge_warp._WARP_VOICES_WITHOUT_WORD_TIMINGS.clear()
    edge_warp._WARP_UNALIGNED_STREAK.clear()

    # 125 frames = 3.000 s (each frame is 24 ms, 144 bytes).
    audio_3s = FRAME * 125
    khmer_lines = [
        'សួស្តី អ្នកទាំងអស់',
        'ថ្ងៃនេះយើងនឹងចែករំលែកអំពីភាពយន្ត',
        'សួស្តី អ្នកទាំងអស់',  # duplicate line should be deduplicated
    ]
    events = [
        (1_375_000, 4_875_000, 'សួស្តី'),
        (7_250_000, 5_750_000, 'អ្នកទាំងអស់'),
        (21_750_000, 7_500_000, 'ថ្ងៃនេះយើងនឹងចែករំលែកអំពីភាពយន្ត'),
    ]
    recorded: list[tuple[str, dict]] = []

    class BoundaryCommunicate:
        def __init__(self, text, **kwargs):
            self.text = text
            self.kwargs = kwargs
            recorded.append((text, kwargs))

        async def stream(self):
            for offset, duration, token in events:
                yield {'type': 'WordBoundary', 'offset': offset, 'duration': duration, 'text': token}
            yield {'type': 'audio', 'data': audio_3s}

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=BoundaryCommunicate))
    monkeypatch.setattr(edge_warp, 'edge_tts', None)
    monkeypatch.setattr(edge_warp, '_audio_has_sound', lambda _p: True)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)

    outputs = [str(tmp_path / f'k{i}.mp3') for i in range(3)]
    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=False,
    )
    results = asyncio.run(provider.synthesize_lines(
        khmer_lines, 'km-KH-PisethNeural', outputs, 'Khmer',
        rate='+15%', pitch='+5Hz', volume='+10%',
    ))

    assert results is not None and len(results) == 3
    assert len(recorded) == 1, 'all 3 lines (2 unique) must go in ONE WARP request'
    sent_text, sent_kwargs = recorded[0]
    assert sent_text == 'សួស្តី អ្នកទាំងអស់ ថ្ងៃនេះយើងនឹងចែករំលែកអំពីភាពយន្ត'
    assert sent_kwargs['boundary'] == 'WordBoundary'
    assert sent_kwargs['rate'] == '+0%' and sent_kwargs['pitch'] == '+0Hz' and sent_kwargs['volume'] == '+0%'
    from pathlib import Path
    b0 = Path(outputs[0]).read_bytes()
    b1 = Path(outputs[1]).read_bytes()
    b2 = Path(outputs[2]).read_bytes()
    assert b0 == b2, 'duplicate line reuses exact cut piece'
    assert b0 + b1 == audio_3s, 'frame-aligned cut preserves every byte'
    assert len(b0) % 144 == 0 and len(b1) % 144 == 0


def test_synthesize_lines_returns_none_without_boundaries_and_skips_bridge_only(tmp_path, monkeypatch):
    edge_warp._WARP_VOICES_WITHOUT_WORD_TIMINGS.clear()
    edge_warp._WARP_UNALIGNED_STREAK.clear()

    install_fake_tts(monkeypatch)  # yields audio only, no WordBoundary events
    connectors = []
    fake_connector_factory(monkeypatch, connectors)

    provider = edge_warp.EdgeWarpProvider(
        proxy='socks5://127.0.0.1:40000', cache_dir=tmp_path / 'cache',
        retries=1, reconnect=False,
    )
    outs = [str(tmp_path / 'a.mp3'), str(tmp_path / 'b.mp3')]
    res = asyncio.run(provider.synthesize_lines(['Hello there', 'Welcome back'], 'en-US-AriaNeural', outs, 'English'))
    assert res is None
    assert 'en-US-AriaNeural' in edge_warp._WARP_VOICES_WITHOUT_WORD_TIMINGS
    edge_warp._WARP_VOICES_WITHOUT_WORD_TIMINGS.clear()

    # Bridge-only pool returns None immediately without calling bridge.
    _install_multi_config(monkeypatch, tmp_path, ['chrome-bridge'], retries=1)
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: True)
    bridge_calls = []

    async def boom_bridge(*args, **kwargs):
        bridge_calls.append(args)
        return FRAME * 3

    monkeypatch.setattr(edge_bridge, 'synthesize_via_bridge', boom_bridge)
    res_bridge = asyncio.run(edge_warp.EdgeWarpProvider().synthesize_lines(
        ['Hello there', 'Welcome back'], 'en-US-AriaNeural', outs, 'English',
    ))
    assert res_bridge is None
    assert bridge_calls == []


def test_synthesize_group_async_batches_edge_warp_and_reuses_trimmed_cache(tmp_path, monkeypatch):
    edge_dir = tmp_path / 'edge'
    edge_dir.mkdir()
    monkeypatch.setattr(tts_service, 'tts_cache_dir', lambda provider: edge_dir)
    monkeypatch.setattr(tts_service, '_frames_without_ffprobe', lambda path: True)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 1.2)

    batch_calls: list[tuple[list[str], str]] = []
    line_calls: list[str] = []

    class FakeWarpProvider:
        async def synthesize_lines(self, lines, voice, output_paths, language, **options):
            batch_calls.append((list(lines), voice))
            from pathlib import Path
            for out_path in output_paths:
                Path(out_path).write_bytes(FRAME * 12)
            return [{'provider': 'Edge TTS (WARP)', 'voice': voice, 'output': path, 'status': 'ok'}
                    for path in output_paths]

        async def synthesize(self, text, voice, output_path, language, **options):
            line_calls.append(text)
            from pathlib import Path
            Path(output_path).write_bytes(FRAME * 12)
            return {'provider': 'Edge TTS (WARP)', 'voice': voice, 'output': output_path, 'status': 'ok'}

    monkeypatch.setattr(edge_warp, 'EdgeWarpProvider', FakeWarpProvider)

    lines = ['សួស្តី។', 'អរគុណ។']
    outs1 = [str(tmp_path / 'r1_0.mp3'), str(tmp_path / 'r1_1.mp3')]
    outs2 = [str(tmp_path / 'r2_0.mp3'), str(tmp_path / 'r2_1.mp3')]
    outs3 = [str(tmp_path / 'r3_0.mp3'), str(tmp_path / 'r3_1.mp3')]
    analyses = [{'emotion': 'Neutral', 'intensity': 70, 'style': 'Natural', 'pacing': 'Natural'}] * 2

    res1 = asyncio.run(tts_service.synthesize_group_async(
        lines, outs1, provider_pref='edge_warp', language_name='Khmer', lang_code='km',
        voice_pref='Male Voice A', model_pref=None, speed=1.0, emotion='Auto', intensity=70,
        character_profile=None, analyses=analyses,
    ))
    assert batch_calls == [(lines, 'km-KH-PisethNeural')], 'the whole run of lines goes in ONE WARP request'
    assert line_calls == []
    assert all(r['provider'] == 'edge_warp' and r['cached'] is False and r['clip_seconds'] == 1.2 for r in res1)

    res2 = asyncio.run(tts_service.synthesize_group_async(
        lines, outs2, provider_pref='edge_warp', language_name='Khmer', lang_code='km',
        voice_pref='Male Voice A', model_pref=None, speed=1.0, emotion='Auto', intensity=70,
        character_profile=None, analyses=analyses,
    ))
    assert len(batch_calls) == 1 and line_calls == [], (
        'second run must hit the saved trimmed run cache without calling WARP again'
    )
    assert all(r['provider'] == 'edge_warp' and r['cached'] is True and r['clip_seconds'] == 1.2 for r in res2)

    class NoBoundaryWarpProvider(FakeWarpProvider):
        async def synthesize_lines(self, lines, voice, output_paths, language, **options):
            batch_calls.append((list(lines), voice))
            return None

    monkeypatch.setattr(edge_warp, 'EdgeWarpProvider', NoBoundaryWarpProvider)
    res3 = asyncio.run(tts_service.synthesize_group_async(
        ['ទី១។', 'ទី២។'], outs3, provider_pref='edge_warp', language_name='Khmer', lang_code='km',
        voice_pref='Male Voice A', model_pref=None, speed=1.0, emotion='Auto', intensity=70,
        character_profile=None, analyses=analyses,
    ))
    assert sorted(line_calls) == ['ទី១។', 'ទី២។'], 'when WARP cannot cut the batch, lines fall back to 1-by-1'
    assert all(r['provider'] == 'edge_warp' and r['cached'] is False for r in res3)


def test_pool_dispatch_stagger_spaces_back_to_back_acquires_on_same_egress(tmp_path):
    import time as _time

    entries = edge_warp.parse_egress_specs(['a=socks5://127.0.0.1:41001'])
    pool = edge_warp.WarpEgressPool(
        entries, per_egress_concurrency=3, state_path=tmp_path / 's.json', stagger_seconds=0.06,
    )

    async def scenario():
        t0 = _time.monotonic()
        e1 = await pool.acquire()
        t1 = _time.monotonic() - t0
        e2 = await pool.acquire()
        t2 = _time.monotonic() - t0
        pool.report_success(e1)
        pool.report_success(e2)
        return t1, t2

    t1, t2 = asyncio.run(scenario())
    assert t1 < 0.04
    assert t2 >= 0.045, 'second acquire on the same egress must be staggered'


def test_pause_reason_reported_to_reason_aware_callback_and_safe_for_one_arg():
    one_arg: list[float] = []
    two_arg: list[tuple[float, str]] = []

    def aware(seconds: float, reason: str = '') -> None:
        two_arg.append((seconds, reason))
    aware._accepts_reason = True  # type: ignore[attr-defined]

    err = type('ConnectionClosedBeforeAudio', (RuntimeError,), {})('closed 1006')
    err.close_code = 1006
    reason = edge_warp._short_pause_reason(err)
    assert reason == 'close 1006'

    edge_warp._notify_rate_limit(types.SimpleNamespace(on_rate_limited=one_arg.append), 2.0, reason)
    edge_warp._notify_rate_limit(types.SimpleNamespace(on_rate_limited=aware), 2.0, reason)
    assert one_arg == [2.0]
    assert two_arg == [(2.0, 'close 1006')]


def test_process_tts_runs_edge_warp_one_line_per_request(tmp_path, monkeypatch):
    from backend.app import main, segment_tts
    from backend.app.models import ProcessingRequest

    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)
    monkeypatch.setattr(segment_tts, '_media_tool', lambda name: None)
    monkeypatch.setattr(
        segment_tts, 'smart_edge_groups',
        lambda segments, voice_of, **kwargs: [[i] for i in range(len(segments))],
    )
    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: True)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)

    line_requests: list[str] = []

    async def fake_line(text, out_path, **kwargs):
        line_requests.append(text)
        from pathlib import Path
        Path(out_path).write_bytes(FRAME * 10)
        return {
            'provider': 'edge_warp', 'voice': kwargs['voice_lock'].voice_id, 'path': out_path,
            'cached': False, 'trimmed': True, 'clip_seconds': 0.5,
        }

    monkeypatch.setattr(tts_service, 'synthesize_line_async', fake_line)

    pid = 'warp-per-line-khmer'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:01:00',
        'target_language': 'Khmer',
        'segments': [
            {
                'id': f's{i + 1}', 'start': float(i), 'end': float(i) + 0.9,
                'speaker': 'Speaker 1' if i % 2 == 0 else 'Speaker 2',
                'gender': 'Male' if i % 2 == 0 else 'Female',
                'text': f'src {i}',
                'translation': f'សួស្តី {i + 1}។',
            }
            for i in range(9)
        ],
        'audio_segments': [],
    }
    try:
        req = ProcessingRequest(
            project_id=pid, target_language='Khmer', tts_provider='edge_warp',
            voice='mixed', acting=False,
        )
        result = asyncio.run(main.process_tts(req))['result']
    finally:
        main.projects.pop(pid, None)

    assert len(line_requests) == 9, 'when lines are not batched, each one stays its own request'
    assert [e['id'] for e in result['segments']] == [f's{i + 1}' for i in range(9)]


def test_process_tts_batches_edge_warp_same_voice_lines(tmp_path, monkeypatch):
    from backend.app import main, segment_tts
    from backend.app.models import ProcessingRequest

    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)
    monkeypatch.setattr(segment_tts, '_media_tool', lambda name: None)
    connectors = []
    fake_connector_factory(monkeypatch, connectors)

    group_calls: list[list[str]] = []
    line_calls: list[str] = []

    async def fake_group(lines, out_paths, **kwargs):
        group_calls.append(list(lines))
        from pathlib import Path
        results = []
        for _text, out_path in zip(lines, out_paths):
            Path(out_path).write_bytes(FRAME * 10)
            results.append({
                'provider': 'edge_warp', 'voice': kwargs['voice_lock'].voice_id,
                'path': out_path, 'cached': False, 'trimmed': True, 'clip_seconds': 0.5,
            })
        return results

    async def fake_line(text, out_path, **kwargs):
        line_calls.append(text)
        raise AssertionError('batched lines must not be synthesized one by one')

    monkeypatch.setattr(tts_service, 'synthesize_group_async', fake_group)
    monkeypatch.setattr(tts_service, 'synthesize_line_async', fake_line)

    pid = 'warp-batched-khmer'
    lines = [f'សួស្តី {i + 1}។' for i in range(6)]
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:01:00',
        'target_language': 'Khmer',
        'segments': [
            {
                'id': f's{i + 1}', 'start': float(i), 'end': float(i) + 0.9,
                'speaker': 'Speaker 1', 'gender': 'Male', 'text': f'src {i}',
                'translation': lines[i],
            }
            for i in range(6)
        ],
        'audio_segments': [],
    }
    try:
        req = ProcessingRequest(
            project_id=pid, target_language='Khmer', tts_provider='edge_warp',
            voice='Male Voice A', acting=False,
        )
        result = asyncio.run(main.process_tts(req))['result']
    finally:
        main.projects.pop(pid, None)

    assert group_calls == [lines], 'same-voice Khmer lines must be batched into one synth group'
    assert line_calls == []
    assert [e['id'] for e in result['segments']] == [f's{i + 1}' for i in range(6)]


def test_reachable_egress_count_ignores_closed_bridge_and_proxy(monkeypatch):
    entries = edge_warp.parse_egress_specs([
        'warp-a=socks5://127.0.0.1:41001', 'chrome-bridge', 'warp-b=socks5://127.0.0.1:41002',
    ])
    monkeypatch.setattr(edge_warp, 'resolve_egress_list', lambda: entries)
    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: proxy.endswith('41001'))
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: False)
    assert asyncio.run(edge_warp.reachable_egress_count()) == 1
    monkeypatch.setattr(edge_bridge, 'bridge_available', lambda: True)
    assert asyncio.run(edge_warp.reachable_egress_count()) == 2
