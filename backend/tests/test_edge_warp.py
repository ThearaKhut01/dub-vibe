"""Edge TTS (WARP): separate proxied engine, routing, cache, retries, reconnect."""
from __future__ import annotations

import asyncio
import sys
import types

import pytest

from backend.app import edge_warp, providers, tts_service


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
