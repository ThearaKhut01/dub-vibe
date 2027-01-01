"""Chrome VPN bridge: request frames, WS hub, worker selection, lifecycle."""
from __future__ import annotations

import asyncio
import base64
import json
import types

import pytest

from backend.app import edge_bridge


def _fake_protocol():
    return types.SimpleNamespace(
        wss_url='wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1?TrustedClientToken=T',
        sec_ms_gec_version='1-143.0.3650.75',
        generate_sec_ms_gec=lambda: 'ABC123',
        connect_id=lambda: 'cid-0001',
        date_to_string=lambda: 'Wed Dec 31 2026 00:00:00 GMT+0000',
        mkssml=lambda cfg, text: f'<speak><voice name="{cfg.voice}">{text}</voice></speak>',
        ssml_headers_plus_data=lambda rid, ts, ssml: f'X-RequestId:{rid}\r\nPath:ssml\r\n\r\n{ssml}',
        remove_incompatible_characters=lambda text: text,
        split_text_by_byte_length=lambda data, limit: [data[i:i + limit] for i in range(0, len(data), limit)],
    )


def test_build_tts_requests_frames_voice_expansion_and_split():
    protocol = _fake_protocol()
    requests = edge_bridge.build_tts_requests(
        'Hello world', 'km-KH-PisethNeural', '+0%', '+0Hz', '+0%',
        protocol=protocol, gec_token='TOKEN1',
    )
    assert len(requests) == 1
    request = requests[0]
    assert 'Sec-MS-GEC=TOKEN1' in request['wsUrl']
    assert 'ConnectionId=cid-0001' in request['wsUrl']
    assert 'Path:speech.config' in request['speechConfig']
    assert 'Path:ssml' in request['ssml']
    assert 'Microsoft Server Speech Text to Speech Voice (km-KH, PisethNeural)' in request['ssml']
    assert 'Hello world' in request['ssml']

    long_requests = edge_bridge.build_tts_requests(
        'A' * 10_000, 'en-US-AriaNeural', protocol=protocol, gec_token='TOKEN2',
    )
    assert len(long_requests) == 3
    assert all('Sec-MS-GEC=TOKEN2' in item['wsUrl'] for item in long_requests)


def test_bridge_spec_helpers_and_status_before_start(monkeypatch, tmp_path):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(edge_bridge, 'bridge_server', edge_bridge.ChromeBridgeServer(port=0))
    status = edge_bridge.bridge_status()
    assert status['running'] is False
    assert status['worker_count'] == 0
    assert status['error'] is None
    assert edge_bridge.bridge_available() is False
    assert edge_bridge.maybe_autostart()['running'] is False


def test_bridge_server_roundtrip_audio_and_least_loaded(monkeypatch, tmp_path):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        edge_bridge, 'build_tts_requests',
        lambda text, voice, rate='+0%', pitch='+0Hz', volume='+0%': [{
            'wsUrl': 'wss://speech.platform.bing.com/test',
            'speechConfig': 'config',
            'ssml': f'ssml:{text}',
        }],
    )
    server = edge_bridge.ChromeBridgeServer(port=0)
    assert server.start(timeout=5.0) is True
    try:
        assert server.running is True
        status = server.status()
        assert status['port'] > 0

        async def scenario():
            import aiohttp

            audio_payload = b'ID3' + b'\x01' * 200
            received: list[dict] = []
            async with aiohttp.ClientSession() as session:
                ws_a = await session.ws_connect(f'ws://127.0.0.1:{server.port}/bridge')
                ws_b = await session.ws_connect(f'ws://127.0.0.1:{server.port}/')
                await ws_a.send_str(json.dumps({
                    'type': 'hello', 'workerId': 'worker-a', 'country': 'us', 'ip': '1.1.1.1',
                }))
                await ws_b.send_str(json.dumps({
                    'type': 'hello', 'workerId': 'worker-b', 'country': 'DE', 'ip': '2.2.2.2',
                }))
                for _ in range(100):
                    if server.status()['worker_count'] == 2:
                        break
                    await asyncio.sleep(0.02)
                assert server.status()['worker_count'] == 2
                assert server.has_worker() is True

                async def worker_loop(ws, worker_id):
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        payload = json.loads(message.data)
                        if payload.get('type') != 'tts_req':
                            continue
                        received.append({'worker': worker_id, **payload})
                        await ws.send_str(json.dumps({
                            'type': 'tts_res', 'id': payload['id'], 'ok': True,
                            'audioBase64': base64.b64encode(audio_payload).decode('ascii'),
                            'elapsedMs': 42,
                        }))

                tasks = [
                    asyncio.create_task(worker_loop(ws_a, 'worker-a')),
                    asyncio.create_task(worker_loop(ws_b, 'worker-b')),
                ]
                first, second = await asyncio.gather(
                    server.synthesize('hello', 'en-US-AriaNeural'),
                    server.synthesize('world', 'en-US-AriaNeural'),
                )
                assert first == audio_payload
                assert second == audio_payload
                assert sorted(item['worker'] for item in received) == ['worker-a', 'worker-b']
                snapshot = {worker['worker_id']: worker for worker in server.status()['workers']}
                assert set(snapshot) == {'worker-a', 'worker-b'}
                assert snapshot['worker-a']['country'] == 'US'
                assert snapshot['worker-a']['ip'] == '1.1.1.1'
                assert snapshot['worker-b']['country'] == 'DE'
                assert all(worker['served'] == 1 for worker in snapshot.values())
                for task in tasks:
                    task.cancel()
                await ws_a.close()
                await ws_b.close()

        asyncio.run(scenario())
    finally:
        server.stop()
    assert server.running is False


def test_bridge_server_reports_worker_error_and_no_worker(monkeypatch, tmp_path):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    monkeypatch.setattr(
        edge_bridge, 'build_tts_requests',
        lambda text, voice, rate='+0%', pitch='+0Hz', volume='+0%': [{
            'wsUrl': 'wss://example.invalid', 'speechConfig': 'c', 'ssml': 's',
        }],
    )
    server = edge_bridge.ChromeBridgeServer(port=0)
    assert server.start(timeout=5.0) is True
    try:
        with pytest.raises(edge_bridge.ChromeBridgeUnavailableError):
            asyncio.run(server.synthesize('hello', 'en-US-AriaNeural'))

        async def scenario():
            import aiohttp

            async with aiohttp.ClientSession() as session:
                ws = await session.ws_connect(f'ws://127.0.0.1:{server.port}/')

                async def respond():
                    async for message in ws:
                        if message.type != aiohttp.WSMsgType.TEXT:
                            continue
                        payload = json.loads(message.data)
                        if payload.get('type') == 'tts_req':
                            await ws.send_str(json.dumps({
                                'type': 'tts_res', 'id': payload['id'],
                                'ok': False, 'error': 'HTTP 403 from Edge',
                            }))
                            return

                responder = asyncio.create_task(respond())
                with pytest.raises(edge_bridge.ChromeBridgeError, match='HTTP 403'):
                    await server.synthesize('hello', 'en-US-AriaNeural')
                await responder
                await ws.close()

        asyncio.run(scenario())
    finally:
        server.stop()


def test_bridge_server_bind_error_is_reported(tmp_path, monkeypatch):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    first = edge_bridge.ChromeBridgeServer(port=0)
    assert first.start(timeout=5.0) is True
    try:
        second = edge_bridge.ChromeBridgeServer(port=first.port)
        assert second.start(timeout=3.0) is False
        err = second.status()['error'] or ''
        assert 'already in use' in err
        # Must never double-wrap the "Could not start Chrome bridge..." prefix.
        assert err.count('Could not start Chrome bridge') == 1
    finally:
        first.stop()


def test_bridge_server_falls_back_when_default_port_is_occupied(tmp_path, monkeypatch):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    blocker = edge_bridge.ChromeBridgeServer(port=0)
    assert blocker.start(timeout=5.0) is True
    try:
        monkeypatch.setattr(edge_bridge, 'bridge_port', lambda: blocker.port)
        monkeypatch.setattr(edge_bridge, 'BRIDGE_FALLBACK_PORTS', (blocker.port + 1, blocker.port + 2))
        fallback = edge_bridge.ChromeBridgeServer()
        assert fallback.start(timeout=5.0) is True
        try:
            assert fallback.port != blocker.port
            cfg = json.loads((tmp_path / 'data' / 'chrome_bridge_extension' / 'bridge_config.json').read_text(encoding='utf-8'))
            assert cfg['port'] == fallback.port
            assert cfg['url'] == f'ws://127.0.0.1:{fallback.port}'
        finally:
            fallback.stop()
    finally:
        blocker.stop()


def test_extension_files_bundled_and_copied(tmp_path, monkeypatch):
    monkeypatch.setattr(edge_bridge, 'get_storage_dir', lambda *parts: tmp_path.joinpath(*parts))
    target = edge_bridge.ensure_extension_dir()
    for name in ('manifest.json', 'background.js', 'offscreen.html', 'offscreen.js', 'popup.html', 'popup.js'):
        assert (target / name).is_file(), f'missing bundled extension file {name}'
    manifest = json.loads((target / 'manifest.json').read_text(encoding='utf-8'))
    assert manifest['manifest_version'] == 3
    assert manifest['background']['service_worker'] == 'background.js'
