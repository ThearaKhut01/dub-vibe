"""Verification for Edge TTS throughput optimizations:
- voice-bucketed Smart Edge batching across alternating dialogue
- timeline-ordered output & per-segment character attribution
- per-proxy cooldown isolation and health-aware rotation
- shared aiohttp.TCPConnector reuse per event loop
- decoder-free MP3 duration & audio check without spawning ffprobe
"""
from __future__ import annotations

import asyncio
import sys
import types
from pathlib import Path

import aiohttp
import pytest
from aiohttp import client_exceptions

from backend.app import main, providers, segment_tts, tts_service
from backend.app.models import ProcessingRequest


async def _no_sleep(_seconds: float) -> None:
    return None


def _frame() -> bytes:
    """One MPEG-2 Layer III frame (48 kbps, 24 kHz, 144 bytes, 24 ms)."""
    return b'\xff\xf3\x64\xc4' + b'\0' * 140


def test_smart_edge_groups_buckets_alternating_dialogue_by_voice():
    segments = [
        {'id': f's{i}', 'start': float(i), 'end': float(i) + 0.8,
         'speaker': 'Speaker 1' if i % 2 == 0 else 'Speaker 2',
         'translation': f'Line {i}.'}
        for i in range(10)
    ]
    voices = {'Speaker 1': 'Male Voice A', 'Speaker 2': 'Female Voice B'}
    groups = segment_tts.smart_edge_groups(
        segments, lambda idx: voices[segments[idx]['speaker']],
    )
    assert groups == [[0, 2, 4, 6, 8], [1, 3, 5, 7, 9]]


def test_voice_bucketed_dub_preserves_timeline_order_and_speakers(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)
    monkeypatch.setattr(segment_tts, '_media_tool', lambda name: None)

    recorded_batches: list[list[str]] = []

    async def fake_group(lines, out_paths, **kwargs):
        recorded_batches.append(list(lines))
        for p in out_paths:
            Path(p).write_bytes(_frame() * 20)
        return [
            {'provider': 'edge', 'voice': kwargs['voice_pref'], 'path': p,
             'cached': False, 'trimmed': True, 'clip_seconds': 0.48}
            for p in out_paths
        ]

    monkeypatch.setattr(tts_service, 'synthesize_group_async', fake_group)

    pid = 'bucket-order'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:01:00',
        'target_language': 'English',
        'characters': {
            'Alice': {'voice': 'Female Voice B'},
            'Bob': {'voice': 'Male Voice A'},
            'Charlie': {'voice': 'Male Voice A'},
        },
        'segments': [
            {'id': 's1', 'start': 0.0, 'end': 1.0, 'speaker': 'Alice', 'gender': 'Female', 'text': 'a', 'translation': 'Hello.'},
            {'id': 's2', 'start': 1.0, 'end': 2.0, 'speaker': 'Bob', 'gender': 'Male', 'text': 'b', 'translation': 'Hi.'},
            {'id': 's3', 'start': 2.0, 'end': 3.0, 'speaker': 'Alice', 'gender': 'Female', 'text': 'c', 'translation': 'How are you?'},
            {'id': 's4', 'start': 3.0, 'end': 4.0, 'speaker': 'Charlie', 'gender': 'Male', 'text': 'd', 'translation': 'Good.'},
        ],
        'audio_segments': [],
    }
    try:
        req = ProcessingRequest(
            project_id=pid, target_language='English', tts_provider='edge',
            voice='Male Voice A', acting=False,
        )
        result = asyncio.run(main.process_tts(req))['result']
    finally:
        main.projects.pop(pid, None)

    # 2 batches total (Female + Male) instead of 4 single-line requests.
    assert len(recorded_batches) == 2
    assert [e['id'] for e in result['segments']] == ['s1', 's2', 's3', 's4']
    # Charlie shares Male Voice A with Bob, yet keeps his own character label.
    assert [e['character'] for e in result['segments']] == ['Alice', 'Bob', 'Alice', 'Charlie']


def test_per_proxy_cooldown_skips_throttled_proxy_without_global_pause(monkeypatch, tmp_path):
    monkeypatch.setenv('EDGE_TTS_PROXIES', 'http://p1:8080, http://p2:8080')
    providers.edge_proxies.reset()
    providers.edge_cooldown.reset()

    seen: list[str | None] = []

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            self.proxy = kwargs.get('proxy')
            seen.append(self.proxy)

        async def save(self, path: str) -> None:
            if self.proxy == 'http://p1:8080':
                raise client_exceptions.WSServerHandshakeError(None, (), status=429, message='429')
            Path(path).write_bytes(_frame() * 20)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _p: True)

    # First call hits p1 (429 -> marks p1 cooled down), rotates to p2 (succeeds).
    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
    ))
    # Second call immediately picks p2 because p1 is still cooling down.
    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'world', 'Male Voice A', str(tmp_path / 'b.mp3'), 'English',
    ))

    assert seen == ['http://p1:8080', 'http://p2:8080', 'http://p2:8080']
    assert providers.edge_proxies.remaining_for('http://p1:8080') > 0
    assert providers.edge_proxies.remaining_for('http://p2:8080') == 0
    assert providers.edge_cooldown.remaining() == 0


def test_shared_connector_is_reused_across_requests_on_same_loop(monkeypatch, tmp_path):
    connectors: list[object] = []

    class Communicate:
        def __init__(self, text: str, voice: str, *, connector=None, **kwargs) -> None:
            connectors.append(connector)

        async def save(self, path: str) -> None:
            Path(path).write_bytes(_frame() * 20)

    monkeypatch.delenv('EDGE_TTS_PROXIES', raising=False)
    providers.edge_proxies.reset()
    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _p: True)

    async def run_two():
        prov = providers.EdgeTTSProvider()
        await prov.synthesize('one', 'Male Voice A', str(tmp_path / '1.mp3'), 'English')
        await prov.synthesize('two', 'Male Voice A', str(tmp_path / '2.mp3'), 'English')

    asyncio.run(run_two())

    assert len(connectors) == 2
    assert isinstance(connectors[0], aiohttp.TCPConnector)
    assert connectors[0] is connectors[1]


def test_mp3_duration_and_has_audio_skip_ffprobe(monkeypatch, tmp_path):
    def boom(*_args, **_kwargs):
        raise AssertionError('ffprobe must not be spawned for a readable MP3')

    monkeypatch.setattr(tts_service.subprocess, 'run', boom)

    clip = tmp_path / 'clip.mp3'
    clip.write_bytes(_frame() * 50)  # 50 * 24 ms = 1.20 s

    assert tts_service._has_audio(clip) is True
    assert tts_service._audio_seconds(str(clip)) == pytest.approx(1.2, abs=1e-4)

    # A Xing-only header frame has zero audio.
    xing = b'\xff\xf3\x64\xc4' + b'\0' * 17 + b'Xing' + b'\0' * 119
    empty = tmp_path / 'empty.mp3'
    empty.write_bytes(xing)
    assert tts_service._has_audio(empty) is False
    assert tts_service._audio_seconds(str(empty)) is None
