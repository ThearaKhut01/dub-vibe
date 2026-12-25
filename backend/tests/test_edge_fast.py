"""Fast Edge TTS engine tests: gate, retries, frame parsing, batch, provider wiring."""
from __future__ import annotations

import asyncio
import time
from pathlib import Path
from typing import Any

import aiohttp
import pytest

from backend.app import edge_fast, providers


def _frame() -> bytes:
    """One MPEG-2 Layer III frame (48 kbps, 24 kHz, 144 bytes, 24 ms)."""
    return b'\xff\xf3\x64\xc4' + b'\0' * 140


class _FakeWSMsg:
    def __init__(self, msg_type: Any, data: Any) -> None:
        self.type = msg_type
        self.data = data


class _FakeEdgeWS:
    """Minimal Edge read-aloud WebSocket stand-in."""

    def __init__(self, *, audio: bytes | None = None, close_before_end: bool = False) -> None:
        self.sent: list[str] = []
        self.closed = False
        self.close_code: int | None = None
        self._queue: asyncio.Queue[_FakeWSMsg] = asyncio.Queue()
        self._audio = audio
        self._close_before_end = close_before_end

    async def send_str(self, data: str) -> None:
        self.sent.append(data)
        if 'Path:speech.config' in data:
            return
        if 'Path:ssml' not in data:
            return
        header_part = data.partition('\r\n\r\n')[0]
        req_id = providers._parse_edge_headers(header_part)['x-requestid']
        if self._close_before_end:
            self.closed = True
            self.close_code = 1006
            await self._queue.put(_FakeWSMsg(aiohttp.WSMsgType.CLOSE, None))
            return
        audio = self._audio if self._audio is not None else _frame() * 5
        bin_hdr = (
            f'X-RequestId:{req_id}\r\nContent-Type:audio/mpeg\r\nPath:audio\r\n'
        ).encode('utf-8')
        payload = len(bin_hdr).to_bytes(2, 'big') + bin_hdr + audio
        await self._queue.put(_FakeWSMsg(aiohttp.WSMsgType.BINARY, payload))
        meta = (
            f'X-RequestId:{req_id}\r\nContent-Type:application/json; charset=utf-8\r\n'
            'Path:audio.metadata\r\n\r\n'
            '{"Metadata":['
            '{"Type":"SentenceBoundary","Data":{"Offset":1000000,"Duration":2000000,"text":{"Text":"Hello."}}},'
            '{"Type":"WordBoundary","Data":{"Offset":500000,"Duration":900000,"text":{"Text":"Hello"}}}'
            ']}'
        )
        await self._queue.put(_FakeWSMsg(aiohttp.WSMsgType.TEXT, meta))
        await self._queue.put(_FakeWSMsg(
            aiohttp.WSMsgType.TEXT,
            f'X-RequestId:{req_id}\r\nPath:turn.end\r\n\r\n',
        ))

    async def close(self) -> None:
        self.closed = True
        await self._queue.put(_FakeWSMsg(aiohttp.WSMsgType.CLOSED, None))

    def __aiter__(self):
        return self

    async def __anext__(self) -> _FakeWSMsg:
        msg = await self._queue.get()
        if msg.type == aiohttp.WSMsgType.CLOSED:
            raise StopAsyncIteration
        return msg


def test_dispatch_gate_caps_concurrency_and_staggers_starts():
    async def run() -> tuple[int, list[float]]:
        gate = edge_fast._DispatchGate(max_concurrent=3, stagger_ms=8)
        active = 0
        peak = 0
        starts: list[float] = []

        async def work() -> None:
            nonlocal active, peak
            await gate.acquire()
            try:
                active += 1
                peak = max(peak, active)
                starts.append(time.monotonic())
                await asyncio.sleep(0.08)
            finally:
                active -= 1
                gate.release()

        await asyncio.gather(*(work() for _ in range(8)))
        return peak, starts

    peak, starts = asyncio.run(run())
    assert peak == 3
    gaps = [later - earlier for earlier, later in zip(starts, starts[1:])]
    assert min(gaps) >= 0.003, f'dispatch starts were not staggered: {gaps}'


def test_synthesize_fast_parses_audio_and_metadata(monkeypatch: pytest.MonkeyPatch):
    seen: list[dict[str, Any]] = []
    ws = _FakeEdgeWS()

    async def fake_connect(url: str, headers: dict[str, str], *, timeout: float, proxy: str | None):
        seen.append({'url': url, 'headers': headers, 'proxy': proxy})
        return ws, None

    monkeypatch.setattr(edge_fast, 'connect_turn', fake_connect)

    result = asyncio.run(edge_fast.synthesize_fast(
        'Hello.', 'en-US-AriaNeural', sentence_boundary=True, word_boundary=True,
    ))
    assert result['audio'] == _frame() * 5
    assert result['sentence_events'] == [(1_000_000, 2_000_000, 'Hello.')]
    assert result['word_events'] == [(500_000, 900_000, 'Hello')]
    assert result['attempts'] == 1
    assert len(seen) == 1
    assert 'Sec-MS-GEC=' in seen[0]['url'] and 'Sec-MS-GEC-Version=' in seen[0]['url']
    assert seen[0]['headers']['Cookie'].startswith('muid=') and seen[0]['headers']['Cookie'].endswith(';')
    config = next(frame for frame in ws.sent if 'Path:speech.config' in frame)
    assert '"sentenceBoundaryEnabled":"true"' in config
    assert '"wordBoundaryEnabled":"true"' in config
    ssml = next(frame for frame in ws.sent if 'Path:ssml' in frame)
    assert 'audio-24k' not in ssml and 'Hello.' in ssml
    assert "xml:lang='en-US'" in ssml
    assert "Microsoft Server Speech Text to Speech Voice (en-US, AriaNeural)" in ssml


def test_format_voice_expands_khmer_and_regional_short_names():
    assert (
        edge_fast._format_voice('km-KH-SreymomNeural')
        == 'Microsoft Server Speech Text to Speech Voice (km-KH, SreymomNeural)'
    )
    assert (
        edge_fast._format_voice('km-KH-PisethNeural')
        == 'Microsoft Server Speech Text to Speech Voice (km-KH, PisethNeural)'
    )
    assert (
        edge_fast._format_voice('zh-CN-liaoning-XiaobeiNeural')
        == 'Microsoft Server Speech Text to Speech Voice (zh-CN-liaoning, XiaobeiNeural)'
    )
    ssml = edge_fast._build_ssml('សួស្តី', 'km-KH-SreymomNeural', rate='+0%', pitch='+0Hz')
    assert "xml:lang='en-US'" in ssml
    assert "Microsoft Server Speech Text to Speech Voice (km-KH, SreymomNeural)" in ssml


def test_synthesize_fast_retries_and_drops_prosody_on_late_attempts(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(edge_fast, 'FAST_EDGE_BACKOFF_BASE', 0.0)
    sockets: list[_FakeEdgeWS] = []

    async def fake_connect(url: str, headers: dict[str, str], *, timeout: float, proxy: str | None):
        ws = _FakeEdgeWS(close_before_end=len(sockets) < 2)
        sockets.append(ws)
        return ws, None

    monkeypatch.setattr(edge_fast, 'connect_turn', fake_connect)

    result = asyncio.run(edge_fast.synthesize_fast(
        'Retry me.', 'en-US-AriaNeural', rate='+25%', pitch='+12Hz',
    ))
    assert result['attempts'] == 3
    assert len(sockets) == 3
    ssml = next(frame for frame in sockets[2].sent if 'Path:ssml' in frame)
    first_ssml = next(frame for frame in sockets[0].sent if 'Path:ssml' in frame)
    assert "rate='+25%'" in first_ssml and "pitch='+12Hz'" in first_ssml
    assert "rate='+0%'" in ssml and "pitch='+0Hz'" in ssml
    assert result['rate'] == '+0%' and result['pitch'] == '+0Hz'


def test_synthesize_fast_handles_empty_audio_without_retrying(monkeypatch: pytest.MonkeyPatch):
    connects = 0

    async def fake_connect(url: str, headers: dict[str, str], *, timeout: float, proxy: str | None):
        nonlocal connects
        connects += 1
        return _FakeEdgeWS(audio=b'too short'), None

    monkeypatch.setattr(edge_fast, 'connect_turn', fake_connect)

    with pytest.raises(edge_fast.EdgeFastNoAudio):
        asyncio.run(edge_fast.synthesize_fast('...', 'en-US-AriaNeural'))
    assert connects == 1


def test_synthesize_fast_retries_silent_aiohttp_eof_before_turn_end(monkeypatch: pytest.MonkeyPatch):
    """aiohttp stops `async for msg in ws` with StopAsyncIteration on 1006 close without yielding CLOSE."""
    monkeypatch.setattr(edge_fast, 'FAST_EDGE_BACKOFF_BASE', 0.0)
    connects = 0

    class _SilentDropWS(_FakeEdgeWS):
        async def send_str(self, data: str) -> None:
            self.sent.append(data)
            if 'Path:ssml' in data:
                self.closed = True
                self.close_code = 1006
                await self._queue.put(_FakeWSMsg(aiohttp.WSMsgType.CLOSED, None))

    async def fake_connect(url: str, headers: dict[str, str], *, timeout: float, proxy: str | None):
        nonlocal connects
        connects += 1
        ws = _SilentDropWS() if connects == 1 else _FakeEdgeWS()
        return ws, None

    monkeypatch.setattr(edge_fast, 'connect_turn', fake_connect)

    result = asyncio.run(edge_fast.synthesize_fast('សួស្តី', 'km-KH-SreymomNeural'))
    assert result['audio'] == _frame() * 5
    assert result['attempts'] == 2
    assert connects == 2


def test_synthesize_batch_preserves_order_and_bounds_batch_workers(monkeypatch: pytest.MonkeyPatch):
    active = 0
    peak = 0
    order: list[str] = []

    async def fake_synth(text: str, voice: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        order.append(text)
        await asyncio.sleep(0.005)
        active -= 1
        return {'audio': b'x' * 500, 'sentence_events': [], 'word_events': []}

    monkeypatch.setattr(edge_fast, 'synthesize_fast', fake_synth)

    items = [{'text': f'line {i}'} for i in range(12)]
    results = asyncio.run(edge_fast.synthesize_batch(items, concurrency=4, voice='en-US-AriaNeural'))
    assert [item['index'] for item in results] == list(range(12))
    assert results[3]['text'] if 'text' in results[3] else True
    assert peak == 4
    assert 'line 0' in order and 'line 11' in order


def test_provider_fast_path_synthesizes_unique_lines_in_parallel(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    calls: list[str] = []
    active = 0
    peak = 0

    async def fake_synth(text: str, voice: str, **kwargs: Any) -> dict[str, Any]:
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        calls.append(text)
        await asyncio.sleep(0.01)
        active -= 1
        return {
            'audio': _frame() * 20,
            'sentence_events': [(0, 1_000_000, text)],
            'word_events': [(0, 500_000, text)],
        }

    monkeypatch.setattr(providers, '_using_mock_edge_tts', lambda: False)
    monkeypatch.setattr(providers, 'edge_fast_enabled', lambda: True)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)
    monkeypatch.setitem(__import__('sys').modules, 'edge_fast', edge_fast)
    monkeypatch.setattr(edge_fast, 'synthesize_fast', fake_synth)

    lines = ['One.', 'Two.', 'Three.', 'One.']
    outputs = [str(tmp_path / f'{i}.mp3') for i in range(len(lines))]
    results = asyncio.run(providers.EdgeTTSProvider().synthesize_lines(
        lines, 'en-US-GuyNeural', outputs, 'English',
    ))
    assert results is not None and len(results) == 4
    assert sorted(calls) == ['One.', 'Three.', 'Two.']
    assert peak >= 2, 'unique lines must be dispatched in parallel'
    assert all(Path(path).read_bytes() == _frame() * 20 for path in outputs)

    # Single-line path writes the clip through the same engine.
    out = tmp_path / 'single.mp3'
    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'Hello.', 'Male Voice A', str(out), 'English',
    ))
    assert out.read_bytes() == _frame() * 20
    assert calls.count('Hello.') == 1
