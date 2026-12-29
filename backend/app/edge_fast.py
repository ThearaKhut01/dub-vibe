"""Fast Edge TTS engine: parallel direct WebSocket turns, TurboDubber-style.

Each turn opens a short-lived WSS connection to Microsoft's Edge read-aloud
endpoint with a fresh v2 ``Sec-MS-GEC`` token and ``muid`` cookie, sends the
speech config plus one SSML frame, and reads the MP3 frames until ``turn.end``.
Turns pass through one shared dispatch gate:

  * ``DUBVIBE_EDGE_FAST_CONCURRENCY`` (default 14) turns in flight at once
  * ``DUBVIBE_EDGE_FAST_STAGGER_MS`` (default 15 ms) between dispatch starts
  * 4 attempts per turn with 250 ms * attempt backoff; attempts 3-4 drop
    prosody rate/pitch back to ``+0%`` / ``+0Hz``
  * 20 s per-attempt timeout and a >400 byte audio floor
  * ``DUBVIBE_EDGE_FAST=0`` reverts the provider to the legacy persistent path

Boundary metadata is off by default (the fast path does not need to cut clips);
subtitles request sentence/word metadata explicitly.
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import secrets
import time
import uuid
import weakref
from collections import deque
from contextlib import asynccontextmanager
from typing import Any, Callable
from xml.sax import saxutils as _saxutils

import aiohttp


@asynccontextmanager
async def _async_timeout(seconds: float):
    """Python 3.10+ compatible async timeout context manager."""
    if hasattr(asyncio, 'timeout'):
        async with asyncio.timeout(seconds):
            yield
    else:
        import async_timeout

        async with async_timeout.timeout(seconds):
            yield

FAST_EDGE_TIMEOUT = 20.0
FAST_EDGE_MAX_ATTEMPTS = 4
FAST_EDGE_MAX_CONCURRENT = 14
FAST_EDGE_DISPATCH_STAGGER_MS = 15.0
FAST_EDGE_BATCH_CONCURRENCY = 8
FAST_EDGE_OUTPUT_FORMAT = 'audio-24khz-48kbitrate-mono-mp3'
FAST_EDGE_MIN_AUDIO_BYTES = 400
FAST_EDGE_BACKOFF_BASE = 0.250

_EDGE_TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4'
_EDGE_WSS_URL = (
    'wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1'
    f'?TrustedClientToken={_EDGE_TRUSTED_CLIENT_TOKEN}'
)
_EDGE_WSS_DEFAULT_HEADERS = {
    'Pragma': 'no-cache',
    'Cache-Control': 'no-cache',
    'Origin': 'chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold',
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
        '(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0'
    ),
    'Accept-Encoding': 'gzip, deflate, br, zstd',
    'Accept-Language': 'en-US,en;q=0.9',
}
_XML_CONTROL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_XML_ENTITIES = {'"': '&quot;', "'": '&apos;'}
_SHORT_VOICE_RE = re.compile(r'^([a-z]{2,3})-([A-Z]{2,4})-(.+)$')


class EdgeFastClosedError(ConnectionError):
    """The socket closed before ``turn.end`` arrived."""

    def __init__(self, message: str, *, close_code: int | None = None) -> None:
        super().__init__(message)
        self.close_code = close_code


class EdgeFastNoAudio(RuntimeError):
    """The service finished a turn with no usable audio (text/voice verdict)."""


def _env_int(name: str, default: int, *, minimum: int = 1) -> int:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        return max(minimum, int(raw))
    except ValueError:
        return default


def _env_float(name: str, default: float, *, minimum: float = 0.0) -> float:
    raw = os.environ.get(name, '').strip()
    if not raw:
        return default
    try:
        return max(minimum, float(raw))
    except ValueError:
        return default


def fast_edge_enabled() -> bool:
    raw = os.environ.get('DUBVIBE_EDGE_FAST', '1').strip().lower()
    return raw not in ('0', 'false', 'off', 'no', 'legacy', 'slow')


def fast_edge_concurrency() -> int:
    return _env_int('DUBVIBE_EDGE_FAST_CONCURRENCY', FAST_EDGE_MAX_CONCURRENT, minimum=1)


def fast_edge_stagger_ms() -> float:
    return _env_float('DUBVIBE_EDGE_FAST_STAGGER_MS', FAST_EDGE_DISPATCH_STAGGER_MS, minimum=0.0)


def fast_edge_batch_concurrency() -> int:
    return _env_int('DUBVIBE_EDGE_FAST_BATCH', FAST_EDGE_BATCH_CONCURRENCY, minimum=1)


class _DispatchGate:
    """Bounded concurrency gate with a minimum stagger between dispatch starts.

    Slots are counted per attempt; the stagger spaces out arrivals so a burst
    of lines does not open a wall of sockets at the same instant.
    """

    def __init__(self, max_concurrent: int, stagger_ms: float) -> None:
        self.max_concurrent = max(1, int(max_concurrent))
        self.stagger_seconds = max(0.0, float(stagger_ms) / 1000.0)
        self._active = 0
        self._last_dispatch = 0.0
        self._waiters: deque[asyncio.Future[None]] = deque()
        self._timer: asyncio.Task[None] | None = None
        self._loop: asyncio.AbstractEventLoop | None = None

    @property
    def active(self) -> int:
        return self._active

    async def acquire(self) -> None:
        loop = asyncio.get_running_loop()
        self._loop = loop
        future: asyncio.Future[None] = loop.create_future()
        self._waiters.append(future)
        self._pump()
        try:
            await future
        except BaseException:
            # A slot handed over just before cancellation still has to be returned.
            if future.done() and not future.cancelled():
                self.release()
            raise

    def release(self) -> None:
        self._active = max(0, self._active - 1)
        self._pump()

    def _pump(self) -> None:
        loop = self._loop
        if loop is None or loop.is_closed():
            return
        while self._waiters and self._waiters[0].done():
            self._waiters.popleft()
        if self._timer is not None and not self._timer.done():
            return
        if self._active >= self.max_concurrent or not self._waiters:
            return
        now = loop.time()
        delay = self._last_dispatch + self.stagger_seconds - now
        if delay > 0:
            self._timer = loop.create_task(self._wake_after(delay))
            return
        future = self._waiters.popleft()
        if future.done():
            self._pump()
            return
        self._active += 1
        self._last_dispatch = now
        future.set_result(None)
        self._pump()

    async def _wake_after(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        finally:
            self._timer = None
        self._pump()

    def cancel_timer(self) -> None:
        if self._timer is not None and not self._timer.done():
            self._timer.cancel()
        self._timer = None


_GATES: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, _DispatchGate] = weakref.WeakKeyDictionary()
_SESSIONS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, aiohttp.ClientSession] = weakref.WeakKeyDictionary()
_GATE_CONFIG: tuple[int, float] = (FAST_EDGE_MAX_CONCURRENT, FAST_EDGE_DISPATCH_STAGGER_MS)


def _gate_for_running_loop() -> _DispatchGate:
    global _GATE_CONFIG
    loop = asyncio.get_running_loop()
    config = (fast_edge_concurrency(), fast_edge_stagger_ms())
    gate = _GATES.get(loop)
    if gate is None or _GATE_CONFIG != config:
        if gate is not None:
            gate.cancel_timer()
        gate = _DispatchGate(*config)
        _GATES[loop] = gate
        _GATE_CONFIG = config
    return gate


def _session_for_running_loop(timeout: float) -> aiohttp.ClientSession:
    loop = asyncio.get_running_loop()
    session = _SESSIONS.get(loop)
    if session is None or session.closed:
        connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300, keepalive_timeout=60)
        session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=timeout, sock_read=timeout),
        )
        _SESSIONS[loop] = session
    return session


def reset_fast_edge_state() -> None:
    """Drop gates (and their timers) for tests; cached sessions are left to GC."""
    for gate in list(_GATES.values()):
        gate.cancel_timer()
    _GATES.clear()
    global _GATE_CONFIG
    _GATE_CONFIG = (FAST_EDGE_MAX_CONCURRENT, FAST_EDGE_DISPATCH_STAGGER_MS)


async def close_fast_edge_sessions() -> None:
    """Close idle HTTP sessions (call on app shutdown if the loop is still running)."""
    for session in list(_SESSIONS.values()):
        try:
            if not session.closed:
                await session.close()
        except Exception:  # noqa: BLE001
            pass
    _SESSIONS.clear()


def _timestamp() -> str:
    return time.strftime('%a, %d %b %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)', time.gmtime())


def _generate_gec() -> tuple[str, str]:
    from .providers import _generate_sec_ms_gec

    return _generate_sec_ms_gec()


def _voice_language(voice: str) -> str:
    match = _SHORT_VOICE_RE.match(voice or '')
    if match:
        lang, region, _name = match.groups()
        return f'{lang}-{region}'
    return 'en-US'


def _format_voice(voice: str) -> str:
    """Convert short Edge voice IDs to the full SSML name Microsoft expects.

    Microsoft's Edge read-aloud endpoint returns 0 bytes (NoAudioReceived) for
    voices such as ``km-KH-SreymomNeural`` when sent the bare short ID instead
    of ``Microsoft Server Speech Text to Speech Voice (<locale>, <name>)``.
    """
    raw = str(voice or '').strip()
    if raw.startswith('Microsoft Server Speech'):
        return raw
    match = _SHORT_VOICE_RE.match(raw)
    if match:
        lang, region, name = match.groups()
        if '-' in name:
            subregion, short_name = name.rsplit('-', 1)
            region = f'{region}-{subregion}'
            name = short_name
        return f'Microsoft Server Speech Text to Speech Voice ({lang}-{region}, {name})'
    return raw


def _is_khmer_voice(voice: str) -> bool:
    raw = str(voice or '').strip().lower()
    return raw.startswith('km-kh-') or '(km-kh,' in raw


def escape_xml_for_ssml(text: str) -> str:
    """Strip invalid XML 1.0 control chars and escape &, <, >, ", '."""
    cleaned = _XML_CONTROL_RE.sub('', str(text or ''))
    return _saxutils.escape(cleaned, _XML_ENTITIES)


def speed_to_ssml_rate(speed: float, *, min_pct: int = -50, max_pct: int = 100) -> str:
    """Convert speed multiplier to SSML rate string: rate = (speed - 1) * 100 (1.1 -> +10%)."""
    pct = max(int(min_pct), min(int(max_pct), round((float(speed) - 1.0) * 100)))
    return f'{pct:+d}%'


def _build_ssml(text: str, voice: str, *, rate: str, pitch: str, volume: str = '+0%') -> str:
    escaped = escape_xml_for_ssml(text)
    full_voice = _format_voice(voice)
    if _is_khmer_voice(full_voice):
        # Default prosody prevents 0-byte Edge TTS responses on Khmer neural voices.
        rate, pitch, volume = '+0%', '+0Hz', '+0%'
    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
        f"<voice name='{full_voice}'>"
        f"<prosody pitch='{pitch}' rate='{rate}' volume='{volume}'>"
        f'{escaped}'
        '</prosody>'
        '</voice>'
        '</speak>'
    )


def _parse_headers(raw: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw.split('\r\n'):
        if ':' in line:
            key, value = line.split(':', 1)
            headers[key.strip().lower()] = value.strip()
    return headers


def _build_ws_url() -> str:
    gec, gec_version = _generate_gec()
    return (
        f'{_EDGE_WSS_URL}&ConnectionId={uuid.uuid4().hex}'
        f'&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={gec_version}'
    )


def _build_speech_config(*, sentence_boundary: bool, word_boundary: bool, output_format: str) -> str:
    sentence_flag = 'true' if sentence_boundary else 'false'
    word_flag = 'true' if word_boundary else 'false'
    return (
        f'X-Timestamp:{_timestamp()}\r\n'
        'Content-Type:application/json; charset=utf-8\r\n'
        'Path:speech.config\r\n\r\n'
        '{"context":{"synthesis":{"audio":{"metadataoptions":'
        f'{{"sentenceBoundaryEnabled":"{sentence_flag}","wordBoundaryEnabled":"{word_flag}"}},'
        f'"outputFormat":"{output_format}"'
        '}}}}'
    )


def _build_ssml_frame(text: str, voice: str, *, rate: str, pitch: str) -> tuple[str, str]:
    request_id = uuid.uuid4().hex
    frame = (
        f'X-RequestId:{request_id}\r\n'
        'Content-Type:application/ssml+xml\r\n'
        f'X-Timestamp:{_timestamp()}Z\r\n'
        'Path:ssml\r\n\r\n'
        f'{_build_ssml(text, voice, rate=rate, pitch=pitch)}'
    )
    return request_id, frame


def _parse_metadata(body: str, words: list[tuple[int, int, str]], sentences: list[tuple[int, int, str]]) -> None:
    try:
        payload = json.loads(body)
    except (ValueError, TypeError):
        return
    for item in payload.get('Metadata') or ():
        mtype = item.get('Type')
        if mtype not in ('SentenceBoundary', 'WordBoundary'):
            continue
        data = item.get('Data') or {}
        text_obj = data.get('text') or {}
        entry = (
            int(data.get('Offset', 0)),
            int(data.get('Duration', 0)),
            str(text_obj.get('Text', '')),
        )
        if mtype == 'SentenceBoundary':
            sentences.append(entry)
        else:
            words.append(entry)


async def connect_turn(url: str, headers: dict[str, str], *, timeout: float, proxy: str | None) -> tuple[Any, Any]:
    """Open one WSS turn. Returns (ws, owned_sock_session_or_None)."""
    proxy = proxy or None
    owned_session: aiohttp.ClientSession | None = None
    ws_proxy: str | None = proxy
    if proxy and proxy.lower().startswith(('socks5://', 'socks4://', 'socks5h://')):
        try:
            from aiohttp_socks import ProxyConnector  # type: ignore[import-not-found]
        except ImportError:
            ws_proxy = None
        else:
            owned_session = aiohttp.ClientSession(
                connector=ProxyConnector.from_url(proxy),
                timeout=aiohttp.ClientTimeout(total=None, sock_connect=timeout, sock_read=timeout),
            )
            ws_proxy = None
    session = owned_session or _session_for_running_loop(timeout)
    try:
        ws = await session.ws_connect(
            url,
            headers=headers,
            proxy=ws_proxy,
            heartbeat=None,
            timeout=aiohttp.ClientWSTimeout(ws_receive=timeout + 1.0, ws_close=2.0),
        )
    except BaseException:
        if owned_session is not None and not owned_session.closed:
            await owned_session.close()
        raise
    return ws, owned_session


async def _synthesize_once(
    text: str,
    voice: str,
    *,
    rate: str,
    pitch: str,
    sentence_boundary: bool,
    word_boundary: bool,
    timeout: float,
    proxy: str | None,
    output_format: str,
) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    ws: Any = None
    owned_session: Any = None
    audio = bytearray()
    sentences: list[tuple[int, int, str]] = []
    words: list[tuple[int, int, str]] = []
    close_error: Exception | None = None
    saw_turn_end = False
    try:
        async with _async_timeout(timeout):
            headers = dict(_EDGE_WSS_DEFAULT_HEADERS)
            headers['Cookie'] = f'muid={secrets.token_hex(16).upper()};'
            ws, owned_session = await connect_turn(
                _build_ws_url(), headers, timeout=timeout, proxy=proxy,
            )
            await ws.send_str(_build_speech_config(
                sentence_boundary=sentence_boundary,
                word_boundary=word_boundary,
                output_format=output_format,
            ))
            _, ssml_frame = _build_ssml_frame(text, voice, rate=rate, pitch=pitch)
            await ws.send_str(ssml_frame)
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    data = msg.data
                    if len(data) < 2:
                        continue
                    header_len = int.from_bytes(data[:2], 'big')
                    if 2 + header_len > len(data):
                        continue
                    headers_map = _parse_headers(data[2:2 + header_len].decode('utf-8', 'ignore'))
                    if headers_map.get('path', '').lower() == 'audio':
                        payload = data[2 + header_len:]
                        if payload:
                            audio.extend(payload)
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    header_part, _, body = msg.data.partition('\r\n\r\n')
                    headers_map = _parse_headers(header_part)
                    path = headers_map.get('path', '').lower()
                    if path == 'audio.metadata' and body:
                        _parse_metadata(body, words, sentences)
                    elif path == 'turn.end':
                        saw_turn_end = True
                        break
                elif msg.type in (
                    aiohttp.WSMsgType.CLOSE,
                    aiohttp.WSMsgType.CLOSING,
                    aiohttp.WSMsgType.CLOSED,
                ):
                    code = getattr(ws, 'close_code', None) or 1006
                    close_error = EdgeFastClosedError(
                        f'Edge WebSocket closed before turn.end (code {code})', close_code=code,
                    )
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    close_error = EdgeFastClosedError(
                        f'Edge WebSocket error before turn.end: {ws.exception()}', close_code=1006,
                    )
                    break
    finally:
        if ws is not None:
            try:
                if not getattr(ws, 'closed', False):
                    await ws.close()
            except BaseException:  # noqa: BLE001
                pass
        if owned_session is not None:
            try:
                if not owned_session.closed:
                    await owned_session.close()
            except BaseException:  # noqa: BLE001
                pass
    if close_error is not None:
        raise close_error
    if not saw_turn_end:
        # aiohttp's `async for msg in ws` stops with StopAsyncIteration on
        # CLOSE/CLOSED without yielding a CLOSE message; a socket that ends
        # before `turn.end` is a transient 1006 drop (retryable), never a
        # permanent text/voice NoAudio verdict.
        code = getattr(ws, 'close_code', None) or 1006
        raise EdgeFastClosedError(
            f'Edge WebSocket closed before turn.end (code {code})', close_code=code,
        )
    if len(audio) <= FAST_EDGE_MIN_AUDIO_BYTES:
        raise EdgeFastNoAudio(f'No audio was received from Edge TTS ({len(audio)} bytes).')
    return bytes(audio), sentences, words


async def synthesize_fast(
    text: str,
    voice: str,
    *,
    rate: str = '+0%',
    pitch: str = '+0Hz',
    sentence_boundary: bool = False,
    word_boundary: bool = False,
    timeout: float = FAST_EDGE_TIMEOUT,
    max_attempts: int = FAST_EDGE_MAX_ATTEMPTS,
    proxy: str | None = None,
    output_format: str = FAST_EDGE_OUTPUT_FORMAT,
    on_attempt_failed: Callable[[int, Exception], None] | None = None,
) -> dict[str, Any]:
    """Synthesize one turn with gate, stagger, retries and prosody fallback."""
    cleaned = str(text or '').strip()
    if not cleaned:
        raise ValueError('synthesize_fast: text is required')
    attempts = max(1, int(max_attempts))
    gate = _gate_for_running_loop()
    last_error: Exception | None = None
    for attempt in range(1, attempts + 1):
        khmer_voice = _is_khmer_voice(voice)
        use_rate = '+0%' if (khmer_voice or attempt >= 3) else rate
        use_pitch = '+0Hz' if (khmer_voice or attempt >= 3) else pitch
        await gate.acquire()
        error: Exception | None = None
        result: tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]] | None = None
        try:
            result = await _synthesize_once(
                cleaned, voice,
                rate=use_rate, pitch=use_pitch,
                sentence_boundary=bool(sentence_boundary),
                word_boundary=bool(word_boundary),
                timeout=timeout, proxy=proxy, output_format=output_format,
            )
        except EdgeFastNoAudio as err:
            error = err
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001 - retried or reported to caller
            error = err
        finally:
            gate.release()
        if error is None and result is not None:
            audio, sentences, words = result
            return {
                'audio': audio,
                'sentence_events': sentences,
                'word_events': words,
                'attempts': attempt,
                'rate': use_rate,
                'pitch': use_pitch,
                'voice': voice,
            }
        assert error is not None
        last_error = error
        if isinstance(error, EdgeFastNoAudio):
            # The service answered turn.end without audio: text/voice verdict.
            raise error
        if callable(on_attempt_failed):
            try:
                on_attempt_failed(attempt, error)
            except Exception:  # noqa: BLE001
                pass
        if attempt < attempts:
            await asyncio.sleep(FAST_EDGE_BACKOFF_BASE * attempt)
    assert last_error is not None
    raise last_error


async def synthesize_batch(
    items: list[dict[str, Any]],
    *,
    concurrency: int | None = None,
    **common: Any,
) -> list[dict[str, Any]]:
    """Synthesize items concurrently (bounded by batch concurrency and the shared gate).

    Each item is a dict of ``synthesize_fast`` kwargs. The result keeps input
    order; per-item failures become ``{'index', 'error'}`` entries.
    """
    limit = max(1, min(concurrency or fast_edge_batch_concurrency(), len(items) or 1))
    results: list[dict[str, Any]] = [{'index': i, 'error': RuntimeError('not run')} for i in range(len(items))]
    next_index = 0

    async def worker() -> None:
        nonlocal next_index
        while True:
            index = next_index
            next_index += 1
            if index >= len(items):
                return
            params = {**common, **items[index]}
            try:
                item_result = await synthesize_fast(**params)
            except Exception as err:  # noqa: BLE001
                results[index] = {'index': index, 'error': err}
            else:
                results[index] = {**item_result, 'index': index}

    await asyncio.gather(*(worker() for _ in range(limit)))
    return results
