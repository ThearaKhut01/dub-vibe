"""Direct Edge TTS WebSocket Dual-Voice Dubbing Engine.

Implements:
  1. DirectEdgeWSClient (asyncio + aiohttp + edge-tts Sec-MS-GEC):
     - Sends Path:speech.config (audio-24khz-48kbitrate-mono-mp3) + Path:ssml
     - Collects binary Path:audio frames until Path:turn.end
     - Raises EdgeDirectWSError when Path:turn.end is missing or audio <= 100 B
  2. Per-segment immutable StrictVoiceLock binding before synthesis:
     - male   -> VoiceCatalog.KM_MALE   (km-KH-PisethNeural)
     - female -> VoiceCatalog.KM_FEMALE (km-KH-SreymomNeural)
     - Zero silent gender fallback (never swaps Male <-> Female on error)
  3. DualVoiceBatchSynthesizer:
     - Bounded concurrency via asyncio.Semaphore(3)
     - Smart retry on Direct WS errors: up to 3 retries with 1s, 2s, 4s backoff
       using the exact same StrictVoiceLock
     - Isolated per-video directory with seg_0001_male.mp3, seg_0002_female.mp3...
  4. merge_dual_voice_video:
     - FFmpeg adelay + amix timeline alignment of all male & female clips
     - Mixes dubbed dialogue with the original video's music/ambience track
"""
from __future__ import annotations

import asyncio
import logging
import os
import re
import secrets
import shutil
import subprocess
import time
import uuid
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence
from xml.sax import saxutils as _saxutils

import aiohttp
import numpy as np

from .providers import (
    StrictVoiceLock,
    VoiceCatalog,
    _generate_sec_ms_gec,
    is_khmer_edge_voice,
    resolve_voice_lock,
)

logger = logging.getLogger(__name__)

DIRECT_WS_OUTPUT_FORMAT = 'audio-24khz-48kbitrate-mono-mp3'
DIRECT_WS_MIN_AUDIO_BYTES = 100
DIRECT_WS_TIMEOUT = 20.0
DEFAULT_SEMAPHORE_LIMIT = 3
DEFAULT_RETRY_BACKOFFS: tuple[float, ...] = (1.0, 2.0, 4.0)

# Batch Planner & Paced Dispatch defaults (Dual Voice Khmer)
BATCH_TARGET_LINES = 4
BATCH_MIN_LINES = 3
BATCH_MAX_LINES = 5
BATCH_MAX_CHARS = 350
BATCH_SEPARATOR = '។ '
BATCH_SEMAPHORE_LIMIT = 12
BATCH_PACING_MS = 20.0

# Silence-based batch audio splitter defaults
SPLIT_WAV_SAMPLE_RATE = 44100
SILENCE_THRESHOLD_DB = -42.0
SILENCE_MIN_DURATION_S = 0.40
CLIP_PADDING_MS = 25.0
CLIP_MIN_PEAK = 100

_TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4'
_EDGE_WSS_URL = (
    'wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1'
    f'?TrustedClientToken={_TRUSTED_CLIENT_TOKEN}'
)
_EDGE_WSS_HEADERS = {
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


class EdgeDirectWSError(RuntimeError):
    """Raised when the Direct WebSocket turn fails (missing turn.end, <=100 B, or WS drop)."""

    def __init__(self, message: str, *, close_code: int | None = None, audio_bytes: int = 0) -> None:
        super().__init__(message)
        self.close_code = close_code
        self.audio_bytes = audio_bytes


@dataclass(frozen=True)
class LockedSegment:
    """Subtitle segment bound immutably to its StrictVoiceLock before synthesis."""

    index: int
    segment_id: str
    start: float
    end: float
    text: str
    voice_lock: StrictVoiceLock


@dataclass(frozen=True)
class SynthesizedClip:
    """Verified 24kHz mono MP3 output for one LockedSegment."""

    segment: LockedSegment
    path: Path
    size_bytes: int
    attempts: int


@dataclass(frozen=True)
class PlannedBatch:
    """One same-voice request planned from 3-5 consecutive segments (<=350 chars)."""

    batch_index: int
    segments: tuple[LockedSegment, ...]
    voice_lock: StrictVoiceLock
    joined_text: str
    char_count: int


@dataclass(frozen=True)
class SynthesizedBatch:
    """Verified 24kHz mono MP3 output for one PlannedBatch."""

    batch: PlannedBatch
    path: Path
    size_bytes: int
    attempts: int


def join_batch_lines(texts: Sequence[str], separator: str = BATCH_SEPARATOR) -> str:
    """Join lines using Khmer sentence separator ``។`` without doubling trailing ``។``."""
    parts: list[str] = []
    for raw in texts:
        cleaned = ' '.join(str(raw or '').split()).strip()
        if not cleaned:
            continue
        parts.append(cleaned.rstrip('។').rstrip())
    return separator.join(part for part in parts if part)


def plan_dual_voice_batches(
    locked_segments: Sequence[LockedSegment],
    *,
    target_lines: int = BATCH_TARGET_LINES,
    min_lines: int = BATCH_MIN_LINES,
    max_lines: int = BATCH_MAX_LINES,
    max_chars: int = BATCH_MAX_CHARS,
    separator: str = BATCH_SEPARATOR,
) -> list[PlannedBatch]:
    """Plan Edge TTS batches: 4 lines/request (3-5), joined by ``។``.

    Always splits BEFORE adding a segment when:
      1. The locked voice changes (Dual Voice male <-> female boundary),
      2. Joining the next line would exceed ``max_chars`` (default 350), or
      3. The current batch has reached ``target_lines`` (default 4, within 3..5).

    If a same-voice run ends with a tiny 1-line remainder that fits into the
    previous same-voice batch within ``max_lines`` (5) and ``max_chars`` (350),
    it is absorbed so batches stay balanced inside 3-5 lines.
    """
    if not locked_segments:
        return []
    lo = max(1, int(min_lines))
    hi = max(lo, int(max_lines))
    target = max(lo, min(hi, int(target_lines)))
    char_limit = max(1, int(max_chars))

    raw_groups: list[list[LockedSegment]] = []
    current: list[LockedSegment] = []

    for seg in locked_segments:
        if not current:
            current = [seg]
            continue

        same_voice = seg.voice_lock.voice_id == current[0].voice_lock.voice_id
        candidate_text = join_batch_lines([s.text for s in current] + [seg.text], separator=separator)
        within_chars = len(candidate_text) <= char_limit
        within_target = len(current) < target

        if same_voice and within_chars and within_target:
            current.append(seg)
        else:
            raw_groups.append(current)
            current = [seg]

    if current:
        raw_groups.append(current)

    # Absorb a stray 1-line same-voice tail into the preceding batch if it stays
    # within max_lines (5) and max_chars (350) — never crosses a voice boundary.
    balanced: list[list[LockedSegment]] = []
    for grp in raw_groups:
        if (
            balanced
            and len(grp) == 1
            and grp[0].voice_lock.voice_id == balanced[-1][0].voice_lock.voice_id
            and len(balanced[-1]) + 1 <= hi
        ):
            merged_text = join_batch_lines([s.text for s in balanced[-1]] + [grp[0].text], separator=separator)
            if len(merged_text) <= char_limit:
                balanced[-1].append(grp[0])
                continue
        balanced.append(grp)

    planned: list[PlannedBatch] = []
    for idx, grp in enumerate(balanced, start=1):
        joined = join_batch_lines([s.text for s in grp], separator=separator)
        planned.append(PlannedBatch(
            batch_index=idx,
            segments=tuple(grp),
            voice_lock=grp[0].voice_lock,
            joined_text=joined,
            char_count=len(joined),
        ))
    return planned


class PacedSemaphore:
    """Concurrency gate combining ``asyncio.Semaphore(limit)`` with start pacing (ms).

    Default: ``Semaphore(12)`` + ``20ms`` minimum gap between request starts.
    """

    def __init__(self, limit: int = BATCH_SEMAPHORE_LIMIT, pacing_ms: float = BATCH_PACING_MS) -> None:
        self.limit = max(1, int(limit))
        self.pacing_seconds = max(0.0, float(pacing_ms) / 1000.0)
        self._sem = asyncio.Semaphore(self.limit)
        self._pace_lock = asyncio.Lock()
        self._last_start = 0.0

    async def __aenter__(self) -> 'PacedSemaphore':
        await self._sem.acquire()
        try:
            if self.pacing_seconds > 0.0:
                async with self._pace_lock:
                    loop = asyncio.get_running_loop()
                    now = loop.time()
                    wait = self._last_start + self.pacing_seconds - now
                    if wait > 0.0:
                        await asyncio.sleep(wait)
                        now = loop.time()
                    self._last_start = now
        except BaseException:
            self._sem.release()
            raise
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._sem.release()


def _timestamp() -> str:
    return time.strftime('%a, %d %b %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)', time.gmtime())


def _format_microsoft_voice(voice_id: str) -> str:
    raw = str(voice_id or '').strip()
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


def _parse_frame_headers(raw: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw.split('\r\n'):
        if ':' in line:
            key, value = line.split(':', 1)
            headers[key.strip().lower()] = value.strip()
    return headers


def build_speech_config_frame(output_format: str = DIRECT_WS_OUTPUT_FORMAT) -> str:
    return (
        f'X-Timestamp:{_timestamp()}\r\n'
        'Content-Type:application/json; charset=utf-8\r\n'
        'Path:speech.config\r\n\r\n'
        '{"context":{"synthesis":{"audio":{"metadataoptions":'
        '{"sentenceBoundaryEnabled":"false","wordBoundaryEnabled":"false"},'
        f'"outputFormat":"{output_format}"'
        '}}}}'
    )


def escape_xml_for_ssml(text: str) -> str:
    """Strip invalid XML 1.0 control chars and escape &, <, >, ", ' for SSML."""
    cleaned = _XML_CONTROL_RE.sub('', str(text or ''))
    return _saxutils.escape(cleaned, _XML_ENTITIES)


def speed_to_ssml_rate(speed: float, *, min_pct: int = -50, max_pct: int = 100) -> str:
    """Convert playback speed multiplier to SSML prosody rate: rate = (speed - 1) * 100.

    Examples:
      1.1  -> '+10%'
      1.0  -> '+0%'
      0.85 -> '-15%'
    """
    pct = round((float(speed) - 1.0) * 100)
    pct = max(int(min_pct), min(int(max_pct), pct))
    return f'{pct:+d}%'


def build_ssml(
    text: str,
    voice: str | StrictVoiceLock,
    *,
    speed: float = 1.0,
    rate: str | None = None,
    pitch: str = '+0Hz',
    volume: str = '+0%',
    enforce_khmer_default_prosody: bool = False,
) -> str:
    """Build 3-layer Edge TTS SSML (<speak> -> <voice> -> <prosody>).

    Computes ``rate = (speed - 1) * 100`` when ``rate`` is not explicitly given,
    and sanitizes text with ``escape_xml_for_ssml``.
    """
    voice_id = voice.voice_id if isinstance(voice, StrictVoiceLock) else str(voice or '').strip()
    full_voice = _format_microsoft_voice(voice_id)
    effective_rate = rate if rate is not None else speed_to_ssml_rate(speed)
    effective_pitch = pitch
    effective_volume = volume
    if enforce_khmer_default_prosody and is_khmer_edge_voice(voice_id):
        # Edge Khmer voices drop with 0 bytes on non-default SSML rate/pitch.
        effective_rate, effective_pitch, effective_volume = '+0%', '+0Hz', '+0%'
    escaped = escape_xml_for_ssml(str(text or '').strip())
    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
        f"<voice name='{full_voice}'>"
        f"<prosody pitch='{effective_pitch}' rate='{effective_rate}' volume='{effective_volume}'>"
        f'{escaped}'
        '</prosody>'
        '</voice>'
        '</speak>'
    )


def build_ssml_frame(
    text: str,
    voice_lock: StrictVoiceLock,
    *,
    speed: float = 1.0,
    rate: str | None = None,
    pitch: str = '+0Hz',
    volume: str = '+0%',
) -> tuple[str, str]:
    request_id = uuid.uuid4().hex
    ssml = build_ssml(
        text,
        voice_lock,
        speed=speed,
        rate=rate,
        pitch=pitch,
        volume=volume,
        enforce_khmer_default_prosody=True,
    )
    frame = (
        f'X-RequestId:{request_id}\r\n'
        'Content-Type:application/ssml+xml\r\n'
        f'X-Timestamp:{_timestamp()}Z\r\n'
        'Path:ssml\r\n\r\n'
        f'{ssml}'
    )
    return request_id, frame


def bind_dual_voice_locks(
    segments: Sequence[dict[str, Any]],
    *,
    language: str = 'Khmer',
    single_voice: str | None = None,
) -> list[LockedSegment]:
    """Bind an immutable StrictVoiceLock to every segment before synthesis starts.

    In Dual Voice mode (default, `single_voice=None`):
      - Each segment MUST specify gender (`male` or `female`).
      - male   -> StrictVoiceLock(role='male', voice_id=VoiceCatalog.KM_MALE)
      - female -> StrictVoiceLock(role='female', voice_id=VoiceCatalog.KM_FEMALE)
      - Missing/invalid gender raises ValueError (no silent gender fallback).
    In Single Voice mode (`single_voice` set):
      - All segments lock to the same immutable StrictVoiceLock(role='single', ...).
    """
    locked: list[LockedSegment] = []
    for idx, seg in enumerate(segments, start=1):
        seg_id = str(seg.get('id') or f'seg_{idx:04d}')
        text = str(seg.get('translation') or seg.get('text') or '').strip()
        if not text:
            raise ValueError(f'Segment {seg_id} (index {idx}) has empty text.')
        start = max(0.0, float(seg.get('start') or 0.0))
        end = max(start + 0.05, float(seg.get('end') or (start + 1.0)))
        if single_voice is not None:
            voice_lock = resolve_voice_lock(single_voice, language, mode='single')
        else:
            raw_gender = str(seg.get('gender') or '').strip().lower()
            if raw_gender not in ('male', 'female'):
                raise ValueError(
                    f'Segment {seg_id} (index {idx}) has missing/invalid gender {seg.get("gender")!r}; '
                    'Dual Voice mode refuses silent gender fallback.'
                )
            voice_lock = resolve_voice_lock(raw_gender, language, mode='dual')
        locked.append(LockedSegment(
            index=idx,
            segment_id=seg_id,
            start=start,
            end=end,
            text=text,
            voice_lock=voice_lock,
        ))
    return locked


class DirectEdgeWSClient:
    """Direct asyncio + aiohttp WebSocket client for Microsoft Edge TTS.

    Sends ``Path:speech.config`` (24kHz mono MP3) + ``Path:ssml``, collects binary
    ``Path:audio`` frames until ``Path:turn.end``, and raises ``EdgeDirectWSError``
    whenever ``Path:turn.end`` is missing or the received audio is ``<= 100`` bytes.
    """

    def __init__(
        self,
        *,
        timeout: float = DIRECT_WS_TIMEOUT,
        output_format: str = DIRECT_WS_OUTPUT_FORMAT,
        min_audio_bytes: int = DIRECT_WS_MIN_AUDIO_BYTES,
        proxy: str | None = None,
    ) -> None:
        self.timeout = float(timeout)
        self.output_format = output_format
        self.min_audio_bytes = int(min_audio_bytes)
        self.proxy = proxy or None

    def _build_ws_url(self) -> str:
        gec, gec_version = _generate_sec_ms_gec()
        return (
            f'{_EDGE_WSS_URL}&ConnectionId={uuid.uuid4().hex}'
            f'&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={gec_version}'
        )

    async def _open_ws(
        self, session: aiohttp.ClientSession, url: str, headers: dict[str, str],
    ) -> aiohttp.ClientWebSocketResponse:
        return await session.ws_connect(
            url,
            headers=headers,
            proxy=self.proxy,
            heartbeat=None,
            timeout=aiohttp.ClientWSTimeout(ws_receive=self.timeout + 1.0, ws_close=2.0),
        )

    async def synthesize_bytes(
        self,
        text: str,
        voice_lock: StrictVoiceLock,
        *,
        session: aiohttp.ClientSession | None = None,
    ) -> bytes:
        """Synthesize one segment using its immutable StrictVoiceLock and return MP3 bytes."""
        if not isinstance(voice_lock, StrictVoiceLock):
            raise TypeError(f'voice_lock must be a StrictVoiceLock, got {type(voice_lock).__name__}')
        cleaned = str(text or '').strip()
        if not cleaned:
            raise ValueError('text must not be empty')

        owns_session = session is None
        client_session = session or aiohttp.ClientSession(
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=self.timeout, sock_read=self.timeout),
        )
        ws: aiohttp.ClientWebSocketResponse | None = None
        audio = bytearray()
        saw_turn_end = False
        close_error: EdgeDirectWSError | None = None

        try:
            async with asyncio.timeout(self.timeout):
                headers = dict(_EDGE_WSS_HEADERS)
                headers['Cookie'] = f'muid={secrets.token_hex(16).upper()};'
                ws = await self._open_ws(client_session, self._build_ws_url(), headers)
                await ws.send_str(build_speech_config_frame(self.output_format))
                _, ssml_frame = build_ssml_frame(cleaned, voice_lock)
                await ws.send_str(ssml_frame)

                async for msg in ws:
                    if msg.type == aiohttp.WSMsgType.BINARY:
                        data = msg.data
                        if len(data) < 2:
                            continue
                        header_len = int.from_bytes(data[:2], 'big')
                        if 2 + header_len > len(data):
                            continue
                        hdr = _parse_frame_headers(data[2:2 + header_len].decode('utf-8', 'ignore'))
                        if hdr.get('path', '').lower() == 'audio':
                            payload = data[2 + header_len:]
                            if payload:
                                audio.extend(payload)
                    elif msg.type == aiohttp.WSMsgType.TEXT:
                        header_part, _, _body = msg.data.partition('\r\n\r\n')
                        hdr = _parse_frame_headers(header_part)
                        if hdr.get('path', '').lower() == 'turn.end':
                            saw_turn_end = True
                            break
                    elif msg.type in (
                        aiohttp.WSMsgType.CLOSE,
                        aiohttp.WSMsgType.CLOSING,
                        aiohttp.WSMsgType.CLOSED,
                    ):
                        code = getattr(ws, 'close_code', None) or 1006
                        close_error = EdgeDirectWSError(
                            f'WebSocket closed before Path:turn.end (code={code}, voice={voice_lock.voice_id})',
                            close_code=code,
                            audio_bytes=len(audio),
                        )
                        break
                    elif msg.type == aiohttp.WSMsgType.ERROR:
                        close_error = EdgeDirectWSError(
                            f'WebSocket error before Path:turn.end: {ws.exception()} (voice={voice_lock.voice_id})',
                            close_code=1006,
                            audio_bytes=len(audio),
                        )
                        break
        except EdgeDirectWSError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            raise EdgeDirectWSError(
                f'Direct WebSocket synthesis failed for {voice_lock.voice_id}: {err}',
                close_code=getattr(err, 'status', None) or 1006,
                audio_bytes=len(audio),
            ) from err
        finally:
            if ws is not None:
                try:
                    if not getattr(ws, 'closed', False):
                        await ws.close()
                except BaseException:  # noqa: BLE001
                    pass
            if owns_session and not client_session.closed:
                try:
                    await client_session.close()
                except BaseException:  # noqa: BLE001
                    pass

        if close_error is not None:
            raise close_error
        if not saw_turn_end:
            code = getattr(ws, 'close_code', None) or 1006
            raise EdgeDirectWSError(
                f'Missing Path:turn.end from Edge WebSocket (code={code}, voice={voice_lock.voice_id}, bytes={len(audio)})',
                close_code=code,
                audio_bytes=len(audio),
            )
        if len(audio) <= self.min_audio_bytes:
            raise EdgeDirectWSError(
                f'Audio payload too small ({len(audio)} B <= {self.min_audio_bytes} B) for {voice_lock.voice_id}',
                audio_bytes=len(audio),
            )
        return bytes(audio)


class DualVoiceBatchSynthesizer:
    """Batch Edge TTS synthesizer with per-segment StrictVoiceLock, Semaphore(3), and 1s/2s/4s retries."""

    def __init__(
        self,
        *,
        client: DirectEdgeWSClient | None = None,
        max_concurrency: int = DEFAULT_SEMAPHORE_LIMIT,
        retry_backoffs: tuple[float, ...] = DEFAULT_RETRY_BACKOFFS,
    ) -> None:
        self.client = client or DirectEdgeWSClient()
        self.max_concurrency = max(1, int(max_concurrency))
        self.retry_backoffs = tuple(float(b) for b in retry_backoffs)

    async def synthesize_all(
        self,
        locked_segments: Sequence[LockedSegment],
        work_root: Path,
        *,
        video_id: str | None = None,
        on_segment_done: Callable[[SynthesizedClip, int, int], None] | None = None,
    ) -> tuple[Path, list[SynthesizedClip]]:
        """Synthesize every LockedSegment into an isolated per-video folder.

        Files are named ``seg_0001_male.mp3``, ``seg_0002_female.mp3``, etc.
        Returns ``(isolated_job_dir, clips_in_order)``.
        """
        if not locked_segments:
            raise ValueError('locked_segments must not be empty')

        safe_id = re.sub(r'[^A-Za-z0-9_-]+', '_', str(video_id or 'video')).strip('_') or 'video'
        job_dir = Path(work_root) / f'{safe_id}_{uuid.uuid4().hex[:10]}'
        job_dir.mkdir(parents=True, exist_ok=True)

        sem = asyncio.Semaphore(self.max_concurrency)
        total = len(locked_segments)
        completed = 0

        connector = aiohttp.TCPConnector(limit=self.max_concurrency * 2, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=self.client.timeout, sock_read=self.client.timeout,
        )
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

            async def _run_one(seg: LockedSegment) -> SynthesizedClip:
                nonlocal completed
                out_path = job_dir / f'seg_{seg.index:04d}_{seg.voice_lock.role}.mp3'
                max_attempts = len(self.retry_backoffs) + 1
                last_error: Exception | None = None

                for attempt in range(1, max_attempts + 1):
                    try:
                        async with sem:
                            audio_bytes = await self.client.synthesize_bytes(
                                seg.text, seg.voice_lock, session=session,
                            )
                        tmp_path = out_path.with_name(f'{out_path.name}.part')
                        tmp_path.write_bytes(audio_bytes)
                        os.replace(tmp_path, out_path)
                        size = out_path.stat().st_size
                        if size <= self.client.min_audio_bytes:
                            out_path.unlink(missing_ok=True)
                            raise EdgeDirectWSError(
                                f'Written clip too small ({size} B) for {seg.segment_id} ({seg.voice_lock.voice_id})',
                                audio_bytes=size,
                            )
                        clip = SynthesizedClip(
                            segment=seg, path=out_path, size_bytes=size, attempts=attempt,
                        )
                        completed += 1
                        if on_segment_done is not None:
                            on_segment_done(clip, completed, total)
                        return clip
                    except asyncio.CancelledError:
                        out_path.unlink(missing_ok=True)
                        raise
                    except Exception as err:  # noqa: BLE001 - retry with EXACT SAME StrictVoiceLock
                        last_error = err
                        out_path.unlink(missing_ok=True)
                        if attempt < max_attempts:
                            delay = self.retry_backoffs[attempt - 1]
                            logger.warning(
                                '[dual_ws] seg=%s voice=%s attempt %d/%d failed (%s); retrying in %.1fs with same lock',
                                seg.segment_id, seg.voice_lock.voice_id, attempt, max_attempts, err, delay,
                            )
                            await asyncio.sleep(delay)

                raise EdgeDirectWSError(
                    f'Segment {seg.segment_id} failed after {max_attempts} attempts '
                    f'with locked voice {seg.voice_lock.voice_id} (no gender swap): {last_error}'
                ) from last_error

            clips = list(await asyncio.gather(*(_run_one(seg) for seg in locked_segments)))

        clips.sort(key=lambda c: c.segment.index)
        return job_dir, clips

    async def synthesize_planned_batches(
        self,
        batches: Sequence[PlannedBatch],
        work_root: Path,
        *,
        video_id: str | None = None,
        max_concurrency: int = BATCH_SEMAPHORE_LIMIT,
        pacing_ms: float = BATCH_PACING_MS,
        on_batch_done: Callable[[SynthesizedBatch, int, int], None] | None = None,
    ) -> tuple[Path, list[SynthesizedBatch]]:
        """Synthesize planned same-voice batches using Semaphore(12) + 20ms pacing.

        Each batch keeps its immutable ``batch.voice_lock`` across retries (1s, 2s, 4s).
        """
        if not batches:
            raise ValueError('batches must not be empty')

        safe_id = re.sub(r'[^A-Za-z0-9_-]+', '_', str(video_id or 'video')).strip('_') or 'video'
        job_dir = Path(work_root) / f'{safe_id}_{uuid.uuid4().hex[:10]}'
        job_dir.mkdir(parents=True, exist_ok=True)

        gate = PacedSemaphore(limit=max_concurrency, pacing_ms=pacing_ms)
        total = len(batches)
        completed = 0

        connector = aiohttp.TCPConnector(limit=max(1, int(max_concurrency)) * 2, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=self.client.timeout, sock_read=self.client.timeout,
        )
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

            async def _run_batch(batch: PlannedBatch) -> SynthesizedBatch:
                nonlocal completed
                out_path = job_dir / f'batch_{batch.batch_index:04d}_{batch.voice_lock.role}.mp3'
                max_attempts = len(self.retry_backoffs) + 1
                last_error: Exception | None = None

                for attempt in range(1, max_attempts + 1):
                    try:
                        async with gate:
                            audio_bytes = await self.client.synthesize_bytes(
                                batch.joined_text, batch.voice_lock, session=session,
                            )
                        tmp_path = out_path.with_name(f'{out_path.name}.part')
                        tmp_path.write_bytes(audio_bytes)
                        os.replace(tmp_path, out_path)
                        size = out_path.stat().st_size
                        if size <= self.client.min_audio_bytes:
                            out_path.unlink(missing_ok=True)
                            raise EdgeDirectWSError(
                                f'Written batch clip too small ({size} B) for batch {batch.batch_index} ({batch.voice_lock.voice_id})',
                                audio_bytes=size,
                            )
                        done = SynthesizedBatch(
                            batch=batch, path=out_path, size_bytes=size, attempts=attempt,
                        )
                        completed += 1
                        if on_batch_done is not None:
                            on_batch_done(done, completed, total)
                        return done
                    except asyncio.CancelledError:
                        out_path.unlink(missing_ok=True)
                        raise
                    except Exception as err:  # noqa: BLE001
                        last_error = err
                        out_path.unlink(missing_ok=True)
                        if attempt < max_attempts:
                            delay = self.retry_backoffs[attempt - 1]
                            logger.warning(
                                '[dual_ws] batch=%d voice=%s attempt %d/%d failed (%s); retrying in %.1fs with same lock',
                                batch.batch_index, batch.voice_lock.voice_id, attempt, max_attempts, err, delay,
                            )
                            await asyncio.sleep(delay)

                raise EdgeDirectWSError(
                    f'Batch {batch.batch_index} failed after {max_attempts} attempts '
                    f'with locked voice {batch.voice_lock.voice_id} (no gender swap): {last_error}'
                ) from last_error

            results = list(await asyncio.gather(*(_run_batch(b) for b in batches)))

        results.sort(key=lambda r: r.batch.batch_index)
        return job_dir, results

    async def synthesize_batches_with_split(
        self,
        locked_segments: Sequence[LockedSegment],
        work_root: Path,
        *,
        video_id: str | None = None,
        target_lines: int = BATCH_TARGET_LINES,
        min_lines: int = BATCH_MIN_LINES,
        max_lines: int = BATCH_MAX_LINES,
        max_chars: int = BATCH_MAX_CHARS,
        max_concurrency: int = BATCH_SEMAPHORE_LIMIT,
        pacing_ms: float = BATCH_PACING_MS,
        silence_db: float = SILENCE_THRESHOLD_DB,
        min_silence_s: float = SILENCE_MIN_DURATION_S,
        padding_ms: float = CLIP_PADDING_MS,
        min_peak: int = CLIP_MIN_PEAK,
        output_ext: str = '.wav',
        ffmpeg_bin: str | None = None,
    ) -> tuple[Path, list[SynthesizedClip], dict[str, int]]:
        """Plan Dual Voice batches, synthesize, split MP3->WAV 44.1kHz on silence, and fallback 1-by-1.

        If ``len(clips) != len(batch.segments)``, the batch MP3 is deleted immediately
        and every line in that batch is re-synthesized 1-by-1 using the exact same
        ``StrictVoiceLock`` (never swapping genders).
        Returns ``(job_dir, clips_in_segment_order, stats)``.
        """
        if not locked_segments:
            raise ValueError('locked_segments must not be empty')

        safe_id = re.sub(r'[^A-Za-z0-9_-]+', '_', str(video_id or 'video')).strip('_') or 'video'
        job_dir = Path(work_root) / f'{safe_id}_{uuid.uuid4().hex[:10]}'
        job_dir.mkdir(parents=True, exist_ok=True)
        ext = output_ext if output_ext.startswith('.') else f'.{output_ext}'

        batches = plan_dual_voice_batches(
            locked_segments,
            target_lines=target_lines,
            min_lines=min_lines,
            max_lines=max_lines,
            max_chars=max_chars,
        )
        gate = PacedSemaphore(limit=max_concurrency, pacing_ms=pacing_ms)
        stats = {'batches_total': len(batches), 'batches_split_ok': 0, 'batches_fallback_1by1': 0}

        connector = aiohttp.TCPConnector(limit=max(1, int(max_concurrency)) * 2, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(
            total=None, sock_connect=self.client.timeout, sock_read=self.client.timeout,
        )
        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:

            async def _synth_bytes_with_retry(text: str, lock: StrictVoiceLock, label: str) -> tuple[bytes, int]:
                max_attempts = len(self.retry_backoffs) + 1
                last_error: Exception | None = None
                for attempt in range(1, max_attempts + 1):
                    try:
                        async with gate:
                            data = await self.client.synthesize_bytes(text, lock, session=session)
                        return data, attempt
                    except asyncio.CancelledError:
                        raise
                    except Exception as err:  # noqa: BLE001
                        last_error = err
                        if attempt < max_attempts:
                            delay = self.retry_backoffs[attempt - 1]
                            logger.warning(
                                '[dual_ws] %s voice=%s attempt %d/%d failed (%s); retrying in %.1fs with same lock',
                                label, lock.voice_id, attempt, max_attempts, err, delay,
                            )
                            await asyncio.sleep(delay)
                raise EdgeDirectWSError(
                    f'{label} failed after {max_attempts} attempts with locked voice {lock.voice_id}: {last_error}'
                ) from last_error

            async def _synth_single_segment(seg: LockedSegment) -> SynthesizedClip:
                mp3_path = job_dir / f'seg_{seg.index:04d}_{seg.voice_lock.role}.mp3'
                data, attempts = await _synth_bytes_with_retry(seg.text, seg.voice_lock, f'seg={seg.segment_id}')
                tmp = mp3_path.with_name(f'{mp3_path.name}.part')
                tmp.write_bytes(data)
                os.replace(tmp, mp3_path)
                if ext.lower() == '.wav':
                    wav_path = job_dir / f'seg_{seg.index:04d}_{seg.voice_lock.role}.wav'
                    await asyncio.to_thread(mp3_to_wav_44k1, mp3_path, wav_path, ffmpeg_bin)
                    mp3_path.unlink(missing_ok=True)
                    final_path = wav_path
                else:
                    final_path = mp3_path
                return SynthesizedClip(
                    segment=seg, path=final_path, size_bytes=final_path.stat().st_size, attempts=attempts,
                )

            async def _run_batch_or_fallback(batch: PlannedBatch) -> list[SynthesizedClip]:
                if len(batch.segments) == 1:
                    return [await _synth_single_segment(batch.segments[0])]

                batch_mp3 = job_dir / f'batch_{batch.batch_index:04d}_{batch.voice_lock.role}.mp3'
                data, attempts = await _synth_bytes_with_retry(
                    batch.joined_text, batch.voice_lock, f'batch={batch.batch_index}',
                )
                tmp = batch_mp3.with_name(f'{batch_mp3.name}.part')
                tmp.write_bytes(data)
                os.replace(tmp, batch_mp3)

                seg_outputs = [
                    job_dir / f'seg_{seg.index:04d}_{seg.voice_lock.role}{ext}'
                    for seg in batch.segments
                ]
                cut_paths = await asyncio.to_thread(
                    split_batch_mp3_to_clips,
                    batch_mp3,
                    len(batch.segments),
                    seg_outputs,
                    silence_db=silence_db,
                    min_silence_s=min_silence_s,
                    padding_ms=padding_ms,
                    min_peak=min_peak,
                    ffmpeg_bin=ffmpeg_bin,
                )
                if cut_paths is not None:
                    batch_mp3.unlink(missing_ok=True)
                    stats['batches_split_ok'] += 1
                    return [
                        SynthesizedClip(
                            segment=seg, path=path, size_bytes=path.stat().st_size, attempts=attempts,
                        )
                        for seg, path in zip(batch.segments, cut_paths)
                    ]

                # len(clips) != len(lines): batch MP3 was deleted by split_batch_mp3_to_clips;
                # fall back immediately to true 1-by-1 sequential synthesis using each segment's
                # exact StrictVoiceLock (avoids burst 1006 drops on Microsoft's Khmer pool).
                stats['batches_fallback_1by1'] += 1
                logger.warning(
                    '[dual_ws] batch=%d (%d lines, voice=%s) split count mismatch; '
                    'deleted batch MP3 and falling back to 1-by-1 synthesis.',
                    batch.batch_index, len(batch.segments), batch.voice_lock.voice_id,
                )
                fallback_clips: list[SynthesizedClip] = []
                for seg in batch.segments:
                    fallback_clips.append(await _synth_single_segment(seg))
                return fallback_clips

            nested = list(await asyncio.gather(*(_run_batch_or_fallback(b) for b in batches)))

        all_clips = [clip for group in nested for clip in group]
        all_clips.sort(key=lambda c: c.segment.index)
        return job_dir, all_clips, stats


def _find_ffmpeg(ffmpeg_bin: str | None = None) -> str:
    if ffmpeg_bin and Path(ffmpeg_bin).is_file():
        return ffmpeg_bin
    found = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if found:
        return found
    local_bundled = Path(__file__).resolve().parent.parent.parent / 'tools' / 'ffmpeg' / 'bin' / (
        'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
    )
    if local_bundled.is_file():
        return str(local_bundled)
    raise FileNotFoundError('FFmpeg was not found on PATH or in tools/ffmpeg/bin.')


def mp3_to_wav_44k1(
    mp3_path: Path | str,
    wav_path: Path | str,
    ffmpeg_bin: str | None = None,
    *,
    sample_rate: int = SPLIT_WAV_SAMPLE_RATE,
) -> Path:
    """Convert an MP3 clip to 44.1kHz mono 16-bit PCM WAV via FFmpeg."""
    src = Path(mp3_path)
    dst = Path(wav_path)
    if not src.is_file() or src.stat().st_size == 0:
        raise FileNotFoundError(f'Source MP3 missing or empty: {src}')
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = _find_ffmpeg(ffmpeg_bin)
    subprocess.run(
        [
            ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
            '-i', str(src),
            '-ar', str(int(sample_rate)),
            '-ac', '1',
            '-c:a', 'pcm_s16le',
            str(dst),
        ],
        check=True,
        capture_output=True,
    )
    if not dst.is_file() or dst.stat().st_size <= 44:
        raise RuntimeError(f'FFmpeg produced an empty WAV file: {dst}')
    return dst


def detect_speech_clips_from_wav(
    wav_path: Path | str,
    *,
    silence_db: float = SILENCE_THRESHOLD_DB,
    min_silence_s: float = SILENCE_MIN_DURATION_S,
    padding_ms: float = CLIP_PADDING_MS,
    min_peak: int = CLIP_MIN_PEAK,
    frame_ms: float = 10.0,
) -> tuple[int, list[np.ndarray]]:
    """Find silence gaps (<= -42 dB for >= 0.40s) in a 44.1kHz WAV and cut speech clips.

    Applies +25ms padding on both boundaries and keeps only clips with peak >= 100.
    Returns ``(sample_rate, list_of_int16_arrays)``.
    """
    with wave.open(str(wav_path), 'rb') as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        sampwidth = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sampwidth != 2:
        raise ValueError(f'Expected 16-bit PCM WAV, got sample width {sampwidth}')
    samples = np.frombuffer(raw, dtype=np.int16)
    if nch > 1:
        samples = samples.reshape(-1, nch).mean(axis=1).astype(np.int16)
    total = len(samples)
    if total == 0:
        return sr, []

    frame_len = max(1, int(round(sr * frame_ms / 1000.0)))
    n_frames = (total + frame_len - 1) // frame_len
    padded = np.zeros(n_frames * frame_len, dtype=np.float64)
    padded[:total] = samples.astype(np.float64)
    frames = padded.reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1))
    # Threshold in linear int16 units corresponding to silence_db (e.g. -42 dBFS).
    thresh = 32768.0 * (10.0 ** (float(silence_db) / 20.0))
    is_silent = rms <= thresh

    min_silent_frames = max(1, int(round(float(min_silence_s) * 1000.0 / frame_ms)))

    # Locate every contiguous silent run with duration >= min_silence_s.
    silence_runs: list[tuple[int, int]] = []
    run_start: int | None = None
    for i, silent in enumerate(is_silent):
        if silent and run_start is None:
            run_start = i
        elif not silent and run_start is not None:
            if i - run_start >= min_silent_frames:
                silence_runs.append((run_start * frame_len, min(total, i * frame_len)))
            run_start = None
    if run_start is not None and n_frames - run_start >= min_silent_frames:
        silence_runs.append((run_start * frame_len, total))

    # Speech regions are the segments between those >=0.40s silence gaps.
    speech_ranges: list[tuple[int, int]] = []
    cursor = 0
    for s_start, s_end in silence_runs:
        if s_start > cursor:
            speech_ranges.append((cursor, s_start))
        cursor = s_end
    if cursor < total:
        speech_ranges.append((cursor, total))

    pad_samples = max(0, int(round(sr * float(padding_ms) / 1000.0)))
    clips: list[np.ndarray] = []
    for start_idx, end_idx in speech_ranges:
        # Trim sub-threshold trailing/leading frame slack before applying exact +25ms padding.
        sub = samples[start_idx:end_idx]
        active = np.flatnonzero(np.abs(sub.astype(np.int32)) >= int(min_peak))
        if active.size == 0:
            continue
        tight_start = start_idx + int(active[0])
        tight_end = start_idx + int(active[-1]) + 1
        cut_start = max(0, tight_start - pad_samples)
        cut_end = min(total, tight_end + pad_samples)
        segment_pcm = samples[cut_start:cut_end]
        if segment_pcm.size == 0:
            continue
        peak = int(np.max(np.abs(segment_pcm.astype(np.int32))))
        if peak >= int(min_peak):
            clips.append(segment_pcm)
    return sr, clips


def split_batch_mp3_to_clips(
    batch_mp3: Path | str,
    expected_count: int,
    output_paths: Sequence[Path | str],
    *,
    sample_rate: int = SPLIT_WAV_SAMPLE_RATE,
    silence_db: float = SILENCE_THRESHOLD_DB,
    min_silence_s: float = SILENCE_MIN_DURATION_S,
    padding_ms: float = CLIP_PADDING_MS,
    min_peak: int = CLIP_MIN_PEAK,
    ffmpeg_bin: str | None = None,
) -> list[Path] | None:
    """Convert batch MP3 -> WAV 44.1kHz, split on silence (-42dB, >=0.40s) + 25ms pad + peak>=100.

    If ``len(clips) != expected_count``, deletes ``batch_mp3`` immediately and returns ``None``
    so the caller falls back to 1-by-1 synthesis!
    """
    mp3 = Path(batch_mp3)
    if len(output_paths) != expected_count:
        raise ValueError(f'output_paths length ({len(output_paths)}) != expected_count ({expected_count})')

    temp_wav = mp3.with_name(f'.split_{mp3.stem}_{uuid.uuid4().hex[:6]}.wav')
    written: list[Path] = []
    try:
        mp3_to_wav_44k1(mp3, temp_wav, ffmpeg_bin=ffmpeg_bin, sample_rate=sample_rate)
        sr, pcm_clips = detect_speech_clips_from_wav(
            temp_wav,
            silence_db=silence_db,
            min_silence_s=min_silence_s,
            padding_ms=padding_ms,
            min_peak=min_peak,
        )
        if len(pcm_clips) != expected_count:
            # Strict mismatch rule: delete the batch MP3 immediately and trigger 1-by-1 fallback.
            mp3.unlink(missing_ok=True)
            return None

        ffmpeg = _find_ffmpeg(ffmpeg_bin)
        for pcm, out_raw in zip(pcm_clips, output_paths):
            out = Path(out_raw)
            out.parent.mkdir(parents=True, exist_ok=True)
            if out.suffix.lower() == '.wav':
                with wave.open(str(out), 'wb') as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sr)
                    wf.writeframes(pcm.tobytes())
            else:
                clip_wav = out.with_name(f'.tmp_{out.stem}.wav')
                try:
                    with wave.open(str(clip_wav), 'wb') as wf:
                        wf.setnchannels(1)
                        wf.setsampwidth(2)
                        wf.setframerate(sr)
                        wf.writeframes(pcm.tobytes())
                    subprocess.run(
                        [
                            ffmpeg, '-y', '-hide_banner', '-loglevel', 'error',
                            '-i', str(clip_wav), '-c:a', 'libmp3lame', '-b:a', '48k', str(out),
                        ],
                        check=True,
                        capture_output=True,
                    )
                finally:
                    clip_wav.unlink(missing_ok=True)
            if not out.is_file() or out.stat().st_size == 0:
                raise RuntimeError(f'Failed to write split clip: {out}')
            written.append(out)
        return written
    except Exception:
        for path in written:
            path.unlink(missing_ok=True)
        mp3.unlink(missing_ok=True)
        raise
    finally:
        temp_wav.unlink(missing_ok=True)


def merge_dual_voice_video(
    video_path: Path | str,
    clips: Sequence[SynthesizedClip],
    output_video_path: Path | str,
    *,
    bg_audio_path: Path | str | None = None,
    original_volume: float = 0.25,
    dub_volume: float = 1.0,
    auto_duck: bool = True,
    ffmpeg_bin: str | None = None,
    batch_size: int = 40,
) -> Path:
    """Align every male & female MP3 clip at its exact timestamp and merge into the final video.

    - Uses staged FFmpeg ``adelay`` + ``amix`` mixing so even hundreds of segments
      never exceed Windows' command-line length limit.
    - Mixes the aligned dual-voice track with either ``bg_audio_path`` (e.g. a
      Demucs music/SFX bed) or the source video's original audio stream.
    - Applies optional sidechain ducking and ``loudnorm=I=-16:TP=-1.5:LRA=11``.
    """
    if not clips:
        raise ValueError('clips must not be empty')
    video = Path(video_path)
    if not video.is_file():
        raise FileNotFoundError(f'Source video not found: {video}')
    for clip in clips:
        if not clip.path.is_file() or clip.path.stat().st_size <= DIRECT_WS_MIN_AUDIO_BYTES:
            raise FileNotFoundError(f'Missing or invalid audio clip: {clip.path}')

    ffmpeg = _find_ffmpeg(ffmpeg_bin)
    out_video = Path(output_video_path)
    out_video.parent.mkdir(parents=True, exist_ok=True)
    mix_work = out_video.parent / f'.mix_{uuid.uuid4().hex[:8]}'
    mix_work.mkdir(parents=True, exist_ok=True)

    try:
        # 1. Pre-mix clips in bounded batches at their exact millisecond timestamps.
        batch_wavs: list[Path] = []
        ordered = sorted(clips, key=lambda c: c.segment.start)
        for b_idx in range(0, len(ordered), max(1, batch_size)):
            chunk = ordered[b_idx:b_idx + max(1, batch_size)]
            batch_wav = mix_work / f'batch_{b_idx // max(1, batch_size):03d}.wav'
            cmd = [ffmpeg, '-y']
            filters: list[str] = []
            labels: list[str] = []
            for pos, clip in enumerate(chunk):
                cmd.extend(['-i', str(clip.path)])
                delay_ms = max(0, round(float(clip.segment.start) * 1000))
                filters.append(f'[{pos}:a]adelay={delay_ms}|{delay_ms}[v{pos}]')
                labels.append(f'[v{pos}]')
            if len(labels) == 1:
                filters.append('[v0]anull[out]')
            else:
                filters.append(
                    f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0[out]"
                )
            cmd.extend(['-filter_complex', ';'.join(filters), '-map', '[out]', '-c:a', 'pcm_s16le', str(batch_wav)])
            subprocess.run(cmd, check=True, capture_output=True)
            batch_wavs.append(batch_wav)

        # 2. Combine all batch WAVs + original/music bed into the final MP4.
        cmd = [ffmpeg, '-y', '-i', str(video)]
        filter_parts: list[str] = []
        next_idx = 1

        use_bg_file = bg_audio_path is not None and Path(bg_audio_path).is_file()
        if use_bg_file:
            cmd.extend(['-i', str(bg_audio_path)])
            bed_input = f'[{next_idx}:a]'
            next_idx += 1
        else:
            bed_input = '[0:a:0]'

        voice_labels: list[str] = []
        for wav in batch_wavs:
            cmd.extend(['-i', str(wav)])
            voice_labels.append(f'[{next_idx}:a]')
            next_idx += 1

        if len(voice_labels) == 1:
            filter_parts.append(f'{voice_labels[0]}volume={dub_volume:.3f}[voices]')
        else:
            filter_parts.append(
                f"{''.join(voice_labels)}amix=inputs={len(voice_labels)}:duration=longest:normalize=0,"
                f'volume={dub_volume:.3f}[voices]'
            )

        if original_volume > 0.001:
            if auto_duck and original_volume < 0.999:
                ratio = max(2.0, min(20.0, 1.0 / max(0.05, original_volume)))
                filter_parts.append('[voices]asplit=2[vsc][vmix]')
                filter_parts.append(
                    f'{bed_input}[vsc]sidechaincompress=threshold=0.03:ratio={ratio:.2f}:attack=8:release=350[bed]'
                )
                filter_parts.append(
                    '[bed][vmix]amix=inputs=2:duration=longest:normalize=0,'
                    'loudnorm=I=-16:TP=-1.5:LRA=11[dubbed]'
                )
            else:
                filter_parts.append(f'{bed_input}volume={original_volume:.3f}[bed]')
                filter_parts.append(
                    '[bed][voices]amix=inputs=2:duration=longest:normalize=0,'
                    'loudnorm=I=-16:TP=-1.5:LRA=11[dubbed]'
                )
        else:
            filter_parts.append('[voices]loudnorm=I=-16:TP=-1.5:LRA=11[dubbed]')

        cmd.extend([
            '-filter_complex', ';'.join(filter_parts),
            '-map', '0:v:0', '-map', '[dubbed]',
            '-c:v', 'copy',
            '-c:a', 'aac', '-b:a', '192k',
            '-movflags', '+faststart',
            str(out_video),
        ])
        subprocess.run(cmd, check=True, capture_output=True)
        if not out_video.is_file() or out_video.stat().st_size == 0:
            raise RuntimeError(f'FFmpeg produced an empty video file: {out_video}')
        return out_video
    finally:
        shutil.rmtree(mix_work, ignore_errors=True)
