"""TTS service: provider selection, capability gating, caching, fallback.

One service for every interface. Resolution order:
  1. Character profile override (provider + voice live on the character).
  2. Requested provider preference.
  3. Quality-ordered fallback: gemini -> openai -> edge -> voxcpm2.
Language capability is checked per provider (Khmer is NOT claimed where the
provider does not officially support it — it falls back to Edge TTS, which
does support Khmer). voxcpm2 is an offline model limited to the languages it
was verified for (English); it is used when Edge TTS is unavailable.
Khmer-only models used when Edge TTS is unavailable. Paid API results are cached under
%LOCALAPPDATA%-style model root: cache/tts/<provider>/ so identical requests
(text + voice + model + acting style + speed) never cost twice.

Edge clips are kept there too, named by voice and words (edge_clip_name) and already
trimmed, so a resumed or repeated dub reuses them without another request.

A rate limit or a stalled connection is never a reason to change voice mid-film:
it is raised as SpeechRateLimitedError and nothing is blacklisted. Only an engine
that has no audio for a language moves a line on to the next one.
"""
from __future__ import annotations

import asyncio
import json
import os
import shutil
import subprocess
import hashlib
import threading
import time
import unicodedata
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi.concurrency import run_in_threadpool

from . import acting, api_keys
from .providers import (
    SpeechRateLimitedError,
    SpeechUnavailableError,
    StrictVoiceLock,
    UnspeakableTextError,
    VoiceCatalog,
    _frames_without_ffprobe,
    _mp3_frame_length,
    _mp3_frame_seconds,
)
from .online_providers import (
    GEMINI_DEFAULT_MODEL,
    GEMINI_VOICES,
    OPENAI_DEFAULT_MODEL,
    OPENAI_VOICES,
    gemini_capabilities,
    gemini_synthesize,
    openai_capabilities,
    openai_synthesize,
)

QUALITY_ORDER = ['gemini', 'openai', 'edge', 'voxcpm2', 'voxcpm_onnx']
# Additional engines that can be picked explicitly but are NOT part of the
# automatic quality order (auto keeps its existing Edge-first routing).
EXTRA_PROVIDERS = ['edge_warp']
OFFLINE_MULTILINGUAL_PROVIDERS = ('voxcpm2', 'voxcpm_onnx')
# After an engine reports "no audio" for a language, skip it for that language for
# this long. Without this a 300-line project retries a dead voice 3x per line.
_UNAVAILABLE_SECONDS = 600.0
_unavailable_until: dict[tuple[str, str], float] = {}
# How long an engine that stayed rate-limited after all its retries is skipped by a
# run that allows fallback, so the same retries are not repeated for every line.
# It never stops a run by itself and it is not the blackout above.
_RATE_LIMIT_MEMORY_SECONDS = 300.0
_rate_limited_until: dict[str, float] = {}


def reset_unavailable() -> None:
    """Clear the 'this engine has no audio for this language' short-circuit.

    Called when the user explicitly asks for audio again (a full Dub run or a
    single-line regenerate), so a recovered engine is retried immediately.
    """
    _unavailable_until.clear()
    _rate_limited_until.clear()


def tts_cache_dir(provider: str) -> Path:
    from .providers import models_root

    directory = models_root().parent / 'cache' / 'tts' / provider
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _cache_material(provider: str, model: str | None, voice: str, text: str, style: str | None, speed: float,
                    trim_version: int | None = None) -> str:
    parts = [provider, model or '', voice, text, style or '', f'{speed:.2f}']
    if trim_version is not None and trim_version > 1:
        # Rule 1 is the original material, without a tag.
        parts.append(f'trim{trim_version}')
    return '|'.join(parts)


def _cache_digest(material: str) -> str:
    return hashlib.sha256(material.encode('utf-8')).hexdigest()


def cache_key(provider: str, model: str, voice: str, text: str, style: str | None, speed: float) -> str:
    """Key of a stored clip. It includes the trimming rule, so a clip trimmed by an
    older rule is never handed out (see TRIM_VERSION)."""
    return _cache_digest(_cache_material(provider, model, voice, text, style, speed, TRIM_VERSION))


def _superseded_cache_keys(provider: str, model: str | None, voice: str, text: str, style: str | None,
                           speed: float) -> list[str]:
    """The keys the same clip was stored under while older trimming rules were in use."""
    return [
        _cache_digest(_cache_material(provider, model, voice, text, style, speed, version))
        for version in range(1, TRIM_VERSION)
    ]


def _find_cached(provider: str, key: str) -> Path | None:
    matches = list(tts_cache_dir(provider).glob(f'{key}.*'))
    return matches[0] if matches else None


def _store_cache(provider: str, key: str, path: Path, *,
                 superseded: list[str] | None = None) -> None:
    shutil.copy2(path, tts_cache_dir(provider) / f'{key}{path.suffix.lower()}')
    # The same words under an older trimming rule have lost their ending: they go.
    for old_key in superseded or []:
        for old in tts_cache_dir(provider).glob(f'{old_key}.*'):
            try:
                old.unlink()
            except OSError:
                pass  # a copy that cannot be removed is only never matched again


def language_supported(provider: str, lang_code: str) -> bool:
    lang = (lang_code or 'en').lower()
    if provider == 'gemini':
        return lang in gemini_capabilities(GEMINI_DEFAULT_MODEL)['languages']
    if provider == 'openai':
        return lang in openai_capabilities(OPENAI_DEFAULT_MODEL)['languages']
    if provider in OFFLINE_MULTILINGUAL_PROVIDERS:
        if provider == 'voxcpm_onnx':
            from . import voxcpm_onnx

            return voxcpm_onnx.supports_language(lang)
        from . import voxcpm_local

        return voxcpm_local.supports_language(lang)
    return True  # Edge TTS (incl. Khmer) carries its own voices


def _default_voice(provider: str, requested: str | None) -> str:
    if provider == 'gemini':
        return requested if requested in GEMINI_VOICES else 'Kore'
    if provider == 'openai':
        return requested if requested in OPENAI_VOICES else 'alloy'
    if provider in OFFLINE_MULTILINGUAL_PROVIDERS:
        return 'auto'
    return requested or 'auto'


def candidate_providers(pref: str, lang_code: str, profile: dict | None) -> list[str]:
    """Ordered provider candidates honoring explicit preference, character override, and capability."""
    if pref != 'auto' and pref in (*QUALITY_ORDER, *EXTRA_PROVIDERS):
        return [pref] if language_supported(pref, lang_code) else ['edge']
    override = (profile or {}).get('provider')
    head: list[str] = []
    if override and override in (*QUALITY_ORDER, *EXTRA_PROVIDERS):
        head.append(override)
    ordered = head + [p for p in QUALITY_ORDER if p not in head]
    # Providers that cannot speak the target language are skipped entirely.
    return [provider for provider in ordered if language_supported(provider, lang_code)] or ['edge']


def _model_for(provider: str, model_pref: str | None) -> str | None:
    """The model a provider should use. Only Gemini and OpenAI take a model name, so a model
    chosen for one engine is never sent to another (for example a Gemini model to Edge)."""
    if provider == 'gemini':
        return model_pref or GEMINI_DEFAULT_MODEL
    if provider == 'openai':
        return model_pref or OPENAI_DEFAULT_MODEL
    return None

# Edge speaks every line for free but not instantly, and a long film has thousands
# of lines. Each finished clip is kept under a name built from what was said, so a
# resumed or repeated dub reuses it instead of asking the service again.
EDGE_CLIP_RATE = '+0%'
EDGE_CLIP_PITCH = '+0Hz'
# Shorter than any spoken syllable. A header-only MP3 (no audio frames) is smaller.
_EDGE_MIN_CLIP_BYTES = 1024

# How the silence padding is trimmed from a spoken clip: the dead air at the start,
# then (on the reversed clip) the dead air at the end. The end of a word is often
# quieter than -38 dB for 100 ms and more — the "v" of "five", the fade of a final
# vowel — so a trim that gives up at that level stops the clip while the word is
# still audible. The end is therefore not considered over until it is under -50 dB,
# 100 ms more is kept for the sound to finish, and the last 20 ms are faded so
# nothing ever stops dead. FFmpeg never touches the pauses inside a clip.
SILENCE_TRIM_FILTER = (
    'silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.04,'
    'areverse,silenceremove=start_periods=1:start_threshold=-50dB:start_silence=0.10,'
    'afade=t=in:st=0:d=0.02,areverse'
)
# Raised whenever the rule above changes. Audio trimmed by an older rule is never
# reused — a saved line is spoken again, a saved clip requested again — because
# the part an older rule cut off cannot be put back.
TRIM_VERSION = 2
# Gemini, OpenAI and the local VoxCPM model are called one at a time: the model is
# not re-entrant and the paid APIs have rate limits of their own. Edge needs no
# turn — it is the engine a long dub runs several lines of at once.
_ENGINE_TURN = threading.Lock()


class _EngineSkipped(Exception):
    """The engine cannot be tried at all (unknown engine). The next candidate is."""


def edge_clip_name(voice: str, text: str, rate: str = EDGE_CLIP_RATE, pitch: str = EDGE_CLIP_PITCH) -> str:
    """Name stem of a saved Edge clip: the same voice saying the same words gives the same name.

    Only what changes the sound goes into the hash. Whitespace and Unicode
    composition differences do not, so they are normalised away first.
    """
    normalized = unicodedata.normalize('NFC', ' '.join(str(text).split()))
    material = '|'.join((voice, rate, pitch, normalized))
    return hashlib.sha256(material.encode('utf-8')).hexdigest()


def _edge_piece_name(stem: str, index: int, count: int) -> str:
    return f'{stem}.mp3' if count == 1 else f'{stem}.{index + 1}of{count}.mp3'


def _edge_saved_clips(stem: str, count: int) -> list[dict] | None:
    """Saved Edge clips for `stem`, one per line: [{path, seconds}], or None.

    None whenever anything is missing or unusable — a piece never written, a
    clip with no audio frames, a record that does not match — so a half-finished
    entry can never be handed out. Reads the files only: no ffprobe, no ffmpeg.
    """
    try:
        record = json.loads((tts_cache_dir('edge') / f'{stem}.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None
    lengths = record.get('seconds') if isinstance(record, dict) else None
    # A clip trimmed by an older rule has lost its ending: it is asked for again,
    # and the new clip is stored under this same name.
    if not isinstance(record, dict) or record.get('trim') != TRIM_VERSION:
        return None
    if not isinstance(lengths, list) or len(lengths) != count:
        return None
    clips: list[dict] = []
    for index, length in enumerate(lengths):
        path = tts_cache_dir('edge') / _edge_piece_name(stem, index, count)
        try:
            # A length of None means it could not be measured when the clip was made
            # (no ffprobe); the clip is still the audio, and it is measured when fitted.
            if length is not None and (not isinstance(length, (int, float)) or length <= 0):
                return None
            if path.stat().st_size < _EDGE_MIN_CLIP_BYTES:
                return None
        except OSError:
            return None
        if _frames_without_ffprobe(path) is False:
            return None
        clips.append({'path': path, 'seconds': float(length) if length is not None else None})
    return clips


def _edge_save_clips(stem: str, clips: list[Path], lengths: list[float | None]) -> None:
    """Keep freshly spoken, already-trimmed clips so the same words are never requested twice."""
    count = len(clips)
    try:
        for index, clip in enumerate(clips):
            target = tts_cache_dir('edge') / _edge_piece_name(stem, index, count)
            partial = target.with_name(f'{target.name}.part')
            try:
                shutil.copy2(clip, partial)
                os.replace(partial, target)
            except OSError:
                partial.unlink(missing_ok=True)
                raise
        # The record goes last: until it exists the pieces are ignored.
        (tts_cache_dir('edge') / f'{stem}.json').write_text(
            json.dumps({'seconds': lengths, 'trim': TRIM_VERSION}), encoding='utf-8')
    except OSError:
        pass  # a full or read-only cache only costs a repeat request later


def _edge_remember_run(stem: str, clips: list[Path], lengths: list[float | None]) -> None:
    """Keep the clips of a run of lines — every one of them, or none.

    A half-kept run would be ignored on lookup and only cost a repeat request,
    so a run with one clip that is not verifiably audible is not kept at all.
    """
    if all(_frames_without_ffprobe(clip) is True for clip in clips):
        _edge_save_clips(stem, clips, lengths)


def _edge_remember(text: str, voice: str, language_name: str, clip: Path, seconds: float | None) -> None:
    """Keep one fresh Edge clip, once it is verifiably audible."""
    from .providers import EdgeTTSProvider

    _edge_remember_run(edge_clip_name(EdgeTTSProvider._select_voice(voice, language_name), text), [clip], [seconds])


def _mp3_duration_seconds(path: Path) -> float | None:
    """Fast decoder-free MP3 duration by summing MPEG audio frame durations.

    Skips ID3v2 headers and Xing/Info/VBRI metadata frames (which ffmpeg writes
    even for an empty/silent trim). Returns 0.0 for a header-only MP3 with no
    audio frames, or None when the file is not an MP3 so callers fall back to ffprobe.
    """
    if path.suffix.lower() != '.mp3':
        return None
    try:
        data = path.read_bytes()
    except OSError:
        return None
    n = len(data)
    if n < 4:
        return 0.0
    pos = 0
    has_id3 = False
    if data[:3] == b'ID3' and n >= 10:
        has_id3 = True
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        pos = 10 + size
        if data[5] & 0x10:  # optional 10-byte footer
            pos += 10
    total = 0.0
    audio_frames = 0
    saw_frame = False
    while pos + 4 <= n:
        if data[pos] == 0xFF and (data[pos + 1] & 0xE0) == 0xE0:
            header = data[pos:pos + 4]
            length = _mp3_frame_length(header)
            seconds = _mp3_frame_seconds(header) if length else None
            if length and seconds is not None and pos + length <= n:
                frame = data[pos:pos + length]
                is_meta = (not saw_frame) and (b'Xing' in frame or b'Info' in frame or b'VBRI' in frame)
                saw_frame = True
                if not is_meta:
                    total += seconds
                    audio_frames += 1
                pos += length
                continue
        if saw_frame and data[pos:pos + 3] == b'TAG' and n - pos == 128:
            break
        if not saw_frame and not has_id3:
            return None
        break
    if audio_frames > 0:
        return total
    if has_id3 or saw_frame:
        return 0.0
    return None


def _audio_seconds(path: str) -> float | None:
    """Length of an audio file in seconds, or None when it cannot be read."""
    fast = _mp3_duration_seconds(Path(path))
    if fast is not None:
        return fast if fast > 0.0 else None
    try:
        from .main import find_media_tool
        ffprobe = find_media_tool('ffprobe')
    except Exception:
        ffprobe = None
    if not ffprobe:
        return None
    try:
        probe = subprocess.run(
            [ffprobe, '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
            capture_output=True, text=True, check=True,
        )
        return float(probe.stdout.strip() or '0')
    except (subprocess.CalledProcessError, ValueError, OSError):
        return None


def _trim_and_measure(path: str) -> float | None:
    """Remove the silence padding from a fresh clip and return how long it is now."""
    strip_audio_silence(path)
    return _audio_seconds(path)


async def _call_engine(call: Callable[[], Any]) -> Any:
    """Run one voice-engine call in a worker thread, one at a time across every caller."""
    def run_alone() -> Any:
        with _ENGINE_TURN:
            return call()

    return await run_in_threadpool(run_alone)


async def _speak(provider: str, api_key: str | None, text: str, out_path: str, *, language_name: str,
                 model: str | None, voice: str, style: str | None, speed: float,
                 on_rate_limited: Callable[[float], None] | None,
                 voice_lock: StrictVoiceLock | None = None) -> tuple[bool, float | None]:
    """Send one line to one engine.

    Returns (served from the saved Edge clips, clip length in seconds when it is
    already known). Raises whatever the engine raised.
    """
    if provider == 'edge':
        from .providers import EdgeTTSProvider

        neural = voice_lock.voice_id if voice_lock is not None else EdgeTTSProvider._select_voice(voice, language_name)
        saved = await run_in_threadpool(_edge_saved_clips, edge_clip_name(neural, text), 1)
        if saved:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)    # as a fresh request would
            await run_in_threadpool(shutil.copy2, saved[0]['path'], out_path)
            return True, saved[0]['seconds']
        options: dict[str, Any] = {}
        if on_rate_limited is not None:
            options['on_rate_limited'] = on_rate_limited
        if voice_lock is not None:
            options['voice_lock'] = voice_lock
        target_voice = voice_lock.voice_id if voice_lock is not None else voice
        await EdgeTTSProvider().synthesize(text, target_voice, out_path, language_name, **options)
        return False, None
    if provider == 'edge_warp':
        from .edge_warp import EdgeWarpProvider
        from .providers import EdgeTTSProvider

        neural = (voice_lock.voice_id if voice_lock is not None
                  else EdgeTTSProvider._select_voice(voice, language_name))
        # A trimmed clip from an earlier Edge run is the same audio whether it
        # was fetched directly or through WARP: reuse it without a request or
        # another ffmpeg trim pass.
        saved = await run_in_threadpool(_edge_saved_clips, edge_clip_name(neural, text), 1)
        if saved:
            Path(out_path).parent.mkdir(parents=True, exist_ok=True)
            await run_in_threadpool(shutil.copy2, saved[0]['path'], out_path)
            return True, saved[0]['seconds']
        options = {}
        if on_rate_limited is not None:
            options['on_rate_limited'] = on_rate_limited
        if voice_lock is not None:
            options['voice_lock'] = voice_lock
        target_voice = voice_lock.voice_id if voice_lock is not None else voice
        await EdgeWarpProvider().synthesize(text, target_voice, out_path, language_name, **options)
        return False, None
    if provider == 'gemini':
        await _call_engine(lambda: gemini_synthesize(
            api_key, text, out_path, model=model, voice=voice, style_instruction=style,
        ))
    elif provider == 'openai':
        await _call_engine(lambda: openai_synthesize(
            api_key, text, out_path, model=model, voice=voice, instructions=style, speed=speed,
        ))
    elif provider in OFFLINE_MULTILINGUAL_PROVIDERS:
        def offline() -> Any:
            if provider == 'voxcpm_onnx':
                from .voxcpm_onnx import VoxCPMOnnxProvider

                return VoxCPMOnnxProvider().synthesize(text, voice, out_path, language_name, speed=speed)
            from .voxcpm_local import VoxCPMProvider

            return VoxCPMProvider().synthesize(text, voice, out_path, language_name, speed=speed)

        await _call_engine(offline)
    else:
        raise _EngineSkipped('unknown provider')
    return False, None


async def _synthesize_with(candidates: list[str], text: str, out_path: str, *, language_name: str,
                           lang_code: str, voice_pref: str | None, model_pref: str | None, speed: float,
                           profile: dict, analysis: dict, allow_fallback: bool,
                           on_rate_limited: Callable[[float], None] | None,
                           voice_lock: StrictVoiceLock | None = None) -> dict:
    """Try the candidate engines in order until one speaks the line."""
    attempts: list[str] = []
    unavailable: list[str] = []
    for provider in candidates:
        # Skip an engine already known to have no audio for this language, so a
        # long project does not retry a broken voice 3x on every single line.
        blocked_until = _unavailable_until.get((provider, lang_code), 0.0)
        if time.monotonic() < blocked_until:
            attempts.append(f'{provider}: skipped (no audio for {language_name} just now)')
            unavailable.append(provider)
            continue
        # Only a run that agreed to change engine skips one that was rate-limited a
        # moment ago; otherwise every remaining line would repeat the same retries.
        if allow_fallback and time.monotonic() < _rate_limited_until.get(provider, 0.0):
            attempts.append(f'{provider}: skipped (rate-limited just now)')
            continue

        if provider in ('gemini', 'openai') and not api_keys.ordered_keys(provider):
            attempts.append(f'{provider}: no API key')
            continue

        model = _model_for(provider, model_pref)
        if provider in ('edge', 'edge_warp') and voice_lock is not None:
            # StrictVoiceLock is immutable and takes absolute precedence over profile/UI state.
            voice = voice_lock.voice_id
        else:
            voice = _default_voice(provider, profile.get('voice') or voice_pref)
        style = acting.style_instruction(provider, analysis)
        key = cache_key(provider, model, voice, text, style, speed)

        cached = _find_cached(provider, key)
        if cached:
            await run_in_threadpool(shutil.copy2, cached, out_path)
            return {'provider': provider, 'voice': voice, 'model': model, 'path': out_path,
                    'cached': True, 'attempts': attempts, 'trimmed': True, 'trim_version': TRIM_VERSION,
                    'clip_seconds': None}

        try:
            if provider in ('gemini', 'openai'):
                from_clip_cache, clip_seconds = await api_keys.call_with_fallback_async(
                    provider,
                    lambda k: _speak(
                        provider, k, text, out_path, language_name=language_name, model=model,
                        voice=voice, style=style, speed=speed, on_rate_limited=on_rate_limited,
                    ),
                    should_abort=lambda err: isinstance(err, (UnspeakableTextError, _EngineSkipped)),
                )
            else:
                from_clip_cache, clip_seconds = await _speak(
                    provider, None, text, out_path, language_name=language_name, model=model,
                    voice=voice, style=style, speed=speed, on_rate_limited=on_rate_limited,
                    voice_lock=voice_lock if provider in ('edge', 'edge_warp') else None,
                )
        except _EngineSkipped as reason:
            attempts.append(f'{provider}: {reason}')
            continue
        except UnspeakableTextError as error:
            # The TEXT is the problem — a line with nothing speakable in it, not an
            # engine outage. No other engine speaks this language any better, so
            # stop here and let the caller flag the line. Never blacklist: that is
            # what let one leftover untranslated line take a whole language down
            # for 600 seconds.
            attempts.append(f'{provider}: {error}')
            raise
        except SpeechRateLimitedError as error:
            # A passing condition. Blacklisting here is what used to silence a
            # healthy engine for ten minutes over one busy minute, and moving on
            # to the next engine changes the voice for the rest of the film.
            attempts.append(f'{provider}: {error}')
            _rate_limited_until[provider] = time.monotonic() + _RATE_LIMIT_MEMORY_SECONDS
            if not allow_fallback:
                raise
            continue
        except SpeechUnavailableError as error:
            attempts.append(f'{provider}: {error}')
            unavailable.append(provider)
            _unavailable_until[(provider, lang_code)] = time.monotonic() + _UNAVAILABLE_SECONDS
            continue
        except Exception as error:  # noqa: BLE001 - try the next provider only when fallback is allowed
            attempts.append(f'{provider}: {error}')
            if not allow_fallback:
                raise
            continue

        # A provider can "succeed" yet produce no audible audio — an empty or
        # header-only MP3 with no frames (that is what made exports come out with no voice).
        out_file = Path(out_path)
        if not out_file.is_file() or out_file.stat().st_size == 0 or not _has_audio(out_file):
            attempts.append(f'{provider}: produced no audible audio')
            out_file.unlink(missing_ok=True)
            continue

        if clip_seconds is None:
            clip_seconds = await run_in_threadpool(_trim_and_measure, out_path)
        _unavailable_until.pop((provider, lang_code), None)
        if provider in ('gemini', 'openai'):
            await run_in_threadpool(
                _store_cache, provider, key, Path(out_path),
                superseded=_superseded_cache_keys(provider, model, voice, text, style, speed),
            )
        elif provider in ('edge', 'edge_warp') and not from_clip_cache:
            await run_in_threadpool(_edge_remember, text, voice, language_name, Path(out_path), clip_seconds)
        return {
            'provider': provider,
            'voice': voice,
            'model': model,
            'path': out_path,
            'cached': from_clip_cache,
            'attempts': attempts,
            'trimmed': True,
            'trim_version': TRIM_VERSION,
            'clip_seconds': clip_seconds,
        }

    if unavailable and len(unavailable) == len(candidates):
        # Every engine that could run had no audio for this language: say so
        # plainly instead of burying it in the provider log.
        raise SpeechUnavailableError(
            f'No voice engine can produce {language_name} audio right now. '
            + ' '.join(attempts)
        )
    raise RuntimeError('All TTS providers failed: ' + '; '.join(attempts))


async def synthesize_line_async(text: str, out_path: str, *, provider_pref: str, language_name: str,
                                lang_code: str, voice_pref: str | None, model_pref: str | None,
                                speed: float, emotion: str, intensity: int, character_profile: dict | None,
                                analysis: dict, allow_fallback: bool = False,
                                on_rate_limited: Callable[[float], None] | None = None,
                                voice_lock: StrictVoiceLock | None = None) -> dict:
    """Synthesize one line with acting directions, cache, and fallback, without blocking the event loop.

    Returns {provider, voice, model, path, cached, attempts} as synthesize_line
    does, plus trimmed (the clip has had its silence padding removed) and
    clip_seconds (its length, or None when it could not be measured).

    Edge — the engine that goes to the network for every line of a long dub —
    runs natively on the caller's event loop, so several lines can be in flight
    at once. The other engines are called one at a time from a worker thread.

    A rate limit or a stalled connection is raised as SpeechRateLimitedError and
    nothing is blacklisted, unless allow_fallback says to try the next engine.
    `on_rate_limited`, when given, hears the length of every pause that starts
    and 0.0 once a request goes through again.
    """
    profile = character_profile or {}
    candidates = candidate_providers(provider_pref, lang_code, profile)
    return await _synthesize_with(
        candidates, text, out_path, language_name=language_name, lang_code=lang_code,
        voice_pref=voice_pref, model_pref=model_pref, speed=speed, profile=profile,
        analysis=analysis, allow_fallback=allow_fallback, on_rate_limited=on_rate_limited,
        voice_lock=voice_lock,
    )


async def synthesize_group_async(lines: list[str], out_paths: list[str], *, provider_pref: str,
                                 language_name: str, lang_code: str, voice_pref: str | None,
                                 model_pref: str | None, speed: float, emotion: str, intensity: int,
                                 character_profile: dict | None, analyses: list[dict],
                                 allow_fallback: bool = False,
                                 on_rate_limited: Callable[[float], None] | None = None,
                                 voice_lock: StrictVoiceLock | None = None) -> list[dict]:
    """Speak consecutive lines of one speaker. One result per line, each as synthesize_line_async returns.

    Edge can take the whole run of lines in one request (EdgeTTSProvider.synthesize_lines)
    and the saved clips cover the run as a unit. Every other engine — and Edge
    whenever the lines cannot be cut apart reliably — speaks the lines one by one,
    exactly as synthesize_line_async does.
    """
    profile = character_profile or {}

    async def one_by_one(candidates: list[str]) -> list[dict]:
        if candidates[:1] in (['edge'], ['edge_warp']) and len(lines) > 1:
            gate = asyncio.Semaphore(2)

            async def _one(line: str, out_path: str, analysis: dict) -> dict:
                async with gate:
                    return await _synthesize_with(
                        candidates, line, out_path, language_name=language_name, lang_code=lang_code,
                        voice_pref=voice_pref, model_pref=model_pref, speed=speed, profile=profile,
                        analysis=analysis, allow_fallback=allow_fallback, on_rate_limited=on_rate_limited,
                        voice_lock=voice_lock,
                    )

            return list(await asyncio.gather(*(
                _one(line, out_path, analysis)
                for line, out_path, analysis in zip(lines, out_paths, analyses)
            )))
        return [
            await _synthesize_with(
                candidates, line, out_path, language_name=language_name, lang_code=lang_code,
                voice_pref=voice_pref, model_pref=model_pref, speed=speed, profile=profile,
                analysis=analysis, allow_fallback=allow_fallback, on_rate_limited=on_rate_limited,
                voice_lock=voice_lock,
            )
            for line, out_path, analysis in zip(lines, out_paths, analyses)
        ]

    candidates = candidate_providers(provider_pref, lang_code, profile)
    edge_blocked = time.monotonic() < _unavailable_until.get(('edge', lang_code), 0.0)
    # A run that agreed to change engine does not ask Edge for the next run of lines
    # only to wait out the same retries again; one line at a time is the same rule.
    edge_recently_rate_limited = (
        allow_fallback and time.monotonic() < _rate_limited_until.get('edge', 0.0)
    )
    if candidates[:1] == ['edge'] and not edge_blocked and not edge_recently_rate_limited:
        from .providers import EdgeTTSProvider

        if voice_lock is not None:
            voice = voice_lock.voice_id
            neural = voice_lock.voice_id
        else:
            voice = _default_voice('edge', profile.get('voice') or voice_pref)
            neural = EdgeTTSProvider._select_voice(voice, language_name)
        spoken_as = '\n'.join(lines)
        stem = edge_clip_name(neural, spoken_as)
        saved = await run_in_threadpool(_edge_saved_clips, stem, len(lines))
        if saved:
            for clip, out_path in zip(saved, out_paths):
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)    # as a fresh request would
                await run_in_threadpool(shutil.copy2, clip['path'], out_path)
            return [
                {'provider': 'edge', 'voice': voice, 'model': None, 'path': out_path, 'cached': True,
                 'attempts': [], 'trimmed': True, 'trim_version': TRIM_VERSION, 'clip_seconds': clip['seconds']}
                for clip, out_path in zip(saved, out_paths)
            ]

        options: dict[str, Any] = {}
        if on_rate_limited is not None:
            options['on_rate_limited'] = on_rate_limited
        if voice_lock is not None:
            options['voice_lock'] = voice_lock
        try:
            spoken = await EdgeTTSProvider().synthesize_lines(lines, neural, out_paths, language_name, **options)
        except SpeechRateLimitedError:
            if not allow_fallback:
                raise
            # Edge has had all its retries: the lines go to the next engine without repeating them.
            return await one_by_one(candidates[1:])

        def line_result(out_path: str, seconds: float | None, cached: bool) -> dict:
            return {'provider': 'edge', 'voice': voice, 'model': None, 'path': out_path, 'cached': cached,
                    'attempts': [], 'trimmed': True, 'trim_version': TRIM_VERSION, 'clip_seconds': seconds}

        all_audible = (
            spoken is not None
            and await run_in_threadpool(
                lambda: all(Path(p).is_file() and Path(p).stat().st_size > 0 and _has_audio(Path(p)) for p in out_paths)
            )
        )
        if all_audible:
            lengths = list(await asyncio.gather(*(
                run_in_threadpool(_trim_and_measure, out_path) for out_path in out_paths
            )))
            results = [line_result(out_path, seconds, False) for out_path, seconds in zip(out_paths, lengths)]
            await run_in_threadpool(
                _edge_remember_run, stem, [Path(out_path) for out_path in out_paths], lengths,
            )
            return results
        for out_path in out_paths:
            Path(out_path).unlink(missing_ok=True)
        # The lines could not be cut apart, or one of them came back silent.
        from .providers import logger as _prov_logger
        _prov_logger.warning('[edge_tts] Batch of %d lines fell back to 1-by-1 synthesis', len(lines))

    warp_blocked = time.monotonic() < _unavailable_until.get(('edge_warp', lang_code), 0.0)
    warp_recently_rate_limited = (
        allow_fallback and time.monotonic() < _rate_limited_until.get('edge_warp', 0.0)
    )
    if (candidates[:1] == ['edge_warp'] and len(lines) > 1
            and not warp_blocked and not warp_recently_rate_limited):
        from .edge_warp import EdgeWarpProvider
        from .providers import EdgeTTSProvider

        if voice_lock is not None:
            voice = voice_lock.voice_id
            neural = voice_lock.voice_id
        else:
            voice = _default_voice('edge_warp', profile.get('voice') or voice_pref)
            neural = EdgeTTSProvider._select_voice(voice, language_name)
        spoken_as = '\n'.join(lines)
        stem = edge_clip_name(neural, spoken_as)
        saved = await run_in_threadpool(_edge_saved_clips, stem, len(lines))
        if saved:
            for clip, out_path in zip(saved, out_paths):
                Path(out_path).parent.mkdir(parents=True, exist_ok=True)    # as a fresh request would
                await run_in_threadpool(shutil.copy2, clip['path'], out_path)
            return [
                {'provider': 'edge_warp', 'voice': voice, 'model': None, 'path': out_path,
                 'cached': True, 'attempts': [], 'trimmed': True,
                 'trim_version': TRIM_VERSION, 'clip_seconds': clip['seconds']}
                for clip, out_path in zip(saved, out_paths)
            ]

        options: dict[str, Any] = {}
        if on_rate_limited is not None:
            options['on_rate_limited'] = on_rate_limited
        if voice_lock is not None:
            options['voice_lock'] = voice_lock
        try:
            spoken = await EdgeWarpProvider().synthesize_lines(
                lines, neural, out_paths, language_name, **options,
            )
        except SpeechRateLimitedError:
            if not allow_fallback or len(candidates) <= 1:
                raise
            # WARP has had all its retries: the lines go to the next engine without repeating them.
            return await one_by_one(candidates[1:])

        def warp_line_result(out_path: str, seconds: float | None, cached: bool) -> dict:
            return {'provider': 'edge_warp', 'voice': voice, 'model': None, 'path': out_path,
                    'cached': cached, 'attempts': [], 'trimmed': True,
                    'trim_version': TRIM_VERSION, 'clip_seconds': seconds}

        all_audible = (
            spoken is not None
            and await run_in_threadpool(
                lambda: all(Path(p).is_file() and Path(p).stat().st_size > 0 and _has_audio(Path(p)) for p in out_paths)
            )
        )
        if all_audible:
            lengths = list(await asyncio.gather(*(
                run_in_threadpool(_trim_and_measure, out_path) for out_path in out_paths
            )))
            results = [warp_line_result(out_path, seconds, False)
                       for out_path, seconds in zip(out_paths, lengths)]
            await run_in_threadpool(
                _edge_remember_run, stem, [Path(out_path) for out_path in out_paths], lengths,
            )
            return results
        for out_path in out_paths:
            Path(out_path).unlink(missing_ok=True)
        # The lines could not be cut apart, or one of them came back silent.
        from .providers import logger as _prov_logger
        _prov_logger.warning('[edge_warp_tts] Batch of %d lines fell back to 1-by-1 synthesis', len(lines))

    return await one_by_one(candidates)


def synthesize_line(text: str, out_path: str, *, provider_pref: str, language_name: str,
                    lang_code: str, voice_pref: str | None, model_pref: str | None,
                    speed: float, emotion: str, intensity: int, character_profile: dict | None,
                    analysis: dict) -> dict:
    """Synthesize one line with acting directions, cache, and fallback.

    The blocking form of synthesize_line_async, for callers that already run in
    a worker thread: a single line regenerated from the editor, a preview, an
    overlap fix. A whole dub uses synthesize_line_async instead.

    Returns {provider, voice, model, path, cached, attempts}.
    """
    return asyncio.run(
        synthesize_line_async(
            text, out_path, provider_pref=provider_pref, language_name=language_name,
            lang_code=lang_code, voice_pref=voice_pref, model_pref=model_pref, speed=speed,
            emotion=emotion, intensity=intensity, character_profile=character_profile, analysis=analysis,
        )
    )


def strip_audio_silence(path: str) -> None:
    """Trim the dead silence padding from a fresh clip, keeping the end of the last word.

    The rule is SILENCE_TRIM_FILTER, shared with the fitter's trim. The file is
    replaced only by a trim that leaves audible audio; otherwise it is kept as it is.
    """
    try:
        ffmpeg = shutil.which('ffmpeg')
        if not ffmpeg:
            try:
                from .main import find_media_tool
                ffmpeg = find_media_tool('ffmpeg')
            except Exception:
                pass
        src_path = Path(path)
        if not ffmpeg or not src_path.is_file():
            return
        try:
            header = src_path.read_bytes()[:4]
        except OSError:
            header = b''
        is_wav = header == b'RIFF' or src_path.suffix.lower() == '.wav'
        if is_wav:
            temp_out = src_path.with_name(f'clean_{src_path.stem}.wav')
            cmd = [
                ffmpeg, '-y', '-i', str(src_path),
                '-af', SILENCE_TRIM_FILTER,
                '-c:a', 'pcm_s16le', '-f', 'wav', str(temp_out),
            ]
        else:
            temp_out = src_path.with_name(f'clean_{src_path.stem}.mp3')
            cmd = [
                ffmpeg, '-y', '-i', str(src_path),
                '-af', SILENCE_TRIM_FILTER,
                '-c:a', 'libmp3lame', '-q:a', '4', '-f', 'mp3', str(temp_out),
            ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        # A fully silent clip trims to a header-only file that is not zero bytes. Accept the
        # trim only when ffprobe reads audio in it; otherwise keep the untrimmed clip.
        if res.returncode == 0 and temp_out.is_file() and temp_out.stat().st_size > 0 and _has_audio(path=temp_out):
            temp_out.replace(src_path)
        else:
            temp_out.unlink(missing_ok=True)
    except Exception:
        pass


def _has_audio(path: Path) -> bool:
    """True when the file contains audible audio frames (fast MP3/frame check, ffprobe fallback)."""
    mp3_sec = _mp3_duration_seconds(path)
    if mp3_sec is not None:
        return mp3_sec > 0.0
    checked = _frames_without_ffprobe(path)
    if checked is not None:
        return checked
    try:
        from .main import find_media_tool
        ffprobe = find_media_tool('ffprobe')
    except Exception:
        ffprobe = None
    if not ffprobe:
        return True  # cannot verify without ffprobe; keep the existing behaviour
    try:
        probe = subprocess.run(
            [ffprobe, '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
            capture_output=True, text=True, check=True,
        )
        return float(probe.stdout.strip() or '0') > 0.0
    except (subprocess.CalledProcessError, ValueError, OSError):
        return False


def preview_line(text: str, *, provider: str, language_name: str, lang_code: str,
                 voice: str | None, model: str | None, emotion: str, intensity: int,
                 character_profile: dict | None, use_openai_acting: bool, speed: float = 1.0) -> str:
    """Generate one preview line and return it as a base64 data URL for <audio>."""
    import base64

    if provider in ('gemini', 'openai') and not api_keys.has_key(provider):
        raise RuntimeError(f'{provider.capitalize()} API key is not configured (set it in API Settings).')

    character = character_profile or {}
    analysis = acting.analyze(
        text,
        character.get('previous'),
        character.get('next'),
        character.get('name'),
        language_name,
                    use_openai=use_openai_acting and provider not in OFFLINE_MULTILINGUAL_PROVIDERS,
    )
    if emotion and emotion != 'Auto':
        analysis = {**analysis, 'emotion': emotion, 'intensity': intensity}

    key = cache_key(provider, model or '', voice or '', text,
                    acting.style_instruction(provider, analysis), speed)
    cached = _find_cached(provider, key)
    if not cached:
        from .providers import models_root

        temp_dir = models_root().parent / 'cache' / 'tts' / 'preview'
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path = temp_dir / f'{key}.preview'
        synthesize_line(
            text, str(temp_path), provider_pref=provider, language_name=language_name,
            lang_code=lang_code, voice_pref=voice, model_pref=model, speed=speed,
            emotion=emotion, intensity=intensity, character_profile=character_profile,
            analysis=analysis,
        )
        cached = temp_path
    audio = Path(cached).read_bytes()
    if audio[:4] == b'RIFF':
        mime = 'audio/wav'
    elif Path(cached).suffix.lower() in ('.mp3', '.preview'):
        mime = 'audio/mpeg'
    else:
        mime = 'audio/wav'
    return f'data:{mime};base64,{base64.b64encode(audio).decode("ascii")}'
