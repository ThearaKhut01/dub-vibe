"""Per-segment dubbing: synthesize one subtitle segment on demand.

The Dubbing Track editor regenerates a single line without re-running the whole dub.
This module reuses the same synthesis path as the full dub (tts_service.synthesize_line,
with its provider fallback, cache, and acting), so there is no second TTS engine.

Failure rule: the stored audio for a segment is replaced only after new audio is written
successfully. A failed regeneration leaves the previous audio in place.
"""
from __future__ import annotations

import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

from . import tts_service

GENDER_VOICES = {'male': 'Male Voice A', 'female': 'Female Voice B'}


def voice_for_gender(gender: str | None) -> str:
    """Map the editor's Male/Female choice to the app's Edge voice label."""
    return GENDER_VOICES.get(str(gender or '').strip().lower(), GENDER_VOICES['male'])


# Consecutive lines of one speaker said with less silence than this between them
# are spoken as one request, as long as the run stays within this many characters.
MERGE_MAX_GAP = 0.3
MERGE_MAX_CHARS = 250
# Cue times are floats rounded to the millisecond; 2.3 - 2.0 is just under 0.3.
# The tolerance keeps "a pause of exactly 0.3 s" on the side of a real pause.
_GAP_TOLERANCE = 1e-9


def group_lines_for_tts(segments: list[dict[str, Any]], voice_of: Callable[[int], str], *,
                        max_gap: float = MERGE_MAX_GAP, max_chars: int = MERGE_MAX_CHARS,
                        can_merge: Callable[[int], bool] | None = None) -> list[list[int]]:
    """Group consecutive segments to speak as one request: the indexes of each group, in order.

    Two lines join only when the same speaker says them in the same voice with
    less than `max_gap` seconds of silence in between, and the run stays within
    `max_chars` characters. A speaker change or a real pause keeps lines apart.
    `can_merge(i)` rules single lines out, so one with nothing speakable in it is
    still reported on its own.

    Fewer, longer requests are what keeps a long dub inside the voice service's
    rate limit. The audio comes back as one clip per line again either way, so
    every line keeps its own timing.
    """
    groups: list[list[int]] = []
    lengths: list[int] = []
    # A group that holds a line which may not be merged accepts no further line.
    closed: list[bool] = []
    for index, segment in enumerate(segments):
        text = str(segment.get('translation') or '')
        mergeable = can_merge is None or can_merge(index)
        previous = groups[-1] if groups else None
        if previous and mergeable and not closed[-1]:
            before = segments[previous[-1]]
            gap = float(segment.get('start') or 0) - float(before.get('end') or 0)
            if (gap < max_gap - _GAP_TOLERANCE and before.get('speaker') == segment.get('speaker')
                    and voice_of(previous[-1]) == voice_of(index)
                    and lengths[-1] + 1 + len(text) <= max_chars):
                previous.append(index)
                lengths[-1] += 1 + len(text)
                continue
        groups.append([index])
        lengths.append(len(text))
        closed.append(not mergeable)
    return groups


SMART_EDGE_MAX_LINES = 16
SMART_EDGE_MAX_CHARS = 1200
SMART_EDGE_KHMER_MAX_LINES = 8
SMART_EDGE_KHMER_MAX_CHARS = 600
SMART_EDGE_KHMER_MAX_UTF8_BYTES = 1800


def _is_khmer_text(text: str) -> bool:
    return any('\u1780' <= ch <= '\u17ff' for ch in text)


def smart_edge_groups(
    segments: list[dict[str, Any]],
    voice_of: Callable[[int], str],
    *,
    max_lines: int | None = None,
    max_chars: int | None = None,
    max_utf8_bytes: int | None = None,
    language: str = '',
    can_merge: Callable[[int], bool] | None = None,
) -> list[list[int]]:
    """Batch same-voice lines into one Edge TTS request, bucketed by voice across the script.

    Uses tighter caps for Khmer (8 lines / 600 chars / 1800 UTF-8 bytes) to stay
    well inside Microsoft Edge's single SSML frame limit for 3-byte Khmer script,
    and 16 lines / 1200 chars for non-Khmer languages.
    """
    lang_is_khmer = str(language or '').strip().lower() in ('km', 'khmer')
    groups: list[list[int]] = []
    # Maps voice -> (group_index, char_count, utf8_bytes) for the currently open batch.
    open_by_voice: dict[str, tuple[int, int, int]] = {}
    for index, segment in enumerate(segments):
        text = str(segment.get('translation') or '').strip()
        mergeable = (can_merge is None or can_merge(index)) and bool(text)
        if not mergeable:
            groups.append([index])
            open_by_voice.clear()
            continue
        voice = voice_of(index)
        is_khmer = lang_is_khmer or voice.lower().startswith('km-') or _is_khmer_text(text)
        eff_lines = max_lines if max_lines is not None else (
            SMART_EDGE_KHMER_MAX_LINES if is_khmer else SMART_EDGE_MAX_LINES
        )
        eff_chars = max_chars if max_chars is not None else (
            SMART_EDGE_KHMER_MAX_CHARS if is_khmer else SMART_EDGE_MAX_CHARS
        )
        eff_bytes = max_utf8_bytes if max_utf8_bytes is not None else (
            SMART_EDGE_KHMER_MAX_UTF8_BYTES if is_khmer else 0
        )
        text_bytes = len(text.encode('utf-8'))
        active = open_by_voice.get(voice)
        if active is not None:
            group_idx, chars, nbytes = active
            bucket = groups[group_idx]
            within_bytes = (eff_bytes <= 0) or (nbytes + 1 + text_bytes <= eff_bytes)
            if len(bucket) < eff_lines and chars + 1 + len(text) <= eff_chars and within_bytes:
                bucket.append(index)
                open_by_voice[voice] = (group_idx, chars + 1 + len(text), nbytes + 1 + text_bytes)
                continue
        new_idx = len(groups)
        groups.append([index])
        open_by_voice[voice] = (new_idx, len(text), text_bytes)
    return groups


def segment_audio_dir(project_id: str, data_root: Path) -> Path:
    directory = data_root / project_id / 'segment-audio'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def synthesize_segment(
    *,
    project_id: str,
    data_root: Path,
    segment: dict[str, Any],
    previous: dict[str, Any] | None,
    voice: str,
    provider: str,
    language_name: str,
    lang_code: str,
    speed: float = 1.0,
) -> dict[str, Any]:
    """Synthesize `segment['translation']` and return the new audio entry.

    Writes to a temporary file first and only then replaces the segment's audio file, so a
    failed run never leaves a half-written or missing clip. Raises RuntimeError on failure.
    """
    text = str(segment.get('translation') or '').strip()
    if not text:
        raise ValueError('Write the dubbed text before generating audio.')

    directory = segment_audio_dir(project_id, data_root)
    segment_id = str(segment['id'])
    final_path = directory / f'{segment_id}.mp3'
    temp_path = directory / f'{segment_id}.tmp.mp3'

    try:
        result = tts_service.synthesize_line(
            text, str(temp_path), provider_pref=provider, language_name=language_name,
            lang_code=lang_code, voice_pref=voice, model_pref=None, speed=speed,
            emotion='Auto', intensity=70, character_profile=None,
            analysis={'emotion': 'Neutral', 'intensity': 70, 'style': 'Natural',
                      'pacing': 'Natural', 'pause_before': False, 'analyzer': 'none'},
        )
        if not temp_path.is_file() or temp_path.stat().st_size == 0:
            raise RuntimeError('The voice engine returned no audio.')
        shutil.move(str(temp_path), str(final_path))
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise

    # Set by the voice service: the clip has had its silence padding removed by
    # trimming rule tts_service.TRIM_VERSION, and its length was measured then. The
    # caller keeps both on the stored entry: `trimmed` so the clip is never trimmed
    # again, the version so audio trimmed by an older rule is spoken again.
    from_trimmed = {'trimmed': True, 'trim_version': tts_service.TRIM_VERSION} if result.get('trimmed') else {}

    return {
        'id': segment['id'],
        'start': segment['start'],
        'end': segment['end'],
        'source_start': float(segment['start']),
        'text': text,
        'character': segment.get('speaker') or 'Speaker 1',
        'voice': f"{result['provider']}:{result['voice']}",
        'gender': 'Female' if voice == GENDER_VOICES['female'] else 'Male',
        'path': str(final_path),
        'generated_text': text,
        'previous_path': previous.get('path') if previous else None,
        **from_trimmed,
        'clip_seconds': result.get('clip_seconds'),
    }


def keep_audio_by_id(
    old_audio: list[dict[str, Any]], segments: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Keep audio for segments that still exist and whose text did not change.

    Used after structural edits (split, merge, delete). The old full-project reset forced a
    complete re-dub; keeping per-id audio lets the editor regenerate only what changed.
    A clip is kept only when its text still matches the segment's current translation.
    """
    current = {str(segment['id']): segment for segment in segments}
    kept: list[dict[str, Any]] = []
    for audio in old_audio:
        segment = current.get(str(audio.get('id')))
        if segment is None:
            continue
        if str(audio.get('text') or '') != str(segment.get('translation') or ''):
            continue
        kept.append({**audio, 'start': segment['start'], 'end': segment['end']})
    return kept


def timing_problems(segments: list[dict[str, Any]], duration: float | None) -> list[dict[str, Any]]:
    """Find invalid timecodes, overlaps, and out-of-range segments for the editor to warn about."""
    problems: list[dict[str, Any]] = []
    ordered = sorted(segments, key=lambda item: float(item.get('start') or 0))
    for index, segment in enumerate(ordered):
        sid = str(segment.get('id'))
        start = float(segment.get('start') or 0)
        end = float(segment.get('end') or 0)
        if end <= start:
            problems.append({'segment': sid, 'kind': 'invalid', 'message': 'End is not after start.'})
        if duration is not None and end > duration + 0.05:
            problems.append({'segment': sid, 'kind': 'beyond_video', 'message': 'Segment ends after the video.'})
        if index + 1 < len(ordered):
            nxt = ordered[index + 1]
            if end > float(nxt.get('start') or 0) + 1e-6:
                problems.append({
                    'segment': sid, 'kind': 'overlap',
                    'message': f'Overlaps the next segment by {end - float(nxt.get("start") or 0):.2f}s.',
                })
    return problems


def fit_report(clip_seconds: float | None, slot_seconds: float) -> dict[str, Any]:
    """Compare a generated clip with its time slot. Speech is never cut to fit: an overrun is
    reported so the user can shorten the text or retime the line."""
    slot = max(0.0, float(slot_seconds))
    if clip_seconds is None:
        return {'clip_seconds': None, 'slot_seconds': round(slot, 3), 'overrun_seconds': 0.0, 'fits': True}
    clip = round(float(clip_seconds), 3)
    overrun = round(max(0.0, clip - slot), 3)
    return {
        'clip_seconds': clip,
        'slot_seconds': round(slot, 3),
        'overrun_seconds': overrun,
        'fits': overrun <= 0.05,
    }


# How far a line may be time-compressed before it is reported instead. 1.35 matches
# main._MAX_DUB_TEMPO so clips in 1.20x..1.35x are fitted once cleanly (pitch preserved)
# instead of being re-encoded a second time during overlap resolution.
MAX_FIT_TEMPO = 1.35
MIN_FIT_RATIO = 1.02


def _probe_seconds(ffprobe: str, media_path: str) -> float:
    completed = subprocess.run(
        [ffprobe, '-v', 'error', '-show_entries', 'format=duration',
         '-of', 'default=noprint_wrappers=1:nokey=1', media_path],
        capture_output=True, text=True, timeout=30, check=True,
    )
    return float(completed.stdout.strip())


def _media_tool(name: str) -> str | None:
    """ffmpeg/ffprobe from PATH (main passes the bundled ones when it has them)."""
    return shutil.which(name) or shutil.which(f'{name}.exe')


def fit_clip_to_slot(clip_path: str, slot_seconds: float, *,
                     max_tempo: float = MAX_FIT_TEMPO,
                     ffmpeg: str | None = None, ffprobe: str | None = None,
                     clip_seconds: float | None = None) -> dict[str, Any]:
    """Time-compress a clip that runs past its cue; never cut speech, never speed past ``max_tempo``.

    ``atempo`` is used (pitch preserved). The file is only rewritten when it really
    overruns, and the returned report says what happened either way.

    ``clip_seconds`` is a length already known for this clip (one served from the
    saved clips). It is used as the measurement, so nothing is probed unless the
    clip really has to be compressed.
    """
    slot = max(0.05, float(slot_seconds))
    empty = {'clip_seconds': None, 'slot_seconds': round(slot, 3), 'overrun_seconds': 0.0,
             'fits': True, 'tempo': 1.0}
    target = Path(str(clip_path or ''))
    if not target.is_file():
        return empty
    try:
        measured = float(clip_seconds) if clip_seconds else None
    except (TypeError, ValueError):
        measured = None
    ffprobe = ffprobe or _media_tool('ffprobe')
    ffmpeg = ffmpeg or _media_tool('ffmpeg')
    if measured is None:
        if not ffprobe or not ffmpeg:
            return empty
        try:
            measured = _probe_seconds(ffprobe, str(target))
        except (subprocess.SubprocessError, ValueError, OSError):
            return empty

    tempo = 1.0
    if measured > slot * MIN_FIT_RATIO and ffmpeg and ffprobe:
        tempo = round(min(measured / slot, max_tempo), 3)
        temp = target.with_name(f'{target.stem}.fit{target.suffix}')
        try:
            subprocess.run(
                [ffmpeg, '-y', '-i', str(target), '-vn', '-filter:a', f'atempo={tempo:.4f}',
                 '-c:a', 'libmp3lame' if target.suffix.lower() == '.mp3' else 'pcm_s16le', str(temp)],
                capture_output=True, text=True, check=True, timeout=120,
            )
            temp.replace(target)
            measured = _probe_seconds(ffprobe, str(target))
        except (subprocess.SubprocessError, OSError):
            temp.unlink(missing_ok=True)
            tempo = 1.0
    report = fit_report(measured, slot)
    report['tempo'] = tempo
    return report


def fit_entry(entry: dict[str, Any], *, max_tempo: float = MAX_FIT_TEMPO,
              ffmpeg: str | None = None, ffprobe: str | None = None,
              clip_seconds: float | None = None) -> dict[str, Any]:
    """Fit one stored clip to its cue and record the report on the entry."""
    slot = float(entry.get('end') or 0) - float(entry.get('start') or 0)
    report = fit_clip_to_slot(str(entry.get('path') or ''), slot, max_tempo=max_tempo,
                              ffmpeg=ffmpeg, ffprobe=ffprobe, clip_seconds=clip_seconds)
    entry['fit'] = report
    return report


def engine_of_clip(clip: dict[str, Any] | None, fallback: str = 'auto') -> str:
    """The TTS engine that produced a clip, read from its recorded voice ('engine:voice').

    Used so re-synthesis (overlap fixes) keeps the same engine instead of re-routing through
    'auto', which can pick a different engine (for example a generic fallback voice).
    """
    voice = str((clip or {}).get('voice') or '')
    engine = voice.split(':', 1)[0].strip() if ':' in voice else ''
    return engine or fallback
