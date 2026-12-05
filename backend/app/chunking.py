from __future__ import annotations

import re
from typing import Any


def format_timestamp(seconds: float) -> str:
    """Format seconds as a WebVTT timestamp (HH:MM:SS.mmm)."""
    total_ms = max(0.0, seconds) * 1000
    hours = int(total_ms // 3600000)
    minutes = int(total_ms // 60000 % 60)
    secs = int(total_ms // 1000 % 60)
    milliseconds = int(total_ms % 1000)
    return f'{hours:02d}:{minutes:02d}:{secs:02d}.{milliseconds:03d}'


SUBTITLE_LINE_CHARS = 42
SUBTITLE_MAX_LINES = 5


def wrap_subtitle_lines(text: str, line_chars: int = SUBTITLE_LINE_CHARS) -> list[str]:
    """Wrap text into display lines of at most line_chars (a single long word stays whole)."""
    words = re.sub(r'\s+', ' ', text or '').strip().split()
    lines: list[str] = []
    current = ''
    for word in words:
        candidate = f'{current} {word}' if current else word
        if current and len(candidate) > line_chars:
            lines.append(current)
            current = word
        else:
            current = candidate
    if current:
        lines.append(current)
    return lines


def split_subtitle_cues(segment: dict[str, Any], max_lines: int = SUBTITLE_MAX_LINES) -> list[dict[str, Any]]:
    """Return one or more cues for a segment, each holding at most max_lines lines.

    Cues that fit are returned unchanged. Longer text is split at word boundaries,
    and the segment's time window is divided in proportion to each part's length.
    """
    text = str(segment.get('text', '')).strip()
    lines = wrap_subtitle_lines(text)
    if len(lines) <= max_lines:
        return [{**segment, 'text': '\n'.join(lines)}]

    start = float(segment.get('start', 0.0))
    end = float(segment.get('end', 0.0))
    total_chars = sum(len(line) for line in lines)
    cues: list[dict[str, Any]] = []
    cursor = start
    for offset in range(0, len(lines), max_lines):
        part = lines[offset:offset + max_lines]
        part_chars = sum(len(line) for line in part)
        part_end = end if offset + max_lines >= len(lines) else cursor + (end - start) * part_chars / total_chars
        cues.append({**segment, 'start': round(cursor, 3), 'end': round(part_end, 3), 'text': '\n'.join(part)})
        cursor = part_end
    return cues


# --- Sentence-aware merging -------------------------------------------------
#
# Whisper cuts a spoken sentence at a VAD boundary, not at its end: a 4.5 s line
# "...giving him an" and a 1.8 s tail "ominous aura." arrive as two segments with
# a 0.02 s gap between them. Left alone, the tail is translated as a sentence of
# its own, spoken as one ("ominous aura."), and speed-fitted on its own — the
# playback stutters at the seam. The same happens to a Khmer `។` tail.
#
# These helpers rejoin the halves of one sentence before anything downstream
# (translation, dubbing, the timeline) sees them.

# A segment ending in one of these has finished its sentence: never merge past it,
# however small the gap to the next segment is. `…` is listed because the user
# asked for it; the full-width marks are the same stop for Chinese, which Whisper
# also splits here.
TERMINAL_PUNCTUATION = frozenset('.!?…。？！។៕')
# Closing marks that may sit after the stop ("...aura.”", "(….)").
_TRAILING_CLOSERS = '"\'”’»)]}）】」』'
# A space is never written before one of these.
_NO_SPACE_BEFORE = frozenset('.,!?;:…、。！？។៕៖)]}»”’\'"')

MERGE_MAX_GAP = 1.0          # seconds of silence that may still hold one sentence apart
MERGE_MAX_CHARS = 320        # characters a merged line may hold
MERGE_MAX_DURATION = 15.0    # seconds a merged line may span
TAIL_MAX_SECONDS = 2.0       # a "short tail": at most this long...
TAIL_MAX_CHARS = 25          # ...or this many characters
TAIL_MAX_GAP = 0.3           # ...and this close to the line it belongs to


def is_khmer(char: str) -> bool:
    """True for a Khmer-script character (U+1780–U+17FF)."""
    return bool(char) and '\u1780' <= char <= '\u17ff'


def ends_sentence(text: str, terminal: frozenset[str] = TERMINAL_PUNCTUATION) -> bool:
    """True when `text` ends a sentence (terminal punctuation, ignoring trailing quotes)."""
    stripped = str(text or '').strip()
    while stripped and stripped[-1] in _TRAILING_CLOSERS:
        stripped = stripped[:-1].rstrip()
    return bool(stripped) and stripped[-1] in terminal


def join_sentence_text(left: str, right: str) -> str:
    """Join two halves of one sentence the way that script writes them.

    English needs a space ("giving him an" + "ominous aura."). Khmer does not: its
    words are written without spaces, so a rejoined line reads "...មុតស្រួច។" and
    never "...មុខ ។". No space goes before closing punctuation in any script.
    """
    left = str(left or '').strip()
    right = str(right or '').strip()
    if not left:
        return right
    if not right:
        return left
    if is_khmer(left[-1]) and is_khmer(right[0]):
        return left + right
    if right[0] in _NO_SPACE_BEFORE:
        return left + right
    return f'{left} {right}'


def join_sentence_texts(parts: list[str]) -> str:
    """Join any number of sentence fragments, left to right."""
    joined = ''
    for part in parts:
        joined = join_sentence_text(joined, part)
    return joined


def sentence_text(segment: dict[str, Any]) -> str:
    """The line the dub will speak: its translation when there is one, else the source."""
    return str(segment.get('translation') or '').strip() or str(segment.get('text') or '').strip()


def _start(segment: dict[str, Any]) -> float:
    return float(segment.get('start') or 0.0)


def _end(segment: dict[str, Any]) -> float:
    return float(segment.get('end') or 0.0)


def _field(segment: dict[str, Any], key: str) -> str:
    return str(segment.get(key) or '').strip()


def _same_voice(first: dict[str, Any], other: dict[str, Any]) -> bool:
    """Same speaker, same voice, same gender — a missing value matches anything."""
    for key in ('speaker', 'voice', 'gender'):
        left, right = _field(first, key), _field(other, key)
        if left and right and left != right:
            return False
    return True


def _is_short_tail(segment: dict[str, Any], gap: float) -> bool:
    """A 1–2 s / few-word clip hugging the line before it.

    Diarization cannot label a clip this short reliably, so a mismatched or empty
    speaker is not evidence against it belonging to the line it follows.
    """
    duration = _end(segment) - _start(segment)
    chars = len(sentence_text(segment))
    return gap <= TAIL_MAX_GAP and (duration <= TAIL_MAX_SECONDS or chars <= TAIL_MAX_CHARS)


def _can_join(group: list[dict[str, Any]], nxt: dict[str, Any], *,
              max_gap: float, max_chars: int, max_duration: float) -> bool:
    first, last = group[0], group[-1]
    gap = _start(nxt) - _end(last)
    if gap > max_gap:
        return False
    if _end(nxt) - _start(first) > max_duration:
        return False
    joined = join_sentence_texts([sentence_text(item) for item in [*group, nxt]])
    if len(joined) > max_chars:
        return False
    return _same_voice(first, nxt) or _is_short_tail(nxt, gap)


def _combine(group: list[dict[str, Any]]) -> dict[str, Any]:
    """One segment holding the whole sentence, timed from its first word to its last."""
    first = group[0]
    if len(group) == 1:
        return {**first}
    start = _start(first)
    end = _end(group[-1])
    combined: dict[str, Any] = {**first, 'start': round(start, 3), 'end': round(end, 3)}
    combined['text'] = join_sentence_texts([str(item.get('text') or '') for item in group])
    translations = [str(item.get('translation') or '') for item in group]
    if any(part.strip() for part in translations):
        combined['translation'] = join_sentence_texts(translations)
    # The sentence is spoken in the voice of the line it started in; a value only a
    # tail carries is inherited rather than dropped.
    for key in ('speaker', 'voice', 'gender'):
        if not _field(combined, key):
            for item in group[1:]:
                if _field(item, key):
                    combined[key] = item[key]
                    break
    # Audio written for a half-sentence must not be reused for the whole one.
    combined.pop('path', None)
    combined.pop('fit', None)
    if 'duration' in combined:
        combined['duration'] = round(end - start, 3)
    return combined


def merge_split_sentences(
    segments: list[dict[str, Any]], *,
    max_gap: float = MERGE_MAX_GAP,
    max_chars: int = MERGE_MAX_CHARS,
    max_duration: float = MERGE_MAX_DURATION,
) -> list[dict[str, Any]]:
    """Rejoin the halves of a sentence Whisper (or a translation) split apart.

    A line is merged forward while its text does not end a sentence, the next line
    starts within `max_gap` seconds, and the result stays inside `max_chars` and
    `max_duration`. A line that ends a sentence closes the run even at a 0.00 s gap,
    so a complete Khmer sentence is never swallowed by the one after it. Short tails
    merge even when diarization gave them a different or empty speaker.

    The returned list is new; the input segments are not modified.
    """
    merged: list[dict[str, Any]] = []
    index = 0
    total = len(segments)
    while index < total:
        group = [segments[index]]
        cursor = index + 1
        while cursor < total:
            if ends_sentence(sentence_text(group[-1])):
                break
            if not _can_join(group, segments[cursor], max_gap=max_gap,
                             max_chars=max_chars, max_duration=max_duration):
                break
            group.append(segments[cursor])
            cursor += 1
        merged.append(_combine(group))
        index = cursor
    return merged


class SmartChunkEngine:
    """Split long speech into stable, export-friendly chunks for dubbing workflows."""

    def chunk_text(self, text: str, max_chars: int = 180, min_chars: int = 60) -> list[str]:
        normalized = re.sub(r"\s+", ' ', text or '').strip()
        if not normalized:
            return []

        tokens = normalized.split()
        if len(normalized) <= max_chars:
            return [normalized]

        chunks: list[str] = []
        current = ''

        for token in tokens:
            candidate = f'{current} {token}'.strip() if current else token
            if current and len(candidate) > max_chars:
                if len(current) < min_chars and len(token) <= max_chars:
                    current = candidate
                    continue
                chunks.append(current.strip())
                current = token
            else:
                current = candidate

        if current.strip():
            chunks.append(current.strip())

        if not chunks:
            chunks = [normalized[:max_chars]]

        return [chunk for chunk in chunks if chunk]

    def build_segments(self, text: str, chunk_duration: float = 3.0) -> list[dict[str, Any]]:
        chunks = self.chunk_text(text)
        cursor = 0.0
        segments: list[dict[str, Any]] = []

        for index, chunk in enumerate(chunks):
            start = cursor
            end = start + max(chunk_duration, len(chunk) / 18.0)
            segments.append(
                {
                    'id': f'chunk_{index + 1}',
                    'start': round(start, 2),
                    'end': round(end, 2),
                    'speaker': f'Speaker {index % 2 + 1}',
                    'text': chunk,
                    'duration': round(end - start, 2),
                }
            )
            cursor = end + 0.25

        return segments

    def build_vtt(self, segments: list[dict[str, Any]]) -> str:
        lines = ['WEBVTT', '']
        cues = [cue for segment in segments for cue in split_subtitle_cues(segment)]
        for index, cue in enumerate(cues):
            start = format_timestamp(float(cue.get('start', 0.0)))
            end = format_timestamp(float(cue.get('end', 0.0)))
            lines.append(f'{index + 1}')
            lines.append(f'{start} --> {end}')
            lines.append(str(cue.get('text', '')).strip())
            lines.append('')
        return '\n'.join(lines).strip() + '\n'

    @staticmethod
    def _format_timestamp(seconds: float) -> str:
        return format_timestamp(seconds)
