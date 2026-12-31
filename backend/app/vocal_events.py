"""Selective dialogue removal: preserve human emotional vocalizations.

HTDemucs puts every human sound — spoken lines, screams, laughter, crying,
gasps, sighs, breathing — into the ``vocals`` stem. Export used to discard that
stem wholesale, so emotional vocalizations vanished with the dialogue.

This module analyses the separated vocal stem using two independent kinds of
evidence:

1. ASR evidence (Faster-Whisper word/segment timestamps + text) — identifies
   lexical speech, and classifies isolated non-lexical tokens ("Ahhhh!",
   "Hmm...", "Huh?!") versus interjections inside spoken sentences.
2. Acoustic evidence computed from the waveform itself — frame RMS envelope,
   spectral centroid, spectral flatness, zero-crossing rate and periodicity
   (autocorrelation). Loud, sustained, pitched/noisy regions with no lexical
   ASR coverage are treated as non-speech vocalizations.

The two are fused into discrete event candidates. Only confirmed spoken
dialogue is removed; confirmed emotional vocalizations are kept. Each event
is editable (keep/remove) and renders into ``original-nonverbal.wav`` with
raised-cosine transitions (no hard cuts, no clicks), sample-aligned with the
other stems.

Pure DSP + numpy/scipy/soundfile only — no new model dependencies.
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Callable, Iterable

import numpy as np

HOP_S = 0.02
FRAME_S = 0.05
MIN_ACTIVE_S = 0.08
MERGE_GAP_S = 0.12
SPEECH_PAD_S = 0.055
EVENT_PAD_S = 0.04
FADE_S = 0.012
# Relative to the loudest vocal frames (99.5th percentile). Separated vocal
# stems carry residual bed bleed around -30..-40 dB below speech, so a lower
# gate marks the whole track active and turns bleed into false events.
ACTIVE_REL_DB = -24.0
ACTIVE_ABS_DB = -55.0
MIN_EVENT_S = 0.09
SPEECH_OVERLAP_REMOVE = 0.55

# Optional vocal-event classifier (e.g. AudioSet AST) rescue thresholds.
# A classifier may keep a region the acoustic gate rejected only when its
# vocalization score clearly dominates the speech/singing score. Inside a
# known spoken utterance the bar is higher so a misclassified word tail or
# breath can never leak original dialogue under the dub.
CLASSIFIER_MAX_REGIONS = 32
CLASSIFIER_RESCUE_SCORE = 0.30
CLASSIFIER_RESCUE_LABEL_SCORE = 0.15
CLASSIFIER_RESCUE_MARGIN = 1.5
CLASSIFIER_STRONG_SCORE = 0.50
CLASSIFIER_STRONG_LABEL_SCORE = 0.30
CLASSIFIER_STRONG_MARGIN = 2.5
CLASSIFIER_TYPE_SCORE = 0.25
CLASSIFIER_STRONG_TYPES = frozenset({'scream', 'crying', 'laughter', 'gasp'})

# Tokens that are vocal sounds rather than words. Kept deliberately narrow so
# ordinary words like "yes", "no", "hey", "hi", "hello" stay lexical speech.
_NONLEXICAL_RE = re.compile(
    r'^(?:'
    r'a+h*|a+a+h+|a+w+|a+y+|'
    r'o+h*|o+o+h*|o+w+|'
    r'u+h*|u+m*|u+g+h*|'
    r'e+h*|e+w+|'
    r'h+m+|m+|m+h*m+|'
    r'h+u+h+|h+e+h+|h+a+h*a*|h+a+w+|h+e+y+|'
    r'h+i+h*|h+i+s+|'
    r'h+y+p+e+|h+y+p+u+h*|'
    r'p+s+t+|s+h+h*|s+h+u+s+h*|'
    r'w+h+o+a+|w+h+e+e+|w+o+w+|w+o+h+|'
    r'y+a+y+|y+i+k+e+s+|g+a+s+p+|'
    r'o+w+|o+u+c+h+|u+g+h+|b+r+r+|'
    r'h+m+m+|h+u+h+|h+e+h+|'
    r'l+a+u+g+h+|c+r+y+|s+c+r+e+a+m+|'
    r's+o+b+|'
    r'a*h+a+h+a*|'
    r'a+'
    r')$'
)

_VOWEL_ONLY_RE = re.compile(r'^[aeiouywh]+$')
_LAUGH_RE = re.compile(r'^(?:h?[aeiou]h?)+$|^(?:ha|he|hi|ho|ha ha|he he|laugh)+$')
_CRY_RE = re.compile(r'^(?:sob|sob?bing|cry|crying|whimper|sniff)+$')
_SCREAM_RE = re.compile(r'^(?:a+h+|o+h+|e+h+|a+a+h+|scream|screaming|shout|shouting|yell|yelling)+$')


# Non-Latin interjection characters Whisper writes for isolated vocal sounds
# (Chinese/Khmer/Japanese dubs etc. are transcribed in their own script). Any
# token built only from these is a non-lexical sound, not spoken dialogue.
_INTERJECTION_CHARS = set(
    '啊哦嗯唔呃额唉哎嗨嘿哈呵嘻呜嘤咦噢喔呐哼呀哇耶哟呦嘛'
)
_LAUGH_CHARS = set('哈呵嘻')
_CRY_CHARS = set('呜嘤')


def _token_text(value: str) -> str:
    # Keep letters from every script: Chinese, Khmer, Thai, Cyrillic, Arabic...
    # Stripping non-ASCII characters made every non-Latin transcript token
    # vanish, so the analyzer saw "no speech" and kept whole dialogues.
    return ''.join(ch for ch in str(value or '').lower() if ch.isalpha() or ch == "'")


def is_nonlexical_token(token: str) -> bool:
    """True for pure vocal-sound tokens such as ``ah``, ``ohhhh``, ``hmm``."""
    raw = str(token or '').strip()
    if not raw:
        return False
    cleaned = _token_text(raw)
    if not cleaned:
        return False
    if cleaned in {'a', 'i'}:
        return False  # articles/pronouns, not vocalizations
    if all(ch in _INTERJECTION_CHARS for ch in cleaned):
        return True
    if _NONLEXICAL_RE.match(cleaned) or _LAUGH_RE.match(cleaned) or _VOWEL_ONLY_RE.match(cleaned):
        # Single short vowels ("a", "I") are words; multi-letter vowel runs and
        # known interjection patterns are non-lexical vocal sounds.
        return len(cleaned) >= 2
    return False


def is_lexical_token(token: str) -> bool:
    cleaned = _token_text(token)
    if not cleaned:
        return False
    return not is_nonlexical_token(token)


def segment_is_nonverbal_text(text: str) -> bool:
    """True when every meaningful token in ``text`` is non-lexical."""
    tokens = [tok for tok in re.split(r'\s+', str(text or '').strip()) if _token_text(tok)]
    if not tokens:
        return False
    has_nonlexical = False
    for tok in tokens:
        if is_lexical_token(tok):
            return False
        has_nonlexical = True
    return has_nonlexical


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _merge_spans(spans: Iterable[tuple[float, float]], gap: float = 0.0,
                 limit: float | None = None) -> list[tuple[float, float]]:
    cleaned: list[tuple[float, float]] = []
    for start, end in spans:
        s = max(0.0, float(start))
        e = float(end)
        if limit is not None:
            e = min(float(limit), e)
        if e - s > 1e-4:
            cleaned.append((s, e))
    cleaned.sort()
    merged: list[tuple[float, float]] = []
    for s, e in cleaned:
        if merged and s <= merged[-1][1] + gap:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))
    return merged


def _segment_tokens(segment: dict[str, Any]) -> list[dict[str, Any]]:
    """Word-level tokens for a segment: ASR words when present, else even split."""
    start = float(segment.get('start') or 0.0)
    end = float(segment.get('end') or start)
    text = str(segment.get('text') or segment.get('source_text') or '').strip()
    words = segment.get('words') or []
    tokens: list[dict[str, Any]] = []
    if words:
        for word in words:
            raw = str(word.get('word') or word.get('text') or '').strip()
            if not _token_text(raw):
                continue
            w_start = float(word.get('start', start))
            w_end = float(word.get('end', w_start + 0.02))
            if w_end <= w_start:
                w_end = w_start + 0.02
            tokens.append({
                'text': raw,
                'start': max(0.0, w_start),
                'end': w_end,
                'probability': float(word.get('probability', 0.8) or 0.8),
            })
        return tokens
    raw_tokens = [tok for tok in re.split(r'\s+', text) if _token_text(tok)]
    if not raw_tokens:
        return []
    duration = max(0.05, end - start)
    step = duration / len(raw_tokens)
    for index, raw in enumerate(raw_tokens):
        tokens.append({
            'text': raw,
            'start': start + index * step,
            'end': start + (index + 1) * step,
            'probability': 0.7,
        })
    return tokens


def build_asr_evidence(segments: list[dict[str, Any]] | None,
                       duration: float) -> dict[str, Any]:
    """Classify ASR tokens into speech spans and isolated non-lexical spans."""
    segments = segments or []
    all_tokens: list[dict[str, Any]] = []
    for seg_index, segment in enumerate(segments):
        seg_tokens = _segment_tokens(segment)
        has_lexical = any(is_lexical_token(tok['text']) for tok in seg_tokens)
        for tok in seg_tokens:
            tok = dict(tok)
            tok['segment_index'] = seg_index
            tok['lexical'] = is_lexical_token(tok['text'])
            tok['segment_has_lexical'] = has_lexical
            all_tokens.append(tok)
    all_tokens.sort(key=lambda item: item['start'])
    lexical_spans = [(tok['start'], tok['end']) for tok in all_tokens if tok['lexical']]
    lexical_merged = _merge_spans(lexical_spans, gap=0.0)

    speech_spans: list[tuple[float, float]] = []
    isolated_nonlexical: list[dict[str, Any]] = []
    for tok in all_tokens:
        if tok['lexical']:
            speech_spans.append((tok['start'], tok['end']))
            continue
        # An interjection inside a spoken sentence (or right next to lexical
        # words of the same utterance) is spoken dialogue, not a vocalization.
        if tok['segment_has_lexical']:
            speech_spans.append((tok['start'], tok['end']))
            continue
        near_lexical = False
        for l_start, l_end in lexical_merged:
            gap = max(l_start - tok['end'], tok['start'] - l_end)
            if gap <= 0.35:
                near_lexical = True
                break
        if near_lexical:
            speech_spans.append((tok['start'], tok['end']))
        else:
            isolated_nonlexical.append(tok)
    speech_merged = _merge_spans(
        speech_spans,
        gap=0.02,
        limit=duration,
    )
    padded = [(max(0.0, s - SPEECH_PAD_S), min(duration, e + SPEECH_PAD_S)) for s, e in speech_merged]
    # Whole ASR segment envelopes (first word .. last word): a short breath or
    # mouth sound in the pause between words belongs to the spoken sentence
    # and must not become a preserved vocalization on its own.
    utterance_spans: list[tuple[float, float]] = []
    for seg_index in range(len(segments)):
        seg_tokens = [tok for tok in all_tokens if tok['segment_index'] == seg_index]
        if seg_tokens:
            u_start = max(0.0, min(tok['start'] for tok in seg_tokens))
            u_end = min(duration, max(tok['end'] for tok in seg_tokens))
            if u_end > u_start:
                utterance_spans.append((u_start, u_end))
    return {
        'speech_spans': _merge_spans(padded, gap=0.0, limit=duration),
        'utterance_spans': utterance_spans,
        'isolated_nonlexical': isolated_nonlexical,
        'all_tokens': all_tokens,
    }


def _frame_rms_db(mono: np.ndarray, sr: int) -> tuple[np.ndarray, float]:
    """Per-hop RMS in dBFS and hop length in samples."""
    hop = max(1, int(round(sr * HOP_S)))
    win = max(hop, int(round(sr * FRAME_S)))
    if mono.size == 0:
        return np.zeros(0, dtype=np.float32), hop
    if mono.size < win:
        pad = np.zeros(win - mono.size, dtype=np.float32)
        padded = np.concatenate([mono, pad])
    else:
        padded = mono
    count = 1 + (padded.size - win) // hop
    starts = np.arange(count) * hop
    # Cumulative sum gives O(n) frame energies without a Python loop.
    sq = np.concatenate([[0.0], np.cumsum(padded.astype(np.float64) ** 2)])
    energy = (sq[starts + win] - sq[starts]) / float(win)
    rms = np.sqrt(np.maximum(energy, 0.0))
    db = 20.0 * np.log10(rms + 1e-7)
    return db.astype(np.float32), hop


def detect_active_regions(mono: np.ndarray, sr: int, duration: float) -> list[dict[str, float]]:
    """Energy-based active vocal regions (screams, speech, breaths, gasps)."""
    db, hop = _frame_rms_db(mono, sr)
    if db.size == 0:
        return []
    peak_db = float(np.percentile(db, 99.5))
    threshold = max(ACTIVE_ABS_DB, peak_db + ACTIVE_REL_DB)
    active = db > threshold
    regions: list[dict[str, float]] = []
    frame_s = hop / float(sr)
    index = 0
    n = active.size
    while index < n:
        if not active[index]:
            index += 1
            continue
        start_i = index
        while index < n and active[index]:
            index += 1
        start_t = start_i * frame_s
        end_t = min(duration, index * frame_s + FRAME_S * 0.5)
        if end_t - start_t >= MIN_ACTIVE_S:
            peak = float(np.max(db[start_i:index]))
            mean_db = float(np.mean(db[start_i:index]))
            regions.append({
                'start': round(start_t, 4),
                'end': round(end_t, 4),
                'peak_db': peak,
                'mean_db': mean_db,
                'rel_db': peak - peak_db,
            })
    # Join tiny gaps so one laugh/gasp/cry isn't shattered into fragments.
    merged: list[dict[str, float]] = []
    for region in regions:
        if merged and region['start'] <= merged[-1]['end'] + MERGE_GAP_S:
            merged[-1]['end'] = max(merged[-1]['end'], region['end'])
            merged[-1]['peak_db'] = max(merged[-1]['peak_db'], region['peak_db'])
            merged[-1]['mean_db'] = max(merged[-1]['mean_db'], region['mean_db'])
            merged[-1]['rel_db'] = max(merged[-1]['rel_db'], region['rel_db'])
        else:
            merged.append(dict(region))
    return merged


def _slice_samples(audio: np.ndarray, sr: int, start: float, end: float) -> np.ndarray:
    s = max(0, int(round(start * sr)))
    e = max(s, min(audio.shape[0], int(round(end * sr))))
    return audio[s:e]


def acoustic_features(mono: np.ndarray, sr: int, start: float, end: float) -> dict[str, float]:
    """DSP features for one audio region (no external ML dependency)."""
    segment = _slice_samples(mono, sr, start, end)
    if segment.size < 16:
        return {
            'rms_db': -90.0, 'peak_db': -90.0, 'centroid_hz': 0.0,
            'flatness': 0.0, 'zcr': 0.0, 'voicedness': 0.0, 'f0_hz': 0.0,
        }
    segment = segment.astype(np.float64)
    rms = float(np.sqrt(np.mean(segment ** 2)))
    peak = float(np.max(np.abs(segment)))
    rms_db = 20.0 * math.log10(rms + 1e-8)
    peak_db = 20.0 * math.log10(peak + 1e-8)

    win = min(2048, segment.size)
    if segment.size > win:
        # Evenly sample up to 24 frames across the whole region so long events
        # are represented end to end, not only their first half second.
        hop = max(1, (segment.size - win) // 23)
    else:
        hop = max(1, win // 2)
    frames = []
    for offset in range(0, max(1, segment.size - win + 1), hop):
        frame = segment[offset:offset + win]
        if frame.size < win:
            frame = np.pad(frame, (0, win - frame.size))
        frames.append(frame * np.hanning(win))
        if len(frames) >= 24:
            break
    if not frames:
        frames = [segment * np.hanning(segment.size)]
    stacked = np.stack(frames, axis=0)
    spectra = np.abs(np.fft.rfft(stacked, axis=1)) ** 2
    mean_spec = np.mean(spectra, axis=0) + 1e-12
    freqs = np.fft.rfftfreq(win, d=1.0 / sr)
    centroid = float(np.sum(freqs * mean_spec) / np.sum(mean_spec))
    flatness = float(np.exp(np.mean(np.log(mean_spec))) / np.mean(mean_spec))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(segment).astype(np.int8))))) if segment.size > 1 else 0.0

    # Periodicity (voicedness) + rough F0: average normalized autocorrelation
    # over the loudest frames, up to ~1 kHz for screams and children's voices.
    energies = np.mean(stacked ** 2, axis=1)
    top_count = min(6, stacked.shape[0])
    top_indices = np.argsort(energies)[-top_count:]
    autos = []
    n_ac_used = 0
    for index in top_indices:
        frame_ac = stacked[index]
        n_ac = min(4096, int(frame_ac.size))
        n_ac_used = max(n_ac_used, n_ac)
        seg_ac = frame_ac[:n_ac] * (np.hanning(n_ac) if n_ac > 2 else 1.0)
        spectrum = np.fft.rfft(seg_ac, n=2 * n_ac)
        auto = np.fft.irfft(np.abs(spectrum) ** 2)[:n_ac]
        if auto.size and auto[0] > 0:
            autos.append(auto / (auto[0] + 1e-12))
    voicedness = 0.0
    f0 = 0.0
    if autos and n_ac_used > 4:
        mean_auto = np.mean(np.stack(autos, axis=0), axis=0)
        min_lag = max(1, int(sr / 1000.0))
        max_lag = min(n_ac_used - 1, int(sr / 55.0))
        if max_lag > min_lag + 2:
            region = mean_auto[min_lag:max_lag]
            best_rel = int(np.argmax(region))
            voicedness = float(max(0.0, min(1.0, region[best_rel])))
            f0 = float(sr / (min_lag + best_rel))
    return {
        'rms_db': round(rms_db, 2),
        'peak_db': round(peak_db, 2),
        'centroid_hz': round(centroid, 1),
        'flatness': round(flatness, 5),
        'zcr': round(zcr, 4),
        'voicedness': round(voicedness, 4),
        'f0_hz': round(f0, 1),
    }


def _vocal_type_from_text(text: str, duration: float) -> str | None:
    cleaned = _token_text(text)
    if not cleaned:
        return None
    if all(ch in _INTERJECTION_CHARS for ch in cleaned):
        if all(ch in _LAUGH_CHARS for ch in cleaned):
            return 'laughter'
        if all(ch in _CRY_CHARS for ch in cleaned):
            return 'crying'
        if '啊' in cleaned and (len(cleaned) >= 3 or duration >= 0.45):
            return 'scream'
        return 'vocalization'
    if _CRY_RE.match(cleaned) or 'cry' in cleaned or 'sob' in cleaned:
        return 'crying'
    if _LAUGH_RE.match(cleaned) or cleaned.startswith('ha') or cleaned.startswith('heh'):
        return 'laughter'
    if _SCREAM_RE.match(cleaned) and (len(cleaned) >= 3 or duration >= 0.45):
        return 'scream'
    if cleaned.startswith('h') and len(cleaned) <= 4 and cleaned not in {'hi', 'hey', 'hello'}:
        return 'sigh'
    if cleaned in {'uh', 'um', 'umm', 'hmm', 'hm', 'mhm', 'mm'}:
        return 'interjection'
    if cleaned in {'huh', 'what'}:
        return 'interjection'
    if _SCREAM_RE.match(cleaned):
        return 'vocalization'
    return None


def _acoustic_type(features: dict[str, float], duration: float, rel_db: float) -> str:
    if duration <= 0.28 and (features['flatness'] > 0.04 or features['zcr'] > 0.07):
        return 'gasp'
    if features['centroid_hz'] > 2000 and rel_db > -14 and features['voicedness'] > 0.15:
        return 'scream'
    if rel_db < -18 and features['flatness'] > 0.03:
        return 'breath'
    if features['voicedness'] > 0.35 and duration >= 0.5:
        return 'vocalization'
    if features['flatness'] > 0.06:
        return 'breath'
    return 'vocalization'


def _acoustic_confidence(features: dict[str, float], duration: float, rel_db: float) -> float:
    # rel_db is the region's RMS relative to the loudest vocal frames.
    energy = max(0.0, min(1.0, (rel_db + 30.0) / 30.0))
    voiced = max(0.0, min(1.0, features['voicedness'] * 1.6))
    tonal = max(0.0, min(1.0, 1.0 - min(1.0, features['flatness'] * 8.0)))
    dur = max(0.0, min(1.0, duration / 0.45))
    spectral = 0.5
    if features['centroid_hz'] > 1800:
        spectral = 1.0
    elif features['centroid_hz'] > 600:
        spectral = 0.75
    score = 0.34 * energy + 0.28 * voiced + 0.13 * tonal + 0.15 * dur + 0.10 * spectral
    # Breath/gasp evidence: noisy flat spectrum + short/soft energy still counts.
    noise = max(0.0, min(1.0, features['flatness'] * 10.0))
    score = max(score, 0.20 + 0.30 * energy + 0.24 * noise + 0.16 * dur)
    return round(max(0.0, min(1.0, score)), 3)


def _envelope_bursts(mono: np.ndarray, sr: int, start: float, end: float) -> tuple[float, int]:
    """Envelope variation (std/mean) and burst count on ~10 ms frames.

    Laughter and sobbing arrive as separate bursts with deep dips; steady
    voiced speech/singing keeps a smooth envelope.
    """
    segment = _slice_samples(mono, sr, start, end).astype(np.float64)
    hop = max(1, int(round(sr * 0.01)))
    win = max(hop, int(round(sr * 0.025)))
    if segment.size < win * 2:
        return 0.0, 0
    count = 1 + (segment.size - win) // hop
    squared = np.concatenate([[0.0], np.cumsum(segment ** 2)])
    starts = np.arange(count) * hop
    rms = np.sqrt(np.maximum((squared[starts + win] - squared[starts]) / float(win), 0.0)) + 1e-9
    cv = float(rms.std() / rms.mean())
    rel_db = 20.0 * np.log10(rms / float(rms.max()))
    above = rel_db > -12.0
    bursts = 0
    index = 0
    while index < count:
        if above[index]:
            bursts += 1
            while index < count and above[index]:
                index += 1
        else:
            index += 1
    return cv, bursts


def _looks_expressive(mono: np.ndarray, sr: int, start: float, end: float,
                      features: dict[str, float], rel_db: float) -> bool:
    """Acoustic-only gate: require a clear non-speech expressive signature.

    Whisper timings are never exhaustive, so gaps in real film mixes still
    contain untranscribed speech and sung lines. Those look like steady voiced
    speech-band sound; keeping them would put the original voice back under the
    dub. Without ASR evidence only bright/noisy sounds (screams, gasps,
    breaths, sobs) or rhythmic bursts (laughter, crying) are preserved.
    """
    duration = end - start
    bright_noisy = features['centroid_hz'] >= 1800.0 and features['flatness'] >= 0.012
    bright_loud = features['centroid_hz'] >= 2200.0 and rel_db >= -8.0
    noisy_short = features['flatness'] >= 0.015 and duration <= 0.6
    cv, bursts = _envelope_bursts(mono, sr, start, end)
    bursty = cv >= 0.85 and bursts >= 3 and duration >= 0.35 and rel_db > -20.0
    return bright_noisy or bright_loud or noisy_short or bursty


def _subtract_spans(start: float, end: float,
                    blockers: list[tuple[float, float]]) -> list[tuple[float, float]]:
    pieces = [(start, end)]
    for b_start, b_end in blockers:
        next_pieces: list[tuple[float, float]] = []
        for p_start, p_end in pieces:
            if b_end <= p_start or b_start >= p_end:
                next_pieces.append((p_start, p_end))
                continue
            if b_start > p_start:
                next_pieces.append((p_start, b_start))
            if b_end < p_end:
                next_pieces.append((b_end, p_end))
        pieces = next_pieces
        if not pieces:
            break
    return pieces


def _classifier_allows(verdict: Any, *, strong: bool) -> bool:
    """True when a classifier verdict is confident enough to keep a region."""
    if not isinstance(verdict, dict):
        return False
    vtype = verdict.get('type')
    if not vtype:
        return False
    score = float(verdict.get('score') or 0.0)
    label_score = float(verdict.get('label_score') or 0.0)
    speech = float(verdict.get('speech_score') or 0.0)
    if score < (CLASSIFIER_STRONG_SCORE if strong else CLASSIFIER_RESCUE_SCORE):
        return False
    min_label = CLASSIFIER_STRONG_LABEL_SCORE if strong else CLASSIFIER_RESCUE_LABEL_SCORE
    if label_score < min_label:
        return False
    margin = CLASSIFIER_STRONG_MARGIN if strong else CLASSIFIER_RESCUE_MARGIN
    if score < margin * max(speech, 1e-6):
        return False
    if strong and vtype not in CLASSIFIER_STRONG_TYPES:
        return False
    return True


def analyze_vocal_track(
    wav_path: str | Path,
    asr_segments: list[dict[str, Any]] | None = None,
    actions: dict[str, str] | None = None,
    event_classifier: Callable[
        [np.ndarray, int, list[tuple[float, float]]], list[dict[str, Any]]
    ] | None = None,
) -> dict[str, Any]:
    """Analyze a vocal stem and return fused vocalization events.

    Returns ``{'events': [...], 'sample_rate': int, 'num_samples': int,
    'duration': float}``. Each event has ``id/start/end/type/action/confidence/
    reason``; ``action`` defaults to ``keep`` unless supplied in ``actions``.

    ``event_classifier`` is an optional callback ``(mono, sr, regions) ->
    verdicts`` (the AudioSet AST classifier in ``vocal_classifier``). It only
    rescues regions the acoustic gate rejected and refines event types; when
    omitted or failing, the pure DSP + ASR behavior is unchanged.
    """
    import soundfile as sf

    data, sr = sf.read(str(wav_path), dtype='float32', always_2d=True)
    num_samples = int(data.shape[0])
    duration = num_samples / float(sr) if sr else 0.0
    mono = data.mean(axis=1).astype(np.float32) if data.size else np.zeros(0, dtype=np.float32)

    evidence = build_asr_evidence(asr_segments, duration)
    speech_spans = evidence['speech_spans']
    utterance_spans = evidence.get('utterance_spans') or []
    isolated = evidence['isolated_nonlexical']
    active = detect_active_regions(mono, sr, duration)

    # Build candidate regions from acoustic activity, including isolated ASR
    # interjections even if the energy gate missed a quiet sigh/hmm.
    candidates: list[tuple[float, float, dict[str, Any] | None]] = []
    for region in active:
        r_start = max(0.0, region['start'] - EVENT_PAD_S)
        r_end = min(duration, region['end'] + EVENT_PAD_S)
        for piece_start, piece_end in _subtract_spans(r_start, r_end, speech_spans):
            if piece_end - piece_start >= MIN_ACTIVE_S * 0.75:
                candidates.append((piece_start, piece_end, None))
    for tok in isolated:
        t_start = max(0.0, min(duration, float(tok['start'])))
        t_end = max(t_start, min(duration, float(tok['end'])))
        # Keep a short isolated interjection only when it carries audible voice;
        # background hiss during a silent gap must not become an event.
        section = _slice_samples(mono, sr, t_start, t_end)
        if section.size:
            rms_db = 20.0 * math.log10(float(np.sqrt(np.mean(section ** 2))) + 1e-8)
        else:
            rms_db = -90.0
        if rms_db < ACTIVE_ABS_DB:
            continue
        if _overlap(t_start, t_end, t_start, t_end) and any(
            _overlap(t_start, t_end, s0, s1) > 0.5 * max(1e-4, t_end - t_start)
            for s0, s1 in speech_spans
        ):
            continue
        candidates.append((max(0.0, t_start - EVENT_PAD_S), min(duration, t_end + EVENT_PAD_S), tok))

    candidates.sort(key=lambda item: item[0])
    merged_candidates: list[tuple[float, float, list[dict[str, Any]]]] = []
    for start, end, tok in candidates:
        if merged_candidates and start <= merged_candidates[-1][1] + 0.05:
            prev_start, prev_end, prev_tokens = merged_candidates[-1]
            merged_candidates[-1] = (prev_start, max(prev_end, end), prev_tokens + ([tok] if tok else []))
        else:
            merged_candidates.append((start, end, [tok] if tok else []))

    frame_db, _hop_len = _frame_rms_db(mono, sr)
    ref_db = float(np.percentile(frame_db, 99.5)) if frame_db.size else -90.0

    # Phase 1: apply the deterministic ASR + acoustic gates and collect pending
    # candidates. Acoustic-only candidates rejected by the strict expressive
    # gate are deferred: the optional vocal-event classifier may rescue them.
    pending: list[dict[str, Any]] = []
    for start, end, toks in merged_candidates:
        # Skip anything still dominated by lexical speech coverage.
        covered = sum(_overlap(start, end, s0, s1) for s0, s1 in speech_spans)
        if (end - start) > 0 and covered / (end - start) > SPEECH_OVERLAP_REMOVE:
            continue
        dur = end - start
        if dur < MIN_EVENT_S and not toks:
            continue
        features = acoustic_features(mono, sr, start, end)
        rel_db = features['rms_db'] - ref_db
        confidence = _acoustic_confidence(features, dur, rel_db)
        text = ' '.join(str(tok.get('text') or '') for tok in toks).strip()
        asr_type = _vocal_type_from_text(text, dur) if text else None
        item: dict[str, Any] = {
            'start': start, 'end': end, 'toks': toks, 'dur': dur,
            'features': features, 'confidence': confidence, 'text': text,
            'asr_type': asr_type, 'classifier': None, 'classifier_eligible': False,
        }
        if toks:
            # Contextual gate for standalone interjections: an elongated sound or
            # a loud, expressive voiced burst is a vocalization; a short, flat
            # spoken "ah"/"oh"/"uh" stays ordinary dialogue and gets removed.
            cleaned = _token_text(text)
            elongated = len(cleaned) >= 4 or bool(re.search(r'(.)\1\1', cleaned))
            loud = rel_db > -10.0
            expressive_voice = features['voicedness'] >= 0.55 and dur >= 0.32
            has_emotion_evidence = (
                elongated
                or (loud and expressive_voice)
                or (dur >= 0.42 and confidence >= 0.5)
            )
            if not has_emotion_evidence:
                continue
            item['confidence'] = round(min(1.0, max(0.55, confidence + 0.15)), 3)
            item['type'] = asr_type or _acoustic_type(features, dur, rel_db)
            item['reason'] = f'isolated non-lexical vocalization ({text}) + acoustic features'
            item['source'] = 'asr'
            item['status'] = 'accepted'
            pending.append(item)
            continue
        # Acoustic-only gates: reject low-level Demucs bed bleed, sub-bass
        # rumbles and tiny speech-tail mouth noises.
        if confidence < 0.5 or rel_db < -22.0:
            continue
        if features['centroid_hz'] < 120.0:
            continue
        if dur < 0.12 and rel_db < -10.0:
            continue
        # Inside a spoken utterance, only strong independent evidence
        # (long, loud+bright scream, or very high acoustic confidence)
        # overrides the segment context; ordinary pauses/breaths stay speech.
        in_utterance = any(
            _overlap(start, end, u_start, u_end) >= 0.8 * dur
            for u_start, u_end in utterance_spans
        )
        strong_independent = (
            dur >= 0.5
            or (rel_db > -8.0 and features['centroid_hz'] > 1500.0)
            or confidence >= 0.78
        )
        expressive = _looks_expressive(mono, sr, start, end, features, rel_db)
        item['classifier_eligible'] = True
        if in_utterance:
            if strong_independent and expressive:
                item['status'] = 'accepted'
                item['rescue_mode'] = None
            else:
                item['status'] = 'deferred'
                item['rescue_mode'] = 'strong'
        elif expressive:
            item['status'] = 'accepted'
            item['rescue_mode'] = None
        else:
            item['status'] = 'deferred'
            item['rescue_mode'] = 'normal'
        item['type'] = _acoustic_type(features, dur, rel_db)
        item['reason'] = 'acoustic vocalization (energy/spectral/voiced evidence), no lexical speech'
        item['source'] = 'acoustic'
        pending.append(item)

    # Phase 2: optional vocal-event classifier over acoustic-only candidates.
    # Strongest acoustic candidates first, capped so long films stay bounded.
    eligible = [item for item in pending if item.get('classifier_eligible')]
    if event_classifier is not None and eligible:
        ranked = sorted(
            range(len(eligible)),
            key=lambda index: eligible[index]['confidence'],
            reverse=True,
        )[:CLASSIFIER_MAX_REGIONS]
        regions = [(eligible[index]['start'], eligible[index]['end']) for index in ranked]
        verdicts: list[Any] = []
        try:
            verdicts = event_classifier(mono, sr, regions) or []
        except Exception:
            verdicts = []
        for position, item_index in enumerate(ranked):
            if position < len(verdicts) and isinstance(verdicts[position], dict):
                eligible[item_index]['classifier'] = verdicts[position]

    events: list[dict[str, Any]] = []
    for item in pending:
        verdict = item.get('classifier')
        if item['status'] == 'deferred':
            if not _classifier_allows(verdict, strong=(item.get('rescue_mode') == 'strong')):
                continue
            score = float(verdict.get('score') or 0.0)
            label = str(verdict.get('label') or '')
            item['type'] = str(verdict.get('type'))
            item['confidence'] = round(min(1.0, max(item['confidence'], score)), 3)
            item['reason'] = (
                f'vocal-event classifier ({label} {score:.2f}) '
                'over speech evidence, no lexical speech'
            )
        elif item['source'] == 'acoustic' and isinstance(verdict, dict) and verdict.get('type'):
            label_score = float(verdict.get('label_score') or 0.0)
            speech = float(verdict.get('speech_score') or 0.0)
            if label_score >= CLASSIFIER_TYPE_SCORE and label_score >= speech * 1.5:
                item['type'] = str(verdict['type'])
        events.append({
            'start': round(item['start'], 3),
            'end': round(item['end'], 3),
            'type': item['type'],
            'action': 'keep',
            'confidence': item['confidence'],
            'reason': item['reason'],
            'text': item['text'],
            'features': item['features'],
        })

    # Merge overlapping/adjacent events and assign stable ids.
    events.sort(key=lambda item: item['start'])
    merged_events: list[dict[str, Any]] = []
    for event in events:
        if merged_events and event['start'] <= merged_events[-1]['end'] + 0.04:
            last = merged_events[-1]
            last['end'] = max(last['end'], event['end'])
            last['confidence'] = max(last['confidence'], event['confidence'])
            if event.get('text') and not last.get('text'):
                last['text'] = event['text']
            if event.get('type') and last.get('type') == 'vocalization':
                last['type'] = event['type']
            last['reason'] = last['reason'] if last.get('text') else event['reason']
        else:
            merged_events.append(dict(event))
    final_events: list[dict[str, Any]] = []
    for index, event in enumerate(merged_events, start=1):
        event_id = f've_{index:03d}'
        action = (actions or {}).get(event_id, event.get('action', 'keep'))
        if action not in ('keep', 'remove'):
            action = 'keep'
        event['id'] = event_id
        event['action'] = action
        final_events.append(event)
    return {
        'events': final_events,
        'sample_rate': int(sr),
        'num_samples': num_samples,
        'duration': duration,
        'asr_speech_spans': [[round(s, 3), round(e, 3)] for s, e in speech_spans],
    }


def _cosine_window(length: int) -> np.ndarray:
    if length <= 0:
        return np.zeros(0, dtype=np.float32)
    if length == 1:
        return np.ones(1, dtype=np.float32)
    t = np.linspace(0.0, 1.0, length, dtype=np.float64)
    return (0.5 - 0.5 * np.cos(np.pi * t)).astype(np.float32)


def build_keep_envelope(num_samples: int, sample_rate: int,
                        events: list[dict[str, Any]], fade_s: float = FADE_S) -> np.ndarray:
    """Sample-accurate gain curve: 1 inside kept events, 0 elsewhere, cosine fades."""
    gain = np.zeros(max(0, num_samples), dtype=np.float32)
    if num_samples <= 0:
        return gain
    fade_samples = max(1, int(round(fade_s * sample_rate)))
    for event in events:
        if event.get('action') != 'keep':
            continue
        start = max(0, int(round(float(event.get('start') or 0.0) * sample_rate)))
        end = min(num_samples, int(round(float(event.get('end') or 0.0) * sample_rate)))
        if end <= start:
            continue
        span = end - start
        ramp = min(fade_samples, max(1, span // 2))
        window = np.ones(span, dtype=np.float32)
        r = _cosine_window(ramp)
        window[:ramp] = r
        window[-ramp:] = r[::-1]
        np.maximum(gain[start:end], window, out=gain[start:end])
    return gain


def render_nonverbal_stem(
    voices_path: str | Path,
    events: list[dict[str, Any]],
    out_path: str | Path,
    fade_s: float = FADE_S,
) -> dict[str, Any]:
    """Write ``original-nonverbal.wav`` = voices × keep-envelope (float32).

    The output keeps the exact sample count and sample rate of the vocal stem
    so it can be laid directly under the dub on the original timeline.
    """
    import soundfile as sf

    data, sr = sf.read(str(voices_path), dtype='float32', always_2d=True)
    num_samples = int(data.shape[0])
    gain = build_keep_envelope(num_samples, int(sr), events, fade_s=fade_s)
    if data.ndim == 1:
        data = data[:, None]
    rendered = data * gain[:, None]
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), rendered.astype(np.float32, copy=False), int(sr), subtype='FLOAT')
    kept = sum(1 for event in events if event.get('action') == 'keep')
    return {
        'path': str(out),
        'sample_rate': int(sr),
        'num_samples': num_samples,
        'kept_events': kept,
        'duration': num_samples / float(sr) if sr else 0.0,
    }


def write_event_previews(
    voices_path: str | Path,
    events: list[dict[str, Any]],
    preview_dir: str | Path,
    fade_s: float = 0.006,
) -> None:
    """Write short audition clips for each detected event (for manual review)."""
    import soundfile as sf

    directory = Path(preview_dir)
    directory.mkdir(parents=True, exist_ok=True)
    for old in directory.glob('ve_*.wav'):
        old.unlink()
    data, sr = sf.read(str(voices_path), dtype='float32', always_2d=True)
    for event in events:
        start = max(0, int(round(float(event.get('start') or 0.0) * sr)))
        end = min(int(data.shape[0]), int(round(float(event.get('end') or 0.0) * sr)))
        if end <= start:
            continue
        clip = data[start:end].copy()
        fade = min(max(1, int(round(fade_s * sr))), max(1, clip.shape[0] // 2))
        ramp = _cosine_window(fade)
        clip[:fade] *= ramp[:, None]
        clip[-fade:] *= ramp[::-1, None]
        sf.write(str(directory / f"{event['id']}.wav"), clip, int(sr), subtype='FLOAT')


def apply_event_actions(events: list[dict[str, Any]], updates: dict[str, str]) -> list[dict[str, Any]]:
    """Return a copy of ``events`` with corrected keep/remove actions."""
    result: list[dict[str, Any]] = []
    for event in events:
        item = dict(event)
        action = updates.get(str(item.get('id')), item.get('action', 'keep'))
        if action not in ('keep', 'remove'):
            action = 'keep'
        item['action'] = action
        result.append(item)
    return result


def json_events(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Public event payload (drops bulky per-region feature dicts)."""
    public: list[dict[str, Any]] = []
    for event in events:
        item = {
            'id': str(event.get('id')),
            'start': float(event.get('start') or 0.0),
            'end': float(event.get('end') or 0.0),
            'type': str(event.get('type') or 'vocalization'),
            'action': str(event.get('action') or 'keep'),
            'confidence': float(event.get('confidence') or 0.0),
            'reason': str(event.get('reason') or ''),
            'text': str(event.get('text') or ''),
        }
        public.append(item)
    return public
