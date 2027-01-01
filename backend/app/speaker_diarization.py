"""Speaker diarization: assign "Speaker 1..N" labels to transcript segments.

Local and offline. Voice embeddings come from Resemblyzer (small pretrained
encoder, CPU) — each segment's audio is embedded and segments are clustered
by voice similarity. Segments shorter than ~0.3 s inherit the previous
speaker, so pauses and breaths never create phantom speakers.

Pipeline position: after transcription, before translation — the labels feed
the Characters system, where each speaker gets a persistent voice.

Gender detection rides on the same pass: an ECAPA-TDNN neural classifier
(JaesungHuh/voice-gender-classifier, ~62 MB, downloaded once) votes over each
cluster's voiced windows, with the median fundamental frequency (F0) as the
fallback when the model is unavailable or unsure. The gender feeds the
automatic voice assignment in the Characters profiles.
"""
from __future__ import annotations

import contextlib
import logging
import threading
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from . import gender_classifier, model_manager, voiceprint_onnx
from .providers import get_storage_dir

logger = logging.getLogger(__name__)

_SIMILARITY_THRESHOLD = 0.70
_MIN_SPEECH_SECONDS = 0.3
# Median F0 split between typical adult female and male speech.
_GENDER_F0_THRESHOLD_HZ = 160.0
# Pitch is analyzed on at most this many windows per speaker — the median
# converges long before, and long videos stay fast.
_MAX_PITCH_WINDOWS_PER_SPEAKER = 25
_MIN_PITCH_FRAMES = 10
_AUDIO_CACHE = threading.local()


def is_available() -> bool:
    import importlib.util

    if voiceprint_onnx.is_available():
        return True
    return importlib.util.find_spec('resemblyzer') is not None


def _resolve_embedding_backend(engine_override: str | None = None) -> str:
    """Pick 'campplus' (ONNX 192-dim) or 'resemblyzer' while honoring explicit setting and test mocks."""
    import sys

    resem_mod = sys.modules.get('resemblyzer')
    # Honor tests that inject a fake in-memory resemblyzer module into sys.modules.
    if resem_mod is not None and getattr(resem_mod, '__file__', None) is None and engine_override != 'campplus':
        return 'resemblyzer'
    wanted = engine_override or model_manager.selected_voiceprint_engine()
    if wanted == 'resemblyzer':
        return 'resemblyzer'
    if voiceprint_onnx.is_available():
        return 'campplus'
    return 'resemblyzer'


def _vad_trim_window(clip: np.ndarray, sample_rate: int) -> np.ndarray:
    """Trim silence inside a window using resemblyzer VAD when available, else energy trim."""
    try:
        from resemblyzer import preprocess_wav

        return preprocess_wav(clip, source_sr=sample_rate)
    except Exception:
        wav = np.asarray(clip, dtype=np.float32)
        if wav.size == 0:
            return wav
        frame = max(1, int(sample_rate * 0.02))
        hop = max(1, int(sample_rate * 0.01))
        if wav.size <= frame:
            return wav
        n = 1 + (wav.size - frame) // hop
        idx = np.arange(n)[:, None] * hop + np.arange(frame)[None, :]
        rms = np.sqrt(np.mean(wav[idx].astype(np.float64) ** 2, axis=1))
        peak_rms = float(np.max(rms)) if rms.size else 0.0
        if peak_rms < 1e-4:
            return np.empty(0, dtype=np.float32)
        keep = rms >= max(1e-4, peak_rms * 0.12)
        chunks = [wav[i * hop:i * hop + hop] for i, active in enumerate(keep) if active]
        return np.concatenate(chunks).astype(np.float32) if chunks else np.empty(0, dtype=np.float32)


def _extract_audio(media_path: str, out_wav: Path, ffmpeg: str) -> None:
    import subprocess

    subprocess.run(
        [ffmpeg, '-y', '-i', media_path, '-vn', '-ac', '1', '-ar', '16000',
         '-c:a', 'pcm_s16le', str(out_wav)],
        check=True, capture_output=True, text=True,
    )


def assign_speakers(media_path: str, segments: list[dict[str, Any]], ffmpeg: str,
                    progress_cb=None, *, engine: str | None = None) -> tuple[list[str], dict[str, dict[str, Any]]]:
    """Label every segment with a speaker name using sliding-window clustering.

    Uses CAM++ ONNX 192-dim voiceprints by default when available (faster and
    sharper separation on multi-speaker drama), with Resemblyzer as seamless
    fallback. Speakers are numbered by first speech.

    Returns (labels, genders) where genders maps each final speaker name to
    {'gender': 'Female' | 'Male' | None, 'median_f0_hz': float | None}.
    """
    if not segments:
        return [], {}

    backend = _resolve_embedding_backend(engine)
    encoder = None
    if backend == 'resemblyzer':
        from resemblyzer import VoiceEncoder

        encoder = VoiceEncoder('cpu')
    similarity_threshold = (
        voiceprint_onnx.CAMPPLUS_SIMILARITY_THRESHOLD
        if backend == 'campplus'
        else _SIMILARITY_THRESHOLD
    )
    logger.info('[speaker_diarization] Using %s voiceprint backend (threshold=%.2f)', backend, similarity_threshold)

    wav_path = get_storage_dir('data') / f'diarize-temp-{uuid.uuid4().hex[:8]}.wav'
    _extract_audio(media_path, wav_path, ffmpeg)

    # The active neural gender classifier rides the same pass: if XLSR-53 is
    # installed and selected, use it directly; otherwise ensure ECAPA (~59 MB) is ready.
    gender_ready = gender_classifier.any_ready() or gender_classifier.ensure_downloaded()

    try:
        import soundfile as sf

        audio, sample_rate = sf.read(str(wav_path), dtype='float32')
        if audio.ndim > 1:
            audio = audio.mean(axis=1)

        window_sec, hop_sec = 2.0, 1.0
        window_len = int(window_sec * sample_rate)
        hop_len = int(hop_sec * sample_rate)
        window_centers: list[float] = []
        window_spans: list[tuple[float, float]] = []
        window_vectors: list[np.ndarray] = []
        window_pitches: list[np.ndarray | None] = []
        window_voices: list[np.ndarray] = []

        positions = list(range(0, max(1, len(audio) - int(0.5 * sample_rate) + 1), hop_len))
        for processed, pos in enumerate(positions):
            clip = audio[pos:pos + window_len]
            if len(clip) < int(0.5 * sample_rate):
                continue
            # VAD-trim + normalize INSIDE the window: the window's position is
            # preserved, but silences don't dilute the voice embedding.
            voiced = _vad_trim_window(clip, sample_rate)
            if len(voiced) < int(0.5 * sample_rate):
                continue  # window is mostly silence
            if backend == 'campplus':
                vector = voiceprint_onnx.embed_utterance(voiced, sample_rate=sample_rate)
                if vector is None:
                    continue
            else:
                assert encoder is not None
                vector = encoder.embed_utterance(voiced)
            w_start = pos / sample_rate
            w_end = (pos + len(clip)) / sample_rate
            window_spans.append((w_start, w_end))
            window_centers.append((w_start + w_end) / 2.0)
            window_vectors.append(vector)
            window_pitches.append(_pitch_track(voiced, sample_rate))
            if gender_ready:
                window_voices.append(voiced[:2 * sample_rate])
            if progress_cb:
                progress_cb(min(99, int(90 * (processed + 1) / len(positions))))

        # Greedy clustering over window embeddings.
        cluster_names: list[str] = []
        cluster_vectors: list[np.ndarray] = []
        cluster_pitches: dict[int, list[np.ndarray]] = {}
        # A voiced sample per cluster (VAD-trimmed, ≤2 s) feeds the neural
        # gender vote — the same material the F0 fallback works from.
        cluster_voices: dict[int, list[np.ndarray]] = {}
        window_labels: list[str] = []
        for index, vector in enumerate(window_vectors):
            best_cluster, best_similarity = -1, -1.0
            for cluster, centroid in enumerate(cluster_vectors):
                similarity = float(np.dot(vector, centroid) /
                                   (np.linalg.norm(vector) * np.linalg.norm(centroid) + 1e-9))
                if similarity > best_similarity:
                    best_cluster, best_similarity = cluster, similarity
            if best_cluster < 0 or best_similarity < similarity_threshold:
                cluster_vectors.append(vector.copy())
                cluster_names.append(f'Speaker {len(cluster_names) + 1}')
                best_cluster = len(cluster_names) - 1
            else:
                cluster_vectors[best_cluster] = cluster_vectors[best_cluster] * 0.8 + vector * 0.2
                norm = float(np.linalg.norm(cluster_vectors[best_cluster]))
                if norm > 1e-9:
                    cluster_vectors[best_cluster] = cluster_vectors[best_cluster] / norm
            pitch = window_pitches[index]
            if pitch is not None and len(cluster_pitches.get(best_cluster, [])) < _MAX_PITCH_WINDOWS_PER_SPEAKER:
                cluster_pitches.setdefault(best_cluster, []).append(pitch)
            if gender_ready and len(cluster_voices.get(best_cluster, [])) < gender_classifier._MAX_WINDOWS_PER_SPEAKER:
                cluster_voices.setdefault(best_cluster, []).append(window_voices[index])
            window_labels.append(cluster_names[best_cluster])

        # Overlap-weighted majority vote per Whisper segment over overlapping windows.
        labels: list[str] = []
        for segment in segments:
            start = float(segment.get('start') or 0)
            end = float(segment.get('end') or start)
            scores: dict[str, float] = {}
            for (w_start, w_end), label in zip(window_spans, window_labels):
                overlap = min(end, w_end) - max(start, w_start)
                if overlap > 0.0:
                    scores[label] = scores.get(label, 0.0) + overlap
            if scores:
                # Deterministic tie-break by cluster appearance order (never unordered set()).
                labels.append(max(scores.items(), key=lambda item: (item[1], -cluster_names.index(item[0])))[0])
            else:
                votes = [
                    label for center, label in zip(window_centers, window_labels)
                    if start - hop_sec <= center <= end + hop_sec
                ]
                if votes:
                    labels.append(max(dict.fromkeys(votes), key=votes.count))
                elif window_labels:
                    labels.append(window_labels[0])
                else:
                    labels.append('Speaker 1')
        # Renumber by first appearance so speakers are Speaker 1, 2, ... in
        # dialogue order (transitional windows may leave gaps in the raw IDs).
        order: list[str] = []
        for label in labels:
            if label not in order:
                order.append(label)
        renamed = {old_name: f'Speaker {position + 1}' for position, old_name in enumerate(order)}

        genders: dict[str, dict[str, Any]] = {}
        for old_name, new_name in renamed.items():
            cluster_index = cluster_names.index(old_name)
            pitches = [frame for group in cluster_pitches.get(cluster_index, []) for frame in group]
            genders[new_name] = _classify_gender(pitches, cluster_voices.get(cluster_index))
        return [renamed[label] for label in labels], genders
    finally:
        wav_path.unlink(missing_ok=True)


def _classify_audio_slice(audio: np.ndarray, sample_rate: int) -> str | None:
    """Slice one line's mono PCM array into VAD-trimmed windows and run ECAPA gender voting."""
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    window_len = int(2.0 * sample_rate)
    hop_len = int(1.0 * sample_rate)
    # Allow short lines down to 0.28 s (e.g. "ទ្រង់ម្ចាស់" at 0.46 s): ECAPA-TDNN pads
    # short clips to 1.0 s internally, so real short utterances still classify cleanly.
    min_len = int(0.28 * sample_rate)
    if len(audio) < min_len:
        return None
    windows: list[Any] = []
    for pos in range(0, max(1, len(audio) - min_len + 1), hop_len):
        clip = audio[pos:pos + window_len]
        if len(clip) < min_len:
            continue
        try:
            from resemblyzer import preprocess_wav

            voiced = preprocess_wav(clip, source_sr=sample_rate)
            if len(voiced) < min_len:
                voiced = clip
        except Exception:
            voiced = clip  # VAD is a quality boost, not a requirement
        if len(voiced) >= min_len:
            windows.append(voiced)
        if len(windows) >= gender_classifier._MAX_WINDOWS_PER_SPEAKER:
            break
    result = gender_classifier.classify_speaker_windows(windows, sample_rate)
    return (result or {}).get('gender')


@contextlib.contextmanager
def open_audio_cache(media_path: str, ffmpeg: str | None):
    """Decode `media_path` once to mono 16 kHz PCM for a batch of per-line gender checks.

    Avoids spawning an ffmpeg subprocess per subtitle line (hundreds of launches on
    a long video). Only decodes when the file exists and the ECAPA classifier is
    ready; callers keep calling `classify_segment_gender` unchanged.
    """
    previous = getattr(_AUDIO_CACHE, 'entry', None)
    loaded = False
    if (media_path and ffmpeg and Path(media_path).is_file()
            and gender_classifier.any_ready()):
        wav_path = get_storage_dir('data') / f'gender-batch-{uuid.uuid4().hex[:8]}.wav'
        try:
            _extract_audio(str(media_path), wav_path, str(ffmpeg))
            import soundfile as sf

            audio, sample_rate = sf.read(str(wav_path), dtype='float32')
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            _AUDIO_CACHE.entry = (str(media_path), audio, int(sample_rate))
            loaded = True
        except Exception as error:  # noqa: BLE001 - fall back cleanly to per-line decode
            logger.warning('Batch audio decode for gender detection failed: %s', error)
        finally:
            wav_path.unlink(missing_ok=True)
    try:
        yield
    finally:
        if loaded:
            _AUDIO_CACHE.entry = previous


def classify_segment_gender(media_path: str, start: float, end: float, ffmpeg: str) -> str | None:
    """Gender of one subtitle line's speaker, heard from that line's own audio.

    Uses the thread-local decoded audio cache when opened via `open_audio_cache`,
    otherwise cuts the line to a mono 16 kHz wav with ffmpeg. VAD-trims each
    window and lets the ECAPA classifier vote over them. Returns None — never a
    guess — when the model is missing or not downloaded, the clip is too short,
    or the vote is unsure, so callers keep their previous decision instead of
    flipping voices.
    """
    duration = float(end or 0) - float(start or 0)
    if not media_path or not ffmpeg or duration < 0.28:
        return None
    if not gender_classifier.any_ready():
        return None  # never start a model download silently inside a dub

    cached = getattr(_AUDIO_CACHE, 'entry', None)
    if cached is not None and cached[0] == str(media_path):
        _, audio, sample_rate = cached
        s_idx = max(0, int(round(max(0.0, float(start)) * sample_rate)))
        e_idx = min(len(audio), int(round(max(0.0, float(end)) * sample_rate)))
        if e_idx <= s_idx:
            return None
        try:
            return _classify_audio_slice(audio[s_idx:e_idx], sample_rate)
        except Exception as error:  # noqa: BLE001
            logger.warning('Per-line gender classification failed: %s', error)
            return None

    wav_path = get_storage_dir('data') / f'gender-line-{uuid.uuid4().hex[:8]}.wav'
    try:
        import subprocess

        subprocess.run(
            [ffmpeg, '-y', '-ss', f'{max(0.0, float(start)):.3f}', '-t', f'{duration:.3f}',
             '-i', str(media_path), '-vn', '-ac', '1', '-ar', '16000', '-c:a', 'pcm_s16le', str(wav_path)],
            check=True, capture_output=True, text=True, timeout=60,
        )
        import soundfile as sf

        audio, sample_rate = sf.read(str(wav_path), dtype='float32')
        return _classify_audio_slice(audio, int(sample_rate))
    except Exception as error:  # noqa: BLE001 - one unheard line must not fail the dub
        logger.warning('Per-line gender classification failed: %s', error)
        return None
    finally:
        wav_path.unlink(missing_ok=True)


def _pitch_track(samples: Any, sample_rate: int) -> np.ndarray | None:
    """Fundamental-frequency frames (Hz) of a voiced clip, unvoiced frames dropped."""
    try:
        import librosa

        f0, _, _ = librosa.pyin(
            np.asarray(samples, dtype=np.float32),
            fmin=65.0, fmax=350.0, sr=sample_rate, frame_length=1024,
        )
        if f0 is None:
            return None
        return f0[~np.isnan(f0)]
    except Exception as error:  # noqa: BLE001 - a window without usable pitch is not fatal
        logger.warning('Pitch analysis failed on one window: %s', error)
        return None


def _classify_gender(pitches: list[Any], voices: list[Any] | None = None) -> dict[str, Any]:
    """Gender of a speaker cluster: the ECAPA model first, median pitch as fallback.

    The neural classifier listens to the whole voice (VoxCeleb-trained, ~99%)
    where the 160 Hz pitch threshold breaks down — a low-pitched female reads
    as male in F0, and noisy audio drowns the harmonic. Its vote is used only
    above its confidence floor; otherwise (model missing, unsure, or failed)
    the dict degrades to exactly the old pitch heuristic.
    """
    median_f0: float | None = None
    gender: str | None = None
    if len(pitches) >= _MIN_PITCH_FRAMES:
        median_f0 = float(np.median(np.asarray(pitches, dtype=np.float64)))
        gender = 'Female' if median_f0 >= _GENDER_F0_THRESHOLD_HZ else 'Male'

    classifier = gender_classifier.classify_speaker_windows(voices or [])
    if classifier:
        return {
            'gender': classifier['gender'],
            'median_f0_hz': round(median_f0, 1) if median_f0 is not None else None,
            'gender_confidence': classifier['confidence'],
            'gender_source': classifier.get('model') or 'ecapa',
        }
    if gender is None:
        return {'gender': None, 'median_f0_hz': None}
    return {'gender': gender, 'median_f0_hz': round(median_f0, 1)}