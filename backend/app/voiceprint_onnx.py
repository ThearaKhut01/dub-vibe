"""CAM++ ONNX 192-dim speaker voiceprint extractor (Apache-2.0).

Runs directly on CPU via onnxruntime (~20-30 ms per speech window, no GPU
memory required) using Kaldi's exact 80-bin log-Mel filterbank with Povey
window, 0.97 pre-emphasis, per-frame DC removal, and cepstral mean subtraction.

Calibrated cosine similarity on Khmer voices:
  * Same speaker:      ~0.71 - 0.76
  * Different speaker: ~0.34 - 0.39
  * Recommended cluster threshold: 0.55
"""
from __future__ import annotations

import logging
import os
import shutil
import threading
from pathlib import Path
from typing import Any

import numpy as np

from .providers import get_app_root, models_root

logger = logging.getLogger(__name__)

SAMPLE_RATE = 16000
FRAME_LEN = 400       # 25 ms @ 16 kHz
HOP_LEN = 160         # 10 ms @ 16 kHz
FFT_SIZE = 512
NUM_MELS = 80
PREEMPHASIS = 0.97
ENERGY_FLOOR = 1.1920928955078125e-7
MIN_SAMPLES = int(SAMPLE_RATE * 0.4)
CAMPPLUS_FILENAME = 'campplus.onnx'
CAMPPLUS_SIMILARITY_THRESHOLD = 0.55

VALID_VOICEPRINT_ENGINES = ('auto', 'campplus', 'resemblyzer')

_SESSION_LOCK = threading.Lock()
_CACHED_SESSION: tuple[str, Any] | None = None

# Precomputed Kaldi Povey window & 80-bin Mel filterbank matrix
_POVEY_WINDOW = (
    0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(FRAME_LEN, dtype=np.float64)) / (FRAME_LEN - 1))
) ** 0.85


def _build_kaldi_mel_banks() -> np.ndarray:
    def _hz_to_mel(hz: Any) -> Any:
        return 1127.0 * np.log(1.0 + hz / 700.0)

    low_mel = float(_hz_to_mel(20.0))
    high_mel = float(_hz_to_mel(SAMPLE_RATE / 2.0))
    step = (high_mel - low_mel) / (NUM_MELS + 1)
    freqs = (np.arange(FFT_SIZE // 2, dtype=np.float64) * SAMPLE_RATE) / FFT_SIZE
    mel_freqs = _hz_to_mel(freqs)
    banks = np.zeros((NUM_MELS, FFT_SIZE // 2), dtype=np.float64)
    for b in range(NUM_MELS):
        left = low_mel + b * step
        weights = np.minimum((mel_freqs - left) / step, (left + 2.0 * step - mel_freqs) / step)
        banks[b] = np.maximum(0.0, weights)
    return banks


_MEL_BANKS_T = _build_kaldi_mel_banks().T  # (256, 80)


# ---------------------------------------------------------------------------
# Model discovery & status
# ---------------------------------------------------------------------------

def voiceprint_models_dir() -> Path:
    directory = models_root() / 'voiceprint'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _candidate_model_paths() -> list[tuple[str, Path]]:
    candidates: list[tuple[str, Path]] = []
    env_path = (os.environ.get('DUBVIBE_VOICEPRINT_MODEL') or '').strip()
    if env_path:
        candidates.append(('env', Path(env_path)))
    candidates.append(('dubvibe', models_root() / 'voiceprint' / CAMPPLUS_FILENAME))
    candidates.append(('bundled', get_app_root() / 'backend' / 'assets' / 'voiceprint' / CAMPPLUS_FILENAME))
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        candidates.append((
            'local_shared',
            Path(local_app) / 'Programs' / 'TurboDubber' / 'resources' / 'bin' / 'voiceprint' / CAMPPLUS_FILENAME,
        ))
    return candidates


def find_campplus_model() -> tuple[Path | None, str | None]:
    for source, path in _candidate_model_paths():
        if path.is_file() and path.stat().st_size > 1024:
            return path, source
    return None, None


def import_shared_model_to_store() -> bool:
    """Copy discovered local Apache-2.0 campplus.onnx into DubVibe's own model store."""
    dest = voiceprint_models_dir() / CAMPPLUS_FILENAME
    if dest.is_file() and dest.stat().st_size > 1024:
        return False
    found, source = find_campplus_model()
    if found is None or source == 'dubvibe':
        return False
    tmp = dest.with_suffix('.onnx.part')
    shutil.copy2(found, tmp)
    os.replace(tmp, dest)
    return True


def is_available() -> bool:
    path, _ = find_campplus_model()
    if path is None:
        return False
    try:
        import importlib.util

        return importlib.util.find_spec('onnxruntime') is not None
    except Exception:
        return False


def status_report(selected_engine: str = 'auto') -> dict[str, Any]:
    engine = selected_engine if selected_engine in VALID_VOICEPRINT_ENGINES else 'auto'
    path, source = find_campplus_model()
    available = is_available()
    size_mb = round(path.stat().st_size / (1024 * 1024), 1) if path is not None else None
    active = (
        'campplus' if (engine in ('auto', 'campplus') and available)
        else 'resemblyzer'
    )
    return {
        'id': 'campplus-voiceprint',
        'name': 'CAM++ Speaker Voiceprint (ONNX)',
        'selected_engine': engine,
        'active_engine': active,
        'installed': available,
        'size_mb': size_mb,
        'source': source,
        'can_import_to_store': source == 'local_shared',
    }


# ---------------------------------------------------------------------------
# Kaldi 80-bin fbank + ONNX inference
# ---------------------------------------------------------------------------

def compute_kaldi_fbank(audio_16k: np.ndarray) -> np.ndarray:
    """Compute mean-normalized Kaldi 80-bin log-Mel filterbank features shaped (frames, 80)."""
    wav = np.asarray(audio_16k, dtype=np.float64)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if wav.size < FRAME_LEN:
        raise ValueError(f'Audio clip too short for CAM++ fbank ({wav.size} < {FRAME_LEN} samples).')

    n_frames = 1 + (wav.size - FRAME_LEN) // HOP_LEN
    idx = np.arange(n_frames)[:, None] * HOP_LEN + np.arange(FRAME_LEN)[None, :]
    frames = wav[idx]
    frames = frames - frames.mean(axis=1, keepdims=True)
    prev = np.concatenate([frames[:, :1], frames[:, :-1]], axis=1)
    frames = (frames - PREEMPHASIS * prev) * 32768.0 * _POVEY_WINDOW[None, :]

    spec = np.fft.rfft(frames, n=FFT_SIZE, axis=1)[:, :FFT_SIZE // 2]
    power = spec.real * spec.real + spec.imag * spec.imag
    mel_energy = np.maximum(ENERGY_FLOOR, power @ _MEL_BANKS_T)
    log_mel = np.log(mel_energy)
    log_mel -= log_mel.mean(axis=0, keepdims=True)
    return log_mel.astype(np.float32)


def _get_session(threads: int | None = None) -> Any:
    global _CACHED_SESSION
    model_path, _ = find_campplus_model()
    if model_path is None:
        raise FileNotFoundError('campplus.onnx speaker voiceprint model not found.')
    key = str(model_path.resolve())
    with _SESSION_LOCK:
        if _CACHED_SESSION is not None and _CACHED_SESSION[0] == key:
            return _CACHED_SESSION[1]
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads or max(1, min(4, (os.cpu_count() or 2) // 2))
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        session = ort.InferenceSession(key, sess_options=opts, providers=['CPUExecutionProvider'])
        _CACHED_SESSION = (key, session)
        return session


def unload_session() -> None:
    global _CACHED_SESSION
    with _SESSION_LOCK:
        _CACHED_SESSION = None


def embed_utterance(audio_16k: np.ndarray, *, sample_rate: int = SAMPLE_RATE) -> np.ndarray | None:
    """Return a unit-length 192-dim CAM++ speaker embedding, or None if clip is too short/silent."""
    wav = np.asarray(audio_16k, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    if sample_rate != SAMPLE_RATE:
        from scipy import signal

        wav = signal.resample_poly(wav, SAMPLE_RATE, int(sample_rate)).astype(np.float32)
    if wav.size < MIN_SAMPLES or float(np.max(np.abs(wav))) < 1e-3:
        return None
    fbank = compute_kaldi_fbank(wav)
    session = _get_session()
    emb = session.run(None, {'fbank': fbank[None, :, :]})[0][0].astype(np.float32)
    norm = float(np.linalg.norm(emb))
    if not np.isfinite(norm) or norm < 1e-8:
        return None
    return emb / norm


def select_best_reference_spans(
    audio_16k: np.ndarray,
    segments: list[dict[str, Any]],
    *,
    min_seconds: float = 2.5,
    max_seconds: float = 8.0,
) -> dict[str, dict[str, Any]]:
    """Pick the most voice-representative clean segment per speaker using CAM++ centroid similarity.

    Useful for auto-selecting clean per-speaker reference clips for VoxCPM2 voice cloning.
    """
    if not is_available() or not segments:
        return {}

    by_speaker: dict[str, list[tuple[dict[str, Any], np.ndarray, float]]] = {}
    for seg in segments:
        speaker = str(seg.get('speaker') or '').strip()
        if not speaker:
            continue
        start = max(0.0, float(seg.get('start') or 0.0))
        end = float(seg.get('end') or start)
        dur = min(max_seconds, end - start)
        if dur < 0.8:
            continue
        s0 = int(round(start * SAMPLE_RATE))
        s1 = min(len(audio_16k), int(round((start + dur) * SAMPLE_RATE)))
        if s1 - s0 < MIN_SAMPLES:
            continue
        clip = audio_16k[s0:s1]
        emb = embed_utterance(clip)
        if emb is None:
            continue
        rms = float(np.sqrt(np.mean(clip.astype(np.float64) ** 2)))
        by_speaker.setdefault(speaker, []).append((seg, emb, rms))

    best_by_speaker: dict[str, dict[str, Any]] = {}
    for speaker, items in by_speaker.items():
        centroid = np.mean([emb for _, emb, _ in items], axis=0)
        centroid /= (np.linalg.norm(centroid) + 1e-9)
        best_score = -1.0
        best_info: dict[str, Any] | None = None
        for seg, emb, rms in items:
            dur = min(max_seconds, float(seg.get('end') or 0.0) - float(seg.get('start') or 0.0))
            sim = float(np.dot(emb, centroid))
            # Prefer clips >= min_seconds with strong centroid match and healthy speech energy
            dur_bonus = 1.0 if dur >= min_seconds else (dur / min_seconds)
            score = sim * 0.75 + dur_bonus * 0.20 + min(0.05, rms * 0.25)
            if score > best_score:
                best_score = score
                best_info = {
                    'segment_id': seg.get('id'),
                    'start': float(seg.get('start') or 0.0),
                    'end': min(float(seg.get('end') or 0.0), float(seg.get('start') or 0.0) + max_seconds),
                    'similarity': round(sim, 3),
                }
        if best_info is not None:
            best_by_speaker[speaker] = best_info
    return best_by_speaker
