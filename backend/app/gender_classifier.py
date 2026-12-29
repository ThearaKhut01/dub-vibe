"""Voice gender classification (male/female) from the original speaker audio.

Supports two offline neural gender classifiers (plus F0 pitch fallback):
  1. Default — `JaesungHuh/voice-gender-classifier` (ECAPA-TDNN, ~59 MB, fast,
     VoxCeleb2-finetuned, MIT license). Weights live at:
       %LOCALAPPDATA%\\DubVibe Studio\\models\\gender\\model.safetensors
  2. Optional High-Accuracy — `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech`
     (Wav2Vec2-XLSR-53, ~1.2 GB, transformers AutoModelForAudioClassification).
     Weights live at:
       %LOCALAPPDATA%\\DubVibe Studio\\models\\gender\\wav2vec2-xlsr-53\\

When XLSR-53 is selected but not yet downloaded (or `transformers` is missing),
inference falls back automatically to ECAPA-TDNN, and if ECAPA is absent or
uncertain, returns None so callers degrade cleanly to pitch F0.
"""
from __future__ import annotations

import gc
import importlib.util
import logging
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .providers import get_storage_dir

logger = logging.getLogger(__name__)

# --- ECAPA-TDNN (default, fast ~59 MB) -------------------------------------
ECAPA_MODEL_ID = 'ecapa'
_REPO_ID = 'JaesungHuh/voice-gender-classifier'
# Public alias: the model manager panel shows it as the provenance of the download.
REPO_ID = _REPO_ID
_MODEL_FILE = 'model.safetensors'
# Pinned revision: a re-trained upstream model can never silently change
# dub-voice decisions on existing installs until the pin is updated here.
_REVISION = 'db1222153bd60337e900be22add7af180452adc0'

# --- Wav2Vec2-XLSR-53 (optional, high-accuracy ~1.2 GB) --------------------
XLSR53_MODEL_ID = 'wav2vec2-xlsr-53'
XLSR53_REPO_ID = 'alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech'
XLSR53_SIZE_MB = 1205
XLSR53_REQUIRED_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
XLSR53_MAX_SECONDS = 5.0

# The model's vote across a speaker's windows must be at least this sure
# before it overrides the pitch heuristic; anything lower is not a signal.
_MIN_CONFIDENCE = 0.70
# A window whose own vote is a near coin-flip (|p - 0.5| below this) is noise
# — music, effects, crosstalk — not evidence. It is dropped before averaging
# so one contaminated window cannot drag a clean vote toward the floor, and a
# speaker whose every window is contaminated gets an honest "unsure".
_MIN_WINDOW_MARGIN = 0.15
# A short window (half a second of speech) is already enough; more is not
# needed — the vote over a handful is effectively the speaker's real voice.
# Collected across the film, so a speaker heard under the opening BGM still
# contributes cleaner windows from later scenes.
_MAX_WINDOWS_PER_SPEAKER = 12

_lock = threading.RLock()
_model: Any = None  # ECAPA_gender, lazy-loaded once per process
_xlsr53_classifier: Wav2Vec2GenderClassifier | None = None


def weights_path() -> Path:
    # Keeps the Hub's own filename: `download_file` streams into
    # <local_dir>/<filename>, so the two must agree for is_downloaded().
    return get_storage_dir('models') / 'gender' / 'model.safetensors'


def xlsr53_dir() -> Path:
    directory = get_storage_dir('models') / 'gender' / XLSR53_MODEL_ID
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_available() -> bool:
    """True when torch and torchaudio — ECAPA's runtime deps — import."""
    try:
        return (
            importlib.util.find_spec('torch') is not None
            and importlib.util.find_spec('torchaudio') is not None
        )
    except Exception:
        return False


def xlsr53_is_available() -> bool:
    """True when torch and transformers — XLSR-53's runtime deps — import."""
    try:
        return (
            importlib.util.find_spec('torch') is not None
            and importlib.util.find_spec('transformers') is not None
        )
    except Exception:
        return False


def is_downloaded() -> bool:
    return weights_path().is_file()


def xlsr53_is_downloaded() -> bool:
    target = xlsr53_dir()
    if not all((target / name).is_file() for name in XLSR53_REQUIRED_FILES):
        return False
    # Guard against truncated weight downloads (full model.safetensors is ~1.2 GB).
    return (target / 'model.safetensors').stat().st_size > 100 * 1024 * 1024


def xlsr53_size_mb() -> float | None:
    if not xlsr53_is_downloaded():
        return None
    target = xlsr53_dir()
    total = sum((target / name).stat().st_size for name in XLSR53_REQUIRED_FILES if (target / name).is_file())
    return round(total / (1024 * 1024), 1)


def any_ready() -> bool:
    """True when at least one neural gender classifier is installed and usable."""
    return (is_available() and is_downloaded()) or (xlsr53_is_available() and xlsr53_is_downloaded())


def is_ecapa_loaded() -> bool:
    with _lock:
        return _model is not None


def is_xlsr53_loaded() -> bool:
    with _lock:
        return _xlsr53_classifier is not None and _xlsr53_classifier.is_loaded


def _free_cuda_cache() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def unload_ecapa() -> None:
    global _model
    with _lock:
        if _model is None:
            return
        _model = None
    gc.collect()
    _free_cuda_cache()


def unload_xlsr53() -> None:
    global _xlsr53_classifier
    with _lock:
        if _xlsr53_classifier is None:
            return
        _xlsr53_classifier.unload()
        _xlsr53_classifier = None
    gc.collect()
    _free_cuda_cache()


def unload_all() -> None:
    unload_ecapa()
    unload_xlsr53()


def ensure_downloaded(progress_cb=None) -> bool:
    """Download the ECAPA weights once; True when the classifier is ready to run.

    Mirrors Faster-Whisper: the model arrives on first use, then runs fully
    offline. A failed download is not fatal — callers fall back to pitch.
    """
    if not is_available() or is_downloaded():
        return is_available() and is_downloaded()
    from . import hf_progress

    try:
        hf_progress.download_file(
            _REPO_ID, _MODEL_FILE,
            local_dir=str(weights_path().parent),
            revision=_REVISION,
            progress_cb=progress_cb,
        )
    except Exception as error:
        logger.warning('Gender classifier download failed: %s', error)
    return is_downloaded()


def download_xlsr53(progress_cb: Callable[[int], None] | None = None) -> Path:
    """Download Wav2Vec2-XLSR-53 config, preprocessor config, and safetensors weights."""
    from . import hf_progress

    target = xlsr53_dir()
    if progress_cb:
        progress_cb(1)
    hf_progress.download_file(XLSR53_REPO_ID, 'config.json', local_dir=str(target))
    if progress_cb:
        progress_cb(2)
    hf_progress.download_file(XLSR53_REPO_ID, 'preprocessor_config.json', local_dir=str(target))
    if progress_cb:
        progress_cb(4)

    def _weights_pct(pct: int) -> None:
        if progress_cb:
            scaled = 4 + int(96 * max(0, min(100, int(pct))) / 100)
            progress_cb(scaled)

    hf_progress.download_file(
        XLSR53_REPO_ID,
        'model.safetensors',
        local_dir=str(target),
        progress_cb=_weights_pct,
    )
    if progress_cb:
        progress_cb(100)
    return target


def _resolve_torch_device() -> Any:
    import torch

    try:
        from . import model_manager

        device_pref = str(model_manager.load_settings().get('device') or 'auto').strip().lower()
    except Exception:
        device_pref = 'auto'
    if device_pref == 'cpu':
        return torch.device('cpu')
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def _get_model() -> Any:
    global _model
    with _lock:
        if _model is None:
            weights = weights_path()
            if not weights.is_file():
                raise FileNotFoundError(f'Gender classifier weights not found at {weights}')
            from safetensors.torch import load_file

            from .ecapa_gender import ECAPA_gender

            model = ECAPA_gender(C=1024)
            model.load_state_dict(load_file(str(weights)))
            model.eval()
            _model = model
        return _model


class Wav2Vec2GenderClassifier:
    """High-accuracy Wav2Vec2-XLSR-53 voice gender classifier (16 kHz mono float32).

    Loads `alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech` from the
    local DubVibe models folder using `AutoFeatureExtractor` and
    `AutoModelForAudioClassification`. Automatically uses CUDA when available,
    falls back to CPU, truncates/pads windows to at most 5 seconds, and maps
    `id2label` (`0: "female"`, `1: "male"`) into DubVibe's Female/Male schema.
    """

    def __init__(self, model_dir: Path | None = None) -> None:
        self._model_dir = model_dir or xlsr53_dir()
        self._extractor: Any = None
        self._model: Any = None
        self._device: Any = None
        self._female_idx: int = 0
        self._male_idx: int = 1
        self._local_lock = threading.RLock()

    @property
    def is_loaded(self) -> bool:
        with self._local_lock:
            return self._model is not None

    def _ensure_loaded(self) -> None:
        with self._local_lock:
            if self._model is not None and self._extractor is not None:
                return
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            local_path = str(self._model_dir)
            extractor = AutoFeatureExtractor.from_pretrained(local_path, local_files_only=True)
            model = AutoModelForAudioClassification.from_pretrained(local_path, local_files_only=True)
            device = _resolve_torch_device()
            try:
                model.to(device)
            except Exception as cuda_err:
                if device.type == 'cuda':
                    logger.warning(
                        'Wav2Vec2-XLSR-53 could not load onto CUDA (%s); falling back to CPU.',
                        cuda_err,
                    )
                    import torch

                    _free_cuda_cache()
                    device = torch.device('cpu')
                    model.to(device)
                else:
                    raise
            model.eval()

            # Read id2label dynamically (upstream config: {0: "female", 1: "male"}).
            id2label = getattr(model.config, 'id2label', None) or {0: 'female', 1: 'male'}
            female_idx, male_idx = 0, 1
            for raw_id, raw_label in id2label.items():
                try:
                    idx = int(raw_id)
                except (TypeError, ValueError):
                    continue
                label = str(raw_label or '').strip().lower()
                if label == 'female':
                    female_idx = idx
                elif label == 'male':
                    male_idx = idx

            self._extractor = extractor
            self._model = model
            self._device = device
            self._female_idx = female_idx
            self._male_idx = male_idx

    def unload(self) -> None:
        with self._local_lock:
            self._model = None
            self._extractor = None
            self._device = None

    def predict_windows(
        self, windows: list[np.ndarray], sample_rate: int = 16000,
    ) -> dict[str, Any] | None:
        import torch

        if not windows:
            return None
        with self._local_lock:
            self._ensure_loaded()
            if self._extractor is None or self._model is None:
                return None

            max_samples = int(XLSR53_MAX_SECONDS * sample_rate)
            min_pad_samples = int(0.5 * sample_rate)
            arrays: list[np.ndarray] = []
            for raw in windows[:_MAX_WINDOWS_PER_SPEAKER]:
                arr = np.asarray(raw, dtype=np.float32)
                if arr.ndim > 1:
                    arr = arr.mean(axis=1).astype(np.float32)
                if arr.size == 0:
                    continue
                if arr.size > max_samples:
                    arr = arr[:max_samples]
                elif arr.size < min_pad_samples:
                    arr = np.pad(arr, (0, min_pad_samples - arr.size), mode='constant')
                arrays.append(arr)
            if not arrays:
                return None

            raw_inputs = self._extractor(
                arrays,
                sampling_rate=sample_rate,
                max_length=max_samples,
                truncation=True,
                padding=True,
                return_tensors='pt',
            )
            try:
                inputs = {k: v.to(self._device) for k, v in raw_inputs.items()}
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                    probs = torch.softmax(logits, dim=-1)
                    female_probs = probs[:, self._female_idx].detach().cpu().numpy()
            except RuntimeError as cuda_err:
                if self._device is not None and self._device.type == 'cuda':
                    logger.warning(
                        'Wav2Vec2-XLSR-53 CUDA inference failed (%s); retrying on CPU.',
                        cuda_err,
                    )
                    self._device = torch.device('cpu')
                    self._model.to(self._device)
                    _free_cuda_cache()
                    inputs = {k: v.to(self._device) for k, v in raw_inputs.items()}
                    with torch.no_grad():
                        logits = self._model(**inputs).logits
                        probs = torch.softmax(logits, dim=-1)
                        female_probs = probs[:, self._female_idx].detach().cpu().numpy()
                else:
                    raise

        reliable = female_probs[np.abs(female_probs - 0.5) >= _MIN_WINDOW_MARGIN]
        if reliable.size == 0:
            return None
        female_probability = float(np.mean(reliable))
        confidence = max(female_probability, 1.0 - female_probability)
        if confidence < _MIN_CONFIDENCE:
            return None
        return {
            'gender': 'Female' if female_probability >= 0.5 else 'Male',
            'confidence': round(confidence, 3),
            'model': XLSR53_MODEL_ID,
        }


def _get_xlsr53_classifier() -> Wav2Vec2GenderClassifier:
    global _xlsr53_classifier
    with _lock:
        if _xlsr53_classifier is None:
            _xlsr53_classifier = Wav2Vec2GenderClassifier()
        return _xlsr53_classifier


def _selected_model_id() -> str:
    try:
        from . import model_manager

        return model_manager.selected_gender_model()
    except Exception:
        return ECAPA_MODEL_ID


def _classify_with_ecapa(windows: list[Any], sample_rate: int = 16000) -> dict[str, Any] | None:
    import torch

    if not is_available():
        return None
    min_samples = int(0.28 * sample_rate)
    prepared = [
        np.asarray(window, dtype=np.float32)
        for window in (windows or [])[:_MAX_WINDOWS_PER_SPEAKER]
        if len(np.asarray(window)) >= min_samples
    ]
    if not prepared:
        return None
    # Prefer windows of at least 1 second — closer to what ECAPA was trained on —
    # and fall back to sub-second windows when the speaker has nothing longer.
    long_enough = [window for window in prepared if len(window) >= sample_rate]
    if long_enough:
        prepared = long_enough
    try:
        unload_xlsr53()
        shortest = min(len(window) for window in prepared)
        target_len = max(shortest, int(0.5 * sample_rate))
        tensors = []
        for window in prepared:
            w = window[:target_len]
            if len(w) < target_len:
                w = np.pad(w, (0, target_len - len(w)), mode='constant')
            tensors.append(torch.from_numpy(w))
        cpu_batch = torch.stack(tensors)
        with _lock:
            model = _get_model()
            device = _resolve_torch_device()
            try:
                model.to(device)
                with torch.no_grad():
                    probabilities = torch.softmax(model(cpu_batch.to(device)), dim=1)[:, 1]
            except RuntimeError as cuda_err:
                if device.type == 'cuda':
                    logger.warning('ECAPA CUDA inference failed (%s); retrying on CPU.', cuda_err)
                    device = torch.device('cpu')
                    model.to(device)
                    _free_cuda_cache()
                    with torch.no_grad():
                        probabilities = torch.softmax(model(cpu_batch), dim=1)[:, 1]
                else:
                    raise
            votes = probabilities.cpu().numpy()
        reliable = votes[np.abs(votes - 0.5) >= _MIN_WINDOW_MARGIN]
        if reliable.size == 0:
            return None  # every window is a coin-flip: no signal, keep the fallback
        female_probability = float(np.mean(reliable))
        confidence = max(female_probability, 1.0 - female_probability)
        if confidence < _MIN_CONFIDENCE:
            return None
        return {
            'gender': 'Female' if female_probability >= 0.5 else 'Male',
            'confidence': round(confidence, 3),
        }
    except Exception as error:
        logger.warning('ECAPA gender classification failed: %s', error)
        return None


def classify_speaker_windows(
    windows: list[Any],
    sample_rate: int = 16000,
    *,
    model_id: str | None = None,
) -> dict[str, Any] | None:
    """Vote over one speaker's voiced windows using the active gender classifier.

    Uses Wav2Vec2-XLSR-53 when selected and installed (freeing ECAPA from memory),
    automatically falling back to ECAPA-TDNN if XLSR-53 is not downloaded or
    unavailable, and returning None (pitch F0 fallback) if no neural vote is sure.
    """
    chosen = (model_id or _selected_model_id()).strip().lower()
    if chosen == XLSR53_MODEL_ID:
        if xlsr53_is_available() and xlsr53_is_downloaded():
            try:
                unload_ecapa()
                classifier = _get_xlsr53_classifier()
                result = classifier.predict_windows(windows, sample_rate=sample_rate)
                if result is not None:
                    return result
                return None
            except Exception as error:
                logger.warning(
                    'Wav2Vec2-XLSR-53 gender classification failed (%s); falling back to ECAPA-TDNN.',
                    error,
                )
        else:
            logger.info(
                'Wav2Vec2-XLSR-53 is selected but not installed/available; falling back to ECAPA-TDNN.'
            )
    return _classify_with_ecapa(windows, sample_rate=sample_rate)
