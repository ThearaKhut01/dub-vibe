"""Optional AudioSet vocal-event classifier for selective dialogue removal.

Uses `MIT/ast-finetuned-audioset-10-10-0.4593` (Audio Spectrogram Transformer,
~346 MB, Apache-2.0) through `transformers` + `torch` — the same runtime the
voice-gender classifier already uses, so no new pip dependency is required.

The classifier is optional. When the model is not installed (or torch /
transformers are missing) `classify_regions` returns no verdicts and the
analyzer keeps working with pure DSP + ASR evidence.

A verdict describes one isolated vocal-stem region:
    {
        'type': 'scream' | 'laughter' | 'crying' | 'gasp' | 'sigh'
                | 'breath' | 'vocalization' | None,
        'label': str,          # strongest mapped AudioSet label
        'score': float,        # summed probability of all mapped vocal labels
        'label_score': float,  # probability of the strongest mapped label
        'speech_score': float, # strongest speech / singing / narration label
    }

The analyzer only uses the classifier to rescue regions the acoustic gate
rejected (when the verdict clearly favours a vocalization over speech) and to
refine event types. A speech-dominated verdict never keeps a region.
"""
from __future__ import annotations

import gc
import importlib.util
import threading
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .providers import get_storage_dir

MODEL_ID = 'ast-audioset'
REPO_ID = 'MIT/ast-finetuned-audioset-10-10-0.4593'
MODEL_SIZE_MB = 331.0
REQUIRED_FILES = ('config.json', 'preprocessor_config.json', 'model.safetensors')
# Weights are 346 MB; anything smaller is a truncated download.
_MIN_WEIGHT_BYTES = 200 * 1024 * 1024

SAMPLE_RATE = 16000
MAX_SECONDS = 10.0
_BATCH_SIZE = 8

# AudioSet labels that belong to non-human sources; "Whimper (dog)" and
# friends must never be read as a human vocalization.
_NON_HUMAN_HINTS = (
    'dog', 'cat', 'bird', 'whale', 'animal', 'fowl', 'duck', 'crow', 'cricket',
    'frog', 'owl', 'goat', 'sheep', 'cow', 'horse', 'lion', 'tiger', 'snake',
    'insect', 'rooster', 'mosquito', 'pig', 'monkey', 'primate', 'hyena', 'seal',
    'wolf', 'feline', 'canine', 'rodent',
)

# Order matters only inside a label: first matching family wins.
_VOCAL_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('scream', ('screaming', 'shout', 'yell', 'bellow', 'whoop', 'battle cry')),
    ('laughter', ('laughter', 'giggle', 'snicker', 'belly laugh', 'chuckle', 'chortle', 'snort')),
    ('crying', ('crying', 'sobbing', 'baby cry', 'infant cry', 'whimper', 'wail')),
    ('gasp', ('gasp',)),
    ('sigh', ('sigh',)),
    ('breath', ('breathing', 'wheeze', 'pant')),
    ('vocalization', ('groan', 'grunt', 'moan')),
)

# Labels that mean "this is spoken / sung language", blocking a rescue.
_SPEECH_HINTS = (
    'speech', 'conversation', 'narration', 'singing', 'vocal music',
    'rapping', 'humming', 'hubbub', 'babbling', 'whispering', 'choir',
)

_LOCK = threading.RLock()
_CLASSIFIER: 'ASTVocalClassifier | None' = None


def model_dir() -> Path:
    directory = get_storage_dir('models') / 'vocal-events' / MODEL_ID
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_available() -> bool:
    """True when the optional inference runtime (torch + transformers) imports."""
    return (
        importlib.util.find_spec('torch') is not None
        and importlib.util.find_spec('transformers') is not None
    )


def is_downloaded() -> bool:
    target = model_dir()
    if not all((target / name).is_file() for name in REQUIRED_FILES):
        return False
    weights = target / 'model.safetensors'
    return weights.stat().st_size > _MIN_WEIGHT_BYTES


def model_size_mb() -> float | None:
    if not is_downloaded():
        return None
    target = model_dir()
    total = sum(
        (target / name).stat().st_size
        for name in REQUIRED_FILES
        if (target / name).is_file()
    )
    return round(total / (1024 * 1024), 1)


def is_ready() -> bool:
    return is_available() and is_downloaded()


def is_loaded() -> bool:
    with _LOCK:
        return _CLASSIFIER is not None and _CLASSIFIER.is_loaded


def unload() -> None:
    global _CLASSIFIER
    with _LOCK:
        classifier = _CLASSIFIER
        _CLASSIFIER = None
    if classifier is not None:
        classifier.unload()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def download(progress_cb: Callable[[int], None] | None = None) -> Path:
    """Download config, preprocessor config, and safetensors weights."""
    from . import hf_progress

    target = model_dir()
    if progress_cb:
        progress_cb(1)
    hf_progress.download_file(REPO_ID, 'config.json', local_dir=str(target))
    if progress_cb:
        progress_cb(2)
    hf_progress.download_file(REPO_ID, 'preprocessor_config.json', local_dir=str(target))
    if progress_cb:
        progress_cb(4)

    def _weights_pct(pct: int) -> None:
        if progress_cb:
            scaled = 4 + int(96 * max(0, min(100, int(pct))) / 100)
            progress_cb(scaled)

    hf_progress.download_file(
        REPO_ID,
        'model.safetensors',
        local_dir=str(target),
        progress_cb=_weights_pct,
    )
    if progress_cb:
        progress_cb(100)
    return target


def label_to_type(label: str) -> str | None:
    """Map an AudioSet label to a vocalization family, or None."""
    low = str(label or '').strip().lower()
    if not low or any(hint in low for hint in _NON_HUMAN_HINTS):
        return None
    for vtype, hints in _VOCAL_RULES:
        if any(hint in low for hint in hints):
            return vtype
    return None


def is_speech_like_label(label: str) -> bool:
    low = str(label or '').strip().lower()
    return bool(low) and any(hint in low for hint in _SPEECH_HINTS)


def _empty_verdict() -> dict[str, Any]:
    return {
        'type': None,
        'label': '',
        'score': 0.0,
        'label_score': 0.0,
        'speech_score': 0.0,
    }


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


def _resample(segment: np.ndarray, sr: int, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    segment = np.asarray(segment, dtype=np.float32)
    if int(sr) == target_sr or segment.size == 0:
        return segment
    try:
        from math import gcd

        from scipy.signal import resample_poly

        divisor = gcd(int(sr), target_sr)
        resampled = resample_poly(segment, target_sr // divisor, int(sr) // divisor)
        return np.asarray(resampled, dtype=np.float32)
    except Exception:
        n_out = max(1, int(round(segment.size * target_sr / float(sr))))
        x_old = np.linspace(0.0, 1.0, num=segment.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
        return np.interp(x_new, x_old, segment).astype(np.float32)


class ASTVocalClassifier:
    """Lazy-loaded AudioSet AST classifier over isolated vocal-stem regions."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._extractor: Any = None
        self._model: Any = None
        self._device: Any = None
        self._labels: list[str] = []
        self._types: list[str | None] = []
        self._speech_flags: list[bool] = []

    @property
    def is_loaded(self) -> bool:
        with self._lock:
            return self._model is not None and self._extractor is not None

    def _ensure_loaded(self) -> None:
        with self._lock:
            if self._model is not None and self._extractor is not None:
                return
            import torch
            from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

            local_path = str(model_dir())
            extractor = AutoFeatureExtractor.from_pretrained(local_path, local_files_only=True)
            model = AutoModelForAudioClassification.from_pretrained(local_path, local_files_only=True)
            device = _resolve_torch_device()
            try:
                model.to(device)
            except Exception:
                if device.type == 'cuda':
                    device = torch.device('cpu')
                    model.to(device)
                else:
                    raise
            model.eval()

            id2label = getattr(model.config, 'id2label', None) or {}
            num_labels = int(getattr(model.config, 'num_labels', len(id2label)) or len(id2label))
            labels: list[str] = []
            types: list[str | None] = []
            speech_flags: list[bool] = []
            for index in range(num_labels):
                raw = id2label.get(index, id2label.get(str(index), ''))
                label = str(raw or '')
                labels.append(label)
                types.append(label_to_type(label))
                speech_flags.append(is_speech_like_label(label))

            self._extractor = extractor
            self._model = model
            self._device = device
            self._labels = labels
            self._types = types
            self._speech_flags = speech_flags

    def unload(self) -> None:
        with self._lock:
            self._model = None
            self._extractor = None
            self._device = None
            self._labels = []
            self._types = []
            self._speech_flags = []

    def _verdict(self, probs: np.ndarray) -> dict[str, Any]:
        verdict = _empty_verdict()
        best_type: str | None = None
        best_label = ''
        best_label_score = 0.0
        vocal_total = 0.0
        speech_score = 0.0
        for index, raw in enumerate(probs):
            value = float(raw)
            if index < len(self._types):
                vtype = self._types[index]
                if vtype is not None:
                    vocal_total += value
                    if value > best_label_score:
                        best_label_score = value
                        best_type = vtype
                        best_label = self._labels[index] if index < len(self._labels) else ''
            if index < len(self._speech_flags) and self._speech_flags[index] and value > speech_score:
                speech_score = value
        verdict['type'] = best_type
        verdict['label'] = best_label
        verdict['label_score'] = round(min(1.0, best_label_score), 3)
        verdict['score'] = round(min(1.0, vocal_total), 3)
        verdict['speech_score'] = round(min(1.0, speech_score), 3)
        return verdict

    def classify_regions(
        self, mono: np.ndarray, sr: int, regions: list[tuple[float, float]],
    ) -> list[dict[str, Any]]:
        if not regions:
            return []
        self._ensure_loaded()
        import torch

        audio = np.asarray(mono, dtype=np.float32)
        max_samples = int(SAMPLE_RATE * MAX_SECONDS)
        crops: list[tuple[int, np.ndarray]] = []
        for index, (start, end) in enumerate(regions):
            a = max(0, int(round(float(start) * sr)))
            b = min(int(audio.size), int(round(float(end) * sr)))
            if b - a < max(1, int(sr * 0.05)):
                continue
            segment = _resample(audio[a:b], int(sr))
            if segment.size > max_samples:
                offset = (segment.size - max_samples) // 2
                segment = segment[offset:offset + max_samples]
            if segment.size:
                crops.append((index, segment))

        results = [_empty_verdict() for _ in regions]
        with self._lock:
            for batch_start in range(0, len(crops), _BATCH_SIZE):
                batch = crops[batch_start:batch_start + _BATCH_SIZE]
                waveforms = [crop for _index, crop in batch]
                inputs = self._extractor(
                    waveforms, sampling_rate=SAMPLE_RATE, return_tensors='pt', padding=True,
                )
                inputs = {
                    key: value.to(self._device) for key, value in inputs.items()
                    if hasattr(value, 'to')
                }
                with torch.no_grad():
                    logits = self._model(**inputs).logits
                    probs = torch.sigmoid(logits).float().cpu().numpy()
                for row, (index, _crop) in zip(probs, batch):
                    results[index] = self._verdict(row)
        return results


def _get_classifier() -> ASTVocalClassifier | None:
    global _CLASSIFIER
    if not is_ready():
        return None
    with _LOCK:
        if _CLASSIFIER is None:
            _CLASSIFIER = ASTVocalClassifier()
        return _CLASSIFIER


def classify_regions(
    mono: np.ndarray, sr: int, regions: list[tuple[float, float]],
) -> list[dict[str, Any]]:
    """Classify isolated vocal-stem regions; returns [] when model unavailable."""
    if not regions:
        return []
    classifier = _get_classifier()
    if classifier is None:
        return []
    return classifier.classify_regions(mono, sr, regions)
