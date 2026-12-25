"""Offline fast Speech-to-Text: SenseVoiceSmall int8 ONNX + Silero VAD (sherpa-onnx).

Runs natively on CPU via sherpa-onnx (no PyTorch or NVIDIA GPU required) — ~5x faster
than Faster-Whisper small on Intel CPUs and especially strong on Chinese, English,
Japanese, Korean, and Cantonese dialogue.

Model files live in the shared store:
    %LOCALAPPDATA%\\DubVibe Studio\\models\\sensevoice\\sensevoice-small-onnx\\
      - model.int8.onnx   (~228 MB, HuggingFace csukuangfj/sherpa-onnx-sense-voice-...)
      - tokens.txt        (~300 KB, HuggingFace csukuangfj/sherpa-onnx-sense-voice-...)
      - silero_vad.onnx   (~0.64 MB, k2-fsa/sherpa-onnx release)
"""
from __future__ import annotations

import gc
import importlib.util
import os
import re
import shutil
import subprocess
import threading
import urllib.request
from pathlib import Path
from typing import Any, Callable

import numpy as np

from . import hf_progress
from .providers import SpeechToTextProvider, models_root

SENSEVOICE_MODEL_ID = 'sensevoice-small-onnx'
SENSEVOICE_REPO_ID = 'csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17'
SENSEVOICE_SILERO_VAD_URL = (
    'https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx'
)
SENSEVOICE_SIZE_MB = 230.0
_REQUIRED_FILES = ('model.int8.onnx', 'tokens.txt', 'silero_vad.onnx')

# SenseVoiceSmall supports auto-detect ('') plus these explicit codes.
_SENSEVOICE_LANG_MAP: dict[str, str] = {
    'zh': 'zh',
    'chinese': 'zh',
    'en': 'en',
    'english': 'en',
    'ja': 'ja',
    'japanese': 'ja',
    'ko': 'ko',
    'korean': 'ko',
    'yue': 'yue',
    'cantonese': 'yue',
}

_TAG_RE = re.compile(r'<\|[^|>]+\|>')
_LANG_TAG_RE = re.compile(r'<\|(zh|en|ja|ko|yue)\|>', re.IGNORECASE)

_LOCK = threading.RLock()
_LOADED_RECOGNIZER: Any = None
_LOADED_LANG: str | None = None


def sensevoice_dir() -> Path:
    directory = models_root() / 'sensevoice' / SENSEVOICE_MODEL_ID
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def runtime_available() -> bool:
    return importlib.util.find_spec('sherpa_onnx') is not None


def is_installed() -> bool:
    target = sensevoice_dir()
    return all((target / name).is_file() and (target / name).stat().st_size > 0 for name in _REQUIRED_FILES)


def installed_size_mb() -> float | None:
    if not is_installed():
        return None
    target = sensevoice_dir()
    total = sum(
        (target / name).stat().st_size
        for name in _REQUIRED_FILES
        if (target / name).is_file()
    )
    return round(total / (1024 * 1024), 1)


def _download_silero_vad(target_dir: Path) -> Path:
    dest = target_dir / 'silero_vad.onnx'
    if dest.is_file() and dest.stat().st_size > 100_000:
        return dest
    part = target_dir / 'silero_vad.onnx.part'
    req = urllib.request.Request(
        SENSEVOICE_SILERO_VAD_URL,
        headers={'User-Agent': 'DubVibeStudio/1.0'},
    )
    with urllib.request.urlopen(req, timeout=60) as resp, part.open('wb') as fh:
        shutil.copyfileobj(resp, fh, length=256 * 1024)
    os.replace(part, dest)
    return dest


def download_with_progress(progress_cb: Callable[[int], None] | None = None) -> None:
    """Download model.int8.onnx, tokens.txt, and silero_vad.onnx into the shared store."""
    target = sensevoice_dir()
    if progress_cb:
        progress_cb(1)

    hf_progress.download_file(SENSEVOICE_REPO_ID, 'tokens.txt', local_dir=target)
    if progress_cb:
        progress_cb(3)

    _download_silero_vad(target)
    if progress_cb:
        progress_cb(5)

    def _model_pct(pct: int) -> None:
        if progress_cb:
            scaled = 5 + int(95 * max(0, min(100, int(pct))) / 100)
            progress_cb(scaled)

    hf_progress.download_file(
        SENSEVOICE_REPO_ID, 'model.int8.onnx', local_dir=target, progress_cb=_model_pct,
    )
    if progress_cb:
        progress_cb(100)


def is_loaded() -> bool:
    with _LOCK:
        return _LOADED_RECOGNIZER is not None


def unload() -> None:
    global _LOADED_RECOGNIZER, _LOADED_LANG
    with _LOCK:
        _LOADED_RECOGNIZER = None
        _LOADED_LANG = None
    gc.collect()


def _normalize_language(language: str | None) -> str:
    raw = str(language or '').strip().lower()
    if not raw or raw == 'auto':
        return 'auto'
    return _SENSEVOICE_LANG_MAP.get(raw, 'auto')


def get_recognizer(language: str | None = None) -> Any:
    """Load or reuse the sherpa-onnx SenseVoiceSmall recognizer on CPU."""
    global _LOADED_RECOGNIZER, _LOADED_LANG
    if not runtime_available():
        raise RuntimeError(
            'SenseVoiceSmall requires sherpa-onnx. Install it with: '
            '.venv\\Scripts\\python.exe -m pip install sherpa-onnx'
        )
    if not is_installed():
        raise RuntimeError(
            'SenseVoiceSmall model is not installed. Open AI Models and download it first.'
        )
    lang = _normalize_language(language)
    with _LOCK:
        if _LOADED_RECOGNIZER is not None and _LOADED_LANG == lang:
            return _LOADED_RECOGNIZER
        import sherpa_onnx

        target = sensevoice_dir()
        threads = max(1, min(4, (os.cpu_count() or 4) // 2 or 2))
        recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
            model=str(target / 'model.int8.onnx'),
            tokens=str(target / 'tokens.txt'),
            num_threads=threads,
            sample_rate=16000,
            provider='cpu',
            language=lang,
            use_itn=True,
        )
        _LOADED_RECOGNIZER = recognizer
        _LOADED_LANG = lang
        return recognizer


def _decode_audio_16k_mono(file_path: str) -> np.ndarray:
    """Decode any audio/video file to 16kHz mono float32 in [-1, 1]."""
    try:
        import av

        resampler = av.AudioResampler(format='fltp', layout='mono', rate=16000)
        chunks: list[np.ndarray] = []
        with av.open(file_path) as container:
            audio_stream = next((s for s in container.streams if s.type == 'audio'), None)
            if audio_stream is None:
                return np.zeros(0, dtype=np.float32)
            for frame in container.decode(audio_stream):
                for out_frame in resampler.resample(frame):
                    arr = out_frame.to_ndarray()
                    if arr.ndim == 2:
                        arr = arr[0]
                    chunks.append(arr.astype(np.float32, copy=False))
            for out_frame in resampler.resample(None):
                arr = out_frame.to_ndarray()
                if arr.ndim == 2:
                    arr = arr[0]
                chunks.append(arr.astype(np.float32, copy=False))
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)
    except Exception:
        # Fallback to FFmpeg PCM pipe if PyAV fails on an exotic container.
        from .main import find_media_tool

        ffmpeg = find_media_tool('ffmpeg') or shutil.which('ffmpeg')
        if not ffmpeg:
            raise
        proc = subprocess.run(
            [
                ffmpeg, '-hide_banner', '-loglevel', 'error',
                '-i', file_path, '-ar', '16000', '-ac', '1', '-f', 'f32le', '-',
            ],
            check=True,
            capture_output=True,
        )
        return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _clean_sensevoice_text(raw_text: str) -> tuple[str, str | None]:
    lang_match = _LANG_TAG_RE.search(raw_text or '')
    detected = lang_match.group(1).lower() if lang_match else None
    cleaned = _TAG_RE.sub('', str(raw_text or '')).strip()
    cleaned = re.sub(r'\s+', ' ', cleaned).strip()
    return cleaned, detected


class SenseVoiceProvider(SpeechToTextProvider):
    """Fast CPU Speech-to-Text using SenseVoiceSmall int8 ONNX + Silero VAD."""

    def transcribe(
        self,
        file_path: str,
        progress_callback=None,
        should_cancel=None,
        language: str | None = None,
        beam_size: int = 5,
        word_timestamps: bool = True,
    ) -> dict:
        import sherpa_onnx

        recognizer = get_recognizer(language)
        if should_cancel is not None and should_cancel():
            return {
                'provider': 'SenseVoiceSmall',
                'model': SENSEVOICE_MODEL_ID,
                'language': None,
                'segments': [],
                'source_file': file_path,
                'cancelled': True,
                'status': 'ok',
            }

        samples = _decode_audio_16k_mono(file_path)
        sr = 16000
        if samples.size == 0:
            return {
                'provider': 'SenseVoiceSmall',
                'model': SENSEVOICE_MODEL_ID,
                'language': _normalize_language(language) if language else 'zh',
                'segments': [],
                'source_file': file_path,
                'cancelled': False,
                'status': 'ok',
            }

        if should_cancel is not None and should_cancel():
            return {
                'provider': 'SenseVoiceSmall',
                'model': SENSEVOICE_MODEL_ID,
                'language': None,
                'segments': [],
                'source_file': file_path,
                'cancelled': True,
                'status': 'ok',
            }

        vad_cfg = sherpa_onnx.VadModelConfig()
        vad_cfg.silero_vad.model = str(sensevoice_dir() / 'silero_vad.onnx')
        vad_cfg.silero_vad.threshold = 0.45
        vad_cfg.silero_vad.min_silence_duration = 0.35
        vad_cfg.silero_vad.min_speech_duration = 0.20
        vad_cfg.silero_vad.max_speech_duration = 15.0
        vad_cfg.sample_rate = sr
        vad = sherpa_onnx.VoiceActivityDetector(vad_cfg, buffer_size_in_seconds=60)

        window = int(vad_cfg.silero_vad.window_size) or 512
        results: list[dict[str, Any]] = []
        lang_votes: dict[str, int] = {}
        cancelled = False

        def _drain_vad() -> None:
            nonlocal cancelled
            while not vad.empty():
                if should_cancel is not None and should_cancel():
                    cancelled = True
                    return
                seg = vad.front
                # IMPORTANT: copy samples & start BEFORE vad.pop() — sherpa-onnx's
                # vad.front is a C++ reference invalidated immediately on pop().
                seg_start = int(seg.start)
                seg_samples = np.array(seg.samples, dtype=np.float32, copy=True)
                vad.pop()
                if seg_samples.size < int(sr * 0.12):
                    continue
                np.clip(seg_samples, -1.0, 1.0, out=seg_samples)
                start_s = float(seg_start) / float(sr)
                end_s = start_s + (len(seg_samples) / float(sr))

                stream = recognizer.create_stream()
                stream.accept_waveform(sr, seg_samples)
                recognizer.decode_stream(stream)
                raw_text = str(getattr(stream.result, 'text', '') or '')
                text, tag_lang = _clean_sensevoice_text(raw_text)
                res_lang = str(getattr(stream.result, 'lang', '') or '').strip().lower()
                detected = (
                    res_lang.strip('<|>') if res_lang else tag_lang
                )
                if detected and detected != 'auto':
                    lang_votes[detected] = lang_votes.get(detected, 0) + 1
                if not text or not re.search(r'[^\W_]', text):
                    continue
                results.append({
                    'id': f'seg_{len(results) + 1}',
                    'start': round(start_s, 3),
                    'end': round(end_s, 3),
                    'speaker': 'Speaker 1',
                    'text': text,
                })
                if progress_callback is not None and len(results) % 5 == 0:
                    progress_callback(len(results), end_s)

        pos = 0
        total_len = len(samples)
        while pos < total_len:
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            chunk = samples[pos:pos + window]
            if len(chunk) < window:
                padded = np.zeros(window, dtype=np.float32)
                padded[:len(chunk)] = chunk
                chunk = padded
            vad.accept_waveform(chunk)
            pos += window
            if not vad.empty():
                _drain_vad()
                if cancelled:
                    break

        if not cancelled:
            vad.flush()
            _drain_vad()

        explicit_lang = _normalize_language(language)
        if explicit_lang != 'auto':
            final_lang = explicit_lang
        elif lang_votes:
            final_lang = max(lang_votes.items(), key=lambda item: item[1])[0]
        else:
            final_lang = 'zh'

        if progress_callback is not None and results:
            progress_callback(len(results), float(results[-1]['end']))

        return {
            'provider': 'SenseVoiceSmall',
            'model': SENSEVOICE_MODEL_ID,
            'language': final_lang,
            'segments': results,
            'source_file': file_path,
            'cancelled': cancelled,
            'status': 'ok',
        }
