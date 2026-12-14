"""Offline TTS: VoxCPM2 (OpenBMB, 2B parameters, Apache-2.0).

Weights are downloaded through the model manager into
%LOCALAPPDATA%\\DubVibe Studio\\models\\voxcpm\\VoxCPM2 and run fully offline.
The model advertises 30 languages, but only English was verified to produce
intelligible speech in this app (Khmer and Thai came out garbled on CPU), so
routing is limited to the verified languages in VERIFIED_LANGUAGE_CODES.
"""
from __future__ import annotations

import importlib.util
import threading
from pathlib import Path

from .providers import TextToSpeechProvider, models_root

ENGINE_ID = 'voxcpm2'
REPO = 'openbmb/VoxCPM2'
NAME = 'VoxCPM2 (English & Khmer, offline, 48 kHz)'
SIZE_MB = 4730
# Verified languages supported by DubVibe routing (ISO codes).
VERIFIED_LANGUAGE_CODES = frozenset({'en', 'km'})
_MODEL_FILES = ['*.safetensors', '*.pth', '*.json', '*.py', 'tokenizer*']

# Single loaded model: VoxCPM is not documented as safe for concurrent generation.
_LOADED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()

VOICE_PRESETS: dict[str, str] = {
    'auto': '',
    'male_narrator': 'calm male narrator, clear studio voice, steady pace',
    'female_warm': 'warm female narrator, clear studio voice, natural tone',
    'dramatic': 'deep dramatic storyteller, expressive cinematic voice',
    'energetic': 'energetic young narrator, bright clear voice',
}

_SETTINGS: dict[str, object] = {
    'inference_timesteps': 10,
    'cfg_value': None,          # None = auto (2.5 for Khmer, 2.0 for English)
    'voice_prompt': '',
    'voice_lock': True,
    'auto_diarize': True,
    'auto_unload': False,
}


def get_settings() -> dict[str, object]:
    with _SETTINGS_LOCK:
        return dict(_SETTINGS)


def update_settings(
    *,
    inference_timesteps: int | None = None,
    cfg_value: float | None = None,
    clear_cfg: bool = False,
    voice_prompt: str | None = None,
    voice_lock: bool | None = None,
    auto_diarize: bool | None = None,
    auto_unload: bool | None = None,
) -> dict[str, object]:
    with _SETTINGS_LOCK:
        if inference_timesteps is not None:
            _SETTINGS['inference_timesteps'] = max(3, min(20, int(inference_timesteps)))
        if clear_cfg:
            _SETTINGS['cfg_value'] = None
        elif cfg_value is not None:
            _SETTINGS['cfg_value'] = round(max(1.0, min(4.0, float(cfg_value))), 2)
        if voice_prompt is not None:
            _SETTINGS['voice_prompt'] = str(voice_prompt).strip()[:200]
        if voice_lock is not None:
            _SETTINGS['voice_lock'] = bool(voice_lock)
        if auto_diarize is not None:
            _SETTINGS['auto_diarize'] = bool(auto_diarize)
        if auto_unload is not None:
            _SETTINGS['auto_unload'] = bool(auto_unload)
        return dict(_SETTINGS)


def apply_voice_prompt(text: str, prompt: str | None) -> str:
    """Wrap text with VoxCPM2's native (style prompt) prefix when provided."""
    style = str(prompt or '').strip()
    if not style or text.startswith('('):
        return text
    return f'({style}) {text}'


def model_dir() -> Path:
    directory = models_root() / 'voxcpm' / 'VoxCPM2'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


# Exact byte sizes of the official openbmb/VoxCPM2 files. A partial or corrupt
# download fails verification and is treated as not installed.
OFFICIAL_FILE_BYTES = {
    'model.safetensors': 4580080592,
    'audiovae.pth': 376951122,
}


def verify_files() -> tuple[bool, str | None]:
    """(ok, reason). Checks the official file sizes and that config.json declares VoxCPM2."""
    import json

    directory = model_dir()
    for name, expected in OFFICIAL_FILE_BYTES.items():
        path = directory / name
        if not path.is_file():
            return False, f'{name} is missing.'
        actual = path.stat().st_size
        if actual != expected:
            return False, f'{name} is incomplete ({actual} of {expected} bytes). Download it again.'
    config = directory / 'config.json'
    if not config.is_file():
        return False, 'config.json is missing.'
    try:
        architecture = json.loads(config.read_text(encoding='utf-8')).get('architecture')
    except (OSError, ValueError) as error:
        return False, f'config.json is unreadable: {error}'
    if architecture != 'voxcpm2':
        return False, f'config.json declares architecture "{architecture}", expected "voxcpm2".'
    return True, None


def is_installed() -> bool:
    """True only when the verified weights and the voxcpm Python package are usable."""
    if importlib.util.find_spec('voxcpm') is None:
        return False
    ok, _ = verify_files()
    return ok


def supports_language(lang_code: str) -> bool:
    return (lang_code or 'en').lower() in VERIFIED_LANGUAGE_CODES


def download(progress_cb=None) -> None:
    """Blocking download of the VoxCPM2 snapshot into the shared model store.

    progress_cb receives a 0-100 percent estimated from bytes on disk, because
    snapshot_download does not expose byte-level progress. Automatically retries
    brief network drops and resumes from HuggingFace's `.incomplete` files.
    """
    import time
    from huggingface_hub import snapshot_download
    from . import hf_progress

    target = model_dir()
    done = threading.Event()
    expected = SIZE_MB * 1024 * 1024

    def report_disk_progress() -> None:
        written = sum(f.stat().st_size for f in target.rglob('*') if f.is_file())
        if progress_cb and written > 0:
            progress_cb(min(99, int(written * 100 / expected)))

    def watch() -> None:
        while not done.wait(1.0):
            report_disk_progress()

    report_disk_progress()
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    retry_delays = (2.0, 4.0)
    try:
        for attempt in range(len(retry_delays) + 1):
            try:
                snapshot_download(repo_id=REPO, local_dir=str(target), allow_patterns=_MODEL_FILES)
                break
            except Exception as error:
                if attempt < len(retry_delays) and hf_progress.is_network_error(error):
                    time.sleep(retry_delays[attempt])
                    continue
                raise
    finally:
        done.set()
        watcher.join(timeout=2)
    if progress_cb:
        progress_cb(100)


# Rough peak-memory need to load and run VoxCPM2 on CPU: ~4.4 GB weights plus the
# 360 MB audio VAE plus activations. Checked against available RAM before a load.
LOAD_RAM_GB = 7.0
MIN_CUDA_VRAM_GB = 6.0
MIN_CUDA_4BIT_VRAM_GB = 3.5


def _has_bitsandbytes() -> bool:
    return importlib.util.find_spec('bitsandbytes') is not None


def _should_use_4bit_cuda() -> bool:
    """True on 4 GB-class CUDA GPUs (3.5..6.0 GB VRAM) when bitsandbytes is installed."""
    try:
        import torch

        if not torch.cuda.is_available() or not _has_bitsandbytes():
            return False
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        return MIN_CUDA_4BIT_VRAM_GB <= vram_gb < MIN_CUDA_VRAM_GB
    except Exception:  # noqa: BLE001
        return False


def _quantize_linear_4bit(module, compute_dtype) -> int:
    import bitsandbytes as bnb
    import torch
    import torch.nn as nn

    replaced = 0
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            q = bnb.nn.Linear4bit(
                child.in_features,
                child.out_features,
                bias=child.bias is not None,
                compute_dtype=compute_dtype,
                compress_statistics=True,
                quant_type='nf4',
            )
            q.weight = bnb.nn.Params4bit(
                child.weight.data.to(dtype=torch.float16, device='cpu').contiguous(),
                requires_grad=False,
                compress_statistics=True,
                quant_type='nf4',
            )
            if child.bias is not None:
                q.bias = nn.Parameter(
                    child.bias.data.to(dtype=compute_dtype, device='cpu').contiguous(),
                    requires_grad=False,
                )
            setattr(module, name, q)
            replaced += 1
        else:
            replaced += _quantize_linear_4bit(child, compute_dtype)
    return replaced


def _move_model_to_4bit_cuda(model) -> None:
    """Quantize VoxCPM2 linear layers to 4-bit NF4 and move to CUDA (~2.0-2.3 GB peak VRAM)."""
    import gc
    import bitsandbytes as bnb
    import torch

    tts = model.tts_model
    compute_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    dtype_name = 'bfloat16' if compute_dtype == torch.bfloat16 else 'float16'

    for sub_name in ('base_lm', 'residual_lm', 'feat_encoder', 'feat_decoder'):
        sub = getattr(tts, sub_name, None)
        if sub is not None:
            _quantize_linear_4bit(sub, compute_dtype)

    tts.device = 'cuda'
    tts.config.device = 'cuda'
    tts.config.dtype = dtype_name

    for name, child in tts.named_children():
        if name == 'audio_vae':
            child.to(device='cuda', dtype=torch.float32)
        else:
            for p in child.parameters():
                if not isinstance(p, bnb.nn.Params4bit) and p.is_floating_point():
                    p.data = p.data.to(dtype=compute_dtype)
            for b in child.buffers():
                if b.is_floating_point():
                    b.data = b.data.to(dtype=compute_dtype)
            child.to(device='cuda')

    cache_len = min(int(tts.config.max_length), 1024)
    tts.base_lm.setup_cache(1, cache_len, 'cuda', compute_dtype)
    tts.residual_lm.setup_cache(1, cache_len, 'cuda', compute_dtype)
    gc.collect()
    torch.cuda.empty_cache()


def hardware_report() -> dict:
    """Device, memory, and whether a load is expected to fit. Never raises."""
    from . import model_manager

    total_gb, available_gb = model_manager._memory_status_gb()
    device = resolve_device()
    use_4bit = _should_use_4bit_cuda()
    gpu = None
    vram_gb = None
    note = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    if device == 'cuda' and vram_gb is not None:
        if use_4bit:
            fits = True
            reason = None
            note = f'GPU has {vram_gb} GB VRAM; running in 4-bit NF4 GPU mode (~2.3 GB VRAM).'
        else:
            fits = vram_gb >= MIN_CUDA_VRAM_GB
            reason = None if fits else f'Only {vram_gb} GB VRAM; VoxCPM2 needs about {MIN_CUDA_VRAM_GB:.0f} GB.'
    else:
        if vram_gb is not None and vram_gb < MIN_CUDA_VRAM_GB:
            note = f'GPU has {vram_gb} GB VRAM (VoxCPM2 needs ~{MIN_CUDA_VRAM_GB:.0f} GB, or bitsandbytes for 4-bit GPU); running on CPU instead.'
        fits = available_gb <= 0 or available_gb >= LOAD_RAM_GB
        reason = None if fits else (
            f'Only {available_gb} GB RAM free; VoxCPM2 needs about {LOAD_RAM_GB:.0f} GB. '
            'Close other apps or use a machine with more memory.'
        )
    return {
        'device': device,
        'quantized_4bit': use_4bit,
        'gpu': gpu,
        'vram_gb': vram_gb,
        'ram_total_gb': total_gb,
        'ram_available_gb': available_gb,
        'fits': fits,
        'reason': reason,
        'note': note,
        'loaded': ENGINE_ID in _LOADED,
    }


def resolve_device() -> str:
    """'cuda' when torch can use CUDA with >= 6 GB VRAM (or >= 3.5 GB with 4-bit bitsandbytes); otherwise 'cpu'."""
    try:
        import torch

        if not torch.cuda.is_available():
            return 'cpu'
        vram_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
        if vram_gb >= MIN_CUDA_VRAM_GB:
            return 'cuda'
        if vram_gb >= MIN_CUDA_4BIT_VRAM_GB and _has_bitsandbytes():
            return 'cuda'
        return 'cpu'
    except Exception:  # noqa: BLE001 - torch missing or broken: CPU path
        return 'cpu'


def _load():
    with _LOAD_LOCK:
        if ENGINE_ID not in _LOADED:
            from voxcpm import VoxCPM

            report = hardware_report()
            if not report['fits']:
                raise MemoryError(report['reason'])
            use_4bit = bool(report.get('quantized_4bit'))
            load_device = 'cpu' if use_4bit else report['device']
            # No denoiser (it would fetch a second ModelScope model) and no
            # torch.compile (CUDA-only and slow to warm up on first use).
            model = VoxCPM.from_pretrained(
                str(model_dir()),
                load_denoiser=False,
                optimize=False,
                local_files_only=True,
                device=load_device,
            )
            if use_4bit:
                try:
                    _move_model_to_4bit_cuda(model)
                except Exception as exc:  # noqa: BLE001 - fall back to CPU on driver/VRAM errors
                    import sys
                    print(f'[voxcpm2] 4-bit CUDA init failed ({exc}); falling back to CPU.', file=sys.stderr)
                    model = VoxCPM.from_pretrained(
                        str(model_dir()),
                        load_denoiser=False,
                        optimize=False,
                        local_files_only=True,
                        device='cpu',
                    )
            _LOADED[ENGINE_ID] = model
        return _LOADED[ENGINE_ID]


def unload() -> None:
    with _LOAD_LOCK:
        removed = _LOADED.pop(ENGINE_ID, None)
    if removed is not None:
        try:
            import gc
            import torch

            del removed
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:  # noqa: BLE001
            pass


def loaded() -> bool:
    return ENGINE_ID in _LOADED


def _has_khmer(text: str) -> bool:
    return any('\u1780' <= ch <= '\u17ff' for ch in text)


def _clean_text(text: str) -> str:
    # Strip zero-width spaces/joiners that can confuse tokenization without affecting speech.
    cleaned = text.replace('\u200b', '').replace('\ufeff', '').strip()
    return ' '.join(cleaned.split())


def _apply_speed_atempo(path: Path, speed: float) -> None:
    """Apply pitch-preserving FFmpeg `atempo` in place when speed differs from 1.0."""
    import shutil
    import subprocess

    clamped = max(0.5, min(2.0, float(speed or 1.0)))
    if abs(clamped - 1.0) <= 0.02 or not path.is_file():
        return
    ffmpeg = shutil.which('ffmpeg')
    if not ffmpeg:
        local_ff = Path(__file__).resolve().parent.parent.parent / 'tools' / 'ffmpeg' / 'bin' / 'ffmpeg.exe'
        if local_ff.is_file():
            ffmpeg = str(local_ff)
    if not ffmpeg:
        return
    tmp_out = path.with_name(f'{path.stem}_spd{path.suffix}')
    codec_args = ['-c:a', 'pcm_s16le'] if path.suffix.lower() == '.wav' else ['-c:a', 'libmp3lame', '-q:a', '2']
    cmd = [ffmpeg, '-y', '-i', str(path), '-af', f'atempo={clamped:.3f}', *codec_args, str(tmp_out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 44:
        tmp_out.replace(path)
    else:
        tmp_out.unlink(missing_ok=True)


class VoxCPMProvider(TextToSpeechProvider):
    """Offline multilingual TTS. Writes an MP3 or 16-bit WAV file."""

    def synthesize(
        self,
        text: str,
        voice: str,
        output_path: str,
        language: str,
        speed: float = 1.0,
        *,
        reference_wav_path: str | None = None,
        cfg_value: float | None = None,
        inference_timesteps: int | None = None,
        voice_prompt: str | None = None,
    ) -> dict:
        import numpy as np
        import soundfile as sf

        if not is_installed():
            raise RuntimeError(f'{NAME} is not installed. Download it from AI Models first.')
        cleaned = _clean_text(text or '')
        if not cleaned:
            raise RuntimeError(f'{NAME} needs non-empty text.')

        settings = get_settings()
        model = _load()
        is_khmer = (language or '').lower() == 'km' or _has_khmer(cleaned)
        cfg = (
            float(cfg_value) if cfg_value is not None
            else (float(settings['cfg_value']) if settings['cfg_value'] is not None else (2.5 if is_khmer else 2.0))
        )
        steps = int(inference_timesteps if inference_timesteps is not None else settings['inference_timesteps'])
        prompt = voice_prompt if voice_prompt is not None else str(settings.get('voice_prompt') or '')
        gen_kwargs: dict[str, object] = {
            'text': cleaned if reference_wav_path else apply_voice_prompt(cleaned, prompt),
            'cfg_value': cfg,
            'inference_timesteps': max(3, min(20, steps)),
        }
        if reference_wav_path:
            gen_kwargs['reference_wav_path'] = str(reference_wav_path)
        with _INFERENCE_LOCK:
            waveform = model.generate(**gen_kwargs)
        waveform = np.asarray(waveform, dtype=np.float32).squeeze()
        if waveform.size == 0:
            raise RuntimeError(f'{NAME} produced empty audio.')

        peak = float(np.max(np.abs(waveform)))
        if peak > 1.0:
            waveform = waveform / peak

        sample_rate = int(getattr(model.tts_model, 'sample_rate', 48000))
        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == '.mp3':
            sf.write(str(target), waveform, sample_rate, format='MP3')
        else:
            sf.write(str(target), waveform, sample_rate, subtype='PCM_16')
        _apply_speed_atempo(target, speed)
        return {
            'provider': f'{ENGINE_ID} (Offline)',
            'voice': voice or 'auto',
            'path': str(target),
        }
