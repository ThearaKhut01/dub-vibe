"""Offline TTS: VoxCPM2 (OpenBMB, 2B parameters, Apache-2.0).

Weights are downloaded through the model manager into
%LOCALAPPDATA%\\DubVibe Studio\\models\\voxcpm\\VoxCPM2 and run fully offline.
The model advertises 30 languages, but only English was verified to produce
intelligible speech in this app (Khmer and Thai came out garbled on CPU), so
routing is limited to the verified languages in VERIFIED_LANGUAGE_CODES.
"""
from __future__ import annotations

import importlib.util
import inspect
import json
import logging
import math
import os
import re
import shutil
import subprocess
import threading
from pathlib import Path

from .providers import TextToSpeechProvider, models_root

logger = logging.getLogger(__name__)

ENGINE_ID = 'voxcpm2'
REPO = 'openbmb/VoxCPM2'
NAME = 'VoxCPM2 (English & Khmer, offline, 48 kHz)'
SIZE_MB = 4730
# Verified languages supported by DubVibe routing (ISO codes).
VERIFIED_LANGUAGE_CODES = frozenset({'en', 'km'})
_MODEL_FILES = ['*.safetensors', '*.pth', '*.json', '*.py', 'tokenizer*']

# Speed vs. naturalness defaults:
# - 7 timesteps: sweet spot for natural prosody (5 sounds metallic/robotic, 10 is ~40% slower).
# - 512 KV cache cap: halves KV-cache VRAM on 4 GB cards while covering normal subtitle lines.
# - 1.15x atempo cap: prevents chipmunk/crushed cadence on overruns.
DEFAULT_INFERENCE_TIMESTEPS = 7
DEFAULT_CACHE_LEN = 512
DEFAULT_TARGET_LUFS = -16.0
MAX_ATEMPO = 1.15
EMPTY_CACHE_EVERY_LINES = 20
REFERENCE_MIN_SECONDS = 4.0
REFERENCE_MAX_SECONDS = 12.0
REFERENCE_SAMPLE_RATE = 48000

# Single loaded model: VoxCPM is not documented as safe for concurrent generation.
_LOADED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()
_SETTINGS_LOCK = threading.Lock()
_CACHE_CLEAR_COUNTER = 0
_LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.DOTALL)

VOICE_PRESETS: dict[str, str] = {
    'auto': '',
    'male_narrator': 'calm male narrator, clear studio voice, steady pace',
    'female_warm': 'warm female narrator, clear studio voice, natural tone',
    'dramatic': 'deep dramatic storyteller, expressive cinematic voice',
    'energetic': 'energetic young narrator, bright clear voice',
}

_SETTINGS: dict[str, object] = {
    'inference_timesteps': DEFAULT_INFERENCE_TIMESTEPS,
    'cfg_value': None,          # None = auto (2.5 for Khmer, 2.0 for English)
    'voice_prompt': '',
    'voice_lock': True,
    'auto_diarize': True,
    'auto_unload': True,
    'cache_len': DEFAULT_CACHE_LEN,
    'target_lufs': DEFAULT_TARGET_LUFS,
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
    cache_len: int | None = None,
    target_lufs: float | None = None,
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
        if cache_len is not None:
            _SETTINGS['cache_len'] = max(128, min(4096, int(cache_len)))
        if target_lufs is not None:
            _SETTINGS['target_lufs'] = round(max(-24.0, min(-10.0, float(target_lufs))), 1)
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


def _select_cuda_compute_dtype():
    """Choose CUDA compute dtype by SM architecture: fp16 on Turing/Ampere+, fp32 on Pascal.

    Never selects bfloat16 on Turing (SM 7.x), which lacks native bf16 tensor cores.
    """
    import torch

    try:
        major, _minor = torch.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001
        return torch.float16
    if major < 7:
        return torch.float32
    return torch.float16


def _quantize_linear_4bit(module, compute_dtype, *, move_to_cuda: bool = False) -> int:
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
            if move_to_cuda:
                q = q.to(device='cuda')
            setattr(module, name, q)
            del child
            replaced += 1
        else:
            replaced += _quantize_linear_4bit(child, compute_dtype, move_to_cuda=move_to_cuda)
    return replaced


def _effective_cache_len(max_length: int, configured: int | None = None) -> int:
    cap = int(configured if configured is not None else get_settings().get('cache_len', DEFAULT_CACHE_LEN))
    return min(int(max_length), max(128, cap))


def _move_model_to_4bit_cuda(model, *, cache_len: int | None = None) -> None:
    """Quantize VoxCPM2 linear layers per-layer to 4-bit NF4 and move to CUDA (~2.0-2.3 GB peak VRAM)."""
    import gc
    import bitsandbytes as bnb
    import torch

    tts = model.tts_model
    compute_dtype = _select_cuda_compute_dtype()
    dtype_name = 'float32' if compute_dtype == torch.float32 else 'float16'

    # Quantize and move each submodule to CUDA immediately to minimize CPU RAM peak.
    for sub_name in ('base_lm', 'residual_lm', 'feat_encoder', 'feat_decoder'):
        sub = getattr(tts, sub_name, None)
        if sub is not None:
            _quantize_linear_4bit(sub, compute_dtype, move_to_cuda=True)
            gc.collect()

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

    resolved_cache_len = _effective_cache_len(int(tts.config.max_length), cache_len)
    tts.base_lm.setup_cache(1, resolved_cache_len, 'cuda', compute_dtype)
    tts.residual_lm.setup_cache(1, resolved_cache_len, 'cuda', compute_dtype)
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
            device = report['device']
            use_4bit = bool(report.get('quantized_4bit'))
            if device == 'cpu':
                avail = float(report.get('ram_available_gb') or 0.0)
                if 0 < avail < LOAD_RAM_GB:
                    logger.warning(
                        '[voxcpm2] Low free RAM on CPU (%.1f GB free < %.1f GB recommended); continuing on CPU.',
                        avail, LOAD_RAM_GB,
                    )
                logger.info(
                    '[voxcpm2] Selected device=cpu (%s)',
                    report.get('note') or 'no suitable CUDA GPU detected',
                )
            else:
                logger.info(
                    '[voxcpm2] Selected device=cuda (4-bit=%s, gpu=%s, vram=%s GB)',
                    use_4bit, report.get('gpu'), report.get('vram_gb'),
                )

            load_device = 'cpu' if use_4bit else device
            load_kwargs: dict[str, object] = {
                'load_denoiser': False,
                'optimize': False,
                'local_files_only': True,
                'device': load_device,
            }
            try:
                sig = inspect.signature(VoxCPM.from_pretrained)
                if 'low_cpu_mem_usage' in sig.parameters:
                    load_kwargs['low_cpu_mem_usage'] = True
            except (TypeError, ValueError):
                pass

            try:
                model = VoxCPM.from_pretrained(str(model_dir()), **load_kwargs)
                if use_4bit:
                    _move_model_to_4bit_cuda(model)
            except Exception as exc:  # noqa: BLE001 - fall back to CPU on any CUDA/4-bit error
                if device == 'cpu':
                    raise
                logger.warning('[voxcpm2] CUDA/4-bit init failed (%s); falling back to CPU.', exc)
                load_kwargs['device'] = 'cpu'
                model = VoxCPM.from_pretrained(str(model_dir()), **load_kwargs)
            _LOADED[ENGINE_ID] = model
        return _LOADED[ENGINE_ID]


def maybe_clear_cuda_cache(*, every: int = EMPTY_CACHE_EVERY_LINES) -> bool:
    """Increment line counter and call torch.cuda.empty_cache() every `every` lines."""
    global _CACHE_CLEAR_COUNTER
    _CACHE_CLEAR_COUNTER += 1
    if _CACHE_CLEAR_COUNTER < max(1, int(every)):
        return False
    _CACHE_CLEAR_COUNTER = 0
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def _find_ffmpeg() -> str | None:
    ffmpeg = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if ffmpeg:
        return ffmpeg
    local_ff = Path(__file__).resolve().parent.parent.parent / 'tools' / 'ffmpeg' / 'bin' / (
        'ffmpeg.exe' if os.name == 'nt' else 'ffmpeg'
    )
    return str(local_ff) if local_ff.is_file() else None


def validate_reference_wav(path: Path) -> tuple[bool, list[str]]:
    """Validate reference WAV quality: 48 kHz mono, 4-12s, audible, no heavy clipping."""
    issues: list[str] = []
    if not path.is_file() or path.stat().st_size <= 44:
        return False, ['reference file is missing or empty']
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(path), dtype='float32', always_2d=True)
    except Exception as exc:  # noqa: BLE001
        return False, [f'unreadable WAV: {exc}']

    channels = data.shape[1]
    duration = data.shape[0] / float(sr or 1)
    if sr != REFERENCE_SAMPLE_RATE:
        issues.append(f'sample rate is {sr} Hz (expected {REFERENCE_SAMPLE_RATE} Hz)')
    if channels != 1:
        issues.append(f'channel count is {channels} (expected mono)')
    if duration < REFERENCE_MIN_SECONDS or duration > REFERENCE_MAX_SECONDS:
        issues.append(
            f'duration is {duration:.2f}s (expected {REFERENCE_MIN_SECONDS:.0f}-{REFERENCE_MAX_SECONDS:.0f}s)'
        )
    mono = data[:, 0]
    peak = float(np.max(np.abs(mono))) if mono.size else 0.0
    rms = float(np.sqrt(np.mean(mono * mono))) if mono.size else 0.0
    if rms < 1e-4:
        issues.append('reference audio is silent or near-silent')
    clipped_ratio = float(np.mean(np.abs(mono) >= 0.999)) if mono.size else 0.0
    if clipped_ratio >= 0.005:
        issues.append(f'reference audio is clipped ({clipped_ratio * 100:.1f}% samples at full scale)')
    return len(issues) == 0, issues


def prepare_reference_wav(
    source_path: Path,
    target_path: Path | None = None,
    *,
    target_lufs: float = DEFAULT_TARGET_LUFS,
) -> Path:
    """Clean a reference clip: trim both-end silence, -16 LUFS loudnorm, 48 kHz mono WAV."""
    dest = target_path or source_path
    ffmpeg = _find_ffmpeg()
    if not ffmpeg or not source_path.is_file():
        return dest
    tmp = dest.with_name(f'{dest.stem}.refclean{dest.suffix}')
    af = (
        'silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.03,'
        'areverse,silenceremove=start_periods=1:start_threshold=-45dB:start_silence=0.05,'
        f'areverse,loudnorm=I={target_lufs}:TP=-1.5:LRA=11'
    )
    cmd = [
        ffmpeg, '-y', '-hide_banner', '-i', str(source_path),
        '-t', f'{REFERENCE_MAX_SECONDS:.1f}', '-vn', '-af', af,
        '-ac', '1', '-ar', str(REFERENCE_SAMPLE_RATE), '-acodec', 'pcm_s16le', str(tmp),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 44:
        os.replace(tmp, dest)
    else:
        tmp.unlink(missing_ok=True)
    return dest


def _trim_and_fade_waveform(waveform, sample_rate: int, *, threshold_db: float = -45.0, fade_ms: float = 10.0):
    """Trim leading/trailing silence and apply a short fade-in/out (~10ms) to avoid clicks."""
    import numpy as np

    arr = np.asarray(waveform, dtype=np.float32).squeeze()
    if arr.size == 0:
        return arr
    thresh = 10.0 ** (threshold_db / 20.0)
    active = np.flatnonzero(np.abs(arr) >= thresh)
    if active.size > 0:
        pad_start = min(active[0], int(sample_rate * 0.015))
        pad_end = min(arr.size - 1 - active[-1], int(sample_rate * 0.040))
        arr = arr[active[0] - pad_start:active[-1] + pad_end + 1].copy()
    fade_samples = min(int(sample_rate * (fade_ms / 1000.0)), arr.size // 2)
    if fade_samples > 1:
        ramp = np.linspace(0.0, 1.0, fade_samples, dtype=np.float32)
        arr[:fade_samples] *= ramp
        arr[-fade_samples:] *= ramp[::-1]
    return arr


def _normalize_wav_loudness(path: Path, *, target_lufs: float = DEFAULT_TARGET_LUFS, sample_rate: int | None = None) -> bool:
    """Normalize output WAV to target LUFS (default -16) using two-pass ffmpeg loudnorm, else RMS fallback."""
    if not path.is_file() or path.stat().st_size <= 44:
        return False
    ffmpeg = _find_ffmpeg()
    if ffmpeg:
        try:
            pass1 = subprocess.run(
                [
                    ffmpeg, '-hide_banner', '-i', str(path),
                    '-af', f'loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json',
                    '-f', 'null', '-',
                ],
                capture_output=True, text=True, timeout=60,
            )
            match = _LOUDNORM_JSON_RE.search(pass1.stderr or '')
            if match:
                stats = json.loads(match.group(0))
                input_i = str(stats.get('input_i', ''))
                if input_i and input_i.lower() not in ('-inf', 'inf', 'nan'):
                    tmp = path.with_name(f'{path.stem}.norm{path.suffix}')
                    af = (
                        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
                        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                        f"offset={stats['target_offset']}:linear=true"
                    )
                    codec = ['-acodec', 'pcm_s16le'] if path.suffix.lower() == '.wav' else ['-c:a', 'libmp3lame', '-q:a', '2']
                    rate_args = ['-ar', str(int(sample_rate))] if sample_rate else []
                    pass2 = subprocess.run(
                        [ffmpeg, '-y', '-hide_banner', '-i', str(path), '-af', af, *rate_args, *codec, str(tmp)],
                        capture_output=True, text=True, timeout=60,
                    )
                    if pass2.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 44:
                        os.replace(tmp, path)
                        return True
                    tmp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
    # Pure-Python RMS fallback when ffmpeg is absent.
    try:
        import numpy as np
        import soundfile as sf

        data, sr = sf.read(str(path), dtype='float32')
        if data.size == 0:
            return False
        rms = float(np.sqrt(np.mean(data * data)))
        peak = float(np.max(np.abs(data)))
        if rms <= 0.0 or peak <= 0.0:
            return False
        gain_db = min(target_lufs - 20.0 * math.log10(rms), -1.0 - 20.0 * math.log10(peak))
        scaled = np.clip(data * (10.0 ** (gain_db / 20.0)), -1.0, 1.0)
        sf.write(str(path), scaled, sr, subtype='PCM_16')
        return True
    except Exception:  # noqa: BLE001
        return False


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


def _apply_speed_atempo(path: Path, speed: float, *, max_atempo: float = MAX_ATEMPO) -> float:
    """Apply pitch-preserving FFmpeg `atempo` in place, capped at `max_atempo` (1.15x).

    Returns the effective tempo actually applied. Logs a warning when requested speed
    exceeds `max_atempo` rather than crushing speech cadence.
    """
    requested = float(speed or 1.0)
    clamped = max(0.5, min(max_atempo, requested))
    if requested > max_atempo + 1e-6:
        logger.warning(
            '[voxcpm2] Requested atempo %.3fx exceeds natural cap %.2fx; clamping to %.2fx.',
            requested, max_atempo, max_atempo,
        )
    if abs(clamped - 1.0) <= 0.02 or not path.is_file():
        return 1.0
    ffmpeg = _find_ffmpeg()
    if not ffmpeg:
        return 1.0
    tmp_out = path.with_name(f'{path.stem}_spd{path.suffix}')
    codec_args = ['-c:a', 'pcm_s16le'] if path.suffix.lower() == '.wav' else ['-c:a', 'libmp3lame', '-q:a', '2']
    cmd = [ffmpeg, '-y', '-i', str(path), '-af', f'atempo={clamped:.3f}', *codec_args, str(tmp_out)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0 and tmp_out.is_file() and tmp_out.stat().st_size > 44:
        tmp_out.replace(path)
        return clamped
    tmp_out.unlink(missing_ok=True)
    return 1.0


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
        target_lufs: float | None = None,
    ) -> dict:
        import numpy as np
        import soundfile as sf

        if not is_installed():
            raise RuntimeError(f'{NAME} is not installed. Download it from AI Models first.')
        cleaned = _clean_text(text or '')
        if not cleaned:
            raise RuntimeError(f'{NAME} needs non-empty text.')

        if reference_wav_path:
            ok_ref, ref_issues = validate_reference_wav(Path(reference_wav_path))
            if not ok_ref:
                logger.warning('[voxcpm2] Reference audio warnings (%s): %s', reference_wav_path, '; '.join(ref_issues))

        settings = get_settings()
        model = _load()
        is_khmer = (language or '').lower() == 'km' or _has_khmer(cleaned)
        cfg = (
            float(cfg_value) if cfg_value is not None
            else (float(settings['cfg_value']) if settings['cfg_value'] is not None else (2.5 if is_khmer else 2.0))
        )
        steps = int(inference_timesteps if inference_timesteps is not None else settings['inference_timesteps'])
        prompt = voice_prompt if voice_prompt is not None else str(settings.get('voice_prompt') or '')
        lufs = float(target_lufs if target_lufs is not None else settings.get('target_lufs', DEFAULT_TARGET_LUFS))
        gen_kwargs: dict[str, object] = {
            'text': cleaned if reference_wav_path else apply_voice_prompt(cleaned, prompt),
            'cfg_value': cfg,
            'inference_timesteps': max(3, min(20, steps)),
        }
        if reference_wav_path:
            gen_kwargs['reference_wav_path'] = str(reference_wav_path)
        with _INFERENCE_LOCK:
            waveform = model.generate(**gen_kwargs)
        maybe_clear_cuda_cache()

        sample_rate = int(getattr(model.tts_model, 'sample_rate', REFERENCE_SAMPLE_RATE))
        waveform = _trim_and_fade_waveform(waveform, sample_rate)
        if waveform.size == 0:
            raise RuntimeError(f'{NAME} produced empty audio.')

        peak = float(np.max(np.abs(waveform)))
        if peak > 1.0:
            waveform = waveform / peak

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == '.mp3':
            sf.write(str(target), waveform, sample_rate, format='MP3')
        else:
            sf.write(str(target), waveform, sample_rate, subtype='PCM_16')
        _normalize_wav_loudness(target, target_lufs=lufs)
        _apply_speed_atempo(target, speed)
        return {
            'provider': f'{ENGINE_ID} (Offline)',
            'voice': voice or 'auto',
            'path': str(target),
        }
