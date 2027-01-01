"""Shared AI model manager: discovery, download, validation, loading.

ONE manager, ONE storage root, used by every interface (local web UI and the
packaged Windows desktop app) through the backend API. Nothing here is
UI-specific and nothing about the filesystem is exposed to the browser.

Storage layout (under %LOCALAPPDATA%\\DubVibe Studio\\models):

    faster-whisper/<model-id>/     one folder per Faster-Whisper model
    argos/                         Argos Translate language packages
    demucs/<model>/                Demucs separation checkpoints (safetensors + yaml)
    huggingface/                   HuggingFace hub cache (download staging)
    qwen/<model-id>/               local translation engine (llama.cpp GGUF)

App settings (selected model, device, compute) live in the project data
folder so both interfaces read and write the same values.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import sys
import threading
from pathlib import Path

from . import cuda_pack, hf_progress
from .providers import get_app_root, get_storage_dir, models_root

# Faster-Whisper catalog: model id -> display name, HuggingFace repo, approx
# download size in MB (used for progress estimates and disk-space checks).
WHISPER_CATALOG: dict[str, dict] = {
    'tiny': {'name': 'Faster-Whisper Tiny', 'repo': 'Systran/faster-whisper-tiny', 'size_mb': 80},
    'base': {'name': 'Faster-Whisper Base', 'repo': 'Systran/faster-whisper-base', 'size_mb': 150},
    'small': {'name': 'Faster-Whisper Small', 'repo': 'Systran/faster-whisper-small', 'size_mb': 490},
    'medium': {'name': 'Faster-Whisper Medium', 'repo': 'Systran/faster-whisper-medium', 'size_mb': 1550},
    'large-v3': {'name': 'Faster-Whisper Large-v3', 'repo': 'Systran/faster-whisper-large-v3', 'size_mb': 3100},
    'large-v3-turbo': {'name': 'Faster-Whisper Large-v3-Turbo', 'repo': 'deepdml/faster-whisper-large-v3-turbo-ct2', 'size_mb': 1650},
}

_REQUIRED_FILES = ('model.bin', 'config.json')

_STATE_LOCK = threading.RLock()
_DOWNLOADS: dict[str, dict] = {}   # model_id -> live download/validate job
_LOADED: dict | None = None        # {'id': model_id, 'model': WhisperModel}

_DEFAULT_SETTINGS = {
    'selected_whisper_model': os.environ.get('DUBVIBE_WHISPER_MODEL', 'base'),
    'stt_engine': os.environ.get('DUBVIBE_STT_ENGINE', 'faster-whisper'),  # faster-whisper | sensevoice
    'gender_model': os.environ.get('DUBVIBE_GENDER_MODEL', 'ecapa'),  # ecapa | wav2vec2-xlsr-53
    'splitter_engine': os.environ.get('DUBVIBE_SPLITTER_ENGINE', 'auto'),  # auto | studio | light | demucs
    'voiceprint_engine': os.environ.get('DUBVIBE_VOICEPRINT_ENGINE', 'auto'),  # auto | campplus | resemblyzer
    'device': 'auto',     # auto | cpu | cuda
    'compute': 'auto',    # auto | int8 | float16 | float32
    # Text model used for translation (and the batch prompt). Editable in
    # app-settings.json or through POST /api/models/settings.
    'gemini_translation_model': os.environ.get('DUBVIBE_GEMINI_MODEL', 'gemini-2.5-flash'),
}
_SETTINGS_CACHE: dict | None = None


# ---------------------------------------------------------------------------
# Settings (shared by web + desktop through the API)
# ---------------------------------------------------------------------------

def _settings_path() -> Path:
    return get_storage_dir('data') / 'app-settings.json'


def load_settings() -> dict:
    global _SETTINGS_CACHE
    with _STATE_LOCK:
        if _SETTINGS_CACHE is None:
            settings = dict(_DEFAULT_SETTINGS)
            try:
                raw = json.loads(_settings_path().read_text(encoding='utf-8'))
                if isinstance(raw, dict):
                    settings.update(raw)
            except (OSError, json.JSONDecodeError):
                pass
            if settings.get('selected_whisper_model') not in WHISPER_CATALOG:
                settings['selected_whisper_model'] = 'base'
            if settings.get('stt_engine') not in ('faster-whisper', 'sensevoice', '9router', 'gemini_web2api'):
                settings['stt_engine'] = 'faster-whisper'
            if settings.get('gender_model') not in ('ecapa', 'wav2vec2-xlsr-53'):
                settings['gender_model'] = 'ecapa'
            if settings.get('splitter_engine') not in ('auto', 'studio', 'light', 'demucs'):
                settings['splitter_engine'] = 'auto'
            if settings.get('voiceprint_engine') not in ('auto', 'campplus', 'resemblyzer'):
                settings['voiceprint_engine'] = 'auto'
            _SETTINGS_CACHE = settings
        return dict(_SETTINGS_CACHE)


def save_settings(update: dict) -> dict:
    global _SETTINGS_CACHE
    with _STATE_LOCK:
        settings = load_settings()
        previous_gender = settings.get('gender_model', 'ecapa')
        for key in ('selected_whisper_model', 'stt_engine', 'gender_model', 'splitter_engine', 'voiceprint_engine', 'device', 'compute', 'gemini_translation_model'):
            if key in update and update[key]:
                settings[key] = update[key]
        if 'custom_api' in update:
            custom = update['custom_api']
            if isinstance(custom, dict):
                settings['custom_api'] = {
                    'base_url': str(custom.get('base_url') or ''),
                    'model': str(custom.get('model') or ''),
                }
            else:
                settings.pop('custom_api', None)
        if 'local_gateways' in update:
            gateways = update['local_gateways']
            if isinstance(gateways, dict):
                settings['local_gateways'] = gateways
        if settings.get('selected_whisper_model') not in WHISPER_CATALOG:
            settings['selected_whisper_model'] = 'base'
        if settings.get('stt_engine') not in ('faster-whisper', 'sensevoice', '9router', 'gemini_web2api'):
            settings['stt_engine'] = 'faster-whisper'
        if settings.get('gender_model') not in ('ecapa', 'wav2vec2-xlsr-53'):
            settings['gender_model'] = 'ecapa'
        if settings.get('splitter_engine') not in ('auto', 'studio', 'light', 'demucs'):
            settings['splitter_engine'] = 'auto'
        if settings.get('voiceprint_engine') not in ('auto', 'campplus', 'resemblyzer'):
            settings['voiceprint_engine'] = 'auto'
        if settings['gender_model'] != previous_gender:
            try:
                from . import gender_classifier

                gender_classifier.unload_all()
            except Exception:
                pass
        try:
            path = _settings_path()
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(settings, ensure_ascii=False, indent=2), encoding='utf-8')
        except OSError:
            pass  # settings are a convenience; never fail a request over them
        _SETTINGS_CACHE = settings
        return dict(settings)


def selected_model_id() -> str:
    return load_settings()['selected_whisper_model']


def selected_stt_engine() -> str:
    return load_settings().get('stt_engine', 'faster-whisper')


def selected_gender_model() -> str:
    return load_settings().get('gender_model', 'ecapa')


def selected_splitter_engine() -> str:
    return load_settings().get('splitter_engine', 'auto')


def selected_voiceprint_engine() -> str:
    return load_settings().get('voiceprint_engine', 'auto')


def splitter_status() -> dict:
    from . import bgm_splitter

    return bgm_splitter.status_report(selected_splitter_engine())


def voiceprint_status() -> dict:
    from . import voiceprint_onnx

    return voiceprint_onnx.status_report(selected_voiceprint_engine())


# ---------------------------------------------------------------------------
# Disk locations and installation discovery
# ---------------------------------------------------------------------------

def whisper_model_dir(model_id: str) -> Path:
    return models_root() / 'faster-whisper' / model_id


def _dir_size_mb(path: Path) -> float:
    total = 0
    for file in path.rglob('*'):
        try:
            if file.is_file():
                total += file.stat().st_size
        except OSError:
            continue
    return total / (1024 * 1024)


def _partial_state(directory: Path, installed: bool, total_mb: float, job: dict | None) -> tuple[int, float, str | None]:
    """Return (progress, downloaded_mb, formatted_error) including partial files saved on disk."""
    if installed:
        return (job.get('progress', 0) if job else 0, round(job.get('downloaded', 0), 1) if job else 0.0, None)
    disk_mb = round(_dir_size_mb(directory), 1) if directory.is_dir() else 0.0
    job_mb = round(float(job.get('downloaded', 0) or 0), 1) if job else 0.0
    best_mb = max(job_mb, disk_mb if disk_mb >= 0.5 else 0.0)
    downloaded_mb = round(min(float(total_mb), best_mb), 1) if total_mb > 0 else round(best_mb, 1)
    if job and job.get('status') == 'validating':
        progress = 100
    else:
        job_pct = int(job.get('progress', 0) or 0) if job else 0
        disk_pct = int(downloaded_mb * 100 / total_mb) if (downloaded_mb >= 1.0 and total_mb > 0) else 0
        progress = max(0, min(99, max(job_pct, disk_pct)))
    raw_err = job.get('error') if job else None
    error = (
        hf_progress.format_download_error(raw_err, downloaded_mb=downloaded_mb, total_mb=total_mb)
        if raw_err else None
    )
    return progress, downloaded_mb, error


def _init_resumable_job(directory: Path, total_mb: float) -> dict:
    """Check remaining disk space needed and seed initial progress from partial files on disk."""
    already_mb = min(float(total_mb), round(_dir_size_mb(directory), 1)) if directory.is_dir() else 0.0
    remaining_mb = max(0.0, float(total_mb) - already_mb)
    free_bytes = shutil.disk_usage(models_root()).free
    needed = remaining_mb * 1024 * 1024 * 1.25
    if free_bytes < needed:
        if needed >= 1024 * 1024 * 512:
            raise ValueError(
                f'Not enough disk space: {needed / 2**30:.1f} GB needed, '
                f'{free_bytes / 2**30:.1f} GB free on {models_root()}'
            )
        raise ValueError(
            f'Not enough disk space: {needed / 2**20:.0f} MB needed, '
            f'{free_bytes / 2**30:.1f} GB free on {models_root()}'
        )
    pct = min(99, int(already_mb * 100 / total_mb)) if (already_mb >= 1.0 and total_mb > 0) else 0
    return {'status': 'downloading', 'progress': pct, 'downloaded': already_mb, 'error': None}


def _fail_job(job: dict, directory: Path, total_mb: float, error: BaseException) -> None:
    disk_mb = round(_dir_size_mb(directory), 1) if directory.is_dir() else 0.0
    downloaded_mb = min(float(total_mb), max(float(job.get('downloaded', 0) or 0), disk_mb))
    pct = min(99, int(downloaded_mb * 100 / total_mb)) if (downloaded_mb >= 1.0 and total_mb > 0) else 0
    job.update(
        status='error',
        progress=max(int(job.get('progress', 0) or 0), pct),
        downloaded=downloaded_mb,
        error=hf_progress.format_download_error(error, downloaded_mb=downloaded_mb, total_mb=total_mb),
    )


def _model_bin_candidates(model_id: str) -> list[Path]:
    """Every model.bin for this model, newest first.

    Searches the AppData install first, then any copy bundled inside the
    desktop app (read-only is fine for loading). Handles both layouts:
    flat (model.bin directly inside) and HuggingFace cache snapshots
    (models--*/snapshots/<rev>/model.bin).
    """
    search_dirs = [whisper_model_dir(model_id)]
    if getattr(sys, 'frozen', False):
        search_dirs.append(Path(sys.executable).resolve().parent / 'models' / 'faster-whisper' / model_id)
    found: list[Path] = []
    for directory in search_dirs:
        if directory.is_dir():
            found.extend(
                sorted(directory.rglob('model.bin'), key=lambda p: p.stat().st_mtime, reverse=True)
            )
    return found


def is_installed(model_id: str) -> bool:
    if model_id not in WHISPER_CATALOG:
        return False
    return bool(_model_bin_candidates(model_id))


def model_path(model_id: str) -> str:
    """Directory that can be handed to WhisperModel for offline loading."""
    candidates = _model_bin_candidates(model_id)
    if candidates:
        return str(candidates[0].parent)
    return str(whisper_model_dir(model_id))


# ---------------------------------------------------------------------------
# Hardware detection (no new dependencies; CUDA via torch when available)
# ---------------------------------------------------------------------------

def _memory_status_gb() -> tuple[float, float]:
    """(total_gb, available_gb) of physical RAM. Windows-only fast path; 0s elsewhere."""
    if os.name == 'nt':
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return (round(status.ullTotalPhys / 2**30, 1), round(status.ullAvailPhys / 2**30, 1))
        except Exception:
            pass
    return (_system_ram_gb(), 0.0)


def _system_ram_gb() -> float:
    if os.name == 'nt':
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ('dwLength', ctypes.c_ulong),
                    ('dwMemoryLoad', ctypes.c_ulong),
                    ('ullTotalPhys', ctypes.c_ulonglong),
                    ('ullAvailPhys', ctypes.c_ulonglong),
                    ('ullTotalPageFile', ctypes.c_ulonglong),
                    ('ullAvailPageFile', ctypes.c_ulonglong),
                    ('ullTotalVirtual', ctypes.c_ulonglong),
                    ('ullAvailVirtual', ctypes.c_ulonglong),
                    ('ullAvailExtendedVirtual', ctypes.c_ulonglong),
                ]

            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
            return round(status.ullTotalPhys / 2**30, 1)
        except Exception:
            pass
    try:
        return round(os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') / 2**30, 1)
    except (ValueError, OSError, AttributeError):
        return 0.0


def hardware_info() -> dict:
    import platform

    settings = load_settings()
    info = {
        'cpu': platform.processor() or platform.machine(),
        'cpu_cores': os.cpu_count() or 0,
        'ram_gb': _system_ram_gb(),
        'cuda_available': False,
        'gpu': None,
        'vram_gb': None,
        'device': settings.get('device', 'auto'),
        'compute': settings.get('compute', 'auto'),
    }
    gpu = cuda_pack.nvidia_gpu_info()
    if gpu:
        # Detected via the NVIDIA driver (nvidia-smi) — works with the CPU
        # torch build bundled in the app.
        info['cuda_available'] = True
        info['gpu'] = gpu['name']
        info['vram_gb'] = gpu['vram_gb']
        info['gpu_pack_installed'] = cuda_pack.is_pack_installed()
    info['resolved_device'], info['resolved_compute'] = resolve_device_compute()
    return info


def resolve_device_compute() -> tuple[str, str]:
    settings = load_settings()
    device = settings.get('device', 'auto')
    compute = settings.get('compute', 'auto')
    # CUDA here means: an NVIDIA GPU is present AND the GPU Acceleration Pack
    # (cuBLAS/cuDNN runtime DLLs) has been downloaded. The bundled torch is a
    # CPU build, so torch.cuda can never be the signal — the pack is.
    cuda_usable = cuda_pack.is_pack_installed() and bool(cuda_pack.nvidia_gpu_info())
    if device == 'auto':
        device = 'cuda' if cuda_usable else 'cpu'
    if device == 'cuda' and not cuda_usable:
        device = 'cpu'  # safe fallback when CUDA is unavailable
    if compute == 'auto':
        compute = 'float16' if device == 'cuda' else 'int8'
    return device, compute


# ---------------------------------------------------------------------------
# Status snapshot for the API
# ---------------------------------------------------------------------------

def qwen_status() -> dict:
    from . import qwen_local

    job = _DOWNLOADS.get('qwen3-4b')
    installed = qwen_local.is_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    size_mb = round(qwen_local.qwen_model_file().stat().st_size / (1024 * 1024), 1) if installed else None
    progress, downloaded_mb, err_msg = _partial_state(
        qwen_local.qwen_model_dir(), installed, qwen_local.QWEN_SIZE_MB, job,
    )
    try:
        from . import llama_backend

        runtime = llama_backend.status()
    except Exception as error:  # noqa: BLE001
        runtime = {'backend': 'unknown', 'label': 'unknown', 'reason': str(error), 'gpu': False}
    return {
        'id': 'qwen3-4b',
        'name': 'Qwen3 4B Instruct (local translation)',
        'repo': qwen_local.QWEN_REPO,
        'installed': installed,
        'loaded': False,
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': qwen_local.QWEN_SIZE_MB,
        'size_mb': size_mb,
        'path': str(qwen_local.qwen_model_file()) if installed else None,
        'error': err_msg,
        'backend': runtime.get('backend'),
        'backend_label': runtime.get('label'),
        'backend_reason': runtime.get('reason'),
        'cuda_backend_installed': runtime.get('cuda_installed'),
        'runtime_problem': qwen_local.runtime_problem() if installed else None,
    }


def start_download_qwen() -> dict:
    from . import qwen_local

    qwen_dir = qwen_local.qwen_model_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get('qwen3-4b')
        if job and job.get('status') == 'downloading':
            return job
        if qwen_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(qwen_dir, qwen_local.QWEN_SIZE_MB)
        _DOWNLOADS['qwen3-4b'] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=qwen_local.QWEN_SIZE_MB * percent / 100)

            qwen_local.download_with_progress(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, qwen_dir, qwen_local.QWEN_SIZE_MB, error)

    threading.Thread(target=worker, name='download-qwen3-4b', daemon=True).start()
    return job


def qwen_installed() -> bool:
    from . import qwen_local

    return qwen_local.is_installed()


def delete_qwen() -> None:
    from . import qwen_local

    with _STATE_LOCK:
        job = _DOWNLOADS.get('qwen3-4b')
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        qwen_local.unload()
        _DOWNLOADS.pop('qwen3-4b', None)
    shutil.rmtree(qwen_local.qwen_model_dir(), ignore_errors=True)


# ---------------------------------------------------------------------------
# Voice gender classifier (JaesungHuh/voice-gender-classifier, MIT). Small
# (~60 MB). Auto-downloads on the first Detect Speakers run, but it is also
# registered here so the AI Models panel can install and delete it manually.
# ---------------------------------------------------------------------------

GENDER_JOB_ID = 'ecapa-gender'
GENDER_XLSR53_JOB_ID = 'wav2vec2-xlsr-53'


def gender_status() -> dict:
    from . import gender_classifier

    job = _DOWNLOADS.get(GENDER_JOB_ID)
    installed = gender_classifier.is_downloaded()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    weights = gender_classifier.weights_path()
    size_mb = round(weights.stat().st_size / (1024 * 1024), 1) if installed else None
    progress, downloaded_mb, err_msg = _partial_state(weights.parent, installed, 59, job)
    if not installed and job is None:
        # Don't count sibling wav2vec2-xlsr-53 folder bytes as partial ECAPA download.
        part = weights.with_suffix(weights.suffix + '.part')
        disk_mb = round(part.stat().st_size / (1024 * 1024), 1) if part.is_file() else 0.0
        downloaded_mb = min(59.0, disk_mb)
        progress = int(downloaded_mb * 100 / 59) if downloaded_mb >= 1.0 else 0
    return {
        'id': GENDER_JOB_ID,
        'name': 'ECAPA-TDNN Voice Gender (59 MB · Fast)',
        'repo': gender_classifier.REPO_ID,
        'installed': installed,
        'loaded': gender_classifier.is_ecapa_loaded(),
        'selected': selected_gender_model() == gender_classifier.ECAPA_MODEL_ID,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': 59,
        'size_mb': size_mb,
        'path': str(weights) if installed else None,
        'error': err_msg,
    }


def start_download_gender() -> dict:
    from . import gender_classifier

    gender_dir = gender_classifier.weights_path().parent
    with _STATE_LOCK:
        job = _DOWNLOADS.get(GENDER_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if gender_classifier.is_downloaded():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(gender_dir, 59)
        _DOWNLOADS[GENDER_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=59.0 * percent / 100)

            hf_progress.download_file(
                gender_classifier.REPO_ID,
                gender_classifier._MODEL_FILE,
                local_dir=str(gender_dir),
                revision=gender_classifier._REVISION,
                progress_cb=job_progress,
            )
            if not gender_classifier.is_downloaded():
                raise RuntimeError('Voice Gender Classifier weights were not saved.')
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, gender_dir, 59, error)

    threading.Thread(target=worker, name='download-ecapa-gender', daemon=True).start()
    return job


def delete_gender() -> None:
    from . import gender_classifier

    with _STATE_LOCK:
        job = _DOWNLOADS.get(GENDER_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        gender_classifier.unload_ecapa()
        _DOWNLOADS.pop(GENDER_JOB_ID, None)
    weights = gender_classifier.weights_path()
    weights.unlink(missing_ok=True)
    weights.with_suffix(weights.suffix + '.part').unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Wav2Vec2-XLSR-53 Voice Gender Classifier (~1.2 GB · High Accuracy, optional)
# Repo: alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech
# ---------------------------------------------------------------------------

def gender_xlsr53_status() -> dict:
    from . import gender_classifier

    job = _DOWNLOADS.get(GENDER_XLSR53_JOB_ID)
    installed = gender_classifier.xlsr53_is_downloaded()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    target_dir = gender_classifier.xlsr53_dir()
    size_mb = gender_classifier.xlsr53_size_mb()
    progress, downloaded_mb, err_msg = _partial_state(
        target_dir, installed, gender_classifier.XLSR53_SIZE_MB, job,
    )
    runtime_problem = (
        None
        if gender_classifier.xlsr53_is_available()
        else 'Requires torch and transformers packages (pip install transformers).'
    )
    return {
        'id': GENDER_XLSR53_JOB_ID,
        'name': 'Wav2Vec2-XLSR-53 Voice Gender (~1.2 GB · High Accuracy)',
        'repo': gender_classifier.XLSR53_REPO_ID,
        'installed': installed,
        'loaded': gender_classifier.is_xlsr53_loaded(),
        'selected': selected_gender_model() == gender_classifier.XLSR53_MODEL_ID,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': gender_classifier.XLSR53_SIZE_MB,
        'size_mb': size_mb,
        'path': str(target_dir) if installed else None,
        'error': err_msg,
        'runtime_problem': runtime_problem,
    }


def start_download_gender_xlsr53() -> dict:
    from . import gender_classifier

    target_dir = gender_classifier.xlsr53_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(GENDER_XLSR53_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if gender_classifier.xlsr53_is_downloaded():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(target_dir, gender_classifier.XLSR53_SIZE_MB)
        _DOWNLOADS[GENDER_XLSR53_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(
                    progress=percent,
                    downloaded=gender_classifier.XLSR53_SIZE_MB * percent / 100,
                )

            gender_classifier.download_xlsr53(progress_cb=job_progress)
            if not gender_classifier.xlsr53_is_downloaded():
                raise RuntimeError('Wav2Vec2-XLSR-53 model files were not saved completely.')
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, target_dir, gender_classifier.XLSR53_SIZE_MB, error)

    threading.Thread(target=worker, name='download-gender-xlsr53', daemon=True).start()
    return job


def delete_gender_xlsr53() -> None:
    from . import gender_classifier

    with _STATE_LOCK:
        job = _DOWNLOADS.get(GENDER_XLSR53_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        gender_classifier.unload_xlsr53()
        _DOWNLOADS.pop(GENDER_XLSR53_JOB_ID, None)
    shutil.rmtree(gender_classifier.xlsr53_dir(), ignore_errors=True)
    if selected_gender_model() == gender_classifier.XLSR53_MODEL_ID:
        save_settings({'gender_model': gender_classifier.ECAPA_MODEL_ID})


# ---------------------------------------------------------------------------
# AudioSet AST Vocal-Event Classifier (~346 MB · Optional)
# Repo: MIT/ast-finetuned-audioset-10-10-0.4593
# Rescues real screams / laughter / crying / gasps that the strict acoustic
# gate rejected, and refines event types. Absent model = DSP + ASR only.
# ---------------------------------------------------------------------------

VOCAL_EVENTS_JOB_ID = 'ast-vocal-events'


def vocal_events_status() -> dict:
    from . import vocal_classifier

    job = _DOWNLOADS.get(VOCAL_EVENTS_JOB_ID)
    installed = vocal_classifier.is_downloaded()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    target_dir = vocal_classifier.model_dir()
    size_mb = vocal_classifier.model_size_mb()
    progress, downloaded_mb, err_msg = _partial_state(
        target_dir, installed, vocal_classifier.MODEL_SIZE_MB, job,
    )
    runtime_problem = (
        None
        if vocal_classifier.is_available()
        else 'Requires torch and transformers packages (pip install transformers).'
    )
    return {
        'id': VOCAL_EVENTS_JOB_ID,
        'name': 'AST AudioSet Vocal Events (~331 MB · Optional)',
        'repo': vocal_classifier.REPO_ID,
        'installed': installed,
        'loaded': vocal_classifier.is_loaded(),
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': vocal_classifier.MODEL_SIZE_MB,
        'size_mb': size_mb,
        'path': str(target_dir) if installed else None,
        'error': err_msg,
        'runtime_problem': runtime_problem,
    }


def start_download_vocal_events() -> dict:
    from . import vocal_classifier

    target_dir = vocal_classifier.model_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOCAL_EVENTS_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if vocal_classifier.is_downloaded():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(target_dir, vocal_classifier.MODEL_SIZE_MB)
        _DOWNLOADS[VOCAL_EVENTS_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(
                    progress=percent,
                    downloaded=vocal_classifier.MODEL_SIZE_MB * percent / 100,
                )

            vocal_classifier.download(progress_cb=job_progress)
            if not vocal_classifier.is_downloaded():
                raise RuntimeError('AST vocal-event classifier files were not saved completely.')
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, target_dir, vocal_classifier.MODEL_SIZE_MB, error)

    threading.Thread(target=worker, name='download-ast-vocal-events', daemon=True).start()
    return job


def delete_vocal_events() -> None:
    from . import vocal_classifier

    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOCAL_EVENTS_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        vocal_classifier.unload()
        _DOWNLOADS.pop(VOCAL_EVENTS_JOB_ID, None)
    shutil.rmtree(vocal_classifier.model_dir(), ignore_errors=True)


# ---------------------------------------------------------------------------
# VoxCPM2 multilingual offline TTS (OpenBMB, Apache-2.0). Large (~4.7 GB).
# Downloaded only when the user clicks Download; never fetched automatically.
# ---------------------------------------------------------------------------

VOXCPM_JOB_ID = 'voxcpm:voxcpm2'


def voxcpm_status() -> dict:
    from . import voxcpm_local

    job = _DOWNLOADS.get(VOXCPM_JOB_ID)
    installed = voxcpm_local.is_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    vox_dir = voxcpm_local.model_dir()
    size_mb = round(_dir_size_mb(vox_dir), 1) if installed else None
    _, verify_reason = voxcpm_local.verify_files()
    progress, downloaded_mb, err_msg = _partial_state(vox_dir, installed, voxcpm_local.SIZE_MB, job)
    return {
        'id': voxcpm_local.ENGINE_ID,
        'name': voxcpm_local.NAME,
        'repo': voxcpm_local.REPO,
        'installed': installed,
        'verify_error': None if installed else verify_reason,
        'loaded': voxcpm_local.loaded(),
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': voxcpm_local.SIZE_MB,
        'size_mb': size_mb,
        'path': str(vox_dir) if installed else None,
        'error': err_msg,
        'hardware': voxcpm_local.hardware_report(),
        'settings': voxcpm_local.get_settings(),
        'voice_presets': voxcpm_local.VOICE_PRESETS,
    }


def start_download_voxcpm() -> dict:
    from . import voxcpm_local

    vox_dir = voxcpm_local.model_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOXCPM_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if voxcpm_local.is_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(vox_dir, voxcpm_local.SIZE_MB)
        _DOWNLOADS[VOXCPM_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=voxcpm_local.SIZE_MB * percent / 100)

            voxcpm_local.download(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, vox_dir, voxcpm_local.SIZE_MB, error)

    threading.Thread(target=worker, name='download-voxcpm2', daemon=True).start()
    return job


def delete_voxcpm() -> None:
    from . import voxcpm_local

    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOXCPM_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        voxcpm_local.unload()
        _DOWNLOADS.pop(VOXCPM_JOB_ID, None)
    shutil.rmtree(voxcpm_local.model_dir(), ignore_errors=True)


# ---------------------------------------------------------------------------
# VoxCPM2 ONNX 4-bit Fast (Uddom/voxcpm2-khmer-webgpu, Apache-2.0). Lightweight
# 1.9 GB int4/fp16 ONNX Runtime port. Separate folder from the PyTorch model.
# Downloaded only when the user clicks Install; never fetched automatically.
# ---------------------------------------------------------------------------

VOXCPM_ONNX_JOB_ID = 'voxcpm:voxcpm2_onnx'


def voxcpm_onnx_status() -> dict:
    from . import voxcpm_onnx

    job = _DOWNLOADS.get(VOXCPM_ONNX_JOB_ID)
    installed = voxcpm_onnx.is_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    onnx_dir = voxcpm_onnx.model_dir()
    size_mb = round(_dir_size_mb(onnx_dir), 1) if installed else None
    _, verify_reason = voxcpm_onnx.verify_files()
    progress, downloaded_mb, err_msg = _partial_state(onnx_dir, installed, voxcpm_onnx.SIZE_MB, job)
    return {
        'id': voxcpm_onnx.ENGINE_ID,
        'name': voxcpm_onnx.NAME,
        'repo': voxcpm_onnx.REPO,
        'installed': installed,
        'verify_error': None if installed else verify_reason,
        'loaded': voxcpm_onnx.loaded(),
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': voxcpm_onnx.SIZE_MB,
        'size_mb': size_mb,
        'path': str(onnx_dir) if installed else None,
        'error': err_msg,
        'hardware': voxcpm_onnx.hardware_report(),
        'settings': voxcpm_onnx.get_settings(),
        'voice_presets': voxcpm_onnx.VOICE_PRESETS,
    }


def start_download_voxcpm_onnx() -> dict:
    from . import voxcpm_onnx

    onnx_dir = voxcpm_onnx.model_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOXCPM_ONNX_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if voxcpm_onnx.is_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(onnx_dir, voxcpm_onnx.SIZE_MB)
        _DOWNLOADS[VOXCPM_ONNX_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=voxcpm_onnx.SIZE_MB * percent / 100)

            voxcpm_onnx.download(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, onnx_dir, voxcpm_onnx.SIZE_MB, error)

    threading.Thread(target=worker, name='download-voxcpm2-onnx', daemon=True).start()
    return job


def delete_voxcpm_onnx() -> None:
    from . import voxcpm_onnx

    with _STATE_LOCK:
        job = _DOWNLOADS.get(VOXCPM_ONNX_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        voxcpm_onnx.unload()
        _DOWNLOADS.pop(VOXCPM_ONNX_JOB_ID, None)
    shutil.rmtree(voxcpm_onnx.model_dir(), ignore_errors=True)


# ---------------------------------------------------------------------------
# NLLB-200 offline translation (Meta). Non-commercial research license (cc-by-nc-4.0).
# Downloaded only when the user clicks Download; never fetched automatically.
# ---------------------------------------------------------------------------

NLLB_JOB_ID = 'nllb-200'


def nllb_status() -> dict:
    from . import nllb_local

    job = _DOWNLOADS.get(NLLB_JOB_ID)
    installed = nllb_local.is_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    nllb_dir = nllb_local.nllb_model_dir()
    size_mb = round(_dir_size_mb(nllb_dir), 1) if installed else None
    progress, downloaded_mb, err_msg = _partial_state(nllb_dir, installed, nllb_local.NLLB_SIZE_MB, job)
    return {
        'id': nllb_local.NLLB_MODEL_ID,
        'name': 'NLLB-200 600M (offline translation, non-commercial)',
        'repo': nllb_local.NLLB_REPO,
        'installed': installed,
        'loaded': nllb_local._MODEL is not None,
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': nllb_local.NLLB_SIZE_MB,
        'size_mb': size_mb,
        'path': str(nllb_dir) if installed else None,
        'error': err_msg,
    }


def start_download_nllb() -> dict:
    from . import nllb_local

    nllb_dir = nllb_local.nllb_model_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(NLLB_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if nllb_local.is_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(nllb_dir, nllb_local.NLLB_SIZE_MB)
        _DOWNLOADS[NLLB_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=nllb_local.NLLB_SIZE_MB * percent / 100)

            nllb_local.download(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, nllb_dir, nllb_local.NLLB_SIZE_MB, error)

    threading.Thread(target=worker, name='download-nllb-200', daemon=True).start()
    return job


def delete_nllb() -> None:
    from . import nllb_local

    with _STATE_LOCK:
        job = _DOWNLOADS.get(NLLB_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        nllb_local.unload()
        _DOWNLOADS.pop(NLLB_JOB_ID, None)
    shutil.rmtree(nllb_local.nllb_model_dir(), ignore_errors=True)


# ---------------------------------------------------------------------------
# SenseVoiceSmall ONNX (fast CPU Speech-to-Text for Chinese/English/Asian audio)
# ---------------------------------------------------------------------------

SENSEVOICE_JOB_ID = 'sensevoice-small-onnx'


def sensevoice_status() -> dict:
    from . import sensevoice_local

    job = _DOWNLOADS.get(SENSEVOICE_JOB_ID)
    installed = sensevoice_local.is_installed()
    loaded = sensevoice_local.is_loaded()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif loaded:
        status = 'loaded'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    sv_dir = sensevoice_local.sensevoice_dir()
    progress, downloaded_mb, err_msg = _partial_state(
        sv_dir, installed, sensevoice_local.SENSEVOICE_SIZE_MB, job,
    )
    runtime_ok = sensevoice_local.runtime_available()
    return {
        'id': SENSEVOICE_JOB_ID,
        'name': 'SenseVoiceSmall (Fast ONNX CPU · CN/EN/JA/KO)',
        'repo': sensevoice_local.SENSEVOICE_REPO_ID,
        'installed': installed,
        'loaded': loaded,
        'selected': selected_stt_engine() == 'sensevoice',
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': sensevoice_local.SENSEVOICE_SIZE_MB,
        'size_mb': sensevoice_local.installed_size_mb(),
        'path': str(sv_dir) if installed else None,
        'runtime_available': runtime_ok,
        'runtime_problem': None if runtime_ok else 'sherpa-onnx is not installed in .venv',
        'backend': 'cpu',
        'backend_label': 'ONNX Runtime (CPU int8)',
        'error': err_msg,
    }


def start_download_sensevoice() -> dict:
    from . import sensevoice_local

    sv_dir = sensevoice_local.sensevoice_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(SENSEVOICE_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if sensevoice_local.is_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(sv_dir, sensevoice_local.SENSEVOICE_SIZE_MB)
        _DOWNLOADS[SENSEVOICE_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(
                    progress=percent,
                    downloaded=sensevoice_local.SENSEVOICE_SIZE_MB * percent / 100,
                )

            sensevoice_local.download_with_progress(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, sv_dir, sensevoice_local.SENSEVOICE_SIZE_MB, error)

    threading.Thread(target=worker, name='download-sensevoice', daemon=True).start()
    return job


def delete_sensevoice() -> None:
    from . import sensevoice_local

    with _STATE_LOCK:
        job = _DOWNLOADS.get(SENSEVOICE_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        sensevoice_local.unload()
        _DOWNLOADS.pop(SENSEVOICE_JOB_ID, None)
    shutil.rmtree(sensevoice_local.sensevoice_dir(), ignore_errors=True)


def load_sensevoice() -> dict:
    from . import sensevoice_local

    if not sensevoice_local.is_installed():
        raise ValueError('SenseVoiceSmall is not installed. Download it first.')
    # Unload Faster-Whisper first so only one STT model sits in RAM at a time.
    unload()
    sensevoice_local.get_recognizer('auto')
    save_settings({'stt_engine': 'sensevoice'})
    return {'status': 'loaded', 'id': SENSEVOICE_JOB_ID, 'device': 'cpu', 'compute': 'int8-onnx'}


def unload_sensevoice() -> None:
    from . import sensevoice_local

    sensevoice_local.unload()


def ensure_sensevoice_ready(progress_cb=None) -> tuple[str, str]:
    """Blocking: make sure SenseVoiceSmall ONNX + Silero VAD are downloaded."""
    from . import sensevoice_local

    if not sensevoice_local.runtime_available():
        raise RuntimeError(
            'SenseVoiceSmall requires sherpa-onnx. Install it with: '
            '.venv\\Scripts\\python.exe -m pip install sherpa-onnx'
        )
    if not sensevoice_local.is_installed():
        sensevoice_local.download_with_progress(progress_cb)
    return sensevoice_local.SENSEVOICE_MODEL_ID, 'cpu/int8-onnx'


# ---------------------------------------------------------------------------
# Demucs 4-stem HTDemucs studio separation model (audio separation feature)
# ---------------------------------------------------------------------------

DEMUCS_JOB_ID = 'demucs-htdemucs'


def demucs_status() -> dict:
    from . import demucs_local

    job = _DOWNLOADS.get(DEMUCS_JOB_ID)
    installed = demucs_local.is_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    else:
        status = 'not_installed'
    demucs_dir = demucs_local.demucs_dir()
    progress, downloaded_mb, err_msg = _partial_state(demucs_dir, installed, demucs_local.DEMUCS_SIZE_MB, job)
    return {
        'id': DEMUCS_JOB_ID,
        'name': 'Demucs 4-stem Studio (audio separation)',
        'repo': demucs_local.DEMUCS_REPO_ID,
        'installed': installed,
        'loaded': False,
        'selected': False,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': demucs_local.DEMUCS_SIZE_MB,
        'size_mb': demucs_local.installed_size_mb(),
        'path': str(demucs_dir) if installed else None,
        'error': err_msg,
    }


def start_download_demucs() -> dict:
    from . import demucs_local

    demucs_dir = demucs_local.demucs_dir()
    with _STATE_LOCK:
        job = _DOWNLOADS.get(DEMUCS_JOB_ID)
        if job and job.get('status') == 'downloading':
            return job
        if demucs_local.is_installed():
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(demucs_dir, demucs_local.DEMUCS_SIZE_MB)
        _DOWNLOADS[DEMUCS_JOB_ID] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=demucs_local.DEMUCS_SIZE_MB * percent / 100)

            demucs_local.download_with_progress(job_progress)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001
            _fail_job(job, demucs_dir, demucs_local.DEMUCS_SIZE_MB, error)

    threading.Thread(target=worker, name='download-demucs', daemon=True).start()
    return job


def demucs_installed() -> bool:
    from . import demucs_local

    return demucs_local.is_installed()


def delete_demucs() -> None:
    from . import demucs_local

    with _STATE_LOCK:
        job = _DOWNLOADS.get(DEMUCS_JOB_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete a model while it is downloading.')
        _DOWNLOADS.pop(DEMUCS_JOB_ID, None)
    shutil.rmtree(demucs_local.demucs_dir(), ignore_errors=True)
    # Also remove older 6-stem checkpoints and any Hub cache copies.
    for path in demucs_local.legacy_cleanup_paths():
        shutil.rmtree(path, ignore_errors=True)


def whisper_models_status() -> list[dict]:
    with _STATE_LOCK:
        selected = selected_model_id()
        models = []
        for model_id, meta in WHISPER_CATALOG.items():
            job = _DOWNLOADS.get(model_id)
            installed = is_installed(model_id)
            loaded = bool(_LOADED and _LOADED.get('id') == model_id)
            if job and job.get('status') == 'downloading':
                status = 'downloading'
            elif job and job.get('status') == 'validating':
                status = 'validating'
            elif job and job.get('status') == 'error':
                status = 'error'
            elif loaded:
                status = 'loaded'
            elif installed:
                status = 'installed'
            else:
                status = 'not_installed'
            w_dir = whisper_model_dir(model_id)
            progress, downloaded_mb, err_msg = _partial_state(w_dir, installed, meta['size_mb'], job)
            models.append({
                'id': model_id,
                'name': meta['name'],
                'repo': meta['repo'],
                'installed': installed,
                'loaded': loaded,
                'selected': selected == model_id,
                'status': status,
                'progress': progress,
                'downloaded_mb': downloaded_mb,
                'total_mb': meta['size_mb'],
                'size_mb': round(_dir_size_mb(w_dir), 1) if installed else None,
                'path': model_path(model_id) if installed else None,
                'error': err_msg,
            })
        return models


def model_status(model_id: str) -> dict | None:
    for entry in whisper_models_status():
        if entry['id'] == model_id:
            return entry
    return None


def storage_info() -> dict:
    root = models_root()
    usage = shutil.disk_usage(root)
    per_model = {
        model_id: round(_dir_size_mb(whisper_model_dir(model_id)), 1)
        for model_id in WHISPER_CATALOG
        if is_installed(model_id)
    }
    return {
        'root': str(root),
        'free_gb': round(usage.free / 2**30, 1),
        'total_gb': round(usage.total / 2**30, 1),
        'installed_mb': round(sum(per_model.values()), 1),
        'models': per_model,
    }


# ---------------------------------------------------------------------------
# Download + validation
# ---------------------------------------------------------------------------

def _download_sync(model_id: str, progress_cb=None) -> None:
    """Blocking download of one model into its own folder. Raises on failure."""
    from .hf_progress import download_snapshot

    meta = WHISPER_CATALOG[model_id]
    target = whisper_model_dir(model_id)
    target.mkdir(parents=True, exist_ok=True)

    def on_fraction(percent: int) -> None:
        if progress_cb:
            progress_cb(int(percent))

    download_snapshot(
        meta['repo'],
        local_dir=target,
        progress_cb=on_fraction,
    )
    if progress_cb:
        progress_cb(100)


def _validate_model(model_id: str) -> None:
    """Verify required files exist AND the model can actually be loaded."""
    directory = whisper_model_dir(model_id)
    missing = [name for name in _REQUIRED_FILES if not any(directory.rglob(name))]
    if missing:
        raise RuntimeError(f'Model download is incomplete (missing: {", ".join(missing)}). Retry the download.')
    from faster_whisper import WhisperModel

    model = WhisperModel(str(directory), device='cpu', compute_type='int8')
    del model
    gc.collect()


def start_download(model_id: str) -> dict:
    if model_id not in WHISPER_CATALOG:
        raise ValueError(f'Unknown model: {model_id}')
    w_dir = whisper_model_dir(model_id)
    total_mb = WHISPER_CATALOG[model_id]['size_mb']
    with _STATE_LOCK:
        job = _DOWNLOADS.get(model_id)
        if job and job.get('status') in ('downloading', 'validating'):
            return job  # already running: never download twice
        if is_installed(model_id):
            return {'status': 'installed', 'progress': 100}
        job = _init_resumable_job(w_dir, total_mb)
        _DOWNLOADS[model_id] = job

    def worker() -> None:
        try:
            def job_progress(percent: int) -> None:
                job.update(progress=percent, downloaded=total_mb * percent / 100)

            _download_sync(model_id, job_progress)
            job.update(status='validating', progress=100)
            _validate_model(model_id)
            job.update(status='installed', progress=100)
        except Exception as error:  # noqa: BLE001 - surfaced to the UI
            _fail_job(job, w_dir, total_mb, error)

    threading.Thread(target=worker, name=f'download-{model_id}', daemon=True).start()
    return job


def ensure_installed(model_id: str, progress_cb=None) -> None:
    """Blocking: download the model if it is missing (used before transcription)."""
    if is_installed(model_id):
        return
    _download_sync(model_id, progress_cb)
    _validate_model(model_id)


def delete_model(model_id: str) -> None:
    if model_id not in WHISPER_CATALOG:
        raise ValueError(f'Unknown model: {model_id}')
    with _STATE_LOCK:
        job = _DOWNLOADS.get(model_id)
        if job and job.get('status') in ('downloading', 'validating'):
            raise ValueError('Cannot delete a model while it is downloading.')
        if _LOADED and _LOADED.get('id') == model_id:
            _unload_locked()
        _DOWNLOADS.pop(model_id, None)
        shutil.rmtree(whisper_model_dir(model_id), ignore_errors=True)


# ---------------------------------------------------------------------------
# Loading / unloading / transcription access
# ---------------------------------------------------------------------------

def _unload_locked() -> None:
    global _LOADED
    _LOADED = None
    gc.collect()


def unload() -> None:
    with _STATE_LOCK:
        _unload_locked()


def load_model(model_id: str) -> dict:
    global _LOADED
    if model_id not in WHISPER_CATALOG:
        raise ValueError(f'Unknown model: {model_id}')
    if not is_installed(model_id):
        raise ValueError(f'{WHISPER_CATALOG[model_id]["name"]} is not installed. Download it first.')
    from . import sensevoice_local

    # Unload SenseVoiceSmall so only one STT engine holds RAM.
    sensevoice_local.unload()
    with _STATE_LOCK:
        if _LOADED and _LOADED.get('id') == model_id:
            save_settings({'selected_whisper_model': model_id, 'stt_engine': 'faster-whisper'})
            return {'status': 'loaded', 'id': model_id}
        _unload_locked()
        from faster_whisper import WhisperModel

        device, compute = resolve_device_compute()
        try:
            model = WhisperModel(model_path(model_id), device=device, compute_type=compute)
        except Exception as error:
            if device == 'cuda':
                # Fall back safely to CPU when GPU acceleration fails.
                model = WhisperModel(model_path(model_id), device='cpu', compute_type='int8')
                device, compute = 'cpu', 'int8'
            else:
                raise RuntimeError(f'Model failed to load: {error}') from error
        _LOADED = {'id': model_id, 'model': model}
        save_settings({'selected_whisper_model': model_id, 'stt_engine': 'faster-whisper'})
        return {'status': 'loaded', 'id': model_id, 'device': device, 'compute': compute}


def get_whisper_model():
    """Return the loaded WhisperModel for the selected model, loading on demand.

    Raises a clear error when the selected model is missing so callers can
    surface a useful message instead of a crash.
    """
    model_id = selected_model_id()
    with _STATE_LOCK:
        if _LOADED and _LOADED.get('id') == model_id:
            return _LOADED['model']
    if not is_installed(model_id):
        raise RuntimeError(
            f'Transcription model "{model_id}" is not installed. Open the AI Model Manager and download it first.'
        )
    load_model(model_id)
    with _STATE_LOCK:
        if _LOADED is None or _LOADED.get('id') != model_id:
            raise RuntimeError(f'Transcription model "{model_id}" could not stay loaded in memory.')
        return _LOADED['model']


def ensure_selected_ready(progress_cb=None) -> tuple[str, str]:
    """Blocking: make sure the selected model is downloaded (and report progress)."""
    model_id = selected_model_id()
    if not is_installed(model_id):
        _download_sync(model_id, progress_cb)
        _validate_model(model_id)
    device, compute = resolve_device_compute()
    return model_id, f'{device}/{compute}'


# ---------------------------------------------------------------------------
# One-time migration from the old per-install model locations
# ---------------------------------------------------------------------------

def migrate_legacy_models() -> None:
    """Move models from the legacy locations into the shared AppData root.

    Legacy locations: <AppRoot>/models (dev repo, packaged install) and
    %LOCALAPPDATA%/DubVibe/models (old read-only-install fallback).
    Best effort: anything that cannot be moved simply stays put.
    """
    root = models_root()
    legacy_roots = [get_app_root() / 'models']
    local = os.environ.get('LOCALAPPDATA')
    if local:
        legacy_roots.append(Path(local) / 'DubVibe' / 'models')

    for legacy in legacy_roots:
        if not legacy.is_dir() or legacy.resolve() == root.resolve():
            continue
        whisper_legacy = legacy / 'whisper'
        if whisper_legacy.is_dir():
            for cache_dir in whisper_legacy.glob('models--*'):
                # models--Systran--faster-whisper-base -> base
                marker = 'faster-whisper-'
                if marker in cache_dir.name:
                    model_id = cache_dir.name.split(marker, 1)[1]
                    if model_id in WHISPER_CATALOG:
                        target = root / 'faster-whisper' / model_id / cache_dir.name
                        if not target.exists() and not is_installed(model_id):
                            target.parent.mkdir(parents=True, exist_ok=True)
                            try:
                                shutil.move(str(cache_dir), str(target))
                            except OSError:
                                continue
        for name in ('argos', 'torch'):
            source = legacy / name
            if source.is_dir():
                target = root / name
                if not target.exists():
                    try:
                        shutil.move(str(source), str(target))
                    except OSError:
                        continue
