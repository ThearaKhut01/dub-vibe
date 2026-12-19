"""On-demand CUDA ONNX Runtime for VoxCPM2 ONNX 4-bit Fast (NVIDIA GPUs).

The installer ships the compact CPU onnxruntime wheel so VoxCPM2 ONNX runs
offline on every machine (and stays well under the NSIS size limit). On a PC
with an NVIDIA GPU the user can download this optional pack into:

    %LOCALAPPDATA%\\DubVibe Studio\\models\\onnx-gpu\\

`activate()` runs at startup BEFORE `onnxruntime` is imported. It puts a
targeted MetaPathFinder ahead of PyInstaller's FrozenImporter so `onnxruntime`
resolves from the downloaded CUDA wheel instead of the bundled CPU copy, and
registers the CUDA runtime DLL folder for Windows. The CUDA wheel version is
matched to the bundled CPU onnxruntime version, so the same graphs and API run
on either provider.

Everything degrades gracefully: without the pack, or when CUDA fails to
initialise, `voxcpm_onnx` falls back to the bundled CPU provider automatically.
"""
from __future__ import annotations

import importlib.machinery
import json
import os
import re
import shutil
import ssl
import sys
import threading
import time
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from . import cuda_pack, hf_progress
from .providers import models_root

PACK_ID = 'voxcpm-onnx-gpu-runtime'
NAME = 'VoxCPM2 ONNX GPU Runtime (CUDA)'
PINNED_ORT_VERSION = '1.32.0'
_DEFAULT_TOTAL_MB = 1350.0

_DOWNLOADS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_DLL_HANDLES: list[Any] = []
_REGISTERED_DLL_DIRS: set[str] = set()


def pack_dir() -> Path:
    directory = models_root() / 'onnx-gpu'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def cuda_bin_dir() -> Path:
    directory = pack_dir() / 'cuda' / 'bin'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _ready_marker() -> Path:
    return pack_dir() / '.ready.json'


def _downloads_dir() -> Path:
    directory = pack_dir() / '_downloads'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _py_abi_tag() -> str:
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def _ort_version() -> str:
    try:
        from importlib import metadata

        return metadata.version('onnxruntime')
    except Exception:  # noqa: BLE001 - frozen metadata may be absent
        return PINNED_ORT_VERSION


def _version_tuple(version: str) -> tuple[int, int, int]:
    nums = [int(part) for part in re.findall(r'\d+', version.split('+', 1)[0])[:3]]
    while len(nums) < 3:
        nums.append(0)
    return nums[0], nums[1], nums[2]


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r'\d+', version.split('+', 1)[0]))


def _cuda_profile(ort_version: str) -> dict[str, Any]:
    """Wheel names + DLL anchors for the CUDA runtime that matches this ORT."""
    ort = _version_tuple(ort_version)
    if ort >= (1, 28, 0):
        return {
            'cuda_major': '13',
            'packages': [
                ('nvidia-cublas', '13.'),
                ('nvidia-cuda-runtime', '13.'),
                ('nvidia-cuda-nvrtc', '13.'),
                ('nvidia-cufft', '12.'),
                ('nvidia-curand', '10.'),
                ('nvidia-cudnn-cu13', '9.'),
                ('nvidia-nvjitlink', '13.'),
            ],
            'anchors': [
                'cublas64_13.dll', 'cublasLt64_13.dll', 'cudart64_13.dll',
                'cudnn64_9.dll', 'cufft64_12.dll', 'curand64_10.dll',
            ],
            'nvrtc_glob': 'nvrtc64_13*_0.dll',
        }
    if ort >= (1, 27, 0):
        return {
            'cuda_major': '13',
            'packages': [
                ('nvidia-cublas-cu13', '13.'),
                ('nvidia-cuda-runtime-cu13', '13.'),
                ('nvidia-cuda-nvrtc-cu13', '13.'),
                ('nvidia-cufft-cu13', '12.'),
                ('nvidia-curand-cu13', '10.'),
                ('nvidia-cudnn-cu13', '9.'),
                ('nvidia-nvjitlink-cu13', '13.'),
            ],
            'anchors': [
                'cublas64_13.dll', 'cublasLt64_13.dll', 'cudart64_13.dll',
                'cudnn64_9.dll', 'cufft64_12.dll', 'curand64_10.dll',
            ],
            'nvrtc_glob': 'nvrtc64_13*_0.dll',
        }
    return {
        'cuda_major': '12',
        'packages': [
            ('nvidia-cublas-cu12', '12.'),
            ('nvidia-cuda-runtime-cu12', '12.'),
            ('nvidia-cuda-nvrtc-cu12', '12.'),
            ('nvidia-cufft-cu12', '11.'),
            ('nvidia-curand-cu12', '10.'),
            ('nvidia-cudnn-cu12', '9.'),
            ('nvidia-nvjitlink-cu12', '12.'),
        ],
        'anchors': [
            'cublas64_12.dll', 'cublasLt64_12.dll', 'cudart64_12.dll',
            'cudnn64_9.dll', 'cufft64_11.dll', 'curand64_10.dll',
        ],
        'nvrtc_glob': 'nvrtc64_12*_0.dll',
    }


# ---------------------------------------------------------------------------
# Pack state + activation
# ---------------------------------------------------------------------------

def is_pack_installed() -> bool:
    marker = _ready_marker()
    if not marker.is_file():
        return False
    try:
        meta = json.loads(marker.read_text(encoding='utf-8'))
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(meta, dict) or meta.get('py_tag') != _py_abi_tag():
        return False
    base = pack_dir()
    if not (base / 'onnxruntime' / 'capi' / 'onnxruntime_providers_cuda.dll').is_file():
        return False
    bin_dir = base / 'cuda' / 'bin'
    for dll in meta.get('anchors') or []:
        if not (bin_dir / str(dll)).is_file():
            return False
    nvrtc_glob = str(meta.get('nvrtc_glob') or '')
    if nvrtc_glob and not any(bin_dir.glob(nvrtc_glob)):
        return False
    return True


def _loaded_from_overlay() -> bool:
    ort = sys.modules.get('onnxruntime')
    if ort is None:
        return False
    try:
        path = Path(getattr(ort, '__file__', '') or '').resolve()
        return path.is_relative_to(pack_dir().resolve())
    except Exception:  # noqa: BLE001
        return False


def is_active() -> bool:
    """True when this process is using the downloaded CUDA build of ORT."""
    if not _loaded_from_overlay():
        return False
    ort = sys.modules.get('onnxruntime')
    try:
        return 'CUDAExecutionProvider' in list(ort.get_available_providers())  # type: ignore[union-attr]
    except Exception:  # noqa: BLE001
        return False


class _OnnxOverlayFinder:
    """Route `onnxruntime` imports to the downloaded CUDA wheel folder."""

    def __init__(self, overlay_dir: Path) -> None:
        self._overlay = str(overlay_dir)

    def find_spec(self, fullname: str, path=None, target=None):
        if fullname.split('.', 1)[0] != 'onnxruntime':
            return None
        search_paths = [self._overlay] if path is None else list(path)
        return importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)


def activate() -> bool:
    """Install the CUDA overlay before `onnxruntime` is imported.

    Safe to call repeatedly and in both dev and frozen PyInstaller apps. If
    `onnxruntime` is already imported in this process, returns whether the CUDA
    overlay is the one currently loaded (otherwise a restart is required).
    """
    if not is_pack_installed():
        return False
    base = pack_dir()
    for folder in (base / 'cuda' / 'bin', base / 'onnxruntime' / 'capi'):
        if not folder.is_dir():
            continue
        key = str(folder.resolve()).lower()
        if key in _REGISTERED_DLL_DIRS:
            continue
        _REGISTERED_DLL_DIRS.add(key)
        folder_str = str(folder)
        try:
            _DLL_HANDLES.append(os.add_dll_directory(folder_str))
        except (AttributeError, OSError):
            pass
        current_path = os.environ.get('PATH', '')
        if folder_str.lower() not in current_path.lower():
            os.environ['PATH'] = f'{folder_str}{os.pathsep}{current_path}'
    if 'onnxruntime' in sys.modules:
        return _loaded_from_overlay()
    if not any(isinstance(finder, _OnnxOverlayFinder) for finder in sys.meta_path):
        sys.meta_path.insert(0, _OnnxOverlayFinder(base))
    return True


def deactivate() -> None:
    """Remove the overlay finder after a failed import so CPU ORT can load."""
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, _OnnxOverlayFinder)]
    for name in list(sys.modules):
        if name == 'onnxruntime' or name.startswith('onnxruntime.'):
            sys.modules.pop(name, None)


# ---------------------------------------------------------------------------
# Wheel resolution + download
# ---------------------------------------------------------------------------

def _pypi_json(path: str) -> dict[str, Any]:
    req = urllib.request.Request(
        f'https://pypi.org/pypi/{path}/json',
        headers={
            'User-Agent': 'DubVibe-Studio/1.0 (VoxCPM2-ONNX-GPU)',
            'Accept': 'application/json',
        },
    )
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                body = response.read()
            if body:
                return json.loads(body.decode('utf-8'))
            last_error = RuntimeError('PyPI returned an empty response.')
        except Exception as error:  # noqa: BLE001 - retry transient proxy/CDN failures
            last_error = error
        if attempt < 2:
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'Could not read PyPI metadata for {path}: {last_error}')


def _pick_ort_wheel(files: list[dict[str, Any]]) -> dict[str, Any] | None:
    py_tag = _py_abi_tag()
    for entry in files:
        filename = str(entry.get('filename') or '')
        if not (filename.startswith('onnxruntime_gpu-') and filename.endswith('-win_amd64.whl')):
            continue
        if f'-{py_tag}-' not in filename:
            continue
        if entry.get('url') and entry.get('size'):
            return entry
    return None


def _resolve_ort_gpu_wheel(ort_version: str) -> tuple[str, str, int, str]:
    """URL, filename, size and version for onnxruntime-gpu matching this Python."""
    try:
        payload = _pypi_json(f'onnxruntime-gpu/{ort_version}')
        picked = _pick_ort_wheel(list(payload.get('urls') or []))
        if picked:
            return str(picked['url']), str(picked['filename']), int(picked['size']), str(ort_version)
    except Exception:  # noqa: BLE001 - exact version missing: fall back to newest
        pass
    payload = _pypi_json('onnxruntime-gpu')
    candidates: list[tuple[tuple[int, ...], str, dict[str, Any]]] = []
    for version, files in (payload.get('releases') or {}).items():
        if not re.fullmatch(r'\d+(?:\.\d+)+', str(version)):
            continue
        picked = _pick_ort_wheel(list(files or []))
        if picked:
            candidates.append((_version_key(str(version)), str(version), picked))
    if not candidates:
        raise RuntimeError(f'No Windows onnxruntime-gpu wheel found for Python {_py_abi_tag()}.')
    candidates.sort(key=lambda item: item[0])
    _key, resolved_version, picked = candidates[-1]
    return str(picked['url']), str(picked['filename']), int(picked['size']), resolved_version


def _resolve_nvidia_wheel(package: str, version_prefix: str) -> tuple[str, str, int]:
    """Newest stable win_amd64 wheel for an NVIDIA pip runtime package in a major line."""
    payload = _pypi_json(package)
    best: tuple[tuple[int, ...], dict[str, Any]] | None = None
    for version, files in (payload.get('releases') or {}).items():
        version_text = str(version)
        if not version_text.startswith(version_prefix) or not re.fullmatch(r'\d+(?:\.\d+)+', version_text):
            continue
        for entry in files or []:
            filename = str(entry.get('filename') or '')
            if filename.endswith('-win_amd64.whl') and entry.get('url') and entry.get('size'):
                key = _version_key(version_text)
                if best is None or key > best[0]:
                    best = (key, entry)
                break
    if best is None:
        raise RuntimeError(f'No Windows wheel found for {package} {version_prefix}x on PyPI.')
    entry = best[1]
    return str(entry['url']), str(entry['filename']), int(entry['size'])


def _stream_download_resumable(url: str, dest: Path, expected_size: int = 0, progress_cb=None) -> Path:
    """Download `url` to `dest`, resuming a partial `.part` file via HTTP Range."""
    part = dest.with_suffix(dest.suffix + '.part')
    if dest.is_file() and dest.stat().st_size > 1024:
        if expected_size <= 0 or dest.stat().st_size == expected_size:
            if progress_cb:
                progress_cb(dest.stat().st_size, expected_size or dest.stat().st_size)
            return dest
        dest.unlink(missing_ok=True)

    existing = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and existing >= expected_size:
        part.unlink(missing_ok=True)
        existing = 0

    headers = {'User-Agent': 'DubVibe-Studio/1.0 (VoxCPM2-ONNX-GPU)'}
    if existing > 0:
        headers['Range'] = f'bytes={existing}-'

    ssl_ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as response:
        status_code = getattr(response, 'status', 200)
        content_length = int(response.headers.get('Content-Length') or 0)
        if status_code == 206 and existing > 0:
            mode = 'ab'
            downloaded = existing
            total = expected_size or (existing + content_length)
        else:
            mode = 'wb'
            downloaded = 0
            total = expected_size or content_length
        with open(part, mode) as out:
            while True:
                chunk = response.read(1024 * 512)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(downloaded, total)

    actual = part.stat().st_size if part.is_file() else 0
    if expected_size > 0 and actual != expected_size:
        raise RuntimeError(f'{dest.name} download is incomplete ({actual} of {expected_size} bytes).')
    if actual <= 0:
        raise RuntimeError(f'{dest.name} download produced an empty file.')
    part.replace(dest)
    return dest


def _extract_ort_wheel(wheel_path: Path, base: Path) -> None:
    base_resolved = base.resolve()
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.infolist():
            name = member.filename
            if member.is_dir() or not name.startswith('onnxruntime/'):
                continue
            parts = Path(name).parts
            if '..' in parts or ':' in name:
                continue
            target = (base / name).resolve()
            if base_resolved not in target.parents:
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)


def _extract_nvidia_dlls(wheel_path: Path, bin_dir: Path) -> int:
    count = 0
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.infolist():
            if member.is_dir() or not member.filename.lower().endswith('.dll'):
                continue
            if '..' in Path(member.filename).parts:
                continue
            name = Path(member.filename).name
            if not name:
                continue
            target = bin_dir / name
            with archive.open(member) as source, open(target, 'wb') as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
            count += 1
    if count == 0:
        raise RuntimeError(f'{wheel_path.name} did not contain any DLLs.')
    return count


def _verify_extracted(profile: dict[str, Any]) -> None:
    base = pack_dir()
    missing: list[str] = []
    anchor = base / 'onnxruntime' / 'capi' / 'onnxruntime_providers_cuda.dll'
    if not anchor.is_file():
        missing.append('onnxruntime/capi/onnxruntime_providers_cuda.dll')
    bin_dir = base / 'cuda' / 'bin'
    for dll in profile['anchors']:
        if not (bin_dir / dll).is_file():
            missing.append(str(dll))
    if profile.get('nvrtc_glob') and not any(bin_dir.glob(str(profile['nvrtc_glob']))):
        missing.append(str(profile['nvrtc_glob']))
    if missing:
        raise RuntimeError('GPU Runtime package is incomplete — missing ' + ', '.join(missing))


def _partial_downloaded_mb() -> float:
    downloads = pack_dir() / '_downloads'
    if not downloads.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in downloads.glob('*') if f.is_file())
    return round(total / 2**20, 1)


def pack_status() -> dict[str, Any]:
    gpu = cuda_pack.nvidia_gpu_info()
    with _LOCK:
        job = _DOWNLOADS.get(PACK_ID)
    installed = is_pack_installed()
    active = is_active()

    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed:
        status = 'installed'
    elif gpu:
        status = 'available'
    else:
        status = 'unavailable'

    base = pack_dir()
    size_mb = None
    if installed:
        size_mb = round(
            sum(
                f.stat().st_size for f in base.rglob('*')
                if f.is_file() and '_downloads' not in f.relative_to(base).parts
            ) / 2**20,
            1,
        )

    total_mb = int(round(job.get('total_mb', 0))) if job and job.get('total_mb') else int(_DEFAULT_TOTAL_MB)
    partial_mb = _partial_downloaded_mb() if not installed else 0.0
    downloaded_mb = (
        round(min(float(total_mb), max(0.0, float(job.get('downloaded_mb', 0)))), 1)
        if job and status == 'downloading'
        else partial_mb
    )
    if status == 'downloading' and job:
        progress = max(0, min(100, int(job.get('progress', 0))))
    elif installed or active:
        progress = 100
    elif partial_mb > 0 and total_mb > 0:
        progress = max(1, min(99, int(partial_mb * 100 / total_mb)))
    else:
        progress = 0

    return {
        'id': PACK_ID,
        'name': NAME,
        'installed': installed,
        'active': active,
        'restart_required': installed and not active,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': total_mb,
        'size_mb': size_mb,
        'error': job.get('error') if job else None,
        'note': job.get('note') if job else None,
        'gpu': gpu,
        'path': str(base) if installed else None,
    }


def start_download() -> dict[str, Any]:
    with _LOCK:
        existing = _DOWNLOADS.get(PACK_ID)
        if existing and existing.get('status') == 'downloading':
            return dict(existing)
        if is_pack_installed():
            return {'status': 'installed', 'progress': 100}
        job: dict[str, Any] = {
            'status': 'downloading',
            'progress': 0,
            'downloaded_mb': _partial_downloaded_mb(),
            'total_mb': _DEFAULT_TOTAL_MB,
            'error': None,
            'note': 'Resolving ONNX Runtime CUDA packages...',
        }
        _DOWNLOADS[PACK_ID] = job

    def worker() -> None:
        try:
            requested_version = _ort_version()
            ort_url, ort_name, ort_size, ort_version = _resolve_ort_gpu_wheel(requested_version)
            profile = _cuda_profile(ort_version)
            wheels: list[tuple[str, str, str, int]] = []  # (kind, filename, url, size)
            wheels.append(('ort', ort_name, ort_url, ort_size))
            for package, prefix in profile['packages']:
                url, filename, size = _resolve_nvidia_wheel(package, prefix)
                wheels.append(('nvidia', filename, url, size))

            expected_total = max(1, sum(item[3] for item in wheels))
            with _LOCK:
                job['total_mb'] = round(expected_total / 2**20, 1)
                job['progress'] = 0

            downloads = _downloads_dir()
            completed = 0
            for _kind, filename, url, size in wheels:
                dest = downloads / filename

                def on_bytes(done: int, _total: int, base: int = completed, expected: int = size, name: str = filename) -> None:
                    done_total = base + min(max(0, done), expected or max(0, done))
                    pct = min(91, int(done_total * 91 / expected_total))
                    with _LOCK:
                        job['progress'] = max(job.get('progress', 0), pct)
                        job['downloaded_mb'] = round(min(float(job['total_mb']), done_total / 2**20), 1)
                        job['note'] = f'Downloading {name}...'

                _stream_download_resumable(url, dest, expected_size=size, progress_cb=on_bytes)
                completed += size
                with _LOCK:
                    job['progress'] = max(job.get('progress', 0), min(91, int(completed * 91 / expected_total)))
                    job['downloaded_mb'] = round(min(float(job['total_mb']), completed / 2**20), 1)

            base = pack_dir()
            bin_dir = cuda_bin_dir()
            with _LOCK:
                job['progress'] = 93
                job['note'] = 'Extracting ONNX Runtime (CUDA)...'
            for index, (kind, filename, _url, _size) in enumerate(wheels):
                with _LOCK:
                    job['note'] = f'Installing {filename}...'
                wheel_path = downloads / filename
                if kind == 'ort':
                    _extract_ort_wheel(wheel_path, base)
                else:
                    _extract_nvidia_dlls(wheel_path, bin_dir)
                with _LOCK:
                    job['progress'] = min(99, 93 + int((index + 1) * 6 / max(1, len(wheels))))

            _verify_extracted(profile)
            _ready_marker().write_text(
                json.dumps({
                    'py_tag': _py_abi_tag(),
                    'ort_version': ort_version,
                    'cuda_major': profile['cuda_major'],
                    'anchors': profile['anchors'],
                    'nvrtc_glob': profile['nvrtc_glob'],
                    'wheels': [item[1] for item in wheels],
                }, indent=2),
                encoding='utf-8',
            )
            shutil.rmtree(downloads, ignore_errors=True)
            with _LOCK:
                job.update(
                    status='installed',
                    progress=100,
                    downloaded_mb=float(job['total_mb']),
                    note='Installed — restart DubVibe Studio to activate GPU mode.',
                )
        except Exception as error:  # noqa: BLE001
            with _LOCK:
                job.update(
                    status='error',
                    error=hf_progress.format_download_error(
                        error,
                        downloaded_mb=float(job.get('downloaded_mb') or 0.0),
                        total_mb=float(job.get('total_mb') or 0.0),
                    ),
                    note=None,
                )

    threading.Thread(target=worker, name='download-onnx-gpu', daemon=True).start()
    return dict(job)


def delete_pack() -> None:
    with _LOCK:
        job = _DOWNLOADS.get(PACK_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete the VoxCPM2 ONNX GPU Runtime while it is downloading.')
        _DOWNLOADS.pop(PACK_ID, None)
    base = pack_dir()
    # Drop the marker first: if the process has the CUDA DLLs loaded, Windows
    # keeps those files locked until exit, but the pack is already uninstalled.
    try:
        _ready_marker().unlink(missing_ok=True)
    except OSError:
        pass
    shutil.rmtree(base / '_downloads', ignore_errors=True)
    shutil.rmtree(base, ignore_errors=True)
