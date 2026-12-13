"""On-demand CUDA PyTorch + bitsandbytes runtime for VoxCPM2 GPU acceleration.

The packaged Windows installer ships compact CPU-only PyTorch so the NSIS setup
stays well below the 2 GB limit and works on every PC. On machines with an
NVIDIA GPU, the user can download this optional runtime into:

    %LOCALAPPDATA%\\DubVibe Studio\\models\\cuda-torch\\

At startup (before `torch` is imported), `activate_cuda_torch()` places a
targeted `MetaPathFinder` ahead of PyInstaller's `FrozenImporter` so `torch`,
`torchgen`, `functorch`, and `bitsandbytes` load from the downloaded CUDA
overlay instead of the bundled CPU copy.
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
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from . import cuda_pack, hf_progress
from .providers import models_root

PACK_ID = 'voxcpm-gpu-runtime'
_TORCH_INDEX_URL = 'https://download.pytorch.org/whl/cu126/torch/'
_OVERLAY_ROOTS = frozenset({'torch', 'torchgen', 'functorch', 'bitsandbytes'})
_DEFAULT_TOTAL_MB = 2550.0

_DOWNLOADS: dict[str, dict[str, Any]] = {}
_LOCK = threading.Lock()
_DLL_HANDLES: list[Any] = []
_ACTIVATED = False


def pack_dir() -> Path:
    directory = models_root() / 'cuda-torch'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _ready_marker() -> Path:
    return pack_dir() / '.ready.json'


def _downloads_dir() -> Path:
    d = pack_dir() / '_downloads'
    d.mkdir(parents=True, exist_ok=True)
    return d


def _py_abi_tag() -> str:
    return f'cp{sys.version_info.major}{sys.version_info.minor}'


def is_pack_installed() -> bool:
    marker = _ready_marker()
    if not marker.is_file():
        return False
    base = pack_dir()
    if not (base / 'torch' / '__init__.py').is_file():
        return False
    if not (base / 'bitsandbytes' / '__init__.py').is_file():
        return False
    try:
        meta = json.loads(marker.read_text(encoding='utf-8'))
        return meta.get('py_tag') == _py_abi_tag()
    except Exception:
        return False


def is_cuda_torch_active() -> bool:
    try:
        import torch

        return bool(torch.cuda.is_available())
    except Exception:
        return False


class _CudaTorchOverlayFinder:
    """Route only torch/bitsandbytes imports to the downloaded CUDA overlay."""

    def __init__(self, overlay_dir: Path) -> None:
        self._overlay = str(overlay_dir)

    def find_spec(self, fullname: str, path=None, target=None):
        root = fullname.split('.', 1)[0]
        if root not in _OVERLAY_ROOTS:
            return None
        search_paths = [self._overlay] if path is None else list(path)
        return importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)


def activate_cuda_torch() -> bool:
    """Activate the downloaded CUDA PyTorch + bitsandbytes overlay before torch loads.

    Safe to call in both dev and frozen PyInstaller apps. No-op when not installed
    or when `torch` is already imported.
    """
    global _ACTIVATED
    if _ACTIVATED or 'torch' in sys.modules:
        return _ACTIVATED
    if not is_pack_installed():
        return False

    base = pack_dir()
    base_str = str(base)
    if base_str not in sys.path:
        sys.path.insert(0, base_str)

    # Register native CUDA DLL folders before torch/_C loads.
    dll_dirs = [base / 'torch' / 'lib', base / 'bitsandbytes', cuda_pack.cuda_bin_dir()]
    for folder in dll_dirs:
        if folder.is_dir():
            folder_str = str(folder)
            if hasattr(os, 'add_dll_directory'):
                try:
                    _DLL_HANDLES.append(os.add_dll_directory(folder_str))
                except OSError:
                    pass
            current_path = os.environ.get('PATH', '')
            if folder_str not in current_path:
                os.environ['PATH'] = f'{folder_str};{current_path}'

    if not any(isinstance(f, _CudaTorchOverlayFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _CudaTorchOverlayFinder(base))
    _ACTIVATED = True
    return True


def _version_tuple(version: str) -> tuple[int, ...]:
    nums = re.findall(r'\d+', version.split('+', 1)[0])
    return tuple(int(n) for n in nums[:4])


def _resolve_torch_cu126_wheel() -> tuple[str, str]:
    """Return (url, filename) for the newest cu126 win_amd64 torch wheel matching this Python."""
    py_tag = _py_abi_tag()
    ssl_ctx = ssl.create_default_context()
    req = urllib.request.Request(_TORCH_INDEX_URL, headers={'User-Agent': 'DubVibe-Studio/1.0'})
    with urllib.request.urlopen(req, timeout=60, context=ssl_ctx) as resp:
        html = resp.read().decode('utf-8', errors='replace')

    # Match href links like torch-2.7.1%2Bcu126-cp312-cp312-win_amd64.whl
    pattern = re.compile(r'href="([^"]+)"', re.IGNORECASE)
    best: tuple[tuple[int, ...], str, str] | None = None
    for href in pattern.findall(html):
        clean_href = href.split('#', 1)[0]
        filename = urllib.parse.unquote(clean_href.rsplit('/', 1)[-1])
        if not filename.endswith(f'-{py_tag}-{py_tag}-win_amd64.whl'):
            continue
        if '+cu126-' not in filename:
            continue
        m = re.match(r'^torch-([0-9]+\.[0-9]+\.[0-9]+)\+cu126-', filename)
        if not m:
            continue
        ver = _version_tuple(m.group(1))
        # Stay in PyTorch 2.6..2.14 range compatible with bitsandbytes & voxcpm.
        if ver < (2, 6, 0) or ver >= (3, 0, 0):
            continue
        full_url = urllib.parse.urljoin(_TORCH_INDEX_URL, clean_href)
        if best is None or ver > best[0]:
            best = (ver, full_url, filename)
    if best is None:
        raise RuntimeError(f'No CUDA 12.6 PyTorch wheel found for Python {py_tag} on Windows.')
    return best[1], best[2]


def _resolve_bitsandbytes_wheel() -> tuple[str, str]:
    url, _ = cuda_pack._wheel_download_url('bitsandbytes')
    filename = urllib.parse.unquote(url.rsplit('/', 1)[-1])
    return url, filename


def _stream_download_resumable(url: str, dest: Path, progress_cb=None) -> Path:
    """Download `url` to `dest` supporting HTTP Range resume for multi-GB wheels."""
    part = dest.with_suffix(dest.suffix + '.part')
    if dest.is_file() and dest.stat().st_size > 1024 * 1024:
        return dest

    existing = part.stat().st_size if part.is_file() else 0
    headers = {'User-Agent': 'DubVibe-Studio/1.0'}
    if existing > 0:
        headers['Range'] = f'bytes={existing}-'

    ssl_ctx = ssl.create_default_context()
    req = urllib.request.Request(url, headers=headers)
    with urllib.request.urlopen(req, timeout=120, context=ssl_ctx) as resp:
        status_code = getattr(resp, 'status', 200)
        content_len = int(resp.headers.get('Content-Length') or 0)
        if status_code == 206 and existing > 0:
            mode = 'ab'
            total = existing + content_len
            downloaded = existing
        else:
            mode = 'wb'
            total = content_len
            downloaded = 0

        with open(part, mode) as out:
            while True:
                chunk = resp.read(1024 * 512)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if progress_cb:
                    progress_cb(downloaded, total)

    part.replace(dest)
    return dest


def _extract_wheel(wheel_path: Path, dest_dir: Path, keep_prefixes: tuple[str, ...]) -> None:
    with zipfile.ZipFile(wheel_path) as zf:
        for member in zf.namelist():
            if not any(member.startswith(prefix) for prefix in keep_prefixes):
                continue
            if member.endswith('/'):
                continue
            target = dest_dir / member
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, open(target, 'wb') as out:
                shutil.copyfileobj(src, out)


def _partial_downloaded_mb() -> float:
    dl = _downloads_dir()
    if not dl.is_dir():
        return 0.0
    total = sum(f.stat().st_size for f in dl.glob('*') if f.is_file())
    return round(total / 2**20, 1)


def pack_status() -> dict[str, Any]:
    gpu = cuda_pack.nvidia_gpu_info()
    with _LOCK:
        job = _DOWNLOADS.get(PACK_ID)
    installed = is_pack_installed()
    cuda_active = is_cuda_torch_active()

    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif installed or cuda_active:
        status = 'installed'
    elif gpu:
        status = 'available'
    else:
        status = 'unavailable'

    base = pack_dir()
    size_mb = None
    if installed:
        size_mb = round(sum(f.stat().st_size for f in base.rglob('*') if f.is_file()) / 2**20, 1)

    total_mb = int(round(job.get('total_mb', 0))) if job and job.get('total_mb') else int(_DEFAULT_TOTAL_MB)
    partial_mb = _partial_downloaded_mb() if not installed else 0.0
    downloaded_mb = (
        round(min(float(total_mb), max(0.0, float(job.get('downloaded_mb', 0)))), 1)
        if job and status == 'downloading'
        else partial_mb
    )
    if status == 'downloading' and job:
        progress = max(0, min(100, int(job.get('progress', 0))))
    elif installed or cuda_active:
        progress = 100
    elif partial_mb > 0 and total_mb > 0:
        progress = max(1, min(99, int(partial_mb * 100 / total_mb)))
    else:
        progress = 0

    return {
        'id': PACK_ID,
        'name': 'VoxCPM2 GPU Runtime (CUDA PyTorch + 4-bit)',
        'installed': installed or cuda_active,
        'active': cuda_active,
        'restart_required': installed and not cuda_active,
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
        if is_pack_installed() or is_cuda_torch_active():
            return {'status': 'installed', 'progress': 100}
        job: dict[str, Any] = {
            'status': 'downloading',
            'progress': 0,
            'downloaded_mb': _partial_downloaded_mb(),
            'total_mb': _DEFAULT_TOTAL_MB,
            'error': None,
            'note': 'Resolving CUDA PyTorch & bitsandbytes wheels...',
        }
        _DOWNLOADS[PACK_ID] = job

    def worker() -> None:
        try:
            torch_url, torch_name = _resolve_torch_cu126_wheel()
            bnb_url, bnb_name = _resolve_bitsandbytes_wheel()
            dl = _downloads_dir()
            torch_whl = dl / torch_name
            bnb_whl = dl / bnb_name

            def on_torch_bytes(done: int, total: int) -> None:
                tot_mb = (total / 2**20) + 45.0 if total else _DEFAULT_TOTAL_MB
                done_mb = done / 2**20
                pct = min(88, int((done / total) * 88)) if total else 0
                with _LOCK:
                    job['total_mb'] = round(tot_mb, 1)
                    job['downloaded_mb'] = round(done_mb, 1)
                    job['progress'] = pct
                    job['note'] = f'Downloading {torch_name}...'

            _stream_download_resumable(torch_url, torch_whl, progress_cb=on_torch_bytes)

            torch_mb = torch_whl.stat().st_size / 2**20

            def on_bnb_bytes(done: int, total: int) -> None:
                done_mb = torch_mb + (done / 2**20)
                pct = 88 + (min(7, int((done / total) * 7)) if total else 0)
                with _LOCK:
                    job['downloaded_mb'] = round(done_mb, 1)
                    job['progress'] = pct
                    job['note'] = f'Downloading {bnb_name}...'

            _stream_download_resumable(bnb_url, bnb_whl, progress_cb=on_bnb_bytes)

            base = pack_dir()
            with _LOCK:
                job['progress'] = 96
                job['note'] = 'Extracting CUDA PyTorch runtime...'
            _extract_wheel(torch_whl, base, ('torch/', 'torchgen/', 'functorch/'))

            with _LOCK:
                job['progress'] = 98
                job['note'] = 'Extracting bitsandbytes 4-bit runtime...'
            _extract_wheel(bnb_whl, base, ('bitsandbytes/',))

            _ready_marker().write_text(
                json.dumps({
                    'py_tag': _py_abi_tag(),
                    'torch_wheel': torch_name,
                    'bitsandbytes_wheel': bnb_name,
                }, indent=2),
                encoding='utf-8',
            )
            shutil.rmtree(dl, ignore_errors=True)
            with _LOCK:
                job['status'] = 'installed'
                job['progress'] = 100
                job['note'] = 'Installed — restart DubVibe Studio to activate GPU mode.'
        except Exception as error:  # noqa: BLE001
            with _LOCK:
                job['status'] = 'error'
                job['error'] = hf_progress.friendly_error(error)
                job['note'] = None

    threading.Thread(target=worker, name='download-voxcpm-gpu', daemon=True).start()
    return dict(job)


def delete_pack() -> None:
    with _LOCK:
        job = _DOWNLOADS.get(PACK_ID)
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete while the VoxCPM GPU Runtime is downloading.')
        _DOWNLOADS.pop(PACK_ID, None)
    base = pack_dir()
    if base.is_dir():
        shutil.rmtree(base, ignore_errors=True)
