"""NVIDIA GPU acceleration pack for Faster-Whisper (ctranslate2).

The desktop/web bundle ships CPU-only inference. On machines with an NVIDIA
GPU, the user can download the GPU Acceleration Pack: the cuBLAS + cuDNN
runtime DLLs (CUDA 12) that ctranslate2 needs to run Whisper on the GPU.
The pack is stored under the shared model root:

    %LOCALAPPDATA%\\DubVibe Studio\\models\\cuda\\bin\\

and is activated by registering that folder on the DLL search path before
ctranslate2 loads. Everything degrades gracefully: without the pack (or
without an NVIDIA GPU) transcription simply runs on CPU.

The DLLs are fetched from the official NVIDIA pip wheels on PyPI and
extracted — versions are resolved at download time so they track CUDA 12
updates instead of being hard-coded.
"""
from __future__ import annotations

import json
import shutil
import ssl
import threading
import urllib.request
import zipfile
from pathlib import Path

from .providers import models_root

# ctranslate2 4.x requires cuDNN 9 + CUDA 12 (cublas); the CUDA llama.cpp
# backend also needs cudart. These PyPI packages are NVIDIA's own
# redistributions of those runtimes for Windows.
_PACK_WHEELS = {
    'cublas': ('nvidia-cublas-cu12', 'cublas64_12.dll', 'nvidia/cublas/bin'),
    'cudnn': ('nvidia-cudnn-cu12', 'cudnn64_9.dll', 'nvidia/cudnn/bin'),
    'cudart': ('nvidia-cuda-runtime-cu12', 'cudart64_12.dll', 'nvidia/cuda_runtime/bin'),
}
# The first 55 % of the bar is the CUDA runtime; the rest is the CUDA build of
# llama.cpp (Qwen translation), downloaded only when an NVIDIA GPU is present.
_RUNTIME_SPAN = 55.0
_DEFAULT_TOTAL_MB = 1700.0

_DOWNLOADS: dict[str, dict] = {}
_LOCK = threading.Lock()


def cuda_bin_dir() -> Path:
    directory = models_root() / 'cuda' / 'bin'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def is_pack_installed() -> bool:
    bin_dir = cuda_bin_dir()
    return all((bin_dir / dll).is_file() for _, dll, _ in _PACK_WHEELS.values())


def nvidia_gpu_info() -> dict | None:
    """Detect an NVIDIA GPU via the driver's nvidia-smi (works without torch)."""
    import subprocess

    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,memory.total', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10,
        )
        if result.returncode != 0:
            return None
        first = result.stdout.strip().splitlines()[0]
        name, mb = [part.strip() for part in first.split(',')]
        return {'name': name, 'vram_gb': round(float(mb) / 1024, 1)}
    except Exception:
        return None


def pack_status() -> dict:
    gpu = nvidia_gpu_info()
    with _LOCK:
        job = _DOWNLOADS.get('cuda-gpu-pack')
    runtime_installed = is_pack_installed()
    if job and job.get('status') == 'downloading':
        status = 'downloading'
    elif job and job.get('status') == 'error':
        status = 'error'
    elif runtime_installed:
        status = 'installed'
    elif gpu:
        status = 'available'   # NVIDIA present: the pack can be used
    else:
        status = 'unavailable' # no NVIDIA GPU: pack would do nothing
    # Never report installed=True while the pack is still downloading (e.g. while
    # the Qwen CUDA backend is downloading after the runtime DLLs finished).
    installed = runtime_installed and status == 'installed'
    bin_dir = cuda_bin_dir()
    size_mb = None
    if installed:
        runtime_mb = sum(f.stat().st_size for f in bin_dir.rglob('*') if f.is_file()) / 2**20
        try:
            from . import llama_backend

            llama_mb = llama_backend.cuda_backend_size_mb() or 0.0
        except Exception:
            llama_mb = 0.0
        size_mb = round(runtime_mb + llama_mb, 1)
    raw_progress = job.get('progress', 0) if job else (100 if installed else 0)
    progress = max(0, min(100, int(raw_progress)))
    total_mb = int(round(job.get('total_mb', 0))) if job and job.get('total_mb') else int(_DEFAULT_TOTAL_MB)
    downloaded_mb = round(min(float(total_mb), max(0.0, float(job.get('downloaded_mb', 0)))), 1) if job else 0.0
    return {
        'id': 'cuda-gpu-pack',
        'name': 'GPU Acceleration Pack (NVIDIA CUDA 12)',
        'installed': installed,
        'status': status,
        'progress': progress,
        'downloaded_mb': downloaded_mb,
        'total_mb': total_mb,
        'error': job.get('error') if job else None,
        'note': job.get('note') if job else None,
        'size_mb': size_mb,
        'path': str(bin_dir) if installed else None,
        'gpu': gpu,
    }


def _version_key(version: str):
    try:
        from packaging.version import parse

        return parse(version)
    except Exception:
        return tuple(int(part) if part.isdigit() else 0 for part in version.split('.'))


def _wheel_download_url(package: str) -> tuple[str, int]:
    """Highest-version win_amd64 wheel URL + size for an NVIDIA runtime package.

    PyPI's releases mapping is unordered, so "first match" can return an
    ancient wheel with a different DLL layout — always pick the newest.
    """
    with urllib.request.urlopen(f'https://pypi.org/pypi/{package}/json', timeout=60) as response:
        payload = json.loads(response.read().decode('utf-8'))
    best = None
    for version, release_files in payload.get('releases', {}).items():
        for entry in release_files:
            if not entry.get('filename', '').endswith('win_amd64.whl'):
                continue
            key = _version_key(version)
            if best is None or key > best[0]:
                best = (key, entry['url'], int(entry.get('size') or 0))
    if best is None:
        raise RuntimeError(f'No Windows wheel found for {package}')
    return best[1], best[2]


def _download_and_extract(url: str, dest_dir: Path, wanted_subdir: str, wanted_dll: str,
                          base_fraction: float = 0.0, span: float = 100.0,
                          progress_cb=None, bytes_cb=None) -> int:
    ssl_context = ssl.create_default_context()
    with urllib.request.urlopen(url, timeout=120, context=ssl_context) as response:
        total = int(response.headers.get('Content-Length') or 0)
        wheel_path = dest_dir / 'pack-download.whl'
        downloaded = 0
        with open(wheel_path, 'wb') as out:
            while True:
                chunk = response.read(1024 * 512)
                if not chunk:
                    break
                out.write(chunk)
                downloaded += len(chunk)
                if bytes_cb:
                    bytes_cb(downloaded, total)
                if progress_cb and total:
                    progress_cb(base_fraction + span * min(1.0, downloaded / total))
    with zipfile.ZipFile(wheel_path) as archive:
        for member in archive.namelist():
            if member.startswith(wanted_subdir) and member.endswith('.dll'):
                target = dest_dir / Path(member).name
                with archive.open(member) as source, open(target, 'wb') as out:
                    shutil.copyfileobj(source, out)
    wheel_path.unlink(missing_ok=True)
    # Sanity check: the pack is only complete when the anchor DLL is present.
    if not (dest_dir / wanted_dll).is_file():
        raise RuntimeError(f'{wanted_dll} was not found in the downloaded package')
    return downloaded or total


def _copy_installed_runtime(dest_dir: Path, wanted_subdir: str, wanted_dll: str) -> bool:
    """Reuse DLLs already present in this Python environment's site-packages when available."""
    import sys

    candidates = [Path(sys.prefix) / 'Lib' / 'site-packages' / Path(wanted_subdir)]
    for src_dir in candidates:
        if not (src_dir / wanted_dll).is_file():
            continue
        copied = False
        for dll in src_dir.glob('*.dll'):
            shutil.copy2(dll, dest_dir / dll.name)
            copied = True
        if copied and (dest_dir / wanted_dll).is_file():
            return True
    return False


def start_download() -> dict:
    with _LOCK:
        job = _DOWNLOADS.get('cuda-gpu-pack')
        if job and job.get('status') == 'downloading':
            return job
        if is_pack_installed():
            return {'status': 'installed', 'progress': 100}
        job = {
            'status': 'downloading',
            'progress': 0,
            'downloaded_mb': 0.0,
            'total_mb': int(_DEFAULT_TOTAL_MB),
            'error': None,
            'note': None,
        }
        _DOWNLOADS['cuda-gpu-pack'] = job

    def worker() -> None:
        try:
            from . import llama_backend

            bin_dir = cuda_bin_dir()
            pending_runtime: list[tuple[str, str, int, str, str]] = []
            for package, anchor_dll, wheel_subdir in _PACK_WHEELS.values():
                if _copy_installed_runtime(bin_dir, wheel_subdir, anchor_dll):
                    continue
                url, size_bytes = _wheel_download_url(package)
                pending_runtime.append((package, url, max(1, int(size_bytes)), wheel_subdir, anchor_dll))

            need_llama_cuda = llama_backend.has_nvidia_gpu() and not llama_backend.cuda_backend_installed()
            llama_expected_bytes = llama_backend.cuda_wheel_size_bytes() if need_llama_cuda else 0

            total_bytes = sum(item[2] for item in pending_runtime) + llama_expected_bytes
            if total_bytes > 0:
                job['total_mb'] = max(1, int(round(total_bytes / 2**20)))
            else:
                job['total_mb'] = 1

            completed_bytes = 0

            def update_bytes(current_item_done: int, current_item_total: int = 0, expected_item_bytes: int = 0) -> None:
                nonlocal total_bytes
                if current_item_total > 0 and expected_item_bytes > 0 and current_item_total != expected_item_bytes:
                    total_bytes = max(1, total_bytes - expected_item_bytes + current_item_total)
                    job['total_mb'] = max(1, int(round(total_bytes / 2**20)))
                done_now = completed_bytes + max(0, current_item_done)
                pct = int(done_now * 100 / total_bytes) if total_bytes > 0 else 99
                job.update(
                    progress=max(0, min(99, pct)),
                    downloaded_mb=round(min(float(job['total_mb']), done_now / 2**20), 1),
                )

            span = _RUNTIME_SPAN / max(1, len(pending_runtime))
            for index, (_package, url, size_bytes, wheel_subdir, anchor_dll) in enumerate(pending_runtime):
                expected = size_bytes
                actual = _download_and_extract(
                    url,
                    bin_dir,
                    wheel_subdir,
                    anchor_dll,
                    base_fraction=index * span,
                    span=span,
                    bytes_cb=lambda done, total, expected=expected: update_bytes(done, total, expected),
                )
                completed_bytes += actual if actual and actual > 0 else expected
                update_bytes(0)

            if not is_pack_installed():
                raise RuntimeError('Pack extraction did not produce the required DLLs')
            activate_dll_search_path()  # usable immediately, no restart needed

            # Qwen3 4B translates on the GPU with the matching CUDA llama.cpp
            # build. It is the same optional download, so fetch it here; a
            # failure leaves Whisper acceleration working and Qwen on CPU.
            if need_llama_cuda:
                try:
                    expected_llama = llama_expected_bytes

                    def on_llama_progress(pct_0_to_100: float) -> None:
                        # Fallback when bytes_cb isn't used by a caller/mock: pct_0_to_100 is 0..100.
                        clamped = max(0.0, min(100.0, float(pct_0_to_100)))
                        est_done = int(expected_llama * (clamped / 100.0))
                        update_bytes(est_done)

                    llama_backend.download_cuda_backend(
                        progress_cb=on_llama_progress,
                        bytes_cb=lambda done, total: update_bytes(done, total, expected_llama),
                    )
                    from . import qwen_local

                    qwen_local.forget_backend()
                except Exception as error:  # noqa: BLE001
                    job['note'] = f'Qwen GPU backend not installed: {error}'

            job.update(
                status='installed',
                progress=100,
                downloaded_mb=float(job['total_mb']),
            )
        except Exception as error:  # noqa: BLE001
            from . import hf_progress

            err_text = hf_progress.format_download_error(
                error,
                downloaded_mb=float(job.get('downloaded_mb', 0) or 0),
                total_mb=float(job.get('total_mb', 0) or 0),
            )
            job.update(status='error', error=err_text)

    threading.Thread(target=worker, name='download-cuda-pack', daemon=True).start()
    return job


def delete_pack() -> None:
    with _LOCK:
        job = _DOWNLOADS.get('cuda-gpu-pack')
        if job and job.get('status') == 'downloading':
            raise ValueError('Cannot delete the pack while it is downloading.')
        _DOWNLOADS.pop('cuda-gpu-pack', None)
    bin_dir = cuda_bin_dir()
    llama_cuda_root = bin_dir.parent.parent / 'llama-cuda'
    if bin_dir.exists():
        shutil.rmtree(bin_dir.parent, ignore_errors=True)
    if llama_cuda_root.exists():
        shutil.rmtree(llama_cuda_root, ignore_errors=True)
    try:
        from . import qwen_local

        qwen_local.forget_backend()
    except Exception:
        pass


def activate_dll_search_path() -> None:
    """Register the pack's DLL folder for this process (call once at startup)."""
    if is_pack_installed():
        import os

        bin_dir = str(cuda_bin_dir())
        os.environ['PATH'] = bin_dir + os.pathsep + os.environ.get('PATH', '')
        try:
            os.add_dll_directory(bin_dir)
        except Exception:
            pass
