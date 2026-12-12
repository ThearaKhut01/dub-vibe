"""CPU/NVIDIA llama.cpp selection: the same app must run Qwen on both.

The bundle ships a CPU build (works on every laptop). An NVIDIA machine may
download the CUDA build, which is selected before llama_cpp is imported.
"""
from __future__ import annotations

import zipfile
from pathlib import Path

import pytest

from backend.app import llama_backend


@pytest.fixture(autouse=True)
def _reset_choice():
    llama_backend.reset()
    yield
    llama_backend.reset()


def _fake_cpu_lib(tmp_path: Path) -> Path:
    lib = tmp_path / 'cpu-lib'
    lib.mkdir()
    (lib / 'llama.dll').write_bytes(b'fake llama')
    return lib


def test_cuda_wheel_url_matches_the_installed_version(monkeypatch):
    monkeypatch.setattr(llama_backend, 'llama_version', lambda: '0.3.32')
    assert llama_backend.cuda_wheel_url() == (
        'https://github.com/abetlen/llama-cpp-python/releases/download/'
        'v0.3.32-cu124/llama_cpp_python-0.3.32-py3-none-win_amd64.whl'
    )


def test_cpu_is_used_on_a_laptop_without_nvidia(monkeypatch, tmp_path):
    lib = _fake_cpu_lib(tmp_path)
    monkeypatch.setattr(llama_backend, 'cpu_lib_dir', lambda: lib)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: False)
    monkeypatch.setattr(llama_backend, 'cuda_backend_installed', lambda: False)
    choice = llama_backend.prepare()
    assert choice['backend'] == 'cpu'
    assert choice['lib_dir'] == str(lib)
    assert 'LLAMA_CPP_LIB_PATH' not in __import__('os').environ


def test_cuda_is_used_when_gpu_and_backend_are_present(monkeypatch, tmp_path):
    lib = _fake_cpu_lib(tmp_path)
    cuda = tmp_path / 'cuda-lib'
    cuda.mkdir()
    monkeypatch.setattr(llama_backend, 'cpu_lib_dir', lambda: lib)
    monkeypatch.setattr(llama_backend, 'cuda_backend_dir', lambda version=None: cuda)
    monkeypatch.setattr(llama_backend, 'cuda_backend_installed', lambda: True)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: True)
    monkeypatch.setattr(llama_backend, '_runtime_ready', lambda: (True, []))
    choice = llama_backend.prepare()
    assert choice['backend'] == 'cuda'
    assert choice['lib_dir'] == str(cuda)
    assert __import__('os').environ['LLAMA_CPP_LIB_PATH'] == str(cuda)


def test_broken_cuda_backend_falls_back_to_cpu_with_the_reason(monkeypatch, tmp_path):
    lib = _fake_cpu_lib(tmp_path)
    cuda = tmp_path / 'cuda-lib'
    cuda.mkdir()
    monkeypatch.setattr(llama_backend, 'cpu_lib_dir', lambda: lib)
    monkeypatch.setattr(llama_backend, 'cuda_backend_dir', lambda version=None: cuda)
    monkeypatch.setattr(llama_backend, 'cuda_backend_installed', lambda: True)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: True)
    monkeypatch.setattr(
        llama_backend, '_runtime_ready',
        lambda: (False, ['nvcuda.dll']),
    )
    choice = llama_backend.prepare()
    assert choice['backend'] == 'cpu'
    assert 'nvcuda.dll' in (choice['reason'] or '')
    assert 'LLAMA_CPP_LIB_PATH' not in __import__('os').environ


def test_force_cpu_wins_after_a_failed_cuda_import(monkeypatch, tmp_path):
    lib = _fake_cpu_lib(tmp_path)
    cuda = tmp_path / 'cuda-lib'
    cuda.mkdir()
    monkeypatch.setattr(llama_backend, 'cpu_lib_dir', lambda: lib)
    monkeypatch.setattr(llama_backend, 'cuda_backend_dir', lambda version=None: cuda)
    monkeypatch.setattr(llama_backend, 'cuda_backend_installed', lambda: True)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: True)
    monkeypatch.setattr(llama_backend, '_runtime_ready', lambda: (True, []))
    assert llama_backend.prepare()['backend'] == 'cuda'
    llama_backend.force_cpu()
    choice = llama_backend.prepare()
    assert choice['backend'] == 'cpu'
    assert 'LLAMA_CPP_LIB_PATH' not in __import__('os').environ
    assert 'failed earlier' in (choice['reason'] or '')


def test_cuda_download_keeps_only_the_backend_dlls(tmp_path):
    wheel = tmp_path / 'build.whl'
    with zipfile.ZipFile(wheel, 'w') as archive:
        archive.writestr('llama_cpp/lib/llama.dll', b'llama')
        archive.writestr('llama_cpp/lib/ggml-cuda.dll', b'cuda')
        archive.writestr('llama_cpp/lib/README.md', b'notes')
        archive.writestr('llama_cpp/llama.py', b'python')
    target = tmp_path / 'out'
    llama_backend._extract_lib_dlls(wheel, target)
    assert sorted(path.name for path in target.iterdir()) == ['ggml-cuda.dll', 'llama.dll']


def test_gpu_pack_also_installs_the_cuda_runtime_llama_needs():
    from backend.app import cuda_pack

    assert 'cudart' in cuda_pack._PACK_WHEELS
    _, anchor, subdir = cuda_pack._PACK_WHEELS['cudart']
    assert anchor == 'cudart64_12.dll'
    assert subdir == 'nvidia/cuda_runtime/bin'


def test_gpu_pack_start_download_unpacks_all_wheel_entries(monkeypatch, tmp_path):
    from backend.app import cuda_pack

    bin_dir = tmp_path / 'cuda' / 'bin'
    bin_dir.mkdir(parents=True)
    monkeypatch.setattr(cuda_pack, 'cuda_bin_dir', lambda: bin_dir)
    monkeypatch.setattr(cuda_pack, '_copy_installed_runtime', lambda *args: False)
    monkeypatch.setattr(cuda_pack, '_wheel_download_url', lambda pkg: (f'https://example.test/{pkg}.whl', 1024))

    def fake_extract(url, dest_dir, wanted_subdir, wanted_dll, **kwargs):
        (dest_dir / wanted_dll).write_bytes(b'dll')

    monkeypatch.setattr(cuda_pack, '_download_and_extract', fake_extract)
    monkeypatch.setattr(cuda_pack, 'activate_dll_search_path', lambda: None)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: False)
    cuda_pack._DOWNLOADS.clear()

    class SyncThread:
        def __init__(self, target, **kwargs):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(cuda_pack.threading, 'Thread', SyncThread)
    job = cuda_pack.start_download()
    assert job['status'] == 'installed', job.get('error')
    assert cuda_pack.is_pack_installed()


def test_gpu_pack_progress_never_exceeds_100_and_not_installed_mid_download(monkeypatch, tmp_path):
    from backend.app import cuda_pack

    bin_dir = tmp_path / 'cuda' / 'bin'
    bin_dir.mkdir(parents=True)
    monkeypatch.setattr(cuda_pack, 'cuda_bin_dir', lambda: bin_dir)
    monkeypatch.setattr(cuda_pack, 'nvidia_gpu_info', lambda: {'name': 'GTX 1650', 'vram_gb': 4.0})
    monkeypatch.setattr(cuda_pack, '_copy_installed_runtime', lambda *args: False)
    mb = 1024 * 1024
    monkeypatch.setattr(cuda_pack, '_wheel_download_url', lambda pkg: (f'https://example.test/{pkg}.whl', 10 * mb))
    monkeypatch.setattr(cuda_pack, 'activate_dll_search_path', lambda: None)
    monkeypatch.setattr(llama_backend, 'has_nvidia_gpu', lambda: True)
    monkeypatch.setattr(llama_backend, 'cuda_backend_installed', lambda: False)
    monkeypatch.setattr(llama_backend, 'cuda_wheel_size_bytes', lambda version=None: 500 * mb)

    observed_statuses: list[dict] = []

    def fake_extract(url, dest_dir, wanted_subdir, wanted_dll, bytes_cb=None, **kwargs):
        if bytes_cb:
            bytes_cb(5 * mb, 10 * mb)
            observed_statuses.append(cuda_pack.pack_status())
            bytes_cb(10 * mb, 10 * mb)
            observed_statuses.append(cuda_pack.pack_status())
        (dest_dir / wanted_dll).write_bytes(b'dll')
        return 10 * mb

    def fake_llama_download(progress_cb=None, bytes_cb=None):
        # At this point the 3 runtime DLLs are already on disk, so is_pack_installed()
        # is True — pack_status() must STILL report installed=False while downloading!
        for pct in (10.0, 50.0, 99.0, 100.0):
            done = int(500 * mb * (pct / 100.0))
            if bytes_cb:
                bytes_cb(done, 500 * mb)
            if progress_cb:
                progress_cb(pct)
            observed_statuses.append(cuda_pack.pack_status())

    monkeypatch.setattr(cuda_pack, '_download_and_extract', fake_extract)
    monkeypatch.setattr(llama_backend, 'download_cuda_backend', fake_llama_download)
    cuda_pack._DOWNLOADS.clear()

    class SyncThread:
        def __init__(self, target, **kwargs):
            self._target = target

        def start(self):
            self._target()

    monkeypatch.setattr(cuda_pack.threading, 'Thread', SyncThread)
    job = cuda_pack.start_download()
    assert job['status'] == 'installed', job.get('error')
    assert job['progress'] == 100

    assert observed_statuses, 'Expected mid-download snapshots'
    prev_pct = 0
    prev_mb = 0.0
    for snap in observed_statuses:
        assert snap['status'] == 'downloading'
        assert snap['installed'] is False, 'Must not claim pack installed while still downloading'
        assert 0 <= snap['progress'] <= 99, f"Out-of-range progress: {snap['progress']}%"
        assert snap['progress'] >= prev_pct
        assert snap['downloaded_mb'] >= prev_mb
        assert snap['downloaded_mb'] <= snap['total_mb']
        assert snap['total_mb'] == 530  # 3 * 10 MB + 500 MB
        prev_pct = snap['progress']
        prev_mb = snap['downloaded_mb']

    final = cuda_pack.pack_status()
    assert final['status'] == 'installed'
    assert final['installed'] is True
    assert final['progress'] == 100
