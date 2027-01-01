"""Built-in streaming ONNX BGM / Vocal Splitter for DubVibe.

Runs directly on onnxruntime (zero PyTorch required for the default path) with
three selectable modes plus optional PyTorch Demucs fallback:

  * ``studio`` (best quality):
      - GPU (CUDA / DirectML via onnxruntime): HTDemucs v4 (``htdemucs.onnx``, MIT)
        with automatic driver sanity test ``||mix - vocals - rest||^2 <= 0.25 ||mix||^2``
        and speed benchmark against CPU.
      - CPU: SCNet 4-stem (``scnet.onnx``, MIT) — ~4x faster than HTDemucs on CPU
        while keeping studio vocal removal and yielding 3 stems
        (``voices`` + ``music`` + exact phase-complement ``sfx``).
  * ``light`` (slow PCs):
      - Spleeter 2-stems (``vocals.onnx`` + ``accompaniment.onnx``, MIT) on CPU
        with high-frequency sibilance mask extension above 11 kHz.
  * ``auto``:
      - Picks the best engine available and fast enough for this PC
        (``studio`` -> ``demucs`` -> ``light``), resuming mid-run on CPU from
        ``.part`` progress if a GPU fails halfway through a long movie.
  * ``demucs``:
      - Delegates to the existing PyTorch HTDemucs 4-stem module (``demucs_local``).

Audio is extracted with sync-safe timestamp repair
(``aresample=async=1000:min_hard_comp=0.100000:first_pts=0``) and processed
segment-by-segment into streaming WAV ``.part`` files so multi-hour movies use
minimal RAM.
"""
from __future__ import annotations

import logging
import os
import shutil
import struct
import subprocess
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .providers import get_app_root, models_root

logger = logging.getLogger(__name__)

SAMPLE_RATE = 44100
HOP = 1024
FADE = 8192
FAST_REALTIME_FACTOR = 5.0  # GPU must run >= 5x real-time to be picked without checking CPU

VALID_SPLITTER_ENGINES = ('auto', 'studio', 'light', 'demucs')

_MODEL_FILES = {
    'htdemucs': 'htdemucs.onnx',
    'scnet': 'scnet.onnx',
    'spleeter_vocals': 'vocals.onnx',
    'spleeter_accompaniment': 'accompaniment.onnx',
}


# ---------------------------------------------------------------------------
# Model discovery & status
# ---------------------------------------------------------------------------

def splitter_models_dir() -> Path:
    """DubVibe's managed ONNX splitter model folder inside the shared store."""
    directory = models_root() / 'bgm-splitter'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _candidate_model_dirs() -> list[tuple[str, Path]]:
    dirs: list[tuple[str, Path]] = []
    env_dir = (os.environ.get('DUBVIBE_SPLITTER_MODELS_DIR') or '').strip()
    if env_dir:
        dirs.append(('env', Path(env_dir)))
    dirs.append(('dubvibe', models_root() / 'bgm-splitter'))
    dirs.append(('bundled', get_app_root() / 'backend' / 'assets' / 'splitter'))
    local_app = os.environ.get('LOCALAPPDATA')
    if local_app:
        # Read-only discovery of open-source MIT ONNX splitter weights if already present on the PC.
        dirs.append(('local_shared', Path(local_app) / 'Programs' / 'TurboDubber' / 'resources' / 'bin' / 'splitter'))
    return dirs


def find_model_file(filename: str) -> tuple[Path | None, str | None]:
    """Locate an ONNX splitter model file and report its source label."""
    for source, directory in _candidate_model_dirs():
        candidate = directory / filename
        if candidate.is_file() and candidate.stat().st_size > 1024:
            return candidate, source
    return None, None


def import_shared_models_to_store() -> list[str]:
    """Copy discovered local MIT ONNX splitter models into DubVibe's own model store."""
    target_dir = splitter_models_dir()
    copied: list[str] = []
    for filename in _MODEL_FILES.values():
        dest = target_dir / filename
        if dest.is_file() and dest.stat().st_size > 1024:
            continue
        found, source = find_model_file(filename)
        if found is not None and source != 'dubvibe':
            tmp = dest.with_suffix('.onnx.part')
            shutil.copy2(found, tmp)
            os.replace(tmp, dest)
            copied.append(filename)
    return copied


def has_studio_models() -> bool:
    scnet, _ = find_model_file(_MODEL_FILES['scnet'])
    htdemucs, _ = find_model_file(_MODEL_FILES['htdemucs'])
    return scnet is not None or htdemucs is not None


def has_light_models() -> bool:
    voc, _ = find_model_file(_MODEL_FILES['spleeter_vocals'])
    acc, _ = find_model_file(_MODEL_FILES['spleeter_accompaniment'])
    return voc is not None and acc is not None


def available_gpu_providers() -> list[str]:
    """Return available GPU ONNX ExecutionProviders in preference order."""
    try:
        import onnxruntime as ort

        providers = ort.get_available_providers()
    except Exception:
        return []
    preferred: list[str] = []
    for name in ('CUDAExecutionProvider', 'DmlExecutionProvider'):
        if name in providers:
            preferred.append(name)
    return preferred


def status_report(selected_engine: str = 'auto') -> dict[str, Any]:
    """Structured availability & capability report for the AI Model Manager UI."""
    engine = selected_engine if selected_engine in VALID_SPLITTER_ENGINES else 'auto'
    files_info: dict[str, dict[str, Any]] = {}
    total_bytes = 0
    sources: set[str] = set()
    for key, fname in _MODEL_FILES.items():
        path, source = find_model_file(fname)
        size_mb = round(path.stat().st_size / (1024 * 1024), 1) if path is not None else 0.0
        if path is not None:
            total_bytes += path.stat().st_size
            if source:
                sources.add(source)
        files_info[key] = {
            'filename': fname,
            'available': path is not None,
            'source': source,
            'size_mb': size_mb,
        }

    studio_ready = has_studio_models()
    light_ready = has_light_models()
    gpu_eps = available_gpu_providers()

    if engine == 'studio' and studio_ready:
        active_label = 'Studio In Use'
    elif engine == 'light' and light_ready:
        active_label = 'Light In Use'
    elif engine == 'demucs':
        active_label = 'Demucs AI Selected'
    elif studio_ready:
        active_label = 'Studio In Use (Auto)'
    elif light_ready:
        active_label = 'Light In Use (Auto)'
    else:
        active_label = 'Demucs Fallback'

    return {
        'id': 'bgm-splitter',
        'name': 'Built-in BGM Splitter (ONNX)',
        'selected_engine': engine,
        'studio_available': studio_ready,
        'light_available': light_ready,
        'installed': studio_ready or light_ready,
        'gpu_providers': gpu_eps,
        'active_label': active_label,
        'size_mb': round(total_bytes / (1024 * 1024), 1) if total_bytes else None,
        'sources': sorted(sources),
        'can_import_to_store': 'local_shared' in sources and 'dubvibe' not in sources,
        'models': files_info,
    }


def resolve_splitter_order(
    wanted: str = 'auto',
    *,
    demucs_installed: bool = False,
    demucs_has_cuda: bool = False,
) -> list[str]:
    """Ordered splitter backends to try, best first with automatic fallback."""
    engine = wanted if wanted in VALID_SPLITTER_ENGINES else 'auto'
    ready = {
        'studio': has_studio_models(),
        'light': has_light_models(),
        'demucs': demucs_installed,
    }
    if engine == 'demucs':
        auto_order = ['demucs', 'studio', 'light']
    elif engine == 'light':
        auto_order = ['light', 'studio', 'demucs']
    elif engine == 'studio':
        auto_order = ['studio', 'demucs', 'light'] if demucs_has_cuda else ['studio', 'light', 'demucs']
    else:
        auto_order = ['studio', 'demucs', 'light'] if demucs_has_cuda else ['studio', 'light', 'demucs']

    order: list[str] = []
    for name in auto_order:
        if ready.get(name) and name not in order:
            order.append(name)
    return order


# ---------------------------------------------------------------------------
# Sync-safe WAV extraction & streaming WAV I/O
# ---------------------------------------------------------------------------

def extract_splitter_source(media_path: str | Path, out_wav: Path, ffmpeg: str) -> None:
    """Extract 44.1 kHz stereo 16-bit WAV with timestamp repair so VFR MP4s never drift."""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg, '-y',
        '-threads', '2',
        '-err_detect', 'ignore_err',
        '-fflags', '+genpts+discardcorrupt',
        '-reinit_filter', '0',
        '-i', str(media_path),
        '-vn',
        '-af', 'aresample=async=1000:min_hard_comp=0.100000:first_pts=0,aformat=sample_rates=44100:channel_layouts=stereo',
        '-ac', '2',
        '-ar', str(SAMPLE_RATE),
        '-c:a', 'pcm_s16le',
        str(out_wav),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0 or not out_wav.is_file() or out_wav.stat().st_size <= 44:
        # Fallback to plain decode if an exotic container dislikes -err_detect/-fflags
        fallback = [
            ffmpeg, '-y', '-i', str(media_path), '-vn',
            '-ac', '2', '-ar', str(SAMPLE_RATE), '-c:a', 'pcm_s16le', str(out_wav),
        ]
        subprocess.run(fallback, check=True, capture_output=True, text=True)


def _open_pcm16_stereo_wav(wav_path: Path) -> tuple[Any, int, int]:
    """Open a 44.1 kHz stereo 16-bit WAV and return (file_handle, data_offset, total_frames)."""
    fh = wav_path.open('rb')
    size = wav_path.stat().st_size
    head = fh.read(min(size, 65536))
    if len(head) < 44 or head[:4] != b'RIFF':
        fh.close()
        raise ValueError(f'Input is not a RIFF WAV file: {wav_path}')
    at = 12
    fmt_ok = False
    while at + 8 <= len(head):
        chunk_id = head[at:at + 4]
        chunk_len = struct.unpack_from('<I', head, at + 4)[0]
        if chunk_id == b'fmt ' and at + 24 <= len(head):
            channels = struct.unpack_from('<H', head, at + 10)[0]
            sr = struct.unpack_from('<I', head, at + 12)[0]
            bits = struct.unpack_from('<H', head, at + 22)[0]
            fmt_ok = (channels == 2 and sr == SAMPLE_RATE and bits == 16)
        elif chunk_id == b'data':
            if not fmt_ok:
                fh.close()
                raise ValueError('Splitter input WAV must be 44.1 kHz stereo 16-bit PCM.')
            data_offset = at + 8
            data_bytes = min(chunk_len, max(0, size - data_offset))
            return fh, data_offset, data_bytes // 4
        at += 8 + chunk_len + (chunk_len % 2)
    fh.close()
    raise ValueError(f'WAV file has no data chunk: {wav_path}')


def _read_wav_piece(fh: Any, data_offset: int, total_frames: int, start_frame: int, length: int) -> tuple[np.ndarray, np.ndarray, bool]:
    """Read stereo float32 arrays of `length` samples from `start_frame` (zero-padded outside bounds)."""
    left = np.zeros(length, dtype=np.float32)
    right = np.zeros(length, dtype=np.float32)
    skip = max(0, -start_frame)
    src_start = max(0, start_frame)
    count = min(length - skip, total_frames - src_start)
    if count <= 0:
        return left, right, False
    fh.seek(data_offset + src_start * 4)
    raw = fh.read(count * 4)
    actual = len(raw) // 4
    if actual <= 0:
        return left, right, False
    pcm = np.frombuffer(raw[:actual * 4], dtype='<i2').reshape(actual, 2)
    if not np.any(pcm):
        return left, right, False
    scale = np.float32(1.0 / 32768.0)
    left[skip:skip + actual] = pcm[:, 0] * scale
    right[skip:skip + actual] = pcm[:, 1] * scale
    return left, right, True


def _compute_wav_rms(fh: Any, data_offset: int, total_frames: int) -> float:
    """Compute global RMS level of the 16-bit stereo WAV in streaming 1 MB chunks."""
    fh.seek(data_offset)
    remaining = total_frames * 4
    sum_sq = 0.0
    count = 0
    while remaining > 0:
        raw = fh.read(min(1 << 20, remaining))
        if not raw:
            break
        remaining -= len(raw)
        samples = np.frombuffer(raw[:(len(raw) // 2) * 2], dtype='<i2').astype(np.float64) / 32768.0
        sum_sq += float(np.dot(samples, samples))
        count += samples.size
    if count <= 0 or sum_sq <= 0.0:
        return 1.0
    return float(np.sqrt(sum_sq / count))


def _create_or_resume_wav(path: Path, total_frames: int, resume: bool) -> Any:
    path.parent.mkdir(parents=True, exist_ok=True)
    if resume and path.is_file():
        return path.open('r+b')
    bytes_len = int(total_frames) * 4
    header = struct.pack(
        '<4sI4s4sIHHIIHH4sI',
        b'RIFF',
        36 + bytes_len,
        b'WAVE',
        b'fmt ',
        16,
        1,          # PCM
        2,          # stereo
        SAMPLE_RATE,
        SAMPLE_RATE * 4,
        4,          # block align
        16,         # bits per sample
        b'data',
        bytes_len,
    )
    fh = path.open('w+b')
    fh.write(header)
    return fh


def _write_wav_frames(fh: Any, frame_pos: int, left: np.ndarray, right: np.ndarray) -> None:
    interleaved = np.empty((left.size, 2), dtype='<i2')
    interleaved[:, 0] = np.clip(np.rint(left * 32768.0), -32768, 32767).astype('<i2')
    interleaved[:, 1] = np.clip(np.rint(right * 32768.0), -32768, 32767).astype('<i2')
    fh.seek(44 + frame_pos * 4)
    fh.write(interleaved.tobytes())


def _move_into_place(src: Path, dst: Path) -> None:
    """Atomic rename with retry for transient Windows AV / indexer locks."""
    for attempt in range(40):
        try:
            os.replace(src, dst)
            return
        except PermissionError:
            if attempt >= 39:
                raise
            time.sleep(0.25)


# ---------------------------------------------------------------------------
# Fast Vectorized STFT / iSTFT (exact match to SCNet, HTDemucs, Spleeter ONNX)
# ---------------------------------------------------------------------------

class _StereoStft:
    """Vectorized NumPy complex STFT/iSTFT matching the ONNX splitter graphs."""

    def __init__(self, n_fft: int, frames: int, *, flat: bool = False) -> None:
        self.n_fft = n_fft
        self.frames = frames
        self.bins = n_fft // 2 + 1
        self.length = HOP * (frames - 1)
        self.half = n_fft // 2
        if flat:
            self.window = np.ones(n_fft, dtype=np.float64)
        else:
            # Periodic Hann window matching 0.5 - 0.5 * cos(2*pi*i / n_fft)
            self.window = 0.5 - 0.5 * np.cos((2.0 * np.pi * np.arange(n_fft, dtype=np.float64)) / n_fft)
        self._frame_idx = np.arange(frames)[:, None] * HOP + np.arange(n_fft)[None, :]
        # Exact overlap-add normalization envelope
        norm = np.zeros(self.length + n_fft, dtype=np.float64)
        w2 = self.window * self.window
        for t in range(frames):
            off = t * HOP
            norm[off:off + n_fft] += w2
        self._norm_slice = np.where(norm[self.half:self.half + self.length] > 1e-12,
                                    norm[self.half:self.half + self.length], 1.0)

    def forward(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Return complex STFT array shaped (4, bins, frames) = [L_re, L_im, R_re, R_im]."""
        pad_l = np.zeros(self.length + self.n_fft, dtype=np.float64)
        pad_r = np.zeros(self.length + self.n_fft, dtype=np.float64)
        n = min(self.length, left.size)
        pad_l[self.half:self.half + n] = left[:n]
        pad_r[self.half:self.half + n] = right[:n]

        fl = pad_l[self._frame_idx] * self.window[None, :]
        fr = pad_r[self._frame_idx] * self.window[None, :]
        zl = np.fft.rfft(fl, n=self.n_fft, axis=1).T  # (bins, frames)
        zr = np.fft.rfft(fr, n=self.n_fft, axis=1).T
        spec = np.empty((4, self.bins, self.frames), dtype=np.float32)
        spec[0] = zl.real
        spec[1] = zl.imag
        spec[2] = zr.real
        spec[3] = zr.imag
        return spec

    def inverse(self, spec: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Reconstruct (left, right) float32 waveforms of `self.length` from (4, bins, frames)."""
        zl = (spec[0].astype(np.float64) + 1j * spec[1].astype(np.float64)).T  # (frames, bins)
        zr = (spec[2].astype(np.float64) + 1j * spec[3].astype(np.float64)).T
        # Force real DC and Nyquist bins
        zl[:, 0] = zl[:, 0].real
        zl[:, -1] = zl[:, -1].real
        zr[:, 0] = zr[:, 0].real
        zr[:, -1] = zr[:, -1].real

        tl = np.fft.irfft(zl, n=self.n_fft, axis=1) * self.window[None, :]
        tr = np.fft.irfft(zr, n=self.n_fft, axis=1) * self.window[None, :]
        out_l = np.zeros(self.length + self.n_fft, dtype=np.float64)
        out_r = np.zeros(self.length + self.n_fft, dtype=np.float64)
        for t in range(self.frames):
            off = t * HOP
            out_l[off:off + self.n_fft] += tl[t]
            out_r[off:off + self.n_fft] += tr[t]
        res_l = (out_l[self.half:self.half + self.length] / self._norm_slice).astype(np.float32)
        res_r = (out_r[self.half:self.half + self.length] / self._norm_slice).astype(np.float32)
        return res_l, res_r


# ---------------------------------------------------------------------------
# ONNX Engines: SCNet (CPU Studio), HTDemucs (GPU Studio), Spleeter (Light)
# ---------------------------------------------------------------------------

def _make_ort_session(model_path: Path, providers: list[str], threads: int) -> Any:
    import onnxruntime as ort

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, int(threads))
    sess_opts.inter_op_num_threads = 1
    sess_opts.log_severity_level = 3
    return ort.InferenceSession(str(model_path), sess_options=sess_opts, providers=providers)


class _ScnetEngine:
    """SCNet 4-stem ONNX engine (CPU Studio): outputs vocals + music (drums+bass)."""

    name = 'scnet'
    device = 'cpu'
    length = 485100   # 11.0 s @ 44.1 kHz
    trim = 22050
    has_music_stem = True

    def __init__(self, model_path: Path, level: float, threads: int) -> None:
        self.stft = _StereoStft(4096, 476, flat=True)
        self.session = _make_ort_session(model_path, ['CPUExecutionProvider'], threads)
        self.scale = np.float32(1.0 / (64.0 * max(level, 1e-6)))
        self.inv_scale = np.float32(64.0 * max(level, 1e-6))

    def run(self, left: np.ndarray, right: np.ndarray, *, need_rest: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        del need_rest
        spec = self.stft.forward(left, right)
        x = (spec * self.scale)[None, ...]  # (1, 4, 2049, 476)
        y = self.session.run(None, {'mix_spec': x})[0][0]  # (16, 2049, 476)
        voc_l, voc_r = self.stft.inverse(y[12:16] * self.inv_scale)
        # Drums (0..3) + Bass (4..7) sum linearly in complex STFT domain before one iSTFT!
        mus_l, mus_r = self.stft.inverse((y[0:4] + y[4:8]) * self.inv_scale)
        return {
            'vocals': (voc_l[:self.length], voc_r[:self.length]),
            'music': (mus_l[:self.length], mus_r[:self.length]),
        }


class _HtdemucsOnnxEngine:
    """HTDemucs v4 ONNX engine (GPU Studio): spectrum + waveform hybrid model."""

    name = 'htdemucs_onnx'
    length = 343980   # 7.8 s @ 44.1 kHz
    trim = 22050
    pad = 1536
    bins = 2048
    frames = 336
    has_music_stem = False

    def __init__(self, model_path: Path, provider: str, threads: int) -> None:
        self.device = provider
        self.stft = _StereoStft(4096, self.frames + 4, flat=False)
        self.session = _make_ort_session(model_path, [provider, 'CPUExecutionProvider'], threads)

    def _reflect_pad(self, x: np.ndarray) -> np.ndarray:
        right_pad = self.stft.length - self.length - self.pad
        return np.pad(x, (self.pad, right_pad), mode='reflect')

    def _reconstruct(self, freq: np.ndarray, time_wav: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        full_spec = np.zeros((4, self.stft.bins, self.stft.frames), dtype=np.float32)
        full_spec[:, :self.bins, 2:2 + self.frames] = freq.reshape(4, self.bins, self.frames)
        fl, fr = self.stft.inverse(full_spec)
        t = time_wav.reshape(2, self.length)
        out_l = (t[0] + fl[self.pad:self.pad + self.length]).astype(np.float32)
        out_r = (t[1] + fr[self.pad:self.pad + self.length]).astype(np.float32)
        return out_l, out_r

    def run(self, left: np.ndarray, right: np.ndarray, *, need_rest: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        pl = self._reflect_pad(left)
        pr = self._reflect_pad(right)
        spec = self.stft.forward(pl, pr)
        mag = spec[:, :self.bins, 2:2 + self.frames][None, ...].astype(np.float32)
        mix = np.stack([left, right], axis=0)[None, ...].astype(np.float32)
        out_names = ['freq_vocals', 'time_vocals', 'freq_rest', 'time_rest'] if need_rest else ['freq_vocals', 'time_vocals']
        res = self.session.run(out_names, {'mix': mix, 'mag': mag})
        result: dict[str, tuple[np.ndarray, np.ndarray]] = {
            'vocals': self._reconstruct(res[0], res[1]),
        }
        if need_rest:
            result['rest'] = self._reconstruct(res[2], res[3])
        return result


class _SpleeterLightEngine:
    """Spleeter 2-stems ONNX engine (Light mode for slow PCs)."""

    name = 'spleeter_light'
    device = 'cpu'
    frames = 512
    bins = 1024
    trim = 4096
    has_music_stem = False

    def __init__(self, vocals_path: Path, acc_path: Path, threads: int) -> None:
        self.stft = _StereoStft(4096, self.frames, flat=False)
        self.length = self.stft.length
        self.vocals_sess = _make_ort_session(vocals_path, ['CPUExecutionProvider'], threads)
        self.acc_sess = _make_ort_session(acc_path, ['CPUExecutionProvider'], threads)

    def run(self, left: np.ndarray, right: np.ndarray, *, need_rest: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        del need_rest
        spec = self.stft.forward(left, right)  # (4, 2049, 512)
        mag_l = np.hypot(spec[0, :self.bins, :], spec[1, :self.bins, :]).T  # (512, 1024)
        mag_r = np.hypot(spec[2, :self.bins, :], spec[3, :self.bins, :]).T
        x = np.stack([mag_l, mag_r], axis=0)[:, None, :, :].astype(np.float32)  # (2, 1, 512, 1024)
        v = self.vocals_sess.run(None, {'x': x})[0][:, 0, :, :]  # (2, 512, 1024)
        m = self.acc_sess.run(None, {'x': x})[0][:, 0, :, :]
        v2 = v * v
        m2 = m * m
        low_mask = (v2 + 5e-11) / (v2 + m2 + 1e-10)  # (2, 512, 1024)
        # Extend average of top band (8.3-11 kHz) up to 22 kHz so sibilants ("s") don't bleed into BGM
        top_avg = np.mean(low_mask[:, :, self.bins - 256:self.bins], axis=2, keepdims=True)
        hi_mask = np.broadcast_to(top_avg, (2, self.frames, self.stft.bins - self.bins))
        full_mask = np.concatenate([low_mask, hi_mask], axis=2)  # (2, 512, 2049)
        mask_l = full_mask[0].T.astype(np.float32)
        mask_r = full_mask[1].T.astype(np.float32)
        masked = spec.copy()
        masked[0] *= mask_l
        masked[1] *= mask_l
        masked[2] *= mask_r
        masked[3] *= mask_r
        voc_l, voc_r = self.stft.inverse(masked)
        return {'vocals': (voc_l[:self.length], voc_r[:self.length])}


def _step_of(engine: Any) -> int:
    return int(engine.length) - 2 * int(engine.trim) - FADE


def _pick_studio_engine(
    fh: Any,
    data_offset: int,
    total_frames: int,
    start_frame: int,
    threads: int,
    *,
    allow_gpu: bool = True,
) -> tuple[Any, dict[str, Any] | None]:
    """Select the fastest verified Studio ONNX engine (GPU HTDemucs with sanity check, or CPU SCNet)."""
    htdemucs_path, _ = find_model_file(_MODEL_FILES['htdemucs'])
    scnet_path, _ = find_model_file(_MODEL_FILES['scnet'])

    candidates: list[tuple[str, Path]] = []
    if allow_gpu and htdemucs_path is not None:
        for ep in available_gpu_providers():
            candidates.append((ep, htdemucs_path))
    if scnet_path is not None:
        candidates.append(('cpu', scnet_path))
    elif htdemucs_path is not None:
        candidates.append(('CPUExecutionProvider', htdemucs_path))

    if not candidates:
        raise FileNotFoundError('No ONNX Studio splitter models (scnet.onnx / htdemucs.onnx) were found.')

    level = _compute_wav_rms(fh, data_offset, total_frames)
    best: dict[str, Any] | None = None
    problems: list[str] = []

    for device, path in candidates:
        try:
            engine: Any = (
                _ScnetEngine(path, level, threads)
                if device == 'cpu'
                else _HtdemucsOnnxEngine(path, device, threads)
            )
            step = _step_of(engine)
            pieces = max(1, (total_frames - start_frame + step - 1) // step)
            # Pick a non-silent real segment from this track to test & cache
            probe_pos = None
            probe_l = probe_r = None
            for share in (0.5, 0.25, 0.75, 0.1, 0.0):
                pos = start_frame + int(share * max(0, pieces - 1)) * step
                l_arr, r_arr, heard = _read_wav_piece(fh, data_offset, total_frames, pos - engine.trim, engine.length)
                if heard:
                    probe_pos, probe_l, probe_r = pos, l_arr, r_arr
                    break

            if probe_pos is None or probe_l is None or probe_r is None:
                return engine, None

            t0 = time.perf_counter()
            out = engine.run(probe_l, probe_r, need_rest=(device != 'cpu'))
            piece_s = time.perf_counter() - t0

            voc_l, voc_r = out['vocals']
            if not np.all(np.isfinite(voc_l[engine.trim:engine.length - engine.trim])):
                raise RuntimeError('non-finite GPU output')

            # Sanity-verify GPU driver math: vocals + rest must approximate input mix
            if device != 'cpu' and 'rest' in out:
                rest_l, rest_r = out['rest']
                sl = slice(engine.trim, engine.length - engine.trim)
                power = float(np.sum(probe_l[sl].astype(np.float64) ** 2 + probe_r[sl].astype(np.float64) ** 2))
                err = float(np.sum(
                    (probe_l[sl] - voc_l[sl] - rest_l[sl]).astype(np.float64) ** 2
                    + (probe_r[sl] - voc_r[sl] - rest_r[sl]).astype(np.float64) ** 2
                ))
                if power > 1e-6 and err > power * 0.25:
                    raise RuntimeError(f'GPU driver returned corrupt audio (reconstruction error {err / power:.2f})')
                # Warmup re-time if first run compiled GPU kernels slowly
                if piece_s * FAST_REALTIME_FACTOR > step / float(SAMPLE_RATE):
                    t1 = time.perf_counter()
                    out = engine.run(probe_l, probe_r, need_rest=False)
                    piece_s = time.perf_counter() - t1

            needs_s = piece_s * pieces
            cached = {'at': probe_pos, 'out': out}
            if best is None or needs_s < best['needs_s']:
                best = {'engine': engine, 'cached': cached, 'needs_s': needs_s, 'piece_s': piece_s}
            # Stop immediately if this device already runs >= 5x real-time
            if piece_s * FAST_REALTIME_FACTOR <= step / float(SAMPLE_RATE):
                break
        except Exception as err:  # noqa: BLE001
            problems.append(f'{device}: {err}')
            logger.warning('[bgm_splitter] %s failed self-test: %s', device, err)

    if best is None:
        raise RuntimeError('All Studio ONNX splitter devices failed: ' + ' | '.join(problems))
    logger.info(
        '[bgm_splitter] Selected Studio engine %s on %s (%.2fs/piece, est %.1fs)',
        best['engine'].name, best['engine'].device, best['piece_s'], best['needs_s'],
    )
    return best['engine'], best['cached']


# ---------------------------------------------------------------------------
# Streaming Separation Entrypoint (with .part mid-run GPU -> CPU resume)
# ---------------------------------------------------------------------------

def _stream_separate_wav(
    source_wav: Path,
    voices_out: Path,
    sfx_out: Path,
    music_out: Path | None,
    *,
    mode: str,
    threads: int,
    allow_gpu: bool = True,
    done_frames: int = 0,
    progress_cb: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Stream-separate 44.1 kHz stereo WAV into vocals + exact-complement bed/music/sfx."""
    fh, data_offset, total_frames = _open_pcm16_stereo_wav(source_wav)
    if total_frames <= 0:
        fh.close()
        raise ValueError('Audio input file has 0 samples.')

    start_frame = max(0, int(done_frames) - FADE) if done_frames > 0 else 0
    part_v = voices_out.with_suffix('.wav.part')
    part_s = sfx_out.with_suffix('.wav.part')
    part_m = music_out.with_suffix('.wav.part') if music_out is not None else None

    fd_v = fd_s = fd_m = None
    last_done = int(done_frames)
    try:
        if mode == 'light':
            v_path, _ = find_model_file(_MODEL_FILES['spleeter_vocals'])
            a_path, _ = find_model_file(_MODEL_FILES['spleeter_accompaniment'])
            if v_path is None or a_path is None:
                raise FileNotFoundError('Light splitter models (vocals.onnx, accompaniment.onnx) not found.')
            engine: Any = _SpleeterLightEngine(v_path, a_path, threads)
            cached = None
        else:
            engine, cached = _pick_studio_engine(
                fh, data_offset, total_frames, start_frame, threads, allow_gpu=allow_gpu,
            )

        write_music = bool(engine.has_music_stem and part_m is not None)
        step = _step_of(engine)
        resume = done_frames > 0
        fd_v = _create_or_resume_wav(part_v, total_frames, resume)
        fd_s = _create_or_resume_wav(part_s, total_frames, resume)
        if write_music and part_m is not None:
            fd_m = _create_or_resume_wav(part_m, total_frames, resume)

        tail_vl = np.zeros(FADE, dtype=np.float32)
        tail_vr = np.zeros(FADE, dtype=np.float32)
        tail_ml = np.zeros(FADE, dtype=np.float32)
        tail_mr = np.zeros(FADE, dtype=np.float32)

        if resume:
            fd_v.seek(44 + start_frame * 4)
            raw_v = fd_v.read(FADE * 4)
            if len(raw_v) == FADE * 4:
                pcm_v = np.frombuffer(raw_v, dtype='<i2').reshape(FADE, 2).astype(np.float32) / 32768.0
                tail_vl[:] = pcm_v[:, 0]
                tail_vr[:] = pcm_v[:, 1]
            if fd_m is not None:
                fd_m.seek(44 + start_frame * 4)
                raw_m = fd_m.read(FADE * 4)
                if len(raw_m) == FADE * 4:
                    pcm_m = np.frombuffer(raw_m, dtype='<i2').reshape(FADE, 2).astype(np.float32) / 32768.0
                    tail_ml[:] = pcm_m[:, 0]
                    tail_mr[:] = pcm_m[:, 1]

        ramp = (np.arange(FADE, dtype=np.float32) + 0.5) / float(FADE)

        for pos in range(start_frame, total_frames, step):
            left, right, heard = _read_wav_piece(fh, data_offset, total_frames, pos - engine.trim, engine.length)
            if not heard:
                voc_l = np.zeros(engine.length, dtype=np.float32)
                voc_r = np.zeros(engine.length, dtype=np.float32)
                mus_l = np.zeros(engine.length, dtype=np.float32)
                mus_r = np.zeros(engine.length, dtype=np.float32)
            elif cached is not None and cached['at'] == pos:
                voc_l, voc_r = cached['out']['vocals']
                mus_l, mus_r = cached['out'].get('music', (None, None))
            else:
                out = engine.run(left, right, need_rest=False)
                voc_l, voc_r = out['vocals']
                mus_l, mus_r = out.get('music', (None, None))

            if not np.isfinite(voc_l[engine.trim]):
                raise RuntimeError('Splitter produced non-finite samples.')

            n = min(step, total_frames - pos)
            sl = slice(engine.trim, engine.trim + n)
            v_l = voc_l[sl].copy()
            v_r = voc_r[sl].copy()
            in_l = left[sl]
            in_r = right[sl]

            if pos > 0:
                f = min(FADE, n)
                w = ramp[:f]
                v_l[:f] = v_l[:f] * w + tail_vl[:f] * (1.0 - w)
                v_r[:f] = v_r[:f] * w + tail_vr[:f] * (1.0 - w)

            _write_wav_frames(fd_v, pos, v_l, v_r)

            if write_music and fd_m is not None and mus_l is not None and mus_r is not None:
                m_l = mus_l[sl].copy()
                m_r = mus_r[sl].copy()
                if pos > 0:
                    f = min(FADE, n)
                    w = ramp[:f]
                    m_l[:f] = m_l[:f] * w + tail_ml[:f] * (1.0 - w)
                    m_r[:f] = m_r[:f] * w + tail_mr[:f] * (1.0 - w)
                _write_wav_frames(fd_m, pos, m_l, m_r)
                # Exact complement residual: music + sfx == input - vocals (zero HF loss!)
                _write_wav_frames(fd_s, pos, in_l - v_l - m_l, in_r - v_r - m_r)
                tail_ml[:] = mus_l[engine.trim + step:engine.trim + step + FADE]
                tail_mr[:] = mus_r[engine.trim + step:engine.trim + step + FADE]
            else:
                # Exact phase-complement no_vocals = original - vocals
                _write_wav_frames(fd_s, pos, in_l - v_l, in_r - v_r)

            tail_vl[:] = voc_l[engine.trim + step:engine.trim + step + FADE]
            tail_vr[:] = voc_r[engine.trim + step:engine.trim + step + FADE]

            last_done = pos + n
            if progress_cb is not None:
                progress_cb(min(99, max(1, int(round(100.0 * last_done / total_frames)))))

        for handle in (fd_v, fd_s, fd_m):
            if handle is not None:
                handle.close()
        fd_v = fd_s = fd_m = None
        fh.close()
        fh = None

        _move_into_place(part_v, voices_out)
        _move_into_place(part_s, sfx_out)
        stems: dict[str, Path] = {'voices': voices_out, 'sfx': sfx_out}
        if write_music and part_m is not None and music_out is not None:
            _move_into_place(part_m, music_out)
            stems['music'] = music_out
        else:
            stems['bed'] = sfx_out
        return {
            'engine': engine.name,
            'device': engine.device,
            'mode': mode,
            'stems': stems,
        }
    except Exception as err:
        for handle in (fd_v, fd_s, fd_m):
            if handle is not None:
                try:
                    handle.close()
                except OSError:
                    pass
        if fh is not None:
            try:
                fh.close()
            except OSError:
                pass
        # Attach progress so a GPU crash can resume seamlessly on CPU from `.part` files
        setattr(err, 'done_frames', last_done)
        raise


def separate_media_onnx(
    media_path: str | Path,
    stems_dir: str | Path,
    ffmpeg: str,
    *,
    mode: str = 'studio',
    threads: int | None = None,
    progress_cb: Callable[[int], None] | None = None,
) -> dict[str, Any]:
    """Run built-in ONNX separation (``studio`` or ``light``) with GPU->CPU `.part` resume.

    Writes ``original-voices.wav``, ``original-sfx.wav`` (and ``original-music.wav``
    when SCNet 4-stem runs) directly into ``stems_dir``.
    """
    out_dir = Path(stems_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    source_wav = out_dir / f'splitter-source-{os.getpid()}-{int(time.time() * 1000)}.wav'
    voices_out = out_dir / 'original-voices.wav'
    sfx_out = out_dir / 'original-sfx.wav'
    music_out = out_dir / 'original-music.wav'
    use_threads = threads or max(1, min(8, (os.cpu_count() or 2) // 2))

    try:
        if progress_cb:
            progress_cb(3)
        extract_splitter_source(media_path, source_wav, ffmpeg)
        if progress_cb:
            progress_cb(12)

        def _scaled_cb(pct: int) -> None:
            if progress_cb:
                progress_cb(12 + int(round(pct * 0.87)))

        try:
            result = _stream_separate_wav(
                source_wav, voices_out, sfx_out, music_out,
                mode=mode, threads=use_threads, allow_gpu=True, done_frames=0,
                progress_cb=_scaled_cb,
            )
        except Exception as gpu_err:
            done_frames = int(getattr(gpu_err, 'done_frames', 0) or 0)
            if mode == 'studio' and available_gpu_providers() and find_model_file(_MODEL_FILES['scnet'])[0] is not None:
                logger.warning(
                    '[bgm_splitter] Studio GPU pass failed after %.1fs; resuming on CPU SCNet: %s',
                    done_frames / float(SAMPLE_RATE), gpu_err,
                )
                result = _stream_separate_wav(
                    source_wav, voices_out, sfx_out, music_out,
                    mode='studio', threads=use_threads, allow_gpu=False, done_frames=done_frames,
                    progress_cb=_scaled_cb,
                )
            else:
                raise
        # Clean stale 3rd stem if a 2-stem engine replaced an earlier 3-stem run
        if 'music' not in result['stems']:
            music_out.unlink(missing_ok=True)
        (out_dir / 'original-bed.wav').unlink(missing_ok=True)
        if progress_cb:
            progress_cb(100)
        return result
    finally:
        for leftover in (
            source_wav,
            voices_out.with_suffix('.wav.part'),
            sfx_out.with_suffix('.wav.part'),
            music_out.with_suffix('.wav.part'),
        ):
            try:
                leftover.unlink(missing_ok=True)
            except OSError:
                pass
