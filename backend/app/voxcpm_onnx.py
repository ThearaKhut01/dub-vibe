"""Offline TTS: VoxCPM2 ONNX 4-bit Fast (Uddom/voxcpm2-khmer-webgpu, Apache-2.0).

A lightweight 1.9 GB int4/fp16 ONNX Runtime port of VoxCPM2 for Khmer and
English voice cloning. Weights live in their own folder
(%LOCALAPPDATA%\\DubVibe Studio\\models\\voxcpm\\VoxCPM2-ONNX-4bit) so the
PyTorch VoxCPM2 model in the sibling VoxCPM2 folder is never touched.

The download is resumable per file (HTTP Range + SHA-256 verification against
manifest.json) because long Hugging Face connections are unreliable through
proxies. Inference loads all six graphs once, keeps the KV caches as fp16
numpy arrays, and runs the reference decode loop from the model manifest.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import logging
import math
import os
import re
import shutil
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from . import voxcpm_local as _shared
from .providers import TextToSpeechProvider, models_root

logger = logging.getLogger(__name__)

ENGINE_ID = 'voxcpm_onnx'
CLONE_ENGINE = 'voxcpm_onnx_clone'
REPO = 'Uddom/voxcpm2-khmer-webgpu'
NAME = 'VoxCPM2 ONNX 4-bit Fast'
SIZE_MB = 1848  # MiB, ~1.9 GB (1,937,476,083 bytes)
VERIFIED_LANGUAGE_CODES = frozenset({'en', 'km'})

MANIFEST_URL = 'https://huggingface.co/Uddom/voxcpm2-khmer-webgpu/resolve/main/manifest.json'
KNOWN_MANIFEST_SHA256 = '5e0d2e61528d0e4a32fb35972f400f398dcf5f2f63337ef1eb30f00c5431e421'
TOKENIZER_FILES: dict[str, tuple[int, str]] = {
    'tokenizer.json': (3676772, 'f8984687e4a92a3503d521396d454b7d68e9fdaab2a0288eb3536c7c1aa4bc20'),
    'tokenizer_config.json': (5059, 'e78a3ebb48a0b9437efd1823b6b726c823da89e49dd8bcc90c02419d9baa772b'),
    'special_tokens_map.json': (1632, '068594063e37662c02b21acf42ebb334ef6a74fb810e68a2368f88f08351de76'),
}

DEFAULT_INFERENCE_TIMESTEPS = 10
DEFAULT_TARGET_LUFS = -16.0
MAX_ATEMPO = 1.15
OUTPUT_SAMPLE_RATE = 48000
INPUT_SAMPLE_RATE = 16000
DEFAULT_CFG_VALUE = 2.0
DEFAULT_SWAY_COEF = 1.0
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MIN_LEN = 2
STREAMING_PREFIX_LEN = 4
MAX_PATCHES_APP = 1024
DECODE_CHUNK_PATCHES = 150
DECODE_CONTEXT_PATCHES = 8
LOAD_RAM_GB = 3.0

VOICE_PRESETS: dict[str, str] = dict(_shared.VOICE_PRESETS)

_SETTINGS: dict[str, object] = {
    'inference_timesteps': DEFAULT_INFERENCE_TIMESTEPS,
    'cfg_value': None,          # None = auto (2.0)
    'voice_prompt': '',
    'voice_lock': True,
    'auto_diarize': True,
    'auto_unload': True,
    'cache_len': 512,
    'target_lufs': DEFAULT_TARGET_LUFS,
}

_SETTINGS_LOCK = threading.Lock()
_LOADED: dict[str, object] = {}
_LOAD_LOCK = threading.Lock()
_INFERENCE_LOCK = threading.Lock()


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
    return _shared.apply_voice_prompt(text, prompt)


def model_dir() -> Path:
    directory = models_root() / 'voxcpm' / 'VoxCPM2-ONNX-4bit'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _load_manifest(directory: Path | None = None) -> dict:
    path = (directory or model_dir()) / 'manifest.json'
    if not path.is_file():
        raise FileNotFoundError(f'manifest.json is missing in {path.parent}')
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or not manifest.get('files') or not manifest.get('config'):
        raise ValueError('manifest.json is not a valid VoxCPM2 ONNX manifest.')
    return manifest


def _expected_files(manifest: dict) -> list[tuple[str, int, str]]:
    """(relative path, bytes, sha256) for every weight/data/tokenizer file."""
    items: list[tuple[str, int, str]] = []
    for entry in manifest.get('files', []):
        path = str(entry.get('path') or '')
        if path:
            items.append((path, int(entry['bytes']), str(entry.get('sha256') or '')))
        for external in entry.get('externalData', []) or []:
            ext_path = str(external.get('path') or '')
            if ext_path:
                items.append((ext_path, int(external['bytes']), str(external.get('sha256') or '')))
    for name, (size, sha) in TOKENIZER_FILES.items():
        items.append((name, int(size), sha))
    return items


def verify_files() -> tuple[bool, str | None]:
    """(ok, reason). Exact byte-size check for every manifest file and tokenizer file."""
    directory = model_dir()
    try:
        manifest = _load_manifest(directory)
    except (OSError, ValueError) as error:
        return False, f'manifest.json is missing or unreadable: {error}'
    expected_total = 0
    for rel, expected_bytes, _sha in _expected_files(manifest):
        path = directory / rel
        expected_total += expected_bytes
        if not path.is_file():
            return False, f'{rel} is missing.'
        actual = path.stat().st_size
        if actual != expected_bytes:
            return False, f'{rel} is incomplete ({actual} of {expected_bytes} bytes). Download it again.'
    declared_total = int(manifest.get('config', {}).get('totalBytes', 0) or 0)
    if declared_total and abs(expected_total - declared_total) > 16 * 1024 * 1024:
        return False, 'manifest.json file list does not match its declared total size.'
    return True, None


def verify_hashes(progress_cb=None) -> tuple[bool, str | None]:
    """Deep SHA-256 verification of every file against manifest.json."""
    directory = model_dir()
    try:
        manifest = _load_manifest(directory)
    except (OSError, ValueError) as error:
        return False, f'manifest.json is missing or unreadable: {error}'
    items = _expected_files(manifest)
    total = sum(size for _rel, size, _sha in items) or 1
    done = 0
    for rel, expected_bytes, expected_sha in items:
        path = directory / rel
        if not path.is_file() or path.stat().st_size != expected_bytes:
            return False, f'{rel} is missing or has the wrong size.'
        if expected_sha and _sha256_file(path) != expected_sha:
            return False, f'{rel} failed SHA-256 verification. Download it again.'
        done += expected_bytes
        if progress_cb:
            progress_cb(min(99, int(done * 100 / total)))
    return True, None


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        while True:
            block = handle.read(4 * 1024 * 1024)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def _runtime_available() -> bool:
    return (
        importlib.util.find_spec('onnxruntime') is not None
        and importlib.util.find_spec('tokenizers') is not None
        and importlib.util.find_spec('numpy') is not None
        and importlib.util.find_spec('soundfile') is not None
    )


def _ort_module():
    """Import onnxruntime, activating the optional CUDA overlay first."""
    try:
        from . import onnx_gpu_pack

        onnx_gpu_pack.activate()
    except Exception:  # noqa: BLE001 - GPU runtime pack is optional
        pass
    try:
        import onnxruntime as ort

        return ort
    except Exception:  # noqa: BLE001 - broken CUDA overlay falls back to bundled CPU ORT
        try:
            from . import onnx_gpu_pack

            onnx_gpu_pack.deactivate()
        except Exception:  # noqa: BLE001
            pass
        import onnxruntime as ort

        return ort


def is_installed() -> bool:
    if not _runtime_available():
        return False
    ok, _ = verify_files()
    return ok


def supports_language(lang_code: str) -> bool:
    return (lang_code or 'en').lower() in VERIFIED_LANGUAGE_CODES


# ---------------------------------------------------------------------------
# Resumable downloader
# ---------------------------------------------------------------------------

def _session():
    import requests

    session = requests.Session()
    session.headers.update({'User-Agent': 'DubVibe-Studio/1.0 (VoxCPM2-ONNX)'})
    return session


def _fetch_manifest(directory: Path) -> dict:
    existing = directory / 'manifest.json'
    if existing.is_file():
        try:
            manifest = _load_manifest(directory)
            return manifest
        except (OSError, ValueError):
            pass
    last_error: Exception | None = None
    for attempt in range(8):
        try:
            with _session() as session:
                response = session.get(MANIFEST_URL, timeout=(15, 30))
                response.raise_for_status()
                data = response.json()
            if not isinstance(data, dict) or not data.get('files') or not data.get('config'):
                raise ValueError('Hugging Face returned an invalid manifest.json')
            tmp = existing.with_suffix('.json.part')
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf-8')
            os.replace(tmp, existing)
            digest = _sha256_file(existing)
            if digest != KNOWN_MANIFEST_SHA256:
                logger.warning('[voxcpm_onnx] manifest sha256 %s differs from the pinned version.', digest)
            return data
        except Exception as error:  # noqa: BLE001 - network retry loop
            last_error = error
            time.sleep(min(6.0, 1.0 + attempt))
    raise RuntimeError(f'Could not fetch manifest.json: {last_error}')


def _download_one(
    session,
    url: str,
    dest: Path,
    expected_bytes: int,
    expected_sha: str,
    stop_event: threading.Event,
) -> None:
    part = dest.with_name(dest.name + '.part')
    dest.parent.mkdir(parents=True, exist_ok=True)

    def hash_ok(path: Path) -> bool:
        return not expected_sha or _sha256_file(path) == expected_sha

    if dest.is_file() and dest.stat().st_size == expected_bytes and hash_ok(dest):
        return
    if dest.is_file():
        dest.unlink()

    attempt = 0
    while True:
        if stop_event.is_set():
            raise RuntimeError('Download cancelled.')
        have = part.stat().st_size if part.is_file() else 0
        if have > expected_bytes:
            part.unlink(missing_ok=True)
            have = 0
        if have == expected_bytes:
            if hash_ok(part):
                os.replace(part, dest)
                return
            logger.warning('[voxcpm_onnx] SHA-256 mismatch for %s; restarting file.', dest.name)
            part.unlink(missing_ok=True)
            have = 0

        headers = {'Range': f'bytes={have}-'} if have else {}
        progressed = False
        try:
            with session.get(url, headers=headers, stream=True, timeout=(20, 45)) as response:
                if response.status_code == 416 and have:
                    part.unlink(missing_ok=True)
                    continue
                if response.status_code not in (200, 206):
                    raise RuntimeError(f'HTTP {response.status_code}')
                if response.status_code == 206:
                    content_range = response.headers.get('Content-Range', '')
                    match = re.match(r'bytes\s+(\d+)-', content_range)
                    if match and int(match.group(1)) != have:
                        raise RuntimeError('server returned an unexpected byte range')
                    mode = 'ab' if have else 'wb'
                else:
                    # Proxy/server ignored Range: restart from byte 0.
                    mode = 'wb'
                    have = 0
                written = have
                with part.open(mode) as handle:
                    for chunk in response.iter_content(1024 * 1024):
                        if stop_event.is_set():
                            raise RuntimeError('Download cancelled.')
                        if not chunk:
                            continue
                        handle.write(chunk)
                        written += len(chunk)
                        progressed = True
                        if written > expected_bytes:
                            raise RuntimeError('server returned more bytes than expected')
        except Exception as error:  # noqa: BLE001 - resumable retry loop
            attempt += 1
            if attempt >= 40:
                raise RuntimeError(f'Download failed for {dest.name}: {error}') from error
            time.sleep(min(5.0, 0.5 + attempt * 0.25))
            continue

        # A clean EOF below expected size means the connection dropped early.
        new_size = part.stat().st_size if part.is_file() else 0
        if new_size == expected_bytes:
            continue  # verify hash / finalize at the top of the loop
        if not progressed and new_size <= have:
            attempt += 1
            if attempt >= 40:
                raise RuntimeError(f'Download stalled for {dest.name}')
            time.sleep(min(5.0, 0.5 + attempt * 0.25))


def download(progress_cb=None) -> None:
    """Blocking, resumable per-file download of the 1.9 GB ONNX bundle."""
    directory = model_dir()
    # Old huggingface_hub partial cache is not used by this downloader.
    shutil.rmtree(directory / '.cache', ignore_errors=True)
    manifest = _fetch_manifest(directory)
    base_url = str(manifest.get('baseUrl') or f'https://huggingface.co/{REPO}/resolve/main/')
    if not base_url.endswith('/'):
        base_url += '/'
    tasks = [(rel, size, sha, base_url + rel) for rel, size, sha in _expected_files(manifest)]
    total_bytes = sum(size for _rel, size, _sha, _url in tasks) or 1

    def bytes_on_disk() -> int:
        got = 0
        for rel, size, _sha, _url in tasks:
            final = directory / rel
            part = directory / (rel + '.part')
            if final.is_file():
                got += min(size, final.stat().st_size)
            elif part.is_file():
                got += min(size, part.stat().st_size)
        return got

    stop_event = threading.Event()
    finished = threading.Event()

    def reporter() -> None:
        while not finished.wait(0.5):
            if progress_cb:
                try:
                    progress_cb(min(99, int(bytes_on_disk() * 100 / total_bytes)))
                except Exception:  # noqa: BLE001 - never kill the download over UI progress
                    pass

    if progress_cb:
        progress_cb(min(99, int(bytes_on_disk() * 100 / total_bytes)))
    watcher = threading.Thread(target=reporter, name='voxcpm-onnx-progress', daemon=True)
    watcher.start()
    errors: list[BaseException] = []
    try:
        with _session() as session:
            with ThreadPoolExecutor(max_workers=4, thread_name_prefix='voxcpm-onnx-dl') as pool:
                futures = {
                    pool.submit(_download_one, session, url, directory / rel, size, sha, stop_event): rel
                    for rel, size, sha, url in tasks
                }
                for future in as_completed(futures):
                    try:
                        future.result()
                    except BaseException as error:  # noqa: BLE001
                        stop_event.set()
                        errors.append(error)
        if errors:
            raise errors[0]
        ok, reason = verify_hashes(lambda pct: progress_cb and progress_cb(min(99, pct)))
        if not ok:
            raise RuntimeError(reason or 'Downloaded model failed verification.')
    finally:
        finished.set()
        watcher.join(timeout=2)
    if progress_cb:
        progress_cb(100)


# ---------------------------------------------------------------------------
# ONNX runtime
# ---------------------------------------------------------------------------

_CJK_RANGES = ((0x4E00, 0x9FFF), (0x3400, 0x4DBF), (0xF900, 0xFAFF), (0x20000, 0x2A6DF))


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return any(lo <= code <= hi for lo, hi in _CJK_RANGES)


class _OnnxEngine:
    """Loaded ONNX graphs plus the VoxCPM2 reference decode loop."""

    def __init__(self, directory: Path):
        import numpy as np
        from tokenizers import Tokenizer

        ort = _ort_module()

        self._np = np
        self.directory = directory
        manifest = _load_manifest(directory)
        config = manifest['config']
        self.config = config
        self.patch_size = int(config.get('patchSize', 4))
        self.feat_dim = int(config.get('featDim', 64))
        self.hidden = int(config['hidden'])
        self.vocab = int(config['vocab'])
        self.base_layers = int(config['baseLm']['layers'])
        self.residual_layers = int(config['residualLm']['layers'])
        self.input_sr = int(config.get('inputSampleRate', INPUT_SAMPLE_RATE))
        self.output_sr = int(config.get('outputSampleRate', OUTPUT_SAMPLE_RATE))
        self.samples_per_patch_in = int(config.get('samplesPerPatchIn16k', 2560))
        self.samples_per_patch_out = int(config.get('samplesPerPatchOut48k', 7680))
        self.max_kv = int(config.get('maxKvLength', 8192))
        defaults = config.get('defaults') or {}
        self.min_len = int(config.get('minLen', defaults.get('minLen', DEFAULT_MIN_LEN)))
        self.streaming_prefix_len = int(defaults.get('streamCtxPatches', 3)) + 1
        specials = config.get('specialTokens') or config.get('specialIds') or {}
        self.audio_start = int(specials.get('audioStart', 101))
        self.audio_end = int(specials.get('audioEnd', 102))
        self.ref_start = int(specials.get('refAudioStart', 103))
        self.ref_end = int(specials.get('refAudioEnd', 104))
        self.space_prefix = int(specials.get('spacePrefix', 59320))

        tok_entry = manifest.get('tokenizer')
        if isinstance(tok_entry, dict):
            tok_file = str(tok_entry.get('file') or 'tokenizer.json')
        else:
            tok_file = str(tok_entry or 'tokenizer.json')
        tok_cfg = config.get('tokenizer') if isinstance(config.get('tokenizer'), dict) else {}
        self.add_special_tokens = bool(tok_cfg.get('addSpecialTokens', False))
        self.tokenizer = Tokenizer.from_file(str(directory / tok_file))
        self.split_map = self._build_split_map() if bool(tok_cfg.get('cjkSplit', True)) else {}
        embed_cfg = config.get('embedding', {})
        shape = tuple(int(v) for v in embed_cfg.get('shape', [self.vocab, self.hidden]))
        self.embed_scale = float(embed_cfg.get('scale', 1.0))
        self.embed = np.memmap(
            directory / embed_cfg.get('file', 'embed_tokens.f16.bin'),
            dtype=np.float16,
            mode='r',
            shape=shape,
        )

        self.base_past_names = [
            f'past_key_values.{i}.{kind}' for i in range(self.base_layers) for kind in ('key', 'value')
        ]
        self.res_past_names = [
            f'past_key_values.{i}.{kind}' for i in range(self.residual_layers) for kind in ('key', 'value')
        ]
        self.base_out_names = [f'present.{i}.{kind}' for i in range(self.base_layers) for kind in ('key', 'value')]
        self.res_out_names = [f'present.{i}.{kind}' for i in range(self.residual_layers) for kind in ('key', 'value')]

        self.sessions: dict[str, object] = {}
        self.providers = self._create_sessions(ort)
        self._empty_kv_base = {name: np.zeros((1, 2, 0, 128), dtype=np.float16) for name in self.base_past_names}
        self._empty_kv_res = {name: np.zeros((1, 2, 0, 128), dtype=np.float16) for name in self.res_past_names}
        self._zero_feat_embed = np.zeros((1, 1, self.hidden), dtype=np.float16)
        self._zero_audio_mask = np.zeros((1, 1, 1), dtype=np.float16)
        self._one_audio_mask = np.ones((1, 1, 1), dtype=np.float16)

    def _build_split_map(self) -> dict[int, list[int]]:
        vocab = self.tokenizer.get_vocab()
        split_map: dict[int, list[int]] = {}
        for token, token_id in vocab.items():
            clean = token.replace('\u2581', '')
            if len(clean) >= 2 and all(_is_cjk(ch) for ch in clean):
                char_ids = [vocab.get(ch) for ch in clean]
                if all(char_id is not None for char_id in char_ids):
                    split_map[int(token_id)] = [int(char_id) for char_id in char_ids]
        return split_map

    def _create_sessions(self, ort) -> list[str]:
        available = list(ort.get_available_providers())
        requested = os.environ.get('DUBVIBE_ONNX_PROVIDER', '').strip().lower()
        try:
            threads = int(os.environ.get('DUBVIBE_ONNX_THREADS', '') or 0)
        except ValueError:
            threads = 0
        if threads <= 0:
            threads = max(1, min(8, os.cpu_count() or 4))
        graphs = {
            'feat_encoder': 'q4f16/feat_encoder.onnx',
            'base_lm': 'q4f16/base_lm.onnx',
            'residual_lm_step': 'q4f16/residual_lm_step.onnx',
            'locdit_step': 'q4f16/locdit_step.onnx',
            'vae_encoder': 'vae/vae_encoder.onnx',
            'vae_decoder': 'vae/vae_decoder.onnx',
        }

        def session_options(cpu: bool):
            options = ort.SessionOptions()
            options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            if cpu:
                options.intra_op_num_threads = threads
                options.inter_op_num_threads = 1
            else:
                options.intra_op_num_threads = 1
                options.inter_op_num_threads = 1
            return options

        use_cuda = (
            requested != 'cpu'
            and requested != 'directml'
            and 'CUDAExecutionProvider' in available
            and os.environ.get('DUBVIBE_ONNX_CUDA', '1') != '0'
        )
        provider_sets: list[list] = []
        if use_cuda:
            provider_sets.append([('CUDAExecutionProvider', {'device_id': 0}), 'CPUExecutionProvider'])
        provider_sets.append(['CPUExecutionProvider'])

        last_error: Exception | None = None
        for providers in provider_sets:
            sessions: dict[str, object] = {}
            is_cpu = providers == ['CPUExecutionProvider']
            try:
                for name, rel in graphs.items():
                    path = self.directory / rel
                    if not path.is_file():
                        raise FileNotFoundError(f'{rel} is missing')
                    sessions[name] = ort.InferenceSession(
                        str(path),
                        sess_options=session_options(is_cpu),
                        providers=providers,
                    )
                self.sessions = sessions
                used = list(providers if isinstance(providers, list) else [providers])
                logger.info('[voxcpm_onnx] Loaded 6 ONNX graphs on %s (threads=%s).', used[0], threads)
                return used
            except Exception as error:  # noqa: BLE001 - CUDA EP may be present but unusable
                last_error = error
                sessions.clear()
                if providers == ['CPUExecutionProvider']:
                    raise
                logger.warning('[voxcpm_onnx] CUDA provider init failed (%s); falling back to CPU.', error)
        raise RuntimeError(f'Could not initialise ONNX Runtime sessions: {last_error}')

    # -- tokenizer ---------------------------------------------------------

    def tokenize(self, text: str) -> list[int]:
        ids = list(self.tokenizer.encode(text, add_special_tokens=self.add_special_tokens).ids)
        if not self.split_map:
            return ids
        expanded: list[int] = []
        for token_id in ids:
            replacement = self.split_map.get(int(token_id))
            if replacement is not None:
                expanded.extend(replacement)
            else:
                expanded.append(int(token_id))
        return expanded

    def encode_text(self, text: str) -> list[int]:
        """Token ids for text, with the prepended space marker already applied by tokenizer.json."""
        if not text:
            return []
        return [int(token_id) for token_id in self.tokenize(text) if 0 <= int(token_id) < self.vocab]

    # -- audio front/back end ---------------------------------------------

    def encode_wav(self, path: Path, padding_mode: str = 'right'):
        np = self._np
        audio = self._load_audio_16k(path)
        patch_len = self.patch_size * 640  # 2560 samples at 16 kHz
        if audio.size % patch_len:
            pad = patch_len - (audio.size % patch_len)
            audio = np.pad(audio, (pad, 0) if padding_mode == 'left' else (0, pad))
        latents = self.sessions['vae_encoder'].run(
            ['latents'], {'audio': audio.astype(np.float32)[None, None, :]}
        )[0]
        frames = latents.shape[-1]
        if frames % self.patch_size:
            raise RuntimeError(f'VAE encoder returned {frames} latent frames, not a multiple of {self.patch_size}.')
        # (64, T*4) -> (T, 4, 64) patches, matching upstream feat.view(64, -1, 4).permute(1, 2, 0).
        patches = latents[0].reshape(64, frames // self.patch_size, self.patch_size).transpose(1, 2, 0)
        return np.ascontiguousarray(patches, dtype=np.float32)

    def _load_audio_16k(self, path: Path):
        np = self._np
        try:
            import soundfile as sf

            data, sample_rate = sf.read(str(path), dtype='float32', always_2d=True)
            mono = data[:, 0] if data.shape[1] == 1 else data.mean(axis=1)
        except Exception:
            import librosa

            mono, sample_rate = librosa.load(str(path), sr=None, mono=True)
            mono = np.asarray(mono, dtype=np.float32)
        if int(sample_rate) != self.input_sr:
            try:
                import soxr

                mono = soxr.resample(np.asarray(mono, dtype=np.float32), int(sample_rate), self.input_sr, quality='HQ')
            except Exception:
                import librosa

                mono = librosa.resample(np.asarray(mono, dtype=np.float32), orig_sr=int(sample_rate), target_sr=self.input_sr)
        return np.asarray(mono, dtype=np.float32)

    def _feat_encoder(self, feat):
        np = self._np
        return self.sessions['feat_encoder'].run(['feat_embed'], {'feat': np.ascontiguousarray(feat, dtype=self._np.float32)})[0]

    def _base_lm(self, text_embeds, feat_embeds, audio_mask, past: dict):
        feeds = dict(past)
        feeds.update(text_embeds=text_embeds, feat_embeds=feat_embeds, audio_mask=audio_mask)
        outputs = self.sessions['base_lm'].run(None, feeds)
        return outputs[0], outputs[1:]

    def _residual_lm(self, base_hidden, feat_embeds, audio_mask, past: dict):
        feeds = dict(past)
        feeds.update(base_hidden=base_hidden, feat_embeds=feat_embeds, audio_mask=audio_mask)
        outputs = self.sessions['residual_lm_step'].run(None, feeds)
        return outputs[0], outputs[1], outputs[2:]

    def _locdit_step(self, x, dit_hidden, cond, t: float, dt: float, cfg: float):
        np = self._np
        feeds = {
            'x': np.ascontiguousarray(x, dtype=np.float32),
            'dit_hidden': np.ascontiguousarray(dit_hidden, dtype=np.float16),
            'cond': np.ascontiguousarray(cond, dtype=np.float32),
            't': np.array(t, dtype=np.float32),
            'dt': np.array(dt, dtype=np.float32),
            'cfg': np.array(cfg, dtype=np.float32),
        }
        return self.sessions['locdit_step'].run(['x_next'], feeds)[0]

    def _decode_latents(self, patches):
        np = self._np
        total = int(patches.shape[0])
        if total <= DECODE_CHUNK_PATCHES:
            latents = np.ascontiguousarray(patches.transpose(2, 0, 1).reshape(1, 64, total * self.patch_size), dtype=np.float32)
            audio = self.sessions['vae_decoder'].run(['audio'], {'latents': latents})[0]
            return np.ascontiguousarray(audio[0, 0], dtype=np.float32)
        pieces: list = []
        start = 0
        while start < total:
            end = min(total, start + DECODE_CHUNK_PATCHES)
            warm = min(DECODE_CONTEXT_PATCHES, start) if start > 0 else 0
            chunk = patches[start - warm:end]
            latents = np.ascontiguousarray(chunk.transpose(2, 0, 1).reshape(1, 64, chunk.shape[0] * self.patch_size), dtype=np.float32)
            audio = self.sessions['vae_decoder'].run(['audio'], {'latents': latents})[0][0, 0]
            if warm:
                audio = audio[warm * self.samples_per_patch_out:]
            pieces.append(np.ascontiguousarray(audio[: (end - start) * self.samples_per_patch_out], dtype=np.float32))
            start = end
        return np.concatenate(pieces)

    # -- reference decode loop --------------------------------------------

    def build_prompt(self, text: str, reference_wav_path: str | None = None):
        np = self._np
        target_text = text
        target_ids = self.encode_text(target_text)
        if not target_ids:
            raise RuntimeError('VoxCPM2 ONNX tokenizer produced no tokens for the text.')
        target_length = len(target_ids)
        target_ids = target_ids + [self.audio_start]

        prefix_tokens: list[int] = []
        prefix_feat_parts = []
        prefix_audio_mask: list[int] = []
        ref_patches = 0
        if reference_wav_path:
            ref_feat = self.encode_wav(Path(reference_wav_path), padding_mode='right')
            ref_patches = int(ref_feat.shape[0])
            prefix_tokens = [self.ref_start] + [0] * ref_patches + [self.ref_end]
            prefix_feat_parts = [
                np.zeros((1, self.patch_size, self.feat_dim), dtype=np.float32),
                ref_feat,
                np.zeros((1, self.patch_size, self.feat_dim), dtype=np.float32),
            ]
            prefix_audio_mask = [0] + [1] * ref_patches + [0]

        total_tokens = prefix_tokens + target_ids
        seq_len = len(total_tokens)
        if seq_len + self.min_len + 2 >= self.max_kv:
            raise RuntimeError('Reference audio plus text is too long for the model context window.')

        zero_text_patches = np.zeros((len(target_ids), self.patch_size, self.feat_dim), dtype=np.float32)
        if prefix_feat_parts:
            feat = np.concatenate(prefix_feat_parts + [zero_text_patches], axis=0)
        else:
            feat = zero_text_patches
        audio_mask_list = prefix_audio_mask + [0] * len(target_ids)
        audio_mask = np.asarray(audio_mask_list, dtype=np.float16).reshape(1, seq_len, 1)
        feat_tensor = feat.reshape(1, seq_len, self.patch_size, self.feat_dim)

        # Text embedding table rows; zero at audio positions because base_lm adds text_embeds unmasked.
        text_embeds = np.zeros((1, seq_len, self.hidden), dtype=np.float16)
        text_positions = [i for i, flag in enumerate(audio_mask_list) if flag == 0]
        if text_positions:
            rows = self.embed[np.asarray([total_tokens[i] for i in text_positions], dtype=np.int64)]
            text_embeds[0, np.asarray(text_positions, dtype=np.int64)] = rows.astype(np.float16)
        if self.embed_scale != 1.0:
            text_embeds *= np.float16(self.embed_scale)

        feat_embeds = self._feat_encoder(feat_tensor)
        feat_embeds = np.ascontiguousarray(feat_embeds * audio_mask, dtype=np.float16)

        max_target_tokens = max(1, target_length)
        rule_patches = int(6 * max_target_tokens + 10)
        max_patches = min(max(rule_patches, 8), MAX_PATCHES_APP, max(1, self.max_kv - seq_len))
        init_prompt = None
        if reference_wav_path:
            # Reference-only mode is not a continuation; no prefix context patches are kept.
            init_prompt = None
        return {
            'tokens': total_tokens,
            'feat': feat,
            'text_embeds': text_embeds,
            'feat_embeds': feat_embeds,
            'audio_mask': audio_mask,
            'target_tokens': target_length,
            'max_patches': max_patches,
            'ref_patches': ref_patches,
            'seq_len': seq_len,
            'cond': np.ascontiguousarray(feat[-1], dtype=np.float32),
            'context_patches': init_prompt,
        }

    def generate_patches(
        self,
        prompt: dict,
        *,
        steps: int = DEFAULT_INFERENCE_TIMESTEPS,
        cfg_value: float = DEFAULT_CFG_VALUE,
        temperature: float = DEFAULT_TEMPERATURE,
        sway_coef: float = DEFAULT_SWAY_COEF,
        seed: int | None = None,
        progress_cb=None,
    ):
        np = self._np
        steps = max(3, min(20, int(steps)))
        # Prefill base LM.
        hidden, base_present = self._base_lm(
            prompt['text_embeds'], prompt['feat_embeds'], prompt['audio_mask'], self._empty_kv_base
        )
        base_kv = dict(zip(self.base_past_names, base_present))
        # Prefill residual LM (dsit_hidden / stop_logits correspond to last position).
        dit_hidden, stop_logits, res_present = self._residual_lm(
            hidden, prompt['feat_embeds'], prompt['audio_mask'], self._empty_kv_res
        )
        res_kv = dict(zip(self.res_past_names, res_present))
        cond = prompt['cond'][None, :, :]
        max_patches = int(prompt['max_patches'])
        min_len = self.min_len

        rng = np.random.default_rng(seed)
        t_span = np.linspace(1.0, 0.0, steps + 1, dtype=np.float32)
        t_span = (t_span + sway_coef * (np.cos(np.pi / 2 * t_span) - 1.0 + t_span)).astype(np.float32)
        zero_init_steps = max(1, int(len(t_span) * 0.04))

        gen = np.zeros((max_patches, self.patch_size, self.feat_dim), dtype=np.float32)
        count = 0
        for index in range(max_patches):
            z = (rng.standard_normal((1, 64, self.patch_size)) * temperature).astype(np.float32)
            x = np.ascontiguousarray(z.transpose(0, 2, 1))
            t = float(t_span[0])
            dt = float(t_span[0] - t_span[1])
            for step in range(1, steps + 1):
                if step > zero_init_steps:
                    x = self._locdit_step(x, dit_hidden, cond, t, dt, float(cfg_value))
                t = t - dt
                if step < steps:
                    dt = t - float(t_span[step + 1])
            pred_feat = x[0]  # [4, 64]
            gen[count] = pred_feat
            count += 1
            cond = x  # [1, 4, 64]
            if progress_cb:
                try:
                    progress_cb(index + 1, max_patches)
                except Exception:  # noqa: BLE001
                    pass
            # Stop rule: stop logits belong to the LM state that produced this patch; tested BEFORE the LM step.
            if index > min_len and float(stop_logits[0, 1]) > float(stop_logits[0, 0]):
                break
            if index + 1 >= max_patches:
                break
            # LM step: base_lm consumes the new patch embedding as text; residual step applies FSQ and fusion.
            curr_embed = self._feat_encoder(pred_feat.reshape(1, 1, self.patch_size, self.feat_dim))
            hidden, base_present = self._base_lm(
                curr_embed, self._zero_feat_embed, self._zero_audio_mask, base_kv
            )
            base_kv = dict(zip(self.base_past_names, base_present))
            dit_hidden, stop_logits, res_present = self._residual_lm(
                hidden, curr_embed, self._one_audio_mask, res_kv
            )
            res_kv = dict(zip(self.res_past_names, res_present))
        return gen[:count], int(max_patches)

    def synthesize_waveform(
        self,
        text: str,
        reference_wav_path: str | None = None,
        *,
        steps: int = DEFAULT_INFERENCE_TIMESTEPS,
        cfg_value: float = DEFAULT_CFG_VALUE,
        temperature: float = DEFAULT_TEMPERATURE,
        sway_coef: float = DEFAULT_SWAY_COEF,
        seed: int | None = None,
        progress_cb=None,
    ):
        started = time.perf_counter()
        prompt = self.build_prompt(text, reference_wav_path)
        patches, max_patches = self.generate_patches(
            prompt,
            steps=steps,
            cfg_value=cfg_value,
            temperature=temperature,
            sway_coef=sway_coef,
            seed=seed,
            progress_cb=progress_cb,
        )
        waveform = self._decode_latents(patches)
        elapsed = time.perf_counter() - started
        duration = waveform.size / float(self.output_sr)
        logger.info(
            '[voxcpm_onnx] %d patches (limit %d) in %.2fs, audio %.2fs (%.2fx realtime)',
            patches.shape[0], max_patches, elapsed, duration, (elapsed / duration) if duration > 0 else 0.0,
        )
        return waveform


def _load() -> _OnnxEngine:
    with _LOAD_LOCK:
        engine = _LOADED.get(ENGINE_ID)
        if engine is None:
            ok, reason = verify_files()
            if not ok:
                raise RuntimeError(f'{NAME} is not installed: {reason}')
            engine = _OnnxEngine(model_dir())
            _LOADED[ENGINE_ID] = engine
        return engine  # type: ignore[return-value]


def unload() -> None:
    with _LOAD_LOCK:
        removed = _LOADED.pop(ENGINE_ID, None)
    if removed is not None:
        try:
            import gc

            del removed
            gc.collect()
        except Exception:  # noqa: BLE001
            pass


def loaded() -> bool:
    return ENGINE_ID in _LOADED


def resolve_device() -> str:
    if os.environ.get('DUBVIBE_ONNX_CUDA', '1') == '0':
        return 'cpu'
    if os.environ.get('DUBVIBE_ONNX_PROVIDER', '').strip().lower() in ('cpu', 'directml'):
        return 'cpu'
    try:
        ort = _ort_module()
        if 'CUDAExecutionProvider' in ort.get_available_providers():
            return 'cuda'
    except Exception:  # noqa: BLE001
        pass
    return 'cpu'


def hardware_report() -> dict:
    from . import model_manager

    total_gb, available_gb = model_manager._memory_status_gb()
    device = resolve_device()
    gpu = None
    vram_gb = None
    try:
        import torch

        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
            vram_gb = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 1)
    except Exception:  # noqa: BLE001
        pass
    if gpu is None:
        try:
            from . import cuda_pack

            info = cuda_pack.nvidia_gpu_info()
            if info:
                gpu = str(info.get('name'))
                vram_gb = float(info.get('vram_gb') or 0.0) or None
        except Exception:  # noqa: BLE001
            pass
    note = None
    if device == 'cpu':
        note = 'ONNX Runtime 4-bit int4 weights on CPU (lightweight, no PyTorch model load needed).'
        fits = available_gb <= 0 or available_gb >= LOAD_RAM_GB
        reason = None if fits else (
            f'Only {available_gb} GB RAM free; {NAME} needs about {LOAD_RAM_GB:.0f} GB. '
            'Close other apps first.'
        )
    else:
        fits = True
        reason = None
        note = 'ONNX Runtime CUDA provider (int4 graphs, ~2 GB VRAM).'
    return {
        'device': device,
        'quantized_4bit': True,
        'gpu': gpu,
        'vram_gb': vram_gb,
        'ram_total_gb': total_gb,
        'ram_available_gb': available_gb,
        'fits': fits,
        'reason': reason,
        'note': note,
        'loaded': loaded(),
        'runtime': 'onnxruntime',
    }


class VoxCPMOnnxProvider(TextToSpeechProvider):
    """Offline lightweight Khmer/English TTS with reference voice cloning."""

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
        seed: int | None = None,
    ) -> dict:
        import numpy as np
        import soundfile as sf

        if not is_installed():
            raise RuntimeError(f'{NAME} is not installed. Download it from AI Models first.')
        cleaned = _shared._clean_text(text or '')
        if not cleaned:
            raise RuntimeError(f'{NAME} needs non-empty text.')

        if reference_wav_path:
            ok_ref, ref_issues = _shared.validate_reference_wav(Path(reference_wav_path))
            if not ok_ref:
                logger.warning('[voxcpm_onnx] Reference audio warnings (%s): %s', reference_wav_path, '; '.join(ref_issues))

        settings = get_settings()
        is_khmer = (language or '').lower() == 'km' or _shared._has_khmer(cleaned)
        cfg = (
            float(cfg_value) if cfg_value is not None
            else (float(settings['cfg_value']) if settings['cfg_value'] is not None else DEFAULT_CFG_VALUE)
        )
        steps = int(inference_timesteps if inference_timesteps is not None else settings['inference_timesteps'])
        prompt = voice_prompt if voice_prompt is not None else str(settings.get('voice_prompt') or '')
        lufs = float(target_lufs if target_lufs is not None else settings.get('target_lufs', DEFAULT_TARGET_LUFS))
        spoken_text = cleaned if reference_wav_path else apply_voice_prompt(cleaned, prompt)

        engine = _load()
        with _INFERENCE_LOCK:
            waveform = engine.synthesize_waveform(
                spoken_text,
                reference_wav_path=reference_wav_path,
                steps=max(3, min(20, steps)),
                cfg_value=cfg,
                temperature=DEFAULT_TEMPERATURE,
                sway_coef=DEFAULT_SWAY_COEF,
                seed=seed,
            )

        waveform = _shared._trim_and_fade_waveform(np.asarray(waveform, dtype=np.float32), OUTPUT_SAMPLE_RATE)
        if waveform.size == 0:
            raise RuntimeError(f'{NAME} produced empty audio.')
        peak = float(np.max(np.abs(waveform)))
        if peak > 1.0:
            waveform = waveform / peak

        target = Path(output_path)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == '.mp3':
            sf.write(str(target), waveform, OUTPUT_SAMPLE_RATE, format='MP3')
        else:
            sf.write(str(target), waveform, OUTPUT_SAMPLE_RATE, subtype='PCM_16')
        _shared._normalize_wav_loudness(target, target_lufs=lufs, sample_rate=OUTPUT_SAMPLE_RATE)
        _shared._apply_speed_atempo(target, speed, max_atempo=MAX_ATEMPO)
        return {
            'provider': f'{ENGINE_ID} (Offline)',
            'voice': voice or 'auto',
            'path': str(target),
        }
