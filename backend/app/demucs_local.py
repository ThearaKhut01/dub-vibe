"""Demucs 4-stem HTDemucs studio separation model, managed like the other models.

HTDemucs v4 (4-stem: vocals / drums / bass / other) isolates speech noticeably
cleaner than the 6-stem variant (htdemucs_6s), whose extra guitar/piano heads
leave more vocal bleed in the accompaniment stems. Separation loads the
safetensors files straight from the shared model store — no Hub cache lookup,
no network at separation time.

Weights come from the HuggingFace hub (repo ``adefossez/HTDemucs``) and are
cached inside the shared model store — see main.py which points HF_HUB_CACHE at
``%LOCALAPPDATA%\\DubVibe Studio\\models\\huggingface`` before huggingface_hub is
imported. Separation requires this model; download it in the AI Model Manager
(or it is fetched automatically on the first separation run).
"""
from __future__ import annotations

from pathlib import Path

from .providers import models_root

DEMUCS_MODEL_NAME = 'htdemucs'
DEMUCS_REPO_ID = 'adefossez/HTDemucs'
DEMUCS_SIZE_MB = 80  # 955717e8.safetensors is ~80.1 MiB (yaml is negligible)
DEFAULT_SIGNATURE = '955717e8'
LEGACY_MODEL_NAME = 'htdemucs_6s'
LEGACY_REPO_ID = 'adefossez/HTDemucs-6s'


def hf_cache_dir() -> Path:
    """Where the HuggingFace hub cache lives (must match HF_HUB_CACHE set in main.py)."""
    directory = models_root() / 'huggingface'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def demucs_dir() -> Path:
    """Where the checkpoint files are stored (shared model store, not the Hub cache)."""
    directory = models_root() / 'demucs' / DEMUCS_MODEL_NAME
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _yaml_path() -> Path:
    return demucs_dir() / f'{DEMUCS_MODEL_NAME}.yaml'


def signature_names() -> list[str]:
    """Model signatures listed in the downloaded bag yaml (empty when missing)."""
    yaml_path = _yaml_path()
    if not yaml_path.is_file():
        return []
    try:
        import yaml as yaml_lib

        bag = yaml_lib.safe_load(yaml_path.read_text(encoding='utf-8')) or {}
    except Exception:
        return []
    return [str(sig) for sig in (bag.get('models') or []) if sig]


def checkpoint_files() -> list[Path]:
    """Downloaded weight/config files, empty when the model is not installed."""
    files: list[Path] = []
    yaml_path = _yaml_path()
    if yaml_path.is_file():
        files.append(yaml_path)
    for sig in signature_names():
        weight = demucs_dir() / f'{sig}.safetensors'
        if weight.is_file():
            files.append(weight)
    return files


def is_installed() -> bool:
    signatures = signature_names()
    if not signatures:
        return False
    return all((demucs_dir() / f'{sig}.safetensors').is_file() for sig in signatures)


def installed_size_mb() -> float | None:
    weights = [path for path in checkpoint_files() if path.suffix == '.safetensors']
    if not weights:
        return None
    return round(sum(path.stat().st_size for path in weights) / (1024 * 1024), 1)


def download_with_progress(progress_cb=None) -> None:
    """Blocking download of the htdemucs (4-stem) weights into the shared store."""
    from .hf_progress import download_file

    target = demucs_dir()
    yaml_path = Path(download_file(DEMUCS_REPO_ID, f'{DEMUCS_MODEL_NAME}.yaml', local_dir=target))
    import yaml as yaml_lib

    with open(yaml_path, encoding='utf-8') as handle:
        bag = yaml_lib.safe_load(handle) or {}
    signatures = [str(sig) for sig in (bag.get('models') or [DEFAULT_SIGNATURE])]
    for signature in signatures:
        download_file(DEMUCS_REPO_ID, f'{signature}.safetensors', local_dir=target,
                      progress_cb=progress_cb)
    if progress_cb:
        progress_cb(100)


def legacy_cleanup_paths() -> list[Path]:
    """Old 6-stem checkpoint locations removed together with the model."""
    paths = [models_root() / 'demucs' / LEGACY_MODEL_NAME]
    for repo in (DEMUCS_REPO_ID, LEGACY_REPO_ID):
        cache_name = f'models--{repo.replace("/", "--")}'
        paths.append(hf_cache_dir() / cache_name)
    return paths


def load_model():
    """Load the managed 4-stem HTDemucs bag from local files (never the network)."""
    import yaml as yaml_lib
    from demucs.apply import BagOfModels
    from demucs.hf import load_safetensors_model

    directory = demucs_dir()
    yaml_path = directory / f'{DEMUCS_MODEL_NAME}.yaml'
    if not yaml_path.is_file():
        raise FileNotFoundError(f'Demucs model config is missing: {yaml_path}')
    with open(yaml_path, encoding='utf-8') as handle:
        bag = yaml_lib.safe_load(handle) or {}
    signatures = [str(sig) for sig in (bag.get('models') or [DEFAULT_SIGNATURE])]
    models = []
    for signature in signatures:
        weight_path = directory / f'{signature}.safetensors'
        if not weight_path.is_file():
            raise FileNotFoundError(f'Demucs model weights are missing: {weight_path}')
        models.append(load_safetensors_model(weight_path))
    model = BagOfModels(models, bag.get('weights'), bag.get('segment'))
    model.eval()
    return model


def separate_track(media_path: str | Path, out_dir: str | Path, device: str = 'cpu',
                   progress_cb=None) -> dict[str, Path]:
    """Run HTDemucs 4-stem locally; returns {stem: wav path} (vocals/drums/bass/other)."""
    import torch
    from demucs.apply import apply_model
    from demucs.audio import AudioFile

    model = load_model()
    wav = AudioFile(str(media_path)).read(
        streams=0, samplerate=model.samplerate, channels=model.audio_channels,
    )
    wav = wav.float()
    if wav.ndim == 1:
        wav = wav.unsqueeze(0)
    ref = wav.mean(0)
    mean = ref.mean()
    std = ref.std() + 1e-8

    callback = None
    if progress_cb is not None:
        def callback(info: dict) -> None:  # type: ignore[misc]
            try:
                length = float(info.get('audio_length') or 0)
                offset = float(info.get('segment_offset') or 0)
                if length > 0:
                    progress_cb(max(0, min(99, int(100 * offset / length))))
            except Exception:
                pass

    with torch.no_grad():
        separated = apply_model(
            model,
            ((wav - mean) / std)[None],
            shifts=1,
            split=True,
            overlap=0.25,
            device=device,
            num_workers=0,
            progress=False,
            callback=callback,
        )
    separated = separated * std + mean

    track_dir = Path(out_dir) / DEMUCS_MODEL_NAME
    track_dir.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    import numpy as np
    import soundfile as sf

    for name, source in zip(model.sources, separated[0]):
        destination = track_dir / f'{name}.wav'
        # Float32 WAV preserves the model's exact stem levels and sample count:
        # no per-stem rescale (which shifted levels in the final mix), no 16-bit
        # quantization, and no resampling beyond the model's native rate.
        data = source.detach().cpu().numpy().astype(np.float32, copy=False)
        if data.ndim == 2:
            data = data.T
        sf.write(str(destination), data, int(model.samplerate), subtype='FLOAT')
        written[name] = destination
    del model, wav, separated
    return written
