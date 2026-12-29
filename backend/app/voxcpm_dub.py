"""VoxCPM Dub: clone each speaker's voice for the DUB pipeline.

Each translated line is synthesized with VoxCPM2 in clone mode. The reference clip is cut
from the project's source audio at the speaker's own speech, so the output keeps that voice.
The result uses the same `audio_segments` shape as the Edge dub path, so overlap fitting
and export work unchanged. The engine is selected in DUB mode as `voxcpm_clone`.

VoxCPM2 is only verified for English in this app (see voxcpm_local.VERIFIED_LANGUAGE_CODES),
so other target languages are rejected up front rather than producing garbled audio.
"""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .providers import get_storage_dir

REFERENCE_MIN_SECONDS = 4.0
REFERENCE_MAX_SECONDS = 12.0

BUILTIN_VOICES: tuple[dict[str, str], ...] = (
    {'id': 'khmer_male', 'name': 'Khmer Male', 'khmer_label': 'បុរសខ្មែរ', 'category': 'Adult', 'filename': 'khmer_male.wav'},
    {'id': 'khmer_female', 'name': 'Khmer Female', 'khmer_label': 'ស្ត្រីខ្មែរ', 'category': 'Adult', 'filename': 'khmer_female.wav'},
    {'id': 'khmer_elder_man', 'name': 'Khmer Elderly Man', 'khmer_label': 'លោកតាខ្មែរ', 'category': 'Elder', 'filename': 'khmer_elder_man.wav'},
    {'id': 'khmer_elder_woman', 'name': 'Khmer Elderly Woman', 'khmer_label': 'លោកយាយខ្មែរ', 'category': 'Elder', 'filename': 'khmer_elder_woman.wav'},
    {'id': 'khmer_boy', 'name': 'Khmer Young Boy', 'khmer_label': 'ក្មេងប្រុសខ្មែរ', 'category': 'Child', 'filename': 'khmer_boy.wav'},
    {'id': 'khmer_girl', 'name': 'Khmer Young Girl', 'khmer_label': 'ក្មេងស្រីខ្មែរ', 'category': 'Child', 'filename': 'khmer_girl.wav'},
)


def builtin_voices_dir() -> Path:
    """Locate bundled Khmer reference voices in both dev and PyInstaller frozen builds."""
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        bundled = Path(meipass) / 'backend' / 'assets' / 'voices' / 'khmer'
        if bundled.is_dir():
            return bundled
    return Path(__file__).resolve().parent.parent / 'assets' / 'voices' / 'khmer'


def builtin_voice_path(voice_id: str) -> Path | None:
    entry = next((item for item in BUILTIN_VOICES if item['id'] == voice_id), None)
    if entry is None:
        return None
    path = builtin_voices_dir() / entry['filename']
    return path if path.is_file() else None


def list_builtin_voices() -> list[dict[str, Any]]:
    base = builtin_voices_dir()
    items: list[dict[str, Any]] = []
    for entry in BUILTIN_VOICES:
        path = base / entry['filename']
        available = path.is_file() and path.stat().st_size > 44
        dur = round(max(0.0, (path.stat().st_size - 44) / (48000 * 2)), 1) if available else 0.0
        items.append({
            'id': entry['id'],
            'name': entry['name'],
            'khmer_label': entry['khmer_label'],
            'category': entry['category'],
            'available': available,
            'duration_s': dur,
        })
    return items


def apply_builtin_reference(project_id: str, speaker: str, voice_id: str) -> Path:
    """Assign one of the bundled Khmer reference voices to `speaker` (or `__all__`)."""
    src = builtin_voice_path(voice_id)
    if src is None:
        raise ValueError(f'Built-in voice "{voice_id}" is not available.')
    target = custom_ref_path(project_id, speaker)
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, target)
    return target

def dub_dir(project_id: str) -> Path:
    # Project work files live with the rest of the project data (same root as
    # main.DATA_ROOT), so deleting a project removes them and DUBVIBE_DATA_DIR applies.
    directory = get_storage_dir('data') / project_id / 'voxcpm-dub'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def check_project(project: dict[str, Any], target_language: str, *, engine: str = 'local') -> None:
    """Raise ValueError with a user-facing message when the project can't be dubbed with VoxCPM."""
    from . import voxcpm_local, voxcpm_onnx

    module = voxcpm_onnx if engine == 'onnx' else voxcpm_local
    engine_label = 'VoxCPM2 ONNX 4-bit Fast' if engine == 'onnx' else 'VoxCPM'
    if not module.supports_language(_lang_code(target_language)):
        raise ValueError(
            f'{engine_label} dubbing supports only the verified languages ({", ".join(sorted(module.VERIFIED_LANGUAGE_CODES))}). '
            f'"{target_language}" is not verified. Use DUB MODE for this language.'
        )
    if not project.get('media_path') or not Path(str(project['media_path'])).is_file():
        raise ValueError('Import a video into the project first.')
    segments = project.get('segments') or []
    if not segments:
        raise ValueError('Transcribe the video first.')
    if any(not segment.get('translation') for segment in segments):
        raise ValueError('Translate the transcript before VoxCPM dubbing.')


def _lang_code(language: str) -> str:
    from .providers import _resolve_lang_code

    return _resolve_lang_code(language)


def _speaker_key(segment: dict[str, Any]) -> str:
    return str(segment.get('speaker') or 'Speaker 1')


def _reference_name(key: str) -> str:
    return 'ref-' + ''.join(ch if ch.isalnum() else '_' for ch in key) + '.wav'


def custom_ref_dir(project_id: str) -> Path:
    directory = dub_dir(project_id) / 'custom'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def custom_ref_path(project_id: str, speaker: str) -> Path:
    return custom_ref_dir(project_id) / _reference_name(speaker)


def _cut_reference(ffmpeg: str, source: str, segment: dict[str, Any], target: Path) -> bool:
    """Cut a clean, silence-trimmed, normalized reference clip for one line from source audio."""
    start = float(segment.get('start') or 0)
    end = float(segment.get('end') or start)
    length = min(REFERENCE_MAX_SECONDS, max(REFERENCE_MIN_SECONDS, end - start))
    # Trim leading silence and normalize loudness so VoxCPM2 clones clean voice timbre.
    clean_cmd = [
        ffmpeg, '-y', '-ss', f'{start:.3f}', '-t', f'{length:.3f}', '-i', source,
        '-vn', '-af', 'silenceremove=start_periods=1:start_threshold=-45dB:detection=peak,loudnorm=I=-16:TP=-1.5:LRA=11',
        '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le', str(target),
    ]
    result = subprocess.run(clean_cmd, capture_output=True, text=True)
    if result.returncode == 0 and target.is_file() and target.stat().st_size > 48000:
        return True
    # Fallback to plain cut if silence removal stripped an ultra-quiet clip.
    plain_cmd = [
        ffmpeg, '-y', '-ss', f'{start:.3f}', '-t', f'{length:.3f}', '-i', source,
        '-vn', '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le', str(target),
    ]
    result = subprocess.run(plain_cmd, capture_output=True, text=True)
    return result.returncode == 0 and target.is_file() and target.stat().st_size > 0


def save_custom_reference(ffmpeg: str, project_id: str, speaker: str, uploaded_path: Path) -> Path:
    """Convert an uploaded audio clip into a clean 48 kHz mono reference WAV (max 12s)."""
    target = custom_ref_path(project_id, speaker)
    clean_cmd = [
        ffmpeg, '-y', '-i', str(uploaded_path), '-t', f'{REFERENCE_MAX_SECONDS:.1f}',
        '-vn', '-af', 'silenceremove=start_periods=1:start_threshold=-45dB:detection=peak,loudnorm=I=-16:TP=-1.5:LRA=11',
        '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le', str(target),
    ]
    result = subprocess.run(clean_cmd, capture_output=True, text=True)
    if result.returncode == 0 and target.is_file() and target.stat().st_size > 24000:
        return target
    plain_cmd = [
        ffmpeg, '-y', '-i', str(uploaded_path), '-t', f'{REFERENCE_MAX_SECONDS:.1f}',
        '-vn', '-ac', '1', '-ar', '48000', '-acodec', 'pcm_s16le', str(target),
    ]
    result = subprocess.run(plain_cmd, capture_output=True, text=True)
    if result.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f'Could not decode reference audio: {result.stderr[-200:]}')
    return target


def delete_custom_reference(project_id: str, speaker: str) -> bool:
    path = custom_ref_path(project_id, speaker)
    if path.is_file():
        path.unlink(missing_ok=True)
        return True
    return False


def resolve_speaker_reference(project_id: str, speaker: str, work: Path | None = None) -> Path | None:
    """Return the active reference WAV for `speaker` (custom speaker -> custom __all__ -> auto)."""
    custom = custom_ref_path(project_id, speaker)
    if custom.is_file():
        return custom
    global_custom = custom_ref_path(project_id, '__all__')
    if global_custom.is_file():
        return global_custom
    base = work or dub_dir(project_id)
    auto_path = base / _reference_name(speaker)
    return auto_path if auto_path.is_file() else None


def build_references(ffmpeg: str, project: dict[str, Any], work: Path) -> dict[str, Path]:
    """One reference clip per speaker, preferring custom uploads, then Demucs vocals, then source audio."""
    work.mkdir(parents=True, exist_ok=True)
    project_id = str(project.get('id') or '')
    vocals = (project.get('stems') or {}).get('voices') or project.get('vocals_path')
    source = str(vocals) if vocals and Path(str(vocals)).is_file() else str(project.get('media_path') or '')
    best: dict[str, dict[str, Any]] = {}
    for segment in project.get('segments') or []:
        key = _speaker_key(segment)
        length = float(segment.get('end') or 0) - float(segment.get('start') or 0)
        if key not in best or length > float(best[key].get('end') or 0) - float(best[key].get('start') or 0):
            best[key] = segment
    global_custom = custom_ref_path(project_id, '__all__') if project_id else None
    has_global = bool(global_custom and global_custom.is_file())
    references: dict[str, Path] = {}
    for key, segment in best.items():
        custom = custom_ref_path(project_id, key) if project_id else None
        if custom and custom.is_file():
            references[key] = custom
            continue
        if has_global and global_custom is not None:
            references[key] = global_custom
            continue
        target = work / _reference_name(key)
        if source and _cut_reference(ffmpeg, source, segment, target):
            references[key] = target
    return references


def list_references(ffmpeg: str | None, project: dict[str, Any], project_id: str) -> list[dict[str, Any]]:
    """Return every speaker's reference status (building missing auto clips when media is ready)."""
    work = dub_dir(project_id)
    speakers: list[str] = []
    line_counts: dict[str, int] = {}
    speaker_genders: dict[str, str | None] = {}
    for segment in project.get('segments') or []:
        key = _speaker_key(segment)
        if key not in speakers:
            speakers.append(key)
        line_counts[key] = line_counts.get(key, 0) + 1
        seg_gender = segment.get('gender')
        if seg_gender in ('Male', 'Female') and key not in speaker_genders:
            speaker_genders[key] = str(seg_gender)
    if not speakers:
        speakers = ['Speaker 1']

    # Build auto references if ffmpeg and media are available and not yet cut.
    if ffmpeg and project.get('media_path') and Path(str(project['media_path'])).is_file() and project.get('segments'):
        missing = [s for s in speakers if not (work / _reference_name(s)).is_file()]
        if missing:
            build_references(ffmpeg, {**project, 'id': project_id}, work)

    global_custom = custom_ref_path(project_id, '__all__')
    items: list[dict[str, Any]] = []
    if global_custom.is_file():
        size_bytes = global_custom.stat().st_size
        dur = round(max(0.0, (size_bytes - 44) / (48000 * 2)), 1)
        items.append({
            'speaker': '__all__',
            'label': 'All Speakers (Global Override)',
            'has_reference': True,
            'is_custom': True,
            'duration_s': dur,
            'line_count': sum(line_counts.values()),
            'gender': None,
        })

    for speaker in speakers:
        custom = custom_ref_path(project_id, speaker)
        auto = work / _reference_name(speaker)
        active = custom if custom.is_file() else (auto if auto.is_file() else None)
        dur = round(max(0.0, (active.stat().st_size - 44) / (48000 * 2)), 1) if active else 0.0
        items.append({
            'speaker': speaker,
            'label': speaker,
            'has_reference': active is not None,
            'is_custom': custom.is_file(),
            'duration_s': dur,
            'line_count': line_counts.get(speaker, 0),
            'gender': speaker_genders.get(speaker),
        })
    return items


def auto_detect_characters(ffmpeg: str, project: dict[str, Any], project_id: str) -> dict[str, Any]:
    """Cluster transcript segments into distinct characters (Speaker 1..N) and cut per-character references."""
    from . import speaker_diarization

    segments = project.get('segments') or []
    if not segments:
        raise ValueError('Transcribe the video first before detecting characters.')
    vocals = (project.get('stems') or {}).get('voices') or project.get('vocals_path')
    source = str(vocals) if vocals and Path(str(vocals)).is_file() else str(project.get('media_path') or '')
    if not source or not Path(source).is_file():
        raise ValueError('Import a video into the project first.')
    if not speaker_diarization.is_available():
        raise ValueError('Speaker diarization (resemblyzer) is not installed.')

    labels, genders = speaker_diarization.assign_speakers(source, segments, ffmpeg)
    for segment, label in zip(segments, labels):
        segment['speaker'] = label
        info = genders.get(label) or {}
        if info.get('gender') in ('Male', 'Female'):
            segment['gender'] = info['gender']

    work = dub_dir(project_id)
    # Remove stale auto-cut clips so new character clusters get fresh references.
    for old in work.glob('ref-*.wav'):
        old.unlink(missing_ok=True)
    build_references(ffmpeg, {**project, 'id': project_id}, work)
    refs = list_references(ffmpeg, project, project_id)
    unique_speakers = sorted({label for label in labels})
    return {
        'speaker_count': len(unique_speakers),
        'speakers': unique_speakers,
        'genders': genders,
        'references': refs,
    }


CLONE_ENGINE = 'voxcpm_clone'


def synthesize_clone_line(
    text: str,
    reference: Path,
    out_path: Path,
    *,
    cfg_value: float | None = None,
    inference_timesteps: int | None = None,
    speed: float = 1.0,
    engine: str = 'local',
) -> Path:
    """Speak one translated line in the reference speaker's voice. Raises on failure.

    Used by the DUB pipeline when the voice engine is VoxCPM clone. It never falls back
    to another engine, so a line can't silently lose the cloned voice.
    """
    import numpy as np
    import soundfile as sf

    from . import voxcpm_local, voxcpm_onnx

    if engine == 'onnx':
        if not voxcpm_onnx.is_installed():
            raise RuntimeError('VoxCPM2 ONNX 4-bit Fast is not installed. Install it from AI Models first.')
        cleaned = voxcpm_onnx._shared._clean_text(text or '')
        if not cleaned:
            raise ValueError('Line has no translated text to speak.')
        settings = voxcpm_onnx.get_settings()
        cfg = (
            float(cfg_value) if cfg_value is not None
            else (float(settings['cfg_value']) if settings['cfg_value'] is not None else voxcpm_onnx.DEFAULT_CFG_VALUE)
        )
        steps = max(3, min(20, int(inference_timesteps if inference_timesteps is not None else settings['inference_timesteps'])))
        model = voxcpm_onnx._load()
        with voxcpm_onnx._INFERENCE_LOCK:
            waveform = model.synthesize_waveform(
                cleaned,
                reference_wav_path=str(reference),
                steps=steps,
                cfg_value=cfg,
                seed=None,
            )
        array = np.asarray(waveform, dtype=np.float32).squeeze()
        if array.size == 0:
            raise RuntimeError('VoxCPM2 ONNX produced empty audio for a line.')
        peak = float(np.max(np.abs(array)))
        if peak > 1.0:
            array = array / peak
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(str(out_path), array, voxcpm_onnx.OUTPUT_SAMPLE_RATE, subtype='PCM_16')
        voxcpm_local._apply_speed_atempo(out_path, speed, max_atempo=voxcpm_onnx.MAX_ATEMPO)
        return out_path

    if not voxcpm_local.is_installed():
        raise RuntimeError('VoxCPM2 is not installed. Download it from AI Models first.')
    cleaned = voxcpm_local._clean_text(text or '')
    if not cleaned:
        raise ValueError('Line has no translated text to speak.')
    settings = voxcpm_local.get_settings()
    model = voxcpm_local._load()
    sample_rate = int(getattr(model.tts_model, 'sample_rate', 48000))
    cfg = (
        float(cfg_value) if cfg_value is not None
        else (float(settings['cfg_value']) if settings['cfg_value'] is not None else (2.5 if voxcpm_local._has_khmer(cleaned) else 2.0))
    )
    steps = max(3, min(20, int(inference_timesteps if inference_timesteps is not None else settings['inference_timesteps'])))
    with voxcpm_local._INFERENCE_LOCK:
        waveform = model.generate(
            text=cleaned, reference_wav_path=str(reference), cfg_value=cfg, inference_timesteps=steps,
        )
    array = np.asarray(waveform, dtype=np.float32).squeeze()
    if array.size == 0:
        raise RuntimeError('VoxCPM2 produced empty audio for a line.')
    peak = float(np.max(np.abs(array)))
    if peak > 1.0:
        array = array / peak
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out_path), array, sample_rate, subtype='PCM_16')
    voxcpm_local._apply_speed_atempo(out_path, speed)
    return out_path
