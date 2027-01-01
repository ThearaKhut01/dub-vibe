"""Tests for Built-in ONNX BGM Splitter, Cinema Sidechain/Limiter Mix, and CAM++ Voiceprints."""
from __future__ import annotations

import json
import math
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import bgm_splitter, main, model_manager, speaker_diarization, voiceprint_onnx


def test_stereo_stft_roundtrip_flat_and_hann():
    rng = np.random.default_rng(7)
    for flat, frames in ((True, 32), (False, 32)):
        stft = bgm_splitter._StereoStft(4096, frames, flat=flat)
        left = rng.uniform(-0.5, 0.5, stft.length).astype(np.float32)
        right = rng.uniform(-0.5, 0.5, stft.length).astype(np.float32)
        spec = stft.forward(left, right)
        rec_l, rec_r = stft.inverse(spec)
        assert float(np.max(np.abs(rec_l - left))) < 1e-4
        assert float(np.max(np.abs(rec_r - right))) < 1e-4


def test_splitter_order_respects_preference_and_fallbacks(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(bgm_splitter, 'has_studio_models', lambda: True)
    monkeypatch.setattr(bgm_splitter, 'has_light_models', lambda: True)

    assert bgm_splitter.resolve_splitter_order('auto', demucs_installed=True, demucs_has_cuda=False) == ['studio', 'light', 'demucs']
    assert bgm_splitter.resolve_splitter_order('auto', demucs_installed=True, demucs_has_cuda=True) == ['studio', 'demucs', 'light']
    assert bgm_splitter.resolve_splitter_order('light', demucs_installed=True, demucs_has_cuda=False) == ['light', 'studio', 'demucs']
    assert bgm_splitter.resolve_splitter_order('demucs', demucs_installed=True, demucs_has_cuda=False) == ['demucs', 'studio', 'light']

    monkeypatch.setattr(bgm_splitter, 'has_studio_models', lambda: False)
    monkeypatch.setattr(bgm_splitter, 'has_light_models', lambda: False)
    assert bgm_splitter.resolve_splitter_order('auto', demucs_installed=True, demucs_has_cuda=False) == ['demucs']


def test_export_sidechain_duck_mode_and_audio_limiter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.5)
    monkeypatch.setattr(main, '_is_readable_audio', lambda ffprobe, path: True)
    probe = subprocess.CompletedProcess(
        [], 0,
        stdout=json.dumps({
            'format': {'duration': '10.0'},
            'streams': [{'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}],
        }),
        stderr='',
    )

    async def fake_threadpool(fn, *args, **kwargs):
        return probe if fn is subprocess.run else fn(*args, **kwargs)

    commands: list[list[str]] = []

    async def record_tool(command: list[str]) -> None:
        commands.append(list(command))
        Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[-1]).write_bytes(b'out')

    monkeypatch.setattr(main, 'run_in_threadpool', fake_threadpool)
    monkeypatch.setattr(main, '_run_tool', record_tool)

    media = tmp_path / 'movie.mp4'
    voices = tmp_path / 'original-voices.wav'
    sfx_bed = tmp_path / 'original-sfx.wav'
    clip = tmp_path / 'line1.mp3'
    for f in (media, voices, sfx_bed, clip):
        f.write_bytes(b'data')

    pid = 'sidechain-limiter-test'
    # 2-stem bed (no separate music stem) + sidechain + limiter
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'duration_seconds': 10.0, 'target_language': 'Khmer',
        'stems': {'voices': str(voices), 'sfx': str(sfx_bed), 'bed': str(sfx_bed)},
        'segments': [{'id': 's1', 'start': 1.0, 'end': 2.0, 'speaker': 'Speaker 1', 'text': 'hi', 'translation': 'សួស្តី'}],
        'audio_segments': [{
            'id': 's1', 'start': 1.0, 'end': 2.0, 'source_start': 1.0,
            'text': 'សួស្តី', 'voice': 'edge:Male Voice A', 'path': str(clip), 'trimmed': True,
        }],
    }
    try:
        res = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid,
            'include_subtitles': False,
            'export_mode': 'single',
            'deliver_to_folder': False,
            'preserve_original_audio': True,
            'original_audio_volume': 0.25,
            'auto_duck': True,
            'duck_mode': 'sidechain',
            'audio_limiter': True,
            'keep_music': True,
            'keep_sfx': False,  # 2-stem bed still stays on when music is enabled
            'keep_nonverbal': False,
        })
        assert res.status_code == 200, res.text
        final_cmd = [c for c in commands if str(c[-1]).endswith('dubbed-video.mp4')][0]
        graph = final_cmd[final_cmd.index('-filter_complex') + 1]
        assert '[bedbus]' in graph
        assert '[voicesmix]asplit=2[voicesmix_out][voicesmix_sc]' in graph
        assert 'sidechaincompress=threshold=0.03:' in graph
        assert 'alimiter=limit=0.92:attack=5:release=50,' in graph
        assert 'amultiply' not in graph
    finally:
        main.projects.pop(pid, None)


def test_model_settings_and_status_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_manager, '_settings_path', lambda: tmp_path / 'app-settings.json')
    monkeypatch.setattr(model_manager, '_SETTINGS_CACHE', None)
    client = TestClient(main.app)

    r_split = client.get('/api/models/splitter')
    assert r_split.status_code == 200
    assert r_split.json()['id'] == 'bgm-splitter'

    r_vp = client.get('/api/models/voiceprint')
    assert r_vp.status_code == 200
    assert r_vp.json()['id'] == 'campplus-voiceprint'

    r_save = client.post('/api/models/settings', json={
        'splitter_engine': 'studio',
        'voiceprint_engine': 'campplus',
    })
    assert r_save.status_code == 200
    saved = r_save.json()['settings']
    assert saved['splitter_engine'] == 'studio'
    assert saved['voiceprint_engine'] == 'campplus'


@pytest.mark.skipif(not bgm_splitter.has_studio_models(), reason='ONNX Studio splitter weights not present')
def test_live_onnx_studio_and_light_separation_on_real_khmer_voice(tmp_path: Path):
    """Verify real Studio (SCNet) & Light (Spleeter) ONNX separation + exact complement math."""
    from scipy import signal

    ffmpeg = main.find_media_tool('ffmpeg')
    assert ffmpeg, 'ffmpeg is required'

    khmer_voice = Path('backend/assets/voices/khmer/khmer_female.wav')
    wav, sr = sf.read(str(khmer_voice), dtype='float32')
    if wav.ndim > 1:
        wav = wav.mean(axis=1)
    wav44 = signal.resample_poly(wav, 44100, sr).astype(np.float32)[:44100 * 4]
    t = np.arange(wav44.size, dtype=np.float32) / 44100.0
    bgm = (0.08 * np.sin(2.0 * math.pi * 110.0 * t) + 0.06 * np.sin(2.0 * math.pi * 220.0 * t)).astype(np.float32)
    stereo_mix = np.stack([wav44 + bgm, wav44 + bgm], axis=1)
    mix_path = tmp_path / 'mix.wav'
    sf.write(str(mix_path), stereo_mix, 44100, subtype='PCM_16')

    # 1. Studio mode (SCNet 4-stem on CPU -> voices + music + exact complement sfx)
    studio_dir = tmp_path / 'studio_stems'
    res_studio = bgm_splitter.separate_media_onnx(mix_path, studio_dir, ffmpeg, mode='studio', threads=2)
    assert res_studio['engine'] in ('scnet', 'htdemucs_onnx')
    v_wav, v_sr = sf.read(str(res_studio['stems']['voices']), dtype='float32')
    s_wav, _ = sf.read(str(res_studio['stems']['sfx']), dtype='float32')
    assert v_sr == 44100 and v_wav.ndim == 2
    if 'music' in res_studio['stems']:
        m_wav, _ = sf.read(str(res_studio['stems']['music']), dtype='float32')
        reconstructed = v_wav + m_wav + s_wav
    else:
        reconstructed = v_wav + s_wav
    # Verify exact phase-complement reconstruction matches original mix closely
    orig_reloaded, _ = sf.read(str(mix_path), dtype='float32')
    n = min(len(orig_reloaded), len(reconstructed))
    assert float(np.max(np.abs(orig_reloaded[:n] - reconstructed[:n]))) < 5e-3

    # 2. Light mode (Spleeter 2-stems) if present
    if bgm_splitter.has_light_models():
        light_dir = tmp_path / 'light_stems'
        res_light = bgm_splitter.separate_media_onnx(mix_path, light_dir, ffmpeg, mode='light', threads=2)
        assert res_light['engine'] == 'spleeter_light'
        assert res_light['stems']['voices'].is_file()
        assert res_light['stems']['sfx'].is_file()


@pytest.mark.skipif(not voiceprint_onnx.is_available(), reason='campplus.onnx not present')
def test_live_campplus_diarization_separates_male_and_female_khmer_speakers(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Verify CAM++ ONNX separates real male + female Khmer voices cleanly into 2 speakers."""
    from scipy import signal

    male, sr1 = sf.read('backend/assets/voices/khmer/khmer_male.wav', dtype='float32')
    female, sr2 = sf.read('backend/assets/voices/khmer/khmer_female.wav', dtype='float32')
    if male.ndim > 1:
        male = male.mean(axis=1)
    if female.ndim > 1:
        female = female.mean(axis=1)
    m16 = signal.resample_poly(male, 16000, sr1).astype(np.float32)[:16000 * 3]
    f16 = signal.resample_poly(female, 16000, sr2).astype(np.float32)[:16000 * 3]
    combined = np.concatenate([m16, np.zeros(4000, dtype=np.float32), f16])
    wav_in = tmp_path / 'two_speakers.wav'
    sf.write(str(wav_in), combined, 16000, subtype='PCM_16')

    monkeypatch.setattr(speaker_diarization, '_extract_audio', lambda _m, out, _ff: sf.write(str(out), combined, 16000))
    monkeypatch.setattr(speaker_diarization, '_pitch_track', lambda wav, sr: None)
    monkeypatch.setattr(speaker_diarization, 'get_storage_dir', lambda _name: tmp_path)
    monkeypatch.setattr(speaker_diarization.gender_classifier, 'any_ready', lambda: False)
    monkeypatch.setattr(speaker_diarization.gender_classifier, 'ensure_downloaded', lambda: False)

    segments = [
        {'id': 's1', 'start': 0.0, 'end': 3.0, 'text': 'line 1'},
        {'id': 's2', 'start': 3.25, 'end': 6.25, 'text': 'line 2'},
    ]
    labels, _genders = speaker_diarization.assign_speakers(str(wav_in), segments, 'ffmpeg', engine='campplus')
    assert labels == ['Speaker 1', 'Speaker 2']

    # Also verify best reference span selection
    labeled_segs = [
        {'id': 's1', 'start': 0.0, 'end': 3.0, 'speaker': 'Speaker 1'},
        {'id': 's2', 'start': 3.25, 'end': 6.25, 'speaker': 'Speaker 2'},
    ]
    refs = voiceprint_onnx.select_best_reference_spans(combined, labeled_segs)
    assert set(refs.keys()) == {'Speaker 1', 'Speaker 2'}
