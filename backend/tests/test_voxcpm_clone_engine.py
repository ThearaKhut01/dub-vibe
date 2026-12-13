"""VoxCPM clone engine for the DUB pipeline: per-line synthesis and the route gate.

The model is faked, so these run without VoxCPM2 weights.
"""
from __future__ import annotations

from pathlib import Path

import pytest

from backend.app import voxcpm_dub, voxcpm_local

# CI installs only the API test packages (see .github/workflows/ci.yml). These guards
# skip the tests that need the audio stack or the HTTP test client, so CI stays green.
# Both still run locally, where the full requirements are installed.
AUDIO_TESTS = pytest.mark.skipif(
    __import__('importlib').util.find_spec('numpy') is None or __import__('importlib').util.find_spec('soundfile') is None,
    reason='needs numpy and soundfile (audio stack)')
HTTP_TESTS = pytest.mark.skipif(
    __import__('importlib').util.find_spec('httpx') is None,
    reason='needs httpx for the FastAPI test client')


class _FakeTtsModel:
    sample_rate = 48000


class _FakeModel:
    tts_model = _FakeTtsModel()

    def __init__(self):
        self.calls: list[dict] = []

    def generate(self, **kwargs):
        import numpy as np

        self.calls.append(kwargs)
        return np.full(4800, 0.2, dtype=np.float32)


@pytest.fixture()
def fake_model(monkeypatch):
    model = _FakeModel()
    monkeypatch.setattr(voxcpm_local, 'is_installed', lambda: True)
    monkeypatch.setattr(voxcpm_local, '_load', lambda: model)
    return model


@AUDIO_TESTS
def test_clone_line_writes_wav_with_reference(tmp_path, fake_model):
    reference = tmp_path / 'ref.wav'
    reference.write_bytes(b'w')
    out = voxcpm_dub.synthesize_clone_line('Hello there.', reference, tmp_path / 'out' / '0001.wav')
    assert out.is_file() and out.stat().st_size > 0
    assert fake_model.calls == [{
        'text': 'Hello there.',
        'reference_wav_path': str(reference),
        'cfg_value': 2.0,
        'inference_timesteps': 10,
    }]


@AUDIO_TESTS
def test_clone_line_rejects_empty_text(tmp_path, fake_model):
    with pytest.raises(ValueError, match='no translated text'):
        voxcpm_dub.synthesize_clone_line('   ', tmp_path / 'ref.wav', tmp_path / 'o.wav')
    assert fake_model.calls == []


@AUDIO_TESTS
def test_clone_line_errors_when_model_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(voxcpm_local, 'is_installed', lambda: False)
    with pytest.raises(RuntimeError, match='not installed'):
        voxcpm_dub.synthesize_clone_line('Hi', tmp_path / 'ref.wav', tmp_path / 'o.wav')


def test_clone_engine_is_not_in_fallback_chain():
    """A clone line must never silently fall back to a generic voice."""
    from backend.app import tts_service

    assert 'voxcpm_clone' not in tts_service.QUALITY_ORDER
    assert 'voxcpm_clone' not in tts_service.OFFLINE_MULTILINGUAL_PROVIDERS


def test_clone_engine_gated_to_verified_languages():
    assert voxcpm_local.supports_language('en')
    assert voxcpm_local.supports_language('km')
    assert not voxcpm_local.supports_language('th')


@AUDIO_TESTS
def test_clone_line_uses_higher_cfg_for_khmer(tmp_path, fake_model):
    reference = tmp_path / 'ref.wav'
    reference.write_bytes(b'w')
    out = voxcpm_dub.synthesize_clone_line('សួស្តី\u200bកម្ពុជា', reference, tmp_path / 'out' / 'km.wav')
    assert out.is_file() and out.stat().st_size > 0
    assert fake_model.calls == [{
        'text': 'សួស្តីកម្ពុជា',
        'reference_wav_path': str(reference),
        'cfg_value': 2.5,
        'inference_timesteps': 10,
    }]


def test_build_references_prefers_separated_vocals(tmp_path, monkeypatch):
    media = tmp_path / 'raw.mp4'
    vocals = tmp_path / 'vocals.wav'
    media.write_bytes(b'm')
    vocals.write_bytes(b'v')
    used_sources: list[str] = []

    def fake_cut(ffmpeg, source, segment, target):
        used_sources.append(source)
        target.write_bytes(b'w')
        return True

    monkeypatch.setattr(voxcpm_dub, '_cut_reference', fake_cut)
    refs = voxcpm_dub.build_references(
        'ffmpeg',
        {
            'media_path': str(media),
            'vocals_path': str(vocals),
            'segments': [{'start': 0.0, 'end': 5.0, 'speaker': 'Speaker 1'}],
        },
        tmp_path / 'work',
    )
    assert 'Speaker 1' in refs
    assert used_sources == [str(vocals)]


@HTTP_TESTS
def test_process_tts_rejects_clone_for_unverified_language(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'clone-gate'
    main.projects[pid] = {
        'id': pid, 'name': 'gate', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Thai',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'สวัสดี'},
        ], 'audio_segments': [],
    }
    response = TestClient(main.app).post('/api/process/tts', json={
        'project_id': pid, 'workflow': 'tts', 'target_language': 'Thai', 'tts_provider': 'voxcpm_clone',
    })
    assert response.status_code == 409
    assert 'verified languages' in response.json()['detail']
    main.projects.pop(pid, None)


@HTTP_TESTS
@AUDIO_TESTS
def test_process_tts_uses_clone_engine_per_line(tmp_path, monkeypatch, fake_model):
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'clone-run'
    main.projects[pid] = {
        'id': pid, 'name': 'run', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'English',
        'duration': '00:00:12', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'Hello there.'},
            {'id': 2, 'start': 3.0, 'end': 9.0, 'speaker': 'Speaker 2', 'translation': 'A longer line.'},
        ], 'audio_segments': [],
    }
    monkeypatch.setattr(voxcpm_dub, 'dub_dir', lambda _pid: tmp_path / 'work')
    monkeypatch.setattr(voxcpm_dub, '_cut_reference',
                        lambda ffmpeg, source, segment, target: (target.write_bytes(b'w') or True))
    monkeypatch.setattr(main, 'find_media_tool', lambda name: 'ffmpeg')
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')

    response = TestClient(main.app).post('/api/process/tts', json={
        'project_id': pid, 'workflow': 'tts', 'target_language': 'English', 'tts_provider': 'voxcpm_clone',
    })
    assert response.status_code == 200, response.text
    segments = response.json()['result']['segments']
    assert [s['voice'] for s in segments] == ['voxcpm_clone:Speaker 1', 'voxcpm_clone:Speaker 2']
    assert [Path(call['reference_wav_path']).name for call in fake_model.calls] == [
        'ref-Speaker_1.wav', 'ref-Speaker_2.wav',
    ]
    assert all(Path(s['path']).is_file() for s in segments)
    main.projects.pop(pid, None)

@HTTP_TESTS
def test_explicit_voxcpm2_refuses_unverified_language_instead_of_falling_back_to_edge(tmp_path, monkeypatch):
    """Picking VoxCPM2 for an unverified language must fail loudly, not silently dub with Edge."""
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'voxcpm2-thai-gate'
    main.projects[pid] = {
        'id': pid, 'name': 'gate2', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Thai',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'สวัสดี'},
        ], 'audio_segments': [],
    }
    edge_calls: list[str] = []
    from backend.app import tts_service
    monkeypatch.setattr(tts_service, 'synthesize_line', lambda *a, **k: edge_calls.append('called') or {})
    response = TestClient(main.app).post('/api/process/tts', json={
        'project_id': pid, 'workflow': 'tts', 'target_language': 'Thai', 'tts_provider': 'voxcpm2',
    })
    assert response.status_code == 409
    assert 'VoxCPM2 is enabled for' in response.json()['detail']
    assert edge_calls == []
    main.projects.pop(pid, None)

@HTTP_TESTS
@AUDIO_TESTS
def test_clone_rerun_reuses_finished_lines(tmp_path, monkeypatch, fake_model):
    """A second Dub run must reuse finished clone lines instead of synthesizing them again."""
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'clone-resume'
    main.projects[pid] = {
        'id': pid, 'name': 'resume', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'English',
        'duration': '00:00:12', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'Hello there.'},
            {'id': 2, 'start': 3.0, 'end': 9.0, 'speaker': 'Speaker 2', 'translation': 'A longer line.'},
        ], 'audio_segments': [],
    }
    monkeypatch.setattr(voxcpm_dub, 'dub_dir', lambda _pid: tmp_path / 'work')
    monkeypatch.setattr(voxcpm_dub, '_cut_reference',
                        lambda ffmpeg, source, segment, target: (target.write_bytes(b'w') or True))
    monkeypatch.setattr(main, 'find_media_tool', lambda name: 'ffmpeg')
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    client = TestClient(main.app)
    body = {'project_id': pid, 'workflow': 'tts', 'target_language': 'English', 'tts_provider': 'voxcpm_clone'}

    assert client.post('/api/process/tts', json=body).status_code == 200
    assert len(fake_model.calls) == 2

    response = client.post('/api/process/tts', json=body)
    assert response.status_code == 200, response.text
    assert len(fake_model.calls) == 2, 'second run re-synthesized finished lines'
    assert len(response.json()['result']['segments']) == 2
    main.projects.pop(pid, None)


@HTTP_TESTS
def test_voxcpm_settings_and_unload_endpoints():
    from fastapi.testclient import TestClient

    from backend.app import main

    client = TestClient(main.app)
    res = client.post('/api/models/voxcpm/settings', json={
        'inference_timesteps': 5,
        'cfg_value': 2.8,
        'voice_prompt': 'calm male narrator',
        'voice_lock': True,
        'auto_unload': True,
    })
    assert res.status_code == 200
    settings = res.json()['model']['settings']
    assert settings['inference_timesteps'] == 5
    assert settings['cfg_value'] == 2.8
    assert settings['voice_prompt'] == 'calm male narrator'
    assert settings['auto_unload'] is True

    # Reset back to defaults so other tests are unaffected.
    res_reset = client.post('/api/models/voxcpm/settings', json={
        'inference_timesteps': 10,
        'cfg_value': None,
        'voice_prompt': '',
        'voice_lock': True,
        'auto_unload': False,
    })
    assert res_reset.status_code == 200
    assert res_reset.json()['model']['settings']['cfg_value'] is None

    res_unload = client.post('/api/models/voxcpm/unload')
    assert res_unload.status_code == 200
    assert res_unload.json()['model']['loaded'] is False


@HTTP_TESTS
@AUDIO_TESTS
def test_voxcpm_normal_dub_locks_speaker_voice_anchor(tmp_path, monkeypatch, fake_model):
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'voxcpm-lock'
    main.projects[pid] = {
        'id': pid, 'name': 'lock', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Khmer',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'សួស្តី'},
            {'id': 2, 'start': 3.0, 'end': 5.0, 'speaker': 'Speaker 1', 'translation': 'ត្រឡប់ទៅទីនេះ'},
        ], 'audio_segments': [],
    }
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    client = TestClient(main.app)
    response = client.post('/api/process/tts', json={
        'project_id': pid, 'workflow': 'tts', 'target_language': 'Khmer', 'tts_provider': 'voxcpm2',
        'voxcpm_steps': 5, 'voxcpm_voice_lock': True,
    })
    assert response.status_code == 200, response.text
    assert len(fake_model.calls) == 2
    assert 'reference_wav_path' not in fake_model.calls[0]
    assert fake_model.calls[1].get('reference_wav_path', '').endswith('0001.wav')
    assert fake_model.calls[0]['inference_timesteps'] == 5
    main.projects.pop(pid, None)


@HTTP_TESTS
def test_builtin_khmer_voices_list_stream_and_assign(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    client = TestClient(main.app)
    res = client.get('/api/voxcpm/builtin-voices')
    assert res.status_code == 200
    voices = res.json()['voices']
    ids = [v['id'] for v in voices]
    assert ids == ['khmer_male', 'khmer_female', 'khmer_elder_man', 'khmer_elder_woman', 'khmer_boy', 'khmer_girl']
    assert all(v['available'] and v['duration_s'] >= 3.0 for v in voices)

    audio_res = client.get('/api/voxcpm/builtin-voices/khmer_male/audio')
    assert audio_res.status_code == 200
    assert len(audio_res.content) > 10000

    pid = 'builtin-assign'
    main.projects[pid] = {
        'id': pid, 'name': 'builtin', 'mode': 'DUB', 'media_path': None, 'target_language': 'Khmer',
        'duration': '00:00:10', 'segments': [{'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'សួស្តី'}],
        'audio_segments': [],
    }
    monkeypatch.setattr(voxcpm_dub, 'dub_dir', lambda _pid: tmp_path / 'work')
    assign_res = client.post(f'/api/projects/{pid}/voxcpm/references/__all__/builtin', json={'voice_id': 'khmer_elder_man'})
    assert assign_res.status_code == 200
    refs = assign_res.json()['references']
    assert any(r['speaker'] == '__all__' and r['is_custom'] for r in refs)
    main.projects.pop(pid, None)


@HTTP_TESTS
def test_voxcpm_gpu_runtime_status_and_overlay(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import cuda_torch_pack, main

    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    client = TestClient(main.app)
    res = client.get('/api/models/voxcpm-gpu')
    assert res.status_code == 200
    body = res.json()
    assert body['id'] == 'voxcpm-gpu-runtime'
    assert body['status'] in ('available', 'installed', 'unavailable')

    # Verify the overlay finder routes only torch/bitsandbytes and ignores unrelated modules.
    finder = cuda_torch_pack._CudaTorchOverlayFinder(tmp_path)
    assert finder.find_spec('json') is None
    assert finder.find_spec('fastapi') is None


@HTTP_TESTS
def test_voxcpm_detect_characters_clusters_speakers_and_cuts_references(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main, speaker_diarization

    media = tmp_path / 'movie.mp4'
    media.write_bytes(b'm')
    pid = 'detect-chars'
    main.projects[pid] = {
        'id': pid, 'name': 'chars', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Khmer',
        'duration': '00:00:15', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 4.0, 'speaker': 'Speaker 1', 'translation': 'សួស្តី'},
            {'id': 2, 'start': 5.0, 'end': 9.0, 'speaker': 'Speaker 1', 'translation': 'ត្រឡប់ទៅទីនេះ'},
        ], 'audio_segments': [],
    }
    monkeypatch.setattr(speaker_diarization, 'is_available', lambda: True)
    monkeypatch.setattr(
        speaker_diarization, 'assign_speakers',
        lambda source, segs, ffmpeg: (
            ['Speaker 1', 'Speaker 2'],
            {'Speaker 1': {'gender': 'Male', 'median_f0_hz': 125.0}, 'Speaker 2': {'gender': 'Female', 'median_f0_hz': 210.0}},
        ),
    )
    monkeypatch.setattr(voxcpm_dub, 'dub_dir', lambda _pid: tmp_path / 'work')
    monkeypatch.setattr(voxcpm_dub, '_cut_reference', lambda ff, src, seg, target: (target.write_bytes(b'0' * 100000) or True))
    monkeypatch.setattr(main, 'find_media_tool', lambda name: 'ffmpeg')

    res = TestClient(main.app).post(f'/api/projects/{pid}/voxcpm/detect-characters')
    assert res.status_code == 200, res.text
    body = res.json()
    assert body['speaker_count'] == 2
    assert [r['speaker'] for r in body['references']] == ['Speaker 1', 'Speaker 2']
    assert [r['gender'] for r in body['references']] == ['Male', 'Female']
    assert [r['line_count'] for r in body['references']] == [1, 1]
    assert [s['speaker'] for s in main.projects[pid]['segments']] == ['Speaker 1', 'Speaker 2']
    main.projects.pop(pid, None)


@HTTP_TESTS
@AUDIO_TESTS
def test_voxcpm_normal_dub_resume_reuses_finished_lines_and_preserves_voice_lock(tmp_path, monkeypatch, fake_model):
    """Resuming a cancelled VoxCPM2 normal dub must keep finished lines and seed voice-lock from them."""
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'voxcpm2-resume'
    data_root = tmp_path / 'data'
    saved_wav = data_root / pid / 'dub' / '0001.wav'
    saved_wav.parent.mkdir(parents=True, exist_ok=True)
    saved_wav.write_bytes(b'RIFF' + b'\x00' * 100)

    main.projects[pid] = {
        'id': pid, 'name': 'resume2', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Khmer',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'សួស្តី'},
            {'id': 2, 'start': 3.0, 'end': 5.0, 'speaker': 'Speaker 1', 'translation': 'ត្រឡប់ទៅទីនេះ'},
        ],
        'audio_segments': [
            {
                'id': 1, 'start': 0.0, 'end': 2.0, 'source_start': 0.0, 'text': 'សួស្តី',
                'character': 'Speaker 1', 'voice': 'voxcpm2 (Offline):auto', 'path': str(saved_wav),
            },
        ],
    }
    monkeypatch.setattr(main, 'DATA_ROOT', data_root)
    response = TestClient(main.app).post('/api/process/tts', json={
        'project_id': pid, 'workflow': 'tts', 'target_language': 'Khmer',
        'tts_provider': 'voxcpm2', 'voice': 'km-KH-PisethNeural',
        'voxcpm_steps': 5, 'voxcpm_voice_lock': True,
    })
    assert response.status_code == 200, response.text
    # Only line 2 should be synthesized; line 1 must be reused and used as the voice-lock anchor.
    assert len(fake_model.calls) == 1
    assert fake_model.calls[0]['text'] == 'ត្រឡប់ទៅទីនេះ'
    assert fake_model.calls[0].get('reference_wav_path') == str(saved_wav)
    main.projects.pop(pid, None)




