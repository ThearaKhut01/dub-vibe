"""VoxCPM2 ONNX 4-bit Fast: routing, language gating, store separation, and routes."""
from __future__ import annotations

import json

import pytest

from backend.app import tts_service, voxcpm_local, voxcpm_onnx

AUDIO_TESTS = pytest.mark.skipif(
    __import__('importlib').util.find_spec('numpy') is None or __import__('importlib').util.find_spec('soundfile') is None,
    reason='needs numpy and soundfile (audio stack)')
HTTP_TESTS = pytest.mark.skipif(
    __import__('importlib').util.find_spec('httpx') is None,
    reason='needs httpx for the FastAPI test client')


def test_onnx_engine_sits_after_voxcpm2():
    order = tts_service.QUALITY_ORDER
    assert order.index('voxcpm2') < order.index('voxcpm_onnx')


def test_onnx_preference_routes_to_itself_first():
    assert tts_service.candidate_providers('voxcpm_onnx', 'en', None)[0] == 'voxcpm_onnx'


def test_onnx_is_offered_for_english_and_khmer():
    for lang in ('en', 'km'):
        assert 'voxcpm_onnx' in tts_service.candidate_providers('auto', lang, None)


@pytest.mark.parametrize('lang', ['th', 'vi', 'zh'])
def test_onnx_is_skipped_for_unverified_languages(lang):
    assert 'voxcpm_onnx' not in tts_service.candidate_providers('auto', lang, None)


def test_onnx_language_gate_matches_verified_set():
    assert voxcpm_onnx.supports_language('en')
    assert voxcpm_onnx.supports_language('km')
    assert not voxcpm_onnx.supports_language('th')


def test_onnx_default_voice_is_auto():
    assert tts_service._default_voice('voxcpm_onnx', 'Male Voice A') == 'auto'
    assert tts_service._default_voice('voxcpm_onnx', None) == 'auto'


def test_onnx_model_dir_is_separate_from_pytorch_voxcpm(tmp_path, monkeypatch):
    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    assert voxcpm_onnx.model_dir() == tmp_path / 'voxcpm' / 'VoxCPM2-ONNX-4bit'
    assert voxcpm_onnx.model_dir() != voxcpm_local.model_dir()


def test_onnx_is_not_installed_without_weights(tmp_path, monkeypatch):
    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    assert voxcpm_onnx.is_installed() is False


def test_onnx_expected_files_match_manifest_total(tmp_path, monkeypatch):
    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    directory = voxcpm_onnx.model_dir()
    manifest = {
        'config': {'totalBytes': 100},
        'files': [
            {'path': 'q4f16/a.onnx', 'bytes': 40, 'sha256': 'a'},
            {'path': 'q4f16/a.onnx.data', 'bytes': 60, 'sha256': 'b'},
        ],
    }
    expected = voxcpm_onnx._expected_files(manifest)
    by_path = {rel: size for rel, size, _sha in expected}
    assert by_path['q4f16/a.onnx'] == 40
    assert by_path['q4f16/a.onnx.data'] == 60
    assert by_path['tokenizer.json'] == 3676772


def test_onnx_verify_files_reports_missing_parts(tmp_path, monkeypatch):
    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    directory = voxcpm_onnx.model_dir()
    (directory / 'manifest.json').write_text(json.dumps({
        'config': {'totalBytes': 10},
        'files': [{'path': 'q4f16/a.onnx', 'bytes': 10, 'sha256': 'x'}],
    }), encoding='utf-8')
    ok, reason = voxcpm_onnx.verify_files()
    assert ok is False
    assert 'q4f16/a.onnx' in (reason or '')


@HTTP_TESTS
def test_onnx_status_and_settings_endpoints(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    client = TestClient(main.app)
    status = client.get('/api/models/voxcpm-onnx')
    assert status.status_code == 200
    body = status.json()
    assert body['id'] == 'voxcpm_onnx'
    assert body['name'] == 'VoxCPM2 ONNX 4-bit Fast'
    assert body['installed'] is False
    assert body['status'] == 'not_installed'

    res = client.post('/api/models/voxcpm-onnx/settings', json={
        'inference_timesteps': 6,
        'cfg_value': 2.6,
        'voice_prompt': 'warm narrator',
        'voice_lock': True,
        'auto_unload': True,
    })
    assert res.status_code == 200
    settings = res.json()['model']['settings']
    assert settings['inference_timesteps'] == 6
    assert settings['cfg_value'] == 2.6
    assert settings['voice_prompt'] == 'warm narrator'

    reset = client.post('/api/models/voxcpm-onnx/settings', json={
        'inference_timesteps': 10,
        'cfg_value': None,
        'voice_prompt': '',
        'voice_lock': True,
        'auto_unload': False,
    })
    assert reset.status_code == 200
    assert reset.json()['model']['settings']['cfg_value'] is None

    unload = client.post('/api/models/voxcpm-onnx/unload')
    assert unload.status_code == 200
    assert unload.json()['model']['loaded'] is False


@HTTP_TESTS
def test_capabilities_lists_onnx_engines(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    res = TestClient(main.app).get('/api/tts/capabilities')
    assert res.status_code == 200
    engines = res.json()
    assert 'voxcpm_onnx' in engines
    assert 'voxcpm_onnx_clone' in engines
    assert engines['voxcpm_onnx']['installed'] is False
    assert 'km' in engines['voxcpm_onnx']['languages']
    assert 'en' in engines['voxcpm_onnx']['languages']


@HTTP_TESTS
def test_onnx_clone_gate_refuses_unverified_language(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'voxcpm-onnx-thai-gate'
    main.projects[pid] = {
        'id': pid, 'name': 'gate-onnx', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Thai',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'Hello'},
        ], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/tts', json={
            'project_id': pid, 'workflow': 'tts', 'target_language': 'Thai', 'tts_provider': 'voxcpm_onnx_clone',
        })
        assert response.status_code == 409
        assert 'VoxCPM2 ONNX 4-bit Fast' in response.json()['detail']
    finally:
        main.projects.pop(pid, None)


@HTTP_TESTS
def test_explicit_onnx_engine_refuses_unverified_language(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    media = tmp_path / 'v.mp4'
    media.write_bytes(b'x')
    pid = 'voxcpm-onnx-normal-thai-gate'
    main.projects[pid] = {
        'id': pid, 'name': 'gate-onnx-normal', 'mode': 'DUB', 'media_path': str(media), 'target_language': 'Thai',
        'duration': '00:00:10', 'segments': [
            {'id': 1, 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'translation': 'Hello'},
        ], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/tts', json={
            'project_id': pid, 'workflow': 'tts', 'target_language': 'Thai', 'tts_provider': 'voxcpm_onnx',
        })
        assert response.status_code == 409
        assert 'VoxCPM2 ONNX 4-bit Fast is enabled for' in response.json()['detail']
    finally:
        main.projects.pop(pid, None)


@HTTP_TESTS
def test_onnx_gpu_pack_status_endpoint(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main, onnx_gpu_pack

    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(tmp_path))
    res = TestClient(main.app).get('/api/models/voxcpm-onnx-gpu')
    assert res.status_code == 200
    body = res.json()
    assert body['id'] == onnx_gpu_pack.PACK_ID
    assert body['installed'] is False
    assert body['active'] is False
    assert body['status'] in ('available', 'unavailable')
    assert body['total_mb'] > 0
    assert (tmp_path / 'onnx-gpu').is_dir()


def test_onnx_gpu_profile_follows_ort_major():
    from backend.app import onnx_gpu_pack

    cu13 = onnx_gpu_pack._cuda_profile('1.32.0')
    assert cu13['cuda_major'] == '13'
    assert 'cublas64_13.dll' in cu13['anchors']
    assert ('nvidia-cublas', '13.') in cu13['packages']
    cu12 = onnx_gpu_pack._cuda_profile('1.26.0')
    assert cu12['cuda_major'] == '12'
    assert 'cublas64_12.dll' in cu12['anchors']


def test_onnx_hardware_report_exposes_device():
    from backend.app import voxcpm_onnx

    report = voxcpm_onnx.hardware_report()
    assert report['device'] in ('cpu', 'cuda')
    assert report['runtime'] == 'onnxruntime'
    assert report['quantized_4bit'] is True
