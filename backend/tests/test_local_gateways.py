"""Tests for local OpenAI-compatible AI Gateways (9Router port 20128 & Gemini Web2API port 8007)."""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import local_gateways, main, model_manager
from backend.app.providers import HybridTranslationProvider


def test_parse_seconds_and_json_extraction():
    assert local_gateways._parse_seconds(12.5) == 12.5
    assert local_gateways._parse_seconds('01:05.25') == 65.25
    assert local_gateways._parse_seconds('00:00:04,5') == 4.5
    assert local_gateways._parse_seconds('bad') is None

    fenced = '```json\n{"language": "km", "segments": [{"start": 0.0, "end": 1.2, "text": "សួស្តី"}]}\n```'
    parsed = local_gateways._extract_json_object(fenced)
    assert parsed['language'] == 'km'
    assert parsed['segments'][0]['text'] == 'សួស្តី'


def test_gateway_config_and_status_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_manager, '_settings_path', lambda: tmp_path / 'app-settings.json')
    monkeypatch.setattr(model_manager, '_SETTINGS_CACHE', None)
    monkeypatch.setattr(local_gateways, '_http_get_json', lambda url, **kw: (200, {
        'data': [{'id': 'ag/gemini-4-hydrogen-low', 'capabilities': {'audioInput': True}}],
        'accounts': {'total': 2, 'available': 2},
        'ready': True,
    }))

    client = TestClient(main.app)

    res = client.get('/api/gateways/status')
    assert res.status_code == 200
    body = res.json()
    assert set(body.keys()) == {'9router', 'gemini_web2api'}
    assert body['9router']['running'] is True
    assert body['9router']['port'] == 20128
    assert body['gemini_web2api']['running'] is True
    assert body['gemini_web2api']['port'] == 8007
    assert body['gemini_web2api']['accounts_available'] == 2

    cfg_res = client.post('/api/gateways/9router/config', json={
        'asr_model': 'ag/gemini-4-hydrogen-medium',
        'translate_model': 'ag/gemini-4-carbon-low',
    })
    assert cfg_res.status_code == 200
    assert cfg_res.json()['config']['asr_model'] == 'ag/gemini-4-hydrogen-medium'
    assert cfg_res.json()['config']['translate_model'] == 'ag/gemini-4-carbon-low'


def test_hybrid_translation_routes_to_9router_and_web2api(monkeypatch: pytest.MonkeyPatch):
    seen: list[tuple[str, list[dict[str, Any]]]] = []

    def fake_chat(gateway_id: str, messages: list[dict[str, Any]], **kw: Any) -> str:
        seen.append((gateway_id, messages))
        return '[1] សួស្តីពិភពលោក'

    monkeypatch.setattr(local_gateways, 'is_running', lambda gid, timeout=1.0: True)
    monkeypatch.setattr(local_gateways, 'chat', fake_chat)

    for gid in ('9router', 'gemini_web2api'):
        tr = HybridTranslationProvider(preference=gid)
        assert tr.first_engine() == gid
        tr.check_preferred_engine('Khmer', 'en')
        out = tr.translate_batch(['Hello world'], source_language='en', target_language='Khmer')
        assert out == ['សួស្តីពិភពលោក']
        assert tr.active_mode == gid

    assert [g for g, _ in seen] == ['9router', 'gemini_web2api']


def test_transcribe_endpoint_uses_gateway_stt_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(local_gateways, 'is_running', lambda gid, timeout=1.5: True)

    seen_files: list[str] = []

    class FakeGatewaySTT:
        def __init__(self, gateway_id: str) -> None:
            self.gateway_id = gateway_id

        def transcribe(self, file_path, progress_callback=None, should_cancel=None,
                       language=None, beam_size=5, word_timestamps=False):
            seen_files.append(str(file_path))
            return {
                'provider': f'Fake-{self.gateway_id}',
                'model': 'gemini-auto',
                'language': 'en',
                'segments': [
                    {'id': 'seg_1', 'start': 0.0, 'end': 1.4, 'speaker': 'Speaker 1', 'gender': 'Female', 'text': 'Hello there.'},
                ],
                'source_file': str(file_path),
                'cancelled': False,
                'status': 'ok',
            }

    monkeypatch.setattr(local_gateways, 'GatewaySTTProvider', FakeGatewaySTT)

    media = tmp_path / 'clip.mp4'
    vocals = tmp_path / 'original-voices.wav'
    media.write_bytes(b'vid')
    vocals.write_bytes(b'wav')
    pid = 'gw-stt-test'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:05', 'target_language': 'Khmer',
        'stems': {'voices': str(vocals)}, 'segments': [], 'audio_segments': [],
    }
    try:
        res = TestClient(main.app).post('/api/process/transcribe', json={
            'project_id': pid,
            'stt_provider': 'gemini_web2api',
        })
        assert res.status_code == 200, res.text
        assert seen_files == [str(vocals)]
        assert res.json()['result']['segments'][0]['text'] == 'Hello there.'
    finally:
        main.projects.pop(pid, None)


def test_9router_zero_accounts_reports_needs_login_and_auto_routes_to_web2api(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_manager, '_settings_path', lambda: tmp_path / 'app-settings.json')
    monkeypatch.setattr(model_manager, '_SETTINGS_CACHE', None)

    def fake_get(url: str, **kw: Any) -> tuple[int, Any]:
        if url.endswith('/v1/models'):
            return 200, {'data': [
                {'id': 'ag/gemini-4-hydrogen-low', 'owned_by': 'antigravity', 'capabilities': {'audioInput': True}},
                {'id': 'gc/gemini-2.5-flash', 'owned_by': 'gemini-cli', 'capabilities': {'audioInput': True}},
            ]}
        if url.endswith('/api/providers'):
            return 200, {'connections': []}
        if url.endswith('/api/combos'):
            return 200, {'combos': []}
        if url.endswith('/api/status'):
            return 200, {'ready': True, 'accounts': {'total': 2, 'available': 2}}
        return 404, None

    monkeypatch.setattr(local_gateways, '_http_get_json', fake_get)

    st = local_gateways.get_status('9router')
    assert st['running'] is True
    assert st['accounts_available'] == 0
    assert st['needs_login'] is True
    assert st['ready'] is False

    # With Web2API ready, 9Router auto-routes cleanly instead of failing 404.
    eff_gid, eff_model = local_gateways._resolve_9router_route(
        'ag/gemini-4-hydrogen-low', want_audio=True, allow_gateway_fallback=True,
    )
    assert eff_gid == 'gemini_web2api'
    assert eff_model == 'gemini-auto'

    # Explicit test ping (allow_gateway_fallback=False) reports missing credentials clearly.
    with pytest.raises(RuntimeError, match='no connected provider accounts'):
        local_gateways._resolve_9router_route(
            'ag/gemini-4-hydrogen-low', want_audio=False, allow_gateway_fallback=False,
        )


def test_9router_picks_active_provider_model_when_default_provider_unconnected(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(model_manager, '_settings_path', lambda: tmp_path / 'app-settings.json')
    monkeypatch.setattr(model_manager, '_SETTINGS_CACHE', None)

    def fake_get(url: str, **kw: Any) -> tuple[int, Any]:
        if url.endswith('/v1/models'):
            return 200, {'data': [
                {'id': 'ag/gemini-4-hydrogen-low', 'owned_by': 'antigravity', 'capabilities': {'audioInput': True}},
                {'id': 'gc/gemini-2.5-flash', 'owned_by': 'gemini-cli', 'capabilities': {'audioInput': True}},
            ]}
        if url.endswith('/api/providers'):
            return 200, {'connections': [
                {'provider': 'gemini-cli', 'isActive': True, 'status': 'active'},
            ]}
        if url.endswith('/api/combos'):
            return 200, {'combos': []}
        return 404, None

    monkeypatch.setattr(local_gateways, '_http_get_json', fake_get)

    st = local_gateways.get_status('9router')
    assert st['needs_login'] is False
    assert st['ready'] is True
    assert st['active_providers'] == ['gemini-cli']
    assert st['audio_models'][0] == 'gc/gemini-2.5-flash'

    eff_gid, eff_model = local_gateways._resolve_9router_route(
        'ag/gemini-4-hydrogen-low', want_audio=True, allow_gateway_fallback=True,
    )
    assert eff_gid == '9router'
    assert eff_model == 'gc/gemini-2.5-flash'


def test_split_long_chinese_drama_line_and_snap_to_real_vocal_pauses(tmp_path: Path):
    import numpy as np
    import soundfile as sf

    # Build a 4.5s vocal stem with two distinct speech bursts separated by a real silence gap at 1.90s-2.20s,
    # plus 0.30s leading silence (0.00-0.30s) and 0.30s trailing silence (4.20-4.50s).
    sr = 16000
    t = np.arange(int(4.5 * sr), dtype=np.float32) / sr
    wav = np.zeros_like(t)
    tone = 0.25 * np.sin(2.0 * np.pi * 220.0 * t)
    wav[(t >= 0.30) & (t <= 1.90)] = tone[(t >= 0.30) & (t <= 1.90)]
    wav[(t >= 2.20) & (t <= 4.20)] = tone[(t >= 2.20) & (t <= 4.20)]
    wav_path = tmp_path / 'vocals.wav'
    sf.write(str(wav_path), wav, sr)

    long_line = '仙侠，我知道你看不上我，咱俩搭伙过日子，我负责吃，你负责走。'
    cues = local_gateways._split_text_for_subtitle_cues(long_line)
    assert len(cues) >= 2
    assert all(len(c) <= 22 for c in cues)

    raw = [{
        'id': 'seg_1',
        'start': 0.0,
        'end': 4.5,
        'speaker': 'Speaker 1',
        'gender': 'Female',
        'text': '仙侠，我知道你看不上我，咱俩搭伙过日子。',
    }]
    refined = local_gateways._refine_gateway_segments(raw, wav_path=wav_path, total_duration=4.5)
    assert len(refined) == 2
    # First cue should trim the 0.30s leading silence and end inside the real silence valley (1.90-2.20s).
    assert 0.20 <= refined[0]['start'] <= 0.34
    assert 1.85 <= refined[0]['end'] <= 2.25
    # Second cue should start near the second burst (2.20s) and trim trailing silence after 4.20s.
    assert 1.90 <= refined[1]['start'] <= 2.28
    assert 4.15 <= refined[1]['end'] <= 4.35
    assert [s['id'] for s in refined] == ['seg_1', 'seg_2']
    assert all(s['gender'] == 'Female' for s in refined)
