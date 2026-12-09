"""Multi-key API storage, automatic fallback, per-key cooldown, and CRUD route tests.

All keyring calls are redirected to an in-memory dict so Windows Credential Manager
is never touched by tests.
"""
from __future__ import annotations

import asyncio
import io
import json
import urllib.error
import urllib.request
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import api_keys, custom_api, main, online_providers, providers, tts_service


@pytest.fixture(autouse=True)
def _isolated_keyring(monkeypatch):
    """Redirect api_keys keyring access to an in-memory store and reset runtime health."""
    store: dict[str, str] = {}

    monkeypatch.setattr(api_keys, '_kr_get', lambda account: store.get(account))
    monkeypatch.setattr(api_keys, '_kr_set', lambda account, value: store.__setitem__(account, value))
    monkeypatch.setattr(api_keys, '_kr_delete', lambda account: store.pop(account, None))
    api_keys.reset_runtime_state()
    monkeypatch.setattr(online_providers, '_billing_blocked_until', {})
    monkeypatch.setattr(online_providers, '_codecraft_dead_models', {})
    monkeypatch.setattr(online_providers, '_codecraft_model_cache', {})
    monkeypatch.setattr(online_providers, '_codecraft_catalog_cache', {})
    monkeypatch.setattr(online_providers, '_gemini_catalog_cache', {})
    monkeypatch.setattr(online_providers, '_save_model_cache', lambda *args, **kwargs: None)
    tts_service.reset_unavailable()
    yield store
    api_keys.reset_runtime_state()
    tts_service.reset_unavailable()


def test_add_list_dedupe_and_delete_multiple_keys_all_providers():
    for provider in ('gemini', 'openai', 'codecraft', 'custom'):
        res1 = api_keys.add_key(provider, f'{provider}-secret-key-alpha-1111')
        assert res1['count'] == 1
        # Adding the same key again deduplicates without growing the pool.
        res_dup = api_keys.add_key(provider, f'{provider}-secret-key-alpha-1111')
        assert res_dup['count'] == 1
        # Multi-line paste adds multiple keys at once.
        res_bulk = api_keys.add_key(
            provider,
            f'{provider}-secret-key-beta-2222\n{provider}-secret-key-gamma-3333',
        )
        assert res_bulk['count'] == 3
        assert len(api_keys.get_keys(provider)) == 3
        assert api_keys.has_key(provider) is True

        listed = api_keys.list_keys(provider)
        assert len(listed) == 3
        # Masked hints never leak full raw secrets.
        for item, raw in zip(listed, api_keys.get_keys(provider)):
            assert item['hint'] != raw
            assert raw not in item['hint']
            assert '…' in item['hint']

        # Remove just the middle key by id.
        middle_id = listed[1]['id']
        api_keys.delete_key(provider, middle_id)
        remaining = api_keys.get_keys(provider)
        assert remaining == [f'{provider}-secret-key-alpha-1111', f'{provider}-secret-key-gamma-3333']

        # Remove all remaining keys for the provider.
        api_keys.delete_key(provider)
        assert api_keys.get_keys(provider) == []
        assert api_keys.has_key(provider) is False


def test_legacy_single_key_migrates_seamlessly(_isolated_keyring):
    # Simulate a pre-existing single key written before multi-key existed.
    _isolated_keyring['gemini api key'] = 'AIzaSyLegacySingleKey9999'

    assert api_keys.has_key('gemini') is True
    assert api_keys.get_keys('gemini') == ['AIzaSyLegacySingleKey9999']

    # Adding a second key keeps the legacy key as #1 and appends #2.
    api_keys.add_key('gemini', 'AIzaSyBackupKey8888')
    assert api_keys.get_keys('gemini') == ['AIzaSyLegacySingleKey9999', 'AIzaSyBackupKey8888']


def test_call_with_fallback_rotates_on_failure_and_sticks_to_working_key():
    api_keys.add_key('gemini', 'AIzaKeyOne111111\nAIzaKeyTwo222222\nAIzaKeyThree3333')
    tried: list[str] = []

    def fn(key: str) -> str:
        tried.append(key)
        if key == 'AIzaKeyOne111111':
            raise RuntimeError('HTTP 429 Too Many Requests')
        return f'ok:{key}'

    # First call fails on key #1, immediately falls back to key #2.
    assert api_keys.call_with_fallback('gemini', fn) == 'ok:AIzaKeyTwo222222'
    assert tried == ['AIzaKeyOne111111', 'AIzaKeyTwo222222']

    # Key #1 is now cooling down; key #2 is preferred and tried first on the next call.
    listed = {item['hint']: item for item in api_keys.list_keys('gemini')}
    assert listed[api_keys.mask_key('AIzaKeyOne111111')]['cooling_down'] is True
    assert listed[api_keys.mask_key('AIzaKeyTwo222222')]['active'] is True

    tried.clear()
    assert api_keys.call_with_fallback('gemini', fn) == 'ok:AIzaKeyTwo222222'
    assert tried == ['AIzaKeyTwo222222']


def test_codecraft_402_parks_only_the_exhausted_key_not_backup_keys(monkeypatch):
    """A 402 on key #1 must park key #1 while key #2 immediately answers."""
    api_keys.add_key('codecraft', 'cc-exhausted-1111\ncc-healthy-2222')
    chat_auth: list[str] = []

    class _Resp:
        def __init__(self, body: bytes) -> None:
            self._body = body

        def read(self) -> bytes:
            return self._body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    def fake_urlopen(request, timeout=None, **kwargs):
        auth = request.headers.get('Authorization', '')
        if request.full_url.endswith('/models'):
            return _Resp(json.dumps({'data': [{'id': 'gpt-4o-mini', 'type': 'chat'}]}).encode('utf-8'))
        chat_auth.append(auth)
        if auth == 'Bearer cc-exhausted-1111':
            raise urllib.error.HTTPError(
                request.full_url,
                402,
                'Payment Required',
                {},
                io.BytesIO(b'{"error":{"message":"insufficient_quota"}}'),
            )
        return _Resp(json.dumps({'choices': [{'message': {'content': 'translated ok'}}]}).encode('utf-8'))

    monkeypatch.setattr(urllib.request, 'urlopen', fake_urlopen)

    out = api_keys.call_with_fallback(
        'codecraft',
        lambda key: online_providers.codecraft_chat(key, [{'role': 'user', 'content': 'hi'}]),
    )
    assert out == 'translated ok'
    assert chat_auth == ['Bearer cc-exhausted-1111', 'Bearer cc-healthy-2222']

    # Key #1 remains parked without making another HTTP call, while key #2 still works.
    chat_auth.clear()
    with pytest.raises(RuntimeError, match='402|allowance|billing|quota'):
        online_providers.codecraft_chat('cc-exhausted-1111', [{'role': 'user', 'content': 'hi'}])
    assert chat_auth == []


def test_gemini_translation_provider_falls_back_to_second_key(monkeypatch):
    api_keys.add_key('gemini', 'AIzaRateLimited1111\nAIzaHealthyKey2222')
    keys_used: list[str] = []

    def fake_gemini_chat(key: str, messages, **kwargs):
        keys_used.append(key)
        if key == 'AIzaRateLimited1111':
            raise RuntimeError('HTTP 429 resource_exhausted')
        text = '1|សួស្តី'
        if kwargs.get('want_usage'):
            return text, {'model': 'gemini-2.5-flash', 'usage': {}}
        return text

    monkeypatch.setattr(online_providers, 'gemini_chat', fake_gemini_chat)

    translator = providers.GeminiTranslationProvider()
    result = translator.translate_batch(['Hello'], target_language='Khmer')
    assert result == ['សួស្តី']
    assert keys_used == ['AIzaRateLimited1111', 'AIzaHealthyKey2222']


def test_custom_translation_provider_falls_back_across_multiple_keys(monkeypatch):
    api_keys.add_key('custom', 'sk-custom-bad-1111\nsk-custom-good-2222')
    monkeypatch.setattr(custom_api, 'is_configured', lambda: True)
    keys_used: list[str] = []

    def fake_custom_chat(key, messages, **kwargs):
        keys_used.append(key)
        if key == 'sk-custom-bad-1111':
            raise RuntimeError('HTTP 401 unauthorized')
        return '1|Bonjour'

    monkeypatch.setattr(custom_api, 'chat', fake_custom_chat)

    translator = providers.CustomAPITranslationProvider()
    result = translator.translate_batch(['Hello'], target_language='French')
    assert result == ['Bonjour']
    assert keys_used == ['sk-custom-bad-1111', 'sk-custom-good-2222']


def test_openai_tts_falls_back_to_second_key_async(monkeypatch, tmp_path):
    api_keys.add_key('openai', 'sk-tts-quota-1111\nsk-tts-healthy-2222')
    monkeypatch.setattr(tts_service, 'candidate_providers', lambda pref, lang, profile: ['openai'])
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    keys_used: list[str] = []

    def fake_openai_synth(key: str, text: str, output_path: str, **kwargs):
        keys_used.append(key)
        if key == 'sk-tts-quota-1111':
            raise RuntimeError('HTTP 429 rate limit exceeded')
        Path(output_path).write_bytes(b'ID3fake-mp3-audio')

    monkeypatch.setattr(tts_service, 'openai_synthesize', fake_openai_synth)

    out_file = tmp_path / 'line.mp3'
    res = asyncio.run(
        tts_service.synthesize_line_async(
            'Hello world',
            str(out_file),
            provider_pref='openai',
            language_name='English',
            lang_code='en',
            voice_pref='alloy',
            model_pref='tts-1',
            speed=1.0,
            emotion='Neutral',
            intensity=70,
            character_profile=None,
            analysis={},
        )
    )
    assert res['provider'] == 'openai'
    assert keys_used == ['sk-tts-quota-1111', 'sk-tts-healthy-2222']


def test_provider_key_routes_crud_and_multi_key_test(monkeypatch):
    client = TestClient(main.app)

    # Add two Gemini keys via POST /api/providers/gemini/key.
    r1 = client.post('/api/providers/gemini/key', json={'key': 'AIzaRouteKeyOne1111'})
    assert r1.status_code == 200
    assert r1.json()['key_count'] == 1

    r2 = client.post('/api/providers/gemini/key', json={'key': 'AIzaRouteKeyTwo2222'})
    assert r2.status_code == 200
    body2 = r2.json()
    assert body2['key_count'] == 2
    assert len(body2['keys']) == 2
    # Raw secrets never appear in API responses.
    assert 'AIzaRouteKeyOne1111' not in json.dumps(body2)
    assert 'AIzaRouteKeyTwo2222' not in json.dumps(body2)

    # GET /api/providers/keys returns count and masked key entries.
    status_resp = client.get('/api/providers/keys')
    assert status_resp.status_code == 200
    gemini_status = status_resp.json()['gemini']
    assert gemini_status['has_key'] is True
    assert gemini_status['key_count'] == 2
    assert len(gemini_status['keys']) == 2

    # POST /api/providers/gemini/test tests all stored keys; key #1 fails, key #2 succeeds.
    def fake_gemini_test(key: str):
        if key == 'AIzaRouteKeyOne1111':
            raise RuntimeError('HTTP 403 API key not valid')
        return {'ok': True, 'models': ['gemini-2.5-flash-preview-tts']}

    def fake_gemini_text_test(key: str):
        if key == 'AIzaRouteKeyOne1111':
            raise RuntimeError('HTTP 403 API key not valid')
        return {'ok': True, 'models': ['gemini-2.5-flash']}

    monkeypatch.setattr(online_providers, 'gemini_test', fake_gemini_test)
    monkeypatch.setattr(online_providers, 'gemini_text_test', fake_gemini_text_test)
    test_all = client.post('/api/providers/gemini/test')
    assert test_all.status_code == 200
    t_data = test_all.json()
    assert t_data['tested'] == 2
    assert t_data['working'] == 1
    assert len(t_data['failed']) == 1

    # Single-key test on the bad key returns 502 (connection failed).
    bad_id = gemini_status['keys'][0]['id']
    good_id = gemini_status['keys'][1]['id']
    test_bad = client.post('/api/providers/gemini/test', json={'key_id': bad_id})
    assert test_bad.status_code == 502

    # Single-key test on the good key succeeds.
    test_good = client.post('/api/providers/gemini/test', json={'key_id': good_id})
    assert test_good.status_code == 200
    assert test_good.json()['working'] == 1

    # Delete only the bad key via DELETE /api/providers/gemini/keys/{key_id}.
    del_one = client.delete(f'/api/providers/gemini/keys/{bad_id}')
    assert del_one.status_code == 200
    assert del_one.json()['key_count'] == 1

    # Delete all remaining keys via DELETE /api/providers/gemini/key.
    del_all = client.delete('/api/providers/gemini/key')
    assert del_all.status_code == 200
    assert del_all.json()['key_stored'] is False
    assert del_all.json()['key_count'] == 0


def test_openai_and_codecraft_translation_providers_fall_back_to_second_key(monkeypatch):
    api_keys.add_key('openai', 'sk-openai-bad-1111\nsk-openai-good-2222')
    api_keys.add_key('codecraft', 'cc-craft-bad-1111\ncc-craft-good-2222')

    openai_seen: list[str] = []

    def fake_openai_chat(key: str, messages, **kwargs):
        openai_seen.append(key)
        if key == 'sk-openai-bad-1111':
            raise RuntimeError('HTTP 429 rate limit exceeded')
        return '1|Hola'

    codecraft_seen: list[str] = []

    def fake_codecraft_chat(key: str, messages, **kwargs):
        codecraft_seen.append(key)
        if key == 'cc-craft-bad-1111':
            raise RuntimeError('HTTP 402 insufficient_quota')
        return '1|Hallo'

    monkeypatch.setattr(online_providers, 'openai_chat', fake_openai_chat)
    monkeypatch.setattr(online_providers, 'codecraft_chat', fake_codecraft_chat)

    assert providers.OpenAITranslationProvider().translate_batch(['Hello'], target_language='Spanish') == ['Hola']
    assert openai_seen == ['sk-openai-bad-1111', 'sk-openai-good-2222']

    assert providers.CodeCraftTranslationProvider().translate_batch(['Hello'], target_language='German') == ['Hallo']
    assert codecraft_seen == ['cc-craft-bad-1111', 'cc-craft-good-2222']


def test_gemini_tts_falls_back_to_second_key_async(monkeypatch, tmp_path):
    api_keys.add_key('gemini', 'AIzaTtsQuota1111\nAIzaTtsGood2222')
    monkeypatch.setattr(tts_service, 'candidate_providers', lambda pref, lang, profile: ['gemini'])
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    keys_used: list[str] = []

    def fake_gemini_synth(key: str, text: str, output_path: str, **kwargs):
        keys_used.append(key)
        if key == 'AIzaTtsQuota1111':
            raise RuntimeError('HTTP 429 resource_exhausted')
        Path(output_path).write_bytes(b'RIFFfake-wav-audio')

    monkeypatch.setattr(tts_service, 'gemini_synthesize', fake_gemini_synth)

    out_file = tmp_path / 'gemini_line.wav'
    res = asyncio.run(
        tts_service.synthesize_line_async(
            'Hello world',
            str(out_file),
            provider_pref='gemini',
            language_name='English',
            lang_code='en',
            voice_pref='Kore',
            model_pref='gemini-2.5-flash-preview-tts',
            speed=1.0,
            emotion='Neutral',
            intensity=70,
            character_profile=None,
            analysis={},
        )
    )
    assert res['provider'] == 'gemini'
    assert keys_used == ['AIzaTtsQuota1111', 'AIzaTtsGood2222']


def test_acting_analysis_and_gemini_models_route_fall_back(monkeypatch):
    from backend.app import acting

    api_keys.add_key('openai', 'sk-act-bad-1111\nsk-act-good-2222')
    acting_keys: list[str] = []

    def fake_openai_chat(key: str, messages, **kwargs):
        acting_keys.append(key)
        if key == 'sk-act-bad-1111':
            raise RuntimeError('HTTP 401 unauthorized')
        return json.dumps({
            'emotion': 'Sad',
            'intensity': 60,
            'style': 'steady',
            'pacing': 'Natural',
            'pause_before': False,
        })

    monkeypatch.setattr(online_providers, 'openai_chat', fake_openai_chat)
    analysis = acting.openai_analysis('Take a breath.', None, None, 'Speaker 1', 'English')
    assert analysis is not None and analysis['emotion'] == 'Sad'
    assert acting_keys == ['sk-act-bad-1111', 'sk-act-good-2222']

    api_keys.add_key('gemini', 'AIzaModelsBad1111\nAIzaModelsGood2222')
    model_keys: list[str] = []

    def fake_gemini_list_models(key: str):
        model_keys.append(key)
        if key == 'AIzaModelsBad1111':
            raise RuntimeError('HTTP 403 API key not valid')
        return ['gemini-2.5-flash-preview-tts']

    monkeypatch.setattr(online_providers, 'gemini_list_models', fake_gemini_list_models)
    client = TestClient(main.app)
    resp = client.get('/api/tts/gemini/models')
    assert resp.status_code == 200
    assert resp.json()['models'] == ['gemini-2.5-flash-preview-tts']
    assert model_keys == ['AIzaModelsBad1111', 'AIzaModelsGood2222']
