"""Live API events: no key may ever appear in an event or a snapshot."""
from __future__ import annotations

from types import SimpleNamespace

import io
import json
import urllib.error

import pytest

from backend.app import api_events


@pytest.fixture(autouse=True)
def _clean_bus():
    api_events.reset_for_tests()
    yield
    api_events.reset_for_tests()


# ---------------------------------------------------------------------------
# Sanitising
# ---------------------------------------------------------------------------

def test_hint_is_only_the_last_four_characters():
    assert api_events.hint_for('AIzaSyABCDEFGHIJKLMNOP1234') == '••••1234'
    assert api_events.hint_for('abc') == ''
    assert api_events.hint_for('') == ''


@pytest.mark.parametrize('message', [
    'HTTP 400: bad key AIzaSyABCDEFGHIJKLMNOPQRSTUV0123456789',
    'GET https://generativelanguage.googleapis.com/v1beta/models/x?key=AIzaSyABCDEFGHIJKLMNOPQRSTUV0123456789',
    'invalid sk-live-abcdefghijklmnopqrstuvwx',
    'rejected cc_abcdefghijklmnopqrstuvwx',
    'Authorization: Bearer abcdefghijklmnopqrstuvwxyz0123456789',
])
def test_sanitize_error_removes_credentials(message):
    cleaned = api_events.sanitize_error(message)
    assert len(cleaned) <= 80
    for marker in ('AIzaSy', 'sk-live', 'cc_', 'abcdefghijklmnopqrstuvwxyz'):
        assert marker not in cleaned


def test_sanitize_error_keeps_a_useful_reason():
    cleaned = api_events.sanitize_error('HTTP 503: This model is currently experiencing high demand')
    assert '503' in cleaned and 'high demand' in cleaned


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------

def test_event_payload_carries_no_key_and_counts_tokens():
    captured: list[dict] = []
    api_events.set_publisher(captured.append)

    request_id = api_events.start('legacy:gemini', provider='gemini', model='gemini-3.6-flash',
                                  lines=4, key_hint=api_events.hint_for('SECRETKEY0000001234'))
    api_events.finish(request_id, 'legacy:gemini', ok=True, provider='gemini',
                      model='gemini-3.6-flash', lines=4, latency_ms=120,
                      prompt_tokens=100, output_tokens=20, thoughts_tokens=0)

    assert [event['phase'] for event in captured] == ['start', 'success']
    blob = json.dumps(captured, ensure_ascii=False)
    assert 'SECRETKEY' not in blob
    assert '••••1234' in blob
    assert captured[1]['prompt_tokens'] == 100
    assert captured[1]['output_tokens'] == 20


def test_failure_event_shortens_and_sanitises_the_error():
    captured: list[dict] = []
    api_events.set_publisher(captured.append)
    request_id = api_events.start('entry-1', provider='gemini', model='m', lines=2)
    api_events.finish(
        request_id, 'entry-1', ok=False, provider='gemini', model='m', lines=2,
        http_status=429, error='HTTP 429: quota for AIzaSyABCDEFGHIJKLMNOPQRSTUV0123456789 exceeded',
        retry=True,
    )
    event = captured[-1]
    assert event['phase'] == 'retry'
    assert event['http_status'] == 429
    assert 'AIzaSy' not in event['error_short']
    assert len(event['error_short']) <= 80


def test_snapshot_counts_and_states():
    captured: list[dict] = []
    api_events.set_publisher(captured.append)
    api_events.register_node('entry-1', label='main', provider='gemini', model='gemini-3.6-flash',
                             key_hint='••••1234')
    api_events.register_node('entry-2', label='spare', provider='gemini', model='gemini-3.6-flash',
                             enabled=False, key_hint='••••5678')

    first = api_events.start('entry-1', provider='gemini', model='gemini-3.6-flash', lines=5)
    api_events.finish(first, 'entry-1', ok=True, provider='gemini', lines=5,
                      prompt_tokens=50, output_tokens=10, latency_ms=90)
    second = api_events.start('entry-1', provider='gemini', model='gemini-3.6-flash', lines=5)
    api_events.finish(second, 'entry-1', ok=False, provider='gemini', lines=5, http_status=500,
                      error='boom')

    snapshot = api_events.snapshot()
    nodes = {node['id']: node for node in snapshot['nodes']}
    assert nodes['entry-1']['requests'] == 2
    assert nodes['entry-1']['successes'] == 1
    assert nodes['entry-1']['failures'] == 1
    assert nodes['entry-1']['tokens_total'] == 60
    assert nodes['entry-1']['state'] == 'failed'
    assert nodes['entry-2']['state'] == 'disabled'
    assert snapshot['totals']['requests'] == 2
    assert snapshot['totals']['tokens_total'] == 60
    assert snapshot['recent'] and snapshot['recent'][0]['status'] == 'fail'
    # 9router-style quota tracker fields.
    assert nodes['entry-1']['tier'] == 'cheap'
    assert nodes['entry-1']['quota_reset_in'] > 0
    assert nodes['entry-1']['cost_estimate'] == round(60 / 1_000_000 * 0.10, 4)
    assert snapshot['totals']['cost_estimate'] >= nodes['entry-1']['cost_estimate']


def test_cache_hit_does_not_touch_counters():
    captured: list[dict] = []
    api_events.set_publisher(captured.append)
    api_events.register_node('legacy:gemini', label='saved key', provider='gemini')
    api_events.emit_cache_hit(lines=3, provider='gemini')
    assert [event['phase'] for event in captured] == ['cache_hit']
    assert api_events.snapshot()['totals']['requests'] == 0


def test_prune_drops_removed_entries():
    api_events.register_node('entry-1', label='a', provider='gemini')
    api_events.register_node('entry-2', label='b', provider='gemini')
    api_events.prune({'entry-1'})
    assert [node['id'] for node in api_events.snapshot()['nodes']] == ['entry-1']


# ---------------------------------------------------------------------------
# The real Gemini path must not leak the key into an event
# ---------------------------------------------------------------------------

def test_gemini_failure_event_never_contains_the_key(monkeypatch):
    from backend.app import online_providers as online

    captured: list[dict] = []
    api_events.set_publisher(captured.append)
    key = 'AIzaSyFAKEfakeFAKEfake1234567890abcdef'

    def fake_request(url, key_arg, body=None, timeout=60, force_auth=False):
        raise urllib.error.HTTPError(
            url, 400, 'Bad Request', {},
            io.BytesIO(f'{{"error":{{"message":"bad key {key}"}}}}'.encode()),
        )

    monkeypatch.setattr(online, '_request_json', fake_request)
    monkeypatch.setattr(online, 'gemini_text_model_catalog', lambda key_arg: ['gemini-3.6-flash'])
    monkeypatch.setattr(online, '_gemini_dead_models', {})
    monkeypatch.setattr(online, '_gemini_quota_blocked_until', {})

    with pytest.raises(RuntimeError):
        online.gemini_chat(
            key, [{'role': 'user', 'content': 'hi'}], model='gemini-3.6-flash',
            api_meta={'node_id': 'legacy:gemini', 'lines': 3, 'key_hint': api_events.hint_for(key)},
        )

    blob = json.dumps(captured, ensure_ascii=False)
    assert key not in blob
    assert 'AIzaSy' not in blob
    assert captured and captured[0]['phase'] == 'start'
    assert any(event['phase'] in ('fail', 'retry') for event in captured)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

def test_snapshot_route_exposes_the_chrome_profile_and_no_key(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    secret = 'sk-test-1234efgh'
    profile = {
        'id': 'abc123', 'profile_folder': 'Profile 5', 'display_name': 'Theara',
        'emails': ['someone@example.com'], 'is_locked': False,
    }
    monkeypatch.setattr(main.chrome_profiles, 'manager', lambda: SimpleNamespace(get_selected_profile=lambda: profile))
    monkeypatch.setattr(main.api_keys, 'has_key', lambda provider: True)
    monkeypatch.setattr(main.api_keys, 'get_key', lambda provider: secret)

    response = TestClient(main.app).get('/api/api-live/snapshot')
    assert response.status_code == 200, response.text
    body = response.json()
    node_ids = {node['id'] for node in body['nodes']}
    assert node_ids == {
        'chrome:abc123', 'legacy:gemini', 'legacy:openai',
        'legacy:codecraft', 'legacy:custom',
    }
    chrome_node = next(node for node in body['nodes'] if node['id'] == 'chrome:abc123')
    assert chrome_node['provider'] == 'chrome'
    assert chrome_node['key_hint'] == 'Theara'
    assert chrome_node['tier'] == 'subscription'
    assert any(node['tier'] == 'free' for node in body['nodes'])
    assert any(node['tier'] == 'cheap' for node in body['nodes'])
    assert secret not in response.text
    assert 'someone@example.com' not in response.text


def test_test_route_sends_one_prompt_through_the_chrome_profile(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    seen: dict = {}

    class FakeAutomator:
        def ask(self, prompt, timeout_s=180.0):
            seen['prompt'] = prompt
            seen['timeout'] = timeout_s
            return {'success': True, 'status': 'ready', 'reply': 'OK', 'profile_id': 'abc123'}

    monkeypatch.setattr(main.gemini_web, 'GeminiWebAutomator', FakeAutomator)

    response = TestClient(main.app).post('/api/api-live/test', json={'prompt': 'Say OK'})
    assert response.status_code == 200, response.text
    assert seen['prompt'] == 'Say OK'
    assert response.json()['ok'] is True
    assert response.json()['reply'] == 'OK'


def test_test_route_reports_a_signed_out_profile(monkeypatch):
    from fastapi.testclient import TestClient

    from backend.app import main

    class FakeAutomator:
        def ask(self, prompt, timeout_s=180.0):
            return {'success': False, 'status': 'login_required', 'message': 'Gemini shows the signed-out header.'}

    monkeypatch.setattr(main.gemini_web, 'GeminiWebAutomator', FakeAutomator)

    response = TestClient(main.app).post('/api/api-live/test', json={'prompt': 'Say OK'})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body['ok'] is False
    assert body['status'] == 'login_required'
    assert 'signed-out' in body['detail']



def test_reduced_motion_is_handled_in_css():
    """A guard for the one requirement that is easy to delete by accident."""
    from pathlib import Path

    source = Path(__file__).resolve().parents[2] / 'frontend' / 'src' / 'components' / 'ApiLiveView.tsx'
    text = source.read_text(encoding='utf-8')
    assert 'prefers-reduced-motion' in text
    assert 'requestAnimationFrame' in text
