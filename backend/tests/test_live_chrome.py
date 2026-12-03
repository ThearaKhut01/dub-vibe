"""The Live tab draws a full 9router-style provider topology, including the Chrome profile."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.app import api_events, chrome_profiles, gemini_web


class _FakeManager:
    def __init__(self, profile_id: str) -> None:
        self.config = SimpleNamespace(read=lambda: {'selected_profile_id': profile_id})

    def get_selected_profile(self):  # pragma: no cover - only used by snapshot tests
        return None

    def launch_selected_profile(self, headless=None):
        raise chrome_profiles.ChromeProfileError('Chrome is using this profile.', 'locked')


@pytest.fixture(autouse=True)
def _clean_events():
    api_events.reset_for_tests()
    yield
    api_events.reset_for_tests()


def _profile() -> dict:
    return {
        'id': 'abc123',
        'profile_folder': 'Profile 5',
        'display_name': 'Theara',
        'emails': ['someone@example.com'],
        'is_locked': False,
    }


def test_live_snapshot_registers_the_selected_chrome_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app import main

    monkeypatch.setattr(main.chrome_profiles, 'manager', lambda: SimpleNamespace(get_selected_profile=_profile))
    monkeypatch.setattr(main.api_keys, 'has_key', lambda provider: False)

    snapshot = main._live_snapshot()

    node_ids = {node['id'] for node in snapshot['nodes']}
    assert node_ids == {
        'chrome:abc123', 'legacy:gemini', 'legacy:openai',
        'legacy:codecraft', 'legacy:custom',
    }
    node = next(item for item in snapshot['nodes'] if item['id'] == 'chrome:abc123')
    assert node['enabled'] is True
    assert node['provider'] == 'chrome'
    assert node['label'] == 'Chrome · Profile 5'
    assert node['model'] == gemini_web.MODEL_LABEL
    # The Chrome profile's name is a description, never a credential.
    assert node['key_hint'] == 'Theara'
    assert node['requests'] == 0


def test_live_snapshot_keeps_a_disabled_chrome_placeholder_without_a_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app import main

    monkeypatch.setattr(main.chrome_profiles, 'manager', lambda: SimpleNamespace(get_selected_profile=lambda: None))
    monkeypatch.setattr(main.api_keys, 'has_key', lambda provider: False)

    nodes = main._live_snapshot()['nodes']
    chrome_node = next(item for item in nodes if item['id'] == 'chrome')
    assert chrome_node['enabled'] is False
    assert chrome_node['label'] == 'Chrome · no profile'


def test_live_snapshot_drops_a_previously_registered_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from backend.app import main

    api_events.register_node('chrome:old', label='Chrome · Profile 1', provider='chrome')
    monkeypatch.setattr(main.chrome_profiles, 'manager', lambda: SimpleNamespace(get_selected_profile=_profile))
    monkeypatch.setattr(main.api_keys, 'has_key', lambda provider: False)

    nodes = main._live_snapshot()['nodes']

    node_ids = {node['id'] for node in nodes}
    assert 'chrome:old' not in node_ids
    assert 'chrome:abc123' in node_ids


def test_a_failed_prompt_is_recorded_on_the_profile_node(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(chrome_profiles, 'playwright_available', lambda: True)

    automator = gemini_web.GeminiWebAutomator(_FakeManager('abc123'))
    result = automator.ask('hello')

    assert result['success'] is False
    assert result['status'] == 'locked'

    nodes = api_events.snapshot()['nodes']
    assert [node['id'] for node in nodes] == ['chrome:abc123']
    node = nodes[0]
    assert node['provider'] == 'chrome'
    assert node['requests'] == 1
    assert node['failures'] == 1
    assert 'using this profile' in node['last_error']


def test_an_empty_prompt_never_registers_a_node() -> None:
    with pytest.raises(gemini_web.GeminiWebError):
        gemini_web.GeminiWebAutomator(_FakeManager('abc123')).ask('   ')
    assert api_events.snapshot()['nodes'] == []
