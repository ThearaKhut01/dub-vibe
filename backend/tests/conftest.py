"""Keep on-disk state out of the developer's real data folder.

The translation cache and the project database are SQLite files in `data/`.
Without these fixtures a line cached by one test would answer another test's
request, and every test project would be saved into the developer's own
`projects.sqlite3`, so each test gets throwaway files.
"""
from __future__ import annotations

import sqlite3

import pytest


@pytest.fixture(autouse=True)
def _isolated_translation_cache(tmp_path, monkeypatch):
    monkeypatch.setenv('DUBVIBE_TRANSLATION_CACHE_DIR', str(tmp_path / 'translation-cache'))
    yield


@pytest.fixture(autouse=True)
def _isolated_project_database(tmp_path, monkeypatch):
    """Never write test projects into the developer's real projects.sqlite3."""
    from backend.app import main

    db_path = tmp_path / 'projects.sqlite3'
    monkeypatch.setattr(main, 'PROJECT_DB', db_path)
    with sqlite3.connect(db_path) as connection:
        connection.execute(
            'CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL)'
        )
    main.projects.clear()
    yield
    main.projects.clear()


@pytest.fixture(autouse=True)
def _isolated_tts_cache(tmp_path, monkeypatch):
    """Never let a clip written by a test reach the developer's real TTS cache.

    Voice clips are kept under a name built from the voice and the words. A fake
    clip a test stores under such a name would later be served to a real dub as
    if it were the audio, so every test gets a throwaway cache folder.
    """
    from backend.app import tts_service

    def cache_dir(provider: str):
        directory = tmp_path / 'tts-cache' / provider
        directory.mkdir(parents=True, exist_ok=True)
        return directory

    monkeypatch.setattr(tts_service, 'tts_cache_dir', cache_dir)


@pytest.fixture(autouse=True)
def _no_real_voice_service(monkeypatch):
    """A test must never reach Microsoft's Edge voice service by accident.

    Every Edge test installs its own fake `edge_tts`. Without this stand-in a test
    whose fake misses the code path would quietly call the real service and pass
    on one machine while failing on another. The stand-in fails loudly instead.
    """
    import importlib.machinery
    import sys
    import types

    class Unreachable:
        def __init__(self, *args, **kwargs):
            raise AssertionError(
                'this test reached the real Edge voice service; install a fake edge_tts module')

    # A real module object with a spec, so importlib.util.find_spec('edge_tts')
    # (the provider status list) keeps answering True.
    stand_in = types.ModuleType('edge_tts')
    stand_in.__spec__ = importlib.machinery.ModuleSpec('edge_tts', None)
    stand_in.Communicate = Unreachable
    monkeypatch.setitem(sys.modules, 'edge_tts', stand_in)


@pytest.fixture(autouse=True)
def _fresh_edge_request_state(tmp_path, monkeypatch):
    """No test inherits a cooldown, egress state, or a voice marker from the test before it."""
    from backend.app import edge_egress, providers

    providers.reset_edge_request_state()
    isolated_path = tmp_path / 'edge_egress_state.json'
    isolated_pool = edge_egress.EdgeEgressPool(state_path=isolated_path)
    monkeypatch.setattr(edge_egress, '_egress_pool', isolated_pool)
    yield
    providers.reset_edge_request_state()

