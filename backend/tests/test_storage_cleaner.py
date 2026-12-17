"""Unit tests for backend.app.storage_cleaner and /api/storage/cleanup endpoints."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main, storage_cleaner, translation_memory


def _seed_isolated_storage(tmp_path: Path, monkeypatch):
    """Point all storage_cleaner roots at isolated tmp_path subdirectories."""
    app_local = tmp_path / 'appdata' / 'DubVibe Studio'
    models_dir = app_local / 'models'
    data_dir = tmp_path / 'data'
    cache_dir = tmp_path / 'cache'
    logs_dir = tmp_path / 'logs'
    sys_tmp = tmp_path / 'systmp'

    for d in (models_dir, data_dir, cache_dir, logs_dir, sys_tmp):
        d.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv('DUBVIBE_MODELS_DIR', str(models_dir))
    monkeypatch.setenv('DUBVIBE_DATA_DIR', str(data_dir))
    monkeypatch.setenv('DUBVIBE_CACHE_DIR', str(cache_dir))
    monkeypatch.setenv('DUBVIBE_LOGS_DIR', str(logs_dir))
    monkeypatch.setenv('DUBVIBE_TRANSLATION_CACHE_DIR', str(data_dir))
    monkeypatch.setattr(storage_cleaner.tempfile, 'gettempdir', lambda: str(sys_tmp))

    return {
        'app_local': app_local,
        'models': models_dir,
        'data': data_dir,
        'cache': cache_dir,
        'logs': logs_dir,
        'systmp': sys_tmp,
    }


def test_safe_clean_removes_caches_and_preserves_protected_data(tmp_path, monkeypatch):
    roots = _seed_isolated_storage(tmp_path, monkeypatch)

    # 1. Protected files that MUST survive
    projects_db = roots['data'] / 'projects.sqlite3'
    projects_db.write_bytes(b'SQLITE_PROJECTS_DATA')
    settings_json = roots['data'] / 'app-settings.json'
    settings_json.write_text('{"theme":"dark"}', encoding='utf-8')
    egress_json = roots['data'] / 'edge_egress_state.json'
    egress_json.write_text('{}', encoding='utf-8')
    pool_json = roots['data'] / 'gemini_account_pool.json'
    pool_json.write_text('{}', encoding='utf-8')

    # Downloaded AI model that MUST survive even if hf_cache is cleaned
    whisper_bin = roots['models'] / 'faster-whisper' / 'base' / 'model.bin'
    whisper_bin.parent.mkdir(parents=True, exist_ok=True)
    whisper_bin.write_bytes(b'M' * 4096)

    # Chrome session: cookies & preferences MUST survive; Cache/GPUCache MUST be cleared
    chrome_prof = roots['data'] / 'chrome-profile-sessions' / 'acct1' / 'Default'
    (chrome_prof / 'Cache').mkdir(parents=True, exist_ok=True)
    (chrome_prof / 'GPUCache').mkdir(parents=True, exist_ok=True)
    (chrome_prof / 'Network').mkdir(parents=True, exist_ok=True)
    (chrome_prof / 'Cache' / 'f_0001').write_bytes(b'C' * 2048)
    (chrome_prof / 'GPUCache' / 'data_0').write_bytes(b'G' * 1024)
    cookies_file = chrome_prof / 'Network' / 'Cookies'
    cookies_file.write_bytes(b'SECRET_SESSION_COOKIE')
    prefs_file = chrome_prof / 'Preferences'
    prefs_file.write_text('{"profile":{}}', encoding='utf-8')

    # 2. Cleanable files
    tts_clip = roots['app_local'] / 'cache' / 'tts' / 'edge' / 'clip1.mp3'
    tts_clip.parent.mkdir(parents=True, exist_ok=True)
    tts_clip.write_bytes(b'A' * 3000)

    translation_memory.remember(
        text='Hello world',
        translation='សួស្តីពិភពលោក',
        source_lang='English',
        target_lang='Khmer',
        model='gemini-2.5-flash',
        glossary='',
        provider='gemini',
    )

    temp_wav = roots['data'] / 'diarize-temp.wav'
    temp_wav.write_bytes(b'W' * 1500)
    gender_wav = roots['data'] / 'gender-batch-12345678.wav'
    gender_wav.write_bytes(b'W' * 1000)

    # Active vs idle project overlap-backup
    active_backup = roots['data'] / 'proj-active' / 'overlap-backup' / 'audio_segments.json'
    active_backup.parent.mkdir(parents=True, exist_ok=True)
    active_backup.write_text('[]', encoding='utf-8')
    idle_backup = roots['data'] / 'proj-idle' / 'overlap-backup' / 'audio_segments.json'
    idle_backup.parent.mkdir(parents=True, exist_ok=True)
    idle_backup.write_text('[]', encoding='utf-8')

    sys_tmp_dir = roots['systmp'] / 'dubvibe-test-123'
    sys_tmp_dir.mkdir(parents=True, exist_ok=True)
    (sys_tmp_dir / 'scratch.bin').write_bytes(b'T' * 500)

    log_file = roots['app_local'] / 'logs' / 'backend.log'
    log_file.parent.mkdir(parents=True, exist_ok=True)
    log_file.write_bytes(b'L' * 2000)

    hf_blob = roots['models'] / 'huggingface' / 'hub' / 'blob.tmp'
    hf_blob.parent.mkdir(parents=True, exist_ok=True)
    hf_blob.write_bytes(b'H' * 4000)

    # Check summary before clean
    summary = storage_cleaner.get_cleanup_summary(active_project_ids={'proj-active'})
    by_id = {c['id']: c for c in summary['categories']}
    assert by_id['tts_cache']['size_bytes'] == 3000
    assert by_id['translation_cache']['file_count'] >= 1
    assert by_id['chrome_cache']['size_bytes'] == 3072
    assert by_id['logs']['size_bytes'] == 2000
    assert by_id['hf_cache']['size_bytes'] == 4000
    assert by_id['hf_cache']['default_selected'] is False

    # Run default safe clean (hf_cache NOT included by default)
    result = storage_cleaner.clean_categories(None, active_project_ids={'proj-active'})
    assert result['status'] == 'ok'
    assert 'hf_cache' not in result['cleaned_categories']
    assert result['freed_bytes'] > 0
    assert not tts_clip.exists()
    assert not temp_wav.exists()
    assert not gender_wav.exists()
    assert not idle_backup.exists()
    assert not sys_tmp_dir.exists()
    assert not (chrome_prof / 'Cache' / 'f_0001').exists()
    assert not (chrome_prof / 'GPUCache' / 'data_0').exists()
    assert not log_file.exists() or log_file.stat().st_size == 0
    assert translation_memory.stats()['entries'] == 0

    # Protected items and opt-in items MUST still exist
    assert projects_db.read_bytes() == b'SQLITE_PROJECTS_DATA'
    assert settings_json.exists()
    assert egress_json.exists()
    assert pool_json.exists()
    assert whisper_bin.exists()
    assert cookies_file.read_bytes() == b'SECRET_SESSION_COOKIE'
    assert prefs_file.exists()
    assert active_backup.exists(), 'Active project overlap-backup must not be deleted'
    assert hf_blob.exists(), 'Opt-in hf_cache must not be deleted by default safe clean'

    # Explicitly clean hf_cache
    hf_result = storage_cleaner.clean_categories(['hf_cache'])
    assert hf_result['freed_bytes'] == 4000
    assert not hf_blob.exists()
    assert whisper_bin.exists(), 'Installed models must never be deleted'


def test_storage_cleanup_api_endpoints(tmp_path, monkeypatch):
    roots = _seed_isolated_storage(tmp_path, monkeypatch)
    tts_clip = roots['app_local'] / 'cache' / 'tts' / 'edge' / 'clip2.mp3'
    tts_clip.parent.mkdir(parents=True, exist_ok=True)
    tts_clip.write_bytes(b'X' * 1234)

    client = TestClient(main.app)

    r_get = client.get('/api/storage/cleanup')
    assert r_get.status_code == 200
    body = r_get.json()
    by_id = {c['id']: c for c in body['categories']}
    assert by_id['tts_cache']['size_bytes'] == 1234

    r_bad = client.post('/api/storage/cleanup', json={'categories': ['not_a_real_cat']})
    assert r_bad.status_code == 400

    r_post = client.post('/api/storage/cleanup', json={'categories': ['tts_cache']})
    assert r_post.status_code == 200
    res = r_post.json()
    assert res['freed_bytes'] == 1234
    assert res['removed_files'] == 1
    assert not tts_clip.exists()
