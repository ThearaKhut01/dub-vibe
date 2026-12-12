"""Multi-video merge endpoint and collision-free batch export naming tests."""
from __future__ import annotations

import sqlite3
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import main


def _setup_temp_db(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    data_root = tmp_path / 'data'
    data_root.mkdir(parents=True, exist_ok=True)
    db_path = data_root / 'projects.sqlite3'
    with sqlite3.connect(db_path) as conn:
        conn.execute('CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL)')
    monkeypatch.setattr(main, 'DATA_ROOT', data_root)
    monkeypatch.setattr(main, 'PROJECT_DB', db_path)
    return data_root


def _make_sample_mp4(ffmpeg: str, path: Path, *, width: int = 320, height: int = 180,
                     duration: float = 0.6, with_audio: bool = True) -> None:
    cmd = [
        ffmpeg, '-y',
        '-f', 'lavfi', '-i', f'color=c=blue:s={width}x{height}:d={duration}:r=24',
    ]
    if with_audio:
        cmd.extend(['-f', 'lavfi', '-i', f'sine=frequency=440:duration={duration}:sample_rate=48000'])
        cmd.extend(['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(path)])
    else:
        cmd.extend(['-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-an', str(path)])
    subprocess.run(cmd, check=True, capture_output=True, text=True)


def test_merge_rejects_unsupported_extension(monkeypatch, tmp_path):
    _setup_temp_db(monkeypatch, tmp_path)
    client = TestClient(main.app)
    created = client.post('/api/projects', json={'name': 'bad-merge', 'mode': 'DUB'}).json()
    pid = created['id']
    try:
        resp = client.post(
            f'/api/projects/{pid}/media/merge',
            files=[
                ('files', ('part1.mp4', b'fake', 'video/mp4')),
                ('files', ('notes.txt', b'not a video', 'text/plain')),
            ],
        )
        assert resp.status_code == 415
        assert 'Unsupported video file' in resp.json()['detail']
    finally:
        main.projects.pop(pid, None)


def test_merge_compatible_parts_stream_copy_and_preserves_chunks(monkeypatch, tmp_path):
    ffmpeg = main.find_media_tool('ffmpeg')
    ffprobe = main.find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        pytest.skip('ffmpeg/ffprobe unavailable')

    _setup_temp_db(monkeypatch, tmp_path)
    p1 = tmp_path / 'part1.mp4'
    p2 = tmp_path / 'part2.mp4'
    _make_sample_mp4(ffmpeg, p1, width=320, height=180, duration=0.6, with_audio=True)
    _make_sample_mp4(ffmpeg, p2, width=320, height=180, duration=0.6, with_audio=True)

    client = TestClient(main.app)
    created = client.post('/api/projects', json={'name': 'merged-copy', 'mode': 'DUB'}).json()
    pid = created['id']
    try:
        resp = client.post(
            f'/api/projects/{pid}/media/merge',
            files=[
                ('files', ('part1.mp4', p1.read_bytes(), 'video/mp4')),
                ('files', ('part2.mp4', p2.read_bytes(), 'video/mp4')),
            ],
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data['merged_count'] == 2
        assert data['method'] == 'copy'
        assert data['resolution'] == '320x180'
        assert len(data['chunks']) == 2
        assert data['chunks'][0]['index'] == 1 and data['chunks'][0]['start'] == 0.0
        assert data['chunks'][1]['index'] == 2 and data['chunks'][1]['start'] > 0.4
        assert Path(main.projects[pid]['media_path']).is_file()
    finally:
        main.projects.pop(pid, None)


def test_merge_heterogeneous_parts_falls_back_to_normalized_reencode(monkeypatch, tmp_path):
    ffmpeg = main.find_media_tool('ffmpeg')
    ffprobe = main.find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        pytest.skip('ffmpeg/ffprobe unavailable')

    _setup_temp_db(monkeypatch, tmp_path)
    p1 = tmp_path / 'part1.mp4'
    p2 = tmp_path / 'part2.mp4'
    # Different resolution AND second part has no audio stream -> must normalize cleanly.
    _make_sample_mp4(ffmpeg, p1, width=320, height=180, duration=0.5, with_audio=True)
    _make_sample_mp4(ffmpeg, p2, width=240, height=180, duration=0.5, with_audio=False)

    client = TestClient(main.app)
    created = client.post('/api/projects', json={'name': 'merged-reencode', 'mode': 'DUB'}).json()
    pid = created['id']
    try:
        resp = client.post(
            f'/api/projects/{pid}/media/merge',
            files=[
                ('files', ('part1.mp4', p1.read_bytes(), 'video/mp4')),
                ('files', ('part2.mp4', p2.read_bytes(), 'video/mp4')),
            ],
        )
        assert resp.status_code == 200, resp.text
        data = resp.json()
        assert data['merged_count'] == 2
        assert data['method'] == 'reencode'
        assert data['resolution'] == '320x180'
        assert len(data['chunks']) == 2
    finally:
        main.projects.pop(pid, None)


def test_named_batch_export_writes_distinct_files_into_shared_folder(monkeypatch, tmp_path):
    """Exporting two videos into the same folder with output_name never overwrites either."""
    ffmpeg = main.find_media_tool('ffmpeg')
    if not ffmpeg:
        pytest.skip('ffmpeg unavailable')

    data_root = _setup_temp_db(monkeypatch, tmp_path)
    shared_out = tmp_path / 'batch_exports'
    client = TestClient(main.app)
    created_ids: list[str] = []

    try:
        for stem in ('episode_01', 'episode_02'):
            proj = client.post('/api/projects', json={'name': stem, 'mode': 'DUB'}).json()
            pid = proj['id']
            created_ids.append(pid)
            proj_dir = data_root / pid
            proj_dir.mkdir(parents=True, exist_ok=True)
            src_video = proj_dir / 'original.mp4'
            dub_clip = proj_dir / 'dub_s1.wav'
            _make_sample_mp4(ffmpeg, src_video, width=320, height=180, duration=0.6, with_audio=True)
            subprocess.run(
                [ffmpeg, '-y', '-f', 'lavfi', '-i', 'sine=frequency=520:duration=0.4:sample_rate=48000', str(dub_clip)],
                check=True, capture_output=True, text=True,
            )
            main.projects[pid].update({
                'media_path': str(src_video),
                'media_name': f'{stem}.mp4',
                'has_media': True,
                'duration': '00:00:01',
                'duration_seconds': 0.6,
                'segments': [{'id': 's1', 'start': 0.0, 'end': 0.5, 'text': 'Hello', 'translation': 'សួស្តី'}],
                'audio_segments': [{
                    'id': 's1', 'start': 0.0, 'end': 0.5, 'text': 'សួស្តី',
                    'voice': 'Male Voice A', 'path': str(dub_clip),
                }],
            })
            resp = client.post(
                '/api/process/export',
                json={
                    'project_id': pid,
                    'workflow': 'export',
                    'include_subtitles': True,
                    'burn_subtitles': False,
                    'preserve_original_audio': True,
                    'export_mode': 'single',
                    'export_folder': str(shared_out),
                    'output_name': stem,
                    'deliver_to_folder': True,
                },
            )
            assert resp.status_code == 200, resp.text
            files = resp.json()['export']['files']
            assert f'{stem}_dubbed.mp4' in files
            assert f'{stem}.vtt' in files

        assert (shared_out / 'episode_01_dubbed.mp4').is_file()
        assert (shared_out / 'episode_01.vtt').is_file()
        assert (shared_out / 'episode_02_dubbed.mp4').is_file()
        assert (shared_out / 'episode_02.vtt').is_file()
    finally:
        for pid in created_ids:
            main.projects.pop(pid, None)


def test_local_picker_folder_scan_handles_unicode_and_natural_part_order(tmp_path):
    from backend.app import local_picker

    folder = tmp_path / '极品皇太子第2季-0451a07cea0d'
    folder.mkdir()
    for name in ('ep10.mp4', 'ep2.mp4', 'ep1.mp4', 'readme.txt'):
        (folder / name).write_bytes(b'data')

    found = local_picker.scan_video_folder(folder)
    assert [entry['name'] for entry in found] == ['ep1.mp4', 'ep2.mp4', 'ep10.mp4']
    assert all(entry['relative_path'].startswith('极品皇太子第2季-0451a07cea0d/') for entry in found)


def test_import_and_merge_from_local_paths_without_browser_upload(monkeypatch, tmp_path):
    ffmpeg = main.find_media_tool('ffmpeg')
    ffprobe = main.find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        pytest.skip('ffmpeg/ffprobe unavailable')

    _setup_temp_db(monkeypatch, tmp_path)
    p1 = tmp_path / '极品_part1.mp4'
    p2 = tmp_path / '极品_part2.mp4'
    _make_sample_mp4(ffmpeg, p1, width=320, height=180, duration=0.5, with_audio=True)
    _make_sample_mp4(ffmpeg, p2, width=320, height=180, duration=0.5, with_audio=True)

    client = TestClient(main.app)
    single_proj = client.post('/api/projects', json={'name': 'local-single', 'mode': 'DUB'}).json()
    merge_proj = client.post('/api/projects', json={'name': 'local-merge', 'mode': 'DUB'}).json()
    try:
        r_single = client.post(f"/api/projects/{single_proj['id']}/media/from-local", json={'path': str(p1)})
        assert r_single.status_code == 200, r_single.text
        assert r_single.json()['resolution'] == '320x180'

        r_merge = client.post(
            f"/api/projects/{merge_proj['id']}/media/merge-local",
            json={'paths': [str(p1), str(p2)]},
        )
        assert r_merge.status_code == 200, r_merge.text
        body = r_merge.json()
        assert body['merged_count'] == 2
        assert body['method'] == 'copy'
        assert len(body['chunks']) == 2
    finally:
        main.projects.pop(single_proj['id'], None)
        main.projects.pop(merge_proj['id'], None)
