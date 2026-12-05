"""Where an export is saved.

A film with a long title was fully exported — encoded, converted to the platform's
frame — and then failed at the very last step with "[WinError 3] The system cannot
find the path specified". Its folder name is cut at 60 characters, and the cut left
a space at the end. Windows drops a trailing space from a folder's own name, so the
folder was created without it and no file could then be saved inside it.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import main

TITLE = 'vidssave.com BTTH - Battle of the Two Emperors! Movie 2026! Final Episode! 480P'


# --- The folder name -------------------------------------------------------------------

@pytest.mark.parametrize('name, expected', [
    (TITLE, 'vidssave.com BTTH - Battle of the Two Emperors! Movie 2026!'),   # the cut lands just after a space
    ('Chapter 12. The return', 'Chapter 12. The return'),                     # a dot inside stays
    ('Chapter 12 ...', 'Chapter 12'),                                         # a trailing dot is dropped too
    ('x' * 59 + ' ' + 'more', 'x' * 59),                                      # only the cut exposes the space
    ('x' * 80, 'x' * 60),                                                     # the limit itself is unchanged
    ('.', 'project'),
    ('   ', 'project'),
])
def test_a_folder_name_never_ends_in_a_space_or_a_dot(name, expected):
    assert main._safe_folder_name(name) == expected


def test_a_file_can_be_saved_inside_the_folder_of_a_long_title(tmp_path, monkeypatch):
    """The real thing, as the export does it: create the folder, then copy a file into it."""
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    (tmp_path / 'Videos').mkdir()
    folder = main._default_export_folder({'name': TITLE})
    source = tmp_path / 'encoded.mp4'
    source.write_bytes(b'mp4')

    folder.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, folder / 'dubbed-video.mp4')

    assert folder.parent == tmp_path / 'Videos' / 'DubVibe'
    assert (folder / 'dubbed-video.mp4').read_bytes() == b'mp4'


# --- Through the export route ----------------------------------------------------------

def _install_film(monkeypatch, tmp_path: Path, name: str) -> str:
    """A project whose export runs no ffmpeg: the tools are recorded, not run."""
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.2)
    monkeypatch.setattr(main, '_is_readable_audio', lambda ffprobe, path: True)
    probe = subprocess.CompletedProcess([], 0, stdout=json.dumps({'format': {'duration': '3.0'}, 'streams': [
        {'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}]}), stderr='')

    async def without_threads(function, *args, **kwargs):
        if function is subprocess.run:
            return probe    # the one look at the film at the start
        return function(*args, **kwargs)

    async def record(command: list[str]) -> None:
        output = Path(command[-1])
        if output.parent.is_dir():    # the mix and the encode "write" their files
            output.write_bytes(b'media')

    monkeypatch.setattr(main, 'run_in_threadpool', without_threads)
    monkeypatch.setattr(main, '_run_tool', record)
    media, clip = tmp_path / 'film.mp4', tmp_path / 'clip.mp3'
    media.write_bytes(b'x')
    clip.write_bytes(b'x')
    pid = 'long-title'
    main.projects[pid] = {
        'id': pid, 'name': name, 'mode': 'DUB', 'media_path': str(media), 'duration': '00:00:03',
        'target_language': 'English', 'status': 'Ready',
        'segments': [{'id': 's0', 'start': 0.5, 'end': 0.7, 'speaker': 'Speaker 1', 'text': 'x', 'translation': 'Hi.'}],
        'audio_segments': [{'id': 's0', 'start': 0.5, 'end': 0.7, 'source_start': 0.5, 'text': 'Hi.',
                            'character': 'Speaker 1', 'voice': 'edge:Male Voice A', 'path': str(clip), 'trimmed': True}],
    }
    return pid


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The user's folder, with its Videos folder: the default destination lives there."""
    monkeypatch.setattr(Path, 'home', classmethod(lambda cls: tmp_path))
    (tmp_path / 'Videos').mkdir()
    return tmp_path


def test_the_export_is_saved_into_the_default_folder_of_a_long_title(tmp_path, monkeypatch, home):
    pid = _install_film(monkeypatch, tmp_path, TITLE)
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid, 'include_subtitles': False, 'export_mode': 'single',
            'deliver_to_folder': True, 'preserve_original_audio': False, 'platform_style': 'original',
        })

        assert response.status_code == 200, response.text
        saved = home / 'Videos' / 'DubVibe' / 'vidssave.com BTTH - Battle of the Two Emperors! Movie 2026!'
        assert response.json()['export']['folder'] == str(saved)
        assert response.json()['export']['files'] == ['dubbed-video.mp4']
        assert (saved / 'dubbed-video.mp4').read_bytes() == b'media', 'the film really is in the folder'
        assert main.projects[pid]['status'] == 'Ready'
    finally:
        main.projects.pop(pid, None)


def test_a_folder_that_cannot_be_created_is_named_in_the_failure(tmp_path, monkeypatch, home):
    pid = _install_film(monkeypatch, tmp_path, TITLE)
    destination = main._default_export_folder(main.projects[pid])
    real_mkdir = Path.mkdir

    def failing_mkdir(self, *args, **kwargs):
        if self == destination:
            # As Windows reports it (the fourth argument is the WinError code).
            raise FileNotFoundError(3, 'The system cannot find the path specified', None, 3)
        return real_mkdir(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'mkdir', failing_mkdir)
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid, 'include_subtitles': False, 'export_mode': 'single',
            'deliver_to_folder': True, 'preserve_original_audio': False, 'platform_style': 'original',
        })

        assert response.status_code == 500
        detail = response.json()['detail']
        assert detail.startswith(f'Video export failed: could not save into {destination}: ')
        assert 'WinError 3' in detail
        kept = Path(main.projects[pid]['video_path'])
        assert kept.is_file() and detail.endswith(f'The finished video is kept at {kept}.')
        assert main.projects[pid]['status'] == 'Ready', 'a failed save does not leave the project exporting'
    finally:
        main.projects.pop(pid, None)


def test_a_copy_that_fails_halfway_is_named_in_the_failure(tmp_path, monkeypatch, home):
    pid = _install_film(monkeypatch, tmp_path, TITLE)

    def refusing_copy(source, target):
        raise PermissionError(13, 'Access is denied')

    monkeypatch.setattr(main.shutil, 'copy2', refusing_copy)
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid, 'include_subtitles': False, 'export_mode': 'single',
            'deliver_to_folder': True, 'preserve_original_audio': False, 'platform_style': 'original',
        })

        assert response.status_code == 500
        destination = main._default_export_folder(main.projects[pid])
        assert destination.is_dir(), 'the folder was made before the copy was tried'
        assert response.json()['detail'].startswith(f'Video export failed: could not save into {destination}: ')
        assert 'Access is denied' in response.json()['detail']
    finally:
        main.projects.pop(pid, None)
