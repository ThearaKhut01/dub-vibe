"""Separated SFX + music bed mixing during export (especially no-dialogue parts)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main


def _run_export(tmp_path: Path, monkeypatch, *, export_mode: str, auto_duck: bool,
                original_audio_volume: float, keep_music: bool = True, keep_sfx: bool = True,
                preserve_original_audio: bool = True) -> list[list[str]]:
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.5)
    monkeypatch.setattr(main, '_is_readable_audio', lambda ffprobe, path: True)
    probe = subprocess.CompletedProcess(
        [], 0,
        stdout=json.dumps({
            'format': {'duration': '10.0'},
            'streams': [{'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}],
        }),
        stderr='',
    )

    async def fake_threadpool(fn, *args, **kwargs):
        return probe if fn is subprocess.run else fn(*args, **kwargs)

    commands: list[list[str]] = []

    async def record_tool(command: list[str]) -> None:
        commands.append(list(command))
        Path(command[-1]).parent.mkdir(parents=True, exist_ok=True)
        Path(command[-1]).write_bytes(b'out')

    monkeypatch.setattr(main, 'run_in_threadpool', fake_threadpool)
    monkeypatch.setattr(main, '_run_tool', record_tool)

    media = tmp_path / 'movie.mp4'
    chunk1 = tmp_path / 'chunk_0001.mkv'
    chunk2 = tmp_path / 'chunk_0002.mkv'
    voices = tmp_path / 'original-voices.wav'
    music = tmp_path / 'original-music.wav'
    sfx = tmp_path / 'original-sfx.wav'
    clip = tmp_path / 'line1.mp3'
    for f in (media, chunk1, chunk2, voices, music, sfx, clip):
        f.write_bytes(b'data')

    pid = 'sep-sfx-export'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'duration_seconds': 10.0, 'target_language': 'Khmer',
        'stems': {'voices': str(voices), 'music': str(music), 'sfx': str(sfx)},
        'chunks': [
            # Part 1 has dialogue at t=1.0; Part 2 (5.0..10.0) is an action-only part with NO dialogue.
            {'index': 1, 'path': str(chunk1), 'start': 0.0, 'duration': 5.0},
            {'index': 2, 'path': str(chunk2), 'start': 5.0, 'duration': 5.0},
        ],
        'segments': [{'id': 's1', 'start': 1.0, 'end': 2.0, 'speaker': 'Speaker 1', 'text': 'hi', 'translation': 'សួស្តី'}],
        'audio_segments': [{
            'id': 's1', 'start': 1.0, 'end': 2.0, 'source_start': 1.0,
            'text': 'សួស្តី', 'voice': 'edge:Male Voice A', 'path': str(clip), 'trimmed': True,
        }],
    }
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid,
            'include_subtitles': False,
            'export_mode': export_mode,
            'deliver_to_folder': False,
            'preserve_original_audio': preserve_original_audio,
            'original_audio_volume': original_audio_volume,
            'auto_duck': auto_duck,
            'keep_music': keep_music,
            'keep_sfx': keep_sfx,
        })
        assert response.status_code == 200, response.text
        return commands
    finally:
        main.projects.pop(pid, None)


def _part2_command(commands: list[list[str]]) -> list[str]:
    matches = [cmd for cmd in commands if str(cmd[-1]).endswith('part_002.mp4')]
    assert len(matches) == 1, f'expected part_002.mp4 command, got {commands}'
    return matches[0]


def test_silent_part_keeps_full_sfx_and_music_volume_when_auto_duck_is_on(tmp_path, monkeypatch):
    commands = _run_export(tmp_path, monkeypatch, export_mode='parts', auto_duck=True, original_audio_volume=0.0)
    cmd = _part2_command(commands)
    graph = cmd[cmd.index('-filter_complex') + 1]
    assert 'volume=' not in graph, 'no speech in this part, so auto-duck must leave SFX/music at 100%'
    assert 'loudnorm=I=-16:TP=-1.5:LRA=11' in graph
    assert '-an' not in cmd


def test_silent_part_uses_constant_volume_when_auto_duck_is_off(tmp_path, monkeypatch):
    commands = _run_export(tmp_path, monkeypatch, export_mode='parts', auto_duck=False, original_audio_volume=0.25)
    cmd = _part2_command(commands)
    graph = cmd[cmd.index('-filter_complex') + 1]
    assert 'volume=0.250,' in graph
    assert 'loudnorm=I=-16:TP=-1.5:LRA=11' in graph


def test_silent_part_is_muted_when_auto_duck_is_off_and_volume_is_zero(tmp_path, monkeypatch):
    commands = _run_export(tmp_path, monkeypatch, export_mode='parts', auto_duck=False, original_audio_volume=0.0)
    cmd = _part2_command(commands)
    assert '-an' in cmd
    assert '-filter_complex' not in cmd


def test_combined_export_zero_volume_ducks_when_auto_duck_on_and_drops_bed_when_off(tmp_path, monkeypatch):
    duck_cmds = _run_export(tmp_path, monkeypatch, export_mode='single', auto_duck=True, original_audio_volume=0.0)
    duck_final = [cmd for cmd in duck_cmds if str(cmd[-1]).endswith('dubbed-video.mp4')][0]
    duck_graph = duck_final[duck_final.index('-filter_complex') + 1]
    assert '[bedbus]' in duck_graph and 'sidechaincompress' in duck_graph

    const_cmds = _run_export(tmp_path, monkeypatch, export_mode='single', auto_duck=False, original_audio_volume=0.0)
    const_final = [cmd for cmd in const_cmds if str(cmd[-1]).endswith('dubbed-video.mp4')][0]
    const_graph = const_final[const_final.index('-filter_complex') + 1]
    assert '[bedbus]' not in const_graph and 'volume=0.000' not in const_graph
