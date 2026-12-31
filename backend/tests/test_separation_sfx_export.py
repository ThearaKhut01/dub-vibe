"""Separated SFX + music bed mixing during export (especially no-dialogue parts)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main


def _run_export(tmp_path: Path, monkeypatch, *, export_mode: str, auto_duck: bool,
                original_audio_volume: float, keep_music: bool = True, keep_sfx: bool = True,
                preserve_original_audio: bool = True, keep_nonverbal: bool = False,
                nonverbal_volume: float = 1.0) -> list[list[str]]:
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
    nonverbal = tmp_path / 'original-nonverbal.wav'
    clip = tmp_path / 'line1.mp3'
    for f in (media, chunk1, chunk2, voices, music, sfx, nonverbal, clip):
        f.write_bytes(b'data')

    pid = 'sep-sfx-export'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'duration_seconds': 10.0, 'target_language': 'Khmer',
        'stems': {'voices': str(voices), 'music': str(music), 'sfx': str(sfx), 'nonverbal': str(nonverbal)},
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
            'keep_nonverbal': keep_nonverbal,
            'nonverbal_volume': nonverbal_volume,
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
    assert '[bedbus]' in duck_graph and 'amultiply[ducked]' in duck_graph
    assert 'sidechaincompress' not in duck_graph
    assert any(str(arg).endswith('duck-envelope.wav') for arg in duck_final)

    const_cmds = _run_export(tmp_path, monkeypatch, export_mode='single', auto_duck=False, original_audio_volume=0.0)
    const_final = [cmd for cmd in const_cmds if str(cmd[-1]).endswith('dubbed-video.mp4')][0]
    const_graph = const_final[const_final.index('-filter_complex') + 1]
    assert '[bedbus]' not in const_graph and 'volume=0.000' not in const_graph


def test_parts_export_ducks_across_original_segment_span(tmp_path, monkeypatch):
    commands = _run_export(tmp_path, monkeypatch, export_mode='parts', auto_duck=True, original_audio_volume=0.0)
    part1 = [cmd for cmd in commands if str(cmd[-1]).endswith('part_001.mp4')][0]
    graph = part1[part1.index('-filter_complex') + 1]
    # 0 = chunk video, 1 = dub clip, 2..3 = music/sfx bed, 4 = duck envelope slice.
    assert '[pbedbus][4:a]amultiply[pducked]' in graph
    envelope_inputs = [i for i, arg in enumerate(part1) if str(arg).endswith('duck-envelope.wav')]
    assert envelope_inputs, 'expected the duck envelope input on the part command'
    at = envelope_inputs[-1]
    assert part1[at - 5:at] == ['-ss', '0.000', '-t', '5.000', '-i']
    assert 'sidechaincompress' not in graph

    # Part 2 has no dialogue lines, so it keeps the full bed without an envelope.
    part2 = _part2_command(commands)
    assert 'amultiply' not in part2[part2.index('-filter_complex') + 1]


def test_combined_export_mixes_nonverbal_layer_independently_of_ducked_bed(tmp_path, monkeypatch):
    commands = _run_export(
        tmp_path, monkeypatch, export_mode='single', auto_duck=True,
        original_audio_volume=0.0, keep_nonverbal=True, nonverbal_volume=0.8,
    )
    final = [cmd for cmd in commands if str(cmd[-1]).endswith('dubbed-video.mp4')][0]
    graph = final[final.index('-filter_complex') + 1]
    inputs = [final[i + 1] for i, arg in enumerate(final) if arg == '-i']
    # media=0, bed music/sfx=1..2, nonverbal=3, dub group=4, duck envelope=5.
    assert inputs[3].endswith('original-nonverbal.wav')
    assert '[3:a]volume=0.800[nonverbal]' in graph
    # The vocalization layer bypasses the duck multiply and enters the final mix.
    assert '[voicesmix][nonverbal][ducked]amix=inputs=3' in graph
    assert '[bedbus][5:a]amultiply[ducked]' in graph

    # Turning the layer off restores the previous graph with no extra input.
    plain = _run_export(
        tmp_path, monkeypatch, export_mode='single', auto_duck=True,
        original_audio_volume=0.0, keep_nonverbal=False,
    )
    plain_final = [cmd for cmd in plain if str(cmd[-1]).endswith('dubbed-video.mp4')][0]
    plain_graph = plain_final[plain_final.index('-filter_complex') + 1]
    assert 'nonverbal' not in plain_graph
    assert all(not str(arg).endswith('original-nonverbal.wav') for arg in plain_final)


def test_parts_export_adds_nonverbal_layer_and_silent_parts_keep_it(tmp_path, monkeypatch):
    commands = _run_export(
        tmp_path, monkeypatch, export_mode='parts', auto_duck=True,
        original_audio_volume=0.0, keep_nonverbal=True, nonverbal_volume=0.6,
    )
    part1 = [cmd for cmd in commands if str(cmd[-1]).endswith('part_001.mp4')][0]
    graph1 = part1[part1.index('-filter_complex') + 1]
    # chunk=0, dub track=1, bed=2..3, nonverbal=4, duck envelope=5.
    assert '[4:a]volume=0.600[pnonverbal]' in graph1
    assert '[pbedbus][5:a]amultiply[pducked]' in graph1
    assert '[pvoicesmix][pnonverbal][pducked]amix=inputs=3' in graph1

    part2 = _part2_command(commands)
    graph2 = part2[part2.index('-filter_complex') + 1]
    inputs2 = [part2[i + 1] for i, arg in enumerate(part2) if arg == '-i']
    assert any(str(path).endswith('original-nonverbal.wav') for path in inputs2)
    assert 'pvocal' in graph2
    assert 'loudnorm=I=-16:TP=-1.5:LRA=11' in graph2
    assert '-an' not in part2


def test_stem_preview_endpoint_streams_stems_and_builds_combined_bed(tmp_path, monkeypatch):
    voices = tmp_path / 'original-voices.wav'
    music = tmp_path / 'original-music.wav'
    sfx = tmp_path / 'original-sfx.wav'
    nonverbal = tmp_path / 'original-nonverbal.wav'
    voices.write_bytes(b'RIFFvoices')
    music.write_bytes(b'RIFFmusic')
    sfx.write_bytes(b'RIFFsfx')
    nonverbal.write_bytes(b'RIFFnonverbal')

    built: list[list[str]] = []

    async def fake_run_tool(command: list[str]) -> None:
        built.append(list(command))
        Path(command[-1]).write_bytes(b'RIFFcombined-bed')

    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_run_tool', fake_run_tool)

    pid = 'stem-preview-test'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None,
        'duration': '00:00:10', 'target_language': 'Khmer',
        'stems': {'voices': str(voices), 'music': str(music), 'sfx': str(sfx), 'nonverbal': str(nonverbal)},
        'segments': [], 'audio_segments': [],
    }
    try:
        client = TestClient(main.app)
        assert client.get(f'/api/projects/{pid}/stems/voices').content == b'RIFFvoices'
        assert client.get(f'/api/projects/{pid}/stems/music').content == b'RIFFmusic'
        assert client.get(f'/api/projects/{pid}/stems/sfx').content == b'RIFFsfx'
        assert client.get(f'/api/projects/{pid}/stems/nonverbal').content == b'RIFFnonverbal'

        # First bed request builds original-bed.wav; second reuses the cached WAV.
        bed1 = client.get(f'/api/projects/{pid}/stems/bed')
        assert bed1.status_code == 200 and bed1.content == b'RIFFcombined-bed'
        assert len(built) == 1
        bed2 = client.get(f'/api/projects/{pid}/stems/bed')
        assert bed2.status_code == 200 and bed2.content == b'RIFFcombined-bed'
        assert len(built) == 1, 'cached bed WAV is reused without re-mixing'

        # Reject invalid stem names (URL-encoded '..' reaches the route parameter instead of normalizing).
        assert client.get(f'/api/projects/{pid}/stems/%2e%2e').status_code == 404
        assert client.get(f'/api/projects/{pid}/stems/unknown').status_code == 404
    finally:
        main.projects.pop(pid, None)
