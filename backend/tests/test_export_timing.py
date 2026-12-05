"""Timing around the export: the movie's exact length, and clips already trimmed and fitted.

A dub is fitted to the movie's length. That length used to be read from a
whole-second display string, so a film ending at 3600.9 s was treated as ending at
3600.0 and its last line was pulled forward. And every export re-trimmed and
re-measured every clip it had already trimmed and measured during the dub.
"""
from __future__ import annotations

import asyncio
import copy
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import main, segment_tts


def _ffmpeg(name: str) -> str:
    return shutil.which(name) or ''


# --- The movie's length -------------------------------------------------------------

@pytest.mark.parametrize('project, expected', [
    ({'duration': '00:00:10'}, 10.0),
    ({'duration': '01:23:45.678'}, 5025.678),
    ({'duration': '01:23:45', 'duration_seconds': 5025.678}, 5025.678),   # the exact figure wins
    ({'duration': '00:00:10', 'duration_seconds': 0}, 10.0),               # an unset figure is ignored
    ({'duration': '00:00:10', 'duration_seconds': True}, 10.0),
    ({'duration': 'nonsense'}, None),
    ({'duration': '00:10'}, None),
    ({'duration': '00:00:nan'}, None),
    ({'duration': '00:00:inf'}, None),
    ({'duration': '00:00:-5'}, None),
    ({}, None),
])
def test_the_movie_length_keeps_its_fraction(project, expected):
    assert main._media_duration_seconds(project) == pytest.approx(expected) if expected is not None else \
        main._media_duration_seconds(project) is None


def test_a_line_ending_inside_the_final_second_is_not_pulled_forward(monkeypatch, tmp_path):
    clip = tmp_path / 'last.mp3'
    clip.write_bytes(b'x')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.6)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: None)
    line = {'id': 'last', 'start': 3600.0, 'end': 3600.5, 'path': str(clip), 'trimmed': True}

    whole_seconds = main._resolve_speech_overlaps([copy.deepcopy(line)], main._media_duration_seconds({'duration': '01:00:00'}))
    exact = main._resolve_speech_overlaps(
        [copy.deepcopy(line)],
        main._media_duration_seconds({'duration': '01:00:00', 'duration_seconds': 3600.9}),
    )

    assert whole_seconds[0]['start'] < 3600.0, 'a movie cut short by 0.9 s forces its last line forward'
    assert exact[0]['start'] == 3600.0, 'with the real length the line simply fits'


# --- Clips already trimmed and fitted --------------------------------------------------

def _clip_files(tmp_path: Path, *names: str) -> dict[str, Path]:
    files = {}
    for name in names:
        files[name] = tmp_path / f'{name}.mp3'
        files[name].write_bytes(b'x' * 64)
    return files


def test_a_trimmed_clip_is_not_trimmed_again_and_an_older_one_is_trimmed_once(monkeypatch, tmp_path):
    files = _clip_files(tmp_path, 'spoken', 'older')
    trims: list[str] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_strip_clip_silence',
                        lambda ffmpeg, ffprobe, path: trims.append(path) or f'{path}.clean.mp3')
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 1.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: None)
    spoken = {'id': 'a', 'start': 0.0, 'end': 2.0, 'path': str(files['spoken']), 'trimmed': True}
    older = {'id': 'b', 'start': 2.0, 'end': 4.0, 'path': str(files['older'])}    # saved before clips were marked

    main._resolve_speech_overlaps([spoken, older], 100.0)
    assert trims == [str(files['older'])], 'only the clip that was never trimmed'
    assert older['trimmed'] is True and older['source_path'] == str(files['older'])

    main._resolve_speech_overlaps([spoken, older], 100.0)    # the export runs the same pass again
    assert trims == [str(files['older'])], 'and then never again'


def _fitted_line(tmp_path: Path, index: int, seconds: float) -> dict:
    clip = tmp_path / f'line{index}.mp3'
    clip.write_bytes(b'x' * 64)
    return {'id': f'l{index}', 'start': index * 2.0, 'end': index * 2.0 + 2.0, 'path': str(clip),
            'trimmed': True, 'fit': {'clip_seconds': seconds, 'slot_seconds': 2.0, 'tempo': 1.1}}


def test_a_fitted_clip_is_not_compressed_a_second_time_and_the_next_line_stays_on_its_cue(monkeypatch, tmp_path):
    speeds: list[float] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 2.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: speeds.append(speed) or None)
    lines = [_fitted_line(tmp_path, 0, 2.0), _fitted_line(tmp_path, 1, 2.0)]

    main._resolve_speech_overlaps(lines, 100.0)

    assert speeds == [], 'each clip was already fitted to its cue when it was spoken'
    assert (lines[0]['start'], lines[0]['end']) == (0.0, 2.0)
    assert lines[1]['start'] == 2.0, 'no pause is carved out, and the next line is not pushed back either'


def test_a_run_of_back_to_back_fitted_lines_stays_in_sync(monkeypatch, tmp_path):
    speeds: list[float] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 2.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: speeds.append(speed) or None)
    lines = [_fitted_line(tmp_path, index, 2.0) for index in range(20)]

    main._resolve_speech_overlaps(lines, 1000.0)

    assert [line['start'] for line in lines] == [index * 2.0 for index in range(20)], 'not a frame of drift'


def test_a_clip_that_was_never_fitted_is_compressed_to_leave_the_pause_as_before(monkeypatch, tmp_path):
    speeds: list[float] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 2.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: speeds.append(speed) or None)
    never_fitted = _fitted_line(tmp_path, 0, 2.0)
    never_fitted.pop('fit')
    never_fitted['end'] = 2.5
    follower = _fitted_line(tmp_path, 1, 1.0)
    follower['start'], follower['end'] = 2.0, 4.0

    main._resolve_speech_overlaps([never_fitted, follower], 100.0)

    assert speeds == [pytest.approx(2.0 / 1.92)], 'room before the next cue, less the pause'


def test_a_fitted_clip_that_still_overruns_its_cue_is_compressed(monkeypatch, tmp_path):
    speeds: list[float] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 3.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: speeds.append(speed) or None)
    overrun = [_fitted_line(tmp_path, 0, 3.0), _fitted_line(tmp_path, 1, 1.0)]

    main._resolve_speech_overlaps(overrun, 100.0)

    assert speeds == [pytest.approx(min(3.0 / 1.92, main._MAX_DUB_TEMPO))]


def test_a_clip_is_measured_once_until_its_file_changes(monkeypatch, tmp_path):
    files = _clip_files(tmp_path, 'a')
    probes: list[str] = []
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: probes.append(path) or 1.0)
    monkeypatch.setattr(main, '_fit_audio_speed', lambda path, speed: None)
    line = {'id': 'a', 'start': 0.0, 'end': 2.0, 'path': str(files['a']), 'trimmed': True}

    main._resolve_speech_overlaps([line], 100.0)
    main._resolve_speech_overlaps([line], 100.0)    # the export measures everything again
    assert probes == [str(files['a'])]

    files['a'].write_bytes(b'y' * 200)                # the line was spoken again into the same file
    main._resolve_speech_overlaps([line], 100.0)
    assert probes == [str(files['a']), str(files['a'])]
    json.dumps(line['probe']), 'the remembered length is plain project data'


# --- A real export through ffmpeg --------------------------------------------------------

def _run(command: list[str]) -> None:
    subprocess.run(command, check=True, capture_output=True)


def _has_audio_and_video(path: Path) -> bool:
    probe = subprocess.run(
        [_ffmpeg('ffprobe'), '-v', 'error', '-show_entries', 'stream=codec_type', '-of', 'json', str(path)],
        check=True, capture_output=True, text=True,
    )
    kinds = {stream['codec_type'] for stream in json.loads(probe.stdout)['streams']}
    return {'audio', 'video'} <= kinds


@pytest.mark.skipif(not _ffmpeg('ffmpeg') or not _ffmpeg('ffprobe'), reason='ffmpeg/ffprobe not on PATH')
def test_parts_with_more_lines_than_one_command_are_mixed_in_batches(tmp_path, monkeypatch):
    """A long part has hundreds of lines. Put them all in one ffmpeg command and Windows
    refuses it (command line too long); they are pre-mixed in batches, as the whole film is."""
    monkeypatch.setattr(main, 'MIX_BATCH_CLIPS', 5)
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    media = tmp_path / 'movie.mp4'
    _run([_ffmpeg('ffmpeg'), '-y', '-f', 'lavfi', '-i', 'testsrc=duration=3:size=160x90:rate=10',
          '-f', 'lavfi', '-i', 'sine=frequency=330:duration=3', '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
          '-c:a', 'aac', '-shortest', str(media)])
    clips = [tmp_path / 'clip0.mp3']
    _run([_ffmpeg('ffmpeg'), '-y', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=0.2',
          '-ar', '24000', '-b:a', '48k', str(clips[0])])
    for index in range(1, 12):
        clips.append(tmp_path / f'clip{index}.mp3')
        shutil.copy2(clips[0], clips[-1])
    starts = [0.1 + index * 0.24 for index in range(12)]    # 12 lines inside a 3 s part
    pid = 'batched-export'
    main.projects[pid] = {
        'id': pid, 'name': 'batched', 'mode': 'DUB', 'media_path': str(media), 'duration': '00:00:03',
        'duration_seconds': 3.0, 'target_language': 'English', 'status': 'Ready', 'progress': 90,
        'segments': [{'id': f's{index}', 'start': start, 'end': start + 0.2, 'speaker': 'Speaker 1',
                      'text': 'x', 'translation': f'Line {index}.'} for index, start in enumerate(starts)],
        'audio_segments': [
            {'id': f's{index}', 'start': start, 'end': start + 0.2, 'source_start': start,
             'text': f'Line {index}.', 'character': 'Speaker 1', 'voice': 'edge:Male Voice A',
             'gender': 'Male', 'path': str(clip), 'trimmed': True}
            for index, (start, clip) in enumerate(zip(starts, clips))
        ],
        'chunks': [{'index': 1, 'path': str(media), 'start': 0.0, 'duration': 3.0}],
        'chunk_seconds': 3.0,
    }

    response = TestClient(main.app).post('/api/process/export', json={
        'project_id': pid, 'include_subtitles': False, 'export_mode': 'both', 'deliver_to_folder': False,
        'preserve_original_audio': True, 'original_audio_volume': 0.25, 'auto_duck': True,
    })

    assert response.status_code == 200, response.text
    body = response.json()
    assert body['export']['video_url'] and body['export']['parts'] == [{'index': 1, 'name': 'part_001.mp4'}]
    export = tmp_path / 'data' / pid / 'export'
    assert _has_audio_and_video(export / 'dubbed-video.mp4')
    assert _has_audio_and_video(export / 'parts' / 'part_001.mp4')
    # 12 lines at 5 a batch: three pre-mixed tracks stand in for the twelve inputs.
    assert sorted(path.name for path in (export / 'parts' / 'mix').glob('*.wav')) == [
        'part_001_000.wav', 'part_001_001.wav', 'part_001_002.wav']
    assert not list((export / 'parts').glob('styled-*.mp4'))
    main.projects.pop(pid, None)


def test_a_short_part_keeps_its_lines_right_in_the_command(tmp_path, monkeypatch):
    """Up to a batch of lines, nothing is pre-mixed: the lines are inputs of the part's own command."""
    monkeypatch.setattr(main, 'MIX_BATCH_CLIPS', 5)
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    # The clips are already trimmed and their length is known: no process is started for them.
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.2)
    commands: list[list[str]] = []
    probe = subprocess.CompletedProcess(
        [], 0, stdout=json.dumps({'format': {'duration': '3.0'}, 'streams': [
            {'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}]}), stderr='')

    async def without_threads(function, *args, **kwargs):
        if function is subprocess.run:
            return probe    # the one probe of the film at the start
        return function(*args, **kwargs)

    async def record(command: list[str]) -> None:
        commands.append(command)

    monkeypatch.setattr(main, 'run_in_threadpool', without_threads)
    monkeypatch.setattr(main, '_run_tool', record)
    media = tmp_path / 'movie.mp4'
    media.write_bytes(b'x')
    clip = tmp_path / 'clip.mp3'
    clip.write_bytes(b'x')
    pid = 'short-part'
    main.projects[pid] = {
        'id': pid, 'name': 'short', 'mode': 'DUB', 'media_path': str(media), 'duration': '00:00:03',
        'target_language': 'English', 'status': 'Ready',
        'segments': [{'id': 's0', 'start': 0.5, 'end': 0.7, 'speaker': 'Speaker 1', 'text': 'x', 'translation': 'Hi.'}],
        'audio_segments': [{'id': 's0', 'start': 0.5, 'end': 0.7, 'source_start': 0.5, 'text': 'Hi.',
                            'character': 'Speaker 1', 'voice': 'edge:Male Voice A', 'path': str(clip), 'trimmed': True}],
        'chunks': [{'index': 1, 'path': str(media), 'start': 0.0, 'duration': 3.0}],
    }

    response = TestClient(main.app).post('/api/process/export', json={
        'project_id': pid, 'include_subtitles': False, 'export_mode': 'parts', 'deliver_to_folder': False,
        'preserve_original_audio': False,
    })

    assert response.status_code == 200, response.text
    (part,) = commands
    assert [item for item in part if item.endswith('.mp3')] == [str(clip)], 'the line itself is an input'
    assert any('adelay=500|500' in item for item in part), 'at its moment inside the part'
    assert not list((tmp_path / 'data' / pid / 'export' / 'parts' / 'mix').glob('*.wav')), 'nothing was pre-mixed'
    main.projects.pop(pid, None)


def test_a_failed_command_is_reported_with_ffmpegs_own_message():
    """The export shows ffmpeg's last lines, not just 'failed': the helper must not swallow them."""
    import sys

    failing = [sys.executable, '-c', 'import sys; sys.stderr.write("Invalid filter: nonsense"); sys.exit(1)']
    with pytest.raises(subprocess.CalledProcessError) as caught:
        asyncio.run(main._run_tool(failing))

    assert 'Invalid filter' in caught.value.stderr
    assert caught.value.cmd == failing
