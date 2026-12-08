"""The end of the last word.

"One, two, three, four, five" ends with a "v" that stays audible for about 150 ms after
it has dropped under -38 dB. The silence trim used to stop a clip 40 ms after that
crossing, so the word was cut off while it could still be heard. These tests hold the
rule that keeps the ending, in both places it runs, and the two guarantees around it:
nothing else ever cuts a clip, and audio trimmed by the old rule is spoken again instead
of being reused.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import main, segment_tts, tts_service

FFMPEG = shutil.which('ffmpeg') or ''
FFPROBE = shutil.which('ffprobe') or ''
needs_ffmpeg = pytest.mark.skipif(not FFMPEG or not FFPROBE, reason='ffmpeg/ffprobe not on PATH')

SR = 24000
# A spoken line is cut where its sound ends for good, so the rule is judged on the two
# levels that matter: -38 dB, where the old rule gave up, and -55 dB, still audible.
OLD_RULE_LEVEL = -38
AUDIBLE = -55


# --- A line of speech with a known shape ------------------------------------------------

def _spoken_line(path: Path) -> None:
    """Write a clip shaped like a line of speech.

    0.30 s room tone | 0.20 s tone | 0.25 s pause | 0.20 s tone | 0.30 s fade from -25 dB
    to -90 dB | 0.60 s room tone. The fade is the end of the last word: a voiced
    consonant or a final vowel dying away.
    """
    rng = np.random.default_rng(7)

    def tone(seconds: float) -> np.ndarray:
        return 0.3 * np.sin(2 * np.pi * 220 * np.arange(int(seconds * SR)) / SR)

    def fade(seconds: float) -> np.ndarray:
        count = int(seconds * SR)
        level = 10 ** ((-25 - 65 * np.arange(count) / count) / 20)
        return level * np.sin(2 * np.pi * 220 * np.arange(count) / SR)

    def room(seconds: float) -> np.ndarray:
        return 10 ** (-80 / 20) * rng.standard_normal(int(seconds * SR))

    signal = np.concatenate([room(0.30), tone(0.20), np.zeros(int(0.25 * SR)), tone(0.20), fade(0.30), room(0.60)])
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-f', 'f32le', '-ar', str(SR), '-ac', '1', '-i', 'pipe:0',
         '-c:a', 'libmp3lame', '-q:a', '4', str(path)],
        input=signal.astype('<f4').tobytes(), check=True,
    )


def _pcm(path: Path) -> np.ndarray:
    raw = subprocess.run(
        [FFMPEG, '-v', 'error', '-i', str(path), '-f', 'f32le', '-ac', '1', '-ar', str(SR), 'pipe:1'],
        capture_output=True, check=True,
    ).stdout
    return np.frombuffer(raw, dtype='<f4').astype('<f8')


def _levels(samples: np.ndarray, window: float = 0.005):
    """RMS of the clip in 5 ms steps, and the step size."""
    size = int(window * SR)
    count = len(samples) // size
    values = np.sqrt((samples[:count * size].reshape(count, size) ** 2).mean(axis=1))
    return values, window


def _db(value: float) -> float:
    return 20 * np.log10(max(float(value), 1e-12))


def _first_above(values: np.ndarray, window: float, level: float) -> float:
    hits = np.nonzero(values > 10 ** (level / 20))[0]
    return float(hits[0]) * window if len(hits) else 0.0


def _last_above(values: np.ndarray, window: float, level: float) -> float:
    hits = np.nonzero(values > 10 ** (level / 20))[0]
    return float(hits[-1] + 1) * window if len(hits) else 0.0


def _ends_quietly(samples: np.ndarray) -> bool:
    """True when the clip ends in silence: its last 10 ms are under -60 dB."""
    return _db(np.sqrt((samples[-int(0.01 * SR):] ** 2).mean())) < -60


def _keeps_the_ending(samples: np.ndarray) -> float:
    """How much of the fade that follows the last full-level sound is still there."""
    values, window = _levels(samples)
    return _last_above(values, window, AUDIBLE) - _last_above(values, window, -20)


def _longest_inner_pause(samples: np.ndarray) -> float:
    """The longest stretch under -50 dB between the first and the last full-level sound."""
    values, window = _levels(samples)
    loud = np.nonzero(values > 10 ** (-20 / 20))[0]
    inside = values[loud[0]:loud[-1] + 1] < 10 ** (-50 / 20)
    longest = current = 0
    for quiet in inside:
        current = current + 1 if quiet else 0
        longest = max(longest, current)
    return longest * window


# --- The rule, in both places it runs ---------------------------------------------------

def test_the_rule_gives_the_end_of_a_word_until_it_is_really_over():
    leading, trailing = tts_service.SILENCE_TRIM_FILTER.split(',areverse,')

    assert 'start_threshold=-38dB:start_silence=0.04' in leading, 'the start of a line is trimmed as tightly as before'
    assert 'start_threshold=-50dB:start_silence=0.10' in trailing, 'the end only once it is under -50 dB, then 100 ms more'
    assert 'afade=t=in:st=0:d=0.02' in trailing, 'and the last 20 ms fade, so nothing stops dead'


@needs_ffmpeg
def test_the_end_of_the_last_word_survives_the_trim(tmp_path):
    clip = tmp_path / 'line.mp3'
    _spoken_line(clip)

    tts_service.strip_audio_silence(str(clip))

    samples = _pcm(clip)
    kept = _keeps_the_ending(samples)
    assert kept >= 0.115, f'the fade of the last word is cut off: {kept * 1000:.0f} ms of 139 ms kept'
    assert _ends_quietly(samples), 'the clip stops where it can still be heard'
    values, window = _levels(samples)
    assert _first_above(values, window, -20) <= 0.12, 'the dead air before the first word is still removed'
    pause = _longest_inner_pause(samples)
    assert 0.20 <= pause <= 0.30, f'the pause between two words is left alone: {pause:.3f} s'


@needs_ffmpeg
def test_the_old_rule_cut_the_word_off(tmp_path):
    """The same clip under the rule that was there before, to show what the new one fixes."""
    clip = tmp_path / 'line.mp3'
    _spoken_line(clip)
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-i', str(clip), '-af',
         'silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.04,areverse,'
         'silenceremove=start_periods=1:start_threshold=-38dB:start_silence=0.04,areverse',
         '-c:a', 'libmp3lame', '-q:a', '4', str(clip.with_name('old.mp3'))],
        check=True,
    )

    samples = _pcm(clip.with_name('old.mp3'))

    assert _keeps_the_ending(samples) < 0.10, 'under the old rule most of the fade is gone'
    assert not _ends_quietly(samples), 'and the clip stops while the word is still audible'


@needs_ffmpeg
def test_the_fitter_trims_by_the_same_rule_and_never_hands_out_an_older_trim(tmp_path):
    clip = tmp_path / 'line.mp3'
    _spoken_line(clip)
    clean = clip.parent / 'clean'
    clean.mkdir()
    older = clean / 'line.mp3'               # what the previous rule left in that folder
    older.write_bytes(b'x' * 64)

    trimmed = Path(main._strip_clip_silence(FFMPEG, FFPROBE, str(clip)))

    assert trimmed == clean / f'line.trim{tts_service.TRIM_VERSION}.mp3', 'kept under a name that carries the rule'
    samples = _pcm(trimmed)
    assert _keeps_the_ending(samples) >= 0.115 and _ends_quietly(samples)
    written = trimmed.stat().st_mtime_ns
    assert Path(main._strip_clip_silence(FFMPEG, FFPROBE, str(clip))) == trimmed
    assert trimmed.stat().st_mtime_ns == written, 'trimmed once: the second call reuses the file'


@needs_ffmpeg
def test_the_fitter_takes_its_rule_from_the_one_definition(tmp_path, monkeypatch):
    clip = tmp_path / 'line.mp3'
    _spoken_line(clip)

    monkeypatch.setattr(tts_service, 'SILENCE_TRIM_FILTER', 'anull')    # a rule that trims nothing
    Path(main._strip_clip_silence(FFMPEG, FFPROBE, str(clip)))

    assert len(_pcm(clip.parent / 'clean' / f'line.trim{tts_service.TRIM_VERSION}.mp3')) / SR > 1.8, \
        'the fitter did what the shared rule said'


# --- Nothing else ever cuts a clip ------------------------------------------------------

def _tone(path: Path, seconds: float) -> Path:
    subprocess.run(
        [FFMPEG, '-v', 'error', '-y', '-f', 'lavfi', '-i', f'sine=frequency=330:duration={seconds}',
         '-ar', str(SR), '-ac', '1', '-c:a', 'libmp3lame', '-b:a', '48k', str(path)],
        check=True,
    )
    return path


def _seconds(path: Path) -> float:
    shown = subprocess.run(
        [FFPROBE, '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    return float(shown.strip())


@needs_ffmpeg
def test_a_long_line_is_sped_up_to_its_cue_and_never_cut_to_it(tmp_path):
    clip = _tone(tmp_path / 'long.mp3', 3.0)

    report = segment_tts.fit_clip_to_slot(str(clip), 2.0, ffmpeg=FFMPEG, ffprobe=FFPROBE)

    assert report['tempo'] == pytest.approx(segment_tts.MAX_FIT_TEMPO), 'as fast as speech stays natural, and no faster'
    assert _seconds(clip) == pytest.approx(3.0 / segment_tts.MAX_FIT_TEMPO, abs=0.15), 'the whole line is there, only faster — not the 2 s of its cue'
    assert report['fits'] is False, 'what does not fit is reported; it is never removed by cutting'


@needs_ffmpeg
def test_the_pause_before_the_next_line_pushes_it_back_and_never_cuts_the_line_before(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'find_media_tool', lambda name: name)
    long_line = _tone(tmp_path / 'a.mp3', 3.0)
    next_line = _tone(tmp_path / 'b.mp3', 1.0)
    spoken = _seconds(long_line)
    lines = [
        {'id': 'a', 'start': 0.0, 'end': 2.0, 'path': str(long_line), 'trimmed': True},
        {'id': 'b', 'start': 2.0, 'end': 3.0, 'path': str(next_line), 'trimmed': True},
    ]

    main._resolve_speech_overlaps(lines, 10.0)

    fitted = Path(lines[0]['path'])
    assert fitted.is_file() and lines[0]['source_path'] == str(long_line)
    assert _seconds(fitted) == pytest.approx(spoken / main._MAX_DUB_TEMPO, abs=0.1), 'sped up to the limit, all of it'
    assert lines[0]['speed'] == pytest.approx(main._MAX_DUB_TEMPO)
    assert lines[1]['start'] == pytest.approx(lines[0]['end'] + main.DUB_SPEECH_GAP), 'the next line waits for it'
    assert lines[1]['start'] >= 2.0, 'and never earlier than its own cue'
    assert lines[1]['path'] == str(next_line) and _seconds(next_line) == pytest.approx(1.0, abs=0.1), 'untouched'


def _recorded_export(tmp_path: Path, monkeypatch, lines: int) -> list[list[str]]:
    """Run an export of `lines` dubbed lines with no ffmpeg: returns every command it would have run."""
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda tool: tool)
    monkeypatch.setattr(main, '_probe_audio_duration', lambda ffprobe, path: 0.2)
    monkeypatch.setattr(main, '_is_readable_audio', lambda ffprobe, path: True)
    probe = subprocess.CompletedProcess([], 0, stdout=json.dumps({'format': {'duration': '3.0'}, 'streams': [
        {'codec_type': 'audio'}, {'codec_type': 'video', 'width': 160, 'height': 90}]}), stderr='')

    async def without_threads(function, *args, **kwargs):
        return probe if function is subprocess.run else function(*args, **kwargs)    # the one look at the film

    commands: list[list[str]] = []

    async def record(command: list[str]) -> None:
        commands.append(list(command))

    monkeypatch.setattr(main, 'run_in_threadpool', without_threads)
    monkeypatch.setattr(main, '_run_tool', record)
    media, clips = tmp_path / 'film.mp4', []
    media.write_bytes(b'x')
    for index in range(lines):
        clip = tmp_path / f'clip{index}.mp3'
        clip.write_bytes(b'x')
        clips.append(clip)
    pid = 'whole-clips'
    main.projects[pid] = {
        'id': pid, 'name': 'whole', 'mode': 'DUB', 'media_path': str(media), 'duration': '00:00:03',
        'target_language': 'English', 'status': 'Ready',
        'segments': [{'id': f's{index}', 'start': index * 1.0, 'end': index * 1.0 + 0.2, 'speaker': 'Speaker 1',
                      'text': 'x', 'translation': f'Line {index}.'} for index in range(lines)],
        'audio_segments': [{'id': f's{index}', 'start': index * 1.0, 'end': index * 1.0 + 0.2,
                            'source_start': index * 1.0, 'text': f'Line {index}.', 'character': 'Speaker 1',
                            'voice': 'edge:Male Voice A', 'path': str(clip), 'trimmed': True}
                           for index, clip in enumerate(clips)],
    }
    try:
        response = TestClient(main.app).post('/api/process/export', json={
            'project_id': pid, 'include_subtitles': False, 'export_mode': 'single',
            'deliver_to_folder': False, 'preserve_original_audio': False, 'platform_style': 'original',
        })
        assert response.status_code == 200, response.text
    finally:
        main.projects.pop(pid, None)
    return commands


def test_the_export_mixes_every_clip_whole(tmp_path, monkeypatch):
    """A line enters the mix as the whole file it is, moved to its moment. Nothing in the
    export trims, cuts or speeds up a clip; only the film's own end stops the soundtrack."""
    commands = _recorded_export(tmp_path, monkeypatch, lines=3)

    mixes = [command for command in commands if 'pcm_s16le' in command]
    film = [command for command in commands if command[-1].endswith('dubbed-video.mp4')]
    assert len(mixes) == 1 and len(film) == 1
    inputs = [command[position + 1] for command in mixes for position, item in enumerate(command) if item == '-i']
    assert sorted(inputs) == sorted(str(tmp_path / f'clip{index}.mp3') for index in range(3)), 'each line as a whole file'
    for command in commands:
        graph = ' '.join(item for item in command if '=' in item)
        assert 'atrim' not in graph and 'silenceremove' not in graph and 'atempo' not in graph
        for position, item in enumerate(command):
            if item == '-i':
                assert command[position - 1] not in ('-ss', '-t', '-to'), 'an input is never seeked into or cut short'
    assert ' '.join(mixes[0]).count('adelay=') == 3, 'each line only waits for its moment'
    assert film[0].count('-t') == 1 and film[0][film[0].index('-t') + 1] == '3.000', 'the film stops at its own end'


# --- Audio trimmed by the old rule is never served again --------------------------------

def test_the_paid_clip_cache_keys_depend_on_the_trimming_rule():
    args = ('openai', 'gpt-4o-mini-tts', 'alloy', 'Hello.', None, 1.0)

    key = tts_service.cache_key(*args)
    older = tts_service._superseded_cache_keys(*args)

    assert older == [hashlib.sha256('|'.join(args[:4] + ('', '1.00')).encode('utf-8')).hexdigest()], 'the key as it was'
    assert key not in older, 'so a clip trimmed by the old rule is never matched'


def test_storing_a_clip_again_removes_the_copy_trimmed_by_the_older_rule(tmp_path, monkeypatch):
    cache = tmp_path / 'openai'
    cache.mkdir()
    monkeypatch.setattr(tts_service, 'tts_cache_dir', lambda provider: cache)
    args = ('openai', 'gpt-4o-mini-tts', 'alloy', 'Hello.', None, 1.0)
    older = tts_service._superseded_cache_keys(*args)[0]
    (cache / f'{older}.mp3').write_bytes(b'old')
    clip = tmp_path / 'clip.mp3'
    clip.write_bytes(b'new')

    tts_service._store_cache('openai', tts_service.cache_key(*args), clip,
                             superseded=tts_service._superseded_cache_keys(*args))

    assert (cache / f'{tts_service.cache_key(*args)}.mp3').read_bytes() == b'new'
    assert not (cache / f'{older}.mp3').exists(), 'the over-trimmed copy is gone, not left to be found'


def test_an_edge_clip_record_says_which_rule_trimmed_it(monkeypatch, tmp_path):
    """The record is what the dub reads; a record from before the rule changed says nothing and is a miss."""
    monkeypatch.setattr(tts_service, 'tts_cache_dir', lambda provider: tmp_path / provider)
    (tmp_path / 'edge').mkdir()
    clips = [tmp_path / 'a.mp3']
    clips[0].write_bytes((b'\xff\xf3\x64\xc4' + b'\0' * 140) * 10)    # ten whole frames, longer than a syllable
    monkeypatch.setattr(tts_service, '_frames_without_ffprobe', lambda path: True)

    tts_service._edge_remember_run('stem', clips, [2.5])

    record = json.loads((tmp_path / 'edge' / 'stem.json').read_text(encoding='utf-8'))
    assert record == {'seconds': [2.5], 'trim': tts_service.TRIM_VERSION}
    assert tts_service._edge_saved_clips('stem', 1) is not None

    (tmp_path / 'edge' / 'stem.json').write_text('{"seconds": [2.5]}', encoding='utf-8')
    assert tts_service._edge_saved_clips('stem', 1) is None, 'trimmed by an older rule: asked for again'
