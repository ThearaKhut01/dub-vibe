"""Several lines in one voice request, cut back into one clip per line.

Edge reports when each word starts. The cut between two lines is placed half-way
in the pause between the last word of one line and the first word of the next, so
no clip ever ends or starts inside a word. The word timings below were recorded
from the live service (edge-tts 7.4.2, 2026-12) for exactly these lines.
"""
from __future__ import annotations

import asyncio
import shutil
import subprocess
import sys
import types
import unicodedata
from pathlib import Path

import pytest

from backend.app import providers

KHMER_LINES = ['សួស្តី អ្នកទាំងអស់', 'ថ្ងៃនេះយើងនឹងចែករំលែកអំពីភាពយន្ត']
KHMER_WORDS = [
    (1375000, 4875000, 'សួស្តី'),
    (7250000, 5750000, 'អ្នកទាំងអស់'),
    (21750000, 22500000, 'ថ្ងៃនេះយើងនឹងចែករំលែកអំពីភាពយន្ត'),
]
ENGLISH_LINES = ['Hello everyone, welcome back to the channel.', 'Today we are going to talk about movies.']
ENGLISH_WORDS = [
    (1000000, 3250000, 'Hello'), (4375000, 4875000, 'everyone'), (11875000, 3625000, 'welcome'),
    (15750000, 2500000, 'back'), (18500000, 875000, 'to'), (19625000, 1000000, 'the'),
    (20875000, 4500000, 'channel'), (34250000, 4250000, 'Today'), (38750000, 1500000, 'we'),
    (40500000, 1000000, 'are'), (41750000, 2125000, 'going'), (44000000, 625000, 'to'),
    (44875000, 2500000, 'talk'), (47500000, 2625000, 'about'), (50375000, 5250000, 'movies'),
]
CHINESE_LINES = ['大家好，欢迎回到频道。', '今天我们要聊一聊电影。']
CHINESE_WORDS = [
    (1000000, 2500000, '大家'), (3500000, 3000000, '好'), (9750000, 3750000, '欢迎'),
    (13625000, 2250000, '回到'), (16000000, 3875000, '频道'), (25625000, 7000000, '今天'),
    (33625000, 3875000, '我们'), (37625000, 750000, '要'), (38375000, 1000000, '聊'),
    (39500000, 750000, '一'), (40250000, 875000, '聊'), (41250000, 3750000, '电影'),
]
TICKS = 10_000_000


async def _no_sleep(_seconds: float) -> None:
    return None


@pytest.mark.parametrize('lines, words, expected', [
    (KHMER_LINES, KHMER_WORDS, [1.7375]),      # silence in the audio measured at 1.305-2.305 s
    (ENGLISH_LINES, ENGLISH_WORDS, [2.98125]),  # measured at 2.546-3.534 s
    (CHINESE_LINES, CHINESE_WORDS, [2.275]),    # measured at 1.960-2.756 s
], ids=['khmer', 'english', 'chinese'])
def test_the_cut_lands_in_the_pause_between_two_lines(lines, words, expected):
    assert providers._line_split_seconds(words, lines) == pytest.approx(expected)


def test_three_lines_give_two_cuts_in_order():
    lines = ENGLISH_LINES[:1] + ['Today we are going', 'to talk about movies.']
    # "going" ends at 4.3875 s and "to" starts at 4.4 s: the second cut is half-way between.
    assert providers._line_split_seconds(ENGLISH_WORDS, lines) == pytest.approx([2.98125, 4.39375])


def test_whitespace_and_unicode_composition_do_not_hide_a_word():
    spaced = ['Hello  everyone, welcome back to the channel.', 'Today we are going to talk about movies.']
    decomposed = [unicodedata.normalize('NFD', line) for line in spaced]
    assert providers._line_split_seconds(ENGLISH_WORDS, decomposed) == pytest.approx([2.98125])


def test_a_word_the_service_did_not_speak_is_refused():
    unknown = ENGLISH_WORDS + [(60_000_000, 500_000, 'goodbye')]
    assert providers._line_split_seconds(unknown, ENGLISH_LINES + ['Goodbye.']) is None


def test_a_line_the_service_skipped_is_refused():
    # The second line produced no word at all: the cut for it cannot be known.
    only_first_line = ENGLISH_WORDS[:7]
    assert providers._line_split_seconds(only_first_line, ENGLISH_LINES) is None


def test_a_word_running_across_two_lines_is_refused():
    assert providers._line_split_seconds([(1_000_000, 5_000_000, 'Hello everyone')], ['Hello', 'everyone']) is None
    # One event holding a whole phrase that was split over two subtitle lines.
    assert providers._line_split_seconds([(1_000_000, 9_000_000, 'Hello everyone')], ['Hello every', 'one']) is None


def test_an_empty_line_is_refused():
    assert providers._line_split_seconds(ENGLISH_WORDS, ENGLISH_LINES[:1] + ['']) is None


def _frame() -> bytes:
    """One MPEG-2 Layer III frame as Edge sends them: 48 kbps, 24 kHz, 144 bytes, 24 ms."""
    return b'\xff\xf3\x64\xc4' + b'\0' * 140


def _seconds(frame_count: int) -> float:
    return frame_count * 576 / 24000


def test_cuts_land_on_frame_boundaries():
    data = _frame() * 250    # 6.000 s
    pieces = providers._cut_mp3(data, [1.0, 3.5])
    # A cut goes right before the frame that is playing at the cut time.
    assert [len(piece) // 144 for piece in pieces] == [41, 104, 105]
    assert b''.join(pieces) == data, 'a cut must not lose or repeat a byte'
    assert all(piece.startswith(b'\xff\xf3') for piece in pieces)


def test_a_cut_inside_a_frame_takes_the_frame_that_plays_after_it():
    data = _frame() * 10
    # 0.030 s is 6 ms into frame 1 (0.024-0.048): the cut goes before frame 1.
    first, second = providers._cut_mp3(data, [_seconds(1) + 0.006])
    assert (len(first), len(second)) == (144, 9 * 144)


@pytest.mark.parametrize('data, cuts', [
    (_frame() * 10, [99.0]),               # the audio ends before the cut
    (b'ID3\x04\x00' + b'\0' * 300, [0.1]),  # not a bare frame sequence
    (_frame() * 10, [0.001, 0.002]),        # two cuts inside one frame
    (_frame() * 10 + b'\xff\xf3', [0.5]),   # a header the file ends inside
])
def test_an_audio_that_cannot_be_cut_where_needed_is_refused(data, cuts):
    assert providers._cut_mp3(data, cuts) is None


def _ffmpeg(name: str) -> str:
    return shutil.which(name) or ''


@pytest.mark.skipif(not _ffmpeg('ffmpeg') or not _ffmpeg('ffprobe'), reason='ffmpeg/ffprobe not on PATH')
def test_pieces_cut_from_a_real_mp3_are_each_a_readable_clip(tmp_path):
    whole = tmp_path / 'whole.mp3'
    # A bare constant-bitrate stream, the way Edge sends it: no ID3 tag, no Xing header.
    subprocess.run(
        [_ffmpeg('ffmpeg'), '-y', '-f', 'lavfi', '-i', 'sine=frequency=440:duration=3',
         '-ar', '24000', '-b:a', '48k', '-write_xing', '0', '-id3v2_version', '0', str(whole)],
        check=True, capture_output=True,
    )
    data = whole.read_bytes()
    assert data[0] == 0xFF and data[1] & 0xE0 == 0xE0, 'the fixture must be a bare frame stream'
    assert all(len(piece) % 144 == 0 for piece in providers._cut_mp3(data, [1.0, 2.0])), '144-byte frames'

    pieces = providers._cut_mp3(data, [1.0, 2.0])
    assert len(pieces) == 3
    for index, piece in enumerate(pieces):
        path = tmp_path / f'piece{index}.mp3'
        path.write_bytes(piece)
        probe = subprocess.run(
            [_ffmpeg('ffprobe'), '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(path)],
            check=True, capture_output=True, text=True,
        )
        assert abs(float(probe.stdout.strip()) - 1.0) < 0.1


def _replaying_edge(audio: bytes, words: list[tuple[int, int, str]]):
    """A fake edge_tts that replays recorded audio and word timings in the order the service sends them."""

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            self.voice = voice
            self.boundary = kwargs.get('boundary')

        async def stream(self):
            sent = 0
            for offset, duration, text in words:
                due = int(offset * 6000 / TICKS)    # 48 kbps: 6000 bytes to a second
                if self.boundary == 'WordBoundary':
                    yield {'type': 'WordBoundary', 'offset': offset, 'duration': duration, 'text': text}
                yield {'type': 'audio', 'data': audio[sent:due]}
                sent = due
            yield {'type': 'audio', 'data': audio[sent:]}

    return types.SimpleNamespace(Communicate=Communicate)


def _tone(seconds: float, tmp_path: Path) -> bytes:
    target = tmp_path / 'tone.mp3'
    subprocess.run(
        [_ffmpeg('ffmpeg'), '-y', '-f', 'lavfi', '-i', f'sine=frequency=440:duration={seconds}',
         '-ar', '24000', '-b:a', '48k', '-write_xing', '0', '-id3v2_version', '0', str(target)],
        check=True, capture_output=True,
    )
    return target.read_bytes()


@pytest.mark.skipif(not _ffmpeg('ffmpeg') or not _ffmpeg('ffprobe'), reason='ffmpeg/ffprobe not on PATH')
def test_lines_are_spoken_together_and_returned_as_one_clip_each(monkeypatch, tmp_path):
    audio = _tone(3.0, tmp_path)
    words = [(2_000_000, 4_000_000, 'Hello'), (6_500_000, 4_000_000, 'there'),
             (16_000_000, 4_000_000, 'Welcome'), (20_500_000, 4_000_000, 'back')]
    requested: list[str] = []
    module = _replaying_edge(audio, words)

    class Counting(module.Communicate):  # type: ignore[name-defined]
        def __init__(self, text, voice, **kwargs):
            super().__init__(text, voice, **kwargs)
            requested.append(text)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Counting))
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)

    outputs = [str(tmp_path / 'dub' / f'{index:04d}.mp3') for index in (1, 2)]
    results = asyncio.run(providers.EdgeTTSProvider().synthesize_lines(
        ['Hello there', 'Welcome back'], 'en-US-GuyNeural', outputs, 'English',
    ))

    assert requested == ['Hello there Welcome back'], 'both lines in ONE request'
    assert [result['output'] for result in results] == outputs
    assert all(result['status'] == 'ok' and result['voice'] == 'en-US-GuyNeural' for result in results)
    # The cut at 1.325 s: the pause between "there" (ends 1.05) and "Welcome" (starts 1.6).
    assert Path(outputs[0]).stat().st_size == 55 * 144
    assert not (tmp_path / 'dub' / '0001.group.mp3').exists(), 'the uncut audio is not left behind'


def test_a_voice_without_word_timings_is_only_ever_asked_for_one_line(monkeypatch, tmp_path):
    asked: list[str] = []
    monkeypatch.setitem(sys.modules, 'edge_tts', _replaying_edge(b'', []))
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)

    class Communicate(sys.modules['edge_tts'].Communicate):
        def __init__(self, text, voice, **kwargs):
            super().__init__(text, voice, **kwargs)
            asked.append(text)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))
    outputs = [str(tmp_path / 'a.mp3'), str(tmp_path / 'b.mp3')]

    assert asyncio.run(providers.EdgeTTSProvider().synthesize_lines(
        ['Hello there', 'Welcome back'], 'en-US-GuyNeural', outputs, 'English',
    )) is None
    assert len(asked) == 1
    # It cost one request to find out; the next run of lines is not asked for again.
    assert asyncio.run(providers.EdgeTTSProvider().synthesize_lines(
        ['Hello again', 'Welcome back'], 'en-US-GuyNeural', outputs, 'English',
    )) is None
    assert len(asked) == 1
    assert not Path(outputs[0]).exists()


def test_a_line_with_nothing_speakable_is_refused_before_any_request(monkeypatch, tmp_path):
    reached: list[str] = []

    class Communicate:
        def __init__(self, text, voice, **kwargs):
            reached.append(text)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))

    with pytest.raises(providers.UnspeakableTextError):
        asyncio.run(providers.EdgeTTSProvider().synthesize_lines(
            ['សួស្តី', '千年前'], 'km-KH-PisethNeural', [str(tmp_path / 'a.mp3'), str(tmp_path / 'b.mp3')], 'Khmer',
        ))
    assert reached == []
