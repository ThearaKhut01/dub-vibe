"""One sentence, one timeline block.

Whisper cuts speech where the voice activity pauses, not where the sentence ends, so a
4.5 s line "...giving him an" and its 1.8 s tail "ominous aura." arrive as two segments
0.02 s apart. Kept apart they are translated separately, the tail is spoken as an
isolated sentence with its own speed fit, and diarization mislabels it — the dub stutters
at the seam. The same happens to a Khmer `។` tail (0.00 s gap, and a different speaker
because the clip is too short to label).

These tests hold the rule that rejoins them: stop at terminal punctuation, merge forward
across a small gap while the line is unfinished, and let a short tail join even when its
speaker disagrees.
"""
from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.app import chunking, main, segment_tts, tts_service
from backend.app.models import ProcessingRequest


def _segment(index: int, start: float, end: float, text: str, *, speaker: str = 'Speaker 1',
             translation: str | None = None, **extra: Any) -> dict[str, Any]:
    segment = {'id': f'seg_{index}', 'start': start, 'end': end, 'speaker': speaker, 'text': text}
    if translation is not None:
        segment['translation'] = translation
    segment.update(extra)
    return segment


# --- the rule itself ---------------------------------------------------------

def test_an_english_sentence_split_in_two_is_rejoined():
    """The reported case: 4.5 s + 1.8 s, 0.02 s apart, one 6.32 s sentence."""
    segments = [
        _segment(1, 114.70, 119.20,
                 'His complexion is somewhat paler, and even his pupils have turned red, giving him an'),
        _segment(2, 119.22, 121.02, 'ominous aura.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 1
    assert merged[0]['start'] == 114.70
    assert merged[0]['end'] == 121.02
    assert round(merged[0]['end'] - merged[0]['start'], 2) == 6.32
    assert merged[0]['text'].endswith('giving him an ominous aura.')
    assert '  ' not in merged[0]['text'], 'joined with a single space'


def test_a_khmer_sentence_split_in_two_is_rejoined_without_a_space():
    """The reported case: the tail is 1.16 s with a 0.00 s gap and a diarization mismatch."""
    segments = [
        _segment(1, 283.18, 287.46,
                 'គាត់ស្ថិតក្នុងវ័យកំពូល មានពុកចង្ការខ្មៅ និងមានទម្រង់មុខ', speaker='Speaker 1'),
        _segment(2, 287.46, 288.62, 'មុតស្រួច។', speaker='Speaker 2'),
        # A complete sentence follows at the very same 0.00 s gap: it must stay separate.
        _segment(3, 288.62, 292.90,
                 'ទាំងអស់នេះបង្កើតបានជារូបភាពនៃអតីតអធិរាជនាគដ៏មានអំណាចពិតប្រាកដ។'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 2
    first, second = merged
    assert first['start'] == 283.18 and first['end'] == 288.62
    assert round(first['end'] - first['start'], 2) == 5.44
    assert first['text'] == 'គាត់ស្ថិតក្នុងវ័យកំពូល មានពុកចង្ការខ្មៅ និងមានទម្រង់មុខមុតស្រួច។'
    assert ' ។' not in first['text'], 'no space before the Khmer full stop'
    # The sentence is spoken in the voice it started in, not the tail's mislabel.
    assert first['speaker'] == 'Speaker 1'
    assert second['text'].endswith('។') and second['start'] == 288.62


def test_terminal_punctuation_stops_the_merge_even_at_a_zero_gap():
    segments = [
        _segment(1, 0.0, 2.0, 'He turned away.'),
        _segment(2, 2.0, 4.0, 'Nobody spoke.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert [segment['text'] for segment in merged] == ['He turned away.', 'Nobody spoke.']


def test_a_closing_quote_after_the_stop_still_counts_as_the_end():
    assert chunking.ends_sentence('"I never said that."') is True
    assert chunking.ends_sentence('(He left.)') is True
    assert chunking.ends_sentence('…') is True
    assert chunking.ends_sentence('giving him an') is False
    assert chunking.ends_sentence('') is False


def test_the_translation_decides_when_there_is_one():
    """A finished English source line is still unfinished Khmer: the dub follows the translation."""
    segments = [
        _segment(1, 0.0, 2.0, 'His complexion is pale, giving him an', translation='សម្បុរគាត់ស្លេក'),
        _segment(2, 2.0, 3.0, 'aura.', translation='ធ្វើឱ្យគាត់មើលទៅខ្លាំង។'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 1
    assert merged[0]['translation'] == 'សម្បុរគាត់ស្លេកធ្វើឱ្យគាត់មើលទៅខ្លាំង។'


def test_a_real_pause_keeps_two_lines_apart():
    segments = [
        _segment(1, 0.0, 2.0, 'giving him an'),
        _segment(2, 3.5, 5.0, 'ominous aura.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 2


def test_a_different_speaker_keeps_a_long_unfinished_line_apart():
    """The short-tail tolerance does not apply to a full-length line."""
    segments = [
        _segment(1, 0.0, 4.0, 'giving him an', speaker='Speaker 1'),
        _segment(2, 4.0, 8.0, 'ominous aura and more words here.', speaker='Speaker 2'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 2


def test_the_merged_line_stays_inside_the_character_limit():
    long_line = 'word ' * 62          # 310 characters, unfinished
    segments = [
        _segment(1, 0.0, 6.0, long_line.strip()),
        _segment(2, 6.0, 7.0, 'and more words.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 2, 'merging would exceed 320 characters'


def test_the_merged_line_stays_inside_the_duration_limit():
    segments = [
        _segment(1, 0.0, 9.0, 'giving him an'),
        _segment(2, 9.0, 16.0, 'ominous aura.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert len(merged) == 2, 'merging would span more than 15 seconds'


def test_a_chain_of_fragments_is_rejoined_until_the_sentence_ends():
    segments = [
        _segment(1, 0.0, 2.0, 'He walked into'),
        _segment(2, 2.0, 4.0, 'the room and'),
        _segment(3, 4.0, 6.0, 'closed the door.'),
        _segment(4, 6.0, 8.0, 'Then he sat.'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert [segment['text'] for segment in merged] == [
        'He walked into the room and closed the door.', 'Then he sat.',
    ]
    assert merged[0]['start'] == 0.0 and merged[0]['end'] == 6.0


def test_stale_audio_on_the_merged_block_is_cleared():
    segments = [
        _segment(1, 0.0, 2.0, 'giving him an', path='half.mp3', fit={'fits': False}),
        _segment(2, 2.0, 3.0, 'ominous aura.', voice='Male Voice A', gender='Male'),
    ]

    merged = chunking.merge_split_sentences(segments)

    assert 'path' not in merged[0] and 'fit' not in merged[0]
    # A value only the tail carried is inherited rather than lost.
    assert merged[0]['voice'] == 'Male Voice A' and merged[0]['gender'] == 'Male'


def test_the_input_segments_are_not_modified():
    segments = [_segment(1, 0.0, 2.0, 'giving him an'), _segment(2, 2.0, 3.0, 'ominous aura.')]

    chunking.merge_split_sentences(segments)

    assert len(segments) == 2
    assert segments[0]['text'] == 'giving him an'


# --- the one-click endpoint --------------------------------------------------

def _install_project(pid: str, segments: list[dict[str, Any]],
                     audio: list[dict[str, Any]] | None = None) -> None:
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:10:00',
        'target_language': 'Khmer', 'segments': segments, 'audio_segments': audio or [],
    }


def test_the_endpoint_merges_a_project_already_on_disk():
    pid = 'merge-sentences-endpoint'
    first = 'គាត់ស្ថិតក្នុងវ័យកំពូល និងមានទម្រង់មុខ'
    tail = 'មុតស្រួច។'
    last = 'ទាំងអស់នេះបង្កើតបានជារូបភាព។'
    _install_project(pid, [
        _segment(1, 283.18, 287.46, first, translation=first),
        _segment(2, 287.46, 288.62, tail, speaker='Speaker 2', translation=tail),
        _segment(3, 288.62, 292.90, last, translation=last),
    ], audio=[
        # A clip cut for the half-sentence must not be reused for the whole one.
        {'id': 'seg_1', 'start': 283.18, 'end': 287.46, 'text': first,
         'path': 'half.mp3', 'voice': 'edge:Male Voice A'},
        {'id': 'seg_3', 'start': 288.62, 'end': 292.90, 'text': last,
         'path': 'keep.mp3', 'voice': 'edge:Male Voice A'},
    ])
    try:
        response = TestClient(main.app).post(f'/api/projects/{pid}/segments/merge-sentences')
        assert response.status_code == 200, response.text
        body = response.json()
        assert body['merged'] == 1
        assert len(body['segments']) == 2
        assert body['segments'][0]['end'] == 288.62
        assert [clip['id'] for clip in main.projects[pid]['audio_segments']] == ['seg_3']

        # Nothing left to rejoin: the second click is a no-op, not an error.
        again = TestClient(main.app).post(f'/api/projects/{pid}/segments/merge-sentences')
        assert again.status_code == 200 and again.json()['merged'] == 0
    finally:
        main.projects.pop(pid, None)


def test_the_endpoint_refuses_a_project_without_a_transcript():
    pid = 'nothing-to-merge'
    _install_project(pid, [])
    try:
        response = TestClient(main.app).post(f'/api/projects/{pid}/segments/merge-sentences')
        assert response.status_code == 409
    finally:
        main.projects.pop(pid, None)


# --- wired into transcription and dubbing ------------------------------------

class _SplitWhisper:
    """Whisper as it behaves on the reported line: one sentence, two segments."""

    def __init__(self, *args, **kwargs) -> None:
        pass

    def transcribe(self, file_path, progress_callback=None, should_cancel=None,
                   language=None, beam_size=5, word_timestamps=False):
        return {
            'provider': 'Faster-Whisper', 'model': 'fake', 'language': 'en',
            'segments': [
                {'id': 'seg_1', 'start': 114.70, 'end': 119.20, 'speaker': 'Speaker 1',
                 'text': 'His complexion is somewhat paler, giving him an'},
                {'id': 'seg_2', 'start': 119.22, 'end': 121.02, 'speaker': 'Speaker 1',
                 'text': 'ominous aura.'},
            ],
            'source_file': file_path, 'cancelled': False, 'status': 'ok',
        }


@pytest.fixture
def transcribe_env(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'FasterWhisperProvider', _SplitWhisper)
    monkeypatch.setattr(main.model_manager, 'selected_model_id', lambda: 'fake-model')
    monkeypatch.setattr(main.model_manager, 'ensure_selected_ready', lambda cb: ('fake-model', 'cpu'))
    media = tmp_path / 'movie.mp4'
    media.write_bytes(b'fake')

    # These tests focus on sentence merging; skip the mandatory Demucs pass.
    async def _no_separation(project_id: str, project: dict) -> None:
        return None

    monkeypatch.setattr(main, '_ensure_audio_separation', _no_separation)
    return media


def test_transcription_keeps_raw_segments_by_default(transcribe_env):
    pid = 'transcribe-default-raw'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(transcribe_env),
        'duration': '00:04:00', 'target_language': 'Khmer',
        'segments': [], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/transcribe', json={'project_id': pid})
        assert response.status_code == 200, response.text
        result = response.json()['result']
        assert result['merged_lines'] == 0
        assert len(result['segments']) == 2
        assert (result['segments'][0]['start'], result['segments'][0]['end']) == (114.70, 119.20)
        assert (result['segments'][1]['start'], result['segments'][1]['end']) == (119.22, 121.02)
        assert len(main.projects[pid]['segments']) == 2
    finally:
        main.projects.pop(pid, None)


def test_transcription_saves_the_rejoined_sentence_when_opted_in(transcribe_env):
    pid = 'transcribe-merges'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(transcribe_env),
        'duration': '00:04:00', 'target_language': 'Khmer',
        'segments': [], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post(
            '/api/process/transcribe', json={'project_id': pid, 'merge_sentences': True},
        )
        assert response.status_code == 200, response.text
        result = response.json()['result']
        assert len(result['segments']) == 1
        assert result['segments'][0]['start'] == 114.70
        assert result['segments'][0]['end'] == 121.02
        assert result['merged_lines'] == 1
        # The saved timeline — what translation and the editor read — is the rejoined one.
        assert len(main.projects[pid]['segments']) == 1
        assert main.projects[pid]['segments'][0]['text'].endswith('ominous aura.')
    finally:
        main.projects.pop(pid, None)


class _Recorder:
    """Records what the dub asks the voice service to say."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(tts_service, 'synthesize_line_async', self.line)
        monkeypatch.setattr(tts_service, 'synthesize_group_async', self.group)

    async def line(self, text: str, out_path: str, **kwargs) -> dict:
        self.requests.append([text])
        Path(out_path).write_bytes(b'mp3')
        return {'provider': 'edge', 'voice': kwargs['voice_pref'], 'path': out_path,
                'cached': False, 'trimmed': True, 'clip_seconds': 1.0}

    async def group(self, lines: list[str], out_paths: list[str], **kwargs) -> list[dict]:
        self.requests.append(list(lines))
        for out_path in out_paths:
            Path(out_path).write_bytes(b'mp3')
        return [{'provider': 'edge', 'voice': kwargs['voice_pref'], 'path': out_path,
                 'cached': False, 'trimmed': True, 'clip_seconds': 1.0} for out_path in out_paths]


@pytest.fixture
def dub_env(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)
    monkeypatch.setattr(segment_tts, '_media_tool', lambda name: None)
    recorder = _Recorder()
    recorder.install(monkeypatch)
    return recorder


def test_a_dub_leaves_lines_alone_by_default(dub_env):
    """By default, Dub batches Edge lines with SentenceBoundary slicing while keeping 1:1 timestamps."""
    pid = 'dub-default-no-merge'
    _install_project(pid, [
        _segment(1, 0.0, 4.5, 'x', translation='គាត់ស្ថិតក្នុងវ័យកំពូល'),
        _segment(2, 4.5, 5.66, 'x', translation='មុតស្រួច។'),
    ])
    try:
        body = asyncio.run(main.process_tts(ProcessingRequest(
            project_id=pid, target_language='Khmer', tts_provider='edge',
            voice='Male Voice A', acting=False,
        )))
        assert body['result']['merged_lines'] == 0
        assert dub_env.requests == [['គាត់ស្ថិតក្នុងវ័យកំពូល', 'មុតស្រួច។']]
        assert len(main.projects[pid]['segments']) == 2
        assert len(body['result']['segments']) == 2
        assert [(seg['start'], seg['end']) for seg in body['result']['segments']] == [(0.0, 4.5), (4.5, 5.66)]
    finally:
        main.projects.pop(pid, None)


def test_a_dub_rejoins_split_lines_when_opted_in(dub_env):
    """When merge_lines=True is passed, Dub rejoins half-sentences before speaking them."""
    pid = 'dub-merges'
    _install_project(pid, [
        _segment(1, 0.0, 4.5, 'x', translation='គាត់ស្ថិតក្នុងវ័យកំពូល និងមានទម្រង់មុខ'),
        _segment(2, 4.5, 5.66, 'x', translation='មុតស្រួច។', speaker='Speaker 2'),
    ])
    try:
        body = asyncio.run(main.process_tts(ProcessingRequest(
            project_id=pid, target_language='Khmer', tts_provider='edge',
            voice='Male Voice A', acting=False, merge_lines=True,
        )))
        assert body['result']['merged_lines'] == 1
        assert dub_env.requests == [['គាត់ស្ថិតក្នុងវ័យកំពូល និងមានទម្រង់មុខមុតស្រួច។']]
        # One timeline block, one clip, one speed fit — not a separate tail.
        assert len(main.projects[pid]['segments']) == 1
        assert len(body['result']['segments']) == 1
        assert body['result']['timeline'][0]['end'] == 5.66
    finally:
        main.projects.pop(pid, None)
