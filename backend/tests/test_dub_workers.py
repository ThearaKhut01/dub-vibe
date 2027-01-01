"""How a dub runs: a few lines at a time, same-speaker runs in one request, cancel, saves, progress.

The voice service is replaced by a recorder, so these describe what the dub asks
of it and what it writes down — never the network.
"""
from __future__ import annotations

import asyncio
import random
from pathlib import Path

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from backend.app import main, segment_tts, tts_service
from backend.app.models import ProcessingRequest
from backend.app.providers import SpeechRateLimitedError, UnspeakableTextError, _text_speakable


class _Voice:
    """Stands in for the voice service and records every request the dub makes."""

    def __init__(self) -> None:
        self.requests: list[list[str]] = []    # the lines of each request, in order
        self.in_flight = 0
        self.peak = 0
        self.delay = 0.0
        self.fail_from: int | None = None      # requests from this number on are refused
        self.on_request = None

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(tts_service, 'synthesize_line_async', self.line)
        monkeypatch.setattr(tts_service, 'synthesize_group_async', self.group)

    async def line(self, text: str, out_path: str, **kwargs) -> dict:
        if not _text_speakable(text, kwargs['language_name']):
            self.requests.append([text])
            raise UnspeakableTextError(f'no characters a {kwargs["language_name"]} voice can pronounce')
        return (await self._speak([text], [out_path], kwargs))[0]

    async def group(self, lines: list[str], out_paths: list[str], **kwargs) -> list[dict]:
        return await self._speak(lines, out_paths, kwargs)

    async def _speak(self, texts: list[str], out_paths: list[str], kwargs: dict) -> list[dict]:
        self.requests.append(list(texts))
        number = len(self.requests)    # this request's own number: others start while it runs
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            if self.delay:
                await asyncio.sleep(self.delay * (0.5 + random.random()))
            if self.on_request is not None:
                await self.on_request(kwargs, number)
            if self.fail_from is not None and number >= self.fail_from:
                raise SpeechRateLimitedError(
                    'Microsoft\'s Edge TTS service is not accepting requests. Resume with the same voice.')
            for out_path in out_paths:
                Path(out_path).write_bytes(b'mp3')
            return [{'provider': 'edge', 'voice': kwargs['voice_pref'], 'path': out_path, 'cached': False,
                     'trimmed': True, 'clip_seconds': 1.0} for out_path in out_paths]
        finally:
            self.in_flight -= 1


def _install(pid: str, lines: list[tuple[float, float, str, str]]) -> None:
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:10:00',
        'target_language': 'Khmer',
        'segments': [
            {'id': f's{index + 1}', 'start': start, 'end': end, 'speaker': speaker, 'text': 'x',
             'translation': text}
            for index, (start, end, speaker, text) in enumerate(lines)
        ],
        'audio_segments': [],
    }


def _spread(count: int, step: float = 1.0) -> list[tuple[float, float, str, str]]:
    """Lines with a real pause between each: never merged."""
    return [(index * step, index * step + step * 0.5, 'Speaker 1', f'Line {index}.') for index in range(count)]


def _run(pid: str, **options) -> dict:
    request = ProcessingRequest(project_id=pid, target_language='Khmer', tts_provider='edge',
                                voice='Male Voice A', acting=False, **options)
    return asyncio.run(main.process_tts(request))


@pytest.fixture
def dub(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)
    # The fitter looks the tools up itself; without this it finds the real ffmpeg
    # and tries to compress the fake clips, one failed process per line.
    monkeypatch.setattr(segment_tts, '_media_tool', lambda name: None)
    voice = _Voice()
    voice.install(monkeypatch)
    return voice


def test_consecutive_lines_of_one_speaker_go_out_as_one_request_when_opted_in(dub):
    _install('merge', [(0, 1, 'Speaker 1', 'First.'), (1, 2, 'Speaker 1', 'Second.'),
                       (2, 4, 'Speaker 2', 'Reply.'), (4.5, 5, 'Speaker 1', 'Later.')])

    result = _run('merge', merge_lines=True)['result']

    assert dub.requests == [['First.', 'Second.'], ['Reply.'], ['Later.']]
    # One clip per line again, in timeline order, each attributed to its speaker.
    assert [entry['id'] for entry in result['segments']] == ['s1', 's2', 's3', 's4']
    assert [entry['character'] for entry in result['segments']] == ['Speaker 1', 'Speaker 1', 'Speaker 2', 'Speaker 1']
    assert [entry['start'] for entry in result['segments']] == [0, 1, 2, 4.5]
    assert all(entry['voice'] == 'edge:Male Voice A' and entry['trimmed'] is True for entry in result['segments'])


def _unbatched(segments, voice_of, **kwargs):
    return [[index] for index in range(len(segments))]


def test_lines_are_spoken_one_by_one_by_default(dub):
    _install('no-merge', [(0, 1, 'Speaker 1', 'First.'), (1, 2, 'Speaker 1', 'Second.')])

    body = _run('no-merge')

    assert dub.requests == [['First.', 'Second.']]
    assert [(entry['id'], entry['start'], entry['end']) for entry in body['result']['segments']] == [
        ('s1', 0, 1), ('s2', 1, 2),
    ]


def test_a_line_with_nothing_speakable_is_never_merged_and_is_still_reported(dub):
    # Each line ends its sentence (the Khmer `។` / the Chinese `。`), so the sentence
    # merger leaves them as four separate lines for this test to speak one by one.
    _install('unspeakable', [(0, 1, 'Speaker 1', 'សួស្តី។'), (1, 2, 'Speaker 1', '千年前。'),
                             (2, 3, 'Speaker 1', 'អរគុណ។'), (3, 4, 'Speaker 1', 'សូមអរគុណ។')])

    with pytest.raises(HTTPException) as caught:
        _run('unspeakable', merge_lines=True)

    assert caught.value.status_code == 422
    assert 'line 2' in caught.value.detail and '3 finished line(s) are kept' in caught.value.detail
    # The bad line is on its own, and so is the line after it: nothing joins it.
    assert dub.requests == [['សួស្តី។'], ['千年前。'], ['អរគុណ។', 'សូមអរគុណ។']]
    assert [entry['id'] for entry in main.projects['unspeakable']['audio_segments']] == ['s1', 's3', 's4']


def test_at_most_three_lines_are_in_flight_at_once(dub):
    _install('pool', _spread(40))
    dub.delay = 0.02

    _run('pool')

    assert main.TTS_CONCURRENCY == 3
    assert 2 <= dub.peak <= 3, 'several at once, but no more than the pool allows'


def test_lines_finishing_out_of_order_are_kept_in_timeline_order(dub):
    _install('order', _spread(30))
    dub.delay = 0.02

    result = _run('order')['result']

    expected = [f's{index + 1}' for index in range(30)]
    assert [entry['id'] for entry in result['segments']] == expected
    assert [entry['id'] for entry in main.projects['order']['audio_segments']] == expected


def test_the_project_file_is_rewritten_every_fifty_lines(dub, monkeypatch):
    monkeypatch.setattr(main, 'TTS_SAVE_MIN_INTERVAL', 0.0)
    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)
    saved: list[int] = []
    real_persist = main.persist_project

    def counting_persist(project_id: str) -> None:
        saved.append(len(main.projects[project_id].get('audio_segments', [])))
        real_persist(project_id)

    monkeypatch.setattr(main, 'persist_project', counting_persist)
    _install('saves', _spread(120))

    _run('saves')

    # Twice while the dub ran — not once per ten lines — and never before fifty
    # lines were waiting. (A count is read when its write lands, which can be a
    # few lines after it was queued.) Then the final state, twice: written, then
    # marked ready.
    mid_run = saved[1:-2]
    assert len(mid_run) == 2 and all(50 <= count <= 100 for count in mid_run)
    assert saved[0] == 0 and saved[-2:] == [120, 120]


def test_and_never_more_often_than_every_few_seconds(dub, monkeypatch):
    saved: list[int] = []
    real_persist = main.persist_project

    def counting_persist(project_id: str) -> None:
        saved.append(len(main.projects[project_id].get('audio_segments', [])))
        real_persist(project_id)

    monkeypatch.setattr(main, 'persist_project', counting_persist)
    _install('quick', _spread(120))    # spoken in well under the minimum interval

    _run('quick')

    assert saved == [0, 120, 120], 'nothing is written in between, however quickly the lines arrive'


def test_cancelling_keeps_the_lines_already_spoken_and_requests_no_more(dub, monkeypatch):
    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)
    _install('cancel', _spread(30))
    dub.delay = 0.01

    async def cancel_once_six_are_requested(kwargs, number: int) -> None:
        if number == 6:
            main._tts_cancelled.add('cancel')

    dub.on_request = cancel_once_six_are_requested

    body = _run('cancel')

    assert body['cancelled'] is True
    assert body['result']['cancelled'] is True, 'also inside the result, where the UI reads a transcription\'s'
    kept = [entry['id'] for entry in body['result']['segments']]
    assert kept == sorted(kept, key=lambda sid: int(sid[1:]))
    assert 3 <= len(kept) <= 13 and len(dub.requests) < 16, 'the lines in flight finish; nothing new starts'
    assert [entry['id'] for entry in main.projects['cancel']['audio_segments']] == kept
    assert main.projects['cancel']['status'] == 'Ready'
    assert 'cancel' not in main._tts_cancelled, 'the next dub does not start cancelled'


def test_the_cancel_route_asks_the_running_dub_to_stop():
    client = TestClient(main.app)
    try:
        response = client.post('/api/process/tts/cancel', json={'project_id': 'running-dub'})
        assert response.status_code == 200
        assert response.json() == {'status': 'cancelling', 'project_id': 'running-dub'}
        assert 'running-dub' in main._tts_cancelled
    finally:
        main._tts_cancelled.discard('running-dub')


def test_a_rate_limit_stops_the_dub_and_saves_what_is_done(dub, monkeypatch):
    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)
    _install('limited', _spread(200))
    dub.fail_from = 12
    dub.delay = 0.005    # real requests await the network; the fake must yield too

    with pytest.raises(HTTPException) as caught:
        _run('limited', smart_wait_on_rate_limit=False)

    assert caught.value.status_code == 502
    assert 'line(s) are saved' in caught.value.detail and 'same voice' in caught.value.detail
    # The lines already in flight when the refusal came are the last ones asked for.
    assert len(dub.requests) <= 20, 'nothing is requested once the service has refused'
    kept = main.projects['limited']['audio_segments']
    assert 9 <= len(kept) <= 11 and f'{len(kept)} of 200' in caught.value.detail
    assert main.projects['limited']['status'] == 'Ready'


def test_smart_wait_pauses_and_auto_resumes_until_all_lines_done(dub, monkeypatch):
    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)
    monkeypatch.setattr(main, 'TTS_SMART_WAIT_SCHEDULE', (0.02, 0.03))
    monkeypatch.setattr(main, 'TTS_SMART_WAIT_TICK_SECONDS', 0.01)
    frames: list[tuple[str, dict]] = []

    async def record(project_id, stage, progress, message, engine=None, **fields) -> None:
        frames.append((message, fields))

    monkeypatch.setattr(main, 'emit_progress', record)
    _install('smart-wait', _spread(6))

    async def transient_403(_kwargs, number: int) -> None:
        if number in (2, 3):
            raise SpeechRateLimitedError('HTTP 403, request refused. Pause for a minute.')

    dub.on_request = transient_403
    result = _run('smart-wait')['result']

    assert len(result['segments']) == 6, 'smart waiting must finish every line instead of failing'
    assert any('smart waiting' in msg and 'HTTP 403' in msg for msg, _ in frames)
    assert any('recovered' in msg for msg, _ in frames)


def test_edge_warp_starts_parallel_and_gate_recovers_after_retries(dub, monkeypatch):
    from backend.app import edge_warp

    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)

    class _Connector:
        def __init__(self):
            self.closed = False

        async def close(self):
            self.closed = True

    monkeypatch.setattr(edge_warp, 'proxy_port_open', lambda proxy, timeout=1.5: True)
    monkeypatch.setattr(edge_warp, 'make_connector', lambda proxy, limit: _Connector())
    _install('warp-recover', _spread(30))
    dub.delay = 0.02
    late_in_flight: list[int] = []

    async def transient_blips(kwargs, number: int) -> None:
        if number <= 4:
            kwargs['on_rate_limited'](1.0)
            await asyncio.sleep(0)
            kwargs['on_rate_limited'](0.0)
        if number > 10:
            late_in_flight.append(dub.in_flight)

    dub.on_request = transient_blips
    request = ProcessingRequest(
        project_id='warp-recover', target_language='Khmer', tts_provider='edge_warp',
        voice='Male Voice A', acting=False,
    )
    body = asyncio.run(main.process_tts(request))

    assert len(body['result']['segments']) == 30
    assert dub.peak >= 3, 'edge_warp starts with several lines in flight'
    assert late_in_flight and max(late_in_flight) >= 2, (
        'the gate must ramp back up instead of staying pinned at 1 after a retry'
    )


def test_progress_carries_line_counts_and_shows_a_pause_and_its_end(dub, monkeypatch):
    monkeypatch.setattr(segment_tts, 'smart_edge_groups', _unbatched)
    frames: list[tuple[str, int, dict]] = []

    async def record(project_id, stage, progress, message, engine=None, **fields) -> None:
        frames.append((message, progress, fields))

    monkeypatch.setattr(main, 'emit_progress', record)
    _install('progress', _spread(10))
    dub.delay = 0.005

    async def pause_then_resume(kwargs, number: int) -> None:
        if number == 2:
            kwargs['on_rate_limited'](4.0)
            await asyncio.sleep(0)
            kwargs['on_rate_limited'](0.0)
            await asyncio.sleep(0)

    dub.on_request = pause_then_resume

    _run('progress')

    limited = [index for index, (_message, _progress, fields) in enumerate(frames) if fields.get('rate_limited') is True]
    resumed = [index for index, (_message, _progress, fields) in enumerate(frames) if fields.get('rate_limited') is False]
    answering_again = [index for index, (message, _progress, _fields) in enumerate(frames) if 'answering again' in message]
    assert limited, 'the pause was reported while it lasted'
    assert 'resuming in 4 s' in frames[limited[0]][0]
    assert answering_again and answering_again[0] > limited[0]
    assert max(limited) < max(resumed)
    counts = [fields for message, _progress, fields in frames if message.startswith('Fitting')]
    assert counts == [{'completed_segments': 10, 'total_segments': 10, 'cached_segments': 0, 'rate_limited': False}]


def test_a_second_run_reuses_every_finished_line(dub, monkeypatch):
    frames: list[tuple[str, int, dict]] = []

    async def record(project_id, stage, progress, message, engine=None, **fields) -> None:
        frames.append((message, progress, fields))

    monkeypatch.setattr(main, 'emit_progress', record)
    _install('resume', _spread(10))
    _run('resume')
    requested = len(dub.requests)

    body = _run('resume')

    assert len(dub.requests) == requested, 'not one line was asked for again'
    assert [entry['id'] for entry in body['result']['segments']] == [f's{index + 1}' for index in range(10)]
    counts = [fields for message, _progress, fields in frames if message.startswith('Fitting')]
    assert counts[-1]['completed_segments'] == 10 and counts[-1]['cached_segments'] == 10


def test_a_reused_line_keeps_saying_it_was_trimmed(dub):
    """Otherwise the export would trim and encode the clip a second time."""
    _install('kept', _spread(4))

    _run('kept')
    body = _run('kept')

    assert sum(len(request) for request in dub.requests) == 4, 'nothing is asked for again'
    assert all(entry.get('trimmed') is True and entry.get('trim_version') == tts_service.TRIM_VERSION
               for entry in body['result']['segments'])


def test_lines_trimmed_by_an_older_rule_are_spoken_again(dub):
    """A clip trimmed before the rule kept the end of the word has lost that ending. It cannot
    be put back, so a new run asks for those lines again — once, like any other."""
    _install('again', _spread(6))
    _run('again')
    spoken = sum(len(request) for request in dub.requests)
    for entry in main.projects['again']['audio_segments']:
        entry.pop('trim_version')    # as a project dubbed before the rule changed is stored

    body = _run('again')

    assert sum(len(request) for request in dub.requests) == spoken + 6, 'every line again'
    assert all(entry['trim_version'] == tts_service.TRIM_VERSION for entry in body['result']['segments'])
    _run('again')
    assert sum(len(request) for request in dub.requests) == spoken + 6, 'and never again after that'


def test_a_line_without_any_trimming_marker_is_not_assumed_intact(dub):
    """An earlier version dropped the marker when it reused a line, so a line without one may
    well point at an over-trimmed clip. It is spoken again rather than trusted."""
    _install('markerless', _spread(4))
    _run('markerless')
    spoken = sum(len(request) for request in dub.requests)
    for entry in main.projects['markerless']['audio_segments']:
        entry.pop('trimmed')
        entry.pop('trim_version')

    _run('markerless')

    assert sum(len(request) for request in dub.requests) == spoken + 4


# --- Which lines may be spoken together ------------------------------------------------

def _line(start: float, end: float, speaker: str = 'Speaker 1', text: str = 'line') -> dict:
    return {'start': start, 'end': end, 'speaker': speaker, 'translation': text}


def test_lines_join_only_within_one_speaker_and_voice_and_without_a_real_pause():
    segments = [
        _line(0, 1.0), _line(1.2, 2.0),            # 0.2 s apart: together
        _line(2.3, 3.0),                           # 0.3 s after the previous one: a real pause
        _line(3.0, 4.0, speaker='Speaker 2'),      # another speaker
        _line(4.0, 5.0, speaker='Speaker 2'),      # back to back with the speaker before it
    ]
    assert segment_tts.group_lines_for_tts(segments, lambda index: 'Male Voice A') == [[0, 1], [2], [3, 4]]


def test_lines_of_one_speaker_in_two_voices_stay_apart():
    segments = [_line(0, 1.0), _line(1.0, 2.0)]
    voices = ['Female Voice B', 'Male Voice A']
    assert segment_tts.group_lines_for_tts(segments, lambda index: voices[index]) == [[0], [1]]


def test_a_run_stays_within_the_character_limit():
    segments = [_line(0, 1.0, text='a' * 100), _line(1.0, 2.0, text='b' * 100), _line(2.0, 3.0, text='c' * 100)]
    # 100 + 1 + 100 = 201 characters fit; the third line would make it 302.
    assert segment_tts.group_lines_for_tts(segments, lambda index: 'v') == [[0, 1], [2]]


def test_a_line_ruled_out_stays_alone_and_so_does_the_line_after_it():
    segments = [_line(0, 1.0), _line(1.0, 2.0), _line(2.0, 3.0), _line(3.0, 4.0)]
    groups = segment_tts.group_lines_for_tts(segments, lambda index: 'v', can_merge=lambda index: index != 1)
    assert groups == [[0], [1], [2, 3]]
