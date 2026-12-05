"""The voice service between the dub and the engines: fallback rules and the clip cache.

A busy minute at Microsoft must cost a pause, not a change of voice: no blacklist,
no quiet move to another engine. And a line that was already spoken must never be
requested — or trimmed, or measured — twice.
"""
from __future__ import annotations

import asyncio
import json
import unicodedata
from pathlib import Path

import pytest

from backend.app import providers, tts_service, voxcpm_local
from backend.app.providers import SpeechRateLimitedError

FRAME = b'\xff\xf3\x64\xc4' + b'\0' * 140    # one Edge-format MP3 frame (48 kbps, 24 kHz)
# What a broken Windows voice used to leave behind: a valid header, no whole frame.
HEADER_ONLY = b'\xff\xfb\x90\x64' + b'\0' * 222


def _clip(frames: int = 10) -> bytes:
    return FRAME * frames


@pytest.fixture(autouse=True)
def _fresh():
    tts_service.reset_unavailable()
    yield
    tts_service.reset_unavailable()


def _only(monkeypatch: pytest.MonkeyPatch, *engines: str) -> None:
    monkeypatch.setattr(tts_service, 'candidate_providers', lambda pref, lang, profile: list(engines))


def _line(out_path, text: str = 'hello', voice: str = 'Male Voice A', **options):
    return tts_service.synthesize_line_async(
        text, str(out_path), provider_pref='edge', language_name='English', lang_code='en',
        voice_pref=voice, model_pref=None, speed=1.0, emotion='Neutral', intensity=70,
        character_profile=None, analysis={}, **options,
    )


def _group(out_paths, lines, **options):
    return tts_service.synthesize_group_async(
        lines, [str(path) for path in out_paths], provider_pref='edge', language_name='English',
        lang_code='en', voice_pref='Male Voice A', model_pref=None, speed=1.0, emotion='Auto',
        intensity=70, character_profile=None, analyses=[{} for _ in lines], **options,
    )


def _busy_edge(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    async def busy(self, text, voice, output_path, language, **kwargs):
        calls.append(text)
        raise SpeechRateLimitedError('Microsoft\'s Edge TTS service is not accepting requests')

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', busy)


def _offline_engine(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    def speak(self, text, voice, output_path, language, speed=1.0):
        calls.append(text)
        Path(output_path).write_bytes(_clip())
        return {'provider': 'voxcpm2', 'voice': voice, 'output': output_path, 'status': 'ok'}

    monkeypatch.setattr(voxcpm_local.VoxCPMProvider, 'synthesize', speak)


def test_a_rate_limited_line_is_reported_as_such_and_the_engine_is_not_blacklisted(monkeypatch, tmp_path):
    calls: list[str] = []
    _only(monkeypatch, 'edge')
    _busy_edge(monkeypatch, calls)

    for tag in ('a', 'b'):
        with pytest.raises(SpeechRateLimitedError, match='not accepting requests'):
            asyncio.run(_line(tmp_path / f'{tag}.mp3'))

    # The second line asked Edge again: a busy minute is not ten minutes of silence.
    assert calls == ['hello', 'hello']
    assert tts_service._unavailable_until == {}


def test_a_rate_limited_line_is_not_handed_to_another_engine(monkeypatch, tmp_path):
    """The voice of a film must not change halfway through because Edge was busy for a minute."""
    _only(monkeypatch, 'edge', 'voxcpm2')
    _busy_edge(monkeypatch, [])
    spoken_elsewhere: list[str] = []
    _offline_engine(monkeypatch, spoken_elsewhere)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    with pytest.raises(SpeechRateLimitedError):
        asyncio.run(_line(tmp_path / 'a.mp3'))

    assert spoken_elsewhere == []


def test_only_a_run_that_allows_fallback_moves_on_and_then_skips_the_busy_engine(monkeypatch, tmp_path):
    _only(monkeypatch, 'edge', 'voxcpm2')
    edge_calls: list[str] = []
    _busy_edge(monkeypatch, edge_calls)
    spoken_elsewhere: list[str] = []
    _offline_engine(monkeypatch, spoken_elsewhere)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    moved_on = asyncio.run(_line(tmp_path / 'a.mp3', allow_fallback=True))
    assert moved_on['provider'] == 'voxcpm2'
    assert spoken_elsewhere == ['hello']

    # The lines after it go straight to the other engine instead of waiting out the
    # same retries each time...
    second = asyncio.run(_line(tmp_path / 'b.mp3', allow_fallback=True))
    assert 'edge: skipped (rate-limited just now)' in second['attempts']
    assert edge_calls == ['hello']
    assert spoken_elsewhere == ['hello', 'hello']
    # ...and a run that did not agree to change voice still asks Edge itself.
    with pytest.raises(SpeechRateLimitedError):
        asyncio.run(_line(tmp_path / 'c.mp3'))
    assert edge_calls == ['hello', 'hello']
    assert tts_service._unavailable_until == {}


def test_an_engine_with_no_audio_for_a_language_still_steps_aside(monkeypatch, tmp_path):
    """That one is final for the language, so the next engine takes the line as before."""
    _only(monkeypatch, 'edge', 'voxcpm2')
    spoken_elsewhere: list[str] = []
    _offline_engine(monkeypatch, spoken_elsewhere)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    async def no_audio(self, text, voice, output_path, language, **kwargs):
        raise providers.SpeechUnavailableError('Edge TTS returned no audio for Klingon')

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', no_audio)

    result = asyncio.run(_line(tmp_path / 'a.mp3', text='qapla'))
    assert result['provider'] == 'voxcpm2'
    assert ('edge', 'en') in tts_service._unavailable_until


# --- The clip cache ----------------------------------------------------------------

def _answering_edge(monkeypatch: pytest.MonkeyPatch, requests: list) -> None:
    async def answer(self, text, voice, output_path, language, **kwargs):
        requests.append((text, voice))
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(_clip())

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', answer)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)


def test_a_line_is_requested_and_trimmed_once_then_served_from_the_saved_clip(monkeypatch, tmp_path):
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    trimmed: list[str] = []
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: trimmed.append(path) or 2.5)

    first = asyncio.run(_line(tmp_path / 'first.mp3'))
    assert (first['cached'], first['trimmed'], first['clip_seconds']) == (False, True, 2.5)
    assert (tmp_path / 'first.mp3').read_bytes() == _clip(), 'the trimmed clip replaced the raw one'

    second = asyncio.run(_line(tmp_path / 'second.mp3'))
    assert (second['cached'], second['trimmed'], second['clip_seconds']) == (True, True, 2.5)
    assert (tmp_path / 'second.mp3').read_bytes() == _clip()

    assert requests == [('hello', 'Male Voice A')], 'asked once'
    assert trimmed == [str(tmp_path / 'first.mp3')], 'trimmed once: the saved clip is already trimmed'


def test_the_saved_clip_is_keyed_by_voice_and_by_words(monkeypatch, tmp_path):
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    asyncio.run(_line(tmp_path / 'a.mp3'))
    asyncio.run(_line(tmp_path / 'b.mp3'))
    asyncio.run(_line(tmp_path / 'c.mp3', voice='Female Voice B'))
    asyncio.run(_line(tmp_path / 'd.mp3', text='goodbye'))

    assert requests == [('hello', 'Male Voice A'), ('hello', 'Female Voice B'), ('goodbye', 'Male Voice A')]


def test_whitespace_and_unicode_composition_do_not_cost_another_request(monkeypatch, tmp_path):
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)

    for index, text in enumerate(['hello  there', 'hello there', 'hello\n there', 'café', unicodedata.normalize('NFD', 'café')]):
        asyncio.run(_line(tmp_path / f'{index}.mp3', text=text))

    assert [text for text, _voice in requests] == ['hello  there', 'café']


def test_only_what_changes_the_sound_changes_the_name():
    same = tts_service.edge_clip_name('en-US-GuyNeural', 'Hello there')
    assert tts_service.edge_clip_name('en-US-GuyNeural', 'Hello  there') == same
    assert tts_service.edge_clip_name('en-US-GuyNeural', ' Hello there ', rate='+0%', pitch='+0Hz') == same
    assert tts_service.edge_clip_name('en-US-JennyNeural', 'Hello there') != same
    assert tts_service.edge_clip_name('en-US-GuyNeural', 'Hello there!') != same
    assert tts_service.edge_clip_name('en-US-GuyNeural', 'Hello there', rate='+10%') != same
    assert tts_service.edge_clip_name('en-US-GuyNeural', 'Hello there', pitch='+20Hz') != same
    assert len(same) == 64


@pytest.mark.parametrize('damage', ['truncated', 'header-only', 'record-missing', 'record-mismatch'])
def test_a_damaged_saved_clip_is_never_handed_out(monkeypatch, tmp_path, damage):
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 2.5)

    asyncio.run(_line(tmp_path / 'a.mp3'))
    saved = tts_service.tts_cache_dir('edge')
    clip = saved / f'{tts_service.edge_clip_name("en-US-GuyNeural", "hello")}.mp3'
    record = clip.with_suffix('.json')
    assert clip.is_file() and record.is_file()
    if damage == 'truncated':
        clip.write_bytes(_clip()[:200])
    elif damage == 'header-only':
        clip.write_bytes(HEADER_ONLY)
    elif damage == 'record-missing':
        record.unlink()
    else:
        record.write_text('{"seconds": [2.5, 1.0]}', encoding='utf-8')

    again = asyncio.run(_line(tmp_path / 'b.mp3'))

    assert again['cached'] is False, 'a damaged entry is a miss, never a silent line'
    assert len(requests) == 2


def test_a_clip_that_is_not_verifiably_audible_is_not_saved(monkeypatch, tmp_path):
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 2.5)
    # The engine "succeeded" but left a header-only file, as a broken voice does.
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)

    async def header_only(self, text, voice, output_path, language, **kwargs):
        requests.append(text)
        Path(output_path).write_bytes(HEADER_ONLY)

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', header_only)
    asyncio.run(_line(tmp_path / 'a.mp3'))

    assert list(tts_service.tts_cache_dir('edge').glob('*.mp3')) == []


def test_the_blocking_form_still_speaks_a_single_line(monkeypatch, tmp_path):
    """The editor's Generate button, previews and overlap fixes go through the blocking form."""
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 1.0)

    result = tts_service.synthesize_line(
        'hello', str(tmp_path / 'a.mp3'), provider_pref='edge', language_name='English', lang_code='en',
        voice_pref='Male Voice A', model_pref=None, speed=1.0, emotion='Neutral', intensity=70,
        character_profile=None, analysis={},
    )

    assert result['provider'] == 'edge' and result['voice'] == 'Male Voice A' and result['trimmed'] is True
    assert requests == [('hello', 'Male Voice A')]


# --- Several lines as one request ---------------------------------------------------

def _edge_taking_lines(monkeypatch: pytest.MonkeyPatch, runs: list, silent_second: bool = False) -> None:
    async def together(self, lines, voice, output_paths, language, **kwargs):
        runs.append(list(lines))
        for index, output_path in enumerate(output_paths):
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(_clip() if not (silent_second and index) else b'')

        return [{'provider': 'Edge TTS', 'voice': voice, 'text': line, 'output': output_path, 'status': 'ok'}
                for line, output_path in zip(lines, output_paths)]

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize_lines', together)


def _singles(monkeypatch: pytest.MonkeyPatch, calls: list) -> None:
    async def single(self, text, voice, output_path, language, **kwargs):
        calls.append(text)
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_bytes(_clip())

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', single)


def test_a_run_of_lines_is_requested_once_and_served_as_a_unit_afterwards(monkeypatch, tmp_path):
    runs: list = []
    _only(monkeypatch, 'edge')
    _edge_taking_lines(monkeypatch, runs)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 1.5)
    lines = ['Hello there', 'Welcome back']

    first = asyncio.run(_group([tmp_path / 'a' / '1.mp3', tmp_path / 'a' / '2.mp3'], lines))
    assert [(item['cached'], item['trimmed'], item['clip_seconds']) for item in first] == [(False, True, 1.5)] * 2

    second = asyncio.run(_group([tmp_path / 'b' / '1.mp3', tmp_path / 'b' / '2.mp3'], lines))
    assert [item['cached'] for item in second] == [True, True]
    assert (tmp_path / 'b' / '2.mp3').read_bytes() == _clip()

    assert runs == [lines], 'one request for both lines, in all'


def test_lines_that_cannot_be_cut_apart_are_spoken_one_by_one(monkeypatch, tmp_path):
    runs: list = []
    singles: list = []
    _only(monkeypatch, 'edge')
    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize_lines', lambda *args, **kwargs: _nothing())
    _singles(monkeypatch, singles)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 1.0)

    results = asyncio.run(_group([tmp_path / '1.mp3', tmp_path / '2.mp3'], ['Hello there', 'Welcome back']))

    assert singles == ['Hello there', 'Welcome back']
    assert [item['cached'] for item in results] == [False, False]
    assert runs == []


def test_a_line_that_comes_back_silent_sends_the_whole_run_back_line_by_line(monkeypatch, tmp_path):
    singles: list = []
    _only(monkeypatch, 'edge')
    _edge_taking_lines(monkeypatch, [], silent_second=True)
    _singles(monkeypatch, singles)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: Path(path).stat().st_size > 0)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 1.0)

    results = asyncio.run(_group([tmp_path / '1.mp3', tmp_path / '2.mp3'], ['Hello there', 'Welcome back']))

    assert singles == ['Hello there', 'Welcome back']
    assert all(item['cached'] is False for item in results)
    assert list(tts_service.tts_cache_dir('edge').glob('*.?of2.mp3')) == [], 'the run with the silent line is not saved'


def test_a_rate_limited_run_is_raised_or_handed_on_without_repeating_the_retries(monkeypatch, tmp_path):
    _only(monkeypatch, 'edge', 'voxcpm2')
    singles: list = []

    async def busy(self, lines, voice, output_paths, language, **kwargs):
        raise SpeechRateLimitedError('busy')

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize_lines', busy)
    _singles(monkeypatch, singles)
    spoken_elsewhere: list = []
    _offline_engine(monkeypatch, spoken_elsewhere)
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: None)
    lines = ['Hello there', 'Welcome back']
    outs = [tmp_path / '1.mp3', tmp_path / '2.mp3']

    with pytest.raises(SpeechRateLimitedError):
        asyncio.run(_group(outs, lines))
    assert singles == [] and spoken_elsewhere == []

    handed_on = asyncio.run(_group(outs, lines, allow_fallback=True))
    assert [item['provider'] for item in handed_on] == ['voxcpm2', 'voxcpm2']
    assert spoken_elsewhere == lines
    assert singles == [], 'Edge is not asked again for each line after it had all its retries'

    # The next run of lines in the same dub goes straight past Edge as well.
    asyncio.run(_group([tmp_path / '3.mp3', tmp_path / '4.mp3'], ['One more', 'Line here'], allow_fallback=True))
    assert spoken_elsewhere == lines + ['One more', 'Line here']
    assert singles == []


async def _nothing():
    return None


# --- Audio trimmed by an older rule ---------------------------------------------------

def test_an_edge_clip_trimmed_by_the_older_rule_is_requested_again_and_replaced(monkeypatch, tmp_path):
    """The saved clips are already trimmed. One trimmed before the rule kept the end of the
    word has lost that ending for good: its record is a miss, and the line is requested again."""
    requests: list = []
    _only(monkeypatch, 'edge')
    _answering_edge(monkeypatch, requests)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 2.5)

    assert asyncio.run(_line(tmp_path / 'a.mp3'))['cached'] is False
    record = tts_service.tts_cache_dir('edge') / f'{tts_service.edge_clip_name("en-US-GuyNeural", "hello")}.json'
    record.write_text('{"seconds": [2.5]}', encoding='utf-8')    # as an earlier version wrote it

    again = asyncio.run(_line(tmp_path / 'b.mp3'))

    assert again['cached'] is False and len(requests) == 2, 'spoken again: a missing ending cannot be put back'
    assert json.loads(record.read_text(encoding='utf-8')) == {'seconds': [2.5], 'trim': tts_service.TRIM_VERSION}
    assert asyncio.run(_line(tmp_path / 'c.mp3'))['cached'] is True, 'and the new clip is kept like any other'


def test_a_paid_clip_trimmed_by_the_older_rule_is_not_served_again(monkeypatch, tmp_path):
    from backend.app import acting
    from backend.app.online_providers import OPENAI_DEFAULT_MODEL

    calls: list[str] = []
    _only(monkeypatch, 'openai')

    def speak(api_key, text, out_path, **kwargs):
        calls.append(text)
        Path(out_path).write_bytes(_clip())

    monkeypatch.setattr(tts_service, 'openai_synthesize', speak)
    monkeypatch.setattr(tts_service.api_keys, 'get_key', lambda provider: 'test-key')
    monkeypatch.setattr(tts_service, '_has_audio', lambda path: True)
    monkeypatch.setattr(tts_service, '_trim_and_measure', lambda path: 2.5)
    # The same words, stored under the key the previous rule used.
    style = acting.style_instruction('openai', {})
    older = tts_service._superseded_cache_keys('openai', OPENAI_DEFAULT_MODEL, 'alloy', 'hello', style, 1.0)[0]
    stale = tts_service.tts_cache_dir('openai') / f'{older}.mp3'
    stale.write_bytes(_clip())

    result = asyncio.run(_line(tmp_path / 'a.mp3'))

    assert calls == ['hello'] and result['cached'] is False, 'the over-trimmed copy is not handed out'
    assert result['trim_version'] == tts_service.TRIM_VERSION
    assert not stale.exists(), 'and it is removed once the line is spoken again'
