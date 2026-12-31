"""Selective dialogue removal: DSP + ASR fusion, keep mask, rendering, API."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from backend.app import main, vocal_events


SR = 16000


def _tone(sr: int, seconds: float, freq_start: float, freq_end: float, amp: float) -> np.ndarray:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / sr
    freq = np.linspace(freq_start, freq_end, n)
    phase = 2.0 * np.pi * np.cumsum(freq) / sr
    env = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / max(1.0, sr * 0.01))
    return (amp * env * np.sin(phase)).astype(np.float32)


def _speech_like(sr: int, seconds: float, amp: float = 0.45) -> np.ndarray:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 130.0 + 20.0 * np.sin(2.0 * np.pi * 2.0 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    signal = sum(np.sin(k * phase) / k for k in range(1, 9))
    syllable = 0.55 + 0.45 * np.sin(2.0 * np.pi * 4.2 * t) ** 2
    return (amp * 0.35 * syllable * signal).astype(np.float32)


def _scream_like(sr: int, seconds: float, amp: float = 0.7) -> np.ndarray:
    n = int(round(sr * seconds))
    t = np.arange(n, dtype=np.float64) / sr
    f0 = 420.0 + 360.0 * (t / seconds) ** 0.8 + 14.0 * np.sin(2.0 * np.pi * 6.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / (k ** 0.55) for k in range(1, 16))
    noise = np.random.default_rng(9).standard_normal(n)
    env = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / max(1.0, sr * 0.04))
    signal = (0.55 * voice + 0.35 * noise * float(np.max(np.abs(voice)))) * env
    return (amp * signal / max(1e-9, float(np.abs(signal).max()))).astype(np.float32)


def _build_timeline(sr: int = SR) -> tuple[np.ndarray, list[dict]]:
    duration = 10.0
    audio = np.zeros(int(sr * duration), dtype=np.float32)
    # Quiet room tone everywhere.
    rng = np.random.default_rng(7)
    audio += (rng.standard_normal(audio.size) * 1e-4).astype(np.float32)

    def place(start: float, clip: np.ndarray) -> None:
        at = int(round(start * sr))
        audio[at:at + clip.size] += clip

    place(1.0, _speech_like(sr, 1.0))
    place(3.0, _speech_like(sr, 0.6))
    place(5.0, _scream_like(sr, 1.2))                        # long scream
    gasp = (rng.standard_normal(int(sr * 0.16)) * 0.22).astype(np.float32)
    place(7.0, gasp)                                         # short noise burst
    place(8.0, _tone(sr, 0.2, 210.0, 190.0, 0.03))           # short spoken "Oh"

    segments = [
        {'start': 1.0, 'end': 2.0, 'text': 'Hello there friend'},
        {'start': 3.0, 'end': 3.6, 'text': 'Oh no, stop it',
         'words': [
             {'word': 'Oh', 'start': 3.0, 'end': 3.15},
             {'word': 'no', 'start': 3.16, 'end': 3.3},
             {'word': 'stop', 'start': 3.32, 'end': 3.45},
             {'word': 'it', 'start': 3.46, 'end': 3.6},
         ]},
        {'start': 8.0, 'end': 8.2, 'text': 'Oh'},
    ]
    return audio, segments


def _db(value: float) -> float:
    return 20.0 * math.log10(max(value, 1e-12))


def test_nonlexical_token_classification():
    assert vocal_events.is_nonlexical_token('Ahhhh!')
    assert vocal_events.is_nonlexical_token('Ohhhh')
    assert vocal_events.is_nonlexical_token('Hmm...')
    assert vocal_events.is_nonlexical_token('Huh?!')
    assert vocal_events.is_nonlexical_token('hahaha')
    assert not vocal_events.is_nonlexical_token('hello')
    assert vocal_events.is_nonlexical_token('ah')
    assert vocal_events.is_nonlexical_token('Oh')
    assert not vocal_events.is_nonlexical_token('a')
    assert vocal_events.segment_is_nonverbal_text('Ahhhh!')
    assert not vocal_events.segment_is_nonverbal_text('Ah, hello there.')
    assert not vocal_events.segment_is_nonverbal_text('Oh no!')


def test_asr_evidence_separates_sentence_interjections_from_isolated_ones():
    segments = [
        {'start': 0.0, 'end': 1.0, 'text': 'Ah, hello there.'},
        {'start': 2.0, 'end': 3.0, 'text': 'Ahhhhh!'},
        {'start': 4.0, 'end': 4.8, 'text': 'Yes friend.'},
    ]
    evidence = vocal_events.build_asr_evidence(segments, 8.0)
    isolated = [tok['text'] for tok in evidence['isolated_nonlexical']]
    assert isolated == ['Ahhhhh!']
    # The in-sentence "Ah" is part of the spoken span, not an isolated event.
    assert evidence['speech_spans'][0][0] == 0.0
    assert any(s <= 2.0 and e >= 3.0 for s, e in evidence['speech_spans']) is False


def test_analyze_fuses_acoustics_and_asr_and_preserves_emotional_events(tmp_path):
    audio, segments = _build_timeline()
    wav = tmp_path / 'voices.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')

    result = vocal_events.analyze_vocal_track(wav, segments)
    events = result['events']
    assert result['sample_rate'] == SR
    assert result['num_samples'] == audio.size

    def overlap_ratio(event: dict, s0: float, s1: float) -> float:
        overlap = max(0.0, min(s1, event['end']) - max(s0, event['start']))
        return overlap / max(1e-6, min(s1 - s0, event['end'] - event['start']))

    # Long scream at 5.0-6.2 is detected.
    assert any(overlap_ratio(event, 5.0, 6.2) > 0.8 for event in events), events
    # Short gasp at 7.0-7.16 is detected.
    assert any(overlap_ratio(event, 7.0, 7.16) > 0.7 for event in events), events
    # Lexical dialogue spans produce no kept acoustic events.
    for s0, s1 in ((1.0, 2.0), (3.0, 3.6)):
        assert not any(overlap_ratio(event, s0, s1) > 0.3 for event in events), events
    # Short flat spoken "Oh" at 8.0-8.2 must NOT become a kept vocalization.
    assert not any(overlap_ratio(event, 8.0, 8.2) > 0.3 for event in events), events
    # All events are keep by default and have stable ids.
    assert all(event['action'] == 'keep' for event in events)
    ids = [event['id'] for event in events]
    assert ids == sorted(ids) and len(set(ids)) == len(ids)


def test_render_nonverbal_keeps_only_events_with_sample_accurate_timeline(tmp_path):
    audio, segments = _build_timeline()
    stereo = np.stack([audio, audio * 0.8], axis=1).astype(np.float32)
    voices = tmp_path / 'voices.wav'
    sf.write(str(voices), stereo, SR, subtype='FLOAT')
    analysis = vocal_events.analyze_vocal_track(voices, segments)
    events = vocal_events.json_events(analysis['events'])
    out = tmp_path / 'original-nonverbal.wav'
    render = vocal_events.render_nonverbal_stem(voices, events, out)

    rendered, sr = sf.read(str(out), dtype='float32', always_2d=True)
    assert sr == SR
    assert rendered.shape == stereo.shape
    assert render['num_samples'] == stereo.shape[0]

    # Dialogue spans are silenced in the preserved vocalization layer.
    def region_rms(signal: np.ndarray, t0: float, t1: float) -> float:
        a, b = int(t0 * SR), int(t1 * SR)
        return float(np.sqrt(np.mean(signal[a:b, 0].astype(np.float64) ** 2)))

    assert _db(region_rms(rendered, 1.1, 1.9)) < -90.0
    assert _db(region_rms(rendered, 3.05, 3.55)) < -90.0
    assert _db(region_rms(rendered, 8.05, 8.15)) < -90.0
    # The scream is preserved at full level inside its plateau (original samples).
    scream = next(e for e in events if e['start'] <= 5.2 and e['end'] >= 6.0)
    inner_start = int((scream['start'] + 0.05) * SR)
    inner_end = int((scream['end'] - 0.05) * SR)
    original = stereo[inner_start:inner_end, 0]
    kept = rendered[inner_start:inner_end, 0]
    assert np.allclose(kept, original, atol=1e-5)

    # Smooth raised-cosine transitions: envelope ramp has no hard jump.
    envelope = vocal_events.build_keep_envelope(stereo.shape[0], SR, events)
    diff = np.abs(np.diff(envelope))
    assert float(diff.max()) <= 1.0 / max(1, int(round(vocal_events.FADE_S * SR))) * 2.0
    assert float(envelope[0]) == 0.0 and float(envelope[-1]) == 0.0


def test_manual_keep_remove_actions_rerender_and_previews(tmp_path):
    audio, segments = _build_timeline()
    voices = tmp_path / 'voices.wav'
    sf.write(str(voices), audio, SR, subtype='FLOAT')
    analysis = vocal_events.analyze_vocal_track(voices, segments)
    events = vocal_events.json_events(analysis['events'])
    scream = next(e for e in events if e['start'] <= 5.2 and e['end'] >= 6.0)
    corrected = vocal_events.apply_event_actions(events, {scream['id']: 'remove'})
    assert next(e for e in corrected if e['id'] == scream['id'])['action'] == 'remove'

    out = tmp_path / 'nonverbal.wav'
    vocal_events.render_nonverbal_stem(voices, corrected, out)
    rendered, _ = sf.read(str(out), dtype='float32', always_2d=True)
    a, b = int(5.3 * SR), int(5.9 * SR)
    assert _db(float(np.sqrt(np.mean(rendered[a:b, 0] ** 2)))) < -90.0

    preview_dir = tmp_path / 'previews'
    vocal_events.write_event_previews(voices, events, preview_dir)
    for event in events:
        clip = preview_dir / f"{event['id']}.wav"
        assert clip.is_file() and clip.stat().st_size > 44
        data, sr = sf.read(str(clip), dtype='float32')
        assert sr == SR and data.size > 0


def test_elastic_isolated_scream_token_is_kept_even_if_quiet(tmp_path):
    # A long "Ahhhhh!" whisper is recognized by token elongation + duration.
    seconds = 0.9
    audio = _tone(SR, seconds, 300.0, 300.0, 0.05)
    wav = tmp_path / 'whisper.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')
    segments = [{'start': 0.05, 'end': 0.85, 'text': 'Ahhhhh!'}]
    result = vocal_events.analyze_vocal_track(wav, segments)
    assert len(result['events']) == 1
    assert result['events'][0]['type'] in {'scream', 'vocalization'}


def test_vocal_event_api_corrections_audio_preview_and_stem(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    audio, segments = _build_timeline()
    pid = 'vocal-api-test'
    stems_dir = main.DATA_ROOT / pid / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)
    voices = stems_dir / 'original-voices.wav'
    sf.write(str(voices), audio, SR, subtype='FLOAT')
    events = vocal_events.json_events(
        vocal_events.analyze_vocal_track(voices, segments)['events'],
    )
    nonverbal = stems_dir / 'original-nonverbal.wav'
    vocal_events.render_nonverbal_stem(voices, events, nonverbal)
    vocal_events.write_event_previews(voices, events, stems_dir / 'vocal-events')
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None,
        'duration': '00:00:10', 'target_language': 'Khmer',
        'stems': {'voices': str(voices), 'nonverbal': str(nonverbal)},
        'segments': [], 'audio_segments': [], 'vocal_events': events,
    }
    try:
        client = TestClient(main.app)
        listed = client.get(f'/api/projects/{pid}/vocal-events')
        assert listed.status_code == 200
        payload = listed.json()
        assert payload['has_nonverbal'] is True
        assert len(payload['events']) == len(events) >= 1

        target = next(e for e in events if e['start'] <= 5.2 and e['end'] >= 6.0)

        audition = client.get(f"/api/projects/{pid}/vocal-events/{target['id']}/audio")
        assert audition.status_code == 200 and len(audition.content) > 44

        stem = client.get(f'/api/projects/{pid}/stems/nonverbal')
        assert stem.status_code == 200 and len(stem.content) > 44

        updated = client.post(
            f"/api/projects/{pid}/vocal-events/{target['id']}",
            json={'action': 'remove'},
        )
        assert updated.status_code == 200, updated.text
        body = updated.json()
        assert body['event']['action'] == 'remove'
        assert all(
            e['action'] == 'remove' for e in body['events'] if e['id'] == target['id']
        )
        # Re-rendered layer is silent where the removed scream lived.
        rendered, _ = sf.read(str(nonverbal), dtype='float32', always_2d=True)
        a, b = int(5.3 * SR), int(5.9 * SR)
        assert _db(float(np.sqrt(np.mean(rendered[a:b, 0] ** 2)))) < -90.0

        restored = client.post(
            f"/api/projects/{pid}/vocal-events/{target['id']}",
            json={'action': 'keep'},
        )
        assert restored.status_code == 200
        rendered2, _ = sf.read(str(nonverbal), dtype='float32', always_2d=True)
        assert _db(float(np.sqrt(np.mean(rendered2[a:b, 0] ** 2)))) > -30.0

        missing = client.post(
            f'/api/projects/{pid}/vocal-events/ve_999',
            json={'action': 'keep'},
        )
        assert missing.status_code == 404
        assert client.get(f'/api/projects/{pid}/vocal-events/ve_999/audio').status_code == 404
    finally:
        main.projects.pop(pid, None)


class _FakeWhisperWithScream:
    def transcribe(self, file_path, progress_callback=None, should_cancel=None,
                   language=None, beam_size=5, word_timestamps=False):
        return {
            'provider': 'Faster-Whisper', 'model': 'fake', 'language': 'en',
            'segments': [
                {'id': 'seg_1', 'start': 1.0, 'end': 2.0, 'speaker': 'Speaker 1',
                 'text': 'Hello there friend',
                 'words': [
                     {'word': 'Hello', 'start': 1.0, 'end': 1.3, 'probability': 0.9},
                     {'word': 'there', 'start': 1.3, 'end': 1.6, 'probability': 0.9},
                     {'word': 'friend', 'start': 1.6, 'end': 2.0, 'probability': 0.9},
                 ]},
                {'id': 'seg_2', 'start': 5.0, 'end': 6.2, 'speaker': 'Speaker 1',
                 'text': 'Ahhhhh!',
                 'words': [{'word': 'Ahhhhh!', 'start': 5.0, 'end': 6.2, 'probability': 0.8}]},
                {'id': 'seg_3', 'start': 8.0, 'end': 8.2, 'speaker': 'Speaker 1',
                 'text': 'Oh',
                 'words': [{'word': 'Oh', 'start': 8.0, 'end': 8.2, 'probability': 0.8}]},
            ],
            'source_file': str(file_path), 'cancelled': False, 'status': 'ok',
        }


def test_transcribe_filters_nonverbal_lines_into_preserved_vocal_events(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'FasterWhisperProvider', lambda: _FakeWhisperWithScream())
    monkeypatch.setattr(main.model_manager, 'selected_model_id', lambda: 'fake-model')
    monkeypatch.setattr(main.model_manager, 'ensure_selected_ready', lambda cb: ('fake-model', 'cpu'))
    monkeypatch.setattr(main, 'find_media_tool', lambda name: None)

    audio, _segments = _build_timeline()
    pid = 'transcribe-vocal-events'
    stems_dir = main.DATA_ROOT / pid / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)
    voices = stems_dir / 'original-voices.wav'
    sf.write(str(voices), audio, SR, subtype='FLOAT')
    media = tmp_path / 'movie.mp4'
    media.write_bytes(b'video')
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'duration_seconds': 10.0, 'target_language': 'Khmer',
        'stems': {'voices': str(voices)}, 'segments': [], 'audio_segments': [],
    }
    try:
        client = TestClient(main.app)
        response = client.post('/api/process/transcribe', json={'project_id': pid, 'merge_sentences': False})
        assert response.status_code == 200, response.text
        body = response.json()
        texts = [seg['text'] for seg in body['result']['segments']]
        assert texts == ['Hello there friend'], 'vocalizations must not stay in the dialogue transcript'
        project = main.projects[pid]
        assert project['segments'][0]['text'] == 'Hello there friend'
        events = project['vocal_events']
        assert any(e['start'] <= 5.2 and e['end'] >= 6.0 and e['action'] == 'keep' for e in events)
        assert not any(e['start'] <= 8.05 and e['end'] >= 8.15 for e in events)
        nonverbal = Path(project['stems']['nonverbal'])
        assert nonverbal.is_file()
        rendered, sr = sf.read(str(nonverbal), dtype='float32', always_2d=True)
        assert sr == SR and rendered.shape[0] == audio.size
        # Duck spans come from dialogue only: the scream does not duck the bed.
        spans = main._dialogue_spans(project['segments'], 10.0)
        assert all(e <= 2.1 for _s, e in spans)
        # Workspace and events endpoints expose the preserved events for the UI.
        ws = client.get(f'/api/projects/{pid}/workspace').json()
        assert len(ws['vocal_events']) == len(events)
        listed = client.get(f'/api/projects/{pid}/vocal-events').json()
        assert listed['has_nonverbal'] is True
    finally:
        main.projects.pop(pid, None)


def test_non_latin_transcript_removes_spoken_dialogue_and_keeps_vocalizations(tmp_path):
    # Regression: non-Latin tokens (Chinese, etc.) were stripped to empty by the
    # analyzer, so speech evidence vanished and the whole original dialogue was
    # kept as "vocalizations" next to the dub.
    audio, _ = _build_timeline()
    wav = tmp_path / 'voices.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')
    assert vocal_events.is_lexical_token('天下')
    assert vocal_events.is_lexical_token('我知道')
    assert vocal_events.is_nonlexical_token('啊啊啊')
    assert vocal_events.is_nonlexical_token('嗯')
    assert vocal_events.segment_is_nonverbal_text('啊啊啊！')
    assert not vocal_events.segment_is_nonverbal_text('谢谢你啊')

    segments = [
        {'start': 1.0, 'end': 2.0, 'text': '天下 我知道 你看不上我',
         'words': [
             {'word': '天下', 'start': 1.0, 'end': 1.3, 'probability': 0.9},
             {'word': '我', 'start': 1.3, 'end': 1.5, 'probability': 0.9},
             {'word': '知道', 'start': 1.5, 'end': 1.8, 'probability': 0.9},
             {'word': '你', 'start': 1.8, 'end': 2.0, 'probability': 0.9},
         ]},
        {'start': 3.0, 'end': 3.6, 'text': '你别走',
         'words': [
             {'word': '你', 'start': 3.0, 'end': 3.2, 'probability': 0.9},
             {'word': '别', 'start': 3.2, 'end': 3.4, 'probability': 0.9},
             {'word': '走', 'start': 3.4, 'end': 3.6, 'probability': 0.9},
         ]},
        {'start': 5.0, 'end': 6.2, 'text': '啊啊啊',
         'words': [{'word': '啊啊啊', 'start': 5.0, 'end': 6.2, 'probability': 0.8}]},
    ]
    result = vocal_events.analyze_vocal_track(wav, segments)
    events = result['events']
    assert result['asr_speech_spans'], 'non-Latin transcript must produce speech spans'

    def overlap_ratio(event: dict, s0: float, s1: float) -> float:
        overlap = max(0.0, min(s1, event['end']) - max(s0, event['start']))
        return overlap / max(1e-6, min(s1 - s0, event['end'] - event['start']))

    for s0, s1 in ((1.0, 2.0), (3.0, 3.6)):
        assert not any(overlap_ratio(event, s0, s1) > 0.3 for event in events), events
    assert any(overlap_ratio(event, 5.0, 6.2) > 0.8 for event in events), events
    assert any(event['type'] == 'scream' for event in events), events

    nonverbal = tmp_path / 'nonverbal.wav'
    vocal_events.render_nonverbal_stem(wav, vocal_events.json_events(events), nonverbal)
    rendered, _ = sf.read(str(nonverbal), dtype='float32', always_2d=True)
    for s0, s1 in ((1.1, 1.9), (3.05, 3.55)):
        a, b = int(s0 * SR), int(s1 * SR)
        assert _db(float(np.sqrt(np.mean(rendered[a:b, 0] ** 2)))) < -90.0
    a, b = int(5.2 * SR), int(6.0 * SR)
    assert _db(float(np.sqrt(np.mean(rendered[a:b, 0] ** 2)))) > -30.0


def test_acoustic_only_gate_rejects_untranscribed_speech_like_gaps(tmp_path):
    # With no ASR evidence, steady voiced sentence-like stretches must NOT be
    # kept as vocalizations (they are usually untranscribed dialogue/singing in
    # film gaps). Bright screams and noisy gasps still pass.
    audio, _ = _build_timeline()
    wav = tmp_path / 'voices.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')
    events = vocal_events.analyze_vocal_track(wav, [])['events']

    def overlap_ratio(event: dict, s0: float, s1: float) -> float:
        overlap = max(0.0, min(s1, event['end']) - max(s0, event['start']))
        return overlap / max(1e-6, min(s1 - s0, event['end'] - event['start']))

    for s0, s1 in ((1.0, 2.0), (3.0, 3.6)):
        assert not any(overlap_ratio(event, s0, s1) > 0.3 for event in events), events
    assert any(overlap_ratio(event, 5.0, 6.2) > 0.8 for event in events), events
    assert any(overlap_ratio(event, 7.0, 7.16) > 0.6 for event in events), events


def test_stale_acoustic_only_events_are_flagged_for_refresh_and_rebuilt(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    audio, _ = _build_timeline()
    pid = 'stale-vocal-refresh'
    stems = main.DATA_ROOT / pid / 'stems'
    stems.mkdir(parents=True, exist_ok=True)
    voices = stems / 'original-voices.wav'
    sf.write(str(voices), audio, SR, subtype='FLOAT')
    # Simulate separation's acoustic-only pass with an untranscribed stem: the
    # speech-like region gets flagged, then the transcript refines it.
    stale_events = vocal_events.json_events(
        vocal_events.analyze_vocal_track(voices, [])['events'],
    )
    nonverbal = stems / 'original-nonverbal.wav'
    vocal_events.render_nonverbal_stem(voices, stale_events, nonverbal)
    project = {
        'id': pid,
        'stems': {'voices': str(voices), 'nonverbal': str(nonverbal)},
        'segments': [
            {'start': 1.0, 'end': 2.0, 'text': 'Hello there friend'},
            {'start': 3.0, 'end': 3.6, 'text': 'Oh no, stop it'},
        ],
        'vocal_events': stale_events,
    }
    assert main._vocal_events_need_refresh(project) is True
    result = main._analyze_project_vocals(pid, project, project['segments'], False)
    assert result is not None
    assert project['vocal_analysis']['has_asr'] is True
    assert main._vocal_events_need_refresh(project) is False
    rendered, _ = sf.read(str(nonverbal), dtype='float32', always_2d=True)
    for s0, s1 in ((1.1, 1.9), (3.05, 3.55)):
        a, b = int(s0 * SR), int(s1 * SR)
        assert _db(float(np.sqrt(np.mean(rendered[a:b, 0] ** 2)))) < -90.0


def test_keep_envelope_handles_edge_events_and_zero_length():
    assert vocal_events.build_keep_envelope(0, SR, [{'start': 0, 'end': 1, 'action': 'keep'}]).size == 0
    env = vocal_events.build_keep_envelope(SR, SR, [
        {'start': -1.0, 'end': 0.2, 'action': 'keep'},
        {'start': 1.5, 'end': 9.0, 'action': 'keep'},
    ])
    assert env.size == SR
    assert env[0] == 0.0 and env[-1] == 0.0
    assert np.isfinite(env).all() and float(env.max()) <= 1.0


def _classifier_verdict(vtype: str | None = 'laughter', label: str = 'Laughter',
                        score: float = 0.7, label_score: float = 0.5,
                        speech: float = 0.05) -> dict:
    return {
        'type': vtype, 'label': label, 'score': score,
        'label_score': label_score, 'speech_score': speech,
    }


def test_vocal_classifier_label_mapping_and_verdict_rules():
    from backend.app import vocal_classifier

    assert vocal_classifier.label_to_type('Screaming') == 'scream'
    assert vocal_classifier.label_to_type('Shout') == 'scream'
    assert vocal_classifier.label_to_type('Laughter') == 'laughter'
    assert vocal_classifier.label_to_type('Snicker') == 'laughter'
    assert vocal_classifier.label_to_type('Chuckle, chortle') == 'laughter'
    assert vocal_classifier.label_to_type('Crying, sobbing') == 'crying'
    assert vocal_classifier.label_to_type('Baby cry, infant cry') == 'crying'
    assert vocal_classifier.label_to_type('Whimper') == 'crying'
    assert vocal_classifier.label_to_type('Gasp') == 'gasp'
    assert vocal_classifier.label_to_type('Sigh') == 'sigh'
    assert vocal_classifier.label_to_type('Breathing') == 'breath'
    assert vocal_classifier.label_to_type('Groan') == 'vocalization'
    assert vocal_classifier.label_to_type('Whimper (dog)') is None
    assert vocal_classifier.label_to_type('Bird vocalization, bird call, bird song') is None
    assert vocal_classifier.label_to_type('Speech') is None
    assert vocal_classifier.label_to_type('Singing') is None
    assert vocal_classifier.is_speech_like_label('Speech')
    assert vocal_classifier.is_speech_like_label('Female singing')
    assert not vocal_classifier.is_speech_like_label('Laughter')

    # Speech-dominated or weak verdicts never keep a region.
    assert vocal_events._classifier_allows(_classifier_verdict(), strong=False)
    assert not vocal_events._classifier_allows(
        _classifier_verdict(score=0.2, label_score=0.1, speech=0.9), strong=False)
    assert not vocal_events._classifier_allows(
        _classifier_verdict(score=0.31, label_score=0.2, speech=0.55), strong=False)
    assert not vocal_events._classifier_allows(
        _classifier_verdict(score=0.4, label_score=0.1, speech=0.0), strong=False)
    # Inside a known spoken utterance the bar is higher and limited to strong
    # expressive families.
    assert not vocal_events._classifier_allows(
        _classifier_verdict(score=0.45, label_score=0.3, speech=0.05), strong=True)
    assert not vocal_events._classifier_allows(
        _classifier_verdict(vtype='vocalization', label='Moan',
                            score=0.9, label_score=0.7, speech=0.0), strong=True)
    assert vocal_events._classifier_allows(
        _classifier_verdict(vtype='scream', label='Screaming',
                            score=0.7, label_score=0.5, speech=0.05), strong=True)


def test_optional_classifier_rescues_gated_region_and_refines_type(tmp_path):
    audio = np.zeros(SR * 2, dtype=np.float32)
    audio[int(0.5 * SR):int(1.5 * SR)] = _tone(SR, 1.0, 300.0, 320.0, 0.2)
    wav = tmp_path / 'tone.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')

    # Pure DSP rejects the steady voiced stretch: it looks like untranscribed
    # speech without an expressive signature.
    plain = vocal_events.analyze_vocal_track(wav, [])
    assert plain['events'] == []

    calls: list[list[tuple[float, float]]] = []

    def classifier(mono, sr, regions):
        calls.append(list(regions))
        return [_classifier_verdict() for _ in regions]

    rescued = vocal_events.analyze_vocal_track(wav, [], event_classifier=classifier)
    assert calls and len(calls[0]) == 1
    assert len(rescued['events']) == 1
    event = rescued['events'][0]
    assert event['type'] == 'laughter'
    assert 'vocal-event classifier' in event['reason']
    assert event['confidence'] >= 0.7

    def speech_dominated(mono, sr, regions):
        return [_classifier_verdict(vtype='vocalization', label='Whimper',
                                    score=0.22, label_score=0.12, speech=0.8)
                for _ in regions]

    assert vocal_events.analyze_vocal_track(wav, [], event_classifier=speech_dominated)['events'] == []

    def broken(mono, sr, regions):
        raise RuntimeError('model crashed')

    assert vocal_events.analyze_vocal_track(wav, [], event_classifier=broken)['events'] == []


def test_classifier_never_sees_asr_dialogue_or_spoken_interjections(tmp_path):
    audio, _ = _build_timeline()
    wav = tmp_path / 'voices.wav'
    sf.write(str(wav), audio, SR, subtype='FLOAT')
    segments = [
        {'start': 1.0, 'end': 2.0, 'text': 'Hello there friend'},
        {'start': 3.0, 'end': 3.6, 'text': 'Oh no, stop it'},
        {'start': 8.0, 'end': 8.2, 'text': 'Oh'},
    ]
    seen: list[list[tuple[float, float]]] = []

    def classifier(mono, sr, regions):
        seen.append(list(regions))
        return [_classifier_verdict(vtype='crying', label='Crying, sobbing',
                                    score=0.9, label_score=0.8, speech=0.0)
                for _ in regions]

    result = vocal_events.analyze_vocal_track(wav, segments, event_classifier=classifier)
    events = result['events']
    queried = seen[0] if seen else []
    for q0, q1 in queried:
        assert q1 <= 8.0 or q0 >= 8.2, (q0, q1)
    # The scream (acoustic accepted) and gasp stay; speech regions stay gone.
    assert any(event['start'] <= 5.3 and event['end'] >= 6.0 for event in events), events
    assert not any(event['start'] < 2.2 and event['end'] > 0.8 for event in events), events
    assert not any(event['start'] < 3.8 and event['end'] > 2.9 for event in events), events
    assert not any(event['start'] < 8.3 and event['end'] > 7.9 for event in events), events


def test_project_vocal_analysis_uses_optional_classifier_when_ready(tmp_path, monkeypatch):
    from backend.app import vocal_classifier

    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    pid = 'classifier-project'
    stems = main.DATA_ROOT / pid / 'stems'
    stems.mkdir(parents=True, exist_ok=True)
    voices = stems / 'original-voices.wav'
    audio = np.zeros(SR * 2, dtype=np.float32)
    audio[int(0.5 * SR):int(1.5 * SR)] = _tone(SR, 1.0, 300.0, 320.0, 0.2)
    sf.write(str(voices), audio, SR, subtype='FLOAT')
    project = {'id': pid, 'stems': {'voices': str(voices)}, 'segments': [], 'vocal_events': []}
    segments = [{'start': 1.6, 'end': 1.9, 'text': '你好 世界',
                 'words': [{'word': '你好', 'start': 1.6, 'end': 1.75},
                           {'word': '世界', 'start': 1.75, 'end': 1.9}]}]

    monkeypatch.setattr(vocal_classifier, 'is_ready', lambda: True)
    monkeypatch.setattr(
        vocal_classifier, 'classify_regions',
        lambda mono, sr, regions: [
            _classifier_verdict(vtype='scream', label='Screaming',
                                score=0.8, label_score=0.6, speech=0.05)
            for _ in regions
        ],
    )
    result = main._analyze_project_vocals(pid, project, segments, False)
    assert result is not None
    assert project['vocal_analysis']['classifier'] == vocal_classifier.MODEL_ID
    assert project['vocal_analysis']['has_asr'] is True
    assert any(event['type'] == 'scream' and 'vocal-event classifier' in event['reason']
               for event in project['vocal_events']), project['vocal_events']
    assert main._vocal_events_need_refresh(project) is False

    # When the optional model is absent the same project still analyzes with
    # pure DSP + ASR and records no classifier.
    project2 = {'id': pid + '2', 'stems': {'voices': str(voices)}, 'segments': [], 'vocal_events': []}
    monkeypatch.setattr(vocal_classifier, 'is_ready', lambda: False)
    result2 = main._analyze_project_vocals(pid + '2', project2, segments, False)
    assert result2 is not None
    assert project2['vocal_analysis']['classifier'] is None
    assert project2['vocal_events'] == []


def test_vocal_events_model_status_endpoint(tmp_path, monkeypatch):
    from backend.app import model_manager, vocal_classifier

    monkeypatch.setattr(vocal_classifier, 'model_dir', lambda: tmp_path / 'ast')
    monkeypatch.setattr(vocal_classifier, 'is_available', lambda: True)
    monkeypatch.setattr(vocal_classifier, 'is_loaded', lambda: False)
    monkeypatch.setattr(vocal_classifier, 'is_downloaded', lambda: False)
    monkeypatch.setattr(vocal_classifier, 'model_size_mb', lambda: None)
    model_manager._DOWNLOADS.pop(model_manager.VOCAL_EVENTS_JOB_ID, None)
    client = TestClient(main.app)
    response = client.get('/api/models/vocal-events')
    assert response.status_code == 200
    data = response.json()
    assert data['id'] == model_manager.VOCAL_EVENTS_JOB_ID
    assert data['installed'] is False
    assert data['status'] == 'not_installed'
    assert data['total_mb'] == vocal_classifier.MODEL_SIZE_MB
    assert data['runtime_problem'] is None

    monkeypatch.setattr(vocal_classifier, 'is_downloaded', lambda: True)
    monkeypatch.setattr(vocal_classifier, 'model_size_mb', lambda: 330.4)
    installed = client.get('/api/models/vocal-events').json()
    assert installed['installed'] is True
    assert installed['status'] == 'installed'
    assert installed['size_mb'] == 330.4

    monkeypatch.setattr(vocal_classifier, 'is_available', lambda: False)
    unavailable = client.get('/api/models/vocal-events').json()
    assert unavailable['runtime_problem']
