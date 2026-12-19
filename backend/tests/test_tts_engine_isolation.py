"""Regression tests ensuring unselected TTS engines (e.g. VoxCPM2) never bleed into Edge TTS runs."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest

from backend.app import main, providers, tts_service, voxcpm_local
from backend.app.models import ProcessingRequest

MP3_FRAME = b'\xff\xf3\x64\xc4' + b'\0' * 140


def test_explicit_edge_beats_stale_character_voxcpm_override():
    candidates = tts_service.candidate_providers('edge', 'en', {'provider': 'voxcpm2', 'voice': 'auto'})
    assert candidates == ['edge']


def test_explicit_edge_for_khmer_never_includes_voxcpm():
    assert tts_service.candidate_providers('edge', 'km', None) == ['edge']


def test_edge_error_does_not_silently_fallback_to_voxcpm_when_fallback_disabled(monkeypatch, tmp_path):
    monkeypatch.setattr(tts_service, 'candidate_providers', lambda pref, lang, profile: ['edge', 'voxcpm2'])
    vox_calls: list[str] = []

    async def broken_edge(self, text, voice, output_path, language, **kwargs):
        raise RuntimeError('transient edge socket failure')

    def speak_vox(self, text, voice, output_path, language, speed=1.0):
        vox_calls.append(text)
        Path(output_path).write_bytes(MP3_FRAME * 8)
        return {'provider': 'voxcpm2', 'voice': 'auto', 'output': output_path, 'status': 'ok'}

    monkeypatch.setattr(providers.EdgeTTSProvider, 'synthesize', broken_edge)
    monkeypatch.setattr(voxcpm_local.VoxCPMProvider, 'synthesize', speak_vox)

    with pytest.raises(RuntimeError, match='transient edge socket failure'):
        asyncio.run(
            tts_service.synthesize_line_async(
                'Hello world',
                str(tmp_path / 'out.mp3'),
                provider_pref='edge',
                language_name='English',
                lang_code='en',
                voice_pref='auto',
                model_pref=None,
                speed=1.0,
                emotion='Neutral',
                intensity=70,
                character_profile=None,
                analysis={},
                allow_fallback=False,
            )
        )
    assert vox_calls == []


def test_switching_from_voxcpm_to_edge_does_not_reuse_voxcpm_clips_and_purges_wavs(monkeypatch, tmp_path):
    pid = 'engine-isolation-test'
    dub_dir = main.DATA_ROOT / pid / 'dub'
    dub_dir.mkdir(parents=True, exist_ok=True)
    stale_wav = dub_dir / '0001.wav'
    stale_wav.write_bytes(b'RIFF' + b'\0' * 100)

    main.projects[pid] = {
        'id': pid,
        'name': pid,
        'mode': 'DUB',
        'media_path': None,
        'duration': '00:00:05',
        'target_language': 'English',
        'segments': [
            {
                'id': 'seg-1',
                'start': 0.0,
                'end': 2.0,
                'speaker': 'Speaker 1',
                'text': 'Hello there',
                'translation': 'Hello there',
            },
        ],
        'audio_segments': [
            {
                'id': 'seg-1',
                'start': 0.0,
                'end': 2.0,
                'source_start': 0.0,
                'text': 'Hello there',
                'voice': f'{voxcpm_local.ENGINE_ID} (Offline):auto',
                'path': str(stale_wav),
                'trimmed': True,
                'trim_version': tts_service.TRIM_VERSION,
            },
        ],
    }

    async def fake_edge_line(text, out_path, **kwargs):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_bytes(MP3_FRAME * 10)
        return {
            'provider': 'edge',
            'voice': 'en-US-AndrewNeural',
            'model': None,
            'path': out_path,
            'cached': False,
            'attempts': [],
            'trimmed': True,
            'trim_version': tts_service.TRIM_VERSION,
            'clip_seconds': 1.0,
        }

    monkeypatch.setattr(tts_service, 'synthesize_line_async', fake_edge_line)
    try:
        req = ProcessingRequest(
            project_id=pid,
            target_language='English',
            tts_provider='edge',
            voice='auto',
            acting=False,
            allow_tts_fallback=False,
        )
        res = asyncio.run(main.process_tts(req))
    finally:
        main.projects.pop(pid, None)

    assert not stale_wav.exists(), 'Stale VoxCPM .wav must be purged when running Edge TTS'
    segs = res['result']['segments']
    assert len(segs) == 1
    assert segs[0]['voice'].startswith('edge:')
    assert not segs[0]['path'].endswith('.wav')
