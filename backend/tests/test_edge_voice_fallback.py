"""Strict voice lock for Edge TTS: retries keep the exact locked voice (never swap Male <-> Female)."""
from __future__ import annotations

import asyncio
import dataclasses
import sys
import types
from pathlib import Path

import pytest

from backend.app import providers
from backend.app.providers import StrictVoiceLock, VoiceCatalog, resolve_voice_lock


def _fake_edge(monkeypatch: pytest.MonkeyPatch, silent: set[str]) -> list[str]:
    calls: list[str] = []

    class FakeCommunicate:
        def __init__(self, _text: str, voice: str) -> None:
            self.voice = voice
            calls.append(voice)

        async def save(self, path: str) -> None:
            if self.voice in silent:
                raise RuntimeError('No audio was received. Please verify that your parameters are correct.')
            Path(path).write_bytes(b'ID3' + b'\x00' * 512)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=FakeCommunicate))
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)

    async def no_sleep(_seconds: float) -> None:
        return None

    monkeypatch.setattr(providers.asyncio, 'sleep', no_sleep)
    return calls


def test_voice_catalog_and_strict_voice_lock_are_immutable() -> None:
    assert VoiceCatalog.KM_MALE.value == 'km-KH-PisethNeural'
    assert VoiceCatalog.KM_FEMALE.value == 'km-KH-SreymomNeural'
    assert VoiceCatalog.EN_MALE.value == 'en-US-AndrewNeural'
    assert VoiceCatalog.EN_FEMALE.value == 'en-US-AvaNeural'

    male_lock = resolve_voice_lock('male', 'Khmer', mode='dual')
    female_lock = resolve_voice_lock('female', 'Khmer', mode='dual')
    assert male_lock == StrictVoiceLock(role='male', voice_id='km-KH-PisethNeural')
    assert female_lock == StrictVoiceLock(role='female', voice_id='km-KH-SreymomNeural')
    with pytest.raises(dataclasses.FrozenInstanceError):
        male_lock.voice_id = 'km-KH-SreymomNeural'  # type: ignore[misc]


def test_silent_male_voice_retries_same_voice_and_never_swaps_to_female(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path,
) -> None:
    calls = _fake_edge(monkeypatch, silent={VoiceCatalog.KM_MALE.value})
    lock = StrictVoiceLock(role='male', voice_id=VoiceCatalog.KM_MALE)

    with pytest.raises(providers.SpeechUnavailableError) as caught:
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'សួស្តី', 'Male Voice A', str(tmp_path / 'a.mp3'), 'Khmer', voice_lock=lock,
        ))

    assert calls == ['km-KH-PisethNeural', 'km-KH-PisethNeural', 'km-KH-PisethNeural']
    assert 'km-KH-SreymomNeural' not in calls
    assert 'km-KH-PisethNeural' in str(caught.value)


def test_khmer_ssml_always_forces_default_prosody() -> None:
    ssml = providers._build_edge_ssml(
        'សួស្តី', VoiceCatalog.KM_FEMALE.value, rate='+25%', pitch='+15Hz', volume='+10%',
    )
    assert "rate='+0%'" in ssml
    assert "pitch='+0Hz'" in ssml
    assert "volume='+0%'" in ssml
    assert 'Microsoft Server Speech Text to Speech Voice (km-KH, SreymomNeural)' in ssml


def test_an_english_voice_is_not_used_for_khmer(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = _fake_edge(monkeypatch, silent={'km-KH-PisethNeural', 'km-KH-SreymomNeural'})

    with pytest.raises(providers.SpeechUnavailableError):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'សួស្តី', 'nonsense-voice', str(tmp_path / 'a.mp3'), 'Khmer',
        ))

    assert all(voice.startswith('km-KH-') for voice in calls)
