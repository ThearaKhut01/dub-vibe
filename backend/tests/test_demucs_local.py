"""Demucs 4-stem studio separator + dialogue-span duck envelope helpers."""
from __future__ import annotations

import wave
from array import array
from pathlib import Path

import pytest

from backend.app import demucs_local, main


def _read_envelope(path: Path) -> tuple[list[int], int]:
    with wave.open(str(path), 'rb') as handle:
        assert handle.getnchannels() == 1
        assert handle.getsampwidth() == 2
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
    pcm = array('h')
    pcm.frombytes(frames)
    return list(pcm), rate


def test_model_is_4_stem_htdemucs_on_the_shared_store(tmp_path, monkeypatch):
    monkeypatch.setattr(demucs_local, 'models_root', lambda: tmp_path)
    assert demucs_local.DEMUCS_MODEL_NAME == 'htdemucs'
    assert demucs_local.DEMUCS_REPO_ID == 'adefossez/HTDemucs'
    assert '6s' not in demucs_local.DEMUCS_MODEL_NAME
    assert not demucs_local.is_installed()

    target = demucs_local.demucs_dir()
    (target / 'htdemucs.yaml').write_text("models: ['955717e8']\n", encoding='utf-8')
    assert not demucs_local.is_installed(), 'yaml alone is not an installed model'
    (target / '955717e8.safetensors').write_bytes(b'weights')
    assert demucs_local.is_installed()
    assert demucs_local.installed_size_mb() is not None


def test_dialogue_spans_merge_overlap_and_clip_to_duration():
    items = [
        {'start': 12.0, 'end': 15.0},   # beyond duration -> dropped
        {'start': 1.0, 'end': 2.0},
        {'start': 2.02, 'end': 2.5},    # within 0.02s gap -> merged
        {'start': 4.0, 'end': 4.0},     # zero-length -> dropped
        {'start': 6.0, 'end': 9.5},     # clipped to 8.0
    ]
    assert main._dialogue_spans(items, 8.0) == [(1.0, 2.5), (6.0, 8.0)]


def test_duck_envelope_holds_duck_for_the_whole_span_and_recovers(tmp_path):
    envelope = main._write_duck_envelope(
        tmp_path / 'duck-envelope.wav',
        spans=[(1.0, 2.0)],
        duration=4.0,
        level=0.0,
    )
    pcm, rate = _read_envelope(envelope)
    assert rate == main._DUCK_ENVELOPE_RATE
    assert len(pcm) == 4 * rate
    assert pcm[int(0.5 * rate)] > 32000, 'gap before speech stays at full level'
    assert pcm[int(1.0 * rate)] <= 40, 'speech span starts muted'
    assert pcm[int(1.95 * rate)] <= 40, 'whole dialogue span stays muted (not only the clip envelope)'
    assert pcm[int(2.5 * rate)] > 32000, 'bed recovers after the release ramp'
    # The release ramp begins right after the segment end and rises smoothly.
    release = pcm[int(2.10 * rate)]
    assert 1000 < release < 30000

    quarter = main._prepare_duck_envelope(
        tmp_path / 'quarter.wav', [{'start': 1.0, 'end': 2.0}], 4.0, 0.25,
    )
    assert quarter is not None
    pcm_q, _ = _read_envelope(quarter)
    assert 7000 < pcm_q[int(1.5 * rate)] < 9000  # ~0.25 full scale

    assert main._prepare_duck_envelope(tmp_path / 'none.wav', [{'start': 9.0, 'end': 10.0}], 4.0, 0.0) is None


def test_separate_track_writes_float32_stems_without_level_rescale(tmp_path, monkeypatch):
    import torch
    import soundfile as sf

    class FakeModel:
        sources = ['vocals', 'drums', 'bass', 'other']
        samplerate = 16000
        audio_channels = 2

    class FakeAudioFile:
        def __init__(self, path):
            self.path = path

        def read(self, streams=0, samplerate=16000, channels=2):
            # Quiet signal: old save_audio(clip='rescale') would normalize this
            # to full scale, shifting stem levels relative to the others.
            base = torch.linspace(-0.05, 0.05, 1600, dtype=torch.float32)
            return torch.stack([base, base * 0.5], dim=0)

    def fake_apply_model(model, mixture, **kwargs):
        # Echo each stem as the exact normalized mixture so denormalization
        # reconstructs the original samples for every source.
        return mixture.unsqueeze(1).repeat(1, len(model.sources), 1, 1)

    import demucs.apply
    import demucs.audio

    monkeypatch.setattr('backend.app.demucs_local.load_model', lambda: FakeModel())
    monkeypatch.setattr(demucs.audio, 'AudioFile', FakeAudioFile)
    monkeypatch.setattr(demucs.apply, 'apply_model', fake_apply_model)

    written = demucs_local.separate_track(tmp_path / 'media.mp4', tmp_path / 'out')
    assert set(written) == {'vocals', 'drums', 'bass', 'other'}
    for name, path in written.items():
        data, rate = sf.read(str(path), dtype='float32', always_2d=True)
        info = sf.info(str(path))
        assert rate == 16000
        assert info.subtype == 'FLOAT', f'{name} must stay float32'
        assert data.shape == (1600, 2), 'sample count and stereo layout must match the model output'
        peak = float(abs(data).max())
        assert 0.049 < peak < 0.051, f'{name} level was altered (peak={peak})'
        assert float(data[:, 0].max()) == pytest.approx(0.05, abs=1e-4)
