"""Unit tests for VoxCPM2 low-end GPU & natural-speech optimizations."""
from __future__ import annotations

import asyncio
import logging
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from backend.app import main, voxcpm_local
from backend.app.models import ProcessingRequest


def _make_fake_torch(*, cuda_available: bool = False, vram_gb: float = 4.0, capability: tuple[int, int] = (7, 5)):
    cleared: list[bool] = []

    class FakeCuda:
        @staticmethod
        def is_available() -> bool:
            return cuda_available

        @staticmethod
        def get_device_properties(_idx: int):
            return types.SimpleNamespace(total_memory=int(vram_gb * (2**30)))

        @staticmethod
        def get_device_name(_idx: int) -> str:
            return 'FakeGPU'

        @staticmethod
        def get_device_capability(_idx: int) -> tuple[int, int]:
            return capability

        @staticmethod
        def empty_cache() -> None:
            cleared.append(True)

    fake = types.SimpleNamespace(
        cuda=FakeCuda,
        float16='float16',
        float32='float32',
        bfloat16='bfloat16',
    )
    return fake, cleared


def test_defaults_and_settings_config():
    s = voxcpm_local.get_settings()
    assert s['inference_timesteps'] == 7
    assert s['auto_unload'] is True
    assert s['cache_len'] == 512
    assert s['target_lufs'] == -16.0
    assert s['voice_lock'] is True

    updated = voxcpm_local.update_settings(
        inference_timesteps=8, cache_len=768, target_lufs=-14.0, cfg_value=2.2, auto_unload=False,
    )
    assert updated['inference_timesteps'] == 8
    assert updated['cache_len'] == 768
    assert updated['target_lufs'] == -14.0
    assert updated['cfg_value'] == 2.2
    assert updated['auto_unload'] is False
    # Restore defaults
    voxcpm_local.update_settings(
        inference_timesteps=7, cache_len=512, target_lufs=-16.0, clear_cfg=True, auto_unload=True,
    )


def test_device_fallback_no_cuda_and_cuda_init_failure(monkeypatch, caplog):
    caplog.set_level(logging.INFO, logger='backend.app.voxcpm_local')
    fake_torch, _ = _make_fake_torch(cuda_available=False)
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    assert voxcpm_local.resolve_device() == 'cpu'

    # Now mock 4 GB CUDA + bitsandbytes where 4-bit init fails -> must reload cleanly on CPU.
    fake_torch_4gb, _ = _make_fake_torch(cuda_available=True, vram_gb=4.0, capability=(7, 5))
    monkeypatch.setitem(sys.modules, 'torch', fake_torch_4gb)
    monkeypatch.setattr(voxcpm_local, '_has_bitsandbytes', lambda: True)
    assert voxcpm_local.resolve_device() == 'cuda'
    assert voxcpm_local._should_use_4bit_cuda() is True
    assert voxcpm_local._select_cuda_compute_dtype() == 'float16'

    # Pascal (SM 6.1) must pick float32, never float16/bfloat16.
    fake_pascal, _ = _make_fake_torch(cuda_available=True, vram_gb=4.0, capability=(6, 1))
    monkeypatch.setitem(sys.modules, 'torch', fake_pascal)
    assert voxcpm_local._select_cuda_compute_dtype() == 'float32'

    # Simulate _load() falling back to CPU when _move_model_to_4bit_cuda throws.
    monkeypatch.setitem(sys.modules, 'torch', fake_torch_4gb)
    devices_requested: list[str] = []

    class FakeVoxCPM:
        @staticmethod
        def from_pretrained(_path, **kwargs):
            devices_requested.append(str(kwargs.get('device')))
            return types.SimpleNamespace(device=kwargs.get('device'))

    monkeypatch.setitem(sys.modules, 'voxcpm', types.SimpleNamespace(VoxCPM=FakeVoxCPM))
    monkeypatch.setattr(voxcpm_local, '_move_model_to_4bit_cuda', lambda _m: (_ for _ in ()).throw(RuntimeError('OOM')))
    voxcpm_local._LOADED.clear()
    try:
        model = voxcpm_local._load()
        assert model.device == 'cpu'
        assert devices_requested == ['cpu', 'cpu']
        assert any('falling back to CPU' in r.message for r in caplog.records)
    finally:
        voxcpm_local._LOADED.clear()


def test_cache_len_cap():
    assert voxcpm_local._effective_cache_len(4096) == 512
    assert voxcpm_local._effective_cache_len(256) == 256
    assert voxcpm_local._effective_cache_len(4096, configured=1024) == 1024
    assert voxcpm_local._effective_cache_len(4096, configured=64) == 128


def test_reference_validation_accepts_good_and_rejects_bad(tmp_path):
    sr = 48000
    t = np.arange(sr * 6) / sr
    good = (0.25 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
    good_path = tmp_path / 'good.wav'
    sf.write(str(good_path), good, sr, subtype='PCM_16')
    ok, issues = voxcpm_local.validate_reference_wav(good_path)
    assert ok is True and issues == []

    # Too short (1.5s < 4s)
    short_path = tmp_path / 'short.wav'
    sf.write(str(short_path), good[: int(sr * 1.5)], sr, subtype='PCM_16')
    ok, issues = voxcpm_local.validate_reference_wav(short_path)
    assert ok is False and any('duration' in i for i in issues)

    # Wrong sample rate (16 kHz) + stereo
    stereo = np.stack([good[:16000 * 5], good[:16000 * 5]], axis=1)
    bad_fmt = tmp_path / 'stereo16k.wav'
    sf.write(str(bad_fmt), stereo, 16000, subtype='PCM_16')
    ok, issues = voxcpm_local.validate_reference_wav(bad_fmt)
    assert ok is False
    assert any('sample rate' in i for i in issues)
    assert any('channel' in i for i in issues)

    # Clipped audio
    clipped = np.ones(sr * 5, dtype=np.float32)
    clip_path = tmp_path / 'clipped.wav'
    sf.write(str(clip_path), clipped, sr, subtype='PCM_16')
    ok, issues = voxcpm_local.validate_reference_wav(clip_path)
    assert ok is False and any('clipped' in i for i in issues)


def test_atempo_cap_clamps_and_logs(monkeypatch, tmp_path, caplog):
    caplog.set_level(logging.WARNING, logger='backend.app.voxcpm_local')
    wav = tmp_path / 'clip.wav'
    sf.write(str(wav), np.zeros(48000, dtype=np.float32), 48000, subtype='PCM_16')

    seen_cmds: list[list[str]] = []

    def fake_run(cmd, **_kwargs):
        seen_cmds.append(list(cmd))
        Path(cmd[-1]).write_bytes(wav.read_bytes())
        return types.SimpleNamespace(returncode=0, stdout='', stderr='')

    monkeypatch.setattr(voxcpm_local, '_find_ffmpeg', lambda: 'ffmpeg')
    monkeypatch.setattr(voxcpm_local.subprocess, 'run', fake_run)

    applied = voxcpm_local._apply_speed_atempo(wav, 1.5)
    assert applied == pytest.approx(voxcpm_local.MAX_ATEMPO)
    assert any('atempo=1.150' in arg for arg in seen_cmds[0])
    assert any('exceeds natural cap' in r.message for r in caplog.records)


def test_empty_cache_cadence_every_20_lines(monkeypatch):
    fake_torch, cleared = _make_fake_torch(cuda_available=True)
    monkeypatch.setitem(sys.modules, 'torch', fake_torch)
    voxcpm_local._CACHE_CLEAR_COUNTER = 0

    for _ in range(19):
        assert voxcpm_local.maybe_clear_cuda_cache() is False
    assert len(cleared) == 0

    assert voxcpm_local.maybe_clear_cuda_cache() is True
    assert len(cleared) == 1

    for _ in range(20):
        voxcpm_local.maybe_clear_cuda_cache()
    assert len(cleared) == 2


def test_auto_unload_runs_in_finally_on_voxcpm_dub(monkeypatch, tmp_path):
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'find_media_tool', lambda _name: None)

    unloaded: list[bool] = []
    monkeypatch.setattr(voxcpm_local, 'unload', lambda: unloaded.append(True))
    monkeypatch.setattr(voxcpm_local, 'hardware_report', lambda: {'device': 'cpu', 'quantized_4bit': False})

    def fake_synth(self, text, voice, out_path, lang, speed=1.0, **kwargs):
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        sf.write(out_path, np.zeros(24000, dtype=np.float32), 24000, subtype='PCM_16')
        return {'provider': 'voxcpm2 (Offline)', 'voice': 'auto', 'path': out_path}

    monkeypatch.setattr(voxcpm_local.VoxCPMProvider, 'synthesize', fake_synth)

    pid = 'vox-unload-test'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': None, 'duration': '00:00:10',
        'target_language': 'English',
        'segments': [
            {'id': 's1', 'start': 0.0, 'end': 2.0, 'speaker': 'Speaker 1', 'text': 'Hi.', 'translation': 'Hi.'},
        ],
        'audio_segments': [],
    }
    try:
        req = ProcessingRequest(
            project_id=pid, target_language='English', tts_provider='voxcpm2',
            voice='auto', acting=False,
        )
        asyncio.run(main.process_tts(req))
    finally:
        main.projects.pop(pid, None)

    assert unloaded == [True], 'auto_unload=True default must call voxcpm_local.unload() in finally'
