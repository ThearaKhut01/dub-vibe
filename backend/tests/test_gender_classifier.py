"""The gender classifier (JaesungHuh/voice-gender-classifier) and its wiring.

The ECAPA model replaces median-pitch F0 as the primary gender signal for
speaker clusters; these tests pin the voting, the confidence floor, the
pitch fallback, and — with the vendored architecture — that the published
forward pass runs on the installed torch/torchaudio stack. No network.
"""
from __future__ import annotations

import types

import numpy as np
import pytest

from backend.app import gender_classifier
from backend.app import speaker_diarization


@pytest.fixture
def no_weights(monkeypatch, tmp_path):
    """Point the weights path at an empty dir and record any download."""
    monkeypatch.setattr(gender_classifier, 'weights_path', lambda: tmp_path / 'model.safetensors')
    downloads: list[tuple[str, str]] = []

    def fake_download(repo_id, filename, **kwargs):
        downloads.append((repo_id, filename))
        path = gender_classifier.weights_path()
        path.write_bytes(b'weights')

    monkeypatch.setattr('backend.app.hf_progress.download_file', fake_download)
    return downloads


# --- Classifier voting ------------------------------------------------------

def test_classify_speaker_windows_votes_over_a_batch(monkeypatch):
    """Windows are batched once; female probability means 'Female' over 0.7."""
    batches: list = []

    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            batches.append(batch.shape[0])
            return batch.new_tensor([[-5.0, 5.0], [-5.0, 4.0]])  # both female

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    windows = [np.zeros(32000, dtype=np.float32) for _ in range(3)]  # 2 s at 16 kHz
    result = gender_classifier.classify_speaker_windows(windows)
    assert result == {'gender': 'Female', 'confidence': 1.0}
    assert batches == [3]  # one batch, every window


def test_classify_returns_male_and_low_confidence_fallback(monkeypatch):
    class MaleModel(types.SimpleNamespace):
        def to(self): ...

    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            # logits nearly equal -> confidence below the floor
            return batch.new_tensor([[0.05, -0.05]])

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    result = gender_classifier.classify_speaker_windows([np.zeros(16000, dtype=np.float32)])
    assert result is None  # unsure -> caller keeps its fallback


def test_classifies_male_when_the_first_logit_wins(monkeypatch):
    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            return batch.new_tensor([[5.0, -5.0]])

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    result = gender_classifier.classify_speaker_windows([np.zeros(16000, dtype=np.float32)])
    assert result['gender'] == 'Male'


def test_short_and_missing_windows_are_not_a_signal(monkeypatch):
    assert gender_classifier.classify_speaker_windows([]) is None
    # A 0.25 s blip is below the minimum voiced length.
    assert gender_classifier.classify_speaker_windows([np.zeros(4000, dtype=np.float32)]) is None


def test_a_short_window_does_not_shrink_the_whole_batch(monkeypatch):
    """One sub-second window must not truncate every other window to its length."""
    shapes: list[tuple[int, ...]] = []

    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            shapes.append(tuple(batch.shape))
            return batch.new_tensor([[-5.0, 5.0]])

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    windows = [np.zeros(9600, dtype=np.float32),    # 0.6 s — used to shrink the batch to this
               np.zeros(32000, dtype=np.float32)]   # 2 s
    result = gender_classifier.classify_speaker_windows(windows)
    assert shapes == [(1, 32000)]  # the short window was dropped, the long one kept whole
    assert result == {'gender': 'Female', 'confidence': 1.0}


def test_coin_flip_windows_are_dropped_not_averaged(monkeypatch):
    """A contaminated window (music, effects) votes ~0.5; it must not dilute a clean vote."""

    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            # window 1: certain male speech; window 2: a coin-flip from noise
            return batch.new_tensor([[9.0, -9.0], [0.0, 0.0]])

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    result = gender_classifier.classify_speaker_windows(
        [np.zeros(32000, dtype=np.float32), np.zeros(32000, dtype=np.float32)])
    assert result == {'gender': 'Male', 'confidence': 1.0}


def test_all_unreliable_windows_are_an_honest_abstention(monkeypatch):
    """When every window is noise the vote returns None — the fallback decides."""

    class FakeModel:
        def to(self, device):
            return self

        def __call__(self, batch):
            return batch.new_tensor([[0.1, -0.1], [-0.05, 0.05]])

    monkeypatch.setattr(gender_classifier, '_model', None)
    monkeypatch.setattr(gender_classifier, '_get_model', lambda: FakeModel())
    result = gender_classifier.classify_speaker_windows(
        [np.zeros(32000, dtype=np.float32), np.zeros(32000, dtype=np.float32)])
    assert result is None


# --- Download ---------------------------------------------------------------

def test_download_happens_once_into_the_model_store(no_weights):
    assert gender_classifier.is_downloaded() is False
    assert gender_classifier.ensure_downloaded() is True
    assert gender_classifier.is_downloaded() is True
    assert no_weights == [
        ('JaesungHuh/voice-gender-classifier', 'model.safetensors'),
    ]
    # Second call: the file is already there, no network again.
    assert gender_classifier.ensure_downloaded() is True
    assert len(no_weights) == 1


# --- Diarization fallback logic ---------------------------------------------

def test_classifier_beats_the_pitch_threshold(monkeypatch):
    """A deep female voice reads 'Male' in F0 — the model corrects it."""
    monkeypatch.setattr(
        gender_classifier, 'classify_speaker_windows',
        lambda windows: {'gender': 'Female', 'confidence': 0.93},
    )
    pitches = [90.0] * 50  # below the pitch threshold: heuristic says Male
    result = speaker_diarization._classify_gender(pitches, [np.zeros(1)])
    assert result['gender'] == 'Female'
    assert result['gender_source'] == 'ecapa'
    assert result['gender_confidence'] == 0.93
    assert result['median_f0_hz'] == 90.0  # kept for diagnostics


def test_pitch_fallback_when_the_classifier_abstains():
    pitches = [90.0] * 50
    result = speaker_diarization._classify_gender(pitches, None)
    assert result == {'gender': 'Male', 'median_f0_hz': 90.0}


def test_no_pitch_and_no_classifier_is_unknown():
    result = speaker_diarization._classify_gender([], None)
    assert result == {'gender': None, 'median_f0_hz': None}


# --- Vendored architecture ---------------------------------------------------

def test_ecapa_forward_runs_on_the_installed_stack():
    """Random weights are fine: only the wiring is verified, not the accuracy."""
    torch = pytest.importorskip('torch')
    torchaudio = pytest.importorskip('torchaudio')  # noqa: F841 - the model imports it
    from backend.app.ecapa_gender import ECAPA_gender

    model = ECAPA_gender(C=1024)
    model.eval()
    with torch.no_grad():
        output = model(torch.zeros(1, 16000))
    assert output.shape == (1, 2)
    probabilities = torch.softmax(output, dim=1)
    assert pytest.approx(1.0, abs=1e-5) == float(probabilities.sum())


# --- Regression: each speaker cluster gets its own audio windows -------------

def test_assign_speakers_passes_each_clusters_own_voiced_windows(tmp_path, monkeypatch):
    """Regression: Speaker 1 must receive its own audio windows, not the final window of the film."""
    import sys

    sr = 16000
    # 0..2 s: Speaker 1 (+0.5); 2..4 s: Speaker 2 (-0.5)
    speaker1_audio = np.full(2 * sr, 0.5, dtype=np.float32)
    speaker2_audio = np.full(2 * sr, -0.5, dtype=np.float32)
    full_audio = np.concatenate([speaker1_audio, speaker2_audio])

    def fake_extract(_media, out_wav, _ffmpeg):
        import soundfile as sf

        sf.write(str(out_wav), full_audio, sr)

    class FakeEncoder:
        def __init__(self, device='cpu'):
            pass

        def embed_utterance(self, wav):
            # Orthogonal embeddings so Speaker 1 (+0.5) and Speaker 2 (-0.5) form two clusters.
            return np.array([1.0, 0.0], dtype=np.float32) if float(np.mean(wav)) >= 0 else np.array([0.0, 1.0], dtype=np.float32)

    fake_resemblyzer = types.ModuleType('resemblyzer')
    fake_resemblyzer.VoiceEncoder = FakeEncoder
    fake_resemblyzer.preprocess_wav = lambda wav, source_sr=16000: np.asarray(wav, dtype=np.float32)
    monkeypatch.setitem(sys.modules, 'resemblyzer', fake_resemblyzer)
    monkeypatch.setattr(speaker_diarization, '_extract_audio', fake_extract)
    monkeypatch.setattr(speaker_diarization, '_pitch_track', lambda wav, sr: None)
    monkeypatch.setattr(speaker_diarization, 'get_storage_dir', lambda _name: tmp_path)
    monkeypatch.setattr(gender_classifier, 'ensure_downloaded', lambda: True)

    def classify_by_sign(windows, sample_rate=16000):
        assert windows, 'expected voiced windows for the cluster'
        mean_val = float(np.mean([float(np.mean(w)) for w in windows]))
        return {'gender': 'Male' if mean_val > 0 else 'Female', 'confidence': 0.99}

    monkeypatch.setattr(gender_classifier, 'classify_speaker_windows', classify_by_sign)

    segments = [
        {'id': 's1', 'start': 0.0, 'end': 2.0, 'text': 'first'},
        {'id': 's2', 'start': 2.0, 'end': 4.0, 'text': 'second'},
    ]
    labels, genders = speaker_diarization.assign_speakers('movie.mp4', segments, 'ffmpeg')

    assert labels == ['Speaker 1', 'Speaker 2']
    assert genders['Speaker 1']['gender'] == 'Male'
    assert genders['Speaker 2']['gender'] == 'Female'


def test_open_audio_cache_decodes_once_for_batch_segment_classification(tmp_path, monkeypatch):
    """Batch per-line gender detection decodes the source once and slices each line from RAM."""
    import soundfile as sf

    sr = 16000
    full_audio = np.concatenate([
        np.full(2 * sr, 0.4, dtype=np.float32),   # 0..2 s -> Male
        np.full(2 * sr, -0.4, dtype=np.float32),  # 2..4 s -> Female
    ])
    media = tmp_path / 'voices.wav'
    sf.write(str(media), full_audio, sr)

    extract_calls = 0

    def counting_extract(src, out_wav, _ffmpeg):
        nonlocal extract_calls
        extract_calls += 1
        sf.write(str(out_wav), full_audio, sr)

    monkeypatch.setattr(speaker_diarization, '_extract_audio', counting_extract)
    monkeypatch.setattr(speaker_diarization, 'get_storage_dir', lambda _name: tmp_path)
    monkeypatch.setattr(gender_classifier, 'is_available', lambda: True)
    monkeypatch.setattr(gender_classifier, 'is_downloaded', lambda: True)

    def classify_by_sign(windows, sample_rate=16000):
        mean_val = float(np.mean([float(np.mean(w)) for w in windows]))
        return {'gender': 'Male' if mean_val > 0 else 'Female', 'confidence': 0.95}

    monkeypatch.setattr(gender_classifier, 'classify_speaker_windows', classify_by_sign)

    with speaker_diarization.open_audio_cache(str(media), 'ffmpeg'):
        g1 = speaker_diarization.classify_segment_gender(str(media), 0.0, 1.8, 'ffmpeg')
        g2 = speaker_diarization.classify_segment_gender(str(media), 2.1, 3.9, 'ffmpeg')
        g3 = speaker_diarization.classify_segment_gender(str(media), 0.2, 1.5, 'ffmpeg')

    assert extract_calls == 1, 'audio decoded once for the entire batch'
    assert (g1, g2, g3) == ('Male', 'Female', 'Male')
