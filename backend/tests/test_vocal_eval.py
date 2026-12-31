"""Automated evaluation of Steps 1-6 selective dialogue removal (DSP path).

Uses the same fixture builder as backend.scripts.evaluate_selective_removal,
without loading Demucs/Whisper, so it runs fast in the normal test suite and
locks the quality thresholds that the real-model harness also reports on.
"""
from __future__ import annotations

from backend.scripts import evaluate_selective_removal as eval_harness


def test_selective_removal_synthetic_evaluation_meets_thresholds(tmp_path):
    report = eval_harness.run_evaluation(tmp_path, skip_models=True)
    summary = report['summary']

    assert report['fixture']['speech_sources'], 'real speech clips must be available'
    assert summary['event_count'] == 3, report['analysis']['events']
    assert summary['event_recall_in_vocal_stem'] == 1.0
    assert summary['min_event_retention_ratio'] >= 0.99
    assert summary['mean_dialogue_suppression_db'] >= 100.0
    assert summary['max_abs_sync_lag_samples'] == 0
    assert summary['samples_match'] is True

    removal = report['dialogue_removal']
    assert len(removal) == 2
    assert all(item['suppression_db'] >= 100.0 for item in removal)

    vocal = report['vocalization_preservation']
    for label in ('scream', 'laugh', 'gasp'):
        assert vocal[label]['detected'] is True, label
        assert vocal[label]['waveform_correlation'] >= 0.99, label
        assert vocal[label]['sync_lag_samples'] == 0, label

    assert report['sync_and_integrity']['bed_stems_unchanged'] is True
    assert report['sync_and_integrity']['voices_samples'] == report['sync_and_integrity']['rendered_samples']
