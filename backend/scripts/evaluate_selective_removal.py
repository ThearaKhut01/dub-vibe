"""Real-audio evaluation for selective dialogue removal (Steps 1-6).

Builds a controlled stereo timeline from real generated speech + music/SFX +
emotional vocalizations, runs the real HTDemucs separator and the real
Faster-Whisper model installed on this machine, then measures:

  * dialogue suppression in the preserved-vocalization layer
  * emotional vocalization recall + waveform retention
  * lexical speech leakage into the preserved layer (Whisper re-transcription)
  * background-stem integrity and sample/timeline synchronization

Run:
  .venv\\Scripts\\python.exe -m backend.scripts.evaluate_selective_removal
Options:
  --seconds 12            timeline length (auto-extended to fit clips)
  --report path.json      where to write the JSON report
  --keep-temp             keep generated fixtures
  --skip-models           run only fixture + DSP evaluation (no Demucs/Whisper)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

from backend.app import vocal_events

SR = 44100


def _db(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def _resample_to(samples: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    if sr_in == sr_out:
        return samples.astype(np.float32)
    from math import gcd

    g = gcd(int(sr_in), int(sr_out))
    up, down = sr_out // g, sr_in // g
    return resample_poly(samples, up, down, axis=0).astype(np.float32)


def _to_stereo(samples: np.ndarray, sr_in: int) -> np.ndarray:
    data = _resample_to(samples, sr_in, SR)
    if data.ndim == 1:
        data = np.stack([data, data], axis=1)
    elif data.shape[1] == 1:
        data = np.repeat(data, 2, axis=1)
    return data.astype(np.float32)


def _load_audio(path: Path) -> np.ndarray:
    data, sr = sf.read(str(path), dtype='float32', always_2d=True)
    return _to_stereo(data, sr)


def _sapi_tts(text: str, voice: str, out_wav: Path, tmp: Path) -> bool:
    """Generate real speech with the Windows SAPI voice (offline)."""
    script = tmp / f'tts_{voice.replace(" ", "_")}.ps1'
    escaped = text.replace("'", "''")
    script.write_text(
        "Add-Type -AssemblyName System.Speech\n"
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer\n"
        f"try {{ $s.SelectVoice('{voice}') }} catch {{ }}\n"
        f"$s.SetOutputToWaveFile('{str(out_wav)}')\n"
        f"$s.Speak('{escaped}')\n"
        "$s.Dispose()\n",
        encoding='utf-8',
    )
    try:
        result = subprocess.run(
            ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', str(script)],
            capture_output=True, text=True, timeout=60,
        )
    except Exception:
        return False
    return result.returncode == 0 and out_wav.is_file() and out_wav.stat().st_size > 44


def _synth_music_sfx(seconds: float) -> tuple[np.ndarray, np.ndarray]:
    """Synth soundtrack: chord pad + drum groove (music), thud + whoosh (SFX)."""
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float64) / SR
    rng = np.random.default_rng(42)

    # Chord progression (I - vi - IV - V style) with slow tremolo.
    chords = [(220.0, 277.2, 329.6), (196.0, 246.9, 293.7),
              (174.6, 220.0, 261.6), (196.0, 246.9, 329.6)]
    pad = np.zeros(n, dtype=np.float64)
    for index in range(4):
        s = int(index * seconds / 4 * SR)
        e = int((index + 1) * seconds / 4 * SR)
        if s >= n:
            break
        tt = t[s:e] - t[s]
        chord = sum(np.sin(2 * np.pi * f * tt) for f in chords[index])
        env = np.minimum(1.0, np.minimum(np.arange(e - s), np.arange(e - s)[::-1]) / (SR * 0.15))
        pad[s:e] += 0.16 * env * chord * (0.75 + 0.25 * np.sin(2 * np.pi * 0.4 * tt))

    # Drum groove: kick (60 Hz falling sine) + snare-ish noise on alternate beats.
    drums = np.zeros(n, dtype=np.float64)
    beat = 0.5
    step = int(beat * SR)
    for start in range(0, n - step, step):
        idx = start // step
        seg = np.arange(min(step, n - start)) / SR
        if idx % 2 == 0:
            kick = np.sin(2 * np.pi * (58.0 + 40.0 * np.exp(-seg * 28.0)) * seg) * np.exp(-seg * 18.0)
            drums[start:start + seg.size] += 0.28 * kick
        else:
            noise = rng.standard_normal(seg.size) * np.exp(-seg * 35.0)
            drums[start:start + seg.size] += 0.14 * noise

    bass_notes = [110.0, 98.0, 87.3, 98.0]
    bass = np.zeros(n, dtype=np.float64)
    for index in range(4):
        s = int(index * seconds / 4 * SR)
        e = min(n, int((index + 1) * seconds / 4 * SR))
        if s >= n:
            break
        tt = np.arange(e - s) / SR
        bass[s:e] += 0.16 * np.sin(2 * np.pi * bass_notes[index] * tt)

    music = np.stack([pad + drums * 0.7 + bass, pad + drums + bass], axis=1)

    # SFX stem: a low thud at 0.3s and a whoosh around 0.9s (not in dialogue).
    sfx = np.zeros((n, 2), dtype=np.float64)
    thud = np.sin(2 * np.pi * 70.0 * t[:int(SR * 0.35)]) * np.exp(-t[:int(SR * 0.35)] * 9.0)
    at = int(0.25 * SR)
    for ch in range(2):
        sfx[at:at + thud.size, ch] += 0.35 * thud
    whoosh_n = int(0.5 * SR)
    wn = t[:whoosh_n] / 0.5
    whoosh = rng.standard_normal(whoosh_n) * np.sin(np.pi * wn) ** 2
    at2 = int(0.65 * SR)
    for ch in range(2):
        sfx[at2:at2 + whoosh_n, ch] += 0.10 * whoosh
    peak = max(float(np.abs(music).max()), float(np.abs(sfx).max()), 1e-6)
    if peak > 0.6:
        music *= 0.6 / peak
        sfx *= 0.6 / peak
    return music.astype(np.float32), sfx.astype(np.float32)


def _synth_scream(seconds: float = 1.5) -> np.ndarray:
    n = int(round(seconds * SR))
    t = np.arange(n, dtype=np.float64) / SR
    f0 = 420.0 + 360.0 * (t / seconds) ** 0.8 + 18.0 * np.sin(2 * np.pi * 6.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / SR
    # Bright harmonic stack + breath noise = sustained scream-like vowel.
    voice = sum(np.sin(k * phase) / (k ** 0.65) for k in range(1, 14))
    noise = np.random.default_rng(9).standard_normal(n)
    env = np.minimum(1.0, np.minimum(np.arange(n), np.arange(n)[::-1]) / (SR * 0.06))
    env *= 0.75 + 0.25 * np.sin(2 * np.pi * 5.2 * t)
    signal = (0.55 * voice + 0.10 * noise) * env
    return (signal / max(1e-9, np.abs(signal).max()) * 0.62).astype(np.float32)


def _synth_laugh(seconds: float = 1.0) -> np.ndarray:
    n = int(round(seconds * SR))
    out = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(15)
    for i in range(5):
        start = int((0.04 + i * 0.17) * SR)
        length = int(0.11 * SR)
        if start + length > n:
            break
        tt = np.arange(length) / SR
        f0 = 190.0 - 9.0 * i
        pulse = sum(np.sin(2 * np.pi * f0 * k * tt) / k for k in range(1, 7))
        env = np.sin(np.pi * tt / tt[-1]) ** 1.4
        out[start:start + length] += (pulse * env) * (0.9 - 0.1 * i)
    out += rng.standard_normal(n) * 0.01
    return (out / max(1e-9, np.abs(out).max()) * 0.42).astype(np.float32)


def _synth_gasp(seconds: float = 0.18) -> np.ndarray:
    n = int(round(seconds * SR))
    rng = np.random.default_rng(23)
    noise = rng.standard_normal(n)
    t = np.arange(n) / SR
    env = np.sin(np.pi * t / seconds) ** 1.2
    # Emphasise upper-mid breath band.
    from scipy.signal import butter, sosfilt

    sos = butter(2, [700, 5200], btype='bandpass', fs=SR, output='sos')
    filtered = sosfilt(sos, noise)
    out = filtered * env
    return (out / max(1e-9, np.abs(out).max()) * 0.30).astype(np.float32)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _whisper_segments(wav_path: Path, model_dir: Path) -> list[dict]:
    from faster_whisper import WhisperModel

    model = WhisperModel(str(model_dir), device='cpu', compute_type='int8')
    segments, _info = model.transcribe(
        str(wav_path),
        vad_filter=True,
        vad_parameters={'min_silence_duration_ms': 350, 'speech_pad_ms': 120},
        beam_size=5,
        language='en',
        word_timestamps=True,
    )
    result: list[dict] = []
    for seg in segments:
        words = [
            {'start': float(w.start), 'end': float(w.end), 'word': w.word,
             'probability': float(getattr(w, 'probability', 0.8) or 0.8)}
            for w in (seg.words or [])
        ]
        result.append({
            'start': float(seg.start), 'end': float(seg.end),
            'text': (seg.text or '').strip(), 'words': words,
        })
    return result


def _place(track: np.ndarray, clip: np.ndarray, start_s: float) -> tuple[float, float]:
    at = int(round(start_s * SR))
    if at + clip.shape[0] > track.shape[0]:
        raise ValueError('clip does not fit in timeline')
    track[at:at + clip.shape[0]] += clip
    return start_s, start_s + clip.shape[0] / SR


def _rms(signal: np.ndarray) -> float:
    if signal.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(signal.astype(np.float64) ** 2)))


def build_fixture(tmp: Path) -> dict:
    """Create real-speech dialogue clips + synthetic music/SFX/vocalizations."""
    voices_dir = Path(__file__).resolve().parent.parent / 'assets' / 'voices' / 'khmer'
    clips: list[tuple[str, np.ndarray]] = []
    # Prefer real TTS speech (clear English for Whisper), fall back to bundled
    # real Khmer human voice samples if SAPI is unavailable.
    sapi_sentences = [
        ('Microsoft David Desktop', 'Hello there, it is good to see you again today.'),
        ('Microsoft Zira Desktop', 'Please close the door and come inside right now.'),
    ]
    for index, (voice, text) in enumerate(sapi_sentences):
        out = tmp / f'speech_{index}.wav'
        if _sapi_tts(text, voice, out, tmp):
            clips.append((f'sapi:{voice}', _load_audio(out)))
    if not clips:
        for name in ('khmer_male.wav', 'khmer_female.wav'):
            path = voices_dir / name
            if path.is_file():
                clips.append((name, _load_audio(path)))
    if not clips:
        # Last-resort synthetic speech-like bursts so the harness still runs.
        for index in range(2):
            n = int(2.0 * SR)
            t = np.arange(n) / SR
            f0 = 130.0 + 15.0 * np.sin(2 * np.pi * 2.2 * t)
            phase = 2 * np.pi * np.cumsum(f0) / SR
            sig = sum(np.sin(k * phase) / k for k in range(1, 9))
            sig *= 0.45 * (0.55 + 0.45 * np.sin(2 * np.pi * 4.0 * t) ** 2)
            clips.append((f'synthetic_speech_{index}', np.repeat(sig[:, None], 2, axis=1).astype(np.float32)))

    scream = _synth_scream(1.5)
    laugh = _synth_laugh(1.0)
    gasp = _synth_gasp(0.18)

    # Layout is derived from the real clip lengths so nothing overlaps:
    # speech 1 -> speech 2 -> scream -> laugh -> gasp, with natural gaps.
    durations = [c.shape[0] / SR for _n, c in clips]
    dialogue1_at = 1.0
    dialogue2_at = dialogue1_at + durations[0] + 0.7
    scream_at = dialogue2_at + durations[1] + 0.8
    laugh_at = scream_at + 1.5 + 0.6
    gasp_at = laugh_at + 1.0 + 0.5
    total = max(12.0, gasp_at + 0.18 + 1.0)

    vocals = np.zeros((int(round(total * SR)), 2), dtype=np.float32)
    vocals += (np.random.default_rng(3).standard_normal(vocals.shape) * 1e-4).astype(np.float32)
    def stereo(clip: np.ndarray) -> np.ndarray:
        return np.repeat(clip[:, None], 2, axis=1) if clip.ndim == 1 else clip
    dialogue_spans = [
        _place(vocals, stereo(clips[0][1]), dialogue1_at),
        _place(vocals, stereo(clips[1][1]), dialogue2_at),
    ]
    vocalization_spans = {
        'scream': _place(vocals, stereo(scream), scream_at),
        'laugh': _place(vocals, stereo(laugh), laugh_at),
        'gasp': _place(vocals, stereo(gasp), gasp_at),
    }
    music, sfx = _synth_music_sfx(total)
    mix = vocals + music + sfx
    peak = float(np.abs(mix).max())
    scale = 0.92 / peak if peak > 0.92 else 1.0
    mix *= scale
    vocals *= scale
    music *= scale
    sfx *= scale
    mix_path = tmp / 'mix.wav'
    sf.write(str(mix_path), mix, SR, subtype='FLOAT')
    return {
        'mix_path': mix_path,
        'total': total,
        'dialogue_spans': dialogue_spans,
        'vocalization_spans': vocalization_spans,
        'clips': [name for name, _ in clips],
        'music': music,
        'sfx': sfx,
        'vocals_reference': vocals,
    }


def _overlap_ratio(a0: float, a1: float, b0: float, b1: float) -> float:
    overlap = max(0.0, min(a1, b1) - max(a0, b0))
    return overlap / max(1e-6, min(a1 - a0, b1 - b0))


def _xcorr_lag(reference: np.ndarray, rendered: np.ndarray, max_lag: int = 2205) -> tuple[int, float]:
    a = reference.astype(np.float64)
    b = rendered.astype(np.float64)
    if a.size == 0 or b.size == 0 or a.size != b.size:
        return 0, 0.0
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.sum(a * a) * np.sum(b * b))) + 1e-12
    corr = np.correlate(a, b, mode='full') / denom
    mid = a.size - 1
    max_lag = min(max_lag, max(0, a.size - 1))
    window = corr[mid - max_lag:mid + max_lag + 1]
    best_index = int(np.argmax(window))
    return best_index - max_lag, float(window[best_index])


def run_evaluation(tmp: Path, skip_models: bool = False) -> dict:
    fixture = build_fixture(tmp)
    report: dict = {'fixture': {
        'total_seconds': round(fixture['total'], 3),
        'dialogue_spans': [[round(s, 3), round(e, 3)] for s, e in fixture['dialogue_spans']],
        'vocalization_spans': {k: [round(s, 3), round(e, 3)] for k, (s, e) in fixture['vocalization_spans'].items()},
        'speech_sources': fixture['clips'],
    }}
    if skip_models:
        voices_path = tmp / 'reference_voices.wav'
        sf.write(str(voices_path), fixture['vocals_reference'], SR, subtype='FLOAT')
        transcription: list[dict] = []
        for s, e in fixture['dialogue_spans']:
            transcription.append({'start': s, 'end': e, 'text': 'ground truth dialogue', 'words': [
                {'start': s, 'end': e, 'word': 'dialogue', 'probability': 0.99}]})
        stems = {'vocals': voices_path}
    else:
        from backend.app import demucs_local

        out_dir = tmp / 'demucs'
        t0 = time.perf_counter()
        stems = demucs_local.separate_track(fixture['mix_path'], out_dir)
        demucs_seconds = time.perf_counter() - t0
        voices_path = stems.get('vocals')
        if not voices_path or not Path(voices_path).is_file():
            raise RuntimeError('Demucs did not produce a vocals stem')
        report['demucs'] = {
            'seconds': round(demucs_seconds, 2),
            'stems': {name: str(path) for name, path in stems.items()},
            'sample_counts': {name: int(sf.info(str(path)).frames) for name, path in stems.items()},
            'float32_all': all(sf.info(str(path)).subtype == 'FLOAT' for path in stems.values()),
        }
        whisper_dir = Path(os.environ.get('LOCALAPPDATA', str(Path.home() / 'AppData/Local'))) / \
            'DubVibe Studio' / 'models' / 'faster-whisper' / 'small'
        if not (whisper_dir / 'model.bin').is_file():
            raise RuntimeError(f'Faster-Whisper small not installed at {whisper_dir}')
        t0 = time.perf_counter()
        transcription = _whisper_segments(Path(voices_path), whisper_dir)
        report['whisper'] = {
            'seconds': round(time.perf_counter() - t0, 2),
            'segments': transcription,
        }

    bed_before = {}
    for name in ('drums', 'bass', 'other'):
        path = stems.get(name)
        if path and Path(path).is_file():
            bed_before[name] = _sha256(Path(path))

    t0 = time.perf_counter()
    analysis = vocal_events.analyze_vocal_track(voices_path, transcription)
    events = vocal_events.json_events(analysis['events'])
    nonverbal_path = tmp / 'original-nonverbal.wav'
    render = vocal_events.render_nonverbal_stem(voices_path, events, nonverbal_path)
    report['analysis'] = {
        'seconds': round(time.perf_counter() - t0, 2),
        'events': events,
        'sample_rate': analysis['sample_rate'],
        'num_samples': analysis['num_samples'],
        'render': render,
    }

    voices_data, voices_sr = sf.read(str(voices_path), dtype='float32', always_2d=True)
    rendered_data, rendered_sr = sf.read(str(nonverbal_path), dtype='float32', always_2d=True)
    mono_voices = voices_data.mean(axis=1)
    mono_rendered = rendered_data.mean(axis=1)

    def span_rms(data: np.ndarray, start: float, end: float) -> float:
        a = max(0, int(round(start * SR)))
        b = min(data.shape[0], int(round(end * SR)))
        return _rms(data[a:b, 0])

    dialog_suppression = []
    for s, e in fixture['dialogue_spans']:
        v = span_rms(voices_data, s, e)
        r = span_rms(rendered_data, s, e)
        dialog_suppression.append({
            'span': [round(s, 3), round(e, 3)],
            'voices_rms_db': round(_db(v), 2),
            'nonverbal_rms_db': round(_db(r), 2),
            'suppression_db': round(_db(v) - _db(r), 2),
        })
    report['dialogue_removal'] = dialog_suppression

    vocal_metrics: dict[str, dict] = {}
    for label, (s, e) in fixture['vocalization_spans'].items():
        matching = [ev for ev in events if _overlap_ratio(ev['start'], ev['end'], s, e) >= 0.5]
        inner_s, inner_e = s + 0.08, e - 0.08
        a, b = int(round(inner_s * SR)), int(round(inner_e * SR))
        ref = mono_voices[a:b]
        got = mono_rendered[a:b]
        ref_rms = _rms(ref)
        got_rms = _rms(got)
        corr = float(np.corrcoef(ref, got)[0, 1]) if ref.size and got.size and ref.std() > 0 and got.std() > 0 else 0.0
        # Timing lag is only meaningful when the event actually exists in the
        # preserved layer; an all-zero region would otherwise correlate anywhere.
        lag: int | None = None
        if matching and got_rms > 1e-9:
            lag, _peak_corr = _xcorr_lag(ref, got, max_lag=int(0.05 * SR))
        vocal_metrics[label] = {
            'span': [round(s, 3), round(e, 3)],
            'detected': bool(matching),
            'events': [ev['id'] for ev in matching],
            'retention_ratio': round(got_rms / max(ref_rms, 1e-12), 4),
            'energy_retention_db': round(_db(got_rms) - _db(ref_rms), 2),
            'waveform_correlation': round(corr, 5),
            'sync_lag_samples': None if lag is None else int(lag),
            'types': sorted({ev['type'] for ev in matching}),
        }
    report['vocalization_preservation'] = vocal_metrics

    # Full-chain check: what the export actually mixes is the bed
    # (music: drums+bass, sfx: other) plus the preserved nonverbal layer.
    # A vocalization Demucs placed in the SFX bed is still preserved there.
    bed_paths = [stems.get(name) for name in ('drums', 'bass', 'other')]
    if all(path and Path(path).is_file() for path in bed_paths):
        bed_sum = None
        for path in bed_paths:
            stem_data, _ = sf.read(str(path), dtype='float32', always_2d=True)
            bed_sum = stem_data if bed_sum is None else bed_sum + stem_data[:bed_sum.shape[0]]
        n = min(bed_sum.shape[0], rendered_data.shape[0])
        export_audio = bed_sum[:n] + rendered_data[:n]
        mix_audio, _ = sf.read(str(fixture['mix_path']), dtype='float32', always_2d=True)
        m = min(n, mix_audio.shape[0])

        def export_ratio(s: float, e: float) -> float:
            a = max(0, int(round(s * SR)))
            b = min(m, int(round(e * SR)))
            return round(_rms(export_audio[a:b]) / max(_rms(mix_audio[a:b]), 1e-12), 4)

        report['export_mix_energy_ratio'] = {
            'vocalizations': {
                label: export_ratio(s, e)
                for label, (s, e) in fixture['vocalization_spans'].items()
            },
            'dialogue': {
                str([round(s, 3), round(e, 3)]): export_ratio(s, e)
                for s, e in fixture['dialogue_spans']
            },
        }

    detected_metrics = [m for m in vocal_metrics.values() if m['detected']]
    export_ratios = {
        label: ratio
        for label, ratio in (report.get('export_mix_energy_ratio') or {}).get('vocalizations', {}).items()
    }
    full_chain = []
    for label, m in vocal_metrics.items():
        via_layer = m['detected'] and m['retention_ratio'] >= 0.9
        via_bed = export_ratios.get(label, 0.0) >= 0.9
        full_chain.append(via_layer or via_bed)
    report['summary'] = {
        'event_recall_in_vocal_stem': round(len(detected_metrics) / max(1, len(vocal_metrics)), 3),
        'mean_dialogue_suppression_db': round(
            sum(d['suppression_db'] for d in dialog_suppression) / max(1, len(dialog_suppression)), 2),
        'min_event_retention_ratio': round(
            min((m['retention_ratio'] for m in detected_metrics), default=0.0), 4),
        'max_abs_sync_lag_samples': int(max((abs(m['sync_lag_samples']) for m in detected_metrics), default=0)),
        'full_chain_preservation_rate': round(sum(full_chain) / max(1, len(full_chain)), 3),
        'min_export_mix_energy_ratio': round(min(export_ratios.values()), 4) if export_ratios else None,
        'event_count': len(events),
        'samples_match': int(voices_data.shape[0]) == int(rendered_data.shape[0]) and int(voices_sr) == int(rendered_sr),
    }
    report['sync_and_integrity'] = {
        'voices_samples': int(voices_data.shape[0]),
        'rendered_samples': int(rendered_data.shape[0]),
        'sample_rate': int(voices_sr),
        'rendered_sample_rate': int(rendered_sr),
        'bed_stems_unchanged': all(
            _sha256(Path(stems[name])) == bed_before[name]
            for name in bed_before
        ),
    }

    if not skip_models:
        try:
            again = _whisper_segments(nonverbal_path, whisper_dir)
            lexical_words: list[str] = []
            for seg in again:
                for tok in seg['text'].split():
                    cleaned = ''.join(ch for ch in tok.lower() if ch.isalpha() or ch == "'")
                    if cleaned and not vocal_events.is_nonlexical_token(cleaned):
                        lexical_words.append(cleaned)
            report['nonverbal_retranscription'] = {
                'segments': again,
                'lexical_words_remaining': lexical_words,
            }
        except Exception as error:  # noqa: BLE001
            report['nonverbal_retranscription'] = {'error': str(error)}
    return report


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument('--report', default=None)
    parser.add_argument('--keep-temp', action='store_true')
    parser.add_argument('--skip-models', action='store_true')
    args = parser.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix='dubvibe-vocal-eval-'))
    try:
        report = run_evaluation(tmp, skip_models=args.skip_models)
        text = json.dumps(report, ensure_ascii=False, indent=2)
        if args.report:
            Path(args.report).write_text(text, encoding='utf-8')
        print(text)
    finally:
        if not args.keep_temp:
            shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
