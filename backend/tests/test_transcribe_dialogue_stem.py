"""Transcription listens to the separated dialogue stem when one exists."""
from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from backend.app import main


class _RecordingWhisper:
    def __init__(self, seen: list[str]) -> None:
        self._seen = seen

    def transcribe(self, file_path, progress_callback=None, should_cancel=None,
                   language=None, beam_size=5, word_timestamps=False):
        self._seen.append(str(file_path))
        return {
            'provider': 'Faster-Whisper', 'model': 'fake', 'language': 'en',
            'segments': [
                {'id': 'seg_1', 'start': 0.0, 'end': 1.5, 'speaker': 'Speaker 1', 'text': 'Hello.'},
            ],
            'source_file': str(file_path), 'cancelled': False, 'status': 'ok',
        }


def _setup(tmp_path, monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(main, 'DATA_ROOT', tmp_path / 'data')
    monkeypatch.setattr(main, 'FasterWhisperProvider', lambda: _RecordingWhisper(seen))
    monkeypatch.setattr(main.model_manager, 'selected_model_id', lambda: 'fake-model')
    monkeypatch.setattr(main.model_manager, 'ensure_selected_ready', lambda cb: ('fake-model', 'cpu'))
    media = tmp_path / 'movie.mp4'
    media.write_bytes(b'video')
    vocals = tmp_path / 'original-voices.wav'
    vocals.write_bytes(b'vocals')
    return seen, media, vocals


def test_transcribe_uses_separated_dialogue_stem_when_present(tmp_path, monkeypatch):
    seen, media, vocals = _setup(tmp_path, monkeypatch)
    pid = 'transcribe-with-stem'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'target_language': 'Khmer',
        'stems': {'voices': str(vocals)}, 'segments': [], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/transcribe', json={'project_id': pid})
        assert response.status_code == 200, response.text
        assert seen == [str(vocals)]
        assert response.json()['result']['source_file'] == str(media)
    finally:
        main.projects.pop(pid, None)


def test_transcribe_falls_back_to_raw_media_without_stems(tmp_path, monkeypatch):
    seen, media, _vocals = _setup(tmp_path, monkeypatch)
    pid = 'transcribe-no-stem'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:00:10', 'target_language': 'Khmer',
        'segments': [], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/transcribe', json={'project_id': pid})
        assert response.status_code == 200, response.text
        assert seen == [str(media)]
    finally:
        main.projects.pop(pid, None)


def test_chunked_transcribe_slices_separated_dialogue_stem(tmp_path, monkeypatch):
    seen, media, vocals = _setup(tmp_path, monkeypatch)
    chunk1 = tmp_path / 'chunk_0001.mkv'
    chunk2 = tmp_path / 'chunk_0002.mkv'
    chunk1.write_bytes(b'c1')
    chunk2.write_bytes(b'c2')
    sliced_calls: list[tuple[str, float, float | None]] = []

    def fake_slice(ffmpeg: str, source: str, dest: Path, start: float, duration: float | None) -> bool:
        sliced_calls.append((source, start, duration))
        dest.write_bytes(b'sliced-wav')
        return True

    monkeypatch.setattr(main, 'find_media_tool', lambda name: 'ffmpeg')
    monkeypatch.setattr(main, '_slice_audio_chunk', fake_slice)

    pid = 'transcribe-chunked-stem'
    main.projects[pid] = {
        'id': pid, 'name': pid, 'mode': 'DUB', 'media_path': str(media),
        'duration': '00:04:00', 'target_language': 'Khmer',
        'stems': {'voices': str(vocals)},
        'chunks': [
            {'index': 1, 'start': 0.0, 'duration': 120.0, 'path': str(chunk1)},
            {'index': 2, 'start': 120.0, 'duration': 120.0, 'path': str(chunk2)},
        ],
        'segments': [], 'audio_segments': [],
    }
    try:
        response = TestClient(main.app).post('/api/process/transcribe', json={'project_id': pid})
        assert response.status_code == 200, response.text
        assert sliced_calls == [(str(vocals), 0.0, 120.0), (str(vocals), 120.0, 120.0)]
        assert all(path.endswith('.wav') for path in seen)
        # Temporary sliced vocal chunks are cleaned up after transcription finishes.
        assert not (tmp_path / 'data' / pid / 'stems' / 'transcribe-chunks').exists()
    finally:
        main.projects.pop(pid, None)
