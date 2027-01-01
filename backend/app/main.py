from __future__ import annotations

import asyncio
import contextlib
import logging
import math
import random
import re
import threading
import uuid
import json
import os
import sqlite3
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

# Keep the HuggingFace hub cache (Demucs separation weights) inside the shared
# model store instead of ~/.cache — must happen before huggingface_hub imports.
from backend.app.providers import models_root as _models_root

os.environ.setdefault('HF_HUB_CACHE', str(_models_root() / 'huggingface'))


def _register_nvidia_dll_dirs() -> None:
    """Make cuBLAS/cuDNN/cudart DLLs visible to CTranslate2 and llama.cpp.

    Without this, faster-whisper falls back to CPU even on machines with an
    NVIDIA GPU, and the CUDA llama.dll fails to load, because Windows cannot
    locate the CUDA runtime DLLs next to those packages.
    """
    bases = [Path(sys.prefix) / 'Lib' / 'site-packages']
    meipass = getattr(sys, '_MEIPASS', None)
    if meipass:
        bases.append(Path(meipass))

    dll_dirs: list[Path] = []
    for base in bases:
        for dll_dir in base.glob('nvidia/*/bin'):
            if dll_dir.is_dir():
                dll_dirs.append(dll_dir)
        torch_lib = base / 'torch' / 'lib'  # torch ships cudart/cublas for llama.dll
        if torch_lib.is_dir():
            dll_dirs.append(torch_lib)

    for dll_dir in dll_dirs:
        os.add_dll_directory(str(dll_dir))
        os.environ['PATH'] = str(dll_dir) + os.pathsep + os.environ.get('PATH', '')


_register_nvidia_dll_dirs()

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, StreamingResponse
from urllib.parse import quote

from backend.app.chunking import SmartChunkEngine, format_timestamp, merge_split_sentences, split_subtitle_cues
from backend.app import acting, api_events, api_keys, chrome_profiles, cuda_pack, export_design, gemini_web, model_manager, online_providers, sensevoice_local, speaker_diarization, translation_memory, tts_service, voxcpm_local, voxcpm_onnx
from backend.app import segment_tts
from backend.app import ocr_subs
from backend.app.models import ProjectRequest, ProjectSummary, ProviderSettings, ProcessingRequest, SegmentSplit, SegmentUpdate, VocalEventCorrection, WorkflowProgress
from backend.app.providers import (
    BROWSER_TRANSLATION_ENGINES,
    EDGE_LANGUAGE_VOICES,
    FasterWhisperProvider,
    HybridTranslationProvider,
    StrictVoiceLock,
    TRANSLATION_CONTEXT_LINES,
    VoiceCatalog,
    _resolve_lang_code,
    _translation_script_ok,
    accepts_keyword_argument,
    foreign_script_leaks,
    segment_gender_hint,
    edge_fast_enabled,
    edge_gender_voice,
    edge_proxies,
    edge_voice_options,
    get_app_root,
    get_provider_status,
    get_storage_dir,
    resolve_voice_lock,
    split_translation_batches,
    _text_snippet,
    _text_speakable,
    _using_mock_edge_tts,
    SpeechRateLimitedError,
    UnspeakableTextError,
)

app = FastAPI(title='DubVibe Studio API', version='0.1.0')

# The API is unauthenticated and bound to localhost, so only accept the origins
# the app itself runs from (Vite dev server and the Tauri webview).
ALLOWED_ORIGINS = [
    'http://localhost:5173',
    'http://127.0.0.1:5173',
    'http://tauri.localhost',
    'https://tauri.localhost',
    'tauri://localhost',
]
extra_origins = os.environ.get('DUBVIBE_ALLOWED_ORIGINS')
if extra_origins:
    ALLOWED_ORIGINS.extend(origin.strip() for origin in extra_origins.split(',') if origin.strip())

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=['*'],
    allow_headers=['*'],
)

_LOOPBACK_HOSTS = frozenset({'localhost', '127.0.0.1', '::1', '[::1]', 'testserver'})
_MUTATING_METHODS = frozenset({'POST', 'PUT', 'PATCH', 'DELETE'})


@app.middleware('http')
async def _local_security_guard(request: Request, call_next):
    """Block DNS-rebinding Host headers and cross-origin mutating requests."""
    raw_host = (request.headers.get('host') or '').strip().lower()
    if raw_host:
        if raw_host.startswith('['):
            hostname = raw_host.split(']', 1)[0] + ']'
        else:
            hostname = raw_host.split(':', 1)[0]
        if hostname and hostname not in _LOOPBACK_HOSTS:
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=403, content={'detail': 'Forbidden host header'})
    if request.method in _MUTATING_METHODS:
        origin = (request.headers.get('origin') or '').strip()
        if origin and origin not in ALLOWED_ORIGINS:
            from fastapi.responses import JSONResponse

            return JSONResponse(status_code=403, content={'detail': 'Forbidden request origin'})
    return await call_next(request)


DATA_ROOT = get_storage_dir('data')
PROJECT_DB = DATA_ROOT / 'projects.sqlite3'
projects: dict[str, dict[str, Any]] = {}
_PROJECTS_LOCK = threading.RLock()
_PROJECT_DB_INITIALIZED: set[str] = set()
active_connections: list[WebSocket] = []
_transcribe_cancelled: set[str] = set()
_tts_cancelled: set[str] = set()
chunk_engine = SmartChunkEngine()

# Dub (voice generation). Lines are spoken by a small pool of workers at once —
# each one is a voice-engine request — and the project file, one large JSON
# document for a long film, is only rewritten every so often while they run.
TTS_CONCURRENCY = 3
TTS_SMART_WAIT_SCHEDULE = (15.0, 30.0, 45.0, 60.0, 90.0)
TTS_SMART_WAIT_TICK_SECONDS = 1.0
TTS_SAVE_EVERY_LINES = 50
TTS_SAVE_MIN_INTERVAL = 5.0
TTS_PROGRESS_EVERY_LINES = 5


@contextlib.contextmanager
def _open_project_db():
    """Open PROJECT_DB with WAL mode + guaranteed close (prevents Windows handle leaks)."""
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    db_key = str(PROJECT_DB)
    connection = sqlite3.connect(PROJECT_DB, timeout=30.0)
    try:
        if db_key not in _PROJECT_DB_INITIALIZED:
            try:
                connection.execute('PRAGMA journal_mode=WAL')
                connection.execute('PRAGMA synchronous=NORMAL')
            except sqlite3.Error:
                pass
            connection.execute('CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL)')
            connection.commit()
            _PROJECT_DB_INITIALIZED.add(db_key)
        with connection:
            yield connection
    finally:
        connection.close()


def persist_project(project_id: str) -> None:
    with _PROJECTS_LOCK:
        project = projects.get(project_id)
        if project is None:
            return
        serialized = json.dumps(project, ensure_ascii=False)
        with _open_project_db() as connection:
            connection.execute(
                'INSERT INTO projects (id, data) VALUES (?, ?) '
                'ON CONFLICT(id) DO UPDATE SET data = excluded.data',
                (project_id, serialized),
            )


def load_projects() -> None:
    if not PROJECT_DB.is_file():
        return
    with _PROJECTS_LOCK:
        with _open_project_db() as connection:
            connection.execute('CREATE TABLE IF NOT EXISTS projects (id TEXT PRIMARY KEY, data TEXT NOT NULL)')
            for project_id, payload in connection.execute('SELECT id, data FROM projects'):
                try:
                    project = json.loads(payload)
                    media_path = project.get('media_path')
                    project['has_media'] = bool(media_path and Path(media_path).is_file())
                    projects[project_id] = project
                except (TypeError, json.JSONDecodeError):
                    continue


with _open_project_db():
    pass
load_projects()
# One-time: move models from the old per-install locations into the shared
# %LOCALAPPDATA%\DubVibe Studio\models store used by web + desktop.
model_manager.migrate_legacy_models()
# GPU Acceleration Pack (if downloaded): register its DLL folder so
# ctranslate2 can load cuBLAS/cuDNN when running Whisper on the GPU.
cuda_pack.activate_dll_search_path()
# VoxCPM2 ONNX GPU Runtime (if downloaded): route `onnxruntime` to its CUDA
# build before anything imports onnxruntime.
try:
    from . import onnx_gpu_pack

    onnx_gpu_pack.activate()
except Exception:  # noqa: BLE001 - GPU runtime is optional
    pass


def find_media_tool(name: str) -> str | None:
    """Find media tool (ffmpeg, ffprobe) in app bundle, app directory, or system PATH."""
    executable = f'{name}.exe' if os.name == 'nt' else name

    # 1. PyInstaller onefile temporary extraction directory
    bundle_root = getattr(sys, '_MEIPASS', None)
    if bundle_root:
        bundled_path = Path(bundle_root) / executable
        if bundled_path.is_file():
            return str(bundled_path)

    # 2. Check next to running executable (sidecar binary directory)
    if getattr(sys, 'frozen', False):
        exe_dir = Path(sys.executable).resolve().parent
        candidate = exe_dir / executable
        if candidate.is_file():
            return str(candidate)

    # 3. Check within application installation directory structure
    app_root = get_app_root()
    search_dirs = [
        app_root / 'tools' / 'ffmpeg' / 'bin',
        app_root / 'tools' / 'ffmpeg',
        app_root / 'tools',
        app_root / 'resources' / 'ffmpeg' / 'bin',
        app_root / 'resources' / 'ffmpeg',
        app_root / 'resources' / 'binaries',
        app_root / 'resources',
        app_root / 'binaries',
        app_root,
    ]
    for directory in search_dirs:
        candidate = directory / executable
        if candidate.is_file():
            return str(candidate)

    # 4. Fallback to system PATH
    return shutil.which(name)


def build_srt(segments: list[dict[str, Any]]) -> str:
    lines: list[str] = []
    cues = [cue for segment in segments for cue in split_subtitle_cues(segment)]
    for index, cue in enumerate(cues, start=1):
        start = format_timestamp(float(cue.get('start', 0))).replace('.', ',')
        end = format_timestamp(float(cue.get('end', 0))).replace('.', ',')
        text = str(cue.get('text', '')).replace('\r', ' ').strip()
        lines.extend((str(index), f'{start} --> {end}', text, ''))
    return '\n'.join(lines)


def escape_filter_path(path: Path) -> str:
    return str(path.resolve()).replace('\\', '/').replace(':', r'\:').replace("'", r"\'")


def update_project(project_id: str, **updates: Any) -> ProjectSummary | None:
    with _PROJECTS_LOCK:
        project = projects.get(project_id)
        if project is None:
            return None
        project.update(updates)
        persist_project(project_id)
        return ProjectSummary(**project)


def _emit_progress_from_thread(
    loop: asyncio.AbstractEventLoop | None,
    project_id: str,
    stage: str,
    progress: int,
    message: str,
    *,
    engine: str | None = None,
) -> None:
    """Best-effort bridge from a worker thread back to the FastAPI event loop."""
    if loop is None or loop.is_closed():
        return
    try:
        asyncio.run_coroutine_threadsafe(
            emit_progress(project_id, stage, progress, message, engine=engine),
            loop,
        )
    except RuntimeError:
        pass


async def emit_progress(project_id: str, stage: str, progress: int, message: str, engine: str | None = None,
                        completed_segments: int | None = None, total_segments: int | None = None,
                        cached_segments: int | None = None, rate_limited: bool | None = None) -> None:
    """Send one progress frame to every open /ws connection.

    The four optional counts describe a dub in lines (finished, total, served from
    saved audio) and whether the voice engine currently has the dub waiting. They
    are only put on the wire when given, so every other frame is unchanged.
    """
    payload = WorkflowProgress(project_id=project_id, stage=stage, progress=progress, message=message, engine=engine).model_dump()
    for field, value in (('completed_segments', completed_segments), ('total_segments', total_segments),
                         ('cached_segments', cached_segments), ('rate_limited', rate_limited)):
        if value is not None:
            payload[field] = value
    for connection in list(active_connections):
        try:
            await connection.send_json(payload)
        except Exception:
            if connection in active_connections:
                active_connections.remove(connection)


# --- Live API activity -------------------------------------------------------
# api_events runs in worker threads (translation batches), so its publisher hops
# back onto the event loop before touching the WebSocket list.
_LIVE_LOOP: asyncio.AbstractEventLoop | None = None


async def _send_api_event(event: dict[str, Any]) -> None:
    for connection in list(active_connections):
        try:
            await connection.send_json(event)
        except Exception:
            if connection in active_connections:
                active_connections.remove(connection)


def _publish_api_event(event: dict[str, Any]) -> None:
    loop = _LIVE_LOOP
    if loop is None or loop.is_closed():
        return
    try:
        asyncio.run_coroutine_threadsafe(_send_api_event(event), loop)
    except RuntimeError:
        pass


@app.get('/health')
async def health() -> dict[str, str]:
    return {'status': 'ok', 'service': 'dubvibe-api'}


@app.get('/api/providers')
async def list_providers() -> list[ProviderSettings]:
    # Provider probes can block; keep them off the event loop.
    status = await run_in_threadpool(get_provider_status)
    return [ProviderSettings(**provider) for provider in status]


@app.post('/api/projects/{project_id}/cut')
async def cut_project_video(project_id: str, payload: ProcessingRequest) -> dict[str, Any]:
    """Cut a time range out of the video, or keep only the range.

    mode='remove': delete [start, end] from the movie; everything after shifts
    back. mode='keep': trim the movie to just [start, end]. Transcript
    segments and dub audio follow: overlapping lines are removed, lines after
    the cut shift back. Chunks and separation are invalidated (re-chunk /
    re-separate after cutting). The dub mix must be regenerated.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before cutting')
    ffmpeg = find_media_tool('ffmpeg')
    ffprobe = find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        raise HTTPException(status_code=503, detail='FFmpeg and ffprobe must be installed and available on PATH')

    start = max(0.0, float(payload.start or 0))
    end = float(payload.end or 0)
    cut_mode = payload.cut_mode or 'remove'
    duration = await run_in_threadpool(_probe_duration, ffprobe, str(media_path))
    end = min(end, duration)
    if end - start < 0.2:
        raise HTTPException(status_code=400, detail='The selected range must be at least 0.2 seconds')
    if cut_mode == 'remove' and (end - start) >= duration - 0.2:
        raise HTTPException(status_code=400, detail='Cannot remove the entire video')

    has_audio_stream = True
    try:
        probe_res = await run_in_threadpool(
            subprocess.run,
            [ffprobe, '-v', 'error', '-select_streams', 'a', '-show_entries', 'stream=index', '-of', 'csv=p=0', str(media_path)],
            capture_output=True, text=True, check=False,
        )
        has_audio_stream = bool((probe_res.stdout or '').strip())
    except Exception:
        has_audio_stream = True

    cut_len = end - start
    cut_video = DATA_ROOT / project_id / 'cut-video.mp4'

    await emit_progress(project_id, 'Cutting video', 20, 'Cutting the selected range from the video...')
    if cut_mode == 'keep':
        command = [ffmpeg, '-y', '-ss', f'{start:.3f}', '-to', f'{end:.3f}', '-i', str(media_path)]
    else:
        command = [ffmpeg, '-y', '-i', str(media_path),
                   '-vf', f"select='not(between(t,{start},{end}))',setpts=N/FRAME_RATE/TB"]
        if has_audio_stream:
            command.extend(['-af', f"aselect='not(between(t,{start},{end}))',asetpts=N/SR/TB"])
    command.extend(['-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20'])
    if has_audio_stream:
        command.extend(['-c:a', 'aac'])
    else:
        command.append('-an')
    command.append(str(cut_video))
    try:
        await run_in_threadpool(subprocess.run, command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        cut_video.unlink(missing_ok=True)
        update_project(project_id, status='Ready')
        detail = error.stderr[-500:] if error.stderr else str(error)
        raise HTTPException(status_code=500, detail=f'Video cutting failed: {detail}') from error

    # Shift/trim transcript segments to match the new timeline.
    removed = 0
    shifted = 0
    kept_segments = []
    for segment in project.get('segments', []):
        s = float(segment.get('start') or 0)
        e = float(segment.get('end') or 0)
        if cut_mode == 'keep':
            if s >= start - 0.05 and e <= end + 0.05:
                segment['start'] = round(max(0.0, s - start), 3)
                segment['end'] = round(min(e, end) - start, 3)
                kept_segments.append(segment)
            else:
                removed += 1
        else:  # remove
            if e <= start + 0.05:  # fully before the cut: unchanged
                kept_segments.append(segment)
            elif s >= end - 0.05:  # fully after the cut: shift back
                segment['start'] = round(s - cut_len, 3)
                segment['end'] = round(e - cut_len, 3)
                shifted += 1
                kept_segments.append(segment)
            else:
                removed += 1  # overlaps the cut range: dropped
    project['segments'] = kept_segments

    # Dub audio follows the same rules.
    kept_audio = []
    for audio in project.get('audio_segments', []):
        s = float(audio.get('start') or 0)
        e = float(audio.get('end') or 0)
        if cut_mode == 'keep':
            if s >= start - 0.05 and e <= end + 0.05:
                audio['start'] = round(max(0.0, s - start), 3)
                audio['end'] = round(min(e, end) - start, 3)
                kept_audio.append(audio)
        else:
            if e <= start + 0.05:
                kept_audio.append(audio)
            elif s >= end - 0.05:
                audio['start'] = round(s - cut_len, 3)
                audio['end'] = round(e - cut_len, 3)
                kept_audio.append(audio)
    project['audio_segments'] = kept_audio

    # Chunks and separation reference the old timeline: invalidated.
    project['chunks'] = []
    project['chunk_seconds'] = None
    project['separated'] = False
    project['stems'] = None
    project['vocal_events'] = []
    await run_in_threadpool(shutil.rmtree, DATA_ROOT / project_id / 'stems', True)
    await run_in_threadpool(shutil.rmtree, DATA_ROOT / project_id / 'chunks', True)

    # Swap in the cut MP4 video as the working media (always keep .mp4 container matching codec).
    old_media = Path(str(media_path))
    target_media = old_media if old_media.suffix.lower() == '.mp4' else old_media.with_suffix('.mp4')
    cut_video.replace(target_media)
    if target_media != old_media:
        old_media.unlink(missing_ok=True)
        project['media_path'] = str(target_media)

    new_duration = await run_in_threadpool(_probe_duration, ffprobe, str(target_media))
    hours = int(new_duration // 3600)
    minutes = int(new_duration // 60 % 60)
    seconds = int(new_duration % 60)
    project['duration'] = f'{hours:02d}:{minutes:02d}:{seconds:02d}'
    # The display string is whole seconds; the exact length is what the dub's
    # timing is clamped to.
    project['duration_seconds'] = round(new_duration, 3)
    project['video_path'] = None
    persist_project(project_id)

    final_message = (f'Cut {cut_len:.1f}s from the video · {removed} lines removed · {shifted} shifted. '
                     'Re-dub to regenerate audio.')
    await emit_progress(project_id, 'Cutting video', 100, final_message)
    update_project(project_id, status='Ready', progress=0)
    return {'project_id': project_id, 'status': 'ok', 'mode': cut_mode, 'duration': project['duration'], 'message': final_message}


@app.get('/api/system/info')
async def system_info() -> dict[str, Any]:
    app_root = get_app_root()
    models_dir = get_storage_dir('models')
    data_dir = get_storage_dir('data')
    ffmpeg_bin = find_media_tool('ffmpeg')
    ffprobe_bin = find_media_tool('ffprobe')
    return {
        'app_root': str(app_root),
        'models_dir': str(models_dir),
        'data_dir': str(data_dir),
        'ffmpeg_available': ffmpeg_bin is not None,
        'ffmpeg_path': ffmpeg_bin,
        'ffprobe_available': ffprobe_bin is not None,
        'is_bundled': getattr(sys, 'frozen', False),
    }


@app.get('/api/models')
async def list_all_models() -> dict[str, Any]:
    """Shared model manager state: one source of truth for web + desktop."""
    return {
        'engines': [
            {
                'id': 'faster-whisper',
                'name': 'Faster-Whisper (transcription)',
                'models': model_manager.whisper_models_status(),
            },
            {
                'id': 'sensevoice',
                'name': 'SenseVoiceSmall (fast CPU transcription)',
                'models': [model_manager.sensevoice_status()],
            },
            {
                'id': 'qwen',
                'name': 'Qwen3 4B (local translation)',
                'models': [model_manager.qwen_status()],
            },
            {
                'id': 'demucs',
                'name': 'Demucs 4-stem Studio (audio separation)',
                'models': [model_manager.demucs_status()],
            },
            {
                'id': 'nllb',
                'name': 'NLLB-200 (offline translation)',
                'models': [model_manager.nllb_status()],
            },
        ],
        'settings': model_manager.load_settings(),
    }


@app.get('/api/system/hardware')
async def system_hardware() -> dict[str, Any]:
    return await run_in_threadpool(model_manager.hardware_info)


@app.get('/api/models/storage')
async def models_storage() -> dict[str, Any]:
    return await run_in_threadpool(model_manager.storage_info)


@app.get('/api/models/faster-whisper')
async def list_whisper_models() -> list[dict[str, Any]]:
    return await run_in_threadpool(model_manager.whisper_models_status)


@app.get('/api/models/faster-whisper/{model_id}/status')
async def whisper_model_status(model_id: str) -> dict[str, Any]:
    status = model_manager.model_status(model_id)
    if status is None:
        raise HTTPException(status_code=404, detail=f'Unknown model: {model_id}')
    return status


@app.post('/api/models/faster-whisper/{model_id}/download')
async def download_whisper_model(model_id: str) -> dict[str, Any]:
    try:
        job = model_manager.start_download(model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_id, 'job': job}


@app.delete('/api/models/faster-whisper/{model_id}')
async def delete_whisper_model(model_id: str) -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_model, model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_id}


@app.post('/api/models/faster-whisper/{model_id}/load')
async def load_whisper_model(model_id: str) -> dict[str, Any]:
    try:
        result = await run_in_threadpool(model_manager.load_model, model_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {'status': 'ok', 'model': model_id, **result}


@app.post('/api/models/faster-whisper/{model_id}/unload')
async def unload_whisper_model(model_id: str) -> dict[str, str]:
    model_manager.unload()
    return {'status': 'ok', 'unloaded': model_id}


@app.post('/api/models/settings')
async def save_model_settings(payload: dict[str, Any]) -> dict[str, Any]:
    allowed = {
        key: payload[key]
        for key in (
            'selected_whisper_model', 'stt_engine', 'gender_model',
            'splitter_engine', 'voiceprint_engine',
            'device', 'compute', 'gemini_translation_model',
        )
        if key in payload
    }
    settings = model_manager.save_settings(allowed)
    return {'status': 'ok', 'settings': settings}


@app.get('/api/models/splitter')
async def splitter_model_status() -> dict[str, Any]:
    return await run_in_threadpool(model_manager.splitter_status)


@app.post('/api/models/splitter/import')
async def import_splitter_models() -> dict[str, Any]:
    from backend.app import bgm_splitter

    copied = await run_in_threadpool(bgm_splitter.import_shared_models_to_store)
    return {'status': 'ok', 'imported': copied, 'splitter': await run_in_threadpool(model_manager.splitter_status)}


@app.get('/api/models/voiceprint')
async def voiceprint_model_status() -> dict[str, Any]:
    return await run_in_threadpool(model_manager.voiceprint_status)


@app.post('/api/models/voiceprint/import')
async def import_voiceprint_model() -> dict[str, Any]:
    from backend.app import voiceprint_onnx

    copied = await run_in_threadpool(voiceprint_onnx.import_shared_model_to_store)
    return {'status': 'ok', 'imported': copied, 'voiceprint': model_manager.voiceprint_status()}


@app.get('/api/gateways/status')
async def local_gateways_status() -> dict[str, Any]:
    from backend.app import local_gateways

    return await run_in_threadpool(local_gateways.all_statuses)


@app.post('/api/gateways/{gateway_id}/start')
async def start_local_gateway(gateway_id: str) -> dict[str, Any]:
    from backend.app import local_gateways

    try:
        return await run_in_threadpool(local_gateways.start_gateway, gateway_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except RuntimeError as err:
        raise HTTPException(status_code=503, detail=str(err)) from err


@app.post('/api/gateways/{gateway_id}/stop')
async def stop_local_gateway(gateway_id: str) -> dict[str, Any]:
    from backend.app import local_gateways

    try:
        return await run_in_threadpool(local_gateways.stop_gateway, gateway_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post('/api/gateways/{gateway_id}/config')
async def configure_local_gateway(gateway_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    from backend.app import local_gateways

    try:
        cfg = await run_in_threadpool(local_gateways.save_config, gateway_id, payload)
        status = await run_in_threadpool(local_gateways.get_status, gateway_id)
        return {'status': 'ok', 'config': cfg, 'gateway': status}
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err


@app.post('/api/gateways/{gateway_id}/test')
async def test_local_gateway(gateway_id: str) -> dict[str, Any]:
    from backend.app import local_gateways

    try:
        return await run_in_threadpool(local_gateways.test_gateway, gateway_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err)) from err
    except RuntimeError as err:
        raise HTTPException(status_code=502, detail=str(err)) from err


@app.get('/api/models/sensevoice')
async def sensevoice_model_status() -> dict[str, Any]:
    return model_manager.sensevoice_status()


@app.post('/api/models/sensevoice/download')
async def download_sensevoice_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_sensevoice()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.SENSEVOICE_JOB_ID, 'job': job}


@app.delete('/api/models/sensevoice')
async def delete_sensevoice_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_sensevoice)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.SENSEVOICE_JOB_ID}


@app.post('/api/models/sensevoice/load')
async def load_sensevoice_model() -> dict[str, Any]:
    try:
        result = await run_in_threadpool(model_manager.load_sensevoice)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=500, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.SENSEVOICE_JOB_ID, **result}


@app.post('/api/models/sensevoice/unload')
async def unload_sensevoice_model() -> dict[str, str]:
    model_manager.unload_sensevoice()
    return {'status': 'ok', 'unloaded': model_manager.SENSEVOICE_JOB_ID}


@app.post('/api/models/demucs/download')
async def download_demucs_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_demucs()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.DEMUCS_JOB_ID, 'job': job}


@app.delete('/api/models/demucs')
async def delete_demucs_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_demucs)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.DEMUCS_JOB_ID}


@app.get('/api/models/demucs')
async def demucs_model_status() -> dict[str, Any]:
    return model_manager.demucs_status()


@app.post('/api/models/qwen/download')
async def download_qwen_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_qwen()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': 'qwen3-4b', 'job': job}


@app.delete('/api/models/qwen')
async def delete_qwen_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_qwen)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': 'qwen3-4b'}


@app.get('/api/models/gender')
async def gender_model_status() -> dict[str, Any]:
    return model_manager.gender_status()


@app.post('/api/models/gender/download')
async def download_gender_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_gender()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.GENDER_JOB_ID, 'job': job}


@app.delete('/api/models/gender')
async def delete_gender_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_gender)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.GENDER_JOB_ID}


@app.get('/api/models/gender-xlsr53')
async def gender_xlsr53_model_status() -> dict[str, Any]:
    return model_manager.gender_xlsr53_status()


@app.post('/api/models/gender-xlsr53/download')
async def download_gender_xlsr53_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_gender_xlsr53()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.GENDER_XLSR53_JOB_ID, 'job': job}


@app.delete('/api/models/gender-xlsr53')
async def delete_gender_xlsr53_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_gender_xlsr53)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.GENDER_XLSR53_JOB_ID}


@app.get('/api/models/vocal-events')
async def vocal_events_model_status() -> dict[str, Any]:
    return model_manager.vocal_events_status()


@app.post('/api/models/vocal-events/download')
async def download_vocal_events_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_vocal_events()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.VOCAL_EVENTS_JOB_ID, 'job': job}


@app.delete('/api/models/vocal-events')
async def delete_vocal_events_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_vocal_events)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.VOCAL_EVENTS_JOB_ID}


@app.get('/api/models/cuda-pack')
async def cuda_pack_status() -> dict[str, Any]:
    return await run_in_threadpool(cuda_pack.pack_status)


@app.post('/api/models/cuda-pack/download')
async def download_cuda_pack() -> dict[str, Any]:
    try:
        job = await run_in_threadpool(cuda_pack.start_download)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': 'cuda-gpu-pack', 'job': job}


@app.delete('/api/models/cuda-pack')
async def delete_cuda_pack() -> dict[str, str]:
    try:
        await run_in_threadpool(cuda_pack.delete_pack)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': 'cuda-gpu-pack'}


@app.get('/api/models/qwen')
async def qwen_model_status() -> dict[str, Any]:
    return model_manager.qwen_status()


@app.get('/api/models/nllb')
async def nllb_model_status() -> dict[str, Any]:
    return model_manager.nllb_status()


@app.post('/api/models/nllb/download')
async def download_nllb_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_nllb()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': model_manager.NLLB_JOB_ID, 'job': job}


@app.delete('/api/models/nllb')
async def delete_nllb_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_nllb)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': model_manager.NLLB_JOB_ID}


@app.get('/api/models/voxcpm')
async def voxcpm_model_status() -> dict[str, Any]:
    return model_manager.voxcpm_status()


@app.post('/api/models/voxcpm/download')
async def download_voxcpm_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_voxcpm()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': 'voxcpm2', 'job': job}


@app.delete('/api/models/voxcpm')
async def delete_voxcpm_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_voxcpm)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': 'voxcpm2'}


@app.get('/api/models/voxcpm-onnx')
async def voxcpm_onnx_model_status() -> dict[str, Any]:
    return model_manager.voxcpm_onnx_status()


@app.post('/api/models/voxcpm-onnx/download')
async def download_voxcpm_onnx_model() -> dict[str, Any]:
    try:
        job = model_manager.start_download_voxcpm_onnx()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'model': 'voxcpm_onnx', 'job': job}


@app.delete('/api/models/voxcpm-onnx')
async def delete_voxcpm_onnx_model() -> dict[str, str]:
    try:
        await run_in_threadpool(model_manager.delete_voxcpm_onnx)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': 'voxcpm_onnx'}


@app.post('/api/models/voxcpm-onnx/unload')
async def unload_voxcpm_onnx_model() -> dict[str, Any]:
    await run_in_threadpool(voxcpm_onnx.unload)
    return {'status': 'ok', 'model': model_manager.voxcpm_onnx_status()}


@app.post('/api/models/voxcpm-onnx/settings')
async def update_voxcpm_onnx_settings(payload: dict[str, Any]) -> dict[str, Any]:
    clear_cfg = 'cfg_value' in payload and payload.get('cfg_value') is None
    voxcpm_onnx.update_settings(
        inference_timesteps=payload.get('inference_timesteps'),
        cfg_value=None if clear_cfg else payload.get('cfg_value'),
        clear_cfg=clear_cfg,
        voice_prompt=payload.get('voice_prompt'),
        voice_lock=payload.get('voice_lock'),
        auto_diarize=payload.get('auto_diarize'),
        auto_unload=payload.get('auto_unload'),
        cache_len=payload.get('cache_len'),
        target_lufs=payload.get('target_lufs'),
    )
    return {'status': 'ok', 'model': model_manager.voxcpm_onnx_status()}


@app.get('/api/models/voxcpm-gpu')
async def voxcpm_gpu_status() -> dict[str, Any]:
    from . import cuda_torch_pack

    return cuda_torch_pack.pack_status()


@app.post('/api/models/voxcpm-gpu/download')
async def download_voxcpm_gpu() -> dict[str, Any]:
    from . import cuda_torch_pack

    try:
        job = cuda_torch_pack.start_download()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'pack': cuda_torch_pack.PACK_ID, 'job': job}


@app.delete('/api/models/voxcpm-gpu')
async def delete_voxcpm_gpu() -> dict[str, str]:
    from . import cuda_torch_pack

    try:
        cuda_torch_pack.delete_pack()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': cuda_torch_pack.PACK_ID}


@app.get('/api/models/voxcpm-onnx-gpu')
async def voxcpm_onnx_gpu_status() -> dict[str, Any]:
    from . import onnx_gpu_pack

    return onnx_gpu_pack.pack_status()


@app.post('/api/models/voxcpm-onnx-gpu/download')
async def download_voxcpm_onnx_gpu() -> dict[str, Any]:
    from . import onnx_gpu_pack

    try:
        job = onnx_gpu_pack.start_download()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'pack': onnx_gpu_pack.PACK_ID, 'job': job}


@app.delete('/api/models/voxcpm-onnx-gpu')
async def delete_voxcpm_onnx_gpu() -> dict[str, str]:
    from . import onnx_gpu_pack

    try:
        onnx_gpu_pack.delete_pack()
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'deleted': onnx_gpu_pack.PACK_ID}


@app.post('/api/models/voxcpm/unload')
async def unload_voxcpm_model() -> dict[str, Any]:
    await run_in_threadpool(voxcpm_local.unload)
    return {'status': 'ok', 'model': model_manager.voxcpm_status()}


@app.post('/api/models/voxcpm/settings')
async def update_voxcpm_settings(payload: dict[str, Any]) -> dict[str, Any]:
    clear_cfg = 'cfg_value' in payload and payload.get('cfg_value') is None
    voxcpm_local.update_settings(
        inference_timesteps=payload.get('inference_timesteps'),
        cfg_value=None if clear_cfg else payload.get('cfg_value'),
        clear_cfg=clear_cfg,
        voice_prompt=payload.get('voice_prompt'),
        voice_lock=payload.get('voice_lock'),
        auto_diarize=payload.get('auto_diarize'),
        auto_unload=payload.get('auto_unload'),
        cache_len=payload.get('cache_len'),
        target_lufs=payload.get('target_lufs'),
    )
    return {'status': 'ok', 'model': model_manager.voxcpm_status()}


@app.get('/api/projects/{project_id}/voxcpm/references')
async def list_voxcpm_references(project_id: str) -> dict[str, Any]:
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ffmpeg = find_media_tool('ffmpeg')
    items = await run_in_threadpool(voxcpm_dub.list_references, ffmpeg, project, project_id)
    return {'status': 'ok', 'references': items}


@app.get('/api/projects/{project_id}/voxcpm/references/{speaker}/audio')
async def get_voxcpm_reference_audio(project_id: str, speaker: str, request: Request):
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ref_path = voxcpm_dub.resolve_speaker_reference(project_id, speaker)
    if ref_path is None or not ref_path.is_file():
        raise HTTPException(status_code=404, detail=f'No reference audio found for {speaker}')
    return FileResponse(str(ref_path), media_type='audio/wav', filename=ref_path.name)


@app.post('/api/projects/{project_id}/voxcpm/references/{speaker}')
async def upload_voxcpm_reference(project_id: str, speaker: str, file: UploadFile = File(...)) -> dict[str, Any]:
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg:
        raise HTTPException(status_code=409, detail='FFmpeg was not found. Install FFmpeg to process reference audio.')
    suffix = Path(file.filename or 'ref.wav').suffix or '.wav'
    temp_path = voxcpm_dub.custom_ref_dir(project_id) / f'upload_{uuid.uuid4().hex}{suffix}'
    try:
        content = await file.read()
        if not content:
            raise HTTPException(status_code=400, detail='Uploaded audio file is empty.')
        temp_path.write_bytes(content)
        await run_in_threadpool(voxcpm_dub.save_custom_reference, ffmpeg, project_id, speaker, temp_path)
    except HTTPException:
        raise
    except Exception as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    finally:
        temp_path.unlink(missing_ok=True)
    items = await run_in_threadpool(voxcpm_dub.list_references, ffmpeg, project, project_id)
    return {'status': 'ok', 'speaker': speaker, 'references': items}


@app.get('/api/voxcpm/builtin-voices')
async def list_voxcpm_builtin_voices() -> dict[str, Any]:
    from . import voxcpm_dub

    return {'status': 'ok', 'voices': voxcpm_dub.list_builtin_voices()}


@app.get('/api/voxcpm/builtin-voices/{voice_id}/audio')
async def get_voxcpm_builtin_voice_audio(voice_id: str):
    from . import voxcpm_dub

    path = voxcpm_dub.builtin_voice_path(voice_id)
    if path is None:
        raise HTTPException(status_code=404, detail=f'Built-in voice "{voice_id}" not found')
    return FileResponse(str(path), media_type='audio/wav', filename=path.name)


@app.post('/api/projects/{project_id}/voxcpm/references/{speaker}/builtin')
async def assign_voxcpm_builtin_reference(project_id: str, speaker: str, payload: dict[str, Any]) -> dict[str, Any]:
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    voice_id = str(payload.get('voice_id') or '').strip()
    try:
        voxcpm_dub.apply_builtin_reference(project_id, speaker, voice_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    ffmpeg = find_media_tool('ffmpeg')
    items = await run_in_threadpool(voxcpm_dub.list_references, ffmpeg, project, project_id)
    return {'status': 'ok', 'speaker': speaker, 'voice_id': voice_id, 'references': items}


@app.post('/api/projects/{project_id}/voxcpm/detect-characters')
async def detect_voxcpm_characters(project_id: str) -> dict[str, Any]:
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg:
        raise HTTPException(status_code=409, detail='FFmpeg was not found. Install FFmpeg to detect character voices.')
    try:
        result = await run_in_threadpool(voxcpm_dub.auto_detect_characters, ffmpeg, project, project_id)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        raise HTTPException(status_code=500, detail=f'Character detection failed: {error}') from error
    persist_project(project_id)
    return {'status': 'ok', **result}


@app.delete('/api/projects/{project_id}/voxcpm/references/{speaker}')
async def delete_voxcpm_reference(project_id: str, speaker: str) -> dict[str, Any]:
    from . import voxcpm_dub

    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    voxcpm_dub.delete_custom_reference(project_id, speaker)
    ffmpeg = find_media_tool('ffmpeg')
    items = await run_in_threadpool(voxcpm_dub.list_references, ffmpeg, project, project_id)
    return {'status': 'ok', 'speaker': speaker, 'references': items}


# --- Online provider keys (stored in Windows Credential Manager, never sent
# back to the browser) --------------------------------------------------------

async def _provider_model_lists(provider: str, key: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """TTS and text model lists for a stored key (never raises)."""
    try:
        if provider == 'gemini':
            from backend.app.online_providers import gemini_test, gemini_text_test

            return (
                await run_in_threadpool(gemini_test, key),
                await run_in_threadpool(gemini_text_test, key),
            )
        if provider == 'codecraft':
            from backend.app.online_providers import codecraft_text_test

            return {'models': []}, await run_in_threadpool(codecraft_text_test, key)
        from backend.app.online_providers import openai_test, openai_text_test

        return (
            await run_in_threadpool(openai_test, key),
            await run_in_threadpool(openai_text_test, key),
        )
    except Exception:
        return {'models': []}, {'models': []}

@app.get('/api/providers/keys')
async def provider_keys_status() -> dict[str, Any]:
    """Which providers have stored keys plus safe masked hints for each key."""
    status: dict[str, Any] = {}
    for provider in api_keys.PROVIDERS:
        entries = api_keys.list_keys(provider)
        status[provider] = {
            'has_key': api_keys.has_key(provider),
            'key_count': len(entries),
            'keys': entries,
        }
    # The browser engine has no key: it is "ready" when a Chrome profile is
    # selected, so the picker can enable it with the same shape.
    from backend.app.providers import GeminiWebTranslationProvider

    status['gemini_web'] = {
        'has_key': GeminiWebTranslationProvider.is_available(),
        'key_count': 0,
        'keys': [],
    }
    # Manual copy/paste mode: no key, no browser session, always ready.
    status['web_gemini'] = {
        'has_key': True,
        'key_count': 0,
        'keys': [],
    }
    return status


@app.get('/api/providers/custom/config')
async def custom_api_config() -> dict[str, Any]:
    """Base URL and model of the user's OpenAI-compatible endpoint (no key)."""
    from backend.app import custom_api

    return custom_api.get_config()


@app.post('/api/providers/custom/config')
async def save_custom_api_config(payload: dict[str, Any]) -> dict[str, Any]:
    from backend.app import custom_api

    try:
        return custom_api.save_config(payload)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.post('/api/providers/{provider}/key')
async def set_provider_key(provider: str, payload: dict[str, Any]) -> dict[str, Any]:
    try:
        added = api_keys.add_key(provider, str(payload.get('key') or ''))
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {
        'status': 'ok',
        'provider': provider,
        'key_stored': True,
        'key_count': added['count'],
        'keys': added['keys'],
    }


@app.delete('/api/providers/{provider}/key')
async def remove_provider_key(provider: str, key_id: str | None = None) -> dict[str, Any]:
    try:
        api_keys.delete_key(provider, key_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    remaining = api_keys.list_keys(provider)
    return {
        'status': 'ok',
        'provider': provider,
        'key_stored': bool(remaining),
        'key_count': len(remaining),
        'keys': remaining,
    }


@app.delete('/api/providers/{provider}/keys/{key_id}')
async def remove_provider_key_by_id(provider: str, key_id: str) -> dict[str, Any]:
    try:
        api_keys.delete_key(provider, key_id)
    except ValueError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    remaining = api_keys.list_keys(provider)
    return {
        'status': 'ok',
        'provider': provider,
        'key_stored': bool(remaining),
        'key_count': len(remaining),
        'keys': remaining,
    }


@app.post('/api/providers/{provider}/test')
async def test_provider(provider: str, request: Request) -> dict[str, Any]:
    """Live connection test across all stored keys (or one chosen `key_id`)."""
    if provider not in api_keys.PROVIDERS:
        raise HTTPException(status_code=404, detail=f'Unknown provider: {provider}')

    key_id: str | None = None
    try:
        body = await request.json()
        if isinstance(body, dict) and body.get('key_id'):
            key_id = str(body['key_id']).strip()
    except Exception:
        pass

    if key_id:
        single = api_keys.get_key_by_id(provider, key_id)
        if not single:
            raise HTTPException(status_code=404, detail='API key not found')
        keys_to_test: list[str] = [single]
    else:
        keys_to_test = api_keys.ordered_keys(provider)

    if provider == 'custom':
        # A custom endpoint may be local and need no key, so it is tested
        # without one when no key is stored; otherwise test every stored key.
        from backend.app import custom_api

        if not custom_api.is_configured():
            raise HTTPException(
                status_code=400,
                detail='Set the custom API base URL and model in API Settings first.',
            )
        targets = keys_to_test or ['']
        first_ok: dict[str, Any] | None = None
        working = 0
        failed: list[dict[str, str]] = []
        for candidate in targets:
            try:
                res = await run_in_threadpool(custom_api.test, candidate)
                if candidate:
                    api_keys.mark_success('custom', candidate)
                working += 1
                if first_ok is None:
                    first_ok = res
            except Exception as error:
                if candidate:
                    api_keys.mark_failure('custom', candidate, error)
                failed.append({'hint': api_keys.mask_key(candidate) if candidate else 'no-key', 'error': str(error)})
        if first_ok is None:
            raise HTTPException(status_code=502, detail=f'custom connection failed: {failed[-1]["error"]}')
        return {
            'status': 'ok',
            'connected': True,
            'provider': 'custom',
            'via': 'key',
            'tts_models': [],
            'translation_models': first_ok.get('models', []),
            'model': first_ok.get('model'),
            'sample': first_ok.get('sample'),
            'tested': len(targets),
            'working': working,
            'failed': failed,
        }

    if not keys_to_test:
        raise HTTPException(
            status_code=400,
            detail=f'No API key stored for {provider}. Save a key first.',
        )

    async def test_one(candidate: str) -> tuple[dict[str, Any], dict[str, Any]]:
        if provider == 'gemini':
            from backend.app.online_providers import gemini_test, gemini_text_test

            res = await run_in_threadpool(gemini_test, candidate)
            txt = await run_in_threadpool(gemini_text_test, candidate)
            return res, txt
        if provider == 'codecraft':
            from backend.app.online_providers import codecraft_text_test

            # CodeCraft is translation-only: it exposes no speech endpoint.
            return {'models': []}, await run_in_threadpool(codecraft_text_test, candidate)
        from backend.app.online_providers import openai_test, openai_text_test

        res = await run_in_threadpool(openai_test, candidate)
        txt = await run_in_threadpool(openai_text_test, candidate)
        return res, txt

    first_result: tuple[dict[str, Any], dict[str, Any]] | None = None
    working = 0
    failed = []
    for candidate in keys_to_test:
        try:
            pair = await test_one(candidate)
            api_keys.mark_success(provider, candidate)
            working += 1
            if first_result is None:
                first_result = pair
        except Exception as error:
            api_keys.mark_failure(provider, candidate, error)
            failed.append({'hint': api_keys.mask_key(candidate), 'error': str(error)})

    if first_result is None:
        raise HTTPException(status_code=502, detail=f'{provider} connection failed: {failed[-1]["error"]}')

    result, text = first_result
    return {
        'status': 'ok',
        'connected': True,
        'provider': provider,
        'via': 'key',
        'tts_models': result.get('models', []),
        # The same key drives translation, so report the text models too.
        'translation_models': text.get('models', []),
        'tested': len(keys_to_test),
        'working': working,
        'failed': failed,
    }


# --- Live API activity --------------------------------------------------------



def _live_snapshot() -> dict[str, Any]:
    """Register every configured provider node, then read quota/usage counters.

    This is the 9router-style Live view: one node per usable credential (the
    signed-in Chrome profile plus saved API keys), grouped by tier, with live
    token counts, a rolling reset countdown and a comparison cost estimate.
    Only a 4-character key hint is ever returned — never the key itself.
    """
    valid: set[str] = set()
    try:
        profile = chrome_profiles.manager().get_selected_profile()
    except Exception:
        # A broken Chrome install must never 500 the Live tab.
        profile = None

    # The 9router diagram shows every provider, connected or not. Register a
    # stable node per provider so the Live graph can draw the whole topology;
    # `enabled=false` simply means "no credential configured yet".
    if profile is not None:
        chrome_id = f'chrome:{profile["id"]}'
        chrome_label = f'Chrome · {profile["profile_folder"]}'
        chrome_hint = str(profile.get('display_name') or '')
        chrome_enabled = True
    else:
        chrome_id = 'chrome'
        chrome_label = 'Chrome · no profile'
        chrome_hint = ''
        chrome_enabled = False
    valid.add(chrome_id)
    api_events.register_node(
        chrome_id,
        label=chrome_label,
        provider='chrome',
        model=gemini_web.MODEL_LABEL,
        # A description, not a secret: the profile's Chrome name.
        key_hint=chrome_hint,
        enabled=chrome_enabled,
    )

    key_labels = {
        'gemini': 'Google Gemini',
        'openai': 'OpenAI',
        'codecraft': 'CodeCraft',
    }
    for provider, label in key_labels.items():
        node_id = f'legacy:{provider}'
        valid.add(node_id)
        present = api_keys.has_key(provider)
        model = ''
        if provider == 'gemini':
            try:
                model = str(model_manager.load_settings().get('gemini_translation_model') or '')
            except Exception:
                model = ''
        api_events.register_node(
            node_id,
            label=label,
            provider=provider,
            model=model,
            key_hint=api_events.hint_for(api_keys.get_key(provider)) if present else '',
            enabled=present,
        )

    try:
        from backend.app import custom_api

        custom_ready = custom_api.is_configured() or api_keys.has_key('custom')
        custom_config = custom_api.get_config()
    except Exception:
        custom_ready = False
        custom_config = {}
    custom_id = 'legacy:custom'
    valid.add(custom_id)
    api_events.register_node(
        custom_id,
        label='Custom API',
        provider='custom',
        model=str(custom_config.get('model') or ''),
        key_hint=api_events.hint_for(api_keys.get_key('custom')) if custom_ready else '',
        enabled=custom_ready,
    )

    api_events.prune(valid)
    snapshot = api_events.snapshot()
    snapshot['nodes'].sort(key=lambda node: (node.get('tier', ''), node['provider'], node['label']))
    return snapshot


@app.get('/api/api-live/snapshot')
async def api_live_snapshot() -> dict[str, Any]:
    """Nodes, counters and the last events, for the Live tab's first paint."""
    return await run_in_threadpool(_live_snapshot)


@app.post('/api/api-live/test')
async def api_live_test(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """One tiny prompt through the selected Chrome profile, so the node has traffic."""
    body = payload or {}
    prompt = str(body.get('prompt') or 'Reply with the single word OK.').strip()[:500]
    if not prompt:
        raise HTTPException(status_code=400, detail='A prompt is required.')
    automator = gemini_web.GeminiWebAutomator()
    try:
        result = await run_in_threadpool(automator.ask, prompt, 90.0)
    except gemini_web.GeminiWebError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    if not result.get('success'):
        return {
            'status': result.get('status', 'error'),
            'ok': False,
            'reply': '',
            'detail': result.get('message', ''),
        }
    return {
        'status': 'ok',
        'ok': True,
        'reply': str(result.get('reply') or '')[:400],
        'profile_id': result.get('profile_id'),
    }


def _gemini_web_pool_payload() -> dict[str, Any]:
    """Read real per-account state from account_router + Chrome profile metadata (no fake accounts)."""
    from backend.app import account_router

    mgr = chrome_profiles.manager()
    cfg = mgr.config.read()
    pool = account_router.pool()
    raw_pool_ids = cfg.get('gemini_account_pool')
    selected_id = str(cfg.get('selected_profile_id') or '').strip()
    configured_ids = (
        [str(pid).strip() for pid in raw_pool_ids if str(pid).strip()]
        if isinstance(raw_pool_ids, list) and raw_pool_ids
        else ([selected_id] if selected_id else [])
    )
    if configured_ids:
        pool.configure(
            configured_ids,
            max_turns_per_account=int(cfg.get('gemini_max_turns_per_account', account_router.DEFAULT_MAX_TURNS_PER_ACCOUNT)),
            rate_window_min=int(cfg.get('gemini_rate_window_min', account_router.DEFAULT_RATE_WINDOW_MIN)),
        )
    snap = pool.snapshot()
    profiles_by_id = {p['id']: p for p in mgr.refresh_profiles()}
    now = time.time()
    accounts: list[dict[str, Any]] = []
    summary = {'ready': 0, 'busy': 0, 'cooldown': 0, 'banned': 0}
    for entry in snap['accounts']:
        pid = entry['profile_id']
        meta = profiles_by_id.get(pid) or {}
        state = entry['state']
        ui_state = 'ready' if state == 'idle' else state
        if ui_state in summary:
            summary[ui_state] += 1
        email = ''
        if meta:
            email = mgr.session_account(meta) or (meta.get('emails') or [''])[0]
        rem = float(entry.get('cooldown_remaining_s') or 0.0)
        accounts.append({
            'profile_id': pid,
            'label': str(meta.get('profile_folder') or pid[:8]),
            'display_name': str(meta.get('display_name') or meta.get('profile_folder') or pid[:8]),
            'email': email,
            'state': ui_state,
            'banned': bool(entry.get('banned', False)),
            'turns_in_window': int(entry.get('turns_in_window', 0)),
            'max_turns': int(entry.get('max_turns', snap['max_turns_per_account'])),
            'cooldown_until': (now + rem) if rem > 0 else 0.0,
            'cooldown_remaining_s': round(rem, 1),
            'last_used': float(entry.get('last_used') or 0.0),
            'fail_reason': str(entry.get('fail_reason') or ''),
        })
    return {
        'configured_count': len(accounts),
        'max_pool_size': account_router.DEFAULT_POOL_SIZE,
        'max_turns_per_account': snap['max_turns_per_account'],
        'rate_window_min': snap['rate_window_min'],
        'summary': summary,
        'accounts': accounts,
    }


@app.get('/api/accounts/gemini-web')
async def get_gemini_web_accounts() -> dict[str, Any]:
    """Return the persisted Gemini Web account router pool state."""
    return await run_in_threadpool(_gemini_web_pool_payload)


@app.get('/api/edge/egress')
async def get_edge_egress_status() -> dict[str, Any]:
    """Return per-egress IP/proxy rotation status, cooldowns, and failure counts."""
    from backend.app import edge_egress

    return await run_in_threadpool(edge_egress.egress_pool().status)


@app.post('/api/accounts/gemini-web/health-check')
async def health_check_gemini_web_accounts() -> dict[str, Any]:
    """Run headless Gemini health checks across configured pool profiles and return updated pool."""
    from backend.app import account_router

    def _run_checks() -> dict[str, Any]:
        payload = _gemini_web_pool_payload()
        mgr = chrome_profiles.manager()
        pool = account_router.pool()
        headless = mgr.resolve_headless(None)
        for acct in payload['accounts']:
            pid = acct['profile_id']
            ok, reason = gemini_web._health_check_profile(mgr, pid, headless=headless)
            if ok:
                pool.release(pid)
            else:
                pool.mark_failed(pid, reason or 'challenge')
        return _gemini_web_pool_payload()

    return await run_in_threadpool(_run_checks)


# --- Chrome profiles (reuse one already-signed-in Chrome profile) -------------
# Scanning reads Chrome's metadata only (Local State, Preferences). No cookie,
# password, Login Data or token file is opened, and nothing leaves this machine.


@app.get('/api/translation-cache')
async def translation_cache_status() -> dict[str, Any]:
    """How many translated lines this PC remembers (and whether it is on)."""
    stats = await run_in_threadpool(translation_memory.stats)
    return {**stats, 'enabled': translation_memory.enabled()}


@app.post('/api/translation-cache/clear')
async def translation_cache_clear() -> dict[str, Any]:
    """Forget every remembered line, so the next run goes to the engine."""
    removed = await run_in_threadpool(translation_memory.clear)
    stats = await run_in_threadpool(translation_memory.stats)
    return {'status': 'ok', 'removed': removed, **stats}


def _active_project_ids() -> set[str]:
    return {
        pid
        for pid, proj in projects.items()
        if str(proj.get('status') or '') in {'Processing', 'Exporting'}
    }


@app.get('/api/storage/cleanup')
async def storage_cleanup_summary() -> dict[str, Any]:
    """Return sizes and file counts for safe-to-clean cache and temp categories."""
    from . import storage_cleaner

    return await run_in_threadpool(
        storage_cleaner.get_cleanup_summary,
        _active_project_ids(),
    )


@app.post('/api/storage/cleanup')
async def storage_cleanup_run(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Safely clean the selected temp/cache categories (or safe defaults when omitted)."""
    from . import storage_cleaner

    categories = None
    if isinstance(payload, dict) and 'categories' in payload and payload['categories'] is not None:
        raw = payload['categories']
        if not isinstance(raw, list):
            raise HTTPException(status_code=400, detail='categories must be a list of category IDs.')
        categories = [str(item) for item in raw]
        invalid = [cid for cid in categories if cid not in storage_cleaner.VALID_CATEGORY_IDS]
        if invalid:
            raise HTTPException(status_code=400, detail=f'Unknown cleanup category: {", ".join(invalid)}')
    return await run_in_threadpool(
        storage_cleaner.clean_categories,
        categories,
        active_project_ids=_active_project_ids(),
    )


@app.get('/api/chrome/profiles')
async def chrome_profile_list() -> dict[str, Any]:
    """Every Chrome profile on this PC, plus the saved selection."""
    return await run_in_threadpool(chrome_profiles.snapshot)


@app.post('/api/chrome/profiles/refresh')
async def chrome_profile_refresh() -> dict[str, Any]:
    """Rescan the Chrome user-data roots (a profile can appear while the app runs)."""
    return await run_in_threadpool(chrome_profiles.snapshot)


@app.post('/api/chrome/profiles/select')
async def chrome_profile_select(payload: dict[str, Any]) -> dict[str, Any]:
    """Remember one profile id in chrome_profile_config.json."""
    profile_id = str(payload.get('profile_id') or '')
    if not profile_id:
        raise HTTPException(status_code=400, detail='A profile id is required.')
    try:
        selected = await run_in_threadpool(chrome_profiles.manager().select_profile, profile_id)
    except chrome_profiles.ChromeProfileError as error:
        raise HTTPException(status_code=404, detail=str(error)) from error
    return {'status': 'ok', 'selected': selected, **await run_in_threadpool(chrome_profiles.snapshot)}


@app.get('/api/chrome/profiles/selected')
async def chrome_profile_selected() -> dict[str, Any]:
    """The saved selection, even when that profile is no longer installed."""
    snapshot = await run_in_threadpool(chrome_profiles.snapshot)
    return {
        'selected': snapshot['selected'],
        'profile_id': snapshot['selected_profile_id'],
        'missing': snapshot['selected_missing'],
        'headless': snapshot['headless'],
    }


@app.post('/api/chrome/profiles/validate')
async def chrome_profile_validate(payload: dict[str, Any]) -> dict[str, Any]:
    """Open the profile on gemini.google.com and report ready / login_required / locked / error."""
    profile_id = str(payload.get('profile_id') or '')
    if not profile_id:
        raise HTTPException(status_code=400, detail='A profile id is required.')
    return await run_in_threadpool(chrome_profiles.manager().validate_profile, profile_id)


@app.post('/api/chrome/profiles/open-manual')
async def chrome_profile_open_manual(payload: dict[str, Any]) -> dict[str, Any]:
    """Open that profile in normal Chrome so the user can sign in themselves."""
    profile_id = str(payload.get('profile_id') or '')
    if not profile_id:
        raise HTTPException(status_code=400, detail='A profile id is required.')
    return await run_in_threadpool(chrome_profiles.manager().open_manual, profile_id)


@app.get('/api/chrome/profiles/chats')
async def chrome_profile_chats(limit: int = 15) -> dict[str, Any]:
    """The chats Gemini has for the selected profile (the tool's runs included)."""
    try:
        titles = await run_in_threadpool(gemini_web.recent_chats, max(1, min(int(limit), 50)))
    except gemini_web.GeminiWebError as error:
        raise HTTPException(status_code=409, detail=str(error)) from error
    return {'chats': titles, 'count': len(titles)}


@app.post('/api/chrome/profiles/shared-window')
async def chrome_profile_shared_window(payload: dict[str, Any]) -> dict[str, Any]:
    """Keep one visible Chrome open and drive a tab in it (or stop doing that)."""
    enabled = bool(payload.get('enabled'))
    await run_in_threadpool(chrome_profiles.manager().set_shared_window, enabled)
    return await run_in_threadpool(chrome_profiles.snapshot)


@app.post('/api/chrome/profiles/choose-account')
async def chrome_profile_choose_account(payload: dict[str, Any]) -> dict[str, Any]:
    """Open Google's account picker in the tool's own profile (the user chooses)."""
    profile_id = str(payload.get('profile_id') or '')
    if not profile_id:
        raise HTTPException(status_code=400, detail='A profile id is required.')
    return await run_in_threadpool(chrome_profiles.manager().open_account_chooser, profile_id)


@app.post('/api/chrome/gemini/ask')
async def chrome_gemini_ask(payload: dict[str, Any]) -> dict[str, Any]:
    """One prompt through the Gemini web UI in the selected profile (manual, opt-in)."""
    prompt = str(payload.get('prompt') or '')
    timeout = payload.get('timeout_s')
    try:
        timeout_s = float(timeout) if isinstance(timeout, (int, float)) else 180.0
    except (TypeError, ValueError):
        timeout_s = 180.0
    automator = gemini_web.GeminiWebAutomator()
    try:
        return await run_in_threadpool(automator.ask, prompt, timeout_s)
    except gemini_web.GeminiWebError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error


@app.get('/api/tts/capabilities')
async def tts_capabilities(model: str | None = None) -> dict[str, Any]:
    """Honest per-provider capability tables — the UI renders exactly this."""
    gemini_model = model or 'gemini-2.5-flash-preview-tts'
    openai_model = model or 'gpt-4o-mini-tts'
    from backend.app import edge_warp as edge_warp_module

    edge_voices_by_language = {
        language: edge_voice_options(language)
        for language in dict.fromkeys(language for language, _ in EDGE_LANGUAGE_VOICES)
    }
    return {
        'gemini': {
            **online_providers.gemini_capabilities(gemini_model),
            'default_model': online_providers.GEMINI_DEFAULT_MODEL,
            'key_configured': api_keys.has_key('gemini'),
            'label': 'Google Gemini TTS',
        },
        'openai': {
            **online_providers.openai_capabilities(openai_model),
            'default_model': online_providers.OPENAI_DEFAULT_MODEL,
            'key_configured': api_keys.has_key('openai'),
            'label': 'OpenAI TTS',
        },
        'edge': {
            'voices': [],  # served by Edge TTS' own language voice table
            # The UI offers exactly the voices Edge TTS has for the chosen
            # language (Khmer: male + female), so a pick never changes voice.
            'voices_by_language': edge_voices_by_language,
            'emotions': [],  # no real acting control
            'style_control': False,
            'languages': ['en', 'km', 'fr', 'es', 'zh', 'ja', 'ko', 'th', 'vi', 'de', 'pt', 'ru', 'ar', 'hi', 'id'],
            'khmer_supported': True,
            'key_configured': True,
            'label': 'Edge TTS (free · Fast)',
        },
        'edge_warp': {
            # Same Edge voices as the direct engine, routed through the WARP
            # local SOCKS5 proxy (Cloudflare One Client -> Connected -> Local proxy).
            'voices': [],
            'voices_by_language': edge_voices_by_language,
            'emotions': [],
            'style_control': False,
            'languages': ['en', 'km', 'fr', 'es', 'zh', 'ja', 'ko', 'th', 'vi', 'de', 'pt', 'ru', 'ar', 'hi', 'id'],
            'khmer_supported': True,
            'key_configured': True,
            'engine_id': edge_warp_module.ENGINE_ID,
            'proxy': edge_warp_module.default_proxy(),
            'proxy_count': edge_warp_module.configured_egress_count(),
            'per_egress_concurrency': edge_warp_module.resolve_per_egress_concurrency(),
            'label': edge_warp_module.NAME,
        },
        'voxcpm2': {
            'voices': [],
            'emotions': [],
            'style_control': False,
            'languages': sorted(voxcpm_local.VERIFIED_LANGUAGE_CODES),
            'khmer_supported': True,
            'key_configured': True,
            'installed': model_manager.voxcpm_status()['installed'],
            'label': voxcpm_local.NAME,
        },
        'voxcpm_clone': {
            'voices': [],
            'emotions': [],
            'style_control': False,
            'languages': sorted(voxcpm_local.VERIFIED_LANGUAGE_CODES),
            'khmer_supported': True,
            'key_configured': True,
            'installed': model_manager.voxcpm_status()['installed'],
            'label': 'VoxCPM2 Voice Clone (English & Khmer, own voice)',
        },
        'voxcpm_onnx': {
            'voices': [],
            'emotions': [],
            'style_control': False,
            'languages': sorted(voxcpm_onnx.VERIFIED_LANGUAGE_CODES),
            'khmer_supported': True,
            'key_configured': True,
            'installed': model_manager.voxcpm_onnx_status()['installed'],
            'label': voxcpm_onnx.NAME,
        },
        'voxcpm_onnx_clone': {
            'voices': [],
            'emotions': [],
            'style_control': False,
            'languages': sorted(voxcpm_onnx.VERIFIED_LANGUAGE_CODES),
            'khmer_supported': True,
            'key_configured': True,
            'installed': model_manager.voxcpm_onnx_status()['installed'],
            'label': 'VoxCPM2 ONNX Voice Clone (English & Khmer, own voice)',
        },
        'emotions': online_providers.EMOTIONS,
    }


@app.get('/api/tts/edge-warp/status')
async def tts_edge_warp_status() -> dict[str, Any]:
    """Live WARP status for the UI badge (always HTTP 200, never raises)."""
    from backend.app import edge_bridge, edge_warp as edge_warp_module

    try:
        await asyncio.to_thread(edge_bridge.maybe_autostart)
    except Exception:  # noqa: BLE001 - status must never fail because of the bridge
        pass
    return await edge_warp_module.check_warp_status()


@app.get('/api/tts/edge-warp/config')
async def tts_edge_warp_config() -> dict[str, Any]:
    """Egress pool configuration (saved + resolved) for the WARP card editor."""
    from backend.app import edge_warp as edge_warp_module

    return await asyncio.to_thread(edge_warp_module.egress_config_view)


@app.put('/api/tts/edge-warp/config')
async def tts_edge_warp_config_save(payload: dict[str, Any]) -> dict[str, Any]:
    """Persist the egress pool (proxies / chrome-bridge / direct) and cap."""
    from backend.app import edge_warp as edge_warp_module

    try:
        return await asyncio.to_thread(
            edge_warp_module.save_egress_config,
            payload.get('proxies'),
            payload.get('per_egress_concurrency'),
        )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except OSError as error:
        raise HTTPException(
            status_code=500, detail=f'Could not save edge WARP config: {error}',
        ) from error


@app.get('/api/tts/edge-warp/scan')
async def tts_edge_warp_scan() -> dict[str, Any]:
    """Scan local ports for WARP/proxy endpoints + protocol + system proxy."""
    from backend.app import edge_bridge, edge_discovery

    try:
        await asyncio.to_thread(edge_bridge.maybe_autostart)
    except Exception:  # noqa: BLE001
        pass
    extra_ports = await asyncio.to_thread(edge_discovery.configured_proxy_ports)
    return await asyncio.to_thread(
        edge_discovery.scan_local_egresses, extra_ports=extra_ports,
    )


@app.get('/api/tts/edge-warp/import-chrome')
async def tts_edge_warp_import_chrome() -> dict[str, Any]:
    """Import proxy URLs from Windows system proxy + running Chromium browsers."""
    from backend.app import edge_discovery

    return await asyncio.to_thread(edge_discovery.import_chrome_proxies)


@app.post('/api/tts/edge-warp/benchmark')
async def tts_edge_warp_benchmark(payload: dict[str, Any]) -> dict[str, Any]:
    """Benchmark proxy URLs against Microsoft's speech endpoint."""
    from backend.app import edge_discovery

    raw = payload.get('proxies') if isinstance(payload, dict) else None
    if isinstance(raw, str):
        raw = [part.strip() for part in re.split(r'[,\r\n]+', raw) if part.strip()]
    if not isinstance(raw, list):
        raise HTTPException(status_code=400, detail='proxies must be a list or string')
    urls: list[str] = []
    for item in raw[:24]:
        if isinstance(item, dict):
            item = item.get('proxy') or item.get('url') or ''
        url = edge_discovery.parse_proxy_url(item)
        if url and url not in urls:
            urls.append(url)
    if not urls:
        raise HTTPException(status_code=400, detail='No valid proxy URLs to test')
    results = await edge_discovery.benchmark_proxies(urls)
    return {'results': results, 'ok_count': sum(1 for item in results if item.get('ok'))}


@app.get('/api/tts/edge-warp/bridge/status')
async def tts_edge_warp_bridge_status() -> dict[str, Any]:
    """Chrome VPN bridge hub status (workers, geo, extension folder)."""
    from backend.app import edge_bridge

    return edge_bridge.bridge_status()


@app.post('/api/tts/edge-warp/bridge/start')
async def tts_edge_warp_bridge_start() -> dict[str, Any]:
    """Start the local Chrome bridge WebSocket hub."""
    from backend.app import edge_bridge

    ok = await asyncio.to_thread(edge_bridge.bridge_server.start)
    status = edge_bridge.bridge_status()
    return {'ok': bool(ok), **status}


@app.post('/api/tts/edge-warp/bridge/stop')
async def tts_edge_warp_bridge_stop() -> dict[str, Any]:
    """Stop the local Chrome bridge WebSocket hub."""
    from backend.app import edge_bridge

    await asyncio.to_thread(edge_bridge.bridge_server.stop)
    return {'ok': True, **edge_bridge.bridge_status()}


@app.post('/api/tts/edge-warp/bridge/launch')
async def tts_edge_warp_bridge_launch(payload: dict[str, Any] | None = None) -> dict[str, Any]:
    """Open the dedicated bridge Chrome profile with the bundled extension."""
    from backend.app import edge_bridge

    body = payload if isinstance(payload, dict) else {}
    await asyncio.to_thread(edge_bridge.bridge_server.start)
    result = await asyncio.to_thread(
        edge_bridge.launch_chrome_bridge,
        str(body.get('region') or 'US'),
        open_urban_store=bool(body.get('open_store', True)),
    )
    return {**result, 'bridge': edge_bridge.bridge_status()}


@app.post('/api/tts/edge-warp/bridge/open-folder')
async def tts_edge_warp_bridge_open_folder() -> dict[str, Any]:
    """Open the extracted bridge extension folder in the file manager."""
    from backend.app import edge_bridge

    return await asyncio.to_thread(edge_bridge.open_extension_folder)


@app.post('/api/tts/edge-warp/bridge/open-store')
async def tts_edge_warp_bridge_open_store() -> dict[str, Any]:
    """Open the Urban VPN Chrome Web Store page."""
    from backend.app import edge_bridge

    return await asyncio.to_thread(edge_bridge.open_urban_vpn_store)


@app.get('/api/tts/edge-warp/check')
async def tts_edge_warp_check() -> dict[str, Any]:
    """Self-test for the Cloudflare One Client local-proxy route (warp=on)."""
    from backend.app import edge_warp as edge_warp_module

    result = await edge_warp_module.check_warp_status()
    if not result.get('ok'):
        raise HTTPException(
            status_code=503,
            detail=result.get('error') or 'Edge TTS (WARP) check failed',
        )
    return {'status': 'ok', **result}


@app.get('/api/tts/edge-warp/voices')
async def tts_edge_warp_voices(filter: str = '') -> dict[str, Any]:  # noqa: A002
    """List Edge voices fetched through the WARP proxy connector."""
    from backend.app import edge_warp as edge_warp_module

    try:
        rows = await edge_warp_module.list_voices_filtered(filter or '')
    except edge_warp_module.WarpProxyUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001
        raise HTTPException(
            status_code=502,
            detail=f'Could not list Edge TTS voices through WARP: {error}',
        ) from error
    voices = [
        {
            'id': str(item.get('ShortName') or ''),
            'voice': str(item.get('ShortName') or ''),
            'name': str(item.get('FriendlyName') or item.get('ShortName') or ''),
            'gender': str(item.get('Gender') or ''),
            'locale': str(item.get('Locale') or ''),
        }
        for item in rows
    ]
    return {
        'status': 'ok',
        'engine': edge_warp_module.ENGINE_ID,
        'filter': filter or '',
        'count': len(voices),
        'voices': voices,
    }


@app.get('/api/tts/gemini/models')
async def gemini_tts_models() -> dict[str, Any]:
    if not api_keys.has_key('gemini'):
        raise HTTPException(status_code=400, detail='No Gemini API key stored. Save a key in API Settings first.')
    try:
        from backend.app.online_providers import gemini_list_models

        models = await run_in_threadpool(
            lambda: api_keys.call_with_fallback('gemini', gemini_list_models)
        )
    except Exception as error:
        raise HTTPException(status_code=502, detail=f'Could not list Gemini models: {error}') from error
    return {'status': 'ok', 'models': models}


@app.post('/api/tts/preview')
async def tts_preview(payload: dict[str, Any]) -> dict[str, Any]:
    """Generate (and cache) one line so the user can hear it before a full dub."""
    text = str(payload.get('text') or '').strip()
    if not text:
        raise HTTPException(status_code=400, detail='Enter a line to preview')
    provider = str(payload.get('provider') or 'edge')
    language_name = str(payload.get('language') or 'English')
    lang_code = _resolve_lang_code(language_name)
    try:
        intensity_val = int(payload.get('intensity') if payload.get('intensity') is not None else 70)
        speed_val = float(payload.get('speed') if payload.get('speed') is not None else 1.0)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f'Invalid preview parameters: {error}') from error
    try:
        audio_url = await run_in_threadpool(
            tts_service.preview_line,
            text,
            provider=provider,
            language_name=language_name,
            lang_code=lang_code,
            voice=payload.get('voice'),
            model=payload.get('model'),
            emotion=str(payload.get('emotion') or 'Auto'),
            intensity=intensity_val,
            character_profile=payload.get('character_profile'),
            use_openai_acting=bool(payload.get('openai_acting')) and api_keys.has_key('openai'),
            speed=speed_val,
        )
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    return {'status': 'ok', 'audio': audio_url}


@app.get('/api/projects/{project_id}/characters')
async def get_characters(project_id: str) -> dict[str, Any]:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    speakers = sorted({str(segment.get('speaker') or 'Speaker 1') for segment in project.get('segments', [])})
    profiles = project.get('characters') or {}
    return {
        'speakers': speakers,
        'characters': {
            name: profile for name, profile in profiles.items()
        },
    }


@app.post('/api/projects/{project_id}/characters')
async def save_characters(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    characters = payload.get('characters')
    if not isinstance(characters, dict):
        raise HTTPException(status_code=400, detail='Body must contain a characters object')
    project['characters'] = characters
    persist_project(project_id)
    return {'status': 'ok', 'characters': characters}

def _segment_index(project: dict[str, Any], segment_id: str) -> int:
    for index, segment in enumerate(project.get('segments', [])):
        if str(segment.get('id')) == str(segment_id):
            return index
    return -1


def _drop_stale_dub_audio(project: dict[str, Any], segment_id: str | None = None) -> None:
    """Remove dub-audio entries for one segment (text/translation changed), or
    all of them after a structural edit (indexes shift -> old files unusable)."""
    if segment_id is None:
        project['audio_segments'] = []
        return
    project['audio_segments'] = [
        audio for audio in project.get('audio_segments', [])
        if str(audio.get('id')) != str(segment_id)
    ]


def _merge_project_sentences(project: dict[str, Any]) -> int:
    """Rejoin sentences Whisper split across segments; returns how many were absorbed.

    Runs on the project's own segment list so the timeline, translation, and dub all
    read the same complete sentences. Audio cut for a half-sentence cannot speak the
    whole one, so clips whose line changed are dropped (unchanged lines keep theirs).
    """
    segments = project.get('segments', [])
    before = len(segments)
    merged = merge_split_sentences(segments)
    if len(merged) == before:
        return 0
    project['segments'] = merged
    # Structural edit: keep per-id audio only where the line still says the same thing.
    project['audio_segments'] = segment_tts.keep_audio_by_id(
        project.get('audio_segments', []), merged,
    )
    return before - len(merged)


@app.patch('/api/projects/{project_id}/segments/{segment_id}')
async def update_segment(project_id: str, segment_id: str, payload: SegmentUpdate) -> dict[str, Any]:
    """Edit a segment's text, translation, or timing.

    Text/translation edits drop that line's dub audio so it is re-synthesized;
    timing edits keep the audio and move where it is placed in the mix.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    index = _segment_index(project, segment_id)
    if index < 0:
        raise HTTPException(status_code=404, detail='Segment not found')
    segment = project['segments'][index]

    audio_stale = False
    if payload.text is not None:
        segment['text'] = payload.text.strip()
        audio_stale = True
    if payload.translation is not None:
        segment['translation'] = payload.translation.strip()
        audio_stale = True
    if payload.gender is not None:
        segment['gender'] = payload.gender
    if payload.leak_warning is not None:
        segment['leak_warning'] = bool(payload.leak_warning)
    new_start = float(payload.start) if payload.start is not None else None
    new_end = float(payload.end) if payload.end is not None else None
    if new_start is not None:
        segment['start'] = round(max(0.0, new_start), 3)
    if new_end is not None:
        segment['end'] = round(max(segment['start'] + 0.1, new_end), 3)

    if audio_stale:
        _drop_stale_dub_audio(project, segment_id)
    else:
        # Timing-only edit: keep the audio, move where it is placed.
        for audio in project.get('audio_segments', []):
            if str(audio.get('id')) == str(segment_id):
                audio['start'] = segment['start']
                audio['end'] = segment['end']
    persist_project(project_id)
    return {'status': 'ok', 'segment': segment}


@app.post('/api/projects/{project_id}/segments/{segment_id}/split')
async def split_segment(project_id: str, segment_id: str, payload: SegmentSplit) -> dict[str, Any]:
    """Split one segment into two at time `at`.

    The caller supplies the texts for both halves (split at a word boundary in
    the UI). Structural edit: the dub mix is rebuilt on the next Dub run.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    index = _segment_index(project, segment_id)
    if index < 0:
        raise HTTPException(status_code=404, detail='Segment not found')
    segment = project['segments'][index]
    start = float(segment.get('start') or 0)
    end = float(segment.get('end') or 0)
    at = float(payload.at)
    if not (start + 0.2 <= at <= end - 0.2):
        raise HTTPException(status_code=400, detail=f'Split point must be between {start:.2f}s and {end:.2f}s')

    text1 = payload.text1.strip()
    text2 = payload.text2.strip()
    if not (text1 or text2):
        raise HTTPException(status_code=400, detail='Split needs text on at least one side')
    translation1 = payload.translation1.strip()
    translation2 = payload.translation2.strip()

    segment_a = {**segment, 'id': f'{segment_id}a', 'end': round(at, 3),
                 'text': text1, 'translation': translation1}
    segment_b = {**segment, 'id': f'{segment_id}b', 'start': round(at, 3),
                 'text': text2, 'translation': translation2}
    project['segments'][index:index + 1] = [segment_a, segment_b]
    project['audio_segments'] = segment_tts.keep_audio_by_id(project.get('audio_segments', []), project['segments'])  # structural edit: keep unchanged clips
    persist_project(project_id)
    return {'status': 'ok', 'segments': [segment_a, segment_b], 'audio_segments': project.get('audio_segments', [])}


@app.post('/api/projects/{project_id}/segments/{segment_id}/merge-next')
async def merge_segment_next(project_id: str, segment_id: str) -> dict[str, Any]:
    """Merge a segment with the one that follows it."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    index = _segment_index(project, segment_id)
    if index < 0:
        raise HTTPException(status_code=404, detail='Segment not found')
    segments = project['segments']
    if index + 1 >= len(segments):
        raise HTTPException(status_code=400, detail='No next segment to merge with')
    first, second = segments[index], segments[index + 1]
    merged = {
        **first,
        'end': second.get('end', first.get('end')),
        'text': (str(first.get('text') or '') + ' ' + str(second.get('text') or '')).strip(),
        'translation': (str(first.get('translation') or '') + ' ' + str(second.get('translation') or '')).strip(),
    }
    segments[index] = merged
    del segments[index + 1]
    project['audio_segments'] = segment_tts.keep_audio_by_id(project.get('audio_segments', []), project['segments'])  # structural edit: keep unchanged clips
    persist_project(project_id)
    return {'status': 'ok', 'segment': merged, 'audio_segments': project.get('audio_segments', [])}


@app.post('/api/projects/{project_id}/segments/merge-sentences')
async def merge_sentences(project_id: str) -> dict[str, Any]:
    """Rejoin sentences Whisper split across segments, for a project already transcribed.

    The one-click repair for an existing project: the halves become one timeline block
    ("01:54.70 -> 02:01.02") that is translated, spoken, and regenerated as one sentence.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    if not project.get('segments'):
        raise HTTPException(status_code=409, detail='Transcribe the imported video first')
    merged = _merge_project_sentences(project)
    if merged:
        persist_project(project_id)
    return {'status': 'ok', 'merged': merged, 'segments': project['segments'], 'audio_segments': project.get('audio_segments', [])}


@app.delete('/api/projects/{project_id}/segments/{segment_id}')
async def delete_segment(project_id: str, segment_id: str) -> dict[str, Any]:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    index = _segment_index(project, segment_id)
    if index < 0:
        raise HTTPException(status_code=404, detail='Segment not found')
    project['segments'].pop(index)
    project['audio_segments'] = segment_tts.keep_audio_by_id(project.get('audio_segments', []), project['segments'])  # structural edit: keep unchanged clips
    persist_project(project_id)
    return {'status': 'ok', 'deleted': segment_id, 'audio_segments': project.get('audio_segments', [])}

@app.post('/api/projects/{project_id}/segments/{segment_id}/tts')
async def generate_segment_audio(project_id: str, segment_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Generate audio for one subtitle segment from its current dubbed text.

    Uses the same synthesis path as the full dub. The segment's previous audio is kept
    until the new clip is written successfully. The chosen voice is saved on the line
    even if generation fails, so the choice survives a reload.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    index = _segment_index(project, segment_id)
    if index < 0:
        raise HTTPException(status_code=404, detail='Segment not found')
    segment = project['segments'][index]
    requested_gender = str(payload.get('gender') or '').strip().lower()
    if requested_gender == 'auto':
        # Auto = listen to this line now, even if an earlier run saved a gender:
        # it is the "hear it again" action. When the line cannot be heard, a
        # previously saved pick (editor button or earlier detection) is kept.
        gender = str(segment.get('gender') or '').strip()
        detected = await run_in_threadpool(
            speaker_diarization.classify_segment_gender,
            _dialogue_stem(project) or str(project.get('media_path') or ''),
            float(segment.get('start') or 0), float(segment.get('end') or 0),
            find_media_tool('ffmpeg') or '',
        )
        if detected in ('Male', 'Female'):
            gender = detected
        elif gender not in ('Male', 'Female'):
            raise HTTPException(
                status_code=503,
                detail='Could not hear this line clearly enough to tell the speaker gender. '
                       'Run Detect speakers for the project, or pick Male voice / Female voice for this line.',
            )
    else:
        gender = 'Female' if requested_gender == 'female' else 'Male'
    voice = segment_tts.voice_for_gender(gender)
    # Remember the speaker's voice on the line itself, so it survives a reload before audio
    # exists — including when synthesis below fails and no clip is written.
    if segment.get('gender') != gender:
        segment['gender'] = gender
        persist_project(project_id)
    target_language = str(payload.get('target_language') or project.get('target_language') or 'Khmer')
    provider = str(payload.get('provider') or 'edge')
    try:
        speed = float(payload.get('speed') if payload.get('speed') is not None else 1.0)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f'Invalid speed value: {error}') from error
    previous = next((item for item in project.get('audio_segments', []) if str(item.get('id')) == str(segment_id)), None)
    # The user clicked Generate for this line: retry engines that were skipped.
    tts_service.reset_unavailable()
    try:
        if provider in ('voxcpm_clone', 'voxcpm_onnx_clone'):
            from . import voxcpm_dub

            clone_engine = 'onnx' if provider == 'voxcpm_onnx_clone' else 'local'
            char_name = str(segment.get('speaker') or 'Speaker 1')
            ffmpeg_bin = find_media_tool('ffmpeg')
            ref = voxcpm_dub.resolve_speaker_reference(project_id, char_name)
            if ref is None and ffmpeg_bin:
                refs = await run_in_threadpool(
                    voxcpm_dub.build_references, ffmpeg_bin, {**project, 'id': project_id}, voxcpm_dub.dub_dir(project_id),
                )
                ref = refs.get(char_name) or (next(iter(refs.values())) if refs else None)
            if ref is None:
                raise ValueError(f'No voice reference available for {char_name}. Upload a reference clip or import video first.')
            audio_dir = DATA_ROOT / project_id / 'dub'
            audio_dir.mkdir(parents=True, exist_ok=True)
            out_wav = audio_dir / f'{segment_id}_{uuid.uuid4().hex[:6]}.wav'
            await run_in_threadpool(
                voxcpm_dub.synthesize_clone_line, str(segment.get('translation') or ''), ref, out_wav,
                engine=clone_engine,
            )
            clone_engine_id = voxcpm_onnx.CLONE_ENGINE if clone_engine == 'onnx' else voxcpm_dub.CLONE_ENGINE
            entry = {
                'id': segment['id'],
                'start': segment['start'],
                'end': segment['end'],
                'source_start': float(segment['start']),
                'text': segment['translation'],
                'character': char_name,
                'voice': f'{clone_engine_id}:{char_name}',
                'gender': gender,
                'path': str(out_wav),
                'previous_path': previous.get('path') if previous else None,
            }
        else:
            entry = await run_in_threadpool(
                segment_tts.synthesize_segment,
                project_id=project_id,
                data_root=DATA_ROOT,
                segment=segment,
                previous=previous,
                voice=voice,
                provider=provider,
                language_name=target_language,
                lang_code=_resolve_lang_code(target_language),
                speed=speed,
            )
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except RuntimeError as error:
        raise HTTPException(status_code=502, detail=f'Audio not replaced: {error}') from error

    slot_seconds = float(segment['end']) - float(segment['start'])
    # Compress an overrunning line into its cue (pitch kept) and record what happened.
    # The voice service measured the clip when it trimmed it; reuse that figure.
    measured_length = entry.pop('clip_seconds', None)
    if entry.get('trimmed') is False:
        entry.pop('trimmed', None)
    entry['fit'] = await run_in_threadpool(
        segment_tts.fit_clip_to_slot, entry['path'], slot_seconds,
        ffmpeg=find_media_tool('ffmpeg'), ffprobe=find_media_tool('ffprobe'),
        clip_seconds=measured_length,
    )
    audio = [item for item in project.get('audio_segments', []) if str(item.get('id')) != str(segment_id)]
    audio.append({key: value for key, value in entry.items() if key != 'previous_path'})
    audio.sort(key=lambda item: float(item.get('start') or 0))
    project['audio_segments'] = audio
    persist_project(project_id)
    previous_path = entry.get('previous_path')
    if previous_path and previous_path != entry['path'] and Path(str(previous_path)).is_file():
        Path(str(previous_path)).unlink(missing_ok=True)
    return {'status': 'ok', 'audio': entry}


@app.post('/api/projects/{project_id}/segments/detect-genders')
async def detect_segment_genders(project_id: str) -> dict[str, Any]:
    """Listen to every unclassified line and save its speaker gender.

    The Dubbing Track's "Auto-detect all" button: no audio is generated — the
    button re-listens to EVERY line from scratch (a stale saved value from an
    earlier run is replaced by what the line actually sounds like now) and
    saves the Male/Female decision per line, so the editor's buttons
    auto-select it and the dub uses it. Lines that are too short or too noisy
    keep a previously saved pick if there is one, and are reported instead of
    guessed.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    segments = project.get('segments', [])
    if not segments:
        raise HTTPException(status_code=409, detail='Transcribe the video before detecting voices')
    media_path = str(project.get('media_path') or '')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import the video before detecting voices')
    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg:
        raise HTTPException(status_code=503, detail='FFmpeg must be installed and available on PATH')

    def detect_all() -> tuple[dict[str, str], list[int]]:
        detected: dict[str, str] = {}
        unsure: list[int] = []
        # The separated dialogue stem (when present) keeps BGM out of the vote.
        listen_source = _dialogue_stem(project) or media_path
        with speaker_diarization.open_audio_cache(listen_source, ffmpeg):
            for index, segment in enumerate(segments):
                previous_gender = str(segment.get('gender') or '').strip()
                detected_gender = speaker_diarization.classify_segment_gender(
                    listen_source, float(segment.get('start') or 0), float(segment.get('end') or 0), ffmpeg,
                )
                if detected_gender in ('Male', 'Female'):
                    segment['gender'] = detected_gender
                    detected[str(segment.get('id'))] = detected_gender
                elif previous_gender in ('Male', 'Female'):
                    detected[str(segment.get('id'))] = previous_gender  # keep the saved pick
                else:
                    segment.pop('gender', None)
        # Fill any ultra-short undecided line (e.g. a 0.3s opening word) from its
        # nearest confident neighbor in time instead of leaving it blank/defaulting Male.
        _fill_unsure_genders_from_neighbors(segments)
        for index, segment in enumerate(segments):
            sid = str(segment.get('id'))
            g = str(segment.get('gender') or '').strip()
            if g in ('Male', 'Female'):
                detected[sid] = g
            else:
                unsure.append(index + 1)
        return detected, unsure

    detected, unsure = await run_in_threadpool(detect_all)
    persist_project(project_id)
    males = sum(1 for gender in detected.values() if gender == 'Male')
    message = f'Detected {males} male and {len(detected) - males} female line(s).'
    if unsure:
        listed = ', '.join(str(line) for line in unsure[:10]) + ('…' if len(unsure) > 10 else '')
        message += f' Could not hear line(s) {listed} — pick a voice manually.'
    return {'status': 'ok', 'detected': detected, 'unsure_lines': unsure, 'message': message}


@app.post('/api/projects/{project_id}/segments')
async def add_segment(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Insert a new empty subtitle segment between the given times."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    try:
        raw_start = payload.get('start')
        raw_end = payload.get('end')
        start = round(max(0.0, float(raw_start if raw_start is not None else 0.0)), 3)
        end = round(float(raw_end if raw_end is not None else start + 1.0), 3)
    except (TypeError, ValueError) as error:
        raise HTTPException(status_code=400, detail=f'Invalid segment start/end times: {error}') from error
    if end - start < 0.2:
        raise HTTPException(status_code=400, detail='A new segment must be at least 0.2s long')
    segment = {
        'id': f'seg-{uuid.uuid4().hex[:10]}',
        'start': start,
        'end': end,
        'speaker': str(payload.get('speaker') or 'Speaker 1'),
        'text': '',
        'translation': '',
    }
    segments = project.setdefault('segments', [])
    segments.append(segment)
    segments.sort(key=lambda item: float(item.get('start') or 0))
    persist_project(project_id)
    return {'status': 'ok', 'segment': segment}


@app.get('/api/projects/{project_id}/segments/{segment_id}/audio')
async def get_segment_audio(project_id: str, segment_id: str, request: Request):
    """Serve one segment's dubbed clip by id (stable across split, merge, and reorder)."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    clip = next((item for item in project.get('audio_segments', []) if str(item.get('id')) == str(segment_id)), None)
    if clip is None or not clip.get('path') or not Path(str(clip['path'])).is_file():
        raise HTTPException(status_code=404, detail='This line has no generated audio yet')
    media_type = 'audio/wav' if str(clip['path']).lower().endswith('.wav') else 'audio/mpeg'
    return _file_response_with_range(request, Path(str(clip['path'])), media_type)

def _error_text(error: BaseException | None, retry: str = 'Translate') -> str:
    """An exception that carries no text still has to say what it was."""
    if error is None:
        return 'no error reported'
    if error.__class__.__name__ == 'CancelledError':
        # The thread pool was shut down under the run: the backend reloaded
        # (dev --reload) or the browser request was cancelled.
        return ('the run was interrupted (the backend restarted or the request was cancelled); '
                f'finished lines are kept, press {retry} again')
    text = str(error).strip()
    return text or f'{error.__class__.__name__} (no message)'


def _quality_report(project: dict[str, Any]) -> dict[str, Any]:
    """Missing translations/audio, lines that overrun their cue, long text, overlaps."""
    segments = [segment for segment in (project.get('segments') or []) if isinstance(segment, dict)]
    audio_by_id = {str(item.get('id')): item for item in (project.get('audio_segments') or [])
                   if isinstance(item, dict)}
    ffprobe = find_media_tool('ffprobe')
    duration = _media_duration_seconds(project)

    missing_translation: list[dict[str, Any]] = []
    missing_audio: list[dict[str, Any]] = []
    overruns: list[dict[str, Any]] = []
    long_lines: list[dict[str, Any]] = []
    script_issues: list[dict[str, Any]] = []
    with_audio = 0
    source_language = str(project.get('source_language') or '')
    target_language = str(project.get('target_language') or 'Khmer')

    for segment in segments:
        sid = str(segment.get('id'))
        source = str(segment.get('text') or '').strip()
        if not source:
            continue
        translation = str(segment.get('translation') or '').strip()
        cue = max(0.05, float(segment.get('end') or 0) - float(segment.get('start') or 0))
        if not translation:
            missing_translation.append({'id': sid, 'start': float(segment.get('start') or 0),
                                        'text': source[:80]})
            continue

        leaks = foreign_script_leaks(translation, target_language)
        if leaks:
            script_issues.append({
                'id': sid,
                'start': float(segment.get('start') or 0),
                'scripts': leaks,
                'message': f'Contains untranslated {" & ".join(leaks)} script',
                'text': translation[:80],
            })
        elif not _translation_script_ok(translation, source, source_language, target_language):
            script_issues.append({
                'id': sid,
                'start': float(segment.get('start') or 0),
                'scripts': [],
                'message': f'Not fully translated into {target_language}',
                'text': translation[:80],
            })

        clip = audio_by_id.get(sid)
        # A stored fit is a measurement already made, even when the file has since
        # been moved; only probe again when there is no report.
        fit = (clip or {}).get('fit') or {}
        clip_seconds = fit.get('clip_seconds')
        if clip and Path(str(clip.get('path') or '')).is_file():
            with_audio += 1
            if clip_seconds is None and ffprobe:
                try:
                    clip_seconds = _probe_duration(ffprobe, str(clip['path']))
                except (subprocess.SubprocessError, ValueError, OSError):
                    clip_seconds = None
        else:
            missing_audio.append({'id': sid, 'start': float(segment.get('start') or 0),
                                  'text': translation[:80]})

        if clip_seconds is not None and clip_seconds - cue > 0.05:
            overruns.append({
                'id': sid, 'start': float(segment.get('start') or 0),
                'slot': round(cue, 2), 'clip': round(float(clip_seconds), 2),
                'overrun': round(float(clip_seconds) - cue, 2),
                'text': translation[:60],
            })
        # ~14 characters a second is already fast for subtitles.
        if len(translation) / cue > 14:
            long_lines.append({
                'id': sid, 'start': float(segment.get('start') or 0),
                'chars': len(translation), 'slot': round(cue, 2),
                'per_second': round(len(translation) / cue, 1), 'text': translation[:60],
            })

    overlaps = [item for item in segment_tts.timing_problems(segments, duration)
                if item.get('kind') == 'overlap']
    return {
        'summary': {
            'segments': len(segments),
            'translated': len(segments) - len(missing_translation) - sum(
                1 for segment in segments if not str(segment.get('text') or '').strip()),
            'with_audio': with_audio,
            'missing_translation': len(missing_translation),
            'missing_audio': len(missing_audio),
            'overruns': len(overruns),
            'long_lines': len(long_lines),
            'overlaps': len(overlaps),
            'script_issues': len(script_issues),
        },
        'problems': {
            'missing_translation': missing_translation[:15],
            'missing_audio': missing_audio[:15],
            'overruns': sorted(overruns, key=lambda item: -item['overrun'])[:15],
            'long_lines': sorted(long_lines, key=lambda item: -item['per_second'])[:15],
            'overlaps': overlaps[:15],
            'script_issues': script_issues[:15],
        },
    }


@app.post('/api/projects/{project_id}/ocr/test')
async def ocr_test(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Read one frame inside the user's OCR box.

    This is the call behind the "Test OCR" button: the user draws a rectangle
    over a paused frame and the text it reads appears before any full-video run.
    The box is saved on the project so a later pass can reuse it, and so the
    choice survives a reload.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = str(project.get('media_path') or '')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before testing OCR.')
    box = ocr_subs.normalize_box(payload.get('box'))
    if box is None:
        raise HTTPException(status_code=409, detail='Draw an OCR box over the preview first.')
    if not ocr_subs.ocr_available():
        raise HTTPException(status_code=503, detail=ocr_subs.INSTALL_HINT)
    try:
        time = float(payload.get('time') or 0.0)
    except (TypeError, ValueError):
        time = 0.0
    source_language = str(payload.get('source_language') or project.get('source_language') or '')
    try:
        result = await run_in_threadpool(
            ocr_subs.read_frame, media_path, time, box, source_language,
        )
    except ocr_subs.OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001 - report the engine's own message
        raise HTTPException(status_code=502, detail=f'OCR failed: {error}') from error
    project['ocr_box'] = box
    persist_project(project_id)
    return {'status': 'ok', **result, 'box': box}


@app.post('/api/projects/{project_id}/ocr/extract')
async def ocr_extract(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Read the burned-in subtitles across the video and replace the transcript.

    The OCR box the user drew is reused for every sampled frame; consecutive
    frames with the same text become one segment with real start/end times.
    The result lands in ``project['segments']`` in exactly the shape the
    existing Translate and Voice steps expect, so the rest of the workflow runs
    unchanged.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = str(project.get('media_path') or '')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before extracting subtitles.')
    box = ocr_subs.normalize_box(payload.get('box') or project.get('ocr_box'))
    if box is None:
        raise HTTPException(status_code=409, detail='Draw an OCR box over the preview first.')
    if not ocr_subs.ocr_available():
        raise HTTPException(status_code=503, detail=ocr_subs.INSTALL_HINT)

    def number(key: str, default: float | None) -> float | None:
        value = payload.get(key)
        if value is None:
            return default
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    start = max(0.0, number('start', 0.0) or 0.0)
    end = number('end', None)
    fps = number('fps', 1.0) or 1.0
    source_language = str(payload.get('source_language') or project.get('source_language') or '')

    loop = asyncio.get_running_loop()

    def report(done: int, total: int) -> None:
        percent = 25 + int(60 * done / max(total, 1))
        try:
            asyncio.run_coroutine_threadsafe(
                emit_progress(
                    project_id, 'Reading subtitles', percent,
                    f'Reading burned-in subtitles: {done}/{total} frames',
                ),
                loop,
            )
        except RuntimeError:
            pass  # the request ended; the work still finishes and is saved

    await emit_progress(project_id, 'Reading subtitles', 20, 'Reading burned-in subtitles…')
    try:
        cues = await run_in_threadpool(
            ocr_subs.extract_cues, media_path, box, source_language,
            start=start, end=end, fps=fps, progress=report,
        )
    except ocr_subs.OCRUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except Exception as error:  # noqa: BLE001 - report the engine's own message
        raise HTTPException(status_code=502, detail=f'OCR failed: {error}') from error

    segments = [
        {
            'id': f'ocr-{uuid.uuid4().hex[:10]}',
            'start': cue['start'],
            'end': cue['end'],
            'speaker': 'Speaker 1',
            'text': cue['text'],
            'translation': '',
        }
        for cue in cues
    ]
    if segments:
        project['segments'] = segments
        project['audio_segments'] = []
        project['ocr_box'] = box
        if source_language and not project.get('source_language'):
            project['source_language'] = source_language
        persist_project(project_id)
    await emit_progress(
        project_id, 'Reading subtitles', 85,
        f'Read {len(segments)} subtitle lines.' if segments else 'No burned-in text found in the box.',
    )
    return {'status': 'ok', 'count': len(segments), 'segments': segments, 'box': box}


@app.get('/api/projects/{project_id}/quality')
async def project_quality(project_id: str) -> dict[str, Any]:
    """A pre-export check: the lines a viewer would notice are wrong."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    return await run_in_threadpool(_quality_report, project)


@app.get('/api/projects/{project_id}/segment-timing')
async def get_segment_timing(project_id: str) -> dict[str, Any]:
    """Overlaps, invalid timecodes, and segments that run past the video."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    problems = segment_tts.timing_problems(project.get('segments', []), _media_duration_seconds(project))
    return {'status': 'ok', 'problems': problems}


@app.get('/api/projects')
async def list_projects() -> list[ProjectSummary]:
    return [ProjectSummary(**project) for project in projects.values()]


@app.get('/api/projects/{project_id}')
async def get_project(project_id: str) -> ProjectSummary:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f'Project {project_id} not found')
    return ProjectSummary(**project)


@app.get('/api/projects/{project_id}/glossary')
async def get_project_glossary(project_id: str) -> dict[str, str]:
    """The project's term list used by the translation prompt."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f'Project {project_id} not found')
    return {'glossary': str(project.get('glossary') or '')}


@app.post('/api/projects/{project_id}/glossary')
async def set_project_glossary(project_id: str, payload: dict[str, Any]) -> dict[str, str]:
    """Replace the term list: one ``source=translation`` entry per line."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f'Project {project_id} not found')
    project['glossary'] = str(payload.get('glossary') or '')[:8000]
    persist_project(project_id)
    return {'status': 'ok', 'glossary': project['glossary']}


@app.delete('/api/projects/{project_id}')
async def delete_project(project_id: str) -> dict[str, str]:
    with _PROJECTS_LOCK:
        if project_id not in projects:
            raise HTTPException(status_code=404, detail=f'Project {project_id} not found')
        projects.pop(project_id)
        with _open_project_db() as connection:
            connection.execute('DELETE FROM projects WHERE id = ?', (project_id,))
    await run_in_threadpool(shutil.rmtree, DATA_ROOT / project_id, True)
    return {'status': 'ok', 'deleted': project_id}


@app.delete('/api/projects')
async def delete_all_projects() -> dict[str, Any]:
    """Clear the whole project history: rows, in-memory state, and data folders."""
    with _PROJECTS_LOCK:
        project_ids = list(projects.keys())
        count = len(project_ids)
        for project_id in project_ids:
            projects.pop(project_id, None)
        with _open_project_db() as connection:
            connection.execute('DELETE FROM projects')
    for project_id in project_ids:
        await run_in_threadpool(shutil.rmtree, DATA_ROOT / project_id, True)
    return {'status': 'ok', 'deleted': count}


@app.get('/api/projects/{project_id}/workspace')
async def get_project_workspace(project_id: str) -> dict[str, Any]:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail=f'Project {project_id} not found')
    segments = project.get('segments', [])
    # Heal projects whose saved nonverbal layer predates ASR-backed analysis
    # (older analyzer kept whole non-Latin dialogues as "vocalizations").
    if _vocal_events_need_refresh(project):
        try:
            refreshed = await run_in_threadpool(
                _analyze_project_vocals, project_id, project,
                list(segments), False,
            )
            if refreshed:
                persist_project(project_id)
        except Exception:
            pass
    return {
        'project': ProjectSummary(**project),
        'segments': segments,
        'audio_segments': project.get('audio_segments', []),
        'chunks': project.get('chunks', []),
        'chunk_seconds': project.get('chunk_seconds'),
        'parts_count': (
            len(list(Path(str(project['parts_dir'])).glob('part_*.mp4')))
            if project.get('parts_dir') and Path(str(project['parts_dir'])).is_dir() else 0
        ),
        'export_folder': project.get('export_folder'),
        'glossary': str(project.get('glossary') or ''),
        # The Undo banner survives a reload because the backup lives on disk.
        'can_undo_overlaps': (_overlap_backup_dir(project_id) / 'audio_segments.json').is_file(),
        'separated': bool(
            (project.get('stems') or {}).get('sfx')
            and Path(str((project.get('stems') or {})['sfx'])).is_file()
        ),
        'vocal_events': project.get('vocal_events', []),
        'workflow': {
            'imported': bool(project.get('media_path') and Path(project['media_path']).is_file()),
            'chunked': bool(project.get('chunks')),
            'transcribed': bool(segments),
            'translated': bool(segments) and all(segment.get('translation') for segment in segments),
            'dubbed': bool(project.get('audio_segments')),
            'subtitles_exported': bool(project.get('subtitle_path') and Path(project['subtitle_path']).is_file()),
            'video_ready': bool(project.get('video_path') and Path(project['video_path']).is_file()),
        },
    }


def _file_response_with_range(request: Request, path: Path, media_type: str, filename: str | None = None):
    """Serve a file with HTTP Range support.

    Starlette's FileResponse ignores Range headers, and Chromium then reports
    `seekable = [0, 0]` for <video>/<audio> backed by such a response — every
    skip/seek clamps back to zero. Handle byte ranges here instead.
    """
    file_size = path.stat().st_size
    headers: dict[str, str] = {'accept-ranges': 'bytes'}
    if filename:
        headers['content-disposition'] = f"attachment; filename*=utf-8''{quote(filename)}"
    start, end, status = 0, file_size - 1, 200
    range_header = request.headers.get('range')
    if range_header:
        match = re.fullmatch(r'bytes=(\d*)-(\d*)', range_header.strip())
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                end = int(match.group(2)) if match.group(2) else file_size - 1
            else:  # suffix form: last N bytes
                start = max(0, file_size - int(match.group(2)))
                end = file_size - 1
            end = min(end, file_size - 1)
            if start > end or start >= file_size:
                return StreamingResponse(
                    iter(()),
                    status_code=416,
                    headers={'content-range': f'bytes */{file_size}'},
                )
            status = 206
            headers['content-range'] = f'bytes {start}-{end}/{file_size}'

    def byte_stream():
        with path.open('rb') as handle:
            handle.seek(start)
            remaining = end - start + 1
            while remaining > 0:
                chunk = handle.read(min(1024 * 256, remaining))
                if not chunk:
                    break
                remaining -= len(chunk)
                yield chunk

    return StreamingResponse(byte_stream(), status_code=status, media_type=media_type, headers=headers)


@app.get('/api/projects/{project_id}/media')
async def get_project_media(project_id: str, request: Request):
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=404, detail='Imported video is not available')
    media_types = {
        '.mp4': 'video/mp4', '.m4v': 'video/mp4', '.webm': 'video/webm',
        '.mkv': 'video/x-matroska', '.mov': 'video/quicktime', '.avi': 'video/x-msvideo',
    }
    media_type = media_types.get(Path(media_path).suffix.lower(), 'video/mp4')
    return _file_response_with_range(request, Path(media_path), media_type, project.get('media_name', 'source-video'))


_LOGO_EXTENSIONS = frozenset({'.png', '.jpg', '.jpeg', '.webp', '.gif'})
_SPONSOR_EXTENSIONS = frozenset({'.mp4', '.mov', '.webm', '.mkv', '.m4v'})


def _overlays_dir() -> Path:
    directory = DATA_ROOT / '_overlays'
    directory.mkdir(parents=True, exist_ok=True)
    return directory


_OVERLAY_NAME_RE = re.compile(r'^[A-Za-z0-9._-]+$')


def _resolve_overlay_file(filename: str | None) -> Path | None:
    raw = str(filename or '').strip()
    if not raw or '..' in raw or not _OVERLAY_NAME_RE.fullmatch(raw):
        return None
    base = _overlays_dir().resolve()
    try:
        candidate = (base / raw).resolve()
    except OSError:
        return None
    if not candidate.is_relative_to(base):
        return None
    return candidate if candidate.is_file() else None


@app.post('/api/overlays/upload')
async def upload_overlay_asset(kind: str = 'logo', file: UploadFile = File(...)) -> dict[str, Any]:
    clean_kind = str(kind or 'logo').strip().lower()
    if clean_kind not in ('logo', 'sponsor'):
        raise HTTPException(status_code=400, detail='Overlay kind must be "logo" or "sponsor".')
    original_name = Path(file.filename or f'{clean_kind}.bin').name
    suffix = Path(original_name).suffix.lower()
    allowed = _LOGO_EXTENSIONS if clean_kind == 'logo' else _SPONSOR_EXTENSIONS
    if suffix not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f'Unsupported {clean_kind} file type "{suffix or "unknown"}". Allowed: {", ".join(sorted(allowed))}',
        )
    dest_name = f'{clean_kind}_{uuid.uuid4().hex[:12]}{suffix}'
    dest_path = _overlays_dir() / dest_name
    total = 0
    with dest_path.open('wb') as out:
        while True:
            chunk = await file.read(1024 * 512)
            if not chunk:
                break
            out.write(chunk)
            total += len(chunk)
    if total == 0:
        dest_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail='Uploaded overlay file is empty.')
    return {
        'filename': dest_name,
        'original_name': original_name,
        'kind': clean_kind,
        'size_bytes': total,
        'url': f'/api/overlays/{dest_name}',
    }


@app.get('/api/overlays/{filename}')
async def get_overlay_asset(filename: str, request: Request):
    path = _resolve_overlay_file(filename)
    if path is None:
        raise HTTPException(status_code=404, detail='Overlay asset not found')
    suffix = path.suffix.lower()
    if suffix in _LOGO_EXTENSIONS:
        img_types = {
            '.png': 'image/png', '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg',
            '.webp': 'image/webp', '.gif': 'image/gif',
        }
        return FileResponse(str(path), media_type=img_types.get(suffix, 'image/png'), filename=path.name)
    vid_types = {
        '.mp4': 'video/mp4', '.m4v': 'video/mp4', '.webm': 'video/webm',
        '.mkv': 'video/x-matroska', '.mov': 'video/quicktime',
    }
    return _file_response_with_range(request, path, vid_types.get(suffix, 'video/mp4'), path.name)


# --- Timeline visuals -------------------------------------------------------
# Real editors draw an audio waveform inside every audio clip and a filmstrip
# inside the video clip. Both are derived from the imported media and cached
# next to it, so opening a project only pays the cost once.

TIMELINE_PEAK_BUCKETS = 160
TIMELINE_THUMB_COUNT = 24
TIMELINE_THUMB_COLS = 6
_timeline_thumb_lock = threading.Lock()


def _timeline_duration(project: dict[str, Any], media_path: Path) -> float:
    """Exact media duration, falling back to the stored HH:MM:SS string."""
    ffprobe = find_media_tool('ffprobe')
    if ffprobe:
        try:
            duration = _probe_duration(ffprobe, str(media_path))
            if duration > 0:
                return duration
        except Exception:
            pass
    try:
        hours, minutes, seconds = (float(part) for part in str(project.get('duration', '0:0:0')).split(':'))
        return max(0.0, hours * 3600 + minutes * 60 + seconds)
    except Exception:
        return 0.0


def _read_waveform_peaks(path: str, buckets: int) -> tuple[float, tuple[float, ...]]:
    """Peak envelope and natural length of a short clip.

    numpy/soundfile keep decoding off the event loop. Returns ``(0.0, ())``
    when the file cannot be decoded; the timeline then draws a flat clip
    instead of failing.
    """
    try:
        import numpy as np
        import soundfile as sf

        samples, rate = sf.read(path, dtype='float32', always_2d=True)
        if samples.size == 0 or rate <= 0:
            return 0.0, tuple()
        mono = samples.mean(axis=1) if samples.shape[1] > 1 else samples[:, 0]
        edges = np.linspace(0, mono.size, buckets + 1).astype(int)
        peaks = tuple(
            float(np.max(np.abs(mono[start:end]))) if end > start else 0.0
            for start, end in zip(edges[:-1], edges[1:])
        )
        return mono.size / float(rate), peaks
    except Exception:
        return 0.0, tuple()


@lru_cache(maxsize=2048)
def _cached_waveform_peaks(path: str, mtime_ns: int, buckets: int) -> tuple[float, tuple[float, ...]]:
    # mtime_ns is part of the key so regenerated takes invalidate the cache.
    del mtime_ns
    return _read_waveform_peaks(path, buckets)


def _build_timeline_thumbnails(project_id: str, media_path: Path, duration: float) -> dict[str, Any] | None:
    """Extract a grid of frames from the media and tile them into one JPEG.

    Each frame is grabbed with its own fast seek instead of decoding the whole
    movie, so a two-hour film still produces a filmstrip in a few seconds.
    """
    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg or duration <= 0:
        return None
    cache_dir = DATA_ROOT / project_id / 'timeline'
    cache_dir.mkdir(parents=True, exist_ok=True)
    stamp = media_path.stat().st_mtime_ns
    count = TIMELINE_THUMB_COUNT
    cols = TIMELINE_THUMB_COLS
    rows = math.ceil(count / cols)
    sprite = cache_dir / f'thumbs-{stamp}.jpg'
    meta_path = cache_dir / f'thumbs-{stamp}.json'
    if sprite.is_file() and meta_path.is_file():
        try:
            return json.loads(meta_path.read_text(encoding='utf-8'))
        except (OSError, json.JSONDecodeError):
            pass
    with _timeline_thumb_lock:
        if sprite.is_file() and meta_path.is_file():
            try:
                return json.loads(meta_path.read_text(encoding='utf-8'))
            except (OSError, json.JSONDecodeError):
                pass
        frames_dir = cache_dir / f'frames-{stamp}'
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        frames = [frames_dir / f'{index:03d}.jpg' for index in range(count)]

        def grab(index: int) -> None:
            timestamp = duration * (index + 0.5) / count
            subprocess.run(
                [ffmpeg, '-y', '-loglevel', 'error', '-ss', f'{timestamp:.3f}', '-i', str(media_path),
                 '-frames:v', '1', '-vf', 'scale=160:-2', '-q:v', '4', str(frames[index])],
                capture_output=True,
                timeout=60,
            )

        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(grab, range(count)))
        existing = [frame for frame in frames if frame.is_file() and frame.stat().st_size > 0]
        if not existing:
            shutil.rmtree(frames_dir, ignore_errors=True)
            return None
        fallback = existing[0]
        for frame in frames:
            if not (frame.is_file() and frame.stat().st_size > 0):
                shutil.copyfile(fallback, frame)
        try:
            subprocess.run(
                [ffmpeg, '-y', '-loglevel', 'error', '-framerate', '1', '-start_number', '0',
                 '-i', str(frames_dir / '%03d.jpg'), '-vf', f'tile={cols}x{rows}:padding=0:margin=0',
                 '-frames:v', '1', '-q:v', '4', str(sprite)],
                check=True,
                capture_output=True,
                timeout=120,
            )
        except Exception:
            sprite.unlink(missing_ok=True)
            shutil.rmtree(frames_dir, ignore_errors=True)
            return None
        shutil.rmtree(frames_dir, ignore_errors=True)
        meta = {
            'url': f'/api/projects/{project_id}/timeline/thumbnails.jpg?v={stamp}',
            'count': count,
            'cols': cols,
            'rows': rows,
            'step': duration / count,
            'duration': duration,
        }
        meta_path.write_text(json.dumps(meta), encoding='utf-8')
        # Keep exactly one filmstrip per project.
        for old in cache_dir.glob('thumbs-*.jpg'):
            if old != sprite:
                old.unlink(missing_ok=True)
        for old in cache_dir.glob('thumbs-*.json'):
            if old != meta_path:
                old.unlink(missing_ok=True)
        return meta


@app.get('/api/projects/{project_id}/timeline/thumbnails')
async def get_timeline_thumbnails(project_id: str) -> dict[str, Any]:
    """Filmstrip metadata for the video track (generated once, then cached)."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before loading timeline thumbnails')
    duration = _timeline_duration(project, Path(media_path))
    meta = await run_in_threadpool(_build_timeline_thumbnails, project_id, Path(media_path), duration)
    if meta is None:
        raise HTTPException(status_code=503, detail='Timeline thumbnails need FFmpeg, which is not available')
    return meta


@app.get('/api/projects/{project_id}/timeline/thumbnails.jpg')
async def get_timeline_thumbnails_image(project_id: str):
    """Serve the cached filmstrip. The URL carries the media mtime for cache busting."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=404, detail='Imported video is not available')
    stamp = Path(media_path).stat().st_mtime_ns
    sprite = DATA_ROOT / project_id / 'timeline' / f'thumbs-{stamp}.jpg'
    if not sprite.is_file():
        raise HTTPException(status_code=404, detail='Timeline thumbnails have not been generated yet')
    return FileResponse(
        str(sprite),
        media_type='image/jpeg',
        headers={'cache-control': 'public, max-age=31536000, immutable'},
    )


@app.get('/api/projects/{project_id}/timeline/peaks')
async def get_timeline_peaks(project_id: str) -> dict[str, Any]:
    """Waveform envelopes for the dubbed clips, normalized across the project."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    rows = project.get('audio_segments', [])

    def compute() -> list[tuple[int, dict[str, Any], float, tuple[float, ...]]]:
        measured: list[tuple[int, dict[str, Any], float, tuple[float, ...]]] = []
        for index, row in enumerate(rows):
            path = str(row.get('path') or '')
            if not path or not Path(path).is_file():
                continue
            try:
                mtime_ns = Path(path).stat().st_mtime_ns
            except OSError:
                continue
            seconds, peaks = _cached_waveform_peaks(path, mtime_ns, TIMELINE_PEAK_BUCKETS)
            if peaks:
                measured.append((index, row, seconds, peaks))
        return measured

    measured = await run_in_threadpool(compute)
    loudest = max((max(peaks) for _, _, _, peaks in measured), default=0.0) or 1.0
    clips = [
        {
            'index': index + 1,
            'id': str(row.get('id') or ''),
            'seconds': round(seconds, 3),
            'peaks': [round(min(1.0, value / loudest), 3) for value in peaks],
        }
        for index, row, seconds, peaks in measured
    ]
    return {'buckets': TIMELINE_PEAK_BUCKETS, 'clips': clips}


@app.post('/api/projects')
async def create_project(payload: ProjectRequest) -> ProjectSummary:
    project_id = str(uuid.uuid4())
    project = ProjectSummary(
        id=project_id,
        name=payload.name,
        mode=payload.mode,
        status='Queued',
        progress=5,
        duration='00:00:00',
    )
    projects[project_id] = {
        **project.model_dump(), 'media_path': None, 'segments': [], 'audio_segments': [],
        'target_language': payload.target_language or 'Khmer',
        # Project-wide term list ("王明=វ៉ាង មីង" lines). Empty by default.
        'glossary': payload.glossary or '',
    }
    persist_project(project_id)
    return project


async def _finalize_single_imported_media(
    project_id: str,
    project: dict[str, Any],
    destination: Path,
    original_name: str,
) -> dict[str, Any]:
    await emit_progress(project_id, 'Importing video', 90, f'Analyzing {original_name}...')
    project['media_path'] = str(destination)
    project['media_name'] = original_name
    project['has_media'] = True
    project['segments'] = []
    project['audio_segments'] = []
    shutil.rmtree(DATA_ROOT / project_id / 'chunks', ignore_errors=True)
    project['chunks'] = []
    project['chunk_seconds'] = None
    shutil.rmtree(DATA_ROOT / project_id / 'stems', ignore_errors=True)
    project['stems'] = None
    project['vocal_events'] = []
    project['status'] = 'Ready'
    project['progress'] = 5
    metadata: dict[str, Any] = {'duration': '00:00:00', 'resolution': 'Unknown'}
    ffprobe = find_media_tool('ffprobe')
    if ffprobe:
        try:
            def _probe() -> dict[str, Any]:
                probe = subprocess.run(
                    [ffprobe, '-v', 'error', '-show_entries', 'format=duration:stream=width,height', '-of', 'json', str(destination)],
                    check=True,
                    capture_output=True,
                    text=True,
                )
                return json.loads(probe.stdout)

            probe_data = await run_in_threadpool(_probe)
            exact_duration = float(probe_data.get('format', {}).get('duration', 0))
            duration = int(exact_duration)
            metadata['duration'] = f'{duration // 3600:02}:{duration // 60 % 60:02}:{duration % 60:02}'
            video_stream = next((stream for stream in probe_data.get('streams', []) if stream.get('width') and stream.get('height')), None)
            if video_stream:
                metadata['resolution'] = f"{video_stream['width']}x{video_stream['height']}"
            project['duration'] = metadata['duration']
            # The display string is whole seconds; the exact length is what the
            # dub's timing is clamped to.
            project['duration_seconds'] = round(exact_duration, 3)
            project['media_resolution'] = metadata['resolution']
            project['media_size'] = destination.stat().st_size
        except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
            destination.unlink(missing_ok=True)
            project['media_path'] = None
            project['has_media'] = False
            persist_project(project_id)
            raise HTTPException(status_code=415, detail=f'Could not read the uploaded video: {error}') from error
    persist_project(project_id)
    await emit_progress(project_id, 'Importing video', 100, f'{original_name} imported ({metadata["duration"]} · {metadata["resolution"]})')
    return {
        'project_id': project_id,
        'filename': original_name,
        'size': destination.stat().st_size,
        **metadata,
    }


@app.post('/api/projects/{project_id}/media')
async def upload_project_media(project_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')

    original_name = Path(file.filename or 'video').name
    extension = Path(original_name).suffix.lower()
    if extension not in {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}:
        raise HTTPException(status_code=415, detail='Choose an MP4, MOV, MKV, WebM, AVI, or M4V video')

    media_dir = DATA_ROOT / project_id
    media_dir.mkdir(parents=True, exist_ok=True)
    destination = media_dir / f'original{extension}'
    await emit_progress(project_id, 'Importing video', 10, f'Saving {original_name}...')
    try:
        written = 0
        last_pct = 10
        expected_size = int(getattr(file, 'size', 0) or 0)
        with destination.open('wb') as output:
            while chunk := await file.read(1024 * 1024):
                output.write(chunk)
                written += len(chunk)
                if expected_size > 0:
                    pct = min(85, 10 + int(written * 75 / expected_size))
                    if pct >= last_pct + 8:
                        last_pct = pct
                        await emit_progress(
                            project_id,
                            'Importing video',
                            pct,
                            f'Saving {original_name} ({written / 2**20:.0f} / {expected_size / 2**20:.0f} MB)...',
                        )
    except Exception:
        destination.unlink(missing_ok=True)
        raise
    finally:
        await file.close()

    return await _finalize_single_imported_media(project_id, project, destination, original_name)


def _probe_media_stream_info(ffprobe: str, media_path: Path) -> dict[str, Any]:
    """Read duration, video dimensions/codec, and audio presence via ffprobe."""
    probe = subprocess.run(
        [
            ffprobe, '-v', 'error',
            '-show_entries', 'format=duration:stream=codec_type,codec_name,width,height,pix_fmt',
            '-of', 'json',
            str(media_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    data = json.loads(probe.stdout)
    streams = data.get('streams') or []
    vstream = next((s for s in streams if s.get('codec_type') == 'video'), {})
    astream = next((s for s in streams if s.get('codec_type') == 'audio'), None)
    return {
        'duration': max(0.0, float(data.get('format', {}).get('duration', 0) or 0)),
        'width': int(vstream.get('width') or 0),
        'height': int(vstream.get('height') or 0),
        'vcodec': str(vstream.get('codec_name') or ''),
        'pix_fmt': str(vstream.get('pix_fmt') or ''),
        'has_audio': astream is not None,
        'acodec': str(astream.get('codec_name') or '') if astream else '',
    }


def _concat_videos_ffmpeg(ffmpeg: str, part_paths: list[Path], probes: list[dict[str, Any]],
                          destination: Path, work_dir: Path) -> str:
    """Concatenate multiple videos into `destination`.

    Tries fast stream-copy concat first when every part shares codec, resolution,
    and audio layout; falls back cleanly to a normalized H.264/AAC re-encode so
    mixed resolutions/codecs or silent parts never fail.
    """
    concat_list = work_dir / 'concat.txt'
    lines = []
    for part in part_paths:
        escaped = str(part.resolve()).replace('\\', '/').replace("'", "'\\''")
        lines.append(f"file '{escaped}'")
    concat_list.write_text('\n'.join(lines) + '\n', encoding='utf-8')

    can_copy = (
        len({p['vcodec'] for p in probes}) == 1
        and bool(probes[0]['vcodec'])
        and len({(p['width'], p['height']) for p in probes}) == 1
        and probes[0]['width'] > 0 and probes[0]['height'] > 0
        and len({p['has_audio'] for p in probes}) == 1
        and len({p['acodec'] for p in probes}) == 1
    )
    if can_copy:
        copy_cmd = [
            ffmpeg, '-y', '-f', 'concat', '-safe', '0',
            '-i', str(concat_list),
            '-c', 'copy', '-movflags', '+faststart',
            str(destination),
        ]
        copy_res = subprocess.run(copy_cmd, capture_output=True, text=True)
        if copy_res.returncode == 0 and destination.is_file() and destination.stat().st_size > 0:
            concat_list.unlink(missing_ok=True)
            return 'copy'

    # Normalized re-encode fallback (handles mixed resolutions, codecs, or silent parts).
    target_w = next((p['width'] for p in probes if p['width'] > 0), 1280)
    target_h = next((p['height'] for p in probes if p['height'] > 0), 720)
    target_w += target_w % 2
    target_h += target_h % 2

    cmd = [ffmpeg, '-y']
    for part in part_paths:
        cmd.extend(['-i', str(part)])

    filters: list[str] = []
    concat_inputs: list[str] = []
    for idx, info in enumerate(probes):
        filters.append(
            f'[{idx}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,'
            f'pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,setsar=1,format=yuv420p[v{idx}]'
        )
        if info['has_audio']:
            filters.append(
                f'[{idx}:a]aresample=48000,aformat=sample_fmts=fltp:channel_layouts=stereo[a{idx}]'
            )
        else:
            dur = max(0.1, float(info['duration'] or 1.0))
            filters.append(
                f'anullsrc=channel_layout=stereo:sample_rate=48000,atrim=0:{dur:.3f},asetpts=PTS-STARTPTS[a{idx}]'
            )
        concat_inputs.append(f'[v{idx}][a{idx}]')

    filters.append(f'{"".join(concat_inputs)}concat=n={len(part_paths)}:v=1:a=1[outv][outa]')
    cmd.extend([
        '-filter_complex', ';'.join(filters),
        '-map', '[outv]', '-map', '[outa]',
        '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
        '-c:a', 'aac', '-b:a', '192k',
        '-movflags', '+faststart',
        str(destination),
    ])
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True)
    finally:
        concat_list.unlink(missing_ok=True)
    return 'reencode'


@app.post('/api/projects/{project_id}/media/merge')
async def merge_project_media(project_id: str, files: list[UploadFile] = File(...)) -> dict[str, Any]:
    """Upload multiple part videos and concatenate them into one project timeline.

    Preserves each original part's exact timeline boundary in ``project['chunks']``
    so Video Parts and per-part export match the uploaded parts immediately.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    if not files:
        raise HTTPException(status_code=400, detail='Select at least one video file to merge')
    if len(files) == 1:
        res = await upload_project_media(project_id, files[0])
        return {**res, 'merged_count': 1, 'chunks': [], 'method': 'single'}

    allowed_exts = {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}
    validated_uploads: list[tuple[int, UploadFile, str, str]] = []
    for idx, upload in enumerate(files, start=1):
        original_name = Path(upload.filename or f'part_{idx:03d}.mp4').name
        extension = Path(original_name).suffix.lower()
        if extension not in allowed_exts:
            for item in files:
                try:
                    await item.close()
                except Exception:
                    pass
            raise HTTPException(
                status_code=415,
                detail=f'Unsupported video file "{original_name}". Use MP4, MOV, MKV, WebM, AVI, or M4V.',
            )
        validated_uploads.append((idx, upload, original_name, extension))

    ffmpeg = find_media_tool('ffmpeg')
    ffprobe = find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        for item in files:
            try:
                await item.close()
            except Exception:
                pass
        raise HTTPException(status_code=503, detail='FFmpeg and ffprobe must be installed to merge videos')

    media_dir = DATA_ROOT / project_id
    media_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = media_dir / 'chunks'
    shutil.rmtree(chunks_dir, ignore_errors=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    part_paths: list[Path] = []
    part_names: list[str] = []
    try:
        for idx, upload, original_name, extension in validated_uploads:
            part_dest = chunks_dir / f'part_{idx:03d}{extension}'
            with part_dest.open('wb') as out_fh:
                while chunk := await upload.read(1024 * 1024):
                    out_fh.write(chunk)
            await upload.close()
            part_paths.append(part_dest)
            part_names.append(original_name)
    except Exception:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        for upload in files:
            try:
                await upload.close()
            except Exception:
                pass
        raise

    return await _finalize_merged_media(
        project_id, project, part_paths, part_names, media_dir, chunks_dir, ffmpeg, ffprobe,
    )


async def _finalize_merged_media(
    project_id: str,
    project: dict[str, Any],
    part_paths: list[Path],
    part_names: list[str],
    media_dir: Path,
    chunks_dir: Path,
    ffmpeg: str,
    ffprobe: str,
) -> dict[str, Any]:
    total_parts = len(part_paths)
    try:
        probes: list[dict[str, Any]] = []
        for idx, p in enumerate(part_paths, start=1):
            pct = 60 + int((idx - 1) * 18 / max(1, total_parts))
            await emit_progress(project_id, 'Importing video', pct, f'Analyzing video {idx} of {total_parts}: {part_names[idx - 1]}...')
            probes.append(await run_in_threadpool(_probe_media_stream_info, ffprobe, p))
        destination = media_dir / 'original.mp4'
        await emit_progress(project_id, 'Importing video', 82, f'Merging {total_parts} videos into timeline...')
        method = await run_in_threadpool(_concat_videos_ffmpeg, ffmpeg, part_paths, probes, destination, media_dir)
        await emit_progress(project_id, 'Importing video', 95, 'Verifying combined video...')
        final_info = await run_in_threadpool(_probe_media_stream_info, ffprobe, destination)
    except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        detail = error.stderr[-1000:] if isinstance(error, subprocess.CalledProcessError) and error.stderr else str(error)
        raise HTTPException(status_code=415, detail=f'Could not merge uploaded videos: {detail}') from error

    built_chunks: list[dict[str, Any]] = []
    cursor = 0.0
    for idx, (part_path, part_name, info) in enumerate(zip(part_paths, part_names, probes), start=1):
        dur = round(float(info['duration']), 3)
        built_chunks.append({
            'index': idx,
            'start': round(cursor, 3),
            'end': round(cursor + dur, 3),
            'duration': dur,
            'path': str(part_path),
            'name': part_name,
        })
        cursor += dur

    exact_duration = float(final_info['duration'] or cursor)
    total_sec = int(exact_duration)
    duration_str = f'{total_sec // 3600:02}:{total_sec // 60 % 60:02}:{total_sec % 60:02}'
    resolution_str = (
        f"{final_info['width']}x{final_info['height']}"
        if final_info['width'] and final_info['height']
        else 'Unknown'
    )
    merged_label = f'{Path(part_names[0]).stem} (+{len(part_names) - 1} parts).mp4'

    project['media_path'] = str(destination)
    project['media_name'] = merged_label
    project['has_media'] = True
    project['segments'] = []
    project['audio_segments'] = []
    project['chunks'] = built_chunks
    project['chunk_seconds'] = None
    shutil.rmtree(DATA_ROOT / project_id / 'stems', ignore_errors=True)
    project['stems'] = None
    project['vocal_events'] = []
    project['status'] = 'Ready'
    project['progress'] = 5
    project['duration'] = duration_str
    project['duration_seconds'] = round(exact_duration, 3)
    project['media_resolution'] = resolution_str
    project['media_size'] = destination.stat().st_size
    persist_project(project_id)
    await emit_progress(project_id, 'Importing video', 100, f'Merged {total_parts} videos ({duration_str} · {resolution_str})')

    return {
        'project_id': project_id,
        'filename': merged_label,
        'size': destination.stat().st_size,
        'duration': duration_str,
        'resolution': resolution_str,
        'merged_count': len(part_paths),
        'chunks': built_chunks,
        'method': method,
    }


@app.post('/api/local-media/pick-files')
async def pick_local_video_files(multiple: bool = True) -> dict[str, Any]:
    """Open the native OS video picker so Chromium never prompts an untrusted upload dialog."""
    from . import local_picker

    return await run_in_threadpool(local_picker.pick_video_files, multiple)


@app.post('/api/local-media/pick-folder')
async def pick_local_video_folder() -> dict[str, Any]:
    """Open the native OS folder picker and list all videos inside in natural part order."""
    from . import local_picker

    return await run_in_threadpool(local_picker.pick_video_folder)


def _is_forbidden_system_path(resolved: Path) -> bool:
    """True when `resolved` points to OS system folders or UNC network paths."""
    raw = str(resolved)
    if raw.startswith('\\\\'):
        return True
    if os.name == 'nt':
        lowered = raw.lower()
        blocked_roots = [
            os.environ.get('WINDIR', r'C:\Windows'),
            os.environ.get('ProgramFiles', r'C:\Program Files'),
            os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)'),
            os.environ.get('ProgramData', r'C:\ProgramData'),
        ]
        for root in blocked_roots:
            if not root:
                continue
            try:
                root_resolved = str(Path(root).resolve()).lower().rstrip('\\')
            except OSError:
                continue
            if lowered == root_resolved or lowered.startswith(root_resolved + '\\'):
                return True
    return False


def _validate_local_media_path(raw_path: str) -> Path:
    cleaned = str(raw_path or '').strip()
    if not cleaned:
        raise HTTPException(status_code=400, detail='A local video path is required')
    if cleaned.startswith('\\\\'):
        raise HTTPException(status_code=400, detail='Network UNC paths are not allowed for local import')
    source = Path(cleaned).expanduser()
    try:
        resolved = source.resolve()
    except OSError as error:
        raise HTTPException(status_code=400, detail=f'Invalid local video path: {error}') from error
    if _is_forbidden_system_path(resolved):
        raise HTTPException(status_code=403, detail='Importing files from system directories is not allowed')
    extension = resolved.suffix.lower()
    if extension not in {'.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v'}:
        raise HTTPException(status_code=415, detail='Choose an MP4, MOV, MKV, WebM, AVI, or M4V video')
    if not resolved.is_file():
        raise HTTPException(status_code=404, detail=f'Video file not found: {resolved.name}')
    return resolved


def _validate_export_folder(raw_folder: str) -> Path:
    cleaned = str(raw_folder or '').strip()
    if not cleaned or cleaned.startswith('\\\\'):
        raise HTTPException(status_code=400, detail='Choose a valid local export folder')
    try:
        resolved = Path(cleaned).expanduser().resolve()
    except OSError as error:
        raise HTTPException(status_code=400, detail=f'Invalid export folder: {error}') from error
    if _is_forbidden_system_path(resolved):
        raise HTTPException(status_code=400, detail='Cannot export into a protected system directory')
    for internal_root in (DATA_ROOT, _models_root()):
        try:
            internal_resolved = internal_root.resolve()
        except OSError:
            continue
        if resolved == internal_resolved or resolved.is_relative_to(internal_resolved):
            raise HTTPException(
                status_code=400,
                detail='Cannot export inside DubVibe internal data or models folders. Pick a normal output folder.',
            )
    return resolved


@app.post('/api/projects/{project_id}/media/from-local')
async def import_project_media_from_local(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Import a local video file directly from disk with live progress (no browser upload)."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')

    source = _validate_local_media_path(str(payload.get('path') or ''))
    extension = source.suffix.lower()

    original_name = source.name
    media_dir = DATA_ROOT / project_id
    media_dir.mkdir(parents=True, exist_ok=True)
    destination = media_dir / f'original{extension}'
    total_bytes = max(1, source.stat().st_size)
    await emit_progress(project_id, 'Importing video', 8, f'Importing {original_name}...')

    try:
        copied = 0
        last_pct = 8
        with source.open('rb') as src_fh, destination.open('wb') as dst_fh:
            while True:
                buf = await run_in_threadpool(src_fh.read, 4 * 1024 * 1024)
                if not buf:
                    break
                await run_in_threadpool(dst_fh.write, buf)
                copied += len(buf)
                pct = min(86, 8 + int(copied * 78 / total_bytes))
                if pct >= last_pct + 6:
                    last_pct = pct
                    await emit_progress(
                        project_id,
                        'Importing video',
                        pct,
                        f'Importing {original_name} ({copied / 2**20:.0f} / {total_bytes / 2**20:.0f} MB)...',
                    )
    except Exception:
        destination.unlink(missing_ok=True)
        raise

    return await _finalize_single_imported_media(project_id, project, destination, original_name)


@app.post('/api/projects/{project_id}/media/merge-local')
async def merge_project_media_from_local(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Merge multiple local part videos directly on disk with live progress."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')

    raw_paths = payload.get('paths')
    if not isinstance(raw_paths, list) or not raw_paths:
        raise HTTPException(status_code=400, detail='Select at least one video file to merge')
    if len(raw_paths) == 1:
        res = await import_project_media_from_local(project_id, {'path': raw_paths[0]})
        return {**res, 'merged_count': 1, 'chunks': [], 'method': 'single'}

    sources: list[Path] = []
    for raw in raw_paths:
        sources.append(_validate_local_media_path(str(raw or '')))

    ffmpeg = find_media_tool('ffmpeg')
    ffprobe = find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        raise HTTPException(status_code=503, detail='FFmpeg and ffprobe must be installed to merge videos')

    media_dir = DATA_ROOT / project_id
    media_dir.mkdir(parents=True, exist_ok=True)
    chunks_dir = media_dir / 'chunks'
    shutil.rmtree(chunks_dir, ignore_errors=True)
    chunks_dir.mkdir(parents=True, exist_ok=True)

    total_bytes = max(1, sum(s.stat().st_size for s in sources))
    copied_total = 0
    last_pct = 5
    part_paths: list[Path] = []
    part_names: list[str] = []
    try:
        for idx, src in enumerate(sources, start=1):
            part_dest = chunks_dir / f'part_{idx:03d}{src.suffix.lower()}'
            await emit_progress(
                project_id,
                'Importing video',
                max(5, last_pct),
                f'Importing part {idx} of {len(sources)}: {src.name}...',
            )
            with src.open('rb') as src_fh, part_dest.open('wb') as dst_fh:
                while True:
                    buf = await run_in_threadpool(src_fh.read, 4 * 1024 * 1024)
                    if not buf:
                        break
                    await run_in_threadpool(dst_fh.write, buf)
                    copied_total += len(buf)
                    pct = min(58, 5 + int(copied_total * 53 / total_bytes))
                    if pct >= last_pct + 5:
                        last_pct = pct
                        await emit_progress(
                            project_id,
                            'Importing video',
                            pct,
                            f'Importing part {idx}/{len(sources)}: {src.name} ({copied_total / 2**20:.0f} / {total_bytes / 2**20:.0f} MB)...',
                        )
            part_paths.append(part_dest)
            part_names.append(src.name)
    except Exception:
        shutil.rmtree(chunks_dir, ignore_errors=True)
        raise

    return await _finalize_merged_media(
        project_id, project, part_paths, part_names, media_dir, chunks_dir, ffmpeg, ffprobe,
    )


_DUCK_ENVELOPE_RATE = 1000  # Hz: smooth ramps, tiny file
_DUCK_ATTACK_S = 0.010
_DUCK_RELEASE_S = 0.180


def _dialogue_spans(items: list[dict[str, Any]], duration: float) -> list[tuple[float, float]]:
    """Merged [start, end] spans (seconds) where original dialogue must be ducked."""
    limit = max(0.0, float(duration))
    spans: list[tuple[float, float]] = []
    for item in items:
        try:
            start = max(0.0, float(item.get('start') or 0))
            end = min(limit, float(item.get('end') or start))
        except (TypeError, ValueError):
            continue
        if end - start > 0.01:
            spans.append((start, end))
    spans.sort()
    merged: list[tuple[float, float]] = []
    for start, end in spans:
        if merged and start <= merged[-1][1] + 0.02:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def _write_duck_envelope(path: Path, spans: list[tuple[float, float]],
                         duration: float, level: float,
                         rate: int = _DUCK_ENVELOPE_RATE) -> Path:
    """Write a mono 16-bit gain envelope: 1.0 in gaps, ``level`` across every span.

    The 10 ms look-ahead attack / 180 ms release keep the old sidechain feel
    while holding the bed down over the whole dialogue cue — not just the loud
    part of the dub clip — so vocal bleed left in the separated bed stays
    silent through the line and its tail, then the bed recovers between lines.
    """
    import wave
    import numpy as np

    total = max(1, int(math.ceil(max(float(duration), 0.0) * rate)))
    gain = np.ones(total, dtype=np.float32)
    target = max(0.0, min(1.0, float(level)))
    if target < 0.999:
        attack = max(1, int(round(_DUCK_ATTACK_S * rate)))
        release = max(1, int(round(_DUCK_RELEASE_S * rate)))
        for start, end in spans:
            s = max(0, min(total, int(round(start * rate))))
            e = max(0, min(total, int(round(end * rate))))
            if e <= s:
                continue
            a0 = max(0, s - attack)
            if s > a0:
                gain[a0:s] = np.minimum(
                    gain[a0:s],
                    np.linspace(1.0, target, s - a0, endpoint=False, dtype=np.float32),
                )
            gain[s:e] = np.minimum(gain[s:e], target)
            r1 = min(total, e + release)
            if r1 > e:
                gain[e:r1] = np.minimum(
                    gain[e:r1],
                    np.linspace(target, 1.0, r1 - e, endpoint=False, dtype=np.float32),
                )
    pcm = np.clip(gain, 0.0, 1.0) * 32767.0
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(pcm.astype('<i2').tobytes())
    return path


def _prepare_duck_envelope(path: Path, dialogue_items: list[dict[str, Any]],
                           duration: float, level: float) -> Path | None:
    """Build the dialogue-span ducking envelope, or None when nothing overlaps."""
    spans = _dialogue_spans(dialogue_items, duration)
    if not spans:
        return None
    return _write_duck_envelope(path, spans, duration, level)


def _append_dub_voice_bus(
    filters: list[str],
    source_labels: list[str],
    dub_volume: float,
    out_label: str,
) -> None:
    """Mix dub voice tracks, level speech phrases so quiet TTS drives ducking cleanly, and apply dub gain."""
    raw_label = f'{out_label}_raw'
    filters.append(
        f"{''.join(source_labels)}amix=inputs={len(source_labels)}:duration=longest:normalize=0[{raw_label}]"
    )
    # dynaudnorm brings quiet TTS phrases up to clear speech level while keeping silent gaps at 0.
    gain_chain = 'dynaudnorm=f=150:g=15:p=0.85:m=8.0'
    clamped = max(0.1, min(3.0, float(dub_volume)))
    if abs(clamped - 1.0) > 0.001:
        gain_chain = f'{gain_chain},volume={clamped:.3f}'
    filters.append(f'[{raw_label}]{gain_chain}[{out_label}]')


def _probe_duration(ffprobe: str, media_path: str) -> float:
    probe = subprocess.run(
        [ffprobe, '-v', 'error', '-show_entries', 'format=duration', '-of', 'json', str(media_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    return float(json.loads(probe.stdout)['format']['duration'])


@app.post('/api/process/chunk')
async def process_chunk(payload: ProcessingRequest) -> dict[str, Any]:
    """Split the imported video into fixed-length parts (stream copy, fast).

    Chunks are a processing aid: transcription offsets each part's timestamps
    back onto the global timeline, so translation, dubbing, and export are
    unaffected. Sending chunk_seconds=None removes the split.
    """
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before splitting it')
    ffmpeg = find_media_tool('ffmpeg')
    ffprobe = find_media_tool('ffprobe')
    if not ffmpeg or not ffprobe:
        raise HTTPException(status_code=503, detail='FFmpeg and ffprobe must be installed and available on PATH')

    chunk_dir = DATA_ROOT / payload.project_id / 'chunks'

    def clear_chunks(message: str) -> dict[str, Any]:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        project['chunks'] = []
        project['chunk_seconds'] = None
        persist_project(payload.project_id)
        update_project(payload.project_id, status='Ready')
        return {
            'project_id': payload.project_id,
            'status': 'ok',
            'chunks': [],
            'chunk_seconds': None,
            'count': 0,
            'message': message,
        }

    if not payload.chunk_seconds:
        return clear_chunks('Video chunking removed. Dubbing will use the whole video.')

    chunk_seconds = float(payload.chunk_seconds)
    try:
        duration = _probe_duration(ffprobe, str(media_path))
    except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise HTTPException(status_code=500, detail=f'Could not read the video duration: {error}') from error

    expected = math.ceil(duration / chunk_seconds - 0.001)
    if expected <= 1:
        return clear_chunks('The video is shorter than the chosen part length. No split needed.')

    await emit_progress(payload.project_id, 'Chunking video', 20, f'Splitting the video into {expected} parts...')
    update_project(payload.project_id, status='Processing')

    chunk_dir.mkdir(parents=True, exist_ok=True)
    for old in chunk_dir.glob('chunk_*.mkv'):
        old.unlink()

    # Matroska + stream copy: near-instant and works with any source codec.
    command = [
        ffmpeg, '-y', '-i', str(media_path), '-map', '0', '-c', 'copy',
        '-f', 'segment', '-segment_time', f'{chunk_seconds:.3f}', '-reset_timestamps', '1',
        str(chunk_dir / 'chunk_%04d.mkv'),
    ]
    try:
        await run_in_threadpool(subprocess.run, command, check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as error:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        update_project(payload.project_id, status='Ready')
        detail = error.stderr[-1500:] if error.stderr else str(error)
        raise HTTPException(status_code=500, detail=f'Video splitting failed: {detail}') from error

    files = sorted(chunk_dir.glob('chunk_*.mkv'))
    if not files:
        update_project(payload.project_id, status='Ready')
        raise HTTPException(status_code=500, detail='Video splitting produced no output files')

    chunks: list[dict[str, Any]] = []
    cursor = 0.0
    try:
        for index, path in enumerate(files):
            chunk_duration = _probe_duration(ffprobe, str(path))
            chunks.append({
                'index': index + 1,
                'path': str(path),
                'start': round(cursor, 3),
                'duration': round(chunk_duration, 3),
            })
            cursor += chunk_duration
            await emit_progress(
                payload.project_id, 'Chunking video',
                40 + int(55 * (index + 1) / len(files)),
                f'Indexed part {index + 1} of {len(files)}...',
            )
    except (OSError, ValueError, subprocess.CalledProcessError, json.JSONDecodeError) as error:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        project['chunks'] = []
        project['chunk_seconds'] = None
        persist_project(payload.project_id)
        update_project(payload.project_id, status='Ready')
        raise HTTPException(status_code=500, detail=f'Could not index the split parts: {error}') from error

    project['chunks'] = chunks
    project['chunk_seconds'] = chunk_seconds
    persist_project(payload.project_id)
    await emit_progress(payload.project_id, 'Chunking video', 100, f'Video split into {len(chunks)} parts.')
    update_project(payload.project_id, status='Ready')
    return {
        'project_id': payload.project_id,
        'status': 'ok',
        'chunk_seconds': chunk_seconds,
        'count': len(chunks),
        'chunks': chunks,
        'message': f'Video split into {len(chunks)} parts of about {chunk_seconds / 60:g} minutes.',
    }


_DEMUCS_RUN_LOCK = threading.Lock()


async def _separate_audio(
    project_id: str,
    project: dict[str, Any],
    *,
    splitter_engine: str | None = None,
) -> dict[str, Any]:
    """Split the project's original audio into voice, music, and SFX stems.

    Uses the selected Built-in ONNX BGM Splitter (``studio`` = GPU HTDemucs ONNX /
    fast CPU SCNet, ``light`` = Spleeter 2-stems, ``auto`` = best available) and
    falls back cleanly to PyTorch Demucs 4-stem whenever selected or when ONNX
    weights are absent.
    """
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before separating its audio')

    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg:
        raise HTTPException(status_code=503, detail='FFmpeg must be installed and available on PATH to separate audio')

    import importlib.util
    from backend.app import bgm_splitter

    demucs_pkg_ok = importlib.util.find_spec('demucs') is not None
    demucs_has_cuda = False
    if demucs_pkg_ok:
        try:
            import torch

            demucs_has_cuda = bool(torch.cuda.is_available())
        except Exception:
            demucs_has_cuda = False

    wanted_engine = splitter_engine or model_manager.selected_splitter_engine()
    splitter_order = bgm_splitter.resolve_splitter_order(
        wanted_engine,
        demucs_installed=demucs_pkg_ok,
        demucs_has_cuda=demucs_has_cuda,
    )
    if not splitter_order:
        raise HTTPException(
            status_code=503,
            detail='Audio separation needs the Built-in ONNX BGM Splitter models or the Demucs package (pip install demucs).',
        )

    loop = asyncio.get_running_loop()
    stems_dir = DATA_ROOT / project_id / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)
    update_project(project_id, status='Processing')

    # Try built-in ONNX splitters first when ordered ahead of PyTorch Demucs.
    onnx_error: Exception | None = None
    for candidate in splitter_order:
        if candidate not in ('studio', 'light'):
            break
        label = 'Built-in Studio BGM Splitter (ONNX)' if candidate == 'studio' else 'Built-in Light BGM Splitter (ONNX)'
        await emit_progress(project_id, 'Separating audio', 3, f'Preparing {label}...', engine=candidate)
        last_pct = {'value': -1}

        def _on_onnx_progress(percent: int, _eng: str = candidate, _lbl: str = label) -> None:
            if percent >= last_pct['value'] + 2 or percent >= 99:
                last_pct['value'] = percent
                _emit_progress_from_thread(
                    loop, project_id, 'Separating audio',
                    3 + int(92 * percent / 100),
                    f'Separating voice from music & effects ({_lbl}): {percent}%...',
                    engine=_eng,
                )

        def _run_onnx(_mode: str = candidate) -> dict[str, Any]:
            with _DEMUCS_RUN_LOCK:
                return bgm_splitter.separate_media_onnx(
                    media_path, stems_dir, ffmpeg, mode=_mode, progress_cb=_on_onnx_progress,
                )

        try:
            onnx_res = await run_in_threadpool(_run_onnx)
        except Exception as error:  # noqa: BLE001 — fall through to next splitter candidate
            onnx_error = error
            logger.warning('[separate] ONNX splitter %s failed, falling back: %s', candidate, error)
            continue

        stems_map = {k: str(v) for k, v in onnx_res['stems'].items()}
        project['stems'] = stems_map
        project['separated'] = True
        project['splitter_used'] = f"{onnx_res['engine']}:{onnx_res['device']}"
        try:
            await emit_progress(project_id, 'Separating audio', 97,
                                'Detecting non-speech vocalizations (screams, laughs, gasps)...',
                                engine=candidate)
            await run_in_threadpool(_analyze_project_vocals, project_id, project,
                                    list(project.get('segments') or []), False)
        except Exception as error:  # noqa: BLE001
            project['nonverbal_error'] = str(error)
        await run_in_threadpool(update_project, project_id, status='Ready')
        final_message = (
            f"Voice and background music/SFX separated with {label} "
            f"({onnx_res['engine']} on {onnx_res['device']}). "
            'Exports replace original dialogue with the dub while keeping SFX/music intact.'
        )
        await emit_progress(project_id, 'Separating audio', 100, final_message, engine=candidate)
        return {
            'project_id': project_id,
            'status': 'ok',
            'stems': project['stems'],
            'engine': onnx_res['engine'],
            'device': onnx_res['device'],
            'message': final_message,
        }

    if not demucs_pkg_ok:
        update_project(project_id, status='Ready')
        detail = (
            f'Built-in ONNX splitter failed ({onnx_error}) and Demucs is not installed.'
            if onnx_error else
            'Audio separation needs the Demucs package (pip install demucs), which is not installed in this environment.'
        )
        raise HTTPException(status_code=503, detail=detail)

    await emit_progress(project_id, 'Separating audio', 3,
                        'Preparing the Demucs 4-stem studio separator...',
                        engine='demucs')

    if not model_manager.demucs_installed():
        # First separation run fetches the 4-stem weights once (~80 MB). The
        # model manager owns the resumable job so the Model Manager UI tracks
        # the same download the separation step is waiting on.
        try:
            model_manager.start_download_demucs()
        except ValueError as error:
            update_project(project_id, status='Ready')
            raise HTTPException(status_code=503, detail=str(error)) from error
        last_pct = -1
        deadline = time.monotonic() + 30 * 60
        while True:
            status = model_manager.demucs_status()
            if status.get('installed'):
                break
            pct = int(status.get('progress') or 0)
            if pct != last_pct:
                last_pct = pct
                await emit_progress(project_id, 'Separating audio',
                                    3 + int(17 * pct / 100),
                                    f'Downloading the Demucs 4-stem studio separator: {pct}%...',
                                    engine='demucs')
            if status.get('status') == 'error':
                update_project(project_id, status='Ready')
                detail = status.get('error') or 'unknown download error'
                raise HTTPException(
                    status_code=503,
                    detail=f'The Demucs 4-stem studio separator could not be downloaded: {detail}. Download it in the AI Model Manager and retry.',
                )
            if time.monotonic() > deadline:
                update_project(project_id, status='Ready')
                raise HTTPException(
                    status_code=503,
                    detail='The Demucs 4-stem studio separator download timed out. Open the AI Model Manager to see its progress, then retry.',
                )
            await asyncio.sleep(0.4)

    await emit_progress(project_id, 'Separating audio', 21,
                        'Extracting voice and sound effects from the original audio...',
                        engine='demucs')

    loop = asyncio.get_running_loop()
    stems_dir = DATA_ROOT / project_id / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)
    work_dir = stems_dir / 'separate'
    await run_in_threadpool(shutil.rmtree, work_dir, True)
    work_dir.mkdir(parents=True, exist_ok=True)

    def run_separation() -> dict[str, Path]:
        # Run HTDemucs 4-stem in-process from the managed local checkpoints:
        # works identically in development and the frozen desktop build, and
        # never re-downloads through the Hub cache.
        import torch
        from backend.app import demucs_local

        device, _ = model_manager.resolve_device_compute()
        # Demucs runs on PyTorch (not ctranslate2). Packaged builds ship CPU-only
        # PyTorch, so only pass 'cuda' when torch itself has CUDA compiled & available.
        if device == 'cuda' and not torch.cuda.is_available():
            device = 'cpu'
        last_pct = {'value': -1}

        def on_progress(percent: int) -> None:
            if percent >= last_pct['value'] + 2 or percent >= 99:
                last_pct['value'] = percent
                _emit_progress_from_thread(
                    loop, project_id, 'Separating audio',
                    21 + int(74 * percent / 100),
                    f'Separating voice from music & effects: {percent}%...',
                    engine='demucs',
                )

        with _DEMUCS_RUN_LOCK:
            previous_path = os.environ.get('PATH')
            if ffmpeg:
                os.environ['PATH'] = str(Path(ffmpeg).parent) + os.pathsep + (previous_path or '')
            try:
                written = demucs_local.separate_track(
                    media_path, work_dir, device=device, progress_cb=on_progress,
                )
            finally:
                if previous_path is not None:
                    os.environ['PATH'] = previous_path
        if not written.get('vocals'):
            raise RuntimeError('Audio separation produced no vocal stem')
        return written

    try:
        written = await run_in_threadpool(run_separation)
    except Exception as error:
        update_project(project_id, status='Ready')
        raise HTTPException(status_code=500, detail=f'Audio separation failed: {error}') from error

    if not written:
        update_project(project_id, status='Ready')
        raise HTTPException(status_code=500, detail='Audio separation produced no stems')
    stems_out = Path(written['vocals']).parent
    voices_path = stems_dir / 'original-voices.wav'
    music_path = stems_dir / 'original-music.wav'
    sfx_path = stems_dir / 'original-sfx.wav'

    def _finalize_stems() -> None:
        shutil.copy2(stems_out / 'vocals.wav', voices_path)
        # HTDemucs 4-stem: vocals + drums/bass (music) + other (other instruments / SFX / ambience).
        # drums + bass + other is the exact non-vocal complement of the mixture.
        music_sources = [stems_out / name for name in ('drums.wav', 'bass.wav')]
        music_sources = [path for path in music_sources if path.is_file()]
        if len(music_sources) >= 2:
            mix_command = [ffmpeg, '-y']
            for source in music_sources:
                mix_command.extend(['-i', str(source)])
            mix_command.extend([
                '-filter_complex',
                f"{''.join(f'[{index}:a]' for index in range(len(music_sources)))}"
                'amix=inputs=' + str(len(music_sources)) + ':duration=longest:normalize=0[m]',
                '-map', '[m]', '-c:a', 'pcm_s16le', str(music_path),
            ])
            subprocess.run(mix_command, check=True, capture_output=True, text=True)
        elif music_sources:
            shutil.copy2(music_sources[0], music_path)
        else:
            raise RuntimeError('Audio separation produced no music stems')
        other_stem = stems_out / 'other.wav'
        if not other_stem.is_file():
            raise RuntimeError('Audio separation produced no sound-effects stem')
        shutil.copy2(other_stem, sfx_path)
        (stems_dir / 'original-bed.wav').unlink(missing_ok=True)
        shutil.rmtree(work_dir, ignore_errors=True)

    try:
        await run_in_threadpool(_finalize_stems)
    except Exception as error:
        update_project(project_id, status='Ready')
        raise HTTPException(status_code=500, detail=f'Audio separation failed: {error}') from error

    project['stems'] = {'voices': str(voices_path), 'music': str(music_path), 'sfx': str(sfx_path)}
    project['separated'] = True
    # First pass analyzes the vocal stem with acoustic evidence only;
    # transcription refines it with word-level ASR evidence afterwards.
    try:
        await emit_progress(project_id, 'Separating audio', 97,
                            'Detecting non-speech vocalizations (screams, laughs, gasps)...',
                            engine='demucs')
        await run_in_threadpool(_analyze_project_vocals, project_id, project,
                                list(project.get('segments') or []), False)
    except Exception as error:  # noqa: BLE001 — separation itself succeeded
        project['nonverbal_error'] = str(error)
    await run_in_threadpool(update_project, project_id, status='Ready')
    final_message = ('Voice, music, and sound effects separated with the 4-stem studio separator. '
                     'Exports replace spoken dialogue with the dub while emotional vocalizations '
                     'are preserved and SFX/music stay on.')
    await emit_progress(project_id, 'Separating audio', 100, final_message, engine='demucs')
    return {'project_id': project_id, 'status': 'ok', 'stems': project['stems'], 'message': final_message}


async def _ensure_audio_separation(project_id: str, project: dict[str, Any]) -> None:
    """Mandatory Audio separation -> STT gate.

    Transcription must always read the Demucs "Original voice" stem. If the
    project has not been separated yet (or its stem vanished after a media
    change), Demucs runs automatically before STT starts.
    """
    if _dialogue_stem(project) is not None:
        return
    await _separate_audio(project_id, project)


@app.post('/api/process/separate')
async def process_separate(payload: ProcessingRequest) -> dict[str, Any]:
    """Split the original audio into a voice stem and a sound-effects/music bed.

    After separation, exports use the bed as the original-audio source: the dub
    replaces the original voices while effects and music stay intact (and the
    auto-duck dips the bed under dub lines instead of the full soundtrack).
    """
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    return await _separate_audio(payload.project_id, project, splitter_engine=payload.splitter_engine)


_MAJORITY_SHARE = 0.6


def _majority_language(languages: list[str]) -> str | None:
    """The language most transcription chunks detected, when it clearly dominates.

    A film has one spoken language, but Whisper re-detects per chunk and a
    song-heavy chunk flips to another language (an ending theme transcribed as
    English). The dominant detection is the film's language; a detection split
    below this share is too even to trust, so the per-chunk results stay.
    """
    counts: dict[str, int] = {}
    for code in languages:
        counts[code] = counts.get(code, 0) + 1
    if not counts:
        return None
    best = max(counts.values())
    if best < _MAJORITY_SHARE * len(languages):
        return None
    for code in languages:
        if counts[code] == best:
            return code
    return None


def _dialogue_stem(project: dict[str, Any]) -> str | None:
    """The separated dialogue stem, when the project was separated and it exists.

    Transcription, gender detection, and speaker detection listen to this instead
    of the raw mix, so music and effects never reach Whisper or the voice
    classifier — the same reason the export mixes the bed instead of the full
    soundtrack. None = no separation yet; callers fall back to the raw media.
    """
    stems = project.get('stems') or {}
    path = str(stems.get('voices') or '')
    return path if path and Path(path).is_file() else None


def _nonverbal_stem(project: dict[str, Any]) -> str | None:
    """Rendered emotional-vocalization layer (voices minus confirmed speech)."""
    stems = project.get('stems') or {}
    path = str(stems.get('nonverbal') or '')
    return path if path and Path(path).is_file() else None


_VOCAL_EVENTS_LOCK = threading.Lock()
# Incremented when the vocal-event analyzer changes in a way that invalidates
# saved events (v1 ignored non-Latin transcripts, keeping whole dialogues;
# v3 adds optional AudioSet vocal-event classifier rescues).
VOCAL_ANALYSIS_VERSION = 3


def _vocal_events_need_refresh(project: dict[str, Any]) -> bool:
    """True when the saved nonverbal layer was built without ASR speech evidence.

    Separation saves acoustic-only events; transcription refreshes them with
    word timings. A project whose refresh never landed (older analyzer, failed
    re-analysis) would otherwise export the untouched dialogue inside the
    "vocalization" layer next to the dub. When the transcript has lexical
    speech, export refreshes once before mixing so the original voice can never
    play under the dub.
    """
    if _nonverbal_stem(project) is None:
        return False
    segments = project.get('segments') or []
    if not segments:
        return False
    marker = project.get('vocal_analysis') or {}
    if int(marker.get('version') or 0) >= VOCAL_ANALYSIS_VERSION and marker.get('has_asr'):
        return False
    from backend.app import vocal_events
    for segment in segments:
        words = segment.get('words') or []
        tokens = (
            [str(word.get('word') or word.get('text') or '') for word in words]
            if words else str(segment.get('text') or '').split()
        )
        if any(vocal_events.is_lexical_token(token) for token in tokens):
            return True
    return False


def _analyze_project_vocals(project_id: str, project: dict[str, Any],
                            asr_segments: list[dict[str, Any]] | None = None,
                            preserve_actions: bool = False) -> dict[str, Any] | None:
    """Analyze the vocal stem, render the nonverbal layer, and store events.

    ``asr_segments`` are taken as-facto speech evidence (Whisper word/segment
    timestamps). Empty/None runs the acoustic-only pass (used right after
    separation, before transcription exists).
    """
    voices = _dialogue_stem(project)
    if not voices:
        return None
    from backend.app import vocal_classifier, vocal_events

    stems_dir = DATA_ROOT / project_id / 'stems'
    stems_dir.mkdir(parents=True, exist_ok=True)
    existing_actions: dict[str, str] = {}
    if preserve_actions:
        for event in project.get('vocal_events') or []:
            if isinstance(event, dict) and event.get('id'):
                existing_actions[str(event['id'])] = str(event.get('action') or 'keep')
    event_classifier = None
    classifier_name = None
    try:
        if vocal_classifier.is_ready():
            event_classifier = vocal_classifier.classify_regions
            classifier_name = vocal_classifier.MODEL_ID
    except Exception:
        event_classifier = None
    with _VOCAL_EVENTS_LOCK:
        analysis = vocal_events.analyze_vocal_track(
            voices,
            asr_segments if asr_segments is not None else (project.get('segments') or []),
            existing_actions or None,
            event_classifier=event_classifier,
        )
        events = vocal_events.json_events(analysis['events'])
        out_path = stems_dir / 'original-nonverbal.wav'
        render = vocal_events.render_nonverbal_stem(voices, events, out_path)
        vocal_events.write_event_previews(voices, events, stems_dir / 'vocal-events')
        (stems_dir / 'vocal-events.json').write_text(
            json.dumps(events, ensure_ascii=False, indent=2), encoding='utf-8',
        )
        stems = project.setdefault('stems', {})
        stems['nonverbal'] = str(out_path)
        project['vocal_events'] = events
        project['vocal_analysis'] = {
            'version': VOCAL_ANALYSIS_VERSION,
            'has_asr': bool(analysis.get('asr_speech_spans')),
            'speech_spans': len(analysis.get('asr_speech_spans') or []),
            'classifier': classifier_name,
        }
        analysis['render'] = render
    return analysis


def _is_nonverbal_only_segment(text: str) -> bool:
    from backend.app import vocal_events

    return vocal_events.segment_is_nonverbal_text(text)


def _slice_audio_chunk(
    ffmpeg: str, source: str, dest: Path, start: float, duration: float | None,
) -> bool:
    """Slice one chunk window out of a WAV stem with stream copy (fast, lossless)."""
    cmd = [ffmpeg, '-y', '-ss', f'{max(0.0, float(start)):.3f}']
    if duration is not None and duration > 0:
        cmd.extend(['-t', f'{float(duration):.3f}'])
    cmd.extend(['-i', source, '-c', 'copy', str(dest)])
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
        return dest.is_file() and dest.stat().st_size > 0
    except (subprocess.SubprocessError, OSError):
        dest.unlink(missing_ok=True)
        return False


def _fill_unsure_genders_from_neighbors(segments_list: list[dict[str, Any]]) -> int:
    """Fill segments without a detected Male/Female gender from their nearest confident neighbor.

    Prevents short opening lines (e.g. 0.4 s) from blindly defaulting to Male when
    the immediately following line (0.0 s gap) is clearly Female. Returns how many
    segments were filled.
    """
    confident: list[tuple[int, float, float, str]] = []
    for idx, seg in enumerate(segments_list):
        g = str(seg.get('gender') or '').strip()
        if g in ('Male', 'Female'):
            confident.append((idx, float(seg.get('start') or 0), float(seg.get('end') or 0), g))
    if not confident:
        return 0
    filled = 0
    for idx, seg in enumerate(segments_list):
        if str(seg.get('gender') or '').strip() in ('Male', 'Female'):
            continue
        s_start = float(seg.get('start') or 0)
        s_end = float(seg.get('end') or s_start)
        best_gap = float('inf')
        best_gender: str | None = None
        for _c_idx, c_start, c_end, c_gender in confident:
            if c_end <= s_start:
                gap = s_start - c_end
            elif c_start >= s_end:
                gap = c_start - s_end
            else:
                gap = 0.0
            if gap < best_gap:
                best_gap = gap
                best_gender = c_gender
        if best_gender in ('Male', 'Female'):
            seg['gender'] = best_gender
            filled += 1
    return filled


def _detect_and_fill_genders_for_segments(
    segments_list: list[dict[str, Any]],
    listen_source: str,
    ffmpeg: str | None,
) -> tuple[int, int]:
    """Run ECAPA-TDNN Male/Female classification over all segments and neighbor-fill gaps.

    Returns (male_count, female_count). Safe no-op when ECAPA weights or ffmpeg are absent.
    """
    if not segments_list or not listen_source or not ffmpeg:
        return 0, 0
    from . import gender_classifier

    if not gender_classifier.any_ready():
        return 0, 0
    with speaker_diarization.open_audio_cache(listen_source, ffmpeg):
        for seg in segments_list:
            if str(seg.get('gender') or '').strip() in ('Male', 'Female'):
                continue
            detected = speaker_diarization.classify_segment_gender(
                listen_source, float(seg.get('start') or 0), float(seg.get('end') or 0), ffmpeg,
            )
            if detected in ('Male', 'Female'):
                seg['gender'] = detected
    _fill_unsure_genders_from_neighbors(segments_list)
    males = sum(1 for seg in segments_list if seg.get('gender') == 'Male')
    females = sum(1 for seg in segments_list if seg.get('gender') == 'Female')
    return males, females


def mixed_voice_labels(segments_list: list[dict[str, Any]], characters: dict[str, dict[str, Any]],
                       media_path: str = '', ffmpeg: str | None = None) -> list[str]:
    """Voice label per line for payload.voice == 'mixed'.

    The speaker's real gender decides, in order of trust:
      1. the line's saved gender — the Dubbing Track editor's explicit
         Male/Female pick (also where the auto-detection below lands);
      2. the character profile's gender — Speaker Detection's ECAPA classifier
         (VoxCeleb-trained) heard that speaker's whole voice;
      3. the line's own audio, classified fresh — every line is heard on its
         own, never branded by another line's result, and the outcome is saved
         back on the line so the editor shows it and the next run reuses it;
         callers pass the separated dialogue stem as media_path when the
         project has one, so BGM never reaches the classifier;
      4. a line nobody could classify keeps the previous line's voice instead
         of flipping on a pause.
    Only a project with no gender signal at all falls back to the old pause
    heuristic. Returns one label per line, aligned with `segments_list`.
    """
    def known_gender(segment: dict[str, Any]) -> str | None:
        gender = str(segment.get('gender') or '').strip()
        if gender in ('Male', 'Female'):
            return gender
        profile = characters.get(str(segment.get('speaker') or '')) or {}
        gender = str(profile.get('gender') or '').strip()
        return gender if gender in ('Male', 'Female') else None

    labels: list[str] = []
    current = 'Male Voice A'
    classified_any = False
    needs_classify = any(known_gender(segment) is None for segment in segments_list)
    cache_ctx = (
        speaker_diarization.open_audio_cache(media_path, ffmpeg)
        if needs_classify else contextlib.nullcontext()
    )
    with cache_ctx:
        for segment in segments_list:
            gender = known_gender(segment)
            if gender is None:
                detected = speaker_diarization.classify_segment_gender(
                    media_path, float(segment.get('start') or 0), float(segment.get('end') or 0), ffmpeg or '',
                )
                if detected in ('Male', 'Female'):
                    segment['gender'] = detected  # shown in the editor, reused next run
                    gender = detected
    for segment in segments_list:
        gender = known_gender(segment)
        if gender in ('Male', 'Female'):
            classified_any = True
            current = 'Female Voice B' if gender == 'Female' else 'Male Voice A'
        labels.append(current)
    if not classified_any:
        # No profile genders, no saved picks, no usable classifier: log clearly
        # before falling back to the timing heuristic.
        logger.warning(
            '[dual_voice] No gender signal available for %d segment(s); '
            'falling back to pause-based male/female alternation.',
            len(segments_list),
        )
        return _mixed_labels_by_pause(segments_list)
    unknown_count = sum(1 for segment in segments_list if str(segment.get('gender') or '').strip() not in ('Male', 'Female') and str((characters.get(str(segment.get('speaker') or '')) or {}).get('gender') or '').strip() not in ('Male', 'Female'))
    if unknown_count:
        logger.warning(
            '[dual_voice] %d of %d segment(s) had unknown gender and inherited the previous speaker role.',
            unknown_count, len(segments_list),
        )
    return labels


def _mixed_labels_by_pause(segments_list: list[dict[str, Any]]) -> list[str]:
    """The old fallback: alternate male/female on conversation breaks.

    A pause longer than ~1 s suggests the other person started talking; lines
    within one continuous run keep the same voice. Nothing about the voice is
    actually heard, so accuracy is coin-flip — this only runs when the gender
    classifier is unavailable and no speaker data exists.
    """
    labels: list[str] = []
    current = 'Male Voice A'
    previous_end: float | None = None
    for segment in segments_list:
        start = float(segment.get('start') or 0)
        end = float(segment.get('end') or start)
        if previous_end is not None and start - previous_end > 1.0:
            current = 'Female Voice B' if current == 'Male Voice A' else 'Male Voice A'
        labels.append(current)
        previous_end = end
    return labels


# Reverse voice table: which gender an Edge neural id speaks, so a finished dub
# can tell the editor which Male/Female button to auto-select per line.
_EDGE_NEURAL_GENDER: dict[str, str] = {
    VoiceCatalog.KM_MALE.value: 'Male',
    VoiceCatalog.KM_FEMALE.value: 'Female',
    VoiceCatalog.EN_MALE.value: 'Male',
    VoiceCatalog.EN_FEMALE.value: 'Female',
}
for _language, _label in EDGE_LANGUAGE_VOICES:
    _neural = EDGE_LANGUAGE_VOICES[(_language, _label)]
    if _label == 'Female Voice B':
        _EDGE_NEURAL_GENDER.setdefault(_neural, 'Female')
    elif _label == 'Male Voice A':
        _EDGE_NEURAL_GENDER.setdefault(_neural, 'Male')


def _clip_gender(voice: str) -> str | None:
    """'Male'/'Female' for a clip's stored voice label ('edge:Female Voice B', a
    neural id, ...), so the Dubbing Track auto-selects what was actually spoken."""
    label = str(voice or '').split(':', 1)[-1]
    if 'Female Voice B' in label:
        return 'Female'
    if 'Male Voice A' in label:
        return 'Male'
    return _EDGE_NEURAL_GENDER.get(label)


@app.post('/api/process/transcribe')
async def process_transcribe(payload: ProcessingRequest) -> dict[str, Any]:
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before transcribing')

    # Audio separation -> STT is mandatory: run Demucs first when needed and
    # transcribe from the extracted Original voice stem, never the raw mix.
    await _ensure_audio_separation(payload.project_id, project)
    dialogue_stem = _dialogue_stem(project)

    _transcribe_cancelled.discard(payload.project_id)
    should_cancel = lambda: payload.project_id in _transcribe_cancelled  # noqa: E731

    requested_stt = str(payload.stt_provider or 'auto').strip().lower()
    selected_stt = requested_stt if requested_stt != 'auto' else model_manager.selected_stt_engine()
    use_gateway_stt = selected_stt in ('9router', 'gemini_web2api')
    use_sensevoice = selected_stt == 'sensevoice'

    loop = asyncio.get_running_loop()
    if use_gateway_stt:
        from backend.app import local_gateways

        gw_cfg = local_gateways.get_config(selected_stt)
        stt_provider_label = gw_cfg['name']
        model_id = gw_cfg['asr_model']
        device_label = f'Port {gw_cfg["port"]}'
        if not await run_in_threadpool(local_gateways.is_running, selected_stt, 1.5):
            update_project(payload.project_id, status='Ready', progress=5)
            raise HTTPException(
                status_code=503,
                detail=(
                    f'{stt_provider_label} is not running on port {gw_cfg["port"]}. '
                    'Start it in AI Models -> Core AI Gateway first, or switch STT engine.'
                ),
            )
        stt: Any = local_gateways.GatewaySTTProvider(selected_stt)
        await emit_progress(
            payload.project_id, 'Transcribing', 12,
            f'Connecting to {stt_provider_label} ({model_id})...',
        )
        update_project(payload.project_id, status='Processing', progress=12)
    else:
        stt_provider_label = 'SenseVoiceSmall' if use_sensevoice else 'Faster-Whisper'
        model_id = sensevoice_local.SENSEVOICE_MODEL_ID if use_sensevoice else model_manager.selected_model_id()
        await emit_progress(payload.project_id, 'Transcribing', 8,
                            f'Preparing {stt_provider_label} model: {model_id} (downloaded on first use)...')
        update_project(payload.project_id, status='Processing', progress=8)

        stt = sensevoice_local.SenseVoiceProvider() if use_sensevoice else FasterWhisperProvider()

        try:
            prepare_fn = (
                model_manager.ensure_sensevoice_ready
                if use_sensevoice
                else model_manager.ensure_selected_ready
            )
            model_id, device_label = await run_in_threadpool(
                prepare_fn,
                lambda percent: _emit_progress_from_thread(
                    loop,
                    payload.project_id,
                    'Transcribing',
                    8 + int(8 * percent / 100),
                    f'Downloading {stt_provider_label} model {model_id}: {percent}%...',
                ),
            )
        except Exception as error:
            update_project(payload.project_id, status='Ready', progress=5)
            raise HTTPException(
                status_code=500,
                detail=f'Transcription model "{model_id}" failed to prepare: {error}',
            ) from error

    await emit_progress(
        payload.project_id, 'Transcribing', 18,
        (f'Detecting speech from separated vocals · model {model_id} · {device_label}...'
         if dialogue_stem else
         f'Extracting audio and detecting speech · model {model_id} · {device_label}...'),
    )
    update_project(payload.project_id, status='Processing', progress=18)

    language = _resolve_lang_code(payload.language) if payload.language else None

    def make_reporter(chunk_index: int, total: int, chunk_duration: float):
        def report(count: int, audio_end: float) -> None:
            # Runs on the Whisper worker thread; hop back to the event loop to emit.
            intra = min(1.0, audio_end / chunk_duration) if chunk_duration > 0 else 1.0
            percent = 18 + int(38 * ((chunk_index + intra) / total))
            _emit_progress_from_thread(
                loop,
                payload.project_id,
                'Transcribing',
                percent,
                f'Part {chunk_index + 1} of {total}: detected {count} speech segments...',
            )
        return report

    chunks = [chunk for chunk in project.get('chunks', []) if Path(str(chunk.get('path') or '')).is_file()]
    if len(chunks) != len(project.get('chunks', [])):
        project['chunks'] = chunks
        persist_project(payload.project_id)

    vocal_chunks_dir = DATA_ROOT / payload.project_id / 'stems' / 'transcribe-chunks'
    try:
        if chunks:
            ffmpeg = find_media_tool('ffmpeg') if dialogue_stem else None
            chunk_sources: list[str] = []
            if dialogue_stem and ffmpeg:
                shutil.rmtree(vocal_chunks_dir, ignore_errors=True)
                vocal_chunks_dir.mkdir(parents=True, exist_ok=True)
            for index, chunk in enumerate(chunks):
                source_path = str(chunk['path'])
                if dialogue_stem and ffmpeg:
                    slice_path = vocal_chunks_dir / f'vocals_{index + 1:04d}.wav'
                    chunk_start = float(chunk.get('start') or 0)
                    chunk_dur = float(chunk.get('duration') or 0) or None
                    sliced = await run_in_threadpool(
                        _slice_audio_chunk, ffmpeg, dialogue_stem, slice_path, chunk_start, chunk_dur,
                    )
                    if sliced:
                        source_path = str(slice_path)
                chunk_sources.append(source_path)

            merged_segments: list[dict[str, Any]] = []
            total = len(chunks)
            cancelled = False
            chunk_results: list[dict[str, Any]] = []
            for index, chunk in enumerate(chunks):
                chunk_result = await run_in_threadpool(
                    stt.transcribe,
                    chunk_sources[index],
                    make_reporter(index, total, float(chunk.get('duration') or 0)),
                    should_cancel,
                    language,
                    payload.beam_size,
                    payload.word_timestamps,
                )
                chunk_results.append(chunk_result)
                if chunk_result.get('cancelled'):
                    cancelled = True
                    break
            # One film, one spoken language. Whisper re-detects per chunk, and a
            # song-heavy chunk (opening/ending theme) flips to another language —
            # the transcript then changes script mid-film: Chinese dialogue, then
            # "I'm nothing I..." hallucinated over the ending song. The dominant
            # detection is the film's language, so the divergent chunks are
            # re-decoded with it forced. Skipped when the user picked the language
            # (every chunk is already forced) or when detections split too evenly
            # to call a majority.
            majority = (
                _majority_language([item['language'] for item in chunk_results if item.get('language')])
                if not language and not cancelled
                else None
            )
            if majority:
                for index, chunk in enumerate(chunks[:len(chunk_results)]):
                    if chunk_results[index].get('language') == majority:
                        continue
                    await emit_progress(
                        payload.project_id, 'Transcribing', 18 + int(38 * index / total),
                        f'Part {index + 1} of {total} was detected as {chunk_results[index]["language"]}; '
                        f're-decoding it in {majority}...',
                    )
                    redone = await run_in_threadpool(
                        stt.transcribe,
                        chunk_sources[index],
                        make_reporter(index, total, float(chunk.get('duration') or 0)),
                        should_cancel,
                        majority,
                        payload.beam_size,
                        payload.word_timestamps,
                    )
                    if redone.get('cancelled'):
                        cancelled = True
                        break  # keep the chunk's first pass
                    chunk_results[index] = redone
            for index, chunk in enumerate(chunks[:len(chunk_results)]):
                offset = float(chunk.get('start') or 0)
                for segment in chunk_results[index]['segments']:
                    merged = {
                        'id': f'seg_{len(merged_segments) + 1}',
                        'start': round(float(segment['start']) + offset, 3),
                        'end': round(float(segment['end']) + offset, 3),
                        'speaker': segment.get('speaker', 'Speaker 1'),
                        'text': segment['text'],
                    }
                    # Keep word-level timing across chunks: selective dialogue
                    # removal uses every word's exact span as ASR evidence.
                    chunk_words = []
                    for word in segment.get('words') or []:
                        try:
                            chunk_words.append({
                                'start': round(float(word['start']) + offset, 3),
                                'end': round(float(word['end']) + offset, 3),
                                'word': word.get('word', ''),
                                'probability': round(float(word.get('probability', 0.8) or 0.8), 2),
                            })
                        except (KeyError, TypeError, ValueError):
                            continue
                    if chunk_words:
                        merged['words'] = chunk_words
                    merged_segments.append(merged)
            detected = majority or next(
                (item.get('language') for item in chunk_results if item.get('language')), None
            )
            result = {
                'provider': stt_provider_label,
                'model': model_id,
                'language': detected or 'en',
                'segments': merged_segments,
                'source_file': media_path,
                'chunks': total,
                'cancelled': cancelled,
                'status': 'ok',
            }
        else:
            duration_seconds = _media_duration_seconds(project) or 0.0

            def report_transcribe_progress(count: int, audio_end: float) -> None:
                if duration_seconds > 0:
                    percent = 18 + int(38 * min(1.0, audio_end / duration_seconds))
                else:
                    percent = min(55, 18 + count)
                _emit_progress_from_thread(
                    loop,
                    payload.project_id,
                    'Transcribing',
                    percent,
                    f'Detected {count} speech segments...',
                )

            result = await run_in_threadpool(
                stt.transcribe,
                dialogue_stem or media_path,
                report_transcribe_progress,
                should_cancel,
                language,
                payload.beam_size,
                payload.word_timestamps,
            )
            result['source_file'] = media_path
    except Exception as error:
        update_project(payload.project_id, status='Ready', progress=5)
        raise HTTPException(status_code=500, detail=f'Transcription failed: {error}') from error
    finally:
        _transcribe_cancelled.discard(payload.project_id)
        shutil.rmtree(vocal_chunks_dir, ignore_errors=True)

    # A cancel that lands before the first segment yields returns an empty
    # list — keep an existing transcript instead of wiping it.
    cancelled = bool(result.get('cancelled'))
    # Whisper cuts at a voice-activity boundary, not at the end of a sentence: the
    # saved timeline is rejoined here, before translation reads it, so a half-line
    # and its 1–2 s tail are translated and dubbed as the one sentence they are.
    merged_lines = 0
    # Keep the raw segment/word evidence for vocal-event analysis before
    # sentence merging can drop individual word timings.
    analysis_segments = [dict(segment) for segment in result['segments']]
    if payload.merge_sentences and result['segments']:
        before = len(result['segments'])
        result['segments'] = merge_split_sentences(result['segments'])
        merged_lines = before - len(result['segments'])
    if result['segments'] and not cancelled:
        try:
            analysis = await run_in_threadpool(
                _analyze_project_vocals, payload.project_id, project,
                analysis_segments, False,
            )
            if analysis is not None:
                kept_events = [
                    event for event in (project.get('vocal_events') or [])
                    if event.get('action') == 'keep'
                ]
                filtered_segments: list[dict[str, Any]] = []
                skipped_nonverbal = 0
                for segment in result['segments']:
                    if _is_nonverbal_only_segment(str(segment.get('text') or '')):
                        s_start = float(segment.get('start') or 0)
                        s_end = float(segment.get('end') or s_start)
                        s_dur = max(0.01, s_end - s_start)
                        matches_event = any(
                            max(0.0, min(s_end, float(event['end'])) - max(s_start, float(event['start'])))
                            >= 0.5 * min(s_dur, max(0.01, float(event['end']) - float(event['start'])))
                            for event in kept_events
                        )
                        if matches_event:
                            skipped_nonverbal += 1
                        # Non-lexical lines are never translated or TTS-dubbed:
                        # kept ones live in the preserved vocalization layer,
                        # removed ones are dropped from the release entirely.
                        continue
                    filtered_segments.append(segment)
                result['segments'] = filtered_segments
                result['preserved_vocal_events'] = len(kept_events)
                result['nonverbal_segments_skipped'] = skipped_nonverbal
        except Exception as error:  # noqa: BLE001 — transcript still succeeds
            result['nonverbal_warning'] = str(error)
    if not (cancelled and not result['segments']):
        if result['segments']:
            ffmpeg_for_gender = find_media_tool('ffmpeg')
            if ffmpeg_for_gender:
                await emit_progress(
                    payload.project_id, 'Transcribing', 56,
                    'Detecting Male / Female voice per line for Edge TTS Dual Voice...',
                )
                males, females = await run_in_threadpool(
                    _detect_and_fill_genders_for_segments,
                    result['segments'],
                    dialogue_stem or media_path,
                    ffmpeg_for_gender,
                )
                result['gender_summary'] = {'male': males, 'female': females}
        project['segments'] = result['segments']
        project['source_language'] = result['language']
        project['audio_segments'] = []
        persist_project(payload.project_id)
    if cancelled:
        final_message = f'Transcription cancelled — {len(result["segments"])} segments kept.'
    else:
        final_message = f"Found {len(result['segments'])} speech segments."
        g_sum = result.get('gender_summary') or {}
        if g_sum.get('male') or g_sum.get('female'):
            final_message += f" Voices detected: {g_sum.get('male', 0)} male, {g_sum.get('female', 0)} female."
    if merged_lines:
        final_message += f' {merged_lines} split sentence(s) rejoined.'
    await emit_progress(payload.project_id, 'Transcribing', 58, final_message)
    update_project(payload.project_id, status='Ready', progress=58)
    result['merged_lines'] = merged_lines
    return {'project_id': payload.project_id, 'status': 'ok', 'cancelled': cancelled, 'result': result}


@app.post('/api/process/transcribe/cancel')
async def cancel_transcribe(payload: ProcessingRequest) -> dict[str, str]:
    """Ask the running transcription to stop; partial segments are kept."""
    _transcribe_cancelled.add(payload.project_id)
    return {'status': 'cancelling', 'project_id': payload.project_id}


def _translation_model_hint(engine: str | None) -> str:
    """Model name that goes into the translation-cache key ('' = no choice)."""
    try:
        if engine == 'gemini':
            from backend.app.providers import GeminiTranslationProvider

            return GeminiTranslationProvider.model_name()
        if engine == 'gemini_web':
            from backend.app import gemini_web

            # Its own namespace: a line cached by Argos/Google must not be
            # replayed as if Gemini web had translated it (and the reverse).
            return gemini_web.MODEL_LABEL
        if engine == 'custom':
            from backend.app import custom_api

            return str(custom_api.get_config().get('primary') or '')
        if engine in ('9router', 'gemini_web2api'):
            from backend.app import local_gateways

            return str(local_gateways.get_config(engine).get('translate_model') or '')
        if engine == 'openai':
            from backend.app.online_providers import OPENAI_DEFAULT_CHAT_MODEL

            return OPENAI_DEFAULT_CHAT_MODEL
        if engine == 'codecraft':
            from backend.app.online_providers import CODECRAFT_DEFAULT_CHAT_MODEL

            return CODECRAFT_DEFAULT_CHAT_MODEL
    except Exception:
        return ''
    return ''


def _translation_tone(emotion: str | None) -> str:
    """Tone line for the prompt: the acting preset when one is chosen."""
    label = str(emotion or '').strip()
    if not label or label.lower() == 'auto':
        return 'natural and consistent'
    return f'{label.lower()}, consistent across the scene'


def _translation_batch_workers(translator: Any, total_batches: int) -> int:
    """How many batches may run at once for this engine.

    A browser, Google Translate, or a local model serves one request at a time.
    Paid keyed endpoints scale up with the number of healthy API keys stored
    (2 workers for 1 key, 4 for 2 keys, up to 6 for 3+ keys) while round-robin
    spreads batches across keys.
    """
    if total_batches <= 1:
        return 1
    first = getattr(translator, 'first_engine', lambda: None)()
    if first in ('google', 'nllb', 'qwen', *BROWSER_TRANSLATION_ENGINES):
        return 1
    key_limit = 2
    if first in ('gemini', 'openai', 'codecraft', 'custom'):
        healthy = api_keys.healthy_key_count(first)
        key_limit = min(6, max(2, healthy * 2))
    limit = key_limit
    if hasattr(translator, 'max_parallel_lines'):
        try:
            parallel = max(1, int(translator.max_parallel_lines()))
            if parallel <= 1:
                return 1
            limit = min(limit, max(parallel, key_limit))
        except Exception:
            limit = 1
    return max(1, min(limit, total_batches))


def _translation_ok(source_text: str, translation: str, source_language: str, target_language: str) -> bool:
    """True when `translation` is plausibly a translation of `source_text`.

    The same script check the engines are held to at translate time, applied to
    saved lines and cache hits: the untranslated source echoed back, or English
    kept on a Khmer dub, is re-translated instead of trusted forever.
    """
    saved = str(translation or '').strip()
    if not saved:
        return False
    return _translation_script_ok(saved, str(source_text or ''), source_language, target_language)


@app.post('/api/process/translate')
async def process_translate(payload: ProcessingRequest) -> dict[str, Any]:
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    segments = project.get('segments', [])
    if not segments:
        raise HTTPException(status_code=409, detail='Transcribe the imported video before translating')

    if payload.translation_provider == 'web_gemini':
        raise HTTPException(
            status_code=409,
            detail=(
                'Web Gemini Chat is manual Copy/Paste. Open Web Gemini Chat from the Dubbing Track '
                'or choose an automated provider (Local Web Gemini, Gemini API, OpenAI, Google Translate) '
                'for automatic translation.'
            ),
        )

    project['target_language'] = payload.target_language or project.get('target_language') or 'Khmer'
    await emit_progress(payload.project_id, 'Translating', 52, 'Interpreting with global terminology context...')
    update_project(payload.project_id, status='Processing', progress=52)

    translator = HybridTranslationProvider(preference=payload.translation_provider)
    source_language = project.get('source_language', 'en')
    try:
        translator.check_preferred_engine(payload.target_language, source_language)
    except RuntimeError as error:
        update_project(payload.project_id, status='Ready', progress=52)
        raise HTTPException(status_code=409, detail=str(error)) from error
    active_engine = translator.first_engine()
    await emit_progress(
        payload.project_id, 'Translating', 52,
        f'Translating with {active_engine or "no engine"}.', engine=active_engine,
    )
    # Only lines with text can be translated: a blank segment (an imported cue
    # that carries no words) must not cost a request or make the run look failed.
    translatable = [segment for segment in segments if str(segment.get('text') or '').strip()]
    total = len(translatable)
    if payload.retranslate:
        # "Translate again" from scratch: the saved lines are cleared so the run
        # cannot finish instantly on work an earlier run already did.
        for segment in translatable:
            segment['translation'] = ''
        await emit_progress(
            payload.project_id, 'Translating', 52,
            'Re-translating every line from scratch (saved translations ignored).',
        )
    # Resume support: segments that already carry a translation are kept, so
    # re-running after a failure continues instead of starting over. But a saved
    # line is only resumed when it IS a translation — data saved by older
    # versions can hold the untranslated source (an English line left as-is on a
    # Khmer dub), and those lines are re-translated instead of surviving every
    # resume forever.
    def _saved_translation_ok(segment: dict[str, Any]) -> bool:
        return _translation_ok(
            str(segment.get('text') or ''),
            str(segment.get('translation') or ''),
            source_language,
            payload.target_language,
        )

    pending = [segment for segment in translatable if not _saved_translation_ok(segment)]
    already_done = total - len(pending)
    if already_done:
        await emit_progress(
            payload.project_id, 'Translating', 52,
            f'Resuming: {already_done} of {total} segments are already translated.',
        )

    loop = asyncio.get_running_loop()
    translated_count = 0
    first_error: Exception | None = None

    # Batching inputs: the project's glossary (or the per-run override), a tone
    # line taken from the acting preset, and the model name for the cache key.
    glossary = str(
        payload.glossary if payload.glossary is not None else project.get('glossary') or ''
    ).strip()
    tone = _translation_tone(payload.emotion)
    model_hint = _translation_model_hint(active_engine)
    usage: dict[str, int] = {
        'requests': 0, 'retries': 0, 'batches': 0, 'lines': 0,
        'cache_hits': 0, 'prompt_tokens': 0, 'candidates_tokens': 0, 'thoughts_tokens': 0,
    }
    batch_capable = bool(getattr(translator, 'supports_batch', lambda: False)())

    def translate_pending() -> None:
        nonlocal translated_count, first_error
        from concurrent.futures import ThreadPoolExecutor, as_completed

        # Dialogue repeats short lines constantly ("Yes.", "No.", "What?",
        # someone's name). Identical source lines share one paid request instead
        # of each costing their own: on a long video that is a real slice of the
        # bill, and the translation would be the same anyway. Lines with a known
        # differing gender hint keep separate groups so one speaker's grammar is
        # never replayed for another.
        groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for segment in pending:
            hint = segment_gender_hint(segment)
            groups.setdefault((segment['text'], hint), []).append(segment)
        supports_single_hint = accepts_keyword_argument(translator.translate, 'gender_hint')

        # A small bounded pool keeps long runs several times faster, but only a
        # paid keyed engine benefits: Google's free endpoint throttles parallel
        # callers (that is what earns a 429), and a single local model runs one
        # generation at a time behind its lock, so Auto and local engines are
        # serial no matter which engine in the chain starts.
        serial_engines = ('google', 'nllb', 'qwen')
        if hasattr(translator, 'max_parallel_lines'):
            workers = min(translator.max_parallel_lines(), max(1, len(groups)))
        else:
            workers = 1 if translator.first_engine() in serial_engines else min(4, max(1, len(groups)))

        def work(key: tuple[str, str]) -> str:
            text, hint = key
            if supports_single_hint:
                # 'unknown' reaches the prompt too, so the model uses neutral
                # wording instead of inventing a gender from the text.
                return translator.translate(
                    text, payload.target_language, source_language, gender_hint=hint,
                )
            return translator.translate(text, payload.target_language, source_language)

        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(groups)))) as pool:
            futures = {pool.submit(work, key): key for key in groups}
            for future in as_completed(futures):
                key = futures[future]
                try:
                    translation = future.result()
                except Exception as error:
                    # Keep every finished translation; remember the first failure.
                    if first_error is None:
                        first_error = error
                    continue
                for segment in groups[key]:
                    segment['translation'] = translation
                translated_count += len(groups[key])
                if translated_count % 5 == 0 or translated_count == len(pending):
                    done = already_done + translated_count
                    _emit_progress_from_thread(
                        loop,
                        payload.project_id, 'Translating',
                        52 + int(28 * done / total),
                        f'Translating segment {done} of {total}...',
                    )

    def translate_batched() -> None:
        """One request per batch of ≤40 lines (≤3000 chars), cache checked first."""
        nonlocal translated_count, first_error
        from concurrent.futures import ThreadPoolExecutor, as_completed

        remaining: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for segment in pending:
            hint = segment_gender_hint(segment)
            remaining.setdefault((segment['text'], hint), []).append(segment)
        supports_batch_hints = accepts_keyword_argument(translator.translate_batch, 'gender_hints')
        supports_single_hint = accepts_keyword_argument(translator.translate, 'gender_hint')

        # 1) Cache: a line this model already translated (same glossary, same
        # known speaker gender) is free. A re-translate run skips it, otherwise
        # the "fresh" run would be a no-op.
        for key in ([] if payload.retranslate else list(remaining)):
            text, hint = key
            cached = translation_memory.lookup(
                text, source_language, payload.target_language, model_hint, glossary,
                gender_hint=hint,
            )
            # A cache entry must clear the same bar a fresh answer must: an old
            # echo stored by an earlier version is re-translated, not replayed.
            if not cached or not _translation_ok(
                text, cached, source_language, payload.target_language,
            ):
                continue
            members = remaining.pop(key)
            for member in members:
                member['translation'] = cached
            translated_count += len(members)
            usage['cache_hits'] += len(members)
            api_events.emit_cache_hit(
                lines=len(members), provider=active_engine or '',
            )

        ordered = list(remaining)
        if not ordered:
            return

        positions = {id(segment): index for index, segment in enumerate(segments)}
        engine_name = getattr(translator, 'first_engine', lambda: None)()
        ordered_texts = [text for text, _hint in ordered]
        if engine_name in BROWSER_TRANSLATION_ENGINES:
            from backend.app import gemini_web
            text_batches = split_translation_batches(ordered_texts, max_lines=gemini_web.BATCH_SIZE, max_chars=4500)
        elif engine_name == 'google':
            from backend.app.providers import GoogleTranslateProvider
            text_batches = split_translation_batches(
                ordered_texts,
                max_lines=GoogleTranslateProvider.GOOGLE_BATCH_MAX_LINES,
                max_chars=GoogleTranslateProvider.GOOGLE_BATCH_MAX_CHARS,
            )
        else:
            text_batches = split_translation_batches(ordered_texts)

        batches: list[list[tuple[str, str]]] = []
        cursor = 0
        for text_batch in text_batches:
            batches.append(ordered[cursor:cursor + len(text_batch)])
            cursor += len(text_batch)

        def context_for(batch: list[tuple[str, str]]) -> list[str]:
            first = remaining[batch[0]][0]
            index = positions.get(id(first), 0)
            return [item['text'] for item in segments[max(0, index - TRANSLATION_CONTEXT_LINES):index]]

        def run_batch(batch: list[tuple[str, str]]):
            local: dict[str, int] = {}
            lines = [text for text, _hint in batch]
            hints = [hint for _text, hint in batch]
            # Real cue times: the engine renders the batch as SRT blocks so the
            # model can see how long each line has to be spoken.
            cues = [
                (float(remaining[key][0].get('start') or 0), float(remaining[key][0].get('end') or 0))
                for key in batch
            ]
            call_kwargs: dict[str, Any] = {
                'context': context_for(batch),
                'glossary': glossary,
                'source_language': source_language,
                'target_language': payload.target_language,
                'tone': tone,
                'usage': local,
                'meta': {'lines': len(batch), 'cues': cues},
            }
            if supports_batch_hints:
                call_kwargs['gender_hints'] = hints
            result = translator.translate_batch(lines, **call_kwargs)
            return batch, result, local

        def record_batch_result(batch: list[tuple[str, str]], result: list[str | None],
                                local: dict[str, int], completed: int, total_batches: int) -> None:
            nonlocal translated_count
            usage['batches'] += 1
            usage['lines'] += len(batch)
            for field in ('requests', 'retries', 'prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                usage[field] += int(local.get(field, 0))
            for key, value in zip(batch, result):
                if not value:
                    continue
                text, hint = key
                members = remaining.pop(key, [])
                for member in members:
                    member['translation'] = value
                translated_count += len(members)
                translation_memory.remember(
                    text, value, source_language, payload.target_language,
                    model_hint, glossary, provider=active_engine or '',
                    gender_hint=hint,
                )
            _emit_progress_from_thread(
                loop,
                payload.project_id, 'Translating',
                52 + int(28 * (already_done + translated_count) / total),
                f'Translated batch {completed} of {total_batches}.',
            )

        total_batches = len(batches)
        batch_workers = _translation_batch_workers(translator, total_batches)
        from contextlib import nullcontext
        session_cm = translator.session_context() if hasattr(translator, 'session_context') else nullcontext()
        with session_cm:
            if batch_workers <= 1:
                # Run directly on this thread so thread-affine browser sessions
                # (Playwright sync API) reuse one Chrome tab and one chat safely.
                for completed, batch in enumerate(batches, start=1):
                    try:
                        b, result, local = run_batch(batch)
                    except Exception as error:
                        if first_error is None:
                            first_error = error
                        continue
                    record_batch_result(b, result, local, completed, total_batches)
            else:
                with ThreadPoolExecutor(max_workers=batch_workers) as pool:
                    futures = [pool.submit(run_batch, batch) for batch in batches]
                    for completed, future in enumerate(as_completed(futures), start=1):
                        try:
                            b, result, local = future.result()
                        except Exception as error:
                            if first_error is None:
                                first_error = error
                            continue
                        record_batch_result(b, result, local, completed, total_batches)

        # 2) Lines a batch could not fill.
        # Browser engines already retried inside the same chat; do not flood with
        # single-line calls. For API engines, re-batch larger leftover sets in
        # compact groups of 8 before falling back to 1-by-1 for stubborn lines.
        if engine_name in BROWSER_TRANSLATION_ENGINES:
            if remaining and first_error is None:
                first_error = RuntimeError('the browser did not answer every line in this run')
            return

        leftovers = [key for key in ordered if key in remaining]
        if len(leftovers) >= 3:
            leftover_texts = [text for text, _hint in leftovers]
            small_batches: list[list[tuple[str, str]]] = []
            cursor = 0
            for text_batch in split_translation_batches(leftover_texts, max_lines=8, max_chars=1500):
                small_batches.append(leftovers[cursor:cursor + len(text_batch)])
                cursor += len(text_batch)
            for small_batch in small_batches:
                try:
                    b, result, local = run_batch(small_batch)
                except Exception as error:
                    if first_error is None:
                        first_error = error
                    continue
                for field in ('requests', 'retries', 'prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                    usage[field] += int(local.get(field, 0))
                for key, value in zip(b, result):
                    if not value:
                        continue
                    text, hint = key
                    members = remaining.pop(key, [])
                    for member in members:
                        member['translation'] = value
                    translated_count += len(members)
                    translation_memory.remember(
                        text, value, source_language, payload.target_language,
                        model_hint, glossary, provider=active_engine or '',
                        gender_hint=hint,
                    )

        for key in [item for item in ordered if item in remaining]:
            text, hint = key
            try:
                if supports_single_hint:
                    value = translator.translate(
                        text, payload.target_language, source_language, gender_hint=hint,
                    )
                else:
                    value = translator.translate(text, payload.target_language, source_language)
            except Exception as error:
                if first_error is None:
                    first_error = error
                continue
            if not str(value or '').strip():
                continue
            members = remaining.pop(key, [])
            for member in members:
                member['translation'] = value
            translated_count += len(members)
            usage['requests'] += 1
            translation_memory.remember(
                text, value, source_language, payload.target_language,
                model_hint, glossary, provider=active_engine or '',
                gender_hint=hint,
            )

    if pending:
        try:
            await run_in_threadpool(translate_batched if batch_capable else translate_pending)
        except Exception as error:
            persist_project(payload.project_id)
            update_project(payload.project_id, status='Ready', progress=52)
            raise HTTPException(
                status_code=502,
                detail=f'Translation failed: {_error_text(error)}. Press Translate again to resume where it stopped.',
            ) from error

    persist_project(payload.project_id)
    done = already_done + translated_count
    if first_error is not None or done < total:
        update_project(payload.project_id, status='Ready', progress=52 + int(28 * done / total))
        raise HTTPException(
            status_code=502,
            detail=(
                f'Translation failed on some segments: {_error_text(first_error)}. '
                f'{done} of {total} are saved. Press Translate again to resume the remaining {total - done}.'
            ),
        )

    if payload.openai_review and api_keys.has_key('openai'):
        # Optional quality pass: batched OpenAI review (40 lines per call instead
        # of 1 per line). Failures keep the existing translation cleanly.
        await emit_progress(payload.project_id, 'Translating', 82, 'Reviewing translations with OpenAI...')
        from backend.app.online_providers import openai_chat
        from backend.app.providers import parse_batch_reply

        review_targets = [segment for segment in segments if str(segment.get('translation') or '').strip()]
        reviewed = 0
        review_batch_size = 40
        for start_idx in range(0, len(review_targets), review_batch_size):
            batch_segs = review_targets[start_idx:start_idx + review_batch_size]
            body_lines = [
                f'{i}|Original: {seg["text"]} => Translation: {seg["translation"]}'
                for i, seg in enumerate(batch_segs, start=1)
            ]
            review_messages = [
                {'role': 'system', 'content': (
                    f'You review movie-dub subtitles translated to {payload.target_language}. '
                    'Improve naturalness, character tone, and grammar while keeping the meaning '
                    'and a subtitle-friendly length. Output ONLY "ID|improved_translation" lines '
                    'in the exact same ID order, one per input line, no notes.'
                )},
                {'role': 'user', 'content': '\n'.join(body_lines)},
            ]
            try:
                raw_reply = await run_in_threadpool(
                    lambda msgs=review_messages: api_keys.call_with_fallback(
                        'openai', lambda k: openai_chat(k, msgs), rotate=True,
                    ),
                )
                parsed_review = parse_batch_reply(raw_reply, set(range(1, len(batch_segs) + 1)))
                for i, seg in enumerate(batch_segs, start=1):
                    improved = str(parsed_review.get(i) or '').strip()
                    if (
                        improved
                        and improved != seg.get('translation')
                        and _translation_ok(str(seg.get('text') or ''), improved, source_language, payload.target_language)
                    ):
                        seg['translation'] = improved
                        reviewed += 1
            except Exception:
                continue
        persist_project(payload.project_id)
        await emit_progress(payload.project_id, 'Translating', 82, f'OpenAI review improved {reviewed} lines.')

    translated_chunks = [
        {'id': segment['id'], 'source': segment['text'], 'translation': segment['translation']}
        for segment in segments
        if segment.get('translation')
    ]
    await emit_progress(payload.project_id, 'Translating', 82, 'Translation complete and aligned with timeline.')
    update_project(payload.project_id, status='Ready', progress=82)
    return {
        'project_id': payload.project_id, 'status': 'ok',
        'translation': translated_chunks, 'chunks': translated_chunks,
        'engine': active_engine, 'usage': usage,
    }


@app.post('/api/process/tts/cancel')
async def cancel_tts(payload: ProcessingRequest) -> dict[str, str]:
    """Ask the running dub to stop; the lines finished so far are kept."""
    _tts_cancelled.add(payload.project_id)
    return {'status': 'cancelling', 'project_id': payload.project_id}


@app.post('/api/process/tts')
async def process_tts(payload: ProcessingRequest) -> dict[str, Any]:
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    segments = project.get('segments', [])
    if not segments:
        raise HTTPException(status_code=409, detail='Transcribe and translate the video before generating voice')
    if any(not segment.get('translation') for segment in segments):
        raise HTTPException(status_code=409, detail='Translate the transcript before generating voice')
    # An explicit VoxCPM engine must not silently fall back to Edge for a language it can't speak.
    if payload.tts_provider in ('voxcpm2', 'voxcpm_onnx'):
        voxcpm_mod = voxcpm_onnx if payload.tts_provider == 'voxcpm_onnx' else voxcpm_local
        if not voxcpm_mod.supports_language(_resolve_lang_code(payload.target_language)):
            supported = ', '.join(sorted(voxcpm_mod.VERIFIED_LANGUAGE_CODES))
            engine_name = 'VoxCPM2 ONNX 4-bit Fast' if payload.tts_provider == 'voxcpm_onnx' else 'VoxCPM2'
            raise HTTPException(
                status_code=409,
                detail=f'{engine_name} is enabled for ({supported}) here, so it cannot dub {payload.target_language}. Choose another voice engine or a supported target.',
            )

    # A project transcribed before sentence merging existed (or translated line by
    # line) still holds half-sentences. Rejoin them here, with the same rule the
    # transcription uses, so this Dub speaks "…giving him an ominous aura." as one
    # sentence instead of stopping to fit a 2-word tail. Cloned voices are spoken
    # line by line from per-line references, so their timeline is left alone.
    merged_lines = 0
    if payload.merge_lines and payload.tts_provider not in ('voxcpm_clone', 'voxcpm_onnx_clone'):
        merged_lines = _merge_project_sentences(project)
        if merged_lines:
            segments = project['segments']
            persist_project(payload.project_id)
            await emit_progress(
                payload.project_id, 'Generating Voice', 70,
                f'Rejoined {merged_lines} sentence(s) that Whisper had split. '
                'Synthesizing dubbed audio...',
            )

    await emit_progress(payload.project_id, 'Generating Voice', 70, 'Assigning voices and synthesizing dubbed audio...')
    update_project(payload.project_id, status='Processing', progress=70)
    # An explicit Dub run re-probes every engine, so a recovered voice service is
    # used immediately instead of inheriting an earlier run's short-circuit.
    tts_service.reset_unavailable()

    _tts_cancelled.discard(payload.project_id)
    should_cancel = lambda: payload.project_id in _tts_cancelled  # noqa: E731

    audio_dir = DATA_ROOT / payload.project_id / 'dub'
    audio_dir.mkdir(parents=True, exist_ok=True)
    # Purge leftover VoxCPM .wav clips when running an explicit non-VoxCPM engine (e.g. Edge TTS)
    # so old clone/offline WAVs cannot linger on disk across engine switches.
    if payload.tts_provider in ('edge', 'edge_warp', 'gemini', 'openai') and not payload.allow_tts_fallback:
        for stale_wav in audio_dir.glob('*.wav'):
            stale_wav.unlink(missing_ok=True)
    total_segments = len(segments)
    characters = project.get('characters') or {}
    lang_code = _resolve_lang_code(payload.target_language)
    use_openai_acting = payload.openai_acting and api_keys.has_key('openai')
    project_chunks = [
        (float(chunk.get('start') or 0), float(chunk.get('start') or 0) + float(chunk.get('duration') or 0))
        for chunk in project.get('chunks', [])
    ]

    def part_label_for(start: float) -> str:
        for part_index, (part_start, part_end) in enumerate(project_chunks):
            if part_start - 1e-6 <= start < part_end:
                return f' (part {part_index + 1} of {len(project_chunks)})'
        return ''

    if payload.voice == 'mixed':
        await emit_progress(
            payload.project_id, 'Generating Voice', 70,
            "Detecting each line's speaker gender for the mixed voice...",
        )
        gender_before = [str(segment.get('gender') or '') for segment in segments]
        mixed_labels = await run_in_threadpool(
            mixed_voice_labels, segments, characters,
            _dialogue_stem(project) or str(project.get('media_path') or ''),
            find_media_tool('ffmpeg'),
        )
        # Detected genders are saved on the lines (visible and overridable in the
        # Dubbing Track editor), so the next run classifies only new lines.
        if [str(segment.get('gender') or '') for segment in segments] != gender_before:
            persist_project(payload.project_id)
    else:
        mixed_labels = None
    clone_references: dict[str, Path] | None = None
    if payload.tts_provider in ('voxcpm_clone', 'voxcpm_onnx_clone'):
        from . import voxcpm_dub

        clone_module = voxcpm_onnx if payload.tts_provider == 'voxcpm_onnx_clone' else voxcpm_local
        try:
            voxcpm_dub.check_project(
                {**project, 'id': payload.project_id}, payload.target_language,
                engine='onnx' if payload.tts_provider == 'voxcpm_onnx_clone' else 'local',
            )
            if payload.tts_provider == 'voxcpm_onnx_clone' and not voxcpm_onnx.is_installed():
                raise ValueError('VoxCPM2 ONNX 4-bit Fast is not installed. Install it from AI Models first.')
        except ValueError as error:
            update_project(payload.project_id, status='Ready')
            raise HTTPException(status_code=409, detail=str(error)) from error
        ffmpeg = find_media_tool('ffmpeg')
        if not ffmpeg:
            update_project(payload.project_id, status='Ready')
            raise HTTPException(status_code=409, detail='FFmpeg was not found. Install FFmpeg to build voice references.')
        # Automatically cluster characters into Speaker 1..N when enabled and not yet diarized.
        unique_speakers = {str(seg.get('speaker') or 'Speaker 1') for seg in segments}
        if (
            clone_module.get_settings().get('auto_diarize', True)
            and len(unique_speakers) <= 1
            and len(segments) >= 2
            and speaker_diarization.is_available()
        ):
            try:
                await emit_progress(payload.project_id, 'Generating Voice', 70, 'Detecting character voices for cloning...')
                detected = await run_in_threadpool(voxcpm_dub.auto_detect_characters, ffmpeg, project, payload.project_id)
                persist_project(payload.project_id)
                await emit_progress(
                    payload.project_id, 'Generating Voice', 71,
                    f"Detected {detected['speaker_count']} character voice(s) for cloning.",
                )
            except Exception as error:
                logger.warning('Auto character detection skipped: %s', error)
        clone_references = await run_in_threadpool(
            voxcpm_dub.build_references, ffmpeg, {**project, 'id': payload.project_id},
            voxcpm_dub.dub_dir(payload.project_id),
        )
        if not clone_references:
            update_project(payload.project_id, status='Ready')
            raise HTTPException(status_code=409, detail='Could not cut a voice reference from the source audio.')

    # Resume support: audio files generated by an earlier (failed or partial)
    # run are reused, so re-running Dub continues instead of starting over.
    previous_by_id = {str(item.get('id')): item for item in project.get('audio_segments', [])}
    # The voice each line gets in the current run. Bind an immutable
    # StrictVoiceLock to EVERY individual segment BEFORE synthesis starts so
    # neither retries nor concurrent workers can swap or overwrite a line's voice.
    def voice_of(index: int) -> str:
        profile = characters.get(str(segments[index].get('speaker') or 'Speaker 1')) or {}
        return profile.get('voice') or (mixed_labels[index] if mixed_labels is not None else payload.voice)

    is_dual_voice_mode = payload.voice == 'mixed'
    segment_locks: list[StrictVoiceLock] = []
    for seg_idx in range(total_segments):
        assigned = voice_of(seg_idx)
        seg_mode = 'dual' if is_dual_voice_mode else 'single'
        segment_locks.append(resolve_voice_lock(assigned, payload.target_language, mode=seg_mode))

    if is_dual_voice_mode and segment_locks:
        male_locked = sum(1 for lock in segment_locks if lock.role == 'male')
        female_locked = sum(1 for lock in segment_locks if lock.role == 'female')
        logger.info(
            '[dual_voice] Locked %d segments for %s: %d male, %d female (voices=%s)',
            len(segment_locks), payload.target_language, male_locked, female_locked,
            sorted({lock.voice_id for lock in segment_locks}),
        )

    def voice_key_of(index: int) -> str:
        return segment_locks[index].voice_id

    # Isolate freshly synthesized clips into a unique per-job run folder so
    # leftover clips from previous runs or other engines never collide or bleed.
    job_run_dir = audio_dir / f'run_{uuid.uuid4().hex[:10]}'

    def ending_is_intact(previous: dict[str, Any]) -> bool:
        """May the audio of a line from an earlier run be reused?

        Only when the end of its last word is known to be there. A clip trimmed by
        an older rule lost that ending, and it cannot be put back: the line is
        spoken again (once — the new clip is kept like any other). Cloned lines
        are never trimmed as they are spoken, so a clone run reuses as before.
        """
        if clone_references is not None or payload.tts_provider in ('voxcpm2', 'voxcpm_onnx'):
            return True
        return previous.get('trim_version') == tts_service.TRIM_VERSION

    # Consecutive lines of one speaker, said without a real pause between them,
    # are spoken as one request (see segment_tts.group_lines_for_tts) and come
    # back as one clip per line. Grouping uses the immutable locked voice_id so
    # male and female lines are NEVER batched together.
    use_smart_edge = (
        clone_references is None
        and payload.tts_provider in ('edge', 'auto')
        and tts_service.candidate_providers(payload.tts_provider, lang_code, None)[:1] == ['edge']
    )
    # Edge TTS (WARP) batches same-voice lines via WordBoundary cuts just like
    # direct Edge (falling back cleanly to 1-by-1 when a voice/egress cannot
    # supply word timings), and uses the adaptive gate to stay smooth under load.
    use_warp_edge = (
        clone_references is None
        and payload.tts_provider == 'edge_warp'
        and tts_service.candidate_providers(payload.tts_provider, lang_code, None)[:1] == ['edge_warp']
    )
    merge = payload.merge_lines and clone_references is None
    if (use_smart_edge or use_warp_edge) and not merge:
        groups = segment_tts.smart_edge_groups(
            segments, voice_key_of,
            language=lang_code,
            can_merge=lambda index: _text_speakable(
                segments[index]['translation'], payload.target_language, segment_locks[index].voice_id),
        )
    elif merge:
        groups = segment_tts.group_lines_for_tts(
            segments, voice_key_of,
            can_merge=lambda index: _text_speakable(
                segments[index]['translation'], payload.target_language, segment_locks[index].voice_id),
        )
    else:
        groups = [[index] for index in range(total_segments)]

    # One job per group, in timeline order. Each job carries its own immutable
    # StrictVoiceLock bound before synthesis begins.
    jobs: list[dict[str, Any]] = []
    for group in groups:
        char_name = str(segments[group[0]].get('speaker') or 'Speaker 1')
        group_lock = segment_locks[group[0]]
        if clone_references is not None:
            from . import voxcpm_dub

            # Clone lines are stored as '<engine>:<speaker>', so they match only the same speaker.
            clone_engine_id = voxcpm_onnx.CLONE_ENGINE if payload.tts_provider == 'voxcpm_onnx_clone' else voxcpm_dub.CLONE_ENGINE
            expected_voice = f'{clone_engine_id}:{char_name}'
        elif payload.tts_provider == 'voxcpm2':
            expected_voice = f"{voxcpm_local.ENGINE_ID} (Offline):{voice_of(group[0]) or 'auto'}"
        elif payload.tts_provider == 'voxcpm_onnx':
            expected_voice = f"{voxcpm_onnx.ENGINE_ID} (Offline):{voice_of(group[0]) or 'auto'}"
        else:
            expected_voice = voice_of(group[0])
        reusable: list[dict[str, Any]] = []
        for index in group:
            segment = segments[index]
            seg_lock = segment_locks[index]
            previous = previous_by_id.get(str(segment['id']))
            stored_voice = str(previous.get('voice') or '') if previous else ''
            stored_tail = stored_voice.split(':', 1)[-1] if stored_voice else ''
            if payload.tts_provider == 'voxcpm2':
                voice_matches = stored_voice.startswith(voxcpm_local.ENGINE_ID)
            elif payload.tts_provider == 'voxcpm_onnx':
                voice_matches = stored_voice.startswith(voxcpm_onnx.ENGINE_ID)
            elif payload.tts_provider in ('voxcpm_clone', 'voxcpm_onnx_clone'):
                voice_matches = stored_voice == expected_voice
            elif payload.tts_provider == 'edge':
                voice_matches = (
                    (stored_voice.startswith('edge:') or ':' not in stored_voice)
                    and stored_tail in (seg_lock.voice_id, expected_voice)
                )
            elif payload.tts_provider == 'edge_warp':
                voice_matches = (
                    (stored_voice.startswith('edge_warp:') or ':' not in stored_voice)
                    and stored_tail in (seg_lock.voice_id, expected_voice)
                )
            elif payload.tts_provider in ('gemini', 'openai'):
                voice_matches = (
                    stored_voice == f'{payload.tts_provider}:{expected_voice}'
                    or (':' not in stored_voice and stored_voice == expected_voice)
                )
            else:
                is_voxcpm_stored = stored_voice.lower().startswith('voxcpm')
                voice_matches = (
                    not is_voxcpm_stored
                    and stored_tail in (seg_lock.voice_id, expected_voice)
                )
            prev_path = Path(str(previous.get('path') or '')) if previous else None
            if (previous and prev_path is not None and prev_path.is_file() and prev_path.stat().st_size > 0
                    and voice_matches and ending_is_intact(previous)):
                reusable.append({
                    'id': segment['id'],
                    'start': segment['start'],
                    'end': segment['end'],
                    'source_start': float(segment['start']),
                    'text': segment['translation'],
                    'voice': previous.get('voice', f'edge:{seg_lock.voice_id}'),
                    'gender': segment.get('gender') or _clip_gender(previous.get('voice') or seg_lock.voice_id),
                    'path': previous['path'],
                    'fit': previous.get('fit'),
                    # Trimmed by the current rule — that is why it may be reused. Said
                    # here again, or the export would trim and encode the clip once more.
                    **({'trimmed': True, 'trim_version': tts_service.TRIM_VERSION}
                       if previous.get('trim_version') == tts_service.TRIM_VERSION else {}),
                })
        jobs.append({
            'indexes': group,
            'character': char_name,
            'voice_lock': group_lock,
            'reused': reusable if len(reusable) == len(group) else None,
            'entries': None,    # one audio entry per line, once spoken
            'lengths': [],      # each clip's length in seconds when known (None = not measured)
            'cached': 0,        # lines served from the saved clips rather than requested
        })
    reused_total = sum(len(job['reused']) for job in jobs if job['reused'] is not None)
    # Lines skipped because their text has nothing speakable in it (leftover
    # untranslated source, punctuation only). Reported after the run.
    unspeakable: list[dict[str, Any]] = []

    # Counters shared by the workers. They only change between awaits on this
    # event loop, so no locking is needed.
    spoken = 0            # lines spoken (or skipped) in this run
    unsaved = 0           # finished lines not yet written to the project file
    cached = 0            # spoken lines that came from the saved clips
    last_save = time.monotonic()
    last_start = 0.0
    emitted_at = 0.0
    emitted_lines = reused_total
    rate_limited = False

    def completed_lines() -> int:
        return reused_total + spoken

    segment_order = {str(segment['id']): idx for idx, segment in enumerate(segments)}

    def collect() -> list[dict[str, Any]]:
        """Every audio entry finished so far, in timeline order."""
        audio: list[dict[str, Any]] = []
        for job in jobs:
            entries = job['reused'] if job['reused'] is not None else job['entries']
            if entries:
                audio.extend(entries)
        audio.sort(key=lambda entry: segment_order.get(str(entry.get('id')), 0))
        return audio

    async def persist(force: bool) -> None:
        """Write the finished lines to the project file.

        Throttled while the dub runs — a long film is one large JSON document —
        to every TTS_SAVE_EVERY_LINES finished lines and never more often than
        TTS_SAVE_MIN_INTERVAL. Forced at the end, on a failure and on a cancel.
        Lines lost to a crash in between are re-served from the saved clips.
        """
        nonlocal unsaved, last_save
        if not force and (unsaved < TTS_SAVE_EVERY_LINES
                          or time.monotonic() - last_save < TTS_SAVE_MIN_INTERVAL):
            return
        unsaved = 0
        last_save = time.monotonic()
        project['audio_segments'] = collect()
        await run_in_threadpool(persist_project, payload.project_id)

    is_voxcpm_local_run = payload.tts_provider in ('voxcpm2', 'voxcpm_clone')
    is_voxcpm_onnx_run = payload.tts_provider in ('voxcpm_onnx', 'voxcpm_onnx_clone')
    is_voxcpm_run = is_voxcpm_local_run or is_voxcpm_onnx_run
    voxcpm_module = voxcpm_onnx if is_voxcpm_onnx_run else voxcpm_local
    voxcpm_settings = voxcpm_module.get_settings() if is_voxcpm_run else {}
    voxcpm_steps = payload.voxcpm_steps if payload.voxcpm_steps is not None else voxcpm_settings.get('inference_timesteps')
    voxcpm_cfg = payload.voxcpm_cfg if payload.voxcpm_cfg is not None else voxcpm_settings.get('cfg_value')
    voxcpm_voice_prompt = (
        payload.voxcpm_voice_prompt if payload.voxcpm_voice_prompt is not None
        else str(voxcpm_settings.get('voice_prompt') or '')
    )
    voxcpm_voice_lock = (
        payload.voxcpm_voice_lock if payload.voxcpm_voice_lock is not None
        else bool(voxcpm_settings.get('voice_lock', True))
    )
    voxcpm_auto_unload = (
        payload.voxcpm_auto_unload if payload.voxcpm_auto_unload is not None
        else bool(voxcpm_settings.get('auto_unload', True))
    )
    voxcpm_target_lufs = float(voxcpm_settings.get('target_lufs', voxcpm_local.DEFAULT_TARGET_LUFS))
    voxcpm_device_badge = ''
    if is_voxcpm_run:
        hw = voxcpm_module.hardware_report()
        if hw.get('device') == 'cuda':
            voxcpm_device_badge = ' · GPU 4-bit' if hw.get('quantized_4bit') else ' · GPU'
        else:
            voxcpm_device_badge = ' · CPU'
    voxcpm_normal_anchors: dict[str, str] = {}
    if payload.tts_provider in ('voxcpm2', 'voxcpm_onnx') and voxcpm_voice_lock:
        # Seed voice-lock anchors from already-finished reused lines so resumed lines keep the exact same voice.
        for job in jobs:
            reused = job.get('reused')
            if reused and job['character'] not in voxcpm_normal_anchors:
                first_path = str(reused[0].get('path') or '')
                if first_path and Path(first_path).is_file():
                    voxcpm_normal_anchors[job['character']] = first_path
    tts_started_at = time.monotonic()

    async def announce(message: str | None = None, progress: int | None = None) -> None:
        nonlocal emitted_at, emitted_lines
        emitted_at = time.monotonic()
        emitted_lines = completed_lines()
        if message is None:
            eta_suffix = ''
            remaining = max(0, total_segments - completed_lines())
            if is_voxcpm_run and spoken > 0 and remaining > 0:
                avg_sec = (time.monotonic() - tts_started_at) / spoken
                eta_sec = int(round(avg_sec * remaining))
                eta_str = f'{eta_sec // 60}m {eta_sec % 60:02d}s' if eta_sec >= 60 else f'{eta_sec}s'
                eta_suffix = f' · ~{eta_str} left'
            message = (f'Synthesizing segment {completed_lines()} of {total_segments}'
                       f'{part_label_for(last_start)}{voxcpm_device_badge}{eta_suffix}...')
        await emit_progress(
            payload.project_id, 'Generating Voice',
            progress if progress is not None else 70 + int(24 * completed_lines() / total_segments),
            message,
            completed_segments=completed_lines(), total_segments=total_segments,
            cached_segments=reused_total + cached, rate_limited=rate_limited,
        )

    async def announce_if_due() -> None:
        now = time.monotonic()
        due_soon = completed_lines() - emitted_lines >= TTS_PROGRESS_EVERY_LINES and now - emitted_at >= 0.3
        if due_soon or now - emitted_at >= 2.0:
            await announce()

    # Adaptive AIMD concurrency gate: legacy single-IP Edge runs 2->3 concurrent
    # batches (avoids Microsoft's 1006 burst close on large Khmer batches) and
    # scales linearly when EDGE_TTS_PROXIES provides multiple egress IPs. Fast
    # Edge starts at 8 concurrent batches (14-slot parallel turn gate inside
    # edge_fast) and scales the same way.
    _proxy_count = max(1, edge_proxies.count()) if use_smart_edge else 1
    _gate_cond = asyncio.Condition()
    _gate_active = 0
    _fast_edge_run = use_smart_edge and edge_fast_enabled() and not _using_mock_edge_tts()
    if _fast_edge_run:
        if _proxy_count == 1 and lang_code == 'km':
            # Cap single-IP Khmer Edge concurrency at 3 to prevent Microsoft 1006 bursts.
            _gate_limit = 3
            _gate_max = 3
        else:
            _gate_limit = 4 if _proxy_count == 1 else min(8 * _proxy_count, 32)
            _gate_max = 6 if _proxy_count == 1 else min(14 * _proxy_count, 48)
    elif use_warp_edge:
        # WARP egress pool: honor the configured egresses x per-egress cap.
        # On a single WARP IP, cap Khmer at 3 concurrent batches instead of
        # overriding per_egress=3 up to 4->8, which caused close-1006 bursts.
        from backend.app import edge_warp as edge_warp_module

        _warp_egresses = max(1, edge_warp_module.configured_egress_count())
        _warp_per_egress = edge_warp_module.resolve_per_egress_concurrency()
        _warp_slots = max(1, _warp_egresses * _warp_per_egress)
        if _warp_egresses == 1 and lang_code == 'km':
            _gate_limit = min(3, _warp_slots)
            _gate_max = min(3, _warp_slots)
        elif _warp_egresses == 1:
            _gate_limit = min(4, _warp_slots)
            _gate_max = min(4, max(3, _warp_slots))
        else:
            _gate_limit = min(24, max(4, _warp_slots))
            _gate_max = min(32, max(8, _warp_slots))
    else:
        _gate_limit = (2 if _proxy_count == 1 else min(4 * _proxy_count, 32)) if use_smart_edge else TTS_CONCURRENCY
        _gate_max = (3 if _proxy_count == 1 else min(6 * _proxy_count, 48)) if use_smart_edge else TTS_CONCURRENCY
    _gate_clean = 0
    _gate_failed = False

    def on_rate_limited(seconds: float, reason: str = '') -> None:
        """Heard from the voice engine: a pause of `seconds` has begun, or 0.0 once requests go through."""
        nonlocal rate_limited, _gate_limit, _gate_clean
        limited = seconds > 0
        if limited:
            # WARP retries a transient drop per request with backoff; stepping
            # the gate down by 1 keeps healthy sibling batches moving instead of
            # collapsing throughput straight to 1.
            _gate_limit = max(1, _gate_limit - 1) if use_warp_edge else 1
            _gate_clean = 0
        if limited == rate_limited:
            return
        rate_limited = limited
        reason_suffix = f' ({reason})' if reason else ''
        message = (f'Voice service asked for a pause{reason_suffix}; resuming in {seconds:.0f} s...'
                   if limited else 'Voice service is answering again; continuing...')
        asyncio.create_task(announce(message))
    on_rate_limited._accepts_reason = True  # type: ignore[attr-defined]

    async def finished(job: dict[str, Any]) -> None:
        nonlocal spoken, unsaved, cached, last_start
        spoken += len(job['indexes'])
        unsaved += len(job['indexes'])
        cached += job['cached']
        last_start = float(segments[job['indexes'][-1]].get('start') or 0)
        await announce_if_due()
        await persist(force=False)

    async def skip(index: int, error: Exception) -> None:
        # One line with nothing speakable in it must not abort the dub or
        # blacklist the engine — every other line synthesizes fine. Flag it,
        # keep going, and report the full list at the end.
        unspeakable.append({'index': index + 1, 'text': segments[index]['translation']})
        await announce(f'Line {index + 1} skipped: {error}')

    async def line_analysis(index: int, char_name: str) -> tuple[dict[str, Any], str, int]:
        previous_text = str(segments[index - 1].get('translation') or '') if index > 0 else None
        following_text = str(segments[index + 1].get('translation') or '') if index + 1 < total_segments else None
        if payload.acting:
            def analyze() -> dict[str, Any]:
                return acting.analyze(
                    segments[index]['translation'], previous_text, following_text,
                    char_name, payload.target_language, use_openai=use_openai_acting,
                )
            # The optional OpenAI reading is a network call: keep it off the event loop.
            analysis = await run_in_threadpool(analyze) if use_openai_acting else analyze()
        else:
            analysis = {'emotion': 'Neutral', 'intensity': payload.intensity,
                        'style': 'Natural', 'pacing': 'Natural', 'pause_before': False,
                        'analyzer': 'none'}
        emotion = (analysis.get('emotion') or 'Neutral') if payload.emotion == 'Auto' else payload.emotion
        intensity = analysis.get('intensity', payload.intensity) if payload.emotion == 'Auto' else payload.intensity
        return analysis, emotion, int(intensity)

    def fresh_entry(index: int, result: dict[str, Any], char_name: str) -> dict[str, Any]:
        segment = segments[index]
        entry = {
            'id': segment['id'],
            'start': segment['start'],
            'end': segment['end'],
            'source_start': float(segment['start']),
            'text': segment['translation'],
            'character': char_name,
            'voice': f"{result['provider']}:{result['voice']}",
            'gender': segment.get('gender') or _clip_gender(result['voice']),
            'path': result['path'],
        }
        if result.get('trimmed'):
            # Its silence padding is gone: never trim this clip again. The rule that
            # trimmed it is kept too, so a later run can tell it from older audio.
            entry['trimmed'] = True
            entry['trim_version'] = tts_service.TRIM_VERSION
        return entry

    async def speak_line(index: int, output_path: str, char_name: str,
                         lock: StrictVoiceLock) -> tuple[dict[str, Any], bool, float | None]:
        """Speak one line on its own with its immutable StrictVoiceLock."""
        analysis, emotion, intensity = await line_analysis(index, char_name)
        profile = dict(characters.get(char_name) or {})
        profile.pop('voice', None)  # immutable StrictVoiceLock governs the voice
        result = await tts_service.synthesize_line_async(
            segments[index]['translation'],
            output_path,
            provider_pref=payload.tts_provider,
            language_name=payload.target_language,
            lang_code=lang_code,
            voice_pref=voice_of(index),
            model_pref=payload.tts_model,
            speed=payload.speed,
            emotion=emotion,
            intensity=intensity,
            character_profile=profile,
            analysis=analysis,
            allow_fallback=payload.allow_tts_fallback,
            on_rate_limited=on_rate_limited,
            voice_lock=lock,
        )
        out_file = Path(output_path)
        if not out_file.is_file() or out_file.stat().st_size == 0:
            out_file.unlink(missing_ok=True)
            raise RuntimeError(f'Empty audio clip generated for segment {segments[index]["id"]} ({lock.voice_id})')
        entry = fresh_entry(index, result, char_name)
        return entry, bool(result.get('cached')), result.get('clip_seconds')

    async def speak(job: dict[str, Any]) -> None:
        """Speak one group and record the outcome on the job."""
        indexes, char_name = job['indexes'], job['character']
        job_lock: StrictVoiceLock = job['voice_lock']
        job_run_dir.mkdir(parents=True, exist_ok=True)
        outputs = [job_run_dir / f'seg_{index + 1:04d}_{segment_locks[index].role}.mp3' for index in indexes]
        entries: list[dict[str, Any]] = []
        lengths: list[float | None] = []
        from_cache = 0
        try:
            if clone_references is not None:
                from . import voxcpm_dub

                # VoxCPM clone engine: speak the line in the speaker's own voice. Never
                # falls back to another engine, so the cloned voice can't silently change.
                index = indexes[0]
                reference = clone_references.get(char_name) or next(iter(clone_references.values()))
                clone_out = job_run_dir / f'{index + 1:04d}.wav'
                clone_kwargs: dict[str, Any] = {
                    'engine': 'onnx' if payload.tts_provider == 'voxcpm_onnx_clone' else 'local',
                }
                if voxcpm_cfg is not None:
                    clone_kwargs['cfg_value'] = voxcpm_cfg
                if voxcpm_steps is not None:
                    clone_kwargs['inference_timesteps'] = voxcpm_steps
                if abs(float(payload.speed or 1.0) - 1.0) > 0.02:
                    clone_kwargs['speed'] = payload.speed
                await run_in_threadpool(
                    voxcpm_dub.synthesize_clone_line, segments[index]['translation'], reference, clone_out, **clone_kwargs,
                )
                segment = segments[index]
                clone_voice_id = (
                    voxcpm_onnx.CLONE_ENGINE if payload.tts_provider == 'voxcpm_onnx_clone'
                    else voxcpm_dub.CLONE_ENGINE
                )
                entries = [{
                    'id': segment['id'],
                    'start': segment['start'],
                    'end': segment['end'],
                    'source_start': float(segment['start']),
                    'text': segment['translation'],
                    'character': char_name,
                    'voice': f"{clone_voice_id}:{char_name}",
                    'gender': segment.get('gender'),
                    'path': str(clone_out),
                }]
            elif payload.tts_provider in ('voxcpm2', 'voxcpm_onnx') and len(indexes) == 1:
                # Normal VoxCPM2 dub with optional Voice Design prompt and per-speaker Voice Lock.
                index = indexes[0]
                vox_out = job_run_dir / f'{index + 1:04d}.wav'
                anchor = voxcpm_normal_anchors.get(char_name) if voxcpm_voice_lock else None
                provider_cls = voxcpm_onnx.VoxCPMOnnxProvider if payload.tts_provider == 'voxcpm_onnx' else voxcpm_local.VoxCPMProvider
                provider_inst = provider_cls()
                result = await run_in_threadpool(
                    provider_inst.synthesize,
                    segments[index]['translation'],
                    voice_of(index),
                    str(vox_out),
                    lang_code,
                    payload.speed,
                    reference_wav_path=anchor,
                    cfg_value=voxcpm_cfg,
                    inference_timesteps=voxcpm_steps,
                    voice_prompt=voxcpm_voice_prompt,
                    target_lufs=voxcpm_target_lufs,
                )
                if voxcpm_voice_lock and char_name not in voxcpm_normal_anchors and vox_out.is_file():
                    voxcpm_normal_anchors[char_name] = str(vox_out)
                entries = [fresh_entry(index, result, char_name)]
                lengths = [None]
            elif len(indexes) == 1:
                entry, was_cached, length = await speak_line(
                    indexes[0], str(outputs[0]), char_name, segment_locks[indexes[0]],
                )
                entries, from_cache = [entry], int(was_cached)
                lengths = [length]
            else:
                analyses = [
                    (await line_analysis(index, str(segments[index].get('speaker') or 'Speaker 1')))[0]
                    for index in indexes
                ]
                group_profile = dict(characters.get(char_name) or {})
                group_profile.pop('voice', None)
                results = await tts_service.synthesize_group_async(
                    [segments[index]['translation'] for index in indexes],
                    [str(output) for output in outputs],
                    provider_pref=payload.tts_provider,
                    language_name=payload.target_language,
                    lang_code=lang_code,
                    voice_pref=voice_of(indexes[0]),
                    model_pref=payload.tts_model,
                    speed=payload.speed,
                    emotion='Auto',
                    intensity=payload.intensity,
                    character_profile=group_profile,
                    analyses=analyses,
                    allow_fallback=payload.allow_tts_fallback,
                    on_rate_limited=on_rate_limited,
                    voice_lock=job_lock,
                )
                for index, output in zip(indexes, outputs):
                    if not output.is_file() or output.stat().st_size == 0:
                        output.unlink(missing_ok=True)
                        raise RuntimeError(
                            f'Empty audio clip generated for segment {segments[index]["id"]} ({job_lock.voice_id})'
                        )
                entries = [
                    fresh_entry(index, result, str(segments[index].get('speaker') or 'Speaker 1'))
                    for index, result in zip(indexes, results)
                ]
                from_cache = sum(1 for result in results if result.get('cached'))
                lengths = [result.get('clip_seconds') for result in results]
        except UnspeakableTextError as error:
            if len(indexes) == 1:
                await skip(indexes[0], error)
            else:
                # Not expected inside a group (each line was checked first). Speak the
                # lines one at a time so only the line at fault is reported.
                for index, output in zip(indexes, outputs):
                    line_char = str(segments[index].get('speaker') or 'Speaker 1')
                    try:
                        entry, was_cached, length = await speak_line(
                            index, str(output), line_char, segment_locks[index],
                        )
                    except UnspeakableTextError as line_error:
                        await skip(index, line_error)
                        continue
                    entries.append(entry)
                    from_cache += int(was_cached)
                    lengths.append(length)
        except BaseException:
            for output in outputs:
                Path(output).unlink(missing_ok=True)    # nothing half-written is left behind
            raise
        job['entries'], job['lengths'], job['cached'] = entries, lengths, from_cache
        await finished(job)

    _smart_wait_lock = asyncio.Lock()
    _smart_wait_until = 0.0
    _smart_wait_cycle = 0

    async def _smart_wait_pause(reason_text: str) -> bool:
        """Coordinated progressive smart-wait with live 1s countdown; returns False if cancelled."""
        nonlocal rate_limited, _gate_limit, _gate_clean, _smart_wait_until, _smart_wait_cycle
        from backend.app import edge_egress

        pool = edge_egress.egress_pool()
        async with _smart_wait_lock:
            now = time.monotonic()
            if _smart_wait_until <= now:
                idx = min(_smart_wait_cycle, len(TTS_SMART_WAIT_SCHEDULE) - 1)
                _smart_wait_cycle += 1
                base_wait = TTS_SMART_WAIT_SCHEDULE[idx]
                wait_s = max(1.0, base_wait * random.uniform(0.85, 1.15)) if base_wait >= 5.0 else base_wait
                if pool.has_proxies() and pool.refresh() == 0:
                    soonest = pool.soonest_cooldown_remaining()
                    if soonest > 0:
                        wait_s = min(max(wait_s, min(soonest, 90.0)), 90.0)
                    edge_egress.logger.warning('[edge_egress] all egresses cooling, waiting %.0fs', wait_s)
                if use_warp_edge:
                    from backend.app import edge_warp as edge_warp_module

                    warp_state = edge_warp_module.warp_pool_status()
                    warp_summary = warp_state.get('summary') or {}
                    if (warp_summary.get('total', 0) > 0
                            and warp_summary.get('ready', 0) == 0
                            and warp_summary.get('cooldown', 0) > 0):
                        soonest = min(
                            (float(item.get('cooldown_remaining_s') or 0.0)
                             for item in warp_state.get('egresses', [])),
                            default=0.0,
                        )
                        if soonest > 0:
                            wait_s = min(max(wait_s, min(soonest, 90.0)), 90.0)
                        edge_warp_module.logger.warning(
                            '[edge_warp] all pool egresses cooling, waiting %.0fs', wait_s
                        )
                _smart_wait_until = now + wait_s
                rate_limited = True
                _gate_limit = 1
                _gate_clean = 0
                await persist(force=True)
            cycle_num = _smart_wait_cycle
            while True:
                if should_cancel():
                    return False
                rem = _smart_wait_until - time.monotonic()
                if rem <= 0:
                    break
                await announce(
                    f'Edge TTS paused ({reason_text}) — smart waiting {int(math.ceil(rem))}s '
                    f'before auto-resuming (cycle {cycle_num})...'
                )
                await asyncio.sleep(min(TTS_SMART_WAIT_TICK_SECONDS, rem))
            if should_cancel():
                return False
            pool.refresh()
            await announce(f'Resuming Edge TTS automatically (attempt {cycle_num + 1})...')
            return True

    async def run_job(job: dict[str, Any]) -> None:
        nonlocal _gate_active, _gate_limit, _gate_clean, _gate_failed, _smart_wait_cycle, rate_limited
        async with _gate_cond:
            while _gate_active >= _gate_limit and not _gate_failed:
                await _gate_cond.wait()
            if _gate_failed:
                return
            _gate_active += 1
        try:
            while not should_cancel() and not _gate_failed:
                try:
                    await speak(job)
                    if _smart_wait_cycle > 0:
                        _smart_wait_cycle = 0
                        rate_limited = False
                        await announce('Voice service recovered — continuing dub...')
                    if (use_smart_edge or use_warp_edge) and not rate_limited:
                        _gate_clean += 1
                        ramp_threshold = 2 if use_warp_edge else 3
                        if _gate_clean >= ramp_threshold and _gate_limit < _gate_max:
                            _gate_limit += 1
                            _gate_clean = 0
                    break
                except SpeechRateLimitedError as rl_err:
                    if not payload.smart_wait_on_rate_limit or payload.allow_tts_fallback:
                        raise
                    short_reason = 'HTTP 403' if '403' in str(rl_err) else 'HTTP 429' if '429' in str(rl_err) else 'rate limit'
                    keep_going = await _smart_wait_pause(short_reason)
                    if not keep_going:
                        return
        except BaseException:
            _gate_failed = True
            raise
        finally:
            async with _gate_cond:
                _gate_active -= 1
                _gate_cond.notify_all()

    # Edge TTS (WARP): one shared connector per egress + pool + single proxy
    # preflight for the whole run, instead of a fresh handshake per line.
    _warp_stack = contextlib.AsyncExitStack()
    if use_warp_edge:
        from backend.app import edge_warp as edge_warp_module

        try:
            await _warp_stack.enter_async_context(edge_warp_module.warp_connector_session())
        except Exception as error:
            await _warp_stack.aclose()
            update_project(payload.project_id, status='Ready', progress=70)
            raise HTTPException(
                status_code=502,
                detail=(
                    f'Voice generation failed: {_error_text(error, "Dub")}. '
                    'Press Dub again to resume where it stopped.'
                ),
            ) from error

    to_speak = [job for job in jobs if job['reused'] is None]
    if to_speak:
        await announce()
    if clone_references is not None or payload.tts_provider in ('voxcpm2', 'voxcpm_onnx'):
        # Local VoxCPM engines speak one line at a time (and lock speaker voice in order).
        async def run_in_order() -> None:
            for job in to_speak:
                if should_cancel():
                    return
                await speak(job)
                if clone_references is not None and is_voxcpm_local_run:
                    voxcpm_local.maybe_clear_cuda_cache()
        tasks = [asyncio.create_task(run_in_order())] if to_speak else []
    else:
        tasks = [asyncio.create_task(run_job(job)) for job in to_speak]
    cancelled = False
    try:
        if tasks:
            # Wait for the first failure or the end. Once the voice engine has said
            # it is done for now, no further line is requested.
            await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
    finally:
        # Read the request before it is cleared below: a cancel is a cancel, also
        # when it lands as the last line finishes.
        cancelled = should_cancel()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await _warp_stack.aclose()
        _tts_cancelled.discard(payload.project_id)
        if is_voxcpm_run and voxcpm_auto_unload:
            if is_voxcpm_local_run:
                await run_in_threadpool(voxcpm_local.unload)
            if is_voxcpm_onnx_run:
                await run_in_threadpool(voxcpm_onnx.unload)

    failure: BaseException | None = None
    for task in tasks:
        if task.cancelled():
            continue
        error = task.exception()
        if error is not None and (failure is None or isinstance(error, SpeechRateLimitedError)):
            failure = error
    if failure is not None or cancelled:
        await persist(force=True)
        update_project(payload.project_id, status='Ready', progress=70)
    if failure is not None:
        kept = len(collect())
        if isinstance(failure, SpeechRateLimitedError):
            detail = f'{failure} {kept} of {total_segments} line(s) are saved.'
        else:
            detail = f'Voice generation failed: {_error_text(failure, "Dub")}. Press Dub again to resume where it stopped.'
        raise HTTPException(status_code=502, detail=detail) from failure
    if cancelled:
        # The lines finished so far are kept as they are. The next Dub run fits them
        # along with the rest, and an export always fits every clip it mixes.
        audio_segments = collect()
        await announce(f'Dubbing cancelled — {len(audio_segments)} line(s) kept.')
        update_project(payload.project_id, status='Ready', progress=70)
        vtt_segments = [{**segment, 'text': segment['translation']} for segment in segments]
        return {
            'project_id': payload.project_id, 'status': 'ok', 'cancelled': True,
            'result': {
                # Also inside the result, where the UI reads a transcription's.
                'cancelled': True,
                'provider': _engines_used(audio_segments),
                'voice': audio_segments[0]['voice'] if audio_segments else payload.voice,
                'segments': audio_segments,
                'subtitle_vtt': chunk_engine.build_vtt(vtt_segments),
                'merged_lines': merged_lines,
                **({'timeline': segments} if merged_lines else {}),
            },
        }

    if unspeakable:
        # The finished lines are kept exactly as a failure keeps them: unpinned until
        # now, so they must be put on the project before it is written.
        audio_segments = collect()
        project['audio_segments'] = audio_segments
        persist_project(payload.project_id)
        update_project(payload.project_id, status='Ready', progress=70)
        shown = '; '.join(
            f'line {item["index"]} ("{_text_snippet(item["text"])}")'
            for item in unspeakable[:8]
        )
        extra = f' (+{len(unspeakable) - 8} more)' if len(unspeakable) > 8 else ''
        raise HTTPException(
            status_code=422,
            detail=(
                f'{len(unspeakable)} line(s) have no text a {payload.target_language} voice can pronounce '
                f'— usually lines that were never translated: {shown}{extra}. '
                'Fix those lines in the Dubbing Track editor and press Dub again; '
                f'{len(audio_segments)} finished line(s) are kept.'
            ),
        )

    # The real line counts go out with the last line spoken, so the UI ends on
    # them — also when every line was reused and nothing was requested.
    await announce('Fitting each dubbed line into the timeline...', progress=95)
    ffmpeg_tool = find_media_tool('ffmpeg')
    ffprobe_tool = find_media_tool('ffprobe')
    # Clip lengths measured when the lines were spoken (or remembered with the
    # saved clips), so those lines are fitted without probing their files again.
    known_lengths = {
        str(entry['id']): length
        for job in jobs if job['entries']
        for entry, length in zip(job['entries'], job['lengths'])
    }
    audio_segments = collect()
    squeezed = 0
    fit_max_tempo = (
        voxcpm_onnx.MAX_ATEMPO if is_voxcpm_onnx_run else voxcpm_local.MAX_ATEMPO
    ) if is_voxcpm_run else segment_tts.MAX_FIT_TEMPO
    for entry in audio_segments:
        if entry.get('fit') or not str(entry.get('path') or ''):
            continue
        try:
            report = await run_in_threadpool(
                segment_tts.fit_entry, entry, max_tempo=fit_max_tempo,
                ffmpeg=ffmpeg_tool, ffprobe=ffprobe_tool,
                clip_seconds=known_lengths.get(str(entry['id'])),
            )
            if float(report.get('tempo') or 1.0) > 1.0:
                squeezed += 1
            if is_voxcpm_run and float(report.get('overrun_seconds') or 0.0) > 0.05:
                voxcpm_module.logger.warning(
                    '[%s] Segment %s overran cue by %.2fs after %.2fx atempo cap; left uncrushed.',
                    voxcpm_module.ENGINE_ID, entry.get('id'), float(report['overrun_seconds']), fit_max_tempo,
                )
        except Exception:
            # A line that cannot be measured stays as it is; the QC report lists it.
            continue
    if squeezed:
        await emit_progress(
            payload.project_id, 'Generating Voice', 95,
            f'{squeezed} line(s) time-compressed to fit their cue.',
        )
    audio_segments = await run_in_threadpool(
        _resolve_speech_overlaps, audio_segments, _media_duration_seconds(project),
    )
    project['audio_segments'] = audio_segments
    persist_project(payload.project_id)
    # Purge any leftover/orphaned clips and stale per-job folders in audio_dir
    # that are not referenced by the active audio_segments so old runs never bleed.
    active_clip_paths = {
        Path(str(item.get('path') or '')).resolve()
        for item in audio_segments if item.get('path')
    }
    for stale in list(audio_dir.rglob('*')):
        if stale.is_file() and stale.suffix.lower() in ('.mp3', '.wav', '.m4a', '.ogg'):
            try:
                if stale.resolve() not in active_clip_paths:
                    stale.unlink(missing_ok=True)
            except OSError:
                pass
    for subdir in list(audio_dir.glob('run_*')):
        if subdir.is_dir():
            try:
                if not any(subdir.iterdir()):
                    subdir.rmdir()
            except OSError:
                pass
    if reused_total:
        await emit_progress(
            payload.project_id, 'Generating Voice', 96,
            f'Dub audio ready ({reused_total} parts reused from the previous run).',
        )
    vtt_segments = [
        {**segment, 'text': segment['translation']}
        for segment in segments
    ]
    result = {
        # Report the engine(s) that actually produced the audio, not a fixed label.
        'provider': _engines_used(audio_segments),
        'voice': audio_segments[0]['voice'] if audio_segments else payload.voice,
        'segments': audio_segments,
        'subtitle_vtt': chunk_engine.build_vtt(vtt_segments),
        # How many split sentences this run rejoined, and the timeline it left
        # behind, so the editor shows one block per sentence instead of the halves.
        'merged_lines': merged_lines,
        **({'timeline': segments} if merged_lines else {}),
    }

    await emit_progress(payload.project_id, 'Generating Voice', 96, 'Dubbed waveform synced with the original timeline.')
    update_project(payload.project_id, status='Ready', progress=96)
    return {'project_id': payload.project_id, 'status': 'ok', 'result': result}


async def _run_tool(command: list[str]) -> None:
    """Run one ffmpeg command to the end without blocking the event loop.

    Mixing and encoding a long film takes minutes. The event loop has to stay
    free for all of them — /ws progress frames and every other request are
    served from it — so the command runs in a worker thread. It is not
    asyncio.create_subprocess_exec: the server runs on a selector event loop on
    Windows (see run_server.py), which cannot start subprocesses. Fails with the
    same CalledProcessError a blocking run would, stderr included.
    """
    await run_in_threadpool(subprocess.run, command, check=True, capture_output=True, text=True)


# Dubbed lines per pre-mix command. Every line adds an input and a filter to the
# command line, and Windows caps a command line at ~32k characters (WinError 206).
MIX_BATCH_CLIPS = 80
_CPU_VIDEO_ENCODER_ARGS = ('-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20', '-pix_fmt', 'yuv420p')
_HW_VIDEO_ENCODER_CANDIDATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ('h264_nvenc', ('-c:v', 'h264_nvenc', '-preset', 'p4', '-cq', '21', '-pix_fmt', 'yuv420p')),
    ('h264_qsv', ('-c:v', 'h264_qsv', '-preset', 'veryfast', '-global_quality', '22', '-pix_fmt', 'yuv420p')),
    ('h264_amf', ('-c:v', 'h264_amf', '-quality', 'speed', '-rc', 'cqp', '-qp_i', '20', '-qp_p', '20', '-pix_fmt', 'yuv420p')),
)
_DETECTED_ENCODER_CACHE: dict[str, tuple[str, tuple[str, ...]]] = {}


def _detect_video_encoder(ffmpeg: str) -> tuple[str, list[str]]:
    """Probe the fastest working H.264 encoder (NVENC -> QSV -> AMF -> libx264), cached per ffmpeg binary."""
    cached = _DETECTED_ENCODER_CACHE.get(ffmpeg)
    if cached is not None:
        return cached[0], list(cached[1])
    for name, enc_args in _HW_VIDEO_ENCODER_CANDIDATES:
        try:
            probe = subprocess.run(
                [
                    ffmpeg, '-hide_banner', '-loglevel', 'error',
                    '-f', 'lavfi', '-i', 'color=c=black:s=128x128:d=0.1:r=24',
                    '-frames:v', '1', *enc_args, '-f', 'null', '-',
                ],
                capture_output=True, text=True, timeout=8,
            )
            if probe.returncode == 0:
                _DETECTED_ENCODER_CACHE[ffmpeg] = (name, enc_args)
                return name, list(enc_args)
        except Exception:  # noqa: BLE001
            continue
    _DETECTED_ENCODER_CACHE[ffmpeg] = ('libx264', _CPU_VIDEO_ENCODER_ARGS)
    return 'libx264', list(_CPU_VIDEO_ENCODER_ARGS)


def _filter_readable_audio(ffprobe: str, segments_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Non-blocking clip validation: runs in threadpool, using fast MP3 check unless _is_readable_audio is mocked."""
    readable: list[dict[str, Any]] = []
    use_fast_mp3 = (
        getattr(_is_readable_audio, '__module__', '') == __name__
        and getattr(_probe_audio_duration, '__module__', '') == __name__
    )
    for item in segments_list:
        raw_path = item.get('path')
        if not raw_path:
            continue
        p = Path(str(raw_path))
        if not p.is_file():
            continue
        if use_fast_mp3 and p.suffix.lower() == '.mp3':
            if tts_service._has_audio(p):
                readable.append(item)
            continue
        if _is_readable_audio(ffprobe, str(p)):
            readable.append(item)
    return readable


def _run_ffmpeg_encode(
    command: list[str],
    *,
    encoder_name: str,
    cpu_fallback_command: list[str] | None = None,
    total_duration: float = 0.0,
    on_progress: Callable[[float], None] | None = None,
) -> None:
    """Run an FFmpeg video encode with optional live progress parsing and automatic libx264 fallback."""
    def _exec(cmd: list[str]) -> subprocess.CompletedProcess[str]:
        if on_progress is None or total_duration <= 0.0:
            return subprocess.run(cmd, check=True, capture_output=True, text=True)
        # Insert -progress pipe:1 -nostats right after ffmpeg binary for live out_time_us updates.
        prog_cmd = [cmd[0], '-nostats', '-progress', 'pipe:1', *cmd[1:]]
        proc = subprocess.Popen(
            prog_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        stderr_chunks: list[str] = []

        def _drain_stderr() -> None:
            if proc.stderr is not None:
                stderr_chunks.append(proc.stderr.read())

        err_thread = threading.Thread(target=_drain_stderr, daemon=True)
        err_thread.start()
        assert proc.stdout is not None
        last_ratio = -1.0
        for line in proc.stdout:
            line = line.strip()
            if line.startswith('out_time_us=') or line.startswith('out_time_ms='):
                raw_val = line.split('=', 1)[1].strip()
                if raw_val.isdigit():
                    seconds = int(raw_val) / 1_000_000.0
                    ratio = max(0.0, min(1.0, seconds / total_duration))
                    if ratio - last_ratio >= 0.03:
                        last_ratio = ratio
                        try:
                            on_progress(ratio)
                        except Exception:  # noqa: BLE001
                            pass
        ret = proc.wait()
        err_thread.join(timeout=2.0)
        stderr_text = ''.join(stderr_chunks)
        if ret != 0:
            raise subprocess.CalledProcessError(ret, cmd, output='', stderr=stderr_text)
        return subprocess.CompletedProcess(cmd, ret, '', stderr_text)

    try:
        _exec(command)
    except subprocess.CalledProcessError:
        if encoder_name != 'libx264' and cpu_fallback_command is not None:
            _exec(cpu_fallback_command)
        else:
            raise


def _apply_platform_style(ffmpeg: str, source: str, dest: str, target_w: int, target_h: int, fit: str,
                          design: export_design.Design | None = None,
                          caption_file: Path | None = None,
                          pad_seconds: float = 0.0,
                          total_duration: float = 0.0,
                          on_progress: Callable[[float], None] | None = None) -> None:
    """Convert a finished video to a platform aspect ratio (single-pass with GPU auto-detect).

    Without a design: 'blur' fills the target frame with a blurred, scaled copy
    and centres the original on top (the TikTok/Shorts look); 'crop' centre-crops
    to fill. With a canvas design the frame is composed from the preview's own
    normalised values (background, scale, offset, rotation, flips) and the caption
    is burned onto the final frame, so the file matches what was on screen.
    """
    tpad_suffix = f',tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}' if pad_seconds > 0.05 else ''
    if design is not None:
        caption = escape_filter_path(caption_file) if caption_file else None
        extra_inputs: list[str] = []
        next_idx = 1
        logo_idx: int | None = None
        sponsor_idx: int | None = None
        if design.logo_enabled and design.logo_filename:
            logo_path = _resolve_overlay_file(design.logo_filename)
            if logo_path is not None:
                extra_inputs.extend(['-i', str(logo_path)])
                logo_idx = next_idx
                next_idx += 1
        if design.sponsor_enabled and design.sponsor_filename:
            sponsor_path = _resolve_overlay_file(design.sponsor_filename)
            if sponsor_path is not None:
                if design.sponsor_loop:
                    extra_inputs.extend(['-stream_loop', '-1'])
                extra_inputs.extend(['-i', str(sponsor_path)])
                sponsor_idx = next_idx
                next_idx += 1
        graph, label = export_design.frame_filter_graph(
            design, target_w, target_h, caption_file=caption,
            logo_input_idx=logo_idx, sponsor_input_idx=sponsor_idx,
        )
        if tpad_suffix:
            graph = f'{graph};{label}tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}[vpad]'
            label = '[vpad]'
        base_cmd = [ffmpeg, '-y', '-i', source, *extra_inputs, '-filter_complex', graph, '-map', label]
    elif fit == 'crop':
        vf = f'scale={target_w}:{target_h}:force_original_aspect_ratio=increase,crop={target_w}:{target_h},setsar=1{tpad_suffix}'
        base_cmd = [ffmpeg, '-y', '-i', source, '-vf', vf, '-map', '0:v:0']
    else:
        graph = (
            f'[0:v]split=2[bg][fg];'
            f'[bg]scale={target_w}:{target_h}:force_original_aspect_ratio=increase,'
            f'crop={target_w}:{target_h},boxblur=luma_radius=16:luma_power=2[bgd];'
            f'[fg]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease[fgs];'
            f'[bgd][fgs]overlay=(W-w)/2:(H-h)/2,setsar=1{tpad_suffix}[v]'
        )
        base_cmd = [ffmpeg, '-y', '-i', source, '-filter_complex', graph, '-map', '[v]']

    enc_name, enc_args = _detect_video_encoder(ffmpeg)
    tail = ['-map', '0:a?', '-c:a', 'copy', '-movflags', '+faststart', dest]
    command = [*base_cmd, *enc_args, *tail]
    cpu_fallback = [*base_cmd, *_CPU_VIDEO_ENCODER_ARGS, *tail] if enc_name != 'libx264' else None
    _run_ffmpeg_encode(
        command,
        encoder_name=enc_name,
        cpu_fallback_command=cpu_fallback,
        total_duration=total_duration,
        on_progress=on_progress,
    )


@app.post('/api/process/export')
async def process_export(payload: ProcessingRequest) -> dict[str, Any]:
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    segments = project.get('segments', [])
    if not segments:
        raise HTTPException(status_code=409, detail='Transcribe the imported video before exporting')
    if payload.burn_subtitles and not payload.include_subtitles:
        raise HTTPException(status_code=422, detail='Enable Subtitle sync before burning captions into the video')

    export_message = 'Preparing subtitles and dubbed video...' if payload.include_subtitles else 'Preparing dubbed video without subtitles...'
    await emit_progress(payload.project_id, 'Exporting', 88, export_message)
    update_project(payload.project_id, status='Exporting', progress=88)

    export_dir = DATA_ROOT / payload.project_id / 'export'
    export_dir.mkdir(parents=True, exist_ok=True)
    stems = project.get('stems') or {}
    separated = any(Path(str(path)).is_file() for path in stems.values())
    # A nonverbal layer analyzed without ASR evidence can contain the entire
    # original dialogue: rebuild it from the current transcript before mixing.
    # If the rebuild fails, skip the layer rather than leak the original voice.
    vocal_events_trusted = True
    if separated and _vocal_events_need_refresh(project):
        try:
            refreshed = await run_in_threadpool(
                _analyze_project_vocals, payload.project_id, project,
                list(project.get('segments') or []), False,
            )
            vocal_events_trusted = bool(refreshed) and bool(
                (project.get('vocal_analysis') or {}).get('has_asr')
            )
            if refreshed:
                persist_project(payload.project_id)
        except Exception:
            vocal_events_trusted = False
    all_audio_segments = project.get('audio_segments', [])
    audio_segments = list(all_audio_segments)
    provider_filtered = False
    if payload.tts_provider in ('edge', 'edge_warp', 'gemini', 'openai') and not payload.allow_tts_fallback:
        provider_filtered = True
        audio_segments = [
            item for item in audio_segments
            if str(item.get('voice') or '').startswith(f'{payload.tts_provider}:')
            or (':' not in str(item.get('voice') or '') and not str(item.get('voice') or '').lower().startswith('voxcpm'))
        ]
    if audio_segments:
        await emit_progress(payload.project_id, 'Exporting', 88, 'Fitting each dubbed line into the movie...')
        audio_segments = await run_in_threadpool(
            _resolve_speech_overlaps, audio_segments, _media_duration_seconds(project),
        )
        if provider_filtered:
            resolved_by_id = {str(item.get('id')): item for item in audio_segments}
            project['audio_segments'] = [
                resolved_by_id.get(str(item.get('id')), item) for item in all_audio_segments
            ]
        else:
            project['audio_segments'] = audio_segments
        persist_project(payload.project_id)
    # Skip any clip that cannot be read (for example a header-only file), so one bad line
    # does not fail the whole export. The skipped lines are reported, not silently dropped.
    ffprobe_for_export = find_media_tool('ffprobe')
    if ffprobe_for_export and audio_segments:
        readable = await run_in_threadpool(_filter_readable_audio, ffprobe_for_export, audio_segments)
        skipped = len(audio_segments) - len(readable)
        if skipped:
            await emit_progress(payload.project_id, 'Exporting', 88, f'Skipped {skipped} unreadable dubbed line(s); exporting the rest.')
        audio_segments = readable
    dub_by_id = {str(item.get('id')): item for item in audio_segments}

    export_segments = []
    vtt = None
    subtitle_url = None
    subtitle_path = None
    if payload.include_subtitles:
        export_segments = []
        for segment in segments:
            item = {**segment, 'text': segment.get('translation') or segment['text']}
            dub = dub_by_id.get(str(segment.get('id')))
            if dub:
                item['start'] = dub['start']
                item['end'] = dub['end']
            export_segments.append(item)
        vtt = chunk_engine.build_vtt(export_segments)
        subtitle_path = export_dir / 'dubbed-subtitles.vtt'
        subtitle_path.write_text(vtt, encoding='utf-8')
        project['subtitle_path'] = str(subtitle_path)
        subtitle_url = f'/api/projects/{payload.project_id}/export/subtitle'
        if payload.burn_subtitles:
            (export_dir / 'dubbed-subtitles.srt').write_text(build_srt(export_segments), encoding='utf-8')
    else:
        project['subtitle_path'] = None

    video_path = None
    parts_list: list[dict[str, Any]] = []
    export_destination_path: Path | None = None
    exported_files: list[str] = []
    media_path = project.get('media_path')
    if audio_segments and media_path:
        ffmpeg = find_media_tool('ffmpeg')
        ffprobe = find_media_tool('ffprobe')
        if not ffmpeg or not ffprobe:
            update_project(payload.project_id, status='Ready', progress=96)
            raise HTTPException(status_code=503, detail='FFmpeg and ffprobe must be installed and available on PATH')
        try:
            probe = await run_in_threadpool(
                subprocess.run,
                [ffprobe, '-v', 'error', '-show_entries', 'format=duration:stream=codec_type,width,height', '-of', 'json', media_path],
                check=True,
                capture_output=True,
                text=True,
            )
            probe_data = json.loads(probe.stdout)
            duration = float(probe_data['format']['duration'])
            has_original_audio = any(stream.get('codec_type') == 'audio' for stream in probe_data.get('streams', []))
            video_stream = next((stream for stream in probe_data.get('streams', []) if stream.get('width')), None)
            source_width = int(video_stream['width']) if video_stream else 0
            source_height = int(video_stream['height']) if video_stream else 0
            # Platform style: target frame size for the export (9:16 vertical,
            # 16:9 standard, 1:1 square). Skipped when the source already has
            # the target aspect (within 3%).
            design = export_design.normalize_design(payload.design)
            # The canvas owns the frame: when it is present its platform select is
            # the one the user sees, so it must be the one the file is made in.
            platform_target = {'vertical': (1080, 1920), 'standard': (1920, 1080),
                               'square': (1080, 1080)}.get(design.platform if design is not None else payload.platform_style)
            # Canvas design: the preview's normalised values. When a design is
            # present the export always renders the frame, so the caption lands
            # on the final frame instead of being baked into the source first.
            if design is not None and source_width and source_height:
                target_size = platform_target or ((source_width // 2) * 2, (source_height // 2) * 2)
            else:
                target_size = platform_target
            platform_skip = (
                not target_size
                or not source_width or not source_height
                or (
                    design is None
                    and abs(source_width / source_height - target_size[0] / target_size[1]) / (target_size[0] / target_size[1]) < 0.03
                )
            )
            caption_ass_path: Path | None = None
            want_ass_captions = bool(design is not None and payload.burn_subtitles and design.caption)
            want_brand_text = bool(design is not None and design.text_enabled and design.text_content.strip())
            if design is not None and target_size and (want_ass_captions or want_brand_text):
                caption_ass_path = export_dir / 'dubbed-subtitles.ass'
                caption_ass_path.write_text(
                    export_design.caption_ass(
                        export_segments, target_size[0], target_size[1], design,
                        include_captions=want_ass_captions,
                    ),
                    encoding='utf-8',
                )
            mode = payload.export_mode or 'single'
            chunks = [chunk for chunk in (project.get('chunks') or []) if Path(str(chunk.get('path') or '')).is_file()]
            want_combined = mode in ('single', 'both') or not chunks
            want_parts = mode in ('parts', 'both') and bool(chunks)
            async def mix_tracks(tracks: list[tuple[str, int]], output: Path) -> Path:
                """Pre-mix a bounded batch of dubbed lines into one track, each at its own delay.

                A long video can have thousands of lines; putting every input
                and every adelay into a single ffmpeg command overflows the
                Windows ~32k command-line limit (WinError 206). Staged mixing
                keeps each command short and scales to any number of segments.
                """
                group_filters = []
                labels = []
                for pos, (clip, delay_ms) in enumerate(tracks):
                    clip_path = Path(clip)
                    if not clip_path.is_file() or clip_path.stat().st_size == 0:
                        update_project(payload.project_id, status='Ready', progress=96)
                        raise HTTPException(
                            status_code=409,
                            detail=f'Missing or empty dubbed audio clip before export: {clip_path.name}',
                        )
                    group_filters.append(f'[{pos}:a]adelay={delay_ms}|{delay_ms}[v{pos}]')
                    labels.append(f'[v{pos}]')
                group_filters.append(
                    f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:normalize=0[out]"
                )
                group_command = [ffmpeg, '-y']
                for clip, _delay in tracks:
                    group_command.extend(['-i', clip])
                group_command.extend([
                    '-filter_complex', ';'.join(group_filters),
                    '-map', '[out]', '-c:a', 'pcm_s16le', str(output),
                ])
                await _run_tool(group_command)
                return output

            if want_combined:
                mix_dir = export_dir / 'mixgroups'
                mix_dir.mkdir(parents=True, exist_ok=True)
                for old in mix_dir.glob('group_*.wav'):
                    old.unlink()
                groups = [audio_segments[i:i + MIX_BATCH_CLIPS] for i in range(0, len(audio_segments), MIX_BATCH_CLIPS)]
                await emit_progress(
                    payload.project_id, 'Exporting', 89,
                    f'Mixing dubbed audio ({len(groups)} batch{"es" if len(groups) != 1 else ""})...',
                )
                mix_sem = asyncio.Semaphore(4)

                async def _mix_group(group_index: int, group: list[dict[str, Any]]) -> Path:
                    async with mix_sem:
                        return await mix_tracks(
                            [(audio['path'], max(0, round(float(audio['start']) * 1000))) for audio in group],
                            mix_dir / f'group_{group_index:03d}.wav',
                        )

                group_paths = list(await asyncio.gather(*(
                    _mix_group(idx, grp) for idx, grp in enumerate(groups)
                )))

                filter_parts = []
                command = [ffmpeg, '-y', '-i', media_path]
                next_input = 1
                # When the audio was separated, the original dialogue layer is
                # replaced by the dub and the "original audio" source is the
                # SFX/music bed with per-layer toggles. The 0% rule must not
                # drop the bed: the slider is the duck depth during dialogue.
                bed_layers: list[str] = []
                if payload.preserve_original_audio:
                    music_stem = str(stems.get('music') or '')
                    sfx_stem = str(stems.get('sfx') or stems.get('bed') or '')
                    if music_stem and Path(music_stem).is_file():
                        if payload.keep_music:
                            bed_layers.append(music_stem)
                        if sfx_stem and Path(sfx_stem).is_file() and payload.keep_sfx:
                            bed_layers.append(sfx_stem)
                    elif sfx_stem and Path(sfx_stem).is_file() and (payload.keep_music or payload.keep_sfx):
                        # 2-stem exact-complement bed (original - vocals).
                        bed_layers.append(sfx_stem)
                bed_active = len(bed_layers) > 0
                # Once separated, the raw media audio must never leak back into
                # the mix: the only original layers are the separated ones.
                original_present = bed_active if separated else has_original_audio
                use_original = (
                    payload.preserve_original_audio and original_present
                    and ((bed_active and payload.auto_duck) or payload.original_audio_volume > 0.001)
                )
                original_input = '[0:a:0]'
                if bed_active and use_original:
                    for layer in bed_layers:
                        command.extend(['-i', layer])
                    if len(bed_layers) == 1:
                        filter_parts.append(f'[{next_input}:a]anull[bedbus]')
                    else:
                        filter_parts.append(
                            f'[{next_input}:a][{next_input + 1}:a]'
                            'amix=inputs=2:duration=longest:normalize=0[bedbus]'
                        )
                    original_input = '[bedbus]'
                    next_input += len(bed_layers)
                # Preserved emotional vocalizations are an independent layer:
                # kept out of the dialogue-bed duck envelope entirely, at their
                # own user-set level and only when the project has one.
                nonverbal_path = _nonverbal_stem(project) if (separated and vocal_events_trusted) else None
                use_nonverbal = bool(
                    payload.keep_nonverbal and nonverbal_path
                    and payload.nonverbal_volume > 0.001
                )
                nonverbal_label: str | None = None
                if use_nonverbal and nonverbal_path:
                    command.extend(['-i', nonverbal_path])
                    raw_label = f'[{next_input}:a]'
                    next_input += 1
                    filter_parts.append(
                        f'{raw_label}volume={payload.nonverbal_volume:.3f}[nonverbal]'
                    )
                    nonverbal_label = '[nonverbal]'
                group_labels = []
                for group_index, group_path in enumerate(group_paths):
                    # Group tracks already carry absolute timing from their internal
                    # adelay chains, so they mix in at t=0 without extra delay.
                    command.extend(['-i', str(group_path)])
                    group_labels.append(f'[{next_input + group_index}:a]')
                group_input_offset = next_input
                next_input += len(group_paths)
                _append_dub_voice_bus(filter_parts, group_labels, payload.dub_voice_volume, 'voicesmix')
                max_audio_end = max((float(seg.get('end') or 0) for seg in audio_segments), default=duration)
                export_duration = max(duration, max_audio_end)
                pad_seconds = max(0.0, max_audio_end - duration)
                # 0% original audio = dub voice only: drop the original track
                # from the mix entirely instead of "ducking it to zero".
                use_ducking = (
                    use_original and payload.auto_duck
                    and payload.original_audio_volume < 0.999
                )
                use_sidechain_duck = use_ducking and payload.duck_mode == 'sidechain'
                duck_envelope: Path | None = None
                if use_ducking and not use_sidechain_duck:
                    duck_envelope = await run_in_threadpool(
                        _prepare_duck_envelope,
                        export_dir / 'duck-envelope.wav',
                        [*segments, *audio_segments],
                        export_duration,
                        payload.original_audio_volume,
                    )
                if use_sidechain_duck:
                    filter_parts.append('[voicesmix]asplit=2[voicesmix_out][voicesmix_sc]')
                    sc_ratio = max(2.0, min(10.0, 2.0 + (1.0 - payload.original_audio_volume) * 8.0))
                    filter_parts.append(
                        f'{original_input}[voicesmix_sc]'
                        f'sidechaincompress=threshold=0.03:ratio={sc_ratio:.2f}:attack=25:release=280:makeup=1[ducked]'
                    )
                    mix_labels = ['[voicesmix_out]']
                    if use_nonverbal and nonverbal_label:
                        mix_labels.append(nonverbal_label)
                    mix_labels.append('[ducked]')
                else:
                    mix_labels = ['[voicesmix]']
                    if use_nonverbal and nonverbal_label:
                        mix_labels.append(nonverbal_label)
                    if use_ducking and duck_envelope is not None:
                        # Movie feel: the bed plays at full level in gaps and is
                        # multiplied by a gain envelope that holds it at the chosen
                        # duck level across every original dialogue span [start, end].
                        envelope_index = group_input_offset + len(group_paths)
                        command.extend(['-i', str(duck_envelope)])
                        filter_parts.append(f'{original_input}[{envelope_index}:a]amultiply[ducked]')
                        mix_labels.append('[ducked]')
                    elif use_original:
                        const_level = 1.0 if payload.auto_duck else payload.original_audio_volume
                        filter_parts.append(f'{original_input}volume={const_level:.3f}[source]')
                        mix_labels.append('[source]')

                limiter_stage = 'alimiter=limit=0.92:attack=5:release=50,' if payload.audio_limiter else ''
                filter_parts.append(
                    f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,"
                    f'{limiter_stage}'
                    # Platform loudness: speech sits at -16 LUFS with true-peak headroom.
                    'loudnorm=I=-16:TP=-1.5:LRA=11,'
                    f'apad=whole_dur={export_duration:.3f}[dubbed]'
                )
                video_path = export_dir / 'dubbed-video.mp4'
                command.extend([
                    '-filter_complex', ';'.join(filter_parts),
                    '-map', '0:v:0', '-map', '[dubbed]',
                ])
                # Avoid double video encoding: when _apply_platform_style runs next,
                # stream-copy video in Pass 1 and apply tpad + design + captions in one pass.
                pass1_enc_name, pass1_enc_args = _detect_video_encoder(ffmpeg)
                if payload.burn_subtitles and caption_ass_path is None and (design is None or design.caption):
                    srt_path = escape_filter_path(export_dir / 'dubbed-subtitles.srt')
                    vf_parts = [f"subtitles='{srt_path}'"]
                    if pad_seconds > 0.05 and platform_skip:
                        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}")
                    command.extend(['-vf', ','.join(vf_parts), *pass1_enc_args])
                elif pad_seconds > 0.05 and platform_skip:
                    # Dub audio extends past original video: freeze final frame so video never ends before sound
                    command.extend(['-vf', f"tpad=stop_mode=clone:stop_duration={pad_seconds:.3f}", *pass1_enc_args])
                else:
                    command.extend(['-c:v', 'copy'])
                command.extend([
                    '-c:a', 'aac', '-b:a', '192k',
                    '-t', f'{export_duration:.3f}', '-movflags', '+faststart', str(video_path),
                ])
                try:
                    await _run_tool(command)
                except subprocess.CalledProcessError:
                    if pass1_enc_name != 'libx264' and pass1_enc_name in command:
                        idx = command.index('-c:v')
                        fallback_cmd = [*command[:idx], *_CPU_VIDEO_ENCODER_ARGS, *command[idx + len(pass1_enc_args):]]
                        await _run_tool(fallback_cmd)
                    else:
                        raise
                project['video_path'] = str(video_path)
                if not platform_skip:
                    styled = export_dir / 'styled-video.mp4'
                    loop = asyncio.get_running_loop()

                    def _on_style_progress(ratio: float) -> None:
                        pct = 90 + int(round(ratio * 5))
                        _emit_progress_from_thread(
                            loop,
                            payload.project_id, 'Exporting', pct,
                            f'Encoding video ({int(round(ratio * 100))}%)...',
                        )

                    await run_in_threadpool(
                        _apply_platform_style, ffmpeg, str(video_path), str(styled), target_size[0], target_size[1],
                        payload.platform_fit, design=design, caption_file=caption_ass_path,
                        pad_seconds=pad_seconds, total_duration=export_duration, on_progress=_on_style_progress,
                    )
                    video_path.unlink(missing_ok=True)
                    styled.replace(video_path)
                    await emit_progress(payload.project_id, 'Exporting', 95,
                                        f'Converted to {target_size[0]}×{target_size[1]} for the selected platform.')

            if want_parts:
                # One dubbed MP4 per chunk, reusing the keyframe-aligned chunk
                # files as video input (stream copy) and offsetting each part's
                # segments by the chunk start. Fast, and each part is standalone.
                parts_dir = export_dir / 'parts'
                parts_dir.mkdir(parents=True, exist_ok=True)
                for old in parts_dir.glob('part_*.mp4'):
                    old.unlink()
                # Pre-mixed batches for parts with more lines than one command can take.
                part_mix_dir = parts_dir / 'mix'
                part_mix_dir.mkdir(parents=True, exist_ok=True)
                for old in part_mix_dir.glob('*.wav'):
                    old.unlink()
                total_parts = len(chunks)
                part_timeline_end = max(
                    duration,
                    max((float(item.get('end') or 0) for item in audio_segments), default=0.0),
                    max((float(item.get('end') or 0) for item in segments), default=0.0),
                )
                part_duck_timeline = [*segments, *audio_segments]
                part_duck_envelope: Path | None = None
                part_duck_envelope_built = False
                for chunk_index, chunk in enumerate(chunks):
                    chunk_start = float(chunk.get('start') or 0)
                    chunk_duration = float(chunk.get('duration') or 0)
                    await emit_progress(
                        payload.project_id, 'Exporting',
                        88 + int(6 * chunk_index / total_parts),
                        f'Exporting part {chunk_index + 1} of {total_parts}...',
                    )
                    part_segments = [
                        audio for audio in audio_segments
                        if chunk_start - 1e-6 <= float(audio.get('start') or 0) < chunk_start + chunk_duration
                    ]
                    part_export_segments: list[dict[str, Any]] = []
                    if payload.burn_subtitles and export_segments:
                        chunk_end = chunk_start + chunk_duration
                        for seg in export_segments:
                            seg_start = float(seg.get('start') or 0)
                            seg_end = float(seg.get('end') or seg_start)
                            if seg_end <= chunk_start or seg_start >= chunk_end:
                                continue
                            rel_start = max(0.0, seg_start - chunk_start)
                            rel_end = min(chunk_duration, max(rel_start + 0.05, seg_end - chunk_start))
                            part_export_segments.append({**seg, 'start': round(rel_start, 3), 'end': round(rel_end, 3)})
                    part_path = parts_dir / f'part_{chunk_index + 1:03d}.mp4'
                    # Layered bed: SFX/ambience and music are independent toggles
                    # and are never dropped by the 0% rule — the slider is the
                    # duck depth during dialogue instead.
                    part_bed_layers: list[str] = []
                    if payload.preserve_original_audio:
                        music_stem = str(stems.get('music') or '')
                        sfx_stem = str(stems.get('sfx') or stems.get('bed') or '')
                        if music_stem and Path(music_stem).is_file():
                            if payload.keep_music:
                                part_bed_layers.append(music_stem)
                            if sfx_stem and Path(sfx_stem).is_file() and payload.keep_sfx:
                                part_bed_layers.append(sfx_stem)
                        elif sfx_stem and Path(sfx_stem).is_file() and (payload.keep_music or payload.keep_sfx):
                            part_bed_layers.append(sfx_stem)
                    part_bed_active = len(part_bed_layers) > 0
                    part_use_original = (
                        payload.preserve_original_audio
                        and (part_bed_active if separated else has_original_audio)
                        and ((part_bed_active and payload.auto_duck) or payload.original_audio_volume > 0.001)
                    )
                    part_use_ducking = (
                        part_use_original and payload.auto_duck
                        and payload.original_audio_volume < 0.999
                    )
                    nonverbal_stem_path = _nonverbal_stem(project) if (separated and vocal_events_trusted) else None
                    part_use_nonverbal = bool(
                        payload.keep_nonverbal and nonverbal_stem_path
                        and payload.nonverbal_volume > 0.001
                    )

                    if not part_segments and part_use_nonverbal:
                        # No dub lines here, but this part may still contain a
                        # scream/laugh/cry to preserve — mix the preserved vocal
                        # layer with the bed (if kept) and loudness-normalize.
                        part_command = [ffmpeg, '-y', '-i', str(chunk['path'])]
                        layer_index = 1
                        bed_labels: list[str] = []
                        part_filters: list[str] = []
                        if part_bed_active and part_use_original:
                            for layer in part_bed_layers:
                                part_command.extend([
                                    '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}',
                                    '-i', layer,
                                ])
                                bed_labels.append(f'[{layer_index}:a]')
                                layer_index += 1
                        part_command.extend([
                            '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}',
                            '-i', nonverbal_stem_path,
                        ])
                        nonverbal_label = f'[{layer_index}:a]'
                        layer_index += 1
                        mix_source_labels: list[str] = []
                        if bed_labels:
                            bed_gain = (
                                '' if (payload.auto_duck or payload.original_audio_volume > 0.999)
                                else f'volume={payload.original_audio_volume:.3f}'
                            )
                            if len(bed_labels) == 1:
                                tail = f'{bed_gain},' if bed_gain else ''
                                part_filters.append(f'{bed_labels[0]}{tail}anull[pbed]')
                            else:
                                tail = f',{bed_gain}' if bed_gain else ''
                                part_filters.append(
                                    f"{''.join(bed_labels)}amix=inputs={len(bed_labels)}:duration=longest:normalize=0{tail}[pbed]"
                                )
                            mix_source_labels.append('[pbed]')
                        part_filters.append(
                            f'{nonverbal_label}volume={payload.nonverbal_volume:.3f}[pvocal]'
                        )
                        mix_source_labels.append('[pvocal]')
                        part_filters.append(
                            f"{''.join(mix_source_labels)}amix=inputs={len(mix_source_labels)}:"
                            'duration=longest:normalize=0,loudnorm=I=-16:TP=-1.5:LRA=11[bed]'
                        )
                        part_command.extend([
                            '-filter_complex', ';'.join(part_filters),
                            '-map', '0:v:0', '-map', '[bed]',
                            '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                            '-t', f'{chunk_duration:.3f}', str(part_path),
                        ])
                        await _run_tool(part_command)
                    elif not part_segments:
                        # No dubbed speech in this part: still strip the original
                        # dialogue when the audio was separated — ship the chunk
                        # video with the bed layers (full volume when auto-duck is
                        # on since there is no speech to duck under, else at the
                        # constant slider level) or silent in dub-voice-only mode.
                        if part_bed_active:
                            part_command = [ffmpeg, '-y', '-i', str(chunk['path'])]
                            for layer_index, layer in enumerate(part_bed_layers):
                                part_command.extend([
                                    '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}', '-i', layer,
                                ])
                            if part_use_original:
                                bed_gain = (
                                    '' if (payload.auto_duck or payload.original_audio_volume > 0.999)
                                    else f'volume={payload.original_audio_volume:.3f},'
                                )
                                bed_sources = ''.join(
                                    f'[{layer_index + 1}:a]' for layer_index in range(len(part_bed_layers))
                                )
                                bed_graph = (
                                    f'{bed_sources}amix=inputs={len(part_bed_layers)}:duration=longest:normalize=0,'
                                    f'{bed_gain}loudnorm=I=-16:TP=-1.5:LRA=11[bed]'
                                    if len(part_bed_layers) > 1
                                    # Input 0 is the chunk video, so the first bed layer is input 1.
                                    else f'[1:a]{bed_gain}loudnorm=I=-16:TP=-1.5:LRA=11[bed]'
                                )
                                part_command.extend([
                                    '-filter_complex', bed_graph,
                                    '-map', '0:v:0', '-map', '[bed]',
                                    '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k',
                                    '-t', f'{chunk_duration:.3f}', str(part_path),
                                ])
                            else:
                                # Dub-voice-only mode: this part has no dub lines,
                                # so it ships with a silent audio track.
                                part_command.extend([
                                    '-map', '0:v:0', '-c:v', 'copy', '-an',
                                    '-t', f'{chunk_duration:.3f}', str(part_path),
                                ])
                        elif separated:
                            # Separated but both layers are off: strip the voice,
                            # ship the video with a silent audio track.
                            part_command = [
                                ffmpeg, '-y', '-i', str(chunk['path']), '-map', '0:v:0',
                                '-c:v', 'copy', '-an', '-t', f'{chunk_duration:.3f}', str(part_path),
                            ]
                        else:
                            part_command = [ffmpeg, '-y', '-i', str(chunk['path']), '-c', 'copy', str(part_path)]
                        await _run_tool(part_command)
                    else:
                        # The part's dubbed lines as tracks for the mix. Up to
                        # MIX_BATCH_CLIPS go straight into the command, each with its
                        # own delay. A long part has more: those are pre-mixed in
                        # batches first, exactly as the combined export does, so the
                        # command stays far below the Windows command-line limit
                        # however long the part is.
                        part_filters = []
                        part_command = [ffmpeg, '-y', '-i', str(chunk['path'])]
                        voice_labels = []
                        tracks: list[tuple[str, int | None]] = [
                            (audio['path'],
                             max(0, round((float(audio.get('start') or 0) - chunk_start) * 1000)))
                            for audio in part_segments
                        ]
                        if len(tracks) > MIX_BATCH_CLIPS:
                            premixed: list[tuple[str, int | None]] = []
                            for batch_index, offset in enumerate(range(0, len(tracks), MIX_BATCH_CLIPS)):
                                batch = tracks[offset:offset + MIX_BATCH_CLIPS]
                                premixed.append((str(await mix_tracks(
                                    batch, part_mix_dir / f'part_{chunk_index + 1:03d}_{batch_index:03d}.wav',
                                )), None))
                            tracks = premixed
                        for pos, (track, delay_ms) in enumerate(tracks):
                            part_command.extend(['-i', track])
                            if delay_ms is None:
                                # Pre-mixed: this track already has each line at its moment.
                                voice_labels.append(f'[{pos + 1}:a]')
                            else:
                                part_filters.append(f'[{pos + 1}:a]adelay={delay_ms}|{delay_ms}[v{pos}]')
                                voice_labels.append(f'[v{pos}]')
                        part_original_input = '[0:a:0]'
                        part_layer_input = len(tracks) + 1
                        if part_bed_active and part_use_original:
                            for layer_index, layer in enumerate(part_bed_layers):
                                part_command.extend([
                                    '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}', '-i', layer,
                                ])
                            first_bed = part_layer_input
                            part_layer_input += len(part_bed_layers)
                            if len(part_bed_layers) == 1:
                                part_filters.append(f'[{first_bed}:a]anull[pbedbus]')
                            else:
                                part_filters.append(
                                    f'[{first_bed}:a][{first_bed + 1}:a]amix=inputs=2:duration=longest:normalize=0[pbedbus]'
                                )
                            part_original_input = '[pbedbus]'
                        part_nonverbal_label: str | None = None
                        if part_use_nonverbal and nonverbal_stem_path:
                            part_command.extend([
                                '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}',
                                '-i', nonverbal_stem_path,
                            ])
                            part_filters.append(
                                f'[{part_layer_input}:a]volume={payload.nonverbal_volume:.3f}[pnonverbal]'
                            )
                            part_nonverbal_label = '[pnonverbal]'
                            part_layer_input += 1
                        _append_dub_voice_bus(part_filters, voice_labels, payload.dub_voice_volume, 'pvoicesmix')
                        part_use_sidechain = part_use_ducking and payload.duck_mode == 'sidechain'
                        if part_use_ducking and not part_use_sidechain and not part_duck_envelope_built:
                            part_duck_envelope_built = True
                            part_duck_envelope = await run_in_threadpool(
                                _prepare_duck_envelope,
                                export_dir / 'duck-envelope.wav',
                                part_duck_timeline,
                                part_timeline_end,
                                payload.original_audio_volume,
                            )
                        if part_use_sidechain:
                            part_filters.append('[pvoicesmix]asplit=2[pvoicesmix_out][pvoicesmix_sc]')
                            sc_ratio = max(2.0, min(10.0, 2.0 + (1.0 - payload.original_audio_volume) * 8.0))
                            part_filters.append(
                                f'{part_original_input}[pvoicesmix_sc]'
                                f'sidechaincompress=threshold=0.03:ratio={sc_ratio:.2f}:attack=25:release=280:makeup=1[pducked]'
                            )
                            mix_labels = ['[pvoicesmix_out]']
                            if part_nonverbal_label:
                                mix_labels.append(part_nonverbal_label)
                            mix_labels.append('[pducked]')
                        else:
                            mix_labels = ['[pvoicesmix]']
                            if part_nonverbal_label:
                                mix_labels.append(part_nonverbal_label)
                            if part_use_ducking and part_duck_envelope is not None:
                                # Same dialogue-span ducking as the combined export:
                                # this part's slice of the full-timeline gain envelope
                                # mutes/ducks the bed across every original speech span.
                                envelope_index = part_layer_input
                                part_command.extend([
                                    '-ss', f'{chunk_start:.3f}', '-t', f'{chunk_duration:.3f}',
                                    '-i', str(part_duck_envelope),
                                ])
                                part_filters.append(f'{part_original_input}[{envelope_index}:a]amultiply[pducked]')
                                mix_labels.append('[pducked]')
                            elif part_use_original:
                                const_level = 1.0 if payload.auto_duck else payload.original_audio_volume
                                part_filters.append(f'{part_original_input}volume={const_level:.3f}[osrc]')
                                mix_labels.append('[osrc]')
                        part_limiter = 'alimiter=limit=0.92:attack=5:release=50,' if payload.audio_limiter else ''
                        part_filters.append(
                            f"{''.join(mix_labels)}amix=inputs={len(mix_labels)}:duration=longest:normalize=0,"
                            f'{part_limiter}'
                            'loudnorm=I=-16:TP=-1.5:LRA=11,'
                            f'apad=whole_dur={chunk_duration:.3f}[dubbed]'
                        )
                        part_command.extend([
                            '-filter_complex', ';'.join(part_filters),
                            '-map', '0:v:0', '-map', '[dubbed]',
                        ])
                        part_srt_path: Path | None = None
                        if payload.burn_subtitles and platform_skip and part_export_segments and (design is None or design.caption):
                            part_srt_path = parts_dir / f'part_{chunk_index + 1:03d}.srt'
                            part_srt_path.write_text(build_srt(part_export_segments), encoding='utf-8')
                            part_command.extend([
                                '-vf', f"subtitles='{escape_filter_path(part_srt_path)}'",
                                '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '20',
                            ])
                        else:
                            part_command.extend(['-c:v', 'copy'])
                        part_command.extend([
                            '-c:a', 'aac', '-b:a', '192k',
                            '-t', f'{chunk_duration:.3f}', str(part_path),
                        ])
                        try:
                            await _run_tool(part_command)
                        finally:
                            if part_srt_path is not None:
                                part_srt_path.unlink(missing_ok=True)
                    if not platform_skip and part_path.is_file():
                        styled_part = part_path.with_name(f'styled-{part_path.name}')
                        part_ass_path: Path | None = None
                        part_want_caps = bool(design is not None and payload.burn_subtitles and design.caption and part_export_segments)
                        part_want_brand = bool(design is not None and design.text_enabled and design.text_content.strip())
                        if design is not None and target_size and (part_want_caps or part_want_brand):
                            part_ass_path = parts_dir / f'part_{chunk_index + 1:03d}.ass'
                            part_ass_path.write_text(
                                export_design.caption_ass(
                                    part_export_segments, target_size[0], target_size[1], design,
                                    include_captions=part_want_caps,
                                ),
                                encoding='utf-8',
                            )
                        try:
                            await run_in_threadpool(
                                _apply_platform_style, ffmpeg, str(part_path), str(styled_part), target_size[0], target_size[1],
                                payload.platform_fit, design=design, caption_file=part_ass_path,
                            )
                            styled_part.replace(part_path)
                        finally:
                            if part_ass_path is not None:
                                part_ass_path.unlink(missing_ok=True)
                    parts_list.append({'index': chunk_index + 1, 'name': part_path.name})
                project['parts_dir'] = str(parts_dir)
                persist_project(payload.project_id)

            # Write the finished files straight into a folder — the user's choice
            # or the Videos/DubVibe default. Never skip this: an export without
            # a visible destination is the same as a lost one. (The one exception:
            # the browser delivers the files itself when the user picked a folder
            # through the directory picker.)
            if payload.export_folder or payload.deliver_to_folder:
                if payload.export_folder:
                    try:
                        destination = _validate_export_folder(str(payload.export_folder))
                    except HTTPException:
                        update_project(payload.project_id, status='Ready', progress=96)
                        raise
                else:
                    destination = _default_export_folder(project)
                copies: list[tuple[Path, Path]] = []
                stem = _safe_folder_name(payload.output_name) if payload.output_name else ''
                video_filename = f'{stem}_dubbed.mp4' if stem else 'dubbed-video.mp4'
                vtt_filename = f'{stem}.vtt' if stem else 'dubbed-subtitles.vtt'
                srt_filename = f'{stem}.srt' if stem else 'dubbed-subtitles.srt'
                if video_path is not None:
                    copies.append((video_path, destination / video_filename))
                if want_parts:
                    for part_file in sorted((export_dir / 'parts').glob('part_*.mp4')):
                        part_out_name = f'{stem}_{part_file.name}' if stem else part_file.name
                        copies.append((part_file, destination / part_out_name))
                if payload.include_subtitles and project.get('subtitle_path'):
                    subtitle_file = Path(str(project['subtitle_path']))
                    if subtitle_file.is_file():
                        copies.append((subtitle_file, destination / vtt_filename))
                burned_srt = export_dir / 'dubbed-subtitles.srt'
                if payload.burn_subtitles and burned_srt.is_file():
                    copies.append((burned_srt, destination / srt_filename))
                try:
                    destination.mkdir(parents=True, exist_ok=True)
                    for source_file, target_file in copies:
                        # A finished film is gigabytes: copying it must not stall progress frames either.
                        await run_in_threadpool(shutil.copy2, source_file, target_file)
                except OSError as error:
                    # Name the folder, and say the film itself is finished: the
                    # encode took minutes and is not lost when only the copy fails.
                    update_project(payload.project_id, status='Ready', progress=96)
                    kept = f' The finished video is kept at {video_path}.' if video_path is not None else ''
                    raise HTTPException(
                        status_code=500,
                        detail=f'Video export failed: could not save into {destination}: {error}.{kept}',
                    ) from error
                exported_files.extend(target_file.name for _source_file, target_file in copies)
                export_destination_path = destination
                project['export_folder'] = str(destination)
                persist_project(payload.project_id)
        except (OSError, ValueError, subprocess.CalledProcessError) as error:
            update_project(payload.project_id, status='Ready', progress=96)
            detail = error.stderr[-1500:] if isinstance(error, subprocess.CalledProcessError) and error.stderr else str(error)
            raise HTTPException(status_code=500, detail=f'Video export failed: {detail}') from error

    final_message = 'Export package ready for review.'
    if parts_list and video_path is not None:
        final_message = f'Export ready: combined video plus {len(parts_list)} parts.'
    elif parts_list:
        final_message = f'Export ready: {len(parts_list)} parts.'
    if export_destination_path is not None:
        final_message += f' Saved to {export_destination_path}.'
    await emit_progress(payload.project_id, 'Exporting', 100, final_message)
    update_project(payload.project_id, status='Ready', progress=100)
    response_dict: dict[str, Any] = {
        'project_id': payload.project_id,
        'status': 'ok',
        'audio_segments': project.get('audio_segments', []),
        'export': {
            'format': 'vtt' if payload.include_subtitles else None,
            'payload': vtt,
            'segments': export_segments,
            'subtitle_url': subtitle_url,
            'video_url': f'/api/projects/{payload.project_id}/export/video' if video_path else None,
            'parts': parts_list,
            'folder': str(export_destination_path) if export_destination_path else None,
            'files': exported_files,
            'message': final_message,
        },
    }
    # Check for remaining overlaps
    overlap_warnings = []
    sorted_segs = sorted(project.get('audio_segments', []), key=lambda s: s['start'])
    for i in range(len(sorted_segs) - 1):
        a, b = sorted_segs[i], sorted_segs[i + 1]
        if b['start'] < a['end']:
            overlap_warnings.append(a['id'])
    if overlap_warnings:
        response_dict['overlap_warnings'] = overlap_warnings
    return response_dict


def _safe_folder_name(name: str) -> str:
    # Cut first and trim last. Cutting can leave a space or a dot at the end, and
    # Windows drops those from a folder's own name: the folder is then created
    # without it, and no file can be saved inside it (WinError 3, "path not found").
    cleaned = re.sub(r'[<>:"/\\|?*]+', '_', (name or '').strip())[:60].strip(' .')
    return cleaned or 'project'


def _default_export_folder(project: dict[str, Any]) -> Path:
    """Default export destination: Videos/DubVibe/<project name>."""
    videos_dir = Path.home() / 'Videos'
    base = videos_dir if videos_dir.is_dir() else Path.home()
    return base / 'DubVibe' / _safe_folder_name(str(project.get('name') or 'project'))


@app.get('/api/export/destination')
async def get_export_destination(project_id: str) -> dict[str, str]:
    """Default folder exports are written to: Videos/DubVibe/<project name>."""
    project = projects.get(project_id) or {}
    return {'folder': str(_default_export_folder(project))}


@app.get('/api/projects/{project_id}/export/parts/{index}')
async def download_export_part(project_id: str, index: int, request: Request):
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    parts_dir = project.get('parts_dir')
    part_path = Path(str(parts_dir)) / f'part_{index:03d}.mp4' if parts_dir else None
    if not part_path or not part_path.is_file():
        raise HTTPException(status_code=404, detail='Export part has not been generated')
    return _file_response_with_range(request, part_path, 'video/mp4', part_path.name)


@app.get('/api/projects/{project_id}/export/{kind}')
async def download_export(project_id: str, kind: str, request: Request):
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    if kind == 'subtitle':
        path = project.get('subtitle_path')
        media_type = 'text/vtt'
        filename = 'dubbed-subtitles.vtt'
    elif kind == 'video':
        path = project.get('video_path')
        media_type = 'video/mp4'
        filename = 'dubbed-video.mp4'
    else:
        raise HTTPException(status_code=404, detail='Export type not found')
    if not path or not Path(path).is_file():
        raise HTTPException(status_code=404, detail='Export file has not been generated')
    return _file_response_with_range(request, Path(path), media_type, filename)


@app.get('/api/projects/{project_id}/dub-audio/{index}')
async def get_project_dub_audio(project_id: str, index: int, request: Request):
    """Serve one synthesized dub segment (1-based index) for preview playback."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    audio_segments = project.get('audio_segments', [])
    if index < 1 or index > len(audio_segments):
        raise HTTPException(status_code=404, detail='Dub audio segment not found')
    audio_path = audio_segments[index - 1].get('path')
    if not audio_path or not Path(audio_path).is_file():
        raise HTTPException(status_code=404, detail='Dub audio has not been generated')
    media_type = 'audio/wav' if str(audio_path).lower().endswith('.wav') else 'audio/mpeg'
    return _file_response_with_range(request, Path(audio_path), media_type)


@app.get('/api/projects/{project_id}/stems/{stem_name}')
async def get_project_stem(project_id: str, stem_name: str, request: Request):
    """Stream one separated audio stem ('voices', 'music', 'sfx', 'nonverbal', or combined 'bed')."""
    if stem_name not in {'voices', 'music', 'sfx', 'nonverbal', 'bed'}:
        raise HTTPException(status_code=404, detail='Audio stem not found')
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    stems = project.get('stems') or {}
    if stem_name != 'bed':
        stem_path = Path(str(stems.get(stem_name) or ''))
        if not stem_path.is_file():
            raise HTTPException(status_code=404, detail='Audio stem has not been extracted yet')
        return _file_response_with_range(request, stem_path, 'audio/wav')

    music_path = Path(str(stems.get('music') or ''))
    sfx_path = Path(str(stems.get('sfx') or ''))
    sources = [path for path in (music_path, sfx_path) if path.is_file()]
    if not sources:
        raise HTTPException(status_code=404, detail='Audio stems have not been extracted yet')
    if len(sources) == 1:
        return _file_response_with_range(request, sources[0], 'audio/wav')

    bed_path = sources[0].parent / 'original-bed.wav'
    latest_source_mtime = max(path.stat().st_mtime for path in sources)
    if not bed_path.is_file() or bed_path.stat().st_mtime < latest_source_mtime:
        ffmpeg = find_media_tool('ffmpeg')
        if not ffmpeg:
            raise HTTPException(status_code=503, detail='FFmpeg must be installed to build the combined SFX/music preview')
        tmp_bed = bed_path.with_name('original-bed.tmp.wav')
        cmd = [
            ffmpeg, '-y', '-i', str(sources[0]), '-i', str(sources[1]),
            '-filter_complex', '[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[bed]',
            '-map', '[bed]', '-c:a', 'pcm_s16le', str(tmp_bed),
        ]
        try:
            await _run_tool(cmd)
            tmp_bed.replace(bed_path)
        except Exception as error:
            tmp_bed.unlink(missing_ok=True)
            raise HTTPException(status_code=500, detail=f'Could not build SFX/music preview: {error}') from error
    return _file_response_with_range(request, bed_path, 'audio/wav')


@app.get('/api/projects/{project_id}/vocal-events')
async def list_vocal_events(project_id: str) -> dict[str, Any]:
    """Detected non-speech vocalization candidates with keep/remove actions."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    events = project.get('vocal_events') or []
    return {
        'status': 'ok',
        'project_id': project_id,
        'events': events,
        'preserved': sum(1 for event in events if event.get('action') == 'keep'),
        'has_nonverbal': bool(_nonverbal_stem(project)),
    }


@app.post('/api/projects/{project_id}/vocal-events/{event_id}')
async def correct_vocal_event(project_id: str, event_id: str,
                              payload: VocalEventCorrection) -> dict[str, Any]:
    """Manual Keep/Remove override; re-renders the preserved vocal layer."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    voices = _dialogue_stem(project)
    if not voices:
        raise HTTPException(status_code=409, detail='Run audio separation before editing vocal events')
    events = [dict(event) for event in (project.get('vocal_events') or []) if isinstance(event, dict)]
    target = next((event for event in events if str(event.get('id')) == event_id), None)
    if target is None:
        raise HTTPException(status_code=404, detail='Vocal event not found')
    target['action'] = payload.action
    from backend.app import vocal_events

    stems_dir = DATA_ROOT / project_id / 'stems'
    out_path = stems_dir / 'original-nonverbal.wav'
    try:
        await run_in_threadpool(vocal_events.render_nonverbal_stem, voices, events, out_path)
    except Exception as error:  # noqa: BLE001
        raise HTTPException(status_code=500, detail=f'Could not rebuild the preserved vocal layer: {error}') from error
    project['vocal_events'] = events
    project.setdefault('stems', {})['nonverbal'] = str(out_path)
    (stems_dir / 'vocal-events.json').write_text(
        json.dumps(events, ensure_ascii=False, indent=2), encoding='utf-8',
    )
    persist_project(project_id)
    return {
        'status': 'ok',
        'project_id': project_id,
        'event': target,
        'events': events,
        'preserved': sum(1 for event in events if event.get('action') == 'keep'),
    }


@app.get('/api/projects/{project_id}/vocal-events/{event_id}/audio')
async def get_vocal_event_audio(project_id: str, event_id: str, request: Request):
    """Audition one detected vocal event (the raw separated vocal snippet)."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    events = project.get('vocal_events') or []
    if not any(str(event.get('id')) == event_id for event in events):
        raise HTTPException(status_code=404, detail='Vocal event not found')
    path = DATA_ROOT / project_id / 'stems' / 'vocal-events' / f'{event_id}.wav'
    if not path.is_file():
        voices = _dialogue_stem(project)
        if not voices:
            raise HTTPException(status_code=404, detail='Vocal event audio is not available')
        from backend.app import vocal_events

        await run_in_threadpool(
            vocal_events.write_event_previews, voices, events,
            DATA_ROOT / project_id / 'stems' / 'vocal-events',
        )
    if not path.is_file():
        raise HTTPException(status_code=404, detail='Vocal event audio is not available')
    return _file_response_with_range(request, path, 'audio/wav')


@app.post('/api/process/speaker')
async def process_speaker(payload: ProcessingRequest) -> dict[str, Any]:
    """Speaker diarization: label every segment with its speaker's voice."""
    project = projects.get(payload.project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    segments = project.get('segments', [])
    if not segments:
        raise HTTPException(status_code=409, detail='Transcribe the imported video before detecting speakers')
    if not speaker_diarization.is_available():
        raise HTTPException(
            status_code=503,
            detail='Speaker detection needs the Resemblyzer package (pip install resemblyzer), which is not installed in this environment.',
        )
    media_path = project.get('media_path')
    if not media_path or not Path(media_path).is_file():
        raise HTTPException(status_code=409, detail='Import a video before detecting speakers')
    ffmpeg = find_media_tool('ffmpeg')
    if not ffmpeg:
        raise HTTPException(status_code=503, detail='FFmpeg must be installed and available on PATH')

    await emit_progress(payload.project_id, 'Detecting speakers', 10,
                        'Analyzing voices to identify speakers'
                        + (' from the separated dialogue stem...' if _dialogue_stem(project) else '...'))
    update_project(payload.project_id, status='Processing')
    loop = asyncio.get_running_loop()

    def run_diarization() -> tuple[list[str], dict[str, dict[str, Any]]]:
        # Listen to the separated dialogue stem when the project has one: the
        # raw mix lets BGM into the embeddings, the pitch track and the gender
        # vote alike, which is how a scored scene misgenders its speaker.
        return speaker_diarization.assign_speakers(
            _dialogue_stem(project) or str(media_path), segments, ffmpeg,
            progress_cb=lambda percent: _emit_progress_from_thread(
                loop,
                payload.project_id, 'Detecting speakers',
                10 + int(80 * percent / 100),
                f'Analyzing voices: {percent}%...',
            ),
        )

    try:
        speakers, genders = await run_in_threadpool(run_diarization)
    except Exception as error:
        update_project(payload.project_id, status='Ready')
        raise HTTPException(status_code=500, detail=f'Speaker detection failed: {error}') from error

    for segment, speaker in zip(segments, speakers):
        segment['speaker'] = speaker
        detected_gender = (genders.get(speaker) or {}).get('gender')
        if detected_gender in ('Male', 'Female') and segment.get('gender') not in ('Male', 'Female'):
            segment['gender'] = detected_gender
    # Auto-create character profiles so every speaker can keep a persistent
    # voice, and assign a gender-appropriate Edge voice for the target
    # language. A voice the user picked manually is never overwritten.
    characters = project.get('characters') or {}
    target_language = str(payload.target_language or 'Khmer')
    assigned: list[str] = []
    for speaker in speakers:
        profile = characters.setdefault(speaker, {})
        info = genders.get(speaker) or {}
        if info.get('gender'):
            profile['gender'] = info['gender']
        current_voice = str(profile.get('voice') or '').strip()
        if not current_voice or current_voice == 'Default voice':
            neural = edge_gender_voice(target_language, info.get('gender') or '')
            if neural:
                profile['voice'] = neural
                if profile.get('provider') in (None, '', 'auto'):
                    profile['provider'] = 'edge'
                assigned.append(f'{speaker} → {neural}')
    project['characters'] = characters
    persist_project(payload.project_id)

    found = sorted(set(speakers))
    gender_bits = [f"{name} ({genders[name]['gender'].lower()})" if genders.get(name, {}).get('gender') else name
                   for name in found]
    final_message = f"Detected {len(found)} speakers: {', '.join(gender_bits)}."
    if assigned:
        final_message += f" Voices assigned: {', '.join(assigned)}."
    await emit_progress(payload.project_id, 'Detecting speakers', 100, final_message)
    update_project(payload.project_id, status='Ready')
    return {'project_id': payload.project_id, 'status': 'ok', 'speakers': found,
            'genders': {name: (genders.get(name) or {}).get('gender') for name in found},
            'message': final_message}


DUB_SPEECH_GAP = 0.08
# Bounded speed-up applied to a dub line that is longer than the room before
# the next cue. Speech is never cut or trimmed — a line that cannot fit even
# at this tempo pushes the next line (and the last line is clamped to the
# movie's end) instead of overlapping.
_MAX_DUB_TEMPO = 1.35


def _is_readable_audio(ffprobe: str, path: str) -> bool:
    """True only when ffprobe reads a clip that has audio in it.

    A silence trim can leave a header-only MP3 (about 226 bytes, no audio frames) that is
    not zero bytes, so a size check alone misses it and the export later fails on that file.
    """
    try:
        return _probe_audio_duration(ffprobe, path) > 0.0
    except (subprocess.CalledProcessError, ValueError, OSError):
        return False



def _engines_used(audio_segments: list[dict[str, Any]]) -> str:
    """The engine that produced the dub clips, read from each clip's recorded voice."""
    engines = sorted({str(item.get('voice') or '').split(':', 1)[0] for item in audio_segments if item.get('voice')} - {''})
    if not engines:
        return 'none'
    return engines[0] if len(engines) == 1 else 'mixed: ' + ', '.join(engines)


def _probe_audio_duration(ffprobe: str, path: str) -> float:
    result = subprocess.run(
        [ffprobe, '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', path],
        check=True, capture_output=True, text=True,
    )
    return float(result.stdout.strip() or '0')


def _clip_duration(ffprobe: str, seg: dict[str, Any]) -> float:
    """Length of a dub clip, probing the file only when it changed since the last look.

    Every clip is measured when the lines are fitted and again at export, and it
    does not change in between. The last measurement is kept on the entry together
    with the file size and time it was taken at, so a clip that was replaced is
    always measured again, and a 2-hour film does not start thousands of ffprobe
    processes per export just to relearn its clip lengths.
    """
    path = str(seg.get('path') or '')
    try:
        stat = os.stat(path)
    except OSError:
        return 0.0
    known = seg.get('probe')
    if (isinstance(known, dict) and known.get('path') == path
            and known.get('size') == stat.st_size and known.get('modified') == stat.st_mtime):
        return float(known.get('seconds') or 0.0)
    try:
        seconds = _probe_audio_duration(ffprobe, path)
    except Exception:  # noqa: BLE001 - a clip that cannot be read keeps the length of its cue
        return max(0.0, float(seg.get('end') or 0) - float(seg.get('start') or 0))
    seg['probe'] = {'path': path, 'size': stat.st_size, 'modified': stat.st_mtime, 'seconds': seconds}
    return seconds


def _fit_audio_speed(path: str, speed: float) -> str | None:
    """Speed a dub clip up with ffmpeg atempo; returns the fitted file path.

    Idempotent per (source clip, speed) — repeated exports reuse the file.
    """
    try:
        ffmpeg = find_media_tool('ffmpeg')
        if not ffmpeg or speed <= 1.0 or speed > 2.0:
            return None
        source = Path(path)
        fitted_dir = source.parent / 'fitted'
        fitted_dir.mkdir(parents=True, exist_ok=True)
        target = fitted_dir / f'{source.stem}_{int(round(speed * 100)):03d}{source.suffix}'
        if not (target.is_file() and target.stat().st_size > 0):
            subprocess.run(
                [ffmpeg, '-y', '-i', path, '-filter:a', f'atempo={speed:.4f}',
                 '-c:a', 'libmp3lame', '-q:a', '4', str(target)],
                check=True, capture_output=True, text=True,
            )
        return str(target)
    except Exception:  # noqa: BLE001 - an unfittable clip just plays at its own pace
        return None


def _media_duration_seconds(project: dict[str, Any]) -> float | None:
    """The movie's length in seconds.

    `duration_seconds` is the exact figure recorded when the video was imported
    or cut. A project saved before that only has the display string: 'HH:MM:SS',
    or 'HH:MM:SS.mmm' when the fraction was kept. The fraction is read, not
    dropped — a second chopped off the end pulled the last lines of a film
    forward and flagged a line that ends inside the final second as past the end.
    """
    recorded = project.get('duration_seconds')
    if isinstance(recorded, (int, float)) and not isinstance(recorded, bool) and recorded > 0:
        return float(recorded)
    parts = str(project.get('duration') or '').split(':')
    if len(parts) != 3:
        return None
    try:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), float(parts[2])
    except ValueError:
        return None
    if min(hours, minutes, seconds) < 0 or not all(math.isfinite(value) for value in (hours, minutes, seconds)):
        return None
    return hours * 3600 + minutes * 60 + seconds


def _preferred_start(seg: dict[str, Any]) -> float:
    if seg.get('source_start') is not None:
        return float(seg['source_start'])
    return float(seg.get('start') or 0)


def _strip_clip_silence(ffmpeg: str, ffprobe: str, path: str) -> str:
    """Trim the silence padding from a dub clip, keeping the end of the last word.

    The rule is tts_service.SILENCE_TRIM_FILTER — the one every clip is trimmed
    with as it is spoken — so a clip trimmed here ends exactly as they do. The
    result is kept beside the clip and reused, under a name that carries the
    trimming rule: a file made by an older rule is never handed out again.

    Returns the path to the trimmed audio file, or the clip's own path when it
    could not be trimmed.
    """
    try:
        source = Path(path)
        if not source.is_file():
            return path
        clean_dir = source.parent / 'clean'
        clean_dir.mkdir(parents=True, exist_ok=True)
        target = clean_dir / f'{source.stem}.trim{tts_service.TRIM_VERSION}{source.suffix}'
        if not (target.is_file() and target.stat().st_size > 0):
            codec_args = ['-c:a', 'pcm_s16le'] if source.suffix.lower() == '.wav' else ['-c:a', 'libmp3lame', '-q:a', '4']
            cmd = [
                ffmpeg, '-y', '-i', str(source),
                '-af', tts_service.SILENCE_TRIM_FILTER,
                *codec_args, str(target),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode != 0 or not target.is_file() or target.stat().st_size == 0:
                return path
            # A fully-silent clip trims to a header-only file that is not zero bytes; keep the original.
            if not _is_readable_audio(ffprobe, str(target)):
                target.unlink(missing_ok=True)
                return path
        return str(target)
    except Exception:
        return path


def _resolve_speech_overlaps(audio_segments: list[dict[str, Any]],
                             video_duration: float | None = None) -> list[dict[str, Any]]:
    """Fit every dubbed line into the movie: in full, in sync, not overlapping.

    Trims dead TTS silence padding, then fits each line into the room before
    the next cue (or video duration) using dynamic tempo (up to _MAX_DUB_TEMPO)
    so dub audio stays aligned and never outgrows the video duration.
    """
    ffprobe = find_media_tool('ffprobe')
    ffmpeg = find_media_tool('ffmpeg')
    if not ffprobe or not audio_segments:
        return audio_segments

    # First pass: strip dead silence padding from each clip if ffmpeg is available.
    # A clip marked trimmed has had that done already — every line this app speaks
    # is trimmed as it is made — so it is left alone: a second trim finds nothing
    # and only re-encodes the audio again.
    if ffmpeg:
        for seg in audio_segments:
            if seg.get('trimmed'):
                continue
            path = str(seg.get('path') or '')
            if path and Path(path).is_file():
                cleaned = _strip_clip_silence(ffmpeg, ffprobe, path)
                if cleaned != path:
                    if not seg.get('source_path'):
                        seg['source_path'] = path
                    seg['path'] = cleaned
                    seg['trimmed'] = True

    indexed = list(enumerate(audio_segments))
    indexed.sort(key=lambda item: (_preferred_start(item[1]), item[0]))
    cues = [_preferred_start(seg) for _i, seg in indexed]
    next_bounds = cues[1:] + [video_duration if video_duration else float('inf')]

    # Pre-probe all cleaned clip durations
    durations: list[float] = []
    for _original_index, seg in indexed:
        path = str(seg.get('path') or '')
        durations.append(_clip_duration(ffprobe, seg) if path and Path(path).is_file() else 0.0)

    cursor = 0.0
    for position, (_original_index, seg) in enumerate(indexed):
        path = str(seg.get('path') or '')
        if not path or not Path(path).is_file():
            continue
        preferred = _preferred_start(seg)
        seg['source_start'] = preferred
        start = max(preferred, cursor)
        duration = durations[position]

        slot = next_bounds[position] - start - DUB_SPEECH_GAP
        speed = 1.0
        room = next_bounds[position] - start
        # A line already fitted to its cue when it was spoken, and filling that
        # cue, is left exactly as it is: a second time-compression would only
        # carve the pause out of its last words and encode the audio again.
        left_as_spoken = bool(seg.get('fit')) and room > 0 and duration <= room * segment_tts.MIN_FIT_RATIO
        if not left_as_spoken:
            if slot > 0 and duration > slot:
                speed = min(duration / slot, _MAX_DUB_TEMPO)
            elif slot <= 0:
                speed = _MAX_DUB_TEMPO

        # If video_duration is set, ensure remaining lines do not overflow the video duration
        if video_duration and video_duration > start:
            rem_time = max(0.1, video_duration - start)
            rem_needed = sum(durations[position:]) + (len(indexed) - 1 - position) * DUB_SPEECH_GAP
            if rem_needed > rem_time:
                speed = max(speed, min(rem_needed / rem_time, _MAX_DUB_TEMPO))

        if speed > 1.02:
            fitted = _fit_audio_speed(path, speed)
            if fitted:
                if not seg.get('source_path'):
                    seg['source_path'] = path
                seg['path'] = fitted
                seg['speed'] = round(speed, 3)
                duration = duration / speed

        start = max(preferred, cursor)
        if position == len(indexed) - 1 and video_duration:
            # The final line ends the soundtrack: keep it inside the movie
            # unless that would collide with the line before it.
            latest_fit = max(0.0, video_duration - duration)
            if start > latest_fit:
                start = max(cursor, latest_fit)

        seg['start'] = round(start, 3)
        seg['end'] = round(start + max(duration, 0.05), 3)
        # The pause before the next line is forced only when this clip left room
        # for it. A clip left as spoken fills its cue, so the next line simply
        # starts at its own cue, as it did when the pause was carved out; pushing
        # it back instead would add up over a run of back-to-back lines and leave
        # the dub behind the film.
        left_as_spoken = left_as_spoken and speed <= 1.02
        cursor = float(seg['end']) + (0.0 if left_as_spoken else DUB_SPEECH_GAP)

    return audio_segments


@app.post('/api/projects/{project_id}/fix-overlaps')
async def fix_overlaps(project_id: str) -> dict[str, Any]:
    """Detect TTS speech overlaps and compute proposals to fix them."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ffprobe = find_media_tool('ffprobe')
    if not ffprobe:
        raise HTTPException(status_code=503, detail='ffprobe must be installed and on PATH')

    audio_segs = sorted(project.get('audio_segments', []), key=lambda s: float(s.get('start') or 0))
    proposals: list[dict[str, Any]] = []

    for i, seg in enumerate(audio_segs):
        seg_start = float(seg.get('start') or 0)
        seg_end   = float(seg.get('end')   or 0)
        slot_dur  = seg_end - seg_start
        if slot_dur <= 0:
            continue

        audio_path = seg.get('path') or ''
        if not audio_path or not Path(audio_path).is_file():
            continue
        try:
            actual_dur = await run_in_threadpool(_probe_audio_duration, ffprobe, audio_path)
        except Exception:
            continue

        next_seg = audio_segs[i + 1] if i + 1 < len(audio_segs) else None
        overlap_with_next = next_seg is not None and float(next_seg.get('start') or 0) < seg_end
        audio_overflows   = actual_dur > slot_dur + 0.05

        if not overlap_with_next and not audio_overflows:
            continue

        # a) Speed adjust: audio overflow <= 30 % of slot
        if actual_dur > slot_dur and actual_dur <= slot_dur * 1.30:
            new_speed = round(min(1.5, max(0.75, actual_dur / slot_dur)), 4)
            temp_path = str(Path(audio_path).parent / f'fix_temp_{seg["id"]}.mp3')
            segments_list = project.get('segments', [])
            transcript_seg = next(
                (s for s in segments_list if str(s.get('id')) == str(seg.get('id'))), None
            )
            text = seg.get('text') or (transcript_seg.get('translation') if transcript_seg else '') or ''
            char_name = str(seg.get('character') or seg.get('voice') or 'Speaker 1')
            project_characters = project.get('characters') or {}
            profile = project_characters.get(char_name) or {}
            try:
                await run_in_threadpool(
                    tts_service.synthesize_line,
                    text, temp_path,
                    provider_pref=segment_tts.engine_of_clip(seg),
                    language_name=project.get('target_language', 'Khmer'),
                    lang_code=_resolve_lang_code(project.get('target_language', 'Khmer')),
                    voice_pref=profile.get('voice') or seg.get('voice'),
                    model_pref=None,
                    speed=new_speed,
                    emotion='Neutral',
                    intensity=70,
                    character_profile=profile,
                    analysis={'emotion': 'Neutral', 'intensity': 70,
                              'style': 'Natural', 'pacing': 'Natural',
                              'pause_before': False, 'analyzer': 'none'},
                )
                # A header-only re-synthesis reads as zero length and would pass the fit test,
                # then overwrite a good clip when applied. Require readable audio first.
                if not _is_readable_audio(ffprobe, temp_path):
                    raise RuntimeError('re-synthesis produced no readable audio')
                new_dur = await run_in_threadpool(_probe_audio_duration, ffprobe, temp_path)
                if new_dur <= slot_dur + 0.05:
                    proposals.append({
                        'segment_id': seg['id'],
                        'type': 'speed_adjust',
                        'old_start': seg_start,
                        'old_end': seg_end,
                        'old_speed': 1.0,
                        'new_start': seg_start,
                        'new_end': seg_end,
                        'new_speed': new_speed,
                        'new_audio_path': temp_path,
                        'description': f'Re-synthesize at {new_speed}x speed to fit {slot_dur:.2f}s slot',
                    })
                    continue
            except Exception:
                pass  # fall through to silence_absorb

        # b) Silence absorption: next segment has a gap >= 0.3 s
        if next_seg is not None:
            next_start = float(next_seg.get('start') or 0)
            gap = next_start - seg_end
            if gap >= 0.3:
                shift = min(gap, actual_dur - slot_dur)
                shift = max(0.0, shift)
                proposals.append({
                    'segment_id': next_seg['id'],
                    'type': 'silence_absorb',
                    'old_start': next_start,
                    'old_end': float(next_seg.get('end') or 0),
                    'old_speed': 1.0,
                    'new_start': round(next_start - shift, 3),
                    'new_end': float(next_seg.get('end') or 0),
                    'new_speed': 1.0,
                    'new_audio_path': None,
                    'description': f'Shift segment {next_seg["id"]} earlier by {shift:.2f}s to absorb overflow',
                })
                continue

        # c) Last resort: flag for re-translation
        proposals.append({
            'segment_id': seg['id'],
            'type': 'needs_retranslation',
            'old_start': seg_start,
            'old_end': seg_end,
            'old_speed': 1.0,
            'new_start': seg_start,
            'new_end': seg_end,
            'new_speed': 1.0,
            'new_audio_path': None,
            'description': f'Audio ({actual_dur:.2f}s) too long for slot ({slot_dur:.2f}s); shorten translation',
        })

    return {'overlaps_found': len(proposals), 'proposals': proposals}


def _inside_project_dir(project_id: str, candidate: str | None) -> bool:
    """True only when `candidate` resolves to a path inside this project's data folder."""
    if not candidate:
        return False
    try:
        base = (DATA_ROOT / project_id).resolve()
        target = Path(str(candidate)).resolve()
    except (OSError, ValueError):
        return False
    return target == base or base in target.parents


def _overlap_backup_dir(project_id: str) -> Path:
    return DATA_ROOT / project_id / 'overlap-backup'


def _snapshot_dub_audio(project_id: str, project: dict[str, Any]) -> int:
    """Copy the current dub clips and their timing so the next fix can be undone.

    Applying a speed fix overwrites a clip in place, so the original bytes are gone
    unless they are saved first. The snapshot stores every entry's original timing
    plus a copy of its audio file; the number of copied clips is returned.
    """
    backup_dir = _overlap_backup_dir(project_id)
    shutil.rmtree(backup_dir, ignore_errors=True)
    backup_dir.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []
    copied = 0
    for index, audio in enumerate(project.get('audio_segments', [])):
        entry = dict(audio)
        path = str(entry.get('path') or '')
        if path and _inside_project_dir(project_id, path) and Path(path).is_file():
            target = backup_dir / f'{index:04d}{Path(path).suffix}'
            shutil.copy2(path, target)
            entry['path'] = str(target)
            entry['restore_to'] = path
            copied += 1
        entries.append(entry)
    (backup_dir / 'audio_segments.json').write_text(
        json.dumps(entries, ensure_ascii=False), encoding='utf-8',
    )
    return copied


@app.post('/api/projects/{project_id}/fix-overlaps/apply')
async def apply_fix_overlaps(project_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """Apply approved overlap fix proposals to the project's audio segments."""
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    ffprobe = find_media_tool('ffprobe')
    raw_proposals = payload.get('proposals')
    if raw_proposals is not None and not isinstance(raw_proposals, list):
        raise HTTPException(status_code=400, detail='proposals must be a list')
    proposals: list[dict[str, Any]] = [p for p in (raw_proposals or []) if isinstance(p, dict)]
    audio_segs = project.get('audio_segments', [])
    seg_by_id = {str(s.get('id')): s for s in audio_segs}

    # Snapshot before touching any file, so Undo can restore the previous mix.
    actionable = any(proposal.get('type') in ('speed_adjust', 'silence_absorb') for proposal in proposals)
    if actionable:
        await run_in_threadpool(_snapshot_dub_audio, project_id, project)
    else:
        # Nothing will change: drop an older snapshot so Undo cannot revert a
        # different fix than the one the user just made.
        shutil.rmtree(_overlap_backup_dir(project_id), ignore_errors=True)

    applied = 0
    for proposal in proposals:
        p_type = proposal.get('type')
        seg_id = str(proposal.get('segment_id') or '')
        seg = seg_by_id.get(seg_id)
        if seg is None:
            continue

        if p_type == 'speed_adjust':
            new_path = proposal.get('new_audio_path', '')
            real_path = seg.get('path', '')
            # The client supplies these paths, so only move files that live inside this
            # project's own folder. Anything else would let a request overwrite arbitrary files.
            if not (_inside_project_dir(project_id, new_path) and _inside_project_dir(project_id, real_path)):
                continue
            if new_path and Path(new_path).is_file() and real_path:
                shutil.move(new_path, real_path)
                if ffprobe:
                    try:
                        new_dur = await run_in_threadpool(_probe_audio_duration, ffprobe, real_path)
                        seg['end'] = round(float(seg.get('start') or 0) + new_dur, 3)
                    except Exception:
                        pass
                applied += 1

        elif p_type == 'silence_absorb':
            new_start = proposal.get('new_start')
            if new_start is not None:
                try:
                    parsed_start = round(float(new_start), 3)
                except (TypeError, ValueError) as error:
                    raise HTTPException(status_code=400, detail=f'Invalid new_start value: {error}') from error
                seg['start'] = max(0.0, parsed_start)
                applied += 1

        # 'needs_retranslation': skip — no automatic action.

    persist_project(project_id)
    return {
        'status': 'ok',
        'applied': applied,
        'can_undo': (_overlap_backup_dir(project_id) / 'audio_segments.json').is_file(),
        'audio_segments': project.get('audio_segments', []),
    }


@app.post('/api/projects/{project_id}/fix-overlaps/undo')
async def undo_fix_overlaps(project_id: str) -> dict[str, Any]:
    """Restore the dub clips and timings saved by the last overlap fix.

    The backup is consumed by the undo so it cannot be replayed over newer edits.
    """
    project = projects.get(project_id)
    if project is None:
        raise HTTPException(status_code=404, detail='Project not found')
    backup_dir = _overlap_backup_dir(project_id)
    snapshot_file = backup_dir / 'audio_segments.json'
    if not snapshot_file.is_file():
        raise HTTPException(status_code=409, detail='There is no overlap fix to undo')
    try:
        entries = json.loads(snapshot_file.read_text(encoding='utf-8'))
    except (OSError, ValueError) as error:
        raise HTTPException(status_code=409, detail=f'The undo snapshot is unreadable: {error}') from error

    restored: list[dict[str, Any]] = []
    for entry in entries:
        entry = dict(entry)
        backup_path = str(entry.get('path') or '')
        restore_to = str(entry.pop('restore_to', '') or '')
        if restore_to and backup_path and Path(backup_path).is_file() and _inside_project_dir(project_id, restore_to):
            Path(restore_to).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(backup_path, restore_to)
            entry['path'] = restore_to
        restored.append(entry)

    project['audio_segments'] = restored
    persist_project(project_id)
    shutil.rmtree(backup_dir, ignore_errors=True)
    return {'status': 'ok', 'audio_segments': restored}



@app.websocket('/ws')
async def websocket_status(websocket: WebSocket) -> None:
    global _LIVE_LOOP
    await websocket.accept()
    # The event bus lives in worker threads; the live socket is where its loop is
    # known for sure (no startup hook, no deprecated on_event).
    _LIVE_LOOP = asyncio.get_running_loop()
    api_events.set_publisher(_publish_api_event)
    active_connections.append(websocket)
    try:
        while True:
            await websocket.receive_text()
    except WebSocketDisconnect:
        pass
    finally:
        if websocket in active_connections:
            active_connections.remove(websocket)


# --- Built frontend (optional) ------------------------------------------------
# `npm run build` writes frontend/dist. Serving it from here means the whole app
# can be opened with one process and a browser (http://127.0.0.1:8001) — no Vite
# dev server, no desktop window. The mount is registered last so it can never
# shadow an API route.
_FRONTEND_DIST = get_app_root() / 'frontend' / 'dist'
if (_FRONTEND_DIST / 'index.html').is_file():
    from fastapi.staticfiles import StaticFiles

    app.mount('/', StaticFiles(directory=str(_FRONTEND_DIST), html=True), name='ui')
