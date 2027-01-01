"""Chrome VPN bridge for Edge TTS.

A local WebSocket hub (default ``ws://127.0.0.1:20199``) plus a bundled Chrome
MV3 extension. The extension connects to the hub from a dedicated Chrome
profile (for example one with Urban VPN installed) and runs the Edge TTS
WebSocket *inside the browser*, so the request leaves through whatever network
path that Chrome profile uses.

The heavy lifting mirrors the approach used by dedicated Edge-TTS bridge tools:
  * the Python side builds the Edge TTS request (URL with ``Sec-MS-GEC`` token,
    ``speech.config`` frame and SSML) and sends it as JSON ``tts_req``;
  * the extension opens the WebSocket to ``speech.platform.bing.com``, collects
    binary audio frames and returns base64 audio in ``tts_res``;
  * the hub picks the least-loaded worker (optional region preference) with a
    round-robin tiebreak, tracks in-flight work and geo metadata per worker.

This module has no import-time side effects and never binds a socket until
``ChromeBridgeServer.start()`` is called.
"""
from __future__ import annotations

import asyncio
import base64
import importlib
import json
import logging
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import uuid
import webbrowser
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape as xml_escape

from .providers import get_storage_dir

logger = logging.getLogger(__name__)

BRIDGE_HOST = '127.0.0.1'
BRIDGE_PORT = 20199
BRIDGE_FALLBACK_PORTS = tuple(range(BRIDGE_PORT + 1, BRIDGE_PORT + 11))
BRIDGE_SPEC = 'bridge://chrome'
BRIDGE_LABEL = 'chrome-bridge'
BRIDGE_TIMEOUT_SECONDS = 24.0
# Slightly longer than the extension's own 20s WebSocket timeout so a slow
# request gets the worker's descriptive error instead of a generic hub timeout.
BRIDGE_EXTENSION_VERSION = '1.0.0'
EXTENSION_SOURCE_DIR = Path(__file__).resolve().parent / 'chrome_bridge_extension'

TRACE_URL = 'https://www.cloudflare.com/cdn-cgi/trace'
URBAN_VPN_WEBSTORE_URL = (
    'https://chromewebstore.google.com/detail/urban-vpn/'
    'eppiocemhmnlbhjplcgkofciiegomcon'
)
URBAN_VPN_EXTENSION_ID = 'eppiocemhmnlbhjplcgkofciiegomcon'

BRIDGE_VERSION = '2-143.0.3650.75'
TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4'
WSS_BASE = (
    'wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1'
    f'?TrustedClientToken={TRUSTED_CLIENT_TOKEN}'
)
EDGE_TTS_USER_AGENT = (
    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
    '(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0'
)
SPEECH_CONFIG_FRAME = (
    'X-Timestamp:{timestamp}\r\n'
    'Content-Type:application/json; charset=utf-8\r\n'
    'Path:speech.config\r\n\r\n'
    '{"context":{"synthesis":{"audio":{"metadataoptions":'
    '{"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"false"},'
    '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
)


class ChromeBridgeError(ConnectionError):
    """A request through the Chrome bridge failed or timed out."""


class ChromeBridgeUnavailableError(ChromeBridgeError):
    """No bridge server / Chrome worker is available to take the request."""


# --------------------------------------------------------------------------- #
# settings / paths
# --------------------------------------------------------------------------- #
def bridge_port() -> int:
    raw = os.environ.get('EDGE_WARP_BRIDGE_PORT')
    if raw and raw.strip():
        try:
            port = int(raw.strip())
            if 1 <= port <= 65535:
                return port
        except ValueError:
            pass
    return BRIDGE_PORT


def bridge_url(port: int | None = None) -> str:
    return f'ws://{BRIDGE_HOST}:{port or bridge_port()}'


def bridge_profiles_root() -> Path:
    return get_storage_dir('data') / 'chrome_bridge_profiles'


def ensure_extension_dir(port: int | None = None) -> Path:
    """Copy the bundled extension into a writable, loadable folder and sync bridge_config.json."""
    source = EXTENSION_SOURCE_DIR
    target = get_storage_dir('data') / 'chrome_bridge_extension'
    target.mkdir(parents=True, exist_ok=True)
    if source.is_dir():
        for item in source.iterdir():
            if not item.is_file():
                continue
            destination = target / item.name
            try:
                if destination.is_file() and destination.read_bytes() == item.read_bytes():
                    continue
                shutil.copy2(item, destination)
            except OSError as exc:  # pragma: no cover - permissions edge case
                logger.warning('[edge_bridge] could not copy extension file %s: %s', item.name, exc)
    active_port = port if port is not None and port > 0 else bridge_port()
    config_file = target / 'bridge_config.json'
    config_text = json.dumps({'port': active_port, 'url': bridge_url(active_port)}, indent=2) + '\n'
    try:
        if not config_file.is_file() or config_file.read_text(encoding='utf-8') != config_text:
            config_file.write_text(config_text, encoding='utf-8')
    except OSError as exc:  # pragma: no cover
        logger.warning('[edge_bridge] could not write bridge_config.json: %s', exc)
    return target


def find_chrome_executable() -> str | None:
    override = os.environ.get('EDGE_WARP_CHROME')
    if override and Path(override).is_file():
        return override
    local = os.environ.get('LOCALAPPDATA') or str(Path.home() / 'AppData' / 'Local')
    candidates = [
        Path(os.environ.get('PROGRAMFILES', r'C:\Program Files'))
        / 'Google' / 'Chrome' / 'Application' / 'chrome.exe',
        Path(os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)'))
        / 'Google' / 'Chrome' / 'Application' / 'chrome.exe',
        Path(local) / 'Google' / 'Chrome' / 'Application' / 'chrome.exe',
        Path(os.environ.get('PROGRAMFILES', r'C:\Program Files'))
        / 'Microsoft' / 'Edge' / 'Application' / 'msedge.exe',
        Path(os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)'))
        / 'Microsoft' / 'Edge' / 'Application' / 'msedge.exe',
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    return None


# --------------------------------------------------------------------------- #
# Edge TTS request builder (runs on the Python side so all workers share DRM)
# --------------------------------------------------------------------------- #
class _Protocol:
    """Lazy access to the real edge-tts protocol helpers.

    Kept behind a function so a test (or a fake ``edge_tts`` module) never causes
    an import at module load. Tests can pass their own namespace to
    ``build_tts_requests`` instead of importing this.
    """

    def __init__(self) -> None:
        constants = importlib.import_module('edge_tts.constants')
        drm = importlib.import_module('edge_tts.drm')
        protocol = importlib.import_module('edge_tts.protocol')
        text_mod = importlib.import_module('edge_tts.text')
        self.wss_url = constants.WSS_URL
        self.sec_ms_gec_version = constants.SEC_MS_GEC_VERSION
        self.generate_sec_ms_gec = drm.DRM.generate_sec_ms_gec
        self.connect_id = protocol.connect_id
        self.date_to_string = protocol.date_to_string
        self.mkssml = protocol.mkssml
        self.ssml_headers_plus_data = protocol.ssml_headers_plus_data
        self.remove_incompatible_characters = text_mod.remove_incompatible_characters
        self.split_text_by_byte_length = text_mod.split_text_by_byte_length


def _build_tts_config(voice: str, rate: str, pitch: str, volume: str) -> str:
    """Expand a short voice id to the form Microsoft's service expects."""
    match = re.fullmatch(r'^([a-z]{2,}(?:-[A-Z][a-z]{3})?)-([A-Z]{2,})-(.+Neural)$', voice)
    if match is not None:
        lang, region, name = match.group(1), match.group(2), match.group(3)
        if '-' in name:
            region = f'{region}-{name[:name.find("-")]}'
            name = name[name.find('-') + 1:]
        return (
            f'Microsoft Server Speech Text to Speech Voice ({lang}-{region}, {name})'
        )
    return voice


def build_tts_requests(
    text: str,
    voice: str,
    rate: str = '+0%',
    pitch: str = '+0Hz',
    volume: str = '+0%',
    *,
    protocol: Any | None = None,
    gec_token: str | None = None,
) -> list[dict[str, str]]:
    """Build one or more bridge request frames for ``text``.

    Each returned item has ``wsUrl``, ``speechConfig`` and ``ssml`` strings ready
    to be JSON-sent to a Chrome worker. Text longer than Edge's 4096-byte SSML
    limit is split the same way ``edge-tts`` does it.
    """
    proto = protocol or _Protocol()
    generate_token = gec_token or proto.generate_sec_ms_gec()
    clean = proto.remove_incompatible_characters(str(text or ''))
    escaped = xml_escape(clean)
    escaped_bytes = escaped.encode('utf-8')
    pieces = [
        piece.decode('utf-8') if isinstance(piece, bytes) else str(piece)
        for piece in proto.split_text_by_byte_length(escaped_bytes, 4096)
    ]
    if not pieces:
        raise ChromeBridgeError('text is empty or cannot be spoken')
    voice_name = _build_tts_config(voice, rate, pitch, volume)
    config = _SpeechConfig(voice_name, rate, pitch, volume)
    timestamp = proto.date_to_string()
    requests: list[dict[str, str]] = []
    for piece in pieces:
        request_id = proto.connect_id()
        connection_id = proto.connect_id()
        ws_url = (
            f'{proto.wss_url}&ConnectionId={connection_id}'
            f'&Sec-MS-GEC={generate_token}'
            f'&Sec-MS-GEC-Version={proto.sec_ms_gec_version}'
        )
        requests.append({
            'wsUrl': ws_url,
            'speechConfig': SPEECH_CONFIG_FRAME.replace('{timestamp}', timestamp),
            'ssml': proto.ssml_headers_plus_data(
                request_id, timestamp, proto.mkssml(config, piece),
            ),
        })
    return requests


class _SpeechConfig:
    """Minimal TTSConfig look-alike for edge-tts' ``mkssml`` helper."""

    def __init__(self, voice: str, rate: str, pitch: str, volume: str) -> None:
        self.voice = voice
        self.rate = rate
        self.pitch = pitch
        self.volume = volume
        self.boundary = 'SentenceBoundary'


# --------------------------------------------------------------------------- #
# Bridge server
# --------------------------------------------------------------------------- #
class _Worker:
    __slots__ = (
        'worker_id', 'ws', 'country', 'ip', 'colo', 'served', 'total_ms',
        'avg_ms', 'in_flight', 'connected_at', 'last_seen',
    )

    def __init__(self, worker_id: str, ws: Any) -> None:
        self.worker_id = worker_id
        self.ws = ws
        self.country = '??'
        self.ip = ''
        self.colo = ''
        self.served = 0
        self.total_ms = 0
        self.avg_ms = 0
        self.in_flight = 0
        self.connected_at = time.time()
        self.last_seen = self.connected_at

    def snapshot(self) -> dict[str, Any]:
        return {
            'worker_id': self.worker_id,
            'country': self.country,
            'ip': self.ip,
            'colo': self.colo,
            'served': self.served,
            'avg_ms': self.avg_ms,
            'in_flight': self.in_flight,
            'connected_at': self.connected_at,
        }


class ChromeBridgeServer:
    """Local WebSocket hub that Chrome extension workers connect to."""

    def __init__(self, host: str = BRIDGE_HOST, port: int | None = None) -> None:
        self.host = host
        self._port_override = port
        self.port = port if port is not None else bridge_port()
        self._thread: threading.Thread | None = None
        self._loop: asyncio.AbstractEventLoop | None = None
        self._stop_event: asyncio.Event | None = None
        self._started = threading.Event()
        self._state_lock = threading.Lock()
        self._workers: dict[str, _Worker] = {}
        self._pending: dict[str, asyncio.Future[bytes]] = {}
        self._pending_worker: dict[str, str] = {}
        self._cursor = 0
        self._running = False
        self._last_error: str | None = None
        self._start_error: str | None = None
        self._pid: int | None = None

    # -- lifecycle -------------------------------------------------------- #
    @property
    def running(self) -> bool:
        return self._running and self._thread is not None and self._thread.is_alive()

    def start(self, timeout: float = 6.0) -> bool:
        with self._state_lock:
            if self.running:
                return True
            self._started.clear()
            self._start_error = None
            self._last_error = None
            thread = threading.Thread(
                target=self._thread_main, name='edge-warp-chrome-bridge', daemon=True,
            )
            self._thread = thread
        try:
            thread.start()
        except RuntimeError as exc:  # pragma: no cover - thread creation failure
            self._last_error = str(exc)
            return False
        self._started.wait(timeout)
        with self._state_lock:
            failed = self._start_error
        if failed:
            self._last_error = failed
            return False
        return self.running

    def stop(self, timeout: float = 6.0) -> None:
        loop = self._loop
        stop_event = self._stop_event
        thread = self._thread
        if loop is not None and stop_event is not None:
            try:
                loop.call_soon_threadsafe(stop_event.set)
            except RuntimeError:
                pass
        if thread is not None and thread.is_alive():
            thread.join(timeout)
        with self._state_lock:
            self._thread = None
            self._loop = None
            self._running = False

    def _thread_main(self) -> None:
        loop = asyncio.new_event_loop()
        self._loop = loop
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve())
        except _BridgeBindError as exc:
            self._start_error = str(exc)
            self._last_error = self._start_error
            self._started.set()
        except Exception as exc:  # noqa: BLE001
            self._start_error = _describe_bind_error(exc, self.host, self.port)
            self._last_error = self._start_error
            self._started.set()
        finally:
            with self._state_lock:
                workers = list(self._workers.values())
                self._workers.clear()
                pending = list(self._pending.values())
                self._pending.clear()
                self._pending_worker.clear()
            for worker in workers:
                try:
                    worker.ws.close()
                except Exception:  # noqa: BLE001
                    pass
            for future in pending:
                if not future.done():
                    future.set_exception(ChromeBridgeUnavailableError('Chrome bridge stopped'))
            self._running = False
            try:
                loop.close()
            except Exception:  # noqa: BLE001
                pass

    async def _serve(self) -> None:
        from aiohttp import web

        app = web.Application()
        app.router.add_get('/', self._handle_ws)
        app.router.add_get('/bridge', self._handle_ws)
        app.router.add_get('/status', self._handle_status)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        if self._port_override is not None:
            candidate_ports = [self._port_override]
        else:
            preferred = bridge_port()
            candidate_ports = [preferred, *(p for p in BRIDGE_FALLBACK_PORTS if p != preferred)]
        site = None
        bound_port = candidate_ports[0]
        last_exc: OSError | None = None
        for candidate in candidate_ports:
            attempt_site = web.TCPSite(runner, self.host, candidate)
            try:
                await attempt_site.start()
                site = attempt_site
                bound_port = candidate
                break
            except OSError as exc:
                last_exc = exc
                if getattr(exc, 'errno', None) in (48, 98, 10048) and len(candidate_ports) > 1:
                    logger.info(
                        '[edge_bridge] port %s already in use; trying next fallback port',
                        candidate,
                    )
                    continue
                break
        if site is None:
            await runner.cleanup()
            err = last_exc or OSError(f'port {bound_port} is already in use')
            raise _BridgeBindError(_describe_bind_error(err, self.host, bound_port)) from err
        # Resolve the real port (supports port=0 in tests).
        sockets = getattr(site._server, 'sockets', None) or []  # noqa: SLF001
        if sockets:
            bound = sockets[0].getsockname()
            if isinstance(bound, tuple) and len(bound) >= 2:
                self.port = int(bound[1])
        else:
            self.port = bound_port
        ensure_extension_dir(self.port)
        self._stop_event = asyncio.Event()
        self._running = True
        self._last_error = None
        self._started.set()
        try:
            await self._stop_event.wait()
        finally:
            await runner.cleanup()

    # -- HTTP / WS handlers ----------------------------------------------- #
    async def _handle_status(self, request: Any) -> Any:
        from aiohttp import web

        return web.json_response(self.status())

    async def _handle_ws(self, request: Any) -> Any:
        from aiohttp import WSMsgType, web

        ws = web.WebSocketResponse(heartbeat=25.0, max_msg_size=32 * 1024 * 1024)
        await ws.prepare(request)
        with self._state_lock:
            worker_id = f'pending_{uuid.uuid4().hex[:8]}'
            worker = _Worker(worker_id, ws)
            self._workers[worker_id] = worker
        try:
            async for message in ws:
                if message.type == WSMsgType.TEXT:
                    self._on_worker_message(worker, message.data)
                elif message.type == WSMsgType.BINARY:
                    continue
                elif message.type == WSMsgType.ERROR:
                    break
        finally:
            self._drop_worker(worker)
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass
        return ws

    def _drop_worker(self, worker: _Worker) -> None:
        with self._state_lock:
            if self._workers.get(worker.worker_id) is worker:
                self._workers.pop(worker.worker_id, None)
            lost = [
                req_id for req_id, owner in self._pending_worker.items()
                if owner == worker.worker_id
            ]
            pending: list[asyncio.Future[bytes]] = []
            for req_id in lost:
                self._pending_worker.pop(req_id, None)
                future = self._pending.pop(req_id, None)
                if future is not None:
                    pending.append(future)
            worker.in_flight = max(0, worker.in_flight - len(lost))
        for future in pending:
            if not future.done():
                future.set_exception(ChromeBridgeError(
                    'Chrome VPN bridge worker disconnected before audio arrived'
                ))

    def _on_worker_message(self, worker: _Worker, raw: str) -> None:
        try:
            message = json.loads(raw or '{}')
        except (TypeError, ValueError):
            return
        if not isinstance(message, dict):
            return
        kind = message.get('type')
        if kind in ('hello', 'pong'):
            with self._state_lock:
                worker.last_seen = time.time()
                new_id = message.get('workerId')
                if isinstance(new_id, str) and new_id and new_id != worker.worker_id:
                    if self._workers.get(worker.worker_id) is worker:
                        self._workers.pop(worker.worker_id, None)
                    old_id = worker.worker_id
                    worker.worker_id = new_id
                    self._workers[new_id] = worker
                    for req_id, owner in list(self._pending_worker.items()):
                        if owner == old_id:
                            self._pending_worker[req_id] = new_id
                if message.get('country'):
                    worker.country = str(message['country']).upper()[:8]
                if message.get('ip'):
                    worker.ip = str(message['ip'])
                if message.get('colo'):
                    worker.colo = str(message['colo'])
                if isinstance(message.get('served'), (int, float)):
                    worker.served = max(worker.served, int(message['served']))
                if isinstance(message.get('avgMs'), (int, float)):
                    worker.avg_ms = max(0, int(message['avgMs']))
            return
        if kind == 'tts_res' and isinstance(message.get('id'), str):
            req_id = message['id']
            with self._state_lock:
                owner = self._pending_worker.pop(req_id, None)
                future = self._pending.pop(req_id, None)
                if owner is not None:
                    target = self._workers.get(owner)
                    if target is not None:
                        target.in_flight = max(0, target.in_flight - 1)
            if future is None or future.done():
                return
            if message.get('ok') and isinstance(message.get('audioBase64'), str):
                try:
                    audio = base64.b64decode(message['audioBase64'])
                except (ValueError, TypeError) as exc:
                    future.set_exception(ChromeBridgeError(f'bridge returned invalid audio: {exc}'))
                    return
                if len(audio) < 100:
                    future.set_exception(ChromeBridgeError(
                        f'Chrome VPN Bridge returned tiny audio ({len(audio)} bytes)'
                    ))
                    return
                elapsed = message.get('elapsedMs')
                with self._state_lock:
                    worker.served += 1
                    if isinstance(elapsed, (int, float)):
                        worker.total_ms += int(elapsed)
                    worker.avg_ms = round(worker.total_ms / max(1, worker.served))
                future.set_result(bytes(audio))
            else:
                error_text = str(message.get('error') or 'Chrome VPN bridge TTS failed')
                future.set_exception(ChromeBridgeError(error_text))

    # -- synthesis -------------------------------------------------------- #
    async def synthesize(
        self,
        text: str,
        voice: str,
        rate: str = '+0%',
        pitch: str = '+0Hz',
        volume: str = '+0%',
        *,
        regions: list[str] | None = None,
        timeout: float = BRIDGE_TIMEOUT_SECONDS,
    ) -> bytes:
        """Synthesize ``text`` through a connected Chrome worker."""
        if not self.running or self._loop is None:
            raise ChromeBridgeUnavailableError(
                'Chrome VPN bridge server is not running. Start it from the Edge TTS (WARP) card.'
            )
        coro = self._synthesize_on_loop(
            text, voice, rate, pitch, volume, regions=regions, timeout=timeout,
        )
        future = asyncio.run_coroutine_threadsafe(coro, self._loop)
        try:
            return await asyncio.wrap_future(future)
        except asyncio.CancelledError:
            future.cancel()
            raise

    async def _synthesize_on_loop(
        self,
        text: str,
        voice: str,
        rate: str,
        pitch: str,
        volume: str,
        *,
        regions: list[str] | None,
        timeout: float,
    ) -> bytes:
        if not self._workers:
            raise ChromeBridgeUnavailableError(
                'No Chrome VPN bridge worker connected. Launch the bridge Chrome window '
                'from the Edge TTS (WARP) card and make sure the bridge extension is enabled.'
            )
        requests = await asyncio.to_thread(
            build_tts_requests, text, voice, rate, pitch, volume,
        )
        audio = bytearray()
        for request in requests:
            worker = self._pick_worker(regions)
            if worker is None:
                raise ChromeBridgeUnavailableError(
                    'No Chrome VPN bridge worker connected.'
                )
            piece = await self._request_from_worker(worker, request, timeout)
            audio.extend(piece)
        return bytes(audio)

    def _pick_worker(self, regions: list[str] | None) -> _Worker | None:
        with self._state_lock:
            live = [
                worker for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            ]
            if not live:
                return None
            wanted = {
                str(region).strip().upper().replace('UK', 'GB')
                for region in (regions or []) if str(region).strip()
            }
            matching = (
                [worker for worker in live if worker.country in wanted]
                if wanted and 'ALL' not in wanted else []
            )
            pool = matching or live
            pool.sort(key=lambda worker: worker.in_flight)
            min_load = pool[0].in_flight
            tied = [worker for worker in pool if worker.in_flight == min_load]
            chosen = tied[self._cursor % len(tied)]
            self._cursor += 1
            chosen.in_flight += 1
            return chosen

    async def _request_from_worker(
        self, worker: _Worker, request: dict[str, str], timeout: float,
    ) -> bytes:
        loop = asyncio.get_running_loop()
        request_id = f'tts_{int(time.time() * 1000):x}_{uuid.uuid4().hex[:8]}'
        future: asyncio.Future[bytes] = loop.create_future()
        with self._state_lock:
            self._pending[request_id] = future
            self._pending_worker[request_id] = worker.worker_id
        payload = {
            'type': 'tts_req',
            'id': request_id,
            'wsUrl': request['wsUrl'],
            'speechConfig': request['speechConfig'],
            'ssml': request['ssml'],
        }
        try:
            await worker.ws.send_str(json.dumps(payload, ensure_ascii=False))
        except Exception as exc:  # noqa: BLE001
            self._forget_pending(request_id, worker)
            raise ChromeBridgeError(f'could not send request to Chrome worker: {exc}') from exc
        try:
            return await asyncio.wait_for(future, timeout=timeout)
        except asyncio.TimeoutError as exc:
            self._forget_pending(request_id, worker)
            raise ChromeBridgeError(
                f'Chrome VPN Bridge timeout ({timeout:.0f}s, {worker.country})'
            ) from exc
        except asyncio.CancelledError:
            self._forget_pending(request_id, worker)
            raise

    def _forget_pending(self, request_id: str, worker: _Worker) -> None:
        with self._state_lock:
            self._pending.pop(request_id, None)
            owner = self._pending_worker.pop(request_id, None)
            if owner is not None:
                target = self._workers.get(owner)
                if target is not None:
                    target.in_flight = max(0, target.in_flight - 1)

    # -- status ----------------------------------------------------------- #
    def status(self) -> dict[str, Any]:
        with self._state_lock:
            workers = [
                worker.snapshot() for worker in self._workers.values()
                if worker.ws is not None and not worker.ws.closed
            ]
            running = self.running
            port = self.port
            error = self._last_error
            worker_count = len(workers)
        return {
            'running': running,
            'host': self.host,
            'port': port,
            'url': bridge_url(port),
            'worker_count': worker_count,
            'workers': workers,
            'extension_dir': str(ensure_extension_dir(port)) if running else str(
                get_storage_dir('data') / 'chrome_bridge_extension'
            ),
            'extension_webstore_url': URBAN_VPN_WEBSTORE_URL,
            'error': error,
        }

    def has_worker(self) -> bool:
        with self._state_lock:
            return any(
                worker.ws is not None and not worker.ws.closed
                for worker in self._workers.values()
            )


class _BridgeBindError(RuntimeError):
    pass


def _describe_bind_error(exc: BaseException, host: str, port: int) -> str:
    detail = str(exc) or type(exc).__name__
    if isinstance(exc, OSError) and getattr(exc, 'errno', None) in (48, 98, 10048):
        detail = f'port {port} is already in use'
    return f'Could not start Chrome bridge on {host}:{port}: {detail}'.strip()


# --------------------------------------------------------------------------- #
# Module-level singleton + helpers used by the TTS engine
# --------------------------------------------------------------------------- #
bridge_server = ChromeBridgeServer()


def bridge_status() -> dict[str, Any]:
    return bridge_server.status()


def bridge_available() -> bool:
    """True when the hub is listening and at least one Chrome worker is live."""
    return bridge_server.running and bridge_server.has_worker()


def worker_count() -> int:
    with bridge_server._state_lock:  # noqa: SLF001 - same module
        return sum(
            1 for worker in bridge_server._workers.values()
            if worker.ws is not None and not worker.ws.closed
        )


def _running_under_pytest() -> bool:
    return 'pytest' in sys.modules


def maybe_autostart() -> dict[str, Any]:
    """Start the hub once in production so extension workers can connect.

    Disabled under pytest and when ``EDGE_WARP_BRIDGE_AUTOSTART=0`` so tests and
    scripted runs never bind a port unexpectedly.
    """
    if os.environ.get('EDGE_WARP_BRIDGE_AUTOSTART', '').strip() == '0':
        return bridge_status()
    if _running_under_pytest() and not os.environ.get('EDGE_WARP_BRIDGE_AUTOSTART'):
        return bridge_status()
    if not bridge_server.running:
        bridge_server.start(timeout=3.0)
    return bridge_status()


async def synthesize_via_bridge(
    text: str,
    voice: str,
    rate: str = '+0%',
    pitch: str = '+0Hz',
    volume: str = '+0%',
    *,
    timeout: float = BRIDGE_TIMEOUT_SECONDS,
) -> bytes:
    """Route one Edge TTS request through the Chrome bridge."""
    return await bridge_server.synthesize(
        text, voice, rate=rate, pitch=pitch, volume=volume, timeout=timeout,
    )


# --------------------------------------------------------------------------- #
# Chrome launcher
# --------------------------------------------------------------------------- #
def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((BRIDGE_HOST, 0))
        return int(sock.getsockname()[1])


def _cdp_version(port: int, timeout: float = 1.0) -> dict[str, Any] | None:
    try:
        with urllib.request.urlopen(
            f'http://{BRIDGE_HOST}:{port}/json/version', timeout=timeout,
        ) as response:
            data = json.loads(response.read().decode('utf-8', 'replace'))
        return data if isinstance(data, dict) else None
    except Exception:  # noqa: BLE001
        return None


def _cdp_load_unpacked(ws_url: str, extension_dir: Path, timeout: float = 6.0) -> tuple[bool, str, str]:
    """Ask Chrome to load an unpacked extension through CDP."""
    try:
        from websockets.sync.client import connect as ws_connect
    except Exception as exc:  # noqa: BLE001
        return False, '', f'websockets client unavailable: {exc}'
    request_id = 1
    try:
        with ws_connect(
            ws_url,
            open_timeout=timeout,
            close_timeout=1.0,
            max_size=None,
            proxy=None,
        ) as connection:
            connection.send(json.dumps({
                'id': request_id,
                'method': 'Extensions.loadUnpacked',
                'params': {'path': str(extension_dir)},
            }))
            deadline = time.monotonic() + timeout
            while time.monotonic() < deadline:
                raw = connection.recv(timeout=max(0.1, deadline - time.monotonic()))
                try:
                    message = json.loads(raw)
                except (TypeError, ValueError):
                    continue
                if not isinstance(message, dict) or message.get('id') != request_id:
                    continue
                if isinstance(message.get('error'), dict):
                    error = message['error']
                    return False, '', str(error.get('message') or error)
                result = message.get('result') or {}
                ext_id = str(result.get('id') or '')
                return True, ext_id, ''
    except Exception as exc:  # noqa: BLE001
        return False, '', str(exc) or type(exc).__name__
    return False, '', 'CDP Extensions.loadUnpacked timed out'


def launch_chrome_bridge(
    region: str = 'US',
    *,
    open_urban_store: bool = True,
    load_timeout: float = 9.0,
) -> dict[str, Any]:
    """Open a dedicated Chrome profile and load the bridge extension into it.

    The profile is separate per region so several browser egresses can exist.
    If the Urban VPN extension is not installed in that profile the Chrome
    Web Store page is opened once so the user can add it.
    """
    safe_region = re.sub(r'[^A-Z0-9_-]', '', str(region or 'US').upper()) or 'US'
    chrome = find_chrome_executable()
    extension_dir = ensure_extension_dir(bridge_server.port if bridge_server.running else None)
    if not chrome:
        return {
            'success': False,
            'error': 'Chrome or Edge executable not found',
            'message': 'Install Google Chrome or Microsoft Edge, or set EDGE_WARP_CHROME.',
            'region': safe_region,
            'ext_dir': str(extension_dir),
        }
    profile_root = bridge_profiles_root() / f'bridge-{safe_region}'
    profile_root.mkdir(parents=True, exist_ok=True)
    urban_dir = profile_root / 'Default' / 'Extensions' / URBAN_VPN_EXTENSION_ID
    has_urban = urban_dir.is_dir()
    open_store = bool(open_urban_store and not has_urban)
    start_url = URBAN_VPN_WEBSTORE_URL if open_store else TRACE_URL
    debug_port = _free_local_port()
    args = [
        f'--remote-debugging-port={debug_port}',
        '--remote-allow-origins=*',
        '--enable-unsafe-extension-debugging',
        f'--load-extension={extension_dir}',
        f'--user-data-dir={profile_root}',
        '--no-first-run',
        '--no-default-browser-check',
        '--disable-sync',
        start_url,
    ]
    creation_flags = 0
    if os.name == 'nt':
        creation_flags = (
            getattr(subprocess, 'DETACHED_PROCESS', 0)
            | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
        )
    try:
        process = subprocess.Popen(  # noqa: S603 - fixed executable + constructed args
            [chrome, *args],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=creation_flags,
            close_fds=True,
        )
    except OSError as exc:
        return {
            'success': False,
            'error': str(exc),
            'message': f'Failed to launch Chrome: {exc}',
            'region': safe_region,
            'ext_dir': str(extension_dir),
        }
    version_info = None
    deadline = time.monotonic() + load_timeout
    while time.monotonic() < deadline:
        version_info = _cdp_version(debug_port, timeout=0.6)
        if version_info and version_info.get('webSocketDebuggerUrl'):
            break
        version_info = None
        time.sleep(0.2)
    cdp_loaded = False
    ext_id = ''
    cdp_error = ''
    if version_info:
        ws_url = str(version_info.get('webSocketDebuggerUrl'))
        # Chrome may need a beat after the DevTools endpoint appears.
        for attempt in range(2):
            cdp_loaded, ext_id, cdp_error = _cdp_load_unpacked(ws_url, extension_dir)
            if cdp_loaded:
                break
            time.sleep(0.6 if attempt == 0 else 0)
    else:
        cdp_error = 'Chrome DevTools endpoint did not become ready'
    return {
        'success': True,
        'spawned': True,
        'cdp_loaded': cdp_loaded,
        'ext_id': ext_id,
        'cdp_error': cdp_error,
        'region': safe_region,
        'ext_dir': str(extension_dir),
        'profile_root': str(profile_root),
        'has_urban': has_urban,
        'opened_urban_store': open_store,
        'pid': process.pid,
        'message': (
            f'Chrome launched ({safe_region}) and bridge extension loaded.'
            if cdp_loaded else
            f'Chrome launched ({safe_region}) — load the extension from the bridge folder '
            'if it is not connected automatically.'
        ),
    }


def open_extension_folder() -> dict[str, Any]:
    path = ensure_extension_dir()
    try:
        if os.name == 'nt':
            os.startfile(str(path))  # type: ignore[attr-defined]  # noqa: S606
        elif sys.platform == 'darwin':
            subprocess.Popen(['open', str(path)])  # noqa: S603, S607
        else:
            subprocess.Popen(['xdg-open', str(path)])  # noqa: S603, S607
        return {'opened': True, 'dir': str(path)}
    except Exception as exc:  # noqa: BLE001
        return {'opened': False, 'dir': str(path), 'error': str(exc)}


def open_urban_vpn_store() -> dict[str, Any]:
    try:
        webbrowser.open(URBAN_VPN_WEBSTORE_URL)
        return {'opened': True, 'url': URBAN_VPN_WEBSTORE_URL}
    except Exception as exc:  # noqa: BLE001
        return {'opened': False, 'url': URBAN_VPN_WEBSTORE_URL, 'error': str(exc)}
