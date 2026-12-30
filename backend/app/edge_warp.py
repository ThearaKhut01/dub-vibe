"""Edge TTS (WARP) — Edge TTS through Cloudflare One Client's local proxy.

A NEW, separate TTS engine (id ``edge_warp``, display name ``Edge TTS (WARP)``)
that leaves the existing direct Edge TTS engine untouched. It is a port of the
standalone Edge-TTS-over-WARP reference implementation with these properties:

  * SOCKS5 through the WARP "Local proxy" mode (default 127.0.0.1:40000,
    remote DNS via ``rdns=True``), overridable with ``WARP_PROXY``, a config
    file (``data/edge_warp.json``) or engine/CLI options. Direct mode is also
    supported (``--no-proxy`` / ``EdgeWarpProvider(direct=True)``).
  * One shared ``aiohttp_socks.ProxyConnector`` per run, passed to
    ``edge_tts.Communicate(..., connector=..., connect_timeout=15,
    receive_timeout=90, max_retries=0)``. ``proxy=`` is never passed alongside
    the connector.
  * Sentence-aware chunking (default 1200 chars, safe for Khmer/Chinese/English
    text under edge-tts' 4096-byte split).
  * Bounded concurrency (default 4, clamped to 8).
  * Retries with exponential backoff + jitter and Retry-After support for 429.
  * WARP reconnect recovery through ``warp-cli`` after block-like errors
    (403 / ConnectionClosedBeforeAudio-1006 / NoAudioReceived), serialized with
    a lock, a ~45 s cooldown and max 2 reconnects per run.
  * Per-chunk disk cache keyed by ``sha256(voice|rate|pitch|volume|text)`` at
    ``.tts_cache/<hash>.mp3`` with atomic writes (``--no-cache`` disables it).

CLI examples (UTF-8 console on Windows):

    python -m backend.app.edge_warp --check
    python -m backend.app.edge_warp "សួស្តី" -v km-KH-PisethNeural -o khmer.mp3
    python -m backend.app.edge_warp --file book.txt -v km-KH-SreymomNeural -o book.mp3
    python -m backend.app.edge_warp --list-voices km-KH

In the DubVibe app, select **Edge TTS (WARP)** as the voice engine.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib
import json
import logging
import os
import random
import re
import shutil
import socket
import sys
import time
import uuid
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlsplit

try:  # aiohttp arrives with edge-tts; imported defensively for standalone use.
    import aiohttp
except ImportError:  # pragma: no cover - edge-tts depends on aiohttp
    aiohttp = None  # type: ignore[assignment]

try:
    from aiohttp_socks import ProxyConnector
except ImportError:  # pragma: no cover - reported clearly when proxy mode is used
    ProxyConnector = None  # type: ignore[assignment,misc]

# The real edge_tts module is imported lazily inside the async helpers so tests
# can install a stand-in in sys.modules (or assign edge_warp.edge_tts) without
# any accidental real network request. None = import the real package lazily.
edge_tts: Any = None

try:  # Imported as part of the backend package (normal app/test path).
    from .providers import (
        EdgeTTSProvider,
        SpeechRateLimitedError,
        SpeechUnavailableError,
        TextToSpeechProvider,
        UnspeakableTextError,
        _text_speakable,
        get_app_root,
    )
except ImportError:  # pragma: no cover - direct `python backend/app/edge_warp.py`
    _backend_dir = Path(__file__).resolve().parents[1]
    if str(_backend_dir) not in sys.path:
        sys.path.insert(0, str(_backend_dir))
    from app.providers import (  # type: ignore[no-redef]
        EdgeTTSProvider,
        SpeechRateLimitedError,
        SpeechUnavailableError,
        TextToSpeechProvider,
        UnspeakableTextError,
        _text_speakable,
        get_app_root,
    )

logger = logging.getLogger(__name__)

ENGINE_ID = 'edge_warp'
NAME = 'Edge TTS (WARP)'

DEFAULT_PROXY = 'socks5://127.0.0.1:40000'
DEFAULT_VOICE = 'en-US-AriaNeural'
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_CONCURRENCY = 4
MAX_CONCURRENCY = 8
DEFAULT_RETRIES = 5
DEFAULT_RETRY_BASE = 1.5
MAX_RETRY_DELAY = 30.0
DEFAULT_MAX_RECONNECTS = 2
RECONNECT_COOLDOWN = 45.0
RECONNECT_POLL_INTERVAL = 2.0
RECONNECT_POLL_ATTEMPTS = 10
DEFAULT_CACHE_DIR = Path(__file__).resolve().parents[2] / '.tts_cache'
TRACE_URL = 'https://www.cloudflare.com/cdn-cgi/trace'
WARP_CLI_FALLBACK = r'C:\Program Files\Cloudflare\Cloudflare WARP\warp-cli.exe'
CONFIG_ENV = 'EDGE_WARP_CONFIG'

_UNSET = object()
# Keep module-level globals with the reference names so tests and callers can
# reset the reconnect state between runs.
_reconnect_lock: asyncio.Lock | None = None
_reconnect_loop: asyncio.AbstractEventLoop | None = None
_last_reconnect = 0.0


class EdgeWarpError(RuntimeError):
    """Base error for the Edge TTS (WARP) engine."""


class WarpProxyUnavailableError(EdgeWarpError):
    """The WARP local proxy port is closed or the local preflight failed."""


class EdgeWarpSynthesisError(EdgeWarpError):
    """One or more chunks could not be synthesized after every recovery."""

    def __init__(self, failures: list[tuple[int, BaseException]], total: int):
        self.failures = failures
        self.total = total
        self.transient = bool(failures) and all(
            _is_transient_failure(exc) for _, exc in failures
        )
        parts: list[str] = []
        for index, exc in failures[:4]:
            try:
                text = str(exc).strip()
            except Exception:  # noqa: BLE001 - an exception must never hide the real failure
                text = ''
            # Exceptions without text (for example a bare CancelledError) still
            # have to name their type instead of leaving "chunk 1 failed: .".
            if not text:
                text = describe_error(exc)
            parts.append(f'chunk {index} failed: {text}')
        detail = '; '.join(parts)
        if len(failures) > 4:
            detail += f'; ... (+{len(failures) - 4} more)'
        super().__init__(f'{len(failures)}/{total} chunk(s) failed: {detail}')


class ChunkCancelledError(ConnectionError):
    """A chunk connection cancelled itself (transport timeout race), not the run."""


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def log(msg: str) -> None:
    print(msg, flush=True)


def _log(args: Any, msg: str) -> None:
    """Send progress to the engine's log sink (stdout by default)."""
    fn = getattr(args, 'log_fn', None) if args is not None else None
    if callable(fn):
        fn(msg)
    else:
        log(msg)


def _ver_tuple(v: str) -> tuple[int, ...]:
    out: list[int] = []
    for part in v.split('.'):
        digits = ''.join(ch for ch in part if ch.isdigit())
        if not digits:
            break
        out.append(int(digits))
    return tuple(out)


def edge_tts_version() -> str:
    try:
        return version('edge-tts')
    except PackageNotFoundError:
        return 'unknown'


def aiohttp_socks_version() -> str:
    try:
        return version('aiohttp-socks')
    except PackageNotFoundError:
        return 'missing'


def normalize_proxy(proxy: str) -> str:
    # aiohttp-socks uses rdns=True to get socks5h behaviour.
    if proxy.startswith('socks5h://'):
        return 'socks5://' + proxy[len('socks5h://'):]
    return proxy


def clamp_concurrency(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = DEFAULT_CONCURRENCY
    return max(1, min(MAX_CONCURRENCY, number))


def make_connector(proxy: str, limit: int) -> Any:
    if ProxyConnector is None:
        raise EdgeWarpError(
            'aiohttp-socks is not installed. Run: pip install "aiohttp-socks>=0.8"'
        )
    return ProxyConnector.from_url(normalize_proxy(proxy), rdns=True, limit=limit)


def proxy_host_port(proxy: str) -> tuple[str, int]:
    u = urlsplit(proxy)
    host = u.hostname or '127.0.0.1'
    if u.port:
        return host, u.port
    return host, 1080 if 'socks' in (u.scheme or '') else 8080


def proxy_port_open(proxy: str, timeout: float = 1.5) -> bool:
    host, port = proxy_host_port(proxy)
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def find_warp_cli() -> str | None:
    env_cli = os.environ.get('WARP_CLI')
    if env_cli and Path(env_cli).exists():
        return env_cli
    found = shutil.which('warp-cli')
    if found:
        return found
    if Path(WARP_CLI_FALLBACK).exists():
        return WARP_CLI_FALLBACK
    return None


def _load_edge_tts() -> Any:
    if edge_tts is not None:
        return edge_tts
    return importlib.import_module('edge_tts')


async def _run_cli(cli: str, *cli_args: str, timeout: float = 25.0) -> bool:
    proc = None
    try:
        proc = await asyncio.create_subprocess_exec(
            cli, *cli_args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.STDOUT,
        )
        await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return proc.returncode == 0
    except (OSError, asyncio.TimeoutError, TimeoutError):
        if proc is not None:
            try:
                proc.kill()
            except Exception:  # noqa: BLE001
                pass
        return False


# --------------------------------------------------------------------------- #
# config / options
# --------------------------------------------------------------------------- #
def config_path() -> Path:
    explicit = os.environ.get(CONFIG_ENV)
    if explicit:
        return Path(explicit).expanduser()
    return get_app_root() / 'data' / 'edge_warp.json'


def load_config() -> dict[str, Any]:
    path = config_path()
    try:
        raw = json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    return raw if isinstance(raw, dict) else {}


def resolve_proxy(proxy: Any = _UNSET) -> str | None:
    """Resolve the proxy URL: explicit option > env WARP_PROXY > config > default.

    Returns None for direct mode (``direct``/``none``/``off``/empty values).
    """
    if isinstance(proxy, str):
        text = proxy.strip()
        if text.lower() in ('direct', 'none', 'off'):
            return None
        if text:
            return text
    env = os.environ.get('WARP_PROXY') or os.environ.get('EDGE_WARP_PROXY')
    if env:
        text = env.strip()
        if text.lower() in ('direct', 'none', 'off', ''):
            return None
        return text
    cfg = load_config()
    if cfg.get('direct'):
        return None
    configured = cfg.get('proxy')
    if isinstance(configured, str) and configured.strip():
        return configured.strip()
    return DEFAULT_PROXY


def default_proxy() -> str:
    return resolve_proxy() or ''


def resolve_cache_dir(cache_dir: Any = _UNSET) -> Path:
    if isinstance(cache_dir, (str, os.PathLike)) and str(cache_dir).strip():
        return Path(str(cache_dir)).expanduser()
    env = os.environ.get('EDGE_WARP_CACHE_DIR') or os.environ.get('WARP_TTS_CACHE_DIR')
    if env and env.strip():
        return Path(env.strip()).expanduser()
    cfg = load_config()
    configured = cfg.get('cache_dir')
    if isinstance(configured, str) and configured.strip():
        return Path(configured).expanduser()
    return DEFAULT_CACHE_DIR


def normalize_options(args: Any) -> argparse.Namespace:
    """Fill defaults on CLI/engine options and clamp unsafe values."""
    if isinstance(args, dict):
        data: dict[str, Any] = dict(args)
    elif hasattr(args, '__dict__'):
        data = dict(vars(args))
    else:  # pragma: no cover - defensive
        data = {}
    cfg = load_config()

    direct = bool(data.get('no_proxy') or data.get('direct'))
    proxy_value = data.get('proxy', _UNSET)
    if direct:
        no_proxy = True
        proxy = (
            proxy_value if isinstance(proxy_value, str) and proxy_value.strip()
            and proxy_value is not _UNSET else DEFAULT_PROXY
        )
    else:
        resolved = resolve_proxy(proxy_value)
        if resolved is None:
            no_proxy = True
            proxy = DEFAULT_PROXY
        else:
            no_proxy = False
            proxy = normalize_proxy(resolved)

    voice = data.get('voice') or cfg.get('voice') or DEFAULT_VOICE
    rate = data.get('rate')
    if not rate:
        rate = cfg.get('rate') or '+0%'
    pitch = data.get('pitch')
    if not pitch:
        pitch = cfg.get('pitch') or '+0Hz'
    volume = data.get('volume')
    if not volume:
        volume = cfg.get('volume') or '+0%'

    concurrency = data.get('concurrency')
    if concurrency is None:
        concurrency = cfg.get('concurrency', DEFAULT_CONCURRENCY)
    concurrency = clamp_concurrency(concurrency)

    chunk_chars = data.get('chunk_chars')
    if chunk_chars is None:
        chunk_chars = data.get('max_chunk_chars')
    if chunk_chars is None:
        chunk_chars = cfg.get('chunk_chars', DEFAULT_CHUNK_CHARS)
    try:
        chunk_chars = max(100, int(chunk_chars))
    except (TypeError, ValueError):
        chunk_chars = DEFAULT_CHUNK_CHARS

    retries = data.get('retries')
    if retries is None:
        retries = cfg.get('retries', DEFAULT_RETRIES)
    try:
        retries = max(1, int(retries))
    except (TypeError, ValueError):
        retries = DEFAULT_RETRIES

    retry_base = data.get('retry_base')
    if retry_base is None:
        retry_base = cfg.get('retry_base', DEFAULT_RETRY_BASE)
    try:
        retry_base = max(0.0, float(retry_base))
    except (TypeError, ValueError):
        retry_base = DEFAULT_RETRY_BASE

    no_cache = bool(data.get('no_cache'))
    if data.get('use_cache') is False or cfg.get('use_cache') is False:
        no_cache = True
    if cfg.get('no_cache'):
        no_cache = True

    reconnect = data.get('reconnect')
    if reconnect is None:
        reconnect = cfg.get('reconnect', True)
    reconnect = bool(reconnect)

    max_reconnects = data.get('max_reconnects')
    if max_reconnects is None:
        max_reconnects = cfg.get('max_reconnects', DEFAULT_MAX_RECONNECTS)
    try:
        max_reconnects = max(0, int(max_reconnects))
    except (TypeError, ValueError):
        max_reconnects = DEFAULT_MAX_RECONNECTS

    raw_cache = data.get('cache_dir')
    cache_dir = resolve_cache_dir(_UNSET if raw_cache in (None, '') else raw_cache)

    normalized = dict(data)
    normalized.update({
        'voice': voice,
        'rate': rate,
        'pitch': pitch,
        'volume': volume,
        'proxy': proxy,
        'no_proxy': no_proxy,
        'concurrency': concurrency,
        'chunk_chars': chunk_chars,
        'retries': retries,
        'retry_base': retry_base,
        'cache_dir': str(cache_dir),
        'no_cache': no_cache,
        'reconnect': reconnect,
        'max_reconnects': max_reconnects,
        'out': data.get('out') or 'out.mp3',
    })
    return argparse.Namespace(**normalized)


# --------------------------------------------------------------------------- #
# WARP / proxy checks
# --------------------------------------------------------------------------- #
async def trace_through(proxy: str) -> dict[str, str]:
    if aiohttp is None:
        raise EdgeWarpError('aiohttp is not installed (required by edge-tts).')
    connector = make_connector(proxy, 4)
    try:
        async with aiohttp.ClientSession(
            connector=connector, connector_owner=False,
            timeout=aiohttp.ClientTimeout(total=15),
        ) as session:
            async with session.get(TRACE_URL) as resp:
                resp.raise_for_status()
                text = await resp.text()
        return dict(
            line.split('=', 1) for line in text.splitlines() if '=' in line
        )
    finally:
        await connector.close()


def _proxy_closed_message(proxy: str) -> str:
    host, port = proxy_host_port(proxy)
    return (
        f'WARP local proxy is not reachable at {host}:{port}\n'
        "  1. Open 'Cloudflare One Client' (WARP).\n"
        '  2. Make sure it is Connected and Mode = Local proxy.\n'
        '  3. Or use direct mode (--no-proxy) or --proxy socks5://host:port.'
    )


def ensure_proxy_available(proxy: str) -> None:
    """Raise a clear error when the local proxy port is closed (engine path)."""
    if proxy_port_open(proxy):
        return
    raise WarpProxyUnavailableError(_proxy_closed_message(proxy))


def require_warp_proxy(proxy: str) -> None:
    """CLI preflight: exit(2) with instructions when the local proxy is closed."""
    if proxy_port_open(proxy):
        return
    host, port = proxy_host_port(proxy)
    print(
        f'ERROR: WARP local proxy is not reachable at {host}:{port}\n'
        "  1. Open 'Cloudflare One Client' (WARP).\n"
        '  2. Make sure it is Connected and Mode = Local proxy.\n'
        '  3. Or run with --no-proxy / --proxy socks5://host:port.',
        file=sys.stderr,
    )
    sys.exit(2)


# --------------------------------------------------------------------------- #
# text chunking
# --------------------------------------------------------------------------- #
_SENT_SPLIT = re.compile(r'(?<=[.!?。！？…；;។៕])\s*')


def _hard_split(text: str, size: int) -> list[str]:
    return [text[i:i + size] for i in range(0, len(text), size)]


def split_chunks(text: str, max_chars: int) -> list[str]:
    """Split text into sentence-aware chunks of at most ``max_chars`` chars."""
    max_chars = max(1, int(max_chars))
    text = str(text or '').replace('\r\n', '\n').replace('\r', '\n').strip()
    if not text:
        return []
    chunks: list[str] = []
    cur = ''

    def flush() -> None:
        nonlocal cur
        if cur.strip():
            chunks.append(cur.strip())
        cur = ''

    for para in re.split(r'\n+', text):
        para = re.sub(r'[ \t]+', ' ', para).strip()
        if not para:
            continue
        for sent in _SENT_SPLIT.split(para):
            sent = sent.strip()
            if not sent:
                continue
            if len(sent) > max_chars:
                flush()
                chunks.extend(p for p in _hard_split(sent, max_chars) if p.strip())
                continue
            if cur and len(cur) + 1 + len(sent) > max_chars:
                flush()
            cur = f'{cur} {sent}'.strip()
    flush()
    return chunks


def cache_key(text: str, voice: str, rate: str, pitch: str, volume: str) -> str:
    h = hashlib.sha256()
    for part in (voice, rate, pitch, volume, text):
        h.update(str(part).encode('utf-8'))
        h.update(b'\0')
    return h.hexdigest()[:32]


def _cache_path(args: argparse.Namespace, text: str) -> Path:
    key = cache_key(text, args.voice, args.rate, args.pitch, args.volume)
    return Path(args.cache_dir) / f'{key}.mp3'


def chunks_all_cached(chunks: list[str], args: argparse.Namespace) -> bool:
    if getattr(args, 'no_cache', False):
        return False
    for chunk in chunks:
        try:
            path = _cache_path(args, chunk)
            if not path.is_file() or path.stat().st_size <= 0:
                return False
        except OSError:
            return False
    return bool(chunks)


def atomic_write_bytes(path: str | Path, data: bytes) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(f'{target.name}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp')
    try:
        tmp.write_bytes(data)
        os.replace(tmp, target)
    except BaseException:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


# --------------------------------------------------------------------------- #
# errors
# --------------------------------------------------------------------------- #
def err_status(exc: BaseException) -> int | None:
    status = getattr(exc, 'status', None)
    if isinstance(status, int):
        return status
    status_code = getattr(exc, 'status_code', None)
    return status_code if isinstance(status_code, int) else None


def is_block_like(exc: BaseException) -> bool:
    """403 handshake blocks and mid-handshake connection drops (code 1006)."""
    if err_status(exc) == 403:
        return True
    if type(exc).__name__ in ('ConnectionClosedBeforeAudio', 'NoAudioReceived'):
        return True
    if getattr(exc, 'close_code', None) == 1006:
        return True
    try:
        if '1006' in str(exc):
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def describe_error(exc: BaseException) -> str:
    status = err_status(exc)
    try:
        raw_text = str(exc)
    except Exception:  # noqa: BLE001 - some aiohttp errors cannot render a URL
        raw_text = ''
    text = re.sub(r'\s+', ' ', raw_text).strip()[:180]
    prefix = f'HTTP {status} ' if status else ''
    if not text:
        return f'{prefix}{type(exc).__name__}'
    return f'{prefix}{type(exc).__name__}: {text}'


def retry_delay(exc: BaseException, attempt: int, base: float) -> float:
    if err_status(exc) == 429:
        headers = getattr(exc, 'headers', None)
        if headers is not None:
            retry_after = None
            try:
                retry_after = headers.get('Retry-After')
                if retry_after is None:
                    retry_after = headers.get('retry-after')
            except Exception:  # noqa: BLE001
                retry_after = None
            if retry_after:
                try:
                    return max(0.0, min(60.0, float(retry_after)))
                except (TypeError, ValueError):
                    pass
    delay = min(MAX_RETRY_DELAY, float(base) * (2 ** (attempt - 1)))
    return delay * random.uniform(0.7, 1.3)


_TRANSIENT_NAMES = frozenset({
    'ConnectionClosedBeforeAudio', 'NoAudioReceived', 'IncompleteAudio',
    'WebSocketError', 'ClientError', 'ClientConnectionError',
    'ClientConnectorError', 'ServerDisconnectedError', 'ClientPayloadError',
    'ClientOSError', 'TimeoutError', 'CancelledError', 'ChunkCancelledError',
})


def _is_transient_failure(exc: BaseException) -> bool:
    """True when a chunk failure is a passing service/network condition."""
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if err_status(current) in (403, 429):
            return True
        if is_block_like(current):
            return True
        names = {cls.__name__ for cls in type(current).__mro__}
        if names & _TRANSIENT_NAMES:
            return True
        if isinstance(current, (asyncio.TimeoutError, TimeoutError, ConnectionError, OSError)):
            return True
        current = current.__cause__ or current.__context__
    return False


# --------------------------------------------------------------------------- #
# synthesis
# --------------------------------------------------------------------------- #
class NoAudioReceived(RuntimeError):
    """The service stream ended without any audio bytes."""


async def stream_once(text: str, args: argparse.Namespace,
                      connector: Any | None) -> bytes:
    """One attempt for one chunk.

    ``connector`` (when provided) is the shared SOCKS5 connector. ``proxy=`` is
    never passed alongside it; direct mode passes neither.
    """
    options = normalize_options(args)
    kwargs: dict[str, Any] = dict(
        voice=options.voice,
        rate=options.rate,
        pitch=options.pitch,
        volume=options.volume,
        connect_timeout=15,
        receive_timeout=90,
        max_retries=0,  # our own retry loop handles 403/429 with backoff
    )
    if connector is not None:
        kwargs['connector'] = connector

    tts = _load_edge_tts()
    communicate = tts.Communicate(text, **kwargs)
    audio = bytearray()
    async for chunk in communicate.stream():
        if chunk.get('type') == 'audio':
            data = chunk.get('data') or b''
            if data:
                audio.extend(data)
    if not audio:
        raise NoAudioReceived('service returned no audio')
    return bytes(audio)


async def _reconnect_guard() -> asyncio.Lock:
    """A lock per running event loop, so repeated asyncio.run() calls are safe."""
    global _reconnect_lock, _reconnect_loop
    loop = asyncio.get_running_loop()
    if _reconnect_lock is None or _reconnect_loop is not loop:
        _reconnect_lock = asyncio.Lock()
        _reconnect_loop = loop
    return _reconnect_lock


def reset_warp_reconnect_state() -> None:
    """Forget the reconnect cooldown/lock (used by callers and tests)."""
    global _reconnect_lock, _reconnect_loop, _last_reconnect
    _reconnect_lock = None
    _reconnect_loop = None
    _last_reconnect = 0.0


async def maybe_reconnect_warp(args: argparse.Namespace, stats: dict,
                                note: dict[str, str] | None = None) -> bool:
    global _last_reconnect
    options = normalize_options(args)
    lock = await _reconnect_guard()
    async with lock:
        now = time.monotonic()
        if now - _last_reconnect < RECONNECT_COOLDOWN:
            if note is not None:
                note['error'] = 'WARP reconnect skipped (cooldown still active)'
            return False
        cli = find_warp_cli()
        if not cli:
            message = ('WARP reconnect unavailable: warp-cli was not found. '
                       'Open Cloudflare One Client -> Connected -> Mode = Local proxy, '
                       'click Disconnect then Connect manually, and rerun '
                       '(finished chunks are cached).')
            _log(options, message)
            if note is not None:
                note['error'] = message
            return False
        _log(options, '403/block persists — reconnecting WARP to get a fresh egress IP ...')
        await _run_cli(cli, 'disconnect')
        await asyncio.sleep(2.0)
        await _run_cli(cli, 'connect')
        ok = False
        loc = None
        last_trace_error: BaseException | None = None
        for _ in range(RECONNECT_POLL_ATTEMPTS):
            await asyncio.sleep(RECONNECT_POLL_INTERVAL)
            try:
                trace = await trace_through(options.proxy)
            except Exception as exc:  # noqa: BLE001
                last_trace_error = exc
                continue
            if trace.get('warp') == 'on':
                ok = True
                loc = trace.get('loc')
                break
        if not ok:
            # Make sure WARP is left connected (not stranded disconnected) even
            # when trace verification timed out.
            await _run_cli(cli, 'connect')
            if last_trace_error is not None:
                _log(options, f'WARP trace after reconnect failed: {describe_error(last_trace_error)}')
        _last_reconnect = time.monotonic()
        stats['reconnects'] = stats.get('reconnects', 0) + 1
        _log(options, f"WARP reconnect {'OK' if ok else 'FAILED'}"
             + (f' (egress loc={loc})' if ok else ''))
        return ok


def _notify_rate_limit(args: argparse.Namespace, seconds: float) -> None:
    callback = getattr(args, 'on_rate_limited', None)
    if callback is None:
        return
    try:
        callback(seconds)
    except Exception:  # noqa: BLE001 - progress callback must not break synthesis
        pass


async def _stream_guarded(text: str, options: argparse.Namespace, connector: Any | None,
                          owner_task: asyncio.Task[Any] | None) -> bytes:
    """Stream one chunk, treating a transport's own task cancellation as retryable.

    aiohttp/async-timeout can cancel the current task on a timeout race and leak
    the CancelledError instead of TimeoutError. Only cancellation of the owning
    synthesis task is a real stop; anything else is a dropped connection.
    """
    try:
        return await stream_once(text, options, connector)
    except asyncio.CancelledError as exc:
        current = asyncio.current_task()
        if (owner_task is not None and owner_task is not current
                and not owner_task.cancelling()):
            if current is not None:
                uncancel = getattr(current, 'uncancel', None)
                if callable(uncancel):
                    try:
                        uncancel()
                    except Exception:  # noqa: BLE001
                        pass
            raise ChunkCancelledError(
                'connection attempt was cancelled before audio arrived'
            ) from exc
        raise


async def synth_chunk(idx: int, total: int, text: str, args: argparse.Namespace,
                      connector: Any | None, sem: asyncio.Semaphore,
                      stats: dict, owner_task: asyncio.Task[Any] | None = None) -> bytes:
    options = normalize_options(args)
    cache_path = _cache_path(options, text)
    if not options.no_cache and cache_path.is_file() and cache_path.stat().st_size > 0:
        stats['cached'] = stats.get('cached', 0) + 1
        _log(options, f'[{idx}/{total}] cache hit')
        return cache_path.read_bytes()

    def save(audio: bytes) -> None:
        if options.no_cache:
            return
        try:
            atomic_write_bytes(cache_path, audio)
        except OSError as exc:
            # A full/read-only cache only costs a repeat request later.
            _log(options, f'[{idx}/{total}] cache write skipped: {describe_error(exc)}')

    async with sem:
        last_exc: BaseException | None = None
        for attempt in range(1, options.retries + 1):
            started = time.perf_counter()
            try:
                audio = await _stream_guarded(text, options, connector, owner_task)
                if not audio:
                    raise NoAudioReceived('service returned no audio')
                save(audio)
                stats['net'] = stats.get('net', 0) + 1
                _notify_rate_limit(options, 0.0)
                _log(options, f'[{idx}/{total}] ok  {len(audio) / 1024:.0f} KB in '
                     f'{time.perf_counter() - started:.1f}s')
                return audio
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                stats['retries'] = stats.get('retries', 0) + 1
                if attempt >= options.retries:
                    break
                delay = retry_delay(exc, attempt, options.retry_base)
                _notify_rate_limit(options, delay)
                _log(options, f'[{idx}/{total}] attempt {attempt}/{options.retries} failed '
                     f'({describe_error(exc)}) — retry in {delay:.1f}s')
                await asyncio.sleep(delay)

        # Persistent failure: one WARP reconnect attempt for 403-type blocks
        # and connections dropped before any audio (close code 1006).
        reconnect_note = ''
        if (last_exc is not None and is_block_like(last_exc) and options.reconnect
                and not options.no_proxy and options.proxy
                and stats.get('reconnects', 0) < options.max_reconnects):
            note: dict[str, str] = {}
            if await maybe_reconnect_warp(options, stats, note=note):
                try:
                    audio = await _stream_guarded(text, options, connector, owner_task)
                    if not audio:
                        raise NoAudioReceived('service returned no audio')
                    save(audio)
                    stats['net'] = stats.get('net', 0) + 1
                    _notify_rate_limit(options, 0.0)
                    _log(options, f'[{idx}/{total}] ok after WARP reconnect '
                         f'({len(audio) / 1024:.0f} KB)')
                    return audio
                except Exception as exc:  # noqa: BLE001
                    last_exc = exc
            elif note.get('error'):
                reconnect_note = f' ({note["error"]})'

        raise RuntimeError(f'{describe_error(last_exc)}{reconnect_note}') from last_exc


async def _run_core(args: argparse.Namespace, chunks: list[str], *,
                    announce: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Synthesize all chunks and return (joined_audio, stats) without exiting."""
    options = normalize_options(args)
    total = len(chunks)
    if not total:
        raise EdgeWarpError('input text is empty')
    started = time.perf_counter()
    if announce:
        _log(options, f'edge-tts {edge_tts_version()} | voice={options.voice} | '
             f'chunks={total} | concurrency={options.concurrency} | '
             f"{'direct' if options.no_proxy else 'proxy=' + options.proxy}")

    all_cached = chunks_all_cached(chunks, options)
    connector = None
    if not options.no_proxy and options.proxy and not all_cached:
        # One shared connector per run; limit = concurrency * 2 + 4.
        connector = make_connector(options.proxy, options.concurrency * 2 + 4)

    sem = asyncio.Semaphore(options.concurrency)
    stats: dict[str, Any] = {'cached': 0, 'net': 0, 'retries': 0, 'reconnects': 0}
    try:
        owner_task = asyncio.current_task()
        tasks = [
            asyncio.create_task(synth_chunk(i, total, chunk, options, connector, sem, stats, owner_task))
            for i, chunk in enumerate(chunks, 1)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if connector is not None:
            try:
                await connector.close()
            except Exception:  # noqa: BLE001
                pass

    failures = [
        (i, result) for i, result in enumerate(results, 1)
        if isinstance(result, BaseException)
    ]
    if failures:
        raise EdgeWarpSynthesisError(failures, total)
    audio = b''.join(results)  # type: ignore[arg-type]
    stats['elapsed'] = time.perf_counter() - started
    stats['chunks'] = total
    stats['bytes'] = len(audio)
    return audio, stats


async def run_synth(args: argparse.Namespace, chunks: list[str]) -> None:
    """CLI synthesis path: preflight, synthesize chunks, write output atomically."""
    options = normalize_options(args)
    if not options.no_proxy and options.proxy and not chunks_all_cached(chunks, options):
        require_warp_proxy(options.proxy)
    try:
        audio, stats = await _run_core(options, chunks, announce=True)
    except EdgeWarpSynthesisError as error:
        for index, exc in error.failures:
            print(f'chunk {index} FAILED: {exc}', file=sys.stderr)
        print(f'{len(error.failures)}/{error.total} chunks failed. Re-run to resume '
              f'(successful chunks are cached).', file=sys.stderr)
        sys.exit(1)

    out_path = atomic_write_bytes(options.out, audio)
    elapsed = stats['elapsed']
    _log(options, f'Saved {out_path.resolve()} ({len(audio) / 1024:.0f} KB, {elapsed:.1f}s) | '
         f"network={stats['net']} cache={stats['cached']} retries={stats['retries']} "
         f"reconnects={stats['reconnects']}")


# --------------------------------------------------------------------------- #
# voice listing
# --------------------------------------------------------------------------- #
async def list_voices_filtered(flt: str = '', *, proxy: Any = _UNSET,
                               direct: bool = False,
                               log_fn: Callable[[str], None] | None = None) -> list[dict]:
    """List Edge voices through the proxy connector with optional substring filter."""
    raw_args: dict[str, Any] = {'no_proxy': bool(direct)}
    if proxy is not _UNSET:
        raw_args['proxy'] = proxy
    if log_fn is not None:
        raw_args['log_fn'] = log_fn
    options = normalize_options(raw_args)
    if not options.no_proxy and options.proxy:
        ensure_proxy_available(options.proxy)

    connector = None
    if not options.no_proxy and options.proxy:
        connector = make_connector(options.proxy, 4)
    tts = _load_edge_tts()
    try:
        if connector is not None:
            voices = await tts.list_voices(connector=connector)
        else:
            voices = await tts.list_voices()
    finally:
        if connector is not None:
            try:
                await connector.close()
            except Exception:  # noqa: BLE001
                pass

    needle = (flt or '').lower()
    rows: list[dict] = []
    for item in voices or []:
        short_name = str(item.get('ShortName') or '')
        locale = str(item.get('Locale') or '')
        gender = str(item.get('Gender') or '')
        if (not needle
                or needle in short_name.lower()
                or needle in locale.lower()
                or needle in gender.lower()):
            rows.append(item)
    rows.sort(key=lambda item: str(item.get('ShortName') or ''))
    return rows


async def run_list_voices(args: argparse.Namespace, flt: str) -> None:
    options = normalize_options(args)
    rows = await list_voices_filtered(
        flt, proxy=options.proxy, direct=options.no_proxy,
        log_fn=getattr(options, 'log_fn', None),
    )
    for voice in rows:
        print(f"{voice.get('ShortName', ''):<34} {voice.get('Gender', ''):<7} "
              f"{voice.get('Locale', '')}")
    _log(options, f'{len(rows)} voice(s)')


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #
async def run_check(args: argparse.Namespace) -> None:
    ver = edge_tts_version()
    log(f'edge-tts: {ver}')
    if _ver_tuple(ver) < (7, 3):
        log('WARNING: edge-tts < 7.3 uses the old token and will get 403. '
            'Run: pip install -U edge-tts')

    no_proxy = bool(getattr(args, 'no_proxy', False))
    proxy_arg = getattr(args, 'proxy', _UNSET)
    proxy = None if no_proxy else resolve_proxy(proxy_arg)
    if proxy is None:
        log('mode: direct (proxy disabled)')
        return

    log(f'proxy: {proxy}')
    host, port = proxy_host_port(proxy)
    if not proxy_port_open(proxy):
        log(f'local proxy {host}:{port}: CLOSED')
        log('Open Cloudflare One Client -> Connected, Mode = Local proxy.')
        sys.exit(2)
    log(f'local proxy {host}:{port}: open')

    try:
        trace = await trace_through(proxy)
    except Exception as exc:  # noqa: BLE001
        log(f'trace request failed: {describe_error(exc)}')
        sys.exit(3)
    log(f"egress: warp={trace.get('warp')} loc={trace.get('loc')} "
        f"colo={trace.get('colo')} ip={trace.get('ip')}")
    if trace.get('warp') != 'on':
        log('WARNING: traffic is not egressing via WARP (warp != on). '
            'Check the app is Connected in Local proxy mode.')
        sys.exit(3)
    log('OK: WARP local proxy is ready for Edge TTS.')


async def check_warp_status(*, proxy: Any = _UNSET, direct: bool = False) -> dict[str, Any]:
    """Non-exiting check used by the API: returns structured status details."""
    ver = edge_tts_version()
    result: dict[str, Any] = {
        'ok': False,
        'exit_code': 0,
        'engine': ENGINE_ID,
        'name': NAME,
        'edge_tts_version': ver,
        'aiohttp_socks_version': aiohttp_socks_version(),
        'mode': 'direct' if direct else 'proxy',
        'proxy': None,
        'proxy_open': None,
        'trace': None,
        'warp': None,
        'warp_on': False,
        'loc': None,
        'colo': None,
        'ip': None,
        'error': None,
    }
    if direct:
        result['ok'] = True
        return result
    resolved = resolve_proxy(proxy)
    if resolved is None:
        result['mode'] = 'direct'
        result['ok'] = True
        return result
    result['proxy'] = resolved
    host, port = proxy_host_port(resolved)
    result['host'] = host
    result['port'] = port
    if not proxy_port_open(resolved):
        result['proxy_open'] = False
        result['exit_code'] = 2
        result['error'] = _proxy_closed_message(resolved)
        return result
    result['proxy_open'] = True
    try:
        trace = await trace_through(resolved)
    except Exception as exc:  # noqa: BLE001
        result['exit_code'] = 3
        result['error'] = f'trace request failed: {describe_error(exc)}'
        return result
    result['trace'] = trace
    result['warp'] = trace.get('warp')
    result['loc'] = trace.get('loc')
    result['colo'] = trace.get('colo')
    result['ip'] = trace.get('ip')
    if trace.get('warp') != 'on':
        result['exit_code'] = 3
        result['error'] = ('traffic is not egressing via WARP (warp != on). '
                           'Check Cloudflare One Client is Connected in Local proxy mode.')
        return result
    result['warp_on'] = True
    result['ok'] = True
    return result


# --------------------------------------------------------------------------- #
# Engine class (same interface as EdgeTTSProvider)
# --------------------------------------------------------------------------- #
class EdgeWarpProvider(TextToSpeechProvider):
    """Edge TTS through Cloudflare One Client's local proxy (engine id: edge_warp)."""

    engine_id = ENGINE_ID
    name = NAME

    def __init__(
        self,
        *,
        proxy: Any = _UNSET,
        direct: bool = False,
        no_proxy: bool | None = None,
        concurrency: int | None = None,
        cache_dir: str | os.PathLike[str] | None = None,
        chunk_chars: int | None = None,
        max_chunk_chars: int | None = None,
        retries: int | None = None,
        retry_base: float | None = None,
        use_cache: bool | None = None,
        reconnect: bool | None = None,
        max_reconnects: int | None = None,
        rate: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        log_fn: Callable[[str], None] | None = None,
    ) -> None:
        self.proxy = proxy
        self.direct = bool(direct or no_proxy)
        self.concurrency = concurrency
        self.cache_dir = cache_dir
        self.chunk_chars = chunk_chars if chunk_chars is not None else max_chunk_chars
        self.retries = retries
        self.retry_base = retry_base
        self.use_cache = use_cache
        self.reconnect = reconnect
        self.max_reconnects = max_reconnects
        self.rate = rate
        self.pitch = pitch
        self.volume = volume
        self.log_fn = log_fn

    def _build_args(self, text: str, voice: str, output_path: str, language: str,
                    *, rate: str | None, pitch: str | None, volume: str | None,
                    max_chunk_chars: int | None, on_rate_limited: Callable[[float], None] | None,
                    voice_lock: Any | None,
                    overrides: dict[str, Any] | None = None) -> argparse.Namespace:
        if voice_lock is not None:
            selected_voice = voice_lock.voice_id
        else:
            selected_voice = EdgeTTSProvider._select_voice(voice or 'auto', language)
        if not _text_speakable(text, language, selected_voice):
            raise EdgeTTSProvider._unspeakable(text, language)
        try:
            EdgeTTSProvider._require_voice_for(voice or selected_voice, language)
        except SpeechUnavailableError as error:
            raise SpeechUnavailableError(f'{NAME}: {error}') from error

        data: dict[str, Any] = {
            'voice': selected_voice,
            'out': str(output_path),
            'direct': self.direct,
        }
        if self.proxy is not _UNSET:
            data['proxy'] = self.proxy
        if self.concurrency is not None:
            data['concurrency'] = self.concurrency
        if self.cache_dir is not None:
            data['cache_dir'] = self.cache_dir
        chunk_limit = max_chunk_chars if max_chunk_chars is not None else self.chunk_chars
        if chunk_limit is not None:
            data['chunk_chars'] = chunk_limit
        if self.retries is not None:
            data['retries'] = self.retries
        if self.retry_base is not None:
            data['retry_base'] = self.retry_base
        if self.use_cache is not None:
            data['no_cache'] = not self.use_cache
        if self.reconnect is not None:
            data['reconnect'] = self.reconnect
        if self.max_reconnects is not None:
            data['max_reconnects'] = self.max_reconnects
        if rate is not None:
            data['rate'] = rate
        elif self.rate is not None:
            data['rate'] = self.rate
        if pitch is not None:
            data['pitch'] = pitch
        elif self.pitch is not None:
            data['pitch'] = self.pitch
        if volume is not None:
            data['volume'] = volume
        elif self.volume is not None:
            data['volume'] = self.volume
        if on_rate_limited is not None:
            data['on_rate_limited'] = on_rate_limited
        if self.log_fn is not None:
            data['log_fn'] = self.log_fn
        # Per-call engine options override constructor defaults.
        for key in (
            'proxy', 'direct', 'no_proxy', 'concurrency', 'cache_dir',
            'chunk_chars', 'max_chunk_chars', 'retries', 'retry_base',
            'use_cache', 'no_cache', 'reconnect', 'max_reconnects', 'log_fn',
        ):
            if overrides and key in overrides and overrides[key] is not None:
                data[key] = overrides[key]
        return normalize_options(data)

    async def synthesize(
        self,
        text: str,
        voice: str,
        output_path: str,
        language: str = 'English',
        *,
        rate: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        normalize_loudness: bool = False,
        target_lufs: float | None = None,
        max_chunk_chars: int | None = None,
        on_rate_limited: Callable[[float], None] | None = None,
        voice_lock: Any | None = None,
        **options: Any,
    ) -> dict:
        """Synthesize ``text`` into ``output_path`` through the WARP proxy.

        Mirrors EdgeTTSProvider.synthesize's contract: writes an MP3 clip and
        returns {provider, voice, text, output, status}. Rate-limited failures
        raise SpeechRateLimitedError (so the dub smart-waits), a closed local
        proxy raises WarpProxyUnavailableError with setup instructions.
        """
        del normalize_loudness, target_lufs  # same knobs as Edge are accepted
        options_args = self._build_args(
            text, voice, output_path, language,
            rate=rate, pitch=pitch, volume=volume,
            max_chunk_chars=max_chunk_chars,
            on_rate_limited=on_rate_limited, voice_lock=voice_lock,
            overrides=options,
        )
        chunks = split_chunks(text, options_args.chunk_chars)
        if not chunks:
            raise ValueError(f'{NAME} needs non-empty text.')

        if (not options_args.no_proxy and options_args.proxy
                and not chunks_all_cached(chunks, options_args)):
            ensure_proxy_available(options_args.proxy)

        try:
            audio, stats = await _run_core(options_args, chunks, announce=False)
        except EdgeWarpSynthesisError as error:
            message = f'{NAME} failed: {error}'
            if error.transient:
                raise SpeechRateLimitedError(message) from error
            raise RuntimeError(message) from error

        if not audio:
            raise SpeechUnavailableError(
                f'{NAME} produced no audible audio for {language} ({options_args.voice}).'
            )
        atomic_write_bytes(output_path, audio)
        return {
            'provider': NAME,
            'engine_id': ENGINE_ID,
            'id': ENGINE_ID,
            'voice': options_args.voice,
            'text': text,
            'output': str(output_path),
            'status': 'ok',
            'cached': stats.get('cached', 0),
            'network': stats.get('net', 0),
            'retries': stats.get('retries', 0),
            'reconnects': stats.get('reconnects', 0),
        }


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description='Edge TTS through Cloudflare One Client (WARP) local proxy.')
    p.add_argument('text', nargs='?', help='text to speak (or use --file)')
    p.add_argument('-f', '--file', help='read UTF-8 text from a file')
    p.add_argument('-v', '--voice', default=DEFAULT_VOICE)
    p.add_argument('-o', '--out', default='out.mp3')
    p.add_argument('--rate', default='+0%', help='e.g. +10%% or -5%%')
    p.add_argument('--pitch', default='+0Hz')
    p.add_argument('--volume', default='+0%')
    p.add_argument('--proxy', default=os.environ.get('WARP_PROXY') or default_proxy() or 'direct',
                   help=f'local proxy URL (default {DEFAULT_PROXY})')
    p.add_argument('--no-proxy', action='store_true', help='connect directly (fallback mode)')
    p.add_argument('--concurrency', type=int, default=DEFAULT_CONCURRENCY,
                   help=f'transport concurrency, 1-{MAX_CONCURRENCY} (default {DEFAULT_CONCURRENCY})')
    p.add_argument('--chunk-chars', type=int, default=DEFAULT_CHUNK_CHARS)
    p.add_argument('--retries', type=int, default=DEFAULT_RETRIES,
                   help='attempts per chunk before giving up (default 5)')
    p.add_argument('--retry-base', type=float, default=DEFAULT_RETRY_BASE,
                   help='base backoff seconds (doubles each attempt)')
    p.add_argument('--cache-dir', default=None,
                   help=f'chunk cache directory (default {DEFAULT_CACHE_DIR})')
    p.add_argument('--no-cache', action='store_true')
    p.add_argument('--no-reconnect', dest='reconnect', action='store_false',
                   help='do not auto-reconnect WARP on persistent 403/1006')
    p.add_argument('--max-reconnects', type=int, default=DEFAULT_MAX_RECONNECTS,
                   help='max WARP reconnects per run (default 2)')
    p.add_argument('--check', action='store_true',
                   help='check WARP local proxy and exit')
    p.add_argument('--list-voices', nargs='?', const='', metavar='FILTER',
                   help='list voices, optional substring filter (e.g. km-KH)')
    return p


def main(argv: list[str] | None = None) -> None:
    try:
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
    except Exception:  # noqa: BLE001
        pass

    parser = build_parser()
    args = parser.parse_args(argv)
    args.concurrency = clamp_concurrency(args.concurrency)

    if args.check:
        asyncio.run(run_check(args))
        return

    if args.list_voices is not None:
        options = normalize_options(args)
        if not options.no_proxy and options.proxy:
            require_warp_proxy(options.proxy)
        asyncio.run(run_list_voices(options, args.list_voices))
        return

    if args.file:
        try:
            text = Path(args.file).read_text(encoding='utf-8-sig')
        except OSError as exc:
            parser.error(f'cannot read {args.file}: {exc}')
        except UnicodeDecodeError as exc:
            parser.error(f'{args.file} is not valid UTF-8: {exc}')
    elif args.text:
        text = args.text
    else:
        parser.error('provide TEXT or --file FILE (or use --check / --list-voices)')

    chunks = split_chunks(text, max(100, args.chunk_chars))
    if not chunks:
        parser.error('input text is empty')

    options = normalize_options(args)
    if (not options.no_proxy and options.proxy
            and not chunks_all_cached(chunks, options)):
        require_warp_proxy(options.proxy)

    try:
        asyncio.run(run_synth(options, chunks))
    except KeyboardInterrupt:
        print('\nInterrupted. Re-run to resume (cached chunks are reused).',
              file=sys.stderr)
        sys.exit(130)


if __name__ == '__main__':
    main()
