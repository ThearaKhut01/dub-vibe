"""Edge TTS (WARP) — Edge TTS through Cloudflare One Client's local proxy.

A NEW, separate TTS engine (id ``edge_warp``, display name ``Edge TTS (WARP)``)
that leaves the existing direct Edge TTS engine untouched. It is a port of the
standalone Edge-TTS-over-WARP reference implementation with these properties:

  * SOCKS5 through the WARP "Local proxy" mode (default 127.0.0.1:40000,
    remote DNS via ``rdns=True``), overridable with ``WARP_PROXY``, a config
    file (``data/edge_warp.json``) or engine/CLI options. Direct mode is also
    supported (``--no-proxy`` / ``EdgeWarpProvider(direct=True)``).
  * Smart egress pool: ``proxies`` in ``data/edge_warp.json`` or
    ``EDGE_WARP_PROXIES`` (comma/newline list, optional ``label=url``) gives
    several WARP/proxy egresses. Each egress gets one shared
    ``aiohttp_socks.ProxyConnector`` per run and its own concurrency cap
    (``per_egress_concurrency``). Lines are rotated LRU, a throttled/dropped
    egress is cooled down and the same chunk retries on the next healthy one;
    cooldowns persist to ``data/edge_warp_egress_state.json``. A pool of one is
    the classic single-WARP behaviour.
  * ``edge_tts.Communicate(..., connector=..., connect_timeout=15,
    receive_timeout=90, max_retries=0)`` is called per chunk through that
    connector. ``proxy=`` is never passed alongside the connector.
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
import contextvars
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
import threading
import time
import uuid
from dataclasses import dataclass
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
        _audio_has_sound,
        _cut_mp3,
        _dedupe_edge_lines,
        _line_split_seconds,
        _text_speakable,
        get_app_root,
        get_storage_dir,
        is_khmer_edge_voice,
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
        _audio_has_sound,
        _cut_mp3,
        _dedupe_edge_lines,
        _line_split_seconds,
        _text_speakable,
        get_app_root,
        get_storage_dir,
        is_khmer_edge_voice,
    )

try:
    from . import edge_bridge
except ImportError:  # pragma: no cover - direct script path
    from app import edge_bridge  # type: ignore[no-redef]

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
SHARED_CONNECTOR_LIMIT = 32
DEFAULT_PER_EGRESS_CONCURRENCY = 3
MAX_PER_EGRESS_CONCURRENCY = 8
DEFAULT_EGRESS_STAGGER_SECONDS = 0.20
MAX_EGRESS_STAGGER_SECONDS = 2.0
EGRESS_STAGGER_ENV = 'EDGE_WARP_EGRESS_STAGGER_MS'
EGRESS_STATE_FILENAME = 'edge_warp_egress_state.json'
COOLDOWN_403_429_SECONDS = 10 * 60
COOLDOWN_1006_SECONDS = 5 * 60
COOLDOWN_TRANSIENT_SECONDS = 60
TRACE_URL = 'https://www.cloudflare.com/cdn-cgi/trace'
WARP_CLI_FALLBACK = r'C:\Program Files\Cloudflare\Cloudflare WARP\warp-cli.exe'
CONFIG_ENV = 'EDGE_WARP_CONFIG'

_UNSET = object()
# Keep module-level globals with the reference names so tests and callers can
# reset the reconnect state between runs.
_reconnect_lock: asyncio.Lock | None = None
_reconnect_loop: asyncio.AbstractEventLoop | None = None
_last_reconnect = 0.0
# Voices observed to return no WordBoundary timings (or repeatedly fail cut
# alignment) over WARP stop getting batched and go straight to 1-by-1.
_WARP_VOICES_WITHOUT_WORD_TIMINGS: set[str] = set()
_WARP_UNALIGNED_STREAK: dict[str, int] = {}
_WARP_UNALIGNED_STREAK_LIMIT = 2


def resolve_egress_stagger_seconds() -> float:
    """Minimum gap between opening two sockets on the same WARP egress IP."""
    raw = os.environ.get(EGRESS_STAGGER_ENV, '').strip()
    if raw:
        try:
            ms = float(raw)
        except ValueError:
            ms = DEFAULT_EGRESS_STAGGER_SECONDS * 1000.0
        return max(0.0, min(MAX_EGRESS_STAGGER_SECONDS, ms / 1000.0))
    return DEFAULT_EGRESS_STAGGER_SECONDS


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


class AllEgressesCoolingError(ConnectionError):
    """Every egress in the WARP pool is in cooldown right now."""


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


def clamp_per_egress_concurrency(value: Any) -> int:
    try:
        number = int(value)
    except (TypeError, ValueError):
        number = DEFAULT_PER_EGRESS_CONCURRENCY
    return max(1, min(MAX_PER_EGRESS_CONCURRENCY, number))


@dataclass(frozen=True)
class WarpEgress:
    """One egress path for Edge TTS: a proxy URL, Chrome bridge, or direct."""

    label: str
    proxy: str | None
    bridge: bool = False

    @property
    def is_direct(self) -> bool:
        return self.proxy is None and not self.bridge

    @property
    def is_bridge(self) -> bool:
        return self.bridge

    @property
    def key(self) -> str:
        return self.proxy or 'direct'


def _as_bridge_proxy(token: str) -> str | None:
    low = token.strip().lower()
    if low in ('bridge', 'chrome-bridge', 'chrome_bridge', 'bridge://'):
        return edge_bridge.BRIDGE_SPEC
    if low.startswith('bridge://'):
        return edge_bridge.BRIDGE_SPEC
    return None


def parse_egress_specs(raw: Any) -> list[WarpEgress]:
    """Parse proxy specs (str or list) into unique WarpEgress entries.

    A token is ``url``, ``label=url``, or a dict with ``label`` and
    ``proxy``/``url``. ``direct``/``none``/``off`` adds a direct egress.
    ``chrome-bridge`` / ``bridge://chrome`` adds the Chrome VPN bridge egress.
    """
    if isinstance(raw, str):
        items: list[Any] = [tok.strip() for tok in re.split(r'[,\r\n]+', raw) if tok.strip()]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        items = []
    entries: list[WarpEgress] = []
    seen: set[str] = set()
    for index, item in enumerate(items, 1):
        if isinstance(item, dict):
            label = str(item.get('label') or '').strip()
            proxy_raw = item.get('proxy', item.get('url'))
            token = '' if proxy_raw is None else str(proxy_raw).strip()
            if not token and item.get('bridge'):
                token = edge_bridge.BRIDGE_SPEC
        else:
            token = str(item).strip()
            label = ''
            if token and '=' in token and not token.lower().startswith(
                    ('http://', 'https://', 'socks5://', 'socks5h://', 'socks4://', 'socks4a://',
                     'bridge://')):
                label, token = token.split('=', 1)
                label, token = label.strip(), token.strip()
        if not token and not label:
            continue
        low = token.lower()
        bridge_proxy = _as_bridge_proxy(token) if token else None
        if bridge_proxy:
            proxy: str | None = bridge_proxy
            bridge = True
            label = label or edge_bridge.BRIDGE_LABEL
            key = bridge_proxy
        elif low in ('', 'direct', 'none', 'off'):
            proxy = None
            bridge = False
            label = label or 'direct'
            key = 'direct'
        else:
            proxy = normalize_proxy(token)
            bridge = False
            label = label or f'warp-{index}'
            key = proxy
        if key in seen:
            continue
        seen.add(key)
        entries.append(WarpEgress(label=label, proxy=proxy, bridge=bridge))
    return entries


def _active_pool() -> 'WarpEgressPool | None':
    return _WARP_POOL


def resolve_egress_list(proxy: Any = _UNSET, *, direct: bool = False) -> list[WarpEgress]:
    """Resolve the WARP egress pool from explicit option, env, config, or default.

    Order of precedence: explicit option > EDGE_WARP_PROXIES / WARP_PROXIES >
    WARP_PROXY / EDGE_WARP_PROXY > data/edge_warp.json > default single WARP.
    """
    if direct:
        return [WarpEgress('direct', None)]
    if isinstance(proxy, str) and proxy.strip():
        parsed = parse_egress_specs(proxy)
        return parsed or [WarpEgress('direct', None)]
    if isinstance(proxy, (list, tuple)) and proxy:
        parsed = parse_egress_specs(proxy)
        return parsed or [WarpEgress('direct', None)]

    for env_name in ('EDGE_WARP_PROXIES', 'WARP_PROXIES'):
        raw = os.environ.get(env_name)
        if raw and raw.strip():
            parsed = parse_egress_specs(raw)
            if parsed:
                return parsed

    env = os.environ.get('WARP_PROXY') or os.environ.get('EDGE_WARP_PROXY')
    if env and env.strip():
        parsed = parse_egress_specs(env.strip())
        if parsed:
            return parsed

    cfg = load_config()
    if cfg.get('direct'):
        return [WarpEgress('direct', None)]
    configured_list = cfg.get('proxies')
    if configured_list:
        parsed = parse_egress_specs(configured_list)
        if cfg.get('allow_direct') and not any(entry.is_direct for entry in parsed):
            parsed.append(WarpEgress('direct', None))
        if parsed:
            return parsed
    configured = cfg.get('proxy')
    if isinstance(configured, str) and configured.strip():
        parsed = parse_egress_specs(configured.strip())
        if parsed:
            return parsed
    return [WarpEgress('warp-1', normalize_proxy(DEFAULT_PROXY))]


def resolve_per_egress_concurrency() -> int:
    """Per-egress concurrency cap from config/env, clamped 1..8."""
    env = os.environ.get('EDGE_WARP_PER_EGRESS_CONCURRENCY')
    if env and env.strip():
        return clamp_per_egress_concurrency(env)
    cfg = load_config()
    return clamp_per_egress_concurrency(cfg.get('per_egress_concurrency', DEFAULT_PER_EGRESS_CONCURRENCY))


def configured_egress_count() -> int:
    return len(resolve_egress_list())


async def reachable_egress_count() -> int:
    """Count configured egresses that pass the same reachability check as a run session."""
    entries = resolve_egress_list()

    async def ready(entry: WarpEgress) -> bool:
        if entry.is_direct:
            return True
        if entry.is_bridge:
            return edge_bridge.bridge_available()
        return await asyncio.to_thread(proxy_port_open, entry.proxy or '')

    checks = await asyncio.gather(*(ready(entry) for entry in entries))
    return max(1, sum(1 for is_ready in checks if is_ready))


def _env_pool_override() -> str | None:
    for env_name in (
        'EDGE_WARP_PROXIES', 'WARP_PROXIES', 'WARP_PROXY', 'EDGE_WARP_PROXY',
        'EDGE_WARP_PER_EGRESS_CONCURRENCY',
    ):
        raw = os.environ.get(env_name)
        if raw is not None and raw.strip():
            return env_name
    return None


def egress_spec_string(entry: WarpEgress) -> str:
    """Serialize an egress entry for data/edge_warp.json."""
    if entry.is_bridge:
        if entry.label and entry.label != edge_bridge.BRIDGE_LABEL:
            return f'{entry.label}=chrome-bridge'
        return 'chrome-bridge'
    if entry.is_direct:
        return 'direct'
    return f'{entry.label}={entry.proxy}'


def egress_config_view() -> dict[str, Any]:
    """Current saved + resolved egress pool configuration for the UI."""
    cfg = load_config()
    env_name = _env_pool_override()
    saved_raw = cfg.get('proxies')
    saved_entries = parse_egress_specs(saved_raw) if saved_raw else []
    resolved = resolve_egress_list()
    return {
        'config_path': str(config_path()),
        'proxies': [egress_spec_string(entry) for entry in resolved],
        'saved_proxies': [
            egress_spec_string(entry) for entry in (saved_entries or resolved)
        ],
        'resolved': [
            {
                'label': entry.label,
                'proxy': entry.proxy,
                'is_bridge': entry.is_bridge,
                'is_direct': entry.is_direct,
            }
            for entry in resolved
        ],
        'per_egress_concurrency': resolve_per_egress_concurrency(),
        'env_override': env_name,
        'bridge_port': edge_bridge.bridge_port(),
    }


def save_egress_config(proxies: Any, per_egress_concurrency: Any = None) -> dict[str, Any]:
    """Persist ``proxies`` (and optional per-egress cap) to data/edge_warp.json.

    Writes atomically and leaves unrelated config keys (retries, cache_dir,
    voice, ...) untouched. Clears legacy ``direct`` / ``allow_direct`` flags so
    the saved pool list is authoritative.
    """
    entries = parse_egress_specs(proxies)
    if not entries:
        raise ValueError('At least one valid egress is required '
                         '(proxy URL, label=url, chrome-bridge, or direct).')
    path = config_path()
    cfg = load_config()
    cfg['proxies'] = [egress_spec_string(entry) for entry in entries]
    for stale in ('proxy', 'direct', 'allow_direct'):
        cfg.pop(stale, None)
    if per_egress_concurrency is not None:
        cfg['per_egress_concurrency'] = clamp_per_egress_concurrency(per_egress_concurrency)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f'{path.name}.{os.getpid()}.tmp')
    tmp_path.write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    os.replace(tmp_path, path)
    view = egress_config_view()
    view['saved'] = True
    if view.get('env_override'):
        view['notice'] = (
            f'{view["env_override"]} is set and overrides the saved pool in this process; '
            'unset it to use the saved list.'
        )
    return view


def egress_state_path() -> Path:
    env = os.environ.get('EDGE_WARP_EGRESS_STATE')
    if env and env.strip():
        return Path(env.strip()).expanduser()
    return get_storage_dir('data') / EGRESS_STATE_FILENAME


def _egress_signature(entries: list[WarpEgress] | tuple[WarpEgress, ...]) -> tuple[tuple[str, str | None], ...]:
    return tuple((entry.label, entry.proxy) for entry in entries)


def _mask_proxy_url(proxy: str | None) -> str:
    if not proxy:
        return 'direct'
    if '@' in proxy:
        scheme, rest = proxy.split('://', 1) if '://' in proxy else ('', proxy)
        return f'{scheme}://***@{rest.rsplit("@", 1)[-1]}'
    return proxy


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
    """First proxy URL of the resolved egress list, or None for direct mode."""
    if isinstance(proxy, str):
        text = proxy.strip()
        if text.lower() in ('direct', 'none', 'off'):
            return None
        if text:
            return text
    entries = resolve_egress_list()
    return next((entry.proxy for entry in entries if entry.proxy), None)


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
    raw_proxies = data.get('proxies')
    if direct:
        entries = [WarpEgress('direct', None)]
    elif (isinstance(raw_proxies, list) and raw_proxies
          and all(isinstance(item, dict) and ('proxy' in item or 'url' in item) for item in raw_proxies)):
        # Already normalized by an earlier pass: keep the full pool.
        entries = parse_egress_specs(raw_proxies) or [WarpEgress('direct', None)]
    elif (raw_proxies not in (None, '', [])
          and (proxy_value is _UNSET or proxy_value is None or proxy_value == '')):
        entries = resolve_egress_list(raw_proxies)
    else:
        entries = resolve_egress_list(proxy_value)
    first_proxy = next((entry.proxy for entry in entries if entry.proxy), None)
    no_proxy = first_proxy is None
    proxy = first_proxy or DEFAULT_PROXY
    proxies = [
        {'label': entry.label, 'proxy': entry.proxy}
        for entry in entries
    ]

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

    per_egress = data.get('per_egress_concurrency')
    if per_egress is None:
        per_egress = resolve_per_egress_concurrency()
    per_egress = clamp_per_egress_concurrency(per_egress)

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
        'proxies': proxies,
        'no_proxy': no_proxy,
        'concurrency': concurrency,
        'per_egress_concurrency': per_egress,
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


def _fresh_egress_state() -> dict[str, Any]:
    return {
        'cooldown_until': 0.0,
        'last_used': 0.0,
        'last_error': '',
        'consecutive_failures': 0,
        'total_success': 0,
        'total_failures': 0,
    }


def _failure_reason(exc: BaseException) -> tuple[str, float]:
    """Classify a chunk failure into a pool reason and cooldown seconds."""
    status = err_status(exc)
    if status in (403, 429):
        return str(status), float(COOLDOWN_403_429_SECONDS)
    if is_block_like(exc):
        return '1006', float(COOLDOWN_1006_SECONDS)
    return 'transient', float(COOLDOWN_TRANSIENT_SECONDS)


class WarpEgressPool:
    """Per-run egress pool with LRU rotation, per-egress caps and cooldowns.

    Health state (cooldown, failure counters, last error) for multi-egress
    pools is persisted atomically so a restart does not immediately hammer a
    throttled tunnel. A failed egress is only cooled when another healthy
    egress exists to take over; a single-WARP install keeps its retry/backoff
    behaviour instead of locking itself out.
    """

    def __init__(
        self,
        entries: list[WarpEgress],
        *,
        per_egress_concurrency: int | None = None,
        state_path: Path | None = None,
        stagger_seconds: float | None = None,
    ) -> None:
        self.entries = list(entries)
        if not self.entries:
            self.entries = [WarpEgress('direct', None)]
        self.per_egress_concurrency = clamp_per_egress_concurrency(
            per_egress_concurrency if per_egress_concurrency is not None
            else DEFAULT_PER_EGRESS_CONCURRENCY
        )
        self.state_path = Path(state_path) if state_path is not None else egress_state_path()
        self.stagger_seconds = (
            max(0.0, min(MAX_EGRESS_STAGGER_SECONDS, float(stagger_seconds)))
            if stagger_seconds is not None else resolve_egress_stagger_seconds()
        )
        # A single egress never rotates, so it needs no disk state; skipping it
        # also keeps standalone CLI runs and tests from writing into data/.
        self._persist = len(self.entries) > 1
        self._lock = threading.Lock()
        self._state: dict[str, dict[str, Any]] = {}
        self._in_flight: dict[str, int] = {entry.key: 0 for entry in self.entries}
        self._last_dispatch: dict[str, float] = {}
        self._wake: asyncio.Event | None = None
        self._wake_loop: asyncio.AbstractEventLoop | None = None
        self.rotation_count = 0
        self._load_state()

    def _load_state(self) -> None:
        for entry in self.entries:
            self._state.setdefault(entry.key, _fresh_egress_state())
        if not self._persist:
            return
        try:
            raw = json.loads(self.state_path.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        saved = raw.get('egresses') if isinstance(raw, dict) else None
        if not isinstance(saved, dict):
            return
        for key, item in saved.items():
            if key not in self._state or not isinstance(item, dict):
                continue
            self._state[key].update({
                'cooldown_until': float(item.get('cooldown_until') or 0.0),
                'last_used': float(item.get('last_used') or 0.0),
                'last_error': str(item.get('last_error') or ''),
                'consecutive_failures': int(item.get('consecutive_failures') or 0),
                'total_success': int(item.get('total_success') or 0),
                'total_failures': int(item.get('total_failures') or 0),
            })

    def _save_locked(self) -> None:
        if not self._persist:
            return
        try:
            self.state_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {'egresses': self._state}
            tmp = self.state_path.with_name(f'{self.state_path.name}.{os.getpid()}.tmp')
            tmp.write_text(json.dumps(payload, indent=2), encoding='utf-8')
            os.replace(tmp, self.state_path)
        except OSError as exc:
            logger.debug('[edge_warp] could not persist egress state: %s', exc)

    @staticmethod
    def _refresh_locked(st: dict[str, Any], now: float) -> None:
        if float(st.get('cooldown_until') or 0.0) and now >= float(st['cooldown_until']):
            st['cooldown_until'] = 0.0
            st['last_error'] = ''

    def _notify(self) -> None:
        event = self._wake
        if event is not None:
            try:
                event.set()
            except RuntimeError:
                pass

    async def _wait_for_change(self) -> None:
        loop = asyncio.get_running_loop()
        if self._wake is None or self._wake_loop is not loop:
            self._wake = asyncio.Event()
            self._wake_loop = loop
        self._wake.clear()
        await self._wake.wait()

    def _sync_in_flight_locked(self) -> None:
        for entry in self.entries:
            self._in_flight.setdefault(entry.key, 0)

    async def acquire(self, *, exclude: set[str] | None = None, stagger: bool = True) -> WarpEgress | None:
        """Pick the least-loaded healthy egress (LRU tiebreak) or wait for one.

        Returns None when every egress outside ``exclude`` is cooling down.
        Waits only while healthy egresses are all at their concurrency cap.
        Applies a small per-egress dispatch stagger when ``stagger=True`` so
        simultaneous sockets on the same WARP IP do not collide in the same
        millisecond and trigger Microsoft close 1006 burst drops.
        """
        skip = set(exclude or ())
        while True:
            now = time.time()
            now_mono = time.monotonic()
            wait_s = 0.0
            chosen: WarpEgress | None = None
            with self._lock:
                self._sync_in_flight_locked()
                candidates: list[tuple[int, float, int, WarpEgress]] = []
                healthy_waiting = False
                for order, entry in enumerate(self.entries):
                    if entry.key in skip or entry.label in skip:
                        continue
                    st = self._state.setdefault(entry.key, _fresh_egress_state())
                    self._refresh_locked(st, now)
                    if float(st.get('cooldown_until') or 0.0) > now:
                        continue
                    busy = self._in_flight.get(entry.key, 0)
                    if busy >= self.per_egress_concurrency:
                        healthy_waiting = True
                        continue
                    candidates.append((busy, float(st.get('last_used') or 0.0), order, entry))
                if candidates:
                    candidates.sort(key=lambda item: (item[0], item[1], item[2]))
                    chosen = candidates[0][3]
                    self._in_flight[chosen.key] = self._in_flight.get(chosen.key, 0) + 1
                    self._state[chosen.key]['last_used'] = now
                    if stagger and self.stagger_seconds > 0.0 and not chosen.is_bridge:
                        last_disp = self._last_dispatch.get(chosen.key, 0.0)
                        if last_disp > 0.0:
                            next_allowed = last_disp + self.stagger_seconds
                            wait_s = max(0.0, next_allowed - now_mono)
                            self._last_dispatch[chosen.key] = max(now_mono, next_allowed)
                        else:
                            self._last_dispatch[chosen.key] = now_mono
                    else:
                        self._last_dispatch[chosen.key] = now_mono
            if chosen is not None:
                if wait_s > 0.0:
                    try:
                        await asyncio.sleep(wait_s)
                    except BaseException:
                        self.release(chosen, success=False)
                        raise
                return chosen
            if not healthy_waiting:
                return None
            await self._wait_for_change()

    def release(self, entry: WarpEgress, *, success: bool) -> None:
        """Free an acquired egress slot without changing its health state."""
        del success
        with self._lock:
            self._in_flight[entry.key] = max(0, self._in_flight.get(entry.key, 0) - 1)
        self._notify()

    def report_success(self, entry: WarpEgress) -> None:
        now = time.time()
        with self._lock:
            self._in_flight[entry.key] = max(0, self._in_flight.get(entry.key, 0) - 1)
            st = self._state.setdefault(entry.key, _fresh_egress_state())
            had_failures = bool(st.get('consecutive_failures') or st.get('last_error')
                                or float(st.get('cooldown_until') or 0.0) > 0)
            st['consecutive_failures'] = 0
            st['last_error'] = ''
            st['cooldown_until'] = 0.0
            st['last_used'] = now
            st['total_success'] = int(st.get('total_success') or 0) + 1
            if had_failures:
                self._save_locked()
        self._notify()

    def report_failure(self, entry: WarpEgress, exc: BaseException) -> float:
        """Record a failed attempt and cool the egress when failover is possible.

        Returns the cooldown applied in seconds (0.0 when the egress stays in
        rotation because it is the only healthy one left).
        """
        now = time.time()
        reason, cooldown_s = _failure_reason(exc)
        applied = 0.0
        with self._lock:
            self._in_flight[entry.key] = max(0, self._in_flight.get(entry.key, 0) - 1)
            st = self._state.setdefault(entry.key, _fresh_egress_state())
            st['consecutive_failures'] = int(st.get('consecutive_failures') or 0) + 1
            st['total_failures'] = int(st.get('total_failures') or 0) + 1
            st['last_error'] = f'{reason}: {describe_error(exc)}'[:200]
            alternative = False
            for other in self.entries:
                if other.key == entry.key:
                    continue
                other_st = self._state.setdefault(other.key, _fresh_egress_state())
                self._refresh_locked(other_st, now)
                if float(other_st.get('cooldown_until') or 0.0) <= now:
                    alternative = True
                    break
            if alternative and cooldown_s > 0:
                st['cooldown_until'] = now + cooldown_s
                applied = cooldown_s
                self.rotation_count += 1
            self._save_locked()
        self._notify()
        return applied

    def status(self, *, now: float | None = None) -> dict[str, Any]:
        ts = time.time() if now is None else float(now)
        items: list[dict[str, Any]] = []
        ready = cooling = in_flight = total_success = total_failures = 0
        with self._lock:
            self._sync_in_flight_locked()
            for entry in self.entries:
                st = self._state.setdefault(entry.key, _fresh_egress_state())
                self._refresh_locked(st, ts)
                rem = max(0.0, float(st.get('cooldown_until') or 0.0) - ts)
                state_str = 'cooldown' if rem > 0 else 'ready'
                if rem > 0:
                    cooling += 1
                else:
                    ready += 1
                busy = int(self._in_flight.get(entry.key, 0))
                in_flight += busy
                total_success += int(st.get('total_success') or 0)
                total_failures += int(st.get('total_failures') or 0)
                items.append({
                    'label': entry.label,
                    'proxy': _mask_proxy_url(entry.proxy),
                    'is_direct': entry.is_direct,
                    'state': state_str,
                    'in_flight': busy,
                    'cooldown_remaining_s': round(rem, 1),
                    'consecutive_failures': int(st.get('consecutive_failures') or 0),
                    'total_success': int(st.get('total_success') or 0),
                    'total_failures': int(st.get('total_failures') or 0),
                    'last_error': str(st.get('last_error') or ''),
                })
        return {
            'summary': {
                'ready': ready,
                'cooldown': cooling,
                'total': len(self.entries),
                'in_flight': in_flight,
                'total_success': total_success,
                'total_failures': total_failures,
            },
            'per_egress_concurrency': self.per_egress_concurrency,
            'rotation_count': self.rotation_count,
            'egresses': items,
        }


# One shared connector per egress per dub run: every line's WSS handshake goes
# through its egress pool instead of paying SOCKS5 setup + connector teardown
# per subtitle line. The session also preflights local proxy ports once, so
# each line does not spawn another blocking socket check.
_WARP_SESSION: contextvars.ContextVar[dict[str, Any] | None] = contextvars.ContextVar(
    'edge_warp_session', default=None,
)
_WARP_POOL: WarpEgressPool | None = None
_WARP_POOL_LOCK = threading.Lock()


def warp_pool_status(*, now: float | None = None) -> dict[str, Any]:
    """Status of the active run's pool, or the configured pool when idle."""
    pool = _WARP_POOL
    if pool is None:
        entries = resolve_egress_list()
        pool = WarpEgressPool(entries, per_egress_concurrency=resolve_per_egress_concurrency())
    return pool.status(now=now)


class WarpConnectorSession:
    """Shared per-egress connectors + pool + one preflight for a whole dub run.

    Entered once by the dub endpoint. Inside the session, EdgeWarpProvider calls
    reuse the pool and connectors (closed when the block exits) and skip the
    per-line socket preflight. Outside a session every call keeps the standalone
    behaviour: create a pool/connectors, use them, close them.
    """

    def __init__(
        self,
        proxy: Any = _UNSET,
        *,
        per_egress_concurrency: int | None = None,
    ) -> None:
        self._requested_proxy = proxy
        self._requested_per_egress = per_egress_concurrency
        self.configured_entries: list[WarpEgress] = []
        self.entries: list[WarpEgress] = []
        self.proxy: str | None = None
        self.connector: Any | None = None       # first proxy connector (compat)
        self.connectors: dict[str, Any] = {}
        self.pool: WarpEgressPool | None = None
        self.per_egress_concurrency = DEFAULT_PER_EGRESS_CONCURRENCY
        self._previous_pool: WarpEgressPool | None = None
        self._token: contextvars.Token | None = None

    @staticmethod
    def _unavailable_message(entries: list[WarpEgress]) -> str:
        usable = [entry for entry in entries if not entry.is_direct]
        bridges = [entry for entry in usable if entry.is_bridge]
        proxies = [entry for entry in usable if not entry.is_bridge and entry.proxy]
        if len(usable) == 1 and bridges:
            return (
                'Chrome VPN bridge is not connected:\n'
                f'  - {bridges[0].label}: no Chrome worker on {edge_bridge.bridge_url()}\n'
                '  1. In the Edge TTS (WARP) card click "Launch Chrome bridge" (or "Start bridge").\n'
                '  2. Install Urban VPN in the opened Chrome profile and pick a country.\n'
                '  3. Wait for the bridge popup to show LIVE :20199, then try again.'
            )
        if len(usable) == 1 and proxies:
            return _proxy_closed_message(proxies[0].proxy or '')
        lines = [
            f'  - {entry.label}: {proxy_host_port(entry.proxy or "")[0]}:{proxy_host_port(entry.proxy or "")[1]}'
            for entry in proxies
        ]
        lines += [
            f'  - {entry.label}: Chrome bridge (no worker on {edge_bridge.bridge_url()})'
            for entry in bridges
        ]
        return (
            'No Edge TTS egress is reachable:\n'
            + '\n'.join(lines)
            + "\n  1. Open 'Cloudflare One Client' (WARP).\n"
            '  2. Make sure it is Connected and Mode = Local proxy.\n'
            '  3. Or launch the Chrome bridge / use direct mode (--no-proxy) / configure proxies in data/edge_warp.json.'
        )

    async def __aenter__(self) -> 'WarpConnectorSession':
        global _WARP_POOL
        configured = resolve_egress_list(self._requested_proxy)
        self.configured_entries = configured
        cap = clamp_per_egress_concurrency(
            self._requested_per_egress if self._requested_per_egress is not None
            else resolve_per_egress_concurrency()
        )
        self.per_egress_concurrency = cap

        async def port_open(entry: WarpEgress) -> bool:
            if entry.is_direct:
                return True
            if entry.is_bridge:
                # The bridge is reachable only while the local hub runs and at
                # least one Chrome extension worker is connected.
                return edge_bridge.bridge_available()
            return await asyncio.to_thread(proxy_port_open, entry.proxy or '')

        checks = list(await asyncio.gather(*(port_open(entry) for entry in configured)))
        open_entries = [entry for entry, is_open in zip(configured, checks) if is_open]
        if not open_entries:
            raise WarpProxyUnavailableError(self._unavailable_message(configured))
        self.entries = open_entries
        first_proxy = next(
            (entry.proxy for entry in open_entries if entry.proxy and not entry.is_bridge), None,
        )
        if first_proxy is None:
            first_proxy = next((entry.proxy for entry in open_entries if entry.proxy), None)
        self.proxy = first_proxy
        self.pool = WarpEgressPool(open_entries, per_egress_concurrency=cap)
        for entry in open_entries:
            if entry.proxy is None or entry.is_bridge:
                continue
            limit = (
                SHARED_CONNECTOR_LIMIT if len(open_entries) == 1
                else max(4, cap * 2 + 4)
            )
            connector = make_connector(entry.proxy, limit)
            self.connectors[entry.key] = connector
            if self.connector is None:
                self.connector = connector
        payload = {
            'entries': _egress_signature(configured),
            'pool': self.pool,
            'connectors': self.connectors,
            'per_egress_concurrency': cap,
        }
        self._token = _WARP_SESSION.set(payload)
        with _WARP_POOL_LOCK:
            self._previous_pool = _WARP_POOL
            _WARP_POOL = self.pool
        return self

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        global _WARP_POOL
        if self._token is not None:
            _WARP_SESSION.reset(self._token)
            self._token = None
        with _WARP_POOL_LOCK:
            if _WARP_POOL is self.pool:
                _WARP_POOL = self._previous_pool
        for connector in self.connectors.values():
            try:
                await connector.close()
            except Exception:  # noqa: BLE001
                pass
        self.connectors = {}
        self.connector = None
        return False


def warp_connector_session(proxy: Any = _UNSET) -> WarpConnectorSession:
    return WarpConnectorSession(proxy)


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


def require_egress_available(entries: list[WarpEgress]) -> None:
    """CLI preflight: exit(2) unless at least one configured egress is usable."""
    usable = [entry for entry in entries if not entry.is_direct]
    if not usable:
        return
    for entry in usable:
        if entry.is_bridge:
            if edge_bridge.bridge_available():
                return
        elif proxy_port_open(entry.proxy or ''):
            return
    proxies = [entry for entry in usable if not entry.is_bridge and entry.proxy]
    bridges = [entry for entry in usable if entry.is_bridge]
    if len(usable) == 1 and proxies:
        require_warp_proxy(proxies[0].proxy or '')
        return
    if len(usable) == 1 and bridges:
        print(
            f'ERROR: Chrome VPN bridge is not connected at {edge_bridge.bridge_url()}\n'
            '  1. Start the bridge from DubVibe (Edge TTS (WARP) card) or POST /api/tts/edge-warp/bridge/start.\n'
            '  2. Launch the bridge Chrome window and install Urban VPN in that profile.\n'
            '  3. Wait for the bridge popup to show LIVE, then retry.',
            file=sys.stderr,
        )
        sys.exit(2)
    listing = '\n'.join(
        f'  - {entry.label}: {proxy_host_port(entry.proxy or "")[0]}:{proxy_host_port(entry.proxy or "")[1]}'
        for entry in proxies
    )
    listing += ('\n' if listing else '') + '\n'.join(
        f'  - {entry.label}: Chrome bridge (no worker on {edge_bridge.bridge_url()})'
        for entry in bridges
    )
    print(
        f'ERROR: no Edge TTS egress is reachable:\n{listing}\n'
        "  1. Open 'Cloudflare One Client' (WARP).\n"
        '  2. Make sure it is Connected and Mode = Local proxy.\n'
        '  3. Or launch the Chrome bridge / configure proxies in data/edge_warp.json.',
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


async def stream_once_with_boundaries(
    text: str,
    args: argparse.Namespace,
    connector: Any | None,
    *,
    boundary: str = 'WordBoundary',
) -> tuple[bytes, list[tuple[int, int, str]]]:
    """One attempt for one chunk, also capturing WordBoundary/SentenceBoundary events."""
    options = normalize_options(args)
    kwargs: dict[str, Any] = dict(
        voice=options.voice,
        rate=options.rate,
        pitch=options.pitch,
        volume=options.volume,
        boundary=boundary,
        connect_timeout=15,
        receive_timeout=90,
        max_retries=0,  # our own retry loop handles 403/429 with backoff
    )
    if connector is not None:
        kwargs['connector'] = connector

    tts = _load_edge_tts()
    communicate = tts.Communicate(text, **kwargs)
    audio = bytearray()
    events: list[tuple[int, int, str]] = []
    async for chunk in communicate.stream():
        ctype = chunk.get('type')
        if ctype == 'audio':
            data = chunk.get('data') or b''
            if data:
                audio.extend(data)
        elif ctype in ('WordBoundary', 'SentenceBoundary'):
            try:
                events.append((int(chunk['offset']), int(chunk['duration']), str(chunk['text'])))
            except (KeyError, TypeError, ValueError):
                continue
    if not audio:
        raise NoAudioReceived('service returned no audio')
    return bytes(audio), events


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


def _short_pause_reason(exc: BaseException) -> str:
    """Concise error code/label for UI pause notifications (e.g. HTTP 403, close 1006)."""
    status = err_status(exc)
    if status in (403, 429) or (status is not None and status >= 400):
        return f'HTTP {status}'
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        close_code = getattr(current, 'close_code', None)
        if isinstance(close_code, int) and close_code > 0:
            return f'close {close_code}'
        text = str(current)
        if '1006' in text:
            return 'close 1006'
        if isinstance(current, (asyncio.TimeoutError, TimeoutError)):
            return 'timeout'
        if isinstance(current, ChunkCancelledError):
            return 'connection reset'
        if isinstance(current, NoAudioReceived) or type(current).__name__ == 'NoAudioReceived':
            return 'no audio'
        current = current.__cause__ or current.__context__
    return ''


def _notify_rate_limit(args: argparse.Namespace, seconds: float, reason: str = '') -> None:
    callback = getattr(args, 'on_rate_limited', None)
    if callback is None:
        return
    try:
        if getattr(callback, '_accepts_reason', False):
            callback(seconds, reason)
        else:
            callback(seconds)
    except Exception:  # noqa: BLE001 - progress callback must not break synthesis
        pass


async def _stream_guarded(text: str, options: argparse.Namespace, connector: Any | None,
                          owner_task: asyncio.Task[Any] | None, *,
                          boundary: str | None = None) -> tuple[bytes, list[tuple[int, int, str]]]:
    """Stream one chunk, treating a transport's own task cancellation as retryable.

    aiohttp/async-timeout can cancel the current task on a timeout race and leak
    the CancelledError instead of TimeoutError. Only cancellation of the owning
    synthesis task is a real stop; anything else is a dropped connection.
    """
    try:
        if boundary is not None:
            return await stream_once_with_boundaries(text, options, connector, boundary=boundary)
        return await stream_once(text, options, connector), []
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


async def _stream_via_entry(text: str, options: argparse.Namespace, entry: WarpEgress,
                            connector: Any | None,
                            owner_task: asyncio.Task[Any] | None, *,
                            boundary: str | None = None) -> tuple[bytes, list[tuple[int, int, str]]]:
    """Run one chunk attempt through the egress: bridge hub or Edge WebSocket."""
    if entry.is_bridge:
        audio = await edge_bridge.synthesize_via_bridge(
            text, options.voice, rate=options.rate, pitch=options.pitch,
            volume=options.volume,
        )
        return audio, []
    return await _stream_guarded(text, options, connector, owner_task, boundary=boundary)


def _entries_from_options(options: argparse.Namespace) -> list[WarpEgress]:
    raw = getattr(options, 'proxies', None)
    if isinstance(raw, list) and raw:
        parsed = parse_egress_specs(raw)
        if parsed:
            return parsed
    if getattr(options, 'no_proxy', False) or not getattr(options, 'proxy', None):
        return [WarpEgress('direct', None)]
    return parse_egress_specs(normalize_proxy(str(options.proxy))) or [WarpEgress('direct', None)]


async def synth_chunk(idx: int, total: int, text: str, args: argparse.Namespace,
                      pool: WarpEgressPool, connectors: dict[str, Any],
                      sem: asyncio.Semaphore,
                      stats: dict, owner_task: asyncio.Task[Any] | None = None, *,
                      boundary: str | None = None,
                      events_out: list[tuple[int, int, str]] | None = None) -> bytes:
    options = normalize_options(args)
    cache_path = _cache_path(options, text)
    if (boundary is None and not options.no_cache
            and cache_path.is_file() and cache_path.stat().st_size > 0):
        stats['cached'] = stats.get('cached', 0) + 1
        _log(options, f'[{idx}/{total}] cache hit')
        return cache_path.read_bytes()

    def save(audio: bytes) -> None:
        if options.no_cache or boundary is not None:
            return
        try:
            atomic_write_bytes(cache_path, audio)
        except OSError as exc:
            # A full/read-only cache only costs a repeat request later.
            _log(options, f'[{idx}/{total}] cache write skipped: {describe_error(exc)}')

    async with sem:
        last_exc: BaseException | None = None
        attempts_used = 0
        rotations_used = 0
        free_rotations = max(0, len(pool.entries) - 1)
        exclude: set[str] = set()
        if boundary is not None:
            # Chrome VPN bridge returns raw audio without WordBoundary metadata.
            exclude.update(entry.key for entry in pool.entries if entry.is_bridge)
        while True:
            entry = await pool.acquire(exclude=exclude, stagger=(attempts_used == 0))
            if entry is None:
                last_exc = AllEgressesCoolingError('all WARP egresses are cooling down')
                break
            connector = (
                connectors.get(entry.key) if entry.proxy and not entry.is_bridge else None
            )
            started = time.perf_counter()
            try:
                audio, events = await _stream_via_entry(
                    text, options, entry, connector, owner_task, boundary=boundary,
                )
                if not audio:
                    raise NoAudioReceived('service returned no audio')
                pool.report_success(entry)
                save(audio)
                if events_out is not None:
                    events_out.clear()
                    events_out.extend(events)
                stats['net'] = stats.get('net', 0) + 1
                _notify_rate_limit(options, 0.0)
                _log(options, f'[{idx}/{total}] ok via {entry.label}  {len(audio) / 1024:.0f} KB in '
                     f'{time.perf_counter() - started:.1f}s')
                return audio
            except asyncio.CancelledError:
                pool.release(entry, success=False)
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                stats['retries'] = stats.get('retries', 0) + 1
                cooled = pool.report_failure(entry, exc)
                if cooled > 0:
                    exclude.add(entry.key)
                    stats['failovers'] = stats.get('failovers', 0) + 1
                    if rotations_used < free_rotations:
                        rotations_used += 1
                        _log(options, f'[{idx}/{total}] {entry.label} failed '
                             f'({describe_error(exc)}) — rotating (cooldown {cooled:.0f}s)')
                        continue
                    break
                attempts_used += 1
                if attempts_used >= options.retries:
                    break
                delay = retry_delay(exc, attempts_used, options.retry_base)
                _notify_rate_limit(options, delay, _short_pause_reason(exc))
                _log(options, f'[{idx}/{total}] attempt {attempts_used}/{options.retries} failed '
                     f'({describe_error(exc)}) — retry in {delay:.1f}s')
                await asyncio.sleep(delay)

        # Persistent failure: one WARP reconnect attempt for 403-type blocks
        # and connections dropped before any audio (close code 1006). Only a
        # single-WARP install reconnects; a pool rotates instead.
        reconnect_note = ''
        # warp-cli reconnect is only a last resort for a single *proxy* WARP
        # egress. Bridge and multi-egress pools never touch warp-cli.
        proxy_count = sum(
            1 for entry in pool.entries if entry.proxy and not entry.is_bridge
        )
        if (last_exc is not None and is_block_like(last_exc) and options.reconnect
                and not options.no_proxy and proxy_count == 1
                and stats.get('reconnects', 0) < options.max_reconnects):
            note: dict[str, str] = {}
            if await maybe_reconnect_warp(options, stats, note=note):
                reconnect_exclude = (
                    {e.key for e in pool.entries if e.is_bridge}
                    if boundary is not None else set()
                )
                entry = await pool.acquire(exclude=reconnect_exclude, stagger=False)
                if entry is not None:
                    connector = (
                        connectors.get(entry.key)
                        if entry.proxy and not entry.is_bridge else None
                    )
                    try:
                        audio, events = await _stream_via_entry(
                            text, options, entry, connector, owner_task, boundary=boundary,
                        )
                        if not audio:
                            raise NoAudioReceived('service returned no audio')
                        pool.report_success(entry)
                        save(audio)
                        if events_out is not None:
                            events_out.clear()
                            events_out.extend(events)
                        stats['net'] = stats.get('net', 0) + 1
                        _notify_rate_limit(options, 0.0)
                        _log(options, f'[{idx}/{total}] ok after WARP reconnect '
                             f'({len(audio) / 1024:.0f} KB)')
                        return audio
                    except asyncio.CancelledError:
                        pool.release(entry, success=False)
                        raise
                    except Exception as exc:  # noqa: BLE001
                        pool.report_failure(entry, exc)
                        last_exc = exc
            elif note.get('error'):
                reconnect_note = f' ({note["error"]})'

        raise RuntimeError(f'{describe_error(last_exc)}{reconnect_note}') from last_exc


async def _run_core_with_boundaries(
    args: argparse.Namespace,
    text: str,
    *,
    boundary: str = 'WordBoundary',
) -> tuple[bytes, list[tuple[int, int, str]], dict[str, Any]]:
    """Synthesize a single joined batch with boundary timings using the WARP pool/session."""
    options = normalize_options(args)
    started = time.perf_counter()
    entries = _entries_from_options(options)
    session = _WARP_SESSION.get()
    shared = (
        session is not None
        and session.get('pool') is not None
        and session.get('entries') == _egress_signature(entries)
    )
    if shared and session is not None:
        pool = session['pool']
        connectors = session['connectors']
        owns_connectors = False
    else:
        pool = WarpEgressPool(
            entries,
            per_egress_concurrency=options.per_egress_concurrency,
        )
        connectors = {}
        owns_connectors = True
        for entry in entries:
            if entry.proxy is None or entry.is_bridge:
                continue
            limit = (options.concurrency * 2 + 4 if len(entries) == 1
                     else max(4, options.per_egress_concurrency * 2 + 4))
            connectors[entry.key] = make_connector(entry.proxy, limit)

    sem = asyncio.Semaphore(1)
    stats: dict[str, Any] = {
        'cached': 0, 'net': 0, 'retries': 0, 'reconnects': 0, 'failovers': 0,
    }
    events: list[tuple[int, int, str]] = []
    try:
        owner_task = asyncio.current_task()
        try:
            audio = await synth_chunk(
                1, 1, text, options, pool, connectors, sem, stats, owner_task,
                boundary=boundary, events_out=events,
            )
        except Exception as exc:  # noqa: BLE001
            raise EdgeWarpSynthesisError([(1, exc)], 1) from exc
    finally:
        if owns_connectors:
            for connector in connectors.values():
                try:
                    await connector.close()
                except Exception:  # noqa: BLE001
                    pass
    stats['elapsed'] = time.perf_counter() - started
    stats['chunks'] = 1
    stats['bytes'] = len(audio)
    stats['rotation_count'] = pool.rotation_count
    return audio, events, stats


async def _run_core(args: argparse.Namespace, chunks: list[str], *,
                    announce: bool = True) -> tuple[bytes, dict[str, Any]]:
    """Synthesize all chunks and return (joined_audio, stats) without exiting."""
    options = normalize_options(args)
    total = len(chunks)
    if not total:
        raise EdgeWarpError('input text is empty')
    started = time.perf_counter()
    entries = _entries_from_options(options)
    if announce:
        pool_desc = ','.join(entry.label for entry in entries)
        _log(options, f'edge-tts {edge_tts_version()} | voice={options.voice} | '
             f'chunks={total} | concurrency={options.concurrency} | '
             f'per_egress={options.per_egress_concurrency} | egresses={pool_desc}')

    all_cached = chunks_all_cached(chunks, options)
    session = _WARP_SESSION.get()
    shared = (
        session is not None
        and session.get('pool') is not None
        and session.get('entries') == _egress_signature(entries)
    )
    if shared and session is not None:
        pool = session['pool']
        connectors = session['connectors']
        owns_connectors = False
    else:
        pool = WarpEgressPool(
            entries,
            per_egress_concurrency=options.per_egress_concurrency,
        )
        connectors = {}
        owns_connectors = True
        if not all_cached:
            for entry in entries:
                if entry.proxy is None or entry.is_bridge:
                    continue
                # Standalone run: one shared connector per egress.
                limit = (options.concurrency * 2 + 4 if len(entries) == 1
                         else max(4, options.per_egress_concurrency * 2 + 4))
                connectors[entry.key] = make_connector(entry.proxy, limit)

    sem = asyncio.Semaphore(options.concurrency)
    stats: dict[str, Any] = {
        'cached': 0, 'net': 0, 'retries': 0, 'reconnects': 0, 'failovers': 0,
    }
    try:
        owner_task = asyncio.current_task()
        tasks = [
            asyncio.create_task(
                synth_chunk(i, total, chunk, options, pool, connectors, sem, stats, owner_task)
            )
            for i, chunk in enumerate(chunks, 1)
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)
    finally:
        if owns_connectors:
            for connector in connectors.values():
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
    stats['rotation_count'] = pool.rotation_count
    return audio, stats


async def run_synth(args: argparse.Namespace, chunks: list[str]) -> None:
    """CLI synthesis path: preflight, synthesize chunks, write output atomically."""
    options = normalize_options(args)
    if not options.no_proxy and options.proxy and not chunks_all_cached(chunks, options):
        require_egress_available(_entries_from_options(options))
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
         f"failovers={stats.get('failovers', 0)} reconnects={stats['reconnects']}")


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
    if no_proxy:
        log('mode: direct (proxy disabled)')
        return
    if isinstance(proxy_arg, str) and proxy_arg.strip():
        entries = parse_egress_specs(proxy_arg) or resolve_egress_list()
    elif isinstance(proxy_arg, (list, tuple)) and proxy_arg:
        entries = parse_egress_specs(proxy_arg) or resolve_egress_list()
    else:
        entries = resolve_egress_list()
    bridges = [entry for entry in entries if entry.is_bridge]
    proxy_entries = [entry for entry in entries if not entry.is_bridge and entry.proxy]
    if not proxy_entries:
        if bridges:
            status = edge_bridge.bridge_status()
            if not status.get('running'):
                log(f"Chrome bridge: not running ({status.get('error') or edge_bridge.bridge_url()})")
                sys.exit(2)
            if not status.get('worker_count'):
                log('Chrome bridge: no Chrome worker connected')
                sys.exit(2)
            workers = status.get('workers') or []
            first = workers[0] if workers else {}
            log(f"Chrome bridge: OK ({status['worker_count']} worker(s), "
                f"country={first.get('country', '??')}, ip={first.get('ip', '')})")
            return
        log('mode: direct (proxy disabled)')
        return
    proxy = proxy_entries[0].proxy
    if proxy is None:  # pragma: no cover - guarded by proxy_entries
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
    """Non-exiting check used by the API: returns structured status + pool health."""
    ver = edge_tts_version()
    entries = resolve_egress_list(proxy, direct=direct)
    pool_status = warp_pool_status()
    result: dict[str, Any] = {
        'ok': False,
        'exit_code': 0,
        'engine': ENGINE_ID,
        'name': NAME,
        'edge_tts_version': ver,
        'aiohttp_socks_version': aiohttp_socks_version(),
        'mode': 'direct' if all(entry.is_direct for entry in entries) else 'proxy',
        'proxy': None,
        'proxy_open': None,
        'trace': None,
        'warp': None,
        'warp_on': False,
        'loc': None,
        'colo': None,
        'ip': None,
        'error': None,
        'pool': pool_status,
        'bridge': edge_bridge.bridge_status(),
    }
    state_by_label = {item.get('label'): item for item in pool_status.get('egresses', [])}

    async def probe(entry: WarpEgress) -> dict[str, Any]:
        health = state_by_label.get(entry.label, {})
        item: dict[str, Any] = {
            'label': entry.label,
            'proxy': _mask_proxy_url(entry.proxy),
            'is_direct': entry.is_direct,
            'state': health.get('state', 'ready'),
            'in_flight': health.get('in_flight', 0),
            'cooldown_remaining_s': health.get('cooldown_remaining_s', 0.0),
            'consecutive_failures': health.get('consecutive_failures', 0),
            'total_success': health.get('total_success', 0),
            'total_failures': health.get('total_failures', 0),
            'last_error': health.get('last_error', ''),
            'proxy_open': None,
            'ok': False,
            'warp': None,
            'warp_on': False,
            'loc': None,
            'colo': None,
            'ip': None,
            'error': None,
        }
        if entry.proxy is None:
            item.update({
                'proxy_open': True, 'ok': True, 'warp': 'direct',
                'warp_on': False,
            })
            return item
        if entry.is_bridge:
            bridge_state = edge_bridge.bridge_status()
            workers = bridge_state.get('workers') or []
            worker = workers[0] if workers else {}
            item.update({
                'proxy_open': bool(bridge_state.get('running')),
                'worker_count': len(workers),
                'warp': 'bridge',
                'warp_on': False,
                'loc': worker.get('country') if worker else None,
                'colo': worker.get('colo') if worker else None,
                'ip': worker.get('ip') if worker else None,
                'ok': bool(bridge_state.get('running') and workers),
            })
            if not bridge_state.get('running'):
                item['error'] = bridge_state.get('error') or (
                    'Chrome VPN bridge server is not running'
                )
            elif not workers:
                item['error'] = (
                    'No Chrome VPN bridge worker connected — launch the bridge Chrome window'
                )
            return item
        item['proxy_open'] = await asyncio.to_thread(proxy_port_open, entry.proxy)
        if not item['proxy_open']:
            host, port = proxy_host_port(entry.proxy)
            item['error'] = f'WARP local proxy is not reachable at {host}:{port}'
            return item
        try:
            trace = await trace_through(entry.proxy)
        except Exception as exc:  # noqa: BLE001
            item['error'] = f'trace request failed: {describe_error(exc)}'
            return item
        item['trace'] = trace
        item['warp'] = trace.get('warp')
        item['loc'] = trace.get('loc')
        item['colo'] = trace.get('colo')
        item['ip'] = trace.get('ip')
        if trace.get('warp') != 'on':
            item['error'] = ('traffic is not egressing via WARP (warp != on). '
                             'Check Cloudflare One Client is Connected in Local proxy mode.')
            return item
        item['warp_on'] = True
        item['ok'] = True
        return item

    probes = list(await asyncio.gather(*(probe(entry) for entry in entries)))
    pool_status = dict(pool_status)
    pool_status['egresses'] = probes
    result['pool'] = pool_status

    chosen_index = next(
        (index for index, item in enumerate(probes) if item.get('ok') and not item.get('is_direct')),
        None,
    )
    if chosen_index is None and all(entry.is_direct for entry in entries):
        result['ok'] = True
        result['mode'] = 'direct'
        return result
    if chosen_index is None:
        # Report the first proxy egress's failure at top level for compatibility.
        chosen_index = next(
            (index for index, item in enumerate(probes) if not item.get('is_direct')), 0
        )
        chosen = probes[chosen_index]
        entry = entries[chosen_index]
        result['proxy'] = entry.proxy
        if entry.is_bridge:
            bridge_state = edge_bridge.bridge_status()
            result['host'] = bridge_state.get('host')
            result['port'] = bridge_state.get('port')
            result['mode'] = 'bridge'
        elif entry.proxy:
            result['host'], result['port'] = proxy_host_port(entry.proxy)
        result['proxy_open'] = chosen.get('proxy_open')
        result['error'] = chosen.get('error')
        result['exit_code'] = 2 if chosen.get('proxy_open') is False else 3
        if chosen.get('trace') is not None:
            result['trace'] = chosen.get('trace')
            result['warp'] = chosen.get('warp')
            result['loc'] = chosen.get('loc')
            result['colo'] = chosen.get('colo')
            result['ip'] = chosen.get('ip')
        if entry.is_bridge:
            result['warp'] = 'bridge'
            result['loc'] = chosen.get('loc')
            result['colo'] = chosen.get('colo')
            result['ip'] = chosen.get('ip')
        return result

    chosen = probes[chosen_index]
    entry = entries[chosen_index]
    result['proxy'] = entry.proxy
    is_bridge = entry.is_bridge
    if is_bridge:
        bridge_state = edge_bridge.bridge_status()
        result['host'] = bridge_state.get('host')
        result['port'] = bridge_state.get('port')
        result['mode'] = 'bridge'
    elif entry.proxy:
        result['host'], result['port'] = proxy_host_port(entry.proxy)
    result['proxy_open'] = True
    result['trace'] = chosen.get('trace')
    result['warp'] = chosen.get('warp')
    result['loc'] = chosen.get('loc')
    result['colo'] = chosen.get('colo')
    result['ip'] = chosen.get('ip')
    result['warp_on'] = not is_bridge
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
        per_egress_concurrency: int | None = None,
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
        self.per_egress_concurrency = per_egress_concurrency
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
        if self.per_egress_concurrency is not None:
            data['per_egress_concurrency'] = self.per_egress_concurrency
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
        if is_khmer_edge_voice(selected_voice, language):
            # Khmer Edge voices return 0-byte audio when sent custom prosody.
            data['rate'] = '+0%'
            data['pitch'] = '+0Hz'
            data['volume'] = '+0%'
        if on_rate_limited is not None:
            data['on_rate_limited'] = on_rate_limited
        if self.log_fn is not None:
            data['log_fn'] = self.log_fn
        # Per-call engine options override constructor defaults.
        for key in (
            'proxy', 'proxies', 'direct', 'no_proxy', 'concurrency',
            'per_egress_concurrency', 'cache_dir',
            'chunk_chars', 'max_chunk_chars', 'retries', 'retry_base',
            'use_cache', 'no_cache', 'reconnect', 'max_reconnects', 'log_fn',
        ):
            if overrides and key in overrides and overrides[key] is not None:
                data[key] = overrides[key]
        return normalize_options(data)

    @staticmethod
    async def _preflight_egresses(options_args: argparse.Namespace) -> None:
        if options_args.no_proxy or not options_args.proxy:
            return
        session = _WARP_SESSION.get()
        entries = _entries_from_options(options_args)
        if session is not None and session.get('entries') == _egress_signature(entries):
            return

        async def egress_ready(entry: WarpEgress) -> bool:
            if entry.is_direct:
                return True
            if entry.is_bridge:
                return edge_bridge.bridge_available()
            return await asyncio.to_thread(proxy_port_open, entry.proxy or '')

        if len(entries) == 1:
            if not await egress_ready(entries[0]):
                raise WarpProxyUnavailableError(
                    WarpConnectorSession._unavailable_message(entries)
                )
        else:
            ready_checks = await asyncio.gather(*(egress_ready(entry) for entry in entries))
            if not any(ready_checks):
                raise WarpProxyUnavailableError(
                    WarpConnectorSession._unavailable_message(entries)
                )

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

        if not chunks_all_cached(chunks, options_args):
            await self._preflight_egresses(options_args)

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
            'failovers': stats.get('failovers', 0),
            'egresses': [entry.label for entry in _entries_from_options(options_args)],
        }

    async def synthesize_lines(
        self,
        lines: list[str],
        voice: str,
        output_paths: list[str],
        language: str = 'English',
        *,
        rate: str | None = None,
        pitch: str | None = None,
        volume: str | None = None,
        normalize_loudness: bool = False,
        target_lufs: float | None = None,
        max_chunk_chars: int | None = None,
        on_rate_limited: Callable[..., None] | None = None,
        voice_lock: Any | None = None,
        **options: Any,
    ) -> list[dict] | None:
        """Speak multiple same-voice lines in one WARP request and cut into per-line clips.

        Uses ``WordBoundary`` timings (verified on Khmer neural voices over WARP)
        and frame-aligned MP3 cuts (``_line_split_seconds`` + ``_cut_mp3``).
        Returns one result dict per line, or ``None`` when the batch cannot be
        cut cleanly — callers then fall back to 1-by-1 synthesis without losing
        any words.
        """
        del normalize_loudness, target_lufs
        if len(lines) != len(output_paths) or len(lines) < 2:
            raise ValueError('synthesize_lines needs two or more lines and one output path per line')
        selected_voice = (
            voice_lock.voice_id if voice_lock is not None
            else EdgeTTSProvider._select_voice(voice or 'auto', language)
        )
        for line in lines:
            if not _text_speakable(line, language, selected_voice):
                raise EdgeTTSProvider._unspeakable(line, language)
        try:
            EdgeTTSProvider._require_voice_for(voice or selected_voice, language)
        except SpeechUnavailableError as error:
            raise SpeechUnavailableError(f'{NAME}: {error}') from error

        if selected_voice in _WARP_VOICES_WITHOUT_WORD_TIMINGS:
            return None

        eff_rate = '+0%' if is_khmer_edge_voice(selected_voice, language) else (rate or self.rate or '+0%')
        eff_pitch = '+0Hz' if is_khmer_edge_voice(selected_voice, language) else (pitch or self.pitch or '+0Hz')
        eff_volume = '+0%' if is_khmer_edge_voice(selected_voice, language) else (volume or self.volume or '+0%')

        unique_lines, index_map, _ = _dedupe_edge_lines(lines, selected_voice, eff_rate, eff_pitch)
        first = Path(output_paths[0])
        first.parent.mkdir(parents=True, exist_ok=True)

        if len(unique_lines) == 1:
            tmp_clip = first.with_name(f'{first.stem}.warp_uniq0{first.suffix}')
            try:
                await self.synthesize(
                    unique_lines[0], selected_voice, str(tmp_clip), language,
                    rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
                    max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    voice_lock=voice_lock, **options,
                )
                raw = tmp_clip.read_bytes()
            finally:
                tmp_clip.unlink(missing_ok=True)
            for out_path in output_paths:
                atomic_write_bytes(out_path, raw)
                if not _audio_has_sound(out_path):
                    for path in output_paths:
                        Path(path).unlink(missing_ok=True)
                    return None
            return [
                {
                    'provider': NAME, 'engine_id': ENGINE_ID, 'id': ENGINE_ID,
                    'voice': selected_voice, 'text': line, 'output': str(out_path), 'status': 'ok',
                }
                for line, out_path in zip(lines, output_paths)
            ]

        joined = ' '.join(unique_lines)
        options_args = self._build_args(
            joined, selected_voice, str(first), language,
            rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
            max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
            voice_lock=voice_lock, overrides=options,
        )
        entries = _entries_from_options(options_args)
        if all(entry.is_bridge for entry in entries):
            # Chrome bridge does not stream WordBoundary metadata.
            return None

        # Keep each joined request safely within a single WebSocket turn so
        # boundary offsets remain monotonic and never split across chunks.
        if len(joined) > options_args.chunk_chars or len(joined.encode('utf-8')) > 3600:
            if len(unique_lines) <= 2:
                return None
            mid = len(unique_lines) // 2
            left_outs = [str(first.with_name(f'{first.stem}.wL{i}{first.suffix}')) for i in range(mid)]
            right_outs = [str(first.with_name(f'{first.stem}.wR{i}{first.suffix}')) for i in range(len(unique_lines) - mid)]
            try:
                left_res = await self.synthesize_lines(
                    unique_lines[:mid], selected_voice, left_outs, language,
                    rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
                    max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    voice_lock=voice_lock, **options,
                )
                right_res = await self.synthesize_lines(
                    unique_lines[mid:], selected_voice, right_outs, language,
                    rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
                    max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    voice_lock=voice_lock, **options,
                )
                if left_res is None or right_res is None:
                    return None
                unique_pieces = [Path(p).read_bytes() for p in left_outs + right_outs]
            finally:
                for p in left_outs + right_outs:
                    Path(p).unlink(missing_ok=True)
        else:
            await self._preflight_egresses(options_args)
            can_shrink = len(unique_lines) >= 4
            batch_args = argparse.Namespace(**vars(options_args))
            if can_shrink:
                # Try shrinking a large batch before burning 5 retries + a 42s WARP reconnect.
                batch_args.retries = min(options_args.retries, 3)
                batch_args.reconnect = False
            try:
                audio, events, _stats = await _run_core_with_boundaries(
                    batch_args, joined, boundary='WordBoundary',
                )
            except EdgeWarpSynthesisError as error:
                if can_shrink and error.transient:
                    mid = max(2, len(unique_lines) // 2)
                    logger.warning(
                        '[edge_warp] Adaptive shrink: splitting %d-line batch (%d chars) into %d + %d',
                        len(unique_lines), len(joined), mid, len(unique_lines) - mid,
                    )
                    left_outs = [str(first.with_name(f'{first.stem}.wsL{i}{first.suffix}')) for i in range(mid)]
                    right_outs = [str(first.with_name(f'{first.stem}.wsR{i}{first.suffix}')) for i in range(len(unique_lines) - mid)]
                    try:
                        left_res = await self.synthesize_lines(
                            unique_lines[:mid], selected_voice, left_outs, language,
                            rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
                            max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                            voice_lock=voice_lock, **options,
                        )
                        right_res = await self.synthesize_lines(
                            unique_lines[mid:], selected_voice, right_outs, language,
                            rate=eff_rate, pitch=eff_pitch, volume=eff_volume,
                            max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                            voice_lock=voice_lock, **options,
                        )
                        if left_res is None or right_res is None:
                            return None
                        unique_pieces = [Path(p).read_bytes() for p in left_outs + right_outs]
                    finally:
                        for p in left_outs + right_outs:
                            Path(p).unlink(missing_ok=True)
                else:
                    message = f'{NAME} failed: {error}'
                    if error.transient:
                        raise SpeechRateLimitedError(message) from error
                    raise RuntimeError(message) from error
            else:
                if not events:
                    _WARP_VOICES_WITHOUT_WORD_TIMINGS.add(selected_voice)
                    return None
                cuts = _line_split_seconds(events, unique_lines)
                if cuts is None:
                    streak = _WARP_UNALIGNED_STREAK[selected_voice] = _WARP_UNALIGNED_STREAK.get(selected_voice, 0) + 1
                    if streak >= _WARP_UNALIGNED_STREAK_LIMIT:
                        _WARP_VOICES_WITHOUT_WORD_TIMINGS.add(selected_voice)
                    return None
                _WARP_UNALIGNED_STREAK.pop(selected_voice, None)
                unique_pieces = _cut_mp3(audio, cuts)
                if unique_pieces is None or len(unique_pieces) != len(unique_lines):
                    return None

        for orig_idx, out_path in enumerate(output_paths):
            piece = unique_pieces[index_map[orig_idx]]
            atomic_write_bytes(out_path, piece)
            if not _audio_has_sound(out_path):
                for path in output_paths:
                    Path(path).unlink(missing_ok=True)
                return None
        return [
            {
                'provider': NAME,
                'engine_id': ENGINE_ID,
                'id': ENGINE_ID,
                'voice': selected_voice,
                'text': line,
                'output': str(out_path),
                'status': 'ok',
            }
            for line, out_path in zip(lines, output_paths)
        ]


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
    p.add_argument('--proxy', default=None,
                   help=f'local proxy URL (default {DEFAULT_PROXY})')
    p.add_argument('--proxies', default=None,
                   help='comma-separated egress list, e.g. warp-1=socks5://127.0.0.1:40000,warp-2=socks5://127.0.0.1:40001')
    p.add_argument('--per-egress-concurrency', type=int, default=None,
                   help=f'max in-flight chunks per egress (default {DEFAULT_PER_EGRESS_CONCURRENCY})')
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
            require_egress_available(_entries_from_options(options))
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
        require_egress_available(_entries_from_options(options))

    try:
        asyncio.run(run_synth(options, chunks))
    except KeyboardInterrupt:
        print('\nInterrupted. Re-run to resume (cached chunks are reused).',
              file=sys.stderr)
        sys.exit(130)


if __name__ == '__main__':
    main()
