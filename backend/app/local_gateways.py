"""Local OpenAI-compatible AI Gateways: 9Router (Port 20128) & Gemini Web2API (Port 8007).

Both are open-source local bridges that expose standard local HTTP endpoints:
  * 9Router (MIT, github.com/decolua/9router, npm: 9router)
      - Default port: 20128, Dashboard: http://127.0.0.1:20128/dashboard
      - Multi-account Gemini + Antigravity (AGY) + 40+ AI provider router
  * Gemini Web2API (github.com/Mag1cFall/Gemini-Web2API)
      - Default port: 8007, Dashboard: http://127.0.0.1:8007/
      - Local browser-cookie Gemini Web bridge (0-token, no developer API key)

Provides:
  * Health probe, live model discovery, Start/Stop lifecycle management
  * OpenAI-compatible chat completions for DubVibe Translation
  * Multimodal audio transcription (GatewaySTTProvider) for DubVibe Transcribe
"""
from __future__ import annotations

import base64
import io
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any, Callable

from .providers import get_app_root, models_root

logger = logging.getLogger(__name__)

GATEWAY_IDS = ('9router', 'gemini_web2api')

GATEWAY_DEFAULTS: dict[str, dict[str, Any]] = {
    '9router': {
        'id': '9router',
        'name': '9Router AI Gateway (Port 20128)',
        'port': 20128,
        'endpoint': 'http://127.0.0.1:20128/v1',
        'dashboard_url': 'http://127.0.0.1:20128/dashboard',
        'asr_model': 'ag/gemini-4-hydrogen-low',
        'translate_model': 'ag/gemini-4-hydrogen-low',
        'description': 'Local multi-account Gemini + Antigravity (AGY) router for Transcribe & Translate.',
    },
    'gemini_web2api': {
        'id': 'gemini_web2api',
        'name': 'Gemini Web2API Bridge (0-Token · Port 8007)',
        'port': 8007,
        'endpoint': 'http://127.0.0.1:8007/v1',
        'dashboard_url': 'http://127.0.0.1:8007/',
        'asr_model': 'gemini-auto',
        'translate_model': 'gemini-auto',
        'description': 'Local browser-cookie Gemini Web bridge for free unlimited transcription & translation.',
    },
}

_NON_CHAT_WEB2API_MODELS = frozenset({
    'gemini-video',
    'gemini-music',
    'gemini-canvas',
    'gemini-3.1-flash-image',
})

_NINE_ROUTER_PREFIX_TO_PROVIDER: dict[str, str] = {
    'ag': 'antigravity',
    'antigravity': 'antigravity',
    'gc': 'gemini-cli',
    'gemini-cli': 'gemini-cli',
    'gemini': 'gemini',
    'cc': 'claude',
    'cx': 'codex',
    'gh': 'github',
    'if': 'iflow',
    'kr': 'kiro',
    'qw': 'qwen',
    'cu': 'cursor',
}

_LOCK = threading.RLock()
_MANAGED_PROCS: dict[str, subprocess.Popen[Any]] = {}


def _9router_provider_for_model(model_id: str) -> str:
    """Resolve the 9Router provider name for a model id like ``ag/gemini-4-hydrogen-low``."""
    raw = str(model_id or '').strip()
    if '/' not in raw:
        return ''
    prefix = raw.split('/', 1)[0].strip().lower()
    return _NINE_ROUTER_PREFIX_TO_PROVIDER.get(prefix, prefix)


def _9router_connection_summary(origin: str, api_key: str = '', timeout: float = 1.5) -> dict[str, Any]:
    """Query 9Router's live provider connections and combos (never raises)."""
    code, prov_body = _http_get_json(f'{origin}/api/providers', timeout=timeout, api_key=api_key)
    if code != 200 or not isinstance(prov_body, dict) or not isinstance(prov_body.get('connections'), list):
        return {
            'known': False,
            'accounts_total': 0,
            'accounts_available': 0,
            'active_providers': [],
            'combos': [],
        }
    connections = prov_body.get('connections') or []
    active_providers: set[str] = set()
    available = 0
    for item in connections:
        if not isinstance(item, dict):
            continue
        is_active = item.get('isActive')
        status = str(item.get('status') or item.get('testStatus') or '').strip().lower()
        if is_active is False or status in ('disabled', 'revoked', 'expired', 'disconnected'):
            continue
        available += 1
        prov = str(item.get('provider') or '').strip().lower()
        if prov:
            active_providers.add(prov)

    combos: list[str] = []
    c_code, c_body = _http_get_json(f'{origin}/api/combos', timeout=timeout, api_key=api_key)
    if c_code == 200 and isinstance(c_body, dict):
        for combo in c_body.get('combos') or []:
            if isinstance(combo, dict):
                name = str(combo.get('name') or combo.get('id') or '').strip()
                if name:
                    combos.append(name)

    return {
        'known': True,
        'accounts_total': len(connections),
        'accounts_available': available,
        'active_providers': sorted(active_providers),
        'combos': combos,
    }


def _web2api_available_for_fallback(timeout: float = 1.2) -> bool:
    """True when Gemini Web2API (Port 8007) is running and ready to serve requests."""
    cfg = get_config('gemini_web2api')
    origin = _base_origin(cfg['endpoint'])
    st_code, st_body = _http_get_json(f'{origin}/api/status', timeout=timeout)
    if st_code == 200 and isinstance(st_body, dict):
        if st_body.get('ready') is False:
            return False
        accounts = st_body.get('accounts') or {}
        guest = st_body.get('guest') or {}
        if int(accounts.get('available') or 0) > 0:
            return True
        if str(guest.get('state') or '').lower() == 'ready' and guest.get('enabled', True):
            return True
    return is_running('gemini_web2api', timeout=timeout)


def _pick_active_9router_model(
    cfg: dict[str, Any],
    api_key: str,
    active_providers: list[str],
    combos: list[str],
    *,
    want_audio: bool,
) -> str | None:
    """Pick the best model on 9Router whose provider actually has active credentials."""
    if combos:
        return combos[0]
    code, payload = _http_get_json(f"{cfg['endpoint']}/models", timeout=1.8, api_key=api_key)
    if code != 200 or not isinstance(payload, dict):
        return None
    active_set = {p.lower() for p in active_providers}
    audio_hits: list[str] = []
    chat_hits: list[str] = []
    for item in payload.get('data') or []:
        if not isinstance(item, dict):
            continue
        mid = str(item.get('id') or '').strip()
        if not mid:
            continue
        owned = str(item.get('owned_by') or '').strip().lower()
        prov = _9router_provider_for_model(mid)
        if owned not in active_set and prov not in active_set:
            continue
        caps = item.get('capabilities') or {}
        modalities = item.get('input_modalities') or []
        if caps.get('audioInput') or ('audio' in modalities):
            audio_hits.append(mid)
        chat_hits.append(mid)
    if want_audio:
        return audio_hits[0] if audio_hits else (chat_hits[0] if chat_hits else None)
    return chat_hits[0] if chat_hits else None


def _resolve_9router_route(
    requested_model: str,
    *,
    want_audio: bool,
    allow_gateway_fallback: bool,
) -> tuple[str, str]:
    """Return ``(effective_gateway_id, effective_model)`` for a 9Router request.

    If 9Router has active credentials for another provider, selects a working
    model from an active provider instead of failing with HTTP 404. If 9Router
    has 0 connected accounts and Gemini Web2API is ready, auto-routes to
    ``gemini_web2api`` (unless ``allow_gateway_fallback=False``); otherwise
    raises a clear message pointing to the 9Router Dashboard.
    """
    cfg = get_config('9router')
    api_key = _gateway_api_key('9router')
    origin = _base_origin(cfg['endpoint'])
    conn = _9router_connection_summary(origin, api_key=api_key)
    if not conn['known']:
        return '9router', requested_model

    if conn['accounts_available'] <= 0:
        if allow_gateway_fallback and _web2api_available_for_fallback():
            w_cfg = get_config('gemini_web2api')
            fallback_model = w_cfg['asr_model'] if want_audio else w_cfg['translate_model']
            logger.warning(
                '[local_gateways] 9Router has 0 connected provider accounts — auto-routing to '
                'Gemini Web2API Bridge (Port %s, model=%s). Sign in at %s to use 9Router directly.',
                w_cfg['port'], fallback_model, cfg['dashboard_url'],
            )
            return 'gemini_web2api', fallback_model
        raise RuntimeError(
            f'9Router AI Gateway (Port {cfg["port"]}) has no connected provider accounts yet. '
            f'Open {cfg["dashboard_url"]} -> Providers to sign in (e.g. Antigravity or Gemini), '
            'or switch to Gemini Web2API Bridge (Port 8007) / Faster-Whisper.'
        )

    active_set = {p.lower() for p in conn['active_providers']}
    combos = list(conn['combos'])
    if requested_model in combos:
        return '9router', requested_model
    req_prov = _9router_provider_for_model(requested_model)
    if req_prov and active_set and req_prov not in active_set:
        picked = _pick_active_9router_model(cfg, api_key, conn['active_providers'], combos, want_audio=want_audio)
        if picked:
            logger.info(
                '[local_gateways] 9Router model %s has no active %s credentials; using active model %s instead.',
                requested_model, req_prov, picked,
            )
            return '9router', picked
    return '9router', requested_model


# ---------------------------------------------------------------------------
# Settings persistence (via model_manager app-settings.json + api_keys)
# ---------------------------------------------------------------------------

def _validate_gateway_id(gateway_id: str) -> str:
    gid = str(gateway_id or '').strip().lower()
    if gid not in GATEWAY_DEFAULTS:
        raise ValueError(f'Unknown gateway: {gateway_id!r}. Expected one of {GATEWAY_IDS}.')
    return gid


def get_config(gateway_id: str) -> dict[str, Any]:
    """Return merged gateway configuration (never includes raw API key)."""
    from . import api_keys, model_manager

    gid = _validate_gateway_id(gateway_id)
    defaults = dict(GATEWAY_DEFAULTS[gid])
    saved_all = model_manager.load_settings().get('local_gateways')
    saved = saved_all.get(gid) if isinstance(saved_all, dict) else {}
    if not isinstance(saved, dict):
        saved = {}

    endpoint = str(saved.get('endpoint') or defaults['endpoint']).strip().rstrip('/')
    if not endpoint:
        endpoint = defaults['endpoint']
    asr_model = str(saved.get('asr_model') or defaults['asr_model']).strip() or defaults['asr_model']
    translate_model = str(saved.get('translate_model') or defaults['translate_model']).strip() or defaults['translate_model']
    key_name = f'gateway_{gid}'
    return {
        'id': gid,
        'name': defaults['name'],
        'port': _port_from_url(endpoint, defaults['port']),
        'endpoint': endpoint,
        'dashboard_url': defaults['dashboard_url'],
        'asr_model': asr_model,
        'translate_model': translate_model,
        'has_api_key': api_keys.has_key(key_name),
        'description': defaults['description'],
    }


def save_config(gateway_id: str, patch: dict[str, Any]) -> dict[str, Any]:
    from . import api_keys, model_manager

    gid = _validate_gateway_id(gateway_id)
    current = get_config(gid)
    endpoint = str(patch.get('endpoint', current['endpoint']) or '').strip().rstrip('/')
    if endpoint:
        parsed = urllib.parse.urlparse(endpoint)
        if parsed.scheme not in ('http', 'https') or not parsed.netloc:
            raise ValueError('Gateway endpoint must start with http:// or https://')
        if not parsed.path or parsed.path == '/':
            endpoint += '/v1'
    else:
        endpoint = GATEWAY_DEFAULTS[gid]['endpoint']

    asr_model = str(patch.get('asr_model', current['asr_model']) or '').strip() or GATEWAY_DEFAULTS[gid]['asr_model']
    translate_model = (
        str(patch.get('translate_model', current['translate_model']) or '').strip()
        or GATEWAY_DEFAULTS[gid]['translate_model']
    )

    if 'api_key' in patch:
        raw_key = str(patch.get('api_key') or '').strip()
        key_name = f'gateway_{gid}'
        if raw_key:
            api_keys.set_key(key_name, raw_key)
        else:
            api_keys.delete_key(key_name)

    all_settings = model_manager.load_settings()
    gateways = dict(all_settings.get('local_gateways') or {})
    gateways[gid] = {
        'endpoint': endpoint,
        'asr_model': asr_model,
        'translate_model': translate_model,
    }
    model_manager.save_settings({'local_gateways': gateways})
    return get_config(gid)


def _gateway_api_key(gateway_id: str) -> str:
    from . import api_keys

    key = api_keys.get_key(f'gateway_{gateway_id}')
    return str(key or '').strip()


def _port_from_url(url: str, fallback: int) -> int:
    try:
        parsed = urllib.parse.urlparse(url)
        if parsed.port:
            return int(parsed.port)
    except Exception:
        pass
    return fallback


def _base_origin(endpoint: str) -> str:
    parsed = urllib.parse.urlparse(endpoint)
    return f'{parsed.scheme}://{parsed.netloc}'


# ---------------------------------------------------------------------------
# Binary / CLI Discovery & Lifecycle (Start / Stop / Status)
# ---------------------------------------------------------------------------

def _gateways_store_dir(gateway_id: str) -> Path:
    directory = models_root() / 'gateways' / gateway_id
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def find_node_exe() -> str | None:
    found = shutil.which('node')
    if found:
        return found
    for candidate in (
        Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'nodejs' / 'node.exe',
        Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'nodejs' / 'node.exe',
    ):
        if candidate.is_file():
            return str(candidate)
    return None


def find_npm_exe() -> str | None:
    for name in ('npm.cmd', 'npm') if os.name == 'nt' else ('npm',):
        found = shutil.which(name)
        if found:
            return found
    if os.name == 'nt':
        candidate = Path(os.environ.get('ProgramFiles', r'C:\Program Files')) / 'nodejs' / 'npm.cmd'
        if candidate.is_file():
            return str(candidate)
    return None


def find_9router_launcher() -> tuple[list[str] | None, str | None, str | None]:
    """Return (command_prefix, cwd, source) for official upstream 9router, or (None, None, None)."""
    app_root = get_app_root()
    env_cli = (os.environ.get('DUBVIBE_9ROUTER_CLI') or '').strip()
    candidates: list[tuple[str, Path]] = []
    if env_cli:
        candidates.append(('env', Path(env_cli)))
    candidates.extend([
        ('dubvibe', models_root() / 'gateways' / '9router' / 'node_modules' / '9router' / 'cli.js'),
        ('dubvibe', models_root() / 'gateways' / '9router' / 'cli.js'),
        ('bundled', app_root / 'tools' / '9router' / 'node_modules' / '9router' / 'cli.js'),
        ('bundled', app_root / 'tools' / '9router' / 'cli.js'),
    ])

    node = find_node_exe()
    for source, cli_path in candidates:
        if cli_path.is_file() and node:
            return [node, str(cli_path)], str(cli_path.parent), source

    global_bin = shutil.which('9router')
    if global_bin:
        return [global_bin], None, 'global_npm'
    return None, None, None


def find_web2api_binary() -> tuple[Path | None, str | None]:
    """Return (exe_path, source) for official upstream gemini-web2api.exe, or (None, None)."""
    app_root = get_app_root()
    env_bin = (os.environ.get('DUBVIBE_GEMINI_WEB2API_BIN') or '').strip()
    candidates: list[tuple[str, Path]] = []
    if env_bin:
        candidates.append(('env', Path(env_bin)))
    candidates.extend([
        ('dubvibe', models_root() / 'gateways' / 'gemini-web2api' / 'gemini-web2api.exe'),
        ('bundled', app_root / 'tools' / 'gemini-web2api' / 'gemini-web2api.exe'),
    ])
    for source, path in candidates:
        if path.is_file() and path.stat().st_size > 1024:
            return path, source
    in_path = shutil.which('gemini-web2api')
    if in_path:
        return Path(in_path), 'path'
    return None, None


def install_gateway(gateway_id: str) -> dict[str, Any]:
    """Install the official open-source 9router (npm) or Gemini-Web2API (GitHub release)."""
    gid = _validate_gateway_id(gateway_id)
    dest = _gateways_store_dir(gid)
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

    if gid == '9router':
        npm = find_npm_exe()
        if not npm:
            raise RuntimeError('Node.js / npm is required to install official 9router from npm.')
        proc = subprocess.run(
            [npm, '--prefix', str(dest), 'install', '--no-audit', '--no-fund', '9router@latest'],
            capture_output=True, text=True, timeout=240, creationflags=creationflags,
        )
        if proc.returncode != 0:
            raise RuntimeError(f'Failed to install official 9router from npm: {(proc.stderr or proc.stdout)[-400:]}')
        cmd, _, source = find_9router_launcher()
        if not cmd:
            raise RuntimeError('9router installed from npm, but cli.js was not found.')
        return {'status': 'ok', 'gateway_id': gid, 'source': source, 'path': cmd[-1]}

    req = urllib.request.Request(
        'https://api.github.com/repos/Mag1cFall/Gemini-Web2API/releases/latest',
        headers={'User-Agent': 'DubVibe', 'Accept': 'application/vnd.github+json'},
    )
    with urllib.request.urlopen(req, timeout=20) as resp:
        rel = json.loads(resp.read().decode('utf-8', errors='replace'))
    assets = rel.get('assets') or []
    asset = next(
        (a for a in assets if 'windows-amd64' in str(a.get('name') or '').lower() and str(a.get('name') or '').lower().endswith('.zip')),
        None,
    )
    if not asset or not asset.get('browser_download_url'):
        raise RuntimeError('Could not locate a Windows amd64 release asset on Mag1cFall/Gemini-Web2API.')
    dl_req = urllib.request.Request(str(asset['browser_download_url']), headers={'User-Agent': 'DubVibe'})
    with urllib.request.urlopen(dl_req, timeout=180) as resp:
        archive_bytes = resp.read()
    target_exe = dest / 'gemini-web2api.exe'
    with zipfile.ZipFile(io.BytesIO(archive_bytes)) as zf:
        exe_entry = next((name for name in zf.namelist() if name.lower().endswith('.exe')), None)
        if not exe_entry:
            raise RuntimeError('Official Gemini-Web2API release archive did not contain an executable.')
        tmp_exe = target_exe.with_suffix('.exe.part')
        tmp_exe.write_bytes(zf.read(exe_entry))
        os.replace(tmp_exe, target_exe)
    return {'status': 'ok', 'gateway_id': gid, 'source': 'dubvibe', 'path': str(target_exe), 'version': rel.get('tag_name')}


def _http_get_json(url: str, *, timeout: float = 1.8, api_key: str = '') -> tuple[int, Any]:
    headers = {'Accept': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'
    req = urllib.request.Request(url, headers=headers, method='GET')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            body = resp.read().decode('utf-8', errors='replace')
            return int(resp.status), json.loads(body) if body.strip() else {}
    except urllib.error.HTTPError as err:
        return int(err.code), None
    except Exception:
        return 0, None


def is_running(gateway_id: str, timeout: float = 1.2) -> bool:
    cfg = get_config(gateway_id)
    code, _ = _http_get_json(f"{cfg['endpoint']}/models", timeout=timeout, api_key=_gateway_api_key(gateway_id))
    return code == 200


def get_status(gateway_id: str) -> dict[str, Any]:
    """Live health, model list, account counts, and install info for one gateway."""
    gid = _validate_gateway_id(gateway_id)
    cfg = get_config(gid)
    api_key = _gateway_api_key(gid)
    origin = _base_origin(cfg['endpoint'])

    code, models_payload = _http_get_json(f"{cfg['endpoint']}/models", timeout=1.5, api_key=api_key)
    running = code == 200
    models: list[str] = []
    audio_models: list[str] = []
    if running and isinstance(models_payload, dict):
        for item in models_payload.get('data') or []:
            if not isinstance(item, dict):
                continue
            mid = str(item.get('id') or '').strip()
            if not mid:
                continue
            if gid == 'gemini_web2api' and mid in _NON_CHAT_WEB2API_MODELS:
                continue
            models.append(mid)
            caps = item.get('capabilities') or {}
            modalities = item.get('input_modalities') or []
            if caps.get('audioInput') or ('audio' in modalities):
                audio_models.append(mid)

    extra: dict[str, Any] = {}
    if gid == '9router':
        cmd, _, source = find_9router_launcher()
        installed = cmd is not None or running
        extra['source'] = source
        conn = _9router_connection_summary(origin, api_key=api_key) if running else {
            'known': False, 'accounts_total': 0, 'accounts_available': 0, 'active_providers': [], 'combos': [],
        }
        if conn['known']:
            extra['accounts_total'] = conn['accounts_total']
            extra['accounts_available'] = conn['accounts_available']
            extra['active_providers'] = conn['active_providers']
            extra['ready'] = bool(conn['accounts_available'] > 0)
            extra['needs_login'] = bool(conn['accounts_available'] == 0)
        # Prioritize combos + active-provider models + audio-capable Gemini/AGY models at the top.
        if not audio_models and models:
            audio_models = [m for m in models if 'gemini' in m.lower()][:40]
        active_set = {p.lower() for p in conn['active_providers']}
        if active_set:
            active_audio = [m for m in audio_models if _9router_provider_for_model(m) in active_set]
            if active_audio:
                audio_models = active_audio + [m for m in audio_models if m not in active_audio]
        extra['total_models'] = len(models)
        # Keep UI payload snappy (combos + active models + top 80 useful models + currently selected models)
        priority: list[str] = list(conn['combos'])
        if active_set:
            for m in models:
                if _9router_provider_for_model(m) in active_set and m not in priority:
                    priority.append(m)
                    if len(priority) >= 40:
                        break
        for m in audio_models[:60]:
            if m not in priority:
                priority.append(m)
        for cur in (cfg['asr_model'], cfg['translate_model']):
            if cur and cur not in priority:
                priority.insert(0, cur)
        for m in models:
            if len(priority) >= 80:
                break
            if m not in priority:
                priority.append(m)
        models = priority
    else:
        bin_path, source = find_web2api_binary()
        installed = bin_path is not None or running
        extra['source'] = source
        if running:
            st_code, st_body = _http_get_json(f'{origin}/api/status', timeout=1.5)
            if st_code == 200 and isinstance(st_body, dict):
                accounts = st_body.get('accounts') or {}
                extra['version'] = st_body.get('version')
                extra['ready'] = bool(st_body.get('ready', True))
                extra['active_requests'] = int(st_body.get('active_requests') or 0)
                extra['accounts_total'] = int(accounts.get('total') or 0)
                extra['accounts_available'] = int(accounts.get('available') or 0)

    proc = _MANAGED_PROCS.get(gid)
    managed_pid = proc.pid if (proc is not None and proc.poll() is None) else None

    return {
        **cfg,
        'running': running,
        'installed': installed,
        'managed_pid': managed_pid,
        'models': models,
        'audio_models': audio_models[:60],
        **extra,
    }


def all_statuses() -> dict[str, dict[str, Any]]:
    return {gid: get_status(gid) for gid in GATEWAY_IDS}


def start_gateway(gateway_id: str) -> dict[str, Any]:
    """Start 9Router or Gemini Web2API locally and wait until /v1/models responds."""
    gid = _validate_gateway_id(gateway_id)
    if is_running(gid, timeout=1.0):
        return {'status': 'ok', 'already_running': True, 'gateway': get_status(gid)}

    cfg = get_config(gid)
    port = int(cfg['port'])
    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0

    with _LOCK:
        if gid == '9router':
            cmd_prefix, cwd, _ = find_9router_launcher()
            if not cmd_prefix:
                install_gateway('9router')
                cmd_prefix, cwd, _ = find_9router_launcher()
            if not cmd_prefix:
                raise RuntimeError(
                    'Official 9router CLI was not found and could not be installed. '
                    'Install Node.js or run "npm install -g 9router".'
                )
            cmd = [*cmd_prefix, '--port', str(port), '--no-browser', '--skip-update']
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            _MANAGED_PROCS[gid] = proc
            wait_steps = 40
        else:
            bin_path, _ = find_web2api_binary()
            if bin_path is None:
                install_gateway('gemini_web2api')
                bin_path, _ = find_web2api_binary()
            if bin_path is None:
                raise RuntimeError(
                    'Official gemini-web2api.exe was not found and could not be downloaded from '
                    'github.com/Mag1cFall/Gemini-Web2API.'
                )
            cwd = str(bin_path.parent)
            cmd = [str(bin_path), '--open-ui=false', '--hidden']
            proc = subprocess.Popen(
                cmd,
                cwd=cwd,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=creationflags,
            )
            _MANAGED_PROCS[gid] = proc
            wait_steps = 24

    for _ in range(wait_steps):
        time.sleep(0.5)
        if is_running(gid, timeout=0.9):
            return {'status': 'ok', 'already_running': False, 'gateway': get_status(gid)}
        if proc.poll() is not None:
            raise RuntimeError(f'{cfg["name"]} exited unexpectedly with code {proc.returncode}.')

    raise RuntimeError(f'{cfg["name"]} did not become ready on port {port} in time.')


def stop_gateway(gateway_id: str) -> dict[str, Any]:
    """Stop a running local gateway process (managed or listening on its configured port)."""
    gid = _validate_gateway_id(gateway_id)
    cfg = get_config(gid)
    port = int(cfg['port'])

    with _LOCK:
        proc = _MANAGED_PROCS.pop(gid, None)
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    # If started outside this Python session (e.g., previously running on the configured port),
    # stop the local process listening on that loopback port when requested by the user.
    if os.name == 'nt' and is_running(gid, timeout=0.8):
        try:
            subprocess.run(
                [
                    'powershell', '-NoProfile', '-Command',
                    f'$pids = (Get-NetTCPConnection -LocalPort {port} -State Listen -ErrorAction SilentlyContinue).OwningProcess | Sort-Object -Unique; '
                    'foreach ($p in $pids) { if ($p -gt 0) { Stop-Process -Id $p -Force -ErrorAction SilentlyContinue } }',
                ],
                capture_output=True, text=True, timeout=8,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            time.sleep(0.4)
        except Exception as err:
            logger.warning('[local_gateways] Failed stopping port %s: %s', port, err)

    return {'status': 'ok', 'gateway': get_status(gid)}


# ---------------------------------------------------------------------------
# OpenAI-Compatible Chat Completions (for Translation & Health Test)
# ---------------------------------------------------------------------------

def chat(
    gateway_id: str,
    messages: list[dict[str, Any]],
    *,
    model: str | None = None,
    max_tokens: int = 8192,
    temperature: float = 0.2,
    timeout: float = 120.0,
    response_format: dict[str, Any] | None = None,
    usage_out: dict[str, int] | None = None,
    api_meta: dict[str, Any] | None = None,
    allow_gateway_fallback: bool = True,
) -> str:
    """Send an OpenAI-compatible chat completion request to 9Router or Gemini Web2API."""
    from . import api_events

    gid = _validate_gateway_id(gateway_id)
    cfg = get_config(gid)
    target_model = (model or cfg['translate_model']).strip()
    if gid == '9router':
        gid, target_model = _resolve_9router_route(
            target_model, want_audio=False, allow_gateway_fallback=allow_gateway_fallback,
        )
        cfg = get_config(gid)
    url = f"{cfg['endpoint']}/chat/completions"
    api_key = _gateway_api_key(gid)

    body: dict[str, Any] = {
        'model': target_model,
        'messages': messages,
        'stream': False,
        'max_tokens': int(max_tokens),
        'temperature': float(temperature),
    }
    if response_format is not None:
        body['response_format'] = response_format

    headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}
    if api_key:
        headers['Authorization'] = f'Bearer {api_key}'

    started = time.perf_counter()
    meta = dict(api_meta or {})
    node_id = str(meta.get('node_id') or f'gateway:{gid}')
    lines_count = int(meta.get('lines') or 0)
    key_hint = api_events.hint_for(api_key)
    req_id = api_events.start(node_id, provider=gid, model=target_model, lines=lines_count, key_hint=key_hint)

    raw_bytes = json.dumps(body, ensure_ascii=False).encode('utf-8')
    req = urllib.request.Request(url, data=raw_bytes, headers=headers, method='POST')
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = json.loads(resp.read().decode('utf-8', errors='replace'))
    except urllib.error.HTTPError as err:
        detail = err.read().decode('utf-8', errors='replace')[:300]
        api_events.finish(
            req_id, node_id,
            ok=False, provider=gid, model=target_model, lines=lines_count,
            latency_ms=int((time.perf_counter() - started) * 1000),
            http_status=int(err.code), error=f'HTTP {err.code}: {detail}', key_hint=key_hint,
        )
        if gid == '9router' and 'no active credentials' in detail.lower():
            if allow_gateway_fallback and _web2api_available_for_fallback():
                logger.warning(
                    '[local_gateways] 9Router returned no active credentials for %s; falling back to Gemini Web2API.',
                    target_model,
                )
                return chat(
                    'gemini_web2api', messages,
                    model=None, max_tokens=max_tokens, temperature=temperature,
                    timeout=timeout, response_format=response_format,
                    usage_out=usage_out, api_meta=api_meta,
                    allow_gateway_fallback=False,
                )
            raise RuntimeError(
                f'{cfg["name"]} has no active credentials for {target_model}. '
                f'Open {cfg["dashboard_url"]} -> Providers to sign in, or switch to Gemini Web2API (Port 8007).'
            ) from err
        raise RuntimeError(f'{cfg["name"]} HTTP {err.code}: {detail}') from err
    except Exception as err:
        api_events.finish(
            req_id, node_id,
            ok=False, provider=gid, model=target_model, lines=lines_count,
            latency_ms=int((time.perf_counter() - started) * 1000),
            http_status=0, error=str(err), key_hint=key_hint,
        )
        raise RuntimeError(f'{cfg["name"]} unreachable on {cfg["endpoint"]}: {err}') from err

    choices = payload.get('choices') or []
    content = ''
    if choices and isinstance(choices[0], dict):
        msg = choices[0].get('message') or {}
        raw_content = msg.get('content')
        if isinstance(raw_content, str):
            content = raw_content.strip()
        elif isinstance(raw_content, list):
            parts = [str(p.get('text') or '') for p in raw_content if isinstance(p, dict)]
            content = ''.join(parts).strip()

    usage = payload.get('usage') or {}
    prompt_toks = int(usage.get('prompt_tokens') or 0) if isinstance(usage, dict) else 0
    out_toks = int(usage.get('completion_tokens') or 0) if isinstance(usage, dict) else 0
    if usage_out is not None and isinstance(usage, dict):
        usage_out['prompt_tokens'] = prompt_toks
        usage_out['candidates_tokens'] = out_toks

    api_events.finish(
        req_id, node_id,
        ok=bool(content), provider=gid, model=target_model, lines=lines_count,
        latency_ms=int((time.perf_counter() - started) * 1000),
        prompt_tokens=prompt_toks, output_tokens=out_toks,
        http_status=200, error='' if content else 'Empty response content', key_hint=key_hint,
    )
    if not content:
        raise RuntimeError(f'{cfg["name"]} returned an empty reply for model {target_model}.')
    return content


def test_gateway(gateway_id: str) -> dict[str, Any]:
    """Run a quick live completion test against the gateway (no cross-gateway fallback)."""
    gid = _validate_gateway_id(gateway_id)
    cfg = get_config(gid)
    t0 = time.perf_counter()
    reply = chat(
        gid,
        [{'role': 'user', 'content': 'Reply with exactly the word OK.'}],
        model=cfg['translate_model'],
        max_tokens=32,
        temperature=0.0,
        timeout=30.0,
        allow_gateway_fallback=False,
    )
    return {
        'ok': True,
        'gateway_id': gid,
        'model': cfg['translate_model'],
        'latency_ms': int((time.perf_counter() - t0) * 1000),
        'reply': reply[:80],
    }


# ---------------------------------------------------------------------------
# Multimodal Audio Transcription via 9Router / Gemini Web2API
# ---------------------------------------------------------------------------

_ASR_CHUNK_SECONDS = 120.0
_TIME_STR_RE = re.compile(r'^(?:(\d+):)?(\d{1,2}):(\d{1,2}(?:\.\d+)?)$')
_FENCE_RE = re.compile(r'```(?:json)?\s*(.*?)```', re.DOTALL | re.IGNORECASE)


def _parse_seconds(value: Any) -> float | None:
    if isinstance(value, (int, float)):
        val = float(value)
        return val if val >= 0 else None
    text = str(value or '').strip().replace(',', '.')
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except ValueError:
        pass
    match = _TIME_STR_RE.match(text)
    if match:
        hours = int(match.group(1) or 0)
        minutes = int(match.group(2))
        seconds = float(match.group(3))
        return hours * 3600.0 + minutes * 60.0 + seconds
    return None


def _extract_json_object(raw: str) -> dict[str, Any]:
    cleaned = str(raw or '').strip()
    fence = _FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
        if isinstance(parsed, list):
            return {'segments': parsed}
    except json.JSONDecodeError:
        pass
    # Fallback: locate outermost {...}
    start = cleaned.find('{')
    end = cleaned.rfind('}')
    if start >= 0 and end > start:
        parsed = json.loads(cleaned[start:end + 1])
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f'Gateway ASR returned non-JSON output: {cleaned[:200]}')


def _probe_duration(ffprobe: str | None, media_path: str) -> float:
    if not ffprobe:
        return 0.0
    try:
        res = subprocess.run(
            [ffprobe, '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', media_path],
            capture_output=True, text=True, check=True, timeout=20,
        )
        return max(0.0, float(res.stdout.strip() or '0'))
    except Exception:
        return 0.0


def _encode_asr_mp3_chunk(ffmpeg: str, media_path: str, out_mp3: Path, start: float, duration: float | None) -> None:
    cmd = [ffmpeg, '-y', '-v', 'error']
    if start > 0:
        cmd.extend(['-ss', f'{start:.3f}'])
    cmd.extend(['-i', media_path, '-vn'])
    if duration is not None and duration > 0:
        cmd.extend(['-t', f'{duration:.3f}'])
    cmd.extend([
        '-af', 'highpass=f=85,lowpass=f=7500,loudnorm=I=-16:TP=-1.5:LRA=11',
        '-ac', '1', '-ar', '16000', '-c:a', 'libmp3lame', '-b:a', '64k',
        str(out_mp3),
    ])
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    if proc.returncode != 0 or not out_mp3.is_file() or out_mp3.stat().st_size < 256:
        # Fallback without loudnorm on tiny clips
        fb = [ffmpeg, '-y', '-v', 'error']
        if start > 0:
            fb.extend(['-ss', f'{start:.3f}'])
        fb.extend(['-i', media_path, '-vn'])
        if duration is not None and duration > 0:
            fb.extend(['-t', f'{duration:.3f}'])
        fb.extend(['-ac', '1', '-ar', '16000', '-c:a', 'libmp3lame', '-b:a', '64k', str(out_mp3)])
        subprocess.run(fb, check=True, capture_output=True, text=True, timeout=180)


def _transcribe_mp3_bytes_via_gateway(
    gateway_id: str,
    mp3_bytes: bytes,
    *,
    language: str | None = None,
    chunk_duration: float = 0.0,
    model_override: str | None = None,
) -> dict[str, Any]:
    cfg = get_config(gateway_id)
    model = (model_override or cfg['asr_model']).strip()
    b64 = base64.b64encode(mp3_bytes).decode('ascii')
    lang_hint = f'Spoken language hint: {language}. ' if language else 'Auto-detect the spoken language. '
    dur_hint = f'This audio clip is {chunk_duration:.1f} seconds long. ' if chunk_duration > 0 else ''
    prompt = (
        'You are a precise movie/video speech transcription engine. '
        f'{lang_hint}{dur_hint}'
        'Transcribe EVERY spoken line verbatim in its original spoken language (do NOT translate). '
        'Return ONLY valid JSON with this exact schema:\n'
        '{"language": "<iso-639-1 code e.g. zh, en, km, th, vi, ja, ko>", '
        '"segments": [{"start": 0.0, "end": 2.5, "speaker": "Speaker 1", "gender": "Male|Female", "text": "..."}]}\n'
        'Rules: start and end MUST be numbers in seconds relative to the start of this clip; '
        'keep segments natural sentence-length; omit pure silence/music; output JSON only.'
    )

    # For Gemini Web2API, try native Gemini generateContent with inlineData first (cleanest audio support).
    if gateway_id == 'gemini_web2api':
        origin = _base_origin(cfg['endpoint'])
        native_url = f'{origin}/v1beta/models/{urllib.parse.quote(model, safe="")}:generateContent'
        native_body = {
            'contents': [{
                'role': 'user',
                'parts': [
                    {'inlineData': {'mimeType': 'audio/mp3', 'data': b64}},
                    {'text': prompt},
                ],
            }],
        }
        headers = {'Content-Type': 'application/json', 'Accept': 'application/json'}
        api_key = _gateway_api_key(gateway_id)
        if api_key:
            headers['Authorization'] = f'Bearer {api_key}'
        req = urllib.request.Request(
            native_url,
            data=json.dumps(native_body).encode('utf-8'),
            headers=headers,
            method='POST',
        )
        try:
            with urllib.request.urlopen(req, timeout=180) as resp:
                data = json.loads(resp.read().decode('utf-8', errors='replace'))
            candidates = data.get('candidates') or []
            if candidates:
                parts = ((candidates[0].get('content') or {}).get('parts') or [])
                text = ''.join(str(p.get('text') or '') for p in parts if isinstance(p, dict)).strip()
                if text:
                    return _extract_json_object(text)
        except Exception as err:
            logger.info('[local_gateways] Gemini Web2API native audio endpoint fell back to OpenAI input_audio: %s', err)

    messages = [{
        'role': 'user',
        'content': [
            {'type': 'text', 'text': prompt},
            {'type': 'input_audio', 'input_audio': {'data': b64, 'format': 'mp3'}},
        ],
    }]
    try:
        raw = chat(
            gateway_id,
            messages,
            model=model,
            max_tokens=16384,
            temperature=0.0,
            timeout=180.0,
            response_format={'type': 'json_object'},
        )
    except RuntimeError:
        # Some routed models reject response_format=json_object on multimodal requests
        raw = chat(
            gateway_id,
            messages,
            model=model,
            max_tokens=16384,
            temperature=0.0,
            timeout=180.0,
        )
    return _extract_json_object(raw)


class GatewaySTTProvider:
    """Speech-to-text provider backed by 9Router (20128) or Gemini Web2API (8007)."""

    def __init__(self, gateway_id: str) -> None:
        self.gateway_id = _validate_gateway_id(gateway_id)

    def transcribe(
        self,
        file_path: str,
        progress_callback: Callable[[int, float], None] | None = None,
        should_cancel: Callable[[], bool] | None = None,
        language: str | None = None,
        beam_size: int = 5,
        word_timestamps: bool = False,
    ) -> dict[str, Any]:
        del beam_size, word_timestamps
        from .main import find_media_tool

        cfg = get_config(self.gateway_id)
        if not is_running(self.gateway_id, timeout=1.5):
            if self.gateway_id == '9router' and _web2api_available_for_fallback():
                logger.warning(
                    '[local_gateways] 9Router is offline on port %s; falling back to Gemini Web2API for transcription.',
                    cfg['port'],
                )
                effective_gid = 'gemini_web2api'
                cfg = get_config(effective_gid)
                effective_model = cfg['asr_model']
            else:
                raise RuntimeError(
                    f'{cfg["name"]} is not running on port {cfg["port"]}. '
                    'Start it in AI Models -> Core AI Gateway first.'
                )
        elif self.gateway_id == '9router':
            effective_gid, effective_model = _resolve_9router_route(
                cfg['asr_model'], want_audio=True, allow_gateway_fallback=True,
            )
            cfg = get_config(effective_gid)
        else:
            effective_gid = self.gateway_id
            effective_model = cfg['asr_model']

        ffmpeg = find_media_tool('ffmpeg')
        ffprobe = find_media_tool('ffprobe')
        if not ffmpeg:
            raise RuntimeError('FFmpeg is required to prepare audio for gateway transcription.')

        total_duration = _probe_duration(ffprobe, file_path)
        if total_duration > _ASR_CHUNK_SECONDS + 30.0:
            chunks: list[tuple[float, float]] = []
            pos = 0.0
            while pos < total_duration:
                dur = min(_ASR_CHUNK_SECONDS, total_duration - pos)
                if dur >= 0.4:
                    chunks.append((pos, dur))
                pos += _ASR_CHUNK_SECONDS
        else:
            chunks = [(0.0, total_duration if total_duration > 0 else 0.0)]

        segments: list[dict[str, Any]] = []
        detected_lang = language or ''
        cancelled = False

        with tempfile.TemporaryDirectory(prefix='dubvibe-gw-asr-') as tmpdir:
            for idx, (offset, dur) in enumerate(chunks):
                if should_cancel and should_cancel():
                    cancelled = True
                    break
                mp3_path = Path(tmpdir) / f'chunk_{idx:03d}.mp3'
                _encode_asr_mp3_chunk(ffmpeg, file_path, mp3_path, offset, dur if dur > 0 else None)
                parsed = _transcribe_mp3_bytes_via_gateway(
                    effective_gid,
                    mp3_path.read_bytes(),
                    language=language,
                    chunk_duration=dur,
                    model_override=effective_model,
                )
                if not detected_lang and parsed.get('language'):
                    detected_lang = str(parsed['language']).strip().lower()[:10]
                for row in parsed.get('segments') or []:
                    if not isinstance(row, dict):
                        continue
                    text = str(row.get('text') or '').strip()
                    if not text:
                        continue
                    s = _parse_seconds(row.get('start'))
                    e = _parse_seconds(row.get('end'))
                    if s is None:
                        continue
                    if e is None or e <= s:
                        e = s + 1.5
                    if dur > 0:
                        s = min(s, dur)
                        e = min(max(e, s + 0.15), dur + 0.25)
                    seg: dict[str, Any] = {
                        'id': f'seg_{len(segments) + 1}',
                        'start': round(offset + s, 3),
                        'end': round(offset + e, 3),
                        'speaker': str(row.get('speaker') or 'Speaker 1').strip() or 'Speaker 1',
                        'text': text,
                    }
                    raw_gender = str(row.get('gender') or '').strip().lower()
                    if raw_gender in ('male', 'female'):
                        seg['gender'] = 'Male' if raw_gender == 'male' else 'Female'
                    segments.append(seg)
                if progress_callback is not None:
                    progress_callback(len(segments), offset + (dur if dur > 0 else 1.0))

        segments.sort(key=lambda item: (float(item['start']), float(item['end'])))
        for i, seg in enumerate(segments, start=1):
            seg['id'] = f'seg_{i}'

        return {
            'provider': cfg['name'],
            'model': effective_model,
            'language': detected_lang or 'en',
            'segments': segments,
            'source_file': file_path,
            'cancelled': cancelled,
            'status': 'ok',
        }
