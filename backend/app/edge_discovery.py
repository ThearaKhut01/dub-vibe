"""Local egress discovery for the Edge TTS (WARP) pool.

Finds local proxy ports (Cloudflare WARP, Clash, v2rayN, generic SOCKS/HTTP
proxies, browser-bridge hubs), detects which protocol each one speaks, reads the
Windows system proxy, imports proxy servers from running Chromium-based browser
command lines, and benchmarks candidates against Microsoft's speech endpoint.
"""
from __future__ import annotations

import asyncio
import os
import re
import socket
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.parse import urlsplit

from . import edge_bridge
from .providers import get_storage_dir

PROXY_SCHEMES = ('http', 'https', 'socks5', 'socks5h', 'socks4', 'socks4a')
NO_PROXY_SCHEMES = ('direct', 'none', 'off')

# (port, label) — cloudflare WARP first, then common local proxy clients, then
# the Chrome bridge hub port.
LOCAL_PORT_CANDIDATES: tuple[tuple[int, str], ...] = (
    (40000, 'Cloudflare WARP'),
    (40001, 'Cloudflare WARP alt'),
    (40002, 'Cloudflare WARP alt'),
    (40003, 'Cloudflare WARP alt'),
    (40004, 'Cloudflare WARP alt'),
    (20199, 'Chrome bridge hub'),
    (9090, 'Proxy 9090'),
    (7890, 'Clash'),
    (7897, 'Clash Verge'),
    (10809, 'v2rayN HTTP'),
    (10808, 'v2rayN SOCKS'),
    (1080, 'SOCKS proxy'),
    (8888, 'HTTP proxy 8888'),
    (8080, 'HTTP proxy 8080'),
    (3128, 'HTTP proxy 3128'),
)

SPEECH_VOICES_URL = (
    'https://speech.platform.bing.com/consumer/speech/synthesize/readaloud/'
    'voices/list?trustedclienttoken=6A5AA1D4EAFF4E9FB37E23D68491D6F4'
)

_SYSTEM_PROXY_KEY = r'Software\Microsoft\Windows\CurrentVersion\Internet Settings'


def parse_proxy_url(raw: Any) -> str | None:
    """Normalize a proxy string to ``scheme://[user:pass@]host:port``."""
    if not isinstance(raw, str):
        return None
    text = raw.strip().strip('"').strip("'")
    if not text:
        return None
    if '://' in text:
        scheme, body = text.split('://', 1)
        scheme = scheme.lower()
        if scheme not in PROXY_SCHEMES:
            return None
    else:
        scheme = 'http'
        body = text
    body = body.strip().strip('/')
    if not body or any(ch.isspace() for ch in body):
        return None
    if '@' in body:
        auth, host_port = body.rsplit('@', 1)
        if not auth:
            return None
    else:
        auth, host_port = '', body
    if host_port.startswith('['):
        host, sep, port_text = host_port.rpartition(']:')
        if not sep:
            return None
        host = host[1:]
    else:
        host, sep, port_text = host_port.rpartition(':')
        if not sep:
            return None
    if not host:
        return None
    try:
        port = int(port_text)
    except ValueError:
        return None
    if not 1 <= port <= 65535:
        return None
    host_part = f'[{host}]' if ':' in host else host
    auth_part = f'{auth}@' if auth else ''
    return f'{scheme}://{auth_part}{host_part}:{port}'


def parse_windows_proxy_server(raw: str) -> list[str]:
    """Turn a WinINET ``ProxyServer`` value into normalized proxy URLs."""
    text = str(raw or '').strip()
    if not text:
        return []
    found: list[str] = []
    # WinINET per-protocol form: http=host:port;https=host:port;socks=host:port
    if '=' in text:
        for part in text.split(';'):
            if '=' not in part:
                continue
            protocol, _, address = part.partition('=')
            protocol = protocol.strip().lower()
            scheme = 'socks5' if protocol.startswith('socks') else 'http'
            url = parse_proxy_url(f'{scheme}://{address.strip()}')
            if url and url not in found:
                found.append(url)
        return found
    # Single host:port (maybe with a trailing /path)
    for candidate in text.split(';'):
        url = parse_proxy_url(candidate)
        if url and url not in found:
            found.append(url)
    return found


def detect_windows_system_proxy() -> dict[str, Any]:
    info: dict[str, Any] = {
        'enabled': False,
        'raw': '',
        'proxy_url': None,
        'proxies': [],
        'bypass': '',
    }
    if os.name != 'nt':
        return info
    try:
        import winreg
    except ImportError:  # pragma: no cover - non-Windows
        return info
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, _SYSTEM_PROXY_KEY) as key:
            def value(name: str) -> Any:
                try:
                    return winreg.QueryValueEx(key, name)[0]
                except OSError:
                    return None
            enabled = bool(value('ProxyEnable'))
            raw = str(value('ProxyServer') or '')
            bypass = str(value('ProxyOverride') or '')
    except OSError:
        return info
    urls = parse_windows_proxy_server(raw)
    info.update({
        'enabled': enabled,
        'raw': raw,
        'proxies': urls,
        'proxy_url': urls[0] if enabled and urls else None,
        'bypass': bypass,
    })
    return info


def _processes() -> list[dict[str, Any]]:
    try:
        import psutil
    except ImportError:  # pragma: no cover - dependency missing
        return []
    rows: list[dict[str, Any]] = []
    for proc in psutil.process_iter(['name', 'cmdline']):
        try:
            info = proc.info
        except Exception:  # noqa: BLE001
            continue
        name = str(info.get('name') or '')
        cmdline = info.get('cmdline') or []
        rows.append({'name': name, 'cmdline': [str(item) for item in cmdline]})
    return rows


def detect_urban_vpn(processes: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    local = os.environ.get('LOCALAPPDATA') or str(os.path.expanduser('~'))
    program_files = os.environ.get('PROGRAMFILES', r'C:\Program Files')
    program_files_x86 = os.environ.get('PROGRAMFILES(X86)', r'C:\Program Files (x86)')
    candidates = [
        os.path.join(local, 'Programs', 'UrbanVPN'),
        os.path.join(program_files, 'UrbanVPN'),
        os.path.join(program_files_x86, 'UrbanVPN'),
        os.path.join(program_files, 'Urban VPN'),
        os.path.join(program_files_x86, 'Urban VPN'),
    ]
    installed_path = next((path for path in candidates if os.path.isdir(path)), None)
    rows = processes if processes is not None else _processes()
    running = any('urban' in row['name'].lower() for row in rows)
    return {
        'installed': bool(installed_path) or running,
        'path': installed_path,
        'running': running,
    }


def _probe_open(host: str, port: int, timeout: float) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_proxy_protocol(host: str, port: int, timeout: float = 0.55) -> dict[str, Any]:
    """Probe an open localhost port and report whether it speaks SOCKS5 or HTTP."""
    started = time.perf_counter()
    # SOCKS5 greeting: version 5, one method, no-auth.
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(b'\x05\x01\x00')
            reply = sock.recv(2)
            if len(reply) == 2 and reply[0] == 0x05 and reply[1] in (0x00, 0x02, 0xFF):
                return {
                    'protocol': 'socks5',
                    'latency_ms': round((time.perf_counter() - started) * 1000, 1),
                    'detail': 'SOCKS5 greeting accepted',
                }
    except OSError:
        pass
    started = time.perf_counter()
    # HTTP proxy: CONNECT to Microsoft's speech host.
    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            sock.settimeout(timeout)
            sock.sendall(
                b'CONNECT speech.platform.bing.com:443 HTTP/1.1\r\n'
                b'Host: speech.platform.bing.com:443\r\n'
                b'Proxy-Connection: close\r\n\r\n'
            )
            reply = sock.recv(256)
            if reply.startswith(b'HTTP/'):
                return {
                    'protocol': 'http',
                    'latency_ms': round((time.perf_counter() - started) * 1000, 1),
                    'detail': reply.split(b'\r\n', 1)[0].decode('latin-1', 'replace')[:80],
                }
    except OSError:
        pass
    return {'protocol': None, 'latency_ms': None, 'detail': 'port open, protocol not detected'}


def probe_local_port(host: str, port: int, label: str, timeout: float = 0.55) -> dict[str, Any]:
    """Probe one candidate port; returns entry dict with ``open`` flag."""
    started = time.perf_counter()
    entry: dict[str, Any] = {
        'host': host,
        'port': port,
        'label': label,
        'open': False,
        'protocol': None,
        'url': None,
        'latency_ms': None,
        'detail': '',
    }
    if (port == edge_bridge.bridge_server.port and edge_bridge.bridge_server.running):
        # Our own WS hub listens here; it is not an HTTP/SOCKS proxy.
        status = edge_bridge.bridge_status()
        entry.update({
            'open': True,
            'protocol': 'dubvibe_bridge',
            'latency_ms': round((time.perf_counter() - started) * 1000, 1),
            'detail': f"Chrome bridge hub ({status.get('worker_count', 0)} worker(s))",
            'bridge': True,
        })
        return entry
    if not _probe_open(host, port, timeout):
        return entry
    entry['open'] = True
    detected = detect_proxy_protocol(host, port, timeout)
    protocol = detected.get('protocol')
    entry['protocol'] = protocol
    entry['latency_ms'] = round((time.perf_counter() - started) * 1000, 1)
    entry['detail'] = detected.get('detail', '')
    if protocol == 'socks5':
        entry['url'] = f'socks5://{host}:{port}'
    elif protocol == 'http':
        entry['url'] = f'http://{host}:{port}'
    return entry


def scan_local_egresses(
    *, host: str = '127.0.0.1', timeout: float = 0.55,
    extra_ports: list[int] | None = None,
) -> dict[str, Any]:
    """Scan common local ports plus optional configured ports in parallel."""
    candidates: list[tuple[int, str]] = list(LOCAL_PORT_CANDIDATES)
    known_ports = {port for port, _label in candidates}
    for port in extra_ports or []:
        try:
            number = int(port)
        except (TypeError, ValueError):
            continue
        if 1 <= number <= 65535 and number not in known_ports:
            candidates.append((number, f'Configured port {number}'))
            known_ports.add(number)
    workers = max(1, min(16, len(candidates)))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(
            lambda item: probe_local_port(host, item[0], item[1], timeout), candidates,
        ))
    open_entries = [entry for entry in results if entry['open']]
    return {
        'proxies': open_entries,
        'system_proxy': detect_windows_system_proxy(),
        'urban_vpn': detect_urban_vpn(),
        'bridge': edge_bridge.bridge_status(),
    }


def _collect_browser_proxy_flags(rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    found: list[dict[str, str]] = []
    browser_names = ('chrome', 'msedge', 'brave', 'chromium', 'vivaldi', 'opera')
    for row in rows:
        name = row['name'].lower()
        if not any(token in name for token in browser_names):
            continue
        args = row['cmdline']
        for index, arg in enumerate(args):
            value = ''
            if arg.startswith('--proxy-server='):
                value = arg.split('=', 1)[1]
            elif arg == '--proxy-server' and index + 1 < len(args):
                value = args[index + 1]
            if not value:
                continue
            # Chrome accepts per-scheme lists like "http=h:p;socks=s:p".
            pieces = value.split(';') if '=' in value else [value]
            for piece in pieces:
                candidate = piece.split('=', 1)[1] if '=' in piece else piece
                scheme = 'http'
                if '=' in piece:
                    key = piece.split('=', 1)[0].strip().lower()
                    if 'socks' in key:
                        scheme = 'socks5'
                url = parse_proxy_url(f'{scheme}://{candidate.strip()}') if '://' not in candidate \
                    else parse_proxy_url(candidate)
                if url:
                    found.append({
                        'url': url,
                        'label': f'{row["name"]} proxy',
                        'source': 'browser-flag',
                    })
    return found


def import_chrome_proxies() -> dict[str, Any]:
    """Collect usable proxy URLs from the system proxy and running browsers."""
    rows = _processes()
    system = detect_windows_system_proxy()
    proxies: list[dict[str, str]] = []
    seen: set[str] = set()

    def add(url: str | None, label: str, source: str) -> None:
        if not url or url in seen:
            return
        seen.add(url)
        proxies.append({'url': url, 'label': label, 'source': source})

    for url in system.get('proxies', []):
        add(url, 'Windows system proxy', 'system-proxy')
    for item in _collect_browser_proxy_flags(rows):
        add(item['url'], item['label'], item['source'])
    env_proxy = os.environ.get('HTTPS_PROXY') or os.environ.get('HTTP_PROXY')
    if env_proxy:
        add(parse_proxy_url(env_proxy), 'Environment proxy', 'env')
    return {
        'proxies': proxies,
        'system_proxy': system,
        'urban_vpn': detect_urban_vpn(rows),
        'bridge': edge_bridge.bridge_status(),
    }


async def test_proxy_against_edge(
    proxy_url: str, *, timeout: float = 4.5, host: str = 'speech.platform.bing.com',
) -> dict[str, Any]:
    """Open an HTTPS request to Microsoft's speech host through ``proxy_url``."""
    result: dict[str, Any] = {
        'url': proxy_url, 'ok': False, 'status': None, 'latency_ms': None, 'error': '',
    }
    normalized = parse_proxy_url(proxy_url)
    if not normalized:
        result['error'] = 'not a proxy URL'
        return result
    started = time.perf_counter()
    connector = None
    session = None
    try:
        import aiohttp
        from aiohttp_socks import ProxyConnector

        connect_url = normalized.replace('socks5h://', 'socks5://', 1)
        connector = ProxyConnector.from_url(connect_url, rdns=True)
        client_timeout = aiohttp.ClientTimeout(total=timeout)
        session = aiohttp.ClientSession(connector=connector, timeout=client_timeout)
        async with session.get(SPEECH_VOICES_URL, allow_redirects=False) as response:
            result['status'] = response.status
            result['ok'] = True
            result['latency_ms'] = round((time.perf_counter() - started) * 1000, 1)
            if response.status >= 400:
                result['error'] = f'HTTP {response.status}'
    except Exception as exc:  # noqa: BLE001
        result['error'] = re.sub(r'\s+', ' ', str(exc) or type(exc).__name__)[:180]
        result['latency_ms'] = round((time.perf_counter() - started) * 1000, 1)
    finally:
        if session is not None:
            await session.close()
        elif connector is not None:
            await connector.close()
    return result


async def benchmark_proxies(
    proxies: list[str], *, timeout: float = 4.5, concurrency: int = 6,
) -> list[dict[str, Any]]:
    """Test several proxies concurrently, healthy/fast first."""
    cleaned: list[str] = []
    for raw in proxies:
        url = parse_proxy_url(raw)
        if url and url not in cleaned:
            cleaned.append(url)
    semaphore = asyncio.Semaphore(max(1, min(12, concurrency)))

    async def run(url: str) -> dict[str, Any]:
        async with semaphore:
            return await test_proxy_against_edge(url, timeout=timeout)

    results = await asyncio.gather(*(run(url) for url in cleaned))
    results.sort(key=lambda item: (
        0 if item['ok'] and not item.get('error') else 1,
        item.get('latency_ms') if item.get('latency_ms') is not None else 1e12,
    ))
    return results


def configured_proxy_ports() -> list[int]:
    """Ports from the saved Edge WARP pool so scan can re-check them."""
    from . import edge_warp

    ports: list[int] = []
    for entry in edge_warp.resolve_egress_list():
        if entry.is_bridge or not entry.proxy:
            continue
        try:
            port = urlsplit(entry.proxy).port
        except ValueError:
            port = None
        if port:
            ports.append(int(port))
    return ports


def storage_data_dir() -> str:
    return str(get_storage_dir('data'))


_ = subprocess  # kept for future launchers; avoids unused import in some linters
