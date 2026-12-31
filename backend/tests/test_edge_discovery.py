"""Local egress discovery: URL parsing, protocol probe, scan, import, API routes."""
from __future__ import annotations

import asyncio
import socket
import threading

import pytest

from backend.app import edge_bridge, edge_discovery, edge_warp


def test_parse_proxy_url_normalizes_and_rejects():
    assert edge_discovery.parse_proxy_url('127.0.0.1:40000') == 'http://127.0.0.1:40000'
    assert edge_discovery.parse_proxy_url('SOCKS5://127.0.0.1:40000/') == 'socks5://127.0.0.1:40000'
    assert edge_discovery.parse_proxy_url('user:pass@10.0.0.2:1080') == 'http://user:pass@10.0.0.2:1080'
    assert edge_discovery.parse_proxy_url('http://[::1]:7890') == 'http://[::1]:7890'
    assert edge_discovery.parse_proxy_url('ftp://127.0.0.1:21') is None
    assert edge_discovery.parse_proxy_url('not a proxy') is None
    assert edge_discovery.parse_proxy_url('http://127.0.0.1') is None
    assert edge_discovery.parse_proxy_url('http://127.0.0.1:99999') is None
    assert edge_discovery.parse_proxy_url(None) is None


def test_parse_windows_proxy_server_variants():
    assert edge_discovery.parse_windows_proxy_server('127.0.0.1:7890') == ['http://127.0.0.1:7890']
    assert edge_discovery.parse_windows_proxy_server(
        'http=127.0.0.1:7890;https=127.0.0.1:7891;socks=127.0.0.1:1080',
    ) == ['http://127.0.0.1:7890', 'http://127.0.0.1:7891', 'socks5://127.0.0.1:1080']
    assert edge_discovery.parse_windows_proxy_server('') == []
    assert edge_discovery.parse_windows_proxy_server('bogus') == []


def _listener(handler):
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(('127.0.0.1', 0))
    server.listen(4)
    port = server.getsockname()[1]
    stop = threading.Event()

    def serve():
        server.settimeout(0.2)
        while not stop.is_set():
            try:
                conn, _addr = server.accept()
            except OSError:
                continue
            threading.Thread(target=handler, args=(conn,), daemon=True).start()

    thread = threading.Thread(target=serve, daemon=True)
    thread.start()
    return port, stop, server


def test_detect_proxy_protocol_socks5_and_http():
    def socks_handler(conn):
        try:
            conn.settimeout(1.0)
            greeting = conn.recv(16)
            if greeting.startswith(b'\x05'):
                conn.sendall(b'\x05\x00')
        except OSError:
            pass
        finally:
            conn.close()

    def http_handler(conn):
        try:
            conn.settimeout(1.0)
            conn.recv(512)
            conn.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
        except OSError:
            pass
        finally:
            conn.close()

    socks_port, socks_stop, socks_server = _listener(socks_handler)
    http_port, http_stop, http_server = _listener(http_handler)
    try:
        assert edge_discovery.detect_proxy_protocol('127.0.0.1', socks_port)['protocol'] == 'socks5'
        assert edge_discovery.detect_proxy_protocol('127.0.0.1', http_port)['protocol'] == 'http'
        entry = edge_discovery.probe_local_port('127.0.0.1', socks_port, 'test socks')
        assert entry['open'] is True
        assert entry['protocol'] == 'socks5'
        assert entry['url'] == f'socks5://127.0.0.1:{socks_port}'
    finally:
        socks_stop.set()
        http_stop.set()
        socks_server.close()
        http_server.close()


def test_scan_local_egresses_reports_open_extra_port_and_system_info(monkeypatch):
    def http_handler(conn):
        try:
            conn.settimeout(1.0)
            conn.recv(512)
            conn.sendall(b'HTTP/1.1 200 Connection established\r\n\r\n')
        except OSError:
            pass
        finally:
            conn.close()

    port, stop, server = _listener(http_handler)
    try:
        monkeypatch.setattr(edge_discovery, 'LOCAL_PORT_CANDIDATES', ((port, 'test http'),))
        monkeypatch.setattr(edge_discovery, 'detect_windows_system_proxy', lambda: {
            'enabled': False, 'raw': '', 'proxy_url': None, 'proxies': [], 'bypass': '',
        })
        monkeypatch.setattr(edge_discovery, 'detect_urban_vpn', lambda processes=None: {
            'installed': False, 'path': None, 'running': False,
        })
        result = edge_discovery.scan_local_egresses(timeout=0.6)
        assert len(result['proxies']) == 1
        assert result['proxies'][0]['url'] == f'http://127.0.0.1:{port}'
        assert result['proxies'][0]['protocol'] == 'http'
        # A closed extra port is not reported.
        probe = edge_discovery.probe_local_port('127.0.0.1', 1, 'closed', timeout=0.3)
        assert probe['open'] is False
    finally:
        stop.set()
        server.close()


def test_import_chrome_proxies_collects_system_and_env(monkeypatch):
    monkeypatch.setattr(edge_discovery, '_processes', lambda: [
        {'name': 'chrome.exe', 'cmdline': ['chrome.exe', '--proxy-server=socks5://127.0.0.1:1080']},
        {'name': 'msedge.exe', 'cmdline': ['msedge.exe', '--proxy-server=http=127.0.0.1:8080;https=127.0.0.1:8443']},
        {'name': 'notepad.exe', 'cmdline': ['notepad.exe']},
    ])
    monkeypatch.setattr(edge_discovery, 'detect_windows_system_proxy', lambda: {
        'enabled': True, 'raw': '127.0.0.1:7890', 'proxy_url': 'http://127.0.0.1:7890',
        'proxies': ['http://127.0.0.1:7890'], 'bypass': '',
    })
    monkeypatch.setenv('HTTPS_PROXY', 'http://127.0.0.1:7890')
    monkeypatch.setattr(edge_bridge, 'bridge_status', lambda: {'running': False})
    result = edge_discovery.import_chrome_proxies()
    urls = [item['url'] for item in result['proxies']]
    assert urls[0] == 'http://127.0.0.1:7890'
    assert 'socks5://127.0.0.1:1080' in urls
    assert 'http://127.0.0.1:8080' in urls
    assert 'http://127.0.0.1:8443' in urls
    assert len(urls) == len(set(urls))


def test_benchmark_proxies_sorts_ok_and_fast_first(monkeypatch):
    async def fake_test(proxy_url, *, timeout=4.5, host='speech.platform.bing.com'):
        data = {
            'http://127.0.0.1:1': {'ok': True, 'status': 200, 'latency_ms': 900.0, 'error': ''},
            'http://127.0.0.1:2': {'ok': True, 'status': 200, 'latency_ms': 80.0, 'error': ''},
            'http://127.0.0.1:3': {'ok': False, 'status': None, 'latency_ms': 20.0, 'error': 'refused'},
        }
        return {'url': proxy_url, **data[proxy_url]}

    monkeypatch.setattr(edge_discovery, 'test_proxy_against_edge', fake_test)
    results = asyncio.run(edge_discovery.benchmark_proxies(
        ['http://127.0.0.1:1', 'http://127.0.0.1:3', 'http://127.0.0.1:2', 'http://127.0.0.1:2'],
    ))
    assert [item['url'] for item in results] == [
        'http://127.0.0.1:2', 'http://127.0.0.1:1', 'http://127.0.0.1:3',
    ]


def test_configured_proxy_ports_reads_pool(monkeypatch):
    entries = edge_warp.parse_egress_specs([
        'a=socks5://127.0.0.1:41001', 'b=http://127.0.0.1:41002', 'chrome-bridge', 'direct',
    ])
    monkeypatch.setattr(edge_warp, 'resolve_egress_list', lambda *args, **kwargs: entries)
    assert sorted(edge_discovery.configured_proxy_ports()) == [41001, 41002]


def test_discovery_and_bridge_routes(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import main

    monkeypatch.setattr(edge_discovery, 'scan_local_egresses', lambda **kwargs: {
        'proxies': [{'host': '127.0.0.1', 'port': 40000, 'label': 'Cloudflare WARP',
                     'open': True, 'protocol': 'socks5', 'url': 'socks5://127.0.0.1:40000',
                     'latency_ms': 4.0, 'detail': 'SOCKS5 greeting accepted'}],
        'system_proxy': {'enabled': False, 'raw': '', 'proxy_url': None, 'proxies': [], 'bypass': ''},
        'urban_vpn': {'installed': False, 'path': None, 'running': False},
        'bridge': edge_bridge.bridge_status(),
    })
    monkeypatch.setattr(edge_discovery, 'import_chrome_proxies', lambda: {
        'proxies': [{'url': 'http://127.0.0.1:7890', 'label': 'Windows system proxy', 'source': 'system-proxy'}],
        'system_proxy': {'enabled': True, 'raw': '127.0.0.1:7890',
                         'proxy_url': 'http://127.0.0.1:7890',
                         'proxies': ['http://127.0.0.1:7890'], 'bypass': ''},
        'urban_vpn': {'installed': False, 'path': None, 'running': False},
        'bridge': edge_bridge.bridge_status(),
    })

    async def fake_benchmark(urls, **kwargs):
        return [{'url': url, 'ok': True, 'status': 200, 'latency_ms': 55.0, 'error': ''} for url in urls]

    monkeypatch.setattr(edge_discovery, 'benchmark_proxies', fake_benchmark)
    monkeypatch.setattr(edge_bridge, 'bridge_status', lambda: {
        'running': False, 'host': '127.0.0.1', 'port': 20199, 'url': 'ws://127.0.0.1:20199',
        'worker_count': 0, 'workers': [], 'extension_dir': str(tmp_path),
        'extension_webstore_url': edge_bridge.URBAN_VPN_WEBSTORE_URL, 'error': None,
    })
    client = TestClient(main.app)

    scan = client.get('/api/tts/edge-warp/scan')
    assert scan.status_code == 200
    assert scan.json()['proxies'][0]['url'] == 'socks5://127.0.0.1:40000'

    imported = client.get('/api/tts/edge-warp/import-chrome')
    assert imported.status_code == 200
    assert imported.json()['proxies'][0]['url'] == 'http://127.0.0.1:7890'

    bench = client.post('/api/tts/edge-warp/benchmark', json={'proxies': ['http://127.0.0.1:7890']})
    assert bench.status_code == 200
    assert bench.json()['ok_count'] == 1
    bad = client.post('/api/tts/edge-warp/benchmark', json={'proxies': ['nope']})
    assert bad.status_code == 400

    bridge = client.get('/api/tts/edge-warp/bridge/status')
    assert bridge.status_code == 200
    assert bridge.json()['running'] is False


def test_warp_config_routes_roundtrip_and_validate(tmp_path, monkeypatch):
    from fastapi.testclient import TestClient
    from backend.app import main

    config_file = tmp_path / 'edge_warp.json'
    monkeypatch.setattr(edge_warp, 'config_path', lambda: config_file)
    for name in ('EDGE_WARP_PROXIES', 'WARP_PROXIES', 'WARP_PROXY', 'EDGE_WARP_PROXY',
                 'EDGE_WARP_PER_EGRESS_CONCURRENCY'):
        monkeypatch.delenv(name, raising=False)

    async def fake_status(**kwargs):
        return {'ok': True, 'warp': 'on', 'warp_on': True, 'pool': {}, 'bridge': {}}

    monkeypatch.setattr(edge_warp, 'check_warp_status', fake_status)
    monkeypatch.setattr(edge_bridge, 'maybe_autostart', lambda: {'running': False})
    client = TestClient(main.app)

    initial = client.get('/api/tts/edge-warp/config')
    assert initial.status_code == 200
    assert initial.json()['per_egress_concurrency'] >= 1

    saved = client.put('/api/tts/edge-warp/config', json={
        'proxies': ['a=socks5://127.0.0.1:40000', 'chrome-bridge', 'direct'],
        'per_egress_concurrency': 5,
    })
    assert saved.status_code == 200
    body = saved.json()
    assert body['saved'] is True
    assert body['proxies'] == ['a=socks5://127.0.0.1:40000', 'chrome-bridge', 'direct']
    assert body['per_egress_concurrency'] == 5
    assert config_file.is_file()

    invalid = client.put('/api/tts/edge-warp/config', json={'proxies': []})
    assert invalid.status_code == 400
