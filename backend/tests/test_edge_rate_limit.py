"""Edge TTS under pressure: refused handshakes, dropped connections, stalled sockets.

Microsoft's voice service answers 429 when it is asked for too much at once,
closes the socket when it is busy, and can leave a request waiting forever. Each
of these passes on its own. So each one is waited out — by every worker at once —
instead of ending the line, blacklisting the engine, or quietly changing voice.
"""
from __future__ import annotations

import asyncio
import sys
import time
import types
from pathlib import Path

import pytest
from aiohttp import client_exceptions

from backend.app import providers

TICKS = 10_000_000


async def _no_sleep(_seconds: float) -> None:
    return None


async def _no_wait(_self) -> None:
    return None


def _fast(monkeypatch: pytest.MonkeyPatch) -> None:
    """Retry pauses and the request jitter are real waits in production; here nothing waits.

    The cooldown is read from the clock, so a sleep that returns at once is not
    enough — without the second patch `wait()` would spin for the whole pause.
    """
    monkeypatch.setattr(providers.asyncio, 'sleep', _no_sleep)
    monkeypatch.setattr(providers._SharedCooldown, 'wait', _no_wait)


def _install_edge(monkeypatch: pytest.MonkeyPatch, save, calls: list | None = None) -> None:
    """Install a fake edge_tts whose Communicate runs `save(self, path)`."""

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            self.voice = voice
            self.boundary = kwargs.get('boundary')
            if calls is not None:
                calls.append(voice)

        async def save(self, path: str) -> None:
            await save(self, path)

    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))


def _request_details():
    """What aiohttp attaches to an error in production: the request it was making."""
    from multidict import CIMultiDict
    from yarl import URL

    import aiohttp

    url = URL('wss://speech.platform.bing.com/consumer/speech/synthesize/readahead/edge/encoder')
    return aiohttp.RequestInfo(url, 'GET', CIMultiDict(), url)


def _refused(status: int, with_details: bool = True) -> client_exceptions.WSServerHandshakeError:
    details = _request_details() if with_details else None
    return client_exceptions.WSServerHandshakeError(details, (), status=status, message='refused')


def _disconnect() -> client_exceptions.ClientConnectorError:
    return client_exceptions.ClientConnectorError(None, OSError(10061, 'connection refused'))


def test_a_refused_handshake_is_retried_with_a_growing_pause_then_reported(monkeypatch, tmp_path):
    attempts: list[str] = []
    pauses: list[float] = []

    async def refused(self, path):
        raise _refused(429)

    _install_edge(monkeypatch, refused, attempts)
    _fast(monkeypatch)
    real_extend = providers.edge_cooldown.extend
    monkeypatch.setattr(providers.edge_cooldown, 'extend',
                        lambda seconds: pauses.append(seconds) or real_extend(seconds))

    with pytest.raises(providers.SpeechRateLimitedError) as caught:
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
        ))

    assert len(attempts) == providers.EDGE_TRANSIENT_RETRIES + 1
    assert pauses == [2.0, 4.0, 8.0, 16.0]
    # The user is told what to do, and that it is not the voice that is at fault.
    assert 'HTTP 429' in str(caught.value) and 'resume with the same voice' in str(caught.value)


def test_a_blocked_handshake_is_reported_the_same_way(monkeypatch, tmp_path):
    attempts: list[str] = []

    async def blocked(self, path):
        raise _refused(403)

    _install_edge(monkeypatch, blocked, attempts)
    _fast(monkeypatch)

    with pytest.raises(providers.SpeechRateLimitedError, match='HTTP 403'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
        ))
    assert len(attempts) == providers.EDGE_TRANSIENT_RETRIES + 1


def test_a_dropped_connection_is_retried_not_reported_as_no_audio(monkeypatch, tmp_path):
    attempts: list[str] = []

    async def offline(self, path):
        raise _disconnect()

    _install_edge(monkeypatch, offline, attempts)
    _fast(monkeypatch)

    with pytest.raises(providers.SpeechRateLimitedError, match='connection failed'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
        ))
    assert len(attempts) == providers.EDGE_TRANSIENT_RETRIES + 1


def test_a_stalled_socket_is_cut_off_at_the_request_timeout(monkeypatch, tmp_path):
    attempts: list[str] = []

    async def stall(self, path):
        await asyncio.Event().wait()    # never answers, until the timeout cancels it

    _install_edge(monkeypatch, stall, attempts)
    _fast(monkeypatch)
    monkeypatch.setattr(providers, 'EDGE_REQUEST_TIMEOUT', 0.05)

    started = time.monotonic()
    with pytest.raises(providers.SpeechRateLimitedError, match='no answer'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
        ))
    # Five tries of 50 ms each, not the 20 s a single stalled try is allowed.
    assert time.monotonic() - started < 5
    assert len(attempts) == providers.EDGE_TRANSIENT_RETRIES + 1


def test_no_audio_is_the_engines_own_verdict_and_never_pauses_the_workers(monkeypatch, tmp_path):
    """'No audio' means this voice cannot say these words. Waiting does not help, so it is
    reported at once as before, and it never starts the shared cooldown."""
    attempts: list[str] = []

    async def silent(self, path):
        raise RuntimeError('No audio was received. Please verify that your parameters are correct.')

    _install_edge(monkeypatch, silent, attempts)
    _fast(monkeypatch)

    with pytest.raises(providers.SpeechUnavailableError, match='no audio for Khmer'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'x', 'Male Voice A', str(tmp_path / 'a.mp3'), 'Khmer',
        ))
    assert providers.edge_cooldown.remaining() == 0


def test_a_service_that_closes_the_socket_early_is_a_passing_condition():
    class NoAudioReceived(Exception):
        pass

    class ConnectionClosedBeforeAudio(NoAudioReceived):
        pass

    class IncompleteAudio(Exception):
        pass

    # The same class names edge-tts raises; it is imported lazily, so they are matched by name.
    assert providers._edge_error_reason(ConnectionClosedBeforeAudio('closed before audio')) == 'unreachable'
    assert providers._edge_error_reason(IncompleteAudio('truncated')) == 'unreachable'
    # While a request that finished with no audio at all is not.
    assert providers._edge_error_reason(NoAudioReceived('finished without audio')) is None
    assert providers._edge_refused_audio(NoAudioReceived('finished without audio')) is True
    assert providers._edge_refused_audio(ConnectionClosedBeforeAudio('closed')) is False


@pytest.mark.parametrize('error, reason', [
    (_refused(429), 'rate_limited'),
    (_refused(403), 'rate_limited'),
    (_disconnect(), 'unreachable'),
    (TimeoutError(), 'stalled'),
    (ConnectionResetError(), 'unreachable'),
    (RuntimeError('No audio was received. Please verify that your parameters are correct.'), None),
    (ValueError('Invalid voice'), None),
    (RuntimeError('unknown response 4290 bytes'), None),
])
def test_failures_are_sorted_into_passing_and_final(error, reason):
    assert providers._edge_error_reason(error) == reason


def test_a_refusal_is_still_recognised_when_its_message_cannot_be_read():
    """aiohttp's str() needs the request details. Without them it raises — the status must be enough."""
    unprintable = _refused(429, with_details=False)
    with pytest.raises(AttributeError):
        str(unprintable)
    assert providers._edge_error_reason(unprintable) == 'rate_limited'


def test_every_request_waits_out_the_same_pause():
    """One worker noticing a rate limit is enough: the others hold back until the same moment."""

    async def run() -> list[float]:
        providers.edge_cooldown.extend(0.15)
        started = time.monotonic()

        async def worker() -> float:
            await providers.edge_cooldown.wait()
            return time.monotonic() - started

        return await asyncio.gather(*(worker() for _ in range(3)))

    waits = asyncio.run(run())
    assert min(waits) >= 0.12
    assert max(waits) - min(waits) < 0.05


def test_a_pause_made_longer_while_waiting_is_waited_out():
    async def run() -> float:
        cooldown = providers._SharedCooldown()
        cooldown.extend(0.1)
        started = time.monotonic()

        async def lengthen() -> None:
            await asyncio.sleep(0.03)
            cooldown.extend(0.25)

        await asyncio.gather(cooldown.wait(), lengthen())
        return time.monotonic() - started

    assert asyncio.run(run()) >= 0.25


def test_the_caller_hears_each_pause_and_the_recovery(monkeypatch, tmp_path):
    heard: list[float] = []
    outcomes = iter([_refused(429), _refused(429), None])

    async def flaky(self, path):
        outcome = next(outcomes)
        if outcome is not None:
            raise outcome
        Path(path).write_bytes(b'ID3' + b'\0' * 2000)

    _install_edge(monkeypatch, flaky)
    _fast(monkeypatch)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English', on_rate_limited=heard.append,
    ))

    assert heard == [2.0, 4.0, 0.0]


def test_requests_are_staggered_so_workers_do_not_arrive_together(monkeypatch, tmp_path):
    delays: list[float] = []

    async def answer(self, path):
        Path(path).write_bytes(b'ID3' + b'\0' * 2000)

    _install_edge(monkeypatch, answer)
    monkeypatch.setattr(providers.asyncio, 'sleep', lambda seconds: delays.append(seconds) or _no_sleep(seconds))
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
    ))

    low, high = providers.EDGE_REQUEST_JITTER
    assert delays and all(low <= delay <= high for delay in delays)


def test_an_engine_that_is_not_the_one_for_a_language_is_not_used(monkeypatch, tmp_path):
    """A language Edge has no voice for is the one case where another engine should speak the line."""

    async def answer(self, path):
        Path(path).write_bytes(b'ID3' + b'\0' * 2000)

    _install_edge(monkeypatch, answer)
    _fast(monkeypatch)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)

    with pytest.raises(providers.SpeechUnavailableError, match='no Klingon voice'):
        asyncio.run(providers.EdgeTTSProvider().synthesize(
            'qapla', 'Male Voice A', str(tmp_path / 'a.mp3'), 'Klingon',
        ))


def test_proxy_pool_rotates_on_429_without_pausing_workers(monkeypatch, tmp_path):
    seen_proxies: list[str | None] = []
    outcomes = iter([_refused(429), None])

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            seen_proxies.append(kwargs.get('proxy'))

        async def save(self, path: str) -> None:
            outcome = next(outcomes)
            if outcome is not None:
                raise outcome
            Path(path).write_bytes(b'ID3' + b'\0' * 2000)

    monkeypatch.setenv('EDGE_TTS_PROXIES', 'http://p1:8080, http://p2:8080')
    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))
    _fast(monkeypatch)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)
    providers.edge_proxies.reset()

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
    ))

    assert seen_proxies == ['http://p1:8080', 'http://p2:8080']
    assert providers.edge_cooldown.remaining() == 0


def test_no_proxy_kwarg_is_passed_when_env_is_unset(monkeypatch, tmp_path):
    kwargs_seen: list[dict] = []

    class Communicate:
        def __init__(self, text: str, voice: str, **kwargs) -> None:
            kwargs_seen.append(dict(kwargs))

        async def save(self, path: str) -> None:
            Path(path).write_bytes(b'ID3' + b'\0' * 2000)

    monkeypatch.delenv('EDGE_TTS_PROXIES', raising=False)
    monkeypatch.setitem(sys.modules, 'edge_tts', types.SimpleNamespace(Communicate=Communicate))
    _fast(monkeypatch)
    monkeypatch.setattr(providers, '_audio_has_sound', lambda _path: True)
    providers.edge_proxies.reset()

    asyncio.run(providers.EdgeTTSProvider().synthesize(
        'hello', 'Male Voice A', str(tmp_path / 'a.mp3'), 'English',
    ))

    assert kwargs_seen == [{}]
