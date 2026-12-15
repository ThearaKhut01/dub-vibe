"""Unit tests for AccountPool (multi-account Gmail router), stealth/headless, and failover."""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.app import account_router, chrome_profiles, gemini_web


def test_pool_acquire_release_and_lru_round_robin(tmp_path: Path):
    pool = account_router.AccountPool(
        ['acct_a', 'acct_b', 'acct_c'],
        state_path=tmp_path / 'pool.json',
    )
    t = 1_000_000.0
    first = pool.acquire(now=t)
    assert first == 'acct_a'
    # acct_a is busy -> next acquire gets acct_b
    second = pool.acquire(now=t + 1)
    assert second == 'acct_b'
    pool.release('acct_a', now=t + 2)
    pool.release('acct_b', now=t + 3)

    # acct_c has last_used=0.0 (least recently used), so it is picked next.
    third = pool.acquire(now=t + 4)
    assert third == 'acct_c'
    pool.release('acct_c', now=t + 5)

    # Next LRU is acct_a (last_used=t) < acct_b (t+1) < acct_c (t+4).
    fourth = pool.acquire(now=t + 6)
    assert fourth == 'acct_a'


def test_cooldown_skip_penalty_policy_and_expiry(tmp_path: Path):
    pool = account_router.AccountPool(
        ['acct_1', 'acct_2', 'acct_3'],
        state_path=tmp_path / 'pool.json',
    )
    t = 2_000_000.0
    p1 = pool.acquire(now=t)
    assert p1 == 'acct_1'
    # rate_limit -> 10 min cooldown
    pool.mark_failed('acct_1', 'rate_limit', now=t)
    # challenge -> 6 h cooldown + banned flag
    p2 = pool.acquire(now=t + 1)
    assert p2 == 'acct_2'
    pool.mark_failed('acct_2', 'challenge', now=t + 1)

    # parse_fail -> no penalty (returns to idle)
    p3 = pool.acquire(now=t + 2)
    assert p3 == 'acct_3'
    pool.mark_failed('acct_3', 'parse_fail', now=t + 2)

    snap = {a['profile_id']: a for a in pool.snapshot(now=t + 10)['accounts']}
    assert snap['acct_1']['state'] == 'cooldown'
    assert 580 <= snap['acct_1']['cooldown_remaining_s'] <= 600
    assert snap['acct_2']['state'] == 'banned' and snap['acct_2']['banned'] is True
    assert snap['acct_2']['cooldown_remaining_s'] > 21_500
    assert snap['acct_3']['state'] == 'idle' and snap['acct_3']['cooldown_remaining_s'] == 0.0

    # Only acct_3 is eligible right now.
    assert pool.acquire(now=t + 10) == 'acct_3'
    pool.release('acct_3', now=t + 11)

    # After 10 min, acct_1 recovers while acct_2 stays banned.
    assert pool.acquire(now=t + 601) == 'acct_1'


def test_persistence_round_trip(tmp_path: Path):
    state_file = tmp_path / 'pool_state.json'
    t = 3_000_000.0
    pool1 = account_router.AccountPool(['a1', 'a2', 'a3'], state_path=state_file)
    pool1.acquire(now=t)  # a1 busy
    pool1.mark_failed('a1', 'rate_limit', now=t)
    pool1.acquire(now=t + 1)  # a2 busy
    pool1.mark_failed('a2', 'ban', now=t + 1)
    pool1.acquire(now=t + 2)  # a3 left busy (simulating crash/restart)
    pool1.record_turn('a3', now=t + 2)

    # Fresh instance loads from disk: a1 still cooling, a2 still banned, a3 recovered from busy -> idle.
    pool2 = account_router.AccountPool(state_path=state_file)
    snap = {a['profile_id']: a for a in pool2.snapshot(now=t + 30)['accounts']}
    assert snap['a1']['state'] == 'cooldown'
    assert snap['a2']['state'] == 'banned' and snap['a2']['banned'] is True
    assert snap['a3']['state'] == 'idle' and snap['a3']['turns_in_window'] == 1
    assert pool2.acquire(now=t + 30) == 'a3'


def test_rate_cap_enforcement_rolling_window(tmp_path: Path):
    pool = account_router.AccountPool(
        ['only_one'],
        state_path=tmp_path / 'rate.json',
        max_turns_per_account=6,
        rate_window_min=30,
    )
    t = 4_000_000.0
    for i in range(6):
        pid = pool.acquire(now=t + i * 10)
        assert pid == 'only_one'
        pool.record_turn('only_one', now=t + i * 10)
        pool.release('only_one', now=t + i * 10 + 1)

    assert pool.is_rate_capped('only_one', now=t + 100) is True
    assert pool.acquire(now=t + 100) is None

    # Once the oldest turn (at t) ages past 30 min (1800s), a slot opens up.
    assert pool.is_rate_capped('only_one', now=t + 1801) is False
    assert pool.acquire(now=t + 1801) == 'only_one'


def test_failover_retries_batch_on_next_account(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.setattr(gemini_web, 'INTER_BATCH_GAP_S', (0.0, 0.0))
    pool = account_router.AccountPool(
        ['acct_bad', 'acct_good'],
        state_path=tmp_path / 'failover.json',
    )
    attempts: list[str] = []

    class FakeAutomator:
        def __init__(self, pid: str) -> None:
            self.pid = pid

        def ask(self, prompt: str, timeout_s: float = 120.0, lines: int = 1) -> dict:
            attempts.append(self.pid)
            if self.pid == 'acct_bad':
                return {'success': False, 'status': 'login_required', 'message': 'Sign in challenge'}
            return {'success': True, 'reply': '1. សួស្តី\n2. អរគុណ'}

    results = gemini_web.translate_lines(
        ['Hello', 'Thank you'],
        target_language='Khmer',
        source_language='en',
        pool=pool,
        automator_factory=lambda pid: FakeAutomator(pid),
    )
    assert attempts == ['acct_bad', 'acct_good']
    assert results == ['សួស្តី', 'អរគុណ']
    snap = {a['profile_id']: a for a in pool.snapshot()['accounts']}
    assert snap['acct_bad']['state'] == 'banned'
    assert snap['acct_good']['state'] == 'idle'
    assert snap['acct_good']['turns_in_window'] == 1


def test_health_check_skips_unhealthy_account_on_acquire(tmp_path: Path):
    pool = account_router.AccountPool(['p_dead', 'p_ok'], state_path=tmp_path / 'hc.json')
    checked: list[str] = []

    def hc(pid: str) -> tuple[bool, str]:
        checked.append(pid)
        return (False, 'challenge') if pid == 'p_dead' else (True, '')

    picked = pool.acquire(health_check=hc)
    assert picked == 'p_ok'
    assert checked == ['p_dead', 'p_ok']
    snap = {a['profile_id']: a for a in pool.snapshot()['accounts']}
    assert snap['p_dead']['state'] == 'banned'


def test_stealth_defaults_human_typing_and_chat_rotation(monkeypatch: pytest.MonkeyPatch):
    assert chrome_profiles.CONFIG_DEFAULTS['gemini_web_headless'] is True
    assert chrome_profiles.CONFIG_DEFAULTS['headless'] is True
    assert '--disable-blink-features=AutomationControlled' in chrome_profiles.STEALTH_ARGS
    assert '--no-sandbox' in chrome_profiles.STEALTH_ARGS
    assert '--disable-dev-shm-usage' in chrome_profiles.STEALTH_ARGS

    typed_chars: list[tuple[str, int]] = []
    waits: list[int] = []
    keys: list[str] = []

    class TypingBox:
        def click(self) -> None:
            pass

        def type(self, ch: str, delay: int = 0) -> None:
            typed_chars.append((ch, delay))

    fake_page = SimpleNamespace(
        wait_for_timeout=lambda ms: waits.append(ms),
        keyboard=SimpleNamespace(press=lambda k: keys.append(k)),
    )
    monkeypatch.setattr(gemini_web, '_wait_for_prompt_box', lambda _p: TypingBox())
    gemini_web._submit(fake_page, 'Hi!')
    assert [c for c, _ in typed_chars] == ['H', 'i', '!']
    assert all(40 <= d <= 120 for _, d in typed_chars)
    assert len(waits) == 1 and 300 <= waits[0] <= 900
    assert keys == ['Enter']
