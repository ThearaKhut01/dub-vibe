"""Talk to Gemini's web app through the Chrome profile the user selected.

This is the browser path, not the API path: the app's translation/TTS calls keep
using ``online_providers`` (an API key needs no browser and no sign-in). This
module exists for the case where the user wants to reuse a subscription they are
already signed in to, in a profile that is already logged in.

It only reads what is on screen. It never types credentials, never creates an
account and never tries to pass a CAPTCHA: if Gemini asks for a sign-in, the
answer is a message telling the user to sign in themselves.

Every prompt is recorded as one node event (``chrome:<profile id>``), which is
what the Live tab draws.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
import random
import re
import threading
import time
from typing import Any

from backend.app import account_router, api_events, chrome_profiles
# The same target-script check the keyed engines use. A browser answer can drift
# into the source language (a mostly-Chinese batch makes Gemini answer English
# lines in Chinese) or echo the source; such a line is a missing line, not a
# translation, and must be re-asked before it reaches the dub.
from backend.app.providers import (
    LANGUAGE_CODES,
    _resolve_lang_code,
    _translation_script_ok,
    build_gender_instruction,
    foreign_script_leaks,
    segment_gender_hint,
)

PROMPT_SELECTORS = (
    'rich-textarea div.ql-editor[contenteditable="true"]',
    'div.ql-editor[contenteditable="true"]',
    '[role="textbox"][contenteditable="true"]',
    'rich-textarea',
    'textarea',
)
PROMPT_WAIT_SECONDS = 15.0
RESPONSE_SELECTORS = (
    'model-response',
    'message-content',
    '.model-response-text',
)
POLL_INTERVAL_MS = 450
POLL_INTERVAL_RANGE_MS = (380, 520)
STABILITY_WINDOW_MS = (1200, 1600)
HUMAN_TYPE_DELAY_MS = (40, 120)
PRE_ENTER_PAUSE_MS = (300, 900)
INTER_BATCH_GAP_S = (2.0, 5.0)
# Gemini assigns the conversation id and saves the chat right after an answer.
# Closing the tab the instant the text stops growing loses that round trip (the
# chat then never shows up in Gemini's history), so give it a moment first.
CONVERSATION_SAVE_SECONDS = 2.5
# One browser, one tab, one conversation at a time. Two prompts at once would
# make the second launch close the first one's page, so every request in this
# module waits for the lock — a batch that overlaps another would otherwise
# fail and fall back to one-line chats.
_ASK_LOCK = threading.Lock()
CONVERSATION_ID = re.compile(r'/app/[0-9a-z]{6,}', re.IGNORECASE)
# Gemini inserts zero-width spaces between Khmer syllables; subtitles should not
# carry them (they break wrapping and look like typos in an editor).
_ZERO_WIDTH = re.compile('[\u200b\u200c\u200d\ufeff]')
# Never give up on an answer sooner than this, even when a caller asks for less.
MIN_ANSWER_SECONDS = 15.0
MODEL_LABEL = 'gemini.google.com'
# The caller passes the source language as an ISO code ('zh'); prompts read
# better with the language's name ("from Chinese into Khmer"), and a named
# source anchors the answer language on mixed-script transcripts.
_LANGUAGE_NAMES = {code: name for name, code in LANGUAGE_CODES.items()}


def _language_label(language: str) -> str:
    """'zh' -> 'Chinese': a name the model understands instead of a bare code."""
    code = str(language or '').strip().lower()
    return _LANGUAGE_NAMES.get(code, str(language or '').strip())
# Gemini web answers a numbered/SRT list reliably up to ~30 lines per turn;
# reusing the same chat across up to MAX_TURNS_PER_CHAT batches keeps character
# names consistent and avoids launching Chrome / creating a new chat every batch.
BATCH_SIZE = 30
MAX_TURNS_PER_CHAT = 6
# When a batch answer skips lines (or drifts to Thai/Chinese), retrying the same
# large group can skip them again. Small groups are far more reliable.
RETRY_BATCH_SIZE = 5
MIN_BATCH_SECONDS = 120.0


# Sidebar entries that are navigation, not conversations.
_NAV_LABELS = {
    'gemini', 'new chat', 'library', 'images', 'scheduled', 'students', 'customise',
    'customize', 'new notebook', 'notebooks', 'all', 'settings', 'help', 'sign in',
}
# Gemini renders each chat as a gem-nav-list-item[data-test-id=conversation];
# navigation links, the account chip and the upgrade banner are not matched.
_CONVERSATION_JS = (
    "() => [...document.querySelectorAll('[data-test-id=\"conversation\"]')]"
    ".map(el => (el.innerText || '').trim())"
    ".filter(text => text && text.length < 160)"
)


def clean_chat_titles(raw: list[str], limit: int = 20) -> list[str]:
    """Drop navigation labels and duplicates; keep the order Gemini shows."""
    seen: set[str] = set()
    titles: list[str] = []
    for value in raw or []:
        title = ' '.join(str(value or '').split())
        key = title.casefold()
        if not title or key in _NAV_LABELS or key in seen:
            continue
        seen.add(key)
        titles.append(title)
        if len(titles) >= limit:
            break
    return titles


def recent_chats(limit: int = 20) -> list[str]:
    """The chats this profile can see in Gemini's sidebar (the tool's runs included)."""
    # Never open a second session while a prompt is being answered.
    with _ASK_LOCK:
        return _recent_chats(limit)


def _recent_chats(limit: int) -> list[str]:
    manager = chrome_profiles.manager()
    with manager.launch_selected_profile() as session:
        page = session.page
        state, message, _url = chrome_profiles.gemini_state(page)
        if state != 'ready':
            raise GeminiWebError(message, state)
        # The conversation list is rendered lazily, after the composer appears.
        deadline = time.monotonic() + 8.0
        raw: list[str] = []
        while time.monotonic() < deadline:
            raw = page.evaluate(_CONVERSATION_JS) or []
            if raw:
                break
            try:
                page.wait_for_timeout(500)
            except Exception:
                break
    return clean_chat_titles([str(item) for item in raw], limit)


def srt_time(seconds: float) -> str:
    """Seconds -> ``HH:MM:SS,mmm`` (the shape SRT uses)."""
    total = max(0.0, float(seconds))
    hours, rest = divmod(int(total), 3600)
    minutes, secs = divmod(rest, 60)
    millis = int(round((total - int(total)) * 1000))
    if millis == 1000:
        secs, millis = secs + 1, 0
    return f'{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}'


_SPEAKER_TAG_SUFFIX = re.compile(r'\s*\[speaker:\s*(?:male|female|unknown)\]\s*$', re.IGNORECASE)


def strip_echoed_speaker_tag(value: str) -> str:
    """Remove an echoed trailing ``[speaker: ...]`` tag from one line."""
    return _SPEAKER_TAG_SUFFIX.sub('', str(value or '')).strip()


_FENCE_LINE = re.compile(r'^\s*```[A-Za-z0-9_-]*\s*$')
_NUMBERED_WEB = re.compile(
    r'^\s*(?:\[(\d{1,4})\]|(\d{1,4})\s*[.)\]:-])\s*(.+?)\s*$'
)


def _strip_echoed_speaker_tags_in_block(text: str) -> str:
    return '\n'.join(
        _SPEAKER_TAG_SUFFIX.sub('', line).rstrip()
        for line in str(text or '').splitlines()
    )


def parse_web_gemini_reply(raw_text: str, expected_count: int) -> list[str]:
    """Parse a copy-paste Gemini reply into exactly ``expected_count`` strings.

    Accepts a JSON array (bare, fenced, or surrounded by prose), numbered lines
    in the common shapes (``[1] ...``, ``1. ...``, ``1) ...``, ``1- ...``,
    ``1: ...``), or exactly N plain non-empty lines. Raises ValueError when the
    reply has a different number of usable lines.
    """
    text = _ZERO_WIDTH.sub('', str(raw_text or '')).strip()
    if not text:
        raise ValueError(f'Expected {expected_count} translated lines, got 0.')

    # 1) JSON array anywhere in the reply. raw_decode lets prose/fences wrap it
    # without accepting a random bracketed sentence as a translation array.
    decoder = json.JSONDecoder()
    for match in re.finditer(r'\[', text):
        try:
            candidate, _end = decoder.raw_decode(text[match.start():])
        except json.JSONDecodeError:
            continue
        if isinstance(candidate, list) and all(isinstance(item, str) for item in candidate):
            if len(candidate) != expected_count:
                raise ValueError(
                    f'Expected {expected_count} translated lines, got {len(candidate)}.'
                )
            return [str(item).strip() for item in candidate]

    # 2) Fence lines are never translations; numbered lines win over plain text.
    body_lines = [line for line in text.splitlines() if not _FENCE_LINE.match(line)]
    numbered: list[str] = []
    for line in body_lines:
        match = _NUMBERED_WEB.match(line)
        if match:
            numbered.append(match.group(3).strip())
    if numbered:
        if len(numbered) != expected_count:
            raise ValueError(
                f'Expected {expected_count} translated lines, got {len(numbered)}.'
            )
        return numbered

    # 3) Exactly N plain non-empty lines.
    plain = [line.strip() for line in body_lines if line.strip()]
    if len(plain) != expected_count:
        raise ValueError(
            f'Expected {expected_count} translated lines, got {len(plain)}.'
        )
    return plain


def _set_segment_field(segment: Any, name: str, value: Any) -> None:
    if isinstance(segment, dict):
        segment[name] = value
    else:
        setattr(segment, name, value)


def apply_web_gemini_reply(segments: Any, raw_text: str | None = None, target_lang: str = 'km') -> Any:
    """Apply a copy-paste Gemini reply to segments.

    Legacy one-argument call: ``apply_web_gemini_reply(reply)`` strips echoed
    ``[speaker: ...]`` suffixes. Segment call:
    ``apply_web_gemini_reply(segments, raw_text, target_lang="km")`` returns
    ``(segments, warnings_count)`` after parsing, stripping echoed tags, writing
    ``translated_text`` and flagging Khmer mixed-script leaks.
    """
    if raw_text is None and isinstance(segments, str):
        return _strip_echoed_speaker_tags_in_block(segments)
    segment_list = segments if isinstance(segments, list) else list(segments)
    translations = parse_web_gemini_reply(str(raw_text or ''), len(segment_list))
    is_khmer = _resolve_lang_code(str(target_lang or 'km')) == 'km'
    warnings = 0
    for index, segment in enumerate(segment_list):
        clean = strip_echoed_speaker_tag(translations[index])
        _set_segment_field(segment, 'translated_text', clean)
        if is_khmer and foreign_script_leaks(clean, str(target_lang or 'km')):
            _set_segment_field(segment, 'leak_warning', True)
            warnings += 1
        else:
            _set_segment_field(segment, 'leak_warning', False)
    return segment_list, warnings


def _prompt_line_text(item: Any) -> str:
    if isinstance(item, dict):
        return str(item.get('source_text') or item.get('text') or '')
    if isinstance(item, str):
        return item
    for key in ('source_text', 'text'):
        if hasattr(item, key):
            return str(getattr(item, key) or '')
    return str(item or '')


def _batch_hints(lines: list[Any], gender_hints: list[str] | None) -> list[str] | None:
    """Normalised one-per-line hints; segment objects/dicts supply their own when omitted."""
    if gender_hints is None:
        if lines and all(not isinstance(item, (str, bytes)) for item in lines):
            return [segment_gender_hint(item) for item in lines]
        return None
    try:
        hints = list(gender_hints)
    except TypeError:
        return None
    if len(hints) != len(lines):
        return None
    return [
        hint if hint in ('male', 'female', 'unknown') else 'unknown'
        for hint in (str(value or '').strip().lower() for value in hints)
    ]


def build_batch_prompt(lines: list[Any], target_language: str = 'Khmer', source_language: str = '',
                       glossary: str = '', cues: list[tuple[float, float]] | None = None,
                       context: list[str] | None = None, strict: bool = False,
                       gender_hints: list[str] | None = None) -> str:
    """One message for a whole subtitle batch.

    With ``cues`` the batch is sent as SRT blocks — number, timecode, text — so the
    model can see how long each line has to be spoken and keep the translation
    short enough. Without cues it falls back to a plain numbered list.

    ``strict`` is used for the retry of lines whose first answer was in the wrong
    language: it repeats that every block must be rewritten in the target.
    ``gender_hints`` adds a trailing ``[speaker: male|female|unknown]`` tag to
    every input line (never to the output) so the model never guesses pronouns,
    titles, or address terms from the voice.
    """
    hints = _batch_hints(list(lines), gender_hints)
    lines = [_prompt_line_text(item) for item in lines]
    source = f' from {_language_label(source_language)}' if source_language else ''
    terms = str(glossary or '').strip()
    glossary_part = f' Use these term translations exactly: {terms}.' if terms else ''
    earlier = [line for line in (context or []) if str(line or '').strip()][-3:]
    context_part = (
        ' Previous lines, for context only — do not translate them: '
        + ' | '.join(earlier) + '.'
    ) if earlier else ''
    # The source may mix languages (Chinese dialogue with English names, or a
    # subtitle file with both). Saying so up front stops the model from carrying
    # the source language into the answer, which is the most common failure on a
    # long film.
    script_part = (
        f'Every answer must be written in {target_language}, even when a source line is already in '
        'another language. Never copy a source line unchanged, never answer in a different language, '
        'and never reply with an apology, a note, or an explanation.'
    )
    guard = _script_guard(target_language)
    if guard:
        script_part += f' {guard}'
    if strict:
        script_part += (
            f' The previous attempt for some blocks was not in {target_language}: '
            f'translate every block again, each answer in {target_language} only.'
        )
    gender_part = ''
    if hints is not None:
        gender_part = (
            '\n- Each input line ends with a [speaker: male|female|unknown] tag from voice detection. '
            'NEVER guess or change the speaker\'s gender: use the tagged gender for pronouns, '
            'grammatical gender, titles, and address terms in the translation. If the tag is '
            '\'unknown\', do not invent a gender; use neutral wording where possible.'
            '\n- Do NOT include the [speaker: ...] tags in your translated output.'
        )

    if cues and len(cues) == len(lines):
        block_rows = []
        for index, (line, (start, end)) in enumerate(zip(lines, cues)):
            tag = f'  [speaker: {hints[index]}]' if hints is not None else ''
            block_rows.append(
                f'{index + 1}\n{srt_time(start)} --> {srt_time(end)}\n{line}{tag}'
            )
        blocks = '\n\n'.join(block_rows)
        return (
            f'Translate the text of each subtitle block{source} into {target_language}. '
            'Keep each block number and its timecode exactly as they are and replace only the text. '
            'The timecode tells you how long the line is spoken: keep the translation short enough to be said in '
            'that time, without adding words the speaker did not say. '
            f'Reply with the blocks only — no notes, no quotes, no explanations. '
            f'{script_part}{glossary_part}{context_part}{gender_part}\n\n'
            f'{blocks}'
        )

    if hints is not None:
        numbered = '\n'.join(
            f'[{index + 1}] {line}  [speaker: {hints[index]}]'
            for index, line in enumerate(lines)
        )
    else:
        numbered = '\n'.join(f'{index + 1}. {line}' for index, line in enumerate(lines))
    return (
        f'Translate each numbered subtitle line{source} into {target_language}. '
        'Reply with one line per item, each starting with its number and a period — '
        'for example "1. <translation>" — in the same order, never merged, never skipped. '
        f'No quotes, no transliteration, no notes, no explanations. '
        f'{script_part}{glossary_part}{context_part}{gender_part}\n'
        f'{numbered}'
    )


def build_web_gemini_prompt(segments: list[Any], target_lang: str = 'km',
                            source_language: str = '',
                            glossary: str = '', cues: list[tuple[float, float]] | None = None,
                            context: list[str] | None = None, strict: bool = False,
                            gender_hints: list[str] | None = None,
                            *, target_language: str | None = None) -> str:
    """Prompt for manual copy/paste into gemini.google.com.

    Each input line ends with a ``[speaker: male|female|unknown]`` tag from
    voice detection (default-source or missing gender -> ``unknown``). The
    output instruction asks for a JSON array of strings or numbered lines.
    """
    target = str(target_language or target_lang or 'km')
    segment_list = list(segments)
    hints = _batch_hints(segment_list, gender_hints)
    if hints is None:
        hints = [
            segment_gender_hint(item) if not isinstance(item, (str, bytes)) else 'unknown'
            for item in segment_list
        ]
    lines = [_prompt_line_text(item) for item in segment_list]
    label = _language_label(target) or 'Khmer'
    code = _resolve_lang_code(target)
    numbered = '\n'.join(
        f'[{index + 1}] {line}  [speaker: {hint}]'
        for index, (line, hint) in enumerate(zip(lines, hints))
    )
    gender_rules = (
        '- Each input line ends with a [speaker: male|female|unknown] tag from voice detection. '
        'NEVER guess or change the speaker\'s gender: use the tagged gender for pronouns, '
        'grammatical gender, titles, and address terms in the translation. If the tag is '
        '\'unknown\', do not invent a gender; use neutral wording where possible.\n'
        '- Do NOT include the [speaker: ...] tags in your translated output.'
    )
    if code == 'km':
        script_rules = (
            '- Use Khmer (Cambodian) Unicode letters (U+1780–U+17FF). Write natural spoken Khmer (Cambodian script), 100% pure Khmer output only.\n'
            '- NEVER use Thai, Chinese, Japanese, or Korean characters.\n'
            '- Put natural spaces between clauses and phrases (not between every word).\n'
            '- End statements with the Khmer khan "។" (no space before it).\n'
            '- Never start a line with "...".\n'
            '- Keep every line concise for dubbing.'
        )
    else:
        guard = _script_guard(target)
        script_rules = (
            f'- Write natural spoken {label} only.'
            + (f' {guard}' if guard else '')
            + '\n- Keep every line concise for dubbing.'
        )
    glossary_line = f'\n- Use these term translations exactly: {str(glossary).strip()}' if str(glossary or '').strip() else ''
    return (
        f'Translate the subtitle lines below into {label} for dubbing.\n\n'
        'Rules:\n'
        f'{script_rules}\n'
        f'{gender_rules}{glossary_line}\n'
        '- Keep the exact same count and order as the input lines: never merge, skip, or reorder lines.\n'
        f'- Reply ONLY with a valid JSON array of {len(lines)} translated strings '
        f'(or numbered [1]..[{len(lines)}] lines), no extra explanation.\n\n'
        f'Input:\n{numbered}'
    )


_NUMBERED = re.compile(r'^\s*(\d{1,3})\s*[.)\]:-]\s*(.+?)\s*$', re.MULTILINE)

# Gemini confuses Khmer with Thai on Chinese sources (both scripts are
# Indic-derived), and a Thai answer is worthless for a Khmer dub. Naming the
# wrong script and showing a Khmer sample anchors it; verified live.
_SCRIPT_GUARDS = {
    'km': (
        'Use Khmer (Cambodian) Unicode letters — for example សួស្តី — '
        'never Thai letters (ก ข ค ง), Chinese characters, or English words.'
    ),
}


def _script_guard(target_language: str) -> str:
    return _SCRIPT_GUARDS.get(_resolve_lang_code(target_language), '')


def _clean_web_answer(value: str) -> str:
    text = _ZERO_WIDTH.sub('', str(value or '')).strip().strip('"“”').strip()
    text = strip_echoed_speaker_tag(text)
    return text.strip().strip('"“”').strip()


def parse_numbered_answer(reply: str, count: int) -> list[str | None]:
    """Map an answer back to the lines it belongs to (None when missing).

    Gemini usually keeps the numbering, but it regularly answers with the
    translations alone (blank-line separated). Both shapes are accepted; a shape
    whose item count does not match is treated as unusable rather than guessed.
    Echoed ``[speaker: ...]`` suffixes are stripped before a line is accepted.
    """
    raw = apply_web_gemini_reply(str(reply or ''))
    found: dict[int, str] = {}
    # SRT blocks first: "3\n00:00:04,000 --> 00:00:05,200\ntext".
    for block in re.split(r'\n\s*\n', raw):
        rows = [row for row in block.strip().splitlines() if row.strip()]
        if len(rows) < 3 or not rows[0].strip().isdigit() or '-->' not in rows[1]:
            continue
        index = int(rows[0].strip())
        text = _clean_web_answer(' '.join(rows[2:]))
        if 1 <= index <= count and text and index not in found:
            found[index] = text
    if found:
        return [found.get(index + 1) for index in range(count)]

    for match in _NUMBERED.finditer(raw):
        index = int(match.group(1))
        text = _clean_web_answer(match.group(2))
        if 1 <= index <= count and text and index not in found:
            found[index] = text
    if found:
        return [found.get(index + 1) for index in range(count)]

    def clean(value: str) -> str:
        return _clean_web_answer(value)

    blocks = [clean(block) for block in re.split(r'\n\s*\n', raw) if clean(block)]
    if len(blocks) == count:
        return blocks
    lines = [clean(line) for line in raw.splitlines() if clean(line)]
    if len(lines) == count:
        return lines
    return [None] * count


def _answer_is_translation(value: str | None, source: str, target_language: str) -> bool:
    """True when the answer is a real translation, not the source or a refusal.

    Gemini drifts on mixed-language batches: a mostly-Chinese film makes it answer
    the English lines in Chinese, echo them unchanged, or apologise. Those lines
    must go back into the retry batch instead of reaching the dub.
    """
    if value is None or not str(value).strip():
        return False
    return _translation_script_ok(str(value), source, '', target_language)


def _retry_indices(
    automator: Any,
    parsed: list[str | None],
    batch: list[str],
    indices: list[int],
    target_language: str,
    source_language: str,
    glossary: str,
    batch_cues: list[tuple[float, float]] | None,
    timeout_s: float,
    batch_hints: list[str] | None = None,
) -> None:
    """Re-ask for `indices` in one message and keep only valid translations."""
    if not indices:
        return
    retry_cues = [batch_cues[index] for index in indices] if batch_cues else None
    retry_hints = (
        [batch_hints[index] for index in indices]
        if batch_hints and len(batch_hints) == len(batch) else None
    )
    try:
        retry = automator.ask(
            build_batch_prompt(
                [batch[index] for index in indices], target_language, source_language,
                glossary, cues=retry_cues, strict=True, gender_hints=retry_hints,
            ),
            timeout_s=timeout_s,
            lines=len(indices),
        )
    except Exception:
        return
    if not retry.get('success'):
        return
    again = parse_numbered_answer(retry.get('reply', ''), len(indices))
    for slot, index in enumerate(indices):
        if _answer_is_translation(again[slot], batch[index], target_language):
            parsed[index] = again[slot]


def _classify_failure(status: str, message: str) -> str:
    """Map a Gemini web error/status into AccountPool.mark_failed penalty reasons."""
    combined = f'{status} {message}'.lower()
    if any(tok in combined for tok in ('login_required', 'sign in', 'challenge', 'captcha', '403', 'banned', 'verify')):
        return 'challenge'
    if any(tok in combined for tok in ('429', 'rate limit', 'hit its limit', 'too many requests', 'quota')):
        return 'rate_limit'
    if 'timeout' in combined or 'in time' in combined:
        return 'timeout'
    return 'error'


def _health_check_profile(manager: chrome_profiles.ChromeProfileManager, profile_id: str,
                          headless: bool = True) -> tuple[bool, str]:
    """Open gemini.google.com/app headless on `profile_id` and confirm signed-in + composer."""
    try:
        launcher = getattr(manager, 'launch_profile_isolated', None) or manager.launch_profile
        with launcher(profile_id, headless=headless) as session:
            state, message, _url_val = chrome_profiles.gemini_state(session.page)
            if state != 'ready':
                return False, _classify_failure(state, message)
            if _wait_for_prompt_box(session.page, timeout_s=8.0) is None:
                return False, 'challenge'
            return True, ''
    except chrome_profiles.ChromeProfileError as err:
        return False, _classify_failure(err.status, str(err))
    except Exception as err:  # noqa: BLE001
        return False, _classify_failure('error', str(err))


def _configured_pool(manager: chrome_profiles.ChromeProfileManager) -> account_router.AccountPool | None:
    """Return a configured AccountPool when `gemini_account_pool` has profiles, else None."""
    try:
        cfg = manager.config.read()
    except Exception:  # noqa: BLE001
        return None
    raw_ids = cfg.get('gemini_account_pool')
    if not isinstance(raw_ids, list) or not raw_ids:
        return None
    pool = account_router.pool()
    pool.configure(
        [str(pid) for pid in raw_ids],
        max_turns_per_account=int(cfg.get('gemini_max_turns_per_account', account_router.DEFAULT_MAX_TURNS_PER_ACCOUNT)),
        rate_window_min=int(cfg.get('gemini_rate_window_min', account_router.DEFAULT_RATE_WINDOW_MIN)),
    )
    return pool if pool.profile_ids() else None


def _sleep_inter_batch_gap() -> None:
    lo, hi = INTER_BATCH_GAP_S
    if hi > 0:
        time.sleep(random.uniform(max(0.0, lo), max(lo, hi)))


def _run_batch_on_automator(
    active_automator: Any,
    batch: list[str],
    target_language: str,
    source_language: str,
    glossary: str,
    batch_cues: list[tuple[float, float]] | None,
    batch_context: list[str] | None,
    timeout_s: float,
    batch_hints: list[str] | None = None,
) -> tuple[list[str | None], int]:
    """Run one batch + tiered retries on `active_automator`. Returns (parsed, turns_used)."""
    turns_used = 0
    prompt = build_batch_prompt(batch, target_language, source_language, glossary,
                                cues=batch_cues, context=batch_context,
                                gender_hints=batch_hints)
    answer = active_automator.ask(prompt, timeout_s=timeout_s, lines=len(batch))
    turns_used += 1
    if not answer.get('success'):
        raise GeminiWebError(str(answer.get('message') or 'Gemini web did not answer.'), answer.get('status', 'error'))
    parsed = parse_numbered_answer(answer.get('reply', ''), len(batch))
    invalid = [
        index for index, item in enumerate(parsed)
        if not _answer_is_translation(item, batch[index], target_language)
    ]
    # A wrong-language answer is not a translation: drop it before the retry,
    # otherwise it would survive whenever the retry also fails.
    for index in invalid:
        parsed[index] = None
    if invalid:
        # Re-ask for whatever the answer skipped or wrote in the wrong
        # language in the same conversation. One message for a handful of
        # lines; a large group is split into small groups.
        if len(invalid) <= RETRY_BATCH_SIZE * 2:
            groups = [invalid]
        else:
            groups = [
                invalid[position:position + RETRY_BATCH_SIZE]
                for position in range(0, len(invalid), RETRY_BATCH_SIZE)
            ]
        for group in groups:
            _retry_indices(
                active_automator, parsed, batch, group, target_language, source_language,
                glossary, batch_cues, timeout_s, batch_hints=batch_hints,
            )
            turns_used += 1
    # Last resort, capped: a single line at a time for at most three lines.
    leftovers = [
        index for index, item in enumerate(parsed)
        if not _answer_is_translation(item, batch[index], target_language)
    ][:3]
    for index in leftovers:
        hint = (
            batch_hints[index]
            if batch_hints and len(batch_hints) == len(batch) else None
        )
        single = active_automator.ask(
            build_translation_prompt(
                batch[index], target_language, source_language, gender_hint=hint,
            ),
            timeout_s=timeout_s,
        )
        turns_used += 1
        if single.get('success'):
            candidate = _clean_web_answer(str(single.get('reply') or '')) or None
            if _answer_is_translation(candidate, batch[index], target_language):
                parsed[index] = candidate
    return parsed, turns_used


def _translate_lines_pooled(
    lines: list[str],
    pool: account_router.AccountPool,
    *,
    target_language: str,
    source_language: str,
    timeout_s: float,
    glossary: str,
    cues: list[tuple[float, float]] | None,
    context: list[str] | None,
    automator_factory: Any | None = None,
    health_check: account_router.HealthCheckFn | None = None,
    gender_hints: list[str] | None = None,
) -> list[str | None]:
    """Translate batches across an AccountPool with LRU rotation, rate caps, and failover."""
    results: list[str | None] = []
    hints = _batch_hints(lines, gender_hints)
    batches = [
        (
            start,
            lines[start:start + BATCH_SIZE],
            cues[start:start + BATCH_SIZE] if cues else None,
            hints[start:start + BATCH_SIZE] if hints is not None else None,
        )
        for start in range(0, len(lines), BATCH_SIZE)
    ]
    max_attempts = max(2, len(pool.profile_ids()))
    for batch_idx, (start, batch, batch_cues, batch_hints) in enumerate(batches):
        if batch_idx > 0:
            _sleep_inter_batch_gap()
        batch_context = context if start == 0 else None
        tried_profiles: set[str] = set()
        last_error: Exception | None = None
        parsed: list[str | None] | None = None

        for _attempt in range(max_attempts):
            pid = pool.acquire(health_check=health_check, exclude=tried_profiles)
            if pid is None:
                break
            tried_profiles.add(pid)
            if len(tried_profiles) > 1:
                ev_id = api_events.start(f'chrome:{pid}', provider='chrome', model=MODEL_LABEL, lines=len(batch))
                api_events.finish(ev_id, f'chrome:{pid}', ok=True, provider='chrome', model=MODEL_LABEL,
                                  lines=len(batch), latency_ms=0, error='account_switch')
            acct_lock = pool.account_lock(pid)
            failed_reason: str | None = None
            with acct_lock:
                auto = automator_factory(pid) if automator_factory is not None else GeminiWebAutomator(profile_id=pid)
                try:
                    if hasattr(auto, 'conversation'):
                        with auto.conversation(max_turns_per_chat=pool.max_turns_per_account):
                            candidate_parsed, turns_used = _run_batch_on_automator(
                                auto, batch, target_language, source_language, glossary,
                                batch_cues, batch_context, timeout_s, batch_hints,
                            )
                    else:
                        candidate_parsed, turns_used = _run_batch_on_automator(
                            auto, batch, target_language, source_language, glossary,
                            batch_cues, batch_context, timeout_s, batch_hints,
                        )
                    for _ in range(max(1, turns_used)):
                        pool.record_turn(pid)
                    valid_count = sum(1 for item in candidate_parsed if item is not None)
                    if valid_count == 0 and len(batch) > 0:
                        failed_reason = 'zero_lines'
                        last_error = GeminiWebError('Gemini returned zero valid translations for this batch.', 'error')
                    else:
                        parsed = candidate_parsed
                except GeminiWebError as err:
                    last_error = err
                    failed_reason = _classify_failure(err.status, str(err))
                except Exception as err:  # noqa: BLE001
                    last_error = err
                    failed_reason = _classify_failure('error', str(err))

            if failed_reason is not None:
                pool.mark_failed(pid, failed_reason)
                continue
            pool.release(pid)
            break

        if parsed is None:
            if isinstance(last_error, GeminiWebError):
                raise last_error
            raise GeminiWebError(
                str(last_error or 'All Gemini accounts in the pool are unavailable or cooling down.'),
                'error',
            )
        results.extend(parsed)
    return results


def translate_lines(
    lines: list[str],
    target_language: str = 'Khmer',
    source_language: str = '',
    timeout_s: float = MIN_BATCH_SECONDS,
    glossary: str = '',
    cues: list[tuple[float, float]] | None = None,
    context: list[str] | None = None,
    automator: Any | None = None,
    pool: account_router.AccountPool | None = None,
    automator_factory: Any | None = None,
    health_check: account_router.HealthCheckFn | None = None,
    gender_hints: list[str] | None = None,
) -> list[str | None]:
    """Translate subtitle lines through the selected profile or multi-account pool.

    When an AccountPool is provided (or `gemini_account_pool` is configured in
    Chrome profile settings), routes batches across accounts with LRU round-robin,
    per-account rolling rate caps, health checks on acquire, and automatic failover.
    Otherwise opens one headless Chrome session and keeps subsequent batches in the
    same conversation (rotating to a fresh chat after `MAX_TURNS_PER_CHAT` turns).
    """
    hints = _batch_hints(lines, gender_hints)
    if automator is None:
        active_pool = pool or _configured_pool(chrome_profiles.manager())
        if active_pool is not None and active_pool.profile_ids():
            mgr = chrome_profiles.manager()
            hc = health_check if health_check is not None else (
                (lambda pid: _health_check_profile(mgr, pid, headless=mgr.resolve_headless(None)))
                if automator_factory is None else None
            )
            return _translate_lines_pooled(
                lines, active_pool,
                target_language=target_language,
                source_language=source_language,
                timeout_s=timeout_s,
                glossary=glossary,
                cues=cues,
                context=context,
                automator_factory=automator_factory,
                health_check=hc,
                gender_hints=hints,
            )

    owns_session = automator is None
    active_automator = automator if automator is not None else GeminiWebAutomator()

    def _run() -> list[str | None]:
        results: list[str | None] = []
        for batch_idx, start in enumerate(range(0, len(lines), BATCH_SIZE)):
            if batch_idx > 0 and owns_session:
                _sleep_inter_batch_gap()
            batch = lines[start:start + BATCH_SIZE]
            batch_cues = cues[start:start + BATCH_SIZE] if cues else None
            batch_context = context if start == 0 else None
            batch_hints = hints[start:start + BATCH_SIZE] if hints is not None else None
            parsed, _turns = _run_batch_on_automator(
                active_automator, batch, target_language, source_language, glossary,
                batch_cues, batch_context, timeout_s, batch_hints,
            )
            results.extend(parsed)
        return results

    if owns_session and hasattr(active_automator, 'conversation'):
        with active_automator.conversation():
            return _run()
    return _run()


def build_translation_prompt(text: str, target_language: str = 'Khmer', source_language: str = '',
                             gender_hint: str | None = None) -> str:
    """A subtitle-ready prompt: one line in, one translation out.

    Subtitles need the line itself, not a conversation about it, so the
    instruction asks for the translation only and forbids commentary.
    """
    source = f' from {_language_label(source_language)}' if source_language else ''
    guard = _script_guard(target_language)
    guard_part = f' {guard}' if guard else ''
    gender_part = (
        f'\n{build_gender_instruction([gender_hint])}' if gender_hint is not None else ''
    )
    return (
        f'Translate this subtitle line{source} into {target_language}, even if the line is already in '
        'another language. '
        f'Reply with the translation only — written in {target_language}, no quotes, no transliteration, '
        f'no notes, no explanation, nothing else.{guard_part}{gender_part}\n'
        f'Line: {text}'
    )


class GeminiWebError(RuntimeError):
    """The browser path could not run; the message is meant for the UI."""

    def __init__(self, message: str, status: str = 'error') -> None:
        super().__init__(message)
        self.status = status


class GeminiWebAutomator:
    """Drive Gemini web in the selected Chrome profile.

    Use ``with automator.conversation():`` to keep one browser session and one
    Gemini chat open across an entire translation run (rotating cleanly to a
    fresh chat every ``MAX_TURNS_PER_CHAT`` turns). Calling ``ask()`` outside a
    conversation context keeps the single-prompt open/ask/close behaviour.
    """

    def __init__(
        self,
        manager: chrome_profiles.ChromeProfileManager | None = None,
        *,
        profile_id: str | None = None,
        headless: bool | None = None,
    ) -> None:
        self.manager = manager or chrome_profiles.manager()
        self._profile_id = str(profile_id or '').strip()
        self._headless = headless
        self._active_session: Any | None = None
        self._active_page: Any | None = None
        self._chat_turns: int = 0
        self._max_turns_per_chat: int = MAX_TURNS_PER_CHAT

    def _open_session(self) -> Any:
        if self._profile_id:
            launcher = getattr(self.manager, 'launch_profile_isolated', None) or self.manager.launch_profile
            if self._headless is not None:
                return launcher(self._profile_id, headless=self._headless)
            return launcher(self._profile_id)
        if self._headless is not None:
            return self.manager.launch_selected_profile(headless=self._headless)
        return self.manager.launch_selected_profile()

    @contextmanager
    def conversation(self, max_turns_per_chat: int = MAX_TURNS_PER_CHAT):
        """Keep one Chrome profile session and Gemini chat open across multiple asks."""
        if self._active_session is not None:
            # Already inside an open conversation on this automator.
            yield self
            return
        if not chrome_profiles.playwright_available():
            raise GeminiWebError(chrome_profiles.MISSING_PLAYWRIGHT_MESSAGE, 'error')
        # Per-account lock when targeting an explicit pool profile; global lock otherwise.
        lock = account_router.pool().account_lock(self._profile_id) if self._profile_id else _ASK_LOCK
        with lock:
            try:
                with self._open_session() as session:
                    page = session.page
                    state, message, _url_val = chrome_profiles.gemini_state(page)
                    if state != 'ready':
                        raise GeminiWebError(message, state)
                    self._active_session = session
                    self._active_page = page
                    self._chat_turns = 0
                    self._max_turns_per_chat = max(1, int(max_turns_per_chat))
                    try:
                        yield self
                    finally:
                        if self._chat_turns > 0:
                            try:
                                _wait_for_conversation(page)
                            except Exception:
                                pass
                        self._active_session = None
                        self._active_page = None
                        self._chat_turns = 0
            except chrome_profiles.ChromeProfileError as error:
                raise GeminiWebError(str(error), error.status) from error

    def status(self) -> dict[str, Any]:
        """Selected profile + whether the browser path can run at all."""
        selected = self.manager.get_selected_profile()
        return {
            'selected': selected,
            'playwright_ready': chrome_profiles.playwright_available(),
            'chrome_path': str(chrome_profiles.chrome_executable() or ''),
            'ready': bool(selected) and chrome_profiles.playwright_available(),
        }

    def ask(self, prompt: str, timeout_s: float = 180.0, lines: int = 1) -> dict[str, Any]:
        """Send one prompt and return Gemini's answer as plain text."""
        text = (prompt or '').strip()
        if not text:
            raise GeminiWebError('An empty prompt has nothing to send.', 'error')
        if len(text) > 20_000:
            raise GeminiWebError('That prompt is longer than 20,000 characters.', 'error')
        profile_id = self._profile_id or str(self.manager.config.read().get('selected_profile_id') or '')
        if not profile_id:
            raise GeminiWebError('Select a Chrome profile first.', 'error')
        if not chrome_profiles.playwright_available():
            raise GeminiWebError(chrome_profiles.MISSING_PLAYWRIGHT_MESSAGE, 'error')

        # One node per profile, so the Live tab can show this request travelling.
        node_id = f'chrome:{profile_id}'
        request_id = api_events.start(node_id, provider='chrome', model=MODEL_LABEL, lines=max(1, int(lines)))
        started = time.monotonic()
        try:
            result = self._ask_in_profile(text, timeout_s)
        except Exception as error:
            self._finish(request_id, node_id, started, ok=False, error=error)
            raise
        self._finish(
            request_id, node_id, started, ok=bool(result.get('success')), lines=max(1, int(lines)),
            error='' if result.get('success') else str(result.get('message') or ''),
        )
        return result

    def _ask_in_profile(self, text: str, timeout_s: float) -> dict[str, Any]:
        if self._active_session is not None and self._active_page is not None:
            return self._ask_in_open_session(self._active_session, self._active_page, text, timeout_s)
        # One browser session at a time: launching another closes this one's page.
        with _ASK_LOCK:
            return self._ask_locked(text, timeout_s)

    def _ask_in_open_session(self, session: Any, page: Any, text: str, timeout_s: float) -> dict[str, Any]:
        if self._chat_turns >= self._max_turns_per_chat:
            # Rotate cleanly to a fresh chat by navigating to GEMINI_URL and re-finding composer.
            try:
                _wait_for_conversation(page)
            except Exception:
                pass
            try:
                page.goto(
                    chrome_profiles.GEMINI_URL,
                    wait_until='domcontentloaded',
                    timeout=chrome_profiles.PLAYWRIGHT_TIMEOUT_MS,
                )
            except Exception:
                pass
            state, message, url = chrome_profiles.gemini_state(page)
            if state != 'ready':
                return {
                    'success': False,
                    'status': state,
                    'message': message,
                    'url': url,
                    'profile_id': session.profile['id'],
                }
            _wait_for_prompt_box(page)
            self._chat_turns = 0
        result = self._send_and_read(session, page, text, timeout_s, wait_for_save=False)
        if result.get('success'):
            self._chat_turns += 1
        return result

    def _send_and_read(self, session: Any, page: Any, text: str, timeout_s: float, *,
                       wait_for_save: bool) -> dict[str, Any]:
        before = _response_count(page)
        try:
            _submit(page, text)
            reply = _read_answer(page, before, timeout_s)
        except GeminiWebError as error:
            # A page we cannot drive is a result for the panel, not a crash.
            return {
                'success': False,
                'status': error.status,
                'message': str(error),
                'url': _url(page),
                'profile_id': session.profile['id'],
            }
        except Exception as error:
            return {
                'success': False,
                'status': 'error',
                'message': f'Reading Gemini\'s answer failed: {str(error).splitlines()[0][:300]}',
                'url': _url(page),
                'profile_id': session.profile['id'],
            }
        if not reply:
            return {
                'success': False,
                'status': 'error',
                'message': (
                    'Gemini accepted the prompt but no answer appeared in time. '
                    'The page layout may have changed, or the account hit its limit.'
                ),
                'url': _url(page),
                'profile_id': session.profile['id'],
            }
        if wait_for_save:
            # Keep the tab alive until Gemini has committed the chat.
            _wait_for_conversation(page)
        return {
            'success': True,
            'status': 'ready',
            'reply': reply,
            'url': _url(page),
            'profile_id': session.profile['id'],
            'via': session.via,
        }

    def _ask_locked(self, text: str, timeout_s: float) -> dict[str, Any]:
        try:
            with self._open_session() as session:
                page = session.page
                state, message, url = chrome_profiles.gemini_state(page)
                if state != 'ready':
                    return {
                        'success': False,
                        'status': state,
                        'message': message,
                        'url': url,
                        'profile_id': session.profile['id'],
                    }
                return self._send_and_read(session, page, text, timeout_s, wait_for_save=True)
        except chrome_profiles.ChromeProfileError as error:
            return {'success': False, 'status': error.status, 'message': str(error)}

    @staticmethod
    def _finish(request_id: str, node_id: str, started: float, *, ok: bool, lines: int = 1,
                error: object = '') -> None:
        api_events.finish(
            request_id, node_id, ok=ok, provider='chrome', model=MODEL_LABEL, lines=lines,
            latency_ms=int((time.monotonic() - started) * 1000), error=error,
        )


def _wait_for_prompt_box(page: Any, timeout_s: float | None = None) -> Any:
    # Read the module constant at call time so tests (and callers) can shorten it.
    timeout = PROMPT_WAIT_SECONDS if timeout_s is None else timeout_s
    deadline = time.monotonic() + max(0.1, timeout)
    while time.monotonic() < deadline:
        box = _first_visible(page, PROMPT_SELECTORS)
        if box is not None:
            return box
        try:
            page.wait_for_timeout(300)
        except Exception:
            break
    return None


def _wait_for_conversation(page: Any, timeout_s: float | None = None) -> str:
    """Wait for ``/app/<id>`` (and a short grace period) so history keeps the chat."""
    timeout = CONVERSATION_SAVE_SECONDS if timeout_s is None else timeout_s
    deadline = time.monotonic() + max(0.0, timeout)
    while time.monotonic() < deadline:
        if CONVERSATION_ID.search(_url(page)):
            try:
                page.wait_for_timeout(1200)
            except Exception:
                pass
            return _url(page)
        try:
            page.wait_for_timeout(300)
        except Exception:
            break
    return _url(page)


def _first_visible(page: Any, selectors: tuple[str, ...]) -> Any:
    """First locator that exists for any of the known selectors."""
    for selector in selectors:
        try:
            locator = page.locator(selector)
            if locator.count() > 0:
                return locator.first
        except Exception:
            continue
    return None


def _url(page: Any) -> str:
    try:
        return page.url
    except Exception:
        return ''


def _response_count(page: Any) -> int:
    best = 0
    for selector in RESPONSE_SELECTORS:
        try:
            best = max(best, page.locator(selector).count())
        except Exception:
            continue
    return best


HUMAN_TYPE_MAX_CHARS = 120


def _human_type(page: Any, box: Any, text: str) -> None:
    """Enter prompt text safely and fast:
    - Short prompts (<= 120 chars): char-by-char typing (40-120ms/char), using
      Shift+Enter for newlines so Gemini's composer never submits prematurely.
    - Long/batch prompts (> 120 chars): human-like paste via keyboard.insert_text
      with Shift+Enter between lines (avoids multi-minute typing delays).
    - Always waits a random 300-900ms pause before Enter.
    """
    lo_ms, hi_ms = HUMAN_TYPE_DELAY_MS
    keyboard = getattr(page, 'keyboard', None)
    lines = text.split('\n')

    if len(text) > HUMAN_TYPE_MAX_CHARS and hasattr(keyboard, 'insert_text'):
        # Simulate pasting a prepared subtitle batch with a short human settle pause.
        for idx, line in enumerate(lines):
            if line:
                keyboard.insert_text(line)
            if idx + 1 < len(lines):
                keyboard.press('Shift+Enter')
        page.wait_for_timeout(random.randint(150, 350))
    elif hasattr(box, 'type'):
        for idx, line in enumerate(lines):
            for ch in line:
                delay_ms = random.randint(lo_ms, hi_ms) if hi_ms > 0 else 0
                box.type(ch, delay=delay_ms)
            if idx + 1 < len(lines) and hasattr(keyboard, 'press'):
                keyboard.press('Shift+Enter')
    elif hasattr(keyboard, 'type'):
        for idx, line in enumerate(lines):
            for ch in line:
                keyboard.type(ch)
                if hi_ms > 0:
                    page.wait_for_timeout(random.randint(lo_ms, hi_ms))
            if idx + 1 < len(lines) and hasattr(keyboard, 'press'):
                keyboard.press('Shift+Enter')
    else:
        box.fill(text)

    pre_lo, pre_hi = PRE_ENTER_PAUSE_MS
    if pre_hi > 0:
        page.wait_for_timeout(random.randint(pre_lo, pre_hi))


def _submit(page: Any, text: str) -> None:
    # The editor hydrates after the shell: wait for it instead of failing on the
    # first paint.
    box = _wait_for_prompt_box(page)
    if box is None:
        raise GeminiWebError('The Gemini prompt box was not found; the page layout may have changed.', 'error')
    try:
        box.click()
        _human_type(page, box, text)
        page.keyboard.press('Enter')
    except Exception as error:
        raise GeminiWebError(f'The prompt could not be typed into Gemini: {str(error).splitlines()[0][:300]}', 'error') from error


def _read_answer(page: Any, before: int, timeout_s: float) -> str:
    """Wait until a new answer stops growing across a jittered stability window (1.2-1.6s)."""
    deadline = time.monotonic() + max(MIN_ANSWER_SECONDS, timeout_s)
    last_text = ''
    stable_ms = 0
    target_stable_ms = random.randint(*STABILITY_WINDOW_MS)
    while time.monotonic() < deadline:
        poll_ms = random.randint(*POLL_INTERVAL_RANGE_MS)
        page.wait_for_timeout(poll_ms)
        if _response_count(page) <= before:
            continue
        current = _last_answer_text(page)
        if current and current == last_text:
            stable_ms += poll_ms
            if stable_ms >= target_stable_ms:
                return current
        else:
            stable_ms = 0
            last_text = current
    return last_text


def _last_answer_text(page: Any) -> str:
    for selector in RESPONSE_SELECTORS:
        try:
            locator = page.locator(selector)
            if locator.count() > 0:
                text = _clean_answer_text(locator.last.inner_text())
                if text:
                    return text
        except Exception:
            continue
    return ''


# While Gemini works it renders its activity line ("Translating English to Khmer
# subtitles") and the "Gemini said" label before the answer itself. That header
# is stable for a few polls, so without this guard it was read as the answer on
# long batches — and every line in the batch then looked untranslated.
_STATUS_LINE = re.compile(
    r'^(?:gemini\s+said|translating\b.*|thinking\b.*|analysing\b.*|analyzing\b.*'
    r'|generating\b.*|searching\b.*|show thinking|stop response|working\b.*)$',
    re.IGNORECASE,
)


def _clean_answer_text(raw: str) -> str:
    """Drop Gemini's status header and keep the answer body."""
    text = _ZERO_WIDTH.sub('', str(raw or ''))
    lines = text.splitlines()
    while lines and (not lines[0].strip() or _STATUS_LINE.match(lines[0].strip())):
        lines.pop(0)
    return re.sub(r'\n{3,}', '\n\n', '\n'.join(lines)).strip()
