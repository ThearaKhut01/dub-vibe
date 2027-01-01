from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import random
import re
import secrets
import shutil
import subprocess
import sys
import threading
import time
import unicodedata
import uuid
import wave
import weakref
from xml.sax import saxutils as _saxutils
from abc import ABC, abstractmethod
from collections.abc import Callable
from contextlib import contextmanager
from dataclasses import dataclass
from enum import Enum
from functools import lru_cache
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Abstract base providers
# ---------------------------------------------------------------------------

class SpeechUnavailableError(RuntimeError):
    """The voice engine answered but produced no audio for this voice/language.

    Distinct from a generic failure: it usually means the engine is having a
    server-side problem with that language (Edge TTS returning no audio). Callers use it to stop
    retrying the same engine for every line and to explain the problem to the user.
    """


class SpeechRateLimitedError(RuntimeError):
    """The voice engine refused or dropped a request for a reason that passes on its own.

    HTTP 429 or 403, a connection that could not be made, or a socket that stalled
    past the request timeout — raised only after every retry and backoff was used.
    The engine is not broken for the language and the text is not the problem, so
    callers must neither blacklist the engine nor switch to another voice: the run
    stops, keeps its finished lines, and resumes later with the same voice.
    """


class UnspeakableTextError(ValueError):
    """The line's text has no character the target voice could ever pronounce.

    Distinct from SpeechUnavailableError: the engine is healthy, the TEXT is the
    problem — typically a leftover untranslated line (“千年前” aimed at a Khmer
    voice) or punctuation-only text. Retrying the same text can never succeed and
    blacklisting the language would let one bad line take every other line down,
    so callers flag this line and keep going instead.
    """


class SpeechToTextProvider(ABC):
    @abstractmethod
    def transcribe(self, file_path: str) -> dict:
        """Return transcript data, including timestamps if available."""


class TranslationProvider(ABC):
    @abstractmethod
    def translate(self, text: str, target_language: str, source_language: str = 'en') -> str:
        """Translate a source string into the target language."""


class TextToSpeechProvider(ABC):
    @abstractmethod
    def synthesize(self, text: str, voice: str, output_path: str, language: str) -> dict:
        """Generate a TTS payload for the given segment."""


class SpeakerDetectionProvider(ABC):
    @abstractmethod
    def detect(self, segments: list[dict]) -> list[dict]:
        """Attach speaker labels to transcript segments."""


# ---------------------------------------------------------------------------
# App paths: Store models & tools in app's own folder (CapCut / portable style)
# ---------------------------------------------------------------------------

def get_app_root() -> Path:
    """Return the application installation root directory."""
    if getattr(sys, 'frozen', False):
        exe_path = Path(sys.executable).resolve()
        if exe_path.parent.name.lower() in ('binaries', 'resources', 'tools', 'backend', 'dubvibe-backend-complete'):
            return exe_path.parent.parent
        return exe_path.parent
    return Path(__file__).resolve().parent.parent.parent


def models_root() -> Path:
    """Root folder for all downloaded AI models.

    Always %LOCALAPPDATA%\\DubVibe Studio\\models (resolved from the Windows
    LOCALAPPDATA environment variable, never hard-coded, never Program Files)
    so the local web UI and the packaged desktop app share one model store.
    DUBVIBE_MODELS_DIR overrides for advanced setups.
    """
    override = os.environ.get('DUBVIBE_MODELS_DIR')
    if override:
        root = Path(override).expanduser()
    else:
        local_app_data = os.environ.get('LOCALAPPDATA')
        base = Path(local_app_data) if local_app_data else Path.home() / 'AppData' / 'Local'
        root = base / 'DubVibe Studio' / 'models'
    root.mkdir(parents=True, exist_ok=True)
    return root


def get_storage_dir(category: str) -> Path:
    """Return an app-local storage directory for models, data, or cache.

    Models always live in the shared AppData model root (see models_root) so
    both interfaces use the same store. Other categories prefer
    `<AppRoot>/<category>` and fall back to `%LOCALAPPDATA%\\DubVibe\\<category>`
    when the install folder is read-only (e.g. C:\\Program Files).
    """
    if category == 'models':
        return models_root()

    env_override = os.environ.get(f'DUBVIBE_{category.upper()}_DIR')
    if env_override:
        path = Path(env_override).expanduser()
        path.mkdir(parents=True, exist_ok=True)
        return path

    app_root = get_app_root()
    app_target = app_root / category
    try:
        app_target.mkdir(parents=True, exist_ok=True)
        test_file = app_target / '.write_test'
        test_file.touch()
        test_file.unlink()
        return app_target
    except (PermissionError, OSError):
        local_app_data = Path(os.environ.get('LOCALAPPDATA', Path.home() / 'AppData' / 'Local'))
        fallback = local_app_data / 'DubVibe' / category
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


# ---------------------------------------------------------------------------
# Speech-to-text: Faster-Whisper (local, offline after first model download)
# ---------------------------------------------------------------------------

class FasterWhisperProvider(SpeechToTextProvider):
    """Transcription through the shared model manager.

    The active model (tiny .. large-v3-turbo), device, and compute type come
    from the model manager, so the local web UI and the Windows desktop app
    always transcribe with the same engine and the same model files.
    """

    def transcribe(self, file_path: str, progress_callback=None, should_cancel=None,
                   language: str | None = None, beam_size: int = 5,
                   word_timestamps: bool = True) -> dict:
        from . import model_manager

        model = model_manager.get_whisper_model()
        # Cancel checks around the two uninterruptible phases — model load and
        # the upfront decode+VAD inside transcribe() can take tens of seconds
        # on long videos, and the flag was previously only seen between
        # segments, so a cancel during that window appeared dead.
        if should_cancel is not None and should_cancel():
            return {'provider': 'Faster-Whisper', 'model': model_manager.selected_model_id(),
                    'language': None, 'segments': [], 'source_file': file_path,
                    'cancelled': True, 'status': 'ok'}
        segments, info = model.transcribe(
            file_path,
            vad_filter=True,
            vad_parameters={'min_silence_duration_ms': 350, 'speech_pad_ms': 120},
            beam_size=beam_size,
            language=language,
            word_timestamps=word_timestamps,
        )
        if should_cancel is not None and should_cancel():
            return {'provider': 'Faster-Whisper', 'model': model_manager.selected_model_id(),
                    'language': info.language, 'segments': [], 'source_file': file_path,
                    'cancelled': True, 'status': 'ok'}
        results = []
        cancelled = False
        for segment in segments:
            if should_cancel is not None and should_cancel():
                cancelled = True
                break
            text = segment.text.strip()
            if not text:
                continue
            seg_start = float(segment.start)
            seg_end = float(segment.end)
            words = list(segment.words) if (word_timestamps and segment.words) else []
            if words:
                # Snap cue boundaries to the exact first/last spoken word instead of
                # Whisper's coarse segment token timestamps (prevents 1-2s lip-sync drift).
                w_start = float(words[0].start)
                w_end = float(words[-1].end)
                if w_end > w_start >= 0.0:
                    seg_start, seg_end = w_start, w_end
            entry = {
                'id': f'seg_{len(results) + 1}',
                'start': round(seg_start, 3),
                'end': round(seg_end, 3),
                'speaker': 'Speaker 1',
                'text': text,
            }
            if words:
                entry['words'] = [
                    {
                        'start': round(word.start, 3),
                        'end': round(word.end, 3),
                        'word': word.word,
                        'probability': round(word.probability, 2),
                    }
                    for word in words
                ]
            results.append(entry)
            # Throttled: one frame per 10 segments keeps progress useful without
            # flooding the WebSocket and the UI log on long videos.
            if progress_callback is not None and len(results) % 10 == 0:
                progress_callback(len(results), float(segment.end))
        return {
            'provider': 'Faster-Whisper',
            'model': model_manager.selected_model_id(),
            'language': info.language,
            'segments': results,
            'source_file': file_path,
            'cancelled': cancelled,
            'status': 'ok',
        }


# ---------------------------------------------------------------------------
# Translation: Argos Translate (local offline) with Google Translate fallback
# ---------------------------------------------------------------------------

# Standard language name -> ISO code mapping shared by translation providers.
LANGUAGE_CODES: dict[str, str] = {
    'English': 'en',
    'French': 'fr',
    'Khmer': 'km',
    'Spanish': 'es',
    'Chinese': 'zh',
    'Japanese': 'ja',
    'Korean': 'ko',
    'Thai': 'th',
    'Vietnamese': 'vi',
    'German': 'de',
    'Portuguese': 'pt',
    'Russian': 'ru',
    'Arabic': 'ar',
    'Hindi': 'hi',
    'Indonesian': 'id',
}


def _resolve_lang_code(language: str) -> str:
    """Resolve a human-readable language name or code to an ISO 639-1 code."""
    return LANGUAGE_CODES.get(language, language.lower()[:2])


# ---------------------------------------------------------------------------
# Target-script validation for translated lines
# ---------------------------------------------------------------------------

# Unicode script ranges for the non-Latin writing systems the app can target,
# keyed by ISO 639-1 code. Latin-script targets (fr, es, de, vi...) have no
# script guarantee to verify, so they are absent on purpose.
NON_LATIN_SCRIPT_RANGES: dict[str, str] = {
    'km': '\u1780-\u17FF',               # Khmer: consonants, vowels, signs, digits
    'th': '\u0E00-\u0E7F',               # Thai (also lo partly)
    'zh': '\u4E00-\u9FFF',               # CJK unified ideographs
    'ja': '\u3040-\u30FF\u4E00-\u9FFF',  # kana + kanji
    'ko': '\uAC00-\uD7AF\u1100-\u11FF',  # Hangul syllables + jamo
    'ru': '\u0400-\u04FF',               # Cyrillic (also uk, bg, sr...)
    'ar': '\u0600-\u06FF',               # Arabic (also fa, ur...)
    'hi': '\u0900-\u097F',               # Devanagari (also mr, ne...)
}


def _text_snippet(text: str, limit: int = 40) -> str:
    """A short single-line version of the text for error messages."""
    body = re.sub(r'\s+', ' ', str(text or '')).strip()
    return body[:limit] + ('…' if len(body) > limit else '')


def _text_speakable(text: str, language: str, voice: str | None = None) -> bool:
    """Return False when a voice for `language` has nothing to pronounce in `text`.

    Edge neural voices answer NoAudioReceived for text that contains no word they
    can say. Verified live against the Khmer and en-US voices (2026-11): a pure
    leftover-Chinese line (“千年前” for a Khmer voice), punctuation-only text
    (“...”, “។”) and a Khmer word on an English voice all fail deterministically,
    while digits (ASCII and native), romanized names and mixed text
    (“សមរភូមិ 千年前”) synthesize fine — the voice just speaks the part it can.
    So a character counts as speakable when it is a letter/digit of the target
    language's script, an ASCII letter/digit, or — when the voice is an explicit
    neural id — a letter of the voice's own prefix (“km-KH-...” can say Khmer no
    matter the requested dub language).
    """
    lang = language
    if voice and _NEURAL_ID_RE.match(voice):
        lang = voice.split('-', 1)[0]
    script = NON_LATIN_SCRIPT_RANGES.get(_resolve_lang_code(lang))
    for char in str(text or ''):
        if unicodedata.category(char)[0] not in ('L', 'N'):
            continue  # whitespace, punctuation (“...”, “។”), symbols, combining marks
        if char.isascii():
            return True  # an ASCII letter/digit: every Edge voice pronounces it
        if script is None:
            continue  # Latin-script target: only ASCII letters/digits are safe to assume
        if re.match(f'[{script}]', char):
            return True  # a letter/digit the target language's voice pronounces
    return False


def target_uses_non_latin_script(target_language: str) -> bool:
    """Return True when the target language is written in a non-Latin script."""
    return _resolve_lang_code(target_language) in NON_LATIN_SCRIPT_RANGES


_CJK_RANGES = '\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF\uAC00-\uD7AF'
_THAI_RE = re.compile(r'[\u0E00-\u0E7F]')
_CJK_RE = re.compile(f'[{_CJK_RANGES}]')


def foreign_script_leaks(text: str, target_language: str) -> list[str]:
    """Return names of unexpected non-Latin scripts leaked into `text`.

    Catches partial or mixed-script translations (for example Thai letters or
    leftover Chinese phrases inside a Khmer translation) that still contain
    some target-script characters and would otherwise slip past a count-only
    script check.
    """
    body = str(text or '')
    if not body:
        return []
    target_code = _resolve_lang_code(target_language)
    leaks: list[str] = []
    if target_code != 'th' and _THAI_RE.search(body):
        leaks.append('Thai')
    if target_code not in ('zh', 'ja', 'ko') and _CJK_RE.search(body):
        leaks.append('Chinese/CJK')
    return leaks


def _short_cjk_source(source_text: str) -> bool:
    """True for a short Chinese/Japanese/Korean line (usually a name or term)."""
    body = re.sub(r'\s+', '', str(source_text or ''))
    return 1 <= len(body) <= 12 and bool(re.search(f'[{_CJK_RANGES}]', body))


def _looks_romanized_name(text: str) -> bool:
    """A name-sized Latin answer: one to three capitalized words, no placeholders."""
    body = str(text or '')
    if re.search(r'[\[\]{}<>]', body):
        return False  # "[need khmer wording]" and other placeholders are not names
    words = re.findall(r"[A-Za-z][A-Za-z'’\-]*", body)
    if not 1 <= len(words) <= 3:
        return False
    return all(word[:1].isupper() for word in words)


def _translation_script_ok(
    text: str, source_text: str, source_language: str, target_language: str,
) -> bool:
    """Return True when `text` plausibly IS a translation into the target language.

    The most damaging online-engine failure for dubbing is an answer in the wrong
    script — an English refusal, a transliteration, or the source line echoed
    back — which would be dubbed as English-sounding audio over the video. For a
    non-Latin target the result must actually be written in that script, and
    Latin letters must not dominate it (a brand name inside a real translation
    stays acceptable). Latin-script targets and number-only lines carry nothing
    to verify and always pass.

    Short CJK lines are the exception: a character name has no translation and
    every engine romanizes it ("蕭顏" -> "Xiao Yan"). Rejecting that used to fail
    an entire run on a handful of names, so a name-sized romanization is accepted.
    """
    body = str(text or '').strip()
    if foreign_script_leaks(body, target_language):
        return False  # leaked Thai or CJK characters inside a non-Thai/non-CJK target

    script = NON_LATIN_SCRIPT_RANGES.get(_resolve_lang_code(target_language))
    if script is None:
        return True

    source = str(source_text or '')
    if not re.search(r'[^\W\d_]', source):
        return True  # pure numbers/punctuation: no script to check against

    if not body:
        return False
    if re.sub(r'\s+', ' ', body).casefold() == re.sub(r'\s+', ' ', source).strip().casefold():
        return False  # the source came back unchanged

    script_chars = len(re.findall(f'[{script}]', body))
    latin_chars = len(re.findall('[A-Za-z]', body))
    name_like = _short_cjk_source(source)
    if script_chars == 0:
        # Romanized name/term: "Xiao Yan", "Xueer?" — not an English refusal.
        return name_like and _looks_romanized_name(body)
    if latin_chars <= script_chars:
        return True
    # Mostly-Latin answer for a short CJK line: proper names kept in Latin next
    # to real Khmer text ("... បានធំឡើង" with three names in front).
    return name_like and not re.search(r'[\[\]{}<>]', body)


# Reasoning-style models sometimes answer with their entire chain of thought
# ("Source text... Meaning... Option 1... Selected Translation...") instead of
# the line alone. These helpers strip, validate, and salvage that pollution so
# a subtitle never ends up as an analysis essay or a doubled sentence.
_SENTENCE_ENDERS = '។।。！!？?；;…'
_META_LINE = re.compile(
    r'^\s*(?:[*>-]|\d+[.)])?\s*'
    r'(?:source text|meaning|context|tone|breakdown|option|alternative|candidate'
    r'|selected translation|final translation|translation selected|note|notes'
    r'|pinyin|romanization|check|checking|refine|refining|script analysis|intent)\b',
    re.IGNORECASE,
)


class _WrongScriptError(RuntimeError):
    """An engine answered in the wrong script; re-requesting cannot fix it."""


def _strip_reasoning(raw: str) -> str:
    """Remove <think>-style reasoning blocks and stray think tags from an answer."""
    text = str(raw or '')
    # Paired blocks go away entirely.
    if re.search(r'<think\b[^>]*>.*?</think\s*>', text, re.DOTALL | re.IGNORECASE):
        text = re.sub(r'<think\b[^>]*>.*?</think\s*>', '', text, flags=re.DOTALL | re.IGNORECASE)
    # An answer emitted behind an unterminated block sits after the LAST
    # closing tag; anything above it is reasoning, never the translation.
    opens = re.findall(r'<think\b', text, re.IGNORECASE)
    closes = re.findall(r'</think\s*>', text, re.IGNORECASE)
    if closes:
        text = re.split(r'</think\s*>', text, flags=re.IGNORECASE)[-1]
        text = re.sub(r'^[\s>]*', '', text)
    elif opens:
        text = ''  # unclosed think block: no usable answer followed it
    # Stray tags left around non-think markup.
    text = re.sub(r'</?(?:think|reasoning)\b[^>]*>', '', text, flags=re.IGNORECASE)
    return text.strip()


def _subtitle_length_ok(text: str, source_text: str) -> bool:
    """Reject sprawling answers: a subtitle line is about the size of its source.

    A real translation grows at most a few times over the source (Khmer writes
    Chinese/English dialogue with roughly 3-6x more characters). A dumped
    reasoning chain runs dozens of times longer — that is never a line.
    """
    body = re.sub(r'\s+', '', str(text or ''))
    source = re.sub(r'\s+', '', str(source_text or ''))
    if not body or not source or not re.search(r'[^\W\d_]', source):
        return True
    return len(body) <= max(len(source) * 6, len(source) + 30)


def _collapse_duplicate_sentences(text: str) -> str:
    """Remove an immediately repeated sentence ('A។A។' -> 'A។').

    Some reasoning answers end with the chosen line twice back to back; the
    second copy must never reach the dub audio.
    """
    parts = re.split(rf'([{_SENTENCE_ENDERS}])', str(text or ''))
    rebuilt = ''
    previous: str | None = None
    index = 0
    while index < len(parts):
        unit = parts[index]
        ender = parts[index + 1] if index + 1 < len(parts) else ''
        key = re.sub(r'\s+', '', unit)
        if key and key == previous:
            index += 2  # same sentence again: drop it, keep the first copy
            continue
        if key:
            previous = key
        rebuilt += unit + ender
        index += 2
    return rebuilt.strip() or str(text or '').strip()


def _extract_subtitle_answer(
    raw: str, source_text: str, source_language: str, target_language: str,
) -> str | None:
    """Salvage the real translated line out of a verbose model answer.

    Iterates the lines of the answer bottom-up (reasoning models put the final
    choice last), keeps every translation-labelled line and every candidate
    that reads like the target language at subtitle length, and returns the
    most recent one. Returns None when nothing in the answer looks like the
    translation — the caller then retries or fails over.
    """
    lines = [line.strip() for line in _strip_reasoning(raw).splitlines() if line.strip()]
    extracted = ''
    for line in reversed(lines):
        label = re.match(r'^\s*[-*>]?\s*(?:selected translation|final translation|best translation)\s*[:：]\s*(.+)$', line, re.IGNORECASE)
        if label:
            line = label.group(1).strip().strip('"“”').strip()
        elif _META_LINE.match(line):
            continue
        line = line.strip('`').strip()
        if not line:
            continue
        line = _collapse_duplicate_sentences(line)
        if not re.sub(r'\s+', '', line).strip(_SENTENCE_ENDERS):
            continue
        if not _translation_script_ok(line, source_text, source_language, target_language):
            continue
        if not _subtitle_length_ok(line, source_text):
            continue
        extracted = line
        break
    return extracted or None


def _argos_available() -> bool:
    """Return True if argostranslate is installed and importable."""
    try:
        import importlib.util
        return importlib.util.find_spec('argostranslate') is not None
    except Exception:
        return False


# Argos keeps an online package index. Refreshing it costs a network request,
# and it used to be refreshed once per line whenever a pair was missing — a
# Khmer video with no zh->km package made one request per subtitle line before
# falling through to Google. Cache the catalogue and remember pairs that are
# not available so the chain fails over immediately instead of re-probing.
_ARGOS_INDEX_TTL = 600.0
_ARGOS_MISSING_TTL = 600.0
_ARGOS_PACKAGES: list | None = None
_ARGOS_INDEX_AT = 0.0
_ARGOS_MISSING_PAIRS: dict[tuple[str, str], float] = {}
_ARGOS_LOCK = threading.Lock()


# Google's free endpoint answers 429 when a machine sends too many lines in a
# short time. Retrying the same line four times costs ~100 s and still fails, so
# a 429 parks the engine briefly: the rest of the run stops with one clear
# message instead of sending hundreds of doomed requests.
_GOOGLE_COOLDOWN_SECONDS = 60.0
_GOOGLE_COOLDOWN_UNTIL = 0.0
_GOOGLE_LOCK = threading.Lock()


def reset_argos_cache() -> None:
    """Forget the cached package index and missing pairs (after installing one)."""
    global _ARGOS_PACKAGES, _ARGOS_INDEX_AT
    with _ARGOS_LOCK:
        _ARGOS_PACKAGES = None
        _ARGOS_INDEX_AT = 0.0
        _ARGOS_MISSING_PAIRS.clear()


class ArgosTranslationProvider(TranslationProvider):
    """Lightweight offline translation using Argos Translate.

    Language packages are downloaded on first use (~50-100 MB per pair) and
    stored under %LOCALAPPDATA%/DubVibe/argos.  After the initial download
    translations run entirely offline.
    """

    @staticmethod
    def _data_dir() -> Path:
        return get_storage_dir('models') / 'argos'

    @staticmethod
    def _configure_settings() -> None:
        """Point Argos Translate at the app's model folder.

        Argos resolves installed packages through ``package_dirs`` and extracts
        downloads into ``package_data_dir``, so all three settings must move
        together: setting only ``data_dir`` leaves the default package folder in
        place, which hides packages that are actually installed (and breaks the
        offline engine check). The language list is lru_cached, so it is cleared
        when the paths change.
        """
        import argostranslate.settings as argos_settings
        from argostranslate import translate as argos_translate

        data_dir = ArgosTranslationProvider._data_dir()
        data_dir.mkdir(parents=True, exist_ok=True)
        packages_dir = data_dir / 'packages'
        packages_dir.mkdir(parents=True, exist_ok=True)
        unchanged = (
            Path(argos_settings.data_dir) == data_dir
            and [Path(entry) for entry in argos_settings.package_dirs] == [packages_dir]
            and Path(argos_settings.package_data_dir) == packages_dir
        )
        if unchanged:
            return
        argos_settings.data_dir = data_dir
        argos_settings.package_dirs = [packages_dir]
        argos_settings.package_data_dir = packages_dir
        argos_translate.get_installed_languages.cache_clear()

    @staticmethod
    def _available_packages(force_refresh: bool = False) -> list:
        """The Argos package catalogue, refreshed at most once every ten minutes."""
        global _ARGOS_PACKAGES, _ARGOS_INDEX_AT
        from argostranslate import package as argos_package

        with _ARGOS_LOCK:
            stale = (
                _ARGOS_PACKAGES is None
                or force_refresh
                or time.monotonic() - _ARGOS_INDEX_AT > _ARGOS_INDEX_TTL
            )
            if stale:
                argos_package.update_package_index()
                _ARGOS_PACKAGES = list(argos_package.get_available_packages())
                _ARGOS_INDEX_AT = time.monotonic()
            return list(_ARGOS_PACKAGES or [])

    @staticmethod
    def _pair_recently_missing(source: str, target: str) -> bool:
        with _ARGOS_LOCK:
            marked = _ARGOS_MISSING_PAIRS.get((source, target))
            if marked is None:
                return False
            if time.monotonic() - marked > _ARGOS_MISSING_TTL:
                _ARGOS_MISSING_PAIRS.pop((source, target), None)
                return False
            return True

    @staticmethod
    def _mark_pair_missing(source: str, target: str) -> None:
        with _ARGOS_LOCK:
            _ARGOS_MISSING_PAIRS[(source, target)] = time.monotonic()

    @staticmethod
    def _ensure_package(source: str, target: str) -> bool:
        """Download the language package if it is not already installed.

        Returns True when the requested pair is available, False otherwise.
        A missing pair is remembered for ten minutes so a whole run does not
        refresh the catalogue (a network request) once per subtitle line.
        """
        try:
            from argostranslate import package as argos_package, translate as argos_translate

            ArgosTranslationProvider._configure_settings()

            # Check if the pair is already installed.
            installed = argos_translate.get_installed_languages()
            if ArgosTranslationProvider._find_installed_translation(installed, source, target) is not None:
                return True
            if ArgosTranslationProvider._pair_recently_missing(source, target):
                return False

            # Try to download the package.
            pkg = next(
                (
                    candidate
                    for candidate in ArgosTranslationProvider._available_packages()
                    if candidate.from_code == source and candidate.to_code == target
                ),
                None,
            )
            if pkg is None:
                # No direct package for this pair; the caller may pivot via English.
                ArgosTranslationProvider._mark_pair_missing(source, target)
                return False
            download_path = pkg.download()
            argos_package.install_from_path(download_path)
            installed = argos_translate.get_installed_languages()
            found = ArgosTranslationProvider._find_installed_translation(installed, source, target) is not None
            reset_argos_cache()
            return found
        except Exception as error:
            logger.warning('Argos package install failed for %s->%s: %s', source, target, error)
            ArgosTranslationProvider._mark_pair_missing(source, target)
            return False

    def translate(self, text: str, target_language: str, source_language: str = 'en') -> str:
        source = _resolve_lang_code(source_language)
        target = _resolve_lang_code(target_language)
        if source == target:
            return text

        # Ensure the language package is installed.
        if self._ensure_package(source, target):
            return self._translate_with_pair(text, source, target)

        # Argos has no direct package: pivot through English (e.g. km->en->fr).
        if source != 'en' and target != 'en':
            if self._ensure_package(source, 'en') and self._ensure_package('en', target):
                intermediate = self._translate_with_pair(text, source, 'en')
                return self._translate_with_pair(intermediate, 'en', target)

        raise RuntimeError(
            f'Argos Translate language pair {source}->{target} is not available. '
            'Download it first or fall back to online translation.'
        )

    @staticmethod
    def supports_pair(source_language: str, target_language: str) -> bool:
        """Return True when Argos can translate source->target, directly or via English.

        Mirrors translate(): a direct package, or a pivot through English. Answers
        from the installed packages and the online catalogue without translating.
        """
        source = _resolve_lang_code(source_language)
        target = _resolve_lang_code(target_language)
        if source == target:
            return True
        try:
            from argostranslate import translate as argos_translate

            ArgosTranslationProvider._configure_settings()

            installed = argos_translate.get_installed_languages()
            if ArgosTranslationProvider._find_installed_translation(installed, source, target) is not None:
                return True
            if ArgosTranslationProvider._pair_recently_missing(source, target):
                return False
            packages = ArgosTranslationProvider._available_packages()
            catalogue = {(p.from_code, p.to_code) for p in packages}
            if (source, target) in catalogue:
                return True
            if source != 'en' and target != 'en':
                if (source, 'en') in catalogue and ('en', target) in catalogue:
                    return True
            ArgosTranslationProvider._mark_pair_missing(source, target)
            return False
        except Exception as error:
            logger.warning('Argos pair check failed for %s->%s: %s', source, target, error)
            return False

    @staticmethod
    def _find_installed_translation(installed: list, source: str, target: str):
        """Return an installed translation for source->target, or None.

        Note: ``Language.get_translation`` takes a single Language object and
        returns one translation or None — it must not be given the list.
        """
        source_lang = next((lang for lang in installed if lang.code == source), None)
        target_lang = next((lang for lang in installed if lang.code == target), None)
        if source_lang is None or target_lang is None:
            return None
        return source_lang.get_translation(target_lang)

    @staticmethod
    def _translate_with_pair(text: str, source: str, target: str) -> str:
        from argostranslate import translate as argos_translate

        ArgosTranslationProvider._configure_settings()
        installed = argos_translate.get_installed_languages()
        translation_obj = ArgosTranslationProvider._find_installed_translation(installed, source, target)
        if translation_obj is None:
            raise RuntimeError(f'Translation pair {source}->{target} not found in Argos Translate')

        result = translation_obj.translate(text)
        if not result or not result.strip():
            raise RuntimeError('Argos Translate returned an empty result')
        return result


class GoogleTranslateProvider(TranslationProvider):
    """Free online translation via the Google Translate API (requires internet)."""

    max_attempts = 4

    @staticmethod
    def _cooldown_remaining() -> float:
        with _GOOGLE_LOCK:
            return max(0.0, _GOOGLE_COOLDOWN_UNTIL - time.monotonic())

    @staticmethod
    def _park() -> None:
        """Stop sending lines to Google after it says 429 (rate limited)."""
        global _GOOGLE_COOLDOWN_UNTIL
        with _GOOGLE_LOCK:
            _GOOGLE_COOLDOWN_UNTIL = time.monotonic() + _GOOGLE_COOLDOWN_SECONDS

    def translate(self, text: str, target_language: str, source_language: str = 'en') -> str:
        target = _resolve_lang_code(target_language)
        source = _resolve_lang_code(source_language)
        if source == target:
            return text
        remaining = self._cooldown_remaining()
        if remaining > 0:
            raise RuntimeError(
                'Google Translate is rate-limiting this machine. '
                f'Wait about {max(1, int(remaining))} seconds, then press Translate again — '
                'finished lines are already saved.'
            )
        query = urlencode({'client': 'gtx', 'sl': source, 'tl': target, 'dt': 't', 'q': text})
        url = f'https://translate.googleapis.com/translate_a/single?{query}'
        # Same trust settings as the keyed providers, so a corporate CA bundle
        # (DUBVIBE_CA_BUNDLE) fixes every online call in the app, not just some.
        from backend.app.online_providers import _ssl_context

        last_error: Exception | None = None
        for attempt in range(self.max_attempts):
            try:
                # A browser-like User-Agent avoids the aggressive throttling that
                # the endpoint applies to default urllib clients on long runs.
                request = Request(url, headers={'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'})
                with urlopen(request, timeout=30, context=_ssl_context()) as response:
                    payload = json.load(response)
                translated = ''.join(part[0] for part in payload[0] if part and part[0])
                if not translated:
                    raise RuntimeError('Google Translate returned an empty result')
                # Guard the last-resort engine too, but never re-request: a
                # wrong-script answer will not change on a second identical
                # call, so fail over immediately instead of sleeping/retrying.
                if not _translation_script_ok(translated, text, source_language, target_language):
                    raise _WrongScriptError(
                        f'Google Translate returned text that is not in {target_language}'
                    )
                return translated
            except _WrongScriptError:
                raise
            except Exception as error:
                last_error = error
                # A 429 is about the whole endpoint, not this line: retrying it
                # four times costs ~100 seconds per subtitle line and still
                # fails. Park the engine so the run stops with one clear
                # message instead of hammering Google for the rest of the video.
                if isinstance(error, HTTPError) and error.code == 429:
                    self._park()
                    raise RuntimeError(
                        'Google Translate rate-limited this machine (HTTP 429). '
                        f'Wait about {int(_GOOGLE_COOLDOWN_SECONDS)} seconds, then press '
                        'Translate again — finished lines are already saved.'
                    ) from error
                if attempt < self.max_attempts - 1:
                    # Transient network drops: exponential backoff with jitter.
                    time.sleep(0.5 * (2 ** attempt) + random.uniform(0.0, 0.5))
        raise RuntimeError(
            f'Google Translate failed after {self.max_attempts} attempts: {last_error}'
        ) from last_error

    GOOGLE_BATCH_MAX_LINES = 15
    GOOGLE_BATCH_MAX_CHARS = 1200

    def supports_batch(self) -> bool:
        return True

    def translate_batch(
        self,
        lines: list[str],
        context: list[str] | None = None,
        glossary: str = '',
        *,
        source_language: str = 'auto',
        target_language: str = 'Khmer',
        tone: str = 'natural and consistent',
        usage: dict[str, int] | None = None,
        meta: dict[str, Any] | None = None,
        gender_hints: list[str] | None = None,
    ) -> list[str | None]:
        """Translate lines in ~15-line newline-joined groups to cut requests by ~10-15x.

        Falls back to per-line translation only if Google merges/splits newlines
        so line alignment is never silently shifted.
        """
        if not lines:
            return []
        results: list[str | None] = [None] * len(lines)
        chunks = split_translation_batches(
            list(lines),
            max_lines=self.GOOGLE_BATCH_MAX_LINES,
            max_chars=self.GOOGLE_BATCH_MAX_CHARS,
        )
        cursor = 0
        for chunk in chunks:
            size = len(chunk)
            sanitized = [' '.join(str(item or '').splitlines()).strip() for item in chunk]
            if size == 1:
                try:
                    results[cursor] = self.translate(sanitized[0], target_language, source_language)
                    if usage is not None:
                        usage['requests'] = int(usage.get('requests', 0)) + 1
                except Exception:
                    if self._cooldown_remaining() > 0:
                        raise
                cursor += 1
                continue

            joined = '\n'.join(sanitized)
            batch_ok = False
            try:
                raw = self.translate(joined, target_language, source_language)
                if usage is not None:
                    usage['requests'] = int(usage.get('requests', 0)) + 1
                parts = [part.strip() for part in str(raw or '').splitlines()]
                if len(parts) == size and all(
                    part and _translation_script_ok(part, src, source_language, target_language)
                    for part, src in zip(parts, sanitized)
                ):
                    for offset, part in enumerate(parts):
                        results[cursor + offset] = part
                    batch_ok = True
            except Exception:
                if self._cooldown_remaining() > 0:
                    raise

            if not batch_ok:
                for offset, src in enumerate(sanitized):
                    try:
                        results[cursor + offset] = self.translate(src, target_language, source_language)
                        if usage is not None:
                            usage['requests'] = int(usage.get('requests', 0)) + 1
                    except Exception:
                        if self._cooldown_remaining() > 0:
                            raise
            cursor += size
        return results


# ---------------------------------------------------------------------------
# Batch translation: one request for a group of subtitle lines
# ---------------------------------------------------------------------------

# One subtitle line is a tiny request, but repeating the full instruction block
# for every line is what made the old translate step expensive: on a 300-line
# video the system prompt alone was sent 300 times. Lines are now grouped into
# requests that are bounded by BOTH a line count and a character budget, so a
# batch never turns into a huge single completion either.
TRANSLATION_BATCH_MAX_LINES = 60
TRANSLATION_BATCH_MAX_CHARS = 5000
TRANSLATION_CONTEXT_LINES = 3
TRANSLATION_BATCH_RETRIES = 2
TRANSLATION_OUTPUT_TOKEN_CAP = 8192

# "1|text" (the id is batch-local, 1-based) — tolerant of spacing and bolding.
_BATCH_LINE = re.compile(r'^\s*(?:\*{1,2})?\[?(\d+)\]?(?:\*{1,2})?\s*\|\s*(?:\*{1,2})?\s?(.*)$')
# Fallback numbered formats ("1. text", "1) text", "1: text", "[1] text") so
# valid model replies are not thrown away into costly retries + 1-by-1 calls.
_BATCH_LINE_ALT = re.compile(r'^\s*(?:\*{1,2})?(?:\[(\d+)\]|(\d+))(?:\*{1,2})?\s*(?:[.):\-–]\s+|\s+)(.+)$')

_TRANSLATION_SYSTEM_TEMPLATE = (
    'You are a professional dubbing translator. Translate subtitle lines into '
    '{TARGET} for voice-over. The source language is {SOURCE} (auto-detect per line).\n'
    '\n'
    'Rules:\n'
    '1. Input: one line per item as "ID|text". Output the same IDs in the same order as "ID|translation".\n'
    '2. Output exactly one line per input line. Never merge, split, skip, or add lines.\n'
    '3. Output ONLY the {TARGET_NAME} translations. No explanations, notes, quotes, pinyin, or markdown.\n'
    '4. Translate for speech: natural spoken {TARGET_NAME}, easy to read aloud. Not word by word. '
    'Keep it as short as possible so it fits the original timing.\n'
    '5. Chinese: translate the meaning, not the characters. Convert idioms, slang, and internet '
    'phrases into natural {TARGET_NAME}. Resolve omitted subjects using CONTEXT.\n'
    '6. Names: keep brand/product/technical terms in original form. Chinese person names in '
    '{TARGET_NAME} transliteration, spelled the same way every time.\n'
    '7. Numbers as digits.\n'
    '8. Use CONTEXT only to understand meaning. Never output it.\n'
    '9. Lines that are only a sound or symbol ([Music], ♪, (笑)) are returned unchanged.\n'
    '10. Keep the tone consistent: {TONE}.\n'
    '\n'
    'Glossary (use these exact translations):\n'
    '{GLOSSARY}'
)

# The prompt above is written for the product's default target; other targets
# substitute their own name so the same rules still read correctly.
_TARGET_LABELS = {
    'km': ('Khmer', 'ភាសាខ្មែរ'),
    'khmer': ('Khmer', 'ភាសាខ្មែរ'),
}


def translation_target_label(target_language: str) -> tuple[str, str]:
    """(English name, native name) for the system prompt."""
    code = _resolve_lang_code(target_language or 'Khmer')
    if code in _TARGET_LABELS:
        return _TARGET_LABELS[code]
    name = str(target_language or 'Khmer').strip() or 'Khmer'
    return name, name


def _segment_field(seg: Any, key: str) -> Any:
    if isinstance(seg, dict):
        return seg.get(key)
    return getattr(seg, key, None)


def segment_gender_hint(seg: Any) -> str:
    """Voice-detected speaker gender for a subtitle segment: male/female/unknown.

    ``gender_source == 'default'`` means no detector ever ran (segments are
    created with gender='male' and gender_source='default'), so it must never
    steer translation grammar. Model/neighbor/pitch/manual/forced are trusted.
    """
    gender = str(_segment_field(seg, 'gender') or '').strip().lower()
    source = str(_segment_field(seg, 'gender_source') or '').strip().lower()
    if source == 'default' or gender not in ('male', 'female'):
        return 'unknown'
    return gender


def _normalise_gender_hint(value: Any) -> str:
    hint = str(value or '').strip().lower()
    return hint if hint in ('male', 'female', 'unknown') else 'unknown'


def _valid_gender_hints(gender_hints: Any, count: int) -> list[str] | None:
    """Sanitised hints when one-per-line was provided, else None."""
    if gender_hints is None:
        return None
    try:
        hints = list(gender_hints)
    except TypeError:
        return None
    if len(hints) != count:
        return None
    return [_normalise_gender_hint(hint) for hint in hints]


def build_gender_instruction(gender_hints: list[str] | None,
                             ids: list[int] | None = None) -> str:
    """The prompt clause mapping each input line to its trusted gender tag."""
    if not gender_hints:
        return ''
    hints = [_normalise_gender_hint(hint) for hint in gender_hints]
    identifiers = (
        list(ids) if ids is not None and len(ids) == len(hints)
        else list(range(1, len(hints) + 1))
    )
    tag_list = '[' + ', '.join(
        f'{identifier}:{hint}' for identifier, hint in zip(identifiers, hints)
    ) + ']'
    return (
        'Speaker gender tags come from voice detection and apply to each matching input line '
        f'(never guess, swap, or ignore them): {tag_list}. Use the speaker\'s tagged gender for '
        'pronouns, grammatical gender, titles, and address terms in the translation. If a tag is '
        '\'unknown\', do NOT invent a gender — use neutral wording where the target language allows.'
    )


def build_translation_system_prompt(
    glossary: str = '',
    tone: str = 'natural and consistent',
    target_language: str = 'Khmer',
    gender_hints: list[str] | None = None,
) -> str:
    """The batch instruction block, sent once per request (never per line).

    ``glossary`` is the project's small term list ("王明=វ៉ាង មីង" lines); an
    empty glossary becomes the literal ``none`` so the model never gets a blank
    section it might fill with invented terms.
    """
    target, native = translation_target_label(target_language)
    prompt = _TRANSLATION_SYSTEM_TEMPLATE.format(
        TARGET=f'{target} ({native})',
        TARGET_NAME=target,
        SOURCE='English or Chinese',
        TONE=str(tone or 'natural and consistent').strip(),
        GLOSSARY=str(glossary or '').strip() or 'none',
    )
    if _resolve_lang_code(target_language or 'Khmer') == 'km':
        prompt += (
            '\n\nScript rule: Write every translated phrase completely in Khmer Unicode '
            '(ក-អ). Never output Thai letters (ก-ฮ) or leave Chinese characters untranslated.'
        )
    if gender_hints:
        prompt += '\n\n' + build_gender_instruction(gender_hints)
    return prompt


def build_translation_user_message(lines: list[str], context: list[str] | None = None,
                                  ids: list[int] | None = None,
                                  gender_hints: list[str] | None = None) -> str:
    """``CONTEXT:`` (previous lines, never translated) + ``TRANSLATE:`` with IDs.

    ``ids`` keeps a line's id stable when only the failed lines are re-sent; by
    default the lines are numbered 1..n. The gender instruction is prepended
    only when one hint per line was supplied, so the numbered input block stays
    the last thing in the message and existing callers see the exact old shape.
    """
    context_block = '\n'.join(str(line) for line in (context or [])[-TRANSLATION_CONTEXT_LINES:] if str(line).strip())
    identifiers = list(ids) if ids is not None else list(range(1, len(lines) + 1))
    hints = _valid_gender_hints(gender_hints, len(lines))
    gender_block = (
        build_gender_instruction(hints, identifiers) + '\n\n'
        if hints is not None else ''
    )
    numbered = '\n'.join(f'{identifier}|{line}' for identifier, line in zip(identifiers, lines))
    return f'{gender_block}CONTEXT:\n{context_block or "none"}\n\nTRANSLATE:\n{numbered}'


def _build_prompt(
    lines: list[Any],
    *,
    target_language: str = 'Khmer',
    source_language: str = 'auto',
    context: list[str] | None = None,
    glossary: str = '',
    tone: str = 'natural and consistent',
    gender_hints: list[str] | None = None,
) -> str:
    """Compatibility JSON-input prompt with optional speaker-gender clause.

    The live batch path uses :func:`build_translation_system_prompt` and
    :func:`build_translation_user_message`; this helper keeps the original
    ``Input JSON:`` contract available (last block, byte-identical payload).
    """
    texts: list[str] = []
    for item in lines:
        if isinstance(item, dict):
            texts.append(str(item.get('source_text') or item.get('text') or ''))
        elif hasattr(item, 'source_text') or hasattr(item, 'text'):
            texts.append(str(_segment_field(item, 'source_text') or _segment_field(item, 'text') or ''))
        else:
            texts.append(str(item or ''))
    target, native = translation_target_label(target_language)
    prompt = (
        f'Translate each subtitle line into {target} ({native}) for voice-over. '
        f'Keep it natural and spoken. Tone: {str(tone or "natural and consistent").strip()}. '
        f'Glossary: {str(glossary or "").strip() or "none"}.'
    )
    context_block = '\n'.join(str(line) for line in (context or [])[-TRANSLATION_CONTEXT_LINES:] if str(line).strip())
    if context_block:
        prompt += f'\n\nCONTEXT:\n{context_block}'
    hints = _valid_gender_hints(gender_hints, len(texts))
    if hints is not None:
        prompt += '\n\n' + build_gender_instruction(hints)
    return f'{prompt}\n\nInput JSON:\n{json.dumps(texts, ensure_ascii=False)}'


def accepts_keyword_argument(func: Any, name: str) -> bool:
    """True when calling ``func(..., name=...)`` is accepted (explicit or **kwargs)."""
    try:
        params = inspect.signature(func).parameters
    except (TypeError, ValueError):
        return False
    return name in params or any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in params.values()
    )


def estimate_tokens(text: str) -> int:
    """Rough token count for a mixed English/CJK/Khmer body.

    Deliberately conservative: Khmer costs more tokens per character than Latin
    text, and under-estimating would truncate the batch.
    """
    return max(1, int(len(str(text or '')) / 2.2) + 1)


def batch_output_token_budget(user_message: str, line_count: int) -> int:
    """About 3x the input tokens, bounded by a sane floor and ceiling.

    The floor is per line, not a constant: Khmer costs far more tokens per
    character in some tokenizers (Mistral emitted ~64 tokens for one short line),
    so a 25-line batch needs real headroom or the answer is cut mid-line.
    """
    budget = 3 * estimate_tokens(user_message) + 64
    floor = 512 + 80 * max(0, line_count - 1)
    return int(min(TRANSLATION_OUTPUT_TOKEN_CAP, max(budget, floor)))


def split_translation_batches(
    texts: list[str],
    max_lines: int = TRANSLATION_BATCH_MAX_LINES,
    max_chars: int = TRANSLATION_BATCH_MAX_CHARS,
) -> list[list[str]]:
    """Order-preserving groups bounded by line count and characters.

    A single line longer than the character budget still gets its own batch:
    dropping it would silently leave that subtitle untranslated.
    """
    batches: list[list[str]] = []
    current: list[str] = []
    used = 0
    for text in texts:
        cost = len(str(text or '')) + 8  # the "N|" prefix and the newline
        if current and (len(current) >= max_lines or used + cost > max_chars):
            batches.append(current)
            current, used = [], 0
        current.append(text)
        used += cost
    if current:
        batches.append(current)
    return batches


def parse_batch_reply(raw: str, expected_ids: list[int] | set[int] | None = None) -> dict[int, str]:
    """``ID|translation`` lines from a model answer, keyed by ID.

    Tolerant of markdown fences, blank lines, prose around the answer, and
    common numbered formats (``1. text``, ``1) text``, ``1: text``, ``[1] text``)
    when a model omits the pipe separator. Duplicate ids keep the last answer
    (reasoning models sometimes restate a line).
    """
    text = _strip_reasoning(raw)
    text = re.sub(r'```[a-zA-Z]*', '', text)
    parsed: dict[int, str] = {}
    alt_parsed: dict[int, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        match = _BATCH_LINE.match(stripped)
        if match:
            identifier = int(match.group(1))
            if expected_ids is not None and identifier not in expected_ids:
                continue
            value = match.group(2).strip()
            if value:
                parsed[identifier] = value
            continue
        alt = _BATCH_LINE_ALT.match(stripped)
        if alt:
            identifier = int(alt.group(1) or alt.group(2))
            if expected_ids is not None and identifier not in expected_ids:
                continue
            value = alt.group(3).strip()
            if value:
                alt_parsed[identifier] = value
    for identifier, value in alt_parsed.items():
        if identifier not in parsed:
            parsed[identifier] = value
    return parsed


def _clean_batch_value(raw: str, source: str, source_language: str, target_language: str) -> str | None:
    """One accepted translation (or None) using the existing validators."""
    cleaned = str(raw or '').strip().strip('"“”').strip()
    if not cleaned:
        return None
    if _translation_script_ok(cleaned, source, source_language, target_language) and _subtitle_length_ok(cleaned, source):
        return cleaned
    salvaged = _extract_subtitle_answer(cleaned, source, source_language, target_language)
    if salvaged and _translation_script_ok(salvaged, source, source_language, target_language) and _subtitle_length_ok(salvaged, source):
        return salvaged
    return None


# Engines that answered "slow down" are skipped for a while instead of being
# asked again for every line of the video (the same policy the Google engine
# already applies to its own 429s).
_PARKED_ENGINES: dict[str, float] = {}
_PARK_SECONDS = 60.0


def _park_engine(key: str, seconds: float = _PARK_SECONDS) -> None:
    _PARKED_ENGINES[key] = time.monotonic() + seconds


def _engine_parked(key: str) -> bool:
    until = _PARKED_ENGINES.get(key)
    if until is None:
        return False
    if time.monotonic() >= until:
        _PARKED_ENGINES.pop(key, None)
        return False
    return True


def _looks_rate_limited(error: Exception) -> bool:
    message = str(error).lower()
    return '429' in message or 'rate limit' in message or 'quota' in message or 'resource_exhausted' in message


class OnlineLLMTranslationProvider(TranslationProvider):
    """Base for the paid online engines: one line in, one translation out.

    Both hosted LLMs support every language this app offers (Khmer included), which
    is why they are not gated on the TTS language tables. The prompt mirrors the
    local Qwen engine so switching engines keeps the same dubbing style.
    """

    ENGINE = ''
    DEFAULT_MODEL = ''

    def __init__(self, style_hint: str | None = None) -> None:
        self.style_hint = style_hint

    def _provider_label(self) -> str:
        return self.ENGINE.capitalize()

    def _key(self) -> str:
        from . import api_keys

        key = api_keys.get_key(self.ENGINE)
        if not key:
            raise RuntimeError(
                f'{self._provider_label()} API key is not configured '
                '(add it in API Settings to translate with this engine).'
            )
        return key

    def _build_prompt(
        self,
        lines: list[Any],
        *,
        target_language: str = 'Khmer',
        source_language: str = 'auto',
        context: list[str] | None = None,
        glossary: str = '',
        tone: str = 'natural and consistent',
        gender_hints: list[str] | None = None,
    ) -> str:
        return _build_prompt(
            lines, target_language=target_language, source_language=source_language,
            context=context, glossary=glossary, tone=tone, gender_hints=gender_hints,
        )

    def _messages(self, text: str, target_language: str, source_language: str,
                  gender_hint: str | None = None) -> list[dict]:
        system = (
            'You are a professional subtitle translator for movie dubbing. '
            f"Translate the user's line from {source_language} to {target_language}. "
            'Keep it natural, spoken, and concise — like real movie dialogue. '
            'Preserve tone and emotion. '
            'Answer with ONLY the translated line itself — one line of plain text. '
            'Never show reasoning, analysis, alternatives, labels, quotes, or the '
            'source line, and never repeat the translation. '
            'Write personal names phonetically in the target language\'s own script.'
        )
        if target_uses_non_latin_script(target_language):
            system += (
                f' Write the line in {target_language} native script only — never '
                f'transliterate, never repeat the {source_language} text, never explain.'
            )
        if self.style_hint:
            system += f' Character/style direction: {self.style_hint}'
        if gender_hint is not None:
            system += '\n\n' + build_gender_instruction([gender_hint])
        return [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': text},
        ]

    def _complete(self, messages: list[dict], key: str) -> str:  # pragma: no cover - overridden
        raise NotImplementedError

    def _invoke(self, messages: list[dict]) -> str:
        """One completion through this provider's stored API key pool (falls back across keys)."""
        from . import api_keys

        return api_keys.call_with_fallback(
            self.ENGINE,
            lambda key: self._complete(messages, key),
            allow_empty=(self.ENGINE == 'custom'),
            missing_message=(
                f'{self._provider_label()} API key is not configured '
                '(add it in API Settings to translate with this engine).'
            ),
        )

    @staticmethod
    def _clean_result(result: object) -> str:
        return str(result or '').strip().strip('"“”').strip()

    def _accepts(self, candidate: str, text: str, source_language: str, target_language: str) -> bool:
        """A clean result that is in the target script and subtitle-sized."""
        return bool(candidate) and _translation_script_ok(
            candidate, text, source_language, target_language,
        ) and _subtitle_length_ok(candidate, text)

    # Batched requests want a low temperature (subtitle lines must stay literal);
    # engines with extra switches return them from _batch_generation_config.
    BATCH_TEMPERATURE = 0.2

    def _batch_generation_config(self) -> dict:
        return {'temperature': self.BATCH_TEMPERATURE}

    def _batch_messages(self, system: str, user: str) -> list[dict]:
        return [
            {'role': 'system', 'content': system},
            {'role': 'user', 'content': user},
        ]

    def _batch_complete(self, system: str, user: str, max_tokens: int,
                        usage: dict[str, int] | None = None,
                        meta: dict[str, Any] | None = None) -> str:
        """One batched completion through this provider's stored API key pool."""
        from . import api_events, api_keys

        base_meta = dict(meta or {})
        base_meta.setdefault('node_id', f'legacy:{self.ENGINE}')
        lines = int(base_meta.get('lines') or 0)
        messages = self._batch_messages(system, user)

        def attempt(key: str) -> str:
            hint = api_events.hint_for(key)
            request_id = api_events.start(
                base_meta['node_id'], provider=self.ENGINE, model=self.DEFAULT_MODEL,
                lines=lines, key_hint=hint,
            )
            started = time.monotonic()
            try:
                text = self._complete(messages, key)
            except Exception as error:
                api_events.finish(
                    request_id, base_meta['node_id'], ok=False, provider=self.ENGINE,
                    lines=lines, latency_ms=int((time.monotonic() - started) * 1000),
                    error=error, key_hint=hint,
                )
                raise
            api_events.finish(
                request_id, base_meta['node_id'], ok=True, provider=self.ENGINE, lines=lines,
                latency_ms=int((time.monotonic() - started) * 1000), key_hint=hint,
            )
            return text

        return api_keys.call_with_fallback(
            self.ENGINE,
            attempt,
            allow_empty=(self.ENGINE == 'custom'),
            rotate=True,
            missing_message=(
                f'{self._provider_label()} API key is not configured '
                '(add it in API Settings to translate with this engine).'
            ),
        )

    def supports_batch(self) -> bool:
        return True

    def translate_batch(
        self,
        lines: list[str],
        context: list[str] | None = None,
        glossary: str = '',
        *,
        source_language: str = 'auto',
        target_language: str = 'Khmer',
        tone: str = 'natural and consistent',
        usage: dict[str, int] | None = None,
        meta: dict[str, Any] | None = None,
        gender_hints: list[str] | None = None,
    ) -> list[str | None]:
        """Translate ``lines`` in as few requests as possible.

        Returns one entry per input line: the translation, or ``None`` when the
        model never produced a usable line for it (the caller then falls back to
        the single-line path for just that line). Missing ids are re-requested on
        their own — never the whole batch.
        """
        results: list[str | None] = [None] * len(lines)
        if not lines:
            return results
        hints = _valid_gender_hints(gender_hints, len(lines))
        hints_by_id = (
            {index + 1: hint for index, hint in enumerate(hints)}
            if hints is not None else {}
        )
        system = build_translation_system_prompt(
            glossary=glossary, tone=tone, target_language=target_language,
        )
        pending: dict[int, str] = {index + 1: text for index, text in enumerate(lines)}
        # A truncated answer (the model stops mid-line at its token ceiling) is
        # retried in smaller groups instead of the same oversized request.
        group_size = len(lines)
        for round_index in range(TRANSLATION_BATCH_RETRIES + 1):
            if not pending:
                break
            if round_index:
                # Backoff with jitter, only for the lines that came back missing.
                time.sleep(0.6 * (2 ** (round_index - 1)) + random.uniform(0.0, 0.4))
                if usage is not None:
                    usage['retries'] = int(usage.get('retries', 0)) + 1
            pending_ids = sorted(pending)
            groups = [pending_ids[start:start + group_size] for start in range(0, len(pending_ids), group_size)]
            for ids in groups:
                subset = [pending[identifier] for identifier in ids]
                subset_hints = (
                    [hints_by_id[identifier] for identifier in ids]
                    if hints is not None else None
                )
                user = build_translation_user_message(
                    subset, context=context, ids=ids, gender_hints=subset_hints,
                )
                before = dict(usage) if usage is not None else {}
                raw = self._batch_complete(
                    system, user, batch_output_token_budget(user, len(subset)), usage,
                    {'lines': len(subset), **(meta or {})},
                )
                if usage is not None:
                    usage['requests'] = int(usage.get('requests', 0)) + 1
                    # One line per request: what was sent, what it cost, which retry
                    # round it belonged to. This is the audit trail the old per-line
                    # path never had.
                    logger.info(
                        'Translation batch request: lines=%d retry=%d prompt_tokens=%d '
                        'candidates_tokens=%d thoughts_tokens=%d',
                        len(subset), round_index,
                        int(usage.get('prompt_tokens', 0)) - int(before.get('prompt_tokens', 0)),
                        int(usage.get('candidates_tokens', 0)) - int(before.get('candidates_tokens', 0)),
                        int(usage.get('thoughts_tokens', 0)) - int(before.get('thoughts_tokens', 0)),
                    )
                parsed = parse_batch_reply(raw, set(ids))
                if not parsed and str(raw or '').strip():
                    # The model answered, but not in "ID|translation" form: keep the
                    # evidence instead of silently reporting an empty result.
                    logger.warning(
                        'Unparseable batch answer from %s (lines=%d): %s',
                        type(self).__name__, len(subset), str(raw)[:300],
                    )
                for identifier in ids:
                    candidate = parsed.get(identifier)
                    if candidate is None:
                        continue
                    cleaned = _clean_batch_value(
                        candidate, pending[identifier], source_language, target_language,
                    )
                    if cleaned is None:
                        continue
                    results[identifier - 1] = cleaned
                    pending.pop(identifier, None)
            if pending:
                group_size = max(4, group_size // 2)
        return results

    def translate(self, text: str, target_language: str, source_language: str = 'en',
                  gender_hint: str | None = None) -> str:
        if not str(text or '').strip():
            return ''
        # Exactly ONE engine call per line (the normal cost): cleanup and
        # salvage below are local string work and never spend tokens or time.
        raw = self._invoke(self._messages(
            text, target_language, source_language, gender_hint=gender_hint,
        ))
        cleaned = self._clean_result(_strip_reasoning(raw))
        if not cleaned:
            raise RuntimeError(f'{self._provider_label()} returned an empty translation')
        if self._accepts(cleaned, text, source_language, target_language):
            result = cleaned
        else:
            # Reasoning-style engines sometimes answer with their whole analysis
            # ("Source text... Meaning... Option 1... Selected Translation...") or
            # the line doubled. Salvage the last line that actually reads like the
            # translation — free, same single answer, no second request.
            result = _extract_subtitle_answer(raw, text, source_language, target_language) or ''
            if not result:
                # Nothing usable in the answer: fail over immediately (as any
                # provider error always has), never by paying for another
                # completion.
                raise RuntimeError(
                    f'{self._provider_label()} did not return {target_language} text'
                    + (f' (got: {cleaned[:60]})' if cleaned else '')
                )
        return result


class GeminiTranslationProvider(OnlineLLMTranslationProvider):
    """Google Gemini text translation through the stored Gemini API key."""

    ENGINE = 'gemini'
    # app-settings.json key: the model this engine uses for translation.
    MODEL_SETTING = 'gemini_translation_model'
    FALLBACK_MODEL = 'gemini-2.5-flash'

    @classmethod
    def model_name(cls) -> str:
        """Configured text model (``gemini-2.5-flash`` unless the user changes it)."""
        from . import model_manager

        try:
            configured = str(model_manager.load_settings().get(cls.MODEL_SETTING) or '').strip()
        except Exception:
            configured = ''
        return configured or cls.FALLBACK_MODEL

    def _complete(self, messages: list[dict], key: str) -> str:
        from .online_providers import gemini_chat

        return gemini_chat(key, messages, model=self.model_name())

    def _batch_generation_config(self) -> dict:
        # 2.5-style models think by default and a subtitle batch never needs it.
        return {'temperature': self.BATCH_TEMPERATURE, 'thinkingConfig': {'thinkingBudget': 0}}

    def _batch_complete(self, system: str, user: str, max_tokens: int,
                        usage: dict[str, int] | None = None,
                        meta: dict[str, Any] | None = None) -> str:
        """Batched request: instruction once, low temperature, no thinking (with key fallback)."""
        from . import api_events, api_keys
        from .online_providers import gemini_chat

        base_meta = dict(meta or {})
        base_meta.setdefault('node_id', 'legacy:gemini')

        def attempt(key: str) -> tuple[str, dict[str, Any]]:
            call_meta = {**base_meta, 'key_hint': api_events.hint_for(key)}
            return gemini_chat(
                key,
                [{'role': 'user', 'content': user}],
                model=self.model_name(),
                generation_config={
                    'temperature': self.BATCH_TEMPERATURE,
                    'maxOutputTokens': int(max_tokens),
                    'thinkingConfig': {'thinkingBudget': 0},
                },
                system_instruction=system,
                want_usage=True,
                prefer_requested=True,
                api_meta=call_meta,
            )

        text, result_meta = api_keys.call_with_fallback(
            'gemini',
            attempt,
            rotate=True,
            missing_message=(
                f'{self._provider_label()} API key is not configured '
                '(add it in API Settings to translate with this engine).'
            ),
        )
        if usage is not None:
            totals = result_meta.get('usage') or {}
            for field in ('prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                usage[field] = int(usage.get(field, 0)) + int(totals.get(field, 0))
            logger.info(
                'Gemini translation: model=%s prompt=%s candidates=%s thoughts=%s finish=%s',
                result_meta.get('model'), totals.get('prompt_tokens'), totals.get('candidates_tokens'),
                totals.get('thoughts_tokens'), result_meta.get('finish_reason'),
            )
        return text

    @staticmethod
    def is_available() -> bool:
        from . import api_keys

        return api_keys.has_key('gemini')


class OpenAITranslationProvider(OnlineLLMTranslationProvider):
    """OpenAI text translation through the stored OpenAI API key."""

    ENGINE = 'openai'

    def _complete(self, messages: list[dict], key: str) -> str:
        from .online_providers import OPENAI_DEFAULT_CHAT_MODEL, openai_chat

        return openai_chat(key, messages, model=OPENAI_DEFAULT_CHAT_MODEL)

    @staticmethod
    def is_available() -> bool:
        from . import api_keys

        return api_keys.has_key('openai')


class CodeCraftTranslationProvider(OnlineLLMTranslationProvider):
    """CodeCraft API text translation (OpenAI-compatible, free monthly tier).

    Translation only: the CodeCraft API exposes no speech endpoint, so this
    engine never appears in the TTS picker. Keys start with ``cc_``.
    """

    ENGINE = 'codecraft'

    def _provider_label(self) -> str:
        return 'CodeCraft'

    def _complete(self, messages: list[dict], key: str) -> str:
        from .online_providers import CODECRAFT_DEFAULT_CHAT_MODEL, codecraft_chat

        return codecraft_chat(key, messages, model=CODECRAFT_DEFAULT_CHAT_MODEL)

    @staticmethod
    def is_available() -> bool:
        from . import api_keys

        return api_keys.has_key('codecraft')


class CustomAPITranslationProvider(OnlineLLMTranslationProvider):
    """Any OpenAI-compatible endpoint the user configures (base URL + model).

    Translation only: the app cannot know whether a custom endpoint has a speech
    API, so it never appears in the TTS picker. The key is optional because local
    servers (LM Studio, vLLM, Ollama) usually accept requests without one.
    """

    ENGINE = 'custom'

    def _provider_label(self) -> str:
        return 'Custom API'

    def _key(self) -> str:
        from . import api_keys

        return api_keys.get_key('custom') or ''

    def _complete(self, messages: list[dict], key: str) -> str:
        from . import custom_api

        return custom_api.chat(key, messages)

    def _batch_complete(self, system: str, user: str, max_tokens: int,
                        usage: dict[str, int] | None = None,
                        meta: dict[str, Any] | None = None) -> str:
        """Batched request with an explicit output ceiling, token accounting, and key fallback."""
        from . import api_events, api_keys, custom_api

        base_meta = dict(meta or {})
        base_meta.setdefault('node_id', 'legacy:custom')
        messages = self._batch_messages(system, user)

        def attempt(key: str) -> tuple[str, dict[str, int]]:
            call_meta = {**base_meta, 'key_hint': api_events.hint_for(key)}
            tokens: dict[str, int] = {}
            text = custom_api.chat(
                key,
                messages,
                max_tokens=int(max_tokens),
                usage_out=tokens,
                api_meta=call_meta,
            )
            return text, tokens

        text, tokens = api_keys.call_with_fallback('custom', attempt, allow_empty=True, rotate=True)
        if usage is not None:
            for field in ('prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                usage[field] = int(usage.get(field, 0)) + int(tokens.get(field, 0))
        return text

    @staticmethod
    def is_available() -> bool:
        from . import custom_api

        return custom_api.is_configured()


class _LocalGatewayTranslationProvider(OnlineLLMTranslationProvider):
    """Translation via a local OpenAI-compatible AI gateway (9Router or Gemini Web2API)."""

    GATEWAY_ID = '9router'
    ENGINE = '9router'
    LABEL = '9Router AI Gateway'

    def _provider_label(self) -> str:
        return self.LABEL

    def _key(self) -> str:
        return ''

    def _complete(self, messages: list[dict], key: str) -> str:
        del key
        from . import local_gateways

        return local_gateways.chat(self.GATEWAY_ID, messages)

    def _batch_complete(self, system: str, user: str, max_tokens: int,
                        usage: dict[str, int] | None = None,
                        meta: dict[str, Any] | None = None) -> str:
        from . import local_gateways

        base_meta = dict(meta or {})
        base_meta.setdefault('node_id', f'gateway:{self.GATEWAY_ID}')
        messages = self._batch_messages(system, user)
        tokens: dict[str, int] = {}
        text = local_gateways.chat(
            self.GATEWAY_ID,
            messages,
            max_tokens=int(max_tokens),
            usage_out=tokens,
            api_meta=base_meta,
        )
        if usage is not None:
            for field in ('prompt_tokens', 'candidates_tokens', 'thoughts_tokens'):
                usage[field] = int(usage.get(field, 0)) + int(tokens.get(field, 0))
        return text

    @classmethod
    def is_available(cls) -> bool:
        from . import local_gateways

        return local_gateways.is_running(cls.GATEWAY_ID, timeout=1.0)


class NineRouterTranslationProvider(_LocalGatewayTranslationProvider):
    GATEWAY_ID = '9router'
    ENGINE = '9router'
    LABEL = '9Router AI Gateway'


class GeminiWeb2ApiTranslationProvider(_LocalGatewayTranslationProvider):
    GATEWAY_ID = 'gemini_web2api'
    ENGINE = 'gemini_web2api'
    LABEL = 'Gemini Web2API Bridge'


# Every language the app offers is supported by the hosted LLMs (unlike their TTS
# voices, which do not officially list Khmer).
ONLINE_TRANSLATION_ENGINES = ('gemini', 'openai', 'codecraft', 'custom', '9router', 'gemini_web2api')
# Engines that need a browser instead of a key. They are never chosen by Auto:
# each line costs seconds and a chat turn.
BROWSER_TRANSLATION_ENGINES = ('gemini_web',)


class GeminiWebTranslationProvider(TranslationProvider):
    """Subtitle translation through the Gemini web app in the selected Chrome profile.

    Deliberately serial (one browser, one conversation): the batching that makes
    this fast happens inside one message, not across parallel browsers.
    """

    ENGINE = 'gemini_web'

    def __init__(self, style_hint: str | None = None) -> None:
        self.style_hint = style_hint
        self._session_automator: Any | None = None

    @contextmanager
    def session_context(self):
        """Keep one Chrome profile + Gemini chat open for all batches of a run."""
        from . import gemini_web

        if self._session_automator is not None:
            yield
            return
        automator = gemini_web.GeminiWebAutomator()
        with automator.conversation():
            self._session_automator = automator
            try:
                yield
            finally:
                self._session_automator = None

    @staticmethod
    def is_available() -> bool:
        from . import chrome_profiles

        if not chrome_profiles.playwright_available():
            return False
        try:
            return bool(chrome_profiles.manager().config.read().get('selected_profile_id'))
        except Exception:
            return False

    def supports_batch(self) -> bool:
        return True

    def translate(self, text: str, target_language: str, source_language: str = 'en',
                  gender_hint: str | None = None) -> str:
        from . import gemini_web

        if not str(text or '').strip():
            return ''
        automator = self._session_automator or gemini_web.GeminiWebAutomator()
        result = automator.ask(
            gemini_web.build_translation_prompt(
                text, target_language, source_language, gender_hint=gender_hint,
            ),
        )
        if not result.get('success'):
            raise RuntimeError(str(result.get('message') or 'Gemini web did not answer.'))
        return gemini_web.apply_web_gemini_reply(str(result.get('reply') or '')).strip()

    def translate_batch(self, lines: list[str], context: list[str] | None = None,
                        glossary: str = '', *, source_language: str = 'auto',
                        target_language: str = 'Khmer', tone: str = 'natural and consistent',
                        usage: dict[str, int] | None = None,
                        meta: dict[str, Any] | None = None,
                        gender_hints: list[str] | None = None) -> list[str | None]:
        from . import gemini_web

        if not lines:
            return []
        source = '' if source_language in ('', 'auto') else source_language
        cues = (meta or {}).get('cues') or None
        hints = _valid_gender_hints(gender_hints, len(lines))
        results = gemini_web.translate_lines(
            list(lines), target_language, source, glossary=glossary,
            cues=[(float(start), float(end)) for start, end in cues] if cues else None,
            context=context,
            automator=self._session_automator,
            gender_hints=hints,
        )
        if usage is not None:
            usage['lines'] = int(usage.get('lines', 0)) + len(lines)
        return results



class HybridTranslationProvider(TranslationProvider):
    """Translation chain with a user-selectable first choice.

    Default (``auto``) order stays local/free: Qwen3 4B -> Argos -> Google, plus
    Gemini -> OpenAI -> CodeCraft when their keys exist but only if explicitly
    chosen, so configuring a key never silently spends the user's quota or money.
    ``preference`` moves one engine to the front; the rest stay as fallbacks.
    """

    def __init__(self, style_hint: str | None = None, preference: str = 'auto') -> None:
        self._qwen: TranslationProvider | None = None
        self._nllb: TranslationProvider | None = None
        self._offline: TranslationProvider | None = None
        self._online = GoogleTranslateProvider()
        # Paid engines are instantiated only when a key exists; the key is read
        # again per call, so adding a key takes effect without a restart.
        self._gemini: TranslationProvider | None = None
        self._openai: TranslationProvider | None = None
        self._codecraft: TranslationProvider | None = None
        self._custom: TranslationProvider | None = None
        self._nine_router: TranslationProvider | None = None
        self._gemini_web2api: TranslationProvider | None = None
        self._gemini_web: TranslationProvider | None = None
        self._mode: str = 'online'
        self._preference = preference if preference in (
            'qwen', 'nllb', 'argos', 'google', *ONLINE_TRANSLATION_ENGINES, *BROWSER_TRANSLATION_ENGINES,
        ) else 'auto'

        try:
            if GeminiTranslationProvider.is_available():
                self._gemini = GeminiTranslationProvider(style_hint)
        except Exception as error:
            logger.info('Gemini translation unavailable: %s', error)

        try:
            if OpenAITranslationProvider.is_available():
                self._openai = OpenAITranslationProvider(style_hint)
        except Exception as error:
            logger.info('OpenAI translation unavailable: %s', error)

        try:
            if CodeCraftTranslationProvider.is_available():
                self._codecraft = CodeCraftTranslationProvider(style_hint)
        except Exception as error:
            logger.info('CodeCraft translation unavailable: %s', error)

        try:
            if CustomAPITranslationProvider.is_available():
                self._custom = CustomAPITranslationProvider(style_hint)
        except Exception as error:
            logger.info('Custom API translation unavailable: %s', error)

        if self._preference == '9router':
            try:
                if NineRouterTranslationProvider.is_available():
                    self._nine_router = NineRouterTranslationProvider(style_hint)
            except Exception as error:
                logger.info('9Router translation unavailable: %s', error)

        if self._preference == 'gemini_web2api':
            try:
                if GeminiWeb2ApiTranslationProvider.is_available():
                    self._gemini_web2api = GeminiWeb2ApiTranslationProvider(style_hint)
            except Exception as error:
                logger.info('Gemini Web2API translation unavailable: %s', error)

        try:
            if GeminiWebTranslationProvider.is_available():
                self._gemini_web = GeminiWebTranslationProvider(style_hint)
        except Exception as error:
            logger.info('Gemini web translation unavailable: %s', error)

        try:
            from . import qwen_local

            # A Qwen that cannot load is worse than no Qwen: the chain would
            # retry it on every line and then translate the video with the
            # fallback engine while the UI still says "Qwen". Skip it here and
            # let first_engine() report the engine that will really run.
            if qwen_local.is_installed() and qwen_local.runtime_problem() is None:
                self._qwen = qwen_local.QwenTranslationProvider(style_hint)
                self._mode = 'qwen'
            elif qwen_local.is_installed():
                logger.warning(
                    'Qwen3 4B is installed but llama.cpp cannot start (%s); '
                    'translation will use the next engine.', qwen_local.runtime_problem(),
                )
        except Exception as error:
            logger.info('Qwen local translation unavailable: %s', error)

        try:
            from . import nllb_local

            if nllb_local.is_installed():
                self._nllb = nllb_local.NllbTranslationProvider()
                self._mode = 'nllb'
        except Exception as error:
            logger.info('NLLB-200 translation unavailable: %s', error)

        if _argos_available():
            try:
                self._offline = ArgosTranslationProvider()
                self._mode = 'offline'
            except Exception:
                logger.info('Argos Translate is installed but failed to initialise; using online fallback.')

    @property
    def active_mode(self) -> str:
        return self._mode

    def _chain(self) -> list[tuple[str, TranslationProvider]]:
        """Available providers, preference first, each entry at most once."""
        # Auto stays local/free: a configured key is used only when the user picks
        # that engine, so translation never costs money by surprise. NLLB is opt-in
        # for the same reason (it is not in the Auto order).
        # An explicit LOCAL choice stays local: choosing Qwen/NLLB/Argos must never
        # send the video to Google behind the user's back.
        local_engines = ('qwen', 'nllb', 'argos')
        if self._preference in local_engines:
            order = [self._preference] + [key for key in local_engines if key != self._preference]
        else:
            order = ([self._preference] if self._preference != 'auto' else []) + ['qwen', 'argos', 'google']
            # Choosing a paid engine means "use this endpoint"; when it fails the
            # user's own configured endpoint is the fallback they expect, before
            # the free/local engines take over.
            if (
                self._preference in (*ONLINE_TRANSLATION_ENGINES, *BROWSER_TRANSLATION_ENGINES)
                and self._preference != 'custom'
                and self._custom is not None
            ):
                order.insert(1, 'custom')
        available = {
            'qwen': self._qwen,
            'nllb': self._nllb,
            'argos': self._offline,
            'google': self._online,
            'gemini': self._gemini,
            'openai': self._openai,
            'codecraft': self._codecraft,
            'custom': self._custom,
            '9router': self._nine_router,
            'gemini_web2api': self._gemini_web2api,
            'gemini_web': self._gemini_web,
        }
        chain: list[tuple[str, TranslationProvider]] = []
        for key in order:
            provider = available.get(key)
            if provider is not None and all(provider is not seen for _, seen in chain):
                chain.append((key, provider))
        return chain

    def first_engine(self) -> str | None:
        """Key of the first engine tried ('qwen', 'nllb', 'argos', 'google', 'gemini', 'openai', 'codecraft', 'custom')."""
        chain = self._chain()
        return chain[0][0] if chain else None

    def max_parallel_lines(self) -> int:
        """How many lines may translate at once.

        Only a paid keyed engine goes wider than one line. Google's free endpoint
        throttles parallel callers (parallel requests are what earns a 429), and
        local engines run one generation at a time, so they stay serial — Auto
        included, whatever its first engine happens to be. A custom endpoint on
        this machine/LAN stays serial too: four workers would fight the UI.
        """
        first = self.first_engine()
        if first in BROWSER_TRANSLATION_ENGINES:
            return 1
        if first == 'custom':
            from . import custom_api

            return 1 if custom_api.is_local() else 4
        if first in ('9router', 'gemini_web2api'):
            return 2
        return 4 if first in ONLINE_TRANSLATION_ENGINES else 1

    def check_preferred_engine(self, target_language: str, source_language: str = 'en') -> None:
        """Raise before any translation if the engine the user chose cannot handle the language.

        Only an explicit choice is checked. 'auto' keeps its fallback chain, and
        Google is never checked here because it is the online last resort.
        """
        if self._preference == 'auto' or self._preference == 'google':
            return
        if self._preference in (*ONLINE_TRANSLATION_ENGINES, *BROWSER_TRANSLATION_ENGINES):
            online = {
                'gemini_web': (self._gemini_web, 'Gemini web'),
                'gemini': (self._gemini, 'Gemini'),
                'openai': (self._openai, 'OpenAI'),
                'codecraft': (self._codecraft, 'CodeCraft'),
                'custom': (self._custom, 'Custom API'),
                '9router': (self._nine_router, '9Router AI Gateway'),
                'gemini_web2api': (self._gemini_web2api, 'Gemini Web2API Bridge'),
            }
            provider, label = online[self._preference]
            if provider is None:
                if self._preference == '9router':
                    raise RuntimeError(
                        '9Router AI Gateway is not running on port 20128. '
                        'Start it in AI Models -> Core AI Gateway, or choose another engine.'
                    )
                if self._preference == 'gemini_web2api':
                    raise RuntimeError(
                        'Gemini Web2API Bridge is not running on port 8007. '
                        'Start it in AI Models -> Core AI Gateway, or choose another engine.'
                    )
                if self._preference == 'gemini_web':
                    raise RuntimeError(
                        'Gemini web needs a selected Chrome profile. Pick one in Chrome Profiles, '
                        'sign in once, then choose this engine again.'
                    )
                if self._preference == 'custom':
                    raise RuntimeError(
                        'Custom API is not configured. Set its base URL and model in '
                        'API Settings, or choose another engine.'
                    )
                raise RuntimeError(
                    f'{label} API key is not configured. Add it in API Settings or choose another engine.'
                )
            return
        if self._preference == 'argos':
            if self._offline is None:
                raise RuntimeError('Argos Translate is not installed. Choose another translation engine.')
            if not ArgosTranslationProvider.supports_pair(source_language, target_language):
                raise RuntimeError(
                    f'Argos Translate has no {source_language} -> {target_language} language package, '
                    'so it cannot translate this project. Choose Google Translate or another engine.'
                )
        if self._preference == 'qwen':
            from . import qwen_local

            if not qwen_local.is_installed():
                raise RuntimeError(
                    'Qwen3 4B is not downloaded. Install it in AI Models or choose another engine.'
                )
            problem = qwen_local.runtime_problem()
            if problem:
                raise RuntimeError(
                    f'Qwen3 4B cannot start on this machine: {problem}. '
                    'Reinstall the CPU llama.cpp build (or install the NVIDIA CUDA '
                    'runtime), or choose another engine. Nothing was translated, so '
                    'no online requests were made.'
                )
            if self._qwen is None:
                raise RuntimeError('Qwen3 4B could not be initialised. Choose another engine.')
        if self._preference == 'nllb':
            if self._nllb is None:
                raise RuntimeError('NLLB-200 is not downloaded. Install it in AI Models or choose another engine.')
            from . import nllb_local

            for language in (source_language, target_language):
                try:
                    nllb_local.nllb_code(language)
                except ValueError as error:
                    raise RuntimeError(f'{error}. Choose Google Translate or another engine.') from error

    @contextmanager
    def session_context(self):
        """Open a run-scoped persistent session when the primary engine uses one (e.g. Chrome web chat)."""
        first = self.first_engine()
        if first == 'gemini_web' and self._gemini_web is not None and hasattr(self._gemini_web, 'session_context'):
            with self._gemini_web.session_context():
                yield
            return
        yield

    def supports_batch(self) -> bool:
        """True when the engine that would run can translate a whole group at once."""
        for key, provider in self._chain():
            if _engine_parked(key):
                continue
            return bool(getattr(provider, 'supports_batch', lambda: False)())
        return False

    def translate_batch(
        self,
        lines: list[str],
        context: list[str] | None = None,
        glossary: str = '',
        *,
        source_language: str = 'auto',
        target_language: str = 'Khmer',
        tone: str = 'natural and consistent',
        usage: dict[str, int] | None = None,
        meta: dict[str, Any] | None = None,
        gender_hints: list[str] | None = None,
    ) -> list[str | None]:
        """Batch translation through the chain, skipping parked engines.

        Each engine gets the whole batch; an engine that raises (quota, network)
        parks itself when the message looks like rate limiting and the next one
        retries the same lines. A batch where every line came back empty counts
        as a failure so the fallback engine still gets its turn.
        """
        modes = {
            'qwen': 'qwen', 'nllb': 'nllb', 'argos': 'offline', 'google': 'online',
            'gemini': 'gemini', 'openai': 'openai', 'codecraft': 'codecraft',
            'custom': 'custom', 'gemini_web': 'gemini_web',
            '9router': '9router', 'gemini_web2api': 'gemini_web2api',
        }
        last_error: Exception | None = None
        for key, provider in self._chain():
            if _engine_parked(key):
                continue
            if not getattr(provider, 'supports_batch', lambda: False)():
                continue
            try:
                call_kwargs: dict[str, Any] = {
                    'context': context, 'glossary': glossary,
                    'source_language': source_language, 'target_language': target_language,
                    'tone': tone, 'usage': usage, 'meta': meta,
                }
                if gender_hints is not None and accepts_keyword_argument(
                    provider.translate_batch, 'gender_hints',
                ):
                    call_kwargs['gender_hints'] = gender_hints
                result = provider.translate_batch(lines, **call_kwargs)
            except Exception as error:
                if key in BROWSER_TRANSLATION_ENGINES and self._preference == key:
                    # The user picked this engine on purpose: a locked or signed-out
                    # browser must say so, not quietly translate with another engine.
                    raise
                logger.info('%s batch translation failed (%s), trying the next provider.', key, error)
                if _looks_rate_limited(error):
                    _park_engine(key)
                last_error = error
                continue
            self._mode = modes[key]
            if any(item is not None for item in result):
                return result
            last_error = RuntimeError(f'{key} returned no usable translations')
        if last_error is not None:
            raise last_error
        raise RuntimeError('No translation provider is available for batches')

    def translate(self, text: str, target_language: str, source_language: str = 'en',
                  gender_hint: str | None = None) -> str:
        modes = {
            'qwen': 'qwen', 'nllb': 'nllb', 'argos': 'offline', 'google': 'online',
            'gemini': 'gemini', 'openai': 'openai', 'codecraft': 'codecraft',
            'custom': 'custom', 'gemini_web': 'gemini_web',
            '9router': '9router', 'gemini_web2api': 'gemini_web2api',
        }
        last_error: Exception | None = None
        for key, provider in self._chain():
            try:
                if gender_hint is not None and accepts_keyword_argument(
                    provider.translate, 'gender_hint',
                ):
                    result = provider.translate(
                        text, target_language, source_language,
                        gender_hint=gender_hint,
                    )
                else:
                    result = provider.translate(text, target_language, source_language)
                self._mode = modes[key]
                return result
            except Exception as error:
                if key in BROWSER_TRANSLATION_ENGINES and self._preference == key:
                    raise
                logger.info('%s translation failed (%s), trying the next provider.', key, error)
                last_error = error
        if last_error is not None:
            raise last_error
        raise RuntimeError('No translation provider is available')


_MPEG1_KBPS: dict[int, tuple[int, ...]] = {
    3: (0, 32, 64, 96, 128, 160, 192, 224, 256, 288, 320, 352, 384, 416, 448),
    2: (0, 32, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320, 384),
    1: (0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320),
}
_MPEG2_KBPS: dict[int, tuple[int, ...]] = {
    3: (0, 32, 48, 56, 64, 80, 96, 112, 128, 144, 160, 176, 192, 224, 256),
    2: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
    1: (0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160),
}
_MPEG1_RATES = (44100, 48000, 32000)
_MPEG2_RATES = (22050, 24000, 16000)
_MPEG25_RATES = (11025, 12000, 8000)


def _mp3_frame_length(header: bytes) -> int | None:
    """Byte length of the MPEG audio frame whose 4-byte header is `header`.

    None when the bytes are not a usable frame header (reserved version/layer,
    free or invalid bitrate, invalid sample rate).
    """
    if len(header) < 4:
        return None
    version = (header[1] >> 3) & 0x03  # 3=MPEG1, 2=MPEG2, 0=MPEG2.5, 1=reserved
    layer = (header[1] >> 1) & 0x03  # 3=Layer I, 2=Layer II, 1=Layer III, 0=reserved
    if version == 1 or layer == 0:
        return None
    bitrate_index = (header[2] >> 4) & 0x0F
    rate_index = (header[2] >> 2) & 0x03
    padding = (header[2] >> 1) & 0x01
    if bitrate_index in (0, 15) or rate_index == 3:
        return None
    mpeg1 = version == 3
    table = _MPEG1_KBPS if mpeg1 else _MPEG2_KBPS
    bitrate = table[layer][bitrate_index] * 1000
    if mpeg1:
        sample_rate = _MPEG1_RATES[rate_index]
    elif version == 2:
        sample_rate = _MPEG2_RATES[rate_index]
    else:
        sample_rate = _MPEG25_RATES[rate_index]
    if layer == 3:  # Layer I: 4-byte slots
        return (12 * bitrate // sample_rate + padding) * 4
    if layer == 1 and not mpeg1:  # Layer III, MPEG2/2.5 halves the samples
        return 72 * bitrate // sample_rate + padding
    return 144 * bitrate // sample_rate + padding


def _frames_without_ffprobe(target: Path) -> bool | None:
    """Decoder-free frame check: False only when the container provably has none.

    Returns None when the format is not recognized, so callers keep the
    permissive "accept a non-empty file" behavior for anything unverifiable.
    """
    try:
        data = target.read_bytes()
    except OSError:
        return False
    if not data:
        return False

    if data[:4] in (b'RIFF', b'RIFX', b'RF64'):
        try:
            with wave.open(str(target), 'rb') as handle:
                return handle.getnframes() > 0
        except (wave.Error, EOFError, OSError):
            return None

    start = 0
    is_mp3 = False
    if data[:3] == b'ID3' and len(data) >= 10:
        is_mp3 = True
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) \
            | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        start = 10 + size + (10 if data[5] & 0x10 else 0)  # optional footer
    elif len(data) >= 2 and data[0] == 0xFF and (data[1] & 0xE0) == 0xE0:
        is_mp3 = True
    if not is_mp3:
        return None

    for index in range(start, len(data) - 3):
        if data[index] != 0xFF or (data[index + 1] & 0xE0) != 0xE0:
            continue
        length = _mp3_frame_length(data[index:index + 4])
        # A frame only counts when it actually fits: the header-only clip has a
        # valid sync word but stops before its first frame ends.
        if length and index + length <= len(data):
            return True
    return False


def _audio_has_sound(path: str | Path) -> bool:
    """True only when the file really contains audio frames.

    Used to reject a header-only clip (a few hundred bytes, no audio frames) that a
    TTS engine can produce without raising — for example a Windows voice asked for a
    language it cannot speak. ffprobe is authoritative when present; without it a
    decoder-free frame check still rejects a header-only MP3 or an empty WAV, and
    anything unrecognizable is accepted rather than blocking the dub.
    """
    target = Path(path)
    try:
        if not target.is_file() or target.stat().st_size == 0:
            return False
    except OSError:
        return False
    try:
        import shutil

        ffprobe = shutil.which('ffprobe')
        if not ffprobe:
            from .main import find_media_tool

            ffprobe = find_media_tool('ffprobe')
    except Exception:
        ffprobe = None
    if not ffprobe:
        # Without ffprobe the file used to be accepted unconditionally, which is
        # how a 226-byte header-only MP3 reached the exported dub.
        measured = _frames_without_ffprobe(target)
        return True if measured is None else measured
    try:
        result = subprocess.run(
            [ffprobe, '-v', 'quiet', '-show_entries', 'format=duration', '-of', 'csv=p=0', str(target)],
            capture_output=True, text=True, check=True,
        )
        return float(result.stdout.strip() or '0') > 0.0
    except (subprocess.CalledProcessError, ValueError, OSError):
        return False


class VoiceCatalog(str, Enum):
    """Strictly whitelisted Edge TTS neural voices for Dual Voice locking."""

    KM_MALE = 'km-KH-PisethNeural'
    KM_FEMALE = 'km-KH-SreymomNeural'
    EN_MALE = 'en-US-AndrewNeural'
    EN_FEMALE = 'en-US-AvaNeural'

    def __str__(self) -> str:
        return self.value


@dataclass(frozen=True)
class StrictVoiceLock:
    """Immutable per-segment voice assignment.

    Once bound to a subtitle segment before synthesis starts, no retry loop,
    UI state update, character override, or async worker can mutate or swap it.
    """

    role: str
    voice_id: str

    def __post_init__(self) -> None:
        role_norm = str(self.role or '').strip().lower()
        if role_norm not in ('male', 'female', 'single'):
            raise ValueError(f'Invalid StrictVoiceLock role: {self.role!r}')
        raw_vid = self.voice_id.value if isinstance(self.voice_id, Enum) else self.voice_id
        vid = str(raw_vid or '').strip()
        if not vid:
            raise ValueError('StrictVoiceLock.voice_id must not be empty')
        object.__setattr__(self, 'role', role_norm)
        object.__setattr__(self, 'voice_id', vid)


def is_khmer_edge_voice(voice: str, language: str = '') -> bool:
    """True when `voice` or `language` targets Microsoft Edge's Khmer voices."""
    raw = str(voice or '').strip().lower()
    if raw.startswith('km-kh-') or '(km-kh,' in raw:
        return True
    return _resolve_lang_code(language) == 'km' if language else False


def resolve_voice_lock(role_or_voice: str, language: str, *, mode: str = 'dual') -> StrictVoiceLock:
    """Build an immutable StrictVoiceLock for a segment before Edge synthesis.

    In Dual Voice mode (`mode='dual'`):
      - Khmer male/female map strictly to VoiceCatalog.KM_MALE / VoiceCatalog.KM_FEMALE
      - English male/female map strictly to VoiceCatalog.EN_MALE / VoiceCatalog.EN_FEMALE
      - Other languages map through EDGE_LANGUAGE_VOICES
      - Unknown roles raise ValueError instead of silently collapsing to one voice.

    In Single Voice mode (`mode='single'`):
      - Resolves the chosen label or neural ID and locks role='single'.
    """
    raw = str(role_or_voice or '').strip()
    low = raw.lower()
    lang_code = _resolve_lang_code(language)

    # Explicit catalog neural IDs always preserve their exact voice_id.
    if raw == VoiceCatalog.KM_MALE.value:
        return StrictVoiceLock(role='single' if mode == 'single' else 'male', voice_id=VoiceCatalog.KM_MALE.value)
    if raw == VoiceCatalog.KM_FEMALE.value:
        return StrictVoiceLock(role='single' if mode == 'single' else 'female', voice_id=VoiceCatalog.KM_FEMALE.value)
    if raw == VoiceCatalog.EN_MALE.value:
        return StrictVoiceLock(role='single' if mode == 'single' else 'male', voice_id=VoiceCatalog.EN_MALE.value)
    if raw == VoiceCatalog.EN_FEMALE.value:
        return StrictVoiceLock(role='single' if mode == 'single' else 'female', voice_id=VoiceCatalog.EN_FEMALE.value)

    if mode == 'dual':
        if low in ('male', 'male voice a'):
            if lang_code == 'km':
                return StrictVoiceLock(role='male', voice_id=VoiceCatalog.KM_MALE.value)
            if lang_code == 'en':
                return StrictVoiceLock(role='male', voice_id=VoiceCatalog.EN_MALE.value)
            neural = EDGE_LANGUAGE_VOICES.get((language, 'Male Voice A'))
            if neural:
                return StrictVoiceLock(role='male', voice_id=neural)
        elif low in ('female', 'female voice b'):
            if lang_code == 'km':
                return StrictVoiceLock(role='female', voice_id=VoiceCatalog.KM_FEMALE.value)
            if lang_code == 'en':
                return StrictVoiceLock(role='female', voice_id=VoiceCatalog.EN_FEMALE.value)
            neural = EDGE_LANGUAGE_VOICES.get((language, 'Female Voice B'))
            if neural:
                return StrictVoiceLock(role='female', voice_id=neural)
        elif _NEURAL_ID_RE.match(raw):
            role = 'female' if raw == EDGE_LANGUAGE_VOICES.get((language, 'Female Voice B')) else 'male'
            return StrictVoiceLock(role=role, voice_id=raw)
        raise ValueError(
            f'Cannot resolve dual-voice StrictVoiceLock for role/voice={role_or_voice!r} in language={language!r}'
        )

    # Single Voice mode: lock every segment to the single resolved neural voice.
    if _NEURAL_ID_RE.match(raw):
        return StrictVoiceLock(role='single', voice_id=raw)
    if lang_code == 'km':
        if low in ('female', 'female voice b'):
            return StrictVoiceLock(role='single', voice_id=VoiceCatalog.KM_FEMALE.value)
        return StrictVoiceLock(role='single', voice_id=VoiceCatalog.KM_MALE.value)
    neural = EdgeTTSProvider._select_voice(raw, language)
    return StrictVoiceLock(role='single', voice_id=neural)


# (language, UI label) -> Edge neural voice id. The labels are what the
# Characters UI and default voice options use; the ids are what edge-tts
# speaks with. Used by EdgeTTSProvider and by gender-based voice assignment.
EDGE_LANGUAGE_VOICES: dict[tuple[str, str], str] = {
    ('Khmer', 'Male Voice A'): 'km-KH-PisethNeural',
    ('Khmer', 'Female Voice B'): 'km-KH-SreymomNeural',
    ('French', 'Male Voice A'): 'fr-FR-HenriNeural',
    ('French', 'Female Voice B'): 'fr-FR-DeniseNeural',
    ('English', 'Male Voice A'): 'en-US-GuyNeural',
    ('English', 'Female Voice B'): 'en-US-JennyNeural',
    ('English', 'Narrator Voice'): 'en-US-ChristopherNeural',
    ('Spanish', 'Male Voice A'): 'es-ES-AlvaroNeural',
    ('Spanish', 'Female Voice B'): 'es-ES-ElviraNeural',
    ('Chinese', 'Male Voice A'): 'zh-CN-YunxiNeural',
    ('Chinese', 'Female Voice B'): 'zh-CN-XiaoxiaoNeural',
    ('Japanese', 'Male Voice A'): 'ja-JP-KeitaNeural',
    ('Japanese', 'Female Voice B'): 'ja-JP-NanamiNeural',
    ('Korean', 'Male Voice A'): 'ko-KR-InJoonNeural',
    ('Korean', 'Female Voice B'): 'ko-KR-SunHiNeural',
    ('Thai', 'Male Voice A'): 'th-TH-NiwatNeural',
    ('Thai', 'Female Voice B'): 'th-TH-PremwadeeNeural',
    ('Vietnamese', 'Male Voice A'): 'vi-VN-NamMinhNeural',
    ('Vietnamese', 'Female Voice B'): 'vi-VN-HoaiMyNeural',
    ('German', 'Male Voice A'): 'de-DE-ConradNeural',
    ('German', 'Female Voice B'): 'de-DE-KatjaNeural',
    ('Portuguese', 'Male Voice A'): 'pt-BR-AntonioNeural',
    ('Portuguese', 'Female Voice B'): 'pt-BR-FranciscaNeural',
    ('Russian', 'Male Voice A'): 'ru-RU-DmitryNeural',
    ('Russian', 'Female Voice B'): 'ru-RU-SvetlanaNeural',
    ('Arabic', 'Male Voice A'): 'ar-SA-HamedNeural',
    ('Arabic', 'Female Voice B'): 'ar-SA-ZariyahNeural',
    ('Hindi', 'Male Voice A'): 'hi-IN-MadhurNeural',
    ('Hindi', 'Female Voice B'): 'hi-IN-SwaraNeural',
    ('Indonesian', 'Male Voice A'): 'id-ID-ArdiNeural',
    ('Indonesian', 'Female Voice B'): 'id-ID-GadisNeural',
}

_NEURAL_ID_RE = re.compile(r'^[a-z]{2}-[A-Z]{2}-\w+Neural$')


# ---------------------------------------------------------------------------
# Edge TTS request handling: timeout, retries, shared cooldown
# ---------------------------------------------------------------------------

# One stalled WebSocket must never hang a two-hour dub. This bounds a single try.
EDGE_REQUEST_TIMEOUT = 20.0
EDGE_BATCH_TIMEOUT = 90.0
# A rate limit or a dropped connection is retried this many times, waiting
# 2 s, 4 s, 8 s, 16 s in between (30 s in all) before the line is given up on.
EDGE_TRANSIENT_RETRIES = 4
EDGE_TRANSIENT_BACKOFF = (2.0, 4.0, 8.0, 16.0)
# Workers do not leave at the same instant: each request waits a random moment
# inside this range first, so parallel workers do not hit the service in lockstep.
EDGE_REQUEST_JITTER = (0.05, 0.18)
# Microsoft reports word timings in 100-nanosecond ticks.
_TICKS_PER_SECOND = 10_000_000


class _SharedCooldown:
    """A pause every Edge request waits out together.

    When Microsoft starts refusing requests, one worker noticing is enough: it
    pushes the deadline out, and every other worker (each on whatever event loop
    it runs) waits for the same moment instead of knocking on the same closed
    door three times as fast.
    """

    def __init__(self) -> None:
        self._until = 0.0
        self._lock = threading.Lock()

    def remaining(self) -> float:
        with self._lock:
            return max(0.0, self._until - time.monotonic())

    def extend(self, seconds: float) -> float:
        """Hold every request for at least `seconds` from now. Returns the wait that leaves."""
        with self._lock:
            self._until = max(self._until, time.monotonic() + seconds)
            return max(0.0, self._until - time.monotonic())

    def reset(self) -> None:
        with self._lock:
            self._until = 0.0

    async def wait(self) -> None:
        # Re-read the deadline after every sleep: another worker may have made it longer.
        while (remaining := self.remaining()) > 0:
            await asyncio.sleep(remaining)


edge_cooldown = _SharedCooldown()


class _EdgeProxyPool:
    """Optional round-robin proxy pool read from EDGE_TTS_PROXIES.

    Accepts comma- or whitespace-separated proxy URLs (e.g.
    ``http://host1:8080,http://host2:8080``). When unset or empty, requests
    go straight out as before with no ``proxy`` argument. Tracks per-proxy
    cooldowns so one rate-limited IP does not stall healthy proxies.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._index = 0
        self._raw = ''
        self._proxies: list[str] = []
        self._cooldowns: dict[str, float] = {}

    def _refresh(self) -> list[str]:
        raw = os.environ.get('EDGE_TTS_PROXIES', '')
        if raw != self._raw:
            self._raw = raw
            self._proxies = [
                entry.strip()
                for entry in re.split(r'[,\s]+', raw)
                if entry.strip()
            ]
            self._index = 0
            self._cooldowns.clear()
        return self._proxies

    def count(self) -> int:
        with self._lock:
            return len(self._refresh())

    def next(self) -> str | None:
        with self._lock:
            proxies = self._refresh()
            if not proxies:
                return None
            now = time.monotonic()
            total = len(proxies)
            for offset in range(total):
                idx = (self._index + offset) % total
                candidate = proxies[idx]
                if now >= self._cooldowns.get(candidate, 0.0):
                    self._index = (idx + 1) % total
                    return candidate
            # Every proxy is cooling down; pick the one whose cooldown expires soonest.
            soonest_idx = min(range(total), key=lambda i: self._cooldowns.get(proxies[i], 0.0))
            self._index = (soonest_idx + 1) % total
            return proxies[soonest_idx]

    def mark_cooldown(self, proxy: str, seconds: float) -> float:
        with self._lock:
            deadline = max(self._cooldowns.get(proxy, 0.0), time.monotonic() + seconds)
            self._cooldowns[proxy] = deadline
            return max(0.0, deadline - time.monotonic())

    def remaining_for(self, proxy: str) -> float:
        with self._lock:
            return max(0.0, self._cooldowns.get(proxy, 0.0) - time.monotonic())

    def all_cooling(self) -> bool:
        with self._lock:
            proxies = self._refresh()
            if not proxies:
                return False
            now = time.monotonic()
            return all(self._cooldowns.get(p, 0.0) > now for p in proxies)

    async def wait_for(self, proxy: str) -> None:
        while (remaining := self.remaining_for(proxy)) > 0:
            await asyncio.sleep(remaining)

    def reset(self) -> None:
        with self._lock:
            self._index = 0
            self._raw = ''
            self._proxies = []
            self._cooldowns.clear()


edge_proxies = _EdgeProxyPool()

# ---------------------------------------------------------------------------
# Direct persistent multi-turn Edge WebSocket client
# ---------------------------------------------------------------------------

_EDGE_TRUSTED_CLIENT_TOKEN = '6A5AA1D4EAFF4E9FB37E23D68491D6F4'
_EDGE_WSS_URL = (
    'wss://speech.platform.bing.com/consumer/speech/synthesize/readaloud/edge/v1'
    f'?TrustedClientToken={_EDGE_TRUSTED_CLIENT_TOKEN}'
)
_EDGE_WIN_EPOCH = 11644473600
_EDGE_WSS_FALLBACK_GEC_VERSION = '1-130.0.2849.68'
_EDGE_WSS_DEFAULT_HEADERS = {
    'Pragma': 'no-cache',
    'Cache-Control': 'no-cache',
    'Origin': 'chrome-extension://jdiccldimpdaibmpdkjnbmckianbfold',
    'User-Agent': (
        'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 '
        '(KHTML, like Gecko) Chrome/143.0.0.0 Safari/537.36 Edg/143.0.0.0'
    ),
    'Accept-Encoding': 'gzip, deflate, br',
    'Accept-Language': 'en-US,en;q=0.9',
}
_EDGE_WSS_BACKOFF = (1.0, 2.0, 4.0)
_EDGE_WSS_MAX_RETRIES = 3
_EDGE_SHORT_VOICE_RE = re.compile(r'^([a-z]{2,3})-([A-Z]{2,4})-(.+)$')
_XML_CONTROL_RE = re.compile(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]')
_XML_ENTITIES = {'"': '&quot;', "'": '&apos;'}


def escape_xml_for_ssml(text: str) -> str:
    """Strip invalid XML 1.0 control chars and escape &, <, >, ", ' for SSML."""
    cleaned = _XML_CONTROL_RE.sub('', str(text or ''))
    return _saxutils.escape(cleaned, _XML_ENTITIES)


def speed_to_ssml_rate(speed: float, *, min_pct: int = -50, max_pct: int = 100) -> str:
    """Convert speed multiplier to SSML prosody rate: rate = (speed - 1) * 100 (1.1 -> +10%)."""
    pct = max(int(min_pct), min(int(max_pct), round((float(speed) - 1.0) * 100)))
    return f'{pct:+d}%'


class _EdgeWSSClosedError(ConnectionError):
    """Raised when the persistent Edge WebSocket closes while turns are in flight."""

    def __init__(self, message: str, *, close_code: int | None = None) -> None:
        super().__init__(message)
        self.close_code = close_code


class _EdgeBatchShrinkError(RuntimeError):
    """Raised after repeated 1006 closes on a large batch so synthesize_lines halves it."""


class NoAudioReceived(RuntimeError):
    """Raised when Edge finishes a turn (turn.end) without sending any audio frames."""


def _using_mock_edge_tts() -> bool:
    """True when a test has injected an in-memory stand-in for `edge_tts`."""
    mod = sys.modules.get('edge_tts')
    return mod is not None and getattr(mod, '__file__', None) is None


def _edge_timestamp() -> str:
    return time.strftime('%a %b %d %Y %H:%M:%S GMT+0000 (Coordinated Universal Time)', time.gmtime())


def edge_fast_enabled() -> bool:
    """True when Edge TTS should use the parallel fast engine (default)."""
    raw = os.environ.get('DUBVIBE_EDGE_FAST', '1').strip().lower()
    return raw not in ('0', 'false', 'off', 'no', 'legacy', 'slow')


def _generate_sec_ms_gec() -> tuple[str, str]:
    """Generate a fresh (Sec-MS-GEC, Sec-MS-GEC-Version) pair for a new WSS handshake.

    Uses edge_tts's v2 CS64+SHA256 generator when the real package is available
    (required by Microsoft's current read-aloud backend), falling back to the
    v1 FILETIME + TrustedClientToken + SHA-256 token otherwise.
    """
    if not _using_mock_edge_tts():
        try:
            from edge_tts.constants import SEC_MS_GEC_VERSION
            from edge_tts.drm import DRM

            return DRM.generate_sec_ms_gec(), SEC_MS_GEC_VERSION
        except Exception:  # noqa: BLE001 - fall back to pure-stdlib v1 token
            pass
    ticks = int(time.time()) + _EDGE_WIN_EPOCH
    ticks -= ticks % 300
    ticks *= 10_000_000
    digest = hashlib.sha256(f'{ticks}{_EDGE_TRUSTED_CLIENT_TOKEN}'.encode('ascii')).hexdigest().upper()
    return digest, _EDGE_WSS_FALLBACK_GEC_VERSION


def _format_edge_voice(voice: str) -> str:
    if voice.startswith('Microsoft Server Speech'):
        return voice
    match = _EDGE_SHORT_VOICE_RE.match(voice)
    if match:
        lang, region, name = match.groups()
        return f'Microsoft Server Speech Text to Speech Voice ({lang}-{region}, {name})'
    return voice


def _build_edge_ssml(text: str, voice: str, *, rate: str = '+0%', pitch: str = '+0Hz', volume: str = '+0%') -> str:
    escaped = escape_xml_for_ssml(text)
    full_voice = _format_edge_voice(voice)
    if is_khmer_edge_voice(full_voice):
        # Non-default SSML prosody causes Edge TTS to return 0-byte audio on Khmer voices.
        rate, pitch, volume = '+0%', '+0Hz', '+0%'
    return (
        "<speak version='1.0' xmlns='http://www.w3.org/2001/10/synthesis' xml:lang='en-US'>"
        f"<voice name='{full_voice}'>"
        f"<prosody pitch='{pitch}' rate='{rate}' volume='{volume}'>"
        f'{escaped}'
        '</prosody>'
        '</voice>'
        '</speak>'
    )


def _parse_edge_headers(raw: str) -> dict[str, str]:
    headers: dict[str, str] = {}
    for line in raw.split('\r\n'):
        if ':' in line:
            key, val = line.split(':', 1)
            headers[key.strip().lower()] = val.strip()
    return headers


class _PendingEdgeTurn:
    __slots__ = ('future', 'audio', 'sentence_events', 'word_events')

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.future: asyncio.Future[
            tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]
        ] = loop.create_future()
        self.audio = bytearray()
        self.sentence_events: list[tuple[int, int, str]] = []
        self.word_events: list[tuple[int, int, str]] = []


class _PersistentEdgeWSSClient:
    """Persistent multi-turn WebSocket client for Microsoft Edge read-aloud TTS.

    Opens one WebSocket per (event loop, proxy), sends `speech.config` once on
    connect, and multiplexes concurrent `X-RequestId` SSML turns over the same
    socket until the server closes it. If the socket drops mid-batch, it
    reconnects with a fresh Sec-MS-GEC token and resends only unfinished turns.
    """

    def __init__(self, proxy: str | None = None, *, word_boundary: bool = False) -> None:
        self.proxy = proxy
        self.word_boundary = word_boundary
        self._session: Any = None
        self._ws: Any = None
        self._reader_task: asyncio.Task[None] | None = None
        self._connect_lock: asyncio.Lock | None = None
        self._turn_lock: asyncio.Lock | None = None
        self._pending: dict[str, _PendingEdgeTurn] = {}

    def _lock(self) -> asyncio.Lock:
        if self._connect_lock is None:
            self._connect_lock = asyncio.Lock()
        return self._connect_lock

    def _serialize_lock(self) -> asyncio.Lock:
        if self._turn_lock is None:
            self._turn_lock = asyncio.Lock()
        return self._turn_lock

    def _is_connected(self) -> bool:
        return (
            self._ws is not None
            and not getattr(self._ws, 'closed', True)
            and self._reader_task is not None
            and not self._reader_task.done()
        )

    async def _ensure_connected(self) -> Any:
        if self._is_connected():
            return self._ws
        async with self._lock():
            if self._is_connected():
                return self._ws
            import aiohttp

            if self._session is None or self._session.closed:
                connector: Any = None
                if self.proxy and self.proxy.lower().startswith(('socks5://', 'socks4://')):
                    try:
                        from aiohttp_socks import ProxyConnector  # type: ignore[import-not-found]
                        connector = ProxyConnector.from_url(self.proxy)
                    except ImportError:
                        connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300, keepalive_timeout=60)
                else:
                    connector = aiohttp.TCPConnector(limit=0, ttl_dns_cache=300, keepalive_timeout=60)
                self._session = aiohttp.ClientSession(connector=connector)

            gec, gec_ver = _generate_sec_ms_gec()
            conn_id = uuid.uuid4().hex
            url = (
                f'{_EDGE_WSS_URL}&ConnectionId={conn_id}'
                f'&Sec-MS-GEC={gec}&Sec-MS-GEC-Version={gec_ver}'
            )
            headers = dict(_EDGE_WSS_DEFAULT_HEADERS)
            headers['Cookie'] = f'muid={secrets.token_hex(16).upper()};'
            ws_proxy = None if (self.proxy and self.proxy.lower().startswith(('socks5://', 'socks4://'))) else self.proxy

            try:
                ws = await self._session.ws_connect(url, headers=headers, proxy=ws_proxy, heartbeat=30.0)
            except Exception as err:
                # HTTP 403 on Edge WSS is often caused by local clock skew against
                # Microsoft's Date header; adjust DRM clock skew so the next attempt heals
                # without penalizing the egress.
                if getattr(err, 'status', None) == 403 and not _using_mock_edge_tts():
                    try:
                        from edge_tts.drm import DRM

                        DRM.handle_client_response_error(err)
                        setattr(err, '_clock_skew_healed', True)
                        logger.warning(
                            '[edge_tts] HTTP 403 clock-skew adjusted (skew=%.1fs); will retry without penalizing egress.',
                            DRM.clock_skew_seconds,
                        )
                    except Exception:  # noqa: BLE001
                        pass
                raise
            wb_flag = 'true' if self.word_boundary else 'false'
            speech_config = (
                f'X-Timestamp:{_edge_timestamp()}\r\n'
                'Content-Type:application/json; charset=utf-8\r\n'
                'Path:speech.config\r\n\r\n'
                '{"context":{"synthesis":{"audio":{"metadataoptions":'
                f'{{"sentenceBoundaryEnabled":"true","wordBoundaryEnabled":"{wb_flag}"}},'
                '"outputFormat":"audio-24khz-48kbitrate-mono-mp3"}}}}\r\n'
            )
            await ws.send_str(speech_config)
            self._ws = ws
            self._reader_task = asyncio.create_task(self._reader_loop(ws))
            return ws

    async def _reader_loop(self, ws: Any) -> None:
        import aiohttp

        close_error: Exception = _EdgeWSSClosedError('Edge WebSocket closed before turn.end', close_code=1006)
        try:
            async for msg in ws:
                if msg.type == aiohttp.WSMsgType.BINARY:
                    data = msg.data
                    if len(data) < 2:
                        continue
                    header_len = int.from_bytes(data[:2], 'big')
                    if 2 + header_len > len(data):
                        continue
                    headers = _parse_edge_headers(data[2:2 + header_len].decode('utf-8', 'ignore'))
                    req_id = headers.get('x-requestid')
                    if not req_id:
                        continue
                    turn = self._pending.get(req_id)
                    if turn is not None:
                        turn.audio.extend(data[2 + header_len:])
                elif msg.type == aiohttp.WSMsgType.TEXT:
                    raw = msg.data
                    header_part, _, body = raw.partition('\r\n\r\n')
                    headers = _parse_edge_headers(header_part)
                    req_id = headers.get('x-requestid')
                    path = headers.get('path', '').lower()
                    if not req_id:
                        continue
                    if path == 'audio.metadata':
                        turn = self._pending.get(req_id)
                        if turn is not None and body:
                            try:
                                payload = json.loads(body)
                                for item in payload.get('Metadata') or ():
                                    mtype = item.get('Type')
                                    if mtype in ('SentenceBoundary', 'WordBoundary'):
                                        mdata = item.get('Data') or {}
                                        text_obj = mdata.get('text') or {}
                                        entry = (
                                            int(mdata.get('Offset', 0)),
                                            int(mdata.get('Duration', 0)),
                                            str(text_obj.get('Text', '')),
                                        )
                                        if mtype == 'SentenceBoundary':
                                            turn.sentence_events.append(entry)
                                        else:
                                            turn.word_events.append(entry)
                            except (ValueError, TypeError, KeyError):
                                pass
                    elif path == 'turn.end':
                        turn = self._pending.pop(req_id, None)
                        if turn is not None and not turn.future.done():
                            turn.future.set_result((
                                bytes(turn.audio),
                                list(turn.sentence_events),
                                list(turn.word_events),
                            ))
                elif msg.type in (aiohttp.WSMsgType.CLOSE, aiohttp.WSMsgType.CLOSING, aiohttp.WSMsgType.CLOSED):
                    code = ws.close_code if ws.close_code is not None else 1006
                    close_error = _EdgeWSSClosedError(f'Edge WebSocket closed (code={code})', close_code=code)
                    break
                elif msg.type == aiohttp.WSMsgType.ERROR:
                    close_error = _EdgeWSSClosedError(f'Edge WebSocket error: {ws.exception()}', close_code=1006)
                    break
        except asyncio.CancelledError:
            raise
        except Exception as err:  # noqa: BLE001
            close_error = _EdgeWSSClosedError(f'Edge WebSocket reader failed: {err}', close_code=1006)
        finally:
            if self._ws is ws:
                self._ws = None
            pending = list(self._pending.values())
            self._pending.clear()
            for turn in pending:
                if not turn.future.done():
                    turn.future.set_exception(close_error)
            try:
                if not ws.closed:
                    await ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def _send_turn_once(
        self, text: str, voice: str, *, rate: str = '+0%', pitch: str = '+0Hz', volume: str = '+0%',
        timeout: float = EDGE_REQUEST_TIMEOUT, ws: Any = None,
    ) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
        if ws is None:
            ws = await self._ensure_connected()
        elif getattr(ws, 'closed', True):
            raise _EdgeWSSClosedError('Edge WebSocket closed before sending turn')
        loop = asyncio.get_running_loop()
        req_id = uuid.uuid4().hex
        turn = _PendingEdgeTurn(loop)
        self._pending[req_id] = turn
        ssml_body = _build_edge_ssml(text, voice, rate=rate, pitch=pitch, volume=volume)
        frame = (
            f'X-RequestId:{req_id}\r\n'
            'Content-Type:application/ssml+xml\r\n'
            f'X-Timestamp:{_edge_timestamp()}Z\r\n'
            'Path:ssml\r\n\r\n'
            f'{ssml_body}'
        )
        try:
            await ws.send_str(frame)
            audio, sent_events, word_events = await asyncio.wait_for(turn.future, timeout=timeout)
        except BaseException:
            self._pending.pop(req_id, None)
            raise
        if not audio:
            raise NoAudioReceived('No audio was received. Please verify that your parameters are correct.')
        return audio, sent_events, word_events

    async def synthesize_turn_with_boundaries(
        self, text: str, voice: str, *, rate: str = '+0%', pitch: str = '+0Hz', volume: str = '+0%',
        timeout: float = EDGE_REQUEST_TIMEOUT,
    ) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
        """Send one SSML turn on the persistent socket, returning (audio, sentence_events, word_events).

        Serialized per socket with NO inner retry loop — drops the socket on failure
        and lets EdgeTTSProvider._request own the single retry + cooldown loop.
        """
        async with self._serialize_lock():
            try:
                return await self._send_turn_once(
                    text, voice, rate=rate, pitch=pitch, volume=volume, timeout=timeout,
                )
            except (NoAudioReceived, asyncio.TimeoutError, TimeoutError):
                raise
            except Exception:
                await self._drop_socket()
                raise

    async def synthesize_turn(
        self, text: str, voice: str, *, rate: str = '+0%', pitch: str = '+0Hz', volume: str = '+0%',
        timeout: float = EDGE_REQUEST_TIMEOUT,
    ) -> tuple[bytes, list[tuple[int, int, str]]]:
        """Send one SSML turn on the persistent socket; reconnect on mid-turn drop (1s, 2s, 4s)."""
        audio, sent_events, word_events = await self.synthesize_turn_with_boundaries(
            text, voice, rate=rate, pitch=pitch, volume=volume, timeout=timeout,
        )
        return audio, (sent_events or word_events)

    async def synthesize_batch(
        self, items: list[tuple[str, str]], *, rate: str = '+0%', pitch: str = '+0Hz', volume: str = '+0%',
        timeout: float = EDGE_BATCH_TIMEOUT,
    ) -> list[tuple[bytes, list[tuple[int, int, str]]]]:
        """Send multiple (text, voice) items concurrently over one persistent socket.

        If the socket closes mid-batch, reconnects with a fresh Sec-MS-GEC and
        resends only the unfinished items (backoff 1s, 2s, 4s, max 3 retries).
        """
        results: list[tuple[bytes, list[tuple[int, int, str]]] | None] = [None] * len(items)
        for attempt in range(_EDGE_WSS_MAX_RETRIES + 1):
            unfinished = [i for i, res in enumerate(results) if res is None]
            if not unfinished:
                break
            try:
                ws = await self._ensure_connected()
                tasks = [
                    asyncio.create_task(self._send_turn_once(
                        items[i][0], items[i][1], rate=rate, pitch=pitch, volume=volume, timeout=timeout, ws=ws,
                    ))
                    for i in unfinished
                ]
                outcomes = await asyncio.gather(*tasks, return_exceptions=True)
                retryable_error: Exception | None = None
                for idx, outcome in zip(unfinished, outcomes):
                    if isinstance(outcome, BaseException):
                        if isinstance(outcome, (NoAudioReceived, asyncio.TimeoutError, TimeoutError)):
                            raise outcome
                        reason = _edge_error_reason(outcome)
                        if reason not in ('rate_limited', 'unreachable'):
                            raise outcome
                        retryable_error = outcome
                    else:
                        audio, sent_events, word_events = outcome
                        results[idx] = (audio, sent_events or word_events)
                if retryable_error is None:
                    break
                await self._drop_socket()
                if attempt >= _EDGE_WSS_MAX_RETRIES:
                    raise retryable_error
                await asyncio.sleep(_EDGE_WSS_BACKOFF[attempt])
            except Exception as err:  # noqa: BLE001
                if isinstance(err, (NoAudioReceived, asyncio.TimeoutError, TimeoutError)):
                    raise
                reason = _edge_error_reason(err)
                if reason not in ('rate_limited', 'unreachable') or attempt >= _EDGE_WSS_MAX_RETRIES:
                    raise
                await self._drop_socket()
                await asyncio.sleep(_EDGE_WSS_BACKOFF[attempt])
        return [res for res in results if res is not None]

    async def _drop_socket(self) -> None:
        ws = self._ws
        task = self._reader_task
        self._ws = None
        self._reader_task = None
        if task is not None and not task.done():
            task.cancel()
        if ws is not None and not getattr(ws, 'closed', True):
            try:
                await ws.close()
            except Exception:  # noqa: BLE001
                pass

    async def close(self) -> None:
        await self._drop_socket()
        if self._session is not None and not self._session.closed:
            try:
                await self._session.close()
            except Exception:  # noqa: BLE001
                pass
        self._session = None


_EDGE_WSS_CLIENTS: weakref.WeakKeyDictionary[
    asyncio.AbstractEventLoop, dict[tuple[str | None, bool], _PersistentEdgeWSSClient]
] = weakref.WeakKeyDictionary()


def _edge_wss_client(proxy: str | None = None, *, word_boundary: bool = False) -> _PersistentEdgeWSSClient:
    """Return the persistent multi-turn WSS client for (running event loop, proxy, word_boundary)."""
    loop = asyncio.get_running_loop()
    per_key = _EDGE_WSS_CLIENTS.get(loop)
    if per_key is None:
        per_key = {}
        _EDGE_WSS_CLIENTS[loop] = per_key
    key = (proxy, bool(word_boundary))
    client = per_key.get(key)
    if client is None:
        client = _PersistentEdgeWSSClient(proxy=proxy, word_boundary=bool(word_boundary))
        per_key[key] = client
    return client


async def _drop_edge_wss_client(proxy: str | None) -> None:
    """Close and remove any persistent WSS client bound to `proxy` on the current loop."""
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        return
    per_key = _EDGE_WSS_CLIENTS.get(loop)
    if not per_key:
        return
    for wb in (False, True):
        client = per_key.pop((proxy, wb), None)
        if client is not None:
            try:
                await client.close()
            except Exception:  # noqa: BLE001
                pass


# One shared aiohttp TCPConnector per running event loop (used when a test mocks edge_tts).
_EDGE_CONNECTORS: weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Any] = weakref.WeakKeyDictionary()
_EDGE_PROXY_JITTER = (0.02, 0.08)


def _edge_connector(communicate_cls: Any) -> Any | None:
    """Return a shared aiohttp.TCPConnector for the current loop if `communicate_cls` accepts it."""
    try:
        params = inspect.signature(communicate_cls.__init__).parameters
    except (TypeError, ValueError):
        return None
    if 'connector' not in params:
        return None
    try:
        import aiohttp
        loop = asyncio.get_running_loop()
    except (ImportError, RuntimeError):
        return None
    connector = _EDGE_CONNECTORS.get(loop)
    if connector is None or getattr(connector, 'closed', True):
        connector = aiohttp.TCPConnector(
            limit=0,
            ttl_dns_cache=300,
            keepalive_timeout=60,
        )
        _EDGE_CONNECTORS[loop] = connector
    return connector

# Failure class names that mean "the service could not be reached or dropped the
# line": aiohttp's connection errors and the edge-tts exceptions for a socket the
# service closed. Matched by name because edge_tts is imported lazily.
_TRANSIENT_ERROR_NAMES = frozenset({
    'ClientConnectorError', 'ClientConnectionError', 'ClientOSError', 'ServerDisconnectedError',
    'ClientPayloadError', 'WebSocketError', 'ConnectionClosedBeforeAudio', 'IncompleteAudio',
})
_HTTP_REFUSAL_IN_MESSAGE = re.compile(r'\b(429|403)\b|Too Many Requests|Forbidden')


def _error_text(error: BaseException) -> str:
    """An exception's message, or '' when it cannot be rendered.

    aiohttp's errors format a URL from their request details; an error built
    without them raises from str(). A failure must still be sorted correctly.
    """
    try:
        return str(error)
    except Exception:  # noqa: BLE001 - the message is a hint, never a requirement
        return ''


def _edge_error_reason(error: BaseException) -> str | None:
    """Why a failed Edge request should clear up on its own, or None when it will not.

    'rate_limited' (answered with HTTP 429/403), 'unreachable' (no connection, or
    the socket was dropped), or 'stalled' (no answer inside the request timeout).
    A refusal to speak this text or this language is deliberately not listed:
    that is the engine's own verdict, not a passing condition.

    Decided from what the error IS — its class, its status — and only then from
    its wording, which a library may fail to produce.
    """
    if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
        return 'stalled'
    if getattr(error, 'status', None) in (429, 403):
        return 'rate_limited'
    names = {base.__name__ for base in type(error).__mro__}
    if names & _TRANSIENT_ERROR_NAMES or isinstance(error, ConnectionError):
        return 'unreachable'
    if _HTTP_REFUSAL_IN_MESSAGE.search(_error_text(error)):
        return 'rate_limited'
    return None


def _edge_error_description(error: BaseException, reason: str) -> str:
    """A short, plain account of a passing Edge failure, for the error the user reads."""
    if reason == 'stalled':
        return f'no answer for {EDGE_REQUEST_TIMEOUT:.0f} s'
    if reason == 'unreachable':
        return 'connection failed'
    status = getattr(error, 'status', None)
    if status == 403:
        return 'HTTP 403, request refused'
    return f'HTTP {status or 429}, too many requests'


def _edge_refused_audio(error: BaseException) -> bool:
    """True when the service finished a request without sending any audio.

    The text is usually the cause (nothing this voice can pronounce). A socket the
    service closed early is not this: that is a passing condition, and it is
    already handled as one by _edge_error_reason.
    """
    names = {base.__name__ for base in type(error).__mro__}
    if 'ConnectionClosedBeforeAudio' in names:
        return False
    return 'NoAudioReceived' in names or 'No audio' in _error_text(error)


def _mp3_frame_seconds(header: bytes) -> float | None:
    """Playing time of the MPEG audio frame whose 4-byte header is `header`."""
    if len(header) < 4:
        return None
    version = (header[1] >> 3) & 0x03  # 3=MPEG1, 2=MPEG2, 0=MPEG2.5, 1=reserved
    layer = (header[1] >> 1) & 0x03  # 3=Layer I, 2=Layer II, 1=Layer III, 0=reserved
    rate_index = (header[2] >> 2) & 0x03
    if version == 1 or layer == 0 or rate_index == 3:
        return None
    sample_rate = (_MPEG1_RATES if version == 3 else _MPEG2_RATES if version == 2 else _MPEG25_RATES)[rate_index]
    samples = 384 if layer == 3 else 1152 if layer == 2 or version == 3 else 576
    return samples / sample_rate


def _line_split_seconds(words: list[tuple[int, int, str]], lines: list[str]) -> list[float] | None:
    """Where each line after the first begins inside audio spoken as one request.

    `words` are the service's word timings (offset ticks, duration ticks, text) for
    the lines spoken together. The timings and the lines are walked over the same
    characters, so a cut lands on the word the service really starts the next line
    with — never a guess from text length. Returns one cut time (seconds) per line
    boundary, or None whenever that cannot be established: a word the text cannot
    be found for, a word sitting across a line boundary, or a line with no word.
    """
    squashed = [unicodedata.normalize('NFC', ''.join(line.split())) for line in lines]
    if any(not part for part in squashed):
        return None
    line_starts_at = [sum(len(part) for part in squashed[:index]) for index in range(len(lines))]
    spoken = ''.join(squashed)
    # Per line: when its first word starts and when its last word ends (seconds).
    starts: list[float | None] = [0.0] + [None] * (len(lines) - 1)
    ends: list[float | None] = [None] * len(lines)
    cursor = 0
    line_index = 0
    for offset, duration, text in words:
        token = unicodedata.normalize('NFC', ''.join(str(text).split()))
        if not token:
            continue
        found = spoken.find(token, cursor)
        if found < 0:
            return None
        end = found + len(token)
        while line_index + 1 < len(lines) and line_starts_at[line_index + 1] <= found:
            line_index += 1
            starts[line_index] = offset / _TICKS_PER_SECOND
        if line_index + 1 < len(lines) and end > line_starts_at[line_index + 1]:
            return None  # one word runs across two lines: no safe place to cut
        ends[line_index] = (offset + duration) / _TICKS_PER_SECOND
        cursor = end
    if any(value is None for value in starts[1:]) or any(value is None for value in ends[:-1]):
        return None
    # Half of the pause between the last word of one line and the first of the next.
    return [(ends[index - 1] + starts[index]) / 2.0 for index in range(1, len(lines))]


def _cut_mp3(data: bytes, cut_seconds: list[float]) -> list[bytes] | None:
    """Split an MP3 stream at `cut_seconds`, each cut on an audio-frame boundary.

    Edge sends a bare sequence of constant-bitrate frames, so a time maps to a
    frame exactly and a cut in a pause loses nothing. Returns None when the bytes
    are not such a sequence (an ID3 tag, an unreadable frame) or the audio ends
    before a cut, so a caller never hands out a clip cut in the wrong place.
    """
    bounds = [0]
    position = 0
    time_at = 0.0
    cuts = iter(sorted(cut_seconds))
    cut = next(cuts, None)
    while cut is not None:
        header = data[position:position + 4]
        length = _mp3_frame_length(header) if len(header) == 4 and header[0] == 0xFF and header[1] & 0xE0 == 0xE0 else None
        seconds = _mp3_frame_seconds(header) if length else None
        if not length or seconds is None:
            return None
        if time_at + seconds > cut:
            # This frame is the first one playing after the cut; cut before it.
            if bounds[-1] == position:
                return None  # two cuts inside one frame would leave an empty clip
            bounds.append(position)
            cut = next(cuts, None)
            continue
        position += length
        time_at += seconds
    bounds.append(len(data))
    return [data[start:end] for start, end in zip(bounds, bounds[1:])]


# Voices that were asked for several lines at once and did not answer with usable
# word timings. Asking again would cost a wasted request every time, so these are
# only ever asked for one line at a time (this process only).
_VOICES_WITHOUT_WORD_TIMINGS: set[str] = set()
_unaligned_streak: dict[str, int] = {}
_UNALIGNED_STREAK_LIMIT = 3


def edge_gender_voice(language: str, gender: str) -> str | None:
    """Edge neural voice id for a detected speaker gender in the target language."""
    label = 'Female Voice B' if gender == 'Female' else 'Male Voice A'
    return EDGE_LANGUAGE_VOICES.get((language, label))


def edge_voice_label(neural: str, gender: str) -> str:
    """Display name of an Edge neural voice: km-KH-PisethNeural -> 'Piseth (Male)'.

    The UI used to show the abstract slot ("Male Voice A"), which hid the fact
    that Edge offers Piseth and Sreymom for Khmer. Naming the real voice keeps
    the list self-explanatory.
    """
    name = neural.rsplit('-', 1)[-1].removesuffix('Neural')
    return f'{name} (Narrator)' if gender == 'Any' else f'{name} ({gender})'


def edge_voice_options(language: str) -> list[dict[str, str]]:
    """Every Edge voice that really speaks `language`, in display order.

    The list is derived from EDGE_LANGUAGE_VOICES (the table the synthesizer
    resolves against), so the UI can only offer voices that will actually speak
    the target language — Khmer has a male and a female voice, never "Narrator".
    """
    options: list[dict[str, str]] = []
    for (lang, label), neural in EDGE_LANGUAGE_VOICES.items():
        if lang != language:
            continue
        lowered = label.lower()
        gender = 'Female' if 'female' in lowered else 'Male' if 'male' in lowered else 'Any'
        options.append({
            'id': label,
            'label': edge_voice_label(neural, gender),
            'voice': neural,
            'gender': gender,
        })
    return options


EDGE_SENTENCE_CHUNK_CHARS = 200
EDGE_MAX_CHUNK_CONCURRENCY = 4
EDGE_DEFAULT_TARGET_LUFS = -16.0

_COMMON_ABBREVS = frozenset({
    'mr', 'mrs', 'ms', 'dr', 'prof', 'sr', 'jr', 'st', 'vs', 'etc', 'e.g', 'i.e',
})
_SENTENCE_BOUNDARY_RE = re.compile(
    r'(\.\.\.|…|[.!?។。！？]+)(["\'”’)\]]*)(?=\s+|$)'
)
_LOUDNORM_JSON_RE = re.compile(r'\{[^{}]*"input_i"[^{}]*\}', re.DOTALL)


def _dedupe_edge_lines(
    lines: list[str], voice: str, rate: str = '+0%', pitch: str = '+0Hz',
) -> tuple[list[str], list[int], int]:
    """Collapse identical (text.strip(), voice, rate, pitch) lines.

    Returns (unique_lines, index_map, duplicate_hits) where index_map[orig_i]
    gives the index in unique_lines for original line orig_i.
    """
    seen: dict[tuple[str, str, str, str], int] = {}
    unique: list[str] = []
    index_map: list[int] = []
    for line in lines:
        key = (line.strip(), voice, rate, pitch)
        existing = seen.get(key)
        if existing is None:
            existing = len(unique)
            seen[key] = existing
            unique.append(line)
        index_map.append(existing)
    dup_hits = len(lines) - len(unique)
    if dup_hits > 0:
        logger.debug(
            'Edge TTS dedupe: collapsed %d duplicate line(s) (%d unique of %d)',
            dup_hits, len(unique), len(lines),
        )
    return unique, index_map, dup_hits


def _split_sentences(text: str, max_chars: int = EDGE_SENTENCE_CHUNK_CHARS) -> list[str]:
    """Split text longer than `max_chars` on sentence boundaries, keeping punctuation.

    Does not split decimals (3.14) or common abbreviations (Dr., Mr., e.g.).
    Returns [text.strip()] when already within `max_chars` or when no boundary exists.
    """
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= max_chars:
        return [stripped]
    parts: list[str] = []
    start = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(stripped):
        punct = match.group(1)
        end = match.end()
        if punct == '.':
            # Skip decimals like "3.14"
            if match.start() > 0 and end < len(stripped) and stripped[match.start() - 1].isdigit() and stripped[end].isdigit():
                continue
            # Skip common abbreviations like "Dr." or "e.g."
            before = stripped[start:match.start()]
            last_word = before.rsplit(None, 1)[-1].lstrip('"\'([') if before.strip() else ''
            if last_word.lower() in _COMMON_ABBREVS:
                continue
        piece = stripped[start:end].strip()
        if piece:
            parts.append(piece)
        start = end
    tail = stripped[start:].strip()
    if tail:
        parts.append(tail)
    return parts or [stripped]


def _split_by_boundary_events(text: str, events: list[tuple[int, int, str]]) -> list[str]:
    """Prefer SentenceBoundary metadata segments when already available, else regex split."""
    extracted = [str(seg_text).strip() for _, _, seg_text in events if str(seg_text).strip()]
    return extracted if extracted else _split_sentences(text)


def _mp3_bytes_duration_seconds(data: bytes) -> float:
    """Compute playing time in seconds of an MPEG frame byte stream."""
    n = len(data)
    pos = 0
    if data[:3] == b'ID3' and n >= 10:
        size = ((data[6] & 0x7F) << 21) | ((data[7] & 0x7F) << 14) | ((data[8] & 0x7F) << 7) | (data[9] & 0x7F)
        pos = 10 + size + (10 if data[5] & 0x10 else 0)
    total = 0.0
    while pos + 4 <= n:
        if data[pos] == 0xFF and (data[pos + 1] & 0xE0) == 0xE0:
            header = data[pos:pos + 4]
            length = _mp3_frame_length(header)
            seconds = _mp3_frame_seconds(header) if length else None
            if length and seconds is not None and pos + length <= n:
                total += seconds
                pos += length
                continue
        break
    return total


_EDGE_FAST_TOTAL_TIMEOUT = EDGE_REQUEST_TIMEOUT * 4 + 5.0


async def _fast_edge_turn(
    text: str, voice: str, *, rate: str, pitch: str,
    sentence_boundary: bool, word_boundary: bool,
    on_rate_limited: Callable[[float], None] | None = None,
) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """One fast turn with engine retries and optional egress-pool rotation."""
    from . import edge_egress, edge_fast

    pool = edge_egress.egress_pool()
    use_pool = pool.has_proxies()
    rotations = (pool.count() + 1) if use_pool else 1
    last_error: Exception | None = None
    for _ in range(max(1, rotations)):
        entry: edge_egress.EgressEntry | None = None
        if use_pool:
            entry = pool.acquire()
            if entry is None:
                wait_hint = pool.soonest_cooldown_remaining()
                logger.warning('[edge_tts] all egresses cooling, waiting %.0fs', wait_hint)
                raise SpeechRateLimitedError(
                    f'All Edge TTS egresses are cooling down (next ready in {wait_hint:.0f} s). '
                    'Smart waiting to resume with the same voice.'
                )
            proxy = entry.proxy_url
        else:
            proxy = None
        try:
            result = await edge_fast.synthesize_fast(
                text, voice, rate=rate, pitch=pitch,
                sentence_boundary=sentence_boundary, word_boundary=word_boundary,
                timeout=EDGE_REQUEST_TIMEOUT, max_attempts=4, proxy=proxy,
            )
        except Exception as err:  # noqa: BLE001 - sorted into passing or final below
            last_error = err
            reason = _edge_error_reason(err)
            status = getattr(err, 'status', None)
            close_code = getattr(err, 'close_code', None)
            if reason is None:
                if use_pool and entry is not None:
                    pool.release(entry)
                raise
            if use_pool and entry is not None:
                if status == 403:
                    pool.mark_failed(entry, '403_after_skew' if getattr(err, '_clock_skew_healed', False) else '403')
                elif status == 429 or reason == 'rate_limited':
                    pool.mark_failed(entry, '429')
                elif isinstance(err, ConnectionError) or close_code == 1006:
                    pool.mark_failed(entry, '1006_repeat')
                if proxy:
                    edge_proxies.mark_cooldown(proxy, 600.0 if status == 403 else 60.0)
            logger.warning(
                '[edge_tts] fast attempt failed | voice=%s | chars=%d | status=%s | close_code=%s | reason=%s',
                voice, len(text), status, close_code, reason,
            )
            if not use_pool:
                break
            if pool.refresh() == 0:
                wait_hint = pool.soonest_cooldown_remaining()
                logger.warning('[edge_tts] all egresses cooling, waiting %.0fs', wait_hint)
                raise SpeechRateLimitedError(
                    f'All Edge TTS egresses are cooling down (next ready in {wait_hint:.0f} s). '
                    'Smart waiting to resume with the same voice.'
                ) from err
            continue
        if use_pool and entry is not None:
            pool.release(entry)
        if on_rate_limited is not None:
            on_rate_limited(0.0)
        return result['audio'], result['sentence_events'], result['word_events']
    if on_rate_limited is not None:
        on_rate_limited(15.0)
    assert last_error is not None
    raise SpeechRateLimitedError(
        f"Microsoft's Edge TTS service is not accepting requests from this "
        f'connection right now ({_edge_error_description(last_error, _edge_error_reason(last_error) or "unreachable")}). '
        'Pause for a minute and press Dub again to resume with the same voice.'
    ) from last_error


async def _synthesize_chunked_turn_fast(
    text: str, voice: str, *, rate: str, pitch: str,
    sentence_boundary: bool = False, word_boundary: bool = False,
    max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
    on_rate_limited: Callable[[float], None] | None = None,
) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Fast variant of `_synthesize_chunked_turn`: long lines split on sentences."""
    chunks = _split_sentences(text, max_chars=max_chunk_chars)
    if len(chunks) <= 1:
        return await _fast_edge_turn(
            text, voice, rate=rate, pitch=pitch,
            sentence_boundary=sentence_boundary, word_boundary=word_boundary,
            on_rate_limited=on_rate_limited,
        )
    sem = asyncio.Semaphore(EDGE_MAX_CHUNK_CONCURRENCY)

    async def _run_chunk(chunk_text: str) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
        async with sem:
            return await _fast_edge_turn(
                chunk_text, voice, rate=rate, pitch=pitch,
                sentence_boundary=sentence_boundary, word_boundary=word_boundary,
                on_rate_limited=on_rate_limited,
            )

    chunk_results = await asyncio.gather(*(_run_chunk(chunk) for chunk in chunks))
    combined_audio = bytearray()
    combined_sentences: list[tuple[int, int, str]] = []
    combined_words: list[tuple[int, int, str]] = []
    offset_ticks = 0
    for audio_bytes, sent_events, word_events in chunk_results:
        combined_audio.extend(audio_bytes)
        for off, dur, txt in sent_events:
            combined_sentences.append((off + offset_ticks, dur, txt))
        for off, dur, txt in word_events:
            combined_words.append((off + offset_ticks, dur, txt))
        offset_ticks += int(round(_mp3_bytes_duration_seconds(audio_bytes) * _TICKS_PER_SECOND))
    return bytes(combined_audio), combined_sentences, combined_words


async def _synthesize_chunked_turn(
    client: _PersistentEdgeWSSClient,
    text: str,
    voice: str,
    *,
    rate: str = '+0%',
    pitch: str = '+0Hz',
    max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
    timeout: float = EDGE_BATCH_TIMEOUT,
) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
    """Synthesize a line, splitting long lines (> max_chunk_chars) into pipelined sentence turns.

    Up to EDGE_MAX_CHUNK_CONCURRENCY (4) sentence turns run in flight on the same
    persistent WebSocket. Concatenates MP3 chunks in sentence order and offsets
    boundary events by cumulative chunk duration so timestamps stay monotonic.
    """
    chunks = _split_sentences(text, max_chars=max_chunk_chars)
    if len(chunks) <= 1:
        return await client.synthesize_turn_with_boundaries(
            text, voice, rate=rate, pitch=pitch, timeout=timeout,
        )
    sem = asyncio.Semaphore(EDGE_MAX_CHUNK_CONCURRENCY)

    async def _run_chunk(chunk_text: str) -> tuple[bytes, list[tuple[int, int, str]], list[tuple[int, int, str]]]:
        async with sem:
            return await client.synthesize_turn_with_boundaries(
                chunk_text, voice, rate=rate, pitch=pitch, timeout=timeout,
            )

    chunk_results = await asyncio.gather(*(_run_chunk(c) for c in chunks))
    combined_audio = bytearray()
    combined_sentences: list[tuple[int, int, str]] = []
    combined_words: list[tuple[int, int, str]] = []
    offset_ticks = 0
    for audio_bytes, sent_events, word_events in chunk_results:
        combined_audio.extend(audio_bytes)
        for off, dur, txt in sent_events:
            combined_sentences.append((off + offset_ticks, dur, txt))
        for off, dur, txt in word_events:
            combined_words.append((off + offset_ticks, dur, txt))
        offset_ticks += int(round(_mp3_bytes_duration_seconds(audio_bytes) * _TICKS_PER_SECOND))
    return bytes(combined_audio), combined_sentences, combined_words


def _normalize_pcm_rms(
    pcm: bytes, sample_width: int = 2, *, target_lufs: float = EDGE_DEFAULT_TARGET_LUFS,
    peak_ceiling_db: float = -1.0,
) -> tuple[bytes, float]:
    """Adjust int16 PCM loudness toward `target_lufs` using RMS gain with peak limiting.

    Returns (normalized_pcm_bytes, applied_gain_db). Silent buffers return unchanged.
    """
    if not pcm or sample_width != 2:
        return pcm, 0.0
    import numpy as np

    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float64)
    if samples.size == 0:
        return pcm, 0.0
    full_scale = 32768.0
    rms = float(np.sqrt(np.mean(samples * samples)))
    peak = float(np.max(np.abs(samples)))
    if rms <= 0.0 or peak <= 0.0:
        return pcm, 0.0
    rms_db = 20.0 * math.log10(rms / full_scale)
    peak_db = 20.0 * math.log10(peak / full_scale)
    desired_gain_db = target_lufs - rms_db
    max_safe_gain_db = peak_ceiling_db - peak_db
    applied_gain_db = min(desired_gain_db, max_safe_gain_db)
    linear = 10.0 ** (applied_gain_db / 20.0)
    scaled = np.clip(np.round(samples * linear), -32768, 32767).astype(np.int16)
    return scaled.tobytes(), applied_gain_db


def _find_edge_ffmpeg() -> str | None:
    found = shutil.which('ffmpeg') or shutil.which('ffmpeg.exe')
    if found:
        return found
    try:
        bundled = get_app_root() / 'tools' / 'ffmpeg' / 'bin' / ('ffmpeg.exe' if sys.platform == 'win32' else 'ffmpeg')
        if bundled.is_file():
            return str(bundled)
    except Exception:  # noqa: BLE001
        pass
    return None


def _normalize_mp3_loudness(
    path: Path, *, target_lufs: float = EDGE_DEFAULT_TARGET_LUFS, ffmpeg: str | None = None,
) -> bool:
    """Normalize an MP3 clip to `target_lufs` (default -16 LUFS).

    Uses two-pass ffmpeg `loudnorm` when available; falls back to PyAV decode +
    `_normalize_pcm_rms` + re-encode. Skips silently if neither tool is available.
    """
    if not path.is_file() or path.stat().st_size == 0:
        return False
    ffmpeg_bin = ffmpeg or _find_edge_ffmpeg()
    if ffmpeg_bin:
        try:
            pass1 = subprocess.run(
                [
                    ffmpeg_bin, '-hide_banner', '-i', str(path),
                    '-af', f'loudnorm=I={target_lufs}:TP=-1.5:LRA=11:print_format=json',
                    '-f', 'null', '-',
                ],
                capture_output=True, text=True, timeout=60,
            )
            match = _LOUDNORM_JSON_RE.search(pass1.stderr or '')
            if match:
                stats = json.loads(match.group(0))
                input_i = str(stats.get('input_i', ''))
                if input_i and input_i.lower() not in ('-inf', 'inf', 'nan'):
                    temp = path.with_name(f'{path.stem}.norm{path.suffix}')
                    af = (
                        f"loudnorm=I={target_lufs}:TP=-1.5:LRA=11:"
                        f"measured_I={stats['input_i']}:measured_TP={stats['input_tp']}:"
                        f"measured_LRA={stats['input_lra']}:measured_thresh={stats['input_thresh']}:"
                        f"offset={stats['target_offset']}:linear=true"
                    )
                    pass2 = subprocess.run(
                        [
                            ffmpeg_bin, '-y', '-hide_banner', '-i', str(path),
                            '-af', af, '-ar', '24000', '-b:a', '48k',
                            '-write_xing', '0', '-id3v2_version', '0', str(temp),
                        ],
                        capture_output=True, text=True, timeout=60,
                    )
                    if pass2.returncode == 0 and temp.is_file() and temp.stat().st_size > 0:
                        os.replace(temp, path)
                        return True
                    temp.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001 - fall back to PyAV or skip silently
            pass
    # Pure-Python / PyAV fallback when ffmpeg is absent.
    try:
        import av
        import numpy as np

        with av.open(str(path), mode='r') as inp:
            stream = inp.streams.audio[0]
            rate = stream.rate or 24000
            chunks: list[np.ndarray] = []
            resampler = av.AudioResampler(format='s16', layout='mono', rate=rate)
            for frame in inp.decode(stream):
                for rframe in resampler.resample(frame):
                    chunks.append(rframe.to_ndarray().reshape(-1))
        if not chunks:
            return False
        pcm = np.concatenate(chunks).astype(np.int16).tobytes()
        norm_pcm, _ = _normalize_pcm_rms(pcm, sample_width=2, target_lufs=target_lufs)
        arr = np.frombuffer(norm_pcm, dtype=np.int16).reshape(1, -1)
        temp = path.with_name(f'{path.stem}.norm{path.suffix}')
        with av.open(str(temp), mode='w', format='mp3') as out:
            ostream = out.add_stream('mp3', rate=rate)
            ostream.bit_rate = 48000
            aframe = av.AudioFrame.from_ndarray(arr, format='s16', layout='mono')
            aframe.sample_rate = rate
            for pkt in ostream.encode(aframe):
                out.mux(pkt)
            for pkt in ostream.encode(None):
                out.mux(pkt)
        if temp.is_file() and temp.stat().st_size > 0:
            os.replace(temp, path)
            return True
        temp.unlink(missing_ok=True)
    except Exception:  # noqa: BLE001
        pass
    return False


def _format_srt_timestamp(seconds: float) -> str:
    ms_total = max(0, int(round(seconds * 1000.0)))
    hours, rem = divmod(ms_total, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f'{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}'


def _build_srt(line_entries: list[tuple[str, list[tuple[int, int, str]], float]]) -> str:
    """Build valid SRT text from per-line (text, boundary_events, duration_seconds).

    When a line has no boundary events, distributes its duration evenly across
    its whitespace-separated words. Timestamps are monotonically non-decreasing.
    """
    blocks: list[str] = []
    cue_index = 1
    cursor = 0.0
    last_end = 0.0
    for text, events, duration in line_entries:
        dur = max(0.0, float(duration))
        cues: list[tuple[float, float, str]] = []
        if events:
            for off, ev_dur, token in events:
                label = str(token).strip()
                if not label:
                    continue
                start = cursor + max(0.0, off / _TICKS_PER_SECOND)
                end = start + max(0.001, ev_dur / _TICKS_PER_SECOND)
                cues.append((start, end, label))
        if not cues:
            words = text.split()
            if words:
                step = (dur if dur > 0.0 else 0.25 * len(words)) / len(words)
                for idx, word in enumerate(words):
                    start = cursor + idx * step
                    end = start + max(0.001, step)
                    cues.append((start, end, word))
        for start, end, label in cues:
            if start < last_end:
                start = last_end
            if end <= start:
                end = start + 0.001
            blocks.append(
                f'{cue_index}\n'
                f'{_format_srt_timestamp(start)} --> {_format_srt_timestamp(end)}\n'
                f'{label}'
            )
            cue_index += 1
            last_end = end
        line_end = max(last_end, cursor + dur)
        cursor = line_end
    return '\n\n'.join(blocks) + ('\n' if blocks else '')


class EdgeTTSProvider(TextToSpeechProvider):
    @staticmethod
    def _unspeakable(text: str, language: str) -> UnspeakableTextError:
        return UnspeakableTextError(
            f'This line has no characters a {language} voice can pronounce '
            f'(“{_text_snippet(text)}”) — usually a line that was never translated. '
            'Fix the line\'s translation (or delete it), then generate audio again.'
        )

    @staticmethod
    def _select_voice(voice: str, language: str) -> str:
        """The neural voice id that speaks `voice` (a label, or already an id) in `language`."""
        if _NEURAL_ID_RE.match(voice or ''):
            # An explicit neural voice id (gender auto-assign or a manual
            # character pick) is used as-is — the caller chose it on purpose.
            return voice
        selected_voice = EDGE_LANGUAGE_VOICES.get((language, voice))
        if selected_voice is None and voice == 'Narrator Voice':
            # Narrator falls back to the language's male voice.
            selected_voice = EDGE_LANGUAGE_VOICES.get((language, 'Male Voice A'))
        if selected_voice is None:
            # Never synthesize with a mismatched language (e.g. Khmer text with
            # an English voice): fall back to any voice for the target language.
            selected_voice = next(
                (neural for (lang, _), neural in EDGE_LANGUAGE_VOICES.items() if lang == language),
                'en-US-DavisNeural',
            )
        return selected_voice

    @staticmethod
    def _require_voice_for(voice: str, language: str) -> None:
        """Refuse a language Edge has no voice for.

        The one condition in which another engine should speak the line: nothing
        can make Edge say it. Without this check the line went out in an English
        voice and came back mispronounced or silent.
        """
        if not _NEURAL_ID_RE.match(voice or '') and not any(lang == language for lang, _ in EDGE_LANGUAGE_VOICES):
            raise SpeechUnavailableError(f'Edge TTS has no {language} voice.')

    @staticmethod
    async def _stream(text: str, voice: str, output: Path, *, boundary: str = 'SentenceBoundary',
                      proxy: str | None = None) -> list[tuple[int, int, str]]:
        """Write the audio for `text` to `output`; returns the service's boundary timings.

        Each timing is (offset ticks, duration ticks, text) counted from the first
        byte of the audio, which is a constant-bitrate stream — so a time is also a
        place in the file. `SentenceBoundary` works reliably across Khmer and all
        other Edge Neural voices where `WordBoundary` can close with code 1006.
        """
        if not _using_mock_edge_tts():
            audio_bytes, events = await _edge_wss_client(proxy).synthesize_turn(
                text, voice, timeout=EDGE_BATCH_TIMEOUT,
            )
            output.write_bytes(audio_bytes)
            return events

        import edge_tts

        events: list[tuple[int, int, str]] = []
        kwargs: dict[str, Any] = {'boundary': boundary}
        if proxy:
            kwargs['proxy'] = proxy
        connector = _edge_connector(edge_tts.Communicate)
        if connector is not None:
            kwargs['connector'] = connector
        with output.open('wb') as audio:
            async for chunk in edge_tts.Communicate(text, voice, **kwargs).stream():
                if chunk['type'] == 'audio':
                    audio.write(chunk['data'])
                elif chunk['type'] in ('SentenceBoundary', 'WordBoundary'):
                    events.append((int(chunk['offset']), int(chunk['duration']), str(chunk['text'])))
        return events

    async def _request_fast(self, text: str, voice: str, output: Path, *,
                            word_boundaries: bool = False,
                            rate: str = '+0%',
                            pitch: str = '+0Hz',
                            max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
                            on_rate_limited: Callable[[float], None] | None = None) -> list[tuple[int, int, str]]:
        """Fast Edge path: one line (or its sentence chunks) on parallel direct turns."""
        try:
            audio_bytes, sent_events, word_events = await asyncio.wait_for(
                _synthesize_chunked_turn_fast(
                    text, voice, rate=rate, pitch=pitch,
                    sentence_boundary=bool(word_boundaries),
                    word_boundary=bool(word_boundaries),
                    max_chunk_chars=max_chunk_chars,
                    on_rate_limited=on_rate_limited,
                ),
                _EDGE_FAST_TOTAL_TIMEOUT,
            )
        except (SpeechRateLimitedError, UnspeakableTextError):
            raise
        except (asyncio.TimeoutError, TimeoutError) as error:
            raise SpeechRateLimitedError(
                'Edge TTS timed out on every attempt. Pause for a minute and press Dub again.'
            ) from error
        output.write_bytes(audio_bytes)
        if word_boundaries:
            return word_events or sent_events
        return []

    async def _request(self, text: str, voice: str, output: Path, *,
                       word_boundaries: bool = False,
                       rate: str = '+0%',
                       pitch: str = '+0Hz',
                       max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
                       shrink_on_1006: bool = False,
                       on_rate_limited: Callable[[float], None] | None = None) -> list[tuple[int, int, str]]:
        """Speak `text` into `output`. Single retry loop (max 5 attempts, 2/4/8/16s +/-20% jitter).

        On repeated WebSocket close 1006, applies a global cooldown before retrying
        (and raises `_EdgeBatchShrinkError` after 2 closes when `shrink_on_1006=True`
        so `synthesize_lines` halves the batch instead of burning remaining attempts).
        """
        from . import edge_egress

        use_mock = _using_mock_edge_tts()
        if not use_mock and edge_fast_enabled():
            return await self._request_fast(
                text, voice, output, word_boundaries=word_boundaries, rate=rate, pitch=pitch,
                max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
            )
        if use_mock:
            import edge_tts

        pool = edge_egress.egress_pool()
        using_egress_pool = pool.has_proxies()
        max_attempts = EDGE_TRANSIENT_RETRIES + 1
        close_1006_hits = 0
        egress_1006_hits: dict[str, int] = {}
        skew_healed_egresses: set[str] = set()
        sticky_egress: edge_egress.EgressEntry | None = None
        started = time.monotonic()

        for retry in range(max_attempts):
            active_egress: edge_egress.EgressEntry | None = None
            if using_egress_pool:
                active_egress = sticky_egress or pool.acquire()
                sticky_egress = None
                if active_egress is None:
                    wait_hint = pool.soonest_cooldown_remaining()
                    logger.warning('[edge_tts] all egresses cooling, waiting %.0fs', wait_hint)
                    raise SpeechRateLimitedError(
                        f'All Edge TTS egresses are cooling down (next ready in {wait_hint:.0f} s). '
                        'Smart waiting to resume with the same voice.'
                    )
                proxy = active_egress.proxy_url
                egress_label = active_egress.label
                await asyncio.sleep(random.uniform(*_EDGE_PROXY_JITTER))
            else:
                proxy = None
                egress_label = edge_egress.DIRECT_LABEL
                await edge_cooldown.wait()
                # Stagger the workers so they do not all arrive at the service at once.
                await asyncio.sleep(random.uniform(*EDGE_REQUEST_JITTER))
            output.unlink(missing_ok=True)
            try:
                if word_boundaries:
                    boundary_mode = 'SentenceBoundary' if is_khmer_edge_voice(voice) else 'WordBoundary'
                    events = await asyncio.wait_for(
                        self._stream(text, voice, output, boundary=boundary_mode, proxy=proxy),
                        EDGE_BATCH_TIMEOUT,
                    )
                    if using_egress_pool and active_egress is not None:
                        pool.release(active_egress)
                    if on_rate_limited is not None:
                        on_rate_limited(0.0)
                    return events
                if not use_mock:
                    audio_bytes, _, _ = await asyncio.wait_for(
                        _synthesize_chunked_turn(
                            _edge_wss_client(proxy), text, voice,
                            rate=rate, pitch=pitch, max_chunk_chars=max_chunk_chars,
                            timeout=EDGE_BATCH_TIMEOUT if len(text) > max_chunk_chars else EDGE_REQUEST_TIMEOUT,
                        ),
                        EDGE_BATCH_TIMEOUT if len(text) > max_chunk_chars else EDGE_REQUEST_TIMEOUT,
                    )
                    output.write_bytes(audio_bytes)
                else:
                    save_kwargs: dict[str, Any] = {}
                    if proxy:
                        save_kwargs['proxy'] = proxy
                    connector = _edge_connector(edge_tts.Communicate)
                    if connector is not None:
                        save_kwargs['connector'] = connector
                    await asyncio.wait_for(edge_tts.Communicate(text, voice, **save_kwargs).save(str(output)), EDGE_REQUEST_TIMEOUT)
                if using_egress_pool and active_egress is not None:
                    pool.release(active_egress)
                if on_rate_limited is not None:
                    on_rate_limited(0.0)
                return []
            except UnspeakableTextError:
                raise
            except Exception as error:  # noqa: BLE001 - sorted into passing or not just below
                reason = _edge_error_reason(error)
                if reason is None:
                    raise
                close_code = getattr(error, 'close_code', None)
                http_status = getattr(error, 'status', None)
                elapsed = time.monotonic() - started
                cooldown_applied = 0.0

                # Clock-skew 403 self-heal: retry once on the same egress without penalizing it.
                if http_status == 403 and getattr(error, '_clock_skew_healed', False) and egress_label not in skew_healed_egresses:
                    skew_healed_egresses.add(egress_label)
                    sticky_egress = active_egress
                    logger.warning(
                        '[edge_tts] egress=%s attempt %d/%d HTTP 403 clock-skew healed after %.2fs; retrying same egress',
                        egress_label, retry + 1, max_attempts, elapsed,
                    )
                    if retry < EDGE_TRANSIENT_RETRIES:
                        continue

                if isinstance(error, _EdgeWSSClosedError) and (close_code in (1006, None)):
                    close_1006_hits += 1
                    egress_1006_hits[egress_label] = egress_1006_hits.get(egress_label, 0) + 1

                if using_egress_pool and active_egress is not None:
                    should_rotate = False
                    if http_status == 403:
                        if egress_label in skew_healed_egresses:
                            _, cooldown_applied = pool.mark_failed(active_egress, '403_after_skew', hard_block=True)
                        else:
                            _, cooldown_applied = pool.mark_failed(active_egress, '403')
                        should_rotate = True
                    elif http_status == 429 or reason == 'rate_limited':
                        _, cooldown_applied = pool.mark_failed(active_egress, '429')
                        should_rotate = True
                    elif egress_1006_hits.get(egress_label, 0) >= 2:
                        _, cooldown_applied = pool.mark_failed(active_egress, '1006_repeat')
                        should_rotate = True
                    elif reason in ('unreachable', 'stalled'):
                        # First 1006/transient drop on this egress: retry once before rotating.
                        sticky_egress = active_egress

                    if should_rotate:
                        if proxy:
                            edge_proxies.mark_cooldown(proxy, cooldown_applied)
                        await _drop_edge_wss_client(proxy)

                    logger.warning(
                        '[edge_tts] egress=%s attempt %d/%d failed after %.2fs | voice=%s | chars=%d | status=%s | close_code=%s | reason=%s | cooldown=%.0fs',
                        egress_label, retry + 1, max_attempts, elapsed, voice, len(text),
                        http_status, close_code, reason, cooldown_applied,
                    )
                    if retry >= EDGE_TRANSIENT_RETRIES:
                        raise SpeechRateLimitedError(
                            f"Microsoft's Edge TTS service is not accepting requests from this "
                            f'connection right now ({_edge_error_description(error, reason)}). Waited '
                            f'{sum(EDGE_TRANSIENT_BACKOFF):.0f} s over {EDGE_TRANSIENT_RETRIES} retries. '
                            'Pause for a minute and press Dub again to resume with the same voice.'
                        ) from error
                    if should_rotate:
                        if pool.refresh() == 0:
                            wait_hint = pool.soonest_cooldown_remaining()
                            logger.warning('[edge_tts] all egresses cooling, waiting %.0fs', wait_hint)
                            raise SpeechRateLimitedError(
                                f'All Edge TTS egresses are cooling down (next ready in {wait_hint:.0f} s). '
                                'Smart waiting to resume with the same voice.'
                            ) from error
                        continue
                    # First transient error on same egress: brief backoff then retry.
                    base_backoff = EDGE_TRANSIENT_BACKOFF[retry]
                    jittered = base_backoff if use_mock else round(base_backoff * random.uniform(0.8, 1.2), 2)
                    await asyncio.sleep(jittered)
                    continue

                logger.warning(
                    '[edge_tts] egress=%s attempt %d/%d failed after %.2fs | voice=%s | chars=%d | status=%s | close_code=%s | reason=%s',
                    egress_label, retry + 1, max_attempts, elapsed, voice, len(text),
                    http_status, close_code, reason,
                )
                if retry >= EDGE_TRANSIENT_RETRIES:
                    raise SpeechRateLimitedError(
                        f"Microsoft's Edge TTS service is not accepting requests from this "
                        f'connection right now ({_edge_error_description(error, reason)}). Waited '
                        f'{sum(EDGE_TRANSIENT_BACKOFF):.0f} s over {EDGE_TRANSIENT_RETRIES} retries. '
                        'Pause for a minute and press Dub again to resume with the same voice.'
                    ) from error
                base_backoff = EDGE_TRANSIENT_BACKOFF[retry]
                jittered = base_backoff if use_mock else round(base_backoff * random.uniform(0.8, 1.2), 2)
                delay = edge_cooldown.extend(jittered)
                if on_rate_limited is not None:
                    on_rate_limited(delay)
                if shrink_on_1006 and close_1006_hits >= 2:
                    raise _EdgeBatchShrinkError(
                        f'Repeated close 1006 on {len(text)}-char batch for {voice}; shrinking batch.'
                    ) from error
        return []

    async def synthesize(self, text: str, voice: str, output_path: str, language: str,
                         *, rate: str = '+0%', pitch: str = '+0Hz',
                         normalize_loudness: bool = False,
                         target_lufs: float = EDGE_DEFAULT_TARGET_LUFS,
                         max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
                         on_rate_limited: Callable[[float], None] | None = None,
                         voice_lock: StrictVoiceLock | None = None) -> dict:
        locked_voice = voice_lock.voice_id if voice_lock is not None else self._select_voice(voice, language)
        if not _text_speakable(text, language, locked_voice):
            # The service deterministically answers NoAudioReceived for text with
            # nothing speakable in it (a leftover untranslated line, punctuation
            # only). Calling it anyway used to burn 3 retries and then blacklist
            # the whole language for 10 minutes.
            raise self._unspeakable(text, language)

        selected_voice = locked_voice
        self._require_voice_for(voice if voice_lock is None else selected_voice, language)
        if is_khmer_edge_voice(selected_voice, language):
            # Never send custom rate/pitch to Khmer Edge voices: default prosody avoids 0-byte clips.
            rate, pitch = '+0%', '+0Hz'
        output = Path(output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        last_error: Exception | None = None
        saw_empty_output = False
        for attempt in range(3):
            use_rate = '+0%' if (is_khmer_edge_voice(selected_voice, language) or (attempt == 2 and last_error is not None and _edge_refused_audio(last_error))) else rate
            use_pitch = '+0Hz' if (is_khmer_edge_voice(selected_voice, language) or (attempt == 2 and last_error is not None and _edge_refused_audio(last_error))) else pitch
            try:
                await self._request(
                    text, selected_voice, output, rate=use_rate, pitch=use_pitch,
                    max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                )
                if not output.is_file() or output.stat().st_size == 0 or not _audio_has_sound(output):
                    output.unlink(missing_ok=True)
                    saw_empty_output = True
                    raise NoAudioReceived(
                        f'Edge TTS produced no audible audio for {selected_voice} (attempt {attempt + 1}/3).'
                    )
                break
            except (UnspeakableTextError, SpeechRateLimitedError):
                # Not a reason to try the same request again, and never a reason
                # to switch voices: report it to the caller right away.
                raise
            except Exception as error:  # noqa: BLE001 - retried with exact same locked voice
                last_error = error
                output.unlink(missing_ok=True)
                if attempt < 2:
                    await asyncio.sleep(1.5 * (attempt + 1))
        else:
            # Strict voice lock: NEVER silently swap to a sibling voice (e.g. Male <-> Female).
            if saw_empty_output:
                raise SpeechUnavailableError(
                    f'Edge TTS produced no audible audio for {language} (locked voice: {selected_voice}). '
                    'Voice was NOT swapped to protect speaker gender. Press Dub again in a minute, '
                    'or pick another voice engine.'
                ) from last_error
            if last_error is not None and _edge_refused_audio(last_error):
                raise SpeechUnavailableError(
                    f'Edge TTS returned no audio for {language} (locked voice: {selected_voice}). '
                    "Microsoft's Edge voice service is currently not serving this language — "
                    'voice was NOT swapped to protect speaker gender. Press Dub again in a minute, '
                    'or pick another voice engine.'
                ) from last_error
            if last_error is not None:
                raise RuntimeError(
                    f'Edge TTS failed after 3 attempts with locked voice {selected_voice}: {last_error}'
                ) from last_error
        if not output.is_file() or output.stat().st_size == 0 or not _audio_has_sound(output):
            output.unlink(missing_ok=True)
            raise SpeechUnavailableError(
                f'Edge TTS produced no audible audio for {language} ({selected_voice}).'
            )
        if normalize_loudness and not _using_mock_edge_tts():
            await asyncio.to_thread(_normalize_mp3_loudness, output, target_lufs=target_lufs)
        return {
            'provider': 'Edge TTS',
            'voice': selected_voice,
            'text': text,
            'output': output_path,
            'status': 'ok',
        }

    async def synthesize_lines(self, lines: list[str], voice: str, output_paths: list[str],
                               language: str, *,
                               rate: str = '+0%',
                               pitch: str = '+0Hz',
                               normalize_loudness: bool = False,
                               target_lufs: float = EDGE_DEFAULT_TARGET_LUFS,
                               max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
                               on_rate_limited: Callable[[float], None] | None = None,
                               voice_lock: StrictVoiceLock | None = None) -> list[dict] | None:
        """Speak lines efficiently and write one clip per line, deduplicating identical lines.

        Deduplicates on (text.strip(), voice, rate, pitch) before dispatching and
        fans the resulting audio back out in original order. Fast Edge mode speaks
        every unique line on its own parallel direct WebSocket turn (long lines
        split on sentence boundaries) so no joined-request cut is needed.
        Short legacy batches use a single joined request cut on boundary timings.

        Returns one result per line (the shape `synthesize` returns), or None when
        the lines cannot be cut apart reliably — the caller then speaks them one
        by one instead. A clip with a word in the wrong line is never handed out.
        """
        if len(lines) != len(output_paths) or len(lines) < 2:
            raise ValueError('synthesize_lines needs two or more lines and one output path per line')
        selected_voice = voice_lock.voice_id if voice_lock is not None else self._select_voice(voice, language)
        for line in lines:
            if not _text_speakable(line, language, selected_voice):
                raise self._unspeakable(line, language)
        self._require_voice_for(voice if voice_lock is None else selected_voice, language)
        if is_khmer_edge_voice(selected_voice, language):
            rate, pitch = '+0%', '+0Hz'
        use_mock = _using_mock_edge_tts()
        fast_active = not use_mock and edge_fast_enabled()
        if not fast_active and selected_voice in _VOICES_WITHOUT_WORD_TIMINGS:
            return None

        unique_lines, index_map, _ = _dedupe_edge_lines(lines, selected_voice, rate, pitch)
        first = Path(output_paths[0])
        first.parent.mkdir(parents=True, exist_ok=True)
        has_long_line = any(len(line.strip()) > max_chunk_chars for line in unique_lines)

        unique_pieces: list[bytes] | None = None
        if fast_active:
            async def _speak_fast_unique(u_text: str) -> bytes:
                audio_bytes, _, _ = await asyncio.wait_for(
                    _synthesize_chunked_turn_fast(
                        u_text, selected_voice, rate=rate, pitch=pitch,
                        sentence_boundary=False, word_boundary=False,
                        max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    ),
                    _EDGE_FAST_TOTAL_TIMEOUT,
                )
                return audio_bytes

            try:
                unique_pieces = list(await asyncio.gather(*(
                    _speak_fast_unique(u) for u in unique_lines
                )))
            except (SpeechRateLimitedError, UnspeakableTextError):
                raise
            except Exception as error:  # noqa: BLE001 - no-audio verdict falls back to line-by-line
                if _edge_refused_audio(error):
                    return None
                if isinstance(error, (asyncio.TimeoutError, TimeoutError)):
                    raise SpeechRateLimitedError(
                        'Edge TTS timed out on every attempt. Pause for a minute and press Dub again.'
                    ) from error
                raise
        elif len(unique_lines) == 1 or (has_long_line and not use_mock):
            # Single unique line (all duplicates) or long lines needing sentence chunking:
            # synthesize each unique line via pipelined persistent WSS turns.
            if use_mock:
                tmp_clip = first.with_name(f'{first.stem}.uniq0{first.suffix}')
                try:
                    await self._request(
                        unique_lines[0], selected_voice, tmp_clip,
                        rate=rate, pitch=pitch, on_rate_limited=on_rate_limited,
                    )
                    unique_pieces = [tmp_clip.read_bytes()]
                finally:
                    tmp_clip.unlink(missing_ok=True)
            else:
                proxy = edge_proxies.next()
                client = _edge_wss_client(proxy)
                sem = asyncio.Semaphore(EDGE_MAX_CHUNK_CONCURRENCY)

                async def _speak_unique(u_text: str) -> bytes:
                    async with sem:
                        audio_bytes, _, _ = await _synthesize_chunked_turn(
                            client, u_text, selected_voice,
                            rate=rate, pitch=pitch, max_chunk_chars=max_chunk_chars,
                            timeout=EDGE_BATCH_TIMEOUT,
                        )
                        return audio_bytes

                unique_pieces = list(await asyncio.gather(*(_speak_unique(u) for u in unique_lines)))
        else:
            can_shrink = len(unique_lines) >= 4 and sum(len(l) for l in unique_lines) >= 300
            whole = first.with_name(f'{first.stem}.group{first.suffix}')
            try:
                words = await self._request(
                    ' '.join(unique_lines), selected_voice, whole,
                    word_boundaries=True, rate=rate, pitch=pitch,
                    shrink_on_1006=can_shrink, on_rate_limited=on_rate_limited,
                )
                if not words:
                    # This voice reports no word timings; asking again would cost a wasted request every time.
                    _VOICES_WITHOUT_WORD_TIMINGS.add(selected_voice)
                    return None
                cuts = _line_split_seconds(words, unique_lines)
                if cuts is None:
                    # Text-specific, so it may pass — but a voice that keeps failing is stopped being asked.
                    streak = _unaligned_streak[selected_voice] = _unaligned_streak.get(selected_voice, 0) + 1
                    if streak >= _UNALIGNED_STREAK_LIMIT:
                        _VOICES_WITHOUT_WORD_TIMINGS.add(selected_voice)
                    return None
                _unaligned_streak.pop(selected_voice, None)
                unique_pieces = _cut_mp3(whole.read_bytes(), cuts)
            except _EdgeBatchShrinkError:
                mid = max(2, len(unique_lines) // 2)
                logger.warning(
                    '[edge_tts] Adaptive shrink: splitting %d-line batch (%d chars) into %d + %d',
                    len(unique_lines), sum(len(l) for l in unique_lines), mid, len(unique_lines) - mid,
                )
                left_outs = [str(first.with_name(f'{first.stem}.shL{i}{first.suffix}')) for i in range(mid)]
                right_outs = [str(first.with_name(f'{first.stem}.shR{i}{first.suffix}')) for i in range(len(unique_lines) - mid)]
                try:
                    left_res = await self.synthesize_lines(
                        unique_lines[:mid], selected_voice, left_outs, language,
                        rate=rate, pitch=pitch, normalize_loudness=False,
                        max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    )
                    right_res = await self.synthesize_lines(
                        unique_lines[mid:], selected_voice, right_outs, language,
                        rate=rate, pitch=pitch, normalize_loudness=False,
                        max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    )
                    if left_res is None or right_res is None:
                        return None
                    unique_pieces = [Path(p).read_bytes() for p in left_outs + right_outs]
                finally:
                    for p in left_outs + right_outs:
                        Path(p).unlink(missing_ok=True)
            finally:
                whole.unlink(missing_ok=True)

        if unique_pieces is None or len(unique_pieces) != len(unique_lines):
            return None

        # Normalize each unique clip once before fanning out to duplicates.
        if normalize_loudness and not use_mock:
            async def _norm_piece(idx: int, raw: bytes) -> bytes:
                tmp_norm = first.with_name(f'{first.stem}.unorm{idx}{first.suffix}')
                try:
                    tmp_norm.write_bytes(raw)
                    await asyncio.to_thread(_normalize_mp3_loudness, tmp_norm, target_lufs=target_lufs)
                    return tmp_norm.read_bytes()
                finally:
                    tmp_norm.unlink(missing_ok=True)

            unique_pieces = list(await asyncio.gather(*(
                _norm_piece(i, piece) for i, piece in enumerate(unique_pieces)
            )))

        for orig_idx, output_path in enumerate(output_paths):
            piece = unique_pieces[index_map[orig_idx]]
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(piece)
            if not _audio_has_sound(output_path):
                for path in output_paths:
                    Path(path).unlink(missing_ok=True)
                return None
        return [
            {'provider': 'Edge TTS', 'voice': selected_voice, 'text': line, 'output': output_path, 'status': 'ok'}
            for line, output_path in zip(lines, output_paths)
        ]

    async def synthesize_lines_with_subtitles(
        self, lines: list[str], voice: str, output_paths: list[str], language: str, *,
        rate: str = '+0%',
        pitch: str = '+0Hz',
        normalize_loudness: bool = True,
        target_lufs: float = EDGE_DEFAULT_TARGET_LUFS,
        max_chunk_chars: int = EDGE_SENTENCE_CHUNK_CHARS,
        on_rate_limited: Callable[[float], None] | None = None,
    ) -> tuple[list[dict], str]:
        """Synthesize one or more lines and return (clips, srt_text) built from boundary events.

        Deduplicates identical lines, splits long lines (> max_chunk_chars) into
        pipelined sentence turns on the persistent WSS client, normalizes loudness
        when enabled, and builds a valid SRT from WordBoundary/SentenceBoundary
        events (falling back to even word distribution when boundaries are absent).
        """
        if len(lines) != len(output_paths) or not lines:
            raise ValueError('synthesize_lines_with_subtitles needs at least one line and matching output_paths')
        for line in lines:
            if not _text_speakable(line, language, voice):
                raise self._unspeakable(line, language)
        selected_voice = self._select_voice(voice, language)
        self._require_voice_for(voice, language)

        unique_lines, index_map, _ = _dedupe_edge_lines(lines, selected_voice, rate, pitch)
        first = Path(output_paths[0])
        first.parent.mkdir(parents=True, exist_ok=True)
        use_mock = _using_mock_edge_tts()
        fast_active = not use_mock and edge_fast_enabled()

        # Per unique line: (audio_bytes, best_boundary_events, duration_seconds)
        unique_data: list[tuple[bytes, list[tuple[int, int, str]], float]] = []
        if use_mock:
            for idx, u_text in enumerate(unique_lines):
                tmp_clip = first.with_name(f'{first.stem}.sub{idx}{first.suffix}')
                try:
                    events = await self._request(
                        u_text, selected_voice, tmp_clip,
                        word_boundaries=True, rate=rate, pitch=pitch, on_rate_limited=on_rate_limited,
                    )
                    raw = tmp_clip.read_bytes()
                finally:
                    tmp_clip.unlink(missing_ok=True)
                unique_data.append((raw, events, _mp3_bytes_duration_seconds(raw)))
        elif fast_active:
            want_word_boundaries = not selected_voice.lower().startswith('km-')

            async def _run_unique_fast(u_text: str) -> tuple[bytes, list[tuple[int, int, str]], float]:
                audio_bytes, sent_events, word_events = await asyncio.wait_for(
                    _synthesize_chunked_turn_fast(
                        u_text, selected_voice, rate=rate, pitch=pitch,
                        sentence_boundary=True, word_boundary=want_word_boundaries,
                        max_chunk_chars=max_chunk_chars, on_rate_limited=on_rate_limited,
                    ),
                    _EDGE_FAST_TOTAL_TIMEOUT,
                )
                events = word_events or sent_events
                return audio_bytes, events, _mp3_bytes_duration_seconds(audio_bytes)

            unique_data = list(await asyncio.gather(*(_run_unique_fast(u) for u in unique_lines)))
        else:
            proxy = edge_proxies.next()
            want_word_boundaries = not selected_voice.lower().startswith('km-')
            client = _edge_wss_client(proxy, word_boundary=want_word_boundaries)
            sem = asyncio.Semaphore(EDGE_MAX_CHUNK_CONCURRENCY)

            async def _run_unique(u_text: str) -> tuple[bytes, list[tuple[int, int, str]], float]:
                async with sem:
                    audio_bytes, sent_events, word_events = await _synthesize_chunked_turn(
                        client, u_text, selected_voice,
                        rate=rate, pitch=pitch, max_chunk_chars=max_chunk_chars,
                        timeout=EDGE_BATCH_TIMEOUT,
                    )
                    events = word_events or sent_events
                    return audio_bytes, events, _mp3_bytes_duration_seconds(audio_bytes)

            unique_data = list(await asyncio.gather(*(_run_unique(u) for u in unique_lines)))

        if normalize_loudness and not use_mock:
            async def _norm_entry(
                idx: int, entry: tuple[bytes, list[tuple[int, int, str]], float],
            ) -> tuple[bytes, list[tuple[int, int, str]], float]:
                raw, events, _ = entry
                tmp_norm = first.with_name(f'{first.stem}.snorm{idx}{first.suffix}')
                try:
                    tmp_norm.write_bytes(raw)
                    await asyncio.to_thread(_normalize_mp3_loudness, tmp_norm, target_lufs=target_lufs)
                    norm_bytes = tmp_norm.read_bytes()
                finally:
                    tmp_norm.unlink(missing_ok=True)
                return norm_bytes, events, _mp3_bytes_duration_seconds(norm_bytes)

            unique_data = list(await asyncio.gather(*(
                _norm_entry(i, entry) for i, entry in enumerate(unique_data)
            )))

        clips: list[dict] = []
        srt_entries: list[tuple[str, list[tuple[int, int, str]], float]] = []
        for orig_idx, (line, output_path) in enumerate(zip(lines, output_paths)):
            raw, events, dur = unique_data[index_map[orig_idx]]
            Path(output_path).parent.mkdir(parents=True, exist_ok=True)
            Path(output_path).write_bytes(raw)
            if not _audio_has_sound(output_path):
                for p in output_paths:
                    Path(p).unlink(missing_ok=True)
                raise SpeechUnavailableError(
                    f'Edge TTS produced no audible audio for {language} ({selected_voice}).'
                )
            clips.append({
                'provider': 'Edge TTS',
                'voice': selected_voice,
                'text': line,
                'output': output_path,
                'status': 'ok',
            })
            srt_entries.append((line, events, dur))

        return clips, _build_srt(srt_entries)


def reset_edge_request_state() -> None:
    """Forget the shared cooldown, proxy rotation, egress pool, WSS clients, and voices lacking word timings (tests)."""
    edge_cooldown.reset()
    edge_proxies.reset()
    _EDGE_WSS_CLIENTS.clear()
    _VOICES_WITHOUT_WORD_TIMINGS.clear()
    _unaligned_streak.clear()
    try:
        from . import edge_egress

        edge_egress.reset_egress_pool(clear_disk=False)
    except Exception:  # noqa: BLE001
        pass
    try:
        from . import edge_fast

        edge_fast.reset_fast_edge_state()
    except Exception:  # noqa: BLE001
        pass


# ---------------------------------------------------------------------------
# Speaker detection (stub)
# ---------------------------------------------------------------------------

class SpeakerDetector(SpeakerDetectionProvider):
    def detect(self, segments: list[dict]) -> list[dict]:
        for index, segment in enumerate(segments):
            segment['speaker'] = segment.get('speaker') or f'Speaker {index + 1}'
        return segments


# ---------------------------------------------------------------------------
# Provider availability helpers (used by the /api/providers endpoint)
# ---------------------------------------------------------------------------

def get_provider_status() -> list[dict]:
    """Return a summary of all available providers and their modes."""
    import importlib.util

    whisper_ok = importlib.util.find_spec('faster_whisper') is not None
    argos_ok = _argos_available()
    edge_ok = importlib.util.find_spec('edge_tts') is not None
    edge_warp_ok = edge_ok and importlib.util.find_spec('aiohttp_socks') is not None
    try:
        from . import qwen_local

        qwen_ok = qwen_local.is_installed()
    except Exception:
        qwen_ok = False
    try:
        from . import nllb_local

        nllb_ok = nllb_local.is_installed()
    except Exception:
        nllb_ok = False
    try:
        from . import voxcpm_local, voxcpm_onnx

        voxcpm_ok = voxcpm_local.is_installed()
        voxcpm_onnx_ok = voxcpm_onnx.is_installed()
    except Exception:
        voxcpm_ok = False
        voxcpm_onnx_ok = False
    try:
        from . import demucs_local

        # Separation needs both the model and the package, so report ready only with both.
        demucs_ok = demucs_local.is_installed() and importlib.util.find_spec('demucs') is not None
    except Exception:
        demucs_ok = False

    return [
        {
            'id': 'whisper',
            'name': 'Faster-Whisper',
            'mode': 'LOCAL AI',
            'connected': whisper_ok,
            'primary': True,
            'fallback': False,
        },
        {
            'id': 'qwen',
            'name': 'Qwen3 4B (translation)',
            'mode': 'LOCAL AI',
            'connected': qwen_ok,
            'primary': qwen_ok,
            'fallback': False,
        },
        {
            'id': 'nllb',
            'name': 'NLLB-200 600M (translation)',
            'mode': 'LOCAL AI',
            'connected': nllb_ok,
            'primary': False,
            'fallback': nllb_ok,
        },
        {
            'id': 'argos_translate',
            'name': 'Argos Translate',
            'mode': 'LOCAL AI',
            'connected': argos_ok,
            'primary': argos_ok,
            'fallback': False,
        },
        {
            'id': 'google_translate',
            'name': 'Google Translate',
            'mode': 'FREE ONLINE',
            'connected': True,
            'primary': not argos_ok,
            'fallback': argos_ok,
        },
        {
            'id': 'gemini',
            'name': 'Google Gemini (translation, TTS)',
            'mode': 'PAID API',
            'connected': GeminiTranslationProvider.is_available(),
            'primary': False,
            'fallback': GeminiTranslationProvider.is_available(),
        },
        {
            'id': 'openai',
            'name': 'OpenAI (translation, TTS)',
            'mode': 'PAID API',
            'connected': OpenAITranslationProvider.is_available(),
            'primary': False,
            'fallback': OpenAITranslationProvider.is_available(),
        },
        {
            'id': 'codecraft',
            'name': 'CodeCraft (translation, free tier)',
            'mode': 'FREE ONLINE',
            'connected': CodeCraftTranslationProvider.is_available(),
            'primary': False,
            'fallback': CodeCraftTranslationProvider.is_available(),
        },
        {
            'id': 'custom',
            'name': 'Custom API (translation)',
            'mode': 'CUSTOM API',
            'connected': CustomAPITranslationProvider.is_available(),
            'primary': False,
            'fallback': CustomAPITranslationProvider.is_available(),
        },
        {
            'id': 'web_gemini',
            'name': 'Web Gemini Chat (Free Copy / Paste)',
            'mode': 'FREE ONLINE',
            'connected': True,
            'primary': False,
            'fallback': False,
        },
        {
            'id': 'speaker-diarization',
            'name': 'Speaker Detection',
            'mode': 'LOCAL AI',
            'connected': importlib.util.find_spec('resemblyzer') is not None,
            'primary': False,
            'fallback': False,
        },
        {
            'id': 'demucs',
            'name': 'Demucs 4-stem Studio (audio separation)',
            'mode': 'LOCAL AI',
            'connected': demucs_ok,
            'primary': False,
            'fallback': False,
        },
        {
            'id': 'edge_tts',
            'name': 'Edge TTS',
            'mode': 'FREE ONLINE',
            'connected': edge_ok,
            'primary': True,
            'fallback': False,
        },
        {
            'id': 'edge_warp',
            'name': 'Edge TTS (WARP)',
            'mode': 'FREE ONLINE',
            'connected': edge_warp_ok,
            'primary': False,
            'fallback': False,
        },
        {
            'id': 'voxcpm2',
            'name': 'VoxCPM2 (offline, English & Khmer, Apache-2.0)',
            'mode': 'LOCAL AI',
            'connected': voxcpm_ok,
            'primary': False,
            'fallback': voxcpm_ok,
        },
        {
            'id': 'voxcpm_onnx',
            'name': 'VoxCPM2 ONNX 4-bit Fast (offline, English & Khmer, Apache-2.0)',
            'mode': 'LOCAL AI',
            'connected': voxcpm_onnx_ok,
            'primary': False,
            'fallback': voxcpm_onnx_ok,
        },
    ]
