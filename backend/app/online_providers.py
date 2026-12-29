"""Online AI provider clients: Google Gemini TTS and the OpenAI API.

Both clients are backend-only: API keys come from the secure key manager and
are never sent to the browser. All calls use the standard library (urllib) so
no extra HTTP dependency is added.

Provider capability tables live here — the UI renders what the tables say and
never pretends an unsupported control works:
- Gemini TTS: natural-language style control ✓, fixed prebuilt voices,
  Khmer is NOT in the officially supported language list.
- OpenAI TTS (gpt-4o-mini-tts): steerable `instructions` ✓; the legacy
  tts-1/tts-1-hd models have no emotion control.
"""
from __future__ import annotations

import base64
import json
import logging
import os
import re
import ssl
import threading
import time
import urllib.error
import urllib.request
import wave
from functools import lru_cache

logger = logging.getLogger(__name__)

GEMINI_BASE = 'https://generativelanguage.googleapis.com/v1beta'
OPENAI_BASE = 'https://api.openai.com/v1'
# CodeCraft is an OpenAI-compatible aggregator with a free monthly token tier
# (1M tokens/month, no card). Translation only: it exposes no speech endpoint.
CODECRAFT_BASE = 'https://codecraftapi.com/v1'

# Cloudflare fronts some providers and rejects the stdlib's default
# `Python-urllib/3.x` signature with "error code: 1010" (HTTP 403) before the
# request is ever authenticated, so every online call identifies the app. An
# honest product name is enough; no need to impersonate a browser.
ONLINE_USER_AGENT = 'DubVibe/0.1.0'

GEMINI_DEFAULT_MODEL = 'gemini-2.5-flash-preview-tts'
OPENAI_DEFAULT_MODEL = 'gpt-4o-mini-tts'
# Text model used for translation. `gemini-flash-latest` is Google's rolling alias
# for the current Flash model, so it does not age out the way a pinned name does
# (gemini-2.5-flash already answers 404 "no longer available to new users").
# Not every listed model answers reliably, so gemini_chat tries a short chain and
# caches the first one that works.
GEMINI_DEFAULT_CHAT_MODEL = 'gemini-flash-latest'
OPENAI_DEFAULT_CHAT_MODEL = 'gpt-4o-mini'
# Cheap, strong multilingual chat model from the CodeCraft catalog. Model names
# are retired over time, so codecraft_chat falls back to another listed chat
# model on a 404 instead of failing the translation run.
CODECRAFT_DEFAULT_CHAT_MODEL = 'deepseek-v4-flash-0731'
# One subtitle line does not need more than this; a slow model is skipped instead
# of stalling the whole translation run.
_GEMINI_TEXT_ATTEMPT_TIMEOUT = 20
# Free-tier quota is per model (20 requests/day each), so a wider spread of models
# buys more usable capacity; the cap keeps a fully-exhausted key from spinning.
_GEMINI_TEXT_MAX_ATTEMPTS = 6
# Retries for a transient 429/5xx on the SAME model (a brief Gemini outage should
# not blacklist a healthy model or fail the line).
_GEMINI_TEXT_TRANSIENT_RETRIES = 2
# After a full sweep hits quota on every model, skip Gemini for this long so the
# rest of the run falls back immediately instead of re-probing every line.
_GEMINI_QUOTA_COOLDOWN_SECONDS = 600.0
# A sweep that fails for another reason (a key restricted to models it cannot use,
# a 400 on every name, …) would otherwise repeat on every single subtitle line.
# Park the key for a shorter while; the fallback engine covers the run meanwhile.
_GEMINI_SWEEP_COOLDOWN_SECONDS = 120.0
# A 402 (no allowance / billing) will not fix itself mid-run, so an OpenAI-style
# provider that answers it is parked for a while: without this, every subtitle
# line repeats the same failed request and the run crawls.
_BILLING_COOLDOWN_SECONDS = 600.0
# provider -> time.monotonic() before which calls are skipped.
_billing_blocked_until: dict[str, float] = {}
# key -> time.monotonic() before which Gemini text is not worth trying.
_gemini_quota_blocked_until: dict[str, float] = {}
# key -> model that answered successfully, so later lines skip the probing.
_gemini_text_model_cache: dict[str, str] = {}
# key -> models that timed out or 404'd, skipped once measured.
_gemini_dead_models: dict[str, set[str]] = {}
# key -> (expiry, text-capable model names). Without this every translated line
# pays an extra GET /models just to learn that the catalog did not change —
# doubling the request count against a per-minute limit.
_gemini_catalog_cache: dict[str, tuple[float, list[str]]] = {}
_GEMINI_CATALOG_TTL_SECONDS = 600.0

# CodeCraft (OpenAI-compatible) keeps the same three facts, per key fingerprint:
# the model that last worked, the models this key rejected, and a short-lived
# copy of the catalog so a subtitle line does not re-fetch /models every time.
_codecraft_model_cache: dict[str, str] = {}
_codecraft_dead_models: dict[str, set[str]] = {}
_codecraft_catalog_cache: dict[str, tuple[float, list[str]]] = {}
_CODECRAFT_CATALOG_TTL_SECONDS = 600.0
# Model names retire without notice, so a line walks a few alternatives. Bounded
# on purpose: a fully broken catalog must not turn one line into 30 requests.
_CODECRAFT_MAX_MODEL_ATTEMPTS = 5
# The catalog publishes no prices, so fallbacks prefer these name families: they
# are the cheap/fast variants, and a fallback must not pick an Opus-class model.
# Matched as whole hyphen/dot-separated tokens: "gemini-3.1-pro" must not count as
# "mini", which substring matching got wrong.
_CODECRAFT_CHEAP_MARKERS = frozenset({'flash', 'mini', 'turbo', 'lite', 'small', 'nano', '2b'})
_CODECRAFT_EXPENSIVE_MARKERS = frozenset({'opus', 'pro', 'max', 'ultra'})


def _model_cache_path():
    """Where the working translation model is remembered between app starts.

    Probing costs ~40 s on a key whose newest models hang, so the winner is saved
    and reloaded: the first translated line after a restart goes straight to it.
    Failures to read or write are ignored — this is a speed-up, not a requirement.
    """
    from pathlib import Path

    from .providers import get_storage_dir

    return Path(get_storage_dir('data')) / 'translation-models.json'


def _model_cache_key(key: str) -> str:
    """Fingerprint of the API key (never the key itself) for the on-disk cache."""
    import hashlib

    return hashlib.sha256(str(key or '').encode('utf-8')).hexdigest()[:16]


_MODEL_CACHE_LOCK = threading.Lock()


def _load_model_cache() -> None:
    import json

    with _MODEL_CACHE_LOCK:
        try:
            raw = json.loads(_model_cache_path().read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        for cache_key, model in raw.items():
            if not (isinstance(cache_key, str) and isinstance(model, str) and model):
                continue
            if cache_key.startswith('codecraft:'):
                # Namespaced so a CodeCraft model name is never handed to Gemini.
                _codecraft_model_cache.setdefault(cache_key.split(':', 1)[1], model)
            else:
                _gemini_text_model_cache.setdefault(cache_key, model)


def _save_model_cache(cache_key: str, model: str) -> None:
    """Remember a working model for this key; best-effort atomic write."""
    import json

    with _MODEL_CACHE_LOCK:
        try:
            path = _model_cache_path()
            try:
                raw = json.loads(path.read_text(encoding='utf-8'))
                if not isinstance(raw, dict):
                    raw = {}
            except (OSError, ValueError):
                raw = {}
            raw[cache_key] = model
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp_path = path.with_suffix('.tmp')
            tmp_path.write_text(json.dumps(raw, indent=2), encoding='utf-8')
            tmp_path.replace(path)
        except OSError:
            pass


_load_model_cache()


def _model_rank(name: str) -> tuple[int, int, int]:
    """Sort key for model names: newest version first, stable builds preferred."""
    match = re.search(r'(\d+)\.(\d+)', name)
    major, minor = (int(match.group(1)), int(match.group(2))) if match else (0, 0)
    stable = 0 if any(tag in name.lower() for tag in ('preview', 'exp', 'lite', 'latest')) else 1
    return (major, minor, stable)


def _newest(names: list[str], preferred: str | None = None) -> str | None:
    if preferred and preferred in names:
        return preferred
    if not names:
        return None
    return sorted(names, key=_model_rank, reverse=True)[0]


def gemini_text_model_catalog(key: str) -> list[str]:
    """Text-capable Gemini models for this key, cached for a few minutes.

    Every translated line needs the candidate list; listing it live per line
    doubles the request count (and free-tier quota is counted per request), so
    the catalog is reused like CodeCraft's.
    """
    cache_key = _model_cache_key(key)
    cached = _gemini_catalog_cache.get(cache_key)
    if cached is not None and cached[0] > time.monotonic():
        return cached[1]
    try:
        listed = gemini_list_chat_models(key)
    except Exception:
        return []
    if listed:
        _gemini_catalog_cache[cache_key] = (
            time.monotonic() + _GEMINI_CATALOG_TTL_SECONDS, listed
        )
    return listed


def gemini_text_model_candidates(key: str, preferred: str = GEMINI_DEFAULT_CHAT_MODEL,
                                 prefer_requested: bool = False) -> list[str]:
    """Models to try for translation, best guess first.

    Order: the model that already worked for this key, then the newest concrete
    models, then the requested (possibly alias) name. Attempts are capped so a run
    degrades gracefully instead of hanging on one unlucky model.

    ``prefer_requested`` puts the explicitly configured model first (the user
    picked it in settings, so it must be the one actually used while it works);
    the rest of the list stays as the fallback sweep.
    """
    candidates: list[str] = []

    def add(name: str | None) -> None:
        if name and name not in candidates:
            candidates.append(name)

    dead = _gemini_dead_models.get(key, set())
    if prefer_requested and preferred not in dead:
        add(preferred)
    else:
        add(_gemini_text_model_cache.get(_model_cache_key(key)))
    listed = gemini_text_model_catalog(key)
    concrete = [name for name in listed if 'latest' not in name.lower() and name not in dead]
    for name in sorted(concrete, key=_model_rank, reverse=True):
        add(name)
    add(preferred)
    for name in listed:
        if name not in dead:
            add(name)
    return candidates[:_GEMINI_TEXT_MAX_ATTEMPTS]

# Prebuilt Gemini TTS voices (name -> short style hint).
GEMINI_VOICES: dict[str, str] = {
    'Zephyr': 'Bright', 'Puck': 'Upbeat', 'Charon': 'Informative', 'Kore': 'Firm',
    'Fenrir': 'Excitable', 'Leda': 'Youthful', 'Orus': 'Firm', 'Aoede': 'Breezy',
    'Callirrhoe': 'Easy-going', 'Autonoe': 'Bright', 'Enceladus': 'Breathy',
    'Iapetus': 'Clear', 'Umbriel': 'Easy-going', 'Algieba': 'Smooth',
    'Despina': 'Smooth', 'Erinome': 'Clear', 'Algenib': 'Gravelly',
    'Rasalgethi': 'Informative', 'Laomedeia': 'Upbeat', 'Achernar': 'Soft',
    'Alnilam': 'Firm', 'Schedar': 'Even', 'Gacrux': 'Mature',
    'Pulcherrima': 'Forward', 'Achird': 'Friendly', 'Zubenelgenubi': 'Casual',
    'Vindemiatrix': 'Gentle', 'Sadachbia': 'Lively', 'Sadaltager': 'Knowledgeable',
    'Sulafat': 'Warm',
}

OPENAI_VOICES: dict[str, str] = {
    'alloy': 'Neutral', 'ash': 'Neutral', 'ballad': 'Warm', 'coral': 'Warm',
    'echo': 'Calm', 'fable': 'Expressive', 'onyx': 'Deep', 'nova': 'Bright',
    'sage': 'Balanced', 'shimmer': 'Soft',
}

# Officially supported TTS languages (ISO 639-1). Khmer (km) is not in the
# official Gemini TTS language list and OpenAI does not guarantee it either —
# the capability table keeps this honest instead of guessing.
GEMINI_TTS_LANGUAGES = {'en', 'es', 'fr', 'de', 'hi', 'id', 'it', 'ja', 'ko', 'pt', 'ru', 'ar', 'th', 'vi'}
OPENAI_TTS_LANGUAGES = {'en', 'es', 'fr', 'de', 'hi', 'id', 'it', 'ja', 'ko', 'pl', 'pt', 'ru', 'nl', 'th', 'vi', 'zh'}

EMOTIONS = [
    'Auto', 'Neutral', 'Happy', 'Sad', 'Angry', 'Fearful', 'Excited', 'Surprised',
    'Disgusted', 'Romantic', 'Confident', 'Nervous', 'Calm', 'Serious', 'Sarcastic',
    'Whisper', 'Shout', 'Crying', 'Laughing',
]


def _auth_headers(url: str, key: str, force_auth: bool = False) -> dict[str, str]:
    """Request headers with the provider's auth in the place it expects it.

    Gemini takes its key in the query string (the callers append it), while every
    OpenAI and CodeCraft endpoint requires an `Authorization: Bearer <key>` header.
    Without it those calls fail with 401. ``force_auth`` does the same for a
    user-configured (custom) base URL, which cannot be recognised by prefix.
    """
    headers = {'Content-Type': 'application/json', 'User-Agent': ONLINE_USER_AGENT}
    if force_auth or url.startswith((OPENAI_BASE, CODECRAFT_BASE)):
        if key:
            headers['Authorization'] = f'Bearer {key}'
    return headers


@lru_cache(maxsize=1)
def _ssl_context() -> ssl.SSLContext:
    """TLS context shared by every online provider.

    Uses the OS trust store (on Windows that includes the machine and user
    ROOT/CA stores). Corporate networks often terminate HTTPS with a firewall
    that re-signs traffic using a private CA (FortiGate, Zscaler, Palo Alto...).
    That CA has to be trusted by the OS, or supplied explicitly through
    ``DUBVIBE_CA_BUNDLE`` (a PEM file). Verification is never disabled here.
    """
    context = ssl.create_default_context()
    extra = (
        os.environ.get('DUBVIBE_CA_BUNDLE')
        or os.environ.get('REQUESTS_CA_BUNDLE')
        or os.environ.get('SSL_CERT_FILE')
    )
    if extra:
        try:
            context.load_verify_locations(cafile=extra)
        except OSError as error:
            logger.warning('Ignoring CA bundle %s: %s', extra, error)
    return context


def _tls_error_hint(error: BaseException) -> str | None:
    """Human explanation for a certificate-verification failure, or None."""
    reason = getattr(error, 'reason', error)
    if isinstance(reason, ssl.SSLCertVerificationError) or 'CERTIFICATE_VERIFY_FAILED' in str(reason):
        return (
            'TLS certificate verification failed. On a corporate network a firewall '
            '(FortiGate, Zscaler, Palo Alto...) may be inspecting HTTPS with a private '
            'CA that Windows does not trust. Ask IT to install that root CA in Windows '
            '(or exempt this host from inspection), or set DUBVIBE_CA_BUNDLE to the CA '
            'PEM file and restart the app.'
        )
    return None


def _request_json(url: str, key: str, body: dict | None = None, timeout: int = 60,
                  force_auth: bool = False) -> dict:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode('utf-8') if body is not None else None,
        headers=_auth_headers(url, key, force_auth=force_auth),
        method='POST' if body is not None else 'GET',
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout, context=_ssl_context()) as response:
            return json.loads(response.read().decode('utf-8'))
    except urllib.error.HTTPError:
        # A real API response (401/429/...): the caller reads the status and body.
        raise
    except urllib.error.URLError as error:
        hint = _tls_error_hint(error)
        if hint:
            raise RuntimeError(f'{hint} ({getattr(error, "reason", error)})') from error
        raise


# ---------------------------------------------------------------------------
# Gemini
# ---------------------------------------------------------------------------

def gemini_list_models(key: str) -> list[str]:
    """Live TTS-capable model names from the Gemini API (never hard-coded)."""
    payload = _request_json(f'{GEMINI_BASE}/models?key={key}&pageSize=200', key)
    names = []
    for model in payload.get('models', []):
        name = str(model.get('name', '')).split('/')[-1]
        if 'tts' in name.lower():
            names.append(name)
    return sorted(names)


def gemini_capabilities(model: str) -> dict:
    return {
        'voices': [{'id': voice, 'style': style} for voice, style in GEMINI_VOICES.items()],
        'emotions': EMOTIONS[1:],  # Gemini follows natural-language style directions
        'style_control': True,
        'languages': sorted(GEMINI_TTS_LANGUAGES),
        'khmer_supported': False,  # not in the official language list
        'note': 'Style is directed with natural-language instructions; voices are fixed prebuilt names.',
    }


def gemini_synthesize(key: str, text: str, out_path: str, model: str = GEMINI_DEFAULT_MODEL,
                      voice: str = 'Kore', style_instruction: str | None = None) -> str:
    """Generate speech via Gemini TTS and write a 24 kHz WAV to out_path.

    A pinned model name can be retired by Google (a 404 "no longer available"), so
    that case retries once with the newest TTS model this key can actually use.
    """
    spoken = f'{style_instruction}: {text}' if style_instruction else text
    body = {
        'contents': [{'parts': [{'text': spoken}]}],
        'generationConfig': {
            'responseModalities': ['AUDIO'],
            'speechConfig': {'voiceConfig': {'prebuiltVoiceConfig': {'voiceName': voice}}},
        },
    }

    def request(model_name: str) -> dict:
        return _request_json(f'{GEMINI_BASE}/models/{model_name}:generateContent?key={key}',
                             key, body, timeout=180)

    try:
        payload = request(model)
    except urllib.error.HTTPError as error:
        if error.code != 404:
            raise
        fallback = _newest(gemini_list_models(key), model)
        if not fallback or fallback == model:
            raise
        model = fallback
        payload = request(model)

    candidates = payload.get('candidates') or []
    parts = candidates[0].get('content', {}).get('parts', []) if candidates else []
    audio_b64 = next((part.get('inlineData', {}).get('data') for part in parts if part.get('inlineData')), None)
    if not audio_b64:
        error = payload.get('error', {}).get('message') or payload.get('promptFeedback', {}).get('blockReason')
        raise RuntimeError(f'Gemini TTS returned no audio: {error or "unknown response"}')
    pcm = base64.b64decode(audio_b64)
    with wave.open(out_path, 'wb') as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(24000)
        wav_file.writeframes(pcm)
    return out_path


def gemini_test(key: str) -> dict:
    models = gemini_list_models(key)
    if not models:
        raise RuntimeError('No TTS-capable Gemini models are available for this key')
    return {'ok': True, 'models': models}


# --- Gemini text (translation / review) ------------------------------------

def gemini_list_chat_models(key: str) -> list[str]:
    """Text-capable Gemini models (the ones that can translate), never hard-coded."""
    payload = _request_json(f'{GEMINI_BASE}/models?key={key}&pageSize=200', key)
    names: list[str] = []
    for model in payload.get('models', []):
        name = str(model.get('name', '')).split('/')[-1]
        lowered = name.lower()
        # Image/audio/embedding models cannot translate a subtitle line.
        if any(marker in lowered for marker in ('tts', 'embedding', 'image', 'imagen', 'veo', 'omni')):
            continue
        methods = model.get('supportedGenerationMethods') or []
        if methods and 'generateContent' not in methods:
            continue
        names.append(name)
    return sorted(names)


def _billing_block_remaining(provider: str, key: str = '') -> float:
    """Seconds left before this provider/key is worth calling again (0 when ready)."""
    now = time.monotonic()
    scoped = _billing_blocked_until.get(f'{provider}:{key}', 0.0) - now if key else 0.0
    bare = _billing_blocked_until.get(provider, 0.0) - now
    return max(scoped, bare)


def _park_billing_error(provider: str, error: urllib.error.HTTPError, label: str, key: str = '') -> RuntimeError:
    """Park a provider key that answered 402 so another stored key or fallback engine takes over."""
    slot = f'{provider}:{key}' if key else provider
    _billing_blocked_until[slot] = time.monotonic() + _BILLING_COOLDOWN_SECONDS
    return RuntimeError(
        f'{label} has no remaining allowance ({_http_error_detail(error)}). '
        f'Skipping {label} for {int(_BILLING_COOLDOWN_SECONDS // 60)} minutes so the '
        'fallback key or engine handles this line; top up and restart to use it again.'
    )


def _billing_parked(provider: str, label: str, key: str = '') -> RuntimeError | None:
    """Fast-fail before the network when this key/provider is still parked."""
    if _billing_block_remaining(provider, key) > 0:
        return RuntimeError(
            f'{label} has no remaining allowance (last call returned HTTP 402); '
            'using the fallback engine.'
        )
    return None


def _clear_billing_block(provider: str, key: str = '') -> None:
    """A successful call proves the allowance is back; stop skipping this key/provider."""
    if key:
        _billing_blocked_until.pop(f'{provider}:{key}', None)
    _billing_blocked_until.pop(provider, None)


def _http_error_detail(error: urllib.error.HTTPError) -> str:
    """Short, human-readable reason from a Gemini/OpenAI error response."""
    try:
        raw = error.read().decode('utf-8', errors='replace')
    except Exception:
        return f'HTTP {error.code}'
    try:
        payload = json.loads(raw)
    except ValueError:
        payload = None
    message = ''
    if isinstance(payload, dict):
        error_field = payload.get('error')
        if isinstance(error_field, dict):
            message = str(error_field.get('message') or '').strip()
    if not message:
        # Edge proxies (Cloudflare) answer with a bare `type` URL or plain text
        # instead of an API error object, so keep the raw text as a fallback.
        message = raw.strip()
    message = ' '.join(message.split())
    if 'cloudflare' in message.lower():
        # Cloudflare bot rules answer with an error-1xxx documentation link
        # instead of an API error; say what it means rather than dumping the URL.
        return f'HTTP {error.code}: blocked by Cloudflare before the API saw the request'
    return f'HTTP {error.code}: {message[:200]}' if message else f'HTTP {error.code}'


# ---------------------------------------------------------------------------
# Live activity hooks (see backend/app/api_events.py)
# ---------------------------------------------------------------------------

def _live_start(node_id: str, provider: str, model: str, lines: int, hint: str) -> str:
    """Begin one live request (empty string when the bus is unavailable)."""
    try:
        from . import api_events

        return api_events.start(
            node_id, provider=provider, model=model, lines=lines, key_hint=hint,
        )
    except Exception:
        return ''


def _live_ok(request_id: str, meta: dict, model: str, started: float, usage: dict) -> None:
    """Record one answered request for the Live tab (never raises)."""
    if not request_id:
        return
    try:
        from . import api_events

        api_events.finish(
            request_id, str(meta.get('node_id') or 'legacy:gemini'), ok=True,
            provider='gemini', model=model, lines=int(meta.get('lines') or 0),
            latency_ms=int((time.monotonic() - started) * 1000),
            prompt_tokens=int(usage.get('promptTokenCount') or 0),
            output_tokens=int(usage.get('candidatesTokenCount') or 0),
            thoughts_tokens=int(usage.get('thoughtsTokenCount') or 0),
            key_hint=str(meta.get('key_hint') or ''),
        )
    except Exception:
        pass


def _live_fail(request_id: str, meta: dict, model: str, started: float, *,
               http_status: int = 0, error: object = '', retry: bool = False) -> None:
    """Record one failed request for the Live tab (never raises)."""
    if not request_id:
        return
    try:
        from . import api_events

        api_events.finish(
            request_id, str(meta.get('node_id') or 'legacy:gemini'), ok=False,
            provider='gemini', model=model, lines=int(meta.get('lines') or 0),
            latency_ms=int((time.monotonic() - started) * 1000),
            http_status=http_status, error=error, retry=retry,
            key_hint=str(meta.get('key_hint') or ''),
        )
    except Exception:
        pass


def gemini_chat(key: str, messages: list[dict], model: str = GEMINI_DEFAULT_CHAT_MODEL,
                timeout: int = 90, generation_config: dict | None = None,
                system_instruction: str | None = None,
                want_usage: bool = False,
                prefer_requested: bool = False,
                api_meta: dict | None = None) -> str | tuple[str, dict]:
    """One-shot text completion via generateContent.

    Used for translation (and the optional translation review); the TTS path stays
    on `gemini_synthesize`, which asks for audio instead of text. A retired model
    name (404) retries once with the newest text model the key can use.

    ``system_instruction`` replaces the system turns taken from ``messages`` (set
    once per request, never repeated inside ``contents``); ``generation_config``
    is passed through verbatim (temperature, thinkingConfig, maxOutputTokens).
    ``want_usage`` returns ``(text, meta)`` where meta carries ``usage`` and
    ``finish_reason`` so the caller can log tokens and detect truncation.
    """
    system = (system_instruction or '\n'.join(
        str(message.get('content') or '') for message in messages
        if message.get('role') == 'system')).strip()
    contents = [
        {
            'role': 'model' if message.get('role') == 'assistant' else 'user',
            'parts': [{'text': str(message.get('content') or '')}],
        }
        for message in messages
        if message.get('role') != 'system'
    ]
    # Two model-specific fallbacks, both triggered by a 400 and both keeping the
    # same single request path:
    #   * some models reject a separate system instruction ("Developer instruction
    #     is not enabled for this model") -> fold it into the first user turn;
    #   * some reject thinkingConfig.thinkingBudget 0 ("Thinking is not enabled
    #     for this model") -> send the request without it.
    inline_system = False
    strip_thinking = False

    def request(model_name: str) -> dict:
        # A short per-attempt timeout keeps one slow model from stalling the run.
        config = dict(generation_config or {})
        if strip_thinking:
            config.pop('thinkingConfig', None)
        request_contents = [dict(entry) for entry in contents]
        request_body: dict = {'contents': request_contents}
        if system and inline_system:
            if request_contents:
                first = dict(request_contents[0])
                first['parts'] = [{'text': system}] + list(first.get('parts') or [])
                request_contents[0] = first
            else:
                request_contents.append({'role': 'user', 'parts': [{'text': system}]})
        elif system:
            request_body['systemInstruction'] = {'parts': [{'text': system}]}
        if config:
            request_body['generationConfig'] = config
        return _request_json(f'{GEMINI_BASE}/models/{model_name}:generateContent?key={key}',
                             key, request_body, timeout=min(timeout, _GEMINI_TEXT_ATTEMPT_TIMEOUT))

    last_error: Exception | None = None
    payload: dict | None = None
    cache_key = _model_cache_key(key)
    dead = _gemini_dead_models.setdefault(key, set())

    blocked_until = _gemini_quota_blocked_until.get(cache_key, 0.0)
    if time.monotonic() < blocked_until:
        # A recent sweep failed on every model (daily quota or model/key errors),
        # so fail fast: the caller's fallback engine handles this line instead of
        # spending another handful of requests on the same dead end.
        raise RuntimeError(
            'Gemini is not usable for this key right now (quota exhausted or every '
            'model refused). Using the fallback engine.'
        )

    quota_hits = 0
    attempted = 0
    meta = api_meta or {}
    node_id = str(meta.get('node_id') or 'legacy:gemini')
    batch_lines = int(meta.get('lines') or 0)
    hint = str(meta.get('key_hint') or '')
    for model_name in gemini_text_model_candidates(key, model, prefer_requested=prefer_requested):
        attempted += 1
        # Reset per-model 400 fallback flags so quirks of one model never leak onto the next.
        inline_system = False
        strip_thinking = False
        for attempt in range(_GEMINI_TEXT_TRANSIENT_RETRIES + 1):
            started = time.monotonic()
            rid = _live_start(node_id, 'gemini', model_name, batch_lines, hint)
            try:
                payload = request(model_name)
            except urllib.error.HTTPError as error:
                # Read the body once: _http_error_detail consumes the stream.
                detail = _http_error_detail(error)
                last_error = RuntimeError(detail)
                _live_fail(rid, meta, model_name, started, http_status=error.code, error=detail,
                           retry=error.code in (404, 429) or 500 <= error.code < 600)
                if error.code == 400 and not inline_system and 'instruction' in detail.lower():
                    # Retry this model with the instruction folded into the turn.
                    inline_system = True
                    continue
                if error.code == 400 and not strip_thinking and 'thinking' in detail.lower():
                    # Retry this model without thinkingConfig.
                    strip_thinking = True
                    continue
                if error.code == 404:
                    # Retired model: never try it again for this key.
                    dead.add(model_name)
                    _gemini_text_model_cache.pop(cache_key, None)
                    break
                if error.code == 429:
                    # Free-tier quota is per model ("limit: 20 ... retry in 21h").
                    # Retrying would waste the run, so switch to another model now.
                    quota_hits += 1
                    dead.add(model_name)
                    _gemini_text_model_cache.pop(cache_key, None)
                    break
                if 500 <= error.code < 600:
                    # Transient server error: retry this model, and do NOT
                    # blacklist it (a short outage must not poison the cache).
                    if attempt < _GEMINI_TEXT_TRANSIENT_RETRIES:
                        time.sleep(1.0 + attempt)
                        continue
                    break
                # Any other client error: try the next model rather than fail.
                break
            except (TimeoutError, OSError) as error:
                # Unresponsive model: skip it for this process, try the next one.
                last_error = error
                _live_fail(rid, meta, model_name, started, error=str(error), retry=True)
                dead.add(model_name)
                _gemini_text_model_cache.pop(cache_key, None)
                break
            else:
                usage = payload.get('usageMetadata') or {}
                _live_ok(rid, meta, model_name, started, usage)
                # Only touch the cache file when the winning model changed: a
                # rewrite per subtitle line is pointless disk churn with four
                # translation threads running.
                if _gemini_text_model_cache.get(cache_key) != model_name:
                    _gemini_text_model_cache[cache_key] = model_name
                    _save_model_cache(cache_key, model_name)
                dead.discard(model_name)
                _gemini_quota_blocked_until.pop(cache_key, None)
                break
        if payload is not None:
            break
    if payload is None:
        if attempted:
            # The whole candidate list failed. Re-probing on the next line would
            # repeat the same requests (up to a handful per subtitle line), so park
            # the key: a quota sweep cools down for longer than a model/key error.
            cooldown = (
                _GEMINI_QUOTA_COOLDOWN_SECONDS if quota_hits == attempted
                else _GEMINI_SWEEP_COOLDOWN_SECONDS
            )
            _gemini_quota_blocked_until[cache_key] = time.monotonic() + cooldown
        raise RuntimeError(f'Gemini returned no completion: {last_error or "no usable model"}')

    candidates = payload.get('candidates') or []
    if not candidates:
        error = payload.get('error', {}).get('message') or payload.get('promptFeedback', {}).get('blockReason')
        raise RuntimeError(f'Gemini returned no completion: {error or "unknown response"}')
    parts = candidates[0].get('content', {}).get('parts') or []
    text = ''.join(str(part.get('text') or '') for part in parts).strip()
    if not text:
        raise RuntimeError('Gemini returned an empty completion')
    if not want_usage:
        return text
    usage = payload.get('usageMetadata') or {}
    return text, {
        'usage': {
            'prompt_tokens': int(usage.get('promptTokenCount') or 0),
            'candidates_tokens': int(usage.get('candidatesTokenCount') or 0),
            'thoughts_tokens': int(usage.get('thoughtsTokenCount') or 0),
        },
        'finish_reason': str(candidates[0].get('finishReason') or ''),
        'model': model_name,
    }


def gemini_text_test(key: str) -> dict:
    models = gemini_list_chat_models(key)
    if not models:
        raise RuntimeError('No text-capable Gemini models are available for this key')
    return {'ok': True, 'models': models}


# ---------------------------------------------------------------------------
# OpenAI
# ---------------------------------------------------------------------------

def openai_list_models(key: str) -> list[str]:
    payload = _request_json(f'{OPENAI_BASE}/models', key)
    names = sorted(
        str(entry.get('id'))
        for entry in payload.get('data', [])
        if str(entry.get('id', '')).startswith('tts') or 'tts' in str(entry.get('id', ''))
    )
    return names


def openai_capabilities(model: str) -> dict:
    steerable = 'gpt-4o' in model  # gpt-4o-mini-tts follows instructions; tts-1 does not
    return {
        'voices': [{'id': voice, 'style': style} for voice, style in OPENAI_VOICES.items()],
        'emotions': EMOTIONS[1:] if steerable else ['Neutral'],
        'style_control': steerable,
        'languages': sorted(OPENAI_TTS_LANGUAGES),
        'khmer_supported': False,  # not officially documented
        'note': 'Emotion works through `instructions` on gpt-4o models; tts-1/tts-1-hd are fixed-voice.',
    }


def openai_synthesize(key: str, text: str, out_path: str, model: str = OPENAI_DEFAULT_MODEL,
                      voice: str = 'alloy', instructions: str | None = None,
                      speed: float = 1.0) -> str:
    body: dict = {'model': model, 'voice': voice, 'input': text, 'response_format': 'mp3', 'speed': speed}
    if instructions and 'gpt-4o' in model:
        body['instructions'] = instructions
    speech_url = f'{OPENAI_BASE}/audio/speech'
    request = urllib.request.Request(
        speech_url,
        data=json.dumps(body).encode('utf-8'),
        headers=_auth_headers(speech_url, key),
        method='POST',
    )
    try:
        with urllib.request.urlopen(request, timeout=180, context=_ssl_context()) as response:
            audio = response.read()
    except urllib.error.HTTPError as error:
        detail = error.read().decode('utf-8', errors='replace')[:300]
        raise RuntimeError(f'OpenAI TTS failed ({error.code}): {detail}') from error
    except urllib.error.URLError as error:
        hint = _tls_error_hint(error)
        if hint:
            raise RuntimeError(f'{hint} ({getattr(error, "reason", error)})') from error
        raise
    with open(out_path, 'wb') as audio_file:
        audio_file.write(audio)
    return out_path


def openai_chat(key: str, messages: list[dict], model: str = 'gpt-4o-mini', json_mode: bool = False,
                timeout: int = 90) -> str:
    body: dict = {'model': model, 'messages': messages}
    if json_mode:
        body['response_format'] = {'type': 'json_object'}
    parked = _billing_parked('openai', 'OpenAI', key)
    if parked is not None:
        raise parked
    try:
        payload = _request_json(f'{OPENAI_BASE}/chat/completions', key, body, timeout=timeout)
    except urllib.error.HTTPError as error:
        if error.code == 402:
            raise _park_billing_error('openai', error, 'OpenAI', key) from error
        raise
    _clear_billing_block('openai', key)
    try:
        return payload['choices'][0]['message']['content']
    except (KeyError, IndexError) as error:
        raise RuntimeError(f'OpenAI returned no completion: {json.dumps(payload)[:200]}') from error


def openai_test(key: str) -> dict:
    models = openai_list_models(key)
    if not models:
        raise RuntimeError('No TTS models are available for this OpenAI key')
    return {'ok': True, 'models': models}


def openai_text_test(key: str) -> dict:
    """Text (translation) is available with every OpenAI key; list chat models."""
    payload = _request_json(f'{OPENAI_BASE}/models', key)
    names = sorted(
        str(entry.get('id'))
        for entry in payload.get('data', [])
        if not str(entry.get('id', '')).startswith(('tts', 'whisper', 'dall-e', 'text-embedding'))
    )
    return {'ok': True, 'models': names or [OPENAI_DEFAULT_CHAT_MODEL]}


# ---------------------------------------------------------------------------
# CodeCraft (OpenAI-compatible, translation only)
# ---------------------------------------------------------------------------

def _codecraft_chat_entries(payload: dict) -> list[dict]:
    """Chat-capable model entries from a /models response."""
    entries = []
    for entry in payload.get('data', []) or []:
        model_id = str(entry.get('id') or '').strip()
        if not model_id:
            continue
        if str(entry.get('type') or 'chat').lower() != 'chat':
            continue
        if any(marker in model_id.lower() for marker in ('embedding', 'moderation')):
            continue
        entries.append(entry)
    return entries


def codecraft_list_models(key: str) -> list[str]:
    """Chat model ids this CodeCraft key can use (never hard-coded)."""
    payload = _request_json(f'{CODECRAFT_BASE}/models', key)
    return sorted(str(entry['id']) for entry in _codecraft_chat_entries(payload))


def _codecraft_ranked_models(payload: dict) -> list[str]:
    """Fallback order for the key's chat models.

    The live /v1/models payload carries no pricing (only id/object/owned_by), so
    price cannot decide the order. Cheap/fast model families go first instead of
    alphabetically first, because a retired default must not silently fall back
    to the most expensive model in the catalog. If the API ever exposes pricing,
    it takes priority over the name heuristics.
    """

    def rank(entry: dict) -> tuple[float, int, int, str]:
        pricing = entry.get('pricing') or {}
        try:
            price = float(pricing.get('input_per_1k') or 0.0)
        except (TypeError, ValueError):
            price = 0.0
        name = str(entry.get('id') or '')
        tokens = set(re.split(r'[^a-z0-9]+', name.lower()))
        cheap = 0 if tokens & _CODECRAFT_CHEAP_MARKERS else 1
        expensive = 1 if tokens & _CODECRAFT_EXPENSIVE_MARKERS else 0
        return (price, cheap, expensive, name.lower())

    return [str(entry['id']) for entry in sorted(_codecraft_chat_entries(payload), key=rank)]


def _codecraft_catalog(key: str) -> list[str]:
    """The key's chat models, cheapest first, cached briefly per key.

    Without the cache every subtitle line would pay an extra GET /models just to
    learn that nothing changed, doubling the request count against a 60/min limit.
    """
    cache_key = _model_cache_key(key)
    cached = _codecraft_catalog_cache.get(cache_key)
    if cached is not None and cached[0] > time.monotonic():
        return cached[1]
    try:
        payload = _request_json(f'{CODECRAFT_BASE}/models', key)
    except Exception:
        return []
    names = _codecraft_ranked_models(payload if isinstance(payload, dict) else {})
    if names:
        _codecraft_catalog_cache[cache_key] = (
            time.monotonic() + _CODECRAFT_CATALOG_TTL_SECONDS, names
        )
    return names


def codecraft_text_model_candidates(key: str, preferred: str | None = None) -> list[str]:
    """Models to try for one line: the last winner, then the default, then cheap."""

    cache_key = _model_cache_key(key)
    dead = _codecraft_dead_models.setdefault(cache_key, set())
    ordered = [_codecraft_model_cache.get(cache_key), preferred, *_codecraft_catalog(key)]
    candidates: list[str] = []
    for name in ordered:
        if not name or name in dead or name in candidates:
            continue
        candidates.append(name)
        if len(candidates) >= _CODECRAFT_MAX_MODEL_ATTEMPTS:
            break
    return candidates


def codecraft_chat(key: str, messages: list[dict], model: str = CODECRAFT_DEFAULT_CHAT_MODEL,
                   timeout: int = 90) -> str:
    """One-shot chat completion on the CodeCraft API (OpenAI-compatible shape).

    Model names retire without notice, so a line walks the key's catalog instead
    of trusting one name: the last model that worked, then the default, then the
    cheapest listed models. The walk is bounded, and two failures stop it early
    because another model cannot help:

    - 402: the account has no allowance, so every model answers the same; the
      engine is parked and the fallback engine takes the line.
    - 429: the limit applies to the key, not one model, so switching models only
      adds load.
    """
    parked = _billing_parked('codecraft', 'CodeCraft', key)
    if parked is not None:
        raise parked
    url = f'{CODECRAFT_BASE}/chat/completions'
    cache_key = _model_cache_key(key)
    dead = _codecraft_dead_models.setdefault(cache_key, set())
    last_error: Exception | None = None
    for candidate in codecraft_text_model_candidates(key, model):
        body = {'model': candidate, 'messages': messages}
        try:
            payload = _request_json(url, key, body, timeout=timeout)
        except urllib.error.HTTPError as error:
            if error.code == 402:
                # No allowance on this key: park this key so a second key or fallback engine takes over.
                raise _park_billing_error('codecraft', error, 'CodeCraft', key) from error
            last_error = RuntimeError(
                f'CodeCraft translation failed ({_http_error_detail(error)})'
            )
            if error.code == 429:
                raise last_error from error
            if error.code in (400, 403, 404):
                # This model is not usable with this key: never ask for it again.
                dead.add(candidate)
                _codecraft_model_cache.pop(cache_key, None)
            # 5xx: a server-side problem with this model; keep it for next time.
            continue
        except (TimeoutError, OSError) as error:
            # Unresponsive model: skip it for the rest of the process.
            last_error = error
            dead.add(candidate)
            _codecraft_model_cache.pop(cache_key, None)
            continue
        try:
            content = payload['choices'][0]['message']['content']
        except (KeyError, IndexError, TypeError):
            last_error = RuntimeError(
                f'CodeCraft returned no completion: {json.dumps(payload)[:200]}'
            )
            continue
        text = str(content or '').strip()
        if not text:
            last_error = RuntimeError(f'CodeCraft model "{candidate}" returned an empty completion')
            continue
        if _codecraft_model_cache.get(cache_key) != candidate:
            _codecraft_model_cache[cache_key] = candidate
            _save_model_cache(f'codecraft:{cache_key}', candidate)
        dead.discard(candidate)
        _clear_billing_block('codecraft', key)
        return text
    if last_error is not None:
        raise last_error
    raise RuntimeError(
        'No CodeCraft chat model could be used with this key. Restart the app to '
        're-probe the catalog, or choose another translation engine.'
    )


def codecraft_text_test(key: str) -> dict:
    """Live connection test for translation: list the key's chat models."""
    try:
        models = codecraft_list_models(key)
    except urllib.error.HTTPError as error:
        # A rejected key or a blocked client must read as an explanation, not as
        # "HTTP Error 403: Forbidden" with no clue which of the two it was.
        raise RuntimeError(f'CodeCraft rejected the request ({_http_error_detail(error)})') from error
    if not models:
        raise RuntimeError('No chat models are available for this CodeCraft key')
    return {'ok': True, 'models': models}
