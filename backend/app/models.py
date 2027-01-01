from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

ProviderMode = Literal['LOCAL AI', 'FREE ONLINE', 'PAID API', 'CUSTOM API']


class ProviderSettings(BaseModel):
    id: str
    name: str
    mode: ProviderMode
    connected: bool = True
    primary: bool = False
    fallback: bool = False


class ProjectRequest(BaseModel):
    name: str = Field(..., min_length=1)
    mode: Literal['EDIT', 'DUB'] = 'DUB'
    target_language: str = 'Khmer'
    glossary: str = ''


class ProjectSummary(BaseModel):
    id: str
    name: str
    mode: str
    status: str = 'Ready'
    progress: int = 0
    duration: str = '00:00:00'
    has_media: bool = False
    media_name: str | None = None
    media_resolution: str | None = None
    media_size: int | None = None


class WorkflowProgress(BaseModel):
    project_id: str
    stage: str
    progress: int
    message: str
    engine: str | None = None
    # Dub progress in lines, so the UI can show a real count instead of a bar:
    # lines finished, lines in the run, and how many of the finished ones were
    # served from saved audio (previous run or clip cache) rather than synthesized.
    completed_segments: int | None = None
    total_segments: int | None = None
    cached_segments: int | None = None
    # True while the voice engine asked for a pause (rate limit) and the dub is
    # backing off. It clears by itself when requests are accepted again.
    rate_limited: bool | None = None


class ProcessingRequest(BaseModel):
    project_id: str
    workflow: str = 'transcribe'
    target_language: str = 'Khmer'
    voice: str = 'Male Voice A'
    include_subtitles: bool = True
    burn_subtitles: bool = False
    preserve_original_audio: bool = True
    original_audio_volume: float = Field(default=0.25, ge=0.0, le=1.0)
    # Gain applied to the dubbed voice bus after per-phrase dynamic leveling.
    dub_voice_volume: float = Field(default=1.0, ge=0.1, le=3.0)
    # Movie-style ducking: original audio stays at full volume in gaps and dips
    # to original_audio_volume only while dubbed speech is playing.
    auto_duck: bool = True
    # Ducking engine: 'envelope' (timestamp gain envelope across dialogue spans,
    # default) or 'sidechain' (real-time waveform sidechain compression driven by
    # the dubbed voice bus).
    duck_mode: Literal['envelope', 'sidechain'] = 'envelope'
    # Optional lookahead safety limiter (alimiter=limit=0.92) before loudnorm to
    # prevent clipping transients on dense action/dialogue mixes.
    audio_limiter: bool = False
    # Optional per-run audio separation splitter override (None = use saved model setting).
    splitter_engine: Literal['auto', 'studio', 'light', 'demucs'] | None = None
    # Separated audio layers kept in the mix (the original dialogue layer is
    # always replaced by the dub when separation is available).
    keep_music: bool = True
    keep_sfx: bool = True
    # Preserved emotional vocalizations (screams, laughs, cries, gasps, sighs):
    # independent layer mixed under the dub without touching the dialogue bed.
    keep_nonverbal: bool = True
    nonverbal_volume: float = Field(default=1.0, ge=0.0, le=1.0)
    # Video chunking: length of each part in seconds (10 s – 2 h). None clears chunking.
    chunk_seconds: float | None = Field(default=None, ge=10, le=7200)
    # Export shape: one combined MP4, one MP4 per chunked part, or both.
    export_mode: Literal['single', 'parts', 'both'] = 'single'
    # Destination folder written to directly (no zip/downloads). None = default.
    export_folder: str | None = None
    # Optional custom filename stem when exporting multiple videos into one folder
    # (e.g. "part_01" -> "part_01_dubbed.mp4", "part_01.vtt", "part_01.srt").
    output_name: str | None = None
    # False when the browser will deliver the files itself (user picked a folder
    # via the directory picker), so the backend skips its own folder copy.
    deliver_to_folder: bool = True
    # Transcription quality options (movie dialogue).
    stt_provider: str = 'auto'           # auto | faster-whisper | sensevoice
    language: str | None = None          # None = auto-detect; else ISO code
    beam_size: int = Field(default=5, ge=1, le=10)
    word_timestamps: bool = True
    # Translation engine: which provider goes first (the chain still falls back).
    translation_provider: str = 'auto'   # auto | qwen | nllb | argos | google | gemini | openai | codecraft | gemini_web | web_gemini
    # Ignore both the saved translations on the segments and the translation
    # memory: every line goes to the engine again (used to force a fresh run).
    retranslate: bool = False
    # Per-run glossary override ("王明=វ៉ាង មីង" lines). None = use the project's own.
    glossary: str | None = None
    # Canvas design values from the preview: platform frame, background,
    # video transform and caption position/size. All normalised (never pixels).
    design: dict[str, Any] | None = None
    # Platform style: convert the export to a platform aspect ratio.
    # vertical = 9:16 (TikTok/Reels/Shorts), standard = 16:9 (YouTube/FB),
    # square = 1:1 (Instagram/FB feed). 'blur' fills the frame with a blurred
    # copy of the video and centers the original; 'crop' center-crops to fill.
    platform_style: Literal['original', 'vertical', 'standard', 'square'] = 'original'
    platform_fit: Literal['blur', 'crop'] = 'blur'
    # Voice engine + acting (movie dubbing).
    tts_provider: str = 'auto'           # auto | gemini | openai | edge | voxcpm2 | voxcpm_clone
    tts_model: str | None = None         # provider-specific TTS model
    voxcpm_steps: int | None = Field(default=None, ge=3, le=20)
    voxcpm_cfg: float | None = Field(default=None, ge=1.0, le=4.0)
    voxcpm_voice_prompt: str | None = None
    voxcpm_voice_lock: bool | None = None
    voxcpm_auto_unload: bool | None = None
    emotion: str = 'Auto'                # Auto = analyzed per line
    intensity: int = Field(default=70, ge=0, le=100)
    acting: bool = True                  # analyze context for acting directions
    openai_acting: bool = False          # use the OpenAI API for acting analysis
    openai_review: bool = False          # OpenAI quality pass over translations
    speed: float = Field(default=1.0, ge=0.5, le=2.0)
    # Transcription: off by default so Whisper's raw 1:1 segments and exact
    # timestamps are preserved. Set True to rejoin sentences Whisper cut in half
    # at a voice-activity boundary ("...giving him an" + "ominous aura.").
    merge_sentences: bool = False
    # Dub: off by default so each segment is synthesized 1:1 at its exact
    # timestamp. Set True to rejoin split sentences and speak consecutive lines
    # of the same speaker as one request.
    merge_lines: bool = False
    # Dub: when Edge TTS stays rate-limited after all its retries, move on to
    # another voice engine. Off by default — switching engines halfway through a
    # video changes the sound of every later line without the user asking for it.
    allow_tts_fallback: bool = False
    # Dub: when Edge TTS hits HTTP 403/429 or drops repeatedly, keep waiting with
    # progressive countdown pauses and auto-resume until all lines finish (or Cancel).
    smart_wait_on_rate_limit: bool = True
    # Timeline editing: update a segment's text/translation/timing, or split it.
    # Video cutting: cut_mode 'remove' deletes [start, end] from the video,
    # 'keep' keeps only [start, end]. Segments/dubs shift to match.
    cut_mode: Literal['remove', 'keep'] = 'remove'
    text: str | None = None
    translation: str | None = None
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, ge=0)
    at: float = Field(default=0, ge=0)
    text1: str = ''
    text2: str = ''
    translation1: str = ''
    translation2: str = ''


class SegmentUpdate(BaseModel):
    """PATCH /api/projects/{id}/segments/{sid} — all fields optional."""
    text: str | None = None
    translation: str | None = None
    start: float | None = Field(default=None, ge=0)
    end: float | None = Field(default=None, ge=0)
    gender: Literal['Male', 'Female'] | None = None
    leak_warning: bool | None = None


class VocalEventCorrection(BaseModel):
    """Manual Keep/Remove override for one detected vocalization event."""
    action: Literal['keep', 'remove']


class SegmentSplit(BaseModel):
    """POST /api/projects/{id}/segments/{sid}/split — time + both texts."""
    at: float = Field(..., ge=0)
    text1: str = ''
    text2: str = ''
    translation1: str = ''
    translation2: str = ''
