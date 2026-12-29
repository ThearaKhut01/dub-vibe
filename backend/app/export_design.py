"""Platform frame design: the numbers the preview uses, applied by FFmpeg.

The preview and the export must agree pixel for pixel, so both sides work from
the same normalised values (see ``frontend/src/store/useDesignStore.ts``):

- ``video.x`` / ``video.y``  centre offset, in frame widths/heights (-1..1)
- ``video.size``             video width as a fraction of the frame width
- ``video.rotation``         degrees
- ``subtitle.x`` / ``y``     0..1 inside the frame
- ``subtitle.size``          font size as a fraction of the frame height
- ``background.blur``        0..50 at a 720 px-wide frame; scaled by width/720

Everything here is a pure function so the filter graph can be tested without
running FFmpeg.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Iterable

# Target frames, identical to the preview's 9:16 / 16:9 / 1:1 boxes.
PLATFORM_FRAMES: dict[str, tuple[int, int]] = {
    'vertical': (1080, 1920),
    'standard': (1920, 1080),
    'square': (1080, 1080),
}

BACKGROUND_MODES = ('blur', 'color', 'gradient')
CAPTION_STYLES = (
    'default',
    'bold_pop',
    'karaoke',
    'typewriter',
    'one_word',
    'neon',
    'pop_3d',
    'gradient',
    'beast',
)
_HEX = re.compile(r'^#?[0-9a-fA-F]{6}$')


@dataclass(frozen=True)
class Design:
    platform: str = 'original'
    background_mode: str = 'blur'
    background_blur: float = 0.0
    background_color: str = '#0b1220'
    background_from: str = '#1e293b'
    background_to: str = '#0ea5e9'
    x: float = 0.0
    y: float = 0.0
    size: float = 1.0
    rotation: float = 0.0
    flip_h: bool = False
    flip_v: bool = False
    caption: bool = True
    caption_x: float = 0.5
    caption_y: float = 0.88
    caption_size: float = 0.06
    # 0 = the whole line in one cue; 1–12 = advance through the line in cues of
    # at most that many words.
    caption_words: int = 0
    caption_style: str = 'default'
    # A blurred rectangle over the frame, hiding subtitles or logos that are
    # burned into the source video.
    blur_enabled: bool = False
    blur_x: float = 0.05
    blur_y: float = 0.78
    blur_w: float = 0.9
    blur_h: float = 0.14
    blur_strength: float = 20.0
    # Custom brand/watermark text overlay (supports clear <-> blur + resize + drag).
    text_enabled: bool = False
    text_content: str = ''
    text_x: float = 0.5
    text_y: float = 0.10
    text_size: float = 0.045
    text_color: str = '#ffffff'
    text_opacity: float = 1.0
    text_blur: float = 0.0
    # Uploaded logo image overlay (PNG/JPG/WebP, supports clear <-> blur + resize + drag).
    logo_enabled: bool = False
    logo_filename: str = ''
    logo_x: float = 0.85
    logo_y: float = 0.10
    logo_size: float = 0.18
    logo_opacity: float = 1.0
    logo_blur: float = 0.0
    # Uploaded sponsor PiP video overlay (MP4/MOV/WebM, supports clear <-> blur + resize + drag).
    sponsor_enabled: bool = False
    sponsor_filename: str = ''
    sponsor_x: float = 0.80
    sponsor_y: float = 0.24
    sponsor_size: float = 0.30
    sponsor_opacity: float = 1.0
    sponsor_blur: float = 0.0
    sponsor_loop: bool = True

    @property
    def has_transform(self) -> bool:
        """True when the video itself is moved, scaled, rotated or flipped."""
        return (
            abs(self.size - 1.0) > 0.001
            or abs(self.x) > 0.001
            or abs(self.y) > 0.001
            or abs(self.rotation) > 0.01
            or self.flip_h
            or self.flip_v
        )


def _number(value: Any, default: float) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return default
    return number if math.isfinite(number) else default


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


def _colour(value: Any, default: str) -> str:
    text = str(value or '').strip()
    return text if _HEX.match(text) else default


def _flag(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in ('1', 'true', 'yes', 'on')
    return bool(value)


def normalize_design(payload: Any) -> Design | None:
    """Validate the browser's design payload; None when there is nothing to do."""
    if not isinstance(payload, dict):
        return None
    platform = str(payload.get('platform') or 'original').strip().lower()
    if platform not in ('original', *PLATFORM_FRAMES):
        platform = 'original'

    background = payload.get('background') if isinstance(payload.get('background'), dict) else {}
    mode = str(background.get('mode') or 'blur').strip().lower()
    if mode not in BACKGROUND_MODES:
        mode = 'blur'

    video = payload.get('video') if isinstance(payload.get('video'), dict) else {}
    subtitle = payload.get('subtitle') if isinstance(payload.get('subtitle'), dict) else {}
    blur = payload.get('blur_box') if isinstance(payload.get('blur_box'), dict) else {}
    text_ov = payload.get('text_overlay') if isinstance(payload.get('text_overlay'), dict) else {}
    logo_ov = payload.get('logo_overlay') if isinstance(payload.get('logo_overlay'), dict) else {}
    sponsor_ov = payload.get('sponsor_overlay') if isinstance(payload.get('sponsor_overlay'), dict) else {}

    subtitle_style = str(subtitle.get('style') or 'default').strip().lower()
    if subtitle_style not in CAPTION_STYLES:
        subtitle_style = 'default'

    return Design(
        platform=platform,
        background_mode=mode,
        background_blur=_clamp(_number(background.get('blur'), 0.0), 0.0, 50.0),
        background_color=_colour(background.get('color'), '#0b1220'),
        background_from=_colour(background.get('from'), '#1e293b'),
        background_to=_colour(background.get('to'), '#0ea5e9'),
        x=_clamp(_number(video.get('x'), 0.0), -1.0, 1.0),
        y=_clamp(_number(video.get('y'), 0.0), -1.0, 1.0),
        size=_clamp(_number(video.get('size'), 1.0), 0.05, 1.0),
        rotation=_clamp(_number(video.get('rotation'), 0.0), -180.0, 180.0),
        flip_h=_flag(video.get('flipH')),
        flip_v=_flag(video.get('flipV')),
        caption=_flag(subtitle.get('enabled', True)),
        caption_x=_clamp(_number(subtitle.get('x'), 0.5), 0.0, 1.0),
        caption_y=_clamp(_number(subtitle.get('y'), 0.88), 0.0, 1.0),
        caption_size=_clamp(_number(subtitle.get('size'), 0.06), 0.02, 0.2),
        caption_words=int(_clamp(_number(subtitle.get('wordsPerLine'), 0), 0, 12)),
        caption_style=subtitle_style,
        blur_enabled=_flag(blur.get('enabled')),
        blur_x=_clamp(_number(blur.get('x'), 0.05), 0.0, 0.98),
        blur_y=_clamp(_number(blur.get('y'), 0.78), 0.0, 0.98),
        blur_w=_clamp(_number(blur.get('w'), 0.9), 0.02, 1.0),
        blur_h=_clamp(_number(blur.get('h'), 0.14), 0.02, 1.0),
        blur_strength=_clamp(_number(blur.get('strength'), 20.0), 0.0, 50.0),
        text_enabled=_flag(text_ov.get('enabled')),
        text_content=str(text_ov.get('text') or '').strip()[:240],
        text_x=_clamp(_number(text_ov.get('x'), 0.5), 0.0, 1.0),
        text_y=_clamp(_number(text_ov.get('y'), 0.10), 0.0, 1.0),
        text_size=_clamp(_number(text_ov.get('size'), 0.045), 0.015, 0.18),
        text_color=_colour(text_ov.get('color'), '#ffffff'),
        text_opacity=_clamp(_number(text_ov.get('opacity'), 1.0), 0.1, 1.0),
        text_blur=_clamp(_number(text_ov.get('blur'), 0.0), 0.0, 20.0),
        logo_enabled=_flag(logo_ov.get('enabled')),
        logo_filename=str(logo_ov.get('filename') or '').strip(),
        logo_x=_clamp(_number(logo_ov.get('x'), 0.85), 0.0, 1.0),
        logo_y=_clamp(_number(logo_ov.get('y'), 0.10), 0.0, 1.0),
        logo_size=_clamp(_number(logo_ov.get('size'), 0.18), 0.05, 0.80),
        logo_opacity=_clamp(_number(logo_ov.get('opacity'), 1.0), 0.1, 1.0),
        logo_blur=_clamp(_number(logo_ov.get('blur'), 0.0), 0.0, 25.0),
        sponsor_enabled=_flag(sponsor_ov.get('enabled')),
        sponsor_filename=str(sponsor_ov.get('filename') or '').strip(),
        sponsor_x=_clamp(_number(sponsor_ov.get('x'), 0.80), 0.0, 1.0),
        sponsor_y=_clamp(_number(sponsor_ov.get('y'), 0.24), 0.0, 1.0),
        sponsor_size=_clamp(_number(sponsor_ov.get('size'), 0.30), 0.08, 0.90),
        sponsor_opacity=_clamp(_number(sponsor_ov.get('opacity'), 1.0), 0.1, 1.0),
        sponsor_blur=_clamp(_number(sponsor_ov.get('blur'), 0.0), 0.0, 25.0),
        sponsor_loop=_flag(sponsor_ov.get('loop', True)),
    )


def box_to_pixels(x: float, y: float, w: float, h: float,
                  width: int, height: int) -> tuple[int, int, int, int]:
    """Normalised 0..1 rectangle -> (x, y, w, h) in pixels, kept inside the frame.

    The preview draws the blur box and the OCR box from the same normalised
    numbers, so both FFmpeg and the OCR engine must read them through this one
    conversion. Rounding and clamping are identical to what the blur box used
    inline before, so the exported blur is unchanged.
    """
    box_x = min(int(round(_clamp(x, 0.0, 1.0) * width)), max(0, width - 2))
    box_y = min(int(round(_clamp(y, 0.0, 1.0) * height)), max(0, height - 2))
    box_w = max(2, int(round(_clamp(w, 0.0, 1.0) * width)))
    box_h = max(2, int(round(_clamp(h, 0.0, 1.0) * height)))
    box_w = max(2, min(box_w, width - box_x))
    box_h = max(2, min(box_h, height - box_y))
    return box_x, box_y, box_w, box_h


def _even(value: float) -> int:
    """Round to the nearest even pixel; libx264 rejects odd dimensions."""
    number = max(2, int(round(value)))
    return number if number % 2 == 0 else number - 1


def frame_filter_graph(design: Design, width: int, height: int, *,
                       caption_file: str | None = None,
                       logo_input_idx: int | None = None,
                       sponsor_input_idx: int | None = None) -> tuple[str, str]:
    """Filter graph turning ``[0:v]`` into the designed frame at width×height.

    Returns (filter_complex, output_label). The graph ends with the caption burn
    when ``caption_file`` is given, so subtitles are placed on the final frame in
    its own coordinates instead of being baked into the source first.
    """
    foreground_width = _even(design.size * width)
    chains: list[str] = []

    if design.background_mode == 'blur':
        # The bars are the clip itself, blurred and cropped to fill.
        # FFmpeg yuv420p boxblur requires chroma_radius <= min(w, h) // 4 - 1.
        max_bg_radius = max(0, (min(width, height) // 4) - 1)
        radius = min(int(round(design.background_blur * width / 720.0)), max_bg_radius)
        blur = f',boxblur=luma_radius={radius}:luma_power=2' if radius > 0 else ''
        chains.append('[0:v]split=2[bg][fg]')
        chains.append(
            f'[bg]scale={width}:{height}:force_original_aspect_ratio=increase,'
            f'crop={width}:{height}{blur}[bgd]'
        )
    elif design.background_mode == 'color':
        chains.append('[0:v]null[fg]')
        chains.append(f'color=c=0x{design.background_color.lstrip("#")}:s={width}x{height}[bgd]')
    else:
        chains.append('[0:v]null[fg]')
        chains.append(
            f'gradients=s={width}x{height}:c0=0x{design.background_from.lstrip("#")}:'
            f'c1=0x{design.background_to.lstrip("#")}:x0=0:y0=0:x1={width}:y1={height}[bgd]'
        )

    foreground = [f'scale={foreground_width}:-2']
    if design.flip_h:
        foreground.append('hflip')
    if design.flip_v:
        foreground.append('vflip')
    if abs(design.rotation) > 0.01:
        radians = math.radians(design.rotation)
        foreground.append(
            f'rotate={radians:.6f}:c=none:ow=rotw({radians:.6f}):oh=roth({radians:.6f})'
        )
    chains.append(f'[fg]{",".join(foreground)}[fgs]')

    # Same mapping as the preview: half a frame width per unit of x.
    offset_x = int(round(design.x * width * 0.5))
    offset_y = int(round(design.y * height * 0.5))
    chains.append(
        f'[bgd][fgs]overlay=x=(W-w)/2+{offset_x}:y=(H-h)/2+{offset_y}:shortest=1,'
        f'setsar=1[vframe]'
    )

    final = '[vframe]'
    # Blur box: crop the region, blur it and lay it back over the same spot. It
    # goes after the video is placed (so it covers the source's own subtitles)
    # and before the caption (so our text stays sharp).
    if design.blur_enabled and design.blur_strength > 0:
        box_x, box_y, box_w, box_h = box_to_pixels(
            design.blur_x, design.blur_y, design.blur_w, design.blur_h, width, height,
        )
        # In yuv420p, chroma planes are half-resolution, so boxblur defaults
        # chroma_radius=luma_radius and fails if radius >= min(box_w, box_h) // 4.
        max_box_radius = max(0, (min(box_w, box_h) // 4) - 1)
        radius = min(int(round(design.blur_strength * width / 720.0)), max_box_radius)
        if radius > 0 and box_w >= 2 and box_h >= 2:
            chains.append(f'{final}split=2[bmain][bpatch]')
            chains.append(
                f'[bpatch]crop={box_w}:{box_h}:{box_x}:{box_y},'
                f'boxblur=luma_radius={radius}:luma_power=2[bblur]'
            )
            chains.append(f'[bmain][bblur]overlay={box_x}:{box_y}[vbox]')
            final = '[vbox]'

    # Logo image overlay (PNG/JPG/WebP): scaled by normalised width, optional clear<->blur + opacity.
    if design.logo_enabled and logo_input_idx is not None:
        logo_w = _even(design.logo_size * width)
        logo_filters = [f'scale={logo_w}:-2', 'format=rgba']
        if design.logo_blur > 0.01:
            sigma = max(0.5, design.logo_blur * width / 720.0)
            logo_filters.append(f'gblur=sigma={sigma:.2f}')
        if design.logo_opacity < 0.999:
            logo_filters.append(f'colorchannelmixer=aa={design.logo_opacity:.3f}')
        lx = int(round(design.logo_x * width))
        ly = int(round(design.logo_y * height))
        chains.append(f'[{logo_input_idx}:v]{",".join(logo_filters)}[logo_ov]')
        chains.append(f'{final}[logo_ov]overlay=x={lx}-w/2:y={ly}-h/2:format=auto[vlogo]')
        final = '[vlogo]'

    # Sponsor PiP video overlay: scaled by normalised width, optional clear<->blur + opacity.
    if design.sponsor_enabled and sponsor_input_idx is not None:
        sp_w = _even(design.sponsor_size * width)
        sp_filters = [f'scale={sp_w}:-2', 'format=rgba']
        if design.sponsor_blur > 0.01:
            sigma = max(0.5, design.sponsor_blur * width / 720.0)
            sp_filters.append(f'gblur=sigma={sigma:.2f}')
        if design.sponsor_opacity < 0.999:
            sp_filters.append(f'colorchannelmixer=aa={design.sponsor_opacity:.3f}')
        sx = int(round(design.sponsor_x * width))
        sy = int(round(design.sponsor_y * height))
        sp_end = 'shortest=1' if design.sponsor_loop else 'eof_action=pass:shortest=0'
        chains.append(f'[{sponsor_input_idx}:v]{",".join(sp_filters)}[sponsor_ov]')
        chains.append(f'{final}[sponsor_ov]overlay=x={sx}-w/2:y={sy}-h/2:format=auto:{sp_end}[vsponsor]')
        final = '[vsponsor]'

    chains.append(
        f'{final}format=yuv420p'
        + (f",ass='{caption_file}':shaping=complex" if caption_file else '')
        + '[v]'
    )
    return ';'.join(chains), '[v]'


def _ass_time(seconds: float) -> str:
    total = max(0.0, float(seconds or 0.0))
    hours = int(total // 3600)
    minutes = int((total - hours * 3600) // 60)
    secs = total - hours * 3600 - minutes * 60
    return f'{hours}:{minutes:02d}:{secs:05.2f}'


def _ass_text(value: Any) -> str:
    text = str(value or '').strip()
    text = text.replace('\\', '\\\\').replace('{', '\\{').replace('}', '\\}')
    return text.replace('\r\n', ' ').replace('\n', ' ').replace('\r', ' ') or ' '


def _has_sea_script(text: str) -> bool:
    """True when text contains Khmer, Thai, or Lao characters (Arial lacks these glyphs)."""
    return any('\u1780' <= ch <= '\u17ff' or '\u0e00' <= ch <= '\u0eff' for ch in text)


def _grapheme_clusters(text: str) -> list[str]:
    """Split text into visual clusters without breaking Khmer coeng subscripts or combining marks."""
    clusters: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        cluster = text[index]
        index += 1
        while index < length:
            ch = text[index]
            code = ord(ch)
            # Khmer coeng (U+17D2) binds the next consonant as a subscript; keep both attached.
            if code == 0x17D2:
                cluster += ch
                index += 1
                if index < length:
                    cluster += text[index]
                    index += 1
                continue
            # Combining vowels, signs, zero-width joiners, and general combining marks.
            if (0x17B4 <= code <= 0x17DD) or (0x0300 <= code <= 0x036F) or code in (0x200B, 0x200C, 0x200D):
                cluster += ch
                index += 1
                continue
            break
        clusters.append(cluster)
    return clusters


def _wrap_ass_line(text: str, max_chars: int) -> str:
    """Wrap a long cue with ASS ``\\N`` breaks so ``{\\pos}`` lines never clip off-screen.

    Short lines stay untouched (no ``\\N``). Spaced text wraps on word boundaries;
    unspaced Khmer/CJK wraps on safe grapheme clusters so subscripts never tear.
    """
    body = str(text or '').strip()
    if not body:
        return ' '
    clusters = _grapheme_clusters(body)
    if len(clusters) <= max_chars:
        return body

    # If the text has enough spaces to wrap cleanly by words, prefer word boundaries.
    words = body.split()
    if len(words) > 1 and max(len(_grapheme_clusters(word)) for word in words) <= max_chars:
        lines: list[str] = []
        current = ''
        current_len = 0
        for word in words:
            word_len = len(_grapheme_clusters(word))
            if current and current_len + 1 + word_len > max_chars:
                lines.append(current)
                current = word
                current_len = word_len
            else:
                current = f'{current} {word}' if current else word
                current_len = current_len + (1 if current_len else 0) + word_len
        if current:
            lines.append(current)
        return r'\N'.join(lines)

    # Space-less script (e.g. Khmer): pack grapheme clusters cleanly within max_chars,
    # preferring a natural break after spaces or punctuation when available.
    lines = []
    start = 0
    total = len(clusters)
    break_after = frozenset(' ។៕៖,.;!?')
    while start < total:
        end = min(total, start + max_chars)
        if end < total:
            soft = None
            for pos in range(end, max(start + max_chars // 2, start + 1), -1):
                if clusters[pos - 1] in break_after:
                    soft = pos
                    break
            if soft is not None:
                end = soft
        piece = ''.join(clusters[start:end]).strip()
        if piece:
            lines.append(piece)
        start = end
    return r'\N'.join(lines) if lines else body


def _split_cue_words(text: str, words: int) -> list[str]:
    """The cue's text cut into pieces of at most `words` words (0 = one piece).

    Space-less scripts like Khmer have no word spaces; when `words > 0` and the
    line has no spaces, split into balanced grapheme-cluster chunks (~5 clusters
    per word) so we never leave a 1-2 character orphan like "យ" or "ទ".
    """
    body = str(text or '').strip()
    if not body:
        return []
    if words <= 0:
        return [body]
    parts = body.split()
    if len(parts) > 1:
        return [' '.join(parts[index:index + words]) for index in range(0, len(parts), words)]
    clusters = _grapheme_clusters(body)
    chunk_size = max(5, words * 5)
    total = len(clusters)
    if total <= chunk_size + 3:
        return [body]
    num_chunks = max(2, round(total / chunk_size))
    chunks: list[str] = []
    for idx in range(num_chunks):
        start = round(idx * total / num_chunks)
        end = round((idx + 1) * total / num_chunks)
        piece = ''.join(clusters[start:end]).strip()
        if piece:
            chunks.append(piece)
    return chunks or [body]


def _ass_bgr(r: int, g: int, b: int) -> str:
    """RGB (0..255) -> ASS &H00BBGGRR& colour string."""
    return f'&H00{b:02X}{g:02X}{r:02X}&'


def _gradient_ass_text(wrapped_text: str) -> str:
    """Colorize grapheme clusters smoothly across #FF6B6B -> #FFD93D -> #38BDF8."""
    stops = ((255, 107, 107), (255, 217, 61), (56, 189, 248))
    lines = wrapped_text.split(r'\N')
    styled_lines: list[str] = []
    for line in lines:
        clusters = _grapheme_clusters(line)
        count = len(clusters)
        if count <= 1:
            styled_lines.append(f'{{\\1c{_ass_bgr(*stops[1])}}}{line}')
            continue
        out: list[str] = []
        for idx, cluster in enumerate(clusters):
            t = idx / (count - 1)
            if t <= 0.5:
                u = t * 2.0
                c0, c1 = stops[0], stops[1]
            else:
                u = (t - 0.5) * 2.0
                c0, c1 = stops[1], stops[2]
            r = int(round(c0[0] + (c1[0] - c0[0]) * u))
            g = int(round(c0[1] + (c1[1] - c0[1]) * u))
            b = int(round(c0[2] + (c1[2] - c0[2]) * u))
            out.append(f'{{\\1c{_ass_bgr(r, g, b)}}}{cluster}')
        styled_lines.append(''.join(out))
    return r'\N'.join(styled_lines)


def _karaoke_ass_text(wrapped_text: str, duration_sec: float) -> str:
    """Build native libass \\kf highlight sweep across words (or Khmer chunks)."""
    total_cs = max(10, int(round(max(0.1, duration_sec) * 100)))
    lines = wrapped_text.split(r'\N')
    tokens_per_line: list[tuple[list[str], str]] = []
    total_tokens = 0
    for line in lines:
        words = line.split(' ')
        if len(words) > 1:
            tokens_per_line.append((words, ' '))
            total_tokens += len(words)
        else:
            clusters = _grapheme_clusters(line)
            step = max(1, min(3, len(clusters)))
            grouped = [''.join(clusters[i:i + step]) for i in range(0, len(clusters), step)] or [line]
            tokens_per_line.append((grouped, ''))
            total_tokens += len(grouped)
    per_tok_cs = max(5, total_cs // max(1, total_tokens))
    out_lines: list[str] = []
    for tokens, sep in tokens_per_line:
        pieces = [f'{{\\kf{per_tok_cs}}}{tok}' for tok in tokens]
        out_lines.append(sep.join(pieces))
    return r'\N'.join(out_lines)


def _typewriter_ass_text(wrapped_text: str, duration_sec: float) -> str:
    """Reveal grapheme clusters progressively via libass \\alpha + \\t without jitter."""
    total_ms = max(120, int(round(max(0.12, duration_sec) * 850)))
    lines = wrapped_text.split(r'\N')
    all_clusters = [(_grapheme_clusters(line)) for line in lines]
    total_clusters = sum(len(c) for c in all_clusters)
    if total_clusters <= 1:
        return wrapped_text
    step_ms = total_ms / total_clusters
    cursor = 0
    out_lines: list[str] = []
    for clusters in all_clusters:
        pieces: list[str] = []
        for cluster in clusters:
            t0 = int(round(cursor * step_ms))
            t1 = max(t0 + 1, int(round((cursor + 1) * step_ms)))
            pieces.append(f'{{\\alpha&HFF&\\t({t0},{t1},\\alpha&H00&)}}{cluster}')
            cursor += 1
        out_lines.append(''.join(pieces))
    return r'\N'.join(out_lines)


def _hex_to_ass_bgr(hex_color: str, default: str = '&H00FFFFFF&') -> str:
    clean = str(hex_color or '').strip().lstrip('#')
    if len(clean) != 6:
        return default
    try:
        r = int(clean[0:2], 16)
        g = int(clean[2:4], 16)
        b = int(clean[4:6], 16)
        return _ass_bgr(r, g, b)
    except ValueError:
        return default


def caption_ass(segments: Iterable[dict[str, Any]], width: int, height: int,
                design: Design, *, include_captions: bool = True) -> str:
    """An ASS subtitle file placed exactly where the preview draws the caption.

    PlayRes is the final frame, so ``\\pos`` and the font size are the same
    normalised numbers the preview uses — no per-platform recolouring.
    """
    segment_list = list(segments)
    style_key = design.caption_style if design.caption_style in CAPTION_STYLES else 'default'
    all_text = ' '.join(str(seg.get('text') or seg.get('translation') or '') for seg in segment_list)
    sea_script = _has_sea_script(all_text)
    font_name = 'Leelawadee UI' if sea_script else 'Arial'
    # CSS `font-size` sizes the em-square (unitsPerEm), whereas libass `Fontsize`
    # sizes (winAscent + winDescent). Compensate by the exact font metric ratio
    # (Leelawadee UI: 2724/2048 = 1.330, Arial: 2288/2048 = 1.117) so exported
    # captions match the preview pixel-for-pixel instead of shrinking ~33%.
    css_font_px = max(8.0, design.caption_size * height)
    libass_metric_scale = 1.33 if sea_script else 1.12
    font_size = max(8, int(round(css_font_px * libass_metric_scale)))
    pos_x = int(round(design.caption_x * width))
    pos_y = int(round(design.caption_y * height))
    # Scale stroke proportionally with caption font size (matching PreviewCanvas
    # `fontPx * 0.08` stroke) so tiny captions don't get buried and huge captions stay crisp.
    outline = max(1, int(round(css_font_px * 0.055)))
    margin_x = max(24, int(round(width * 0.06)))
    # Non-zero ASS Spacing disables HarfBuzz cluster shaping in libass and breaks
    # Khmer coeng subscripts / split vowels into dotted circles.
    letter_spacing = 0 if sea_script else 1
    # Khmer glyphs in Leelawadee UI average ~0.62 * css_font_px wide (vs ~0.48 for Latin).
    char_width_factor = 0.62 if sea_script else 0.48
    min_chars = 10 if sea_script else 18
    max_chars = max(min_chars, int((width * 0.88) / max(1.0, css_font_px * char_width_factor)))

    # Style definitions per preset. Keep 'default' byte-identical to the original style.
    if style_key == 'bold_pop':
        heavy_outline = max(3, int(round(outline * 2.2)))
        shadow = max(2, int(round(outline * 1.4)))
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},{shadow},5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'karaoke':
        heavy_outline = max(2, int(round(outline * 1.8)))
        shadow = max(1, outline)
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H0000E6FF,&H00FFFFFF,&H00000000,&H80000000,'
            f'-1,0,0,0,100,100,0,0,1,{heavy_outline},{shadow},5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'typewriter':
        tw_font = 'Leelawadee UI' if sea_script else 'Consolas'
        box_pad = max(6, int(round(font_size * 0.22)))
        style_lines = [
            f'Style: Default,{tw_font},{font_size},&H00C7F3D1,&H00C7F3D1,&H301C0F0A,&H301C0F0A,'
            f'-1,0,0,0,100,100,0,0,3,{box_pad},0,5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'one_word':
        heavy_outline = max(3, int(round(outline * 2.5)))
        shadow = max(2, int(round(outline * 1.6)))
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},{shadow},5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'neon':
        glow_outline = max(4, int(round(outline * 3.0)))
        core_outline = max(1, int(round(outline * 1.2)))
        style_lines = [
            f'Style: NeonGlow,{font_name},{font_size},&H00FFFFE0,&H00FFFFE0,&H00B838FF,&H00000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{glow_outline},0,5,{margin_x},{margin_x},0,1',
            f'Style: Default,{font_name},{font_size},&H00FFFFE0,&H00FFFFE0,&H00FFD900,&H00000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{core_outline},0,5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'pop_3d':
        heavy_outline = max(2, int(round(outline * 1.8)))
        style_lines = [
            f'Style: Pop3DShadow,{font_name},{font_size},&H00000000,&H00000000,&H00000000,&H80000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},0,5,{margin_x},{margin_x},0,1',
            f'Style: Pop3DMid,{font_name},{font_size},&H00F8BD38,&H00F8BD38,&H004B1B1E,&H80000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},0,5,{margin_x},{margin_x},0,1',
            f'Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H002A170F,&H80000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},0,5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'gradient':
        heavy_outline = max(2, int(round(outline * 1.8)))
        shadow = max(2, int(round(outline * 1.3)))
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H90000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{heavy_outline},{shadow},5,{margin_x},{margin_x},0,1',
        ]
    elif style_key == 'beast':
        beast_outline = max(4, int(round(outline * 3.0)))
        beast_shadow = max(3, int(round(outline * 2.0)))
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H0000E5FF,&H0000E5FF,&H00000000,&H00000000,'
            f'-1,0,0,0,100,100,{letter_spacing},0,1,{beast_outline},{beast_shadow},5,{margin_x},{margin_x},0,1',
        ]
    else:
        style_lines = [
            f'Style: Default,{font_name},{font_size},&H00FFFFFF,&H00FFFFFF,&H00000000,&H80000000,'
            f'1,0,0,0,100,100,0,0,1,{outline},0,5,{margin_x},{margin_x},0,1',
        ]

    lines = [
        '[Script Info]',
        'ScriptType: v4.00+',
        f'PlayResX: {width}',
        f'PlayResY: {height}',
        'WrapStyle: 0',
        'ScaledBorderAndShadow: yes',
        '',
        '[V4+ Styles]',
        'Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, '
        'BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, '
        'BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding',
        *style_lines,
    ]

    # Optional persistent custom brand/watermark text overlay (supports clear <-> blur + resize).
    has_brand_text = bool(design.text_enabled and design.text_content.strip())
    if has_brand_text:
        brand_sea = _has_sea_script(design.text_content)
        brand_font = 'Leelawadee UI' if brand_sea else 'Arial'
        brand_css_px = max(8.0, design.text_size * height)
        brand_fs = max(8, int(round(brand_css_px * (1.33 if brand_sea else 1.12))))
        brand_outline = max(1, int(round(brand_css_px * 0.06)))
        brand_color = _hex_to_ass_bgr(design.text_color)
        lines.append(
            f'Style: BrandText,{brand_font},{brand_fs},{brand_color},{brand_color},&H00000000,&H80000000,'
            f'-1,0,0,0,100,100,0,0,1,{brand_outline},1,5,{margin_x},{margin_x},0,1'
        )

    lines.extend([
        '',
        '[Events]',
        'Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text',
    ])

    if has_brand_text:
        bx = int(round(design.text_x * width))
        by = int(round(design.text_y * height))
        brand_alpha = max(0, min(255, int(round((1.0 - design.text_opacity) * 255))))
        brand_blur_px = round(design.text_blur * width / 720.0, 2) if design.text_blur > 0.01 else 0.0
        brand_tags = f'\\pos({bx},{by})'
        if brand_alpha > 0:
            brand_tags += f'\\alpha&H{brand_alpha:02X}&'
        if brand_blur_px > 0:
            brand_tags += f'\\blur{brand_blur_px}'
        brand_sea = _has_sea_script(design.text_content)
        brand_css_px = max(8.0, design.text_size * height)
        brand_max_chars = max(10 if brand_sea else 18, int((width * 0.88) / max(1.0, brand_css_px * (0.62 if brand_sea else 0.48))))
        brand_body = _wrap_ass_line(_ass_text(design.text_content), brand_max_chars)
        lines.append(f'Dialogue: 5,0:00:00.00,9:59:59.00,BrandText,,0,0,0,,{{{brand_tags}}}{brand_body}')

    if not include_captions:
        return '\n'.join(lines) + '\n'

    effective_words = 1 if style_key == 'one_word' else design.caption_words
    depth_1 = max(2, int(round(font_size * 0.055)))
    depth_3 = max(4, int(round(font_size * 0.14)))

    for segment in segment_list:
        text = segment.get('text') or segment.get('translation') or ''
        if not str(text).strip():
            continue
        start = float(segment.get('start') or 0)
        end = float(segment.get('end') or 0)
        chunks = _split_cue_words(text, effective_words)
        if not chunks:
            continue
        span = max(0.01, end - start) / len(chunks)
        for index, chunk in enumerate(chunks):
            c_start = _ass_time(start + index * span)
            c_end = _ass_time(start + (index + 1) * span)
            raw_chunk = chunk.upper() if style_key in ('bold_pop', 'one_word', 'beast') else chunk
            escaped = _ass_text(raw_chunk)
            wrapped = _wrap_ass_line(escaped, max_chars)

            if style_key == 'bold_pop':
                tag = f'{{\\pos({pos_x},{pos_y})\\fscx80\\fscy80\\t(0,90,\\fscx112\\fscy112)\\t(90,170,\\fscx100\\fscy100)}}'
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{tag}{wrapped}')
            elif style_key == 'one_word':
                tag = f'{{\\pos({pos_x},{pos_y})\\fscx84\\fscy84\\t(0,75,\\fscx110\\fscy110)\\t(75,150,\\fscx100\\fscy100)}}'
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{tag}{wrapped}')
            elif style_key == 'karaoke':
                body = _karaoke_ass_text(wrapped, span)
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{{\\pos({pos_x},{pos_y})}}{body}')
            elif style_key == 'typewriter':
                body = _typewriter_ass_text(wrapped, span)
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{{\\pos({pos_x},{pos_y})}}{body}')
            elif style_key == 'neon':
                glow_tag = f'{{\\pos({pos_x},{pos_y})\\blur10\\1a&H90&}}'
                core_tag = f'{{\\pos({pos_x},{pos_y})\\blur1.2}}'
                lines.append(f'Dialogue: 0,{c_start},{c_end},NeonGlow,,0,0,0,,{glow_tag}{wrapped}')
                lines.append(f'Dialogue: 1,{c_start},{c_end},Default,,0,0,0,,{core_tag}{wrapped}')
            elif style_key == 'pop_3d':
                pop = r'\fscx80\fscy80\t(0,90,\fscx110\fscy110)\t(90,170,\fscx100\fscy100)'
                lines.append(f'Dialogue: 0,{c_start},{c_end},Pop3DShadow,,0,0,0,,{{\\pos({pos_x + depth_3},{pos_y + depth_3}){pop}}}{wrapped}')
                lines.append(f'Dialogue: 1,{c_start},{c_end},Pop3DMid,,0,0,0,,{{\\pos({pos_x + depth_1},{pos_y + depth_1}){pop}}}{wrapped}')
                lines.append(f'Dialogue: 2,{c_start},{c_end},Default,,0,0,0,,{{\\pos({pos_x},{pos_y}){pop}}}{wrapped}')
            elif style_key == 'gradient':
                body = _gradient_ass_text(wrapped)
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{{\\pos({pos_x},{pos_y})}}{body}')
            elif style_key == 'beast':
                tag = (
                    f'{{\\pos({pos_x},{pos_y})\\fscx72\\fscy72\\frz2'
                    f'\\t(0,95,\\fscx115\\fscy115\\frz-1)'
                    f'\\t(95,160,\\fscx97\\fscy97\\frz0.5)'
                    f'\\t(160,210,\\fscx100\\fscy100\\frz0)}}'
                )
                lines.append(f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{tag}{wrapped}')
            else:
                lines.append(
                    f'Dialogue: 0,{c_start},{c_end},Default,,0,0,0,,{{\\pos({pos_x},{pos_y})}}{wrapped}'
                )
    return '\n'.join(lines) + '\n'
