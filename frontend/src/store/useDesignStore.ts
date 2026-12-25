import { create } from 'zustand';
import { persist } from 'zustand/middleware';

/**
 * Canvas/design state for the preview and, through it, the export.
 *
 * Every geometry value is normalised so the preview and FFmpeg can use the same
 * numbers without knowing each other's pixels:
 *
 * - `video.x` / `video.y` — the video's centre as an offset from the frame centre,
 *   in frame widths/heights (-1 = left/top edge, 0 = centred, 1 = right/bottom).
 * - `video.size` — the video's width as a fraction of the frame width.
 * - `subtitle.x` / `subtitle.y` — 0..1 across/inside the frame.
 * - `subtitle.size` — font size as a fraction of the frame height.
 * - `background.blur` — the slider's 0..50 intensity (a radius, not a layout size).
 * - `video.rotation` — degrees, because an angle has no pixel or frame unit.
 */

export type DesignPlatform = 'original' | 'vertical' | 'standard' | 'square';
export type BackgroundMode = 'blur' | 'color' | 'gradient';
export type CaptionStyle =
  | 'default'
  | 'bold_pop'
  | 'karaoke'
  | 'typewriter'
  | 'one_word'
  | 'neon'
  | 'pop_3d'
  | 'gradient'
  | 'beast';

export interface CaptionStyleInfo {
  label: string;
  hint: string;
  previewClass: string;
}

export const CAPTION_STYLES: Record<CaptionStyle, CaptionStyleInfo> = {
  default: { label: 'Classic', hint: 'Clean white caption with dark outline', previewClass: 'text-white' },
  bold_pop: { label: 'Bold Pop', hint: 'Heavy bold caption with punchy elastic pop-in', previewClass: 'font-black uppercase text-white' },
  karaoke: { label: 'Karaoke', hint: 'Word-by-word golden highlight sweep as it speaks', previewClass: 'font-extrabold text-amber-300' },
  typewriter: { label: 'Typewriter', hint: 'Progressive character reveal on a dark terminal pill', previewClass: 'font-mono text-emerald-200' },
  one_word: { label: 'One Word', hint: 'Rapid single-word punch in the center', previewClass: 'font-black uppercase text-white' },
  neon: { label: 'Neon', hint: 'Glowing electric cyan & magenta neon halo', previewClass: 'font-bold text-cyan-300' },
  pop_3d: { label: '3D Pop', hint: 'Extruded 3D block shadow with pop entrance', previewClass: 'font-black text-white' },
  gradient: { label: 'Gradient', hint: 'Vibrant multi-color sunset-to-sky gradient text', previewClass: 'font-extrabold bg-gradient-to-r from-rose-400 via-amber-300 to-sky-400 bg-clip-text text-transparent' },
  beast: { label: 'Beast', hint: 'Viral heavy yellow text with thick black stroke & bounce', previewClass: 'font-black uppercase text-yellow-300' },
};

export interface DesignPlatformInfo {
  label: string;
  hint: string;
  /** null = follow the source video's own shape. */
  ratio: number | null;
}

export const DESIGN_PLATFORMS: Record<DesignPlatform, DesignPlatformInfo> = {
  original: { label: 'Original', hint: 'The video’s own aspect ratio', ratio: null },
  vertical: { label: '9:16', hint: 'TikTok, Reels, Shorts', ratio: 9 / 16 },
  standard: { label: '16:9', hint: 'YouTube, Facebook', ratio: 16 / 9 },
  square: { label: '1:1', hint: 'Instagram feed', ratio: 1 },
};

export const BACKGROUND_MODES: Record<BackgroundMode, string> = {
  blur: 'Blur',
  color: 'Colour',
  gradient: 'Gradient',
};

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(max, Number.isFinite(value) ? value : min));

const clamp01 = (value: number): number => clamp(value, 0, 1);

interface DesignState {
  platform: DesignPlatform;
  /** Show handles, snap guides and the subtitle box. */
  editing: boolean;
  background: {
    mode: BackgroundMode;
    /** 0–50, the slider's own unit. */
    blur: number;
    color: string;
    from: string;
    to: string;
  };
  video: {
    x: number;
    y: number;
    size: number;
    rotation: number;
    flipH: boolean;
    flipV: boolean;
  };
  subtitle: {
    enabled: boolean;
    x: number;
    y: number;
    size: number;
    /** 0 = keep each cue on one line; 1–12 = wrap the text after that many words. */
    wordsPerLine: number;
    style: CaptionStyle;
  };
  /**
   * A blurred rectangle over the frame, for hiding subtitles or logos that are
   * burned into the source video. Same normalised space as the caption.
   */
  blurBox: {
    enabled: boolean;
    x: number;
    y: number;
    w: number;
    h: number;
    /** 0–50, the same scale as the background blur. */
    strength: number;
  };
  /**
   * A rectangle over the frame where burned-in subtitles sit. The user drags it
   * once; OCR reads that same region from any frame. Same normalised space as
   * the blur box, but no strength — it is read, not drawn.
   */
  ocrBox: {
    enabled: boolean;
    x: number;
    y: number;
    w: number;
    h: number;
  };
  /** Custom brand/watermark text overlay (clear <-> blur + drag + resize). */
  textOverlay: {
    enabled: boolean;
    text: string;
    x: number;
    y: number;
    size: number;
    color: string;
    opacity: number;
    blur: number;
  };
  /** Uploaded logo image overlay (clear <-> blur + drag + resize). */
  logoOverlay: {
    enabled: boolean;
    filename: string;
    url: string;
    x: number;
    y: number;
    size: number;
    opacity: number;
    blur: number;
  };
  /** Uploaded sponsor PiP video overlay (clear <-> blur + drag + resize). */
  sponsorOverlay: {
    enabled: boolean;
    filename: string;
    url: string;
    x: number;
    y: number;
    size: number;
    opacity: number;
    blur: number;
    loop: boolean;
  };
  safeZone: boolean;

  setPlatform: (platform: DesignPlatform) => void;
  setEditing: (editing: boolean) => void;
  setBackground: (update: Partial<DesignState['background']>) => void;
  setVideo: (update: Partial<DesignState['video']>) => void;
  setSubtitle: (update: Partial<DesignState['subtitle']>) => void;
  setBlurBox: (update: Partial<DesignState['blurBox']>) => void;
  setOcrBox: (update: Partial<DesignState['ocrBox']>) => void;
  setTextOverlay: (update: Partial<DesignState['textOverlay']>) => void;
  setLogoOverlay: (update: Partial<DesignState['logoOverlay']>) => void;
  setSponsorOverlay: (update: Partial<DesignState['sponsorOverlay']>) => void;
  toggleSafeZone: () => void;
  reset: () => void;
}

const DEFAULT_VIDEO = { x: 0, y: 0, size: 1, rotation: 0, flipH: false, flipV: false };
const DEFAULT_SUBTITLE = { enabled: true, x: 0.5, y: 0.88, size: 0.06, wordsPerLine: 0, style: 'default' as CaptionStyle };
// Sits over the letterbox bar where burned-in subtitles usually are; wide and
// short, so it reads as a strip rather than a blank rectangle.
const DEFAULT_BLUR_BOX = { enabled: false, x: 0.05, y: 0.7, w: 0.9, h: 0.12, strength: 20 };
// Taller than the blur strip: diacritics sit above and below the baseline, and
// a clipped mark makes OCR read the wrong character.
const DEFAULT_OCR_BOX = { enabled: false, x: 0.05, y: 0.7, w: 0.9, h: 0.22 };
const DEFAULT_TEXT_OVERLAY = {
  enabled: false,
  text: '',
  x: 0.5,
  y: 0.1,
  size: 0.045,
  color: '#ffffff',
  opacity: 1,
  blur: 0,
};
const DEFAULT_LOGO_OVERLAY = {
  enabled: false,
  filename: '',
  url: '',
  x: 0.85,
  y: 0.1,
  size: 0.18,
  opacity: 1,
  blur: 0,
};
const DEFAULT_SPONSOR_OVERLAY = {
  enabled: false,
  filename: '',
  url: '',
  x: 0.78,
  y: 0.24,
  size: 0.3,
  opacity: 1,
  blur: 0,
  loop: true,
};
const DEFAULT_BACKGROUND = {
  mode: 'blur' as BackgroundMode,
  blur: 20,
  color: '#0b1220',
  from: '#1e293b',
  to: '#0ea5e9',
};

export const useDesignStore = create<DesignState>()(
  persist(
    (set) => ({
      platform: 'original',
      editing: true,
      background: { ...DEFAULT_BACKGROUND },
      video: { ...DEFAULT_VIDEO },
      subtitle: { ...DEFAULT_SUBTITLE },
      blurBox: { ...DEFAULT_BLUR_BOX },
      ocrBox: { ...DEFAULT_OCR_BOX },
      textOverlay: { ...DEFAULT_TEXT_OVERLAY },
      logoOverlay: { ...DEFAULT_LOGO_OVERLAY },
      sponsorOverlay: { ...DEFAULT_SPONSOR_OVERLAY },
      safeZone: false,

      setPlatform: (platform) => set({ platform }),
      setEditing: (editing) => set({ editing }),
      setBackground: (update) => set((state) => ({
        background: {
          ...state.background,
          ...update,
          ...(update.blur !== undefined ? { blur: clamp(update.blur, 0, 50) } : {}),
        },
      })),
      setVideo: (update) => set((state) => ({
        video: {
          ...state.video,
          ...update,
          ...(update.x !== undefined ? { x: clamp(update.x, -1, 1) } : {}),
          ...(update.y !== undefined ? { y: clamp(update.y, -1, 1) } : {}),
          ...(update.size !== undefined ? { size: clamp(update.size, 0.05, 1) } : {}),
          ...(update.rotation !== undefined ? { rotation: clamp(update.rotation, -180, 180) } : {}),
        },
      })),
      setSubtitle: (update) => set((state) => ({
        subtitle: {
          ...state.subtitle,
          ...update,
          ...(update.x !== undefined ? { x: clamp01(update.x) } : {}),
          ...(update.y !== undefined ? { y: clamp01(update.y) } : {}),
          ...(update.size !== undefined ? { size: clamp(update.size, 0.02, 0.2) } : {}),
          ...(update.wordsPerLine !== undefined
            ? { wordsPerLine: Math.round(clamp(update.wordsPerLine, 0, 12)) }
            : {}),
          ...(update.style !== undefined && update.style in CAPTION_STYLES
            ? { style: update.style }
            : {}),
        },
      })),
      setBlurBox: (update) => set((state) => {
        const merged = { ...state.blurBox, ...update };
        const strength = clamp(merged.strength, 0, 50);
        // Keep the rectangle inside the frame while it is dragged or resized.
        const x = clamp(merged.x, 0, 0.98);
        const y = clamp(merged.y, 0, 0.98);
        const w = clamp(merged.w, 0.02, 1 - x);
        const h = clamp(merged.h, 0.02, 1 - y);
        return { blurBox: { ...merged, x, y, w, h, strength } };
      }),
      setOcrBox: (update) => set((state) => {
        const merged = { ...state.ocrBox, ...update };
        // Same clamping as the blur box: the rectangle never leaves the frame.
        const x = clamp(merged.x, 0, 0.98);
        const y = clamp(merged.y, 0, 0.98);
        const w = clamp(merged.w, 0.02, 1 - x);
        const h = clamp(merged.h, 0.02, 1 - y);
        return { ocrBox: { ...merged, x, y, w, h } };
      }),
      setTextOverlay: (update) => set((state) => ({
        textOverlay: {
          ...state.textOverlay,
          ...update,
          ...(update.x !== undefined ? { x: clamp01(update.x) } : {}),
          ...(update.y !== undefined ? { y: clamp01(update.y) } : {}),
          ...(update.size !== undefined ? { size: clamp(update.size, 0.015, 0.18) } : {}),
          ...(update.opacity !== undefined ? { opacity: clamp(update.opacity, 0.1, 1) } : {}),
          ...(update.blur !== undefined ? { blur: clamp(update.blur, 0, 20) } : {}),
        },
      })),
      setLogoOverlay: (update) => set((state) => ({
        logoOverlay: {
          ...state.logoOverlay,
          ...update,
          ...(update.x !== undefined ? { x: clamp01(update.x) } : {}),
          ...(update.y !== undefined ? { y: clamp01(update.y) } : {}),
          ...(update.size !== undefined ? { size: clamp(update.size, 0.05, 0.8) } : {}),
          ...(update.opacity !== undefined ? { opacity: clamp(update.opacity, 0.1, 1) } : {}),
          ...(update.blur !== undefined ? { blur: clamp(update.blur, 0, 25) } : {}),
        },
      })),
      setSponsorOverlay: (update) => set((state) => ({
        sponsorOverlay: {
          ...state.sponsorOverlay,
          ...update,
          ...(update.x !== undefined ? { x: clamp01(update.x) } : {}),
          ...(update.y !== undefined ? { y: clamp01(update.y) } : {}),
          ...(update.size !== undefined ? { size: clamp(update.size, 0.08, 0.9) } : {}),
          ...(update.opacity !== undefined ? { opacity: clamp(update.opacity, 0.1, 1) } : {}),
          ...(update.blur !== undefined ? { blur: clamp(update.blur, 0, 25) } : {}),
        },
      })),
      toggleSafeZone: () => set((state) => ({ safeZone: !state.safeZone })),
      // Layout only: the platform and the blur keep their settings, because those
      // describe the output, not where the video sits inside it.
      reset: () => set({
        video: { ...DEFAULT_VIDEO },
        subtitle: { ...DEFAULT_SUBTITLE },
        blurBox: { ...DEFAULT_BLUR_BOX },
        ocrBox: { ...DEFAULT_OCR_BOX },
        textOverlay: { ...DEFAULT_TEXT_OVERLAY },
        logoOverlay: { ...DEFAULT_LOGO_OVERLAY },
        sponsorOverlay: { ...DEFAULT_SPONSOR_OVERLAY },
      }),
    }),
    {
      name: 'dubvibe-design',
      version: 2,
      migrate: (persisted: unknown) => {
        const s = (persisted && typeof persisted === 'object' ? persisted : {}) as Record<string, unknown>;
        return {
          ...s,
          textOverlay: { ...DEFAULT_TEXT_OVERLAY, ...(s.textOverlay as object | undefined) },
          logoOverlay: { ...DEFAULT_LOGO_OVERLAY, ...(s.logoOverlay as object | undefined) },
          sponsorOverlay: { ...DEFAULT_SPONSOR_OVERLAY, ...(s.sponsorOverlay as object | undefined) },
        };
      },
      partialize: (state) => ({
        platform: state.platform,
        editing: state.editing,
        background: state.background,
        video: state.video,
        subtitle: state.subtitle,
        blurBox: state.blurBox,
        ocrBox: state.ocrBox,
        textOverlay: state.textOverlay,
        logoOverlay: state.logoOverlay,
        sponsorOverlay: state.sponsorOverlay,
        safeZone: state.safeZone,
      }),
    },
  ),
);

/** Split text into visual grapheme clusters without tearing Khmer coeng subscripts. */
function splitGraphemeClusters(text: string): string[] {
  const clusters: string[] = [];
  let i = 0;
  while (i < text.length) {
    let cluster = text[i++];
    while (i < text.length) {
      const code = text.charCodeAt(i);
      if (code === 0x17d2) {
        cluster += text[i++];
        if (i < text.length) cluster += text[i++];
        continue;
      }
      if ((code >= 0x17b4 && code <= 0x17dd) || (code >= 0x0300 && code <= 0x036f) || code === 0x200b || code === 0x200c || code === 0x200d) {
        cluster += text[i++];
        continue;
      }
      break;
    }
    clusters.push(cluster);
  }
  return clusters;
}

/**
 * Cut a line into cues of at most `words` words (0 = the whole line).
 * Matches backend `export_design._split_cue_words`: space-less scripts like Khmer
 * split cleanly on safe grapheme-cluster boundaries (~5 clusters per word).
 */
export function splitCueWords(text: string, words: number): string[] {
  const body = String(text ?? '').trim();
  if (!body) return [];
  if (words <= 0) return [body];
  const parts = body.split(/\s+/);
  if (parts.length > 1) {
    const chunks: string[] = [];
    for (let index = 0; index < parts.length; index += words) {
      chunks.push(parts.slice(index, index + words).join(' '));
    }
    return chunks;
  }
  const clusters = splitGraphemeClusters(body);
  const chunkSize = Math.max(5, words * 5);
  const total = clusters.length;
  if (total <= chunkSize + 3) return [body];
  const numChunks = Math.max(2, Math.round(total / chunkSize));
  const chunks: string[] = [];
  for (let idx = 0; idx < numChunks; idx += 1) {
    const start = Math.round((idx * total) / numChunks);
    const end = Math.round(((idx + 1) * total) / numChunks);
    const piece = clusters.slice(start, end).join('').trim();
    if (piece) chunks.push(piece);
  }
  return chunks.length ? chunks : [body];
}

export interface ActiveCaptionCue {
  text: string;
  /** 0..1 progress inside the current cue window. */
  progress: number;
  /** Monotonic key per cue chunk so CSS pop animations retrigger on every cue change. */
  cueKey: string;
}

/**
 * Compute the active caption cue and its 0..1 progress at `time`, respecting
 * `one_word` (which always steps 1 word / short cluster at a time).
 */
export function captionCueAtTime(
  text: string,
  words: number,
  style: CaptionStyle,
  time: number,
  start: number,
  end: number,
): ActiveCaptionCue {
  const effectiveWords = style === 'one_word' ? 1 : words;
  const chunks = splitCueWords(text, effectiveWords);
  if (chunks.length === 0) return { text: '', progress: 0, cueKey: 'empty' };
  const duration = Math.max(0.001, end - start);
  const overall = Math.min(0.9999, Math.max(0, (time - start) / duration));
  const idx = Math.min(chunks.length - 1, Math.floor(overall * chunks.length));
  const chunkStart = idx / chunks.length;
  const chunkSpan = 1 / chunks.length;
  const progress = Math.min(1, Math.max(0, (overall - chunkStart) / chunkSpan));
  return {
    text: chunks[idx],
    progress,
    cueKey: `${start.toFixed(2)}-${idx}-${chunks[idx]}`,
  };
}

/**
 * The cue that should be on screen at `time`, given the line's own window.
 * Cues are spread evenly over the line, so the text advances while it plays and
 * the last word still lands before the line ends.
 */
export function captionAtTime(text: string, words: number, time: number, start: number, end: number): string {
  const chunks = splitCueWords(text, words);
  if (chunks.length <= 1) return chunks[0] ?? '';
  const duration = Math.max(0.001, end - start);
  const ratio = Math.min(0.999, Math.max(0, (time - start) / duration));
  return chunks[Math.min(chunks.length - 1, Math.floor(ratio * chunks.length))];
}

/** The payload sent to the backend export, with the same normalised numbers. */
export function designPayload(state: DesignState): Record<string, unknown> {
  return {
    platform: state.platform,
    background: { ...state.background },
    video: { ...state.video },
    subtitle: { ...state.subtitle },
    blur_box: { ...state.blurBox },
    text_overlay: { ...state.textOverlay },
    logo_overlay: { ...state.logoOverlay },
    sponsor_overlay: { ...state.sponsorOverlay },
    safe_zone: state.safeZone,
  };
}
