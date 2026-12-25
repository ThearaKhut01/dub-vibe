import { useEffect, useRef, useState } from 'react';
import type React from 'react';
import { DESIGN_PLATFORMS, useDesignStore } from '../store/useDesignStore';
import type { CaptionStyle } from '../store/useDesignStore';

interface PreviewCanvasProps {
  /** The media the canvas shows (empty string = placeholder). */
  src: string;
  /** The source video's width/height. Shared, so both previews frame identically. */
  sourceRatio: number;
  /** The element the rest of the app (timeline, sync, seek) keeps using. */
  videoRef: React.RefObject<HTMLVideoElement>;
  onLoadedMetadata?: (event: React.SyntheticEvent<HTMLVideoElement>) => void;
  onTimeUpdate?: (event: React.SyntheticEvent<HTMLVideoElement>) => void;
  onPlay?: () => void;
  onPause?: () => void;
  /** Current subtitle line, drawn where the export will draw it. */
  subtitleText?: string;
  /** 0..1 progress inside the active cue window (drives karaoke & typewriter preview). */
  subtitleProgress?: number;
  /** Monotonic key per cue chunk so pop-in animations retrigger on every cue change. */
  subtitleCueKey?: string;
  /** Rendered when `src` is empty. */
  empty?: React.ReactNode;
}

/** Split text into grapheme clusters without breaking Khmer coeng subscripts. */
function splitGraphemes(text: string): string[] {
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

const SEA_SCRIPT_RE = /[\u1780-\u17ff\u0e00-\u0eff]/;

function StyledCaptionBody({
  text,
  style,
  progress,
  cueKey,
  fontPx,
}: {
  text: string;
  style: CaptionStyle;
  progress: number;
  cueKey: string;
  fontPx: number;
}) {
  const stroke = Math.max(1.5, fontPx * 0.08);
  const thickStroke = Math.max(2.5, fontPx * 0.13);
  const tracking = SEA_SCRIPT_RE.test(text) ? 'tracking-normal' : 'tracking-wide';
  const trackingWide = SEA_SCRIPT_RE.test(text) ? 'tracking-normal' : 'tracking-wider';

  if (style === 'bold_pop') {
    return (
      <span
        key={cueKey}
        className={`caption-anim-bold-pop font-black uppercase ${tracking} text-white`}
        style={{
          WebkitTextStroke: `${stroke.toFixed(1)}px #000000`,
          paintOrder: 'stroke fill',
          textShadow: `0 ${Math.max(2, fontPx * 0.09).toFixed(1)}px ${Math.max(4, fontPx * 0.16).toFixed(1)}px rgba(0,0,0,0.95)`,
        }}
      >
        {text}
      </span>
    );
  }

  if (style === 'one_word') {
    const words = text.trim().split(/\s+/);
    const single = words.length > 1
      ? words[Math.min(words.length - 1, Math.floor(Math.min(0.999, Math.max(0, progress)) * words.length))]
      : text;
    return (
      <span
        key={`${cueKey}-${single}`}
        className={`caption-anim-one-word font-black uppercase ${trackingWide} text-white`}
        style={{
          WebkitTextStroke: `${thickStroke.toFixed(1)}px #000000`,
          paintOrder: 'stroke fill',
          textShadow: `0 ${Math.max(3, fontPx * 0.1).toFixed(1)}px ${Math.max(6, fontPx * 0.2).toFixed(1)}px rgba(0,0,0,0.95)`,
        }}
      >
        {single}
      </span>
    );
  }

  if (style === 'karaoke') {
    const words = text.trim().split(/\s+/);
    const isSpaced = words.length > 1;
    let tokens: string[];
    if (isSpaced) {
      tokens = words;
    } else {
      const clusters = splitGraphemes(text);
      const step = Math.max(1, Math.min(3, clusters.length));
      tokens = [];
      for (let i = 0; i < clusters.length; i += step) {
        tokens.push(clusters.slice(i, i + step).join(''));
      }
      if (!tokens.length) tokens = [text];
    }
    const joiner = isSpaced ? ' ' : '';
    const activeIndex = Math.min(tokens.length - 1, Math.floor(Math.min(0.999, Math.max(0, progress)) * tokens.length));
    return (
      <span
        className="font-extrabold"
        style={{
          WebkitTextStroke: `${stroke.toFixed(1)}px #000000`,
          paintOrder: 'stroke fill',
          textShadow: '0 2px 4px rgba(0,0,0,0.95)',
        }}
      >
        {tokens.map((tok, idx) => {
          const spoken = idx <= activeIndex;
          const isCurrent = idx === activeIndex;
          return (
            <span key={`${idx}-${tok}`}>
              <span
                className={isSpaced ? 'inline-block transition-transform duration-100' : 'transition-colors duration-100'}
                style={{
                  color: spoken ? '#FFE600' : '#FFFFFF',
                  transform: isSpaced && isCurrent ? 'scale(1.08)' : undefined,
                }}
              >
                {tok}
              </span>
              {idx < tokens.length - 1 ? joiner : ''}
            </span>
          );
        })}
      </span>
    );
  }

  if (style === 'typewriter') {
    const clusters = splitGraphemes(text);
    const ratio = progress > 0 ? progress : 0.72;
    const shown = Math.max(1, Math.min(clusters.length, Math.ceil(ratio * clusters.length)));
    return (
      <span
        className="inline-block rounded-md px-2.5 py-1 font-mono font-semibold text-emerald-100"
        style={{
          backgroundColor: 'rgba(10, 15, 28, 0.82)',
          boxShadow: '0 2px 10px rgba(0,0,0,0.65), inset 0 0 0 1px rgba(52,211,153,0.35)',
        }}
      >
        {clusters.slice(0, shown).join('')}
        <span className="caption-caret" aria-hidden />
      </span>
    );
  }

  if (style === 'neon') {
    const glow = Math.max(4, fontPx * 0.28);
    return (
      <span
        key={cueKey}
        className={`font-bold ${tracking}`}
        style={{
          color: '#E0FFFF',
          WebkitTextStroke: `${Math.max(1, fontPx * 0.045).toFixed(1)}px #00D9FF`,
          paintOrder: 'stroke fill',
          textShadow: [
            `0 0 ${(glow * 0.45).toFixed(1)}px #00F5FF`,
            `0 0 ${glow.toFixed(1)}px #00D9FF`,
            `0 0 ${(glow * 1.9).toFixed(1)}px #FF38B8`,
          ].join(', '),
        }}
      >
        {text}
      </span>
    );
  }

  if (style === 'pop_3d') {
    const d1 = Math.max(1.5, fontPx * 0.055);
    const d2 = d1 * 2;
    const d3 = d1 * 3;
    return (
      <span
        key={cueKey}
        className={`caption-anim-bold-pop font-black ${tracking} text-white`}
        style={{
          WebkitTextStroke: `${stroke.toFixed(1)}px #0F172A`,
          paintOrder: 'stroke fill',
          textShadow: [
            `${d1.toFixed(1)}px ${d1.toFixed(1)}px 0 #38BDF8`,
            `${d2.toFixed(1)}px ${d2.toFixed(1)}px 0 #1E1B4B`,
            `${d3.toFixed(1)}px ${d3.toFixed(1)}px 0 #000000`,
            `${(d3 + 2).toFixed(1)}px ${(d3 + 3).toFixed(1)}px ${Math.max(5, fontPx * 0.22).toFixed(1)}px rgba(0,0,0,0.85)`,
          ].join(', '),
        }}
      >
        {text}
      </span>
    );
  }

  if (style === 'gradient') {
    return (
      <span
        key={cueKey}
        className={`inline-block font-extrabold ${tracking}`}
        style={{
          backgroundImage: 'linear-gradient(90deg, #FF6B6B 0%, #FFD93D 50%, #38BDF8 100%)',
          WebkitBackgroundClip: 'text',
          backgroundClip: 'text',
          color: 'transparent',
          filter: `drop-shadow(0 2px 2px rgba(0,0,0,0.95)) drop-shadow(0 0 1px rgba(0,0,0,0.95))`,
        }}
      >
        {text}
      </span>
    );
  }

  if (style === 'beast') {
    const shadowOff = Math.max(2.5, fontPx * 0.11);
    return (
      <span
        key={cueKey}
        className={`caption-anim-beast font-black uppercase ${tracking}`}
        style={{
          color: '#FFE500',
          WebkitTextStroke: `${thickStroke.toFixed(1)}px #000000`,
          paintOrder: 'stroke fill',
          textShadow: `${shadowOff.toFixed(1)}px ${shadowOff.toFixed(1)}px 0 #000000, 0 ${(shadowOff * 1.4).toFixed(1)}px ${(shadowOff * 2.2).toFixed(1)}px rgba(0,0,0,0.9)`,
        }}
      >
        {text}
      </span>
    );
  }

  // Classic ('default')
  return (
    <span
      className="font-semibold text-white"
      style={{ textShadow: '0 1px 3px rgba(0,0,0,0.9), 0 0 1px rgba(0,0,0,0.9)' }}
    >
      {text}
    </span>
  );
}

const SNAP_PX = 8;
/** The blur slider is calibrated at a 720 px-wide frame; both the preview and
 * the export scale it by width / 720 so the bars look the same at any size. */
const BLUR_REFERENCE_WIDTH = 720;

function capture(event: React.PointerEvent<HTMLElement>): void {
  try {
    event.currentTarget.setPointerCapture?.(event.pointerId);
  } catch {
    // A synthetic or already-released pointer cannot be captured; the drag still
    // works while the pointer stays over the element.
  }
}

/**
 * The editing surface: one platform frame (9:16, 16:9, 1:1 or the source's own
 * shape) with the video, its background, the caption and the guide overlays.
 *
 * It is deliberately a DOM/CSS compositor rather than a `<canvas>`: the app
 * already plays a real `<video>` here (timeline seeking, synced playback, the
 * dubbed export), and CSS transforms let the preview and the FFmpeg filter graph
 * consume the same normalised numbers. Nothing is measured into the store — the
 * frame is the only thing that knows about pixels.
 */
export function PreviewCanvas({
  src,
  sourceRatio,
  videoRef,
  onLoadedMetadata,
  onTimeUpdate,
  onPlay,
  onPause,
  subtitleText,
  subtitleProgress = 0.55,
  subtitleCueKey = 'preview',
  empty,
}: PreviewCanvasProps) {
  const {
    platform, editing, background, video, subtitle, blurBox, ocrBox,
    textOverlay, logoOverlay, sponsorOverlay, safeZone,
    setVideo, setBlurBox, setOcrBox, setTextOverlay, setLogoOverlay, setSponsorOverlay,
  } = useDesignStore();
  const apiBase = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
  const containerRef = useRef<HTMLDivElement>(null);
  const backgroundRef = useRef<HTMLVideoElement>(null);
  const sponsorRef = useRef<HTMLVideoElement>(null);

  const [box, setBox] = useState<{ width: number; height: number } | null>(null);
  const [guides, setGuides] = useState<{ x: boolean; y: boolean }>({ x: false, y: false });

  // A fixed platform frame wins; "original" follows the source's own shape. This
  // ratio is passed in, not measured per card: the dubbed preview has no video
  // until an export exists, and it used to fall back to 16:9 while the source
  // card showed the real shape.
  const platformRatio = DESIGN_PLATFORMS[platform].ratio ?? sourceRatio;

  // Largest frame of this ratio that fits the card — the same "no black bars"
  // rule the preview had before, now driven by the platform.
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const measure = () => {
      const width = element.clientWidth;
      const height = element.clientHeight;
      if (!width || !height) return;
      const fitWidth = Math.min(width, height * platformRatio);
      setBox({ width: Math.floor(fitWidth), height: Math.floor(fitWidth / platformRatio) });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [platformRatio]);

  // The background is the same clip, blurred, muted and kept in step with the
  // main video so the bars never show a frozen or drifting picture.
  const syncBackground = (time: number) => {
    const element = backgroundRef.current;
    if (element && Math.abs(element.currentTime - time) > 0.35) element.currentTime = time;
    const sponsorEl = sponsorRef.current;
    if (sponsorEl && sponsorEl.duration && Number.isFinite(sponsorEl.duration) && sponsorEl.duration > 0) {
      const target = sponsorOverlay.loop ? (time % sponsorEl.duration) : Math.min(time, sponsorEl.duration);
      if (Math.abs(sponsorEl.currentTime - target) > 0.45) sponsorEl.currentTime = target;
    }
  };

  useEffect(() => {
    const element = backgroundRef.current;
    if (!element || !src) return;
    element.load();
  }, [src]);

  const dragRef = useRef<{ startX: number; startY: number; x: number; y: number } | null>(null);

  const onVideoPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    dragRef.current = { startX: event.clientX, startY: event.clientY, x: video.x, y: video.y };
  };

  const onVideoPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = dragRef.current;
    if (!start || !box) return;
    const nextX = start.x + (event.clientX - start.startX) / (box.width * 0.5);
    const nextY = start.y + (event.clientY - start.startY) / (box.height * 0.5);
    const snapX = Math.abs(nextX) < SNAP_PX / (box.width * 0.5) ? 0 : nextX;
    const snapY = Math.abs(nextY) < SNAP_PX / (box.height * 0.5) ? 0 : nextY;
    setGuides({ x: snapX === 0 && nextX !== start.x, y: snapY === 0 && nextY !== start.y });
    setVideo({ x: snapX, y: snapY });
  };

  const endVideoDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    dragRef.current = null;
    setGuides({ x: false, y: false });
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const scaleRef = useRef<{ distance: number; size: number } | null>(null);

  const onHandlePointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    const frame = event.currentTarget.parentElement?.getBoundingClientRect();
    if (!frame) return;
    const centreX = frame.left + frame.width / 2;
    const centreY = frame.top + frame.height / 2;
    scaleRef.current = {
      distance: Math.max(12, Math.hypot(event.clientX - centreX, event.clientY - centreY)),
      size: video.size,
    };
  };

  const onHandlePointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = scaleRef.current;
    if (!start) return;
    const frame = event.currentTarget.parentElement?.getBoundingClientRect();
    if (!frame) return;
    const centreX = frame.left + frame.width / 2;
    const centreY = frame.top + frame.height / 2;
    const distance = Math.hypot(event.clientX - centreX, event.clientY - centreY);
    setVideo({ size: start.size * (distance / start.distance) });
  };

  const endHandleDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    scaleRef.current = null;
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const captionRef = useRef<{ startX: number; startY: number; x: number; y: number } | null>(null);
  const onCaptionPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    captionRef.current = { startX: event.clientX, startY: event.clientY, x: subtitle.x, y: subtitle.y };
  };

  const onCaptionPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = captionRef.current;
    if (!start || !box) return;
    const store = useDesignStore.getState();
    store.setSubtitle({
      x: start.x + (event.clientX - start.startX) / box.width,
      y: start.y + (event.clientY - start.startY) / box.height,
    });
  };

  const endCaptionDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    captionRef.current = null;
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const captionScaleRef = useRef<{ startY: number; size: number } | null>(null);

  const onCaptionResizeDown = (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    captionScaleRef.current = { startY: event.clientY, size: subtitle.size };
  };

  const onCaptionResizeMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = captionScaleRef.current;
    if (!start || !box) return;
    // Do not let the parent caption drag run on the same pointer move.
    event.stopPropagation();
    useDesignStore.getState().setSubtitle({
      size: start.size + (event.clientY - start.startY) / box.height,
    });
  };

  const endCaptionResize = (event: React.PointerEvent<HTMLDivElement>) => {
    captionScaleRef.current = null;
    const target = event.currentTarget as HTMLElement;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  // --- blur box: dragged and resized in the same normalised frame space ------
  const blurDragRef = useRef<{ startX: number; startY: number; x: number; y: number } | null>(null);

  const onBlurPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    blurDragRef.current = { startX: event.clientX, startY: event.clientY, x: blurBox.x, y: blurBox.y };
  };

  const onBlurPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = blurDragRef.current;
    if (!start || !box) return;
    setBlurBox({
      x: start.x + (event.clientX - start.startX) / box.width,
      y: start.y + (event.clientY - start.startY) / box.height,
    });
  };

  const endBlurDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    blurDragRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const blurResizeRef = useRef<{
    corner: string; startX: number; startY: number; box: typeof blurBox;
  } | null>(null);

  const onBlurHandleDown = (corner: 'nw' | 'ne' | 'sw' | 'se') => (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    blurResizeRef.current = { corner, startX: event.clientX, startY: event.clientY, box: { ...blurBox } };
  };

  const onBlurHandleMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = blurResizeRef.current;
    if (!start || !box) return;
    const deltaX = (event.clientX - start.startX) / box.width;
    const deltaY = (event.clientY - start.startY) / box.height;
    const next = { ...start.box };
    if (start.corner.includes('e')) next.w = start.box.w + deltaX;
    if (start.corner.includes('s')) next.h = start.box.h + deltaY;
    if (start.corner.includes('w')) { next.x = start.box.x + deltaX; next.w = start.box.w - deltaX; }
    if (start.corner.includes('n')) { next.y = start.box.y + deltaY; next.h = start.box.h - deltaY; }
    setBlurBox(next);
  };

  const endBlurResize = (event: React.PointerEvent<HTMLDivElement>) => {
    blurResizeRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  // --- OCR box: the region the engine reads, dragged like the blur box -------
  const ocrDragRef = useRef<{ startX: number; startY: number; x: number; y: number } | null>(null);

  const onOcrPointerDown = (event: React.PointerEvent<HTMLDivElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    ocrDragRef.current = { startX: event.clientX, startY: event.clientY, x: ocrBox.x, y: ocrBox.y };
  };

  const onOcrPointerMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = ocrDragRef.current;
    if (!start || !box) return;
    setOcrBox({
      x: start.x + (event.clientX - start.startX) / box.width,
      y: start.y + (event.clientY - start.startY) / box.height,
    });
  };

  const endOcrDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    ocrDragRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const ocrResizeRef = useRef<{
    corner: string; startX: number; startY: number; box: typeof ocrBox;
  } | null>(null);

  const onOcrHandleDown = (corner: 'nw' | 'ne' | 'sw' | 'se') => (event: React.PointerEvent<HTMLDivElement>) => {
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    ocrResizeRef.current = { corner, startX: event.clientX, startY: event.clientY, box: { ...ocrBox } };
  };

  const onOcrHandleMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = ocrResizeRef.current;
    if (!start || !box) return;
    const deltaX = (event.clientX - start.startX) / box.width;
    const deltaY = (event.clientY - start.startY) / box.height;
    const next = { ...start.box };
    if (start.corner.includes('e')) next.w = start.box.w + deltaX;
    if (start.corner.includes('s')) next.h = start.box.h + deltaY;
    if (start.corner.includes('w')) { next.x = start.box.x + deltaX; next.w = start.box.w - deltaX; }
    if (start.corner.includes('n')) { next.y = start.box.y + deltaY; next.h = start.box.h - deltaY; }
    setOcrBox(next);
  };

  const endOcrResize = (event: React.PointerEvent<HTMLDivElement>) => {
    ocrResizeRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  // --- Brand overlays: custom Text, Logo image, Sponsor PiP video -----------
  const overlayDragRef = useRef<{
    kind: 'text' | 'logo' | 'sponsor';
    startX: number;
    startY: number;
    x: number;
    y: number;
  } | null>(null);

  const onOverlayDragDown = (kind: 'text' | 'logo' | 'sponsor') => (event: React.PointerEvent<HTMLDivElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    const cur = kind === 'text' ? textOverlay : kind === 'logo' ? logoOverlay : sponsorOverlay;
    overlayDragRef.current = { kind, startX: event.clientX, startY: event.clientY, x: cur.x, y: cur.y };
  };

  const onOverlayDragMove = (event: React.PointerEvent<HTMLDivElement>) => {
    const start = overlayDragRef.current;
    if (!start || !box) return;
    const nx = start.x + (event.clientX - start.startX) / box.width;
    const ny = start.y + (event.clientY - start.startY) / box.height;
    if (start.kind === 'text') setTextOverlay({ x: nx, y: ny });
    else if (start.kind === 'logo') setLogoOverlay({ x: nx, y: ny });
    else setSponsorOverlay({ x: nx, y: ny });
  };

  const endOverlayDrag = (event: React.PointerEvent<HTMLDivElement>) => {
    overlayDragRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  const overlayResizeRef = useRef<{
    kind: 'text' | 'logo' | 'sponsor';
    startX: number;
    startY: number;
    size: number;
  } | null>(null);

  const onOverlayResizeDown = (kind: 'text' | 'logo' | 'sponsor') => (event: React.PointerEvent<HTMLSpanElement>) => {
    if (!editing || !box) return;
    event.preventDefault();
    event.stopPropagation();
    capture(event);
    const cur = kind === 'text' ? textOverlay : kind === 'logo' ? logoOverlay : sponsorOverlay;
    overlayResizeRef.current = { kind, startX: event.clientX, startY: event.clientY, size: cur.size };
  };

  const onOverlayResizeMove = (event: React.PointerEvent<HTMLSpanElement>) => {
    const start = overlayResizeRef.current;
    if (!start || !box) return;
    event.stopPropagation();
    if (start.kind === 'text') {
      setTextOverlay({ size: start.size + (event.clientY - start.startY) / box.height });
    } else if (start.kind === 'logo') {
      setLogoOverlay({ size: start.size + ((event.clientX - start.startX) * 2) / box.width });
    } else {
      setSponsorOverlay({ size: start.size + ((event.clientX - start.startX) * 2) / box.width });
    }
  };

  const endOverlayResize = (event: React.PointerEvent<HTMLSpanElement>) => {
    overlayResizeRef.current = null;
    const target = event.currentTarget;
    if (target.hasPointerCapture?.(event.pointerId)) target.releasePointerCapture(event.pointerId);
  };

  // Same calibration as the background bars: 0–50 at a 720 px-wide frame.
  const blurPx = (blurBox.strength * (box?.width ?? BLUR_REFERENCE_WIDTH)) / BLUR_REFERENCE_WIDTH;
  const overlayBlurScale = (box?.width ?? BLUR_REFERENCE_WIDTH) / BLUR_REFERENCE_WIDTH;

  // The video box in frame percentages: the frame is 100% × 100%, so the same
  // numbers the export uses describe it here.
  const widthPct = video.size * 100;
  const heightPct = box ? ((video.size * box.width) / sourceRatio / box.height) * 100 : 0;
  const leftPct = 50 + video.x * 50 - widthPct / 2;
  const topPct = 50 + video.y * 50 - heightPct / 2;

  return (
    <div ref={containerRef} className="relative flex h-full w-full items-center justify-center">
      {!src ? (
        <div className="relative h-full w-full overflow-hidden rounded-xl">
          {empty}
        </div>
      ) : (
      <div
        className="media-surface relative overflow-hidden rounded-xl bg-black shadow-[0_0_0_1px_rgba(255,255,255,0.08)]"
        style={{
          width: box?.width ?? '100%',
          height: box?.height ?? '100%',
          aspectRatio: String(platformRatio),
        }}
      >
        {/* Background: the same clip blurred, or a flat / gradient fill. */}
        {src && background.mode === 'blur' && (
          <video
            ref={backgroundRef}
            src={src}
            muted
            playsInline
            aria-hidden
            tabIndex={-1}
            className="pointer-events-none absolute inset-0 h-full w-full scale-110 object-cover"
            style={{ filter: `blur(${((background.blur * (box?.width ?? BLUR_REFERENCE_WIDTH)) / BLUR_REFERENCE_WIDTH).toFixed(2)}px)` }}
          />
        )}
        {background.mode === 'color' && (
          <div className="absolute inset-0" style={{ background: background.color }} />
        )}
        {background.mode === 'gradient' && (
          <div
            className="absolute inset-0"
            style={{ background: `linear-gradient(135deg, ${background.from}, ${background.to})` }}
          />
        )}

        {/* Foreground video: width is a fraction of the frame, height follows the
            media's own ratio, position is the normalised centre offset. */}
        {src ? (
          <div
            className="absolute"
            style={{
              left: `${50 + video.x * 50}%`,
              top: `${50 + video.y * 50}%`,
              width: `${widthPct}%`,
              transform: 'translate(-50%, -50%)',
            }}
          >
            <video
              ref={videoRef}
              src={src}
              playsInline
              onLoadedMetadata={(event) => {
                // The ratio itself is owned by App (see sourceRatio), so both
                // previews stay in the same frame.
                onLoadedMetadata?.(event);
              }}
              onTimeUpdate={(event) => {
                const element = event.currentTarget;
                syncBackground(element.currentTime);
                onTimeUpdate?.(event);
              }}
              onPlay={() => {
                void backgroundRef.current?.play().catch(() => { });
                void sponsorRef.current?.play().catch(() => { });
                onPlay?.();
              }}
              onPause={() => {
                backgroundRef.current?.pause();
                sponsorRef.current?.pause();
                onPause?.();
              }}
              style={{
                transform: `rotate(${video.rotation}deg) scaleX(${video.flipH ? -1 : 1}) scaleY(${video.flipV ? -1 : 1})`,
              }}
              className="block h-auto w-full"
            />
          </div>
        ) : (
          <div className="absolute inset-0">{empty}</div>
        )}

        {/* Blur box: hides subtitles or logos burned into the source. It sits
            above the video but below the caption, so our own text stays sharp. */}
        {src && blurBox.enabled && (
          <>
            <div
              className={`absolute z-20 ${editing ? 'cursor-move border border-dashed border-rose-300/60' : 'pointer-events-none'}`}
              style={{
                left: `${blurBox.x * 100}%`,
                top: `${blurBox.y * 100}%`,
                width: `${blurBox.w * 100}%`,
                height: `${blurBox.h * 100}%`,
                backdropFilter: `blur(${blurPx.toFixed(2)}px)`,
                WebkitBackdropFilter: `blur(${blurPx.toFixed(2)}px)`,
              }}
              onPointerDown={onBlurPointerDown}
              onPointerMove={onBlurPointerMove}
              onPointerUp={endBlurDrag}
              onPointerCancel={endBlurDrag}
              title={editing ? 'Drag to move the blur box' : undefined}
            />
            {editing && (
              <div
                className="absolute z-40 flex h-3.5 w-9 -translate-x-1/2 -translate-y-1/2 cursor-move items-center justify-center rounded-full border border-white bg-rose-500 text-[8px] font-bold leading-none text-white"
                style={{ left: `${(blurBox.x + blurBox.w / 2) * 100}%`, top: `${blurBox.y * 100}%` }}
                onPointerDown={onBlurPointerDown}
                onPointerMove={onBlurPointerMove}
                onPointerUp={endBlurDrag}
                onPointerCancel={endBlurDrag}
                title="Drag to move the blur box"
              >
                ⠿
              </div>
            )}
            {editing && ([
              { key: 'nw', cursor: 'cursor-nwse-resize', style: { left: `${blurBox.x * 100}%`, top: `${blurBox.y * 100}%` } },
              { key: 'ne', cursor: 'cursor-nesw-resize', style: { left: `${(blurBox.x + blurBox.w) * 100}%`, top: `${blurBox.y * 100}%` } },
              { key: 'sw', cursor: 'cursor-nesw-resize', style: { left: `${blurBox.x * 100}%`, top: `${(blurBox.y + blurBox.h) * 100}%` } },
              { key: 'se', cursor: 'cursor-nwse-resize', style: { left: `${(blurBox.x + blurBox.w) * 100}%`, top: `${(blurBox.y + blurBox.h) * 100}%` } },
            ] as const).map((handle) => (
              <div
                key={handle.key}
                className={`absolute z-30 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-sm border border-white bg-rose-400 ${handle.cursor}`}
                style={handle.style}
                onPointerDown={onBlurHandleDown(handle.key)}
                onPointerMove={onBlurHandleMove}
                onPointerUp={endBlurResize}
                onPointerCancel={endBlurResize}
                title="Drag to resize the blur box"
              />
            ))}
          </>
        )}

        {/* OCR box: the region "Test OCR" reads. Amber and dashed so it is never
            confused with the blur box; it draws nothing over the video. */}
        {src && ocrBox.enabled && (
          <>
            <div
              className={`absolute z-20 border-2 border-dashed border-amber-400/80 bg-amber-400/10 ${editing ? 'cursor-move' : 'pointer-events-none'}`}
              style={{
                left: `${ocrBox.x * 100}%`,
                top: `${ocrBox.y * 100}%`,
                width: `${ocrBox.w * 100}%`,
                height: `${ocrBox.h * 100}%`,
              }}
              onPointerDown={onOcrPointerDown}
              onPointerMove={onOcrPointerMove}
              onPointerUp={endOcrDrag}
              onPointerCancel={endOcrDrag}
              title={editing ? 'Drag to move the OCR box' : undefined}
            />
            {editing && (
              <div
                className="absolute z-40 flex h-3.5 w-9 -translate-x-1/2 -translate-y-1/2 cursor-move items-center justify-center rounded-full border border-white bg-amber-500 text-[8px] font-bold leading-none text-white"
                style={{ left: `${(ocrBox.x + ocrBox.w / 2) * 100}%`, top: `${ocrBox.y * 100}%` }}
                onPointerDown={onOcrPointerDown}
                onPointerMove={onOcrPointerMove}
                onPointerUp={endOcrDrag}
                onPointerCancel={endOcrDrag}
                title="Drag to move the OCR box"
              >
                ⠿
              </div>
            )}
            {editing && ([
              { key: 'nw', cursor: 'cursor-nwse-resize', style: { left: `${ocrBox.x * 100}%`, top: `${ocrBox.y * 100}%` } },
              { key: 'ne', cursor: 'cursor-nesw-resize', style: { left: `${(ocrBox.x + ocrBox.w) * 100}%`, top: `${ocrBox.y * 100}%` } },
              { key: 'sw', cursor: 'cursor-nesw-resize', style: { left: `${ocrBox.x * 100}%`, top: `${(ocrBox.y + ocrBox.h) * 100}%` } },
              { key: 'se', cursor: 'cursor-nwse-resize', style: { left: `${(ocrBox.x + ocrBox.w) * 100}%`, top: `${(ocrBox.y + ocrBox.h) * 100}%` } },
            ] as const).map((handle) => (
              <div
                key={handle.key}
                className={`absolute z-30 h-3 w-3 -translate-x-1/2 -translate-y-1/2 rounded-sm border border-white bg-amber-400 ${handle.cursor}`}
                style={handle.style}
                onPointerDown={onOcrHandleDown(handle.key)}
                onPointerMove={onOcrHandleMove}
                onPointerUp={endOcrResize}
                onPointerCancel={endOcrResize}
                title="Drag to resize the OCR box"
              />
            ))}
          </>
        )}

        {/* Editing chrome: outline, corner handles, guides, caption box. */}
        {src && editing && (
          <>
            <div
              className="absolute z-10 cursor-move border border-dashed border-sky-400/50"
              style={{ left: `${leftPct}%`, top: `${topPct}%`, width: `${widthPct}%`, height: `${heightPct}%` }}
              onPointerDown={onVideoPointerDown}
              onPointerMove={onVideoPointerMove}
              onPointerUp={endVideoDrag}
              onPointerCancel={endVideoDrag}
              title="Drag to move the video"
            />
            {([
              { key: 'nw', cursor: 'cursor-nwse-resize', style: { left: `${leftPct}%`, top: `${topPct}%` } },
              { key: 'ne', cursor: 'cursor-nesw-resize', style: { right: `${100 - leftPct - widthPct}%`, top: `${topPct}%` } },
              { key: 'sw', cursor: 'cursor-nesw-resize', style: { left: `${leftPct}%`, bottom: `${100 - topPct - heightPct}%` } },
              { key: 'se', cursor: 'cursor-nwse-resize', style: { right: `${100 - leftPct - widthPct}%`, bottom: `${100 - topPct - heightPct}%` } },
            ]).map((handle) => (
              <div
                key={handle.key}
                className={`absolute z-30 h-3 w-3 rounded-sm border border-white bg-sky-400 ${handle.cursor}`}
                style={handle.style}
                onPointerDown={onHandlePointerDown}
                onPointerMove={onHandlePointerMove}
                onPointerUp={endHandleDrag}
                onPointerCancel={endHandleDrag}
                title="Drag a corner to scale"
              />
            ))}
            {guides.x && <div className="pointer-events-none absolute left-1/2 top-0 h-full w-px -translate-x-1/2 bg-emerald-400/80" />}
            {guides.y && <div className="pointer-events-none absolute left-0 top-1/2 h-px w-full -translate-y-1/2 bg-emerald-400/80" />}
          </>
        )}

        {safeZone && (
          <div className="pointer-events-none absolute inset-0">
            <div className="absolute inset-[5%] border border-dashed border-amber-300/50" />
            <div className="absolute inset-x-[5%] bottom-[5%] h-[18%] border border-dashed border-rose-300/40 bg-rose-500/5" />
          </div>
        )}

        {/* Logo image overlay (clear <-> blur + drag + resize) */}
        {src && logoOverlay.enabled && logoOverlay.url && (
          <div
            className={`absolute z-[32] -translate-x-1/2 -translate-y-1/2 select-none ${editing ? 'cursor-move rounded border border-dashed border-sky-400/70' : 'pointer-events-none'}`}
            style={{
              left: `${logoOverlay.x * 100}%`,
              top: `${logoOverlay.y * 100}%`,
              width: `${logoOverlay.size * 100}%`,
            }}
            onPointerDown={onOverlayDragDown('logo')}
            onPointerMove={onOverlayDragMove}
            onPointerUp={endOverlayDrag}
            onPointerCancel={endOverlayDrag}
            title={editing ? 'Drag to move logo' : undefined}
          >
            <img
              src={`${apiBase}${logoOverlay.url}`}
              alt="Logo overlay"
              draggable={false}
              className="block h-auto w-full rounded"
              style={{
                opacity: logoOverlay.opacity,
                filter: logoOverlay.blur > 0.01 ? `blur(${(logoOverlay.blur * overlayBlurScale).toFixed(2)}px)` : undefined,
              }}
            />
            {editing && (
              <span
                className="absolute -bottom-1.5 -right-1.5 h-3 w-3 cursor-nwse-resize rounded-sm border border-white bg-sky-400"
                onPointerDown={onOverlayResizeDown('logo')}
                onPointerMove={onOverlayResizeMove}
                onPointerUp={endOverlayResize}
                onPointerCancel={endOverlayResize}
                title="Drag to resize logo"
              />
            )}
          </div>
        )}

        {/* Sponsor PiP video overlay (clear <-> blur + drag + resize) */}
        {src && sponsorOverlay.enabled && sponsorOverlay.url && (
          <div
            className={`absolute z-[34] -translate-x-1/2 -translate-y-1/2 select-none ${editing ? 'cursor-move rounded border border-dashed border-violet-400/70' : 'pointer-events-none'}`}
            style={{
              left: `${sponsorOverlay.x * 100}%`,
              top: `${sponsorOverlay.y * 100}%`,
              width: `${sponsorOverlay.size * 100}%`,
            }}
            onPointerDown={onOverlayDragDown('sponsor')}
            onPointerMove={onOverlayDragMove}
            onPointerUp={endOverlayDrag}
            onPointerCancel={endOverlayDrag}
            title={editing ? 'Drag to move sponsor video' : undefined}
          >
            <video
              ref={sponsorRef}
              src={`${apiBase}${sponsorOverlay.url}`}
              muted
              playsInline
              loop={sponsorOverlay.loop}
              className="block h-auto w-full rounded"
              style={{
                opacity: sponsorOverlay.opacity,
                filter: sponsorOverlay.blur > 0.01 ? `blur(${(sponsorOverlay.blur * overlayBlurScale).toFixed(2)}px)` : undefined,
              }}
            />
            {editing && (
              <span
                className="absolute -bottom-1.5 -right-1.5 h-3 w-3 cursor-nwse-resize rounded-sm border border-white bg-violet-400"
                onPointerDown={onOverlayResizeDown('sponsor')}
                onPointerMove={onOverlayResizeMove}
                onPointerUp={endOverlayResize}
                onPointerCancel={endOverlayResize}
                title="Drag to resize sponsor video"
              />
            )}
          </div>
        )}

        {/* Custom brand/watermark text overlay (clear <-> blur + drag + resize) */}
        {src && textOverlay.enabled && textOverlay.text.trim() && (
          <div
            className={`absolute z-[36] w-max max-w-[90%] -translate-x-1/2 -translate-y-1/2 whitespace-pre-line break-words text-center font-bold leading-tight select-none ${editing ? 'cursor-move rounded border border-dashed border-amber-300/70 px-1.5 py-0.5' : 'pointer-events-none'}`}
            style={{
              left: `${textOverlay.x * 100}%`,
              top: `${textOverlay.y * 100}%`,
              fontSize: box ? `${Math.max(8, textOverlay.size * box.height)}px` : `${textOverlay.size * 100}%`,
              fontFamily: SEA_SCRIPT_RE.test(textOverlay.text) ? '"Leelawadee UI", sans-serif' : 'Arial, sans-serif',
              color: textOverlay.color,
              opacity: textOverlay.opacity,
              filter: textOverlay.blur > 0.01 ? `blur(${(textOverlay.blur * overlayBlurScale).toFixed(2)}px)` : undefined,
              WebkitTextStroke: `${Math.max(1, (box ? textOverlay.size * box.height : 20) * 0.06).toFixed(1)}px #000000`,
              paintOrder: 'stroke fill',
              textShadow: '0 2px 4px rgba(0,0,0,0.85)',
            }}
            onPointerDown={onOverlayDragDown('text')}
            onPointerMove={onOverlayDragMove}
            onPointerUp={endOverlayDrag}
            onPointerCancel={endOverlayDrag}
            title={editing ? 'Drag to move text overlay' : undefined}
          >
            {textOverlay.text}
            {editing && (
              <span
                className="absolute -bottom-1.5 -right-1.5 h-3 w-3 cursor-ns-resize rounded-sm border border-white bg-amber-400"
                onPointerDown={onOverlayResizeDown('text')}
                onPointerMove={onOverlayResizeMove}
                onPointerUp={endOverlayResize}
                onPointerCancel={endOverlayResize}
                title="Drag to resize text overlay"
              />
            )}
          </div>
        )}

        {src && subtitle.enabled && (
          <div
            className={`absolute z-40 w-max max-w-[90%] -translate-x-1/2 -translate-y-1/2 whitespace-pre-line break-words text-center leading-tight ${editing ? 'cursor-move rounded border border-dashed border-white/40 px-1' : 'pointer-events-none'}`}
            style={{
              left: `${subtitle.x * 100}%`,
              top: `${subtitle.y * 100}%`,
              fontSize: box ? `${Math.max(8, subtitle.size * box.height)}px` : `${subtitle.size * 100}%`,
              fontFamily: SEA_SCRIPT_RE.test(subtitleText || '') ? '"Leelawadee UI", sans-serif' : 'Arial, sans-serif',
            }}
            onPointerDown={onCaptionPointerDown}
            onPointerMove={onCaptionPointerMove}
            onPointerUp={endCaptionDrag}
            onPointerCancel={endCaptionDrag}
            title={editing ? 'Drag to place the caption' : undefined}
          >
            <StyledCaptionBody
              text={subtitleText || 'Caption preview'}
              style={subtitle.style ?? 'default'}
              progress={subtitleText ? subtitleProgress : 0.55}
              cueKey={`${subtitle.style ?? 'default'}-${subtitleCueKey}`}
              fontPx={box ? Math.max(8, subtitle.size * box.height) : 24}
            />
            {editing && (
              <span
                className="absolute -bottom-1.5 -right-1.5 h-3 w-3 cursor-ns-resize rounded-sm border border-white bg-emerald-400"
                onPointerDown={onCaptionResizeDown}
                onPointerMove={onCaptionResizeMove}
                onPointerUp={endCaptionResize}
                onPointerCancel={endCaptionResize}
                title="Drag to resize the caption"
              />
            )}
          </div>
        )}
      </div>
      )}
    </div>
  );
}

interface DubbedPreviewFrameProps {
  src: string;
  sourceRatio: number;
  hasSource: boolean;
  videoRef: React.RefObject<HTMLVideoElement>;
  onLoadedMetadata?: (event: React.SyntheticEvent<HTMLVideoElement>) => void;
  onTimeUpdate?: (event: React.SyntheticEvent<HTMLVideoElement>) => void;
  onPlay?: () => void;
  onPause?: () => void;
  empty?: React.ReactNode;
}

/**
 * Framed player for Dubbed preview: uses the exact same ResizeObserver aspect-ratio
 * fit as PreviewCanvas so vertical (9:16), horizontal (16:9), and square videos
 * sit cleanly inside rounded corners with zero black pillarbox/letterbox bars.
 */
export function DubbedPreviewFrame({
  src,
  sourceRatio,
  hasSource,
  videoRef,
  onLoadedMetadata,
  onTimeUpdate,
  onPlay,
  onPause,
  empty,
}: DubbedPreviewFrameProps) {
  const { platform } = useDesignStore();
  const containerRef = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<{ width: number; height: number } | null>(null);
  const [videoRatio, setVideoRatio] = useState<number | null>(null);

  useEffect(() => {
    setVideoRatio(null);
  }, [src]);

  const fallbackRatio = DESIGN_PLATFORMS[platform].ratio ?? sourceRatio;
  const activeRatio = src && videoRatio ? videoRatio : fallbackRatio;

  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const measure = () => {
      const width = element.clientWidth;
      const height = element.clientHeight;
      if (!width || !height) return;
      const fitWidth = Math.min(width, height * activeRatio);
      setBox({ width: Math.floor(fitWidth), height: Math.floor(fitWidth / activeRatio) });
    };
    measure();
    const observer = new ResizeObserver(measure);
    observer.observe(element);
    return () => observer.disconnect();
  }, [activeRatio]);

  return (
    <div ref={containerRef} className="relative flex h-full w-full items-center justify-center">
      {!src && !hasSource ? (
        <div className="relative h-full w-full overflow-hidden rounded-xl">
          {empty}
        </div>
      ) : src ? (
        <div
          className="media-surface relative overflow-hidden rounded-xl bg-black shadow-[0_0_0_1px_rgba(255,255,255,0.08)]"
          style={{
            width: box?.width ?? '100%',
            height: box?.height ?? '100%',
            aspectRatio: String(activeRatio),
          }}
        >
          <video
            key={src}
            ref={videoRef}
            src={src}
            playsInline
            preload="metadata"
            onTimeUpdate={onTimeUpdate}
            onLoadedMetadata={(event) => {
              const { videoWidth, videoHeight } = event.currentTarget;
              if (videoWidth > 0 && videoHeight > 0) {
                setVideoRatio(videoWidth / videoHeight);
              }
              onLoadedMetadata?.(event);
            }}
            onPlay={onPlay}
            onPause={onPause}
            className="block h-full w-full object-contain"
          />
        </div>
      ) : (
        <div
          className="relative overflow-hidden rounded-xl"
          style={{
            width: box?.width ?? '100%',
            height: box?.height ?? '100%',
            aspectRatio: String(activeRatio),
          }}
        >
          {empty}
        </div>
      )}
    </div>
  );
}
