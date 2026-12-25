import { useRef, useState } from 'react';
import {
  Blend,
  Captions,
  Droplets,
  Film,
  FlipHorizontal,
  FlipVertical,
  Hand,
  Image as ImageIcon,
  Layers,
  Monitor,
  Palette,
  Repeat,
  RotateCw,
  Scan,
  ShieldCheck,
  Smartphone,
  Sparkles,
  Square,
  Type,
  Upload,
  WandSparkles,
} from 'lucide-react';
import type { LucideIcon } from 'lucide-react';
import { BACKGROUND_MODES, CAPTION_STYLES, DESIGN_PLATFORMS, useDesignStore } from '../store/useDesignStore';
import type { BackgroundMode, CaptionStyle, DesignPlatform } from '../store/useDesignStore';

/**
 * A bordered group with its label sitting on the top border, like a fieldset.
 * The label shares the toolbar's background so it cuts the line cleanly.
 */
function Category({ label, icon: Icon, children, className = '' }: {
  label: string;
  icon: LucideIcon;
  children: React.ReactNode;
  className?: string;
}) {
  return (
    <div
      role="group"
      aria-label={label}
      className={`relative min-w-0 rounded-xl border border-white/10 px-3 pb-2.5 pt-3 ${className}`}
    >
      <span className="pointer-events-none absolute -top-[9px] left-3 inline-flex items-center gap-1.5 bg-slate-900/70 px-1.5 text-[10px] font-medium uppercase tracking-[0.16em] text-slate-400">
        <Icon size={12} className="text-slate-400" />
        {label}
      </span>
      <div className="flex flex-wrap items-center gap-x-3 gap-y-2">{children}</div>
    </div>
  );
}

/** Pill inside a segmented control. */
function Segment({ active, onClick, title, children }: {
  active: boolean;
  onClick: () => void;
  title?: string;
  children: React.ReactNode;
}) {
  return (
    <button
      type="button"
      onClick={onClick}
      aria-pressed={active}
      title={title}
      className={`inline-flex items-center gap-1 rounded-lg px-2.5 py-1.5 text-[11px] font-medium transition focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/60 ${
        active
          ? 'bg-sky-500/20 text-sky-100 shadow-[inset_0_0_0_1px_rgba(56,189,248,0.35)]'
          : 'text-slate-400 hover:bg-white/5 hover:text-slate-100'
      }`}
    >
      {children}
    </button>
  );
}

function Segmented({ label, children }: { label: string; children: React.ReactNode }) {
  return (
    <div
      role="group"
      aria-label={label}
      className="flex shrink-0 items-center gap-0.5 rounded-xl border border-white/10 bg-slate-900/70 p-0.5"
    >
      {children}
    </div>
  );
}

function ValueChip({ children }: { children: React.ReactNode }) {
  return (
    <span className="min-w-[2.25rem] rounded-md bg-white/5 px-1.5 py-0.5 text-center text-[10px] font-medium tabular-nums text-slate-200">
      {children}
    </span>
  );
}

function Range({ label, value, min, max, step = 1, display, ariaLabel, onChange, compact = false, title }: {
  label: string;
  value: number;
  min: number;
  max: number;
  step?: number;
  display: React.ReactNode;
  ariaLabel: string;
  onChange: (value: number) => void;
  compact?: boolean;
  title?: string;
}) {
  return (
    <label className="inline-flex shrink-0 items-center gap-2 text-[11px] text-slate-400" title={title}>
      <span className="whitespace-nowrap">{label}</span>
      <input
        type="range"
        min={min}
        max={max}
        step={step}
        value={value}
        onChange={(event) => onChange(Number(event.target.value))}
        aria-label={ariaLabel}
        className={`h-1.5 cursor-pointer accent-sky-500 ${compact ? 'w-14' : 'w-20'}`}
      />
      <ValueChip>{display}</ValueChip>
    </label>
  );
}

/** Compact switch replacing the old bare checkboxes. */
function Switch({ checked, onChange, label, icon: Icon, title, tone = 'sky' }: {
  checked: boolean;
  onChange: (value: boolean) => void;
  label: string;
  icon: LucideIcon;
  title?: string;
  tone?: 'sky' | 'amber' | 'rose' | 'emerald';
}) {
  const onColor = {
    sky: 'bg-sky-500',
    amber: 'bg-amber-500',
    rose: 'bg-rose-500',
    emerald: 'bg-emerald-500',
  }[tone];

  return (
    <button
      type="button"
      role="switch"
      aria-checked={checked}
      title={title}
      onClick={() => onChange(!checked)}
      className="inline-flex shrink-0 items-center gap-1.5 rounded-lg px-1.5 py-1 text-[11px] text-slate-300 transition hover:bg-white/5 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/60"
    >
      <span className={`relative h-4 w-7 shrink-0 rounded-full transition-colors ${checked ? onColor : 'bg-slate-700'}`}>
        <span
          className={`absolute top-0.5 h-3 w-3 rounded-full bg-white shadow-sm transition-all ${
            checked ? 'left-3.5' : 'left-0.5'
          }`}
        />
      </span>
      <Icon size={12} className={checked ? 'text-slate-200' : 'text-slate-500'} />
      <span className="whitespace-nowrap">{label}</span>
    </button>
  );
}

function ColorSwatch({ value, onChange, label }: {
  value: string;
  onChange: (value: string) => void;
  label: string;
}) {
  return (
    <input
      type="color"
      value={value}
      onChange={(event) => onChange(event.target.value)}
      aria-label={label}
      title={label}
      className="h-6 w-8 shrink-0 cursor-pointer rounded-lg border border-white/15 bg-transparent p-0.5"
    />
  );
}

const PLATFORM_ICONS: Record<DesignPlatform, LucideIcon> = {
  original: Sparkles,
  vertical: Smartphone,
  standard: Monitor,
  square: Square,
};

const BACKGROUND_ICONS: Record<BackgroundMode, LucideIcon> = {
  blur: Blend,
  color: Palette,
  gradient: WandSparkles,
};

/**
 * Controls for the canvas that sits over both previews.
 *
 * It only edits normalised values — the preview components and the FFmpeg export
 * both read them — so nothing here depends on the current preview's pixel size.
 *
 * The OCR controls need the project and the backend, which this bar does not
 * own, so the parent passes the action and the latest result down.
 */
export function DesignBar({ onTestOcr, onExtractOcr, ocrBusy = false, ocrExtracting = false, ocrMessage = null }: {
  onTestOcr?: () => void;
  onExtractOcr?: () => void;
  ocrBusy?: boolean;
  ocrExtracting?: boolean;
  ocrMessage?: string | null;
} = {}) {
  const {
    platform, editing, background, video, subtitle, blurBox, ocrBox,
    textOverlay, logoOverlay, sponsorOverlay, safeZone,
    setPlatform, setEditing, setBackground, setVideo, setSubtitle, setBlurBox, setOcrBox,
    setTextOverlay, setLogoOverlay, setSponsorOverlay, toggleSafeZone, reset,
  } = useDesignStore();

  const apiBase = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
  const logoInputRef = useRef<HTMLInputElement>(null);
  const sponsorInputRef = useRef<HTMLInputElement>(null);
  const [uploadBusy, setUploadBusy] = useState<'logo' | 'sponsor' | null>(null);
  const [uploadError, setUploadError] = useState<string | null>(null);

  const handleOverlayUpload = async (kind: 'logo' | 'sponsor', file: File | undefined) => {
    if (!file) return;
    setUploadBusy(kind);
    setUploadError(null);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(`${apiBase}/api/overlays/upload?kind=${kind}`, {
        method: 'POST',
        body: form,
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        throw new Error(err.detail || `Upload failed (HTTP ${res.status})`);
      }
      const data = await res.json() as { filename: string; url: string };
      if (kind === 'logo') {
        setLogoOverlay({ enabled: true, filename: data.filename, url: data.url });
      } else {
        setSponsorOverlay({ enabled: true, filename: data.filename, url: data.url });
      }
    } catch (error) {
      setUploadError(error instanceof Error ? error.message : 'Upload failed.');
    } finally {
      setUploadBusy(null);
    }
  };

  return (
    <section className="rounded-2xl border border-white/10 bg-slate-900/70 p-3">
      {/* Row 1 — output frame and background */}
      <div className="flex flex-wrap items-stretch gap-2.5">
        <Category label="Canvas" icon={WandSparkles} className="flex-1">
          <Segmented label="Platform frame">
            {(Object.keys(DESIGN_PLATFORMS) as DesignPlatform[]).map((key) => {
              const Icon = PLATFORM_ICONS[key];
              return (
                <Segment
                  key={key}
                  active={platform === key}
                  onClick={() => setPlatform(key)}
                  title={DESIGN_PLATFORMS[key].hint}
                >
                  <Icon size={12} />
                  {DESIGN_PLATFORMS[key].label}
                </Segment>
              );
            })}
          </Segmented>
        </Category>

        <Category label="Background" icon={Palette} className="flex-[1.35]">
          <Segmented label="Background">
            {(Object.keys(BACKGROUND_MODES) as BackgroundMode[]).map((key) => {
              const Icon = BACKGROUND_ICONS[key];
              return (
                <Segment
                  key={key}
                  active={background.mode === key}
                  onClick={() => setBackground({ mode: key })}
                >
                  <Icon size={12} />
                  {BACKGROUND_MODES[key]}
                </Segment>
              );
            })}
          </Segmented>

          {background.mode === 'blur' && (
            <Range
              compact
              label="Blur"
              value={background.blur}
              min={0}
              max={50}
              display={background.blur}
              ariaLabel="Background blur"
              onChange={(value) => setBackground({ blur: value })}
            />
          )}
          {background.mode === 'color' && (
            <ColorSwatch
              value={background.color}
              onChange={(value) => setBackground({ color: value })}
              label="Background colour"
            />
          )}
          {background.mode === 'gradient' && (
            <span className="inline-flex items-center gap-1.5">
              <ColorSwatch
                value={background.from}
                onChange={(value) => setBackground({ from: value })}
                label="Gradient start"
              />
              <span className="text-[10px] text-slate-500">→</span>
              <ColorSwatch
                value={background.to}
                onChange={(value) => setBackground({ to: value })}
                label="Gradient end"
              />
            </span>
          )}
        </Category>

        <button
          type="button"
          onClick={reset}
          title="Reset the video position, scale, rotation, flips, caption, blur box and OCR box"
          className="self-center rounded-lg border border-white/10 bg-slate-900/70 px-2.5 py-1.5 text-[11px] font-medium text-slate-300 transition hover:border-sky-500/40 hover:text-slate-100 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/60"
        >
          Reset
        </button>
      </div>

      {/* Row 2 — transform and overlays */}
      <div className="mt-2.5 flex flex-wrap items-stretch gap-2.5">
        <Category label="Transform" icon={RotateCw} className="min-w-[260px] flex-1">
          <Range
            label="Rotate"
            value={video.rotation}
            min={-180}
            max={180}
            display={`${video.rotation}°`}
            ariaLabel="Video rotation"
            onChange={(value) => setVideo({ rotation: value })}
          />
          <Segmented label="Flip video">
            <Segment
              active={video.flipH}
              onClick={() => setVideo({ flipH: !video.flipH })}
              title="Mirror left to right"
            >
              <FlipHorizontal size={12} />
              Flip H
            </Segment>
            <Segment
              active={video.flipV}
              onClick={() => setVideo({ flipV: !video.flipV })}
              title="Mirror top to bottom"
            >
              <FlipVertical size={12} />
              Flip V
            </Segment>
          </Segmented>
        </Category>

        <Category label="Overlays" icon={Layers} className="min-w-[300px] flex-[1.5]">
          <Switch
            checked={subtitle.enabled}
            onChange={(value) => setSubtitle({ enabled: value })}
            label="Caption"
            icon={Captions}
            title="Show captions on the preview and burn them into the exported video"
          />
          <Range
            compact
            label="Size"
            value={Math.round(subtitle.size * 100)}
            min={2}
            max={20}
            display={`${Math.round(subtitle.size * 100)}%`}
            ariaLabel="Caption text size"
            title="Caption font size as a percentage of video height (matches exported MP4)"
            onChange={(value) => setSubtitle({ size: value / 100 })}
          />
          <Range
            compact
            label="Words/cue"
            value={subtitle.wordsPerLine}
            min={0}
            max={12}
            display={subtitle.wordsPerLine === 0 ? 'all' : subtitle.wordsPerLine}
            ariaLabel="Words per subtitle cue"
            title="Each cue shows at most this many words and advances through the line while it plays (0 = the whole line)"
            onChange={(value) => setSubtitle({ wordsPerLine: value })}
          />
          <Switch
            checked={blurBox.enabled}
            onChange={(value) => setBlurBox({ enabled: value })}
            label="Blur box"
            icon={Droplets}
            tone="rose"
            title="Hides subtitles or logos burned into the source video"
          />
          {blurBox.enabled && (
            <Range
              compact
              label="Strength"
              value={blurBox.strength}
              min={0}
              max={50}
              display={blurBox.strength}
              ariaLabel="Blur box strength"
              onChange={(value) => setBlurBox({ strength: value })}
            />
          )}
          <Switch
            checked={ocrBox.enabled}
            onChange={(value) => setOcrBox({ enabled: value })}
            label="OCR box"
            icon={Scan}
            tone="amber"
            title="Marks where burned-in subtitles sit, so OCR can read them from any frame"
          />
          {ocrBox.enabled && onTestOcr && (
            <button
              type="button"
              onClick={onTestOcr}
              disabled={ocrBusy || ocrExtracting}
              title="Read the frame under the box and show the text it finds"
              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/25 disabled:cursor-wait disabled:opacity-60"
            >
              <Scan size={12} />
              {ocrBusy ? 'Reading…' : 'Test OCR'}
            </button>
          )}
          {ocrBox.enabled && onExtractOcr && (
            <button
              type="button"
              onClick={onExtractOcr}
              disabled={ocrBusy || ocrExtracting}
              title="Read the box across the whole video and replace the transcript with what it finds"
              className="inline-flex shrink-0 items-center gap-1 rounded-lg border border-amber-400/40 bg-amber-500/15 px-2 py-1.5 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/25 disabled:cursor-wait disabled:opacity-60"
            >
              {ocrExtracting ? 'Extracting…' : 'Extract subtitles'}
            </button>
          )}
          <Switch
            checked={safeZone}
            onChange={toggleSafeZone}
            label="Safe zone"
            icon={ShieldCheck}
            tone="amber"
            title="Show the safe-area guide on the previews"
          />
          <Switch
            checked={editing}
            onChange={setEditing}
            label="Handles"
            icon={Hand}
            tone="emerald"
            title="Show the drag handles and snap guides on the previews"
          />
        </Category>
      </div>

      {/* Row 3 — caption style presets (always visible; picking a style enables Caption) */}
      <div className={`mt-2.5 flex flex-wrap items-stretch gap-2.5 ${subtitle.enabled ? '' : 'opacity-65'}`}>
        <Category label="Caption style" icon={Captions} className="w-full">
          <div role="group" aria-label="Caption style presets" className="flex flex-wrap items-center gap-1.5">
            {(Object.keys(CAPTION_STYLES) as CaptionStyle[]).map((key) => {
              const info = CAPTION_STYLES[key];
              const active = subtitle.enabled && (subtitle.style ?? 'default') === key;
              return (
                <button
                  key={key}
                  type="button"
                  aria-pressed={active}
                  title={info.hint}
                  onClick={() => setSubtitle({ enabled: true, style: key })}
                  className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] transition focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-400/60 ${
                    active
                      ? 'border-sky-400/60 bg-sky-500/20 text-white shadow-[0_0_0_1px_rgba(56,189,248,0.25)]'
                      : 'border-white/10 bg-slate-950/60 text-slate-300 hover:border-white/25 hover:bg-white/5'
                  }`}
                >
                  <span className={`text-[11px] leading-none ${info.previewClass}`}>Aa</span>
                  <span className="font-medium">{info.label}</span>
                </button>
              );
            })}
          </div>
        </Category>
      </div>

      {/* Row 4 — Brand & Sponsor overlays: custom text, logo image, sponsor PiP video (all resizable + clear<->blur) */}
      <div className="mt-2.5 flex flex-wrap items-stretch gap-2.5">
        <Category label="Brand & Sponsor" icon={Sparkles} className="w-full">
          {/* Hidden file pickers */}
          <input
            ref={logoInputRef}
            type="file"
            accept=".png,.jpg,.jpeg,.webp,.gif"
            className="hidden"
            onChange={(e) => {
              void handleOverlayUpload('logo', e.target.files?.[0]);
              e.target.value = '';
            }}
          />
          <input
            ref={sponsorInputRef}
            type="file"
            accept=".mp4,.mov,.webm,.mkv,.m4v"
            className="hidden"
            onChange={(e) => {
              void handleOverlayUpload('sponsor', e.target.files?.[0]);
              e.target.value = '';
            }}
          />

          <div className="flex w-full flex-col gap-2">
            {/* 1. Custom Text Overlay */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-white/10 bg-slate-950/50 px-2.5 py-1.5">
              <Switch
                checked={textOverlay.enabled}
                onChange={(value) => setTextOverlay({ enabled: value })}
                label="Text"
                icon={Type}
                tone="amber"
                title="Add custom text / watermark (draggable & resizable on preview)"
              />
              <input
                type="text"
                value={textOverlay.text}
                onChange={(e) => setTextOverlay({ text: e.target.value, ...(e.target.value.trim() && !textOverlay.enabled ? { enabled: true } : {}) })}
                placeholder="Type text / channel name (Khmer or English)…"
                className="min-w-[180px] flex-1 rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1 text-[11px] text-slate-100 placeholder:text-slate-500 focus:border-amber-400/50 focus:outline-none"
              />
              {textOverlay.enabled && (
                <>
                  <ColorSwatch
                    value={textOverlay.color}
                    onChange={(value) => setTextOverlay({ color: value })}
                    label="Text colour"
                  />
                  <Range
                    compact
                    label="Size"
                    value={Math.round(textOverlay.size * 100)}
                    min={2}
                    max={18}
                    display={`${Math.round(textOverlay.size * 100)}%`}
                    ariaLabel="Text overlay size"
                    onChange={(value) => setTextOverlay({ size: value / 100 })}
                  />
                  <Range
                    compact
                    label="Blur"
                    value={Math.round(textOverlay.blur)}
                    min={0}
                    max={20}
                    display={textOverlay.blur <= 0 ? 'Clear' : Math.round(textOverlay.blur)}
                    ariaLabel="Text overlay blur"
                    title="0 = crystal clear, higher = blurred"
                    onChange={(value) => setTextOverlay({ blur: value })}
                  />
                  <Range
                    compact
                    label="Opacity"
                    value={Math.round(textOverlay.opacity * 100)}
                    min={10}
                    max={100}
                    step={5}
                    display={`${Math.round(textOverlay.opacity * 100)}%`}
                    ariaLabel="Text overlay opacity"
                    onChange={(value) => setTextOverlay({ opacity: value / 100 })}
                  />
                </>
              )}
            </div>

            {/* 2. Logo Image Overlay */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-white/10 bg-slate-950/50 px-2.5 py-1.5">
              <Switch
                checked={logoOverlay.enabled}
                onChange={(value) => setLogoOverlay({ enabled: value })}
                label="Logo"
                icon={ImageIcon}
                tone="sky"
                title="Add PNG/JPG/WebP logo (draggable & resizable on preview)"
              />
              <button
                type="button"
                onClick={() => logoInputRef.current?.click()}
                disabled={uploadBusy !== null}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-50"
              >
                <Upload size={11} />
                {uploadBusy === 'logo' ? 'Uploading…' : logoOverlay.filename ? 'Change logo' : 'Upload logo'}
              </button>
              {logoOverlay.filename && (
                <span className="max-w-[140px] truncate font-mono text-[10px] text-slate-400" title={logoOverlay.filename}>
                  {logoOverlay.filename}
                </span>
              )}
              {logoOverlay.enabled && logoOverlay.url && (
                <>
                  <Range
                    compact
                    label="Size"
                    value={Math.round(logoOverlay.size * 100)}
                    min={5}
                    max={80}
                    display={`${Math.round(logoOverlay.size * 100)}%`}
                    ariaLabel="Logo size"
                    onChange={(value) => setLogoOverlay({ size: value / 100 })}
                  />
                  <Range
                    compact
                    label="Blur"
                    value={Math.round(logoOverlay.blur)}
                    min={0}
                    max={25}
                    display={logoOverlay.blur <= 0 ? 'Clear' : Math.round(logoOverlay.blur)}
                    ariaLabel="Logo blur"
                    title="0 = crystal clear, higher = blurred"
                    onChange={(value) => setLogoOverlay({ blur: value })}
                  />
                  <Range
                    compact
                    label="Opacity"
                    value={Math.round(logoOverlay.opacity * 100)}
                    min={10}
                    max={100}
                    step={5}
                    display={`${Math.round(logoOverlay.opacity * 100)}%`}
                    ariaLabel="Logo opacity"
                    onChange={(value) => setLogoOverlay({ opacity: value / 100 })}
                  />
                </>
              )}
            </div>

            {/* 3. Sponsor PiP Video Overlay */}
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1.5 rounded-lg border border-white/10 bg-slate-950/50 px-2.5 py-1.5">
              <Switch
                checked={sponsorOverlay.enabled}
                onChange={(value) => setSponsorOverlay({ enabled: value })}
                label="Sponsor video"
                icon={Film}
                tone="emerald"
                title="Add Picture-in-Picture sponsor video (draggable & resizable on preview)"
              />
              <button
                type="button"
                onClick={() => sponsorInputRef.current?.click()}
                disabled={uploadBusy !== null}
                className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-emerald-500/35 bg-emerald-500/10 px-2.5 py-1 text-[11px] font-medium text-emerald-200 transition hover:bg-emerald-500/20 disabled:opacity-50"
              >
                <Upload size={11} />
                {uploadBusy === 'sponsor' ? 'Uploading…' : sponsorOverlay.filename ? 'Change video' : 'Upload sponsor'}
              </button>
              {sponsorOverlay.filename && (
                <span className="max-w-[140px] truncate font-mono text-[10px] text-slate-400" title={sponsorOverlay.filename}>
                  {sponsorOverlay.filename}
                </span>
              )}
              {sponsorOverlay.enabled && sponsorOverlay.url && (
                <>
                  <Range
                    compact
                    label="Size"
                    value={Math.round(sponsorOverlay.size * 100)}
                    min={8}
                    max={90}
                    display={`${Math.round(sponsorOverlay.size * 100)}%`}
                    ariaLabel="Sponsor video size"
                    onChange={(value) => setSponsorOverlay({ size: value / 100 })}
                  />
                  <Range
                    compact
                    label="Blur"
                    value={Math.round(sponsorOverlay.blur)}
                    min={0}
                    max={25}
                    display={sponsorOverlay.blur <= 0 ? 'Clear' : Math.round(sponsorOverlay.blur)}
                    ariaLabel="Sponsor video blur"
                    title="0 = crystal clear, higher = blurred"
                    onChange={(value) => setSponsorOverlay({ blur: value })}
                  />
                  <Range
                    compact
                    label="Opacity"
                    value={Math.round(sponsorOverlay.opacity * 100)}
                    min={10}
                    max={100}
                    step={5}
                    display={`${Math.round(sponsorOverlay.opacity * 100)}%`}
                    ariaLabel="Sponsor video opacity"
                    onChange={(value) => setSponsorOverlay({ opacity: value / 100 })}
                  />
                  <Switch
                    checked={sponsorOverlay.loop}
                    onChange={(value) => setSponsorOverlay({ loop: value })}
                    label="Loop"
                    icon={Repeat}
                    tone="emerald"
                    title="Loop sponsor video until the main video ends"
                  />
                </>
              )}
            </div>
          </div>
        </Category>
      </div>

      {uploadError && (
        <p className="mt-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-200">
          {uploadError}
        </p>
      )}

      {ocrMessage && (
        <p
          className="mt-2.5 truncate rounded-lg bg-slate-950/60 px-2.5 py-1.5 text-[11px] text-slate-300"
          title={ocrMessage}
        >
          <span className="font-semibold text-amber-300">OCR:</span> {ocrMessage}
        </p>
      )}
    </section>
  );
}
