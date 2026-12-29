import { useCallback, useEffect, useRef, useState } from 'react';
import {
  AudioLines,
  Cpu,
  Gauge,
  Lock,
  Play,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Upload,
  Users,
  Volume2,
  X,
} from 'lucide-react';

const apiBase = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';

interface VoxCpmHardware {
  device: string;
  quantized_4bit?: boolean;
  gpu?: string | null;
  vram_gb?: number | null;
  ram_available_gb?: number;
  fits?: boolean;
  note?: string | null;
  loaded?: boolean;
}

interface VoxCpmSettings {
  inference_timesteps: number;
  cfg_value: number | null;
  voice_prompt: string;
  voice_lock: boolean;
  auto_diarize: boolean;
  auto_unload: boolean;
}

interface ReferenceItem {
  speaker: string;
  label: string;
  has_reference: boolean;
  is_custom: boolean;
  duration_s: number;
  line_count?: number;
  gender?: 'Male' | 'Female' | null;
}

interface BuiltinVoiceItem {
  id: string;
  name: string;
  khmer_label: string;
  category: string;
  available: boolean;
  duration_s: number;
}

export interface VoxCpmStudioModalProps {
  open: boolean;
  onClose: () => void;
  activeMode: 'voxcpm2' | 'voxcpm_clone';
  onSelectMode: (mode: 'voxcpm2' | 'voxcpm_clone') => void;
  projectId: string | null;
  targetLanguage: string;
  hasSegments: boolean;
  installed: boolean;
  onNotice?: (message: string) => void;
}

const STEP_PRESETS = [
  { steps: 5, label: 'Fast', desc: '~4–5s / line' },
  { steps: 8, label: 'Balanced', desc: '~6–7s / line' },
  { steps: 10, label: 'Studio', desc: '~8–10s / line' },
] as const;

const VOICE_STYLE_BUTTONS = [
  { id: 'auto', label: 'Auto', prompt: '' },
  { id: 'male_narrator', label: 'Calm Male', prompt: 'calm male narrator, clear studio voice, steady pace' },
  { id: 'female_warm', label: 'Warm Female', prompt: 'warm female narrator, clear studio voice, natural tone' },
  { id: 'dramatic', label: 'Dramatic', prompt: 'deep dramatic storyteller, expressive cinematic voice' },
  { id: 'energetic', label: 'Energetic', prompt: 'energetic young narrator, bright clear voice' },
] as const;

export function VoxCpmStudioModal({
  open,
  onClose,
  activeMode,
  onSelectMode,
  projectId,
  targetLanguage,
  hasSegments,
  installed,
  onNotice,
}: VoxCpmStudioModalProps) {
  const [tab, setTab] = useState<'voxcpm2' | 'voxcpm_clone'>(activeMode);
  const [hardware, setHardware] = useState<VoxCpmHardware | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [settings, setSettings] = useState<VoxCpmSettings>({
    inference_timesteps: 10,
    cfg_value: null,
    voice_prompt: '',
    voice_lock: true,
    auto_diarize: true,
    auto_unload: false,
  });
  const [promptDraft, setPromptDraft] = useState('');
  const [references, setReferences] = useState<ReferenceItem[]>([]);
  const [builtinVoices, setBuiltinVoices] = useState<BuiltinVoiceItem[]>([]);
  const [busyAction, setBusyAction] = useState<string | null>(null);
  const [playingSpeaker, setPlayingSpeaker] = useState<string | null>(null);
  const [playingBuiltin, setPlayingBuiltin] = useState<string | null>(null);
  const [refVersion, setRefVersion] = useState(0);
  const audioRef = useRef<HTMLAudioElement | null>(null);
  const uploadInputRef = useRef<HTMLInputElement | null>(null);
  const uploadTargetRef = useRef<string>('__all__');

  useEffect(() => {
    if (open) setTab(activeMode);
  }, [open, activeMode]);

  useEffect(() => {
    if (!open) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose();
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [open, onClose]);

  const refreshStatus = useCallback(async () => {
    try {
      const res = await fetch(`${apiBase}/api/models/voxcpm`);
      if (!res.ok) return;
      const data = await res.json();
      setLoaded(Boolean(data.loaded));
      if (data.hardware) setHardware(data.hardware);
      if (data.settings) {
        setSettings(data.settings);
        setPromptDraft(data.settings.voice_prompt ?? '');
      }
    } catch {
      // Backend may be starting; keep defaults.
    }
  }, []);

  const refreshReferences = useCallback(async () => {
    if (!open || !projectId) {
      setReferences([]);
      return;
    }
    try {
      const res = await fetch(`${apiBase}/api/projects/${projectId}/voxcpm/references`);
      if (!res.ok) return;
      const data = await res.json();
      setReferences(Array.isArray(data.references) ? data.references : []);
    } catch {
      // Ignore transient load error.
    }
  }, [open, projectId]);

  const refreshBuiltinVoices = useCallback(async () => {
    if (!open) return;
    try {
      const res = await fetch(`${apiBase}/api/voxcpm/builtin-voices`);
      if (!res.ok) return;
      const data = await res.json();
      setBuiltinVoices(Array.isArray(data.voices) ? data.voices : []);
    } catch {
      // Ignore transient load error.
    }
  }, [open]);

  useEffect(() => {
    if (open) {
      void refreshStatus();
      void refreshReferences();
      void refreshBuiltinVoices();
    } else {
      audioRef.current?.pause();
      setPlayingSpeaker(null);
      setPlayingBuiltin(null);
    }
  }, [open, refreshStatus, refreshReferences, refreshBuiltinVoices, hasSegments]);

  useEffect(() => {
    return () => {
      audioRef.current?.pause();
      audioRef.current = null;
    };
  }, []);

  if (!open) return null;

  const saveSettings = async (patch: Partial<VoxCpmSettings>) => {
    const next = { ...settings, ...patch };
    setSettings(next);
    try {
      const res = await fetch(`${apiBase}/api/models/voxcpm/settings`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
      if (res.ok) {
        const data = await res.json();
        if (data.model?.settings) setSettings(data.model.settings);
      }
    } catch {
      onNotice?.('Could not save VoxCPM2 settings.');
    }
  };

  const handleUnload = async () => {
    setBusyAction('unload');
    try {
      const res = await fetch(`${apiBase}/api/models/voxcpm/unload`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setLoaded(Boolean(data.model?.loaded));
        if (data.model?.hardware) setHardware(data.model.hardware);
        onNotice?.('VoxCPM2 unloaded from VRAM.');
      } else {
        onNotice?.(`Could not unload VoxCPM2 (HTTP ${res.status}).`);
      }
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Could not unload VoxCPM2.');
    } finally {
      setBusyAction(null);
    }
  };

  const triggerUpload = (speaker: string) => {
    uploadTargetRef.current = speaker;
    if (uploadInputRef.current) {
      uploadInputRef.current.value = '';
      uploadInputRef.current.click();
    }
  };

  const handleFileSelected = async (event: React.ChangeEvent<HTMLInputElement>) => {
    const file = event.target.files?.[0];
    if (!file || !projectId) return;
    const speaker = uploadTargetRef.current;
    setBusyAction(`upload:${speaker}`);
    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch(
        `${apiBase}/api/projects/${projectId}/voxcpm/references/${encodeURIComponent(speaker)}`,
        { method: 'POST', body: form },
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        onNotice?.(err.detail || 'Failed to upload voice reference.');
        return;
      }
      const data = await res.json();
      setReferences(Array.isArray(data.references) ? data.references : []);
      setRefVersion((v) => v + 1);
      onNotice?.(
        speaker === '__all__'
          ? 'Uploaded global custom voice reference for all speakers.'
          : `Uploaded custom voice reference for ${speaker}.`,
      );
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Failed to upload voice reference.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleResetReference = async (speaker: string) => {
    if (!projectId) return;
    setBusyAction(`reset:${speaker}`);
    try {
      const res = await fetch(
        `${apiBase}/api/projects/${projectId}/voxcpm/references/${encodeURIComponent(speaker)}`,
        { method: 'DELETE' },
      );
      if (res.ok) {
        const data = await res.json();
        setReferences(Array.isArray(data.references) ? data.references : []);
        setRefVersion((v) => v + 1);
        onNotice?.(speaker === '__all__' ? 'Removed global voice override.' : `Restored auto reference for ${speaker}.`);
      } else {
        onNotice?.(`Could not reset voice reference (HTTP ${res.status}).`);
      }
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Could not reset voice reference.');
    } finally {
      setBusyAction(null);
    }
  };

  const handlePlayToggle = (speaker: string) => {
    if (!projectId) return;
    if (playingSpeaker === speaker) {
      audioRef.current?.pause();
      setPlayingSpeaker(null);
      return;
    }
    audioRef.current?.pause();
    setPlayingBuiltin(null);
    const url = `${apiBase}/api/projects/${projectId}/voxcpm/references/${encodeURIComponent(speaker)}/audio?v=${refVersion}`;
    const audio = new Audio(url);
    audioRef.current = audio;
    setPlayingSpeaker(speaker);
    audio.onended = () => setPlayingSpeaker(null);
    audio.onerror = () => {
      setPlayingSpeaker(null);
      onNotice?.(`Could not play reference clip for ${speaker}.`);
    };
    void audio.play().catch(() => setPlayingSpeaker(null));
  };

  const handlePlayBuiltin = (voiceId: string) => {
    if (playingBuiltin === voiceId) {
      audioRef.current?.pause();
      setPlayingBuiltin(null);
      return;
    }
    audioRef.current?.pause();
    setPlayingSpeaker(null);
    const url = `${apiBase}/api/voxcpm/builtin-voices/${encodeURIComponent(voiceId)}/audio?t=${Date.now()}`;
    const audio = new Audio(url);
    audioRef.current = audio;
    setPlayingBuiltin(voiceId);
    audio.onended = () => setPlayingBuiltin(null);
    audio.onerror = () => {
      setPlayingBuiltin(null);
      onNotice?.(`Could not play built-in voice "${voiceId}".`);
    };
    void audio.play().catch(() => setPlayingBuiltin(null));
  };

  const handleDetectCharacters = async () => {
    if (!projectId) return;
    setBusyAction('detect-characters');
    try {
      const res = await fetch(`${apiBase}/api/projects/${projectId}/voxcpm/detect-characters`, {
        method: 'POST',
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        onNotice?.(err.detail || 'Character voice detection failed.');
        return;
      }
      const data = await res.json();
      setReferences(Array.isArray(data.references) ? data.references : []);
      setRefVersion((v) => v + 1);
      onNotice?.(`Detected ${data.speaker_count ?? 1} character voice(s) and extracted their reference clips.`);
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Character voice detection failed.');
    } finally {
      setBusyAction(null);
    }
  };

  const handleAssignBuiltin = async (speaker: string, voiceId: string) => {
    if (!projectId || !voiceId) return;
    setBusyAction(`builtin:${speaker}:${voiceId}`);
    try {
      const res = await fetch(
        `${apiBase}/api/projects/${projectId}/voxcpm/references/${encodeURIComponent(speaker)}/builtin`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ voice_id: voiceId }),
        },
      );
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        onNotice?.(err.detail || 'Could not assign built-in Khmer voice.');
        return;
      }
      const data = await res.json();
      setReferences(Array.isArray(data.references) ? data.references : []);
      setRefVersion((v) => v + 1);
      const voiceName = builtinVoices.find((v) => v.id === voiceId)?.name ?? voiceId;
      onNotice?.(
        speaker === '__all__'
          ? `Assigned "${voiceName}" as global voice reference for all speakers.`
          : `Assigned "${voiceName}" to ${speaker}.`,
      );
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Could not assign built-in voice.');
    } finally {
      setBusyAction(null);
    }
  };

  const defaultCfg = targetLanguage === 'Khmer' ? 2.5 : 2.0;
  const effectiveCfg = settings.cfg_value ?? defaultCfg;
  const deviceLabel = hardware
    ? hardware.device === 'cuda'
      ? hardware.quantized_4bit
        ? `GPU · 4-bit NF4 (${hardware.vram_gb ?? 4} GB VRAM)`
        : `GPU · Full CUDA (${hardware.vram_gb ?? '?'} GB VRAM)`
      : 'CPU Mode'
    : 'Checking device...';

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose();
      }}
    >
      <div className="flex max-h-[88vh] w-full max-w-2xl flex-col overflow-hidden rounded-2xl border border-white/15 bg-slate-950 shadow-2xl">
        {/* Hidden file input for custom voice reference uploads */}
        <input
          ref={uploadInputRef}
          type="file"
          accept="audio/*,.wav,.mp3,.m4a,.ogg,.flac"
          className="hidden"
          onChange={handleFileSelected}
        />

        {/* Modal Header */}
        <div className="flex items-center justify-between border-b border-white/10 px-6 py-4">
          <div className="flex items-center gap-3">
            <div className="flex h-9 w-9 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/15 text-emerald-300">
              <AudioLines size={18} />
            </div>
            <div>
              <h2 className="text-base font-semibold text-white">VoxCPM2 Studio</h2>
              <p className="text-xs text-slate-400">
                Offline English &amp; Khmer dubbing · 48 kHz · Voice Design &amp; Voice Cloning
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg border border-white/10 bg-slate-900 p-1.5 text-slate-400 transition hover:border-white/25 hover:text-white"
            aria-label="Close VoxCPM Studio"
          >
            <X size={16} />
          </button>
        </div>

        {/* Scrollable Body */}
        <div className="space-y-5 overflow-y-auto px-6 py-5">
          {!installed && (
            <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-3 text-xs text-amber-200">
              VoxCPM2 weights are not installed yet. Open <strong>AI Models</strong> in the top bar to download them first.
            </div>
          )}

          {/* Hardware & VRAM Status Bar */}
          <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-white/10 bg-slate-900/70 px-4 py-3">
            <div className="flex flex-wrap items-center gap-2">
              <span
                className={`inline-flex items-center gap-1.5 rounded-full px-3 py-1 text-xs font-semibold ${
                  hardware?.device === 'cuda'
                    ? 'bg-emerald-500/15 text-emerald-300 ring-1 ring-emerald-500/30'
                    : 'bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/30'
                }`}
              >
                <Cpu size={13} />
                {deviceLabel}
              </span>
              {hardware?.gpu && (
                <span className="text-xs text-slate-400">{hardware.gpu}</span>
              )}
              {loaded && (
                <span className="rounded-full bg-sky-500/15 px-2.5 py-0.5 text-xs font-medium text-sky-300">
                  {hardware?.device === 'cuda' ? 'Loaded in VRAM' : 'Loaded in RAM'}
                </span>
              )}
            </div>
            <div className="flex items-center gap-3">
              <label className="flex cursor-pointer items-center gap-1.5 text-xs text-slate-300">
                <input
                  type="checkbox"
                  checked={settings.auto_unload}
                  onChange={(e) => void saveSettings({ auto_unload: e.target.checked })}
                  className="h-3.5 w-3.5 rounded border-white/20 bg-slate-900 accent-sky-400"
                />
                Auto-unload after dub
              </label>
              {loaded && (
                <button
                  type="button"
                  onClick={() => void handleUnload()}
                  disabled={busyAction === 'unload'}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
                >
                  <Trash2 size={12} />
                  {busyAction === 'unload'
                    ? 'Unloading...'
                    : hardware?.device === 'cuda'
                      ? 'Unload VRAM'
                      : 'Unload Model'}
                </button>
              )}
            </div>
          </div>

          {/* Mode Tabs: Normal Dub vs Voice Clone */}
          <div className="grid grid-cols-2 gap-2 rounded-xl border border-white/10 bg-slate-900/60 p-1.5">
            <button
              type="button"
              onClick={() => {
                setTab('voxcpm2');
                onSelectMode('voxcpm2');
              }}
              className={`flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold transition ${
                tab === 'voxcpm2'
                  ? 'bg-sky-500/20 text-sky-100 ring-1 ring-sky-400/50'
                  : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
              }`}
            >
              <Sparkles size={14} />
              Normal Dub (Voice Design)
            </button>
            <button
              type="button"
              onClick={() => {
                setTab('voxcpm_clone');
                onSelectMode('voxcpm_clone');
              }}
              className={`flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold transition ${
                tab === 'voxcpm_clone'
                  ? 'bg-emerald-500/20 text-emerald-100 ring-1 ring-emerald-400/50'
                  : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'
              }`}
            >
              <Volume2 size={14} />
              Voice Clone (Own Voice)
            </button>
          </div>

          {/* Speed / Quality + CFG Guidance */}
          <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
            <div className="rounded-xl border border-white/10 bg-slate-900/50 p-4">
              <div className="mb-2.5 flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                <Gauge size={14} className="text-sky-400" />
                Speed / Quality (Diffusion Steps)
              </div>
              <div className="grid grid-cols-3 gap-2">
                {STEP_PRESETS.map((preset) => {
                  const active = settings.inference_timesteps === preset.steps;
                  return (
                    <button
                      key={preset.steps}
                      type="button"
                      onClick={() => void saveSettings({ inference_timesteps: preset.steps })}
                      className={`rounded-xl border px-2.5 py-2.5 text-center transition ${
                        active
                          ? 'border-sky-400/70 bg-sky-500/20 text-white'
                          : 'border-white/10 bg-slate-950/70 text-slate-400 hover:border-white/25 hover:text-slate-200'
                      }`}
                    >
                      <div className="text-xs font-semibold">{preset.label}</div>
                      <div className="mt-0.5 text-[11px] font-mono opacity-85">{preset.steps} steps</div>
                      <div className="mt-0.5 text-[10px] opacity-60">{preset.desc}</div>
                    </button>
                  );
                })}
              </div>
            </div>

            <div className="rounded-xl border border-white/10 bg-slate-900/50 p-4">
              <div className="mb-2.5 flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-200">Pronunciation Adherence (CFG)</span>
                <span className="flex items-center gap-2 font-mono text-sm font-semibold text-sky-300">
                  {effectiveCfg.toFixed(1)}
                  {settings.cfg_value !== null && (
                    <button
                      type="button"
                      onClick={() => void saveSettings({ cfg_value: null })}
                      className="rounded border border-sky-400/40 bg-sky-500/10 px-1.5 py-0.5 font-sans text-[10px] font-medium text-sky-200 hover:bg-sky-500/20"
                    >
                      Auto ({defaultCfg})
                    </button>
                  )}
                </span>
              </div>
              <input
                type="range"
                min={1.5}
                max={3.5}
                step={0.1}
                value={effectiveCfg}
                onChange={(e) => void saveSettings({ cfg_value: Number(e.target.value) })}
                className="mt-2 w-full accent-sky-400"
              />
              <div className="mt-2 flex justify-between text-[11px] text-slate-400">
                <span>1.5 · More natural</span>
                <span>2.5 · Khmer default</span>
                <span>3.5 · Strict</span>
              </div>
            </div>
          </div>

          {/* Tab A: Normal Dub — Voice Design & Speaker Lock */}
          {tab === 'voxcpm2' && (
            <div className="space-y-3 rounded-xl border border-white/10 bg-slate-900/50 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <span className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                  <Sparkles size={14} className="text-sky-400" />
                  Voice Design Style
                </span>
                <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-emerald-500/25 bg-emerald-500/10 px-2.5 py-1 text-xs text-emerald-200">
                  <input
                    type="checkbox"
                    checked={settings.voice_lock}
                    onChange={(e) => void saveSettings({ voice_lock: e.target.checked })}
                    className="h-3.5 w-3.5 rounded border-white/20 bg-slate-900 accent-emerald-400"
                  />
                  <Lock size={12} />
                  Lock consistent voice per speaker
                </label>
              </div>
              <div className="flex flex-wrap gap-2">
                {VOICE_STYLE_BUTTONS.map((btn) => {
                  const active = settings.voice_prompt === btn.prompt;
                  return (
                    <button
                      key={btn.id}
                      type="button"
                      onClick={() => {
                        setPromptDraft(btn.prompt);
                        void saveSettings({ voice_prompt: btn.prompt });
                      }}
                      className={`rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                        active
                          ? 'border-sky-400/70 bg-sky-500/20 text-white'
                          : 'border-white/10 bg-slate-950/70 text-slate-300 hover:border-white/25 hover:text-white'
                      }`}
                    >
                      {btn.label}
                    </button>
                  );
                })}
              </div>
              <div>
                <label className="mb-1 block text-[11px] text-slate-400">
                  Custom Voice Prompt (optional)
                </label>
                <input
                  type="text"
                  value={promptDraft}
                  onChange={(e) => setPromptDraft(e.target.value)}
                  onBlur={() => {
                    if (promptDraft !== settings.voice_prompt) {
                      void saveSettings({ voice_prompt: promptDraft });
                    }
                  }}
                  placeholder="e.g. calm male narrator, clear studio microphone, warm tone"
                  className="w-full rounded-xl border border-white/10 bg-slate-950/90 px-3.5 py-2.5 text-xs text-slate-100 placeholder:text-slate-500 focus:border-sky-400/60 focus:outline-none"
                />
              </div>
            </div>
          )}

          {/* Tab B: Voice Clone — Built-in Khmer Voices + Reference Voice Manager */}
          {tab === 'voxcpm_clone' && (
            <div className="space-y-4">
              {/* Built-in Khmer Reference Voices Library */}
              {builtinVoices.some((v) => v.available) && (
                <div className="space-y-2.5 rounded-xl border border-emerald-500/20 bg-emerald-500/5 p-4">
                  <div className="flex items-center justify-between gap-2">
                    <div>
                      <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold text-emerald-200">
                        <Sparkles size={13} />
                        Built-in Khmer Reference Voices
                      </h3>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        Preview any bundled Khmer voice and apply it to all speakers, or assign per speaker below.
                      </p>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2 lg:grid-cols-3">
                    {builtinVoices.filter((v) => v.available).map((voice) => (
                      <div
                        key={voice.id}
                        className="flex flex-col justify-between gap-2 rounded-xl border border-white/10 bg-slate-950/80 p-3"
                      >
                        <div>
                          <div className="flex items-center justify-between gap-1">
                            <span className="text-xs font-semibold text-slate-100">{voice.name}</span>
                            <span className="rounded bg-white/5 px-1.5 py-0.5 text-[9px] font-medium text-slate-400">
                              {voice.category}
                            </span>
                          </div>
                          <div className="mt-0.5 text-[11px] text-emerald-300/90">
                            {voice.khmer_label} · {voice.duration_s}s
                          </div>
                        </div>
                        <div className="flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => handlePlayBuiltin(voice.id)}
                            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-slate-900 px-2 py-1 text-[11px] text-slate-200 transition hover:border-sky-400/50 hover:text-sky-200"
                          >
                            {playingBuiltin === voice.id ? <Square size={10} /> : <Play size={10} />}
                            {playingBuiltin === voice.id ? 'Stop' : 'Play'}
                          </button>
                          <button
                            type="button"
                            disabled={!projectId || busyAction === `builtin:__all__:${voice.id}`}
                            onClick={() => void handleAssignBuiltin('__all__', voice.id)}
                            className="flex-1 rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-2 py-1 text-[11px] font-medium text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-40"
                          >
                            Use for All
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <div className="space-y-3 rounded-xl border border-white/10 bg-slate-900/50 p-4">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <div>
                  <h3 className="inline-flex items-center gap-1.5 text-xs font-semibold text-slate-200">
                    <Volume2 size={14} className="text-emerald-400" />
                    Reference Voice Manager
                  </h3>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    Preview auto-extracted speaker clips (from clean vocals), assign a built-in Khmer voice, or upload your own 4–12s clip.
                  </p>
                </div>
                <div className="flex flex-wrap items-center gap-2">
                  <label className="flex cursor-pointer items-center gap-1.5 rounded-lg border border-white/10 bg-slate-950/70 px-2.5 py-1.5 text-[11px] text-slate-300">
                    <input
                      type="checkbox"
                      checked={settings.auto_diarize}
                      onChange={(e) => void saveSettings({ auto_diarize: e.target.checked })}
                      className="h-3.5 w-3.5 rounded border-white/20 bg-slate-900 accent-emerald-400"
                    />
                    Auto-detect on Dub
                  </label>
                  <button
                    type="button"
                    disabled={!projectId || !hasSegments || busyAction === 'detect-characters'}
                    onClick={() => void handleDetectCharacters()}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-1.5 text-xs font-medium text-emerald-100 transition hover:bg-emerald-500/25 disabled:opacity-40"
                  >
                    <Users size={13} />
                    {busyAction === 'detect-characters' ? 'Detecting...' : 'Auto-Detect Characters'}
                  </button>
                  <button
                    type="button"
                    disabled={!projectId || busyAction === 'upload:__all__'}
                    onClick={() => triggerUpload('__all__')}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-3 py-1.5 text-xs font-medium text-sky-100 transition hover:bg-sky-500/25 disabled:opacity-40"
                  >
                    <Upload size={13} />
                    Upload Global Voice
                  </button>
                </div>
              </div>

              {!projectId ? (
                <p className="rounded-lg border border-dashed border-white/10 py-6 text-center text-xs text-slate-500">
                  Import a video first to preview or upload speaker reference clips.
                </p>
              ) : references.length === 0 ? (
                <p className="rounded-lg border border-dashed border-white/10 py-6 text-center text-xs text-slate-500">
                  Transcribe the video to auto-extract each speaker&apos;s reference clip, or upload a global voice above.
                </p>
              ) : (
                <div className="max-h-56 space-y-2 overflow-y-auto pr-1">
                  {references.map((item) => (
                    <div
                      key={item.speaker}
                      className="flex flex-wrap items-center justify-between gap-2 rounded-xl border border-white/10 bg-slate-950/80 px-3.5 py-2.5"
                    >
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-2">
                          <span className="truncate text-xs font-semibold text-slate-100">{item.label}</span>
                          {item.gender && (
                            <span className="rounded-full bg-violet-500/15 px-2 py-0.5 text-[10px] font-medium text-violet-200">
                              {item.gender}
                            </span>
                          )}
                          {typeof item.line_count === 'number' && item.line_count > 0 && (
                            <span className="text-[10px] text-slate-400">
                              {item.line_count} {item.line_count === 1 ? 'line' : 'lines'}
                            </span>
                          )}
                          <span
                            className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                              item.is_custom
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : item.has_reference
                                  ? 'bg-slate-800 text-slate-300'
                                  : 'bg-amber-500/15 text-amber-300'
                            }`}
                          >
                            {item.is_custom
                              ? `Custom · ${item.duration_s}s`
                              : item.has_reference
                                ? `Auto · ${item.duration_s}s`
                                : 'Pending'}
                          </span>
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1.5">
                        {item.speaker !== '__all__' && builtinVoices.some((v) => v.available) && (
                          <select
                            defaultValue=""
                            onChange={(e) => {
                              const val = e.target.value;
                              if (val) {
                                void handleAssignBuiltin(item.speaker, val);
                                e.target.value = '';
                              }
                            }}
                            className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1.5 text-[11px] text-slate-200 focus:border-emerald-400/60 focus:outline-none"
                            title="Assign a built-in Khmer voice to this speaker"
                          >
                            <option value="">Khmer preset...</option>
                            {builtinVoices.filter((v) => v.available).map((v) => (
                              <option key={v.id} value={v.id}>
                                {v.name} ({v.khmer_label})
                              </option>
                            ))}
                          </select>
                        )}
                        {item.has_reference && (
                          <button
                            type="button"
                            onClick={() => handlePlayToggle(item.speaker)}
                            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-sky-400/50 hover:text-sky-200"
                          >
                            {playingSpeaker === item.speaker ? <Square size={12} /> : <Play size={12} />}
                            {playingSpeaker === item.speaker ? 'Stop' : 'Play'}
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busyAction === `upload:${item.speaker}`}
                          onClick={() => triggerUpload(item.speaker)}
                          className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-200 transition hover:border-sky-400/50 hover:text-sky-200 disabled:opacity-40"
                        >
                          <Upload size={12} />
                          Upload
                        </button>
                        {item.is_custom && (
                          <button
                            type="button"
                            disabled={busyAction === `reset:${item.speaker}`}
                            onClick={() => void handleResetReference(item.speaker)}
                            title="Reset to auto-extracted reference"
                            className="inline-flex items-center gap-1 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
                          >
                            <RotateCcw size={12} />
                            Reset
                          </button>
                        )}
                      </div>
                    </div>
                  ))}
                </div>
              )}
              </div>
            </div>
          )}
        </div>

        {/* Footer */}
        <div className="flex items-center justify-between border-t border-white/10 bg-slate-900/40 px-6 py-3">
          <span className="text-xs text-slate-400">
            Active engine: <strong className="text-slate-200">{tab === 'voxcpm_clone' ? 'VoxCPM2 Voice Clone' : 'VoxCPM2 Normal Dub'}</strong>
          </span>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg bg-sky-500 px-4 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-sky-400"
          >
            Done
          </button>
        </div>
      </div>
    </div>
  );
}

interface VoxCpmGpuPackStatus {
  id: string;
  name: string;
  installed: boolean;
  active: boolean;
  restart_required: boolean;
  status: 'available' | 'downloading' | 'installed' | 'error' | 'unavailable';
  progress: number;
  downloaded_mb: number;
  total_mb: number;
  size_mb: number | null;
  error: string | null;
  note: string | null;
  gpu: { name: string; vram_gb: number } | null;
}

export function VoxCpmGpuRuntimeCard({
  endpoint = '/api/models/voxcpm-gpu',
  description = 'Enables 4-bit NF4 GPU acceleration for VoxCPM2 & Voice Clone inside the installed desktop app (~4× faster on 4 GB+ NVIDIA GPUs).',
  restartMessage = 'CUDA PyTorch + 4-bit runtime is installed. Close and reopen DubVibe Studio to switch VoxCPM2 to GPU mode.',
  removedMessage = 'VoxCPM GPU Runtime removed. Restart app to switch back to CPU PyTorch.',
  onNotice,
}: {
  endpoint?: string;
  description?: string;
  restartMessage?: string;
  removedMessage?: string;
  onNotice?: (message: string) => void;
}) {
  const [pack, setPack] = useState<VoxCpmGpuPackStatus | null>(null);
  const [busy, setBusy] = useState(false);

  const load = useCallback(async () => {
    try {
      const res = await fetch(`${apiBase}${endpoint}`);
      if (res.ok) setPack(await res.json());
    } catch {
      // Ignore transient offline error.
    }
  }, [endpoint]);

  useEffect(() => {
    void load();
  }, [load]);

  useEffect(() => {
    if (pack?.status !== 'downloading') return;
    const id = window.setInterval(() => void load(), 1000);
    return () => window.clearInterval(id);
  }, [pack?.status, load]);

  if (!pack) return null;

  const pct = Math.max(0, Math.min(100, Math.round(pack.progress || 0)));
  const hasPartial = !pack.installed && pack.downloaded_mb >= 1;

  const startInstall = async () => {
    setBusy(true);
    try {
      const res = await fetch(`${apiBase}${endpoint}/download`, { method: 'POST' });
      if (!res.ok) {
        const err = await res.json().catch(() => ({}));
        onNotice?.(err.detail || 'Could not start the GPU Runtime download.');
      }
      await load();
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Could not start the GPU Runtime download.');
    } finally {
      setBusy(false);
    }
  };

  const removePack = async () => {
    setBusy(true);
    try {
      const res = await fetch(`${apiBase}${endpoint}`, { method: 'DELETE' });
      if (res.ok) {
        onNotice?.(removedMessage);
      } else {
        onNotice?.(`Could not remove the GPU Runtime pack (HTTP ${res.status}).`);
      }
      await load();
    } catch (error) {
      onNotice?.(error instanceof Error ? error.message : 'Could not remove the GPU Runtime pack.');
    } finally {
      setBusy(false);
    }
  };

  return (
    <div
      className={`mb-3 rounded-xl border p-3 ${
        pack.installed
          ? 'border-emerald-500/30 bg-emerald-500/5'
          : pack.status === 'unavailable'
            ? 'border-white/10 bg-slate-900/60'
            : 'border-white/10 bg-slate-900/80'
      }`}
    >
      <div className="flex items-center gap-3">
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-slate-200">{pack.name}</p>
          <p className="text-[10px] text-slate-500">
            {pack.gpu
              ? `NVIDIA GPU detected: ${pack.gpu.name} · VRAM ${pack.gpu.vram_gb} GB`
              : 'No NVIDIA GPU detected on this machine'}
            {pack.installed && pack.size_mb ? ` · ${(pack.size_mb / 1024).toFixed(1)} GB installed` : ''}
          </p>
          <p className="mt-0.5 text-[10px] text-slate-500">{description}</p>
        </div>

        <span
          className={`shrink-0 rounded-full px-2 py-1 text-[10px] font-semibold ${
            pack.active
              ? 'bg-emerald-500/20 text-emerald-200'
              : pack.restart_required
                ? 'bg-sky-500/20 text-sky-200'
                : pack.status === 'downloading' || hasPartial
                  ? 'bg-amber-500/20 text-amber-200'
                  : pack.status === 'error'
                    ? 'bg-rose-500/20 text-rose-200'
                    : pack.status === 'unavailable'
                      ? 'bg-slate-700/60 text-slate-400'
                      : 'bg-sky-500/20 text-sky-200'
          }`}
        >
          {pack.status === 'unavailable'
            ? 'No NVIDIA GPU'
            : pack.status === 'downloading'
              ? `Downloading ${pct}%`
              : pack.active
                ? '✓ Active on GPU'
                : pack.restart_required
                  ? '✓ Installed · Restart app'
                  : hasPartial
                    ? `Paused · ${pct}%`
                    : pack.status === 'error'
                      ? 'Error'
                      : `~${(pack.total_mb / 1024).toFixed(1)} GB`}
        </span>

        {(pack.status === 'available' || pack.status === 'error') && !pack.installed && (
          <button
            type="button"
            onClick={() => void startInstall()}
            disabled={busy}
            className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
          >
            {hasPartial ? 'Resume' : pack.status === 'error' ? 'Retry' : 'Download'}
          </button>
        )}

        {(pack.installed || hasPartial) && pack.status !== 'downloading' && (
          <button
            type="button"
            onClick={() => void removePack()}
            disabled={busy}
            className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
          >
            Delete
          </button>
        )}
      </div>

      {(pack.status === 'downloading' || hasPartial) && (
        <div className="mt-2">
          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
            <div
              className={`h-full rounded-full transition-all ${
                pack.status === 'downloading'
                  ? 'bg-gradient-to-r from-sky-500 to-emerald-500'
                  : 'bg-amber-500/70'
              }`}
              style={{ width: `${pct}%` }}
            />
          </div>
          <p className="mt-1 text-[10px] text-slate-500">
            {Math.min(Math.round(pack.total_mb), Math.round(pack.downloaded_mb))} MB / ~{Math.round(pack.total_mb)} MB
            {pack.note ? ` · ${pack.note}` : hasPartial ? ' saved — ready to resume' : ''}
          </p>
        </div>
      )}

      {pack.restart_required && (
        <p className="mt-2 rounded border border-sky-500/30 bg-sky-500/10 px-2 py-1 text-[10px] text-sky-200">
          {restartMessage}
        </p>
      )}

      {pack.status === 'error' && pack.error && (
        <p className="mt-2 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">
          {pack.error}
        </p>
      )}
    </div>
  );
}

export function VoxCpmOnnxGpuRuntimeCard({ onNotice }: { onNotice?: (message: string) => void }) {
  return (
    <VoxCpmGpuRuntimeCard
      endpoint="/api/models/voxcpm-onnx-gpu"
      description="Runs VoxCPM2 ONNX 4-bit Fast on an NVIDIA GPU via the ONNX Runtime CUDA provider (CPU stays the automatic fallback). ~1.4 GB download, ~2 GB VRAM."
      restartMessage="ONNX Runtime CUDA is installed. Close and reopen DubVibe Studio to switch VoxCPM2 ONNX to GPU mode (CPU works in the meantime)."
      removedMessage="VoxCPM2 ONNX GPU Runtime removed. Restart DubVibe Studio to finish cleanup and return to the CPU provider."
      onNotice={onNotice}
    />
  );
}
