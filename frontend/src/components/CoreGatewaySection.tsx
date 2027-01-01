import { useState } from 'react';
import {
  Check,
  ExternalLink,
  Globe,
  Loader2,
  Music,
  Play,
  Settings2,
  Square,
  Zap,
} from 'lucide-react';
import type { BgmSplitterInfo, LocalGatewayInfo, WhisperModelInfo } from '../types';

export interface CoreGatewaySectionProps {
  gateways: Record<'9router' | 'gemini_web2api', LocalGatewayInfo> | null;
  demucsModel: WhisperModelInfo | null;
  splitterModel: BgmSplitterInfo | null;
  busyKey: string | null;
  activeStt: string;
  activeTranslate: string;
  onStartGateway: (id: '9router' | 'gemini_web2api') => Promise<void>;
  onStopGateway: (id: '9router' | 'gemini_web2api') => Promise<void>;
  onSaveGatewayConfig: (
    id: '9router' | 'gemini_web2api',
    patch: { endpoint?: string; api_key?: string; asr_model?: string; translate_model?: string },
  ) => Promise<void>;
  onTestGateway: (id: '9router' | 'gemini_web2api') => Promise<{ ok: boolean; latency_ms?: number; reply?: string }>;
  onUseGatewayForFlow: (id: '9router' | 'gemini_web2api') => void;
  onDownloadDemucs: () => Promise<void>;
  onDeleteDemucs: () => Promise<void>;
  onSelectSplitterEngine: (engine: 'auto' | 'studio' | 'light' | 'demucs') => Promise<void>;
  onImportSplitterModels: () => Promise<void>;
  onNotice?: (message: string) => void;
}

export function CoreGatewaySection({
  gateways,
  demucsModel,
  splitterModel,
  busyKey,
  activeStt,
  activeTranslate,
  onStartGateway,
  onStopGateway,
  onSaveGatewayConfig,
  onTestGateway,
  onUseGatewayForFlow,
  onDownloadDemucs,
  onDeleteDemucs,
  onSelectSplitterEngine,
  onImportSplitterModels,
  onNotice,
}: CoreGatewaySectionProps) {
  const [configOpen, setConfigOpen] = useState<'9router' | 'gemini_web2api' | null>(null);
  const [apiKeyDraft, setApiKeyDraft] = useState('');
  const [localBusy, setLocalBusy] = useState<string | null>(null);
  const [testResult, setTestResult] = useState<Record<string, string>>({});

  const nineRouter = gateways?.['9router'] ?? null;
  const web2api = gateways?.['gemini_web2api'] ?? null;

  const runAction = async (key: string, fn: () => Promise<void>) => {
    setLocalBusy(key);
    try {
      await fn();
    } catch (err) {
      onNotice?.(err instanceof Error ? err.message : 'Action failed.');
    } finally {
      setLocalBusy(null);
    }
  };

  const disabled = busyKey !== null || localBusy !== null;

  const renderGatewayConfig = (gw: LocalGatewayInfo) => {
    const modelOptions = gw.models.length > 0 ? gw.models : [gw.asr_model, gw.translate_model];
    const audioOptions = gw.audio_models.length > 0 ? gw.audio_models : modelOptions;
    const isActiveFlow = activeTranslate === gw.id;

    return (
      <div className="mt-3 space-y-2.5 rounded-xl border border-white/10 bg-slate-950/80 p-3 text-xs">
        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2">
          <label className="space-y-1">
            <span className="block text-[11px] text-slate-400">Transcribe (ASR) Model</span>
            <select
              value={gw.asr_model}
              disabled={disabled}
              onChange={(e) =>
                void runAction(`cfg-asr-${gw.id}`, () =>
                  onSaveGatewayConfig(gw.id, { asr_model: e.target.value }),
                )
              }
              className="w-full rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100"
            >
              {!audioOptions.includes(gw.asr_model) && (
                <option value={gw.asr_model}>{gw.asr_model}</option>
              )}
              {audioOptions.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
          <label className="space-y-1">
            <span className="block text-[11px] text-slate-400">Translate Model</span>
            <select
              value={gw.translate_model}
              disabled={disabled}
              onChange={(e) =>
                void runAction(`cfg-tr-${gw.id}`, () =>
                  onSaveGatewayConfig(gw.id, { translate_model: e.target.value }),
                )
              }
              className="w-full rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100"
            >
              {!modelOptions.includes(gw.translate_model) && (
                <option value={gw.translate_model}>{gw.translate_model}</option>
              )}
              {modelOptions.map((m) => (
                <option key={m} value={m}>{m}</option>
              ))}
            </select>
          </label>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <input
            type="password"
            value={apiKeyDraft}
            onChange={(e) => setApiKeyDraft(e.target.value)}
            placeholder={gw.has_api_key ? 'API key saved (enter new key to replace)' : 'Optional API key (leave empty if keyless)'}
            className="min-w-[200px] flex-1 rounded-lg border border-white/10 bg-slate-900 px-2.5 py-1.5 text-xs text-slate-100 placeholder:text-slate-500"
          />
          <button
            type="button"
            disabled={disabled || !apiKeyDraft.trim()}
            onClick={() =>
              void runAction(`cfg-key-${gw.id}`, async () => {
                await onSaveGatewayConfig(gw.id, { api_key: apiKeyDraft.trim() });
                setApiKeyDraft('');
                onNotice?.(`Saved API key for ${gw.name}.`);
              })
            }
            className="rounded-lg border border-sky-500/35 bg-sky-500/15 px-3 py-1.5 text-[11px] font-medium text-sky-200 hover:bg-sky-500/25 disabled:opacity-40"
          >
            Save Key
          </button>
          <button
            type="button"
            disabled={disabled || !gw.running}
            onClick={() =>
              void runAction(`test-${gw.id}`, async () => {
                const res = await onTestGateway(gw.id);
                setTestResult((prev) => ({
                  ...prev,
                  [gw.id]: `OK (${res.latency_ms ?? 0} ms): ${res.reply ?? 'OK'}`,
                }));
              })
            }
            className="rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-1.5 text-[11px] font-medium text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-40"
          >
            Test Ping
          </button>
          <button
            type="button"
            disabled={!gw.running}
            onClick={() => onUseGatewayForFlow(gw.id)}
            className={`rounded-lg px-3 py-1.5 text-[11px] font-semibold transition disabled:opacity-40 ${
              isActiveFlow
                ? 'bg-emerald-500/25 text-emerald-200 border border-emerald-400/40'
                : 'bg-cyan-400 text-slate-950 hover:bg-cyan-300'
            }`}
          >
            {isActiveFlow ? '✓ Active for Translate' : 'Use for Translate (Faster-Whisper STT)'}
          </button>
        </div>

        {testResult[gw.id] && (
          <p className="font-mono text-[11px] text-emerald-300">{testResult[gw.id]}</p>
        )}
      </div>
    );
  };

  return (
    <section
      id="models-step-0"
      className="rounded-2xl border-2 border-cyan-500/35 bg-cyan-500/[0.03] p-4"
    >
      <div className="mb-3 flex items-center gap-2.5 border-b border-cyan-500/20 pb-2.5">
        <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-lg border border-cyan-400/60 bg-cyan-500/15 text-[11px] font-bold text-cyan-200">
          01
        </span>
        <div>
          <h3 className="text-xs font-bold uppercase tracking-[0.14em] text-cyan-100">
            CORE AI GATEWAY &amp; AUDIO SEPARATION
          </h3>
          <p className="text-[11px] text-slate-400">
            Local open-source gateways (9Router · Gemini Web2API) &amp; vocal/BGM splitters
          </p>
        </div>
      </div>

      <div className="space-y-2.5">
        {/* #1 9Router AI Gateway (Port 20128) */}
        {nineRouter && (
          <div className={`rounded-xl border p-3.5 transition ${nineRouter.running ? 'border-emerald-500/35 bg-emerald-500/[0.04]' : 'border-white/10 bg-slate-900/80'}`}>
            <div className="flex flex-wrap items-center gap-3">
              <span className="w-5 text-center font-mono text-[11px] text-slate-500">#1</span>
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-cyan-500/30 bg-cyan-500/10 text-cyan-300">
                <Zap size={16} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="text-sm font-semibold text-white">
                    9Router AI Gateway (Port {nineRouter.port})
                  </p>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      nineRouter.running
                        ? nineRouter.needs_login
                          ? 'bg-amber-500/20 text-amber-200'
                          : 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-slate-700/70 text-slate-300'
                    }`}
                  >
                    {nineRouter.running
                      ? nineRouter.needs_login
                        ? 'Needs Account Sign-In'
                        : 'Running'
                      : nineRouter.installed
                        ? 'Stopped'
                        : 'Not Installed'}
                  </span>
                  {nineRouter.running && (nineRouter.accounts_available ?? 0) > 0 && (
                    <span className="font-mono text-[10px] text-emerald-300/90">
                      {nineRouter.accounts_available} account(s){nineRouter.active_providers?.length ? ` · ${nineRouter.active_providers.join(', ')}` : ''}
                    </span>
                  )}
                  {nineRouter.running && (nineRouter.total_models ?? 0) > 0 && (
                    <span className="font-mono text-[10px] text-slate-400">
                      {nineRouter.total_models} models
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-xs text-slate-400">{nineRouter.description}</p>
                {nineRouter.running && nineRouter.needs_login && (
                  <p className="mt-1 text-[11px] text-amber-200/90">
                    0 provider accounts connected yet — open <strong>Dashboard -&gt; Providers</strong> to sign in (Antigravity/Gemini). While 0 accounts are connected, DubVibe auto-routes to Gemini Web2API (Port 8007) if running.
                  </p>
                )}
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                {nineRouter.running ? (
                  <>
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={() => void runAction('stop-9router', () => onStopGateway('9router'))}
                      className="flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-200 transition hover:bg-amber-500/20 disabled:opacity-40"
                    >
                      {localBusy === 'stop-9router' ? <Loader2 size={12} className="animate-spin" /> : <Square size={11} />}
                      Stop
                    </button>
                    <a
                      href={nineRouter.dashboard_url}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-1.5 rounded-lg border border-emerald-400/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/25"
                    >
                      <Check size={12} />
                      Dashboard
                      <ExternalLink size={11} className="opacity-70" />
                    </a>
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => void runAction('start-9router', () => onStartGateway('9router'))}
                    className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-40"
                  >
                    {localBusy === 'start-9router' ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />}
                    Start 9Router
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setApiKeyDraft('');
                    setConfigOpen((cur) => (cur === '9router' ? null : '9router'));
                  }}
                  title="Configure 9Router models & API key"
                  className="rounded-lg border border-white/10 bg-slate-950 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white"
                >
                  <Settings2 size={14} />
                </button>
              </div>
            </div>
            {configOpen === '9router' && renderGatewayConfig(nineRouter)}
          </div>
        )}

        {/* #2 Demucs AI (Isolate BGM & Clean Vocals) */}
        {demucsModel && (
          <div className={`rounded-xl border p-3.5 ${demucsModel.installed ? 'border-emerald-500/30 bg-emerald-500/[0.04]' : 'border-white/10 bg-slate-900/80'}`}>
            <div className="flex flex-wrap items-center gap-3">
              <span className="w-5 text-center font-mono text-[11px] text-slate-500">#2</span>
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-300">
                <Music size={16} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="text-sm font-semibold text-white">Demucs AI (Isolate BGM &amp; Clean Vocals)</p>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      demucsModel.status === 'downloading'
                        ? 'bg-amber-500/20 text-amber-200'
                        : demucsModel.installed
                          ? 'bg-emerald-500/20 text-emerald-300'
                          : 'bg-slate-700/70 text-slate-300'
                    }`}
                  >
                    {demucsModel.status === 'downloading'
                      ? `Downloading ${Math.round(demucsModel.progress)}%`
                      : demucsModel.installed
                        ? 'Installed'
                        : 'Optional'}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  Separates background music from speech for crisp dubbing &amp; clean ASR vocals.
                </p>
              </div>
              <div className="flex shrink-0 items-center gap-2">
                {!demucsModel.installed && demucsModel.status !== 'downloading' && (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => void runAction('dl-demucs', onDownloadDemucs)}
                    className="rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-40"
                  >
                    1-Click Install
                  </button>
                )}
                {demucsModel.installed && demucsModel.status !== 'downloading' && (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => void runAction('del-demucs', onDeleteDemucs)}
                    className="rounded-lg border border-rose-500/35 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
                  >
                    Remove
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* #3 Built-in BGM Splitter (Nothing to Install) */}
        {splitterModel && (
          <div className={`rounded-xl border p-3.5 ${splitterModel.installed ? 'border-emerald-500/35 bg-emerald-500/[0.05]' : 'border-white/10 bg-slate-900/80'}`}>
            <div className="flex flex-wrap items-center gap-3">
              <span className="w-5 text-center font-mono text-[11px] text-slate-500">#3</span>
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-emerald-500/30 bg-emerald-500/10 text-emerald-300">
                <Music size={16} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="text-sm font-semibold text-white">Built-in BGM Splitter (Nothing to Install)</p>
                  <span className="rounded-full bg-emerald-500/20 px-2 py-0.5 text-[10px] font-semibold text-emerald-300">
                    {splitterModel.active_label}
                  </span>
                </div>
                <p className="mt-0.5 text-xs text-slate-400">
                  Studio removes the original voice best (GPU HTDemucs ONNX / fast CPU SCNet). Light is for slow PCs. Auto picks the best one this PC runs fast enough.
                </p>
              </div>
              <div className="flex shrink-0 flex-col items-end gap-1.5">
                <select
                  aria-label="Core BGM splitter mode"
                  value={splitterModel.selected_engine}
                  disabled={disabled}
                  onChange={(e) => {
                    const next = e.target.value as 'auto' | 'studio' | 'light' | 'demucs';
                    void runAction('sel-splitter', () => onSelectSplitterEngine(next));
                  }}
                  className="rounded-lg border border-white/15 bg-slate-950 px-3 py-1.5 text-xs font-medium text-white focus:border-emerald-400 focus:outline-none disabled:opacity-40"
                >
                  <option value="auto">Auto (best for this PC)</option>
                  <option value="studio" disabled={!splitterModel.studio_available}>
                    Studio (best quality){splitterModel.studio_available ? '' : ' — Missing'}
                  </option>
                  <option value="light" disabled={!splitterModel.light_available}>
                    Light (fast CPU){splitterModel.light_available ? '' : ' — Missing'}
                  </option>
                  <option value="demucs">Demucs AI (PyTorch 4-stem)</option>
                </select>
                {splitterModel.can_import_to_store && (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => void runAction('imp-splitter', onImportSplitterModels)}
                    className="text-[10px] text-sky-300 hover:underline disabled:opacity-40"
                  >
                    Copy ONNX models into DubVibe store
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* #4 Gemini Web2API Bridge (0-Token · Port 8007) */}
        {web2api && (
          <div className={`rounded-xl border p-3.5 transition ${web2api.running ? 'border-emerald-500/35 bg-emerald-500/[0.04]' : 'border-white/10 bg-slate-900/80'}`}>
            <div className="flex flex-wrap items-center gap-3">
              <span className="w-5 text-center font-mono text-[11px] text-slate-500">#4</span>
              <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-300">
                <Globe size={16} />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex flex-wrap items-center gap-2">
                  <p className="text-sm font-semibold text-white">
                    Gemini Web2API Bridge (0-Token · Port {web2api.port})
                  </p>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${
                      web2api.running
                        ? 'bg-emerald-500/20 text-emerald-300'
                        : 'bg-slate-700/70 text-slate-300'
                    }`}
                  >
                    {web2api.running ? 'Running' : web2api.installed ? 'Stopped' : 'Not Found'}
                  </span>
                  {web2api.running && typeof web2api.accounts_total === 'number' && (
                    <span className="font-mono text-[10px] text-emerald-300/90">
                      {web2api.accounts_available ?? 0}/{web2api.accounts_total} accounts ready
                    </span>
                  )}
                </div>
                <p className="mt-0.5 text-xs text-slate-400">{web2api.description}</p>
              </div>
              <div className="flex shrink-0 flex-wrap items-center gap-2">
                {web2api.running ? (
                  <>
                    <button
                      type="button"
                      disabled={disabled}
                      onClick={() => void runAction('stop-web2api', () => onStopGateway('gemini_web2api'))}
                      className="flex items-center gap-1 rounded-lg border border-amber-500/40 bg-amber-500/10 px-2.5 py-1.5 text-xs font-medium text-amber-200 transition hover:bg-amber-500/20 disabled:opacity-40"
                    >
                      {localBusy === 'stop-web2api' ? <Loader2 size={12} className="animate-spin" /> : <Square size={11} />}
                      Stop
                    </button>
                    <a
                      href={web2api.dashboard_url}
                      target="_blank"
                      rel="noreferrer"
                      className="flex items-center gap-1.5 rounded-lg border border-emerald-400/50 bg-emerald-500/15 px-3 py-1.5 text-xs font-semibold text-emerald-100 transition hover:bg-emerald-500/25"
                    >
                      <Check size={12} />
                      Open Dashboard
                      <ExternalLink size={11} className="opacity-70" />
                    </a>
                  </>
                ) : (
                  <button
                    type="button"
                    disabled={disabled}
                    onClick={() => void runAction('start-web2api', () => onStartGateway('gemini_web2api'))}
                    className="flex items-center gap-1.5 rounded-lg bg-cyan-400 px-3 py-1.5 text-xs font-semibold text-slate-950 transition hover:bg-cyan-300 disabled:opacity-40"
                  >
                    {localBusy === 'start-web2api' ? <Loader2 size={12} className="animate-spin" /> : <Play size={12} />}
                    Start Bridge
                  </button>
                )}
                <button
                  type="button"
                  onClick={() => {
                    setApiKeyDraft('');
                    setConfigOpen((cur) => (cur === 'gemini_web2api' ? null : 'gemini_web2api'));
                  }}
                  title="Configure Gemini Web2API models"
                  className="rounded-lg border border-white/10 bg-slate-950 p-1.5 text-slate-300 transition hover:bg-slate-800 hover:text-white"
                >
                  <Settings2 size={14} />
                </button>
              </div>
            </div>
            {configOpen === 'gemini_web2api' && renderGatewayConfig(web2api)}
          </div>
        )}
      </div>
    </section>
  );
}
