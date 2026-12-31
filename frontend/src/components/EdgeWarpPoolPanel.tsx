import { useCallback, useEffect, useMemo, useState } from 'react';
import {
  Activity,
  Chrome,
  FolderOpen,
  Globe2,
  Play,
  Plus,
  Radar,
  RefreshCw,
  Save,
  Square,
  Trash2,
} from 'lucide-react';
import { useStudioStore } from '../store/useStudioStore';
import type {
  EdgeWarpBenchmarkEntry,
  EdgeWarpBridgeStatus,
  EdgeWarpConfigView,
  EdgeWarpImportResult,
  EdgeWarpScanResult,
} from '../types';

const API_BASE = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';

const REGIONS: Array<{ code: string; label: string }> = [
  { code: 'US', label: 'United States' },
  { code: 'GB', label: 'United Kingdom' },
  { code: 'CA', label: 'Canada' },
  { code: 'DE', label: 'Germany' },
  { code: 'FR', label: 'France' },
  { code: 'NL', label: 'Netherlands' },
  { code: 'SG', label: 'Singapore' },
  { code: 'JP', label: 'Japan' },
  { code: 'AU', label: 'Australia' },
];

type Tone = 'emerald' | 'amber' | 'rose' | 'slate' | 'sky';

const TONE_CLASS: Record<Tone, string> = {
  emerald: 'text-emerald-200',
  amber: 'text-amber-200',
  rose: 'text-rose-200',
  sky: 'text-sky-200',
  slate: 'text-slate-300',
};

async function readError(response: Response): Promise<string> {
  try {
    const body = await response.json();
    if (body && typeof body.detail === 'string') return body.detail;
  } catch {
    // fall through to status text
  }
  return `HTTP ${response.status}`;
}

function splitPoolLines(text: string): string[] {
  return text
    .split(/[\r\n]+/)
    .map((line) => line.trim())
    .filter(Boolean);
}

export default function EdgeWarpPoolPanel() {
  const refreshEdgeWarpStatus = useStudioStore((state) => state.refreshEdgeWarpStatus);
  const appendLog = useStudioStore((state) => state.appendLog);

  const [config, setConfig] = useState<EdgeWarpConfigView | null>(null);
  const [draft, setDraft] = useState('');
  const [perEgress, setPerEgress] = useState('3');
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState<string | null>(null);
  const [message, setMessage] = useState('');
  const [tone, setTone] = useState<Tone>('slate');

  const [scan, setScan] = useState<EdgeWarpScanResult | null>(null);
  const [imported, setImported] = useState<EdgeWarpImportResult | null>(null);
  const [bench, setBench] = useState<EdgeWarpBenchmarkEntry[] | null>(null);
  const [bridge, setBridge] = useState<EdgeWarpBridgeStatus | null>(null);
  const [region, setRegion] = useState('US');

  const notify = useCallback((text: string, nextTone: Tone = 'slate') => {
    setMessage(text);
    setTone(nextTone);
  }, []);

  const applyConfig = useCallback((view: EdgeWarpConfigView) => {
    setConfig(view);
    setDraft(view.saved_proxies.join('\n'));
    setPerEgress(String(view.per_egress_concurrency ?? 3));
  }, []);

  const loadConfig = useCallback(async () => {
    setLoading(true);
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/config`);
      if (!response.ok) throw new Error(await readError(response));
      applyConfig((await response.json()) as EdgeWarpConfigView);
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Could not load WARP pool config.', 'rose');
    } finally {
      setLoading(false);
    }
  }, [applyConfig, notify]);

  useEffect(() => {
    void loadConfig();
  }, [loadConfig]);

  const appendLines = useCallback((lines: string[]) => {
    setDraft((current) => {
      const existing = splitPoolLines(current);
      const merged = [...existing];
      for (const line of lines) {
        if (line && !merged.includes(line)) merged.push(line);
      }
      return merged.join('\n');
    });
    notify(`Added ${lines.length} egress${lines.length === 1 ? '' : 'es'} to the pool draft — Save to apply.`, 'sky');
  }, [notify]);

  const draftUrls = useMemo(() => splitPoolLines(draft).filter((line) => {
    const value = line.includes('=') ? line.slice(line.indexOf('=') + 1) : line;
    const lower = value.trim().toLowerCase();
    if (lower === 'direct' || lower === 'none' || lower === 'off') return false;
    if (lower.startsWith('bridge://') || lower === 'bridge' || lower === 'chrome-bridge') return false;
    return /^(https?|socks5h?|socks4a?):\/\//i.test(value.trim());
  }).map((line) => (line.includes('=') ? line.slice(line.indexOf('=') + 1) : line).trim()), [draft]);

  const save = useCallback(async () => {
    const lines = splitPoolLines(draft);
    if (lines.length === 0) {
      notify('Add at least one egress: a proxy URL, label=url, chrome-bridge, or direct.', 'amber');
      return;
    }
    setBusy('save');
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/config`, {
        method: 'PUT',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          proxies: lines,
          per_egress_concurrency: Number(perEgress) || 3,
        }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const view = (await response.json()) as EdgeWarpConfigView;
      applyConfig(view);
      await refreshEdgeWarpStatus();
      const notice = view.notice ? ` ${view.notice}` : '';
      notify(`Pool saved (${view.proxies.length} egress${view.proxies.length === 1 ? '' : 'es'}).${notice}`, view.notice ? 'amber' : 'emerald');
      appendLog(`Edge WARP pool saved: ${view.proxies.length} egress(es).`, 'success');
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Could not save the pool.', 'rose');
    } finally {
      setBusy(null);
    }
  }, [applyConfig, appendLog, draft, notify, perEgress, refreshEdgeWarpStatus]);

  const runScan = useCallback(async () => {
    setBusy('scan');
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/scan`);
      if (!response.ok) throw new Error(await readError(response));
      const result = (await response.json()) as EdgeWarpScanResult;
      setScan(result);
      if (result.bridge) setBridge(result.bridge);
      const open = result.proxies.length;
      notify(open > 0 ? `Scan found ${open} open endpoint${open === 1 ? '' : 's'}.` : 'Scan found no local proxy ports open.', open > 0 ? 'emerald' : 'amber');
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Scan failed.', 'rose');
    } finally {
      setBusy(null);
    }
  }, [notify]);

  const runImport = useCallback(async () => {
    setBusy('import');
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/import-chrome`);
      if (!response.ok) throw new Error(await readError(response));
      const result = (await response.json()) as EdgeWarpImportResult;
      setImported(result);
      if (result.bridge) setBridge(result.bridge);
      notify(result.proxies.length > 0 ? `Found ${result.proxies.length} browser/system proxy.` : 'No browser or system proxy found.', result.proxies.length > 0 ? 'emerald' : 'amber');
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Import failed.', 'rose');
    } finally {
      setBusy(null);
    }
  }, [notify]);

  const runBenchmark = useCallback(async () => {
    if (draftUrls.length === 0) {
      notify('No proxy URLs in the draft to test (bridge/direct are skipped).', 'amber');
      return;
    }
    setBusy('bench');
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/benchmark`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ proxies: draftUrls }),
      });
      if (!response.ok) throw new Error(await readError(response));
      const result = (await response.json()) as { results: EdgeWarpBenchmarkEntry[]; ok_count: number };
      setBench(result.results);
      notify(`${result.ok_count}/${result.results.length} prox${result.results.length === 1 ? 'y' : 'ies'} reached Edge TTS.`, result.ok_count > 0 ? 'emerald' : 'amber');
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Benchmark failed.', 'rose');
    } finally {
      setBusy(null);
    }
  }, [draftUrls, notify]);

  const bridgeAction = useCallback(async (path: string, label: string, body?: Record<string, unknown>) => {
    setBusy(label);
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/bridge/${path}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: body ? JSON.stringify(body) : undefined,
      });
      if (!response.ok) throw new Error(await readError(response));
      const result = (await response.json()) as Record<string, unknown>;
      const nextBridge = (result.bridge as EdgeWarpBridgeStatus | undefined) ?? (result as unknown as EdgeWarpBridgeStatus);
      if (nextBridge && typeof nextBridge.running === 'boolean') setBridge(nextBridge);
      await refreshEdgeWarpStatus();
      if (path === 'launch') {
        const msg = typeof result.message === 'string' ? result.message : 'Chrome bridge window launched.';
        notify(msg, result.cdp_loaded ? 'emerald' : 'amber');
      } else if (path === 'start') {
        notify(result.ok ? 'Chrome bridge hub listening on 127.0.0.1:' + String(result.port ?? '') : (typeof result.error === 'string' ? result.error : 'Bridge did not start.'), result.ok ? 'emerald' : 'rose');
      } else if (path === 'stop') {
        notify('Chrome bridge hub stopped.', 'slate');
      } else if (path === 'open-folder') {
        notify(result.opened ? 'Opened bridge extension folder.' : 'Could not open the bridge folder.', result.opened ? 'emerald' : 'rose');
      } else if (path === 'open-store') {
        notify('Opened Urban VPN Chrome Web Store page.', 'sky');
      }
    } catch (error) {
      notify(error instanceof Error ? error.message : `Bridge ${label} failed.`, 'rose');
    } finally {
      setBusy(null);
    }
  }, [notify, refreshEdgeWarpStatus]);

  const refreshBridge = useCallback(async () => {
    setBusy('bridge-status');
    try {
      const response = await fetch(`${API_BASE}/api/tts/edge-warp/bridge/status`);
      if (!response.ok) throw new Error(await readError(response));
      const result = (await response.json()) as EdgeWarpBridgeStatus;
      setBridge(result);
      notify(result.worker_count > 0 ? `Bridge live: ${result.worker_count} Chrome worker(s).` : result.running ? 'Bridge hub running — no Chrome worker connected yet.' : 'Bridge hub stopped.', result.worker_count > 0 ? 'emerald' : result.running ? 'amber' : 'slate');
    } catch (error) {
      notify(error instanceof Error ? error.message : 'Could not read bridge status.', 'rose');
    } finally {
      setBusy(null);
    }
  }, [notify]);

  const scanCandidates = useMemo(() => (scan?.proxies ?? []).map((entry) => ({
    line: entry.bridge ? 'chrome-bridge' : entry.url,
    title: `${entry.label} · ${entry.host}:${entry.port}`,
    detail: [
      entry.bridge ? 'DubVibe bridge hub' : (entry.protocol ?? 'unknown protocol'),
      entry.latency_ms != null ? `${entry.latency_ms} ms` : '',
      entry.detail,
    ].filter(Boolean).join(' · '),
  })).filter((entry): entry is { line: string; title: string; detail: string } => Boolean(entry.line)), [scan]);

  const importCandidates = imported?.proxies ?? [];

  return (
    <div className="mt-2 space-y-2 rounded-lg border border-white/10 bg-slate-950/70 p-2.5 text-[10px] leading-4 text-slate-300">
      <div className="flex items-center justify-between gap-2">
        <span className="font-semibold uppercase tracking-wide text-slate-300">Smart Egress Pool</span>
        <button
          type="button"
          title="Reload pool config"
          onClick={() => void loadConfig()}
          className="flex items-center gap-1 text-slate-400 transition hover:text-white"
        >
          <RefreshCw size={10} className={loading ? 'animate-spin-fast' : ''} />
        </button>
      </div>

      <textarea
        value={draft}
        onChange={(event) => setDraft(event.target.value)}
        spellCheck={false}
        rows={Math.min(6, Math.max(2, splitPoolLines(draft).length + 1))}
        placeholder={'socks5://127.0.0.1:40000\nlabel=http://127.0.0.1:7890\nchrome-bridge\navailable=direct'}
        className="w-full resize-y rounded-md border border-white/10 bg-slate-900 px-2 py-1.5 font-mono text-[10px] text-slate-200 outline-none focus:border-sky-500/50"
      />
      <p className="text-slate-500">
        One egress per line: <span className="font-mono">url</span>, <span className="font-mono">label=url</span>, <span className="font-mono">chrome-bridge</span>, or <span className="font-mono">direct</span>. Rotates LRU, skips cooled-down egresses.
      </p>

      <div className="flex items-center gap-2">
        <label className="text-slate-500">Per-egress ×</label>
        <input
          type="number"
          min={1}
          max={8}
          value={perEgress}
          onChange={(event) => setPerEgress(event.target.value)}
          className="w-14 rounded-md border border-white/10 bg-slate-900 px-2 py-1 text-slate-200"
        />
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void save()}
          className="ml-auto flex items-center gap-1 rounded-md border border-emerald-500/30 bg-emerald-500/10 px-2 py-1 font-medium text-emerald-200 transition hover:bg-emerald-500/20 disabled:opacity-50"
        >
          <Save size={10} />
          {busy === 'save' ? 'Saving…' : 'Save pool'}
        </button>
      </div>

      <div className="grid grid-cols-3 gap-1.5">
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void runScan()}
          className="flex items-center justify-center gap-1 rounded-md border border-white/10 bg-slate-900 px-1.5 py-1 text-slate-200 transition hover:border-sky-500/40 disabled:opacity-50"
        >
          <Radar size={10} />
          {busy === 'scan' ? 'Scanning…' : 'Scan'}
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void runImport()}
          className="flex items-center justify-center gap-1 rounded-md border border-white/10 bg-slate-900 px-1.5 py-1 text-slate-200 transition hover:border-sky-500/40 disabled:opacity-50"
        >
          <Globe2 size={10} />
          {busy === 'import' ? 'Importing…' : 'Import'}
        </button>
        <button
          type="button"
          disabled={busy !== null}
          onClick={() => void runBenchmark()}
          className="flex items-center justify-center gap-1 rounded-md border border-white/10 bg-slate-900 px-1.5 py-1 text-slate-200 transition hover:border-sky-500/40 disabled:opacity-50"
        >
          <Activity size={10} />
          {busy === 'bench' ? 'Testing…' : 'Test'}
        </button>
      </div>

      {message && (
        <p className={`break-words ${TONE_CLASS[tone]}`}>{message}</p>
      )}

      {scanCandidates.length > 0 && (
        <div className="space-y-1 rounded-md border border-white/10 bg-slate-900/60 p-1.5">
          <p className="text-slate-500">Local scan — open endpoints</p>
          {scanCandidates.map((entry) => (
            <div key={entry.title} className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-slate-200">{entry.title}</p>
                <p className="truncate text-slate-500">{entry.detail}</p>
              </div>
              <button
                type="button"
                title="Add to pool draft"
                onClick={() => appendLines([entry.line])}
                className="rounded border border-white/10 p-0.5 text-emerald-300 transition hover:bg-emerald-500/15"
              >
                <Plus size={10} />
              </button>
            </div>
          ))}
        </div>
      )}

      {importCandidates.length > 0 && (
        <div className="space-y-1 rounded-md border border-white/10 bg-slate-900/60 p-1.5">
          <p className="text-slate-500">Browser / system proxies</p>
          {importCandidates.map((entry) => (
            <div key={entry.url} className="flex items-start justify-between gap-2">
              <div className="min-w-0">
                <p className="truncate text-slate-200">{entry.label}</p>
                <p className="truncate font-mono text-slate-500">{entry.url}</p>
              </div>
              <button
                type="button"
                title="Add to pool draft"
                onClick={() => appendLines([entry.url])}
                className="rounded border border-white/10 p-0.5 text-emerald-300 transition hover:bg-emerald-500/15"
              >
                <Plus size={10} />
              </button>
            </div>
          ))}
        </div>
      )}

      {bench && bench.length > 0 && (
        <div className="space-y-1 rounded-md border border-white/10 bg-slate-900/60 p-1.5">
          <p className="text-slate-500">Edge reachability test</p>
          {bench.map((entry) => (
            <div key={entry.url} className="flex items-center justify-between gap-2">
              <span className="truncate font-mono text-slate-300">{entry.url}</span>
              <span className={entry.ok ? 'shrink-0 text-emerald-300' : 'shrink-0 text-rose-300'}>
                {entry.ok
                  ? (entry.latency_ms != null ? `${entry.latency_ms} ms` : 'OK')
                  : (entry.error || 'failed')}
              </span>
            </div>
          ))}
        </div>
      )}

      <div className="space-y-1.5 rounded-md border border-white/10 bg-slate-900/60 p-1.5">
        <div className="flex items-center justify-between gap-2">
          <span className="inline-flex items-center gap-1 font-semibold text-slate-300">
            <Chrome size={11} />
            Chrome VPN bridge
            <span className={`ml-0.5 h-1.5 w-1.5 rounded-full ${
              bridge?.worker_count ? 'bg-emerald-400'
                : bridge?.running ? 'animate-pulse bg-amber-300' : 'bg-slate-600'
            }`} />
          </span>
          <button
            type="button"
            title="Refresh bridge status"
            onClick={() => void refreshBridge()}
            className="text-slate-400 transition hover:text-white"
          >
            <RefreshCw size={10} className={busy === 'bridge-status' ? 'animate-spin-fast' : ''} />
          </button>
        </div>
        <p className="text-slate-500">
          {bridge?.worker_count
            ? `${bridge.worker_count} worker(s) · ${bridge.workers.map((w) => `${w.country}${w.ip ? ` ${w.ip}` : ''}`).join(', ')}`
            : bridge?.running
              ? `Hub listening on ${bridge.host}:${bridge.port} — waiting for the extension worker.`
              : 'Hub stopped. Launch Chrome with the bundled extension (use Urban VPN in that profile).'}
        </p>
        {bridge?.error && <p className="break-words text-rose-300">{bridge.error}</p>}
        <div className="flex items-center gap-1.5">
          <select
            value={region}
            onChange={(event) => setRegion(event.target.value)}
            className="min-w-0 flex-1 rounded-md border border-white/10 bg-slate-900 px-1.5 py-1 text-slate-200"
          >
            {REGIONS.map((item) => (
              <option key={item.code} value={item.code}>{item.label}</option>
            ))}
          </select>
          {bridge?.running ? (
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void bridgeAction('stop', 'stop')}
              className="flex items-center gap-1 rounded-md border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
            >
              <Square size={9} />
              Stop
            </button>
          ) : (
            <button
              type="button"
              disabled={busy !== null}
              onClick={() => void bridgeAction('start', 'start')}
              className="flex items-center gap-1 rounded-md border border-white/10 bg-slate-900 px-2 py-1 text-slate-200 transition hover:border-sky-500/40 disabled:opacity-50"
            >
              <Play size={9} />
              Start
            </button>
          )}
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => void bridgeAction('launch', 'launch', { region })}
            className="flex items-center gap-1 rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-1 font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-50"
          >
            <Chrome size={10} />
            {busy === 'launch' ? 'Launching…' : 'Launch Chrome'}
          </button>
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => void bridgeAction('open-folder', 'open-folder')}
            className="flex items-center gap-1 rounded-md border border-white/10 bg-slate-900 px-2 py-1 text-slate-300 transition hover:border-sky-500/40 disabled:opacity-50"
          >
            <FolderOpen size={10} />
            Extension folder
          </button>
          <button
            type="button"
            disabled={busy !== null}
            onClick={() => void bridgeAction('open-store', 'open-store')}
            className="flex items-center gap-1 rounded-md border border-white/10 bg-slate-900 px-2 py-1 text-slate-300 transition hover:border-sky-500/40 disabled:opacity-50"
          >
            <Globe2 size={10} />
            Urban VPN store
          </button>
          <button
            type="button"
            title="Add chrome-bridge egress to draft"
            onClick={() => appendLines(['chrome-bridge'])}
            className="ml-auto rounded-md border border-white/10 p-1 text-emerald-300 transition hover:bg-emerald-500/15"
          >
            <Plus size={10} />
          </button>
        </div>
      </div>

      {config && (
        <div className="flex items-start justify-between gap-2 text-[9px] text-slate-500">
          <span className="break-all">config: {config.config_path}</span>
          <button
            type="button"
            title="Remove draft lines"
            onClick={() => { setDraft(''); notify('Draft cleared (not saved yet).', 'slate'); }}
            className="flex shrink-0 items-center gap-1 text-slate-500 transition hover:text-rose-300"
          >
            <Trash2 size={9} />
            Clear
          </button>
        </div>
      )}
      {config?.env_override && (
        <p className="break-words text-amber-300">
          {config.env_override} overrides the saved pool in this process.
        </p>
      )}
    </div>
  );
}
