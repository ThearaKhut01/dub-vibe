import { useCallback, useEffect, useState } from 'react';
import { CheckCircle2, Loader2, RefreshCw, ShieldCheck, Trash2 } from 'lucide-react';
import type { StorageCleanupResult, StorageCleanupSummary } from '../types';

const API_BASE = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';

function formatMb(bytes: number): string {
  if (bytes <= 0) return '0 MB';
  const mb = bytes / (1024 * 1024);
  if (mb < 0.1) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  return `${mb.toFixed(mb >= 100 ? 0 : 1)} MB`;
}

export interface StorageCleanerPanelProps {
  onCleaned?: () => void;
}

export default function StorageCleanerPanel({ onCleaned }: StorageCleanerPanelProps) {
  const [summary, setSummary] = useState<StorageCleanupSummary | null>(null);
  const [selected, setSelected] = useState<Record<string, boolean>>({});
  const [loading, setLoading] = useState(false);
  const [cleaning, setCleaning] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [lastResult, setLastResult] = useState<StorageCleanupResult | null>(null);

  const fetchSummary = useCallback(async (initSelection = false) => {
    setLoading(true);
    setError(null);
    try {
      const res = await fetch(`${API_BASE}/api/storage/cleanup`);
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data = (await res.json()) as StorageCleanupSummary;
      setSummary(data);
      if (initSelection) {
        const next: Record<string, boolean> = {};
        for (const cat of data.categories) {
          next[cat.id] = cat.default_selected;
        }
        setSelected(next);
      }
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to inspect cache storage.');
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void fetchSummary(true);
  }, [fetchSummary]);

  const toggle = (id: string) => {
    setSelected((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  const selectSafeDefaults = () => {
    if (!summary) return;
    const next: Record<string, boolean> = {};
    for (const cat of summary.categories) {
      next[cat.id] = cat.default_selected;
    }
    setSelected(next);
  };

  const selectedIds = summary
    ? summary.categories.filter((c) => selected[c.id]).map((c) => c.id)
    : [];

  const selectedBytes = summary
    ? summary.categories.reduce((acc, c) => (selected[c.id] ? acc + c.size_bytes : acc), 0)
    : 0;

  const handleClean = async () => {
    if (cleaning || selectedIds.length === 0) return;
    setCleaning(true);
    setError(null);
    setLastResult(null);
    try {
      const res = await fetch(`${API_BASE}/api/storage/cleanup`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ categories: selectedIds }),
      });
      if (!res.ok) {
        const detail = await res.text();
        throw new Error(detail || `HTTP ${res.status}`);
      }
      const result = (await res.json()) as StorageCleanupResult;
      setSummary(result.summary);
      setLastResult(result);
      onCleaned?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Cleanup failed.');
    } finally {
      setCleaning(false);
    }
  };

  return (
    <div className="mt-4 rounded-xl border border-white/10 bg-slate-900/60 p-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <ShieldCheck className="h-3.5 w-3.5 text-emerald-400" />
          <p className="text-[10px] font-semibold uppercase tracking-[0.18em] text-slate-300">
            Safe Temp &amp; Cache Cleaner
          </p>
          {summary && (
            <span className="rounded-full border border-white/10 bg-slate-950 px-2 py-0.5 text-[10px] text-slate-400">
              {formatMb(summary.total_bytes)} · {summary.total_files.toLocaleString()} items
            </span>
          )}
        </div>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={selectSafeDefaults}
            disabled={loading || cleaning || !summary}
            className="rounded-lg border border-white/10 bg-slate-950 px-2 py-1 text-[10px] text-slate-300 transition hover:border-white/20 hover:text-white disabled:opacity-40"
          >
            Safe defaults
          </button>
          <button
            type="button"
            onClick={() => void fetchSummary(false)}
            disabled={loading || cleaning}
            title="Refresh sizes"
            className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-slate-950 px-2 py-1 text-[10px] text-slate-300 transition hover:border-white/20 hover:text-white disabled:opacity-40"
          >
            <RefreshCw className={`h-3 w-3 ${loading ? 'animate-spin' : ''}`} />
            Refresh
          </button>
          <button
            type="button"
            onClick={() => void handleClean()}
            disabled={cleaning || loading || selectedIds.length === 0}
            className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/15 px-2.5 py-1 text-[11px] font-medium text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-40"
          >
            {cleaning ? <Loader2 className="h-3 w-3 animate-spin" /> : <Trash2 className="h-3 w-3" />}
            Clean selected{selectedBytes > 0 ? ` (${formatMb(selectedBytes)})` : ''}
          </button>
        </div>
      </div>

      <p className="mt-1 text-[10px] text-slate-500">
        Never touches your projects, settings, API keys, Chrome sign-in cookies, or downloaded AI models.
      </p>

      {error && (
        <div className="mt-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-[11px] text-rose-200">
          {error}
        </div>
      )}

      {lastResult && (
        <div className="mt-2 flex items-center gap-1.5 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-2.5 py-1.5 text-[11px] text-emerald-200">
          <CheckCircle2 className="h-3.5 w-3.5 shrink-0" />
          <span>
            Freed {formatMb(lastResult.freed_bytes)} ({lastResult.removed_files.toLocaleString()} item{lastResult.removed_files === 1 ? '' : 's'} cleared
            {lastResult.skipped_files > 0 ? `, ${lastResult.skipped_files} in-use skipped` : ''}).
          </span>
        </div>
      )}

      {summary && (
        <div className="mt-2.5 grid gap-1.5 sm:grid-cols-2">
          {summary.categories.map((cat) => {
            const checked = Boolean(selected[cat.id]);
            return (
              <label
                key={cat.id}
                className={`flex cursor-pointer items-start gap-2 rounded-lg border px-2.5 py-2 transition ${
                  checked
                    ? 'border-sky-500/30 bg-sky-500/5'
                    : 'border-white/5 bg-slate-950/60 hover:border-white/15'
                }`}
              >
                <input
                  type="checkbox"
                  checked={checked}
                  onChange={() => toggle(cat.id)}
                  disabled={cleaning}
                  className="mt-0.5 h-3.5 w-3.5 accent-sky-400"
                />
                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between gap-2">
                    <span className="truncate text-xs font-medium text-slate-200">{cat.label}</span>
                    <span className="shrink-0 font-mono text-[10px] text-slate-400">
                      {formatMb(cat.size_bytes)}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[10px] leading-3.5 text-slate-500">
                    {cat.description}
                    {cat.file_count > 0 ? ` (${cat.file_count.toLocaleString()} items)` : ''}
                  </p>
                </div>
              </label>
            );
          })}
        </div>
      )}
    </div>
  );
}
