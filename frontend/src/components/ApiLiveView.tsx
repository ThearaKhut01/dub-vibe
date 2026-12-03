import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, AlertTriangle, CheckCircle2, CircleSlash, Cpu, Crown, Download,
  Gift, Gauge, Loader2, Radio, Rocket, Timer, Wallet, Zap,
} from 'lucide-react';

/**
 * Live activity: one hub and one node — the Chrome profile this tool drives
 * for Gemini web. API keys are not drawn here; they are checked from
 * Keys & endpoints.
 *
 * Data comes from two places only — `GET /api/api-live/snapshot` for the first
 * paint, then `api_event` frames on the existing /ws socket. No polling.
 *
 * Rendering is deliberately cheap: events are queued and applied once per
 * requestAnimationFrame, travelling dots are capped, and their motion is a single
 * CSS transform. `prefers-reduced-motion` drops the dots and keeps the colours.
 */

interface LiveNode {
  id: string;
  label: string;
  provider: string;
  model: string;
  key_hint: string;
  enabled: boolean;
  state: string;
  cooldown_remaining?: number;
  requests: number;
  successes: number;
  failures: number;
  tokens_total: number;
  last_latency_ms: number;
  last_error?: string;
  // 9router-style quota tracker fields (local estimates, never billing).
  tier?: 'subscription' | 'cheap' | 'free' | string;
  quota_window?: number;
  quota_reset_in?: number;
  price_per_million?: number;
  cost_estimate?: number;
  accounts?: number;
}

interface ApiEvent {
  type: 'api_event';
  phase: 'start' | 'success' | 'fail' | 'retry' | 'cache_hit';
  request_id: string;
  node_id: string;
  provider: string;
  model: string;
  lines: number;
  latency_ms: number;
  prompt_tokens: number;
  output_tokens: number;
  thoughts_tokens: number;
  http_status: number;
  error_short: string;
  key_hint?: string;
}

interface LogRow {
  at: number;
  node_id: string;
  label: string;
  model: string;
  lines: number;
  latency_ms: number;
  tokens: number;
  status: string;
  error_short: string;
  http_status: number;
}

interface Snapshot {
  nodes: LiveNode[];
  totals: {
    requests: number; successes: number; failures: number;
    tokens_total: number; cost_estimate?: number;
  };
  req_per_min: number;
  recent: LogRow[];
}

interface Flight {
  key: string;
  x: number;
  y: number;
  dx: number;
  dy: number;
  color: string;
}

const API_BASE = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
const MAX_FLIGHTS = 30;

function wsUrl(): string {
  const base = import.meta.env.DEV
    ? `${window.location.protocol === 'https:' ? 'wss://' : 'ws://'}${window.location.host}`
    : 'ws://127.0.0.1:8001';
  return `${base}/ws`;
}

const nf = new Intl.NumberFormat('en-US');

function formatTokens(value: number): string {
  if (!value) return '0';
  return value >= 1000 ? `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k` : String(value);
}

function ago(seconds: number): string {
  if (seconds <= 0) return 'now';
  if (seconds < 60) return `${seconds}s`;
  return `${Math.round(seconds / 60)}m`;
}

function formatCost(value: number): string {
  if (!value) return '$0.00';
  if (value < 0.01) return `$${value.toFixed(4)}`;
  return `$${value.toFixed(2)}`;
}

function formatCountdown(seconds: number): string {
  if (!seconds || seconds <= 0) return '—';
  const hours = Math.floor(seconds / 3600);
  const minutes = Math.floor((seconds % 3600) / 60);
  const rest = seconds % 60;
  if (hours > 0) return `${hours}h ${minutes}m`;
  if (minutes > 0) return `${minutes}m ${rest}s`;
  return `${rest}s`;
}

const TIER_GROUPS = [
  { id: 'subscription', label: 'Tier 1 · Subscription', short: 'Subscription', dot: 'bg-emerald-400', badge: 'bg-emerald-500/15 text-emerald-300 border-emerald-400/40' },
  { id: 'cheap', label: 'Tier 2 · Cheap APIs', short: 'Cheap', dot: 'bg-sky-400', badge: 'bg-sky-500/15 text-sky-300 border-sky-400/40' },
  { id: 'free', label: 'Tier 3 · Free', short: 'Free', dot: 'bg-orange-400', badge: 'bg-orange-500/15 text-orange-300 border-orange-400/40' },
] as const;

export default function ApiLiveView() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [nodes, setNodes] = useState<LiveNode[]>([]);
  const [totals, setTotals] = useState({
    requests: 0, successes: 0, failures: 0, tokens_total: 0, cost_estimate: 0,
  });
  const [log, setLog] = useState<LogRow[]>([]);
  const [flights, setFlights] = useState<Flight[]>([]);
  const [flashes, setFlashes] = useState<Record<string, { state: string; at: number }>>({});
  const [ripples, setRipples] = useState<number[]>([]);
  const [floats, setFloats] = useState<Array<{ key: string; x: number; y: number; text: string }>>([]);
  const [live, setLive] = useState(false);
  const [cooldowns, setCooldowns] = useState<Record<string, number>>({});
  const [testBusy, setTestBusy] = useState(false);
  const [testNote, setTestNote] = useState<string>('');
  const [size, setSize] = useState({ w: 760, h: 360 });
  const [tick, setTick] = useState(0);

  const boxRef = useRef<HTMLDivElement | null>(null);
  const queueRef = useRef<ApiEvent[]>([]);
  const frameRef = useRef<number | null>(null);
  const socketRef = useRef<WebSocket | null>(null);
  const retryRef = useRef<number>(0);
  const counterRef = useRef(0);
  const reduced = useRef(false);

  useEffect(() => {
    const query = window.matchMedia('(prefers-reduced-motion: reduce)');
    reduced.current = query.matches;
    const onChange = () => { reduced.current = query.matches; };
    query.addEventListener('change', onChange);
    return () => query.removeEventListener('change', onChange);
  }, []);

  // Cooldown countdowns only need a slow tick.
  useEffect(() => {
    const timer = window.setInterval(() => setTick((value) => value + 1), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const element = boxRef.current;
    if (!element) return undefined;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect) setSize({ w: rect.width, h: rect.height });
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const geometry = useMemo(() => {
    const cx = size.w / 2;
    const cy = size.h / 2;
    const count = nodes.length;
    // Keep whole node cards inside the panel at every width, including phones.
    const cardWidth = size.w < 480 ? 120 : 152;
    const rx = Math.max(56, Math.min(size.w * 0.32, (size.w - cardWidth - 24) / 2, 320));
    const ry = Math.max(62, Math.min(size.h * 0.34, 150));
    const points = nodes.map((_, index) => {
      const angle = -Math.PI / 2 + (index * 2 * Math.PI) / Math.max(count, 1);
      return { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry };
    });
    return { cx, cy, points };
  }, [nodes, size.w, size.h]);

  const nodeIndex = useMemo(() => {
    const map = new Map<string, number>();
    nodes.forEach((node, index) => map.set(node.id, index));
    return map;
  }, [nodes]);

  const applyEvents = useCallback((events: ApiEvent[]) => {
    if (!events.length) return;
    const newFlights: Flight[] = [];
    const newFloats: Array<{ key: string; x: number; y: number; text: string }> = [];
    const now = Date.now();

    setNodes((current) => {
      if (!current.length) return current;
      const next = current.map((node) => ({ ...node }));
      const byId = new Map(next.map((node) => [node.id, node]));
      for (const event of events) {
        if (event.phase === 'cache_hit') continue;
        const node = byId.get(event.node_id);
        if (!node) continue;
        if (event.phase === 'success') {
          node.successes += 1;
          node.tokens_total += event.prompt_tokens + event.output_tokens + event.thoughts_tokens;
          node.cost_estimate = Number(
            (((node.tokens_total || 0) / 1_000_000) * (node.price_per_million ?? 0)).toFixed(4),
          );
          node.last_latency_ms = event.latency_ms;
          node.state = 'ready';
          if (event.model) node.model = event.model;
          setCooldowns((value) => {
            if (!(event.node_id in value)) return value;
            const next = { ...value };
            delete next[event.node_id];
            return next;
          });
        }
        if (event.phase === 'start') node.requests += 1;
        if (event.phase === 'fail' || event.phase === 'retry') {
          node.failures += 1;
          node.last_latency_ms = event.latency_ms;
          node.state = event.http_status === 429 ? 'cooling' : 'failed';
          if (event.http_status === 429) {
            setCooldowns((value) => ({ ...value, [event.node_id]: now + 60_000 }));
          }
        }
      }
      return next;
    });

    const priceById = new Map(nodes.map((node) => [node.id, node.price_per_million ?? 0]));
    setTotals((current) => {
      const next = { ...current };
      for (const event of events) {
        if (event.phase === 'success') {
          next.successes += 1;
          const tokens = event.prompt_tokens + event.output_tokens + event.thoughts_tokens;
          next.tokens_total += tokens;
          next.cost_estimate = Number(
            (next.cost_estimate + (tokens / 1_000_000) * (priceById.get(event.node_id) ?? 0)).toFixed(4),
          );
        }
        if (event.phase === 'fail' || event.phase === 'retry') next.failures += 1;
        if (event.phase === 'start') next.requests += 1;
      }
      return next;
    });

    setFlashes((current) => {
      const next = { ...current };
      for (const event of events) {
        if (event.phase === 'cache_hit' || !event.node_id) continue;
        next[event.node_id] = {
          state: event.phase === 'success' ? 'success' : event.phase === 'start' ? 'sending' : event.phase,
          at: now,
        };
      }
      return next;
    });

    for (const event of events) {
      if (event.phase === 'cache_hit') {
        setRipples((value) => [...value.slice(-4), now]);
        continue;
      }
      const index = nodeIndex.get(event.node_id);
      if (index === undefined) continue;
      const point = geometry.points[index];
      if (!point) continue;
      const hub = { x: geometry.cx, y: geometry.cy };
      if (!reduced.current && newFlights.length < MAX_FLIGHTS) {
        const outbound = event.phase === 'start' || event.phase === 'retry';
        const from = outbound ? hub : point;
        const to = outbound ? point : hub;
        newFlights.push({
          key: `${event.request_id}-${event.phase}-${counterRef.current += 1}`,
          x: from.x, y: from.y, dx: to.x - from.x, dy: to.y - from.y,
          color: event.phase === 'success' ? '#34d399'
            : event.phase === 'start' ? '#38bdf8'
              : event.phase === 'retry' ? '#fbbf24' : '#f87171',
        });
      }
      if (event.phase === 'success') {
        const tokens = event.prompt_tokens + event.output_tokens + event.thoughts_tokens;
        if (tokens) {
          newFloats.push({
            key: `${event.request_id}-tok`,
            x: point.x, y: point.y - 26,
            text: `+${nf.format(tokens)} tok`,
          });
        }
      }
    }

    if (newFlights.length) setFlights((value) => [...value, ...newFlights].slice(-MAX_FLIGHTS));
    if (newFloats.length) setFloats((value) => [...value, ...newFloats].slice(-8));

    setLog((current) => {
      const rows = events
        .filter((event) => event.phase !== 'start' && event.phase !== 'cache_hit')
        .map<LogRow>((event) => ({
          at: now,
          node_id: event.node_id,
          label: '',
          model: event.model,
          lines: event.lines,
          latency_ms: event.latency_ms,
          tokens: event.prompt_tokens + event.output_tokens + event.thoughts_tokens,
          status: event.phase,
          error_short: event.error_short,
          http_status: event.http_status,
        }));
      return [...rows.reverse(), ...current].slice(0, 50);
    });
  }, [geometry, nodeIndex, nodes]);

  const drain = useCallback(() => {
    frameRef.current = null;
    const events = queueRef.current;
    queueRef.current = [];
    applyEvents(events);
  }, [applyEvents]);

  const enqueue = useCallback((event: ApiEvent) => {
    queueRef.current.push(event);
    if (queueRef.current.length > 200) queueRef.current = queueRef.current.slice(-200);
    if (frameRef.current === null) {
      frameRef.current = window.requestAnimationFrame(drain);
    }
  }, [drain]);

  const loadSnapshot = useCallback(async () => {
    // A dev backend that is still starting (or reloading) answers 500 for a
    // moment; retry instead of leaving the tab empty.
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        const response = await fetch(`${API_BASE}/api/api-live/snapshot`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = (await response.json()) as Snapshot;
        setSnapshot(data);
        setNodes(data.nodes.map((node) => ({ ...node })));
        setTotals({ ...data.totals, cost_estimate: data.totals.cost_estimate ?? 0 });
        setLog(data.recent ?? []);
        const until: Record<string, number> = {};
        for (const node of data.nodes) {
          if (node.state === 'cooling' && node.cooldown_remaining) {
            until[node.id] = Date.now() + node.cooldown_remaining * 1000;
          }
        }
        setCooldowns(until);
        return;
      } catch {
        await new Promise((resolve) => setTimeout(resolve, 1200));
      }
    }
  }, []);

  useEffect(() => {
    void loadSnapshot();
  }, [loadSnapshot]);

  // The socket must connect once: a changing dependency here (geometry) would
  // tear it down and reopen it on every node move, resetting the counters.
  const enqueueRef = useRef(enqueue);
  useEffect(() => {
    enqueueRef.current = enqueue;
  }, [enqueue]);

  useEffect(() => {
    let closed = false;

    const connect = () => {
      if (closed) return;
      let socket: WebSocket;
      try {
        socket = new WebSocket(wsUrl());
      } catch {
        retryRef.current = window.setTimeout(connect, 2000);
        return;
      }
      socketRef.current = socket;
      socket.onopen = () => {
        setLive(true);
        void loadSnapshot();
      };
      socket.onmessage = (message) => {
        try {
          const data = JSON.parse(String(message.data)) as ApiEvent | { type?: string };
          if (data && (data as ApiEvent).type === 'api_event') enqueueRef.current(data as ApiEvent);
        } catch {
          // Progress frames from the workflow socket are ignored on purpose.
        }
      };
      socket.onclose = () => {
        setLive(false);
        if (!closed) retryRef.current = window.setTimeout(connect, 2000);
      };
      socket.onerror = () => socket.close();
    };

    connect();
    return () => {
      closed = true;
      window.clearTimeout(retryRef.current);
      socketRef.current?.close();
    };
  }, [loadSnapshot]);

  const test = async () => {
    setTestBusy(true);
    setTestNote('');
    try {
      const response = await fetch(`${API_BASE}/api/api-live/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ prompt: 'Reply with the single word OK.' }),
      });
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail ?? `HTTP ${response.status}`);
      setTestNote(
        body.ok
          ? `Gemini answered: “${String(body.reply || '').slice(0, 120)}”`
          : `${body.detail || 'Gemini did not answer'}`,
      );
    } catch (error) {
      setTestNote(error instanceof Error ? error.message : 'Test failed');
    } finally {
      setTestBusy(false);
    }
  };

  // 9router's dashboard has a "Test All" per provider group. Reuse the app's
  // existing, already-safe test endpoints instead of inventing a new one.
  const testAll = async (tier?: string) => {
    const targets = tier ? nodes.filter((node) => (node.tier ?? 'cheap') === tier) : nodes;
    if (!targets.length) return;
    setTestBusy(true);
    setTestNote('');
    const results: string[] = [];
    for (const node of targets) {
      try {
        if (node.provider === 'chrome') {
          const response = await fetch(`${API_BASE}/api/api-live/test`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ prompt: 'Reply with the single word OK.' }),
          });
          const body = await response.json().catch(() => ({}));
          results.push(`${node.label}: ${response.ok && body.ok ? 'OK' : (body.detail || body.status || `HTTP ${response.status}`)}`);
        } else {
          const response = await fetch(
            `${API_BASE}/api/providers/${encodeURIComponent(node.provider)}/test`,
            { method: 'POST' },
          );
          const body = await response.json().catch(() => ({}));
          results.push(`${node.label}: ${response.ok ? 'connected' : (body.detail || `HTTP ${response.status}`)}`);
        }
      } catch (error) {
        results.push(`${node.label}: ${error instanceof Error ? error.message : 'failed'}`);
      }
    }
    setTestNote(results.join(' · ').slice(0, 400));
    setTestBusy(false);
  };

  // 9router also exposes request logs for export/analysis.
  const exportLog = () => {
    const blob = new Blob([JSON.stringify(log, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = `dubvibe-api-events-${new Date().toISOString().replace(/[:.]/g, '-')}.json`;
    anchor.click();
    URL.revokeObjectURL(url);
  };

  const costEstimate = useMemo(
    () => nodes.reduce((sum, node) => sum + (node.cost_estimate ?? 0), 0),
    [nodes],
  );

  const now = Date.now();
  const coolingCount = nodes.filter((node) => (cooldowns[node.id] ?? 0) > now).length;
  const failed = nodes.some((node) => node.state === 'failed' && (cooldowns[node.id] ?? 0) <= now);
  const badge = failed ? 'Attention' : coolingCount ? `${coolingCount} cooling` : nodes.length ? 'All ready' : 'No nodes';
  const badgeTone = failed ? 'text-rose-300 border-rose-500/40 bg-rose-500/10'
    : coolingCount ? 'text-amber-300 border-amber-500/40 bg-amber-500/10'
      : 'text-emerald-300 border-emerald-500/40 bg-emerald-500/10';

  return (
    <div className="space-y-4">
      <style>{`
        @keyframes api-fly { 0% { transform: translate(0,0) scale(.4); opacity: 0 } 18% { opacity: 1 } 100% { transform: translate(var(--dx), var(--dy)) scale(1); opacity: 0 } }
        @keyframes api-pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(56,189,248,.5) } 50% { box-shadow: 0 0 0 9px rgba(56,189,248,0) } }
        @keyframes api-shake { 0%,100% { transform: translateX(0) } 25% { transform: translateX(-4px) } 50% { transform: translateX(4px) } 75% { transform: translateX(-2px) } }
        @keyframes api-ripple { 0% { transform: scale(.9); opacity: .5 } 100% { transform: scale(1.6); opacity: 0 } }
        @keyframes api-float { 0% { transform: translate(-50%,0); opacity: 1 } 100% { transform: translate(-50%,-26px); opacity: 0 } }
        .api-fly { animation: api-fly 560ms ease-out forwards }
        .api-ripple { animation: api-ripple 700ms ease-out forwards }
        .api-float { animation: api-float 900ms ease-out forwards }
        .api-sending { animation: api-pulse 1.2s ease-in-out infinite }
        .api-shake { animation: api-shake 380ms ease-in-out }
        @media (prefers-reduced-motion: reduce) {
          .api-fly, .api-ripple, .api-float, .api-sending, .api-shake { animation: none !important }
        }
      `}</style>

      <div className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <div className="flex items-center gap-2">
            <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-orange-500/15 text-orange-300">
              <Radio size={14} className={live ? '' : 'opacity-50'} />
            </span>
            <div className="min-w-0">
              <p className="text-[13px] font-medium text-slate-100">Live activity</p>
              <p className="truncate text-[11px] text-slate-500">
                {live ? 'Live over WebSocket' : 'Disconnected — retrying'} · {Math.round(snapshot?.req_per_min ?? 0)} req/min
              </p>
            </div>
          </div>
        </div>
        <div className="flex shrink-0 items-center gap-2">
          <button
            onClick={() => void test()}
            disabled={testBusy || !nodes.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-orange-500/40 bg-orange-500 px-3 py-1.5 text-[11px] font-medium text-slate-950 transition hover:bg-orange-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {testBusy ? <Loader2 size={13} className="animate-spin" /> : <Zap size={13} />}
            {testBusy ? 'Sending…' : 'Test prompt'}
          </button>
          <span className={`rounded-full border px-2.5 py-1 text-[10px] font-medium ${badgeTone}`}>{badge}</span>
        </div>
      </div>

      {testNote && (
        <p className="rounded-lg border border-orange-500/30 bg-orange-500/10 px-3 py-2 text-[11px] text-orange-100">{testNote}</p>
      )}

      {/* 9router's Live page tracks quota, reset windows and cost per provider. */}
      <div className="rounded-xl border border-white/10 bg-slate-950/60">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/5 px-3 py-2">
          <div className="flex items-center gap-2">
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-orange-500/15 text-orange-300">
              <Gauge size={12} />
            </span>
            <div className="min-w-0">
              <p className="text-[11px] font-medium text-slate-200">Provider quota</p>
              <p className="text-[10px] text-slate-500">Live tokens · reset countdown · estimated cost per provider</p>
            </div>
          </div>
          <div className="flex items-center gap-2">
            <span className="inline-flex items-center gap-1 text-[10px] text-slate-500">
              <Wallet size={10} /> {formatCost(costEstimate)} est.
            </span>
            <button
              type="button"
              onClick={() => void testAll()}
              disabled={testBusy || !nodes.length}
              className="inline-flex items-center gap-1 rounded-lg border border-orange-500/30 bg-orange-500/10 px-2.5 py-1 text-[10px] font-medium text-orange-200 transition hover:bg-orange-500/20 disabled:cursor-not-allowed disabled:opacity-40"
            >
              {testBusy ? <Loader2 size={10} className="animate-spin" /> : <Zap size={10} />}
              Test all
            </button>
          </div>
        </div>

        <div className="space-y-3 p-3">
          {TIER_GROUPS.map((group) => {
            const groupNodes = nodes.filter((node) => (node.tier ?? 'cheap') === group.id);
            if (!groupNodes.length) return null;
            return (
              <div key={group.id}>
                <div className="mb-2 flex items-center justify-between gap-2">
                  <div className="flex items-center gap-1.5 text-[10px] font-medium uppercase tracking-[0.12em] text-slate-500">
                    <span className={`h-1.5 w-1.5 rounded-full ${group.dot}`} />
                    {group.label}
                    <span className="text-slate-600">{groupNodes.length}</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => void testAll(group.id)}
                    disabled={testBusy}
                    className="text-[10px] text-slate-500 transition hover:text-orange-300 disabled:opacity-40"
                  >
                    Test all
                  </button>
                </div>
                <div className="grid gap-2 sm:grid-cols-2 xl:grid-cols-3">
                  {groupNodes.map((node) => {
                    const cooling = (cooldowns[node.id] ?? 0) > now;
                    const state = cooling ? 'cooling' : !node.enabled ? 'disabled' : flashes[node.id]?.state ?? node.state;
                    const dot = state === 'failed' || state === 'fail' ? 'bg-rose-400'
                      : state === 'retry' || cooling ? 'bg-amber-400'
                        : state === 'disabled' ? 'bg-slate-600' : 'bg-emerald-400';
                    const rate = node.requests ? Math.round((node.successes / node.requests) * 100) : 0;
                    return (
                      <div key={node.id} className="rounded-lg border border-white/10 bg-slate-900/70 p-2.5">
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-slate-800 text-slate-300">
                              <Cpu size={10} />
                            </span>
                            <p className="truncate text-[11px] font-medium text-slate-200">{node.label}</p>
                          </div>
                          <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} />
                        </div>
                        <p className="mt-1 truncate text-[10px] text-slate-500">{node.model || node.provider}</p>
                        <div className="mt-2 grid grid-cols-3 gap-2 border-t border-white/5 pt-2 text-[10px]">
                          <div>
                            <p className="text-slate-600">Tokens</p>
                            <p className="text-slate-300">{formatTokens(node.tokens_total)}</p>
                          </div>
                          <div>
                            <p className="text-slate-600">Requests</p>
                            <p className="text-slate-300">{node.requests}</p>
                          </div>
                          <div>
                            <p className="text-slate-600">Est. cost</p>
                            <p className="text-slate-300">{formatCost(node.cost_estimate ?? 0)}</p>
                          </div>
                        </div>
                        <div className="mt-2 flex items-center justify-between text-[9px] text-slate-500">
                          <span className="inline-flex items-center gap-1">
                            <Timer size={9} /> reset {formatCountdown(node.quota_reset_in ?? 0)}
                          </span>
                          <span>{node.accounts ?? 1} account</span>
                        </div>
                        <div className="mt-1 h-1 overflow-hidden rounded-full bg-white/5" title={`${rate}% success`}>
                          <div className="h-full rounded-full bg-emerald-400/70" style={{ width: `${rate}%` }} />
                        </div>
                      </div>
                    );
                  })}
                </div>
              </div>
            );
          })}
          {!nodes.length && (
            <p className="py-3 text-center text-[11px] text-slate-600">
              No provider configured yet — add a key in Keys & endpoints or select a Chrome profile.
            </p>
          )}
        </div>
        <p className="border-t border-white/5 px-3 py-2 text-[9px] leading-4 text-slate-600">
          Estimates are for comparison only, never billing. Reset countdowns are local rolling windows,
          not provider-reported quota.
        </p>
      </div>

      <div
        ref={boxRef}
        className="relative h-[300px] overflow-hidden rounded-xl border border-white/10 bg-slate-950/60 sm:h-[360px]"
      >
        <svg className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
          {geometry.points.map((point, index) => (
            <line
              key={nodes[index]?.id ?? index}
              x1={geometry.cx} y1={geometry.cy} x2={point.x} y2={point.y}
              stroke="rgba(148,163,184,0.28)" strokeWidth={1}
              strokeDasharray="4 6"
            />
          ))}
        </svg>

        {/* 9router architecture style: tier badges beside the routing topology. */}
        <div className="pointer-events-none absolute right-2 top-1/2 z-10 hidden -translate-y-1/2 flex-col gap-2 xl:flex">
          {TIER_GROUPS.map((group) => {
            const members = nodes.filter((node) => (node.tier ?? 'cheap') === group.id);
            const Icon = group.id === 'subscription' ? Crown : group.id === 'cheap' ? Rocket : Gift;
            return (
              <div key={group.id} className={`w-[104px] rounded-lg border bg-slate-900/95 p-2 text-center ${group.badge}`}>
                <span className="mx-auto flex h-6 w-6 items-center justify-center rounded-md bg-black/20">
                  <Icon size={12} />
                </span>
                <p className="mt-1 text-[9px] font-semibold uppercase tracking-[0.12em]">{group.short}</p>
                <p className="mt-0.5 truncate text-[8px] opacity-70">
                  {members.length ? members.map((node) => node.label.split(' · ')[0]).join(', ') : '—'}
                </p>
              </div>
            );
          })}
        </div>

        <div
          className="absolute z-10 flex w-[132px] flex-col items-center justify-center rounded-xl border border-orange-500/40 bg-slate-900/95 px-3 py-2 text-center sm:w-[148px]"
          style={{ left: geometry.cx, top: geometry.cy, transform: 'translate(-50%,-50%)' }}
        >
          <span className="flex h-6 w-6 items-center justify-center rounded-md bg-orange-500/15 text-orange-300">
            <Activity size={13} />
          </span>
          <p className="mt-1 text-[11px] font-medium text-slate-100">DubVibe Router</p>
          <p className="text-[10px] text-slate-400">{nodes.length} nodes · {totals.requests} req</p>
          <p className="text-[9px] text-slate-500">{formatTokens(totals.tokens_total)} tok · {formatCost(costEstimate)} est.</p>
          {ripples.map((at) => (
            <span
              key={at}
              className="api-ripple pointer-events-none absolute inset-0 rounded-xl border border-orange-400/70"
              onAnimationEnd={() => setRipples((value) => value.filter((item) => item !== at))}
            />
          ))}
        </div>

        {flights.map((flight) => (
          <span
            key={flight.key}
            className="api-fly pointer-events-none absolute h-2 w-2 rounded-full"
            style={{
              left: flight.x, top: flight.y, background: flight.color,
              boxShadow: `0 0 10px ${flight.color}`,
              ['--dx' as string]: `${flight.dx}px`,
              ['--dy' as string]: `${flight.dy}px`,
            } as React.CSSProperties}
            onAnimationEnd={() => setFlights((value) => value.filter((item) => item.key !== flight.key))}
          />
        ))}

        {floats.map((float) => (
          <span
            key={float.key}
            className="api-float pointer-events-none absolute z-20 whitespace-nowrap text-[10px] font-semibold text-emerald-300"
            style={{ left: float.x, top: float.y }}
            onAnimationEnd={() => setFloats((value) => value.filter((item) => item.key !== float.key))}
          >
            {float.text}
          </span>
        ))}

        {nodes.map((node, index) => {
          const point = geometry.points[index];
          if (!point) return null;
          const flash = flashes[node.id];
          const cooling = (cooldowns[node.id] ?? 0) > now;
          const state = cooling ? 'cooling' : !node.enabled ? 'disabled' : flash?.state ?? node.state;
          const tone = state === 'success' ? 'border-emerald-400/60 bg-emerald-500/10'
            : state === 'fail' || state === 'failed' ? 'border-rose-400/60 bg-rose-500/10'
              : state === 'retry' || state === 'cooling' || state === 'cooldown' ? 'border-amber-400/60 bg-amber-500/10'
                : state === 'disabled' ? 'border-slate-700 bg-slate-900/60'
                  : state === 'sending' ? 'border-sky-400/70 bg-sky-500/10' : 'border-cyan-500/30 bg-slate-900/80';
          const dot = state === 'success' ? 'bg-emerald-400'
            : state === 'fail' || state === 'failed' ? 'bg-rose-400'
              : cooling ? 'bg-amber-400' : !node.enabled ? 'bg-slate-600' : 'bg-cyan-400';
          return (
            <div
              key={node.id}
              className={`absolute w-[120px] rounded-lg border px-2.5 py-2 transition-colors sm:w-[152px] ${tone} ${state === 'sending' ? 'api-sending' : ''} ${state === 'fail' ? 'api-shake' : ''}`}
              style={{ left: point.x, top: point.y, transform: 'translate(-50%,-50%)' }}
              title={node.last_error ?? undefined}
            >
              <div className="flex items-center gap-1.5">
                <span className="flex h-5 w-5 shrink-0 items-center justify-center rounded-md bg-slate-800 text-slate-300">
                  <Cpu size={10} />
                </span>
                <p className="min-w-0 flex-1 truncate text-[11px] font-medium text-slate-100">{node.label}</p>
                <span className={`h-1.5 w-1.5 shrink-0 rounded-full ${dot}`} />
              </div>
              <p className="mt-1 truncate text-[10px] text-slate-400">{node.model || '—'}</p>
              <div className="mt-1 flex items-center justify-between border-t border-white/5 pt-1 text-[9px] text-slate-500">
                <span className="truncate">{node.key_hint || node.provider}</span>
                <span className="shrink-0">{node.requests} req</span>
              </div>
              <div className="mt-0.5 flex items-center justify-between text-[9px] text-slate-500">
                <span>{node.last_latency_ms ? `${node.last_latency_ms} ms` : '—'}</span>
                <span>{formatTokens(node.tokens_total)}</span>
              </div>
              {flash?.state === 'retry' && (
                <span className="mt-1 inline-block rounded bg-amber-500/20 px-1 py-0.5 text-[9px] text-amber-200">retry</span>
              )}
              {cooling && (
                <p className="mt-0.5 text-[9px] text-amber-300">
                  cooling {ago(Math.round(((cooldowns[node.id] ?? now) - now) / 1000))}
                </p>
              )}
            </div>
          );
        })}

        {!nodes.length && (
          <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-xs text-slate-500">
            No provider nodes available — add a key in Keys & endpoints or select a Chrome profile.
          </p>
        )}
      </div>

      <div className="rounded-xl border border-white/10 bg-slate-950/60">
        <div className="flex items-center justify-between border-b border-white/5 px-3 py-2">
          <div className="flex items-center gap-2">
            <span className="flex h-5 w-5 items-center justify-center rounded-md bg-slate-800 text-slate-400">
              <Activity size={10} />
            </span>
            <p className="text-[11px] font-medium text-slate-200">Event log</p>
          </div>
          <div className="flex items-center gap-2">
            <p className="text-[10px] text-slate-600">{log.length} / 50</p>
            <button
              type="button"
              onClick={exportLog}
              disabled={!log.length}
              title="Export request log as JSON"
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-[10px] text-slate-500 transition hover:bg-white/5 hover:text-orange-300 disabled:opacity-40"
            >
              <Download size={10} /> Export
            </button>
          </div>
        </div>
        <div className="max-h-52 overflow-x-auto overflow-y-auto px-3 py-1 font-mono text-[10px] leading-5">
          {!log.length && <p className="py-2 text-slate-600">Waiting for API activity…</p>}
          {log.map((row, index) => {
            const node = nodes.find((item) => item.id === row.node_id);
            const label = node?.label ?? row.node_id;
            const tone = row.status === 'success' ? 'text-emerald-300'
              : row.status === 'retry' ? 'text-amber-300' : 'text-rose-300';
            return (
              <div key={`${row.at}-${index}`} className="flex gap-2 whitespace-nowrap">
                <span className="text-slate-600">{new Date(row.at).toLocaleTimeString()}</span>
                <span className="w-24 truncate text-slate-400">{label}</span>
                <span className="w-36 truncate text-slate-500">{row.model || '—'}</span>
                <span className="w-8 text-slate-500">{row.lines || ''}</span>
                <span className="w-14 text-slate-500">{row.latency_ms} ms</span>
                <span className="w-16 text-slate-500">{formatTokens(row.tokens)} tok</span>
                <span className={tone}>
                  {row.status}{row.http_status ? ` ${row.http_status}` : ''}
                  {row.error_short ? ` · ${row.error_short}` : ''}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <p className="flex items-center gap-1.5 text-[10px] text-slate-600">
        {failed ? <AlertTriangle size={11} className="text-rose-400" />
          : coolingCount ? <CircleSlash size={11} className="text-amber-400" />
            : <CheckCircle2 size={11} className="text-emerald-400" />}
        One node: the Chrome profile used for Gemini web. Nothing is uploaded and no credential is shown.
        {' '}Counters reset when the service restarts.
      </p>
    </div>
  );
}
