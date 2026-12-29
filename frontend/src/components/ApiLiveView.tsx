import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  Activity, AlertTriangle, CheckCircle2, CircleSlash, Download,
  Globe, KeyRound, Loader2, Radio, RefreshCw, ShieldAlert, Timer, Wallet, X, Zap,
} from 'lucide-react';

/**
 * Online AI Providers -> Live tab.
 *
 * Single primary view: node graph centered on DubVibe Router, tier filter pills
 * above, unified status legend, right-side detail drawer (with expanded Gemini Web
 * multi-account router pool), and an auto-expanding event log.
 *
 * Data sources:
 * - `GET /api/api-live/snapshot` (provider nodes, totals, recent log)
 * - `GET /api/accounts/gemini-web` (real persisted account_router pool state)
 * - `/ws` `api_event` frames (live routing animation, failover, active account highlight)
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
  tier?: 'subscription' | 'cheap' | 'free' | string;
  quota_window?: number;
  quota_reset_in?: number;
  price_per_million?: number;
  cost_estimate?: number;
  accounts?: number;
}

interface PoolAccount {
  profile_id: string;
  label: string;
  display_name: string;
  email: string;
  state: 'ready' | 'busy' | 'cooldown' | 'banned' | string;
  banned: boolean;
  turns_in_window: number;
  max_turns: number;
  cooldown_until: number; // epoch seconds
  cooldown_remaining_s: number;
  last_used: number; // epoch seconds
  fail_reason: string;
}

interface GeminiPoolSnapshot {
  configured_count: number;
  max_pool_size: number;
  max_turns_per_account: number;
  rate_window_min: number;
  summary: { ready: number; busy: number; cooldown: number; banned: number };
  accounts: PoolAccount[];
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

type NodeVisualState = 'ready' | 'busy' | 'cooldown' | 'banned' | 'unconfigured';
type TierFilter = 'all' | 'subscription' | 'cheap' | 'free';

const API_BASE = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
const MAX_FLIGHTS = 30;
const nf = new Intl.NumberFormat('en-US');

function wsUrl(): string {
  const base = import.meta.env.DEV
    ? `${window.location.protocol === 'https:' ? 'wss://' : 'ws://'}${window.location.host}`
    : 'ws://127.0.0.1:8001';
  return `${base}/ws`;
}

function formatTokens(value: number): string {
  if (!value) return '0';
  return value >= 1000 ? `${(value / 1000).toFixed(value >= 10000 ? 0 : 1)}k` : String(value);
}

function formatCost(value: number): string {
  if (!value) return '$0.00';
  if (value < 0.01) return `$${value.toFixed(4)}`;
  return `$${value.toFixed(2)}`;
}

function formatMmSs(seconds: number): string {
  if (!seconds || seconds <= 0) return '00:00';
  const total = Math.ceil(seconds);
  const hours = Math.floor(total / 3600);
  const mins = Math.floor((total % 3600) / 60);
  const secs = total % 60;
  if (hours > 0) {
    return `${hours}:${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
  }
  return `${String(mins).padStart(2, '0')}:${String(secs).padStart(2, '0')}`;
}

function formatRelative(epochSeconds: number, nowMs: number): string {
  if (!epochSeconds || epochSeconds <= 0) return 'never';
  const diff = Math.max(0, Math.floor(nowMs / 1000 - epochSeconds));
  if (diff < 10) return 'just now';
  if (diff < 60) return `${diff}s ago`;
  if (diff < 3600) return `${Math.floor(diff / 60)}m ago`;
  return `${Math.floor(diff / 3600)}h ago`;
}

const STATUS_STYLE: Record<NodeVisualState, {
  dot: string; pill: string; border: string; stroke: string; label: string;
}> = {
  ready: {
    dot: 'bg-emerald-400',
    pill: 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200',
    border: 'border-emerald-500/40 bg-slate-900/90',
    stroke: 'rgba(52,211,153,0.45)',
    label: 'Ready',
  },
  busy: {
    dot: 'bg-sky-400',
    pill: 'border-sky-500/40 bg-sky-500/15 text-sky-200',
    border: 'border-sky-400/70 bg-sky-500/15',
    stroke: 'rgba(56,189,248,0.85)',
    label: 'Busy',
  },
  cooldown: {
    dot: 'bg-amber-400',
    pill: 'border-amber-500/40 bg-amber-500/15 text-amber-200',
    border: 'border-amber-400/60 bg-amber-500/10',
    stroke: 'rgba(251,191,36,0.75)',
    label: 'Cooldown',
  },
  banned: {
    dot: 'bg-rose-400',
    pill: 'border-rose-500/40 bg-rose-500/15 text-rose-200',
    border: 'border-rose-400/60 bg-rose-500/10',
    stroke: 'rgba(248,113,113,0.75)',
    label: 'Banned / Error',
  },
  unconfigured: {
    dot: 'bg-slate-600',
    pill: 'border-slate-700 bg-slate-800/70 text-slate-400',
    border: 'border-slate-700/80 bg-slate-900/60',
    stroke: 'rgba(100,116,139,0.28)',
    label: 'Unconfigured',
  },
};

const TIER_FILTERS: Array<{ id: TierFilter; label: string }> = [
  { id: 'all', label: 'All' },
  { id: 'subscription', label: 'Subscription' },
  { id: 'cheap', label: 'Cheap' },
  { id: 'free', label: 'Free' },
];

function displayTitle(node: LiveNode): string {
  if (node.provider === 'chrome') {
    const clean = node.label.startsWith('Chrome') ? node.label : `Chrome · ${node.label}`;
    return `Gemini Web — ${clean}`;
  }
  if (node.provider === 'gemini') {
    const model = node.model || 'gemini-2.5-flash';
    return `Gemini API — ${model}`;
  }
  return node.model ? `${node.label} — ${node.model}` : node.label;
}

function shortSubtitle(node: LiveNode): string {
  if (node.provider === 'chrome') return node.model || 'gemini.google.com';
  return node.model || node.key_hint || node.provider;
}

export default function ApiLiveView() {
  const [snapshot, setSnapshot] = useState<Snapshot | null>(null);
  const [nodes, setNodes] = useState<LiveNode[]>([]);
  const [pool, setPool] = useState<GeminiPoolSnapshot | null>(null);
  const [totals, setTotals] = useState({
    requests: 0, successes: 0, failures: 0, tokens_total: 0, cost_estimate: 0,
  });
  const [log, setLog] = useState<LogRow[]>([]);
  const [flights, setFlights] = useState<Flight[]>([]);
  const [activeNodes, setActiveNodes] = useState<Record<string, { state: string; at: number }>>({});
  const [activeAccountId, setActiveAccountId] = useState<string>('');
  const [failoverNote, setFailoverNote] = useState<string>('');
  const [ripples, setRipples] = useState<number[]>([]);
  const [floats, setFloats] = useState<Array<{ key: string; x: number; y: number; text: string }>>([]);
  const [live, setLive] = useState(false);
  const [cooldowns, setCooldowns] = useState<Record<string, number>>({});
  const [tierFilter, setTierFilter] = useState<TierFilter>('all');
  const [selectedNodeId, setSelectedNodeId] = useState<string | null>(null);
  const [testBusy, setTestBusy] = useState(false);
  const [testNote, setTestNote] = useState<string>('');
  const [size, setSize] = useState({ w: 680, h: 360 });
  const [nowMs, setNowMs] = useState(() => Date.now());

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

  // Live 1-second tick for cooldown countdowns and relative timestamps.
  useEffect(() => {
    const timer = window.setInterval(() => setNowMs(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  useEffect(() => {
    const element = boxRef.current;
    if (!element) return undefined;
    const observer = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect && rect.width > 0 && rect.height > 0) {
        setSize({ w: rect.width, h: rect.height });
      }
    });
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  const loadPool = useCallback(async () => {
    try {
      const response = await fetch(`${API_BASE}/api/accounts/gemini-web`);
      if (!response.ok) return;
      const data = (await response.json()) as GeminiPoolSnapshot;
      setPool(data);
    } catch {
      // Pool endpoint unavailable while backend reloads; retry on next event/load.
    }
  }, []);

  const loadSnapshot = useCallback(async () => {
    for (let attempt = 0; attempt < 4; attempt += 1) {
      try {
        const response = await fetch(`${API_BASE}/api/api-live/snapshot`);
        if (!response.ok) throw new Error(`HTTP ${response.status}`);
        const data = (await response.json()) as Snapshot;
        setSnapshot(data);
        setNodes(data.nodes.map((node) => ({ ...node })));
        setTotals({ ...data.totals, cost_estimate: data.totals.cost_estimate ?? 0 });
        setLog((data.recent ?? []).map((row) => ({
          ...row,
          at: row.at < 1e12 ? Math.round(row.at * 1000) : row.at,
        })));
        const until: Record<string, number> = {};
        for (const node of data.nodes) {
          if (node.state === 'cooling' && node.cooldown_remaining) {
            until[node.id] = Date.now() + node.cooldown_remaining * 1000;
          }
        }
        setCooldowns(until);
        // Auto-select the Gemini Web Chrome node on first load so the pool drawer is immediately visible.
        setSelectedNodeId((prev) => {
          if (prev && data.nodes.some((n) => n.id === prev)) return prev;
          const chromeNode = data.nodes.find((n) => n.provider === 'chrome');
          return chromeNode?.id ?? data.nodes[0]?.id ?? null;
        });
        void loadPool();
        return;
      } catch {
        await new Promise((resolve) => setTimeout(resolve, 1200));
      }
    }
  }, [loadPool]);

  useEffect(() => {
    void loadSnapshot();
  }, [loadSnapshot]);

  const visibleNodes = useMemo(() => {
    if (tierFilter === 'all') return nodes;
    return nodes.filter((node) => (node.tier ?? 'cheap') === tierFilter);
  }, [nodes, tierFilter]);

  // Spacious radial geometry around DubVibe Router: guarantees zero overlap between
  // provider cards and the center router hub across all desktop widths.
  const geometry = useMemo(() => {
    const cx = size.w / 2;
    const cy = size.h / 2;
    const count = visibleNodes.length;
    const nodeW = size.w < 640 ? 156 : 184;
    const nodeH = 88;
    const rx = Math.max(135, Math.min(size.w * 0.36, (size.w - nodeW - 28) / 2, 320));
    const ry = Math.max(108, Math.min(size.h * 0.37, (size.h - nodeH - 20) / 2, 146));
    const points = visibleNodes.map((_, index) => {
      const angle = -Math.PI / 2 + (index * 2 * Math.PI) / Math.max(count, 1);
      return { x: cx + Math.cos(angle) * rx, y: cy + Math.sin(angle) * ry };
    });
    return { cx, cy, points, nodeW };
  }, [visibleNodes, size.w, size.h]);

  const visibleIndex = useMemo(() => {
    const map = new Map<string, number>();
    visibleNodes.forEach((node, index) => map.set(node.id, index));
    return map;
  }, [visibleNodes]);

  const chromeGraphNode = useMemo(
    () => nodes.find((node) => node.provider === 'chrome') ?? null,
    [nodes],
  );

  const resolveVisualState = useCallback((node: LiveNode): NodeVisualState => {
    const cooling = (cooldowns[node.id] ?? 0) > nowMs;
    const flash = activeNodes[node.id];
    const recentFlash = flash && (nowMs - flash.at < 4500 || flash.state === 'busy');

    if (recentFlash && flash.state === 'busy') return 'busy';
    if (node.provider === 'chrome' && pool && pool.configured_count > 0) {
      const hasBusy = pool.accounts.some((a) => a.state === 'busy' || a.profile_id === activeAccountId);
      if (hasBusy) return 'busy';
      const hasReady = pool.accounts.some((a) => a.state === 'ready' && a.cooldown_until * 1000 <= nowMs);
      if (hasReady) return 'ready';
      const hasCooling = pool.accounts.some((a) => a.state === 'cooldown' && a.cooldown_until * 1000 > nowMs);
      if (hasCooling) return 'cooldown';
      if (pool.accounts.some((a) => a.banned || a.state === 'banned')) return 'banned';
    }
    if (!node.enabled) return 'unconfigured';
    if (cooling || node.state === 'cooling' || node.state === 'cooldown') return 'cooldown';
    if (node.state === 'failed' || node.state === 'fail' || node.state === 'banned') return 'banned';
    return 'ready';
  }, [activeAccountId, activeNodes, cooldowns, nowMs, pool]);

  const applyEvents = useCallback((events: ApiEvent[]) => {
    if (!events.length) return;
    const newFlights: Flight[] = [];
    const newFloats: Array<{ key: string; x: number; y: number; text: string }> = [];
    const now = Date.now();
    let shouldRefreshPool = false;

    setNodes((current) => {
      if (!current.length) return current;
      const next = current.map((node) => ({ ...node }));
      const byId = new Map(next.map((node) => [node.id, node]));
      const chromeFallback = next.find((n) => n.provider === 'chrome');
      for (const event of events) {
        if (event.phase === 'cache_hit') continue;
        const targetId = byId.has(event.node_id)
          ? event.node_id
          : (event.provider === 'chrome' && chromeFallback ? chromeFallback.id : event.node_id);
        const node = byId.get(targetId);
        if (!node) continue;
        if (event.phase === 'start') {
          node.requests += 1;
          node.state = 'busy';
        } else if (event.phase === 'success') {
          node.successes += 1;
          node.tokens_total += event.prompt_tokens + event.output_tokens + event.thoughts_tokens;
          node.cost_estimate = Number(
            (((node.tokens_total || 0) / 1_000_000) * (node.price_per_million ?? 0)).toFixed(4),
          );
          node.last_latency_ms = event.latency_ms;
          node.state = 'ready';
          if (event.model) node.model = event.model;
          setCooldowns((prev) => {
            if (!(targetId in prev)) return prev;
            const copy = { ...prev };
            delete copy[targetId];
            return copy;
          });
        } else if (event.phase === 'fail' || event.phase === 'retry') {
          node.failures += 1;
          node.last_latency_ms = event.latency_ms;
          node.state = event.http_status === 429 ? 'cooling' : 'failed';
          if (event.http_status === 429) {
            setCooldowns((prev) => ({ ...prev, [targetId]: now + 60_000 }));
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

    setActiveNodes((current) => {
      const next = { ...current };
      for (const event of events) {
        if (event.phase === 'cache_hit' || !event.node_id) continue;
        const graphId = visibleIndex.has(event.node_id)
          ? event.node_id
          : (event.provider === 'chrome' && chromeGraphNode ? chromeGraphNode.id : event.node_id);
        next[graphId] = {
          state: event.phase === 'start' ? 'busy'
            : event.phase === 'success' ? 'ready'
              : event.phase === 'retry' ? 'cooldown' : 'banned',
          at: now,
        };
      }
      return next;
    });

    for (const event of events) {
      if (event.provider === 'chrome' && event.node_id.startsWith('chrome:')) {
        const pid = event.node_id.slice('chrome:'.length);
        shouldRefreshPool = true;
        if (event.error_short === 'account_switch') {
          setFailoverNote(`Failover -> switched to account ${pid.slice(0, 8)}`);
          setActiveAccountId(pid);
        } else if (event.phase === 'start') {
          setActiveAccountId(pid);
        } else if (event.phase === 'success' || event.phase === 'fail') {
          setActiveAccountId((curr) => (curr === pid ? '' : curr));
        }
      }

      if (event.phase === 'cache_hit') {
        setRipples((value) => [...value.slice(-4), now]);
        continue;
      }
      const targetId = visibleIndex.has(event.node_id)
        ? event.node_id
        : (event.provider === 'chrome' && chromeGraphNode ? chromeGraphNode.id : event.node_id);
      const index = visibleIndex.get(targetId);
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
            x: point.x, y: point.y - 28,
            text: `+${nf.format(tokens)} tok`,
          });
        }
      }
    }

    if (newFlights.length) setFlights((value) => [...value, ...newFlights].slice(-MAX_FLIGHTS));
    if (newFloats.length) setFloats((value) => [...value, ...newFloats].slice(-8));
    if (shouldRefreshPool) void loadPool();

    setLog((current) => {
      const rows = events
        .filter((event) => event.phase !== 'cache_hit')
        .filter((event) => event.phase !== 'start' || event.provider === 'chrome')
        .map<LogRow>((event) => ({
          at: now,
          node_id: event.node_id,
          label: '',
          model: event.model,
          lines: event.lines,
          latency_ms: event.latency_ms,
          tokens: event.prompt_tokens + event.output_tokens + event.thoughts_tokens,
          status: event.error_short === 'account_switch'
            ? 'failover'
            : event.phase === 'start' ? 'routed' : event.phase,
          error_short: event.error_short === 'account_switch' ? 'switched account' : event.error_short,
          http_status: event.http_status,
        }));
      return [...rows.reverse(), ...current].slice(0, 50);
    });
  }, [chromeGraphNode, geometry, loadPool, nodes, visibleIndex]);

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
          // Ignore non-API progress frames.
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
      if (frameRef.current !== null) {
        window.cancelAnimationFrame(frameRef.current);
        frameRef.current = null;
      }
      socketRef.current?.close();
    };
  }, [loadSnapshot]);

  const testPrompt = async () => {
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
      void loadPool();
    } catch (error) {
      setTestNote(error instanceof Error ? error.message : 'Test failed');
    } finally {
      setTestBusy(false);
    }
  };

  const testAll = async () => {
    if (!visibleNodes.length) return;
    setTestBusy(true);
    setTestNote('');
    const results: string[] = [];
    for (const node of visibleNodes) {
      try {
        if (node.provider === 'chrome') {
          const response = await fetch(`${API_BASE}/api/accounts/gemini-web/health-check`, { method: 'POST' });
          const body = (await response.json().catch(() => ({}))) as Partial<GeminiPoolSnapshot> & { detail?: string };
          if (response.ok && body.summary) {
            setPool(body as GeminiPoolSnapshot);
            results.push(`Gemini Web pool: ${body.summary.ready} ready, ${body.summary.cooldown} cooldown, ${body.summary.banned} banned`);
          } else {
            results.push(`Gemini Web: ${body.detail || `HTTP ${response.status}`}`);
          }
        } else if (node.enabled) {
          const response = await fetch(
            `${API_BASE}/api/providers/${encodeURIComponent(node.provider)}/test`,
            { method: 'POST' },
          );
          const body = await response.json().catch(() => ({}));
          results.push(`${displayTitle(node)}: ${response.ok ? 'ready' : (body.detail || `HTTP ${response.status}`)}`);
        }
      } catch (error) {
        results.push(`${displayTitle(node)}: ${error instanceof Error ? error.message : 'failed'}`);
      }
    }
    setTestNote(results.join(' · ').slice(0, 400));
    setTestBusy(false);
    void loadSnapshot();
  };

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

  const selectedNode = useMemo(
    () => nodes.find((n) => n.id === selectedNodeId) ?? null,
    [nodes, selectedNodeId],
  );

  // Live summary across all nodes for the top badge.
  const visualStates = nodes.map((n) => resolveVisualState(n));
  const hasBusy = visualStates.includes('busy');
  const hasBanned = visualStates.includes('banned');
  const coolingCount = visualStates.filter((s) => s === 'cooldown').length;
  const badge = hasBusy ? 'Routing'
    : hasBanned ? 'Attention'
      : coolingCount ? `${coolingCount} cooldown`
        : nodes.length ? 'All ready' : 'No nodes';
  const badgeTone = hasBusy ? STATUS_STYLE.busy.pill
    : hasBanned ? STATUS_STYLE.banned.pill
      : coolingCount ? STATUS_STYLE.cooldown.pill
        : STATUS_STYLE.ready.pill;

  // Live pool summary recalculated against current second.
  const livePoolCounts = useMemo(() => {
    if (!pool) return { ready: 0, busy: 0, cooldown: 0, banned: 0 };
    const counts = { ready: 0, busy: 0, cooldown: 0, banned: 0 };
    for (const acct of pool.accounts) {
      const rem = acct.cooldown_until > 0 ? Math.max(0, acct.cooldown_until - nowMs / 1000) : 0;
      if (acct.profile_id === activeAccountId || acct.state === 'busy') counts.busy += 1;
      else if ((acct.banned || acct.state === 'banned') && rem > 0) counts.banned += 1;
      else if (acct.state === 'cooldown' && rem > 0) counts.cooldown += 1;
      else counts.ready += 1;
    }
    return counts;
  }, [activeAccountId, nowMs, pool]);

  return (
    <div className="space-y-3">
      <style>{`
        @keyframes api-fly { 0% { transform: translate(0,0) scale(.4); opacity: 0 } 18% { opacity: 1 } 100% { transform: translate(var(--dx), var(--dy)) scale(1); opacity: 0 } }
        @keyframes api-pulse { 0%,100% { box-shadow: 0 0 0 0 rgba(56,189,248,.55) } 50% { box-shadow: 0 0 0 8px rgba(56,189,248,0) } }
        @keyframes api-dash { to { stroke-dashoffset: -20 } }
        @keyframes api-ripple { 0% { transform: scale(.9); opacity: .55 } 100% { transform: scale(1.55); opacity: 0 } }
        @keyframes api-float { 0% { transform: translate(-50%,0); opacity: 1 } 100% { transform: translate(-50%,-26px); opacity: 0 } }
        .api-fly { animation: api-fly 560ms ease-out forwards }
        .api-ripple { animation: api-ripple 700ms ease-out forwards }
        .api-float { animation: api-float 900ms ease-out forwards }
        .api-busy { animation: api-pulse 1.2s ease-in-out infinite }
        .api-edge-active { animation: api-dash 0.7s linear infinite }
        @media (prefers-reduced-motion: reduce) {
          .api-fly, .api-ripple, .api-float, .api-busy, .api-edge-active { animation: none !important }
        }
      `}</style>

      {/* Top bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5 min-w-0">
          <span className="flex h-7 w-7 shrink-0 items-center justify-center rounded-lg bg-orange-500/15 text-orange-300">
            <Radio size={14} className={live ? '' : 'opacity-50'} />
          </span>
          <div className="min-w-0">
            <p className="text-[13px] font-medium text-slate-100">Live activity</p>
            <p className="text-[11px] text-slate-400">
              {live ? 'Live over WebSocket' : 'Disconnected — retrying'} · {Math.round(snapshot?.req_per_min ?? 0)} req/min
            </p>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="inline-flex items-center gap-1 rounded-lg border border-white/10 bg-slate-900/80 px-2.5 py-1 text-[11px] text-slate-300">
            <Wallet size={11} className="text-orange-300" /> {formatCost(costEstimate)} est.
          </span>
          <button
            type="button"
            onClick={() => void testAll()}
            disabled={testBusy || !nodes.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-orange-500/35 bg-orange-500/10 px-2.5 py-1.5 text-[11px] font-medium text-orange-200 transition hover:bg-orange-500/20 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {testBusy ? <Loader2 size={12} className="animate-spin" /> : <RefreshCw size={12} />}
            Test all
          </button>
          <button
            type="button"
            onClick={() => void testPrompt()}
            disabled={testBusy || !nodes.length}
            className="inline-flex items-center gap-1.5 rounded-lg border border-orange-500/40 bg-orange-500 px-3 py-1.5 text-[11px] font-medium text-slate-950 transition hover:bg-orange-400 disabled:cursor-not-allowed disabled:opacity-40"
          >
            {testBusy ? <Loader2 size={12} className="animate-spin" /> : <Zap size={12} />}
            {testBusy ? 'Sending…' : 'Test prompt'}
          </button>
          <span className={`rounded-full border px-2.5 py-1 text-[10px] font-medium ${badgeTone}`}>{badge}</span>
        </div>
      </div>

      {testNote && (
        <p className="rounded-lg border border-orange-500/30 bg-orange-500/10 px-3 py-2 text-[11px] text-orange-100">
          {testNote}
        </p>
      )}
      {failoverNote && (
        <p className="flex items-center justify-between rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-1.5 text-[11px] text-amber-200">
          <span className="inline-flex items-center gap-1.5"><ShieldAlert size={12} /> {failoverNote}</span>
          <button type="button" onClick={() => setFailoverNote('')} className="text-amber-300/70 hover:text-amber-100">
            <X size={12} />
          </button>
        </p>
      )}

      {/* Tier filter pills + unified status legend */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5">
          {TIER_FILTERS.map((tier) => {
            const count = tier.id === 'all'
              ? nodes.length
              : nodes.filter((n) => (n.tier ?? 'cheap') === tier.id).length;
            const active = tierFilter === tier.id;
            return (
              <button
                key={tier.id}
                type="button"
                onClick={() => setTierFilter(tier.id)}
                className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-1 text-[11px] font-medium transition ${
                  active
                    ? 'border-orange-400/60 bg-orange-500/20 text-orange-100'
                    : 'border-white/10 bg-slate-900/70 text-slate-300 hover:border-white/20 hover:text-slate-100'
                }`}
              >
                <span>{tier.label}</span>
                <span className="text-[10px] text-slate-400">{count}</span>
              </button>
            );
          })}
        </div>

        {/* Unified status legend — never truncated */}
        <div className="flex flex-wrap items-center gap-3 text-[10px] text-slate-300">
          {(['ready', 'busy', 'cooldown', 'banned', 'unconfigured'] as NodeVisualState[]).map((st) => (
            <span key={st} className="inline-flex items-center gap-1.5 whitespace-nowrap">
              <span className={`h-2 w-2 rounded-full ${STATUS_STYLE[st].dot}`} />
              {STATUS_STYLE[st].label}
            </span>
          ))}
        </div>
      </div>

      {/* Primary view: Full-width Node Graph + Clean Horizontal Detail Panel below (prevents graph squeeze/overlap) */}
      <div className="space-y-3">
        <div
          ref={boxRef}
          className="relative h-[380px] overflow-hidden rounded-xl border border-white/10 bg-slate-950/75 sm:h-[400px]"
        >
          <svg className="pointer-events-none absolute inset-0 h-full w-full" aria-hidden>
            {geometry.points.map((point, index) => {
              const node = visibleNodes[index];
              if (!node) return null;
              const vState = resolveVisualState(node);
              const isSelected = node.id === selectedNodeId;
              const isBusy = vState === 'busy';
              return (
                <line
                  key={node.id}
                  x1={geometry.cx} y1={geometry.cy} x2={point.x} y2={point.y}
                  stroke={isBusy ? STATUS_STYLE.busy.stroke : isSelected ? 'rgba(251,146,60,0.65)' : STATUS_STYLE[vState].stroke}
                  strokeWidth={isBusy ? 2.2 : isSelected ? 1.8 : 1.1}
                  strokeDasharray={isBusy ? '6 4' : '4 6'}
                  className={isBusy ? 'api-edge-active' : ''}
                />
              );
            })}
          </svg>

          {/* Center DubVibe Router node */}
          <div
            className="absolute z-10 flex w-[144px] flex-col items-center justify-center rounded-xl border border-orange-500/50 bg-slate-900/95 px-3 py-2 text-center shadow-lg shadow-orange-950/30"
            style={{ left: geometry.cx, top: geometry.cy, transform: 'translate(-50%,-50%)' }}
          >
            <span className="flex h-6 w-6 items-center justify-center rounded-md bg-orange-500/20 text-orange-300">
              <Activity size={13} />
            </span>
            <p className="mt-1 text-[11px] font-semibold text-slate-100">DubVibe Router</p>
            <p className="text-[10px] text-slate-300">{visibleNodes.length} nodes · {totals.requests} req</p>
            <p className="text-[10px] text-slate-400">{formatTokens(totals.tokens_total)} tok · {formatCost(costEstimate)}</p>
            {ripples.map((at) => (
              <span
                key={at}
                className="api-ripple pointer-events-none absolute inset-0 rounded-xl border border-orange-400/70"
                onAnimationEnd={() => setRipples((value) => value.filter((item) => item !== at))}
              />
            ))}
          </div>

          {/* Animated packet flights only during active requests */}
          {flights.map((flight) => (
            <span
              key={flight.key}
              className="api-fly pointer-events-none absolute z-20 h-2 w-2 rounded-full"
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

          {/* Provider nodes */}
          {visibleNodes.map((node, index) => {
            const point = geometry.points[index];
            if (!point) return null;
            const vState = resolveVisualState(node);
            const style = STATUS_STYLE[vState];
            const isSelected = node.id === selectedNodeId;
            const isWeb = node.provider === 'chrome';
            const nodeCoolSec = cooldowns[node.id] ? Math.max(0, (cooldowns[node.id] - nowMs) / 1000) : 0;

            return (
              <button
                key={node.id}
                type="button"
                onClick={() => setSelectedNodeId(node.id)}
                className={`absolute rounded-xl border px-2.5 py-2 text-left transition ${style.border} ${
                  vState === 'busy' ? 'api-busy' : ''
                } ${isSelected ? 'z-20 ring-2 ring-orange-400/70' : 'z-10 hover:border-white/30'}`}
                style={{ left: point.x, top: point.y, width: geometry.nodeW, transform: 'translate(-50%,-50%)' }}
                title={node.last_error || displayTitle(node)}
              >
                <div className="flex items-center justify-between gap-1.5">
                  <div className="flex items-center gap-1.5">
                    <span className={`inline-flex shrink-0 items-center gap-0.5 rounded px-1 py-0.5 text-[9px] font-semibold uppercase tracking-wide ${
                      isWeb ? 'bg-orange-500/20 text-orange-200' : 'bg-sky-500/20 text-sky-200'
                    }`}>
                      {isWeb ? <Globe size={9} /> : <KeyRound size={9} />}
                      {isWeb ? 'Web' : 'API'}
                    </span>
                    <span className={`h-2 w-2 shrink-0 rounded-full ${style.dot}`} />
                  </div>
                  <span className="shrink-0 text-[10px] font-medium text-slate-300">{node.requests} req</span>
                </div>
                <p className="mt-1 truncate text-[11px] font-semibold leading-snug text-slate-100">
                  {displayTitle(node)}
                </p>
                <div className="mt-1 flex items-center justify-between gap-1.5 border-t border-white/10 pt-1 text-[10px] text-slate-400">
                  <span className="truncate">{shortSubtitle(node)}</span>
                  {isWeb && pool && (
                    <span className="shrink-0 text-slate-300">
                      {pool.configured_count}/{pool.max_pool_size}
                    </span>
                  )}
                  {nodeCoolSec > 0 && (
                    <span className="inline-flex shrink-0 items-center gap-0.5 text-amber-300">
                      <Timer size={9} /> {formatMmSs(nodeCoolSec)}
                    </span>
                  )}
                </div>
              </button>
            );
          })}

          {!visibleNodes.length && (
            <p className="absolute inset-0 flex items-center justify-center px-6 text-center text-xs text-slate-400">
              No providers match this tier filter.
            </p>
          )}
        </div>

        {/* Selected Node Inspector (clean 2-column horizontal panel) */}
        {selectedNode && (() => {
          const vState = resolveVisualState(selectedNode);
          const style = STATUS_STYLE[vState];
          const isWeb = selectedNode.provider === 'chrome';
          const nodeCoolSec = cooldowns[selectedNode.id]
            ? Math.max(0, (cooldowns[selectedNode.id] - nowMs) / 1000)
            : (selectedNode.quota_reset_in ?? 0);

          return (
            <div className="rounded-xl border border-white/10 bg-slate-900/75 p-3.5">
              <div className="flex items-start justify-between gap-3 border-b border-white/10 pb-2.5">
                <div className="flex min-w-0 flex-wrap items-center gap-2">
                  <span className={`inline-flex items-center gap-1 rounded px-1.5 py-0.5 text-[9px] font-semibold uppercase ${
                    isWeb ? 'bg-orange-500/20 text-orange-200' : 'bg-sky-500/20 text-sky-200'
                  }`}>
                    {isWeb ? <Globe size={10} /> : <KeyRound size={10} />}
                    {isWeb ? 'Web' : 'API'}
                  </span>
                  <span className={`inline-flex items-center gap-1 rounded-full border px-2 py-0.5 text-[10px] font-medium ${style.pill}`}>
                    <span className={`h-1.5 w-1.5 rounded-full ${style.dot}`} />
                    {style.label}
                  </span>
                  <p className="truncate text-xs font-semibold text-slate-100">{displayTitle(selectedNode)}</p>
                  <span className="truncate font-mono text-[11px] text-slate-400">
                    {selectedNode.model || selectedNode.provider}
                  </span>
                </div>
                <button
                  type="button"
                  onClick={() => setSelectedNodeId(null)}
                  className="shrink-0 rounded-md p-1 text-slate-400 transition hover:bg-white/5 hover:text-slate-200"
                  title="Close inspector"
                >
                  <X size={13} />
                </button>
              </div>

              <div className="mt-3 grid gap-3 lg:grid-cols-2">
                {/* Left: Metrics grid */}
                <div className="grid grid-cols-2 gap-2 text-[11px]">
                  <div className="rounded-lg border border-white/10 bg-slate-950/75 px-3 py-2">
                    <p className="text-[10px] text-slate-400">Requests</p>
                    <p className="mt-0.5 font-semibold text-slate-100">{selectedNode.requests} ({selectedNode.successes} ok)</p>
                  </div>
                  <div className="rounded-lg border border-white/10 bg-slate-950/75 px-3 py-2">
                    <p className="text-[10px] text-slate-400">Tokens</p>
                    <p className="mt-0.5 font-semibold text-slate-100">{formatTokens(selectedNode.tokens_total)}</p>
                  </div>
                  <div className="rounded-lg border border-white/10 bg-slate-950/75 px-3 py-2">
                    <p className="text-[10px] text-slate-400">Est. cost</p>
                    <p className="mt-0.5 font-semibold text-slate-100">{formatCost(selectedNode.cost_estimate ?? 0)}</p>
                  </div>
                  <div className="rounded-lg border border-white/10 bg-slate-950/75 px-3 py-2">
                    <p className="text-[10px] text-slate-400">Cooldown / Reset</p>
                    <p className="mt-0.5 inline-flex items-center gap-1 font-semibold text-slate-100">
                      <Timer size={11} className="text-amber-300" />
                      {nodeCoolSec > 0 ? formatMmSs(nodeCoolSec) : 'ready'}
                    </p>
                  </div>
                </div>

                {/* Right: Gemini Web pool or API details */}
                {isWeb ? (
                  <div className="flex flex-col rounded-lg border border-white/10 bg-slate-950/75 p-2.5">
                    <div className="flex flex-wrap items-center justify-between gap-1">
                      <p className="text-[11px] font-semibold text-slate-200">
                        Gemini Web Pool ({pool?.configured_count ?? 0}/{pool?.max_pool_size ?? 9})
                      </p>
                      <button
                        type="button"
                        onClick={() => void loadPool()}
                        className="text-[10px] text-slate-400 hover:text-orange-300"
                      >
                        Refresh
                      </button>
                    </div>
                    <p className="mt-0.5 text-[10px] text-slate-400">
                      {livePoolCounts.ready} ready · {livePoolCounts.busy} busy · {livePoolCounts.cooldown} cooldown · {livePoolCounts.banned} banned · window {pool?.rate_window_min ?? 30}m
                    </p>
                    <div className="mt-2 max-h-[120px] space-y-1.5 overflow-y-auto pr-0.5">
                      {(!pool || pool.accounts.length === 0) && (
                        <p className="text-[11px] text-slate-400">
                          No Chrome profiles configured in pool yet. Select a profile in Chrome Profiles.
                        </p>
                      )}
                      {pool?.accounts.map((acct) => {
                        const rem = acct.cooldown_until > 0 ? Math.max(0, acct.cooldown_until - nowMs / 1000) : 0;
                        const isActive = acct.profile_id === activeAccountId || acct.state === 'busy';
                        const acctState: NodeVisualState = isActive ? 'busy'
                          : (acct.banned || acct.state === 'banned') && rem > 0 ? 'banned'
                            : acct.state === 'cooldown' && rem > 0 ? 'cooldown'
                              : 'ready';
                        const aStyle = STATUS_STYLE[acctState];
                        return (
                          <div
                            key={acct.profile_id}
                            className={`rounded-lg border px-2.5 py-1.5 text-[10px] transition ${
                              isActive ? 'border-sky-400/70 bg-sky-500/15 api-busy' : 'border-white/10 bg-slate-900/75'
                            }`}
                          >
                            <div className="flex items-center justify-between gap-2">
                              <p className="min-w-0 truncate font-medium text-slate-100">
                                {acct.label}{acct.email ? ` · ${acct.email}` : ''}
                              </p>
                              <span className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-medium ${aStyle.pill}`}>
                                <span className={`h-1.5 w-1.5 rounded-full ${aStyle.dot}`} />
                                {acctState}
                              </span>
                            </div>
                            <div className="mt-1 flex flex-wrap items-center justify-between gap-2 text-slate-400">
                              <span>Turns: {acct.turns_in_window}/{acct.max_turns}</span>
                              <span>{rem > 0 ? `CD ${formatMmSs(rem)}` : 'CD —'}</span>
                              <span>{formatRelative(acct.last_used, nowMs)}</span>
                            </div>
                            {acct.fail_reason && rem > 0 && (
                              <p className="mt-0.5 text-[9px] text-amber-300">reason: {acct.fail_reason}</p>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </div>
                ) : (
                  <div className="flex flex-col justify-center space-y-1.5 rounded-lg border border-white/10 bg-slate-950/75 px-3 py-2.5 text-[11px] text-slate-300">
                    <p>Provider: <span className="font-medium text-slate-100">{selectedNode.provider}</span></p>
                    <p>Key: <span className="font-mono text-slate-100">{selectedNode.key_hint || 'Not configured'}</span></p>
                    <p>Last latency: <span className="text-slate-100">{selectedNode.last_latency_ms ? `${selectedNode.last_latency_ms} ms` : '—'}</span></p>
                    {selectedNode.last_error && (
                      <p className="rounded-md border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">
                        {selectedNode.last_error}
                      </p>
                    )}
                  </div>
                )}
              </div>
            </div>
          );
        })()}
      </div>

      {/* Event log: expands automatically once the first event arrives */}
      <div className="rounded-xl border border-white/10 bg-slate-950/75">
        <div className="flex items-center justify-between border-b border-white/10 px-3 py-2">
          <div className="flex items-center gap-2">
            <span className="flex h-5 w-5 items-center justify-center rounded-md bg-slate-800 text-slate-300">
              <Activity size={10} />
            </span>
            <p className="text-[11px] font-medium text-slate-200">Event log</p>
          </div>
          <div className="flex items-center gap-2">
            <p className="text-[10px] text-slate-400">{log.length} / 50</p>
            <button
              type="button"
              onClick={exportLog}
              disabled={!log.length}
              title="Export request log as JSON"
              className="inline-flex items-center gap-1 rounded-md px-1.5 py-1 text-[10px] text-slate-300 transition hover:bg-white/5 hover:text-orange-300 disabled:opacity-40"
            >
              <Download size={10} /> Export
            </button>
          </div>
        </div>
        <div
          className={`overflow-x-auto overflow-y-auto px-3 py-1.5 font-mono text-[10px] leading-5 transition-all ${
            log.length ? 'max-h-72 min-h-[120px]' : 'max-h-12'
          }`}
        >
          {!log.length && <p className="py-1 text-slate-400">Waiting for API activity…</p>}
          {log.map((row, index) => {
            const node = nodes.find((item) => item.id === row.node_id);
            const label = node ? displayTitle(node) : row.node_id;
            const tone = row.status === 'success' ? 'text-emerald-300'
              : row.status === 'routed' ? 'text-sky-300'
                : row.status === 'retry' || row.status === 'failover' ? 'text-amber-300'
                  : 'text-rose-300';
            return (
              <div key={`${row.at}-${index}`} className="flex items-center gap-3 whitespace-nowrap">
                <span className="w-20 shrink-0 text-slate-400">{new Date(row.at).toLocaleTimeString()}</span>
                <span className="w-44 shrink-0 truncate text-slate-200">{label}</span>
                <span className="w-32 shrink-0 truncate text-slate-400">{row.model || '—'}</span>
                <span className="w-12 shrink-0 text-slate-300">{row.lines ? `${row.lines} ln` : ''}</span>
                <span className="w-16 shrink-0 text-slate-300">{row.latency_ms ? `${row.latency_ms} ms` : '—'}</span>
                <span className="w-16 shrink-0 text-slate-300">{row.tokens ? `${formatTokens(row.tokens)} tok` : ''}</span>
                <span className={`shrink-0 ${tone}`}>
                  {row.status}{row.http_status ? ` ${row.http_status}` : ''}
                  {row.error_short ? ` · ${row.error_short}` : ''}
                </span>
              </div>
            );
          })}
        </div>
      </div>

      <p className="flex items-center gap-1.5 text-[10px] text-slate-400">
        {hasBanned ? <AlertTriangle size={11} className="text-rose-400" />
          : coolingCount ? <CircleSlash size={11} className="text-amber-400" />
            : <CheckCircle2 size={11} className="text-emerald-400" />}
        Estimates and reset windows are local rolling counters — never provider billing. No credentials are displayed.
      </p>
    </div>
  );
}
