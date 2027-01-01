export type ProjectMode = 'EDIT' | 'DUB';
export type ProjectStatus = 'Ready' | 'Processing' | 'Queued' | 'Exporting';
export type ProviderMode = 'LOCAL AI' | 'FREE ONLINE' | 'PAID API' | 'CUSTOM API';

export interface ProviderStatus {
  id: string;
  name: string;
  mode: ProviderMode;
  connected: boolean;
  primary: boolean;
  fallback: boolean;
}

export interface EdgeWarpEgressStatus {
  label: string;
  proxy: string;
  is_direct?: boolean;
  state?: 'ready' | 'cooldown';
  in_flight?: number;
  cooldown_remaining_s?: number;
  consecutive_failures?: number;
  total_success?: number;
  total_failures?: number;
  last_error?: string;
  proxy_open?: boolean | null;
  ok?: boolean;
  warp?: string | null;
  warp_on?: boolean;
  loc?: string | null;
  colo?: string | null;
  ip?: string | null;
  error?: string | null;
}

export interface EdgeWarpPoolStatus {
  summary?: {
    ready?: number;
    cooldown?: number;
    total?: number;
    in_flight?: number;
    total_success?: number;
    total_failures?: number;
  };
  per_egress_concurrency?: number;
  rotation_count?: number;
  egresses?: EdgeWarpEgressStatus[];
}

export interface EdgeWarpWorkerInfo {
  worker_id: string;
  country: string;
  ip: string;
  colo: string;
  served: number;
  avg_ms: number;
  in_flight: number;
  connected_at: number;
}

export interface EdgeWarpBridgeStatus {
  running: boolean;
  host: string;
  port: number;
  url: string;
  worker_count: number;
  workers: EdgeWarpWorkerInfo[];
  extension_dir: string;
  extension_webstore_url: string;
  error: string | null;
}

export interface EdgeWarpStatus {
  ok: boolean;
  engine?: string;
  mode?: 'proxy' | 'direct' | 'bridge';
  proxy?: string | null;
  proxy_open?: boolean | null;
  warp?: string | null;
  warp_on?: boolean;
  loc?: string | null;
  colo?: string | null;
  ip?: string | null;
  error?: string | null;
  exit_code?: number;
  edge_tts_version?: string;
  aiohttp_socks_version?: string;
  pool?: EdgeWarpPoolStatus;
  bridge?: EdgeWarpBridgeStatus;
}

export interface EdgeWarpConfigView {
  config_path: string;
  proxies: string[];
  saved_proxies: string[];
  resolved: Array<{
    label: string;
    proxy: string | null;
    is_bridge: boolean;
    is_direct: boolean;
  }>;
  per_egress_concurrency: number;
  env_override: string | null;
  bridge_port: number;
  saved?: boolean;
  notice?: string;
}

export interface EdgeWarpScanEntry {
  host: string;
  port: number;
  label: string;
  open: boolean;
  protocol: string | null;
  url: string | null;
  latency_ms: number | null;
  detail: string;
  bridge?: boolean;
}

export interface EdgeWarpSystemProxy {
  enabled: boolean;
  raw: string;
  proxy_url: string | null;
  proxies: string[];
  bypass: string;
}

export interface EdgeWarpScanResult {
  proxies: EdgeWarpScanEntry[];
  system_proxy: EdgeWarpSystemProxy;
  urban_vpn: { installed: boolean; path: string | null; running: boolean };
  bridge: EdgeWarpBridgeStatus;
}

export interface EdgeWarpImportedProxy {
  url: string;
  label: string;
  source: string;
}

export interface EdgeWarpImportResult {
  proxies: EdgeWarpImportedProxy[];
  system_proxy: EdgeWarpSystemProxy;
  urban_vpn: { installed: boolean; path: string | null; running: boolean };
  bridge: EdgeWarpBridgeStatus;
}

export interface EdgeWarpBenchmarkEntry {
  url: string;
  ok: boolean;
  status: number | null;
  latency_ms: number | null;
  error: string;
}

export interface CustomApiConfig {
  base_url: string;
  /** The full chain as typed, e.g. "model-a, model-b". */
  model: string;
  /** The chain in fallback order. */
  models: string[];
  /** First model in the chain, used for labels. */
  primary: string;
  configured: boolean;
  has_key: boolean;
}

export interface TimelineSegment {
  id: string;
  speaker: string;
  start: number;
  end: number;
  text: string;
  translation: string;
  voice: string;
  color: string;
  /** Backend file path of the synthesized dub audio (dub segments only). */
  path?: string;
  /** Speaker gender chosen for this line's voice in the Dubbing Track editor. */
  gender?: 'Male' | 'Female';
  /** Where the gender came from; "default" means it was never detected. */
  gender_source?: string;
  /** Set by manual Web Gemini apply when a Khmer line contains Thai/CJK characters. */
  leak_warning?: boolean;
  /** Generated clip length compared with its time slot (set after audio generation). */
  fit?: { clip_seconds: number | null; slot_seconds: number; overrun_seconds: number; fits: boolean };
}

export interface WorkflowStep {
  id: string;
  label: string;
  detail: string;
  status: 'Completed' | 'Active' | 'Queued' | 'Failed' | 'Skipped';
  progress: number;
  /** Dub only, while the step runs: lines with audio so far and lines in the run. */
  segmentsCompleted?: number;
  segmentsTotal?: number;
  /** Of the finished lines, how many came from saved audio instead of a new request. */
  segmentsCached?: number;
  /** True while the voice service has asked the dub to wait. It clears by itself. */
  rateLimited?: boolean;
}

/** One progress frame the backend sends on `/ws` while a workflow runs. */
export interface WorkflowProgressMessage {
  project_id: string;
  stage: string;
  progress: number;
  message: string;
  engine?: string | null;
  /** Live-API frames ride the same socket; they are not workflow progress. */
  type?: string;
  /** Line counts of a running dub; only sent with a dub's frames. */
  completed_segments?: number;
  total_segments?: number;
  cached_segments?: number;
  /** True while the dub is backing off after the voice service refused a request. */
  rate_limited?: boolean;
}

export interface MediaAsset {
  id: string;
  name: string;
  type: 'Video' | 'Audio' | 'Subtitle';
  duration: string;
  size: string;
  resolution: string;
  badge: string;
}

export interface VocalEvent {
  id: string;
  start: number;
  end: number;
  type: string;
  action: 'keep' | 'remove';
  confidence: number;
  reason: string;
  text: string;
}

export interface ProjectSummary {
  id: string;
  name: string;
  mode: ProjectMode;
  duration: string;
  status: ProjectStatus;
  progress: number;
  hasMedia: boolean;
  mediaName: string | null;
  mediaResolution: string | null;
  mediaSize: number | null;
}

export type ModelStatus = 'not_installed' | 'downloading' | 'validating' | 'installed' | 'loaded' | 'error';

export interface WhisperModelInfo {
  id: string;
  name: string;
  repo: string;
  installed: boolean;
  loaded: boolean;
  selected: boolean;
  status: ModelStatus;
  progress: number;
  downloaded_mb: number;
  total_mb: number;
  size_mb: number | null;
  path: string | null;
  error: string | null;
  // Set only by the VoxCPM2 status: why the model is not usable (missing or incomplete files).
  verify_error?: string | null;
  // Set only by the Qwen status: which llama.cpp backend will actually run.
  backend?: 'cpu' | 'cuda' | 'none' | 'unknown';
  backend_label?: string;
  backend_reason?: string | null;
  cuda_backend_installed?: boolean;
  runtime_problem?: string | null;
  // Set only by the VoxCPM2 ONNX status: active device and hardware note.
  hardware?: {
    device: string;
    gpu?: string | null;
    vram_gb?: number | null;
    note?: string | null;
  };
}

export interface HardwareInfo {
  cpu: string;
  cpu_cores: number;
  ram_gb: number;
  cuda_available: boolean;
  gpu: string | null;
  vram_gb: number | null;
  device: string;
  compute: string;
  resolved_device: string;
  resolved_compute: string;
}

export interface BgmSplitterInfo {
  id: string;
  name: string;
  selected_engine: 'auto' | 'studio' | 'light' | 'demucs';
  studio_available: boolean;
  light_available: boolean;
  installed: boolean;
  gpu_providers: string[];
  active_label: string;
  size_mb: number | null;
  sources: string[];
  can_import_to_store: boolean;
  models: Record<string, {
    filename: string;
    available: boolean;
    source: string | null;
    size_mb: number;
  }>;
}

export interface VoiceprintInfo {
  id: string;
  name: string;
  selected_engine: 'auto' | 'campplus' | 'resemblyzer';
  active_engine: 'campplus' | 'resemblyzer';
  installed: boolean;
  size_mb: number | null;
  source: string | null;
  can_import_to_store: boolean;
}

export interface LocalGatewayInfo {
  id: '9router' | 'gemini_web2api';
  name: string;
  port: number;
  endpoint: string;
  dashboard_url: string;
  asr_model: string;
  translate_model: string;
  has_api_key: boolean;
  description: string;
  running: boolean;
  installed: boolean;
  managed_pid: number | null;
  models: string[];
  audio_models: string[];
  source?: string | null;
  total_models?: number;
  version?: string | null;
  ready?: boolean;
  active_requests?: number;
  accounts_total?: number;
  accounts_available?: number;
  active_providers?: string[];
  needs_login?: boolean;
}

export interface CudaPackInfo {
  id: string;
  name: string;
  installed: boolean;
  status: 'unavailable' | 'available' | 'downloading' | 'installed' | 'error';
  progress: number;
  downloaded_mb: number;
  total_mb: number;
  error: string | null;
  size_mb: number | null;
  gpu: { name: string; vram_gb: number } | null;
}

export interface ModelStorageInfo {
  root: string;
  free_gb: number;
  total_gb: number;
  installed_mb: number;
  models: Record<string, number>;
}

export interface OverlapProposal {
  segment_id: string;
  type: 'speed_adjust' | 'silence_absorb' | 'needs_retranslation';
  old_start: number;
  old_end: number;
  old_speed?: number;
  new_start?: number;
  new_end?: number;
  new_speed?: number;
  new_audio_path?: string | null;
  actual_duration?: number;
  slot_duration?: number;
  needs_retranslation?: boolean;
  target_char_count?: number;
  description: string;
}

export interface FixOverlapsResponse {
  overlaps_found: number;
  proposals: OverlapProposal[];
}

/** One quality problem found before export. */
export interface QualityProblem {
  id: string;
  start: number;
  text: string;
  slot?: number;
  clip?: number;
  overrun?: number;
  chars?: number;
  per_second?: number;
  scripts?: string[];
  message?: string;
}

/** `GET /api/projects/{id}/quality`. */
export interface QualityReport {
  summary: {
    segments: number;
    translated: number;
    with_audio: number;
    missing_translation: number;
    missing_audio: number;
    overruns: number;
    long_lines: number;
    overlaps: number;
    script_issues?: number;
  };
  problems: {
    missing_translation: QualityProblem[];
    missing_audio: QualityProblem[];
    overruns: QualityProblem[];
    long_lines: QualityProblem[];
    overlaps: QualityProblem[];
    script_issues?: QualityProblem[];
  };
}

/** What the translation memory holds (the panel shows it, and can clear it). */
export interface TranslationCacheStats {
  entries: number;
  hits: number;
  newest_at: number | null;
  enabled?: boolean;
}

/** Safe metadata for one stored API key (never exposes the raw secret). */
export interface ProviderKeyInfo {
  id: string;
  hint: string;
  active?: boolean;
  cooling_down?: boolean;
  cooldown_seconds?: number;
}

/** One provider's credential state, as the translation-engine picker and API modal need it. */
export interface ProviderKeyStatus {
  has_key: boolean;
  key_count?: number;
  keys?: ProviderKeyInfo[];
}

/**
 * One Chrome profile on this PC, exactly as `/api/chrome/profiles` reports it.
 *
 * `emails` comes from Chrome's own metadata (Local State + Preferences); the
 * panel masks it before rendering. Nothing here is a secret.
 */
export interface ChromeProfile {
  id: string;
  root_path: string;
  /** 'stable' | 'beta' | 'canary' | 'custom' */
  root_channel: string;
  profile_folder: string;
  display_name: string;
  emails: string[];
  path: string;
  has_google_account: boolean;
  is_locked: boolean;
  /** 'in_use' when Chrome has this profile open; 'chrome_running' when that cannot be told. */
  locked_reason: '' | 'in_use' | 'chrome_running';
  is_last_used: boolean;
  /** True once the tool's own profile exists for this Chrome profile. */
  session_ready?: boolean;
  /** True while the tool's own Chrome window holds this profile open. */
  tool_window_open?: boolean;
  warnings: string[];
}

export type ChromeProfileStatus = 'ready' | 'login_required' | 'locked' | 'error';

/** One `/api/chrome/profiles/validate` answer. */
export interface ChromeProfileValidation {
  success: boolean;
  profile_id: string;
  status: ChromeProfileStatus | 'manual_login';
  message: string;
  url?: string;
  /** 'working_copy' when Chrome's remote-debugging restriction forced a private copy. */
  via?: 'session_profile' | 'direct';
}

export interface ChromeProfilesSnapshot {
  profiles: ChromeProfile[];
  selected: ChromeProfile | null;
  selected_profile_id: string;
  selected_missing: boolean;
  last_selected_profile_folder: string;
  last_selected_root_path: string;
  headless: boolean;
  /** Keep one visible Chrome window and drive a tab in it. */
  shared_window: boolean;
  /** Google account recorded in the tool's own copy of the selected profile. */
  session_account: string;
  roots: string[];
  chrome_path: string;
  playwright_ready: boolean;
  chrome_running: boolean;
  errors: string[];
}

export interface StorageCleanupCategory {
  id: string;
  label: string;
  description: string;
  size_bytes: number;
  size_mb: number;
  file_count: number;
  default_selected: boolean;
}

export interface StorageCleanupSummary {
  categories: StorageCleanupCategory[];
  total_bytes: number;
  total_mb: number;
  total_files: number;
}

export interface StorageCleanupResult {
  status: string;
  cleaned_categories: string[];
  freed_bytes: number;
  freed_mb: number;
  removed_files: number;
  skipped_files: number;
  summary: StorageCleanupSummary;
}
