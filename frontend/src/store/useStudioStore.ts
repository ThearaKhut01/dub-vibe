import { create } from 'zustand';
import { designPayload, useDesignStore } from './useDesignStore';
import type {
  BgmSplitterInfo,
  ChromeProfileValidation,
  ChromeProfilesSnapshot,
  CudaPackInfo,
  CustomApiConfig,
  EdgeWarpStatus,
  HardwareInfo,
  LocalGatewayInfo,
  MediaAsset,
  ModelStorageInfo,
  ProjectSummary,
  ProviderKeyStatus,
  ProviderStatus,
  TimelineSegment,
  TranslationCacheStats,
  VocalEvent,
  VoiceprintInfo,
  WhisperModelInfo,
  WorkflowProgressMessage,
  WorkflowStep,
} from '../types';

export interface LocalPickedVideo {
  path: string;
  name: string;
  relative_path: string;
  size: number;
}

interface LogEntry {
  id: number;
  time: string;
  message: string;
  level: 'info' | 'success' | 'error';
}

interface StudioState {
  project: ProjectSummary;
  projectList: ProjectSummary[];
  providers: ProviderStatus[];
  /** Live Cloudflare WARP / local-proxy status for the Edge TTS (WARP) engine. */
  edgeWarpStatus: EdgeWarpStatus | null;
  edgeWarpStatusLoading: boolean;
  refreshEdgeWarpStatus: () => Promise<EdgeWarpStatus | null>;
  transcript: TimelineSegment[];
  dubAudioSegments: TimelineSegment[];
  videoChunks: Array<{ index: number; start: number; duration: number }>;
  chunkSeconds: number | null;
  dubbedVideoReady: boolean;
  mediaVersion: number;
  exportVersion: number;
  exportedParts: Array<{ index: number; name: string }>;
  defaultExportFolder: string | null;
  exportFolder: string | null;
  separated: boolean;
  /** Detected non-speech vocalizations (screams, laughs, cries, gasps...). */
  vocalEvents: VocalEvent[];
  refreshVocalEvents: () => Promise<VocalEvent[]>;
  setVocalEventAction: (eventId: string, action: 'keep' | 'remove') => Promise<void>;
  processingLog: LogEntry[];
  models: WhisperModelInfo[];
  sensevoiceModel: WhisperModelInfo | null;
  hardware: HardwareInfo | null;
  modelStorage: ModelStorageInfo | null;
  qwenModel: WhisperModelInfo | null;
  nllbModel: WhisperModelInfo | null;
  activeTranslateEngine: string | null;
  activeSeparateEngine: string | null;
  demucsModel: WhisperModelInfo | null;
  splitterModel: BgmSplitterInfo | null;
  voiceprintModel: VoiceprintInfo | null;
  gateways: Record<'9router' | 'gemini_web2api', LocalGatewayInfo> | null;
  voxcpmModel: WhisperModelInfo | null;
  voxcpmOnnxModel: WhisperModelInfo | null;
  genderModel: WhisperModelInfo | null;
  genderXlsr53Model: WhisperModelInfo | null;
  vocalEventsModel: WhisperModelInfo | null;
  cudaPack: CudaPackInfo | null;
  /** True when the last Auto-Fix Overlaps run can still be undone (backup on disk). */
  canUndoOverlaps: boolean;
  setCanUndoOverlaps: (value: boolean) => void;
  /**
   * Bumped whenever the dub-audio files behind `/dub-audio/{index}` change, so the
   * preview discards audio elements holding the previous clip.
   */
  dubAudioVersion: number;
  providerKeys: Record<'gemini' | 'openai' | 'codecraft' | 'custom' | 'gemini_web' | 'web_gemini', ProviderKeyStatus>;
  customApi: CustomApiConfig | null;
  /** Chrome profiles detected on this PC (null until the panel first asks). */
  chromeProfiles: ChromeProfilesSnapshot | null;
  refreshChromeProfiles: () => Promise<void>;
  selectChromeProfile: (profileId: string) => Promise<void>;
  validateChromeProfile: (profileId: string) => Promise<ChromeProfileValidation>;
  openChromeProfileManually: (profileId: string) => Promise<ChromeProfileValidation>;
  chooseChromeAccount: (profileId: string) => Promise<ChromeProfileValidation>;
  setChromeSharedWindow: (enabled: boolean) => Promise<void>;
  loadChromeChats: (limit?: number) => Promise<string[]>;
  translationCache: TranslationCacheStats | null;
  refreshTranslationCache: () => Promise<void>;
  clearTranslationCache: () => Promise<number>;
  voiceCapabilities: Record<string, { voices: Array<{ id: string; style: string }>; emotions: string[]; style_control: boolean; khmer_supported: boolean; languages: string[]; default_model: string; label: string; installed?: boolean; voices_by_language?: Record<string, Array<{ id: string; label: string; voice: string; gender: string }>> }> & { emotions?: string[] };
  characters: { speakers: string[]; characters: Record<string, Record<string, unknown>> };
  workflowSteps: WorkflowStep[];
  mediaLibrary: MediaAsset[];
  activeTool: string;
  mode: 'EDIT' | 'DUB';
  setMode: (mode: 'EDIT' | 'DUB') => void;
  setActiveTool: (tool: string) => void;
  setProjectName: (name: string) => void;
  appendLog: (message: string, level?: LogEntry['level']) => void;
  clearLog: () => void;
  runSeparate: (projectId?: string) => Promise<{ message?: string }>;
  refreshModels: () => Promise<void>;
  downloadModel: (modelId: string) => Promise<void>;
  deleteModel: (modelId: string) => Promise<void>;
  loadModel: (modelId: string) => Promise<void>;
  unloadModel: (modelId: string) => Promise<void>;
  selectModel: (modelId: string) => Promise<void>;
  setSttEngine: (engine: 'faster-whisper' | 'sensevoice' | '9router' | 'gemini_web2api') => Promise<void>;
  downloadSenseVoice: () => Promise<void>;
  deleteSenseVoice: () => Promise<void>;
  loadSenseVoice: () => Promise<void>;
  unloadSenseVoice: () => Promise<void>;
  setDevice: (device: 'auto' | 'cuda' | 'cpu') => Promise<void>;
  cancelTranscription: () => Promise<void>;
  cancelDubbing: () => Promise<void>;
  downloadQwen: () => Promise<void>;
  deleteQwen: () => Promise<void>;
  downloadNllb: () => Promise<void>;
  deleteNllb: () => Promise<void>;
  downloadDemucs: () => Promise<void>;
  deleteDemucs: () => Promise<void>;
  downloadVoxcpm: () => Promise<void>;
  deleteVoxcpm: () => Promise<void>;
  downloadVoxcpmOnnx: () => Promise<void>;
  deleteVoxcpmOnnx: () => Promise<void>;
  downloadGender: () => Promise<void>;
  deleteGender: () => Promise<void>;
  downloadGenderXlsr53: () => Promise<void>;
  deleteGenderXlsr53: () => Promise<void>;
  selectGenderModel: (model: 'ecapa' | 'wav2vec2-xlsr-53') => Promise<void>;
  selectSplitterEngine: (engine: 'auto' | 'studio' | 'light' | 'demucs') => Promise<void>;
  importSplitterModels: () => Promise<void>;
  selectVoiceprintEngine: (engine: 'auto' | 'campplus' | 'resemblyzer') => Promise<void>;
  importVoiceprintModel: () => Promise<void>;
  startGateway: (id: '9router' | 'gemini_web2api') => Promise<void>;
  stopGateway: (id: '9router' | 'gemini_web2api') => Promise<void>;
  saveGatewayConfig: (
    id: '9router' | 'gemini_web2api',
    patch: { endpoint?: string; api_key?: string; asr_model?: string; translate_model?: string },
  ) => Promise<void>;
  testGateway: (id: '9router' | 'gemini_web2api') => Promise<{ ok: boolean; latency_ms?: number; reply?: string }>;
  downloadVocalEvents: () => Promise<void>;
  deleteVocalEvents: () => Promise<void>;
  downloadCudaPack: () => Promise<void>;
  deleteCudaPack: () => Promise<void>;
  detectSpeakers: () => Promise<{ speakers: string[]; message: string }>;
  cutRange: (start: number, end: number, mode: 'remove' | 'keep') => Promise<{ message: string }>;
  patchSegmentLocal: (segmentId: string, patch: { text?: string; translation?: string; start?: number; end?: number; gender?: 'Male' | 'Female'; leak_warning?: boolean }) => void;
  updateSegment: (
    projectId: string,
    segmentId: string,
    patch: { text?: string; translation?: string; start?: number; end?: number; gender?: 'Male' | 'Female'; leak_warning?: boolean },
    rollbackPrevious?: { text?: string; translation?: string; start?: number; end?: number; gender?: 'Male' | 'Female'; leak_warning?: boolean },
  ) => Promise<void>;
  splitSegment: (projectId: string, segmentId: string, at: number) => Promise<void>;
  mergeSegmentWithNext: (projectId: string, segmentId: string) => Promise<void>;
  /**
   * Rejoin the sentences Whisper split across segments ("…giving him an" +
   * "ominous aura."), so each sentence is one block, translated and dubbed once.
   * Returns how many segments were absorbed.
   */
  mergeSplitSentences: (projectId: string) => Promise<number>;
  deleteSegment: (projectId: string, segmentId: string) => Promise<void>;
  createSegment: (projectId: string, timing: { start: number; end: number }) => Promise<void>;
  refreshVoiceConfig: () => Promise<void>;
  setProviderKey: (provider: string, key: string) => Promise<void>;
  removeProviderKey: (provider: string, keyId?: string) => Promise<void>;
  setCustomApi: (config: { base_url: string; model: string }) => Promise<void>;
  testProvider: (provider: string, keyId?: string) => Promise<{ models: string[]; translationModels: string[]; model?: string | null; sample?: string | null; tested?: number; working?: number; failed?: Array<{ hint: string; error: string }> }>;
  previewLine: (payload: { text: string; provider: string; voice?: string; model?: string; emotion: string; intensity: number; speed?: number; language: string }) => Promise<string>;
  refreshCharacters: () => Promise<void>;
  saveCharacters: (characters: Record<string, Record<string, unknown>>) => Promise<void>;
  hydrateStudio: () => Promise<void>;
  refreshProjects: () => Promise<void>;
  switchProject: (projectId: string) => Promise<void>;
  deleteProject: (projectId: string) => Promise<void>;
  clearAllProjects: () => Promise<void>;
  createProject: (name: string, mode: 'EDIT' | 'DUB', targetLanguage?: string) => Promise<ProjectSummary>;
  uploadMedia: (projectId: string, file: File, onProgress?: (percent: number, detail: string) => void) => Promise<void>;
  importLocalMedia: (projectId: string, localPath: string, fileName?: string) => Promise<void>;
  mergeMedia: (projectId: string, files: File[], onProgress?: (percent: number, detail: string) => void) => Promise<{ mergedCount: number; method: string; duration: string; resolution: string }>;
  mergeLocalMedia: (projectId: string, localPaths: string[]) => Promise<{ mergedCount: number; method: string; duration: string; resolution: string }>;
  pickLocalVideos: (multiple?: boolean) => Promise<{ cancelled: boolean; files: LocalPickedVideo[] }>;
  pickLocalFolder: () => Promise<{ cancelled: boolean; folder_name: string | null; folder_path: string | null; files: LocalPickedVideo[] }>;
  runChunk: (chunkSeconds: number | null) => Promise<{ message?: string } | undefined>;
  runWorkflowStep: (workflow: 'transcribe' | 'translate' | 'tts', projectId?: string, options?: { targetLanguage?: string; voice?: string; sttProvider?: string; transcribeLanguage?: string; beamSize?: number; ttsProvider?: string; ttsModel?: string; emotion?: string; intensity?: number; speed?: number; acting?: boolean; openaiActing?: boolean; openaiReview?: boolean; translationProvider?: string; retranslate?: boolean }) => Promise<{ cancelled: boolean; kept: number }>;
  runExport: (options: {
    projectId?: string;
    outputName?: string | null;
    includeSubtitles: boolean;
    burnSubtitles: boolean;
    preserveOriginalAudio: boolean;
    originalAudioVolume: number;
    dubVoiceVolume?: number;
    ttsProvider?: string;
    exportMode: 'single' | 'parts' | 'both';
    exportFolder: string | null;
    deliverToFolder: boolean;
    autoDuck: boolean;
    duckMode?: 'envelope' | 'sidechain';
    audioLimiter?: boolean;
    keepMusic: boolean;
    keepSfx: boolean;
    keepNonverbal: boolean;
    nonverbalVolume: number;
    platformStyle: 'original' | 'vertical' | 'standard' | 'square';
  }) => Promise<{ vtt: string | null; videoUrl: string | null; parts: Array<{ index: number; name: string }>; folder: string | null; files: string[] }>;
  clearProject: () => void;
  updateDubAudioSegments: (segments: TimelineSegment[]) => void;
  generateSegmentAudio: (projectId: string, segmentId: string, options: { gender: 'Male' | 'Female' | 'auto'; provider: string; targetLanguage: string; speed?: number }) => Promise<{ gender: 'Male' | 'Female' }>;
  detectSegmentGenders: (projectId: string) => Promise<{ detected: Record<string, string>; unsureLines: number[]; message: string }>;
}

interface BackendProject {
  id: string;
  name: string;
  mode: string;
  status: string;
  progress: number;
  duration: string;
  has_media: boolean;
  media_name?: string | null;
  media_resolution?: string | null;
  media_size?: number | null;
}

interface WorkspacePayload {
  project: BackendProject;
  segments: Array<Record<string, any>>;
  audio_segments: Array<Record<string, any>>;
  chunks?: Array<Record<string, any>>;
  chunk_seconds?: number | null;
  parts_count?: number;
  export_folder?: string | null;
  separated?: boolean;
  vocal_events?: VocalEvent[];
  can_undo_overlaps?: boolean;
  workflow: { imported: boolean; chunked?: boolean; transcribed: boolean; translated: boolean; dubbed: boolean; subtitles_exported: boolean; video_ready?: boolean };
}

const initialProject: ProjectSummary = {
  id: '',
  name: 'Untitled project',
  mode: 'DUB',
  duration: '00:00:00',
  status: 'Ready',
  progress: 0,
  hasMedia: false,
  mediaName: null,
  mediaResolution: null,
  mediaSize: null,
};

const initialProviders: ProviderStatus[] = [
  { id: 'whisper', name: 'Faster-Whisper', mode: 'LOCAL AI', connected: false, primary: true, fallback: false },
  { id: 'google_translate', name: 'Google Translate', mode: 'FREE ONLINE', connected: false, primary: false, fallback: true },
  { id: 'edge_tts', name: 'Edge TTS', mode: 'FREE ONLINE', connected: false, primary: false, fallback: true },
];

const initialSegments: TimelineSegment[] = [];

const initialWorkflowSteps: WorkflowStep[] = [
  { id: 'import', label: 'Import video', detail: 'Choose a video to begin', status: 'Queued', progress: 0 },
  { id: 'chunk', label: 'Chunk video', detail: 'Optional: split long videos into parts', status: 'Queued', progress: 0 },
  { id: 'separate', label: 'Audio separation', detail: 'Runs automatically before Transcribe (Demucs)', status: 'Queued', progress: 0 },
  { id: 'transcribe', label: 'Transcribe', detail: 'Waiting for a video', status: 'Queued', progress: 0 },
  { id: 'translate', label: 'Translate', detail: 'Waiting for transcript', status: 'Queued', progress: 0 },
  { id: 'voice', label: 'Generate dubbed voice', detail: 'Waiting for translation', status: 'Queued', progress: 0 },
  { id: 'subtitle', label: 'Subtitle sync', detail: 'Waiting for transcript', status: 'Queued', progress: 0 },
];

const initialMedia: MediaAsset[] = [];
const initialProjectList: ProjectSummary[] = [];
const apiBase = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
let refreshModelsInFlight: Promise<void> | null = null;

/** Most calls answer at once; past this the service is treated as not answering. */
const REQUEST_TIMEOUT_MS = 30_000;
/** Calls that legitimately take minutes: a provider test, a voice preview, opening Chrome. */
const SLOW_REQUEST_TIMEOUT_MS = 180_000;

/**
 * `fetch` that gives up after `timeoutMs`. A job that runs for as long as it takes
 * (a dub, an export, an upload) passes 0 and waits, exactly as before.
 */
export const fetchWithTimeout = async (input: RequestInfo | URL, init?: RequestInit, timeoutMs: number = REQUEST_TIMEOUT_MS): Promise<Response> => {
  if (!timeoutMs) return fetch(input, init);
  const controller = new AbortController();
  const timer = window.setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(input, { ...init, signal: controller.signal });
  } catch (error) {
    if (error instanceof Error && error.name === 'AbortError') {
      throw new Error('The local processing service did not answer in time.');
    }
    throw error;
  } finally {
    window.clearTimeout(timer);
  }
};

const readJson = async <T>(input: RequestInfo | URL): Promise<T> => {
  const url = typeof input === 'string' ? `${apiBase}${input}` : input;
  const response = await fetchWithTimeout(url, undefined);
  if (!response.ok) {
    throw new Error(`Request failed: ${response.status}`);
  }
  return response.json() as Promise<T>;
};

const toProjectSummary = (raw: BackendProject): ProjectSummary => ({
  id: raw.id,
  name: raw.name,
  mode: raw.mode as ProjectSummary['mode'],
  status: raw.status as ProjectSummary['status'],
  progress: raw.progress,
  duration: raw.duration,
  hasMedia: raw.has_media,
  mediaName: raw.media_name ?? null,
  mediaResolution: raw.media_resolution ?? null,
  mediaSize: raw.media_size ?? null,
});

const genderOf = (value: unknown): 'Male' | 'Female' | undefined => (
  value === 'Female' ? 'Female' : value === 'Male' ? 'Male' : undefined
);

const mapDubAudioSegments = (rows: Array<Record<string, any>> | undefined | null): TimelineSegment[] => (
  Array.isArray(rows)
    ? rows.map((segment, index) => ({
      id: String(segment.id ?? `dub-${index + 1}`),
      speaker: String(segment.voice ?? 'Dubbed Voice'),
      start: Number(segment.start ?? 0),
      end: Number(segment.end ?? 0),
      text: String(segment.text ?? ''),
      translation: String(segment.text ?? ''),
      voice: String(segment.voice ?? 'Dubbed Voice'),
      color: '#34d399',
      path: String(segment.path ?? ''),
      gender: genderOf(segment.gender),
    }))
    : []
);

let switchProjectSeq = 0;
const activeWorkflowKeys = new Set<string>();

const workspaceToPatch = (workspace: WorkspacePayload, state: StudioState) => ({
  project: toProjectSummary(workspace.project),
  transcript: workspace.segments.map((segment, index) => ({
    id: String(segment.id ?? `segment-${index + 1}`),
    speaker: String(segment.speaker ?? `Speaker ${index + 1}`),
    start: Number(segment.start ?? 0),
    end: Number(segment.end ?? 0),
    text: String(segment.text ?? ''),
    translation: String(segment.translation ?? ''),
    voice: String(segment.voice ?? 'Male Voice A'),
    color: index % 2 === 0 ? '#38bdf8' : '#a78bfa',
    gender: genderOf(segment.gender),
    gender_source: segment.gender_source ? String(segment.gender_source) : undefined,
    leak_warning: Boolean(segment.leak_warning),
  })),
  dubAudioSegments: mapDubAudioSegments(workspace.audio_segments),
  workflowSteps: initialWorkflowSteps.map((baseStep) => {
    const step = { ...baseStep };
    const completed = step.id === 'import' ? workspace.workflow.imported
      : step.id === 'chunk' ? Boolean(workspace.workflow.chunked)
        : step.id === 'separate' ? Boolean(workspace.separated)
          : step.id === 'transcribe' ? workspace.workflow.transcribed
            : step.id === 'translate' ? workspace.workflow.translated
              : step.id === 'voice' ? workspace.workflow.dubbed
                : workspace.workflow.subtitles_exported;
    return completed
      ? { ...step, status: 'Completed' as const, detail: step.id === 'separate' ? 'Original voice separated' : 'Restored from saved project', progress: 100 }
      : step;
  }),
  exportVersion: state.exportVersion + 1,
  mediaLibrary: workspace.project.has_media ? [{
    id: workspace.project.id,
    name: workspace.project.media_name ?? 'Imported video',
    type: 'Video' as const,
    duration: workspace.project.duration,
    size: `${((workspace.project.media_size ?? 0) / (1024 * 1024)).toFixed(1)} MB`,
    resolution: workspace.project.media_resolution ?? 'Unknown',
    badge: workspace.project.media_resolution ?? 'Video',
  }] : [],
  videoChunks: (workspace.chunks ?? []).map((chunk: Record<string, any>, index: number) => ({
    index: Number(chunk.index ?? index + 1),
    start: Number(chunk.start ?? 0),
    duration: Number(chunk.duration ?? 0),
  })),
  chunkSeconds: workspace.chunk_seconds ?? null,
  dubbedVideoReady: Boolean(workspace.workflow.video_ready),
  exportedParts: Array.from({ length: Number(workspace.parts_count ?? 0) }, (_, i) => ({
    index: i + 1,
    name: `part_${String(i + 1).padStart(3, '0')}.mp4`,
  })),
  defaultExportFolder: null,
  exportFolder: workspace.export_folder ?? null,
  separated: Boolean(workspace.separated),
  vocalEvents: Array.isArray(workspace.vocal_events) ? workspace.vocal_events : [],
  canUndoOverlaps: Boolean(workspace.can_undo_overlaps),
  // The workspace reload can point every index at freshly written clips.
  dubAudioVersion: state.dubAudioVersion + 1,
});

// --- Live workflow progress over WebSocket ---------------------------------

let logSeq = 0;

const STAGE_TO_STEP: Record<string, string> = {
  'Importing video': 'import',
  'Chunking video': 'chunk',
  'Separating audio': 'separate',
  Transcribing: 'transcribe',
  Translating: 'translate',
  'Generating Voice': 'voice',
  Exporting: 'subtitle',
};

// Stages that can only start once Audio separation finished. When the backend
// runs separation automatically inside Transcribe, this keeps the card from
// staying Active after the pipeline has moved on.
const STAGES_AFTER_SEPARATION = new Set(['Transcribing', 'Translating', 'Generating Voice', 'Exporting']);

let progressSocket: WebSocket | null = null;
let progressRetryTimer: number | undefined;
// A service that is starting up or has stopped is asked again after 1, 2, 4, 8 and
// then every 15 seconds, instead of every 5 seconds for as long as it is down.
const PROGRESS_RETRY_MIN_DELAY = 1000;
const PROGRESS_RETRY_MAX_DELAY = 15000;
let progressRetryDelay = PROGRESS_RETRY_MIN_DELAY;

// Spread onto the voice step when a run starts or ends: the line counts and the
// rate-limit flag describe one run, and are not worth keeping once it is over.
const NO_DUB_COUNTS = { segmentsCompleted: undefined, segmentsTotal: undefined, segmentsCached: undefined, rateLimited: false };

const scheduleProgressReconnect = () => {
  if (progressRetryTimer !== undefined) return;
  const delay = progressRetryDelay;
  progressRetryDelay = Math.min(PROGRESS_RETRY_MAX_DELAY, delay * 2);
  progressRetryTimer = window.setTimeout(() => {
    progressRetryTimer = undefined;
    connectProgressSocket();
  }, delay);
};

const connectProgressSocket = () => {
  if (progressSocket && progressSocket.readyState <= WebSocket.OPEN) return;
  const wsBase = import.meta.env.DEV
    ? `${window.location.protocol === 'https:' ? 'wss://' : 'ws://'}${window.location.host}`
    : 'ws://127.0.0.1:8001';
  let socket: WebSocket;
  try {
    socket = new WebSocket(`${wsBase}/ws`);
  } catch {
    scheduleProgressReconnect();
    return;
  }
  progressSocket = socket;
  socket.onopen = () => {
    // Connected: the next drop starts the backoff over from its shortest wait.
    progressRetryDelay = PROGRESS_RETRY_MIN_DELAY;
  };
  socket.onmessage = (event) => {
    try {
      const message = JSON.parse(String(event.data)) as WorkflowProgressMessage;
      // Live API frames ride the same socket; they are the Live tab's business.
      if (message.type === 'api_event') return;
      useStudioStore.getState().appendLog(`[${message.stage}] ${message.message}`);
      const stepId = STAGE_TO_STEP[message.stage];
      // Only a dub counts its lines. The counts describe the run in progress, so
      // they belong on the step while it runs and are not worth keeping after it.
      const dubCounts = stepId === 'voice' && message.completed_segments !== undefined
        ? {
            segmentsCompleted: message.completed_segments,
            segmentsTotal: message.total_segments,
            segmentsCached: message.cached_segments,
            rateLimited: message.rate_limited === true,
          }
        : {};
      useStudioStore.setState((state) => {
        if (!state.project.id || message.project_id !== state.project.id) return state;
        const isTerminal = (status: WorkflowStep['status']) => status === 'Completed' || status === 'Skipped' || status === 'Failed';
        const stepActive = stepId ? activeWorkflowKeys.has(`${message.project_id}:${stepId}`) : false;
        return {
          project: { ...state.project, progress: message.progress },
          ...(message.stage === 'Translating' && message.engine ? { activeTranslateEngine: message.engine } : {}),
          ...(message.stage === 'Separating audio' && message.engine ? { activeSeparateEngine: message.engine } : {}),
          workflowSteps: (() => {
            const afterSeparation = STAGES_AFTER_SEPARATION.has(message.stage);
            const withSeparateDone = afterSeparation
              ? state.workflowSteps.map((step) => (
                  step.id === 'separate' && step.status === 'Active'
                    ? { ...step, status: 'Completed' as const, detail: 'Original voice separated', progress: 100 }
                    : step
                ))
              : state.workflowSteps;
            if (!stepId) return withSeparateDone;
            return withSeparateDone.map((step) => {
              if (step.id !== stepId) return step;
              // Never let a late WS frame arriving after HTTP completion revert a finished step to Active.
              if (isTerminal(step.status) && !stepActive) return step;
              return { ...step, status: 'Active', detail: message.message, progress: message.progress, ...dubCounts };
            });
          })(),
        };
      });
    } catch {
      // Ignore malformed progress frames.
    }
  };
  socket.onclose = () => {
    progressSocket = null;
    scheduleProgressReconnect();
  };
  socket.onerror = () => {
    socket.close();
  };
};

export const useStudioStore = create<StudioState>((set, get) => ({
  project: initialProject,
  projectList: initialProjectList,
  providers: initialProviders,
  edgeWarpStatus: null,
  edgeWarpStatusLoading: false,
  transcript: initialSegments,
  dubAudioSegments: [],
  videoChunks: [],
  chunkSeconds: null,
  dubbedVideoReady: false,
  mediaVersion: 0,
  exportVersion: 0,
  exportedParts: [],
  defaultExportFolder: null,
  exportFolder: null,
  separated: false,
  vocalEvents: [],
  canUndoOverlaps: false,
  dubAudioVersion: 0,
  processingLog: [],
  models: [],
  hardware: null,
  modelStorage: null,
  sensevoiceModel: null,
  qwenModel: null,
  nllbModel: null,
  activeTranslateEngine: null,
  activeSeparateEngine: null,
  demucsModel: null,
  splitterModel: null,
  voiceprintModel: null,
  gateways: null,
  voxcpmModel: null,
  voxcpmOnnxModel: null,
  genderModel: null,
  genderXlsr53Model: null,
  vocalEventsModel: null,
  cudaPack: null,
  providerKeys: { gemini: { has_key: false }, openai: { has_key: false }, codecraft: { has_key: false }, custom: { has_key: false }, gemini_web: { has_key: false }, web_gemini: { has_key: true } },
  customApi: null,
  chromeProfiles: null,
  translationCache: null,
  voiceCapabilities: {},
  characters: { speakers: [], characters: {} },
  workflowSteps: initialWorkflowSteps,
  mediaLibrary: initialMedia,
  activeTool: 'Auto Dubbing',
  mode: 'DUB',
  setMode: (mode) => set((state) => ({ ...state, mode, project: { ...state.project, mode } })),
  setActiveTool: (tool) => set({ activeTool: tool }),
  setCanUndoOverlaps: (value) => set({ canUndoOverlaps: value }),
  setProjectName: (name) => set((state) => ({ project: { ...state.project, name } })),
  appendLog: (message, level = 'info') =>
    set((state) => ({
      processingLog: [
        ...state.processingLog.slice(-299),
        { id: ++logSeq, time: new Date().toLocaleTimeString('en-GB', { hour12: false }), message, level },
      ],
    })),
  clearLog: () => set({ processingLog: [] }),
  runSeparate: async (projectIdArg) => {
    const projectId = projectIdArg ?? get().project.id;
    const separateKey = `${projectId}:separate`;
    activeWorkflowKeys.add(separateKey);
    get().appendLog('Separating original audio into voice and sound effects (this can take a while on CPU)...');
    set((state) => (state.project.id === projectId ? {
      project: { ...state.project, status: 'Processing' },
      activeSeparateEngine: null,
      workflowSteps: state.workflowSteps.map((step) => step.id === 'separate'
        ? { ...step, status: 'Active' as const, detail: 'Separating voice with Demucs 4-stem Studio...', progress: 5 }
        : step),
    } : state));
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/process/separate`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: projectId, workflow: 'separate' }),
      }, 0);
      if (!response.ok) {
        const problem = await response.json().catch(() => ({}));
        throw new Error(problem.detail ?? `Unable to separate the audio (HTTP ${response.status})`);
      }
      const payload = await response.json();
      get().appendLog(payload.message ?? 'Audio separated.', 'success');
      set((state) => (state.project.id === projectId ? {
        project: { ...state.project, status: 'Ready' },
        separated: true,
        activeSeparateEngine: null,
        workflowSteps: state.workflowSteps.map((step) => step.id === 'separate'
          ? { ...step, status: 'Completed' as const, detail: 'Original voice extracted — ready for Transcribe', progress: 100 }
          : step),
      } : state));
      if (get().project.id === projectId) {
        await get().refreshVocalEvents();
      }
      return payload as { message?: string };
    } catch (error) {
      get().appendLog(error instanceof Error ? error.message : 'Audio separation failed', 'error');
      set((state) => (state.project.id === projectId ? {
        project: { ...state.project, status: 'Ready' },
        activeSeparateEngine: null,
        workflowSteps: state.workflowSteps.map((step) => step.id === 'separate'
          ? { ...step, status: 'Failed' as const, detail: error instanceof Error ? error.message : 'Audio separation failed' }
          : step),
      } : state));
      throw error;
    } finally {
      activeWorkflowKeys.delete(separateKey);
    }
  },
  refreshVocalEvents: async () => {
    const projectId = get().project.id;
    if (!projectId) return [];
    try {
      const payload = await readJson<{ events?: VocalEvent[] }>(`/api/projects/${projectId}/vocal-events`);
      const events = Array.isArray(payload.events) ? payload.events : [];
      set((state) => (state.project.id === projectId ? { vocalEvents: events } : state));
      return events;
    } catch {
      return get().vocalEvents;
    }
  },
  setVocalEventAction: async (eventId, action) => {
    const projectId = get().project.id;
    if (!projectId) return;
    try {
      const response = await fetchWithTimeout(
        `${apiBase}/api/projects/${projectId}/vocal-events/${encodeURIComponent(eventId)}`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ action }),
        },
      );
      if (!response.ok) {
        const problem = await response.json().catch(() => ({}));
        throw new Error(problem.detail ?? `Unable to update vocal event (HTTP ${response.status})`);
      }
      const payload = await response.json();
      const events = Array.isArray(payload.events) ? payload.events : [];
      set((state) => (state.project.id === projectId ? { vocalEvents: events } : state));
    } catch (error) {
      get().appendLog(error instanceof Error ? error.message : 'Could not update vocal event', 'error');
      throw error;
    }
  },
  refreshModels: async () => {
    if (refreshModelsInFlight) return refreshModelsInFlight;
    const task = (async () => {
      try {
        const [models, sensevoice, hardware, storage, qwen, demucs, splitter, voiceprint, gateways, nllb, voxcpm, voxcpmOnnx, gender, genderXlsr53, vocalEvents, cudaPack] = await Promise.all([
          readJson<WhisperModelInfo[]>('/api/models/faster-whisper'),
          readJson<WhisperModelInfo>('/api/models/sensevoice').catch(() => null),
          readJson<HardwareInfo>('/api/system/hardware'),
          readJson<ModelStorageInfo>('/api/models/storage').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/qwen').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/demucs').catch(() => null),
          readJson<BgmSplitterInfo>('/api/models/splitter').catch(() => null),
          readJson<VoiceprintInfo>('/api/models/voiceprint').catch(() => null),
          readJson<Record<'9router' | 'gemini_web2api', LocalGatewayInfo>>('/api/gateways/status').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/nllb').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/voxcpm').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/voxcpm-onnx').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/gender').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/gender-xlsr53').catch(() => null),
          readJson<WhisperModelInfo>('/api/models/vocal-events').catch(() => null),
          readJson<CudaPackInfo>('/api/models/cuda-pack').catch(() => null),
        ]);
        set({ models, sensevoiceModel: sensevoice, hardware, modelStorage: storage, qwenModel: qwen, demucsModel: demucs, splitterModel: splitter, voiceprintModel: voiceprint, gateways, voxcpmModel: voxcpm, voxcpmOnnxModel: voxcpmOnnx, genderModel: gender, genderXlsr53Model: genderXlsr53, vocalEventsModel: vocalEvents, nllbModel: nllb, cudaPack });
      } catch {
        // Backend offline; keep the last known state.
      } finally {
        refreshModelsInFlight = null;
      }
    })();
    refreshModelsInFlight = task;
    return task;
  },
  downloadModel: async (modelId) => {
    const model = get().models.find((item) => item.id === modelId);
    get().appendLog(`Downloading ${model?.name ?? modelId}...`);
    const response = await fetchWithTimeout(`${apiBase}/api/models/faster-whisper/${modelId}/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      get().appendLog(problem.detail ?? `Unable to start the download (HTTP ${response.status})`, 'error');
      throw new Error(problem.detail ?? `Unable to start the download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteModel: async (modelId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/faster-whisper/${modelId}`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete the model (HTTP ${response.status})`);
    }
    get().appendLog(`Model deleted: ${modelId}`, 'success');
    await get().refreshModels();
  },
  loadModel: async (modelId) => {
    get().appendLog(`Loading ${modelId} into memory...`);
    const response = await fetchWithTimeout(`${apiBase}/api/models/faster-whisper/${modelId}/load`, { method: 'POST' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      get().appendLog(problem.detail ?? `Unable to load the model (HTTP ${response.status})`, 'error');
      throw new Error(problem.detail ?? `Unable to load the model (HTTP ${response.status})`);
    }
    get().appendLog(`Model loaded: ${modelId}`, 'success');
    await get().refreshModels();
  },
  unloadModel: async (modelId) => {
    await fetchWithTimeout(`${apiBase}/api/models/faster-whisper/${modelId}/unload`, { method: 'POST' });
    get().appendLog(`Model unloaded from memory: ${modelId}`);
    await get().refreshModels();
  },
  selectModel: async (modelId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ selected_whisper_model: modelId }),
    });
    if (!response.ok) {
      throw new Error(`Unable to select the model (HTTP ${response.status})`);
    }
    get().appendLog(`Transcription model selected: ${modelId}`, 'success');
    await get().refreshModels();
  },
  setSttEngine: async (engine) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ stt_engine: engine }),
    });
    if (!response.ok) {
      throw new Error(`Unable to set STT engine (HTTP ${response.status})`);
    }
    const labels: Record<string, string> = {
      'faster-whisper': 'Faster-Whisper',
      sensevoice: 'SenseVoiceSmall (ONNX)',
      '9router': '9Router AI Gateway (Port 20128)',
      gemini_web2api: 'Gemini Web2API Bridge (Port 8007)',
    };
    get().appendLog(`Transcription engine selected: ${labels[engine] ?? engine}`, 'success');
    await get().refreshModels();
  },
  downloadSenseVoice: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/sensevoice/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the SenseVoiceSmall download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteSenseVoice: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/sensevoice`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete SenseVoiceSmall (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  loadSenseVoice: async () => {
    get().appendLog('Loading SenseVoiceSmall into memory...');
    const response = await fetchWithTimeout(`${apiBase}/api/models/sensevoice/load`, { method: 'POST' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      get().appendLog(problem.detail ?? `Unable to load SenseVoiceSmall (HTTP ${response.status})`, 'error');
      throw new Error(problem.detail ?? `Unable to load SenseVoiceSmall (HTTP ${response.status})`);
    }
    get().appendLog('Model loaded: SenseVoiceSmall (ONNX CPU)', 'success');
    await get().refreshModels();
  },
  unloadSenseVoice: async () => {
    await fetchWithTimeout(`${apiBase}/api/models/sensevoice/unload`, { method: 'POST' });
    get().appendLog('Model unloaded from memory: SenseVoiceSmall');
    await get().refreshModels();
  },
  setDevice: async (device) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ device }),
    });
    if (!response.ok) {
      throw new Error(`Unable to set the device (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  cancelTranscription: async () => {
    const projectId = get().project.id;
    await fetchWithTimeout(`${apiBase}/api/process/transcribe/cancel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: projectId }),
    }).catch(() => undefined);
    get().appendLog('Cancelling transcription...');
  },
  cancelDubbing: async () => {
    const projectId = get().project.id;
    await fetchWithTimeout(`${apiBase}/api/process/tts/cancel`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: projectId }),
    }).catch(() => undefined);
    get().appendLog('Cancelling dubbing...');
  },
  downloadQwen: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/qwen/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the Qwen download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteQwen: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/qwen`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete Qwen (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadNllb: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/nllb/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the NLLB download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteNllb: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/nllb`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete NLLB (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadDemucs: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/demucs/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the Demucs download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteDemucs: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/demucs`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete Demucs (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadVoxcpm: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/voxcpm/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the VoxCPM2 download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteVoxcpm: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/voxcpm`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete VoxCPM2 (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadVoxcpmOnnx: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/voxcpm-onnx/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the VoxCPM2 ONNX download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteVoxcpmOnnx: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/voxcpm-onnx`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete VoxCPM2 ONNX (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadGender: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/gender/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the gender classifier download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteGender: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/gender`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete the gender classifier (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadGenderXlsr53: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/gender-xlsr53/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the Wav2Vec2-XLSR-53 download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteGenderXlsr53: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/gender-xlsr53`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete Wav2Vec2-XLSR-53 (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  selectGenderModel: async (model) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ gender_model: model }),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to switch gender classifier (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  selectSplitterEngine: async (engine) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ splitter_engine: engine }),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to switch BGM splitter (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  importSplitterModels: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/splitter/import`, { method: 'POST' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to copy ONNX splitter models (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  selectVoiceprintEngine: async (engine) => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/settings`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ voiceprint_engine: engine }),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to switch speaker voiceprint engine (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  importVoiceprintModel: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/voiceprint/import`, { method: 'POST' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to copy CAM++ voiceprint model (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  startGateway: async (id) => {
    const response = await fetchWithTimeout(`${apiBase}/api/gateways/${encodeURIComponent(id)}/start`, { method: 'POST' }, 30000);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start ${id} (HTTP ${response.status})`);
    }
    get().appendLog(`${id === '9router' ? '9Router AI Gateway' : 'Gemini Web2API Bridge'} started.`, 'success');
    await get().refreshModels();
  },
  stopGateway: async (id) => {
    const response = await fetchWithTimeout(`${apiBase}/api/gateways/${encodeURIComponent(id)}/stop`, { method: 'POST' }, 15000);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to stop ${id} (HTTP ${response.status})`);
    }
    get().appendLog(`${id === '9router' ? '9Router AI Gateway' : 'Gemini Web2API Bridge'} stopped.`, 'info');
    await get().refreshModels();
  },
  saveGatewayConfig: async (id, patch) => {
    const response = await fetchWithTimeout(`${apiBase}/api/gateways/${encodeURIComponent(id)}/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(patch),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to update ${id} settings (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  testGateway: async (id) => {
    const response = await fetchWithTimeout(`${apiBase}/api/gateways/${encodeURIComponent(id)}/test`, { method: 'POST' }, 35000);
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(data.detail ?? `Gateway test failed (HTTP ${response.status})`);
    }
    return data;
  },
  downloadVocalEvents: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/vocal-events/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the AST vocal-event classifier download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteVocalEvents: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/vocal-events`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete the AST vocal-event classifier (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  downloadCudaPack: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/cuda-pack/download`, { method: 'POST' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to start the GPU pack download (HTTP ${response.status})`);
    }
    void get().refreshModels();
  },
  deleteCudaPack: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/models/cuda-pack`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete the GPU pack (HTTP ${response.status})`);
    }
    await get().refreshModels();
  },
  detectSpeakers: async () => {
    const projectId = get().project.id;
    const response = await fetchWithTimeout(`${apiBase}/api/process/speaker`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: projectId }),
    }, 0);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Speaker detection failed (HTTP ${response.status})`);
    }
    const payload = await response.json() as { speakers: string[]; message: string };
    get().appendLog(payload.message ?? `Detected ${payload.speakers.length} speakers.`, 'success');
    // Reload the workspace so transcript speakers + character voices refresh.
    await get().hydrateStudio();
    await get().refreshCharacters();
    return payload;
  },
  cutRange: async (start, end, mode) => {
    const projectId = get().project.id;
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/cut`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ project_id: projectId, start, end, cut_mode: mode }),
    }, 0);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Cutting failed (HTTP ${response.status})`);
    }
    const payload = await response.json() as { message: string; duration: string };
    get().appendLog(payload.message ?? 'Cut applied to the timeline.', 'success');
    // The backend re-writes the media file in place: refresh everything and
    // bump mediaVersion so the <video> element reloads the new file.
    await get().hydrateStudio();
    set((state) => ({ mediaVersion: state.mediaVersion + 1 }));
    return payload;
  },
  patchSegmentLocal: (segmentId, patch) =>
    set((state) => ({
      transcript: state.transcript.map((segment) => (segment.id === segmentId ? { ...segment, ...patch } : segment)),
      // Dub audio follows timing edits; text edits make it stale (backend drops it too).
      dubAudioSegments: state.dubAudioSegments.map((audio) => {
        if (audio.id !== segmentId) return audio;
        const next = { ...audio };
        if (patch.start !== undefined) next.start = patch.start;
        if (patch.end !== undefined) next.end = patch.end;
        return next;
      }),
    })),
  updateSegment: async (projectId, segmentId, patch, rollbackPrevious) => {
    // Keep the previous values so a rejected save can be rolled back and the UI does not show
    // text the server never stored. Callers that already mutated via patchSegmentLocal can pass
    // `rollbackPrevious` with the true pre-edit values.
    const before = get().transcript.find((segment) => segment.id === segmentId);
    const previous = rollbackPrevious ?? (before
      ? { translation: before.translation, text: before.text, start: before.start, end: before.end, gender: before.gender, leak_warning: before.leak_warning }
      : null);
    get().patchSegmentLocal(segmentId, patch);
    let response: Response;
    try {
      response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/${segmentId}`, {
        method: 'PATCH',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(patch),
      });
    } catch (error) {
      if (previous && get().project.id === projectId) get().patchSegmentLocal(segmentId, previous);
      throw error;
    }
    if (!response.ok) {
      if (previous && get().project.id === projectId) get().patchSegmentLocal(segmentId, previous);
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to save the segment (HTTP ${response.status})`);
    }
    // Text edits invalidate that line's dub audio (the backend drops it too).
    if (patch.text !== undefined || patch.translation !== undefined) {
      set((state) => (state.project.id === projectId
        ? { dubAudioSegments: state.dubAudioSegments.filter((audio) => audio.id !== segmentId) }
        : state));
    }
  },
  generateSegmentAudio: async (projectId, segmentId, options) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/${segmentId}/tts`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        gender: options.gender,
        provider: options.provider,
        target_language: options.targetLanguage,
        speed: options.speed ?? 1,
      }),
    }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to generate audio (HTTP ${response.status})`);
    }
    const { audio } = await response.json();
    const resolvedGender = genderOf(audio.gender) ?? 'Male';
    // An auto request detected the speaker gender: reflect it on the transcript
    // segment so the editor's buttons show (and reuse) the detection.
    if (options.gender === 'auto' && get().project.id === projectId) {
      get().patchSegmentLocal(segmentId, { gender: resolvedGender });
    }
    // Replace this line's audio only now that the backend has written the new clip.
    set((state) => (state.project.id === projectId ? {
      // The clip is served by index, so its URL does not change: bump the version
      // to drop the audio element that still holds the previous recording.
      dubAudioVersion: state.dubAudioVersion + 1,
      dubAudioSegments: [
        ...state.dubAudioSegments.filter((item) => item.id !== segmentId),
        {
          id: String(audio.id),
          speaker: String(audio.voice ?? 'Dubbed Voice'),
          start: Number(audio.start ?? 0),
          end: Number(audio.end ?? 0),
          text: String(audio.text ?? ''),
          translation: String(audio.text ?? ''),
          voice: String(audio.voice ?? 'Dubbed Voice'),
          color: '#34d399',
          path: String(audio.path ?? ''),
          gender: resolvedGender,
          fit: audio.fit,
        },
      ].sort((a, b) => a.start - b.start),
    } : state));
    return { gender: resolvedGender };
  },
  detectSegmentGenders: async (projectId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/detect-genders`, {
      method: 'POST',
    }, 0);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to detect voices (HTTP ${response.status})`);
    }
    const body = await response.json();
    // Auto-select the detected gender on every line: the editor's Male/Female
    // buttons read segment.gender, so patching the transcript highlights them.
    const detected: Record<string, string> = body.detected ?? {};
    set((state) => ({
      transcript: state.transcript.map((segment) => {
        const gender = detected[segment.id];
        return gender === 'Male' || gender === 'Female' ? { ...segment, gender } : segment;
      }),
    }));
    return {
      detected,
      unsureLines: (body.unsure_lines ?? []).map((line: unknown) => Number(line)),
      message: String(body.message ?? ''),
    };
  },
  createSegment: async (projectId, timing) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(timing),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to add the segment (HTTP ${response.status})`);
    }
    const { segment } = await response.json();
    set((state) => ({
      transcript: [...state.transcript, {
        id: String(segment.id),
        speaker: String(segment.speaker ?? 'Speaker 1'),
        start: Number(segment.start),
        end: Number(segment.end),
        text: '',
        translation: '',
        voice: 'Male Voice A',
        color: '#38bdf8',
      }].sort((a, b) => a.start - b.start),
    }));
  },
  splitSegment: async (projectId, segmentId, at) => {
    const segment = get().transcript.find((item) => item.id === segmentId);
    if (!segment) throw new Error('Segment not found');
    const fraction = Math.max(0, Math.min(1, (at - segment.start) / Math.max(0.1, segment.end - segment.start)));
    const splitText = (text: string) => {
      const words = text.split(' ').filter(Boolean);
      const cut = Math.max(1, Math.round(words.length * fraction));
      return [words.slice(0, cut).join(' '), words.slice(cut).join(' ')] as const;
    };
    const [text1, text2] = splitText(segment.text);
    const [translation1, translation2] = splitText(segment.translation || '');
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/${segmentId}/split`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ at, text1, text2, translation1, translation2 }),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to split the segment (HTTP ${response.status})`);
    }
    const body = await response.json();
    const pieces = body.segments as Array<{ id: string; start: number; end: number; text: string; translation: string }>;
    set((state) => (state.project.id === projectId ? {
      transcript: state.transcript.flatMap((segment) => {
        if (segment.id !== segmentId) return [segment];
        return pieces.map((piece, index) => ({
          ...segment,
          id: piece.id,
          start: Number(piece.start),
          end: Number(piece.end),
          text: piece.text,
          translation: piece.translation,
          color: index === 0 ? segment.color : '#a78bfa',
        }));
      }),
      dubAudioSegments: Array.isArray(body.audio_segments)
        ? mapDubAudioSegments(body.audio_segments)
        : state.dubAudioSegments.filter((audio) => audio.id !== segmentId),
      dubAudioVersion: state.dubAudioVersion + 1,
    } : state));
    get().appendLog('Segment split in two. Re-dub to regenerate the audio.', 'success');
  },
  mergeSegmentWithNext: async (projectId, segmentId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/${segmentId}/merge-next`, {
      method: 'POST',
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to merge (HTTP ${response.status})`);
    }
    const body = await response.json();
    const merged = body.segment as { id: string; end: number; text: string; translation: string };
    set((state) => {
      if (state.project.id !== projectId) return state;
      const index = state.transcript.findIndex((segment) => segment.id === segmentId);
      if (index < 0 || index + 1 >= state.transcript.length) return { transcript: state.transcript };
      const first = state.transcript[index];
      const second = state.transcript[index + 1];
      const mergedSegment = {
        ...first,
        end: merged.end,
        text: merged.text,
        translation: merged.translation || first.translation,
      };
      const transcript = [...state.transcript];
      transcript.splice(index, 2, mergedSegment);
      return {
        transcript,
        dubAudioSegments: Array.isArray(body.audio_segments)
          ? mapDubAudioSegments(body.audio_segments)
          : state.dubAudioSegments.filter((audio) => audio.id !== first.id && audio.id !== second.id),
        dubAudioVersion: state.dubAudioVersion + 1,
      };
    });
    get().appendLog('Segments merged. Re-dub to regenerate the audio.', 'success');
  },
  mergeSplitSentences: async (projectId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/merge-sentences`, {
      method: 'POST',
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to rejoin split sentences (HTTP ${response.status})`);
    }
    const payload = await response.json() as { merged?: number; segments?: Array<Record<string, any>>; audio_segments?: Array<Record<string, any>> };
    const merged = Number(payload.merged ?? 0);
    if (!merged) {
      get().appendLog('No split sentences to rejoin.');
      return 0;
    }
    const segments = Array.isArray(payload.segments) ? payload.segments : [];
    set((state) => (state.project.id === projectId ? {
      transcript: segments.map((segment, index) => ({
        id: String(segment.id ?? `segment-${index + 1}`),
        speaker: String(segment.speaker ?? `Speaker ${index + 1}`),
        start: Number(segment.start ?? 0),
        end: Number(segment.end ?? 0),
        text: String(segment.text ?? ''),
        translation: String(segment.translation ?? ''),
        voice: String(segment.voice ?? (index % 2 === 0 ? 'Male Voice A' : 'Female Voice B')),
        color: index % 2 === 0 ? '#38bdf8' : '#a78bfa',
        gender: genderOf(segment.gender),
      })),
      dubAudioSegments: Array.isArray(payload.audio_segments)
        ? mapDubAudioSegments(payload.audio_segments)
        : [],
      dubAudioVersion: state.dubAudioVersion + 1,
    } : state));
    get().appendLog(
      `${merged} split sentence${merged === 1 ? '' : 's'} rejoined. Re-dub to regenerate the audio.`,
      'success',
    );
    return merged;
  },
  deleteSegment: async (projectId, segmentId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/segments/${segmentId}`, { method: 'DELETE' });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to delete the segment (HTTP ${response.status})`);
    }
    const body = await response.json().catch(() => ({}));
    set((state) => (state.project.id === projectId ? {
      transcript: state.transcript.filter((segment) => segment.id !== segmentId),
      dubAudioSegments: Array.isArray(body.audio_segments)
        ? mapDubAudioSegments(body.audio_segments)
        : state.dubAudioSegments.filter((audio) => audio.id !== segmentId),
      dubAudioVersion: state.dubAudioVersion + 1,
    } : state));
    get().appendLog('Segment deleted.', 'success');
  },
  refreshVoiceConfig: async () => {
    try {
      const [keys, capabilities, customConfig] = await Promise.all([
        readJson<Record<'gemini' | 'openai' | 'codecraft' | 'custom' | 'gemini_web' | 'web_gemini', ProviderKeyStatus>>('/api/providers/keys').catch(() => null),
        readJson<Record<string, { voices: Array<{ id: string; style: string }>; emotions: string[]; style_control: boolean; khmer_supported: boolean; languages: string[]; default_model: string; label: string; installed?: boolean; voices_by_language?: Record<string, Array<{ id: string; label: string; voice: string; gender: string }>> }> & { emotions?: string[] }>('/api/tts/capabilities').catch(() => null),
        readJson<CustomApiConfig>('/api/providers/custom/config').catch(() => null),
      ]);
      set({
        providerKeys: keys ?? get().providerKeys,
        voiceCapabilities: capabilities ?? get().voiceCapabilities,
        customApi: customConfig ?? get().customApi,
      });
    } catch {
      // Backend offline; keep last known state.
    }
  },
  refreshEdgeWarpStatus: async () => {
    set({ edgeWarpStatusLoading: true });
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/tts/edge-warp/status`, undefined, 20_000);
      if (!response.ok) throw new Error(`Request failed: ${response.status}`);
      const status = await response.json() as EdgeWarpStatus;
      set({ edgeWarpStatus: status, edgeWarpStatusLoading: false });
      return status;
    } catch {
      set({ edgeWarpStatusLoading: false });
      return null;
    }
  },
  setProviderKey: async (provider, key) => {
    const response = await fetchWithTimeout(`${apiBase}/api/providers/${provider}/key`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ key }),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to store the key (HTTP ${response.status})`);
    }
    const payload = await response.json().catch(() => ({}));
    const count = Number(payload.key_count ?? 1);
    get().appendLog(`${provider} API key added in Windows Credential Manager (${count} stored).`, 'success');
    await get().refreshVoiceConfig();
  },
  removeProviderKey: async (provider, keyId) => {
    const url = keyId
      ? `${apiBase}/api/providers/${provider}/keys/${encodeURIComponent(keyId)}`
      : `${apiBase}/api/providers/${provider}/key`;
    await fetchWithTimeout(url, { method: 'DELETE' });
    get().appendLog(keyId ? `${provider} API key removed.` : `All ${provider} API keys removed.`);
    await get().refreshVoiceConfig();
  },
  setCustomApi: async (config) => {
    const response = await fetchWithTimeout(`${apiBase}/api/providers/custom/config`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(config),
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Unable to save the custom API (HTTP ${response.status})`);
    }
    get().appendLog('Custom API configuration saved.', 'success');
    await get().refreshVoiceConfig();
  },
  testProvider: async (provider, keyId) => {
    const response = await fetchWithTimeout(
      `${apiBase}/api/providers/${provider}/test`,
      {
        method: 'POST',
        ...(keyId ? { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ key_id: keyId }) } : {}),
      },
      SLOW_REQUEST_TIMEOUT_MS,
    );
    const payload = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(payload.detail ?? `Connection test failed (HTTP ${response.status})`);
    }
    await get().refreshVoiceConfig();
    return {
      models: payload.tts_models ?? [],
      translationModels: payload.translation_models ?? [],
      model: payload.model ?? null,
      sample: payload.sample ?? null,
      tested: payload.tested,
      working: payload.working,
      failed: payload.failed ?? [],
    };
  },
  previewLine: async (payload) => {
    const response = await fetchWithTimeout(`${apiBase}/api/tts/preview`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.detail ?? `Preview failed (HTTP ${response.status})`);
    }
    const data = await response.json();
    return data.audio as string;
  },
  refreshCharacters: async () => {
    const projectId = get().project.id;
    if (!projectId) return;
    try {
      const characters = await readJson<{ speakers: string[]; characters: Record<string, Record<string, unknown>> }>(`/api/projects/${projectId}/characters`);
      set({ characters });
    } catch {
      // Keep last known characters.
    }
  },
  saveCharacters: async (characters) => {
    const projectId = get().project.id;
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/characters`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ characters }),
    });
    if (!response.ok) {
      throw new Error(`Unable to save character voices (HTTP ${response.status})`);
    }
    set((state) => ({ characters: { ...state.characters, characters } }));
    get().appendLog('Character voices saved.', 'success');
  },
  hydrateStudio: async () => {
    connectProgressSocket();
    let savedProjectId = get().project.id || localStorage.getItem('dubvibe-project-id');
    // Only seed from localStorage snapshot on cold boot when no active project is loaded.
    if (!get().project.id) {
      try {
        const saved = localStorage.getItem('dubvibe-project');
        if (saved) {
          const parsed = JSON.parse(saved);
          savedProjectId = savedProjectId ?? parsed.project?.id ?? null;
          // Merge saved steps with the current step list so newly added steps
          // (e.g. "Chunk video") also appear for restored sessions.
          const savedSteps: WorkflowStep[] | undefined = Array.isArray(parsed.workflowSteps) ? parsed.workflowSteps : undefined;
          set({
            project: parsed.project ?? get().project,
            transcript: parsed.transcript ?? get().transcript,
            workflowSteps: savedSteps?.length
              ? initialWorkflowSteps.map((step) => savedSteps.find((savedStep) => savedStep.id === step.id) ?? step)
              : get().workflowSteps,
          });
        }
      } catch (error) {
        console.warn('Saved project data could not be restored.', error);
      }
    }
    try {
      const [providers, projectList] = await Promise.all([
        readJson<Array<{ id: string; name: string; mode: string; connected: boolean; primary: boolean; fallback: boolean }>>('/api/providers'),
        readJson<BackendProject[]>('/api/projects').catch(() => [] as BackendProject[]),
      ]);
      let workspace: WorkspacePayload | null = null;
      let staleSavedProject = false;
      if (savedProjectId) {
        const existsOnBackend = projectList.some((item) => item.id === savedProjectId);
        if (existsOnBackend) {
          try {
            workspace = await readJson<WorkspacePayload>(`/api/projects/${savedProjectId}/workspace`);
          } catch (workspaceError) {
            // A 404 means the project was removed between requests; never treat
            // a missing project ID as the backend service being offline.
            if (workspaceError instanceof Error && workspaceError.message.includes('404')) {
              staleSavedProject = true;
            } else {
              throw workspaceError;
            }
          }
        } else {
          staleSavedProject = true;
        }
      }
      if (staleSavedProject) {
        localStorage.removeItem('dubvibe-project-id');
        localStorage.removeItem('dubvibe-project');
      }
      set({
        providers: providers.length ? providers.map((provider) => ({
          id: provider.id,
          name: provider.name,
          mode: provider.mode as 'LOCAL AI' | 'FREE ONLINE' | 'PAID API',
          connected: provider.connected,
          primary: provider.primary,
          fallback: provider.fallback,
        })) : get().providers,
        projectList: projectList.map(toProjectSummary),
        ...(workspace
          ? workspaceToPatch(workspace, get())
          : staleSavedProject
            ? {
                project: initialProject,
                transcript: initialSegments,
                workflowSteps: initialWorkflowSteps,
                dubAudioSegments: [],
                videoChunks: [],
                chunkSeconds: null,
                dubbedVideoReady: false,
                exportedParts: [],
                separated: false,
                mediaLibrary: initialMedia,
              }
            : {}),
      });
      if (workspace) localStorage.setItem('dubvibe-project-id', workspace.project.id);
      if (get().project.id) {
        try {
          const destination = await readJson<{ folder: string }>(`/api/export/destination?project_id=${get().project.id}`);
          set({ defaultExportFolder: destination.folder });
        } catch {
          // The default destination is a convenience; ignore failures.
        }
      }
      get().appendLog('Connected to the local processing service.', 'success');
      void get().refreshCharacters();
    } catch (error) {
      get().appendLog('Local processing service is offline.', 'error');
      console.warn('Backend is unavailable; using local studio seed data.', error);
    }
  },
  refreshProjects: async () => {
    try {
      const list = await readJson<BackendProject[]>('/api/projects');
      set({ projectList: list.map(toProjectSummary) });
    } catch {
      // Backend offline; keep the current list.
    }
  },
  switchProject: async (projectId) => {
    const seq = ++switchProjectSeq;
    const workspace = await readJson<WorkspacePayload>(`/api/projects/${projectId}/workspace`);
    if (seq !== switchProjectSeq) return;
    localStorage.setItem('dubvibe-project-id', projectId);
    localStorage.removeItem('dubvibe-project');
    set(workspaceToPatch(workspace, get()));
    try {
      const destination = await readJson<{ folder: string }>(`/api/export/destination?project_id=${projectId}`);
      if (seq !== switchProjectSeq || get().project.id !== projectId) return;
      set({ defaultExportFolder: destination.folder });
    } catch {
      // The default destination is a convenience; ignore failures.
    }
  },
  deleteProject: async (projectId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      throw new Error(`Unable to delete the project (HTTP ${response.status})`);
    }
    if (get().project.id === projectId) {
      get().clearProject();
    }
    await get().refreshProjects();
  },
  clearAllProjects: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects`, { method: 'DELETE' }, SLOW_REQUEST_TIMEOUT_MS);
    if (!response.ok) {
      throw new Error(`Unable to clear the project history (HTTP ${response.status})`);
    }
    // Every project is gone, so the workspace always resets to empty.
    get().clearProject();
    await get().refreshProjects();
  },
  createProject: async (name, mode, targetLanguage = 'Khmer') => {
    const response = await fetchWithTimeout(`${apiBase}/api/projects`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ name, mode, target_language: targetLanguage }),
    });

    if (!response.ok) {
      throw new Error('Unable to create project');
    }

    const rawProject = (await response.json()) as BackendProject;
    const project = toProjectSummary(rawProject);
    localStorage.setItem('dubvibe-project-id', project.id);
    localStorage.removeItem('dubvibe-project');
    set({
      project: {
        ...project,
        hasMedia: false,
        mediaName: null,
        mediaResolution: null,
        mediaSize: null,
      },
      mode,
      transcript: [],
      dubAudioSegments: [],
      videoChunks: [],
      chunkSeconds: null,
      dubbedVideoReady: false,
      exportedParts: [],
      exportFolder: null,
      separated: false,
      vocalEvents: [],
      characters: { speakers: [], characters: {} },
      activeTranslateEngine: null,
      activeSeparateEngine: null,
      mediaLibrary: [],
      // A new project has no overlap backup and no cached dub clips.
      canUndoOverlaps: false,
      dubAudioVersion: 0,
      workflowSteps: initialWorkflowSteps.map((step) => ({ ...step })),
    });
    void get().refreshProjects();
    try {
      const destination = await readJson<{ folder: string }>(`/api/export/destination?project_id=${project.id}`);
      if (get().project.id === project.id) {
        set({ defaultExportFolder: destination.folder });
      }
    } catch {
      // Optional convenience.
    }
    return project;
  },
  uploadMedia: async (projectId, file, onProgress) => {
    const form = new FormData();
    form.append('file', file);
    const totalMb = Math.max(0.1, file.size / (1024 * 1024));
    const reportImport = (pct: number, detail: string) => {
      onProgress?.(pct, detail);
      set((state) => (state.project.id === projectId ? {
        workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
          ? { ...step, status: 'Active' as const, detail, progress: pct }
          : step),
      } : state));
    };
    reportImport(5, `Importing ${file.name} (${totalMb.toFixed(1)} MB)…`);

    const metadata = await new Promise<Record<string, any>>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${apiBase}/api/projects/${projectId}/media`);
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable || ev.total <= 0) return;
        const pct = Math.max(5, Math.min(88, Math.round((ev.loaded / ev.total) * 88)));
        const loadedMb = (ev.loaded / (1024 * 1024)).toFixed(1);
        reportImport(pct, `Importing ${file.name} · ${loadedMb} / ${totalMb.toFixed(1)} MB (${pct}%)`);
      };
      xhr.onload = () => {
        let payload: Record<string, any> = {};
        try {
          payload = JSON.parse(xhr.responseText || '{}');
        } catch {
          payload = {};
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
        } else {
          reject(new Error(payload.detail ?? `Unable to import video (HTTP ${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error('Connection to the local processing service failed during video import.'));
      xhr.send(form);
    });

    get().appendLog(`${metadata.filename} imported · ${metadata.duration} · ${metadata.resolution}`, 'success');
    const media: MediaAsset = {
      id: projectId,
      name: metadata.filename,
      type: 'Video',
      duration: metadata.duration,
      size: `${(metadata.size / (1024 * 1024)).toFixed(1)} MB`,
      resolution: metadata.resolution,
      badge: metadata.resolution === 'Unknown' ? 'Video' : metadata.resolution,
    };
    set((state) => (state.project.id === projectId ? {
      project: {
        ...state.project,
        duration: metadata.duration,
        hasMedia: true,
        mediaName: metadata.filename,
        mediaResolution: metadata.resolution,
        mediaSize: metadata.size,
      },
      mediaLibrary: [media, ...state.mediaLibrary.filter((item) => item.type !== 'Video')],
      videoChunks: [],
      chunkSeconds: null,
      separated: false,
      dubbedVideoReady: false,
      exportedParts: [],
      mediaVersion: state.mediaVersion + 1,
      workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
        ? { ...step, status: 'Completed', detail: `${metadata.filename} imported`, progress: 100 }
        : step),
    } : state));
  },
  importLocalMedia: async (projectId, localPath, fileName) => {
    const label = fileName || localPath.split(/[\\/]/).pop() || 'video';
    const importKey = `${projectId}:import`;
    activeWorkflowKeys.add(importKey);
    set((state) => (state.project.id === projectId ? {
      workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
        ? { ...step, status: 'Active' as const, detail: `Importing ${label}…`, progress: 10 }
        : step),
    } : state));
    let metadata: Record<string, any>;
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/media/from-local`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ path: localPath }),
      }, 0);
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? `Unable to import local video (HTTP ${response.status})`);
      }
      metadata = await response.json();
    } finally {
      activeWorkflowKeys.delete(importKey);
    }
    get().appendLog(`${metadata.filename} imported · ${metadata.duration} · ${metadata.resolution}`, 'success');
    const media: MediaAsset = {
      id: projectId,
      name: metadata.filename,
      type: 'Video',
      duration: metadata.duration,
      size: `${(metadata.size / (1024 * 1024)).toFixed(1)} MB`,
      resolution: metadata.resolution,
      badge: metadata.resolution === 'Unknown' ? 'Video' : metadata.resolution,
    };
    set((state) => (state.project.id === projectId ? {
      project: {
        ...state.project,
        duration: metadata.duration,
        hasMedia: true,
        mediaName: metadata.filename,
        mediaResolution: metadata.resolution,
        mediaSize: metadata.size,
      },
      mediaLibrary: [media, ...state.mediaLibrary.filter((item) => item.type !== 'Video')],
      videoChunks: [],
      chunkSeconds: null,
      separated: false,
      dubbedVideoReady: false,
      exportedParts: [],
      mediaVersion: state.mediaVersion + 1,
      workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
        ? { ...step, status: 'Completed', detail: `${metadata.filename} imported`, progress: 100 }
        : step),
    } : state));
  },
  mergeMedia: async (projectId, files, onProgress) => {
    const form = new FormData();
    let totalBytes = 0;
    for (const file of files) {
      form.append('files', file, file.name);
      totalBytes += file.size;
    }
    const totalMb = Math.max(0.1, totalBytes / (1024 * 1024));
    const reportMerge = (pct: number, detail: string) => {
      onProgress?.(pct, detail);
      set((state) => (state.project.id === projectId ? {
        workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
          ? { ...step, status: 'Active' as const, detail, progress: pct }
          : step),
      } : state));
    };
    reportMerge(5, `Uploading ${files.length} videos (${totalMb.toFixed(0)} MB)…`);

    const metadata = await new Promise<Record<string, any>>((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open('POST', `${apiBase}/api/projects/${projectId}/media/merge`);
      xhr.upload.onprogress = (ev) => {
        if (!ev.lengthComputable || ev.total <= 0) return;
        const pct = Math.max(5, Math.min(58, Math.round((ev.loaded / ev.total) * 58)));
        const loadedMb = (ev.loaded / (1024 * 1024)).toFixed(0);
        reportMerge(pct, `Uploading ${files.length} videos · ${loadedMb} / ${totalMb.toFixed(0)} MB (${pct}%)`);
      };
      xhr.onload = () => {
        let payload: Record<string, any> = {};
        try {
          payload = JSON.parse(xhr.responseText || '{}');
        } catch {
          payload = {};
        }
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(payload);
        } else {
          reject(new Error(payload.detail ?? `Unable to merge videos (HTTP ${xhr.status})`));
        }
      };
      xhr.onerror = () => reject(new Error('Connection to the local processing service failed while merging videos.'));
      xhr.send(form);
    });

    const chunks: Array<Record<string, any>> = Array.isArray(metadata.chunks) ? metadata.chunks : [];
    const mergedCount = Number(metadata.merged_count ?? files.length);
    const method = String(metadata.method ?? 'copy');
    get().appendLog(
      `Merged ${mergedCount} videos (${method}) · ${metadata.duration} · ${metadata.resolution}`,
      'success',
    );
    const media: MediaAsset = {
      id: projectId,
      name: metadata.filename,
      type: 'Video',
      duration: metadata.duration,
      size: `${(metadata.size / (1024 * 1024)).toFixed(1)} MB`,
      resolution: metadata.resolution,
      badge: `${mergedCount} parts`,
    };
    set((state) => (state.project.id === projectId ? {
      project: {
        ...state.project,
        duration: metadata.duration,
        hasMedia: true,
        mediaName: metadata.filename,
        mediaResolution: metadata.resolution,
        mediaSize: metadata.size,
      },
      mediaLibrary: [media, ...state.mediaLibrary.filter((item) => item.type !== 'Video')],
      videoChunks: chunks.map((chunk, index) => ({
        index: Number(chunk.index ?? index + 1),
        start: Number(chunk.start ?? 0),
        duration: Number(chunk.duration ?? 0),
      })),
      chunkSeconds: null,
      separated: false,
      dubbedVideoReady: false,
      exportedParts: [],
      mediaVersion: state.mediaVersion + 1,
      workflowSteps: state.workflowSteps.map((step) => {
        if (step.id === 'import') {
          return { ...step, status: 'Completed' as const, detail: `${mergedCount} videos merged`, progress: 100 };
        }
        if (step.id === 'chunk' && chunks.length > 0) {
          return { ...step, status: 'Completed' as const, detail: `${chunks.length} merged parts`, progress: 100 };
        }
        return step;
      }),
    } : state));
    return {
      mergedCount,
      method,
      duration: String(metadata.duration ?? '00:00:00'),
      resolution: String(metadata.resolution ?? 'Unknown'),
    };
  },
  mergeLocalMedia: async (projectId, localPaths) => {
    const mergeKey = `${projectId}:import`;
    activeWorkflowKeys.add(mergeKey);
    set((state) => (state.project.id === projectId ? {
      workflowSteps: state.workflowSteps.map((step) => step.id === 'import'
        ? { ...step, status: 'Active' as const, detail: `Merging ${localPaths.length} local videos…`, progress: 8 }
        : step),
    } : state));
    let metadata: Record<string, any>;
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/projects/${projectId}/media/merge-local`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ paths: localPaths }),
      }, 0);
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? `Unable to merge local videos (HTTP ${response.status})`);
      }
      metadata = await response.json();
    } finally {
      activeWorkflowKeys.delete(mergeKey);
    }
    const chunks: Array<Record<string, any>> = Array.isArray(metadata.chunks) ? metadata.chunks : [];
    const mergedCount = Number(metadata.merged_count ?? localPaths.length);
    const method = String(metadata.method ?? 'copy');
    get().appendLog(
      `Merged ${mergedCount} videos (${method}) · ${metadata.duration} · ${metadata.resolution}`,
      'success',
    );
    const media: MediaAsset = {
      id: projectId,
      name: metadata.filename,
      type: 'Video',
      duration: metadata.duration,
      size: `${(metadata.size / (1024 * 1024)).toFixed(1)} MB`,
      resolution: metadata.resolution,
      badge: `${mergedCount} parts`,
    };
    set((state) => (state.project.id === projectId ? {
      project: {
        ...state.project,
        duration: metadata.duration,
        hasMedia: true,
        mediaName: metadata.filename,
        mediaResolution: metadata.resolution,
        mediaSize: metadata.size,
      },
      mediaLibrary: [media, ...state.mediaLibrary.filter((item) => item.type !== 'Video')],
      videoChunks: chunks.map((chunk, index) => ({
        index: Number(chunk.index ?? index + 1),
        start: Number(chunk.start ?? 0),
        duration: Number(chunk.duration ?? 0),
      })),
      chunkSeconds: null,
      separated: false,
      dubbedVideoReady: false,
      exportedParts: [],
      mediaVersion: state.mediaVersion + 1,
      workflowSteps: state.workflowSteps.map((step) => {
        if (step.id === 'import') {
          return { ...step, status: 'Completed' as const, detail: `${mergedCount} videos merged`, progress: 100 };
        }
        if (step.id === 'chunk' && chunks.length > 0) {
          return { ...step, status: 'Completed' as const, detail: `${chunks.length} merged parts`, progress: 100 };
        }
        return step;
      }),
    } : state));
    return {
      mergedCount,
      method,
      duration: String(metadata.duration ?? '00:00:00'),
      resolution: String(metadata.resolution ?? 'Unknown'),
    };
  },
  pickLocalVideos: async (multiple = true) => {
    const response = await fetchWithTimeout(`${apiBase}/api/local-media/pick-files?multiple=${multiple ? 'true' : 'false'}`, {
      method: 'POST',
    }, 0);
    if (!response.ok) {
      throw new Error(`Unable to open file picker (HTTP ${response.status})`);
    }
    return response.json();
  },
  pickLocalFolder: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/local-media/pick-folder`, {
      method: 'POST',
    }, 0);
    if (!response.ok) {
      throw new Error(`Unable to open folder picker (HTTP ${response.status})`);
    }
    return response.json();
  },
  runChunk: async (chunkSeconds) => {
    const projectId = get().project.id;
    const chunkKey = `${projectId}:chunk`;
    activeWorkflowKeys.add(chunkKey);
    get().appendLog(chunkSeconds ? `Splitting video into ${Math.round(chunkSeconds / 60)}-minute parts...` : 'Removing video split...');
    set((state) => (state.project.id === projectId ? {
      project: { ...state.project, status: 'Processing' },
      workflowSteps: state.workflowSteps.map((step) => step.id === 'chunk'
        ? { ...step, status: 'Active', detail: chunkSeconds ? 'Splitting video into parts...' : 'Removing split...', progress: 20 }
        : step),
    } : state));
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/process/chunk`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ project_id: projectId, workflow: 'chunk', chunk_seconds: chunkSeconds }),
      }, 0);
      if (!response.ok) {
        const payload = await response.json().catch(() => ({}));
        throw new Error(payload.detail ?? `Unable to split the video (HTTP ${response.status})`);
      }
      const payload = await response.json();
      const chunks: Array<Record<string, any>> = Array.isArray(payload.chunks) ? payload.chunks : [];
      get().appendLog(payload.message ?? (chunks.length ? `Video split into ${chunks.length} parts.` : 'Video split removed.'), 'success');
      set((state) => (state.project.id === projectId ? {
        project: { ...state.project, status: 'Ready' },
        videoChunks: chunks.map((chunk, index) => ({
          index: Number(chunk.index ?? index + 1),
          start: Number(chunk.start ?? 0),
          duration: Number(chunk.duration ?? 0),
        })),
        chunkSeconds: payload.chunk_seconds ?? null,
        workflowSteps: state.workflowSteps.map((step) => {
          if (step.id !== 'chunk') return step;
          return chunks.length
            ? { ...step, status: 'Completed' as const, detail: `${chunks.length} parts × ${Math.round((payload.chunk_seconds ?? 0) / 60)} min`, progress: 100 }
            : { ...step, status: 'Queued' as const, detail: 'Optional: split long videos into parts', progress: 0 };
        }),
      } : state));
      return payload as { message?: string };
    } catch (error) {
      get().appendLog(error instanceof Error ? error.message : 'Video splitting failed', 'error');
      set((state) => (state.project.id === projectId ? {
        project: { ...state.project, status: 'Ready' },
        workflowSteps: state.workflowSteps.map((step) => step.id === 'chunk'
          ? { ...step, status: 'Failed', detail: error instanceof Error ? error.message : 'Splitting failed' }
          : step),
      } : state));
      throw error;
    } finally {
      activeWorkflowKeys.delete(chunkKey);
    }
  },
  runWorkflowStep: async (workflow, projectId, options) => {
    const currentProjectId = projectId ?? get().project.id;
    const stepId = workflow === 'tts' ? 'voice' : workflow;
    const label = workflow === 'tts' ? 'Generating dubbed voice' : workflow === 'transcribe' ? 'Transcribing' : 'Translating';
    const workflowKey = `${currentProjectId}:${stepId}`;
    activeWorkflowKeys.add(workflowKey);
    set((state) => (state.project.id === currentProjectId ? {
      project: { ...state.project, status: 'Processing' },
      activeTranslateEngine: null,
      activeSeparateEngine: null,
      workflowSteps: state.workflowSteps.map((step) => step.id === stepId
        // A new dub starts without the counts of the last one; they arrive with its first frame.
        ? { ...step, status: 'Active', detail: `${label}...`, progress: 20, ...NO_DUB_COUNTS }
        : step),
    } : state));

    try {
      const response = await fetchWithTimeout(`${apiBase}/api/process/${workflow}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: currentProjectId,
          workflow,
          target_language: options?.targetLanguage,
          voice: options?.voice,
          stt_provider: options?.sttProvider ?? 'auto',
          language: options?.transcribeLanguage || null,
          beam_size: options?.beamSize ?? 5,
          tts_provider: options?.ttsProvider ?? 'auto',
          tts_model: options?.ttsModel || null,
          emotion: options?.emotion ?? 'Auto',
          intensity: options?.intensity ?? 70,
          speed: options?.speed ?? 1,
          acting: options?.acting ?? true,
          openai_acting: options?.openaiActing ?? false,
          openai_review: options?.openaiReview ?? false,
          translation_provider: options?.translationProvider ?? 'auto',
          retranslate: Boolean(options?.retranslate),
        }),
      }, 0);

      if (!response.ok) {
        const problem = await response.json().catch(() => ({}));
        throw new Error(problem.detail ?? `Unable to run ${workflow} (HTTP ${response.status})`);
      }

      const payload = await response.json();
      const computedProgress = workflow === 'transcribe' ? 58 : workflow === 'translate' ? 82 : 96;
      // A cancelled transcribe or dub keeps what it finished so the pipeline stops cleanly.
      const transcribeCancelled = workflow === 'transcribe' && Boolean(payload.cancelled || payload.result?.cancelled);
      const dubCancelled = workflow === 'tts' && Boolean(payload.cancelled || payload.result?.cancelled);
      const stepCancelled = transcribeCancelled || dubCancelled;
      if (transcribeCancelled) {
        get().appendLog(`Transcription cancelled — ${payload.result?.segments?.length ?? 0} segments kept.`, 'info');
      } else if (dubCancelled) {
        get().appendLog(`Dubbing cancelled — ${payload.result?.segments?.length ?? 0} line(s) kept. Press Dub to resume where it stopped.`, 'info');
      } else {
        get().appendLog(`${label} complete.`, 'success');
      }
      set((state) => {
        if (state.project.id !== currentProjectId) return state;
        return {
          project: {
            ...state.project,
            id: currentProjectId,
            progress: computedProgress,
            status: 'Ready',
          },
          // Transcribe only succeeds after the backend has separated the audio,
          // so the workflow card and export mix are separated from here on.
          ...(workflow === 'transcribe' ? { separated: true } : {}),
          workflowSteps: state.workflowSteps.map((step) => {
            if (step.id === stepId) {
              return transcribeCancelled
                ? { ...step, status: 'Completed', detail: `Cancelled — ${payload.result?.segments?.length ?? 0} segment(s) kept`, ...NO_DUB_COUNTS }
                : dubCancelled
                  // Not finished: the bar stays where the dub stopped and says how to go on.
                  ? { ...step, status: 'Completed', detail: `Cancelled — ${payload.result?.segments?.length ?? 0} line(s) kept. Press Dub to resume`, ...NO_DUB_COUNTS }
                  : { ...step, status: 'Completed', detail: `${label} complete`, progress: 100, ...NO_DUB_COUNTS };
            }
            if (workflow === 'transcribe' && step.id === 'separate' && step.status !== 'Completed') {
              return { ...step, status: 'Completed', detail: 'Original voice extracted', progress: 100 };
            }
            return step;
          }),
          transcript: workflow === 'transcribe' && Array.isArray(payload.result?.segments)
            ? payload.result.segments.map((segment: any, index: number) => {
              const detectedGender = genderOf(segment.gender);
              return {
                id: segment.id ?? `segment-${index + 1}`,
                speaker: segment.speaker ?? `Speaker ${index + 1}`,
                start: Number(segment.start ?? 0),
                end: Number(segment.end ?? 0),
                text: segment.text ?? '',
                translation: segment.translation ?? '',
                voice: detectedGender === 'Female'
                  ? 'Female Voice B'
                  : detectedGender === 'Male'
                    ? 'Male Voice A'
                    : (options?.voice ?? (index % 2 === 0 ? 'Male Voice A' : 'Female Voice B')),
                color: index % 2 === 0 ? '#38bdf8' : '#a78bfa',
                gender: detectedGender,
                gender_source: segment.gender_source ? String(segment.gender_source) : undefined,
                leak_warning: false,
              };
            })
            : workflow === 'translate' && Array.isArray(payload.translation)
              // Match by segment id: the API returns only the translated lines, so
              // an index-based zip shifts every later line when one is missing.
              ? (() => {
                const byId = new Map<string, string>();
                for (const row of payload.translation as Array<{ id?: string; translation?: string }>) {
                  if (row?.id && row.translation) byId.set(String(row.id), row.translation);
                }
                return state.transcript.map((segment) => ({
                  ...segment,
                  translation: byId.get(String(segment.id)) ?? segment.translation,
                }));
              })()
              : workflow === 'tts' && Array.isArray(payload.result?.timeline)
                // The dub rejoined sentences Whisper had split: the timeline it reports is
                // the one the audio was made from, so the editor shows those blocks.
                ? (payload.result.timeline as Array<Record<string, any>>).map((segment, index) => ({
                  id: String(segment.id ?? `segment-${index + 1}`),
                  speaker: String(segment.speaker ?? `Speaker ${index + 1}`),
                  start: Number(segment.start ?? 0),
                  end: Number(segment.end ?? 0),
                  text: String(segment.text ?? ''),
                  translation: String(segment.translation ?? ''),
                  voice: String(segment.voice ?? options?.voice ?? 'Male Voice A'),
                  color: index % 2 === 0 ? '#38bdf8' : '#a78bfa',
                  gender: genderOf(segment.gender),
                }))
                : workflow === 'tts' && Array.isArray(payload.result?.segments)
                // The dub detected each line's speaker gender: write it back so the
                // Dubbing Track's Male/Female buttons auto-select the detection.
                ? (() => {
                  const byId = new Map<string, 'Male' | 'Female'>();
                  for (const row of payload.result.segments as Array<{ id?: string; gender?: string }>) {
                    if (row?.id && (row.gender === 'Male' || row.gender === 'Female')) {
                      byId.set(String(row.id), row.gender);
                    }
                  }
                  return state.transcript.map((segment) => {
                    const gender = byId.get(String(segment.id));
                    return gender ? { ...segment, gender } : segment;
                  });
                })()
                : state.transcript,
          dubAudioSegments: workflow === 'tts' && Array.isArray(payload.result?.segments)
            ? mapDubAudioSegments(payload.result.segments)
            : state.dubAudioSegments,
        };
      });
      // Transcription re-runs acoustic/ASR vocal-event analysis on the backend.
      if (workflow === 'transcribe' && currentProjectId) {
        void get().refreshVocalEvents();
      }
      // A cancelled transcribe or dub keeps its finished work: the caller stops instead of continuing.
      return { cancelled: stepCancelled, kept: payload.result?.segments?.length ?? 0 };
    } catch (error) {
      // A partial Translate or Dub failure (rate limit, unspeakable line) still
      // persists every finished line on the backend. Pull the saved workspace so
      // Video parts and the Dubbing Track show the real saved counts immediately
      // instead of staying at 0/N until a page reload or dev restart.
      if (currentProjectId && get().project.id === currentProjectId && (workflow === 'tts' || workflow === 'translate')) {
        try {
          const workspace = await readJson<WorkspacePayload>(`/api/projects/${currentProjectId}/workspace`);
          const patch = workspaceToPatch(workspace, get());
          set((state) => (state.project.id === currentProjectId ? {
            transcript: patch.transcript,
            dubAudioSegments: patch.dubAudioSegments,
            dubAudioVersion: state.dubAudioVersion + 1,
          } : state));
        } catch {
          // Backend unreachable; keep the state we have.
        }
      }
      set((state) => (state.project.id === currentProjectId ? {
        project: { ...state.project, status: 'Ready' },
        workflowSteps: state.workflowSteps.map((step) => {
          if (step.id === stepId) {
            return { ...step, status: 'Failed', detail: error instanceof Error ? error.message : 'Workflow failed', ...NO_DUB_COUNTS };
          }
          if (workflow === 'transcribe' && step.id === 'separate' && step.status === 'Active') {
            return { ...step, status: 'Failed', detail: error instanceof Error ? error.message : 'Audio separation failed' };
          }
          return step;
        }),
      } : state));
      throw error;
    } finally {
      activeWorkflowKeys.delete(workflowKey);
    }
  },
  runExport: async (options) => {
    const targetProjectId = options.projectId ?? get().project.id;
    const exportKey = `${targetProjectId}:subtitle`;
    activeWorkflowKeys.add(exportKey);
    set((state) => (state.project.id === targetProjectId ? {
      project: { ...state.project, status: 'Exporting' },
      workflowSteps: state.workflowSteps.map((step) => step.id === 'subtitle'
        ? { ...step, status: 'Active', detail: 'Exporting video...', progress: 88 }
        : step),
    } : state));
    try {
      const response = await fetchWithTimeout(`${apiBase}/api/process/export`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          project_id: targetProjectId,
          workflow: 'export',
          include_subtitles: options.includeSubtitles,
          burn_subtitles: options.burnSubtitles,
          preserve_original_audio: options.preserveOriginalAudio,
          original_audio_volume: options.originalAudioVolume,
          dub_voice_volume: options.dubVoiceVolume ?? 1.0,
          tts_provider: options.ttsProvider ?? 'auto',
          export_mode: options.exportMode,
          export_folder: options.exportFolder,
          output_name: options.outputName ?? null,
          deliver_to_folder: options.deliverToFolder,
          auto_duck: options.autoDuck,
          duck_mode: options.duckMode ?? 'envelope',
          audio_limiter: options.audioLimiter ?? false,
          keep_music: options.keepMusic,
          keep_sfx: options.keepSfx,
          keep_nonverbal: options.keepNonverbal,
          nonverbal_volume: options.nonverbalVolume,
          platform_style: options.platformStyle,
          // The preview and this export read the same normalised design values.
          design: designPayload(useDesignStore.getState()),
        }),
      }, 0);
      if (!response.ok) {
        const problem = await response.json().catch(() => ({}));
        const message = problem.detail ?? `Unable to export subtitles (HTTP ${response.status})`;
        get().appendLog(message, 'error');
        set((state) => (state.project.id === targetProjectId ? {
          project: { ...state.project, status: 'Ready' },
          workflowSteps: state.workflowSteps.map((step) => step.id === 'subtitle'
            ? { ...step, status: 'Failed', detail: message }
            : step),
        } : state));
        throw new Error(message);
      }
      const payload = await response.json();
      const parts: Array<{ index: number; name: string }> = Array.isArray(payload.export?.parts) ? payload.export.parts : [];
      get().appendLog(payload.export?.message ?? 'Export complete.', 'success');
      const fitted = Array.isArray(payload.audio_segments) ? payload.audio_segments : null;
      set((state) => (state.project.id === targetProjectId ? {
        project: { ...state.project, progress: 100, status: 'Ready' },
        dubbedVideoReady: Boolean(payload.export?.video_url),
        exportVersion: state.exportVersion + 1,
        // Export re-fits the clips (trim/speed), so any cached element holds stale audio.
        dubAudioVersion: fitted ? state.dubAudioVersion + 1 : state.dubAudioVersion,
        dubAudioSegments: fitted ? mapDubAudioSegments(fitted) : state.dubAudioSegments,
        exportedParts: parts,
        exportFolder: payload.export?.folder ?? state.exportFolder,
        workflowSteps: state.workflowSteps.map((step) => step.id === 'subtitle'
          ? options.includeSubtitles
            ? { ...step, status: 'Completed', detail: 'Subtitle export ready', progress: 100 }
            : { ...step, status: 'Skipped', detail: 'Subtitle sync disabled by user', progress: 0 }
          : step),
      } : state));
      // Export may refresh a stale vocal-event layer (older analysis without
      // ASR evidence); pull the corrected event list into the UI.
      if (get().project.id === targetProjectId) {
        void get().refreshVocalEvents();
      }
      const exportBust = Date.now();
      return {
        vtt: payload.export?.payload ?? null,
        videoUrl: payload.export?.video_url
          ? `${apiBase}${payload.export.video_url}${payload.export.video_url.includes('?') ? '&' : '?'}v=${exportBust}`
          : null,
        parts,
        folder: payload.export?.folder ?? null,
        files: Array.isArray(payload.export?.files) ? payload.export.files : [],
      };
    } finally {
      activeWorkflowKeys.delete(exportKey);
    }
  },
  clearProject: () => {
    localStorage.removeItem('dubvibe-project');
    localStorage.removeItem('dubvibe-project-id');
    // Only clear project-scoped state; preserve global API keys, models, voice
    // capabilities, Chrome profiles, and translation memory cache.
    set((state) => ({
      project: initialProject,
      transcript: initialSegments,
      dubAudioSegments: [],
      videoChunks: [],
      chunkSeconds: null,
      dubbedVideoReady: false,
      exportVersion: state.exportVersion + 1,
      exportedParts: [],
      defaultExportFolder: null,
      exportFolder: null,
      separated: false,
      vocalEvents: [],
      canUndoOverlaps: false,
      dubAudioVersion: 0,
      mediaLibrary: initialMedia,
      activeTranslateEngine: null,
      activeSeparateEngine: null,
      characters: { speakers: [], characters: {} },
      workflowSteps: initialWorkflowSteps.map((step) => ({ ...step })),
    }));
  },
  refreshChromeProfiles: async () => {
    try {
      const snapshot = await readJson<ChromeProfilesSnapshot>('/api/chrome/profiles');
      set({ chromeProfiles: snapshot });
    } catch {
      // Backend offline: the panel keeps the last list it had.
    }
  },
  selectChromeProfile: async (profileId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/select`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
    });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Unable to select that profile (HTTP ${response.status})`);
    }
    // The answer is the whole snapshot (profiles + selection), so the panel can
    // show the highlight and the new selection in one render.
    if (body.profiles) set({ chromeProfiles: body as ChromeProfilesSnapshot });
    // The Gemini-web engine becomes available with the selection, so the engine
    // picker must re-read the keys or it stays greyed out until a reload.
    await get().refreshVoiceConfig();
    get().appendLog(`Chrome profile selected (${body.selected?.profile_folder ?? profileId}).`, 'success');
  },
  validateChromeProfile: async (profileId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/validate`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
    }, SLOW_REQUEST_TIMEOUT_MS);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Gemini validation failed (HTTP ${response.status})`);
    }
    // Opening the profile changes what Chrome holds open, so re-read the list.
    await get().refreshChromeProfiles();
    await get().refreshVoiceConfig();
    return body as ChromeProfileValidation;
  },
  refreshTranslationCache: async () => {
    try {
      const stats = await readJson<TranslationCacheStats>('/api/translation-cache');
      set({ translationCache: stats });
    } catch {
      // Backend offline; the panel keeps what it had.
    }
  },
  clearTranslationCache: async () => {
    const response = await fetchWithTimeout(`${apiBase}/api/translation-cache/clear`, { method: 'POST' });
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Unable to clear the translation memory (HTTP ${response.status})`);
    }
    set({ translationCache: { entries: body.entries ?? 0, hits: body.hits ?? 0, newest_at: body.newest_at ?? null } });
    get().appendLog(`Translation memory cleared (${body.removed ?? 0} line(s)).`, 'success');
    return Number(body.removed ?? 0);
  },
  loadChromeChats: async (limit = 15) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/chats?limit=${limit}`, undefined, SLOW_REQUEST_TIMEOUT_MS);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Gemini's chat list could not be read (HTTP ${response.status})`);
    }
    return Array.isArray(body.chats) ? (body.chats as string[]) : [];
  },
  setChromeSharedWindow: async (enabled) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/shared-window`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ enabled }),
    }, SLOW_REQUEST_TIMEOUT_MS);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Unable to change the shared window mode (HTTP ${response.status})`);
    }
    if (body.profiles) set({ chromeProfiles: body as ChromeProfilesSnapshot });
    get().appendLog(
      enabled ? 'Shared window on: one Chrome stays open, the tool uses its own tab.' : 'Shared window off.',
      'info',
    );
  },
  chooseChromeAccount: async (profileId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/choose-account`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
    }, SLOW_REQUEST_TIMEOUT_MS);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Google's account chooser could not be opened (HTTP ${response.status})`);
    }
    return body as ChromeProfileValidation;
  },
  openChromeProfileManually: async (profileId) => {
    const response = await fetchWithTimeout(`${apiBase}/api/chrome/profiles/open-manual`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ profile_id: profileId }),
    }, SLOW_REQUEST_TIMEOUT_MS);
    const body = await response.json().catch(() => ({}));
    if (!response.ok) {
      throw new Error(body.detail ?? `Chrome could not be opened (HTTP ${response.status})`);
    }
    return body as ChromeProfileValidation;
  },
  updateDubAudioSegments: (segments) => set((state) => ({
    dubAudioSegments: segments,
    dubAudioVersion: state.dubAudioVersion + 1,
  })),
}));
