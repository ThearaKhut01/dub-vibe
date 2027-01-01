import { useEffect, useMemo, useRef, useState } from 'react';
import {
  AudioLines,
  Clock3,
  Cog,
  Cpu,
  Download,
  Languages,
  Mic,
  Play,
  Pause,
  Scissors,
  Sparkles,
  SplitSquareVertical,
  Video,
  FileVideo,
  CheckCircle2,
  BadgeCheck,
  FolderOpen,
  Save,
  RefreshCw,
  SkipBack,
  SkipForward,
  FilePlus,
  Trash2,
  Wand2,
  Link2,
  RotateCcw,
  Sun,
  Moon,
  ZoomIn,
  ZoomOut,
  ShieldCheck,
  Layers,
  ChevronDown,
  Loader2,
  KeyRound,
  Globe,
  Activity,
  MessageSquare,
  X,
} from 'lucide-react';
import { fetchWithTimeout, useStudioStore, type LocalPickedVideo } from './store/useStudioStore';
import type { QualityReport } from './types';
import { usePreviewLayout } from './store/usePreviewLayout';
import { useDesignStore } from './store/useDesignStore';
import { captionCueAtTime } from './store/useDesignStore';
import { applyTheme, useThemeStore } from './store/useThemeStore';
import { applyZoom, useZoomStore } from './store/useZoomStore';
import { useDragResize } from './hooks/useDragResize';
import ChromeProfilesPanel from './components/ChromeProfilesPanel';
import ApiLiveView from './components/ApiLiveView';
import StorageCleanerPanel from './components/StorageCleanerPanel';
import EdgeWarpPoolPanel from './components/EdgeWarpPoolPanel';
import { DesignBar } from './components/DesignBar';
import { PreviewCanvas, DubbedPreviewFrame } from './components/PreviewCanvas';
import { DubbingTrackEditor } from './components/DubbingTrackEditor';
import { WebGeminiAssistDialog, type WebGeminiApplyRow } from './components/WebGeminiAssistDialog';
import { TimelineEditor } from './components/TimelineEditor';
import { VoxCpmGpuRuntimeCard, VoxCpmOnnxGpuRuntimeCard, VoxCpmStudioModal } from './components/VoxCpmStudioPanel';
import { CoreGatewaySection } from './components/CoreGatewaySection';
import {
  MultiVideoModal,
  extractDroppedVideos,
  fileRelativePath,
  naturalSortVideos,
  videoStem,
  type MultiVideoItem,
} from './components/MultiVideoModal';
import type { ProjectSummary, OverlapProposal, FixOverlapsResponse } from './types';

const toolActions = [
  'Auto Dubbing',
  'Translate',
  'Auto Subtitle',
];

const topActions = [
  { label: 'New Project', icon: FilePlus },
  { label: 'Import Video', icon: FileVideo },
  { label: 'Refresh', icon: RefreshCw },
  { label: 'Save', icon: Save },
  { label: 'Preview', icon: Play },
  { label: 'Export', icon: Download },
  { label: 'Clear', icon: Trash2 },
];

const actionButtons = [
  { label: 'Transcribe', icon: Mic },
  { label: 'Translate', icon: Languages },
  { label: 'Dub', icon: AudioLines },
  { label: 'Subtitle', icon: SplitSquareVertical },
];

const trackLabels = ['Video', 'Original Speech', 'Translation', 'Dubbed Voice', 'Subtitle'];

const apiBaseUrl = import.meta.env.DEV ? '' : 'http://127.0.0.1:8001';
/** The health check answers at once when the service is up; polled every few seconds. */
const HEALTH_TIMEOUT_MS = 8000;
/** Require consecutive failed pings before flipping an already-connected UI to offline. */
const HEALTH_OFFLINE_THRESHOLD = 3;

/** Target languages with their ISO code (the code the capability tables use). */
const TARGET_LANGUAGES: Array<{ name: string; code: string }> = [
  { name: 'Khmer', code: 'km' },
  { name: 'English', code: 'en' },
  { name: 'French', code: 'fr' },
  { name: 'Spanish', code: 'es' },
  { name: 'Chinese', code: 'zh' },
  { name: 'Japanese', code: 'ja' },
  { name: 'Korean', code: 'ko' },
  { name: 'Thai', code: 'th' },
  { name: 'Vietnamese', code: 'vi' },
  { name: 'German', code: 'de' },
  { name: 'Portuguese', code: 'pt' },
  { name: 'Russian', code: 'ru' },
  { name: 'Arabic', code: 'ar' },
  { name: 'Hindi', code: 'hi' },
  { name: 'Indonesian', code: 'id' },
];

/** Engine order used when the engine is "Auto" (mirrors tts_service.QUALITY_ORDER). */
const VOICE_ENGINE_ORDER = ['gemini', 'openai', 'edge', 'voxcpm2', 'voxcpm_onnx'] as const;

const VOICE_ENGINE_LABELS: Record<string, string> = {
  gemini: 'Google Gemini TTS',
  openai: 'OpenAI TTS',
  edge: 'Edge TTS (fast)',
  edge_warp: 'Edge TTS (WARP)',
  voxcpm2: 'VoxCPM2',
  voxcpm_clone: 'VoxCPM2 Voice Clone',
  voxcpm_onnx: 'VoxCPM2 ONNX 4-bit Fast',
  voxcpm_onnx_clone: 'VoxCPM2 ONNX Voice Clone',
};

/** Map the backend's audio_segments rows to the timeline's dub segments. */
const toDubSegments = (rows: Array<Record<string, unknown>>): import('./types').TimelineSegment[] =>
  rows.map((row, index) => ({
    id: String(row.id ?? `dub-${index + 1}`),
    speaker: String(row.voice ?? 'Dubbed Voice'),
    start: Number(row.start ?? 0),
    end: Number(row.end ?? 0),
    text: String(row.text ?? ''),
    translation: String(row.text ?? ''),
    voice: String(row.voice ?? 'Dubbed Voice'),
    color: '#34d399',
    path: row.path ? String(row.path) : '',
    ...(row.gender === 'Male' || row.gender === 'Female' ? { gender: row.gender } : {}),
  }));

function App() {
  const fileInputRef = useRef<HTMLInputElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const dubbedVideoRef = useRef<HTMLVideoElement>(null);
  const {
    project,
    projectList,
    providers,
    edgeWarpStatus,
    edgeWarpStatusLoading,
    refreshEdgeWarpStatus,
    transcript,
    dubAudioSegments,
    videoChunks,
    chunkSeconds,
    dubbedVideoReady,
    mediaVersion,
    exportVersion,
    dubAudioVersion,
    exportedParts,
    defaultExportFolder,
    exportFolder,
    separated,
    vocalEvents,
    refreshVocalEvents,
    setVocalEventAction,
    processingLog,
    workflowSteps,
    activeTool,
    setActiveTool,
    setProjectName,
    appendLog,
    clearLog,
    hydrateStudio,
    refreshProjects,
    switchProject,
    deleteProject,
    clearAllProjects,
    createProject,
    uploadMedia,
    importLocalMedia,
    mergeMedia,
    mergeLocalMedia,
    pickLocalVideos,
    pickLocalFolder,
    runChunk,
    runSeparate,
    runWorkflowStep,
    runExport,
    cutRange,
    clearProject,
    models,
    sensevoiceModel,
    hardware,
    refreshModels,
    downloadModel,
    deleteModel,
    loadModel,
    unloadModel,
    selectModel,
    setSttEngine,
    downloadSenseVoice,
    deleteSenseVoice,
    loadSenseVoice,
    unloadSenseVoice,
    setDevice,
    cancelTranscription,
    cancelDubbing,
    qwenModel,
    downloadQwen,
    deleteQwen,
    demucsModel,
    downloadDemucs,
    deleteDemucs,
    splitterModel,
    selectSplitterEngine,
    importSplitterModels,
    voiceprintModel,
    selectVoiceprintEngine,
    importVoiceprintModel,
    gateways,
    startGateway,
    stopGateway,
    saveGatewayConfig,
    testGateway,
    voxcpmModel,
    downloadVoxcpm,
    deleteVoxcpm,
    voxcpmOnnxModel,
    downloadVoxcpmOnnx,
    deleteVoxcpmOnnx,
    nllbModel,
    downloadNllb,
    deleteNllb,
    genderModel,
    downloadGender,
    deleteGender,
    genderXlsr53Model,
    downloadGenderXlsr53,
    deleteGenderXlsr53,
    selectGenderModel,
    vocalEventsModel,
    downloadVocalEvents,
    deleteVocalEvents,
    activeTranslateEngine,
    activeSeparateEngine,
    cudaPack,
    downloadCudaPack,
    deleteCudaPack,
    patchSegmentLocal,
    updateSegment,
    splitSegment,
    mergeSegmentWithNext,
    mergeSplitSentences,
    deleteSegment,
    providerKeys,
    customApi,
    chromeProfiles,
    voiceCapabilities,
    refreshVoiceConfig,
    setProviderKey,
    removeProviderKey,
    setCustomApi,
    testProvider,
    previewLine,
    characters,
    refreshCharacters,
    saveCharacters,
    updateDubAudioSegments,
    canUndoOverlaps,
    setCanUndoOverlaps,
  } = useStudioStore();
  const [importedFile, setImportedFile] = useState<File | null>(null);
  const [videoUrl, setVideoUrl] = useState('');
  const [notice, setNotice] = useState('');
  const [busy, setBusy] = useState(false);
  const [targetLanguage, setTargetLanguage] = useState(() => localStorage.getItem('dubvibe-target-language') ?? 'Khmer');
  const [selectedVoice, setSelectedVoice] = useState(() => {
    // Auto-detect is the point of pressing START DUBBING: default to Mixed (each
    // line is voiced by its detected speaker gender). 'Male Voice A' was the old
    // pre-detection default, so a stored copy of exactly that counts as unset.
    const stored = localStorage.getItem('dubvibe-voice');
    return stored && stored !== 'Male Voice A' ? stored : 'mixed';
  });
  const [chunkSelection, setChunkSelection] = useState('2');
  const [apiAvailable, setApiAvailable] = useState<boolean | null>(null);
  const [subtitleSync, setSubtitleSync] = useState(() => localStorage.getItem('dubvibe-subtitle-sync') !== 'false');
  const [burnSubtitles, setBurnSubtitles] = useState(() => (
    localStorage.getItem('dubvibe-subtitle-sync') !== 'false'
    && useDesignStore.getState().subtitle.enabled
  ));
  const [preserveOriginalAudio, setPreserveOriginalAudio] = useState(() => localStorage.getItem('dubvibe-preserve-audio') !== 'false');
  const [originalAudioVolume, setOriginalAudioVolume] = useState(() => {
    const saved = Number(localStorage.getItem('dubvibe-original-volume') ?? '0.25');
    return Number.isFinite(saved) && saved >= 0 && saved <= 1 ? saved : 0.25;
  });
  // Separated SFX/music bed ducks to 35% across dialogue so effects and music
  // stay audible under the dub, then recovers to full level in the gaps.
  // 0% mutes the bed for the whole dialogue span; raise/lower to taste.
  const SEPARATED_BED_DEFAULT = 0.35;
  const [separatedBedVolume, setSeparatedBedVolume] = useState(() => {
    const saved = Number(localStorage.getItem('dubvibe-separated-duck-level') ?? SEPARATED_BED_DEFAULT);
    return Number.isFinite(saved) && saved >= 0 && saved <= 1 ? saved : SEPARATED_BED_DEFAULT;
  });
  const [dubVoiceVolume, setDubVoiceVolume] = useState(() => {
    const saved = Number(localStorage.getItem('dubvibe-dub-voice-volume') ?? '1.2');
    return Number.isFinite(saved) && saved >= 0.5 && saved <= 2.5 ? saved : 1.2;
  });
  const [keepNonverbal, setKeepNonverbal] = useState(() => localStorage.getItem('dubvibe-keep-nonverbal') !== 'false');
  const [nonverbalVolume, setNonverbalVolume] = useState(() => {
    const saved = Number(localStorage.getItem('dubvibe-nonverbal-volume') ?? '1');
    return Number.isFinite(saved) && saved >= 0 && saved <= 1 ? saved : 1;
  });
  const [playingStem, setPlayingStem] = useState<'bed' | 'voices' | 'music' | 'sfx' | 'nonverbal' | null>(null);
  const [playingVocalEvent, setPlayingVocalEvent] = useState<string | null>(null);
  const [stemVersion, setStemVersion] = useState(0);
  const stemAudioRef = useRef<HTMLAudioElement | null>(null);
  const [exportFiles, setExportFiles] = useState<{ subtitlesUrl: string | null; videoUrl: string | null } | null>(null);
  const [exportMode, setExportMode] = useState(() => localStorage.getItem('dubvibe-export-mode') ?? 'both');
  const [exportFolderInput, setExportFolderInput] = useState(() => localStorage.getItem('dubvibe-export-folder') ?? '');
  const [pickedFolder, setPickedFolder] = useState<FileSystemDirectoryHandle | null>(null);
  const [autoDuck, setAutoDuck] = useState(() => localStorage.getItem('dubvibe-auto-duck') !== 'false');
  const [duckMode, setDuckMode] = useState<'envelope' | 'sidechain'>(() =>
    localStorage.getItem('dubvibe-duck-mode') === 'sidechain' ? 'sidechain' : 'envelope',
  );
  const [audioLimiter, setAudioLimiter] = useState(() => localStorage.getItem('dubvibe-audio-limiter') === 'true');
  const [keepMusic, setKeepMusic] = useState(() => localStorage.getItem('dubvibe-keep-music') !== 'false');
  const [keepSfx, setKeepSfx] = useState(() => localStorage.getItem('dubvibe-keep-sfx') !== 'false');
  const [showModels, setShowModels] = useState(false);
  const [modelBusy, setModelBusy] = useState<string | null>(null);
  const [nllbConfirm, setNllbConfirm] = useState(false);
  const [voxcpmConfirm, setVoxcpmConfirm] = useState(false);
  const [genderConfirm, setGenderConfirm] = useState(false);
  const [genderXlsr53Confirm, setGenderXlsr53Confirm] = useState(false);
  const [sttProvider, setSttProvider] = useState<'faster-whisper' | 'sensevoice' | '9router' | 'gemini_web2api'>(() => {
    const saved = localStorage.getItem('dubvibe-stt-provider');
    if (saved === 'sensevoice' || saved === '9router' || saved === 'gemini_web2api') return saved;
    return 'faster-whisper';
  });
  // Keep local STT selection in sync with the backend's shared AI Model Manager setting.
  useEffect(() => {
    if (!sensevoiceModel) return;
    setSttProvider((prev) => {
      if (prev === '9router' || prev === 'gemini_web2api') return prev;
      const active: 'faster-whisper' | 'sensevoice' = sensevoiceModel.selected ? 'sensevoice' : 'faster-whisper';
      if (prev !== active) localStorage.setItem('dubvibe-stt-provider', active);
      return active;
    });
  }, [sensevoiceModel?.selected]);
  const [transcribeLanguage, setTranscribeLanguage] = useState(() => localStorage.getItem('dubvibe-transcribe-language') ?? '');
  const [beamSize, setBeamSize] = useState(() => Number(localStorage.getItem('dubvibe-beam-size') ?? 5));
  const [deleteTarget, setDeleteTarget] = useState<ProjectSummary | null>(null);
  const [showClearAllConfirm, setShowClearAllConfirm] = useState(false);
  const [showApiKeys, setShowApiKeys] = useState(false);
  const [showWebGeminiAssist, setShowWebGeminiAssist] = useState(false);
  const [showVoxCpmStudio, setShowVoxCpmStudio] = useState(false);
  const [showMultiVideo, setShowMultiVideo] = useState(false);
  const [multiVideoMode, setMultiVideoMode] = useState<'batch' | 'merge'>('batch');
  const [multiVideoItems, setMultiVideoItems] = useState<MultiVideoItem[]>([]);
  const [batchRunning, setBatchRunning] = useState(false);
  const [batchStopRequested, setBatchStopRequested] = useState(false);
  const batchStopRef = useRef(false);
  const [mergeBusy, setMergeBusy] = useState(false);
  const [pickerBusy, setPickerBusy] = useState(false);
  const [importBusy, setImportBusy] = useState(false);
  const [batchAutoExport, setBatchAutoExport] = useState(() => localStorage.getItem('dubvibe-batch-auto-export') !== 'false');
  const [batchOutputFolder, setBatchOutputFolder] = useState(() => localStorage.getItem('dubvibe-batch-export-folder') ?? '');
  const [batchPickedFolder, setBatchPickedFolder] = useState<FileSystemDirectoryHandle | null>(null);
  const [mergeProjectName, setMergeProjectName] = useState('');
  const [autoDubAfterMerge, setAutoDubAfterMerge] = useState(false);
  const [windowDragActive, setWindowDragActive] = useState(false);
  const dragDepthRef = useRef(0);
  const folderInputRef = useRef<HTMLInputElement | null>(null);
  const [showImportMenu, setShowImportMenu] = useState(false);
  const importMenuRef = useRef<HTMLDivElement | null>(null);

  useEffect(() => {
    if (!showImportMenu) return;
    const onPointerDown = (event: MouseEvent) => {
      if (importMenuRef.current && !importMenuRef.current.contains(event.target as Node)) {
        setShowImportMenu(false);
      }
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape') setShowImportMenu(false);
    };
    window.addEventListener('mousedown', onPointerDown);
    window.addEventListener('keydown', onKeyDown);
    return () => {
      window.removeEventListener('mousedown', onPointerDown);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [showImportMenu]);
  // The API modal holds the single keys, the Chrome profiles and the live view.
  const [apiSettingsTab, setApiSettingsTab] = useState<'keys' | 'chrome' | 'live'>('keys');
  const [geminiKeyInput, setGeminiKeyInput] = useState('');
  const [openaiKeyInput, setOpenaiKeyInput] = useState('');
  const [codecraftKeyInput, setCodecraftKeyInput] = useState('');
  const [customBaseUrl, setCustomBaseUrl] = useState('');
  const [customModel, setCustomModel] = useState('');
  const [customKeyInput, setCustomKeyInput] = useState('');
  const [keyTestMessage, setKeyTestMessage] = useState('');
  const [keyBusy, setKeyBusy] = useState<string | null>(null);
  const [ttsProvider, setTtsProvider] = useState(() => localStorage.getItem('dubvibe-tts-provider') ?? 'auto');
  const [translationProvider, setTranslationProvider] = useState(() => localStorage.getItem('dubvibe-translation-provider') ?? 'auto');
  // One-shot: ignore the saved translations and the cache for the next run.
  const [retranslateAll, setRetranslateAll] = useState(false);
  const [quality, setQuality] = useState<QualityReport | null>(null);
  const [qualityBusy, setQualityBusy] = useState(false);
  const { translationCache, refreshTranslationCache, clearTranslationCache } = useStudioStore();

  useEffect(() => {
    void refreshTranslationCache();
  }, [refreshTranslationCache]);
  const [ttsModel, setTtsModel] = useState(() => localStorage.getItem('dubvibe-tts-model') ?? '');
  const [geminiModels, setGeminiModels] = useState<string[]>(() => {
    try { return JSON.parse(localStorage.getItem('dubvibe-gemini-models') ?? '[]'); } catch { return []; }
  });
  const [voiceEmotion, setVoiceEmotion] = useState(() => localStorage.getItem('dubvibe-emotion') ?? 'Auto');
  const [voiceIntensity, setVoiceIntensity] = useState(() => Number(localStorage.getItem('dubvibe-voice-intensity') ?? 70));
  const [voiceSpeed, setVoiceSpeed] = useState(() => {
    const saved = Number(localStorage.getItem('dubvibe-voice-speed') ?? 1);
    return Number.isFinite(saved) && saved >= 0.5 && saved <= 1 ? saved : 1;
  });
  const [actingEnabled, setActingEnabled] = useState(() => localStorage.getItem('dubvibe-acting') !== 'false');
  const [openaiActing, setOpenaiActing] = useState(() => localStorage.getItem('dubvibe-openai-acting') === 'true');
  const [openaiReview, setOpenaiReview] = useState(() => localStorage.getItem('dubvibe-openai-review') === 'true');
  const [previewText, setPreviewText] = useState('');
  const [previewAudio, setPreviewAudio] = useState('');
  const [previewBusy, setPreviewBusy] = useState(false);
  const [charEdits, setCharEdits] = useState<Record<string, { provider?: string; voice?: string }>>({});
  const transcribing = workflowSteps.some((step) => step.id === 'transcribe' && step.status === 'Active');

  // EDIT MODE: timeline segment editing
  const [editingSegmentId, setEditingSegmentId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState<{ text: string; translation: string; start: number; end: number } | null>(null);
  const [cutBusy, setCutBusy] = useState(false);

  // Auto-Fix Speech Overlaps state
  const [fixOverlapsState, setFixOverlapsState] = useState<'idle' | 'analyzing' | 'preview' | 'applying'>('idle');
  const [fixProposals, setFixProposals] = useState<OverlapProposal[]>([]);
  const [fixError, setFixError] = useState<string | null>(null);
    const [fixOverlapsFound, setFixOverlapsFound] = useState(0);

  const openSegmentEditor = (segmentId: string) => {
    const fresh = useStudioStore.getState().transcript.find((item) => item.id === segmentId);
    setEditingSegmentId(segmentId);
    if (fresh) setEditDraft({ text: fresh.text, translation: fresh.translation, start: fresh.start, end: fresh.end });
  };

  const handleSaveSegmentEdit = async () => {
    if (!editingSegmentId || !editDraft) return;
    try {
      await updateSegment(project.id, editingSegmentId, { ...editDraft });
      setNotice('Segment saved.');
      setEditingSegmentId(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not save the segment.');
    }
  };

  const handleSplitSegmentEdit = async () => {
    if (!editingSegmentId || !editDraft) return;
    try {
      await splitSegment(project.id, editingSegmentId, (editDraft.start + editDraft.end) / 2);
      setNotice('Segment split. Re-dub to generate audio for both halves.');
      setEditingSegmentId(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not split the segment.');
    }
  };

  const handleMergeSegmentEdit = async () => {
    if (!editingSegmentId) return;
    try {
      await mergeSegmentWithNext(project.id, editingSegmentId);
      setNotice('Segments merged. Re-dub to regenerate the audio.');
      setEditingSegmentId(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not merge the segments.');
    }
  };

  // Whisper splits one sentence across two blocks ("…giving him an" + "ominous aura.");
  // this rejoins them for a project that was transcribed before that rule existed.
  const handleMergeSplitSentences = async () => {
    if (!project.id) return;
    setBusy(true);
    try {
      const merged = await mergeSplitSentences(project.id);
      setNotice(merged > 0
        ? `${merged} split sentence${merged === 1 ? '' : 's'} rejoined. Press Dub to regenerate the audio.`
        : 'No split sentences to rejoin.');
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not rejoin the split sentences.');
    } finally {
      setBusy(false);
    }
  };

  const handleDeleteSegmentEdit = async () => {
    if (!editingSegmentId) return;
    try {
      await deleteSegment(project.id, editingSegmentId);
      setNotice('Segment deleted. Re-dub any affected lines.');
      setEditingSegmentId(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not delete the segment.');
    }
  };

  const editingSegment = editingSegmentId ? transcript.find((segment) => segment.id === editingSegmentId) : null;
  const canMergeEditing = editingSegment
    ? transcript.findIndex((segment) => segment.id === editingSegment.id) + 1 < transcript.length
    : false;

  // CapCut Timeline States
  const [currentTime, setCurrentTime] = useState(0);
  const [videoDuration, setVideoDuration] = useState(0);
  const [isPlaying, setIsPlaying] = useState(false);
  const [ocrBusy, setOcrBusy] = useState(false);
  const [ocrExtracting, setOcrExtracting] = useState(false);
  const [ocrMessage, setOcrMessage] = useState<string | null>(null);
  const [dubbedTime, setDubbedTime] = useState(0);
  const [dubbedDuration, setDubbedDuration] = useState(0);
  const [dubbedPlaying, setDubbedPlaying] = useState(false);
  const [selectedSegmentId, setSelectedSegmentId] = useState<string | null>(null);
  const [isRefreshing, setIsRefreshing] = useState(false);
  const logScrollRef = useRef<HTMLDivElement>(null);
  const [trackStates, setTrackStates] = useState<Record<string, { muted: boolean; hidden: boolean; locked: boolean }>>({
    'Video': { muted: false, hidden: false, locked: false },
    'Original Speech': { muted: false, hidden: false, locked: false },
    'Translation': { muted: false, hidden: false, locked: false },
    'Dubbed Voice': { muted: false, hidden: false, locked: false },
    'Subtitle': { muted: false, hidden: false, locked: false },
  });

  // --- OCR box preview: read the frame under the user's rectangle -----------
  // One request, one frame: the user drags the box, presses Test OCR, and sees
  // the text before any full-video run. The box is saved on the project too.
  const testOcr = async () => {
    if (!project.id) {
      setOcrMessage('Import a video first.');
      return;
    }
    const box = useDesignStore.getState().ocrBox;
    setOcrBusy(true);
    setOcrMessage(null);
    try {
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/ocr/test`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          time: currentTime,
          box: { x: box.x, y: box.y, w: box.w, h: box.h },
          // The transcription picker is the user's own statement of what the
          // source says; when empty the backend uses the project's language.
          ...(transcribeLanguage ? { source_language: transcribeLanguage } : {}),
        }),
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        setOcrMessage(payload?.detail ?? `OCR failed (HTTP ${response.status}).`);
        return;
      }
      const text = String(payload?.text ?? '').trim();
      const score = Number(payload?.score ?? 0);
      setOcrMessage(text
        ? `${text}  (${Math.round(score * 100)}%)`
        : 'No text found in the box — move or resize it.');
    } catch (error) {
      setOcrMessage(error instanceof Error ? error.message : 'OCR request failed.');
    } finally {
      setOcrBusy(false);
    }
  };

  // --- OCR full pass: turn the box into a real transcript -------------------
  // Reads the box across the whole video, groups identical consecutive frames
  // into cues, and replaces the transcript so Translate/Voice run unchanged.
  const extractOcr = async () => {
    if (!project.id) {
      setOcrMessage('Import a video first.');
      return;
    }
    if (transcript.length && !window.confirm(
      `Replace the current ${transcript.length}-line transcript with text read from the video?`,
    )) {
      return;
    }
    const box = useDesignStore.getState().ocrBox;
    setOcrExtracting(true);
    setOcrMessage(null);
    setNotice('Reading burned-in subtitles… this can take a few minutes.');
    try {
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/ocr/extract`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          box: { x: box.x, y: box.y, w: box.w, h: box.h },
          fps: 1,
          ...(transcribeLanguage ? { source_language: transcribeLanguage } : {}),
        }),
      });
      const payload = await response.json().catch(() => null);
      if (!response.ok) {
        setOcrMessage(payload?.detail ?? `OCR failed (HTTP ${response.status}).`);
        return;
      }
      const count = Number(payload?.count ?? 0);
      if (!count) {
        setOcrMessage('No burned-in text found in the box — move or resize it.');
        return;
      }
      await switchProject(project.id);
      setOcrMessage(`${count} subtitle lines added. Translate them next.`);
      setNotice(`OCR added ${count} lines. Run Translate to dub them.`);
    } catch (error) {
      setOcrMessage(error instanceof Error ? error.message : 'OCR extraction failed.');
    } finally {
      setOcrExtracting(false);
    }
  };

  // --- Preview layout (persisted): one row shared by both players ----------
  const {
    height: previewHeight,
    share: previewShare,
    size: previewSize,
    syncPlayback,
    applySize,
    bumpHeight,
    bumpShare,
    setShare,
    setSyncPlayback,
    fitToViewport,
    reset: resetPreviewLayout,
  } = usePreviewLayout();
  const previewRowRef = useRef<HTMLDivElement>(null);
  // The Dubbing Track may grow to the Workflow panel's height, never past it.
  const workflowCardRef = useRef<HTMLDivElement>(null);
  const [workflowCardHeight, setWorkflowCardHeight] = useState(0);
  // Only one player may drive the other; otherwise every timeupdate would pull
  // the other one back and the pair would jitter.
  const syncMasterRef = useRef<'source' | 'dubbed'>('source');
  const rowResize = useDragResize({ onDelta: (_deltaX, deltaY) => bumpHeight(deltaY) });
  const columnResize = useDragResize({
    onDelta: (deltaX) => {
      const width = previewRowRef.current?.getBoundingClientRect().width ?? 0;
      if (width > 0) bumpShare(deltaX / width);
    },
  });

  const measureWorkflowCard = () => {
    const element = workflowCardRef.current;
    if (!element) return;
    setWorkflowCardHeight(Math.round(element.getBoundingClientRect().height));
  };

  useEffect(() => {
    const element = workflowCardRef.current;
    if (!element) return;
    measureWorkflowCard();
    const observer = new ResizeObserver(measureWorkflowCard);
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // A row taller than 70% of the window (after a resize, or restored from a
  // larger screen) would push the timeline out of reach.
  useEffect(() => {
    fitToViewport();
  }, [fitToViewport]);

  useEffect(() => {
    const onWindowResize = () => fitToViewport();
    window.addEventListener('resize', onWindowResize);
    return () => window.removeEventListener('resize', onWindowResize);
  }, [fitToViewport]);

  const toggleSyncPlayback = () => {
    const next = !syncPlayback;
    setSyncPlayback(next);
    if (!next) return;
    // Align immediately, so turning sync on never causes an audible jump.
    const source = videoRef.current;
    const dubbed = dubbedVideoRef.current;
    if (!source || !dubbed) return;
    const master = !source.paused || dubbed.paused ? 'source' : 'dubbed';
    syncMasterRef.current = master;
    const time = master === 'source' ? source.currentTime : dubbed.currentTime;
    if (Math.abs(dubbed.currentTime - time) > 0.2) dubbed.currentTime = time;
    if (Math.abs(source.currentTime - time) > 0.2) source.currentTime = time;
    if (master === 'source' && !source.paused && dubbed.paused) void dubbed.play().catch(() => { });
    if (master === 'dubbed' && !dubbed.paused && source.paused) void source.play().catch(() => { });
  };

  // The cue under the playhead: with a words-per-cue setting (or One Word style)
  // the line advances chunk by chunk while it plays, exactly as the burned ASS file does.
  const captionEnabled = useDesignStore((state) => state.subtitle.enabled);
  const wordsPerCue = useDesignStore((state) => state.subtitle.wordsPerLine);
  const captionStyle = useDesignStore((state) => state.subtitle.style ?? 'default');
  // Keep DesignBar's Caption switch and the Workflow "Burn captions into video"
  // checkbox synchronized so toggling Caption (or picking a style like Karaoke)
  // immediately takes effect on Export without hunting for a second checkbox.
  const prevCaptionEnabledRef = useRef(captionEnabled);
  useEffect(() => {
    if (prevCaptionEnabledRef.current === captionEnabled) return;
    prevCaptionEnabledRef.current = captionEnabled;
    if (captionEnabled) {
      setSubtitleSync(true);
      localStorage.setItem('dubvibe-subtitle-sync', 'true');
      setBurnSubtitles(true);
      localStorage.setItem('dubvibe-burn-subtitles', 'true');
    } else {
      setBurnSubtitles(false);
      localStorage.setItem('dubvibe-burn-subtitles', 'false');
    }
    setExportFiles(null);
  }, [captionEnabled]);
  const activeCaptionCue = useMemo(() => {
    const dubById = new Map(dubAudioSegments.map((seg) => [seg.id, seg]));
    const timed = transcript.map((segment) => {
      const dub = dubById.get(segment.id);
      return {
        text: segment.translation || segment.text || '',
        start: dub ? dub.start : segment.start,
        end: dub ? dub.end : segment.end,
      };
    });
    const line = timed.find((segment) => currentTime >= segment.start && currentTime < segment.end);
    if (!line) return { text: '', progress: 0, cueKey: 'none' };
    return captionCueAtTime(
      line.text,
      wordsPerCue, captionStyle, currentTime, line.start, line.end,
    );
  }, [transcript, dubAudioSegments, currentTime, wordsPerCue, captionStyle]);
  const activeTranslation = activeCaptionCue.text;

  // The canvas platform select is the frame the user sees, and therefore the
  // frame the export makes: there is no second Platform style control any more.
  const designPlatform = useDesignStore((state) => state.platform);

  // Light/dark: the attribute is what theme-light.css keys on.
  const theme = useThemeStore((state) => state.theme);
  const toggleTheme = useThemeStore((state) => state.toggle);
  useEffect(() => {
    applyTheme(theme);
  }, [theme]);

  // Page zoom: one CSS variable scales #root (see index.css).
  const zoom = useZoomStore((state) => state.zoom);
  const zoomIn = useZoomStore((state) => state.zoomIn);
  const zoomOut = useZoomStore((state) => state.zoomOut);
  const resetZoom = useZoomStore((state) => state.reset);
  useEffect(() => {
    applyZoom(zoom);
  }, [zoom]);

  // One frame ratio for both previews. Seeded from the project's stored media
  // resolution (so it is right before any metadata arrives), then refined by the
  // source video itself.
  const [sourceAspect, setSourceAspect] = useState(16 / 9);
  useEffect(() => {
    const resolution = project.mediaResolution;
    if (!resolution) return;
    const [width, height] = resolution.split('x').map(Number);
    if (Number.isFinite(width) && Number.isFinite(height) && width > 0 && height > 0) {
      setSourceAspect(width / height);
    }
  }, [project.mediaResolution]);

  const projectDurationSeconds = useMemo(() => {
    if (videoDuration && videoDuration > 0) return videoDuration;
    const [hours, minutes, seconds] = project.duration.split(':').map(Number);
    const parsed = (hours || 0) * 3600 + (minutes || 0) * 60 + (seconds || 0);
    const maxEnd = Math.max(0, ...transcript.map((s) => s.end), ...dubAudioSegments.map((s) => s.end));
    return Math.max(1, parsed, maxEnd);
  }, [videoDuration, project.duration, transcript, dubAudioSegments]);

  const handleRefresh = async () => {
    setIsRefreshing(true);
    setNotice('Refreshing studio state, tools, and timeline...');
    try {
      const healthRes = await fetchWithTimeout(`${apiBaseUrl}/health`, undefined, HEALTH_TIMEOUT_MS).catch(() => null);
      setApiAvailable(healthRes?.ok ?? false);
      await hydrateStudio();
      await refreshVoiceConfig();
      await refreshEdgeWarpStatus();
      setNotice('Studio, AI engines, and timeline refreshed successfully.');
    } catch (err) {
      setNotice(err instanceof Error ? err.message : 'Refresh failed.');
    } finally {
      setTimeout(() => setIsRefreshing(false), 600);
    }
  };

  /** Keep the follower aligned while synced playback is on. */
  const alignOtherPlayer = (origin: 'source' | 'dubbed', time: number) => {
    if (!syncPlayback || syncMasterRef.current !== origin) return;
    const other = origin === 'source' ? dubbedVideoRef.current : videoRef.current;
    if (!other) return;
    // A fraction of a second is inaudible; correcting every frame would stutter.
    if (Math.abs(other.currentTime - time) > 0.35) {
      other.currentTime = Math.max(0, Math.min(time, other.duration || time));
    }
  };

  const seekTo = (time: number) => {
    const clamped = Math.max(0, Math.min(time, projectDurationSeconds));
    setCurrentTime(clamped);
    if (videoRef.current) {
      videoRef.current.currentTime = clamped;
    }
    if (syncPlayback && dubbedVideoRef.current) {
      syncMasterRef.current = 'source';
      const dubbed = dubbedVideoRef.current;
      dubbed.currentTime = Math.max(0, Math.min(clamped, dubbed.duration || clamped));
    }
  };

  const togglePlay = () => {
    if (!videoRef.current) {
      setNotice('Import a video first to play.');
      return;
    }
    syncMasterRef.current = 'source';
    if (videoRef.current.paused) {
      videoRef.current.play().catch(console.error);
    } else {
      videoRef.current.pause();
    }
  };

  const toggleDubbedPlay = () => {
    const video = dubbedVideoRef.current;
    if (!video) return;
    syncMasterRef.current = 'dubbed';
    if (video.paused) {
      void video.play().catch(() => { });
    } else {
      video.pause();
    }
  };

  const skipVideo = (ref: React.RefObject<HTMLVideoElement | null>, delta: number) => {
    const video = ref.current;
    if (!video) return;
    const duration = video.duration || 0;
    const next = Math.max(0, Math.min(duration, video.currentTime + delta));
    video.currentTime = next;
    if (!syncPlayback) return;
    const other = ref === videoRef ? dubbedVideoRef.current : ref === dubbedVideoRef ? videoRef.current : null;
    syncMasterRef.current = ref === videoRef ? 'source' : 'dubbed';
    if (other) other.currentTime = Math.max(0, Math.min(next, other.duration || next));
  };

  // The native play/pause events also fire when the other player is started
  // programmatically, so these handlers only mirror state and alignment — the
  // master is chosen by the button that was actually pressed.
  const handleSourcePlay = () => {
    setIsPlaying(true);
    if (!syncPlayback) {
      dubbedVideoRef.current?.pause();
      stopPreviewAudio();
      return;
    }
    const source = videoRef.current;
    const dubbed = dubbedVideoRef.current;
    if (!source || !dubbed) return;
    if (Math.abs(dubbed.currentTime - source.currentTime) > 0.25) dubbed.currentTime = source.currentTime;
    if (dubbed.paused) void dubbed.play().catch(() => { });
  };

  const handleSourcePause = () => {
    setIsPlaying(false);
    if (syncPlayback) dubbedVideoRef.current?.pause();
  };

  const handleDubbedPlay = () => {
    setDubbedPlaying(true);
    if (!syncPlayback) {
      videoRef.current?.pause();
      return;
    }
    const source = videoRef.current;
    const dubbed = dubbedVideoRef.current;
    if (!source || !dubbed) return;
    if (Math.abs(source.currentTime - dubbed.currentTime) > 0.25) source.currentTime = dubbed.currentTime;
    if (source.paused) void source.play().catch(() => { });
  };

  const handleDubbedPause = () => {
    setDubbedPlaying(false);
    if (syncPlayback) videoRef.current?.pause();
  };

  const formatTimecode = (seconds: number) => {
    const m = Math.floor(seconds / 60);
    const s = Math.floor(seconds % 60);
    const ms = Math.floor((seconds % 1) * 10);
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}.${ms}`;
  };

  const toggleTrackMute = (trackName: string) => {
    setTrackStates((prev) => ({
      ...prev,
      [trackName]: { ...prev[trackName], muted: !prev[trackName]?.muted },
    }));
  };

  const toggleTrackHide = (trackName: string) => {
    setTrackStates((prev) => ({
      ...prev,
      [trackName]: { ...prev[trackName], hidden: !prev[trackName]?.hidden },
    }));
  };

  const toggleTrackLock = (trackName: string) => {
    setTrackStates((prev) => ({
      ...prev,
      [trackName]: { ...prev[trackName], locked: !prev[trackName]?.locked },
    }));
  };

  const folderPickerSupported = typeof (window as { showDirectoryPicker?: unknown }).showDirectoryPicker === 'function';

  const handlePickFolder = async () => {
    try {
      const picker = (window as unknown as {
        showDirectoryPicker: (options?: { mode?: 'read' | 'readwrite' }) => Promise<FileSystemDirectoryHandle>;
      }).showDirectoryPicker;
      const handle = await picker.call(window, { mode: 'readwrite' });
      setPickedFolder(handle);
      setNotice(`Export folder selected: "${handle.name}". Press Export to write the files there.`);
    } catch {
      // User cancelled the dialog.
    }
  };

  const writeFilesToFolder = async (handle: FileSystemDirectoryHandle, files: Array<{ url: string; name: string }>) => {
    for (const file of files) {
      const response = await fetch(file.url);
      if (!response.ok) throw new Error(`Could not read ${file.name} from the local service.`);
      const writable = await (await handle.getFileHandle(file.name, { create: true })).createWritable();
      await writable.write(await response.blob());
      await writable.close();
    }
  };

  // The Preview player is the untouched source: picture and original audio.
  // Dubbed speech is heard in the "Dubbed preview" player, which plays the
  // exported mix. Keeping the two separate means a preview never stacks the
  // original and the dub on top of each other.
  const stopPreviewAudio = () => {
    const video = videoRef.current;
    if (!video) return;
    video.muted = false;
    video.volume = 1;
  };

  const handleCutRange = async (range: { start: number; end: number }, cutMode: 'remove' | 'keep'): Promise<boolean> => {
    if (!range || !project.id) return false;
    setCutBusy(true);
    setNotice(cutMode === 'remove' ? 'Cutting the selected range from the video…' : 'Trimming the video to the selected range…');
    try {
      const result = await cutRange(range.start, range.end, cutMode);
      setImportedFile(null); // preview falls back to the re-written project media
      seekTo(0);
      setNotice(result.message ?? 'Cut applied.');
      return true;
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Cutting failed.');
      return false;
    } finally {
      setCutBusy(false);
    }
  };

  const handleFixOverlaps = async () => {
    if (!project.id) return;
    setFixOverlapsState('analyzing');
    setFixError(null);
    try {
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/fix-overlaps`, {
        method: 'POST',
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({})) as { detail?: string };
        throw new Error(err.detail ?? `Fix-overlaps failed (HTTP ${response.status})`);
      }
      const data = await response.json() as FixOverlapsResponse;
      setFixProposals(data.proposals);
      setFixOverlapsState('preview');
    } catch (e) {
      setFixError(e instanceof Error ? e.message : 'Unknown error');
      setFixOverlapsState('idle');
    }
  };

  const handleApplyFix = async () => {
    if (!project.id) return;
    setFixOverlapsState('applying');
    try {
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/fix-overlaps/apply`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ proposals: fixProposals }),
      });
      if (!response.ok) {
        const err = await response.json().catch(() => ({})) as { detail?: string };
        throw new Error(err.detail ?? `Apply fix failed (HTTP ${response.status})`);
      }
      const data = await response.json() as {
        applied?: number;
        can_undo?: boolean;
        audio_segments: Array<Record<string, unknown>>;
      };
      updateDubAudioSegments(toDubSegments(data.audio_segments));
      setFixProposals([]);
      // Only the proposals that were actually applied count as fixed.
      setFixOverlapsFound(Number(data.applied ?? 0));
      setCanUndoOverlaps(Boolean(data.can_undo));
      setFixOverlapsState('idle');
    } catch (e) {
      setFixError(e instanceof Error ? e.message : 'Unknown error');
      setFixOverlapsState('idle');
    }
  };

  const handleUndoFix = async () => {
    if (!project.id) return;
    try {
      // The backend kept a copy of the clips it overwrote; restoring them is the
      // only way back, because applying a fix replaces the audio in place.
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/fix-overlaps/undo`, {
        method: 'POST',
      });
      const data = await response.json().catch(() => ({})) as {
        detail?: string;
        audio_segments?: Array<Record<string, unknown>>;
      };
      if (!response.ok) {
        throw new Error(data.detail ?? `Undo failed (HTTP ${response.status})`);
      }
      updateDubAudioSegments(toDubSegments(data.audio_segments ?? []));
      setCanUndoOverlaps(false);
      setFixOverlapsFound(0);
      setNotice('Overlap fixes undone.');
    } catch (e) {
      setFixError(e instanceof Error ? e.message : 'Unknown error');
    }
  };

  useEffect(() => {
    if (!isPlaying) return;
    // Keep the displayed timecode responsive without re-rendering the studio
    // at 60 fps: the timeline paints its own playhead from the video element.
    const interval = window.setInterval(() => {
      const video = videoRef.current;
      if (video) setCurrentTime(video.currentTime);
    }, 120);
    return () => window.clearInterval(interval);
  }, [isPlaying]);

  const hydratedRef = useRef(false);
  useEffect(() => {
    if (apiAvailable && !hydratedRef.current) {
      hydratedRef.current = true;
      void hydrateStudio();
    }
  }, [apiAvailable, hydrateStudio]);

  useEffect(() => {
    let mounted = true;
    let inFlight = false;
    let consecutiveFailures = 0;
    const checkApi = () => {
      if (inFlight) return;
      inFlight = true;
      // Relative in dev (goes through the Vite proxy, so any port works);
      // absolute sidecar address in the packaged app. Skip overlapping ticks
      // and require consecutive failures before marking an active session
      // offline so heavy CPU/disk bursts (e.g. end of audio separation) never
      // flash a false "service is offline" banner.
      void fetchWithTimeout(`${apiBaseUrl}/health`, undefined, HEALTH_TIMEOUT_MS)
        .then((response) => {
          if (!mounted) return;
          if (response.ok) {
            consecutiveFailures = 0;
            setApiAvailable(true);
            return;
          }
          consecutiveFailures += 1;
          setApiAvailable((prev) => (prev === true && consecutiveFailures < HEALTH_OFFLINE_THRESHOLD ? prev : false));
        })
        .catch(() => {
          if (!mounted) return;
          consecutiveFailures += 1;
          setApiAvailable((prev) => (prev === true && consecutiveFailures < HEALTH_OFFLINE_THRESHOLD ? prev : false));
        })
        .finally(() => {
          inFlight = false;
        });
    };
    checkApi();
    const interval = window.setInterval(checkApi, 5000);
    return () => {
      mounted = false;
      window.clearInterval(interval);
    };
  }, []);

  useEffect(() => {
    if (!importedFile) {
      setVideoUrl('');
      return;
    }
    const url = URL.createObjectURL(importedFile);
    setVideoUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [importedFile]);

  useEffect(() => () => {
    if (exportFiles?.subtitlesUrl?.startsWith('blob:')) URL.revokeObjectURL(exportFiles.subtitlesUrl);
  }, [exportFiles]);

  const hasMedia = Boolean(importedFile || project.hasMedia);
  // The engine picker offers a provider when its single saved key exists; the
  // browser engine is "ready" when a Chrome profile is selected instead.
  const engineReady = (provider: 'gemini' | 'openai' | 'codecraft' | 'gemini_web' | 'web_gemini'): boolean =>
    provider === 'web_gemini' ? true : Boolean(providerKeys[provider]?.has_key);
  const engineSuffix = (provider: 'gemini' | 'openai' | 'codecraft' | 'gemini_web' | 'web_gemini'): string => {
    if (provider === 'web_gemini') return ' — Copy/Paste';
    if (provider === 'gemini_web') {
      return providerKeys.gemini_web?.has_key
        ? ' — Chrome profile ready'
        : ' — select a Chrome profile first';
    }
    return providerKeys[provider]?.has_key ? ' — key configured' : ' — add a key in API Settings';
  };
  // mediaVersion busts the browser cache after a cut rewrites the media file.
  const previewUrl = videoUrl || (project.hasMedia && project.id
    ? `${apiBaseUrl}/api/projects/${project.id}/media?v=${mediaVersion}`
    : '');

  const dubbedPreviewUrl = exportFiles?.videoUrl ?? (dubbedVideoReady && project.id
    ? `${apiBaseUrl}/api/projects/${project.id}/export/video?v=${exportVersion}`
    : '');
  useEffect(() => {
    if (!dubbedPreviewUrl) {
      setDubbedTime(0);
      setDubbedDuration(0);
      setDubbedPlaying(false);
    }
  }, [dubbedPreviewUrl]);

  // Keep the processing log scrolled to the newest entry.
  useEffect(() => {
    const element = logScrollRef.current;
    if (element) element.scrollTop = element.scrollHeight;
  }, [processingLog.length]);

  const handleClearProject = () => {
    if (videoUrl && videoUrl.startsWith('blob:')) {
      URL.revokeObjectURL(videoUrl);
    }
    if (exportFiles?.subtitlesUrl?.startsWith('blob:')) {
      URL.revokeObjectURL(exportFiles.subtitlesUrl);
    }
    setImportedFile(null);
    setVideoUrl('');
    setExportFiles(null);
    setCurrentTime(0);
    setVideoDuration(0);
    setIsPlaying(false);
    setSelectedSegmentId(null);
    setEditingSegmentId(null);
    setEditDraft(null);
    setQuality(null);
    setCharEdits({});
    setOcrMessage(null);
    setFixProposals([]);
    setFixError(null);
    setFixOverlapsFound(0);
    setFixOverlapsState('idle');
    stopPreviewAudio();
    if (videoRef.current) {
      videoRef.current.pause();
      videoRef.current.currentTime = 0;
    }
    clearProject();
    setNotice('Project reset. Ready to import a new video.');
  };

  const handleImport = async (file?: File) => {
    if (!file || importBusy) return;
    if (videoUrl && videoUrl.startsWith('blob:')) {
      URL.revokeObjectURL(videoUrl);
    }
    if (exportFiles?.subtitlesUrl?.startsWith('blob:')) {
      URL.revokeObjectURL(exportFiles.subtitlesUrl);
    }
    setCurrentTime(0);
    setVideoDuration(0);
    setIsPlaying(false);
    setSelectedSegmentId(null);
    setExportFiles(null);
    stopPreviewAudio();
    setImportedFile(file);
    setProjectName(file.name.replace(/\.[^.]+$/, ''));
    setImportBusy(true);
    setBusy(true);
    setNotice(`Importing ${file.name}…`);
    try {
      // One studio now: the legacy mode field is kept as 'DUB' for the project
      // record; nothing in the app branches on it any more.
      const projectMode = 'DUB';
      const created = await createProject(file.name.replace(/\.[^.]+$/, ''), projectMode, targetLanguage);
      await uploadMedia(created.id, file, (_pct, detail) => {
        setNotice(detail);
      });
      await refreshProjects();
      setNotice(`${file.name} imported. Ready to transcribe.`);
    } catch (error) {
      console.warn('Project API unavailable', error);
      setNotice(error instanceof Error ? error.message : 'Could not import the video into the local project.');
    } finally {
      setImportBusy(false);
      setBusy(false);
    }
  };

  const handleImportLocal = async (entry: LocalPickedVideo) => {
    if (!entry?.path || importBusy) return;
    resetWorkspaceUi();
    const stem = videoStem(entry.name);
    setProjectName(stem);
    setImportBusy(true);
    setBusy(true);
    setNotice(`Importing ${entry.name}…`);
    try {
      const created = await createProject(stem, 'DUB', targetLanguage);
      await importLocalMedia(created.id, entry.path, entry.name);
      await refreshProjects();
      setNotice(`${entry.name} imported. Ready to transcribe.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not import the selected local video.');
    } finally {
      setImportBusy(false);
      setBusy(false);
    }
  };

  const enqueueMultiVideos = (files: File[], folderLabel?: string | null) => {
    const sorted = naturalSortVideos(files);
    if (!sorted.length) {
      setNotice('No supported video files (.mp4, .mov, .mkv, .webm, .avi, .m4v) were found.');
      return;
    }
    setMultiVideoItems((prev) => {
      const seen = new Set(prev.map((item) => `${item.relativePath}|${item.size}`));
      const appended: MultiVideoItem[] = [];
      for (const file of sorted) {
        const rel = fileRelativePath(file);
        const sig = `${rel}|${file.size}`;
        if (seen.has(sig)) continue;
        seen.add(sig);
        appended.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          name: file.name,
          size: file.size,
          file,
          relativePath: rel,
          status: 'queued',
        });
      }
      return [...prev, ...appended];
    });
    setMergeProjectName((prev) => {
      if (prev.trim()) return prev;
      if (folderLabel && folderLabel.trim()) return folderLabel.trim();
      return `${videoStem(sorted[0].name)} (${sorted.length} parts)`;
    });
    setShowMultiVideo(true);
    setNotice(`Added ${sorted.length} video${sorted.length === 1 ? '' : 's'} to Multi-Video Dub.`);
  };

  const enqueueLocalMultiVideos = (entries: LocalPickedVideo[], folderLabel?: string | null) => {
    if (!entries.length) {
      setNotice('No supported video files (.mp4, .mov, .mkv, .webm, .avi, .m4v) were found in that folder.');
      return;
    }
    setMultiVideoItems((prev) => {
      const seen = new Set(prev.map((item) => item.localPath || `${item.relativePath}|${item.size}`));
      const appended: MultiVideoItem[] = [];
      for (const entry of entries) {
        const sig = entry.path || `${entry.relative_path}|${entry.size}`;
        if (seen.has(sig)) continue;
        seen.add(sig);
        appended.push({
          id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
          name: entry.name,
          size: entry.size,
          localPath: entry.path,
          relativePath: entry.relative_path || entry.name,
          status: 'queued',
        });
      }
      return [...prev, ...appended];
    });
    setMergeProjectName((prev) => {
      if (prev.trim()) return prev;
      if (folderLabel && folderLabel.trim()) return folderLabel.trim();
      return `${videoStem(entries[0].name)} (${entries.length} parts)`;
    });
    setShowMultiVideo(true);
    setNotice(`Added ${entries.length} video${entries.length === 1 ? '' : 's'} to Multi-Video Dub.`);
  };

  const openVideoPicker = async (options?: { singleOnly?: boolean; forceQueue?: boolean }) => {
    const singleOnly = Boolean(options?.singleOnly);
    const forceQueue = Boolean(options?.forceQueue);
    if (pickerBusy) return;
    if (apiAvailable !== true) {
      fileInputRef.current?.click();
      return;
    }
    setPickerBusy(true);
    try {
      const picked = await pickLocalVideos(!singleOnly);
      if (picked.cancelled || !picked.files.length) return;
      if (!forceQueue && (singleOnly || (picked.files.length === 1 && !showMultiVideo))) {
        await handleImportLocal(picked.files[0]);
        return;
      }
      enqueueLocalMultiVideos(picked.files, null);
    } catch {
      fileInputRef.current?.click();
    } finally {
      setPickerBusy(false);
    }
  };

  const openFolderPicker = async () => {
    if (pickerBusy) return;
    if (apiAvailable !== true) {
      folderInputRef.current?.click();
      return;
    }
    setPickerBusy(true);
    try {
      const picked = await pickLocalFolder();
      if (picked.cancelled) return;
      enqueueLocalMultiVideos(picked.files, picked.folder_name);
    } catch {
      folderInputRef.current?.click();
    } finally {
      setPickerBusy(false);
    }
  };

  const handleFileSelection = (fileList: FileList | null) => {
    const files = Array.from(fileList ?? []);
    if (!files.length) return;
    if (files.length === 1) {
      void handleImport(files[0]);
      return;
    }
    enqueueMultiVideos(files, null);
  };

  const handleFolderSelection = (fileList: FileList | null) => {
    const files = Array.from(fileList ?? []);
    if (!files.length) return;
    const firstRel = fileRelativePath(files[0]);
    const folderLabel = firstRel.includes('/') ? firstRel.split('/')[0] : null;
    enqueueMultiVideos(files, folderLabel);
  };

  const handlePickBatchOutputFolder = async () => {
    try {
      const picker = (window as unknown as {
        showDirectoryPicker: (options?: { mode?: 'read' | 'readwrite' }) => Promise<FileSystemDirectoryHandle>;
      }).showDirectoryPicker;
      const handle = await picker.call(window, { mode: 'readwrite' });
      setBatchPickedFolder(handle);
    } catch {
      // User cancelled.
    }
  };

  const updateMultiItem = (id: string, patch: Partial<MultiVideoItem>) => {
    setMultiVideoItems((prev) => prev.map((item) => (item.id === id ? { ...item, ...patch } : item)));
  };

  const moveMultiItem = (id: string, direction: -1 | 1) => {
    setMultiVideoItems((prev) => {
      const idx = prev.findIndex((item) => item.id === id);
      const next = idx + direction;
      if (idx < 0 || next < 0 || next >= prev.length) return prev;
      const copy = [...prev];
      const [moved] = copy.splice(idx, 1);
      copy.splice(next, 0, moved);
      return copy;
    });
  };

  const handleStartBatchDub = async () => {
    if (translationProvider === 'web_gemini') {
      setNotice('Web Gemini Chat is manual copy/paste — select an automated provider (Local Web Gemini, Gemini API, OpenAI, Google Translate) for Batch Queue.');
      return;
    }
    const snapshot = multiVideoItems.filter((item) => item.status === 'queued');
    if (!snapshot.length || batchRunning) return;
    resetWorkspaceUi();
    batchStopRef.current = false;
    setBatchStopRequested(false);
    setBatchRunning(true);
    setBusy(true);
    const voiceOptions = {
      targetLanguage,
      voice: selectedVoice,
      sttProvider,
      transcribeLanguage: transcribeLanguage || undefined,
      beamSize,
      translationProvider,
      retranslate: retranslateAll,
      ttsProvider,
      ttsModel: ttsModel || undefined,
      emotion: voiceEmotion,
      intensity: voiceIntensity,
      speed: voiceSpeed,
      acting: actingEnabled,
      openaiActing,
      openaiReview,
    };

    let completedCount = 0;
    let failedCount = 0;
    try {
      for (const item of snapshot) {
        if (batchStopRef.current) break;
        const stem = videoStem(item.name);
        try {
          updateMultiItem(item.id, { status: 'uploading', progress: 5, progressDetail: `Importing ${item.name}…`, error: undefined });
          const created = await createProject(stem, 'DUB', targetLanguage);
          updateMultiItem(item.id, { projectId: created.id });
          if (item.localPath) {
            await importLocalMedia(created.id, item.localPath, item.name);
          } else if (item.file) {
            await uploadMedia(created.id, item.file, (pct, detail) => {
              updateMultiItem(item.id, { progress: pct, progressDetail: detail });
            });
          } else {
            throw new Error('Video source missing from queue item.');
          }
          updateMultiItem(item.id, { progress: undefined, progressDetail: undefined });

          // Audio separation is mandatory before STT, so every batch item
          // extracts the Original voice stem before transcription starts.
          updateMultiItem(item.id, { status: 'separating' });
          stopStemPreview();
          await runSeparate(created.id);
          setStemVersion((value) => value + 1);

          updateMultiItem(item.id, { status: 'transcribing' });
          const transcribed = await runWorkflowStep('transcribe', created.id, voiceOptions);
          if (transcribed.cancelled) {
            throw new Error(`Transcription cancelled (${transcribed.kept} segments kept).`);
          }

          updateMultiItem(item.id, { status: 'translating' });
          await runWorkflowStep('translate', created.id, voiceOptions);

          updateMultiItem(item.id, { status: 'dubbing' });
          const dub = await runWorkflowStep('tts', created.id, voiceOptions);
          if (dub.cancelled) {
            throw new Error(`Dub cancelled (${dub.kept} lines kept).`);
          }

          let exportedFiles: string[] = [];
          let outFolder: string | null = null;
          if (batchAutoExport) {
            updateMultiItem(item.id, { status: 'exporting' });
            const exported = await runExport({
              projectId: created.id,
              outputName: stem,
              includeSubtitles: subtitleSync,
              burnSubtitles: burnSubtitles && subtitleSync,
              preserveOriginalAudio,
              originalAudioVolume: separatedBedVolume,
              dubVoiceVolume,
              ttsProvider,
              exportMode: 'single',
              exportFolder: batchPickedFolder ? null : (batchOutputFolder.trim() || null),
              deliverToFolder: !batchPickedFolder,
              autoDuck,
              duckMode,
              audioLimiter,
              keepMusic,
              keepSfx,
              keepNonverbal,
              nonverbalVolume,
              platformStyle: designPlatform,
            });
            exportedFiles = exported.files;
            outFolder = exported.folder;
            if (batchPickedFolder) {
              const deliverables: Array<{ url: string; name: string }> = [];
              if (exported.videoUrl) deliverables.push({ url: exported.videoUrl, name: `${stem}_dubbed.mp4` });
              if (exported.vtt) {
                deliverables.push({
                  url: `${apiBaseUrl}/api/projects/${created.id}/export/subtitle`,
                  name: `${stem}.vtt`,
                });
              }
              await writeFilesToFolder(batchPickedFolder, deliverables);
              exportedFiles = deliverables.map((d) => d.name);
              outFolder = batchPickedFolder.name;
            }
          }

          completedCount += 1;
          updateMultiItem(item.id, {
            status: 'done',
            exportedFiles,
            exportFolder: outFolder,
          });
        } catch (error) {
          failedCount += 1;
          updateMultiItem(item.id, {
            status: 'failed',
            error: error instanceof Error ? error.message : 'Batch dub failed on this video.',
          });
        }
      }
      await refreshProjects();
      setNotice(
        `Multi-video batch complete: ${completedCount} succeeded`
        + (failedCount ? `, ${failedCount} failed` : '')
        + (batchStopRef.current ? ' (stopped early by user).' : '.'),
      );
    } finally {
      setBatchRunning(false);
      setBatchStopRequested(false);
      setBusy(false);
    }
  };

  const handleRetryFailedBatch = () => {
    setMultiVideoItems((prev) =>
      prev.map((item) => (item.status === 'failed' ? { ...item, status: 'queued', error: undefined } : item)),
    );
  };

  const handleMergeMultiVideos = async () => {
    if (multiVideoItems.length < 2 || mergeBusy || batchRunning) return;
    setMergeBusy(true);
    setImportBusy(true);
    setBusy(true);
    const combinedName = mergeProjectName.trim() || `${videoStem(multiVideoItems[0].name)} (${multiVideoItems.length} parts)`;
    setNotice(`Merging ${multiVideoItems.length} videos into "${combinedName}"…`);
    try {
      resetWorkspaceUi();
      const created = await createProject(combinedName, 'DUB', targetLanguage);
      const allLocal = multiVideoItems.every((item) => Boolean(item.localPath));
      let merged: { mergedCount: number; method: string; duration: string; resolution: string };
      if (allLocal) {
        merged = await mergeLocalMedia(
          created.id,
          multiVideoItems.map((item) => item.localPath!),
        );
      } else {
        const orderedFiles = multiVideoItems.map((item) => item.file).filter((f): f is File => Boolean(f));
        if (orderedFiles.length !== multiVideoItems.length) {
          throw new Error('Cannot mix drag-and-dropped browser files with native local paths in one merge; select all videos from Folder / Add Videos.');
        }
        merged = await mergeMedia(created.id, orderedFiles, (_pct, detail) => {
          setNotice(detail);
        });
      }
      await refreshProjects();
      setShowMultiVideo(false);
      setMultiVideoItems([]);
      setMergeProjectName('');
      setNotice(
        `Merged ${merged.mergedCount} videos (${merged.method === 'copy' ? 'fast copy' : 'normalized'}) · ${merged.duration} · ${merged.resolution}. Original part boundaries saved in Video Parts.`,
      );
      if (autoDubAfterMerge) {
        setMergeBusy(false);
        setImportBusy(false);
        setBusy(false);
        await handleStartDub({ forceStart: true });
        return;
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not merge the selected videos.');
    } finally {
      setMergeBusy(false);
      setImportBusy(false);
      setBusy(false);
    }
  };

  const effectiveOriginalVolume = separated ? separatedBedVolume : originalAudioVolume;

  const stopStemPreview = () => {
    if (stemAudioRef.current) {
      stemAudioRef.current.pause();
      stemAudioRef.current.src = '';
      stemAudioRef.current = null;
    }
    setPlayingStem(null);
    setPlayingVocalEvent(null);
  };

  useEffect(() => () => {
    if (stemAudioRef.current) {
      stemAudioRef.current.pause();
      stemAudioRef.current.src = '';
      stemAudioRef.current = null;
    }
  }, []);

  useEffect(() => {
    stopStemPreview();
  }, [project.id]);

  const toggleStemPreview = (stem: 'bed' | 'voices' | 'music' | 'sfx' | 'nonverbal') => {
    if (!project.id) return;
    if (playingStem === stem) {
      stopStemPreview();
      return;
    }
    stopStemPreview();
    videoRef.current?.pause();
    dubbedVideoRef.current?.pause();
    const audio = new Audio(`${apiBaseUrl}/api/projects/${project.id}/stems/${stem}?v=${stemVersion}`);
    stemAudioRef.current = audio;
    setPlayingStem(stem);
    audio.onended = () => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingStem(null);
      }
    };
    audio.onerror = () => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingStem(null);
      }
      setNotice('Could not play that separated audio stem.');
    };
    void audio.play().catch(() => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingStem(null);
      }
      setNotice('Could not start stem preview playback.');
    });
  };

  const toggleVocalEventPreview = (eventId: string) => {
    if (!project.id) return;
    if (playingVocalEvent === eventId) {
      stopStemPreview();
      return;
    }
    stopStemPreview();
    videoRef.current?.pause();
    dubbedVideoRef.current?.pause();
    const audio = new Audio(`${apiBaseUrl}/api/projects/${project.id}/vocal-events/${encodeURIComponent(eventId)}/audio?v=${stemVersion}`);
    stemAudioRef.current = audio;
    setPlayingVocalEvent(eventId);
    audio.onended = () => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingVocalEvent(null);
      }
    };
    audio.onerror = () => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingVocalEvent(null);
      }
      setNotice('Could not play that vocal event clip.');
    };
    void audio.play().catch(() => {
      if (stemAudioRef.current === audio) {
        stemAudioRef.current = null;
        setPlayingVocalEvent(null);
      }
      setNotice('Could not start vocal event preview playback.');
    });
  };

  const handleVocalEventAction = async (eventId: string, action: 'keep' | 'remove') => {
    try {
      await setVocalEventAction(eventId, action);
      setStemVersion((value) => value + 1);
      setExportFiles(null);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not update that vocal event.');
    }
  };

  const handleExport = async () => {
    if (busy) return;
    if (!hasMedia) {
      setNotice('Import a video before exporting.');
      void openVideoPicker();
      return;
    }
    setBusy(true);
    try {
      const exported = await runExport({
        includeSubtitles: subtitleSync,
        burnSubtitles: burnSubtitles && subtitleSync,
        preserveOriginalAudio,
        originalAudioVolume: effectiveOriginalVolume,
        dubVoiceVolume,
        ttsProvider,
        exportMode: (exportMode as 'single' | 'parts' | 'both'),
        exportFolder: pickedFolder ? null : (exportFolderInput.trim() || defaultExportFolder || null),
        deliverToFolder: !pickedFolder,
        autoDuck,
        duckMode,
        audioLimiter,
        keepMusic,
        keepSfx,
        keepNonverbal,
        nonverbalVolume,
        platformStyle: designPlatform,
      });
      setExportFiles({
        subtitlesUrl: exported.vtt
          ? URL.createObjectURL(new Blob([exported.vtt], { type: 'text/vtt' }))
          : null,
        videoUrl: exported.videoUrl,
      });
      const produced: string[] = [];
      if (exported.videoUrl) produced.push('the combined dubbed MP4');
      if (exported.parts.length) produced.push(`${exported.parts.length} part files`);
      if (exported.vtt) produced.push('the subtitle file');
      if (pickedFolder) {
        // Deliver the generated files straight into the folder the user picked.
        const files: Array<{ url: string; name: string }> = [];
        if (exported.videoUrl) files.push({ url: exported.videoUrl, name: 'dubbed-video.mp4' });
        if (exported.vtt) files.push({ url: `${apiBaseUrl}/api/projects/${project.id}/export/subtitle`, name: 'dubbed-subtitles.vtt' });
        for (const part of exported.parts) {
          files.push({ url: `${apiBaseUrl}/api/projects/${project.id}/export/parts/${part.index}`, name: part.name });
        }
        try {
          await writeFilesToFolder(pickedFolder, files);
          setNotice(`Export complete — ${files.length} file(s) saved to the selected folder "${pickedFolder.name}".`);
        } catch (writeError) {
          setNotice(writeError instanceof Error
            ? `${writeError.message} The files are still available in the export list above.`
            : 'Could not write the files to the selected folder.');
        }
      } else if (exported.folder) {
        setNotice(`Export complete: ${produced.length ? produced.join(', ') : 'no files'} saved to ${exported.folder}`);
      } else {
        setNotice(`Export complete from ${importedFile?.name ?? 'the imported video'}: ${produced.length ? produced.join(', ') : 'nothing — run Dub first'}.`);
      }
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Subtitle export failed.');
    } finally {
      setBusy(false);
    }
  };

  const handleQualityCheck = async () => {
    if (!project.id) return;
    setQualityBusy(true);
    try {
      const response = await fetch(`${apiBaseUrl}/api/projects/${project.id}/quality`);
      const body = await response.json().catch(() => ({}));
      if (!response.ok) throw new Error(body.detail ?? `Quality check failed (HTTP ${response.status})`);
      setQuality(body as QualityReport);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Quality check failed.');
    } finally {
      setQualityBusy(false);
    }
  };

  const openWebGeminiAssist = () => {
    const fresh = useStudioStore.getState();
    if (!fresh.transcript.length) {
      setNotice('No Segments Yet — run Transcribe first.');
      return;
    }
    setShowWebGeminiAssist(true);
  };

  const handleApplyWebGemini = async (rows: WebGeminiApplyRow[], warningsCount: number) => {
    const projectId = useStudioStore.getState().project.id;
    if (!projectId) throw new Error('No active project.');
    await Promise.all(rows.map((row) => updateSegment(projectId, row.segmentId, {
      translation: row.translation,
      leak_warning: row.leakWarning,
    })));
    const state = useStudioStore.getState();
    // Autosave the refreshed track so a reload keeps the pasted translations.
    localStorage.setItem('dubvibe-project', JSON.stringify({
      project: state.project,
      transcript: state.transcript,
      workflowSteps: state.workflowSteps,
    }));
    localStorage.setItem('dubvibe-project-id', state.project.id);
    useStudioStore.setState((current) => ({
      project: { ...current.project, status: 'Ready' },
      workflowSteps: current.workflowSteps.map((step) => step.id === 'translate'
        ? { ...step, status: 'Completed' as const, detail: `Web Gemini Chat applied ${rows.length} line(s)`, progress: 100 }
        : step),
    }));
    const warningText = warningsCount > 0
      ? ` ${warningsCount} mixed-script warning${warningsCount === 1 ? '' : 's'} flagged — check the amber markers.`
      : '';
    appendLog(`Web Gemini Chat applied ${rows.length} line(s).${warningText}`, warningsCount > 0 ? 'info' : 'success');
    setNotice(`Web Gemini Chat applied ${rows.length} line(s).${warningText}`);
    setShowWebGeminiAssist(false);
  };

  const handleWorkflow = async (action: string) => {
    if (busy) return;
    if (action === 'Translate' && translationProvider === 'web_gemini') {
      // Manual copy/paste mode: never start the background translator worker.
      openWebGeminiAssist();
      return;
    }
    if (!hasMedia) {
      setNotice('Import a video before running this step.');
      return;
    }
    if (action === 'Subtitle') {
      await handleExport();
      return;
    }
    const workflow = action === 'Transcribe' ? 'transcribe' : action === 'Translate' ? 'translate' : 'tts';
    setBusy(true);
    try {
      if (workflow === 'transcribe' && !useStudioStore.getState().separated) {
        stopStemPreview();
        await runSeparate();
        setStemVersion((value) => value + 1);
      }
      const result = await runWorkflowStep(workflow, undefined, {
        targetLanguage,
        voice: selectedVoice,
        sttProvider,
        transcribeLanguage: transcribeLanguage || undefined,
        beamSize,
        translationProvider,
        retranslate: retranslateAll,
        ttsProvider,
        ttsModel: ttsModel || undefined,
        emotion: voiceEmotion,
        intensity: voiceIntensity,
        speed: voiceSpeed,
        acting: actingEnabled,
        openaiActing,
        openaiReview,
      });
      setNotice(
        workflow === 'transcribe' && result.cancelled
          ? `Transcription cancelled — ${result.kept} segment(s) kept.`
          : workflow === 'tts' && result.cancelled
            ? `Dub cancelled — ${result.kept} line(s) kept. Press Dub again to resume where it stopped.`
            : `${action} complete.`,
      );
    } catch (error) {
      setNotice(error instanceof Error ? error.message : `${action} failed.`);
    } finally {
      setBusy(false);
    }
  };

  const handleChunk = async () => {
    const seconds = chunkSelection ? Number(chunkSelection) * 60 : null;
    if (!seconds && videoChunks.length === 0) {
      setNotice('Pick a part length (for example 2 minutes) before splitting.');
      return;
    }
    setBusy(true);
    try {
      const payload = await runChunk(seconds);
      setNotice(payload?.message ?? (seconds ? 'Video split into parts.' : 'Video split removed.'));
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not split the video.');
    } finally {
      setBusy(false);
    }
  };

  const handleSeparate = async () => {
    stopStemPreview();
    setBusy(true);
    try {
      const payload = await runSeparate();
      setStemVersion((value) => value + 1);
      setNotice(payload?.message ?? 'Audio separated: original voice removed from the export bed.');
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not separate the audio.');
    } finally {
      setBusy(false);
    }
  };

  const runModelAction = async (key: string, action: () => Promise<void>) => {
    setModelBusy(key);
    try {
      await action();
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Model action failed.');
    } finally {
      setModelBusy(null);
    }
  };

  // Poll model status so download/load progress shows up everywhere — the
  // manager and Provider health. Faster while the manager is open; relaxed when
  // closed so 16 parallel status requests do not saturate the browser's
  // connection pool during heavy audio separation or dubbing.
  useEffect(() => {
    void refreshModels();
    const interval = window.setInterval(() => void refreshModels(), showModels ? 1500 : 10000);
    return () => window.clearInterval(interval);
  }, [showModels]);

  // Provider health live state: model downloads in progress + the pipeline
  // stage currently running, mapped to the provider rows that do the work.
  const activeStep = workflowSteps.find((step) => step.status === 'Active');
  const workingProviderIds = (() => {
    // Audio separation is the workflow card before Transcribe.
    if (activeSeparateEngine === 'demucs' || activeStep?.id === 'separate') return new Set(['demucs']);
    if (!activeStep) return new Set<string>();
    if (activeStep.id === 'transcribe') return new Set(['whisper']);
    if (activeStep.id === 'translate') {
      // The running engine is announced by the backend at the start of the run.
      // Use it when present; otherwise show the engine the user chose.
      const engineRows: Record<string, string> = {
        nllb: 'nllb',
        qwen: 'qwen',
        argos: 'argos_translate',
        google: 'google_translate',
        gemini: 'gemini',
        openai: 'openai',
        codecraft: 'codecraft',
      };
      if (activeTranslateEngine && engineRows[activeTranslateEngine]) {
        return new Set([engineRows[activeTranslateEngine]]);
      }
      if (translationProvider in engineRows) return new Set([engineRows[translationProvider]]);
      return new Set<string>();
    }
    if (activeStep.id === 'voice') {
      if (ttsProvider === 'edge') return new Set(['edge_tts']);
      if (ttsProvider === 'edge_warp') return new Set(['edge_warp']);
      if (ttsProvider === 'voxcpm2' || ttsProvider === 'voxcpm_clone') return new Set(['voxcpm2']);
      if (ttsProvider === 'voxcpm_onnx' || ttsProvider === 'voxcpm_onnx_clone') return new Set(['voxcpm_onnx']);
      if (ttsProvider === 'gemini' || ttsProvider === 'openai') return new Set<string>();
      return new Set(['edge_tts']);
    }
    return new Set<string>();
  })();
  const clampProgress = (value: number) => Math.max(0, Math.min(100, Math.round(Number.isFinite(value) ? value : 0)));
  const downloadingModel = (providerId: string) => {
    if (providerId === 'whisper') {
      return models.find((model) => model.status === 'downloading' || model.status === 'validating') ?? null;
    }
    if (providerId === 'qwen') {
      return qwenModel && (qwenModel.status === 'downloading' || qwenModel.status === 'validating') ? qwenModel : null;
    }
    if (providerId === 'nllb') {
      return nllbModel && (nllbModel.status === 'downloading' || nllbModel.status === 'validating') ? nllbModel : null;
    }
    if (providerId === 'demucs') {
      return demucsModel && (demucsModel.status === 'downloading' || demucsModel.status === 'validating') ? demucsModel : null;
    }
    return null;
  };

  // Per-chunk progress for the Video parts card above the timeline: how many
  // of each chunk's speech segments have dubbed audio already. During the
  // dubbing (voice) step the parts light up one by one: by the exact line count
  // the backend reports, or estimated from the live step progress until the
  // first count arrives.
  const partStats = useMemo(() => {
    const stats = videoChunks.map((chunk, idx) => {
      const start = chunk.start;
      const end = chunk.start + chunk.duration;
      const isLast = idx === videoChunks.length - 1;
      const inRange = (segment: { start: number; end: number }) =>
        segment.start >= start - 1e-6 && (isLast || segment.start < end);
      const speech = transcript.filter(inRange).length;
      const dubbed = dubAudioSegments.filter(inRange).length;
      return { index: chunk.index, start, end, speech, dubbed, cumStart: 0, cumEnd: 0 };
    });
    let cumulative = 0;
    for (const stat of stats) {
      stat.cumStart = cumulative;
      cumulative += stat.speech;
      stat.cumEnd = cumulative;
    }
    return { stats, totalSpeech: cumulative };
  }, [videoChunks, transcript, dubAudioSegments]);

  const dubEstimateLines = activeStep?.id === 'voice' && partStats.totalSpeech > 0
    // Only use exact line counts reported by the backend during an active dub;
    // progress starts at 70% before line 1 is spoken, so never estimate lines from it.
    ? activeStep.segmentsCompleted !== undefined
      ? Math.min(partStats.totalSpeech, activeStep.segmentsTotal
        ? Math.round((activeStep.segmentsCompleted / activeStep.segmentsTotal) * partStats.totalSpeech)
        : activeStep.segmentsCompleted)
      : 0
    : null;

  const partDubbed = (stat: { speech: number; dubbed: number; cumStart: number; cumEnd: number }) => {
    if (stat.speech === 0) return 0;
    if (dubEstimateLines !== null) {
      const live = Math.max(0, Math.min(stat.speech, dubEstimateLines - stat.cumStart));
      return Math.min(stat.speech, Math.max(stat.dubbed, live));
    }
    return Math.min(stat.speech, stat.dubbed);
  };

  const partState = (stat: { speech: number; dubbed: number; cumStart: number; cumEnd: number }): 'complete' | 'processing' | 'pending' | 'no-speech' => {
    if (stat.speech === 0) return 'no-speech';
    const done = partDubbed(stat);
    if (done >= stat.speech) return 'complete';
    if (dubEstimateLines !== null && stat.cumStart < dubEstimateLines) return 'processing';
    return done > 0 ? 'processing' : 'pending';
  };

  const partProgress = (stat: { speech: number; dubbed: number; cumStart: number; cumEnd: number }) => {
    const state = partState(stat);
    if (state === 'complete') return 100;
    if (state === 'no-speech' || state === 'pending') return 0;
    const done = partDubbed(stat);
    return stat.speech > 0 ? Math.min(99, Math.max(5, Math.round((done / stat.speech) * 100))) : 0;
  };

  const completedParts = partStats.stats.filter((stat) => partState(stat) === 'complete').length;
  const totalDubbedLines = partStats.stats.reduce((sum, stat) => sum + partDubbed(stat), 0);

  // Voice provider config (keys status + capability tables). The desktop app
  // starts the Python sidecar in parallel with the UI, so a request issued on
  // mount can land before the API is up. Retry when the health check confirms
  // it is, and keep retrying while the capability table is still empty —
  // otherwise the Voice list stays at "Default voice" for every target
  // language (no Piseth/Sreymom for Khmer).
  useEffect(() => {
    if (apiAvailable !== true) return;
    void refreshVoiceConfig();
  }, [apiAvailable, refreshVoiceConfig]);

  const capabilitiesLoaded = Object.keys(voiceCapabilities).length > 0;
  useEffect(() => {
    if (apiAvailable !== true || capabilitiesLoaded) return;
    // Keep retrying until the table arrives: a single retry can land while the
    // sidecar is still warming up and then never run again.
    const timer = window.setInterval(() => void refreshVoiceConfig(), 5000);
    return () => window.clearInterval(timer);
  }, [apiAvailable, capabilitiesLoaded, refreshVoiceConfig]);
  // Live WARP / local-proxy status for the Edge TTS (WARP) engine. Polls faster
  // while that engine is selected and refreshes immediately on selection.
  useEffect(() => {
    if (apiAvailable !== true) return;
    void refreshEdgeWarpStatus();
    const interval = window.setInterval(
      () => void refreshEdgeWarpStatus(),
      ttsProvider === 'edge_warp' ? 15_000 : 30_000,
    );
    return () => window.clearInterval(interval);
  }, [apiAvailable, ttsProvider, refreshEdgeWarpStatus]);
  // Character list follows the loaded project.
  useEffect(() => { void refreshCharacters(); }, [project.id, refreshCharacters]);

  const handleTestKey = async (provider: string, keyId?: string) => {
    setKeyBusy(keyId ? `${provider}:${keyId}` : provider);
    setKeyTestMessage('');
    try {
      const result = await testProvider(provider, keyId);
      const voiceCount = result.models.length;
      const translationCount = result.translationModels.length;
      const tested = typeof result.tested === 'number' ? result.tested : 0;
      const working = typeof result.working === 'number' ? result.working : 0;
      const failedList = Array.isArray(result.failed) ? result.failed : [];
      const poolSummary = !keyId && tested > 1
        ? ` (${working}/${tested} keys working` + (failedList.length ? `; ${failedList.length} failed` : '') + ')'
        : '';
      if (provider === 'custom') {
        const used = result.model ? ` — answering with ${result.model}` : '';
        setKeyTestMessage(
          translationCount
            ? `custom: connected via the saved endpoint${poolSummary} — ${translationCount} model${translationCount === 1 ? '' : 's'} available${used}`
            : `custom: connected via the saved endpoint${poolSummary}${used}`,
        );
        return;
      }
      setKeyTestMessage(
        `${provider}: connected${poolSummary || ' via the stored key'}`
        + (voiceCount || translationCount
          ? ` — ${voiceCount} TTS model${voiceCount === 1 ? '' : 's'} and `
            + `${translationCount} translation model${translationCount === 1 ? '' : 's'} available`
          : '')
        + (result.model ? ` — answering with ${result.model}` : '')
      );
      if (provider === 'gemini') {
        setGeminiModels(result.models);
        localStorage.setItem('dubvibe-gemini-models', JSON.stringify(result.models));
      }
    } catch (error) {
      setKeyTestMessage(`${provider}: ${error instanceof Error ? error.message : 'connection failed'}`);
    } finally {
      setKeyBusy(null);
    }
  };

  const handleAddKey = async (provider: string, key: string, clearInput?: () => void) => {
    const trimmed = key.trim();
    if (!trimmed) { setKeyTestMessage(`${provider}: enter an API key first`); return; }
    setKeyBusy(provider);
    setKeyTestMessage('');
    try {
      await setProviderKey(provider, trimmed);
      clearInput?.();
      if (provider === 'custom' && !customApi?.configured) {
        setKeyTestMessage('custom: API key added. Enter Base URL and Model, then click Save endpoint to test.');
        return;
      }
      await handleTestKey(provider);
    } catch (error) {
      setKeyTestMessage(`${provider}: ${error instanceof Error ? error.message : 'could not store key'}`);
    } finally {
      setKeyBusy(null);
    }
  };

  const handleRemoveKey = async (provider: string, keyId?: string) => {
    setKeyBusy(keyId ? `${provider}:${keyId}` : provider);
    setKeyTestMessage('');
    try {
      await removeProviderKey(provider, keyId);
    } catch (error) {
      setKeyTestMessage(`${provider}: ${error instanceof Error ? error.message : 'could not remove key'}`);
    } finally {
      setKeyBusy(null);
    }
  };

  const handleSaveCustom = async () => {
    const baseUrl = customBaseUrl.trim();
    const model = customModel.trim();
    if (!baseUrl || !model) {
      setKeyTestMessage('custom: enter both the base URL and the model name');
      return;
    }
    setKeyBusy('custom');
    setKeyTestMessage('');
    try {
      await setCustomApi({ base_url: baseUrl, model });
      // A key is optional: local servers (LM Studio, vLLM, Ollama) take none.
      if (customKeyInput.trim()) await setProviderKey('custom', customKeyInput.trim());
      setCustomKeyInput('');
      await handleTestKey('custom');
    } catch (error) {
      setKeyTestMessage(`custom: ${error instanceof Error ? error.message : 'could not save the configuration'}`);
    } finally {
      setKeyBusy(null);
    }
  };

  const handlePreviewLine = async () => {
    const fallbackLine = transcript.find((segment) => segment.translation)?.translation ?? transcript[0]?.text ?? '';
    const text = previewText.trim() || fallbackLine;
    if (!text) { setNotice('Enter a line to preview (or transcribe a video first).'); return; }
    setPreviewBusy(true);
    try {
      const audio = await previewLine({
        text,
        // Preview the engine that will actually run, with the voice picked for it.
        provider: effectiveVoiceEngine,
        voice: selectedVoice === 'mixed' || selectedVoice === 'auto' ? undefined : selectedVoice,
        model: ttsModel || undefined,
        emotion: voiceEmotion,
        intensity: voiceIntensity,
        speed: voiceSpeed,
        language: targetLanguage,
      });
      setPreviewAudio(audio);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Preview failed.');
    } finally {
      setPreviewBusy(false);
    }
  };

  const languageCodeOf = (language: string): string =>
    TARGET_LANGUAGES.find((entry) => entry.name === language)?.code ?? language.toLowerCase().slice(0, 2);

  const engineHasCredentials = (engine: string): boolean => {
    if (engine === 'gemini') return providerKeys.gemini.has_key;
    if (engine === 'openai') return providerKeys.openai.has_key;
    return true;
  };

  const engineSupportsLanguage = (engine: string, language: string): boolean => {
    const caps = voiceCapabilities[engine];
    if (!caps) return engine === 'edge' || engine === 'edge_warp';
    return caps.languages.includes(languageCodeOf(language));
  };

  // The engine that will actually synthesize this project: the explicit pick, or
  // the first usable engine in quality order (keys + model + language support).
  const effectiveVoiceEngine = useMemo(() => {
    if (ttsProvider !== 'auto') return ttsProvider;
    const usable = VOICE_ENGINE_ORDER.find((engine) => engineHasCredentials(engine)
      && engineSupportsLanguage(engine, targetLanguage)
      && !(engine === 'voxcpm2' && voiceCapabilities.voxcpm2?.installed === false)
      && !(engine === 'voxcpm_onnx' && voiceCapabilities.voxcpm_onnx?.installed === false));
    return usable ?? 'edge';
  }, [ttsProvider, targetLanguage, providerKeys, voiceCapabilities]);

  /** Voices the engine really has for this language — never a hardcoded list. */
  const voiceOptionsFor = (engine: string, language: string): Array<{ id: string; label: string }> => {
    const resolved = engine === 'auto' ? effectiveVoiceEngine : engine;
    if (resolved === 'gemini' || resolved === 'openai') {
      return (voiceCapabilities[resolved]?.voices ?? []).map((voice) => ({ id: voice.id, label: `${voice.id} (${voice.style})` }));
    }
    if (resolved === 'edge' || resolved === 'edge_warp') {
      const byLanguage = voiceCapabilities[resolved]?.voices_by_language ?? voiceCapabilities.edge?.voices_by_language ?? {};
      const voices = byLanguage[language] ?? [];
      if (voices.length > 0) return voices.map((voice) => ({ id: voice.id, label: voice.label }));
      return [{ id: 'auto', label: 'Default voice for this language' }];
    }
    return [{ id: 'auto', label: "The model's own voice (no choice)" }];
  };

  const selectableVoices = voiceOptionsFor(ttsProvider, targetLanguage);
  const canMixVoices = selectableVoices.length > 1;
  const voiceChoiceIsValid = selectedVoice === 'mixed'
    ? canMixVoices
    : selectableVoices.some((voice) => voice.id === selectedVoice);

  // Keep the saved voice valid when the engine or target language changes
  // (e.g. Edge + Khmer has no "Narrator" voice).
  useEffect(() => {
    if (Object.keys(voiceCapabilities).length === 0) return; // capabilities not loaded yet
    if (voiceChoiceIsValid) return;
    const fallback = selectableVoices[0]?.id ?? 'auto';
    setSelectedVoice(fallback);
    localStorage.setItem('dubvibe-voice', fallback);
  }, [voiceChoiceIsValid, selectableVoices, voiceCapabilities]);

  const voiceHint = useMemo(() => {
    const engine = VOICE_ENGINE_LABELS[effectiveVoiceEngine] ?? effectiveVoiceEngine;
    // Name the model that will actually run, so the voice list is explainable.
    const engineWithModel = ttsModel && (effectiveVoiceEngine === 'gemini' || effectiveVoiceEngine === 'openai')
      ? `${engine} · ${ttsModel}`
      : engine;
    if (selectableVoices.length === 0) {
      return `${engineWithModel} has no voices listed for ${targetLanguage}. Test the connection in API Settings.`;
    }
    if (selectableVoices.length === 1) {
      return `${engineWithModel} · ${targetLanguage} — this engine has no voice choice.`;
    }
    return `${selectableVoices.length} voice${selectableVoices.length === 1 ? '' : 's'} available · ${engineWithModel} · ${targetLanguage}`;
  }, [effectiveVoiceEngine, selectableVoices, targetLanguage, ttsModel]);

  const edgeWarpBridge = edgeWarpStatus?.bridge;
  const edgeWarpBridgeLive = Boolean(edgeWarpBridge?.running && (edgeWarpBridge?.worker_count ?? 0) > 0);
  const edgeWarpOn = edgeWarpStatus?.warp_on === true || edgeWarpStatus?.warp === 'on'
    || (
      edgeWarpStatus?.ok === true
      && (edgeWarpStatus?.mode === 'bridge' || edgeWarpStatus?.warp === 'bridge')
      && edgeWarpBridgeLive
    );
  const edgeWarpChecking = edgeWarpStatusLoading && !edgeWarpStatus;
  const edgeWarpPool = edgeWarpStatus?.pool;
  const edgeWarpPoolEgresses = edgeWarpPool?.egresses ?? [];
  const edgeWarpPoolLine = edgeWarpPoolEgresses.length > 0
    ? [
        `pool ${edgeWarpPoolEgresses.filter((egress) => (egress.state ?? 'ready') === 'ready').length}/${edgeWarpPoolEgresses.length} ready`,
        edgeWarpPool?.per_egress_concurrency ? `×${edgeWarpPool.per_egress_concurrency} per egress` : '',
        edgeWarpPool?.rotation_count
          ? `${edgeWarpPool.rotation_count} failover${edgeWarpPool.rotation_count === 1 ? '' : 's'}`
          : '',
      ].filter(Boolean).join(' · ')
    : '';
  const edgeWarpBridgeLine = edgeWarpBridge?.running
    ? (edgeWarpBridge.worker_count > 0
        ? `chrome bridge ${edgeWarpBridge.worker_count} worker${edgeWarpBridge.worker_count === 1 ? '' : 's'}`
        : 'chrome bridge hub up — no worker')
    : '';
  const edgeWarpDetail = `${
    edgeWarpOn
      ? [
          edgeWarpStatus?.mode === 'bridge' ? 'chrome bridge' : (edgeWarpStatus?.proxy ? `proxy ${edgeWarpStatus.proxy}` : ''),
          edgeWarpStatus?.loc ? `loc ${edgeWarpStatus.loc}` : '',
          edgeWarpStatus?.colo ? `colo ${edgeWarpStatus.colo}` : '',
          edgeWarpStatus?.ip ? `ip ${edgeWarpStatus.ip}` : '',
        ].filter(Boolean).join(' · ')
      : edgeWarpStatus?.mode === 'direct'
        ? 'Direct mode configured (WARP is not used).'
        : edgeWarpStatus?.proxy_open === false
          ? `Local proxy closed (${edgeWarpStatus?.proxy ?? 'socks5://127.0.0.1:40000'}) — open Cloudflare One Client → Connected, Mode = Local proxy.`
          : edgeWarpStatus?.error
            ? edgeWarpStatus.error
            : !apiAvailable
              ? 'Local API is offline.'
              : edgeWarpStatus
                ? `warp=${edgeWarpStatus.warp ?? 'off'} — traffic is not egressing via WARP.`
                : 'Checking Cloudflare One Client local proxy…'
  }${edgeWarpPoolLine ? ` · ${edgeWarpPoolLine}` : ''}${edgeWarpBridgeLine ? ` · ${edgeWarpBridgeLine}` : ''}`;
  const providerCaps = ttsProvider && ttsProvider !== 'auto' ? voiceCapabilities[ttsProvider] : null;
  const voxcpmLanguageOk = targetLanguage === 'English' || targetLanguage === 'Khmer';
  const voxcpmUnavailable = voiceCapabilities['voxcpm2']?.installed === false || !voxcpmLanguageOk;
  const voxcpmOnnxUnavailable = voiceCapabilities['voxcpm_onnx']?.installed === false || !voxcpmLanguageOk;

  const handleStartDub = async (options?: { forceStart?: boolean }) => {
    if (busy && !options?.forceStart) return;
    if (translationProvider === 'web_gemini') {
      setNotice('Web Gemini Chat is manual copy/paste — select an automated provider (Local Web Gemini, Gemini API, OpenAI, Google Translate) for Auto Dub.');
      return;
    }
    // Read fresh store state so callers like handleMergeMultiVideos (which create +
    // merge a project right before invoking handleStartDub in the same render turn)
    // never read stale closure values for hasMedia, videoChunks, or separated.
    const freshState = useStudioStore.getState();
    const currentHasMedia = Boolean(importedFile || freshState.project.hasMedia);
    if (!currentHasMedia) {
      setNotice('Import a video before starting the dubbing workflow.');
      void openVideoPicker();
      return;
    }
    const targetProjectId = freshState.project.id || undefined;
    setBusy(true);
    try {
      // Auto-cut long videos into parts before dubbing when chunking is on.
      if (chunkSelection && freshState.videoChunks.length === 0) {
        await runChunk(Number(chunkSelection) * 60);
      }
      // Audio separation is mandatory before STT: extract vocals + music/SFX
      // stems first so Whisper, Mixed gender detection, and Export all use the
      // separated Original voice stem instead of the raw mix.
      if (!useStudioStore.getState().separated) {
        stopStemPreview();
        await runSeparate(targetProjectId);
        setStemVersion((value) => value + 1);
      }
      const voiceOptions = { targetLanguage, voice: selectedVoice, sttProvider, transcribeLanguage: transcribeLanguage || undefined, beamSize, translationProvider, retranslate: retranslateAll, ttsProvider, ttsModel: ttsModel || undefined, emotion: voiceEmotion, intensity: voiceIntensity, speed: voiceSpeed, acting: actingEnabled, openaiActing, openaiReview };
      const transcribed = await runWorkflowStep('transcribe', targetProjectId, voiceOptions);
      if (transcribed.cancelled) {
        setNotice(`Transcription cancelled — ${transcribed.kept} segment(s) kept.`);
        return;
      }
      await runWorkflowStep('translate', targetProjectId, voiceOptions);
      const dub = await runWorkflowStep('tts', targetProjectId, voiceOptions);
      setNotice(dub.cancelled
        ? `Dubbing cancelled — ${dub.kept} line(s) kept. Press Dub to resume where it stopped.`
        : 'Dubbing workflow complete. Export when ready.');
    } catch (error) {
      console.error('Unable to start dubbing pipeline', error);
      setNotice(error instanceof Error ? error.message : 'Unable to start dubbing pipeline.');
    } finally {
      setBusy(false);
    }
  };

  const handleToolAction = (tool: string) => {
    setActiveTool(tool);
    if (tool === 'Auto Dubbing') void handleStartDub();
    if (tool === 'Translate') void handleWorkflow('Translate');
    if (tool === 'Auto Subtitle') void handleExport();
  };

  const handleSave = () => {
    const state = useStudioStore.getState();
    localStorage.setItem('dubvibe-project', JSON.stringify({
      project: state.project,
      transcript: state.transcript,
      workflowSteps: state.workflowSteps,
    }));
    localStorage.setItem('dubvibe-project-id', state.project.id);
    setNotice('Project state saved in this browser. Imported media is not copied into the project.');
  };

  const resetWorkspaceUi = () => {
    if (videoUrl.startsWith('blob:')) URL.revokeObjectURL(videoUrl);
    if (exportFiles?.subtitlesUrl?.startsWith('blob:')) URL.revokeObjectURL(exportFiles.subtitlesUrl);
    setImportedFile(null);
    setVideoUrl('');
    setExportFiles(null);
    setCurrentTime(0);
    setVideoDuration(0);
    setIsPlaying(false);
    setSelectedSegmentId(null);
    setEditingSegmentId(null);
    setEditDraft(null);
    setQuality(null);
    setCharEdits({});
    setOcrMessage(null);
    setFixProposals([]);
    setFixError(null);
    setFixOverlapsFound(0);
    setFixOverlapsState('idle');
    stopPreviewAudio();
  };

  const handleSwitchProject = async (projectId: string) => {
    if (projectId === project.id) return;
    setBusy(true);
    try {
      resetWorkspaceUi();
      await switchProject(projectId);
      setNotice(`Loaded project "${useStudioStore.getState().project.name}".`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not load the project.');
    } finally {
      setBusy(false);
    }
  };

  const requestDeleteProject = (projectId: string) => {
    setDeleteTarget(projectList.find((item) => item.id === projectId) ?? null);
  };

  const handleDeleteProject = async () => {
    if (!deleteTarget) return;
    const { id, name } = deleteTarget;
    const isActiveProject = id === project.id;
    setDeleteTarget(null);
    setBusy(true);
    try {
      if (isActiveProject) resetWorkspaceUi();
      await deleteProject(id);
      setNotice(`Project "${name}" deleted.`);
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not delete the project.');
    } finally {
      setBusy(false);
    }
  };

  const handleClearAllProjects = async () => {
    setShowClearAllConfirm(false);
    const count = projectList.length;
    setBusy(true);
    try {
      resetWorkspaceUi();
      await clearAllProjects();
      setNotice(count > 0 ? `All ${count} projects deleted.` : 'Project history is already empty.');
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not clear the project history.');
    } finally {
      setBusy(false);
    }
  };

  const handleTopAction = (label: string) => {
    if (label === 'New Project' || label === 'Clear') handleClearProject();
    if (label === 'Import' || label === 'Import Video') void openVideoPicker();
    if (label === 'Refresh') void handleRefresh();
    if (label === 'Save') handleSave();
    if (label === 'Preview') togglePlay();
    if (label === 'Export') void handleExport();
  };

  const handleSaveCharacters = async () => {
    const merged: Record<string, Record<string, unknown>> = { ...characters.characters };
    for (const [name, edit] of Object.entries(charEdits)) {
      merged[name] = { ...(merged[name] ?? {}), ...edit };
    }
    try {
      await saveCharacters(merged);
      setCharEdits({});
    } catch (error) {
      setNotice(error instanceof Error ? error.message : 'Could not save character voices.');
    }
  };

  const statusBadge = useMemo(() => {
    if (project.status === 'Processing') return 'bg-blue-500/20 text-blue-200 border border-blue-500/30';
    if (project.status === 'Exporting') return 'bg-emerald-500/20 text-emerald-200 border border-emerald-500/30';
    return 'bg-slate-700/60 text-slate-200 border border-slate-600';
  }, [project.status]);

  // The project header: duration and status. The old EDIT/DUB tabs are gone —
  // the studio is one surface where the timeline is always editable.
  const projectMeta = (
    <div className="flex items-center justify-end gap-3">
      <span className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-slate-900 px-3 py-1.5 text-sm text-slate-300">
        <Clock3 size={14} /> {project.duration}
      </span>
      <span className={`inline-flex items-center rounded-full px-3 py-1.5 text-xs font-semibold ${statusBadge}`}>
        {project.status}
      </span>
    </div>
  );

  return (
    <div
      data-app-shell
      className="relative min-h-screen bg-[#050b14] text-slate-100"
      onDragEnter={(event) => {
        if (!event.dataTransfer?.types?.includes('Files')) return;
        event.preventDefault();
        dragDepthRef.current += 1;
        setWindowDragActive(true);
      }}
      onDragOver={(event) => {
        if (!event.dataTransfer?.types?.includes('Files')) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = 'copy';
      }}
      onDragLeave={(event) => {
        if (!event.dataTransfer?.types?.includes('Files')) return;
        event.preventDefault();
        dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
        if (dragDepthRef.current === 0) setWindowDragActive(false);
      }}
      onDrop={(event) => {
        if (!event.dataTransfer?.types?.includes('Files')) return;
        event.preventDefault();
        dragDepthRef.current = 0;
        setWindowDragActive(false);
        if (batchRunning || mergeBusy) return;
        void extractDroppedVideos(event.dataTransfer).then(({ files, folderName }) => {
          if (!files.length) {
            setNotice('Drop supported video files (.mp4, .mov, .mkv, .webm, .avi, .m4v) or a folder containing videos.');
            return;
          }
          if (files.length === 1 && !folderName && !showMultiVideo && multiVideoItems.length === 0) {
            void handleImport(files[0]);
            return;
          }
          enqueueMultiVideos(files, folderName);
        });
      }}
    >
      {windowDragActive && !showMultiVideo && (
        <div className="pointer-events-none fixed inset-0 z-50 flex items-center justify-center bg-slate-950/80 backdrop-blur-sm">
          <div className="rounded-2xl border-2 border-dashed border-sky-400 bg-slate-900/95 px-10 py-8 text-center shadow-2xl">
            <Layers size={36} className="mx-auto mb-3 text-sky-400" />
            <p className="text-base font-semibold text-slate-100">Drop video(s) or a folder to dub</p>
            <p className="mt-1 text-xs text-slate-400">
              Drop 1 video to open directly, or drop multiple videos / a folder for Multi-Video Batch Dub or Merge.
            </p>
          </div>
        </div>
      )}
      <header className="flex h-16 items-center justify-between gap-3 border-b border-white/10 bg-slate-950/80 px-5 backdrop-blur-xl">
        <div className="flex shrink-0 items-center gap-3">
          <img src="/dubvibe-icon.png" alt="" className="h-10 w-10 shrink-0 rounded-xl object-cover shadow-glow" />
          <div className="whitespace-nowrap">
            <p className="text-xs uppercase tracking-[0.24em] text-slate-400">DubVibe</p>
            <h1 className="text-lg font-semibold">AI Dubbing Studio</h1>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <div className="flex shrink-0 items-center overflow-hidden rounded-lg border border-white/10 bg-slate-900/80">
            <button
              onClick={zoomOut}
              title="Zoom out"
              aria-label="Zoom out"
              className="px-2 py-2 text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              <ZoomOut size={15} />
            </button>
            <button
              onClick={resetZoom}
              title="Reset zoom to 100%"
              aria-label={`Page zoom ${Math.round(zoom * 100)} percent — click to reset`}
              className="min-w-[3.2rem] px-1 py-1.5 text-center text-[11px] font-medium tabular-nums text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              {Math.round(zoom * 100)}%
            </button>
            <button
              onClick={zoomIn}
              title="Zoom in"
              aria-label="Zoom in"
              className="px-2 py-2 text-slate-300 transition hover:bg-slate-800 hover:text-white"
            >
              <ZoomIn size={15} />
            </button>
          </div>
          <button
            onClick={toggleTheme}
            title={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            aria-label={theme === 'dark' ? 'Switch to light mode' : 'Switch to dark mode'}
            aria-pressed={theme === 'light'}
            className="flex shrink-0 items-center rounded-lg border border-white/10 bg-slate-900/80 px-3 py-2 text-slate-200 transition hover:border-sky-500/60 hover:bg-slate-800"
          >
            {theme === 'dark' ? <Sun size={15} /> : <Moon size={15} />}
          </button>
          <button
            onClick={() => setShowModels(true)}
            title="AI Model Manager"
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-sm font-medium text-sky-200 transition hover:border-sky-500/60 hover:bg-sky-500/20"
          >
            <Cpu size={15} />
            AI Models
          </button>
          <button
            onClick={() => {
              setCustomBaseUrl(customApi?.base_url ?? '');
              setCustomModel(customApi?.model ?? '');
              setShowApiKeys(true);
            }}
            title="Online AI provider settings"
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-lg border border-violet-500/30 bg-violet-500/10 px-3 py-2 text-sm font-medium text-violet-200 transition hover:border-violet-500/60 hover:bg-violet-500/20"
          >
            API Keys
          </button>
          <button
            onClick={() => setShowVoxCpmStudio(true)}
            title="VoxCPM2 Studio — GPU 4-bit, Voice Design & Reference Voice Manager"
            className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-sm font-medium text-emerald-200 transition hover:border-emerald-500/60 hover:bg-emerald-500/20"
          >
            <AudioLines size={15} />
            VoxCPM Studio
          </button>
          {topActions.map(({ label, icon: Icon }) => (
            label === 'Import Video' ? (
              <div key={label} ref={importMenuRef} className="relative shrink-0">
                <button
                  type="button"
                  onClick={() => setShowImportMenu((open) => !open)}
                  disabled={(busy && !batchRunning) || pickerBusy}
                  title="Import single video, multiple videos, or a folder"
                  aria-expanded={showImportMenu}
                  className="flex items-center gap-1.5 whitespace-nowrap rounded-lg border border-white/10 bg-slate-900/80 px-3 py-2 text-sm text-slate-200 transition hover:border-sky-500/60 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {importBusy || pickerBusy ? <Loader2 size={15} className="animate-spin text-sky-400" /> : <Icon size={15} />}
                  {pickerBusy
                    ? 'Choosing…'
                    : importBusy
                      ? `Importing ${activeStep?.id === 'import' ? `${clampProgress(activeStep.progress)}%` : '…'}`
                      : 'Import'}
                  {multiVideoItems.length > 0 && (
                    <span className="rounded-full bg-emerald-500/25 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-200">
                      {multiVideoItems.length}
                    </span>
                  )}
                  <ChevronDown size={13} className="opacity-70" />
                </button>
                {showImportMenu && (
                  <div className="absolute right-0 top-full z-40 mt-1.5 w-56 overflow-hidden rounded-xl border border-white/15 bg-slate-950 p-1 shadow-2xl">
                    <button
                      type="button"
                      disabled={busy || pickerBusy}
                      onClick={() => {
                        setShowImportMenu(false);
                        void openVideoPicker();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
                    >
                      <FileVideo size={14} className="shrink-0 text-sky-400" />
                      <div>
                        <p className="font-medium">Import Video(s)</p>
                        <p className="text-[10px] text-slate-400">1 file opens directly; 2+ queues</p>
                      </div>
                    </button>
                    <button
                      type="button"
                      disabled={busy || pickerBusy}
                      onClick={() => {
                        setShowImportMenu(false);
                        void openFolderPicker();
                      }}
                      className="flex w-full items-center gap-2.5 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-white/10 disabled:opacity-40"
                    >
                      <FolderOpen size={14} className="shrink-0 text-emerald-400" />
                      <div>
                        <p className="font-medium">Open Folder</p>
                        <p className="text-[10px] text-slate-400">Load all part videos in order</p>
                      </div>
                    </button>
                    <button
                      type="button"
                      onClick={() => {
                        setShowImportMenu(false);
                        setShowMultiVideo(true);
                      }}
                      className="flex w-full items-center justify-between gap-2 rounded-lg px-3 py-2 text-left text-xs text-slate-200 transition hover:bg-white/10"
                    >
                      <span className="flex items-center gap-2.5">
                        <Layers size={14} className="shrink-0 text-violet-400" />
                        <span>
                          <span className="block font-medium">Multi-Video Queue</span>
                          <span className="block text-[10px] text-slate-400">Batch dub or merge parts</span>
                        </span>
                      </span>
                      {multiVideoItems.length > 0 && (
                        <span className="rounded-full bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-200">
                          {multiVideoItems.length}
                        </span>
                      )}
                    </button>
                  </div>
                )}
              </div>
            ) : (
              <button key={label} onClick={() => handleTopAction(label)} disabled={busy} title={label} className="flex shrink-0 items-center gap-2 whitespace-nowrap rounded-lg border border-white/10 bg-slate-900/80 px-3 py-2 text-sm text-slate-200 transition hover:border-sky-500/60 hover:bg-slate-800 disabled:cursor-not-allowed disabled:opacity-40">
                <Icon size={15} />
                {label}
              </button>
            )
          ))}
        </div>
        <input ref={fileInputRef} className="hidden" type="file" accept="video/*" multiple onChange={(event) => { handleFileSelection(event.target.files); event.currentTarget.value = ''; }} />
        <input
          ref={folderInputRef}
          className="hidden"
          type="file"
          accept="video/*"
          multiple
          // @ts-expect-error webkitdirectory is standard in Chromium/WebView2
          webkitdirectory=""
          directory=""
          onChange={(event) => { handleFolderSelection(event.target.files); event.currentTarget.value = ''; }}
        />
      </header>

      <main data-app-main className="grid h-[calc(100vh-64px)] grid-cols-[248px_minmax(0,1fr)_340px]">
        <aside className="overflow-y-auto border-r border-white/10 bg-slate-950/80 p-4">
          <div className="mb-4">
            <p className="mb-2 text-[10px] uppercase tracking-[0.24em] text-slate-500">Tools</p>
            <div className="space-y-2">
              {toolActions.map((tool) => (
                <button
                  key={tool}
                  onClick={() => handleToolAction(tool)}
                  disabled={busy || !hasMedia || apiAvailable !== true}
                  className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-sm transition disabled:cursor-not-allowed disabled:opacity-40 ${activeTool === tool
                    ? 'border-sky-500/60 bg-sky-500/10 text-sky-100'
                    : 'border-white/5 bg-slate-900/80 text-slate-300 hover:border-slate-600 hover:text-white'
                    }`}
                >
                  <span>{tool}</span>
                  <Sparkles size={14} className="opacity-70" />
                </button>
              ))}
              <button
                type="button"
                onClick={() => setShowMultiVideo(true)}
                className={`flex w-full items-center justify-between rounded-lg border px-3 py-2 text-left text-sm transition ${
                  showMultiVideo || batchRunning
                    ? 'border-emerald-500/60 bg-emerald-500/10 text-emerald-100'
                    : 'border-white/5 bg-slate-900/80 text-slate-300 hover:border-emerald-500/40 hover:text-white'
                }`}
              >
                <span className="flex items-center gap-2">
                  <span>Multi-Video Dub</span>
                  {multiVideoItems.length > 0 && (
                    <span className="rounded-full bg-emerald-500/20 px-1.5 py-0.5 font-mono text-[10px] font-semibold text-emerald-200">
                      {multiVideoItems.length}
                    </span>
                  )}
                </span>
                <Layers size={14} className="text-emerald-400 opacity-80" />
              </button>
            </div>
            <div className="mt-4 pt-3 border-t border-white/10">
              <button
                onClick={() => void handleRefresh()}
                disabled={isRefreshing}
                className="flex w-full items-center justify-center gap-2 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/20 hover:border-sky-500/50 transition disabled:opacity-50"
              >
                <RefreshCw size={13} className={isRefreshing ? 'animate-spin-fast' : ''} />
                <span>{isRefreshing ? 'Refreshing...' : 'Refresh Tools'}</span>
              </button>
            </div>
          </div>

          <div className="border-t border-white/10 pt-3">
            <div className="mb-2 flex items-center justify-between">
              <p className="text-[10px] uppercase tracking-[0.24em] text-slate-500">Projects</p>
              <div className="flex items-center gap-1.5">
                {projectList.length > 0 && (
                  <button
                    onClick={() => setShowClearAllConfirm(true)}
                    disabled={busy}
                    title="Delete ALL projects"
                    className="text-slate-500 transition hover:text-rose-400 disabled:opacity-50"
                  >
                    <Trash2 size={11} />
                  </button>
                )}
                <button
                  onClick={() => void refreshProjects()}
                  disabled={isRefreshing}
                  title="Reload project list"
                  className="text-slate-500 hover:text-slate-300 transition disabled:opacity-50"
                >
                  <RefreshCw size={11} />
                </button>
              </div>
            </div>
            <div className="max-h-60 space-y-1 overflow-y-auto pr-0.5">
              {projectList.length === 0 && (
                <p className="text-xs text-slate-600">No projects yet</p>
              )}
              {projectList.map((item) => (
                <div
                  key={item.id}
                  className={`group flex items-center gap-1 rounded-lg border px-2 py-1.5 text-xs transition ${item.id === project.id
                    ? 'border-sky-500/40 bg-sky-500/10 text-sky-100'
                    : 'border-white/5 bg-slate-900/80 text-slate-300 hover:border-slate-600'
                    }`}
                >
                  <button
                    onClick={() => void handleSwitchProject(item.id)}
                    className="flex-1 truncate text-left"
                    title={`${item.name} · ${item.duration}`}
                  >
                    {item.name}
                  </button>
                  <button
                    onClick={() => requestDeleteProject(item.id)}
                    disabled={busy}
                    className="shrink-0 text-slate-500 opacity-0 transition hover:text-rose-400 group-hover:opacity-100 disabled:opacity-30"
                    title="Delete project"
                  >
                    <Trash2 size={11} />
                  </button>
                </div>
              ))}
            </div>
          </div>

          <div className="mt-4 border-t border-white/10 pt-3">
            <div ref={workflowCardRef} className="rounded-xl border border-white/10 bg-slate-900/80 p-2.5">
              <div className="mb-2 flex items-center justify-between">
                <p className="text-[10px] uppercase tracking-[0.22em] text-slate-500">Workflow</p>
                <FileVideo size={13} className="text-slate-400" />
              </div>
              <div className="space-y-2">
                {workflowSteps.map((step) => (
                  <div key={step.id} className="rounded-lg border border-white/10 bg-slate-950/80 p-2">
                    <div className="mb-1.5 flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        {step.status === 'Completed' ? <CheckCircle2 size={12} className="shrink-0 text-emerald-400" /> : step.status === 'Active' ? <BadgeCheck size={12} className="shrink-0 text-sky-400" /> : <FolderOpen size={12} className="shrink-0 text-slate-400" />}
                        <span className="truncate text-[11px] font-medium text-slate-200">{step.label}</span>
                      </div>
                      <span className="shrink-0 text-[9px] uppercase tracking-[0.1em] text-slate-400">{step.status}</span>
                    </div>
                    <div className="mb-1.5 h-1.5 overflow-hidden rounded-full bg-slate-800">
                      <div className="h-full rounded-full bg-gradient-to-r from-sky-500 to-violet-500" style={{ width: `${step.progress}%` }} />
                    </div>
                    <p className="text-[10px] leading-tight text-slate-400">
                      {step.id === 'subtitle' && !subtitleSync ? 'Subtitle sync disabled by user' : step.detail}
                    </p>
                    {step.id === 'voice' && step.status === 'Active' && step.segmentsCompleted !== undefined && step.segmentsTotal ? (
                      <div className="mt-1.5 flex flex-wrap items-center gap-x-2 gap-y-1 text-[10px] text-slate-300">
                        <span>
                          {step.segmentsCompleted} / {step.segmentsTotal} lines
                          {step.segmentsCached ? <span className="text-slate-400"> ({step.segmentsCached} from saved audio)</span> : null}
                        </span>
                        {step.rateLimited ? (
                          <span
                            className="inline-flex items-center gap-1.5 rounded border border-amber-500/25 bg-amber-500/10 px-1.5 py-0.5 text-[9px] uppercase tracking-[0.1em] text-amber-300"
                            title="The voice service asked the dub to wait. It resumes by itself; nothing is lost."
                          >
                            <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-amber-400" />
                            Cooling down
                          </span>
                        ) : null}
                      </div>
                    ) : null}
                    {step.id === 'separate' && (
                      <button
                        onClick={() => void handleSeparate()}
                        disabled={busy || apiAvailable !== true || !hasMedia}
                        title="Re-run Demucs vocal separation (mandatory before Transcribe)"
                        className="mt-2 w-full rounded-md border border-white/10 bg-slate-800 px-2 py-1.5 text-[10px] font-medium text-slate-200 transition hover:border-sky-500/50 hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        {busy ? 'Working...' : separated ? 'Re-extract voice & effects' : 'Extract voice & effects'}
                      </button>
                    )}
                    {step.id === 'voice' && step.status === 'Active' ? (
                      // Beside the dub's own progress, where it does not squeeze the project header.
                      <button
                        onClick={() => void cancelDubbing()}
                        title="Stop the dub and keep the lines already spoken. Press Dub to resume where it stopped."
                        className="mt-1.5 rounded-md border border-rose-500/40 bg-rose-500/10 px-2 py-1 text-[10px] font-medium text-rose-200 transition hover:bg-rose-500/20"
                      >
                        Cancel dubbing
                      </button>
                    ) : null}
                    {step.id === 'subtitle' && (
                      <label className="mt-2 flex cursor-pointer items-center gap-1.5 text-[10px] text-slate-300">
                        <input
                          type="checkbox"
                          checked={subtitleSync}
                          onChange={(event) => {
                            const enabled = event.target.checked;
                            setSubtitleSync(enabled);
                            localStorage.setItem('dubvibe-subtitle-sync', String(enabled));
                            if (!enabled) {
                              setBurnSubtitles(false);
                              localStorage.setItem('dubvibe-burn-subtitles', 'false');
                              useDesignStore.getState().setSubtitle({ enabled: false });
                            }
                            setExportFiles(null);
                          }}
                          className="h-3 w-3 accent-sky-500"
                        />
                        Include synced subtitles in export
                      </label>
                    )}
                    {step.id === 'subtitle' && (
                      <label className={`mt-1.5 flex items-center gap-1.5 text-[10px] ${subtitleSync ? 'cursor-pointer text-slate-300' : 'cursor-not-allowed text-slate-500'}`}>
                        <input
                          type="checkbox"
                          checked={burnSubtitles}
                          disabled={!subtitleSync}
                          onChange={(event) => {
                            const checked = event.target.checked;
                            setBurnSubtitles(checked);
                            localStorage.setItem('dubvibe-burn-subtitles', String(checked));
                            useDesignStore.getState().setSubtitle({ enabled: checked });
                            setExportFiles(null);
                          }}
                          className="h-3 w-3 accent-sky-500"
                        />
                        Burn captions into video
                      </label>
                    )}
                  </div>
                ))}
              </div>
            </div>
          </div>

        </aside>

        <section className="flex min-w-0 flex-col border-r border-white/10 bg-slate-950/60">
          <div className="flex min-h-0 flex-1 flex-col gap-4 overflow-y-auto p-5">
            {projectMeta}
            <div className="flex items-center justify-between rounded-2xl border border-white/10 bg-slate-900/80 p-4">
              <div className="flex items-center gap-4 min-w-0">
                <div className="rounded-xl bg-gradient-to-br from-emerald-400 to-cyan-500 p-2 text-slate-950 shrink-0">
                  <Video size={20} />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <p className="text-xs uppercase tracking-[0.22em] text-slate-500">Project</p>
                    {hasMedia && (
                      <span className="rounded bg-sky-500/10 px-1.5 py-0.5 text-[10px] text-sky-400 border border-sky-500/20 font-medium">
                        Active Media
                      </span>
                    )}
                  </div>
                  <h2 className="text-xl font-semibold truncate max-w-[280px] lg:max-w-md">{project.name}</h2>
                </div>
              </div>

              <div className="flex items-center gap-2 shrink-0">
                {hasMedia && (
                  <>
                    <button
                      onClick={() => void openVideoPicker({ singleOnly: true })}
                      disabled={busy || pickerBusy}
                      title="Replace current video"
                      className="flex items-center gap-1.5 rounded-lg border border-white/10 bg-slate-800/80 px-3 py-2 text-xs font-medium text-slate-300 hover:bg-slate-700 hover:text-white transition disabled:opacity-40"
                    >
                      <FolderOpen size={13} />
                      <span>Change</span>
                    </button>
                    <button
                      onClick={handleClearProject}
                      disabled={busy}
                      title="Remove current video and reset project"
                      className="flex items-center gap-1.5 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs font-medium text-rose-300 hover:bg-rose-500/20 hover:border-rose-500/50 transition disabled:opacity-40"
                    >
                      <Trash2 size={13} />
                      <span>Remove</span>
                    </button>
                  </>
                )}
                <button onClick={() => void handleWorkflow('Transcribe')} disabled={!hasMedia || busy} className="rounded-lg border border-white/10 bg-slate-800 px-3 py-2 text-sm text-slate-200 disabled:opacity-40">Analyze Audio</button>
                {transcribing && (
                  <button
                    onClick={() => void cancelTranscription()}
                    title="Stop the running transcription and keep the segments found so far"
                    className="rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-2 text-sm font-medium text-rose-200 transition hover:bg-rose-500/20"
                  >
                    Cancel transcription
                  </button>
                )}
                <button
                  onClick={() => void handleStartDub()}
                  disabled={busy || apiAvailable === false || !hasMedia}
                  className="rounded-lg bg-gradient-to-r from-sky-500 to-violet-500 px-4 py-2 text-sm font-semibold text-white shadow-glow disabled:opacity-50"
                >
                  {busy ? 'PROCESSING...' : 'START DUBBING'}
                </button>
              </div>
            </div>

            {notice && (
              <div role="status" className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-4 py-3 text-sm text-sky-100">
                <div className="flex items-center justify-between gap-3">
                  <span className="inline-flex items-center gap-2">
                    {(importBusy || pickerBusy) && <Loader2 size={15} className="shrink-0 animate-spin text-sky-300" />}
                    <span>{activeStep?.id === 'import' && importBusy ? activeStep.detail : notice}</span>
                  </span>
                  {importBusy && activeStep?.id === 'import' && (
                    <span className="shrink-0 font-mono text-xs text-sky-200">{clampProgress(activeStep.progress)}%</span>
                  )}
                </div>
                {importBusy && (
                  <div className="mt-2 h-1.5 overflow-hidden rounded-full bg-slate-900/80">
                    <div
                      className="h-full rounded-full bg-gradient-to-r from-sky-400 to-violet-400 transition-all duration-300"
                      style={{ width: `${Math.max(8, activeStep?.id === 'import' ? clampProgress(activeStep.progress) : 15)}%` }}
                    />
                  </div>
                )}
              </div>
            )}
            {(exportFiles || exportedParts.length > 0 || exportFolder) && <div className="flex flex-wrap items-center gap-3 rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-4 py-3">
              <span className="mr-auto text-sm text-emerald-100">Export files</span>
              {exportFiles?.subtitlesUrl && <a href={exportFiles.subtitlesUrl} download={`${project.name || 'dubvibe'}-subtitles.vtt`} className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-slate-950/70 px-3 py-2 text-sm text-white hover:border-emerald-400/60">
                <Download size={15} /> Subtitles (.vtt)
              </a>}
              {exportFiles?.videoUrl
                ? <a href={exportFiles.videoUrl} download={`${project.name || 'dubvibe'}-dubbed.mp4`} className="inline-flex items-center gap-2 rounded-lg border border-white/15 bg-slate-950/70 px-3 py-2 text-sm text-white hover:border-emerald-400/60">
                  <Video size={15} /> Combined video (.mp4)
                </a>
                : exportFiles && !exportedParts.length ? <span className="text-xs text-amber-100">Dub the translated segments to create an MP4.</span> : null}
              {exportedParts.map((part) => (
                <a
                  key={part.index}
                  href={`${apiBaseUrl}/api/projects/${project.id}/export/parts/${part.index}`}
                  download={part.name}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/15 bg-slate-950/70 px-2.5 py-2 text-xs text-white hover:border-emerald-400/60"
                >
                  <Download size={12} /> Part {part.index}
                </a>
              ))}
              {exportFolder && (
                <span className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-slate-950/70 px-3 py-2 text-xs text-emerald-100" title={exportFolder}>
                  <FolderOpen size={12} className="shrink-0" /> Saved to: {exportFolder}
                </span>
              )}
            </div>}
            <div role="status" className={`rounded-lg border px-4 py-3 text-xs ${apiAvailable === false ? 'border-rose-500/30 bg-rose-500/10 text-rose-100' : 'border-amber-500/30 bg-amber-500/10 text-amber-100'}`}>
              {apiAvailable === null
                ? 'Connecting to the local processing service...'
                : apiAvailable === false
                  ? 'Local processing service is offline. Run npm run dev from the project folder. Video preview remains available.'
                  : 'Transcription runs locally via Faster-Whisper. Translation: offline (Argos) or online (Google). TTS: online (Edge), with VoxCPM2 as the offline fallback.'}
            </div>

            <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-white/10 bg-slate-900/80 p-4">
              {actionButtons.map(({ label, icon: Icon }) => (
                <button key={label} onClick={() => void handleWorkflow(label)} disabled={busy || apiAvailable !== true || !hasMedia} className="inline-flex items-center gap-2 rounded-xl border border-white/10 bg-slate-950/70 px-3 py-2 text-sm text-slate-200 hover:border-sky-500/50 disabled:cursor-not-allowed disabled:opacity-40">
                  <Icon size={15} /> {label}
                </button>
              ))}
              <button
                type="button"
                onClick={openWebGeminiAssist}
                disabled={busy}
                title="Free assisted translation via gemini.google.com (Copy prompt & paste reply)"
                className="inline-flex items-center gap-2 rounded-xl border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-sm font-medium text-sky-200 hover:bg-sky-500/20 disabled:cursor-not-allowed disabled:opacity-40"
              >
                <MessageSquare size={15} /> Web Gemini Chat
              </button>
              <button
                onClick={() => void handleQualityCheck()}
                disabled={qualityBusy || !project.id}
                className="ml-auto inline-flex items-center gap-2 rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-sm text-emerald-200 hover:bg-emerald-500/20 disabled:cursor-not-allowed disabled:opacity-40"
                title="Check overruns, long lines, missing audio before exporting"
              >
                <ShieldCheck size={15} /> {qualityBusy ? 'Checking…' : 'Quality check'}
              </button>
            </div>

            {quality && (
              <div className="rounded-xl border border-white/10 bg-slate-950/70 p-3 text-[11px] text-slate-300">
                <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
                  <span className="font-medium text-slate-200">Quality check</span>
                  <span>{quality.summary.segments} segments</span>
                  <span>{quality.summary.with_audio} with audio</span>
                  <span className={quality.summary.overruns ? 'text-amber-300' : 'text-emerald-300'}>
                    {quality.summary.overruns} overrun{quality.summary.overruns === 1 ? '' : 's'}
                  </span>
                  <span className={quality.summary.long_lines ? 'text-amber-300' : 'text-emerald-300'}>
                    {quality.summary.long_lines} too long for the cue
                  </span>
                  <span className={quality.summary.missing_translation ? 'text-rose-300' : 'text-emerald-300'}>
                    {quality.summary.missing_translation} missing translation
                  </span>
                  <span className={quality.summary.missing_audio ? 'text-rose-300' : 'text-emerald-300'}>
                    {quality.summary.missing_audio} without audio
                  </span>
                  <span className={quality.summary.overlaps ? 'text-amber-300' : 'text-emerald-300'}>
                    {quality.summary.overlaps} overlap{quality.summary.overlaps === 1 ? '' : 's'}
                  </span>
                  <span className={(quality.summary.script_issues ?? 0) ? 'text-rose-300' : 'text-emerald-300'}>
                    {quality.summary.script_issues ?? 0} Thai/CJK script issue{(quality.summary.script_issues ?? 0) === 1 ? '' : 's'}
                  </span>
                </div>
                {quality.problems.overruns.slice(0, 5).map((item) => (
                  <p key={`ov-${item.id}`} className="mt-1 text-amber-300">
                    {new Date(item.start * 1000).toISOString().slice(14, 19)} · over by {item.overrun}s
                    {' '}(slot {item.slot}s, clip {item.clip}s) — {item.text}
                  </p>
                ))}
                {quality.problems.long_lines.slice(0, 5).map((item) => (
                  <p key={`ll-${item.id}`} className="mt-1 text-amber-200">
                    {new Date(item.start * 1000).toISOString().slice(14, 19)} · {item.per_second} chars/s
                    {' '}({item.chars} chars in {item.slot}s) — {item.text}
                  </p>
                ))}
                {quality.problems.missing_translation.slice(0, 5).map((item) => (
                  <p key={`mt-${item.id}`} className="mt-1 text-rose-300">
                    {new Date(item.start * 1000).toISOString().slice(14, 19)} · no translation — {item.text}
                  </p>
                ))}
                {(quality.problems.script_issues ?? []).slice(0, 5).map((item) => (
                  <p key={`si-${item.id}`} className="mt-1 text-rose-300">
                    {new Date(item.start * 1000).toISOString().slice(14, 19)} · {item.message ?? 'script issue'} — {item.text}
                  </p>
                ))}
                {quality.problems.missing_audio.slice(0, 5).map((item) => (
                  <p key={`ma-${item.id}`} className="mt-1 text-rose-300">
                    {new Date(item.start * 1000).toISOString().slice(14, 19)} · no audio yet — {item.text}
                  </p>
                ))}
              </div>
            )}

            {/* Preview row + draggable splitters ---------------------------------
                Source and Dubbed share one row; the bar under it resizes the row
                (persisted), the bar between them resizes the two widths. */}
            <div className="flex flex-col gap-2">
              <div
                ref={previewRowRef}
                className="flex min-h-0 flex-col gap-2 md:flex-row"
                style={{ height: previewHeight }}
              >
                <div
                  className="flex min-h-0 min-w-0 flex-col rounded-2xl border border-white/10 bg-[radial-gradient(circle_at_top,_rgba(56,189,248,0.12),_transparent_50%),rgba(15,23,42,0.9)] p-3"
                  style={{ flexGrow: previewShare, flexBasis: 0 }}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-slate-300">
                      <Play className="fill-current text-sky-400" size={14} />
                      <span className="text-sm font-medium">Source preview</span>
                    </div>
                    <div className="flex flex-wrap items-center justify-end gap-1.5">
                      {hasMedia && (
                        <div className="flex items-center gap-1.5">
                          <button
                            onClick={() => void openVideoPicker({ singleOnly: true })}
                            disabled={busy || pickerBusy}
                            title="Import a different video"
                            className="flex items-center gap-1 rounded border border-white/10 bg-slate-900/90 px-2 py-1 text-[11px] text-slate-300 hover:text-white hover:border-sky-500/40 transition disabled:opacity-40"
                          >
                            <FolderOpen size={12} />
                            <span>Replace</span>
                          </button>
                          <button
                            onClick={handleClearProject}
                            title="Remove video and reset project"
                            className="flex items-center gap-1 rounded border border-rose-500/30 bg-rose-950/40 px-2 py-1 text-[11px] text-rose-300 hover:text-rose-100 hover:bg-rose-900/60 transition"
                          >
                            <Trash2 size={12} />
                            <span>Remove</span>
                          </button>
                        </div>
                      )}
                      <div className="flex items-center overflow-hidden rounded-md border border-white/10" role="group" aria-label="Preview size">
                        {(['S', 'M', 'L', 'Fit'] as const).map((option) => (
                          <button
                            key={option}
                            onClick={() => applySize(option)}
                            aria-pressed={previewSize === option}
                            title={option === 'Fit' ? 'Fill the available height' : `${option} preview size`}
                            className={`px-1.5 py-1 text-[10px] font-semibold transition ${previewSize === option ? 'bg-sky-500/25 text-sky-100' : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'}`}
                          >
                            {option}
                          </button>
                        ))}
                      </div>
                      <button
                        onClick={toggleSyncPlayback}
                        aria-pressed={syncPlayback}
                        title={syncPlayback ? 'Source and Dubbed play, pause and seek together (on)' : 'Play both previews together'}
                        className={`flex items-center gap-1 rounded-md border px-1.5 py-1 text-[10px] font-medium transition ${syncPlayback ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200' : 'border-white/10 bg-slate-900/80 text-slate-400 hover:text-slate-200'}`}
                      >
                        <Link2 size={11} /> Sync
                      </button>
                      <button
                        onClick={resetPreviewLayout}
                        title="Reset the preview size and split to their defaults"
                        className="rounded-md border border-white/10 bg-slate-900/80 p-1 text-slate-400 transition hover:text-slate-200"
                      >
                        <RotateCcw size={11} />
                      </button>
                    </div>
                  </div>

                  {/* The canvas: platform frame, background, transform and caption,
                      all driven by the normalised design values. */}
                  <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
                    <PreviewCanvas
                      src={previewUrl}
                      sourceRatio={sourceAspect}
                      videoRef={videoRef}
                      onTimeUpdate={(e) => { setCurrentTime(e.currentTarget.currentTime); alignOtherPlayer('source', e.currentTarget.currentTime); }}
                      onLoadedMetadata={(e) => {
                        setVideoDuration(e.currentTarget.duration);
                        const { videoWidth, videoHeight } = e.currentTarget;
                        if (videoWidth > 0 && videoHeight > 0) setSourceAspect(videoWidth / videoHeight);
                      }}
                      onPlay={handleSourcePlay}
                      onPause={handleSourcePause}
                      subtitleText={activeTranslation}
                      subtitleProgress={activeCaptionCue.progress}
                      subtitleCueKey={activeCaptionCue.cueKey}
                      empty={importBusy ? (
                        <div className="flex h-full w-full flex-col items-center justify-center gap-3 overflow-hidden rounded-xl border border-sky-500/30 bg-slate-950/95 p-4 text-center">
                          <Loader2 size={26} className="animate-spin text-sky-400" />
                          <div className="w-full max-w-xs space-y-1.5">
                            <p className="truncate text-xs font-medium text-slate-100">
                              {activeStep?.id === 'import' ? activeStep.detail : 'Importing video…'}
                            </p>
                            <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
                              <div
                                className="h-full rounded-full bg-gradient-to-r from-sky-500 to-violet-500 transition-all duration-300"
                                style={{ width: `${Math.max(8, activeStep?.id === 'import' ? clampProgress(activeStep.progress) : 15)}%` }}
                              />
                            </div>
                            <p className="font-mono text-[10px] text-sky-300">
                              {activeStep?.id === 'import' ? `${clampProgress(activeStep.progress)}%` : 'Preparing…'}
                            </p>
                          </div>
                        </div>
                      ) : (
                        <button
                          onClick={() => void openVideoPicker()}
                          disabled={pickerBusy}
                          className="group flex h-full w-full flex-col items-center justify-center gap-2 overflow-hidden rounded-xl border border-dashed border-white/15 bg-slate-950/60 p-3 text-sm text-slate-400 transition hover:border-sky-500/40 hover:bg-slate-950/80 hover:text-white disabled:opacity-60"
                        >
                          <div className="rounded-full border border-dashed border-white/20 p-2.5 transition group-hover:border-sky-500/50 group-hover:bg-sky-500/10">
                            {pickerBusy
                              ? <Loader2 size={22} className="animate-spin text-sky-400" />
                              : <FileVideo size={22} className="text-slate-400 transition group-hover:text-sky-400" />}
                          </div>
                          <div className="text-center">
                            <p className="text-xs font-medium text-slate-200 group-hover:text-sky-300">
                              {pickerBusy ? 'Waiting for file selection…' : 'Click to import video'}
                            </p>
                            <p className="mt-0.5 text-[10px] text-slate-500">MP4, MOV, MKV, WebM, AVI, M4V — or drop files / a folder</p>
                          </div>
                        </button>
                      )}
                    />
                  </div>
                  {/* Transport stays visible in both previews at all times; it is
                      only disabled while that player has no video loaded. */}
                  <div className={`mt-2 flex shrink-0 items-center gap-2 rounded-xl border border-white/10 bg-slate-900/80 px-2 py-1.5 ${previewUrl ? '' : 'opacity-50'}`}>
                    <button onClick={() => skipVideo(videoRef, -5)} disabled={!previewUrl} title="Back 5 seconds" className="rounded p-1 text-slate-400 transition hover:text-white disabled:cursor-not-allowed">
                      <SkipBack size={14} />
                    </button>
                    <button onClick={togglePlay} disabled={!previewUrl} title={isPlaying ? 'Pause' : 'Play'} className="rounded-md bg-white/10 p-1.5 text-white transition hover:bg-white/20 disabled:cursor-not-allowed">
                      {isPlaying ? <Pause size={14} /> : <Play size={14} />}
                    </button>
                    <button onClick={() => skipVideo(videoRef, 5)} disabled={!previewUrl} title="Forward 5 seconds" className="rounded p-1 text-slate-400 transition hover:text-white disabled:cursor-not-allowed">
                      <SkipForward size={14} />
                    </button>
                    <input
                      type="range"
                      min={0}
                      max={videoDuration || 0}
                      step={0.1}
                      value={Math.min(currentTime, videoDuration || 0)}
                      onChange={(event) => seekTo(Number(event.target.value))}
                      disabled={!previewUrl}
                      title="Seek"
                      className="min-w-0 flex-1 accent-sky-500 disabled:cursor-not-allowed"
                    />
                    <span className="shrink-0 font-mono text-[10px] text-slate-400">
                      {formatTimecode(currentTime)} / {formatTimecode(videoDuration)}
                    </span>
                  </div>
                </div>

                {/* Drag to change the Source/Dubbed widths (25% minimum each). */}
                <div
                  role="separator"
                  aria-orientation="vertical"
                  aria-label="Resize the source and dubbed previews"
                  tabIndex={0}
                  title="Drag to resize the previews · double-click to balance"
                  onDoubleClick={() => setShare(0.5)}
                  onKeyDown={(event) => {
                    if (event.key === 'ArrowLeft') bumpShare(-0.02);
                    if (event.key === 'ArrowRight') bumpShare(0.02);
                  }}
                  className="group hidden shrink-0 cursor-col-resize items-center justify-center rounded-full outline-none transition focus-visible:ring-2 focus-visible:ring-sky-500/60 md:flex md:w-2"
                  {...columnResize.handleProps}
                >
                  <span className={`h-full w-1 rounded-full transition-colors ${columnResize.dragging ? 'bg-sky-400' : 'bg-white/10 group-hover:bg-sky-500/60'}`} />
                </div>

                <div
                  className="flex min-h-0 min-w-0 flex-col rounded-2xl border border-white/10 bg-[radial-gradient(circle_at_top,_rgba(16,185,129,0.10),_transparent_50%),rgba(15,23,42,0.9)] p-3"
                  style={{ flexGrow: 1 - previewShare, flexBasis: 0 }}
                >
                  <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
                    <div className="flex items-center gap-2 text-slate-300">
                      <AudioLines size={14} className="text-emerald-400" />
                      <span className="text-sm font-medium">Dubbed preview</span>
                    </div>
                    <div className="flex flex-wrap items-center justify-end gap-1.5">
                      {dubbedPreviewUrl && (
                        <a
                          href={dubbedPreviewUrl}
                          download={`${project.name || 'dubvibe'}-dubbed.mp4`}
                          className="flex items-center gap-1.5 rounded-lg border border-white/10 bg-slate-800/80 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:bg-slate-700 hover:text-white transition"
                        >
                          <Download size={12} />
                          <span>Download</span>
                        </a>
                      )}
                      <div className="flex items-center overflow-hidden rounded-md border border-white/10" role="group" aria-label="Preview size">
                        {(['S', 'M', 'L', 'Fit'] as const).map((option) => (
                          <button
                            key={option}
                            onClick={() => applySize(option)}
                            aria-pressed={previewSize === option}
                            title={option === 'Fit' ? 'Fill the available height' : `${option} preview size`}
                            className={`px-1.5 py-1 text-[10px] font-semibold transition ${previewSize === option ? 'bg-emerald-500/25 text-emerald-100' : 'text-slate-400 hover:bg-white/5 hover:text-slate-200'}`}
                          >
                            {option}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                  <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden">
                    <DubbedPreviewFrame
                      src={dubbedPreviewUrl}
                      sourceRatio={sourceAspect}
                      hasSource={Boolean(previewUrl)}
                      videoRef={dubbedVideoRef}
                      onTimeUpdate={(e) => { setDubbedTime(e.currentTarget.currentTime); alignOtherPlayer('dubbed', e.currentTarget.currentTime); }}
                      onLoadedMetadata={(e) => setDubbedDuration(e.currentTarget.duration || 0)}
                      onPlay={handleDubbedPlay}
                      onPause={handleDubbedPause}
                      empty={
                        <div className="flex h-full w-full flex-col items-center justify-center gap-2 overflow-hidden rounded-xl border border-dashed border-white/15 bg-slate-950/60 p-3 text-center">
                          <div className="rounded-full border border-dashed border-white/15 p-2.5">
                            <AudioLines size={22} className="text-slate-500" />
                          </div>
                          <div>
                            <p className="text-xs font-medium text-slate-300">No dubbed video yet</p>
                            <p className="mt-0.5 max-w-[240px] text-[10px] text-slate-500">
                              Run Dub, then Export — the dubbed MP4 plays here directly.
                            </p>
                          </div>
                        </div>
                      }
                    />
                  </div>
                  <div className={`mt-2 flex shrink-0 items-center gap-2 rounded-xl border border-white/10 bg-slate-900/80 px-2 py-1.5 ${dubbedPreviewUrl ? '' : 'opacity-50'}`}>
                    <button onClick={() => skipVideo(dubbedVideoRef, -5)} disabled={!dubbedPreviewUrl} title="Back 5 seconds" className="rounded p-1 text-slate-400 transition hover:text-white disabled:cursor-not-allowed">
                      <SkipBack size={14} />
                    </button>
                    <button onClick={toggleDubbedPlay} disabled={!dubbedPreviewUrl} title={dubbedPlaying ? 'Pause' : 'Play'} className="rounded-md bg-white/10 p-1.5 text-white transition hover:bg-white/20 disabled:cursor-not-allowed">
                      {dubbedPlaying ? <Pause size={14} /> : <Play size={14} />}
                    </button>
                    <button onClick={() => skipVideo(dubbedVideoRef, 5)} disabled={!dubbedPreviewUrl} title="Forward 5 seconds" className="rounded p-1 text-slate-400 transition hover:text-white disabled:cursor-not-allowed">
                      <SkipForward size={14} />
                    </button>
                    <input
                      type="range"
                      min={0}
                      max={dubbedDuration || 0}
                      step={0.1}
                      value={Math.min(dubbedTime, dubbedDuration || 0)}
                      onChange={(event) => {
                        const time = Number(event.target.value);
                        syncMasterRef.current = 'dubbed';
                        if (dubbedVideoRef.current) dubbedVideoRef.current.currentTime = time;
                        if (syncPlayback && videoRef.current) {
                          videoRef.current.currentTime = Math.max(0, Math.min(time, videoRef.current.duration || time));
                        }
                      }}
                      disabled={!dubbedPreviewUrl}
                      title="Seek"
                      className="min-w-0 flex-1 accent-emerald-500 disabled:cursor-not-allowed"
                    />
                    <span className="shrink-0 font-mono text-[10px] text-slate-400">
                      {formatTimecode(dubbedTime)} / {formatTimecode(dubbedDuration)}
                    </span>
                  </div>
                </div>
              </div>

              {/* Controls for the canvas above: platform, background, transform, caption. */}
              <DesignBar
                onTestOcr={testOcr}
                onExtractOcr={extractOcr}
                ocrBusy={ocrBusy}
                ocrExtracting={ocrExtracting}
                ocrMessage={ocrMessage}
              />

              {/* Drag to change the preview height: 180 px → 70% of the window. */}
              <div
                role="separator"
                aria-orientation="horizontal"
                aria-label="Resize the preview area"
                tabIndex={0}
                title="Drag to resize the preview area · double-click for the default size"
                onDoubleClick={() => applySize('M')}
                onKeyDown={(event) => {
                  if (event.key === 'ArrowUp') bumpHeight(-24);
                  if (event.key === 'ArrowDown') bumpHeight(24);
                }}
                className="group flex h-3 shrink-0 cursor-row-resize items-center justify-center rounded-full outline-none transition focus-visible:ring-2 focus-visible:ring-sky-500/60"
                {...rowResize.handleProps}
              >
                <span className={`h-1 w-full rounded-full transition-colors ${rowResize.dragging ? 'bg-sky-400' : 'bg-white/10 group-hover:bg-sky-500/60'}`} />
              </div>

              {/* The timeline follows the preview row directly: its zoom, scroll
                  and selection stay untouched by the splitter above it. */}
              <TimelineEditor
                projectId={project.id}
                busy={busy}
                segments={transcript}
                dubSegments={dubAudioSegments}
                dubAudioVersion={dubAudioVersion}
                hasMedia={hasMedia}
                mediaName={importedFile?.name ?? project.mediaName ?? 'Imported Video'}
                duration={projectDurationSeconds}
                currentTime={currentTime}
                isPlaying={isPlaying}
                videoRef={videoRef}
                videoChunks={videoChunks}
                chunkSeconds={chunkSeconds}
                selectedId={selectedSegmentId}
                onSelect={setSelectedSegmentId}
                onSeek={seekTo}
                onTogglePlay={togglePlay}
                onOpenEditor={openSegmentEditor}
                onNotice={setNotice}
                trackStates={trackStates}
                onToggleMute={toggleTrackMute}
                onToggleHide={toggleTrackHide}
                onToggleLock={toggleTrackLock}
                onRefresh={handleRefresh}
                isRefreshing={isRefreshing}
                onFixOverlaps={handleFixOverlaps}
                fixOverlapsState={fixOverlapsState}
                onMergeSentences={() => void handleMergeSplitSentences()}
                onCutRange={handleCutRange}
                cutBusy={cutBusy}
                targetLanguage={targetLanguage}
              />
            </div>

            {/* Video parts — every chunk with live one-by-one dubbing progress */}
            {(videoChunks.length > 0 || (activeStep?.id === 'chunk' && activeStep.status === 'Active')) && (
              <div className="rounded-2xl border border-white/10 bg-slate-900/80 p-4">
                <div className="mb-3 flex items-center justify-between">
                  <p className="flex items-center gap-2 text-[10px] uppercase tracking-[0.22em] text-slate-500">
                    <Scissors size={12} className="text-slate-500" />
                    Video parts
                  </p>
                  {videoChunks.length > 0 && (
                    <p className="text-[10px] text-slate-500">
                      <span className="font-semibold text-slate-300">{completedParts}</span> of {videoChunks.length} parts complete
                      {partStats.totalSpeech > 0 && <> · {totalDubbedLines}/{partStats.totalSpeech} lines</>}
                    </p>
                  )}
                </div>
                {videoChunks.length === 0 ? (
                  <div className="flex items-center gap-2 py-3 text-xs text-slate-500">
                    <RefreshCw size={12} className="animate-spin-fast text-sky-400" />
                    Splitting video into {chunkSeconds ? Math.round(chunkSeconds / 60) : 2}-minute parts…
                  </div>
                ) : (
                  <div className="grid max-h-52 gap-2 overflow-y-auto pr-1 [grid-template-columns:repeat(auto-fill,minmax(150px,1fr))]">
                    {partStats.stats.map((stat) => {
                      const state = partState(stat);
                      const progress = partProgress(stat);
                      const done = partDubbed(stat);
                      return (
                        <button
                          key={stat.index}
                          onClick={() => seekTo(stat.start)}
                          title={`Part ${stat.index} · ${formatTimecode(stat.start)} – ${formatTimecode(stat.end)} (${formatTimecode(stat.end - stat.start)}) · ${done} of ${stat.speech} lines dubbed`}
                          className={`rounded-xl border p-2.5 text-left transition hover:border-sky-500/50 ${state === 'complete'
                              ? 'border-emerald-500/30 bg-emerald-500/5'
                              : state === 'processing'
                                ? 'border-amber-500/40 bg-amber-500/5'
                                : state === 'no-speech'
                                  ? 'border-white/5 bg-slate-950/60'
                                  : 'border-white/10 bg-slate-950/60'
                            }`}
                        >
                          <div className="flex items-center justify-between gap-1">
                            <span className={`text-xs font-medium ${state === 'complete' ? 'text-emerald-200' : state === 'processing' ? 'text-amber-200' : 'text-slate-300'}`}>
                              Part {stat.index}
                            </span>
                            <span className="flex items-center gap-1.5">
                              <span className="rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[9px] text-slate-400">
                                {formatTimecode(stat.end - stat.start).replace(/\.\d+$/, '')}
                              </span>
                              {state === 'processing' ? (
                                <RefreshCw size={10} className="animate-spin-fast text-amber-300" />
                              ) : (
                                <span className={`h-1.5 w-1.5 rounded-full ${state === 'complete' ? 'bg-emerald-400' : state === 'pending' ? 'bg-slate-600' : 'bg-slate-700'}`} />
                              )}
                            </span>
                          </div>
                          <p className="mt-0.5 font-mono text-[9px] text-slate-600">
                            {formatTimecode(stat.start)} – {formatTimecode(stat.end)}
                          </p>
                          {state === 'no-speech' ? (
                            <p className="mt-1.5 text-[9px] text-slate-600">No speech detected</p>
                          ) : (
                            <>
                              <div className="mt-1.5 h-1 overflow-hidden rounded-full bg-slate-800">
                                <div
                                  className={`h-full rounded-full ${state === 'complete' ? 'bg-emerald-400' : 'bg-amber-400'}`}
                                  style={{ width: `${progress}%` }}
                                />
                              </div>
                              <p className="mt-1 text-[9px] text-slate-500">
                                {state === 'processing' ? 'Dubbing… ' : ''}{done}/{stat.speech} lines
                              </p>
                            </>
                          )}
                        </button>
                      );
                    })}
                  </div>
                )}
              </div>
            )}

            {transcript.length > 0 && project.id && (
                <DubbingTrackEditor
                  key={project.id}
                  projectId={project.id}
                  segments={transcript}
                  audio={dubAudioSegments}
                  targetLanguage={targetLanguage}
                  provider={effectiveVoiceEngine}
                  speed={voiceSpeed}
                  currentTime={currentTime}
                  videoDuration={projectDurationSeconds}
                  maxHeight={workflowCardHeight || undefined}
                  onMeasureMaxHeight={measureWorkflowCard}
                  onSeek={seekTo}
                  onNotice={setNotice}
                  onOpenWebGemini={openWebGeminiAssist}
                />
              )}

            {/* Processing log */}
            <div className="shrink-0 rounded-2xl border border-white/10 bg-slate-900/80 p-4">
              <div className="mb-3 flex items-center justify-between">
                <p className="text-[10px] uppercase tracking-[0.22em] text-slate-500">Processing log</p>
                <button
                  onClick={clearLog}
                  disabled={processingLog.length === 0}
                  title="Clear log"
                  className="text-slate-500 hover:text-slate-300 transition disabled:opacity-30"
                >
                  <Trash2 size={12} />
                </button>
              </div>
              <div ref={logScrollRef} className="h-44 space-y-1 overflow-y-auto rounded-lg border border-white/5 bg-black/40 p-2 font-mono text-[10px] leading-4">
                {processingLog.length === 0 && (
                  <p className="text-slate-600">Waiting for activity. Progress from Import, Chunk, Transcribe, Translate, Dub, and Export appears here.</p>
                )}
                {processingLog.map((entry) => (
                  <div key={entry.id} className="flex gap-1.5">
                    <span className="shrink-0 text-slate-600">{entry.time}</span>
                    <span className={entry.level === 'error' ? 'text-rose-300' : entry.level === 'success' ? 'text-emerald-300' : 'text-slate-300'}>
                      {entry.message}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </section>

        <aside className="bg-slate-950/70 p-4">
          <div className="mb-5 rounded-2xl border border-white/10 bg-slate-900/80 p-4">
            <div className="mb-3 flex items-center justify-between">
              <p className="text-[10px] uppercase tracking-[0.22em] text-slate-500">Inspector</p>
              <Cog size={14} className="text-slate-400" />
            </div>
            <div className="space-y-4">
              <div>
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Voice engine &amp; acting</label>
                <select
                  value={ttsProvider}
                  onChange={(event) => { const next = event.target.value; setTtsProvider(next); localStorage.setItem('dubvibe-tts-provider', next); if (next !== 'gemini' && next !== 'openai') { setTtsModel(''); localStorage.removeItem('dubvibe-tts-model'); } }}
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200"
                >
                  <option value="auto">Auto — best available</option>
                  <option value="gemini">Google Gemini TTS (premium)</option>
                  <option value="openai">OpenAI TTS</option>
                  <option value="edge">Edge TTS (free · Fast)</option>
                  <option value="edge_warp">Edge TTS (WARP · via Cloudflare local proxy)</option>
                  <option value="voxcpm2" disabled={voxcpmUnavailable}>
                    {voiceCapabilities['voxcpm2']?.installed === false
                      ? 'VoxCPM2 (offline, EN/KM) — download in AI Models'
                      : !voxcpmLanguageOk ? 'VoxCPM2 (offline, EN/KM) — target must be English or Khmer' : 'VoxCPM2 (offline, EN/KM)'}
                  </option>
                  <option value="voxcpm_clone" disabled={voxcpmUnavailable}>
                    {voiceCapabilities['voxcpm2']?.installed === false
                      ? 'VoxCPM2 Voice Clone (EN/KM) — download in AI Models'
                      : !voxcpmLanguageOk ? 'VoxCPM2 Voice Clone (EN/KM) — target must be English or Khmer' : 'VoxCPM2 Voice Clone (EN/KM, own voice)'}
                  </option>
                  <option value="voxcpm_onnx" disabled={voxcpmOnnxUnavailable}>
                    {voiceCapabilities['voxcpm_onnx']?.installed === false
                      ? 'VoxCPM2 ONNX 4-bit Fast (offline, EN/KM) — install in AI Models'
                      : !voxcpmLanguageOk ? 'VoxCPM2 ONNX 4-bit Fast (offline, EN/KM) — target must be English or Khmer' : 'VoxCPM2 ONNX 4-bit Fast (offline, EN/KM)'}
                  </option>
                  <option value="voxcpm_onnx_clone" disabled={voxcpmOnnxUnavailable}>
                    {voiceCapabilities['voxcpm_onnx']?.installed === false
                      ? 'VoxCPM2 ONNX Voice Clone (EN/KM) — install in AI Models'
                      : !voxcpmLanguageOk ? 'VoxCPM2 ONNX Voice Clone (EN/KM) — target must be English or Khmer' : 'VoxCPM2 ONNX Voice Clone (EN/KM, own voice)'}
                  </option>
                </select>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">
                  {ttsProvider === 'auto'
                    ? `Auto runs ${VOICE_ENGINE_LABELS[effectiveVoiceEngine] ?? effectiveVoiceEngine} for ${targetLanguage}.`
                    : engineSupportsLanguage(ttsProvider, targetLanguage)
                      ? `Dubs ${targetLanguage} with ${VOICE_ENGINE_LABELS[ttsProvider] ?? ttsProvider}${ttsModel ? ` · ${ttsModel}` : ''}.`
                      : `${VOICE_ENGINE_LABELS[ttsProvider] ?? ttsProvider} does not list ${targetLanguage}; the dub falls back to another engine.`}
                </p>
                {ttsProvider === 'edge_warp' && (
                  <>
                    <div className={`mt-2 rounded-lg border px-2.5 py-2 text-[10px] leading-4 ${
                      edgeWarpOn
                        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-100'
                        : 'border-orange-500/30 bg-orange-500/10 text-orange-200'
                    }`}>
                      <div className="flex items-center justify-between gap-2">
                        <span className="inline-flex items-center gap-1.5 font-semibold tracking-wide">
                          <span className={`h-1.5 w-1.5 rounded-full ${
                            edgeWarpChecking
                              ? 'animate-pulse bg-amber-300'
                              : edgeWarpOn ? 'bg-emerald-400' : 'bg-orange-400'
                          }`} />
                          WARP: {edgeWarpChecking ? 'CHECKING…' : edgeWarpOn ? 'ON' : 'OFF'}
                        </span>
                        <button
                          type="button"
                          onClick={() => void refreshEdgeWarpStatus()}
                          title="Re-check WARP status"
                          className="flex items-center gap-1 text-[10px] text-slate-300 transition hover:text-white"
                        >
                          <RefreshCw size={10} className={edgeWarpStatusLoading ? 'animate-spin-fast' : ''} />
                          Check
                        </button>
                      </div>
                      <p className={`mt-1 break-words ${edgeWarpOn ? 'text-emerald-200/75' : 'text-orange-200/80'}`}>
                        {edgeWarpDetail}
                      </p>
                    </div>
                    <EdgeWarpPoolPanel />
                  </>
                )}
                {(ttsProvider === 'voxcpm2' || ttsProvider === 'voxcpm_clone') && (
                  <button
                    type="button"
                    onClick={() => setShowVoxCpmStudio(true)}
                    className="mt-2 flex w-full items-center justify-between rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:border-emerald-400/60 hover:bg-emerald-500/20"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <AudioLines size={13} />
                      Open VoxCPM Studio
                    </span>
                    <span className="text-[10px] text-emerald-300/80">
                      {ttsProvider === 'voxcpm_clone' ? 'References & GPU' : 'Style & GPU'}
                    </span>
                  </button>
                )}
                {ttsProvider === 'gemini' && (
                  geminiModels.length ? (
                    <select
                      value={ttsModel}
                      onChange={(event) => { setTtsModel(event.target.value); localStorage.setItem('dubvibe-tts-model', event.target.value); }}
                      className="mt-2 w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                    >
                      <option value="">Default model</option>
                      {geminiModels.map((name) => <option key={name} value={name}>{name}</option>)}
                    </select>
                  ) : (
                    <p className="mt-1 text-[10px] text-amber-300">Test the Gemini connection in API Settings to list its available models.</p>
                  )
                )}
                {ttsProvider === 'openai' && (
                  <select
                    value={ttsModel}
                    onChange={(event) => { setTtsModel(event.target.value); localStorage.setItem('dubvibe-tts-model', event.target.value); }}
                    className="mt-2 w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                  >
                    <option value="gpt-4o-mini-tts">gpt-4o-mini-tts (steerable)</option>
                    <option value="tts-1">tts-1</option>
                    <option value="tts-1-hd">tts-1-hd</option>
                  </select>
                )}
                {providerCaps && !providerCaps.style_control && (
                  <p className="mt-1 text-[10px] text-slate-500">Emotion control: not supported by the selected provider.</p>
                )}
                {(!ttsProvider || ttsProvider === 'auto' || (providerCaps && providerCaps.style_control)) && (
                  <>
                    <label className="mt-2 block text-[10px] uppercase tracking-[0.14em] text-slate-500">Emotion</label>
                    <select
                      value={voiceEmotion}
                      onChange={(event) => { setVoiceEmotion(event.target.value); localStorage.setItem('dubvibe-emotion', event.target.value); }}
                      className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-xs text-slate-200"
                    >
                      <option value="Auto">Auto — analyzed per line</option>
                      {(voiceCapabilities.emotions ?? []).map((emotion) => <option key={emotion} value={emotion}>{emotion}</option>)}
                    </select>
                    <label className="mt-2 block text-[10px] text-slate-500">
                      Acting intensity: {voiceIntensity}%
                      <input
                        type="range"
                        min={0}
                        max={100}
                        value={voiceIntensity}
                        onChange={(event) => { setVoiceIntensity(Number(event.target.value)); localStorage.setItem('dubvibe-voice-intensity', String(event.target.value)); }}
                        className="mt-1 block w-full accent-sky-500"
                      />
                    </label>
                  </>
                )}
                <label className="mt-2 block text-[10px] text-slate-500">
                  Speaking speed: {Math.round(voiceSpeed * 100)}%{voiceSpeed < 1 ? ' (slower)' : ' (normal)'}
                  <input
                    type="range"
                    min={0.5}
                    max={1}
                    step={0.05}
                    value={voiceSpeed}
                    onChange={(event) => { setVoiceSpeed(Number(event.target.value)); localStorage.setItem('dubvibe-voice-speed', String(event.target.value)); }}
                    title="Slows the generated voice."
                    className="mt-1 block w-full accent-sky-500"
                  />
                </label>
                <label className="mt-2 flex items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={actingEnabled}
                    onChange={(event) => { setActingEnabled(event.target.checked); localStorage.setItem('dubvibe-acting', String(event.target.checked)); }}
                    className="h-4 w-4 accent-sky-500"
                  />
                  Acting analysis (context-aware delivery)
                </label>
                <label className="mt-1 flex items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={openaiActing}
                    onChange={(event) => { setOpenaiActing(event.target.checked); localStorage.setItem('dubvibe-openai-acting', String(event.target.checked)); }}
                    className="h-4 w-4 accent-violet-500"
                  />
                  Use OpenAI for acting analysis (needs key)
                </label>
                <label className="mt-1 flex items-center gap-2 text-xs text-slate-300">
                  <input
                    type="checkbox"
                    checked={openaiReview}
                    onChange={(event) => { setOpenaiReview(event.target.checked); localStorage.setItem('dubvibe-openai-review', String(event.target.checked)); }}
                    className="h-4 w-4 accent-violet-500"
                  />
                  OpenAI translation review (costs per line)
                </label>
                <div className="mt-3 rounded-lg border border-white/10 bg-slate-950/70 p-2">
                  <p className="mb-1 text-[10px] uppercase tracking-[0.14em] text-slate-500">Line preview</p>
                  <input
                    value={previewText}
                    onChange={(event) => setPreviewText(event.target.value)}
                    placeholder={transcript.find((segment) => segment.translation)?.translation ?? 'Type a line to test the voice...'}
                    className="w-full rounded border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
                  />
                  <div className="mt-1.5 flex items-center gap-2">
                    <button
                      onClick={() => void handlePreviewLine()}
                      disabled={previewBusy || busy}
                      className="rounded border border-sky-500/30 bg-sky-500/10 px-2 py-1 text-[10px] font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                    >
                      {previewBusy ? 'Generating...' : 'Generate preview'}
                    </button>
                    {previewAudio && <audio src={previewAudio} controls className="h-8 flex-1" />}
                  </div>
                </div>
              </div>
              <div>
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Target language</label>
                <select
                  value={targetLanguage}
                  onChange={(event) => {
                    setTargetLanguage(event.target.value);
                    localStorage.setItem('dubvibe-target-language', event.target.value);
                  }}
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200"
                >
                  {TARGET_LANGUAGES.map((language) => (
                    <option key={language.code} value={language.name}>{language.name}</option>
                  ))}
                </select>
              </div>
              <div>
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Voice</label>
                <select
                  value={voiceChoiceIsValid ? selectedVoice : selectableVoices[0]?.id ?? ''}
                  onChange={(event) => { setSelectedVoice(event.target.value); localStorage.setItem('dubvibe-voice', event.target.value); }}
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200"
                >
                  {canMixVoices && <option value="mixed">Mixed — male &amp; female</option>}
                  {selectableVoices.map((voice) => (
                    <option key={voice.id} value={voice.id}>{voice.label}</option>
                  ))}
                </select>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">{voiceHint}</p>
                {selectedVoice === 'mixed' && (
                  <p className="mt-1 text-[10px] text-slate-500">Alternates male and female voices at conversation pauses. For exact per-person voices, run Detect speakers.</p>
                )}
              </div>
              <div>
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Translation engine</label>
                <select
                  value={translationProvider}
                  onChange={(event) => { setTranslationProvider(event.target.value); localStorage.setItem('dubvibe-translation-provider', event.target.value); }}
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200"
                >
                  <option value="auto">Auto — Qwen3 4B local first, Google fallback</option>
                  <option value="qwen">Qwen3 4B (local only — no online)</option>
                  <option value="nllb" disabled={!nllbModel?.installed}>
                    {nllbModel?.installed ? 'NLLB-200 (offline)' : 'NLLB-200 (offline) — download in AI Models'}
                  </option>
                  <option value="argos">Argos Translate (offline)</option>
                  <option value="google">Google Translate (online)</option>
                  <option value="gemini" disabled={!engineReady('gemini')}>
                    Google Gemini (online){engineSuffix('gemini')}
                  </option>
                  <option value="openai" disabled={!engineReady('openai')}>
                    OpenAI (online){engineSuffix('openai')}
                  </option>
                  <option value="codecraft" disabled={!engineReady('codecraft')}>
                    CodeCraft (online){engineSuffix('codecraft')}
                  </option>
                  <option value="gemini_web" disabled={!engineReady('gemini_web')}>
                    Gemini web (Chrome profile){engineSuffix('gemini_web')}
                  </option>
                  <option value="9router" disabled={!gateways?.['9router']?.running}>
                    9Router AI Gateway (Port 20128){gateways?.['9router']?.running
                      ? ` — ${gateways['9router'].translate_model}`
                      : ' — start in AI Models'}
                  </option>
                  <option value="gemini_web2api" disabled={!gateways?.['gemini_web2api']?.running}>
                    Gemini Web2API Bridge (0-Token · Port 8007){gateways?.['gemini_web2api']?.running
                      ? ` — ${gateways['gemini_web2api'].translate_model}`
                      : ' — start in AI Models'}
                  </option>
                  <option value="web_gemini">
                    Web Gemini Chat (Free Copy / Paste){engineSuffix('web_gemini')}
                  </option>
                  <option value="custom" disabled={!customApi?.configured}>
                    Custom API (online){customApi?.configured
                      ? ` — ${customApi.primary || customApi.model}${customApi.models.length > 1 ? ` +${customApi.models.length - 1} fallback` : ''}`
                      : ' — configure in API Settings'}
                  </option>
                </select>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">
                  {translationProvider === 'gemini' || translationProvider === 'openai'
                    ? 'Paid engine: every translated line is a billed API request. Uses the same key as the voice engine.'
                    : translationProvider === 'codecraft'
                      ? 'CodeCraft free tier: 1M tokens/month, no card required. Translation only — it has no voice engine.'
                      : translationProvider === 'web_gemini'
                        ? 'Web Gemini Chat: free manual Copy/Paste — builds the prompt, opens gemini.google.com, and applies your pasted reply with Khmer mixed-script checks. No API key, no network request from the app.'
                      : translationProvider === 'gemini_web'
                        ? 'Gemini web: one Chrome window types a batch of subtitle lines into gemini.google.com and reads the answer. Signed-in profile only, nothing is uploaded, and it runs one batch at a time.'
                      : translationProvider === '9router'
                        ? `9Router AI Gateway (Port 20128): routes batch translation through your local multi-account 9Router server (${gateways?.['9router']?.translate_model ?? 'ag/gemini-4-hydrogen-low'}).`
                      : translationProvider === 'gemini_web2api'
                        ? `Gemini Web2API Bridge (Port 8007): 0-token local browser-cookie bridge (${gateways?.['gemini_web2api']?.translate_model ?? 'gemini-auto'}).`
                      : translationProvider === 'custom'
                        ? `Custom API: ${customApi?.base_url ?? 'not configured'}${customApi?.primary ? ` (${customApi.primary}${customApi.models.length > 1 ? ` +${customApi.models.length - 1} fallback` : ''})` : ''}. Every line is a request to that endpoint; it is used for translation only.`
                        : translationProvider === 'qwen'
                        ? 'Local and free: Qwen3 4B only. If it cannot start, translation stops with an error — Google is never contacted.'
                        : 'Auto tries Qwen3 4B (local) first, then Argos, then Google Translate. Online API keys are only used when you pick that engine.'}
                  {translationProvider !== 'web_gemini' && (
                    <> A line that fails moves to the next engine in this chain.</>
                  )}
                </p>
                <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[10px] text-slate-500">
                  <label className="flex items-center gap-1.5" title="Ignore the saved translations and the memory for this run">
                    <input
                      type="checkbox"
                      checked={retranslateAll}
                      onChange={(event) => setRetranslateAll(event.target.checked)}
                    />
                    Re-translate every line
                  </label>
                  <span>
                    Memory: {translationCache?.entries ?? 0} line{(translationCache?.entries ?? 0) === 1 ? '' : 's'}
                  </span>
                  <button
                    onClick={() => void clearTranslationCache()}
                    disabled={(translationCache?.entries ?? 0) === 0}
                    className="rounded border border-white/10 bg-slate-900 px-2 py-0.5 text-[10px] text-slate-300 transition hover:bg-slate-800 disabled:opacity-40"
                    title="Forget every remembered line, so the next run goes to the engine"
                  >
                    Clear cache
                  </button>
                </div>
              </div>
              <div className="border-t border-white/10 pt-3">
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Video chunking</label>
                <select value={chunkSelection} onChange={(event) => setChunkSelection(event.target.value)} className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200">
                  <option value="">Off — dub the whole video</option>
                  <option value="1">Auto-cut into 1-minute parts</option>
                  <option value="2">Auto-cut into 2-minute parts</option>
                  <option value="3">Auto-cut into 3-minute parts</option>
                  <option value="4">Auto-cut into 4-minute parts</option>
                  <option value="5">Auto-cut into 5-minute parts</option>
                  <option value="10">Auto-cut into 10-minute parts</option>
                  <option value="15">Auto-cut into 15-minute parts</option>
                </select>
                {videoChunks.length > 0 && (
                  <p className="mt-1 text-[10px] text-slate-400">
                    {chunkSeconds != null && chunkSeconds > 0
                      ? `${videoChunks.length} parts · ${Math.round(chunkSeconds / 60)} min each · timeline shows the part markers`
                      : `${videoChunks.length} merged parts · timeline shows the part markers`}
                  </p>
                )}
                {videoChunks.length > 0 && (
                  <div className="mt-2 flex flex-wrap gap-1">
                    {videoChunks.map((chunk) => {
                      const dubbed = dubAudioSegments.some((segment) => segment.start >= chunk.start && segment.start < chunk.start + chunk.duration);
                      return (
                        <span
                          key={`chip-${chunk.index}`}
                          title={`Part ${chunk.index} · ${formatTimecode(chunk.start)}${dubbed ? ' · dubbed' : ' · not dubbed yet'}`}
                          className={`rounded border px-1.5 py-0.5 text-[10px] font-medium ${dubbed
                            ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                            : 'border-white/10 bg-slate-900 text-slate-400'
                            }`}
                        >
                          P{chunk.index}{dubbed ? ' ✓' : ''}
                        </span>
                      );
                    })}
                  </div>
                )}
                <button
                  onClick={() => void handleChunk()}
                  disabled={busy || apiAvailable !== true || !hasMedia}
                  className="mt-2 w-full rounded-lg border border-white/10 bg-slate-800 px-3 py-2 text-xs font-medium text-slate-200 hover:border-sky-500/50 hover:bg-slate-700 transition disabled:cursor-not-allowed disabled:opacity-40"
                >
                  {busy ? 'Working...' : videoChunks.length === 0
                    ? chunkSelection ? 'Split video now' : 'No split needed'
                    : chunkSelection ? 'Re-split with new length' : 'Remove split'}
                </button>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">
                  Long videos are cut into parts before dubbing, so transcription and dubbing run chunk by chunk with the original timeline preserved. START DUBBING splits automatically when a length is selected.
                </p>
              </div>
              <div className="border-t border-white/10 pt-3">
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Audio separation</label>
                {separated ? (
                  <p className="text-xs leading-4 text-emerald-300">
                    ✓ Original dialogue is replaced by the dub (Demucs 4-stem Studio separator). Choose which layers stay in the mix — the bed mutes/ducks across every original dialogue span and recovers between lines.
                  </p>
                ) : (
                  <p className="text-[10px] leading-4 text-slate-500">
                    Split the original audio into voice vs. music vs. other instruments/SFX (runs locally with the Demucs 4-stem Studio separator). Runs automatically before Transcribe; first run downloads the model, and separation takes a while on CPU.
                  </p>
                )}
                {separated && (
                  <div className="mt-2 space-y-1.5">
                    <label
                      className={`flex items-center gap-2 text-xs ${preserveOriginalAudio ? 'text-slate-300' : 'text-slate-500'}`}
                      title={preserveOriginalAudio ? undefined : 'Enable "Keep sound & music under dub" below to include sound effects'}
                    >
                      <input
                        type="checkbox"
                        checked={keepSfx && preserveOriginalAudio}
                        disabled={!preserveOriginalAudio}
                        onChange={(event) => {
                          setKeepSfx(event.target.checked);
                          localStorage.setItem('dubvibe-keep-sfx', String(event.target.checked));
                          setExportFiles(null);
                        }}
                        className="h-4 w-4 accent-sky-500 disabled:opacity-40"
                      />
                      Original other instruments, SFX &amp; ambience
                    </label>
                    <label
                      className={`flex items-center gap-2 text-xs ${preserveOriginalAudio ? 'text-slate-300' : 'text-slate-500'}`}
                      title={preserveOriginalAudio ? undefined : 'Enable "Keep sound & music under dub" below to include music'}
                    >
                      <input
                        type="checkbox"
                        checked={keepMusic && preserveOriginalAudio}
                        disabled={!preserveOriginalAudio}
                        onChange={(event) => {
                          setKeepMusic(event.target.checked);
                          localStorage.setItem('dubvibe-keep-music', String(event.target.checked));
                          setExportFiles(null);
                        }}
                        className="h-4 w-4 accent-sky-500 disabled:opacity-40"
                      />
                      Original music
                    </label>
                    {!preserveOriginalAudio ? (
                      <p className="text-[10px] text-amber-300/80">
                        Paused — enable &ldquo;Keep sound &amp; music under dub&rdquo; below to include SFX &amp; music in exports.
                      </p>
                    ) : (
                      <p className="text-[10px] leading-4 text-slate-500">
                        Original dialogue: OFF — replaced by the AI dubbed voice. Keep both SFX &amp; Music on for full movie sound (impact SFX like explosions or thunder often sit in the drums/bass layer).
                      </p>
                    )}
                    <div className="pt-1">
                      <p className="mb-1 text-[10px] uppercase tracking-[0.14em] text-slate-500">Preview stems</p>
                      <div className="grid grid-cols-2 gap-1.5">
                        {([
                          ['bed', 'Music + SFX'],
                          ['voices', 'Original voice'],
                          ['music', 'Music only'],
                          ['sfx', 'SFX only'],
                          ['nonverbal', 'Vocalizations'],
                        ] as const).map(([stem, label]) => {
                          const active = playingStem === stem;
                          return (
                            <button
                              key={stem}
                              type="button"
                              onClick={() => toggleStemPreview(stem)}
                              disabled={busy}
                              className={`flex items-center justify-center gap-1 rounded-md border px-2 py-1 text-[11px] transition disabled:opacity-40 ${active
                                ? 'border-sky-400/60 bg-sky-500/20 text-sky-200'
                                : 'border-white/10 bg-slate-900/70 text-slate-300 hover:border-sky-500/40 hover:text-white'
                                }`}
                            >
                              {active ? <Pause size={11} /> : <Play size={11} />}
                              <span>{active ? 'Stop' : label}</span>
                            </button>
                          );
                        })}
                      </div>
                    </div>
                    <div className="rounded-lg border border-white/10 bg-slate-950/60 p-2">
                      <label className="flex items-center gap-2 text-xs text-slate-300">
                        <input
                          type="checkbox"
                          checked={keepNonverbal}
                          onChange={(event) => {
                            setKeepNonverbal(event.target.checked);
                            localStorage.setItem('dubvibe-keep-nonverbal', String(event.target.checked));
                            setExportFiles(null);
                          }}
                          className="h-4 w-4 accent-sky-500"
                        />
                        Preserve emotional vocalizations (screams, laughs, cries, gasps)
                      </label>
                      <label className="mt-2 block text-[10px] text-slate-400">
                        Vocalization layer level: {Math.round(nonverbalVolume * 100)}%
                        <input
                          type="range"
                          min="0"
                          max="1"
                          step="0.05"
                          value={nonverbalVolume}
                          disabled={!keepNonverbal}
                          onChange={(event) => {
                            const volume = Number(event.target.value);
                            setNonverbalVolume(volume);
                            localStorage.setItem('dubvibe-nonverbal-volume', String(volume));
                            setExportFiles(null);
                          }}
                          className="mt-1 block w-full accent-sky-500 disabled:opacity-40"
                        />
                      </label>
                      <div className="mt-2 flex items-center justify-between">
                        <p className="text-[10px] uppercase tracking-[0.14em] text-slate-500">
                          Detected vocal events ({vocalEvents.length})
                        </p>
                        <button
                          type="button"
                          onClick={() => { void refreshVocalEvents(); }}
                          disabled={busy}
                          className="rounded border border-white/10 px-1.5 py-0.5 text-[10px] text-slate-400 hover:text-slate-200 disabled:opacity-40"
                        >
                          Refresh
                        </button>
                      </div>
                      {vocalEvents.length === 0 ? (
                        <p className="mt-1 text-[10px] text-slate-500">
                          No non-speech vocalizations detected. Run Transcribe to refine detection with word timing.
                        </p>
                      ) : (
                        <div className="mt-1.5 max-h-44 space-y-1 overflow-y-auto pr-0.5">
                          {vocalEvents.map((event) => {
                            const active = playingVocalEvent === event.id;
                            const kept = event.action === 'keep';
                            return (
                              <div
                                key={event.id}
                                className={`rounded border px-1.5 py-1 text-[10px] ${kept ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/60'}`}
                              >
                                <div className="flex items-center justify-between gap-1.5">
                                  <span className="truncate font-mono text-slate-300">
                                    {event.start.toFixed(2)}–{event.end.toFixed(2)}s · {event.type}
                                    {event.text ? ` · “${event.text}”` : ''}
                                  </span>
                                  <div className="flex shrink-0 items-center gap-1">
                                    <button
                                      type="button"
                                      onClick={() => toggleVocalEventPreview(event.id)}
                                      disabled={busy}
                                      title="Audition this vocal event"
                                      className="rounded border border-white/10 px-1 py-0.5 text-slate-300 hover:border-sky-500/40 disabled:opacity-40"
                                    >
                                      {active ? <Pause size={10} /> : <Play size={10} />}
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => { void handleVocalEventAction(event.id, kept ? 'remove' : 'keep'); }}
                                      disabled={busy}
                                      className={`rounded border px-1.5 py-0.5 font-medium transition disabled:opacity-40 ${kept
                                        ? 'border-emerald-500/40 bg-emerald-500/15 text-emerald-200'
                                        : 'border-rose-500/40 bg-rose-500/10 text-rose-200'}`}
                                    >
                                      {kept ? 'Keep' : 'Remove'}
                                    </button>
                                  </div>
                                </div>
                              </div>
                            );
                          })}
                        </div>
                      )}
                    </div>
                  </div>
                )}
              </div>
              <div className="border-t border-white/10 pt-3">
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Characters</label>
                {characters.speakers.length === 0 ? (
                  <p className="text-[10px] text-slate-500">Transcribe first — every detected speaker becomes a character with its own voice.</p>
                ) : (
                  <div className="space-y-2">
                    {characters.speakers.map((name) => {
                      const saved = (characters.characters[name] ?? {}) as { provider?: string; voice?: string; gender?: string };
                      const edit = charEdits[name] ?? {};
                      const charProvider = edit.provider ?? saved.provider ?? 'auto';
                      const currentVoice = edit.voice ?? saved.voice ?? '';
                      const options = voiceOptionsFor(charProvider, targetLanguage);
                      // Gender auto-assign stores neural ids; always show the
                      // saved voice even when it is not in the standard list.
                      if (currentVoice && !options.some((voice) => voice.id === currentVoice)) {
                        options.unshift({ id: currentVoice, label: currentVoice });
                      }
                      return (
                        <div key={name} className="rounded-lg border border-white/10 bg-slate-950/70 p-2">
                          <p className="text-xs font-medium text-slate-200">
                            {name}
                            {saved.gender && (
                              <span className={`ml-1.5 rounded px-1 py-0.5 text-[9px] font-semibold align-middle ${saved.gender === 'Female' ? 'bg-pink-500/20 text-pink-200' : 'bg-sky-500/20 text-sky-200'}`}>
                                {saved.gender}
                              </span>
                            )}
                          </p>
                          <div className="mt-1 flex gap-1.5">
                            <select
                              value={charProvider}
                              onChange={(event) => setCharEdits((prev) => ({ ...prev, [name]: { ...prev[name], provider: event.target.value } }))}
                              className="w-1/2 rounded border border-white/10 bg-slate-950 px-1.5 py-1 text-[10px] text-slate-200"
                            >
                              <option value="auto">Auto</option>
                              <option value="gemini">Gemini</option>
                              <option value="openai">OpenAI</option>
                              <option value="edge">Edge</option>
                            </select>
                            <select
                              value={currentVoice}
                              onChange={(event) => setCharEdits((prev) => ({ ...prev, [name]: { ...prev[name], voice: event.target.value } }))}
                              className="min-w-0 flex-1 rounded border border-white/10 bg-slate-950 px-1.5 py-1 text-[10px] text-slate-200"
                            >
                              <option value="">Default voice</option>
                              {options.map((voice) => <option key={voice.id} value={voice.id}>{voice.label}</option>)}
                            </select>
                          </div>
                        </div>
                      );
                    })}
                    {Object.keys(charEdits).length > 0 && (
                      <div className="flex gap-1.5">
                        <button
                          onClick={() => void handleSaveCharacters()}
                          disabled={busy}
                          className="rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-1 text-[10px] font-medium text-emerald-200 hover:bg-emerald-500/25 transition disabled:opacity-40"
                        >
                          Save character voices
                        </button>
                        <button onClick={() => setCharEdits({})} className="rounded border border-white/10 px-2 py-1 text-[10px] text-slate-400 hover:text-slate-200">
                          Discard
                        </button>
                      </div>
                    )}
                  </div>
                )}
              </div>
              <div className="border-t border-white/10 pt-3">
                <label className="block text-xs text-slate-400">
                  Dub voice level: {Math.round(dubVoiceVolume * 100)}%
                  <input
                    type="range"
                    min="0.5"
                    max="2.5"
                    step="0.1"
                    value={dubVoiceVolume}
                    onChange={(event) => {
                      const volume = Number(event.target.value);
                      setDubVoiceVolume(volume);
                      localStorage.setItem('dubvibe-dub-voice-volume', String(volume));
                      setExportFiles(null);
                    }}
                    className="mt-1.5 mb-3 block w-full accent-sky-500"
                  />
                </label>
                <label className="flex items-center gap-2 text-sm text-slate-200">
                  <input
                    type="checkbox"
                    checked={preserveOriginalAudio}
                    onChange={(event) => {
                      setPreserveOriginalAudio(event.target.checked);
                      localStorage.setItem('dubvibe-preserve-audio', String(event.target.checked));
                      setExportFiles(null);
                    }}
                    className="h-4 w-4 accent-sky-500"
                  />
                  {separated ? 'Keep sound & music under dub (original voice removed)' : 'Keep original audio under dub'}
                </label>
                {preserveOriginalAudio && (
                  <label className="mt-2 flex items-center gap-2 text-xs text-slate-300" title="Original audio stays at full volume in gaps and drops to the slider level across every original dialogue span (not only while the dub clip is loud)">
                    <input
                      type="checkbox"
                      checked={autoDuck}
                      onChange={(event) => {
                        setAutoDuck(event.target.checked);
                        localStorage.setItem('dubvibe-auto-duck', String(event.target.checked));
                        setExportFiles(null);
                      }}
                      className="h-4 w-4 accent-sky-500"
                    />
                    Auto-duck during dub voice (movie feel)
                  </label>
                )}
                {preserveOriginalAudio && autoDuck && (
                  <div className="mt-2 grid grid-cols-1 gap-2 rounded-lg border border-white/10 bg-slate-950/60 p-2">
                    <label className="flex items-center justify-between gap-2 text-[11px] text-slate-300">
                      <span>Ducking engine</span>
                      <select
                        value={duckMode}
                        onChange={(event) => {
                          const next = event.target.value === 'sidechain' ? 'sidechain' : 'envelope';
                          setDuckMode(next);
                          localStorage.setItem('dubvibe-duck-mode', next);
                          setExportFiles(null);
                        }}
                        className="rounded border border-white/10 bg-slate-900 px-2 py-1 text-[11px] text-slate-100"
                      >
                        <option value="envelope">Dialogue Span Envelope (Default)</option>
                        <option value="sidechain">Cinema Sidechain (Real-Time Voice)</option>
                      </select>
                    </label>
                    <label className="flex items-center gap-2 text-[11px] text-slate-300" title="Apply FFmpeg lookahead peak limiter (alimiter=0.92) before loudness normalization to stop clipping transients">
                      <input
                        type="checkbox"
                        checked={audioLimiter}
                        onChange={(event) => {
                          setAudioLimiter(event.target.checked);
                          localStorage.setItem('dubvibe-audio-limiter', String(event.target.checked));
                          setExportFiles(null);
                        }}
                        className="h-3.5 w-3.5 accent-sky-500"
                      />
                      Peak safety limiter (anti-clipping)
                    </label>
                  </div>
                )}
                {preserveOriginalAudio && <label className="mt-3 block text-xs text-slate-400">
                  {separated
                    ? `${autoDuck ? 'SFX/music duck level during dialogue' : 'SFX/music bed level'}: ${Math.round(effectiveOriginalVolume * 100)}%${effectiveOriginalVolume === 0 ? (autoDuck ? ' — bed silently mutes for the whole dialogue span, recovers between lines' : ' — dub voice only, bed muted') : ''}`
                    : `Original audio level: ${Math.round(effectiveOriginalVolume * 100)}%${effectiveOriginalVolume === 0 ? ' — dub voice only, original muted' : ''}`}
                  <input
                    type="range"
                    min="0"
                    max="1"
                    step="0.05"
                    value={effectiveOriginalVolume}
                    onChange={(event) => {
                      const volume = Number(event.target.value);
                      if (separated) {
                        setSeparatedBedVolume(volume);
                        localStorage.setItem('dubvibe-separated-duck-level', String(volume));
                      } else {
                        setOriginalAudioVolume(volume);
                        localStorage.setItem('dubvibe-original-volume', String(volume));
                      }
                      setExportFiles(null);
                    }}
                    className="mt-2 block w-full accent-sky-500"
                  />
                </label>}
              </div>
              <div className="border-t border-white/10 pt-3">
                <label className="mb-1 block text-xs uppercase tracking-[0.18em] text-slate-500">Export as</label>
                <select
                  value={exportMode}
                  onChange={(event) => {
                    setExportMode(event.target.value);
                    localStorage.setItem('dubvibe-export-mode', event.target.value);
                    setExportFiles(null);
                  }}
                  className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 text-sm text-slate-200"
                >
                  <option value="single">One combined video</option>
                  <option value="both">Combined video + separate parts</option>
                  <option value="parts">Separate parts only (Part 1…N)</option>
                </select>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">
                  Separate parts follow the video chunking above (Part 1, Part 2, …). Without chunking, export is always one combined video.
                </p>
                <label className="mb-1 mt-3 block text-xs uppercase tracking-[0.18em] text-slate-500">Export folder</label>
                <div className="flex gap-2">
                  <input
                    value={pickedFolder ? '' : exportFolderInput}
                    onChange={(event) => {
                      setExportFolderInput(event.target.value);
                      localStorage.setItem('dubvibe-export-folder', event.target.value);
                    }}
                    placeholder={defaultExportFolder ?? 'Default export folder'}
                    disabled={Boolean(pickedFolder)}
                    spellCheck={false}
                    className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-[11px] text-slate-200 disabled:opacity-40"
                  />
                  {folderPickerSupported && (
                    <button
                      onClick={() => void handlePickFolder()}
                      className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-2 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition"
                    >
                      Choose…
                    </button>
                  )}
                </div>
                {pickedFolder && (
                  <div className="mt-1 flex items-center justify-between gap-2">
                    <span
                      className="inline-flex items-center gap-1 rounded border border-emerald-500/40 bg-emerald-500/15 px-2 py-0.5 text-[10px] font-medium text-emerald-200"
                      title={`Files will be saved directly into the selected folder "${pickedFolder.name}"`}
                    >
                      Folder: {pickedFolder.name} ✓
                    </span>
                    <button
                      onClick={() => setPickedFolder(null)}
                      className="text-[10px] text-sky-400 hover:text-sky-300"
                    >
                      Clear selection
                    </button>
                  </div>
                )}
                <div className="mt-1 flex items-center justify-between gap-2">
                  <p className="text-[10px] leading-4 text-slate-500">
                    {folderPickerSupported
                      ? 'Use Choose… to pick any folder on disk — files are written there directly, no zip, no download.'
                      : 'Folder picker not supported in this browser — type the folder path above instead.'}
                  </p>
                  {exportFolderInput && !pickedFolder && (
                    <button
                      onClick={() => { setExportFolderInput(''); localStorage.removeItem('dubvibe-export-folder'); }}
                      className="shrink-0 text-[10px] text-sky-400 hover:text-sky-300"
                    >
                      Use default
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>

          <div className="mb-5 rounded-2xl border border-white/10 bg-slate-900/80 p-4">
            <div className="mb-3 flex items-center justify-between">
              <p className="text-[10px] uppercase tracking-[0.22em] text-slate-500">Provider health</p>
              <button
                onClick={() => void handleRefresh()}
                disabled={isRefreshing}
                title="Refresh Providers & AI Models"
                className="flex items-center gap-1.5 text-xs text-sky-400 hover:text-sky-300 transition"
              >
                <RefreshCw size={12} className={isRefreshing ? 'animate-spin-fast' : ''} />
                <span>Refresh</span>
              </button>
            </div>
            <div className="space-y-2">
              {providers.map((provider) => {
                const downloading = downloadingModel(provider.id);
                const working = workingProviderIds.has(provider.id);
                return (
                  <div key={provider.id} className="flex items-center justify-between rounded-lg border border-white/10 bg-slate-950/80 px-2 py-2 text-sm">
                    <div>
                      <p className="font-medium text-slate-200">{provider.name}</p>
                      <p className="text-[10px] uppercase tracking-[0.16em] text-slate-500">{provider.mode}</p>
                    </div>
                    {downloading ? (
                      <span className="flex items-center gap-1.5 rounded-full bg-amber-500/20 px-2 py-1 text-[10px] font-semibold text-amber-200">
                        <RefreshCw size={10} className="animate-spin-fast" />
                        {downloading.status === 'validating' ? 'Validating…' : `Downloading ${clampProgress(downloading.progress)}%`}
                      </span>
                    ) : working ? (
                      <span className="flex items-center gap-1.5 rounded-full bg-sky-500/20 px-2 py-1 text-[10px] font-semibold text-sky-200">
                        <RefreshCw size={10} className="animate-spin-fast" />
                        Working…
                      </span>
                    ) : provider.id === 'edge_warp' && provider.connected ? (
                      <span
                        title={edgeWarpDetail}
                        className={`rounded-full px-2 py-1 text-[10px] font-semibold ${
                          edgeWarpOn
                            ? 'bg-emerald-500/20 text-emerald-200'
                            : edgeWarpChecking
                              ? 'bg-amber-500/20 text-amber-200'
                              : 'bg-orange-500/20 text-orange-200'
                        }`}
                      >
                        {edgeWarpChecking ? 'WARP …' : `WARP ${edgeWarpOn ? 'ON' : 'OFF'}`}
                      </span>
                    ) : (
                      <span className={`rounded-full px-2 py-1 text-[10px] font-semibold ${provider.connected ? 'bg-emerald-500/20 text-emerald-200' : 'bg-orange-500/20 text-orange-200'}`}>
                        {provider.connected ? 'Connected' : 'Standby'}
                      </span>
                    )}
                  </div>
                );
              })}
            </div>
          </div>

        </aside>
      </main>

      {editingSegment && editDraft && (
        <div className="fixed bottom-6 right-6 z-40 w-96 rounded-2xl border border-indigo-500/30 bg-slate-950 p-4 shadow-2xl">
          <div className="mb-2 flex items-center justify-between">
            <div>
              <p className="text-sm font-semibold text-white">Edit segment</p>
              <p className="text-[10px] text-slate-500">
                {editingSegment.speaker} · {editDraft.start.toFixed(2)}s → {editDraft.end.toFixed(2)}s ({(editDraft.end - editDraft.start).toFixed(2)}s)
              </p>
            </div>
            <button onClick={() => { setEditingSegmentId(null); setEditDraft(null); }} className="rounded p-1 text-slate-500 hover:text-white transition">✕</button>
          </div>
          <label className="mb-1 block text-[10px] uppercase tracking-[0.14em] text-slate-500">Original text</label>
          <textarea
            value={editDraft.text}
            onChange={(event) => { setEditDraft({ ...editDraft, text: event.target.value }); }}
            rows={2}
            className="w-full rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
          />
          <label className="mb-1 mt-2 block text-[10px] uppercase tracking-[0.14em] text-slate-500">Translation (spoken by the dub)</label>
          <textarea
            value={editDraft.translation}
            onChange={(event) => { setEditDraft({ ...editDraft, translation: event.target.value }); }}
            rows={2}
            className="w-full rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
          />
          <div className="mt-2 grid grid-cols-2 gap-2">
            <label className="text-[10px] text-slate-500">
              Start (s)
              <input
                type="number"
                min={0}
                step={0.1}
                value={editDraft.start}
                onChange={(event) => { const v = Math.max(0, Number(event.target.value) || 0); setEditDraft({ ...editDraft, start: v }); }}
                className="mt-0.5 w-full rounded border border-white/10 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-200"
              />
            </label>
            <label className="text-[10px] text-slate-500">
              End (s)
              <input
                type="number"
                min={0}
                step={0.1}
                value={editDraft.end}
                onChange={(event) => { const v = Math.max(editDraft.start + 0.1, Number(event.target.value) || 0); setEditDraft({ ...editDraft, end: v }); }}
                className="mt-0.5 w-full rounded border border-white/10 bg-slate-950 px-2 py-1 font-mono text-[11px] text-slate-200"
              />
            </label>
          </div>
          <div className="mt-3 flex flex-wrap gap-1.5">
            <button
              onClick={() => void handleSaveSegmentEdit()}
              disabled={busy}
              className="rounded-lg bg-sky-500 px-3 py-1.5 text-xs font-semibold text-white transition hover:bg-sky-400 disabled:opacity-40"
            >
              Save
            </button>
            <button
              onClick={() => void handleSplitSegmentEdit()}
              disabled={busy}
              className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition disabled:opacity-40"
            >
              Split in two
            </button>
            <button
              onClick={() => void handleMergeSegmentEdit()}
              disabled={busy || !canMergeEditing}
              title={canMergeEditing ? 'Merge with the next segment' : 'This is the last segment'}
              className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:cursor-not-allowed disabled:opacity-40"
            >
              Merge with next
            </button>
            <button
              onClick={() => void handleDeleteSegmentEdit()}
              disabled={busy}
              className="ml-auto rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
            >
              Delete
            </button>
          </div>
          <p className="mt-2 text-[10px] text-slate-500">
            After editing, press Dub — only changed lines are re-synthesized.
          </p>
        </div>
      )}

      {showApiKeys && (() => {
        const geminiCount = providerKeys.gemini?.key_count ?? providerKeys.gemini?.keys?.length ?? (providerKeys.gemini?.has_key ? 1 : 0);
        const openaiCount = providerKeys.openai?.key_count ?? providerKeys.openai?.keys?.length ?? (providerKeys.openai?.has_key ? 1 : 0);
        const codecraftCount = providerKeys.codecraft?.key_count ?? providerKeys.codecraft?.keys?.length ?? (providerKeys.codecraft?.has_key ? 1 : 0);
        const customCount = providerKeys.custom?.key_count ?? providerKeys.custom?.keys?.length ?? (customApi?.has_key ? 1 : 0);
        const configuredProvidersCount =
          (geminiCount > 0 ? 1 : 0) +
          (openaiCount > 0 ? 1 : 0) +
          (codecraftCount > 0 ? 1 : 0) +
          (customApi?.configured ? 1 : 0);
        const totalKeysStored = geminiCount + openaiCount + codecraftCount + customCount;
        const selectedChrome = chromeProfiles?.selected ?? null;

        const navItems = [
          {
            id: 'keys' as const,
            label: 'Keys & endpoints',
            subtitle: 'API keys & fallback chain',
            icon: KeyRound,
            accentActive: 'border-orange-500/40 bg-orange-500/12 text-orange-100',
            iconActive: 'bg-orange-500/20 text-orange-300',
            badge: configuredProvidersCount > 0 ? `${configuredProvidersCount}/4 ready` : 'Setup',
            badgeClass: configuredProvidersCount > 0
              ? 'bg-emerald-500/15 text-emerald-300 border-emerald-500/25'
              : 'bg-slate-800 text-slate-400 border-white/10',
          },
          {
            id: 'chrome' as const,
            label: 'Chrome Profiles',
            subtitle: 'Gemini web browser session',
            icon: Globe,
            accentActive: 'border-sky-500/40 bg-sky-500/12 text-sky-100',
            iconActive: 'bg-sky-500/20 text-sky-300',
            badge: selectedChrome ? selectedChrome.profile_folder : 'Not set',
            badgeClass: selectedChrome
              ? 'bg-sky-500/15 text-sky-200 border-sky-500/25'
              : 'bg-slate-800 text-slate-400 border-white/10',
          },
          {
            id: 'live' as const,
            label: 'Live',
            subtitle: 'Router graph, quotas & logs',
            icon: Activity,
            accentActive: 'border-emerald-500/40 bg-emerald-500/12 text-emerald-100',
            iconActive: 'bg-emerald-500/20 text-emerald-300',
            badge: 'Live',
            badgeClass: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/25',
            liveDot: true,
          },
        ];

        const activePageMeta =
          apiSettingsTab === 'chrome'
            ? {
                title: 'Chrome Profiles',
                desc: 'Choose a local Chrome profile for Gemini web translation — metadata stays strictly on this PC.',
                icon: Globe,
                iconTone: 'bg-sky-500/15 text-sky-300 border-sky-500/25',
              }
            : apiSettingsTab === 'live'
              ? {
                  title: 'Live Monitor',
                  desc: 'Real-time request routing, token usage, cooldown timers, and cost estimates over the local socket.',
                  icon: Activity,
                  iconTone: 'bg-emerald-500/15 text-emerald-300 border-emerald-500/25',
                }
              : {
                  title: 'Keys & endpoints',
                  desc: 'Manage API keys and custom OpenAI-compatible endpoints stored securely in Windows Credential Manager.',
                  icon: KeyRound,
                  iconTone: 'bg-orange-500/15 text-orange-300 border-orange-500/25',
                };
        const ActivePageIcon = activePageMeta.icon;

        return (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-3 backdrop-blur-sm sm:p-5"
          onClick={() => setShowApiKeys(false)}
        >
          <div
            className="flex h-[85vh] max-h-[840px] w-full max-w-6xl flex-col overflow-hidden rounded-2xl border border-white/10 bg-slate-950 shadow-2xl md:flex-row"
            onClick={(event) => event.stopPropagation()}
          >
            {/* Left Sidebar Navigation (Desktop) */}
            <aside className="hidden w-52 shrink-0 flex-col border-r border-white/10 bg-slate-900/50 p-3.5 md:flex">
              <div className="flex items-center gap-2.5 px-1 pb-4">
                <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-orange-500/25 bg-gradient-to-br from-orange-500/20 to-amber-500/10 text-orange-300 shadow-inner">
                  <Cpu size={17} />
                </span>
                <div className="min-w-0">
                  <h2 className="truncate text-sm font-semibold tracking-tight text-slate-100">
                    Online AI Providers
                  </h2>
                  <p className="text-[11px] text-slate-500">Credentials &amp; Routing</p>
                </div>
              </div>

              <nav className="mt-1 flex-1 space-y-1.5" aria-label="Online AI Providers sections">
                {navItems.map((item) => {
                  const Icon = item.icon;
                  const active = apiSettingsTab === item.id;
                  return (
                    <button
                      key={item.id}
                      type="button"
                      aria-current={active ? 'page' : undefined}
                      onClick={() => setApiSettingsTab(item.id)}
                      className={`group flex w-full items-start gap-2.5 rounded-xl border px-3 py-2.5 text-left transition ${
                        active
                          ? item.accentActive
                          : 'border-transparent text-slate-400 hover:border-white/10 hover:bg-white/[0.04] hover:text-slate-200'
                      }`}
                    >
                      <span
                        className={`mt-0.5 flex h-7 w-7 shrink-0 items-center justify-center rounded-lg transition ${
                          active
                            ? item.iconActive
                            : 'bg-slate-800/80 text-slate-400 group-hover:text-slate-200'
                        }`}
                      >
                        <Icon size={14} />
                      </span>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-1.5">
                          <span className="truncate text-xs font-semibold leading-tight">
                            {item.label}
                          </span>
                          <span
                            className={`inline-flex shrink-0 items-center gap-1 rounded-full border px-1.5 py-0.5 text-[9px] font-medium leading-none ${item.badgeClass}`}
                          >
                            {item.liveDot && (
                              <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-emerald-400" />
                            )}
                            <span className="max-w-[64px] truncate">{item.badge}</span>
                          </span>
                        </div>
                        <p className="mt-0.5 truncate text-[10px] text-slate-500">
                          {item.subtitle}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </nav>

              <div className="mt-4 rounded-xl border border-white/10 bg-slate-950/70 p-3">
                <div className="flex items-center gap-1.5 text-[11px] font-medium text-slate-300">
                  <ShieldCheck size={13} className="shrink-0 text-emerald-400" />
                  <span>Local-first security</span>
                </div>
                <p className="mt-1 text-[10px] leading-4 text-slate-500">
                  Keys stay in Windows Credential Manager and Chrome metadata never leaves this PC.
                </p>
              </div>
            </aside>

            {/* Right Content Shell (Unified Header + Active Page) */}
            <div className="flex min-h-0 min-w-0 flex-1 flex-col">
              {/* Mobile Top Header & Segmented Switcher */}
              <div className="flex shrink-0 flex-col gap-2.5 border-b border-white/10 bg-slate-900/60 px-4 py-3 md:hidden">
                <div className="flex items-center justify-between gap-2">
                  <div className="flex items-center gap-2">
                    <span className="flex h-7 w-7 items-center justify-center rounded-lg bg-orange-500/15 text-orange-300">
                      <Cpu size={14} />
                    </span>
                    <span className="text-sm font-semibold text-slate-100">Online AI Providers</span>
                  </div>
                  <button
                    onClick={() => setShowApiKeys(false)}
                    aria-label="Close"
                    className="flex h-8 w-8 items-center justify-center rounded-lg text-slate-400 transition hover:bg-white/5 hover:text-white"
                  >
                    <X size={16} />
                  </button>
                </div>
                <div className="grid grid-cols-3 gap-1 rounded-xl border border-white/10 bg-slate-950 p-1">
                  {navItems.map((item) => {
                    const Icon = item.icon;
                    const active = apiSettingsTab === item.id;
                    return (
                      <button
                        key={item.id}
                        type="button"
                        onClick={() => setApiSettingsTab(item.id)}
                        className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-1.5 text-[11px] font-medium transition ${
                          active
                            ? 'bg-slate-800 text-white shadow-sm'
                            : 'text-slate-400 hover:text-slate-200'
                        }`}
                      >
                        <Icon size={12} />
                        <span className="truncate">{item.label}</span>
                      </button>
                    );
                  })}
                </div>
              </div>

              {/* Consistent Page Header (Desktop) */}
              <header className="hidden shrink-0 items-center justify-between gap-4 border-b border-white/10 bg-slate-950/90 px-6 py-4 md:flex">
                <div className="flex min-w-0 items-center gap-3">
                  <span
                    className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border ${activePageMeta.iconTone}`}
                  >
                    <ActivePageIcon size={16} />
                  </span>
                  <div className="min-w-0">
                    <h3 className="truncate text-[15px] font-semibold tracking-tight text-slate-100">
                      {activePageMeta.title}
                    </h3>
                    <p className="mt-0.5 truncate text-xs text-slate-400">
                      {activePageMeta.desc}
                    </p>
                  </div>
                </div>
                <button
                  onClick={() => setShowApiKeys(false)}
                  aria-label="Close"
                  className="flex h-8 w-8 shrink-0 items-center justify-center rounded-lg border border-transparent text-slate-400 transition hover:border-white/10 hover:bg-white/5 hover:text-white"
                >
                  <X size={16} />
                </button>
              </header>

              {/* Page 1: Keys & endpoints */}
              <div className={`flex-1 overflow-y-auto px-5 py-5 sm:px-6 ${apiSettingsTab === 'keys' ? '' : 'hidden'}`}>
                <div className="mb-4 grid grid-cols-3 gap-2.5">
                  <div className="rounded-xl border border-white/10 bg-slate-900/60 px-3.5 py-2.5">
                    <p className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                      Active Providers
                    </p>
                    <p className="mt-0.5 text-base font-semibold text-slate-100">
                      {configuredProvidersCount} <span className="text-xs font-normal text-slate-500">/ 4</span>
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-slate-900/60 px-3.5 py-2.5">
                    <p className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                      Stored Keys
                    </p>
                    <p className="mt-0.5 text-base font-semibold text-slate-100">
                      {totalKeysStored} <span className="text-xs font-normal text-slate-500">auto-failover</span>
                    </p>
                  </div>
                  <div className="rounded-xl border border-white/10 bg-slate-900/60 px-3.5 py-2.5">
                    <p className="text-[10px] font-medium uppercase tracking-wider text-slate-500">
                      Vault Storage
                    </p>
                    <p className="mt-0.5 flex items-center gap-1.5 text-xs font-medium text-emerald-300">
                      <ShieldCheck size={13} className="shrink-0" />
                      <span className="truncate">Credential Manager</span>
                    </p>
                  </div>
                </div>

                {keyTestMessage && (
                  <div
                    className={`mb-4 rounded-xl border px-3.5 py-2.5 text-xs ${
                      keyTestMessage.includes('connected')
                        ? 'border-emerald-500/30 bg-emerald-500/10 text-emerald-200'
                        : 'border-amber-500/30 bg-amber-500/10 text-amber-200'
                    }`}
                  >
                    {keyTestMessage}
                  </div>
                )}

                <div className="grid gap-4 lg:grid-cols-2">
                  {([
                    {
                      id: 'gemini',
                      label: 'Google Gemini',
                      badges: ['Translate', 'TTS'],
                      accentBorder: 'border-sky-500/25 hover:border-sky-500/40',
                      accentDot: 'bg-sky-400',
                      placeholder: 'Paste Google AI Studio key (AIza...)',
                      helper:
                        'aistudio.google.com/apikey · Batched translation (up to 60 lines/req) with automatic key failover on 429/quota. Khmer TTS auto-uses Edge TTS.',
                      value: geminiKeyInput,
                      setValue: setGeminiKeyInput,
                    },
                    {
                      id: 'openai',
                      label: 'OpenAI',
                      badges: ['Translate', 'TTS', 'Review'],
                      accentBorder: 'border-emerald-500/25 hover:border-emerald-500/40',
                      accentDot: 'bg-emerald-400',
                      placeholder: 'Paste OpenAI API key (sk-...)',
                      helper:
                        'platform.openai.com · API keys only (not ChatGPT Plus). Add backup keys for automatic fallback across dubbing, translation, and review.',
                      value: openaiKeyInput,
                      setValue: setOpenaiKeyInput,
                    },
                    {
                      id: 'codecraft',
                      label: 'CodeCraft',
                      badges: ['Free-tier Translate'],
                      accentBorder: 'border-amber-500/25 hover:border-amber-500/40',
                      accentDot: 'bg-amber-400',
                      placeholder: 'Paste CodeCraft API key (cc_...)',
                      helper:
                        'codecraftapi.com · Free tier includes 1M tokens/month. Add multiple keys for automatic fallback on rate limits (translation only).',
                      value: codecraftKeyInput,
                      setValue: setCodecraftKeyInput,
                    },
                  ] as const).map(({ id: provider, label, badges, accentBorder, accentDot, placeholder, helper, value, setValue }) => {
                    const status = providerKeys[provider];
                    const storedKeys = status?.keys ?? [];
                    const keyCount = status?.key_count ?? storedKeys.length ?? (status?.has_key ? 1 : 0);
                    const configured = Boolean(status?.has_key) || keyCount > 0;
                    return (
                      <div
                        key={provider}
                        className={`flex flex-col rounded-xl border bg-slate-900/75 p-4 transition ${accentBorder}`}
                      >
                        <div className="mb-3 flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <span className={`h-2 w-2 shrink-0 rounded-full ${configured ? accentDot : 'bg-slate-600'}`} />
                              <p className="text-sm font-semibold text-slate-100">{label}</p>
                            </div>
                            <div className="mt-1.5 flex flex-wrap gap-1">
                              {badges.map((b) => (
                                <span
                                  key={b}
                                  className="rounded-md border border-white/10 bg-slate-950/70 px-1.5 py-0.5 text-[10px] font-medium text-slate-400"
                                >
                                  {b}
                                </span>
                              ))}
                            </div>
                          </div>
                          <span
                            className={`shrink-0 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                              configured
                                ? 'border-emerald-500/25 bg-emerald-500/15 text-emerald-200'
                                : 'border-white/10 bg-slate-800/80 text-slate-400'
                            }`}
                          >
                            {configured
                              ? `${keyCount} ${keyCount === 1 ? 'key' : 'keys'} ready`
                              : 'Not configured'}
                          </span>
                        </div>

                        {storedKeys.length > 0 && (
                          <div className="mb-3 space-y-1.5">
                            {storedKeys.map((item, idx) => (
                              <div
                                key={item.id}
                                className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-slate-950/90 px-2.5 py-1.5 text-[11px]"
                              >
                                <div className="flex min-w-0 items-center gap-2">
                                  <span className="font-mono text-[10px] text-slate-500">#{idx + 1}</span>
                                  <span className="truncate font-mono text-slate-200">{item.hint}</span>
                                  {item.cooling_down ? (
                                    <span className="shrink-0 rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-amber-200">
                                      Cooldown {item.cooldown_seconds ?? 0}s
                                    </span>
                                  ) : item.active ? (
                                    <span className="shrink-0 rounded-full bg-emerald-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200">
                                      Active
                                    </span>
                                  ) : (
                                    <span className="shrink-0 rounded-full bg-slate-700/70 px-1.5 py-0.5 text-[9px] font-medium text-slate-300">
                                      Fallback
                                    </span>
                                  )}
                                </div>
                                <div className="flex shrink-0 items-center gap-1">
                                  <button
                                    type="button"
                                    onClick={() => void handleTestKey(provider, item.id)}
                                    disabled={keyBusy !== null}
                                    className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                                    title="Test this key"
                                  >
                                    {keyBusy === `${provider}:${item.id}` ? '…' : 'Test'}
                                  </button>
                                  <button
                                    type="button"
                                    onClick={() => void handleRemoveKey(provider, item.id)}
                                    disabled={keyBusy !== null}
                                    className="rounded-md border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 text-[10px] font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
                                    title="Remove this key"
                                  >
                                    ×
                                  </button>
                                </div>
                              </div>
                            ))}
                          </div>
                        )}

                        <div className="flex items-center gap-2">
                          <input
                            type="password"
                            value={value}
                            onChange={(event) => setValue(event.target.value)}
                            onKeyDown={(event) => {
                              if (event.key === 'Enter' && value.trim() && keyBusy === null) {
                                event.preventDefault();
                                void handleAddKey(provider, value, () => setValue(''));
                              }
                            }}
                            placeholder={configured ? `Add backup ${label} key` : placeholder}
                            spellCheck={false}
                            className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-sky-500/50 focus:outline-none"
                          />
                          <button
                            type="button"
                            onClick={() => void handleAddKey(provider, value, () => setValue(''))}
                            disabled={keyBusy !== null || !value.trim()}
                            className="shrink-0 rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
                          >
                            {keyBusy === provider ? 'Adding…' : '+ Add'}
                          </button>
                        </div>

                        <div className="mt-2.5 flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => void handleTestKey(provider)}
                            disabled={keyBusy !== null || !configured}
                            className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                          >
                            {keyBusy === provider ? 'Testing…' : keyCount > 1 ? `Test all (${keyCount})` : 'Test connection'}
                          </button>
                          {configured && (
                            <button
                              type="button"
                              onClick={() => { setValue(''); void handleRemoveKey(provider); }}
                              disabled={keyBusy !== null}
                              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
                            >
                              {keyCount > 1 ? 'Remove all' : 'Remove'}
                            </button>
                          )}
                        </div>

                        <p className="mt-auto pt-3 text-[11px] leading-4 text-slate-500">{helper}</p>
                      </div>
                    );
                  })}

                  {(() => {
                    const customStatus = providerKeys.custom;
                    const customStoredKeys = customStatus?.keys ?? [];
                    const customKeyCount = customStatus?.key_count ?? customStoredKeys.length ?? (customApi?.has_key ? 1 : 0);
                    return (
                      <div className="flex flex-col rounded-xl border border-violet-500/25 bg-slate-900/75 p-4 transition hover:border-violet-500/40">
                        <div className="mb-3 flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-2">
                              <span className={`h-2 w-2 shrink-0 rounded-full ${customApi?.configured ? 'bg-violet-400' : 'bg-slate-600'}`} />
                              <p className="text-sm font-semibold text-slate-100">Custom API (OpenAI-compatible)</p>
                            </div>
                            <div className="mt-1.5 flex flex-wrap gap-1">
                              {['OpenRouter', 'DeepSeek', 'Ollama / LM Studio'].map((b) => (
                                <span
                                  key={b}
                                  className="rounded-md border border-white/10 bg-slate-950/70 px-1.5 py-0.5 text-[10px] font-medium text-slate-400"
                                >
                                  {b}
                                </span>
                              ))}
                            </div>
                          </div>
                          <span
                            className={`shrink-0 rounded-full border px-2.5 py-1 text-[10px] font-semibold ${
                              customApi?.configured
                                ? 'border-emerald-500/25 bg-emerald-500/15 text-emerald-200'
                                : 'border-white/10 bg-slate-800/80 text-slate-400'
                            }`}
                          >
                            {customApi?.configured
                              ? customKeyCount > 0
                                ? `Ready · ${customKeyCount} ${customKeyCount === 1 ? 'key' : 'keys'}`
                                : 'Endpoint ready'
                              : 'Not configured'}
                          </span>
                        </div>

                        <div className="space-y-2">
                          <input
                            value={customBaseUrl}
                            onChange={(event) => setCustomBaseUrl(event.target.value)}
                            placeholder="Base URL — e.g. https://openrouter.ai/api/v1"
                            spellCheck={false}
                            className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-violet-500/50 focus:outline-none"
                          />
                          <input
                            value={customModel}
                            onChange={(event) => setCustomModel(event.target.value)}
                            placeholder="Model(s) — comma-separated for fallback"
                            spellCheck={false}
                            className="w-full rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-violet-500/50 focus:outline-none"
                          />
                          {customStoredKeys.length > 0 && (
                            <div className="space-y-1.5">
                              {customStoredKeys.map((item, idx) => (
                                <div
                                  key={item.id}
                                  className="flex items-center justify-between gap-2 rounded-lg border border-white/10 bg-slate-950/90 px-2.5 py-1.5 text-[11px]"
                                >
                                  <div className="flex min-w-0 items-center gap-2">
                                    <span className="font-mono text-[10px] text-slate-500">#{idx + 1}</span>
                                    <span className="truncate font-mono text-slate-200">{item.hint}</span>
                                    {item.cooling_down ? (
                                      <span className="shrink-0 rounded-full bg-amber-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-amber-200">
                                        Cooldown {item.cooldown_seconds ?? 0}s
                                      </span>
                                    ) : item.active ? (
                                      <span className="shrink-0 rounded-full bg-emerald-500/20 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-200">
                                        Active
                                      </span>
                                    ) : (
                                      <span className="shrink-0 rounded-full bg-slate-700/70 px-1.5 py-0.5 text-[9px] font-medium text-slate-300">
                                        Fallback
                                      </span>
                                    )}
                                  </div>
                                  <div className="flex shrink-0 items-center gap-1">
                                    <button
                                      type="button"
                                      onClick={() => void handleTestKey('custom', item.id)}
                                      disabled={keyBusy !== null || !customApi?.configured}
                                      className="rounded-md border border-sky-500/30 bg-sky-500/10 px-2 py-0.5 text-[10px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                                      title="Test this key"
                                    >
                                      {keyBusy === `custom:${item.id}` ? '…' : 'Test'}
                                    </button>
                                    <button
                                      type="button"
                                      onClick={() => void handleRemoveKey('custom', item.id)}
                                      disabled={keyBusy !== null}
                                      className="rounded-md border border-rose-500/30 bg-rose-500/10 px-1.5 py-0.5 text-[10px] font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
                                      title="Remove this key"
                                    >
                                      ×
                                    </button>
                                  </div>
                                </div>
                              ))}
                            </div>
                          )}
                          <div className="flex items-center gap-2">
                            <input
                              type="password"
                              value={customKeyInput}
                              onChange={(event) => setCustomKeyInput(event.target.value)}
                              onKeyDown={(event) => {
                                if (event.key === 'Enter' && customKeyInput.trim() && keyBusy === null) {
                                  event.preventDefault();
                                  void handleAddKey('custom', customKeyInput, () => setCustomKeyInput(''));
                                }
                              }}
                              placeholder={customKeyCount > 0 ? 'Add backup API key' : 'API key (optional for local servers)'}
                              spellCheck={false}
                              className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-violet-500/50 focus:outline-none"
                            />
                            <button
                              type="button"
                              onClick={() => void handleAddKey('custom', customKeyInput, () => setCustomKeyInput(''))}
                              disabled={keyBusy !== null || !customKeyInput.trim()}
                              className="shrink-0 rounded-lg border border-emerald-500/35 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25 disabled:opacity-40"
                            >
                              {keyBusy === 'custom' ? 'Adding…' : '+ Add'}
                            </button>
                          </div>
                        </div>

                        <div className="mt-2.5 flex flex-wrap items-center gap-2">
                          <button
                            type="button"
                            onClick={() => void handleSaveCustom()}
                            disabled={keyBusy !== null}
                            className="rounded-lg border border-violet-500/30 bg-violet-500/15 px-3 py-1.5 text-xs font-medium text-violet-200 transition hover:bg-violet-500/25 disabled:opacity-40"
                          >
                            {keyBusy === 'custom' ? 'Saving…' : 'Save endpoint'}
                          </button>
                          <button
                            type="button"
                            onClick={() => void handleTestKey('custom')}
                            disabled={keyBusy !== null || !customApi?.configured}
                            className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                          >
                            {keyBusy === 'custom' ? 'Testing…' : customKeyCount > 1 ? `Test all (${customKeyCount})` : 'Test connection'}
                          </button>
                          {customKeyCount > 0 && (
                            <button
                              type="button"
                              onClick={() => { setCustomKeyInput(''); void handleRemoveKey('custom'); }}
                              disabled={keyBusy !== null}
                              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 transition hover:bg-rose-500/20 disabled:opacity-40"
                            >
                              {customKeyCount > 1 ? 'Remove all' : 'Remove key'}
                            </button>
                          )}
                        </div>

                        <p className="mt-auto pt-3 text-[11px] leading-4 text-slate-500">
                          Supports any <span className="font-mono text-slate-400">POST /chat/completions</span> API for translation. Separate models with commas and add multiple keys for automatic 429/401/5xx failover.
                        </p>
                      </div>
                    );
                  })()}
                </div>
              </div>

              {/* Page 2: Chrome Profiles */}
              {apiSettingsTab === 'chrome' && (
                <div className="flex-1 overflow-y-auto px-5 py-5 sm:px-6">
                  <ChromeProfilesPanel />
                </div>
              )}

              {/* Page 3: Live Monitor */}
              {apiSettingsTab === 'live' && (
                <div className="flex-1 overflow-y-auto px-5 py-5 sm:px-6">
                  <ApiLiveView />
                </div>
              )}
            </div>
          </div>
        </div>
        );
      })()}

      {deleteTarget && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setDeleteTarget(null)}>
          <div
            className="w-full max-w-md rounded-2xl border border-white/10 bg-slate-950 p-5 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-start gap-3">
              <div className="shrink-0 rounded-xl border border-rose-500/30 bg-rose-500/10 p-2 text-rose-300">
                <Trash2 size={18} />
              </div>
              <div className="min-w-0">
                <h2 className="text-lg font-semibold text-white">Delete project</h2>
                <p className="mt-1 break-words text-sm text-slate-300">
                  Delete <span className="font-medium text-white">{deleteTarget.name}</span>?
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  This permanently removes its video, dub audio, and exports. This cannot be undone.
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                onClick={() => setDeleteTarget(null)}
                className="rounded-lg border border-white/10 bg-slate-800 px-4 py-2 text-sm text-slate-200 transition hover:bg-slate-700"
              >
                Cancel
              </button>
              <button
                onClick={() => void handleDeleteProject()}
                disabled={busy}
                className="rounded-lg bg-rose-500 px-4 py-2 text-sm font-semibold text-white transition hover:bg-rose-400 disabled:opacity-40"
              >
                {busy ? 'Deleting...' : 'Delete project'}
              </button>
            </div>
          </div>
        </div>
      )}

      {showClearAllConfirm && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setShowClearAllConfirm(false)}>
          <div
            className="w-full max-w-md rounded-2xl border border-white/10 bg-slate-950 p-5 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-start gap-3">
              <div className="shrink-0 rounded-xl border border-rose-500/30 bg-rose-500/10 p-2 text-rose-300">
                <Trash2 size={18} />
              </div>
              <div className="min-w-0">
                <h2 className="text-lg font-semibold text-white">Delete ALL projects?</h2>
                <p className="mt-1 text-sm text-slate-300">
                  Clear the whole project history — <span className="font-medium text-white">{projectList.length} {projectList.length === 1 ? 'project' : 'projects'}</span> will be removed.
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  This permanently removes every project's video, transcript, dub audio, and exports from disk. This cannot be undone.
                </p>
              </div>
            </div>
            <div className="mt-5 flex justify-end gap-2">
              <button
                onClick={() => setShowClearAllConfirm(false)}
                className="rounded-lg border border-white/10 bg-slate-800 px-4 py-2 text-sm text-slate-200 transition hover:bg-slate-700"
              >
                Cancel
              </button>
              <button
                onClick={() => void handleClearAllProjects()}
                disabled={busy}
                className="rounded-lg bg-rose-500 px-4 py-2 text-sm font-semibold text-white transition hover:bg-rose-400 disabled:opacity-40"
              >
                {busy ? 'Deleting...' : `Delete all ${projectList.length}`}
              </button>
            </div>
          </div>
        </div>
      )}

      {showModels && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4" onClick={() => setShowModels(false)}>
          <div
            className="flex max-h-[88vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border border-white/10 bg-slate-950 shadow-2xl"
            onClick={(event) => event.stopPropagation()}
          >
            <div className="flex items-center justify-between border-b border-white/10 px-5 py-4">
              <div>
                <h2 className="text-lg font-semibold">AI Model Manager</h2>
                <p className="text-xs text-slate-500">Grouped in workflow order (1 → 6) · one shared store for web and desktop</p>
              </div>
              <button onClick={() => setShowModels(false)} className="rounded p-1 text-slate-500 hover:text-white transition">✕</button>
            </div>

            <div className="flex-1 space-y-5 overflow-y-auto px-5 py-4">
              {hardware && (
                <div className="rounded-xl border border-white/10 bg-slate-900/80 p-3 text-xs text-slate-400">
                  <p>
                    <span className="text-slate-500">Detected:</span>{' '}
                    {hardware.gpu ? `${hardware.gpu} · VRAM ${hardware.vram_gb} GB` : 'CPU'} · {hardware.cpu_cores} cores · {hardware.ram_gb} GB RAM
                  </p>
                  <p className="mt-0.5">
                    <span className="text-slate-500">Using:</span> device {hardware.resolved_device} · compute {hardware.resolved_compute} (safe CPU fallback)
                  </p>
                </div>
              )}

              {/* Quick workflow-order navigation bar */}
              <div className="flex flex-wrap items-center gap-1.5 rounded-xl border border-white/10 bg-slate-900/60 p-2 text-[11px]">
                {[
                  { id: 'models-step-0', num: '01', label: 'Core Gateways & BGM', cls: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20' },
                  { id: 'models-step-1', num: '1', label: 'Transcribe (STT)', cls: 'border-sky-500/40 bg-sky-500/10 text-sky-200 hover:bg-sky-500/20' },
                  { id: 'models-step-2', num: '2', label: 'Audio & Speakers', cls: 'border-amber-500/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20' },
                  { id: 'models-step-3', num: '3', label: 'Translate', cls: 'border-violet-500/40 bg-violet-500/10 text-violet-200 hover:bg-violet-500/20' },
                  { id: 'models-step-4', num: '4', label: 'Voice / TTS', cls: 'border-emerald-500/40 bg-emerald-500/10 text-emerald-200 hover:bg-emerald-500/20' },
                  { id: 'models-step-5', num: '5', label: 'GPU Packs', cls: 'border-cyan-500/40 bg-cyan-500/10 text-cyan-200 hover:bg-cyan-500/20' },
                  { id: 'models-step-6', num: '6', label: 'Storage', cls: 'border-slate-500/40 bg-slate-800/80 text-slate-200 hover:bg-slate-700/80' },
                ].map((step) => (
                  <button
                    key={step.id}
                    type="button"
                    onClick={() => document.getElementById(step.id)?.scrollIntoView({ behavior: 'smooth', block: 'start' })}
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 font-medium transition ${step.cls}`}
                  >
                    <span className="inline-flex h-4 w-4 items-center justify-center rounded-full bg-black/30 text-[10px] font-bold">{step.num}</span>
                    {step.label}
                  </button>
                ))}
              </div>

              {/* 01 CORE AI GATEWAY & AUDIO SEPARATION */}
              <CoreGatewaySection
                gateways={gateways}
                demucsModel={demucsModel}
                splitterModel={splitterModel}
                busyKey={modelBusy}
                activeStt={sttProvider}
                activeTranslate={translationProvider}
                onStartGateway={startGateway}
                onStopGateway={stopGateway}
                onSaveGatewayConfig={saveGatewayConfig}
                onTestGateway={testGateway}
                onUseGatewayForFlow={(gwId) => {
                  // Keep Transcribe on Faster-Whisper for frame-accurate lip-sync timestamps;
                  // route Translation through the chosen local AI gateway.
                  setSttProvider('faster-whisper');
                  localStorage.setItem('dubvibe-stt-provider', 'faster-whisper');
                  setTranslationProvider(gwId);
                  localStorage.setItem('dubvibe-translation-provider', gwId);
                  void runModelAction(`sel-stt-whisper`, () => setSttEngine('faster-whisper'));
                  setNotice(
                    `${gwId === '9router' ? '9Router AI Gateway (Port 20128)' : 'Gemini Web2API Bridge (Port 8007)'} selected for Translate (Transcribe kept on Faster-Whisper for tight lip-sync).`,
                  );
                }}
                onDownloadDemucs={downloadDemucs}
                onDeleteDemucs={deleteDemucs}
                onSelectSplitterEngine={selectSplitterEngine}
                onImportSplitterModels={importSplitterModels}
                onNotice={setNotice}
              />

              {/* STEP 1: Speech-to-Text (Transcribe) */}
              <section id="models-step-1" className="rounded-2xl border-2 border-sky-500/35 bg-sky-500/[0.03] p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-sky-500/20 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-sky-500 text-xs font-bold text-slate-950">1</span>
                  <div>
                    <h3 className="text-sm font-semibold text-sky-200">Speech-to-Text · Transcribe (បំប្លែងសំឡេងជាអក្សរ)</h3>
                    <p className="text-[11px] text-slate-400">SenseVoiceSmall (Fast ONNX CPU) &amp; Faster-Whisper transcription models</p>
                  </div>
                </div>

                {gateways && (
                  <div className="mb-3 grid grid-cols-1 gap-2 sm:grid-cols-2">
                    {(['9router', 'gemini_web2api'] as const).map((gwId) => {
                      const gw = gateways[gwId];
                      if (!gw) return null;
                      const selected = sttProvider === gwId;
                      return (
                        <label
                          key={gwId}
                          className={`flex cursor-pointer items-start gap-2.5 rounded-xl border p-3 transition ${
                            selected
                              ? 'border-cyan-400/60 bg-cyan-500/10'
                              : gw.running
                                ? 'border-white/10 bg-slate-900/80 hover:border-cyan-500/40'
                                : 'border-white/5 bg-slate-950/60 opacity-60'
                          }`}
                        >
                          <input
                            type="radio"
                            name="selected-stt-model"
                            checked={selected}
                            disabled={!gw.running || modelBusy !== null}
                            onChange={() => {
                              setSttProvider(gwId);
                              localStorage.setItem('dubvibe-stt-provider', gwId);
                              void runModelAction(`select-${gwId}`, () => setSttEngine(gwId));
                            }}
                            className="mt-1 h-4 w-4 accent-cyan-400"
                          />
                          <div className="min-w-0 flex-1">
                            <p className="text-xs font-semibold text-white">
                              {gwId === '9router' ? '9Router AI STT (Port 20128)' : 'Gemini Web2API STT (Port 8007)'}
                            </p>
                            <p className="mt-0.5 text-[11px] text-slate-400">
                              {gw.running
                                ? `Model: ${gw.asr_model} · Ready`
                                : 'Stopped — start in Section 01 above'}
                            </p>
                          </div>
                        </label>
                      );
                    })}
                  </div>
                )}

                {sensevoiceModel && (
                  <div className={`mb-3 rounded-xl border p-4 ${sttProvider === 'sensevoice' ? 'border-sky-500/40 bg-sky-500/5' : sensevoiceModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                    <div className="flex items-start gap-3">
                      <input
                        type="radio"
                        name="selected-stt-model"
                        checked={sttProvider === 'sensevoice'}
                        onChange={() => {
                          setSttProvider('sensevoice');
                          localStorage.setItem('dubvibe-stt-provider', 'sensevoice');
                          void runModelAction('select-sensevoice', () => setSttEngine('sensevoice'));
                        }}
                        disabled={modelBusy !== null}
                        className="mt-1 h-4 w-4 accent-sky-500"
                        title="Use SenseVoiceSmall for transcription"
                      />
                      <div className="min-w-0 flex-1">
                        <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                          <p className="text-sm font-medium text-slate-200">{sensevoiceModel.name}</p>
                          <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${sensevoiceModel.status === 'loaded' ? 'bg-emerald-500/20 text-emerald-200'
                              : sensevoiceModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !sensevoiceModel.installed && sensevoiceModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : sensevoiceModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : sensevoiceModel.installed ? 'bg-sky-500/20 text-sky-200'
                                      : 'bg-slate-700/80 text-slate-400'
                            }`}>
                            {sensevoiceModel.status === 'downloading' ? `Downloading ${clampProgress(sensevoiceModel.progress)}%`
                              : sensevoiceModel.status === 'loaded' ? '✓ Loaded'
                                : sensevoiceModel.installed ? '✓ Installed'
                                  : sensevoiceModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(sensevoiceModel.progress)}%`
                                    : sensevoiceModel.status === 'error' ? 'Error' : 'Not installed'}
                          </span>
                        </div>
                        <p className="mt-1 break-all text-xs leading-relaxed text-slate-400">
                          {sensevoiceModel.installed
                            ? `${sensevoiceModel.size_mb?.toFixed(0)} MB · fast CPU Speech-to-Text (~5× faster than Whisper small)${sensevoiceModel.path ? ` · ${sensevoiceModel.path}` : ''}`
                            : `~${sensevoiceModel.total_mb} MB download · int8 ONNX + Silero VAD, runs fast on CPU without NVIDIA GPU.`}
                        </p>
                      </div>
                      <div className="flex shrink-0 items-center gap-2">
                        {(sensevoiceModel.status === 'not_installed' || sensevoiceModel.status === 'error') && (
                          <button
                            onClick={() => void runModelAction('dl-sensevoice', downloadSenseVoice)}
                            disabled={modelBusy !== null}
                            className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                          >
                            {sensevoiceModel.downloaded_mb >= 1 ? 'Resume' : sensevoiceModel.status === 'error' ? 'Retry' : 'Download'}
                          </button>
                        )}
                        {sensevoiceModel.status === 'installed' && (
                          <button
                            onClick={() => {
                              setSttProvider('sensevoice');
                              localStorage.setItem('dubvibe-stt-provider', 'sensevoice');
                              void runModelAction('load-sensevoice', loadSenseVoice);
                            }}
                            disabled={modelBusy !== null}
                            className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition disabled:opacity-40"
                          >
                            Load
                          </button>
                        )}
                        {sensevoiceModel.status === 'loaded' && (
                          <button
                            onClick={() => void runModelAction('unload-sensevoice', unloadSenseVoice)}
                            disabled={modelBusy !== null}
                            className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition disabled:opacity-40"
                          >
                            Unload
                          </button>
                        )}
                        {(sensevoiceModel.installed || sensevoiceModel.downloaded_mb >= 1) && sensevoiceModel.status !== 'downloading' && sensevoiceModel.status !== 'loaded' && (
                          <button
                            onClick={() => void runModelAction('del-sensevoice', deleteSenseVoice)}
                            disabled={modelBusy !== null}
                            className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                          >
                            Delete
                          </button>
                        )}
                      </div>
                    </div>
                    {(sensevoiceModel.status === 'downloading' || (!sensevoiceModel.installed && sensevoiceModel.downloaded_mb >= 1)) && (
                      <div className="mt-3">
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div className={`h-full rounded-full transition-all ${sensevoiceModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(sensevoiceModel.progress)}%` }} />
                        </div>
                        <p className="mt-1 text-[10px] text-slate-500">{sensevoiceModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(sensevoiceModel.total_mb)} MB{sensevoiceModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                      </div>
                    )}
                    {sensevoiceModel.status === 'error' && sensevoiceModel.error && (
                      <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{sensevoiceModel.error}</p>
                    )}
                  </div>
                )}

                <div className="space-y-2.5">
                  {models.map((model) => (
                    <div key={model.id} className={`rounded-xl border p-4 ${sttProvider === 'faster-whisper' && model.selected ? 'border-sky-500/40 bg-sky-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <input
                          type="radio"
                          name="selected-stt-model"
                          checked={sttProvider === 'faster-whisper' && model.selected}
                          onChange={() => {
                            setSttProvider('faster-whisper');
                            localStorage.setItem('dubvibe-stt-provider', 'faster-whisper');
                            void runModelAction(`select-${model.id}`, async () => {
                              await setSttEngine('faster-whisper');
                              await selectModel(model.id);
                            });
                          }}
                          disabled={modelBusy !== null}
                          className="mt-1 h-4 w-4 accent-sky-500"
                          title="Use this model for transcription"
                        />
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{model.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${model.status === 'loaded' ? 'bg-emerald-500/20 text-emerald-200'
                                : model.status === 'installed' ? 'bg-sky-500/20 text-sky-200'
                                  : model.status === 'downloading' || model.status === 'validating' ? 'bg-amber-500/20 text-amber-200'
                                    : !model.installed && model.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                      : model.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                        : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {model.status === 'downloading' ? `Downloading ${clampProgress(model.progress)}%`
                                : model.status === 'validating' ? 'Validating…'
                                  : model.status === 'installed' ? '✓ Installed'
                                    : model.status === 'loaded' ? '✓ Loaded'
                                      : !model.installed && model.downloaded_mb >= 1 ? `Paused · ${clampProgress(model.progress)}%`
                                        : model.status === 'not_installed' ? 'Not installed'
                                          : 'Error'}
                            </span>
                          </div>
                          <p className="mt-1 break-all text-xs leading-relaxed text-slate-500">
                            {model.installed && model.size_mb ? `${model.size_mb.toFixed(0)} MB · ${model.path}` : `~${Math.round(model.total_mb)} MB download`}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(model.status === 'not_installed' || model.status === 'error') && (
                            <button
                              onClick={() => void runModelAction(`dl-${model.id}`, () => downloadModel(model.id))}
                              disabled={modelBusy !== null}
                              className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {model.downloaded_mb >= 1 ? 'Resume' : model.status === 'error' ? 'Retry' : 'Download'}
                            </button>
                          )}
                          {model.status === 'installed' && (
                            <button
                              onClick={() => void runModelAction(`load-${model.id}`, () => loadModel(model.id))}
                              disabled={modelBusy !== null}
                              className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition disabled:opacity-40"
                            >
                              Load
                            </button>
                          )}
                          {model.status === 'loaded' && (
                            <button
                              onClick={() => void runModelAction(`unload-${model.id}`, () => unloadModel(model.id))}
                              disabled={modelBusy !== null}
                              className="rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 transition disabled:opacity-40"
                            >
                              Unload
                            </button>
                          )}
                          {(model.status === 'installed' || model.status === 'error' || model.status === 'not_installed') && (model.path || model.downloaded_mb >= 1) && (
                            <button
                              onClick={() => void runModelAction(`del-${model.id}`, () => deleteModel(model.id))}
                              disabled={modelBusy !== null}
                              className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(model.status === 'downloading' || (!model.installed && model.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${model.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(model.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">
                            {model.downloaded_mb.toFixed(0)} MB / ~{Math.round(model.total_mb)} MB{model.status !== 'downloading' ? ' saved — ready to resume' : ''}
                          </p>
                        </div>
                      )}
                      {model.status === 'error' && model.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{model.error}</p>
                      )}
                    </div>
                  ))}
                </div>

                <div className="mt-3 rounded-xl border border-white/10 bg-slate-900/80 p-3">
                  <p className="mb-2 text-[10px] uppercase tracking-[0.18em] text-slate-500">Transcription settings</p>
                  <div className="flex flex-wrap items-end gap-3">
                    <label className="text-xs text-slate-400">
                      Processor
                      <select
                        value={hardware?.device ?? 'auto'}
                        onChange={(event) => { void runModelAction(`device-${event.target.value}`, () => setDevice(event.target.value as 'auto' | 'cuda' | 'cpu')); }}
                        className="mt-1 block w-44 rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
                      >
                        <option value="auto">Auto — use GPU if available</option>
                        <option value="cuda">GPU (CUDA)</option>
                        <option value="cpu">CPU only</option>
                      </select>
                    </label>
                    <label className="text-xs text-slate-400">
                      Language
                      <select
                        value={transcribeLanguage}
                        onChange={(event) => { setTranscribeLanguage(event.target.value); localStorage.setItem('dubvibe-transcribe-language', event.target.value); }}
                        className="mt-1 block w-40 rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
                      >
                        <option value="">Auto-detect</option>
                        <option value="en">English</option>
                        <option value="km">Khmer</option>
                        <option value="fr">French</option>
                        <option value="es">Spanish</option>
                        <option value="zh">Chinese</option>
                        <option value="ja">Japanese</option>
                        <option value="ko">Korean</option>
                        <option value="th">Thai</option>
                        <option value="vi">Vietnamese</option>
                        <option value="de">German</option>
                        <option value="pt">Portuguese</option>
                        <option value="ru">Russian</option>
                        <option value="ar">Arabic</option>
                        <option value="hi">Hindi</option>
                        <option value="id">Indonesian</option>
                      </select>
                    </label>
                    <label className="text-xs text-slate-400">
                      Beam size
                      <input
                        type="number"
                        min={1}
                        max={10}
                        value={beamSize}
                        onChange={(event) => {
                          const size = Math.max(1, Math.min(10, Number(event.target.value) || 5));
                          setBeamSize(size);
                          localStorage.setItem('dubvibe-beam-size', String(size));
                        }}
                        className="mt-1 block w-20 rounded-lg border border-white/10 bg-slate-950 px-2 py-1.5 text-xs text-slate-200"
                      />
                    </label>
                    <p className="flex-1 text-[10px] leading-4 text-slate-500">
                      Processor applies to transcription, audio separation, and translation. VAD, temperature fallback, and hallucination filtering are always on.
                    </p>
                  </div>
                </div>
              </section>

              {/* STEP 2: Audio Separation & Speaker Gender Detection */}
              <section id="models-step-2" className="rounded-2xl border-2 border-amber-500/35 bg-amber-500/[0.03] p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-amber-500/20 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-amber-400 text-xs font-bold text-slate-950">2</span>
                  <div>
                    <h3 className="text-sm font-semibold text-amber-200">Audio Separation &amp; Speakers (បំបែកសំឡេង និងស្គាល់ភេទ)</h3>
                    <p className="text-[11px] text-slate-400">Extract vocals/music/SFX stems and classify Male/Female speakers for Dual Voice</p>
                  </div>
                </div>

                <div className="space-y-3">
                  {demucsModel && (
                    <div className={`rounded-xl border p-4 ${demucsModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{demucsModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${demucsModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !demucsModel.installed && demucsModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : demucsModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : demucsModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {demucsModel.status === 'downloading' ? `Downloading ${clampProgress(demucsModel.progress)}%`
                                : demucsModel.installed ? '✓ Installed'
                                  : demucsModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(demucsModel.progress)}%`
                                    : demucsModel.status === 'error' ? 'Error' : 'Not installed'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">
                            {demucsModel.installed
                              ? `${demucsModel.size_mb?.toFixed(0)} MB · splits voice, music and sound effects, works offline`
                              : `~${demucsModel.total_mb} MB download · required for "Extract voice & effects", works offline after install`}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(demucsModel.status === 'not_installed' || demucsModel.status === 'error') && (
                            <button
                              onClick={() => void runModelAction('dl-demucs', downloadDemucs)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {demucsModel.downloaded_mb >= 1 ? 'Resume' : demucsModel.status === 'error' ? 'Retry' : 'Download'}
                            </button>
                          )}
                          {(demucsModel.installed || demucsModel.downloaded_mb >= 1) && demucsModel.status !== 'downloading' && (
                            <button
                              onClick={() => void runModelAction('del-demucs', deleteDemucs)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(demucsModel.status === 'downloading' || (!demucsModel.installed && demucsModel.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${demucsModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(demucsModel.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">{demucsModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(demucsModel.total_mb)} MB{demucsModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                        </div>
                      )}
                      {demucsModel.status === 'error' && demucsModel.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{demucsModel.error}</p>
                      )}
                    </div>
                  )}

                  {splitterModel && (
                    <div className={`rounded-xl border p-4 ${splitterModel.installed ? 'border-emerald-500/35 bg-emerald-500/[0.06]' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <p className="text-sm font-medium text-slate-100">{splitterModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${splitterModel.installed ? 'bg-emerald-500/20 text-emerald-200' : 'bg-slate-700/60 text-slate-300'}`}>
                              {splitterModel.active_label}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-400">
                            Studio removes original voices cleanly (HTDemucs ONNX on GPU or fast SCNet 4-stem on CPU) with exact phase-complement BGM/SFX. Light (Spleeter) is for slow PCs. Auto picks the fastest reliable engine.
                          </p>
                          <p className="mt-1 text-[11px] text-slate-500">
                            {splitterModel.installed
                              ? `${splitterModel.size_mb?.toFixed(0) ?? '—'} MB ONNX weights ready${splitterModel.gpu_providers.length ? ` · GPU: ${splitterModel.gpu_providers.join(', ')}` : ' · CPU SCNet (~4× faster than PyTorch Demucs)'}`
                              : 'ONNX splitter weights not found yet — falls back automatically to Demucs AI.'}
                          </p>
                        </div>
                        <div className="flex shrink-0 flex-col items-end gap-2">
                          <select
                            aria-label="Active BGM splitter engine"
                            value={splitterModel.selected_engine}
                            disabled={modelBusy !== null}
                            onChange={(e) => {
                              const next = e.target.value as 'auto' | 'studio' | 'light' | 'demucs';
                              void runModelAction('sel-splitter', () => selectSplitterEngine(next));
                            }}
                            className="rounded-lg border border-emerald-500/35 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-emerald-400 focus:outline-none disabled:opacity-50"
                          >
                            <option value="auto">Auto (best for this PC)</option>
                            <option value="studio" disabled={!splitterModel.studio_available}>
                              Studio (best quality){splitterModel.studio_available ? '' : ' — Missing ONNX'}
                            </option>
                            <option value="light" disabled={!splitterModel.light_available}>
                              Light (fast CPU){splitterModel.light_available ? '' : ' — Missing ONNX'}
                            </option>
                            <option value="demucs">Demucs AI (PyTorch 4-stem)</option>
                          </select>
                          {splitterModel.can_import_to_store && (
                            <button
                              type="button"
                              disabled={modelBusy !== null}
                              onClick={() => void runModelAction('imp-splitter', importSplitterModels)}
                              className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                            >
                              Copy into DubVibe store
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  {voiceprintModel && (
                    <div className={`rounded-xl border p-4 ${voiceprintModel.installed ? 'border-sky-500/30 bg-sky-500/[0.05]' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex flex-wrap items-start justify-between gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-2">
                            <p className="text-sm font-medium text-slate-100">{voiceprintModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${voiceprintModel.active_engine === 'campplus' ? 'bg-sky-500/20 text-sky-200' : 'bg-slate-700/60 text-slate-300'}`}>
                              {voiceprintModel.active_engine === 'campplus' ? 'CAM++ Active' : 'Resemblyzer Active'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-400">
                            192-dim ONNX speaker voiceprints (~25 ms/line on CPU) for sharper multi-speaker clustering and VoxCPM2 reference selection.
                          </p>
                        </div>
                        <div className="flex shrink-0 flex-col items-end gap-2">
                          <select
                            aria-label="Active speaker voiceprint engine"
                            value={voiceprintModel.selected_engine}
                            disabled={modelBusy !== null}
                            onChange={(e) => {
                              const next = e.target.value as 'auto' | 'campplus' | 'resemblyzer';
                              void runModelAction('sel-voiceprint', () => selectVoiceprintEngine(next));
                            }}
                            className="rounded-lg border border-sky-500/30 bg-slate-950 px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-sky-400 focus:outline-none disabled:opacity-50"
                          >
                            <option value="auto">Auto (CAM++ preferred)</option>
                            <option value="campplus" disabled={!voiceprintModel.installed}>
                              CAM++ ONNX{voiceprintModel.installed ? ` (${voiceprintModel.size_mb?.toFixed(0) ?? 28} MB)` : ' — Missing'}
                            </option>
                            <option value="resemblyzer">Resemblyzer (Legacy)</option>
                          </select>
                          {voiceprintModel.can_import_to_store && (
                            <button
                              type="button"
                              disabled={modelBusy !== null}
                              onClick={() => void runModelAction('imp-voiceprint', importVoiceprintModel)}
                              className="rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
                            >
                              Copy into DubVibe store
                            </button>
                          )}
                        </div>
                      </div>
                    </div>
                  )}

                  {(genderModel || genderXlsr53Model) && (
                    <div className="space-y-2.5 rounded-xl border border-amber-500/25 bg-slate-950/50 p-3">
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <div>
                          <p className="text-xs font-semibold text-amber-200">Voice Gender Classifier (Male / Female Dual Voice)</p>
                          <p className="text-[11px] text-slate-400">
                            Choose between fast ECAPA-TDNN (default) or High-Accuracy Wav2Vec2-XLSR-53. Automatically falls back to ECAPA-TDNN / pitch F0 if XLSR-53 is not downloaded yet.
                          </p>
                        </div>
                        <select
                          aria-label="Active voice gender classifier"
                          value={genderXlsr53Model?.selected ? 'wav2vec2-xlsr-53' : 'ecapa'}
                          disabled={modelBusy !== null}
                          onChange={(e) => {
                            const next = e.target.value as 'ecapa' | 'wav2vec2-xlsr-53';
                            void runModelAction('sel-gender', () => selectGenderModel(next));
                          }}
                          className="rounded-lg border border-amber-500/30 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-100 focus:border-amber-400 focus:outline-none disabled:opacity-50"
                        >
                          <option value="ecapa">ECAPA-TDNN (59 MB · Fast)</option>
                          <option value="wav2vec2-xlsr-53">
                            Wav2Vec2-XLSR-53 (1.2 GB · High Accuracy){genderXlsr53Model?.installed ? '' : ' — Not downloaded'}
                          </option>
                        </select>
                      </div>

                      {genderModel && (
                        <div className={`rounded-xl border p-3.5 transition ${genderModel.selected ? 'border-amber-400/50 bg-amber-500/[0.07]' : genderModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                          <div className="flex items-start gap-3">
                            <input
                              type="radio"
                              name="gender-classifier-choice"
                              checked={Boolean(genderModel.selected)}
                              disabled={modelBusy !== null}
                              onChange={() => void runModelAction('sel-gender', () => selectGenderModel('ecapa'))}
                              className="mt-1 h-4 w-4 cursor-pointer accent-amber-400"
                              aria-label="Select ECAPA-TDNN voice gender classifier"
                            />
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                                <p className="text-sm font-medium text-slate-200">{genderModel.name}</p>
                                {genderModel.selected && (
                                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-200">
                                    Active
                                  </span>
                                )}
                                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${genderModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                    : !genderModel.installed && genderModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                      : genderModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                        : genderModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                          : 'bg-slate-700/60 text-slate-300'
                                  }`}>
                                  {genderModel.status === 'downloading' ? `Downloading ${clampProgress(genderModel.progress)}%`
                                    : genderModel.installed ? '✓ Installed'
                                      : genderModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(genderModel.progress)}%`
                                        : genderModel.status === 'error' ? 'Error' : 'Not installed'}
                                </span>
                              </div>
                              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                                {genderModel.installed
                                  ? `${genderModel.size_mb?.toFixed(0)} MB · JaesungHuh/voice-gender-classifier · fast default classifier for Male/Female voices.`
                                  : `~${genderModel.total_mb} MB download · fast default ECAPA-TDNN classifier (JaesungHuh/voice-gender-classifier, MIT).`}
                              </p>
                            </div>
                            <div className="flex shrink-0 items-center gap-2">
                              {(genderModel.status === 'error' || (genderModel.status === 'not_installed' && genderModel.downloaded_mb >= 1)) && (
                                <button
                                  onClick={() => { setGenderConfirm(false); void runModelAction('dl-gender', downloadGender); }}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                                >
                                  {genderModel.downloaded_mb >= 1 ? 'Resume' : 'Retry'}
                                </button>
                              )}
                              {genderModel.status === 'not_installed' && genderModel.downloaded_mb < 1 && !genderConfirm && (
                                <button
                                  onClick={() => setGenderConfirm(true)}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                                >
                                  Download
                                </button>
                              )}
                              {genderModel.status === 'not_installed' && genderModel.downloaded_mb < 1 && genderConfirm && (
                                <>
                                  <button
                                    onClick={() => { setGenderConfirm(false); void runModelAction('dl-gender', downloadGender); }}
                                    disabled={modelBusy !== null}
                                    className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-100 hover:bg-sky-500/30 transition disabled:opacity-40"
                                  >
                                    Confirm download (~{genderModel.total_mb} MB)
                                  </button>
                                  <button
                                    onClick={() => setGenderConfirm(false)}
                                    className="shrink-0 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/5 transition"
                                  >
                                    Cancel
                                  </button>
                                </>
                              )}
                              {(genderModel.installed || genderModel.downloaded_mb >= 1) && genderModel.status !== 'downloading' && (
                                <button
                                  onClick={() => void runModelAction('del-gender', deleteGender)}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                                >
                                  Delete
                                </button>
                              )}
                            </div>
                          </div>
                          {(genderModel.status === 'downloading' || (!genderModel.installed && genderModel.downloaded_mb >= 1)) && (
                            <div className="mt-3">
                              <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                                <div className={`h-full rounded-full transition-all ${genderModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(genderModel.progress)}%` }} />
                              </div>
                              <p className="mt-1 text-[10px] text-slate-500">{genderModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(genderModel.total_mb)} MB{genderModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                            </div>
                          )}
                          {genderModel.status === 'error' && genderModel.error && (
                            <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{genderModel.error}</p>
                          )}
                        </div>
                      )}

                      {genderXlsr53Model && (
                        <div className={`rounded-xl border p-3.5 transition ${genderXlsr53Model.selected ? 'border-amber-400/50 bg-amber-500/[0.07]' : genderXlsr53Model.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                          <div className="flex items-start gap-3">
                            <input
                              type="radio"
                              name="gender-classifier-choice"
                              checked={Boolean(genderXlsr53Model.selected)}
                              disabled={modelBusy !== null}
                              onChange={() => void runModelAction('sel-gender', () => selectGenderModel('wav2vec2-xlsr-53'))}
                              className="mt-1 h-4 w-4 cursor-pointer accent-amber-400"
                              aria-label="Select Wav2Vec2-XLSR-53 voice gender classifier"
                            />
                            <div className="min-w-0 flex-1">
                              <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                                <p className="text-sm font-medium text-slate-200">{genderXlsr53Model.name}</p>
                                {genderXlsr53Model.selected && (
                                  <span className="rounded-full bg-amber-500/20 px-2 py-0.5 text-[10px] font-semibold text-amber-200">
                                    {genderXlsr53Model.installed ? 'Active' : 'Selected (fallback active)'}
                                  </span>
                                )}
                                <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${genderXlsr53Model.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                    : !genderXlsr53Model.installed && genderXlsr53Model.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                      : genderXlsr53Model.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                        : genderXlsr53Model.installed ? 'bg-emerald-500/20 text-emerald-200'
                                          : 'bg-slate-700/60 text-slate-300'
                                  }`}>
                                  {genderXlsr53Model.status === 'downloading' ? `Downloading ${clampProgress(genderXlsr53Model.progress)}%`
                                    : genderXlsr53Model.installed ? '✓ Installed'
                                      : genderXlsr53Model.downloaded_mb >= 1 ? `Paused · ${clampProgress(genderXlsr53Model.progress)}%`
                                        : genderXlsr53Model.status === 'error' ? 'Error' : 'Not installed'}
                                </span>
                              </div>
                              <p className="mt-1 text-xs leading-relaxed text-slate-500">
                                {genderXlsr53Model.installed
                                  ? `${genderXlsr53Model.size_mb?.toFixed(0)} MB · alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech · high-accuracy multilingual XLSR-53 classifier (CUDA/CPU).`
                                  : `~1.2 GB download · alefiury/wav2vec2-large-xlsr-53-gender-recognition-librispeech · higher accuracy on difficult/expressive voices; falls back to ECAPA-TDNN until downloaded.`}
                              </p>
                              {genderXlsr53Model.runtime_problem && (
                                <p className="mt-1.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
                                  {genderXlsr53Model.runtime_problem}
                                </p>
                              )}
                            </div>
                            <div className="flex shrink-0 items-center gap-2">
                              {(genderXlsr53Model.status === 'error' || (genderXlsr53Model.status === 'not_installed' && genderXlsr53Model.downloaded_mb >= 1)) && (
                                <button
                                  onClick={() => { setGenderXlsr53Confirm(false); void runModelAction('dl-gender-xlsr53', downloadGenderXlsr53); }}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                                >
                                  {genderXlsr53Model.downloaded_mb >= 1 ? 'Resume' : 'Retry'}
                                </button>
                              )}
                              {genderXlsr53Model.status === 'not_installed' && genderXlsr53Model.downloaded_mb < 1 && !genderXlsr53Confirm && (
                                <button
                                  onClick={() => setGenderXlsr53Confirm(true)}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                                >
                                  Download
                                </button>
                              )}
                              {genderXlsr53Model.status === 'not_installed' && genderXlsr53Model.downloaded_mb < 1 && genderXlsr53Confirm && (
                                <>
                                  <button
                                    onClick={() => { setGenderXlsr53Confirm(false); void runModelAction('dl-gender-xlsr53', downloadGenderXlsr53); }}
                                    disabled={modelBusy !== null}
                                    className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-100 hover:bg-sky-500/30 transition disabled:opacity-40"
                                  >
                                    Confirm (~1.2 GB)
                                  </button>
                                  <button
                                    onClick={() => setGenderXlsr53Confirm(false)}
                                    className="shrink-0 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/5 transition"
                                  >
                                    Cancel
                                  </button>
                                </>
                              )}
                              {(genderXlsr53Model.installed || genderXlsr53Model.downloaded_mb >= 1) && genderXlsr53Model.status !== 'downloading' && (
                                <button
                                  onClick={() => void runModelAction('del-gender-xlsr53', deleteGenderXlsr53)}
                                  disabled={modelBusy !== null}
                                  className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                                >
                                  Delete
                                </button>
                              )}
                            </div>
                          </div>
                          {(genderXlsr53Model.status === 'downloading' || (!genderXlsr53Model.installed && genderXlsr53Model.downloaded_mb >= 1)) && (
                            <div className="mt-3">
                              <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                                <div className={`h-full rounded-full transition-all ${genderXlsr53Model.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(genderXlsr53Model.progress)}%` }} />
                              </div>
                              <p className="mt-1 text-[10px] text-slate-500">{genderXlsr53Model.downloaded_mb.toFixed(0)} MB / ~{Math.round(genderXlsr53Model.total_mb)} MB{genderXlsr53Model.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                            </div>
                          )}
                          {genderXlsr53Model.status === 'error' && genderXlsr53Model.error && (
                            <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{genderXlsr53Model.error}</p>
                          )}
                        </div>
                      )}
                    </div>
                  )}

                  {vocalEventsModel && (
                    <div className="space-y-2.5 rounded-xl border border-violet-500/25 bg-slate-950/50 p-3">
                      <div>
                        <p className="text-xs font-semibold text-violet-200">Vocal-Event Classifier (Optional · Emotional Vocalizations)</p>
                        <p className="text-[11px] text-slate-400">
                          AudioSet AST recognizes screams, laughter, crying and gasps the strict acoustic gate can miss, and labels kept events. Not installed = DSP + ASR only.
                        </p>
                      </div>
                      <div className={`rounded-xl border p-3.5 transition ${vocalEventsModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                        <div className="flex items-start gap-3">
                          <div className="min-w-0 flex-1">
                            <div className="flex flex-wrap items-center gap-x-2 gap-y-1">
                              <p className="text-sm font-medium text-slate-200">{vocalEventsModel.name}</p>
                              <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${vocalEventsModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !vocalEventsModel.installed && vocalEventsModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : vocalEventsModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : vocalEventsModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                                {vocalEventsModel.status === 'downloading' ? `Downloading ${clampProgress(vocalEventsModel.progress)}%`
                                  : vocalEventsModel.installed ? '✓ Installed'
                                    : vocalEventsModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(vocalEventsModel.progress)}%`
                                      : vocalEventsModel.status === 'error' ? 'Error' : 'Not installed'}
                              </span>
                            </div>
                            <p className="mt-1 text-xs leading-relaxed text-slate-500">
                              {vocalEventsModel.installed
                                ? `${vocalEventsModel.size_mb?.toFixed(0) ?? Math.round(vocalEventsModel.total_mb)} MB · MIT/ast-finetuned-audioset-10-10-0.4593 · rescues expressive vocalizations without keeping spoken dialogue (CPU/GPU).`
                                : `~${Math.round(vocalEventsModel.total_mb)} MB download · MIT/ast-finetuned-audioset-10-10-0.4593 · optional rescue classifier; DSP + ASR keeps working without it.`}
                            </p>
                            {vocalEventsModel.runtime_problem && (
                              <p className="mt-1.5 rounded border border-amber-500/30 bg-amber-500/10 px-2 py-1 text-[10px] text-amber-200">
                                {vocalEventsModel.runtime_problem}
                              </p>
                            )}
                          </div>
                          <div className="flex shrink-0 items-center gap-2">
                            {(vocalEventsModel.status === 'not_installed' || vocalEventsModel.status === 'error') && (
                              <button
                                onClick={() => void runModelAction('dl-vocal-events', downloadVocalEvents)}
                                disabled={modelBusy !== null || Boolean(vocalEventsModel.runtime_problem)}
                                className="shrink-0 rounded-lg border border-violet-500/30 bg-violet-500/10 px-3 py-1.5 text-xs font-medium text-violet-200 hover:bg-violet-500/20 transition disabled:opacity-40"
                              >
                                {vocalEventsModel.downloaded_mb >= 1 ? 'Resume' : vocalEventsModel.status === 'error' ? 'Retry' : 'Download'}
                              </button>
                            )}
                            {vocalEventsModel.installed && vocalEventsModel.status !== 'downloading' && (
                              <button
                                onClick={() => void runModelAction('del-vocal-events', deleteVocalEvents)}
                                disabled={modelBusy !== null}
                                className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                              >
                                Delete
                              </button>
                            )}
                          </div>
                        </div>
                        {(vocalEventsModel.status === 'downloading' || (!vocalEventsModel.installed && vocalEventsModel.downloaded_mb >= 1)) && (
                          <div className="mt-3">
                            <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                              <div className={`h-full rounded-full transition-all ${vocalEventsModel.status === 'downloading' ? 'bg-gradient-to-r from-violet-500 to-sky-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(vocalEventsModel.progress)}%` }} />
                            </div>
                            <p className="mt-1 text-[10px] text-slate-500">{vocalEventsModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(vocalEventsModel.total_mb)} MB{vocalEventsModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                          </div>
                        )}
                        {vocalEventsModel.status === 'error' && vocalEventsModel.error && (
                          <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{vocalEventsModel.error}</p>
                        )}
                      </div>
                    </div>
                  )}
                </div>
              </section>

              {/* STEP 3: Offline Translation */}
              <section id="models-step-3" className="rounded-2xl border-2 border-violet-500/35 bg-violet-500/[0.03] p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-violet-500/20 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-violet-400 text-xs font-bold text-slate-950">3</span>
                  <div>
                    <h3 className="text-sm font-semibold text-violet-200">Translation Models · Offline (បកប្រែអត្ថបទ)</h3>
                    <p className="text-[11px] text-slate-400">Local subtitle translation engines (Qwen3 4B &amp; NLLB-200)</p>
                  </div>
                </div>

                <div className="space-y-3">
                  {qwenModel && (
                    <div className={`rounded-xl border p-4 ${qwenModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{qwenModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${qwenModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !qwenModel.installed && qwenModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : qwenModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : qwenModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {qwenModel.status === 'downloading' ? `Downloading ${clampProgress(qwenModel.progress)}%`
                                : qwenModel.installed ? '✓ Installed'
                                  : qwenModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(qwenModel.progress)}%`
                                    : qwenModel.status === 'error' ? 'Error' : 'Not installed'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">
                            {qwenModel.installed
                              ? `${qwenModel.size_mb?.toFixed(0)} MB · local translation, works offline`
                              : `~${qwenModel.total_mb} MB download · local translation engine, works offline`}
                          </p>
                          {qwenModel.installed && qwenModel.backend_label && (
                            <p className={`mt-1 text-[10px] leading-4 ${qwenModel.runtime_problem ? 'text-amber-300/80' : 'text-slate-500'}`}>
                              {qwenModel.runtime_problem
                                ? `Cannot start: ${qwenModel.runtime_problem}`
                                : `Runs on ${qwenModel.backend_label}${qwenModel.backend === 'cpu' ? ' — no NVIDIA GPU needed' : ''}${qwenModel.backend_reason ? ` · ${qwenModel.backend_reason}` : ''}`}
                            </p>
                          )}
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(qwenModel.status === 'not_installed' || qwenModel.status === 'error') && (
                            <button
                              onClick={() => void runModelAction('dl-qwen', downloadQwen)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {qwenModel.downloaded_mb >= 1 ? 'Resume' : qwenModel.status === 'error' ? 'Retry' : 'Download'}
                            </button>
                          )}
                          {(qwenModel.installed || qwenModel.downloaded_mb >= 1) && qwenModel.status !== 'downloading' && (
                            <button
                              onClick={() => void runModelAction('del-qwen', deleteQwen)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(qwenModel.status === 'downloading' || (!qwenModel.installed && qwenModel.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${qwenModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(qwenModel.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">{qwenModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(qwenModel.total_mb)} MB{qwenModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                        </div>
                      )}
                      {qwenModel.status === 'error' && qwenModel.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{qwenModel.error}</p>
                      )}
                    </div>
                  )}

                  {nllbModel && (
                    <div className={`rounded-xl border p-4 ${nllbModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{nllbModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${nllbModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !nllbModel.installed && nllbModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : nllbModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : nllbModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {nllbModel.status === 'downloading' ? `Downloading ${clampProgress(nllbModel.progress)}%`
                                : nllbModel.installed ? '✓ Installed'
                                  : nllbModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(nllbModel.progress)}%`
                                    : nllbModel.status === 'error' ? 'Error' : 'Not installed'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">
                            {nllbModel.installed
                              ? `${nllbModel.size_mb?.toFixed(0)} MB · offline translation. Choose it in Translation engine.`
                              : `~${nllbModel.total_mb} MB download · offline translation, 200 languages. Research model, non-commercial license (cc-by-nc-4.0).`}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(nllbModel.status === 'error' || (nllbModel.status === 'not_installed' && nllbModel.downloaded_mb >= 1)) && (
                            <button
                              onClick={() => { setNllbConfirm(false); void runModelAction('dl-nllb', downloadNllb); }}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {nllbModel.downloaded_mb >= 1 ? 'Resume' : 'Retry'}
                            </button>
                          )}
                          {nllbModel.status === 'not_installed' && nllbModel.downloaded_mb < 1 && !nllbConfirm && (
                            <button
                              onClick={() => setNllbConfirm(true)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              Download
                            </button>
                          )}
                          {nllbModel.status === 'not_installed' && nllbModel.downloaded_mb < 1 && nllbConfirm && (
                            <>
                              <button
                                onClick={() => { setNllbConfirm(false); void runModelAction('dl-nllb', downloadNllb); }}
                                disabled={modelBusy !== null}
                                className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-100 hover:bg-sky-500/30 transition disabled:opacity-40"
                              >
                                Confirm download (~{(nllbModel.total_mb / 1024).toFixed(1)} GB)
                              </button>
                              <button
                                onClick={() => setNllbConfirm(false)}
                                className="shrink-0 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/5 transition"
                              >
                                Cancel
                              </button>
                            </>
                          )}
                          {(nllbModel.installed || nllbModel.downloaded_mb >= 1) && nllbModel.status !== 'downloading' && (
                            <button
                              onClick={() => void runModelAction('del-nllb', deleteNllb)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(nllbModel.status === 'downloading' || (!nllbModel.installed && nllbModel.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${nllbModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(nllbModel.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">{nllbModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(nllbModel.total_mb)} MB{nllbModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                        </div>
                      )}
                      {nllbModel.status === 'error' && nllbModel.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{nllbModel.error}</p>
                      )}
                    </div>
                  )}
                </div>
              </section>

              {/* STEP 4: Offline Voice / TTS & Voice Clone */}
              <section id="models-step-4" className="rounded-2xl border-2 border-emerald-500/35 bg-emerald-500/[0.03] p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-emerald-500/20 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-emerald-400 text-xs font-bold text-slate-950">4</span>
                  <div>
                    <h3 className="text-sm font-semibold text-emerald-200">Voice &amp; TTS Models · Offline (សំឡេងនិយាយ &amp; Voice Clone)</h3>
                    <p className="text-[11px] text-slate-400">Offline English &amp; Khmer dubbing voices (Edge TTS online needs no download)</p>
                  </div>
                </div>

                <div className="space-y-3">
                  {voxcpmOnnxModel && (
                    <div className={`rounded-xl border p-4 ${voxcpmOnnxModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{voxcpmOnnxModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${voxcpmOnnxModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !voxcpmOnnxModel.installed && voxcpmOnnxModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : voxcpmOnnxModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : voxcpmOnnxModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {voxcpmOnnxModel.status === 'downloading' ? `Downloading ${clampProgress(voxcpmOnnxModel.progress)}%`
                                : voxcpmOnnxModel.installed ? 'Installed'
                                  : voxcpmOnnxModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(voxcpmOnnxModel.progress)}%`
                                    : voxcpmOnnxModel.status === 'error' ? 'Error' : 'Not installed'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">
                            Khmer Voice Clone · 1.9 GB
                            {voxcpmOnnxModel.hardware
                              ? voxcpmOnnxModel.hardware.device === 'cuda'
                                ? ` · GPU: ${voxcpmOnnxModel.hardware.gpu || 'CUDA'}`
                                : ' · CPU mode (NVIDIA CUDA optional in Step 5)'
                              : ''}
                            {voxcpmOnnxModel.installed
                              ? ` · ${voxcpmOnnxModel.size_mb?.toFixed(0)} MB on disk · offline English & Khmer TTS with voice cloning (Apache-2.0).`
                              : ' · lightweight int4/fp16 ONNX Runtime build, offline English & Khmer TTS with voice cloning (Apache-2.0).'}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(voxcpmOnnxModel.status === 'error' || (voxcpmOnnxModel.status === 'not_installed' && voxcpmOnnxModel.downloaded_mb >= 1)) && (
                            <button
                              onClick={() => { void runModelAction('dl-voxcpm-onnx', () => downloadVoxcpmOnnx()); }}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {voxcpmOnnxModel.downloaded_mb >= 1 ? 'Resume' : 'Retry'}
                            </button>
                          )}
                          {voxcpmOnnxModel.status === 'not_installed' && voxcpmOnnxModel.downloaded_mb < 1 && (
                            <button
                              onClick={() => { void runModelAction('dl-voxcpm-onnx', () => downloadVoxcpmOnnx()); }}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              1-Click Install
                            </button>
                          )}
                          {(voxcpmOnnxModel.installed || voxcpmOnnxModel.downloaded_mb >= 1) && voxcpmOnnxModel.status !== 'downloading' && (
                            <button
                              onClick={() => void runModelAction('del-voxcpm-onnx', () => deleteVoxcpmOnnx())}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(voxcpmOnnxModel.status === 'downloading' || (!voxcpmOnnxModel.installed && voxcpmOnnxModel.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${voxcpmOnnxModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(voxcpmOnnxModel.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">{voxcpmOnnxModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(voxcpmOnnxModel.total_mb)} MB{voxcpmOnnxModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                        </div>
                      )}
                      {voxcpmOnnxModel.status === 'error' && voxcpmOnnxModel.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{voxcpmOnnxModel.error}</p>
                      )}
                    </div>
                  )}

                  {voxcpmModel && (
                    <div className={`rounded-xl border p-4 ${voxcpmModel.installed ? 'border-emerald-500/30 bg-emerald-500/5' : 'border-white/10 bg-slate-900/80'}`}>
                      <div className="flex items-start gap-3">
                        <div className="min-w-0 flex-1">
                          <div className="flex flex-wrap items-center gap-x-2.5 gap-y-1">
                            <p className="text-sm font-medium text-slate-200">{voxcpmModel.name}</p>
                            <span className={`rounded-full px-2 py-0.5 text-[10px] font-semibold ${voxcpmModel.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                                : !voxcpmModel.installed && voxcpmModel.downloaded_mb >= 1 ? 'bg-amber-500/20 text-amber-200'
                                  : voxcpmModel.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                                    : voxcpmModel.installed ? 'bg-emerald-500/20 text-emerald-200'
                                      : 'bg-slate-700/60 text-slate-300'
                              }`}>
                              {voxcpmModel.status === 'downloading' ? `Downloading ${clampProgress(voxcpmModel.progress)}%`
                                : voxcpmModel.installed ? '✓ Installed'
                                  : voxcpmModel.downloaded_mb >= 1 ? `Paused · ${clampProgress(voxcpmModel.progress)}%`
                                    : voxcpmModel.status === 'error' ? 'Error' : 'Not installed'}
                            </span>
                          </div>
                          <p className="mt-1 text-xs leading-relaxed text-slate-500">
                            {voxcpmModel.installed
                              ? `${voxcpmModel.size_mb?.toFixed(0)} MB · Offline English & Khmer voice (Apache-2.0, commercial use allowed). CPU works but is slow; a CUDA GPU is much faster.`
                              : `~${(voxcpmModel.total_mb / 1024).toFixed(1)} GB download · offline English & Khmer voice. Apache-2.0 license. Slow on CPU; a CUDA GPU is recommended.`}
                          </p>
                        </div>
                        <div className="flex shrink-0 items-center gap-2">
                          {(voxcpmModel.status === 'error' || (voxcpmModel.status === 'not_installed' && voxcpmModel.downloaded_mb >= 1)) && (
                            <button
                              onClick={() => { setVoxcpmConfirm(false); void runModelAction('dl-voxcpm2', () => downloadVoxcpm()); }}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              {voxcpmModel.downloaded_mb >= 1 ? 'Resume' : 'Retry'}
                            </button>
                          )}
                          {voxcpmModel.status === 'not_installed' && voxcpmModel.downloaded_mb < 1 && !voxcpmConfirm && (
                            <button
                              onClick={() => setVoxcpmConfirm(true)}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                            >
                              Download
                            </button>
                          )}
                          {voxcpmModel.status === 'not_installed' && voxcpmModel.downloaded_mb < 1 && voxcpmConfirm && (
                            <>
                              <button
                                onClick={() => { setVoxcpmConfirm(false); void runModelAction('dl-voxcpm2', () => downloadVoxcpm()); }}
                                disabled={modelBusy !== null}
                                className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/20 px-3 py-1.5 text-xs font-medium text-sky-100 hover:bg-sky-500/30 transition disabled:opacity-40"
                              >
                                Confirm download (~{(voxcpmModel.total_mb / 1024).toFixed(1)} GB)
                              </button>
                              <button
                                onClick={() => setVoxcpmConfirm(false)}
                                className="shrink-0 rounded-lg border border-white/10 px-3 py-1.5 text-xs font-medium text-slate-300 hover:bg-white/5 transition"
                              >
                                Cancel
                              </button>
                            </>
                          )}
                          {(voxcpmModel.installed || voxcpmModel.downloaded_mb >= 1) && voxcpmModel.status !== 'downloading' && (
                            <button
                              onClick={() => void runModelAction('del-voxcpm2', () => deleteVoxcpm())}
                              disabled={modelBusy !== null}
                              className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                            >
                              Delete
                            </button>
                          )}
                        </div>
                      </div>
                      {(voxcpmModel.status === 'downloading' || (!voxcpmModel.installed && voxcpmModel.downloaded_mb >= 1)) && (
                        <div className="mt-3">
                          <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                            <div className={`h-full rounded-full transition-all ${voxcpmModel.status === 'downloading' ? 'bg-gradient-to-r from-sky-500 to-violet-500' : 'bg-amber-500/70'}`} style={{ width: `${clampProgress(voxcpmModel.progress)}%` }} />
                          </div>
                          <p className="mt-1 text-[10px] text-slate-500">{voxcpmModel.downloaded_mb.toFixed(0)} MB / ~{Math.round(voxcpmModel.total_mb)} MB{voxcpmModel.status !== 'downloading' ? ' saved — ready to resume' : ''}</p>
                        </div>
                      )}
                      {voxcpmModel.status === 'error' && voxcpmModel.error && (
                        <p className="mt-3 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{voxcpmModel.error}</p>
                      )}
                    </div>
                  )}
                </div>
              </section>

              {/* STEP 5: Optional NVIDIA GPU Acceleration Packs */}
              <section id="models-step-5" className="rounded-2xl border-2 border-cyan-500/35 bg-cyan-500/[0.03] p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-cyan-500/20 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-cyan-400 text-xs font-bold text-slate-950">5</span>
                  <div>
                    <h3 className="text-sm font-semibold text-cyan-200">GPU Acceleration Packs · Optional (បង្កើនល្បឿន NVIDIA CUDA)</h3>
                    <p className="text-[11px] text-slate-400">Only needed on PCs with an NVIDIA GPU — CPU laptops can skip this section</p>
                  </div>
                </div>

                {cudaPack && (
                  <div className={`mb-3 rounded-xl border p-3 ${cudaPack.status === 'installed' ? 'border-emerald-500/30 bg-emerald-500/5'
                      : cudaPack.status === 'unavailable' ? 'border-white/10 bg-slate-900/60'
                        : 'border-white/10 bg-slate-900/80'
                    }`}>
                    <div className="flex items-center gap-3">
                      <div className="min-w-0 flex-1">
                        <p className="truncate text-sm font-medium text-slate-200">{cudaPack.name}</p>
                        <p className="text-[10px] text-slate-500">
                          {cudaPack.gpu
                            ? `NVIDIA GPU detected: ${cudaPack.gpu.name} · VRAM ${cudaPack.gpu.vram_gb} GB`
                            : 'No NVIDIA GPU detected on this machine'}
                          {cudaPack.status === 'installed' && cudaPack.installed
                            ? ` · pack installed${cudaPack.size_mb ? ` (${(cudaPack.size_mb / 1024).toFixed(1)} GB)` : ''}`
                            : ''}
                        </p>
                        <p className="mt-0.5 text-[10px] text-slate-500">
                          Accelerates Faster-Whisper transcription and Qwen3 4B translation. VoxCPM uses the GPU when a CUDA build of torch is installed; NLLB and Demucs run on CPU.
                        </p>
                      </div>
                      <span className={`shrink-0 rounded-full px-2 py-1 text-[10px] font-semibold ${cudaPack.status === 'installed' ? 'bg-emerald-500/20 text-emerald-200'
                          : cudaPack.status === 'downloading' ? 'bg-amber-500/20 text-amber-200'
                            : cudaPack.status === 'error' ? 'bg-rose-500/20 text-rose-200'
                              : cudaPack.status === 'unavailable' ? 'bg-slate-700/60 text-slate-400'
                                : 'bg-sky-500/20 text-sky-200'
                        }`}>
                        {cudaPack.status === 'unavailable' ? 'No NVIDIA GPU'
                          : cudaPack.status === 'downloading' ? `Downloading ${clampProgress(cudaPack.progress)}%`
                            : cudaPack.status === 'installed' ? '✓ Installed'
                              : cudaPack.status === 'error' ? 'Error'
                                : 'Ready to download'}
                      </span>
                      {(cudaPack.status === 'available' || cudaPack.status === 'error') && (
                        <button
                          onClick={() => void runModelAction('dl-gpupack', downloadCudaPack)}
                          disabled={modelBusy !== null}
                          className="shrink-0 rounded-lg border border-sky-500/30 bg-sky-500/10 px-2.5 py-1.5 text-xs font-medium text-sky-200 hover:bg-sky-500/20 transition disabled:opacity-40"
                        >
                          {cudaPack.status === 'error' ? 'Retry' : 'Download'}
                        </button>
                      )}
                      {cudaPack.status === 'installed' && cudaPack.installed && (
                        <button
                          onClick={() => void runModelAction('del-gpupack', deleteCudaPack)}
                          disabled={modelBusy !== null}
                          className="shrink-0 rounded-lg border border-rose-500/30 bg-rose-500/10 px-2.5 py-1.5 text-xs font-medium text-rose-300 hover:bg-rose-500/20 transition disabled:opacity-40"
                        >
                          Delete
                        </button>
                      )}
                    </div>
                    {cudaPack.status === 'downloading' && (
                      <div className="mt-2">
                        <div className="h-2 overflow-hidden rounded-full bg-slate-800">
                          <div className="h-full rounded-full bg-gradient-to-r from-sky-500 to-violet-500 transition-all" style={{ width: `${clampProgress(cudaPack.progress)}%` }} />
                        </div>
                        <p className="mt-1 text-[10px] text-slate-500">
                          {Math.min(Math.round(cudaPack.total_mb), Math.round(cudaPack.downloaded_mb))} MB / ~{Math.round(cudaPack.total_mb)} MB · faster Whisper + Qwen translation on NVIDIA
                        </p>
                      </div>
                    )}
                    {cudaPack.status === 'error' && cudaPack.error && (
                      <p className="mt-2 rounded border border-rose-500/30 bg-rose-500/10 px-2 py-1 text-[10px] text-rose-200">{cudaPack.error}</p>
                    )}
                    {cudaPack.status === 'unavailable' && (
                      <p className="mt-2 text-[10px] leading-4 text-slate-500">
                        The pack only helps on machines with an NVIDIA GPU (CUDA 12 driver required). Whisper and Qwen run on CPU otherwise.
                      </p>
                    )}
                  </div>
                )}

                <VoxCpmGpuRuntimeCard onNotice={setNotice} />
                <VoxCpmOnnxGpuRuntimeCard onNotice={setNotice} />
              </section>

              {/* STEP 6: Storage & Cache */}
              <section id="models-step-6" className="rounded-2xl border-2 border-slate-600/50 bg-slate-900/50 p-4">
                <div className="mb-3 flex items-center gap-2.5 border-b border-white/10 pb-2.5">
                  <span className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-slate-400 text-xs font-bold text-slate-950">6</span>
                  <div>
                    <h3 className="text-sm font-semibold text-slate-200">Storage &amp; Cache (ទំហំផ្ទុក និងសម្អាត Cache)</h3>
                    <p className="text-[11px] text-slate-400">Manage shared model disk usage and clear temporary caches</p>
                  </div>
                </div>

                <StorageCleanerPanel
                  onCleaned={() => {
                    void useStudioStore.getState().refreshTranslationCache();
                  }}
                />

                {(() => {
                  const storage = useStudioStore.getState().modelStorage;
                  if (!storage) return null;
                  return (
                    <p className="mt-3 text-[10px] text-slate-500">
                      Storage: {storage.root} · {storage.installed_mb.toFixed(0)} MB used · {storage.free_gb} GB free
                    </p>
                  );
                })()}
              </section>
            </div>
          </div>
        </div>
      )}

      {/* Auto-Fix Overlaps: Preview Modal */}
      {fixOverlapsState === 'preview' && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60 backdrop-blur-sm">
          <div className="w-full max-w-lg rounded-2xl border border-white/10 bg-slate-900 p-6 shadow-2xl">
            <h2 className="mb-4 text-base font-semibold text-white">
              Auto-Fix Speech Overlaps
            </h2>

            {fixProposals.length === 0 ? (
              <p className="mb-6 text-sm text-slate-400">No overlaps found — timeline looks good!</p>
            ) : (
              <div className="mb-4 max-h-72 overflow-y-auto space-y-2">
                {fixProposals.map((p) => (
                  <div key={p.segment_id} className="rounded-lg border border-white/10 bg-slate-800/60 px-3 py-2 text-xs">
                    <div className="flex items-center gap-2 mb-1">
                      <span className="font-mono text-slate-300">{p.segment_id}</span>
                      <span className={`rounded px-1.5 py-0.5 text-[10px] font-semibold ${p.type === 'speed_adjust' ? 'bg-sky-500/20 text-sky-300' :
                          p.type === 'silence_absorb' ? 'bg-amber-500/20 text-amber-300' :
                            'bg-rose-500/20 text-rose-300'
                        }`}>
                        {p.type === 'speed_adjust' ? 'Speed' : p.type === 'silence_absorb' ? 'Shift' : 'Retranslate'}
                      </span>
                    </div>
                    <p className="text-slate-400">{p.description}</p>
                    {p.type === 'speed_adjust' && (
                      <p className="mt-0.5 text-slate-500">
                        {p.old_start?.toFixed(2)}s–{p.old_end?.toFixed(2)}s · speed {p.old_speed ?? 1.0} → {p.new_speed}
                      </p>
                    )}
                    {p.type === 'silence_absorb' && (
                      <p className="mt-0.5 text-slate-500">
                        Start: {p.old_start?.toFixed(2)}s → {p.new_start?.toFixed(2)}s
                      </p>
                    )}
                  </div>
                ))}
              </div>
            )}

            <div className="flex justify-end gap-2">
              <button
                onClick={() => setFixOverlapsState('idle')}
                className="rounded-lg border border-white/10 bg-slate-800 px-4 py-2 text-sm text-slate-300 hover:bg-slate-700 transition"
              >
                {fixProposals.length === 0 ? 'Close' : 'Cancel'}
              </button>
              {fixProposals.filter((p) => p.type !== 'needs_retranslation').length > 0 && (
                <button
                  onClick={() => void handleApplyFix()}
                  className="rounded-lg bg-gradient-to-r from-sky-500 to-violet-500 px-4 py-2 text-sm font-semibold text-white shadow-glow transition"
                >
                  Apply {fixProposals.filter((p) => p.type !== 'needs_retranslation').length} fix
                  {fixProposals.filter((p) => p.type !== 'needs_retranslation').length !== 1 ? 'es' : ''}
                </button>
              )}
            </div>
          </div>
        </div>
      )}

      {/* Auto-Fix Overlaps: Applying Overlay */}
      {fixOverlapsState === 'applying' && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-black/60">
          <div className="rounded-2xl border border-white/10 bg-slate-900 px-8 py-6 text-sm text-white">
            Applying fixes…
          </div>
        </div>
      )}

      {/* Auto-Fix Overlaps: Undo Banner */}
      {canUndoOverlaps && fixOverlapsState === 'idle' && (
        <div className="fixed bottom-6 left-1/2 z-40 -translate-x-1/2 flex items-center gap-3 rounded-xl border border-emerald-500/30 bg-slate-900 px-4 py-2.5 shadow-2xl text-sm text-emerald-100">
          <span>
            {fixOverlapsFound > 0
              ? `${fixOverlapsFound} overlap${fixOverlapsFound !== 1 ? 's' : ''} fixed`
              : 'Overlap fixes applied'}
          </span>
          <button
            onClick={() => void handleUndoFix()}
            className="text-sky-400 hover:text-sky-300 font-medium"
          >
            Undo
          </button>
          <button onClick={() => setCanUndoOverlaps(false)} className="text-slate-500 hover:text-slate-400">✕</button>
        </div>
      )}

      {/* Auto-Fix Overlaps: Error Banner */}
      {fixError && fixOverlapsState === 'idle' && (
        <div className="fixed bottom-6 left-1/2 z-40 -translate-x-1/2 flex items-center gap-3 rounded-xl border border-rose-500/30 bg-slate-900 px-4 py-2.5 shadow-2xl text-sm text-rose-200">
          <span>Auto-Fix failed: {fixError}</span>
          <button onClick={() => setFixError(null)} className="text-slate-500 hover:text-slate-400">✕</button>
        </div>
      )}

      {showWebGeminiAssist && transcript.length > 0 && (
        <WebGeminiAssistDialog
          segments={transcript}
          targetLanguage={targetLanguage}
          appName="DubVibe Studio"
          onClose={() => setShowWebGeminiAssist(false)}
          onApply={handleApplyWebGemini}
        />
      )}

      <MultiVideoModal
        open={showMultiVideo}
        onClose={() => setShowMultiVideo(false)}
        items={multiVideoItems}
        mode={multiVideoMode}
        onModeChange={setMultiVideoMode}
        batchRunning={batchRunning}
        stopRequested={batchStopRequested}
        mergeBusy={mergeBusy}
        pickerBusy={pickerBusy}
        activeStepProgress={activeStep?.progress ?? project.progress}
        activeStepDetail={activeStep?.detail ?? ''}
        autoExport={batchAutoExport}
        onAutoExportChange={(value) => {
          setBatchAutoExport(value);
          localStorage.setItem('dubvibe-batch-auto-export', String(value));
        }}
        outputFolder={batchOutputFolder}
        onOutputFolderChange={(value) => {
          setBatchOutputFolder(value);
          localStorage.setItem('dubvibe-batch-export-folder', value);
        }}
        pickedOutputFolder={batchPickedFolder}
        folderPickerSupported={folderPickerSupported}
        onPickOutputFolder={() => void handlePickBatchOutputFolder()}
        onClearPickedOutputFolder={() => setBatchPickedFolder(null)}
        mergeProjectName={mergeProjectName}
        onMergeProjectNameChange={setMergeProjectName}
        autoDubAfterMerge={autoDubAfterMerge}
        onAutoDubAfterMergeChange={setAutoDubAfterMerge}
        onAddFiles={(files, folderLabel) => enqueueMultiVideos(files, folderLabel)}
        onNativeAddFiles={apiAvailable === true ? () => void openVideoPicker({ forceQueue: true }) : undefined}
        onNativeSelectFolder={apiAvailable === true ? () => void openFolderPicker() : undefined}
        onRemoveItem={(id) => setMultiVideoItems((prev) => prev.filter((item) => item.id !== id))}
        onMoveItem={moveMultiItem}
        onClearFinished={() => setMultiVideoItems((prev) => prev.filter((item) => item.status !== 'done'))}
        onClearAll={() => setMultiVideoItems([])}
        onStartBatch={() => void handleStartBatchDub()}
        onStopBatch={() => {
          batchStopRef.current = true;
          setBatchStopRequested(true);
        }}
        onRetryFailed={handleRetryFailedBatch}
        onMergeVideos={() => void handleMergeMultiVideos()}
        onOpenProject={(projectId) => {
          setShowMultiVideo(false);
          void handleSwitchProject(projectId);
        }}
        settingsSummary={`${transcribeLanguage || 'Auto'} → ${targetLanguage} · Translate: ${translationProvider} · Voice: ${ttsProvider} · ${subtitleSync ? (burnSubtitles ? 'Burned subtitles' : 'Soft subtitles') : 'No subtitles'}`}
      />
      <VoxCpmStudioModal
        open={showVoxCpmStudio}
        onClose={() => setShowVoxCpmStudio(false)}
        activeMode={ttsProvider === 'voxcpm_clone' ? 'voxcpm_clone' : 'voxcpm2'}
        onSelectMode={(nextMode) => {
          if (voiceCapabilities['voxcpm2']?.installed !== false && voxcpmLanguageOk) {
            setTtsProvider(nextMode);
            localStorage.setItem('dubvibe-tts-provider', nextMode);
          }
        }}
        projectId={project?.id ?? null}
        targetLanguage={targetLanguage}
        hasSegments={transcript.length > 0}
        installed={voiceCapabilities['voxcpm2']?.installed !== false}
        onNotice={setNotice}
      />
    </div>
  );
}

export default App;
