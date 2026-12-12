import { useMemo, useRef, useState } from 'react';
import {
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Combine,
  ExternalLink,
  Film,
  FolderOpen,
  Layers,
  Loader2,
  Play,
  Plus,
  RotateCcw,
  Square,
  Trash2,
  X,
  AlertCircle,
} from 'lucide-react';

export const VIDEO_EXTENSIONS = new Set(['.mp4', '.mov', '.mkv', '.webm', '.avi', '.m4v']);

const naturalCollator = new Intl.Collator(undefined, { numeric: true, sensitivity: 'base' });

export function isVideoFile(file: File): boolean {
  const lower = (file.name || '').toLowerCase();
  const dot = lower.lastIndexOf('.');
  if (dot >= 0 && VIDEO_EXTENSIONS.has(lower.slice(dot))) return true;
  return Boolean(file.type && file.type.startsWith('video/'));
}

export function fileRelativePath(file: File): string {
  const rel = (file as File & { webkitRelativePath?: string }).webkitRelativePath;
  return rel && rel.trim() ? rel : file.name;
}

export function naturalSortVideos(files: File[]): File[] {
  return [...files].filter(isVideoFile).sort((a, b) =>
    naturalCollator.compare(fileRelativePath(a), fileRelativePath(b)),
  );
}

export function videoStem(filename: string): string {
  return (filename || 'video').replace(/\.[^.]+$/, '').trim() || 'video';
}

interface FileSystemEntryLike {
  isFile: boolean;
  isDirectory: boolean;
  name: string;
  fullPath?: string;
  file?: (success: (file: File) => void, error?: (err: unknown) => void) => void;
  createReader?: () => {
    readEntries: (success: (entries: FileSystemEntryLike[]) => void, error?: (err: unknown) => void) => void;
  };
}

async function readAllDirectoryEntries(entry: FileSystemEntryLike): Promise<FileSystemEntryLike[]> {
  if (!entry.createReader) return [];
  const reader = entry.createReader();
  const collected: FileSystemEntryLike[] = [];
  // Chromium returns at most 100 entries per readEntries() call; loop until empty.
  while (true) {
    const batch = await new Promise<FileSystemEntryLike[]>((resolve) => {
      reader.readEntries(
        (entries) => resolve(entries),
        () => resolve([]),
      );
    });
    if (!batch.length) break;
    collected.push(...batch);
  }
  return collected;
}

async function collectEntryFiles(entry: FileSystemEntryLike, prefix = ''): Promise<File[]> {
  if (entry.isFile && entry.file) {
    const file = await new Promise<File | null>((resolve) => {
      entry.file!(
        (f) => resolve(f),
        () => resolve(null),
      );
    });
    if (!file || !isVideoFile(file)) return [];
    const relPath = prefix ? `${prefix}/${file.name}` : file.name;
    try {
      Object.defineProperty(file, 'webkitRelativePath', { value: relPath, configurable: true });
    } catch {
      // Non-configurable in some browsers; keep plain name.
    }
    return [file];
  }
  if (entry.isDirectory) {
    const nextPrefix = prefix ? `${prefix}/${entry.name}` : entry.name;
    const children = await readAllDirectoryEntries(entry);
    const out: File[] = [];
    for (const child of children) {
      out.push(...(await collectEntryFiles(child, nextPrefix)));
    }
    return out;
  }
  return [];
}

/** Extract all video files from a drag-and-drop DataTransfer (files AND folders). */
export async function extractDroppedVideos(
  dataTransfer: DataTransfer,
): Promise<{ files: File[]; folderName: string | null }> {
  const items = Array.from(dataTransfer.items ?? []);
  const entries: FileSystemEntryLike[] = [];
  let folderName: string | null = null;
  for (const item of items) {
    const getEntry = (item as DataTransferItem & { webkitGetAsEntry?: () => FileSystemEntryLike | null }).webkitGetAsEntry;
    if (typeof getEntry === 'function') {
      const entry = getEntry.call(item);
      if (entry) {
        if (entry.isDirectory && !folderName) folderName = entry.name;
        entries.push(entry);
      }
    }
  }
  if (entries.length > 0) {
    const collected: File[] = [];
    for (const entry of entries) {
      collected.push(...(await collectEntryFiles(entry)));
    }
    return { files: naturalSortVideos(collected), folderName };
  }
  const flat = Array.from(dataTransfer.files ?? []);
  return { files: naturalSortVideos(flat), folderName: null };
}

export type MultiVideoStatus =
  | 'queued'
  | 'uploading'
  | 'separating'
  | 'transcribing'
  | 'translating'
  | 'dubbing'
  | 'exporting'
  | 'done'
  | 'failed'
  | 'skipped';

export interface MultiVideoItem {
  id: string;
  name: string;
  size: number;
  file?: File;
  localPath?: string;
  relativePath: string;
  status: MultiVideoStatus;
  progress?: number;
  progressDetail?: string;
  projectId?: string;
  error?: string;
  exportedFiles?: string[];
  exportFolder?: string | null;
}

interface MultiVideoModalProps {
  open: boolean;
  onClose: () => void;
  items: MultiVideoItem[];
  mode: 'batch' | 'merge';
  onModeChange: (mode: 'batch' | 'merge') => void;
  batchRunning: boolean;
  stopRequested: boolean;
  mergeBusy: boolean;
  pickerBusy?: boolean;
  activeStepProgress?: number;
  activeStepDetail?: string;
  autoExport: boolean;
  onAutoExportChange: (value: boolean) => void;
  autoSeparate: boolean;
  onAutoSeparateChange: (value: boolean) => void;
  outputFolder: string;
  onOutputFolderChange: (value: string) => void;
  pickedOutputFolder: FileSystemDirectoryHandle | null;
  folderPickerSupported: boolean;
  onPickOutputFolder: () => void;
  onClearPickedOutputFolder: () => void;
  mergeProjectName: string;
  onMergeProjectNameChange: (value: string) => void;
  autoDubAfterMerge: boolean;
  onAutoDubAfterMergeChange: (value: boolean) => void;
  onAddFiles: (files: File[], folderLabel?: string | null) => void;
  onNativeAddFiles?: () => void;
  onNativeSelectFolder?: () => void;
  onRemoveItem: (id: string) => void;
  onMoveItem: (id: string, direction: -1 | 1) => void;
  onClearFinished: () => void;
  onClearAll: () => void;
  onStartBatch: () => void;
  onStopBatch: () => void;
  onRetryFailed: () => void;
  onMergeVideos: () => void;
  onOpenProject: (projectId: string) => void;
  settingsSummary: string;
}

const STATUS_BADGES: Record<MultiVideoStatus, { label: string; cls: string }> = {
  queued: { label: 'Queued', cls: 'bg-slate-700/70 text-slate-300' },
  uploading: { label: 'Uploading…', cls: 'bg-sky-500/20 text-sky-200' },
  separating: { label: 'Separating…', cls: 'bg-violet-500/20 text-violet-200' },
  transcribing: { label: 'Transcribing…', cls: 'bg-sky-500/20 text-sky-200' },
  translating: { label: 'Translating…', cls: 'bg-indigo-500/20 text-indigo-200' },
  dubbing: { label: 'Dubbing…', cls: 'bg-amber-500/20 text-amber-200' },
  exporting: { label: 'Exporting…', cls: 'bg-teal-500/20 text-teal-200' },
  done: { label: 'Done', cls: 'bg-emerald-500/20 text-emerald-200' },
  failed: { label: 'Failed', cls: 'bg-rose-500/20 text-rose-200' },
  skipped: { label: 'Skipped', cls: 'bg-slate-700/70 text-slate-400' },
};

const formatSize = (bytes: number): string => {
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

export function MultiVideoModal({
  open,
  onClose,
  items,
  mode,
  onModeChange,
  batchRunning,
  stopRequested,
  mergeBusy,
  pickerBusy = false,
  activeStepProgress = 0,
  activeStepDetail = '',
  autoExport,
  onAutoExportChange,
  autoSeparate,
  onAutoSeparateChange,
  outputFolder,
  onOutputFolderChange,
  pickedOutputFolder,
  folderPickerSupported,
  onPickOutputFolder,
  onClearPickedOutputFolder,
  mergeProjectName,
  onMergeProjectNameChange,
  autoDubAfterMerge,
  onAutoDubAfterMergeChange,
  onAddFiles,
  onNativeAddFiles,
  onNativeSelectFolder,
  onRemoveItem,
  onMoveItem,
  onClearFinished,
  onClearAll,
  onStartBatch,
  onStopBatch,
  onRetryFailed,
  onMergeVideos,
  onOpenProject,
  settingsSummary,
}: MultiVideoModalProps) {
  const addFilesInputRef = useRef<HTMLInputElement | null>(null);
  const addFolderInputRef = useRef<HTMLInputElement | null>(null);
  const [dropActive, setDropActive] = useState(false);

  const stats = useMemo(() => {
    const done = items.filter((item) => item.status === 'done').length;
    const failed = items.filter((item) => item.status === 'failed').length;
    const pending = items.filter((item) => item.status === 'queued').length;
    const totalBytes = items.reduce((sum, item) => sum + item.size, 0);
    return { done, failed, pending, totalBytes };
  }, [items]);

  if (!open) return null;

  const busy = batchRunning || mergeBusy || pickerBusy;
  const clampedStepPct = Math.max(0, Math.min(100, Math.round(activeStepProgress || 0)));
  const completedRatio = items.length ? Math.round(((stats.done + stats.failed) / items.length) * 100) : 0;

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
      onClick={() => { if (!busy) onClose(); }}
    >
      <div
        className={`flex max-h-[88vh] w-full max-w-3xl flex-col overflow-hidden rounded-2xl border bg-slate-950 shadow-2xl transition ${
          dropActive ? 'border-sky-400 ring-2 ring-sky-500/40' : 'border-white/10'
        }`}
        onClick={(event) => event.stopPropagation()}
        onDragOver={(event) => {
          event.preventDefault();
          if (!busy) setDropActive(true);
        }}
        onDragLeave={(event) => {
          if (event.currentTarget === event.target) setDropActive(false);
        }}
        onDrop={(event) => {
          event.preventDefault();
          event.stopPropagation();
          setDropActive(false);
          if (busy) return;
          void extractDroppedVideos(event.dataTransfer).then(({ files, folderName }) => {
            if (files.length) onAddFiles(files, folderName);
          });
        }}
      >
        {/* Header */}
        <div className="flex items-start justify-between gap-4 border-b border-white/10 px-5 py-4">
          <div className="flex items-start gap-3">
            <div className="mt-0.5 flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/10 text-sky-300">
              <Layers size={18} />
            </div>
            <div>
              <h2 className="text-base font-semibold text-slate-100">Multi-Video Dub</h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Drop multiple videos or a whole folder, or select them below. Files are sorted in natural part order
                (<span className="font-mono text-slate-300">part1 → part2 → part10</span>).
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={busy}
            className="rounded-lg p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-slate-100 disabled:opacity-30"
            title={busy ? 'Wait for the current run to finish or stop it first' : 'Close'}
          >
            <X size={16} />
          </button>
        </div>

        {/* Mode Tabs */}
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-white/10 bg-slate-900/50 px-5 py-2.5">
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => onModeChange('batch')}
              className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                mode === 'batch'
                  ? 'border-sky-500/50 bg-sky-500/15 text-sky-100'
                  : 'border-white/10 bg-slate-900 text-slate-400 hover:text-slate-200'
              } disabled:opacity-50`}
            >
              <Layers size={13} />
              Batch Queue (1 file per video)
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => onModeChange('merge')}
              className={`inline-flex items-center gap-2 rounded-lg border px-3 py-1.5 text-xs font-medium transition ${
                mode === 'merge'
                  ? 'border-violet-500/50 bg-violet-500/15 text-violet-100'
                  : 'border-white/10 bg-slate-900 text-slate-400 hover:text-slate-200'
              } disabled:opacity-50`}
            >
              <Combine size={13} />
              Merge into 1 Project
            </button>
          </div>

          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                if (onNativeAddFiles) onNativeAddFiles();
                else addFilesInputRef.current?.click();
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-slate-800 px-2.5 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-40"
            >
              {pickerBusy ? <Loader2 size={13} className="animate-spin" /> : <Plus size={13} />}
              Add Videos
            </button>
            <button
              type="button"
              disabled={busy}
              onClick={() => {
                if (onNativeSelectFolder) onNativeSelectFolder();
                else addFolderInputRef.current?.click();
              }}
              className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/35 bg-sky-500/10 px-2.5 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
            >
              {pickerBusy ? <Loader2 size={13} className="animate-spin" /> : <FolderOpen size={13} />}
              Select Folder
            </button>
            <input
              ref={addFilesInputRef}
              type="file"
              accept="video/*"
              multiple
              className="hidden"
              onChange={(event) => {
                const picked = Array.from(event.target.files ?? []);
                if (picked.length) onAddFiles(naturalSortVideos(picked), null);
                event.currentTarget.value = '';
              }}
            />
            <input
              ref={addFolderInputRef}
              type="file"
              accept="video/*"
              multiple
              // @ts-expect-error webkitdirectory is standard in Chromium/WebView2
              webkitdirectory=""
              directory=""
              className="hidden"
              onChange={(event) => {
                const picked = Array.from(event.target.files ?? []);
                const firstRel = picked[0] ? fileRelativePath(picked[0]) : '';
                const folder = firstRel.includes('/') ? firstRel.split('/')[0] : null;
                if (picked.length) onAddFiles(naturalSortVideos(picked), folder);
                event.currentTarget.value = '';
              }}
            />
          </div>
        </div>

        {/* Mode-specific options */}
        <div className="border-b border-white/10 bg-slate-900/30 px-5 py-3">
          {mode === 'batch' ? (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center gap-x-5 gap-y-2 text-xs text-slate-300">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={autoExport}
                    disabled={busy}
                    onChange={(event) => onAutoExportChange(event.target.checked)}
                    className="h-3.5 w-3.5 accent-emerald-500"
                  />
                  <span>Auto-export each video (<span className="font-mono text-slate-400">&lt;name&gt;_dubbed.mp4</span>)</span>
                </label>
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={autoSeparate}
                    disabled={busy}
                    onChange={(event) => onAutoSeparateChange(event.target.checked)}
                    className="h-3.5 w-3.5 accent-violet-500"
                  />
                  <span>Separate vocals &amp; SFX before transcribing</span>
                </label>
              </div>
              {autoExport && (
                <div className="flex flex-wrap items-center gap-2">
                  <input
                    type="text"
                    value={pickedOutputFolder ? `Folder selected: ${pickedOutputFolder.name}` : outputFolder}
                    readOnly={Boolean(pickedOutputFolder)}
                    disabled={busy}
                    onChange={(event) => onOutputFolderChange(event.target.value)}
                    placeholder="Output folder path (leave blank for Videos/DubVibe/<video name>)"
                    className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-3 py-1.5 font-mono text-xs text-slate-200 disabled:opacity-50"
                  />
                  {folderPickerSupported && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={onPickOutputFolder}
                      className="inline-flex shrink-0 items-center gap-1.5 rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-40"
                    >
                      <FolderOpen size={13} />
                      {pickedOutputFolder ? 'Change Folder' : 'Pick Folder'}
                    </button>
                  )}
                  {pickedOutputFolder && (
                    <button
                      type="button"
                      disabled={busy}
                      onClick={onClearPickedOutputFolder}
                      className="rounded-lg border border-white/10 bg-slate-900 px-2 py-1.5 text-xs text-slate-400 hover:text-slate-200"
                    >
                      Reset
                    </button>
                  )}
                </div>
              )}
              <p className="text-[11px] text-slate-500">
                Active studio settings: <span className="text-slate-300">{settingsSummary}</span>
              </p>
            </div>
          ) : (
            <div className="space-y-2.5">
              <div className="flex flex-wrap items-center gap-2">
                <label className="text-xs font-medium text-slate-300">Combined project name:</label>
                <input
                  type="text"
                  value={mergeProjectName}
                  disabled={busy}
                  onChange={(event) => onMergeProjectNameChange(event.target.value)}
                  placeholder="e.g. Episode 01 Full"
                  className="min-w-0 flex-1 rounded-lg border border-white/10 bg-slate-950 px-3 py-1.5 text-xs text-slate-200 disabled:opacity-50"
                />
              </div>
              <div className="flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
                <label className="flex cursor-pointer items-center gap-2">
                  <input
                    type="checkbox"
                    checked={autoDubAfterMerge}
                    disabled={busy}
                    onChange={(event) => onAutoDubAfterMergeChange(event.target.checked)}
                    className="h-3.5 w-3.5 accent-violet-500"
                  />
                  <span>Auto-start dubbing immediately after merging</span>
                </label>
                <span className="text-[11px] text-slate-500">
                  Original part boundaries are preserved in Video Parts (fast stream-copy when codecs match).
                </span>
              </div>
            </div>
          )}
        </div>

        {/* Live merge progress */}
        {mode === 'merge' && mergeBusy && (
          <div className="border-b border-violet-500/25 bg-violet-500/10 px-5 py-3">
            <div className="mb-1.5 flex items-center justify-between text-xs">
              <span className="inline-flex items-center gap-2 font-medium text-violet-100">
                <Loader2 size={13} className="animate-spin text-violet-300" />
                {activeStepDetail || `Merging ${items.length} videos into 1 timeline…`}
              </span>
              <span className="font-mono text-violet-200">{Math.max(5, clampedStepPct)}%</span>
            </div>
            <div className="h-2 overflow-hidden rounded-full bg-slate-900">
              <div
                className="h-full rounded-full bg-gradient-to-r from-violet-500 to-sky-400 transition-all duration-300"
                style={{ width: `${Math.max(5, clampedStepPct)}%` }}
              />
            </div>
          </div>
        )}

        {/* Overall batch progress */}
        {mode === 'batch' && (batchRunning || stats.done > 0 || stats.failed > 0) && items.length > 0 && (
          <div className="border-b border-white/10 bg-slate-900/60 px-5 py-2.5">
            <div className="mb-1 flex items-center justify-between text-xs">
              <span className="font-medium text-slate-200">
                {batchRunning
                  ? stopRequested
                    ? 'Stopping after current video finishes…'
                    : `Processing ${Math.min(stats.done + stats.failed + 1, items.length)} of ${items.length} videos…`
                  : `Batch finished: ${stats.done} done${stats.failed ? `, ${stats.failed} failed` : ''}`}
              </span>
              <span className="font-mono text-slate-400">
                {stats.done}/{items.length} ({completedRatio}%)
              </span>
            </div>
            <div className="h-1.5 overflow-hidden rounded-full bg-slate-800">
              <div
                className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-400 transition-all"
                style={{ width: `${completedRatio}%` }}
              />
            </div>
          </div>
        )}

        {/* Video Queue List */}
        <div className="flex-1 overflow-y-auto px-5 py-3">
          {items.length === 0 ? (
            <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-white/15 bg-slate-900/40 px-6 py-12 text-center">
              <Film size={28} className="mb-2 text-slate-500" />
              <p className="text-sm font-medium text-slate-200">Drop multiple videos or a folder here</p>
              <p className="mt-1 text-xs text-slate-500">
                Supports MP4, MOV, MKV, WebM, AVI, and M4V. Or use <span className="text-slate-300">Select Folder</span> /{' '}
                <span className="text-slate-300">Add Videos</span> above.
              </p>
            </div>
          ) : (
            <div className="space-y-1.5">
              {items.map((item, idx) => {
                const badge = STATUS_BADGES[item.status];
                const isActive = ['uploading', 'separating', 'transcribing', 'translating', 'dubbing', 'exporting'].includes(item.status);
                return (
                  <div
                    key={item.id}
                    className={`rounded-xl border px-3 py-2 transition ${
                      isActive
                        ? 'border-sky-500/50 bg-sky-500/10'
                        : item.status === 'done'
                          ? 'border-emerald-500/25 bg-emerald-500/5'
                          : item.status === 'failed'
                            ? 'border-rose-500/35 bg-rose-500/5'
                            : 'border-white/10 bg-slate-900/70'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-2.5">
                        <span className="w-6 shrink-0 font-mono text-[11px] text-slate-500">#{idx + 1}</span>
                        <div className="min-w-0">
                          <p className="truncate text-xs font-medium text-slate-100" title={item.relativePath}>
                            {item.name}
                          </p>
                          <p className="truncate text-[10px] text-slate-500">
                            {formatSize(item.size)}
                            {item.relativePath !== item.name ? ` · ${item.relativePath}` : ''}
                            {item.exportedFiles?.length ? ` · saved ${item.exportedFiles.join(', ')}` : ''}
                          </p>
                        </div>
                      </div>
                      <div className="flex shrink-0 items-center gap-1.5">
                        <span className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[10px] font-semibold ${badge.cls}`}>
                          {isActive && <Loader2 size={10} className="animate-spin" />}
                          {item.status === 'done' && <CheckCircle2 size={10} />}
                          {item.status === 'failed' && <AlertCircle size={10} />}
                          {badge.label}
                        </span>
                        {item.projectId && !busy && (
                          <button
                            type="button"
                            onClick={() => onOpenProject(item.projectId!)}
                            className="inline-flex items-center gap-1 rounded border border-sky-500/30 bg-sky-500/10 px-1.5 py-0.5 text-[10px] font-medium text-sky-200 hover:bg-sky-500/20"
                            title="Open this project in the Timeline Editor"
                          >
                            <ExternalLink size={10} />
                            Open
                          </button>
                        )}
                        <button
                          type="button"
                          disabled={busy || idx === 0}
                          onClick={() => onMoveItem(item.id, -1)}
                          className="rounded border border-white/10 p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100 disabled:opacity-25"
                          title="Move up"
                        >
                          <ArrowUp size={11} />
                        </button>
                        <button
                          type="button"
                          disabled={busy || idx === items.length - 1}
                          onClick={() => onMoveItem(item.id, 1)}
                          className="rounded border border-white/10 p-1 text-slate-400 hover:bg-white/10 hover:text-slate-100 disabled:opacity-25"
                          title="Move down"
                        >
                          <ArrowDown size={11} />
                        </button>
                        <button
                          type="button"
                          disabled={busy}
                          onClick={() => onRemoveItem(item.id)}
                          className="rounded border border-rose-500/25 p-1 text-rose-300 hover:bg-rose-500/15 disabled:opacity-25"
                          title="Remove from queue"
                        >
                          <Trash2 size={11} />
                        </button>
                      </div>
                    </div>
                    {isActive && (
                      <div className="mt-2">
                        <div className="h-1.5 overflow-hidden rounded-full bg-slate-900">
                          <div
                            className="h-full rounded-full bg-gradient-to-r from-sky-500 to-emerald-400 transition-all duration-300"
                            style={{ width: `${Math.max(6, item.progress ?? clampedStepPct)}%` }}
                          />
                        </div>
                        <div className="mt-1 flex items-center justify-between text-[10px] text-sky-200/80">
                          <span className="truncate pr-2">{item.progressDetail || activeStepDetail || badge.label}</span>
                          <span className="shrink-0 font-mono">{Math.max(0, Math.min(100, Math.round(item.progress ?? clampedStepPct)))}%</span>
                        </div>
                      </div>
                    )}
                    {item.error && (
                      <p className="mt-1.5 rounded bg-rose-950/60 px-2 py-1 text-[11px] text-rose-200">
                        {item.error}
                      </p>
                    )}
                  </div>
                );
              })}
            </div>
          )}
        </div>

        {/* Footer Actions */}
        <div className="flex flex-wrap items-center justify-between gap-2 border-t border-white/10 bg-slate-900/60 px-5 py-3">
          <div className="flex items-center gap-2 text-xs text-slate-400">
            <span>
              {items.length} {items.length === 1 ? 'video' : 'videos'} · {formatSize(stats.totalBytes)}
            </span>
            {stats.done > 0 && !busy && (
              <button
                type="button"
                onClick={onClearFinished}
                className="rounded border border-white/10 px-2 py-1 text-[11px] text-slate-300 hover:bg-white/10"
              >
                Clear done
              </button>
            )}
            {items.length > 0 && !busy && (
              <button
                type="button"
                onClick={onClearAll}
                className="rounded border border-rose-500/30 px-2 py-1 text-[11px] text-rose-300 hover:bg-rose-500/15"
              >
                Clear all
              </button>
            )}
          </div>

          <div className="flex items-center gap-2">
            {mode === 'batch' ? (
              <>
                {stats.failed > 0 && !batchRunning && (
                  <button
                    type="button"
                    onClick={onRetryFailed}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/40 bg-amber-500/15 px-3 py-2 text-xs font-medium text-amber-200 transition hover:bg-amber-500/25"
                  >
                    <RotateCcw size={13} />
                    Retry {stats.failed} failed
                  </button>
                )}
                {batchRunning ? (
                  <button
                    type="button"
                    disabled={stopRequested}
                    onClick={onStopBatch}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/15 px-4 py-2 text-xs font-semibold text-rose-200 transition hover:bg-rose-500/25 disabled:opacity-50"
                  >
                    <Square size={12} />
                    {stopRequested ? 'Stopping after current…' : 'Stop after current'}
                  </button>
                ) : (
                  <button
                    type="button"
                    disabled={stats.pending === 0}
                    onClick={onStartBatch}
                    className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-emerald-500 px-4 py-2 text-xs font-semibold text-slate-950 shadow transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
                  >
                    <Play size={13} />
                    Start Batch Dub ({stats.pending})
                  </button>
                )}
              </>
            ) : (
              <button
                type="button"
                disabled={busy || items.length < 2}
                onClick={onMergeVideos}
                className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-violet-500 to-sky-500 px-4 py-2 text-xs font-semibold text-white shadow transition hover:brightness-110 disabled:cursor-not-allowed disabled:opacity-40"
              >
                {mergeBusy ? <Loader2 size={13} className="animate-spin" /> : <Combine size={13} />}
                {mergeBusy ? 'Merging videos…' : `Merge ${items.length} Videos into 1 Project`}
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
