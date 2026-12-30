import { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  CheckCircle2,
  Clipboard,
  ExternalLink,
  Loader2,
  MessageSquare,
  X,
} from 'lucide-react';
import type { TimelineSegment } from '../types';
import {
  applyWebGeminiReply,
  buildWebGeminiPrompt,
  parseWebGeminiReply,
  type WebGeminiSegment,
} from '../lib/webGemini';

export interface WebGeminiApplyRow {
  segmentId: string;
  translation: string;
  leakWarning: boolean;
}

interface WebGeminiAssistDialogProps {
  segments: TimelineSegment[];
  targetLanguage: string;
  appName?: string;
  onClose: () => void;
  onApply: (rows: WebGeminiApplyRow[], warningsCount: number) => Promise<void> | void;
}

const writeClipboard = async (text: string) => {
  if (navigator.clipboard?.writeText) {
    await navigator.clipboard.writeText(text);
    return;
  }
  const helper = document.createElement('textarea');
  helper.value = text;
  helper.setAttribute('readonly', 'true');
  helper.style.position = 'fixed';
  helper.style.opacity = '0';
  document.body.appendChild(helper);
  helper.select();
  const copied = document.execCommand('copy');
  document.body.removeChild(helper);
  if (!copied) throw new Error('Clipboard is not available.');
};

export function WebGeminiAssistDialog({
  segments,
  targetLanguage,
  appName = 'DubVibe Studio',
  onClose,
  onApply,
}: WebGeminiAssistDialogProps) {
  const [promptCopied, setPromptCopied] = useState(false);
  const [replyText, setReplyText] = useState('');
  const [stepOneStatus, setStepOneStatus] = useState('Ready — copy the prompt, then paste Gemini’s answer below.');
  const [stepTwoStatus, setStepTwoStatus] = useState('');
  const [applying, setApplying] = useState(false);
  const [applyError, setApplyError] = useState('');

  const prompt = useMemo(
    () => buildWebGeminiPrompt(segments as unknown as WebGeminiSegment[], targetLanguage),
    [segments, targetLanguage],
  );

  const validation = useMemo(() => {
    if (!replyText.trim()) {
      return { valid: false, lines: null as string[] | null, message: 'Paste Gemini’s reply to validate it.' };
    }
    try {
      const lines = parseWebGeminiReply(replyText, segments.length);
      return {
        valid: true,
        lines,
        message: `Matched ${lines.length} / ${segments.length} lines — ready to apply.`,
      };
    } catch (error) {
      return {
        valid: false,
        lines: null as string[] | null,
        message: error instanceof Error ? error.message : 'Could not parse the pasted reply.',
      };
    }
  }, [replyText, segments.length]);

  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.key === 'Escape' && !applying) onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [applying, onClose]);

  const handleCopyPrompt = async () => {
    try {
      await writeClipboard(prompt);
      setPromptCopied(true);
      setStepOneStatus('Prompt copied to clipboard...');
    } catch (error) {
      setStepOneStatus(error instanceof Error ? `Copy failed: ${error.message}` : 'Copy failed — select the prompt text and copy it manually.');
    }
  };

  const handleCopyAndOpen = async () => {
    try {
      await writeClipboard(prompt);
      setPromptCopied(true);
      setStepOneStatus('Prompt copied to clipboard... Opening Gemini Web.');
      window.open('https://gemini.google.com/app', '_blank', 'noopener,noreferrer');
    } catch (error) {
      setStepOneStatus(error instanceof Error ? `Copy failed: ${error.message}` : 'Copy failed — select the prompt text and copy it manually.');
    }
  };

  const handlePasteFromClipboard = async () => {
    setApplyError('');
    try {
      if (!navigator.clipboard?.readText) throw new Error('Clipboard read is not available.');
      const pasted = await navigator.clipboard.readText();
      if (!pasted.trim()) {
        setStepTwoStatus('Clipboard is empty — copy Gemini’s reply first.');
        return;
      }
      setReplyText(pasted);
      setStepTwoStatus('Reply pasted from clipboard.');
    } catch (error) {
      setStepTwoStatus(error instanceof Error ? `Paste failed: ${error.message} — paste with Ctrl+V in the box below.` : 'Paste failed — use Ctrl+V in the box below.');
    }
  };

  const handleApply = async () => {
    setApplyError('');
    if (!validation.valid) {
      setApplyError(validation.message);
      return;
    }
    let result;
    try {
      result = applyWebGeminiReply(segments as unknown as WebGeminiSegment[], replyText, targetLanguage);
    } catch (error) {
      setApplyError(error instanceof Error ? `Could not apply the reply: ${error.message}` : 'Could not apply the reply.');
      return;
    }
    const rows: WebGeminiApplyRow[] = result.segments.map((segment, index) => ({
      segmentId: segments[index].id,
      translation: String(segment.translated_text ?? ''),
      leakWarning: Boolean(segment.leak_warning),
    }));
    setApplying(true);
    try {
      await onApply(rows, result.warningsCount);
    } catch (error) {
      setApplyError(error instanceof Error ? `Could not apply the reply: ${error.message}` : 'Could not apply the reply. Please try again.');
    } finally {
      setApplying(false);
    }
  };

  const errorMessage = applyError || (!validation.valid && replyText.trim() ? validation.message : '');

  return (
    <div
      className="fixed inset-0 z-50 flex items-center justify-center bg-black/70 p-4 backdrop-blur-sm"
      onClick={() => { if (!applying) onClose(); }}
    >
      <div
        role="dialog"
        aria-modal="true"
        aria-labelledby="web-gemini-assist-title"
        className="flex h-[min(640px,92vh)] w-full max-w-[820px] flex-col overflow-hidden rounded-2xl border border-white/10 bg-slate-950 shadow-2xl"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="flex shrink-0 items-start justify-between gap-4 border-b border-white/10 bg-slate-900/70 px-5 py-4">
          <div className="flex items-center gap-3">
            <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl border border-sky-500/30 bg-sky-500/15 text-sky-300">
              <MessageSquare size={18} />
            </span>
            <div>
              <h2 id="web-gemini-assist-title" className="text-base font-semibold text-white">
                Web Gemini Chat Assist — {appName}
              </h2>
              <p className="mt-0.5 text-xs text-slate-400">
                Free manual copy/paste translation through gemini.google.com — no API key, no network from the app.
              </p>
            </div>
          </div>
          <button
            type="button"
            onClick={onClose}
            disabled={applying}
            className="rounded-lg p-1 text-slate-500 transition hover:bg-white/5 hover:text-slate-200 disabled:opacity-40"
            aria-label="Close"
          >
            <X size={16} />
          </button>
        </div>

        <div className="min-h-0 flex-1 space-y-3 overflow-y-auto px-5 py-4">
          <section className="rounded-xl border border-white/10 bg-slate-900/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="text-[10px] uppercase tracking-[0.18em] text-slate-500">Step 1</p>
                <h3 className="text-sm font-semibold text-slate-100">Copy Prompt</h3>
              </div>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => void handleCopyPrompt()}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-white/10 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 transition hover:bg-slate-700 disabled:opacity-40"
                  disabled={applying}
                >
                  <Clipboard size={13} /> Copy Prompt
                </button>
                <button
                  type="button"
                  onClick={() => void handleCopyAndOpen()}
                  disabled={applying}
                  className="inline-flex items-center gap-1.5 rounded-lg bg-gradient-to-r from-sky-500 to-violet-500 px-3 py-1.5 text-xs font-semibold text-white shadow-glow transition disabled:opacity-40"
                >
                  <ExternalLink size={13} /> Copy &amp; Open Gemini Web
                </button>
              </div>
            </div>
            <textarea
              readOnly
              value={prompt}
              rows={7}
              aria-label="Web Gemini translation prompt"
              className="mt-2.5 w-full resize-none rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-[11px] leading-4 text-slate-300 focus:outline-none"
            />
            <p className="mt-1.5 flex items-center gap-1.5 text-[11px] text-slate-400">
              {promptCopied && <CheckCircle2 size={12} className="shrink-0 text-emerald-400" />}
              {stepOneStatus}
            </p>
          </section>

          <section className="rounded-xl border border-white/10 bg-slate-900/70 p-3.5">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div>
                <p className="text-[10px] uppercase tracking-[0.18em] text-slate-500">Step 2</p>
                <h3 className="text-sm font-semibold text-slate-100">Paste Gemini’s Reply</h3>
              </div>
              <button
                type="button"
                onClick={() => void handlePasteFromClipboard()}
                disabled={applying}
                className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/30 bg-sky-500/10 px-3 py-1.5 text-xs font-medium text-sky-200 transition hover:bg-sky-500/20 disabled:opacity-40"
              >
                <Clipboard size={13} /> Paste from Clipboard
              </button>
            </div>
            <textarea
              value={replyText}
              onChange={(event) => { setReplyText(event.target.value); setApplyError(''); }}
              rows={7}
              aria-label="Gemini reply"
              placeholder={'Paste Gemini’s reply here — a JSON array like ["សួស្តី", "លាហើយ"] or numbered lines like [1] សួស្តី.'}
              className="mt-2.5 w-full resize-none rounded-lg border border-white/10 bg-slate-950 px-3 py-2 font-mono text-[11px] leading-4 text-slate-100 focus:border-sky-500/60 focus:outline-none"
            />
            <div className="mt-1.5 flex flex-wrap items-center justify-between gap-2 text-[11px]">
              <span className={validation.valid ? 'text-emerald-300' : replyText.trim() ? 'text-rose-300' : 'text-slate-500'}>
                {validation.message}
              </span>
              {stepTwoStatus && <span className="text-slate-400">{stepTwoStatus}</span>}
            </div>
          </section>

          {errorMessage && (
            <div role="alert" className="flex items-start gap-2 rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              <AlertTriangle size={14} className="mt-0.5 shrink-0" />
              <span>{errorMessage}</span>
            </div>
          )}
        </div>

        <div className="flex shrink-0 items-center justify-between gap-3 border-t border-white/10 bg-slate-900/70 px-5 py-3.5">
          <span className="text-[11px] text-slate-500">
            {segments.length} segment{segments.length === 1 ? '' : 's'} · target {targetLanguage} · Khmer replies are checked for Thai/CJK script leaks.
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onClose}
              disabled={applying}
              className="rounded-lg border border-white/10 bg-slate-800 px-4 py-2 text-sm text-slate-300 transition hover:bg-slate-700 disabled:opacity-40"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={() => void handleApply()}
              disabled={!validation.valid || applying}
              className="inline-flex items-center gap-2 rounded-lg bg-gradient-to-r from-sky-500 to-violet-500 px-4 py-2 text-sm font-semibold text-white shadow-glow transition disabled:cursor-not-allowed disabled:opacity-40"
            >
              {applying && <Loader2 size={14} className="animate-spin" />}
              Apply to Dubbing Track
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
