/**
 * Pure helpers for the free "Web Gemini Chat (Copy/Paste)" mode.
 * No API key, no network: the user pastes Gemini's reply back into the app.
 */

export interface WebGeminiSegment {
  id?: string;
  text?: string;
  source_text?: string;
  translation?: string;
  translated_text?: string;
  gender?: string;
  gender_source?: string;
  leak_warning?: boolean;
}

const ZERO_WIDTH = /[\u200b\u200c\u200d\ufeff]/g;
const SPEAKER_TAG_SUFFIX = /\s*\[speaker:\s*(?:male|female|unknown)\]\s*$/i;
const THAI_RE = /[\u0E00-\u0E7F]/;
const CJK_RE = /[\u3040-\u30FF\u3400-\u4DBF\u4E00-\u9FFF]/;
const FENCE_LINE = /^\s*```[A-Za-z0-9_-]*\s*$/;
const NUMBERED_WEB = /^\s*(?:\[(\d{1,4})\]|(\d{1,4})\s*[.)\]:-])\s*(.+?)\s*$/;

export const segmentGenderHint = (segment: WebGeminiSegment): 'male' | 'female' | 'unknown' => {
  const gender = String(segment.gender ?? '').trim().toLowerCase();
  const source = String(segment.gender_source ?? '').trim().toLowerCase();
  if (source === 'default' || (gender !== 'male' && gender !== 'female')) return 'unknown';
  return gender;
};

const segmentSourceText = (segment: WebGeminiSegment | string): string => {
  if (typeof segment === 'string') return segment;
  return String(segment.source_text ?? segment.text ?? '');
};

const isKhmerTarget = (targetLang: string): boolean => {
  const normal = String(targetLang || 'km').trim().toLowerCase();
  return normal === 'km' || normal === 'khm' || normal === 'khmer' || normal.startsWith('khmer');
};

const languageLabel = (targetLang: string): string => {
  const normal = String(targetLang || 'km').trim();
  if (isKhmerTarget(normal)) return 'Khmer';
  return normal || 'Khmer';
};

export function buildWebGeminiPrompt(
  segments: Array<WebGeminiSegment | string>,
  targetLang = 'km',
): string {
  const list = Array.from(segments ?? []);
  const label = languageLabel(targetLang);
  const numbered = list
    .map((segment, index) => {
      const hint = typeof segment === 'string' ? 'unknown' : segmentGenderHint(segment);
      return `[${index + 1}] ${segmentSourceText(segment)}  [speaker: ${hint}]`;
    })
    .join('\n');
  const genderRules =
    "- Each input line ends with a [speaker: male|female|unknown] tag from voice detection. " +
    "NEVER guess or change the speaker's gender: use the tagged gender for pronouns, " +
    "grammatical gender, titles, and address terms in the translation. If the tag is " +
    "'unknown', do not invent a gender; use neutral wording where possible.\n" +
    '- Do NOT include the [speaker: ...] tags in your translated output.';
  const scriptRules = isKhmerTarget(targetLang)
    ? '- Use Khmer (Cambodian) Unicode letters (U+1780–U+17FF). Write natural spoken Khmer (Cambodian script), 100% pure Khmer output only.\n' +
      '- NEVER use Thai, Chinese, Japanese, or Korean characters.\n' +
      '- Put natural spaces between clauses and phrases (not between every word).\n' +
      '- End statements with the Khmer khan "។" (no space before it).\n' +
      '- Never start a line with "...".\n' +
      '- Keep every line concise for dubbing.'
    : `- Write natural spoken ${label} only.\n- Keep every line concise for dubbing.`;
  return (
    `Translate the subtitle lines below into ${label} for dubbing.\n\n` +
    'Rules:\n' +
    `${scriptRules}\n` +
    `${genderRules}\n` +
    '- Keep the exact same count and order as the input lines: never merge, skip, or reorder lines.\n' +
    `- Reply ONLY with a valid JSON array of ${list.length} translated strings ` +
    `(or numbered [1]..[${list.length}] lines), no extra explanation.\n\n` +
    `Input:\n${numbered}`
  );
}

const findJsonArray = (text: string): string[] | null => {
  for (let start = text.indexOf('['); start >= 0; start = text.indexOf('[', start + 1)) {
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < text.length; i += 1) {
      const char = text[i];
      if (inString) {
        if (escaped) escaped = false;
        else if (char === '\\') escaped = true;
        else if (char === '"') inString = false;
        continue;
      }
      if (char === '"') {
        inString = true;
      } else if (char === '[') {
        depth += 1;
      } else if (char === ']') {
        depth -= 1;
        if (depth === 0) {
          const candidate = text.slice(start, i + 1);
          try {
            const parsed = JSON.parse(candidate);
            if (Array.isArray(parsed) && parsed.every((item) => typeof item === 'string')) {
              return parsed.map((item) => String(item).trim());
            }
          } catch {
            // Not valid JSON; keep looking for another bracketed candidate.
          }
          break;
        }
      }
    }
  }
  return null;
};

export function parseWebGeminiReply(rawText: string, expectedCount: number): string[] {
  const text = String(rawText ?? '').replace(ZERO_WIDTH, '').trim();
  if (!text) throw new Error(`Expected ${expectedCount} translated lines, got 0.`);

  const jsonArray = findJsonArray(text);
  if (jsonArray) {
    if (jsonArray.length !== expectedCount) {
      throw new Error(`Expected ${expectedCount} translated lines, got ${jsonArray.length}.`);
    }
    return jsonArray;
  }

  const bodyLines = text.split(/\r?\n/).filter((line) => !FENCE_LINE.test(line));
  const numbered: string[] = [];
  for (const line of bodyLines) {
    const match = NUMBERED_WEB.exec(line);
    if (match) numbered.push(match[3].trim());
  }
  if (numbered.length > 0) {
    if (numbered.length !== expectedCount) {
      throw new Error(`Expected ${expectedCount} translated lines, got ${numbered.length}.`);
    }
    return numbered;
  }

  const plain = bodyLines.map((line) => line.trim()).filter(Boolean);
  if (plain.length !== expectedCount) {
    throw new Error(`Expected ${expectedCount} translated lines, got ${plain.length}.`);
  }
  return plain;
}

export const stripEchoedSpeakerTag = (value: string): string =>
  String(value ?? '').replace(SPEAKER_TAG_SUFFIX, '').trim();

export const hasForeignScriptLeak = (value: string): boolean =>
  THAI_RE.test(value) || CJK_RE.test(value);

export interface WebGeminiApplyResult<T extends WebGeminiSegment> {
  segments: T[];
  warningsCount: number;
}

export function applyWebGeminiReply<T extends WebGeminiSegment>(
  segments: T[],
  rawText: string,
  targetLang = 'km',
): WebGeminiApplyResult<T> {
  const list = Array.from(segments ?? []);
  const parsed = parseWebGeminiReply(rawText, list.length);
  const khmer = isKhmerTarget(targetLang);
  let warningsCount = 0;
  const updated = list.map((segment, index) => {
    const clean = stripEchoedSpeakerTag(parsed[index]);
    const bad = khmer && hasForeignScriptLeak(clean);
    if (bad) warningsCount += 1;
    return {
      ...segment,
      translated_text: clean,
      leak_warning: bad,
    } as T;
  });
  return { segments: updated, warningsCount };
}
