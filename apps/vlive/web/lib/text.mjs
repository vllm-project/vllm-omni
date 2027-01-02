// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, language-independent Unicode segmentation (`Intl.Segmenter`), script detection,
// token normalization, typed numeric parsing, edit distance, and CSS colour utilities.
import { compareFieldValues, evaluateFieldComparison, evaluatePlausibleCap, parseStructuredQuantity, plausibleNumbersOf } from './value_semantics.mjs';

export { compareFieldValues, evaluateFieldComparison, evaluatePlausibleCap, parseStructuredQuantity, plausibleNumbersOf };

const [GRAPHEME_SEG, WORD_SEG, SENTENCE_SEG] = [
  new Intl.Segmenter('und', { granularity: 'grapheme' }),
  new Intl.Segmenter('und', { granularity: 'word' }),
  new Intl.Segmenter('und', { granularity: 'sentence' }),
];
const QUOTE_PAIRS = [['"', '"'], ['“', '”'], ['「', '」'], ['『', '』'], ['《', '》'], ['«', '»']];
const SCRIPT_TABLE = [
  ['Latin', [[0x0041, 0x005a], [0x0061, 0x007a], [0x00c0, 0x00d6], [0x00d8, 0x00f6], [0x00f8, 0x024f], [0x1e00, 0x1eff]]],
  ['Greek', [[0x0370, 0x03ff], [0x1f00, 0x1fff]]], ['Cyrillic', [[0x0400, 0x052f]]], ['Hebrew', [[0x0590, 0x05ff]]],
  ['Arabic', [[0x0600, 0x06ff], [0x0750, 0x077f], [0x08a0, 0x08ff], [0xfb50, 0xfdff], [0xfe70, 0xfeff]]],
  ['Devanagari', [[0x0900, 0x097f]]], ['Bengali', [[0x0980, 0x09ff]]], ['Thai', [[0x0e00, 0x0e7f]]], ['Hiragana', [[0x3040, 0x309f]]],
  ['Katakana', [[0x30a0, 0x30ff], [0x31f0, 0x31ff]]], ['Hangul', [[0x1100, 0x11ff], [0x3130, 0x318f], [0xac00, 0xd7af]]],
  ['Han', [[0x3400, 0x4dbf], [0x4e00, 0x9fff], [0xf900, 0xfaff], [0x20000, 0x2ebef]]],
];
const ZERO_DIGIT_BASES = [0x0030, 0x0660, 0x06f0, 0x0966, 0x09e6, 0x0e50, 0xff10];
const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiAlnum = (c) => isAsciiAlpha(c) || isAsciiDigit(c);
const isSpaceChar = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\f' || c === '\v' || c === '\u00a0' || c === '\u3000';
const isCombiningMarkCp = (cp) => (cp >= 0x0300 && cp <= 0x036f) || (cp >= 0x1ab0 && cp <= 0x1aff) || (cp >= 0x1dc0 && cp <= 0x1dff) || (cp >= 0x20d0 && cp <= 0x20ff) || (cp >= 0xfe20 && cp <= 0xfe2f);
const isLatin1SuperscriptOrVulgar = (cp) => cp === 0x00b2 || cp === 0x00b3 || cp === 0x00b9 || (cp >= 0x00bc && cp <= 0x00be);
const isUnicodeUpper = (ch) => Boolean(ch) && ch !== ch.toLowerCase() && ch === ch.toUpperCase();

export function digitValueOf(ch) {
  const cp = ch.codePointAt(0) ?? -1;
  for (const base of ZERO_DIGIT_BASES) if (cp >= base && cp <= base + 9) return cp - base;
  return -1;
}
export const hasUnicodeDigit = (text) => [...String(text ?? '')].some((ch) => digitValueOf(ch) >= 0);
export function isWordGrapheme(grapheme) {
  if (!grapheme || grapheme === '_') return false;
  if (isLatin1SuperscriptOrVulgar(grapheme.codePointAt(0) ?? 0)) return true;
  for (const seg of WORD_SEG.segment(grapheme)) if (seg.isWordLike) return true;
  return false;
}
export const segmentGraphemes = (text) => Array.from(GRAPHEME_SEG.segment(String(text ?? '')), (s) => s.segment);
export function segmentWords(text, locale = 'und') {
  const seg = locale === 'und' ? WORD_SEG : new Intl.Segmenter(locale, { granularity: 'word' });
  return Array.from(seg.segment(String(text ?? ''))).filter((p) => p.isWordLike && p.segment !== '_').map((p) => p.segment);
}
export function segmentSentences(text, locale = 'und') {
  const seg = locale === 'und' ? SENTENCE_SEG : new Intl.Segmenter(locale, { granularity: 'sentence' });
  return Array.from(seg.segment(withoutShortForms(String(text ?? ''))), (p) => p.segment.trim()).filter(Boolean);
}
export function detectWritingScripts(text) {
  const found = new Set();
  for (const ch of String(text ?? '')) {
    const cp = ch.codePointAt(0) ?? 0;
    for (const [name, ranges] of SCRIPT_TABLE) if (ranges.some(([lo, hi]) => cp >= lo && cp <= hi)) { found.add(name); break; }
  }
  return found;
}
export function inferLanguageFromScripts(text, fallback = 'und') {
  const scripts = detectWritingScripts(text);
  if (scripts.has('Hangul')) return 'ko';
  if (scripts.has('Hiragana') || scripts.has('Katakana')) return 'ja';
  if (scripts.has('Han') && !scripts.has('Hiragana') && !scripts.has('Katakana') && !scripts.has('Hangul') && (scripts.size === 1 || !scripts.has('Latin'))) return 'zh';
  for (const [script, code] of [['Arabic', 'ar'], ['Hebrew', 'he'], ['Devanagari', 'hi'], ['Bengali', 'bn'], ['Thai', 'th']]) if (scripts.has(script)) return code;
  if (scripts.has('Greek') && !scripts.has('Latin')) return 'el';
  if (scripts.has('Cyrillic') && !scripts.has('Latin')) return 'ru';
  return scripts.has('Han') && !scripts.has('Hiragana') && !scripts.has('Katakana') && !scripts.has('Hangul') ? 'zh' : fallback;
}
export const hasCjkOrKana = (text) => {
  const s = detectWritingScripts(text);
  return s.has('Han') || s.has('Hiragana') || s.has('Katakana') || s.has('Hangul');
};
export const hasUnspacedScript = (text) => {
  const s = detectWritingScripts(text);
  return s.has('Han') || s.has('Hiragana') || s.has('Katakana') || s.has('Thai');
};
function foldGraphemeDiacritics(grapheme) {
  const scripts = detectWritingScripts(grapheme);
  if (!scripts.has('Latin') && !scripts.has('Greek') && !scripts.has('Cyrillic')) return grapheme.normalize('NFC');
  const nfd = grapheme.normalize('NFD');
  let out = '';
  for (const ch of nfd) if (!isCombiningMarkCp(ch.codePointAt(0) ?? 0)) out += ch;
  return out;
}
function collectWordRuns(text, { foldMarks = false, lower = true } = {}) {
  const [src, runs] = [lower ? String(text ?? '').toLowerCase() : String(text ?? ''), []];
  let cur = '';
  for (const { segment } of GRAPHEME_SEG.segment(src)) {
    const g = foldMarks ? foldGraphemeDiacritics(segment) : segment;
    if (isWordGrapheme(g)) cur += lower ? g.toLowerCase() : g;
    else if (cur) { runs.push(cur); cur = ''; }
  }
  if (cur) runs.push(cur);
  return runs;
}
export const sanitizeQuotedText = (text) => String(text ?? '').replaceAll('"', "'").replaceAll('\r', ' ').replaceAll('\n', ' ');
export const quoted = (text) => `"${sanitizeQuotedText(text)}"`;
export const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th')}`;
export const joinProse = (items, joiner = 'and') => (items.length < 2 ? (items[0] ?? '') : `${items.slice(0, -1).join(', ')} ${joiner} ${items.at(-1)}`);
export const bare = (words) => collectWordRuns(words, { foldMarks: false, lower: true }).join(' ');
export function unquoted(words) {
  const src = String(words ?? '');
  let [out, i] = ['', 0];
  while (i < src.length) {
    const pair = QUOTE_PAIRS.find(([open]) => src.startsWith(open, i));
    const end = pair ? src.indexOf(pair[1], i + pair[0].length) : -1;
    if (pair && end !== -1) { out += ' '; i = end + pair[1].length; } else { out += src[i]; i += 1; }
  }
  return out;
}

// Structural period disambiguation (decimals like "3.50", single-letter dotted acronyms like "a.m.", and short capitalized abbreviations before capitalized names).
export function withoutShortForms(words) {
  const src = String(words ?? '');
  let [out, i] = ['', 0];
  while (i < src.length) {
    if (isAsciiDigit(src[i]) && src[i + 1] === '.' && isAsciiDigit(src[i + 2] ?? '')) { out += src[i]; i += 2; continue; }
    const prevOk = i === 0 || !isWordGrapheme(src[i - 1]);
    if (prevOk && isAsciiAlpha(src[i]) && src[i + 1] === '.') {
      const mIdx = src[i + 2] === ' ' ? i + 3 : i + 2;
      const [after, after2] = [src[mIdx + 2] ?? '', src[mIdx + 3] ?? ''];
      if (isAsciiAlpha(src[mIdx] ?? '') && src[mIdx + 1] === '.' && (after === ',' || (after === ' ' && !isUnicodeUpper(after2)))) {
        out += `${src[i]}${src[mIdx]}`;
        i = mIdx + 2;
        continue;
      }
    }
    if (prevOk && isUnicodeUpper(src[i])) {
      let j = i + 1;
      while (j < src.length && isWordGrapheme(src[j]) && !hasUnicodeDigit(src[j])) j += 1;
      if (j - i <= 4 && src[j] === '.' && isSpaceChar(src[j + 1] ?? '') && isUnicodeUpper(src[j + 2] ?? '')) {
        out += src.slice(i, j);
        i = j + 1;
        continue;
      }
    }
    out += src[i];
    i += 1;
  }
  return out;
}
export const wordTokens = (text) => collectWordRuns(text, { foldMarks: false, lower: false });
export const normalizeTokens = (text) => collectWordRuns(text, { foldMarks: true, lower: true });
export const plain = (text) => normalizeTokens(text).join(' ');
export const holds = (text, part) => ` ${text} `.includes(` ${part} `);
export function containsTokenSequence(haystack, needle) {
  const [hay, want] = [normalizeTokens(haystack), normalizeTokens(needle)];
  if (!want.length || want.length > hay.length) return false;
  for (let i = 0; i <= hay.length - want.length; i += 1) if (want.every((tok, j) => hay[i + j] === tok)) return true;
  return false;
}

// Language-independent typed numeric parsing & extraction ('.', '．', '٫', localized decimal ',', and 3-digit ','/'٬' grouping).
const isDecimalDotChar = (c) => c === '.' || c === '．' || c === '٫';
export function extractNumbers(text) {
  const [src, nums] = [String(text ?? ''), []];
  let [i, lastListCommaEnd] = [0, -1];
  while (i < src.length) {
    const [ch, d, next1] = [src[i], digitValueOf(src[i]), src[i + 1] ?? ''];
    const isSign = (ch === '-' || ch === '+' || ch === '−') && (digitValueOf(next1) >= 0 || (isDecimalDotChar(next1) && digitValueOf(src[i + 2] ?? '') >= 0));
    const isLeadDot = isDecimalDotChar(ch) && digitValueOf(next1) >= 0 && (i === 0 || digitValueOf(src[i - 1]) < 0);
    if (d < 0 && !isSign && !isLeadDot) { i += 1; continue; }
    const inCommaTuple = i === lastListCommaEnd;
    let [buf, intDigits, firstDigit, seenDot, seenGroup] = ['', 0, -1, false, false];
    if (isSign) { buf += ch === '-' || ch === '−' ? '-' : '+'; i += 1; }
    while (i < src.length) {
      const dv = digitValueOf(src[i]);
      if (dv >= 0) {
        if (firstDigit < 0 && !seenDot) firstDigit = dv;
        if (!seenDot) intDigits += 1;
        buf += String(dv);
        i += 1;
      } else if (!seenDot && isDecimalDotChar(src[i]) && digitValueOf(src[i + 1] ?? '') >= 0) {
        seenDot = true; buf += '.'; i += 1;
      } else if (!seenDot && intDigits > 0 && (src[i] === ',' || src[i] === '٬')) {
        let run = 0;
        while (i + 1 + run < src.length && digitValueOf(src[i + 1 + run]) >= 0) run += 1;
        const canGroup = run === 3 && (seenGroup || (intDigits <= 3 && firstDigit > 0));
        const nextCommaDigit = src[i + 1 + run] === ',' && digitValueOf(src[i + 2 + run] ?? '') >= 0;
        if (canGroup) { seenGroup = true; i += 1; }
        else if (src[i] === ',' && (run === 1 || run === 2) && !inCommaTuple && !nextCommaDigit) { seenDot = true; buf += '.'; i += 1; }
        else { if (src[i] === ',' && run > 0) lastListCommaEnd = i + 1; break; }
      } else break;
    }
    const val = Number(buf);
    if (Number.isFinite(val)) nums.push(val);
  }
  return nums;
}
export function parseFiniteNumber(value) {
  if (typeof value === 'number') return Number.isFinite(value) ? value : null;
  const trimmed = String(value ?? '').trim(), found = trimmed ? extractNumbers(trimmed) : [];
  return found.length === 1 ? found[0] : null;
}
export function numericValuesEqual(actual, expected, epsilon = 1e-9) {
  const target = parseFiniteNumber(expected);
  if (target === null) return false;
  const direct = parseFiniteNumber(actual);
  return direct !== null ? Math.abs(direct - target) <= epsilon : extractNumbers(actual).some((n) => Math.abs(n - target) <= epsilon);
}
export function parseLocalizedNumber(raw, meta = {}) {
  const vals = plausibleNumbersOf(raw, meta);
  return vals.length === 1 ? vals[0] : null;
}

const TERMINAL_SENTENCE_PUNCT = new Set(['.', '!', '?', '…', '。', '！', '？', '؟', '।', '॥']);
const TRAILING_CLOSERS = new Set(['"', "'", '”', '’', '」', '』', '》', '»', ')', ']']);

export function endsWithTerminalPunct(text) {
  const cleaned = withoutShortForms(String(text ?? '')).trim();
  let idx = cleaned.length - 1;
  while (idx >= 0 && TRAILING_CLOSERS.has(cleaned[idx])) idx -= 1;
  return idx >= 0 && TERMINAL_SENTENCE_PUNCT.has(cleaned[idx]);
}

export function goesOn(first, all, intent = null) {
  if (!all || bare(all) === bare(first)) return false;
  if (intent && typeof intent === 'object') {
    if (intent.action === 'stop' || intent.turn_act === 'stop' || intent.turn_act === 'confirm_no' || intent.urgent === true || intent.continuation === false) return false;
    if (intent.continuation === true || intent.action === 'continue' || intent.action === 'polite_ack' || intent.turn_act === 'aside') return true;
  }
  if (endsWithTerminalPunct(first)) return false;
  const [firstCount, allCount] = [Math.max(1, segmentSentences(first).length), segmentSentences(all).length];
  return allCount > 0 && allCount <= firstCount;
}

const splitAlnum = (text) => collectWordRuns(text, { foldMarks: false, lower: true });
const hasNonLatinScript = (word) => [...detectWritingScripts(word)].some((s) => s !== 'Latin');
const telling = (word) => word.length > 2 || hasUnicodeDigit(word) || hasNonLatinScript(word);
function stripFileExtension(name) {
  const str = String(name ?? ''), dot = str.lastIndexOf('.');
  return dot > 0 && dot < str.length - 1 && [...str.slice(dot + 1)].every((c) => isAsciiAlnum(c) || c === '_') ? str.slice(0, dot) : str;
}
const namePairs = (text) => { const words = splitAlnum(text); return [...words, ...words.slice(1).map((w, i) => words[i] + w)].filter(telling); };
const fitsName = (word, name) => splitAlnum(stripFileExtension(name)).filter(telling).some((p) => p.startsWith(word) || p.endsWith(word) || word.startsWith(p) || (hasNonLatinScript(p) && word.includes(p)));
export const names = (text, name) => namePairs(text).some((word) => fitsName(word, name));
export const tellsApart = (text, one, other) => namePairs(text).some((word) => fitsName(word, one) && !fitsName(word, other));
export function without(heard, notMeant) {
  const [all, taken] = [heard, notMeant].map((text) => ` ${splitAlnum(text).join(' ')} `);
  return taken.trim() ? all.replace(taken, ' ') : all;
}
export function oneEditAlike(one, other) {
  const [short, long] = [one.toLowerCase(), other.toLowerCase()].sort((a, b) => a.length - b.length);
  let from = 0;
  while (from < short.length && short[from] === long[from]) from += 1;
  const rest = long.slice(from + 1);
  return rest === short.slice(from) || rest === short.slice(from + 1);
}
export function editDistance(one, other) {
  const [a, b] = [[...one], [...other]];
  let row = Array.from({ length: b.length + 1 }, (_, index) => index);
  for (let i = 0; i < a.length; i += 1) {
    const next = [i + 1];
    for (let j = 0; j < b.length; j += 1) next.push(Math.min(row[j + 1] + 1, next[j] + 1, row[j] + (a[i] === b[j] ? 0 : 1)));
    row = next;
  }
  return row.at(-1);
}

// W3C CSS named RGB channels and HSL hue bins.
const PLAIN_COLOURS = {
  '0,0,0': 'black', '255,255,255': 'white', '0,255,0': 'lime', '128,128,0': 'olive', '0,255,255': 'cyan', '255,0,255': 'magenta', '0,0,128': 'navy',
  '0,128,128': 'teal', '128,0,0': 'maroon', '192,192,192': 'silver', '255,0,0': 'red', '0,0,255': 'blue', '255,255,0': 'yellow', '0,128,0': 'green',
  '128,0,128': 'purple', '255,165,0': 'orange', '255,192,203': 'pink', '165,42,42': 'brown', '128,128,128': 'grey',
};
const HUES = [[15, 'red'], [40, 'orange'], [70, 'yellow'], [165, 'green'], [195, 'cyan'], [255, 'blue'], [290, 'purple'], [345, 'pink'], [360, 'red']];
function parseCssRgbChannels(css) {
  const s = String(css ?? '').trim(), prefix = s.startsWith('rgba(') ? 'rgba(' : s.startsWith('rgb(') ? 'rgb(' : '';
  if (!prefix) return null;
  const close = s.indexOf(')', prefix.length);
  const body = (close === -1 ? s.slice(prefix.length) : s.slice(prefix.length, close)).split(',').slice(0, 3).map((p) => p.trim());
  return body.length === 3 && body.every((raw) => raw && [...raw].every(isAsciiDigit)) ? body.map(Number) : null;
}
export function colourOf(css) {
  const parts = parseCssRgbChannels(css);
  if (!parts) return { name: css, hue: css };
  const [r, g, b] = parts.map((part) => part / 255);
  const [most, least] = [Math.max(r, g, b), Math.min(r, g, b)];
  const [range, light] = [most - least, (most + least) / 2];
  const strength = range === 0 ? 0 : range / (1 - Math.abs(2 * light - 1));
  const turn = most === r ? (g - b) / range : most === g ? 2 + (b - r) / range : 4 + (r - g) / range;
  const angle = range === 0 ? 0 : (60 * turn + 360) % 360;
  const hue = strength < 0.12 ? 'grey' : HUES.find(([end]) => angle < end)[1];
  const tone = light < 0.35 ? 'dark ' : light > 0.7 ? 'light ' : '';
  return { name: PLAIN_COLOURS[parts] ?? tone + hue, hue };
}
