// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Script-accurate Unicode language routing and phonetic proper-noun matching (zero natural-language word lists, zero regexes).
import { detectWritingScripts, editDistance, inferLanguageFromScripts, isWordGrapheme } from '../../lib/text.mjs';

export { detectWritingScripts, inferLanguageFromScripts };

const isUnicodeLetter = (ch) =>
  Boolean(ch) &&
  (ch.toLowerCase() !== ch.toUpperCase() || (!((ch >= '0' && ch <= '9') || ch === '_') && isWordGrapheme(ch) && detectWritingScripts(ch).size > 0));
const isUnicodeLower = (ch) => Boolean(ch) && ch === ch.toLowerCase() && ch !== ch.toUpperCase();
const isUnicodeUpper = (ch) => Boolean(ch) && ch === ch.toUpperCase() && ch !== ch.toLowerCase();

// Script-accurate Chinese (`Han` without Japanese `Hiragana`/`Katakana` or Korean `Hangul`) vs non-Chinese script detection.
export function isChineseScript(text) {
  const src = String(text ?? '');
  if (inferLanguageFromScripts(src) !== 'zh') return false;
  const scripts = detectWritingScripts(src);
  const hanCount = [...src].filter((ch) => detectWritingScripts(ch).has('Han')).length;
  return scripts.has('Latin') ? hanCount > 1 : hanCount >= 1;
}

// Whether text is written in Chinese (`Han` only, never conflating Japanese `Hiragana`/`Katakana`, Korean `Hangul`, Arabic, Cyrillic, Indic, or Thai with Chinese).
export const isOtherScript = (text) => isChineseScript(text);

function extractLowerWords(text) {
  const [src, out] = [String(text ?? ''), []];
  let cur = '';
  for (const ch of src) {
    if (isUnicodeLetter(ch) || ch === "'" || ch === '’') cur += ch;
    else if (cur) {
      if (isUnicodeLower(cur[0])) out.push(cur);
      cur = '';
    }
  }
  if (cur && isUnicodeLower(cur[0])) out.push(cur);
  return out;
}

export function isSameLanguage(one, other) {
  const [words, others] = [extractLowerWords(one), extractLowerWords(String(other ?? '').toLowerCase())];
  return words.length > 0 && words.filter((word) => others.includes(word)).length >= words.length * 0.75;
}

// The model writes numerals and quoted labels directly during transcription; runtime code never applies English number/date word lists.
export const digits = (text) => String(text ?? '');

const isVowel = (c) => c === 'a' || c === 'e' || c === 'i' || c === 'o' || c === 'u' || c === 'y';
function sound(word) {
  let alpha = '';
  for (const ch of String(word ?? '').toLowerCase()) if (ch >= 'a' && ch <= 'z') alpha += ch;
  let mid = '';
  for (let i = 0; i < alpha.length; i += 1) {
    const [c, n] = [alpha[i], alpha[i + 1] ?? ''];
    if (c === 'p' && n === 'h') { mid += 'f'; i += 1; }
    else if (c === 'c' && (n === 'k' || n === 'h')) { mid += 'k'; i += 1; }
    else if (c === 'q') mid += 'k';
    else if (c === 'c') mid += (n === 'e' || n === 'i' || n === 'y') ? 's' : 'k';
    else if (c === 'g') mid += (n === 'e' || n === 'i' || n === 'y') ? 'j' : 'g';
    else if (c === 'z') mid += 's';
    else mid += c;
  }
  let noH = mid ? mid[0] : '';
  for (let i = 1; i < mid.length; i += 1) if (mid[i] !== 'h') noH += mid[i];
  let out = '';
  for (let i = 0; i < noH.length; i += 1) {
    const c = isVowel(noH[i]) ? 'a' : noH[i];
    if (c !== out.at(-1)) out += c;
  }
  return out;
}

const isNameChar = (ch) => isUnicodeLetter(ch) || ch === "'" || ch === '’' || ch === '-';
function extractNameTokens(src) {
  const [s, out] = [String(src ?? ''), []];
  let [cur, start] = ['', 0];
  for (let i = 0; i < s.length; i += 1) {
    if (isNameChar(s[i])) {
      if (!cur) start = i;
      cur += s[i];
    } else if (cur) {
      out.push({ raw: cur, start });
      cur = '';
    }
  }
  if (cur) out.push({ raw: cur, start });
  return out;
}

function isPrevNameContext(s, idx) {
  let p = idx - 1;
  if (p >= 0 && (s[p] === '"' || s[p] === '“' || s[p] === "'")) p -= 1;
  if (p >= 0 && s[p] === ' ') p -= 1;
  return p >= 0 && ((s[p] >= 'a' && s[p] <= 'z') || s[p] === ',' || s[p] === '"' || s[p] === '“' || s[p] === "'");
}

function stripPossessive(n) {
  const last = n.at(-1);
  const pen = n.at(-2);
  if (n.length > 2 && (pen === "'" || pen === '’') && last === 's') return n.slice(0, -2);
  return last === "'" || last === '’' ? n.slice(0, -1) : n;
}

function namesIn(job) {
  const s = String(job ?? ''), tokens = extractNameTokens(s);
  const found = tokens
    .filter(({ raw, start }) => raw.length >= 2 && isUnicodeUpper(raw[0]) && isUnicodeLower(raw[1]) && (tokens.length === 1 || isPrevNameContext(s, start)))
    .map(({ raw }) => stripPossessive(raw));
  return [...new Set(found)];
}

const wordsOf = (names) => new Set([...(names ?? [])].flatMap((name) => extractNameTokens(String(name ?? '').toLowerCase()).map((t) => t.raw)));

export function missing(job, names) {
  const known = wordsOf(names);
  const sounds = new Set([...known].map(sound));
  return namesIn(job).filter((name) => !known.has(name.toLowerCase()) && !sounds.has(sound(name)));
}

export function alike(job, names) {
  const written = [...(names ?? [])].map((name) => String(name ?? ''));
  const onPage = [...new Set(written.flatMap((name) => extractNameTokens(name).filter(({ raw }) => raw.length >= 2 && isUnicodeUpper(raw[0])).map(({ raw }) => raw)))];
  const known = wordsOf(written);
  return namesIn(job)
    .filter((name) => !known.has(name.toLowerCase()))
    .flatMap((name) => {
      const key = sound(name);
      const same = onPage.filter((other) => sound(other) === key);
      const isNear = (other) => editDistance(sound(other), key) === 1 && (other[0] === name[0] || sound(other)[0] === key[0]);
      const near = same.length ? same : key.length > 3 ? onPage.filter(isNear) : [];
      return near.length && near.length < 3 ? [[name, near]] : [];
    });
}
