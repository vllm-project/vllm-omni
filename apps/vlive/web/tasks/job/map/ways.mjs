// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`: directional, ordinal, row-scope, colour, and missing-attribute helpers backed by structured ReferenceSpec
// contracts, CSS colour domains, and NFKD Unicode grapheme classification (zero regexes, zero natural-language word lists).
import {
  containsTokenSequence,
  detectWritingScripts,
  digitValueOf,
  hasUnicodeDigit,
  inferLanguageFromScripts,
  isWordGrapheme,
  segmentWords,
  wordTokens,
} from '../../../lib/text.mjs';
import { asReferenceSpec } from '../../../models/contracts.mjs';
import { tables } from '../../../models/index.mjs';

const isAsciiAlpha = (c) => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
const isAsciiDigit = (c) => c >= '0' && c <= '9';

export function jobTextOf(job) {
  if (typeof job === 'string') return job;
  if (job && typeof job === 'object') {
    return String(job.written ?? job.typed ?? job.asSaid ?? job.text ?? job.canonicalGoal ?? '');
  }
  return String(job ?? '');
}

export function jobRefsOf(job) {
  if (!job || typeof job !== 'object') return [];
  const raw = job.turnIntent?.references ?? job.references;
  if (Array.isArray(raw)) return raw.map(asReferenceSpec);
  if (job.relation || job.scope || job.ordinal !== undefined || job.excludeLabels || job.anchorLabel || job.anchorId !== undefined) {
    return [asReferenceSpec(job)];
  }
  return [];
}

export function hasUnspacedScript(text) {
  const scripts = detectWritingScripts(text);
  return scripts.has('Han') || scripts.has('Hiragana') || scripts.has('Katakana') || scripts.has('Thai');
}

const LETTER_CACHE = new Map();
export function isLetterGrapheme(g) {
  if (!g) return false;
  if (g.length === 1 && g.charCodeAt(0) < 128) return isAsciiAlpha(g);
  const hit = LETTER_CACHE.get(g);
  if (hit !== undefined) return hit;
  const ok = isWordGrapheme(g) && digitValueOf(g) < 0 && ![...g.normalize('NFKD')].some(isAsciiDigit);
  if (LETTER_CACHE.size < 4096) LETTER_CACHE.set(g, ok);
  return ok;
}

export function countLetters(text) {
  let n = 0;
  for (const ch of String(text ?? '')) if (isLetterGrapheme(ch)) n += 1;
  return n;
}

export function lowerWordList(text) {
  const s = String(text ?? '');
  if (!hasUnspacedScript(s)) return wordTokens(s).map((w) => w.toLowerCase());
  const lang = inferLanguageFromScripts(s, 'und');
  return [...new Set([...wordTokens(s), ...segmentWords(s, lang)].map((w) => w.toLowerCase()))];
}

export const hasAnyToken = (tokens, set) => tokens.some((t) => set.has(t));
export const hasAnyPrefix = (tokens, prefixes) => tokens.some((t) => prefixes.some((p) => t.startsWith(p)));
export const hasAnySubstr = (text, list) => list.some((sub) => text.includes(sub));

const REF_TO_WAY = Object.freeze({
  above: 'up',
  up: 'up',
  top: 'up',
  below: 'down',
  down: 'down',
  bottom: 'down',
  left: 'left',
  left_of: 'left',
  right: 'right',
  right_of: 'right',
});
const WAY_ORDER = ['up', 'down', 'left', 'right'];

export function waysIn(job) {
  const refWays = new Set(jobRefsOf(job).map((r) => REF_TO_WAY[r.relation]).filter(Boolean));
  if (job && typeof job === 'object' && Array.isArray(job.ways)) {
    for (const w of job.ways) if (WAY_ORDER.includes(w)) refWays.add(w);
  }
  return WAY_ORDER.filter((way) => refWays.has(way));
}

export function goesFurther(job) {
  if (job && typeof job === 'object' && job.goesFurther === true) return true;
  return jobRefsOf(job).some((r) => r.ordinal !== null && Math.abs(r.ordinal) >= 2 && Math.abs(r.ordinal) <= 3);
}

const hasFromRight = (job) =>
  Boolean(job && typeof job === 'object' && job.fromRight === true) ||
  jobRefsOf(job).some((r) => r.relation === 'from_right');

export function goesFromBottom(job) {
  return (
    Boolean(job && typeof job === 'object' && job.fromBottom === true) ||
    jobRefsOf(job).some((r) => r.relation === 'from_bottom')
  );
}

export function goesFromEnd(job) {
  return (
    Boolean(job && typeof job === 'object' && job.fromEnd === true) ||
    jobRefsOf(job).some((r) => r.relation === 'from_end' || (r.ordinal !== null && r.ordinal < 0))
  );
}

const CSS_COLOUR_SET = new Set([
  'red', 'blue', 'green', 'yellow', 'orange', 'purple', 'pink', 'brown', 'black', 'white', 'grey', 'gray',
]);
const normalizeCssColour = (c) => (c === 'gray' ? 'grey' : c);

export function colouredIn(job, places) {
  const requested = new Set();
  for (const r of jobRefsOf(job)) {
    const c = normalizeCssColour(String(r.anchorLabel ?? '').trim().toLowerCase());
    if (CSS_COLOUR_SET.has(c)) requested.add(c);
  }
  if (job && typeof job === 'object' && typeof job.colour === 'string') {
    const c = normalizeCssColour(job.colour.trim().toLowerCase());
    if (CSS_COLOUR_SET.has(c)) requested.add(c);
  }
  if (!requested.size) return [];
  const isAchromatic = ({ look }) => look === 'white' || look === 'black';
  return [...requested].flatMap((name) => {
    const some =
      [({ look }) => look === name, (one) => one.hue === name && !isAchromatic(one)]
        .map((fits) => places.filter(fits))
        .find(({ length }) => length) ?? [];
    return some.length <= 2 ? some : [];
  });
}

const MOST = 6;
export function countedBack(job, rows, columns) {
  const back = (names, side, what) => (names.length > 1 ? [tables.countedBack(side, what, names.toReversed().slice(0, MOST))] : []);
  return [
    ...(hasFromRight(job) ? back(columns, 'right', 'columns') : []),
    ...(goesFromBottom(job) || goesFromEnd(job) ? back(rows, 'bottom', 'rows') : []),
  ];
}

const MOST_DOWN = 20;
export function countedDown(job, rows, head) {
  const refs = jobRefsOf(job);
  if (rows.length < 2 || refs.some((r) => r.scope === 'row' && r.ordinal !== null)) return [];
  const caps = refs.map((r) => Math.abs(r.ordinal ?? 0)).filter((n) => n > 0);
  const most = Math.min(MOST_DOWN, Math.max(MOST, ...caps));
  return [tables.countedDown(head, rows.slice(0, most).map(({ name, title }) => ({ name, title: title?.slice(0, 24) })))];
}

export function isAboutRow(job) {
  return Boolean(job && typeof job === 'object' && job.scope === 'row') || jobRefsOf(job).some((r) => r.scope === 'row');
}

export function wantsRow(job) {
  return jobRefsOf(job).some((r) => r.scope === 'row' && (r.relation === 'all' || r.relation === 'others'));
}

export function isAboutLack(job) {
  return jobRefsOf(job).some((r) => r.relation === 'without' || r.relation === 'exclusion' || r.excludeLabels.length > 0);
}

const LEAST_SAID = 3;
const MOST_KINDS = 5;
const MOST_LACKING = 12;
const PART_SEPS = new Set([';', '·', '•', '|', '\n']);

function partsOf(text) {
  const out = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if (PART_SEPS.has(ch)) {
      if (cur.trim()) out.push(cur.trim());
      cur = '';
    } else cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

export function lacking(places) {
  const said = places.filter(({ text }) => text).map((place) => ({ place, parts: partsOf(place.text) }));
  if (said.some(({ place }) => place.text.endsWith('…') || place.text.endsWith('...'))) return '';
  const counts = new Map();
  for (const { parts } of said) {
    for (const part of new Set(parts.slice(1))) {
      if (!hasUnicodeDigit(part)) counts.set(part, (counts.get(part) ?? 0) + 1);
    }
  }
  const kinds = [...counts].filter(([, count]) => count >= LEAST_SAID).map(([part]) => part);
  if (!kinds.length || kinds.length > MOST_KINDS) return '';
  const without = said.filter(({ parts }) => !parts.some((part) => kinds.includes(part)));
  if (without.some(({ place }) => kinds.some((kind) => containsTokenSequence(place.text, kind)))) return '';
  if (!without.length || without.length > MOST_LACKING || without.length > said.length / 2) return '';
  return tables.without(kinds, without.map(({ place }) => place.where));
}
