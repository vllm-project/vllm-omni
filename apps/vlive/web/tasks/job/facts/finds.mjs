// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Structural page facts: counted drawn items, autocomplete/combobox offers, numeric/duration extremes, and Nth word lookup.
// Zero-regex, zero-wordlist implementation using structured contracts, typed numeric parsing, and OutcomeIR/DOM control fields.
import { asOutcomeIR, asReferenceSpec } from '../../../models/contracts.mjs';
import { bare, isWordGrapheme, normalizeTokens, segmentGraphemes, segmentWords } from '../../../lib/text.mjs';
import { tell } from '../../../models/index.mjs';
import { contentOf } from '../words.mjs';

export const TWO_SIZES = 1.5;

const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r';
const isPlainAlphaWord = (s) => Boolean(s) && [...String(s)].every(isAsciiAlpha);

const CURRENCY_SYMBOLS = (() => {
  const set = new Set(['$', '€', '£', '¥', '₹', '₽', '₩', '¢']);
  for (const code of Intl.supportedValuesOf('currency')) {
    try {
      for (const part of new Intl.NumberFormat('en-US', { style: 'currency', currency: code, currencyDisplay: 'narrowSymbol' }).formatToParts(0)) {
        if (part.type === 'currency' && [...part.value].length === 1 && !isAsciiAlpha(part.value)) set.add(part.value);
      }
    } catch {}
  }
  return set;
})();

export const isDrawn = ({ kind = '' }) => {
  const parts = String(kind ?? '').split(' ');
  return parts[0] === 'drawn' || parts.at(-1) === 'corners';
};
export const sizeOf = ({ w, h }) => Math.max(w, h);
export const sizesOf = (drawn) => {
  const sizes = drawn.map(sizeOf);
  const [least, most] = [Math.min(...sizes), Math.max(...sizes)];
  return { middle: Math.sqrt(least * most), ratio: most / least };
};

function extractDoubleQuoted(text) {
  const s = String(text ?? '');
  const out = [];
  for (let i = s.indexOf('"'); i !== -1; ) {
    const end = s.indexOf('"', i + 1);
    if (end === -1) break;
    out.push(s.slice(i + 1, end));
    i = s.indexOf('"', end + 1);
  }
  return out;
}

function matchesDrawnKind(kind = '', what = '') {
  const parts = String(kind).split(' ');
  if (!what || what === 'any' || what === '*') return parts.length > 0;
  if (what === 'shape') return parts.some((t) => t === 'rect' || t === 'circle') || parts.at(-1) === 'corners';
  if (what === 'triangle') return parts[1] === '3' && parts[2] === 'corners';
  return parts.some((t) => t === what);
}

export function counted({ job, things, ref }) {
  const drawn = things.filter(isDrawn);
  const q = job && typeof job === 'object' ? job.countedQuery : null;
  if (drawn.length <= 1 || !q || typeof q !== 'object') return null;
  const { words = '', size = '', colour = '', what = '', sign = '' } = q;
  const { middle, ratio } = sizesOf(drawn);
  if ((size && ratio <= TWO_SIZES) || (colour && !drawn.every((one) => isPlainAlphaWord(one.colour ?? '')))) return null;
  const isKind = (one) => {
    const parts = String(one.kind ?? '').split(' ');
    return sign ? parts.some((t) => t === 'letter' || t === 'digit') && one.name === sign : matchesDrawnKind(one.kind, what);
  };
  const fits = drawn.filter(
    (one) => (!size || (sizeOf(one) > middle) === (size === 'large')) && (!colour || one.colour === colour) && isKind(one),
  );
  const number = String(fits.length);
  const button = things.find(({ n, kind, name }) => n && kind === 'button' && name === number);
  return { text: tell.countedDrawn(drawn.length, fits, words || what || sign, button && ref(button)) };
}

export function wordsOf(job) {
  if (!job || typeof job !== 'object') return null;
  const raw = Array.isArray(job.similarWords)
    ? job.similarWords
    : Array.isArray(job.turnIntent?.similarWords)
      ? job.turnIntent.similarWords
      : job.turnIntent?.goal_kind === 'similar_words' && Array.isArray(job.turnIntent?.requirements)
        ? job.turnIntent.requirements
        : null;
  return raw ? raw.map((w) => String(w).trim()).filter(Boolean) : null;
}

export function listedWords(job, on) {
  const list = wordsOf(job);
  if (!list?.length) return list;
  return [{ text: tell.wordsAndBoxes(list, on.length), differs: list.length !== on.length }];
}

function isEnterStepChanged(step) {
  const toks = normalizeTokens(step?.said ?? '');
  if (toks[0] !== 'press' || toks.at(-1) !== 'enter') return false;
  if (step?.outcome) return asOutcomeIR(step.outcome).changed;
  if (step?.driverReceipt?.status) return step.driverReceipt.status === 'ok';
  return normalizeTokens(step?.result ?? '')[0] !== 'nothing';
}

function extractAppearedSegment(result) {
  const parts = String(result ?? '').split(': ');
  return parts.length >= 3 && parts.at(-1).includes('"') ? parts.at(-1) : '';
}

function parseTypedStepSaid(said = '') {
  if (normalizeTokens(said)[0] !== 'type' || !said.endsWith('"')) return null;
  const q1 = said.indexOf('"');
  const q2 = q1 !== -1 ? said.indexOf('" ', q1 + 1) : -1;
  if (q1 === -1 || q2 === -1) return null;
  const q3 = said.indexOf('"', q2 + 2);
  if (q3 === -1 || said.indexOf('"', q3 + 1) !== said.length - 1) return null;
  const preKind = said.slice(q2 + 2, q3).trim().split(' ');
  const intoKind = preKind.length >= 2 ? preKind.slice(1).join(' ') : preKind[0];
  return [said.slice(q1 + 1, q2), `${intoKind} ${said.slice(q3)}`];
}

const isOver = (step, into, isOffered) => {
  const { said = '', result = '' } = step;
  const sToks = normalizeTokens(said);
  const typedPair = parseTypedStepSaid(said);
  return (
    typedPair?.[1] === into ||
    (sToks[0] === 'click' && extractDoubleQuoted(said).some((name) => isOffered(name))) ||
    isEnterStepChanged(step) ||
    (sToks[0] === 'click' && (sToks[1] === 'button' || sToks[1] === 'link') && Boolean(extractAppearedSegment(result)))
  );
};

export function offers({ things, past = [], further = false, ref }) {
  return past.flatMap(({ said, result }, index) => {
    const parsed = parseTypedStepSaid(said);
    const came = extractAppearedSegment(result);
    if (!parsed || !came || !bare(parsed[0])) return [];
    const [typed, into] = parsed;
    const names = extractDoubleQuoted(came);
    const fits = (name) => bare(name) !== bare(typed) && ` ${bare(name)} `.includes(` ${bare(typed)}`);
    const isWhole = (whole, name) => (name.endsWith('\u2026') ? whole.startsWith(name.slice(0, -1)) : whole === name);
    const later = past.slice(index + 1).flatMap(({ said: did }) => extractDoubleQuoted(did));
    const wholes = further ? [...things.filter(({ n }) => n).map(({ name }) => name), ...later].filter(fits) : [];
    const offered = names.filter((name) => fits(name) || (name.endsWith('\u2026') && wholes.some((whole) => isWhole(whole, name))));
    const isOffered = (whole) => offered.some((name) => isWhole(whole, name));
    const field = things.find(({ n, kind, name }) => n && `${kind} "${name}"` === into);
    if (!offered.length || !field || !` ${bare(field.now)}`.endsWith(` ${bare(typed)}`)) return [];
    if (further && field.value && bare(field.value) !== bare(typed)) return [];
    if (offered.some((name) => ` ${bare(contentOf(field))}`.endsWith(` ${bare(name)}`))) return [];
    if (things.some(({ n, name }) => !n && isOffered(name))) return [];
    if (past.slice(index + 1).some((step) => isOver(step, into, isOffered))) return [];
    const label = field.name.endsWith(':') ? field.name.slice(0, -1) : field.name;
    const here = things.filter(({ n, name }) => n && isOffered(name)).map((one) => [one.name, ref(one)]);
    const text = here.length ? tell.offered(here, label) : tell.offeredBefore(offered, label, typed, ref(field));
    return [{ text }];
  });
}

function parseDurationMinutes(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return null;
  let i = 0;
  const readDigits = () => {
    const start = i;
    while (i < s.length && isAsciiDigit(s[i])) i += 1;
    return i > start ? s.slice(start, i) : '';
  };
  const skipWs = () => { while (i < s.length && isSpace(s[i])) i += 1; };
  const first = readDigits();
  if (!first) return null;
  skipWs();
  let hours = '';
  let minutes = '';
  if (s[i] === 'h') {
    hours = first;
    i += 1;
    skipWs();
    if (i < s.length) {
      const second = readDigits();
      if (!second) return null;
      skipWs();
      const tail = s.slice(i);
      if (tail === 'm' || tail === 'min') {
        i += tail.length;
        minutes = second;
      } else return null;
    }
  } else {
    const tail = s.slice(i);
    if (tail === 'm' || tail === 'min') {
      minutes = first;
      i += tail.length;
    } else return null;
  }
  return i === s.length ? 60 * Number(hours || 0) + Number(minutes || 0) : null;
}

function parseCurrencyPrice(raw) {
  const s = String(raw ?? '');
  for (let idx = 0; idx < s.length; idx += 1) {
    if (!CURRENCY_SYMBOLS.has(s[idx])) continue;
    const sym = s[idx];
    let p = idx + 1;
    if (s[p] === ' ') p += 1;
    if (!isAsciiDigit(s[p] ?? '')) continue;
    const numStart = p;
    while (p < s.length && (isAsciiDigit(s[p]) || s[p] === ',')) p += 1;
    let fracLen = 0;
    if (s[p] === '.' && isAsciiDigit(s[p + 1] ?? '')) {
      p += 1;
      const fracStart = p;
      while (p < s.length && isAsciiDigit(s[p])) p += 1;
      fracLen = p - fracStart;
    }
    const price = s.slice(numStart, p);
    return {
      sym,
      price,
      ambiguousThousand: fracLen === 3,
      value: Number(price.replaceAll(',', '')),
      template: s.slice(0, idx) + s.slice(p),
    };
  }
  return null;
}

function resolveExtremeSpec(job) {
  if (!job || typeof job !== 'object') return null;
  if (job.extreme && typeof job.extreme === 'object') return job.extreme;
  const refs = (job.turnIntent?.references ?? job.references ?? []).map(asReferenceSpec);
  const hit = refs.find((r) => ['smallest', 'largest', 'lowest', 'highest'].includes(r.relation));
  if (!hit) return null;
  const isMax = hit.relation === 'largest' || hit.relation === 'highest';
  const isTime = hit.controlRole === 'time' || hit.anchorLabel === 'time';
  return { label: hit.relation, isMax, isTime };
}

export function extremes({ job, things, ref }) {
  const spec = resolveExtremeSpec(job);
  if (!spec) return [];
  const { label = 'min', isMax = false, isTime = false } = spec;
  const rows = [];
  let before = null;
  for (const one of things) {
    const duration = isTime ? parseDurationMinutes(one.name) : null;
    const priceInfo = one.n && one.kind === 'button' && !one.disabled ? parseCurrencyPrice(one.name) : null;
    if (priceInfo?.ambiguousThousand) return [];
    if (duration !== null && before) return [];
    if (duration !== null) before = { text: one.name, value: duration };
    else if (priceInfo) {
      rows.push(
        isTime
          ? before && { ...before, one, template: priceInfo.template }
          : { text: `${priceInfo.sym}${priceInfo.price}`, value: priceInfo.value, one, template: priceInfo.template },
      );
      before = null;
    }
  }
  const kinds = new Set(rows.map((row) => row?.template));
  if (rows.length < 2 || !rows.every(Boolean) || kinds.size > 1) return [];
  const pick = isMax ? Math.max : Math.min;
  const best = pick(...rows.map(({ value }) => value));
  const won = rows.filter(({ value }) => value === best);
  const told = ({ text, one }) => ({ text, letter: ref(one), name: one.name, out: one.out });
  return [{ text: tell.extremeOf(label, isTime, rows.map(told), won.map(told)) }];
}

function splitWhitespaceTokens(text) {
  const parts = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if (isSpace(ch)) {
      if (cur) { parts.push(cur); cur = ''; }
    } else cur += ch;
  }
  if (cur) parts.push(cur);
  return parts;
}

function trimOuterPunctuation(word) {
  const gs = segmentGraphemes(word);
  let [a, b] = [0, gs.length];
  while (a < b && !isWordGrapheme(gs[a])) a += 1;
  while (b > a && !isWordGrapheme(gs[b - 1])) b -= 1;
  return gs.slice(a, b).join('');
}

export function nthWord({ job, things }) {
  const refOrdinal = job && typeof job === 'object'
    ? (Number(job.nthWord) || (job.turnIntent?.references ?? job.references ?? []).find((r) => Number(r?.ordinal) > 0)?.ordinal || 0)
    : 0;
  const number = Number(refOrdinal);
  if (!Number.isInteger(number) || number <= 0) return [];
  const texts = things.filter(({ kind, name }) => kind === 'text' && splitWhitespaceTokens(name).length > 2);
  const word = texts.length === 1 ? splitWhitespaceTokens(texts[0].name).filter((part) => segmentWords(part).length > 0)[number - 1] : '';
  if (!word || word.includes('\u2026')) return [];
  return [{ text: tell.wordNumber(number, trimOuterPunctuation(word)) }];
}
