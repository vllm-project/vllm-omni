// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`: typed numeric/currency/unit ordering, entity grounding, and 2D neighbor topology using ECMA-402 `Intl`
// currency/unit/month tables and structured ReferenceSpec contracts (zero regexes, zero natural-language word lists).
import { bare, containsTokenSequence, hasUnicodeDigit, plain, wordTokens } from '../../../lib/text.mjs';
import { tables } from '../../../models/index.mjs';
import { BCP47_LOCALES } from './days.mjs';
import { countLetters, goesFurther, hasUnspacedScript, isLetterGrapheme, jobRefsOf, jobTextOf, waysIn } from './ways.mjs';

const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAllDigits = (s) => s.length > 0 && [...s].every(isAsciiDigit);
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\u00a0' || c === '\u202f';
const isBadBeforeNum = (c) => Boolean(c) && (isAsciiDigit(c) || '.,:/#-'.includes(c));

const CURRENCY_SYMBOLS = (() => {
  const set = new Set(['$', '€', '£', '¥', '₹', '₽', '₩', '¢']);
  for (const code of Intl.supportedValuesOf('currency')) {
    try {
      for (const p of new Intl.NumberFormat('en-US', { style: 'currency', currency: code, currencyDisplay: 'narrowSymbol' }).formatToParts(0)) {
        if (p.type === 'currency' && [...p.value].length === 1 && !isAsciiAlpha(p.value)) set.add(p.value);
      }
    } catch {}
  }
  return set;
})();
const isCurrencyChar = (ch) => Boolean(ch) && CURRENCY_SYMBOLS.has(ch);
const isCurrencyToken = (s) => Boolean(s) && [...s].length === 1 && isCurrencyChar([...s][0]);

function buildIntlUnits(unitName) {
  const out = new Set();
  for (const loc of BCP47_LOCALES) for (const unitDisplay of ['short', 'narrow', 'long']) for (const n of [1, 2]) {
    try {
      for (const p of new Intl.NumberFormat(loc, { style: 'unit', unit: unitName, unitDisplay }).formatToParts(n)) {
        const raw = p.type === 'unit' ? p.value.trim().toLowerCase() : '', clean = raw.endsWith('.') ? raw.slice(0, -1) : raw;
        if (clean) out.add(clean);
      }
    } catch {}
  }
  return out;
}

const [HOUR_UNITS, MINUTE_UNITS, IN_MINUTES] = [buildIntlUnits('hour'), buildIntlUnits('minute'), 'min'];
const UNSPACED_HOUR_UNITS = [...HOUR_UNITS].filter(hasUnspacedScript).sort((a, b) => b.length - a.length);
const UNSPACED_MINUTE_UNITS = [...MINUTE_UNITS].filter(hasUnspacedScript).sort((a, b) => b.length - a.length);

const MONTH_WORDS = (() => {
  const set = new Set();
  for (const loc of BCP47_LOCALES) for (const month of ['long', 'short']) {
    try {
      const fmt = new Intl.DateTimeFormat(loc, { month, timeZone: 'UTC' });
      for (let m = 0; m < 12; m += 1) {
        const raw = fmt.format(new Date(Date.UTC(2024, m, 15))).toLowerCase(), clean = raw.endsWith('.') ? raw.slice(0, -1) : raw;
        if (clean.length >= 2) { set.add(clean); set.add(plain(clean)); }
      }
    } catch {}
  }
  return set;
})();

const readAsciiDigits = (src, idx, maxLen = 12) => { let j = idx; while (j < src.length && j - idx < maxLen && isAsciiDigit(src[j])) j += 1; return src.slice(idx, j); };
const readLetterRun = (src, idx) => { let j = idx; while (j < src.length && isLetterGrapheme(src[j])) j += 1; return src.slice(idx, j); };
const readUnitAt = (src, idx, unspacedList) => unspacedList.find((u) => src.startsWith(u, idx)) ?? readLetterRun(src, idx);

function stripNoonClocks(text) {
  const chars = [...text];
  for (let i = 0; i < text.length; i += 1) {
    if (!isAsciiDigit(text[i]) || isAsciiDigit(text[i - 1] ?? '') || isLetterGrapheme(text[i - 1] ?? '')) continue;
    const h = readAsciiDigits(text, i, 3);
    if (h.length < 1 || h.length > 2) continue;
    let cur = i + h.length + ((text[i + h.length] === ':' || text[i + h.length] === '.') && isAsciiDigit(text[i + h.length + 1] ?? '') && isAsciiDigit(text[i + h.length + 2] ?? '') ? 3 : 0);
    if (text[cur] === ' ') cur += 1;
    const ap = (text[cur] ?? '').toLowerCase();
    if (ap !== 'a' && ap !== 'p') continue;
    cur += 1 + (text[cur + 1] === '.' ? 1 : 0);
    if (text[cur] === ' ') cur += 1;
    if ((text[cur] ?? '').toLowerCase() !== 'm' || isLetterGrapheme(text[cur + 1] ?? '') || isAsciiDigit(text[cur + 1] ?? '')) continue;
    cur += 1 + (text[cur + 1] === '.' ? 1 : 0);
    for (let k = i; k < cur; k += 1) chars[k] = k === i ? ';' : ' ';
    i = cur - 1;
  }
  return chars.join('');
}

function extractLengths(text) {
  const lengths = [];
  let [out, i] = ['', 0];
  while (i < text.length) {
    const prev = text[i - 1] ?? '';
    if (!isLetterGrapheme(prev) && !isAsciiDigit(prev) && !(prev && '.,:/-'.includes(prev)) && isAsciiDigit(text[i])) {
      let cur = i + readAsciiDigits(text, i, 4).length;
      if (cur - i > 3) cur = -1;
      else if ((text[cur] === '.' || text[cur] === ',') && isAsciiDigit(text[cur + 1] ?? '')) {
        const frac = readAsciiDigits(text, cur + 1, 3);
        cur = frac.length <= 2 ? cur + 1 + frac.length : -1;
      }
      if (cur > i) {
        const hoursRaw = text.slice(i, cur);
        const uStart = cur + (text[cur] === ' ' ? 1 : 0);
        const unit = readUnitAt(text, uStart, UNSPACED_HOUR_UNITS);
        if (unit && HOUR_UNITS.has(unit.toLowerCase()) && (hasUnspacedScript(unit) || !isLetterGrapheme(text[uStart + unit.length] ?? ''))) {
          let end = uStart + unit.length + (text[uStart + unit.length] === '.' ? 1 : 0);
          let mins = 0;
          const mCur = end + (text[end] === ' ' ? 1 : 0);
          if (isAsciiDigit(text[mCur] ?? '')) {
            const md = readAsciiDigits(text, mCur, 3);
            if (md.length >= 1 && md.length <= 2) {
              const muPos = mCur + md.length + (text[mCur + md.length] === ' ' ? 1 : 0);
              const mUnit = readUnitAt(text, muPos, UNSPACED_MINUTE_UNITS);
              const afterMin = muPos + mUnit.length;
              const nextCh = text[afterMin] ?? '';
              const badAfter = (!hasUnspacedScript(mUnit) && isLetterGrapheme(nextCh)) || isAsciiDigit(nextCh) || (Boolean(nextCh) && '.,:'.includes(nextCh) && isAsciiDigit(text[afterMin + 1] ?? ''));
              if ((mUnit === '' || MINUTE_UNITS.has(mUnit.toLowerCase())) && !badAfter) {
                mins = Number(md);
                end = afterMin;
              }
            }
          }
          lengths.push({ value: 60 * Number(hoursRaw.replace(',', '.')) + mins, said: text.slice(i, end).trim(), label: IN_MINUTES, isLong: true });
          out += ' ; ';
          i = end;
          continue;
        }
      }
    }
    out += text[i++];
  }
  return { lengths, rest: out };
}

function readFormattedNumber(src, idx) {
  const lead = readAsciiDigits(src, idx, 10);
  if (!lead) return '';
  let cur = idx + lead.length;
  if (lead.length <= 3) {
    let [gCur, groups] = [cur, 0];
    while (gCur < src.length && ',.\u00a0\u202f'.includes(src[gCur]) && readAsciiDigits(src, gCur + 1, 4).length === 3) { groups += 1; gCur += 4; }
    if (groups > 0) cur = gCur;
  } else if (lead.length > 9) return '';
  if ((src[cur] === '.' || src[cur] === ',') && isAsciiDigit(src[cur + 1] ?? '')) {
    const frac = readAsciiDigits(src, cur + 1, 3);
    if (frac.length === 1 || frac.length === 2) cur += 1 + frac.length; else return '';
  }
  const after = src[cur] ?? '';
  return isAsciiDigit(after) || (Boolean(after) && ':/-'.includes(after)) || ((after === '.' || after === ',') && isAsciiDigit(src[cur + 1] ?? '')) ? '' : src.slice(idx, cur);
}

function numbersIn(text) {
  const { lengths, rest } = extractLengths(stripNoonClocks(String(text ?? '')));
  const all = [];
  for (let i = 0; i < rest.length; ) {
    let [sign, before, minus, start] = ['', '', '', i];
    const prev0 = rest[i - 1] ?? '';
    const canPre = !isBadBeforeNum(prev0) && !isLetterGrapheme(prev0);
    if (canPre && isCurrencyChar(rest[i])) {
      const k = i + 1 + (rest[i + 1] === ' ' ? 1 : 0);
      if ((rest[k] === '-' || rest[k] === '−') && isAsciiDigit(rest[k + 1] ?? '')) { sign = rest[i]; minus = rest[k]; start = k + 1; }
      else if (isAsciiDigit(rest[k] ?? '')) { sign = rest[i]; start = k; }
    } else if (canPre && isLetterGrapheme(rest[i])) {
      const w = readLetterRun(rest, i);
      const k = i + w.length + 1;
      if (rest[i + w.length] === ' ') {
        if ((rest[k] === '-' || rest[k] === '−') && isAsciiDigit(rest[k + 1] ?? '')) { before = w; minus = rest[k]; start = k + 1; }
        else if (isAsciiDigit(rest[k] ?? '')) { before = w; start = k; }
      }
    } else if ((rest[i] === '-' || rest[i] === '−') && (i === 0 || isSpace(prev0) || prev0 === '(' || isCurrencyChar(prev0)) && isAsciiDigit(rest[i + 1] ?? '')) {
      minus = rest[i];
      start = i + 1;
    }
    if ((start === i && (!isAsciiDigit(rest[i]) || !canPre)) || !isAsciiDigit(rest[start] ?? '')) { i += 1; continue; }
    const digits = readFormattedNumber(rest, start);
    if (!digits) { i = start + 1; continue; }
    let [end, after] = [start + digits.length, ''];
    const aPos = rest[end] === ' ' ? end + 1 : end;
    if (aPos < rest.length) {
      if (isCurrencyChar(rest[aPos]) && !isAsciiDigit((rest[aPos + 1] === ' ' ? rest[aPos + 2] : rest[aPos + 1]) ?? '')) { after = rest[aPos]; end = aPos + 1; }
      else if (rest[aPos] === '%') { after = '%'; end = aPos + 1; }
      else if (rest[aPos] === '°') {
        let dEnd = aPos + 1 + (rest[aPos + 1] === ' ' ? 1 : 0);
        if (rest[dEnd] === 'C' || rest[dEnd] === 'F') dEnd += 1;
        after = rest.slice(aPos, dEnd); end = dEnd;
      } else if (isLetterGrapheme(rest[aPos])) { after = readLetterRun(rest, aPos); end = aPos + after.length; }
    }
    const rawLabel = (sign || after || before || '').toLowerCase();
    const keepAfter = isCurrencyToken(after) || after === '%' || after.startsWith('°') || MINUTE_UNITS.has(after.toLowerCase());
    all.push({
      digits, sign: minus ? -1 : 1, isCode: digits.length > 1 && digits[0] === '0' && isAsciiDigit(digits[1]), isMoney: isCurrencyToken(rawLabel),
      said: [sign, `${minus}${digits}`, keepAfter ? after : ''].filter(Boolean).join(sign ? '' : ' '),
      label: MINUTE_UNITS.has(rawLabel) ? IN_MINUTES : rawLabel, word: rawLabel,
    });
    i = end;
  }
  return all.some(({ isCode }) => isCode) ? [] : [...lengths, ...all];
}

function isUnclear(text) {
  const s = String(text ?? '');
  for (let i = 0; i < s.length; i += 1) {
    const prev = s[i - 1] ?? '';
    if (!isAsciiDigit(s[i]) || isAsciiDigit(prev) || prev === '.' || prev === ',') continue;
    const d1 = readAsciiDigits(s, i, 4);
    if (d1.length >= 1 && d1.length <= 3 && s[i + d1.length] === ' ' && readAsciiDigits(s, i + d1.length + 1, 4).length === 3 && !isAsciiDigit(s[i + d1.length + 4] ?? '')) return true;
  }
  return false;
}

function valuesOf(all) {
  const cleanDigits = all.map(({ digits = '' }) => digits.replaceAll('\u00a0', '').replaceAll('\u202f', ''));
  const isDecimal = (mark) => cleanDigits.some((d) => {
    if (d.startsWith(`0${mark}`)) return true;
    const idx = d.lastIndexOf(mark);
    const tail = idx >= 0 ? d.slice(idx + 1) : '';
    return idx >= 0 && (tail.length === 1 || tail.length === 2) && isAllDigits(tail);
  });
  const isGroup = (mark) => cleanDigits.some((d) => {
    if (d.split(mark).length > 2) return true;
    for (let i = d.indexOf(mark); i >= 0; i = d.indexOf(mark, i + 1)) {
      if (d.slice(i + 1, i + 4).length === 3 && isAllDigits(d.slice(i + 1, i + 4)) && Boolean(d[i + 4]) && '.,'.includes(d[i + 4])) return true;
    }
    return false;
  });
  if (['.', ','].some((mark) => isDecimal(mark) && isGroup(mark))) return null;
  const isAlike = cleanDigits.every((d) => {
    const sep = Math.max(d.indexOf('.'), d.indexOf(','));
    return sep >= 1 && sep <= 3 && d.length === sep + 4 && isAllDigits(d.slice(0, sep)) && isAllDigits(d.slice(sep + 1));
  });
  const stripMarks = (s) => s.replaceAll('.', '').replaceAll(',', '');
  const values = all.map(({ value, sign, isMoney }, index) => {
    if (value !== undefined) return value;
    const d = cleanDigits[index];
    const at = Math.max(d.lastIndexOf('.'), d.lastIndexOf(','));
    const mark = at >= 0 && isAllDigits(d.slice(at + 1)) ? d[at] : '';
    if (!mark) return sign * Number(d);
    const isPart = isDecimal(mark);
    return !isPart && mark === '.' && !isGroup(mark) && !isMoney && !isAlike
      ? NaN
      : sign * Number(isPart ? `${stripMarks(d.slice(0, at))}.${d.slice(at + 1)}` : stripMarks(d));
  });
  return values.some(Number.isNaN) ? null : values;
}

const isPlaceRelation = (rel) =>
  rel === 'above' || rel === 'below' || rel === 'up' || rel === 'down' ||
  rel === 'left' || rel === 'right' || rel === 'left_of' || rel === 'right_of' ||
  rel === 'beside' || rel === 'nearest' || rel === 'furthest' || rel === 'between' || rel === 'across' || rel === 'inside';
const isCompareRelation = (rel) =>
  rel === 'largest' || rel === 'smallest' || rel === 'highest' || rel === 'lowest' || rel === 'rank';

const isComparing = (job) =>
  Boolean(job?.turnIntent?.constraints?.some((c) => c.kind === 'number') || jobRefsOf(job).some((r) => isCompareRelation(r.relation)));
const isInTime = (job) => jobRefsOf(job).some((r) => r.relation === 'before' || r.relation === 'after');
export const isBetween = (job) => jobRefsOf(job).some((r) => r.relation === 'between');
export const isAboutPlace = (job) => jobRefsOf(job).some((r) => isPlaceRelation(r.relation));
export const isAboutAmount = (job) =>
  Boolean(job?.turnIntent?.constraints?.some((c) => c.kind === 'number') || jobRefsOf(job).some((r) => r.ordinal !== null || isCompareRelation(r.relation)));

const [LEAST, MOST, MOST_ALIKE, MOST_KINDS] = [3, 40, 3, 2];
const isSorted = (values) => values.every((v, i) => !i || v >= values[i - 1]) || values.every((v, i) => !i || v <= values[i - 1]);
const isMonthLabel = (l) => {
  const low = String(l ?? '').toLowerCase();
  const clean = low.endsWith('.') ? low.slice(0, -1) : low;
  return MONTH_WORDS.has(clean) || MONTH_WORDS.has(plain(clean));
};
const isYear = ({ value, isMoney }) => !isMoney && value >= 1000 && value <= 2200 && Number.isInteger(value);

function kindsOf(things, what, least) {
  const [kinds, doubled] = [new Map(), new Set()];
  if (things.some(({ text }) => isUnclear(text))) return [];
  for (const thing of things) {
    const all = numbersIn(thing.text);
    for (const one of all) {
      const label = what || one.label;
      if (!label || isMonthLabel(one.label)) continue;
      if (all.filter((other) => (what || other.label) === label).length > 1) doubled.add(label);
      kinds.set(label, [...(kinds.get(label) ?? []), { ...one, thing }]);
    }
  }
  return [...kinds].flatMap(([label, found]) => {
    const values = !doubled.has(label) && new Set(found.map((one) => one.label)).size === 1 && found.length >= Math.max(least, 0.6 * things.length) && valuesOf(found);
    if (!values) return [];
    const all = found.map((one, index) => ({ ...one, value: values[index] }));
    const without = things.filter((thing) => thing.text && !all.some((one) => one.thing === thing));
    const name = what || (label !== IN_MINUTES ? label : all.some(({ isLong }) => isLong) ? tables.LENGTH_OF_TIME : all[0].word);
    return [{ label: name, all, without, sorted: all.toSorted((one, other) => one.value - other.value), isYears: all.every(isYear) }];
  });
}

export const inOrder = (things, what = '') =>
  kindsOf(things, what, LEAST)
    .filter(({ all, without }) => all.length <= MOST && !without.some(({ text }) => hasUnicodeDigit(text)) && new Set(all.map(({ value }) => value)).size >= LEAST && !isSorted(all.map(({ value }) => value)))
    .map(({ sorted, without, ...kind }) => tables.inOrder(kind, sorted.map(({ said, thing }) => [said, thing.where]), without.map(({ where, text }) => [where, text.length <= 12 && text])));

function meantIn(kinds, job) {
  if (kinds.length < 2) return kinds;
  const refUnits = jobRefsOf(job).map((r) => String(r.anchorLabel || r.hint || '').trim().toLowerCase()).filter(Boolean);
  const unit = typeof job === 'object' && job?.unitKind ? String(job.unitKind).toLowerCase() : '';
  const unitTargets = [...new Set([unit, ...refUnits].filter(Boolean))];
  const byUnit = unitTargets.length ? kinds.filter(({ label, all: [one] }) => unitTargets.includes(label.toLowerCase()) || unitTargets.includes(one.word)) : [];
  if (byUnit.length) return byUnit;
  const [text, bareWords] = [jobTextOf(job), bare(jobTextOf(job)).split(' ')];
  const said = kinds.filter(({ all: [one] }) => (hasUnspacedScript(one.word) && text.includes(one.word)) || (one.word && one.word.length > 1 && bareWords.some((w) => w === one.word)));
  return said.length ? said : kinds;
}

export function orderOnPlan(places, job = '') {
  const isCompared = (!jobTextOf(job) && !jobRefsOf(job).length) || isComparing(job);
  const kinds = isCompared || isInTime(job) ? kindsOf(places, '', LEAST).filter(({ isYears }) => isCompared || isYears) : [];
  const some = meantIn(kinds, job).slice(0, MOST_KINDS).map(orderOf);
  if (!some.length) return null;
  const joined = (said) => said.filter(Boolean).join('; ');
  return { ofAll: joined(some.map((s) => s.ofAll)), inRow: (...a) => joined(some.map((s) => s.inRow(...a))), inColumn: (...a) => joined(some.map((s) => s.inColumn(...a))), besides: (...a) => joined(some.map((s) => s.besides(...a))), inItsRow: (...a) => joined(some.map((s) => s.inItsRow(...a))) };
}

function orderOf({ sorted, ...kind }) {
  const alike = (one, some, where) => { const all = some.filter(({ value }) => value === one.value).map(({ thing }) => where(thing)); return tables.alike(one.said, all.slice(0, MOST_ALIKE), Math.max(0, all.length - MOST_ALIKE)); };
  const both = (some, where) => tables.endsIn(kind, alike(some[0], some, where), alike(some.at(-1), some, where));
  const [differ, inFull] = [(some) => some.length > 1 && some[0].value !== some.at(-1).value, ({ where, text }) => tables.saying(where, cut(nameOf(text)))];
  return {
    ofAll: differ(sorted) ? tables.ofAll(both(sorted, inFull)) : '',
    inRow(row, colName) { const some = sorted.filter(({ thing }) => thing.row === row); return differ(some) ? both(some, ({ column }) => colName(column)) : ''; },
    inColumn(col, rowName) { const some = sorted.filter(({ thing }) => thing.column === col); return differ(some) ? both(some, ({ row, text }) => tables.saying(rowName(row), cut(nameOf(text)))) : ''; },
    inItsRow(place, colName) {
      const [row, told] = [sorted.filter(({ thing }) => thing.row === place.row), (all) => all.map(({ said, thing }) => [said, colName(thing.column)])];
      const here = row.find(({ thing }) => thing === place);
      return !here || !differ(row) ? '' : tables.inItsRow(kind, told(row.filter(({ value }) => value < here.value)), told(row.filter(({ value }) => value > here.value)));
    },
    besides(place) {
      const [here, next] = [sorted.find(({ thing }) => thing === place), (one) => one && alike(one, sorted, inFull)];
      return !here || !differ(sorted) ? '' : tables.nextTo(kind, here.said, next(sorted.findLast(({ value }) => value < here.value)), next(sorted.find(({ value }) => value > here.value)));
    },
  };
}

const cut = (text, most = 40) => (text.length > most ? `${text.slice(0, most).trim()}…` : text);
const nameOf = (text) => {
  const s = String(text ?? '');
  let c = s.length;
  for (const sep of [';', '·', '(', '\n', ': ', ':\t']) { const i = s.indexOf(sep); if (i !== -1 && i < c) c = i; }
  return s.slice(0, c).trim();
};
const isBicameralLower = (w) => { const f = [...String(w ?? '')][0]; return Boolean(f && f !== f.toUpperCase() && f === f.toLowerCase()); };
const isProperOrCaseless = (w) => Boolean(w) && !isBicameralLower(w);
const splitNameParts = (name) => {
  const out = [];
  let cur = '';
  for (const ch of name) if (isSpace(ch) || ',、，'.includes(ch)) { if (cur) out.push(cur); cur = ''; } else cur += ch;
  if (cur) out.push(cur);
  return out;
};

export function namedIn(job, places) {
  const refs = jobRefsOf(job).filter((r) => r.anchorLabel);
  if (refs.length) {
    const fromRefs = places.filter((one) => refs.some((r) => containsTokenSequence(nameOf(one.text), r.anchorLabel)));
    if (fromRefs.length) return fromRefs;
  }
  const text = jobTextOf(job);
  const said = ` ${bare(text)} `;
  const written = wordTokens(text);
  const hasMidProper = written.slice(1).some((w) => isProperOrCaseless(w) && !hasUnspacedScript(w) && w.length > 1 && w !== w.toLowerCase());
  const isSaid = (part) =>
    said.includes(` ${bare(part)} `) &&
    (!hasMidProper || written.some((w) => isProperOrCaseless(w) && bare(part).split(' ').includes(bare(w))));
  const hasEnough = (part) => countLetters(part) >= 3 || (countLetters(part) >= 1 && hasUnicodeDigit(part));
  const words = (one) => {
    const name = nameOf(one.text);
    if (!name || name.split(' ').filter(Boolean).length > 6) return [];
    const parts = splitNameParts(name).filter((part) =>
      hasUnspacedScript(part) ? [...part].length > 1 && text.includes(part) : isProperOrCaseless(part) && hasEnough(part) && isSaid(part),
    );
    return [...new Set(parts.map((part) => bare(part) || part))];
  };
  const all = places.map((one) => ({ one, words: words(one) })).filter((hit) => hit.words.length);
  const longer = [...new Set(all.flatMap((hit) => hit.words))].filter(hasUnspacedScript);
  const isPartOnly = (word) => longer.some((other) => other !== word && other.includes(word) && !text.replaceAll(other, ' ').includes(word));
  const first = bare(written[0] ?? '');
  const isFirstOnly = (hit) => hit.words.every((word) => word === first) && written.filter((word) => bare(word) === first).length === 1;
  const clear = all.map((hit) => ({ ...hit, words: hit.words.filter((word) => !isPartOnly(word)) })).filter((hit) => hit.words.length);
  const hits = clear.some((hit) => !isFirstOnly(hit)) ? clear.filter((hit) => !isFirstOnly(hit)) : clear;
  const best = hits.filter((hit) => !hits.some((other) => other.words.length > hit.words.length && hit.words.every((word) => other.words.includes(word))));
  return best.filter((hit) => hit.words.some((word) => best.filter((other) => other.words.includes(word)).length <= 2)).map(({ one }) => one);
}

export function saysWhereIAm(job) {
  return Boolean(
    (job && typeof job === 'object' && job.scope === 'self') ||
    jobRefsOf(job).some((r) => r.scope === 'self' || String(r.anchorLabel ?? '').toLowerCase() === 'self'),
  );
}

export const isYou = (text, job = '') => {
  if (text && typeof text === 'object') return Boolean(text.isSelf === true);
  void job;
  return false;
};

const SIDES = { up: [-1, 0], down: [1, 0], left: [0, -1], right: [0, 1] };
const [ROWS_TOLD, NOWHERE] = [3, { row: NaN, column: NaN }];

export function aroundIt(here, places, isList, size, job = '') {
  const at = (row, col) => places.find((one) => row >= one.row && row < one.row + (one.deep ?? 1) && col >= one.column && col < one.column + (one.wide ?? 1));
  const told = (there) => tables.saying(there.isHead ? tables.HEAD_OF_ROW : there.where, cut(nameOf(there.text) || there.look || tables.EMPTY));
  const { deep = 1, wide = 1 } = here;
  const beside = ([down, across], step = 1) => {
    const row = down > 0 ? here.row + deep - 1 + step : here.row - step;
    const column = across > 0 ? here.column + wide : here.column - 1;
    return down
      ? [...new Set(Array.from({ length: isList ? 1 : wide }, (_, i) => at(row, here.column + i)))]
      : [...new Set(Array.from({ length: deep }, (_, i) => at(here.row + i, column)))];
  };
  const isEdge = ([down, across]) => size && (down < 0 ? here.row <= size.top : down > 0 ? here.row + deep >= size.rows : across < 0 ? here.column <= size.left : here.column + wide >= size.columns);
  const ways = isList ? [] : waysIn(job);
  const next = (one, [down, across]) => {
    const row = down > 0 ? one.row + (one.deep ?? 1) : one.row - 1;
    const column = across > 0 ? one.column + (one.wide ?? 1) : one.column - 1;
    const all = down
      ? Array.from({ length: one.wide ?? 1 }, (_, i) => at(row, one.column + i))
      : Array.from({ length: one.deep ?? 1 }, (_, i) => at(one.row + i, column));
    return new Set(all).size === 1 ? all[0] : undefined;
  };
  const [upright, across] = [ways.filter((w) => w === 'up' || w === 'down'), ways.filter((w) => w === 'left' || w === 'right')];
  const both = upright.flatMap((one) => across.flatMap((other) => {
    const [down, over] = [SIDES[one], SIDES[other]];
    const [first, second] = [next(here, down), next(here, over)];
    const there = first && second && next(first, over);
    return there && there === next(second, down) && ![here, first, second].includes(there) ? [tables.bothWays(one, other, told(there))] : [];
  }));
  const further = [];
  if (ways.length === 1 && goesFurther(job)) {
    const way = SIDES[ways[0]];
    for (let [step, there] = [2, next(next(here, way) ?? NOWHERE, way)]; step <= ROWS_TOLD && there; step += 1, there = next(there, way)) {
      further.push(tables.furtherOn(step, ways[0], told(there)));
    }
  }
  const sides = Object.entries(SIDES).filter(([, [down]]) => !isList || down).map(([side, way]) => {
    if (isEdge(way)) return tables.nothingBeside(side);
    if (!isList) {
      const there = beside(way);
      return there.every(Boolean) ? tables.besideIt(side, there.map(told)) : '';
    }
    const rows = Array.from({ length: ROWS_TOLD }, (_, index) => beside(way, index + 1)[0]);
    const known = rows.slice(0, rows.includes(undefined) ? rows.indexOf(undefined) : undefined);
    return known.length ? tables.rowsBeside(side, known.map(told)) : '';
  });
  return [...sides, ...both, ...further].filter(Boolean).join('; ');
}
