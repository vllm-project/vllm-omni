// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`: chronological date, relative-day, and clock ordering powered strictly by ECMA-402 `Intl.DateTimeFormat`
// and `Intl.RelativeTimeFormat` across IETF BCP-47 locales (zero regexes, zero natural-language word lists).
import { plain, wordTokens } from '../../../lib/text.mjs';
import { tables } from '../../../models/index.mjs';
import { applyTurnStateLedger } from '../state_ledger.mjs';
import { BCP47_LOCALES, weekdayIndexOf } from './days.mjs';
import { hasUnspacedScript, isLetterGrapheme } from './ways.mjs';

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiUpper = (c) => c >= 'A' && c <= 'Z';
const isSpace = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\u00a0';
const isLetterAt = (s, idx) => idx >= 0 && idx < s.length && isLetterGrapheme(s[idx]);
const A_DAY = 24 * 60;

const MONTH_MAP = new Map();
const AM_PERIODS = new Set();
const PM_PERIODS = new Set();
const H24_MARKERS = new Set(['h']);
const YEAR_MARKERS = new Set();
const MONTH_MARKERS = new Set();
const DAY_MARKERS = new Set();

for (const locale of BCP47_LOCALES) {
  for (const monthStyle of ['long', 'short']) {
    try {
      const fmt = new Intl.DateTimeFormat(locale, { month: monthStyle, timeZone: 'UTC' });
      for (let m = 0; m < 12; m += 1) {
        const raw = fmt.format(new Date(Date.UTC(2024, m, 15))).toLowerCase();
        const clean = raw.endsWith('.') ? raw.slice(0, -1) : raw;
        if (clean.length >= 3 && !hasUnspacedScript(clean)) {
          MONTH_MAP.set(clean, m + 1);
          MONTH_MAP.set(plain(clean), m + 1);
        }
      }
    } catch {}
  }
  try {
    const amParts = new Intl.DateTimeFormat(locale, { hour: 'numeric', hour12: true, timeZone: 'UTC' }).formatToParts(Date.UTC(2024, 0, 1, 9));
    const pmParts = new Intl.DateTimeFormat(locale, { hour: 'numeric', hour12: true, timeZone: 'UTC' }).formatToParts(Date.UTC(2024, 0, 1, 14));
    const amVal = amParts.find((p) => p.type === 'dayPeriod')?.value?.trim();
    const pmVal = pmParts.find((p) => p.type === 'dayPeriod')?.value?.trim();
    if (amVal && hasUnspacedScript(amVal)) AM_PERIODS.add(amVal);
    if (pmVal && hasUnspacedScript(pmVal)) PM_PERIODS.add(pmVal);
  } catch {}
  try {
    const hParts = new Intl.DateTimeFormat(locale, { hour: 'numeric', hour12: false, timeZone: 'UTC' }).formatToParts(Date.UTC(2024, 0, 1, 14));
    for (const p of hParts) {
      const lit = p.type === 'literal' ? p.value.trim().toLowerCase() : '';
      if (lit && [...lit].every(isLetterGrapheme)) H24_MARKERS.add(lit);
    }
  } catch {}
  try {
    const dParts = new Intl.DateTimeFormat(locale, { year: 'numeric', month: 'long', day: 'numeric', timeZone: 'UTC' }).formatToParts(Date.UTC(2024, 2, 15));
    for (let i = 0; i + 1 < dParts.length; i += 1) {
      const lit = dParts[i + 1].type === 'literal' ? dParts[i + 1].value.trim() : '';
      if (!lit || !hasUnspacedScript(lit)) continue;
      if (dParts[i].type === 'year') YEAR_MARKERS.add(lit);
      else if (dParts[i].type === 'month') MONTH_MARKERS.add(lit);
      else if (dParts[i].type === 'day') DAY_MARKERS.add(lit);
    }
    const mLong = new Intl.DateTimeFormat(locale, { month: 'long', timeZone: 'UTC' }).format(Date.UTC(2024, 0, 15));
    if (hasUnspacedScript(mLong) && mLong.length >= 2) MONTH_MARKERS.add(mLong.slice(-1));
  } catch {}
}

const RELATIVE_DAYS = [];
const seenRelPhrases = new Set();
for (const locale of BCP47_LOCALES) {
  try {
    const rtf = new Intl.RelativeTimeFormat(locale, { numeric: 'auto' });
    for (const offset of [-2, -1, 0, 2, 1]) {
      const p = rtf.format(offset, 'day').trim();
      if (!p || [...p].some(isAsciiDigit) || seenRelPhrases.has(p.toLowerCase())) continue;
      seenRelPhrases.add(p.toLowerCase());
      RELATIVE_DAYS.push({ day: offset, phrase: p, lower: p.toLowerCase(), isUnspaced: hasUnspacedScript(p) });
    }
  } catch {}
}
RELATIVE_DAYS.sort((a, b) => b.phrase.length - a.phrase.length);

const monthOf = (name) => {
  const s = String(name ?? '').toLowerCase();
  const clean = s.endsWith('.') ? s.slice(0, -1) : s;
  return MONTH_MAP.get(clean) ?? MONTH_MAP.get(plain(clean)) ?? 0;
};
const isMidSentenceLowercase = (src, idx, word) =>
  idx > 0 && word[0] !== word[0].toUpperCase() && word[0] === word[0].toLowerCase() && wordTokens(src.slice(0, idx)).length > 0;
const readDigitsAt = (src, idx, maxLen = 4) => {
  let j = idx;
  while (j < src.length && j - idx < maxLen && isAsciiDigit(src[j])) j += 1;
  return src.slice(idx, j);
};
const readWordAt = (src, idx) => {
  let j = idx;
  while (j < src.length && isLetterGrapheme(src[j])) j += 1;
  return src.slice(idx, j);
};
const maskSpan = (chars, from, to) => {
  for (let k = from; k < to; k += 1) chars[k] = ' ';
  if (from < to) chars[from] = ';';
};

function extractDates(src, mask) {
  const found = [];
  const tryClaim = (from, to, parts, unsure = false) => {
    for (let k = from; k < to; k += 1) if (mask[k] === ';') return;
    const said = src.slice(from, to).trim();
    maskSpan(mask, from, to);
    found.push({ said, parts: parts.map((p) => Number(p ?? 0)), unsure });
  };
  for (let i = 0; i < src.length; i += 1) {
    if (mask[i] === ';') continue;
    if (isAsciiDigit(src[i]) && !isAsciiDigit(src[i - 1] ?? '')) {
      const d1 = readDigitsAt(src, i, 4);
      const p1 = i + d1.length;
      if (d1.length === 4 && src[p1] === '-' && isAsciiDigit(src[p1 + 1] ?? '')) {
        const m = readDigitsAt(src, p1 + 1, 2);
        const p2 = p1 + 1 + m.length;
        if ((m.length === 1 || m.length === 2) && src[p2] === '-' && isAsciiDigit(src[p2 + 1] ?? '')) {
          const day = readDigitsAt(src, p2 + 1, 2);
          const end = p2 + 1 + day.length;
          if ((day.length === 1 || day.length === 2) && !isAsciiDigit(src[end] ?? '')) {
            tryClaim(i, end, [d1, m, day]);
            i = end - 1;
            continue;
          }
        }
      }
      if ((d1.length === 1 || d1.length === 2) && src[p1] === '.' && isAsciiDigit(src[p1 + 1] ?? '')) {
        const m = readDigitsAt(src, p1 + 1, 2);
        const p2 = p1 + 1 + m.length;
        if ((m.length === 1 || m.length === 2) && src[p2] === '.' && isAsciiDigit(src[p2 + 1] ?? '')) {
          const yr = readDigitsAt(src, p2 + 1, 4);
          const end = p2 + 1 + yr.length;
          if (yr.length === 4 && !isAsciiDigit(src[end] ?? '')) {
            tryClaim(i, end, [yr, m, d1]);
            i = end - 1;
            continue;
          }
        }
      }
      const [cjkYr, mPos] = d1.length === 4 && YEAR_MARKERS.has(src[p1]) ? [Number(d1), p1 + 1] : [0, i];
      const cm = readDigitsAt(src, mPos, 2);
      const afterM = mPos + cm.length;
      if ((cm.length === 1 || cm.length === 2) && MONTH_MARKERS.has(src[afterM]) && isAsciiDigit(src[afterM + 1] ?? '')) {
        const cd = readDigitsAt(src, afterM + 1, 2);
        const afterD = afterM + 1 + cd.length;
        if ((cd.length === 1 || cd.length === 2) && DAY_MARKERS.has(src[afterD])) {
          tryClaim(i, afterD + 1, [cjkYr, cm, cd]);
          i = afterD;
          continue;
        }
      }
      const prevCh = src[i - 1] ?? '';
      if ((d1.length === 1 || d1.length === 2) && prevCh !== ':' && prevCh !== '.') {
        let cur = p1;
        if (src[cur] === '.') cur += 1;
        if (isSpace(src[cur] ?? '')) {
          cur += 1;
          const mw = readWordAt(src, cur);
          const mNum = monthOf(mw);
          if (mNum > 0) {
            let end = cur + mw.length + (src[cur + mw.length] === '.' ? 1 : 0);
            let yr = 0;
            let yCur = end + (src[end] === ',' ? 1 : 0);
            if (isSpace(src[yCur] ?? '')) {
              yCur += 1;
              const yd = readDigitsAt(src, yCur, 5);
              if (yd.length === 4 && !isLetterAt(src, yCur + 4)) { yr = Number(yd); end = yCur + 4; }
            }
            if (!isLetterAt(src, end) && !isAsciiDigit(src[end] ?? '')) {
              tryClaim(i, end, [yr, mNum, d1], isMidSentenceLowercase(src, cur, mw));
              i = end - 1;
              continue;
            }
          }
        }
      }
    }
    if (isLetterGrapheme(src[i]) && !isLetterAt(src, i - 1)) {
      const mw = readWordAt(src, i);
      const mNum = monthOf(mw);
      if (mNum > 0) {
        const cur = i + mw.length + (src[i + mw.length] === '.' ? 1 : 0);
        if (isSpace(src[cur] ?? '') && isAsciiDigit(src[cur + 1] ?? '')) {
          const day = readDigitsAt(src, cur + 1, 3);
          if (day.length === 1 || day.length === 2) {
            let [end, yr] = [cur + 1 + day.length, 0];
            const yCur = end + (src[end] === ',' ? 1 : 0);
            if (isSpace(src[yCur] ?? '')) {
              const yd = readDigitsAt(src, yCur + 1, 5);
              if (yd.length === 4 && !isLetterAt(src, yCur + 5) && src[yCur + 5] !== ':') { yr = Number(yd); end = yCur + 5; }
            }
            if (!isAsciiDigit(src[end] ?? '') && src[end] !== ':' && !isLetterAt(src, end)) {
              tryClaim(i, end, [yr, mNum, day], isMidSentenceLowercase(src, i, mw));
              i = end - 1;
            }
          }
        }
      }
    }
  }
  return found;
}

function extractRelativeDays(src, mask) {
  const [found, low] = [[], src.toLowerCase()];
  for (const { day, lower, isUnspaced } of RELATIVE_DAYS) {
    for (let pos = 0, idx = low.indexOf(lower, 0); idx >= 0; pos = idx + lower.length, idx = low.indexOf(lower, pos)) {
      const end = idx + lower.length;
      if (mask.slice(idx, end).includes(';') || (!isUnspaced && (isLetterAt(src, idx - 1) || isLetterAt(src, end)))) continue;
      const said = src.slice(idx, end);
      maskSpan(mask, idx, end);
      found.push({ day, said });
    }
  }
  return found;
}

function readAmPmAt(src, idx) {
  const cur = isSpace(src[idx] ?? '') ? idx + 1 : idx;
  const ch = (src[cur] ?? '').toLowerCase();
  if (ch !== 'a' && ch !== 'p') return null;
  let mPos = cur + 1 + (src[cur + 1] === '.' ? 1 : 0);
  if (isSpace(src[mPos] ?? '')) mPos += 1;
  if ((src[mPos] ?? '').toLowerCase() !== 'm') return null;
  const end = mPos + 1;
  return isLetterAt(src, end) || isAsciiDigit(src[end] ?? '') ? null : { half: ch, end: end + (src[end] === '.' ? 1 : 0) };
}

function matchUnspacedPeriodBefore(src, idx) {
  const back = idx > 0 && isSpace(src[idx - 1]) ? idx - 1 : idx;
  for (const p of AM_PERIODS) {
    if (back >= p.length && src.slice(back - p.length, back) === p) return { from: back - p.length, early: p, late: '' };
  }
  for (const p of PM_PERIODS) {
    if (back >= p.length && src.slice(back - p.length, back) === p) return { from: back - p.length, early: '', late: p };
  }
  return { from: idx, early: '', late: '' };
}

function extractClocks(src, mask) {
  const found = [];
  let unsure = false;
  const pushClock = (from, to, { early = '', late = '', hours, minutes = '', half = '' }) => {
    const hour = Number(hours);
    if ((late && hour === 12) || (half && !(hour >= 1 && hour <= 12))) unsure = true;
    const isLate = Boolean(late || half === 'p');
    const isHalf = Boolean(early || late || half);
    const adjHour = isLate && hour < 12 ? hour + 12 : (early || half === 'a') && hour === 12 ? 0 : hour;
    const said = src.slice(from, to).trim();
    maskSpan(mask, from, to);
    found.push({ said, hour, isHalf, isWhole: hour > 12 || hours.startsWith('0'), value: 60 * adjHour + Number(minutes || 0) });
  };
  for (let i = 0; i < src.length; i += 1) {
    if (mask[i] === ';' || !isAsciiDigit(src[i])) continue;
    const prev = src[i - 1] ?? '';
    if (isAsciiDigit(prev) || (prev && ':：.,'.includes(prev))) continue;
    const hd = readDigitsAt(src, i, 3);
    const sepPos = i + hd.length;
    if (hd.length < 1 || hd.length > 2 || Number(hd) > 24 || (src[sepPos] !== ':' && src[sepPos] !== '：')) continue;
    const md = readDigitsAt(src, sepPos + 1, 3);
    let end = sepPos + 3;
    if (md.length !== 2 || Number(md) > 59 || isAsciiDigit(src[end] ?? '') || src[end] === ':' || src[end] === '：') continue;
    const { from, early, late } = matchUnspacedPeriodBefore(src, i);
    const ampm = readAmPmAt(src, end);
    if (ampm) end = ampm.end;
    if (!mask.slice(from, end).includes(';')) pushClock(from, end, { early, late, hours: hd, minutes: md, half: ampm?.half ?? '' });
  }
  for (let i = 0; i < src.length; i += 1) {
    if (mask[i] === ';' || !isAsciiDigit(src[i])) continue;
    const prev = src[i - 1] ?? '';
    if (isAsciiDigit(prev) || (prev && ':.,'.includes(prev))) continue;
    const hd = readDigitsAt(src, i, 3);
    if (hd.length < 1 || hd.length > 2) continue;
    const [afterH, hourNum] = [i + hd.length, Number(hd)];
    if (hourNum >= 1 && hourNum <= 12) {
      const ampm = readAmPmAt(src, afterH);
      if (ampm && !mask.slice(i, ampm.end).includes(';')) {
        pushClock(i, ampm.end, { hours: hd, half: ampm.half });
        continue;
      }
    }
    if (hourNum <= 24) {
      const cur = isSpace(src[afterH] ?? '') ? afterH + 1 : afterH;
      if ((src[cur] ?? '').toLowerCase() === 'h' && !isLetterAt(src, cur + 1)) {
        let [end, md] = [cur + 1, ''];
        const mPos = isSpace(src[end] ?? '') ? end + 1 : end;
        const candM = readDigitsAt(src, mPos, 3);
        if (candM.length === 2 && Number(candM) <= 59 && !isLetterAt(src, mPos + 2) && !isAsciiDigit(src[mPos + 2] ?? '')) {
          md = candM;
          end = mPos + 2;
        }
        if (!isLetterAt(src, end) && !isAsciiDigit(src[end] ?? '') && !mask.slice(i, end).includes(';')) {
          pushClock(i, end, { hours: hd, minutes: md });
          continue;
        }
      }
      let [uCur, uMin] = [afterH, ''];
      if ((src[uCur] === '.' || src[uCur] === ':') && isAsciiDigit(src[uCur + 1] ?? '')) {
        const candM = readDigitsAt(src, uCur + 1, 3);
        if (candM.length === 2 && Number(candM) <= 59) { uMin = candM; uCur += 3; }
        else uCur = -1;
      }
      if (uCur >= 0) {
        if (isSpace(src[uCur] ?? '')) uCur += 1;
        const markerWord = readWordAt(src, uCur);
        if (markerWord && H24_MARKERS.has(markerWord.toLowerCase()) && !hasUnspacedScript(markerWord) && !mask.slice(i, uCur + markerWord.length).includes(';')) {
          pushClock(i, uCur + markerWord.length, { hours: hd, minutes: uMin });
        }
      }
    }
  }
  return { clocks: found, unsure };
}

function hasTimezoneCode(rest) {
  return wordTokens(rest).some((w) => {
    if (w === 'UTC' || w === 'GMT') return true;
    if (w.length < 2 || w.length > 5 || ![...w].every(isAsciiUpper) || w.at(-1) !== 'T') return false;
    const stemLen = w.at(-2) === 'S' ? w.length - 2 : w.length - 1;
    return stemLen >= 1 && stemLen <= 3;
  });
}

function hasUnreadTimeCue(rest) {
  const rawWords = wordTokens(rest).map((w) => w.toLowerCase());
  if (rawWords.some((w) => w.length >= 3 && weekdayIndexOf(w) > 0)) return true;
  if (hasUnspacedScript(rest) && weekdayIndexOf(rest.trim()) > 0) return true;
  for (let i = 0; i < rest.length; i += 1) {
    if (rest[i] === '+' && isAsciiDigit(rest[isSpace(rest[i + 1] ?? '') ? i + 2 : i + 1] ?? '')) return true;
    if (!isAsciiDigit(rest[i])) continue;
    const k = isSpace(rest[i + 1] ?? '') ? i + 2 : i + 1;
    if (rest[k] && '.-/'.includes(rest[k]) && (isAsciiDigit(rest[k + 1] ?? '') || (isSpace(rest[k + 1] ?? '') && isAsciiDigit(rest[k + 2] ?? '')))) return true;
    if (!isAsciiDigit(rest[i - 1] ?? '')) {
      const dg = readDigitsAt(rest, i, 3);
      if ((dg.length === 1 || dg.length === 2) && rest[i + dg.length] === '.' && !isAsciiDigit(rest[i + dg.length + 1] ?? '')) return true;
    }
    const wAfter = readWordAt(rest, k).toLowerCase();
    if (wAfter && H24_MARKERS.has(wAfter)) return true;
  }
  return false;
}

export function timeIn(text) {
  const said = String(text ?? '');
  const mask = [...said];
  const days = extractDates(said, mask);
  const near = extractRelativeDays(said, mask);
  const { clocks, unsure: clockUnsure } = extractClocks(said, mask);
  if (clockUnsure || days.some((d) => d.unsure) || days.length > 1 || clocks.length > 1 || days.length + near.length > 1 || !(days.length + near.length + clocks.length)) {
    return null;
  }
  const rest = mask.join('');
  if (hasUnreadTimeCue(rest) || hasTimezoneCode(rest) || (!days.length && !near.length && wordTokens(rest).length > 0)) return null;
  const [clock] = clocks;
  const words = [(days[0] ?? near[0])?.said, clock?.said].filter(Boolean).join(' ');
  if (days.length) {
    const [year, month, day] = days[0].parts;
    if (!(month >= 1 && month <= 12 && day >= 1 && day <= 31)) return null;
    const date = (year * 12 + month) * 31 + day;
    return { kind: year ? 'date' : 'day', month, day: date, clock, value: date * A_DAY + (clock?.value ?? 0), said: words };
  }
  if (near.length) return { kind: 'near', day: near[0].day, clock, value: near[0].day * A_DAY + (clock?.value ?? 0), said: words };
  return { kind: 'clock', day: 0, clock, value: clock.value, said: words };
}

function isOpenOrder(times) {
  const clocks = times.map(({ clock }) => clock).filter(Boolean);
  const halves = clocks.filter(({ isHalf }) => isHalf);
  if (halves.length && clocks.some(({ isHalf, hour }) => !isHalf && hour <= 12)) return true;
  if (!halves.length && !clocks.some(({ isWhole }) => isWhole) && clocks.some(({ hour }) => hour <= 7) && clocks.some(({ hour }) => hour >= 8)) return true;
  if (times.some((one) => !one.clock && times.some((other) => other.clock && other.day === one.day))) return true;
  const [{ kind }] = times;
  if (kind === 'clock' && times.some(({ value }) => value < 5 * 60) && times.some(({ value }) => value >= 18 * 60)) return true;
  const months = times.map(({ month }) => month);
  return kind === 'day' && Math.max(...months) - Math.min(...months) > 5;
}

const [LEAST, MOST] = [3, 40];

export function inTime(things, what = '') {
  if (things.length > MOST) return [];
  const all = things.map((thing) => ({ thing, time: timeIn(thing.text) }));
  const kinds = Map.groupBy(all.filter(({ time }) => time), ({ time }) => time.kind);
  const [some] = [...kinds.values()].toSorted((one, other) => other.length - one.length);
  if (!some || some.length < LEAST || some.length < things.length / 2 || new Set(some.map(({ time }) => time.value)).size < 2) return [];
  if (isOpenOrder(some.map(({ time }) => time))) return [];
  const values = some.map(({ time }) => time.value);
  if ([1, -1].some((way) => values.every((value, index) => !index || way * (value - values[index - 1]) >= 0)) && some.length === things.length) return [];
  const sorted = some.toSorted((one, other) => one.time.value - other.time.value).map(({ time, thing }) => [time.said, thing.where]);
  const others = all.filter((one) => !some.includes(one) && one.thing.text).map(({ thing }) => thing.where);
  return [tables.inTime(what, sorted, others)];
}
inTime.applyLedger = applyTurnStateLedger;
export { weekdayIndexOf };
