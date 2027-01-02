// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `map`: ECMA-402 `Intl.DateTimeFormat` weekday & calendar structure facts combined with structured ReferenceSpec
// ordinal/temporal offsets (zero regexes, zero natural-language word lists).
import {
  bare,
  isWordGrapheme,
  plain,
} from '../../../lib/text.mjs';
import { tables } from '../../../models/index.mjs';
import {
  goesFromEnd,
  hasUnspacedScript,
  jobRefsOf,
  jobTextOf,
  lowerWordList,
} from './ways.mjs';

export const BCP47_LOCALES = Object.freeze([
  'en-US', 'en-GB', 'de-DE', 'fr-FR', 'es-ES', 'it-IT', 'pt-BR', 'nl-NL',
  'zh-CN', 'zh-TW', 'ja-JP', 'ko-KR', 'ar-SA', 'ru-RU', 'hi-IN', 'pl-PL', 'tr-TR', 'sw-KE',
]);

const COLUMN_WEEKDAYS = new Map();
for (const locale of BCP47_LOCALES) {
  for (const weekday of ['long', 'short']) {
    try {
      const fmt = new Intl.DateTimeFormat(locale, { weekday, timeZone: 'UTC' });
      for (let d = 0; d < 7; d += 1) {
        const raw = fmt.format(new Date(Date.UTC(2024, 0, 1 + d))).toLowerCase();
        const stripped = raw.endsWith('.') ? raw.slice(0, -1) : raw;
        for (const key of [stripped, bare(stripped), plain(stripped)]) {
          if (key && (key.length >= 2 || hasUnspacedScript(key))) COLUMN_WEEKDAYS.set(key, d + 1);
        }
        if (hasUnspacedScript(stripped) && stripped.length === 3) {
          COLUMN_WEEKDAYS.set(stripped.slice(0, 2), d + 1);
        }
      }
    } catch {}
  }
}

export function weekdayIndexOf(word) {
  const s = String(word ?? '').trim().toLowerCase();
  if (!s) return 0;
  const clean = s.endsWith('.') ? s.slice(0, -1) : s;
  return COLUMN_WEEKDAYS.get(clean) ?? COLUMN_WEEKDAYS.get(bare(clean)) ?? COLUMN_WEEKDAYS.get(plain(clean)) ?? 0;
}

export const DAY = Object.freeze({
  test: (value) => weekdayIndexOf(value) > 0,
});

const isAllAsciiDigits = (s) => typeof s === 'string' && s.length > 0 && [...s].every((c) => c >= '0' && c <= '9');

function leadingDayNumber(raw) {
  const s = String(raw ?? '').trimStart();
  let i = 0;
  while (i < s.length && s[i] >= '0' && s[i] <= '9') i += 1;
  if (i === 0 || i > 2) return 0;
  const next = s[i] ?? '';
  if (next === ':' || next === '.' || next === ',' || (next >= '0' && next <= '9')) return 0;
  const n = Number(s.slice(0, i));
  return n >= 1 && n <= 31 ? n : 0;
}

const dayOf = ({ text, beside }) => leadingDayNumber(isAllAsciiDigits(beside) ? beside : text);

export const isCalendar = ({ rows, columns }) =>
  columns.length >= 5 &&
  rows.some(({ cells }) => {
    const days = (cells[0] && !dayOf(cells[0]) ? cells.slice(1) : cells).map(dayOf);
    return days.length >= 5 && days.every((day, index) => day && (!index || day === days[index - 1] + 1));
  });

function monthOf({ rows, columns }) {
  let month = 0;
  const all = rows.flatMap((row, week) =>
    row.cells.map((cell) => {
      const day = dayOf(cell);
      if (day === 1) month += 1;
      return { day, month, week, column: cell.column, row: row.name, cell, where: tables.atDay(day, row.name, columns[cell.column] || cell.column + 1) };
    }),
  );
  const [mine, others] = [1, 2].map((nr) => all.filter((one) => one.month === nr && one.day));
  return mine.length < 28 || others.length > 14 || month > 2 || mine.some(({ day }, index) => day !== index + 1) ? [] : mine;
}

function collectSentenceWeekdays(text, refs) {
  const indices = new Set(refs.map((r) => weekdayIndexOf(r.anchorLabel)).filter(Boolean));
  for (const tok of lowerWordList(text)) {
    if (!hasUnspacedScript(tok) && tok.length < 4) continue;
    const idx = weekdayIndexOf(tok);
    if (idx > 0) indices.add(idx);
  }
  if (hasUnspacedScript(text)) {
    for (const [key, idx] of COLUMN_WEEKDAYS) {
      if (hasUnspacedScript(key) && [...key].length >= 2 && text.includes(key)) indices.add(idx);
    }
  }
  return indices;
}

function weekdays(days, columns, job) {
  const names = columns.map((name, column) => ({ name, column, idx: weekdayIndexOf(name) })).filter(({ idx }) => idx > 0);
  const wanted = collectSentenceWeekdays(jobTextOf(job), jobRefsOf(job));
  const said = names.filter(({ idx }) => wanted.has(idx));
  if (!said.length || said.length > 2) return [];
  return said.map(({ name, column }) => tables.daysCalled(name, days.filter((one) => one.column === column)));
}

const hasOrdinalCue = (job) =>
  Boolean(job && typeof job === 'object' && Number(job.ordinal) > 0) ||
  jobRefsOf(job).some((r) => r.ordinal !== null && r.ordinal > 0);

export const ORDINAL = Object.freeze({ test: hasOrdinalCue });

function stripLeadingDay(rawText, day) {
  const s = String(rawText ?? '').trimStart();
  const prefix = String(day);
  if (!s.startsWith(prefix)) return s.trim();
  const after = s[prefix.length] ?? '';
  if (after && isWordGrapheme(after)) return s.trim();
  let i = prefix.length;
  while (i < s.length && (s[i] === ' ' || s[i] === '\t' || s[i] === '\n' || s[i] === ';')) i += 1;
  return s.slice(i).trim();
}

const MOST_IN_ORDER = 6;

export function daysFacts(grid, job, named = []) {
  const days = monthOf(grid);
  const text = jobTextOf(job);
  const refs = jobRefsOf(job);
  if (!days.length || (!text && !refs.length)) return [];
  const isOneEach = days.every(({ cell }) => !(cell.held?.length > 1));
  const textOf = ({ cell, day }) => stripLeadingDay(cell.text, day);
  const isTaken = ({ cell }) => cell.held?.length > 0;
  const taken = days.filter(isTaken);
  const told = (one) => tables.dayWith(one.where, textOf(one));
  const isBefore = refs.some((r) => r.relation === 'before');
  const isAfter = refs.some((r) => r.relation === 'after');
  const hasWeek = refs.some((r) => r.scope === 'week' || r.relation === 'week_offset');
  const steps = Number(job && typeof job === 'object' ? (job.dayOffset ?? 0) : 0) || 0;
  const facts = weekdays(days, grid.columns, job);
  const isWeekdaySaid = facts.length > 0;
  for (const here of days.filter(({ cell }) => named.includes(cell)).slice(0, 2)) {
    const ways = [...(isBefore || !isAfter ? [-1] : []), ...(isAfter || !isBefore ? [1] : [])];
    if (steps > 0) {
      const ends = ways.map((way) => [way, days.find(({ day }) => day === here.day + way * steps)]).filter(([, there]) => there);
      if (ends.length) facts.push(tables.fromDay(told(here), ends.map(([way, there]) => tables.daysAway(steps, way > 0, told(there)))));
    } else if (hasWeek) {
      const weeks = ways.map((way) => [way, days.filter(({ week }) => week === here.week + way)]).filter(([, some]) => some.length);
      const said = ([way, some]) => tables.weekAway(way > 0, some[0].row, some.filter(isTaken).map((one) => [one.day, textOf(one)]));
      if (weeks.length) facts.push(tables.fromDay(told(here), weeks.map(said)));
    } else if ((isBefore || isAfter) && isOneEach && isTaken(here)) {
      const at = taken.indexOf(here);
      facts.push(tables.inTimeAround(told(here), ways.map((way) => [way > 0, taken[at + way] && told(taken[at + way])])));
    }
  }
  const isFromEnd = goesFromEnd(job) || refs.some((r) => r.ordinal === -1 || r.relation === 'last');
  if (!named.length && !isWeekdaySaid && isOneEach && taken.length > 1 && taken.length < 0.9 * days.length && (isFromEnd || ORDINAL.test(job))) {
    const some = (isFromEnd ? taken.toReversed() : taken).slice(0, MOST_IN_ORDER);
    facts.push(tables.daysFrom(isFromEnd ? 'end' : 'beginning', some.map(told)));
  }
  return facts;
}
