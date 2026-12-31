// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Language-agnostic Unicode question-mark & TurnIntent answer detection (`hasQuestionMark`, `resolveQuestionIntent`, `inFull`, `inOwnWords`).
// Contains ZERO natural-language word lists and ZERO regular expressions.
import { endsWithTerminalPunct, hasCjkOrKana, isWordGrapheme, segmentGraphemes, segmentWords } from '../../lib/text.mjs';
import { bare, resolveQuestionIntent, unquoted } from './words.mjs';

export { resolveQuestionIntent };

const ENOUGH = 8;
export const QUESTION_MARKS = Object.freeze(new Set(['?', '？', '؟', '¿', ';', '՞']));

const isCjkChar = (ch) => hasCjkOrKana(ch);
const countCjk = (s) => [...String(s ?? '')].filter(isCjkChar).length;
const lineTextOf = (line) =>
  typeof line === 'string' ? line : String(line?.written || line?.typed || line?.asSaid || '');

export function hasQuestionMark(line) {
  const stripped = unquoted(lineTextOf(line));
  return [...stripped].some((ch) => QUESTION_MARKS.has(ch));
}

export function wantsAnswer(job) {
  const byIntent = resolveQuestionIntent(job, typeof job === 'object' ? job : null);
  if (typeof byIntent === 'boolean') return byIntent;
  return hasQuestionMark(job);
}

export function wantsAnswerToo(job) {
  return wantsAnswer(job);
}

export function wantsStep(job) {
  if (!job || typeof job !== 'object') return false;
  const ti = job.turnIntent ?? job.intentIr?.turnIntent ?? job;
  return typeof ti?.goal_kind === 'string' ? ti.goal_kind !== 'answer_question' : false;
}

function fitsShortRule(text) {
  const s = String(text ?? '').trim();
  if (!s || hasQuestionMark(s) || endsWithTerminalPunct(s)) return false;
  const cjkLen = countCjk(s);
  return cjkLen > 0 ? cjkLen <= 6 : segmentWords(s).length <= 3;
}

export function isShortRequest(asSaid, written = asSaid) {
  const primary = String(written || asSaid || '').trim();
  if (!primary || !fitsShortRule(primary)) return false;
  const raw = String(asSaid ?? '').trim();
  return !raw || raw === primary || fitsShortRule(raw);
}

function wordRunsWithOffsets(text) {
  const src = String(text ?? '');
  const runs = [];
  let [cur, start, pos] = ['', 0, 0];
  for (const g of segmentGraphemes(src)) {
    if (isWordGrapheme(g)) {
      if (!cur) start = pos;
      cur += g.toLowerCase();
    } else if (cur) {
      runs.push({ low: cur, start });
      cur = '';
    }
    pos += g.length;
  }
  if (cur) runs.push({ low: cur, start });
  return runs;
}

function findPartsAt(text, parts, isLong) {
  const runs = wordRunsWithOffsets(text);
  if (!parts.length || runs.length < parts.length) return -1;
  for (let i = 0; i <= runs.length - parts.length; i += 1) {
    let ok = true;
    for (let j = 0; j < parts.length; j += 1) {
      const match = j === parts.length - 1 && isLong ? runs[i + j].low.startsWith(parts[j]) : runs[i + j].low === parts[j];
      if (!match) { ok = false; break; }
    }
    if (ok) return runs[i].start;
  }
  return -1;
}

export function inFull(words, controls = [], fixes = null) {
  const cleanBare = bare(words);
  const parts = cleanBare.split(' ').filter(Boolean);
  if (!parts.length) return '';
  const isLong = parts.length >= 3 || countCjk(cleanBare) >= 4;
  const useFull = !fixes || fixes.fullText !== false;
  const texts = controls.flatMap(({ name, full, now, value }) => [useFull ? (full ?? name) : name, now, value]).filter(Boolean);
  const found = texts.map((text) => ({ text, at: findPartsAt(text, parts, isLong) })).filter(({ at }) => at >= 0);
  if (!found.length) return '';
  const wholes = isLong ? found.filter(({ text, at }) => !bare(text.slice(0, at))) : [];
  if (wholes.length) return (wholes.find(({ text }) => !text.endsWith('..')) ?? wholes[0]).text;
  const isMuch = parts.length >= ENOUGH || (parts.length < 3 && parts.join('').length >= 2 * ENOUGH);
  return isMuch ? found[0].text.slice(found[0].at) : words;
}

export const inOwnWords = (words) => `In my own words, not those of the page: ${words}`;
