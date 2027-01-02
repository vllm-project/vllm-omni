// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist live translator (`says_first` design):
// Retries with `The job is "...", and the page says that ` only when a structured page notice was overlooked on an undoable step.
import { detectWritingScripts, isWordGrapheme, normalizeTokens } from '../../lib/text.mjs';
import { examples, rules, saysFirstPrefix } from '../../models/index.mjs';
import { inWords, speaksOf } from './careful/meant.mjs';
import { whatIsBig } from './check.mjs';
import { asThing, drawingsOn, mapExamples, mapRules } from './map/index.mjs';
import { read } from './steps.mjs';
import { wantsAnswer, wantsAnswerToo } from './tell.mjs';

const CJK_SCRIPTS = new Set(['Han', 'Hiragana', 'Katakana', 'Hangul']);
const ARROWS = ['->', '→', '=>'];
const BUILTIN_REFUSAL_CODES = new Set(['REFUSED', 'ABORTED', 'UNSUPPORTED']);

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isUnicodeLetter = (ch) =>
  Boolean(ch) && (ch.toLowerCase() !== ch.toUpperCase() || (isWordGrapheme(ch) && detectWritingScripts(ch).size > 0 && !isAsciiDigit(ch)));

function extractUnsignedNumStrings(src) {
  const s = String(src ?? '');
  const out = [];
  for (let i = 0; i < s.length;) {
    if (!isAsciiDigit(s[i])) { i += 1; continue; }
    let j = i;
    while (j < s.length && isAsciiDigit(s[j])) j += 1;
    if (s[j] === '.' && isAsciiDigit(s[j + 1] ?? '')) {
      j += 1;
      while (j < s.length && isAsciiDigit(s[j])) j += 1;
    }
    out.push({ val: s.slice(i, j), start: i, end: j });
    i = j;
  }
  return out;
}

function transitions(text) {
  const s = String(text ?? '');
  const nums = extractUnsignedNumStrings(s);
  const pairs = [];
  for (let i = 0; i + 1 < nums.length; i += 1) {
    const gap = s.slice(nums[i].end, nums[i + 1].start).trim();
    if (ARROWS.includes(gap)) pairs.push({ from: nums[i].val, to: nums[i + 1].val });
  }
  return pairs;
}

function hasStructuralHttpOrTransitionCue(appeared) {
  const s = String(appeared ?? '');
  if (transitions(s).length > 0) return true;
  const nums = extractUnsignedNumStrings(s);
  return nums.some(({ val, start, end }) => {
    const n = Number(val);
    return val.length === 3 && n >= 400 && n <= 599 && !isWordGrapheme(s[start - 1] ?? '') && !isWordGrapheme(s[end] ?? '');
  });
}

function stripOuterQuotes(raw) {
  const t = String(raw ?? '').trim();
  if ((t.startsWith('"') && t.endsWith('"')) || (t.startsWith('“') && t.endsWith('”'))) return t.slice(1, -1).trim();
  return t;
}

export function extractPageMessage(past) {
  const last = past?.at?.(-1);
  if (!last || last.held) return '';
  const notices = last.outcome?.notices ?? last.driverReceipt?.notices ?? last.notices ?? [];
  const errNotice = Array.isArray(notices) ? notices.find((n) => n && (n.kind === 'error' || n.kind === 'alert') && String(n.text ?? '').trim()) : null;
  if (errNotice) return String(errNotice.text).trim();
  if (!last.result) return '';
  const result = String(last.result);
  for (const part of result.split(';')) {
    const col = part.indexOf(':');
    if (col <= 0) continue;
    const headKey = normalizeTokens(part.slice(0, col)).join('_');
    const tail = part.slice(col + 1).trim();
    if (headKey === 'the_page_says') return stripOuterQuotes(tail);
    if (headKey.endsWith('in_sight_now') && tail.startsWith('"')) {
      const endQ = tail.indexOf('"', 1);
      const appeared = endQ > 1 ? tail.slice(1, endQ).trim() : '';
      if (appeared && hasStructuralHttpOrTransitionCue(appeared)) return appeared;
    }
    if (headKey === 'nothing_was_done' && !BUILTIN_REFUSAL_CODES.has(last.outcome?.code ?? '') && (transitions(tail).length > 0 || tail.includes(':'))) {
      return tail;
    }
  }
  return '';
}

const numbers = (text) => new Set(extractUnsignedNumStrings(text).map((n) => n.val));

function dropsTransitionTarget(reason, message) {
  const pairs = transitions(message);
  const seen = pairs.length ? numbers(reason) : null;
  return Boolean(seen && pairs.some(({ from, to }) => from !== to && seen.has(from) && !seen.has(to)));
}

function extractLongLetterWords(text) {
  const out = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if (isUnicodeLetter(ch)) cur += ch;
    else { if (cur.length >= 4) out.push(cur); cur = ''; }
  }
  if (cur.length >= 4) out.push(cur);
  return out;
}

function extractCjkRuns(text) {
  const runs = [];
  let cur = '';
  for (const ch of String(text ?? '')) {
    if ([...detectWritingScripts(ch)].some((s) => CJK_SCRIPTS.has(s))) cur += ch;
    else { if (cur.length >= 2) runs.push(cur); cur = ''; }
  }
  if (cur.length >= 2) runs.push(cur);
  return runs;
}

export function takesUp(reason, message, { job = '', pageText = '', lastStep = '' } = {}) {
  if (!reason || !message || dropsTransitionTarget(reason, message)) return false;
  const known = `${job} ${pageText} ${lastStep}`;
  const novelWords = extractLongLetterWords(message).filter((w) => !speaksOf(known, w));
  if (novelWords.some((w) => speaksOf(reason, w))) return true;
  for (const run of extractCjkRuns(message)) {
    for (let i = 0; i < run.length - 1; i += 1) {
      const pair = run.slice(i, i + 2);
      if (!known.includes(pair) && reason.includes(pair)) return true;
    }
  }
  const staleFroms = new Set(transitions(message).filter(({ from, to }) => from !== to).map(({ from }) => from));
  const [knownNums, reasonNums] = [numbers(known), numbers(reason)];
  return [...numbers(message)].some((n) => !staleFroms.has(n) && !knownNums.has(n) && reasonNums.has(n));
}

export function isBigAction(step, controls, fixes) {
  if (!step || !['click', 'type', 'key'].includes(step.do)) return false;
  const list = step.goal || step.spot ? [...controls, asThing(step)] : controls;
  return Boolean(whatIsBig(step, list, Boolean(fixes?.strictSend)));
}

export function shouldRetryWithSaysFirst({ step, controls, past, jobLine, pageText = '', fixes }) {
  if (!step || step.do === 'done' || step.do === 'tell' || !step.why?.trim()) return null;
  const message = extractPageMessage(past);
  if (!message || !jobLine || isBigAction(step, controls, fixes)) return null;
  if (takesUp(step.why, message, { job: jobLine, pageText, lastStep: past.at(-1)?.said ?? '' })) return null;
  return { message, begins: saysFirstPrefix(jobLine) };
}

export function acceptTranslatedStep({ plainStep, retriedStep, controls, message = '', fixes }) {
  if (!retriedStep) return { step: plainStep, accepted: false, reason: 'unreadable' };
  if (isBigAction(retriedStep, controls, fixes)) return { step: plainStep, accepted: false, reason: 'big_action' };
  if (dropsTransitionTarget(retriedStep.why ?? '', message)) return { step: plainStep, accepted: false, reason: 'dropped_transition' };
  return { step: retriedStep, accepted: true, reason: 'ok' };
}

export async function maybeTranslateStep(step, controls, ctx, job, signal) {
  const { fixes, screen } = ctx;
  if (!fixes?.says_first || signal?.aborted) return step;
  const jobLine = job.typed || job.written;
  const pageText = controls.map(({ name, of }) => `${name ?? ''} ${of ?? ''}`).join(' ');
  const retry = shouldRetryWithSaysFirst({ step, controls, past: job.past, jobLine, pageText, fixes });
  if (!retry) return step;
  const isQ = fixes.tell && (fixes.careful ? wantsAnswerToo(job.written) : wantsAnswer(job.written));
  const [drawing] = fixes.map ? drawingsOn(controls).filter(({ out, isTold }) => !out && !isTold).sort((a, b) => b.w * b.h - a.w * a.h) : [];
  const after = [
    { type: 'image_url', image_url: { url: screen.shown() } },
    ...(drawing ? [{ type: 'image_url', image_url: { url: screen.drawing(drawing).url } }] : []),
    { type: 'text', text: ctx.inWriting(job) },
  ];
  const instructions = rules(fixes, isQ, fixes.map ? mapRules(controls) : '') + examples(fixes, fixes.map ? mapExamples(controls) : []);
  const retried = await ctx.put({ sound: job.sound, silent: Boolean(job.typed), instructions, after, begins: retry.begins, maxTokens: 220 }, signal);
  if (signal?.aborted) return step;
  const parsed = retried ? (read(retried, fixes, controls) ?? (fixes.careful ? inWords(retried, controls, fixes) : null)) : null;
  const verdict = acceptTranslatedStep({ plainStep: step, retriedStep: parsed, controls, message: retry.message, fixes });
  ctx.note('translated', { message: retry.message, accepted: verdict.accepted, why: verdict.reason });
  if (verdict.accepted && verdict.step?.why) ctx.note('text', { text: verdict.step.why });
  return verdict.step;
}
