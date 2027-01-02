// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The switch `careful`: pre-step page routing, completion verification, dropdown choice extraction, toggle-undo guards,
// and page-prerequisite demand tracking. Zero-regex, zero-wordlist implementation using OutcomeIR, ValueConstraint,
// and structured DOM control fields.
import { asOutcomeIR, checkControlSatisfiesConstraint } from '../../../models/contracts.mjs';
import { bare, hasUnicodeDigit, isWordGrapheme, normalizeTokens, parseFiniteNumber } from '../../../lib/text.mjs';
import { askEachDone, askMade, askWhere, askWhichIsTrue, reply } from '../../../models/index.mjs';
import { whatIsBig } from '../check.mjs';
import { deterministicDoneCheck, hasUnverifiedClauses } from '../done_check.mjs';
import { becameOf, placeOf } from '../replies.mjs';
import { called } from '../steps.mjs';
import { canUndoToggle, isStateUndoActive } from '../universal_intent.mjs';

const [QUOTE_PAIRS, MOST_WAYS] = [[['"', '"'], ['“', '”'], ['「', '」'], ['«', '»']], 8];
const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiDigits = (s) => Boolean(s) && [...String(s)].every(isAsciiDigit);
const isUnicodeLetter = (c) => Boolean(c) && isWordGrapheme(c) && !hasUnicodeDigit(c);
const collapseSpaces = (text) => [...String(text ?? '')].reduce((acc, ch) => (ch.trim() === '' ? (acc.endsWith(' ') || !acc ? acc : `${acc} `) : acc + ch), '').trim();

function plainly(now) {
  const src = String(now ?? '');
  const marker = '\n\nThe ';
  for (let idx = src.indexOf(marker); idx !== -1; idx = src.indexOf(marker, idx + 2)) {
    const lineEnd = src.indexOf('\n', idx + 2);
    const seg = src.slice(idx + 2, lineEnd === -1 ? src.length : lineEnd);
    const toks = normalizeTokens(seg);
    if (toks.some((t) => t === 'picture') && toks.some((t) => t === 'shows')) return src.slice(0, idx);
  }
  return src;
}

function findFlatJsonSpans(src) {
  const spans = [];
  for (let i = 0, open = -1; i < src.length; i += 1) {
    if (src[i] === '{') open = i;
    else if (src[i] === '}' && open !== -1) {
      spans.push({ start: open, end: i + 1, text: src.slice(open, i + 1) });
      open = -1;
    }
  }
  return spans;
}

function lastOf(answer) {
  if (answer && typeof answer === 'object') return answer;
  const last = findFlatJsonSpans(String(answer ?? '')).at(-1);
  try { return last ? JSON.parse(last.text) : null; } catch { return null; }
}

function extractQuotedSpans(text, pairs = [['"', '"'], ['“', '”']]) {
  const [s, out] = [String(text ?? ''), []];
  for (let i = 0; i < s.length; ) {
    const pair = pairs.find(([open]) => s.startsWith(open, i));
    const end = pair ? s.indexOf(pair[1], i + pair[0].length) : -1;
    if (!pair || end === -1) { i += 1; continue; }
    if (end > i + pair[0].length) out.push({ words: s.slice(i + pair[0].length, end), at: i });
    i = end + pair[1].length;
  }
  return out;
}

// ---- Page routing & unopened ways
const firstDoubleQuoted = (text = '') => {
  const q1 = text.indexOf('"');
  const q2 = q1 !== -1 ? text.indexOf('"', q1 + 1) : -1;
  return q1 !== -1 && q2 > q1 ? text.slice(q1 + 1, q2) : '';
};
const isControlMarked = (c) =>
  c?.marked === true || (c?.marked !== false && normalizeTokens(c?.now ?? '').some((t, i, a) => t === 'marked' && a[i - 1] !== 'not'));
const isLeadingOn = (one) => Boolean(one?.n && (one.kind === 'link' || one.leads) && !one.isBack && !one.leaves && !isControlMarked(one));

export const whereDone = (now, controls) => {
  const ways = controls.filter(isLeadingOn);
  return ways.length ? askWhere(plainly(now), ways.every(({ kind }) => kind === 'link')) : undefined;
};
export const linkIn = (answer, controls) => {
  const page = String(lastOf(answer)?.page ?? '').trim();
  return controls.find((one) => isLeadingOn(one) && [one.tag, String(one.n)].includes(page));
};
export const isElsewhere = (link) => reply.isElsewhere(link.tag ?? link.n, called(link));

const didClick = (past, one) => {
  const targetSaid = `click ${called(one)}`;
  return past.some(({ said, held, step }) => !held && (step?.on === one.n || String(said ?? '') === targetSaid || String(said ?? '').split(', ')[0] === targetSaid));
};

function hasScrollRoom(controls, dy) {
  return controls.some((c) => {
    if (dy < 0) return Boolean(c.moreAbove) || String(c.now ?? '').split(', ').some((p) => normalizeTokens(p).join('_') === 'more_above');
    return Boolean(c.moreBelow) || String(c.now ?? '').includes('more below (dy ');
  });
}

export function notHere(step, controls, past) {
  if ((step?.do !== 'done' && step?.do !== 'scroll') || step?.notFoundOnPage !== true) return undefined;
  if (step.do === 'done' && step?.targetGone === true) return undefined;
  if (step.do === 'scroll' && hasScrollRoom(controls, step.dy ?? 0)) return undefined;
  const [isDone, why] = [step.do === 'done', String(step?.why ?? '')];
  const names = Array.isArray(step?.missingTargets) && step.missingTargets.length
    ? step.missingTargets
    : extractQuotedSpans(why, QUOTE_PAIRS).map(({ words }) => words);
  const last = past.findLast(({ held }) => !held);
  if (isDone && normalizeTokens(last?.said ?? '')[0] === 'click' && names.includes(firstDoubleQuoted(last?.said))) return undefined;
  const before = stoodOn(names, past, controls);
  if (before) return { why: reply.wasBefore(isDone, before), key: before };
  const ways = controls.filter((one) => isLeadingOn(one) && one.name && !didClick(past, one) && controls.filter(({ n, name }) => n && name === one.name).length === 1);
  if (!ways.length || ways.length > MOST_WAYS) return undefined;
  const unopened = ways.map((one) => [called(one), one.tag ?? one.n]);
  return { why: reply.canBeElsewhere(isDone, unopened), key: isDone ? step.do : unopened.map(([way]) => way).join(', ') };
}

function isPlainKindClick(said = '') {
  if (normalizeTokens(said)[0] !== 'click') return false;
  const q = said.indexOf(' "');
  const kind = q > 6 ? said.slice(6, q) : '';
  return Boolean(kind && !kind.startsWith(' ') && !kind.endsWith(' ') && [...kind].every((c) => c === ' ' || isUnicodeLetter(c)));
}

export function stoodOn(names, past, controls) {
  const did = past.filter(({ held }) => !held);
  const wayIn = ({ said }) => controls.filter((one) => one.n && (one.kind === 'link' || one.leads) && said === `click ${called(one)}`);
  const openedNext = (one) => {
    const sToks = normalizeTokens(one?.said ?? '');
    if (wayIn(one).length || (sToks[0] === 'click' && sToks[1] === 'link')) return true;
    if (one?.outcome && asOutcomeIR(one.outcome).code === 'NAVIGATED') return true;
    const rToks = normalizeTokens(one?.result ?? '');
    return rToks.at(-2) === 'open' && rToks.at(-1) === 'now';
  };
  for (const name of names) {
    if (controls.some((one) => one.n && bare(one.name) === bare(name))) continue;
    const at = did.findLastIndex(({ said }) => isPlainKindClick(said) && firstDoubleQuoted(said) === name);
    const left = did.slice(at + 1).findLast(openedNext);
    const [way] = did.slice(0, Math.max(at, 0)).reverse().flatMap(wayIn);
    if (way && left && left.said !== `click ${called(way)}` && isLeadingOn(way)) return reply.stoodOn(name, way.tag ?? way.n, called(way));
  }
  return '';
}

// ---- Completion parts & unpressed Save buttons
export function partsIn(answer) {
  const parts = lastOf(answer)?.parts;
  return Array.isArray(parts) ? parts.map((p) => String(p).trim()).filter(Boolean) : [];
}
export const isMade = (now) => askMade(plainly(now));
export const whichIsTrue = (now) => askWhichIsTrue(plainly(now));
export const isUnmade = (answer) => lastOf(answer)?.done === false;
export const isSecond = (answer) => Number(lastOf(answer)?.true) === 2;
export const isMissing = (answer) => {
  const src = String(answer ?? '');
  const last = findFlatJsonSpans(src).at(-1);
  return reply.isMissing(collapseSpaces(last ? src.slice(0, last.start) : src));
};
export const isEachDone = (now, parts) => askEachDone(plainly(now), parts);
export function openIn(answer, parts) {
  const open = lastOf(answer)?.open;
  if (!Array.isArray(open)) return undefined;
  const numbers = [...new Set(open.map(Number))].filter((number) => parts[number - 1]);
  return numbers.length < parts.length ? numbers.map((number) => parts[number - 1]) : undefined;
}

export function notSaved(controls) {
  const one = controls.find(
    (each) =>
      each.n &&
      Boolean(each.unsavedSince) &&
      (each.keepsChanges === true || each.type === 'submit' || each.controlType === 'submit') &&
      !whatIsBig({ do: 'click', on: each.n }, [{ ...each, asks: undefined }]),
  );
  return one ? reply.notSaved(one.tag ?? one.n, called(one), one.unsavedSince) : '';
}

// ---- Dropdown click-to-type resolution
function parseDropdownText(raw) {
  const segments = String(raw ?? '').split('; ');
  if (segments.length < 2) return null;
  const cSep = segments[0].indexOf(': ');
  const oSep = segments[1].indexOf(': ');
  if (cSep <= 0 || oSep <= 0) return null;
  if (segments[0].slice(0, cSep).trim() !== 'chosen' || segments[1].slice(0, oSep).trim() !== 'options') return null;
  const chosen = segments[0].slice(cSep + 2);
  let optionsText = segments[1].slice(oSep + 2);
  const lastSpace = optionsText.lastIndexOf(' ');
  const prevSpace = lastSpace > 0 ? optionsText.lastIndexOf(' ', lastSpace - 1) : -1;
  const wordSpace = prevSpace > 0 ? optionsText.lastIndexOf(' ', prevSpace - 1) : -1;
  if (wordSpace > 0 && isAsciiDigits(optionsText.slice(prevSpace + 1, lastSpace))) {
    optionsText = optionsText.slice(0, wordSpace);
  }
  return { chosen, optionsText, options: optionsText.split(', ').filter(Boolean) };
}

export function parseDropdownState(control) {
  if (!control || control.kind !== 'dropdown') return null;
  const fromText = parseDropdownText(control.now) ?? parseDropdownText(control.value);
  if (!Array.isArray(control.options) || !control.options.length) return fromText;
  const options = control.options.map(String);
  const chosen = control.chosen !== undefined ? String(control.chosen) : (fromText ? fromText.chosen : String(control.value ?? ''));
  return { chosen, options, optionsText: options.join(', ') };
}

export function asChoice(step, controls) {
  const target = step?.do === 'click' && controls.find(({ n }) => n && n === step.on);
  if (target?.kind === 'dropdown' && typeof step?.selectedOption === 'string' && step.selectedOption) {
    return { do: 'type', on: step.on, text: step.selectedOption, why: step.why };
  }
  const state = parseDropdownState(target);
  if (!state?.optionsText) return step;
  const { chosen, options } = state;
  const trimPunct = (s) => (s.endsWith('.') || s.endsWith(',') ? s.slice(0, -1) : s);
  const inQuotes = extractQuotedSpans(String(step.why ?? ''), QUOTE_PAIRS)
    .map(({ words }) => trimPunct(words))
    .filter((words) => words !== chosen && options.includes(words));
  const named = [...new Set(inQuotes)];
  return named.length === 1 ? { do: 'type', on: step.on, text: named[0], why: step.why } : step;
}

// ---- Toggle, undo & already-set guards
const isThere = ({ at }, step) => at && Math.hypot(at[0] - step.x, at[1] - step.y) < 12;
function stepDidMutate(one) {
  if (one?.outcome) return asOutcomeIR(one.outcome).changed;
  if (one?.driverReceipt?.status) return one.driverReceipt.status === 'ok';
  const first = normalizeTokens(one?.result ?? '')[0] ?? '';
  return Boolean(first && first !== 'nothing' && first !== 'refused');
}

export function marksAt(past, step, said) {
  const did = past.filter(({ held }) => !held);
  const isHere = (one) => (isThere(one, step) || one.said === said) && stepDidMutate(one);
  const run = did.slice(did.findLastIndex((one) => !isHere(one)) + 1);
  return {
    isToggled: run.some((one, idx) => one.outcome?.reverted === true || normalizeTokens(one.result ?? '').slice(-5).join('_') === 'looks_as_it_was_before' || (idx > 1 && one.result === run[idx - 2].result && one.result !== run[idx - 1].result)),
    isOn: run.length % 2 === 1,
  };
}

function isWordIn(text, words) {
  if (!words) return false;
  const [src, lowSrc, lowWords] = [String(text ?? ''), String(text ?? '').toLowerCase(), String(words).toLowerCase()];
  for (let idx = lowSrc.indexOf(lowWords); idx !== -1; idx = lowSrc.indexOf(lowWords, idx + 1)) {
    if ((idx === 0 || !isWordGrapheme(src[idx - 1])) && !isWordGrapheme(src[idx + lowWords.length] ?? '')) return true;
  }
  return false;
}

export function wantsTwice(job) {
  if (job && typeof job === 'object') {
    return Boolean(job.allowRepeat || job.wantsTwice || Number(job.turnIntent?.requested_quantity ?? job.requestedQuantity ?? 1) >= 2);
  }
  return false;
}

function parseCellClick(said = '') {
  if (normalizeTokens(said).slice(0, 4).join('_') !== 'click_the_cell_in') return null;
  const rest = said.slice(18);
  const idx = rest.endsWith('")') ? rest.indexOf(' ("') : -1;
  return idx !== -1 ? { cell: rest.slice(0, idx), stood: rest.slice(idx + 3, -2) } : { cell: rest, stood: '' };
}

function extractNowSays(last) {
  if (last?.outcome?.currentValue) return String(last.outcome.currentValue);
  const res = String(last?.result ?? '');
  if (!res.endsWith('"')) return '';
  const qOpen = res.lastIndexOf(' "', res.length - 2);
  return qOpen !== -1 ? res.slice(qOpen + 2, -1) : '';
}

const hasSubstantiveLabel = (says = '') => Boolean(says && parseFiniteNumber(says) === null && [...says].some(isUnicodeLetter));

function isCalendarDaySaid(said = '') {
  const open = said.endsWith('")') ? said.lastIndexOf('("') + 2 : said.endsWith('"') ? said.lastIndexOf('"', said.length - 2) + 1 : 0;
  const numStr = open > 1 ? said.slice(open, said.endsWith('")') ? -2 : -1) : '';
  return Boolean(numStr && numStr.length <= 2 && isAsciiDigits(numStr) && (numStr.length === 1 || numStr[0] !== '0') && Number(numStr) <= 31);
}

const formatStateUndoWhy = (past, baseWhy) => {
  const repeats = past.slice(past.findLastIndex((p) => !p.held) + 1).filter((p) => String(p.result ?? '').startsWith(baseWhy)).length;
  return { isSure: false, why: repeats ? `${baseWhy} (${repeats + 1})` : baseWhy };
};

export function takesBack(past, step, said, job, target) {
  const last = past.findLast(({ held }) => !held);
  if (step?.do !== 'click' || !last || placeOf(last.said) !== placeOf(said) || wantsTwice(job)) return undefined;
  if (step.spot) return isThere(last, step) && normalizeTokens(last.result ?? '').slice(-4).join('_') === 'looks_different_there_now' ? { isSure: false, why: reply.DRAWING_TAKEN_BACK } : undefined;
  const parsedCell = parseCellClick(said);
  const [cell, stood, jobStr] = [parsedCell?.cell ?? '', parsedCell?.stood ?? '', typeof job === 'string' ? job : String(job?.text ?? job?.written ?? '')];
  const says = cell ? extractNowSays(last) : '';
  if (hasSubstantiveLabel(says) && isWordIn(jobStr, says) && !isWordIn(cell, says)) {
    const prevIdx = last.said.endsWith('")') ? last.said.lastIndexOf(' ("') : -1;
    const before = last?.outcome?.previousValue || (prevIdx !== -1 ? last.said.slice(prevIdx + 3, -2) : '');
    const isSure = stood === says && (!isWordIn(jobStr, before) || jobStr.toLowerCase().lastIndexOf(before.toLowerCase()) < jobStr.toLowerCase().lastIndexOf(says.toLowerCase()));
    return isStateUndoActive(past) ? formatStateUndoWhy(past, reply.saysItAlready(says)) : { isSure, why: reply.saysItAlready(says) };
  }
  const bToks = normalizeTokens(becameOf(last));
  const state = bToks[0] === 'is' && bToks[2] === 'now' && ['marked', 'on', 'open'].includes(bToks[1]) ? bToks[1] : undefined;
  if (!state) return undefined;
  const [isDay, kind] = [isCalendarDaySaid(said), target?.kind ?? ''];
  const isCell = Boolean(parsedCell);
  const isMark = state !== 'open' && !isDay && (isCell || ['item', 'checkbox', 'switch', 'radio'].includes(kind));
  const canUndoMark = state !== 'open' && (!isDay || normalizeTokens(said).some((t) => t === 'row')) && (isCell || ['item', 'checkbox', 'switch'].includes(kind));
  if (canUndoMark && canUndoToggle(past, placeOf(said), target)) return undefined;
  const baseWhy = reply.isAlready(state, kind === 'radio');
  return isStateUndoActive(past) ? formatStateUndoWhy(past, baseWhy) : { isSure: isMark, why: baseWhy };
}

export function saysAlready(step, said) {
  if (step?.constraint && step?.target) {
    const drop = step.target.kind === 'dropdown' ? parseDropdownState(step.target) : null;
    const ctrl = drop ? { ...step.target, value: drop.chosen, now: '' } : step.target;
    if (checkControlSatisfiesConstraint(ctrl, step.constraint).satisfied) {
      return reply.saysAlready(String(step.constraint.textValue || step.constraint.numberValue || ctrl.value || ''));
    }
  }
  const says = parseCellClick(said)?.stood ?? '';
  if (!hasSubstantiveLabel(says)) return '';
  const desired = String(step?.selectedOption ?? step?.desiredValue ?? '').trim();
  return desired && desired.toLowerCase() === says.toLowerCase() ? reply.saysAlready(says) : '';
}

export function hasAllThere(step, controls) {
  const target = controls.find(({ n }) => n && n === step?.on);
  const k = String(target?.kind ?? '').split(' ')[0];
  if (step?.do !== 'click' || !target || !['button', 'link', 'item'].includes(k)) return '';
  if (step?.alreadyComplete !== true || target.keepsChanges === true || whatIsBig(step, controls)) return '';
  return reply.hasAllThere(called(target));
}

export const TAKES_BACK = Object.freeze({
  test: (ctrl) => Boolean(ctrl && typeof ctrl === 'object' && (ctrl.undoes === true || ctrl.deletes === true)),
});

export function takesAway(step, controls, job) {
  const target = controls.find(({ n }) => n && n === step?.on);
  const owner = target?.of || target?.inCard?.title;
  if (step?.do !== 'click' || !owner || !job || !TAKES_BACK.test(target)) return '';
  const authorizedDelete = Boolean(job && typeof job === 'object' && job.turnIntent?.authorized_delete === true);
  return authorizedDelete ? '' : reply.takesAway(target.name, owner);
}

// ---- Page demands & done-check delegation
const prerequisiteReasonOf = (entry) =>
  entry?.outcome?.requiresPrerequisite === true ? String(entry.outcome.refusedReason ?? '') : '';

export function notTriedAgain(past) {
  const did = past.filter(({ held }) => !held);
  const at = did.findLastIndex((entry) => normalizeTokens(entry.said ?? '')[0] === 'click' && entry.outcome?.requiresPrerequisite === true);
  return at < 0 || did.slice(at + 1).some(({ said }) => placeOf(said) === placeOf(did[at].said))
    ? undefined
    : { place: placeOf(did[at].said), why: reply.notTriedAgain(did[at].said, prerequisiteReasonOf(did[at])) };
}

export function demanded(past, said) {
  const did = past.filter(({ held }) => !held);
  const at = did.findLastIndex((one) => placeOf(one.said) === placeOf(said));
  if (normalizeTokens(said)[0] !== 'click' || at < 0) return '';
  const entry = did[at];
  if (entry.outcome?.requiresPrerequisite !== true || entry.outcome?.retryable === true) return '';
  if (did.slice(at + 1).some((one) => !['scroll', 'wait'].includes(normalizeTokens(one.said ?? '')[0]))) return '';
  const times = past.filter(({ held, said: other, result }) => held && String(result ?? '').startsWith(reply.ANSWERED_WITH) && placeOf(other) === placeOf(said)).length;
  return times < 2 ? reply.demanded(prerequisiteReasonOf(entry)) : '';
}

export const { isStillOpen } = reply;
export function checkBeforeDone(job, controls) {
  const line = job.typed || job.written || '';
  const checked = (job.doneChecked ??= []);
  const hit = deterministicDoneCheck(job, controls, job.past, checked.filter((k) => k.startsWith(`${line}::`)).map((k) => k.slice(line.length + 2)), Boolean(job.unsaved));
  if (!hit) return null;
  checked.push(`${line}::${hit.key}`);
  if (hit.kind === 'suggest') return reply.pickSuggestion(hit.field, hit.suggestions);
  return hit.kind === 'apply'
    ? reply.applyChanges(hit.target.tag ?? hit.target.n, called(hit.target))
    : reply.missingFieldValue(hit.value, hit.target.tag ?? hit.target.n, called(hit.target));
}
export const shouldKeepSure = (job) => hasUnverifiedClauses(job.typed || job.written, job.past.slice(job.since));
