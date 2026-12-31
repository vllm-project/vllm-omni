// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the model reads as the result of a step that the page did not simply carry out. Where a step was carried out, the
// result comes from whatever has the tab.
import { normalizeTokens } from '../../lib/text.mjs';
import { reply } from '../../models/index.mjs';
import { offers } from './facts/finds.mjs';
import { aimed, called, told } from './steps.mjs';
import { contentOf, isBigWord, isMarked, signKey } from './words.mjs';

export const { CUT_OFF, NOT_KNOWN, NOT_THERE, NOT_TOLD, NOTHING_DONE, UNREADABLE, nobodyBy } = reply;

const MOST_UNUSED = 8;
const MOST_IN_VAIN = 5;
const MANY = 30;
export const [guardSurfaceOrCrossSiteStep, isSurfaceStep] = [() => undefined, () => false];

const cleanLabel = (s) =>
  String(s ?? '').replaceAll('“', "'").replaceAll('”', "'").replaceAll('"', "'").replaceAll('\r', ' ').replaceAll('\n', ' ').trim();

const isFilled = (one, past) => {
  const kind = String(one.kind ?? '');
  if (!kind.includes('field')) return false;
  if (contentOf(one)) return true;
  const intoSuffix = ['into', called(one)].join(' ');
  return past.some(({ said = '' }) => said.split(' ')[0] === 'type' && said.slice(-(intoSuffix.length + 1)) === ` ${intoSuffix}`);
};

function unused({ controls, past }, fixes) {
  const did = new Set(past.map(({ said }) => said));
  const isBigControl = (one) => {
    const kind = String(one.kind ?? '');
    return Boolean(fixes.strictSend && (one.asks === true || (kind.startsWith('button') && isBigWord(one.name || one.of || '', true))));
  };
  const left = controls.filter((one) => one.n && !did.has(told({ do: 'click', on: one.n }, controls, fixes)) && !isFilled(one, past) && !isBigControl(one));
  if (!left.length || left.length > MANY) return '';
  const some = left.slice(0, MOST_UNUSED).map(({ n, tag, kind, name, of }) => ({ letter: tag ?? n, kind, name, of }));
  return reply.notUsed(some, Math.max(0, left.length - MOST_UNUSED));
}

export function notListed(name, controls) {
  const key = signKey(name);
  const { length } = key ? controls.filter((one) => one.n && signKey(one.name) === key) : [];
  if (length) return reply.neededLetter(name, length);
  return reply.nothingCalled(name, controls[0]?.isClosed);
}

export const leaving = (target) => reply.leadsAway(called(target));
export const isAllDone = (about, fixes, isJudged) => reply.isAllDone(isJudged ? '' : unused(about, fixes));
export const isRestDone = (about, fixes) => reply.isRestDone(unused(about, fixes));

function reason(step, { controls, past }, fixes) {
  const target = aimed(controls, step);
  if (step.do !== 'click' || !target || !isMarked(target)) {
    const offered = fixes.finds ? offers({ things: controls, past, further: fixes.more, ref: ({ tag, n }) => tag ?? n }) : [];
    return offered.length ? reply.withOffers(offered.map(({ text }) => text)) : '';
  }
  const isOpen = normalizeTokens(target.place ?? '').join('_').includes('number_of_a_page');
  return reply.isMarkedAlready(target.kind, target.name, isOpen);
}

const isCellClickSaid = (s = '') => normalizeTokens(s).slice(0, 4).join('_') === 'click_the_cell_in' && s.endsWith('")');

export function placeOf(said) {
  const s = String(said ?? '');
  if (!isCellClickSaid(s)) return s;
  const at = s.indexOf(' ("', 18);
  return at >= 18 ? s.slice(0, at) : s;
}

export function becameOf({ said = '', result = '' }) {
  let cell = '';
  const toks = normalizeTokens(said);
  if (toks.join('_').includes('the_cell_in')) {
    const q1 = said.indexOf('"');
    const preWords = q1 > 0 ? said.slice(0, q1).trim().split(' ') : [];
    const axis = preWords.at(-1);
    if (axis === 'row' || axis === 'column') {
      const tail = said.slice(q1 - axis.length);
      const paren = tail.indexOf(' ("');
      const core = paren >= 0 ? tail.slice(0, paren) : tail;
      if (core.endsWith('"')) cell = core;
    }
  }
  if (cell) return result.split(`${cell} `)[1] ?? '';
  const col = result.indexOf(':');
  if (col >= 0) {
    const afterCol = result.slice(col + 1).trimStart();
    if (afterCol.split(' ')[0] === 'it') return afterCol.slice(3);
  }
  return '';
}

const isOnBecame = (w) => {
  const wk = normalizeTokens(w).join('_');
  return wk.startsWith('is_marked_now') || wk.startsWith('is_on_now') || wk.startsWith('is_open_now');
};
const isOffBecame = (w) => {
  const wk = normalizeTokens(w).join('_');
  return wk.startsWith('is_no_longer_marked') || wk.startsWith('is_off_now') || wk.startsWith('is_closed_now');
};

function cellOldValue(said = '') {
  if (!isCellClickSaid(said)) return undefined;
  const at = said.indexOf(' ("', 18);
  return at >= 18 ? said.slice(at + 3, -2) : undefined;
}

function isSwitched(past) {
  const [first, second] = past.slice(-2);
  if (!second) return false;
  const became = [first, second].map(becameOf);
  const [on, off] = [became.filter(isOnBecame).length, became.filter(isOffBecame).length];
  const before = cellOldValue(first.said);
  const revertedCell = before !== undefined && normalizeTokens(became[1]).slice(0, 2).join('_') === 'now_says' && became[1].includes(`"${before}"`);
  return (on === 1 && off === 1) || revertedCell || normalizeTokens(second.result ?? '').join('_').includes('looks_as_it_was_before');
}

function isRound(past, said) {
  const [into, back, ...again] = past.filter(({ held }) => !held).slice(-4);
  const isSame = (one, other) => one.said === other.said && one.result === other.result;
  return again.length === 2 && said === into.said && said !== back.said && isSame(into, again[0]) && isSame(back, again[1]);
}

function hasSeenAll(past, said) {
  const since = past.slice(past.findLastIndex((step) => normalizeTokens(step.said)[0] !== 'scroll') + 1);
  return since.some((step) => {
    const rk = normalizeTokens(step.result).join('_');
    return step.said === said && (rk.includes('the_end_is_reached') || rk.includes('the_top_is_reached'));
  });
}

export function refused(step, about, fixes) {
  const left = unused(about, fixes);
  const said = told(step, about.controls, fixes);
  const { WHY_REFUSED } = reply;
  const [why] = [
    [fixes.scrolled && hasSeenAll(about.past, said), WHY_REFUSED.seenAll],
    [isRound(about.past, said), WHY_REFUSED.round],
    [isSwitched(about.past), WHY_REFUSED.switched],
    [true, WHY_REFUSED.twice],
  ].flatMap(([isSo, words]) => (isSo ? [words] : []));
  return reply.refused(why, reason(step, about, fixes), left);
}

export const notAsked = ({ name, of }) => reply.deletesUnasked(name, of);
export const notAskedCommit = ({ name, of }) => reply.commitUnasked(name, of);
export const stoppedUnasked = (ctrl) => {
  const label = cleanLabel(typeof ctrl === 'string' ? ctrl : (ctrl?.name || ctrl?.of || ctrl?.kind || 'Submit')) || 'Submit';
  return `I stopped before “${label}”, because the job did not ask to submit it.`;
};
export const declinedBefore = ({ name, of }) => reply.declinedBefore(name, of);
export const notPressed = reply.checkedFirst;

const isRefused = ({ result = '', outcome }) => outcome?.code === 'REFUSED' || normalizeTokens(result)[0] === 'refused';
const isNoopResult = (r = '') => {
  const toks = normalizeTokens(r), rk = toks.join('_');
  return toks[0] === 'refused' || rk.startsWith('nothing_changed') || rk.startsWith('nothing_was_done');
};

export function isInVain(past, said, fixes) {
  const allowRoundReturn = Boolean(fixes?.relational && past.length >= 2 && isRefused(past.at(-1)) && !past.slice(0, -1).some((p) => p.said === said && isRefused(p)));
  if ((fixes.scrolled && hasSeenAll(past, said)) || (!allowRoundReturn && isRound(past, said))) return true;
  if (past.length < 2 || isRefused(past.at(-1))) return false;
  if (!past.slice(-2).every((step) => placeOf(step.said) === placeOf(said))) return false;
  return isSwitched(past) || past.slice(-2).every(({ result }) => isNoopResult(result));
}

export function isStuck(past, said) {
  const isSame = (step) => placeOf(step.said) === placeOf(said);
  const since = past.findLastIndex((step) => !isSame(step) && !step.held && normalizeTokens(step.result)[0] !== 'nothing');
  return !isSwitched(past) && past.slice(since + 1).some((step) => isSame(step) && isRefused(step));
}

export const isLost = (past) =>
  past.length >= MOST_IN_VAIN &&
  past.slice(-MOST_IN_VAIN).every(({ result = '' }) => {
    const toks = normalizeTokens(result), rk = toks.join('_');
    return toks[0] === 'nothing' || toks[0] === 'refused' || rk.startsWith('not_pressed') || rk.startsWith('not_told') || result === UNREADABLE;
  });
