// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist deterministic DOM-vs-job page check & structured facts (`fixes.domCheck`).
import { isCommitControl } from '../../lib/observation_store.mjs';
import { bare, normalizeTokens } from '../../lib/text.mjs';
import { aimed } from './steps.mjs';

const CHECKED_SET = new Set(['on', 'checked', 'selected', 'marked']);

const pad = (s) => ` ${bare(s)} `;
const hasCase = (s) => String(s ?? '') !== String(s ?? '').toLowerCase();
const named = (job, title) => {
  const [rawJob, rawTitle] = [String(job ?? ''), String(title ?? '').trim()];
  if (!bare(rawTitle)) return false;
  if (hasCase(rawJob) && hasCase(rawTitle) && !rawJob.includes(rawTitle)) return false;
  return pad(rawJob).includes(pad(rawTitle));
};
const isChecked = (c) => {
  if (c?.checked === true || c?.marked === true) return true;
  if (c?.checked === false || c?.marked === false) return false;
  const toks = normalizeTokens(c?.now ?? '');
  return toks.some((t, i) => CHECKED_SET.has(t) && toks[i - 1] !== 'not');
};
const isFinishingTarget = (target, boxes) =>
  Boolean(target && !boxes.has(target) && (isCommitControl(target) || (target.kind === 'button' && !target.opens)));
const listNames = (items) => items.map((c) => `"${c.name}"`).join(', ');
const whereOf = (x) => (x.out === 'below' ? 'further down' : x.out === 'above' ? 'further up' : 'in sight');
const isUnicodeLetter = (ch) => Boolean(ch) && ch.toLowerCase() !== ch.toUpperCase();
const isUnicodeUpper = (ch) => Boolean(ch) && ch === ch.toUpperCase() && ch !== ch.toLowerCase();

export function domCheckStep(jobText, controls, step) {
  if (!jobText || !controls?.length || !step) return null;
  const boxes = new Set(controls.filter((c) => c.n && (c.kind === 'checkbox' || c.kind === 'option') && bare(c.name)));
  if (boxes.size < 2) return null;
  const asked = [...boxes].filter((c) => named(jobText, c.name));
  if (!asked.length) return null;
  const askedSet = new Set(asked);
  const missing = asked.filter((c) => !isChecked(c));
  const target = aimed(controls, step);

  if (step.do === 'click' && target) {
    if (boxes.has(target)) {
      if (!askedSet.has(target) && !isChecked(target)) {
        return { why: 'not_asked', result: `not pressed: "${target.name}" is not asked for in the job.${missing.length ? ` Still need ${listNames(missing)}.` : ''}` };
      }
      if (askedSet.has(target) && isChecked(target)) {
        return { why: 'takes_back', result: `not pressed: "${target.name}" is already checked, another click would uncheck it.` };
      }
    }
    if (isFinishingTarget(target, boxes) && missing.length) {
      return { why: 'not_done', result: `not pressed: still need ${listNames(missing)} before "${target.name}".` };
    }
  }
  if (step.do === 'scroll' && missing.length) {
    const dirs = [...new Set(missing.map((c) => c.out || 'here'))];
    if (dirs.length === 1 && ((dirs[0] === 'above' && step.dy > 0) || (dirs[0] === 'below' && step.dy < 0))) {
      const opposite = dirs[0] === 'above' ? 'above, not below' : 'below, not above';
      return { why: 'scrolls_away', result: `refused: remaining needed items (${listNames(missing)}) are ${opposite}.` };
    }
  }
  return null;
}

function extractQuotedAndCapitalized(src) {
  const quoted = [];
  for (let i = src.indexOf('"'); i >= 0;) {
    const end = src.indexOf('"', i + 1);
    if (end < 0) break;
    if (end > i + 1) quoted.push(src.slice(i + 1, end));
    i = src.indexOf('"', end + 1);
  }
  const caps = [];
  for (let i = 2; i < src.length; i += 1) {
    const prev2 = src[i - 2];
    if (src[i - 1] === ' ' && ((prev2 >= 'a' && prev2 <= 'z') || prev2 === ',' || prev2 === ':') && isUnicodeUpper(src[i])) {
      let [p, endRun] = [i, i];
      while (p < src.length && isUnicodeUpper(src[p])) {
        let q = p + 1;
        while (q < src.length && (isUnicodeLetter(src[q]) || src[q] === "'" || src[q] === '-')) q += 1;
        if (q < p + 2) break;
        endRun = q;
        if (src[q] === ' ' && isUnicodeUpper(src[q + 1] ?? '')) p = q + 1;
        else break;
      }
      if (endRun > i) {
        caps.push(src.slice(i, endRun));
        i = endRun;
      }
    }
  }
  return [...new Set([...quoted, ...caps])];
}

export function structuredPageFacts({ job, controls, past = [] }) {
  const things = (controls ?? []).filter((x) => x.kind !== 'scroll area');
  const wanted = extractQuotedAndCapitalized(String(job ?? '')).map((word) => {
    const w = bare(word);
    const found = things.filter((x) => bare(x.name) === w || pad(x.name).includes(` ${w} `));
    return {
      word,
      where: found.length ? [...new Set(found.map(whereOf))].join(' and ') : 'not found on this page',
      things: found.slice(0, 12).map((x) => ({ kind: x.kind, name: x.name, where: whereOf(x), ...(x.n && { n: x.n }) })),
    };
  });
  return { wanted, last: past.at(-1) ?? null };
}

export function formatDomFacts({ job, controls, past = [] }) {
  const { wanted } = structuredPageFacts({ job, controls, past });
  return wanted.length ? [`DOM locations: ${wanted.map(({ word, where }) => `"${word}" is ${where}`).join('; ')}.`] : [];
}
