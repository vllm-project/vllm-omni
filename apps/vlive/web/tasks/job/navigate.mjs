// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist deterministic navigation-first grounding (`navigateFirst`): scores unopened links/tabs using
// Unicode word segmentation and page-local IDF scent (Pirolli & Card), breaks duplicate-link ties cleanly, and prevents premature start-page answers.
import { detectWritingScripts, isWordGrapheme, normalizeTokens, segmentWords } from '../../lib/text.mjs';
import { reply } from '../../models/index.mjs';
import { called } from './steps.mjs';
import { bare, isMarked, unquoted } from './words.mjs';

const EDIT_KINDS = ['dropdown', 'checkbox', 'radio', 'slider'];
const isAsciiDigit = (c) => c >= '0' && c <= '9';

function hasUnspacedScript(text) {
  const scripts = detectWritingScripts(text);
  return scripts.has('Han') || scripts.has('Hiragana') || scripts.has('Katakana') || scripts.has('Thai');
}

const isInteractiveNav = ({ kind, n, leads, opens, isBack, leaves }) =>
  Boolean(n) && (kind === 'link' || Boolean(leads) || Boolean(opens)) && !isBack && !leaves;
const isNavControl = (one) => isInteractiveNav(one) && !isMarked(one);
export const hasNavLinks = (controls) => controls.filter(isNavControl).length >= 2;

export function stemEn(word) {
  return normalizeTokens(word)[0] ?? String(word ?? '').toLowerCase();
}

export function tokensOf(text) {
  const raw = String(text ?? '');
  const out = new Set();
  for (const w of segmentWords(raw)) {
    const norm = normalizeTokens(w)[0] ?? '';
    if (!norm) continue;
    if (hasUnspacedScript(w) && norm.length >= 2) out.add(norm);
    else if (norm.length >= 3) out.add(norm);
  }
  if (hasUnspacedScript(raw)) {
    const glyphs = [...raw].filter(isWordGrapheme);
    for (let i = 0; i + 1 < glyphs.length; i += 1) {
      if (hasUnspacedScript(glyphs[i]) && hasUnspacedScript(glyphs[i + 1])) {
        out.add((glyphs[i] + glyphs[i + 1]).toLowerCase());
      }
    }
  }
  return out;
}

function idfTable(controls) {
  const df = new Map();
  const total = Math.max(1, controls.length);
  for (const one of controls) for (const tok of tokensOf(`${one.name ?? ''} ${one.of ?? ''}`)) df.set(tok, (df.get(tok) ?? 0) + 1);
  return (tok) => Math.log(1 + total / (df.get(tok) ?? 1));
}

const isActionCommitControl = (c) =>
  c?.asks === true || c?.sends === true || c?.deletes === true || c?.type === 'submit' || c?.controlType === 'submit' || c?.formMethod === 'post';

function matchScore(cleanJob, jobTokens, control, idf) {
  const label = control.name?.trim() ?? '';
  if (!label || isActionCommitControl(control)) return 0;
  const isNav = control.kind === 'link' || Boolean(control.leads) || Boolean(control.opens);
  const lTokens = tokensOf(label);
  const shared = [...lTokens].filter((t) => jobTokens.has(t));
  const scent = shared.reduce((sum, t) => sum + idf(t), 0);
  const labelBare = bare(label);
  const unspaced = hasUnspacedScript(label);
  if ((unspaced && label.length >= 2 && cleanJob.includes(label)) || (!unspaced && labelBare.length >= 4 && ` ${bare(cleanJob)} `.includes(` ${labelBare} `))) {
    return (isNav ? 4 : 2) + scent;
  }
  if (shared.length >= 2 || (shared.length === 1 && !unspaced && lTokens.size <= 2 && isNav)) return (isNav ? 2 : 1) + scent;
  return 0;
}

const wasClicked = (past, one) => {
  const targetSaid = `click ${called(one)}`;
  return past.some((p) => !p.held && (p.step?.on === one.n || String(p.said ?? '') === targetSaid || String(p.said ?? '').split(', ')[0] === targetSaid));
};

const isEditControlKind = (kind = '') => {
  const s = String(kind);
  return s.split(' ').at(-1) === 'field' || EDIT_KINDS.includes(s);
};

function alreadyOnTarget(cleanJob, jobTokens, controls, idf) {
  if (controls.some((one) => isInteractiveNav(one) && isMarked(one) && matchScore(cleanJob, jobTokens, one, idf) >= 4)) return true;
  const hasDetail = controls.some(({ n, kind, name, full }) => {
    if (n || kind !== 'text') return false;
    const text = full ?? name ?? '';
    if (text.length < (hasUnspacedScript(text) ? 25 : 60)) return false;
    return [...tokensOf(text)].filter((t) => jobTokens.has(t)).length >= 2;
  });
  if (hasDetail) return true;
  const fields = controls.filter(({ n, kind }) => n && isEditControlKind(kind));
  return fields.length >= 2 && fields.some(({ name }) => [...tokensOf(name)].some((t) => jobTokens.has(t)));
}

const rawJobString = (job) => (typeof job === 'string' ? job : String(job?.written ?? job?.typed ?? job?.asSaid ?? ''));

export function navTargetIn(jobText, controls, past = []) {
  const cleanJob = unquoted(rawJobString(jobText));
  if (!cleanJob.trim()) return null;
  const jobTokens = tokensOf(cleanJob);
  const idf = idfTable(controls);
  if (alreadyOnTarget(cleanJob, jobTokens, controls, idf)) return null;
  const candidates = controls
    .filter((one) => isNavControl(one) && !wasClicked(past, one))
    .map((one) => ({ one, key: bare(one.name || one.of), score: matchScore(cleanJob, jobTokens, one, idf) }))
    .filter(({ score }) => score >= 2.5)
    .sort((a, b) => b.score - a.score);
  if (!candidates.length) return null;
  if (candidates.length > 1 && Math.abs(candidates[0].score - candidates[1].score) < 1e-6 && candidates[0].key !== candidates[1].key) return null;
  return candidates[0].one;
}

export function shouldAskWhere(jobText, controls, past = []) {
  const cleanJob = unquoted(rawJobString(jobText));
  if (!cleanJob.trim()) return false;
  const jobTokens = tokensOf(cleanJob);
  const idf = idfTable(controls);
  if (alreadyOnTarget(cleanJob, jobTokens, controls, idf) || navTargetIn(jobText, controls, past)) return false;
  return controls.some((one) => isNavControl(one) && (one.kind === 'link' || one.leads));
}

const noActionYet = (past) =>
  past.every((p) => {
    const first = normalizeTokens(p.said ?? '')[0] ?? '';
    return Boolean(p.held || p.step?.do === 'scroll' || p.step?.do === 'wait' || first === 'scroll' || first === 'wait');
  });

export function navHintFor(jobText, controls, past) {
  const target = noActionYet(past) && jobText ? navTargetIn(jobText, controls, past) : null;
  return target ? reply.openTargetHint(target.tag ?? target.n, called(target)) : '';
}

function hasClockTime(text) {
  const s = String(text ?? '');
  for (let i = 0; i < s.length; i += 1) {
    if (!isAsciiDigit(s[i])) continue;
    let j = i;
    while (j < s.length && isAsciiDigit(s[j])) j += 1;
    const dLen = j - i;
    if ((dLen === 1 || dLen === 2) && (s[j] === ':' || s[j] === '：') && isAsciiDigit(s[j + 1] ?? '') && isAsciiDigit(s[j + 2] ?? '')) {
      return true;
    }
    i = j - 1;
  }
  return false;
}

export function earlyTellRedirect(jobText, controls, past, toldText) {
  const target = navTargetIn(jobText, controls, past);
  if (!target) return null;
  if (hasClockTime(toldText) && bare(toldText ?? '').includes(bare(target.name))) return null;
  return { target, letter: target.tag ?? target.n, label: called(target) };
}
