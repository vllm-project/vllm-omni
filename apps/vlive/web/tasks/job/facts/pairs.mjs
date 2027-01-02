// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// For “Select words similar to old, large and click Submit”: which box belongs to which word.
// Zero-regex implementation using ValueConstraint state checks and Intl.Segmenter token normalization.
import { checkControlSatisfiesConstraint } from '../../../models/contracts.mjs';
import { bare, containsTokenSequence, normalizeTokens } from '../../../lib/text.mjs';
import { askPairs, tell } from '../../../models/index.mjs';
import { wordsOf } from './finds.mjs';

const CLICK_VERBS = new Set(['click', 'press', 'hit']);
const TRIM_CHARS = new Set([' ', '\t', '\r', '"', "'", '“', '”', '「', '」', '«', '»', '*', '.']);

function isBinaryCheckbox(control) {
  if (control?.kind !== 'checkbox' || !control?.name) return false;
  if (typeof control.checked === 'boolean') return true;
  const first = normalizeTokens(control.now ?? '')[0];
  return first === 'on' || first === 'off';
}

const boxesIn = (controls) => controls.filter(isBinaryCheckbox);
const isBoxOn = (box) => checkControlSatisfiesConstraint(box, { kind: 'option', selected: true }).satisfied;

function stripSide(raw, stripListPrefix = false) {
  let s = String(raw ?? '').trim();
  if (stripListPrefix) {
    let i = 0;
    while (i < s.length && (s[i] === ' ' || s[i] === '\t' || s[i] === '-' || s[i] === '*' || s[i] === '•' || s[i] === '.' || (s[i] >= '0' && s[i] <= '9'))) {
      i += 1;
    }
    s = s.slice(i);
  }
  let a = 0;
  let b = s.length;
  while (a < b && TRIM_CHARS.has(s[a])) a += 1;
  while (b > a && TRIM_CHARS.has(s[b - 1])) b -= 1;
  return s.slice(a, b);
}

function extractAnswerPairs(answer) {
  if (answer && typeof answer === 'object' && Array.isArray(answer.pairs)) {
    return answer.pairs.map((p) => (Array.isArray(p) ? [String(p[0] ?? ''), String(p[1] ?? '')] : [String(p?.word ?? ''), String(p?.box ?? '')]));
  }
  const text = String(answer ?? '').trim();
  if (text.startsWith('{')) {
    try {
      const parsed = JSON.parse(text);
      if (Array.isArray(parsed?.pairs)) return extractAnswerPairs(parsed);
    } catch {
      // Fall through to line parsing.
    }
  }
  const marker = ' is similar to ';
  const found = [];
  for (const rawLine of String(answer ?? '').split('\n')) {
    const low = rawLine.toLowerCase();
    const idx = low.indexOf(marker);
    if (idx === -1) continue;
    const one = stripSide(rawLine.slice(0, idx), true);
    const other = stripSide(rawLine.slice(idx + marker.length), false);
    if (one && other) found.push([one, other]);
  }
  return found;
}

function isNamedActionButton(job, control) {
  if (control?.kind !== 'button' || !control?.n || !control?.name) return false;
  const jobStr = typeof job === 'object' ? String(job?.written ?? job?.typed ?? '') : String(job ?? '');
  if (control.type === 'submit' && containsTokenSequence(jobStr, control.name)) return true;
  const jobTokens = normalizeTokens(jobStr);
  const nameTokens = normalizeTokens(control.name);
  if (!nameTokens.length || nameTokens.length >= jobTokens.length) return false;
  for (let i = 1; i <= jobTokens.length - nameTokens.length; i += 1) {
    if (!CLICK_VERBS.has(jobTokens[i - 1])) continue;
    if (nameTokens.every((tok, k) => jobTokens[i + k] === tok)) return true;
  }
  return false;
}

// The question, or undefined for any other job or page.
export function pairing(job, controls) {
  const [words, boxes] = [wordsOf(job) ?? [], boxesIn(controls)];
  if (!words.length || boxes.length < 2) return undefined;
  return askPairs(
    words,
    boxes.map(({ name }) => name),
  );
}

// The answer as [word, box] pairs. It counts only if every word has a box of its own that is really there, and a word that is a
// box itself stands for itself. Otherwise null.
export function pairsIn(answer, job, controls) {
  const [words, boxes] = [wordsOf(job) ?? [], boxesIn(controls).map(({ name }) => name)];
  const same = (list, word) => list.find((one) => bare(one) === bare(word));
  const pairs = new Map();
  for (const [one, other] of extractAnswerPairs(answer)) {
    const [word, box] =
      [
        [one, other],
        [other, one],
      ]
        .map(([a, b]) => [same(words, a), same(boxes, b)])
        .find(([a, b]) => a && b) ?? [];
    if (!word || pairs.has(word) || (same(boxes, word) ?? box) !== box) return null;
    pairs.set(word, box);
  }
  const isWhole = pairs.size === words.length && new Set(pairs.values()).size === words.length;
  return words.length && isWhole ? words.map((word) => [word, pairs.get(word)]) : null;
}

// What of it is still to be done, or null if the boxes of the answer aren't on this page.
export function pairsLeft(pairs, { job, things, ref }) {
  const boxes = boxesIn(things);
  const found = (pairs ?? []).map(([word, name]) => [word, boxes.find((box) => box.name === name)]);
  if (!found.length || found.some(([, box]) => !box)) return null;
  const at = (one) => [one.name, ref(one)];
  const missing = found.map(([, box]) => box).filter((box) => !isBoxOn(box));
  const extra = boxes.filter((box) => isBoxOn(box) && !found.some(([, one]) => one === box));
  const last = things.find((one) => isNamedActionButton(job, one));
  const said = found.map(([word, box]) => [word, at(box)]);
  return { text: tell.similarSaid(said, missing.map(at), extra.map(at), last && at(last)), differs: missing.length + extra.length > 0 };
}
