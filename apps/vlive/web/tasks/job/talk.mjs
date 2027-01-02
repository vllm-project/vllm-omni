// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Language-agnostic prosodic/punctuation clause-completeness & TurnIntent back-reference checks (zero natural-language word lists, zero regexes).
import { goesOn, withoutShortForms } from '../../lib/text.mjs';
import { isIncompleteClause, speakerGate } from '../../runtime/speaker_gate.mjs';

export { goesOn };

const CONTINUATION_TAILS = new Set(['…', ',', '，', '、', ':', '：', '—', '–', '(', '[']);
const QUOTE_PAIRS = [['"', '"'], ['“', '”'], ['「', '」'], ['『', '』'], ['《', '》'], ['«', '»']];

function hasUnclosedQuote(src) {
  let i = 0;
  while (i < src.length) {
    const pair = QUOTE_PAIRS.find(([open]) => src.startsWith(open, i));
    if (!pair) { i += 1; continue; }
    const close = src.indexOf(pair[1], i + pair[0].length);
    if (close === -1) return true;
    i = close + pair[1].length;
  }
  return false;
}

export function hasTrailingContinuationPunct(text) {
  const s = withoutShortForms(String(text ?? '')).trim();
  if (!s) return false;
  if (s.endsWith('..') || CONTINUATION_TAILS.has(s.at(-1))) return true;
  return hasUnclosedQuote(s);
}

export const isUnfinished = (job, patient = speakerGate.mode === 'patient') =>
  hasTrailingContinuationPunct(job) || (Boolean(patient) && isIncompleteClause(job));

export function pointsBack(job) {
  if (!job || typeof job !== 'object') return false;
  const ti = job.turnIntent ?? job.intentIr?.turnIntent ?? job;
  return Boolean(ti?.references_prior_turn === true || ti?.continuation === true);
}
