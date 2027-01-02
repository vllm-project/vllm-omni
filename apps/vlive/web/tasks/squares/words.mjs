// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Language-agnostic structured wish reconciliation for the squares pointing & repetition task (zero regexes, zero natural-language word lists).
import { plain } from '../../lib/text.mjs';

const QUESTION_MARKS = '?？؟¿;՞';
const VALID_WISHES = new Set([
  'clicks_on_pointed_square',
  'same_on_new_square',
  'same_square_again',
  'named_square',
  'not_sure',
  'something_else',
]);
const ASK_KINDS = new Set(['click', 'number', 'no_end']);
const AMBIGUOUS_WISHES = new Set(['something_else', 'not_sure', 'named_square']);

export function correctedWish(heard, wish, last) {
  if (heard && typeof heard === 'object') {
    if (heard.denied === true || heard.refused === true) return 'something_else';
    if (last && wish === 'same_on_new_square' && heard.repeatsOnly === true) return 'same_square_again';
    if (typeof heard.correctedWish === 'string' && VALID_WISHES.has(heard.correctedWish)) return heard.correctedWish;
  }
  return wish;
}

export function otherWishes(heard, wish, { last, kind } = {}) {
  if (kind === 'stop') return {};
  if (heard && typeof heard === 'object') {
    if (heard.denied === true || heard.refused === true) return {};
    if (heard.candidates && typeof heard.candidates === 'object') return { ...heard.candidates };
  }
  const text = String(typeof heard === 'object' ? (heard?.text ?? '') : (heard ?? '')).trim();
  if (!text || !plain(text) || QUESTION_MARKS.includes(text.at(-1))) return {};
  if (!ASK_KINDS.has(kind) || !AMBIGUOUS_WISHES.has(wish) || wish === 'named_square') return {};
  return {
    this: 'clicks_on_pointed_square',
    ...(last && { again: 'same_square_again' }),
  };
}

export const clicks = (times, more = '') => `${times} ${more}click${times === 1 ? '' : 's'}`;
