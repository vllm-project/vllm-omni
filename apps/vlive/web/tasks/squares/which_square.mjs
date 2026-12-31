// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { plain } from '../../lib/text.mjs';
import { nicknamed, question } from '../../models/index.mjs';
import { correctedWish, otherWishes } from './words.mjs';

const POINTING = ['same_on_new_square', 'clicks_on_pointed_square'];

// What the user wishes from structured pointing output. Pointing wishes apply only when the pointer is over a square.
export function sortedWish({ heard, wish, colourNamed = false, ...more } = {}, { last, mouse, wordRule } = {}) {
  const heardText = typeof heard === 'object' ? String(heard?.text ?? '') : String(heard ?? '');
  if (!wish || !plain(heardText) || colourNamed === true) return null;
  if (!wordRule) return wish;
  const envelope = heard && typeof heard === 'object' ? { ...more, ...heard } : (Object.keys(more).length ? { text: heardText, ...more } : heard);
  const corrected = correctedWish(envelope, wish, last);
  return !mouse && POINTING.includes(corrected) && !POINTING.includes(wish) ? wish : corrected;
}

// The square that the words mean, if they say so, and whether the number of the last request counts again.
// Words that point go to the square under the mouse, and without an earlier request the mouse is the only clue.
// Otherwise the mouse counts for nothing. A named square is for the model, which sees the screen.
export function meaning(wish, { last, mouse } = {}) {
  const again = wish === 'same_square_again';
  if (POINTING.includes(wish) || (again && !last)) {
    if (!mouse) return { square: null, pointed: false, repeats: last ? 'which' : 'leave' };
    return { square: mouse, pointed: true, repeats: last && wish === 'same_on_new_square' ? 'again' : 'leave' };
  }
  if (again) return { square: last.colour, pointed: false, repeats: 'again' };
  return { square: null, pointed: false, repeats: last && wish === 'not_sure' ? 'ask' : 'leave' };
}

const others = (heard, wish, clues) =>
  wish && clues?.wordRule && clues?.mouse ? otherWishes(heard, wish, clues) : {};

// Null unless an answer can change something.
export function secondQuestion(model, heard, wish, clues) {
  const text = typeof heard === 'object' ? String(heard?.text ?? '') : String(heard ?? '');
  return Object.keys(others(heard, wish, clues)).length ? question(model, nicknamed(text, clues)) : null;
}

export function secondWish(answer, heard, wish, clues) {
  return others(heard, wish, clues)[plain(String(answer ?? ''))] ?? wish;
}
