// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { correctedWish } from '../../apps/vlive/web/tasks/squares/words.mjs';

const [AGAIN, SAME, CLICKS, NAMED, OTHER, UNSURE] = [
  'same_square_again', 'same_on_new_square', 'clicks_on_pointed_square', 'named_square', 'something_else', 'not_sure',
];

// Zero-wordlist structured wish reconciliation: raw strings preserve the model wish across all languages,
// while structured `{ denied, refused, repeatsOnly, correctedWish }` envelopes refine the wish deterministically.
for (const [why, wish, right, inputs, earlier = [true, false]] of [
  ['raw utterances in any language preserve the model wish without English wordlists', CLICKS, CLICKS, [
    'This here, five.', 'Dieses hier, fünf Mal.', '这个，点五下。', 'Celui-ci, cinq fois.',
  ]],
  ['raw non-request utterances stay something_else', OTHER, OTHER, [
    'That guy.', 'Here, hold my coffee.', 'See this one?', 'Dieses hier, fünf Mal.',
  ]],
  ['structured denied or refused envelope clears wish to something_else', CLICKS, OTHER, [
    { text: 'Not this one.', denied: true }, { text: 'Give that one a miss.', refused: true },
  ]],
  ['structured denied envelope clears uncertain wish to something_else', UNSURE, OTHER, [
    { text: 'Cut it out, would you.', denied: true },
  ]],
  ['structured repeatsOnly envelope maps same_on_new_square to same_square_again after earlier request', SAME, AGAIN, [
    { text: 'Same thing there one more time.', repeatsOnly: true },
  ], [true]],
  ['structured repeatsOnly without earlier request preserves model wish', SAME, SAME, [
    { text: 'Same thing there one more time.', repeatsOnly: true },
  ], [false]],
  ['structured correctedWish maps to valid target wish', OTHER, CLICKS, [
    { text: 'This here, five.', correctedWish: CLICKS },
  ]],
  ['invalid structured correctedWish falls back to model wish', NAMED, NAMED, [
    { text: 'The bottom one.', correctedWish: 'unknown_wish' },
  ]],
  ['no words or undefined wish stays unchanged', undefined, undefined, ['', 'Hm.']],
]) {
  test(`${why}: ${wish} -> ${right}`, () => {
    for (const last of earlier) {
      const wrong = inputs.map((heard) => [heard, correctedWish(heard, wish, last)]).filter(([, now]) => now !== right);
      assert.deepEqual(wrong, [], last ? 'after an earlier request' : 'without an earlier request');
    }
  });
}
