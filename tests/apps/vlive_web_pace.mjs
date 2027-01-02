// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { timeAfter } from '../../apps/vlive/web/tasks/squares/decider.mjs';

for (const words of ['No, um…', 'No, um..', 'The blue one,', 'And then –', '点红色的，', 'Wait:', 'First;', { unfinished: true }]) {
  test(`“${typeof words === 'string' ? words : 'unfinished'}” can not be the end`, () => assert.equal(timeAfter(words), 2000));
}

for (const words of ['Click the red square once.', 'Now the other', 'Turn it on.', 'Click it 12 times', 'Click the one I am pointing to.', 'Keep going.', 'Klick das rote Quadrat an.', 'Stop!', '点击蓝色方块。', '', { unfinished: false }]) {
  test(`“${typeof words === 'string' ? words : 'finished'}” can be the end`, () => assert.equal(timeAfter(words), 0));
}

test('without the words a click comes when it normally does', () => assert.equal(timeAfter(undefined), 500));
