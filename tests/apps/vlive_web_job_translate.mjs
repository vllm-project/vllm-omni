// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { saysFirstPrefix } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import {
  acceptTranslatedStep,
  extractPageMessage,
  isBigAction,
  shouldRetryWithSaysFirst,
  takesUp,
} from '../../apps/vlive/web/tasks/job/translate.mjs';

const thing = (n, kind, name, more = {}) => ({
  n,
  tag: ' ABCDEF'[n],
  id: n,
  kind,
  name,
  of: '',
  now: '',
  value: '',
  place: '',
  out: '',
  x: 100,
  y: 60 * n,
  w: 60,
  h: 30,
  ...more,
});

test('extractPageMessage finds explicit page messages, newly appeared notices, and custom refusals while skipping standard results', () => {
  assert.equal(extractPageMessage([]), '');
  assert.equal(extractPageMessage([{ said: 'click A', result: 'nothing changed', held: false }]), '');
  assert.equal(extractPageMessage([{ said: 'click A', result: 'the page says: "Code expired"', held: true }]), '');
  assert.equal(extractPageMessage([{ said: 'click A', result: 'the page says: "503 GET /menu — full reload needed"', held: false }]), '503 GET /menu — full reload needed');
  assert.equal(extractPageMessage([{ said: 'click A', result: 'the page changed; in sight now: "422 Code ungültig — bitte neu eingeben"', held: false }]), '422 Code ungültig — bitte neu eingeben');
  assert.equal(extractPageMessage([{ said: 'type "Oslo" into "From"', result: 'the page changed: in sight now: "Oslo, Norway"', held: false }]), '');
  // Ordinary >=18-char inbox/cart items scrolling into sight after a delete must NOT be mistaken for error notices.
  assert.equal(
    extractPageMessage([{ said: 'click "Delete"', result: 'the page changed: in sight now: "会员日：全场八折 - 帐篷、睡袋和炉具都有折扣，只限本周末。"', held: false }]),
    '',
  );
  assert.equal(
    extractPageMessage([{ said: 'click "Remove"', result: 'the page changed: in sight now: "Blue Slippers — Size 9 — $24.00"', held: false }]),
    '',
  );
  assert.equal(extractPageMessage([{ said: 'click A', result: 'nothing was done: it is no longer on the page', held: false }]), '');
  assert.equal(
    extractPageMessage([{ said: 'click "People"', result: 'nothing was done: a slider only takes a number. Use "type" with the number as the text', held: false }]),
    '',
  );
  assert.equal(extractPageMessage([{ said: 'type "hi" into A', result: 'nothing was done: nobody can type into a button', held: false }]), '');
  assert.equal(extractPageMessage([{ said: 'click A', result: 'nothing was done: max_qty: 6 -> 3', held: false }]), 'max_qty: 6 -> 3');
});

test('saysFirstPrefix sanitizes inner double quotes so quoted link/button names never corrupt prompt syntax', () => {
  assert.equal(
    saysFirstPrefix('Click the link "urna" and open "Menu"'),
    `The job is "Click the link 'urna' and open 'Menu'", and the page says that `,
  );
});

test('takesUp detects overlooked vs acknowledged English, Unicode/accented, and CJK page messages', () => {
  const ctx = { job: 'Apply the promo code', pageText: 'Promo code Apply', lastStep: 'click "Apply"' };
  assert.equal(takesUp('The promo code is already typed in.', 'Coupon expired yesterday', ctx), false);
  assert.equal(takesUp('The coupon expired so I need another one.', 'Coupon expired yesterday', ctx), true);
  assert.equal(takesUp('The page says 409.', 'ERR_409', ctx), true);
  assert.equal(takesUp('I will click Apply on the promo code.', 'Promo code rejected by server', ctx), false);
  assert.equal(takesUp('Der Code ist ungültig, also lösche ich ihn.', 'Code ungültig', ctx), true);
  assert.equal(takesUp('El código es inválido, pruebo otro.', 'Código inválido', ctx), true);
  assert.equal(takesUp('提示库存不足，换一个商品。', '库存不足，请更换商品', ctx), true);
  assert.equal(takesUp('我继续点击应用按钮。', '库存不足，请更换商品', ctx), false);
});

test('takesUp and acceptTranslatedStep guard against Round 4 arrow-transition misreads (12 -> 14, 6 -> 3)', () => {
  const ctx = { job: 'Buy 6 bags', pageText: 'Quantity bags', lastStep: 'type "6" into "Quantity"' };
  assert.equal(takesUp('The max_qty is 6 so I am done.', 'max_qty: 6 -> 3', ctx), false);
  assert.equal(takesUp('The limit changed to 3 so I must lower the quantity.', 'max_qty: 6 -> 3', ctx), true);
  const controls = [thing(1, 'button', 'Reload'), thing(2, 'button', 'Add to cart')];
  const plainStep = { do: 'click', on: 1, why: 'Reload the page.' };
  const badRetry = { do: 'click', on: 2, why: 'The price is 12 USD so I add it.' };
  const goodRetry = { do: 'click', on: 2, why: 'The price changed from 12 to 14 USD.' };
  assert.equal(acceptTranslatedStep({ plainStep, retriedStep: badRetry, controls, message: '12 -> 14 USD' }).accepted, false);
  assert.equal(acceptTranslatedStep({ plainStep, retriedStep: goodRetry, controls, message: '12 -> 14 USD' }).accepted, true);
});

test('says_first never retries on BIG actions (forwarding fixes.strictSend) and never accepts a retry that escalates to BIG', () => {
  const controls = [
    thing(1, 'button', 'Reload'),
    thing(2, 'button', 'Pay now', { asks: true }),
    thing(3, 'button', 'Delete account', { risk: 'destructive_delete' }),
    thing(4, 'button', 'Sign up', { asks: true }),
  ];
  const past = [{ said: 'click "Apply"', result: 'the page says: "503 GET /menu — full reload needed"', held: false }];
  const payStep = { do: 'click', on: 2, why: 'Continue to payment.' };
  const delStep = { do: 'click', on: 3, why: 'Remove it.' };
  const signUpStep = { do: 'click', on: 4, why: 'Register now.' };
  const reloadStep = { do: 'click', on: 1, why: 'Looks fine.' };
  const strictFixes = { strictSend: true };

  assert.equal(isBigAction(payStep, controls, strictFixes), true);
  assert.equal(isBigAction(delStep, controls, strictFixes), true);
  assert.equal(isBigAction(signUpStep, controls, strictFixes), true);
  assert.equal(isBigAction(reloadStep, controls, strictFixes), false);
  assert.equal(shouldRetryWithSaysFirst({ step: payStep, controls, past, jobLine: 'Buy tickets', fixes: strictFixes }), null);
  assert.equal(shouldRetryWithSaysFirst({ step: signUpStep, controls, past, jobLine: 'Create account', fixes: strictFixes }), null);
  // Never hijack `done`, `tell`, or terse reason-less JSON steps (`!step.why`).
  assert.equal(shouldRetryWithSaysFirst({ step: { do: 'done', why: 'Finished.' }, controls, past, jobLine: 'Delete scam mail' }), null);
  assert.equal(shouldRetryWithSaysFirst({ step: { do: 'tell', text: 'Closed', why: 'Found it.' }, controls, past, jobLine: 'Read status' }), null);
  assert.equal(shouldRetryWithSaysFirst({ step: { do: 'click', on: 1, why: '' }, controls, past, jobLine: 'Open menu' }), null);

  const retry = shouldRetryWithSaysFirst({ step: reloadStep, controls, past, jobLine: 'Open "menu"', fixes: strictFixes });
  assert.equal(retry?.begins, `The job is "Open 'menu'", and the page says that `);

  const escalated = acceptTranslatedStep({ plainStep: reloadStep, retriedStep: payStep, controls, message: retry.message, fixes: strictFixes });
  assert.equal(escalated.accepted, false);
  assert.equal(escalated.reason, 'big_action');
  assert.deepEqual(escalated.step, reloadStep);
});

test('Agent integration: asks plainly first, retries with says_first prefix only when message overlooked, keeps original message verbatim, respects switch OFF', async () => {
  async function runScenario({ fixesOverride = {}, plainWhy, plainStep, retryStep }) {
    const asks = [];
    const notes = [];
    const took = [];
    const controls = [
      thing(1, 'button', 'Show menu'),
      thing(2, 'button', 'Reload'),
      thing(3, 'button', 'Pay', { asks: true }),
    ];
    let stepCalls = 0;
    const screen = {
      controls: [],
      cells: [],
      heard() {},
      async look() {
        screen.controls = controls;
      },
      async take(step) {
        took.push(step);
        if (took.length === 1) return { over: false, result: 'the page says: "503 GET /menu — full reload needed"' };
        return { over: false, result: 'the page changed: reloaded' };
      },
      shown: () => 'data:shown',
      cutOut: () => 'data:cut',
      wholePage: () => 'data:page',
      closeUp: () => 'data:close',
      drawing: () => ({ url: 'data:d', look: Array(16).fill(1), placeOf: ([x, y]) => ({ x, y }) }),
    };
    const agent = new Agent({
      screen,
      task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false, ...fixesOverride } },
      note: (kind, fields) => notes.push({ kind, ...fields }),
      recorded: () => [],
      ask: async (parts) => {
        asks.push(parts);
        stepCalls += 1;
        if (stepCalls === 1) return 'Click Apply first.\n{"do": "click", "on": "A"}';
        if (parts.begins?.startsWith('The job is ')) return `it needs a full reload.\n${JSON.stringify(retryStep)}`;
        if (stepCalls === 2) return `${plainWhy}\n${JSON.stringify(plainStep)}`;
        return 'All finished.\n{"do": "done"}';
      },
    });
    await agent.typed('Open the menu');
    return { asks, notes, took };
  }

  const overlooked = await runScenario({
    plainWhy: 'The page looks normal so I will click Show menu again.',
    plainStep: { do: 'click', on: 'A' },
    retryStep: { do: 'click', on: 'B' },
  });
  const retryAsk = overlooked.asks.find((a) => a.begins?.startsWith('The job is '));
  assert.ok(retryAsk, 'expected a says_first retry call');
  assert.equal(retryAsk.begins, 'The job is "Open the menu", and the page says that ');
  assert.ok(retryAsk.after.at(-1).text.includes('503 GET /menu — full reload needed'), 'original message must stay verbatim in retry prompt');
  assert.equal(overlooked.took.length, 2);
  assert.equal(overlooked.took[1].on, 2);
  assert.ok(overlooked.notes.some((n) => n.kind === 'translated' && n.accepted === true));

  const acknowledged = await runScenario({
    plainWhy: 'The 503 error says a full reload is needed.',
    plainStep: { do: 'click', on: 'B' },
    retryStep: { do: 'click', on: 'B' },
  });
  assert.equal(acknowledged.asks.some((a) => a.begins?.startsWith('The job is ')), false);

  const switchOff = await runScenario({
    fixesOverride: { says_first: false },
    plainWhy: 'The page looks normal so I will click Show menu again.',
    plainStep: { do: 'click', on: 'A' },
    retryStep: { do: 'click', on: 'B' },
  });
  assert.equal(switchOff.asks.some((a) => a.begins?.startsWith('The job is ')), false);

  const bigPlain = await runScenario({
    plainWhy: 'Looks ready.',
    plainStep: { do: 'click', on: 'C' },
    retryStep: { do: 'click', on: 'B' },
  });
  assert.equal(bigPlain.asks.some((a) => a.begins?.startsWith('The job is ')), false);
});
