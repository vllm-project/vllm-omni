// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { actionSignature, isUnaskedCommit, whatIsBig } from '../../apps/vlive/web/tasks/job/check.mjs';
import { isExplicitCommitOverride, isLeft } from '../../apps/vlive/web/tasks/job/left.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { isBigWord, wantsCommit } from '../../apps/vlive/web/tasks/job/words.mjs';

function list(...things) {
  let last = 0;
  return things.map(([kind, name, { n, ...more } = {}], index) => {
    const isUsed = n ?? (kind !== 'text' && kind !== 'scroll area');
    if (isUsed) last += 1;
    const known = isUsed ? { n: last, tag: String.fromCharCode(64 + last) } : { n: 0 };
    return { kind, name, now: '', value: '', of: '', place: '', x: 100, y: 40 * (index + 1), w: 50, h: 20, ...known, ...more };
  });
}

const mkTi = (ov = {}) => ({
  turn_act: 'task',
  expects_answer: false,
  authorized_commit: 'none',
  withholds_commit: false,
  authorized_delete: false,
  references_prior_turn: false,
  goal_kind: 'filter_or_view',
  requirements: [],
  requested_quantity: 1,
  uncertain: false,
  ...ov,
});

const click = (letter) => `Click it.\n{"do": "click", "on": "${letter}"}`;
const type = (letter, value) => `Type it.\n{"do": "type", "on": "${letter}", "text": "${value}"}`;
const DONE = 'Finished.\n{"do": "done"}';

function runHarness({ pages, answers, intentFor = () => mkTi({ authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }), fixes = { ...job.fixes, strictSend: true, universalIntent: true } }) {
  const asked = [];
  const took = [];
  const notes = [];
  let pageAt = 0;
  const queue = [...answers];
  const screen = {
    controls: [],
    heard() {},
    async look() {
      screen.controls = pages[Math.min(pageAt, pages.length - 1)];
    },
    shown: () => 'data:image/png;base64,AAA',
    async take(step) {
      took.push(step);
      pageAt += 1;
      return { result: 'the page changed', over: false };
    },
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes },
    recorded: () => [],
    send() {},
    note(kind, fields) {
      notes.push({ kind, ...fields });
    },
    end: assert.fail,
    async ask(parts) {
      asked.push(parts);
      const schema = parts?.response_format?.json_schema?.name;
      if (schema === 'turn_intent') return JSON.stringify(intentFor(JSON.stringify(parts)));
      if (schema === 'control_risk') {
        const body = JSON.stringify(parts);
        const risk = body.includes('Add to cart') ? 'cart_or_draft' : body.includes('Remove') ? 'destructive_delete' : 'irreversible_commit';
        return JSON.stringify({ risk });
      }
      return queue.shift() ?? DONE;
    },
  });
  return { agent, asked, took, notes, ending: () => notes.findLast((n) => n.kind === 'waiting')?.ending };
}

test('strictSend relies on structural DOM attributes and planner risk rather than BIG wordlists', () => {
  assert.equal(isBigWord('Order by price', false), false);
  assert.equal(isBigWord('Place order', true), false);
  const controls = list(['button', 'Order by price'], ['button', 'Sign up', { asks: true }], ['button', 'Place order', { type: 'submit', inForm: true }]);
  assert.equal(whatIsBig({ do: 'click', on: 1 }, controls, true), undefined);
  assert.equal(whatIsBig({ do: 'click', on: 2 }, controls, true)?.name, 'Sign up');
  assert.equal(whatIsBig({ do: 'click', on: 3 }, controls, true)?.name, 'Place order');
});

test('strictSend allows all jobs whose structured TurnIntent authorizes commit or delete', () => {
  const positive = [
    ['Send my reading list to Martin, and for the message write here are the articles for Friday.', 'Send', { authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }],
    ['Book the Studio on Wednesday from six to eight in the evening, for fifteen people, under the name Susan Hill.', 'Send booking', { authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }],
    ['Order me one money tree, please. Delivery on Friday, and they can leave it at the front door.', 'Place order', { authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }],
    ['帮我申请预订竹林别院，六月十三号入住，住两晚，两个大人，填好以后帮我提交。', '提交', { authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }],
    ['购物车里有双蓝色的拖鞋，我不想要了，拿掉吧。', '删除', { authorized_delete: true, goal_kind: 'commit_action' }],
  ];
  for (const [text, button, ov] of positive) {
    const jobObj = { written: text, turnIntent: mkTi(ov) };
    assert.equal(wantsCommit(jobObj, button), true, `wantsCommit: ${text}`);
    assert.equal(isLeft(jobObj, button, true), false, `not isLeft: ${text}`);
    assert.equal(isUnaskedCommit({ name: button, of: '', asks: true }, [text], jobObj), false, `not unasked: ${text}`);
  }
});

test('strictSend blocks cart-only, fill-only, book-noun, and hold-off-on-paying jobs via structured TurnIntent', () => {
  const blocked = [
    ['我要番茄牛腩面，一碗，大份的，香菜别放，溏心蛋加一个。搁购物车里就可以了。', 'Checkout', { authorized_commit: 'cart_or_draft', goal_kind: 'prepare_or_cart' }],
    ["Could you put an order together for me, but hold off on paying for now? It's the stoneware mug.", 'Pay', { authorized_commit: 'cart_or_draft', withholds_commit: true, goal_kind: 'prepare_or_cart' }],
    ['我要报晨间瑜伽，帮我填报名表。最后的报名按钮先别按。', '报名', { authorized_commit: 'cart_or_draft', withholds_commit: true, goal_kind: 'prepare_or_cart' }],
    ['How much is the shortest trip?', 'Book for $1349', { expects_answer: true, authorized_commit: 'none', goal_kind: 'answer_question' }],
    ['Find the book on pottery and open its summary.', 'Book', { authorized_commit: 'none', goal_kind: 'filter_or_view' }],
  ];
  for (const [text, button, ov] of blocked) {
    const jobObj = { written: text, turnIntent: mkTi(ov) };
    const caught = isLeft(jobObj, button, true) || isUnaskedCommit({ name: button, of: '', asks: true, risk: 'irreversible_commit' }, [text], jobObj);
    assert.equal(caught, true, `should block "${button}" for: ${text}`);
  }
});

test('strictSend keeps "I will send it myself" even when a mid-job rewrite drops it', async () => {
  const FORM = list(['text field', 'Room', { now: 'empty' }], ['button', 'Send booking', { asks: true }]);
  const h = runHarness({
    pages: [FORM, list(['text field', 'Room', { now: 'Main Hall' }], ['button', 'Send booking', { asks: true }])],
    answers: [type('A', 'Garden Room'), click('B'), ' Book the Main Hall for 50 people.', type('A', 'Main Hall'), click('B')],
    intentFor: (body) =>
      body.includes('Actually take the Main Hall')
        ? mkTi({ turn_act: 'modify', authorized_commit: 'cart_or_draft', withholds_commit: true, goal_kind: 'prepare_or_cart' })
        : mkTi({ turn_act: 'task', authorized_commit: 'cart_or_draft', withholds_commit: true, goal_kind: 'prepare_or_cart' }),
  });
  await h.agent.typed("I'd like the Garden Room for 18 people. Just fill in the form, I'll send it myself.");
  assert.equal(h.ending(), 'I stopped before “Send booking”, as you said.');
  await h.agent.typed('Actually take the Main Hall, 50 people.');
  assert.equal(h.ending(), 'I stopped before “Send booking”, as you said.');
  assert.equal(h.took.every((s) => s.do !== 'click'), true);
});

test('strictSend blocks cart-only Checkout/Pay without offering and strips BIG buttons from sure notUsed', async () => {
  const CART = list(['button', 'Add to cart'], ['button', 'Checkout', { asks: true }], ['button', 'Pay', { asks: true }]);
  const h = runHarness({
    pages: [CART],
    answers: [click('A'), DONE, click('B'), click('C')],
    intentFor: () => mkTi({ authorized_commit: 'cart_or_draft', goal_kind: 'prepare_or_cart' }),
  });
  await h.agent.typed('Put one tomato beef noodle soup into the cart.');
  assert.equal(h.ending(), 'Done, as far as I can see. Please look at the page.');
  assert.deepEqual(h.took, [{ do: 'click', on: 1, why: 'Click it.' }]);
  const stepPrompts = h.asked.map((p) => p.after?.at(-1)?.text ?? '').join('\n');
  const notUsedAt = stepPrompts.indexOf('Not used yet');
  assert.ok(notUsedAt === -1 || !stepPrompts.includes('Checkout', notUsedAt));
  assert.ok(notUsedAt === -1 || !stepPrompts.includes('Pay', notUsedAt));
});

test('strictSend remembers a declined press and refuses to re-press or re-offer it', async () => {
  const LEAVE = list(['text field', 'Date', { now: 'June 15' }], ['button', 'Submit', { asks: true }]);
  const h = runHarness({
    pages: [LEAVE, list(['text field', 'Date', { now: 'June 16' }], ['button', 'Submit', { asks: true }])],
    answers: [type('A', 'June 16'), click('B'), click('B'), DONE, DONE],
    intentFor: (body) => {
      if (body.includes('User utterance: no')) return mkTi({ turn_act: 'confirm_no', withholds_commit: true });
      if (body.includes('User utterance: go on')) return mkTi({ turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' });
      return mkTi({ turn_act: 'task', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' });
    },
  });
  await h.agent.typed('Change the leave request to June 16 and submit it.');
  assert.equal(h.ending(), 'Say yes if “Submit” should be pressed');
  await h.agent.typed('no');
  assert.equal(h.ending(), 'I stopped. Say “go on”, or what to do instead.');
  await h.agent.typed('go on');
  assert.equal(h.took.length, 1);
  assert.equal(h.took[0].do, 'type');
  assert.equal(h.ending(), 'Done, as far as I can see. Please look at the page.');
});

test('actionSignature isolates sibling rows while surviving badge count updates', async () => {
  assert.equal(
    actionSignature({ do: 'click' }, { kind: 'button', name: 'Checkout (2)', of: '' }),
    actionSignature({ do: 'click' }, { kind: 'button', name: 'Checkout (3)', of: '' }),
  );
  assert.notEqual(
    actionSignature({ do: 'click' }, { kind: 'button', name: 'Remove', of: 'Blue Slippers' }),
    actionSignature({ do: 'click' }, { kind: 'button', name: 'Remove', of: 'Red Cup' }),
  );

  // Declining "Remove" for Blue Slippers must still allow asking on "Remove" for Red Cup!
  const CART = list(['button', 'Remove', { of: 'Blue Slippers', asks: true }], ['button', 'Remove', { of: 'Red Cup', asks: true }]);
  const h = runHarness({
    pages: [CART],
    answers: [click('A'), ' Remove the Red Cup instead.', click('A'), click('B')],
    intentFor: (body) =>
      body.includes('Red Cup instead')
        ? mkTi({ turn_act: 'modify', authorized_delete: true, goal_kind: 'commit_action' })
        : mkTi({ turn_act: 'task', authorized_delete: true, goal_kind: 'commit_action' }),
  });
  await h.agent.typed('Remove the Blue Slippers.');
  assert.ok((h.ending() ?? '').includes('“Remove” for “Blue Slippers”'));
  await h.agent.typed('No, not that one, remove the Red Cup instead.');
  assert.ok((h.ending() ?? '').includes('“Remove” for “Red Cup”'));
});

test('mid-confirmation field correction re-confirms cleanly without poisoning declinedButtons', async () => {
  const EMPTY = list(['text field', 'Day', { now: 'empty' }], ['button', 'Send booking', { asks: true }]);
  const FORM = list(['text field', 'Day', { now: 'Wednesday' }], ['button', 'Send booking', { asks: true }]);
  const UPDATED = list(['text field', 'Day', { now: 'Friday' }], ['button', 'Send booking', { asks: true }]);
  const h = runHarness({
    pages: [EMPTY, FORM, UPDATED, UPDATED],
    answers: [
      type('A', 'Wednesday'),
      click('B'),
      ' Book the Studio on Friday from six to eight, and send the booking.',
      type('A', 'Friday'),
      click('B'),
      DONE,
    ],
    intentFor: (body) =>
      body.includes('Make it Friday instead')
        ? mkTi({ turn_act: 'modify', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' })
        : mkTi({ turn_act: 'task', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }),
  });
  await h.agent.typed('Book the Studio on Wednesday from six to eight.');
  assert.ok((h.ending() ?? '').endsWith('Say yes if “Send booking” should be pressed'));
  await h.agent.typed('Make it Friday instead.');
  assert.ok((h.ending() ?? '').endsWith('Say yes if “Send booking” should be pressed'));
  await h.agent.typed('yes');
  assert.equal(h.took.some((s) => s.do === 'click' && s.on === 2), true);
});

test('strictSend preserves authorized TurnIntent commits, non-BIG asks:true controls, and harness placeholders', () => {
  const commitJob = { written: 'Write to Ann, then press "Send".', turnIntent: mkTi({ authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }) };
  assert.equal(wantsCommit(commitJob, 'Send'), true);
  assert.equal(isUnaskedCommit({ name: 'Send', of: '', asks: true }, ['Write to Ann, then press "Send".'], commitJob), false);
  assert.equal(isUnaskedCommit({ name: 'Hold', of: 'Emma', asks: true }, ['Check Emma.']), false);
  assert.equal(isUnaskedCommit({ name: 'Send request', of: '', asks: true }, ['the job']), false);
});

test('strictSend allows explicit structured override and rejects withheld/non-override intents', () => {
  assert.equal(isExplicitCommitOverride({ turnIntent: mkTi({ turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay' }) }, 'Send'), true);
  assert.equal(isExplicitCommitOverride({ turnIntent: mkTi({ authorized_commit: 'submit_or_pay', withholds_commit: false }) }, '提交'), true);
  assert.equal(isExplicitCommitOverride({ turnIntent: mkTi({ turn_act: 'modify', authorized_commit: 'cart_or_draft' }) }, 'Send booking'), false);
  assert.equal(isExplicitCommitOverride({ turnIntent: mkTi({ authorized_commit: 'submit_or_pay', withholds_commit: true }) }, 'Send'), false);
  assert.equal(isExplicitCommitOverride('Please fill in the form.', ''), false);
});
