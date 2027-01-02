// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  deterministicDoneCheck,
  hasUnverifiedClauses,
  missingRequestedValues,
  normalizeSpokenNumbers,
  openSuggestions,
  unappliedFilter,
} from '../../apps/vlive/web/tasks/job/done_check.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const DONE = '{"do": "done"}';

function runJob(controls, answers, results, extraFixes = {}) {
  const notes = [];
  const took = [];
  let [answerIndex, resultIndex, state] = [0, 0, controls];
  const screen = {
    get controls() {
      return state;
    },
    cells: [],
    heard() {},
    look: async () => state,
    shown: () => 'pic',
    take: async (step) => {
      took.push(step);
      const next = results[resultIndex++] ?? { over: false, result: 'the page changed' };
      if (next.controls) state = next.controls;
      return { over: false, result: next.result ?? 'the page changed' };
    },
  };
  const ending = () => notes.findLast(({ kind }) => kind === 'waiting')?.ending ?? '';
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, ...extraFixes } },
    send() {},
    recorded: () => ['sound'],
    end() {},
    note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async () => answers[answerIndex++] ?? DONE,
  });
  return { agent, notes, took, ending };
}

const includesInOrder = (str, a, b) => {
  const i = str.indexOf(a);
  return i !== -1 && str.includes(b, i + a.length);
};

test('normalizeSpokenNumbers preserves raw transcripts without natural-language wordlists', () => {
  assert.ok(includesInOrder(normalizeSpokenNumbers('nothing over 60 dollars and nothing rated below 4.5'), 'over 60 dollars', 'below 4.5'));
  assert.ok(includesInOrder(normalizeSpokenNumbers('The volume goes to 60, actually make it 45'), '60', '45'));
  assert.ok(includesInOrder(normalizeSpokenNumbers('找不超过60元、评分4.5的台灯'), '不超过60元', '4.5'));
  assert.equal(normalizeSpokenNumbers('评分4星'), '评分4星');
  assert.equal(normalizeSpokenNumbers('买3件，看第2页'), '买3件，看第2页');
});

test('openSuggestions catches unpicked autocomplete items and clears after click', () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'field', name: 'City', value: 'Os', now: 'has the cursor; "Os"', isFocused: true },
    { n: 2, tag: 'B', kind: 'item', name: 'Oslo, Norway', now: '' },
  ];
  const afterType = [{ said: 'type "Os" into field "City"', result: 'the page changed; in sight now: "Oslo, Norway"' }];
  assert.equal(openSuggestions(controls, afterType)?.key, 'suggest:City');
  assert.equal(openSuggestions(controls, [...afterType, { said: 'click item "Oslo, Norway"', result: 'the page changed' }]), null);
});

test('unappliedFilter catches unpressed Apply/flagged buttons without nagging unrelated sections or toggles', () => {
  const filterControls = [
    { n: 1, tag: 'A', kind: 'dropdown', name: 'Status', value: 'Unpaid', now: 'Unpaid' },
    { n: 2, tag: 'B', kind: 'button', name: 'Apply', now: 'not pressed yet since Status changed' },
  ];
  assert.equal(unappliedFilter(filterControls, [{ said: 'click dropdown "Status"', result: 'the page changed: Unpaid' }])?.key, 'apply:2');

  const checkoutControls = [
    { n: 1, tag: 'A', kind: 'field', name: 'Address', value: '123 Main St', now: '"123 Main St"' },
    { n: 2, tag: 'B', kind: 'field', name: 'Promo code', value: '', now: '' },
    { n: 3, tag: 'C', kind: 'button', name: 'Apply', of: 'Promo code', now: '' },
    { n: 4, tag: 'D', kind: 'button', name: 'Place order', now: '' },
  ];
  assert.equal(unappliedFilter(checkoutControls, [{ said: 'type "123 Main St" into field "Address"', result: 'the page changed' }]), null);
  const checkoutWithPendingPromo = [
    checkoutControls[0],
    { ...checkoutControls[1], value: 'SPRING10', now: '"SPRING10"' },
    { ...checkoutControls[2], now: 'not pressed yet since Promo code changed' },
    checkoutControls[3],
  ];
  assert.equal(unappliedFilter(checkoutWithPendingPromo, [{ said: 'type "SPRING10" into field "Promo code"', result: 'the page changed' }])?.key, 'apply:3');

  const toggleControls = [
    { n: 1, tag: 'A', kind: 'field', name: 'Search', value: 'mugs', now: '"mugs"' },
    { n: 2, tag: 'B', kind: 'button', name: 'Filter', now: 'collapsed' },
  ];
  assert.equal(unappliedFilter(toggleControls, [{ said: 'type "mugs" into field "Search"', result: 'the page changed' }]), null);
});

test('missingRequestedValues grounds structured ValueConstraints, numeric slider values, and unchecked option labels', () => {
  const lampConstraints = [
    { targetLabel: 'Max price', kind: 'number', operator: 'eq', numberValue: 60, negated: false },
    { targetLabel: 'Minimum rating', kind: 'number', operator: 'gte', minValue: 4.5, value: 4.5, negated: false },
  ];
  const lampJob = {
    written: 'Only desk lamps, please, nothing over 60 dollars and nothing rated below 4.5.',
    constraints: lampConstraints,
  };
  const controls = [
    { n: 1, tag: 'A', kind: 'dropdown', name: 'Category', value: 'Desk lamps', now: 'Desk lamps' },
    { n: 2, tag: 'B', kind: 'number field', name: 'Max price', value: '', now: '' },
    { n: 3, tag: 'C', kind: 'dropdown', name: 'Minimum rating', value: 'Any', now: 'Any' },
  ];
  assert.equal(missingRequestedValues(lampJob, controls)?.key, 'val:2:60');
  assert.equal(missingRequestedValues(lampJob, [controls[0], { ...controls[1], value: '60', now: '"60"' }, controls[2]])?.key, 'val:3:4.5');
  assert.equal(missingRequestedValues(lampJob, [controls[0], { ...controls[1], value: '60', now: '"60"' }, { ...controls[2], value: '4.5+', now: '4.5+' }]), null);

  // Chinese numeral constraint grounding ("评分4星").
  assert.equal(
    missingRequestedValues(
      { written: '只看评分4星以上的台灯', constraints: [{ targetLabel: '最低评分', kind: 'number', operator: 'gte', value: 4, minValue: 4, negated: false }] },
      [{ n: 1, tag: 'A', kind: 'dropdown', name: '最低评分', value: '不限', now: '不限' }],
    )?.key,
    'val:1:4',
  );

  // Visible unchecked checkbox/radio option grounding ("Select Standard shipping and check Gift wrap").
  const shipControls = [
    { n: 1, tag: 'A', kind: 'radio', name: 'Standard shipping', now: 'marked' },
    { n: 2, tag: 'B', kind: 'checkbox', name: 'Gift wrap', now: 'not marked' },
  ];
  assert.equal(missingRequestedValues('Select Standard shipping and check Gift wrap.', shipControls)?.key, 'opt:2:gift wrap');
  assert.equal(
    missingRequestedValues(
      {
        written: 'Select Standard shipping without Gift wrap.',
        constraints: [
          { targetLabel: 'Standard shipping', kind: 'option', selected: true, negated: false },
          { targetLabel: 'Gift wrap', kind: 'option', selected: true, negated: true },
        ],
      },
      shipControls,
    ),
    null,
  );

  // Structured self-corrections and numeric slider checks.
  const volume = [{ n: 1, tag: 'A', kind: 'slider', name: 'Volume', value: '40', now: '40' }];
  assert.equal(
    missingRequestedValues(
      { written: 'Set volume to 60, actually make it 40.', constraints: [{ targetLabel: 'Volume', kind: 'number', operator: 'eq', numberValue: 40 }] },
      volume,
    ),
    null,
  );
  assert.equal(deterministicDoneCheck('The volume goes to 60.', volume, [{ said: 'click dropdown "Pointer"', result: 'the page changed' }], [])?.key, 'val:1:60');
});

test('hasUnverifiedClauses keeps sure active on multi-requirement incomplete jobs before actions execute', async () => {
  assert.equal(hasUnverifiedClauses({ turnIntent: { requirements: ['Blue mug'] } }, []), false);
  assert.equal(hasUnverifiedClauses({ turnIntent: { requirements: ['Ann', 'summary'] } }, []), true);
  assert.equal(hasUnverifiedClauses({ turnIntent: { requirements: ['Ann', 'summary'] } }, [{ said: 'type Ann', held: false }]), false);
});

test('doneCheck holds premature done on open autocomplete and finishes cleanly after selection', async () => {
  const start = [{ n: 1, tag: 'A', kind: 'field', name: 'City', of: '', value: '', now: '', id: 1, x: 1, y: 1, w: 50, h: 20 }];
  const withSuggest = [
    { n: 1, tag: 'A', kind: 'field', name: 'City', of: '', value: 'Os', now: 'has the cursor; "Os"', isFocused: true, id: 1, x: 1, y: 1, w: 50, h: 20 },
    { n: 2, tag: 'B', kind: 'item', name: 'Oslo, Norway', of: '', value: '', now: '', id: 2, x: 1, y: 25, w: 50, h: 20 },
  ];
  const chosen = [{ n: 1, tag: 'A', kind: 'field', name: 'City', of: '', value: 'Oslo, Norway', now: '"Oslo, Norway"', id: 1, x: 1, y: 1, w: 50, h: 20 }];
  const { agent, notes, took, ending } = runJob(
    start,
    ['{"do": "type", "on": "A", "text": "Os"}', DONE, '{"do": "click", "on": "B"}', DONE],
    [{ result: 'the page changed; in sight now: "Oslo, Norway"', controls: withSuggest }, { result: 'the page changed: Oslo, Norway', controls: chosen }],
  );
  await agent.typed('Pick Oslo, Norway');
  assert.equal(took.length, 2);
  assert.ok(notes.some(({ kind, does }) => kind === 'held' && String(does ?? '').includes('suggestions are open')));
  assert.ok(ending().startsWith('Done, as far as I can see'));
});

test('doneCheck stops cleanly on finished cart-only job and blocks repeated toggle loops', async () => {
  const cart = [
    { n: 1, tag: 'A', kind: 'button', name: 'Add to cart', of: 'Blue mug', value: '', now: '', id: 1, x: 1, y: 1, w: 50, h: 20 },
    { n: 2, tag: 'B', kind: 'button', name: 'Checkout', of: '', value: '', now: '', id: 2, x: 1, y: 30, w: 50, h: 20 },
  ];
  const run1 = runJob(cart, ['{"do": "click", "on": "A"}', DONE], [{ result: 'the page changed: 1 in cart' }]);
  await run1.agent.typed('Add the blue mug to my cart, hold off on paying.');
  assert.equal(run1.took.length, 1);
  assert.equal(run1.notes.filter(({ kind }) => kind === 'held').length, 0);
  assert.ok(run1.ending().startsWith('Done, as far as I can see'));

  const star = [{ n: 1, tag: 'A', kind: 'switch', name: 'Star', of: 'Inbox', value: '', now: '', id: 1, x: 1, y: 1, w: 20, h: 20 }];
  const run2 = runJob(star, ['{"do": "click", "on": "A"}', '{"do": "click", "on": "A"}', '{"do": "click", "on": "A"}'], [{ result: 'the page changed: it is marked now' }]);
  await run2.agent.typed('Star the message from Ada.');
  assert.equal(run2.took.length, 1);
  assert.ok(run2.ending().startsWith('Done, as far as I can see'));
});

test('doneCheck keeps sure double-check when every attempted step returned nothing was done and halts honestly instead of claiming Done', async () => {
  const gate = [{ n: 1, tag: 'A', kind: 'checkbox', name: 'I am human', of: '', value: '', now: '', id: 1, x: 1, y: 1, w: 20, h: 20 }];
  const refused = { result: 'nothing was done: this checks whether a person is there, so only the person can answer it' };
  const run = runJob(gate, ['{"do": "click", "on": "A"}', DONE, DONE], [refused]);
  await run.agent.typed('Open the report.');
  assert.ok(run.notes.some(({ kind, does }) => kind === 'held' && String(does ?? '').includes('is everything done')));
  assert.equal(run.ending().startsWith('Done, as far as I can see'), false);
});
