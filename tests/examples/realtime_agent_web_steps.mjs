// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { form, SETTLE_MS } from '../../examples/online_serving/realtime_agent_web/form.mjs';
import { HEIGHT, WIDTH, squares } from '../../examples/online_serving/realtime_agent_web/screen.mjs';
import { Steps } from '../../examples/online_serving/realtime_agent_web/steps.mjs';

class PretendPair {
  constructor(screen, task = form) {
    this.toBackend = [];
    this.steps = new Steps({
      screen,
      task,
      onStep: ({ plan, step, outcome, output }) => this.toBackend.push({ result: outcome, plan, step: step.id, output }),
      onCut: ({ plan, reason }) => this.toBackend.push({ cancelled: plan, reason }),
      onEnd: (plan) => this.toBackend.push({ finished: plan }),
    });
  }

  fromFrontend({ type, plan }) {
    if (type === 'user_speaks') this.steps.speechStarted();
    if (type === 'user_is_done') this.steps.speechStopped();
    if (type === 'ask_backend') this.steps.begin(plan, this.steps.screen.layout);
  }

  fromBackend({ plan, step, last }) {
    if (step) this.steps.add(plan, step);
    if (last) this.steps.end(plan);
  }
}

let screen, pair, ids;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout'] });
  ids = 0;
  screen = new form.Screen({ onMoved: () => pair.steps.moved() });
  pair = new PretendPair(screen);
  says();
});

const says = () => ['user_speaks', 'user_is_done'].forEach((type) => pair.fromFrontend({ type }));
const asks = (plan) => pair.fromFrontend({ type: 'ask_backend', plan });
const settle = (steps = 10) => Array.from({ length: steps }, () => mock.timers.tick(SETTLE_MS));
const told = (key) => pair.toBackend.filter((message) => key in message);
const results = (plan) => told('result').filter((one) => !plan || one.plan === plan).map(({ result }) => result);

const step = (name, args) => ({ id: ++ids, name, arguments: JSON.stringify(args) });
const type = (text) => step('type_text', { text });
function click(name) {
  const { x, y } = screen.boxes.find((box) => box.name === name) ?? { x: 0, y: 0 };
  return step('click', { coordinate: [((x + 10) * 1000) / WIDTH, ((y + 10) * 1000) / HEIGHT] });
}
const userClicks = (name) => {
  const { x, y } = screen.boxes.find((box) => box.name === name);
  screen.click(x + 10, y + 10, 'user');
};
const sends = (plan, ...steps) => steps.forEach((one) => pair.fromBackend({ plan, step: one }));
const ends = (plan) => pair.fromBackend({ plan, last: true });

test('a pair of models fills in the form, one step after the other, and hears about each one', () => {
  asks('order');
  sends('order', click('Name'), type('Ada'), click('City'), type('Paris'), click('Large'), click('Send'));
  ends('order');
  assert.deepEqual(results(), ['hit']);
  settle();
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, selected: null, ready: true, sent: false });
  assert.deepEqual(told('result').map((one) => one.step), [1, 2, 3, 4, 5, 6]);
  assert.deepEqual(pair.toBackend.at(-2), { cancelled: 'order', reason: 'handed_back' });
  assert.deepEqual(pair.toBackend.at(-1), { finished: 'order' });
  says();
  pair.steps.stop();
  assert.deepEqual([told('cancelled').length, told('finished').length], [1, 1]);
});

test('a finished plan has nothing left to cancel', () => {
  asks('order');
  sends('order', click('Small'));
  ends('order');
  settle();
  says();
  pair.steps.stop();
  assert.deepEqual([told('cancelled'), told('finished')], [[], [{ finished: 'order' }]]);
});

test('speech cancels the plan at once, and a late step of it never reaches the new one', () => {
  asks('old');
  sends('old', click('Name'), type('Ada'));
  pair.fromFrontend({ type: 'user_speaks' });
  assert.deepEqual(told('cancelled'), [{ cancelled: 'old', reason: 'spoken' }]);
  assert.deepEqual(results(), ['hit', 'spoken']);
  settle(1);
  pair.fromFrontend({ type: 'user_is_done' });
  asks('new');
  sends('old', click('nothing'));
  ends('old');
  sends('new', type('Eve'));
  sends('old', type('Ada'));
  settle();
  assert.deepEqual(results('old'), ['hit', 'spoken', 'replaced', 'replaced']);
  assert.deepEqual(results('new'), ['hit']);
  assert.deepEqual(told('finished'), []);
  assert.equal(screen.values.Name, 'Eve');
});

test('a plan that the backend only starts after the user spoke again is not applied', () => {
  asks('slow');
  says();
  sends('slow', click('Small'));
  assert.deepEqual(results(), ['spoken']);
  asks('new');
  sends('new', click('Large'));
  assert.deepEqual([results('new'), screen.values.Size], [['hit'], 'Large']);
});

test('a plan asked for while the user speaks is not applied', () => {
  pair.fromFrontend({ type: 'user_speaks' });
  asks('early');
  sends('early', click('Small'));
  ends('early');
  assert.deepEqual([results(), told('cancelled'), told('finished')], [['spoken'], [], [{ finished: 'early' }]]);
  asks('early too');
  pair.fromFrontend({ type: 'user_is_done' });
  says();
  assert.deepEqual(told('cancelled'), []);
});

test('a new plan replaces one that is still running', () => {
  asks('old');
  sends('old', click('Small'), click('Name'));
  ends('old');
  asks('new');
  assert.deepEqual(results('old'), ['hit', 'replaced']);
  settle();
  assert.deepEqual([told('cancelled'), told('finished')], [[], []]);
  assert.deepEqual([screen.values.Size, screen.selected], ['Small', null]);
});

test('a plan that is replaced as soon as it is cut does not count as finished', () => {
  asks('old');
  pair.steps.onCut = () => asks('new');
  sends('old', click('Name'), click('nothing'), click('Small'));
  ends('old');
  settle();
  assert.deepEqual([results('old'), told('finished')], [['hit', 'empty', 'replaced'], []]);
});

for (const [name, first, reason, outcomes] of [
  ['a miss', () => click('nothing'), 'dropped', ['empty', 'dropped']],
  ['an input that makes no sense', () => step('click', { coordinate: [-1, 0] }), 'dropped', ['invalid', 'dropped']],
  ['a screenshot that is out of date', () => (userClicks('Medium'), settle(1), click('Large')), 'stale', ['stale', 'stale']],
]) {
  test(`${name} cancels the rest of the plan, and a new plan can begin from there`, () => {
    asks('order');
    const cut = pair.steps.onCut;
    pair.steps.onCut = (message) => (cut(message), asks('again'));
    sends('order', first());
    sends('order', click('Small'));
    assert.deepEqual(told('cancelled'), [{ cancelled: 'order', reason }]);
    assert.deepEqual(results('order'), [outcomes[0], 'replaced']);
    sends('again', click('Small'));
    settle();
    assert.deepEqual([results('again'), screen.values.Size], [['hit'], 'Small']);
  });

  test(`${name} drops the steps after it`, () => {
    asks('order');
    sends('order', first(), click('Small'));
    ends('order');
    settle();
    assert.deepEqual(results(), outcomes);
    assert.notEqual(screen.values.Size, 'Small');
    assert.deepEqual([told('cancelled').length, told('finished').length], [1, 1]);
  });
}

test('Stop cancels the plan, and nothing is applied after it', () => {
  asks('order');
  sends('order', click('Small'), click('Name'));
  pair.steps.stop();
  pair.steps.stop();
  sends('order', click('Large'));
  ends('order');
  asks('new');
  sends('new', click('Large'));
  settle();
  assert.deepEqual([told('cancelled'), told('finished')], [[{ cancelled: 'order', reason: 'stopped' }], [{ finished: 'order' }]]);
  assert.deepEqual(results(), ['hit', 'after_stop', 'after_stop', 'after_stop']);
  assert.equal(told('result').at(-1).output, 'Not applied: the user pressed Stop.');
  assert.deepEqual([screen.values.Size, screen.selected], ['Small', null]);
});

test('a step waits until it is known whether it may be applied, and a no drops the rest', () => {
  let allowed = null;
  pair.steps.allows = () => allowed;
  asks('order');
  sends('order', click('Small'), click('Name'));
  settle();
  assert.deepEqual([results(), screen.values.Size], [[], '']);
  allowed = true;
  pair.steps.moved();
  allowed = false;
  settle();
  assert.deepEqual([results(), screen.values.Size, screen.selected], [['hit', 'unasked'], 'Small', null]);
  sends('order', click('City'));
  assert.deepEqual(results(), ['hit', 'unasked', 'dropped']);
});

test('a task without plans has no rest to cancel', () => {
  screen = new squares.Screen({ onMoved: () => pair.steps.moved() });
  pair = new PretendPair(screen, squares);
  asks('one');
  const { x, y } = screen.squares.blue;
  sends('one', step('click', { coordinate: [((x + 1) * 1000) / WIDTH, ((y + 1) * 1000) / HEIGHT] }));
  says();
  pair.steps.stop();
  assert.deepEqual([results(), told('cancelled')], [['hit'], []]);
});
