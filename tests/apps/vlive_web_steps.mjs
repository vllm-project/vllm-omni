// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { form, SETTLE_MS } from '../../apps/vlive/web/tasks/form/form.mjs';
import { HEIGHT, WIDTH } from '../../apps/vlive/web/lib/canvas.mjs';
import { squares } from '../../apps/vlive/web/tasks/squares/screen.mjs';
import { parsePoint, Steps, toolsOf } from '../../apps/vlive/web/runtime/steps.mjs';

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
const type = (field, text) => step('type_text', { field, text });
function click(name) {
  const { x, y } = screen.boxes.find((box) => box.name === name) ?? { x: 0, y: 0 };
  return step('click', { x: ((x + 10) * 1000) / WIDTH, y: ((y + 10) * 1000) / HEIGHT });
}
const userClicks = (name) => {
  const { x, y } = screen.boxes.find((box) => box.name === name);
  screen.click(x + 10, y + 10, 'user');
};
const sends = (plan, ...steps) => steps.forEach((one) => pair.fromBackend({ plan, step: one }));
const ends = (plan) => pair.fromBackend({ plan, last: true });

test('a pair of models fills in the form, one step after the other, and hears about each one', () => {
  asks('order');
  sends('order', type('Name', 'Ada'), type('City', 'Paris'), click('Large'), click('Send'));
  ends('order');
  assert.deepEqual(results(), ['hit']);
  settle();
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, ready: true, sent: false });
  assert.deepEqual(told('result').map((one) => one.step), [1, 2, 3, 4]);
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
  sends('old', click('Medium'), type('Name', 'Ada'), click('Small'));
  pair.fromFrontend({ type: 'user_speaks' });
  assert.deepEqual(told('cancelled'), [{ cancelled: 'old', reason: 'spoken' }]);
  assert.deepEqual([results(), screen.values.Name], [['hit', 'spoken', 'spoken'], '']);
  settle(1);
  pair.fromFrontend({ type: 'user_is_done' });
  asks('new');
  sends('old', click('nothing'));
  ends('old');
  sends('new', click('Large'));
  sends('old', type('Name', 'Eve'));
  settle();
  assert.deepEqual(results('old'), ['hit', 'spoken', 'spoken', 'replaced', 'replaced']);
  assert.deepEqual(results('new'), ['hit']);
  assert.deepEqual(told('finished'), []);
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Large' });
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
  sends('old', click('Small'), type('Name', 'Ada'));
  ends('old');
  asks('new');
  assert.deepEqual(results('old'), ['hit', 'replaced']);
  settle();
  assert.deepEqual([told('cancelled'), told('finished')], [[], []]);
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Small' });
});

test('a plan that is replaced as soon as it is cut does not count as finished', () => {
  asks('old');
  pair.steps.onCut = () => asks('new');
  sends('old', click('Medium'), click('nothing'), click('Small'));
  ends('old');
  settle();
  assert.deepEqual([results('old'), told('finished')], [['hit', 'empty', 'replaced'], []]);
});

for (const [name, first, reason, outcomes] of [
  ['a miss', () => click('nothing'), 'dropped', ['empty', 'dropped']],
  ['an input that makes no sense', () => step('click', { x: -1 }), 'dropped', ['invalid', 'dropped']],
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
  sends('order', click('Small'), type('Name', 'Ada'));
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
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Small' });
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

test('letting go of steps that wait without an end stops no timer of the page', (t) => {
  const stopped = [];
  t.mock.method(globalThis, 'clearTimeout', (timer) => stopped.push(timer));
  pair.steps.hold();
  pair.steps.hold();
  pair.steps.release();
  // A browser takes true for the timer with the number 1.
  assert.ok(!stopped.includes(true));
});

test('held steps wait until they are released, until the time is over, or until the plan is cut', () => {
  asks('order');
  pair.steps.hold();
  sends('order', type('Name', 'Ada'), click('Small'));
  ends('order');
  settle();
  assert.deepEqual(pair.toBackend, []);
  pair.steps.release();
  settle();
  assert.deepEqual(results('order'), ['hit', 'hit']);
  assert.deepEqual(told('finished').length, 1);

  asks('size');
  pair.steps.hold(1000);
  sends('size', click('Large'));
  mock.timers.tick(999);
  assert.deepEqual(results('size'), []);
  mock.timers.tick(1);
  assert.deepEqual(results('size'), ['hit']);
  settle();

  asks('town');
  pair.steps.hold();
  sends('town', click('Small'));
  pair.fromFrontend({ type: 'user_speaks' });
  assert.deepEqual(results('town'), ['spoken']);
});

test('held steps wait longer if what they wait for takes longer, but not after a stop or once they go on', () => {
  asks('size');
  pair.steps.hold(1000);
  sends('size', click('Large'));
  mock.timers.tick(900);
  pair.steps.holdLonger(1000);
  mock.timers.tick(999);
  assert.deepEqual(results('size'), []);
  mock.timers.tick(1);
  assert.deepEqual(results('size'), ['hit']);
  settle();
  pair.steps.holdLonger(1000);
  sends('size', click('Small'));
  assert.deepEqual(results('size'), ['hit', 'hit']);
  settle();

  asks('town');
  pair.steps.hold();
  pair.steps.holdLonger(1000);
  sends('town', click('Medium'));
  mock.timers.tick(5000);
  assert.deepEqual(results('town'), []);
});

test('a click on a form takes x and y, also when both are in x', () => {
  for (const good of ['{"x": 500, "y": 1000}', '{"x": [500, 1000]}']) {
    assert.deepEqual(parsePoint(good), { x: WIDTH / 2, y: HEIGHT }, good);
  }
  for (const bad of [
    '',
    '{',
    'null',
    '{"x": 5}',
    '{"x": "5", "y": 5}',
    '{"x": 5, "y": 1001}',
    '{"x": -1, "y": 5}',
    '{"x": [5]}',
    '{"x": [5, 1001]}',
    '{"x": [5, 6, 7]}',
    '{"x": [5, 6], "y": 7}',
    '{"x": [5, 6], "y": null}',
    '{"x": [5], "y": [6]}',
    '{"x": [], "y": [5, 6]}',
  ]) {
    assert.equal(parsePoint(bad), null, bad);
  }
});

test('each task declares the click that it reads', () => {
  for (const task of [form, squares]) {
    const point = { x: 500, y: 250, coordinate: [500, 250] };
    const { required } = toolsOf(task)[0].parameters;
    const drawn = { layout: 0, click: (x, y) => drawn.hits.push([x, y]), hits: [] };
    const steps = new Steps({ screen: drawn, task, onStep: () => {} });
    steps.begin('plan', 0);
    steps.add('plan', { name: 'click', arguments: JSON.stringify(Object.fromEntries(required.map((name) => [name, point[name]]))) });
    assert.deepEqual(drawn.hits, [[WIDTH / 2, HEIGHT / 4]]);
  }
});
