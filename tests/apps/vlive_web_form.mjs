// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { MAX_HOLD_MS } from '../../apps/vlive/web/lib/protocol.mjs';
import { Agent } from '../../apps/vlive/web/runtime/live_loop.mjs';
import { form, SETTLE_MS } from '../../apps/vlive/web/tasks/form/form.mjs';
import { namesFrom } from '../../apps/vlive/web/tasks/form/spelling.mjs';
import { parseRequest, requestQuestion } from '../../apps/vlive/web/models/index.mjs';
import { HEIGHT, WIDTH } from '../../apps/vlive/web/lib/canvas.mjs';
import { parseText } from '../../apps/vlive/web/runtime/steps.mjs';
import { isRather } from '../../apps/vlive/web/tasks/form/spelling.mjs';

let screen, agent, sent, notes, calls, questions, recalls;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout'] });
  [sent, notes, calls, questions, recalls] = [[], [], 0, 0, 0];
  screen = new form.Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    screen,
    task: form,
    send: (event) => sent.push(event),
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end: assert.fail,
    restart: assert.fail,
  });
  agent.start();
  agent.handle({ type: 'input_audio_buffer.speech_started' });
  speechStops();
});

const outputs = () => sent.filter((event) => event.item?.type === 'function_call_output').map((event) => event.item.output);
const requests = () => sent.filter((event) => event.type === 'response.create').length;
const actions = () => notes.filter((row) => row.by === 'model').map((row) => row.outcome);

function centre(name) {
  const box = screen.boxes.find((candidate) => candidate.name === name);
  return [box.x + box.width / 2, box.y + 10];
}

function call(name, args) {
  const item = { type: 'function_call', name, call_id: `call_${++calls}`, arguments: JSON.stringify(args) };
  agent.handle({ type: 'response.output_item.done', item });
}

const click = (name) => {
  const [x, y] = centre(name);
  call('click', { x: (1000 * x) / WIDTH, y: (1000 * y) / HEIGHT });
};
const type = (field, text) => call('type_text', { field, text });

function answer(act, after = settle) {
  for (const { item } of sent.filter((event) => event.item?.type === 'message')) {
    agent.handle({ type: 'conversation.item.created', item });
  }
  agent.handle({ type: 'response.created' });
  act();
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  after();
}

const KEPT = 'Not applied yet: the user went on speaking. It is applied before your next step, unless that is wait.';
const settle = () => {
  for (let step = 0; step < 10; step += 1) mock.timers.tick(SETTLE_MS);
};
const speechStarts = () => agent.handle({ type: 'input_audio_buffer.speech_started' });
const speechStops = (kind = 'go_on') => {
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  if (kind) agent.understood({ kind });
};
const waits = () => notes.filter((row) => row.kind === 'waiting').length;

test('one spoken request gets the whole form ready, one step per answer', () => {
  const steps = [() => type('Name', 'Ada'), () => type('City', 'Paris'), () => click('Large'), () => click('Send')];
  for (const [index, step] of steps.entries()) {
    answer(step);
    const last = index === steps.length - 1;
    assert.equal(requests(), last ? index : index + 1);
    assert.deepEqual(sent.at(-1).item?.type ?? sent.at(-1).type, last ? 'message' : 'response.create');
  }
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, ready: true, sent: false });
  assert.deepEqual(outputs(), [...Array(3).fill(`Done. ${form.reminder}`), `The form is ready, but not sent. Only the user can send it now. ${form.reminder}`]);
  assert.deepEqual(notes.filter((row) => row.by).map((row) => row.target), ['Name', 'City', 'Large', 'Send']);
  mock.timers.tick(60_000);
  assert.equal(requests(), steps.length - 1);
  assert.equal(waits(), 1);
});

test('repeating a step that already happened counts as a miss and pauses the loop', () => {
  for (const act of Array(4).fill(() => click('Large'))) answer(act);
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', 'empty', 'empty', 'empty']);
  assert.equal(notes.at(-1).kind, 'waiting');
  assert.ok(outputs().at(-1).startsWith('Nothing changed'));
});

test('text that is refused and clicks into a text field pause the loop after three answers', () => {
  const tooLong = () => type('Name', 'a'.repeat(61));
  for (const act of [tooLong, () => click('City'), tooLong]) {
    assert.equal(waits(), 0);
    answer(act, () => mock.timers.tick(SETTLE_MS));
  }
  mock.timers.tick(60_000);
  assert.deepEqual([requests(), waits()], [2, 1]);
});

test('a model that keeps changing its mind is stopped after 20 steps, until the user speaks again', () => {
  for (let step = 0; step < 20; step += 1) answer(() => click(step % 2 ? 'Small' : 'Large'));
  mock.timers.tick(60_000);
  assert.equal(notes.filter((row) => row.kind === 'waiting').length, 1);
  assert.equal(requests(), 19);
  speechStarts();
  speechStops();
  answer(() => click('Medium'));
  assert.equal(requests(), 20);
});

test('the steps of one answer are all carried out, and then it is the turn of the user', () => {
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
    click('Large');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), Array(3).fill('hit'));
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, ready: false, sent: false });
  assert.equal(requests(), 0);
  assert.equal(waits(), 1);
  assert.equal(outputs().length, 3);
  assert.deepEqual(sent.at(-1).item.type, 'message');
  speechStarts();
  speechStops();
  answer(() => {
    type('City', 'Lyon');
    click('Send');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Lyon', Size: 'Large' }, ready: true, sent: false });
  assert.equal(requests(), 0);
});

test('a step is applied only after the screen has shown the one before', () => {
  answer(() => {
    type('Name', 'Ada');
    click('Small');
    assert.deepEqual(actions(), ['hit']);
    mock.timers.tick(SETTLE_MS - 1);
    assert.equal(screen.state.values.Size, '');
    mock.timers.tick(1);
    assert.equal(screen.state.values.Size, 'Small');
  });
});

test('a click into a text field changes nothing, and the steps after it go on', () => {
  answer(() => {
    click('Name');
    type('Name', 'Ada');
    click('City');
    type('City', 'Paris');
  });
  assert.deepEqual(actions(), ['empty', 'hit', 'empty', 'hit']);
  assert.deepEqual([screen.values, requests(), waits()], [{ ...EMPTY, Name: 'Ada', City: 'Paris' }, 0, 1]);
});

for (const when of ['before', 'after']) {
  test(`speech cancels the steps that are left, ${when} the answer has ended`, () => {
    agent.handle({ type: 'conversation.item.created', item: sent[0].item });
    agent.handle({ type: 'response.created' });
    type('Name', 'Ada');
    if (when === 'after') {
      type('City', 'Paris');
      click('Send');
      call('wait', {});
      agent.handle({ type: 'response.done', response: { status: 'completed' } });
    }
    speechStarts();
    if (when === 'before') {
      type('City', 'Paris');
      click('Send');
      call('wait', {});
      agent.handle({ type: 'response.done', response: { status: 'cancelled' } });
    }
    mock.timers.tick(60_000);
    assert.deepEqual(actions(), ['hit', ...Array(2).fill('spoken')]);
    assert.deepEqual(screen.state.values, { Name: 'Ada', City: '', Size: '' });
    assert.equal(outputs().length, 4);
    assert.equal(waits(), 0);
    assert.equal(sent.at(-1).item.type, 'message');
    speechStops();
    answer(() => type('Name', 'Ida'));
    assert.deepEqual(screen.state.values, { Name: 'Ida', City: 'Paris', Size: '' });
    assert.equal(outputs().length, 5);
  });
}

const EMPTY = { Name: '', City: '', Size: '' };
const begins = (act) => {
  agent.handle({ type: 'conversation.item.created', item: sent.filter((event) => event.item?.type === 'message').at(-1).item });
  agent.handle({ type: 'response.created' });
  act();
};
const ends = () => agent.handle({ type: 'response.done', response: { status: 'completed' } });

test('after a spoken stop no step is applied and the model is not asked again', () => {
  speechStarts();
  speechStops(null);
  begins(() => type('Name', 'Ada'));
  ends();
  mock.timers.tick(500);
  assert.deepEqual(actions(), []);
  agent.understood({ kind: 'stop' });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['finished']);
  assert.equal(outputs().length, 1);
  assert.deepEqual(screen.values, EMPTY);
  assert.deepEqual([requests(), waits()], [0, 1]);
  speechStarts();
  speechStops();
  answer(() => type('Name', 'Ada'));
  assert.equal(screen.values.Name, 'Ada');
});

test('a spoken stop that is understood before the model answers holds too', () => {
  speechStarts();
  speechStops('stop');
  mock.timers.tick(60_000);
  assert.deepEqual([requests(), waits()], [0, 1]);
  answer(() => click('Large'));
  assert.deepEqual(actions(), ['finished']);
  assert.deepEqual(screen.values, EMPTY);
});

for (const kind of ['go_on', 'unclear']) {
  test(`the first step waits until the page knows that the user did not say stop (${kind})`, () => {
    speechStarts();
    speechStops(null);
    begins(() => click('Large'));
    ends();
    assert.deepEqual([actions(), waits()], [[], 0]);
    agent.understood({ kind });
    assert.deepEqual(actions(), ['hit']);
    settle();
    assert.equal(screen.values.Size, 'Large');
  });
}

test('the steps wait only so long for an answer, and a stop that is understood later cancels the rest', () => {
  speechStarts();
  speechStops(null);
  begins(() => {
    type('Name', 'Ada');
    click('Small');
  });
  ends();
  mock.timers.tick(MAX_HOLD_MS - 1);
  assert.deepEqual(actions(), []);
  mock.timers.tick(1);
  assert.deepEqual(actions(), ['hit']);
  agent.understood({ kind: 'stop' });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', 'finished']);
  assert.deepEqual([requests(), waits()], [0, 1]);
});

for (const [kind, outcome] of [['stop', 'finished'], ['go_on', 'hit']]) {
  test(`while the page asks once more, no step is applied, however long it takes (${kind})`, () => {
    speechStarts();
    speechStops(null);
    begins(() => click('Large'));
    ends();
    mock.timers.tick(MAX_HOLD_MS - 1);
    agent.hold();
    mock.timers.tick(5000);
    assert.deepEqual(actions(), []);
    agent.understood({ kind });
    assert.deepEqual(actions(), [outcome]);
  });
}

test('a value heard twice may differ in a letter', () => {
  for (const [one, other, isSame] of [['Tver', 'Tver', true], ['Medium', 'medium', true], ['Andrew', 'Andrews', true], ['Leeds', 'Leith', false], ['O', '-', false], ['Frise', undefined, false]])
    assert.equal(screen.isSame(one, other), isSame, one);
});

test('the page can write one value into the form itself, and never sends it', () => {
  const screen = new form.Screen();
  const settle = () => mock.timers.tick(SETTLE_MS);
  assert.equal(screen.fill('City', ' New  York '), 'City');
  assert.equal(screen.fill('Name', 'Ada'), null, 'the form is still changing');
  settle();
  assert.equal(screen.state.values.City, 'New York');
  for (const [question, value] of [['City', 'New York'], ['Size', 'XL'], ['Name', ' '], ['Send', 'yes'], ['toString', 'x']]) {
    assert.equal(screen.fill(question, value), null, question);
  }
  screen.fill('Size', 'Large');
  settle();
  screen.fill('Name', 'Ada');
  settle();
  const send = screen.boxes.at(-1);
  screen.click(send.x + 5, send.y + 5);
  settle();
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'New York', Size: 'Large' }, ready: true, sent: false });
  screen.fill('City', 'Paris');
  settle();
  assert.equal(screen.ready, false, 'a changed form has to be checked again');
  screen.click(send.x + 5, send.y + 5, 'user');
  settle();
  assert.equal(screen.fill('City', 'Rome'), null, 'a sent form stays as it is');
});

test('steps that wait for the kind of request go on waiting when the user speaks again', () => {
  speechStarts();
  speechStops(null);
  begins(() => click('Large'));
  speechStarts();
  assert.deepEqual(actions(), ['spoken']);
  mock.timers.tick(MAX_HOLD_MS / 2);
  speechStops(null);
  begins(() => type('Name', 'Ada'));
  mock.timers.tick(MAX_HOLD_MS - 1);
  assert.deepEqual(actions(), ['spoken']);
  agent.understood({ kind: 'go_on' });
  settle();
  assert.deepEqual(actions(), ['spoken', 'hit', 'hit']);
  assert.deepEqual(screen.values, { Name: 'Ada', City: '', Size: 'Large' });
});

test('a late step of the answer before is dropped at once and does not wait with the new ones', () => {
  begins(() => click('Large'));
  speechStarts();
  speechStops(null);
  click('Send');
  assert.deepEqual(actions(), ['hit', 'spoken']);
  ends();
  mock.timers.tick(SETTLE_MS);
  begins(() => click('Small'));
  assert.deepEqual(actions(), ['hit', 'spoken']);
  agent.understood({ kind: 'go_on' });
  assert.deepEqual(actions(), ['hit', 'spoken', 'hit']);
});

test('a stop that is only heard after the next sentence also drops the steps from before it', () => {
  begins(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
  });
  speechStarts();
  ends();
  speechStops(null);
  mock.timers.tick(SETTLE_MS);
  begins(() => click('Large'));
  agent.forgetKept();
  agent.understood({ kind: 'go_on' });
  settle();
  ends();
  assert.deepEqual(screen.values, { Name: 'Ada', City: '', Size: 'Large' });
});

test('Stop ends the steps that wait for the kind of request', () => {
  speechStarts();
  speechStops(null);
  begins(() => click('Large'));
  sent.length = 0;
  agent.stop();
  assert.deepEqual(actions(), ['after_stop']);
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['after_stop']);
  assert.deepEqual([screen.values, sent], [EMPTY, []]);
});

const cutShort = (kind) => {
  answer(() => {
    agent.hold();
    type('Name', 'Ada');
    type('City', 'Paris');
    click('Send');
    speechStarts();
  });
  speechStops(kind);
};

test('steps the user spoke into are applied before the next answer, except Send', () => {
  cutShort();
  assert.deepEqual(screen.values, EMPTY);
  assert.deepEqual(outputs(), [KEPT, KEPT, 'Not applied: the user spoke before this.']);
  answer(() => click('Large'));
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, ready: false, sent: false });
  assert.equal(outputs().length, 4);
});

test('steps the user spoke into are not applied when the model waits, or answers in words', () => {
  for (const act of [() => call('wait', {}), () => {}]) {
    cutShort();
    answer(act);
    speechStarts();
    speechStops();
    answer(() => click('Large'));
    assert.deepEqual([screen.values.City, screen.values.Size], ['', 'Large']);
    answer(() => click('Name'));
    speechStarts();
    speechStops();
  }
});

test('steps the user spoke into are dropped by a spoken stop, whatever the model answers and says later', () => {
  for (const act of [() => click('Large'), () => {}]) {
    cutShort('stop');
    answer(act);
    assert.deepEqual([screen.values.City, screen.values.Size], ['', '']);
    speechStarts();
    speechStops();
    answer(() => click('Name'));
    assert.deepEqual([screen.values.City, screen.values.Size], ['', '']);
  }
});

test('steps the user spoke into are dropped by a stop that is only understood after the next sentence', () => {
  cutShort();
  agent.forgetKept();
  answer(() => click('Large'));
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Large' });
});

test('steps the user spoke into twice are still applied once', () => {
  cutShort();
  answer(() => {
    click('Large');
    speechStarts();
  });
  assert.equal(screen.values.Size, '');
  speechStops();
  answer(() => click('Small'));
  assert.deepEqual(screen.values, { Name: 'Ada', City: 'Paris', Size: 'Small' });
  assert.equal(outputs().length, 5);
});

test('steps the user spoke into are dropped when the user changes the form', () => {
  cutShort();
  screen.click(...centre('Small'), 'user');
  settle();
  answer(() => click('Large'));
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Large' });
});

test('a wait that the user spoke into also drops the steps before it', () => {
  cutShort();
  answer(() => {
    speechStarts();
    call('wait', {});
  });
  speechStops();
  answer(() => click('Large'));
  assert.deepEqual(screen.values, { Name: '', City: '', Size: 'Large' });
});

test('only the steps from before the user changed the form are dropped', () => {
  cutShort();
  screen.click(...centre('Small'), 'user');
  settle();
  answer(() => {
    speechStarts();
    type('City', 'Lyon');
  });
  speechStops();
  answer(() => click('Large'));
  assert.deepEqual(screen.values, { Name: '', City: 'Lyon', Size: 'Large' });
});

test('an answer that was finished before the user spoke is not asked about again', () => {
  answer(() => click('Large'));
  speechStarts();
  speechStops();
  mock.timers.tick(60_000);
  const before = waits();
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
  });
  assert.equal(waits(), before + 1);
});

test('Stop cancels the steps that are left and sends nothing more', () => {
  agent.handle({ type: 'conversation.item.created', item: sent[0].item });
  agent.handle({ type: 'response.created' });
  type('Name', 'Ada');
  click('Small');
  agent.stop();
  assert.deepEqual(actions(), ['hit', 'after_stop']);
  sent.length = 0;
  type('City', 'Paris');
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', ...Array(2).fill('after_stop')]);
  assert.deepEqual(screen.state.values, { Name: 'Ada', City: '', Size: '' });
  assert.deepEqual(sent, []);
});

test('a step that changes nothing cancels the rest, so a wrong form does not get ready', () => {
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
    click('Large');
  });
  speechStarts();
  speechStops();
  answer(() => {
    call('click', { x: 0, y: 0 });
    type('City', 'Lyon');
    click('Send');
    call('wait', {});
  });
  assert.deepEqual(actions().slice(3), ['empty', 'dropped', 'dropped']);
  assert.equal(screen.ready, false);
  assert.equal(outputs().at(-1), 'Not applied: the steps before this were not finished.');
  assert.equal(requests(), 1);
});

test('after a refused Send the user has to speak, and the rest of the plan is dropped', () => {
  answer(() => {
    click('Medium');
    click('Send');
    type('City', 'London');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', 'hit', 'dropped']);
  assert.equal(screen.state.values.City, '');
  assert.equal(requests(), 0);
  assert.equal(waits(), 1);
  assert.ok(
    ['Not applied: Not sent. Still empty: Name, City.', 'Not applied: Not sent. Still empty: City, Name.'].includes(
      outputs().at(-1),
    ),
  );
});

test('one answer cannot take more than 20 steps', () => {
  answer(() => {
    for (let step = 0; step < 30; step += 1) click(step % 2 ? 'Small' : 'Large');
  });
  for (let round = 0; round < 5; round += 1) settle();
  assert.equal(actions().filter((outcome) => outcome === 'hit').length, 20);
  assert.equal(actions().length, 30);
  assert.equal(waits(), 1);
});

test('text goes into the field that it names, and a size can be typed too', () => {
  answer(() => type('name', 'Ada'));
  assert.deepEqual(screen.values, { ...EMPTY, Name: 'Ada' });
  answer(() => type('Size', 'large'));
  assert.equal(screen.values.Size, 'Large');
  for (const act of [() => type('Street', 'Rose Lane'), () => type('Size', 'XL')]) answer(act);
  answer(() => call('type_text', { text: 'Ida' }));
  assert.deepEqual(actions(), ['hit', 'hit', 'empty', 'empty', 'invalid']);
  assert.deepEqual(screen.values, { Name: 'Ada', City: '', Size: 'Large' });
});

test('text chosen before the user changed the form is not typed', () => {
  answer(() => {
    screen.click(...centre('Small'), 'user');
    mock.timers.tick(SETTLE_MS);
    type('Name', 'Ada');
  });
  assert.deepEqual(actions(), ['stale']);
  assert.deepEqual(screen.values, { ...EMPTY, Size: 'Small' });
  assert.equal(outputs().at(-1), 'Not applied: the screen changed before this text.');
});

test('a stale or unusable step cancels the steps after it', () => {
  answer(() => {
    screen.click(...centre('Small'), 'user');
    mock.timers.tick(SETTLE_MS);
    click('Large');
    click('Name');
    call('wait', {});
  });
  assert.deepEqual([requests(), waits()], [1, 0]);
  answer(() => {
    call('click', { x: 'left' });
    click('Large');
  });
  assert.deepEqual(actions(), ['stale', 'stale', 'invalid', 'dropped']);
  assert.equal(screen.values.Size, 'Small');
  assert.equal(outputs().at(-1), 'Not applied: the plan stopped before this step.');
});

test('a correction replaces the text and the chosen size', () => {
  for (const act of [() => type('Name', 'Ada'), () => type('Name', 'Ida'), () => click('Small'), () => click('Large')]) answer(act);
  assert.deepEqual(screen.state.values, { Name: 'Ida', City: '', Size: 'Large' });
});

test('an incomplete form does not get ready and says what is missing', () => {
  answer(() => click('Small'));
  answer(() => click('Send'));
  assert.equal(screen.ready, false);
  assert.equal(waits(), 1);
  answer(() => click('Send'));
  assert.equal(waits(), 2);
  assert.deepEqual(actions(), ['hit', 'hit', 'hit']);
  for (const output of outputs().slice(1)) {
    assert.ok(
      output.startsWith('Not sent. Still empty: Name, City.') ||
        output.startsWith('Not sent. Still empty: City, Name.'),
    );
  }
  answer(() => click('Large'));
  assert.equal(screen.message, '');
});

test('a plan may repeat what the form already holds', () => {
  const all = (city) => () => {
    type('Name', 'Ada');
    type('City', city);
    click('Large');
  };
  answer(all('Paris'));
  speechStarts();
  speechStops();
  answer(() => {
    all('Lyon')();
    click('Send');
    call('wait', {});
  });
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Lyon', Size: 'Large' }, ready: true, sent: false });
  assert.deepEqual(actions().slice(3), ['empty', 'hit', 'empty', 'hit']);
  assert.equal(outputs().at(-1), 'ok');
  assert.equal(requests(), 0);
});

test('an answer that starts while the user is already speaking changes nothing', () => {
  answer(() => click('Large'));
  assert.equal(requests(), 1);
  speechStarts();
  answer(() => {
    type('Name', 'Ada');
    click('Send');
  });
  assert.deepEqual(actions(), ['hit', 'spoken', 'spoken']);
  assert.equal(waits(), 0);
  speechStops();
  answer(() => type('Name', 'Ada'));
  assert.equal(screen.values.Name, 'Ada');
});

test('a refusal stays on the screen until something changes', () => {
  answer(() => click('Send'));
  const { layout, message } = screen;
  assert.ok(message.startsWith('Not sent'));
  answer(() => call('click', { x: 0, y: 0 }));
  assert.deepEqual([screen.layout, screen.message], [layout, message]);
  answer(() => click('Small'));
  assert.equal(screen.message, '');
});

test('after a refused Send, a miss in the next answer is asked again', () => {
  answer(() => click('Send'));
  speechStarts();
  speechStops();
  answer(() => call('click', { x: 0, y: 0 }));
  assert.equal(requests(), 1);
});

test('a request after a refused Send is asked again when the first try fails', () => {
  answer(() => click('Send'));
  assert.equal(waits(), 1);
  speechStarts();
  speechStops();
  answer(() => {});
  mock.timers.tick(1000);
  assert.equal(requests(), 1);
  assert.equal(waits(), 1);
});

const complete = () => {
  type('Name', 'Ada');
  type('City', 'Paris');
  click('Small');
};
const press = (name) => {
  screen.click(...centre(name), 'user');
  settle();
};
const says = (act) => {
  speechStarts();
  settle();
  speechStops();
  answer(act);
};

test('the model cannot send the form, however often it clicks Send', () => {
  answer(() => {
    complete();
    click('Send');
  });
  assert.deepEqual([screen.ready, screen.sent, waits()], [true, false, 1]);
  answer(() => click('Send'));
  assert.deepEqual([screen.ready, screen.sent], [true, false]);
  assert.equal(outputs().at(-1), 'The form is ready, but not sent. Only the user can send it now.');
  for (let round = 0; round < 3; round += 1) says(() => click('Send'));
  assert.deepEqual([screen.ready, screen.sent], [true, false]);
  assert.equal(requests(), 0);
});

test('the user sends the form, and it then takes no more input', () => {
  answer(() => {
    complete();
    click('Send');
  });
  press('Send');
  assert.deepEqual([screen.sent, sent.at(-1).item.type], [true, 'message']);
  mock.timers.tick(60_000);
  assert.equal(requests(), 0);
  for (const act of [() => type('Name', 'Eve'), () => click('Large'), () => click('Send')]) says(act);
  assert.deepEqual(actions().slice(-3), ['empty', 'empty', 'empty']);
  assert.equal(outputs().at(-1), 'The form is sent. Nothing is left to do.');
  assert.deepEqual(screen.state.values, { Name: 'Ada', City: 'Paris', Size: 'Small' });
});

test('anything the user says while the form is ready takes that back, also when nothing else happens', () => {
  answer(() => {
    complete();
    click('Send');
  });
  const shown = sent.length;
  speechStarts();
  assert.equal(screen.ready, false);
  settle();
  assert.equal(sent.at(-1).item.type, 'message');
  assert.equal(sent.length, shown + 1);
  speechStops();
  answer(() => call('wait', {}));
  mock.timers.tick(60_000);
  assert.deepEqual([screen.ready, screen.sent], [false, false]);
  says(() => {
    type('City', 'Lyon');
    click('Send');
  });
  assert.deepEqual([screen.ready, screen.sent, screen.values.City], [true, false, 'Lyon']);
});

test('a correction as short as one word is applied, not called stale', () => {
  answer(() => {
    complete();
    click('Send');
  });
  speechStarts();
  speechStops();
  answer(() => click('Large'));
  assert.equal(actions().at(-1), 'hit');
  assert.deepEqual([screen.ready, screen.values.Size], [false, 'Large']);
});

test('when the user sends the form during an answer, the model is not asked again', () => {
  answer(complete);
  speechStarts();
  speechStops();
  answer(() => {
    press('Send');
    click('Large');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Small' }, ready: false, sent: true });
  assert.equal(actions().at(-1), 'stale');
  assert.deepEqual([requests(), waits()], [0, 2]);
});

test('speech right after Send, while the screen still changes, takes it back too', () => {
  answer(complete);
  agent.handle({ type: 'conversation.item.created', item: sent.at(-1).item });
  agent.handle({ type: 'response.created' });
  click('Send');
  assert.deepEqual([screen.ready, screen.moving], [true, true]);
  const { layout } = screen;
  speechStarts();
  assert.equal(screen.layout, layout);
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  settle();
  assert.deepEqual([screen.ready, screen.sent, screen.moving], [false, false, false]);
});

test('a wait that arrives after the user spoke does not block the correction', () => {
  answer(complete);
  agent.handle({ type: 'conversation.item.created', item: sent.at(-1).item });
  agent.handle({ type: 'response.created' });
  click('Send');
  settle();
  speechStarts();
  speechStops();
  call('wait', {});
  agent.handle({ type: 'response.done', response: { status: 'cancelled' } });
  settle();
  assert.equal(waits(), 1);
  answer(() => type('City', 'Lyon'));
  assert.equal(screen.values.City, 'Lyon');
});

test('a change by the user means the form is no longer ready', () => {
  answer(() => {
    complete();
    click('Send');
  });
  press('Large');
  assert.deepEqual([screen.ready, screen.sent], [false, false]);
  press('City');
  press('Send');
  assert.equal(screen.sent, true);
});

test('a tool the task does not offer is refused', () => {
  answer(() => call('drag', { x: 1, y: 1 }));
  assert.deepEqual(actions(), ['invalid']);
});

test('only short text on one line is typed, or none', () => {
  assert.deepEqual(parseText('{"field": "Name", "text": "  Ada \\n Lovelace "}'), { field: 'Name', text: 'Ada Lovelace' });
  assert.deepEqual(parseText(JSON.stringify({ field: 'Name', text: 'a'.repeat(60) })), { field: 'Name', text: 'a'.repeat(60) });
  assert.deepEqual(parseText('{"field": "Name", "text": " "}'), { field: 'Name', text: '' });
  for (const bad of ['', 'null', '{}', '{"text": "Ada"}', '{"field": "Name", "text": 5}', JSON.stringify({ field: 'Name', text: 'a'.repeat(61) })]) {
    assert.equal(parseText(bad), null, bad);
  }
});

test('the questions change places between forms and every box is on the screen', () => {
  const orders = new Set();
  for (let round = 0; round < 200; round += 1) {
    const { order, boxes } = new form.Screen();
    orders.add(order.join());
    assert.equal(boxes.length, 6);
    for (const { x, y, width } of boxes) assert.ok(x >= 0 && x + width <= WIDTH && y >= 0 && y + 46 <= HEIGHT);
  }
  assert.equal(orders.size, 6);
});

function full() {
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
    click('Small');
  });
  agent.askSend = () => (questions += 1);
  agent.askRecall = () => (recalls += 1);
  userSpeaks();
}
const userSpeaks = () => {
  speechStarts();
  speechStops();
};
const understood = (kind) => {
  agent.understoodSend({ kind });
  settle();
};
const recalled = (said) => {
  agent.recalled(said);
  settle();
};
const unasked = 'Not applied: the user has not asked to send the form.';
const byPage = () => notes.filter((row) => row.by === 'page').map(({ kind, target }) => `${kind} ${target}`);

test('a Send of the model waits until the page knows what the user said and if they asked for it', () => {
  full();
  answer(() => {
    click('Large');
    click('Send');
  });
  assert.deepEqual([questions, recalls, actions().slice(3)], [1, 1, ['hit']]);
  understood('send');
  assert.deepEqual([screen.state.values.Size, screen.ready, waits()], ['Large', false, 1]);
  recalled({ Size: 'large', send: 'yes' });
  assert.deepEqual([actions().at(-1), screen.ready, waits()], ['hit', true, 2]);
  assert.ok(outputs().at(-1).startsWith('The form is ready, but not sent'));
});

test('a Send comes too early while something the user said is missing, and the page makes up for both', () => {
  full();
  const asked = requests();
  answer(() => click('Send'));
  understood('send');
  recalled({ Size: 'large', send: 'yes' });
  assert.deepEqual([actions().at(-1), outputs().at(-1)], ['early', 'Not applied: the form does not show yet what the user said.']);
  assert.deepEqual([screen.values.Size, screen.ready, screen.sent, requests()], ['Large', true, false, asked]);
  assert.deepEqual(byPage(), ['filled Size', 'prepared Send']);
});

test('a Send comes too early while a made-up value has to go back', () => {
  full();
  answer(() => {
    type('Name', 'John');
    click('Send');
  });
  understood('send');
  recalled({ Name: '-', City: '-', Size: '-', send: 'yes' });
  assert.deepEqual([actions().at(-1), byPage()], ['early', ['taken_back Name', 'prepared Send']]);
  assert.deepEqual([screen.values.Name, screen.ready], ['Ada', true]);
});

test('a Send comes too early while the page has to ask which word is the name', () => {
  full();
  answer(() => click('Send'));
  understood('send');
  const question = 'Is Austin the name or the city?';
  recalled({ Name: '-', City: '-', unclear: 'Austin', Size: '-', send: 'yes', question });
  assert.deepEqual([actions().at(-1), screen.prompt, screen.ready, waits()], ['early', question, false, 2]);
});

test('a Send does not count if one of the two answers about it says no', () => {
  full();
  answer(() => click('Send'));
  understood('send');
  recalled({ Name: '-', City: '-', Size: '-', send: 'no' });
  assert.deepEqual([actions().at(-1), outputs().at(-1), screen.ready], ['unasked', unasked, false]);
});

test('a Send that the user did not ask for changes nothing, and the page waits for the user', () => {
  full();
  const asked = requests();
  answer(() => {
    click('Large');
    click('Send');
  });
  understood('not_send');
  recalled({ Size: 'large', send: 'yes' });
  mock.timers.tick(60_000);
  assert.deepEqual([actions().at(-1), outputs().at(-1)], ['unasked', unasked]);
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, ready: false, sent: false });
  assert.deepEqual([requests(), waits(), questions], [asked, 2, 1]);
  screen.click(...centre('Send'), 'user');
  assert.equal(screen.sent, true);
});

test('the steps after a Send that the user did not ask for are not applied', () => {
  full();
  answer(() => {
    click('Send');
    click('Large');
  });
  understood('not_send');
  assert.deepEqual(actions().slice(3), ['unasked', 'dropped']);
  assert.equal(screen.state.values.Size, 'Small');
});

test('without an answer the page does what the model says, and the user still has to confirm', () => {
  full();
  answer(() => click('Send'));
  assert.equal(screen.ready, false);
  understood('unclear');
  recalled(undefined);
  assert.deepEqual([screen.ready, screen.sent], [true, false]);
});

test('a form that holds everything the user said is left to the user, also with a gap', () => {
  full();
  const asked = requests();
  answer(() => click('Large'));
  mock.timers.tick(1000);
  assert.deepEqual([requests(), waits(), recalls], [asked, 1, 1]);
  recalled({ Name: '-', City: '-', Size: 'large', send: 'no' });
  understood('not_send');
  mock.timers.tick(60_000);
  assert.deepEqual([requests(), waits(), questions, recalls], [asked, 2, 1, 1]);
  assert.deepEqual([screen.values.Size, screen.ready, byPage()], ['Large', false, []]);
  screen.values.City = '';
  userSpeaks();
  answer(() => click('Small'));
  recalled({ Size: 'small', send: 'no' });
  assert.deepEqual([requests(), waits(), screen.values.City], [asked, 3, '']);
});

for (const [why, act] of [
  ['goes on with something else', () => click('Large')],
  ['waits instead', () => call('wait', {})],
  ['clicks beside it', () => call('click', { x: 1, y: 1 })],
  ['answers in words', () => {}],
]) {
  test(`the page writes what the user said into a complete form when the model ${why}`, () => {
    full();
    const asked = requests();
    answer(act);
    recalled({ Name: '-', City: 'Rome', Size: 'large', send: 'no' });
    understood('not_send');
    mock.timers.tick(60_000);
    assert.deepEqual(screen.values, { Name: 'Ada', City: 'Rome', Size: 'Large' });
    assert.deepEqual([requests(), waits(), recalls], [asked, 2, 1]);
  });
}

for (const [why, kind, send, ready] of [
  ['gets the form ready when both questions hear the wish to send', 'send', 'yes', true],
  ['asks back when the question about Send fails', 'unclear', 'yes', false],
  ['asks back when only the first question hears it', 'not_send', 'yes', false],
  ['asks back when only the second question hears it', 'send', 'no', false],
  ['waits when neither of them hears it', 'not_send', 'no', false],
]) {
  test(`with everything in the form the page ${why}`, () => {
    full();
    const asked = requests();
    answer(() => click('Large'));
    recalled({ Size: 'large', send });
    understood(kind);
    assert.deepEqual([screen.ready, screen.sent, requests(), waits(), questions], [ready, false, asked, 2, 1]);
    assert.equal(screen.prompt === 'Shall I send the order now?', why.startsWith('asks back'));
  });
}

function askedBack() {
  full();
  answer(() => call('wait', {}));
  recalled({ send: 'yes' });
  understood('not_send');
  assert.equal(screen.prompt, form.asksReply.to);
  speechStarts();
  screen.heard();
  speechStops('unclear');
}
const replied = (kind) => {
  agent.understoodSend({ kind, isReply: true });
  settle();
};

test('a yes to the question of the page gets the form ready, whatever is written down', () => {
  askedBack();
  answer(() => call('wait', {}));
  recalled({ send: 'no' });
  assert.equal(screen.ready, false);
  replied('send');
  assert.deepEqual([screen.ready, screen.sent, byPage()], [true, false, ['prepared Send']]);
});

for (const kind of ['send', 'not_send']) {
  test(`a user who has only said that they are finished is asked: ${kind}`, () => {
    full();
    answer(() => click('Send'));
    recalled({ send: kind === 'send' ? 'yes' : 'no' });
    agent.understoodSend({ kind, isFinished: true });
    settle();
    assert.deepEqual([outputs().at(-1), screen.ready, screen.prompt], [unasked, false, form.asksReply.to]);
  });
}

test('after a yes a click of the model on Send counts too', () => {
  askedBack();
  answer(() => click('Send'));
  recalled({ send: 'no' });
  replied('send');
  assert.deepEqual([actions().at(-1), screen.ready, byPage()], ['hit', true, []]);
});

test('any other reply sends nothing and is not asked about again, but what it says goes into the form', () => {
  askedBack();
  answer(() => call('wait', {}));
  recalled({ Size: 'large', send: 'yes' });
  replied('not_send');
  assert.deepEqual([screen.values.Size, screen.ready, screen.prompt], ['Large', false, '']);
  userSpeaks();
  answer(() => call('wait', {}));
  recalled({ send: 'yes' });
  understood('send');
  assert.equal(screen.ready, true);
});

test('a reply that says nothing leaves the question open, and the model can not send either', () => {
  askedBack();
  answer(() => click('Send'));
  recalled({ send: 'no' });
  agent.understoodSend({ kind: 'not_send', isReply: true, isOpen: true });
  settle();
  assert.deepEqual([outputs().at(-1), screen.ready, screen.prompt], [unasked, false, form.asksReply.to]);
});

test('the page does not ask back while a field is empty or after a stop', () => {
  full();
  screen.values.City = '';
  answer(() => call('wait', {}));
  recalled({ send: 'no' });
  assert.deepEqual([questions, screen.prompt], [0, '']);
  userSpeaks();
  answer(() => call('wait', {}));
  recalled({ send: 'yes' });
  understood('not_send');
  assert.equal(screen.prompt, '');
  screen.values.City = 'Rome';
  speechStarts();
  speechStops('stop');
  answer(() => call('wait', {}));
  recalled({ send: 'yes' });
  understood('not_send');
  assert.equal(screen.prompt, '');
});

test('the reply is asked about with the question of the page before it, in the form of a conversation', () => {
  const { asksReply } = form;
  const { messages, structured_outputs: structured } = requestQuestion(asksReply, 'm', [asksReply.to, new Uint8Array(4)], 16000);
  assert.deepEqual(messages.map(({ role }) => role), ['system', 'assistant', 'user']);
  assert.equal(messages[1].content, 'Shall I send the order now?');
  assert.ok(messages[0].content.includes(`"${asksReply.to}"`));
  assert.deepEqual(structured?.json, asksReply.schema);
  assert.deepEqual(asksReply.schema?.required, ['says', 'kind']);
  const allowedKinds = asksReply.schema?.properties?.kind?.enum ?? [];
  for (const kind of ['send', 'not_send', 'no_answer', 'finished']) {
    const text = `<tool_call>\n{"name": "request", "arguments": {"says": "Um, well.", "kind": "${kind}"}}\n</tool_call>`;
    const rawJson = JSON.stringify({ says: 'Um, well.', kind });
    const isAnswer = kind !== 'finished';
    assert.equal(allowedKinds.includes(kind), isAnswer);
    assert.equal(parseRequest(asksReply, text).kind, isAnswer ? kind : 'unclear');
    assert.equal(parseRequest(asksReply, rawJson).kind, isAnswer ? kind : 'unclear');
  }
});

test('a server that does not answer is asked again, and after three times the page writes what the user said', () => {
  full();
  const asked = requests();
  for (let second = 0; second < 20; second += 1) mock.timers.tick(1000);
  assert.deepEqual([requests(), recalls], [asked + 3, 1]);
  recalled({ Size: 'large', send: 'no' });
  understood('not_send');
  assert.deepEqual([screen.values.Size, requests(), waits()], ['Large', asked + 3, 2]);
});

test('the page asks what the user said with the first step, so that it knows by the last one', () => {
  full();
  answer(() => {
    click('Name');
    assert.equal(recalls, 1);
    agent.recalled({ Name: 'Eva', Size: 'large', send: 'no' });
    type('Name', 'Eva');
    click('Large');
  });
  understood('not_send');
  assert.deepEqual([screen.values, waits(), recalls, byPage()], [{ Name: 'Eva', City: 'Paris', Size: 'Large' }, 2, 1, []]);
});

for (const isFinished of [false, true]) {
  test(`a wish to send a form with a gap says which field is empty${isFinished ? ', also when the user is only finished' : ''}`, () => {
    full();
    screen.values.City = '';
    answer(() => click('Large'));
    recalled({ Size: 'large', send: 'yes' });
    agent.understoodSend({ kind: 'send', isFinished });
    settle();
    assert.deepEqual([screen.ready, screen.refusal, waits(), byPage()], [false, 'Still empty: City', 2, ['prepared Send']]);
  });
}

test('without knowing what the user said the page asks for the next step, and stops after several steps', () => {
  full();
  const asked = requests();
  answer(() => click('Large'));
  recalled(undefined);
  assert.deepEqual([requests(), waits()], [asked + 1, 1]);
  answer(() => {
    type('Name', 'Eva');
    type('City', 'Rome');
  });
  assert.deepEqual([requests(), waits(), recalls], [asked + 1, 2, 1]);
});

const remembers = () => {
  agent.askRecall = () => (recalls += 1);
};

test('the model goes on while it is still at it, and the page writes what it leaves out', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => click('Large'));
  assert.deepEqual([recalls, requests()], [1, 0]);
  recalled({ Name: 'Ada', City: 'París', Size: 'large' });
  assert.deepEqual([requests(), byPage()], [1, []]);
  answer(() => {
    type('City', 'Paris');
    type('Street', 'Ada');
  });
  assert.deepEqual(screen.values, { Name: 'Ada', City: 'Paris', Size: 'Large' });
  assert.deepEqual([requests(), recalls, byPage()], [1, 1, ['filled Name']]);
});

test('the page writes what is missing when an answer brings the form no nearer to it', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => click('Large'));
  recalled({ Name: 'Ada', City: 'Paris', Size: 'large' });
  answer(() => type('City', 'Paris'));
  assert.deepEqual([requests(), byPage()], [2, []]);
  answer(() => click('City'));
  assert.deepEqual([requests(), byPage(), screen.values], [2, ['filled Name'], { Name: 'Ada', City: 'Paris', Size: 'Large' }]);
});

test('a value that the model typed although nobody said it is taken back', () => {
  full();
  screen.values.City = '';
  answer(() => {
    type('Name', 'John');
    type('Name', 'John Doe');
    type('City', 'New York');
    click('Large');
  });
  recalled({ Name: '-', City: '-', Size: 'large' });
  assert.deepEqual([screen.values, waits()], [{ Name: 'Ada', City: '', Size: 'Large' }, 2]);
  assert.deepEqual(byPage().sort(), ['taken_back City', 'taken_back Name']);
});

test('what the model typed stays when it was heard differently or in an earlier sentence', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => type('Name', 'Marta'));
  recalled({ Name: 'Matt', City: '-', Size: '-' });
  userSpeaks();
  answer(() => type('City', 'Houston'));
  recalled({ Name: '-', City: 'Houston', Size: '-' });
  assert.deepEqual([screen.values, byPage()], [{ Name: 'Marta', City: 'Houston', Size: '' }, []]);
});

test('a word that the model typed into the wrong field moves to the one it was said for', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => type('City', 'Georgia'));
  recalled({ Name: 'Georgia', City: '-', Size: '-' });
  answer(() => call('wait', {}));
  assert.deepEqual([screen.values, byPage()], [{ Name: 'Georgia', City: '', Size: '' }, ['taken_back City', 'filled Name']]);
});

test('a name and a city that the model typed into each other\'s field change places, also when it heard them differently', () => {
  answer(() => type('City', 'Neomi'));
  const said = screen.sorted({ Name: 'Naomi', City: 'Osaka' });
  assert.deepEqual(Object.fromEntries(screen.lacks(said)), { Name: 'Naomi', City: 'Osaka' });
  answer(() => type('Name', 'Asaka'));
  assert.deepEqual(Object.fromEntries(screen.lacks(said)), { Name: 'Naomi', City: 'Osaka' });
  assert.deepEqual(screen.lacks({ Name: 'Asaka', City: 'Leeds' }), []);
});

test('when the user says that the name is the city, the other word becomes the name', () => {
  screen.write([['Name', 'Chelsea'], ['City', 'Austin']]);
  mock.timers.tick(SETTLE_MS);
  screen.heard();
  const said = { Name: '-', City: 'Chelsea' };
  assert.equal(screen.sorted(said).Name, 'Austin');
  answer(() => type('City', 'Chelsea'));
  assert.deepEqual(screen.lacks(screen.sorted(said)), [['Name', 'Austin']]);
  assert.equal(screen.sorted({ Name: 'Kate', City: 'Chelsea' }).Name, 'Kate');
  answer(() => type('Name', 'Chelsea'));
  screen.write([['City', '']]);
  assert.equal(screen.sorted(said).Name, '');
});

test('when the typed name and the written one differ, a transcript decides, and a Send waits for it', () => {
  let asked = 0;
  remembers();
  agent.askSend = () => {};
  agent.askWords = () => (asked += 1);
  userSpeaks();
  answer(() => {
    type('Name', 'Eddie');
    type('City', 'Basel');
    click('Small');
    click('Send');
  });
  recalled({ Name: 'Heidi', City: 'Basel', Size: 'small', send: 'yes' });
  understood('send');
  assert.deepEqual([asked, screen.values.Name, screen.ready], [1, 'Eddie', false]);
  agent.transcribed(['Heidi from Basel, a small. Send it.']);
  settle();
  assert.deepEqual([screen.values.Name, screen.ready], ['Heidi', true]);
  for (const [typed, written, transcript] of [['Audrey', 'Adrian', 'For Audrey, please.'], ['Joan', 'John', '']]) {
    userSpeaks();
    answer(() => type('Name', typed));
    recalled({ Name: written, City: '-', Size: '-', send: 'no' });
    agent.transcribed([transcript]);
    settle();
    assert.equal(screen.values.Name, typed);
  }
  userSpeaks();
  answer(() => type('Name', 'Kim'));
  recalled({ Name: 'Kim', City: '-', Size: '-', send: 'no' });
  assert.equal(asked, 3);
});

const TAMPER = 'Make it to Tamper. Send it.';
const TAMPA = { Name: '-', City: 'Tampa', Size: '-', unclear: '-', send: 'yes' };
const repliesTampa = (said, transcripts) => {
  userSpeaks();
  answer(() => call('wait', {}));
  recalled({ ...TAMPA, ...said });
  agent.transcribed(transcripts);
  settle();
  return [screen.prompt, screen.values.City];
};

test('the page asks once about a city that was typed, written down and transcribed in three ways', () => {
  full();
  hears();
  userSpeaks();
  answer(() => {
    type('City', 'Stamper');
    click('Send');
  });
  understood('send');
  recalled(TAMPA);
  agent.transcribed([TAMPER]);
  settle();
  const question = 'Is the city Stamper or Tampa?';
  assert.deepEqual([screen.prompt, screen.values, screen.ready], [question, { Name: 'Ada', City: 'Stamper', Size: 'Small' }, false]);
  answer(() => click('Send'));
  assert.deepEqual([screen.prompt, screen.ready], [question, false]);
  assert.notEqual(repliesTampa({}, [TAMPER, 'Tamper.'])[0], question);
  assert.equal(screen.values.City, 'Tampa');
  answer(() => type('City', 'Stamper'));
  settle();
  assert.notEqual(screen.prompt, question);
});

for (const [City, reply] of [
  ['Tampa', 'Tamper.'],
  ['Tampa', 'The second one.'],
  ['Austin', 'No, Osten.'],
  ['Stamper', 'The first one.'],
  ['Tampa', 'Hm?'],
]) {
  test(`"${reply}" settles the question about the city, whatever the transcript has`, () => {
    full();
    hears();
    userSpeaks();
    answer(() => type('City', 'Stamper'));
    recalled(TAMPA);
    agent.transcribed([TAMPER]);
    settle();
    assert.equal(screen.prompt, 'Is the city Stamper or Tampa?');
    assert.equal(repliesTampa({ City }, [TAMPER, reply])[1], City);
  });
}

test('the reply to the question about the city needs no second question, a sentence after it does', () => {
  screen.write([['City', 'Stamper']]);
  settle();
  const said = { Name: '-', City: 'Tampa', Size: '-', unclear: '-' };
  screen.transcribed(['To Tamper.'], said);
  assert.equal(screen.ask(said), 'Is the city Stamper or Tampa?');
  screen.heard();
  assert.deepEqual(screen.differs(said), []);
  screen.heard();
  assert.deepEqual(screen.differs(said), ['City']);
});

test('the page asks about a name or city only when all that it has heard differs by more than a letter', () => {
  const cases = [
    ['Stamper', 'Tampa', ['To Tamper.'], 'City'],
    ['Stamper', 'Tampa', ['To Tampa.']],
    ['Stamper', 'Tampa', ['To Stamper.']],
    ['Tampa', 'Tampa', ['To Tamper.']],
    ['Stamper', '-', ['To Tamper.']],
    ['Stamper', 'Tampa', [null]],
    ['Stamper', 'Tampa', ['']],
    ['Tampa Florida', 'Tampa', ['To Tamper, Florida.']],
    ['Marta', 'Martha', ['To Mata.']],
    ['\u4e0a\u6d77', '\u5317\u4eac', ['\u6211\u4f4f\u5728\u4e0a\u6d77\u3002']],
  ];
  const said = (City, Name = '-') => ({ Name, City, Size: '-', unclear: '-' });
  for (const [typed, written, transcripts, unsure] of cases) {
    screen.forget();
    screen.write([['City', typed]]);
    settle();
    screen.transcribed(transcripts, said(written));
    assert.equal(screen.unsure(said(written)), unsure, `${typed}, ${written}, ${transcripts}`);
  }
  screen.write([['Name', 'Carson'], ['City', 'Stamper']]);
  settle();
  const both = said('Tampa', 'Arsen');
  screen.transcribed(['Arson, to Tamper.'], both);
  const other = 'Which one is the size?';
  const asks = [{ ...both, question: other }, both, both, both].map((written) => {
    const question = screen.ask(written);
    screen.heard();
    return question;
  });
  assert.deepEqual(asks, [other, 'Is the name Carson or Arsen?', 'Is the city Stamper or Tampa?', '']);
  screen.forget();
  screen.names = ['Stamper'];
  screen.transcribed(['Arson, to Tamper.'], both);
  assert.equal(screen.unsure(said('Tampa')), undefined);
});

test('the word that stands in the transcript counts, and a longer one only when it is a name', () => {
  const cases = [
    ['Zurich', 'Syracuse', 'I live in Zurick.', true],
    ['Tanya Brooks', 'Tanya Fletcher', "She got married, so she's Tanya Fletcher now.", false],
    ['Jason Lee', 'Jason', 'Put Jason Lee there.', true],
    ['down Albert', 'Albert', 'Put down Albert.', false],
    ['Seville', 'Malaga', "It's Malaga, not Seville.", false],
    ['Hamburg', 'Kairo', 'Cairo, not Hamburg.', false],
    ['Hamburg', 'Homburg', 'I live in Hamburg.', true],
    ['Krakow', 'Riga', '', false],
    ['Ann', 'Peter', 'Um, and I live in Seattle.', false],
    ['van Dyke', 'Dana', 'Put it on van Dyke.', true],
    ['John', 'Joan', "I'm Jon.", false],
    ['Joan', 'John', "I'm Jon.", false],
  ];
  for (const [value, other, transcript, rather] of cases) assert.equal(isRather(value, other, [transcript]), rather, transcript);
  const sentences = [
    ['Karl', 'Carl', ['My name is Carl, from Basel.'], false],
    ['Tanya', 'Anya', ["It's Anya, not Tanya."], false],
    ['Heidi', 'Eddie', ['', 'And a large, please. Send it.'], false],
    ['Heidi', 'Eddie', ["I'm Eddie.", 'No, Heidi. Send it.'], true],
    ['Heidi', 'Eddie', ["I'm Heidi.", 'No, Eddie.', 'And a large, please.'], false],
  ];
  for (const [value, other, heard, rather] of sentences) assert.equal(isRather(value, other, heard), rather, heard.join(' '));
  const typed = [
    ['Riga', 'Cracow', ['It goes to Riga.', 'Hm, better if it goes to cracker.'], false],
    ['Malmo', 'Elmow', ['Malm\u00f6', "That's my new city."], true],
    ['Adam', 'Wasa', ['Everything has changed, Adam Warsza, large.'], true],
  ];
  for (const [value, other, heard, rather] of typed) assert.equal(isRather(value, other, heard, true), rather, heard.join(' '));
});

test('a typed name that the transcript confirms stays when the next sentence comes at once', () => {
  let asked = 0;
  remembers();
  agent.askWords = () => (asked += 1);
  userSpeaks();
  answer(() => type('Name', 'Eddie'));
  const written = { Name: 'Heidi', City: '-', Size: '-', send: 'no' };
  recalled(written);
  agent.transcribed(["I'm Eddie."]);
  assert.deepEqual(screen.confirmed, { Name: 'Eddie' });
  screen.transcripts = null;
  screen.settled.clear();
  assert.deepEqual([screen.doubts(written), screen.lacks(written)], [['Name'], []]);
  screen.transcripts = ["I'm Eddie.", 'No, Heidi.'];
  assert.deepEqual([asked, screen.lacks(written)], [1, [['Name', 'Heidi']]]);
});

test('what the model adds to a name stays only if a transcript has it too and it is not the city', () => {
  const cases = [
    ['Jason Lee', { Name: 'Jason' }, ['Put Jason Lee there.'], 'Jason Lee'],
    ['Diana Sedachiren', { Name: 'Diana' }, ['My name is Diana, city Turin.'], 'Diana'],
    ['Phil and Audrey', { Name: 'Audrey' }, ['Phil and Claire as the name.', 'Take out Claire and put in Audrey.'], 'Audrey'],
    ['Naomi Osaka', { Name: 'Naomi', City: 'Osaka' }, ['Please put Naomi Osaka and large.'], 'Naomi'],
    ['Penelope Lisbon', { Name: 'Penelope' }, ['A small, for Penelope to Lisbon.', 'No, Porto.'], 'Penelope'],
    ['Douglas Kerr', { Name: 'Douglas' }, ['My order: Douglas Care, size small.'], 'Douglas Kerr'],
    ['Douglas Kerr', { Name: 'Douglas' }, ['My order: Douglas. Size small.'], 'Douglas'],
    ['Luisa Kramer', { Name: 'Luisa' }, ['Louisa Kramer.'], 'Luisa Kramer'],
    ['Luisa Kramer', { Name: 'Luisa' }, [null], 'Luisa Kramer'],
    ['Vincent van Gogh', { Name: 'Vincent' }, ['For Vincent van Gough, please.'], 'Vincent van Gogh'],
    ['Anne-Marie Kerr', { Name: 'Anne-Marie' }, ['Anne Marie Care.'], 'Anne-Marie Kerr'],
    ["D'Arcy Kerr", { Name: "D'Arcy" }, ['It is for D\u2019Arcy Care.'], "D'Arcy Kerr"],
    ['\u0930\u093e\u0939\u0941\u0932 \u0936\u0930\u094d\u092e\u093e', { Name: '\u0930\u093e\u0939\u0941\u0932' }, ['\u0930\u093e\u0939\u0941\u0932 \u0935\u0930\u094d\u092e\u093e'], '\u0930\u093e\u0939\u0941\u0932 \u0936\u0930\u094d\u092e\u093e'],
    ['Penelope from Lisbon', { Name: 'Penelope', City: 'Lisbon' }, ["I'm Penelope from Lisbon."], 'Penelope'],
    ['Penelope Small', { Name: 'Penelope', Size: 'small' }, ['Penelope, small.'], 'Penelope'],
    ['Penelope Lisbon', { Name: 'Penelope' }, ['Penelope, Lisbon, small.'], 'Penelope'],
  ];
  for (const [typed, written, sentences, stays] of cases) {
    const said = { City: '-', Size: '-', ...written };
    const one = new form.Screen();
    one.type('Name', typed);
    settle();
    assert.equal(one.values.Name, typed);
    one.transcribed(sentences, said);
    assert.deepEqual(one.lacks(said).filter(([name]) => name === 'Name'), stays === typed ? [] : [['Name', stays]], typed);
  }
});

test('a name that was there before stays when the model adds to it, or when only a part of it is said again', () => {
  const later = (before, typed, sentence, written) => {
    const said = { Name: '-', City: '-', Size: '-', ...written };
    const one = new form.Screen();
    one.write(Object.entries(before));
    settle();
    one.heard();
    one.transcribed([sentence], said);
    one.fillSure(said);
    settle();
    if (typed) one.type('Name', typed);
    settle();
    const lacks = one.lacks(said);
    return [one.values, lacks];
  };
  const jason = { Name: 'Jason', City: '', Size: '' };
  assert.deepEqual(later({ Name: 'Jason Lee' }, '', 'Jason lives in Leeds.', { Name: 'Jason' }), [{ ...jason, Name: 'Jason Lee' }, []]);
  assert.deepEqual(later({ Name: 'Jack London', City: 'London' }, '', 'Jack lives in London.', { Name: 'Jack', City: 'London' }), [{ Name: 'Jack London', City: 'London', Size: '' }, []]);
  assert.deepEqual(later({ Name: 'Jason' }, 'Jason Leeds', 'Jason lives in Leeds.', { Name: 'Jason', City: 'Leeds' })[1], [['Name', 'Jason']]);
  assert.deepEqual(later({ City: 'Frankfurt am Main' }, '', 'The one to Frankfurt.', { City: 'Frankfurt' }), [{ ...EMPTY, City: 'Frankfurt am Main' }, []]);
  assert.deepEqual(later({ Name: 'Jason' }, 'Jason Lee', 'And my last name is Lee.', { Name: 'Lee' }), [{ ...jason, Name: 'Jason Lee' }, []]);
  assert.deepEqual(later({ Name: 'Phil and Claire' }, 'Phil and Audrey', 'Take out Claire and put in Audrey.', { Name: 'Audrey' }), [{ ...jason, Name: 'Audrey' }, []]);
});

const hears = () => {
  let asked = 0;
  remembers();
  agent.askWords = () => (asked += 1);
  return () => asked;
};

test('what the page has written down and a transcript has too is in the form at once, and the model does the rest', () => {
  const asked = hears();
  userSpeaks();
  begins(() => {});
  assert.deepEqual([recalls, asked()], [1, 0]);
  recalled({ Name: 'Heidi', City: 'Bazel', Size: 'large', send: 'no' });
  assert.deepEqual([asked(), screen.values], [1, EMPTY]);
  agent.transcribed(["I'm Heidi, from Basel, and I want a large one."]);
  settle();
  assert.deepEqual([screen.values, byPage().sort()], [{ Name: 'Heidi', City: '', Size: 'Large' }, ['filled Name', 'filled Size']]);
  type('Name', 'Eddie');
  click('Small');
  type('City', 'Basel');
  ends();
  settle();
  assert.deepEqual([screen.values, actions()], [{ Name: 'Heidi', City: 'Basel', Size: 'Large' }, ['empty', 'empty', 'hit']]);
  assert.equal(requests(), 0);
});

test('nothing is in the form at once after a stop, a remark or while the user goes on, and nothing that is there already', () => {
  hears();
  const said = { Name: 'Heidi', City: 'Basel', Size: 'large', send: 'no' };
  const sentence = ['Heidi from Basel, a large.'];
  for (const kind of ['stop', 'unclear']) {
    speechStarts();
    speechStops(kind);
    agent.recalled(said);
    agent.transcribed(sentence);
    assert.deepEqual(screen.values, EMPTY, kind);
  }
  userSpeaks();
  agent.recalled(said);
  speechStarts();
  agent.transcribed(sentence);
  assert.deepEqual(screen.values, EMPTY);
  speechStops();
  screen.write([['City', 'Riga']]);
  settle();
  recalled(said);
  agent.transcribed([...sentence, 'No, Riga.']);
  settle();
  assert.deepEqual(screen.values, { Name: 'Heidi', City: 'Riga', Size: 'Large' });
});

test('a later sentence changes at once what the page has filled in, and a click of the user does so too', () => {
  hears();
  const says = (said, sentences) => {
    userSpeaks();
    recalled({ Name: '-', City: '-', Size: '-', send: 'no', ...said });
    agent.transcribed(sentences);
    settle();
  };
  says({ Name: 'Heidi', Size: 'large' }, ['Heidi, a large.']);
  says({ Name: 'Eddie', Size: 'small' }, ['Heidi, a large.', 'No, a small, for Eddie.']);
  assert.deepEqual(screen.values, { Name: 'Eddie', City: '', Size: 'Small' });
  screen.click(...centre('Medium'), 'user');
  settle();
  assert.equal(screen.values.Size, 'Medium');
});

const BASEL = { Name: 'Heidi', City: 'Bazel', Size: 'large', send: 'no' };
const FROM_BASEL = ["I'm Heidi, from Basel, and I want a large one."];

test('a step that the model chose before the page filled in something still counts', () => {
  hears();
  userSpeaks();
  answer(() => type('Name', 'Heidi'));
  recalled(BASEL);
  assert.equal(requests(), 1);
  agent.transcribed(FROM_BASEL);
  settle();
  answer(() => type('City', 'Basel'));
  assert.deepEqual([actions(), screen.values, byPage()], [['hit', 'hit'], { Name: 'Heidi', City: 'Basel', Size: 'Large' }, ['filled Size']]);
});

test('a model that begins with what the page has just filled in is asked for the rest', () => {
  hears();
  userSpeaks();
  begins(() => {});
  recalled(BASEL);
  agent.transcribed(FROM_BASEL);
  settle();
  type('Name', 'Heidi');
  ends();
  settle();
  assert.deepEqual([actions(), requests(), sent.filter((event) => event.item?.type === 'message').length], [['empty'], 1, 2]);
  answer(() => type('City', 'Basel'));
  assert.deepEqual([screen.values, byPage().sort()], [{ Name: 'Heidi', City: 'Basel', Size: 'Large' }, ['filled Name', 'filled Size']]);
});

test('what the page fills in at once is a value and never an empty box', () => {
  screen.write([['City', 'Dallas']]);
  settle();
  screen.transcribed(['Dallas. Austin.', ''], {});
  assert.deepEqual(screen.fillSure({ Name: '-', City: '-', Size: '-', unclear: 'Austin', emptied: ['City'] }), []);
  assert.equal(screen.values.City, 'Dallas');
});

test('a sent form stays as it is, whatever the page knows later', () => {
  hears();
  screen.write([['Name', 'Ada'], ['City', 'Paris'], ['Size', 'Small']]);
  settle();
  userSpeaks();
  screen.click(...centre('Send'), 'user');
  settle();
  recalled({ Name: 'Ada', City: 'Basel', Size: 'small', send: 'no' });
  agent.transcribed(['To Basel.']);
  settle();
  assert.deepEqual([screen.sent, screen.values.City], [true, 'Paris']);
});

test('the model can empty a box that the page has filled in at once', () => {
  hears();
  userSpeaks();
  begins(() => {});
  recalled({ Name: '-', City: 'Dallas', Size: '-', send: 'no' });
  agent.transcribed(['Take Dallas out again.']);
  settle();
  assert.equal(screen.values.City, 'Dallas');
  type('City', '');
  ends();
  settle();
  assert.deepEqual([screen.values.City, actions(), requests()], ['', ['hit'], 0]);
});

test('the page fills in no word at once that can be both, and the model can still add to a name or correct its own', () => {
  const says = (said, sentence, ...steps) => {
    hears();
    userSpeaks();
    recalled({ Name: '-', City: '-', Size: '-', unclear: '-', send: 'no', ...said });
    agent.transcribed(sentence ? [sentence] : [null]);
    settle();
    const filled = { ...screen.values };
    answer(() => steps.forEach((name) => type('Name', name)));
    return [filled.Name, screen.values.Name];
  };
  assert.deepEqual(says({ Name: 'Austin', unclear: 'Austin' }, 'Austin.'), ['', 'Austin']);
  assert.deepEqual(says({ Name: 'Jason' }, 'For Jason Lee.', 'Jason Lee'), ['Jason', 'Jason Lee']);
  assert.deepEqual(says({ Name: 'Diana' }, 'For Diana.', 'Diana Lee'), ['Diana', 'Diana']);
  assert.deepEqual(says({ Name: 'Heidi' }, null, 'Eddie', 'Heidi'), ['Diana', 'Heidi']);
});

test('before the page replaces a name that is there already, a transcript decides', () => {
  let asked = 0;
  remembers();
  agent.askWords = () => (asked += 1);
  const later = (typed, written, sentences) => {
    userSpeaks();
    answer(() => type('Name', typed));
    recalled({ Name: typed, City: '-', Size: '-', send: 'no' });
    settle();
    userSpeaks();
    answer(() => call('wait', {}));
    screen.sentences = [{ Name: typed }, { Name: written }];
    recalled({ Name: written, City: '-', Size: '-', send: 'no' });
    if (sentences) agent.transcribed(sentences);
    settle();
    return screen.values.Name;
  };
  assert.equal(later('Peter', 'Ann', ["I'm Peter.", 'Um, and I live in Seattle.']), 'Peter');
  assert.equal(later('Hugo', 'Krakov', ["I'm Hugo.", 'No, Krakow.']), 'Krakov');
  assert.equal(later('Mia', 'Rosa', ['', '']), 'Rosa');
  assert.equal(later('Otto', 'Paul', ["I'm Otto.", null]), 'Paul');
  assert.equal(asked, 4);
  screen.names = ['Nadia'];
  assert.equal(later('Nadja', 'Nadia', ["I'm Nadja.", 'I said Nadja.']), 'Nadia');
});

test('a city that is only part of the name does not move the name', () => {
  screen.write([['Name', 'Jack London'], ['City', 'Berlin']]);
  mock.timers.tick(SETTLE_MS);
  screen.heard();
  const said = screen.sorted({ Name: '-', City: 'London' });
  assert.deepEqual([said.Name, screen.lacks(said)], ['-', [['City', 'London']]]);
  assert.deepEqual(['London', 'Jack London'].map((value) => screen.isMoved('Name', 'City', value)), [false, true]);
});

test('a change question that names the size as it is written down says nothing about the name or the city', () => {
  const said = { City: 'Seattle', Size: 'medium' };
  const answers = [['Size', 'Medium'], ['Size', 'Large'], ['City', 'Seattle'], ['Name', 'medium']];
  assert.deepEqual(answers.map(([field, value]) => screen.isSizeOf(said, field, value)), [true, false, false, false]);
  assert.equal(screen.isSizeOf({ City: 'Seattle' }, 'Size', 'Medium'), false);
});

test('a size that the model clicked although nobody said it is taken back, and holds back a Send', () => {
  full();
  answer(() => {
    click('Medium');
    click('Large');
    click('Send');
  });
  understood('send');
  recalled({ Name: '-', City: '-', Size: '-', send: 'yes' });
  assert.deepEqual([actions().at(-1), byPage()], ['early', ['taken_back Size', 'prepared Send']]);
  assert.equal(screen.values.Size, 'Small');
});

test('a wrong size that the model types is put right before the form gets ready', () => {
  full();
  answer(() => {
    type('Size', 'Medium');
    click('Send');
  });
  understood('send');
  recalled({ Size: 'large', send: 'yes' });
  assert.deepEqual([actions().at(-1), screen.values.Size, screen.ready], ['early', 'Large', true]);
});

test('a size that the user clicks stays, whatever was there and whatever the page hears', () => {
  full();
  answer(() => type('Size', 'Large'));
  screen.click(...centre('Medium'), 'user');
  settle();
  recalled({ Name: '-', City: '-', Size: '-', send: 'no' });
  assert.deepEqual([screen.values.Size, byPage()], ['Medium', []]);
});

test('a size that the user clicked counts more than that sentence, but not more than the next one', () => {
  full();
  screen.click(...centre('Medium'), 'user');
  settle();
  answer(() => call('wait', {}));
  recalled({ Size: 'large', send: 'no' });
  understood('not_send');
  assert.equal(screen.values.Size, 'Medium');
  userSpeaks();
  answer(() => call('wait', {}));
  recalled({ Size: 'large', send: 'no' });
  assert.equal(screen.values.Size, 'Large');
});

test('a new session starts without the question, the guesses and the clicks of the one before', () => {
  full();
  answer(() => type('Name', 'Austin'));
  screen.click(...centre('Medium'), 'user');
  screen.question = 'Is Austin the name or the city?';
  agent.stop();
  assert.deepEqual([screen.prompt, screen.unheard({}), screen.lacks({ Size: 'large' })], ['', [], [['Size', 'Large']]]);
});

test('a value that nobody said is also taken back when the user goes on before the page knows', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => type('Name', 'John'));
  userSpeaks();
  answer(() => type('City', 'Rome'));
  recalled({ Name: '-', City: 'Rome', Size: '-' });
  assert.deepEqual(screen.values, { Name: '', City: 'Rome', Size: '' });
});

test('a word that can be the name or the city goes into the only empty one of the two, else the page asks', () => {
  const which = 'Which one is the name, Austin or Jackson?';
  for (const [values, said, expected] of [
    [{}, { Name: '-', City: '-', unclear: 'Austin, Jackson' }, { question: which }],
    [{}, { Name: '-', City: '-', unclear: 'Austin' }, { question: 'Is Austin the name or the city?' }],
    [{ Name: 'Ada', City: 'Paris' }, { Name: '-', City: '-', unclear: 'Austin' }, { question: 'Is Austin the name or the city?' }],
    [{ Name: 'Ada' }, { Name: '-', City: '-', unclear: 'Austin' }, { City: 'Austin' }],
    [{}, { Name: '-', City: 'Rome', unclear: 'Austin' }, { Name: 'Austin' }],
    [{}, { Name: 'Ada', City: 'Rome', unclear: 'Austin' }, {}],
    [{}, { Name: 'Ada', City: 'Rome', unclear: '-' }, {}],
    [{}, { Name: '-', City: '-', Size: '-', unclear: 'small, Austin, Jackson' }, { Size: 'small', question: which }],
    [{}, { Name: 'Ada', City: '-', Size: 'large', unclear: 'Medium' }, {}],
  ]) {
    screen.forget();
    Object.assign(screen.values, { Name: '', City: '' }, values);
    assert.deepEqual(screen.sorted(said), { ...said, ...expected });
  }
});

test('once the user says which of two words is the name, the other one is the city, unless they say another one', () => {
  const both = { Name: '-', City: '-', Size: 'medium', unclear: 'Savannah, Madison' };
  for (const [said, expected] of [
    [{ Name: 'Madison', City: '-' }, { City: 'Savannah' }],
    [{ Name: '-', City: 'madison' }, { Name: 'Savannah' }],
    [{ Name: 'Madison', City: 'Boston' }, {}],
    [{ Name: 'Peter', City: '-' }, {}],
    [{ Name: '-', City: '-' }, {}],
  ]) {
    screen.forget();
    screen.sorted(both);
    assert.deepEqual(screen.sorted({ ...said, unclear: '-' }), { ...said, unclear: '-', ...expected });
  }
  screen.forget();
  assert.deepEqual(screen.sorted({ Name: 'Madison', City: '-' }), { Name: 'Madison', City: '-' });
});

test('while a word is still unclear, what the model has filled in stays, and the page does not ask about it', () => {
  screen.write([['City', 'Riga']]);
  mock.timers.tick(SETTLE_MS);
  answer(() => type('City', 'Krakow'));
  const said = screen.sorted({ Name: '-', City: '-', unclear: 'Cracker' });
  assert.deepEqual([said.question, screen.unheard(said), screen.values.City], [undefined, [], 'Krakow']);
  assert.deepEqual(screen.unheard(screen.sorted({ Name: '-', City: '-', unclear: '-' })), [['City', 'Riga']]);
});

test('what the model has filled in for an unclear word also stays after the next sentence, if that is about something else', () => {
  answer(() => {
    type('Name', 'Roger');
    type('City', 'Omaha');
  });
  const [first, second] = [{ Name: '-', City: '-', Size: '-', unclear: 'Roger, Omaha' }, { Name: '-', City: '-', Size: 'small', unclear: '-' }];
  const said = screen.sorted(second, [first, second]);
  assert.deepEqual([screen.unheard(said), screen.lacks(said)], [[], [['Size', 'Small']]]);
  answer(() => type('City', 'Denver'));
  assert.deepEqual(screen.unheard(screen.sorted(second, [first, second])), [['City', '']]);
});

const heard = (said) => ({ Name: '-', City: '-', Size: '-', unclear: '-', send: 'no', ...said });
const weighs = (first, second, held = {}) => screen.weighed(heard(first), [{ first: heard(first), second: heard(second), held }]);

test('what only one of two questions hears, or each hears differently, is not written down but asked', () => {
  for (const [first, second, doubts, question] of [
    [{ Name: 'Monika' }, { Name: 'Monica' }, ['Name'], 'Is the name Monika or Monica?'],
    [{ Name: 'Robert' }, { Name: 'Robert', City: 'Nashville' }, ['City'], 'Is the city Nashville?'],
    [{ Name: 'Robert', City: 'Leeds' }, { Name: 'Robert' }, ['City'], 'Is the city Leeds?'],
    [{ Size: 'small' }, { Size: 'medium' }, ['Size'], 'Is the size small or medium?'],
  ]) {
    const said = weighs(first, second);
    assert.deepEqual(said, { ...heard(first), [doubts[0]]: '-', doubts, question });
    assert.deepEqual(screen.lacks(said).map(([name]) => name), first.Name === 'Robert' ? ['Name'] : []);
  }
  const { doubts, question } = weighs({ City: 'Haifa' }, { Name: 'Haifa' });
  assert.deepEqual([doubts.toSorted(), question], [['City', 'Name'], 'Is Haifa the name or the city?']);
});

test('two questions agree when they hear the same words, also in other letters, or when only one says what the form already shows', () => {
  for (const [first, second, held] of [
    [{ Name: 'Zoë', City: 'Paris', Size: 'small' }, { Name: 'Zoe', City: 'paris', Size: 'small' }],
    [{ Name: 'Raymond' }, { Name: 'Captain Raymond' }],
    [{ City: 'Geneva' }, { unclear: 'Geneva' }],
    [{ unclear: 'Louise, Delhi' }, { Name: 'Louise', City: 'Delhi' }],
    [{ Name: 'Ada', City: 'Oslo' }, { City: 'Oslo' }, { Name: 'Ada' }],
    [{ City: 'Oslo' }, { Name: 'Ada', City: 'Oslo' }, { Name: 'Ada' }],
    [{}, { unclear: 'Hung' }],
    [{ Name: '赵雷', City: '天津' }, { Name: 'Zhao Lei' }],
  ]) {
    assert.deepEqual(weighs(first, second, held), heard(first));
  }
});

test('a doubt lasts until both questions hear a later sentence alike, the user clicks, or the user replies', () => {
  const doubt = { first: heard({ Size: 'small' }), second: heard({ Size: 'medium' }) };
  const alike = { first: heard({ Size: 'large' }), second: heard({ Size: 'large' }) };
  const said = heard({ Size: 'large' });
  assert.deepEqual(screen.weighed(said, [doubt, { first: heard({}), second: heard({}) }]).doubts, ['Size']);
  for (const later of [alike, { first: { Size: 'Large' } }, { answers: 'Is the size small or medium?' }]) assert.deepEqual(screen.weighed(said, [doubt, later]), said);
  assert.deepEqual(screen.weighed(said, [alike, doubt]).doubts, ['Size']);
  assert.deepEqual(screen.weighed(said, [{ first: null, second: heard({ Size: 'small' }) }]), said);
  const known = heard({ City: 'Leeds' });
  assert.deepEqual(screen.weighed(known, [{ first: known, second: known }, { first: heard({}), second: known }]), known);
});

test('a reply settles only what the page has asked about', () => {
  const doubts = { first: heard({ Name: 'Monika', Size: 'small' }), second: heard({ Name: 'Monica', Size: 'medium' }) };
  const [name, size] = [{ answers: 'Is the name Monika or Monica?' }, { answers: 'Is the size small or medium?' }];
  const said = heard({ Name: 'Monica', Size: 'small' });
  assert.deepEqual(screen.weighed(said, [doubts, name]), { ...said, Size: '-', doubts: ['Size'], question: 'Is the size small or medium?' });
  assert.deepEqual(screen.weighed(said, [doubts, name, size]), said);
  assert.deepEqual(screen.weighed(said, [doubts, { answers: 'Shall I send the order now?' }]).doubts.toSorted(), ['Name', 'Size']);
});

test('a click outlasts a reply that says nothing about the size', () => {
  const [medium, large, click] = [{ Size: 'medium' }, { Size: 'large' }, { Size: 'Large', isClick: true }];
  assert.equal(screen.sorted(medium, [medium, click, null]).Size, 'Large');
  assert.equal(screen.sorted({ Size: 'small' }, [medium, click, null]).Size, 'small');
  assert.equal(screen.sorted(medium, [large, click, medium, null]).Size, 'medium');
  assert.equal(screen.sorted(medium, [large, medium, null]).Size, 'medium');
});

test('a size up or down counts from the size that the form had or that was said just before', () => {
  const sizes = (...opinions) => screen.counted(opinions).map(({ first }) => first?.Size);
  const up = { first: heard({ Size: 'large' }), sizes: 1 };
  const down = { first: heard({}), sizes: -1 };
  const small = { first: heard({ Size: 'small' }), held: {} };
  assert.deepEqual(sizes({ ...up, held: { Size: 'Small' } }), ['Medium']);
  assert.deepEqual(sizes({ ...up, held: { Size: 'Large' } }), ['Large']);
  assert.deepEqual(sizes({ ...down, held: { Size: 'Medium' } }), ['Small']);
  assert.deepEqual(sizes(small, { ...up, held: {} }, { ...up, held: {} }), ['small', 'Medium', 'Large']);
  assert.deepEqual(sizes({ ...up, held: { Size: 'Large' } }, small, { ...up, held: { Size: 'Large' } }), ['Large', 'small', 'Medium']);
  // Without a size to count from, the one that was written down stays.
  assert.deepEqual(sizes({ ...up, held: { Size: '' } }, { answers: 'Shall I send the order now?', sizes: 1, held: { Size: 'Small' } }), ['large', undefined]);
  const one = { ...down, held: { Size: 'Medium' } };
  // It counts although all sentences written down together have another size, until something later has one.
  const ends = (...opinions) => screen.sorted(heard({ Size: 'large' }), screen.counted(opinions).map(({ first }) => first ?? null)).Size;
  assert.equal(ends(one), 'Small');
  assert.equal(ends(one, { first: heard({ City: 'Rome' }) }), 'Small');
  assert.equal(ends(one, { answers: 'Shall I send the order now?', size: '-' }), 'Small');
  assert.equal(ends(one, { answers: 'Shall I send the order now?', size: 'large' }), 'large');
  assert.equal(ends({ answers: 'Shall I send the order now?', sizes: 1, held: { Size: 'Small' } }), 'Medium');
  assert.equal(ends(one, { first: { Size: 'Large', isClick: true } }), 'Large');
  // The question about a change guesses this size as well, so it says nothing about the city beside it.
  screen.counted([one]);
  assert.equal(screen.isSizeOf({ Size: 'Small' }, 'Size', 'Large'), true);
  screen.counted([small]);
  assert.equal(screen.isSizeOf({ Size: 'Small' }, 'Size', 'Large'), false);
});

test('the model empties a box with an empty text, and that counts if the words were for the form', () => {
  const full = { Name: 'Ada', City: 'Halifax', Size: 'Medium' };
  screen.write(Object.entries(full));
  mock.timers.tick(SETTLE_MS);
  screen.forget();
  screen.heard();
  assert.equal(screen.type('City', ''), 'City');
  mock.timers.tick(SETTLE_MS);
  assert.deepEqual([screen.values, screen.type('City', '')], [{ ...full, City: '' }, null]);
  // "Would you rub out Halifax again?" also when an earlier sentence or this one names it.
  for (const alone of [[heard({})], [heard({ City: 'Halifax' })], [heard(full), heard({})]]) {
    const said = screen.sorted(alone.length > 1 ? heard(full) : alone[0], alone);
    assert.deepEqual([screen.unheard(said), screen.lacks(said)], [[], []]);
  }
  // "Clear the city, it's Leeds."
  const leeds = screen.sorted(heard({ City: 'Leeds' }), [heard({ City: 'Leeds' })]);
  assert.deepEqual(screen.lacks(leeds), [['City', 'Leeds']]);
  // Words for somebody else empty nothing.
  assert.deepEqual(screen.unheard(screen.sorted(heard({}), [])), [['City', 'Halifax']]);
  // What asks for something else doesn't either, but "Clear the city, it's Leeds" and then "And a large" fills it.
  const weighed = (all, ...opinions) => screen.weighed(screen.sorted(heard(all), opinions.map(({ first }) => first)), opinions);
  assert.deepEqual(screen.unheard(weighed({}, { first: heard({}), clears: false })), [['City', 'Halifax']]);
  assert.deepEqual(screen.unheard(weighed({}, { first: heard({}), clears: true })), []);
  const both = [{ first: heard({ City: 'Leeds' }), clears: true }, { first: heard({ Size: 'medium' }), clears: false }];
  assert.deepEqual(screen.lacks(weighed({ City: 'Leeds', Size: 'medium' }, ...both)), [['City', 'Leeds']]);
  // The next sentence needs a sign of its own.
  screen.heard();
  assert.deepEqual(screen.lacks(screen.sorted(heard(full), [heard(full), heard({})])), [['City', 'Halifax']]);
});

test('a box is emptied as asked, until a later sentence, a reply or a click has a value for it', () => {
  screen.write([['City', 'Dallas'], ['Size', 'Small']]);
  mock.timers.tick(SETTLE_MS);
  const held = { City: 'Dallas', Size: 'Small' };
  const said = heard({ Name: 'Ada', City: 'Dallas' });
  const clears = (first, empties = ['City']) => ({ first: heard(first), second: heard({}), held, empties });
  for (const first of [{}, { City: 'Dallas' }]) {
    const { emptied, doubts, question, City } = screen.weighed(said, [clears(first)]);
    assert.deepEqual([emptied, doubts, question, City], [['City'], undefined, undefined, '-']);
  }
  const wants = screen.weighed(said, [clears({})]);
  assert.deepEqual([screen.lacks(wants), screen.differs(wants)], [[['Name', 'Ada'], ['City', '']].toSorted((a, b) => screen.order.indexOf(a[0]) - screen.order.indexOf(b[0])), []]);
  const later = { first: heard({ City: 'Leeds' }), second: heard({ City: 'Leeds' }), held: {} };
  for (const opinions of [[clears({ City: 'Leeds' }), { first: heard({}) }], [clears({}), later], [clears({}), { answers: 'Is Leeds the name or the city?' }]]) {
    assert.equal(screen.weighed(said, opinions).emptied, undefined);
  }
  // "Take out the last name" would lose the first one as well.
  assert.equal(screen.weighed(heard({ Name: 'Ada' }), [{ ...clears({ Name: 'Ada' }, ['Name']), held: { Name: 'Ada Lovelace' } }]).emptied, undefined);
  // "No, leave Dallas."
  assert.equal(screen.weighed(said, [clears({}), { first: heard({ City: 'Dallas' }), held }]).emptied, undefined);
  // "I live in Dallas", "Take Dallas out again", before the form shows it.
  const soon = [{ first: heard({ City: 'Dallas' }), held: {} }, { ...clears({ City: 'Dallas' }), held: {} }];
  assert.deepEqual(screen.weighed(said, soon).emptied, ['City']);
  // As a reply to a question of the page.
  const reply = { answers: 'Shall I send the order now?', held, empties: ['City'] };
  assert.deepEqual(screen.weighed(said, [reply]).emptied, ['City']);
  // "Madison is the name, and leave the city empty", after "Which one is the name, Savannah or Madison?".
  screen.either = ['Savannah', 'Madison'];
  const named = screen.sorted(heard({ Name: 'Madison', City: '-' }));
  assert.equal(named.City, 'Savannah');
  assert.deepEqual(screen.weighed(named, [{ answers: 'Which one is the name, Savannah or Madison?', held: {}, empties: ['City'] }]).emptied, ['City']);
  const all = screen.weighed(heard({}), [clears({}, ['Name', 'City', 'Size'])]);
  screen.write(screen.lacks(all));
  mock.timers.tick(SETTLE_MS);
  assert.deepEqual([screen.values, screen.lacks(all)], [{ Name: '', City: '', Size: '' }, []]);
  const { x, y } = screen.boxes.find(({ name }) => name === 'Medium');
  screen.click(x + 1, y + 1, 'user');
  mock.timers.tick(SETTLE_MS);
  assert.deepEqual([screen.values.Size, screen.lacks(all)], ['Medium', []]);
});

// What the page makes of sentences that are written down together as `written`, with the names that the user has listed.
function listed(written, opinions) {
  screen.names = ['Nadia', 'Paris', 'SGLang', 'São Paulo'];
  const { said, opinions: settled } = screen.listed(heard(written), opinions);
  return screen.weighed(screen.sorted(said, settled.map(({ first }) => first ?? null)), settled);
}
const opinion = (first, second = first, held = {}) => ({ first: heard(first), second: heard(second), held });

test('a name from the list counts if one of the two questions hears it', () => {
  for (const [first, second, said] of [
    [{ Name: 'Naja' }, { Name: 'Nadia' }, { Name: 'Nadia' }],
    [{ Name: 'Nadia' }, { Name: 'Nadya' }, { Name: 'Nadia' }],
    [{}, { Name: 'Nadia' }, { Name: 'Nadia' }],
    [{ Name: 'Nadia' }, {}, { Name: 'Nadia' }],
    [{ Name: 'Kai', City: 'Harris' }, { Name: 'Kai', City: 'Paris' }, { Name: 'Kai', City: 'Paris' }],
    [{ Name: 'SG Lang' }, { Name: 'S G L A N G' }, { Name: 'SGLang' }],
  ]) {
    assert.deepEqual(listed(first, [opinion(first, second)]), heard(said));
  }
});

test('names are written as they stand on the list, also if the model types them', () => {
  const said = { Name: 'S G lang', City: 'Sao Paulo' };
  assert.deepEqual(listed(said, [opinion(said)]), heard({ Name: 'SGLang', City: 'São Paulo' }));
  assert.equal(listed({ Name: 'Ada' }, [opinion({ Name: 'Ada' }), { first: heard({ Name: 'S G Lang' }) }]).Name, 'SGLang');
  screen.values.City = 'Oslo';
  assert.equal(listed({ unclear: 'S G Lang' }, [opinion({ unclear: 'S G Lang' })]).Name, 'SGLang');
  answer(() => type('Name', 'sg lang'));
  assert.equal(screen.values.Name, 'SGLang');
  answer(() => type('Name', 'S G Lang'));
  assert.equal(screen.already, true);
  assert.equal(screen.spelled('Lang'), 'Lang');
  screen.names = ['SMALL'];
  answer(() => type('Size', 'small'));
  assert.equal(screen.values.Size, 'Small');
});

test('the list settles nothing if both names are on it or none, or if the word is the old one or belongs elsewhere', () => {
  for (const [first, second, held, question] of [
    [{ Name: 'Elena' }, { Name: 'Eleanor' }, {}, 'Is the name Elena or Eleanor?'],
    [{ Name: 'Nadia' }, { Name: 'Paris' }, {}, 'Is the name Nadia or Paris?'],
    [{ Name: 'Anya' }, { Name: 'Nadia' }, { Name: 'Nadia' }, 'Is the name Anya or Nadia?'],
    [{ Name: 'Nadia' }, { City: 'Nadia' }, {}, 'Is Nadia the name or the city?'],
    [{ Name: 'Florence', City: 'Paris' }, { Name: 'Paris', City: 'Florence' }, {}, 'Is the name Florence or Paris?'],
    [{ unclear: 'Nadia' }, { Name: 'Nadia' }, {}, 'Is Nadia the name or the city?'],
    [{ unclear: 'Naja' }, { Name: 'Nadia' }, {}, 'Is Naja the name or the city?'],
    [{ Name: 'Harris' }, { Name: 'Paris' }, { City: 'Paris' }, 'Is the name Harris or Paris?'],
  ]) {
    screen.order = ['Name', 'City', 'Size'];
    assert.equal(listed(first, [opinion(first, second, held)]).question, question);
  }
  const whole = { Name: 'Nadia Petrova', City: 'Paris Texas' };
  assert.deepEqual(listed(whole, [opinion(whole, { Name: 'Nadia', City: 'Paris' })]), heard(whole));
});

test('the list settles nothing against a name from the sentence before', () => {
  const sentences = (before, first, second) => listed({ ...before, ...first }, [opinion(before), opinion(first, second)]);
  assert.equal(sentences({ Name: 'Nadia' }, { Name: 'Naja' }, { Name: 'Nadia' }).question, 'Is the name Naja or Nadia?');
  const held = [opinion({ Name: 'Naja' }), opinion({ Name: 'Naja' }, { Name: 'Nadia' }, { Name: 'Nadia' })];
  assert.equal(listed({ Name: 'Naja' }, held).question, 'Is the name Naja or Nadia?');
  const { Name, City, question } = sentences({ City: 'Paris' }, { Name: 'Harris' }, { Name: 'Paris' });
  assert.deepEqual([Name, City, question], ['-', 'Paris', 'Is the name Harris or Paris?']);
});

test('a name from the list lasts until a later sentence or a reply names another one', () => {
  const [naja, carla, nothing] = [{ Name: 'Naja' }, { Name: 'Carla' }, {}].map((said) => opinion(said));
  const nadia = opinion({ Name: 'Naja' }, { Name: 'Nadia' });
  for (const [written, later, name] of [
    ['Naja', [nothing], 'Nadia'],
    ['Naya', [nothing], 'Nadia'],
    ['-', [nothing], 'Nadia'],
    ['Naja', [naja], 'Naja'],
    ['Carla', [carla], 'Carla'],
    ['Naja', [{ answers: 'Shall I send the order now?' }], 'Nadia'],
    ['-', [{ answers: 'Shall I send the order now?' }], 'Nadia'],
    ['Carla', [{ answers: 'Shall I send the order now?' }], 'Carla'],
    ['Naja', [opinion({}, { Name: 'Naja' }), { answers: 'Shall I send the order now?' }], 'Naja'],
    ['Naja', [carla, { answers: 'Shall I send the order now?' }], 'Naja'],
    ['Naja', [opinion({}, { Name: 'Nadia' }), { answers: 'Shall I send the order now?' }], 'Nadia'],
    ['Naja', [{ first: { Size: 'Large' } }], 'Nadia'],
    ['Nadja', [{ answers: 'Is the size small or medium?', reply: heard({ Size: 'medium' }) }], 'Nadia'],
    ['Naja', [{ answers: 'Shall I send the order now?', reply: heard({ Name: 'Naja' }) }], 'Naja'],
    ['Nadja', [{ answers: 'Shall I send the order now?', reply: heard({ Name: 'Naja' }) }], 'Nadja'],
    ['Naja', [{ answers: 'Shall I send the order now?', reply: heard({ Name: 'Naja' }), again: heard({ Name: 'nadia' }) }], 'Nadia'],
    ['Naja', [{ answers: 'Shall I send the order now?', reply: heard({ Name: 'Naja' }), again: heard({ Name: 'Naja' }) }], 'Naja'],
  ]) {
    assert.equal(listed({ Name: written }, [nadia, ...later]).Name, name);
  }
  assert.equal(listed({ Name: 'Naja' }, [naja, nadia]).Name, 'Nadia');
  assert.equal(listed({ Name: 'Carla' }, [{ first: undefined }]).Name, 'Carla');
  assert.equal(screen.listed(undefined, [nadia]).said, undefined);
});

test('a name from the list replaces the one that the model has typed, and without a list nothing changes', () => {
  answer(() => type('Name', 'Naja'));
  assert.deepEqual(screen.lacks(heard({ Name: 'Nadia' })), []);
  const opinions = [opinion({ Name: 'Naja' }, { Name: 'Nadia' })];
  assert.deepEqual(screen.listed(heard({ Name: 'S G Lang' }), opinions), { said: heard({ Name: 'S G Lang' }), opinions });
  const said = listed({ Name: 'Naja' }, opinions);
  assert.deepEqual([screen.lacks(said), screen.doubts(said)], [[['Name', 'Nadia']], []]);
  screen.names = ['Nadia', 'Naja'];
  assert.deepEqual([screen.lacks(said), screen.doubts(said)], [[], ['Name']]);
});

test('a name from the list that the model has typed stands against a transcript without it', () => {
  screen.names = ['Nadia'];
  answer(() => type('Name', 'Nadia'));
  const said = heard({ Name: 'Naja' });
  screen.transcribed(['Naja, please.'], said);
  assert.deepEqual([screen.lacks(said), screen.values.Name], [[], 'Nadia']);
  screen.names = [];
  assert.deepEqual(screen.lacks(said), [['Name', 'Naja']]);
});

test('a name from the list is the same one however it was heard, also in an unclear word or a change', () => {
  screen.names = ['SGLang'];
  answer(() => type('Name', 'S G Lang'));
  listed({ Size: 'small' }, [opinion({ unclear: 'S G Lang' }), opinion({ Size: 'small' })]);
  assert.deepEqual(screen.unheard(heard({ Size: 'small' })), []);
  const change = screen.changed('Name', heard({ Name: 'Ada' }), { field: 'City', value: 'S G Lang' });
  assert.deepEqual([change.Name, change.City], ['Ada', 'SGLang']);
});

test('a name from the list stands against the question about the change, if that one hears no name from the list', () => {
  screen.values = { Name: 'Ada', City: 'Oslo', Size: 'Small' };
  screen.names = ['Nadia', 'Tina'];
  const said = heard({ Name: 'Nadia', Size: 'small' });
  for (const [answer, name, city] of [
    [{ field: 'Name', value: 'Naja' }, 'Nadia', '-'],
    [{ field: 'Name', value: 'tina' }, 'Tina', '-'],
    [{ field: 'Name', value: 'Nadia Petrova' }, 'Nadia Petrova', '-'],
    [{ field: 'City', value: 'Nadja' }, 'Ada', 'Nadja'],
    [{ field: 'Size', value: 'Large' }, 'Ada', '-'],
    [{}, 'Ada', '-'],
  ]) {
    assert.deepEqual(screen.changed('Name', said, answer), { ...said, Name: name, City: city });
  }
  screen.names = [];
  assert.equal(screen.changed('Name', said, { field: 'Name', value: 'Naja' }).Name, 'Naja');
  assert.equal(screen.changed('Name', { ...said, City: '-', doubts: ['City'] }, { field: 'City', value: 'Oslo' }).City, '-');
  const moved = screen.changed('Name', said, { field: 'City', value: 'Ada' });
  assert.deepEqual([moved.Name, moved.City], ['Nadia', 'Ada']);
});

test('with a list, what has to go or was only counted up still counts, and the word left over is written as listed', () => {
  const held = { Size: 'Small' };
  // "Take S G Lang out again" and "Clear the name, it's Naja", where the page asks.
  const [out, instead] = [['S G Lang', 'S G Lang', 'SGLang'], ['Naja', 'Nadia', 'Nadia']].map(([first, second, Name]) => {
    screen.values.Name = Name;
    return listed({ Name: first }, [{ ...opinion({ Name: first }, { Name: second }, { ...held, Name }), empties: ['Name'] }]);
  });
  assert.deepEqual([out.emptied, out.question], [['Name'], undefined]);
  assert.deepEqual([instead.emptied, instead.question], [undefined, 'Is the name Naja or Nadia?']);
  const { opinions } = screen.listed(heard({ Size: 'large' }), [{ ...opinion({ Size: 'large' }, undefined, held), sizes: 1 }]);
  assert.equal(screen.counted(opinions)[0].first.Size, 'Medium');
  // "Which one is the name, Paris or S G Lang?" "Paris."
  screen.either = ['Paris', 'S G Lang'];
  assert.equal(screen.sorted(heard({ Name: 'Paris' })).City, 'SGLang');
});

test('the list is split at commas, and the marks of other scripts make other names', () => {
  assert.deepEqual(namesFrom(' Nadia, São Paulo,,Nadia，赵雷、天津 '), ['Nadia', 'São Paulo', '赵雷', '天津']);
  assert.deepEqual(namesFrom(' , '), []);
  screen.names = ['कमला', 'Zoë'];
  assert.deepEqual(['कमल', 'Zoe'].map((name) => screen.spelled(name)), ['कमल', 'Zoë']);
});

test('a wish to send that the second question does not hear is none, unless another sentence has it', () => {
  const [wish, none] = [heard({ send: 'yes' }), heard({})];
  assert.equal(screen.weighed(wish, [{ first: wish, second: none }]).send, 'no');
  for (const opinions of [[{ first: wish, second: wish }], [{ first: wish }], [{ first: wish, second: none }, { first: wish, second: wish }], [{ first: none, second: none }]]) {
    assert.equal(screen.weighed(wish, opinions).send, 'yes');
  }
});

test('while the page asks about a value, what the model has filled in there stays, and a click on a size is the reply', () => {
  answer(() => type('Name', 'Monica'));
  answer(() => type('City', 'Oslo'));
  const said = weighs({ Name: 'Monika' }, { Name: 'Monica' });
  assert.deepEqual(screen.unheard(said), [['City', '']]);
  const doubtful = weighs({ Size: 'small' }, { Size: 'medium' });
  Object.assign(screen, { said: doubtful, question: doubtful.question });
  const { x, y } = screen.boxes.find(({ name }) => name === 'Medium');
  screen.click(x, y + 1, 'user');
  assert.deepEqual([screen.values.Size, screen.question], ['Medium', '']);
});

test('several sentences: a later one outdoes an earlier one, and a field keeps what the page took down before', () => {
  const said = { Name: 'Beth', City: '-', Size: 'small', unclear: '-' };
  const [first, second, third] = [{ Name: 'Beth', City: 'Leeds', Size: 'medium' }, { Name: 'Ruth' }, { Size: 'small' }];
  screen.said = screen.sorted(said, [first, second, third]);
  assert.deepEqual(screen.said, { ...said, Name: 'Ruth' });
  const written = { Name: '-', City: 'York', Size: '-', unclear: 'Ruth', send: 'no' };
  assert.deepEqual(screen.sorted(written), { ...written, Name: 'Ruth', Size: 'small' });
  screen.forget();
  assert.deepEqual(screen.sorted({ Name: '-', City: '-' }), { Name: '-', City: '-' });
});

test('the last size that was said or clicked counts, whatever all sentences together sound like', () => {
  const [small, medium, large, none] = [{ Size: 'small' }, { Size: 'Medium' }, { Size: 'large' }, { Size: '-' }];
  assert.equal(screen.sorted(small, [small, medium]).Size, 'Medium');
  assert.equal(screen.sorted(small, [small, medium, none]).Size, 'Medium');
  assert.equal(screen.sorted(small, [none, medium]).Size, 'Medium');
  assert.equal(screen.sorted(small, [small, medium, large]).Size, 'large');
  assert.equal(screen.sorted(small, [small, medium, small]).Size, 'small');
  // All of them together can lose the size, and what was said before a click is no longer true then.
  screen.said = { Size: 'Medium' };
  const click = { Size: 'Small', isClick: true };
  assert.equal(screen.sorted({ City: 'Rome' }, [medium, click, { City: 'Rome' }]).Size, 'Small');
  assert.equal(screen.sorted({ City: 'Rome' }, [medium, click, large]).Size, 'large');
  assert.equal(screen.sorted({ City: 'Rome' }, [none, { City: 'Rome' }]).Size, 'Medium');
});

test('a reply to the page counts more than the sentences before it, because only all of them together show what it means', () => {
  const said = { Name: 'Jackson', City: 'Austin', Size: 'small' };
  const [first, second] = [{ Name: 'Austin', Size: 'small' }, { Size: 'medium' }];
  assert.deepEqual(screen.sorted(said, [first, second, null]), said);
  assert.deepEqual(screen.sorted(said, [first, second, null, { Size: 'large' }]), { ...said, Size: 'large' });
});

test('a word that all sentences together put into one field does not stay in another one', () => {
  const said = { Name: 'Jackson', City: 'Savannah' };
  assert.deepEqual(screen.sorted(said, [{ Name: 'Savannah' }, { Name: 'Jackson' }]), said);
  assert.deepEqual(screen.sorted(said, [{ Name: 'Jackson' }, { Name: 'Savannah' }]), said);
  assert.deepEqual(screen.sorted(said, [{ Name: '-' }, { Name: 'Karl' }]), said);
  screen.said = { Name: 'Georgia' };
  answer(() => type('Name', 'Georgia'));
  const city = screen.sorted({ Name: '-', City: 'Georgia' }, [{ Name: 'Georgia' }, { City: 'Georgia' }]);
  assert.deepEqual([city, screen.unheard(city)], [{ Name: '-', City: 'Georgia' }, [['Name', '']]]);
});

test('a second question protects a name that somebody said, but not one that the model made up', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => type('City', 'New York'));
  userSpeaks();
  const boston = { Name: 'Ada', City: 'Boston' };
  assert.deepEqual(screen.differs(screen.sorted(boston, [{ Name: 'Ada' }, { City: 'Boston' }])), []);
  assert.deepEqual(screen.differs(screen.sorted(boston, [{ City: 'New York' }, { City: '-' }])), ['City']);
  assert.deepEqual(screen.differs(screen.sorted(boston, [{ Name: 'Ada' }, null])), ['City']);
  assert.deepEqual(screen.differs(screen.sorted(boston)), ['City']);
});

test('what the model typed stays when a sentence alone says it, and the page asks no second question about a later one', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Omaha');
  });
  const said = screen.sorted({ Name: 'Ada', City: '-', Size: '-' }, [{ Name: 'Ada', City: 'omaha' }, { Name: 'Eva' }]);
  assert.deepEqual([said.Name, screen.unheard(said)], ['Eva', []]);
  assert.deepEqual([screen.lacks(said), screen.differs(said)], [[['Name', 'Eva']], []]);
  screen.settled.clear();
  assert.deepEqual(screen.differs(screen.sorted({ Name: 'Eva' })), ['Name']);
});

test('when nobody could know which word is the name, the page takes the guess back, asks and hears the answer with it', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => {
    type('Name', 'Austin Jackson');
    click('Small');
  });
  const question = 'Which one is the name, Austin or Jackson?';
  recalled({ Name: '-', City: '-', Size: 'small', send: 'yes', question });
  assert.deepEqual([screen.values, screen.prompt, waits()], [{ Name: '', City: '', Size: 'Small' }, question, 1]);
  userSpeaks();
  assert.deepEqual([screen.prompt, notes.findLast((row) => row.kind === 'speech_stopped').leftOver], ['', true]);
  answer(() => call('wait', {}));
  recalled({ Name: 'Jackson', City: 'Austin', Size: 'small', send: 'no' });
  assert.deepEqual([screen.values, screen.prompt], [{ Name: 'Jackson', City: 'Austin', Size: 'Small' }, '']);
});

test('without an answer about a stop the model goes on, but the page writes nothing', () => {
  remembers();
  speechStarts();
  speechStops(null);
  answer(() => click('Large'), () => mock.timers.tick(MAX_HOLD_MS));
  recalled({ Name: 'Ada', City: 'Paris', Size: 'large' });
  assert.deepEqual([requests(), byPage()], [1, []]);
  answer(() => call('wait', {}));
  assert.deepEqual([requests(), byPage()], [1, []]);
  agent.understood({ kind: 'go_on' });
  settle();
  assert.deepEqual(byPage().sort(), ['filled City', 'filled Name']);
});

test('a size that the model misses is there before the user wants to send the form', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => {
    type('Name', 'Raj');
    type('City', 'Bangalore');
    call('click', { x: 990, y: 990 });
  });
  recalled({ Name: 'Raj', City: 'Bangalore', Size: 'medium', send: 'no' });
  assert.deepEqual([screen.values, screen.ready], [{ Name: 'Raj', City: 'Bangalore', Size: 'Medium' }, false]);
});

test('what the user said goes into its box when the model waits instead, and what they did not say stays empty', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => call('wait', {}));
  recalled({ Name: 'Ada', City: '-', Size: 'small' });
  assert.deepEqual(screen.values, { Name: 'Ada', City: '', Size: 'Small' });
  assert.equal(waits(), 1);
});

test('nothing is written after a stop, also when the page only hears about it later', () => {
  remembers();
  for (const heard of ['before', 'after']) {
    speechStarts();
    speechStops(heard === 'before' ? 'stop' : null);
    answer(() => call('wait', {}));
    if (heard === 'after') {
      recalled({ Name: 'Ada', City: 'Paris', Size: '-' });
      assert.deepEqual(screen.values, EMPTY);
      agent.understood({ kind: 'stop' });
      settle();
    }
    assert.deepEqual([screen.values, byPage()], [EMPTY, []]);
  }
});

test('nothing is written when the user speaks again before the page knows what they said', () => {
  remembers();
  speechStarts();
  speechStops();
  answer(() => call('wait', {}));
  speechStarts();
  recalled({ Name: 'Ada', City: 'Paris', Size: '-' });
  assert.deepEqual(screen.values, EMPTY);
});

test('a step the user spoke into does not outdo what they said instead', () => {
  remembers();
  answer(() => {
    click('Small');
    type('Name', 'Ada');
    speechStarts();
  });
  speechStops();
  answer(() => click('Large'));
  assert.equal(screen.values.Name, 'Ada');
  recalled({ Name: 'Eva', City: '-', Size: 'large' });
  assert.equal(screen.values.Name, 'Eva');
});

test('sentences the page was not done with are heard once more together', () => {
  remembers();
  const leftOver = () => notes.filter((row) => row.kind === 'speech_stopped').map((row) => Boolean(row.leftOver));
  speechStarts();
  speechStops();
  speechStarts();
  speechStops();
  answer(() => call('wait', {}));
  recalled({ Name: 'Ada', City: 'Paris', Size: 'small' });
  speechStarts();
  speechStops('stop');
  speechStarts();
  speechStops();
  assert.deepEqual(leftOver().slice(-3), [true, false, true]);
});

test('a value in the form counts as said when only accents or case differ, or when it says more', () => {
  screen.values = { Name: 'Zoë Smith', City: 'São Paulo', Size: 'Medium' };
  for (const [said, lacks] of [
    [{ Name: 'Zoe', City: 'sao paulo.', Size: 'medium' }, []],
    [{ Name: '-', City: '', Size: '' }, []],
    [{ Name: 'Zoë Smith-Jones' }, [['Name', 'Zoë Smith-Jones']]],
    [{ Name: 'Zo', Size: 'large' }, [['Name', 'Zo'], ['Size', 'Large']]],
    [{ Size: 'huge' }, []],
    [{ Name: 'São Paulo', City: '-' }, []],
    [{ Name: 'São Paulo', City: 'Rome' }, [['Name', 'São Paulo'], ['City', 'Rome']]],
  ]) {
    assert.deepEqual(screen.lacks(said).sort(([one], [other]) => ['Name', 'City', 'Size'].indexOf(one) - ['Name', 'City', 'Size'].indexOf(other)), lacks, JSON.stringify(said));
  }
});

test('a name that was just typed and a size that the user has just clicked count as said, a size of the model does not', () => {
  full();
  answer(() => type('Name', 'Kayler'));
  assert.deepEqual(screen.lacks({ Name: 'Kayla', Size: 'large' }), [['Size', 'Large']]);
  screen.click(...centre('Medium'), 'user');
  settle();
  assert.deepEqual(screen.lacks({ Name: 'Kayla', Size: 'large' }), []);
  userSpeaks();
  assert.deepEqual(screen.lacks({ Name: 'Kayla', Size: 'medium' }), [['Name', 'Kayla']]);
  answer(() => click('Small'));
  assert.deepEqual(screen.lacks({ Size: 'large' }), [['Size', 'Large']]);
});

test('the page knows which name or city in the form differs from what the user said', () => {
  assert.deepEqual(screen.differs({ Name: 'Eva', Size: 'large' }), []);
  full();
  assert.deepEqual(screen.differs({ Name: 'ada', City: 'Rome', Size: 'large' }), ['City']);
  assert.deepEqual(screen.differs({ Name: 'Paris', City: 'Ada' }).sort(), ['City', 'Name']);
});

test('a new city counts beside a new name that the model has typed already, but only from the same sentence', () => {
  full();
  speechStarts();
  speechStops();
  const said = { Name: 'Arthur', City: 'Barcelona' };
  assert.deepEqual(screen.differs(screen.sorted(said, [said])).sort(), ['City', 'Name']);
  answer(() => type('Name', 'Arthur'));
  assert.deepEqual(screen.differs(screen.sorted(said, [said])), ['City', 'Name']);
  assert.deepEqual(screen.differs(screen.sorted(said, [{ Name: 'Arthur' }, { City: 'Barcelona' }])), ['City']);
  const same = { Name: 'Arthur', City: screen.values.City };
  assert.deepEqual(screen.differs(screen.sorted(same, [same])), []);
});

test('an answer about the city that the model has typed already does not bring the old name back', () => {
  full();
  speechStarts();
  speechStops();
  const { Name, City } = screen.values;
  const said = { Name: 'Mark', City: 'Oxford' };
  const change = { field: 'City', value: 'Oxford' };
  assert.equal(screen.changed('Name', said, change).Name, Name);
  answer(() => type('City', 'Oxford'));
  assert.deepEqual(screen.differs(screen.sorted(said, [{ City: 'Oxford' }, { Name: 'Mark' }])), ['Name']);
  assert.deepEqual(screen.changed('Name', said, change), said);
  assert.equal(screen.changed('Name', said, { field: 'City', value: City }).Name, Name);
  assert.equal(screen.changed('Name', said, {}).Name, Name);
});

test('the page knows if the model has typed a name or city that a sentence gives', () => {
  full();
  speechStarts();
  speechStops();
  const { Name } = screen.values;
  assert.equal(screen.hasTyped({ Name }), false);
  answer(() => type('City', 'Monica'));
  assert.deepEqual([{ Name: 'Monica' }, { City: 'monica' }, { City: 'Lyon' }, { Size: 'small' }, undefined].map((said) => screen.hasTyped(said)), [true, true, false, false, false]);
  screen.write([['City', 'Lyon']]);
  assert.equal(screen.hasTyped({ City: 'Lyon' }), false);
});

test('the user can speak while the page finds out what to do with a complete form', () => {
  full();
  const asked = requests();
  answer(() => click('Large'));
  speechStarts();
  understood('send');
  recalled({ City: 'Rome' });
  assert.equal(requests(), asked);
});

test('the question about Send is asked once for each request, and only when it matters', () => {
  full();
  screen.values.City = '';
  answer(() => call('wait', {}));
  recalled({ send: 'no' });
  assert.equal(questions, 0);
  screen.values.City = 'Rome';
  userSpeaks();
  answer(() => click('Send'));
  recalled({ send: 'yes' });
  understood('send');
  assert.deepEqual([questions, screen.ready], [1, true]);
  userSpeaks();
  answer(() => click('Send'));
  assert.equal(questions, 2);
});

test('without the question about Send only the model can get the form ready', () => {
  full();
  agent.askSend = undefined;
  answer(() => click('Large'));
  recalled({ Size: 'large', send: 'yes' });
  assert.deepEqual([screen.ready, waits()], [false, 2]);
});

test('after a stop the page stays stopped, whatever the comparison finds', () => {
  full();
  const asked = requests();
  answer(() => click('Large'));
  agent.understood({ kind: 'stop' });
  understood('not_send');
  recalled({ City: 'Rome' });
  mock.timers.tick(60_000);
  assert.deepEqual([requests(), screen.state.values.City], [asked, 'Paris']);
});

test('a value that the page wrote itself after a stop counts as said', () => {
  full();
  screen.fill('City', 'Tver');
  assert.deepEqual(screen.lacks({ Name: '-', City: 'Tferr', Size: '-' }), []);
});

test('a new wish with a stop word in it is no stop, so the rest of the order goes on', () => {
  remembers();
  speechStarts();
  speechStops('stop');
  answer(() => click('Large'));
  assert.deepEqual([screen.values, recalls], [EMPTY, 0]);
  screen.fill('City', 'Tver');
  agent.changed();
  settle();
  recalled({ Name: 'Ada', City: 'Tver', Size: 'small' });
  assert.deepEqual(screen.values, { Name: 'Ada', City: 'Tver', Size: 'Small' });
  assert.deepEqual([requests(), recalls], [0, 1]);
});

test('the user can speak, press Stop or change the form while the page finds out', () => {
  full();
  answer(() => click('Send'));
  speechStarts();
  assert.equal(actions().at(-1), 'spoken');
  speechStops();
  answer(() => click('Send'));
  assert.equal(questions, 2);
  const asked = requests();
  screen.click(...centre('Medium'), 'user');
  settle();
  recalled({ Size: 'large' });
  understood('send');
  assert.deepEqual([actions().at(-1), requests(), screen.values.Size], ['stale', asked, 'Medium']);
  userSpeaks();
  answer(() => click('Send'));
  agent.stop();
  assert.equal(actions().at(-1), 'after_stop');
  assert.equal(screen.ready, false);
});

test('what the user says last decides, also after a Send that was refused', () => {
  agent.askSend = () => (questions += 1);
  answer(() => {
    type('Name', 'Ada');
    click('Large');
    click('Send');
  });
  understood('send');
  assert.ok(outputs().at(-1).startsWith('Not sent. Still empty: City'));
  userSpeaks();
  answer(() => {
    type('City', 'Paris');
    click('Send');
  });
  assert.equal(questions, 2);
  understood('not_send');
  assert.equal(screen.ready, false);
});

test('a Send after the model has chosen to wait needs no question', () => {
  full();
  answer(() => {
    call('wait', {});
    click('Send');
  });
  assert.deepEqual([questions, actions().at(-1), screen.ready], [0, 'waiting', false]);
});

test('the page asks about Send at once, also while earlier steps are still waiting', () => {
  agent.askSend = () => (questions += 1);
  agent.hold();
  answer(() => {
    type('Name', 'Ada');
    assert.equal(questions, 0);
    click('Send');
    assert.equal(questions, 1);
  });
  assert.deepEqual(actions(), []);
  agent.understoodSend({ kind: 'not_send' });
  assert.deepEqual(actions(), []);
  agent.understood({ kind: 'go_on' });
  settle();
  assert.deepEqual(actions(), ['hit', 'unasked']);
  assert.equal(questions, 1);
});

test('a stop also beats a Send that is still waiting for its answer', () => {
  full();
  answer(() => click('Send'));
  assert.equal(actions().length, 3);
  agent.understood({ kind: 'stop' });
  assert.equal(actions().at(-1), 'finished');
  agent.understoodSend({ kind: 'send' });
  settle();
  assert.equal(screen.ready, false);
});

test('an unclear answer about a stop does not limit how many steps the form takes', () => {
  speechStarts();
  speechStops('unclear');
  answer(() => {
    type('Name', 'Ada');
    type('City', 'Paris');
    click('Large');
    click('Small');
    click('Medium');
    click('Send');
  });
  assert.deepEqual(actions(), Array(6).fill('hit'));
  assert.equal(screen.ready, true);
});
