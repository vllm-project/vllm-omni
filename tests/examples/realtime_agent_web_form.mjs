// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { Agent } from '../../examples/online_serving/realtime_agent_web/agent.mjs';
import { form, SETTLE_MS } from '../../examples/online_serving/realtime_agent_web/form.mjs';
import { qwen3Omni } from '../../examples/online_serving/realtime_agent_web/qwen3_omni.mjs';
import { HEIGHT, WIDTH } from '../../examples/online_serving/realtime_agent_web/screen.mjs';
import { parseText } from '../../examples/online_serving/realtime_agent_web/steps.mjs';

let screen, agent, sent, notes, calls, questions;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout'] });
  [sent, notes, calls, questions] = [[], [], 0, 0];
  screen = new form.Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    model: qwen3Omni,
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
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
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
  call('click', { coordinate: [(1000 * x) / WIDTH, (1000 * y) / HEIGHT] });
};
const type = (text) => call('type_text', { text });

function answer(act) {
  for (const { item } of sent.filter((event) => event.item?.type === 'message')) {
    agent.handle({ type: 'conversation.item.created', item });
  }
  agent.handle({ type: 'response.created' });
  act();
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  settle();
}

const settle = () => {
  for (let step = 0; step < 10; step += 1) mock.timers.tick(SETTLE_MS);
};
const speechStarts = () => agent.handle({ type: 'input_audio_buffer.speech_started' });
const speechStops = () => agent.handle({ type: 'input_audio_buffer.speech_stopped' });
const waits = () => notes.filter((row) => row.kind === 'waiting').length;
const fill = (name, text) => {
  click(name);
  type(text);
};

test('one spoken request gets the whole form ready, one step per answer', () => {
  const steps = [() => click('Name'), () => type('Ada'), () => click('City'), () => type('Paris'), () => click('Large'), () => click('Send')];
  for (const [index, step] of steps.entries()) {
    answer(step);
    const last = index === steps.length - 1;
    assert.equal(requests(), last ? index : index + 1);
    assert.deepEqual(sent.at(-1).item?.type ?? sent.at(-1).type, last ? 'message' : 'response.create');
  }
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, selected: null, ready: true, sent: false });
  assert.deepEqual(outputs(), [...Array(5).fill(`Done. ${form.reminder}`), `The form is ready, but not sent. Only the user can send it now. ${form.reminder}`]);
  assert.deepEqual(notes.filter((row) => row.by).map((row) => row.target), ['Name', 'Name', 'City', 'City', 'Large', 'Send']);
  mock.timers.tick(60_000);
  assert.equal(requests(), steps.length - 1);
  assert.equal(waits(), 1);
});

test('repeating a step that already happened counts as a miss and pauses the loop', () => {
  for (const act of [() => click('Name'), () => click('Name'), () => click('Name'), () => click('Name')]) answer(act);
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', 'empty', 'empty', 'empty']);
  assert.equal(notes.at(-1).kind, 'waiting');
  assert.match(outputs().at(-1), /^Nothing changed/);
});

test('a model that keeps changing its mind is stopped after 20 steps, until the user speaks again', () => {
  for (let step = 0; step < 20; step += 1) answer(() => click(step % 2 ? 'Small' : 'Large'));
  mock.timers.tick(60_000);
  assert.equal(notes.filter((row) => row.kind === 'waiting').length, 1);
  assert.equal(requests(), 19);
  agent.handle({ type: 'input_audio_buffer.speech_started' });
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  answer(() => click('Medium'));
  assert.equal(requests(), 20);
});

test('the steps of one answer are all carried out, and then it is the turn of the user', () => {
  answer(() => {
    fill('Name', 'Ada');
    fill('City', 'Paris');
    click('Large');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), Array(5).fill('hit'));
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, selected: null, ready: false, sent: false });
  assert.equal(requests(), 0);
  assert.equal(waits(), 1);
  assert.equal(outputs().length, 5);
  assert.deepEqual(sent.at(-1).item.type, 'message');
  speechStarts();
  speechStops();
  answer(() => {
    fill('City', 'Lyon');
    click('Send');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Lyon', Size: 'Large' }, selected: null, ready: true, sent: false });
  assert.equal(requests(), 0);
});

test('a step is applied only after the screen has shown the one before', () => {
  answer(() => {
    fill('Name', 'Ada');
    click('Small');
    assert.deepEqual(actions(), ['hit']);
    mock.timers.tick(SETTLE_MS - 1);
    assert.equal(screen.state.values.Name, '');
    mock.timers.tick(1);
    assert.equal(screen.state.values.Name, 'Ada');
    assert.equal(screen.state.values.Size, '');
  });
  assert.equal(screen.state.values.Size, 'Small');
});

test('an answer that ends with an open text field is not a whole plan', () => {
  answer(() => {
    fill('Name', 'Ada');
    click('City');
  });
  assert.equal(requests(), 1);
  assert.equal(waits(), 0);
});

for (const when of ['before', 'after']) {
  test(`speech cancels the steps that are left, ${when} the answer has ended`, () => {
    agent.handle({ type: 'conversation.item.created', item: sent[0].item });
    agent.handle({ type: 'response.created' });
    fill('Name', 'Ada');
    if (when === 'after') {
      fill('City', 'Paris');
      click('Send');
      call('wait', {});
      agent.handle({ type: 'response.done', response: { status: 'completed' } });
    }
    speechStarts();
    if (when === 'before') {
      fill('City', 'Paris');
      click('Send');
      call('wait', {});
      agent.handle({ type: 'response.done', response: { status: 'cancelled' } });
    }
    mock.timers.tick(60_000);
    assert.deepEqual(actions(), ['hit', ...Array(4).fill('spoken')]);
    assert.deepEqual(screen.state, { values: { Name: '', City: '', Size: '' }, selected: 'Name', ready: false, sent: false });
    assert.equal(outputs().length, 6);
    assert.equal(waits(), 0);
    assert.equal(sent.at(-1).item.type, 'message');
    speechStops();
    answer(() => type('Ida'));
    assert.equal(screen.state.values.Name, 'Ida');
  });
}

test('Stop cancels the steps that are left and sends nothing more', () => {
  agent.handle({ type: 'conversation.item.created', item: sent[0].item });
  agent.handle({ type: 'response.created' });
  fill('Name', 'Ada');
  click('Small');
  agent.stop();
  assert.deepEqual(actions(), ['hit', 'after_stop', 'after_stop']);
  sent.length = 0;
  fill('City', 'Paris');
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', ...Array(4).fill('after_stop')]);
  assert.deepEqual(screen.state.values, { Name: '', City: '', Size: '' });
  assert.deepEqual(sent, []);
});

test('a step that changes nothing cancels the rest, so a wrong form does not get ready', () => {
  answer(() => {
    fill('Name', 'Ada');
    fill('City', 'Paris');
    click('Large');
  });
  speechStarts();
  speechStops();
  answer(() => {
    call('click', { coordinate: [0, 0] });
    type('Lyon');
    click('Send');
    call('wait', {});
  });
  assert.deepEqual(actions().slice(5), ['empty', 'dropped', 'dropped']);
  assert.equal(screen.ready, false);
  assert.equal(outputs().at(-1), 'Not applied: the steps before this were not finished.');
  assert.equal(requests(), 1);
});

test('after a refused Send the user has to speak, and the rest of the plan is dropped', () => {
  answer(() => {
    click('Medium');
    click('Send');
    fill('City', 'London');
  });
  mock.timers.tick(60_000);
  assert.deepEqual(actions(), ['hit', 'hit', 'dropped', 'dropped']);
  assert.equal(screen.state.values.City, '');
  assert.equal(requests(), 0);
  assert.equal(waits(), 1);
  assert.match(outputs().at(-1), /^Not applied: Not sent\. Still empty: (Name, City|City, Name)\.$/);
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

test('text without a selected field changes nothing', () => {
  answer(() => type('Ada'));
  assert.deepEqual(actions(), ['empty']);
  assert.equal(screen.state.values.Name, '');
});

test('text chosen before the user selected another field is not typed there', () => {
  answer(() => click('Name'));
  answer(() => {
    screen.click(...centre('City'));
    mock.timers.tick(SETTLE_MS);
    type('Ada');
  });
  assert.deepEqual(actions(), ['hit', 'stale']);
  assert.deepEqual(screen.state.values, { Name: '', City: '', Size: '' });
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
    call('click', { coordinate: 'left' });
    click('Large');
  });
  assert.deepEqual(actions(), ['stale', 'stale', 'invalid', 'dropped']);
  assert.equal(screen.values.Size, 'Small');
  assert.equal(outputs().at(-1), 'Not applied: the plan stopped before this step.');
});

test('a correction replaces the text and the chosen size', () => {
  for (const act of [() => click('Name'), () => type('Ada'), () => click('Name'), () => type('Ida'), () => click('Small'), () => click('Large')]) answer(act);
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
  for (const output of outputs().slice(1)) assert.match(output, /^Not sent\. Still empty: (Name, City|City, Name)\./);
  answer(() => click('Name'));
  assert.equal(screen.message, '');
});

test('Send is refused while a text field is open, so the form does not get ready with an old value', () => {
  answer(() => {
    fill('Name', 'Ada');
    fill('City', 'Paris');
    click('Large');
  });
  speechStarts();
  speechStops();
  answer(() => {
    click('City');
    click('Send');
  });
  mock.timers.tick(60_000);
  assert.equal(screen.ready, false);
  assert.match(outputs().at(-1), /^Not sent\. Nothing was typed into City\./);
  assert.equal(requests(), 0);
  speechStarts();
  speechStops();
  answer(() => {
    fill('City', 'Lyon');
    click('Send');
  });
  assert.deepEqual([screen.ready, screen.values.City], [true, 'Lyon']);
});

test('a plan may repeat what the form already holds', () => {
  const all = (city) => () => {
    fill('Name', 'Ada');
    fill('City', city);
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
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Lyon', Size: 'Large' }, selected: null, ready: true, sent: false });
  assert.deepEqual(actions().slice(5), ['hit', 'hit', 'hit', 'hit', 'empty', 'hit']);
  assert.equal(outputs().at(-1), 'ok');
  assert.equal(requests(), 0);
});

test('an answer that starts while the user is already speaking changes nothing', () => {
  answer(() => click('Large'));
  assert.equal(requests(), 1);
  speechStarts();
  answer(() => {
    fill('Name', 'Ada');
    click('Send');
  });
  assert.deepEqual(actions(), ['hit', 'spoken', 'spoken', 'spoken']);
  assert.equal(waits(), 0);
  speechStops();
  answer(() => fill('Name', 'Ada'));
  assert.equal(screen.values.Name, 'Ada');
});

test('a refusal stays on the screen until something changes', () => {
  answer(() => click('Send'));
  const { layout, message } = screen;
  assert.match(message, /^Not sent/);
  answer(() => call('click', { coordinate: [0, 0] }));
  assert.deepEqual([screen.layout, screen.message], [layout, message]);
  answer(() => click('Small'));
  assert.equal(screen.message, '');
});

test('after a refused Send, a miss in the next answer is asked again', () => {
  answer(() => click('Send'));
  speechStarts();
  speechStops();
  answer(() => call('click', { coordinate: [0, 0] }));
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
  fill('Name', 'Ada');
  fill('City', 'Paris');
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
  assert.equal(requests(), 1);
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
  for (const act of [() => type('Eve'), () => click('Large'), () => click('Send')]) says(act);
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
    fill('City', 'Lyon');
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
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Small' }, selected: null, ready: false, sent: true });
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
  answer(() => fill('City', 'Lyon'));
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
  assert.deepEqual([screen.sent, screen.message], [false, 'Not sent. Nothing was typed into City.']);
  press('Send');
  assert.equal(screen.sent, true);
});

test('a tool the task does not offer is refused', () => {
  answer(() => call('drag', { x: 1, y: 1 }));
  assert.deepEqual(actions(), ['invalid']);
});

test('only short text on one line is typed', () => {
  assert.deepEqual(parseText('{"text": "  Ada \\n Lovelace "}'), { text: 'Ada Lovelace' });
  assert.deepEqual(parseText(JSON.stringify({ text: 'a'.repeat(60) })), { text: 'a'.repeat(60) });
  for (const bad of ['', 'null', '{}', '{"text": 5}', '{"text": " "}', JSON.stringify({ text: 'a'.repeat(61) })]) {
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
  agent.question = () => (questions += 1);
  answer(() => {
    fill('Name', 'Ada');
    fill('City', 'Paris');
    click('Small');
  });
  userSpeaks();
}
const userSpeaks = () => {
  speechStarts();
  speechStops();
};
const understood = (kind) => {
  agent.understood({ kind });
  settle();
};
const unasked = 'Not applied: the user has not asked to send the form.';

test('a Send of the model waits until the page knows if the user asked for it', () => {
  full();
  answer(() => {
    click('Large');
    click('Send');
  });
  assert.equal(questions, 1);
  assert.deepEqual(actions().slice(5), ['hit']);
  assert.deepEqual([screen.state.values.Size, screen.ready, waits()], ['Large', false, 1]);
  understood('send');
  assert.deepEqual([actions().at(-1), screen.ready, waits()], ['hit', true, 2]);
  assert.match(outputs().at(-1), /^The form is ready, but not sent/);
});

test('a Send that the user did not ask for changes nothing, and the page waits for the user', () => {
  full();
  answer(() => click('Large'));
  const asked = requests();
  answer(() => click('Send'));
  understood('not_send');
  mock.timers.tick(60_000);
  assert.deepEqual([actions().at(-1), outputs().at(-1)], ['unasked', unasked]);
  assert.deepEqual(screen.state, { values: { Name: 'Ada', City: 'Paris', Size: 'Large' }, selected: null, ready: false, sent: false });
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
  assert.deepEqual(actions().slice(5), ['unasked', 'dropped']);
  assert.equal(screen.state.values.Size, 'Small');
});

test('without an answer the page does what the model says, and the user still has to confirm', () => {
  full();
  answer(() => click('Send'));
  assert.equal(screen.ready, false);
  understood('unclear');
  assert.deepEqual([screen.ready, screen.sent], [true, false]);
});

test('with the help off nobody is asked, and the user still has to confirm', () => {
  agent = new Agent({ ...agent, help: false });
  agent.start();
  full();
  answer(() => click('Send'));
  assert.deepEqual([questions, screen.ready, screen.sent], [0, true, false]);
});

test('only a click on Send needs the question, once for each request', () => {
  full();
  answer(() => click('Large'));
  answer(() => call('wait', {}));
  assert.equal(questions, 0);
  userSpeaks();
  answer(() => click('Send'));
  assert.equal(questions, 1);
  settle();
  assert.equal(questions, 1);
  understood('send');
  userSpeaks();
  answer(() => click('Send'));
  assert.equal(questions, 2);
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
  assert.deepEqual([actions().at(-1), requests()], ['stale', asked + 1]);
  answer(() => click('Send'));
  agent.stop();
  assert.equal(actions().at(-1), 'after_stop');
  assert.equal(screen.ready, false);
});

test('what the user says last decides, also after a Send that was refused', () => {
  agent.question = () => (questions += 1);
  answer(() => {
    fill('Name', 'Ada');
    click('Large');
    click('Send');
  });
  understood('send');
  assert.match(outputs().at(-1), /^Not sent. Still empty: City/);
  userSpeaks();
  answer(() => {
    fill('City', 'Paris');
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

test('every step of a plan names its tool call and the screenshot the plan was made from', () => {
  answer(() => {
    fill('Name', 'Ada');
    call('wait', {});
  });
  const seen = notes.find((row) => row.kind === 'response_started').screenshot;
  const rows = notes.filter((row) => row.call_id);
  assert.ok(notes.some((row) => row.kind === 'screenshot' && row.id === seen));
  assert.deepEqual(rows.map((row) => [row.kind, row.call_id]), [['click', 'call_1'], ['type_text', 'call_2'], ['wait', 'call_3']]);
  assert.ok(rows.every((row) => row.screenshot === seen));
});

test('a step left over from the answer before does not count as a step of the new answer', () => {
  for (const { item } of sent.filter((event) => event.item?.type === 'message')) agent.handle({ type: 'conversation.item.created', item });
  agent.handle({ type: 'response.created' });
  fill('Name', 'Ada');
  agent.handle({ type: 'response.created' });
  assert.deepEqual(actions(), ['hit', 'replaced']);
  settle();
  const asked = requests();
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  mock.timers.tick(0);
  assert.equal(requests(), asked);
  mock.timers.tick(1000);
  assert.equal(requests(), asked + 1);
});
