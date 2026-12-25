// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { Agent, errorOf } from '../../examples/online_serving/realtime_agent_web/agent.mjs';
import { qwen3Omni } from '../../examples/online_serving/realtime_agent_web/qwen3_omni.mjs';
import { clicking, parseRequest, requestQuestion, sending } from '../../examples/online_serving/realtime_agent_web/request.mjs';
import { HEIGHT, HOLD_MS, Screen, WIDTH } from '../../examples/online_serving/realtime_agent_web/screen.mjs';
import { parsePoint } from '../../examples/online_serving/realtime_agent_web/steps.mjs';

let screen, agent, sent, notes, ended, calls, restarts;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout'] });
  [sent, notes, ended, calls, restarts] = [[], [], [], 0, 0];
  screen = new Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    model: qwen3Omni,
    screen,
    send: (event) => sent.push(event),
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end: (reason) => ended.push(reason),
    restart: () => (restarts += 1),
  });
  agent.start();
  admit();
});

const kinds = () => sent.map((event) => event.item?.type ?? event.type);
const outputs = () => sent.filter((event) => event.item?.type === 'function_call_output').map((event) => event.item.output);
const requests = () => kinds().filter((kind) => kind === 'response.create').length;
const screenshots = () => kinds().filter((kind) => kind === 'message').length;
const clicks = () => notes.filter((row) => row.kind === 'click').map((row) => row.outcome);

function admit() {
  for (const { item } of sent.filter((event) => event.item?.type === 'message')) {
    agent.handle({ type: 'conversation.item.created', item });
  }
}

function speak(ms) {
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: ms });
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
}

const created = (id) => agent.handle({ type: 'response.created', response: { id } });
const done = () => agent.handle({ type: 'response.done', response: { status: 'completed' } });

function call(square, id = `call_${++calls}`, response_id = undefined) {
  const point = { coordinate: [(square.x * 1000) / WIDTH, (square.y * 1000) / HEIGHT] };
  const item = { type: 'function_call', name: 'click', call_id: id, arguments: JSON.stringify(point) };
  agent.handle({ type: 'response.output_item.done', response_id, item });
}

test('one request keeps the model clicking: result, moved squares, new screenshot, next request', () => {
  speak();
  for (let round = 0; round < 3; round += 1) {
    created();
    sent.length = 0;
    call(screen.squares.blue);
    done();
    assert.deepEqual(kinds(), ['function_call_output']);
    mock.timers.tick(HOLD_MS);
    assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
    admit();
  }
  assert.deepEqual(clicks(), ['hit', 'hit', 'hit']);
  assert.deepEqual(outputs(), ['You clicked the blue square. Since the user last spoke you have clicked 3 squares: 3 blue.']);
});

test('a miss is reported to the model before the next request', () => {
  speak();
  created();
  sent.length = 0;
  call({ x: 0, y: 0 });
  done();
  mock.timers.tick(0);
  assert.deepEqual(clicks(), ['empty']);
  assert.match(outputs()[0], /^No square is at this point/);
  assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
});

const wait = (response_id) =>
  agent.handle({ type: 'response.output_item.done', response_id, item: { type: 'function_call', name: 'wait', call_id: `wait_${++calls}`, arguments: '{}' } });

for (const [order, act, applied] of [
  ['after a click', () => (call(screen.squares.blue), wait()), 'hit'],
  ['before a click', () => (wait(), call(screen.squares.blue)), 'waiting'],
]) {
  test(`the wait tool ${order} pauses the loop until the next speech`, () => {
    speak();
    created();
    act();
    done();
    mock.timers.tick(60_000);
    assert.deepEqual(clicks(), [applied]);
    assert.equal(notes.filter((row) => row.kind === 'waiting').length, 1);
    assert.equal(requests(), 0);
    speak();
    mock.timers.tick(2000);
    assert.equal(requests(), 1);
    admit();
    created();
    call(screen.squares.blue);
    assert.equal(clicks().at(-1), 'hit');
  });
}

test('a wait of the answer before does not end the next one', () => {
  speak();
  created('first');
  speak();
  created('second');
  wait('first');
  call(screen.squares.blue, 'right', 'second');
  assert.deepEqual(clicks(), ['hit']);
});

test('a request that waits for the squares does not outlive the wait tool', () => {
  speak();
  mock.timers.tick(1900);
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(100);
  created();
  wait();
  done();
  mock.timers.tick(60_000);
  assert.equal(requests(), 0);
});

test('what the model says is noted, as text or as a transcript', () => {
  for (const content of [[{ type: 'output_text', text: 'one' }], [{ type: 'output_audio', transcript: 'two' }], [{ type: 'output_text', text: '\n' }], []]) {
    agent.handle({ type: 'response.output_item.done', item: { type: 'message', role: 'assistant', content } });
  }
  assert.deepEqual(notes.filter((row) => row.kind === 'text').map((row) => row.text), ['one', 'two']);
});

test('three misses in a row pause the loop', () => {
  speak();
  for (let miss = 0; miss < 3; miss += 1) {
    created();
    call({ x: 0, y: 0 });
    done();
    mock.timers.tick(0);
  }
  assert.equal(requests(), 2);
  assert.equal(notes.at(-1).kind, 'waiting');
});

test('speaking again gives the model three new tries', () => {
  for (const misses of [3, 1]) {
    speak();
    for (let miss = 0; miss < misses; miss += 1) {
      created();
      call({ x: 0, y: 0 });
      done();
      mock.timers.tick(0);
    }
  }
  assert.equal(notes.filter((row) => row.kind === 'waiting').length, 1);
  assert.equal(notes.at(-1).kind, 'asked');
});

test('a session that starts while the squares move shows them once they have moved', () => {
  screen.click(screen.squares.red.x, screen.squares.red.y);
  sent.length = 0;
  agent = new Agent({ ...agent });
  agent.start();
  assert.deepEqual(kinds(), []);
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(kinds(), ['message']);
});

test('a click chosen before the squares moved is not applied', () => {
  speak();
  created();
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  call(screen.squares.blue);
  assert.deepEqual(clicks(), ['stale']);
  assert.deepEqual(outputs(), ['Not applied: the screen changed before this click.']);
  assert.equal(screen.layout, 1);
});

test('a repeated call event runs once', () => {
  speak();
  created();
  call({ x: 0, y: 0 }, 'same');
  call({ x: 0, y: 0 }, 'same');
  assert.deepEqual(clicks(), ['empty']);
});

test('a screenshot admitted after the response started does not count as seen', () => {
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  created();
  admit();
  call(screen.squares.blue);
  assert.deepEqual(clicks(), ['stale']);
});

test('Stop blocks calls that arrive later and sends nothing more', () => {
  speak();
  created();
  sent.length = 0;
  agent.stop();
  call(screen.squares.blue);
  done();
  mock.timers.tick(60_000);
  assert.deepEqual(clicks(), ['after_stop']);
  assert.equal(screen.layout, 0);
  assert.deepEqual(sent, []);
});

test('after three answers without a click the loop waits for speech', () => {
  speak();
  for (let answer = 0; answer < 3; answer += 1) {
    created();
    done();
    mock.timers.tick(1000);
  }
  assert.equal(requests(), 2);
  mock.timers.tick(60_000);
  assert.equal(requests(), 2);
  assert.equal(notes.at(-1).kind, 'waiting');
  speak();
  mock.timers.tick(2000);
  assert.equal(requests(), 3);
});

test('no screenshot is sent while a request or a response is open', () => {
  speak();
  mock.timers.tick(2000);
  assert.equal(kinds().at(-1), 'response.create');
  const before = sent.length;
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  assert.equal(sent.length, before);
  created();
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  assert.equal(sent.length, before);
});

test('a refused request is retried', () => {
  speak();
  mock.timers.tick(2000);
  agent.handle({ type: 'error', error: { code: 'response_already_active', message: 'busy' } });
  mock.timers.tick(1000);
  assert.equal(requests(), 2);
});

test('a request refused right after a click is not repeated at once', () => {
  speak();
  created();
  call({ x: 0, y: 0 });
  done();
  mock.timers.tick(0);
  assert.equal(requests(), 1);
  agent.handle({ type: 'error', error: { code: 'response_already_active', message: 'busy' } });
  mock.timers.tick(999);
  assert.equal(requests(), 1);
  mock.timers.tick(1);
  assert.equal(requests(), 2);
});

test('a request that waits for the squares gives way to a response that has started', () => {
  speak();
  mock.timers.tick(1900);
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(100);
  created();
  const before = sent.length;
  mock.timers.tick(HOLD_MS);
  assert.equal(sent.length, before);
});

test('a request without an answer is retried', () => {
  speak();
  mock.timers.tick(2000);
  mock.timers.tick(3000);
  mock.timers.tick(1000);
  assert.equal(requests(), 2);
});

test('errors that no retry can fix end the session', () => {
  for (const code of ['input_backpressure', 'input_capacity_exceeded', 'server_vad_unavailable']) {
    agent.handle({ type: 'error', error: { code, message: code } });
  }
  assert.equal(ended.length, 3);
  assert.match(ended[2], /server-vad extra/);
});

test('both error shapes of the server are read', () => {
  const expected = { code: 'unsupported', message: 'no' };
  assert.deepEqual(errorOf({ type: 'error', error: expected }), expected);
  assert.deepEqual(errorOf({ type: 'error', code: 'unsupported', error: 'no' }), expected);
});

test('a correction spoken while the squares move is answered from the new screenshot', () => {
  speak();
  created();
  call(screen.squares.blue);
  done();
  mock.timers.tick(HOLD_MS / 2);
  agent.handle({ type: 'input_audio_buffer.speech_started' });
  mock.timers.tick(HOLD_MS);
  assert.equal(screenshots(), 2);
  assert.equal(requests(), 0);
  admit();
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  created();
  call(screen.squares.red);
  assert.deepEqual(clicks(), ['hit', 'hit']);
});

for (const help of [true, false]) {
  for (const [arrives, outcome] of [['before', 'stale'], ['during', 'speaking'], ['after', 'stale'], ['in the answer to', 'replaced']]) {
    test(`a late click ${arrives} a correction is dropped and one click reaches the new square, ${help ? 'with' : 'without'} help`, () => {
      agent = new Agent({ ...agent, help });
      agent.start();
      admit();
      speak();
      created('first');
      const before = { ...screen.squares.blue };
      screen.click(screen.squares.green.x, screen.squares.green.y);
      mock.timers.tick(HOLD_MS);
      const moved = screen.layout;
      const late = () => (call(before, 'late', 'first'), done(), mock.timers.tick(0), admit());

      if (arrives === 'before') late();
      if (arrives === 'in the answer to') done(), admit();
      agent.handle({ type: 'input_audio_buffer.speech_started' });
      if (arrives === 'during') late();
      agent.handle({ type: 'input_audio_buffer.speech_stopped' });
      agent.understood({ kind: 'number', times: 1 });
      if (arrives === 'after') late();

      created('second');
      if (arrives === 'in the answer to') call(screen.squares.red, 'late', 'first');
      assert.equal(screen.layout, moved);
      call(screen.squares.red, 'right', 'second');
      call(screen.squares.red, 'again', 'second');
      done();

      const rows = notes.filter((row) => row.kind === 'click');
      const shown = rows.map((row) => notes.find(({ kind, id }) => kind === 'screenshot' && id === row.screenshot).layout);
      assert.deepEqual(rows.map((row) => row.call_id), ['late', 'right', 'again']);
      assert.deepEqual(rows.map((row) => row.outcome), [outcome, 'hit', help ? 'finished' : 'stale']);
      assert.deepEqual(shown, [moved - 1, moved, moved]);
      assert.equal(rows[1].colour, 'red');
      assert.equal(screen.layout, moved + 1);
    });
  }
}

test('the file of the model decides when it gets a screenshot and how', () => {
  const model = { ...qwen3Omni, wantsScreenshot: ({ asking }) => asking, screenshot: (id) => ({ type: 'frame', id }) };
  agent = new Agent({ ...agent, model, help: false });
  sent.length = 0;
  agent.start();
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(kinds(), []);
  speak();
  mock.timers.tick(2000);
  assert.deepEqual(kinds(), ['frame', 'response.create']);
});

test('squares moved during the last idle answer are shown before the loop waits', () => {
  speak();
  for (let answer = 0; answer < 3; answer += 1) {
    created();
    if (answer === 2) {
      screen.click(screen.squares.red.x, screen.squares.red.y);
      mock.timers.tick(HOLD_MS);
    }
    const before = screenshots();
    done();
    assert.equal(screenshots() - before, answer === 2 ? 1 : 0);
    mock.timers.tick(1000);
  }
  assert.equal(notes.at(-2).kind, 'screenshot');
  assert.equal(notes.at(-1).kind, 'waiting');
});

test('only complete points inside the screen are accepted', () => {
  assert.deepEqual(parsePoint('{"coordinate": [500, 1000]}'), { x: WIDTH / 2, y: HEIGHT });
  for (const bad of [
    '',
    '{',
    'null',
    '{"x": 5, "y": 6}',
    '{"coordinate": 5}',
    '{"coordinate": "56"}',
    '{"coordinate": [5]}',
    '{"coordinate": [5, 6, 7]}',
    '{"coordinate": ["5", 6]}',
    '{"coordinate": [5, null]}',
    '{"coordinate": [5, 1001]}',
    '{"coordinate": [-1, 5]}',
  ]) {
    assert.equal(parsePoint(bad), null, bad);
  }
});

test('a click that cannot be read keeps what the model sent in the trace', () => {
  speak();
  created();
  const item = { type: 'function_call', name: 'click', call_id: 'unread', arguments: '{"x": 5, "y": 6}' };
  agent.handle({ type: 'response.output_item.done', item });
  const { outcome, wrote } = notes.find((row) => row.call_id === 'unread');
  assert.deepEqual([outcome, wrote, outputs()], ['invalid', item.arguments, ['Not applied: click needs coordinate as [x, y], two numbers from 0 to 1000.']]);
});

test('a click while the squares move hits nothing', () => {
  const { x, y } = screen.squares.blue;
  assert.equal(screen.click(x, y), 'blue');
  assert.equal(screen.click(x, y), null);
  assert.equal(screen.layout, 1);
});

test('every square moves to a free place on the screen', () => {
  for (let round = 0; round < 500; round += 1) {
    const before = screen.squares;
    screen.click(before.blue.x, before.blue.y);
    mock.timers.tick(HOLD_MS);
    const after = Object.values(screen.squares);
    assert.equal(new Set(after.map(({ cell }) => cell)).size, 4);
    for (const [colour, { cell, x, y }] of Object.entries(screen.squares)) {
      assert.notEqual(cell, before[colour].cell);
      assert.ok(x >= 44 && x <= WIDTH - 44 && y >= 44 && y <= HEIGHT - 44);
    }
  }
});

function clickRight(times) {
  for (let i = 0; i < times; i += 1) { created(); call(screen.squares.blue); done(); mock.timers.tick(HOLD_MS); admit(); }
}

const CORNER = { x: 0, y: 0 };
function miss(square = CORNER) {
  created(); call(square); done(); mock.timers.tick(0); admit();
}
const heardAgain = () => { agent.restarted(() => sent.push({ type: 'replayed' })); admit(); };

test('the same miss twice after a right click starts a new conversation', () => {
  speak(); clickRight(1); miss(); assert.equal(restarts, 0); miss(); assert.equal(restarts, 1);
  const before = requests(); sent.length = 0; heardAgain();
  assert.deepEqual(kinds(), ['message', 'replayed']);
  mock.timers.tick(4000); assert.equal(requests(), 1); assert.ok(before > 0);
});
test('a new conversation may number its calls from the start again', () => {
  speak(); created(); call(screen.squares.blue, 'c1'); done(); mock.timers.tick(HOLD_MS); admit();
  miss(); miss(); heardAgain(); speak();
  created(); call(screen.squares.blue, 'c1'); done(); assert.equal(clicks().at(-1), 'hit');
});
test('two different misses, or misses before any right click, start nothing new', () => {
  speak(); miss(); miss(); assert.equal(restarts, 0);
  speak(); clickRight(1); miss(); miss({ x: 0, y: 5 }); assert.equal(restarts, 0);
});
test('a repeated miss while the user speaks starts nothing new, then or later', () => {
  speak(); clickRight(1); miss(); created(); call(CORNER);
  agent.handle({ type: 'input_audio_buffer.speech_started' }); done(); assert.equal(restarts, 0);
  agent.handle({ type: 'input_audio_buffer.speech_stopped' }); mock.timers.tick(2000); clickRight(3); assert.equal(restarts, 0);
});
test('Stop before the new conversation is ready sends nothing more', () => {
  speak(); clickRight(1); miss(); miss(); agent.stop(); sent.length = 0; mock.timers.tick(10000); assert.deepEqual(sent, []);
});
test('a hit is answered with the colour and the clicks since the user last spoke', () => {
  speak(); created(); sent.length = 0; call(screen.squares.blue); done(); mock.timers.tick(HOLD_MS); admit();
  created(); call(screen.squares.red); done(); mock.timers.tick(HOLD_MS); admit(); created(); call({ x: 0, y: 0 }); done();
  assert.match(outputs()[0], /clicked 1 square: 1 blue\.$/); assert.equal(outputs()[1], 'You clicked the red square. Since the user last spoke you have clicked 2 squares: 1 blue, 1 red.');
  assert.match(outputs()[2], /^No square is at this point/);
  mock.timers.tick(1000); admit(); speak(); created(); call(screen.squares.red); done(); assert.match(outputs()[3], /clicked 1 square: 1 red\.$/);
});
test('the count goes on in a new conversation, until the user speaks again', () => {
  const clickRed = () => { created(); call(screen.squares.red); done(); mock.timers.tick(HOLD_MS); admit(); return outputs().at(-1).split('clicked ')[2]; };
  speak(5000); assert.equal(clickRed(), '1 square: 1 red.'); miss(); miss(); assert.equal(restarts, 1);
  agent.restarted(() => 640); admit(); speak(0); assert.equal(clickRed(), '2 squares: 2 red.');
  speak(640); assert.equal(clickRed(), '1 square: 1 red.');
});
test('of two clicks in one answer only the first is applied and counted', () => {
  speak(); created(); call(screen.squares.blue); call(screen.squares.blue); done(); mock.timers.tick(HOLD_MS); admit();
  created(); call(screen.squares.blue); assert.deepEqual(clicks(), ['hit', 'stale', 'hit']); assert.match(outputs().at(-1), /clicked 2 squares: 2 blue\.$/);
});

const understood = (kind, times) => agent.understood({ kind, times });
const waits = () => { created(); wait(); done(); };
const messages = () => sent.filter((event) => event.item?.type === 'message').map((event) => event.item.content);
const paused = () => { mock.timers.tick(60_000); return notes.filter((row) => row.kind !== 'screenshot').at(-1).kind === 'waiting'; };
function clickAll(colours) {
  for (const colour of colours) { created(); call(screen.squares[colour]); done(); mock.timers.tick(HOLD_MS); admit(); }
}

test('a wait during a request without an end goes on in a new conversation that knows the clicks', () => {
  speak(); understood('no_end'); clickRight(3); waits();
  assert.equal(restarts, 1); assert.equal(notes.at(-1).after, 'wait');
  sent.length = 0; heardAgain();
  assert.deepEqual(kinds(), ['message', 'replayed']);
  assert.deepEqual(messages()[0].map((part) => part.type), ['input_image', 'input_text']);
  assert.match(messages()[0][1].text, /you have clicked 3 squares for it: 3 blue\. That request still stands, so go on with it\.$/);
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: -1 }); agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  clickRight(1); assert.equal(clicks().at(-1), 'hit'); assert.match(outputs().at(-1), /clicked 4 squares: 4 blue\.$/);
  clickRight(1); waits(); assert.equal(restarts, 2);
});
test('a new conversation that waits before its first right click stays paused', () => {
  speak(); understood('no_end'); clickRight(3); waits(); heardAgain(); waits();
  assert.equal(restarts, 1); assert.ok(paused());
});
for (const [name, kind, times] of [['stop', 'stop'], ['a few', 'a_few'], ['unclear', 'unclear'], ['a number not reached yet', 'number', 5], ['no answer', null]]) {
  test(`a wait is final when the kind of request is ${name}`, () => {
    speak(); clickRight(3); if (kind) understood(kind, times); waits();
    assert.equal(restarts, 0); assert.ok(paused()); assert.equal(requests(), 3);
  });
}
test('a stop is never undone, whatever the kind of request before or after it', () => {
  for (const kind of ['no_end', 'stop', 'unclear', null]) {
    speak(); understood('no_end'); clickRight(3);
    agent.handle({ type: 'input_audio_buffer.speech_started' }); understood('no_end');
    agent.handle({ type: 'input_audio_buffer.speech_stopped' });
    const before = [clicks().length, requests()];
    waits(); if (kind) understood(kind);
    assert.ok(paused()); assert.deepEqual([clicks().length, requests(), restarts], [...before, 0], String(kind));
  }
});
test('a model that clicks on after a stop is held back once the kind is known', () => {
  speak(); created(); understood('stop'); call(screen.squares.blue); done();
  assert.deepEqual(clicks(), ['finished']); assert.match(outputs()[0], /request of the user is finished/);
  assert.ok(paused()); assert.equal(requests(), 0);
});
test('the page stops at the number of clicks the user asked for', () => {
  speak(); understood('number', 3); clickRight(3);
  assert.ok(paused()); assert.equal(requests(), 2); assert.deepEqual(clicks(), ['hit', 'hit', 'hit']);
  speak(); clickRight(1); assert.equal(clicks().at(-1), 'hit');
});
test('the page stops after five clicks when the user asked for a few', () => {
  speak(); understood('a_few'); clickRight(5);
  assert.ok(paused()); assert.equal(requests(), 4); assert.equal(clicks().length, 5);
});
test('a third miss that repeats the second one starts a new conversation instead of a pause', () => {
  speak(); understood('no_end'); clickRight(2); miss([10, 10]); miss(); miss();
  assert.equal(restarts, 1); assert.ok(!paused());
  heardAgain(); miss([10, 10]); miss(); miss(); assert.equal(restarts, 1); assert.ok(paused());
});
test('a number that is known only after it was reached ends the clicking then', () => {
  speak(); clickRight(2); created(); understood('number', 2); call(screen.squares.blue); done();
  assert.deepEqual(clicks(), ['hit', 'hit', 'finished']); assert.ok(paused());
});
test('no click is applied while the server hears the user speak', () => {
  speak(); created(); agent.handle({ type: 'input_audio_buffer.speech_started' }); call(screen.squares.blue); done();
  assert.deepEqual(clicks(), ['speaking']); assert.deepEqual(outputs(), ['Not applied: the user is speaking.']); assert.equal(screen.layout, 0);
});
test('a wait while the user speaks, or after Stop, opens no new conversation', () => {
  speak(); understood('no_end'); clickRight(3); created(); wait();
  agent.handle({ type: 'input_audio_buffer.speech_started' }); done(); assert.equal(restarts, 0);
  agent.handle({ type: 'input_audio_buffer.speech_stopped' }); understood('no_end'); clickRight(3);
  agent.stop(); sent.length = 0; waits(); mock.timers.tick(60_000);
  assert.equal(restarts, 0); assert.deepEqual(sent, []);
});
const blue = (times) => Array(times).fill('blue');
for (const [name, colours, expected] of [['two colours in a row', ['blue', 'red', 'blue', 'red'], 0], ['a few clicks on one colour and then another', [...blue(8), 'red'], 0], ['a single click', ['blue'], 0], ['one wrong click in nine', [...blue(4), 'red', ...blue(4)], 0], ['one wrong click in ten', [...blue(4), 'red', ...blue(5)], 1], ['one wrong click at the end of ten', [...blue(9), 'red'], 1]]) {
  test(`a wait after ${name} ${expected ? 'goes on' : 'stays in the same conversation'}`, () => {
    speak(); understood('no_end'); clickAll(colours); waits(); assert.equal(restarts, expected);
  });
}
test('a new conversation that waits after one right click stays paused', () => {
  speak(); understood('no_end'); clickRight(3); waits(); heardAgain(); clickRight(1); waits();
  assert.equal(restarts, 1); assert.ok(paused());
});
test('a click from before a short stop is not applied after it', () => {
  speak(); understood('no_end'); clickRight(3); waits(); heardAgain(); speak(); created(); speak();
  call(screen.squares.blue); assert.equal(clicks().at(-1), 'stale');
});
test('a click from an answer that began during a short stop is not applied after it', () => {
  speak(); understood('no_end'); clickRight(3); agent.handle({ type: 'input_audio_buffer.speech_started' }); created();
  agent.handle({ type: 'input_audio_buffer.speech_stopped' }); call(screen.squares.blue); assert.equal(clicks().at(-1), 'stale');
});
test('two equal misses right after a stop open no new conversation', () => {
  speak(); understood('no_end'); clickRight(3); speak(); miss(); miss(); understood('stop'); done();
  assert.equal(restarts, 0); assert.ok(paused());
});
test('a stop that is understood after a repeated miss opens no new conversation', () => {
  speak(); clickRight(2); miss(); created(); call(CORNER); understood('stop'); done();
  assert.equal(restarts, 0); assert.ok(paused());
});
test('hits of the last request do not count when the next one waits after a single click', () => {
  speak(); understood('no_end'); clickRight(3); speak(); understood('no_end'); clickRight(1); waits();
  assert.equal(restarts, 0); assert.ok(paused());
});
test('a stop that is understood in time asks the model for nothing', () => {
  agent.handle({ type: 'input_audio_buffer.speech_started' }); agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  understood('stop'); assert.ok(paused()); assert.equal(requests(), 0);
});
test('a repeated miss and a wait in one answer open no new conversation when the request may end', () => {
  speak(); understood('unclear'); clickRight(2); miss(); created(); call(CORNER); wait(); done();
  assert.equal(restarts, 0); assert.ok(paused());
});
test('the kind of the last request does not hold for the next one', () => {
  for (const [kind, times] of [['stop'], ['number', 1]]) {
    speak(); clickRight(1); understood(kind, times); speak(); clickRight(1); assert.equal(clicks().at(-1), 'hit', kind);
  }
});
test('a new conversation after two equal misses gets no note', () => {
  speak(); understood('no_end'); clickRight(2); miss(); miss(); assert.equal(notes.at(-1).after, 'miss');
  sent.length = 0; heardAgain(); assert.deepEqual(messages()[0].map((part) => part.type), ['input_image']);
});

const reply = (name, args) => `<tool_call>\n${JSON.stringify({ name, arguments: args })}\n</tool_call>`;
test('only one complete answer names the kind of request', () => {
  assert.deepEqual(parseRequest(clicking, reply('request', { kind: 'no_end' })), { kind: 'no_end' });
  assert.deepEqual(parseRequest(clicking, reply('request', { kind: 'number', times: 3 })), { kind: 'number', times: 3 });
  assert.deepEqual(parseRequest(clicking, reply('request', { kind: 'stop', times: 3 })), { kind: 'stop' });
  for (const bad of [undefined, null, '', 'no_end', '<tool_call>{</tool_call>', '<tool_call>{}</tool_call>', '<tool_call>{"name": "request", "arguments": null}</tool_call>', reply('click', { kind: 'stop' }), reply('request', { kind: 'go' }), reply('request', { kind: 'number' }), reply('request', { kind: 'number', times: 0 }), reply('request', { kind: 'number', times: '3' }), reply('request', { kind: 'stop' }) + reply('request', { kind: 'no_end' })]) {
    assert.deepEqual(parseRequest(clicking, bad), { kind: 'unclear' }, String(bad));
  }
});
test('the question carries the recording as a WAV file', () => {
  const chunks = [new Int16Array([1, 2]).buffer, new Int16Array([3, -4]).buffer];
  const question = requestQuestion(clicking, 'model', chunks, 16_000);
  const file = Buffer.from(question.messages[1].content[0].input_audio.data, 'base64');
  assert.equal(file.toString('latin1', 0, 4) + file.toString('latin1', 8, 16), 'RIFFWAVEfmt ');
  assert.deepEqual([4, 24, 28, 40].map((at) => file.readUInt32LE(at)), [44, 16_000, 32_000, 8]);
  assert.deepEqual([20, 22, 32, 34].map((at) => file.readUInt16LE(at)), [1, 1, 2, 16]);
  assert.deepEqual([44, 46, 48, 50].map((at) => file.readInt16LE(at)), [1, 2, 3, -4]);
});
test('the question names its tool in the prompt, because the server refuses tools for a template it has only in the processor', () => {
  const question = requestQuestion(clicking, 'model', [], 16_000);
  assert.ok(!('tools' in question) && !('tool_choice' in question));
  const { function: tool } = JSON.parse(/<tools>\n(\{"type".*\})\n<\/tools>/.exec(question.messages[0].content)[1]);
  assert.equal(tool.name, 'request'); assert.deepEqual(tool.parameters.required, ['kind']);
  assert.deepEqual(tool.parameters.properties.kind.enum, ['stop', 'number', 'a_few', 'no_end', 'unclear']);
});
test('the question about Send allows only its two answers, and the page reads both', () => {
  const { messages, structured_outputs: { regex } } = requestQuestion(sending, 'model', [], 16_000);
  const { function: tool } = JSON.parse(/<tools>\n(\{"type".*\})\n<\/tools>/.exec(messages[0].content)[1]);
  assert.deepEqual(tool.parameters.properties.kind.enum, ['send', 'not_send']);
  for (const kind of ['send', 'not_send']) {
    const written = `<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`;
    assert.match(written, new RegExp(`^${regex}$`)); assert.deepEqual(parseRequest(sending, written), { kind });
  }
  assert.doesNotMatch(reply('request', { kind: 'stop' }), new RegExp(`^${regex}$`));
  assert.ok(!('structured_outputs' in requestQuestion(clicking, 'model', [], 16_000)));
});
