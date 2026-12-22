// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { Agent, errorOf, parsePoint } from '../../apps/vlive/web/agent.mjs';
import { HEIGHT, HOLD_MS, Screen, WIDTH } from '../../apps/vlive/web/screen.mjs';

let screen, agent, sent, notes, ended, calls, restarts;

beforeEach(() => {
  mock.timers.reset();
  mock.timers.enable({ apis: ['setTimeout'] });
  [sent, notes, ended, calls, restarts] = [[], [], [], 0, 0];
  screen = new Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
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

const created = () => agent.handle({ type: 'response.created' });
const done = () => agent.handle({ type: 'response.done', response: { status: 'completed' } });

function call(square, id = `call_${++calls}`) {
  const point = { x: (square.x * 1000) / WIDTH, y: (square.y * 1000) / HEIGHT };
  const item = { type: 'function_call', name: 'click', call_id: id, arguments: JSON.stringify(point) };
  agent.handle({ type: 'response.output_item.done', item });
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

const wait = () =>
  agent.handle({ type: 'response.output_item.done', item: { type: 'function_call', name: 'wait', call_id: `wait_${++calls}`, arguments: '{}' } });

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
