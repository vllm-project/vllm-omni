// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { errorOf } from '../../apps/vlive/web/lib/protocol.mjs';
import { Agent } from '../../apps/vlive/web/runtime/live_loop.mjs';
import { leadsOf, parseRequest, requestQuestion } from '../../apps/vlive/web/models/index.mjs';
import { HEIGHT, WIDTH } from '../../apps/vlive/web/lib/canvas.mjs';
import { HOLD_MS, Screen, squares } from '../../apps/vlive/web/tasks/squares/screen.mjs';
import { parseCoordinate } from '../../apps/vlive/web/runtime/steps.mjs';
import { meaning, secondQuestion, secondWish, sortedWish } from '../../apps/vlive/web/tasks/squares/which_square.mjs';
import { correctedWish } from '../../apps/vlive/web/tasks/squares/words.mjs';
import {
  belonging,
  changing,
  clicking,
  entering,
  finishing,
  pointing,
  reallyStopping,
  recalling,
  recallingAgain,
  sending,
  stopping,
} from '../../apps/vlive/web/models/index.mjs';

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
  const point = { coordinate: [(square.x * 1000) / WIDTH, (square.y * 1000) / HEIGHT] };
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
  assert.ok(outputs()[0].startsWith('No square is at this point'));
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
  assert.ok(ended[2].includes('server-vad extra'));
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
  assert.deepEqual(parseCoordinate('{"coordinate": [500, 1000]}'), { x: WIDTH / 2, y: HEIGHT });
  for (const bad of [
    '',
    '{',
    'null',
    '{}',
    '{"x": 5, "y": 5}',
    '{"coordinate": 5}',
    '{"coordinate": "55"}',
    '{"coordinate": ["5", 5]}',
    '{"coordinate": [5, null]}',
    '{"coordinate": [5]}',
    '{"coordinate": [5, 1001]}',
    '{"coordinate": [-1, 5]}',
    '{"coordinate": [5, 6, 7]}',
  ]) {
    assert.equal(parseCoordinate(bad), null, bad);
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
  assert.ok(outputs()[0].endsWith('clicked 1 square: 1 blue.')); assert.equal(outputs()[1], 'You clicked the red square. Since the user last spoke you have clicked 2 squares: 1 blue, 1 red.');
  assert.ok(outputs()[2].startsWith('No square is at this point'));
  mock.timers.tick(1000); admit(); speak(); created(); call(screen.squares.red); done(); assert.ok(outputs()[3].endsWith('clicked 1 square: 1 red.'));
});

test('the count goes on in a new conversation, until the user speaks again', () => {
  const clickRed = () => { created(); call(screen.squares.red); done(); mock.timers.tick(HOLD_MS); admit(); return outputs().at(-1).split('clicked ')[2]; };
  speak(5000); assert.equal(clickRed(), '1 square: 1 red.'); miss(); miss(); assert.equal(restarts, 1);
  agent.restarted(() => 640); admit(); speak(0); assert.equal(clickRed(), '2 squares: 2 red.');
  speak(640); assert.equal(clickRed(), '1 square: 1 red.');
});

test('of two clicks in one answer only the first is applied and counted', () => {
  speak(); created(); call(screen.squares.blue); call(screen.squares.blue); done(); mock.timers.tick(HOLD_MS); admit();
  created(); call(screen.squares.blue); assert.deepEqual(clicks(), ['hit', 'stale', 'hit']); assert.ok(outputs().at(-1).endsWith('clicked 2 squares: 2 blue.'));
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
  assert.ok(messages()[0][1].text.endsWith('you have clicked 3 squares for it: 3 blue. That request still stands, so go on with it.'));
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: -1 }); agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  clickRight(1); assert.equal(clicks().at(-1), 'hit'); assert.ok(outputs().at(-1).endsWith('clicked 4 squares: 4 blue.'));
  clickRight(1); waits(); assert.equal(restarts, 2);
});

test('a new conversation that waits before its first right click stays paused', () => {
  speak(); understood('no_end'); clickRight(3); waits(); heardAgain(); waits();
  assert.equal(restarts, 1); assert.ok(paused());
});
for (const [name, kind, times] of [['stop', 'stop'], ['unclear', 'unclear'], ['a number not reached yet', 'number', 5], ['no answer', null]]) {
  test(`a wait is final when the kind of request is ${name}`, () => {
    speak(); clickRight(3); if (kind) understood(kind, times); waits();
    assert.equal(restarts, 0); assert.ok(paused()); assert.equal(requests(), 3);
  });
}
test('a stop is never undone, whatever the kind of request before or after it', () => {
  for (const kind of ['stop', 'unclear', null]) {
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
  assert.deepEqual(clicks(), ['finished']); assert.ok(outputs()[0].includes('request of the user is finished'));
  assert.ok(paused()); assert.equal(requests(), 0);
});

test('the page stops at the number of clicks the user asked for', () => {
  speak(); understood('number', 3); clickRight(3);
  assert.ok(paused()); assert.equal(requests(), 2); assert.deepEqual(clicks(), ['hit', 'hit', 'hit']);
  speak(); clickRight(1); assert.equal(clicks().at(-1), 'hit');
});

const clicksUntilThePause = () => {
  const before = clicks().length;
  for (let n = 0; n < 8 && !paused(); n += 1) clickRight(1);
  return clicks().length - before;
};
for (const [name, first, expected] of [['nothing', null, 5], ['a number', ['number', 3], 5], ['a stop', ['stop'], 5], ['clicks without an end', ['no_end'], 8]]) {
  test(`an unclear request after ${name} ${expected === 8 ? 'has no end' : 'ends after five clicks'}`, () => {
    if (first) { speak(); understood(...first); }
    for (let n = 0; n < 2; n += 1) { speak(); understood('unclear'); assert.equal(clicksUntilThePause(), expected); }
  });
}
test('a question that failed sets no end', () => {
  speak(); agent.understood({ kind: 'unclear', error: 'the server answered 403' }); assert.equal(clicksUntilThePause(), 8);
});
test('a third miss that repeats the second one starts a new conversation instead of a pause', () => {
  speak(); understood('no_end'); clickRight(2); miss([10, 10]); miss(); miss();
  assert.equal(restarts, 1); assert.ok(!paused());
  heardAgain(); miss([10, 10]); miss(); miss(); assert.equal(restarts, 1); assert.ok(paused());
});
test('the page remembers the number and the square of the last request, as far as it has them', () => {
  const next = () => { speak(); return agent.last; };
  assert.equal(next(), null);
  understood('number', 3); clickRight(3); assert.deepEqual(next(), { times: 3, colour: 'blue' });
  understood('unclear'); waits(); assert.deepEqual(next(), { times: 3, colour: 'blue' });
  understood('no_end'); clickRight(1); assert.deepEqual(next(), { times: null, colour: 'blue' });
  understood('stop'); assert.deepEqual(next(), { times: null, colour: 'blue' });
  understood('number', 2); clickAll(['red', 'green']); assert.deepEqual(next(), { times: null, colour: null });
  understood('number', 1); clickRight(1); assert.deepEqual(next(), { times: 1, colour: 'blue' });
  understood('number', 1); waits(); assert.deepEqual(next(), { times: null, colour: null });
});
test('a request sent again by the page is not the last request', () => {
  speak(5000); understood('number', 5); clickRight(1); miss(); miss(); heardAgain(); speak(0);
  assert.equal(agent.last, null);
});
test('a page that is unsure stops at the same number, asks, and never asks the model for more', () => {
  const unsure = { times: 3, colour: 'blue' };
  const asks = () => notes.filter((row) => row.kind === 'waiting').at(-1).unsure;
  speak(); agent.understood({ kind: 'number', times: 3, unsure }); clickRight(3);
  assert.ok(paused()); assert.deepEqual(asks(), unsure);
  speak(); waits(); agent.understood({ kind: 'number', times: 3, unsure }); assert.equal(restarts, 0);
  assert.ok(paused()); assert.equal(asks(), undefined);
});
test('a page that does not know which square stops, asks, and remembers the last request', () => {
  const asks = () => notes.filter((row) => row.kind === 'waiting').at(-1).which, which = { kind: 'stop', which: true };
  const threeOnBlue = () => { speak(); understood('number', 3); clickRight(3); speak(); };
  threeOnBlue(); clickRight(1); created(); agent.understood(which); call(screen.squares.red); done();
  assert.equal(clicks().at(-1), 'finished'); assert.ok(paused()); assert.equal(asks(), true);
  speak(); assert.deepEqual(agent.last, { times: 3, colour: 'blue' });
  threeOnBlue(); waits(); assert.equal(asks(), undefined);
  agent.understood(which); mock.timers.tick(0); assert.ok(paused()); assert.equal(asks(), true);
  speak(); waits(); assert.equal(asks(), undefined); assert.equal(restarts, 0);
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
test('a wait at a new request for clicks gets the same words once more in a new conversation', () => {
  for (const [kind, times] of [['no_end'], ['number', 2]]) {
    const before = restarts;
    speak(); understood(kind, times); waits();
    assert.equal(restarts, before + 1); assert.equal(notes.at(-1).after, 'passed_over');
    sent.length = 0; heardAgain(); assert.deepEqual(messages()[0].map((part) => part.type), ['input_image']);
    waits(); assert.equal(restarts, before + 1); assert.ok(paused());
  }
});
test('three misses at a new request for clicks get the same words once more, then the page waits', () => {
  speak(); understood('no_end'); miss(); miss(); assert.equal(restarts, 0); miss();
  assert.equal(restarts, 1); assert.equal(notes.at(-1).after, 'passed_over');
  heardAgain(); miss(); miss(); assert.notEqual(notes.at(-1).kind, 'waiting'); miss(); assert.equal(restarts, 1); assert.ok(paused());
});
test('three misses open no new conversation after a click, a stop or an unclear request', () => {
  speak(); understood('no_end'); clickRight(1); miss(); miss([0, 5]); miss([0, 9]); assert.equal(restarts, 0); assert.ok(paused());
  for (const kind of ['stop', 'unclear']) { speak(); miss(); miss(); miss(); understood(kind); assert.equal(restarts, 0); assert.ok(paused()); }
});
test('the same happens when the page learns only after the wait that clicks were wanted', () => {
  speak(); waits(); assert.equal(restarts, 0); understood('number', 2); assert.equal(restarts, 1);
});
test('a request known only while the user speaks again, or after Stop, isn\'t asked again', () => {
  speak(); waits(); agent.handle({ type: 'input_audio_buffer.speech_started' }); understood('no_end'); assert.equal(restarts, 0);
  agent.handle({ type: 'input_audio_buffer.speech_stopped' }); waits(); agent.stop(); understood('no_end'); assert.equal(restarts, 0);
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
  const written = (args) => `<tool_call>\n{"name": "request", "arguments": ${args}}\n</tool_call>`;
  const kinds = {
    click_request: { kind: 'click' },
    keep_clicking_request: { kind: 'no_end' },
    continue_request: { kind: 'no_end', goesOn: true },
    stop_request: { kind: 'stop' },
    words_to_someone_else: { kind: 'remark' },
  };
  for (const [kind, means] of Object.entries(kinds)) assert.deepEqual(parseRequest(clicking, written(`{"kind": "${kind}"}`)), means);
  assert.deepEqual(parseRequest(clicking, written('{"kind": "number_of_clicks_request", "times": 120}')), { kind: 'number', times: 120 });
  for (const bad of [undefined, null, '', 'stop_request', '<tool_call>{</tool_call>', '<tool_call>{}</tool_call>', written('null'), written('{"kind": "stop"}'), written('{"kind": "number_of_clicks_request"}'), written('{"kind": "number_of_clicks_request", "times": 0}'), written('{"kind": "stop_request", "times": 3}'), `So: ${written('{"kind": "stop_request"}')}`, written('{"kind": "stop_request"}').repeat(2)]) {
    assert.deepEqual(parseRequest(clicking, bad), { kind: 'unclear' }, String(bad));
  }
  assert.equal(requestQuestion(clicking, 'model', [], 16_000).max_tokens, 64);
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

function parsePromptTool(content) {
  const open = content.indexOf('<tools>\n');
  const close = content.indexOf('\n</tools>', open + 8);
  assert.ok(open >= 0 && close > open, 'prompt includes <tools> block');
  return JSON.parse(content.slice(open + 8, close));
}

test('the question names its tool in the prompt, because the server refuses tools for a template it has only in the processor', () => {
  const question = requestQuestion(clicking, 'model', [], 16_000);
  assert.ok(!('tools' in question) && !('tool_choice' in question));
  const { function: tool } = parsePromptTool(question.messages[0].content);
  assert.equal(tool.name, 'request'); assert.deepEqual(tool.parameters.required, ['kind']);
  assert.deepEqual(tool.parameters.properties.kind.enum, ['click_request', 'number_of_clicks_request', 'keep_clicking_request', 'continue_request', 'stop_request', 'words_to_someone_else']);
});

test('a short stop is asked about once more, and the model writes down what it heard first', () => {
  const question = requestQuestion(reallyStopping, 'model', [], 16_000);
  const { function: tool } = parsePromptTool(question.messages[0].content);
  assert.deepEqual(Object.keys(tool.parameters.properties), ['heard', 'kind']);
  assert.deepEqual(tool.parameters.required, ['heard', 'kind']);
  assert.deepEqual(question.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['heard', 'kind'],
      properties: {
        heard: { type: 'string', maxLength: 200 },
        kind: { type: 'string', enum: ['stop', 'go_on', 'unclear'] },
      },
    },
  });
  const written = '<tool_call>\n{"name": "request", "arguments": {"heard": "Pasta, 面", "kind": "unclear"}}\n</tool_call>';
  assert.deepEqual(parseRequest(reallyStopping, written), { kind: 'unclear', heard: 'Pasta, 面' });
  assert.deepEqual(parseRequest(reallyStopping, '{"heard": "Pasta, 面", "kind": "unclear"}'), { kind: 'unclear', heard: 'Pasta, 面' });
  assert.deepEqual(parseRequest(reallyStopping, written.replace('Pasta', 'Pa"sta')), { kind: 'unclear' });
  assert.deepEqual(parseRequest(reallyStopping, written.replace('Pasta', 'Pa\\sta')), { kind: 'unclear' });
  assert.deepEqual(parseRequest(reallyStopping, '{"heard": "Pasta", "kind": "other"}'), { kind: 'unclear' });
  assert.deepEqual(parseRequest(reallyStopping, 'Pasta'), { kind: 'unclear' });
});

test('after a stop the model writes down what it heard and at most one change', () => {
  const question = requestQuestion(changing, 'model', [], 16_000);
  const { function: tool } = parsePromptTool(question.messages[0].content);
  assert.equal(tool.name, 'change');
  assert.deepEqual(tool.parameters.properties.field.enum, ['Name', 'City', 'Size', 'nothing']);
  assert.deepEqual(question.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['heard', 'field'],
      properties: {
        heard: { type: 'string', maxLength: 200 },
        field: { type: 'string', enum: ['Name', 'City', 'Size', 'nothing'] },
        value: { type: 'string', maxLength: 60 },
      },
    },
  });
  const written = (rest) => `<tool_call>\n{"name": "change", "arguments": {"heard": "Пиши Тверь", ${rest}}}\n</tool_call>`;
  const heard = 'Пиши Тверь';
  for (const [rest, expected] of [
    ['"field": "nothing"', { heard }],
    ['"field": "City", "value": "nothing"', { heard }],
    ['"field": "City", "value": "Тверь"', { heard, field: 'City', value: 'Тверь' }],
    ['"field": "Size", "value": "Large"', { heard, field: 'Size', value: 'Large' }],
  ]) {
    assert.deepEqual(changing.read(written(rest)), expected);
    assert.deepEqual(changing.read(`{"heard": "Пиши Тверь", ${rest}}`), expected);
  }
  const example = "No, wait, it's Karl with a K.";
  assert.ok(question.messages[0].content.includes(`"${example}" is Name: Karl`));
  assert.deepEqual(changing.read(written('"field": "Name", "value": "Karl"').replace(heard, example)), { heard: example });
  assert.deepEqual(changing.read(written('"field": "City"')), { heard });
  assert.deepEqual(changing.read(written('"field": "nothing", "value": "Paris"')), { heard });
  for (const bad of [undefined, '', 'nothing', '<tool_call>{</tool_call>', '<tool_call>{"name": "change", "arguments": null}</tool_call>', reply('request', { kind: 'stop' })]) {
    assert.deepEqual(changing.read(bad), { heard: undefined }, String(bad));
  }
});

test('about a name or city beside a size the model writes down the words, what it is, and whether the form needs it', () => {
  const question = requestQuestion(entering, 'model', [], 16_000);
  const { function: tool } = parsePromptTool(question.messages[0].content);
  assert.deepEqual([tool.name, tool.parameters.properties.kind.enum], ['entry', ['new_entry', 'only_mentioned']]);
  assert.deepEqual(question.messages.at(-1), { role: 'assistant', content: 'The speaker says "' });
  assert.deepEqual(question.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['value', 'kind'],
      properties: {
        said: { type: 'string', maxLength: 300 },
        value: { type: 'string', minLength: 1, maxLength: 60 },
        explanation: { type: 'string', maxLength: 160 },
        kind: { type: 'string', enum: ['new_entry', 'only_mentioned'] },
      },
    },
  });
  const written = (words, kind) => `${words}\n<tool_call>\n{"name": "entry", "arguments": {"kind": "${kind}"}}\n</tool_call>`;
  const tver = written('Большую, в Тверь." "Тверь" is the place the shirt should be sent to.', 'new_entry');
  assert.deepEqual(entering.read(tver), { kind: 'new_entry', value: 'Тверь' });
  assert.deepEqual(entering.read('{"value": "Тверь", "kind": "new_entry"}'), { kind: 'new_entry', value: 'Тверь' });
  assert.deepEqual(entering.read(written('Large. Hi, Ben." "Ben" is a friend.', 'only_mentioned')), { kind: 'only_mentioned', value: 'Ben' });
  for (const bad of [undefined, '', written('Large, for Ben.', 'new_entry'), written('Large." "Ben" is a friend.', 'unclear'), '{"kind": "new_entry"}', '{"value": "", "kind": "new_entry"}']) {
    assert.throws(() => entering.read(bad), (err) => err.message.includes('another form'));
  }
});

test('what the page asked in between stands as its own turn between the words of the user', () => {
  const chunk = (value) => new Int16Array(4).fill(value).buffer;
  const { messages } = requestQuestion(recalling, 'model', [chunk(1), chunk(2), 'Is Austin the name or the city?', chunk(3)], 16_000);
  const heard = ({ content }) => [...new Set(new Int16Array(Uint8Array.from(atob(content[0].input_audio.data), (one) => one.charCodeAt(0)).buffer, 44))];
  assert.deepEqual(messages.map(({ role }) => role), ['system', 'user', 'assistant', 'user']);
  assert.deepEqual([heard(messages[1]), messages[2].content, heard(messages[3])], [[1, 2], 'Is Austin the name or the city?', [3]]);
});

test('a task whose steps end by themselves is asked only about a stop, not about a number', () => {
  const question = requestQuestion(stopping, 'model', [], 16_000);
  const { function: tool } = parsePromptTool(question.messages[0].content);
  assert.deepEqual(Object.keys(tool.parameters.properties), ['kind']);
  const kinds = { stop_request: 'stop', stop_after_a_step_request: 'go_on', change_or_continuation_request: 'go_on', words_to_someone_else: 'unclear' };
  assert.deepEqual(tool.parameters.properties.kind.enum, Object.keys(kinds));
  assert.deepEqual(question.messages.at(-1), { role: 'assistant', content: 'The speaker is talking to' });
  assert.deepEqual(question.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['whom', 'wants', 'kind'],
      properties: {
        whom: { type: 'string' },
        wants: { type: 'string' },
        kind: { type: 'string', enum: Object.keys(kinds) },
        empties: { type: 'array', items: { type: 'string', enum: ['Name', 'City', 'Size'] } },
        sizes: { type: 'integer', enum: [-1, 0, 1] },
        continues: { type: 'boolean' },
        holdsOnlySend: { type: 'boolean' },
      },
    },
  });
  const written = (kind, says = ' their son, Leo. The speaker wants him to wait.') => `${says}\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`;
  for (const [kind, means] of Object.entries(kinds)) {
    assert.deepEqual(parseRequest(stopping, written(kind)), { kind: means, says: 'The speaker is talking to their son, Leo. The speaker wants him to wait.' });
    assert.deepEqual(parseRequest(stopping, JSON.stringify({ whom: 'their son, Leo.', wants: 'The speaker wants him to wait.', kind })), {
      kind: means,
      says: 'The speaker is talking to their son, Leo. The speaker wants him to wait.',
    });
  }
  for (const other of [written('number'), written('stop_request', ''), '{"kind": "number"}', 'stop', undefined]) {
    assert.throws(() => parseRequest(stopping, other), (err) => err.message.includes('another form'));
  }
});

test('which boxes to empty is read from what the speaker wants, but not next to a "not" or a stop', () => {
  const read = (wants, kind = 'change_or_continuation_request') => {
    return stopping.read(` the person filling out the form. The speaker wants ${wants}\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`);
  };
  for (const [wants, boxes] of [
    ['the city field to be cleared again.', ['City']],
    ['the name to be removed from the form and the size left blank.', ['Name', 'Size']],
    ['them to erase everything and start over.', ['Name', 'City', 'Size']],
    ['the form to be cleared.', ['Name', 'City', 'Size']],
    ['the date to be removed from the form.', undefined],
    ['the city to stay and not be removed.', undefined],
    ['to make it clear that the city is Paris.', undefined],
    ['to clear all the fields themselves later.', undefined],
    ['the name on the form to be Ada.', undefined],
    ['the city field to be removed because they do not yet know where to be delivered.', ['City']],
    ['them to stop working on the city and clear the current entry.', ['City']],
    ['to skip the medium size and will provide the correct size later.', ['Size']],
    ['the size to stay because everything else was cleared.', undefined],
    ['them to stop clearing the city.', undefined],
    ['the form to be cleared and replaced with "Annecy" because their father said so.', undefined],
    ['all fields except the name to be cleared.', ['City', 'Size']],
    ['them to delete everything but the size.', ['Name', 'City']],
    ['the form to be sent even if some fields are empty.', undefined],
    ['the city to be cleared and the name to be Ada.', ['City']],
    ['them to change the name to Ada and remove the size.', ['Size']],
    ['them to remove the size to decide on it later.', ['Size']],
    ['the city field to be left completely blank.', ['City']],
    ['the city field to be blanked out.', ['City']],
    ['the form to be changed by unselecting the size.', ['Size']],
    ['the person to unselect the "all three" option.', ['Size']],
    ['the person to unselect the selected option.', ['Size']],
    ['them to deselect Medium and select Large.', undefined],
    ['to clear up that the city is Paris.', undefined],
    ['to skip ahead to the city.', undefined],
    ['them to skip the city for now.', ['City']],
    ['the form to be sent and the note to be removed.', undefined],
  ]) {
    assert.deepEqual(read(wants).empties, boxes, wants);
  }
  const { kind, empties } = read('the size field to be left empty for now.', 'stop_request');
  assert.deepEqual([kind, empties], ['go_on', ['Size']]);
  assert.equal(read('them to stop and not delete the name.', 'stop_request').kind, 'stop');
  assert.equal(read('him to leave the city field empty.', 'words_to_someone_else').kind, 'unclear');
});

test('the page reads from the answer that the assistant should go on', () => {
  const read = (wants, kind = 'change_or_continuation_request') => {
    return stopping.read(` the person filling out the form. The speaker wants ${wants}\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`).continues;
  };
  for (const wants of ['them to continue with the task.', 'to continue with the process after confirming that the sauce has been saved.', 'them to resume from where they left off.', 'them to complete the task.', 'the person to go ahead without waiting.',
    'them to quickly complete the order for a large shirt.', 'to finish the onions and then have the person finish filling in the form.', 'them to finish.']) {
    assert.equal(read(wants), true, wants);
  }
  for (const wants of ['them not to continue.', 'the size to be large because they want to finish.', 'to know which city has been written on the form.',
    'to know if the form is complete.', 'to confirm that the form is complete.', 'to go on holiday.', 'to finish their dinner.', 'to know whether they can continue.']) {
    assert.equal(read(wants), undefined, wants);
  }
  assert.equal(read('him to continue.', 'words_to_someone_else'), undefined);
});

test('"don\'t send it yet" holds back only the Send, a stop next to it holds back everything', () => {
  const kindOf = (wants) => {
    return stopping.read(` the person filling out the form. The speaker wants ${wants}\n<tool_call>\n{"name": "request", "arguments": {"kind": "stop_request"}}\n</tool_call>`).kind;
  };
  for (const [wants, kind] of [
    ['them to stop sending the form because there is still a size to be added.', 'go_on'],
    ['them to wait and not send anything yet because they still need to provide a size.', 'go_on'],
    ['them to wait before sending the form and check with their wife first.', 'go_on'],
    ['to delay sending the form until they have confirmed something.', 'go_on'],
    ['the person not to send it yet.', 'go_on'],
    ['the form not to be sent yet.', 'go_on'],
    ['them to stop and not send the form.', 'stop'],
    ['them to stop what they are doing and not send anything.', 'stop'],
    ['them to wait before sending the form and leave it as it is.', 'stop'],
    ['them to wait and not send or change anything.', 'stop'],
    ['them to wait and not make any changes yet.', 'stop'],
    ['them to stop working on the form because they want to send it themselves.', 'stop'],
    ['to find their card before sending the form.', 'stop'],
    ['to send the form themselves.', 'stop'],
    ['them to stop and not to send it.', 'stop'],
    ['the person not to send the form but to wait.', 'stop'],
    ['them to wait and not send the form and not make any changes.', 'stop'],
    ['them not to submit the order and cancel it.', 'stop'],
    ['them to wait and not send the form until their sister has filled in the rest.', 'stop'],
    ['them to stop sending anything and first clarify something.', 'go_on'],
  ]) {
    assert.equal(kindOf(wants), kind, wants);
  }
});

test('a size up or down is read from what the speaker wants, but not next to a size with a name', () => {
  const read = (wants, kind = 'change_or_continuation_request') => {
    return stopping.read(` the person filling out the form. The speaker wants ${wants}\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`).sizes;
  };
  for (const [wants, sizes] of [
    ['the size to be increased to the next available option.', 1],
    ['the person to select a larger size because the items shrink when washed.', 1],
    ['a bigger one.', 1],
    ['the size to be reduced by one.', -1],
    ['a smaller T-shirt.', -1],
    ['the size to be changed to large because their brother is bigger.', undefined],
    ['a bigger size, large instead of medium.', undefined],
    ['the size to be changed because their brother is bigger.', undefined],
    ['to know if a larger size is available.', undefined],
    ['them not to choose a larger size.', undefined],
    ['the size to be two sizes larger.', undefined],
    ['the text on the page to be larger.', undefined],
    ['the person to go up one size.', 1],
    ['them to move down a size.', -1],
    ['the next largest size.', 1],
    ['the size to be increased to the largest available option.', undefined],
    ['the size to be reduced to the smallest one.', undefined],
    ['the size to be increased as far as possible.', undefined],
  ]) {
    assert.equal(read(wants), sizes, wants);
  }
  assert.equal(read('their son to wear a bigger shirt.', 'words_to_someone_else'), undefined);
});

test('what somebody else is to empty, make bigger or continue is nothing for the form', () => {
  const read = (whom, wants) =>
    stopping.read(` ${whom}. The speaker wants ${wants}\n<tool_call>\n{"name": "request", "arguments": {"kind": "change_or_continuation_request"}}\n</tool_call>`);
  for (const [whom, wants, what] of [
    ['a cleaning robot or device', 'the robot to empty the dustbin and then move to a new location.', 'empties'],
    ['someone who is listening to the story', 'to continue telling the story about the bear.', 'continues'],
    ['a tailor', 'the shirt to be one size larger.', 'sizes'],
  ]) {
    assert.equal(read(whom, wants)[what], undefined, whom);
    assert.ok(read('the person filling out the form', wants)[what], wants);
    assert.deepEqual([whom, 'the person filling out the form'].map((to) => stopping.isToOther(read(to, wants).says)), [true, false]);
  }
});

test('how sure the model is comes from the first word that the form leaves open', () => {
  const place = (tokens) => ({ top_logprobs: Object.entries(tokens).map(([token, logprob]) => ({ token, logprob })) });
  const before = [place({ '<tool_call>': 0, '<': -21 }), place({ name: 0, n: -14, na: -16, stop: -9999 })];
  const leads = (...tokens) => leadsOf(belonging, { content: [...before, ...tokens.map(place)] });
  assert.deepEqual(leads({ not: -0.25, stop: -2, for: -5.25, f: -9 }, { _for: 0, _f: -9 }), { for_the_form: -5, stop: -1.75, not_for_the_form: 1.75 });
  assert.deepEqual(leads({ stop: 0, for: -7, no: -9999 }), { for_the_form: -7, stop: 7, not_for_the_form: -Infinity });
  assert.deepEqual([leads(), leadsOf(belonging, null)], [{}, {}]);
  assert.equal(requestQuestion(belonging, 'model', [], 16_000).logprobs, true);
  assert.equal(requestQuestion(stopping, 'model', [], 16_000).logprobs, undefined);
});

for (const [name, question, kinds] of [
  ['about Send', sending, ['send', 'not_send']],
  ['whether the user is finished', finishing, ['send', 'finished', 'not_send']],
]) {
  test(`the question ${name} allows only its ${kinds.length} answers, and the page reads them all`, () => {
    const body = requestQuestion(question, 'model', [], 16_000);
    const { function: tool } = parsePromptTool(body.messages[0].content);
    assert.deepEqual(tool.parameters.properties.kind.enum, kinds);
    assert.deepEqual(body.structured_outputs, {
      json: {
        type: 'object',
        additionalProperties: false,
        required: ['kind'],
        properties: { kind: { type: 'string', enum: kinds } },
      },
    });
    for (const kind of kinds) {
      const written = `<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`;
      assert.deepEqual(parseRequest(question, written), { kind });
      assert.deepEqual(parseRequest(question, JSON.stringify({ kind })), { kind });
    }
    assert.equal(body.structured_outputs.json.properties.kind.enum.includes('stop'), false);
    assert.deepEqual(parseRequest(question, reply('request', { kind: 'stop' })), { kind: 'unclear' });
    assert.deepEqual(parseRequest(question, '{"kind": "stop"}'), { kind: 'unclear' });
  });
}

const meansSquare = (colour) => `Not applied: the user means the ${colour} square.`;

// The user speaks, and the page starts to work out which square the words mean.
function speakAndDecide() {
  speak();
  agent.deciding();
  created();
  sent.length = 0;
}

test('a click waits until the page knows which square the words mean', () => {
  speakAndDecide();
  call(screen.squares.blue);
  done();
  mock.timers.tick(5000);
  assert.deepEqual(clicks(), []);
  assert.deepEqual(sent, []);
  agent.means('blue');
  assert.deepEqual(clicks(), ['hit']);
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
});

function speakAndWait(ms) {
  speak();
  agent.waitFor(ms);
  created();
  sent.length = 0;
}

test('a click waits as long as the user is given time', () => {
  speakAndWait(2000);
  call(screen.squares.blue);
  done();
  mock.timers.tick(1999);
  assert.deepEqual(clicks(), []);
  mock.timers.tick(1);
  assert.deepEqual(clicks(), ['hit']);
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
});

test('the time can become shorter or longer while the click waits', () => {
  speakAndWait(500);
  call(screen.squares.blue);
  mock.timers.tick(400);
  agent.waitFor(1600);
  mock.timers.tick(1599);
  assert.deepEqual(clicks(), []);
  agent.waitFor(0);
  assert.deepEqual(clicks(), ['hit']);
});

test('a click that waits is dropped when the user goes on or presses Stop', () => {
  speakAndWait(2000);
  call(screen.squares.blue);
  agent.handle({ type: 'input_audio_buffer.speech_started' });
  assert.deepEqual(clicks(), ['speaking']);
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  agent.waitFor(2000);
  created();
  call(screen.squares.red);
  agent.stop();
  assert.deepEqual(clicks(), ['speaking', 'after_stop']);
});

test('after the first click it is too late to give the user time, until the next sentence', () => {
  speakAndWait(500);
  call(screen.squares.blue);
  mock.timers.tick(500);
  assert.deepEqual(clicks(), ['hit']);
  assert.equal(agent.waitFor(1300), false);
  agent.handle({ type: 'input_audio_buffer.speech_started' });
  agent.handle({ type: 'input_audio_buffer.speech_stopped' });
  assert.equal(agent.waitFor(500), true);
});

test('the time still counts in a new conversation that hears the same words', () => {
  speakAndWait(500);
  waits();
  mock.timers.tick(500);
  understood('no_end');
  assert.equal(restarts, 1);
  agent.waitFor(1500);
  agent.restarted(() => 640);
  admit();
  speak(0);
  created();
  call(screen.squares.blue);
  mock.timers.tick(1499);
  assert.deepEqual(clicks(), []);
  mock.timers.tick(1);
  assert.deepEqual(clicks(), ['hit']);
});

test('a click waits for both, the time and the square that the words mean', () => {
  speakAndWait(1000);
  agent.deciding();
  call(screen.squares.blue);
  agent.means('blue');
  assert.deepEqual(clicks(), []);
  mock.timers.tick(1000);
  assert.deepEqual(clicks(), ['hit']);
});

test('an answer that is still open when the page knows the square goes on as always', () => {
  speakAndDecide();
  call(screen.squares.blue);
  agent.means('blue');
  assert.deepEqual(clicks(), ['hit']);
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(kinds(), ['function_call_output']);
  done();
  mock.timers.tick(0);
  assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
});

for (const [name, at] of [['another square', () => screen.squares.red], ['white', () => ({ x: 0, y: 0 })]]) {
  test(`a click on ${name} is refused when the words mean the blue square, and the model is asked again`, () => {
    speakAndDecide();
    const before = screen.layout;
    call(at());
    done();
    agent.means('blue');
    mock.timers.tick(0);
    assert.equal(screen.layout, before, 'nothing was clicked');
    assert.deepEqual(outputs(), [meansSquare('blue')]);
    assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
    admit();
    created();
    call(screen.squares.blue);
    done();
    assert.equal(clicks().at(-1), 'hit');
  });
}

test('the meant square counts for the whole request, and not for the next one', () => {
  speakAndDecide();
  agent.means('blue');
  for (const [colour, outcome] of [['blue', 'hit'], ['red', 'another'], ['blue', 'hit']]) {
    call(screen.squares[colour]);
    done();
    assert.equal(clicks().at(-1), outcome);
    mock.timers.tick(HOLD_MS);
    admit();
    created();
  }
  done();
  speak(20_000);
  created();
  call(screen.squares.red);
  assert.equal(clicks().at(-1), 'hit');
});

for (const first of ['the square', 'the number']) {
  test(`a click on another square from before the page knew does not count, when the page learns ${first} first`, () => {
    speak();
    created();
    call(screen.squares.red);
    done();
    if (first === 'the square') agent.means('blue');
    understood('number', 1);
    mock.timers.tick(HOLD_MS);
    const before = requests();
    if (first === 'the number') agent.means('blue');
    mock.timers.tick(0);
    assert.equal(requests(), first === 'the number' ? before + 1 : before);
    admit();
    created();
    call(screen.squares.blue);
    done();
    assert.deepEqual(clicks(), ['hit', 'hit']);
    assert.ok(paused(), 'one click on the right square is enough');
    assert.deepEqual(clicks(), ['hit', 'hit']);
  });
}

for (const [name, colour, next] of [
  ['the right square is already clicked', 'red', () => {}],
  ['the user speaks again', 'blue', () => agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 9000 })],
]) {
  test(`a page that has stopped does not go on when it learns the square, but ${name}`, () => {
    speak();
    created();
    call(screen.squares.red);
    done();
    understood('number', 1);
    mock.timers.tick(HOLD_MS);
    next();
    const [asked, noted] = [requests(), notes.length];
    agent.means(colour);
    mock.timers.tick(0);
    assert.deepEqual([requests(), notes.length], [asked, noted]);
  });
}

test('a model that clicks another square before the page knows, and then waits, hears the words again', () => {
  speak();
  created();
  call(screen.squares.red);
  done();
  agent.means('blue');
  mock.timers.tick(HOLD_MS);
  admit();
  created();
  wait();
  done();
  assert.equal(restarts, 1);
});

for (const [kind, last] of [['number', { times: 1, colour: 'blue' }], ['no_end', { times: null, colour: 'blue' }]]) {
  test(`the last square is the one the words meant, not one clicked before the page knew, after a request of kind ${kind}`, () => {
    speak();
    created();
    call(screen.squares.red);
    done();
    understood(kind, kind === 'number' ? 1 : undefined);
    agent.means('blue');
    mock.timers.tick(HOLD_MS);
    admit();
    created();
    call(screen.squares.blue);
    done();
    speak(20_000);
    assert.deepEqual(agent.last, last);
  });
}

test('a click on another square alone does not make a last request', () => {
  speak();
  created();
  call(screen.squares.red);
  done();
  agent.means('blue');
  speak(20_000);
  assert.equal(agent.last, null);
});

test('words that mean no square in particular leave the choice to the model', () => {
  speakAndDecide();
  call(screen.squares.red);
  done();
  agent.means(null);
  assert.deepEqual(clicks(), ['hit']);
});

test('a model that repeats its last click, where another square is now, gets a new conversation', () => {
  speakAndDecide();
  agent.means('blue');
  const { x, y } = screen.squares.blue;
  call({ x, y });
  done();
  mock.timers.tick(HOLD_MS);
  screen.squares = { red: { x, y }, blue: { x: WIDTH - x, y } };
  admit();
  created();
  call({ x, y });
  done();
  assert.deepEqual(clicks(), ['hit', 'another']);
  assert.equal(restarts, 1);
});

test('after three clicks on other squares the page waits for the user', () => {
  speakAndDecide();
  agent.means('blue');
  for (let round = 0; round < 3; round += 1) {
    call(screen.squares.red);
    done();
    mock.timers.tick(0);
    admit();
    if (round < 2) created();
  }
  assert.deepEqual(clicks(), ['another', 'another', 'another']);
  assert.equal(restarts, 1, 'it starts over once');
});

for (const late of [false, true]) {
  test(`a model that only waits hears the words again, with the square they mean${late ? ', also when the page finds it later' : ''}`, () => {
    if (late) (speak(), created());
    else speakAndDecide();
    wait();
    done();
    assert.equal(restarts, 0);
    agent.means('blue');
    assert.equal(restarts, 1);
    sent.length = 0;
    agent.restarted(() => 640);
    assert.deepEqual(sent.map((event) => event.item.content.map((part) => part.text ?? part.type)), [['input_image', 'In what I say next I mean the blue square.']]);
    admit();
    speak(0);
    created();
    call(screen.squares.red);
    done();
    assert.equal(clicks().at(-1), 'another', 'the old words still mean blue');
    mock.timers.tick(0);
    admit();
    created();
    wait();
    done();
    assert.equal(restarts, 1, 'it starts over once for one request');
  });
}

test('a model that waits is left alone when the words mean no square', () => {
  speakAndDecide();
  wait();
  done();
  agent.means(null);
  assert.equal(restarts, 0);
  assert.equal(notes.at(-1).kind, 'waiting');
});

test('"stop" wins over a meant square', () => {
  speakAndDecide();
  call(screen.squares.blue);
  done();
  agent.understood({ kind: 'stop' });
  agent.means('blue');
  assert.deepEqual(clicks(), ['finished']);
  speakAndDecide();
  wait();
  done();
  agent.understood({ kind: 'stop' });
  agent.means('blue');
  assert.equal(restarts, 0);
});

test('new words drop a click that still waits', () => {
  speakAndDecide();
  call(screen.squares.blue);
  done();
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 9000 });
  assert.deepEqual(clicks(), ['speaking']);
  assert.deepEqual(outputs(), ['Not applied: the user is speaking.']);
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 10_000 });
  created();
  call(screen.squares.red);
  assert.deepEqual(clicks(), ['speaking', 'hit'], 'the new words are not decided on, so the click counts at once');
});

test('squares that move while a click waits make it too late', () => {
  speakAndDecide();
  call(screen.squares.blue);
  done();
  screen.click(screen.squares.red.x, screen.squares.red.y);
  mock.timers.tick(HOLD_MS);
  sent.length = 0;
  agent.means('blue');
  assert.deepEqual(clicks(), ['stale']);
  mock.timers.tick(0);
  assert.deepEqual(kinds(), ['function_call_output', 'message', 'response.create']);
});

test('an answer that never came is asked for again once the page knows the square', () => {
  speak();
  agent.deciding();
  mock.timers.tick(2000);
  assert.equal(requests(), 1);
  mock.timers.tick(4000);
  assert.equal(requests(), 1);
  agent.means('blue');
  mock.timers.tick(1000);
  assert.equal(requests(), 2);
});

test('an answer that comes late, while the page still works out the square, is not cut short', () => {
  speak();
  agent.deciding();
  mock.timers.tick(2000);
  mock.timers.tick(4000);
  created();
  agent.means('blue');
  mock.timers.tick(1000);
  assert.equal(requests(), 1);
});

test('after Stop a click that waited does nothing', () => {
  speakAndDecide();
  call(screen.squares.blue);
  done();
  agent.stop();
  mock.timers.tick(5000);
  assert.deepEqual(clicks(), ['after_stop']);
  assert.deepEqual(sent, []);
});

test('a page that is unsure asks about the colour that was clicked, not the one from the last request', () => {
  speak();
  agent.understood({ kind: 'number', times: 1, unsure: { times: 1, colour: 'red' } });
  created();
  call(screen.squares.blue);
  done();
  assert.deepEqual(notes.findLast((row) => row.kind === 'waiting').unsure, { times: 1, colour: 'blue' });
});

test('a page that is unsure asks about the colour of the last request after clicks on several squares', () => {
  speak();
  agent.understood({ kind: 'number', times: 2, unsure: { times: 2, colour: 'green' } });
  for (const colour of ['blue', 'red']) {
    created();
    call(screen.squares[colour]);
    done();
    mock.timers.tick(HOLD_MS);
    admit();
  }
  assert.deepEqual(notes.findLast((row) => row.kind === 'waiting').unsure, { times: 2, colour: 'green' });
});

test('a question about the words that comes after Stop holds nothing back', () => {
  speak();
  agent.stop();
  agent.deciding();
  created();
  call(screen.squares.red);
  assert.deepEqual(clicks(), ['after_stop']);
});

const sentence = (fields) => `<tool_call>\n${JSON.stringify({ name: 'sentence', arguments: { heard: 'That one, please.', ...fields } })}\n</tool_call>`;

const isHexChar = (c) => (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
const hasUnicodeEscape = (s) => {
  for (let i = 0; i <= s.length - 6; i += 1) {
    if (s[i] === '\\' && s[i + 1] === 'u' && [...s.slice(i + 2, i + 6)].every(isHexChar)) return true;
  }
  return false;
};
const isHanChar = (ch) => {
  const cp = ch?.codePointAt(0) ?? 0;
  return (cp >= 0x3400 && cp <= 0x4dbf) || (cp >= 0x4e00 && cp <= 0x9fff) || (cp >= 0xf900 && cp <= 0xfaff) || (cp >= 0x20000 && cp <= 0x2ebef);
};
function parsePointingExample(line) {
  const earlier = line.startsWith('After an earlier request, "') ? 'After an' : line.startsWith('No earlier request, "') ? 'No' : '';
  if (!earlier || !line.endsWith('.')) return null;
  const rest = line.slice(`${earlier} earlier request, "`.length, -1);
  const splitAt = rest.lastIndexOf('" is ');
  if (splitAt <= 0 || rest.slice(0, splitAt).includes('"')) return null;
  const [says, meant] = [rest.slice(0, splitAt), rest.slice(splitAt + 5)];
  return meant ? { earlier, says, meant } : null;
}

test('the question about the square names the last request, or says that there was none', () => {
  const text = (last) => requestQuestion(pointing, 'm', [new ArrayBuffer(4)], 16000, last).messages[1].content[0].text;
  assert.equal(text({ times: 1, colour: 'red' }), 'The last request, already done: one click on the red square.\nWhat the user says now: ');
  assert.equal(text({ times: 3, colour: 'blue' }), 'The last request, already done: three clicks on the blue square.\nWhat the user says now: ');
  assert.ok(text({ times: 12, colour: 'blue' }).includes(': 12 clicks on the blue square'));
  assert.equal(text({ times: null, colour: 'blue' }), 'The last request, already done: clicks on the blue square.\nWhat the user says now: ');
  assert.equal(text({ times: null, colour: null }), 'There was an earlier request.\nWhat the user says now: ');
  assert.equal(text(null), 'There was no earlier request.\nWhat the user says now: ');
  const { messages } = requestQuestion(pointing, 'm', [], 16_000, null);
  const { function: tool } = parsePromptTool(messages[0].content);
  assert.deepEqual(tool.parameters.required, Object.keys(tool.parameters.properties));
  assert.equal(messages[1].content[1].type, 'input_audio');
});

test('the question about the square is asked in Chinese characters, and its examples show every wish but "not sure"', () => {
  const [{ content }] = requestQuestion(pointing, 'm', [], 16_000, null).messages;
  const { description, enum: wishes } = parsePromptTool(content).function.parameters.properties.wish;
  assert.ok(content.startsWith('用户用语音让助手点击屏幕上的彩色方块'));
  assert.equal(hasUnicodeEscape(content), false, 'codes in place of characters cost right answers');
  for (const wish of wishes) {
    const tag = `${wish}:`;
    const at = description.indexOf(tag);
    assert.ok(at >= 0 && (at === 0 || description[at - 1] === '。') && isHanChar(description[at + tag.length]), wish);
  }
  const lines = content.split('例子:\n')[1].split('\n\n')[0].split('\n');
  const shown = lines.map((line) => parsePointingExample(line)?.meant);
  assert.deepEqual(new Set(shown), new Set(wishes.filter((wish) => wish !== 'not_sure')));
});

test('the examples show a nickname for the square, "him" for the last one and a polite question, and the word rule agrees with all of them', () => {
  const [{ content }] = requestQuestion(pointing, 'm', [], 16_000, null).messages;
  const shown = content.split('例子:\n')[1].split('\n\n')[0].split('\n').map(parsePointingExample).filter(Boolean);
  const wish = (predicate) => shown.filter(({ says }) => predicate(says)).map(({ meant }) => meant);
  assert.deepEqual(wish((says) => says.includes('this old ')), ['clicks_on_pointed_square']);
  assert.deepEqual(wish((says) => ` ${says} `.includes(' him ')), ['same_square_again']);
  assert.deepEqual(wish((says) => says.startsWith('Might I ') && says.endsWith('?')), ['clicks_on_pointed_square']);
  for (const { earlier, says, meant } of shown) assert.equal(correctedWish(says, meant, earlier !== 'No'), meant, says);
});

const RED = { times: 3, colour: 'red' };
// what the model heard, the last request, the square under the mouse -> the square that is meant, what the page does about the number
for (const [fields, last, mouse, square, repeats, why] of [
  [{ wish: 'clicks_on_pointed_square' }, RED, 'blue', 'blue', 'leave', 'the words point'],
  [{ wish: 'same_on_new_square' }, RED, 'blue', 'blue', 'again', 'the same, on the square under the mouse'],
  [{ wish: 'clicks_on_pointed_square' }, null, 'blue', 'blue', 'leave', 'the words point, no earlier request'],
  [{ wish: 'same_on_new_square' }, null, 'blue', 'blue', 'leave', 'the words point, no earlier request'],
  [{ wish: 'clicks_on_pointed_square' }, RED, null, null, 'which', 'the words point, but the mouse does not, so the page asks'],
  [{ wish: 'same_on_new_square' }, RED, null, null, 'which', 'the words point, but the mouse does not, so the page asks'],
  [{ wish: 'same_on_new_square' }, null, null, null, 'leave', 'no earlier request and no mouse'],
  [{ wish: 'same_square_again' }, RED, 'blue', 'red', 'again', 'the same again, the mouse counts for nothing'],
  [{ wish: 'same_square_again' }, RED, 'red', 'red', 'again', 'the same again, with the mouse on it'],
  [{ wish: 'same_square_again' }, RED, null, 'red', 'again', 'the same again, without a mouse'],
  [{ wish: 'same_square_again' }, { times: null, colour: null }, 'blue', null, 'again', 'the same again, after clicks on several squares'],
  [{ wish: 'same_square_again' }, null, 'blue', 'blue', 'leave', 'no earlier request, so the mouse is the only clue'],
  [{ wish: 'same_square_again' }, null, null, null, 'leave', 'no earlier request and no mouse'],
  [{ wish: 'not_sure', heard: 'Go on then.' }, RED, 'blue', null, 'ask', 'the page asks about the last square'],
  [{ wish: 'not_sure', heard: 'Go on then.' }, null, 'blue', null, 'leave', 'nothing to ask about'],
  [{ wish: 'named_square', heard: 'The one at the top.' }, RED, 'blue', null, 'leave', 'a named square is for the model'],
  [{ wish: 'something_else', heard: 'What a day.' }, RED, 'blue', null, 'leave', 'a question or a remark'],
  [{ wish: 'same_on_new_square', heard: 'The Blue one, like that.', colourNamed: true }, RED, 'green', null, 'leave', 'a colour is a name'],
  [{ wish: 'same_on_new_square', heard: ' ' }, RED, 'green', null, 'leave', 'nothing was heard'],
  [{ wish: 'something_else', heard: { text: 'This here, five.', correctedWish: 'clicks_on_pointed_square' } }, RED, 'blue', 'blue', 'leave', 'the words point, whatever the model says'],
  [{ wish: 'something_else', heard: { text: 'This here, five.', correctedWish: 'clicks_on_pointed_square' } }, RED, null, null, 'leave', 'without a mouse the page does not correct the model'],
  [{ wish: 'same_square_again', heard: { text: 'This one too.', correctedWish: 'same_on_new_square' } }, RED, null, 'red', 'again', 'without a mouse the page does not correct the model'],
  [{ wish: 'clicks_on_pointed_square', heard: { text: 'Not this one.', denied: true } }, RED, null, null, 'leave', 'a clear no, so there is nothing to ask'],
  [{ wish: 'same_square_again', heard: { text: 'This one too.', correctedWish: 'same_on_new_square' } }, RED, 'blue', 'blue', 'again', 'the same, on the square under the mouse'],
  [{ wish: 'something_else', heard: 'Tap it five times.' }, RED, 'blue', null, 'leave', '"it" may be the last square'],
  [{ wish: 'something_else', heard: { text: 'Tap it five times.', correctedWish: 'clicks_on_pointed_square' } }, null, 'blue', 'blue', 'leave', 'no earlier request, so the mouse is the only clue'],
  [{ wish: 'something_else', heard: 'This blue one here, five.', colourNamed: true }, RED, 'green', null, 'leave', 'a colour is a name'],
  [{ wish: 'something_else', heard: 5 }, RED, 'blue', null, 'leave', 'the words are no text'],
  [{ wish: 'dance' }, RED, 'green', null, 'leave', 'an answer that is not in the list'],
  [{ wish: 'toString' }, RED, 'green', null, 'leave', 'an answer that is not in the list'],
  [{ wish: 'dance', heard: 'This one, five.' }, RED, 'green', null, 'leave', 'an answer that is not in the list'],
]) {
  const heardLabel = typeof fields.heard === 'object' ? fields.heard?.text : fields.heard;
  const said = `${heardLabel ? `"${heardLabel}" ` : ''}${fields.wish}, last ${last?.colour ?? 'none'}, mouse ${mouse ?? 'nowhere'}`;
  test(`${said}: ${why}`, () => {
    const parsed = fields.colourNamed || (fields.heard && typeof fields.heard === 'object')
      ? { wish: fields.wish, heard: fields.heard, colourNamed: fields.colourNamed }
      : pointing.read(sentence(fields));
    const { pointed, ...rest } = meaning(sortedWish(parsed, { last, mouse, wordRule: true }), { last, mouse });
    assert.deepEqual(rest, { square, repeats });
    assert.equal(pointed, square !== null && square === mouse && (!last || square !== last.colour));
  });
}

test('words that name a colour do not point, in other languages as well', () => {
  const wish = (heard, colourNamed = true) => sortedWish({ heard, wish: 'clicks_on_pointed_square', colourNamed }, { mouse: 'blue', wordRule: true });
  for (const heard of ['Click the red one.', 'Klick das Gelbe an.', 'Auf Grün, bitte.', 'Clique sur le bleu.', 'Dale al rojo.', '点红色的。']) assert.equal(wish(heard, true), null, heard);
  assert.equal(wish('Click this rotten thing.', false), 'clicks_on_pointed_square');
});

test('a task without the word rule goes by what the model says', () => {
  assert.equal(squares.wordRule, true);
  for (const [heard, wish] of [
    [{ text: 'This here, five.', correctedWish: 'clicks_on_pointed_square' }, 'something_else'],
    [{ text: 'Not this one.', denied: true }, 'clicks_on_pointed_square'],
    [{ text: 'This one too.', correctedWish: 'same_on_new_square' }, 'same_square_again'],
  ]) {
    const [without, ruled] = [false, true].map((wordRule) => sortedWish({ heard, wish }, { last: RED, mouse: 'blue', wordRule }));
    assert.equal(without, wish);
    assert.notEqual(ruled, wish);
  }
});

const CLUES = { last: RED, mouse: 'blue', wordRule: true, kind: 'number' };

test('the page asks a second time about a request that would lead to nothing, if an answer can change that', () => {
  const asks = (heard, wish, clues = {}) => secondQuestion('m', heard, wish, { ...CLUES, ...clues }) !== null;
  for (const wish of ['something_else', 'not_sure']) assert.ok(asks('Click this hedgehog twice.', wish), wish);
  assert.ok(asks({ text: 'Click this hedgehog twice.', candidates: { this: 'clicks_on_pointed_square' } }, 'named_square'), 'named_square');
  assert.ok(asks('Another two for the old lady.', 'something_else'));
  assert.ok(!asks({ text: 'Another two for the old lady.', candidates: {} }, 'something_else', { last: null }), 'nothing was clicked before');
  assert.ok(!asks({ text: 'Two for the old lady.', candidates: {} }, 'something_else'), 'neither "this" nor "again"');
  for (const words of ['Click that hedgehog coloured one twice.', 'Click that old rusty square twice.', 'The one that everybody loves, twice.', 'This is the one, twice.']) {
    assert.ok(!asks(words, 'named_square'), words);
  }
  assert.ok(!asks('Give this hedgehog two.', 'clicks_on_pointed_square'), 'it is clear already');
  for (const words of ["Don't click this hedgehog.", 'Click this hedgehog twice. No.', "This hedgehog didn't ask for a click."]) {
    assert.ok(!asks({ text: words, denied: true }, 'something_else'), words);
  }
  assert.ok(!asks('Click this blue hedgehog.', null), 'a colour is a name');
  assert.ok(!asks('Click this hedgehog twice.', 'something_else', { mouse: null }), 'the mouse points at nothing');
  assert.ok(!asks('Click this hedgehog twice.', 'something_else', { wordRule: false }), 'a task without the word rule');
});

test('the page asks a second time only if the model heard a request too', () => {
  const asks = (heard, kind) => secondQuestion('m', heard, 'something_else', { ...CLUES, kind }) !== null;
  for (const kind of ['click', 'number', 'no_end']) assert.ok(asks('Two taps for this hedgehog.', kind), kind);
  for (const kind of ['remark', 'unclear', 'stop']) assert.ok(!asks('This hedgehog has two taps in its garden.', kind), kind);
  for (const words of ['This hedgehog too.', 'Once more for the old lady.']) {
    for (const kind of ['remark', 'unclear']) {
      assert.ok(asks({ text: words, candidates: { this: 'same_on_new_square' } }, kind), `"${words}" says enough, ${kind}`);
    }
  }
  assert.ok(!asks('This hedgehog too.', 'stop'));
});

test('the second question holds the words that were heard and the last square, no sound', () => {
  const ask = (last) => secondQuestion('m', 'Click this hedgehog again.', 'something_else', { ...CLUES, last });
  const { messages, max_tokens } = ask(RED);
  assert.deepEqual(messages[1], { role: 'user', content: [{ type: 'text', text: 'Click this hedgehog again.' }] });
  assert.ok(messages[0].content.includes('刚才已经点过另一个方块(red)。'));
  assert.ok(ask({ times: null, colour: null }).messages[0].content.includes('刚才已经点过另一个方块。'));
  assert.ok(ask({ times: 2, colour: 'blue' }).messages[0].content.includes('刚才已经点过这个方块(blue)。'), 'the mouse is still there');
  assert.ok(ask(null).messages[0].content.includes('之前没有点过。'));
  const isWordChar = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_';
  const labels = messages[0].content
    .split('\n')
    .map((line) => {
      const colon = line.indexOf(':');
      return colon > 0 && [...line.slice(0, colon)].every(isWordChar) ? line.slice(0, colon) : '';
    })
    .filter(Boolean);
  assert.deepEqual(labels, ['colour', 'place', 'this', 'again', 'nothing']);
  assert.ok(max_tokens <= 8, 'one word');
});

test('the second answer counts only as far as the words go', () => {
  const wish = (heard, answer, last = RED) => secondWish(answer, heard, 'something_else', { ...CLUES, last });
  assert.equal(wish('Click this hedgehog twice.', 'this'), 'clicks_on_pointed_square');
  assert.equal(wish('Click that hedgehog twice.', ' This.\n'), 'clicks_on_pointed_square');
  assert.equal(wish({ text: 'This hedgehog gets the same.', candidates: { this: 'same_on_new_square' } }, 'this'), 'same_on_new_square');
  assert.equal(wish({ text: 'Two more for the old lady.', candidates: { again: 'same_square_again' } }, 'this'), 'something_else', 'nothing here points');
  assert.equal(wish('Two more for the old lady.', 'again'), 'same_square_again');
  assert.equal(wish('Two more for the old lady.', 'again', null), 'something_else', 'there was no last square');
  assert.equal(wish({ text: 'Two for this hedgehog.', candidates: { this: 'clicks_on_pointed_square' } }, 'again'), 'something_else', 'nobody said "again"');
  for (const answer of ['colour', 'place', 'nothing', 'This is a remark.', '', null]) assert.equal(wish('Click this hedgehog twice.', answer), 'something_else');
});

test('without a readable answer about the sentence the model decides', () => {
  for (const text of [null, '', 'It is blue.', '<tool_call>{</tool_call>', sentence({}), sentence({ wish: 'same_square_again' }).repeat(2)]) {
    assert.deepEqual(meaning(sortedWish(pointing.read(text), { last: RED, mouse: 'blue', wordRule: true }), { last: RED, mouse: 'blue' }), { square: null, pointed: false, repeats: 'leave' });
  }
});

test('what a sentence means for the clicks depends on whether they have an end', () => {
  const click = { kind: 'click' }, remark = { kind: 'remark' }, goOn = { kind: 'no_end', goesOn: true };
  const means = () => [click, remark, goOn, { kind: 'number', times: 3 }, { kind: 'unclear' }].map((heard) => agent.inContext(heard));
  const others = [goOn, { kind: 'number', times: 3 }, { kind: 'unclear' }], once = [{ kind: 'number', times: 1 }, { kind: 'stop', isRemark: true }, ...others];
  assert.deepEqual(means(), once);
  speak(); understood('no_end'); assert.deepEqual(means(), [{ kind: 'no_end' }, { ...goOn, isRemark: true }, ...others]);
  for (const [kind, times] of [['stop'], ['number', 2]]) { speak(); understood('no_end'); speak(); understood(kind, times); assert.deepEqual(means(), once); }
});
test('a remark while it clicks without an end changes nothing, also in a new conversation', () => {
  speak(); understood('no_end'); clickRight(2); speak(); agent.understood(agent.inContext({ kind: 'remark' }));
  waits(); assert.equal(restarts, 1); sent.length = 0; heardAgain();
  assert.ok(messages()[0][1].text.includes('you have clicked 2 squares for it: 2 blue.'));
  assert.equal(clicksUntilThePause(), 8); speak(); understood('stop'); assert.ok(paused());
});

test('a wish to go on after a stop has no end, and a new conversation is told what it was about', () => {
  speak(); understood('no_end'); clickRight(2); speak(); understood('stop'); paused(); speak(); agent.understood({ kind: 'no_end', goesOn: true });
  sent.length = 0; waits(); assert.equal(restarts, 1); sent.length = 0; heardAgain();
  assert.ok(messages()[0][1].text.includes('you have clicked 2 squares for it: 2 blue.'));
  assert.equal(clicksUntilThePause(), 8);
});

test('a wish to go on that is understood after five clicks starts the clicking again', () => {
  speak(); understood('unclear'); assert.equal(clicksUntilThePause(), 5);
  agent.understood({ kind: 'no_end', goesOn: true }); assert.equal(clicksUntilThePause(), 8);
  speak(); understood('unclear'); clickRight(2); waits(); assert.equal(restarts, 0); assert.ok(paused());
  agent.understood({ kind: 'no_end', goesOn: true }); assert.equal(restarts, 1);
});

test('a first answer that comes after the model has waited still starts the clicking again', () => {
  speak(); clickRight(2); waits(); assert.ok(paused()); understood('no_end'); assert.equal(restarts, 1);
});

class Page {
  layout = 0;
  moving = false;
  unchanged = false;
  answers = true;

  click() {
    this.layout += 1;
    this.moving = true;
    setTimeout(() => {
      this.moving = false;
      this.unchanged = !this.answers;
      agent.screenMoved();
    }, HOLD_MS);
    return 'button';
  }
}

function openPage(task = {}) {
  const { send, screenshot, note, end, restart } = agent;
  screen = new Page();
  agent = new Agent({ screen, task: { ...squares, stopsWhenStuck: true, ...task }, send, screenshot, note, end, restart });
  agent.start();
  speak();
}

function press(x, { answers = false } = {}) {
  screen.answers = answers;
  admit();
  created();
  call({ x, y: 100 });
  done();
  mock.timers.tick(HOLD_MS);
}

const stuck = () => notes.filter((row) => row.kind === 'waiting').map((row) => row.stuck);

test('three presses on one spot that change nothing pause the loop and say so', () => {
  openPage();
  press(100);
  press(104);
  assert.equal(requests(), 2);
  assert.deepEqual(stuck(), []);
  press(98);
  mock.timers.tick(60_000);
  assert.equal(requests(), 2);
  assert.deepEqual(stuck(), [true]);
});

test('other useless presses in between do not hide that the model is stuck', () => {
  openPage();
  for (const x of [100, 300, 100, 300]) press(x);
  assert.deepEqual(stuck(), []);
  press(100);
  assert.deepEqual(stuck(), [true]);
});

test('presses that change the page, or that go somewhere else, are not stuck', () => {
  openPage();
  for (const x of [100, 100]) press(x);
  press(100, { answers: true });
  for (const x of [100, 100, 200, 300, 400]) press(x);
  assert.equal(requests(), 8);
  assert.deepEqual(stuck(), []);
});

test('speaking again gives a stuck model new tries', () => {
  openPage();
  for (const x of [100, 100, 100]) press(x);
  speak();
  mock.timers.tick(2000);
  for (const x of [100, 100]) press(x);
  assert.equal(requests(), 5);
  assert.deepEqual(stuck(), [true]);
});

test('a task that does not ask for it never gets stuck', () => {
  openPage({ stopsWhenStuck: false });
  for (let round = 0; round < 6; round += 1) press(100);
  assert.equal(requests(), 6);
  assert.deepEqual(stuck(), []);
});

test('the question about what the user said allows only its own form, and the page reads all of it', () => {
  const body = requestQuestion(recalling, 'model', [], 16_000);
  assert.equal(body.messages[0].content, recalling.instructions);
  assert.deepEqual(body.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['name', 'city', 'unclear', 'size', 'send'],
      properties: {
        name: { type: 'string' },
        city: { type: 'string' },
        unclear: { type: 'string' },
        size: { type: 'string', enum: ['small', 'medium', 'large', '-'] },
        send: { type: 'string', enum: ['yes', 'no'] },
      },
    },
  });
  const written = (name, unclear) => `name: ${name}\ncity: -\nunclear: ${unclear}\nsize: small\nsend: no`;
  const zoe = { Name: 'Zoë Smith', City: '-', unclear: '-', Size: 'small', send: 'no' };
  assert.deepEqual(recalling.read(written('Zoë Smith', '-')), zoe);
  assert.deepEqual(recalling.read('{"name": "Zoë Smith", "city": "-", "unclear": "-", "size": "small", "send": "no"}'), zoe);
  for (const other of [
    written('', '-'),
    written('Zoë (not sure)', '-'),
    written('- Zoë', '-'),
    'name: Zoë\nsize: tiny',
    '{"name": "", "city": "-", "unclear": "-", "size": "small", "send": "no"}',
    '{"name": "Zoë", "city": "-", "unclear": "-", "size": "tiny", "send": "no"}',
  ]) {
    assert.throws(() => recalling.read(other), (err) => err.message.includes('another form'));
  }
  const said = { Name: '-', City: '-', unclear: 'Austin, San Jose', Size: 'small', send: 'no' };
  assert.deepEqual(recalling.read(written('-', 'Austin, San Jose')), said);
  for (const none of [undefined, null, '', 'sorry']) assert.throws(() => recalling.read(none), (err) => err.message.includes('another form'));
});

test('the second question about what the user said begins its answer with what the form holds, and reads the same fields', () => {
  const asks = (held) => requestQuestion(recallingAgain, 'model', [new Int16Array(4).buffer], 16_000, held);
  const { messages, ...body } = asks({ City: 'Turin', Size: 'Medium', Name: 'Tanya' });
  assert.deepEqual([messages.map(({ role }) => role), body.continue_final_message, body.add_generation_prompt], [['system', 'user', 'assistant'], true, false]);
  assert.equal(messages[2].content, 'The order form currently says: name Tanya, city Turin, size medium. Based on the audio, the person says, "');
  assert.equal(asks({ Name: '', City: '', Size: '' }).messages[2].content, 'The order form is empty. Based on the audio, the person says, "');
  assert.equal('continue_final_message' in requestQuestion(recalling, 'model', [], 16_000), false);
  assert.deepEqual(body.structured_outputs, {
    json: {
      type: 'object',
      additionalProperties: false,
      required: ['send'],
      properties: {
        name: { type: 'string' },
        city: { type: 'string' },
        'name or city': { type: 'string' },
        size: { type: 'string', enum: ['small', 'medium', 'large'] },
        send: { type: 'string', enum: ['yes', 'no'] },
      },
    },
  });
  const written = (call) => `Ada, small," which means they want "Ada" as the name.\n<tool_call>\n{"name": "write_tshirt_order", "arguments": ${call}}\n</tool_call>`;
  const none = { Name: '-', City: '-', unclear: '-', Size: '-', send: 'no' };
  for (const [call, said] of [
    ['{"name": "Ada", "size": "small", "send": "yes"}', { ...none, Name: 'Ada', Size: 'small', send: 'yes' }],
    ['{"name or city": "Austin, San Jose", "send": "no"}', { ...none, unclear: 'Austin, San Jose' }],
    ['{"send": "no"}', none],
  ]) {
    assert.deepEqual(recallingAgain.read(written(call)), said);
    assert.deepEqual(recallingAgain.read(call), said);
  }
  for (const call of ['{"name": "Ada"}', '{"size": "tiny", "send": "no"}']) {
    assert.throws(() => recallingAgain.read(written(call)), (err) => err.message.includes('another form'));
    assert.throws(() => recallingAgain.read(call), (err) => err.message.includes('another form'));
  }
  for (const other of [undefined, null, '', 'sorry', 'Ada," which']) assert.throws(() => recallingAgain.read(other), (err) => err.message.includes('another form'));
});
