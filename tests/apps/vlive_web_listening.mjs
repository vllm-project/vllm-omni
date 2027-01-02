// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Regression and runtime lifecycle tests for Item 8: aborting old turns, Recording empty-open guard (Bug #4),
// optional signal in Questions, Session.#restart() closed-socket recovery, and OPEN_TIMEOUT_MS cleanup.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { withDictation } from '../../apps/vlive/web/runtime/dictation.mjs';
import { Listening } from '../../apps/vlive/web/runtime/listening.mjs';
import { Recording } from '../../apps/vlive/web/runtime/recording.mjs';
import { Session } from '../../apps/vlive/web/runtime/session.mjs';
import { Questions } from '../../apps/vlive/web/runtime/transport.mjs';
import * as jobLoop from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const later = () => new Promise((resolve) => setImmediate(resolve));

function makeListening(overrides = {}) {
  const notes = [];
  const ended = [];
  const heard = [];
  const listening = new Listening({
    screen: { heard: () => heard.push(true) },
    task: {},
    send: () => {},
    screenshot: () => '',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async () => '',
    recorded: () => [],
    end: (reason) => ended.push(reason),
    ...overrides,
  });
  return { listening, notes, ended, heard };
}

test('newTurn aborts the previous turn signal at once', () => {
  const { listening } = makeListening();
  const first = listening.newTurn();
  assert.equal(first.aborted, false);
  const second = listening.newTurn();
  assert.equal(first.aborted, true, 'old turn signal must be aborted when a new turn starts');
  assert.equal(second.aborted, false, 'new turn signal must start active');
});

test('with Dictation on, a typed job sent while speaking is aborted at once when speech finishes', async () => {
  const activeSignals = new Set();
  const asked = [];
  const notes = [];
  const ended = [];
  const took = [];
  let maxConcurrent = 0;
  let resolveTypedAsk;

  const screen = {
    controls: [
      { n: 1, tag: 'A', id: 1, kind: 'button', name: 'Save', of: '', now: '', value: '', place: '', out: '', x: 50, y: 50, w: 60, h: 30 },
    ],
    cells: [],
    heard: () => {},
    look: async () => {},
    take: async (step) => {
      took.push(step);
      return { over: false, result: 'the page changed: saved' };
    },
    shown: () => 'data:image/jpeg;base64,',
  };

  const sound = ['Put the cup in the cart.'];
  const DictatedJob = withDictation(jobLoop).Agent;
  const agent = new DictatedJob({
    screen,
    task: { ...job, fixes: { ...job.fixes, talk: false, written: false, shown: false, sure: false } },
    recorded: () => sound,
    send: () => {},
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end: (reason) => ended.push(reason),
    ask: (question, signal) => {
      const isDictationCheck = question.after?.[0]?.text?.startsWith('Transcribe the ');
      if (isDictationCheck) return Promise.resolve('Not dictation."');
      asked.push({ silent: Boolean(question.silent), signal });
      activeSignals.add(signal);
      maxConcurrent = Math.max(maxConcurrent, [...activeSignals].filter((s) => !s.aborted).length);
      signal.addEventListener('abort', () => activeSignals.delete(signal), { once: true });
      if (question.silent) {
        return new Promise((resolve, reject) => {
          resolveTypedAsk = () => resolve('Clicking Save.\n{"do":"click","on":"A"}');
          signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
        });
      }
      return Promise.resolve('All done.\n{"do":"done"}');
    },
  });

  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  const typedTurn = agent.typed('Click Save');
  await later();
  assert.equal(asked.length, 1);
  const typedSignal = asked[0].signal;
  assert.equal(typedSignal.aborted, false);

  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 500 });
  const spokenTurn = agent.said(false);
  assert.equal(typedSignal.aborted, true, 'superseded typed turn must be aborted immediately');

  resolveTypedAsk?.();
  await Promise.all([typedTurn, spokenTurn]);

  assert.equal(maxConcurrent, 1);
  assert.deepEqual(took, []);
  assert.deepEqual(ended, []);
});

test('double abort via interrupt then newTurn fires abort listener once and never throws', () => {
  const { listening } = makeListening();
  const s1 = listening.newTurn();
  let count = 0;
  s1.addEventListener('abort', () => {
    count += 1;
  });
  listening.interrupt();
  const s2 = listening.newTurn();
  assert.equal(s1.aborted, true);
  assert.equal(s2.aborted, false);
  assert.equal(count, 1);
});

test('re-entrancy: stop() inside an abort listener leaves the newly created turn aborted too', () => {
  const { listening } = makeListening();
  const s1 = listening.newTurn();
  s1.addEventListener('abort', () => listening.stop());
  const s2 = listening.newTurn();
  assert.equal(s1.aborted, true);
  assert.equal(s2.aborted, true);
});

test('re-entrancy: calling newTurn() inside an abort listener never leaves two signals active', () => {
  const { listening } = makeListening();
  const s1 = listening.newTurn();
  let sInner;
  s1.addEventListener('abort', () => {
    sInner = listening.newTurn();
  });
  const sOuter = listening.newTurn();
  assert.equal(s1.aborted, true);
  assert.equal(sOuter.aborted, true);
  assert.equal(sInner.aborted, false);
  const s3 = listening.newTurn();
  assert.equal(sInner.aborted, true);
  assert.equal(s3.aborted, false);
});

test('stop() aborts the active turn and ignores later server events', () => {
  const { listening, notes } = makeListening();
  const s1 = listening.newTurn();
  listening.stop();
  assert.equal(s1.aborted, true);
  listening.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 100 });
  assert.deepEqual(notes, []);
});

test('aborted turn suppresses error reporting while active turn errors still end the session', async () => {
  const { listening, ended } = makeListening();
  const s1 = listening.newTurn();
  const turn1 = listening.inTurn(s1, async () => {
    await later();
    throw new Error('aborted request failed');
  });
  const s2 = listening.newTurn();
  const turn2 = listening.inTurn(s2, async () => {
    throw new Error('real failure');
  });
  await Promise.all([turn1, turn2]);
  assert.deepEqual(ended, ['real failure']);
});

test('mid-turn abort retains already-executed DOM steps in past while discarding the unexecuted step', async () => {
  const promptsSeen = [];
  const took = [];
  let waitOnStep2;
  const screen = {
    controls: [
      { n: 1, tag: 'A', id: 1, kind: 'button', name: 'Add milk', of: '', now: '', value: '', place: '', out: '', x: 50, y: 50, w: 60, h: 30 },
      { n: 2, tag: 'B', id: 2, kind: 'button', name: 'Add eggs', of: '', now: '', value: '', place: '', out: '', x: 50, y: 90, w: 60, h: 30 },
    ],
    cells: [],
    heard: () => {},
    look: async () => {},
    take: async (step) => {
      took.push(step.on);
      return { over: false, result: `the page changed: clicked ${step.on}` };
    },
    shown: () => 'data:image/jpeg;base64,',
  };

  let callCount = 0;
  const agent = new jobLoop.Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, talk: false, written: false, shown: false, sure: false } },
    recorded: () => ['Add milk and eggs'],
    send: () => {},
    screenshot: () => 'data:image/jpeg;base64,',
    note: () => {},
    end: () => {},
    ask: (parts, signal) => {
      callCount += 1;
      const lastText = (parts.after ?? parts.before).at(-1)?.text ?? '';
      promptsSeen.push(lastText);
      if (callCount === 1) return Promise.resolve('Step 1.\n{"do":"click","on":"A"}');
      if (callCount === 2) {
        return new Promise((_, reject) => {
          waitOnStep2 = true;
          signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')), { once: true });
        });
      }
      return Promise.resolve('Finish.\n{"do":"done"}');
    },
  });

  const turn1 = agent.said(false);
  while (!waitOnStep2) await later();
  assert.deepEqual(took, [1], 'step 1 already executed on the DOM');

  // Continuing turn aborts step 2 in flight; Turn 2 must still see step 1 in `Steps so far`!
  const turn2 = agent.said(true);
  await Promise.all([turn1, turn2]);
  assert.ok(promptsSeen.at(-1).includes('click button "Add milk"'), 'executed step 1 must stay recorded in job.past');
});

test('Recording (OPINION.md Bug #4) guards empty open[] on click and emptied()', () => {
  const rec = new Recording({
    task: {},
    screen: { values: {}, isChosen: () => true },
    continues: (soon) => soon,
  });
  assert.equal(rec.open.length, 0);
  assert.doesNotThrow(() => rec.remember('click', { outcome: 'finished', x: 10, y: 10 }));
  assert.doesNotThrow(() => rec.emptied('Name'));
  assert.equal(rec.open.length, 0);
});

test('Questions.ask() handles omitted/undefined AbortSignal without TypeError', async () => {
  const origFetch = globalThis.fetch;
  globalThis.fetch = async (_url, opts) => {
    assert.ok(opts.signal instanceof AbortSignal);
    return { ok: true, json: async () => ({ choices: [{ message: { content: 'ok' } }] }) };
  };
  try {
    const q = new Questions('m');
    q.connect(new URL('ws://127.0.0.1:8091/v1/realtime'));
    const ans = await q.ask({ messages: [] }, undefined, 1000);
    assert.equal(ans, 'ok');
  } finally {
    globalThis.fetch = origFetch;
  }
});

test('Session.#restart() handles an already-closed socket and clears OPEN_TIMEOUT_MS on end()', async () => {
  const origWS = globalThis.WebSocket;
  const origNavigator = globalThis.navigator;
  const sockets = [];
  class FakeWS {
    static OPEN = 1;
    static CLOSED = 3;
    readyState = 3;
    bufferedAmount = 0;
    constructor(url) {
      this.url = url;
      sockets.push(this);
    }
    send() {
      if (this.readyState !== 1) throw new Error('InvalidStateError');
    }
    close() {
      this.readyState = 3;
    }
  }
  const activeTimers = new Set();
  const origSetTimeout = globalThis.setTimeout;
  const origClearTimeout = globalThis.clearTimeout;
  globalThis.setTimeout = (fn, ms, ...args) => {
    const id = origSetTimeout(fn, ms, ...args);
    if (ms >= 10_000) activeTimers.add(id);
    return id;
  };
  globalThis.clearTimeout = (id) => {
    activeTimers.delete(id);
    return origClearTimeout(id);
  };
  globalThis.WebSocket = FakeWS;
  Object.defineProperty(globalThis, 'navigator', {
    value: {
      mediaDevices: {
        getUserMedia: async () => {
          const track = { onended: null, stop() {} };
          return { getAudioTracks: () => [track], getTracks: () => [track] };
        },
      },
    },
    configurable: true,
  });
  const origAudioContext = globalThis.AudioContext;
  globalThis.AudioContext = class {
    state = 'running';
    destination = {};
    audioWorklet = { addModule: async () => {} };
    createMediaStreamSource() {
      return { connect: () => ({ connect() {} }) };
    }
    close() {
      this.state = 'closed';
    }
  };
  const origWorklet = globalThis.AudioWorkletNode;
  globalThis.AudioWorkletNode = class {
    port = { onmessage: null };
    disconnect() {}
  };

  try {
    let agentRestart;
    const fakeLoop = {
      sessionUpdate: () => ({ type: 'session.update' }),
      Agent: class {
        constructor({ restart }) {
          agentRestart = restart;
        }
        stop() {}
      },
    };
    const session = new Session({
      run: { model: 'm' },
      task: { loop: fakeLoop },
      screen: {},
      pointer: null,
      inSidePanel: false,
      screenshot: () => '',
      note: () => {},
      status: () => {},
      idle: () => {},
      isReplaced: () => false,
      onEnd: () => {},
    });
    await session.open('http://127.0.0.1:8091');
    assert.equal(sockets.length, 1);
    assert.equal(activeTimers.size, 1, '30s open timer registered');

    // Restart while socket 0 is already CLOSED (readyState === 3): must reconnect cleanly without throwing!
    assert.doesNotThrow(() => agentRestart());
    assert.equal(sockets.length, 2, 'reconnected cleanly after closed socket');
    assert.equal(activeTimers.size, 1, 'previous open timer cleared before creating new one');

    session.end('done');
    assert.equal(activeTimers.size, 0, 'end() clears the 30s open timer immediately');
  } finally {
    for (const id of activeTimers) origClearTimeout(id);
    globalThis.WebSocket = origWS;
    globalThis.setTimeout = origSetTimeout;
    globalThis.clearTimeout = origClearTimeout;
    globalThis.AudioContext = origAudioContext;
    globalThis.AudioWorkletNode = origWorklet;
    Object.defineProperty(globalThis, 'navigator', { value: origNavigator, configurable: true });
  }
});
