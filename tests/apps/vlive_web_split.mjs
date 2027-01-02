// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { question } from '../../apps/vlive/web/models/index.mjs';
import { Agent as ListAgent } from '../../apps/vlive/web/runtime/list_loop.mjs';
import { Session } from '../../apps/vlive/web/runtime/session.mjs';
import { computer } from '../../apps/vlive/web/tasks/computer/task.mjs';
import { domCheckStep, structuredPageFacts } from '../../apps/vlive/web/tasks/job/dom_check.mjs';
import { Agent as JobAgent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const thing = (n, kind, name, more = {}) => ({
  n,
  tag: ' ABCDEF'[n],
  id: n,
  kind,
  name,
  of: '',
  now: '',
  value: '',
  place: '',
  out: '',
  x: 100,
  y: 60 * n,
  w: 60,
  h: 30,
  ...more,
});

function makeScreen(controls) {
  const took = [];
  const screen = {
    controls: [],
    cells: [],
    heard() {},
    async look() {
      screen.controls = controls;
    },
    async take(step) {
      took.push(step);
      return { over: false, result: 'the page changed: done' };
    },
    shown: () => 'data:shown',
    cutOut: () => 'data:cut',
    wholePage: () => 'data:page',
    closeUp: () => 'data:close',
    drawing: () => ({ url: 'data:d', look: Array(16).fill(1), placeOf: ([x, y]) => ({ x, y }) }),
  };
  return { screen, took };
}

test('split listener/worker routes audio only to listener and vision-only text steps to worker, even when written/shown switches are off', async () => {
  const listenerCalls = [];
  const workerCalls = [];
  const { screen, took } = makeScreen([thing(1, 'button', 'Open menu')]);
  const pcm = [new ArrayBuffer(640)];

  let workerStep = 0;
  const agent = new JobAgent({
    screen,
    task: { ...job, fixes: { ...job.fixes, written: false, shown: false, domCheck: true, check: false, finds: false, more: false, pairs: false, sure: false } },
    note() {},
    recorded: () => pcm,
    isSplit: true,
    ask: async (parts) => {
      listenerCalls.push(parts);
      return 'Click "Open menu" now.';
    },
    askWorker: async (parts) => {
      workerCalls.push(parts);
      workerStep += 1;
      const built = question('Qwen/Qwen3.8-27B', parts, parts.sound ?? [], 16000);
      const hasAudio = built.messages.some((m) => Array.isArray(m.content) && m.content.some((c) => c.type === 'input_audio'));
      assert.equal(hasAudio, false, 'worker must NEVER receive input_audio in split mode');
      return workerStep === 1 ? 'Clicking Open menu.\n{"do": "click", "on": "A"}' : 'Finished.\n{"do": "done"}';
    },
  });

  await agent.said(false);
  assert.ok(listenerCalls.length >= 1, 'listener must transcribe spoken job in split mode even when fixes.written is false');
  assert.equal(workerCalls.length, 2);
  assert.equal(workerCalls[0].silent, true);
  assert.ok(workerCalls[0].after.at(-1).text.includes('Click "Open menu" now'), 'worker must receive the listener transcript');
  assert.ok(workerCalls[0].after.at(-1).text.includes('DOM locations: "Open menu" is in sight'), 'fixes.domCheck embeds structuredPageFacts into bare worker prompt');
  assert.equal(took.length, 1);
  assert.equal(took[0].on, 1);
});

test('list_loop.mjs (computer and practice tasks) routes audio transcription to listener and screenshot planning to worker in split mode', async () => {
  const listenerCalls = [];
  const workerCalls = [];
  const took = [];
  const screen = {
    prompt: '',
    heard() {},
    async controls() {
      return [{ name: 'Calendar', kind: 'app' }];
    },
    async take(step) {
      took.push(step);
      return true;
    },
  };

  const agent = new ListAgent({
    screen,
    task: computer,
    screenshot: () => 'data:image/jpeg;base64,SCREEN',
    note() {},
    recorded: () => [new ArrayBuffer(640)],
    isSplit: true,
    ask: async (parts) => {
      listenerCalls.push(parts);
      const hasImage = [...(parts.before ?? []), ...(parts.after ?? [])].some((c) => c?.type === 'image_url');
      assert.equal(hasImage, false, 'audio-only listener must NEVER receive screenshot images in list_loop split mode');
      return 'Open Calendar';
    },
    askWorker: async (parts) => {
      workerCalls.push(parts);
      assert.equal(parts.silent, true, 'worker must receive silent: true (no raw audio)');
      assert.ok((parts.after ?? []).some((c) => c?.text?.includes('Open Calendar')), 'worker must receive transcribed user request');
      return '<tool_call>\n{"name": "steps", "arguments": {"heard": "Open Calendar", "wish": "open Calendar", "not_meant": "", "steps": [{"open": "Calendar"}], "others": []}}\n</tool_call>';
    },
  });

  await agent.said(false);
  assert.equal(listenerCalls.length, 1, 'listener called once to transcribe audio');
  assert.equal(workerCalls.length, 1, 'worker called once with screenshot + text transcript');
  assert.equal(took.length, 1, 'planned step executed on screen');
});

test('Stop and speech_started abort BOTH in-flight worker and listener requests immediately with zero late DOM actions', async () => {
  const { screen, took } = makeScreen([thing(1, 'button', 'Submit')]);
  let workerSignal = null;
  let listenerSignal = null;

  const agent1 = new JobAgent({
    screen,
    task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } },
    note() {},
    recorded: () => [new ArrayBuffer(320)],
    isSplit: true,
    ask: async () => 'Click Submit',
    askWorker: (_parts, signal) =>
      new Promise((_resolve, reject) => {
        workerSignal = signal;
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
      }),
  });

  const p1 = agent1.typed('Click Submit');
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(workerSignal && !workerSignal.aborted);
  agent1.stop();
  assert.equal(workerSignal.aborted, true, 'Stop must abort worker AbortSignal synchronously');
  await p1;
  assert.equal(took.length, 0);

  const agent2 = new JobAgent({
    screen,
    task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } },
    note() {},
    recorded: () => [new ArrayBuffer(320)],
    isSplit: true,
    send() {},
    ask: (_parts, signal) =>
      new Promise((_resolve, reject) => {
        listenerSignal = signal;
        signal.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
      }),
    askWorker: async () => assert.fail('worker must not be called after listener abort'),
  });

  const p2 = agent2.said(false);
  await new Promise((r) => setTimeout(r, 20));
  assert.ok(listenerSignal && !listenerSignal.aborted);
  agent2.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 100 });
  assert.equal(listenerSignal.aborted, true, 'speech_started must abort listener AbortSignal synchronously');
  await p2;
  assert.equal(took.length, 0);
});

test('Session routes split worker requests to dedicated worker URL and model without disturbing listener transport', async () => {
  const OriginalFetch = globalThis.fetch;
  const fetchedUrls = [];
  try {
    globalThis.fetch = async (url, init) => {
      fetchedUrls.push({ url: String(url), body: JSON.parse(init.body) });
      return {
        ok: true,
        async json() {
          return { choices: [{ message: { content: 'Done.\n{"do":"done"}' } }] };
        },
      };
    };

    const { screen } = makeScreen([thing(1, 'button', 'OK')]);
    const session = new Session({
      run: { model: 'Qwen/Qwen3-ASR-1.7B', task: 'job' },
      worker: { server: 'http://localhost:8092', model: 'Qwen/Qwen3.8-27B' },
      task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } },
      screen,
      inSidePanel: false,
      screenshot: () => '',
      note() {},
      status() {},
      idle() {},
      isReplaced: () => false,
      onEnd() {},
    });

    await session.agent.typed('Click OK');
    assert.ok(fetchedUrls.some((f) => f.url.startsWith('http://localhost:8092/v1/chat/completions') && f.body.model === 'Qwen/Qwen3.8-27B'));
  } finally {
    globalThis.fetch = OriginalFetch;
  }
});

test('domCheckStep catches not_asked, takes_back, premature Submit, wrong scroll, and stays silent on descriptive "similar to" jobs', () => {
  const controls = [
    thing(1, 'checkbox', 'Apples', { now: 'not checked', out: '' }),
    thing(2, 'checkbox', 'Bananas', { now: 'checked', out: '' }),
    thing(3, 'checkbox', 'Carrots', { now: 'not checked', out: '' }),
    thing(4, 'button', 'Submit', { out: '' }),
  ];
  const jobText = 'Check Apples and Bananas, then click Submit.';

  assert.equal(domCheckStep(jobText, controls, { do: 'click', on: 3 })?.why, 'not_asked');
  assert.equal(domCheckStep(jobText, controls, { do: 'click', on: 2 })?.why, 'takes_back');
  assert.equal(domCheckStep(jobText, controls, { do: 'click', on: 4 })?.why, 'not_done');
  assert.equal(domCheckStep(jobText, controls, { do: 'click', on: 1 }), null);

  const scrolledControls = [
    thing(1, 'checkbox', 'Apples', { now: 'not checked', out: 'above' }),
    thing(2, 'checkbox', 'Bananas', { now: 'checked', out: '' }),
  ];
  assert.equal(domCheckStep(jobText, scrolledControls, { do: 'scroll', dy: 200 })?.why, 'scrolls_away');
  assert.equal(domCheckStep(jobText, scrolledControls, { do: 'scroll', dy: -200 }), null);

  const synonymControls = [
    thing(1, 'checkbox', 'Happy', { now: 'not checked' }),
    thing(2, 'checkbox', 'Joyful', { now: 'not checked' }),
    thing(3, 'button', 'Submit'),
  ];
  assert.equal(domCheckStep('Select words similar to happy and click Submit.', synonymControls, { do: 'click', on: 2 }), null);

  const facts = structuredPageFacts({ job: 'Open "Apples" and click Submit', controls: scrolledControls });
  assert.equal(facts.wanted[0].word, 'Apples');
  assert.equal(facts.wanted[0].where, 'further up');
});
