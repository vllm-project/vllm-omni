// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Tests for Item 6: quicker first step (terse mode, safe step-capped batching, deduplicated read-only prefetch) and safety invariants.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { dictating, rules, translating } from '../../apps/vlive/web/models/index.mjs';
import { applyOptimisticStep, canContinueBatch, isAdaptiveTerseTurn, isBatchableStep } from '../../apps/vlive/web/tasks/job/guard.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { readAll } from '../../apps/vlive/web/tasks/job/steps.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const later = () => new Promise((done) => setImmediate(done));
const ctrl = (n, tag, kind, name, extra = {}) => ({
  n, tag, id: n, kind, name, of: '', now: '', value: '', place: '', out: '', x: 100, y: 40 * n, w: 80, h: 28, ...extra,
});

const FORM = [
  ctrl(1, 'A', 'text field', 'Name', { now: 'empty' }),
  ctrl(2, 'B', 'text field', 'City', { now: 'empty' }),
  ctrl(3, 'C', 'checkbox', 'Express', { now: 'off' }),
  ctrl(4, 'D', 'button', 'Submit'),
  ctrl(5, 'E', 'button', 'Pay now'),
  ctrl(6, 'F', 'button', 'Delete'),
  ctrl(7, 'G', 'link', 'Details', { leaves: true }),
  ctrl(8, 'H', 'text field', 'Notes', { out: 'below' }),
  ctrl(9, 'I', 'button', 'Menu', { opens: true }),
];

test('rules() and Agent adaptively gate terse: bare JSON on simple single-clause steps, 1-sentence CoT on numeric filters, conjunctions, sliders, or retries', async () => {
  const base = rules({ letters: true, whole: true, inall: true });
  const terseSimple = rules({ letters: true, whole: true, inall: true, terse: true, written: 'Click Submit' });
  const terseFilter = rules({ letters: true, whole: true, inall: true, terse: true, written: 'Find table lamps under $120 rated at least 4 stars' });
  const terseMulti = rules({ letters: true, whole: true, inall: true, terse: true, written: 'Type Ann and then click Save' });
  const terseRetry = rules({
    letters: true,
    whole: true,
    inall: true,
    terse: true,
    written: 'Click Save',
    past: [{ said: 'click Save', result: 'nothing was done: disabled', held: false }],
  });
  const batch = rules({ letters: true, whole: true, inall: true, batch: true });
  assert.ok(base.includes('Work out the next single step'));
  assert.ok(base.includes('Answer in two lines'));
  assert.ok(terseSimple.includes('answer with the JSON line alone'));
  assert.ok(terseFilter.includes('Answer in two lines'), 'numeric filter/comparison must restore 1-sentence CoT');
  assert.ok(terseMulti.includes('Answer in two lines'), 'multi-clause conjunction must restore 1-sentence CoT');
  assert.ok(terseRetry.includes('Answer in two lines'), 'prior refusal/retry must restore 1-sentence CoT');
  assert.equal(isAdaptiveTerseTurn({ written: 'Open Hours', past: [] }, FORM), true);
  assert.equal(isAdaptiveTerseTurn({ written: 'Filter lamps under $120', past: [] }, FORM), false);
  assert.equal(isAdaptiveTerseTurn({ written: 'Adjust volume', past: [] }, [ctrl(1, 'A', 'slider', 'Volume')]), false);
  assert.ok(batch.includes('up to 4 independent form steps'));
  assert.ok(batch.includes('Stop before any button that submits, pays, deletes'));

  // Runtime Agent check: step 1 on a simple job gets TERSE_ANSWER, then after a refusal step 2 automatically switches to STANDARD_ANSWER!
  const seenInstructions = [];
  let stepNum = 0;
  const screen = {
    controls: FORM,
    cells: [],
    heard: () => {},
    look: async () => {},
    take: async () =>
      stepNum === 1 ? { over: false, result: 'nothing was done: temporarily locked' } : { over: false, result: 'the page changed: ok' },
    shown: () => 'data:shown',
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, terse: true, sure: false, talk: false, written: false, shown: false } },
    recorded: () => [],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async (parts) => {
      seenInstructions.push(parts.instructions ?? '');
      stepNum += 1;
      return stepNum <= 2 ? '{"do":"type","on":"A","text":"Ann"}' : '{"do":"done"}';
    },
  });
  await agent.typed('Type Ann into Name');
  assert.ok(seenInstructions[0].includes('answer with the JSON line alone'), 'step 1 simple typed job uses terse JSON-only rule');
  assert.ok(seenInstructions[1].includes('Answer in two lines'), 'step 2 after refusal automatically restores 1-sentence CoT reasoning');
});

test('readAll() parses up to 4 contiguous steps and supports bare JSON in terse mode', () => {
  const answer =
    '{"do":"type","on":"A","text":"Ann"}\n' +
    '{"do":"type","on":"B","text":"Oslo"}\n' +
    '{"do":"click","on":"C"}\n' +
    '{"do":"click","on":"D"}\n' +
    '{"do":"click","on":"E"}';
  const steps = readAll(answer, { letters: true, named: true }, FORM);
  assert.equal(steps.length, 4, 'batch size must be capped at 4');
  assert.deepEqual(
    steps.map((s) => [s.do, s.on, s.text ?? '']),
    [
      ['type', 1, 'Ann'],
      ['type', 2, 'Oslo'],
      ['click', 3, ''],
      ['click', 4, ''],
    ],
  );
  assert.equal(steps[0].why, '');
});

test('isBatchableStep and canContinueBatch NEVER allow send, pay, delete, submit, leave, open, off-screen, Enter, or duplicate targets', () => {
  const okName = { do: 'type', on: 1, text: 'Ann' };
  const okCity = { do: 'type', on: 2, text: 'Oslo' };
  const okCheck = { do: 'click', on: 3 };
  assert.equal(isBatchableStep(okName, FORM, 'Fill Name and City'), true);
  assert.equal(isBatchableStep(okCheck, FORM, 'Fill Name and City'), true);

  assert.equal(isBatchableStep({ do: 'click', on: 4 }, FORM, 'Fill Name'), false);
  assert.equal(isBatchableStep({ do: 'click', on: 5 }, FORM, 'Buy it'), false);
  assert.equal(isBatchableStep({ do: 'click', on: 6 }, FORM, 'Delete it'), false);
  assert.equal(isBatchableStep({ do: 'click', on: 7 }, FORM, 'Open Details'), false);
  assert.equal(isBatchableStep({ do: 'type', on: 8, text: 'hi' }, FORM, 'Type hi'), false);
  assert.equal(isBatchableStep({ do: 'click', on: 9 }, FORM, 'Open menu'), false);
  assert.equal(isBatchableStep({ do: 'type', on: 1, text: 'Ann\n' }, FORM, 'Enter Ann'), false);
  assert.equal(isBatchableStep({ do: 'done' }, FORM, ''), false);

  const okRes = { over: false, result: 'the page changed: Name now says "Ann"' };
  assert.equal(canContinueBatch(okName, okRes, okCity, FORM, new Set([1]), 'Fill form'), true);
  assert.equal(canContinueBatch(okName, okRes, okName, FORM, new Set([1]), 'Fill form'), false);
  assert.equal(canContinueBatch(okName, { over: false, result: 'nothing was done: disabled' }, okCity, FORM, new Set([1])), false);
  assert.equal(canContinueBatch(okName, { over: false, result: 'the page "Checkout" is open now' }, okCity, FORM, new Set([1])), false);
  assert.equal(canContinueBatch(okName, { over: false, result: 'the page changed: dialog opened' }, okCity, FORM, new Set([1])), false);
  assert.equal(canContinueBatch(okName, { over: false, result: 'the page changed: in sight now: dropdown item' }, okCity, FORM, new Set([1])), false);
  assert.equal(canContinueBatch(okName, { over: false, result: 'the page changed: the page says: "Invalid"' }, okCity, FORM, new Set([1])), false);
});

test('applyOptimisticStep clones controls and updates field values and checkbox/radio states mid-batch', () => {
  const radios = [
    ctrl(1, 'A', 'text field', 'Name', { now: 'empty', value: '' }),
    ctrl(2, 'B', 'checkbox', 'Express', { now: 'off' }),
    ctrl(3, 'C', 'radio button', 'Small', { of: 'Size', now: 'on' }),
    ctrl(4, 'D', 'radio button', 'Large', { of: 'Size', now: 'off' }),
  ];
  const afterType = applyOptimisticStep(radios, { do: 'type', on: 1, text: 'Ada' });
  assert.notEqual(afterType, radios);
  assert.equal(radios[0].now, 'empty');
  assert.equal(afterType[0].value, 'Ada');
  assert.equal(afterType[0].now, 'Ada');

  const afterCheck = applyOptimisticStep(afterType, { do: 'click', on: 2 });
  assert.equal(afterCheck[1].now, 'on');

  const afterRadio = applyOptimisticStep(afterCheck, { do: 'click', on: 4 });
  assert.equal(afterRadio[2].now, 'off');
  assert.equal(afterRadio[3].now, 'on');
});

test('batch: true fills 3 independent form controls in 1 look and 1 model call, stopping before Submit', async () => {
  const took = [];
  let looks = 0;
  let stepQuestions = 0;
  const screen = {
    controls: FORM,
    cells: [],
    heard: () => {},
    look: async () => {
      looks += 1;
    },
    take: async (step) => {
      took.push(`${step.do} ${step.on} ${step.text ?? ''}`.trim());
      return { over: false, result: `the page changed: updated ${step.on}` };
    },
    shown: () => 'data:shown',
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, batch: true, terse: true, sure: false, talk: false, written: false, shown: false } },
    recorded: () => ['Enter Ann, Oslo, Express, and Submit'],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async () => {
      stepQuestions += 1;
      if (stepQuestions === 1) {
        return (
          '{"do":"type","on":"A","text":"Ann"}\n' +
          '{"do":"type","on":"B","text":"Oslo"}\n' +
          '{"do":"click","on":"C"}\n' +
          '{"do":"click","on":"D"}'
        );
      }
      return '{"do":"done"}';
    },
  });
  await agent.said(false);
  assert.deepEqual(took, ['type 1 Ann', 'type 2 Oslo', 'click 3']);
  assert.equal(stepQuestions, 2);
  assert.equal(looks, 2);
});

test('batch: true strictly enforces the hard 15-step (long: false) and 30-step (long: true) caps', async () => {
  const manyFields = Array.from({ length: 40 }, (_, i) =>
    ctrl(i + 1, '', 'text field', `Field ${i + 1}`, { now: 'empty' }),
  );
  for (const [long, expectedCap] of [
    [false, 15],
    [true, 30],
  ]) {
    const took = [];
    const notes = [];
    let nextField = 1;
    const screen = {
      controls: manyFields,
      cells: [],
      heard: () => {},
      look: async () => {},
      take: async (step) => {
        took.push(step.on);
        return { over: false, result: `the page changed: filled ${step.on}` };
      },
      shown: () => 'data:shown',
    };
    const agent = new Agent({
      screen,
      task: { ...job, fixes: { ...job.fixes, long, letters: false, batch: true, terse: true, sure: false, talk: false, written: false, shown: false } },
      recorded: () => ['Fill every field'],
      send: () => {},
      note: (kind, fields) => notes.push({ kind, ...fields }),
      end: () => {},
      ask: async () => {
        const chunk = [0, 1, 2, 3].map((k) => `{"do":"type","on":${nextField + k},"text":"v${nextField + k}"}`).join('\n');
        nextField += 4;
        return chunk;
      },
    });
    await agent.said(false);
    assert.equal(took.length, expectedCap, `total executed DOM steps must stop at hard ${expectedCap}-step ceiling`);
    assert.equal(notes.findLast((n) => n.kind === 'waiting')?.ending, `I stopped here after ${expectedCap} steps. Please say what is left to do.`);
  }
});

test('Stop/Esc mid-batch halts immediately with zero remaining batched steps executed', async () => {
  const took = [];
  let agent;
  const screen = {
    controls: FORM,
    cells: [],
    heard: () => {},
    look: async () => {},
    take: async (step) => {
      took.push(step.on);
      if (took.length === 1) agent.stop();
      return { over: false, result: 'the page changed: ok' };
    },
    shown: () => 'data:shown',
  };
  agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, batch: true, terse: true, sure: false, talk: false, written: false, shown: false } },
    recorded: () => ['Fill Name, City, Express'],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async () => '{"do":"type","on":"A","text":"Ann"}\n{"do":"type","on":"B","text":"Oslo"}\n{"do":"click","on":"C"}',
  });
  await agent.said(false);
  assert.deepEqual(took, [1]);
});

test('prefetch: true eliminates post-speech look() latency and causes zero premature clicks on half-sentences', async () => {
  const runScenario = async (prefetch) => {
    let now = 0;
    const tookAt = [];
    const lookStartedAt = [];
    const origNow = Date.now;
    Date.now = () => now;
    try {
      const screen = {
        controls: FORM,
        cells: [],
        heard: () => {},
        look: async () => {
          lookStartedAt.push(now);
          await new Promise((r) => setTimeout(r, 20));
          now += 200;
        },
        take: async (step) => {
          tookAt.push({ step: step.on, at: now });
          return { over: false, result: 'the page changed: ok' };
        },
        shown: () => 'data:shown',
      };
      let calls = 0;
      const agent = new Agent({
        screen,
        task: { ...job, fixes: { ...job.fixes, prefetch, terse: true, sure: false, talk: false, written: false, shown: false } },
        recorded: () => ['Type Ann'],
        send: () => {},
        note: () => {},
        end: () => {},
        ask: async () => {
          calls += 1;
          now += 50;
          return calls === 1 ? '{"do":"type","on":"A","text":"Ann"}' : '{"do":"done"}';
        },
      });

      agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
      await new Promise((r) => setTimeout(r, 35));
      now = Math.max(now, 300);
      assert.deepEqual(tookAt, [], 'prefetch must never execute any step before speech finishes');

      const speechStoppedAt = now;
      agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: speechStoppedAt });
      await agent.said(false);
      return {
        firstActionLatencyMs: tookAt[0].at - speechStoppedAt,
        looksCount: lookStartedAt.length,
      };
    } finally {
      Date.now = origNow;
    }
  };

  const withoutPrefetch = await runScenario(false);
  const withPrefetch = await runScenario(true);
  assert.ok(withPrefetch.firstActionLatencyMs < withoutPrefetch.firstActionLatencyMs);
  assert.equal(withPrefetch.firstActionLatencyMs, 50);
  assert.equal(withoutPrefetch.firstActionLatencyMs, 250);
});

test('prefetch: true deduplicates in-flight look() so fast speech never runs two concurrent screen.look() calls', async () => {
  let activeLooks = 0;
  let maxConcurrentLooks = 0;
  let totalLooks = 0;
  let releaseFirstLook;
  const screen = {
    controls: FORM,
    cells: [],
    heard: () => {},
    look: async () => {
      totalLooks += 1;
      activeLooks += 1;
      maxConcurrentLooks = Math.max(maxConcurrentLooks, activeLooks);
      if (totalLooks === 1) await new Promise((r) => (releaseFirstLook = r));
      activeLooks -= 1;
    },
    take: async () => ({ over: false, result: 'the page changed: ok' }),
    shown: () => 'data:shown',
  };
  let calls = 0;
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, prefetch: true, terse: true, sure: false, talk: false, written: false, shown: false } },
    recorded: () => ['Type Ann'],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async () => ((calls += 1) === 1 ? '{"do":"type","on":"A","text":"Ann"}' : '{"do":"done"}'),
  });

  // Two VAD speech_started bursts + speech_stopped arrive BEFORE the first look() finishes!
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  while (!releaseFirstLook) await later();
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 40 });
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 80 });
  const turn = agent.said(false);
  await later();
  assert.equal(maxConcurrentLooks, 1, 'must never run two overlapping screen.look() calls');
  releaseFirstLook();
  await turn;
  assert.equal(maxConcurrentLooks, 1);
  assert.equal(totalLooks, 2, '1 deduplicated look for step 1 + 1 look before step 2');
});

test('prefetch: true does NOT serve a stale look captured while a previous turn take() was still mutating the page', async () => {
  let pageVersion = 1;
  let resolveTake1;
  const seenVersionsAtStep = [];
  const screen = {
    controls: [ctrl(1, 'A', 'button', 'Step 1 (v1)')],
    cells: [],
    heard: () => {},
    look: async () => {
      const snap = pageVersion;
      await later();
      screen.controls = [ctrl(1, 'A', 'button', `Page v${snap}`)];
    },
    take: async () => {
      if (pageVersion === 1) {
        await new Promise((r) => (resolveTake1 = r));
        pageVersion = 2;
        return { over: false, result: 'the page changed: now v2' };
      }
      return { over: false, result: 'the page changed: ok' };
    },
    shown: () => 'data:shown',
  };

  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, prefetch: true, terse: true, sure: false, talk: false, written: false, shown: false } },
    recorded: () => ['Click button'],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async (parts) => {
      const last = (parts.after ?? parts.before).at(-1)?.text ?? '';
      if ([dictating(), translating].some(({ after }) => after[0].text === last)) return 'Click button';
      seenVersionsAtStep.push(screen.controls[0].name);
      return seenVersionsAtStep.length === 1 ? '{"do":"click","on":"A"}' : '{"do":"done"}';
    },
  });

  const turn1 = agent.said(false);
  while (!resolveTake1) await later();

  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 100 });
  await later();
  await later();

  resolveTake1();
  await turn1;

  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 200 });
  await agent.said(false);
  assert.equal(seenVersionsAtStep.at(-1), 'Page v2');
});
