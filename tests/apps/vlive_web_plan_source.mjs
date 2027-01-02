// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import {
  attachActPlanSource,
  bindAgentPlanSource,
  bindStepPlanSource,
  extractLookPlanSource,
  installJobScreenPlanSource,
  interruptPlanSource,
  isConfirmSourceSame,
  isSamePlanSource,
  isSingleUseSource,
  readScreenPlanSource,
} from '../../apps/vlive/web/tasks/job/plan_source.mjs';
import { JobScreen, job } from '../../apps/vlive/web/tasks/job/task.mjs';

const TINY_PNG = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==';
const PART = { x: 0, y: 0, width: 640, height: 480 };

const IDENTICAL_CONTROLS = [
  { n: 0, kind: 'page', name: 'Order Checkout', now: '', value: '', of: '', x: 320, y: 240, w: 640, h: 480 },
  { n: 1, tag: 'A', kind: 'text field', name: 'Recipient', now: '', value: 'Ada', of: '', x: 200, y: 120, w: 180, h: 28 },
  { n: 2, tag: 'B', kind: 'button', name: 'Send order', now: '', value: '', of: '', x: 200, y: 220, w: 120, h: 32, asks: true },
];

const DESKTOP_CONTROLS = [
  { n: 0, kind: 'page', name: 'Travel Desk', now: '', value: '', of: '', x: 320, y: 240, w: 640, h: 480 },
  { n: 1, tag: 'A', kind: 'text field', name: 'City', now: 'empty', value: '', of: '', x: 200, y: 120, w: 180, h: 28, asks: true },
  { n: 2, tag: 'B', kind: 'button', name: 'Send order', now: '', value: '', of: '', x: 200, y: 220, w: 120, h: 32, sends: true },
];

async function withNodeJobScreenDom(fn) {
  const prevBitmap = globalThis.createImageBitmap;
  const prevFetch = globalThis.fetch;
  const prevDoc = globalThis.document;
  const prevTabCall = globalThis.tabCall;
  globalThis.createImageBitmap = async () => ({ width: 640, height: 480, close() {} });
  globalThis.fetch = async () => ({ blob: async () => new Blob([new Uint8Array([137, 80, 78, 71])]) });
  globalThis.document = {
    createElement: () => ({
      width: 640,
      height: 480,
      getContext: () => ({
        imageSmoothingQuality: 'high',
        fillStyle: '',
        strokeStyle: '',
        lineWidth: 1,
        font: '',
        textAlign: '',
        textBaseline: '',
        fillRect() {},
        drawImage() {},
        scale() {},
        strokeRect() {},
        fillText() {},
        beginPath() {},
        arc() {},
        fill() {},
        stroke() {},
        save() {},
        restore() {},
        measureText: () => ({ width: 8 }),
        getImageData: (_x, _y, w, h) => ({ data: new Uint8ClampedArray(w * h * 4) }),
      }),
      toDataURL: () => TINY_PNG,
    }),
  };
  try {
    return await fn();
  } finally {
    globalThis.createImageBitmap = prevBitmap;
    globalThis.fetch = prevFetch;
    globalThis.document = prevDoc;
    globalThis.tabCall = prevTabCall;
  }
}

test('plan_source helpers compare continuity vs rotating observation_id, extract look source, and attach act provenance', () => {
  assert.equal(typeof installJobScreenPlanSource, 'function');
  assert.equal(readScreenPlanSource({}), null);
  assert.equal(extractLookPlanSource({ picture: TINY_PNG, scale: 1, part: PART, controls: [] }), undefined);
  const desktopSrc = extractLookPlanSource({
    picture: TINY_PNG,
    scale: 1,
    part: PART,
    controls: [],
    observation_id: 'obs-1',
    captured_at_ns: 100,
    window_id: 'win-A',
    window_generation: 1,
    task_revision: 0,
  });
  assert.equal(desktopSrc.observationId, 'obs-1');
  assert.equal(desktopSrc.windowId, 'win-A');
  assert.equal(desktopSrc.windowGeneration, 1);
  assert.equal(desktopSrc.taskRevision, 0);
  assert.equal(desktopSrc.singleUse, true);

  // Same window/generation/taskRevision with rotating observation_id preserves continuity
  const rotatedSrc = extractLookPlanSource({
    observation_id: 'obs-2',
    captured_at_ns: 200,
    window_id: 'win-A',
    window_generation: 1,
    task_revision: 0,
  });
  assert.equal(isSamePlanSource(desktopSrc, rotatedSrc), true);
  assert.equal(
    isSamePlanSource(desktopSrc, { ...rotatedSrc, windowId: 'win-B' }),
    false,
  );
  assert.equal(
    isSamePlanSource(desktopSrc, { ...rotatedSrc, windowGeneration: 2 }),
    false,
  );
  assert.equal(
    isSamePlanSource(desktopSrc, { ...rotatedSrc, taskRevision: 1 }),
    false,
  );

  // attachActPlanSource attaches desktop fields only when desktop provenance exists
  assert.deepEqual(attachActPlanSource({ do: 'type', on: 1, text: 'Rome' }, undefined), { do: 'type', on: 1, text: 'Rome' });
  const decorated = attachActPlanSource({ do: 'type', on: 1, text: 'Rome' }, desktopSrc);
  assert.equal(decorated.observation_id, 'obs-1');
  assert.equal(decorated.window_id, 'win-A');
  assert.equal(decorated.window_generation, 1);
  assert.equal(decorated.task_revision, 0);
  assert.ok(typeof decorated.action_id === 'string' && decorated.action_id.length >= 1 && decorated.action_id.length <= 128);

  assert.deepEqual(readScreenPlanSource({ source: { surfaceId: 's1', revision: 3 } }), { surfaceId: 's1', revision: 3 });
  assert.equal(isSamePlanSource({ surfaceId: 'A', windowId: 101, revision: 1 }, { surfaceId: 'A', windowId: 101, revision: 1 }), true);
  assert.equal(isSamePlanSource({ surfaceId: 'A', windowId: 101, revision: 1 }, { surfaceId: 'B', windowId: 202, revision: 1 }), false);
  assert.equal(isSamePlanSource({ surfaceId: 'A', expired: true }, { surfaceId: 'A' }), false);
  assert.equal(isSingleUseSource({ singleUseObservation: true }, null), true);
  assert.equal(isSingleUseSource({}, { singleUse: true }), true);
  assert.equal(isSingleUseSource({}, { singleUse: false }), false);
  assert.equal(isConfirmSourceSame(IDENTICAL_CONTROLS), true);

  let interrupted = 0;
  interruptPlanSource({ interrupt: () => { interrupted += 1; } });
  assert.equal(interrupted, 1);
  assert.equal(typeof bindAgentPlanSource, 'function');
  assert.equal(typeof bindStepPlanSource, 'function');
});

test('Real JobScreen positive same-window rotating observation_id: held confirm + "yes" dispatches original obs-1 with 1 planner call (#13128)', async () => {
  await withNodeJobScreenDom(async () => {
    let obsSeq = 0;
    let interrupts = 0;
    let plannerCalls = 0;
    const actPayloads = [];
    const tabCall = async (method, arg) => {
      if (method === 'look') {
        obsSeq += 1;
        return {
          picture: TINY_PNG,
          scale: 1,
          part: PART,
          controls: DESKTOP_CONTROLS,
          observation_id: `obs-${obsSeq}`,
          captured_at_ns: obsSeq * 1_000_000,
          window_id: 'win-A',
          window_generation: 1,
          task_revision: 0,
        };
      }
      if (method === 'act') {
        actPayloads.push(arg);
        return { status: 'ok', reason: 'the page changed', result: 'the page changed: it now says "Rome"', over: true };
      }
      if (method === 'interrupt') {
        interrupts += 1;
        return {};
      }
      return {};
    };
    tabCall.interrupt = () => tabCall('interrupt');
    globalThis.tabCall = tabCall;

    const screen = new JobScreen();
    const agent = new Agent({
      screen,
      task: { ...job, fixes: { ...job.fixes, asks: true, submit: false, strictSend: false, pairs: false, sure: false } },
      recorded: () => [],
      send() {},
      note() {},
      end() {},
      ask: async (parts) => {
        const all = [...(parts.before ?? []), ...(parts.after ?? [])];
        const txt = all.filter((x) => x?.type === 'text').map((x) => x.text).join('\n');
        if (all.some((x) => x?.type === 'image_url') && txt.includes('The job:')) {
          plannerCalls += 1;
          return 'Type Rome.\n{"do":"type","on":"A","text":"Rome"}';
        }
        return 'yes';
      },
    });

    const hold = await agent.typed('Type Rome into City.');
    assert.ok(String(hold).toLowerCase().includes('say yes'));
    assert.equal(actPayloads.length, 0);

    await agent.typed('yes');
    assert.equal(plannerCalls, 1);
    assert.equal(actPayloads.length, 1);
    assert.equal(actPayloads[0].observation_id, 'obs-1');
    assert.equal(actPayloads[0].window_id, 'win-A');
    assert.equal(actPayloads[0].window_generation, 1);
    assert.equal(actPayloads[0].task_revision, 0);
    assert.ok(typeof actPayloads[0].action_id === 'string' && actPayloads[0].action_id.length >= 1);
    assert.equal(interrupts, 0);

    agent.stop();
    assert.equal(interrupts, 0);
  });
});

test('Real JobScreen Window-A -> identical Window-B TOCTOU blocks stale obs-1 and replans cleanly after provider stale_source (#13128)', async () => {
  await withNodeJobScreenDom(async () => {
    let obsSeq = 0;
    let winId = 'win-A';
    let plannerCalls = 0;
    let firstReplannedBlock = true;
    const actPayloads = [];
    const tabCall = async (method, arg) => {
      if (method === 'look') {
        obsSeq += 1;
        return {
          picture: TINY_PNG,
          scale: 1,
          part: PART,
          controls: DESKTOP_CONTROLS,
          observation_id: `obs-${obsSeq}`,
          captured_at_ns: obsSeq * 1_000_000,
          window_id: winId,
          window_generation: 1,
          task_revision: 0,
        };
      }
      if (method === 'act') {
        actPayloads.push({ winId, arg });
        if (firstReplannedBlock) {
          firstReplannedBlock = false;
          return { status: 'blocked', reason: 'stale_source', result: 'nothing was done: stale_source', over: false };
        }
        return { status: 'ok', reason: 'the page changed', result: 'the page changed', over: true };
      }
      return {};
    };
    tabCall.interrupt = () => {};
    globalThis.tabCall = tabCall;

    const screen = new JobScreen();
    const agent = new Agent({
      screen,
      task: { ...job, fixes: { ...job.fixes, asks: true, submit: false, strictSend: false, pairs: false, sure: false } },
      recorded: () => [],
      send() {},
      note() {},
      end() {},
      ask: async (parts) => {
        const all = [...(parts.before ?? []), ...(parts.after ?? [])];
        const txt = all.filter((x) => x?.type === 'text').map((x) => x.text).join('\n');
        if (all.some((x) => x?.type === 'image_url') && txt.includes('The job:')) {
          plannerCalls += 1;
          if (winId === 'win-A') return 'Press Send order.\n{"do":"click","on":"B"}';
          return plannerCalls <= 3 ? 'Scroll Window B.\n{"do":"scroll","dy":120}' : 'Done.\n{"do":"done"}';
        }
        return 'yes';
      },
    });

    const hold = await agent.typed('Send the order.');
    assert.ok(String(hold).toLowerCase().includes('say yes'));
    winId = 'win-B';
    await agent.typed('yes');
    agent.stop();

    assert.equal(actPayloads.some((p) => p.arg?.do === 'click'), false);
    assert.equal(actPayloads.some((p) => p.arg?.observation_id === 'obs-1'), false);
    assert.ok(plannerCalls >= 3);
  });
});

test('Real JobScreen browser act payload has 0 extra desktop keys, correction awaits tabCall.interrupt(), and stop() stays local', async () => {
  await withNodeJobScreenDom(async () => {
    const browserActs = [];
    globalThis.tabCall = async (method, arg) => {
      if (method === 'look') {
        return {
          picture: TINY_PNG,
          scale: 1,
          part: PART,
          controls: DESKTOP_CONTROLS.map((c) => ({ ...c, asks: false })),
        };
      }
      if (method === 'act') {
        browserActs.push(arg);
        return { result: 'the page changed: it now says "Rome"', over: true };
      }
      return {};
    };
    const browserScreen = new JobScreen();
    const browserAgent = new Agent({
      screen: browserScreen,
      task: { ...job, fixes: { ...job.fixes, asks: false, submit: false, strictSend: false, pairs: false, sure: false } },
      recorded: () => [],
      send() {},
      note() {},
      end() {},
      ask: async () => 'Type Rome.\n{"do":"type","on":"A","text":"Rome"}',
    });
    await browserAgent.typed('Type Rome into City.');
    browserAgent.stop();
    assert.equal(browserScreen.source, undefined);
    assert.deepEqual(browserActs[0], { do: 'type', on: 1, text: 'Rome' });

    let rev = 0;
    let obs = 0;
    let interruptCount = 0;
    const revSeenAtActs = [];
    const desktopCall = async (method, arg) => {
      if (method === 'interrupt') {
        await Promise.resolve();
        interruptCount += 1;
        rev += 1;
        return {};
      }
      if (method === 'look') {
        obs += 1;
        return {
          picture: TINY_PNG,
          scale: 1,
          part: PART,
          controls: DESKTOP_CONTROLS,
          observation_id: `obs-corr-${obs}`,
          captured_at_ns: obs * 1_000_000,
          window_id: 'win-A',
          window_generation: 1,
          task_revision: rev,
        };
      }
      if (method === 'act') {
        revSeenAtActs.push(arg.task_revision);
        return { status: 'ok', reason: 'changed', result: 'the page changed', over: true };
      }
      return {};
    };
    desktopCall.interrupt = () => desktopCall('interrupt');
    globalThis.tabCall = desktopCall;

    const dScreen = new JobScreen();
    let turnNum = 0;
    const dAgent = new Agent({
      screen: dScreen,
      task: { ...job, fixes: { ...job.fixes, talk: true, asks: true, submit: false, strictSend: false, pairs: false, sure: false } },
      recorded: () => [],
      send() {},
      note() {},
      end() {},
      ask: async (parts) => {
        if (parts?.tool) {
          return 'The speaker is talking to the person working on the web page. The speaker changes the request.\n<tool_call>\n{"name": "request", "arguments": {"kind": "change_request"}}\n</tool_call>';
        }
        if (parts?.begins === 'The job is now:') return 'Scroll down instead.';
        const all = [...(parts.before ?? []), ...(parts.after ?? [])];
        const txt = all.filter((x) => x?.type === 'text').map((x) => x.text).join('\n');
        if (all.some((x) => x?.type === 'image_url') && txt.includes('The job:')) {
          turnNum += 1;
          return turnNum === 1 ? 'Type Rome.\n{"do":"type","on":"A","text":"Rome"}' : 'Scroll.\n{"do":"scroll","dy":100}';
        }
        return 'not_yes';
      },
    });
    const held1 = await dAgent.typed('Type Rome into City.');
    assert.ok(String(held1).toLowerCase().includes('say yes'));
    assert.equal(interruptCount, 0);

    await dAgent.typed('No, scroll down instead.');
    assert.ok(interruptCount >= 1);
    assert.ok(revSeenAtActs.every((r) => r >= 1));
    const beforeStop = interruptCount;
    dAgent.stop();
    assert.equal(interruptCount, beforeStop);
  });
});

test('Window-A confirm -> identical-layout Window-B switch -> "yes" dispatches 0 stale clicks and replans with Window-B planSource (#13128)', async () => {
  let currentWin = 'A';
  let rev = 1;
  const dispatches = [];
  let plannerCalls = 0;

  const screen = {
    controls: IDENTICAL_CONTROLS,
    cells: [],
    get source() {
      return { observationId: `obs_${currentWin}_${rev}`, surfaceId: `surface:${currentWin}`, windowId: currentWin === 'A' ? 101 : 202, revision: rev };
    },
    heard() {},
    interrupt() { rev += 1; },
    look: async () => IDENTICAL_CONTROLS,
    shown: () => 'data:image/png;base64,AAAA',
    cutOut: () => 'data:image/png;base64,BBBB',
    wholePage: () => 'data:image/png;base64,CCCC',
    take: async (step, planSource) => {
      dispatches.push({ win: currentWin, step, planSource });
      return { over: false, result: 'the page changed' };
    },
  };

  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, asks: true, submit: false, pairs: false, sure: false } },
    recorded: () => [],
    send() {},
    note() {},
    end() {},
    ask: async (parts) => {
      const all = [...(parts.before ?? []), ...(parts.after ?? [])];
      const txt = all.filter((x) => x?.type === 'text').map((x) => x.text).join('\n');
      if (all.some((x) => x?.type === 'image_url') && txt.includes('The job:')) {
        plannerCalls += 1;
        if (currentWin === 'A') return 'Press Send order.\n{"do":"click","on":"B"}';
        return plannerCalls === 2 ? 'Type Grace.\n{"do":"type","on":"A","text":"Grace"}' : 'Done.\n{"do":"done"}';
      }
      return 'new';
    },
  });

  const end1 = await agent.typed('Send the order.');
  assert.ok(String(end1).toLowerCase().includes('say yes'));
  assert.equal(dispatches.length, 0);

  currentWin = 'B';
  rev += 1;
  await agent.typed('yes');
  agent.stop();

  assert.equal(dispatches.filter((d) => d.step?.do === 'click').length, 0);
  assert.ok(plannerCalls >= 2);
  assert.equal(dispatches[0]?.planSource?.surfaceId, 'surface:B');
});

test('screen.source === undefined preserves backward-compatible confirmation dispatch and calls screen.interrupt() on turn replacement', async () => {
  let interruptCalls = 0;
  let legacyDispatches = 0;
  const legacyScreen = {
    controls: IDENTICAL_CONTROLS,
    cells: [],
    heard() {},
    interrupt() { interruptCalls += 1; },
    look: async () => IDENTICAL_CONTROLS,
    shown: () => 'data:image/png;base64,AAAA',
    cutOut: () => 'data:image/png;base64,BBBB',
    wholePage: () => 'data:image/png;base64,CCCC',
    take: async (...args) => {
      assert.equal(args.length, 1, 'legacy screen without screen.source receives 1-arg screen.take(step)');
      legacyDispatches += 1;
      return { over: true, result: 'the page changed' };
    },
  };
  const agent = new Agent({
    screen: legacyScreen,
    task: { ...job, fixes: { ...job.fixes, asks: true, submit: false, pairs: false, sure: false } },
    recorded: () => [],
    send() {},
    note() {},
    end() {},
    ask: async () => 'Press Send order.\n{"do":"click","on":"B"}',
  });
  const askMsg = await agent.typed('Send the order.');
  assert.ok(String(askMsg).toLowerCase().includes('say yes'));
  await agent.typed('yes');
  assert.equal(legacyDispatches, 1);
  agent.newTurn();
  agent.stop();
  assert.ok(interruptCalls >= 1);
});

test('bindStepPlanSource.capture snapshots top-level & nested scope BEFORE awaiting planner and blocks stale dispatches pre-appendDispatch', async () => {
  for (const shape of ['direct', 'nested']) {
    for (const switchSurface of [false, true]) {
      const calls = [];
      const button = { id: 9, n: 1, tag: 'A', name: 'Next', kind: 'button', asks: false, now: '', value: '', x: 30, y: 40, w: 20, h: 15 };
      const screen = {
        surfaceKey: 'tab:1', docGeneration: 1, controls: [button], cells: [],
        heard() {}, async look() {}, shown: () => 'data:shown',
        async take(s) { calls.push([this.surfaceKey, this.docGeneration, s.on]); return { over: true, result: 'ok' }; },
      };
      if (shape === 'nested') screen.source = { surfaceKey: 'tab:1', docGeneration: 1 };
      let once = false;
      const a = new Agent({
        task: job, screen, recorded: () => [], note() {}, end() {}, send() {},
        async ask(p) {
          if (p.graphRole !== 'planner') return '';
          if (once) return '{"do":"done"}';
          once = true;
          if (switchSurface) {
            screen.surfaceKey = 'tab:2';
            screen.docGeneration = 2;
            if (shape === 'nested') screen.source = { surfaceKey: 'tab:2', docGeneration: 2 };
          }
          return '{"do":"click","on":"A"}';
        },
      });
      await a.typed('Next');
      if (switchSurface) {
        assert.deepEqual(calls, [], `${shape} mid-plan surface switch must dispatch 0 driver actions`);
        assert.deepEqual(a.executionGraph.dispatches(), [], `${shape} mid-plan surface switch must append 0 stale DispatchRecords`);
      } else {
        assert.deepEqual(calls, [['tab:1', 1, 1]]);
        assert.deepEqual(a.executionGraph.dispatches().map((d) => [d.surfaceKey, d.docGeneration]), [['tab:1', 1]]);
      }
    }
  }
});
