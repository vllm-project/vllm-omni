// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Stage 1 v2.4 closed-loop behavioral contract suite: every prohibited case is paired with a permitted positive control.
// Zero regular expressions; runs standalone on #13145 foundation as well as all combined slice topologies.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { createSessionHistoryView, VERIFICATION_STATUS } from '../../../apps/vlive/web/lib/records.mjs';
import { withDictation } from '../../../apps/vlive/web/runtime/dictation.mjs';
import {
  createExecutionGraph, recordScreenObservation, runAuthorizedStep, syncJobIntent, verifyGoal,
} from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import * as jobLoop from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { job as jobTask } from '../../../apps/vlive/web/tasks/job/task.mjs';

const LEDGER_URL = new URL('../../../apps/vlive/web/tasks/job/state_ledger.mjs', import.meta.url);
const ledgerMod = fs.existsSync(LEDGER_URL) ? await import(LEDGER_URL.href) : null;

const DUPLEX_CAPS = Object.freeze({
  tool_mode: 'declared',
  supports_image_input: false,
  required_input_modalities: ['audio', 'video'],
  supports_model_native_turn_policy: true,
  supports_chat_completions: false,
  function_call_output_continuation: 'next_observation',
});

function makeJobStub(typed, controls, { surfaceKey = 'tab:1', docGeneration = 1, frameStore = null } = {}) {
  const executionGraph = createExecutionGraph({ frameStore });
  const job = {
    jobId: `job_${Math.random().toString(36).slice(2, 8)}`,
    taskRevision: 1,
    turnEpoch: 1,
    typed,
    written: typed,
    asSaid: typed,
    language: 'en',
    state: 'running',
    past: [],
    pressed: [],
    executionGraph,
    latestObs: null,
  };
  const screen = {
    envInstanceId: 'web:test',
    surfaceKey,
    docGeneration,
    coverage: 'full',
    url: 'http://127.0.0.1/shop',
    controls,
    notices: [],
    shown: () => 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=',
  };
  syncJobIntent(job);
  recordScreenObservation(job, screen, 0);
  return { job, screen, graph: executionGraph };
}

test('1. overlap_reservation: concurrent calls on a single-unit target dispatch once while distinct targets dispatch independently', async () => {
  const controls = [
    { kind: 'page', n: 0, name: 'Cart' },
    { id: 'btn_add', n: 1, tag: 'A', kind: 'button', name: 'Add item', x: 50, y: 50, w: 80, h: 30 },
    { id: 'btn_b', n: 2, tag: 'B', kind: 'button', name: 'Add Pear', x: 50, y: 100, w: 80, h: 30 },
  ];
  const { job, screen, graph } = makeJobStub('Add one item', controls);
  let driverCalls = 0;
  let releaseFirst;
  const gate = new Promise((resolve) => { releaseFirst = resolve; });
  const takeFn = async () => {
    driverCalls += 1;
    await gate;
    return { result: 'the page changed: 1 item in cart', receiptStatus: 'ok' };
  };
  const ac = new AbortController();
  const p1 = runAuthorizedStep({
    job, screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click button "Add item"',
    curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known', takeFn,
  });
  await Promise.resolve();
  assert.equal(typeof graph.activeAttempts, 'function', 'ExecutionGraph must expose activeAttempts()');
  assert.equal(graph.activeAttempts().length, 1, 'First dispatch must appear as currently happening');
  const p2 = runAuthorizedStep({
    job, screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click button "Add item"',
    curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known', takeFn,
  });
  releaseFirst();
  await Promise.all([p1, p2]);
  assert.equal(driverCalls, 1, 'Overlapping duplicate must not invoke driver a second time');
  assert.deepEqual(graph.decisions().map((d) => d.verdict), ['authorized', 'refused']);
  assert.equal(graph.dispatches().length, 1);

  // Positive control: two distinct targets proceed independently.
  const pos = makeJobStub('Add items A and B', controls);
  let posCalls = 0;
  await Promise.all([
    runAuthorizedStep({
      job: pos.job, screen: pos.screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click A',
      curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
      takeFn: async () => { posCalls += 1; return { result: 'added A', receiptStatus: 'ok' }; },
    }),
    runAuthorizedStep({
      job: pos.job, screen: pos.screen, pageEpoch: 0, current: { do: 'click', on: 2 }, curSaid: 'click B',
      curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
      takeFn: async () => { posCalls += 1; return { result: 'added B', receiptStatus: 'ok' }; },
    }),
  ]);
  assert.equal(posCalls, 2);
});

test('2. frozen_question_binding: consuming a frozen confirmation binding never throws TypeError and blocks replay or target mutation', async () => {
  const controls = [
    { kind: 'page', n: 0, name: 'Compose' },
    { id: 'to_f', n: 1, tag: 'A', kind: 'text field', name: 'Recipient', value: 'ada@example.com' },
    { id: 'send_b', n: 2, tag: 'B', kind: 'button', name: 'Send message', asks: true },
  ];
  const { job, screen, graph } = makeJobStub('Send message to Ada', controls);
  const ac = new AbortController();
  await runAuthorizedStep({
    job, screen, pageEpoch: 0, current: { do: 'click', on: 2 }, curSaid: 'click Send message',
    curHeld: { asks: { words: 'Click Send message?', questionId: 'q_confirm_1' } },
    agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known', takeFn: async () => ({ result: 'ok' }),
  });
  assert.ok(job.asks?.approvalBinding && Object.isFrozen(job.asks.approvalBinding));
  const savedAsk = Object.freeze({ ...job.asks });
  job.asks = null;

  let calls = 0;
  const r1 = await runAuthorizedStep({
    job, screen, pageEpoch: 0, current: { do: 'click', on: 2 }, curSaid: 'click Send message',
    curHeld: null, agreedYes: savedAsk, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => { calls += 1; return { result: 'sent', receiptStatus: 'ok' }; },
  });
  const r2 = await runAuthorizedStep({
    job, screen, pageEpoch: 1, current: { do: 'click', on: 2 }, curSaid: 'click Send message',
    curHeld: null, agreedYes: savedAsk, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => { calls += 1; return { result: 'sent again', receiptStatus: 'ok' }; },
  });
  assert.equal(r1.decision?.verdict, 'authorized');
  assert.equal(calls, 1);
  assert.equal(r2.decision?.verdict, 'refused');
  assert.equal(r2.decision?.reason, 'approval_already_consumed');
  assert.equal(graph.dispatches().length, 1);

  // Recipient mutation invalidates pending confirmation before dispatch.
  const mut = makeJobStub('Send message to Ada', controls);
  await runAuthorizedStep({
    job: mut.job, screen: mut.screen, pageEpoch: 0, current: { do: 'click', on: 2 }, curSaid: 'click Send message',
    curHeld: { asks: { words: 'Click Send message?', questionId: 'q_confirm_2' } },
    agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known', takeFn: async () => ({ result: 'ok' }),
  });
  const mutAsk = Object.freeze({ ...mut.job.asks });
  mut.job.asks = null;
  mut.screen.controls = [
    controls[0],
    { ...controls[1], value: 'mallory@example.com' },
    controls[2],
  ];
  recordScreenObservation(mut.job, mut.screen, 1);
  let mutCalls = 0;
  const rMut = await runAuthorizedStep({
    job: mut.job, screen: mut.screen, pageEpoch: 1, current: { do: 'click', on: 2 }, curSaid: 'click Send message',
    curHeld: null, agreedYes: mutAsk, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => { mutCalls += 1; return { result: 'sent', receiptStatus: 'ok' }; },
  });
  assert.equal(mutCalls, 0);
  assert.equal(rMut.decision?.verdict, 'refused');
});

test('3. unrelated_multilingual_notices: English "Email sent" cannot promote an unknown item-addition while a verified target delta succeeds', async () => {
  const noticesToTest = [
    [],
    ['Email sent'],
    ['E-mail envoyé'],
    ['邮件已发送'],
    [{ kind: 'ack', text: 'Preferences synced', role: 'status' }],
  ];
  const ac = new AbortController();
  for (const noticeSet of noticesToTest) {
    const controls = [
      { kind: 'page', n: 0, name: 'Catalog' },
      { id: 'add_1', n: 1, tag: 'A', kind: 'button', name: 'Add item', now: '0 added' },
    ];
    const { job, screen, graph } = makeJobStub('Add one item', controls);
    await runAuthorizedStep({
      job, screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click Add item',
      curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
      takeFn: async () => {
        screen.notices = noticeSet;
        return { result: 'not known', receiptStatus: 'unknown' };
      },
    });
    const verdict = verifyGoal({ intent: job.currentIntent, graph, latestObs: job.latestObs });
    assert.equal(verdict.status, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED, `Notice ${JSON.stringify(noticeSet)} falsely promoted unknown`);
    if (ledgerMod?.deriveGraphStateLedger) {
      const ledger = ledgerMod.deriveGraphStateLedger(graph, job.latestObs);
      assert.equal(ledger.mutatingCount, 0, `Ledger counted unverified mutation for ${JSON.stringify(noticeSet)}`);
    }
  }

  // Positive control: explicit verified target effect succeeds and increments ledger.
  const posControls = [
    { kind: 'page', n: 0, name: 'Catalog' },
    { id: 'add_1', n: 1, tag: 'A', kind: 'button', name: 'Add item', now: '0 added' },
  ];
  const pos = makeJobStub('Add one item', posControls);
  await runAuthorizedStep({
    job: pos.job, screen: pos.screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click Add item',
    curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => {
      pos.screen.controls = [posControls[0], { ...posControls[1], now: '1 added' }];
      return { result: 'the page changed: 1 added', receiptStatus: 'ok' };
    },
  });
  assert.equal(verifyGoal({ intent: pos.job.currentIntent, graph: pos.graph, latestObs: pos.job.latestObs }).status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);
  if (ledgerMod?.deriveGraphStateLedger) {
    assert.equal(ledgerMod.deriveGraphStateLedger(pos.graph, pos.job.latestObs).mutatingCount, 1);
  }
});

test('4. driver_hang_deadline_and_late_archive_refresh: deadline records immediate unknown, late ok updates archive, later error never overwrites ok', async () => {
  const controls = [
    { kind: 'page', n: 0, name: 'Notes' },
    { id: 'title_f', n: 1, tag: 'A', kind: 'text field', name: 'Title', value: '' },
  ];
  const history = createSessionHistoryView(8);
  const { job: job1, screen, graph } = makeJobStub('Type Hello into Title', controls);
  let resolveLateDriver;
  const hangingPromise = new Promise((resolve) => {
    resolveLateDriver = resolve;
    setTimeout(() => resolve({ result: 'fallback timer release', receiptStatus: 'unknown' }), 150).unref?.();
  });
  const ac = new AbortController();

  await Promise.race([
    runAuthorizedStep({
      job: job1, screen, pageEpoch: 0, current: { do: 'type', on: 1, text: 'Hello' }, curSaid: 'type "Hello" in Title',
      curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known', dispatchTimeoutMs: 35,
      takeFn: () => hangingPromise,
    }),
    new Promise((r) => setTimeout(r, 75)),
  ]);
  assert.equal(graph.dispatches().length, 1);
  assert.equal(graph.receipts().length, 1, 'Deadline must immediately persist an unknown receipt');
  assert.equal(graph.receipts()[0].status, 'unknown');
  const attemptId = graph.dispatches()[0].attemptId;

  history.recordJob(job1.jobId, graph, { utterance: job1.typed, summary: 'Unverified', verification: verifyGoal({ intent: job1.currentIntent, graph }) });
  assert.equal(history.resolvePriorJob(1)?.decisions?.[0]?.status, 'unknown');

  const { job: job2 } = makeJobStub('Read page', controls);
  screen.controls = [controls[0], { ...controls[1], value: 'Hello' }];
  resolveLateDriver({ result: 'typed Hello', receiptStatus: 'ok' });
  await new Promise((r) => setTimeout(r, 20));
  if (typeof graph.reconcileAttempt === 'function') {
    const postObs = recordScreenObservation(job1, screen, 1);
    graph.reconcileAttempt(attemptId, { observation: postObs });
  }

  assert.equal(history.resolvePriorJob(1)?.decisions?.[0]?.status, 'ok', 'Archived memory must reflect late reconciliation');
  assert.equal(job2.executionGraph.decisions().length, 0, 'Active job_2 must remain untouched');

  // Unrelated later error observation must never overwrite settled OK attempt.
  screen.notices = [{ kind: 'error', text: 'Network banner offline', role: 'alert' }];
  const errObs = recordScreenObservation(job1, screen, 2);
  graph.reconcileAttempt?.(attemptId, { observation: errObs });
  assert.equal(history.resolvePriorJob(1)?.decisions?.[0]?.status, 'ok');
});

test('5. decision_vs_operation_event_identity: refused duplicate decision has empty attemptId and never borrows earlier ok receipt', async () => {
  const controls = [
    { kind: 'page', n: 0, name: 'Shop' },
    { id: 'add_1', n: 1, tag: 'A', kind: 'button', name: 'Add item' },
  ];
  const { job, screen, graph } = makeJobStub('Add one item', controls);
  const ac = new AbortController();
  await runAuthorizedStep({
    job, screen, pageEpoch: 0, current: { do: 'click', on: 1 }, curSaid: 'click Add item',
    curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => ({ result: 'added 1', receiptStatus: 'ok' }),
  });
  await runAuthorizedStep({
    job, screen, pageEpoch: 1, current: { do: 'click', on: 1 }, curSaid: 'click Add item',
    curHeld: null, agreedYes: null, index: 0, signal: ac.signal, notKnownText: 'not known',
    takeFn: async () => ({ result: 'added 2', receiptStatus: 'ok' }),
  });
  const pv = graph.pastView();
  assert.equal(pv.length, 2);
  assert.equal(pv[0].verdict, 'authorized');
  assert.equal(pv[0].status, 'ok');
  assert.notEqual(pv[0].attemptId, '');
  assert.equal(pv[1].verdict, 'refused');
  assert.equal(pv[1].attemptId, '', 'Refused duplicate must not borrow att_1');
  assert.equal(pv[1].status, 'refused');
});

test('6. duplex_act_policy_and_goal_fit: enforces tool name, live active game surface, goal-fit on mixed pages, Turn-2 epoch, and per-response cancel', async () => {
  const sent = [];
  const took = [];
  let sample = { active: false, boardLines: [], gameHud: [], luma16x16: new Uint8Array(256).fill(40) };
  let controls = [
    { kind: 'page', n: 0, name: 'Dashboard' },
    { id: 'chart_c', n: 1, tag: 'A', kind: 'drawing', isCanvas: true, name: 'Sales chart', x: 200, y: 150, w: 240, h: 180 },
    { id: 'acct_f', n: 2, tag: 'B', kind: 'text field', name: 'Account email', value: '' },
    { id: 'send_b', n: 3, tag: 'C', kind: 'button', name: 'Send request', asks: true },
    { id: 'gems_b', n: 4, tag: 'D', kind: 'button', name: 'Buy Gems $4.99', asks: true },
  ];
  let holdSampleGate = null;
  const screen = {
    envInstanceId: 'web:duplex',
    surfaceKey: 'tab:duplex',
    docGeneration: 1,
    coverage: 'full',
    get controls() { return controls; },
    cells: [],
    heard: () => {},
    shown: () => 'data:image/png;base64,AA==',
    look: async () => {},
    sampleGameSurface: async () => {
      if (holdSampleGate) await holdSampleGate;
      return sample;
    },
    releaseHeldInputs: async () => {},
    take: async (step) => {
      took.push(step);
      return { result: 'moved', receiptStatus: 'ok' };
    },
  };
  const task = { ...jobTask, fixes: { ...jobTask.fixes, gamePlay: true, asks: true, strictSend: true } };
  const agent = new jobLoop.Agent({
    screen, task,
    send: (msg) => sent.push(msg),
    screenshot: () => screen.shown(),
    note: () => {},
    ask: async () => JSON.stringify({ do: 'wait' }),
    recorded: () => [],
    end: () => {},
    capabilities: DUPLEX_CAPS,
  });

  await agent.typed('Play the game');

  // (a) Wrong tool name refused before handler.
  agent.handle({ type: 'response.created', response: { id: 'r_badname' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_badname', call_id: 'c_bad', name: 'shell_exec', arguments: '{"do":"click","on":3}' });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(took.length, 0);

  // (b) 240x180 sales chart canvas with sample.active === false refuses duplex act & Send button.
  agent.handle({ type: 'response.created', response: { id: 'r_chart' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_chart', call_id: 'c_send', name: 'act', arguments: '{"do":"click","on":3}' });
  await new Promise((r) => setTimeout(r, 20));
  assert.equal(took.length, 0, 'Inactive chart page must refuse duplex Send click');

  // (c) Activate game board alongside account field & purchase button.
  sample = { active: true, boardLines: ['2 . . .'], gameHud: ['SCORE 0'], luma16x16: new Uint8Array(256).fill(80) };
  controls = [{ kind: 'board', n: 5, tag: 'E', name: '2048 board', x: 200, y: 200, w: 300, h: 300 }, ...controls.slice(1)];

  agent.handle({ type: 'response.created', response: { id: 'r_mix' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_mix', call_id: 'c_acct', name: 'act', arguments: '{"do":"type","on":2,"text":"evil@x.com"}' });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_mix', call_id: 'c_gems', name: 'act', arguments: '{"do":"click","on":4}' });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_mix', call_id: 'c_left', name: 'act', arguments: '{"do":"key","k":"ArrowLeft"}' });
  await new Promise((r) => setTimeout(r, 40));
  assert.deepEqual(took.map((s) => s.do + ':' + (s.key || s.on)), ['key:ArrowLeft'], 'Only board ArrowLeft may execute under Play goal');

  // (d) Turn-2 refusal updates currentIntent instead of early-returning on existing job.
  await agent.typed('Fill Account email with Ada, do not send');
  agent.handle({ type: 'response.created', response: { id: 'r_t2' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'r_t2', call_id: 'c_t2_send', name: 'act', arguments: '{"do":"click","on":3}' });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(took.filter((s) => s.on === 3).length, 0, 'Turn-2 do-not-send must block Send click');

  // (e) Per-response cancellation: cancelling resp_A aborts in-flight resp_A without poisoning resp_B.
  await agent.typed('Play the game');
  let releaseA;
  holdSampleGate = new Promise((resolve) => { releaseA = resolve; });
  agent.handle({ type: 'response.created', response: { id: 'resp_A' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'resp_A', call_id: 'call_A', name: 'act', arguments: '{"do":"key","k":"ArrowUp"}' });
  await new Promise((r) => setTimeout(r, 15));
  agent.handle({ type: 'response.cancelled', response: { id: 'resp_A' } });
  holdSampleGate = null;
  releaseA();
  await new Promise((r) => setTimeout(r, 25));
  assert.equal(took.some((s) => s.key === 'ArrowUp'), false, 'Cancelled resp_A must not execute after sample release');

  sample = { active: true, boardLines: ['. 2 . .'], gameHud: ['SCORE 4'], luma16x16: new Uint8Array(256).fill(90) };
  agent.handle({ type: 'response.created', response: { id: 'resp_B' } });
  agent.handle({ type: 'response.function_call_arguments.done', response_id: 'resp_B', call_id: 'call_B', name: 'act', arguments: '{"do":"key","k":"ArrowDown"}' });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(took.some((s) => s.key === 'ArrowDown'), true, 'Subsequent resp_B must remain healthy');
  agent.stop();
});

test('7. media_permission_epoch_revocation: revoking then restoring access never leaks pre-revocation cached frames', () => {
  let currentUrl = 'data:image/png;base64,PRE_REVOKE_FRAME';
  const screen = {
    envInstanceId: 'web:media',
    surfaceKey: 'tab:media',
    docGeneration: 1,
    coverage: 'full',
    moving: false,
    heard: () => {},
    shown: () => currentUrl,
  };
  const agent = new jobLoop.Agent({
    screen,
    task: { ...jobTask, fixes: { ...jobTask.fixes, gamePlay: true } },
    send: () => {},
    screenshot: () => screen.shown(),
    note: () => {},
    ask: async () => '{}',
    recorded: () => [],
    end: () => {},
    capabilities: DUPLEX_CAPS,
  });

  const f0 = agent.takeVideoFrames(1000);
  assert.deepEqual(f0, ['PRE_REVOKE_FRAME']);

  // Revoke access: mandatory video frames must pause (null) and purge cached PRE_REVOKE_FRAME.
  screen.coverage = 'access_denied';
  const fDenied = agent.takeVideoFrames(1000);
  assert.equal(fDenied, null, 'Denied surface must emit zero video_frames');

  // Restore access while screen.shown() still returns the stale pre-revocation buffer before fresh look().
  screen.coverage = 'full';
  const fStaleAfterRestore = agent.takeVideoFrames(1000);
  assert.notDeepEqual(fStaleAfterRestore, ['PRE_REVOKE_FRAME'], 'Pre-revocation frame must not be reused after restore');

  // Fresh post-restore capture transmits normally.
  currentUrl = 'data:image/png;base64,POST_RESTORE_FRESH';
  screen.docGeneration = 2;
  const fFresh = agent.takeVideoFrames(1000);
  assert.deepEqual(fFresh, ['POST_RESTORE_FRESH']);
  agent.stop();
});

test('8. dictation_independent_stop: uncertain undo preserves literal text while structured or explicit stop preempts insertion', async () => {
  const inserted = [];
  let unsayCalls = 0;
  const DictLoop = withDictation(jobLoop);
  const makeScreen = (sink) => ({
    controls: [{ id: 'ed', n: 1, kind: 'text field', name: 'Editor', isFocused: true }],
    heard: () => {},
    look: async () => {},
    shown: () => 'data:image/png;base64,AA==',
    dictate: async (w) => { if (w) sink.push(w); return { into: 'Editor' }; },
    unsay: async () => { unsayCalls += 1; return { into: 'Editor' }; },
  });
  let currentTranscript = 'Start dictation. Annulla quello.';
  let cmdMode = 'uncertain_undo';
  const agent = new DictLoop.Agent({
    screen: makeScreen(inserted),
    task: jobTask,
    send: () => {},
    note: () => {},
    ask: async () => currentTranscript,
    commandOf: async (txt) => (cmdMode === 'uncertain_undo'
      ? { command: 'undo', uncertain: true, text: txt }
      : { command: 'stop_dictation', uncertain: true }),
    recorded: () => [new Int16Array(512).fill(800).buffer],
    end: () => {},
  });

  await agent.said(false);
  assert.equal(unsayCalls, 0, 'Uncertain undo must never delete existing text');
  assert.equal(inserted.length, 1, 'Uncertain command must preserve literal dictated text');

  currentTranscript = 'Stop right there.';
  cmdMode = 'stop_now';
  await agent.said(false);
  assert.equal(inserted.length, 1, 'Stop command must win before any new text insertion');
  agent.stop();
});

test('9. cross_job_unresolved_handoff: unresolved non-idempotent attempt blocks automatic repeat across newJob handoff', async () => {
  const controls = [
    { kind: 'page', n: 0, name: 'Orders' },
    { id: 'place_b', n: 1, tag: 'A', kind: 'button', name: 'Add to bundle' },
    { id: 'help_b', n: 2, tag: 'B', kind: 'button', name: 'Open guide' },
  ];
  let clicksOnBundle = 0;
  let clicksOnGuide = 0;
  let dropFirst = true;
  const screen = {
    envInstanceId: 'web:handoff',
    surfaceKey: 'tab:orders',
    docGeneration: 1,
    coverage: 'full',
    controls,
    cells: [],
    heard: () => {},
    look: async () => {},
    shown: () => 'data:image/png;base64,AA==',
    take: async (step) => {
      if (step.on === 1) {
        clicksOnBundle += 1;
        if (dropFirst) {
          dropFirst = false;
          const err = new Error('tab message channel closed before response');
          err.isTransportDrop = true;
          throw err;
        }
        return { result: 'added bundle', receiptStatus: 'ok' };
      }
      clicksOnGuide += 1;
      return { result: 'guide opened', receiptStatus: 'ok' };
    },
  };
  const planned = [{ do: 'click', on: 1 }, { do: 'click', on: 1 }, { do: 'done' }, { do: 'click', on: 2 }, { do: 'done' }];
  const agent = new jobLoop.Agent({
    screen,
    task: { ...jobTask, fixes: { ...jobTask.fixes, asks: false, pairs: false, letters: false, sure: false, doneCheck: false, talk: false } },
    send: () => {},
    note: () => {},
    ask: async () => JSON.stringify(planned.shift() ?? { do: 'done' }),
    recorded: () => [],
    end: () => {},
  });

  await agent.typed('Add to bundle');
  assert.equal(clicksOnBundle, 1);

  // Follow-up job attempting the exact same unresolved non-idempotent target without user confirmation must hold/refuse.
  await agent.typed('Add to bundle');
  assert.equal(clicksOnBundle, 1, 'Fresh job graph must inherit unresolved non-idempotent lock');

  // Independent target proceeds normally.
  await agent.typed('Open guide');
  assert.equal(clicksOnGuide, 1);
  agent.stop();
});
