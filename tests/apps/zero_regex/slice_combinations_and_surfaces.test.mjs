// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { afterEach, beforeEach, mock, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { HEIGHT, WIDTH } from '../../../apps/vlive/web/lib/canvas.mjs';
import { createDispatchRecord, createObservationRecord, createProposalRecord, LOST_ACK_MESSAGE, VERIFICATION_STATUS } from '../../../apps/vlive/web/lib/records.mjs';
import * as modelsIdx from '../../../apps/vlive/web/models/index.mjs';
const { selectModel } = modelsIdx;
import { minicpmO } from '../../../apps/vlive/web/models/minicpm_o.mjs';
import { Agent as LiveAgent, negotiateVisualTransport, sessionUpdate, stripDataUrlPrefix, supportsDuplexVideoFrames } from '../../../apps/vlive/web/runtime/live_loop.mjs';
import { Session } from '../../../apps/vlive/web/runtime/session.mjs';
import { form as formTask } from '../../../apps/vlive/web/tasks/form/form.mjs';
import { authorizeOperation, createExecutionGraph, verifyGoal } from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import {
  createMultiTabWebsite, filterCausalSurfaceObservations, formatSurfaceKey,
  recordSurfaceDispatch, recordSurfaceObservation, resetJobSurfaceState,
} from '../../../apps/vlive/web/tasks/job/multi_tab.mjs';
import {
  attachStructuredOutcome, buildOutcomeIR, classifyOutcomeReceipt, createOutcomeReceipt, isNoOpOutcome, OUTCOME_CODES, reconcileBeforeRetry,
} from '../../../apps/vlive/web/tasks/job/structured_io.mjs';
import { HOLD_MS, Screen as SquaresScreen, squares } from '../../../apps/vlive/web/tasks/squares/screen.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(THIS_FILE), '../../..');

// Minimal valid JPEG (\xff\xd8\xff\xe0) & PNG (\x89PNG\r\n\x1a\n) base64 payloads matching vllm_omni items.py:72.
const RAW_JPEG_B64 = '/9j/4AAQSkZJRgABAQEASABIAAD/2wBDAP//////////////////////////////////////////////////////////////////////////////////////wgALCAABAAEBAREA/8QAFBABAAAAAAAAAAAAAAAAAAAAAP/aAAgBAQABPxA=';
const RAW_PNG_B64 = 'iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=';

const thing = (n, kind, name, extra = {}) => ({
  n, tag: ' ABCDEFGHIJ'[n] ?? String(n), id: `ctrl_${n}`, kind, name,
  of: '', now: '', value: '', place: '', out: '', x: 100, y: 40 * n, w: 100, h: 28, ...extra,
});
const coordFor = (sq) => JSON.stringify({ coordinate: [(sq.x * 1000) / WIDTH, (sq.y * 1000) / HEIGHT] });

beforeEach(() => { mock.timers.reset(); });
afterEach(() => { selectModel('qwen_omni'); });

function withMockBrowserEnv(fn) {
  const prev = {
    WebSocket: globalThis.WebSocket, AudioContext: globalThis.AudioContext,
    AudioWorkletNode: globalThis.AudioWorkletNode, navigator: Object.getOwnPropertyDescriptor(globalThis, 'navigator'),
  };
  const [sockets, worklets] = [[], []];
  globalThis.WebSocket = class FakeWebSocket {
    static OPEN = 1;
    readyState = 1; bufferedAmount = 0; sent = [];
    constructor(url) { this.url = url; sockets.push(this); }
    send(raw) { this.sent.push(JSON.parse(raw)); }
    close() { this.readyState = 3; }
  };
  Object.defineProperty(globalThis, 'navigator', {
    value: { mediaDevices: { getUserMedia: async () => { const t = { onended: null, stop() {} }; return { getAudioTracks: () => [t], getTracks: () => [t] }; } } },
    configurable: true,
  });
  globalThis.AudioContext = class {
    state = 'running'; destination = {}; audioWorklet = { addModule: async () => {} };
    createMediaStreamSource() { return { connect: () => ({ connect() {} }) }; }
    close() { this.state = 'closed'; }
  };
  globalThis.AudioWorkletNode = class {
    port = { onmessage: null };
    constructor() { worklets.push(this); }
    disconnect() {}
  };
  return Promise.resolve()
    .then(() => fn({ sockets, worklets, emitMicChunk: (idx = 0) => worklets[idx]?.port.onmessage?.({ data: new Int16Array(512).fill(3).buffer }) }))
    .finally(() => {
      [globalThis.WebSocket, globalThis.AudioContext, globalThis.AudioWorkletNode] = [prev.WebSocket, prev.AudioContext, prev.AudioWorkletNode];
      if (prev.navigator) Object.defineProperty(globalThis, 'navigator', prev.navigator); else delete globalThis.navigator;
    });
}
test('Static hygiene, line caps, 4-layer acyclic rule, model-agnostic runtime, and #13145+#13148 standalone imports', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.ok && report.totals.allJsSites === 0, true, 'Entire repo must maintain 0 regex sites');
  const limits = [
    ['apps/vlive/web/lib/luma.mjs', 150], ['apps/vlive/web/lib/game_keys.mjs', 150],
    ['apps/vlive/web/lib/intent_cues.mjs', 220], ['apps/vlive/web/lib/surface_driver.mjs', 250],
    ['apps/vlive/web/runtime/duplex_guard.mjs', 150], ['apps/vlive/web/runtime/listening.mjs', 250],
    ['apps/vlive/web/runtime/session.mjs', 440], ['apps/vlive/web/runtime/live_loop.mjs', 445],
    ['apps/vlive/web/models/minicpm_o.mjs', 150], ['apps/vlive/web/models/drag.mjs', 250], ['apps/vlive/web/models/gameplay_codec.mjs', 250],
    ['apps/vlive/web/tasks/job/game_input_cdp.mjs', 200], ['apps/vlive/web/tasks/job/gameplay.mjs', 350],
    ['apps/vlive/web/tasks/job/loop_prompt.mjs', 150], ['apps/vlive/web/tasks/job/loop.mjs', 445],
    ['apps/vlive/web/tasks/job/execution_graph.mjs', 445], ['apps/vlive/web/tasks/job/website.mjs', 445],
    ['apps/vlive/web/tasks/job/structured_io.mjs', 445], ['apps/vlive/web/tasks/job/multi_tab.mjs', 445],
    ['apps/vlive/web/tasks/job/fast_first.mjs', 350], ['tests/apps/zero_regex/slice_combinations_and_surfaces.test.mjs', 445],
  ];
  for (const [rel, cap] of limits) {
    if (!existsSync(path.join(ROOT, rel))) continue;
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    assert.deepEqual(scanJsSource(src, rel).sites, [], `${rel} must contain 0 regex sites`);
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.equal(lines <= cap, true, `${rel} has ${lines} lines (cap ${cap})`);
  }
  for (const libRel of ['apps/vlive/web/lib/luma.mjs', 'apps/vlive/web/lib/game_keys.mjs', 'apps/vlive/web/lib/intent_cues.mjs', 'apps/vlive/web/lib/surface_driver.mjs']) {
    const src = readFileSync(path.join(ROOT, libRel), 'utf8');
    assert.equal(['../models/', '../runtime/', '../tasks/'].some((p) => src.includes(p)), false, `${libRel} must stay in lib/`);
  }
  if (existsSync(path.join(ROOT, 'apps/vlive/web/models/gameplay_codec.mjs'))) {
    const gpCodecSrc = readFileSync(path.join(ROOT, 'apps/vlive/web/models/gameplay_codec.mjs'), 'utf8');
    assert.equal(gpCodecSrc.includes('../runtime/') || gpCodecSrc.includes('../tasks/'), false);
  }
  for (const runtimeRel of ['apps/vlive/web/runtime/session.mjs', 'apps/vlive/web/runtime/live_loop.mjs', 'apps/vlive/web/runtime/duplex_guard.mjs', 'apps/vlive/web/runtime/listening.mjs']) {
    const src = readFileSync(path.join(ROOT, runtimeRel), 'utf8');
    assert.equal(src.includes('../tasks/') || src.includes('/tasks/'), false, `${runtimeRel} must never import tasks/`);
    if (runtimeRel.endsWith('duplex_guard.mjs')) assert.equal(src.includes('live_loop.mjs'), false);
    if (runtimeRel.endsWith('session.mjs') || runtimeRel.endsWith('live_loop.mjs')) assert.equal(src.includes('qwen_omni') || src.includes('minicpm_o'), false);
  }
  for (const s1Rel of ['apps/vlive/web/tasks/job/gameplay.mjs', 'apps/vlive/web/tasks/job/game_input_cdp.mjs', 'apps/vlive/web/tasks/job/loop_prompt.mjs']) {
    const s1Imports = readFileSync(path.join(ROOT, s1Rel), 'utf8').split('\n').filter((l) => l.trimStart().startsWith('import ') || l.trimStart().startsWith('} from '));
    for (const s234 of ['gameplay_codec.mjs', 'universal_intent.mjs', 'state_ledger.mjs', 'structured_io.mjs', 'live_watch.mjs', 'multi_tab.mjs', 'fast_first.mjs', 'plan_source.mjs', 'relational.mjs']) {
      assert.equal(s1Imports.some((l) => l.includes(s234)), false, `${s1Rel} must run standalone on Slice 1 without ${s234}`);
    }
  }
  for (const taskRel of ['apps/vlive/web/tasks/job/structured_io.mjs', 'apps/vlive/web/tasks/job/multi_tab.mjs']) {
    const importLines = readFileSync(path.join(ROOT, taskRel), 'utf8').split('\n').filter((l) => l.trimStart().startsWith('import ') || l.trimStart().startsWith('} from '));
    for (const forbidden of ['ir.mjs', 'model_graph.mjs', 'universal_intent.mjs', 'plan_source.mjs', 'state_ledger.mjs', 'relational.mjs']) {
      assert.equal(importLines.some((l) => l.includes(forbidden)), false, `${taskRel} must run standalone on 1+4 without ${forbidden}`);
    }
  }
});
test('Review §1 table regression suite: buildOutcomeIR + createOutcomeReceipt + verifyGoal + lost-ack reconciliation', () => {
  const runScenario = ({ utterance = 'Send it to Martin', step = { do: 'click', on: 3 }, outcomeDetail, fallbackProse = 'nothing changed', postObsSpec = null }) => {
    const graph = createExecutionGraph(), intent = graph.appendIntent({ turnId: 't_rev', rawUtterance: utterance });
    const obs0 = graph.appendObservation(createObservationRecord({
      obsId: 'obs_0', envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1,
      controls: [thing(1, 'text field', 'To', { value: 'Martin' }), thing(2, 'text field', 'Message', { value: 'Hello' }), thing(3, 'button', 'Send')],
    }));
    const prop = graph.appendProposal(createProposalRecord({ turnId: 't_rev', intentId: intent.intentId, sourceObsId: obs0.obsId, proposedStep: step }));
    const dec = graph.appendDecision(authorizeOperation({ proposal: prop, intent, observation: obs0, graph, taskRevision: 1 }));
    const disp = graph.appendDispatch(createDispatchRecord({ operationId: dec.operationId, decisionId: dec.decisionId, envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1 }));
    const ir = buildOutcomeIR({ ...outcomeDetail, attemptId: disp.attemptId, operationId: dec.operationId }, fallbackProse);
    const receipt = graph.appendReceipt(createOutcomeReceipt(ir, { attemptId: disp.attemptId, operationId: dec.operationId }));
    const latestObs = postObsSpec ? graph.appendObservation(createObservationRecord({ envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1, ...postObsSpec })) : obs0;
    return { graph, intent, obs0, dec, disp, ir, receipt, verdict: verifyGoal({ intent, graph, latestObs }) };
  };
  // 1. Nothing happened (NO_CHANGE) -> effectOccurred: false, NOT CONFIRMED_SUCCESS
  const row1 = runScenario({ outcomeDetail: { code: OUTCOME_CODES.NO_CHANGE, changed: true } });
  assert.deepEqual([row1.ir.status, row1.ir.effectOccurred, row1.ir.changed, isNoOpOutcome(row1.ir)], ['noop', false, false, true]);
  assert.notEqual(row1.verdict.status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);
  const row1General = runScenario({ utterance: 'Update profile preferences', outcomeDetail: { code: OUTCOME_CODES.NO_CHANGE } });
  assert.equal(row1General.ir.effectOccurred, false);
  assert.notEqual(row1General.verdict.status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);
  // 2. Nothing happened + unrelated background notification -> NOT CONFIRMED_SUCCESS
  const row2 = runScenario({
    outcomeDetail: { code: OUTCOME_CODES.NO_CHANGE, notices: [{ source: 'toast', scope: 'global', kind: 'background', timing: 'background', text: 'Synced 2m ago' }] },
    postObsSpec: { controls: [thing(1, 'text field', 'To', { value: 'Martin' }), thing(3, 'button', 'Send')], notices: [{ source: 'toast', scope: 'global', kind: 'background', timing: 'background', text: 'Background sync completed' }] },
  });
  assert.deepEqual([row2.ir.effectOccurred, row2.ir.notices[0].source, row2.ir.notices[0].kind], [false, 'toast', 'background']);
  assert.notEqual(row2.verdict.status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);
  // 3. Nothing happened + submission failed / cancelled submit / invalidCount -> CONFIRMED_FAILURE & status: 'refused'
  const row3 = runScenario({ outcomeDetail: { code: OUTCOME_CODES.NO_CHANGE, notices: [{ source: 'form', scope: 'form', role: 'alert', kind: 'error', timing: 'during_act', text: 'Submission failed: invalid recipient' }] } });
  assert.deepEqual([row3.ir.status, row3.ir.effectOccurred, row3.ir.ok, row3.verdict.status], ['refused', false, false, VERIFICATION_STATUS.CONFIRMED_FAILURE]);
  const cancelledRcpt = classifyOutcomeReceipt({ result: 'the page changed: No se pudo enviar', driverReceipt: { status: 'ok', code: 'OK', changed: true, submitCancelled: true, invalidCount: 1 } });
  assert.deepEqual([cancelledRcpt.status, cancelledRcpt.ok, cancelledRcpt.failed, cancelledRcpt.changed], ['refused', false, true, false]);
  // 4. Navigated to an error page (HTTP 500 / error status / error page title) -> CONFIRMED_FAILURE
  const row4Status = runScenario({ outcomeDetail: { code: OUTCOME_CODES.NAVIGATED, httpStatus: 500, stateDelta: { urlChanged: true, after: 'HTTP 500 Internal Server Error' } }, fallbackProse: 'the page changed: HTTP 500' });
  assert.deepEqual([row4Status.ir.code, row4Status.ir.effectOccurred, row4Status.ir.ok, row4Status.verdict.status], [OUTCOME_CODES.HTTP_ERROR, false, false, VERIFICATION_STATUS.CONFIRMED_FAILURE]);
  const row4ObsTitle = runScenario({ utterance: 'Open billing summary', outcomeDetail: { code: OUTCOME_CODES.NAVIGATED, stateDelta: { urlChanged: true } }, fallbackProse: 'the page changed', postObsSpec: { docGeneration: 2, pageTitle: 'HTTP 500 - Internal Server Error', controls: [thing(0, 'page', 'HTTP 500 - Internal Server Error')] } });
  assert.equal(row4ObsTitle.verdict.status, VERIFICATION_STATUS.CONFIRMED_FAILURE);
  // 5. Explicitly refused (both pre-dispatch authority refusal AND post-dispatch adapter refusal) -> REFUSED
  const row5Adapter = runScenario({ utterance: 'Click disabled action', outcomeDetail: { status: 'refused', code: OUTCOME_CODES.REFUSED, prose: 'nothing was done: it is switched off' }, fallbackProse: 'nothing was done: it is switched off' });
  assert.deepEqual([row5Adapter.ir.status, row5Adapter.ir.effectOccurred, row5Adapter.ir.ok, row5Adapter.verdict.status], ['refused', false, false, VERIFICATION_STATUS.REFUSED]);

  const gPreRefused = createExecutionGraph();
  const intRef = gPreRefused.appendIntent({ turnId: 't_ref', rawUtterance: 'Type password' });
  const obsPwd = gPreRefused.appendObservation(createObservationRecord({
    obsId: 'obs_pwd', envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1, controls: [thing(1, 'password field', 'Password', { isPersonal: true })],
  }));
  const propPwd = gPreRefused.appendProposal(createProposalRecord({ turnId: 't_ref', intentId: intRef.intentId, sourceObsId: obsPwd.obsId, proposedStep: { do: 'type', on: 1, text: 'abc' } }));
  gPreRefused.appendDecision(authorizeOperation({ proposal: propPwd, intent: intRef, observation: obsPwd, graph: gPreRefused, taskRevision: 1 }));
  assert.deepEqual([gPreRefused.dispatches().length, verifyGoal({ intent: intRef, graph: gPreRefused, latestObs: obsPwd }).status], [0, VERIFICATION_STATUS.REFUSED]);

  // 6. Lost receipt (status: 'unknown') -> ATTEMPTED_UNVERIFIED + reconciliation before retry (0 blind duplicate dispatches)
  const row6 = runScenario({ outcomeDetail: { status: 'unknown', isTransportDrop: true }, fallbackProse: 'it is not known whether that worked' });
  assert.deepEqual([row6.ir.status, row6.ir.effectOccurred, row6.verdict.status, row6.verdict.message], ['unknown', false, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED, LOST_ACK_MESSAGE]);
  assert.equal(attachStructuredOutcome({ result: 'it is not known', over: false }, ['structuredIO'], { status: 'unknown' }, { attemptId: row6.disp.attemptId, operationId: row6.dec.operationId }).receipt?.status, 'unknown');

  const retryProp = row6.graph.appendProposal(createProposalRecord({ turnId: 't_rev', intentId: row6.intent.intentId, sourceObsId: row6.obs0.obsId, proposedStep: { do: 'click', on: 3 } }));
  const retryDec = row6.graph.appendDecision(authorizeOperation({ proposal: retryProp, intent: row6.intent, observation: row6.obs0, graph: row6.graph, taskRevision: 1 }));
  assert.deepEqual([retryDec.verdict, retryDec.reason, row6.graph.dispatches().length], ['refused', 'unverified_prior_attempt', 1]);

  const inconclusiveObs = row6.graph.appendObservation(createObservationRecord({
    obsId: 'obs_inc', envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1, controls: [thing(1, 'text field', 'To', { value: 'Martin' }), thing(3, 'button', 'Send')],
  }));
  const recPending = reconcileBeforeRetry({ graph: row6.graph, operationId: row6.dec.operationId, observation: inconclusiveObs });
  assert.deepEqual([recPending.canRetry, recPending.verificationStatus], [false, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED]);

  const confirmedObs = row6.graph.appendObservation(createObservationRecord({
    obsId: 'obs_ack', envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 2,
    controls: [thing(1, 'text field', 'To', { value: '' }), thing(3, 'button', 'Send')],
    notices: [{ source: 'dom', scope: 'form', role: 'status', kind: 'ack', timing: 'observed', text: 'Message sent to Martin' }],
  }));
  const recApplied = reconcileBeforeRetry({ graph: row6.graph, operationId: row6.dec.operationId, observation: confirmedObs });
  assert.deepEqual([recApplied.status, recApplied.canRetry, recApplied.verificationStatus], ['already_applied', false, VERIFICATION_STATUS.CONFIRMED_SUCCESS]);
  assert.equal(verifyGoal({ intent: row6.intent, graph: row6.graph, latestObs: confirmedObs }).status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);
  assert.equal(row6.graph.dispatches().length, 1);

  // Pre-existing notice on sourceObs must be excluded during reconcileBeforeRetry
  const gStale = createExecutionGraph();
  const intStale = gStale.appendIntent({ turnId: 't_pre', rawUtterance: 'Send it to Martin' });
  const staleNotice = { source: 'dom', scope: 'form', role: 'status', kind: 'ack', timing: 'observed', text: 'Message sent to Martin' };
  const mkPreObs = (obsId) => createObservationRecord({
    obsId, envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1, controls: [thing(3, 'button', 'Send')], notices: [staleNotice],
  });
  const obsPre = gStale.appendObservation(mkPreObs('obs_pre0'));
  const propPre = gStale.appendProposal(createProposalRecord({ turnId: 't_pre', intentId: intStale.intentId, sourceObsId: obsPre.obsId, proposedStep: { do: 'click', on: 3 } }));
  const decPre = gStale.appendDecision(authorizeOperation({ proposal: propPre, intent: intStale, observation: obsPre, graph: gStale, taskRevision: 1 }));
  const dispPre = gStale.appendDispatch(createDispatchRecord({ operationId: decPre.operationId, decisionId: decPre.decisionId, envInstanceId: 'web:local', surfaceKey: 'tab:1', docGeneration: 1 }));
  gStale.appendReceipt(createOutcomeReceipt({ status: 'unknown' }, { attemptId: dispPre.attemptId, operationId: decPre.operationId }));
  const obsAfter = gStale.appendObservation(mkPreObs('obs_pre1'));
  assert.equal(reconcileBeforeRetry({ graph: gStale, operationId: decPre.operationId, freshObservation: obsAfter }).verificationStatus, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED);
});

test('Multi-tab surfaceKey & docGeneration causal isolation: background tab:2 notice never credits tab:1 operation', async () => {
  assert.deepEqual([formatSurfaceKey(1), formatSurfaceKey('tab:2')], ['tab:1', 'tab:2']);
  const [jobObj, screenObj] = [{ controlRiskCache: new Map([['k', 'v']]), doubted: ['x'], elsewhere: { n: 1 } }, { controls: [] }];
  resetJobSurfaceState(jobObj, screenObj, 1, 1);
  assert.deepEqual([screenObj.surfaceId, screenObj.surfaceKey, screenObj.docGeneration], ['tab:1', 'tab:1', 1]);

  const graph = createExecutionGraph();
  const intent = graph.appendIntent({ turnId: 't_mt', rawUtterance: 'Send it to Martin' });
  const obsTab1 = recordSurfaceObservation(graph, {
    obsId: 'obs_t1_0', controls: [thing(1, 'text field', 'To', { value: 'Martin' }), thing(2, 'text field', 'List', { value: 'Groceries' }), thing(3, 'button', 'Send')],
  }, { envInstanceId: 'web:ext', tabId: 1, docGeneration: 1 });
  const prop = graph.appendProposal(createProposalRecord({ turnId: 't_mt', intentId: intent.intentId, sourceObsId: obsTab1.obsId, proposedStep: { do: 'click', on: 3 } }));
  const dec = graph.appendDecision(authorizeOperation({ proposal: prop, intent, observation: obsTab1, graph, taskRevision: 1 }));
  const disp = recordSurfaceDispatch(graph, { operationId: dec.operationId, decisionId: dec.decisionId, intentId: intent.intentId }, { envInstanceId: 'web:ext', tabId: 1, docGeneration: 1 });
  graph.appendReceipt(createOutcomeReceipt({ status: 'unknown' }, { attemptId: disp.attemptId, operationId: dec.operationId }));

  const staleTab2Obs = recordSurfaceObservation(graph, {
    obsId: 'obs_t2_bg', controls: [thing(1, 'item', 'Shared Lists')],
    notices: [
      { source: 'dom', scope: 'page', role: 'status', kind: 'ack', timing: 'during_act', text: 'Your list was sent to Martin.' },
      { source: 'dom', scope: 'page', role: 'status', kind: 'delivery', timing: 'observed', text: 'Delivered to Martin' },
    ],
  }, { envInstanceId: 'web:ext', tabId: 2, docGeneration: 4 });
  assert.deepEqual([obsTab1.surfaceKey, disp.surfaceKey, staleTab2Obs.surfaceKey], ['tab:1', 'tab:1', 'tab:2']);

  const ev = graph.deriveOperationEvidence(dec.operationId);
  assert.deepEqual([ev.causalObservations.length, ev.causalNotices.length], [0, 0]);
  assert.equal(filterCausalSurfaceObservations(disp, graph.observations()).some((o) => o.surfaceKey === 'tab:2'), false);
  assert.equal(reconcileBeforeRetry({ graph, operationId: dec.operationId, observation: staleTab2Obs }).verificationStatus, VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED);
  assert.notEqual(verifyGoal({ intent, graph }).status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);

  const delivIntent = graph.appendIntent({ turnId: 't_mt_deliv', rawUtterance: 'Check whether Martin received it' });
  const delivProp = graph.appendProposal(createProposalRecord({ turnId: 't_mt_deliv', intentId: delivIntent.intentId, sourceObsId: obsTab1.obsId, proposedStep: { do: 'wait' } }));
  const delivDec = graph.appendDecision(authorizeOperation({ proposal: delivProp, intent: delivIntent, observation: obsTab1, graph, taskRevision: 2 }));
  recordSurfaceDispatch(graph, { operationId: delivDec.operationId, decisionId: delivDec.decisionId, intentId: delivIntent.intentId }, { envInstanceId: 'web:ext', tabId: 1, docGeneration: 1 });
  assert.notEqual(verifyGoal({ intent: delivIntent, graph }).status, VERIFICATION_STATUS.CONFIRMED_SUCCESS);

  const prevChrome = globalThis.chrome;
  const tabs = new Map([
    [1, { id: 1, windowId: 1, active: true, status: 'complete', title: 'Tab One', url: 'http://127.0.0.1:9201/one' }],
    [2, { id: 2, windowId: 1, active: false, status: 'complete', title: 'Tab Two', url: 'http://127.0.0.1:9202/two' }],
  ]);
  globalThis.chrome = {
    tabs: {
      get: async (id) => ({ ...tabs.get(id) }), query: async () => [...tabs.values()].map((t) => ({ ...t })),
      update: async (id, patch) => { const t = tabs.get(id); if (patch.active) { for (const o of tabs.values()) o.active = false; t.active = true; } if (patch.url) t.url = patch.url; return { ...t }; },
    },
    action: { setBadgeText: async () => {} }, scripting: { executeScript: async () => [{}] },
    sidePanel: { setOptions: async () => {} }, runtime: { sendMessage: async () => ({}) },
  };
  class StubSite {
    constructor(id) { this.id = id; this.windowId = 1; }
    async open() {}
    async look() { return { url: tabs.get(this.id).url, controls: [] }; }
    async act() { return { result: 'the page changed', over: false }; }
    async close() {}
  }
  try {
    const [site, boundScreen] = [createMultiTabWebsite(StubSite, 1, () => {}), {}];
    site.bindScreen(boundScreen);
    await site.open(['multiTab', 'structuredIO']);
    const l1 = await site.look();
    assert.deepEqual([l1.surfaceKey, boundScreen.surfaceKey], ['tab:1', 'tab:1']);
    const navRes = await site.act({ do: 'navigate', url: 'http://127.0.0.1:9201/one-next' });
    assert.equal(navRes.outcome.status, 'ok');
    assert.equal((await site.look()).docGeneration > l1.docGeneration, true);
    await site.act({ do: 'switch_tab', to: 'next' });
    assert.deepEqual([(await site.look()).surfaceKey, boundScreen.surfaceKey], ['tab:2', 'tab:2']);
  } finally {
    globalThis.chrome = prevChrome;
  }
});

test('Duplex Path A (Qwen still-image) vs Path B (MiniCPM-o 5.5 audio-paired video_frames) vs Path C (blind refusal)', async () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  assert.equal(minicpmO.capabilities.duplexTools, true);
  assert.deepEqual([...minicpmO.capabilities.mediaIn], ['text', 'image', 'audio', 'video']);
  assert.deepEqual([...minicpmO.capabilities.visualTransports], ['audio_paired_video_frames', 'still_image']);
  assert.equal(stripDataUrlPrefix(`data:image/jpeg;base64,${RAW_JPEG_B64}`), RAW_JPEG_B64);
  assert.equal(stripDataUrlPrefix(`data:image/png;base64,${RAW_PNG_B64}`), RAW_PNG_B64);
  assert.deepEqual([
    supportsDuplexVideoFrames({ optional_input_modalities: ['audio', 'video'] }),
    supportsDuplexVideoFrames({ required_input_modalities: ['video'] }),
    supportsDuplexVideoFrames({ supports_video_input: true }),
    supportsDuplexVideoFrames({ optional_input_modalities: [] }),
  ], [true, true, true, false]);
  assert.deepEqual([
    negotiateVisualTransport({ supports_image_input: true, optional_input_modalities: ['video'] }),
    negotiateVisualTransport({ supports_image_input: false, optional_input_modalities: ['video'] }),
    negotiateVisualTransport({ supports_image_input: false, optional_input_modalities: [] }),
    negotiateVisualTransport({ supports_image_input: true, required_input_modalities: ['audio', 'video'] }),
    sessionUpdate('Qwen/Qwen3-Omni-30B-A3B-Instruct', 16000, squares).session.extra_body.auto_response,
  ], ['still_image', 'audio_paired_video_frames', 'none', 'none', false]);
  selectModel('minicpm_o');
  assert.deepEqual([
    negotiateVisualTransport({ supports_image_input: true, required_input_modalities: ['audio', 'video'] }),
    sessionUpdate('openbmb/MiniCPM-o-5_5', 16000, squares).session.extra_body.auto_response,
  ], ['audio_paired_video_frames', true]);
  modelsIdx.selectModel('qwen_omni');
  if (typeof modelsIdx.encodeRole === 'function') {
    assert.deepEqual([false, true].map((multiTab) => JSON.stringify(modelsIdx.encodeRole('openai_json', 'planner', { jobText: 'Open a new tab', fixes: { multiTab }, controls: [] }).messages).includes('open_tab')), [false, true]);
    for (const id of ['openai_json', 'minicpm_o']) {
      const req = modelsIdx.encodeRole(id, 'planner', { jobText: 'What does open_tab do?', controls: [thing(1, 'button', 'Open')], supportedOps: ['click', 'open_tab'] });
      assert.equal(JSON.parse(req.messages.at(-1).content.at(-1).text).goal, 'What does open_tab do?');
      assert.equal(JSON.stringify(req).includes('Multi-tab & cross-site actions'), false);
    }
    assert.equal(modelsIdx.decodeRole('qwen_omni', 'planner', '{"do":"drag","on":"A","to":[200,200]}', { irKind: 'observation', controls: [thing(1, 'slider', 'Vol')], fixes: {} }).unsupported, true);
  }

  // Path A: Qwen still-image duplex -> 100% unchanged input_image, 0 video_frames
  await withMockBrowserEnv(async ({ sockets, emitMicChunk }) => {
    selectModel('qwen_omni');
    let session;
    const screen = new SquaresScreen({ onMoved: () => session?.agent?.screenMoved() });
    screen.task = squares;
    session = new Session({
      run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', pace: 0 }, screen, task: squares, pointer: null, inSidePanel: false,
      screenshot: () => `data:image/jpeg;base64,${RAW_JPEG_B64}`, status() {}, note() {}, idle() {}, onEnd() {}, isReplaced: () => false,
    });
    await session.open('http://127.0.0.1:8091');
    const ws = sockets[0];
    ws.onopen();
    ws.onmessage({ data: JSON.stringify({ type: 'session.created', session: { capabilities: { tool_mode: 'declared', supports_image_input: true } } }) });
    assert.deepEqual([session.ready, session.visualTransport], [true, 'still_image']);
    const imgItems = ws.sent.filter((e) => e.type === 'conversation.item.create' && e.item?.content?.some((p) => p.type === 'input_image'));
    assert.equal(imgItems.length, 1);
    assert.equal(imgItems[0].item.content[0].image_url, `data:image/jpeg;base64,${RAW_JPEG_B64}`);
    emitMicChunk(0);
    const appends = ws.sent.filter((e) => e.type === 'input_audio_buffer.append');
    assert.equal(appends.length === 1 && !('video_frames' in appends[0]), true);
    session.end('done');
  });

  // Path B: MiniCPM-o 5.5 video-frame duplex -> ready === true, raw base64 video_frames on append, text-only prompts, click & type cycles
  await withMockBrowserEnv(async ({ sockets, emitMicChunk }) => {
    selectModel('minicpm_o');
    const [notes, ends] = [[], []];
    let [frameTag, session] = [RAW_JPEG_B64, null];
    const screen = new SquaresScreen({ onMoved: () => session?.agent?.screenMoved() });
    screen.task = squares;
    session = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 }, screen, task: squares, pointer: null, inSidePanel: false,
      screenshot: () => `data:image/jpeg;base64,${frameTag}`, status() {},
      note: (kind, fields) => notes.push({ kind, ...fields }), idle() {}, onEnd: (why) => ends.push(why), isReplaced: () => false,
    });
    await session.open('http://127.0.0.1:8095');
    const ws = sockets[0];
    ws.onopen();
    ws.onmessage({
      data: JSON.stringify({
        type: 'session.created',
        session: { capabilities: { tool_mode: 'declared', supports_image_input: false, optional_input_modalities: ['video'], function_call_output_continuation: 'next_observation' } },
      }),
    });
    assert.deepEqual([session.ready, ends.length, session.visualTransport], [true, 0, 'audio_paired_video_frames']);
    assert.equal(ws.sent.some((e) => e.item?.content?.some?.((p) => p.type === 'input_image')), false);

    emitMicChunk(0);
    const firstAppend = ws.sent.find((e) => e.type === 'input_audio_buffer.append');
    assert.deepEqual(firstAppend?.video_frames, [RAW_JPEG_B64]);

    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 }) });
    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 500 }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.created' }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: 'mc_1', arguments: coordFor(screen.squares.blue) } }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.done', response: { status: 'completed' } }) });

    frameTag = RAW_PNG_B64;
    mock.timers.tick(HOLD_MS);
    emitMicChunk(0);
    assert.deepEqual(ws.sent.findLast((e) => e.type === 'input_audio_buffer.append' && Array.isArray(e.video_frames))?.video_frames, [RAW_PNG_B64]);
    assert.equal(ws.sent.filter((e) => e.type === 'response.create').length, 0);

    ws.onmessage({ data: JSON.stringify({ type: 'response.created' }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: 'mc_2', arguments: coordFor(screen.squares.blue) } }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.done', response: { status: 'completed' } }) });
    assert.deepEqual(notes.filter((n) => n.kind === 'click').map((n) => n.outcome), ['hit', 'hit']);

    const textEvents = [];
    const directAgent = new LiveAgent({
      screen: new SquaresScreen({ onMoved() {} }), task: squares, send: (ev) => textEvents.push(ev),
      screenshot: () => `data:image/png;base64,${RAW_PNG_B64}`, note() {}, end() {}, restart() {},
      capabilities: { tool_mode: 'declared', supports_image_input: false, required_input_modalities: ['audio', 'video'] },
    });
    directAgent.means('blue');
    directAgent.restarted(() => (assert.deepEqual(directAgent.takeVideoFrames(32), [RAW_PNG_B64]), 32));
    const textMsg = textEvents.find((e) => e.type === 'conversation.item.create' && e.item?.type === 'message');
    assert.deepEqual(textMsg?.item.content.map((p) => p.type), ['input_text']);
    assert.equal(textEvents.some((e) => e.item?.content?.some?.((p) => p.type === 'input_image')), false);

    const [formEvents, formScreen] = [[], new formTask.Screen({ onMoved() {} })];
    formScreen.task = formTask;
    const formAgent = new LiveAgent({
      screen: formScreen, task: formTask, send: (ev) => formEvents.push(ev),
      screenshot: () => `data:image/jpeg;base64,${RAW_JPEG_B64}`, note() {}, end() {}, restart() {},
      capabilities: { tool_mode: 'declared', supports_image_input: false, supports_video_input: true },
    });
    formAgent.start();
    assert.deepEqual(formAgent.takeVideoFrames(32), [RAW_JPEG_B64]);
    formAgent.handle({ type: 'response.created' });
    formAgent.handle({ type: 'response.output_item.done', item: { type: 'function_call', name: 'type_text', call_id: 'ft_1', arguments: JSON.stringify({ field: 'Name', text: 'Ada' }) } });
    formAgent.handle({ type: 'response.done', response: { status: 'completed' } });
    assert.equal(formScreen.values.Name === 'Ada' && formEvents.some((e) => e.item?.type === 'function_call_output'), true);
    formAgent.stop();
    directAgent.stop();
    session.end('done');
  });

  // Path C: Blind model ({ tool_mode: 'declared', supports_image_input: false, optional_input_modalities: [] }) -> ends cleanly
  await withMockBrowserEnv(async ({ sockets }) => {
    selectModel('minicpm_o');
    const [ends, screen] = [[], new SquaresScreen({ onMoved() {} })];
    screen.task = squares;
    const session = new Session({
      run: { model: 'blind/no-vision', pace: 0 }, screen, task: squares, pointer: null, inSidePanel: false,
      screenshot: () => `data:image/jpeg;base64,${RAW_JPEG_B64}`, status() {}, note() {}, idle() {},
      onEnd: (why) => ends.push(why), isReplaced: () => false,
    });
    await session.open('http://127.0.0.1:8096');
    sockets[0].onopen();
    sockets[0].onmessage({ data: JSON.stringify({ type: 'session.created', session: { capabilities: { tool_mode: 'declared', supports_image_input: false, optional_input_modalities: [] } } }) });
    assert.deepEqual([session.ready, ends], [false, ['This model cannot take both screenshots and a click tool.']]);
  });
});
