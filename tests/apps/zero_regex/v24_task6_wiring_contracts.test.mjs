// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Task 6 (Stage 3C) closed-loop wiring contracts: scoped memory/history identity, strict ID-first ledger,
// ModelGraph real-time commit critic & denied-coverage gates, space-joined Stop & conflicting confirm extensions,
// remounted lost-ACK non-idempotent guard, JobScreen box geometry normalization, and intent-routed dictation commands.
import assert from 'node:assert/strict';
import fs from 'node:fs';
import test from 'node:test';

import { createSessionHistoryView } from '../../../apps/vlive/web/lib/records.mjs';
import * as dictationMod from '../../../apps/vlive/web/runtime/dictation.mjs';
import { Session } from '../../../apps/vlive/web/runtime/session.mjs';
import { Questions } from '../../../apps/vlive/web/runtime/transport.mjs';
import {
  createExecutionGraph, recordScreenObservation, runAuthorizedStep, syncJobIntent,
} from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { job as jobTask, JobScreen } from '../../../apps/vlive/web/tasks/job/task.mjs';

const optImport = async (rel) => {
  const url = new URL(rel, import.meta.url);
  return fs.existsSync(url) ? import(url.href) : null;
};

const mgMod = await optImport('../../../apps/vlive/web/runtime/model_graph.mjs');
const modelsMod = await optImport('../../../apps/vlive/web/models/index.mjs');
const relMod = await optImport('../../../apps/vlive/web/tasks/job/relational.mjs');
const ledgerMod = await optImport('../../../apps/vlive/web/tasks/job/state_ledger.mjs');

const makeBtn = (id, n, name, extra = {}) => ({
  id, n, tag: String.fromCharCode(64 + n), kind: 'button', name, of: '',
  x: 90, y: 40 * n, w: 50, h: 24, value: '', now: '', place: '', out: '', ...extra,
});

test('1. recycled_id_and_scoped_temporal_recall: blocks cross-env, cross-tab, and recycled Delete ID while relocating unique target', async (t) => {
  if (!relMod) return;
  const { createEpisodicGraph, resolveGraphQuery, resolveSessionHistoryQuery } = relMod;
  const g = createEpisodicGraph();
  const initial = [makeBtn(501, 1, 'Open'), makeBtn(502, 2, 'Open')];
  g.observe(initial, { surfaceId: 'tab:A' });
  g.record(initial[1], { surfaceId: 'tab:A', envInstanceId: 'local', docGeneration: 1 });

  const cases = [
    [['local', 'tab:A', 1, 502, 'Open'], 502],
    [['local', 'tab:B', 1, 502, 'Open'], null],
    [['remote', 'tab:A', 1, 502, 'Open'], null],
    [['local', 'tab:A', 2, 502, 'Delete'], null],
    [['local', 'tab:A', 1, 999, 'Open'], 999],
    [['local', 'tab:A', 1, 502, 'Delete'], null],
  ];
  for (const [[envInstanceId, surfaceKey, docGeneration, id, name], expectedId] of cases) {
    const res = resolveGraphQuery(
      [makeBtn(id, 1, name)],
      { scope: 'session_history', ordinal: -1 },
      { graph: g, scope: { envInstanceId, surfaceKey, docGeneration } },
    );
    assert.equal(res?.control?.id ?? null, expectedId, `scope=${envInstanceId}/${surfaceKey}/g${docGeneration} id=${id} name=${name}`);
  }

  // Cross-job recycled ID 502 ("Ben" -> "Delete", while "Ben" moved to 900) never points hint at "Delete".
  const screen = {
    controls: [makeBtn(501, 1, 'Ana'), makeBtn(502, 2, 'Ben')],
    cells: [], heard() {}, look: async () => screen.controls, shown: () => 'data:image/png;base64,AAAA',
    take: async () => ({ result: 'the page changed', outcome: { status: 'ok', changed: true } }),
  };
  const steps = [{ do: 'click', on: 'B' }, { do: 'done' }];
  const prompts = [];
  const agent = new Agent({
    screen,
    task: { ...jobTask, fixes: { ...jobTask.fixes, relational: true, universalIntent: true, sure: false, talk: false } },
    recorded: () => [], send() {}, note() {}, end() {},
    ask: async (parts) => {
      prompts.push(parts);
      if (parts?.response_format?.json_schema?.name === 'turn_intent') {
        const refPrior = JSON.stringify(parts).includes('previous job');
        return JSON.stringify({ turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: false, references_prior_turn: refPrior, goal_kind: 'filter_or_view', requirements: [], requested_quantity: 1, uncertain: false });
      }
      return JSON.stringify(steps.shift() ?? { do: 'done' });
    },
  });
  await agent.typed('Open Ben');
  screen.controls = [makeBtn(502, 1, 'Delete'), makeBtn(900, 2, 'Ben')];
  const looked = resolveSessionHistoryQuery({ scope: 'session_history', ordinal: -1 }, agent.sessionHistory, screen.controls);
  assert.equal(looked?.control?.id, 900);
  prompts.length = 0;
  await agent.typed('Open the same one as in the previous job');
  const hintLines = prompts.find((p) => p.ir)?.after?.at(-1)?.text?.split('\n').filter((l) => l.includes('Session')) ?? [];
  assert.equal(hintLines.some((l) => l.includes('Delete')), false, `Hint must never suggest Delete: ${JSON.stringify(hintLines)}`);
  assert.equal(hintLines.some((l) => l.includes('B (button "Ben")')), true);
});

test('2. multi_surface_archive_and_strict_id_ledger: isolates per-decision dispatch tab and resolves canonical IDs before ordinals', async (t) => {
  if (!relMod || !ledgerMod) return;
  const { resolveSessionHistoryQuery } = relMod;
  const { deriveGraphStateLedger } = ledgerMod;

  const mkField = (id, name, value, n = 1) => makeBtn(id, n, name, { kind: 'text field', value, now: value });
  const j = { jobId: 'job_tabs', taskRevision: 1, typed: 'Edit text', executionGraph: createExecutionGraph() };
  syncJobIntent(j);
  const screen = { surfaceKey: 'tab:A', docGeneration: 1, controls: [mkField(100, 'City', '', 1), mkField(101, 'Room', '', 2)] };
  recordScreenObservation(j, screen);
  for (const [on, text] of [[1, 'Paris'], [2, 'Lobby']]) {
    await runAuthorizedStep({
      job: j, screen, pageEpoch: 0, current: { do: 'type', on, text }, index: 0, signal: new AbortController().signal,
      takeFn: async () => {
        screen.controls[on - 1] = { ...screen.controls[on - 1], value: text, now: text };
        return { outcome: { status: 'ok', code: 'OK', stateDelta: { target: screen.controls[on - 1].name, after: text } } };
      },
    });
  }
  // Observe tab:B without acting there, then archive job.
  screen.surfaceKey = 'tab:B';
  screen.controls = [mkField(100, 'Movie', 'Titanic', 1), mkField(101, 'Theater', 'Cinema', 2)];
  recordScreenObservation(j, screen);
  const h = createSessionHistoryView();
  const archived = h.recordJob(j.jobId, j.executionGraph);

  const hitB = resolveSessionHistoryQuery({ scope: 'session_history', ordinal: -1 }, h, screen.controls, { surfaceKey: 'tab:B', envInstanceId: archived.envInstanceId, docGeneration: 1 });
  const hitA = resolveSessionHistoryQuery({ scope: 'session_history', ordinal: -1 }, h, [mkField(100, 'City', 'Paris', 1), mkField(101, 'Room', 'Lobby', 2)], { surfaceKey: 'tab:A', envInstanceId: archived.envInstanceId, docGeneration: 1 });
  const hitC = resolveSessionHistoryQuery({ scope: 'session_history', ordinal: -1 }, h, screen.controls, { surfaceKey: 'tab:C', envInstanceId: archived.envInstanceId, docGeneration: 1 });
  assert.equal(hitB?.control?.name ?? null, null, 'tab:B must not match Theater from tab:A action');
  assert.equal(hitA?.control?.name ?? null, 'Room', 'tab:A must recall Room even after final observation on tab:B');
  assert.equal(hitC?.control?.name ?? null, null);

  // Strict ID-first ledger lookup: City id=2 (or id=7) never shadows Person row n=2.
  for (const [aid, bid] of [[5, 7], [2, 7], [7, 1]]) {
    const inputs = [mkField(aid, 'City', 'London', 1), mkField(bid, 'Person', '', 2), mkField(33, 'Pet', '', 3)];
    const lScreen = {
      controls: inputs, cells: [], heard() {}, look: async () => lScreen.controls, shown: () => 'data:image/png;base64,AAAA',
      take: async (step) => {
        inputs[step.on - 1].value = step.text;
        inputs[step.on - 1].now = step.text;
        return { result: 'the page changed', outcome: { status: 'ok', changed: true } };
      },
    };
    const steps = [{ do: 'type', on: 'B', text: 'Ben' }, { do: 'type', on: 'C', text: 'Felix' }, { do: 'done' }];
    const a = new Agent({
      screen: lScreen,
      task: { ...jobTask, fixes: { ...jobTask.fixes, relational: true, sure: false, talk: false, stateLedger: true } },
      recorded: () => [], send() {}, note() {}, end() {},
      ask: async () => JSON.stringify(steps.shift() ?? { do: 'done' }),
    });
    await a.typed('Type Ben into Person and Felix into Pet');
    assert.equal(deriveGraphStateLedger(a.executionGraph).text, 'Turn ledger: Person="Ben" | Pet="Felix"');
  }
});

test('3. model_graph_realtime_commit_critic_and_denied_coverage: runs critic on real_time commits and suppresses all denied-surface calls', async (t) => {
  if (!mgMod || !modelsMod) return;
  const { createModelGraph, iterate, leaf } = mgMod;
  const controls = [
    makeBtn(22, 1, 'Send', { controlType: 'submit', inForm: true, formMethod: 'post', asks: true, risk: 'irreversible_commit' }),
    makeBtn(23, 2, 'Board', { kind: 'drawing', isCanvas: true, w: 200, h: 200 }),
  ];
  const obs = modelsMod.asObservation({
    jobText: 'Send it', controls, screenshotUrl: 'data:image/png;base64,AAAA',
    fixes: { gamePlay: true }, gameState: { active: true, tempo: 'real_time' },
  });

  // Commit target without proposer `risk` must still run critic in real_time mode.
  const propCommit = leaf({ adapter: 'qwen_omni', ask: async () => JSON.stringify({ do: 'click', on: 'A' }) });
  const criticReject = leaf({ adapter: 'openai_json', ask: async () => '{"verdict":"reject"}' });
  const bCommit = { calls: 0, maxCalls: 2 };
  const pCommit = await iterate({ proposer: propCommit, critic: criticReject })(obs, { budget: bCommit });
  assert.equal(bCommit.calls, 2);
  assert.equal(pCommit.op, 'wait');
  assert.equal(pCommit.blockedReason, 'verifier_rejected');

  // Positive control: ordinary non-commit real_time game key skips critic for low latency.
  const propMove = leaf({ adapter: 'qwen_omni', ask: async () => JSON.stringify({ do: 'key', key: 'ArrowLeft' }) });
  const bMove = { calls: 0, maxCalls: 2 };
  const pMove = await iterate({ proposer: propMove, critic: criticReject })(obs, { budget: bMove });
  assert.equal(bMove.calls, 1);
  assert.equal(pMove.op, 'key');

  // Denied coverage emits 0 calls across planJobStep, run, scheduleHint, and gameplay Session.
  for (const mode of ['planJobStep', 'run', 'scheduleHint']) {
    const calls = [];
    const g = createModelGraph({
      roles: {
        planner: {
          adapter: 'openai_json', model: 'planner',
          ask: async (body) => { calls.push(body); return '{"op":"click","targetId":1}'; },
        },
      },
    });
    const deniedIr = { ...obs, coverage: 'access_denied' };
    const out = await (mode === 'planJobStep' ? g.planJobStep(deniedIr) : mode === 'run' ? g.run('planner', deniedIr) : g.scheduleHint({ ir: deniedIr }));
    assert.equal(calls.length, 0, `${mode} must issue 0 calls on access_denied`);
    if (mode !== 'scheduleHint') assert.equal(out?.do || out?.op, 'wait');
  }

  const origAsk = Questions.prototype.ask;
  try {
    const reqs = [];
    Questions.prototype.ask = async (body) => { reqs.push(body); return '{"op":"done"}'; };
    const gScreen = {
      controls: [makeBtn(40, 1, 'Canvas', { kind: 'drawing', isCanvas: true, w: 140, h: 140 })],
      coverage: 'access_denied', cells: [], heard() {}, async look() {}, shown: () => 'data:image/png;base64,AAAA',
      async take() { return { result: 'ok', outcome: { status: 'ok', changed: true } }; },
    };
    const s = new Session({
      run: { model: 'session', task: 'job' },
      task: { ...jobTask, fixes: { ...jobTask.fixes, gamePlay: true, letters: true, sure: false, talk: false, multiTab: false } },
      topology: { roles: { planner: { model: 'JSON', adapter: 'openai_json' } } },
      screen: gScreen, note() {}, isReplaced: () => false, onEnd() {},
    });
    s.agent.graph.connectDefault('http://127.0.0.1:8091');
    await s.agent.typed('Open brochure');
    assert.equal(reqs.length, 0, 'Gameplay session on access_denied screen must schedule 0 hint or planner requests');
  } finally {
    Questions.prototype.ask = origAsk;
  }
});

test('4. space_joined_stop_and_conflicting_confirm_extensions: stops space-joined interruptions and blocks contradictory confirm extensions', async () => {
  // (a) Space-joined interruptions after a complete spoken job must stop (0 Submit clicks / 0 Submit questions).
  const formCtrls = [
    { id: 1, n: 1, tag: 'A', kind: 'text field', name: 'Name', now: 'empty', value: '', of: '', place: '', x: 100, y: 80, w: 50, h: 20 },
    { id: 2, n: 2, tag: 'B', kind: 'button', name: 'Submit', now: '', value: '', of: '', place: '', asks: true, x: 100, y: 120, w: 50, h: 20 },
  ];
const STOP_REPLY = ' the person working on the web page. The speaker wants it.\n<tool_call>\n{"name": "request", "arguments": {"kind": "stop_request"}}\n</tool_call>';
  for (const asks of [false, true]) {
    for (const says of ['stop now', 'stop right now', '不要 send it', 'zatrzymaj', 'do not submit']) {
      let release;
      const took = [];
      const answers = [
        'Enter Ann and press Submit',
        '{"do": "type", "on": "A", "text": "Ann"}',
        STOP_REPLY,
        `Enter Ann and press Submit ${says}.`,
        '{"do": "click", "on": "B"}',
      ];
      let firstStep = true;
      const s = {
        controls: formCtrls.map((c) => ({ ...c, asks: c.n === 2 ? asks : false })),
        cells: [], heard() {}, look: async () => s.controls, shown: () => 'data:image/png;base64,AAAA',
        take: async (step) => {
          if (firstStep) {
            firstStep = false;
            await new Promise((r) => { release = r; });
          }
          took.push(step);
          return { over: step.on === 2, result: 'the page changed' };
        },
      };
      let rec = ['Enter Ann and press Submit'];
      const a = new Agent({
        screen: s,
        task: { ...jobTask, fixes: { ...jobTask.fixes, asks, submit: asks, talk: true, tongue: false, sure: false, pairs: false, doneCheck: false, universalIntent: false } },
        recorded: () => rec, send() {}, note() {}, end() {},
        ask: async (_p, sig) => {
          const ans = answers.shift();
          sig?.throwIfAborted?.();
          if (ans === undefined) throw new Error('no answer');
          return ans;
        },
      });
      const p1 = a.said(false);
      for (let i = 0; !release && i < 100; i += 1) await new Promise(setImmediate);
      a.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
      rec = [says];
      const p2 = a.said(a.continues(true));
      release();
      await Promise.all([p1, p2]);
      assert.equal(took.filter((st) => st.on === 2).length, 0, `${says} (asks=${asks}) must not click Submit`);
      assert.equal(a.standing?.question ?? '', '', `${says} (asks=${asks}) must not prompt Submit confirmation`);
      assert.equal(a.standing?.ending, 'I stopped. Say “go on”, or what to do instead.');
    }
  }

  // Positive control: genuinely unfinished trailing punctuation ('Enter Ann,' + 'stop by at noon') continues without English phrase list.
  {
    let release;
    const took = [];
    const answers = [
      'Enter Ann,',
      '{"do": "type", "on": "A", "text": "Ann"}',
      STOP_REPLY,
      'Enter Ann, stop by at noon.',
      '{"do": "done"}',
    ];
    let firstStep = true;
    const s = {
      controls: formCtrls.map((c) => ({ ...c, asks: false })),
      cells: [], heard() {}, look: async () => s.controls, shown: () => 'data:image/png;base64,AAAA',
      take: async (step) => {
        if (firstStep) {
          firstStep = false;
          await new Promise((r) => { release = r; });
        }
        took.push(step);
        return { over: false, result: 'the page changed' };
      },
    };
    let rec = ['Enter Ann,'];
    const a = new Agent({
      screen: s,
      task: { ...jobTask, fixes: { ...jobTask.fixes, asks: false, submit: false, talk: true, tongue: false, sure: false, pairs: false, doneCheck: false, universalIntent: false } },
      recorded: () => rec, send() {}, note() {}, end() {},
      ask: async () => answers.shift() ?? '{"do":"done"}',
    });
    const p1 = a.said(false);
    for (let i = 0; !release && i < 100; i += 1) await new Promise(setImmediate);
    a.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
    rec = ['stop by at noon'];
    const p2 = a.said(a.continues(true));
    release();
    await Promise.all([p1, p2]);
    assert.equal(a.standing?.ending, 'Done, as far as I can see. Please look at the page.');
  }

  // (b) Conflicting confirmation extensions (stopBeforeCommit, allowCommit:false, confidence < 0.6) never throw or click.
  const baseConfirm = {
    turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay', withholds_commit: false,
    authorized_delete: false, references_prior_turn: true, goal_kind: 'commit_action',
    expects_answer: false, requirements: [],
  };
  const hasUniversal = Object.hasOwn(jobTask.fixes, 'universalIntent');
  if (hasUniversal) {
    for (const [label, resp, expectedClicks] of [
      ['stopBeforeCommit', { ...baseConfirm, permissions: { stopBeforeCommit: true } }, 0],
      ['contradictory allow+stop', { ...baseConfirm, permissions: { allowCommit: true, stopBeforeCommit: true } }, 0],
      ['allowCommit false', { ...baseConfirm, permissions: { allowCommit: false } }, 0],
      ['low confidence 0.1', { ...baseConfirm, confidence: 0.1 }, 0],
      ['clean confirm_yes', baseConfirm, 1],
    ]) {
      const sendCtrls = [makeBtn(7, 1, 'Send', { of: 'Ana', asks: true })];
      const took = [];
      const errors = [];
      let [planned, second] = [false, false];
      const ask = async (p) => {
        const proc = p.response_format?.json_schema?.name ?? p.form ?? p.graphRole;
        if (p.graphRole === 'planner' || p.ir?.screenshotUrl) return !planned ? ((planned = true), '{"do":"click","on":"A"}') : '{"do":"done"}';
        if (proc === 'turn_intent') return JSON.stringify(second ? resp : { ...baseConfirm, turn_act: 'task' });
        if (proc === 'control_risk') return '{"risk":"irreversible_commit"}';
        return second ? JSON.stringify(resp) : '';
      };
      const a = new Agent({
        screen: {
          controls: sendCtrls, cells: [], heard() {}, look: async () => {}, shown: () => 'data:image/png;base64,AAAA',
          take: async (st) => { took.push(st); return { over: true, result: 'ok' }; },
        },
        task: { ...jobTask, fixes: { ...jobTask.fixes, universalIntent: true } },
        note() {}, send() {}, end: (e) => errors.push(e), recorded: () => [], isSplit: true, askWorker: ask, ask,
      });
      await a.typed('Send');
      second = true;
      await a.typed('affirm');
      assert.deepEqual(errors, [], `${label} must not throw frozen-object errors`);
      assert.equal(took.length, expectedClicks, label);
    }
  }
});

test('5. remounted_lost_ack_and_box_geometry_and_dictation_intent: blocks id+label remount after lost ACK while preserving sibling targets', async () => {
  const prev = { tabCall: globalThis.tabCall, fetch: globalThis.fetch, createImageBitmap: globalThis.createImageBitmap };
  try {
    globalThis.createImageBitmap = async () => ({ width: 640, height: 480, close() {} });
    globalThis.fetch = async () => ({ blob: async () => ({}) });

    // (a) Remounted id + relabeled "Add item" -> "Add item (1)" after unknown receipt blocks automatic retry.
    const controls = [makeBtn(51, 1, 'Add item')];
    const saved = [];
    globalThis.tabCall = async (method, arg) => {
      if (method === 'look') return { picture: 'fake', scale: 1, part: { x: 0, y: 0, width: 640, height: 480 }, controls };
      if (method === 'act') {
        controls[0].id = 52;
        controls[0].name = 'Add item (1)';
        const first = saved.length === 0;
        saved.push(arg.on);
        return first
          ? { result: 'it is not known whether the action completed', outcome: { status: 'unknown', code: 'UNKNOWN', changed: false } }
          : { result: 'the page changed', outcome: { status: 'ok', code: 'OK', changed: true } };
      }
      return {};
    };
    const screen = new JobScreen();
    screen.shown = () => 'data:image/png;base64,AAAA';
    screen.docGeneration = 1;
    await screen.attach();
    let n = 0;
    const agent = new Agent({
      screen, task: jobTask, recorded: () => [], send() {}, note() {}, end() {},
      ask: async () => (n++ < 2 ? '{"do":"click","on":"A"}' : '{"do":"done"}'),
    });
    await agent.typed('Add one item');
    screen.detach();
    assert.equal(saved.length, 1, 'Remounted id+label button after unknown must not dispatch twice');
    assert.equal(agent.executionGraph.decisions().at(-1)?.reason, 'unverified_prior_attempt');

    // (b) JobScreen normalizes box-only desktop controls to finite center x,y and w,h.
    globalThis.tabCall = async (method) => (method === 'look'
      ? { picture: '', scale: 1, part: { x: 0, y: 0, width: 640, height: 480 }, controls: [{ id: 9, n: 1, tag: 'A', kind: 'button', name: 'Open', box: [100, 50, 80, 30] }] }
      : {});
    const boxScreen = new JobScreen();
    await boxScreen.attach();
    assert.deepEqual([boxScreen.controls[0].x, boxScreen.controls[0].y, boxScreen.controls[0].w, boxScreen.controls[0].h], [140, 65, 80, 30]);
    boxScreen.detach();
  } finally {
    for (const [k, v] of Object.entries(prev)) {
      if (v === undefined) delete globalThis[k];
      else globalThis[k] = v;
    }
  }

  // (c) Dictation intent-boundary classifier adapter keeps quoted text literal and uncertain undo unexecuted.
  assert.equal(typeof dictationMod.createDictationCommandClassifier, 'function');
  const classify = dictationMod.createDictationCommandClassifier(async (seg) => (
    seg.includes('Annulla') ? { command: 'undo', uncertain: false } : { command: 'undo', uncertain: true }
  ));
  const d1 = dictationMod.dictatedIn('Annulla quello.', await classify('Annulla quello.'));
  assert.equal(d1.unsays, 1);
  assert.equal(d1.words, '');
  const dQuoted = dictationMod.dictatedIn('„Annulla quello.“', await classify('„Annulla quello.“'));
  assert.equal(dQuoted.unsays, 0);
  assert.equal(dQuoted.words, '„Annulla quello.“');
  const dUncertain = dictationMod.dictatedIn('Forse indietro.', await classify('Forse indietro.'));
  assert.equal(dUncertain.unsays, 0);
  assert.equal(dUncertain.words, 'Forse indietro.');
});
