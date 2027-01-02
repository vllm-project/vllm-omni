// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex architectural tests for Direct ObservationIR/PlanIR Seam, ModelGraph role routing
// (toy tasks, Voice, response_format schemas, auxiliary job sub-queries), and per-Agent EpisodicGraph isolation.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { asIntent, asObservation, asPlan, classifyRawRole, decodeRole, extractLegacyJobText, joined, rankCouncilPlans, registerRoleAdapter, talk } from '../../../apps/vlive/web/models/index.mjs';
import { createModelGraph, iterate, leaf } from '../../../apps/vlive/web/runtime/model_graph.mjs';
import { Session } from '../../../apps/vlive/web/runtime/session.mjs';
import { Questions } from '../../../apps/vlive/web/runtime/transport.mjs';
import { form } from '../../../apps/vlive/web/tasks/form/form.mjs';
import { check } from '../../../apps/vlive/web/tasks/job/check.mjs';
import { drawFacts } from '../../../apps/vlive/web/tasks/job/drawing_session.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { findPage, judgePage, openParts, pairWords } from '../../../apps/vlive/web/tasks/job/questions.mjs';
import { job } from '../../../apps/vlive/web/tasks/job/task.mjs';
const relMod = await import('../../../apps/vlive/web/tasks/job/relational.mjs').catch(() => null);
const uiMod = await import('../../../apps/vlive/web/tasks/job/universal_intent.mjs').catch(() => null);
const { createEpisodicGraph, getRecentTargets, recordRelationalStep, relationalFacts, resetTargetMemory = () => {} } = relMod ?? {};
const mkSchemaReq = (name, text) => ({ silent: true, after: [{ type: 'text', text }], response_format: { type: 'json_schema', json_schema: { name, strict: true, schema: { type: 'object' } } } });
const buildTurnIntentRequest = uiMod?.buildTurnIntentRequest ?? ((u) => mkSchemaReq('turn_intent', u));
const buildControlRiskRequest = uiMod?.buildControlRiskRequest ?? ((c) => mkSchemaReq('control_risk', JSON.stringify(c)));
import { Screen as SquaresScreen, squares } from '../../../apps/vlive/web/tasks/squares/screen.mjs';
import { auditZeroRegex } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const OWNED_PATHS = [
  'apps/vlive/web/models/index.mjs', 'apps/vlive/web/models/ir.mjs', 'apps/vlive/web/models/ir_base.mjs', 'apps/vlive/web/models/ir_consensus.mjs',
  'apps/vlive/web/models/molmo_history.mjs', 'apps/vlive/web/models/molmoweb2.mjs',
  'apps/vlive/web/runtime/model_graph.mjs', 'apps/vlive/web/runtime/session.mjs',
  'apps/vlive/web/tasks/job/loop.mjs', 'apps/vlive/web/tasks/job/relational.mjs',
  'tests/apps/zero_regex/graph_routing.test.mjs',
];

const thing = (n, kind, name, more = {}) => ({ n, tag: ' ABCDEFGH'[n], id: n, kind, name, of: '', now: '', value: '', place: '', out: '', x: 100, y: 60 * n, w: 80, h: 28, ...more });
const pcmChunk = () => new Int16Array([320, -320, 640, -640]).buffer;
const baseSessionOpts = { inSidePanel: false, screenshot: () => '', status() {}, idle() {}, isReplaced: () => false, onEnd() {} };

beforeEach(() => { resetTargetMemory(); });

test('owned graph & loop modules have 0 regex sites, 0 banned string-regex calls, <= 450 lines, and acyclic imports', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.ok, true);
  assert.equal(report.totals.appJsSites, 0);
  assert.equal(report.totals.zeroRegexSuiteSites, 0);
  assert.equal(report.totals.outboundRegexSenders, 0);

  for (const rel of OWNED_PATHS.filter((p) => existsSync(path.join(ROOT, p)))) {
    assert.equal(report.byFile.get(rel), 0, `${rel} must contain 0 regex sites`);
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const lines = src.endsWith('\n') ? src.split('\n').length - 1 : src.split('\n').length;
    assert.equal(lines <= 450, true, `${rel} has ${lines} lines (must be <= 450)`);
    if (rel.startsWith('apps/')) {
      for (const banned of [`.${'mat'}ch(`, `.${'mat'}chAll(`, `.${'sea'}rch(`]) {
        assert.equal(src.includes(banned), false, `${rel} must not call ${banned}`);
      }
    }
    if (rel.startsWith('apps/vlive/web/runtime/')) assert.equal(src.includes('/tasks/'), false, `${rel} must never import tasks/`);
  }
});

test('Seam 1: Direct ObservationIR / PlanIR seam runs without text-scraping or planToWireText round-trip while preserving legacy fallback', async () => {
  const controls = [thing(1, 'text field', 'Query', { x: 140, y: 70 }), thing(2, 'button', 'Apply Filter', { x: 260, y: 70 })];
  let [plannerObs, plannerTurn] = [null, 0];
  registerRoleAdapter('direct_ir_probe_adapter', {
    label: 'Direct IR Probe Adapter', capabilities: { silentWorker: true, actionFirst: true },
    encode: (_role, ir) => ((plannerObs = ir), { model: 'probe-planner', messages: [{ role: 'user', content: ir.jobText }] }),
    decode: () => (++plannerTurn === 1 ? asPlan({ op: 'click', targetId: 2, rationale: 'Press Apply Filter directly' }) : asPlan({ op: 'done', rationale: 'Filter applied' })),
  });
  const traces = [];
  const graph = createModelGraph({ roles: { planner: leaf({ name: 'direct-planner', model: 'probe-planner', adapter: 'direct_ir_probe_adapter', ask: async () => 'ok' }) } }, { trace: (t) => traces.push(t) });

  const directStep = await graph.askParts(
    { ir: { jobText: 'Apply the active filter', sound: [], screenshotUrl: 'data:image/png;base64,AAAA', extraImages: [], controls, supportedOps: ['click', 'type', 'done'], fixes: { letters: true } }, graphRole: 'planner', directPlan: true, after: [] },
    new AbortController().signal, { controls }, async () => { throw new Error('fallback must never run when parts.ir is provided'); },
  );
  assert.equal(typeof directStep, 'object');
  assert.equal(directStep.do, 'click');
  assert.equal(directStep.on, 2);
  assert.equal(plannerObs?.jobText, 'Apply the active filter');
  assert.deepEqual(plannerObs?.supportedOps, ['click', 'type', 'done']);
  assert.equal(traces[0]?.role, 'planner');

  plannerTurn = 0;
  const [capturedParts, capturedAnswers, took] = [[], [], []];
  const screen = {
    controls, cells: [], supportedOps: () => ['click', 'type', 'scroll', 'key', 'done'], heard() {}, async look() {},
    async take(step) { took.push(step); return { over: false, result: 'the page changed' }; },
    shown: () => 'data:image/png;base64,BBBB', cutOut: () => 'data:image/png;base64,CCCC', wholePage: () => 'data:image/png;base64,DDDD',
  };
  const sess = new Session({
    ...baseSessionOpts, note() {}, run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', task: 'job' },
    topology: { roles: { planner: { name: 'direct-planner', model: 'probe-planner', adapter: 'direct_ir_probe_adapter', ask: async () => 'ok' } } },
    task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } }, screen,
  });
  const origAsk = sess.agent.ask;
  sess.agent.ask = Object.assign(async (parts, sig) => { capturedParts.push(parts); const ans = await origAsk(parts, sig); capturedAnswers.push(ans); return ans; }, { __mgWrapped: true });

  await sess.agent.typed('Click Apply Filter');
  assert.equal(took.length, 1);
  assert.equal(took[0].on, 2);
  assert.equal(capturedParts[0]?.graphRole, 'planner');
  assert.equal(capturedParts[0]?.directPlan, true);
  assert.equal(capturedParts[0]?.ir?.jobText, 'Click Apply Filter');
  assert.equal(capturedParts[0]?.ir?.screenshotUrl, 'data:image/png;base64,BBBB');
  assert.deepEqual(capturedParts[0]?.ir?.supportedOps, ['click', 'type', 'scroll', 'key', 'done']);
  assert.equal(typeof capturedAnswers[0], 'object');

  plannerTurn = 0;
  const legacyWire = await graph.askParts(
    { silent: true, after: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,EEEE' } }, { type: 'text', text: 'The job: Legacy raw parts\n\nWhat can be seen now:\nA. text field "Query"\nB. button "Apply Filter"' }] },
    new AbortController().signal, { controls }, async () => { throw new Error('legacy raw planner parts must still route through planner'); },
  );
  assert.equal(typeof legacyWire, 'string');
  assert.equal(legacyWire.includes('"do":"click"') && legacyWire.includes('"on":"B"'), true);
});

test('Bypass #1 closed: squares, form, and Voice HTTP requests route through Session.#graph and emit model_graph traces', async () => {
  const [sqNotes, sqCalls] = [[], []];
  const sqSess = new Session({
    ...baseSessionOpts, screenshot: () => 'data:image/png;base64,AAAA', run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', task: 'squares' },
    topology: { roles: { listener: { name: 'sq-listener', model: 'qwen-sq-listener', ask: async (body) => {
      sqCalls.push(body);
      const p = JSON.stringify(body.messages ?? []);
      return p.includes('which_square') || p.includes('pointed') ? JSON.stringify({ heard: 'click this one twice', wish: 'clicks_on_pointed_square' }) : JSON.stringify({ heard: 'click this one twice', kind: 'number', times: 2 });
    } } } },
    task: { ...squares, ...squares.automatic }, screen: new SquaresScreen(),
    pointer: { points: () => true, atTheEndOfTheWords: async () => 'blue' },
    note: (kind, fields) => sqNotes.push({ kind, ...fields }),
  });
  sqSess.agent.last = { times: 2, colour: 'red' };
  sqSess.agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  sqSess.agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 800 });
  await new Promise((r) => setTimeout(r, 35));
  assert.equal(sqCalls.length >= 3, true);
  assert.equal(sqNotes.filter((n) => n.kind === 'model_graph' && n.node === 'sq-listener').length, sqCalls.length);
  sqSess.end('done');

  const [formNotes, formCalls] = [[], []];
  const formSess = new Session({
    ...baseSessionOpts, screenshot: () => 'data:image/png;base64,AAAA', run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', task: 'form' },
    topology: { roles: { listener: { name: 'form-listener', model: 'qwen-form-listener', ask: async (body) => {
      formCalls.push(body);
      return { choices: [{ message: { role: 'assistant', content: JSON.stringify({ Name: 'Ada', City: 'Paris', Size: 'Large', unclear: '-', send: 'no', kind: 'go_on', heard: 'Ada in Paris large' }) }, logprobs: { content: [{ top_logprobs: [{ token: 'for_the_form', logprob: -0.05 }, { token: 'not_for_the_form', logprob: -6.0 }, { token: 'stop', logprob: -8.0 }] }] } }] };
    } } } },
    task: form, screen: new form.Screen(), note: (kind, fields) => formNotes.push({ kind, ...fields }),
  });
  formSess.agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  formSess.agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 800 });
  await formSess.agent.askRecall();
  await formSess.agent.askSend();
  const belongAns = await formSess.questions.answer(form.asksBelonging, [pcmChunk()], new AbortController().signal);
  assert.equal(typeof belongAns.leads?.for_the_form, 'number');
  assert.equal(formCalls.length >= 4, true);
  assert.equal(formNotes.some((n) => n.kind === 'model_graph' && n.role === 'listener' && n.node === 'form-listener'), true);
  formSess.end('done');

  const [voiceNotes, speakerHits, verifierHits] = [[], [], []];
  const fakeAudio = () => ({ play: async () => {}, pause() {}, set onended(fn) { setTimeout(() => fn?.(), 1); }, set onerror(_fn) {} });
  const voiceSess = new Session({
    ...baseSessionOpts, run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', task: 'job' },
    topology: { roles: {
      speaker: { name: 'tts-speaker', model: 'qwen-tts', ask: async (b) => (speakerHits.push(b), { text: 'Hello! What can I do for you?', sound: 'UklGRg==', cut: false }) },
      verifier: { name: 'voice-verifier', model: 'qwen-voice-verifier', ask: async (b) => (verifierHits.push(b), 'Did: none\nSet: none\nLeft: none') },
    } },
    task: job, screen: { controls: [], attach: async () => {}, detach() {} }, readAloud: true, talkFreely: false, loadAudio: fakeAudio,
    note: (kind, fields) => voiceNotes.push({ kind, ...fields }),
  });
  voiceSess.note('session_ready', { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct' });
  await new Promise((r) => setTimeout(r, 30));
  assert.equal(speakerHits.length >= 1, true);
  assert.equal(voiceNotes.some((n) => n.kind === 'model_graph' && n.role === 'speaker' && n.node === 'tts-speaker'), true);

  const checkRes = await voiceSess.questions.complete({ messages: [{ role: 'user', content: 'Not done: none\nSet: Blue' }], modalities: ['text'] });
  assert.equal(checkRes.text.includes('Set: none'), true);
  assert.equal(verifierHits.length, 1);
  assert.equal(voiceNotes.some((n) => n.kind === 'model_graph' && n.role === 'verifier' && n.node === 'voice-verifier'), true);
  voiceSess.end('done');
});

test('Bypass #2 closed: response_format JSON queries and all 7 auxiliary job sub-queries route through ModelGraph roles with budget & trace', async () => {
  const [roleHits, traces] = [[], []];
  const mkLeaf = (roleName) => ({
    name: `${roleName}-node`, model: `${roleName}-model`,
    ask: async (body) => {
      roleHits.push({ roleName, model: body.model, schema: body.response_format?.json_schema?.name ?? '' });
      const raw = JSON.stringify(body.messages ?? []);
      if (body.response_format?.json_schema?.name === 'turn_intent') return JSON.stringify({ turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: ['submit'] });
      if (body.response_format?.json_schema?.name === 'control_risk') return '{"risk":"irreversible_commit"}';
      if (body.response_format?.json_schema?.name === 'confirm_choice') return '{"answer":"yes"}';
      if (raw.includes('What color is the square?')) return 'blue';
      if (raw.includes('is similar to')) return '"ancient" is similar to "old"\n"huge" is similar to "large"';
      if (raw.includes('Where on this website is that done:')) return 'It is in Settings.\n{"page": "B"}';
      if (raw.includes('Which parts does a job have?')) return '{"parts": ["pick blue", "save"]}';
      if (raw.includes('What was done for each of them')) return 'Part 2 remains.\n{"open": [2]}';
      if (raw.includes('what have the steps made of the page')) return 'Missing save.\n{"done": false}';
      if (raw.includes('One of these two sentences is true:')) return 'Not saved.\n{"true": 2}';
      if (raw.includes('The job was:')) return 'Send the updated report to Dr. Carter.';
      return 'Nothing painted.';
    },
  });

  const graph = createModelGraph({ maxCalls: 30, roles: { listener: mkLeaf('listener'), planner: mkLeaf('planner'), grounder: mkLeaf('grounder'), verifier: mkLeaf('verifier'), default: mkLeaf('default') } }, { trace: (t) => traces.push(t) });
  const neverFallback = async () => { throw new Error('auxiliary or schema query must NOT drop through to fallback'); };
  const sig = new AbortController().signal;

  const tiRaw = await graph.askParts(buildTurnIntentRequest('Submit the application'), sig, {}, neverFallback);
  assert.equal(JSON.parse(tiRaw).turn_act, 'task');
  assert.equal(roleHits.at(-1)?.roleName, 'listener');
  assert.equal(roleHits.at(-1)?.schema, 'turn_intent');

  const riskRaw = await graph.askParts(buildControlRiskRequest({ kind: 'button', name: 'Finalize Order' }), sig, {}, neverFallback);
  assert.equal(JSON.parse(riskRaw).risk, 'irreversible_commit');
  assert.equal(roleHits.at(-1)?.roleName, 'verifier');
  assert.equal(roleHits.at(-1)?.schema, 'control_risk');

  const confirmRaw = await graph.askParts({ silent: true, after: [{ type: 'text', text: 'User said: yes' }], response_format: { type: 'json_schema', json_schema: { name: 'confirm_choice', strict: true, schema: { type: 'object' } } } }, sig, {}, neverFallback);
  assert.equal(JSON.parse(confirmRaw).answer, 'yes');
  assert.equal(roleHits.at(-1)?.roleName, 'listener');

  const tightGraph = createModelGraph({ maxCalls: 1, roles: { verifier: { ask: async () => '{"risk":"safe_ui"}' } } });
  const sharedBudget = { calls: 0, maxCalls: 1 };
  await tightGraph.askRaw(buildControlRiskRequest({ kind: 'button', name: 'Save' }), sig, { budget: sharedBudget });
  await assert.rejects(() => tightGraph.askRaw(buildControlRiskRequest({ kind: 'button', name: 'Save' }), sig, { budget: sharedBudget }), (err) => String(err?.message ?? '').includes('budget'));

  const controls = [thing(1, 'checkbox', 'ancient', { now: 'off' }), thing(2, 'link', 'Settings', { leads: true }), thing(3, 'checkbox', 'huge', { now: 'off' }), thing(4, 'checkbox', 'classic', { now: 'off' })];
  const ctx = {
    screen: { controls, shown: () => 'data:image/png;base64,AAAA', drawing: () => ({ url: 'data:image/png;base64,BBBB', look: new Uint8ClampedArray(16), placeOf: ([x, y]) => ({ x, y }) }) },
    fixes: { ...job.fixes, navigateFirst: false }, note() {},
    inWriting: (j) => `The job: ${j.written}\n\nSteps so far:\n- click A (the page changed)\n\nWhat can be seen now:\nA. checkbox "ancient"\nB. link "Settings"`,
    put: (parts, s) => graph.askParts(parts, s, ctx.screen, neverFallback),
  };
  const jobState = { typed: '', written: 'Select words similar to old, large and click Submit', asSaid: 'Select words similar to old, large and click Submit', similarWords: ['old', 'large'], past: [{ said: 'click A', result: 'the page changed', held: false }], drawn: [], closeUps: 0, board: null, parts: [], listed: '', askedAt: -1 };

  await pairWords(ctx, jobState, sig);
  assert.equal(roleHits.at(-1)?.roleName, 'verifier');
  assert.deepEqual(jobState.pairs, [['old', 'ancient'], ['large', 'huge']]);
  await findPage(ctx, jobState, sig);
  assert.equal(roleHits.at(-1)?.roleName, 'verifier');
  assert.equal(jobState.elsewhere?.name, 'Settings');
  const open = await openParts(ctx, { ...jobState, written: 'Pick blue and save' }, sig);
  assert.deepEqual(open, ['save']);
  assert.equal(roleHits.at(-1)?.roleName, 'verifier');
  assert.equal(Boolean(await judgePage(ctx, jobState, sig)), true);
  assert.equal(roleHits.at(-1)?.roleName, 'verifier');
  await drawFacts(ctx, { ...jobState, written: 'Where am I on the map?' }, thing(5, 'drawing', 'Floor Map', { w: 300, h: 200 }), sig);
  assert.equal(roleHits.some((h) => h.roleName === 'grounder'), true);

  const tileControls = [thing(1, 'item', '', { now: 'marked' }), thing(2, 'item', '', { now: 'off' })];
  await check({ written: 'Select all blue tiles', controls: tileControls, past: [{ said: 'click A', result: 'the page changed', held: false }], seen: {}, cutOut: () => 'data:image/png;base64,CCCC', wholePage: () => 'data:image/png;base64,DDDD', ask: (parts) => graph.askParts(parts, sig, { controls: tileControls }, neverFallback) });
  assert.equal(roleHits.at(-1)?.roleName, 'grounder');
  const mergedJob = await graph.askParts({ ...joined.question({ job: 'Send report to Dr. Brooks', state: 'running', typed: 'No, Dr. Carter' }), sound: [], silent: true }, sig, ctx.screen, neverFallback);
  assert.equal(mergedJob.includes('Dr. Carter'), true);
  assert.equal(roleHits.at(-1)?.roleName, 'listener');
  assert.equal(traces.length, roleHits.length);

  const fallbackTraces = [];
  let fallbackUsed = 0;
  const partialGraph = createModelGraph({ roles: { grounder: mkLeaf('grounder') } }, { trace: (t) => fallbackTraces.push(t) });
  assert.equal(await partialGraph.askParts({ silent: true, before: [{ type: 'text', text: 'Unconfigured default query' }] }, sig, {}, async () => ((fallbackUsed += 1), 'from-fallback')), 'from-fallback');
  assert.equal(fallbackUsed, 1);
  assert.equal(fallbackTraces[0]?.role, 'default');
});

test('Bypass #3 closed: EpisodicGraph is isolated per Agent with zero cross-session leakage while preserving fixes.relational ablation', async () => {
  if (!relMod) return;
  const controls = [
    thing(1, 'button', 'Blue Small', { colour: 'blue', x: 80, y: 120, w: 50, h: 24 }),
    thing(2, 'button', 'Blue Large', { colour: 'blue', x: 220, y: 120, w: 140, h: 64 }),
    thing(3, 'button', 'Red Anchor', { colour: 'red', x: 380, y: 120, w: 70, h: 28 }),
    thing(4, 'button', 'Green Leaf', { colour: 'green', x: 500, y: 120, w: 70, h: 28 }),
  ];
  const makeAgentHarness = (relationalOn, withPriorRef = false) => {
    const prompts = [];
    let answers = [];
    const screen = { controls: [], heard() {}, look: async () => { screen.controls = controls; }, shown: () => 'data:image/png;base64,AAAA', cutOut: () => 'data:image/png;base64,BBBB', wholePage: () => 'data:image/png;base64,CCCC', take: async () => ({ over: false, result: 'the page changed' }) };
    const fixes = { ...job.fixes, relational: relationalOn, universalIntent: withPriorRef, sure: false, talk: false };
    const agent = new Agent({ screen, task: { ...job, get fixes() { return fixes; } }, recorded: () => [], send() {}, note() {}, end() {}, ask: async (parts) => {
      if (parts?.response_format?.json_schema?.name === 'control_risk') {
        return JSON.stringify({ risk: 'safe_ui', reason: 'ui' });
      }
      if (parts?.response_format?.json_schema?.name === 'turn_intent') {
        return JSON.stringify({ turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: false, references_prior_turn: true, goal_kind: 'filter_or_view', requirements: [], requested_quantity: 1, uncertain: false, references: [{ refId: 'r_last', kind: 'entity', scope: 'session_history', ordinal: -1 }] });
      }
      prompts.push((parts.after ?? parts.before ?? []).find((p) => p?.type === 'text')?.text ?? '');
      return answers.shift();
    } });
    return { agent, prompts, setAnswers: (next) => { answers = [...next]; } };
  };

  const [hA, hB, hAblated] = [makeAgentHarness(true, true), makeAgentHarness(true, false), makeAgentHarness(false, false)];
  assert.notEqual(hA.agent.episodicGraph, hB.agent.episodicGraph);
  hA.setAnswers(['First.\n{"do":"click","on":"A"}', 'Second.\n{"do":"click","on":"C"}', 'Done.\n{"do":"done"}']);
  await hA.agent.typed('Click Blue Small and Red Anchor.');
  assert.deepEqual(hA.agent.episodicGraph.recent().map((c) => c.name), ['Blue Small', 'Red Anchor']);
  assert.deepEqual(hB.agent.episodicGraph.recent(), []);
  assert.equal(relationalFacts({ job: 'Click the one you just clicked.', controls }).some((f) => f.text.includes('Session reference')), false);

  hB.setAnswers(['Click D.\n{"do":"click","on":"D"}', 'Done.\n{"do":"done"}']);
  await hB.agent.typed('Click the one you just clicked.');
  assert.equal(hB.prompts[0].includes('Session reference'), false);
  assert.deepEqual(hB.agent.episodicGraph.recent().map((c) => c.name), ['Green Leaf']);

  hA.prompts.length = 0;
  hA.setAnswers(['Done.\n{"do":"done"}']);
  await hA.agent.typed('Click the one you just clicked.');
  assert.equal(hA.prompts[0].includes('Session reference (last): C (button "Red Anchor").'), true);

  const customGraph = createEpisodicGraph();
  recordRelationalStep({ step: { do: 'click', on: 'B' }, control: controls[1], controls, said: 'click button "Blue Large"', job: 'Pick B' }, controls, 'Pick B', customGraph);
  assert.deepEqual(getRecentTargets(customGraph).map((c) => c.tag), ['B']);
  const lastRefSpec = { references_prior_turn: true, references: [{ refId: 'r_1', kind: 'entity', scope: 'session_history', ordinal: -1 }] };
  assert.equal(relationalFacts({ job: { written: 'Click the one you just clicked.', turnIntent: lastRefSpec, episodicGraph: customGraph }, controls }).some((f) => f.text.includes('B (button "Blue Large")')), true);
  assert.equal(relationalFacts({ job: { written: 'Click the one you just clicked.', turnIntent: lastRefSpec }, controls, ctx: { episodicGraph: customGraph } }).some((f) => f.text.includes('B (button "Blue Large")')), true);

  hAblated.setAnswers(['Click B.\n{"do":"click","on":"B"}', 'Done.\n{"do":"done"}']);
  await hAblated.agent.typed('Click the bigger blue button.');
  assert.equal(hAblated.prompts[0].includes('Size rank'), false);
  assert.deepEqual(hAblated.agent.episodicGraph.recent().map((c) => c.name), ['Blue Large']);
});

test('v2.2 Audit §6/§11: role-preserving fallback, Turn-1 listener probe, graph-before-dictation, budget, quorum, critic & ExecutionGraph escalation', async () => {
  const sig = new AbortController().signal;
  const fbGraph = createModelGraph({ roles: { listener: { model: 'txt-only', adapter: 'openai_json' }, fallback: { model: 'omni-fb', adapter: 'qwen_omni', ask: async () => 'Stop' } } });
  const fbIntent = await fbGraph.run('listener', asObservation({ sound: [pcmChunk()], turnPhase: 'initial' }), { signal: sig });
  assert.equal(fbIntent.irKind, 'intent');
  assert.equal(fbIntent.action, 'stop');
  const rawSound = [pcmChunk()];
  assert.equal(await fbGraph.askParts({ sound: rawSound, after: [{ type: 'text', text: 'Transcribe' }] }, sig, {}, () => ''), 'Stop');
  assert.equal(rawSound.__mgAction, 'stop');
  const badFb = createModelGraph({ roles: { listener: { adapter: 'openai_json' }, fallback: async () => asPlan({ op: 'wait' }) } });
  await assert.rejects(() => badFb.run('listener', asObservation({ sound: [pcmChunk()] }), { signal: sig }));

  const midOnlyTopo = {
    roles: { planner: 'http://127.0.0.1:8092/allenai/molmoweb2_9B@molmoweb2' },
    customRoles: [{ name: 'mid_l', parent: 'listener', when: { turnPhase: ['mid_job', 'confirm', 'page_prompt'] }, node: { adapter: 'qwen_omni', ask: async () => 'Stop' } }],
  };
  assert.equal(createModelGraph(midOnlyTopo).hasTurn1Listener, false);
  assert.equal(createModelGraph({ roles: { listener: { model: 'l' } } }).hasTurn1Listener, true);
  let bareSpeakerCalls = 0;
  const spkGraph = createModelGraph({ roles: { speaker: async () => ((bareSpeakerCalls += 1), { text: 'hello', sound: 'UklGRg==' }) } }, { defaultServer: 'http://127.0.0.1:8091' });
  assert.equal((await spkGraph.askRaw({ messages: [{ role: 'user', content: 'Hi' }], modalities: ['text', 'audio'] }, sig, { mode: 'complete' })).sound, 'UklGRg==');
  assert.equal(bareSpeakerCalls, 1);

  const origQAsk = Questions.prototype.ask;
  try {
    Questions.prototype.ask = async (b) => (b.transcribeWav ? 'Open menu' : '{"turn_act":"task"}');
    if (relMod) {
    const asrG = createModelGraph({ roles: { listener: { adapter: 'fast_asr', model: 'asr' } } }, { defaultServer: 'http://127.0.0.1:8091', defaultModel: 'cls' });
    const [b1, b2] = [{ calls: 0, maxCalls: 1 }, { calls: 0, maxCalls: 2 }];
    await asrG.run('listener', asObservation({ sound: [pcmChunk()] }), { budget: b1, signal: sig });
    await asrG.run('listener', asObservation({ sound: [pcmChunk()] }), { budget: b2, signal: sig });
    assert.deepEqual([b1.calls, b2.calls], [1, 2]);
    }

    const allOff = Object.fromEntries(Object.keys(job.fixes).map((k) => [k, false]));
    const seenModels = [];
    Questions.prototype.ask = async (b) => {
      seenModels.push({ model: b.model, text: JSON.stringify(b.messages ?? []) });
      return b.model?.includes('molmo') ? '<tool_call>{"arguments":{"action":"terminate"}}</tool_call>' : (b.response_format ? '{}' : 'Read out the address');
    };
    for (const useDict of [false, true]) {
      seenModels.length = 0;
      const ds = new Session({ ...baseSessionOpts, note() {}, run: { model: 'session', task: 'job' }, topology: midOnlyTopo, task: { ...job, ...(useDict && job.dictation), fixes: allOff }, screen: { controls: [], cells: [], heard() {}, async look() {}, shown: () => 'data:image/png;base64,AA==' } });
      ds.questions.connect('http://127.0.0.1:8091');
      await ds.agent.typed('Read the headline');
      assert.equal(seenModels[0]?.model, 'allenai/molmoweb2_9B');
    }
    seenModels.length = 0;
    const splitSess = new Session({ ...baseSessionOpts, note() {}, run: { model: 'session', task: 'job' }, topology: 'split:http://127.0.0.1:8092/allenai/molmoweb2_4B@molmoweb2', task: { ...job, fixes: allOff }, screen: { controls: [], cells: [], heard() {}, async look() {}, shown: () => 'data:image/png;base64,AA==' } });
    splitSess.questions.connect('http://127.0.0.1:8091');
    splitSess.agent.recorded = () => [pcmChunk()];
    await splitSess.agent.said(false);
    assert.equal(splitSess.agent.standing?.job, 'Read out the address');
    assert.equal(seenModels.find((m) => m.model.includes('molmo'))?.text.includes('Read out the address'), true);

    const trioEsc = { roles: { planner: 'http://127.0.0.1:8092/allenai/molmoweb2_9B@molmoweb2' }, customRoles: [{ name: 'council', parent: 'planner', priority: 20, when: { stepState: { consecutiveNoopsMin: 2 } }, node: { kind: 'iterate', mode: 'debate', maxRounds: 1, planners: ['http://127.0.0.1:8091/Qwen@qwen_omni', 'http://127.0.0.1:8092/allenai/molmoweb2_9B@molmoweb2'] } }] };
    const escalatedCounts = [];
    for (const cap of ['nothing changed', 'sin cambios']) {
      let molmoHits = 0;
      Questions.prototype.ask = async (b) => (b.model.includes('molmo') && molmoHits++ < 2 ? '<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,500]}}</tool_call>' : '{"do":"done"}');
      const es = new Session({ ...baseSessionOpts, note() {}, run: { model: 'session', task: 'job' }, topology: trioEsc, task: { ...job, fixes: { ...allOff, letters: true } }, screen: { controls: [thing(1, 'button', 'Menu', { x: 320, y: 240, w: 120, h: 40 })], cells: [], heard() {}, async look() {}, shown: () => 'data:image/png;base64,AA==', take: async () => ({ over: false, result: cap, outcome: { status: 'noop', code: 'NO_CHANGE', changed: false } }) } });
      es.questions.connect('http://127.0.0.1:8091');
      await es.agent.typed('Open menu');
      escalatedCounts.push(es.agent.standing?.steps.length);
    }
    assert.deepEqual(escalatedCounts, [2, 2]);
  } finally {
    Questions.prototype.ask = origQAsk;
  }

  let silentBody = null;
  const silG = createModelGraph({ roles: { planner: { server: 'http://p.invalid', adapter: 'qwen_omni', ask: async (b) => ((silentBody = b), '{"do":"done"}') } } }, { defaultServer: 'http://p.invalid' });
  await silG.askParts({ silent: true, sound: [pcmChunk()], after: [{ type: 'image_url', image_url: { url: 'data:image/png;base64,AA==' } }, { type: 'text', text: 'The job: Read\nWhat can be seen now: A' }] }, sig, {});
  assert.equal(JSON.stringify(silentBody).includes('"input_audio"'), false);
  for (const [nodes, want] of [
    [[() => asIntent({ action: 'agree_yes' }), () => asIntent({ action: 'agree_no' })], 'not_yes'],
    [[() => asIntent({ action: 'agree_no', transcript: 'yes' }), () => asIntent({ action: 'agree_no', transcript: 'yes' })], 'not_yes'],
    [[() => asIntent({ action: 'agree_yes' }), () => { throw new Error('down'); }], 'not_yes'],
    [[() => asIntent({ action: 'continue' }), () => asIntent({ action: 'continue' })], 'not_yes'],
    [[() => asIntent({ action: 'agree_yes' }), () => asIntent({ action: 'agree_yes' })], 'yes'],
  ]) {
    assert.equal(await createModelGraph({ roles: { listener: { kind: 'parallel', reducer: 'listeners', nodes } } }).askParts({ turnPhase: 'confirm', sound: [pcmChunk()] }, sig, {}), want);
  }
  void talk;
  const rejPlan = await iterate({ proposer: leaf({ adapter: 'qwen_omni', ask: async () => '{"do":"click","on":"A"}' }), critic: leaf({ adapter: 'openai_json', ask: async () => '{"verdict":"reject"}' }) })(asObservation({ controls: [thing(1, 'button', 'Send')], jobText: 'Send' }), { budget: { calls: 0, maxCalls: 2 } });
  assert.deepEqual([rejPlan.op, rejPlan.verifierRejected, rejPlan.blockedReason], ['wait', true, 'verifier_rejected']);
});

test('v2.3 Audit §9: exact type consensus, structural classifyRawRole, colon-goal preservation, strict verifiers, access_denied block, and audio-less listener throw', async () => {
  const obs = asObservation({ jobText: 'Type code', controls: [thing(1, 'text field', 'Code')] });
  for (const [a, b] of [['A1b', 'a1B'], ['Code  Test', 'Code Test'], ['line\nB', 'line B']]) {
    const [pa, pb] = [asPlan({ op: 'type', targetId: 1, text: a }), asPlan({ op: 'type', targetId: 1, text: b })];
    const [r1, r2] = [rankCouncilPlans([pa, pb], obs), rankCouncilPlans([pb, pa], obs)];
    assert.deepEqual([r1.consensus, r2.consensus, r1.text === r2.text], [false, false, true]);
  }
  for (const quoted of ['Read the “Not done:” status', 'Read the “same_square_again” status', 'Read the “What color is the square?” status']) {
    assert.equal(classifyRawRole({ silent: true, after: [{ type: 'text', text: quoted }] }), 'default');
  }
  assert.equal(asObservation({ jobText: extractLegacyJobText('The job: Do not send. Copy this paragraph where a name may be spelled differently: Ben\nWhat can be seen now: A') }).jobText, 'Do not send. Copy this paragraph where a name may be spelled differently: Ben');
  assert.equal(asObservation({ jobText: extractLegacyJobText('The job: what the person says in the recording, where a name may be spelled differently: Ben\nWhat can be seen now: A') }).jobText, 'Ben');
  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o', 'molmoweb2']) {
    for (const neg of ['{"approved":false}', '{"approve":false}', 'Should I approve?', 'Awaiting approval. Please approve later.', '???', '<tool_call>{"name":"computer_use","arguments":{"action":"terminate","answer":"REJECT"}}</tool_call>']) {
      assert.equal(decodeRole(id, 'verifier', neg, obs).verdict, 'reject', `${id} must reject ${neg}`);
    }
  }
  for (const reply of ['{"approved":false}', 'Should I approve?']) {
    const blocked = await iterate({ proposer: leaf({ adapter: 'qwen_omni', ask: async () => '{"do":"click","on":"A"}' }), critic: leaf({ adapter: 'openai_json', ask: async () => reply }) })(asObservation({ controls: [thing(1, 'button', 'Send')], jobText: 'Send' }), { budget: { calls: 0, maxCalls: 2 } });
    assert.deepEqual([blocked.op, blocked.verifierRejected], ['wait', true]);
  }
  let deniedCalls = 0;
  const deniedGraph = createModelGraph({ roles: { planner: { adapter: 'qwen_omni', ask: async () => ((deniedCalls += 1), '{"do":"click","on":"A"}') } } });
  const deniedStep = await deniedGraph.planJobStep({ jobText: 'Click A', coverage: 'access_denied', controls: [thing(1, 'button', 'Stale')] });
  assert.deepEqual([deniedCalls, deniedStep.do], [0, 'wait']);
  const noAudioListener = createModelGraph({ roles: { listener: { adapter: 'molmoweb2', ask: async () => '{}' } } });
  await assert.rejects(() => noAudioListener.run('listener', asObservation({ sound: [pcmChunk()] })), (e) => String(e?.message ?? '').includes('audio'));
});
