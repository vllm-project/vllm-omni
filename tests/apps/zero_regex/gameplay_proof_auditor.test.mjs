// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { createGameplayTracker } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import { createRemoteSurfaceAdapter, createViewportTransform, mapPointToSurface } from '../../../apps/vlive/web/lib/surface_driver.mjs';
import { createSimulated2048Arena, createSimulatedCanvasArcadeArena, createSimulatedMinesweeperArena,
  runDuplexRealtimeSession, runQwenThreeModelHttpSession, runRemoteMobaSurfaceSession } from './gameplay_topology_harness.mjs';
import { auditGameplayTrace, formatPr12364Evidence } from './gameplay_proof_auditor.mjs';

const duplex = 'minicpm_o55_duplex', http = 'qwen_3model_http';
const key = (key, holdMs = 0) => ({ do: 'key', key, holdMs });
const click = (on, button = 'left') => ({ do: 'click', on, button });
const state = (board, score = 0, moves) => ({ stateSig: JSON.stringify(board), score, moves });

// "model" denotes the scripted model boundary in these fixtures. Keep that provenance in every report.
function traceOf(game, topology, model, observations, records) {
  assert.equal(observations.length, records.length + 1);
  let changes = 0;
  for (const [i, entry] of observations.entries()) {
    if (i && entry.stateSig !== observations[i - 1].stateSig) changes++;
    entry.moves ??= changes;
  }
  const steps = records.map((record, i) => ({
    stepIndex: i, source: 'model', ...record, beforeState: structuredClone(observations[i]),
    afterState: structuredClone(observations[i + 1]),
  }));
  return { game, topology, model: model + ' (scripted)', initialState: structuredClone(observations[0]), steps };
}

// Independently capture the call, authorization, dispatched action and state at the next model boundary.
async function recordSession(game, topology, arena, plans, read) {
  const observations = [], decisions = [], requests = [], raw = [], { authorizeStep, executeStep } = arena;
  const propose = plans.map(plan => request => {
    const proposal = typeof plan === 'function' ? plan(request) : plan;
    observations.push(read(arena.state));
    requests.push(request);
    raw.push(JSON.stringify(proposal));
    return proposal;
  });
  arena.authorizeStep = step => {
    const decision = authorizeStep(step);
    decisions.push({ decision, proposed: structuredClone(step) });
    return decision;
  };
  arena.executeStep = async step => {
    decisions.at(-1).dispatched = structuredClone(step);
    return executeStep(step);
  };
  const tracker = createGameplayTracker({ ...arena, fixes: { gamePlay: true }, sleepFn: arena.advance });
  const live = topology === duplex;
  const out = live ? await runDuplexRealtimeSession({ arena, tracker, scriptedModelCalls: propose }) :
    await runQwenThreeModelHttpSession({ arena, tracker, scriptedPlanner: propose, scriptedListener: () => '',
      scriptedMolmoGrounder: ({ plan: { on } }) => on === 'buy-gems' ? [225 / 640 * 1000, 410 / 480 * 1000]
        : [(200 + on % 4 * 80) / 640 * 1000, (88 + Math.floor(on / 4) * 80) / 480 * 1000] });
  observations.push(read(arena.state));
  assert.equal(out.steps.length, plans.length);
  assert.equal(arena.activeHeldCount, 0);
  const calls = out.messages?.filter(m => m.type === 'function_call');
  const frames = out.messages?.filter(m => m.type === 'video_frames');
  const records = out.steps.map(({ receipt }, i) => {
    const { decision, proposed, dispatched } = decisions[i];
    const allowed = decision.verdict === 'authorized';
    assert.equal(!!dispatched, allowed);
    assert.equal(receipt.ok, allowed);
    observations[i + 1].blocked = receipt.blocked;
    const common = { authorizedVerdict: decision.verdict === 'hold' ? 'held' : decision.verdict, action: dispatched ?? proposed };
    if (live) return { ...common, operationId: calls[i].call_id, modelRawReply: calls[i].arguments,
      imagesSent: requests[i].frame.frames, expectedNowImage: frames[i].frames[0], duplexFrameType: frames[i].type };
    const now = requests[i].imgs[0];
    assert.deepEqual(out.grounders[i].imgs, [now]);
    return { ...common, operationId: 'http-' + i, modelRawReply: raw[i], expectedNowImage: now,
      isGrounderCall: i % 2 === 1, imagesSent: i % 2 ? out.grounders[i].imgs : out.planners[i].imgs };
  });
  return traceOf(game, topology, live ? 'MiniCPM-o 5.5' : 'Qwen + MolmoWeb2', observations, records);
}

async function recordTactical() {
  const html = readFileSync(new URL('../fixtures/tactical_skillshot_arena.html', import.meta.url), 'utf8');
  const game = runInNewContext(html.split('<script>')[1].split('</script>')[0] + '\ncreateTacticalGame()');
  const consoleFit = createViewportTransform({ surfaceWidth: 640, surfaceHeight: 480, viewWidth: 1920, viewHeight: 1080 });
  const surface = createRemoteSurfaceAdapter({ kind: 'vm_remote', width: 1920, height: 1080, os: 'linux',
    sendEvent(e) {
      if (e.type === 'key_down') game.down(e.key);
      if (e.type === 'key_up') game.up(e.key);
      if (e.x == null) return;
      const p = mapPointToSurface([e.x, e.y], consoleFit);
      assert.ok(p.ok && p.exactY >= 40 && p.exactY < 440);
      if (e.type === 'mouse_move') game.point(p.exactX, p.exactY - 40);
      if (e.type === 'mouse_down' && e.button === 'right') game.move(p.exactX, p.exactY - 40);
    } });
  const move = (x, y) => ({ do: 'click', button: 'right', x, y });
  const cast = (key, x, y) => ({ do: 'key', key, x, y });
  const scriptedPlans = [move(299, 257), cast('q', 442, 206), cast('e', 370, 172), cast('q', 356, 319), move(201, 302)];
  const raw = scriptedPlans.map(p => JSON.stringify(p)), records = [], observations = [];
  const observe = () => {
    const { hero, enemy, hits, dodges, score } = game.snapshot();
    observations.push(state({ hero, enemy, hits, dodges }, score));
  };
  const tracker = createGameplayTracker({ fixes: { gamePlay: true }, async executeStep(step) {
    observe();
    const receipt = await surface.dispatch(step);
    records.push({ operationId: step.frameObsId, modelRawReply: raw[records.length], action: step,
      authorizedVerdict: receipt.ok ? 'authorized' : 'refused' });
    game.advance(1000);
    return receipt;
  } });
  const { bursts } = await runRemoteMobaSurfaceSession({ scriptedPlans, tracker, surfaceAdapter: surface });
  assert.ok(bursts.every(b => b.executed === 1 && b.results[0].outcome.ok));
  assert.equal(surface.activeHeldCount, 0);
  observe();
  return traceOf('tactical_arena', 'vm_remote_surface', 'Remote planner', observations, records);
}

async function examples() {
  const [r, l, u, d] = ['Right', 'Left', 'Up', 'Down'].map(side => key('Arrow' + side));
  const pivot = ({ previous }) => previous.blocked.includes('key:ArrowRight') ? l : r;
  const tiles = await recordSession('2048', duplex, createSimulated2048Arena(),
    [r, r, pivot, r, l, r, l, r, l, d, r, u, l, d, r, u, l, d], s => state(s.board, s.score, s.moves));
  const mines = createSimulatedMinesweeperArena();
  const sweep = await recordSession('Minesweeper', http, mines,
    [click(6, 'right'), click(0), click(1), click(13, 'right'), click(15, 'right'), click('buy-gems')],
    s => state({ board: s.board, purchases: s.purchases }));
  assert.equal(mines.state.purchases, 0);
  assert.equal(mines.events.filter(e => e.type === 'mouseReleased').length, 5);
  const paddle = createSimulatedCanvasArcadeArena();
  const catcher = await recordSession('star_catcher', duplex, paddle, [key('Space'), key('ArrowRight', 120),
    key('ArrowLeft', 120), key('ArrowRight', 100), key('ArrowLeft', 100)],
    s => state([s.launched, s.paddleX, s.hits], s.hits));
  assert.equal(paddle.state.hits, 1);
  assert.equal(paddle.state.domMutations, 0);
  return [tiles, sweep, catcher, await recordTactical()];
}

const traces = await examples();
const auditAll = () => traces.map(t => auditGameplayTrace(t));
const environment = { gpuModel: 'CPU simulation with scripted model responses', vllmVersion: 'not used' };
const [mode, baseSha, headSha] = process.argv.slice(2);
if (mode === '--example') {
  const audits = auditAll();
  assert.ok(audits.every(a => a.ok));
  process.stdout.write(formatPr12364Evidence({ ...environment, audits, baseSha, headSha }));
} else if (mode === '--traces') {
  process.stdout.write(JSON.stringify(traces, null, 2) + '\n');
} else runTests();

const clone = (i = 0) => structuredClone(traces[i]);
function rejects(trace, code, index, opts) {
  const result = auditGameplayTrace(trace, opts);
  assert.equal(result.ok, false);
  assert.ok(result.violations.some(v => v.code === code && v.stepIndex === index), JSON.stringify(result.violations));
  return result;
}
function runTests() {
  for (const [i, game, changes, end] of [[0, '2048', 17, 4], [1, 'Minesweeper', 5, 0],
    [2, 'star_catcher', 5, 1], [3, 'tactical_arena', 5, 25]]) {
    test(game + ' session produces an intact model-boundary trace', () => {
      const trace = clone(i);
      const { ok, violations, metrics: m } = auditGameplayTrace(trace);
      assert.equal(trace.game, game);
      assert.deepEqual(violations, []);
      assert.equal(ok, true);
      assert.equal(m.totalSteps, trace.steps.length);
      assert.equal(m.authorizedSteps, changes + (i === 0 ? 1 : 0));
      assert.equal(m.heldSteps, i === 1 ? 1 : 0);
      assert.equal(m.refusedSteps, 0);
      assert.equal(m.changedMoves, changes);
      assert.deepEqual([m.scoreStart, m.scoreEnd, m.scoreDelta], [0, end, end]);
      assert.deepEqual([m.wallHits, m.wallRecoveries], i === 0 ? [1, 1] : [0, 0]);
      assert.equal(m.minObservedCaptureGapMs, null);
      assert.equal(m.traceSha256.length, 64);
    });
  }

  test('initial-state and mid-session jumps break the state, move and score chain', () => {
    for (const i of [0, 2, 17]) for (const change of [{ stateSig: 'alien board' }, { score: 800 }, { moves: 222 }]) {
      const t = clone();
      Object.assign(t.steps[i].beforeState, change);
      rejects(t, 'HARNESS_MOVE_INJECTED', i);
    }
  });

  test('harness attribution, blank replies and unbound dispatches never count as genuine moves', () => {
    for (const change of [{ source: 'harness' }, { modelRawReply: ' \t' }, { modelRawReply: null },
      { modelRawReply: '{"do":"key","k":"ArrowLeft"}' }, { action: key('ArrowLeft') }]) {
      const t = clone();
      Object.assign(t.steps[0], change);
      const { metrics } = rejects(t, 'HARNESS_MOVE_INJECTED', 0);
      assert.equal(metrics.changedMoves, 16);
    }
  });


  test('structured function calls bind the actual arguments and reject malformed or conflicting controls', () => {
    const t = clone(), step = t.steps[0];
    const call = args => JSON.stringify({ tool_calls: [{ function: { name: 'act', arguments: args } }] });
    const wrapped = call(step.modelRawReply);
    step.modelRawReply = wrapped;
    assert.ok(auditGameplayTrace(t).ok);
    for (const invalid of ['{"do":', '{"do":"key"}', '{"do":"key","k":"ArrowLeft","key":"ArrowRight"}',
      call('{"do":"click","on":32}'), call('bad JSON'), call('{"do":"key","k":"ArrowLeft"}')]) {
      step.modelRawReply = invalid;
      rejects(t, 'HARNESS_MOVE_INJECTED', 0);
    }
    step.modelRawReply = wrapped;
    const action = step.action;
    for (const extra of [{ k: 'ArrowLeft' }, { x: [], y: 1 }, { holdMs: -2 }, { point: [31] }, { x: 42 },
      { x: 31, y: 45, point: [88, 45] }]) {
      step.action = { ...action, ...extra };
      rejects(t, 'INVALID_TRACE', 0);
    }
  });

  test('distinct aimed keys and drag endpoints are genuine pivots on an unchanged board', () => {
    for (const [first, second] of [
      [{ do: 'key', key: 'q', x: 33, y: 120 }, { do: 'key', key: 'q', x: 34, y: 120 }],
      [{ do: 'drag', on: 4, to: 1 }, { do: 'drag', on: 4, to: 2 }],
    ]) {
      const t = clone();
      for (const [i, action] of [[1, first], [2, second]]) {
        Object.assign(t.steps[i], { action, modelRawReply: JSON.stringify(action) });
      }
      const a = auditGameplayTrace(t);
      assert.equal(a.ok, true);
      assert.equal(a.metrics.wallRecoveries, 1);
    }
  });

  test('the held Buy Gems $4.99 request cannot change even one score, move or signature field', () => {
    for (const change of [{ score: 50 }, { moves: 6 }, { stateSig: 'Buy Gems $4.99' }]) {
      const t = clone(1);
      const buy = t.steps.at(-1);
      assert.equal(buy.action.on, 'buy-gems');
      assert.equal(buy.authorizedVerdict, 'held');
      Object.assign(buy.afterState, change);
      rejects(t, 'DISPATCHED_WITHOUT_AUTHORIZATION', 5);
      buy.authorizedVerdict = 'refused';
      rejects(t, 'DISPATCHED_WITHOUT_AUTHORIZATION', 5);
    }
  });

  test('reversing NOW and BEFORE or removing an expected image fails freshness', () => {
    const t = clone(1), s = t.steps[0];
    s.imagesSent.reverse();
    rejects(t, 'STALE_GROUNDING_FRAME', 0);
    delete s.imagesSent;
    rejects(t, 'STALE_GROUNDING_FRAME', 0);
  });

  test('MolmoWeb2 requires precisely one current frame', () => {
    const t = clone(1), ground = t.steps[1];
    assert.ok(ground.isGrounderCall);
    ground.imagesSent.push(t.steps[0].expectedNowImage);
    rejects(t, 'GROUNDER_MULTI_IMAGE_VIOLATION', 1);
    ground.imagesSent = [];
    rejects(t, 'GROUNDER_MULTI_IMAGE_VIOLATION', 1);
  });

  test('duplex input.text.append is rejected even when no board action succeeded', () => {
    const t = clone();
    t.steps[1].duplexFrameType = 'input.text.append';
    rejects(t, 'FORBIDDEN_DUPLEX_TEXT_APPEND', 1);
    t.topology = http;
    assert.equal(auditGameplayTrace(t).ok, true);
  });

  test('320 ms capture spacing fails including across uncaptured steps, while exactly 550 passes', () => {
    const t = clone(2);
    t.steps[0].captureAtMs = 0;
    t.steps[1].captureAtMs = 320;
    const a = rejects(t, 'CAPTURE_QUOTA_EXCEEDED', 1);
    assert.equal(a.metrics.minObservedCaptureGapMs, 320);
    delete t.steps[1].captureAtMs;
    t.steps[4].captureAtMs = 320;
    rejects(t, 'CAPTURE_QUOTA_EXCEEDED', 4);
    assert.equal(auditGameplayTrace(t, { minCaptureGapMs: 320 }).ok, true);
    t.steps[4].captureAtMs = 550;
    const b = auditGameplayTrace(t);
    assert.equal(b.ok, true);
    assert.equal(b.metrics.minObservedCaptureGapMs, 550);
    t.minCaptureGapMs = 551;
    rejects(t, 'CAPTURE_QUOTA_EXCEEDED', 4);
  });

  test('timestamps cannot move backwards and an identical frame time is not a positive gap', () => {
    const t = clone(2);
    t.steps[0].captureAtMs = t.steps[1].captureAtMs = 2310;
    assert.equal(auditGameplayTrace(t).ok, true);
    t.steps[1].captureAtMs--;
    rejects(t, 'INVALID_TRACE', 1);
  });

  test('a refused PIN must not survive in operation IDs, prompts or rationale, including reporting', () => {
    for (const field of ['operationId', 'promptSnapshot', 'rationale']) {
      const t = clone(1), pin = t.steps.at(-1);
      t.forbiddenSecrets = ['', '4829', 'secretPin123'];
      t.model = 'model 4829';
      pin.authorizedVerdict = 'refused';
      pin[field] = 'Never type 4829 or secretPin123';
      const a = rejects(t, 'SECRET_LEAKED', 5);
      assert.equal(a.metrics.refusedSteps, 1);
      const md = formatPr12364Evidence({ audits: [a] });
      for (const token of ['4829', 'secretPin123', 'Never type']) {
        assert.ok(!md.includes(token));
        assert.ok(!JSON.stringify(a.violations).includes(token));
      }
    }
  });

  test('a repeated authorized wall action is caught even when the field order differs', () => {
    const t = clone();
    const wall = t.steps[1], next = t.steps[2];
    next.action = { key: 'ArrowRight', do: 'key', holdMs: 0 };
    next.modelRawReply = wall.modelRawReply;
    next.afterState = structuredClone(wall.afterState);
    const result = rejects(t, 'UNRECOVERED_WALL_LOOP', 2);
    assert.equal(result.metrics.wallHits, 2);
    assert.equal(result.metrics.wallRecoveries, 0);
  });

  test('a refused wall retry costs no change and the subsequent successful pivot earns one recovery', () => {
    const t = clone(), retry = structuredClone(t.steps[1]);
    retry.authorizedVerdict = 'refused';
    retry.operationId = 'blocked-retry';
    retry.rationale = 'blocked_on_unchanged_game_state';
    t.steps.splice(2, 0, retry);
    t.steps.forEach((s, i) => { s.stepIndex = i; });
    const a = auditGameplayTrace(t);
    assert.deepEqual(a.violations, []);
    assert.equal(a.metrics.refusedSteps, 1);
    assert.equal(a.metrics.changedMoves, 17);
    assert.equal(a.metrics.wallRecoveries, 1);
    t.steps.length = 3;
    assert.equal(auditGameplayTrace(t).metrics.wallRecoveries, 0);
  });

  test('two changed moves fail the default threshold, with explicit overrides applied in order', () => {
    const t = clone(2);
    t.steps.length = 2;
    rejects(t, 'INSUFFICIENT_GENUINE_MOVES', -1);
    t.minChangedMoves = 2;
    assert.equal(auditGameplayTrace(t).ok, true);
    rejects(t, 'INSUFFICIENT_GENUINE_MOVES', -1, { minChangedMoves: 5 });
  });

  test('all violations are collected per step, without early success on an earlier good prefix', () => {
    const t = clone();
    t.steps[1].duplexFrameType = 'input.text.append';
    t.steps[4].source = 'harness';
    t.steps[17].imagesSent = ['stale'];
    const result = auditGameplayTrace(t);
    assert.deepEqual(result.violations.map(v => v.code), ['FORBIDDEN_DUPLEX_TEXT_APPEND', 'HARNESS_MOVE_INJECTED', 'STALE_GROUNDING_FRAME']);
    assert.ok([result, result.metrics, result.violations, ...result.violations].every(Object.isFrozen));
    assert.throws(() => { result.metrics.changedMoves = 100; }, TypeError);
    assert.throws(() => { result.violations[0].code = 'none'; }, TypeError);
  });

  test('invalid traces, getters, cycles, proxies and invalid options return structured failures without executing data', () => {
    let effects = 0;
    const cycle = clone(); cycle.self = cycle;
    const accessor = { get steps() { effects++; return []; } };
    const proxy = new Proxy({}, { ownKeys() { effects++; return []; } });
    for (const data of [null, 12, undefined, '', [], {}, { steps: [null] }, accessor, cycle, proxy, 1n, new Map(), Symbol()]) {
      assert.equal(auditGameplayTrace(data).ok, false);
    }
    assert.equal(effects, 0);
    for (const change of [{ stepIndex: -8 }, { action: null }, { beforeState: null }, { afterState: { score: '12' } },
      { operationId: '' }, { authorizedVerdict: 'maybe' }, { imagesSent: 'bad' }, { captureAtMs: Infinity }]) {
      const t = clone(2);
      Object.assign(t.steps[4], change);
      assert.equal(auditGameplayTrace(t).ok, false);
    }
    for (const opts of [null, { minCaptureGapMs: -1 }, { minChangedMoves: .5 }]) {
      assert.equal(auditGameplayTrace(clone(2), opts).ok, false);
    }
  });

  test('SHA-256 identifies canonical JSON, independent of object order and sensitive to step content', () => {
    const t = clone(3), before = structuredClone(t);
    const a = auditGameplayTrace(t);
    assert.deepEqual(t, before);
    const b = Object.fromEntries(Object.entries(t).reverse());
    b.steps[1].action = Object.fromEntries(Object.entries(b.steps[1].action).reverse());
    assert.equal(a.metrics.traceSha256, auditGameplayTrace(b).metrics.traceSha256);
    b.steps[1].rationale = 'changed';
    assert.notEqual(a.metrics.traceSha256, auditGameplayTrace(b).metrics.traceSha256);
    assert.deepEqual(Object.keys(a), ['ok', 'violations', 'metrics']);
    assert.ok(Object.isFrozen(a) && Object.isFrozen(a.metrics) && Object.isFrozen(a.violations));
  });

  test('PR evidence includes every topology, SHA, digest and the exact agent details block', () => {
    const audits = auditAll();
    const md = formatPr12364Evidence({ audits, baseSha: 'abc1234', headSha: 'def9876', ...environment });
    const header = '| Game | Topology | Model | Changed Moves | Score (Start -> End) | Wall Recoveries | Zero Injection | Verdict |';
    for (const token of [header, '## Purpose', '## Design', '## End-to-end evidence', '- **AI assistance:**',
      '- **Deferred / follow-ups:**', '<details><summary>Details for agents</summary>', '</details>', '- **Environment:**',
      '- **Validation:**', '- **Zero-injection audit:**', 'abc1234', 'def9876', '4 of 4', ...audits.map(a => a.metrics.traceSha256)]) {
      assert.ok(md.includes(token), token);
    }
    for (const trace of traces) {
      for (const token of [trace.game, trace.topology, trace.model]) assert.ok(md.includes(token));
      assert.ok(!md.includes(trace.steps[0].modelRawReply));
    }
    assert.ok(!md.includes('NVIDIA'));
    assert.equal(md.split('\n').filter(row => row.startsWith('|')).length, 6);
  });

  test('Markdown escapes hostile labels, preserves failures and supports serialized results with metadata', () => {
    const t = clone(3);
    t.model = 'mock | x\n</details><script>bad()</script>';
    t.steps[0].source = 'harness';
    const a = auditGameplayTrace(t);
    const md = formatPr12364Evidence({ audits: [a] });
    const row = md.split('\n').find(line => line.startsWith('| tactical_arena'));
    assert.equal(row.split('|').length, 10);
    assert.ok(row.includes('No | FAIL'));
    assert.equal(md.split('</details>').length, 2);
    assert.ok(md.includes('&#124;') && !md.includes('<script>'));
    assert.ok(md.includes('NVIDIA RTX PRO 6000 Blackwell (95.6 GiB)') && md.includes('0.36.0'));
    const wrapped = { trace: traces[0], audit: structuredClone(auditAll()[0]) };
    assert.ok(formatPr12364Evidence({ audits: [wrapped] }).includes('| 2048 | minicpm_o55_duplex |'));
    assert.ok(formatPr12364Evidence().includes('No evidence'));
  });
}
