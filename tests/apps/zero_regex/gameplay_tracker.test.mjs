// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { lumaDigest } from '../../../apps/vlive/web/lib/luma.mjs';
import {
  MAX_GAME_LEASE_STEPS, MAX_GAME_STALL_STEPS, REALTIME_FRAME_TTL_MS,
  hasActiveGameSurface, moveSignatureOf, createGameplayTracker,
} from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import * as fixtures from './gameplay_arena_fixtures.mjs';

const make = (options = {}) => createGameplayTracker({ fixes: { gamePlay: true }, sleepFn() {}, ...options });
const frame = (index) => Array(256).fill(12).with(index, 150);
const sample = (boardSig, index = 0) => ({ active: true, boardSig, boardLines: [boardSig], luma16x16: frame(index) });
const key = (key) => ({ do: 'key', key });
const wall = key('ArrowRight'), noChange = { result: 'nothing changed', code: 'NO_CHANGE' };
const moves = [wall, { do: 'hover', x: 4, y: 9 }, { do: 'click', point: [2, 7] }, key('ArrowDown')];

test('only an active sample, page evidence, visible board or sufficiently large canvas qualifies', () => {
  const canvas = { kind: 'drawing', isCanvas: true, w: 120, h: 120 };
  const page = { n: 0, kind: 'page' };
  for (const item of [null, { kind: 'table' }, { kind: 'text field' }, { kind: 'button' }, { kind: 'cell' },
    { ...page, gameHud: [] }, { ...page, n: 1, primaryGameRect: {} }, { kind: 'board', out: true },
    { ...canvas, out: true }, { ...canvas, h: 119 }, { ...canvas, w: 119 }, { ...canvas, isCanvas: false }]) {
    assert.equal(hasActiveGameSurface([item]), false);
  }
  for (const item of [canvas, { kind: 'board' }, { ...page, gameHud: ['1'] }, { ...page, primaryGameRect: {} }]) {
    assert.equal(hasActiveGameSurface([null, item]), true);
  }
  assert.equal(hasActiveGameSurface({}, { active: true }), true);
  assert.equal(hasActiveGameSurface(null, { active: 1 }), false);
  assert.equal(createGameplayTracker().isActive([canvas]), false);
  assert.equal(make().isActive([canvas]), true);
});

test('move signatures preserve control zero and round point coordinates', () => {
  assert.equal(moveSignatureOf(wall), 'key:ArrowRight');
  assert.equal(moveSignatureOf({ do: 'hotkey', key: '  Shift+w ' }), 'key:Shift+w');
  assert.equal(moveSignatureOf({ do: 'click', on: 0 }), 'click:left:0');
  assert.equal(moveSignatureOf({ do: 'click', button: 'right', x: 2.6, y: -3.4 }), 'click:right:3,-3');
  assert.equal(moveSignatureOf({ do: 'drag', on: 3, toOn: 7 }), 'drag:3->7');
  assert.equal(moveSignatureOf({ do: 'hover', on: 4 }), 'hover:4');
  assert.equal(moveSignatureOf(), 'step:');
});

test('the planners have mutually exclusive ownership until release or stop', async () => {
  const tracker = make();
  assert.equal(tracker.authoritySource, 'none');
  assert.equal(tracker.claimAuthority('other'), false);
  assert.ok(tracker.claimAuthority('http_loop'));
  assert.ok(tracker.claimAuthority('http_loop'));
  tracker.releaseAuthority('duplex_act');
  assert.equal(tracker.claimAuthority('duplex_act'), false);
  assert.deepEqual(await tracker.handleDuplexActCall({ do: 'key', k: 'a' }),
    { ok: false, status: 'refused', result: 'another planner owns this tab' });
  tracker.releaseAuthority('http_loop');
  assert.ok(tracker.claimAuthority('duplex_act'));
  assert.equal(tracker.claimAuthority('http_loop'), false);
  assert.equal((await tracker.runBurst(moves)).executed, 0);
  await tracker.stop();
  assert.ok(tracker.claimAuthority('http_loop'));
  tracker.releaseAuthority();
  assert.equal(tracker.authoritySource, 'none');
});

test('probing distinguishes stationary boards, idle motion, overrides and a restart', async () => {
  const a = sample('A'), b = sample('A', 14), sleeps = [];
  const queue = [a, a, a, b, b, b, b, b];
  const tracker = make({ sampleSurface: () => queue.shift(), sleepFn: (ms) => sleeps.push(ms) });
  assert.equal(await tracker.probeTempo(), 'turn_based');
  assert.equal(await tracker.probeTempo(), 'real_time');
  assert.equal(tracker.overrideTempo('turn_based'), 'turn_based');
  assert.equal(tracker.overrideTempo('auto'), 'real_time');
  assert.equal(await tracker.probeTempo(), 'real_time');
  tracker.resolveStepOutcome({ do: 'click', sessionReset: true }, { result: 'clicked', changed: true }, a, b);
  assert.equal(await tracker.probeTempo(), 'turn_based');
  assert.deepEqual(sleeps, [180, 180, 180, 180]);
  assert.equal(await make().probeTempo(), 'turn_based');
});

test('blank readback reports fallback sensing without inferring a blocked move', async () => {
  const zero = { active: true, luma16x16: Array(256).fill(0) };
  for (const hasCdp of [false, true]) {
    const tracker = make({ sampleSurface: () => zero, sleepFn() { assert.fail('blank capture must return immediately'); } });
    assert.equal(await tracker.probeTempo({ hasCdp }), 'turn_based');
    const blank = { ...zero, uniformReadback: true };
    const obs = tracker.recordObservation({ sample: blank });
    assert.equal(obs.gameState.visualSensing, hasCdp ? 'cdp' : 'degraded');
    assert.equal(obs.visualDigest, '');
    assert.deepEqual(tracker.resolveStepOutcome(wall, {}, blank, blank), {});
    assert.equal(tracker.isMoveBlocked(wall).blocked, false);
    assert.equal(tracker.resolveStepOutcome(wall, noChange, blank, { active: true, luma16x16: frame(2) }), noChange);
  }
  const samples = [sample('A'), zero, sample('A'), sample('A', 2)];
  const tracker = make({ sampleSurface: () => samples.shift() });
  assert.equal(await tracker.probeTempo(), 'turn_based');
  assert.equal(await tracker.probeTempo(), 'real_time');
  assert.equal(tracker.recordObservation().gameState.visualSensing, 'in_page');
});

test('settling requires consecutive matching board and pixel reads, capped at 320 ms', async () => {
  const values = [sample('A'), sample('B'), sample('B', 2), sample('B', 2)], waits = [];
  let i = 0;
  const tracker = make({ sampleSurface: () => values[i++], sleepFn: (ms) => waits.push(ms) });
  assert.equal(await tracker.settleAfterAction(), values[3]);
  assert.deepEqual(waits, [80, 80, 80, 80]);
  i = 0;
  values[1] = values[0];
  assert.equal(await tracker.settleAfterAction(), values[0]);
  assert.equal(i, 2);
  tracker.overrideTempo('real_time');
  assert.equal(await tracker.settleAfterAction(), null);
  assert.equal(i, 2);
  const changing = make({ sampleSurface: () => sample(String(++i)) });
  assert.equal((await changing.settleAfterAction()).boardSig, '6');
  const interrupted = [sample('A'), null, sample('A'), sample('B')];
  const flaky = make({ sampleSurface: () => interrupted.shift() });
  assert.equal((await flaky.settleAfterAction()).boardSig, 'B');
});

test('cancellation during a probe or settle prevents another read', async () => {
  for (const method of ['probeTempo', 'settleAfterAction']) {
    const abort = new AbortController();
    let samples = 0;
    const tracker = make({ sampleSurface() { samples++; return sample('A'); }, sleepFn: () => abort.abort() });
    await tracker[method]({ signal: abort.signal });
    assert.equal(samples, method === 'probeTempo' ? 1 : 0);
  }
});

test('newest image stays primary, duplicate observations do not rotate and zoom invalidates comparisons', async () => {
  const tracker = make();
  const controls = [{ n: 0, kind: 'page', gameHud: ['score 1'] }];
  const first = sample('A');
  const record = (url, id, sample, viewKey) => tracker.recordObservation({ frameUrl: url, frameObsId: id, sample, controls, viewKey });
  const a = record('a', 1, first);
  assert.deepEqual(a.extraImages, []);
  assert.equal(a.gameplayStateSig, 'A|' + lumaDigest(first.luma16x16) + '|score 1');
  assert.equal(a.gameState.visualMotion, null);
  assert.ok(Object.isFrozen(a.gameState));
  first.luma16x16.fill(0);
  const b = record('b', 2, { ...sample('B', 17), gameHud: ['score 2'] });
  assert.equal(b.screenshotUrl, 'b');
  assert.equal(b.frameObsId, 2);
  assert.deepEqual(b.extraImages, ['a']);
  assert.deepEqual(b.gameState.visualMotion.delta, [1, 1]);
  assert.deepEqual(b.gameState.hud, ['score 2']);
  assert.deepEqual(record('b', 2, sample('B', 17)).extraImages, ['a']);
  assert.deepEqual(record('b', 3, sample('B', 17)).extraImages, ['b']);
  assert.equal(record('c', 4, sample('C', 19), 'zoom').gameState.visualMotion, null);
  const now = record('d', 5, sample('D', 21), 'zoom');
  assert.equal(now.screenshotUrl, 'd');
  assert.deepEqual(now.extraImages, ['c']);
  assert.deepEqual(now.gameState.visualMotion.delta, [2, 0]);
  assert.deepEqual(tracker.recordObservation({ frameUrl: 'off' }).extraImages, []);
  await tracker.stop();
  assert.deepEqual(record('fresh', 7, sample('E')).extraImages, []);
});

test('canvas changes upgrade a no-change receipt and preserve preexisting state delta fields', () => {
  const tracker = make(), a = sample('A'), b = sample('A', 1);
  tracker.recordObservation({ sample: a });
  const digest = lumaDigest(b.luma16x16);
  const raw = { ...noChange, stateDelta: { value: 7 } };
  assert.deepEqual(tracker.resolveStepOutcome(wall, raw, a, b), {
    result: 'the page changed while waiting: visual frame updated #' + digest, receiptStatus: 'ok',
    code: 'OK', changed: true, stateDelta: { value: 7, domMutated: false, visualMutated: true, visualDigest: digest },
  });
  assert.equal(tracker.recordObservation({ sample: b }).gameState.lastVisualChanged, true);
  for (const receipt of [{ ...raw, receiptStatus: 'refused' }, { result: 'nothing was done: held', receiptStatus: 'held' }, { result: 'moved', changed: true }]) {
    assert.equal(tracker.resolveStepOutcome(wall, receipt, a, b), receipt);
  }
  assert.equal(tracker.isMoveBlocked(wall).blocked, false);
});

test('no-change moves are specific to a board, disappear in real time and use FIFO eviction', () => {
  const tracker = make(), first = sample('0');
  const sig = tracker.recordObservation({ sample: first }).gameplayStateSig;
  const blocked = tracker.resolveStepOutcome(wall, noChange, first, first);
  assert.equal(blocked.result, 'nothing changed (key:ArrowRight is blocked on this state; blocked: [key:ArrowRight])');
  assert.deepEqual(tracker.isMoveBlocked(wall), { blocked: true, reason: 'blocked_on_unchanged_game_state',
    prose: 'nothing changed: key:ArrowRight already produced no change on this exact board state; choose a different move' });
  assert.deepEqual(tracker.recordObservation({ sample: first }).gameState.blockedOnCurrentState, ['key:ArrowRight']);
  assert.equal(tracker.isMoveBlocked(key('ArrowUp')).blocked, false);
  tracker.overrideTempo('real_time');
  assert.deepEqual(tracker.isMoveBlocked(wall), { blocked: false, reason: '', prose: '' });
  assert.deepEqual(tracker.recordObservation({ sample: first }).gameState.blockedOnCurrentState, []);
  tracker.overrideTempo('');
  tracker.resolveStepOutcome(key('ArrowUp'), noChange, first, sample('1'));
  for (let i = 1; i <= 64; i++) {
    const s = sample(String(i));
    assert.deepEqual(tracker.recordObservation({ sample: s }).gameState.blockedOnCurrentState, []);
    tracker.resolveStepOutcome(wall, noChange, s, s);
    assert.equal(tracker.isMoveBlocked(wall, sig).blocked, i < 64);
  }
});

test('fresh turns continue beyond 30 and stop at the hard lease cap with the requested ending', () => {
  assert.deepEqual([MAX_GAME_LEASE_STEPS, MAX_GAME_STALL_STEPS, REALTIME_FRAME_TTL_MS], [200, 10, 2000]);
  const tracker = make();
  for (let i = 1; i < 200; i++) {
    assert.deepEqual(tracker.checkLease({ stateSig: String(i) }),
      { halt: false, reason: '', ending: '', leaseSteps: i, stallSteps: 0 });
  }
  assert.deepEqual(tracker.checkLease({ stateSig: '200', moreLeftFn: (n) => 'Continue after ' + n }),
    { halt: true, reason: 'lease_cap', ending: 'Continue after 200', leaseSteps: 200, stallSteps: 0 });
});

test('the real-time lease counts consecutive stalls even as game-over imagery keeps changing', () => {
  const tracker = make();
  tracker.overrideTempo('real_time');
  for (let i = 1; i <= 10; i++) {
    const lease = tracker.checkLease({ stateSig: lumaDigest(frame(i)), actionDelta: false, stuckText: 'Stopped.' });
    assert.equal(lease.stallSteps, i);
    assert.equal(lease.halt, i === 10);
    if (i === 10) assert.deepEqual(lease, { halt: true, reason: 'stalled', ending: 'Stopped.', leaseSteps: 10, stallSteps: 10 });
  }
  const next = make();
  next.overrideTempo('real_time');
  assert.equal(next.checkLease({ hud: ['score 5'] }).stallSteps, 0);
  assert.equal(next.checkLease({ hud: ['score 5'] }).stallSteps, 1);
  assert.equal(next.checkLease({ actionDelta: true }).stallSteps, 0);
  assert.equal(next.checkLease({ hud: 'score 6' }).stallSteps, 0);
});

test('bursts cap at one or three steps, honor delay caps and keep an existing HTTP claim', async () => {
  const delays = [], seen = [];
  const tracker = make({ executeStep: (step, i) => seen.push([step.do, i]), sleepFn: (ms) => delays.push(ms) });
  const steps = moves.map((step, i) => ({ ...step, afterMs: i ? 15 : 700 }));
  const one = await tracker.runBurst(steps, { singleUseObservation: true });
  assert.deepEqual(one, { executed: 1, cappedBySingleUse: true, results: [{ step: steps[0], outcome: 1 }] });
  assert.deepEqual(delays, []);
  assert.equal(tracker.authoritySource, 'none');
  tracker.claimAuthority('http_loop');
  const three = await tracker.runBurst(steps);
  assert.equal(three.executed, 3);
  assert.equal(three.cappedBySingleUse, false);
  assert.deepEqual(delays, [300, 15]);
  assert.deepEqual(seen, [['key', 0], ['key', 0], ['hover', 1], ['click', 2]]);
  assert.equal(tracker.authoritySource, 'http_loop');
  for (const invalid of [null, { do: 'type', text: 'x' }, { do: 'click', on: 0 }, { do: 'drag' }]) {
    assert.equal((await tracker.runBurst([invalid, wall])).executed, 0);
    assert.equal((await tracker.runBurst([wall, invalid, wall])).executed, 1);
  }
});

test('dialogs, document changes, aborts and stop interrupt bursts across asynchronous boundaries', async () => {
  for (const mode of ['dialog', 'navigate', 'abort', 'stop', 'during authorization', 'during sample', 'pre-abort']) {
    const abort = new AbortController();
    let doc = 1, released = 0, count = 0;
    if (mode === 'pre-abort') abort.abort();
    const tracker = make({
      sampleSurface() {
        if (mode === 'during sample') doc++;
        return { dialogCount: Number(mode === 'dialog') };
      },
      async authorizeStep(step, i) {
        if (i === 1 && mode === 'during authorization') abort.abort();
        return { verdict: 'authorized' };
      },
      async executeStep() {
        count++;
        if (mode === 'navigate') doc++;
        if (mode === 'abort') abort.abort();
        if (mode === 'stop') await tracker.stop();
      },
    });
    const burst = await tracker.runBurst(moves, {
      signal: abort.signal, getDocGeneration: () => doc, releaseHeldInputs: () => released++,
    });
    assert.equal(count, mode === 'pre-abort' ? 0 : 1, mode);
    assert.equal(burst.executed, count);
    assert.equal(released, 1);
  }
});

test('a held purchase is reported but never dispatched', async () => {
  let calls = 0;
  const hold = { verdict: 'hold', reason: 'confirm purchase' };
  const tracker = make({ authorizeStep: (step) => step.do === 'click' ? hold : null, executeStep: () => calls++ });
  const burst = await tracker.runBurst([wall, moves[2], wall]);
  assert.equal(calls, 1);
  assert.deepEqual(burst.results[1], { step: moves[2], decision: hold, aborted: true });
  assert.equal(burst.executed, 2);
  assert.deepEqual(await tracker.handleDuplexActCall({ arguments: { do: 'click', on: 1 } }),
    { ok: false, status: 'hold', reason: hold.reason, result: hold.reason });
  assert.equal(calls, 1);
});

test('compact duplex calls produce typed steps, the newest board, HUD and same-state block feedback', async () => {
  const seen = [];
  let board = sample('A');
  const tracker = make({
    sampleSurface: () => board,
    executeStep(step, i) {
      seen.push([step, i]);
      if (step.key !== 'ArrowDown') return noChange;
      board = { ...sample('B'), gameHud: ['Score 2'] };
      return { result: 'moved' };
    },
  });
  const blocked = await tracker.handleDuplexActCall({ do: 'key', k: 'ArrowRight' });
  assert.deepEqual(blocked.blocked, ['key:ArrowRight']);
  const call = { do: 'key', k: 'ArrowDown', ms: 120 };
  assert.deepEqual(await tracker.handleDuplexActCall({ argsJson: JSON.stringify(call) }), {
    ok: true, status: 'ok', result: 'moved', tempo: 'turn_based', board: ['B'], hud: ['Score 2'], blocked: [],
  });
  assert.deepEqual(seen[1], [{ do: 'key', key: 'ArrowDown', holdMs: 120 }, 0]);
  await tracker.handleDuplexActCall({ arguments: { do: 'click', on: 0, x: 0, y: 3, btn: 'right', to: [1, 2], text: '' } });
  assert.deepEqual(seen[2], [{ do: 'click', on: 0, x: 0, y: 3, button: 'right', to: [1, 2], text: '' }, 0]);
  for (const argsJson of ['{', 'null', '[]', 'false']) {
    assert.deepEqual(await tracker.handleDuplexActCall({ argsJson }), { ok: false, status: 'refused', result: 'invalid tool json' });
  }
  assert.equal((await tracker.handleDuplexActCall({ do: 'key', k: 'Ctrl+w' })).status, 'refused');
  assert.equal(seen.length, 3);
});

test('duplex compares a snapshot even when the sampler reuses its pixel buffer', async () => {
  const shared = sample('A');
  const tracker = make({
    sampleSurface: () => shared,
    executeStep() {
      shared.luma16x16[0] = 12;
      shared.luma16x16[44] = 150;
      return noChange;
    },
  });
  const out = await tracker.handleDuplexActCall({ do: 'key', k: 'ArrowLeft' });
  assert.equal(out.result, 'the page changed while waiting: visual frame updated #' + lumaDigest(shared.luma16x16));
  assert.deepEqual(out.blocked, []);
});

test('aborted and failed actions release inputs even when authorization or execution throws', async () => {
  let released = 0;
  const ctrl = new AbortController(), options = { signal: ctrl.signal, releaseHeldInputs: () => released++ };
  const tracker = make({ executeStep() { throw Error('interrupted'); } });
  const act = () => tracker.handleDuplexActCall({ do: 'key', k: 'a' }, options);
  await assert.rejects(tracker.runBurst(moves, options));
  await assert.rejects(act());
  ctrl.abort();
  assert.equal((await act()).result, 'aborted');
  assert.equal(released, 3);
  const failed = make({ authorizeStep() { throw Error('no decision'); } });
  await assert.rejects(failed.runBurst(moves, { releaseHeldInputs: options.releaseHeldInputs }));
  assert.equal(released, 4);
});

test('missing pixels cannot establish a wall, and authorization cannot expand the key table', async () => {
  const tracker = make({ authorizeStep: () => ({ verdict: 'authorized' }), executeStep: () => assert.fail() });
  const canvas = { active: true, luma16x16: frame(7) };
  tracker.recordObservation({ sample: canvas });
  assert.equal(tracker.resolveStepOutcome(wall, noChange, canvas, null), noChange);
  assert.equal(tracker.isMoveBlocked(wall).blocked, false);
  const out = await tracker.handleDuplexActCall({ do: 'key', k: 'Ctrl+r' });
  assert.equal(out.status, 'refused');
  assert.equal(out.reason, 'disallowed_shortcut_chord');
});

test('hint generation, parent cancellation and stop prevent stale updates', async () => {
  const tracker = make(), parent = new AbortController();
  const hint = () => tracker.recordObservation().gameState.macroHint;
  const old = tracker.nextHintSignal(parent.signal);
  const current = tracker.nextHintSignal();
  assert.ok(old.signal.aborted);
  parent.abort();
  assert.equal(current.signal.aborted, false);
  tracker.setMacroHint('  ' + 'x'.repeat(200), current.generation);
  tracker.setMacroHint('stale', old.generation);
  assert.equal(hint(), 'x'.repeat(160));
  const linked = new AbortController(), next = tracker.nextHintSignal(linked.signal);
  linked.abort();
  assert.ok(next.signal.aborted);
  assert.ok(tracker.nextHintSignal(parent.signal).signal.aborted);
  const final = tracker.nextHintSignal();
  tracker.setMacroHint('  final  ');
  let release = 0;
  await tracker.stop(() => release++);
  tracker.setMacroHint('late', final.generation);
  assert.equal(hint(), 'final');
  assert.equal(release, 1);
  assert.ok(final.signal.aborted);
});

// Use the parser bundled with stock Node 22/24 in a separate process, with no npm install.
function inspectSources() {
  const { parse } = require('internal/deps/acorn/acorn/dist/acorn');
  const inputs = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
  for (const { name, source, sourceType, allowed } of inputs) {
    const tree = parse(source, { sourceType, ecmaVersion: 2024, locations: true });
    function visit(node) {
      if (!node || typeof node !== 'object') return;
      const callee = node.callee, prop = callee?.property;
      const member = prop?.name ?? prop?.value;
      if (node.regex || callee?.name === 'Reg' + 'Exp' || member === 'Reg' + 'Exp' ||
          ['match', 'matchAll', 'search'].includes(member)) {
        throw Error(name + ' forbidden syntax at line ' + node.loc.start.line);
      }
      if (allowed && ((node.type === 'ImportDeclaration' && !allowed.includes(node.source.value)) ||
          node.type === 'ImportExpression' || callee?.name === 'require')) throw Error(name + ' unexpected dependency');
      for (const value of Object.values(node)) visit(value);
    }
    visit(tree);
  }
}

test('seven source files meet the line, SPDX, dependency and syntax gates, including the four inline scripts', () => {
  const root = new URL('../../../', import.meta.url);
  const keys = '../../lib/game_keys.mjs', luma = '../../lib/luma.mjs';
  const files = [
    ['apps/vlive/web/lib/luma.mjs', 120, []],
    ['apps/vlive/web/lib/game_keys.mjs', 120, []],
    ['apps/vlive/web/tasks/job/game_input_cdp.mjs', 195, [keys]],
    ['apps/vlive/web/tasks/job/gameplay.mjs', 345, [luma, keys]],
    ['tests/apps/zero_regex/gameplay_primitives.test.mjs', 450],
    ['tests/apps/zero_regex/gameplay_arena_fixtures.mjs', 450],
    ['tests/apps/zero_regex/gameplay_tracker.test.mjs', 450],
  ];
  const header = '// SPDX-License-Identifier: Apache-2.0\n' +
    '// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n';
  const inputs = [];
  const banned = ['new Reg' + 'Exp', 'Reg' + 'Exp(', '.' + 'match(', '.' + 'matchAll(', '.' + 'search(', 'pattern' + '="'];
  for (const [name, cap, allowed] of files) {
    const source = readFileSync(new URL(name, root), 'utf8');
    assert.ok(source.startsWith(header), name);
    assert.ok(source.endsWith('\n'), name);
    assert.ok(source.split('\n').length - 1 <= cap, name);
    for (const token of banned) assert.equal(source.includes(token), false, name + ' contains ' + token);
    if (allowed) {
      for (const marker of ['2048', 'wordle', 'solitaire', '://']) assert.ok(!source.toLowerCase().includes(marker), name);
    }
    inputs.push({ name, source, sourceType: 'module', allowed });
  }
  assert.equal(Object.keys(fixtures).length, 4);
  for (const [name, html] of Object.entries(fixtures)) {
    const compact = html.toLowerCase().split(' ').join('').split('\n').join('').split('\t').join('');
    assert.ok(!compact.includes('pattern' + '=') && !compact.includes('://'), name);
    const scripts = html.split('<script>').slice(1);
    assert.equal(scripts.length, 1);
    for (const script of scripts) inputs.push({ name, source: script.split('</script>')[0], sourceType: 'script', allowed: [] });
  }
  execFileSync(process.execPath, ['--expose-internals', '--input-type=commonjs', '-e', '(' + inspectSources + ')()'],
    { input: JSON.stringify(inputs) });
});
