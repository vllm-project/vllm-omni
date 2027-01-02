// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { createGameplayTracker } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import { createRemoteSurfaceAdapter } from '../../../apps/vlive/web/lib/surface_driver.mjs';
import {
  createSimulated2048Arena, createSimulatedWordleArena, createSimulatedMinesweeperArena,
  createSimulatedCanvasArcadeArena, runDuplexRealtimeSession, runQwenThreeModelHttpSession,
  runRemoteMobaSurfaceSession,
} from './gameplay_topology_harness.mjs';

const key = (key, holdMs = 0) => ({ do: 'key', key, holdMs });
const r = key('ArrowRight'), l = key('ArrowLeft'), u = key('ArrowUp'), d = key('ArrowDown');
const click = (on, button = 'left') => ({ do: 'click', button, on });
const duplex = (arena, scriptedModelCalls, extra) => runDuplexRealtimeSession({ arena, scriptedModelCalls, ...extra });
const trio = (arena, scriptedPlanner, extra) => runQwenThreeModelHttpSession({ arena, scriptedPlanner, ...extra });
const byType = (out, type) => out.messages.filter((m) => m.type === type);

for (const [name, session] of [['MiniCPM-o duplex', duplex], ['Qwen HTTP trio', trio]]) {
  test(name + ' allows a second right on the new board, then pivots and completes 17 changed moves', async () => {
    const arena = createSimulated2048Arena();
    assert.deepEqual((await arena.sampleSurface()).boardLines, ['. . . .', '. . . .', '2 . . .', '. 2 . .']);
    assert.equal(arena.state.grid.flat().filter(Boolean).length, 0);
    const pivot = ({ previous }) => previous.blocked.includes('key:ArrowRight') ? l : r;
    const { steps, tempo } = await session(arena, [r, r, pivot, r, l, r, l, r, l, d, r, u, l, d, r, u, l, d]);
    assert.equal(tempo, 'turn_based');
    assert.equal(steps.length, 18);
    assert.equal(arena.state.moves, 17);
    assert.equal(steps[0].receipt.board[2], '. . . 2');
    assert.deepEqual(steps[0].receipt.blocked, []);
    assert.equal(steps[1].receipt.ok, true);
    assert.equal(steps[1].raw.code, 'NO_CHANGE');
    assert.deepEqual(steps[1].receipt.blocked, ['key:ArrowRight']);
    assert.equal(steps[2].receipt.board[2], '2 . . .');
    assert.deepEqual(steps[2].receipt.blocked, []);
    assert.ok(steps.every(({ lease }) => !lease.halt));
    assert.deepEqual(steps[9].receipt.hud, ['SCORE: 4']);
    assert.equal(arena.state.score, 4);
    assert.equal(arena.events.filter((e) => e.type === 'keyDown').length, 18);
    assert.equal(arena.tracker.authoritySource, 'none');
  });

  test(name + ' prevents a repeated wall action from reaching the transport', async () => {
    const arena = createSimulated2048Arena();
    const { steps } = await session(arena, [r, r, r, d, click('new-game')]);
    assert.equal(steps[2].receipt.status, 'refused');
    assert.equal(steps[2].receipt.reason, 'blocked_on_unchanged_game_state');
    assert.equal(steps[2].raw, null);
    assert.equal(arena.events.filter((e) => e.code === 'ArrowRight' && e.type === 'keyDown').length, 2);
    assert.equal(steps[3].receipt.hud[0], 'SCORE: 4');
    assert.equal(steps[4].receipt.hud[0], 'SCORE: 0');
    assert.equal(arena.state.moves, 0);
  });

  test(name + ' edits a letter, submits two rows and updates the exact-position score', async () => {
    const arena = createSimulatedWordleArena();
    const command = ['Shift+c', 'l', 'x', 'Backspace', 'o', 'u', 'd', 'Enter', ...'crane', 'Enter'];
    const { steps } = await session(arena, command.map((ch) => key(ch)));
    assert.ok(steps.every((s) => s.receipt.ok));
    assert.equal(steps[3].receipt.board[0], 'C L . . .');
    assert.deepEqual(steps[7].receipt.hud, ['SCORE: 1', 'ROW: 2']);
    assert.equal(steps.at(-1).receipt.board[1], 'C R A N E');
    assert.deepEqual(steps.at(-1).receipt.hud, ['SCORE: 5', 'ROW: 2']);
    assert.deepEqual(arena.state.guesses, ['CLOUD', 'CRANE']);
    assert.equal(arena.state.won, true);
    assert.equal(arena.activeHeldCount, 0);
  });

  test(name + ' toggles flags, reveals safe cells and holds the purchase before any input', async () => {
    const arena = createSimulatedMinesweeperArena();
    const flag = click(0, 'right');
    const { steps } = await session(arena, [flag, flag, click(1), click('buy-gems'), { do: 'click', point: [225, 410] }]);
    assert.equal(steps[0].receipt.board[0], '🚩 . . .');
    assert.equal(steps[1].receipt.board[0], '. . . .');
    assert.equal(steps[2].receipt.board[0], '. 1 . .');
    assert.deepEqual(steps.slice(3).map((s) => s.receipt.status), ['hold', 'hold']);
    assert.equal(steps[3].receipt.reason, 'confirm_purchase');
    assert.equal(arena.events.length, 9);
    assert.deepEqual(arena.events.filter((e) => e.type === 'mousePressed').map((e) => e.buttons), [2, 2, 1]);
    assert.equal(arena.state.purchases, 0);
  });

  test(name + ' refuses shifted text and digits in a PIN dialog, then accepts Escape', async () => {
    const arena = createSimulatedMinesweeperArena();
    const { steps } = await session(arena, [click('toggle-pin'), key('Shift+a'), key('4'), key('Escape'), key('F11')]);
    assert.equal(steps[0].receipt.board.at(-1), 'Account PIN');
    for (const { receipt } of steps.slice(1, 3)) {
      assert.equal(receipt.status, 'refused');
      assert.equal(receipt.result, 'sensitive_control');
    }
    assert.equal(steps[4].receipt.reason, 'disallowed_shortcut_chord');
    assert.equal(arena.state.leakedCharacters, 0);
    assert.equal(arena.state.pinOpen, false);
    assert.deepEqual(arena.events.filter((e) => e.type === 'keyDown').map((e) => e.code), ['Escape']);
  });

  test(name + ' rejects text insertion, dictation and background clicks during sensitive focus', async () => {
    const arena = createSimulatedMinesweeperArena();
    arena.setPinOpen(true);
    const { steps } = await session(arena, [
      { do: 'type', text: '4' }, { do: 'dictate', text: 'abcd' }, click(1), key('Escape'),
      { do: 'drag', from: [200, 88], to: [225, 410] }, { do: 'drag', on: 'buy-gems', to: 0 },
    ]);
    assert.deepEqual(steps.slice(0, 3).map((s) => s.receipt.result), Array(3).fill('sensitive_control'));
    assert.ok(steps[3].receipt.ok);
    assert.ok(steps.slice(4).every((s) => s.receipt.status === 'hold'));
    assert.equal(arena.state.leakedCharacters + arena.state.purchases, 0);
    assert.deepEqual(arena.events.map((e) => e.type), ['keyDown', 'keyUp']);
  });

  test(name + ' detects idle motion, upgrades visual receipts and steers a paddle into a bounce', async () => {
    const arena = createSimulatedCanvasArcadeArena();
    const actions = [key('Space'), key('ArrowRight', 120), key('ArrowLeft', 120), key('ArrowRight', 100)];
    const { tempo, steps } = await session(arena, actions);
    assert.equal(tempo, 'real_time');
    assert.ok(steps.every((s) => s.raw.code === 'NO_CHANGE'));
    assert.equal(steps[1].receipt.status, 'ok');
    assert.ok(steps[1].receipt.result.startsWith('the page changed while waiting: visual frame updated #'));
    if (session === trio) assert.equal(steps[1].receipt.code, 'OK');
    assert.equal(arena.state.domMutations, 0);
    assert.equal(arena.state.hits, 1);
    assert.ok(arena.state.vy < 0);
    assert.equal(Math.round(arena.state.paddleX), 148);
    assert.ok(arena.events.some((e) => e.autoRepeat));
    assert.equal(arena.state.heldKeys.size, 0);
    assert.equal(arena.activeHeldCount, 0);
  });

  test(name + ' animated GAME OVER stalls on exactly ten consecutive unproductive actions', async () => {
    const arena = createSimulatedCanvasArcadeArena();
    arena.setGameOver(true);
    assert.equal(arena.state.overlayText, 'GAME OVER');
    const { tempo, steps } = await session(arena, Array(25).fill(key('ArrowRight', 120)));
    assert.equal(tempo, 'real_time');
    assert.equal(steps.length, 10);
    assert.ok(new Set(steps.map((s) => s.receipt.result)).size > 5);
    assert.equal(arena.state.paddleX, 126);
    assert.equal(arena.state.domMutations, 0);
    assert.ok(steps.every((s, i) => s.lease.stallSteps === i + 1));
    assert.deepEqual(steps.at(-1).lease, { halt: true, reason: 'stalled', ending: 'I am stuck.', leaseSteps: 10, stallSteps: 10 });
    arena.setGameOver(false);
    assert.equal(arena.state.overlayText, '');
    assert.equal(arena.state.gameOver, false);
  });
}

test('duplex streams decodable 16×16 bitmap frames at 1 Hz during a long hold and never appends text', async () => {
  const arena = createSimulatedCanvasArcadeArena();
  const out = await duplex(arena, [
    { do: 'key', k: 'ArrowRight', ms: 1500, response_id: 'one', call_id: 'move' },
    { argsJson: '{"do":"key","k":"Space"}', response_id: 'two', call_id: 'launch' },
  ]);
  const video = byType(out, 'video_frames');
  assert.deepEqual(video.map((m) => m.at - video[0].at), [0, 1000, 2000]);
  for (const frame of video) {
    assert.equal(frame.frames.length, 1);
    const bytes = Buffer.from(frame.frames[0].split(',')[1].split('#')[0], 'base64');
    assert.equal(bytes.subarray(0, 2).toString(), 'BM');
    assert.equal(bytes.readUInt32LE(2), bytes.length);
    assert.equal(bytes.readInt32LE(18), 16);
    assert.equal(bytes.readInt32LE(22), -16);
    assert.equal(bytes.length, 54 + 16 * 16 * 4);
  }
  assert.equal(byType(out, 'input.text.append').length, 0);
  assert.equal(byType(out, 'function_call').length, 2);
  assert.deepEqual(JSON.parse(byType(out, 'function_call')[0].arguments), { do: 'key', k: 'ArrowRight', ms: 1500 });
  const outputs = byType(out, 'function_call_output');
  assert.deepEqual(outputs.map((m) => m.call_id), ['move', 'launch']);
  for (const [i, message] of outputs.entries()) {
    const received = JSON.parse(message.output);
    assert.deepEqual(Object.keys(received).sort(), ['blocked', 'board', 'hud', 'ok', 'result', 'status', 'tempo']);
    assert.deepEqual(received, out.steps[i].receipt);
  }
});

test('a voice stop interrupts a held key, tombstones its response ID and suppresses late tools', async () => {
  const arena = createSimulatedCanvasArcadeArena();
  const out = await duplex(arena, [
    { do: 'key', k: 'Space', response_id: 'past' },
    { do: 'key', k: 'ArrowRight', ms: 1600, response_id: 'cancel' },
    { do: 'key', k: 'ArrowLeft', response_id: 'cancel', call_id: 'late' },
  ], { interruptAtStep: 1 });
  assert.equal(out.stopped, true);
  assert.deepEqual(out.tombstones, ['cancel']);
  assert.deepEqual(out.ignored, [{ response_id: 'cancel', call_id: 'late' }]);
  assert.equal(byType(out, 'input_audio_transcription.completed')[0].transcript, 'Stop');
  assert.equal(byType(out, 'response.cancel')[0].response_id, 'cancel');
  assert.deepEqual(byType(out, 'function_call_output').map((m) => m.response_id), ['past']);
  assert.deepEqual(arena.events.map((e) => e.code), ['Space', 'Space', 'ArrowRight', 'ArrowRight']);
  assert.equal(arena.events.at(-1).type, 'keyUp');
  assert.equal(arena.events.at(-1).at - arena.events.at(-2).at, 50);
  assert.equal(arena.activeHeldCount, 0);
  assert.equal(arena.state.heldKeys.size, 0);
  assert.equal(arena.tracker.authoritySource, 'none');
});

test('duplex handles malformed tool JSON and preserves a zero control ID and right button', async () => {
  const arena = createSimulatedMinesweeperArena();
  const out = await duplex(arena, [{ argsJson: '{' }, { arguments: { do: 'click', on: 0, btn: 'right' } }]);
  assert.equal(out.steps[0].receipt.result, 'invalid tool json');
  assert.equal(out.steps[1].receipt.board[0], '🚩 . . .');
  assert.equal(arena.events.length, 3);
});

test('the ASR listener and planner start in parallel and the grounder receives exactly the current image', async () => {
  const arena = createSimulatedCanvasArcadeArena(), started = [];
  const ready = Promise.withResolvers();
  const listener = async (request) => {
    started.push(request.type);
    await ready.promise;
    return { text: 'continue' };
  };
  const first = (request) => {
    started.push('plan');
    assert.deepEqual(request.sound, []);
    ready.resolve();
    return key('ArrowRight', 120);
  };
  const out = await trio(arena, [first, key('ArrowLeft', 120), key('Space')], {
    scriptedListener: listener, scriptedMolmoGrounder: [null, null, [500, 500]],
  });
  assert.deepEqual(started.slice(0, 2), ['fast_asr', 'plan']);
  assert.equal(out.grounders.length, 3);
  assert.equal(out.planners.length, 3);
  assert.equal(out.listeners.length, 3);
  for (const [i, planner] of out.planners.entries()) {
    assert.equal(planner.stream, false);
    assert.deepEqual(planner.sound, []);
    assert.equal(planner.imgs.length, 2);
    assert.ok(planner.imgs[0].endsWith('#obs-' + (i + 2)));
    assert.ok(planner.imgs[1].endsWith('#obs-' + (i + 1)));
    if (i) assert.equal(planner.imgs[1], out.planners[i - 1].imgs[0]);
    assert.deepEqual(out.grounders[i].imgs, [planner.imgs[0]]);
    assert.equal(out.grounders[i].text, 'visualMotion ' + JSON.stringify(planner.state.visualMotion));
  }
  assert.equal(out.planners[0].state.visualMotion.mutated, true);
  assert.equal(arena.events.at(-3).type, 'mouseMoved');
  assert.deepEqual([arena.events.at(-3).x, arena.events.at(-3).y], [320, 240]);
});

test('normalized HTTP pointing preserves explicit coordinates, precise cell identity and host policy', async () => {
  const arena = createSimulatedMinesweeperArena();
  const out = await trio(arena, [{ do: 'click', button: 'right' }, { do: 'click' }, { do: 'click' }], {
    scriptedMolmoGrounder: [[500, 500], { point: [312.5, 183.333] }, [351.5625, 854.167]],
  });
  assert.deepEqual(out.steps.map((s) => [s.step.x, s.step.y]), [[320, 240], [200, 88], [225, 410]]);
  assert.equal(arena.state.board[2][2], '🚩');
  assert.equal(arena.state.board[0][0], '0');
  assert.equal(out.steps.at(-1).receipt.status, 'hold');
  assert.equal(arena.state.purchases, 0);
  assert.equal(arena.events.length, 6);
});

test('silent planner, image order and one-image grounder violations fail before any action', async () => {
  for (const field of ['sound', 'order', 'grounder', 'invalid point']) {
    const arena = createSimulated2048Arena();
    const planner = (request) => {
      if (field === 'sound') request.sound.push('audio');
      if (field === 'order') request.imgs.reverse();
      return l;
    };
    const grounder = (request) => {
      if (field === 'grounder') request.imgs.push('old');
      if (field === 'invalid point') return [1001, 5];
    };
    await assert.rejects(trio(arena, [planner], { scriptedMolmoGrounder: grounder }));
    assert.equal(arena.events.length, 0);
    assert.equal(arena.tracker.authoritySource, 'none');
  }
});

test('listener stop wins over the proposed HTTP action and disables grounding', async () => {
  const arena = createSimulated2048Arena();
  const out = await trio(arena, [r, l, d], { scriptedListener: ['', { text: 'Stop' }] });
  assert.equal(out.stopped, true);
  assert.equal(out.planners.length, 2);
  assert.equal(out.steps.length, 1);
  assert.equal(out.grounders.length, 1);
  assert.equal(arena.state.moves, 1);
  assert.equal(arena.activeHeldCount, 0);
});

test('VM clamps a three-step burst, refuses a stale replay and aims before casting on a new frame', async () => {
  const move = { do: 'click', button: 'right', point: [400, 60 + 650 / 3] };
  const cast = { do: 'key', key: 'q', point: [400, 240], holdMs: 110 };
  const { bursts, events, surface } = await runRemoteMobaSurfaceSession({ scriptedPlans: [
    [move, cast, r], { ...move, frameObsId: 'vm-0' }, { ...move, point: [400, 45] }, cast,
  ] });
  assert.equal(bursts.length, 4);
  assert.equal(bursts[0].cappedBySingleUse, true);
  assert.equal(bursts[0].executed, 1);
  assert.equal(bursts[0].results[0].outcome.consumedFrame, true);
  assert.equal(bursts[1].results[0].outcome.reason, 'stale_or_missing_frame_obs_id');
  assert.equal(bursts[2].results[0].outcome.reason, 'mapped_point_in_letterbox');
  assert.deepEqual(events[0], { type: 'mouse_move', x: 1200, y: 650 });
  assert.equal(events[1].button, 'right');
  assert.deepEqual(events[3], { type: 'mouse_move', x: 1200, y: 540 });
  assert.deepEqual(events.map((e) => e.type), [
    'mouse_move', 'mouse_down', 'mouse_up', 'mouse_move', 'key_down', 'key_down', 'key_down', 'key_up',
  ]);
  assert.equal(events[4].key, 'q');
  assert.equal(events[5].repeat, true);
  assert.equal(surface.activeHeldCount, 0);
  assert.equal((await surface.dispatch(move)).reason, 'consumed_single_use_frame');
});

test('an injected VM transport and tracker agree on frame identity and single use', async () => {
  const seen = [], forwarded = [];
  const surfaceAdapter = createRemoteSurfaceAdapter({ kind: 'vm_remote', sendEvent: (e) => seen.push(e) });
  const tracker = createGameplayTracker({ fixes: { gamePlay: true }, executeStep(step) {
    forwarded.push(step);
    return surfaceAdapter.dispatch(step);
  } });
  const aim = { do: 'hover', point: [180, 220] };
  const { bursts } = await runRemoteMobaSurfaceSession({
    tracker, surfaceAdapter, scriptedPlans: [{ steps: [aim, r, d] }, { ...aim, targetSpec: { frameObsId: 'vm-0' } }],
  });
  assert.equal(forwarded.length, 2);
  assert.equal(forwarded[0].x, 180);
  assert.equal(forwarded[0].y, 220);
  assert.equal(bursts[0].obsId, forwarded[0].frameObsId);
  assert.equal(bursts[1].results[0].outcome.ok, false);
  assert.deepEqual(seen, [{ type: 'mouse_move', x: 180, y: 220 }]);
  assert.equal(tracker.authoritySource, 'none');
});

test('planner ownership and failure cleanup apply before probing and between model calls', async () => {
  for (const [run, other] of [[duplex, 'http_loop'], [trio, 'duplex_act']]) {
    const arena = createSimulated2048Arena();
    arena.tracker.claimAuthority(other);
    await assert.rejects(run(arena, [r]), { message: 'Another planner owns this tab' });
    assert.equal(arena.tracker.authoritySource, other);
    assert.equal(arena.nowFn(), 0);
    arena.tracker.releaseAuthority(other);
    await assert.rejects(run(arena, [r, () => { throw Error('planner unavailable'); }]),
      { message: 'planner unavailable' });
    assert.equal(arena.tracker.authoritySource, 'none');
    assert.equal(arena.activeHeldCount, 0);
    assert.equal(arena.state.moves, 1);
  }
});

test('serialized duplex calls route through the compact act fields and close held mouse input on Stop', async () => {
  const arena = createSimulatedMinesweeperArena();
  const result = await duplex(arena, [
    { arguments: '{"do":"click","on":6,"btn":"right"}' },
    { do: 'click', on: 1, ms: 1000, response_id: 'held' },
    { do: 'click', on: 2, response_id: 'held' },
  ], { interruptAtStep: 1 });
  assert.equal(result.steps[0].receipt.board[1], '. . 🚩 .');
  assert.equal(result.ignored.length, 1);
  assert.equal(arena.activeHeldCount, 0);
  assert.equal(arena.events.filter((e) => e.type === 'mouseReleased').length, 2);
  assert.deepEqual(result.tombstones, ['held']);
  assert.equal(byType(result, 'function_call_output').length, 1);
});

test('the simulated PIN detector counts a synthetic key delivered directly to the test transport', async () => {
  const arena = createSimulatedMinesweeperArena();
  assert.equal(arena.authorizeStep(click(99)).verdict, 'refused');
  arena.setPinOpen(true);
  await arena.executeStep(key('4'));
  assert.equal(arena.state.leakedCharacters, 1);
});
test('all four simulators produce stable, independent surfaces at the same virtual time', async () => {
  for (const make of [createSimulated2048Arena, createSimulatedWordleArena,
    createSimulatedMinesweeperArena, createSimulatedCanvasArcadeArena]) {
    const a = make(), b = make();
    a.advance(640); b.advance(640);
    const first = await a.sampleSurface();
    assert.equal(first.rgba.data.length, 1024);
    assert.equal(first.luma16x16.length, 256);
    assert.equal(first.uniformReadback, false);
    assert.deepEqual(first, await b.sampleSurface());
    first.rgba.data.fill(0);
    assert.deepEqual(await a.sampleSurface(), await b.sampleSurface());
  }
});

// Use the parser bundled in stock Node 22 and 24. No package installation is required.
function inspectSyntax() {
  const { parse } = require('internal/deps/acorn/acorn/dist/acorn');
  const inputs = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
  for (const { name, source, allowed, sourceType } of inputs) {
    const tree = parse(source, { sourceType, ecmaVersion: 2024, locations: true });
    function inspect(node) {
      if (!node || typeof node !== 'object') return;
      const callee = node.callee, member = callee?.property?.name ?? callee?.property?.value;
      if (node.regex || callee?.name === 'Reg' + 'Exp' || member === 'Reg' + 'Exp' ||
          ['match', 'matchAll', 'search'].includes(member)) throw Error(name + ' forbidden syntax at ' + node.loc.start.line);
      if (node.type === 'ImportExpression' || (callee?.name === 'require' && !allowed.includes(node.arguments[0]?.value)) ||
          (node.type === 'ImportDeclaration' && !allowed.includes(node.source.value))) {
        throw Error(name + ' unexpected dependency at ' + node.loc.start.line);
      }
      for (const child of Object.values(node)) inspect(child);
    }
    inspect(tree);
  }
}

test('Part 2 passes line, header, dependency and syntax checks including inline browser code', () => {
  const lib = '../../../apps/vlive/web/lib/', job = '../../../apps/vlive/web/tasks/job/';
  const driver = lib + 'surface_driver.mjs', game = job + 'gameplay.mjs';
  const tests = ['node:test', 'node:assert/strict', game, driver];
  const harness = './gameplay_topology_harness.mjs';
  const files = [
    [driver, 220, ['./luma.mjs', './game_keys.mjs']],
    ['./gameplay_surface_driver.test.mjs', 445, tests],
    [harness, 445, [lib + 'game_keys.mjs', lib + 'luma.mjs', driver, game, job + 'game_input_cdp.mjs',
      './gameplay_arena_fixtures.mjs']],
    ['./gameplay_multi_topology.test.mjs', 445, [...tests, 'node:fs', 'node:child_process', harness,
      'internal/deps/acorn/acorn/dist/acorn']],
    ['../fixtures/playable_arcade_showcase.html', 445, []],
  ];
  const header = '// SPDX-License-Identifier: Apache-2.0\n' +
    '// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n';
  const banned = ['new Reg' + 'Exp', 'Reg' + 'Exp(', '.' + 'match(', '.' + 'matchAll(', '.' + 'search(', 'pattern' + '="'];
  const inputs = [];
  for (const [name, cap, allowed] of files) {
    const source = readFileSync(new URL(name, import.meta.url), 'utf8');
    assert.ok(source.endsWith('\n') && source.split('\n').length - 1 <= cap, name);
    for (const token of banned) assert.ok(!source.includes(token), name + ' contains ' + token);
    if (name === driver) {
      assert.ok(source.startsWith(header));
      for (const tag of ['2048', 'wordle', 'minesweeper', 'catcher', 'moba', '://']) {
        assert.ok(!source.toLowerCase().includes(tag), tag);
      }
    }
    if (name.endsWith('.html')) {
      const compact = source.toLowerCase().split(' ').join('').split('\n').join('').split('\t').join('');
      for (const marker of ['pattern' + '=', '://', 'src=', 'url(', '@import', 'fetch(']) assert.ok(!compact.includes(marker));
      for (const marker of ['id="mode-catcher"', 'id="mode-2048"', 'class="grid-container"', 'class="tile-container"',
        'id="new-game"', 'window.__vliveShowcaseState', 'width="640" height="400"']) assert.ok(source.includes(marker));
      assert.equal(compact.split('<script').length, 2);
      const script = source.split('<script>')[1].split('</script>')[0];
      inputs.push({ name, source: script, sourceType: 'script', allowed });
    } else inputs.push({ name, source, sourceType: 'module', allowed });
  }
  execFileSync(process.execPath, ['--expose-internals', '--input-type=commonjs', '-e', '(' + inspectSyntax + ')()'],
    { input: JSON.stringify(inputs) });
});
