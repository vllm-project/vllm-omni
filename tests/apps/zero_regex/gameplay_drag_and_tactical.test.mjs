// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import { runInNewContext } from 'node:vm';
import { createGameplayTracker } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import { buildGameCdpPlan, createCdpInputTracker } from '../../../apps/vlive/web/tasks/job/game_input_cdp.mjs';
import { createRemoteSurfaceAdapter, createViewportTransform, mapPointToSurface } from '../../../apps/vlive/web/lib/surface_driver.mjs';
import { runDuplexRealtimeSession, runQwenThreeModelHttpSession } from './gameplay_topology_harness.mjs';

const cards = '../fixtures/card_and_strategy_showcase.html', arena = '../fixtures/tactical_skillshot_arena.html';
const read = name => readFileSync(new URL(name, import.meta.url), 'utf8');
const scripts = name => read(name).split('<script>').slice(1).map(part => part.split('</script>')[0]);
const table = (seed = 1) => runInNewContext(scripts(cards)[0] + '\ncreateCardGame(seed)', { seed });
const tactical = (rate = 1) => runInNewContext(scripts(arena)[0] + '\ncreateTacticalGame(rate)', { rate });
const snap = game => structuredClone(game.snapshot());
const close = (value, expected, tolerance = .0001) => assert.ok(Math.abs(value - expected) < tolerance, String(value));
const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);
const drag = (on, to) => ({ do: 'drag', on, to });
const click = on => ({ do: 'click', on });
const stock = 'stock-pile', moveSeven = drag('col-0', 'col-1'), moveAce = drag('col-2', 'foundation-0');

// Feed the real tracker and CDP planner a small control map. Commit only on a released mouse button.
function cardDriver(strategy = false) {
  const game = table(), events = [], input = createCdpInputTracker();
  if (strategy) game.switchMode('tictactoe');
  const points = { [stock]: [64, 170] };
  for (let i = 0; i < 5; i++) points['col-' + i] = [71 + 124 * i, 352];
  for (let i = 0; i < 4; i++) points['foundation-' + i] = [288 + 96 * i, 170];
  for (let i = 0; i < 9; i++) points['ttt-' + i] = [106 + 80 * (i % 3), 212 + 80 * Math.floor(i / 3)];
  const control = id => ({ x: points[id][0], y: points[id][1] });
  let origin, time = 0, replyAt = Infinity;
  function sampleSurface() {
    const { columns, foundations, stockCount, wasteTop, tttGrid, score, moves, status } = snap(game);
    const boardSig = JSON.stringify(strategy ? tttGrid : [columns, foundations, stockCount, wasteTop]);
    const details = strategy ? 'TURN: ' + game.turn + ' | STATUS: ' + status :
      'MOVES: ' + moves + ' | FOUNDATIONS: ' + game.banked() + '/' + game.goal;
    return { active: true, boardSig, boardLines: [boardSig], gameHud: ['SCORE: ' + score + ' | ' + details] };
  }
  const send = (method, e) => {
    events.push({ method, ...e });
    const id = Object.keys(points).find(k => points[k][0] === e.x && points[k][1] === e.y);
    if (e.type === 'mousePressed') origin = id;
    if (e.type !== 'mouseReleased') return;
    if (origin !== id) game.transfer(origin, id);
    else if (id === stock) game.draw();
    else if (id.startsWith('ttt-') && game.play(Number(id.slice(4)))) replyAt = time + 60;
  };
  const tracker = createGameplayTracker({ fixes: { gamePlay: true }, sampleSurface, nowFn: () => time,
    sleepFn(ms) { time += ms; if (time >= replyAt) { game.reply(); replyAt = Infinity; } },
    authorizeStep(step) {
      if (step.do === 'drag') step.toOn = step.to;
      const decision = tracker.isMoveBlocked(step);
      return decision.blocked ? { verdict: 'refused', reason: decision.reason } : { verdict: 'authorized' };
    },
    async executeStep(step) {
      const before = sampleSurface();
      await input.runPlan({ send }, buildGameCdpPlan(step, control, { gameSurfaceActive: true }));
      assert.equal(input.activeCount, 0);
      return { result: sampleSurface().boardSig === before.boardSig ? 'nothing changed' : 'board updated' };
    },
  });
  return { game, events, sampleSurface, act: args => tracker.handleDuplexActCall({ argsJson: JSON.stringify(args) }) };
}

test('four clicks on the same stock pile each yield a new board and distinct top card', async () => {
  const d = cardDriver(), boards = new Set([d.sampleSurface().boardSig]), tops = new Set();
  for (let i = 1; i <= 4; i++) {
    const receipt = await d.act(click(stock));
    assert.equal(receipt.status, 'ok');
    assert.deepEqual(receipt.blocked, []);
    assert.equal(d.game.snapshot().moves, i);
    tops.add(d.game.snapshot().wasteTop);
    boards.add(d.sampleSurface().boardSig);
  }
  assert.equal(boards.size, 5);
  assert.equal(tops.size, 4);
  assert.equal(d.events.filter(e => e.type === 'mouseReleased').length, 4);
});

test('CDP drag moves 7♦ onto 8♠ for five points with no reveal', async () => {
  const d = cardDriver(), ack = await d.act(moveSeven);
  assert.deepEqual(ack.hud, ['SCORE: 5 | MOVES: 1 | FOUNDATIONS: 0/20']);
  assert.deepEqual(snap(d.game).columns.slice(0, 2), [[], [null, '8♠', '7♦']]);
  assert.equal(d.events.filter(e => e.type === 'mouseMoved' && e.buttons === 1).length, 6);
});

test('A♠ goes to the spade foundation for ten points and cannot be put on hearts', async () => {
  const d = cardDriver();
  assert.equal(d.game.transfer('col-2', 'foundation-1'), false);
  const ack = await d.act(moveAce);
  assert.deepEqual(ack.hud, ['SCORE: 10 | MOVES: 1 | FOUNDATIONS: 1/20']);
  assert.deepEqual(snap(d.game).foundations, [['A♠'], [], [], []]);
});

test('illegal red on red blocks exactly the attempted drag until the board changes', async () => {
  const d = cardDriver(), before = d.sampleSurface(), red = drag('col-0', 'col-3');
  const first = await d.act(red), count = d.events.length;
  assert.deepEqual(d.sampleSurface(), before);
  assert.deepEqual(first.blocked, ['drag:col-0->col-3']);
  assert.equal((await d.act(red)).reason, 'blocked_on_unchanged_game_state');
  assert.equal(d.events.length, count);
  assert.deepEqual((await d.act(moveSeven)).blocked, []);
});

const opening = [moveSeven, moveAce, ...Array(4).fill(drag('col-4', 'col-1')), ...Array(2).fill(drag('col-4', 'foundation-1'))];
test('eight consecutive transfers reveal five cards and bank three', async () => {
  const d = cardDriver(), scores = [];
  for (const step of opening) {
    assert.equal((await d.act(step)).status, 'ok');
    scores.push(d.game.snapshot().score);
  }
  assert.deepEqual(scores, [5, 15, 25, 35, 45, 55, 70, 80]);
  assert.equal(d.game.banked(), 3);
  assert.deepEqual(snap(d.game).columns[1], [null, '8♠', '7♦', '6♣', '5♥', '4♠', '3♦']);
  assert.equal(d.game.transfer('col-1', 'col-3', 2), false);
  assert.equal(d.game.transfer('col-1', 'col-0', 0), false);
});

test('a full face-up run transfers to an alternate color and non-kings cannot enter an empty pile', () => {
  const game = table();
  game.transfer('col-0', 'col-1');
  game.transfer('col-4', 'col-1');
  assert.equal(game.transfer('col-1', 'col-0', 2), false);
  assert.equal(game.transfer('col-1', 'col-3', 2), false);
  for (const card of ['K♥', 'Q♠', 'J♥', '10♠', '9♥']) {
    for (let n = 0; n < 42 && game.snapshot().wasteTop !== card; n++) game.draw();
    assert.equal(game.snapshot().wasteTop, card);
    assert.ok(game.transfer('waste-pile', 'col-0'));
  }
  assert.ok(game.transfer('col-1', 'col-0', 1));
  assert.deepEqual(snap(game).columns[0].slice(-4), ['9♥', '8♠', '7♦', '6♣']);
  assert.deepEqual(snap(game).columns[1], ['Q♣']);
});

test('stock order is seeded, repeatable, exhaustible and recyclable', () => {
  function sequence(seed) {
    const game = table(seed);
    const values = Array.from({ length: 39 }, () => { game.draw(); return game.snapshot().wasteTop; });
    assert.equal(new Set(values).size, 39);
    assert.equal(game.snapshot().stockCount, 0);
    game.draw();
    assert.equal(game.snapshot().wasteTop, null);
    game.draw();
    assert.equal(game.snapshot().wasteTop, values[0]);
    return values;
  }
  assert.deepEqual(sequence(1), sequence(1));
  assert.notDeepEqual(sequence(1), sequence(2));
});

test('a legal solution reaches the mini goal and all 52 cards without hidden-state access', () => {
  for (const seed of [1, 2, 73]) {
    const game = table(seed);
    for (const { on, to } of opening) assert.ok(game.transfer(on, to));
    for (let n = 0; n < 180 && game.banked() < 52; n++) {
      if (game.goal === 20 && game.banked() === 20) {
        assert.equal(game.snapshot().status, 'Goal reached!');
        assert.equal(game.draw(), false);
        game.continueDeal();
      }
      const moved = ['waste-pile', ...[0, 1, 2, 3, 4].map(i => 'col-' + i)].some(from =>
        [0, 1, 2, 3].some(i => game.transfer(from, 'foundation-' + i)));
      if (!moved) assert.ok(game.draw());
    }
    const s = snap(game);
    assert.equal(s.status, 'Cleared!');
    assert.equal(new Set(s.foundations.flat()).size, 52);
    assert.equal(s.score, 585);
    s.foundations[0].length = 0;
    assert.equal(game.banked(), 52);
  }
});

test('X beats the priority opponent in three clicks and New Round preserves the win', async () => {
  const d = cardDriver(true);
  for (const cell of [0, 3, 6]) assert.equal((await d.act(click('ttt-' + cell))).status, 'ok');
  assert.deepEqual(d.sampleSurface().gameHud, ['SCORE: 1 | TURN: X | STATUS: X wins!']);
  assert.deepEqual(snap(d.game).tttGrid, ['X', '', 'O', 'X', 'O', '', 'X', '', '']);
  assert.equal(d.game.play(7), false);
  d.game.newRound();
  assert.equal(d.game.snapshot().score, 1);
  assert.deepEqual(snap(d.game).tttGrid, Array(9).fill(''));
});

test('turn gating prevents double moves and stale replies after reset or mode switch', () => {
  const game = table();
  game.switchMode('tictactoe');
  assert.ok(game.play(0)); assert.equal(game.play(2), false);
  game.switchMode('solitaire'); assert.equal(game.reply(), false);
  game.switchMode('tictactoe'); game.newRound(); assert.equal(game.reply(), false);
  assert.ok(game.play(1)); assert.ok(game.reply()); assert.equal(game.play(4), false);
  assert.ok(game.play(5)); assert.ok(game.reply()); assert.ok(game.play(6)); assert.ok(game.reply());
  assert.equal(game.snapshot().status, 'O wins!');
});

test('the opponent can also be held to a draw after five valid turns', () => {
  const game = table();
  game.switchMode('tictactoe');
  for (const index of [0, 1, 6, 5, 7]) {
    assert.ok(game.play(index));
    if (index !== 7) assert.ok(game.reply());
  }
  assert.equal(game.snapshot().status, 'Draw');
  assert.equal(game.snapshot().score, 0);
});

test('the hazard resolves exactly once, at 800 ms, from a fixed center', () => {
  const g = tactical(), start = snap(g);
  g.move(420, start.hero.y); g.advance(799);
  assert.deepEqual(snap(g).hazard, start.hazard);
  assert.equal(g.snapshot().score, 0);
  g.advance(1);
  const after = snap(g);
  close(distance(after.hero, start.hero), 176);
  assert.deepEqual([after.dodges, after.score, after.hazard.active], [1, 5, false]);
  g.advance(2400);
  assert.equal(g.snapshot().hazard.active, true);
  g.advance(800);
  assert.equal(g.snapshot().dodges, 1);
});

test('Q launches a 14 px orb at 360 px per second and obeys a 350 ms cooldown', () => {
  const g = tactical(), { hero, enemy } = snap(g);
  g.point(enemy.x, enemy.y); g.down('Q'); g.up('q'); g.advance(349);
  assert.equal(g.cast('q'), false);
  const orb = g.snapshot().projectiles[0];
  close(distance(orb, hero), .349 * 360);
  assert.equal(orb.r, 14);
  g.advance(1); assert.ok(g.cast('q'));
  assert.equal(g.snapshot().projectiles.length, 2);
  g.advance(650);
  assert.equal(g.snapshot().hits, 1);
  assert.notDeepEqual(snap(g).enemy, enemy);
  g.advance(2400);
  assert.deepEqual(snap(g).projectiles, []);
});

test('E dashes toward the cursor and resets the waypoint, with an 800 ms cooldown', () => {
  const g = tactical(), before = snap(g);
  g.point(460, 40); g.down('E'); g.up('e');
  close(distance(g.snapshot().hero, before.hero), 110);
  g.advance(799); assert.equal(g.cast('e'), false);
  g.advance(1); assert.equal(g.snapshot().score, 5);
  assert.ok(g.cast('e'));
  close(distance(g.snapshot().hero, before.hero), 220);
  g.advance(2000); close(distance(g.snapshot().hero, before.hero), 220);
});

test('WASD and arrow diagonals normalize speed, clamp edges and release on clear', () => {
  const g = tactical(), start = snap(g).hero;
  g.down('w'); g.down('ArrowRight'); g.advance(200);
  close(distance(start, g.snapshot().hero), 44);
  g.advance(4000); g.clear();
  const s = snap(g);
  assert.deepEqual(s.heldKeys, []);
  assert.deepEqual([s.hero.x, s.hero.y], [619, 21]);
  g.advance(50);
  assert.deepEqual(snap(g).hero, s.hero);
  s.hero.x = 0; s.hazard.active = true;
  assert.notEqual(g.snapshot().hero.x, 0);
});

test('fixed stepping is invariant to fractional frame partitioning at all three rates', () => {
  for (const rate of [.65, 1, 1.4]) {
    const a = tactical(rate), b = tactical(rate);
    for (const g of [a, b]) { g.down('d'); g.cast('q'); }
    a.advance(1000);
    for (let i = 0; i < 60; i++) b.advance(1000 / 60);
    assert.deepEqual(snap(a), snap(b));
    close(a.snapshot().hero.x, 146 + 220 * rate);
  }
});

// The page is a 4:3 console with 40 logical pixels above the canvas. The VM itself is 16:9.
const consoleFit = createViewportTransform({ surfaceWidth: 640, surfaceHeight: 480, viewWidth: 1920, viewHeight: 1080 });
const targets = [[299, 257], [442, 206], [370, 172]];
function tacticalDriver() {
  const g = tactical(), events = [], actions = [], history = [];
  let time = 0, sequence = 0, video;
  const advance = ms => { g.advance(ms); time += ms; };
  const surface = createRemoteSurfaceAdapter({
    kind: 'vm_remote', width: 1920, height: 1080, os: 'linux', sleepFn: advance, nowFn: () => time,
    sendEvent(e) {
      events.push(e);
      if (e.type === 'key_down') g.down(e.key);
      if (e.type === 'key_up') g.up(e.key);
      if (e.x === undefined) return;
      const p = mapPointToSurface([e.x, e.y], consoleFit);
      assert.ok(p.ok && p.y >= 40 && p.y < 440);
      if (e.type === 'mouse_move') g.point(p.exactX, p.exactY - 40);
      if (e.type === 'mouse_down' && e.button === 'right') g.move(p.exactX, p.exactY - 40);
    },
  });
  // Deterministic 16×16 observations of the warning sweep, actors and shots for the real tempo probe.
  function sampleSurface() {
    const { hero, enemy, hazard, projectiles, clock, score, hits, dodges } = g.frame();
    const luma16x16 = Array.from({ length: 256 }, (_, i) => {
      const p = { x: (i % 16 + .5) * 40, y: (Math.floor(i / 16) + .5) * 25 };
      if (projectiles.some(orb => distance(p, orb) < 24)) return 250;
      if (distance(p, hero) < 25 || distance(p, enemy) <= 23) return 180;
      if (hazard.active && distance(p, hazard) < hazard.r) {
        const theta = Math.atan2(p.x - hazard.x, hazard.y - p.y) / (2 * Math.PI);
        return (theta + 1) % 1 < (clock % 3200) / 800 ? 145 : 76;
      }
      return 30;
    });
    const hud = 'SCORE: ' + score + ' | HITS: ' + hits + ' | DODGES: ' + dodges;
    return { active: true, gameHud: [hud], boardLines: [], luma16x16 };
  }
  const frame = () => 'frame-' + ++sequence;
  const host = {
    g, events, surface, actions, history, advance, sampleSurface,
    stream(callback) { video = callback; video?.(time, frame()); },
    nextVideoFrame() { advance(1000); video(time, frame()); },
    capture(tracker) {
      const id = frame();
      return tracker.recordObservation({ frameUrl: id, frameObsId: id, sample: sampleSurface() });
    },
    authorizeStep: () => ({ verdict: 'authorized' }),
    async executeStep(step) {
      const before = snap(g);
      await surface.observe({ obsId: 'surface-' + actions.length });
      const response = await surface.dispatch(step);
      actions.push({ step, response });
      history.push(snap(g));
      host.actionDelta = JSON.stringify(before) !== JSON.stringify(snap(g));
      host.lastRaw = { code: response.ok ? 'OK' : 'REFUSED', result: response.reason || 'dispatched' };
      return host.lastRaw;
    },
    releaseHeldInputs: surface.releaseAll,
  };
  host.tracker = createGameplayTracker({ ...host, nowFn: () => time, sleepFn: advance, fixes: { gamePlay: true } });
  return host;
}
function verifyTactical(host, out) {
  assert.equal(out.tempo, 'real_time');
  assert.equal(out.steps.length, 3);
  assert.ok(out.steps.every(s => s.receipt.ok && !s.lease.halt));
  assert.ok(host.actions.every(a => a.response.ok && a.response.consumedFrame));
  assert.deepEqual(host.events.map(e => e.type), ['mouse_move', 'mouse_down', 'mouse_up',
    'mouse_move', 'key_down', 'key_up', 'mouse_move', 'key_down', 'key_up']);
  assert.equal(host.events[1].button, 'right');
  assert.deepEqual([host.events[4].key, host.events[7].key], ['q', 'e']);
  const [walk, shot, dash] = host.history;
  close(walk.hero.targetX, 292);
  assert.equal(shot.dodges, 1);
  assert.equal(shot.projectiles.length, 1);
  assert.ok(distance(shot.aim, shot.enemy) < 2);
  close(distance(dash.hero, shot.hero), 110);
  assert.deepEqual([dash.hits, dash.dodges, dash.score], [1, 1, 15]);
  assert.deepEqual(out.steps.at(-1).receipt.hud, ['SCORE: 15 | HITS: 1 | DODGES: 1']);
  assert.equal(host.surface.activeHeldCount, 0);
  assert.deepEqual(dash.heldKeys, []);
  assert.equal(host.tracker.authoritySource, 'none');
}

test('duplex act calls on the letterboxed VM dodge, aim before Q, hit and dash', async () => {
  const host = tacticalDriver();
  const commands = [{ do: 'click', btn: 'right' }, { do: 'key', k: 'q' }, { do: 'key', k: 'e' }];
  const scriptedModelCalls = commands.map((cmd, i) => ({ ...cmd, x: targets[i][0], y: targets[i][1] }));
  const result = await runDuplexRealtimeSession({ arena: host, scriptedModelCalls });
  assert.ok(!result.messages.some(m => m.type === 'input.text.append'));
  assert.deepEqual(result.messages.filter(m => m.type === 'function_call').map(m => JSON.parse(m.arguments)), scriptedModelCalls);
  verifyTactical(host, result);
});

test('Qwen HTTP trio grounds each targeted action on NOW only through the same VM adapter', async () => {
  const host = tacticalDriver();
  const scriptedPlanner = [{ do: 'click', button: 'right' }, { do: 'key', key: 'q' }, { do: 'key', key: 'e' }];
  const result = await runQwenThreeModelHttpSession({ arena: host, scriptedPlanner, scriptedListener: () => '',
    scriptedMolmoGrounder: (_, i) => [targets[i][0] / 640 * 1000, targets[i][1] / 480 * 1000] });
  for (const [i, item] of result.planners.entries()) {
    assert.equal(item.imgs.length, 2);
    assert.deepEqual(result.grounders[i].imgs, [item.imgs[0]]);
    assert.ok(result.grounders[i].text.includes('visualMotion'));
    assert.deepEqual(item.sound, []);
    assert.deepEqual(result.steps[i].step.point, targets[i]);
  }
  verifyTactical(host, result);
});

test('the outer letterbox rejects a click without consuming the VM observation', async () => {
  const { events, surface } = tacticalDriver();
  await surface.observe({ obsId: 'first' });
  assert.equal((await surface.dispatch({ do: 'click', button: 'right', x: 299, y: 59 })).reason, 'mapped_point_in_letterbox');
  assert.equal(events.length, 0);
  assert.ok((await surface.dispatch({ do: 'click', button: 'right', x: 299, y: 257 })).ok);
  assert.equal((await surface.dispatch({ do: 'key', key: 'e' })).reason, 'consumed_single_use_frame');
});

// Use the parser bundled with stock Node 22 and 24 in an isolated process.
function inspectSyntax() {
  const { parse } = require('internal/deps/acorn/acorn/dist/acorn');
  for (const { name, source, sourceType, allowed } of JSON.parse(require('node:fs').readFileSync(0, 'utf8'))) {
    function visit(node) {
      if (!node || typeof node !== 'object') return;
      const callee = node.callee, member = callee?.property?.name ?? callee?.property?.value;
      if (node.regex || callee?.name === 'Reg' + 'Exp' || member === 'Reg' + 'Exp' ||
          ['match', 'matchAll', 'search'].includes(member)) throw Error(name + ' forbidden syntax at ' + node.start);
      if (node.type === 'ImportExpression' || (callee?.name === 'require' && !allowed.includes(node.arguments[0]?.value)) ||
          (node.type === 'ImportDeclaration' && !allowed.includes(node.source.value))) throw Error(name + ' dependency');
      for (const child of Object.values(node)) visit(child);
    }
    visit(parse(source, { sourceType, ecmaVersion: 2024 }));
  }
}

test('all five files meet line, import and syntax gates, including every offline script and HTML attribute', () => {
  const app = '../../../apps/vlive/web/', audit = './gameplay_proof_auditor.mjs';
  const tests = ['node:test', 'node:assert/strict', 'node:vm', 'node:fs', 'node:child_process', 'node:crypto',
    'internal/deps/acorn/acorn/dist/acorn', app + 'lib/surface_driver.mjs', app + 'tasks/job/gameplay.mjs',
    app + 'tasks/job/game_input_cdp.mjs', './gameplay_topology_harness.mjs', audit];
  const inputs = [];
  for (const name of [cards, arena, audit, './gameplay_drag_and_tactical.test.mjs', './gameplay_proof_auditor.test.mjs']) {
    const source = read(name);
    assert.ok(source.endsWith('\n') && source.split('\n').length - 1 <= (name === audit ? 340 : 445), name);
    for (const token of ['new Reg' + 'Exp', 'Reg' + 'Exp(', '.' + 'match(', '.' + 'matchAll(', '.' + 'search(', 'pattern' + '=']) {
      assert.ok(!source.includes(token), name + ' contains ' + token);
    }
    if (name.endsWith('.html')) {
      const compact = source.toLowerCase().split(' ').join('').split('\n').join('').split('\t').join('');
      for (const token of ['pattern' + '=', '://', 'src=', 'href="//', 'url(', '@import', 'fetch(', 'xmlhttprequest']) {
        assert.ok(!compact.includes(token), name + ' contains ' + token);
      }
      const markup = source.slice(0, source.indexOf('<script>')).toLowerCase();
      for (const tag of markup.split('<').slice(1)) {
        const attrs = tag.split('>')[0].split(' ').slice(1);
        assert.ok(!attrs.some(attr => attr.startsWith('on') && attr.includes('=')), name + ' inline event');
      }
      const parts = scripts(name);
      assert.equal(parts.length, 2);
      assert.equal(source.toLowerCase().split('<script').length - 1, parts.length);
      assert.equal(source.split('</script>').length - 1, parts.length);
      for (const part of parts) inputs.push({ name, source: part, sourceType: 'script', allowed: [] });
    } else inputs.push({ name, source, sourceType: 'module', allowed: name === audit ? ['node:crypto', 'node:util/types'] : tests });
  }
  execFileSync(process.execPath, ['--expose-internals', '--input-type=commonjs', '-e', '(' + inspectSyntax + ')()'],
    { input: JSON.stringify(inputs) });
});
