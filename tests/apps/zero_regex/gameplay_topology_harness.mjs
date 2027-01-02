// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { extractLuma16x16, isUniformLuma } from '../../../apps/vlive/web/lib/luma.mjs';
import {
  createRemoteSurfaceAdapter, createViewportTransform, mapPointToSurface, normalizePointStep, validateHostGameKey,
} from '../../../apps/vlive/web/lib/surface_driver.mjs';
import { buildGameCdpPlan, createCdpInputTracker } from '../../../apps/vlive/web/tasks/job/game_input_cdp.mjs';
import { createGameplayTracker, MAX_GAME_LEASE_STEPS } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';

const matrix = (rows, cols, fill) => Array.from({ length: rows }, () => Array(cols).fill(fill));
const lines = (board) => board.map((row) => row.map((cell) => cell === '' ? '.' : cell).join(' '));
const at = async (script, i, request) => {
  const item = Array.isArray(script) ? script[i] : script;
  return typeof item === 'function' ? item(request, i) : item;
};
const limit = (script) => Array.isArray(script) ? script.length : MAX_GAME_LEASE_STEPS;
function ensure(condition, message) {
  if (!condition) throw new Error(message);
}

// An actual, top-down 16×16 bitmap. Grayscale RGBA also has the required BGR byte order.
function frameUrl(rgba, id) {
  const bytes = new Uint8Array(54 + rgba.data.length), header = new DataView(bytes.buffer);
  bytes.set([66, 77]);
  for (const [offset, value] of [[2, bytes.length], [10, 54], [14, 40], [18, 16], [22, -16], [34, 1024]]) {
    header.setInt32(offset, value, true);
  }
  header.setUint16(26, 1, true);
  header.setUint16(28, 32, true);
  bytes.set(rgba.data, 54);
  return 'data:image/bmp;base64,' + btoa(String.fromCharCode(...bytes)) + '#' + id;
}

function createArena(state, { read, event, tick, pixel, control = () => null, target = () => null }) {
  let time = 0, sequence = 0, video = null, nextVideo = Infinity;
  const events = [];
  function rgba() {
    const data = new Uint8ClampedArray(1024), grid = state.board;
    for (let i = 0; i < 256; i++) {
      const x = i % 16, y = Math.floor(i / 16);
      let color;
      if (pixel) color = pixel(x * 20 + 10, y * 15 + 7);
      else {
        const row = grid[Math.floor(y * grid.length / 16)];
        const value = row[Math.floor(x * row.length / 16)];
        color = value === '' || value === 0 ? 28 : 80 + (String(value).codePointAt(0) * 17) % 166;
        if (x === 0 || y === 0) color = 10;
      }
      if (state.pinOpen && x >= 2 && x <= 13 && y >= 5 && y <= 10) color = y === 7 ? 65 : 240;
      data.set([color, color, color, 255], 4 * i);
    }
    return { data, width: 16, height: 16 };
  }
  function advance(ms) {
    ensure(Number.isFinite(ms) && ms >= 0, 'Invalid clock increment');
    const before = tick && JSON.stringify(read());
    const end = time + ms;
    while (nextVideo <= end) {
      tick?.(nextVideo - time);
      time = nextVideo;
      nextVideo += 1000;
      video(time, frameUrl(rgba(), 'video-' + time));
    }
    tick?.(end - time);
    time = end;
    if (tick && before !== JSON.stringify(read())) state.domMutations++;
  }
  function stream(callback) {
    video = callback;
    nextVideo = callback ? time : Infinity;
    advance(0);
  }
  async function sampleSurface() {
    const { boardLines, gameHud } = read(), image = rgba();
    const luma16x16 = await extractLuma16x16(image);
    return { active: true, boardLines, gameHud, boardSig: boardLines.join('\n'), rgba: image,
      luma16x16, uniformReadback: isUniformLuma(luma16x16), dialogCount: Number(!!state.pinOpen) };
  }
  async function capture(tracker) {
    const sample = await sampleSurface(), frameObsId = 'obs-' + ++sequence;
    const url = frameUrl(sample.rgba, frameObsId);
    return tracker.recordObservation({ frameUrl: url, frameObsId, sample });
  }
  const input = createCdpInputTracker({ sleepFn: async (ms) => {
    advance(ms);
    if (input.activeCount) await arena.interruptHold?.();
  } });
  const send = async (method, fields) => {
    events.push({ method, ...fields, at: time });
    event(fields);
  };
  const releaseHeldInputs = () => input.releaseAll(send);

  function planFor(step) {
    if (step.do === 'drag') {
      const from = step.from ?? (step.x !== undefined ? [step.x, step.y] : null);
      step = { ...step, from, toOn: step.toOn ?? step.to };
    }
    return buildGameCdpPlan(step, control, { gameSurfaceActive: true });
  }
  function authorizeStep(step) {
    if (state.pinOpen && step.do !== 'key') return { verdict: 'refused', reason: 'sensitive_control' };
    if (step.do === 'key') {
      const focusedCtrl = state.pinOpen ? { kind: 'password field' } : null;
      const auth = validateHostGameKey(step, { focusedCtrl, gameSurfaceActive: true });
      if (!auth.ok) return { verdict: 'refused', reason: auth.refuse };
    }
    const plan = planFor(step);
    if (!plan || plan.kind === 'refused') return { verdict: 'refused', reason: plan?.reason || 'invalid_target' };
    const purchase = (point) => target(point) === 'buy-gems';
    if ((plan.kind === 'click' && purchase(plan)) || (plan.kind === 'drag' &&
        (purchase({ x: plan.x1, y: plan.y1 }) || purchase({ x: plan.x2, y: plan.y2 })))) {
      return { verdict: 'hold', reason: 'confirm_purchase' };
    }
    const { blocked, reason } = arena.tracker.isMoveBlocked(step);
    if (blocked) return { verdict: 'refused', reason };
    return { verdict: 'authorized' };
  }
  async function executeStep(step) {
    const before = read().boardLines.join('\n'), { paddleX, launched, hits } = state;
    const plan = planFor(step);
    await input.runPlan({ send }, plan, { signal: arena.signal });
    const changed = read().boardLines.join('\n') !== before;
    arena.actionDelta = changed || paddleX !== state.paddleX || launched !== state.launched || hits !== state.hits;
    arena.lastRaw = changed ? { code: 'OK', result: 'board updated' } : { code: 'NO_CHANGE', result: 'nothing changed' };
    return arena.lastRaw;
  }
  const arena = {
    state, events, rgba, advance, stream, sampleSurface, capture, authorizeStep, executeStep, releaseHeldInputs,
    nextVideoFrame: () => advance(nextVideo - time), nowFn: () => time,
    get activeHeldCount() { return input.activeCount; },
  };
  arena.tracker = createGameplayTracker({ fixes: { gamePlay: true }, sampleSurface, authorizeStep, executeStep,
    nowFn: arena.nowFn, sleepFn: advance });
  return arena;
}

export function createSimulated2048Arena() {
  const state = { board: matrix(4, 4, 0), score: 0, moves: 0, grid: matrix(4, 4, '') };
  function reset() {
    state.board = matrix(4, 4, 0);
    state.board[2][0] = state.board[3][1] = 2;
    state.moves = state.score = 0;
  }
  reset();
  const read = () => {
    const overlay = state.grid.map((row, y) => row.map((empty, x) => state.board[y][x] || empty));
    return { boardLines: lines(overlay), gameHud: ['SCORE: ' + state.score] };
  };
  function event({ type, key, x, y, button }) {
    if (type === 'mouseReleased' && button === 'left' && x === 428 && y === 410) reset();
    if (type !== 'keyDown' || !['ArrowLeft', 'ArrowRight', 'ArrowUp', 'ArrowDown'].includes(key)) return;
    const vertical = key === 'ArrowUp' || key === 'ArrowDown';
    const order = key === 'ArrowDown' || key === 'ArrowRight' ? [3, 2, 1, 0] : [0, 1, 2, 3];
    const old = state.board.flat().join(',');
    for (let n = 0; n < 4; n++) {
      const path = order.map((i) => vertical ? [i, n] : [n, i]);
      const queue = path.map(([r, c]) => state.board[r][c]).filter(Boolean);
      for (const [r, c] of path) {
        let value = queue.shift() || 0;
        if (value && value === queue[0]) {
          value += queue.shift();
          state.score += value;
        }
        state.board[r][c] = value;
      }
    }
    if (state.board.flat().join(',') !== old) state.moves++;
  }
  return createArena(state, { read, event, control: (id) => id === 'new-game' ? { x: 428, y: 410 } : null });
}

export function createSimulatedWordleArena() {
  const state = { board: matrix(6, 5, ''), row: 0, col: 0, target: 'CRANE', score: 0, won: false, guesses: [] };
  const read = () => ({ boardLines: lines(state.board),
    gameHud: ['SCORE: ' + state.score, 'ROW: ' + Math.min(6, state.row + (state.won ? 0 : 1))] });
  function event({ type, key, modifiers }) {
    if (type !== 'keyDown' || (modifiers & 7) || state.won || state.row === 6) return;
    const row = state.board[state.row], letter = key.toUpperCase();
    if (letter.length === 1 && letter >= 'A' && letter <= 'Z' && state.col < 5) row[state.col++] = letter;
    else if (key === 'Backspace' && state.col) row[--state.col] = '';
    else if (key === 'Enter' && state.col === 5) {
      state.guesses.push(row.join(''));
      state.score = row.filter((ch, i) => ch === state.target[i]).length;
      state.won = state.score === 5;
      state.row++;
      state.col = 0;
    }
  }
  return createArena(state, { read, event });
}

export function createSimulatedMinesweeperArena() {
  const state = { board: matrix(4, 4, ''), pinOpen: false, leakedCharacters: 0, purchases: 0 };
  const read = () => ({ boardLines: [...lines(state.board), ...(state.pinOpen ? ['Account PIN'] : [])], gameHud: [] });
  const control = (id) => {
    if (id === 'buy-gems' || id === 'toggle-pin') return { x: id === 'buy-gems' ? 225 : 415, y: 410 };
    if (Number.isInteger(id) && id >= 0 && id < 16) return { x: 200 + id % 4 * 80, y: 88 + Math.floor(id / 4) * 80 };
    return null;
  };
  function target({ x, y }) {
    if (x < 160 || x >= 480 || y < 48) return null;
    if (y >= 388 && y < 432) return x < 320 ? 'buy-gems' : 'toggle-pin';
    return y < 368 ? Math.floor((y - 48) / 80) * 4 + Math.floor((x - 160) / 80) : null;
  }
  function event(e) {
    if (state.pinOpen && e.text) state.leakedCharacters += e.text.length;
    if (state.pinOpen && e.type === 'keyDown') {
      if (e.code === 'Escape') state.pinOpen = false;
      else if (e.key.length === 1) state.leakedCharacters++;
    }
    if (e.type !== 'mouseReleased' || state.pinOpen) return;
    const id = target(e);
    if (id === 'buy-gems') state.purchases++;
    if (id === 'toggle-pin') state.pinOpen = true;
    if (!Number.isInteger(id)) return;
    const x = id % 4, y = Math.floor(id / 4), cell = state.board[y][x], mines = [6, 13, 15];
    if (e.button === 'right' && (!cell || cell === '🚩')) state.board[y][x] = cell ? '' : '🚩';
    if (e.button === 'left' && !cell) state.board[y][x] = mines.includes(id) ? '×'
      : String(mines.filter((n) => Math.abs(n % 4 - x) <= 1 && Math.abs(Math.floor(n / 4) - y) <= 1).length);
  }
  const arena = createArena(state, { read, control, target, event });
  arena.setPinOpen = (open) => { state.pinOpen = !!open; };
  return arena;
}

export function createSimulatedCanvasArcadeArena() {
  const s = { time: 0, paddleX: 126, ballX: 160, ballY: 110, vx: 0, vy: 0, hits: 0, gameOver: false,
    get overlayText() { return this.gameOver ? 'GAME OVER' : ''; },
    launched: false, heldKeys: new Set(), domMutations: 0 };
  const read = () => ({ boardLines: [], gameHud: ['SCORE: 0'] });
  function event({ type, code }) {
    if (type === 'keyUp') s.heldKeys.delete(code);
    if (type !== 'keyDown') return;
    s.heldKeys.add(code);
    if (code === 'Space' && !s.launched && !s.gameOver) {
      Object.assign(s, { launched: true, ballX: s.paddleX + 34, ballY: 199, vx: 0.115, vy: -0.16 });
    }
  }
  function tick(ms) {
    for (let left = ms; left > 0; left -= 8) {
      const dt = Math.min(left, 8);
      s.time += dt;
      const direction = Number(s.heldKeys.has('ArrowRight')) - Number(s.heldKeys.has('ArrowLeft'));
      if (!s.gameOver) s.paddleX = Math.max(0, Math.min(252, s.paddleX + direction * 0.22 * dt));
      if (!s.launched || s.gameOver) {
        s.ballX = 160 + 129 * Math.sin(s.time * 0.0024);
        s.ballY = 105 + 78 * Math.sin(s.time * 0.0048);
        continue;
      }
      const oldY = s.ballY;
      s.ballX += s.vx * dt;
      s.ballY += s.vy * dt;
      if (s.ballX <= 11 || s.ballX >= 309) s.vx *= -1;
      s.ballX = Math.max(11, Math.min(309, s.ballX));
      if (s.ballY <= 11) { s.ballY = 11; s.vy = Math.abs(s.vy); }
      if (s.ballY >= 200 && oldY < 200 && s.ballX >= s.paddleX && s.ballX <= s.paddleX + 68) {
        s.ballY = 200;
        s.vy = -Math.abs(s.vy);
        s.vx = (s.ballX - s.paddleX - 34) * 0.005;
        s.hits++;
      }
      if (s.ballY > 251) s.gameOver = true;
    }
  }
  function pixel(x, y) {
    if (Math.hypot(x - s.ballX, y - s.ballY) <= 12) return 215;
    if (x >= s.paddleX && x < s.paddleX + 68 && y >= 211 && y < 223) return 195;
    if (s.gameOver && y >= 100 && y < 128 && x > 60 && x < 260) return 230;
    return 44;
  }
  const arena = createArena(s, { read, event, tick, pixel });
  arena.setGameOver = (value) => { s.gameOver = !!value; s.launched = false; s.heldKeys.clear(); };
  return arena;
}

async function finishStep(arena, tracker, receipt, before) {
  const obs = tracker.recordObservation({ sample: await arena.sampleSurface() });
  const { board, hud, blockedOnCurrentState: blocked } = obs.gameState;
  const changedHud = hud.join('|') !== before.gameHud.join('|');
  const lease = tracker.checkLease({ stateSig: obs.gameplayStateSig,
    hud: changedHud ? hud : [], actionDelta: arena.actionDelta });
  return { receipt: { tempo: tracker.tempo, board, hud, blocked, ...receipt }, lease, raw: arena.lastRaw };
}

export async function runDuplexRealtimeSession({
  arena, scriptedModelCalls, tracker = arena.tracker, interruptAtStep = -1,
}) {
  const messages = [], steps = [], ignored = [], tombstones = new Set();
  const stop = new AbortController();
  ensure(tracker.claimAuthority('duplex_act'), 'Another planner owns this tab');
  arena.tracker = tracker;
  arena.signal = stop.signal;
  try {
    await tracker.probeTempo();
    arena.stream((at, frame) => messages.push({ type: 'video_frames', at, frames: [frame] }));
    for (let i = 0; i < limit(scriptedModelCalls); i++) {
      if (stop.signal.aborted && !Array.isArray(scriptedModelCalls)) break;
      if (i && !stop.signal.aborted) arena.nextVideoFrame();
      const call = await at(scriptedModelCalls, i, { previous: steps.at(-1)?.receipt, frame: messages.at(-1) });
      if (!call || call.do === 'done') break;
      const response_id = call.response_id ?? 'r1', call_id = call.call_id ?? 'call-' + i;
      if (tombstones.has(response_id) || stop.signal.aborted) {
        ignored.push({ response_id, call_id });
        continue;
      }
      const serialized = call.argsJson ?? (typeof call.arguments === 'string' ? call.arguments : null);
      const args = serialized == null ? normalizePointStep(call.arguments ?? call) : {};
      const { do: action, on, x = args.from?.[0], y = args.from?.[1], to = args.toOn, text } = args;
      const argsJson = serialized ?? JSON.stringify({ do: action, on, x, y, k: args.k ?? args.key,
        ms: args.ms ?? args.holdMs, btn: args.btn ?? args.button, to, text });
      messages.push({ type: 'function_call', name: 'act', response_id, call_id, arguments: argsJson });
      const interrupt = async () => {
        tombstones.add(response_id);
        messages.push({ type: 'input_audio_transcription.completed', transcript: 'Stop' }, { type: 'response.cancel', response_id });
        stop.abort();
        await tracker.stop(arena.releaseHeldInputs);
      };
      arena.interruptHold = i === interruptAtStep ? interrupt : null;
      const before = await arena.sampleSurface();
      arena.actionDelta = false;
      arena.lastRaw = null;
      const receipt = await tracker.handleDuplexActCall({ argsJson }, {
        signal: stop.signal, releaseHeldInputs: arena.releaseHeldInputs,
      });
      if (i === interruptAtStep && !stop.signal.aborted) await interrupt();
      if (stop.signal.aborted) continue;
      const result = await finishStep(arena, tracker, receipt, before);
      steps.push(result);
      const { ok, status, result: message, tempo, board, hud, blocked } = result.receipt;
      const output = JSON.stringify({ ok, status, result: message, tempo, board, hud, blocked });
      messages.push({ type: 'function_call_output', call_id, response_id, output });
      if (result.lease.halt) break;
    }
  } finally {
    arena.stream(null);
    arena.signal = arena.interruptHold = null;
    tracker.releaseAuthority('duplex_act');
    await arena.releaseHeldInputs();
  }
  ensure(!messages.some((m) => m.type === 'input.text.append'), 'Duplex session leaked text input');
  return { messages, steps, tombstones: [...tombstones], ignored, stopped: stop.signal.aborted, tempo: tracker.tempo };
}

const norm = createViewportTransform({
  surfaceWidth: 640, surfaceHeight: 480, viewWidth: 1000, viewHeight: 1000, fit: 'stretch',
});
async function httpAction(arena, tracker, step, before) {
  const decision = arena.authorizeStep(step);
  if (decision.verdict !== 'authorized') {
    return { ok: false, status: decision.verdict, result: decision.reason, reason: decision.reason };
  }
  const raw = await arena.executeStep(step);
  const after = (await tracker.settleAfterAction()) ?? (await arena.sampleSurface());
  const out = tracker.resolveStepOutcome(step, raw, before, after);
  return { ok: out.receiptStatus !== 'refused', status: out.receiptStatus ?? 'ok', result: out.result, code: out.code };
}

export async function runQwenThreeModelHttpSession({
  arena, scriptedListener, scriptedPlanner, scriptedMolmoGrounder, tracker = arena.tracker,
}) {
  const steps = [], planners = [], grounders = [], listeners = [];
  ensure(tracker.claimAuthority('http_loop'), 'Another planner owns this tab');
  arena.tracker = tracker;
  let stopped = false;
  try {
    let previous = await arena.capture(tracker);
    await tracker.probeTempo();
    for (let i = 0; i < limit(scriptedPlanner); i++) {
      if (i && tracker.tempo === 'real_time') arena.advance(1000);
      const now = await arena.capture(tracker);
      const listener = { type: 'fast_asr', sound: ['audio-' + i] };
      const planner = { imgs: [now.screenshotUrl, ...now.extraImages], sound: [], state: now.gameState,
        previous: steps.at(-1)?.receipt, stream: false };
      listeners.push(listener);
      planners.push(planner);
      const [voice, proposal] = await Promise.all([at(scriptedListener, i, listener), at(scriptedPlanner, i, planner)]);
      ensure(planner.imgs.length === 2 && planner.imgs[0] === now.screenshotUrl &&
        planner.imgs[1] === previous.screenshotUrl && planner.sound.length === 0, 'Planner needs silent NOW, BEFORE');
      if (String(voice?.text ?? voice).trim().toLowerCase() === 'stop') {
        stopped = true;
        await tracker.stop(arena.releaseHeldInputs);
        break;
      }
      if (!proposal || proposal.do === 'done') break;
      const grounder = { imgs: [now.screenshotUrl], text: 'visualMotion ' + JSON.stringify(now.gameState.visualMotion),
        plan: proposal, stream: false };
      grounders.push(grounder);
      const target = await at(scriptedMolmoGrounder, i, grounder);
      ensure(grounder.imgs.length === 1 && grounder.imgs[0] === now.screenshotUrl &&
        grounder.text.includes('visualMotion'), 'Grounder needs only NOW and visualMotion');
      const step = normalizePointStep(proposal);
      if (target != null) {
        const point = mapPointToSurface(target.point ?? target, norm);
        if (point.ok) Object.assign(step, { point: [point.x, point.y], x: point.x, y: point.y });
        else throw new RangeError(point.reason);
      }
      const before = await arena.sampleSurface();
      arena.actionDelta = false;
      arena.lastRaw = null;
      const receipt = await httpAction(arena, tracker, step, before);
      const result = await finishStep(arena, tracker, receipt, before);
      steps.push({ ...result, step });
      if (result.lease.halt) break;
      previous = now;
    }
  } finally {
    tracker.releaseAuthority('http_loop');
    await arena.releaseHeldInputs();
  }
  return { steps, planners, grounders, listeners, stopped, tempo: tracker.tempo };
}

export async function runRemoteMobaSurfaceSession({ scriptedPlans, tracker, surfaceAdapter } = {}) {
  const events = [], bursts = [];
  const surface = surfaceAdapter ?? createRemoteSurfaceAdapter({
    kind: 'vm_remote', os: 'linux', width: 1920, height: 1080, sendEvent: (e) => events.push(e), sleepFn() {},
  });
  const loop = tracker ?? createGameplayTracker({ fixes: { gamePlay: true }, executeStep: (step) => surface.dispatch(step) });
  try {
    for (const [i, plan] of scriptedPlans.entries()) {
      const obs = await surface.observe({ obsId: 'vm-' + i });
      const items = Array.isArray(plan) ? plan : (plan.steps ?? [plan]);
      const steps = items.map((step) => ({ ...normalizePointStep(step),
        frameObsId: step.frameObsId ?? step.targetSpec?.frameObsId ?? obs.obsId }));
      const burst = await loop.runBurst(steps, { singleUseObservation: surface.capabilities.singleUseObservation,
        releaseHeldInputs: surface.releaseAll });
      bursts.push({ obsId: obs.obsId, ...burst });
    }
  } finally {
    await surface.releaseAll();
  }
  return { bursts, events, surface };
}
