// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  LUMA_SIDE, LUMA_CELLS, lumaDigest, isUniformLuma, extractLuma16x16, diffCanvasLuma, computeLumaMotion,
} from '../../../apps/vlive/web/lib/luma.mjs';
import {
  BASE_KEYS, GAME_KEY_META, normalizeGameKeySpec, classifyKeyAuthority,
} from '../../../apps/vlive/web/lib/game_keys.mjs';
import {
  MOUSE_BUTTON_MASK, clampHoldMs, createCaptureThrottle, buildGameCdpPlan, createCdpInputTracker,
} from '../../../apps/vlive/web/tasks/job/game_input_cdp.mjs';

const solid = (value = 0) => Array(256).fill(value);
const game = { gameSurfaceActive: true };
const normalize = (raw) => normalizeGameKeySpec(raw, game);
const plan = (step) => buildGameCdpPlan(step, undefined, game);
const transport = (events) => ({ send(method, params) { events.push({ method, ...params }); } });

test('luma hash has stable unsigned test vectors and ignores the two least significant bits', () => {
  assert.deepEqual([LUMA_SIDE, LUMA_CELLS], [16, 256]);
  assert.equal(lumaDigest(solid()), '1rzpww5');
  assert.equal(lumaDigest(solid(3)), '1rzpww5');
  assert.equal(lumaDigest(solid(255)), '1bxend1');
  assert.equal(lumaDigest(Array.from({ length: 256 }, (_, i) => i)), 'fmaog5');
  for (const bad of [null, [], new Uint8Array(256), Array(257)]) {
    assert.equal(lumaDigest(bad), '');
    assert.equal(isUniformLuma(bad), true);
  }
  assert.equal(isUniformLuma(solid()), true);
  assert.equal(isUniformLuma(solid(5).with(8, 7)), true);
  assert.equal(isUniformLuma(solid(5).with(8, 7), 1), false);
});

test('extraction returns a clamped copy and fails closed on bad images', async () => {
  const values = new Float32Array(256);
  values.set([-5, 0.8, 2.5, 256, NaN, Infinity]);
  const extracted = await extractLuma16x16(values);
  assert.deepEqual(extracted.slice(0, 6), [0, 1, 3, 255, 0, 255]);
  assert.ok(Array.isArray(extracted));
  assert.notEqual(await extractLuma16x16(extracted), extracted);
  for (const source of [null, '', 'data:image/png;base64,invalid', [1], new Uint8Array(255),
    { width: 5, height: 2, data: [1] }, { width: 1, height: 1, data: 'oops' }]) {
    assert.equal(await extractLuma16x16(source), null);
  }
});

test('BT.601 sampling floors cell centers and intersects a crop with the source', async () => {
  const data = new Uint8ClampedArray(32 * 32 * 4);
  for (let y = 0; y < 32; y++) {
    for (let x = 0; x < 32; x++) {
      const channel = x < 16 ? (y < 16 ? 0 : 1) : 2;
      data[4 * (y * 32 + x) + channel] = 255;
    }
  }
  const src = { width: 32, height: 32, data };
  const full = await extractLuma16x16(src);
  assert.equal(full.length, 256);
  assert.deepEqual([full[0], full[7], full[8], full[128], full[255]], [76, 76, 28, 149, 28]);
  assert.deepEqual(await extractLuma16x16(src, { x: -8, y: 16, w: 24, h: 80 }), solid(149));
  assert.deepEqual(await extractLuma16x16(src, { x: 16, y: 1, w: 1, h: 1 }), solid(28));
  for (const rect of [{ h: 0 }, { w: -1 }, { x: 32 }, { y: -2, h: 2 }, { x: NaN }]) {
    assert.equal(await extractLuma16x16(src, rect), null);
  }
  data.fill(0);
  data.set([255, 255, 255], 4 * 33);
  assert.deepEqual(await extractLuma16x16(src), solid().with(0, 255));
});

test('data URLs reuse a canvas, draw the requested crop and return null on error', async (t) => {
  const draws = [];
  let created = 0;
  const context = {
    drawImage(image, ...args) { draws.push(args); },
    getImageData(width0, height0, width, height) {
      return { width, height, data: new Uint8Array(width * height * 4).fill(90) };
    },
  };
  const original = [globalThis.Image, globalThis.document];
  t.after(() => {
    [globalThis.Image, globalThis.document] = original;
    if (original[0] === undefined) delete globalThis.Image;
    if (original[1] === undefined) delete globalThis.document;
  });
  globalThis.Image = class {
    width = 48;
    height = 32;
    set src(url) { url.endsWith('fail') ? this.onerror() : this.onload(); }
  };
  globalThis.document = { createElement(tag) {
    assert.equal(tag, 'canvas');
    created++;
    return { getContext(kind, opts) {
      assert.equal(kind, '2d');
      assert.equal(opts.willReadFrequently, true);
      return context;
    } };
  } };
  assert.deepEqual(await extractLuma16x16('data:image/png,a', { x: 2, y: 1, w: 40, h: 60 }), solid(90));
  assert.deepEqual(await extractLuma16x16('data:image/png,b'), solid(90));
  assert.deepEqual(draws, [[2, 1, 40, 31, 0, 0, 16, 16], [0, 0, 48, 32, 0, 0, 16, 16]]);
  assert.equal(created, 1);
  assert.equal(await extractLuma16x16('data:image/png,fail'), null);
  context.getImageData = () => { throw Error('unreadable'); };
  assert.equal(await extractLuma16x16('data:image/png,c'), null);
});

test('change thresholds include the exact boundary and preserve the receipt text', () => {
  const before = solid(), after = before.with(255, 16);
  const unchanged = { mutated: false, changedCells: 0, maxDelta: 0, digest: '', prose: 'nothing changed' };
  assert.deepEqual(diffCanvasLuma(null, after), unchanged);
  assert.deepEqual(diffCanvasLuma(before, before.with(1, 15)), { ...unchanged, changedCells: 1, maxDelta: 15 });
  assert.deepEqual(diffCanvasLuma(before, after), {
    mutated: true, changedCells: 1, maxDelta: 16, digest: '1qvri49',
    prose: 'the page changed while waiting: visual frame updated #1qvri49',
  });
  const pair = before.with(1, 6).with(2, 6);
  assert.equal(diffCanvasLuma(before, pair).mutated, true);
  assert.equal(diffCanvasLuma(before, pair, { minChangedCells: 3 }).mutated, false);
  assert.equal(diffCanvasLuma(before, pair, { minCellDelta: 7 }).changedCells, 0);
});

test('motion uses weighted gain minus loss and distinct region boundaries', () => {
  const before = solid().with(0, 40).with(2, 20);
  const after = solid().with(3 * 16 + 4, 20);
  assert.deepEqual(computeLumaMotion(before, after), {
    mutated: true, changedCells: 3, centroid: [1.5, 0.8], delta: [3.3, 3], activeRegion: 'top_left',
  });
  assert.deepEqual(computeLumaMotion(after, before).delta, [-3.3, -3]);
  assert.deepEqual(computeLumaMotion(solid(), solid().with(10, 6)), {
    mutated: false, changedCells: 1, centroid: null, delta: [0, 0], activeRegion: 'none',
  });
  for (const [index, region] of [[0, 'top_left'], [15, 'top_right'], [240, 'bottom_left'],
    [255, 'bottom_right'], [85, 'center'], [170, 'center']]) {
    const motion = computeLumaMotion(solid(), solid().with(index, 16));
    assert.equal(motion.activeRegion, region);
    assert.deepEqual(motion.delta, [0, 0]);
  }
  assert.equal(computeLumaMotion(solid(), solid(30)).activeRegion, 'wide');
  assert.equal(computeLumaMotion(solid(), solid().fill(40, 0, 40)).activeRegion, 'top_left');
  assert.equal(computeLumaMotion(solid(), solid().fill(40, 0, 41)).activeRegion, 'wide');
});

test('metadata, modifiers and normalized specs are immutable and obey the surface boundary', () => {
  assert.ok(Object.isFrozen(BASE_KEYS) && Object.isFrozen(GAME_KEY_META));
  assert.equal(Object.keys(GAME_KEY_META).length, 60);
  for (const [alias, meta] of Object.entries(GAME_KEY_META)) {
    const spec = normalize(alias);
    assert.equal(spec.ok, true, alias);
    assert.ok(Object.isFrozen(meta) && Object.isFrozen(spec) && Object.isFrozen(spec.modifiers));
    assert.equal(spec.key, meta.key);
    assert.equal(normalizeGameKeySpec(alias).ok, meta.isBaseKey);
  }
  assert.equal(normalize('NumpadEnter').code, 'NumpadEnter');
  assert.equal(normalize('Return').key, 'Enter');
  assert.equal(normalize('Esc').vk, 27);
  assert.equal(normalize(' ').code, 'Space');
  assert.equal(normalize(0).code, 'Digit0');
  assert.equal(normalize('f11').vk, 122);
  assert.equal(normalizeGameKeySpec('q', { gameSurfaceActive: 'yes' }).ok, false);
  for (const k of [null, undefined, '', '  ', '\n']) assert.equal(normalize(k).reason, 'missing_key');
  for (const k of ['unknown', 'constructor', '__proto__', 'F13', 'K']) assert.equal(normalize(k).reason, 'unsupported_key');
});

test('chord exceptions are narrow, case-insensitive and resistant to malformed prefixes', () => {
  assert.deepEqual(normalize(' Shift + q '), {
    ok: true, key: 'Q', code: 'KeyQ', vk: 81, modifiers: ['Shift'], cdpModifiers: 8,
    printable: true, isBaseKey: false, reason: '',
  });
  for (const [alias, mask] of [['ctrl', 2], ['control', 2], ['cmd', 4], ['command', 4], ['Meta', 4], ['ControlOrMeta', 2]]) {
    const spec = normalizeGameKeySpec(alias + '+a');
    assert.equal(spec.ok, true);
    assert.equal(spec.cdpModifiers, mask);
  }
  for (const key of ['Control+z', 'ctrl+y', 'Shift+ArrowUp']) {
    assert.equal(normalizeGameKeySpec(key).reason, 'disallowed_shortcut_chord');
    assert.equal(normalize(key).ok, true);
  }
  for (const key of ['Control+w', 'Control+f', 'ctrl+r', 'Control+t', 'Ctrl+Tab', 'Alt+d', 'Alt+F4',
    'Option+ArrowLeft', 'F5', 'F12', 'Shift+F5', 'Meta+z', 'ControlOrMeta+y', 'Control+Shift+a',
    'Shift+Shift+x', 'unsafe+q', 'a+b', 'ctrl++a']) {
    assert.equal(normalize(key).reason, 'disallowed_shortcut_chord', key);
  }
});

test('sensitivity precedes editability and activation, even on game surfaces', () => {
  const check = (key, focusedCtrl, extra = {}) => classifyKeyAuthority({ ...game, step: { key }, focusedCtrl, ...extra });
  for (const ctrl of [{ kind: 'password field' }, { redacted: true }, { isPersonal: true }, { personal: true }]) {
    assert.equal(check('4', ctrl).refuse, 'sensitive_control');
    assert.equal(check('Enter', ctrl).isActivation, false);
    assert.equal(check('Escape', ctrl).ok, true);
    assert.equal(check('Tab', ctrl).ok, true);
  }
  assert.equal(check('4', null, { isSensitive: true }).ok, false);
  for (const ctrl of [{ kind: 'text field' }, { kind: 'cell' }, { isEditable: true }]) {
    assert.equal(check('4', ctrl).refuse, 'editable_focus_requires_type');
  }
  assert.equal(check('F5', { redacted: true }).refuse, 'sensitive_control');
  assert.equal(check('Space', { kind: 'button' }).isActivation, true);
  assert.equal(check(' ', { kind: 'link' }).isActivation, true);
  assert.equal(check('Space', null).isActivation, false);
  assert.equal(check('NumpadEnter', null).isActivation, true);
});

test('capture throttle coalesces rapid requests, fresh waits and concurrent work', async () => {
  let t = 0, runs = 0;
  const throttle = createCaptureThrottle(550, () => t);
  const capture = () => ++runs;
  for (t of [0, 10, 50, 100, 220, 350, 549, 600]) {
    assert.equal(await throttle.capture(capture), t < 550 ? 1 : 2);
  }
  assert.deepEqual(throttle.stats, { calls: 2, lastAt: 600, hasCached: true });
  const delays = [];
  const refresh = () => throttle.capture(capture, { waitForFresh: true, sleepFn(ms) { delays.push(ms); t += ms; } });
  assert.deepEqual(await Promise.all([refresh(), refresh(), throttle.capture(capture)]), [3, 3, 3]);
  assert.deepEqual(delays, [550]);
  assert.equal(runs, 3);
  throttle.reset();
  assert.deepEqual(throttle.stats, { calls: 3, lastAt: 0, hasCached: false });
  const pending = Promise.withResolvers();
  const first = throttle.capture(() => pending.promise);
  const second = throttle.capture(capture);
  throttle.reset();
  pending.resolve('frame');
  assert.deepEqual(await Promise.all([first, second]), ['frame', 'frame']);
  assert.equal(throttle.stats.hasCached, false);
  await assert.rejects(throttle.capture(() => { throw Error('capture'); }));
  assert.equal(await throttle.capture(capture), 4);
  assert.equal(throttle.stats.calls, 6);
});

test('a synchronous observer requesting the same frame joins the pending refresh', async () => {
  const throttle = createCaptureThrottle(550, () => 0);
  let nested;
  const first = throttle.capture(() => {
    nested = throttle.capture(() => assert.fail('duplicate read'));
    return 'image';
  });
  assert.deepEqual(await Promise.all([first, nested]), ['image', 'image']);
  assert.equal(throttle.stats.calls, 1);
});

test('CDP plans resolve direct points, control zero, drag targets, refusals and text', () => {
  const find = (id) => [{ x: 6, y: 7 }, { x: 20, y: 30 }][id];
  assert.ok(Object.isFrozen(MOUSE_BUTTON_MASK));
  assert.deepEqual([null, -1, 0.4, 1, 22.6, 9999].map(clampHoldMs), [0, 0, 0, 20, 23, 2000]);
  for (const step of [null, 'click', {}, { do: 'type', text: '' }, { do: 'click', x: NaN },
    { do: 'drag', from: [1], to: [2, 3] }, { do: 'hover', point: [0, Infinity] }]) assert.equal(plan(step), null);
  assert.deepEqual(buildGameCdpPlan({ do: 'hover', on: 0, x: 4 }, find), { kind: 'hover', x: 4, y: 7 });
  assert.deepEqual(buildGameCdpPlan({ do: 'drag', on: 0, toOn: 1 }, find),
    { kind: 'drag', x1: 6, y1: 7, x2: 20, y2: 30, steps: 6, button: 'left' });
  assert.deepEqual(plan({ do: 'click', button: 'other', point: [0, 9], holdMs: 5 }),
    { kind: 'click', x: 0, y: 9, button: 'left', holdMs: 20, clickCount: 1 });
  assert.deepEqual(buildGameCdpPlan({ do: 'key', key: 'a' }), { kind: 'refused', reason: 'unsupported_key' });
  assert.deepEqual(plan({ do: 'key', key: 'Ctrl+w' }), { kind: 'refused', reason: 'disallowed_shortcut_chord' });
  for (const action of ['type', 'dictate']) assert.deepEqual(plan({ do: action, text: '地' }), { kind: 'insertText', text: '地' });
});

test('right-click, drag interpolation, hover and literal insertion dispatch exact methods', async () => {
  const events = [], tracker = createCdpInputTracker(), sink = transport(events);
  await tracker.runPlan(sink, plan({ do: 'click', point: [1, 3], button: 'right', clickCount: 2 }));
  assert.deepEqual(events.map((p) => [p.type, p.button, p.buttons, p.clickCount]), [
    ['mouseMoved', 'none', 0, undefined], ['mousePressed', 'right', 2, 2], ['mouseReleased', 'right', 0, 2],
  ]);
  assert.ok(events.every((p) => p.method === 'Input.dispatchMouseEvent'));
  events.length = 0;
  await tracker.runPlan(sink, plan({ do: 'drag', from: [0, 1], to: [9, 7], steps: 3 }));
  assert.deepEqual(events.map((p) => [p.x, p.y, p.buttons]), [[0, 1, 0], [0, 1, 1], [3, 3, 1], [6, 5, 1], [9, 7, 1], [9, 7, 0]]);
  await tracker.runPlan(sink, plan({ do: 'hover', x: 3, y: 4 }));
  assert.equal(events.at(-1).type, 'mouseMoved');
  await tracker.runPlan(sink, plan({ do: 'type', text: 'café' }));
  assert.deepEqual(events.at(-1), { method: 'Input.insertText', text: 'café' });
  assert.equal(tracker.activeCount, 0);
});

test('aim first, include virtual keys and repeat Escape only while held', async () => {
  const events = [], ticks = [], sleeps = [];
  const tracker = createCdpInputTracker({ sleepFn: (ms) => sleeps.push(ms) });
  const step = { do: 'key', key: 'Escape', holdMs: 220, point: [15, 7] };
  await tracker.runPlan(transport(events), plan(step), { onEscapeTick: (time) => ticks.push(time) });
  assert.deepEqual(events[0], { method: 'Input.dispatchMouseEvent', type: 'mouseMoved', x: 15, y: 7, button: 'none', buttons: 0 });
  assert.deepEqual(events[1], { method: 'Input.dispatchKeyEvent', type: 'keyDown', key: 'Escape',
    code: 'Escape', modifiers: 0, windowsVirtualKeyCode: 27, nativeVirtualKeyCode: 27 });
  assert.deepEqual(sleeps, [50, 50, 50, 50, 20]);
  assert.equal(ticks.length, 5);
  assert.ok(ticks.every(Number.isFinite));
  assert.equal(events.filter((e) => e.autoRepeat).length, 4);
  assert.equal(events.at(-1).type, 'keyUp');
  assert.equal(tracker.activeCount, 0);
});

test('pre-abort and mid-hold abort never leave a key or mouse button down', async () => {
  for (const step of [{ do: 'key', key: 'Shift+q' }, { do: 'click', button: 'middle', x: 5, y: 1 }]) {
    const events = [], abort = new AbortController();
    const tracker = createCdpInputTracker({ sleepFn() { assert.equal(tracker.activeCount, 1); abort.abort(); } });
    const cdp = plan({ ...step, holdMs: 2000 });
    await tracker.runPlan(transport(events), cdp, abort);
    assert.equal(events.at(-1).type, step.do === 'key' ? 'keyUp' : 'mouseReleased');
    assert.equal(events.some((event) => event.autoRepeat), false);
    assert.equal(tracker.activeCount, 0);
    const length = events.length;
    await tracker.runPlan(transport(events), cdp, abort);
    assert.equal(events.length, length);
  }
});

test('an Escape hook can cancel before the first down or during a repeat', async () => {
  for (const cancelAt of [1, 2]) {
    const abort = new AbortController(), events = [];
    let ticks = 0;
    const tracker = createCdpInputTracker({ sleepFn() {} });
    await tracker.runPlan(transport(events), plan({ do: 'key', key: 'Escape', holdMs: 220 }), {
      signal: abort.signal,
      onEscapeTick() { if (++ticks === cancelAt) abort.abort(); },
    });
    assert.deepEqual(events.map((e) => e.type), cancelAt === 1 ? [] : ['keyDown', 'keyUp']);
    assert.equal(tracker.activeCount, 0);
  }
});

test('external cleanup releases both maps once and stops suspended repeats despite a detached send', async () => {
  const ready = Promise.withResolvers(), resume = Promise.withResolvers();
  const events = [], released = [];
  let paused = 0;
  const tracker = createCdpInputTracker({ sleepFn() {
    if (++paused === 2) ready.resolve();
    return resume.promise;
  } });
  const work = [{ do: 'key', key: 'a' }, { do: 'click', point: [1, 1] }].map((step) =>
    tracker.runPlan(transport(events), plan({ ...step, holdMs: 220 })));
  await ready.promise;
  assert.equal(tracker.activeCount, 2);
  await tracker.releaseAll((method, event) => {
    released.push(event.type);
    if (event.type === 'keyUp') throw Error('detached');
  });
  assert.deepEqual(released, ['keyUp', 'mouseReleased']);
  assert.equal(tracker.activeCount, 0);
  resume.resolve();
  await Promise.all(work);
  assert.deepEqual(events.map((p) => p.type), ['keyDown', 'mouseMoved', 'mousePressed']);
});

test('a rejected transport or sleep still attempts release and clears input state', async () => {
  const tracker = createCdpInputTracker({ sleepFn() { throw Error('interrupted'); } });
  const events = [];
  await assert.rejects(tracker.runPlan(transport(events), plan({ do: 'key', key: 'a', holdMs: 50 })));
  assert.equal(events.at(-1).type, 'keyUp');
  const sink = { send(method, p) {
    events.push(p);
    if (p.buttons === 1 && p.type === 'mouseMoved') throw Error('detached');
  } };
  await assert.rejects(tracker.runPlan(sink, plan({ do: 'drag', from: [0, 0], to: [9, 6], steps: 3 })));
  assert.deepEqual(events.at(-1), { type: 'mouseReleased', x: 3, y: 2, button: 'left', buttons: 0 });
  assert.equal(tracker.activeCount, 0);
});
