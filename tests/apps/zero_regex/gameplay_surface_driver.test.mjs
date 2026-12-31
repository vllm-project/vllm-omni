// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import {
  VIEW_SPACE, createViewportTransform, mapPointToSurface, validateHostGameKey,
  normalizePointStep, createRemoteSurfaceAdapter,
} from '../../../apps/vlive/web/lib/surface_driver.mjs';
import { moveSignatureOf } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';

const wide = { surfaceWidth: 1920, surfaceHeight: 1080 };
const transform = createViewportTransform({ ...wide, frameObsId: 'a' });
const center = [320, 240];
const click = { do: 'click', point: center };
const key = (key, holdMs = 0) => ({ do: 'key', key, holdMs });
const refused = (reason) => ({ ok: false, status: 'refused', reason });

function device(options = {}) {
  const events = [], sleeps = [];
  const surface = createRemoteSurfaceAdapter({
    kind: 'vm_remote', os: 'linux', width: 1920, height: 1080,
    sendEvent: (event) => events.push(event), sleepFn: (ms) => sleeps.push(ms), ...options,
  });
  return { surface, events, sleeps };
}

test('the 4:3 view contains a centered 16:9 surface and rejects both bars', () => {
  assert.deepEqual(VIEW_SPACE, { width: 640, height: 480 });
  assert.ok(Object.isFrozen(VIEW_SPACE) && Object.isFrozen(transform));
  assert.deepEqual(transform, { ...wide, frameObsId: 'a', viewWidth: 640, viewHeight: 480,
    scaleX: 3, scaleY: 3, viewOffsetX: 0, viewOffsetY: 60 });
  const target = mapPointToSurface(center, transform);
  assert.deepEqual(target, { ok: true, x: 960, y: 540, exactX: 960, exactY: 540 });
  assert.ok(Object.isFrozen(target));
  for (const point of [[0, 59.99], [10, 420.01], [-1, 60], [641, 300]]) {
    assert.deepEqual(mapPointToSurface(point, transform), { ok: false, reason: 'mapped_point_in_letterbox' });
  }
  assert.deepEqual(mapPointToSurface([0, 60], transform), { ok: true, x: 0, y: 0, exactX: 0, exactY: 0 });
  assert.deepEqual(mapPointToSurface([640, 420], transform),
    { ok: true, x: 1919, y: 1079, exactX: 1920, exactY: 1080 });
  assert.equal(mapPointToSurface([640.0000005, 100], transform).reason, 'mapped_point_out_of_bounds');
});

test('portrait views reject left and right gutters, stretch maps normalized endpoints', () => {
  const portrait = createViewportTransform({ surfaceWidth: 300, surfaceHeight: 600 });
  assert.equal(portrait.viewOffsetX, 200);
  assert.equal(mapPointToSurface([199, 240], portrait).ok, false);
  assert.equal(mapPointToSurface([441, 240], portrait).ok, false);
  const normalized = createViewportTransform({ ...wide, viewWidth: 1000, viewHeight: 1000, fit: 'stretch', frameObsId: 42 });
  assert.equal(normalized.frameObsId, '42');
  assert.deepEqual(mapPointToSurface([250, 750], normalized),
    { ok: true, x: 480, y: 810, exactX: 480, exactY: 810 });
  assert.equal(mapPointToSurface([1000, 1000], normalized).y, 1079);
});

test('reject non-finite dimensions, missing transforms and invalid point representations', () => {
  for (const field of ['surfaceWidth', 'surfaceHeight', 'viewWidth', 'viewHeight']) {
    for (const bad of [0, -1, NaN, Infinity, '12', null]) {
      assert.throws(() => createViewportTransform({ ...wide, [field]: bad }), RangeError);
    }
  }
  assert.throws(() => createViewportTransform({ ...wide, fit: 'cover' }), RangeError);
  assert.throws(() => createRemoteSurfaceAdapter(), TypeError);
  for (const p of [undefined, [], [0], ['1', 2], [NaN, 30], [0, Infinity], { x: 1, y: 2 }]) {
    assert.equal(mapPointToSurface(p, transform).reason, 'non_finite_target');
  }
  for (const missing of [null, 3, {}, { ...transform, scaleX: 0 }]) {
    assert.equal(mapPointToSurface(center, missing).reason, 'missing_transform');
  }
});

test('an explicit age grace is inclusive, identity-bound and rejects future timestamps', () => {
  const opts = { activeObsId: 'b', now: 2000, obsTimestamp: 1900, allowAgeMs: 100 };
  assert.equal(mapPointToSurface(center, transform, { activeObsId: 'a' }).ok, true);
  assert.equal(mapPointToSurface(center, transform, opts).ok, true);
  for (const bad of [{ obsTimestamp: 2001 }, { obsTimestamp: 1899 }, { obsTimestamp: 0 }, { allowAgeMs: 0 }]) {
    assert.equal(mapPointToSurface(center, transform, { ...opts, ...bad }).reason, 'stale_or_missing_frame_obs_id');
  }
  assert.equal(mapPointToSurface(center, { ...transform, frameObsId: '' }, opts).ok, false);
});

test('host authority protects fullscreen, editable and sensitive focus without broadening the key table', () => {
  const check = (k, options) => validateHostGameKey(key(k), { gameSurfaceActive: true, ...options });
  for (const k of ['F11', 'Shift+F11', 'F12', 'Control+w']) assert.equal(check(k).refuse, 'disallowed_shortcut_chord');
  assert.equal(check('f11', { allowFullscreenKey: true }).ok, true);
  assert.equal(check('f11', { allowFullscreenKey: 'true' }).ok, false);
  assert.equal(check('f12', { allowFullscreenKey: true }).ok, false);
  assert.equal(check('Shift+q').spec.key, 'Q');
  assert.equal(check('Shift+q').ok, true);
  const printables = [...'abcdefghijklmnopqrstuvwxyz0123456789', 'Space'];
  for (const k of printables.flatMap((letter) => [letter, 'Shift+' + letter])) {
    for (const focusedCtrl of [{ kind: 'text field' }, { kind: 'cell' }, { isEditable: true }]) {
      assert.equal(check(k, { focusedCtrl }).refuse, 'editable_focus_requires_type', k);
    }
    assert.equal(check(k, { focusedCtrl: { kind: 'password field' } }).refuse, 'sensitive_control', k);
  }
  assert.equal(check('7', { isSensitive: true }).refuse, 'sensitive_control');
  assert.equal(check('Escape', { isSensitive: true }).ok, true);
  assert.equal(check('Ctrl+a', { focusedCtrl: { kind: 'text field' } }).ok, true);
  assert.equal(validateHostGameKey(key('q')).refuse, 'unsupported_key');
});

test('point normalization copies coordinates without mutating the caller or rounding before mapping', () => {
  const step = Object.freeze({ do: 'click', point: [180, 220] });
  const normalized = normalizePointStep(step);
  assert.notEqual(normalized, step);
  assert.equal(normalized.point, step.point);
  assert.equal(moveSignatureOf(normalized), 'click:left:180,220');
  assert.equal(moveSignatureOf(normalizePointStep({ ...step, point: [230, 240] })), 'click:left:230,240');
  assert.deepEqual(normalizePointStep({ ...step, x: 2 }), normalized);
  assert.equal(normalizePointStep({ ...step, x: 2, y: 3 }).x, 2);
  assert.equal(normalizePointStep({ point: [1, NaN] }).x, undefined);
  assert.equal(normalizePointStep({ point: [12.4, 57.9] }).y, 57.9);
});

test('capabilities stay frozen and observations use crop, raw IDs and generated IDs consistently', async () => {
  let reads = 0;
  const rgba = { width: 2, height: 1, data: [255, 0, 0, 255, 0, 255, 0, 255] };
  const { surface } = device({ id: 'test', nowFn: () => 90, readFrame: () => ({ rgba, obsId: 'read-' + ++reads }) });
  const caps = surface.capabilities;
  assert.deepEqual(caps, { id: 'test', kind: 'vm_remote', os: 'linux', width: 1920, height: 1080,
    singleUseObservation: true, hasAccessibilityTree: false, hasStructuredForms: false,
    supportedOps: ['click', 'hover', 'drag', 'key', 'scroll', 'wait', 'done'] });
  assert.ok(Object.isFrozen(caps) && Object.isFrozen(caps.supportedOps));
  const first = await surface.observe({ cropRect: { x: 1, y: 0, w: 1, h: 1 } });
  assert.equal(first.obsId, 'read-1');
  assert.deepEqual(first.luma16x16, Array(256).fill(149));
  assert.ok(first.uniformReadback);
  const second = await surface.observe({ rgba });
  assert.equal(second.obsId, 'obs_90');
  assert.equal(second.transform.frameObsId, second.obsId);
  assert.equal(second.uniformReadback, false);
  assert.notEqual((await surface.observe({ rgba })).obsId, second.obsId);
  assert.equal(reads, 1);
});

test('a right-click spends only a valid observation, and aimed q holds repeat before release', async () => {
  const { surface, events, sleeps } = device();
  assert.deepEqual(await surface.dispatch(click), refused('missing_transform'));
  await surface.observe({ obsId: 'a' });
  assert.deepEqual(await surface.dispatch({ ...click, point: [400, 450] }), refused('mapped_point_in_letterbox'));
  assert.deepEqual(await surface.dispatch({ ...click, targetSpec: { frameObsId: 'old' } }), refused('stale_or_missing_frame_obs_id'));
  assert.deepEqual(await surface.dispatch({ ...key('F11'), point: center }), refused('disallowed_shortcut_chord'));
  assert.equal(events.length, 0);
  const right = await surface.dispatch({ do: 'click', point: [400, 60 + 650 / 3], button: 'right', frameObsId: 'a' });
  assert.equal(right.consumedFrame, true);
  assert.deepEqual(events.map((e) => [e.type, e.x, e.y, e.button]), [
    ['mouse_move', 1200, 650, undefined], ['mouse_down', 1200, 650, 'right'], ['mouse_up', 1200, 650, 'right'],
  ]);
  assert.deepEqual(await surface.dispatch(click), refused('consumed_single_use_frame'));
  assert.equal(events.length, 3);
  await surface.observe({ obsId: 'b' });
  events.length = 0;
  const out = await surface.dispatch({ ...key('q', 110), point: [400, 240] });
  assert.deepEqual(out.mappedPoint, { ok: true, x: 1200, y: 540, exactX: 1200, exactY: 540 });
  assert.deepEqual(events.map((e) => e.type), ['mouse_move', 'key_down', 'key_down', 'key_down', 'key_up']);
  assert.deepEqual(events.filter((e) => e.repeat).map((e) => e.code), ['KeyQ', 'KeyQ']);
  assert.deepEqual(sleeps, [50, 50, 10]);
  assert.equal(surface.activeHeldCount, 0);
});

test('reusable views accept only a known old transform within its own deadline', async () => {
  let now = 1000;
  const { surface, events } = device({ kind: 'desktop', nowFn: () => now });
  assert.equal(surface.capabilities.singleUseObservation, false);
  await surface.observe({ obsId: 'old', viewWidth: 1000, viewHeight: 1000, fit: 'stretch' });
  now = 1150;
  await surface.observe({ obsId: 'new' });
  const stale = { ...click, point: [500, 500], frameObsId: 'old' };
  const grace = { allowRealtimeAgeMs: 150 };
  assert.deepEqual(await surface.dispatch(stale), refused('stale_or_missing_frame_obs_id'));
  assert.deepEqual(await surface.dispatch({ ...stale, frameObsId: 'unseen' }, grace), refused('stale_or_missing_frame_obs_id'));
  const result = await surface.dispatch(stale, grace);
  assert.equal(result.mappedPoint.x, 960);
  assert.equal(result.mappedPoint.y, 540);
  assert.equal(result.consumedFrame, false);
  now++;
  assert.deepEqual(await surface.dispatch(stale, grace), refused('stale_or_missing_frame_obs_id'));
  assert.equal(events.length, 3);
  const vm = device({ nowFn: () => now }).surface;
  await vm.observe({ obsId: 'old' });
  await vm.observe({ obsId: 'new' });
  assert.deepEqual(await vm.dispatch(stale, grace), refused('stale_or_missing_frame_obs_id'));
});

test('a delayed read cannot replace the current observation', async () => {
  const read = Promise.withResolvers();
  const { surface } = device({ readFrame: () => read.promise });
  const old = surface.observe();
  await surface.observe({ obsId: 'new', rgba: Array(256).fill(10) });
  read.resolve({ obsId: 'previous' });
  await old;
  assert.deepEqual(await surface.dispatch({ ...click, frameObsId: 'previous' }), refused('stale_or_missing_frame_obs_id'));
  assert.equal((await surface.dispatch({ ...click, frameObsId: 'new' })).ok, true);
});

test('the first event reserves the frame and finishing an old hold cannot spend a new frame', async () => {
  const started = Promise.withResolvers(), finish = Promise.withResolvers();
  const { surface, events } = device({ sleepFn() { started.resolve(); return finish.promise; } });
  await surface.observe({ obsId: 'first' });
  const work = surface.dispatch(key('a', 20));
  assert.deepEqual(await surface.dispatch(click), refused('consumed_single_use_frame'));
  await started.promise;
  assert.equal(surface.activeHeldCount, 1);
  await surface.observe({ obsId: 'next' });
  finish.resolve();
  assert.equal((await work).ok, true);
  assert.equal((await surface.dispatch(click)).ok, true);
  assert.deepEqual(events.map((e) => e.type), ['key_down', 'key_up', 'mouse_move', 'mouse_down', 'mouse_up']);
});

test('drag validates both endpoints first, then interpolates six times and leaves the wheel at the cursor', async () => {
  const { surface, events } = device({ kind: 'canvas' });
  await surface.observe();
  const drag = { do: 'drag', from: [0, 60], to: [200, 160] };
  for (const step of [{ ...drag, from: [0, 0] }, { ...drag, to: [0, 479] }, { ...drag, to: null }]) {
    assert.equal((await surface.dispatch(step)).ok, false);
  }
  assert.equal(events.length, 0);
  const out = await surface.dispatch(drag);
  assert.equal(out.mappedPoint.y, 300);
  assert.equal(events[1].button, 'left');
  assert.equal(events[1].type, 'mouse_down');
  assert.deepEqual(events.slice(2, 8).map((e) => [e.type, e.x, e.y]),
    Array.from({ length: 6 }, (_, i) => ['mouse_move', (i + 1) * 100, (i + 1) * 50]));
  assert.equal(events[8].type, 'mouse_up');
  await surface.dispatch({ do: 'scroll', dy: -23 });
  assert.deepEqual(events.at(-1), { type: 'wheel', x: 600, y: 300, dy: -23 });
  await surface.dispatch({ do: 'hover', x: 3, y: 70 });
  await surface.dispatch({ do: 'scroll', dy: '5' });
  assert.deepEqual(events.at(-1), { type: 'wheel', x: 9, y: 30, dy: 5 });
});

test('an aborted or unsafe target emits no aim and a wait does not spend a VM frame', async () => {
  const { surface, events, sleeps } = device();
  await surface.observe();
  const cast = { ...key('Shift+a'), point: center };
  assert.deepEqual(await surface.dispatch(cast, { signal: AbortSignal.abort() }), refused('aborted'));
  assert.deepEqual(await surface.dispatch(cast, { isSensitive: true }), refused('sensitive_control'));
  assert.deepEqual(await surface.dispatch(cast, { focusedCtrl: { kind: 'cell' } }), refused('editable_focus_requires_type'));
  assert.deepEqual(await surface.dispatch({ ...cast, point: [NaN, 5] }), refused('non_finite_target'));
  assert.deepEqual(await surface.dispatch({ do: 'type', text: '1' }), refused('unsupported_operation'));
  assert.equal((await surface.dispatch({ do: 'wait', ms: 105 })).consumedFrame, false);
  assert.deepEqual(sleeps, [50, 50, 5]);
  assert.equal((await surface.dispatch({ do: 'done' })).consumedFrame, false);
  assert.equal(events.length, 0);
  assert.equal((await surface.dispatch(key('Enter', 1))).ok, true);
  assert.equal(sleeps.at(-1), 20);
});

test('holds clamp to two seconds and abort in a slice without another repeat', async () => {
  const long = device();
  await long.surface.observe();
  await long.surface.dispatch(key('q', 5000));
  assert.equal(long.sleeps.reduce((a, b) => a + b, 0), 2000);
  assert.equal(long.events.filter((e) => e.repeat).length, 39);
  for (const action of [key('q', 170), { ...click, holdMs: 120, button: 'middle' }]) {
    const abort = new AbortController();
    const { surface, events } = device({ sleepFn() { assert.equal(surface.activeHeldCount, 1); abort.abort(); } });
    await surface.observe();
    assert.deepEqual(await surface.dispatch(action, { signal: abort.signal }), refused('aborted'));
    assert.equal(events.some((e) => e.repeat), false);
    assert.equal(events.at(-1).type, action.do === 'key' ? 'key_up' : 'mouse_up');
    assert.equal(surface.activeHeldCount, 0);
    assert.deepEqual(await surface.dispatch(click), refused('consumed_single_use_frame'));
  }
});

test('transport exceptions still unwind holds and never reopen an uncertain VM frame', async () => {
  for (const broken of ['key_down', 'key_up', 'mouse_down', 'mouse_up', 'drag']) {
    const seen = [];
    const { surface } = device({ sendEvent(event) {
      seen.push(event.type);
      if (event.type === broken || (broken === 'drag' && seen.length === 4)) throw Error('detached');
    } });
    await surface.observe();
    const action = broken === 'drag' ? { do: 'drag', from: center, to: [200, 150] }
      : broken.startsWith('key') ? key('a') : click;
    await assert.rejects(surface.dispatch(action));
    assert.ok(seen.at(-1).endsWith('_up'));
    assert.equal(surface.activeHeldCount, 0);
    await surface.releaseAll();
    assert.deepEqual(await surface.dispatch(click), refused('consumed_single_use_frame'));
  }
});

test('emergency release clears keys and buttons before I/O and attempts every release exactly once', async () => {
  let pending = 0;
  const paused = Promise.withResolvers(), resume = Promise.withResolvers(), seen = [];
  const { surface } = device({
    kind: 'desktop',
    sleepFn() { if (++pending === 2) paused.resolve(); return resume.promise; },
    sendEvent(e) {
      seen.push(e.type);
      if (e.type === 'key_up') throw Error('detached');
    },
  });
  await surface.observe();
  const work = [surface.dispatch(key('a', 140)), surface.dispatch({ ...click, holdMs: 140 })];
  await paused.promise;
  assert.equal(surface.activeHeldCount, 2);
  await surface.releaseAll();
  assert.equal(surface.activeHeldCount, 0);
  await surface.releaseAll();
  resume.resolve();
  assert.deepEqual(await Promise.all(work), [refused('aborted'), refused('aborted')]);
  assert.deepEqual(seen.slice(-2), ['key_up', 'mouse_up']);
  assert.equal(seen.length, 5);
});

test('generated frame identities survive cache eviction, same-tick reads and a clock rollback', async () => {
  let now = 300;
  const { surface, events } = device({ kind: 'desktop', nowFn: () => now });
  const frames = [];
  for (let i = 0; i < 35; i++) frames.push(await surface.observe());
  now = 250;
  frames.push(await surface.observe());
  now = 300;
  frames.push(await surface.observe());
  assert.ok(frames.every((f) => f.transform.frameObsId === f.obsId));
  assert.equal(new Set(frames.map((f) => f.obsId)).size, frames.length);
  const dispatch = (idx) => surface.dispatch({ ...key('q'), frameObsId: frames.at(idx).obsId }, { allowRealtimeAgeMs: 55 });
  assert.deepEqual(await dispatch(0), refused('stale_or_missing_frame_obs_id'));
  assert.deepEqual(await dispatch(-17), refused('stale_or_missing_frame_obs_id'));
  assert.equal(events.length, 0);
  assert.equal((await dispatch(-16)).ok, true);
  now += 56;
  assert.deepEqual(await dispatch(-2), refused('stale_or_missing_frame_obs_id'));
  assert.equal((await dispatch(-1)).ok, true);
  assert.equal(events.length, 4);
});

test('overlapping pointer operations keep their own targets and the wheel uses the latest cursor', async () => {
  const pause = Promise.withResolvers(), moved = Promise.withResolvers(), sent = [];
  const { surface } = device({ kind: 'desktop', sendEvent(event) {
    sent.push(event);
    if (sent.length === 1) { moved.resolve(); return pause.promise; }
  } });
  await surface.observe({ obsId: 'shared' });
  const action = surface.dispatch({ ...click, button: 'right' });
  await moved.promise;
  await surface.dispatch({ do: 'hover', point: [10, 100] });
  pause.resolve();
  await action;
  await surface.dispatch({ do: 'scroll', dy: 20 });
  assert.deepEqual(sent.map((e) => [e.type, e.x, e.y]), [
    ['mouse_move', 960, 540], ['mouse_move', 30, 120],
    ['mouse_down', 960, 540], ['mouse_up', 960, 540], ['wheel', 30, 120],
  ]);
  assert.equal(surface.activeHeldCount, 0);
});

test('cancellation between aiming and pressing sends no down, and mid-drag releases at the last point', async () => {
  for (const op of ['click', 'key', 'drag']) {
    const stop = new AbortController(), sent = [];
    const { surface } = device({ sendEvent(event) {
      sent.push(event);
      if (sent.length === (op === 'drag' ? 4 : 1)) stop.abort();
    } });
    await surface.observe();
    const action = { do: op, key: 'q', point: center, from: [0, 60], to: [200, 160] };
    assert.deepEqual(await surface.dispatch(action, { signal: stop.signal }), refused('aborted'));
    assert.equal(surface.activeHeldCount, 0);
    assert.equal(sent.length, op === 'drag' ? 5 : 1);
    if (op === 'drag') assert.deepEqual(sent.at(-1), { type: 'mouse_up', x: 200, y: 100, button: 'left' });
    assert.deepEqual(await surface.dispatch(click), refused('consumed_single_use_frame'));
  }
});

test('plain keys and wheel events cannot reuse a stale VM identity, even inside a grace window', async () => {
  const { surface, events } = device({ nowFn: () => 300 });
  assert.deepEqual(await surface.dispatch(key('q')), refused('missing_transform'));
  await surface.observe({ obsId: 'past' });
  await surface.observe({ obsId: 'live' });
  for (const action of [key('q'), { do: 'scroll', dy: -42 }]) {
    assert.deepEqual(await surface.dispatch({ ...action, targetSpec: { frameObsId: 'past' } },
      { allowRealtimeAgeMs: 2000 }), refused('stale_or_missing_frame_obs_id'));
  }
  assert.equal(events.length, 0);
  assert.equal((await surface.dispatch({ do: 'scroll', dy: 8 })).consumedFrame, true);
  assert.deepEqual(events, [{ type: 'wheel', x: 0, y: 0, dy: 8 }]);
});
