// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { extractLuma16x16, isUniformLuma } from './luma.mjs';
import { classifyKeyAuthority } from './game_keys.mjs';

export const VIEW_SPACE = Object.freeze({ width: 640, height: 480 });
const positive = (n) => Number.isFinite(n) && n > 0;
const validPoint = (p) => Array.isArray(p) && p.length >= 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]);
const fail = (reason) => ({ ok: false, reason });
const refuse = (reason) => ({ ok: false, status: 'refused', reason });
const stale = 'stale_or_missing_frame_obs_id';

export function createViewportTransform({
  surfaceWidth, surfaceHeight, viewWidth = 640, viewHeight = 480, fit = 'contain', frameObsId = '',
} = {}) {
  if (![surfaceWidth, surfaceHeight, viewWidth, viewHeight].every(positive)) {
    throw new RangeError('Viewport and surface dimensions must be positive and finite');
  }
  if (fit !== 'contain' && fit !== 'stretch') throw new RangeError('Unsupported viewport fit');
  const scale = Math.min(viewWidth / surfaceWidth, viewHeight / surfaceHeight);
  const contain = fit === 'contain';
  return Object.freeze({
    frameObsId: String(frameObsId), surfaceWidth, surfaceHeight, viewWidth, viewHeight,
    scaleX: contain ? 1 / scale : surfaceWidth / viewWidth,
    scaleY: contain ? 1 / scale : surfaceHeight / viewHeight,
    viewOffsetX: contain ? (viewWidth - surfaceWidth * scale) / 2 : 0,
    viewOffsetY: contain ? (viewHeight - surfaceHeight * scale) / 2 : 0,
  });
}

function fresh(id, {
  activeObsId = '', allowAgeMs = 0, obsTimestamp = 0, now = 0,
} = {}) {
  return !activeObsId || id === activeObsId || (id && positive(allowAgeMs) && positive(obsTimestamp) &&
    Number.isFinite(now) && now >= obsTimestamp && now - obsTimestamp <= allowAgeMs);
}

export function mapPointToSurface(point, transform, options = {}) {
  if (!validPoint(point)) return fail('non_finite_target');
  if (!transform || typeof transform !== 'object') return fail('missing_transform');
  const { surfaceWidth: w, surfaceHeight: h, scaleX, scaleY, frameObsId } = transform;
  if (![w, h, scaleX, scaleY].every(positive)) return fail('missing_transform');
  if (!fresh(frameObsId, options)) return fail(stale);
  const vx = point[0] - (transform.viewOffsetX ?? 0), vy = point[1] - (transform.viewOffsetY ?? 0);
  if (vx < 0 || vy < 0 || vx > w / scaleX + 1e-6 || vy > h / scaleY + 1e-6) {
    return fail('mapped_point_in_letterbox');
  }
  const exactX = vx * scaleX, exactY = vy * scaleY;
  if (!(exactX >= -1e-6 && exactY >= -1e-6 && exactX <= w + 1e-6 && exactY <= h + 1e-6)) {
    return fail('mapped_point_out_of_bounds');
  }
  const x = Math.min(w - 1, Math.max(0, Math.round(exactX)));
  const y = Math.min(h - 1, Math.max(0, Math.round(exactY)));
  return Object.freeze({ ok: true, x, y, exactX, exactY });
}

export function validateHostGameKey(step, {
  focusedCtrl = null, isSensitive = false, gameSurfaceActive = false, allowFullscreenKey = false,
} = {}) {
  const auth = classifyKeyAuthority({ step, focusedCtrl, isSensitive, gameSurfaceActive });
  if (!auth.ok) return auth;
  const deny = (refuse) => ({ ok: false, refuse, isActivation: false, spec: auth.spec });
  if (auth.spec.code === 'F11' && allowFullscreenKey !== true) return deny('disallowed_shortcut_chord');
  const kind = String(focusedCtrl?.kind ?? '').toLowerCase();
  const editable = focusedCtrl?.isEditable === true || kind.includes('field') || kind === 'cell';
  if (editable && auth.spec.printable && (auth.spec.cdpModifiers & ~8) === 0) {
    return deny('editable_focus_requires_type');
  }
  return auth;
}

export function normalizePointStep(step = {}) {
  const copy = { ...step };
  if ((copy.x === undefined || copy.y === undefined) && validPoint(copy.point)) [copy.x, copy.y] = copy.point;
  return copy;
}

export function createRemoteSurfaceAdapter({
  id = 'surface:default', kind = 'canvas', os = 'unknown', width = 640, height = 480,
  singleUseObservation = kind === 'vm_remote', allowFullscreenKey = false, sendEvent, readFrame = null,
  sleepFn = (ms) => new Promise((resolve) => setTimeout(resolve, ms)), nowFn = () => Date.now(),
} = {}) {
  if (typeof sendEvent !== 'function') throw new TypeError('sendEvent must be a function');
  const single = Boolean(singleUseObservation);
  const supportedOps = Object.freeze(['click', 'hover', 'drag', 'key', 'scroll', 'wait', 'done']);
  const capabilities = Object.freeze({ id, kind, os, width, height, singleUseObservation: single,
    hasAccessibilityTree: false, hasStructuredForms: false, supportedOps });
  const heldKeys = new Map(), heldButtons = new Map(), recent = new Map();
  let active = { obsId: '', transform: null, consumed: false, at: 0, luma16x16: null, uniformReadback: false };
  let cursor = { x: 0, y: 0 }, generation = 0, reads = 0, installed = 0, generatedAt = -Infinity;

  async function observe({ obsId, viewWidth = 640, viewHeight = 480, fit = 'contain', rgba = null, cropRect = null } = {}) {
    const sequence = ++reads;
    const raw = rgba == null ? await readFrame?.() : null;
    const buffer = rgba ?? raw?.rgba;
    const luma16x16 = buffer ? await extractLuma16x16(buffer, cropRect) : null;
    const at = nowFn(), supplied = obsId || raw?.obsId;
    let frameObsId = String(supplied || `obs_${at}`);
    if (!supplied && (at <= generatedAt || recent.has(frameObsId))) frameObsId += '_' + sequence;
    if (!supplied) generatedAt = Math.max(generatedAt, at);
    const transform = createViewportTransform({
      surfaceWidth: width, surfaceHeight: height, viewWidth, viewHeight, fit, frameObsId,
    });
    const result = { obsId: frameObsId, transform, luma16x16, uniformReadback: !!luma16x16 && isUniformLuma(luma16x16) };
    // A slow older read must never replace a newer observation.
    if (sequence > installed) {
      installed = sequence;
      active = { ...result, consumed: false, at };
      recent.delete(frameObsId);
      recent.set(frameObsId, { transform, at });
      if (recent.size > 16) recent.delete(recent.keys().next().value);
    }
    return result;
  }

  async function dispatch(rawStep, {
    focusedCtrl = null, isSensitive = false, gameSurfaceActive = true, signal = null, allowRealtimeAgeMs = 0,
  } = {}) {
    if (signal?.aborted) return refuse('aborted');
    const frame = active, started = generation;
    if (single && frame.consumed) return refuse('consumed_single_use_frame');
    const step = normalizePointStep(rawStep), op = step.do;
    if (!supportedOps.includes(op)) return refuse('unsupported_operation');
    const live = () => !signal?.aborted && started === generation;
    async function delay(ms, repeat) {
      let left = Math.min(2000, Math.round(Number(ms) || 0));
      if (left > 0 && op !== 'wait') left = Math.max(20, left);
      while (left > 0 && live()) {
        const slice = Math.min(50, left);
        await sleepFn(slice);
        left -= slice;
        if (repeat && left > 0 && live()) await repeat();
      }
    }
    if (op === 'wait' || op === 'done') {
      if (op === 'wait') await delay(step.ms ?? step.holdMs);
      return live() ? { ok: true, status: 'ok', mappedPoint: null, consumedFrame: false } : refuse('aborted');
    }

    const requested = String(step.frameObsId || step.targetSpec?.frameObsId || frame.obsId);
    const source = requested === frame.obsId ? frame : recent.get(requested);
    if (!source || (single && requested !== frame.obsId)) return refuse(stale);
    const freshness = { activeObsId: frame.obsId, allowAgeMs: single ? 0 : allowRealtimeAgeMs,
      obsTimestamp: source.at, now: nowFn() };
    const map = (point) => mapPointToSurface(point, source.transform, freshness);
    const targeted = step.point !== undefined || step.x !== undefined || step.y !== undefined;
    const drag = op === 'drag';
    let from = null, mapped = null, pointer;
    if (drag) {
      from = map(step.from);
      if (!from.ok) return refuse(from.reason);
      mapped = map(step.to);
    } else if (op === 'click' || op === 'hover' || (op === 'key' && targeted)) {
      mapped = map([step.x, step.y]);
    } else if (single && !source.transform) return refuse('missing_transform');
    else if (!fresh(requested, freshness)) return refuse(stale);
    if (mapped && !mapped.ok) return refuse(mapped.reason);
    const auth = op === 'key' && validateHostGameKey(step, { focusedCtrl, isSensitive, gameSurfaceActive, allowFullscreenKey });
    if (auth && !auth.ok) return refuse(auth.refuse);

    const move = async ({ x, y }) => {
      pointer = cursor = { x, y };
      await sendEvent({ type: 'mouse_move', x, y });
    };
    async function press(map, name, fields, action) {
      if (!live()) return;
      if (map.has(name)) throw new Error('Input already held');
      const key = map === heldKeys;
      const emit = (up) => sendEvent({ type: (key ? 'key_' : 'mouse_') + (up ? 'up' : 'down'),
        ...fields, ...(!key && pointer) });
      const release = () => emit(true);
      map.set(name, release);
      try {
        await emit(false);
        await action();
      } finally {
        if (map.get(name) === release) {
          map.delete(name);
          await release();
        }
      }
    }

    // Reserve synchronously. Only the observed frame is spent, even if observe runs during the hold.
    if (single) frame.consumed = true;
    if (mapped) await move(from ?? mapped);
    if (op === 'key') {
      const { key, code, vk, cdpModifiers: modifiers } = auth.spec;
      const fields = { key, code, vk, modifiers };
      await press(heldKeys, code, fields, () => delay(step.holdMs,
        () => sendEvent({ type: 'key_down', ...fields, repeat: true })));
    } else if (op === 'click' || drag) {
      const button = !drag && ['right', 'middle'].includes(step.button) ? step.button : 'left';
      await press(heldButtons, button, { button }, async () => {
        if (!drag) return delay(step.holdMs);
        for (let i = 1; i <= 6 && live(); i++) {
          const lerp = (a, b) => Math.round(a + (b - a) * i / 6);
          await move({ x: lerp(from.x, mapped.x), y: lerp(from.y, mapped.y) });
        }
      });
    } else if (op === 'scroll') await sendEvent({ type: 'wheel', ...cursor, dy: Number(step.dy) || 0 });
    return live() ? { ok: true, status: 'ok', mappedPoint: mapped, consumedFrame: single } : refuse('aborted');
  }

  async function releaseAll() {
    generation++;
    const releases = [...heldKeys.values(), ...heldButtons.values()];
    heldKeys.clear();
    heldButtons.clear();
    for (const release of releases) {
      try { await release(); } catch { /* Keep releasing after an individual transport failure. */ }
    }
  }

  return { capabilities, observe, dispatch, releaseAll, get activeHeldCount() { return heldKeys.size + heldButtons.size; } };
}
