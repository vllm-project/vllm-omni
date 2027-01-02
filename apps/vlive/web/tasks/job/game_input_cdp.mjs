// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { normalizeGameKeySpec } from '../../lib/game_keys.mjs';

export const MOUSE_BUTTON_MASK = Object.freeze({ left: 1, right: 2, middle: 4, none: 0 });
export const clampHoldMs = (ms) => {
  const n = Math.round(Number(ms) || 0);
  return n <= 0 ? 0 : Math.max(20, Math.min(2000, n));
};
const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

export function createCaptureThrottle(minGapMs = 550, nowFn = () => Date.now()) {
  let lastAt = 0, lastValue = null, inFlight = null, calls = 0, generation = 0;
  return {
    capture(runCapture, { waitForFresh = false, sleepFn = sleep } = {}) {
      if (inFlight) return inFlight;
      const wait = lastValue === null ? 0 : minGapMs - (nowFn() - lastAt);
      if (wait > 0 && !waitForFresh) return Promise.resolve(lastValue);
      // Publish before either callback runs, including a synchronous reentrant capture.
      const started = generation, pending = Promise.withResolvers();
      inFlight = pending.promise.finally(() => { inFlight = null; });
      async function refresh() {
        if (wait > 0) await sleepFn(wait);
        calls++;
        const value = await runCapture();
        if (started === generation) {
          lastAt = nowFn();
          lastValue = value;
        }
        return value;
      }
      refresh().then(pending.resolve, pending.reject);
      return inFlight;
    },
    reset() {
      generation++;
      lastAt = 0;
      lastValue = null;
    },
    get stats() { return { calls, lastAt, hasCached: lastValue !== null }; },
  };
}

function count(value, fallback) {
  const n = Math.floor(Number(value) || fallback);
  return Number.isSafeInteger(n) ? Math.max(1, n) : fallback;
}

export function buildGameCdpPlan(step, findControl = () => null, { gameSurfaceActive = false } = {}) {
  if (!step || typeof step !== 'object') return null;
  const ctrl = step.on != null ? findControl(step.on) : null;
  const x = Number.isFinite(step.x) ? step.x : (Array.isArray(step.point) ? step.point[0] : ctrl?.x);
  const y = Number.isFinite(step.y) ? step.y : (Array.isArray(step.point) ? step.point[1] : ctrl?.y);
  const located = Number.isFinite(x) && Number.isFinite(y);
  if (step.do === 'hover' && located) return { kind: 'hover', x, y };
  if (step.do === 'click' && located) {
    const button = ['left', 'right', 'middle'].includes(step.button) ? step.button : 'left';
    return { kind: 'click', x, y, button, clickCount: count(step.clickCount, 1), holdMs: clampHoldMs(step.holdMs) };
  }
  if (step.do === 'drag') {
    const target = !Array.isArray(step.to) && step.toOn != null ? findControl(step.toOn) : null;
    const [x1, y1] = Array.isArray(step.from) ? step.from : [ctrl?.x, ctrl?.y];
    const [x2, y2] = Array.isArray(step.to) ? step.to : [target?.x, target?.y];
    if (![x1, y1, x2, y2].every(Number.isFinite)) return null;
    return { kind: 'drag', x1, y1, x2, y2, steps: count(step.steps, 6), button: 'left' };
  }
  if (['type', 'dictate'].includes(step.do) && typeof step.text === 'string' && step.text) {
    return { kind: 'insertText', text: step.text };
  }
  if (step.do === 'key') {
    const spec = normalizeGameKeySpec(step.key, { gameSurfaceActive });
    if (!spec.ok) return { kind: 'refused', reason: spec.reason };
    const { key, code, vk, cdpModifiers: modifiers } = spec;
    const plan = { kind: 'key', key, code, vk, modifiers, holdMs: clampHoldMs(step.holdMs) };
    if (located && (step.point || step.x !== undefined || ctrl)) plan.hoverFirst = { x, y };
    return plan;
  }
  return null;
}

const KEY = 'Input.dispatchKeyEvent';
const MOUSE = 'Input.dispatchMouseEvent';
const up = (send, key) => send(KEY, { type: 'keyUp', ...key });
const release = (send, button) => send(MOUSE, { type: 'mouseReleased', ...button, buttons: 0 });

export function createCdpInputTracker({ sleepFn = sleep } = {}) {
  const heldKeys = new Map(), heldButtons = new Map();
  let generation = 0;

  async function runPlan(transport, cdp, { signal = null, onEscapeTick = null } = {}) {
    if (!cdp || cdp.kind === 'refused' || signal?.aborted) return;
    const send = transport.send.bind(transport);
    const started = generation;
    const live = () => !signal?.aborted && started === generation;
    const move = (x, y, buttons = 0) => send(MOUSE, { type: 'mouseMoved', x, y, button: 'none', buttons });

    async function hold(repeat) {
      let remaining = clampHoldMs(cdp.holdMs);
      while (remaining > 0 && live()) {
        const slice = Math.min(50, remaining);
        await sleepFn(slice);
        remaining -= slice;
        if (remaining > 0 && live() && repeat) await repeat();
      }
    }

    // Reserve before sending so emergency cleanup also sees a pending down event.
    async function withHold(map, id, entry, perform, finish) {
      if (!live()) return;
      if (map.has(id)) throw new Error('Input already held: ' + id);
      map.set(id, entry);
      try {
        await perform();
      } finally {
        if (map.get(id) === entry) {
          map.delete(id);
          await finish(send, entry);
        }
      }
    }

    if (cdp.kind === 'hover') return move(cdp.x, cdp.y);
    if (cdp.kind === 'insertText') return send('Input.insertText', { text: cdp.text });
    if (cdp.kind === 'key') {
      if (cdp.hoverFirst) await move(cdp.hoverFirst.x, cdp.hoverFirst.y);
      const { key, code, modifiers, vk } = cdp;
      const fields = { key, code, modifiers };
      if (vk) Object.assign(fields, { windowsVirtualKeyCode: vk, nativeVirtualKeyCode: vk });
      if (code === 'Escape' && live()) await onEscapeTick?.(Date.now());
      return withHold(heldKeys, code, fields, async () => {
        await send(KEY, { type: 'keyDown', ...fields });
        await hold(async () => {
          if (code === 'Escape') await onEscapeTick?.(Date.now());
          if (live()) await send(KEY, { type: 'keyDown', ...fields, autoRepeat: true });
        });
      }, up);
    }
    const drag = cdp.kind === 'drag';
    if (!drag && cdp.kind !== 'click') return;
    const button = drag ? 'left' : cdp.button;
    const buttons = MOUSE_BUTTON_MASK[button] ?? 1;
    const point = drag ? { x: cdp.x1, y: cdp.y1, button }
      : { x: cdp.x, y: cdp.y, button, clickCount: cdp.clickCount };
    await move(point.x, point.y);
    return withHold(heldButtons, button, point, async () => {
      await send(MOUSE, { type: 'mousePressed', ...point, buttons });
      if (!drag) return hold();
      const steps = count(cdp.steps, 6);
      for (let i = 1; i <= steps && live(); i++) {
        point.x = i === steps ? cdp.x2 : cdp.x1 + (cdp.x2 - cdp.x1) * i / steps;
        point.y = i === steps ? cdp.y2 : cdp.y1 + (cdp.y2 - cdp.y1) * i / steps;
        await move(point.x, point.y, buttons);
      }
    }, release);
  }

  async function releaseAll(send) {
    generation++;
    const keys = [...heldKeys.values()], buttons = [...heldButtons.values()];
    heldKeys.clear();
    heldButtons.clear();
    for (const key of keys) {
      try { await up(send, key); } catch { /* A detached tab can reject individual releases. */ }
    }
    for (const point of buttons) {
      try { await release(send, point); } catch { /* Continue releasing the other buttons. */ }
    }
  }

  return { runPlan, releaseAll, get activeCount() { return heldKeys.size + heldButtons.size; } };
}
