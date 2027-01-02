// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Opt-in model-agnostic 16x16 visual luma watch (+liveWatch / +canvasWatch, default false)
// for <canvas> / <video> dynamic animations during wait steps, with a hard spinner watch ceiling and zero regexes.

import { diffCanvasLuma, extractLuma16x16 } from '../../lib/luma.mjs';

export { diffCanvasLuma, extractLuma16x16 };
export const MAX_LIVE_WATCH_POLLS = 20;
const MAX_WATCH_WALL_MS = 25_000;
const DEFAULT_SUB_DELAY_MS = 375;

const WATCH_STATE = new WeakMap();
let defaultWatchState = { polls: 0, startedAt: 0 };

export function resetCanvasWatch(target = null) {
  defaultWatchState = { polls: 0, startedAt: 0 };
  if (target && typeof target === 'object') WATCH_STATE.delete(target);
}

export const isLiveWatchWait = (step) =>
  Boolean(step && (step.do === 'wait' || (step.do === 'scroll' && Math.abs(Number(step.dy) || 0) < 1)));

function lwControlKey(c, idx) {
  return c?.id !== undefined ? `id:${c.id}` : c?.n !== undefined ? `n:${c.n}:${c.kind ?? ''}` : `i:${idx}:${c?.kind ?? ''}:${c?.name ?? ''}`;
}

function lwDiffControls(before = [], after = []) {
  if (!Array.isArray(before) || !Array.isArray(after)) return { mutated: false, prose: 'nothing changed' };
  const bMap = new Map();
  before.forEach((c, i) => { if (c && !c.restless) bMap.set(lwControlKey(c, i), c); });
  const aMap = new Map();
  after.forEach((c, i) => { if (c && !c.restless) aMap.set(lwControlKey(c, i), c); });
  for (const [k, ac] of aMap) {
    const bc = bMap.get(k);
    if (!bc) return { mutated: true, prose: `the page changed while waiting: ${ac.kind || 'item'} "${ac.name || k}" appeared` };
    const [bv, av] = [`${bc.name ?? ''}|${bc.value ?? ''}|${bc.now ?? ''}`, `${ac.name ?? ''}|${ac.value ?? ''}|${ac.now ?? ''}`];
    if (bv !== av) return { mutated: true, prose: `the page changed while waiting: "${ac.name || bc.name || ac.kind || 'item'}" is now "${ac.value || ac.now || ac.name}"` };
  }
  for (const [k, bc] of bMap) {
    if (!aMap.has(k)) return { mutated: true, prose: `the page changed while waiting: "${bc.name || k}" disappeared` };
  }
  return { mutated: false, prose: 'nothing changed' };
}

function lwOutcome(result, ok, structuredIO, extraDelta = {}) {
  if (!structuredIO) return { result, over: false };
  return {
    result,
    over: false,
    outcome: {
      status: ok ? 'ok' : 'noop',
      code: ok ? 'OK' : 'NO_CHANGE',
      changed: Boolean(ok),
      controlKind: 'page',
      stateDelta: ok ? extraDelta : {},
      prose: result,
    },
  };
}

export async function pollCanvasWatch({
  job = null,
  screen = null,
  beforeControls = [],
  beforeLuma = null,
  beforePicture = '',
  readSnapshot = null,
  readFrame = null,
  readControls = null,
  lumaOf = null,
  structuredIO = false,
  delayMs = DEFAULT_SUB_DELAY_MS,
  maxSubPolls = 2,
  maxPolls = MAX_LIVE_WATCH_POLLS,
  maxWallMs = MAX_WATCH_WALL_MS,
  sleep = null,
} = {}) {
  const holder = (job && typeof job === 'object' ? job : null) ?? (screen && typeof screen === 'object' ? screen : null);
  let state = holder ? WATCH_STATE.get(holder) : defaultWatchState;
  if (!state) {
    state = { polls: 0, startedAt: Date.now() };
    if (holder) WATCH_STATE.set(holder, state);
  }
  if (!state.startedAt) state.startedAt = Date.now();
  const hasReader = typeof readSnapshot === 'function' || typeof readFrame === 'function' || typeof readControls === 'function' || typeof lumaOf === 'function';
  if (!hasReader || state.polls >= maxPolls || Date.now() - state.startedAt > maxWallMs) {
    return { ...lwOutcome('nothing changed', false, structuredIO), capped: true };
  }
  state.polls += 1;

  const baseLuma = beforeLuma ?? (await extractLuma16x16(beforePicture));
  const waitMs = Number.isFinite(delayMs) && delayMs >= 0 ? delayMs : DEFAULT_SUB_DELAY_MS;
  const waitFn = sleep ?? ((ms) => new Promise((resolve) => setTimeout(resolve, ms)));
  const tries = Math.max(1, Number.isInteger(maxSubPolls) ? maxSubPolls : 2);

  for (let i = 0; i < tries; i += 1) {
    await waitFn(waitMs);
    let [afterControls, afterLuma] = [beforeControls, null];
    if (typeof readSnapshot === 'function') {
      const snap = await readSnapshot();
      afterControls = snap?.controls ?? beforeControls;
      afterLuma = snap?.luma ?? (await extractLuma16x16(snap?.picture));
    } else if (typeof readFrame === 'function') {
      const snap = await readFrame();
      afterControls = snap?.controls ?? beforeControls;
      afterLuma = snap?.luma ?? (await extractLuma16x16(snap?.picture));
    } else {
      if (typeof readControls === 'function') afterControls = await readControls();
      if (typeof lumaOf === 'function') afterLuma = await extractLuma16x16(await lumaOf());
    }

    const domDiff = lwDiffControls(beforeControls, afterControls);
    if (domDiff.mutated) return lwOutcome(domDiff.prose, true, structuredIO, { domMutated: true });

    const visDiff = diffCanvasLuma(baseLuma, afterLuma);
    if (visDiff.mutated) {
      return lwOutcome(visDiff.prose, true, structuredIO, { domMutated: false, visualMutated: true, digest: visDiff.digest });
    }
  }
  return lwOutcome('nothing changed', false, structuredIO);
}

export async function takeLiveWatchStep(fixes, screen, job, step) {
  if (!(fixes?.liveWatch || fixes?.canvasWatch)) return null;
  if (!isLiveWatchWait(step)) {
    if (job) {
      job.watchConcise = false;
      resetCanvasWatch(job);
    }
    if (screen) resetCanvasWatch(screen);
    return null;
  }
  if (job) job.watchConcise = true;
  const beforeControls = [...(screen?.controls ?? []), ...(screen?.cells ?? [])];
  const beforePicture = typeof screen?.shown === 'function' ? screen.shown() : '';
  const beforeLuma = await extractLuma16x16(beforePicture);
  const activeFixNames = Object.keys(fixes ?? {}).filter((k) => fixes[k]);
  return pollCanvasWatch({
    job,
    screen,
    beforeControls,
    beforeLuma,
    structuredIO: Boolean(fixes?.structuredIO),
    delayMs: step?.watchDelayMs ?? DEFAULT_SUB_DELAY_MS,
    readSnapshot: async () => {
      if (typeof screen?.look === 'function') {
        await screen.look();
        return { controls: [...(screen.controls ?? []), ...(screen.cells ?? [])], picture: screen.shown?.() ?? '' };
      }
      if (typeof globalThis.tabCall === 'function') {
        const raw = await globalThis.tabCall('look', activeFixNames);
        return { controls: raw?.controls ?? [], picture: raw?.picture ?? '' };
      }
      return { controls: beforeControls, luma: beforeLuma };
    },
  });
}

export const takeLiveWatch = takeLiveWatchStep;
