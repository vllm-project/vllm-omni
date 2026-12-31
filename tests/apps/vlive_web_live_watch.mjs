// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  diffCanvasLuma,
  extractLuma16x16,
  isLiveWatchWait,
  MAX_LIVE_WATCH_POLLS,
  pollCanvasWatch,
  resetCanvasWatch,
  takeLiveWatchStep,
} from '../../apps/vlive/web/tasks/job/live_watch.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const STATIC_CONTROLS = [
  { n: 0, kind: 'page', name: 'Kettle Monitor', now: '', value: '', of: '', x: 320, y: 240, w: 640, h: 480 },
  { n: 1, tag: 'A', kind: 'drawing', name: 'Thermometer', now: '', value: '', of: '', x: 200, y: 180, w: 180, h: 140 },
  { n: 2, tag: 'B', kind: 'button', name: 'Stop heating', now: '', value: '', of: '', x: 200, y: 360, w: 120, h: 32 },
];

const makeLuma = (fill, barCols = 0) => Array.from({ length: 256 }, (_, idx) => (idx % 16 < barCols ? 225 : fill));

test('canvasWatch defaults to false and leaves wait steps untouched when off', async () => {
  assert.equal(job.fixes.canvasWatch, false);
  assert.equal(isLiveWatchWait({ do: 'wait' }), true);
  assert.equal(isLiveWatchWait({ do: 'scroll', dy: 0 }), true);
  assert.equal(isLiveWatchWait({ do: 'scroll', dy: 100 }), false);
  assert.equal(await takeLiveWatchStep({ ...job.fixes, canvasWatch: false }, {}, {}, { do: 'wait' }), null);
});

test('extractLuma16x16 and diffCanvasLuma detect rising canvas pixels while ignoring +/-1 rounding jitter', async () => {
  const rgba = new Uint8ClampedArray(32 * 32 * 4);
  for (let i = 0; i < 32 * 32; i += 1) {
    const bright = i % 32 < 12 ? 220 : 30;
    rgba[i * 4] = bright;
    rgba[i * 4 + 1] = bright;
    rgba[i * 4 + 2] = bright;
    rgba[i * 4 + 3] = 255;
  }
  const downsampled = await extractLuma16x16({ width: 32, height: 32, data: rgba });
  assert.equal(downsampled.length, 256);

  const base = makeLuma(40, 2);
  const jitter = base.map((v, idx) => (idx % 5 === 0 ? v + 1 : v));
  assert.equal(diffCanvasLuma(base, jitter).mutated, false);

  const risen = makeLuma(40, 7);
  const diff = diffCanvasLuma(base, risen);
  assert.equal(diff.mutated, true);
  const framePrefix = 'the page changed while waiting: visual frame updated #';
  assert.ok(diff.prose.startsWith(framePrefix));
  const frameHash = diff.prose.slice(framePrefix.length);
  assert.ok(frameHash.length > 0 && [...frameHash].every((c) => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')));
});

test('pollCanvasWatch reports visual frame updates on static DOM controls and enforces hard spinner ceiling', async () => {
  resetCanvasWatch();
  let frame = 0;
  const frames = [makeLuma(35, 2), makeLuma(35, 6), makeLuma(35, 11)];
  const risingRes = await pollCanvasWatch({
    beforeControls: STATIC_CONTROLS,
    beforeLuma: frames[0],
    structuredIO: true,
    readSnapshot: async () => {
      frame = Math.min(frame + 1, frames.length - 1);
      return { controls: STATIC_CONTROLS, luma: frames[frame] };
    },
    sleep: async () => {},
  });
  assert.ok(risingRes.result.includes('the page changed while waiting: visual frame updated #'));
  assert.equal(risingRes.outcome?.stateDelta?.visualMutated, true);

  // Hard ceiling halts an infinite decorative spinner deterministically at MAX_LIVE_WATCH_POLLS
  const spinJob = { past: [] };
  let tick = 0;
  let cappedAt = -1;
  for (let i = 0; i < MAX_LIVE_WATCH_POLLS + 5; i += 1) {
    const r = await pollCanvasWatch({
      job: spinJob,
      beforeControls: STATIC_CONTROLS,
      beforeLuma: makeLuma(20, tick % 16),
      readSnapshot: async () => {
        tick += 3;
        return { controls: STATIC_CONTROLS, luma: makeLuma(20 + (tick % 120), (tick * 2) % 16) };
      },
      sleep: async () => {},
    });
    if (r.capped || r.result === 'nothing changed') {
      cappedAt = i;
      break;
    }
  }
  assert.equal(cappedAt, MAX_LIVE_WATCH_POLLS, 'infinite visual spinner must cap deterministically at MAX_LIVE_WATCH_POLLS');
});

test('takeLiveWatchStep activates on +canvasWatch or +liveWatch, sets watchConcise, and resets on action steps', async () => {
  let looks = 0;
  const watchJob = { past: [] };
  const fakeScreen = {
    controls: STATIC_CONTROLS,
    cells: [],
    shown: () => makeLuma(40, looks === 0 ? 2 : 9),
    look: async () => { looks += 1; },
  };
  const waitRes = await takeLiveWatchStep({ ...job.fixes, canvasWatch: true }, fakeScreen, watchJob, { do: 'wait', watchDelayMs: 0 });
  assert.equal(watchJob.watchConcise, true);
  assert.ok((waitRes?.result ?? '').includes('visual frame updated #'));

  const clickRes = await takeLiveWatchStep({ ...job.fixes, canvasWatch: true }, fakeScreen, watchJob, { do: 'click', on: 2 });
  assert.equal(clickRes, null);
  assert.equal(watchJob.watchConcise, false);
});
