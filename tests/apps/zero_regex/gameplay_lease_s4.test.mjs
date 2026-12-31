// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';

import { lumaDigest } from '../../../apps/vlive/web/lib/luma.mjs';
import {
  checkProgressLease,
  MAX_STALL_STEPS,
  stateFingerprint,
} from '../../../apps/vlive/web/tasks/job/structured_io.mjs';

const STATIC_CANVAS_CONTROLS = [
  { n: 0, kind: 'page', name: 'Arcade Paddle' },
  { n: 1, kind: 'drawing', name: 'Game canvas', isCanvas: true, w: 320, h: 240 },
];

test('stateFingerprint is byte-identical when visualDigest is empty and distinguishes <canvas> visualDigest values', () => {
  const baseline = stateFingerprint(STATIC_CANVAS_CONTROLS, []);
  assert.equal(stateFingerprint(STATIC_CANVAS_CONTROLS, [], ''), baseline);
  assert.equal(stateFingerprint(STATIC_CANVAS_CONTROLS, [], '   '), baseline);
  assert.equal(stateFingerprint(STATIC_CANVAS_CONTROLS, [], null), baseline);

  const frameA = lumaDigest(Array.from({ length: 256 }, (_, i) => (i * 3) % 255));
  const frameB = lumaDigest(Array.from({ length: 256 }, (_, i) => (255 - ((i * 5) % 255))));
  assert.notEqual(frameA, frameB);

  const fpA = stateFingerprint(STATIC_CANVAS_CONTROLS, [], frameA);
  const fpB = stateFingerprint(STATIC_CANVAS_CONTROLS, [], frameB);
  assert.notEqual(fpA, baseline);
  assert.notEqual(fpB, baseline);
  assert.notEqual(fpA, fpB);
});

test('checkProgressLease credits <canvas> visualDigest transitions as net-new states and halts when visualDigest freezes', () => {
  // 1. Advancing job.gameplay.visualDigest across 25 pure-<canvas> steps (0 DOM mutations) never stalls
  const movingJob = {
    written: 'Play Arcade Paddle',
    past: [],
    gameplay: { visualDigest: 'frame_0' },
  };
  assert.equal(checkProgressLease(movingJob, STATIC_CANVAS_CONTROLS, []), '');

  for (let step = 1; step <= 25; step += 1) {
    movingJob.past.push({
      said: 'press ArrowRight',
      result: 'pressed ArrowRight',
    });
    movingJob.gameplay.visualDigest = `frame_${step}`;
    const ending = checkProgressLease(movingJob, STATIC_CANVAS_CONTROLS, []);
    assert.equal(ending, '', `step ${step} with fresh visualDigest must not stall`);
    assert.equal(movingJob.stallSteps, 0);
  }

  // 2. Also supports job.lastVisualDigest fallback when job.gameplay is absent
  const fallbackJob = {
    written: 'Watch canvas',
    past: [],
    lastVisualDigest: 'vis_init',
  };
  checkProgressLease(fallbackJob, STATIC_CANVAS_CONTROLS, []);
  fallbackJob.past.push({ said: 'press Space', result: 'canvas updated' });
  fallbackJob.lastVisualDigest = 'vis_after_space';
  assert.equal(checkProgressLease(fallbackJob, STATIC_CANVAS_CONTROLS, []), '');
  assert.equal(fallbackJob.stallSteps, 0);

  // 3. Frozen visualDigest + static DOM halts cleanly at MAX_STALL_STEPS
  for (let stall = 1; stall <= MAX_STALL_STEPS; stall += 1) {
    fallbackJob.past.push({ said: 'press Space', result: 'canvas updated' });
    const end = checkProgressLease(fallbackJob, STATIC_CANVAS_CONTROLS, [], 'I am stuck.');
    if (stall < MAX_STALL_STEPS) assert.equal(end, '');
    else assert.equal(end, 'I am stuck.');
  }
});
