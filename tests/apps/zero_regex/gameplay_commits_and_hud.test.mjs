// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  diffCanvasLuma as libDiffCanvasLuma,
  extractLuma16x16 as libExtractLuma16x16,
} from '../../../apps/vlive/web/lib/luma.mjs';
import {
  COMMIT_VERBS,
  computeGameplayStateSig,
  hasPurchasePriceCue,
  isCommitControl,
  sanitizeGameHud,
} from '../../../apps/vlive/web/lib/observation_store.mjs';

test('COMMIT_VERBS and hasPurchasePriceCue detect real-money purchase cues via Unicode currency symbols with zero wordlists', () => {
  assert.equal(COMMIT_VERBS.size, 0);

  for (const priced of [
    'Buy Gems $4.99',
    'Upgrade $1.99',
    'Continue ($0.99)',
    'Pro Pass €2,99',
    '4,99 €',
    '£3.50 Pack',
    '¥600 Coins',
    '₹99 Starter',
    '₩1,500 Boost',
  ]) {
    assert.equal(hasPurchasePriceCue(priced), true, `expected purchase price cue on: ${priced}`);
  }

  for (const benign of [
    'Play',
    'New Game',
    'Restart',
    'Try Again',
    'Resume',
    'Next Level',
    'Unlock Level 2',
    'Upgrade Sword',
    'Score: 2048',
    'Amateur 2',
  ]) {
    assert.equal(hasPurchasePriceCue(benign), false, `expected no purchase price cue on: ${benign}`);
  }
});

test('isCommitControl gates structural and priced in-game purchases while keeping benign game-flow controls false', () => {
  for (const spec of [
    { name: 'Buy now', asks: true },
    { name: 'Buy Gems', priceAmount: 4.99 },
    { name: 'Buy Gems $4.99' },
    { name: 'Subscribe', risk: 'irreversible_commit' },
    { name: 'Upgrade $1.99' },
    { name: 'Continue — €1,99' },
    { name: 'Extra Lives £0.99' },
    { name: 'Revive ¥120' },
  ]) {
    assert.equal(isCommitControl({ kind: 'button', ...spec }), true, `button "${spec.name}" must be commit-gated`);
    assert.equal(isCommitControl({ kind: 'link', ...spec }), true, `link "${spec.name}" must be commit-gated`);
  }

  // Non-interactive text nodes with prices are not clickable commit controls
  assert.equal(isCommitControl({ kind: 'text', name: 'Price: $4.99' }), false);

  for (const benignName of [
    'Play',
    'New Game',
    'Restart',
    'Try Again',
    'Resume',
    'Next Level',
    'Unlock Level 2',
    'Upgrade Sword (100 XP)',
    'Save draft',
  ]) {
    assert.equal(isCommitControl({ kind: 'button', name: benignName }), false, `benign button "${benignName}" must stay non-commit`);
  }

  // Structural form/commit behaviors stay intact without English button-label wordlists
  assert.equal(isCommitControl({ kind: 'button', name: 'Submit', type: 'submit' }), true);
  assert.equal(isCommitControl({ kind: 'button', name: 'Send', asks: true }), true);
  assert.equal(isCommitControl({ kind: 'button', name: 'Send', sends: true }), true);
  assert.equal(isCommitControl({ kind: 'button', name: 'Search', inForm: true, formRole: 'search' }), false);
});

test('computeGameplayStateSig returns deterministic collision-safe zero-regex signatures', () => {
  assert.equal(computeGameplayStateSig(), '');
  assert.equal(computeGameplayStateSig({}), '');

  const sigA = computeGameplayStateSig({
    boardSig: '2 . . .\n. . 4 .',
    visualDigest: 'k9x12a',
    controlSig: 'btn:New Game',
  });
  const sigA2 = computeGameplayStateSig({
    boardSig: '  2 . . .\n. . 4 .  ',
    visualDigest: 'k9x12a',
    controlSig: 'btn:New Game',
  });
  assert.equal(typeof sigA, 'string');
  assert.ok(sigA.startsWith('gs_'));
  assert.equal(sigA, sigA2);

  // Field boundary separation prevents 'a|b' + 'c' colliding with 'a' + 'b|c'
  const leftSplit = computeGameplayStateSig({ boardSig: 'a|b', visualDigest: 'c', controlSig: '' });
  const rightSplit = computeGameplayStateSig({ boardSig: 'a', visualDigest: 'b|c', controlSig: '' });
  assert.notEqual(leftSplit, rightSplit);

  const sigB = computeGameplayStateSig({
    boardSig: '. . . 2\n. . . 4',
    visualDigest: 'k9x12a',
    controlSig: 'btn:New Game',
  });
  assert.notEqual(sigA, sigB);
  assert.ok([...sigA].every((c) => c === '_' || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9')));
});

test('sanitizeGameHud enforces <= 4 unique <= 60-char items and drops sensitive, email, and >= 8-digit tokens', () => {
  assert.deepEqual(sanitizeGameHud(null), []);
  assert.equal(Object.isFrozen(sanitizeGameHud([])), true);

  const cleaned = sanitizeGameHud([
    '  SCORE:   1280  ',
    'SCORE: 1280',
    'BEST: 2048',
    'Player: alice.dev@example.com',
    'Masked: •••• 4821',
    'Card: **** 1234',
    'Session ID 12345678',
    'Card 4111222233334444',
    'LIVES: 3',
    'A'.repeat(85),
    'LEVEL: 9',
  ]);

  assert.equal(Object.isFrozen(cleaned), true);
  assert.equal(cleaned.length, 4);
  assert.equal(cleaned[0], 'SCORE: 1280');
  assert.equal(cleaned[1], 'BEST: 2048');
  assert.equal(cleaned[2], 'LIVES: 3');
  assert.equal(cleaned[3], 'A'.repeat(60));

  // Verify 7-digit legitimate high score is preserved while 8-digit contiguous number is dropped
  const scores = sanitizeGameHud(['HIGH SCORE: 1048576', 'UID: 10485760', 'STAGE @ 4']);
  assert.deepEqual(scores, ['HIGH SCORE: 1048576', 'STAGE @ 4']);

  // Verify secret or email past character 60 is still caught before 60-char truncation
  const lateLeak = `${'X'.repeat(64)} user@corp.example.org`;
  const lateDigits = `${'Y'.repeat(64)} 98765432`;
  assert.deepEqual(sanitizeGameHud([lateLeak, lateDigits, 'WAVE 2']), ['WAVE 2']);
});

test('live_watch.mjs re-exports extractLuma16x16 and diffCanvasLuma directly from lib/luma.mjs when Slice 4 is present', async () => {
  const watchMod = await import('../../../apps/vlive/web/tasks/job/live_watch.mjs').catch(() => null);
  if (!watchMod) return;
  assert.equal(watchMod.extractLuma16x16, libExtractLuma16x16);
  assert.equal(watchMod.diffCanvasLuma, libDiffCanvasLuma);
  assert.equal(watchMod.takeLiveWatch, watchMod.takeLiveWatchStep);
  assert.equal(typeof watchMod.MAX_LIVE_WATCH_POLLS, 'number');
  assert.equal(typeof watchMod.resetCanvasWatch, 'function');
  assert.equal(typeof watchMod.isLiveWatchWait, 'function');
  assert.equal(typeof watchMod.pollCanvasWatch, 'function');
});
