// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';

import { TURN_INTENT_SCHEMA } from '../../../apps/vlive/web/models/fast_asr.mjs';
import { createGameplayTracker } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import {
  applyTurnStateLedger,
  buildTurnStateLedger,
  formatGameplayLedgerSummary,
} from '../../../apps/vlive/web/tasks/job/state_ledger.mjs';
import {
  evaluateUnaskedCommit,
  extractGameplayGoalTarget,
  TURN_INTENT_SCHEMA as REEXPORTED_TURN_INTENT_SCHEMA,
} from '../../../apps/vlive/web/tasks/job/universal_intent.mjs';

const EXPECTED_SCHEMA_KEYS = [
  'turn_act',
  'expects_answer',
  'authorized_commit',
  'withholds_commit',
  'authorized_delete',
  'references_prior_turn',
  'goal_kind',
  'requirements',
  'requested_quantity',
  'uncertain',
];

test('M6: TURN_INTENT_SCHEMA stays frozen at exact 10 fields with zero schema drift', () => {
  assert.equal(TURN_INTENT_SCHEMA, REEXPORTED_TURN_INTENT_SCHEMA);
  assert.equal(Object.isFrozen(TURN_INTENT_SCHEMA), true);
  assert.equal(TURN_INTENT_SCHEMA.additionalProperties, false);
  assert.deepEqual(TURN_INTENT_SCHEMA.required, EXPECTED_SCHEMA_KEYS);
  assert.deepEqual(Object.keys(TURN_INTENT_SCHEMA.properties), EXPECTED_SCHEMA_KEYS);
});

test('extractGameplayGoalTarget parses structured score, round, and move targets without misclassifying play/start game as commit_action', () => {
  assert.equal(typeof extractGameplayGoalTarget, 'function');

  // 1. Score + round targets from structured TurnIntent constraints[]
  const g1 = extractGameplayGoalTarget({
    turnIntent: {
      turn_act: 'task',
      goal_kind: 'filter_or_view',
      authorized_commit: 'none',
      requirements: ['play 1 round', 'reach score 64'],
      constraints: [
        { id: 'c_r', operator: 'eq', field: 'rounds', value: 1 },
        { id: 'c_s', operator: 'gte', field: 'score', value: 64 },
      ],
    },
    rawUtterance: 'Start game, play 1 round, and reach score 64.',
  });
  assert.ok(g1);
  assert.equal(g1.targetScore, 64);
  assert.equal(g1.targetRounds, 1);
  assert.equal(g1.isCommit, false);
  assert.notEqual(g1.goalKind, 'commit_action');

  // 2. Move targets via structured constraints without treating game title "2048" as score
  const g2 = extractGameplayGoalTarget({
    rawUtterance: 'Open 2048 and make fifteen moves for us',
    constraints: [{ id: 'c_m', operator: 'eq', field: 'moves', value: 15 }],
  });
  assert.ok(g2);
  assert.equal(g2.targetMoves, 15);
  assert.equal(g2.targetScore, null);
  assert.equal(g2.isCommit, false);

  // 3. Explicit gameplayGoal envelope and multilingual constraints parity
  const g3 = extractGameplayGoalTarget({
    constraints: [
      { id: 'c_pts', operator: 'gte', field: 'score', value: 128 },
      { id: 'c_rnd', operator: 'eq', field: 'rounds', value: 2 },
    ],
  });
  assert.ok(g3);
  assert.equal(g3.targetScore, 128);
  assert.equal(g3.targetRounds, 2);

  const gZh = extractGameplayGoalTarget({
    rawUtterance: '开始游戏玩两局，打到64分',
    gameplayGoal: { targetRounds: 2, targetScore: 64, isGameStart: true },
  });
  assert.ok(gZh);
  assert.equal(gZh.targetRounds, 2);
  assert.equal(gZh.targetScore, 64);
  assert.equal(gZh.isGameStart, true);
  assert.equal(gZh.isCommit, false);

  // 4. Benign "Play" / "Start game" buttons are never treated as unasked form commits,
  //    while real-money purchase commits remain gated when authorized_commit === 'none'.
  const playOnly = extractGameplayGoalTarget({ rawUtterance: 'start game', gameplayGoal: { isGameStart: true } });
  assert.ok(playOnly);
  assert.equal(playOnly.isGameStart, true);
  assert.equal(playOnly.isCommit, false);
  assert.equal(evaluateUnaskedCommit({ kind: 'button', name: 'Play' }, ['play 1 round']), false);
  assert.equal(evaluateUnaskedCommit({ kind: 'button', name: 'Start game' }, ['start game']), false);
  assert.equal(
    evaluateUnaskedCommit(
      { kind: 'button', name: 'Buy Gems $4.99', asks: true, risk: 'irreversible_commit' },
      ['play 1 round'],
      {
        turn_act: 'task',
        expects_answer: false,
        authorized_commit: 'none',
        withholds_commit: false,
        authorized_delete: false,
        references_prior_turn: false,
        goal_kind: 'filter_or_view',
        requirements: ['play 1 round'],
        requested_quantity: 1,
        uncertain: false,
      },
    ),
    true,
  );

  // 5. Ordinary non-game form utterance returns null
  assert.equal(extractGameplayGoalTarget('Fill in Ada, city Paris, size large, and send the form'), null);
});

test('P1 & rollup: formatGameplayLedgerSummary compacts 55+ game moves into 1-2 lines ONLY on active game surfaces', () => {
  assert.equal(typeof formatGameplayLedgerSummary, 'function');

  // 1. P1: Ordinary non-game form page — even with fixes.gamePlay: true — returns '' and leaves form ledger byte-identical
  const formControls = [
    { n: 0, kind: 'page', name: 'Order Form' },
    { n: 1, kind: 'text field', name: 'Name', value: 'Ada', now: 'Ada' },
    { n: 2, kind: 'text field', name: 'City', value: 'Paris', now: 'Paris' },
  ];
  const formSteps = [
    { said: 'type "Ada" into text field "Name"', result: 'text field "Name" now says "Ada"' },
    { said: 'type "Paris" into text field "City"', result: 'text field "City" now says "Paris"' },
  ];
  const trackerAllOnNonGame = createGameplayTracker({ fixes: { gamePlay: true } });
  const formJobWithGamePlayFlag = Object.assign([...formSteps], {
    gameplay: trackerAllOnNonGame,
    controls: formControls,
  });
  assert.equal(formatGameplayLedgerSummary(formJobWithGamePlayFlag, formControls), '');
  assert.equal(
    buildTurnStateLedger(formJobWithGamePlayFlag, formControls),
    buildTurnStateLedger(formSteps, formControls),
    'P1: non-game form ledger must stay 100% byte-identical when gamePlay is true',
  );

  // 2. Active game surface with 60 non-commit moves rolls up into a bounded 1-2 line summary
  const gameControls = [
    { n: 0, kind: 'page', name: '2048', gameHud: ['SCORE: 128', 'BEST: 256'] },
    { n: 1, kind: 'board', name: '4x4 grid', w: 320, h: 320 },
  ];
  const trackerActive = createGameplayTracker({ fixes: { gamePlay: true } });
  const sample = {
    active: true,
    boardSig: '2|4|8|16',
    boardLines: ['2 4 8 16'],
    gameHud: ['SCORE: 128', 'BEST: 256', 'secret@example.com'],
    luma16x16: Array.from({ length: 256 }, (_, i) => (i * 7) % 255),
    uniformReadback: false,
  };
  const rec = trackerActive.recordObservation({ sample, controls: gameControls });
  trackerActive.resolveStepOutcome({ do: 'key', key: 'ArrowRight' }, { result: 'nothing changed' }, sample, sample);
  const recAfterBlock = trackerActive.recordObservation({ sample, controls: gameControls });

  const dirs = ['ArrowDown', 'ArrowLeft', 'ArrowRight', 'ArrowUp'];
  const past60 = Array.from({ length: 60 }, (_, idx) => ({
    said: `press ${dirs[idx % dirs.length]}`,
    result: `moved tile #${idx + 1}`,
  }));
  const gameJob = Object.assign([...past60], {
    past: past60,
    turnSince: 0,
    gameplay: trackerActive,
    controls: gameControls,
    gameSample: sample,
    gameState: recAfterBlock.gameState,
  });

  const summary = formatGameplayLedgerSummary(gameJob, gameControls);
  assert.ok(summary.startsWith('Turn ledger:'), `expected Turn ledger prefix, got: ${summary}`);
  assert.ok(summary.includes('moves=60'), `expected moves=60 in: ${summary}`);
  assert.ok(summary.includes('SCORE: 128'), `expected HUD score in: ${summary}`);
  assert.ok(!summary.includes('secret@example.com'), 'must drop/redact email-like HUD entries');
  assert.ok(summary.includes('key:ArrowRight'), `expected blockedOnCurrentState in: ${summary}`);
  assert.equal(summary.includes('(') || summary.includes(')'), false, 'must keep 0 parentheses');
  assert.ok(summary.split('\n').length <= 2, 'must stay bounded within 1-2 lines');
  assert.ok(summary.length <= 240, `must stay compact (got ${summary.length} chars)`);

  // buildTurnStateLedger & applyTurnStateLedger emit the compact rollup for active game jobs
  assert.equal(buildTurnStateLedger(gameJob, gameControls), summary);
  const told = [{ said: 'press ArrowDown', result: 'board updated' }];
  applyTurnStateLedger(told, gameJob, gameControls);
  assert.ok(told[0].result.includes('moves=60'));
  assert.ok(rec.gameState.active);
});
