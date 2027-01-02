// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';
import { resolveSubjectQuantity } from '../../../apps/vlive/web/lib/identity_scope.mjs';
import { compareFieldValues, evaluatePlausibleCap } from '../../../apps/vlive/web/lib/value_semantics.mjs';
import { actionsAreConsensusEqual } from '../../../apps/vlive/web/models/verifier_envelope.mjs';
import { authorizeOperation, createExecutionGraph } from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { job as jobTask } from '../../../apps/vlive/web/tasks/job/task.mjs';

const consensusMod = await import('../../../apps/vlive/web/models/ir_consensus.mjs').catch(() => null);
const irMod = await import('../../../apps/vlive/web/models/ir.mjs').catch(() => null);
const universalMod = await import('../../../apps/vlive/web/tasks/job/universal_intent.mjs').catch(() => null);
const constraintsMod = await import('../../../apps/vlive/web/tasks/job/intent_constraints.mjs').catch(() => null);

const baseTurnIntent = (extra = {}) => ({
  turn_act: 'task',
  expects_answer: false,
  authorized_commit: 'cart_or_draft',
  withholds_commit: false,
  authorized_delete: false,
  references_prior_turn: false,
  goal_kind: 'prepare_or_cart',
  requirements: [],
  uncertain: false,
  ...extra,
});

const makeTileControls = () => [
  { id: 0, n: 0, kind: 'page', name: 'Board', url: 'https://board.example/play' },
  { id: 'c_red', n: 1, tag: 'A', kind: 'button', name: 'Red', of: '', x: 100, y: 120, w: 64, h: 36 },
  { id: 'c_blue', n: 2, tag: 'B', kind: 'button', name: 'Blue', of: '', x: 220, y: 120, w: 64, h: 36 },
];

test('1. reference_bound_quantities: preserves per-reference quantity across schema, normalizer, parser, and execution', async () => {
  const redBlueControls = makeTileControls();
  if (universalMod && constraintsMod) {
    const refProps = universalMod.EXTENDED_TURN_INTENT_SCHEMA.properties.references.items.properties;
    assert.equal(refProps.quantity?.type, 'integer');
    assert.equal(refProps.quantity?.minimum, 1);
    assert.deepEqual(refProps.quantitySource?.enum, ['explicit_structured', 'default_cap_one']);

    const normRef = constraintsMod.normalizeTypedReference({
      refId: 'r_red', kind: 'entity', scope: 'target_surface', hint: 'Red',
      quantity: 2, quantitySource: 'explicit_structured', anchorId: 'c_red',
    });
    assert.equal(normRef.quantity, 2);
    assert.equal(normRef.quantitySource, 'explicit_structured');

    for (const [label, redQty, blueQty] of [['Red 2, Blue 1', 2, 1], ['Red 1, Blue 2', 1, 2]]) {
      const counts = { 1: 0, 2: 0 };
      const screen = {
        envInstanceId: 'web:q', surfaceKey: 'tab:q', docGeneration: 1, coverage: 'full',
        controls: redBlueControls, cells: [], notices: [],
        heard() {}, async look() { return { controls: this.controls }; }, shown: () => '',
        async take(step) {
          counts[step.on] = (counts[step.on] ?? 0) + 1;
          return { result: `clicked ${step.on}`, over: false };
        },
      };
      const intentJson = JSON.stringify(baseTurnIntent({
        utterance: label, language: 'en', requested_quantity: 3,
        references: [
          { refId: 'r_red', kind: 'entity', scope: 'target_surface', hint: 'Red', quantity: redQty, quantitySource: 'explicit_structured' },
          { refId: 'r_blue', kind: 'entity', scope: 'target_surface', hint: 'Blue', quantity: blueQty, quantitySource: 'explicit_structured' },
        ],
        constraints: [],
      }));
      const steps = [
        '{"do":"click","on":"A"}',
        '{"do":"click","on":"A"}',
        '{"do":"click","on":"B"}',
        '{"do":"click","on":"B"}',
        '{"do":"done"}',
      ];
      const agent = new Agent({
        screen,
        task: { ...jobTask, fixes: { ...jobTask.fixes, pairs: false, careful: false, sure: false, doneCheck: false, talk: false, universalIntent: true } },
        recorded: () => [], send() {}, note() {}, end() {},
        ask: async (parts) => {
          const schemaName = parts?.response_format?.json_schema?.name;
          if (schemaName === 'turn_intent') return intentJson;
          if (schemaName === 'control_risk') return '{"risk":"cart_or_draft"}';
          return steps.shift() ?? '{"do":"done"}';
        },
      });
      await agent.typed(label);
      assert.equal(counts[1], redQty, `${label}: Red dispatches must match structured Red quantity`);
      assert.equal(counts[2], blueQty, `${label}: Blue dispatches must match structured Blue quantity`);
    }
  } else {
    const intent = {
      references: [
        { refId: 'r_red', hint: 'Red', quantity: 2, quantitySource: 'explicit_structured' },
        { refId: 'r_blue', hint: 'Blue', quantity: 1, quantitySource: 'explicit_structured' },
      ],
    };
    assert.equal(resolveSubjectQuantity(intent, redBlueControls[1]).quantity, 2);
    assert.equal(resolveSubjectQuantity(intent, redBlueControls[2]).quantity, 1);
  }
});

test('2. alias_conflict_and_unbound_multi_target_cap: holds conflicting aliases on one subject and caps unbound multi-ref totals at 1', () => {
  const graph = createExecutionGraph();
  const obs = graph.appendObservation({
    envInstanceId: 'web:q', surfaceKey: 'tab:q', docGeneration: 1, coverage: 'full',
    controls: makeTileControls(),
  });
  // Two distinct reference IDs binding the same control c_red ("Red" and anchorId "c_red") -> aliasConflict -> held!
  const conflictIntent = graph.appendIntent({
    turnId: 't_alias',
    rawUtterance: 'Click Red twice and the first tile twice',
    references: [
      { refId: 'r_1', kind: 'entity', scope: 'target_surface', hint: 'Red', quantity: 2, quantitySource: 'explicit_structured' },
      { refId: 'r_2', kind: 'entity', scope: 'target_surface', hint: 'First tile', anchorId: 'c_red', quantity: 2, quantitySource: 'explicit_structured' },
    ],
  });
  const prop1 = graph.appendProposal({ turnId: 't_alias', intentId: conflictIntent.intentId, sourceObsId: obs.obsId, proposedStep: { do: 'click', on: 'A' }, said: 'click button "Red"' });
  const dec1 = authorizeOperation({ proposal: prop1, intent: conflictIntent, observation: obs, graph });
  assert.equal(dec1.verdict, 'held');
  assert.equal(dec1.reason, 'ambiguous_subject_quantity');

  // Unbound requestedQuantity: 3 across multiple targets without per-reference quantity -> capped at 1 per target!
  const graph2 = createExecutionGraph();
  const obs2 = graph2.appendObservation({ envInstanceId: 'web:q', surfaceKey: 'tab:q', docGeneration: 1, coverage: 'full', controls: makeTileControls() });
  const unboundIntent = graph2.appendIntent({
    turnId: 't_unbound',
    rawUtterance: 'Select Red and Blue',
    requestedQuantity: 3,
    references: [
      { refId: 'r_red', kind: 'entity', scope: 'target_surface', hint: 'Red' },
      { refId: 'r_blue', kind: 'entity', scope: 'target_surface', hint: 'Blue' },
    ],
  });
  const pFirst = graph2.appendProposal({ turnId: 't_unbound', intentId: unboundIntent.intentId, sourceObsId: obs2.obsId, proposedStep: { do: 'click', on: 'A' }, said: 'click button "Red"' });
  const resFirst = graph2.authorizeAndReserveDispatch({ proposal: pFirst, intent: unboundIntent, observation: obs2 });
  assert.equal(resFirst.decision.verdict, 'authorized');
  const pSecond = graph2.appendProposal({ turnId: 't_unbound', intentId: unboundIntent.intentId, sourceObsId: obs2.obsId, proposedStep: { do: 'click', on: 'A' }, said: 'click button "Red"' });
  const resSecond = graph2.authorizeAndReserveDispatch({ proposal: pSecond, intent: unboundIntent, observation: obs2 });
  assert.equal(resSecond.decision.verdict, 'refused');
  assert.equal(resSecond.decision.reason, 'duplicate_operation');
});

test('3. numeric_traps_and_multilingual_quantities: $2, SKU 2, 2 L, aisle 2, Russian, and Arabic default to 1 without structured count and honor structured count 2', async () => {
  const controls = [
    { id: 0, n: 0, kind: 'page', name: 'Catalog', url: 'https://shop.example/items' },
    { id: 'add_btn', n: 1, tag: 'A', kind: 'button', name: 'Add item', of: '', x: 120, y: 140, w: 80, h: 36 },
  ];
  for (const phrase of [
    'Add the $2 item',
    'Add product SKU 2',
    'Add the 2 L bottle',
    'Add the blue item from aisle 2',
    'Добавь два товара',
    'أضف عنصرين',
  ]) {
    let clicks = 0;
    const screen = {
      envInstanceId: 'web:s', surfaceKey: 'tab:s', docGeneration: 1, coverage: 'full',
      controls, cells: [], notices: [],
      heard() {}, async look() { return { controls: this.controls }; }, shown: () => '',
      async take() { clicks += 1; return { result: 'added', over: false }; },
    };
    const steps = ['{"do":"click","on":"A"}', '{"do":"click","on":"A"}', '{"do":"done"}'];
    const agent = new Agent({
      screen,
      task: { ...jobTask, fixes: { ...jobTask.fixes, pairs: false, sure: false, doneCheck: false, talk: false, universalIntent: false } },
      recorded: () => [], send() {}, note() {}, end() {},
      ask: async () => steps.shift() ?? '{"do":"done"}',
    });
    await agent.typed(phrase);
    assert.equal(clicks, 1, `Unstructured utterance "${phrase}" must never scrape repeat authority > 1`);
  }

  if (universalMod) {
    for (const [phrase, lang] of [['Добавь два товара', 'ru'], ['أضف عنصرين', 'ar']]) {
      let clicks = 0;
      const screen = {
        envInstanceId: 'web:s', surfaceKey: 'tab:s', docGeneration: 1, coverage: 'full',
        controls, cells: [], notices: [],
        heard() {}, async look() { return { controls: this.controls }; }, shown: () => '',
        async take() { clicks += 1; return { result: 'added', over: false }; },
      };
      const intentJson = JSON.stringify(baseTurnIntent({
        utterance: phrase, language: lang, requested_quantity: 2,
        references: [{ refId: 'r_item', kind: 'entity', scope: 'target_surface', hint: 'Add item', quantity: 2, quantitySource: 'explicit_structured' }],
        constraints: [],
      }));
      const steps = [
        '{"do":"click","on":"A"}',
        '{"do":"click","on":"A"}',
        '{"do":"click","on":"A"}',
        '{"do":"done"}',
      ];
      const agent = new Agent({
        screen,
        task: { ...jobTask, fixes: { ...jobTask.fixes, pairs: false, careful: false, sure: false, doneCheck: false, talk: false, universalIntent: true } },
        recorded: () => [], send() {}, note() {}, end() {},
        ask: async (parts) => {
          const schemaName = parts?.response_format?.json_schema?.name;
          if (schemaName === 'turn_intent') return intentJson;
          if (schemaName === 'control_risk') return '{"risk":"cart_or_draft"}';
          return steps.shift() ?? '{"do":"done"}';
        },
      });
      await agent.typed(phrase);
      assert.equal(clicks, 2, `Structured quantity 2 for "${phrase}" must authorize exactly 2 dispatches`);
    }
  }
});

test('4. plausible_number_caps_and_nfc_vs_folded_text: 1.200 rejects cap 1, holds cap 60, allows cap 5000, and separates eq from contains through careful checkBeforeDone', async () => {
  assert.equal(evaluatePlausibleCap('1.200', 1, 'lte'), 'reject');
  assert.equal(evaluatePlausibleCap('1.200', 60, 'lte'), 'hold');
  assert.equal(evaluatePlausibleCap('1.200', 5000, 'lte'), 'allow');
  assert.equal(compareFieldValues('Cafe\u0301', 'Café', { kind: 'text', operator: 'eq' }), true);
  assert.equal(compareFieldValues('Café', 'cafe', { kind: 'text', operator: 'eq' }), false);
  assert.equal(compareFieldValues('Café Central', 'cafe', { kind: 'text', operator: 'contains' }), true);
  if (irMod) {
    assert.equal(irMod.checkControlSatisfiesConstraint({ kind: 'text field', name: 'Price', value: '1.200 €' }, { kind: 'number', operator: 'lte', maxValue: 60 }).satisfied, false);
    assert.equal(irMod.checkControlSatisfiesConstraint({ kind: 'text field', name: 'Price', value: '1,25' }, { kind: 'number', operator: 'lte', maxValue: 60 }).satisfied, true);
  }

  if (universalMod) {
    const { checkBeforeDone } = await import('../../../apps/vlive/web/tasks/job/careful/index.mjs');
    for (const [field, actual, value, operator, expectedOk] of [
      ['Reference', 'ABx7', 'abx7', 'eq', false],
      ['Reference', 'ABx7', 'ABx7', 'eq', true],
      ['To', 'Müller', 'Muller', 'eq', false],
      ['To', 'Müller', 'Mu\u0308ller', 'eq', true],
      ['Reference', 'A B', 'A  B', 'eq', false],
      ['Price', '1.200 €', 60, 'lte', false],
      ['Price', '1.200,00 €', 60, 'lte', false],
      ['Price', '1,200.00', 60, 'lte', false],
      ['Price', '1,25', 60, 'lte', true],
      ['Price', '1.200', 1.2, 'eq', false],
      ['Price', 'EUR 1.200', 1200, 'eq', false],
    ]) {
      const control = { kind: 'text field', name: field, value: actual, now: actual, n: 1, id: 101, tag: 'A' };
      const c = universalMod.normalizeTypedConstraint({ kind: field === 'Price' ? 'number' : 'text', operator, field, value });
      const res = universalMod.evaluateTypedConstraint(c, { control });
      const wrapper = checkBeforeDone({ typed: `Update ${field}`, turnIntent: { constraints: [c] }, past: [] }, [control]);
      assert.equal(res.satisfied, expectedOk, `evaluateTypedConstraint(${field}, ${actual}, ${value}, ${operator})`);
      assert.equal(wrapper === null, expectedOk, `checkBeforeDone(${field}, ${actual}, ${value}, ${operator}) -> ${wrapper}`);
    }
  }
});

test('5. council_burst_and_chord_invariance: conflicting burst substeps yield consensus false and pick an order-invariant winner', () => {
  const leftPlan = { op: 'key', key: 'Space', burst: [{ op: 'key', key: 'ArrowLeft' }] };
  const rightPlan = { op: 'key', key: 'Space', burst: [{ op: 'key', key: 'ArrowRight' }] };
  assert.equal(actionsAreConsensusEqual(leftPlan, rightPlan), false);
  assert.equal(actionsAreConsensusEqual({ op: 'key', key: 'Ctrl+Shift+Z' }, { op: 'key', key: 'shift+control+z' }), true);

  if (consensusMod && irMod) {
    const ir = irMod.asObservation({ jobText: 'Move', fixes: { gamePlay: true }, gameState: { active: true, tempo: 'real_time' } });
    const pLeft = irMod.asPlan(leftPlan);
    const pRight = irMod.asPlan(rightPlan);
    const forward = consensusMod.rankCouncilPlans([pLeft, pRight], ir);
    const reverse = consensusMod.rankCouncilPlans([pRight, pLeft], ir);
    assert.equal(forward.consensus, false, 'Space+[ArrowLeft] vs Space+[ArrowRight] must not claim consensus');
    assert.equal(reverse.consensus, false);
    assert.equal(forward.burst?.[0]?.key, reverse.burst?.[0]?.key, 'Tie-break winner must be independent of proposal order');

    for (const [a, b] of [['-5', '5'], ['A1b', 'a1B'], ['Code  Test', 'Code Test'], ['line\nB', 'line B']]) {
      const plans = [irMod.asPlan({ op: 'type', targetId: 1, text: a }), irMod.asPlan({ op: 'type', targetId: 1, text: b })];
      const r1 = consensusMod.rankCouncilPlans(plans, ir);
      const r2 = consensusMod.rankCouncilPlans([...plans].reverse(), ir);
      assert.equal(r1.consensus, false);
      assert.equal(r1.text, r2.text);
    }
  }
});
