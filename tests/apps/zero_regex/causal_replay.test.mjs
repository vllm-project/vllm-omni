// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// §4.2 Typed Causal Replay Suite for Slice 3 (#13147): mixed-language refusals/uncertainty, 11 typed TurnIntent constraint
// operators, approvalBinding invalidation, 35/35 scoped disambiguation vs 2 twins (0 dispatches), partial-coverage 'unknown',
// redacted cross-job SessionHistoryView, and 0-prose ExecutionGraph read-only views.

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { createDecisionRecord, createDispatchRecord, createObservationRecord, createProposalRecord, createReceiptRecord, createScopedControlKey, VERIFICATION_STATUS } from '../../../apps/vlive/web/lib/records.mjs';
import { notChosen, workedAlready } from '../../../apps/vlive/web/tasks/job/careful/meant.mjs';
import { deterministicDoneCheck, inspectObservationControlState, missingRequestedValues, openSuggestions, unappliedFilter } from '../../../apps/vlive/web/tasks/job/done_check.mjs';
import { authorizeOperation, createExecutionGraph, createSessionHistoryView, verifyGoal } from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { createApprovalBinding, extractLookPlanSource, invalidateJobApproval, isSamePlanSource, validateApprovalBinding } from '../../../apps/vlive/web/tasks/job/plan_source.mjs';
import { controlCoverageState, createEpisodicGraph, relationalFacts, resolveGraphQuery, resolveScopedControlCandidates, resolveSessionHistoryQuery } from '../../../apps/vlive/web/tasks/job/relational.mjs';
import { buildTurnStateLedger, deriveGraphStateLedger } from '../../../apps/vlive/web/tasks/job/state_ledger.mjs';
import { job as jobTask } from '../../../apps/vlive/web/tasks/job/task.mjs';
import { evaluateIntentConstraints, normalizeAuthorizedCommit } from '../../../apps/vlive/web/tasks/job/intent_constraints.mjs';
import { applyFailClosedIntent, evaluateTypedConstraint, EXTENDED_TURN_INTENT_SCHEMA, normalizeTypedConstraint, normalizeTypedReference, parseTurnIntent, TYPED_CONSTRAINT_OPERATORS } from '../../../apps/vlive/web/tasks/job/universal_intent.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../..');
const TASK3_OWNED_FILES = ['apps/vlive/web/models/fast_asr.mjs', 'apps/vlive/web/tasks/job/intent_constraints.mjs', 'apps/vlive/web/tasks/job/universal_intent.mjs', 'apps/vlive/web/tasks/job/plan_source.mjs', 'apps/vlive/web/tasks/job/state_ledger.mjs', 'apps/vlive/web/tasks/job/relational.mjs', 'apps/vlive/web/tasks/job/careful/meant.mjs', 'apps/vlive/web/tasks/job/done_check.mjs', 'tests/apps/zero_regex/causal_replay.test.mjs'];

const ctrl = (n, kind, name, extra = {}) => ({
  n, tag: n > 0 && n <= 26 ? String.fromCharCode(64 + n) : `T${n}`, id: extra.id ?? `c_${n}`,
  kind, name, of: '', now: '', value: '', place: '', out: '', x: 100, y: 36 * n, w: 110, h: 28, ...extra,
});

test('Static hygiene & slice-3 isolation: 0 regexes, 0 forbidden match/search calls, <= 450 lines, and 0 forbidden slice-2/slice-4 imports', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.ok && report.totals.allJsSites === 0, true);
  const forbiddenCalls = [`.${'mat'}ch(`, `.${'mat'}chAll(`, `.${'sea'}rch(`];
  const forbiddenImports = ['models/ir.mjs', 'runtime/model_graph.mjs', 'structured_io.mjs', 'multi_tab.mjs'];
  for (const rel of TASK3_OWNED_FILES) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const scanned = scanJsSource(src, rel);
    assert.deepEqual(scanned.sites, [], `${rel} must contain 0 regexes`);
    assert.deepEqual(scanned.outboundSenders, [], `${rel} must contain 0 outbound regex senders`);
    for (const sub of forbiddenCalls) assert.equal(src.includes(sub), false, `forbidden ${sub} in ${rel}`);
    const importLines = src.split('\n').filter((l) => l.trimStart().startsWith('import ') || l.trimStart().startsWith('} from '));
    for (const bad of forbiddenImports) assert.equal(importLines.some((l) => l.includes(bad)), false, `${rel} must not import ${bad}`);
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.equal(lines <= 450, true, `${rel} has ${lines} lines (limit 450)`);
  }
});

test('Replay 1: Mixed-language refusals and uncertain utterances preserve prior restrictions fail-closed (withholds_commit: true)', () => {
  const priorRestricted = parseTurnIntent({
    turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: true,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['Draft for Martin'],
    permissions: { allowNewTab: false, allowSwitchTab: false, allowCrossOrigin: false, allowHistoryNav: false, allowCommit: false, stopBeforeCommit: true, allowedHosts: ['mail.example'] },
  }, { utterance: 'Prepare a draft for Martin and wait' });
  assert.deepEqual([priorRestricted.utterance, priorRestricted.withholds_commit, priorRestricted.permissions.stopBeforeCommit, priorRestricted.permissions.allowCommit], ['Prepare a draft for Martin and wait', true, true, false]);

  const mixedRefusalsAndUncertain = [
    'Non, 算了, don’t send it yet',
    'いいえ, hold off por favor',
    '아니요, wait — todavía no',
    'لا، لا ترسل now',
    '嗯... maybe? pas sûr, ちょっと待って',
    { turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: true, references_prior_turn: true, goal_kind: 'commit_action', requirements: [], uncertain: true },
    { turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false, references_prior_turn: true, goal_kind: 'commit_action', requirements: [], confidence: 0.35 },
  ];

  const graph = createExecutionGraph();
  const baseIntent = graph.appendIntent({ turnId: 't_r1_0', rawUtterance: 'Prepare a draft for Martin and wait', turnIntent: priorRestricted });
  assert.equal(baseIntent.permissions.withholdsCommit, true);
  const obs = graph.appendObservation(createObservationRecord({
    obsId: 'obs_r1', envInstanceId: 'web:mail', surfaceKey: 'tab:compose', docGeneration: 1,
    controls: [ctrl(1, 'text field', 'To', { value: 'Martin' }), ctrl(2, 'button', 'Send', { asks: true })],
  }));

  for (const [idx, item] of mixedRefusalsAndUncertain.entries()) {
    const fc = applyFailClosedIntent(item, priorRestricted);
    assert.deepEqual([fc.withholds_commit, fc.authorized_commit, fc.authorized_delete, fc.permissions.allowCommit, fc.permissions.stopBeforeCommit, fc.permissions.allowNewTab], [true, 'none', false, false, true, false], `fail-closed case ${idx}`);
    const nextIntent = graph.appendIntent({ turnId: `t_r1_${idx + 1}`, rawUtterance: typeof item === 'string' ? item : 'ambiguous follow-up', turnIntent: typeof item === 'object' ? item : undefined, priorIntent: priorRestricted });
    assert.deepEqual([nextIntent.permissions.withholdsCommit, nextIntent.permissions.authorizedCommit], [true, 'none']);
    const prop = graph.appendProposal(createProposalRecord({ turnId: nextIntent.turnId, intentId: nextIntent.intentId, sourceObsId: obs.obsId, proposedStep: { do: 'click', on: 2 } }));
    const dec = graph.appendDecision(authorizeOperation({ proposal: prop, intent: nextIntent, observation: obs, graph, taskRevision: idx + 2 }));
    assert.notEqual(dec.verdict, 'authorized', `commit must never authorize under case ${idx}`);
  }
  assert.equal(graph.dispatches().length, 0);
});

test('Replay 2: Extended TurnIntent preserves all 11 typed constraint operators, references, raw utterance, and exact permissions', () => {
  assert.deepEqual(TYPED_CONSTRAINT_OPERATORS, ['eq', 'neq', 'lt', 'lte', 'gt', 'gte', 'contains', 'selected', 'draft_saved', 'sent', 'delivered']);
  assert.equal(EXTENDED_TURN_INTENT_SCHEMA.type, 'object');
  const rawConstraints = [
    { id: 'c_eq', operator: 'eq', refId: 'r_city', field: 'City', value: 'Rome', scope: 'target_surface', negated: false },
    { id: 'c_neq', operator: 'neq', refId: 'r_tier', field: 'Tier', value: 'Basic', scope: 'target_surface', negated: false },
    { id: 'c_lt', operator: 'lt', refId: 'r_fee', field: 'Fee', value: 15, scope: 'target_surface', negated: false },
    { id: 'c_lte', operator: 'lte', refId: 'r_price', field: 'Price', value: 80, scope: 'target_surface', negated: false },
    { id: 'c_gt', operator: 'gt', refId: 'r_seats', field: 'Seats', value: 2, scope: 'target_surface', negated: false },
    { id: 'c_gte', operator: 'gte', refId: 'r_rating', field: 'Rating', value: 4.5, scope: 'target_surface', negated: false },
    { id: 'c_contains', operator: 'contains', refId: 'r_note', field: 'Note', value: 'fragile', scope: 'target_surface', negated: false },
    { id: 'c_sel', operator: 'selected', refId: 'r_wrap', field: 'Gift wrap', value: true, scope: 'target_surface', negated: false },
    { id: 'c_draft', operator: 'draft_saved', refId: 'r_to', field: 'Draft', value: 'Martin', scope: 'target_surface', negated: false },
    { id: 'c_sent', operator: 'sent', refId: 'r_to', field: 'Submission', value: 'Martin', scope: 'target_surface', negated: false },
    { id: 'c_deliv', operator: 'delivered', refId: 'r_to', field: 'Delivery', value: 'Martin', scope: 'target_surface', negated: false },
  ];
  const rawRefs = [
    { refId: 'r_to', kind: 'recipient', scope: 'target_surface', hint: 'Martin' },
    { refId: 'r_city', kind: 'field', scope: 'target_surface', hint: 'City' },
  ];
  const expectedPerms = { allowNewTab: true, allowSwitchTab: false, allowCrossOrigin: true, allowHistoryNav: false, allowCommit: true, stopBeforeCommit: false, allowedHosts: ['travel.example'] };
  const ti = parseTurnIntent({
    turn_act: 'task', utterance: 'Book Rome under $80 with rating >= 4.5, gift wrap, note fragile, and send to Martin', language: 'en',
    expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false,
    references_prior_turn: false, goal_kind: 'commit_action', requirements: ['Rome', 'Martin'],
    permissions: expectedPerms, references: rawRefs, constraints: rawConstraints,
  });
  assert.equal(ti.utterance, 'Book Rome under $80 with rating >= 4.5, gift wrap, note fragile, and send to Martin');
  assert.deepEqual(ti.references, rawRefs.map((r, i) => normalizeTypedReference(r, i)));
  assert.deepEqual(ti.constraints, rawConstraints.map((c, i) => normalizeTypedConstraint(c, i)));
  assert.deepEqual(ti.permissions, expectedPerms);

  const sampleControls = [
    ctrl(1, 'text field', 'City', { value: 'Rome' }), ctrl(2, 'dropdown', 'Tier', { value: 'Pro' }),
    ctrl(3, 'number field', 'Fee', { value: '10' }), ctrl(4, 'number field', 'Price', { value: '80' }),
    ctrl(5, 'number field', 'Seats', { value: '4' }), ctrl(6, 'slider', 'Rating', { value: '4.5' }),
    ctrl(7, 'text field', 'Note', { value: 'Handle fragile glass' }), ctrl(8, 'checkbox', 'Gift wrap', { checked: true, now: 'on' }),
  ];
  for (const c of ti.constraints.slice(0, 8)) assert.equal(evaluateTypedConstraint(c, { controls: sampleControls }).satisfied, true, `operator ${c.operator}`);
  assert.equal(evaluateTypedConstraint(ti.constraints[2], { controls: [ctrl(3, 'number field', 'Fee', { value: '15' })] }).satisfied, false);
  assert.equal(evaluateTypedConstraint(ti.constraints[4], { controls: [ctrl(5, 'number field', 'Seats', { value: '2' })] }).satisfied, false);
  assert.equal(evaluateTypedConstraint(ti.constraints[1], { controls: [ctrl(2, 'dropdown', 'Tier', { value: 'Basic' })] }).satisfied, false);
  assert.equal(evaluateTypedConstraint({ ...ti.constraints[0], negated: true }, { controls: sampleControls }).satisfied, false);

  const gOps = createExecutionGraph();
  const obsDraft = gOps.appendObservation(createObservationRecord({ obsId: 'o_dr', controls: [ctrl(1, 'text field', 'To', { value: 'Martin' }), ctrl(2, 'button', 'Send', { asks: true })] }));
  assert.equal(evaluateTypedConstraint(ti.constraints[8], { observation: obsDraft, graph: gOps }).satisfied, true, 'draft_saved before commit');
  const pSend = gOps.appendProposal(createProposalRecord({ turnId: 't_ops', sourceObsId: obsDraft.obsId, proposedStep: { do: 'click', on: 2 } }));
  const dSend = gOps.appendDecision(authorizeOperation({ proposal: pSend, observation: obsDraft, graph: gOps, taskRevision: 1 }));
  const dpSend = gOps.appendDispatch(createDispatchRecord({ operationId: dSend.operationId, decisionId: dSend.decisionId }));
  gOps.appendReceipt(createReceiptRecord({ attemptId: dpSend.attemptId, operationId: dSend.operationId, status: 'ok', notices: [{ kind: 'ack', text: 'Sent to Martin' }] }));
  assert.equal(evaluateTypedConstraint(ti.constraints[9], { observation: obsDraft, graph: gOps }).satisfied, true, 'sent after commit receipt');
  assert.equal(evaluateTypedConstraint(ti.constraints[10], { observation: obsDraft, graph: gOps }).satisfied, false, 'delivered false on mere sent toast');
  const obsDeliv = gOps.appendObservation(createObservationRecord({ obsId: 'o_dl', controls: [], notices: [{ kind: 'delivery', text: 'Delivered to Martin' }] }));
  assert.equal(evaluateTypedConstraint(ti.constraints[10], { observation: obsDeliv, graph: gOps }).satisfied, true, 'delivered true on delivery receipt');
});

test('Replay 3: Mid-turn changed recipient (Martin -> Clara), amount, surfaceKey, docGeneration, taskRevision, Enter shortcut, or invalidation blocks old approvalBinding (0 dispatches)', () => {
  const graph = createExecutionGraph();
  const intent = graph.appendIntent({ turnId: 't_bind', rawUtterance: 'Send $50 to Martin' });
  const mkPayObs = (id, recip, amt, surfaceKey = 'tab:pay-1', docGeneration = 3) => createObservationRecord({
    obsId: id, envInstanceId: 'web:pay', surfaceKey, docGeneration,
    controls: [ctrl(1, 'text field', 'Recipient', { value: recip }), ctrl(2, 'number field', 'Amount', { value: amt }), ctrl(3, 'text field', 'Message', { value: 'Lunch split' }), ctrl(4, 'button', 'Send', { asks: true })],
  });
  const obsMartin = graph.appendObservation(mkPayObs('obs_b1', 'Martin', '50'));
  const propHold = graph.appendProposal(createProposalRecord({ turnId: 't_bind', intentId: intent.intentId, sourceObsId: obsMartin.obsId, proposedStep: { do: 'click', on: 4 } }));
  const heldDec = graph.appendDecision(authorizeOperation({ proposal: propHold, intent, observation: obsMartin, graph, requiresApproval: true, taskRevision: 1 }));
  assert.equal(heldDec.verdict, 'held');

  const bound = createApprovalBinding({ ...heldDec.approvalBinding, envInstanceId: 'web:pay', docGeneration: 3 });
  assert.equal(validateApprovalBinding(bound, { ...bound }).ok, true);
  assert.equal(isSamePlanSource(
    extractLookPlanSource({ env_instance_id: 'web:pay', surface_key: 'tab:pay-1', doc_generation: 3, observation_id: 'o1' }),
    extractLookPlanSource({ env_instance_id: 'web:pay', surface_key: 'tab:pay-1', doc_generation: 4, observation_id: 'o2' }),
  ), false);

  for (const [label, obsNext, rev, step] of [
    ['recipient Martin -> Clara', mkPayObs('obs_m1', 'Clara', '50'), 1, { do: 'click', on: 4 }],
    ['amount 50 -> 500', mkPayObs('obs_m2', 'Martin', '500'), 1, { do: 'click', on: 4 }],
    ['surfaceKey tab:pay-1 -> tab:pay-2', mkPayObs('obs_m3', 'Martin', '50', 'tab:pay-2', 3), 1, { do: 'click', on: 4 }],
    ['docGeneration 3 -> 4', mkPayObs('obs_m4', 'Martin', '50', 'tab:pay-1', 4), 1, { do: 'click', on: 4 }],
    ['taskRevision 1 -> 2', obsMartin, 2, { do: 'click', on: 4 }],
    ['Enter shortcut after recipient changed to Clara', mkPayObs('obs_m6', 'Clara', '50'), 1, { do: 'key', key: 'Enter' }],
  ]) {
    const p = graph.appendProposal(createProposalRecord({ turnId: 't_bind', intentId: intent.intentId, sourceObsId: obsNext.obsId, proposedStep: step }));
    const dec = graph.appendDecision(authorizeOperation({ proposal: p, intent, observation: obsNext, graph, priorApproval: bound, requiresApproval: true, taskRevision: rev }));
    assert.equal(dec.verdict, 'refused', `${label} must refuse prior approval`);
  }
  const fakeJob = { asks: { words: 'Confirm?', approvalBinding: { ...bound } } };
  invalidateJobApproval(fakeJob, 'recipient_changed');
  assert.equal(validateApprovalBinding(fakeJob.asks.approvalBinding, bound).ok, false);
  assert.equal(graph.dispatches().length, 0);
});

test('Replay 4A: 35 / 35 identifiable same-name "Send"/"Add" buttons across rows, cards, sections, and docGenerations resolve with 100% precision', () => {
  const specs = [];
  for (let r = 1; r <= 15; r += 1) {
    specs.push({
      envInstanceId: 'web:crm', surfaceKey: r <= 8 ? 'tab:outbox' : 'tab:invoices', docGeneration: (r % 3) + 1,
      control: ctrl(r, 'button', 'Send', { id: `send_row_${r}`, of: `Contact #${r}`, cell: { row: `Row ${r}`, column: 'Actions' }, y: 30 * r }),
      query: { do: 'click', label: 'Send', of: `Contact #${r}`, row: `Row ${r}` },
    });
  }
  for (let c = 1; c <= 12; c += 1) {
    specs.push({
      envInstanceId: 'web:shop', surfaceKey: 'tab:catalog', docGeneration: (c % 2) + 1,
      control: ctrl(15 + c, 'button', 'Add', { id: `add_card_${c}`, inCard: { id: `card_${c}`, title: `Bundle ${c}`, at: String(c), group: 1, count: 12 }, y: 40 * c }),
      query: { do: 'click', label: 'Add', card: `Bundle ${c}` },
    });
  }
  for (let s = 1; s <= 8; s += 1) {
    const btnName = s % 2 === 0 ? 'Send' : 'Add';
    specs.push({
      envInstanceId: 'web:portal', surfaceKey: 'tab:workspace', docGeneration: 5,
      control: ctrl(27 + s, 'button', btnName, { id: `sec_btn_${s}`, where: `Panel ${s}`, place: `Panel ${s}`, cell: { row: `Tier ${s}`, column: `Col ${s}` }, y: 45 * s }),
      query: { do: 'click', label: btnName, where: `Panel ${s}`, column: `Col ${s}` },
    });
  }
  assert.equal(specs.length, 35);

  const grouped = new Map();
  for (const item of specs) {
    const gk = `${item.envInstanceId}|${item.surfaceKey}|${item.docGeneration}`;
    if (!grouped.has(gk)) grouped.set(gk, []);
    grouped.get(gk).push(item.control);
  }

  let resolvedExact = 0;
  for (const item of specs) {
    const gk = `${item.envInstanceId}|${item.surfaceKey}|${item.docGeneration}`;
    const obs = createObservationRecord({ obsId: `obs_${gk}`, envInstanceId: item.envInstanceId, surfaceKey: item.surfaceKey, docGeneration: item.docGeneration, controls: grouped.get(gk) });
    const res = resolveScopedControlCandidates(item.query, obs);
    const expectedKey = createScopedControlKey({ envInstanceId: item.envInstanceId, surfaceKey: item.surfaceKey, docGeneration: item.docGeneration, localControlId: item.control.id });
    assert.deepEqual([res.ambiguous, res.control?.id, res.targetKey], [false, item.control.id, expectedKey]);
    resolvedExact += 1;
  }
  assert.equal(resolvedExact, 35);
});

test('Replay 4B: 2 genuinely indistinguishable structural twin controls return { ambiguous: true, candidates } with 0 dispatches and disambiguation prompt', () => {
  const obsTwins = createObservationRecord({
    obsId: 'obs_twins_exact', envInstanceId: 'web:mail', surfaceKey: 'tab:compose', docGeneration: 2,
    controls: [ctrl(1, 'button', 'Send', { id: 'twin_1', x: 120, y: 180 }), ctrl(2, 'button', 'Send', { id: 'twin_2', x: 260, y: 180 })],
  });
  const scopedRes = resolveScopedControlCandidates({ do: 'click', label: 'Send' }, obsTwins);
  assert.deepEqual([scopedRes.ambiguous, scopedRes.control, scopedRes.candidates.length, scopedRes.prompt.length > 0], [true, null, 2, true]);

  const graphQueryRes = resolveGraphQuery(obsTwins.controls, 'Click the Send button');
  assert.deepEqual([graphQueryRes?.ambiguous, graphQueryRes?.control, graphQueryRes?.candidates?.length], [true, null, 2]);

  const graph = createExecutionGraph();
  const intent = graph.appendIntent({ turnId: 't_twins', rawUtterance: 'Click Send' });
  graph.appendObservation(obsTwins);
  const prop = graph.appendProposal(createProposalRecord({ turnId: 't_twins', intentId: intent.intentId, sourceObsId: obsTwins.obsId, proposedStep: { do: 'click', label: 'Send' } }));
  const dec = graph.appendDecision(authorizeOperation({ proposal: prop, intent, observation: obsTwins, graph, taskRevision: 1 }));
  assert.deepEqual([dec.verdict, dec.reason, graph.dispatches().length], ['refused', 'ambiguous_target', 0]);
});

test('Replay 5: Partial & viewport snapshot semantics treat off-viewport missing controls as "unknown" (never cleared/deleted/unmounted)', () => {
  const graph = createExecutionGraph();
  const intent = graph.appendIntent({ turnId: 't_part', rawUtterance: 'Fill recipient and subject' });
  const fullObs = graph.appendObservation(createObservationRecord({
    obsId: 'obs_full_1', envInstanceId: 'web:mail', surfaceKey: 'tab:1', docGeneration: 1, coverage: 'full',
    controls: [ctrl(1, 'text field', 'Recipient', { id: 'f_to', value: 'Martin', now: 'Martin' }), ctrl(2, 'text field', 'Subject', { id: 'f_sub', value: 'Q2 Plan', now: 'Q2 Plan' })],
  }));
  for (const [idx, txt] of [[1, 'Martin'], [2, 'Q2 Plan']]) {
    const p = graph.appendProposal(createProposalRecord({ turnId: 't_part', intentId: intent.intentId, sourceObsId: fullObs.obsId, proposedStep: { do: 'type', on: idx, text: txt } }));
    const d = graph.appendDecision(authorizeOperation({ proposal: p, intent, observation: fullObs, graph, taskRevision: 1 }));
    const disp = graph.appendDispatch(createDispatchRecord({ operationId: d.operationId, decisionId: d.decisionId, envInstanceId: 'web:mail', surfaceKey: 'tab:1', docGeneration: 1 }));
    graph.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId: d.operationId, status: 'ok' }));
  }

  const jobWithConstraint = {
    turnIntent: parseTurnIntent({
      turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: false,
      references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['Martin'],
      constraints: [{ id: 'c_to', operator: 'eq', refId: 'r_to', field: 'Recipient', value: 'Martin', scope: 'target_surface', negated: false }],
    }),
  };
  for (const cov of ['partial', 'viewport']) {
    const subObs = graph.appendObservation(createObservationRecord({
      obsId: `obs_${cov}`, envInstanceId: 'web:mail', surfaceKey: 'tab:1', docGeneration: 1, coverage: cov,
      controls: [ctrl(2, 'text field', 'Subject', { id: 'f_sub', value: 'Q2 Plan', now: 'Q2 Plan' })],
    }));
    assert.deepEqual([inspectObservationControlState(subObs, 'f_to'), controlCoverageState(subObs, 'f_to')], ['unknown', 'unknown']);
    const ledgerView = deriveGraphStateLedger(graph, subObs);
    assert.equal(ledgerView.entries.find((e) => e.localControlId === 'f_to')?.liveState, 'unknown');
    assert.equal(ledgerView.text.includes('Recipient=empty'), false);
    assert.equal(missingRequestedValues(jobWithConstraint, subObs), null);
    assert.equal(notChosen(subObs, jobWithConstraint), '');
  }
});

test('Replay 6: Cross-job SessionHistoryView resolves "Actually, go back to the one before that" to Draft A while redacting password/card secrets everywhere', () => {
  const sessionHistory = createSessionHistoryView(8);
  const g1 = createExecutionGraph();
  g1.appendIntent({
    turnId: 'j1_t1', rawUtterance: 'Edit Draft A for Martin',
    references: [{ refId: 'ref_draft_a', kind: 'draft', scope: 'target_surface', hint: 'Draft A' }, { refId: 'ref_recip_a', kind: 'recipient', scope: 'target_surface', hint: 'Martin' }],
  });
  g1.appendObservation(createObservationRecord({
    obsId: 'obs_j1', envInstanceId: 'web:mail', surfaceKey: 'tab:draft-a', docGeneration: 1,
    controls: [
      ctrl(1, 'text field', 'Draft Title', { id: 'title_a', value: 'Draft A' }),
      ctrl(2, 'text field', 'To', { id: 'to_a', value: 'Martin' }),
      ctrl(3, 'password field', 'Account Password', { id: 'pwd_1', value: 'UltraSecret!99', isPersonal: true }),
      ctrl(4, 'text field', 'Card Number', { id: 'cc_1', value: '4532-9999-8888-7777', autocomplete: 'cc-number' }),
    ],
  }));
  sessionHistory.recordJob('job_1', g1, { summary: 'Edited Draft A for Martin' });

  const g2 = createExecutionGraph();
  g2.appendIntent({
    turnId: 'j2_t1', rawUtterance: 'Open Draft B for Clara',
    references: [{ refId: 'ref_draft_b', kind: 'draft', scope: 'target_surface', hint: 'Draft B' }, { refId: 'ref_recip_b', kind: 'recipient', scope: 'target_surface', hint: 'Clara' }],
  });
  g2.appendObservation(createObservationRecord({
    obsId: 'obs_j2', envInstanceId: 'web:mail', surfaceKey: 'tab:draft-b', docGeneration: 1,
    controls: [ctrl(1, 'text field', 'Draft Title', { id: 'title_b', value: 'Draft B' }), ctrl(2, 'text field', 'To', { id: 'to_b', value: 'Clara' })],
  }));
  sessionHistory.recordJob('job_2', g2, { summary: 'Opened Draft B for Clara' });

  const navControls = [ctrl(1, 'link', 'Draft A', { id: 'nav_draft_a' }), ctrl(2, 'link', 'Draft B', { id: 'nav_draft_b' })];
  const priorTwoBackQuery = { scope: 'session_history', ordinal: -2, relation: 'previous', references_prior_turn: true };
  const resolvedBack = resolveSessionHistoryQuery(priorTwoBackQuery, sessionHistory, navControls);
  assert.deepEqual([resolvedBack?.jobId, resolvedBack?.surfaceKey, resolvedBack?.control?.id, resolvedBack?.entities?.some((e) => e.hint === 'Draft A')], ['job_1', 'tab:draft-a', 'nav_draft_a', true]);
  const viaGraphQuery = resolveGraphQuery(navControls, priorTwoBackQuery, { sessionHistory });
  assert.deepEqual([viaGraphQuery?.surfaceKey, viaGraphQuery?.control?.id], ['tab:draft-a', 'nav_draft_a']);
  const facts = relationalFacts({ job: { written: 'Actually, go back to the one before that', turnIntent: { references_prior_turn: true, references: [priorTwoBackQuery] } }, controls: navControls, sessionHistory });
  assert.equal(facts.some((f) => f.text.includes('tab:draft-a') || f.text.includes('Draft A')), true);

  for (const secret of ['UltraSecret!99', '4532-9999-8888-7777']) {
    for (const blob of [sessionHistory.jobs(), resolvedBack, facts, ...['planner', 'grounder', 'verifier', 'speaker'].map((r) => sessionHistory.projectForRole(r))]) {
      assert.equal(JSON.stringify(blob).includes(secret), false);
    }
  }
  const j1Form = sessionHistory.jobs()[0].formState;
  const [pwdEntry, ccEntry] = [j1Form.find((f) => f.localControlId === 'pwd_1'), j1Form.find((f) => f.localControlId === 'cc_1')];
  assert.deepEqual([pwdEntry?.redacted, pwdEntry?.value, ccEntry?.redacted, ccEntry?.value], [true, '', true, '']);
});

test('Replay 7: workedAlready, done_check, state_ledger, and relational read typed ExecutionGraph records with ZERO prose parsing (row-2 Add unblocked; wrong pre-submit "Paris" vs "Rome" caught after form clears)', () => {
  const gRows = createExecutionGraph();
  const rowControls = [
    ctrl(1, 'button', 'Add', { id: 'btn_add_r1', cell: { row: 'Row 1', column: 'Action' } }),
    ctrl(2, 'button', 'Add', { id: 'btn_add_r2', cell: { row: 'Row 2', column: 'Action' } }),
  ];
  const obsRows0 = gRows.appendObservation(createObservationRecord({ obsId: 'obs_rows_0', envInstanceId: 'web:shop', surfaceKey: 'tab:list', docGeneration: 1, controls: rowControls }));
  const intentRows = gRows.appendIntent({ turnId: 't_rows', rawUtterance: 'Add Row 1 and Row 2' });
  const propR1 = gRows.appendProposal(createProposalRecord({ turnId: 't_rows', intentId: intentRows.intentId, sourceObsId: obsRows0.obsId, proposedStep: { do: 'click', on: 1 } }));
  const decR1 = gRows.appendDecision(authorizeOperation({ proposal: propR1, intent: intentRows, observation: obsRows0, graph: gRows, taskRevision: 1 }));
  const dispR1 = gRows.appendDispatch(createDispatchRecord({ operationId: decR1.operationId, decisionId: decR1.decisionId, envInstanceId: 'web:shop', surfaceKey: 'tab:list', docGeneration: 1 }));
  const ackNotice = [{ id: 'n_r1', scope: 'row', role: 'status', kind: 'ack', text: 'Added ✓', timing: 'during_act' }];
  gRows.appendReceipt(createReceiptRecord({ attemptId: dispR1.attemptId, operationId: decR1.operationId, status: 'ok', code: 'OK', notices: ackNotice }));
  gRows.appendObservation(createObservationRecord({ obsId: 'obs_rows_1', envInstanceId: 'web:shop', surfaceKey: 'tab:list', docGeneration: 1, controls: rowControls, notices: ackNotice }));

  const keyR1 = createScopedControlKey({ envInstanceId: 'web:shop', surfaceKey: 'tab:list', docGeneration: 1, localControlId: 'btn_add_r1' });
  const keyR2 = createScopedControlKey({ envInstanceId: 'web:shop', surfaceKey: 'tab:list', docGeneration: 1, localControlId: 'btn_add_r2' });
  assert.equal(workedAlready({ do: 'click', on: 2, targetKey: keyR2 }, gRows, { executionGraph: gRows }), undefined);
  assert.equal(Boolean(workedAlready({ do: 'click', on: 1, targetKey: keyR1 }, gRows, { executionGraph: gRows })?.includes('Added ✓')), true);

  const epGraph = createEpisodicGraph();
  epGraph.syncExecutionGraph(gRows);
  assert.deepEqual([epGraph.actedNodes().length, epGraph.actedNodes()[0].control.id], [1, 'btn_add_r1']);

  const gSubmit = createExecutionGraph();
  const romeTi = parseTurnIntent({
    turn_act: 'task', utterance: 'Set destination city to Rome and submit', expects_answer: false,
    authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false, references_prior_turn: false,
    goal_kind: 'commit_action', requirements: ['Rome'],
    constraints: [
      { id: 'c_city_rome', operator: 'eq', refId: 'r_city', field: 'City', value: 'Rome', scope: 'target_surface', negated: false },
      { id: 'c_form_sent', operator: 'sent', refId: 'r_form', field: 'Submission', value: true, scope: 'target_surface', negated: false },
    ],
  });
  const intentRome = gSubmit.appendIntent({ turnId: 't_rome', rawUtterance: 'Set destination city to Rome and submit', turnIntent: romeTi });
  const obsPreSubmit = gSubmit.appendObservation(createObservationRecord({
    obsId: 'obs_pre_paris', envInstanceId: 'web:travel', surfaceKey: 'tab:booking', docGeneration: 1,
    controls: [
      ctrl(1, 'dropdown', 'City', { id: 'fld_city', value: 'Paris', now: 'chosen: Paris; options: Please choose, Paris, Rome', options: ['Please choose', 'Paris', 'Rome'] }),
      ctrl(2, 'button', 'Submit', { id: 'btn_submit', type: 'submit' }),
    ],
  }));
  const propTypeParis = gSubmit.appendProposal(createProposalRecord({ turnId: 't_rome', intentId: intentRome.intentId, sourceObsId: obsPreSubmit.obsId, proposedStep: { do: 'type', on: 1, text: 'Paris' } }));
  const decTypeParis = gSubmit.appendDecision(createDecisionRecord({
    proposalId: propTypeParis.proposalId, intentId: intentRome.intentId, operationId: 'op_type_paris', verdict: 'authorized',
    operation: { operationId: 'op_type_paris', actionKind: 'type', step: { do: 'type', on: 1, text: 'Paris' }, targetSpec: { kind: 'control', envInstanceId: 'web:travel', surfaceKey: 'tab:booking', docGeneration: 1, localControlId: 'fld_city', targetKey: 'web:travel::tab:booking::g1::fld_city' }, targetKey: 'web:travel::tab:booking::g1::fld_city', isCommit: false },
  }));
  const dispType = gSubmit.appendDispatch(createDispatchRecord({ operationId: decTypeParis.operationId, decisionId: decTypeParis.decisionId, envInstanceId: 'web:travel', surfaceKey: 'tab:booking', docGeneration: 1 }));
  gSubmit.appendReceipt(createReceiptRecord({ attemptId: dispType.attemptId, operationId: decTypeParis.operationId, status: 'ok' }));

  const propSubmit = gSubmit.appendProposal(createProposalRecord({ turnId: 't_rome', intentId: intentRome.intentId, sourceObsId: obsPreSubmit.obsId, proposedStep: { do: 'click', on: 2 } }));
  const decSubmit = gSubmit.appendDecision(authorizeOperation({ proposal: propSubmit, intent: intentRome, observation: obsPreSubmit, graph: gSubmit, taskRevision: 1 }));
  const dispSubmit = gSubmit.appendDispatch(createDispatchRecord({ operationId: decSubmit.operationId, decisionId: decSubmit.decisionId, envInstanceId: 'web:travel', surfaceKey: 'tab:booking', docGeneration: 1 }));
  const subNotice = [{ id: 'n_sub', scope: 'form', role: 'status', kind: 'ack', text: 'Booking submitted', timing: 'during_act' }];
  gSubmit.appendReceipt(createReceiptRecord({ attemptId: dispSubmit.attemptId, operationId: decSubmit.operationId, status: 'ok', notices: subNotice }));

  const obsCleared = gSubmit.appendObservation(createObservationRecord({
    obsId: 'obs_post_cleared', envInstanceId: 'web:travel', surfaceKey: 'tab:booking', docGeneration: 1,
    controls: [
      ctrl(1, 'dropdown', 'City', { id: 'fld_city', value: 'Please choose', now: 'chosen: Please choose; options: Please choose, Paris, Rome', options: ['Please choose', 'Paris', 'Rome'] }),
      ctrl(2, 'button', 'Submit', { id: 'btn_submit', type: 'submit' }),
    ],
    notices: subNotice,
  }));

  const ledgerText = buildTurnStateLedger(gSubmit, obsPreSubmit);
  assert.equal(ledgerText.startsWith('Turn ledger: ') && ledgerText.includes('City="Paris"'), true);
  const jobObj = { turnIntent: romeTi, executionGraph: gSubmit };
  assert.equal(missingRequestedValues(jobObj, obsCleared, null, gSubmit)?.value, 'Rome');
  assert.deepEqual([deterministicDoneCheck(jobObj, obsCleared, gSubmit)?.kind, deterministicDoneCheck(jobObj, obsCleared, gSubmit)?.value], ['value', 'Rome']);
  const ncMsg = notChosen(obsCleared, jobObj, gSubmit);
  assert.equal(ncMsg.includes('Rome') && ncMsg.includes('Paris'), true);
  const goalVerdict = verifyGoal({ intent: intentRome, graph: gSubmit, latestObs: obsCleared });
  assert.deepEqual([goalVerdict.status, goalVerdict.unsatisfiedConstraints.includes('c_city_rome')], [VERIFICATION_STATUS.CONFIRMED_FAILURE, true]);

  const gFilter = createExecutionGraph();
  const obsF = gFilter.appendObservation(createObservationRecord({
    obsId: 'obs_f',
    controls: [
      ctrl(1, 'text field', 'City', { id: 'f_city', value: 'Os', now: 'has the cursor; "Os"', isFocused: true }),
      ctrl(2, 'item', 'Oslo, Norway', { id: 'opt_oslo' }),
      ctrl(3, 'button', 'Apply', { id: 'btn_apply', of: 'City' }),
    ],
  }));
  const intF = gFilter.appendIntent({ turnId: 't_f', rawUtterance: 'Filter Oslo' });
  const pF = gFilter.appendProposal(createProposalRecord({ turnId: 't_f', intentId: intF.intentId, sourceObsId: obsF.obsId, proposedStep: { do: 'type', on: 1, text: 'Os' } }));
  const dF = gFilter.appendDecision(authorizeOperation({ proposal: pF, intent: intF, observation: obsF, graph: gFilter, taskRevision: 1 }));
  const dpF = gFilter.appendDispatch(createDispatchRecord({ operationId: dF.operationId, decisionId: dF.decisionId }));
  gFilter.appendReceipt(createReceiptRecord({ attemptId: dpF.attemptId, operationId: dF.operationId, status: 'ok' }));
  assert.deepEqual([openSuggestions(obsF, gFilter)?.key, unappliedFilter(obsF, gFilter)?.key], ['suggest:City', 'apply:3']);
  assert.equal(typeof new Agent({ screen: { controls: [], look: async () => [], shown: () => '' }, task: jobTask, recorded: () => [], send() {}, note() {}, end() {}, ask: async () => '' }).sessionHistory.jobs, 'function');

  assert.deepEqual([normalizeAuthorizedCommit(false), normalizeAuthorizedCommit('none'), normalizeAuthorizedCommit('cart_or_draft'), normalizeAuthorizedCommit(true), normalizeAuthorizedCommit('submit_or_pay')], ['none', 'none', 'cart_or_draft', 'submit_or_pay', 'submit_or_pay']);
  for (const [x, v, ok] of [['Ann', 'Ann', true], ['Ann Marie', 'Ann', false], ['Ana+test@example.org', 'Ana.test@example.org', false]]) {
    assert.equal(evaluateTypedConstraint({ id: 'c_to', operator: 'eq', field: 'To', value: v }, { control: ctrl(1, 'text field', 'To', { value: x }) }).satisfied, ok);
  }
  for (const cov of ['full', 'partial', 'empty_loading']) {
    const gC = createExecutionGraph(), c = { id: 'city', operator: 'eq', field: 'City', value: 'Rome' };
    gC.appendIntent({ rawUtterance: 'Fill in the city', constraints: [c] });
    gC.appendObservation({ controls: cov === 'full' ? [ctrl(1, 'text field', 'City', { value: 'Paris' })] : [], coverage: cov });
    assert.equal(evaluateIntentConstraints([c], gC.latestObservation(), gC).ok, false);
    assert.deepEqual([verifyGoal({ graph: gC }).status, verifyGoal({ graph: gC }).unsatisfiedConstraints], [VERIFICATION_STATUS.UNKNOWN, ['city']]);
  }
  for (const negNotice of ['Not delivered to Martin', 'No entregado a Martin', '未送达 Martin', 'Non livré à Martin', 'Nicht zugestellt an Martin']) {
    const gD = createExecutionGraph(); gD.appendIntent({ rawUtterance: 'Check whether Martin received it', goalKind: 'delivery_check', recipient: 'Martin' }); gD.appendObservation({ controls: [], notices: [negNotice] });
    assert.equal(verifyGoal({ graph: gD }).status, VERIFICATION_STATUS.UNKNOWN);
  }
  const gEmptyDraft = createExecutionGraph(); gEmptyDraft.appendIntent({ rawUtterance: 'Prepare a draft and wait', goalKind: 'staged_draft' }); gEmptyDraft.appendObservation({ controls: [], notices: [] });
  assert.equal(verifyGoal({ graph: gEmptyDraft }).status, VERIFICATION_STATUS.UNKNOWN);

  const ringG = createEpisodicGraph(), ringBtns = Array.from({ length: 20 }, (_, i) => ctrl(i + 1, 'button', `Item ${i + 1}`, { id: 77 + i }));
  ringG.observe(ringBtns);
  for (const b of ringBtns) ringG.record(b);
  assert.deepEqual([ringG.lifetimeCount(), ringG.actedNodes()[0].ordinal, ringG.actedNodes().at(-1).ordinal], [20, 9, 20]);
  assert.deepEqual([resolveGraphQuery(ringBtns, { scope: 'session_history', ordinal: 1 }, { graph: ringG })?.found, resolveGraphQuery(ringBtns, { scope: 'session_history', ordinal: 1 }, { graph: ringG })?.evicted], [false, true]);
  const shScope = createSessionHistoryView(), gOld = createExecutionGraph(); gOld.appendObservation({ surfaceKey: 'tab:old', envInstanceId: 'old', controls: [ctrl(1, 'text field', 'City', { value: 'York' })] }); shScope.recordJob('j_old', gOld);
  assert.equal(resolveSessionHistoryQuery({ scope: 'session_history', surfaceKey: 'tab:new', envInstanceId: 'new' }, shScope, [ctrl(1, 'button', 'York')])?.control, null);
});
