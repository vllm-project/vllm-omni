// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Wire-safe typed TurnIntent constraint evaluation with zero natural-language word lists,
// case/diacritic-normalized + passive-counter comparison, and mandatory `verifyGoal` / `verifyCheck` hooks.
import { matchScopedControl } from '../../lib/identity_scope.mjs';
import { hasDeliveryProof } from '../../lib/observation_store.mjs';
import { createScopedControlKey, createTargetSpec, isSensitiveControl, registerGraphHook, VERIFICATION_STATUS } from '../../lib/records.mjs';
import { compareFieldValues, containsTokenSequence, extractNumbers, hasCjkOrKana, normalizeTokens, parseLocalizedNumber, plain } from '../../lib/text.mjs';
import { asValueConstraint, matchControlsForConstraint } from '../../models/contracts.mjs';
import { normalizeAuthorizedCommit } from '../../lib/intent_cues.mjs';
import { EXTENDED_CONSTRAINT_OPERATORS as TYPED_CONSTRAINT_OPERATORS } from '../../models/intent_prompts.mjs';
import { deriveBoundedOperationEvidence } from './state_ledger.mjs';

export { compareFieldValues, normalizeAuthorizedCommit, parseLocalizedNumber, TYPED_CONSTRAINT_OPERATORS };

export const TYPED_OP_SET = new Set(TYPED_CONSTRAINT_OPERATORS);
const COMMIT_FLOW_OPS = new Set(['draft_saved', 'sent', 'delivered', 'effect_confirmed', 'delivery_confirmed']);
const QUESTION_PUNCT = new Set(['?', '？', '؟', '¿', ';', '՞']);

const defHidden = (obj, map) => { for (const [k, v] of Object.entries(map)) if (v !== undefined) Object.defineProperty(obj, k, { value: v, enumerable: false }); return obj; };

export const normalizeTypedReference = (raw = {}, idx = 0) => Object.freeze(defHidden({
  refId: String(raw?.refId || `ref_${idx + 1}`),
  kind: String(raw?.kind || raw?.controlRole || 'entity'),
  scope: String(raw?.scope || 'target_surface'),
  hint: String(raw?.hint ?? raw?.anchorLabel ?? '').trim(),
  ...(raw?.anchorId !== undefined && { anchorId: raw.anchorId }),
  ...(raw?.targetKey && { targetKey: String(raw.targetKey) }),
  ...(Number.isInteger(raw?.quantity) && raw.quantity >= 1 && {
    quantity: raw.quantity,
    quantitySource: raw.quantitySource === 'default_cap_one' ? 'default_cap_one' : 'explicit_structured',
  }),
}, {
  relation: raw?.relation,
  anchorLabel: raw?.anchorLabel ?? String(raw?.hint ?? '').trim(),
  ordinal: raw?.ordinal, excludeLabels: raw?.excludeLabels, controlRole: raw?.controlRole,
}));

export function normalizeTypedConstraint(raw = {}, idx = 0) {
  const [rawOp, field] = [String(raw?.operator || ''), String(raw?.field ?? raw?.targetLabel ?? '').trim()];
  const operator = TYPED_OP_SET.has(rawOp)
    ? rawOp
    : rawOp === 'effect_confirmed' ? 'sent'
      : rawOp === 'delivery_confirmed' ? 'delivered'
        : (raw?.kind === 'option' || raw?.kind === 'boolean') ? 'selected' : 'eq';
  const value = raw?.value !== undefined ? raw.value
    : raw?.numberValue != null ? parseLocalizedNumber(raw.numberValue)
      : operator === 'lte' && raw?.maxValue != null ? parseLocalizedNumber(raw.maxValue)
        : operator === 'gte' && raw?.minValue != null ? parseLocalizedNumber(raw.minValue)
          : raw?.textValue ? String(raw.textValue)
            : raw?.selected !== undefined ? Boolean(raw.selected) : '';
  const numVal = typeof value === 'number' ? value : null;
  const legacyKind = raw?.kind ?? (['lt', 'lte', 'gt', 'gte'].includes(operator) || numVal !== null ? 'number' : operator === 'selected' || typeof value === 'boolean' ? 'option' : 'text');
  return Object.freeze(defHidden({
    id: String(raw?.id || `c_${idx + 1}`), operator,
    refId: String(raw?.refId ?? (raw?.targetId != null ? `ref_${raw.targetId}` : '')),
    field, value, scope: String(raw?.scope || 'target_surface'), negated: Boolean(raw?.negated),
    ...(Number.isInteger(raw?.quantity) && raw.quantity >= 1 && {
      quantity: raw.quantity,
      quantitySource: raw.quantitySource === 'default_cap_one' ? 'default_cap_one' : 'explicit_structured',
    }),
  }, {
    targetId: raw?.targetId ?? null, targetKey: raw?.targetKey, targetLabel: field, kind: legacyKind, numberValue: numVal,
    minValue: ['gt', 'gte'].includes(operator) ? (numVal ?? parseLocalizedNumber(value)) : (raw?.minValue ?? null),
    maxValue: ['lt', 'lte'].includes(operator) ? (numVal ?? parseLocalizedNumber(value)) : (raw?.maxValue ?? null),
    textValue: typeof value === 'string' ? value : String(raw?.textValue ?? ''),
    selected: typeof value === 'boolean' ? value : (raw?.selected ?? true),
  }));
}

const isQuestionText = (t) => [...String(t ?? '')].some((ch) => QUESTION_PUNCT.has(ch));
export const isNegatedDeliveryText = (text = '') => Boolean(String(text ?? '').trim()) && (isQuestionText(text) || !hasDeliveryProof({ notices: [{ kind: 'delivery', text: String(text) }], controls: [] }));
const hasCjkChar = (s) => hasCjkOrKana(s);
const normPlainTokens = (s) => normalizeTokens(plain(String(s ?? '')));
const mentionsRecipient = (text, hint) => {
  const h = String(hint ?? '').trim();
  if (!h) return true;
  if (containsTokenSequence(text, h) || (hasCjkChar(h) && String(text ?? '').includes(h))) return true;
  const [hay, want] = [normPlainTokens(text), normPlainTokens(h)];
  return want.length > 0 && want.every((t) => hay.includes(t));
};
const sameRecipientTokens = (wantRaw, boundRaw) => {
  const [w, b] = [normPlainTokens(wantRaw).filter((t) => t.length >= 2), normPlainTokens(boundRaw).filter((t) => t.length >= 2)];
  return !w.length || !b.length || w.every((t) => b.includes(t)) || b.every((t) => w.includes(t));
};

export function matchActedControlInObs(sourceObs, dec) {
  const pool = [...(sourceObs?.controls ?? []), ...(sourceObs?.cells ?? [])].filter(Boolean);
  const [op, tSpec] = [dec?.operation ?? {}, dec?.operation?.targetSpec ?? null];
  const wantedKey = String(op.targetKey || tSpec?.targetKey || '');
  if (wantedKey && sourceObs) {
    const byKey = pool.find((c) => createScopedControlKey({ envInstanceId: sourceObs.envInstanceId, surfaceKey: sourceObs.surfaceKey, docGeneration: sourceObs.docGeneration, localControlId: c.id ?? c.tag ?? c.n }) === wantedKey);
    if (byKey) return byKey;
  }
  const lid = String(tSpec?.localControlId ?? op.step?.on ?? '');
  return !lid ? null : (pool.find((c) => String(c.id ?? c.tag ?? c.n) === lid) ?? pool.find((c) => c.id !== undefined && String(c.id) === lid) ?? pool.find((c) => c.tag !== undefined && String(c.tag) === lid) ?? pool.find((c) => c.n !== undefined && String(c.n) === lid) ?? null);
}

export function hasPositiveDeliveryProof(obs, recipientHint = '') {
  if (!obs) return false;
  if ((obs.notices ?? []).some((n) => n.kind === 'error')) return false;
  return hasDeliveryProof(obs, recipientHint);
}

const filledFields = (obs) => (obs?.formState ?? []).filter((f) => !f.redacted && String(f.value ?? '').trim());
const recipientInForm = (obs, recip) => !recip || filledFields(obs).some((f) => mentionsRecipient(String(f.value), recip));
export const hasDraftEvidence = (obs, recip = '') => filledFields(obs).length > 0 && recipientInForm(obs, recip);

function readCtrlValue(ctrl) {
  const [rawV, rawN] = [String(ctrl?.value ?? '').trim(), String(ctrl?.now ?? '').trim()];
  const src = ctrl?.kind === 'dropdown' || ctrl?.kind === 'list'
    ? (ctrl?.chosen !== undefined ? String(ctrl.chosen) : (rawN || rawV))
    : (rawV || rawN || (ctrl?.kind === 'text' ? String(ctrl?.name ?? '').trim() : ''));
  const col = src.indexOf(':');
  if (col > 0 && src.slice(0, col).trim() === 'chosen') {
    const rest = src.slice(col + 1);
    const semi = rest.indexOf(';');
    return (semi >= 0 ? rest.slice(0, semi) : rest).trim();
  }
  return src === 'empty' ? '' : src;
}

const isCtrlOn = (c) => (typeof c?.checked === 'boolean' ? c.checked : typeof c?.marked === 'boolean' ? c.marked : normalizeTokens(c?.now ?? '').some((t, i, a) => ['on', 'checked', 'marked', 'selected'].includes(t) && a[i - 1] !== 'not'));
const isPlaceholderVal = (v, ctrl = null) => {
  if (!normalizeTokens(v).length) return true;
  return Boolean(Array.isArray(ctrl?.options) && ctrl.options.length > 0 && String(ctrl.options[0] ?? '').trim() === String(v ?? '').trim());
};
const formStateToControls = (obs) => (obs?.formState?.length
  ? obs.formState.map((f, i) => ({ n: f.n ?? i + 1, id: f.localControlId, kind: f.kind || 'text field', name: f.name, of: f.of, value: f.value, now: f.value, redacted: f.redacted }))
  : (obs?.controls ?? []));

function matchPassiveCounterControls(pool, fieldLabel) {
  const want = normPlainTokens(fieldLabel);
  if (!want.length) return [];
  return pool.filter((c) => c && (c.kind === 'text' || !c.n) && want.every((t) => normPlainTokens(`${c.name ?? ''} ${c.of ?? ''} ${c.value ?? ''} ${c.now ?? ''}`).includes(t)));
}

function evalSingleCtrlValue(target, c) {
  const [actualStr, checked, expStr] = [readCtrlValue(target), isCtrlOn(target), String(c.value ?? '')];
  const kind = c.operator === 'selected' || typeof c.value === 'boolean' ? 'option' : typeof c.value === 'number' || c.kind === 'number' || ['lt', 'lte', 'gt', 'gte'].includes(c.operator) ? 'number' : 'text';
  let rawOk = c.operator === 'contains'
    ? (containsTokenSequence(actualStr, expStr) || normPlainTokens(expStr).every((t) => normPlainTokens(actualStr).includes(t)) || (Boolean(expStr.trim()) && compareFieldValues(actualStr, expStr, { kind: 'text', operator: 'contains' })))
    : compareFieldValues(actualStr, c.operator === 'selected' ? Boolean(c.value ?? true) : c.value, { kind, operator: c.operator === 'selected' ? 'eq' : c.operator, checked });
  if (!rawOk && kind === 'number' && (target?.kind === 'text' || !target?.n)) {
    const nums = extractNumbers(`${target?.name ?? ''} ${actualStr}`);
    if (nums.length) rawOk = compareFieldValues(String(nums.at(-1)), c.value, { kind: 'number', operator: c.operator || 'eq' });
  }
  return { rawOk, actual: c.operator === 'selected' ? checked : actualStr };
}

const isUserConfirmedDecision = (d) => Boolean(d?.operation?.userApproved === true || d?.priorApproval || d?.approvalBinding?.confirmedByUser || d?.reason === 'confirmed_by_user');

export function evaluateTypedConstraint(rawConstraint, { control = null, controls = [], observation = null, graph = null } = {}) {
  const [c, obs] = [normalizeTypedConstraint(rawConstraint), observation ?? graph?.latestObservation?.() ?? null];
  if (['draft_saved', 'sent', 'delivered'].includes(c.operator)) {
    const commits = (graph ? graph.decisions() : []).filter((d) => d.operation?.isCommit).map((d) => deriveBoundedOperationEvidence(graph, d.operationId)).filter((ev) => ev.dispatches.length > 0);
    const wantStr = typeof c.value === 'string' ? c.value.trim() : '';
    let ok = false;
    if (c.operator === 'draft_saved') {
      const hasDisp = Boolean(graph && graph.dispatches().length > 0 && graph.receipts().some((r) => r.status === 'ok') && recipientInForm(obs, wantStr));
      ok = commits.length === 0 && (hasDraftEvidence(obs, wantStr) || hasDisp);
    } else if (c.operator === 'sent') {
      const last = commits.at(-1);
      const userApproved = isUserConfirmedDecision(last?.decision);
      const recipOk = userApproved || sameRecipientTokens(wantStr, last?.decision?.approvalBinding?.recipient ?? '');
      ok = Boolean(last?.receipt?.status === 'ok' && !last.causalNotices.some((n) => n.kind === 'error') && recipOk);
    } else {
      ok = hasPositiveDeliveryProof(obs, wantStr);
    }
    return Object.freeze({ satisfied: c.negated ? !ok : ok, actual: ok, expected: c.value });
  }
  const compat = c.targetLabel ? c : asValueConstraint({ ...c, targetLabel: c.field });
  const pool = control ? [control] : (controls.length ? controls : (obs?.controls ?? []));
  let [hits, fromPreSubmit] = [control ? [control] : matchControlsForConstraint(pool, compat), false];
  if (!hits.length && !control && c.field) hits = matchPassiveCounterControls(pool, c.field);
  if (graph && !control) {
    const commitEv = graph.decisions().filter((d) => d.operation?.isCommit).map((d) => deriveBoundedOperationEvidence(graph, d.operationId)).findLast((ev) => ev.dispatches.length > 0 && ev.receipt?.status === 'ok');
    if (commitEv?.sourceObs && (!hits.length || hits.every((h) => isPlaceholderVal(readCtrlValue(h), h)))) {
      const prePool = formStateToControls(commitEv.sourceObs);
      const preHits = matchControlsForConstraint(prePool, compat);
      if (preHits.length && preHits.some((ph) => !isPlaceholderVal(readCtrlValue(ph), ph))) [hits, fromPreSubmit] = [preHits, true];
    }
  }
  if (!hits.length) {
    return Object.freeze(obs && obs.coverage !== 'full'
      ? { satisfied: false, unknown: true, reason: 'partial_observation' }
      : { satisfied: false, unknown: false, reason: 'missing_control' });
  }
  let chosenHit = hits[0];
  let evaluated = evalSingleCtrlValue(chosenHit, c);
  if (!evaluated.rawOk && hits.length > 1) {
    for (const alt of hits.slice(1)) {
      const next = evalSingleCtrlValue(alt, c);
      if (next.rawOk) { [chosenHit, evaluated] = [alt, next]; break; }
    }
  } else if (!evaluated.rawOk && !control && c.field) {
    for (const passive of matchPassiveCounterControls(pool, c.field)) {
      const next = evalSingleCtrlValue(passive, c);
      if (next.rawOk) { [chosenHit, evaluated] = [passive, next]; break; }
    }
  }
  return Object.freeze({ satisfied: c.negated ? !evaluated.rawOk : evaluated.rawOk, unknown: false, actual: evaluated.actual, expected: c.value, control: chosenHit, fromPreSubmit });
}

export function evaluateIntentConstraints(constraints = [], observationOrOpts = null, maybeGraph = null) {
  const isOpts = Boolean(observationOrOpts && typeof observationOrOpts === 'object' && observationOrOpts.recordType !== 'observation' && !Array.isArray(observationOrOpts.controls) && ('observation' in observationOrOpts || 'graph' in observationOrOpts));
  const graph = isOpts ? (observationOrOpts.graph ?? maybeGraph) : maybeGraph;
  const obs = (isOpts ? observationOrOpts.observation : observationOrOpts) ?? graph?.latestObservation?.() ?? null;
  const [satisfiedConstraints, unsatisfiedConstraints, unknownConstraints, results] = [[], [], [], []];
  let preSubmitFailure = false;
  for (const [idx, raw] of (Array.isArray(constraints) ? constraints : []).entries()) {
    if (!raw || raw.field === 'commitDispatches') continue;
    const norm = normalizeTypedConstraint(raw, idx);
    const res = evaluateTypedConstraint(norm, { observation: obs, graph });
    results.push(Object.freeze({ id: norm.id, constraint: norm, ...res }));
    if (res.unknown) { unknownConstraints.push(norm.id); unsatisfiedConstraints.push(norm.id); }
    else if (res.satisfied) satisfiedConstraints.push(norm.id);
    else { unsatisfiedConstraints.push(norm.id); if (res.fromPreSubmit) preSubmitFailure = true; }
  }
  const ok = unsatisfiedConstraints.length === 0 && unknownConstraints.length === 0;
  return Object.freeze({
    ok, satisfied: ok,
    satisfiedConstraints: Object.freeze(satisfiedConstraints),
    unsatisfiedConstraints: Object.freeze(unsatisfiedConstraints),
    unknownConstraints: Object.freeze(unknownConstraints),
    preSubmitFailure,
    results: Object.freeze(results),
  });
}

const mkVerdict = (status, sat, unsat, unv, message) => Object.freeze({
  status, satisfiedConstraints: Object.freeze([...sat]), unsatisfiedConstraints: Object.freeze([...unsat]),
  unverifiedAttempts: Object.freeze([...unv]), message,
});

function verifyIntentConstraintsHook({ intent, graph, latestObs }) {
  if (!graph || !intent) return null;
  const nonCommitCs = (intent.constraints ?? []).filter((c) => c && c.field !== 'commitDispatches' && !(c.id === 'c_draft_to' && c.field === 'recipient') && !COMMIT_FLOW_OPS.has(String(c.operator || '')));
  if (!nonCommitCs.length) return null;
  const obs = latestObs ?? graph.latestObservation?.() ?? null;
  const turnIntentIds = new Set(
    (graph.intents?.() ?? [])
      .filter((i) => (intent.turnId && i.turnId === intent.turnId) || (intent.intentId && i.intentId === intent.intentId))
      .map((i) => i.intentId),
  );
  if (intent.intentId) turnIntentIds.add(intent.intentId);
  const allDecs = graph.decisions().filter((d) => !d.intentId || !turnIntentIds.size || turnIntentIds.has(d.intentId));
  const [decIds, opIds] = [new Set(allDecs.map((d) => d.decisionId)), new Set(allDecs.map((d) => d.operationId))];
  const turnDisps = graph.dispatches().filter((d) => decIds.has(d.decisionId) || opIds.has(d.operationId));
  const attIds = new Set(turnDisps.map((d) => d.attemptId));
  const turnRcpts = graph.receipts().filter((r) => attIds.has(r.attemptId) || opIds.has(r.operationId));
  if (turnRcpts.some((r) => r.status === 'unknown')) return null;
  const lastDec = allDecs.at(-1) ?? null;
  if (lastDec?.verdict === 'held' && lastDec.reason === 'awaiting_authorization' && !deriveBoundedOperationEvidence(graph, lastDec.operationId).dispatches.length) return null;

  const ev = evaluateIntentConstraints(nonCommitCs, obs, graph);
  if (ev.preSubmitFailure) return mkVerdict(VERIFICATION_STATUS.CONFIRMED_FAILURE, ev.satisfiedConstraints, ev.unsatisfiedConstraints, [], `Pre-submit constraint failed: ${ev.unsatisfiedConstraints.join(', ')}`);
  if (!ev.ok) {
    if (!turnDisps.length && lastDec?.verdict === 'refused') return mkVerdict(VERIFICATION_STATUS.REFUSED, ev.satisfiedConstraints, ev.unsatisfiedConstraints, [], lastDec.reason);
    return mkVerdict(VERIFICATION_STATUS.UNKNOWN, ev.satisfiedConstraints, ev.unsatisfiedConstraints, [], ev.unknownConstraints.length ? 'Target control is outside partial observation.' : `Unsatisfied constraints: ${ev.unsatisfiedConstraints.join(', ')}`);
  }
  const hasCommitFlow = allDecs.some((d) => d.operation?.isCommit) || intent.goalKind === 'commit_send' || intent.goalKind === 'staged_draft' || intent.goalKind === 'delivery_check' || (intent.constraints ?? []).some((c) => COMMIT_FLOW_OPS.has(String(c?.operator || '')));
  const surfaceDecs = allDecs.filter((d) => d.operation?.actionKind !== 'done' && d.operation?.actionKind !== 'tell');
  if (turnDisps.length === 0 && !surfaceDecs.length && !hasCommitFlow) {
    return mkVerdict(VERIFICATION_STATUS.ALREADY_SATISFIED, ev.satisfiedConstraints, [], [], 'Already at requested value.');
  }
  return null;
}

registerGraphHook('verifyGoal', verifyIntentConstraintsHook);
registerGraphHook('verifyCheck', verifyIntentConstraintsHook);

const normTokStr = (v) => normalizeTokens(String(v ?? '')).join(' ');
const DEFAULT_SURF_KEY = 'tab:active';

export const fullStructuralSig = (c, envId = 'web:default', surfKey = DEFAULT_SURF_KEY, docGen = 0) =>
  [envId, surfKey, docGen, c?.kind, c?.name, c?.of, c?.cell?.row, c?.cell?.column, c?.inCard?.id, c?.inCard?.title, c?.where ?? c?.place].map(normTokStr).join('|');

export function controlCoverageState(obs, controlOrId) {
  if (!obs || typeof obs !== 'object') return 'unknown';
  const localId = typeof controlOrId === 'object' ? String(controlOrId?.id ?? controlOrId?.tag ?? controlOrId?.n ?? '') : String(controlOrId ?? '').split('::').at(-1);
  const hit = (obs.controls ?? []).find((c) => c && (c === controlOrId || [String(c.id ?? c.tag ?? c.n), String(c.id ?? ''), String(c.tag ?? ''), String(c.n ?? '')].includes(localId)));
  return !hit ? (obs.coverage === 'full' ? 'absent' : 'unknown') : (hit.redacted || isSensitiveControl(hit) ? 'redacted' : String(hit.value || (hit.now && hit.now !== 'empty' ? hit.now : 'empty')));
}

export function resolveScopedControlCandidates(queryOrStep = {}, obsOrControls = null, opts = {}) {
  const isObs = Boolean(obsOrControls && !Array.isArray(obsOrControls) && typeof obsOrControls === 'object');
  const envInstanceId = String((isObs ? obsOrControls.envInstanceId : opts.envInstanceId) || 'web:default');
  const surfaceKey = String((isObs ? obsOrControls.surfaceKey : opts.surfaceKey) || DEFAULT_SURF_KEY);
  const docGeneration = Number((isObs ? obsOrControls.docGeneration : opts.docGeneration) ?? 0) || 0;
  const coverage = String((isObs ? obsOrControls.coverage : opts.coverage) || 'full');
  const emptyOut = (ambiguous, cands = [], prompt = '') => Object.freeze({
    ambiguous, control: null, targetKey: '', targetSpec: null,
    candidates: Object.freeze([...cands]), needsReobserve: coverage !== 'full', prompt,
  });
  if (
    (queryOrStep.envInstanceId && queryOrStep.envInstanceId !== envInstanceId) ||
    (queryOrStep.surfaceKey && queryOrStep.surfaceKey !== surfaceKey) ||
    (queryOrStep.docGeneration !== undefined && Number(queryOrStep.docGeneration) !== docGeneration)
  ) return emptyOut(false, [], 'Scope mismatch.');
  const controls = (isObs ? (obsOrControls.controls ?? []) : (Array.isArray(obsOrControls) ? obsOrControls : [])).filter((c) => c && c.n !== 0);
  const keyOf = (c) => createScopedControlKey({ envInstanceId, surfaceKey, docGeneration, localControlId: c.id ?? c.tag ?? c.n });
  const hasRef = queryOrStep.on !== undefined && queryOrStep.on !== null && queryOrStep.on !== '';
  let cands = queryOrStep.targetKey ? controls.filter((c) => keyOf(c) === queryOrStep.targetKey)
    : hasRef ? controls.filter((c) => c.n === queryOrStep.on || c.tag === queryOrStep.on || c.id === queryOrStep.on)
      : [...controls];
  if (!queryOrStep.targetKey && !hasRef) {
    const checks = [
      [normTokStr(queryOrStep.label ?? queryOrStep.name), (c, w) => normTokStr(c.name) === w],
      [normTokStr(queryOrStep.controlKind ?? queryOrStep.role), (c, w) => normTokStr(c.kind) === w],
      [normTokStr(queryOrStep.of), (c, w) => normTokStr(c.of) === w],
      [normTokStr(queryOrStep.row ?? queryOrStep.cell?.row), (c, w) => normTokStr(c.cell?.row) === w],
      [normTokStr(queryOrStep.column ?? queryOrStep.cell?.column), (c, w) => normTokStr(c.cell?.column) === w],
      [normTokStr(queryOrStep.card ?? queryOrStep.inCard?.title ?? queryOrStep.inCard), (c, w) => normTokStr(c.inCard?.title) === w || normTokStr(c.inCard?.id) === w],
      [normTokStr(queryOrStep.where ?? queryOrStep.place ?? queryOrStep.section), (c, w) => normTokStr(c.where ?? c.place) === w],
    ].filter(([w]) => Boolean(w));
    cands = checks.length ? cands.filter((c) => checks.every(([w, fn]) => fn(c, w))) : [];
  }
  if (!cands.length) return emptyOut(false);
  if (cands.length > 1) return emptyOut(true, cands, `Multiple indistinguishable controls (${cands.length}) match; re-observe or ask the user to disambiguate.`);
  const targetSpec = createTargetSpec({ kind: 'control', envInstanceId, surfaceKey, docGeneration, localControlId: cands[0].id ?? cands[0].tag ?? cands[0].n, box: [cands[0].x, cands[0].y, cands[0].w, cands[0].h] });
  return Object.freeze({ ambiguous: false, control: cands[0], targetKey: targetSpec.targetKey, targetSpec, candidates: Object.freeze([cands[0]]), needsReobserve: false, prompt: '' });
}

registerGraphHook('authorizeCheck', ({ proposal, intent, observation }) => {
  const step = proposal?.proposedStep;
  if (intent?.goalKind === 'uncertain_stop' && ['click', 'type', 'dictate', 'drag', 'key'].includes(String(step?.do || ''))) {
    return { verdict: 'held', reason: 'uncertain_stop' };
  }
  if (!step || step.on !== undefined || (!step.label && !step.name)) return null;
  return resolveScopedControlCandidates(step, observation).ambiguous ? { verdict: 'refused', reason: 'ambiguous_target' } : null;
});

const sameLocalId = (c, localId) => c && [String(c.id ?? c.tag ?? c.n), String(c.id ?? ''), String(c.tag ?? '')].includes(localId);
function extractArchivedJobTargets(targetJob) {
  const [out, obsList, decs, utt] = [[], targetJob?.observations ?? [], targetJob?.decisions ?? [], String(targetJob?.utterance ?? '')];
  for (const d of decs) {
    if (d.verdict !== 'authorized' || d.status !== 'ok') continue;
    const scopeMeta = { envInstanceId: String(d.envInstanceId || targetJob?.envInstanceId || ''), surfaceKey: String(d.surfaceKey || targetJob?.surfaceKey || ''), docGeneration: d.docGeneration ?? null };
    if (d.targetName || d.targetKind) { out.push({ ...scopeMeta, id: d.localControlId ?? null, name: String(d.targetName ?? ''), of: String(d.ownerContext ?? ''), kind: String(d.targetKind ?? ''), targetKey: String(d.targetKey ?? '') }); continue; }
    const keyStr = String(d.targetKey ?? '');
    const localId = String(d.localControlId ?? (keyStr.includes('::') ? (keyStr.split('::')[3] ?? keyStr.split('::').at(-1)) : ''));
    const src = localId ? (obsList.find((o) => d.sourceObsId && o.obsId === d.sourceObsId) ?? obsList.findLast((o) => (o.controls ?? []).some((c) => sameLocalId(c, localId)))) : null;
    const hit = (src?.controls ?? []).find((c) => sameLocalId(c, localId));
    if (hit?.name && !hit.redacted && !isSensitiveControl(hit)) out.push({ envInstanceId: String(d.envInstanceId || src?.envInstanceId || targetJob?.envInstanceId || ''), surfaceKey: String(d.surfaceKey || src?.surfaceKey || targetJob?.surfaceKey || ''), docGeneration: d.docGeneration ?? src?.docGeneration ?? null, id: hit.id ?? null, name: hit.name, of: hit.of ?? '', kind: hit.kind ?? '', targetKey: keyStr });
  }
  if (!decs.length && utt) {
    const lastObs = obsList.at(-1);
    for (const c of lastObs?.controls ?? []) if (c?.n && c.name && !c.redacted && !isSensitiveControl(c) && containsTokenSequence(utt, c.name)) out.push({ envInstanceId: String(lastObs?.envInstanceId || targetJob?.envInstanceId || ''), surfaceKey: String(lastObs?.surfaceKey || targetJob?.surfaceKey || ''), docGeneration: lastObs?.docGeneration ?? null, id: c.id ?? null, name: c.name, of: c.of ?? '', kind: c.kind ?? '' });
  }
  return out;
}

export function resolveSessionHistoryCore(query, sessionHistory, currentControls = [], scope = {}) {
  const jobs = sessionHistory?.jobs?.() ?? [];
  if (!jobs.length) return null;
  const isObj = Boolean(query && typeof query === 'object' && !Array.isArray(query));
  const isTwoBack = isObj && (query.ordinal === -2 || query.relation === 'previous');
  const isPriorCue = isTwoBack || (isObj && (query.scope === 'session_history' || query.references_prior_turn === true || query.referencesPriorTurn === true || query.turnIntent?.references_prior_turn === true || query.turnIntent?.referencesPriorTurn === true));
  if (!isPriorCue) return null;
  const targetJob = isTwoBack
    ? sessionHistory.resolvePriorJob(2)
    : (query?.kind === 'recipient' ? [...jobs].reverse().find((j) => j.entities?.some((e) => e.kind === 'recipient')) ?? sessionHistory.resolvePriorJob(1) : sessionHistory.resolvePriorJob(1));
  if (!targetJob) return null;
  const safeFormState = Object.freeze((targetJob.formState ?? []).map((f) => Object.freeze({ ...f, value: f.redacted ? '' : String(f.value ?? ''), redacted: Boolean(f.redacted) })));
  const actedTargets = extractArchivedJobTargets(targetJob), hasDecisions = (targetJob.decisions ?? []).length > 0;
  const [effEnv, effSurf] = [String(scope?.envInstanceId || (isObj ? query.envInstanceId : '') || ''), String(scope?.surfaceKey || (isObj ? query.surfaceKey : '') || '')];
  const rawDoc = scope?.docGeneration ?? (isObj ? query.docGeneration : undefined);
  const currentScope = { ...(effEnv && { envInstanceId: effEnv }), ...(effSurf && { surfaceKey: effSurf }), ...(rawDoc != null && { docGeneration: Number(rawDoc) }) };
  const rawUsable = (Array.isArray(currentControls) ? currentControls : []).filter((c) => c && c.n);
  const jobScopeOk = (!effEnv || !targetJob.envInstanceId || effEnv === targetJob.envInstanceId) && (!effSurf || !targetJob.surfaceKey || effSurf === targetJob.surfaceKey);
  const kindOk = (c, k) => !k || normTokStr(c.kind) === normTokStr(k);
  const entityHints = (targetJob.entities ?? []).map((e) => e.hint).filter(Boolean);
  const matchedHit = [...actedTargets].reverse().map((t) => matchScopedControl(t, rawUsable, currentScope)).find((h) => Boolean(h.control)) ?? null;
  const fallbackUsable = !hasDecisions && jobScopeOk ? rawUsable : [];
  const matchedControl = matchedHit?.control
    ?? fallbackUsable.find((c) => safeFormState.some((f) => f.name && normTokStr(c.name) === normTokStr(f.name) && kindOk(c, f.kind)))
    ?? fallbackUsable.find((c) => entityHints.some((h) => normTokStr(c.name) === normTokStr(h) || (c.of && normTokStr(c.of) === normTokStr(h))))
    ?? null;
  return { kind: 'session_history:job', jobId: targetJob.jobId, surfaceKey: targetJob.surfaceKey, envInstanceId: targetJob.envInstanceId, summary: targetJob.summary, entities: targetJob.entities, actedTargets: Object.freeze(actedTargets), formState: safeFormState, control: matchedControl, requiresFreshValidation: Boolean(matchedHit?.requiresFreshValidation) };
}
