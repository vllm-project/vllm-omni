// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Unified foundation action authority & dispatch kernel (`#13145`).
import { classifyKeyAuthority } from '../../lib/game_keys.mjs';
import { resolveSubjectQuantity } from '../../lib/identity_scope.mjs';
import { parseIntentLexicalCues } from '../../lib/intent_cues.mjs';
import { COMMIT_CJK, COMMIT_VERBS, createOperationIdRegistry, deepCloneFreeze, digestValue, isCommitControl, isPanOrMaskedSecret, isSensitiveControl, latestReceiptsByAttempt, sanitizeObservationControls, syncPermissionEpoch } from '../../lib/observation_store.mjs';
import { approvalMatches, buildApprovalBinding, classifyOutcomeReceipt, commitScopeKeyOf, computePreControlStateSig, createDecisionRecord, createIntentRecord, createReceiptRecord, createScopedControlKey, extractFormSummary, getGraphHooks, isTransportDropError, reconcileBeforeRetry, resolveAllowedOps, resolveTargetCandidates } from '../../lib/records.mjs';
import { normalizeTokens } from '../../lib/text.mjs';
import { createGameplayTracker, gameStateSigOf, hasActiveGameSurface, REALTIME_FRAME_TTL_MS } from './gameplay.mjs';
import { normalizeActionStep, told } from './steps.mjs';

const IDEMPOTENT_OPS = { scroll: 1, wait: 1, tell: 1, done: 1, zoom: 1, hover: 1 };
const DUPLEX_ACT_OPS = { click: 1, drag: 1, hover: 1, key: 1, hotkey: 1, type: 1, scroll: 1, wait: 1, done: 1 };
const STEP_HIGH_RISKS = { commit: 1, irreversible_commit: 1, destructive_delete: 1, security_bypass: 1 };
const HOLD_REASONS = { awaiting_authorization: 1, withholds_commit: 1, ambiguous_subject_quantity: 1, uncertain_stop: 1 };
const [STANDALONE_OP_REGISTRY, SURFACE_DRIVER_QUEUES] = [createOperationIdRegistry(), new WeakMap()];
const UNVERIFIED_CONFIRM_WARN = 'An earlier attempt could not be verified and may already have gone through. ';

const isFocusedCtrl = (c) => Boolean(c && c.n !== 0 && (c.isFocused === true || c.focused === true || String(c.now ?? '').split('; ').some((p) => p === 'has the cursor')));
const isFieldKind = (c) => { const kind = String(c?.kind ?? '').toLowerCase(); return kind.includes('field') || kind === 'textbox' || kind === 'input' || kind === 'textarea'; };
const stripUntrustedStepFlags = (s) => {
  if (!s || typeof s !== 'object' || (!('approvedCommit' in s) && !('__confirmedCommit' in s) && !('__expectedConfirmSig' in s) && !('priorApproval' in s) && !('__authorizedCrossOrigin' in s) && !('simulateCrossOriginClick' in s))) return s;
  const { approvedCommit: _a, __confirmedCommit: _c, __expectedConfirmSig: _e, priorApproval: _p, __authorizedCrossOrigin: _x, simulateCrossOriginClick: _s, ...clean } = s;
  return clean;
};

function boxOfControl(c) {
  if (!c || c.n === 0 || c.out) return null;
  if (Array.isArray(c.box) && c.box.length === 4 && c.box.every(Number.isFinite)) return c.box;
  if (!Number.isFinite(c.x) || !Number.isFinite(c.y)) return null;
  const [w, h] = [Number.isFinite(c.w) && c.w > 0 ? c.w : 24, Number.isFinite(c.h) && c.h > 0 ? c.h : 24];
  return [c.x - w / 2, c.y - h / 2, w, h];
}

function hitTestPointControl(step, controls = []) {
  const pt = Array.isArray(step?.point) ? step.point : (Number.isFinite(step?.x) && Number.isFinite(step?.y) ? [step.x, step.y] : null);
  if (!pt || !['click', 'hover', 'drag', 'key'].includes(String(step?.do ?? ''))) return null;
  let [best, bestArea] = [null, Infinity];
  for (const c of controls ?? []) {
    if (!c || c.kind === 'board' || (c.kind === 'drawing' && c.isCanvas)) continue;
    const b = boxOfControl(c);
    if (b && b[2] > 0 && b[3] > 0 && pt[0] >= b[0] && pt[1] >= b[1] && pt[0] <= b[0] + b[2] && pt[1] <= b[1] + b[3] && b[2] * b[3] < bestArea) [best, bestArea] = [c, b[2] * b[3]];
  }
  return best;
}

export function isStepCommit(step, effTargetCtrl, obs) {
  if (Object.hasOwn(STEP_HIGH_RISKS, step?.risk) || Object.hasOwn(STEP_HIGH_RISKS, step?.controlRisk) || (effTargetCtrl?.asks === true && effTargetCtrl?.defaultAsks !== true) || isCommitControl(effTargetCtrl)) return true;
  const [act, controls] = [String(step?.do || ''), obs?.controls ?? []];
  const activeField = effTargetCtrl ?? controls.find(isFocusedCtrl) ?? null;
  const keyTail = ['key', 'hotkey', 'key_tap', 'key_down'].includes(act) ? String(step?.key ?? '').split('+').at(-1).toLowerCase() : '';
  const isEnter = keyTail === 'enter' || keyTail === 'return' || keyTail === 'numpadenter';
  if ((keyTail === 'space' || String(step?.key ?? '') === ' ') && activeField && ((activeField.asks === true && activeField.defaultAsks !== true) || isCommitControl(activeField))) return true;
  const hasTrailingEnter = act === 'type' && !activeField?.lines && (String(step?.text ?? '').includes('\n') || String(step?.text ?? '').includes('\r'));
  const fieldSubmits = Boolean(activeField && !activeField.lines && activeField.enter !== 'shows' && (activeField.enter === 'asks' || activeField.inForm === true || isCommitControl(activeField)));
  return Boolean((isEnter || hasTrailingEnter) && (fieldSubmits || (activeField?.enter !== 'shows' && controls.some(isCommitControl))));
}

function withSerializedSurfaceDriver(screen, run) {
  if (!screen || (typeof screen !== 'object' && typeof screen !== 'function')) return run();
  const next = (SURFACE_DRIVER_QUEUES.get(screen) ?? Promise.resolve()).then(run, run);
  SURFACE_DRIVER_QUEUES.set(screen, next.catch(() => {}));
  return next;
}

export const carryUnresolvedAttempts = (prevGraph, nextGraph) => { if (prevGraph && nextGraph?.inheritUnresolvedFrom) nextGraph.inheritUnresolvedFrom(prevGraph); };

export function inferIntentSemantics(spec = {}, priorPermissions = null) {
  let enriched = spec?.turnIntent?.goal_kind === 'commit_send' && !spec.goalKind ? { ...spec, goalKind: 'commit_send' } : { ...spec };
  for (const hook of getGraphHooks('enrichIntent')) { const res = hook(enriched, priorPermissions); if (res && typeof res === 'object') enriched = { ...enriched, ...res }; }
  const cues = parseIntentLexicalCues(enriched, priorPermissions, { commitVerbs: COMMIT_VERBS, commitCjk: COMMIT_CJK });
  const reqs = enriched.requirements?.length ? enriched.requirements : (enriched.turnIntent?.requirements ?? cues?.requirements ?? []);
  return createIntentRecord({ ...enriched, ...cues, requirements: reqs });
}

export function authorizeOperation({ proposal, intent = null, observation = null, graph = null, priorApproval = null, questionId = '', taskRevision = 0, requiresApproval = false, askCommits = false, heldReason = '', refusedReason = '', screen = null, supportedOps = null, fixes = null } = {}) {
  const rawPropStep = stripUntrustedStepFlags(proposal?.proposedStep ?? {});
  const step = normalizeActionStep(rawPropStep);
  const [actionKind, submitControls, gameSurfaceActive] = [String(step.do || 'unknown'), (observation?.controls ?? []).filter(isCommitControl), Boolean(observation?.gameSurfaceActive)];
  const keyTail = actionKind === 'key' ? String(step.key ?? '').split('+').at(-1).toLowerCase() : '';
  const isEnterKey = actionKind === 'key' && (keyTail === 'enter' || keyTail === 'return' || keyTail === 'numpadenter');
  let resolved = resolveTargetCandidates(step, observation);
  const [effTargetCtrl, focusedCtrl] = [resolved.control ?? hitTestPointControl(step, observation?.controls), (observation?.controls ?? []).find(isFocusedCtrl) ?? null];
  const [isWebSurface, keyTarget] = [(observation?.envCaps?.kind ?? screen?.envCaps?.kind ?? 'web') === 'web', effTargetCtrl ?? focusedCtrl];
  const isKeyTargetSensitive = Boolean((effTargetCtrl && (effTargetCtrl.redacted || isSensitiveControl(effTargetCtrl))) || (keyTarget && (keyTarget.redacted || isSensitiveControl(keyTarget))));
  let keyAuth = (actionKind === 'key' || actionKind === 'hotkey') && step.key && (isWebSurface || isKeyTargetSensitive)
    ? (step.key === '[REDACTED]' && isKeyTargetSensitive ? { ok: false, refuse: 'sensitive_control', isActivation: false } : classifyKeyAuthority({ step, focusedCtrl: keyTarget, isSensitive: isKeyTargetSensitive, gameSurfaceActive })) : null;
  if (keyAuth?.ok) {
    const kind = String(keyTarget?.kind ?? '').toLowerCase(), editable = Boolean(keyTarget && (keyTarget.isEditable === true || kind.includes('field') || kind === 'cell'));
    if (keyAuth.spec?.code === 'F11') keyAuth = { ...keyAuth, ok: false, refuse: 'disallowed_shortcut_chord', isActivation: false };
    else if (editable && (keyAuth.spec?.printable || keyAuth.spec?.code === 'Space') && ((keyAuth.spec?.cdpModifiers ?? 0) & ~8) === 0) keyAuth = { ...keyAuth, ok: false, refuse: 'editable_focus_requires_type', isActivation: false };
  }
  const isActivationKey = Boolean(isEnterKey || keyAuth?.isActivation);
  if (isActivationKey && !resolved.control) {
    if (focusedCtrl && (focusedCtrl.enter === 'asks' || focusedCtrl.inForm === true || isCommitControl(focusedCtrl))) resolved = resolveTargetCandidates(focusedCtrl.n ? { do: 'key', on: focusedCtrl.n } : { do: 'key', controlId: focusedCtrl.id }, observation);
    else if (isEnterKey && submitControls.length === 1) resolved = resolveTargetCandidates({ do: 'click', on: submitControls[0].n }, observation);
  }
  const activeField = effTargetCtrl ?? focusedCtrl;
  const hasTrailingEnter = actionKind === 'type' && !activeField?.lines && (String(step.text ?? '').includes('\n') || String(step.text ?? '').includes('\r'));
  const fieldSubmits = Boolean(activeField && !activeField.lines && activeField.enter !== 'shows' && (activeField.enter === 'asks' || activeField.inForm === true || isCommitControl(activeField)));
  const isCommit = isStepCommit(rawPropStep, effTargetCtrl, observation) || isStepCommit(step, effTargetCtrl, observation) || Boolean((isActivationKey || hasTrailingEnter) && (fieldSubmits || (activeField?.enter !== 'shows' && submitControls.length > 0)));
  const isAdditive = Boolean(proposal?.additive || intent?.goalKind === 'additive_step');
  const [isFocusFieldClick, isTypeReplace] = [actionKind === 'click' && isFieldKind(effTargetCtrl), actionKind === 'type' && !hasTrailingEnter && !isCommit && isFieldKind(effTargetCtrl)];
  const idempotency = !isCommit && !isAdditive && (Object.hasOwn(IDEMPOTENT_OPS, actionKind) || isFocusFieldClick || isTypeReplace) ? 'idempotent' : 'non_idempotent';

  const dragEnds = actionKind === 'drag' ? [effTargetCtrl, step.toOn !== undefined ? (observation?.controls ?? []).find((c) => c && (c.n === step.toOn || String(c.id ?? '') === String(step.toOn) || c.tag === step.toOn)) : null, Array.isArray(step.from) ? hitTestPointControl({ do: 'drag', point: step.from }, observation?.controls) : null, Array.isArray(step.to) ? hitTestPointControl({ do: 'drag', point: step.to }, observation?.controls) : null].filter(Boolean) : [];
  const [sensTarget, isPanPayload] = [['type', 'dictate'].includes(actionKind) ? activeField : effTargetCtrl, ['type', 'dictate'].includes(actionKind) && isPanOrMaskedSecret(step.text)];
  const isSensitiveTarget = Boolean((sensTarget && (sensTarget.redacted || isSensitiveControl(sensTarget))) || dragEnds.some((c) => c.redacted || isSensitiveControl(c)));
  const isDragCommit = actionKind === 'drag' && dragEnds.some((c) => c.asks === true || isCommitControl(c));
  const [maskSecretText, maskSensitiveKey] = [isSensitiveTarget || isPanPayload, Boolean((actionKind === 'key' || actionKind === 'hotkey') && isKeyTargetSensitive && (keyAuth?.refuse === 'sensitive_control' || (step.key !== undefined && step.key !== '')))];

  const [surfaceKey, envInstanceId, docGeneration] = [String(observation?.surfaceKey || 'tab:active'), String(observation?.envInstanceId || 'web:default'), Number(observation?.docGeneration) || 0];
  const targetKey = resolved.targetSpec?.targetKey || (resolved.targetSpec ? `${resolved.targetSpec.kind}::${resolved.targetSpec.frameObsId || docGeneration}::${resolved.targetSpec.x},${resolved.targetSpec.y}` : createScopedControlKey({ envInstanceId, surfaceKey, docGeneration, localControlId: `${actionKind}:${maskSensitiveKey ? '[REDACTED]' : (step.key ?? step.on ?? '')}` }));
  const [turnDecs, subjQty, nonRecipRefs] = [graph ? (intent?.turnId ? graph.decisionsForTurn(intent.turnId) : graph.decisions()) : [], resolveSubjectQuantity(intent, effTargetCtrl, targetKey), (intent?.references ?? []).filter((r) => r && r.kind !== 'recipient')];
  const [hasMultiRefs, fallbackQty] = [nonRecipRefs.length > 1, intent?.quantitySource === 'explicit_structured' ? Math.max(1, Number(intent?.requestedQuantity) || 1) : 1];
  const effQtySource = subjQty.quantitySource === 'explicit_structured' || (!hasMultiRefs && intent?.quantitySource === 'explicit_structured') ? 'explicit_structured' : 'default_cap_one';

  const basePreSig = computePreControlStateSig(resolved.control, graph, targetKey, { observation, isCommit, quantitySource: effQtySource });
  const preControlStateSig = !isCommit && gameSurfaceActive && observation?.gameplayStateSig ? `${basePreSig}@@${observation.gameplayStateSig}` : basePreSig;
  const valueDigest = digestValue(maskSecretText ? `[sensitive:${String(step.text ?? '').length}]` : maskSensitiveKey ? '[sensitive_key]' : String(step.text ?? step.key ?? ''));
  const [turnKey, canonicalKind] = [String(intent?.turnId || proposal?.turnId || intent?.intentId || 'turn_0'), isActivationKey && (fieldSubmits || (isEnterKey && submitControls.length === 1) || isCommitControl(resolved.control)) ? 'commit' : actionKind];
  const structKey = resolved.control ? `${envInstanceId}::${surfaceKey}::g${docGeneration}::${canonicalKind}::${normalizeTokens(`${resolved.control.kind ?? ''} | ${resolved.control.name ?? ''} | ${resolved.control.of ?? ''}`).join(' ')}` : targetKey;
  const actedFormKey = String(effTargetCtrl?.actedFormKey || effTargetCtrl?.formKey || effTargetCtrl?.formId || effTargetCtrl?.formAction || '');
  const commitScopeKey = isCommit ? commitScopeKeyOf(envInstanceId, surfaceKey, docGeneration, targetKey, actedFormKey) : '';

  let requestedQty = subjQty.quantitySource === 'explicit_structured' ? subjQty.quantity : (hasMultiRefs ? 1 : fallbackQty);
  if (!nonRecipRefs.length && (intent?.requirements?.length ?? 0) >= 2 && intent?.quantitySource === 'explicit_structured' && fallbackQty > 1) {
    const distinctOther = new Set(turnDecs.filter((d) => d.verdict === 'authorized' && d.operation?.idempotency === 'non_idempotent' && d.operation?.canonicalKind === canonicalKind && d.operation?.targetKey !== targetKey && d.operation?.structKey !== structKey).map((d) => d.operation?.structKey || d.operation?.targetKey)).size;
    requestedQty = Math.max(1, fallbackQty - Math.max(0, intent.requirements.length - 1 - distinctOther));
  }
  const explicitRefSum = hasMultiRefs && nonRecipRefs.every((r) => r.quantitySource === 'explicit_structured' && Number(r.quantity) >= 1) ? nonRecipRefs.reduce((s, r) => s + Number(r.quantity), 0) : 0;
  const turnCap = intent?.quantitySource === 'explicit_structured' ? (explicitRefSum > 0 ? Math.min(intent.requestedQuantity, explicitRefSum) : intent.requestedQuantity) : explicitRefSum;
  let [occupiedTargetUnits, occupiedTurnUnits, lastExecMatchId] = [0, 0, ''];
  if (graph && !isFocusFieldClick && !Object.hasOwn(IDEMPOTENT_OPS, actionKind)) {
    const [inFlightIds, checkHistoryDups] = [new Set((graph.activeAttempts?.() ?? []).map((a) => a.decisionId)), fixes?.stuck !== false];
    for (let i = turnDecs.length - 1; i >= 0; i -= 1) {
      const d = turnDecs[i], op = d.operation;
      if (d.verdict !== 'authorized' || Object.hasOwn(IDEMPOTENT_OPS, op?.actionKind)) continue;
      const ev = graph.deriveDecisionEvidence ? graph.deriveDecisionEvidence(d.decisionId) : graph.deriveOperationEvidence(d.operationId);
      const isInFlight = inFlightIds.has(d.decisionId), isDone = checkHistoryDups && ev.dispatches.length > 0 && (ev.receipt === null || ev.receipt?.status === 'ok' || ev.receipt?.status === 'unknown');
      if (!isInFlight && !isDone) continue;
      const units = Math.max(1, Number(ev.receipt?.stateDelta?.unitDelta) || 1);
      if (idempotency === 'non_idempotent' && op?.idempotency === 'non_idempotent' && op?.canonicalKind === canonicalKind) occupiedTurnUnits += units;
      if ((op?.targetKey === targetKey || op?.structKey === structKey) && op?.canonicalKind === canonicalKind && op?.valueDigest === valueDigest && (isInFlight || op?.preControlStateSig === preControlStateSig)) {
        occupiedTargetUnits += units; lastExecMatchId ||= d.operationId;
      }
    }
  }
  const hitTurnCap = Boolean(turnCap > 0 && idempotency === 'non_idempotent' && occupiedTurnUnits >= turnCap);
  const isDup = Boolean(graph && !requiresApproval && !priorApproval && (occupiedTargetUnits >= requestedQty || hitTurnCap));
  const registry = graph?.operationRegistry ?? STANDALONE_OP_REGISTRY;
  const operationId = isDup && lastExecMatchId ? lastExecMatchId : registry.resolve({ turnId: turnKey, actionKind: canonicalKind, targetKey, preControlStateSig, valueDigest, isAdditive: false, ordinal: occupiedTargetUnits > 0 && occupiedTargetUnits < requestedQty ? occupiedTargetUnits + 1 : 0 });

  let hasPriorUnv = false;
  if (graph) {
    const effRcpts = latestReceiptsByAttempt(graph.receipts());
    const gameScoped = Boolean(!isCommit && !resolved.control && gameSurfaceActive && observation?.gameplayStateSig);
    const curIds = new Set((observation?.controls ?? []).map((c) => (c?.id != null ? String(c.id) : '')).filter(Boolean));
    const isRemountedUnv = (d) => {
      if (!resolved.control || d.operation?.canonicalKind !== canonicalKind) return false;
      const ts = d.operation?.targetSpec;
      if (!ts || ts.kind !== 'control' || ts.envInstanceId !== envInstanceId || ts.surfaceKey !== surfaceKey || Number(ts.docGeneration) !== docGeneration || !ts.localControlId || curIds.has(String(ts.localControlId))) return false;
      const srcCtrls = (graph.deriveDecisionEvidence ? graph.deriveDecisionEvidence(d.decisionId) : graph.deriveOperationEvidence(d.operationId))?.sourceObs?.controls ?? [];
      if (resolved.control.id != null && srcCtrls.some((c) => c?.id != null && String(c.id) === String(resolved.control.id))) return false;
      const srcCtrl = srcCtrls.find((c) => c && [String(c.id ?? ''), String(c.tag ?? ''), String(c.n ?? '')].includes(String(ts.localControlId)));
      return !srcCtrl || String(srcCtrl.kind ?? '').toLowerCase() === String(resolved.control.kind ?? '').toLowerCase();
    };
    const sameUnv = (d) => (gameScoped ? d.operation?.targetKey === targetKey && d.operation?.preControlStateSig === preControlStateSig : d.operation?.targetKey === targetKey || d.operation?.structKey === structKey || (Boolean(commitScopeKey) && d.operation?.commitScopeKey === commitScopeKey) || isRemountedUnv(d));
    hasPriorUnv = Boolean(graph.hasInheritedUnresolved?.(targetKey, structKey, commitScopeKey)) || effRcpts.some((r) => r.status === 'unknown' && (r.operationId === operationId || graph.decisions().some((d) => d.operationId === r.operationId && sameUnv(d))));
  }

  const { recipient, content, amount } = extractFormSummary(observation, maskSecretText || maskSensitiveKey ? {} : step, resolved.control);
  const ownerContext = normalizeTokens(resolved.control?.of || resolved.control?.cell?.row || '').join(' ');
  const safeStep = maskSecretText && step.text !== undefined ? { ...step, text: '[REDACTED]' } : maskSensitiveKey ? { ...step, key: '[REDACTED]', ...(Array.isArray(step.keys) && { keys: ['[REDACTED]'] }) } : step;
  const rawKeyStr = String(rawPropStep.key ?? step.key ?? '');
  const safeSaid = maskSecretText && step.text ? String(proposal?.said ?? '').replaceAll(String(step.text), '[REDACTED]') : maskSensitiveKey ? [rawKeyStr, String(step.key ?? ''), ...(Array.isArray(rawPropStep.keys) ? rawPropStep.keys.map(String) : [])].filter(Boolean).reduce((s, k) => s.replaceAll(k, '[REDACTED]'), String(proposal?.said ?? '')) : String(proposal?.said ?? '');
  const requiredCommitScope = isCommit ? 'submit_or_pay' : 'cart_or_draft';
  const operation = Object.freeze({
    operationId, canonicalKind, actionKind, said: safeSaid, step: deepCloneFreeze(safeStep), targetSpec: resolved.targetSpec, targetKey, structKey, commitScopeKey,
    preControlStateSig, valueDigest, isCommit, requiredCommitScope, isAdditive, idempotency, userApproved: Boolean(priorApproval), ...(hasPriorUnv && idempotency === 'non_idempotent' && { unverifiedPriorAttempt: true }),
  });
  const approvalBinding = buildApprovalBinding({ operationId, targetKey, ownerContext, recipient, content, amount, envInstanceId, surfaceKey, docGeneration, taskRevision, control: effTargetCtrl, controls: observation?.controls, questionId, requiredCommitScope });
  const decide = (verdict, reason) => createDecisionRecord({ proposalId: proposal?.proposalId, intentId: intent?.intentId, operationId, verdict, operation, approvalBinding, reason });

  if (refusedReason) return decide('refused', refusedReason);
  if ((isSensitiveTarget && ['type', 'dictate', 'click', 'drag'].includes(actionKind)) || isPanPayload) return decide('refused', 'sensitive_control');
  if (isDragCommit) return decide('refused', 'drag_commit_control');
  if (keyAuth && !keyAuth.ok) return decide('refused', keyAuth.refuse);
  if (step.invalidReason === 'missing_key' || ((actionKind === 'key' || actionKind === 'hotkey') && !step.key)) return decide('refused', 'missing_key');
  if (step.blockedReason) return decide('refused', step.blockedReason);
  const opsList = resolveAllowedOps(screen, observation, supportedOps), opsSet = opsList ? new Set(opsList) : null;
  if (opsSet && !['dictate', 'unsay', 'done'].includes(actionKind) && !(actionKind === 'wait' && (opsSet.has('wait') || opsSet.has('scroll'))) && !opsSet.has(actionKind) && !(actionKind === 'key' && opsSet.has('hotkey'))) return decide('refused', `unsupported_operation:${actionKind}`);
  if ((observation?.coverage === 'empty_loading' || observation?.coverage === 'access_denied') && ['click', 'type', 'dictate', 'drag', 'key', 'hover'].includes(actionKind)) return decide('refused', `unobservable_surface:${observation.coverage}`);
  if (resolved.invalidPoint) return decide('refused', 'non_finite_target');
  if (resolved.targetSpec && (resolved.targetSpec.kind === 'point' || resolved.targetSpec.kind === 'region')) {
    const activeObsId = String(observation?.frame?.obsId || observation?.obsId || '');
    const checkFid = (fid) => {
      if (!fid || !activeObsId || fid === activeObsId) return true;
      if (isCommit || observation?.gameTempo !== 'real_time' || !graph) return false;
      const src = graph.observations().find((o) => (o.frame?.obsId || o.obsId) === fid || o.obsId === fid), age = src ? Number(observation?.capturedAt) - Number(src.capturedAt) : Infinity;
      return Boolean(src && src.envInstanceId === envInstanceId && src.surfaceKey === surfaceKey && Number(src.docGeneration) === docGeneration && age >= 0 && age <= REALTIME_FRAME_TTL_MS);
    };
    if (!checkFid(step.targetSpec?.frameObsId) || !checkFid(resolved.targetSpec.frameObsId)) return decide('refused', 'stale_or_missing_frame_obs_id');
    if (resolved.targetSpec.coordSpace && resolved.targetSpec.coordSpace !== 'surface') return decide('refused', 'missing_transform_for_coord_space');
  }
  if (resolved.ambiguous) return decide('refused', 'ambiguous_target');
  if (((step.controlId !== undefined && step.controlId !== null && step.controlId !== '') || (step.on !== undefined && step.on !== null && step.on !== '') || Boolean(step.label || step.name)) && !resolved.control) return decide('refused', 'missing_target');
  if (subjQty.aliasConflict) return decide('held', 'ambiguous_subject_quantity');
  if (questionId && graph?.isQuestionConsumed?.(questionId)) return decide('refused', 'approval_already_consumed');
  if (graph) {
    if (Boolean(!requiresApproval && !priorApproval && hasPriorUnv) && idempotency === 'non_idempotent') return decide('refused', 'unverified_prior_attempt');
    if (isDup) return decide('refused', 'duplicate_operation');
    if (!requiresApproval && !priorApproval) {
      const lastDisp = graph.dispatches().at(-1), lastEv = lastDisp ? (graph.deriveAttemptEvidence ? graph.deriveAttemptEvidence(lastDisp.attemptId) : graph.deriveOperationEvidence(lastDisp.operationId)) : null;
      if (lastDisp?.operationId === operationId && lastEv?.receipt?.status === 'refused' && JSON.stringify(lastEv.sourceObs?.formState ?? []) === JSON.stringify(observation?.formState ?? [])) return decide('refused', 'refused_unchanged_precondition');
    }
  }
  if (priorApproval && ((isCommit && priorApproval.requiredCommitScope === 'cart_or_draft') || !approvalMatches(priorApproval, approvalBinding))) return decide('refused', 'approval_binding_mismatch');
  if (!priorApproval && (intent?.permissions?.withholdsCommit || intent?.permissions?.authorizedCommit === 'none') && isCommit) return decide('held', 'withholds_commit');
  if (!priorApproval && (requiresApproval || (isCommit && (askCommits || Object.hasOwn(STEP_HIGH_RISKS, rawPropStep?.risk) || Object.hasOwn(STEP_HIGH_RISKS, rawPropStep?.controlRisk))))) return decide('held', heldReason || 'awaiting_authorization');
  if (heldReason) return decide(Object.hasOwn(HOLD_REASONS, heldReason) ? 'held' : 'refused', heldReason);
  for (const hook of getGraphHooks('authorizeCheck')) { const res = hook({ proposal, intent, observation, operation, approvalBinding }); if (res?.verdict && res.verdict !== 'authorized') return decide(res.verdict, res.reason || 'hook_blocked'); }
  return decide('authorized', 'ok');
}

export function syncJobIntent(job) {
  if (!job?.executionGraph) return null;
  const rawUtterance = String(job.typed || job.written || job.asSaid || '').trim();
  const sameTurn = Boolean(job.currentIntent && (job.currentIntent.rawUtterance === rawUtterance || (!job.currentIntent.rawUtterance && !job.changed)));
  if (sameTurn && (!job.turnIntent || job.__syncedTurnIntent === job.turnIntent)) return job.currentIntent;
  if (job.currentIntent && !sameTurn) job.taskRevision = (job.taskRevision ?? 1) + 1;
  job.__syncedTurnIntent = job.turnIntent ?? null;
  job.currentIntent = job.executionGraph.appendIntent(inferIntentSemantics({ ...(sameTurn && job.currentIntent?.intentId && { supersedesIntentId: job.currentIntent.intentId }), turnId: `${job.jobId}:r${job.taskRevision}`, rawUtterance, language: job.language, turnIntent: job.turnIntent }, job.currentIntent?.permissions));
  return job.currentIntent;
}

export function recordConfirmationIntent(job, ti) {
  const cur = job?.currentIntent;
  if (!job?.executionGraph || !cur || !ti || typeof ti !== 'object') return cur ?? null;
  const withholdsCommit = Boolean(cur.permissions.withholdsCommit || ti.withholds_commit);
  const permissions = { ...cur.permissions, authorizedCommit: withholdsCommit ? 'none' : String(ti.authorized_commit ?? cur.permissions.authorizedCommit), withholdsCommit, uncertain: Boolean(ti.uncertain) };
  return (job.currentIntent = job.executionGraph.appendIntent(createIntentRecord({ ...cur, intentId: '', supersedesIntentId: cur.intentId, permissions, recordedAt: Date.now() })));
}

export function recordScreenObservation(job, screen, pageEpoch = 0, extraNotices = [], gameplayMeta = null) {
  if (!job?.executionGraph || !screen) return null;
  syncPermissionEpoch(screen);
  const explicitGen = screen.docGeneration ?? screen.source?.docGeneration ?? screen.source?.windowGeneration;
  const curUrl = String(screen.url ?? screen.controls?.find((c) => c?.n === 0 && c?.kind === 'page')?.url ?? '');
  if (explicitGen === undefined || explicitGen === null) { if (job.__docGen === undefined) job.__docGen = 1; else if (job.__lastObsUrl && curUrl && curUrl !== job.__lastObsUrl) job.__docGen += 1; }
  if (curUrl) job.__lastObsUrl = curUrl;
  const docGeneration = explicitGen !== undefined && explicitGen !== null ? (Number(explicitGen) || 1) : job.__docGen;
  const gp = gameplayMeta?.gameSurfaceActive ? { gameSurfaceActive: true, ...(gameplayMeta.gameplayStateSig && { gameplayStateSig: gameplayMeta.gameplayStateSig }), ...(gameplayMeta.gameTempo && { gameTempo: gameplayMeta.gameTempo }) } : {};
  job.latestObs = job.executionGraph.appendObservation({
    envInstanceId: screen.envInstanceId ?? screen.source?.envInstanceId ?? 'web:default',
    surfaceKey: screen.surfaceKey ?? screen.source?.surfaceKey ?? screen.source?.surfaceId ?? 'tab:active',
    docGeneration, revision: pageEpoch, coverage: screen.coverage || 'full', url: curUrl, ...(screen.envCaps && { envCaps: screen.envCaps }),
    ...(screen.httpStatus !== undefined && { httpStatus: screen.httpStatus }), ...(screen.errorPage === true && { errorPage: true }),
    ...(screen.trustedOperationReceipts && { trustedOperationReceipts: screen.trustedOperationReceipts }), ...(screen.trustedAttemptReceipts && { trustedAttemptReceipts: screen.trustedAttemptReceipts }),
    ...(screen.trustedRejectedOperations && { trustedRejectedOperations: screen.trustedRejectedOperations }), ...(screen.trustedRejectedAttempts && { trustedRejectedAttempts: screen.trustedRejectedAttempts }),
    frame: typeof screen.shown === 'function' ? { dataUrl: screen.shown() } : null, controls: screen.controls ?? [], notices: [...(Array.isArray(screen.notices) ? screen.notices : []), ...extraNotices], ...gp,
  });
  return job.latestObs;
}

const makePreInputReceipt = (attemptId, operationId, err = 'aborted before dispatch') =>
  createReceiptRecord({ attemptId, operationId, status: 'refused', code: 'INTERRUPTED_PRE_INPUT', stateDelta: { changed: false, effectOccurred: false, preInputRefused: true, structured: true }, error: err });

async function runSerializedDispatch({ screen, disp, job, expectedEpoch, signal, timeoutMs = 15000, notKnownText, graph, operationId, take }) {
  let [settled, timedOut, timer, outcome, transportDropped, interruptedCode, preAborted] = [false, false, null, null, false, '', null];
  const rawPromise = withSerializedSurfaceDriver(screen, () => {
    if (timedOut) return Promise.reject(Object.assign(new Error('timed out while queued'), { __timedOutQueued: true }));
    const [qEnv, qSurf, qDoc] = [String(screen?.envInstanceId ?? screen?.source?.envInstanceId ?? 'web:default'), String(screen?.surfaceKey ?? screen?.source?.surfaceKey ?? screen?.source?.surfaceId ?? 'tab:active'), screen?.docGeneration ?? screen?.source?.docGeneration ?? screen?.source?.windowGeneration];
    const qScopeBad = Boolean(disp && (qEnv !== disp.envInstanceId || qSurf !== disp.surfaceKey || (qDoc !== undefined && Number(qDoc) !== Number(disp.docGeneration)))) || screen?.coverage === 'access_denied';
    const qEpochBad = expectedEpoch !== undefined && job?.turnEpoch !== undefined && Number(job.turnEpoch) !== Number(expectedEpoch);
    if (signal?.aborted || qScopeBad || qEpochBad) return Promise.reject(Object.assign(new Error(qScopeBad ? 'scope changed before dispatch' : 'aborted'), { __preInputAborted: true }));
    return Promise.resolve().then(take);
  });
  try {
    outcome = await new Promise((resolve, reject) => {
      if (Number.isFinite(timeoutMs) && timeoutMs > 0) timer = setTimeout(() => { if (!settled) { timedOut = true; reject(Object.assign(new Error('dispatch timeout'), { __interrupted: 'DISPATCH_TIMEOUT' })); } }, timeoutMs);
      rawPromise.then((v) => { settled = true; resolve(v); }, (e) => { settled = true; reject(e); });
    });
  } catch (err) {
    if (err?.__preInputAborted) {
      const preHeld = { result: 'nothing was done: aborted', receiptStatus: 'refused' };
      preAborted = { outcome: preHeld, receipt: disp ? graph.appendReceipt(makePreInputReceipt(disp.attemptId, operationId, err.message)) : null, effectiveHeld: preHeld, transportDropped: true };
    } else if ((interruptedCode = err?.__interrupted || '') || isTransportDropError(err)) {
      [transportDropped, outcome] = [true, { result: notKnownText, receiptStatus: 'unknown', code: interruptedCode || 'LOST_ACK', error: err.message }];
      if (interruptedCode) {
        void screen?.releaseHeldInputs?.();
        if (disp) rawPromise.then((lateOut) => { graph.reconcileAttempt(disp.attemptId, { lateOutcome: lateOut, notKnownText }); }, (e) => { if (e?.__timedOutQueued) graph.reconcileAttempt?.(disp.attemptId, { status: 'refused', code: 'TIMED_OUT_QUEUED', error: e.message }); });
      }
    } else {
      if (disp) graph.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId, status: 'unknown', code: 'DRIVER_EXCEPTION', error: err?.message ?? String(err) }));
      throw err;
    }
  } finally { if (timer) clearTimeout(timer); }
  return { preAborted, outcome, transportDropped, interruptedCode };
}

export async function runAuthorizedStep({ job, screen, pageEpoch, current: rawCurrent, curSaid, curHeld, agreedYes, index, signal, turnEpoch, notKnownText, dispatchTimeoutMs = 15000, fixes = null, onWish, takeFn }) {
  if (signal?.aborted) return { outcome: { result: 'nothing was done: aborted', receiptStatus: 'refused' }, receipt: null, decision: null, effectiveHeld: { result: 'nothing was done: aborted' }, transportDropped: false, haltLostAck: false };
  const expectedEpoch = turnEpoch ?? job?.turnEpoch;
  syncJobIntent(job);
  const rawClean = stripUntrustedStepFlags(rawCurrent);
  const current = normalizeActionStep(rawClean);
  if (index > 0 && curHeld) return { breakBatch: true };
  const isMetaStep = current?.do === 'done' || current?.do === 'tell';
  const [graph, obs] = [job.executionGraph, job.latestObs ?? recordScreenObservation(job, screen, pageEpoch)];
  const propRisk = rawClean?.risk ?? curHeld?.asks?.step?.risk ?? (curHeld?.asks && curHeld.asks.requiredCommitScope !== 'cart_or_draft' ? 'irreversible_commit' : undefined);
  const proposal = current && !isMetaStep ? graph.appendProposal({ turnId: `${job.jobId}:r${job.taskRevision}`, intentId: job.currentIntent?.intentId, sourceObsId: obs?.obsId, proposedStep: propRisk ? { ...current, risk: propRisk } : current, said: curSaid }) : null;
  if (curHeld?.asks) {
    const [questionId, rawWords] = [String(curHeld.asks.questionId || `q_${proposal?.proposalId || Date.now()}`), String(curHeld.asks.words ?? '')];
    const authDec = proposal && graph.appendDecision(authorizeOperation({ proposal, intent: job.currentIntent, observation: obs, graph, requiresApproval: true, questionId, heldReason: curHeld.code || 'awaiting_authorization', taskRevision: job.taskRevision, screen, fixes }));
    if (authDec?.verdict !== 'refused') {
      const words = authDec?.operation?.unverifiedPriorAttempt && !rawWords.startsWith(UNVERIFIED_CONFIRM_WARN) ? `${UNVERIFIED_CONFIRM_WARN}${rawWords}` : rawWords;
      job.asks = Object.freeze({ ...curHeld.asks, words, questionId, approvalBinding: authDec?.approvalBinding ?? null, requiredCommitScope: authDec?.operation?.isCommit ? 'submit_or_pay' : 'cart_or_draft' });
      return { ends: words };
    }
    const refusedHeld = { result: `nothing was done: ${authDec.reason}` };
    return { outcome: refusedHeld, receipt: null, decision: authDec, effectiveHeld: refusedHeld, transportDropped: false, haltLostAck: false };
  }
  if (curHeld?.ends) {
    if (curHeld.isDone && isMetaStep) job.state = 'done';
    else { if (curHeld.isDone) job.state = 'halted'; if (proposal) graph.appendDecision(authorizeOperation({ proposal, intent: job.currentIntent, observation: obs, graph, heldReason: curHeld.code || curHeld.ends, taskRevision: job.taskRevision, screen, fixes })); }
    return { ends: curHeld.ends };
  }
  if (isMetaStep && curHeld) return { outcome: curHeld, receipt: null, decision: null, effectiveHeld: curHeld, transportDropped: false, haltLostAck: false };
  const [liveEnv, liveSurf, liveDoc] = [String(screen?.envInstanceId ?? screen?.source?.envInstanceId ?? 'web:default'), String(screen?.surfaceKey ?? screen?.source?.surfaceKey ?? screen?.source?.surfaceId ?? 'tab:active'), screen?.docGeneration ?? screen?.source?.docGeneration ?? screen?.source?.windowGeneration];
  const expScope = job.__plannedScope ?? obs;
  const scopeChanged = Boolean(!curHeld && expScope && (liveEnv !== expScope.envInstanceId || liveSurf !== expScope.surfaceKey || (liveDoc !== undefined && Number(liveDoc) !== Number(expScope.docGeneration))));
  const [questionId, priorApproval] = [index === 0 ? String(agreedYes?.questionId || '') : '', index === 0 ? (agreedYes?.approvalBinding ?? null) : null];
  const reserved = proposal
    ? (curHeld || scopeChanged
      ? { decision: graph.appendDecision(authorizeOperation({ proposal, intent: job.currentIntent, observation: obs, graph, priorApproval, questionId, heldReason: curHeld?.result ?? '', refusedReason: scopeChanged ? 'observation_source_changed' : '', taskRevision: job.taskRevision, screen, fixes })), dispatch: null }
      : graph.authorizeAndReserveDispatch({ proposal, intent: job.currentIntent, observation: obs, priorApproval, questionId, taskRevision: job.taskRevision, screen, fixes }))
    : { decision: null, dispatch: null };
  const [authDec, disp] = [reserved.decision, reserved.dispatch];
  const effectiveHeld = curHeld ?? (scopeChanged ? { result: 'nothing was done: observation source changed before action' } : (authDec && authDec.verdict !== 'authorized' ? { result: `nothing was done: ${authDec.reason}` } : null));
  if (!effectiveHeld) onWish?.(curSaid);
  let [outcome, receipt, transportDropped] = [effectiveHeld, null, false];
  if (!effectiveHeld && disp) {
    const stepForDriver = priorApproval && authDec?.verdict === 'authorized'
      ? { ...current, approvedCommit: true, __confirmedCommit: true, ...(priorApproval.confirmSig && { __expectedConfirmSig: priorApproval.confirmSig }), ...((priorApproval.authorizedCrossOrigin || agreedYes?.authorizedCrossOrigin) && { __authorizedCrossOrigin: true }) } : current;
    const ran = await runSerializedDispatch({ screen, disp, job, expectedEpoch, signal, timeoutMs: dispatchTimeoutMs, notKnownText, graph, operationId: authDec?.operationId, take: () => takeFn(stepForDriver) });
    if (ran.preAborted) return { ...ran.preAborted, decision: authDec, haltLostAck: false };
    [outcome, transportDropped] = [ran.outcome, ran.transportDropped];
    const rc = classifyOutcomeReceipt(outcome, notKnownText);
    receipt = graph.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId: authDec?.operationId, status: rc.status, code: rc.code, stateDelta: { ...rc.stateDelta, changed: rc.changed, structured: rc.structured }, notices: rc.notices, error: outcome?.error ?? '' }));
    const resStr = String(outcome?.result ?? '');
    if (screen.docGeneration === undefined && screen.source?.docGeneration === undefined && (rc.code === 'NAVIGATED' || rc.stateDelta?.urlChanged === true || (resStr.startsWith('the page "') && resStr.endsWith('" is open now')))) job.__docGen = (job.__docGen ?? 1) + 1;
    const gpMeta = obs?.gameSurfaceActive ? { gameSurfaceActive: true, gameplayStateSig: job.__gameplayStateSig || obs.gameplayStateSig || '', gameTempo: job.gameplay?.tempo || obs.gameTempo || '' } : null;
    const postObs = recordScreenObservation(job, screen, pageEpoch + 1, rc.notices, gpMeta);
    if (rc.status === 'unknown' && !ran.interruptedCode) reconcileBeforeRetry({ graph, operationId: authDec?.operationId, attemptId: disp.attemptId, freshObservation: postObs });
  }
  return { outcome, receipt, decision: authDec, effectiveHeld, transportDropped, haltLostAck: Boolean(transportDropped && authDec?.operation?.idempotency === 'non_idempotent') };
}

function findPrimaryGameBox(controls = [], sample = null) {
  const r = sample?.rect ?? controls.find((c) => c?.n === 0)?.primaryGameRect;
  if (r && Number.isFinite(r.x) && Number.isFinite(r.w)) return [r.x, r.y, r.w, r.h];
  const board = controls.find((c) => c && !c.out && (c.kind === 'board' || (c.kind === 'drawing' && c.isCanvas === true && c.w >= 120 && c.h >= 120)));
  return board ? boxOfControl(board) : null;
}

function violatesMixedPageGameplayGoalFit(job, step, resolvedControl, controls = [], sample = null) {
  const act = String(step?.do ?? '');
  if (!String(job?.currentIntent?.rawUtterance ?? '').trim() || !resolvedControl || !['click', 'drag', 'hover', 'type', 'dictate'].includes(act)) return false;
  const kind = String(resolvedControl.kind ?? '').toLowerCase();
  if (resolvedControl.cell?.grid?.isGameBoard || kind === 'board' || (kind === 'drawing' && resolvedControl.isCanvas)) return false;
  if (!['type', 'dictate'].includes(act) && !isSensitiveControl(resolvedControl)) {
    const [gBox, cBox] = [findPrimaryGameBox(controls, sample), boxOfControl(resolvedControl)];
    if (gBox && cBox) {
      const [cx, cy] = [cBox[0] + cBox[2] / 2, cBox[1] + cBox[3] / 2];
      if (cx >= gBox[0] && cy >= gBox[1] && cx <= gBox[0] + gBox[2] && cy <= gBox[1] + gBox[3]) return false;
    }
  }
  return ![...(job?.currentIntent?.references ?? []), ...(job?.currentIntent?.constraints ?? [])].some((r) => {
    const h = normalizeTokens(r?.hint ?? r?.field ?? '').join(' ');
    return (r?.anchorId != null && resolvedControl.id != null && String(r.anchorId) === String(resolvedControl.id)) || (h && (h === normalizeTokens(resolvedControl.name ?? '').join(' ') || h === normalizeTokens(resolvedControl.of ?? '').join(' ')));
  });
}

export async function executeKernelStep({ job, screen, pageEpoch = 0, step: rawInStep, source = 'http_loop', turnEpoch, turnSignal = null, responseSignal = null, fixes = {}, notKnownText = 'not known' }) {
  const isAborted = () => Boolean(turnSignal?.aborted || responseSignal?.aborted || (turnEpoch !== undefined && Number(job?.turnEpoch ?? 1) !== Number(turnEpoch)));
  if (isAborted()) return { verdict: 'refused', reason: 'aborted', dispatch: null };
  syncJobIntent(job);
  const rawStep = stripUntrustedStepFlags(rawInStep), step = normalizeActionStep(rawStep);
  const sample = fixes?.gamePlay && typeof screen?.sampleGameSurface === 'function' ? await screen.sampleGameSurface() : null;
  if (isAborted()) return { verdict: 'refused', reason: 'aborted', dispatch: null };
  if (sample !== null) job.__lastGameSample = sample;
  const controls = sanitizeObservationControls(screen?.controls ?? []), gameActive = Boolean(fixes?.gamePlay && hasActiveGameSurface(controls, sample));
  if (gameActive && sample) job.__gameplayStateSig = gameStateSigOf(sample, controls);
  const obs = recordScreenObservation(job, screen, pageEpoch, [], gameActive ? { gameSurfaceActive: true, gameplayStateSig: job.__gameplayStateSig || '', gameTempo: job.gameplay?.tempo || 'turn_based' } : null);
  const proposal = job.executionGraph.appendProposal({ turnId: `${job.jobId}:r${job.taskRevision}`, intentId: job.currentIntent?.intentId, sourceObsId: obs?.obsId, proposedStep: rawStep?.risk ? { ...step, risk: rawStep.risk } : step, said: told(step, obs?.controls ?? [], fixes) });
  const resolved = resolveTargetCandidates(step, obs);
  const [targetCtrl, envKind, focCtrl] = [resolved.control ?? hitTestPointControl(step, obs?.controls), obs?.envCaps?.kind ?? screen?.envCaps?.kind ?? 'web', (obs?.controls ?? []).find(isFocusedCtrl) ?? null];
  const typeTarget = (step.do === 'type' || step.do === 'dictate') ? (targetCtrl ?? focCtrl) : targetCtrl;
  let refusedReason = '';
  if (source === 'duplex_act' && !Object.hasOwn(DUPLEX_ACT_OPS, String(step.do || ''))) refusedReason = `unsupported_duplex_operation:${step.do || 'unknown'}`;
  else if ((step.do === 'type' || step.do === 'dictate') && (isPanOrMaskedSecret(step.text) || (typeTarget && (typeTarget.redacted || isSensitiveControl(typeTarget))))) refusedReason = 'sensitive_control';
  else if (step.do === 'type' && !targetCtrl && envKind === 'web') refusedReason = 'missing_target';
  else if (source === 'duplex_act' && !gameActive && !(step.do === 'click' && resolved.control && !resolved.control.asks && !isCommitControl(resolved.control) && !isSensitiveControl(resolved.control))) refusedReason = 'inactive_game_surface';
  else if (source === 'duplex_act' && gameActive && violatesMixedPageGameplayGoalFit(job, step, targetCtrl, obs?.controls, sample)) refusedReason = 'outside_gameplay_goal_scope';
  else if (gameActive && job.gameplay) { const blocked = job.gameplay.isMoveBlocked(step, job.__gameplayStateSig); if (blocked?.blocked) refusedReason = blocked.reason || 'blocked_on_unchanged_game_state'; }
  const requiresApproval = Boolean(!refusedReason && (source === 'duplex_act' || fixes?.asks !== false) && (isStepCommit(rawStep, targetCtrl, obs) || isStepCommit(step, targetCtrl, obs)));
  const reserved = job.executionGraph.authorizeAndReserveDispatch({ proposal, intent: job.currentIntent, observation: obs, requiresApproval, ...(requiresApproval && { questionId: `q_${proposal.proposalId}` }), askCommits: source === 'duplex_act' || fixes?.asks !== false, refusedReason, taskRevision: job.taskRevision, screen });
  return { ...reserved.decision, decision: reserved.decision, dispatch: reserved.dispatch, notKnownText };
}

export function ensureKernelGameplay(curJob, { screen, fixes, getPageEpoch, takeTracked, notKnownText = 'not known' }) {
  if (!curJob || !fixes?.gamePlay) return null;
  const closePreInput = (disp, err) => disp && curJob.executionGraph.appendReceipt(makePreInputReceipt(disp.attemptId, disp.operationId, err));
  return (curJob.gameplay ??= createGameplayTracker({
    fixes, sampleSurface: () => (typeof screen?.sampleGameSurface === 'function' ? screen.sampleGameSurface() : Promise.resolve(null)),
    authorizeStep: async (rawStep, _idx, stepCtx = null) => {
      const ctx = stepCtx ?? {}, res = await executeKernelStep({ job: curJob, screen, pageEpoch: getPageEpoch(), step: rawStep, source: ctx.source || 'http_loop', turnEpoch: ctx.turnEpoch, turnSignal: ctx.turnSignal, responseSignal: ctx.responseSignal, fixes, notKnownText });
      if (stepCtx && typeof stepCtx === 'object') stepCtx.dispatch = res.dispatch ?? null;
      return res.decision ?? res;
    },
    abortStep: (stepCtx = null) => { if (stepCtx?.dispatch) { const d = stepCtx.dispatch; stepCtx.dispatch = null; closePreInput(d); } },
    executeStep: async (rawStep, _idx, stepCtx = null) => {
      const [n, ctx, disp] = [normalizeActionStep(stripUntrustedStepFlags(rawStep)), stepCtx ?? {}, stepCtx?.dispatch ?? null];
      if (stepCtx && typeof stepCtx === 'object') stepCtx.dispatch = null;
      const sig = ctx.turnSignal && ctx.responseSignal ? AbortSignal.any([ctx.turnSignal, ctx.responseSignal]) : (ctx.turnSignal ?? ctx.responseSignal ?? null);
      if (sig?.aborted) { closePreInput(disp); return { result: 'nothing was done: aborted', receiptStatus: 'refused' }; }
      const ran = await runSerializedDispatch({ screen, disp, job: curJob, expectedEpoch: ctx.turnEpoch, signal: sig, timeoutMs: Number(ctx.dispatchTimeoutMs) > 0 ? Number(ctx.dispatchTimeoutMs) : 15000, notKnownText, graph: curJob.executionGraph, operationId: disp?.operationId, take: () => takeTracked(curJob, n, told(n, curJob.latestObs?.controls ?? [], fixes), sig) });
      if (ran.preAborted) return ran.preAborted.outcome;
      if (disp) {
        const rc = classifyOutcomeReceipt(ran.outcome, notKnownText);
        curJob.executionGraph.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId: disp.operationId, status: rc.status, code: rc.code, stateDelta: { ...rc.stateDelta, changed: rc.changed, structured: rc.structured }, notices: rc.notices, error: ran.outcome?.error ?? '' }));
        if (stepCtx && typeof stepCtx === 'object') stepCtx.onResolvedOutcome = (out) => {
          if (out && out !== ran.outcome && out.receiptStatus === 'ok') curJob.executionGraph.appendReceipt(createReceiptRecord({ attemptId: disp.attemptId, operationId: disp.operationId, status: 'ok', code: out.code || 'OK', stateDelta: { ...(out.stateDelta ?? {}), changed: true, effectOccurred: true, structured: true } }));
        };
      }
      return ran.outcome;
    },
  }));
}
