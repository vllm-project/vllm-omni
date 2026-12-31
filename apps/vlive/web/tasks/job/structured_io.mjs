// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex structured DOM OutcomeIR builders, causal ReceiptRecord & lost-ack reconciliation, drag endpoint checks, live watch, and progress lease.
import { hasDeliveryProof, isCommitControl, isSensitiveControl } from '../../lib/observation_store.mjs';
import { createReceiptRecord, LOST_ACK_MESSAGE, normalizeNotice, registerGraphHook, VERIFICATION_STATUS } from '../../lib/records.mjs';
import { normalizeTokens, numericValuesEqual } from '../../lib/text.mjs';

export const OUTCOME_CODES = Object.freeze({
  OK: 'OK', NO_CHANGE: 'NO_CHANGE', NAVIGATED: 'NAVIGATED', PENDING_NAVIGATION: 'PENDING_NAVIGATION', SCROLLED: 'SCROLLED', SCROLL_AT_BOUND: 'SCROLL_AT_BOUND',
  SELECT_NEEDS_VALUE: 'SELECT_NEEDS_VALUE', ALREADY_SET: 'ALREADY_SET', MODIFIER_SELECT_ALL: 'MODIFIER_SELECT_ALL',
  UNREACHABLE: 'UNREACHABLE', REFUSED: 'REFUSED', HUMAN_CHALLENGE_DEFERRED: 'HUMAN_CHALLENGE_DEFERRED', VALIDATION_ERROR: 'VALIDATION_ERROR', HTTP_ERROR: 'HTTP_ERROR', UNKNOWN: 'UNKNOWN',
});
export const [MAX_LIVE_WATCH_POLLS, MAX_LEASE_STEPS, MAX_STALL_STEPS] = [15, 120, 10];
const SCREEN_WATCH_STATE = new WeakMap();
const VALID_CODES = new Set(Object.values(OUTCOME_CODES));
const REFUSED_CODES = new Set([OUTCOME_CODES.REFUSED, OUTCOME_CODES.HUMAN_CHALLENGE_DEFERRED, OUTCOME_CODES.SELECT_NEEDS_VALUE, OUTCOME_CODES.UNREACHABLE]);
const NOOP_CODES = new Set([OUTCOME_CODES.NO_CHANGE, OUTCOME_CODES.ALREADY_SET, OUTCOME_CODES.SCROLL_AT_BOUND, OUTCOME_CODES.PENDING_NAVIGATION]);
const OK_CODES = new Set([OUTCOME_CODES.OK, OUTCOME_CODES.NAVIGATED, OUTCOME_CODES.SCROLLED, OUTCOME_CODES.MODIFIER_SELECT_ALL]);
const HTTP_ERR_NUMS = new Set(['400', '401', '403', '404', '408', '409', '422', '429', '500', '502', '503', '504']);

export function createStateDelta(raw = {}) {
  const d = raw && typeof raw === 'object' ? raw : {};
  return {
    urlChanged: Boolean(d.urlChanged), scrollChanged: Boolean(d.scrollChanged), valueChanged: Boolean(d.valueChanged), domMutated: Boolean(d.domMutated),
    ...(d.liveWatchMutated && { liveWatchMutated: true }),
    ...(d.approvalStale && { approvalStale: true }), ...(d.interceptedCommit && { interceptedCommit: true }),
    ...(d.visualMutated !== undefined && { visualMutated: Boolean(d.visualMutated) }), ...(typeof d.visualDigest === 'string' && d.visualDigest && { visualDigest: d.visualDigest }),
    target: typeof d.target === 'string' ? d.target : '', before: typeof d.before === 'string' ? d.before : '', after: typeof d.after === 'string' ? d.after : '',
    appeared: Array.isArray(d.appeared) ? d.appeared.map(String) : [], disappeared: Array.isArray(d.disappeared) ? d.disappeared.map(String) : [],
  };
}

export function isErrorPageState(src = {}) {
  if (!src || typeof src !== 'object') return false;
  if (src.errorPage === true || src.httpError === true || Number(src.httpErrorCount) > 0 || src.code === OUTCOME_CODES.HTTP_ERROR) return true;
  const statusNum = Number(src.httpStatus ?? src.statusCode ?? 0);
  if (Number.isFinite(statusNum) && statusNum >= 400) return true;
  const navAfter = src.urlChanged || src.stateDelta?.urlChanged || src.code === OUTCOME_CODES.NAVIGATED ? (src.stateDelta?.after ?? src.after ?? '') : '';
  const titleText = String(src.pageTitle || navAfter || '').trim();
  if (!titleText) return false;
  const toks = normalizeTokens(titleText);
  if (!toks.length) return false;
  return toks.some((t) => HTTP_ERR_NUMS.has(t)) && (toks.length === 1 || toks.includes('http'));
}

function normalizeOutcomeNotice(raw, idx = 0, now = Date.now()) {
  const base = normalizeNotice(raw, idx, now);
  const item = typeof raw === 'string' ? {} : (raw ?? {});
  return Object.freeze({ ...base, source: String(item.source || 'dom') });
}

export function buildOutcomeIR(detail = {}, fallbackProse = '') {
  const raw = detail && typeof detail === 'object' ? detail : {};
  const drv = raw.driverReceipt && typeof raw.driverReceipt === 'object' ? raw.driverReceipt : null;
  const tele = (raw.telemetry && typeof raw.telemetry === 'object' ? raw.telemetry : null) ?? (drv?.telemetry && typeof drv.telemetry === 'object' ? drv.telemetry : null);
  const src = { ...(tele ?? {}), ...(drv ?? {}), ...raw };
  const prose = typeof src.prose === 'string' && src.prose ? src.prose : String(fallbackProse ?? '');
  const rawNotices = Array.isArray(raw.notices) ? raw.notices : (Array.isArray(drv?.notices) ? drv.notices : []);
  const notices = rawNotices.map((n, i) => normalizeOutcomeNotice(n, i));
  const submitAttempted = Boolean(src.formSubmitted || src.submitCancelled || src.browserPath?.submitAttempted);
  const existingChanged = Boolean(src.targetChanged || src.valueChanged || (Array.isArray(src.changedControlIds) && src.changedControlIds.length > 0));
  const scopedErr = (n) => n.kind === 'error' && (n.inActedForm !== false || submitAttempted || !existingChanged);
  const errNotice = notices.find((n) => scopedErr(n) && n.timing === 'during_act') ?? notices.find(scopedErr) ?? null;
  const submitCancelled = Boolean(src.submitCancelled);
  const invalidCount = Math.max(Number(src.invalidCount ?? 0) || 0, Array.isArray(src.invalidControls) ? src.invalidControls.length : 0);
  const isHttpErr = isErrorPageState(src);
  const rawCode = typeof src.code === 'string' ? src.code : '';
  const inFlight = Number(src.inFlightRequestCount ?? 0) || 0;
  const hasValidationFail = rawCode === OUTCOME_CODES.VALIDATION_ERROR || submitCancelled || invalidCount > 0 || Boolean(errNotice);
  const isUnknown = src.status === 'unknown' || rawCode === OUTCOME_CODES.UNKNOWN || rawCode.startsWith('UNVERIFIED_') || src.lostAck === true || src.isTransportDrop === true || (inFlight > 0 && !isHttpErr && !hasValidationFail && src.status !== 'ok' && src.status !== 'refused');
  const approvalStale = Boolean(src.approvalStale);
  const interceptedCommit = Boolean(src.interceptedCommit || rawCode === 'INTERCEPTED_COMMIT');

  let [code, status] = [OUTCOME_CODES.NO_CHANGE, 'noop'];
  if (isUnknown) [code, status] = [rawCode.startsWith('UNVERIFIED_') ? rawCode : (inFlight > 0 && src.status === 'noop' ? 'UNVERIFIED_ASYNC_WRITE' : OUTCOME_CODES.UNKNOWN), 'unknown'];
  else if (isHttpErr) [code, status] = [OUTCOME_CODES.HTTP_ERROR, 'refused'];
  else if (hasValidationFail) [code, status] = [VALID_CODES.has(rawCode) && REFUSED_CODES.has(rawCode) ? rawCode : OUTCOME_CODES.VALIDATION_ERROR, 'refused'];
  else {
    code = VALID_CODES.has(rawCode) ? rawCode : src.status === 'refused' || src.ok === false ? OUTCOME_CODES.REFUSED : src.changed === true || src.status === 'ok' ? OUTCOME_CODES.OK : OUTCOME_CODES.NO_CHANGE;
    status = NOOP_CODES.has(code) || src.status === 'noop' ? 'noop' : src.status === 'ok' || src.status === 'refused' ? src.status : REFUSED_CODES.has(code) ? 'refused' : OK_CODES.has(code) ? 'ok' : 'noop';
  }
  const failed = isHttpErr || hasValidationFail || status === 'refused';
  const changed = status === 'ok' && !failed && !NOOP_CODES.has(code);
  const effectOccurred = status === 'ok' && changed;
  const ok = status !== 'refused' && status !== 'unknown' && !failed;
  const fallbackErr = errNotice?.text ?? (isHttpErr ? `HTTP ${src.httpStatus || 'error'}` : invalidCount > 0 ? 'Form validation failed' : submitCancelled ? 'Form submission was cancelled' : '');
  const error = typeof src.error === 'string' && src.error ? src.error : fallbackErr;
  const flags = { ...(approvalStale && { approvalStale: true }), ...(interceptedCommit && { interceptedCommit: true }) };
  return {
    status, code, ok, failed, changed, effectOccurred, submitCancelled, invalidCount, ...flags,
    controlKind: typeof src.controlKind === 'string' ? src.controlKind : '',
    options: Array.isArray(src.options) ? src.options.map(String) : [],
    stateDelta: createStateDelta({ ...(src.stateDelta ?? src), ...flags }),
    notices, error,
    attemptId: typeof src.attemptId === 'string' ? src.attemptId : '',
    operationId: typeof src.operationId === 'string' ? src.operationId : '',
    prose,
  };
}

const makeSimpleReceipt = (status, code, ok, failed, changed, error = '') => ({ status, code, ok, failed, changed, effectOccurred: changed, structured: false, notices: [], error });

export function classifyOutcomeReceipt(outcome, notKnownText = '') {
  if (!outcome || typeof outcome !== 'object') return makeSimpleReceipt('unknown', OUTCOME_CODES.UNKNOWN, false, false, false);
  const [outObj, drv, tele] = [outcome.outcome && typeof outcome.outcome === 'object' ? outcome.outcome : null, outcome.driverReceipt && typeof outcome.driverReceipt === 'object' ? outcome.driverReceipt : null, outcome.telemetry && typeof outcome.telemetry === 'object' ? outcome.telemetry : null];
  const res = String(outcome.result ?? outObj?.prose ?? drv?.prose ?? '');
  const head = res.toLowerCase().split(':')[0];
  const hasTelemetry = Boolean(outObj || drv || tele || outcome.receiptStatus || outcome.code || outcome.submitCancelled || Number(outcome.invalidCount) > 0 || Array.isArray(outcome.notices));
  if (hasTelemetry) {
    const ir = buildOutcomeIR({ ...(tele ?? {}), ...(drv ?? {}), ...(outObj ?? {}), ...outcome, ...(outcome.receiptStatus && !outcome.status ? { status: outcome.receiptStatus } : {}) }, res);
    return { status: ir.status, code: ir.code, ok: ir.ok, failed: ir.failed, changed: ir.changed, effectOccurred: ir.effectOccurred, structured: true, notices: ir.notices, error: ir.error, ...(ir.approvalStale && { approvalStale: true }), ...(ir.interceptedCommit && { interceptedCommit: true }) };
  }
  if (!res || (notKnownText && res === notKnownText) || head.split(' ').slice(0, 4).join(' ') === 'it is not known') return makeSimpleReceipt('unknown', OUTCOME_CODES.UNKNOWN, false, false, false);
  if (outcome.ok === false || head === 'nothing was done' || head === 'refused') return makeSimpleReceipt('refused', OUTCOME_CODES.REFUSED, false, true, false, res);
  if (outcome.changed === false || res === 'nothing changed' || head === 'nothing changed') return makeSimpleReceipt('noop', OUTCOME_CODES.NO_CHANGE, true, false, false);
  return makeSimpleReceipt('ok', OUTCOME_CODES.OK, true, false, true);
}

export function createOutcomeReceipt(detailOrOutcome = {}, meta = {}) {
  const src = detailOrOutcome?.outcome && typeof detailOrOutcome.outcome === 'object' ? detailOrOutcome.outcome : detailOrOutcome;
  const ir = src && typeof src.effectOccurred === 'boolean' && src.stateDelta ? src : buildOutcomeIR(src, detailOrOutcome?.result ?? '');
  const notices = ir.notices?.length ? ir.notices : (Array.isArray(detailOrOutcome?.notices) ? detailOrOutcome.notices : []);
  return createReceiptRecord({
    receiptId: meta.receiptId ?? src?.receiptId,
    attemptId: meta.attemptId || ir.attemptId || detailOrOutcome?.attemptId || '',
    operationId: meta.operationId || ir.operationId || detailOrOutcome?.operationId || '',
    status: ir.status, code: ir.code,
    stateDelta: { ...ir.stateDelta, changed: ir.changed, effectOccurred: ir.effectOccurred, structured: true },
    notices, error: meta.error ?? ir.error ?? detailOrOutcome?.error ?? '', receivedAt: meta.receivedAt,
  });
}

export function reconcileBeforeRetry({ graph, operationId, observation = null, freshObservation = null } = {}) {
  const targetObs = freshObservation ?? observation;
  const unverified = (reason = LOST_ACK_MESSAGE) => Object.freeze({ status: 'unverified', verificationStatus: VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED, canRetry: false, reconciledReceipt: null, message: reason });
  if (!graph || !operationId || !targetObs) return unverified();
  const ev = graph.deriveOperationEvidence(operationId);
  const primary = ev.dispatches.at(-1) ?? null;
  if (!primary || targetObs.envInstanceId !== primary.envInstanceId || targetObs.surfaceKey !== primary.surfaceKey) return unverified();
  if (targetObs.coverage === 'empty_loading' || targetObs.coverage === 'access_denied') return unverified();

  const preNotices = new Set((ev.sourceObs?.notices ?? []).map((n, i) => { const pn = normalizeOutcomeNotice(n, i); return `${pn.kind}|${pn.text}`; }));
  const obsNotices = (targetObs.notices ?? [])
    .map((n, i) => normalizeOutcomeNotice(n, i))
    .filter((n) => n.kind !== 'background' && n.timing !== 'background' && (!preNotices.has(`${n.kind}|${n.text}`) || n.timing === 'during_act'));
  const appendReconciled = (status, code, changed, notices = [], error = '') => graph.appendReceipt(createReceiptRecord({ attemptId: primary.attemptId, operationId, status, code, stateDelta: { changed, effectOccurred: changed, structured: true, reconciled: true }, notices, error }));
  const errNotice = obsNotices.find((n) => n.kind === 'error');
  if (errNotice || isErrorPageState(targetObs)) {
    const rcpt = appendReconciled('refused', 'RECONCILED_ERROR', false, obsNotices, errNotice?.text || 'error page');
    const canRetry = ev.decision?.operation?.idempotency === 'idempotent';
    return Object.freeze({ status: 'confirmed_not_applied', verificationStatus: VERIFICATION_STATUS.CONFIRMED_FAILURE, canRetry, reconciledReceipt: rcpt, message: errNotice?.text || 'Reconciled failure.' });
  }
  const recipTok = normalizeTokens(ev.decision?.approvalBinding?.recipient ?? '')[0] ?? '';
  const isPositiveAck = (n) => (n.kind === 'ack' || n.kind === 'delivery') && n.inActedForm !== false;
  const hasAck = obsNotices.some((n) => isPositiveAck(n) && (!recipTok || normalizeTokens(n.text).includes(recipTok)));
  const [step, targetKey] = [ev.decision?.operation?.step ?? {}, ev.decision?.operation?.targetKey ?? ''];
  const hasTypedVal = (step.do === 'type' || step.do === 'dictate') && step.text && ev.controlStateIn(targetObs, targetKey) === String(step.text);
  if (hasAck || hasTypedVal) {
    const rcpt = appendReconciled('ok', 'RECONCILED_OK', true, obsNotices);
    return Object.freeze({ status: 'already_applied', verificationStatus: VERIFICATION_STATUS.CONFIRMED_SUCCESS, canRetry: false, reconciledReceipt: rcpt, message: 'Reconciled on target surface.' });
  }
  if (ev.decision?.operation?.idempotency === 'idempotent' && targetObs.coverage === 'full') {
    const rcpt = appendReconciled('noop', 'RECONCILED_NOOP', false);
    return Object.freeze({ status: 'safe_to_retry', verificationStatus: VERIFICATION_STATUS.UNKNOWN, canRetry: true, reconciledReceipt: rcpt, message: 'Safe to retry idempotent step.' });
  }
  return unverified();
}

function latestReceiptsByAttempt(receipts = []) {
  const [byAttempt, unkeyed] = [new Map(), []];
  for (const r of receipts) { if (r?.attemptId) byAttempt.set(r.attemptId, r); else unkeyed.push(r); }
  return [...byAttempt.values(), ...unkeyed];
}

registerGraphHook('verifyGoal', ({ intent, graph, latestObs }) => {
  if (!graph || !intent) return null;
  const verdict = (status, sat, unsat, unv, message) => ({ status, satisfiedConstraints: sat, unsatisfiedConstraints: unsat, unverifiedAttempts: unv, message });
  const allDecs = graph.decisions().filter((d) => !d.intentId || !intent.intentId || d.intentId === intent.intentId);
  const [decIds, opIds, cIds] = [new Set(allDecs.map((d) => d.decisionId)), new Set(allDecs.map((d) => d.operationId)), intent.constraints.map((c) => c.id)];
  const turnDisps = graph.dispatches().filter((d) => decIds.has(d.decisionId) || opIds.has(d.operationId));
  const attIds = new Set(turnDisps.map((d) => d.attemptId));
  const rawRcpts = graph.receipts().filter((r) => attIds.has(r.attemptId) || opIds.has(r.operationId));
  const effRcpts = latestReceiptsByAttempt(rawRcpts);

  const recErr = rawRcpts.some((r) => r.status === 'unknown') && !effRcpts.some((r) => r.status === 'unknown') ? effRcpts.find((r) => r.code === 'RECONCILED_ERROR') : null;
  if (recErr) return verdict(VERIFICATION_STATUS.CONFIRMED_FAILURE, [], cIds, [], recErr.error || 'Reconciled failure.');
  for (const d of allDecs) {
    const ev = graph.deriveOperationEvidence(d.operationId);
    if (ev.causalNotices.some((n) => n.kind === 'error') || ev.receipt?.code === 'VALIDATION_ERROR' || ev.receipt?.code === 'HTTP_ERROR') return null;
    if (ev.causalObservations.some((o) => isErrorPageState(o))) return verdict(VERIFICATION_STATUS.CONFIRMED_FAILURE, [], cIds, [], 'The requested action failed: navigated to an error page.');
  }
  const hasStructuredRcpt = effRcpts.some((r) => r.stateDelta?.structured || r.stateDelta?.effectOccurred === false);
  if (turnDisps.length > 0 && effRcpts.length > 0 && hasStructuredRcpt && effRcpts.every((r) => r.status === 'refused')) {
    return verdict(VERIFICATION_STATUS.REFUSED, [], cIds, [], effRcpts.at(-1)?.error || 'Operation refused.');
  }
  if (turnDisps.length > 0 && effRcpts.length > 0 && hasStructuredRcpt && effRcpts.every((r) => r.status === 'noop')) {
    return verdict(VERIFICATION_STATUS.UNKNOWN, [], cIds, [], 'Actions produced no observable effect.');
  }
  const activeSurface = turnDisps.at(-1)?.surfaceKey || allDecs.at(-1)?.approvalBinding?.surfaceKey || '';
  if (activeSurface && latestObs?.surfaceKey && latestObs.surfaceKey !== activeSurface) {
    const scopedObs = graph.latestObservation?.(activeSurface) ?? null;
    if (intent.goalKind === 'delivery_check') {
      const recip = intent.references.find((r) => r.kind === 'recipient')?.hint ?? '';
      return hasDeliveryProof(scopedObs, recip) ? verdict(VERIFICATION_STATUS.CONFIRMED_SUCCESS, ['c_delivery'], [], [], 'Delivery confirmed.') : verdict(VERIFICATION_STATUS.UNKNOWN, [], ['c_delivery'], [], 'Delivery not confirmed on target surface.');
    }
    if (intent.goalKind === 'state_value') {
      const eq = intent.constraints.find((c) => c.operator === 'eq');
      const ctrl = eq && scopedObs ? (scopedObs.controls ?? []).find((c) => normalizeTokens(eq.field).every((t) => normalizeTokens(`${c.name ?? ''} ${c.of ?? ''}`).includes(t))) : null;
      const curVal = ctrl ? (ctrl.value || ctrl.now || '') : '';
      const ok = Boolean(ctrl && (typeof eq.value === 'number' ? numericValuesEqual(curVal, eq.value) : normalizeTokens(curVal).join(' ') === normalizeTokens(String(eq.value)).join(' ')));
      if (!ok) return verdict(VERIFICATION_STATUS.UNKNOWN, [], cIds, [], 'Target state unconfirmed on active surface.');
    }
  }
  return null;
});

export function isNoOpOutcome(outcome) {
  if (!outcome || typeof outcome !== 'object') return true;
  const ir = typeof outcome.effectOccurred === 'boolean' ? outcome : buildOutcomeIR('status' in outcome && 'code' in outcome ? outcome : (outcome.outcome ?? outcome));
  return !ir.effectOccurred;
}

const pointHitsControl = (pt, ctrl) => {
  if (!Array.isArray(pt) || pt.length !== 2 || !ctrl) return false;
  if (Array.isArray(ctrl.box) && ctrl.box.length === 4) return pt[0] >= ctrl.box[0] && pt[1] >= ctrl.box[1] && pt[0] <= ctrl.box[0] + ctrl.box[2] && pt[1] <= ctrl.box[1] + ctrl.box[3];
  return Boolean(ctrl.w && ctrl.h) && Math.abs(pt[0] - ctrl.x) <= ctrl.w * 0.5 && Math.abs(pt[1] - ctrl.y) <= ctrl.h * 0.5;
};

export function guardDragEndpoints(step, controls = []) {
  if (!step || step.do !== 'drag') return '';
  const [hits, matchRef] = [[], (ref) => controls.find((c) => c && (c.n === ref || String(c.id ?? '') === String(ref) || c.tag === ref))];
  if (step.on !== undefined) { const s = matchRef(step.on); if (s) hits.push(s); }
  if (step.toOn !== undefined) { const e = matchRef(step.toOn); if (e) hits.push(e); }
  for (const pt of [step.from, step.to]) {
    if (Array.isArray(pt)) for (const c of controls) if (c && c.kind !== 'scroll area' && c.kind !== 'drawing' && pointHitsControl(pt, c)) hits.push(c);
  }
  for (const c of hits) {
    if (c.redacted || isSensitiveControl(c)) return 'nothing was done: only the person types a password, a code or the number of a card';
    if (c.asks === true || isCommitControl(c)) return 'nothing was done: cannot drag a button that submits, pays, or deletes; use click so it can be checked';
  }
  return '';
}

export function attachStructuredOutcome(response, fixes = [], detail = null, meta = {}) {
  const enabled = Array.isArray(fixes) ? fixes.some((f) => f === 'structuredIO') : Boolean(fixes?.structuredIO);
  if (!enabled || !response || typeof response !== 'object') return response;
  const drv = response.driverReceipt && typeof response.driverReceipt === 'object' ? response.driverReceipt : null;
  const det = detail && typeof detail === 'object' ? detail : {};
  const extraNotices = Array.isArray(response.notices) && !detail?.notices ? { notices: response.notices } : {};
  const merged = { ...(drv ?? {}), ...det, ...extraNotices, ...(meta.attemptId && { attemptId: meta.attemptId }), ...(meta.operationId && { operationId: meta.operationId }) };
  const outcome = buildOutcomeIR(merged, response.result);
  const receipt = (meta.attemptId || meta.operationId || outcome.attemptId || outcome.operationId) ? createOutcomeReceipt(outcome, meta) : undefined;
  return {
    ...response, outcome, receiptStatus: outcome.status, code: outcome.code,
    ...(outcome.approvalStale && { approvalStale: true }), ...(outcome.interceptedCommit && { interceptedCommit: true }),
    ...(outcome.notices.length && !response.notices ? { notices: outcome.notices } : {}),
    ...(receipt ? { receipt } : {}),
  };
}

export function scaleStepToPage(step, view) {
  if (!view || !step) return step;
  const inv = 1 / view.size;
  const toPage = ([px, py]) => [(px - view.left) * inv + view.part.x, (py - view.top) * inv + view.part.y];
  return {
    ...step,
    ...(step.x !== undefined && { x: (step.x - view.left) * inv + view.part.x, y: (step.y - view.top) * inv + view.part.y }),
    ...(Array.isArray(step.from) && { from: toPage(step.from) }),
    ...(Array.isArray(step.to) && { to: toPage(step.to) }),
    ...(Array.isArray(step.at) && { at: toPage(step.at) }),
    ...(Array.isArray(step.resolvedPoint) && { resolvedPoint: toPage(step.resolvedPoint) }),
  };
}

export const isWaitStep = (step) => Boolean(
  step && typeof step === 'object' && (step.do === 'wait' || (step.do === 'scroll' && Number.isFinite(Number(step.dy)) && Math.abs(Number(step.dy)) > 0 && Math.abs(Number(step.dy)) < 1)),
);

export const resetLiveWatch = (screen) => { if (screen && typeof screen === 'object') SCREEN_WATCH_STATE.set(screen, { polls: 0 }); };

const itemStateLabel = (item) => (!item || typeof item !== 'object' ? '' : item.kind === 'text' ? String(item.name ?? '') : ([item.value, item.now, item.name].find((v) => typeof v === 'string' && v.length > 0) ?? ''));

export function didPageMutateWhileIdle(beforeControls = [], afterControls = []) {
  const clean = (arr) => (Array.isArray(arr) ? arr.filter((c) => c && typeof c === 'object' && c.kind !== 'scroll area') : []);
  const [before, after] = [clean(beforeControls), clean(afterControls)];
  const useIds = before.some((c) => c.id !== undefined && c.kind !== 'page') && after.some((c) => c.id !== undefined && c.kind !== 'page');
  const [changed, appeared, disappeared] = [[], [], []];

  if (useIds) {
    const beforeById = new Map();
    for (const item of before) if (item.kind !== 'page' && item.id !== undefined) beforeById.set(item.id, item);
    const seenIds = new Set();
    for (const cur of after) {
      if (cur.kind === 'page') continue;
      const prev = cur.id !== undefined ? beforeById.get(cur.id) : undefined;
      if (prev) {
        seenIds.add(cur.id);
        if (prev.name !== cur.name || prev.value !== cur.value || prev.now !== cur.now || Boolean(prev.out) !== Boolean(cur.out)) changed.push({ prev, cur });
      } else if (!cur.out && (cur.name || cur.value)) appeared.push(String(cur.name || cur.value));
    }
    for (const [id, prev] of beforeById.entries()) if (!seenIds.has(id) && !prev.out && (prev.name || prev.value)) disappeared.push(String(prev.name || prev.value));
  } else {
    const [nb, na] = [before.filter((c) => c.kind !== 'page'), after.filter((c) => c.kind !== 'page')];
    if (nb.length === na.length) {
      for (let i = 0; i < nb.length; i += 1) {
        const [prev, cur] = [nb[i], na[i]];
        if (prev.kind !== cur.kind || prev.name !== cur.name || prev.value !== cur.value || prev.now !== cur.now) changed.push({ prev, cur });
      }
    } else {
      const sig = (c) => `${c.kind ?? ''}|${c.name ?? ''}|${c.value ?? ''}|${c.now ?? ''}`;
      const [bSigs, aSigs] = [new Set(nb.map(sig)), new Set(na.map(sig))];
      for (const cur of na) if (!bSigs.has(sig(cur)) && (cur.name || cur.value)) appeared.push(String(cur.name || cur.value));
      for (const prev of nb) if (!aSigs.has(sig(prev)) && (prev.name || prev.value)) disappeared.push(String(prev.name || prev.value));
    }
  }
  const [bp, ap] = [before.find((c) => c.kind === 'page'), after.find((c) => c.kind === 'page')];
  if (bp && ap && (bp.name !== ap.name || bp.now !== ap.now)) changed.push({ prev: bp, cur: ap });
  if (!changed.length && !appeared.length && !disappeared.length) return { mutated: false, prose: 'nothing changed', target: '', before: '', after: '', valueChanged: false, appeared: [], disappeared: [] };

  const notes = [];
  for (const { prev, cur } of changed.slice(0, 3)) {
    notes.push(prev.name !== cur.name && prev.name && cur.name ? `"${prev.name}" became "${cur.name}"` : `"${cur.name || prev.name || cur.kind || 'page'}" is now "${cur.value || cur.now || cur.name || 'updated'}"`);
  }
  if (appeared.length) notes.push(`in sight now: ${appeared.slice(0, 4).map((s) => `"${s}"`).join(', ')}`);
  if (disappeared.length) notes.push(`no longer in sight: ${disappeared.slice(0, 4).map((s) => `"${s}"`).join(', ')}`);
  const first = changed[0];
  return {
    mutated: true, prose: `the page changed while waiting: ${notes.join('; ')}`,
    target: first ? String(first.cur.name || first.prev.name || first.cur.kind || '') : (appeared[0] ?? ''),
    before: first ? itemStateLabel(first.prev) : '', after: first ? itemStateLabel(first.cur) : (appeared[0] ?? ''),
    valueChanged: changed.some(({ prev, cur }) => prev.value !== cur.value || prev.name !== cur.name),
    appeared, disappeared,
  };
}

export async function pollLiveWatch({ screen = null, beforeControls = [], readControls, structuredIO = false, delayMs = 1000, maxSubPolls = 2, maxPolls = MAX_LIVE_WATCH_POLLS, sleep = null } = {}) {
  let state = screen && typeof screen === 'object' ? SCREEN_WATCH_STATE.get(screen) : null;
  if (!state) { state = { polls: 0 }; if (screen && typeof screen === 'object') SCREEN_WATCH_STATE.set(screen, state); }
  const noopOut = () => attachStructuredOutcome({ result: 'nothing changed', over: false }, { structuredIO }, { status: 'noop', code: OUTCOME_CODES.NO_CHANGE, controlKind: 'page', prose: 'nothing changed' });
  if (state.polls >= maxPolls || typeof readControls !== 'function') return noopOut();
  state.polls += 1;
  const [waitMs, waitFn, tries] = [Number.isFinite(delayMs) && delayMs >= 0 ? delayMs : 1000, sleep ?? ((ms) => new Promise((r) => setTimeout(r, ms))), Math.max(1, Number.isInteger(maxSubPolls) ? maxSubPolls : 2)];
  for (let i = 0; i < tries; i += 1) {
    await waitFn(waitMs);
    const diff = didPageMutateWhileIdle(beforeControls, await readControls());
    if (diff.mutated) {
      return attachStructuredOutcome({ result: diff.prose, over: false, liveWatchMutated: true }, { structuredIO }, {
        status: 'ok', code: OUTCOME_CODES.OK, controlKind: 'page',
        stateDelta: { domMutated: true, liveWatchMutated: true, valueChanged: diff.valueChanged, target: diff.target, before: diff.before, after: diff.after, appeared: diff.appeared, disappeared: diff.disappeared },
        prose: diff.prose,
      });
    }
  }
  return noopOut();
}

function hashStep(acc, str) {
  let h = acc >>> 0;
  for (let i = 0; i < str.length; i += 1) h = Math.imul((h ^ str.charCodeAt(i)) >>> 0, 16777619) >>> 0;
  return h;
}

export function stateFingerprint(controls = [], cells = [], visualDigest = '') {
  let [h1, h2, count] = [2166136261, (2166136261 ^ 0x9e3779b9) >>> 0, 0];
  const feed = (item) => {
    if (!item || typeof item !== 'object' || item.restless) return;
    const piece = `${item.kind ?? ''}\x1f${item.name ?? ''}\x1f${item.value ?? ''}\x1f${item.now ?? ''}\x1f${item.out ?? ''}\x1e`;
    [h1, h2, count] = [hashStep(h1, piece), hashStep(h2, `${count}:${piece}`), count + 1];
  };
  if (Array.isArray(controls)) for (const c of controls) feed(c);
  if (Array.isArray(cells)) for (const cell of cells) feed(cell);
  const vis = typeof visualDigest === 'string' ? visualDigest.trim() : '';
  if (vis) [h1, h2] = [hashStep(h1, `vis\x1f${vis}\x1e`), hashStep(h2, `${count}:vis\x1f${vis}\x1e`)];
  return `${count}:${h1.toString(36)}_${h2.toString(36)}`;
}

const isStepNoopEntry = (s) => {
  if (!s || s.changed === false || s.receiptStatus === 'noop' || s.receiptStatus === 'refused' || s.receiptStatus === 'unknown') return true;
  const head = String(s.result ?? '').trim().toLowerCase().split(':')[0].split(' (')[0];
  return !head || head === 'nothing changed' || head === 'nothing was done' || head === 'refused' || head === 'not known';
};
const defaultMoreLeft = (n) => `I stopped here after ${n} steps. Please say what is left to do.`;

export function checkProgressLease(job, controls = [], cells = [], stuckText = 'I am stuck.', moreLeftFn = null) {
  if (!job || typeof job !== 'object') return '';
  [job.visitedStates, job.stallSteps, job.leaseSteps, job.leaseTracked, job.leaseEnd] = [
    job.visitedStates ?? new Set(), job.stallSteps ?? 0, job.leaseSteps ?? 0, job.leaseTracked ?? 0, '',
  ];
  const goalKey = String(job.typed || job.written || '');
  if (job.leaseGoal !== undefined && job.leaseGoal !== goalKey) job.stallSteps = 0;
  job.leaseGoal = goalKey;

  const vis = job?.gameplay?.visualDigest ?? job?.lastVisualDigest ?? '';
  const [past, fp] = [Array.isArray(job.past) ? job.past : [], stateFingerprint(controls, cells, vis)];
  if (job.visitedStates.size === 0 && past.length === 0) { job.visitedStates.add(fp); return ''; }
  const delta = past.length - job.leaseTracked;
  if (delta <= 0) return '';
  const recent = past.slice(job.leaseTracked);
  [job.leaseTracked, job.leaseSteps] = [past.length, job.leaseSteps + delta];

  const liveTick = recent.find((s) => !s?.held && (s?.liveWatchMutated === true || s?.outcome?.stateDelta?.liveWatchMutated === true || String(s?.result ?? '').split(':')[0] === 'the page changed while waiting'));
  const effectiveFp = liveTick ? `${fp}|${hashStep(2166136261, String(liveTick.result)).toString(36)}` : fp;
  if (recent.some((s) => !s?.held && !isStepNoopEntry(s)) && !job.visitedStates.has(effectiveFp)) {
    job.visitedStates.add(effectiveFp);
    job.stallSteps = 0;
  } else job.stallSteps += delta;

  if (job.stallSteps >= MAX_STALL_STEPS) return (job.leaseEnd = stuckText);
  if (job.leaseSteps >= MAX_LEASE_STEPS) {
    return (job.leaseEnd = typeof moreLeftFn === 'function' ? moreLeftFn(job.leaseSteps) : defaultMoreLeft(job.leaseSteps));
  }
  return '';
}

export function canRenewProgressLease(job, ending, fixes, signal, moreLeftFn = null) {
  if (!fixes?.progressBudget || !job || signal?.aborted) return false;
  const [endStr, fn] = [String(ending ?? ''), typeof moreLeftFn === 'function' ? moreLeftFn : defaultMoreLeft];
  const isWall = endStr === fn(15) || endStr === fn(30) || endStr === fn(job.leaseSteps || 30);
  if (!isWall || (job.stallSteps ?? 0) >= MAX_STALL_STEPS) return false;
  const projected = (job.leaseSteps ?? 0) + Math.max(0, (job.past?.length ?? 0) - (job.leaseTracked ?? 0));
  if (projected >= MAX_LEASE_STEPS) {
    [job.leaseSteps, job.leaseTracked] = [projected, job.past?.length ?? 0];
    job.leaseEnd = job.ending = fn(projected);
    return false;
  }
  Object.assign(job, { stepsTaken: 0, batchSteps: 0, state: 'running', ending: '' });
  return true;
}

export async function planWithPrefetch(runNext, runWarm, job, fixes, isSplit = false, isFirst = false) {
  const rawKey = String(job?.asSaid || job?.typed || job?.written || '').trim();
  const canWarm = Boolean(isFirst && fixes?.universalIntent && (isSplit || fixes?.progressBudget)) && Boolean(rawKey && rawKey.toLowerCase() !== 'the job') && !job?.turnIntent && !job?.schemaMockUnsupported;
  if (!canWarm) return runNext();
  const warmPromise = Promise.resolve().then(() => runWarm()).catch(() => null);
  const nextStep = await runNext();
  await warmPromise;
  return nextStep;
}
