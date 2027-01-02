// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {
  buildRedactedFormState, classifyNoticeKind, createFramePayloadStore, createScopedControlKey,
  deepCloneFreeze, deepFreeze, extractFormSummary, hasExistingControlDelta, isPanOrMaskedSecret,
  isSensitiveControl, normalizeNotice, sanitizeFormStateEntries, sanitizeObservationControls,
} from './observation_store.mjs';
import { normalizeTokens } from './text.mjs';

export {
  buildRedactedFormState, classifyNoticeKind, createFramePayloadStore, createScopedControlKey,
  deepCloneFreeze, deepFreeze, extractFormSummary, hasExistingControlDelta, isPanOrMaskedSecret,
  isSensitiveControl, normalizeNotice, sanitizeObservationControls,
};

export const VERIFICATION_STATUS = Object.freeze({
  CONFIRMED_SUCCESS: 'CONFIRMED_SUCCESS', ALREADY_SATISFIED: 'ALREADY_SATISFIED', CONFIRMED_FAILURE: 'CONFIRMED_FAILURE',
  REFUSED: 'REFUSED', AWAITING_AUTHORIZATION: 'AWAITING_AUTHORIZATION', ATTEMPTED_UNVERIFIED: 'ATTEMPTED_UNVERIFIED', UNKNOWN: 'UNKNOWN',
});
export const LOST_ACK_MESSAGE = 'I tried to send it, but I can’t verify whether it went through.';
export const [MAX_SESSION_JOBS, SCREENSHOT_TTL_OBSERVATIONS, FORM_HISTORY_TTL_JOBS] = [8, 3, 8];
export const OBSERVATION_COVERAGES = Object.freeze(['full', 'viewport', 'partial', 'empty_loading', 'access_denied']);
export const COORD_SPACES = Object.freeze(['surface', 'view', 'norm100', 'norm1000', 'frame_px']);
export const ENVIRONMENT_OS_VALUES = Object.freeze(Object.keys({ macos: 1, linux: 1, windows: 1, any: 1, unknown: 1 }));
const TRANSPORT_DROP_CODES = { ECONNRESET: 1, EPIPE: 1, UND_ERR_SOCKET: 1, ECONNABORTED: 1, ENOTFOUND: 1, ETIMEDOUT: 1 };

let seqCounter = 0;
const nextId = (prefix) => `${prefix}_${++seqCounter}`;
const freezeList = (items = []) => Object.freeze([...items]);
const isFinNum = (v) => typeof v === 'number' && Number.isFinite(v);

export function createTargetSpec(raw = {}) {
  const kind = raw?.kind === 'point' || raw?.kind === 'region' ? raw.kind : 'control';
  const coordSpace = raw?.coordSpace === undefined || COORD_SPACES.includes(raw.coordSpace) ? (raw?.coordSpace ?? 'surface') : String(raw.coordSpace);
  if (kind === 'point') return Object.freeze({ kind: 'point', x: raw?.x === undefined ? 0 : Number(raw.x), y: raw?.y === undefined ? 0 : Number(raw.y), coordSpace, frameObsId: String(raw?.frameObsId ?? '') });
  if (kind === 'region') return Object.freeze({ kind: 'region', x: raw?.x === undefined ? 0 : Number(raw.x), y: raw?.y === undefined ? 0 : Number(raw.y), w: raw?.w === undefined ? 0 : Number(raw.w), h: raw?.h === undefined ? 0 : Number(raw.h), coordSpace, frameObsId: String(raw?.frameObsId ?? '') });
  const [envInstanceId, surfaceKey, docGeneration] = [String(raw.envInstanceId || 'web:default'), String(raw.surfaceKey || 'tab:active'), Number(raw.docGeneration) || 0];
  const localControlId = String(raw.localControlId ?? raw.id ?? raw.tag ?? raw.n ?? '');
  const box = Array.isArray(raw.box) && raw.box.length === 4 ? Object.freeze(raw.box.map((v) => Number(v) || 0)) : null;
  return Object.freeze({ kind: 'control', envInstanceId, surfaceKey, docGeneration, localControlId, targetKey: createScopedControlKey({ envInstanceId, surfaceKey, docGeneration, localControlId }), box });
}

export function validateCoordinateTransform(transform = null, target = null, { activeObsId = '' } = {}) {
  const fail = (reason) => Object.freeze({ ok: false, reason });
  if (!target || (target.kind !== 'point' && target.kind !== 'region')) return fail('invalid_target_kind');
  if (!isFinNum(target.x) || !isFinNum(target.y)) return fail('non_finite_target');
  if (target.kind === 'region' && (!isFinNum(target.w) || !isFinNum(target.h) || target.w < 0 || target.h < 0)) return fail('non_finite_target');
  const space = target.coordSpace || 'surface';
  if (!COORD_SPACES.includes(space)) return fail('coord_space_mismatch');
  if (!transform || typeof transform !== 'object') return fail(space !== 'surface' ? 'missing_transform_for_coord_space' : 'missing_transform');
  if (activeObsId ? (target.frameObsId !== activeObsId || transform.frameObsId !== activeObsId) : (!target.frameObsId || !transform.frameObsId || transform.frameObsId !== target.frameObsId)) return fail('stale_or_missing_frame_obs_id');
  if (transform.fromSpace && target.coordSpace && transform.fromSpace !== target.coordSpace) return fail('coord_space_mismatch');
  const [sx, sy, ox, oy, width, height] = [transform.scaleX, transform.scaleY, transform.offsetX ?? 0, transform.offsetY ?? 0, transform.width, transform.height];
  if (![sx, sy, ox, oy, width, height].every(isFinNum) || sx <= 0 || sy <= 0 || width <= 0 || height <= 0) return fail('non_invertible_transform');
  const [mx, my, mw, mh] = [target.x * sx + ox, target.y * sy + oy, target.kind === 'region' ? target.w * sx : 0, target.kind === 'region' ? target.h * sy : 0];
  const [rx, ry, rw, rh] = [Math.round(mx), Math.round(my), Math.round(mw), Math.round(mh)];
  if (mx < 0 || my < 0 || rx < 0 || rx >= width || ry < 0 || ry >= height) return fail('mapped_point_out_of_bounds');
  if (target.kind === 'region' && (mx + mw > width || my + mh > height || rx + rw > width || ry + rh > height)) return fail('mapped_point_out_of_bounds');
  if (Math.abs((mx - ox) / sx - target.x) > 1e-6 || Math.abs((my - oy) / sy - target.y) > 1e-6) return fail('transform_roundtrip_failed');
  return Object.freeze({
    ok: true, mapped: Object.freeze(target.kind === 'region' ? { x: mx, y: my, w: mw, h: mh } : { x: mx, y: my }),
    inverse: Object.freeze({ scaleX: 1 / sx, scaleY: 1 / sy, offsetX: -ox / sx, offsetY: -oy / sy }),
  });
}

export const redactSensitiveControls = (controls = []) => sanitizeObservationControls(controls);

export function defineEnvironmentCapabilities(spec = {}) {
  const [kind, os] = [String(spec.kind || 'web'), ENVIRONMENT_OS_VALUES.includes(spec.os) ? spec.os : 'unknown'];
  return Object.freeze({
    id: String(spec.id || `${kind}:default`), kind, os,
    hasAccessibilityTree: typeof spec.hasAccessibilityTree === 'boolean' ? spec.hasAccessibilityTree : (kind !== 'vm_remote' && kind !== 'canvas'),
    hasStructuredForms: typeof spec.hasStructuredForms === 'boolean' ? spec.hasStructuredForms : kind === 'web',
    coordSpaces: freezeList(Array.isArray(spec.coordSpaces) && spec.coordSpaces.length ? spec.coordSpaces : ['surface', 'view', 'norm1000']),
    supportedOps: freezeList(Array.isArray(spec.supportedOps) && spec.supportedOps.length ? spec.supportedOps : ['click', 'type', 'key', 'scroll', 'wait']),
    mediaOut: freezeList(Array.isArray(spec.mediaOut) && spec.mediaOut.length ? spec.mediaOut : ['image', 'text']),
    singleUseObservation: Boolean(spec.singleUseObservation),
  });
}

export function createIntentRecord(spec = {}) {
  const [perms, qty] = [spec.permissions ?? {}, Math.max(1, Number(spec.requestedQuantity) || 1)];
  const quantitySource = spec.quantitySource === 'explicit_structured' || (spec.quantitySource === undefined && qty > 1) ? 'explicit_structured' : 'default_cap_one';
  return Object.freeze({
    recordType: 'intent', intentId: String(spec.intentId || nextId('intent')), supersedesIntentId: String(spec.supersedesIntentId ?? ''),
    turnId: String(spec.turnId || nextId('turn')), rawUtterance: String(spec.rawUtterance ?? ''), language: String(spec.language || 'und'),
    goalKind: String(spec.goalKind || ''), requestedQuantity: qty, quantitySource,
    requirements: freezeList((spec.requirements ?? []).map((x) => String(x ?? '').trim()).filter(Boolean)),
    permissions: Object.freeze({ authorizedCommit: String(perms.authorizedCommit ?? 'implicit'), withholdsCommit: Boolean(perms.withholdsCommit), authorizedDelete: Boolean(perms.authorizedDelete), uncertain: Boolean(perms.uncertain) }),
    references: freezeList((spec.references ?? []).map((r) => deepCloneFreeze(r))),
    constraints: freezeList((spec.constraints ?? []).map((c) => deepCloneFreeze(c))),
    recordedAt: Number(spec.recordedAt ?? Date.now()),
  });
}

export function createProposalRecord(spec = {}) {
  const rawStep = spec.proposedStep ?? {}, rawText = rawStep.text !== undefined ? String(rawStep.text) : '';
  const maskedStep = spec.maskText && rawStep.text !== undefined ? { ...rawStep, text: '[REDACTED]' } : rawStep;
  const maskedSaid = spec.maskText && rawText ? String(spec.said || '').replaceAll(rawText, '[REDACTED]') : String(spec.said || '');
  return Object.freeze({
    recordType: 'proposal', proposalId: String(spec.proposalId || nextId('prop')), turnId: String(spec.turnId || ''),
    intentId: String(spec.intentId || ''), sourceObsId: String(spec.sourceObsId || ''), proposedStep: deepCloneFreeze(maskedStep),
    role: String(spec.role || 'planner'), adapterId: String(spec.adapterId || ''), said: maskedSaid, additive: Boolean(spec.additive), recordedAt: Number(spec.recordedAt ?? Date.now()),
  });
}

export function createDecisionRecord(spec = {}) {
  const verdict = ['authorized', 'held', 'refused'].includes(spec.verdict) ? spec.verdict : 'refused';
  const op = spec.operation ? deepCloneFreeze(spec.operation) : null;
  const reason = String(spec.reason || '');
  const code = String(spec.code || (verdict === 'authorized' ? 'AUTHORIZED' : reason && !reason.includes(' ') ? reason : verdict.toUpperCase()));
  return Object.freeze({
    recordType: 'decision', decisionId: String(spec.decisionId || nextId('dec')), proposalId: String(spec.proposalId || ''),
    intentId: String(spec.intentId || ''), operationId: String(spec.operationId || op?.operationId || nextId('op')), verdict, code,
    reason, targetKey: String(spec.targetKey ?? op?.targetKey ?? ''), commitScopeKey: String(spec.commitScopeKey ?? op?.commitScopeKey ?? ''),
    operation: op, approvalBinding: spec.approvalBinding ? deepCloneFreeze(spec.approvalBinding) : null, recordedAt: Number(spec.recordedAt ?? Date.now()),
  });
}

export function createDispatchRecord(spec = {}) {
  return Object.freeze({
    recordType: 'dispatch', attemptId: String(spec.attemptId || nextId('att')), operationId: String(spec.operationId || ''),
    decisionId: String(spec.decisionId || ''), intentId: String(spec.intentId || ''), envInstanceId: String(spec.envInstanceId || 'web:default'),
    surfaceKey: String(spec.surfaceKey || 'tab:active'), docGeneration: Number(spec.docGeneration) || 0, dispatchedAt: Number(spec.dispatchedAt ?? Date.now()),
  });
}

export function createReceiptRecord(spec = {}) {
  const [status, now] = [['ok', 'noop', 'refused', 'unknown'].includes(spec.status) ? spec.status : 'unknown', Number(spec.receivedAt ?? Date.now())];
  return Object.freeze({
    recordType: 'receipt', receiptId: String(spec.receiptId || nextId('rcpt')), attemptId: String(spec.attemptId || ''),
    operationId: String(spec.operationId || ''), status, code: String(spec.code || status.toUpperCase()),
    stateDelta: deepCloneFreeze(spec.stateDelta ?? {}), notices: freezeList((spec.notices ?? []).map((n, i) => normalizeNotice(n, i, now))),
    error: String(spec.error || ''), receivedAt: now,
  });
}

export function createObservationRecord(spec = {}, frameStore = null) {
  const now = Number(spec.capturedAt ?? Date.now());
  const [envInstanceId, surfaceKey, docGeneration] = [String(spec.envInstanceId || 'web:default'), String(spec.surfaceKey || 'tab:active'), Number(spec.docGeneration) || 0];
  const [coverage, controls, obsId] = [OBSERVATION_COVERAGES.includes(spec.coverage) ? spec.coverage : 'full', sanitizeObservationControls(spec.controls ?? []), String(spec.obsId || nextId('obs'))];
  const [pageNode, scope] = [controls.find((c) => c?.n === 0 && c?.kind === 'page'), { envInstanceId, surfaceKey, docGeneration }];
  const frame = spec.frame ? (frameStore?.bindFrame ? frameStore.bindFrame(obsId, spec.frame) : deepCloneFreeze({ obsId, ...spec.frame })) : null;
  const formState = spec.formState ? sanitizeFormStateEntries(spec.formState, controls, scope) : buildRedactedFormState(controls, scope);
  const [httpNum, cleanIds] = [Number(spec.httpStatus ?? spec.statusCode ?? 0), (arr) => (Array.isArray(arr) ? freezeList(arr.map(String).filter(Boolean)) : null)];
  const [trOpOk, trAttOk, trOpRej, trAttRej] = [cleanIds(spec.trustedOperationReceipts), cleanIds(spec.trustedAttemptReceipts), cleanIds(spec.trustedRejectedOperations), cleanIds(spec.trustedRejectedAttempts)];
  return Object.freeze({
    recordType: 'observation', obsId, envInstanceId, surfaceKey, docGeneration, revision: Number(spec.revision ?? 0),
    coverage, frame, controls, formState, ...(spec.envCaps && { envCaps: deepCloneFreeze(spec.envCaps) }),
    ...(spec.gameSurfaceActive && { gameSurfaceActive: true }), ...(spec.gameplayStateSig && { gameplayStateSig: String(spec.gameplayStateSig) }), ...(spec.gameTempo && { gameTempo: String(spec.gameTempo) }),
    ...(Number.isFinite(httpNum) && httpNum > 0 && { httpStatus: httpNum }), ...(spec.errorPage === true && { errorPage: true }),
    ...(trOpOk && { trustedOperationReceipts: trOpOk }), ...(trAttOk && { trustedAttemptReceipts: trAttOk }),
    ...(trOpRej && { trustedRejectedOperations: trOpRej }), ...(trAttRej && { trustedRejectedAttempts: trAttRej }),
    notices: freezeList((spec.notices ?? []).map((n, i) => normalizeNotice(n, i, now))),
    pageTitle: String(spec.pageTitle ?? pageNode?.name ?? ''), url: String(spec.url ?? ''), capturedAt: now,
  });
}

export function projectExecutionGraphForRole(summary, role = '') {
  if (Array.isArray(summary)) return Object.freeze(summary.map((item) => projectExecutionGraphForRole(item, role)));
  const s = summary && typeof summary === 'object' ? summary : {};
  const base = { jobId: String(s.jobId ?? ''), verification: s.verification ? deepCloneFreeze(s.verification) : null };
  if (role === 'speaker') return deepCloneFreeze({ ...base, utterance: String(s.utterance ?? ''), summary: String(s.summary ?? '') });
  if (role === 'verifier') return deepCloneFreeze({ ...base, utterance: String(s.utterance ?? ''), surfaceKey: String(s.surfaceKey ?? ''), decisions: s.decisions ?? [] });
  if (role === 'planner') return deepCloneFreeze({ ...base, utterance: String(s.utterance ?? ''), surfaceKey: String(s.surfaceKey ?? ''), envInstanceId: String(s.envInstanceId ?? ''), entities: s.entities ?? [], formState: s.formState ?? [] });
  return deepCloneFreeze(base);
}

export function createSessionHistoryView(maxJobs = MAX_SESSION_JOBS, { frameStore: externalFrameStore = null } = {}) {
  const [frameStore, ring, unsubByJobId] = [externalFrameStore ?? createFramePayloadStore(SCREENSHOT_TTL_OBSERVATIONS), [], new Map()];
  return {
    frameStore,
    recordJob(jobId, graph, meta = {}) {
      const id = String(jobId);
      const build = (prev = null, fromReconcile = false) => {
        const [rawObs, intent] = [graph?.observations?.() ?? [], graph?.latestIntent?.() ?? null];
        const observations = Object.freeze(rawObs.slice(-SCREENSHOT_TTL_OBSERVATIONS).map((o) => (!o?.frame ? o : Object.freeze({ ...o, frame: frameStore.bindFrame(o.frame.obsId || o.obsId, { ...o.frame, dataUrl: o.frame.dataUrl }) }))));
        const lastObs = observations.at(-1) ?? null;
        const liveVer = fromReconcile ? (typeof meta.reverify === 'function' ? meta.reverify() : (typeof graph?.verifyGoal === 'function' ? graph.verifyGoal() : null)) : null;
        const effVer = liveVer ? deepCloneFreeze(liveVer) : (meta.verification ? deepCloneFreeze(meta.verification) : (prev?.verification ?? null));
        const prevSum = String(meta.summary ?? prev?.summary ?? '');
        const summary = liveVer?.message && (!prevSum || prevSum === LOST_ACK_MESSAGE) ? String(liveVer.message) : prevSum;
        return Object.freeze({
          jobId: id, recordedAt: prev?.recordedAt ?? Date.now(), utterance: String(meta.utterance ?? prev?.utterance ?? intent?.rawUtterance ?? ''),
          summary, surfaceKey: String(lastObs?.surfaceKey ?? meta.surfaceKey ?? prev?.surfaceKey ?? 'tab:active'),
          envInstanceId: String(lastObs?.envInstanceId ?? meta.envInstanceId ?? prev?.envInstanceId ?? 'web:default'),
          entities: deepCloneFreeze(intent?.references ?? prev?.entities ?? []), formState: deepCloneFreeze(lastObs?.formState ?? prev?.formState ?? []),
          observations, decisions: deepCloneFreeze(graph?.pastView?.() ?? []), verification: effVer,
        });
      };
      const [prevIdx, entry] = [ring.findIndex((r) => r.jobId === id), build(ring.find((r) => r.jobId === id) ?? null)];
      if (prevIdx >= 0) ring[prevIdx] = entry; else ring.push(entry);
      const subscribe = graph?.onAttemptReconciled ?? graph?.onReconcile;
      if (!unsubByJobId.has(id) && typeof subscribe === 'function') {
        unsubByJobId.set(id, subscribe(() => { const i = ring.findIndex((r) => r.jobId === id); if (i >= 0) ring[i] = build(ring[i], true); }));
      }
      while (ring.length > Math.min(maxJobs, FORM_HISTORY_TTL_JOBS)) {
        const ev = ring.shift();
        if (ev && !ring.some((r) => r.jobId === ev.jobId)) { unsubByJobId.get(ev.jobId)?.(); unsubByJobId.delete(ev.jobId); }
      }
      return entry;
    },
    jobs: () => Object.freeze([...ring]),
    resolvePriorJob: (offset = 1) => ring.at(-Math.max(1, Number(offset) || 1)) ?? null,
    projectForRole: (role = 'planner') => projectExecutionGraphForRole(ring, role),
    clear: () => { for (const fn of unsubByJobId.values()) fn?.(); unsubByJobId.clear(); ring.length = 0; frameStore.clear(); },
  };
}

export const isTransportDropError = (err) => {
  if (!err) return false;
  const code = String(err.cause?.code ?? err.code ?? '').toUpperCase();
  return Boolean(err.isTransportDrop === true || (code && Object.hasOwn(TRANSPORT_DROP_CODES, code)) || (err.name === 'TypeError' && !err.status) || err.message === 'fetch failed');
};

export function classifyOutcomeReceipt(outcome, notKnownText = '') {
  if (!outcome || typeof outcome !== 'object') return { status: 'unknown', code: 'UNKNOWN', ok: false, failed: false, changed: false, effectOccurred: false, structured: false, stateDelta: {}, notices: [] };
  const [dr, out] = [outcome.driverReceipt && typeof outcome.driverReceipt === 'object' ? outcome.driverReceipt : null, outcome.outcome && typeof outcome.outcome === 'object' ? outcome.outcome : null];
  const tele = (outcome.telemetry && typeof outcome.telemetry === 'object' ? outcome.telemetry : null) ?? (out?.telemetry && typeof out.telemetry === 'object' ? out.telemetry : null) ?? (dr?.telemetry && typeof dr.telemetry === 'object' ? dr.telemetry : null);
  const notices = [...(Array.isArray(outcome.notices) ? outcome.notices : []), ...(Array.isArray(out?.notices) ? out.notices : []), ...(Array.isArray(dr?.notices) ? dr.notices : [])];
  const [preInputRefused, rawCode] = [Boolean(dr?.issuedInput?.preInputRefused || outcome.preInputRefused), String(outcome.code ?? out?.code ?? dr?.code ?? '')];
  const [approvalStale, interceptedCommit] = [Boolean(outcome.approvalStale || out?.approvalStale || dr?.approvalStale), Boolean(outcome.interceptedCommit || out?.interceptedCommit || dr?.interceptedCommit || rawCode === 'INTERCEPTED_COMMIT')];
  const flags = { ...(approvalStale && { approvalStale: true }), ...(interceptedCommit && { interceptedCommit: true }) };
  const extraDelta = {
    ...(out?.stateDelta && typeof out.stateDelta === 'object' ? out.stateDelta : {}), over: Boolean(outcome.over), prose: String(outcome.result ?? ''), ...flags,
    ...(preInputRefused && { preInputRefused: true, effectOccurred: false }),
    ...(dr ? { targetChanged: Boolean(dr.targetChanged), formSubmitted: Boolean(dr.formSubmitted), submitCancelled: Boolean(dr.submitCancelled), invalidCount: Number(dr.invalidCount) || 0, ...(dr.issuedInput && { issuedInput: dr.issuedInput }), ...(dr.browserPath && { browserPath: dr.browserPath }), ...(dr.targetEffect && { targetEffect: dr.targetEffect }), ...(Array.isArray(dr.changedControlIds) && { changedControlIds: [...dr.changedControlIds] }) } : {}),
  };
  const pack = (status, code, changed, structured, ok = status !== 'refused' && status !== 'unknown', failed = status === 'refused') => ({ status, code, ok, failed, changed, effectOccurred: changed, structured, stateDelta: extraDelta, notices, ...flags });
  const explicit = outcome.receiptStatus ?? out?.status ?? dr?.status;
  const inFlight = Number(outcome.inFlightRequestCount ?? out?.inFlightRequestCount ?? dr?.inFlightRequestCount ?? tele?.inFlightRequestCount ?? 0) || 0;
  const httpErr = Boolean(outcome.errorPage || out?.errorPage || dr?.errorPage || tele?.httpError || Number(tele?.httpErrorCount) > 0 || Number(outcome.httpStatus ?? out?.httpStatus ?? dr?.httpStatus ?? tele?.httpStatus ?? 0) >= 400);
  if (explicit === 'unknown' || rawCode.startsWith('UNVERIFIED_') || outcome.isTransportDrop === true || outcome.lostAck === true) return pack('unknown', rawCode || 'UNKNOWN', false, Boolean(dr || out || tele));
  if (httpErr && inFlight === 0) return pack('refused', 'HTTP_ERROR', false, true);
  if (Number(dr?.invalidCount ?? outcome.invalidCount ?? 0) > 0) return pack((dr?.issuedInput?.dispatchedToPage && dr?.browserPath?.possibleBackgroundWrite) ? 'unknown' : 'refused', 'VALIDATION_ERROR', false, true);
  if ((dr?.submitCancelled === true || outcome.submitCancelled === true) && !dr?.formSubmitted) {
    const hasErr = notices.some((n) => normalizeNotice(n).kind === 'error') || dr?.code === 'VALIDATION_ERROR';
    return pack(hasErr ? 'refused' : (dr?.changed || dr?.targetChanged ? 'ok' : 'noop'), hasErr ? 'VALIDATION_ERROR' : 'SUBMIT_CANCELLED', Boolean(dr?.changed && !hasErr), true, !hasErr, hasErr);
  }
  if (inFlight > 0 && (explicit === 'noop' || (!explicit && !outcome.changed))) return pack('unknown', 'UNVERIFIED_ASYNC_WRITE', false, true);
  if (explicit && ['ok', 'noop', 'refused'].includes(explicit)) return pack(explicit, rawCode || explicit.toUpperCase(), explicit === 'ok', true);
  const [res, head] = [String(outcome.result ?? ''), String(outcome.result ?? '').toLowerCase().split(':')[0]];
  if ((!res && !outcome.over) || (notKnownText && res === notKnownText) || head.split(' ').slice(0, 4).join(' ') === 'it is not known') return pack('unknown', 'UNKNOWN', false, Boolean(dr));
  if (outcome.ok === false || preInputRefused || head === 'nothing was done' || head === 'refused') return pack('refused', rawCode || 'REFUSED', false, Boolean(dr));
  if (outcome.changed === false || res === 'nothing changed' || head === 'nothing changed') return pack('noop', 'NO_CHANGE', false, Boolean(dr));
  return pack('ok', 'OK', true, Boolean(dr));
}

const HOOK_REGISTRY = new Map();
export function registerGraphHook(slot, fn) {
  if (!slot || typeof fn !== 'function') return () => {};
  const set = HOOK_REGISTRY.get(slot) ?? HOOK_REGISTRY.set(slot, new Set()).get(slot);
  set.add(fn);
  return () => set.delete(fn);
}
export const getGraphHooks = (slot) => [...(HOOK_REGISTRY.get(slot) ?? [])];
export const clearGraphHooks = (slot) => (slot ? HOOK_REGISTRY.delete(slot) : HOOK_REGISTRY.clear());

export function resolveTargetCandidates(step = {}, observation = null) {
  const controls = (observation?.controls ?? []).filter((c) => c && c.n !== 0);
  const [hasControlId, hasRef] = [step.controlId !== undefined && step.controlId !== null && step.controlId !== '', step.on !== undefined && step.on !== null && step.on !== ''];
  const [wantedLabel, activeObsId] = [String(step.label ?? step.name ?? '').trim(), String(observation?.frame?.obsId || observation?.obsId || '')];
  const emptyInvalid = () => Object.freeze({ control: null, candidates: Object.freeze([]), ambiguous: false, invalidPoint: true, targetSpec: null });
  if (!hasControlId && !hasRef && !wantedLabel) {
    if (step.region && typeof step.region === 'object') {
      const [r, ts] = [step.region, step.targetSpec];
      if (![r.x, r.y, r.w, r.h].every(isFinNum)) return emptyInvalid();
      const coordSpace = step.coordSpace || (ts?.coordSpace && ts.coordSpace !== 'surface' && r.x === ts.x && r.y === ts.y && r.w === ts.w && r.h === ts.h ? ts.coordSpace : 'surface');
      return Object.freeze({ control: null, candidates: Object.freeze([]), ambiguous: false, targetSpec: createTargetSpec({ kind: 'region', x: r.x, y: r.y, w: r.w, h: r.h, coordSpace, frameObsId: String(ts?.frameObsId || step.frameObsId || activeObsId) }) });
    }
    if (step.x !== undefined || step.y !== undefined || step.targetSpec?.kind === 'point' || step.targetSpec?.kind === 'region') {
      if (!isFinNum(step.x) || !isFinNum(step.y)) return emptyInvalid();
      const kind = isFinNum(step.w) && isFinNum(step.h) ? 'region' : 'point';
      const coordSpace = step.coordSpace || (step.targetSpec && step.x === step.targetSpec.x && step.y === step.targetSpec.y ? step.targetSpec.coordSpace : 'surface');
      return Object.freeze({ control: null, candidates: Object.freeze([]), ambiguous: false, targetSpec: createTargetSpec({ kind, x: step.x, y: step.y, w: step.w, h: step.h, coordSpace, frameObsId: String(step.targetSpec?.frameObsId || step.frameObsId || activeObsId) }) });
    }
  }
  let candidates = [];
  if (hasControlId) candidates = controls.filter((c) => c.id !== undefined && String(c.id) === String(step.controlId));
  else if (hasRef && typeof step.on === 'number') candidates = controls.filter((c) => c.n === step.on);
  else if (hasRef && typeof step.on === 'string') {
    const hasAnyTags = controls.some((c) => c.tag !== undefined && c.tag !== null && c.tag !== '');
    candidates = controls.filter((c) => c.tag === step.on);
    if (!candidates.length && !hasAnyTags) candidates = controls.filter((c) => c.id !== undefined && String(c.id) === step.on);
    if (!candidates.length) candidates = controls.filter((c) => normalizeTokens(c.name ?? '').join(' ') === normalizeTokens(step.on).join(' '));
  } else if (wantedLabel) candidates = controls.filter((c) => normalizeTokens(c.name ?? '').join(' ') === normalizeTokens(wantedLabel).join(' '));
  if ((!hasRef || typeof step.on === 'string') && candidates.length > 1 && step.of) candidates = candidates.filter((c) => normalizeTokens(c.of ?? '').join(' ') === normalizeTokens(step.of).join(' '));
  if ((!hasRef || typeof step.on === 'string') && candidates.length > 1 && step.row) candidates = candidates.filter((c) => normalizeTokens(c.cell?.row ?? '').join(' ') === normalizeTokens(step.row).join(' '));
  if (candidates.length > 1) return Object.freeze({ control: null, candidates: Object.freeze(candidates), ambiguous: true, targetSpec: null });
  const control = candidates[0] ?? null;
  const targetSpec = control ? createTargetSpec({ kind: 'control', envInstanceId: observation?.envInstanceId, surfaceKey: observation?.surfaceKey, docGeneration: observation?.docGeneration, localControlId: control.id ?? control.tag ?? control.n, box: [control.x, control.y, control.w, control.h] }) : null;
  return Object.freeze({ control, candidates: Object.freeze(candidates), ambiguous: false, targetSpec });
}

export function commitScopeKeyOf(envId = 'web:default', surfaceKey = 'tab:active', docGen = 0, targetKey = '', actedFormKey = '') {
  return `commit:${String(envId || 'web:default')}|${String(surfaceKey || 'tab:active')}|g${Number(docGen) || 0}|${String(actedFormKey || targetKey || 'page')}`;
}

export function buildApprovalBinding({
  operationId = '', targetKey = '', ownerContext = '', recipient = '', content = '', amount = '',
  envInstanceId = 'web:default', surfaceKey = 'tab:active', docGeneration = 0, taskRevision = 0,
  control = null, controls = null, confirmSig = '', questionId = '', requiredCommitScope = '', authorizedCrossOrigin = false,
} = {}) {
  return Object.freeze({
    operationId: String(operationId), targetKey: String(targetKey), ownerContext: String(ownerContext),
    recipient: String(recipient), content: String(content), amount: String(amount),
    envInstanceId: String(envInstanceId || 'web:default'), surfaceKey: String(surfaceKey || 'tab:active'),
    docGeneration: Number(docGeneration) || 0, taskRevision: Number(taskRevision) || 0,
    confirmSig: String(confirmSig || control?.confirmSig || controls?.[0]?.confirmSig || ''),
    ...(questionId && { questionId: String(questionId) }), ...(requiredCommitScope && { requiredCommitScope: String(requiredCommitScope) }), ...(authorizedCrossOrigin && { authorizedCrossOrigin: true }),
  });
}

function obsContentSig(obs) {
  if (!obs || typeof obs !== 'object') return '';
  let [h, n] = [2166136261 >>> 0, 0];
  const feed = (s) => { for (let i = 0; i < s.length; i += 1) h = Math.imul((h ^ s.charCodeAt(i)) >>> 0, 16777619) >>> 0; };
  feed(`${obs.pageTitle ?? obs.title ?? ''}\u001f${obs.url ?? ''}\u001e`);
  for (const c of obs.controls ?? []) {
    if (!c || c.restless) continue;
    if (++n > 64) break;
    const rawNow = c.redacted ? 'redacted' : String(c.now ?? '').split('; ').filter((p) => p && p !== 'has the cursor').join('; ');
    feed(`${c.id ?? c.tag ?? c.n ?? ''}:${c.kind ?? ''}:${c.name ?? ''}:${c.of ?? ''}:${c.redacted ? 'redacted' : (c.value ?? '')}:${rawNow}:${Boolean(c.checked)}:${Boolean(c.marked)}:${Boolean(c.selected)}:${Boolean(c.expanded)}:${Boolean(c.disabled)}\u001e`);
  }
  return h.toString(36);
}

export function computePreControlStateSig(ctrl, graphOrObs = null, targetKeyOrOpts = '', maybeOpts = {}) {
  const isObsArg = Boolean(graphOrObs && typeof graphOrObs === 'object' && typeof graphOrObs.decisions !== 'function' && (graphOrObs.recordType === 'observation' || Array.isArray(graphOrObs.controls)));
  const [graph, targetKey] = [isObsArg ? null : graphOrObs, typeof targetKeyOrOpts === 'string' ? targetKeyOrOpts : ''];
  const opts = (typeof targetKeyOrOpts === 'object' && targetKeyOrOpts ? targetKeyOrOpts : maybeOpts) ?? {};
  const obs = isObsArg ? graphOrObs : (opts.observation ?? null);
  let sig = '';
  if (ctrl) {
    const rawNow = String(ctrl.now ?? '').split('; ').filter((p) => p && p !== 'has the cursor').join('; ');
    sig = [ctrl.kind ?? '', ctrl.name ?? '', ctrl.of ?? '', typeof ctrl.checked === 'boolean' ? String(ctrl.checked) : '', typeof ctrl.marked === 'boolean' ? String(ctrl.marked) : '', ctrl.chosen ?? '', ctrl.redacted ? 'redacted' : (ctrl.value ?? ''), ctrl.redacted ? 'redacted' : rawNow, ctrl.ariaPressed ?? '', ctrl.disabled ? 'disabled' : ''].join('|');
    if (graph && !rawNow && typeof ctrl.checked !== 'boolean' && typeof ctrl.marked !== 'boolean') {
      const prevDec = graph.decisions().findLast((d) => d.verdict === 'authorized' && d.operation?.targetKey === targetKey);
      const prevRcpt = prevDec ? graph.deriveOperationEvidence(prevDec.operationId).receipt : null;
      if (prevRcpt?.status === 'ok' && prevRcpt.stateDelta?.after) sig += `|after:${prevRcpt.stateDelta.after}`;
    }
  }
  if (!opts.isCommit && opts.quantitySource !== 'explicit_structured' && obs) {
    const oSig = obsContentSig(obs);
    if (oSig) sig = sig ? `${sig}|obs:${oSig}` : `obs:${oSig}`;
  }
  return sig;
}

export const approvalMatches = (p, c) => Boolean(
  p && c && p.approved !== false && !p.invalidated && p.targetKey !== '__invalidated__' &&
  Boolean(p.operationId || p.targetKey || p.questionId || p.confirmSig) &&
  (p.targetKey === undefined || p.targetKey === c.targetKey) && (p.ownerContext === undefined || p.ownerContext === (c.ownerContext ?? '')) &&
  (p.recipient === undefined || p.recipient === c.recipient) && (p.content === undefined || p.content === c.content) &&
  (p.amount === undefined || p.amount === c.amount) && (p.surfaceKey === undefined || p.surfaceKey === c.surfaceKey) &&
  (p.envInstanceId === undefined || p.envInstanceId === c.envInstanceId) && (p.docGeneration === undefined || Number(p.docGeneration) === Number(c.docGeneration)) &&
  (p.taskRevision === undefined || Number(p.taskRevision) === Number(c.taskRevision)) && (p.confirmSig ?? '') === (c.confirmSig ?? '') &&
  (!c.questionId || p.questionId === c.questionId),
);

export function resolveAllowedOps(screen, observation, explicitOps) {
  const envOps = explicitOps ?? screen?.envCaps?.supportedOps ?? screen?.environment?.supportedOps ?? observation?.envCaps?.supportedOps ?? null;
  const screenOps = typeof screen?.supportedOps === 'function' ? screen.supportedOps() : null;
  if (Array.isArray(envOps) && Array.isArray(screenOps)) { const envSet = new Set(envOps); return screenOps.filter((op) => envSet.has(op) || (op === 'key' && envSet.has('hotkey')) || op === 'done'); }
  return Array.isArray(envOps) ? envOps : Array.isArray(screenOps) ? screenOps : null;
}

export function reconcileBeforeRetry({ graph, operationId, attemptId = '', observation = null, freshObservation = null } = {}) {
  const obs = freshObservation ?? observation;
  const unverified = (reason = LOST_ACK_MESSAGE) => Object.freeze({ status: 'unverified', verificationStatus: VERIFICATION_STATUS.ATTEMPTED_UNVERIFIED, canRetry: false, reconciledReceipt: null, message: reason });
  if (!graph || (!operationId && !attemptId) || !obs) return unverified();
  const ev = attemptId && typeof graph.deriveAttemptEvidence === 'function' ? graph.deriveAttemptEvidence(attemptId) : graph.deriveOperationEvidence(operationId);
  const primary = ev.dispatch ?? ev.dispatches?.at(-1) ?? null;
  if (!primary || (ev.receipt && ev.receipt.status !== 'unknown')) return unverified();
  if (obs.envInstanceId !== primary.envInstanceId || obs.surfaceKey !== primary.surfaceKey || obs.coverage === 'empty_loading' || obs.coverage === 'access_denied') return unverified();
  const opId = ev.decision?.operationId || operationId || primary.operationId;
  const trustedReject = Boolean((opId && Array.isArray(obs.trustedRejectedOperations) && obs.trustedRejectedOperations.includes(opId)) || (primary.attemptId && Array.isArray(obs.trustedRejectedAttempts) && obs.trustedRejectedAttempts.includes(primary.attemptId)));
  const preNotices = new Set((ev.sourceObs?.notices ?? []).map((n) => `${n.kind}|${n.text}`));
  const causalErr = (obs.notices ?? []).find((n) => n?.kind === 'error' && n.timing !== 'background' && (!preNotices.has(`${n.kind}|${n.text}`) || n.timing === 'during_act'));
  if (trustedReject || causalErr || obs.errorPage === true || Number(obs.httpStatus ?? obs.statusCode ?? 0) >= 400) {
    const errText = causalErr?.text || 'trusted rejection';
    const rcpt = graph.reconcileAttempt ? graph.reconcileAttempt(primary.attemptId, { status: 'refused', code: 'RECONCILED_ERROR', error: errText })
      : graph.appendReceipt(createReceiptRecord({ attemptId: primary.attemptId, operationId: opId, status: 'refused', code: 'RECONCILED_ERROR', stateDelta: { changed: false, effectOccurred: false, structured: true, reconciled: true }, error: errText }));
    return Object.freeze({ status: 'confirmed_not_applied', verificationStatus: VERIFICATION_STATUS.CONFIRMED_FAILURE, canRetry: ev.decision?.operation?.idempotency === 'idempotent', reconciledReceipt: rcpt, message: causalErr?.text || 'Reconciled failure.' });
  }
  const trustedOk = Boolean((opId && Array.isArray(obs.trustedOperationReceipts) && obs.trustedOperationReceipts.includes(opId)) || (primary.attemptId && Array.isArray(obs.trustedAttemptReceipts) && obs.trustedAttemptReceipts.includes(primary.attemptId)));
  const [step, targetKey] = [ev.decision?.operation?.step ?? {}, ev.decision?.operation?.targetKey ?? ''];
  const [preState, postState] = [ev.controlStateIn(ev.sourceObs, targetKey), ev.controlStateIn(obs, targetKey)];
  const hasTypedVal = (step.do === 'type' || step.do === 'dictate') && step.text !== undefined && preState !== String(step.text) && postState === String(step.text);
  const hasTargetStateDelta = !ev.decision?.operation?.isCommit && targetKey && preState !== 'unknown' && postState !== 'unknown' && postState !== 'absent' && preState !== postState && (step.text === undefined || hasTypedVal);
  if (trustedOk || hasTypedVal || hasTargetStateDelta) {
    const rcpt = graph.reconcileAttempt ? graph.reconcileAttempt(primary.attemptId, { status: 'ok', code: 'RECONCILED_OK', observation: obs })
      : graph.appendReceipt(createReceiptRecord({ attemptId: primary.attemptId, operationId: opId, status: 'ok', code: 'RECONCILED_OK', stateDelta: { changed: true, effectOccurred: true, structured: true, reconciled: true } }));
    return Object.freeze({ status: 'already_applied', verificationStatus: VERIFICATION_STATUS.CONFIRMED_SUCCESS, canRetry: false, reconciledReceipt: rcpt, message: 'Reconciled on target surface.' });
  }
  if (ev.decision?.operation?.idempotency === 'idempotent' && obs.coverage === 'full' && (!targetKey || preState === 'absent' || postState !== 'absent')) {
    const rcpt = graph.reconcileAttempt ? graph.reconcileAttempt(primary.attemptId, { status: 'noop', code: 'RECONCILED_NOOP', observation: obs })
      : graph.appendReceipt(createReceiptRecord({ attemptId: primary.attemptId, operationId: opId, status: 'noop', code: 'RECONCILED_NOOP', stateDelta: { changed: false, effectOccurred: false, structured: true, reconciled: true } }));
    return Object.freeze({ status: 'safe_to_retry', verificationStatus: VERIFICATION_STATUS.UNKNOWN, canRetry: true, reconciledReceipt: rcpt, message: 'Safe to retry idempotent step.' });
  }
  return unverified();
}
