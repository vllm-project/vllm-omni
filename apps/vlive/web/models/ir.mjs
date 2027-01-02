// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Model-agnostic Canonical IR, N×M×K environment/media capability contracts, and Coordinate-to-DOM/Surface safety (zero RegExp).
import { hasDuplicateJsonKeys as hasDuplicateDecodedJsonKeys } from '../lib/intent_cues.mjs';
import { COORD_SPACES, createTargetSpec, defineEnvironmentCapabilities, OBSERVATION_COVERAGES, validateCoordinateTransform, VERIFICATION_STATUS } from '../lib/records.mjs';
import { inferLanguageFromScripts, numericValuesEqual } from '../lib/text.mjs';
import {
  canUsePixelGrounding, DEFAULT_SURFACE_ID, deriveRoutingContext,
  normalizePointToView, PERSONAL_REFUSAL, resolvePointToControl, VIEW_BOX,
} from './ir_base.mjs';
import { decodeVerifierEnvelope, unwrapSpokenEnvelope } from './verifier_envelope.mjs';

export { COORD_SPACES, createTargetSpec, defineEnvironmentCapabilities, OBSERVATION_COVERAGES, validateCoordinateTransform, VERIFICATION_STATUS };
export {
  asOutcomeIR, asPermissions, asReferenceSpec, asValueConstraint, authorizeNavigationFromIntent,
  checkControlSatisfiesConstraint, matchControlsForConstraint, OUTCOME_CODES, STEP_PLAN_JSON_SCHEMA, TURN_INTENT_JSON_SCHEMA,
} from './contracts.mjs';
export * from './ir_base.mjs';
export * from './ir_consensus.mjs';

export function evaluateReadOnlyOrIdempotentPlan(plan, obs = {}) {
  if (!plan || plan.op === 'wait' || plan.op === 'tell' || plan.op === 'done') {
    return Object.freeze({ requiresDomMutation: false, status: VERIFICATION_STATUS.ALREADY_SATISFIED });
  }
  if (plan.op === 'type' && plan.targetId != null) {
    const ctrl = (obs?.controls ?? []).find((c) => c.n === plan.targetId), cur = String(ctrl?.value ?? ctrl?.now ?? '');
    if (ctrl && (cur === String(plan.text ?? '') || numericValuesEqual(cur, plan.text))) {
      return Object.freeze({ requiresDomMutation: false, status: VERIFICATION_STATUS.ALREADY_SATISFIED });
    }
  }
  return Object.freeze({ requiresDomMutation: true, status: VERIFICATION_STATUS.UNKNOWN });
}

const ROUTE_PRED_SCHEMA = {
  all: 1, any: 1, not: 1, irKind: 1, taskIn: 1, languageIn: 1, hasDrawing: 1, hasCanvas: 1, hasSelect: 1, hasSlider: 1,
  hasTable: 1, hasPostForm: 1, pageCaps: 1, turnPhase: 1, turnPhaseIn: 1, stepState: 1, minConsecutiveNoops: 1,
  consecutiveNoopsMin: 1, minSteps: 1, totalStepsMin: 1, lastOutcomeCode: 1, lastOutcomeIn: 1, needsGrounding: 1,
  minControls: 1, opIn: 1, envKindIn: 1, osIn: 1, coverageIn: 1, hasAccessibilityTree: 1, canPixelGround: 1,
  requiresMediaIn: 1, targetKindIn: 1,
};
export const ROUTE_PRED_KEYS = new Set(Object.keys(ROUTE_PRED_SCHEMA));
export { hasDuplicateDecodedJsonKeys };

export function parseJsonLoose(raw) {
  const txt = String(raw ?? '').trim(), i = txt.indexOf('{'), j = txt.lastIndexOf('}');
  if (i < 0 || j <= i) return null;
  const slice = txt.slice(i, j + 1);
  if (hasDuplicateDecodedJsonKeys(slice)) return null;
  try {
    const obj = JSON.parse(slice);
    if (obj?.arguments && typeof obj.arguments === 'object') return obj.arguments;
    if (typeof obj?.arguments === 'string') {
      if (hasDuplicateDecodedJsonKeys(obj.arguments)) return null;
      return JSON.parse(obj.arguments);
    }
    return obj;
  } catch {
    return null;
  }
}

export const asIntent = (ir = {}) => ({
  action: 'new', transcript: '', inEnglish: ir.transcript ?? '', language: 'en', confidence: 1, turnIntent: null,
  ...ir, irKind: 'intent', urgent: ir.urgent ?? (ir.action === 'stop' || ir.action === 'agree_no'),
});

const HEARD_PREFIXES = [
  'what the person says in the recording. Written down from it, where a name may be spelled differently:',
  'what the person says in the recording, first the job and then what they changed. The job as it is now, where a name may be spelled differently:',
  'what the person says in the recording, where a name may be spelled differently:',
];
// Unwraps only the adapter's own spoken-transcript envelope; typed goals (`spoken: false`) are preserved verbatim.
export function cleanSpokenJobLine(raw, { spoken = true } = {}) {
  const s = String(raw ?? '');
  if (!spoken) return s;
  const unwrapped = unwrapSpokenEnvelope(s, { spoken: true });
  if (unwrapped !== s) return unwrapped;
  const t = s.trim();
  for (const p of HEARD_PREFIXES) if (t.startsWith(p)) return t.slice(p.length).trim();
  return s;
}

export const asObservation = (ir = {}) => {
  const coordTransform = ir.coordinateTransform ?? ir.coordTransform ?? null;
  const explicitTyped = Object.hasOwn(ir, 'spoken') && ir.spoken === false;
  const shouldUnwrap = !explicitTyped && (Boolean(ir.spoken) || HEARD_PREFIXES.some((p) => String(ir.jobText ?? '').trim().startsWith(p)));
  return {
    taskKind: 'job', surfaceId: DEFAULT_SURFACE_ID, url: '', surfaces: [], asSaid: ir.jobText ?? '', spoken: false, language: '',
    sound: [], screenshotUrl: '', extraImages: [], videoFrames: [], controls: [], cells: [], past: [], hints: [],
    coverage: OBSERVATION_COVERAGES.includes(ir.coverage) ? ir.coverage : 'full',
    frameObsId: ir.frameObsId || ir.frame?.obsId || '', frameConsumed: Boolean(ir.frameConsumed || ir.frame?.consumed),
    singleUseObservation: Boolean(ir.singleUseObservation || ir.envCaps?.singleUseObservation || ir.environment?.singleUseObservation),
    coordinateTransform: coordTransform, coordTransform, environment: ir.environment ?? null, envCaps: ir.envCaps ?? null,
    turnIntent: null, turnPhase: '', pageCaps: null, stepState: null, gameState: ir.gameState ?? null, targetQuery: '', targetLabel: '',
    proposals: [], critiques: [], fixes: {}, supportedOps: null, view: VIEW_BOX,
    ...ir, coordinateTransform: coordTransform, coordTransform,
    jobText: cleanSpokenJobLine(ir.jobText ?? '', { spoken: shouldUnwrap }), irKind: 'observation',
  };
};

const normPlanKey = (k) => (k === ' ' ? 'Space' : String(k ?? '').trim());
const clampPlanHoldMs = (ms) => { const n = Math.round(Number(ms) || 0); return n <= 0 ? 0 : Math.max(20, Math.min(2000, n)); };
const normPlanButton = (btn, lowOp) => {
  const b = String(btn ?? (lowOp === 'right_click' ? 'right' : lowOp === 'middle_click' ? 'middle' : '')).trim().toLowerCase();
  return b === 'right' || b === 'middle' || b === 'left' ? b : 'left';
};

export const asPlan = (ir = {}) => {
  const rawOp = String(ir.op ?? 'wait').trim(), lowOp = rawOp.toLowerCase();
  const op = lowOp === 'right_click' || lowOp === 'middle_click' || lowOp === 'left_click' ? 'click'
    : (lowOp === 'mouse_move' || lowOp === 'cursor_move' ? 'hover' : (rawOp || 'wait'));
  const button = normPlanButton(ir.button ?? ir.btn, lowOp);
  const holdMs = clampPlanHoldMs(ir.holdMs ?? ir.durationMs ?? ir.ms);
  const afterMs = Number.isFinite(Number(ir.afterMs)) && Number(ir.afterMs) > 0 ? Math.min(300, Math.round(Number(ir.afterMs))) : 0;
  const key = ir.key !== undefined && normPlanKey(ir.key) !== ''
    ? normPlanKey(ir.key)
    : Array.isArray(ir.keys) ? ir.keys.map(normPlanKey).filter(Boolean).join('+') : '';
  const burst = Array.isArray(ir.burst) && ir.burst.length > 0
    ? ir.burst.slice(0, 3).filter((s) => s && typeof s === 'object').map((s) => asPlan({ ...s, burst: null }))
    : null;
  return {
    op: 'wait', targetId: null, targetLabel: '', point: null, coordSpace: ir.point ? 'view' : null,
    targetSpec: ir.targetSpec ? createTargetSpec(ir.targetSpec) : null,
    from: null, to: null, value: undefined, scale: undefined, direction: '', text: '', dy: 0, key, button: 'left', holdMs: 0, burst: null, place: null,
    needsGrounding: false, noMutationRequired: false, verificationStatus: '', confidence: 1, risk: '',
    unsupported: false, blockedReason: '', surfaceId: '', url: '', rationale: '',
    ...ir, op, key, button, holdMs, ...(afterMs > 0 && { afterMs }), burst, ...(ir.targetSpec && { targetSpec: createTargetSpec(ir.targetSpec) }), irKind: 'plan',
  };
};
export const asVerify = (ir = {}) => ({ verdict: 'reject', issues: [], suggestedPlan: null, confidence: 1, ...ir, irKind: 'verify' });
export const asSpeech = (ir = {}) => ({ text: '', language: 'en', mode: 'read_aloud', verified: false, ...ir, irKind: 'speech' });
export const [createIntentIR, createObservationIR, createPlanIR, createVerifyIR, createSpeechIR] = [asIntent, asObservation, asPlan, asVerify, asSpeech];

export function decodeVerifierText(raw, { adapterFormat = 'auto', parseSuggested = null } = {}) {
  const wrapped = typeof parseSuggested === 'function'
    ? (s) => { const o = typeof s === 'string' ? parseJsonLoose(s) : s; return parseSuggested.length >= 2 ? parseSuggested(typeof s === 'string' ? s : JSON.stringify(s), o) : parseSuggested(s, o); }
    : null;
  const res = decodeVerifierEnvelope(raw, { adapterFormat, parseSuggested: wrapped });
  const hasConf = typeof raw === 'string' && raw.includes('"confidence"');
  return asVerify({
    verdict: res.verdict, issues: [...res.issues],
    suggestedPlan: res.suggestedPlan ? asPlan(res.suggestedPlan) : null,
    confidence: hasConf ? res.confidence : (res.verdict === 'reject' ? 0 : 1),
  });
}

export function evalTypedPredicate(w, ir = {}, ctx = {}, langs = null, phases = null) {
  const [text, rc] = [ir.jobText || ir.transcript || '', deriveRoutingContext(ir, ctx)];
  const [lang, caps, st] = [(ir.language || inferLanguageFromScripts(text, 'en')).toLowerCase(), rc.pageCaps, rc.stepState];
  const minNoops = w.minConsecutiveNoops ?? w.consecutiveNoopsMin ?? w.stepState?.consecutiveNoopsMin ?? w.stepState?.minConsecutiveNoops;
  const minSt = w.minSteps ?? w.totalStepsMin ?? w.stepState?.totalStepsMin ?? w.stepState?.minSteps;
  const rawOut = w.lastOutcomeIn ?? w.stepState?.lastOutcomeIn ?? w.lastOutcomeCode ?? w.stepState?.lastOutcomeCode;
  const [outIn, targetKind] = [Array.isArray(rawOut) ? rawOut : rawOut ? [rawOut] : null, ir.targetSpec?.kind ?? (ir.targetId != null ? 'control' : ir.point ? 'point' : '')];
  return (!w.irKind || ir.irKind === w.irKind) && (!w.taskIn || w.taskIn.includes(ir.taskKind || ctx.taskKind)) &&
    (!langs || langs.some((l) => lang.startsWith(l))) && (!phases || phases.includes(rc.turnPhase)) &&
    (!w.envKindIn || w.envKindIn.includes(rc.envCaps.kind)) && (!w.osIn || w.osIn.includes(rc.envCaps.os)) && (!w.coverageIn || w.coverageIn.includes(rc.coverage)) &&
    (w.hasAccessibilityTree === undefined || rc.envCaps.hasAccessibilityTree === Boolean(w.hasAccessibilityTree)) &&
    (w.canPixelGround === undefined || canUsePixelGrounding(ir, rc.envCaps, { visionPointing: true }).ok === Boolean(w.canPixelGround)) &&
    (!w.requiresMediaIn || w.requiresMediaIn.every((m) => rc.requiredMedia.includes(m))) && (!w.targetKindIn || w.targetKindIn.includes(targetKind)) &&
    (w.hasDrawing === undefined || caps.hasCanvas === Boolean(w.hasDrawing)) && (w.hasCanvas === undefined || caps.hasCanvas === Boolean(w.hasCanvas)) &&
    (w.hasSelect === undefined || caps.hasSelect === Boolean(w.hasSelect)) && (w.hasSlider === undefined || caps.hasSlider === Boolean(w.hasSlider)) &&
    (w.hasTable === undefined || caps.hasTable === Boolean(w.hasTable)) && (w.hasPostForm === undefined || caps.hasPostForm === Boolean(w.hasPostForm)) &&
    (!w.pageCaps || Object.entries(w.pageCaps).every(([k, v]) => Boolean(caps[k]) === Boolean(v))) &&
    (minNoops === undefined || st.consecutiveNoops >= minNoops) && (minSt === undefined || st.totalSteps >= minSt) && (!outIn || outIn.includes(st.lastOutcomeCode)) &&
    (w.needsGrounding === undefined || Boolean(ir.needsGrounding) === Boolean(w.needsGrounding)) &&
    (w.minControls === undefined || (ir.controls ?? []).length >= w.minControls) && (!w.opIn || w.opIn.includes(ir.op));
}

export function refinePlanWithPoint(plan, patch, controls = [], view = VIEW_BOX) {
  if (!patch) return plan;
  if (patch.targetSpec && (patch.targetSpec.kind === 'point' || patch.targetSpec.kind === 'region') && !controls.length) {
    return asPlan({ ...plan, targetLabel: patch.targetLabel || plan.targetLabel, targetSpec: patch.targetSpec, needsGrounding: false });
  }
  const vp = patch.point ? normalizePointToView(patch.point, patch.coordSpace || 'norm100', view) : null;
  if (!vp && patch.targetId == null && !patch.targetSpec) return asPlan({ ...plan, blockedReason: 'unreadable_grounder' });
  const hit = vp ? resolvePointToControl(vp, controls) : { control: null, sensitive: false };
  return asPlan({
    ...plan, targetId: vp ? (hit.control?.n ?? null) : (patch.targetId ?? plan.targetId), place: vp ? null : (patch.place ?? plan.place),
    targetLabel: patch.targetLabel || plan.targetLabel, point: vp ? [Math.round(vp[0]), Math.round(vp[1])] : plan.point, coordSpace: vp ? 'view' : plan.coordSpace,
    ...(patch.targetSpec && { targetSpec: patch.targetSpec }), needsGrounding: false, blockedReason: hit.sensitive ? PERSONAL_REFUSAL : plan.blockedReason,
  });
}
export const mergeGroundingIntoPlan = refinePlanWithPoint;
