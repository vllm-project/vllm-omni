// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Deterministic signed/target-aware council consensus (`rankCouncilPlans`), active-frame coordinate
// & key validation (`planToJobStep`), and environment/task `supportedOps` intersection (zero RegExp).
import { isConfirmedTurnIntent } from '../lib/intent_cues.mjs';
import { createTargetSpec, validateCoordinateTransform, VERIFICATION_STATUS } from '../lib/records.mjs';
import { bare, segmentWords } from '../lib/text.mjs';
import {
  canonicalizePointStep, deriveRoutingContext, FALSIFIED_CODES,
  isDragDecoderInstalled, normalizePointToView, outcomeCodeOf, parseMomentResults,
  resolveEnvironmentCapabilities, resolvePointToControl, unsupportedOpResult, VIEW_BOX,
} from './ir_base.mjs';
import { canonicalBurstSignature } from './verifier_envelope.mjs';

const [META_TERMINAL_OPS, EXACT_TEXT_OPS] = [new Set(['done', 'tell']), new Set(['type', 'dictate'])];
const EXPECTED_IR_KIND = { listener: 'intent', planner: 'plan', grounder: 'plan', verifier: 'verify', speaker: 'speech' };
export const VALID_INTENT_ACTIONS = new Set(['new', 'change', 'stop', 'continue', 'aside', 'agree_yes', 'agree_no', 'unclear']);
const [VALID_COMMIT_SCOPES, LISTENER_SCHEMAS] = [new Set(['none', 'cart_or_draft', 'submit_or_pay']), new Set(['turn_intent', 'vlive_turn_intent', 'confirm_choice', 'dictation_command'])];
const VERIFIER_CUES = ['What does the job ask for, and what have the steps made of the page', 'One of these two sentences is true:', 'Which parts does a job have?', 'What was done for each of them', 'Where on this website is that done:', 'The words that can be selected:', 'Not done:', 'Set: '];
const GROUNDER_CUES = ['What color is the square?', 'Locate every small square block'];
const startsAnyLine = (txt, cues) => txt.split('\n').some((line) => { const l = line.trimStart(); return cues.some((cue) => l.startsWith(cue)); });
const schemaPropsOf = (input) => input?.schema?.properties ?? input?.response_format?.json_schema?.schema?.properties ?? null;
const isTruthyHold = (v) => v === true || v === 'true' || v === 1 || v === '1';
const isFalsyAllow = (v) => v === false || v === 'false' || v === 0 || v === '0';

export const isConfirmPhase = (ir, ctx) => Boolean(
  ir?.turnPhase === 'confirm' || ctx?.turnPhase === 'confirm' || ctx?.awaitingConfirm ||
  ctx?.parts?.turnPhase === 'confirm' || String(ctx?.parts?.form ?? '').includes('not_yes'),
);

export const isConfirmedIntentSafe = isConfirmedTurnIntent;

export function verifyRoleOutput(role, out) {
  if (role === 'speaker' && out && typeof out === 'object' && !out.irKind && ('text' in out || 'sound' in out)) {
    return { irKind: 'speech', text: String(out.text ?? ''), language: out.language || 'en', sound: out.sound, cut: Boolean(out.cut) };
  }
  const want = EXPECTED_IR_KIND[role];
  if (want && out?.irKind !== want) throw new Error(`Role "${role}" expected irKind "${want}", got "${out?.irKind ?? 'none'}"`);
  return out;
}

export function classifyRawRole(input = {}, opts = {}) {
  if (opts.role || input?.graphRole) return opts.role || input.graphRole;
  if (Array.isArray(input?.modalities) && input.modalities.some((m) => m === 'audio')) return 'speaker';
  if (opts.mode === 'transcribe' || opts.mode === 'answer' || Boolean(input?.transcribeWav)) return 'listener';
  const isBody = Array.isArray(input?.messages), schemaName = input?.response_format?.json_schema?.name ?? '';
  const allParts = isBody ? [] : [...(input?.before ?? []), ...(input?.after ?? [])];
  const hasAudioIn = isBody
    ? input.messages.some((m) => Array.isArray(m?.content) && m.content.some((c) => c?.type === 'input_audio'))
    : Boolean(!input?.silent && input?.sound?.length);
  const [bToks, frm] = [String(input?.begins ?? '').trim().toLowerCase().split(' '), String(input?.form ?? '')];
  const isTalkBeg = bToks[0] === 'the' && (bToks[1] === 'speaker' || (bToks[1] === 'job' && bToks[2] === 'is'));
  if (hasAudioIn || input?.turnPhase === 'confirm' || LISTENER_SCHEMAS.has(schemaName) || frm.includes('not_yes') || frm.includes('stop_request') || isTalkBeg) return 'listener';
  if (schemaName === 'control_risk') return 'verifier';
  const txt = isBody
    ? input.messages.map((m) => (typeof m?.content === 'string' ? m.content : Array.isArray(m?.content) ? m.content.filter((c) => c?.type === 'text').map((c) => c.text).join('\n') : '')).join('\n')
    : [input?.instructions, ...allParts.filter((c) => c?.type === 'text').map((c) => c.text)].filter(Boolean).join('\n');
  const props = schemaPropsOf(input);
  if (props && typeof props === 'object' && Object.hasOwn(props, 'heard')) return 'listener';
  if (startsAnyLine(txt, VERIFIER_CUES)) return 'verifier';
  const hasImages = isBody
    ? input.messages.some((m) => Array.isArray(m?.content) && m.content.some((c) => c?.type === 'image_url'))
    : allParts.some((c) => c?.type === 'image_url') || Boolean(input?.videoFrames?.length);
  return hasImages || startsAnyLine(txt, GROUNDER_CUES) ? 'grounder' : 'default';
}

export function reduceListeners(res = [], errs = [], ir = {}, ctx = {}) {
  const stopHit = res.find((r) => r?.action === 'stop' && r?.urgent !== false);
  if (stopHit) return stopHit;
  const noHit = res.find((r) => r?.action === 'agree_no' || r?.turnIntent?.turn_act === 'confirm_no');
  if (noHit) return noHit;
  if (isConfirmPhase(ir, ctx)) {
    const deny = { irKind: 'intent', action: 'agree_no', transcript: 'not_yes', language: ir?.language || 'en', confidence: 0, urgent: false, turnIntent: null };
    if ((errs?.length ?? 0) > 0 || !res.length) return deny;
    const reqScope = ctx?.parts?.requiredCommitScope ?? ir?.requiredCommitScope ?? 'submit_or_pay';
    return res.every((r) => isConfirmedIntentSafe(r, reqScope)) ? [...res].sort((a, b) => (b?.confidence ?? 0) - (a?.confidence ?? 0))[0] : deny;
  }
  const valid = res.filter((r) => r?.action && VALID_INTENT_ACTIONS.has(r.action) && r.action !== 'unclear');
  if (!valid.length) return { irKind: 'intent', action: 'unclear', transcript: '', language: ir?.language || 'en', confidence: 0, urgent: false, turnIntent: null };
  return valid.find((r) => r?.urgent !== false && Boolean(r?.urgent || r?.action === 'stop' || r?.action === 'agree_yes')) ?? [...valid].sort((a, b) => (b?.confidence ?? 0) - (a?.confidence ?? 0))[0];
}

export function extractLegacyJobText(txts = '') {
  for (const line of String(txts ?? '').split('\n')) {
    const sep = line.indexOf(':');
    if (sep > 0 && line.slice(0, sep).trim().toLowerCase() === 'the job') {
      const val = line.slice(sep + 1).trim();
      if (val) return val;
    }
  }
  return String(txts ?? '').slice(0, 200);
}

export function hydrateObservation(asObservationFn, raw = {}, screen = null, extra = {}) {
  const envSrc = raw.environment ?? extra.environment ?? screen?.environment ?? null;
  const envCaps = raw.envCaps ?? extra.envCaps ?? (envSrc ? resolveEnvironmentCapabilities(envSrc) : null);
  const coordTransform = raw.coordinateTransform ?? raw.coordTransform ?? screen?.coordinateTransform ?? screen?.coordTransform ?? null;
  const executionGraph = raw.executionGraph ?? raw.past?.executionGraph ?? extra.executionGraph ?? screen?.executionGraph ?? null;
  return asObservationFn({
    ...raw, coverage: raw.coverage ?? screen?.coverage ?? 'full',
    frameObsId: raw.frameObsId || raw.frame?.obsId || screen?.frameObsId || screen?.frame?.obsId || '',
    frameConsumed: Boolean(raw.frameConsumed ?? raw.frame?.consumed ?? screen?.frameConsumed ?? screen?.frame?.consumed ?? false),
    singleUseObservation: Boolean(raw.singleUseObservation ?? screen?.singleUseObservation ?? envCaps?.singleUseObservation ?? false),
    ...(coordTransform && { coordinateTransform: coordTransform, coordTransform }),
    ...(envSrc && { environment: envSrc }), ...(envCaps && { envCaps }), ...(executionGraph && { executionGraph }),
  });
}

function collapseWs(raw = '') {
  let [out, sp] = ['', true];
  for (const ch of String(raw ?? '')) if (ch <= ' ') { if (!sp) { out += ' '; sp = true; } } else { out += ch; sp = false; }
  return out.trim();
}

function parseAtPoint(said = '') {
  const toks = String(said ?? '').trim().split(' ');
  for (let i = toks.length - 2; i >= 0; i -= 1) {
    if (toks[i] !== 'at') continue;
    const parts = toks.slice(i + 1).join(' ').split(',');
    if (parts.length < 2) return null;
    const [x, y] = [Number(parts[0].trim()), Number(parts[1].trim().split(' ')[0])];
    return Number.isFinite(x) && Number.isFinite(y) ? [x, y] : null;
  }
  return null;
}

const firstQuotedText = (s = '') => { const a = s.indexOf('"'), b = a !== -1 ? s.indexOf('"', a + 1) : -1; return a !== -1 && b > a ? s.slice(a + 1, b) : ''; };

function endpointSig(target, toOn, coordSpace, controls) {
  if (toOn !== undefined && toOn !== null && toOn !== '') return `ctrl:${toOn}`;
  if (Array.isArray(target) && target.length >= 2) {
    const vp = normalizePointToView(target, coordSpace || 'view'), hit = vp ? resolvePointToControl(vp, controls).control?.n : null;
    return hit != null ? `ctrl:${hit}` : vp ? `${Math.round(vp[0])},${Math.round(vp[1])}` : String(target);
  }
  if (typeof target === 'number' && Number.isFinite(target)) return `ctrl:${target}`;
  return target !== undefined && target !== null && target !== '' ? String(target).trim() : '';
}

const [KEY_ALIAS, MOD_NAMES] = [{ ctrl: 'control', cmd: 'meta', command: 'meta', option: 'alt', esc: 'escape', return: 'enter' }, new Set(['alt', 'control', 'meta', 'shift'])];
function resolvePlanKeyChord(plan) {
  const normKey = (k) => (k === ' ' ? 'Space' : String(k ?? '').trim());
  const raw = Array.isArray(plan?.keys) && plan.keys.length ? plan.keys.map(normKey).filter(Boolean).join('+') : normKey(plan?.key);
  if (!raw || raw === '+') return raw;
  const parts = raw.split('+').map((p) => KEY_ALIAS[p.trim().toLowerCase()] ?? p.trim());
  const mods = parts.slice(0, -1).filter((m) => MOD_NAMES.has(m.toLowerCase())).map((m) => m[0].toUpperCase() + m.slice(1).toLowerCase());
  return mods.length === parts.length - 1 && mods.length > 0 ? `${[...new Set(mods)].sort().join('+')}+${parts.at(-1)}` : raw;
}

function burstSignatureOf(plan, controls = []) {
  if (!Array.isArray(plan?.burst) || !plan.burst.length) return '';
  const resolveEndpoint = (val, sub) => {
    if (!Array.isArray(val) || val.length < 2) return null;
    const vp = normalizePointToView(val, sub?.coordSpace || plan?.coordSpace || 'view'), hit = vp ? resolvePointToControl(vp, controls).control?.n : null;
    return hit != null ? `ctrl:${hit}` : vp ? [Math.round(vp[0]), Math.round(vp[1])] : val;
  };
  try { return canonicalBurstSignature(plan.burst, { resolveEndpoint }); } catch { return JSON.stringify(plan.burst); }
}

export function planSignature(plan, controls = []) {
  if (!plan) return 'none';
  const [ts, vp] = [plan.targetSpec, plan.targetId == null && plan.point ? normalizePointToView(plan.point, plan.coordSpace || 'view') : null];
  const tid = ts && (ts.kind === 'point' || ts.kind === 'region')
    ? `${ts.kind}:${ts.coordSpace}:${ts.x},${ts.y}${ts.kind === 'region' ? `,${ts.w},${ts.h}` : ''}`
    : (plan.targetId ?? (vp ? (resolvePointToControl(vp, controls).control?.n ?? `${Math.round(vp[0] / 8) * 8},${Math.round(vp[1] / 8) * 8}`) : ''));
  const textSig = EXACT_TEXT_OPS.has(plan.op) ? JSON.stringify(String(plan.text ?? '')) : collapseWs(plan.text ?? '').toLowerCase();
  const [keySig, burstSig] = [resolvePlanKeyChord(plan).toLowerCase(), burstSignatureOf(plan, controls)];
  const [toSig, fromSig] = [endpointSig(plan.to, plan.toOn, plan.coordSpace, controls), plan.targetId == null && plan.from != null ? endpointSig(plan.from, null, plan.coordSpace, controls) : ''];
  const surf = plan.url || plan.surfaceId || toSig || fromSig ? `|${plan.surfaceId ?? ''}:${plan.url ?? ''}:${toSig}:${fromSig}` : '';
  const extra = plan.value !== undefined || plan.direction || plan.scale !== undefined ? `|${plan.value ?? ''}:${plan.direction ?? ''}:${plan.scale ?? ''}` : '';
  const gameExtra = (plan.button && plan.button !== 'left') || plan.holdMs || burstSig ? `|${plan.button ?? 'left'}:${plan.holdMs ?? 0}:${burstSig}` : '';
  return `${plan.op}|${tid}|${textSig}|${keySig}|${Math.sign(Number(plan.dy) || 0)}${surf}${extra}${gameExtra}`;
}

function canonicalPlanKey(p, controls = []) {
  const direct = Boolean(p?.op === 'tell' || p?.op === 'done' || (p?.targetId != null && !p?.point));
  return JSON.stringify({
    direct, op: String(p?.op ?? ''), targetId: p?.targetId ?? null,
    toSig: endpointSig(p?.to, p?.toOn, p?.coordSpace, controls),
    fromSig: p?.from != null ? endpointSig(p.from, null, p?.coordSpace, controls) : '',
    surfaceId: String(p?.surfaceId ?? ''), url: String(p?.url ?? ''), text: String(p?.text ?? ''),
    key: resolvePlanKeyChord(p), button: p?.button ?? 'left', holdMs: Number(p?.holdMs) || 0,
    burstSig: burstSignatureOf(p, controls), value: p?.value ?? null, scale: p?.scale ?? null,
    direction: String(p?.direction ?? ''), dy: Number(p?.dy) || 0, point: p?.point ?? null, targetLabel: String(p?.targetLabel ?? ''),
  });
}

export function isPlanFalsified(p, failed = [], controls = [], view = VIEW_BOX) {
  if (!p || !failed.length) return false;
  const vp = p.point ? normalizePointToView(p.point, p.coordSpace || 'view', view) : null;
  const tid = p.targetId ?? (vp ? resolvePointToControl(vp, controls).control?.n ?? null : null);
  const ctrl = tid != null ? controls.find((c) => c.n === tid) : null;
  return failed.some((f) => {
    const [said, low] = [String(f?.said ?? ''), String(f?.said ?? '').toLowerCase()], sToks = low.split(' ');
    if (p.op === 'wait' && (low === 'wait' || f?.do === 'wait' || (f?.do === 'scroll' && Math.abs(Number(f?.dy)) < 1)) && outcomeCodeOf(f) === 'NO_CHANGE') return true;
    const fPt = parseAtPoint(said);
    if (p.op === 'click' && vp && fPt && Math.hypot(vp[0] - fPt[0], vp[1] - fPt[1]) <= 16) return true;
    if (p.op === 'scroll' && sToks[0] === 'scroll' && sToks[1] === (p.dy < 0 ? 'up' : 'down')) return true;
    if (p.op === 'tell') return sToks[0] === 'tell' && bare(p.text) === bare(firstQuotedText(said));
    if (p.op === 'type' && sToks[0] === 'type' && collapseWs(p.text).toLowerCase() === collapseWs(firstQuotedText(said)).toLowerCase() &&
      ((f?.on != null && tid != null && f.on === tid) || !ctrl?.name || bare(said).includes(bare(ctrl.name)))) return true;
    if (p.value !== undefined || p.text) return false;
    if (f?.on != null && tid != null && f.on === tid && (f.do ?? p.op) === p.op) return true;
    const qName = firstQuotedText(said);
    return Boolean(sToks[0] === p.op && ctrl?.name && qName && bare(ctrl.name) === bare(qName) && !fPt);
  });
}

function isTellOnPage(text, ctrls) {
  const want = bare(text ?? '');
  if (!want) return false;
  const rawPage = collapseWs(ctrls.map((c) => `${c.full ?? c.name ?? ''} ${c.now ?? ''} ${c.value ?? ''}`).join(' ')).toLowerCase();
  const page = ` ${bare(rawPage)} `, toks = want.split(' ').filter(Boolean);
  if (toks.filter((t) => [...t].some((c) => c >= '0' && c <= '9')).some((n) => !page.includes(` ${n} `))) return false;
  const rawWant = collapseWs(text).toLowerCase();
  if (rawWant && rawPage.includes(rawWant)) return true;
  const segs = segmentWords(rawWant).filter((w) => w.trim());
  if (segs.length > 1) return segs.filter((w) => rawPage.includes(w)).length * 2 >= segs.length;
  return toks.length > 0 && toks.filter((t) => page.includes(` ${t} `)).length * 2 >= toks.length;
}

export function rankCouncilPlans(plans = [], ir = {}, ctx = {}) {
  const cleanPlans = plans.filter(Boolean);
  if (!cleanPlans.length) return null;
  const [ctrls, view, rc] = [ir.controls ?? [], ir.view ?? VIEW_BOX, deriveRoutingContext(ir, ctx)];
  const [past, stuck] = [
    Array.isArray(ir.past) && ir.past.length ? ir.past : parseMomentResults(ctx.formattedMoment),
    ((ctx.stepState ?? rc.stepState)?.consecutiveNoops ?? 0) >= 2,
  ];
  const failed = [];
  for (let i = past.length - 1; i >= 0; i -= 1) {
    const s = past[i];
    if (s?.held || s?.outcome?.changed === false || FALSIFIED_CODES.has(outcomeCodeOf(s))) failed.push(s); else break;
  }
  const sigs = new Set(cleanPlans.map((p) => planSignature(p, ctrls)));
  const unfalsified = failed.length ? cleanPlans.filter((p) => !isPlanFalsified(p, failed, ctrls, view)) : cleanPlans;
  const base = unfalsified.length ? unfalsified : cleanPlans;
  const pool = sigs.size > 1 && base.some((p) => p.op !== 'done') ? base.filter((p) => p.op !== 'done') : base;
  const counts = new Map();
  for (const p of pool) { const sig = planSignature(p, ctrls); counts.set(sig, (counts.get(sig) ?? 0) + 1); }
  let [best, top, bestKey] = [null, -1, ''];
  for (const p of pool) {
    const vp = p.point ? normalizePointToView(p.point, p.coordSpace || 'view', view) : null;
    const tid = p.targetId ?? (vp ? resolvePointToControl(vp, ctrls).control?.n ?? null : null);
    const onCv = Boolean(vp && ctrls.some((c) => !c.out && (c.kind === 'drawing' || c.kind === 'canvas') && (p.targetId === c.n || (Math.abs(vp[0] - c.x) <= c.w / 2 && Math.abs(vp[1] - c.y) <= c.h / 2))));
    const [isPix, ungroundedTell] = [Boolean(p.pixelGrounder ?? p.capabilities?.pixelGrounder), p.op === 'tell' && !isTellOnPage(p.text, ctrls)];
    const rank = p.needsGrounding ? 0 : (p.value !== undefined || (p.op === 'type' && tid != null) || (!stuck && onCv && isPix)) ? 3 : (p.op === 'wait' || ungroundedTell || (vp && tid == null && ctrls.length && !onCv)) ? 1 : 2;
    const [score, key] = [(counts.get(planSignature(p, ctrls)) ?? 1) * 10 + rank, canonicalPlanKey(p, ctrls)];
    if (score > top || (score === top && key > bestKey)) [top, best, bestKey] = [score, p, key];
  }
  return best ? { ...best, allProposals: plans, consensus: sigs.size <= 1 } : null;
}

const asOpSet = (list) => (list instanceof Set ? list : Array.isArray(list) ? new Set(list) : null);

function collectSupportedOpSets(ir = {}, ctx = {}) {
  const envSets = [];
  const irEnv = ir?.envCaps ?? (ir?.environment ? resolveEnvironmentCapabilities(ir.environment) : null);
  if (irEnv?.supportedOps) envSets.push(asOpSet(irEnv.supportedOps));
  const hasCtxEnv = Boolean(ctx?.hasExplicitEnv || ctx?.environment || ctx?.screen?.environment || (ctx?.envCaps && !ctx?.isDefaultWebEnv));
  const ctxEnv = hasCtxEnv ? (ctx?.envCaps ?? resolveEnvironmentCapabilities(ctx?.environment ?? ctx?.screen?.environment)) : null;
  if (ctxEnv?.supportedOps) envSets.push(asOpSet(ctxEnv.supportedOps));
  const callerSets = [asOpSet(ir?.supportedOps), asOpSet(ctx?.supportedOps)].filter(Boolean);
  if (!callerSets.length) {
    const fb = (typeof ctx?.screen?.supportedOps === 'function' ? ctx.screen.supportedOps() : null) ??
      (typeof ctx?.task?.supportedOps === 'function' ? ctx.task.supportedOps(ir?.fixes ?? ctx?.fixes) : ctx?.task?.supportedOps);
    const fbSet = asOpSet(fb);
    if (fbSet) callerSets.push(fbSet);
  }
  return { envSets: envSets.filter(Boolean), callerSets };
}

export function isExtraOpAdvertised(op, ir = {}, ctx = {}) {
  if (!isOpSupported(op, ir, ctx)) return false;
  const list = ir?.supportedOps ?? ctx?.supportedOps ?? null;
  if (Array.isArray(list)) return list.includes(op);
  if (list instanceof Set) return list.has(op);
  const fx = ir?.fixes ?? ctx?.fixes ?? null;
  if (op === 'hover') return Boolean(fx?.gamePlay && ir?.gameState?.active === true);
  if (op === 'drag' || op === 'zoom') return Boolean(fx?.dragZoom);
  if (['open_tab', 'switch_tab', 'navigate', 'back', 'forward'].includes(op)) return Boolean(fx?.multiTab);
  return true;
}

export function isOpSupported(op, ir = {}, ctx = {}) {
  const { envSets, callerSets } = collectSupportedOpSets(ir, ctx);
  const fx = ir?.fixes ?? ctx?.fixes ?? null;
  const allowGameHover = op === 'hover' && Boolean(fx?.gamePlay && (ir?.gameState?.active ?? ctx?.gameState?.active));
  if (!META_TERMINAL_OPS.has(op) && envSets.some((s) => !s.has(op) && !(allowGameHover && s.has('click')))) return false;
  if (callerSets.some((s) => !s.has(op))) return false;
  if (envSets.length || callerSets.length) return true;
  if (op === 'hover') return fx && Object.hasOwn(fx, 'gamePlay') ? Boolean(fx.gamePlay && ir?.gameState?.active !== false) : true;
  if (op === 'drag' || op === 'zoom') {
    if (fx && Object.hasOwn(fx, 'dragZoom')) return Boolean(fx.dragZoom) && (op === 'zoom' || isDragDecoderInstalled());
    if (ctx?.instructions && String(ctx.instructions).includes('{"do": "click"') && !String(ctx.instructions).includes('{"do": "drag"')) return false;
    return true;
  }
  if (['open_tab', 'switch_tab', 'navigate', 'back', 'forward'].includes(op)) {
    if (fx && Object.hasOwn(fx, 'multiTab')) return Boolean(fx.multiTab);
    return Boolean(String(ctx?.formattedMoment ?? '').includes('"open_tab"') || String(ctx?.instructions ?? '').includes('"open_tab"'));
  }
  return true;
}

function gameplayStepExtras(plan, obs, opts) {
  const btn = plan?.button === 'right' || plan?.button === 'middle' ? plan.button : '';
  const rawHold = Math.round(Number(plan?.holdMs) || 0), holdMs = rawHold <= 0 ? 0 : Math.max(20, Math.min(2000, rawHold));
  const afterMs = Number.isFinite(Number(plan?.afterMs)) && Number(plan.afterMs) > 0 ? Math.min(300, Math.round(Number(plan.afterMs))) : 0;
  const burst = !opts?.__inBurst && Array.isArray(plan?.burst) && plan.burst.length > 0
    ? plan.burst.slice(0, 3).map((sub) => planToJobStep(sub, obs, { ...opts, __inBurst: true }))
    : null;
  return { ...(btn && { button: btn }), ...(holdMs > 0 && { holdMs }), ...(afterMs > 0 && { afterMs }), ...(burst?.length && { burst }) };
}

function validateAndMapTargetSpec(rawSpec, transform, activeObsId, plan, extras = {}) {
  const resolvedKey = (plan.op === 'key' || plan.op === 'hotkey') ? resolvePlanKeyChord(plan) : '';
  const fail = (reason) => ({
    do: plan.op, blockedReason: `nothing was done: ${reason}`, verificationStatus: VERIFICATION_STATUS.REFUSED,
    targetSpec: rawSpec, ...(plan.risk && { risk: String(plan.risk) }), ...(plan.rationale && { why: plan.rationale }),
  });
  if (!Number.isFinite(rawSpec.x) || !Number.isFinite(rawSpec.y)) return fail('non_finite_target_coordinates');
  if (rawSpec.kind === 'region' && (!Number.isFinite(rawSpec.w) || !Number.isFinite(rawSpec.h) || rawSpec.w <= 0 || rawSpec.h <= 0)) return fail('invalid_region_bounds');
  if (activeObsId && (!rawSpec.frameObsId || rawSpec.frameObsId !== activeObsId)) return fail('stale_or_missing_frame_obs_id');
  if (activeObsId && transform && transform.frameObsId !== activeObsId) return fail('stale_or_missing_frame_obs_id');
  if (!transform) {
    if (rawSpec.coordSpace !== 'surface') return fail('missing_coordinate_transform');
    const [cx, cy] = rawSpec.kind === 'region' ? [Math.round(rawSpec.x + rawSpec.w / 2), Math.round(rawSpec.y + rawSpec.h / 2)] : [Math.round(rawSpec.x), Math.round(rawSpec.y)];
    if (cx < 0 || cy < 0) return fail('mapped_point_out_of_bounds');
    return {
      do: plan.op, x: cx, y: cy, targetSpec: rawSpec, ...extras, ...(resolvedKey && { key: resolvedKey }),
      ...(rawSpec.kind === 'region' && { region: { x: rawSpec.x, y: rawSpec.y, w: rawSpec.w, h: rawSpec.h } }),
      ...((plan.op === 'type' || plan.op === 'tell') && { text: String(plan.text ?? '') }),
      ...(plan.risk && { risk: String(plan.risk) }), ...(plan.rationale && { why: plan.rationale }),
    };
  }
  const check = validateCoordinateTransform(transform, rawSpec, { activeObsId });
  if (!check.ok) return fail(check.reason);
  const [{ mapped }, width, height] = [check, Number(transform.width), Number(transform.height)];
  if (!Number.isFinite(mapped.x) || !Number.isFinite(mapped.y)) return fail('non_finite_target_coordinates');
  const [cx, cy] = rawSpec.kind === 'region' ? [Math.round(mapped.x + mapped.w / 2), Math.round(mapped.y + mapped.h / 2)] : [Math.round(mapped.x), Math.round(mapped.y)];
  if (cx < 0 || cy < 0 || cx >= width || cy >= height) return fail('mapped_point_out_of_bounds');
  if (rawSpec.kind === 'region') {
    const [rx, ry, rw, rh] = [Math.round(mapped.x), Math.round(mapped.y), Math.round(mapped.w), Math.round(mapped.h)];
    if (rw <= 0 || rh <= 0 || rx < 0 || ry < 0 || rx + rw > width || ry + rh > height) return fail('mapped_point_out_of_bounds');
  }
  return {
    do: plan.op, x: cx, y: cy, targetSpec: rawSpec, ...extras, ...(resolvedKey && { key: resolvedKey }),
    ...(rawSpec.kind === 'region' && { region: { x: mapped.x, y: mapped.y, w: mapped.w, h: mapped.h } }),
    ...((plan.op === 'type' || plan.op === 'tell') && { text: String(plan.text ?? '') }),
    ...(plan.risk && { risk: String(plan.risk) }), ...(plan.rationale && { why: plan.rationale }),
  };
}

export function planToJobStep(plan, obsOrControls = [], opts = {}) {
  const isObs = obsOrControls && typeof obsOrControls === 'object' && !Array.isArray(obsOrControls);
  const [obs, controls] = [isObs ? obsOrControls : {}, isObs ? (obsOrControls.controls ?? []) : (Array.isArray(obsOrControls) ? obsOrControls : [])];
  if (!plan || plan.op === 'wait' || plan.verifierRejected) {
    const blocked = plan?.blockedReason || (plan?.verifierRejected ? 'verifier_rejected' : '');
    if (opts?.allowNativeWait || plan?.noMutationRequired || blocked || plan?.verificationStatus || plan?.verifierRejected) {
      return {
        do: 'wait', ...(plan?.noMutationRequired && { noMutationRequired: true }), ...(plan?.verifierRejected && { verifierRejected: true }),
        ...(plan?.verificationStatus && { verificationStatus: plan.verificationStatus }), ...(blocked && { blockedReason: blocked }),
        ...(plan?.risk && { risk: String(plan.risk) }), why: plan?.rationale ?? '',
      };
    }
    return { do: 'scroll', dy: 0.1, ...(plan?.risk && { risk: String(plan.risk) }), why: plan?.rationale ?? '' };
  }
  const guardUnsupported = (step) => (!isOpSupported(plan.op, obs, opts)
    ? { ...step, do: plan.op, unsupported: true, blockedReason: step.blockedReason || unsupportedOpResult(plan.op) }
    : step);
  if ((plan.op === 'key' || plan.op === 'hotkey') && !resolvePlanKeyChord(plan)) {
    return guardUnsupported({
      do: plan.op, blockedReason: 'nothing was done: missing_key', verificationStatus: VERIFICATION_STATUS.REFUSED,
      ...(plan.risk && { risk: String(plan.risk) }), ...(plan.rationale && { why: plan.rationale }),
    });
  }
  const extras = gameplayStepExtras(plan, obsOrControls, opts);
  const transform = opts?.coordinateTransform ?? opts?.coordTransform ?? obs?.coordinateTransform ?? obs?.coordTransform ?? null;
  const activeObsId = String(opts?.activeObsId ?? opts?.frameObsId ?? obs?.frameObsId ?? obs?.frame?.obsId ?? (obs?.recordType === 'observation' ? obs.obsId : '') ?? '');
  const rawSpec = plan.targetSpec ?? (transform && plan.targetId == null && Array.isArray(plan.point)
    ? createTargetSpec({ kind: 'point', x: plan.point[0], y: plan.point[1], coordSpace: plan.coordSpace || transform.fromSpace || 'view', frameObsId: activeObsId || transform.frameObsId || '' })
    : null);
  if (rawSpec && (rawSpec.kind === 'point' || rawSpec.kind === 'region')) return guardUnsupported(validateAndMapTargetSpec(rawSpec, transform, activeObsId, plan, extras));
  const keepPoint = plan.targetId == null || plan.op === 'zoom' || plan.op === 'key' || plan.op === 'hover' || controls.find((c) => c.n === plan.targetId)?.kind === 'slider';
  const resolvedKey = (plan.op === 'key' || plan.op === 'hotkey') ? resolvePlanKeyChord(plan) : '';
  const step = canonicalizePointStep({
    do: plan.op, ...extras, ...(plan.targetId != null && { on: plan.targetId }), ...(plan.targetSpec && { targetSpec: plan.targetSpec }),
    ...(plan.surfaceId && { surfaceId: String(plan.surfaceId) }), ...(plan.url && { url: String(plan.url) }),
    ...(keepPoint && plan.point && { point: plan.point, coordSpace: plan.coordSpace || 'view' }),
    ...(plan.from != null && { from: plan.from }), ...(plan.to != null && { to: plan.to }), ...(plan.toOn != null && { toOn: plan.toOn }),
    ...(plan.value !== undefined && Number.isFinite(Number(plan.value)) && { value: Number(plan.value) }),
    ...(plan.scale !== undefined && Number.isFinite(Number(plan.scale)) && { scale: Number(plan.scale) }),
    ...(plan.direction && { direction: String(plan.direction) }),
    ...(plan.op === 'type' && { text: String(plan.text ?? '') }), ...(plan.op === 'scroll' && { dy: Number(plan.dy) || 200 }),
    ...(resolvedKey && { key: resolvedKey }), ...((plan.op === 'tell' || (plan.op === 'done' && plan.text)) && { text: String(plan.text ?? '') }),
    ...(plan.failed && { failed: true }),
    ...(plan.risk && { risk: String(plan.risk) }), ...(plan.place && plan.place), ...(plan.rationale && { why: plan.rationale }),
    ...(plan.unsupported && { unsupported: true }), ...(plan.blockedReason && { blockedReason: plan.blockedReason }),
  }, controls, true);
  return guardUnsupported(step);
}

export function planToWireText(plan, controls = [], opts = {}) {
  const s = planToJobStep(plan, controls, opts);
  const on = s.on != null ? (controls.find((c) => c.n === s.on)?.tag ?? s.on) : undefined;
  const toWire = s.to != null && !Array.isArray(s.to) && typeof s.to === 'number' ? (controls.find((c) => c.n === s.to)?.tag ?? s.to) : s.to;
  const wire = {
    do: s.do, ...(on != null && { on }), ...(s.surfaceId && { surfaceId: s.surfaceId }), ...(s.url && { url: s.url }),
    ...(s.x != null && { at: [s.x, s.y] }), ...(s.from != null && { from: s.from }), ...(toWire != null && { to: toWire }),
    ...(s.value !== undefined && { value: s.value }), ...(s.scale !== undefined && { scale: s.scale }), ...(s.direction && { direction: s.direction }),
    ...(s.row !== undefined && { row: s.row }), ...(s.column !== undefined && { column: s.column }),
    ...(s.table !== undefined && { table: s.table }), ...(s.what !== undefined && { what: s.what }),
    ...(s.text != null && { text: s.text }), ...(s.dy != null && { dy: s.dy }), ...(s.key != null && { key: s.key }),
    ...(s.button && { button: s.button }), ...(s.holdMs && { holdMs: s.holdMs }), ...(s.burst && { burst: s.burst }),
  };
  return opts?.actionFirst ? JSON.stringify(s.why && opts.includeWhy ? { ...wire, why: s.why } : wire) : `${s.why ? `${s.why}\n` : ''}${JSON.stringify(wire)}`;
}
