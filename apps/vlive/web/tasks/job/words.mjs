// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Pure structural control-state, operator-preserving name utilities, and core Slice-1 TurnIntent & ControlRisk contracts
// (zero natural-language word lists, zero regular expressions, zero Layer-3 imports).
import { parseTurnIntent as parseCoreTurnIntent, sliceTurnIntentJson, TURN_INTENT_SCHEMA } from '../../lib/intent_cues.mjs';
import { registerGraphHook } from '../../lib/records.mjs';
import { bare, isWordGrapheme, normalizeTokens, segmentGraphemes, unquoted, withoutShortForms } from '../../lib/text.mjs';
import { asPermissions, asValueConstraint } from '../../models/contracts.mjs';
import { buildControlRiskRequest, buildTurnIntentRequest, CONTROL_RISK_SCHEMA } from '../../models/intent_prompts.mjs';

export { bare, unquoted, withoutShortForms };

const isSpace = (ch) => ch === ' ' || ch === '\t' || ch === '\n' || ch === '\r' || ch === '\f' || ch === '\v' || ch === '\u00a0';
const OPERATOR_SIGNS = new Set(['+', '×', '÷', '=', '<', '>', '#', '%', '&', '@', '*', '/']);
const MINUS_SIGNS = new Set(['-', '−', '－']);
const PLUS_FULLWIDTH = '＋';

const NEVER_MATCH = Object.freeze({ test: () => false });
export const [SENDS, DELETES_IT, SENDS_THERE, DELETES_THERE] = [Object.freeze([]), Object.freeze([]), '', ''];
export const [DELETES, BIG, BIG_STRICT, LEAVES, DELETING, FINISHES] = [NEVER_MATCH, NEVER_MATCH, NEVER_MATCH, NEVER_MATCH, NEVER_MATCH, NEVER_MATCH];
export const isBigWord = () => false;

export function wantsCommit(job, _button, explicitTurnIntent = null) {
  const ti = explicitTurnIntent ?? (job && typeof job === 'object' ? (job.turnIntent ?? job.intentIr?.turnIntent ?? job) : null);
  return Boolean(ti && typeof ti === 'object' && !ti.withholds_commit && (ti.authorized_commit === 'submit_or_pay' || ti.authorized_delete === true));
}

// Preserves word runs plus semantic operator/symbol signs (`+ - − × ÷ = < > # % & @ * /`) while stripping prose punctuation.
export function signKey(words) {
  const [gs, parts] = [segmentGraphemes(String(words ?? '').toLowerCase()), []];
  let cur = '';
  for (let i = 0; i < gs.length; i += 1) {
    const g = gs[i];
    if (isWordGrapheme(g)) cur += g;
    else if (g === PLUS_FULLWIDTH || OPERATOR_SIGNS.has(g)) cur += g === PLUS_FULLWIDTH ? '+' : g;
    else if (MINUS_SIGNS.has(g)) {
      if (g === '-' && isWordGrapheme(gs[i - 1] ?? '') && isWordGrapheme(gs[i + 1] ?? '')) { if (cur) { parts.push(cur); cur = ''; } }
      else cur += '-';
    } else if (cur) { parts.push(cur); cur = ''; }
  }
  if (cur) parts.push(cur);
  return parts.join(' ');
}

export function contentOf({ now } = {}) {
  const raw = String(now ?? '');
  if (!raw) return '';
  const semi = raw.indexOf(';'), s = (semi >= 0 ? raw.slice(0, semi) : raw).trim() === 'has the cursor' ? (semi >= 0 ? raw.slice(semi + 1).trimStart() : '') : raw;
  return s === 'empty' || s.split(';')[0].split(' ')[0] === 'empty' ? '' : s;
}

export function isMarked({ now, checked, marked } = {}) {
  if (typeof checked === 'boolean' || typeof marked === 'boolean') return checked === true || marked === true;
  return normalizeTokens(now ?? '').some((t, i, a) => t === 'marked' && a[i - 1] !== 'not');
}

function containsExactSingleToken(hay, needle) {
  const [src, target] = [String(hay ?? ''), String(needle ?? '')];
  if (!target) return false;
  for (let at = src.indexOf(target); at >= 0; at = src.indexOf(target, at + 1)) {
    if ((!at || !isWordGrapheme(src[at - 1])) && (at + target.length >= src.length || !isWordGrapheme(src[at + target.length]))) return true;
  }
  return false;
}

// The names on the page that stand word for word in the job. “Tofu” doesn't count beside “Tofu and Vegetable stone pot”.
export function namedWordForWord(job, names) {
  const words = ` ${bare(job)} `;
  const stands = (name) => ([...String(name ?? '').trim()].some(isSpace) ? words.includes(` ${bare(name)} `) : containsExactSingleToken(job, name));
  const found = [...new Set(names)].filter((name) => bare(name) && stands(name));
  return found.filter((name) => !found.some((other) => other !== name && ` ${bare(other)} `.includes(` ${bare(name)} `)));
}

export const HIGH_CONTROL_RISKS = new Set(['irreversible_commit', 'destructive_delete', 'security_bypass']);
const CONTROL_RISKS = new Set(CONTROL_RISK_SCHEMA.properties.risk.enum);
const INTERSTITIAL_IDS = new Set(['proceed-button', 'advancedbutton', 'exceptiondialogbutton', 'ssl-override', 'bypass-warning']);
const EXTERNAL_SCHEMES = ['mailto:', 'tel:', 'javascript:', 'blob:', 'data:'];
const NON_ACTION_ROLES = new Set(['textbox', 'searchbox', 'spinbutton', 'combobox', 'listbox', 'list', 'slider', 'checkbox', 'radio', 'scrollbar', 'img', 'text']);
const isNonActionControl = (c) => {
  const kind = String(c?.kind ?? '');
  return c?.n === 0 || c?.isCanvas === true || Array.isArray(c?.options) || kind.includes('field') || NON_ACTION_ROLES.has(kind) || kind === 'dropdown' || kind === 'scroll area' || kind === 'drawing' || kind === 'corners' || kind === 'page';
};
const EMPTY_ASIDE_INTENT = Object.freeze({ turn_act: 'aside', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view', requirements: [], permissions: Object.freeze(asPermissions({})), constraints: Object.freeze([]) });
const [TURN_INTENT_CACHE, UTTERANCE_ANSWER_CACHE] = [new WeakMap(), new Map()];
const isTrueFlag = (v) => v === true || v === 'true' || v === 1 || v === '1';
const isFalseFlag = (v) => v === false || v === 'false' || v === 0 || v === '0';
const parseConf = (v) => (v !== undefined && v !== null && v !== '' && typeof v !== 'boolean' ? Number(v) : NaN);
const hasExplicitNavFields = (p) => Boolean(p && typeof p === 'object' && ('allowNewTab' in p || 'allowSwitchTab' in p || 'allowCrossOrigin' in p || 'allowHistoryNav' in p || Array.isArray(p.allowedHosts)));
const defHidden = (obj, map) => { for (const [k, v] of Object.entries(map)) if (v !== undefined) Object.defineProperty(obj, k, { value: v, enumerable: false }); return obj; };
const trimUtterance = (raw) => String(raw ?? '').trim();

const defaultNormalizeConstraint = (c, i = 0) => { const vc = asValueConstraint({ targetLabel: c?.targetLabel ?? c?.field, ...c }); return 'field' in (c ?? {}) || 'id' in (c ?? {}) || 'refId' in (c ?? {}) || 'value' in (c ?? {}) ? { ...vc, id: String(c?.id || `c_${i + 1}`), operator: String(c?.operator || vc.operator || 'eq'), refId: String(c?.refId ?? ''), field: String(c?.field ?? vc.targetLabel ?? '').trim(), value: c?.value !== undefined ? c.value : (vc.numberValue ?? (vc.textValue || vc.selected)), scope: String(c?.scope || 'target_surface'), negated: vc.negated } : vc; };
const defaultNormalizeReference = (r, i = 0) => ({ refId: String(r?.refId ?? `ref_${i}`), ...(r && typeof r === 'object' ? r : {}) });
let contractNorms = { normalizeConstraint: defaultNormalizeConstraint, normalizeReference: defaultNormalizeReference, normalizeGraphConstraint: defaultNormalizeConstraint };
export function registerTypedContractNormalizers({ normalizeConstraint, normalizeReference, normalizeGraphConstraint } = {}) {
  const nc = typeof normalizeConstraint === 'function' ? normalizeConstraint : defaultNormalizeConstraint;
  contractNorms = {
    normalizeConstraint: nc,
    normalizeReference: typeof normalizeReference === 'function' ? normalizeReference : defaultNormalizeReference,
    normalizeGraphConstraint: typeof normalizeGraphConstraint === 'function' ? normalizeGraphConstraint : nc,
  };
}

function attachContracts(target, rawPerms, rawConstraints, explicitNav, extra = {}) {
  const permissions = defHidden(asPermissions(rawPerms), { __explicitNav: Boolean(explicitNav) });
  const constraints = Array.isArray(rawConstraints) ? rawConstraints.map((c, i) => contractNorms.normalizeConstraint(c, i)) : [];
  if (extra.utterance !== undefined) target.utterance = String(extra.utterance);
  if (Array.isArray(extra.references)) target.references = Object.freeze(extra.references.map((r, i) => contractNorms.normalizeReference(r, i)));
  for (const k of ['uncertain', 'confirmed', 'stopBeforeCommit']) if (typeof extra[k] === 'boolean') target[k] = extra[k];
  return Object.assign(target, { permissions, constraints });
}

function detectRefusalOrUncertainty(_utterance = '', obj = null) {
  const conf = parseConf(obj?.confidence);
  return {
    isRefusal: Boolean(obj?.turn_act === 'confirm_no' || obj?.turn_act === 'stop' || obj?.action === 'agree_no' || isFalseFlag(obj?.confirmed)),
    isUncertain: Boolean(isTrueFlag(obj?.uncertain) || (Number.isFinite(conf) && conf < 0.6)),
  };
}

export function applyFailClosedIntent(rawOrUtterance, prior = null) {
  const isStr = typeof rawOrUtterance === 'string';
  const [utterance, obj] = [isStr ? rawOrUtterance : String(rawOrUtterance?.utterance ?? ''), isStr ? sliceTurnIntentJson(rawOrUtterance) : rawOrUtterance];
  const parsed = obj ? parseTurnIntent(obj, { utterance: utterance || undefined }) : null;
  const { isRefusal, isUncertain } = detectRefusalOrUncertainty(utterance, obj);
  const priorPerms = asPermissions(prior?.permissions ?? prior ?? {});
  const priorWithhold = Boolean(prior?.withholds_commit ?? prior?.withholdsCommit ?? priorPerms.stopBeforeCommit ?? true);
  if (!parsed || isRefusal || isUncertain) {
    const keepWithhold = isRefusal || isUncertain ? true : priorWithhold;
    const navOk = (k) => Boolean(prior && priorPerms[k] && parsed?.permissions?.[k] && !isUncertain && !isRefusal);
    const mergedPerms = { allowNewTab: navOk('allowNewTab'), allowSwitchTab: navOk('allowSwitchTab'), allowCrossOrigin: navOk('allowCrossOrigin'), allowHistoryNav: navOk('allowHistoryNav'), allowCommit: false, stopBeforeCommit: keepWithhold, allowedHosts: priorPerms.allowedHosts };
    const base = { turn_act: isRefusal ? 'confirm_no' : (parsed?.turn_act && parsed.turn_act !== 'confirm_yes' ? parsed.turn_act : 'aside'), expects_answer: Boolean(parsed?.expects_answer), authorized_commit: 'none', withholds_commit: keepWithhold, authorized_delete: false, references_prior_turn: Boolean(parsed?.references_prior_turn ?? Boolean(prior)), goal_kind: parsed?.goal_kind === 'answer_question' ? 'answer_question' : 'prepare_or_cart', requirements: parsed?.requirements ?? prior?.requirements ?? [] };
    return attachContracts(base, mergedPerms, parsed?.constraints ?? prior?.constraints ?? [], true, { utterance, references: obj?.references ?? prior?.references ?? [], uncertain: Boolean(isUncertain || !parsed) });
  }
  return parsed;
}

export function parseTurnIntent(raw, opts = {}) {
  const core = parseCoreTurnIntent(raw, { ...opts, strict: true });
  if (!core) return opts?.priorIntent || opts?.priorPermissions ? applyFailClosedIntent('', opts.priorIntent ?? opts.priorPermissions) : null;
  const { permissions: rawPerms, constraints: rawConstraints, references: rawRefs, utterance, __stageBAction, ...base } = core;
  const o = typeof raw === 'object' && raw ? raw : sliceTurnIntentJson(raw);
  const built = attachContracts(base, rawPerms, rawConstraints, Boolean(__stageBAction || hasExplicitNavFields(o?.permissions)), {
    utterance: opts?.utterance ?? utterance, references: rawRefs, uncertain: core.uncertain,
    ...(typeof core.confirmed === 'boolean' && { confirmed: core.confirmed }), ...(core.stopBeforeCommit === true && { stopBeforeCommit: true }),
  });
  return core.uncertain && (opts?.priorIntent || opts?.priorPermissions) ? applyFailClosedIntent(o ?? raw, opts.priorIntent ?? opts.priorPermissions) : built;
}

export function recordTurnIntent(transcript, intent) {
  const [cleanText, parsed] = [trimUtterance(transcript), parseTurnIntent(intent, { utterance: trimUtterance(transcript) || undefined })];
  if (!cleanText || !parsed) return parsed;
  if (UTTERANCE_ANSWER_CACHE.size >= 64) UTTERANCE_ANSWER_CACHE.delete(UTTERANCE_ANSWER_CACHE.keys().next().value);
  if (parsed.expects_answer === true || parsed.authorized_delete === true) UTTERANCE_ANSWER_CACHE.set(cleanText, parsed.expects_answer === true);
  else UTTERANCE_ANSWER_CACHE.delete(cleanText);
  return parsed;
}
export const expectsUniversalAnswer = (text) => UTTERANCE_ANSWER_CACHE.get(trimUtterance(text));

export function resolveQuestionIntent(line, job = null) {
  const rawTi = job?.turnIntent ?? job?.intentIr?.turnIntent ?? (typeof job?.expects_answer === 'boolean' ? job : null) ?? (line && typeof line === 'object' ? (line.turnIntent ?? line) : null);
  const ti = (rawTi && typeof rawTi === 'object' ? parseTurnIntent(rawTi) : null) ?? (typeof rawTi?.expects_answer === 'boolean' ? rawTi : null);
  if (ti) return (ti.expects_answer === true || ti.goal_kind === 'answer_question') ? true : ti.expects_answer === false ? false : null;
  const cached = expectsUniversalAnswer(typeof line === 'string' ? line : String(line?.written || line?.typed || job?.written || job?.typed || ''));
  return typeof cached === 'boolean' ? cached : null;
}

export const isTerseBlockedByIntent = (job) => { const ti = job?.turnIntent ?? job?.intentIr?.turnIntent, cs = ti?.constraints ?? job?.constraints ?? []; return Boolean(ti?.withholds_commit || ti?.permissions?.stopBeforeCommit || ti?.expects_answer || cs.length >= 2 || cs.some((c) => c?.negated || c?.kind === 'number' || (c?.operator && c.operator !== 'eq')) || (ti?.requirements?.length ?? 0) >= 2); };

const sessionOf = (c) => (typeof c === 'function' ? c : c && typeof c === 'object' ? (c.sessionHistory ?? c.episodicGraph ?? (typeof c.put === 'function' ? c.put : null)) : null);
export async function queryTurnIntent(ctxOrFn, transcript, context = {}, signal) {
  if (transcript && typeof transcript === 'object') return parseTurnIntent(transcript);
  const cleanText = trimUtterance(transcript);
  if (!cleanText) return { ...EMPTY_ASIDE_INTENT, permissions: asPermissions({}), constraints: [] };
  const customFn = typeof ctxOrFn === 'function' ? null : ctxOrFn?.classifyIntent;
  const session = !customFn && context.state !== 'confirm' ? sessionOf(ctxOrFn) : null;
  const store = session ? (TURN_INTENT_CACHE.get(session) ?? TURN_INTENT_CACHE.set(session, new Map()).get(session)) : null;
  const cacheKey = `${TURN_INTENT_SCHEMA.required.length}|${context.extended ? 'x' : ''}|${context.state || 'task'}|${context.asked || ''}|${context.priorJob || ''}|${context.inEnglish || ''}|${cleanText}`;
  if (store?.has(cacheKey)) return store.get(cacheKey);
  const req = buildTurnIntentRequest(cleanText, context);
  const raw = customFn ? await customFn(cleanText, context, signal) : typeof ctxOrFn === 'function' ? await ctxOrFn(req, signal) : await ctxOrFn?.put?.(req, signal);
  if (typeof sliceTurnIntentJson(raw)?.do === 'string') return (context.jobRef && (context.jobRef.schemaMockUnsupported = true), null);
  const parsed = parseTurnIntent(raw, { utterance: cleanText });
  if (parsed && store) { if (store.size >= 64) store.delete(store.keys().next().value); store.set(cacheKey, parsed); }
  return parsed;
}

export function ensureTurnIntent(ctx, job, signal) {
  if (!job || job.schemaMockUnsupported) return Promise.resolve(null);
  const existing = job.turnIntent && typeof job.turnIntent === 'object' ? parseTurnIntent(job.turnIntent) : (job.intentIr?.turnIntent && typeof job.intentIr.turnIntent === 'object' ? parseTurnIntent(job.intentIr.turnIntent) : null);
  const [key, startEpoch] = [trimUtterance(job.asSaid || job.typed || job.written || ''), job.turnEpoch ?? 1];
  if (existing && (!job.turnIntentFor || job.turnIntentFor === key)) return Promise.resolve(existing);
  if (!key || bare(key) === 'the job') return Promise.resolve(null);
  return queryTurnIntent(ctx, key, { state: 'task', priorJob: job.priorWritten, inEnglish: job.inEnglish, extended: Boolean(ctx?.fixes?.universalIntent), jobRef: job }, signal)
    .then((r) => (r && !signal?.aborted && (job.turnEpoch ?? 1) === startEpoch ? (Object.assign(job, { turnIntent: r, turnIntentFor: key }), r) : null));
}

export function structuralControlRisk(ctrl = {}) {
  if (!ctrl || ['text', 'page', 'scroll area'].includes(ctrl.kind ?? '')) return 'safe_ui';
  if (HIGH_CONTROL_RISKS.has(ctrl.risk)) return ctrl.risk;
  if (INTERSTITIAL_IDS.has(String(ctrl.attrId || ctrl.id || '').toLowerCase())) return 'security_bypass';
  const [name, href, cType, fMethod] = [String(ctrl.name ?? '').trim(), String(ctrl.href ?? '').toLowerCase(), String(ctrl.controlType ?? ctrl.type ?? '').toLowerCase(), String(ctrl.formMethod ?? '').toLowerCase()];
  if (ctrl.personal === true || ctrl.isPersonal === true || ctrl.kind === 'password field' || cType === 'password' || cType === 'file' || ctrl.hasPaymentField === true) return 'irreversible_commit';
  const isSearchForm = String(ctrl.formRole ?? '').toLowerCase() === 'search';
  const isSubmitType = (cType === 'submit' || (ctrl.inForm === true && !cType && String(ctrl.kind ?? '').toLowerCase() === 'button')) && ctrl.asks !== false && ctrl.enter !== 'shows' && fMethod !== 'get' && !isSearchForm;
  const isPost = fMethod === 'post' && !['button', 'reset'].includes(cType) && ['button', 'submit', 'image'].includes(cType || String(ctrl.kind ?? '').toLowerCase());
  if ((href && EXTERNAL_SCHEMES.some((s) => href.startsWith(s))) || isPost || isSubmitType || ctrl.sends === true) return 'irreversible_commit';
  if (ctrl.asks === true || ctrl.enter === 'asks') return null;
  if (CONTROL_RISKS.has(ctrl.risk)) return ctrl.risk;
  if ((name && [...name].every((c) => (c >= '0' && c <= '9') || c === ':' || c === ' ')) || normalizeTokens(ctrl.place ?? '').join('_').includes('number_of_a_page')) return 'safe_ui';
  if (ctrl.inForm === true || Boolean(fMethod) || cType === 'submit') return null;
  if (ctrl.toggle === true || ctrl.opens === true || (ctrl.ariaPressed !== undefined && ctrl.ariaPressed !== '')) return 'safe_ui';
  return ctrl.inNav === true && !ctrl.leaves && Boolean(href) ? 'safe_ui' : null;
}

export const parseControlRisk = (raw) => { const o = sliceTurnIntentJson(raw); return o && CONTROL_RISKS.has(o.risk) ? { risk: o.risk } : null; };

export async function queryControlRiskInfo(ctxOrFn, job, ctrl, step, signal) {
  const kTail = String(step?.key || '').split('+').at(-1).toLowerCase();
  const enterFires = ctrl?.enter === 'asks' && (!step || (step.do === 'key' && ['enter', 'return', 'numpadenter', 'numpadreturn'].includes(kTail)) || (step.do === 'type' && !ctrl?.lines && (String(step.text ?? '').includes('\n') || String(step.text ?? '').includes('\r'))));
  const explicitAsks = ctrl?.asks === true && ctrl?.defaultAsks !== true;
  const mustHold = Boolean(explicitAsks || ctrl?.sends === true || enterFires), fallbackRisk = (mustHold || ctrl?.asks === true || (ctrl?.enter === 'asks' && !step)) ? 'irreversible_commit' : 'safe_ui';
  const clamp = (res) => (mustHold && !HIGH_CONTROL_RISKS.has(res.risk) ? { risk: 'irreversible_commit', explicit: false } : res);
  const fast = HIGH_CONTROL_RISKS.has(step?.risk) ? step.risk : structuralControlRisk(ctrl);
  const customFn = typeof ctxOrFn === 'function' ? null : ctxOrFn?.classifyRisk;
  const canQuery = Boolean(customFn || typeof ctxOrFn === 'function' || typeof ctxOrFn?.put === 'function');
  const ti = parseTurnIntent(job?.turnIntent ?? job?.intentIr?.turnIntent);
  const checkPostDelete = Boolean(fast === 'irreversible_commit' && !HIGH_CONTROL_RISKS.has(step?.risk) && canQuery && ti?.authorized_delete === true && ti?.authorized_commit !== 'submit_or_pay');
  if ((fast && !checkPostDelete) || job?.schemaMockUnsupported || !canQuery) return clamp(fast ? { risk: fast, explicit: true } : { risk: fallbackRisk, explicit: false });
  const [cache, key] = [job ? (job.controlRiskCache ??= new Map()) : null, `${ctxOrFn?.screen?.layout ?? 0}:${ctrl?.n ?? ctrl?.id ?? ctrl?.name ?? ''}`];
  if (cache?.has(key)) return clamp(cache.get(key));
  const req = buildControlRiskRequest(ctrl, ctxOrFn?.screen?.controls?.[0]?.kind === 'page' ? ctxOrFn.screen.controls[0].name : '');
  const raw = customFn ? await customFn(ctrl, { job, step }, signal) : typeof ctxOrFn === 'function' ? await ctxOrFn(req, signal) : await ctxOrFn.put(req, signal);
  if (typeof sliceTurnIntentJson(raw)?.do === 'string') return (job && (job.schemaMockUnsupported = true), clamp({ risk: fast || fallbackRisk, explicit: false }));
  const parsed = parseControlRisk(raw), out = clamp({ risk: parsed?.risk ?? (fast || fallbackRisk), explicit: Boolean(parsed || fast) });
  return (cache?.set(key, out), out);
}

function normalizeRiskArgs(jobOrCtrl, ctrlOrOpts, step, signal) {
  const isCtrlLike = (x) => Boolean(x && typeof x === 'object' && !('past' in x || 'written' in x || 'typed' in x || 'turnIntent' in x || 'controlRiskCache' in x) && ('kind' in x || 'name' in x || 'type' in x || 'asks' in x || 'personal' in x || 'isPersonal' in x || 'enter' in x || 'n' in x || 'href' in x || 'risk' in x));
  if (!isCtrlLike(ctrlOrOpts) && isCtrlLike(jobOrCtrl)) {
    const isAbort = Boolean(ctrlOrOpts && typeof ctrlOrOpts === 'object' && 'aborted' in ctrlOrOpts), opts = isAbort ? {} : (ctrlOrOpts ?? {});
    return { job: opts.job ?? null, ctrl: jobOrCtrl, step: opts.step ?? (isAbort ? null : step) ?? null, signal: isAbort ? ctrlOrOpts : (signal ?? step) };
  }
  return { job: jobOrCtrl, ctrl: ctrlOrOpts, step, signal };
}

export const classifyControlRisk = async (ctxOrFn, jobOrCtrl, ctrlOrOpts, step, signal) => { const a = normalizeRiskArgs(jobOrCtrl, ctrlOrOpts, step, signal); return (await queryControlRiskInfo(ctxOrFn, a.job, a.ctrl, a.step, a.signal)).risk; };
export const queryControlRisk = classifyControlRisk;
export const mapTurnActToTalkKind = (ti, job = {}) => !ti ? null : ti.turn_act === 'stop' ? 'stop' : ti.turn_act === 'confirm_no' ? (job.asks ? 'stop' : 'change') : ti.turn_act === 'confirm_yes' ? (job.asks || job.state === 'stopped' ? 'go_on' : job.state === 'done' ? 'change' : null) : ti.turn_act === 'aside' ? 'else' : ti.turn_act === 'modify' ? 'change' : ti.turn_act === 'task' ? 'new' : null;
export const withPriorTurnContext = (w = {}, prior = '') => ({ asSaid: `[Prior completed request: "${prior}"] ${w.asSaid || w.written || ''}`, written: `[Prior completed request: "${prior}"] ${w.written || w.asSaid || ''}`, inEnglish: `[Prior completed request: "${prior}"] ${w.inEnglish || w.written || ''}` });

const STEPPER_SYMBOLS = new Set(['+', '-', '＋', '－', '−', '⊕', '⊖']);
export const isRepeatableStepperControl = (ctrl = {}) => STEPPER_SYMBOLS.has(String(ctrl?.name ?? '').trim()) || ctrl?.role === 'spinbutton' || ctrl?.ariaValuenow !== undefined;
export function canRetryCommitPress(job = {}, said = '', ctrl = {}) {
  if (isRepeatableStepperControl(ctrl)) return true;
  const recent = (job.past ?? []).slice(job.since ?? 0).filter((p) => !p.held), lastIdx = recent.findLastIndex((p) => p.said === said);
  if (lastIdx < 0) return false;
  const isNoopRes = (r = '') => { const first = normalizeTokens(r)[0]; return first === 'nothing' || first === 'refused'; };
  return isNoopRes(recent[lastIdx].result) || recent.slice(lastIdx + 1).some((p) => { const v = normalizeTokens(p.said ?? '')[0]; return !isNoopRes(p.result) && p.said !== said && v !== 'scroll' && v !== 'wait'; });
}

export const isCommitAuthorized = (ti, allowDeleteFallback = false) =>
  Boolean(ti && !ti.withholds_commit && ti.turn_act !== 'stop' && ti.turn_act !== 'confirm_no' && ti.turn_act !== 'aside' &&
    (ti.authorized_commit === 'submit_or_pay' || (allowDeleteFallback && ti.authorized_delete === true) || (ti.authorized_commit === 'cart_or_draft' && ti.goal_kind === 'commit_action')));

export function resolveIntentAndTexts(input, extra = null) {
  const pickTi = (x) => (x && typeof x === 'object' && !Array.isArray(x) ? parseTurnIntent(x.turnIntent ?? x.intentIr?.turnIntent ?? ('turn_act' in x || 'action' in x ? x : null)) : null);
  const turnIntent = pickTi(extra) ?? pickTi(input);
  const fromObj = (o) => (o && typeof o === 'object' && !Array.isArray(o) ? [o.asSaid, o.typed, o.written, o.inEnglish, ...(o.rawUtterances ?? [])] : []);
  const rawList = Array.isArray(input) ? input : typeof input === 'string' ? [input] : fromObj(input);
  return { turnIntent, texts: [...rawList, ...(!rawList.length ? fromObj(extra) : [])].filter((s) => typeof s === 'string' && s.trim()) };
}

export function evaluateUnaskedCommit(ctrl = {}, utterances, intentOrJob = null, step = null) {
  const { turnIntent, texts } = resolveIntentAndTexts(utterances, intentOrJob);
  if (!turnIntent || (texts.length && texts.every((w) => bare(w) === 'the job'))) return false;
  const expRisk = HIGH_CONTROL_RISKS.has(step?.risk) ? step.risk : (HIGH_CONTROL_RISKS.has(ctrl?.risk) ? ctrl.risk : '');
  if (expRisk === 'destructive_delete') return false;
  if (!(expRisk === 'irreversible_commit' || structuralControlRisk(ctrl) === 'irreversible_commit' || ctrl?.enter === 'asks' || ctrl?.asks === true)) return false;
  return !isCommitAuthorized(turnIntent, !expRisk);
}

export function evaluateUnaskedDelete(ctrl = {}, written, intentOrJob = null, step = null) {
  const { turnIntent, texts } = resolveIntentAndTexts(written, intentOrJob);
  if (!turnIntent || (texts.length && texts.every((w) => bare(w) === 'the job'))) return false;
  const expRisk = HIGH_CONTROL_RISKS.has(step?.risk) ? step.risk : (HIGH_CONTROL_RISKS.has(ctrl?.risk) ? ctrl.risk : '');
  return expRisk === 'destructive_delete' ? !turnIntent.authorized_delete : false;
}

export async function inspectUniversalStep(ctx, job = {}, step, hit, signal) {
  const kTail = String(step?.key || 'Enter').split('+').at(-1).toLowerCase();
  const isEnterKey = step?.do === 'key' && ['enter', 'return', 'numpadenter', 'numpadreturn'].includes(kTail);
  const isNewlineSubmit = step?.do === 'type' && !hit?.lines && (String(step.text ?? '').includes('\n') || String(step.text ?? '').includes('\r'));
  const explicitAsks = Boolean(hit && hit.asks === true && hit.defaultAsks !== true);
  const isHighMeta = Boolean(hit && (hit.personal === true || hit.isPersonal === true || explicitAsks || HIGH_CONTROL_RISKS.has(hit.risk) || HIGH_CONTROL_RISKS.has(step?.risk)));
  if (!hit || (step.do !== 'click' && step.do !== 'key' && step.do !== 'type')) return null;
  if (step.do === 'key' && !isEnterKey && ![' ', 'space', 'spacebar', 'delete', 'del', 'backspace'].includes(kTail)) return null;
  if (isNonActionControl(hit) && !isHighMeta && !(hit.enter === 'asks' && (isEnterKey || isNewlineSubmit))) return null;
  const texts = [job.asSaid, job.typed, job.written, job.inEnglish].filter(Boolean);
  const [isPlaceholder, turnIntent] = [!texts.length || texts.every((w) => bare(w) === 'the job'), await ensureTurnIntent(ctx, job, signal)];
  if (signal?.aborted) return null;
  const { risk: rawRisk, explicit } = await queryControlRiskInfo(ctx, job, hit, step, signal);
  const [hitType, hitKind, hitMethod] = [String(hit.controlType ?? hit.type ?? '').toLowerCase(), normalizeTokens(hit.kind ?? '')[0] ?? '', String(hit.formMethod ?? '').toLowerCase()];
  const isSubmitter = (hitType === 'submit' || (hit.inForm === true && hitKind === 'button' && hitType !== 'button' && hitType !== 'reset') || ((isEnterKey || isNewlineSubmit) && (hit.enter === 'asks' || hit.inForm === true))) && hitMethod !== 'get' && hit.enter !== 'shows' && String(hit.formRole ?? '').toLowerCase() !== 'search';
  const forcedFormSubmit = Boolean((turnIntent?.withholds_commit || turnIntent?.authorized_commit === 'none') && !turnIntent?.authorized_delete && isSubmitter && hit.asks !== false);
  const risk = forcedFormSubmit && rawRisk === 'safe_ui' ? 'irreversible_commit' : rawRisk;
  if (signal?.aborted || (risk === 'safe_ui' && !explicit && !(turnIntent?.turn_act === 'stop' && turnIntent?.uncertain))) return null;
  const hasRiskModel = Boolean(typeof ctx === 'function' || ctx?.classifyRisk || typeof ctx?.put === 'function');
  const [label, commitOk, rawHit] = [bare(hit.name || hit.of || ''), isCommitAuthorized(turnIntent, !hasRiskModel || !explicit), String(hit.name ?? '')];
  const colIdx = [rawHit.indexOf(':'), rawHit.indexOf('：')].filter((i) => i > 0).sort((a, b) => a - b)[0];
  const suf = colIdx !== undefined ? bare(rawHit.slice(colIdx + 1)) : '';
  const [named, cartOk] = [(Boolean(label) && texts.some((s) => bare(s).includes(label))) || (suf.length >= 2 && texts.some((s) => bare(s).includes(suf))), commitOk || turnIntent?.authorized_commit === 'cart_or_draft' || turnIntent?.goal_kind === 'prepare_or_cart' || (risk === 'cart_or_draft' && (job.cartSteps?.size ?? 0) > 0)];
  const filterBlocked = Boolean(risk !== 'safe_ui' && risk !== 'destructive_delete' && !isPlaceholder && !named && turnIntent?.goal_kind === 'filter_or_view' && !turnIntent.withholds_commit && !cartOk && !turnIntent.authorized_delete && risk !== 'security_bypass');
  const unaskedDelete = risk === 'destructive_delete' && !isPlaceholder && Boolean(turnIntent && !turnIntent.authorized_delete);
  const withheld = (risk === 'irreversible_commit' && Boolean(turnIntent?.withholds_commit)) || Boolean(turnIntent?.turn_act === 'stop' && turnIntent?.uncertain);
  const unaskedCommit = risk === 'irreversible_commit' && !isPlaceholder && Boolean(turnIntent && !commitOk);
  return { control: hit, risk, explicitRisk: explicit || forcedFormSubmit, turnIntent, filterBlocked, unaskedDelete, withheld, unaskedCommit, needsConfirm: HIGH_CONTROL_RISKS.has(risk) || explicitAsks };
}

registerGraphHook('enrichIntent', (spec, priorPermissions) => {
  const [raw, out] = [trimUtterance(spec?.rawUtterance ?? ''), {}];
  const ti = spec?.turnIntent ? parseTurnIntent(spec.turnIntent, { utterance: raw, priorIntent: spec.priorIntent, priorPermissions }) : null;
  const { isRefusal, isUncertain } = detectRefusalOrUncertainty(raw, spec?.turnIntent);
  if (ti?.constraints?.length && !spec?.constraints?.length) out.constraints = ti.constraints.map((c, i) => contractNorms.normalizeGraphConstraint(c, i));
  if (ti?.references?.length && !spec?.references?.length) out.references = ti.references.map((r, i) => contractNorms.normalizeReference(r, i));
  if (ti?.requestedQuantity !== undefined && spec?.requestedQuantity === undefined) out.requestedQuantity = ti.requestedQuantity;
  if (ti?.quantitySource && !spec?.quantitySource) out.quantitySource = ti.quantitySource;
  if (ti?.turn_act === 'stop' && (ti?.uncertain || isUncertain)) { if (!spec?.goalKind) out.goalKind = 'uncertain_stop'; out.permissions = { authorizedCommit: 'none', withholdsCommit: true, authorizedDelete: false, uncertain: true }; }
  else if ((isRefusal || isUncertain) && (priorPermissions || spec?.priorIntent || spec?.turnIntent)) {
    const fc = applyFailClosedIntent(spec?.turnIntent ?? raw, spec?.priorIntent ?? priorPermissions);
    out.permissions = { authorizedCommit: 'none', withholdsCommit: Boolean(fc.withholds_commit), authorizedDelete: false, uncertain: Boolean(isUncertain) };
  }
  return out;
});
