// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Canonical Slice-1 TurnIntent parser, confirmation-scope gate, escaped duplicate-key JSON guard,
// and structural RFC recipient semantics for ExecutionGraph (zero natural-language word lists, zero regexes).
import { inferLanguageFromScripts, parseStructuredQuantity } from './text.mjs';

const EMPTY_SET = Object.freeze(new Set());
export const [ADDITIVE_WORDS, ADDITIVE_VERBS, DELIVERY_WORDS, CHECK_WORDS, STOP_FILLERS, NAV_TO_PREV, ROUTE_WORDS, MSG_RECIPIENT_CUES] = [EMPTY_SET, EMPTY_SET, EMPTY_SET, EMPTY_SET, EMPTY_SET, EMPTY_SET, EMPTY_SET, EMPTY_SET];
export const WITHHOLD_PHRASES = Object.freeze([]);

const GOAL_KINDS = ['filter_or_view', 'prepare_or_cart', 'commit_action', 'answer_question', 'edit_fields'];
const [TURN_ACT_SET, GOAL_SET, VALID_COMMIT_SCOPES] = [new Set(['task', 'stop', 'modify', 'confirm_yes', 'confirm_no', 'aside']), new Set([...GOAL_KINDS, 'state_value', 'delivery_check', 'additive_step', 'staged_draft', 'commit_send']), new Set(['none', 'cart_or_draft', 'submit_or_pay'])];
const ACTION_TO_TURN_ACT = { new: 'task', continue: 'confirm_yes', change: 'modify', stop: 'stop', polite_ack: 'aside', elsewhere: 'aside', agree_yes: 'confirm_yes', agree_no: 'confirm_no' };
const BOOL_INTENT_KEYS = ['expects_answer', 'withholds_commit', 'authorized_delete', 'references_prior_turn'];

export const TURN_INTENT_SCHEMA = Object.freeze({
  type: 'object', additionalProperties: false,
  required: ['turn_act', 'expects_answer', 'authorized_commit', 'withholds_commit', 'authorized_delete', 'references_prior_turn', 'goal_kind', 'requirements', 'requested_quantity', 'uncertain'],
  properties: {
    turn_act: { type: 'string', enum: ['task', 'stop', 'modify', 'confirm_yes', 'confirm_no', 'aside'] }, expects_answer: { type: 'boolean' },
    authorized_commit: { type: 'string', enum: ['none', 'cart_or_draft', 'submit_or_pay'] }, withholds_commit: { type: 'boolean' },
    authorized_delete: { type: 'boolean' }, references_prior_turn: { type: 'boolean' }, goal_kind: { type: 'string', enum: GOAL_KINDS },
    requirements: { type: 'array', items: { type: 'string' } }, requested_quantity: { type: 'integer', minimum: 1 }, uncertain: { type: 'boolean' },
  },
});

const isTruthyHold = (v) => v === true || v === 'true' || v === 1 || v === '1';
const isFalsyAllow = (v) => v === false || v === 'false' || v === 0 || v === '0';
const parseConf = (v) => (v !== undefined && v !== null && v !== '' && typeof v !== 'boolean' ? Number(v) : NaN);
const isValidConf = (o) => !o || !Object.hasOwn(o, 'confidence') || o.confidence === undefined || (typeof o.confidence === 'number' && Number.isFinite(o.confidence) && o.confidence >= 0.6);

export function hasDuplicateJsonKeys(text) {
  if (typeof text !== 'string') return false;
  const stack = [];
  for (let i = 0; i < text.length; i += 1) {
    const ch = text[i];
    if (ch === '{') { stack.push(new Set()); continue; }
    if (ch === '}') { stack.pop(); continue; }
    if (ch !== '"') continue;
    const start = i;
    for (i += 1; i < text.length && text[i] !== '"'; i += 1) if (text[i] === '\\') i += 1;
    if (i >= text.length) return false;
    let p = i + 1;
    while (p < text.length && text[p] <= ' ') p += 1;
    if (text[p] === ':' && stack.length) {
      let key = text.slice(start + 1, i);
      try { key = JSON.parse(text.slice(start, i + 1)); } catch {}
      if (stack.at(-1).has(key)) return true;
      stack.at(-1).add(key);
      i = p;
    }
  }
  return false;
}

export function sliceTurnIntentJson(raw) {
  if (raw && typeof raw === 'object') return raw;
  const txt = String(raw ?? '').trim(), [i, j] = [txt.indexOf('{'), txt.lastIndexOf('}')];
  if (i < 0 || j <= i) return null;
  const slice = txt.slice(i, j + 1);
  if (hasDuplicateJsonKeys(slice)) return null;
  try { return JSON.parse(slice); } catch { return null; }
}

export function normalizeAuthorizedCommit(val, fallback = null) {
  if (val === false || val === 'none') return 'none';
  if (val === 'cart_or_draft') return 'cart_or_draft';
  if (val === true || val === 'submit_or_pay') return 'submit_or_pay';
  return fallback;
}

export function isConfirmedTurnIntent(intentOrTi, requiredCommitScope = 'submit_or_pay') {
  if (!intentOrTi || typeof intentOrTi !== 'object') return false;
  const [ti, reqScope] = [intentOrTi.turnIntent && typeof intentOrTi.turnIntent === 'object' ? intentOrTi.turnIntent : null, requiredCommitScope || 'submit_or_pay'];
  if (!isValidConf(intentOrTi) || !isValidConf(ti)) return false;
  for (const o of [intentOrTi, ti]) {
    if (o && (isTruthyHold(o.uncertain) || isTruthyHold(o.withholds_commit) || isTruthyHold(o.withholdsCommit) || isTruthyHold(o.expects_answer) ||
      isTruthyHold(o.stopBeforeCommit) || isTruthyHold(o.permissions?.stopBeforeCommit) || isFalsyAllow(o.confirmed) ||
      isFalsyAllow(o.allowCommit) || isFalsyAllow(o.permissions?.allowCommit))) return false;
  }
  if (ti || Object.hasOwn(intentOrTi, 'turn_act')) {
    const src = ti ?? intentOrTi;
    if (src.turn_act !== 'confirm_yes' || !VALID_COMMIT_SCOPES.has(src.authorized_commit) || typeof src.withholds_commit !== 'boolean' || typeof src.uncertain !== 'boolean') return false;
  }
  if ((ti?.authorized_commit ?? intentOrTi.authorized_commit) === 'cart_or_draft' && reqScope !== 'cart_or_draft') return false;
  const act = intentOrTi.action || ti?.turn_act || intentOrTi.turn_act || '';
  return act === 'agree_yes' || act === 'confirm_yes';
}

export function parseTurnIntent(raw, opts = {}) {
  if (typeof raw === 'string' && hasDuplicateJsonKeys(raw)) return null;
  const o = sliceTurnIntentJson(raw);
  if (!o || typeof o !== 'object') return null;
  const [strict, conf] = [opts.strict !== false, parseConf(o.confidence)];
  const [lowConf, badConfType] = [Number.isFinite(conf) && conf < 0.6, !isValidConf(o)];
  const [uncertainFlag, confirmedFalse, stopFlag, allowFalse] = [isTruthyHold(o.uncertain) || lowConf, isFalsyAllow(o.confirmed), isTruthyHold(o.stopBeforeCommit) || isTruthyHold(o.permissions?.stopBeforeCommit), isFalsyAllow(o.allowCommit) || (isFalsyAllow(o.permissions?.allowCommit) && o.authorized_commit !== 'cart_or_draft')];
  const reqs = Array.isArray(o.requirements) ? o.requirements.map((r) => String(r ?? '').trim()).filter(Boolean) : [];
  const rawQty = o.requested_quantity ?? o.requestedQuantity;
  const hasExpQty = (typeof rawQty === 'number' || (typeof rawQty === 'string' && rawQty.trim() !== '')) && typeof rawQty !== 'boolean' && Number.isFinite(Number(rawQty)) && Number(rawQty) >= 1;
  const utter = opts.utterance ?? o.utterance ?? '';
  const fbQty = strict ? Number(parseStructuredQuantity(utter, reqs, Array.isArray(o.references) ? o.references : [])) : 1;
  const qty = hasExpQty ? Math.max(1, Math.trunc(Number(rawQty))) : (Number.isFinite(fbQty) && fbQty >= 1 ? Math.trunc(fbQty) : (strict ? null : 1));
  const qtyMeta = qty ? { requested_quantity: qty, requestedQuantity: qty, quantitySource: o.quantitySource === 'explicit_structured' || (hasExpQty && Math.trunc(Number(rawQty)) > 1) || (Array.isArray(o.references) && o.references.some((r) => r?.quantitySource === 'explicit_structured')) ? 'explicit_structured' : 'default_cap_one' } : {};
  const meta = {
    ...(o.language && { language: String(o.language) }), ...(o.canonicalGoal && { canonicalGoal: String(o.canonicalGoal) }),
    ...(typeof o.target_reference === 'string' && o.target_reference && { target_reference: o.target_reference }),
    ...(Number.isFinite(conf) && { confidence: conf }), ...(utter !== '' && { utterance: String(utter) }),
    ...(Array.isArray(o.references) && { references: o.references }), ...(Array.isArray(o.constraints) && { constraints: o.constraints }),
    ...(confirmedFalse ? { confirmed: false } : o.confirmed === true ? { confirmed: true } : {}), ...(stopFlag && { stopBeforeCommit: true }), ...qtyMeta,
  };
  if (!TURN_ACT_SET.has(o.turn_act) && o.action in ACTION_TO_TURN_ACT && typeof o.continuation === 'boolean' && o.permissions && typeof o.permissions === 'object') {
    const rawAct = ACTION_TO_TURN_ACT[o.action], pStop = isTruthyHold(o.permissions.stopBeforeCommit), pAllow = o.permissions.allowCommit === true && !pStop;
    const badConfirm = rawAct === 'confirm_yes' && (uncertainFlag || badConfType || confirmedFalse || stopFlag || allowFalse || isTruthyHold(o.withholds_commit) || isTruthyHold(o.expects_answer));
    if (badConfirm && opts.rejectBadConfirm) return null;
    const [turnAct, auth] = [badConfirm ? (confirmedFalse ? 'confirm_no' : 'aside') : rawAct, !badConfirm && pAllow ? 'submit_or_pay' : 'none'];
    return {
      turn_act: turnAct, expects_answer: Boolean(o.expects_answer === true), authorized_commit: auth, withholds_commit: badConfirm ? true : pStop,
      authorized_delete: !badConfirm && o.authorized_delete === true, references_prior_turn: Boolean(o.continuation),
      goal_kind: GOAL_SET.has(o.goal_kind) ? o.goal_kind : (auth === 'submit_or_pay' ? 'commit_action' : pStop ? 'prepare_or_cart' : 'edit_fields'),
      requirements: reqs, uncertain: Boolean(uncertainFlag || badConfirm), permissions: badConfirm ? { ...o.permissions, allowCommit: false, stopBeforeCommit: true } : o.permissions, __stageBAction: true, ...meta,
    };
  }
  if (!TURN_ACT_SET.has(o.turn_act)) return null;
  if (o.turn_act === 'confirm_yes' && opts.rejectBadConfirm && (!VALID_COMMIT_SCOPES.has(o.authorized_commit) || typeof o.withholds_commit !== 'boolean' || o.withholds_commit || typeof o.uncertain !== 'boolean' || o.uncertain || badConfType || confirmedFalse || stopFlag || allowFalse || isTruthyHold(o.expects_answer))) return null;
  const auth = normalizeAuthorizedCommit(o.authorized_commit, strict ? null : 'none');
  if (strict && (!GOAL_SET.has(o.goal_kind) || !VALID_COMMIT_SCOPES.has(auth) || BOOL_INTENT_KEYS.some((k) => typeof o[k] !== 'boolean'))) return null;
  const badConfirm = o.turn_act === 'confirm_yes' && (uncertainFlag || badConfType || confirmedFalse || stopFlag || allowFalse || Boolean(o.withholds_commit) || Boolean(o.expects_answer));
  const isUncertainStop = strict && o.turn_act === 'stop' && uncertainFlag;
  const [effAct, effAuth, effWithhold] = [badConfirm ? (confirmedFalse ? 'confirm_no' : 'aside') : o.turn_act, (isUncertainStop || badConfirm || stopFlag || allowFalse) ? 'none' : auth, (isUncertainStop || badConfirm || stopFlag) ? true : Boolean(o.withholds_commit)];
  const defaultAllowCommit = effAct === 'confirm_yes' ? (effAuth === 'submit_or_pay' || effAuth === 'none') : effAuth === 'submit_or_pay';
  const permissions = { allowCommit: defaultAllowCommit, stopBeforeCommit: effWithhold, ...(o.permissions && typeof o.permissions === 'object' ? o.permissions : {}), ...(badConfirm || stopFlag || allowFalse ? { allowCommit: false } : {}), ...(badConfirm || stopFlag ? { stopBeforeCommit: true } : {}) };
  return {
    turn_act: effAct, expects_answer: typeof o.expects_answer === 'boolean' ? o.expects_answer : o.goal_kind === 'answer_question',
    authorized_commit: effAuth, withholds_commit: effWithhold, authorized_delete: (isUncertainStop || badConfirm) ? false : Boolean(o.authorized_delete),
    references_prior_turn: Boolean(o.references_prior_turn), goal_kind: GOAL_SET.has(o.goal_kind) ? o.goal_kind : 'edit_fields',
    requirements: reqs, uncertain: Boolean(uncertainFlag || (strict && badConfirm)), permissions, ...meta,
  };
}

const isEmailChar = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '.' || c === '_' || c === '-' || c === '+';

export function extractRecipientHint(utterance = '', opts = {}) {
  if (utterance && typeof utterance === 'object' && utterance.recipient) return String(utterance.recipient).trim();
  if (opts?.recipient) return String(opts.recipient).trim();
  if (opts?.turnIntent?.recipient) return String(opts.turnIntent.recipient).trim();
  const s = String(utterance ?? '');
  for (let at = s.indexOf('@'); at > 0; at = s.indexOf('@', at + 1)) {
    let [l, r] = [at - 1, at + 1];
    while (l >= 0 && isEmailChar(s[l])) l -= 1;
    while (r < s.length && isEmailChar(s[r])) r += 1;
    while (r > at + 1 && (s[r - 1] === '.' || s[r - 1] === '-')) r -= 1;
    const [local, domain] = [s.slice(l + 1, at), s.slice(at + 1, r)];
    if (local && domain.includes('.') && !domain.startsWith('.')) return `${local}@${domain}`;
  }
  return '';
}

export function parseIntentLexicalCues(enriched = {}, priorPermissions = null) {
  const [raw, ti] = [String(enriched.rawUtterance ?? '').trim(), enriched.turnIntent && typeof enriched.turnIntent === 'object' ? enriched.turnIntent : null];
  const uncertain = Boolean(enriched.permissions?.uncertain ?? (ti?.uncertain === true || (typeof ti?.confidence === 'number' && ti.confidence < 0.6)));
  const tiWithhold = Boolean(ti?.withholds_commit === true || ti?.permissions?.stopBeforeCommit === true || (!ti && priorPermissions?.withholdsCommit === true));
  const withholdsCommit = uncertain ? Boolean(priorPermissions?.withholdsCommit ?? true) : Boolean(enriched.permissions?.withholdsCommit ?? tiWithhold);
  const authorizedCommit = uncertain ? 'none' : String(enriched.permissions?.authorizedCommit ?? ti?.authorized_commit ?? (withholdsCommit ? 'none' : 'implicit'));
  const authorizedDelete = uncertain ? false : Boolean(enriched.permissions?.authorizedDelete ?? ti?.authorized_delete ?? false);
  const [isDelivery, isAdditive, isStateVal] = [enriched.goalKind === 'delivery_check' || ti?.goal_kind === 'delivery_check', enriched.goalKind === 'additive_step' || ti?.goal_kind === 'additive_step', enriched.goalKind === 'state_value' || ti?.goal_kind === 'state_value'];
  const isCommitGoal = !withholdsCommit && !isDelivery && !isStateVal && !isAdditive && (enriched.goalKind === 'commit_send' || ti?.goal_kind === 'commit_action');
  const goalKind = enriched.goalKind || (isDelivery ? 'delivery_check' : withholdsCommit ? 'staged_draft' : isStateVal ? 'state_value' : isAdditive ? 'additive_step' : isCommitGoal ? 'commit_send' : 'general');
  const recipient = String(enriched.recipient ?? ti?.recipient ?? extractRecipientHint(raw, { turnIntent: ti }));
  const structuredRefs = Array.isArray(enriched.references) && enriched.references.length ? enriched.references : (Array.isArray(ti?.references) ? ti.references : []);
  const explicitTiQty = Boolean(ti && Number.isInteger(ti.requested_quantity) && ti.requested_quantity > 1);
  const requestedQuantity = Math.max(1, Number(enriched.requestedQuantity ?? ti?.requested_quantity ?? parseStructuredQuantity(raw, ti?.requirements, structuredRefs)) || 1);
  const quantitySource = enriched.quantitySource === 'explicit_structured' || explicitTiQty || structuredRefs.some((r) => r && Number.isInteger(r.quantity) && r.quantity >= 1 && r.quantitySource === 'explicit_structured') ? 'explicit_structured' : 'default_cap_one';
  const constraints = Array.isArray(enriched.constraints) && enriched.constraints.length ? [...enriched.constraints] : (Array.isArray(ti?.constraints) && ti.constraints.length ? [...ti.constraints] : []);
  const references = [...structuredRefs];
  if (recipient && !references.some((r) => r.kind === 'recipient')) references.push({ refId: 'ref_recipient', kind: 'recipient', scope: 'target_surface', hint: recipient });
  if (!constraints.length) {
    const addC = (id, operator, refId, field, value, scope = 'target_surface') => constraints.push({ id, operator, refId, field, value, scope, negated: false });
    if (goalKind === 'delivery_check') addC('c_delivery', 'delivery_confirmed', 'ref_recipient', 'deliveryStatus', recipient || 'delivered');
    else if (goalKind === 'staged_draft') { if (recipient) addC('c_draft_to', 'eq', 'ref_recipient', 'recipient', recipient); addC('c_no_commit', 'eq', '', 'commitDispatches', 0, 'job'); }
    else if (goalKind === 'commit_send') addC('c_commit', 'effect_confirmed', 'ref_recipient', 'submission', recipient || 'submitted');
  }
  const requirements = Array.isArray(enriched.requirements) && enriched.requirements.length ? [...enriched.requirements] : (Array.isArray(ti?.requirements) ? [...ti.requirements] : []);
  return {
    rawUtterance: raw, language: enriched.language || ti?.language || inferLanguageFromScripts(raw, 'en'), goalKind, requestedQuantity, quantitySource,
    requirements, permissions: { authorizedCommit, withholdsCommit, authorizedDelete, uncertain }, references, constraints,
  };
}
