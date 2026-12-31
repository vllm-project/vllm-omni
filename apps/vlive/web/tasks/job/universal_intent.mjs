// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Slice-3 typed TurnIntent constraints/references, state-undo ledger, mixed-script entity extraction, and core TurnIntent re-exports.
import { hasDuplicateJsonKeys, isConfirmedTurnIntent, normalizeAuthorizedCommit, TURN_INTENT_SCHEMA } from '../../lib/intent_cues.mjs';
import * as textNs from '../../lib/text.mjs';
import { asValueConstraint, checkControlSatisfiesConstraint, matchControlsForConstraint } from '../../models/contracts.mjs';
import { buildControlRiskRequest, buildTurnIntentRequest, CONTROL_RISK_SCHEMA, EXTENDED_TURN_INTENT_SCHEMA } from '../../models/intent_prompts.mjs';
import { evaluateIntentConstraints, evaluateTypedConstraint, normalizeTypedConstraint, normalizeTypedReference, TYPED_CONSTRAINT_OPERATORS, TYPED_OP_SET } from './intent_constraints.mjs';
import {
  applyFailClosedIntent, bare, canRetryCommitPress, classifyControlRisk, ensureTurnIntent, evaluateUnaskedCommit, evaluateUnaskedDelete,
  expectsUniversalAnswer, HIGH_CONTROL_RISKS, inspectUniversalStep, isCommitAuthorized, isRepeatableStepperControl, isTerseBlockedByIntent,
  mapTurnActToTalkKind, parseControlRisk, parseTurnIntent, queryControlRisk, queryControlRiskInfo, queryTurnIntent, recordTurnIntent,
  registerTypedContractNormalizers, resolveIntentAndTexts, resolveQuestionIntent, structuralControlRisk, withPriorTurnContext,
} from './words.mjs';

export {
  applyFailClosedIntent, buildControlRiskRequest, buildTurnIntentRequest, canRetryCommitPress, classifyControlRisk, CONTROL_RISK_SCHEMA,
  ensureTurnIntent, evaluateIntentConstraints, evaluateTypedConstraint, evaluateUnaskedCommit, evaluateUnaskedDelete, expectsUniversalAnswer,
  EXTENDED_TURN_INTENT_SCHEMA, hasDuplicateJsonKeys, HIGH_CONTROL_RISKS, inspectUniversalStep, isCommitAuthorized, isConfirmedTurnIntent,
  isRepeatableStepperControl, isTerseBlockedByIntent, mapTurnActToTalkKind, normalizeAuthorizedCommit, normalizeTypedConstraint,
  normalizeTypedReference, parseControlRisk, parseTurnIntent, queryControlRisk, queryControlRiskInfo, queryTurnIntent, recordTurnIntent,
  registerTypedContractNormalizers, resolveIntentAndTexts, resolveQuestionIntent, structuralControlRisk, TURN_INTENT_SCHEMA,
  TYPED_CONSTRAINT_OPERATORS, withPriorTurnContext,
};

registerTypedContractNormalizers({
  normalizeConstraint: (c, i) => ('field' in (c ?? {}) || 'refId' in (c ?? {}) || 'id' in (c ?? {}) || TYPED_OP_SET.has(c?.operator) ? normalizeTypedConstraint(c, i) : asValueConstraint(c)),
  normalizeReference: normalizeTypedReference,
  normalizeGraphConstraint: normalizeTypedConstraint,
});

const [QUOTE_PAIRS, UNSPACED_SCRIPTS, UNDO_BY_PAST] = [[['"', '"'], ['“', '”'], ['「', '」'], ['«', '»']], new Set(['Han', 'Hiragana', 'Katakana', 'Thai']), new WeakMap()];
const MARK_RANGES = [[0x0300, 0x036f], [0x0483, 0x0489], [0x0591, 0x05c7], [0x0610, 0x061a], [0x064b, 0x065f], [0x0670, 0x0670], [0x0900, 0x0903], [0x093a, 0x0957], [0x0962, 0x0963], [0x0981, 0x0983], [0x09bc, 0x09cd], [0x0e31, 0x0e3a], [0x0e47, 0x0e4e]];

const inRanges = (cp, ranges) => ranges.some(([lo, hi]) => cp >= lo && cp <= hi);
const scriptOfChar = (ch) => (!ch ? '' : textNs.digitValueOf(ch) >= 0 ? 'Number' : ([...textNs.detectWritingScripts(ch)][0] ?? ''));
const trimUtterance = (raw) => String(raw ?? '').trim();
const basePlace = (s = '') => {
  const t = s.split(' ')[0] === 'click' ? s.slice(6) : s;
  const r = t.endsWith('"') ? t.lastIndexOf('" in row "') : -1;
  return textNs.normalizeTokens(t).slice(0, 3).join('_') === 'the_cell_in' && t.endsWith('")') && t.includes(' ("')
    ? t.slice(0, t.lastIndexOf(' ("'))
    : r > 9 ? t.slice(0, r + 1) : t;
};

export const normalizeZhPercent = (text) => String(text ?? '');

export function tokenizeMixedScript(text) {
  const [str, chars, out] = [String(text ?? ''), [...String(text ?? '')], []];
  let [curText, curScript, curStart, pos] = ['', '', 0, 0];
  const flush = (end) => { if (!curText) return; const t = curText; out.push({ text: t, lower: t.toLowerCase(), script: curScript, start: curStart, end, toString: () => t }); [curText, curScript] = ['', '']; };
  for (let i = 0; i < chars.length; i += 1) {
    const [ch, cp, nextSc] = [chars[i], chars[i].codePointAt(0), scriptOfChar(chars[i + 1] ?? '')];
    if (!((curText && inRanges(cp, MARK_RANGES)) || (curScript === 'Latin' && (ch === "'" || ch === '’' || ch === '-') && nextSc === 'Latin') || (curScript === 'Number' && (ch === '.' || ch === ',') && nextSc === 'Number'))) {
      const sc = scriptOfChar(ch);
      if (!sc) { flush(pos); pos += ch.length; continue; }
      if (sc !== curScript) { flush(pos); [curText, curScript, curStart] = ['', sc, pos]; }
    }
    curText += ch; pos += ch.length;
  }
  return (flush(str.length), out);
}

export function extractEntitySpans(text, controls = []) {
  const [str, toks, spans] = [String(text ?? ''), tokenizeMixedScript(text), []];
  const add = (s) => { const v = String(s ?? '').trim(); if (v.length >= 2 && !spans.includes(v)) spans.push(v); };
  for (const [open, close] of QUOTE_PAIRS) for (let at = str.indexOf(open), end = -1; at >= 0 && (end = str.indexOf(close, at + open.length)) >= 0; at = str.indexOf(open, end + close.length)) add(str.slice(at + open.length, end));
  for (const ctrl of controls) for (const raw of [ctrl?.name, ctrl?.of]) {
    const [trimmed, lToks] = [String(raw ?? '').trim(), tokenizeMixedScript(raw)];
    if (lToks.length === 1 && UNSPACED_SCRIPTS.has(lToks[0].script)) { if (str.includes(lToks[0].text)) add(lToks[0].text); }
    else if (lToks.length) for (let i = 0; i <= toks.length - lToks.length; i += 1) if (lToks.every((lt, k) => toks[i + k].lower === lt.lower)) add(trimmed);
  }
  return spans;
}

const scriptFamily = (sc) => (sc === 'Han' || sc === 'Hiragana' || sc === 'Katakana' ? 'CJK' : sc);
export function normalizeCodeSwitchedWritten(asSaid, inEnglish = asSaid) {
  const [said, eng] = [trimUtterance(asSaid), trimUtterance(inEnglish)];
  if (!said || !eng || said === eng) return said || eng;
  const toks = tokenizeMixedScript(said).filter((t) => t.script !== 'Number');
  const families = new Set(toks.map((t) => scriptFamily(t.script)));
  const latinWords = toks.filter((t) => t.script === 'Latin' && t.text.length >= 3 && t.text !== t.text.toUpperCase());
  return families.size >= 2 && (!families.has('Latin') || latinWords.length >= 2) ? eng : said;
}

export function bindStateUndo(past, enabled, turnIntent = null) {
  if (!Array.isArray(past)) return null;
  const cur = Object.assign(UNDO_BY_PAST.get(past) ?? { enabled: false, turnIntent: null, toggledOn: new Set(), undone: new Set() }, { enabled: Boolean(enabled), ...(turnIntent && { turnIntent }) });
  if (!Object.hasOwn(past, 'slice')) Object.defineProperty(past, 'slice', { configurable: true, value(...a) { const sub = Array.prototype.slice.apply(this, a); if (UNDO_BY_PAST.get(this)) UNDO_BY_PAST.set(sub, UNDO_BY_PAST.get(this)); return sub; } });
  return (UNDO_BY_PAST.set(past, cur), cur);
}
export const isStateUndoActive = (past) => Boolean(Array.isArray(past) && UNDO_BY_PAST.get(past)?.enabled);
export const recordAgentToggleOn = (past, said) => { const cur = Array.isArray(past) ? UNDO_BY_PAST.get(past) : null; if (cur?.enabled && said) cur.toggledOn.add(basePlace(said)); };
export function canUndoToggle(past, said, target) {
  const cur = Array.isArray(past) ? UNDO_BY_PAST.get(past) : null;
  if (!cur?.enabled || target?.kind === 'radio') return false;
  const [place, prior, item] = [basePlace(said), past.filter((p) => !p.held && basePlace(p.said) === basePlace(said)), bare(target?.name || target?.of || '')];
  const reqs = (cur.turnIntent?.requirements ?? []).map((r) => bare(r)).filter((r) => r.length >= 2);
  const resKey = prior.length === 1 ? textNs.normalizeTokens(prior[0].result ?? '').join('_') : '';
  const turnedOn = cur.toggledOn.has(place) || (prior.length === 1 && (resKey.includes('is_on_now') || resKey.includes('is_marked_now')));
  return !cur.undone.has(place) && turnedOn && prior.length < 2 && !(item && reqs.some((r) => item.includes(r) || (item.length >= 3 && r.includes(item)))) ? (cur.undone.add(place), true) : false;
}

const formStateToControls = (obs) => (obs?.formState?.length ? obs.formState.map((f, i) => ({ n: f.n ?? i + 1, id: f.localControlId, kind: f.kind || 'text field', name: f.name, of: f.of, value: f.value, now: f.value, redacted: f.redacted })) : (obs?.controls ?? []));
const isMarkedState = (now = '') => {
  const toks = textNs.normalizeTokens(now);
  return toks.some((t, i) => (t === 'marked' || t === 'on') && toks[i - 1] !== 'not');
};

export function findIntentConstraintViolation(step, target, job) {
  const ti = parseTurnIntent(job?.turnIntent ?? job?.intentIr?.turnIntent ?? job);
  const cs = (Array.isArray(job?.constraints) && job.constraints.length ? job.constraints : ti?.constraints) ?? [];
  if (!target || !cs.length) return null;
  for (const raw of cs) {
    const [c, owner] = [asValueConstraint(raw), target.of || target.cell?.row || target.inCard?.title || ''];
    const hits = matchControlsForConstraint([target], c);
    if (!hits.length && !(c.negated && c.targetLabel && owner && bare(owner).includes(bare(c.targetLabel)))) continue;
    if (step.do === 'type') {
      const after = { ...target, value: String(step.text ?? ''), now: String(step.text ?? '') };
      const ok = TYPED_OP_SET.has(raw?.operator) ? evaluateTypedConstraint(raw, { control: after }).satisfied : checkControlSatisfiesConstraint(after, c).satisfied;
      if (!ok) return { constraint: c, expected: c.negated ? `not ${c.textValue || c.numberValue || c.targetLabel}` : String(c.textValue || (c.operator === 'lte' ? `<= ${c.maxValue}` : c.operator === 'gte' ? `>= ${c.minValue}` : (raw?.value ?? c.numberValue ?? c.targetLabel))) };
    } else if (step.do === 'click' && c.negated) {
      if (['checkbox', 'radio', 'radio button', 'switch'].includes(target.kind)) {
        const wasOn = target.checked === true || target.marked === true || isMarkedState(target.now);
        if (!checkControlSatisfiesConstraint({ ...target, checked: !wasOn, marked: !wasOn, now: !wasOn ? 'on' : 'off' }, c).satisfied) return { constraint: c, expected: `not ${c.targetLabel || c.textValue}` };
      } else return { constraint: c, expected: `not ${c.targetLabel || c.textValue}` };
    }
  }
  return null;
}

export function findDoneConstraintViolation(controls, job, parseDropdownState, isPlaceholderOption, { obs = null, graph = null } = {}) {
  const jobText = typeof job === 'string' ? job : String(job?.written || job?.typed || job?.asSaid || '');
  const ti = job && typeof job === 'object' ? parseTurnIntent(job.turnIntent ?? job.intentIr?.turnIntent ?? job) : null;
  const cs = job && typeof job === 'object' ? (Array.isArray(job.constraints) && job.constraints.length ? job.constraints : (ti?.constraints?.length ? ti.constraints : (Array.isArray(job.constraints) && !jobText ? job.constraints : null))) : null;
  if (!cs) return null;
  const execGraph = graph ?? job?.executionGraph ?? null;
  for (const raw of cs) {
    if (['draft_saved', 'sent', 'delivered'].includes(raw?.operator)) continue;
    const c = raw?.targetLabel ? asValueConstraint(raw) : asValueConstraint({ ...raw, targetLabel: raw?.field ?? '', kind: typeof raw?.value === 'number' ? 'number' : typeof raw?.value === 'boolean' || raw?.operator === 'selected' ? 'option' : 'text', numberValue: typeof raw?.value === 'number' ? raw.value : undefined, textValue: typeof raw?.value === 'string' ? raw.value : undefined, selected: typeof raw?.value === 'boolean' ? raw.value : undefined });
    let matched = matchControlsForConstraint(controls, c);
    if (!matched.length && obs && obs.coverage !== 'full') continue;
    const ddValOf = (m) => (m.kind === 'dropdown' ? (parseDropdownState(m)?.chosen ?? String(m.value || m.now || '')) : String(m.value || m.now || ''));
    if (execGraph && (!matched.length || matched.every((m) => isPlaceholderOption(ddValOf(m), m)))) {
      const commitEv = execGraph.decisions().filter((d) => d.operation?.isCommit).map((d) => execGraph.deriveOperationEvidence(d.operationId)).findLast((ev) => ev.dispatches.length > 0 && ev.receipt?.status === 'ok');
      const pre = commitEv?.sourceObs ? matchControlsForConstraint(formStateToControls(commitEv.sourceObs), c) : [];
      if (pre.length && pre.some((p) => !isPlaceholderOption(ddValOf(p), p))) matched = pre;
    }
    for (const one of matched) {
      const state = one.kind === 'dropdown' ? parseDropdownState(one) : null, probe = state ? { ...one, value: state.chosen, now: '' } : one;
      const ok = TYPED_OP_SET.has(raw?.operator) ? evaluateTypedConstraint(raw, { control: probe }).satisfied : checkControlSatisfiesConstraint(probe, c).satisfied;
      if (!ok) {
        const alt = c.negated && state ? state.options?.find((o) => o !== state.chosen && !isPlaceholderOption(o)) : '';
        const expected = c.negated ? (alt || `not ${c.textValue || c.numberValue || c.targetLabel}`) : c.kind === 'text' ? (c.textValue || String(raw?.value ?? '')) : c.kind === 'number' ? String(c.numberValue ?? c.maxValue ?? c.minValue ?? raw?.value ?? '') : (c.selected === false ? 'off' : 'on');
        return { mismatch: true, control: one, expected, actual: state ? state.chosen : String(one.value || one.now || 'off') };
      }
    }
  }
  return !jobText || cs.some((c) => c.negated) ? { mismatch: false, handled: true } : null;
}

export async function findPendingCartControl(ctx, job = {}, controls = [], signal) {
  const ok = (p) => { const r0 = textNs.normalizeTokens(p.result ?? '')[0]; return !p.held && r0 !== 'nothing' && r0 !== 'refused'; };
  if (job.past?.some((p) => ok(p) && job.cartSteps?.has(p.said))) return null;
  for (const c of controls.filter((c) => c.n && !c.out && (c.kind === 'button' || c.kind === 'link') && (c.name || c.of) && !job.past?.some((p) => ok(p) && c.name && String(p.said ?? '').includes(c.name))).slice(0, 6)) if ((await queryControlRisk(ctx, job, c, null, signal)) === 'cart_or_draft' || signal?.aborted) return signal?.aborted ? null : c;
  return null;
}

export function extractGameplayGoalTarget(intentOrJob) {
  const src = typeof intentOrJob === 'string' ? { rawUtterance: intentOrJob } : (intentOrJob ?? {});
  if (src?.gameplayGoal && typeof src.gameplayGoal === 'object') {
    const g = src.gameplayGoal;
    return Object.freeze({ targetScore: Number(g.targetScore) || null, targetRounds: Number(g.targetRounds) || null, targetMoves: Number(g.targetMoves) || null, isGameStart: Boolean(g.isGameStart), goalKind: 'filter_or_view', isCommit: false });
  }
  const rawTi = src.turnIntent ?? src.intentIr?.turnIntent ?? (src.turn_act ? src : null);
  const ti = parseTurnIntent(rawTi);
  const cs = [...(ti?.constraints ?? (Array.isArray(rawTi?.constraints) ? rawTi.constraints : [])), ...(Array.isArray(src.constraints) ? src.constraints : [])];
  const [sc, rc, mc] = ['score', 'rounds', 'moves'].map((f) => cs.find((c) => c?.field === f && Number.isFinite(Number(c.value))));
  return (sc || rc || mc) ? Object.freeze({ targetScore: sc ? Number(sc.value) : null, targetRounds: rc ? Number(rc.value) : null, targetMoves: mc ? Number(mc.value) : null, isGameStart: false, goalKind: 'filter_or_view', isCommit: false }) : null;
}
