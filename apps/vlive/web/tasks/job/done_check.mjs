// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex, zero-wordlist deterministic pre-"done" verification (`doneCheck`):
// reads typed ExecutionGraph records and structured TurnIntent constraints directly,
// skips free-text fields already holding verbatim typed text, and accepts polarity-neutral option toggles.
import { isSensitiveControl } from '../../lib/records.mjs';
import { compareFieldValues, containsTokenSequence, detectWritingScripts, extractNumbers, normalizeTokens, parseFiniteNumber, plain } from '../../lib/text.mjs';
import { asValueConstraint, checkControlSatisfiesConstraint, matchControlsForConstraint } from '../../models/contracts.mjs';
import { called } from './steps.mjs';
import { bare, contentOf, isMarked, unquoted } from './words.mjs';

const RAW_SENTENCE_SEG = new Intl.Segmenter('und', { granularity: 'sentence' });
const OPTION_KINDS = new Set(['checkbox', 'radio', 'switch', 'option', 'menuitemcheckbox', 'menuitemradio']);
const isOptionControlKind = (k) => { const low = String(k ?? '').toLowerCase(); return OPTION_KINDS.has(low) || low === 'radio button'; };
const UNSPACED_SCRIPTS = new Set(['Han', 'Hiragana', 'Katakana', 'Thai']);
const HAS_CURSOR = ({ isFocused, now }) => Boolean(isFocused) || String(now ?? '').split(';')[0].trim() === 'has the cursor';
const isFieldControl = (one) => { const kind = String(one?.kind ?? ''); return kind.includes('field'); };

const isExecGraph = (g) => Boolean(g && typeof g.decisions === 'function' && typeof g.deriveOperationEvidence === 'function');
const resolveExecGraph = (...holders) => holders.map((h) => (isExecGraph(h) ? h : isExecGraph(h?.executionGraph) ? h.executionGraph : null)).find(Boolean) ?? null;
const unwrapObs = (cOrObs) => (cOrObs?.recordType === 'observation' ? { obs: cOrObs, controls: cOrObs.controls ?? [] } : { obs: null, controls: Array.isArray(cOrObs) ? cOrObs : [] });
const formStateToControls = (obs) => (obs?.formState?.length ? obs.formState.map((f, i) => ({ n: f.n ?? i + 1, id: f.localControlId, kind: f.kind || 'text field', name: f.name, of: f.of, value: f.value, now: f.value, redacted: f.redacted })) : (obs?.controls ?? []));

export function inspectObservationControlState(obs, controlOrId) {
  if (!obs || typeof obs !== 'object') return 'unknown';
  const localId = typeof controlOrId === 'object' ? String(controlOrId?.id ?? controlOrId?.tag ?? controlOrId?.n ?? '') : String(controlOrId ?? '').split('::').at(-1);
  const hit = (obs.controls ?? []).find((c) => c && (c === controlOrId || [String(c.id ?? c.tag ?? c.n), String(c.id ?? ''), String(c.tag ?? ''), String(c.n ?? '')].includes(localId)));
  return !hit ? (obs.coverage === 'full' ? 'absent' : 'unknown') : (hit.redacted || isSensitiveControl(hit) ? 'redacted' : String(hit.value || (hit.now && hit.now !== 'empty' ? hit.now : 'empty')));
}

export const normalizeSpokenNumbers = (text) => String(text ?? '');

function extractQuotedStrings(src) {
  const out = [];
  for (const [open, close] of [['"', '"'], ['“', '”'], ['「', '」'], ['«', '»']]) {
    for (let i = src.indexOf(open); i >= 0;) {
      const end = src.indexOf(close, i + open.length);
      if (end < 0) break;
      out.push(src.slice(i + open.length, end));
      i = src.indexOf(open, end + close.length);
    }
  }
  return out;
}

export function openSuggestions(controlsOrObs, pastOrGraph) {
  const [{ controls }, graph] = [unwrapObs(controlsOrObs), resolveExecGraph(pastOrGraph)];
  if (graph && graph.decisions().length > 0) {
    const lastDec = graph.decisions().filter((d) => d.verdict === 'authorized' && graph.deriveOperationEvidence(d.operationId).receipt?.status === 'ok').at(-1);
    const typed = lastDec?.operation?.actionKind === 'type' ? String(lastDec.operation.step?.text ?? '').trim() : '';
    if (!typed) return null;
    const localId = String(lastDec.operation.targetSpec?.localControlId ?? lastDec.operation.step?.on ?? '');
    const field = controls.find((one) => one.n && isFieldControl(one) && ([String(one.id ?? ''), String(one.tag ?? ''), String(one.n ?? '')].includes(localId) || HAS_CURSOR(one) || bare(contentOf(one)) === bare(typed)));
    const items = controls.filter((one) => one.n && one.kind === 'item' && one.name && bare(one.name).startsWith(bare(typed)) && bare(one.name) !== bare(typed));
    return items.length ? { key: `suggest:${field?.name || typed}`, field: field?.name || 'the field', suggestions: items.slice(0, 3).map((i) => `"${i.name}"`).join(', ') } : null;
  }
  const last = Array.isArray(pastOrGraph) ? pastOrGraph.filter(({ held }) => !held).at(-1) : null;
  const said = String(last?.said ?? ''), q1 = said.indexOf('"'), q2 = q1 > 0 ? said.indexOf('"', q1 + 1) : -1;
  const typed = normalizeTokens(said)[0] === 'type' && q2 > q1 && normalizeTokens(said.slice(q2 + 1))[0] === 'into' ? said.slice(q1 + 1, q2).trim() : '';
  if (!typed) return null;
  const res = String(last.result ?? ''), shown = [];
  for (const seg of res.split(';')) {
    const col = seg.indexOf(':');
    if (col > 0 && normalizeTokens(seg.slice(0, col)).slice(-3).join('_') === 'in_sight_now') shown.push(...extractQuotedStrings(seg.slice(col + 1)));
  }
  const field = controls.find((one) => one.n && isFieldControl(one) && (HAS_CURSOR(one) || bare(contentOf(one)) === bare(typed)));
  const items = controls.filter((one) => one.n && one.kind === 'item' && one.name && (shown.includes(one.name) || (field && HAS_CURSOR(field) && bare(one.name).startsWith(bare(typed)) && bare(one.name) !== bare(typed))));
  return items.length ? { key: `suggest:${field?.name || typed}`, field: field?.name || 'the field', suggestions: items.slice(0, 3).map((i) => `"${i.name}"`).join(', ') } : null;
}

export function unappliedFilter(controlsOrObs, pastOrGraph) {
  const [{ controls }, graph] = [unwrapObs(controlsOrObs), resolveExecGraph(pastOrGraph)];
  const flagged = controls.find((one) => one.n && one.kind === 'button' && !one.asks && !one.opens && normalizeTokens(one.now ?? '').join('_').includes('not_pressed_yet_since'));
  if (flagged) return { key: `apply:${flagged.n}`, target: flagged };
  const lastDec = graph?.decisions?.().filter((d) => d.verdict === 'authorized' && graph.deriveOperationEvidence(d.operationId).receipt?.status === 'ok').at(-1);
  if (lastDec?.operation?.actionKind === 'type') {
    const lid = String(lastDec.operation.targetSpec?.localControlId ?? lastDec.operation.step?.on ?? '');
    const field = controls.find((one) => one.n && isFieldControl(one) && [String(one.id ?? ''), String(one.tag ?? ''), String(one.n ?? '')].includes(lid));
    const btn = field?.name ? controls.find((one) => one.n && one.kind === 'button' && !one.asks && !one.opens && one.of && bare(one.of) === bare(field.name)) : null;
    if (btn) return { key: `apply:${btn.n}`, target: btn };
  }
  return null;
}

const isToggleChecked = (one) => typeof one?.checked === 'boolean' ? one.checked : typeof one?.marked === 'boolean' ? one.marked : isMarked(one) || normalizeTokens(one?.now ?? '').some((t, i, a) => ['on', 'checked', 'selected', 'marked'].includes(t) && a[i - 1] !== 'not');

function splitClauses(text) {
  const delims = new Set(['.', '!', '?', ',', ';', '，', '；', '。', '！', '？']), out = [];
  for (const { segment: sent } of RAW_SENTENCE_SEG.segment(String(text ?? ''))) {
    let cur = '';
    for (let i = 0; i < sent.length; i += 1) {
      const ch = sent[i], isDec = ch === '.' && (sent[i - 1] >= '0' && sent[i - 1] <= '9') && (sent[i + 1] >= '0' && sent[i + 1] <= '9');
      if (!isDec && delims.has(ch)) { if (cur.trim()) out.push(cur.trim()); cur = ''; } else cur += ch;
    }
    if (cur.trim()) out.push(cur.trim());
  }
  return out;
}

const extractDropdownChosen = (raw) => {
  const s = String(raw ?? '').trim(), col = s.indexOf(':');
  if (col <= 0 || s.slice(0, col).trim() !== 'chosen') return null;
  const rest = s.slice(col + 1), optIdx = rest.indexOf(';');
  return (optIdx >= 0 ? rest.slice(0, optIdx) : rest).trim();
};
function normalizeControlForConstraint(ctrl) {
  const base = { ...ctrl, marked: isToggleChecked(ctrl) };
  if (ctrl?.kind === 'dropdown' || ctrl?.kind === 'list') {
    const fallback = String(ctrl.value ?? '').trim() || contentOf(ctrl).trim();
    return { ...base, value: ctrl.chosen !== undefined ? String(ctrl.chosen).trim() : (extractDropdownChosen(ctrl.now) ?? extractDropdownChosen(ctrl.value) ?? fallback), now: '' };
  }
  return { ...base, value: ctrl?.value, now: contentOf(ctrl) };
}

const isPlaceholderStr = (v, ctrl = null) => !normalizeTokens(v).length || Boolean(Array.isArray(ctrl?.options) && ctrl.options.length > 0 && String(ctrl.options[0] ?? '').trim() === String(v ?? '').trim());

function evalStructuredConstraint(normCtrl, rawC) {
  const op = rawC?.operator || 'eq';
  if (op === 'selected' || typeof rawC?.value === 'boolean' || rawC?.kind === 'option' || rawC?.kind === 'boolean') {
    const want = typeof rawC?.value === 'boolean' ? rawC.value : (rawC?.selected !== false);
    const rawOk = isToggleChecked(normCtrl) === want;
    return { satisfied: rawC?.negated ? !rawOk : rawOk };
  }
  const actualStr = String(normCtrl.value ?? normCtrl.now ?? '').trim();
  if (op === 'range') return { satisfied: rawC?.negated !== checkControlSatisfiesConstraint(normCtrl, rawC).satisfied };
  const isNumeric = ['lt', 'lte', 'gt', 'gte'].includes(op) || typeof rawC?.value === 'number' || rawC?.kind === 'number';
  const expected = isNumeric ? (typeof rawC?.value === 'number' ? rawC.value : (rawC?.value ?? rawC?.numberValue ?? rawC?.maxValue ?? rawC?.minValue)) : String(rawC?.value ?? rawC?.textValue ?? '');
  const cmpStr = isNumeric && (normCtrl.kind === 'dropdown' || normCtrl.kind === 'list') && actualStr.endsWith('+') ? actualStr.slice(0, -1).trimEnd() : actualStr;
  const rawOk = !isNumeric && op === 'contains'
    ? containsTokenSequence(actualStr, expected)
    : Boolean(cmpStr) && compareFieldValues(cmpStr, expected, { kind: isNumeric ? 'number' : 'text', operator: op });
  return { satisfied: rawC?.negated ? !rawOk : rawOk };
}

function resolveControlsForConstraint(controls, compat) {
  const raw = matchControlsForConstraint(controls, compat);
  if (raw.length <= 1 || !compat.targetLabel) return raw;
  const want = normalizeTokens(compat.targetLabel).join(' ');
  const exact = raw.filter((c) => normalizeTokens(c.name ?? '').join(' ') === want || normalizeTokens(`${c.name ?? ''} ${c.of ?? ''}`).join(' ') === want);
  return exact.length ? exact : raw;
}

function selectLatestStructuredConstraints(list) {
  const kept = [];
  const seenPointOps = new Set();
  for (let i = list.length - 1; i >= 0; i -= 1) {
    const c = list[i];
    if (!c || ['draft_saved', 'sent', 'delivered', 'effect_confirmed', 'delivery_confirmed'].includes(c.operator)) continue;
    const op = c.operator || (c.kind === 'option' || c.kind === 'boolean' ? 'selected' : 'eq');
    const slot = ['eq', 'selected'].includes(op) ? `${normalizeTokens(c.field ?? c.targetLabel ?? '').join(' ')}|${c.targetId ?? ''}|${op}` : '';
    if (slot) { if (seenPointOps.has(slot)) continue; seenPointOps.add(slot); }
    kept.unshift(c);
  }
  return kept;
}

function wasControlToggledInTurn(ctrl, jobOrText, graph, pastFallback = []) {
  const ids = [String(ctrl?.id ?? ''), String(ctrl?.tag ?? ''), String(ctrl?.n ?? '')].filter(Boolean);
  if (graph) {
    const turnId = graph.latestIntent?.()?.turnId ?? '';
    const decs = turnId && typeof graph.decisionsForTurn === 'function' ? graph.decisionsForTurn(turnId) : graph.decisions();
    const hit = decs.some((d) => {
      if (d.verdict !== 'authorized' || d.operation?.actionKind !== 'click') return false;
      const ev = graph.deriveOperationEvidence(d.operationId);
      if (!ev.dispatches.length || ev.receipt?.status !== 'ok' || ev.receipt?.stateDelta?.changed === false) return false;
      const lid = String(d.operation?.targetSpec?.localControlId ?? d.operation?.step?.on ?? '');
      return ids.includes(lid);
    });
    if (hit) return true;
  }
  const past = Array.isArray(pastFallback) ? pastFallback : (Array.isArray(jobOrText?.past) ? jobOrText.past.slice(jobOrText.since ?? 0) : []);
  const callStr = `click ${called(ctrl)}`;
  return past.some((p) => {
    const r0 = normalizeTokens(p?.result ?? '')[0];
    return !p?.held && r0 !== 'nothing' && r0 !== 'refused' && (p?.said === callStr || (ctrl?.name && normalizeTokens(p?.said ?? '')[0] === 'click' && String(p?.said ?? '').includes(`"${ctrl.name}"`)));
  });
}

function isFreeTextVerbatimTyped(target, jobText) {
  const kind = String(target?.kind ?? '').toLowerCase();
  if (kind !== 'text field' && kind !== 'search field') return false;
  const val = String(target?.value ?? contentOf(target) ?? '').trim();
  if (!val || extractNumbers(val).length === 0) return false;
  const raw = String(jobText ?? '');
  if (extractQuotedStrings(raw).some((q) => q.trim() === val || q.includes(val))) return true;
  return val.length >= 4 && [...val].some((c) => c.toLowerCase() !== c.toUpperCase()) && raw.toLowerCase().includes(val.toLowerCase());
}

function extractDirectFieldNumber(jobText, target) {
  if (isFreeTextVerbatimTyped(target, jobText)) return null;
  const label = String(target.name || target.of || '').trim();
  const labelToks = normalizeTokens(label);
  const isUnspaced = label.length >= 2 && [...detectWritingScripts(label)].some((s) => UNSPACED_SCRIPTS.has(s));
  if (!labelToks.length && !isUnspaced) return null;
  for (const clause of splitClauses(unquoted(jobText))) {
    if (!containsTokenSequence(clause, label) && !(isUnspaced && clause.includes(label))) continue;
    const nums = extractNumbers(clause);
    if (nums.length === 1) return nums[0];
  }
  return null;
}

export function missingRequestedValues(jobOrText, controlsOrObs = [], explicitConstraints = null, explicitGraph = null) {
  const [{ obs, controls }, graph] = [unwrapObs(controlsOrObs), resolveExecGraph(explicitGraph, jobOrText)];
  const rawStructured = explicitConstraints
    ?? (graph?.latestIntent?.()?.constraints?.length ? graph.latestIntent().constraints : null)
    ?? (typeof jobOrText === 'object' ? (jobOrText?.currentIntent?.constraints ?? jobOrText?.turnIntent?.constraints ?? jobOrText?.constraints) : null);
  const coveredControls = new Set();
  if (Array.isArray(rawStructured) && rawStructured.length) {
    for (const rawC of selectLatestStructuredConstraints(rawStructured)) {
      const compat = rawC?.targetLabel ? rawC : asValueConstraint({ ...rawC, targetLabel: rawC?.field ?? '', kind: typeof rawC?.value === 'number' ? 'number' : typeof rawC?.value === 'boolean' || rawC?.operator === 'selected' ? 'option' : 'text', numberValue: typeof rawC?.value === 'number' ? rawC.value : undefined, textValue: typeof rawC?.value === 'string' ? rawC.value : undefined, selected: typeof rawC?.value === 'boolean' ? rawC.value : undefined });
      let matched = resolveControlsForConstraint(controls, compat);
      for (const liveCtrl of matched) coveredControls.add(liveCtrl);
      if (!matched.length && obs && obs.coverage !== 'full') continue;
      if (graph && (!matched.length || matched.every((m) => isPlaceholderStr(normalizeControlForConstraint(m).value, m)))) {
        const commitEv = graph.decisions().filter((d) => d.operation?.isCommit).map((d) => graph.deriveOperationEvidence(d.operationId)).findLast((ev) => ev.dispatches.length > 0 && ev.receipt?.status === 'ok');
        const pre = commitEv?.sourceObs ? resolveControlsForConstraint(formStateToControls(commitEv.sourceObs), compat) : [];
        if (pre.length && pre.some((p) => !isPlaceholderStr(normalizeControlForConstraint(p).value, p))) matched = pre;
      }
      for (const ctrl of matched) {
        const normCtrl = normalizeControlForConstraint(ctrl);
        const effectiveC = rawC?.targetLabel ? rawC : { ...compat, operator: rawC?.operator ?? compat.operator, value: rawC?.value };
        if (!evalStructuredConstraint(normCtrl, effectiveC).satisfied) {
          if (compat.kind === 'option' || compat.kind === 'boolean' || effectiveC.operator === 'selected' || typeof effectiveC.value === 'boolean') {
            const wantOn = !compat.negated && (typeof rawC?.value === 'boolean' ? rawC.value : compat.selected !== false);
            return { key: `opt:${ctrl.n}:${bare(ctrl.name)}`, value: wantOn ? (ctrl.name ?? '').trim() : `${(ctrl.name ?? '').trim()} (off)`.trim(), target: ctrl };
          }
          const val = String(rawC?.value ?? compat.numberValue ?? compat.textValue ?? compat.maxValue ?? compat.minValue ?? '');
          return { key: `val:${ctrl.n}:${val}`, value: val, actual: String(normCtrl.value ?? ''), target: ctrl };
        }
      }
    }
    return null;
  }
  const jobText = typeof jobOrText === 'string' ? jobOrText : String(jobOrText?.typed || jobOrText?.written || '');
  if (!jobText) return null;
  const isNumericFieldKind = (one) => {
    const kind = String(one?.kind ?? '');
    return kind === 'number field' || kind.includes('slider') || kind.includes('spinbutton') || kind.includes('range');
  };
  for (const target of controls.filter((one) => one.n && !coveredControls.has(one) && isNumericFieldKind(one))) {
    const wanted = extractDirectFieldNumber(jobText, target);
    if (wanted === null) continue;
    const numVal = parseFiniteNumber(wanted);
    const numC = { targetId: target.n, targetLabel: target.name ?? '', kind: 'number', operator: 'eq', numberValue: numVal, maxValue: null, minValue: null, negated: false };
    if (!evalStructuredConstraint(normalizeControlForConstraint(target), numC).satisfied) return { key: `val:${target.n}:${wanted}`, value: String(wanted), target };
  }
  const clauses = splitClauses(unquoted(jobText));
  for (const one of controls) {
    if (!one.n || coveredControls.has(one) || !isOptionControlKind(one.kind)) continue;
    const label = String(one.name ?? '').trim(), isUnspaced = [...detectWritingScripts(label)].some((s) => UNSPACED_SCRIPTS.has(s));
    if (isUnspaced ? label.length < 2 : bare(label).length < 4) continue;
    const mentioned = clauses.some((c) => containsTokenSequence(c, label) || (isUnspaced && c.includes(label)));
    if (!mentioned || isToggleChecked(one) || wasControlToggledInTurn(one, jobOrText, graph)) continue;
    return { key: `opt:${one.n}:${bare(label)}`, value: label, target: one };
  }
  return null;
}

export function hasUnverifiedClauses(jobOrText, pastOrGraph) {
  const graph = resolveExecGraph(pastOrGraph, jobOrText);
  const reqs = typeof jobOrText === 'object' ? (jobOrText?.turnIntent?.requirements ?? []) : [];
  if (!reqs.length) return false;
  const doneCount = graph
    ? graph.decisions().filter((d) => d.verdict === 'authorized' && graph.deriveOperationEvidence(d.operationId).receipt?.status === 'ok').length
    : (Array.isArray(pastOrGraph) ? pastOrGraph.filter(({ held }) => !held).length : 0);
  return reqs.length >= 2 && doneCount === 0;
}

export function deterministicDoneCheck(jobText, controlsOrObs, pastOrGraph, seenKeys = [], skipApply = false) {
  const seen = new Set(seenKeys);
  const graph = resolveExecGraph(pastOrGraph, jobText);
  const [s, a, v] = [openSuggestions(controlsOrObs, pastOrGraph), !skipApply ? unappliedFilter(controlsOrObs, pastOrGraph) : null, missingRequestedValues(jobText, controlsOrObs, null, graph)];
  for (const hit of [s && { kind: 'suggest', ...s }, a && { kind: 'apply', ...a }, v && { kind: 'value', ...v }]) {
    if (!hit || seen.has(hit.key)) continue;
    if (jobText && typeof jobText === 'object') {
      const warned = (jobText.warnedConstraints ??= []);
      if (!warned.includes(hit.key)) warned.push(hit.key);
    }
    return hit;
  }
  return null;
}
