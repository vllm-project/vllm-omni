// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Turn-scoped read-only ExecutionGraph & live-DOM cross-checked mutation ledger (`fixes.stateLedger`, zero RegExp):
// 1. Reads typed ExecutionGraph records directly with 0 prose parsing when present.
// 2. Preserves explicit-ID vs ordinal provenance (`hasExplicitId`, `ctrlKind`, `ctrlName`) so renumbered lists and recycled wizard IDs never cross-contaminate.
// 3. Preserves partial/viewport snapshot semantics (`liveState === 'unknown'`) and redacts sensitive controls.
import { findControlStrictIdFirst } from '../../lib/identity_scope.mjs';
import { createScopedControlKey, isSensitiveControl } from '../../lib/records.mjs';
import { normalizeTokens } from '../../lib/text.mjs';

const [MAX_LEDGER_ENTRIES, FIELD_KINDS, TOGGLE_KINDS, CHOICE_KINDS] = [
  8,
  new Set(['text field', 'search field', 'number field', 'date field', 'time field', 'colour field', 'slider']),
  new Set(['checkbox', 'radio', 'radio button', 'switch']),
  new Set(['dropdown', 'list']),
];
const NOOP_RESULT_KEYS = ['nothing_changed', 'nothing_was_done', 'the_page_says', 'it_is_already', 'it_says', 'the_job_asks', 'there_is_no', 'it_could_not', 'it_did_not', 'a_scroll_area'];
const NON_MUTATING_OPS = new Set(['scroll', 'wait', 'tell', 'done', 'unknown']);

const safeText = (raw, maxLen = 28) => {
  const clean = String(raw ?? '').replaceAll('"', "'").replaceAll('(', '[').replaceAll(')', ']').replaceAll('\n', ' ').trim();
  return clean.length > maxLen ? `${clean.slice(0, maxLen - 1)}…` : clean;
};
const normName = (v) => normalizeTokens(String(v ?? '')).join(' ');

const isExecutionGraph = (g) => Boolean(g && typeof g.decisions === 'function' && typeof g.deriveOperationEvidence === 'function');
const resolveGraph = (src, opts) => (
  isExecutionGraph(src) ? src
    : isExecutionGraph(src?.executionGraph) ? src.executionGraph
      : isExecutionGraph(opts?.graph) ? opts.graph
        : isExecutionGraph(src?.episodicGraph?.__execGraph) ? src.episodicGraph.__execGraph : null
);

export function deriveBoundedOperationEvidence(graph, operationId) {
  const base = graph.deriveOperationEvidence(operationId);
  const disp = base.dispatches.at(-1) ?? base.dispatches[0] ?? null;
  if (!disp || typeof graph.records !== 'function') return base;
  const log = graph.records();
  const startIdx = log.findIndex((r) => r.recordType === 'dispatch' && r.attemptId === disp.attemptId);
  if (startIdx < 0) return base;
  const [envId, surfKey, docGen] = [String(disp.envInstanceId || 'web:default'), String(disp.surfaceKey || 'tab:active'), Number(disp.docGeneration) || 0];
  const preNotices = new Set((base.sourceObs?.notices ?? []).map((n) => `${n.kind}|${n.text}`));
  const causalObservations = [];
  for (let i = startIdx + 1; i < log.length; i += 1) {
    const rec = log[i];
    if (rec.recordType === 'dispatch' && rec.operationId !== operationId && String(rec.envInstanceId || 'web:default') === envId && String(rec.surfaceKey || 'tab:active') === surfKey) break;
    if (rec.recordType === 'observation' && String(rec.envInstanceId || 'web:default') === envId && String(rec.surfaceKey || 'tab:active') === surfKey) {
      if ((Number(rec.docGeneration) || 0) !== docGen) break;
      causalObservations.push(rec);
    }
  }
  const causalNotices = [...base.receipts.flatMap((r) => r.notices ?? []), ...causalObservations.flatMap((o) => o.notices ?? [])]
    .filter((n) => n.kind !== 'background' && n.timing !== 'background' && (!preNotices.has(`${n.kind}|${n.text}`) || n.timing === 'during_act'));
  return Object.freeze({ ...base, causalObservations: Object.freeze(causalObservations), causalNotices: Object.freeze(causalNotices) });
}

function quotedParts(str) {
  const [out, s] = [[], String(str ?? '')];
  for (let i = 0, end = -1; i < s.length; i += 1) {
    if (s[i] === '"' && (end = s.indexOf('"', i + 1)) >= 0) { out.push({ text: s.slice(i + 1, end), start: i, end }); i = end; }
  }
  return out;
}

export function isMutatingTurnStep(step) {
  if (!step || step.held || step.outcome?.changed === false) return false;
  if ((step.outcome?.status && step.outcome.status !== 'ok') || (step.receiptStatus && step.receiptStatus !== 'ok') || (step.driverReceipt?.status && step.driverReceipt.status !== 'ok')) return false;
  const [said, resToks] = [String(step.said ?? '').trim(), normalizeTokens(step.result ?? '')];
  const [v0, rk] = [normalizeTokens(said)[0], resToks.join('_')];
  return Boolean(said && resToks.length && !NON_MUTATING_OPS.has(v0) && resToks[0] !== 'refused' && resToks[0] !== 'not' && !NOOP_RESULT_KEYS.some((p) => rk.startsWith(p)));
}

function formatControlLabel({ kind = '', name = '', of = '', row = '', col = '', place = '' }) {
  if (kind === 'cell') {
    const scope = row || col ? [row, col].filter(Boolean).join('/') : safeText(name || of, 22);
    return `cell [${safeText(scope, 20)}]`;
  }
  const scope = [of, row && (col ? `${row}/${col}` : row), !row && col, place].filter(Boolean).join(' ');
  return name ? (scope ? `${safeText(name, 16)} [${safeText(scope, 16)}]` : safeText(name, 22)) : safeText(scope || kind || 'control', 24);
}

function parseControlSpec(specRaw) {
  const raw = String(specRaw ?? '').trim(), parenAt = raw.endsWith('")') ? raw.lastIndexOf(' ("') : -1;
  const spec = parenAt > 0 ? raw.slice(0, parenAt).trim() : raw, low = spec.toLowerCase();
  if (normalizeTokens(low).slice(0, 3).join('_') === 'the_cell_in') {
    const body = spec.slice(12).trim(), cqs = quotedParts(body), lowBody = body.toLowerCase();
    const [row, col] = [lowBody.startsWith('row "') ? (cqs[0]?.text ?? '') : '', lowBody.includes(', column "') ? (cqs[1]?.text ?? cqs[0]?.text ?? '') : ''];
    return { kind: 'cell', name: '', of: '', row, col, place: '', label: formatControlLabel({ kind: 'cell', row, col, name: body }) };
  }
  const rowIdx = low.indexOf(' in row "');
  const [head, rowTail] = rowIdx >= 0 ? [spec.slice(0, rowIdx).trim(), spec.slice(rowIdx + 1).trim()] : [spec, ''];
  const [rqs, hqs] = [rowTail ? quotedParts(rowTail) : [], quotedParts(head)];
  const [row, col] = [rqs[0]?.text?.trim() ?? '', rowTail.toLowerCase().includes(', column "') ? (rqs[1]?.text?.trim() ?? '') : ''];
  const rawKind = (hqs.length ? head.slice(0, hqs[0].start) : head.split(',')[0]).trim().toLowerCase();
  const hasMultiLineSuffix = normalizeTokens(rawKind).slice(-3).join('_') === 'with_several_lines';
  const [kind, name] = [hasMultiLineSuffix ? rawKind.slice(0, -19).trim() : rawKind, hqs[0]?.text?.trim() ?? ''];
  const afterFirst = hqs.length ? head.slice(hqs[0].end + 1).trim() : head.slice(rawKind.length).trim();
  const hasFor = normalizeTokens(afterFirst)[0] === 'for' && Boolean(hqs[1]);
  const [of, afterQuotes] = [hasFor ? hqs[1].text.trim() : '', hasFor ? head.slice(hqs[1].end + 1).trim() : afterFirst];
  const place = afterQuotes.startsWith(',') ? afterQuotes.slice(1).trim() : '';
  return { kind, name, of, row, col, place, label: formatControlLabel({ kind, name, of, row, col, place }) || safeText(spec, 24) };
}

function readLiveControlState(ctrl) {
  if (!ctrl) return null;
  if (ctrl.redacted || isSensitiveControl(ctrl)) return 'redacted';
  const [kind, now, val] = [String(ctrl.kind ?? '').toLowerCase(), String(ctrl.now ?? '').trim(), String(ctrl.value ?? '').trim()];
  const nowToks = normalizeTokens(now);
  if (TOGGLE_KINDS.has(kind)) return ctrl.checked === true || ctrl.marked === true || val === 'on' || nowToks.some((t, i) => (t === 'on' || t === 'marked') && nowToks[i - 1] !== 'not') ? 'on' : 'off';
  if (CHOICE_KINDS.has(kind)) {
    const src = val || now, semi = src.indexOf(';'), head = (semi >= 0 ? src.slice(0, semi) : src).trim();
    const col = head.indexOf(':');
    const chosen = col > 0 && head.slice(0, col).trim() === 'chosen' ? head.slice(col + 1).trim() : head;
    return chosen && chosen !== 'nothing' ? `"${safeText(chosen, 24)}"` : 'empty';
  }
  if (!FIELD_KINDS.has(kind)) return null;
  if (val) return `"${safeText(val, 24)}"`;
  if (!now || nowToks[0] === 'empty') return 'empty';
  const parts = now.split(';').map((p) => p.trim()).filter((p) => p && p !== 'has the cursor' && normalizeTokens(p)[0] !== 'empty');
  return parts.length ? `"${safeText(parts[0], 24)}"` : 'empty';
}

function matchEntryInLiveControls(entry, controls = []) {
  const raw = findControlStrictIdFirst(controls, entry.localControlId, null, {
    allowOrdinal: !entry.hasExplicitId,
    hasExplicitId: entry.hasExplicitId,
  });
  if (!raw) return null;
  const liveKind = String(raw.kind ?? '').toLowerCase();
  if (entry.ctrlKind && liveKind && liveKind !== entry.ctrlKind) return null;
  const liveName = normName(raw.name);
  if (entry.ctrlName && liveName && liveName !== entry.ctrlName) return null;
  const liveOf = normName(raw.of);
  if (entry.ctrlOf && liveOf && liveOf !== entry.ctrlOf) return null;
  return raw;
}

export function deriveGraphStateLedger(graph, latestObs = null, { intentId = '', turnId = '' } = {}) {
  if (!isExecutionGraph(graph)) return Object.freeze({ entries: Object.freeze([]), mutatingCount: 0, text: '' });
  const rawObs = latestObs?.recordType === 'observation' ? latestObs : null;
  const graphObs = graph.latestObservation?.() ?? null;
  const obs = rawObs ?? (Array.isArray(latestObs)
    ? (graphObs ? { ...graphObs, controls: latestObs, coverage: 'full' } : { envInstanceId: 'web:default', surfaceKey: 'tab:active', docGeneration: 0, controls: latestObs, coverage: 'full' })
    : graphObs);
  const turnIntentIds = turnId
    ? new Set((graph.intents?.() ?? []).filter((i) => i.turnId === turnId).map((i) => i.intentId))
    : null;
  const [ledger, put] = [new Map(), (k, v) => { ledger.delete(k); ledger.set(k, v); }];
  let mutatingCount = 0;

  for (const dec of graph.decisions()) {
    if (dec.verdict !== 'authorized') continue;
    if (intentId && dec.intentId && dec.intentId !== intentId) continue;
    if (turnIntentIds && turnIntentIds.size > 0 && dec.intentId && !turnIntentIds.has(dec.intentId)) continue;
    const op = dec.operation ?? {};
    const actionKind = String(op.actionKind || op.step?.do || 'unknown');
    if (NON_MUTATING_OPS.has(actionKind)) continue;
    const ev = deriveBoundedOperationEvidence(graph, dec.operationId);
    if (!ev.dispatches.length || ev.receipt?.status !== 'ok' || ev.receipt?.stateDelta?.changed === false) continue;
    mutatingCount += 1;

    const [step, tSpec, disp] = [op.step ?? {}, op.targetSpec ?? null, ev.dispatches.at(-1) ?? ev.dispatches[0] ?? null];
    const [envInstanceId, surfaceKey, docGeneration] = [
      String(disp?.envInstanceId ?? ev.sourceObs?.envInstanceId ?? 'web:default'),
      String(disp?.surfaceKey ?? ev.sourceObs?.surfaceKey ?? 'tab:active'),
      Number(disp?.docGeneration ?? ev.sourceObs?.docGeneration ?? 0) || 0,
    ];
    const localControlId = String(tSpec?.localControlId ?? step.on ?? '');
    const srcCtrl = findControlStrictIdFirst(ev.sourceObs?.controls, localControlId, step.on, { allowOrdinal: true });
    const hasExplicitId = Boolean(srcCtrl && srcCtrl.id !== undefined && srcCtrl.id !== null && String(srcCtrl.id) === localControlId);
    const ctrlKind = String(srcCtrl?.kind ?? (actionKind === 'type' ? 'text field' : actionKind === 'key' ? 'key' : 'button')).toLowerCase();
    const ctrlName = normName(srcCtrl?.name);
    const ctrlOf = normName(srcCtrl?.of);
    const postRaw = findControlStrictIdFirst(ev.causalObservations.at(-1)?.controls, localControlId, hasExplicitId ? null : step.on, {
      allowOrdinal: !hasExplicitId,
      hasExplicitId,
    });
    const postCtrl = postRaw && (!ctrlKind || String(postRaw.kind ?? '').toLowerCase() === ctrlKind) && (!ctrlName || !normName(postRaw.name) || normName(postRaw.name) === ctrlName) ? postRaw : null;
    const labelCtrl = srcCtrl ?? postCtrl;
    const stateCtrl = postCtrl ?? srcCtrl;
    const redacted = Boolean(labelCtrl?.redacted || stateCtrl?.redacted || isSensitiveControl(labelCtrl) || isSensitiveControl(stateCtrl));
    const kind = String(labelCtrl?.kind ?? ctrlKind).toLowerCase();
    const targetKey = createScopedControlKey({
      envInstanceId, surfaceKey, docGeneration, localControlId: `${localControlId || `${actionKind}:${step.key ?? ''}`}${ctrlName ? `#${ctrlName}` : ''}`,
    });
    const label = actionKind === 'key'
      ? `key ${safeText(step.key ?? 'Enter', 16)}`
      : formatControlLabel({ kind, name: labelCtrl?.name ?? '', of: labelCtrl?.of ?? '', row: labelCtrl?.cell?.row ?? '', col: labelCtrl?.cell?.column ?? '', place: labelCtrl?.place ?? '' });
    const canLive = FIELD_KINDS.has(kind) || TOGGLE_KINDS.has(kind) || CHOICE_KINDS.has(kind);
    const scopeMeta = { envInstanceId, surfaceKey, docGeneration, hasExplicitId, ctrlKind: kind, ctrlName, ctrlOf };

    if (actionKind === 'type' || actionKind === 'dictate') {
      const val = redacted ? 'redacted' : (readLiveControlState(postCtrl) ?? `"${safeText(step.text ?? '', 24)}"`);
      put(`set:${targetKey}`, { ...scopeMeta, key: `set:${targetKey}`, targetKey, localControlId, label, kind, actionKind, value: val, checkLive: kind !== 'cell', count: 1, redacted });
    } else if (actionKind === 'drag') {
      const val = safeText(step.to ?? step.value ?? 'moved', 18);
      put(`set:${targetKey}`, { ...scopeMeta, key: `set:${targetKey}`, targetKey, localControlId, label, kind, actionKind, value: val, checkLive: FIELD_KINDS.has(kind), count: 1, redacted });
    } else if (actionKind === 'click' && (TOGGLE_KINDS.has(kind) || CHOICE_KINDS.has(kind) || kind === 'cell')) {
      const val = redacted ? 'redacted' : (readLiveControlState(postCtrl) ?? 'clicked');
      put(`set:${targetKey}`, { ...scopeMeta, key: `set:${targetKey}`, targetKey, localControlId, label, kind, actionKind, value: val, checkLive: canLive, count: 1, redacted });
    } else {
      const key = `${actionKind}:${targetKey}`;
      const count = (ledger.get(key)?.count ?? 0) + 1;
      const baseWord = actionKind === 'key' ? 'pressed' : 'clicked';
      const val = count > 1 ? (actionKind === 'key' ? `x${count}` : `clicked x${count}`) : baseWord;
      put(key, { ...scopeMeta, key, targetKey, localControlId, label, kind, actionKind, value: val, checkLive: false, count, redacted });
    }
  }

  const entries = [...ledger.values()].slice(-MAX_LEDGER_ENTRIES).map((entry) => {
    let [liveState, displayValue] = [entry.value, entry.value];
    const sameScope = Boolean(
      obs &&
      String(obs.envInstanceId || 'web:default') === entry.envInstanceId &&
      String(obs.surfaceKey || 'tab:active') === entry.surfaceKey &&
      (Number(obs.docGeneration ?? 0) || 0) === entry.docGeneration,
    );
    if (obs && !sameScope) {
      liveState = 'unknown';
    } else if (obs && sameScope) {
      const liveCtrl = matchEntryInLiveControls(entry, obs.controls);
      if (!liveCtrl) {
        liveState = obs.coverage && obs.coverage !== 'full' ? 'unknown' : 'absent';
      } else if (liveCtrl.redacted || isSensitiveControl(liveCtrl)) {
        [liveState, displayValue] = ['redacted', 'redacted'];
      } else if (entry.checkLive) {
        const checked = readLiveControlState(liveCtrl);
        if (checked !== null) [liveState, displayValue] = [checked, checked];
      }
    }
    return Object.freeze({ ...entry, liveState, displayValue });
  });
  const text = mutatingCount >= 2 && entries.length ? `Turn ledger: ${entries.map((e) => `${e.label}=${e.displayValue}`).join(' | ')}` : '';
  return Object.freeze({ entries: Object.freeze(entries), mutatingCount, text });
}

function crossCheckLiveValue(entry, controls, coverage = 'full') {
  if (!entry.checkLive || (!entry.name && !entry.row && !entry.col) || !Array.isArray(controls) || !controls.length) return entry.value;
  const [lowName, lowOf, lowRow, lowCol, lowPlace] = [entry.name, entry.of, entry.row, entry.col, entry.place].map((v) => String(v ?? '').toLowerCase());
  const matches = controls.filter((c) => c?.n && !c.out && String(c.name ?? '').trim().toLowerCase() === lowName && (!lowOf || String(c.of ?? '').trim().toLowerCase() === lowOf) && (!lowRow || String(c.cell?.row ?? '').trim().toLowerCase() === lowRow) && (!lowCol || String(c.cell?.column ?? '').trim().toLowerCase() === lowCol) && (!lowPlace || String(c.place ?? '').trim().toLowerCase() === lowPlace));
  if (!matches.length && coverage !== 'full') return entry.value;
  return matches.length === 1 ? (readLiveControlState(matches[0]) ?? entry.value) : entry.value;
}

function extractResultTransition(resRaw) {
  const [res, low] = [String(resRaw ?? ''), String(resRaw ?? '').toLowerCase()];
  for (let at = low.indexOf(':'); at >= 0; at = low.indexOf(':', at + 1)) {
    if (normalizeTokens(low.slice(0, at)).slice(-3).join('_') === 'has_now_chosen') {
      const tail = res.slice(at + 1), semi = tail.indexOf(';');
      return { kind: 'set', value: `"${safeText(semi >= 0 ? tail.slice(0, semi) : tail, 24)}"` };
    }
  }
  const saysIdx = low.indexOf('now says "');
  if (saysIdx >= 0) { const rest = res.slice(saysIdx + 10), qEnd = rest.indexOf('"'); if (qEnd >= 0) return { kind: 'set', value: `"${safeText(rest.slice(0, qEnd), 24)}"` }; }
  const rk = normalizeTokens(low).join('_');
  if (rk.includes('is_no_longer_marked') || rk.includes('is_off_now')) return { kind: 'set', value: 'off' };
  if (rk.includes('is_marked_now') || rk.includes('is_on_now')) return { kind: 'set', value: 'on' };
  return rk.includes('is_open_now') ? { kind: 'set', value: 'open' } : rk.includes('is_closed_now') ? { kind: 'set', value: 'closed' } : null;
}

const hasLongDigitRun = (s) => {
  let run = 0;
  for (const ch of String(s ?? '')) { run = ch >= '0' && ch <= '9' ? run + 1 : 0; if (run >= 8) return true; }
  return false;
};

function cleanGameplayHud(items = []) {
  const out = [];
  for (const raw of Array.isArray(items) ? items : []) {
    const txt = safeText(raw, 36);
    if (!txt || txt.includes('@') || hasLongDigitRun(txt) || isSensitiveControl({ name: txt })) continue;
    if (!out.includes(txt)) out.push(txt);
    if (out.length >= 3) break;
  }
  return out;
}

function summarizeGameMoveLabel(saidRaw = '') {
  const said = String(saidRaw ?? '').trim(), v0 = normalizeTokens(said)[0];
  if (v0 === 'press') return `key ${safeText(said.slice(6), 16)}`;
  if (v0 === 'click') return `click ${safeText(parseControlSpec(said.slice(6)).label, 16)}`;
  return v0 === 'drag' ? 'drag' : safeText(said || 'move', 18);
}

export function formatGameplayLedgerSummary(job, controlsOrObs = []) {
  const gp = job?.gameplay;
  if (!gp || typeof gp.isActive !== 'function') return '';
  const obs = controlsOrObs?.recordType === 'observation' ? controlsOrObs : null;
  const argCtrls = obs ? (obs.controls ?? []) : (Array.isArray(controlsOrObs) ? controlsOrObs : []);
  const controls = argCtrls.length ? argCtrls : (job?.controls ?? job?.executionGraph?.latestObservation?.()?.controls ?? []);
  const sample = controlsOrObs?.sample ?? job?.gameSample ?? (job?.gameState?.active === true ? { active: true } : null);
  if (!gp.isActive(controls, sample)) return '';

  const since = Math.max(0, Number(job?.turnSince ?? job?.since ?? 0) || 0);
  const rawPast = Array.isArray(job?.past) ? job.past : (Array.isArray(job) ? job : []);
  const turnMoves = rawPast.slice(since).filter(isMutatingTurnStep);
  const counts = new Map();
  let movesTaken = turnMoves.length;
  for (const step of turnMoves) {
    const label = summarizeGameMoveLabel(step.said);
    counts.set(label, (counts.get(label) ?? 0) + 1);
  }
  if (movesTaken === 0) {
    const graph = resolveGraph(job);
    if (graph) {
      for (const dec of graph.decisions()) {
        const actionKind = String(dec.operation?.actionKind || dec.operation?.step?.do || 'unknown');
        if (dec.verdict !== 'authorized' || NON_MUTATING_OPS.has(actionKind)) continue;
        const ev = deriveBoundedOperationEvidence(graph, dec.operationId);
        if (!ev.dispatches.length || ev.receipt?.status !== 'ok' || ev.receipt?.stateDelta?.changed === false) continue;
        movesTaken += 1;
        const step = dec.operation?.step ?? {};
        const label = actionKind === 'key' ? `key ${safeText(step.key ?? 'Enter', 16)}` : safeText(actionKind, 14);
        counts.set(label, (counts.get(label) ?? 0) + 1);
      }
    }
  }

  const gs = job?.gameState ?? gp?.gameState ?? null;
  const hud = cleanGameplayHud(gs?.hud ?? sample?.gameHud ?? controls.find((c) => c?.n === 0)?.gameHud ?? []);
  const blocked = (Array.isArray(gs?.blockedOnCurrentState) ? gs.blockedOnCurrentState : []).map((b) => safeText(b, 24)).filter(Boolean).slice(0, 4);
  if (movesTaken < 1 && !hud.length && !blocked.length) return '';

  const topMoves = [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, 4).map(([label, n]) => (n > 1 ? `${label} x${n}` : label));
  const parts = [`gameplay moves=${movesTaken}${topMoves.length ? ` [${topMoves.join(', ')}]` : ''}`];
  if (hud.length) parts.push(`hud=${hud.join(', ')}`);
  if (blocked.length) parts.push(`blocked=${blocked.join(',')}`);
  return `Turn ledger: ${parts.join(' | ')}`;
}

export function buildTurnStateLedger(pastOrGraph = [], controlsOrObs = [], explicitSince = undefined, opts = {}) {
  const gameJob = pastOrGraph?.gameplay ? pastOrGraph : (opts?.job?.gameplay ? opts.job : null);
  if (gameJob) {
    const sinceIdx = Math.max(0, Number(explicitSince ?? gameJob.turnSince ?? gameJob.since ?? 0) || 0);
    const srcPast = Array.isArray(gameJob.past) ? gameJob.past : (Array.isArray(gameJob) ? gameJob : []);
    if (srcPast.slice(sinceIdx).filter(isMutatingTurnStep).length >= 2) {
      const scopedJob = explicitSince !== undefined ? Object.assign(Object.create(gameJob), { turnSince: sinceIdx }) : gameJob;
      const summary = formatGameplayLedgerSummary(scopedJob, controlsOrObs);
      if (summary) return summary;
    }
  }
  const graph = resolveGraph(pastOrGraph, opts);
  if (graph) {
    const sinceNum = Number(explicitSince ?? pastOrGraph?.turnSince ?? 0) || 0;
    const turnId = opts?.turnId || (!opts?.intentId && sinceNum > 0 ? (graph.latestIntent?.()?.turnId ?? '') : '');
    return deriveGraphStateLedger(graph, controlsOrObs, { ...opts, ...(turnId && { turnId }) }).text;
  }
  const obs = controlsOrObs?.recordType === 'observation' ? controlsOrObs : null;
  const [controls, coverage] = [obs ? obs.controls : controlsOrObs, obs?.coverage ?? opts?.coverage ?? 'full'];
  const since = Math.max(0, Number(explicitSince ?? pastOrGraph?.turnSince ?? 0) || 0);
  const turnSteps = Array.isArray(pastOrGraph) ? pastOrGraph.slice(since).filter(isMutatingTurnStep) : [];
  if (turnSteps.length < 2) return '';
  const [ledger, put] = [new Map(), (key, entry) => { ledger.delete(key); ledger.set(key, entry); }];
  for (const step of turnSteps) {
    const [said, trans] = [String(step.said ?? '').trim(), extractResultTransition(step.result)];
    const [lowSaid, v0] = [said.toLowerCase(), normalizeTokens(said)[0]];
    if (lowSaid.startsWith('type "')) {
      const qs = quotedParts(said), intoIdx = lowSaid.indexOf('" into ', qs[0]?.start ?? 0);
      const spec = intoIdx >= 0 ? parseControlSpec(said.slice(intoIdx + 7)) : { kind: 'text field', name: 'field', of: '', row: '', col: '', place: '', label: 'field' };
      put(`set:${spec.label.toLowerCase()}`, { ...spec, value: trans?.kind === 'set' ? trans.value : `"${safeText(qs[0]?.text ?? '', 24)}"`, checkLive: spec.kind !== 'cell' });
    } else if (v0 === 'drag') {
      const words = said.slice(5).split(' '), toWordIdx = words.findLastIndex((w) => w === 'to');
      const specStr = toWordIdx > 0 ? words.slice(0, toWordIdx).join(' ') : said.slice(5);
      const destStr = toWordIdx > 0 ? words.slice(toWordIdx + 1).join(' ') : '';
      const spec = parseControlSpec(specStr);
      put(`set:${spec.label.toLowerCase()}`, { ...spec, value: destStr ? safeText(destStr, 18) : 'moved', checkLive: FIELD_KINDS.has(spec.kind) });
    } else if (v0 === 'click') {
      const spec = parseControlSpec(said.slice(6)), canLive = TOGGLE_KINDS.has(spec.kind) || CHOICE_KINDS.has(spec.kind);
      if (trans?.kind === 'set' || canLive || spec.kind === 'cell') put(`set:${spec.label.toLowerCase()}`, { ...spec, value: trans?.value ?? 'clicked', checkLive: canLive });
      else { const key = `act:${spec.label.toLowerCase()}`, count = (ledger.get(key)?.count ?? 0) + 1; put(key, { ...spec, name: '', count, value: count > 1 ? `clicked x${count}` : 'clicked', checkLive: false }); }
    } else if (v0 === 'press') {
      const keyName = safeText(said.slice(6), 16), key = `key:${keyName.toLowerCase()}`, count = (ledger.get(key)?.count ?? 0) + 1;
      put(key, { label: `key ${keyName}`, name: '', of: '', row: '', col: '', place: '', count, value: count > 1 ? `x${count}` : 'pressed', checkLive: false });
    }
  }
  const items = [...ledger.values()].slice(-MAX_LEDGER_ENTRIES).map((entry) => `${entry.label}=${crossCheckLiveValue(entry, controls, coverage)}`);
  return items.length ? `Turn ledger: ${items.join(' | ')}` : '';
}

export function applyTurnStateLedger(toldSteps, pastOrGraph, controlsOrObs = []) {
  const note = Array.isArray(toldSteps) && toldSteps.length ? buildTurnStateLedger(pastOrGraph, controlsOrObs) : '';
  const last = note ? toldSteps.at(-1) : null;
  if (last && !normalizeTokens(last.result ?? '').join('_').includes('turn_ledger')) toldSteps[toldSteps.length - 1] = { ...last, result: last.result ? `${last.result}; ${note}` : note };
  return toldSteps;
}
