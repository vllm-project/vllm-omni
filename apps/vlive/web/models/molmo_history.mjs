// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// ExecutionGraph-backed multi-turn action history, KV-prefix turn freezer, and adapter-space
// peer coordinate conversion (`convertPeerPointToAdapterSpace`) for MolmoWeb2 & role codecs (zero RegExp).
import { cleanSpokenJobLine, normalizePointToView, VIEW_BOX } from './ir.mjs';

export const NEXT_TURN = 'Here is the next screenshot. Think about what to do next.';
export const SELECT_ALL_CHORDS = new Set(['control+a', 'ctrl+a', 'controlormeta+a', 'meta+a', 'cmd+a', 'command+a']);
const CLAUSE_STOP = '，。；：！？、,.;:!?\n';

const createSessionStore = () => ({
  selectNotes: new Map(), histMem: new Map(), turnMem: new Map(), lastPt: new Map(),
  activeSession: null, lastHist: null,
});
const GRAPH_STORES = new WeakMap();
const DEFAULT_STORE = createSessionStore();

function graphOf(ir = null, ctx = null) {
  if (ir && typeof ir.decisions === 'function') return ir;
  return ir?.executionGraph ?? ir?.past?.executionGraph ?? ctx?.executionGraph ?? null;
}

function storeFor(ir = null, ctx = null) {
  const g = graphOf(ir, ctx);
  if (!g || typeof g !== 'object') return DEFAULT_STORE;
  let s = GRAPH_STORES.get(g);
  if (!s) { s = createSessionStore(); GRAPH_STORES.set(g, s); }
  return s;
}

const sanitizePromptVal = (v, max = 140) =>
  String(v ?? '')
    .replaceAll('"', "'")
    .replaceAll('“', "'")
    .replaceAll('”', "'")
    .replaceAll('\r', ' ')
    .replaceAll('\n', ' ')
    .trim()
    .slice(0, max);

const isAsciiAlnum = (c) => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
const isWordCh = (c = '') => isAsciiAlnum(c.toLowerCase()) || c === '$' || c === '-' || c === '_';
const firstQuoted = (s) => { const a = s.indexOf('"'), b = a !== -1 ? s.indexOf('"', a + 1) : -1; return a !== -1 && b > a ? s.slice(a + 1, b) : ''; };

function secondQuotedAfterFor(s = '') {
  const marker = ' for "', idx = s.toLowerCase().indexOf(marker);
  if (idx === -1) return '';
  const start = idx + marker.length, end = s.indexOf('"', start);
  return end > start ? s.slice(start, end) : '';
}

export function recordMolmoSelectNote(key, note, ir = null, ctx = null) {
  const { selectNotes } = storeFor(ir, ctx);
  if (selectNotes.size > 128) selectNotes.clear();
  selectNotes.set(key, note);
}
export const getMolmoSelectNote = (key, ir = null, ctx = null) => storeFor(ir, ctx).selectNotes.get(key) ?? null;

export function recordMolmoLastPoint(jobText, pt, ir = null, ctx = null) {
  if (!jobText || !pt) return;
  const { lastPt } = storeFor(ir, ctx);
  if (lastPt.size >= 16 && !lastPt.has(jobText)) lastPt.delete(lastPt.keys().next().value);
  lastPt.set(jobText, pt);
}

export function getDropdownInfo(control) {
  const now = String(control?.now ?? control?.value ?? '');
  let [chosen, parsedOpts] = ['', []];
  for (const seg of now.split(';')) {
    const sep = seg.indexOf(':');
    if (sep <= 0) continue;
    const [k, v] = [seg.slice(0, sep).trim().toLowerCase(), seg.slice(sep + 1).trim()];
    if (k === 'chosen') chosen = v === 'nothing' ? '' : v;
    else if (k === 'options' && v) {
      const items = v.split(',').map((o) => o.trim()).filter(Boolean);
      if (items.length) {
        const lastToks = items.at(-1).split(' ');
        if (lastToks.length >= 3 && lastToks.at(-1) === 'more' && lastToks.at(-3) === 'and' && Number.isInteger(Number(lastToks.at(-2)))) {
          const head = lastToks.slice(0, -3).join(' ').trim();
          items[items.length - 1] = head;
        }
      }
      parsedOpts = items.filter(Boolean);
    }
  }
  if (Array.isArray(control?.options) && control.options.length) {
    return { options: control.options.map((o) => String(o).trim()).filter(Boolean), chosen };
  }
  return { options: parsedOpts, chosen };
}

export function convertPeerPointToAdapterSpace(peer, targetSpace = 'norm1000', obs = {}) {
  const rawPt = Array.isArray(peer?.point) ? peer.point : (Array.isArray(peer) ? peer : null);
  if (!rawPt || rawPt.length < 2) return null;
  const view = obs?.view ?? VIEW_BOX;
  const vp = normalizePointToView(rawPt, peer?.coordSpace || 'view', view);
  if (!vp) return null;
  const [vx, vy] = vp;
  if (targetSpace === 'norm1000') return [Math.round((vx / view.width) * 1000), Math.round((vy / view.height) * 1000)];
  if (targetSpace === 'norm100') return [Math.round((vx / view.width) * 100), Math.round((vy / view.height) * 100)];
  if (targetSpace === 'norm1') return [Number((vx / view.width).toFixed(4)), Number((vy / view.height).toFixed(4))];
  return [Math.round(vx), Math.round(vy)];
}

export function formatPeerPlan(p, targetSpace = 'norm1000', obs = {}) {
  const mapped = convertPeerPointToAdapterSpace(p, targetSpace, obs);
  const txt = p.text ? sanitizePromptVal(p.text) : '';
  if (mapped) return `${p.op}([${mapped[0]}, ${mapped[1]}], ${targetSpace}${txt ? `, "${txt}"` : ''})`;
  return `${p.op}(${sanitizePromptVal(p.targetLabel || p.targetId || '')}${txt ? `, "${txt}"` : ''})`;
}

function diffSpan(prev, next) {
  const [a, b] = [[...String(prev ?? '')], [...String(next ?? '')]];
  let [p, ea, eb] = [0, a.length, b.length];
  while (p < ea && p < eb && a[p] === b[p]) p += 1;
  while (ea > p && eb > p && a[ea - 1] === b[eb - 1]) { ea -= 1; eb -= 1; }
  while (p > 0 && isWordCh(a[p - 1]) && (isWordCh(a[p]) || isWordCh(b[p]))) p -= 1;
  while (ea < a.length && isWordCh(a[ea]) && ((ea > p && isWordCh(a[ea - 1])) || (eb > p && isWordCh(b[eb - 1])))) { ea += 1; eb += 1; }
  if (ea === p || eb === p || Math.max(ea - p, eb - p) < 4) {
    for (let k = 0; k < 3 && p > 0 && !CLAUSE_STOP.includes(a[p - 1]); k += 1) p -= 1;
    for (let k = 0; k < 3 && ea < a.length && !CLAUSE_STOP.includes(a[ea]); k += 1) { ea += 1; eb += 1; }
    while (p > 0 && isWordCh(a[p - 1]) && isWordCh(a[p])) p -= 1;
    while (ea < a.length && isWordCh(a[ea - 1]) && isWordCh(a[ea])) { ea += 1; eb += 1; }
  }
  return [a.slice(p, ea).join('').trim().slice(0, 48), b.slice(p, eb).join('').trim().slice(0, 48)];
}

function formatOrderChange(prev, next) {
  const [p0, n0] = [sanitizePromptVal(cleanSpokenJobLine(prev), 240), sanitizePromptVal(cleanSpokenJobLine(next), 240)];
  const [was, now] = diffSpan(p0, n0);
  return was && now && was !== now ? `USER CORRECTION — DO NOT FOLLOW "${was}", CHANGE "${was}" -> "${now}" BEFORE FINISHING: ${n0}` : `Updated user request: ${n0}`;
}

function sharesOrderContext(prev, next, isModifiedTurn) {
  if (isModifiedTurn) return true;
  const [a, b] = [[...String(prev ?? '')], [...String(next ?? '')]];
  let [p, s] = [0, 0];
  while (p < a.length && p < b.length && a[p] === b[p]) p += 1;
  while (s < a.length - p && s < b.length - p && a[a.length - 1 - s] === b[b.length - 1 - s]) s += 1;
  return p + s >= 4;
}

function stitchHistory(store, key, out, isCut) {
  if (!key) return out;
  const prev = isCut ? (store.histMem.get(key) ?? store.lastHist) : null;
  let merged = out;
  if (prev?.length && out.length) {
    for (let s = Math.max(0, prev.length - out.length - 2); s < prev.length; s += 1) {
      const check = Math.min(3, out.length, prev.length - s);
      let ok = check > 0;
      for (let t = 0; ok && t < check; t += 1) ok = prev[s + t].said === out[t].said && prev[s + t].result === out[t].result;
      if (ok) { merged = [...prev.slice(0, s), ...out]; break; }
    }
  }
  if (store.histMem.size >= 16 && !store.histMem.has(key)) store.histMem.delete(store.histMem.keys().next().value);
  store.histMem.set(key, merged);
  store.lastHist = merged;
  return merged;
}

function extractGraphHistory(graph, fallbackPast = [], controls = [], view = VIEW_BOX) {
  if (!graph || typeof graph.decisions !== 'function') return null;
  const evidenceFor = (d) => graph.deriveDecisionEvidence?.(d.decisionId) ?? graph.deriveOperationEvidence?.(d.operationId) ?? null;
  const allDecs = graph.decisions().filter((d) => (d.verdict === 'authorized' && evidenceFor(d)?.dispatches?.length > 0) || d.verdict !== 'authorized');
  if (!allDecs.length) return null;
  const pastRows = Array.isArray(fallbackPast) ? fallbackPast : [];
  const mapped = allDecs.map((d, idx) => {
    const ev = evidenceFor(d), wasHeld = d.verdict !== 'authorized';
    const [opStep, ts, rcpt, srcCtrls, pastRow] = [d.operation?.step ?? {}, d.operation?.targetSpec ?? null, ev?.receipt ?? null, ev?.sourceObs?.controls ?? controls, pastRows[idx] ?? null];
    const localId = ts?.localControlId ?? '';
    const ref = opStep.on ?? opStep.targetId;
    const ctrl = (localId && srcCtrls.find((c) => String(c.id ?? c.tag ?? c.n) === localId)) ||
      (ref != null && srcCtrls.find((c) => c.n === ref || c.tag === ref || c.id === ref)) || null;
    const pt = Array.isArray(ts?.box) && ts.box.length >= 2 ? [ts.box[0], ts.box[1]]
      : (ts?.kind === 'point' || ts?.kind === 'region') ? normalizePointToView([ts.x + (ts.w ?? 0) / 2, ts.y + (ts.h ?? 0) / 2], ts.coordSpace || 'view', view)
        : Array.isArray(opStep.resolvedPoint) ? opStep.resolvedPoint
          : Array.isArray(opStep.point) ? normalizePointToView(opStep.point, opStep.coordSpace || 'view', view)
            : Number.isFinite(opStep.x) && Number.isFinite(opStep.y) ? [opStep.x, opStep.y]
              : ctrl ? [ctrl.x, ctrl.y] : null;
    const outcome = rcpt ? { status: rcpt.status, code: rcpt.code, changed: rcpt.stateDelta?.changed ?? (rcpt.status === 'ok'), ...(pastRow?.outcome?.options && { options: pastRow.outcome.options }) } : wasHeld ? { status: d.verdict, code: d.reason || 'HELD', changed: false } : (pastRow?.outcome ?? null);
    return {
      operationId: d.operationId, do: d.operation?.actionKind || opStep.do || '', on: ctrl?.n ?? ref ?? null,
      point: pt ? [Math.round(pt[0]), Math.round(pt[1])] : null, coordSpace: 'view', targetControl: ctrl,
      text: opStep.text ?? '', key: opStep.key ?? '', dy: opStep.dy ?? 0, held: wasHeld || Boolean(pastRow?.held),
      said: pastRow?.said || d.operation?.said || '', result: pastRow?.result ?? (wasHeld ? d.reason : (rcpt?.error || '')), outcome,
    };
  });
  return pastRows.length > allDecs.length ? [...mapped, ...pastRows.slice(allDecs.length)] : mapped;
}

export function extractHistory(ir = {}, ctx = {}) {
  const graph = graphOf(ir, ctx);
  const store = storeFor(ir, ctx);
  const fromGraph = extractGraphHistory(graph, ir.past, ir.controls ?? [], ir.view ?? VIEW_BOX);
  if (fromGraph) return fromGraph;
  if (Array.isArray(ir.past) && ir.past.length) return [...ir.past];
  const lines = String(ctx?.formattedMoment ?? '').split('\n');
  let [inSteps, isCut, rawBlock] = [false, false, []];
  for (const rawLine of lines) {
    const trimmed = rawLine.trim();
    const col = trimmed.indexOf(':');
    if (col > 0 && !trimmed.startsWith('-') && !trimmed.startsWith('->')) {
      const hToks = trimmed.slice(0, col).toLowerCase().split(' ').filter(Boolean);
      if (hToks[0] === 'steps' && hToks[1] === 'so' && hToks[2] === 'far') {
        inSteps = true;
        isCut = hToks.some((w) => w === 'last');
        const rest = trimmed.slice(col + 1).trim();
        if (rest) rawBlock.push(rest);
        continue;
      }
      if (inSteps && trimmed.endsWith(':')) break;
    }
    if (inSteps) {
      if (!trimmed && rawBlock.length) break;
      if (trimmed) rawBlock.push(trimmed);
    }
  }
  if (!inSteps) return [];
  if (!rawBlock.length || (rawBlock.length === 1 && rawBlock[0] === 'none')) {
    if (ir.jobText) { store.histMem.delete(ir.jobText); store.turnMem.delete(ir.jobText); store.lastPt.delete(ir.jobText); }
    if (!graph) store.selectNotes.clear();
    store.activeSession = null; store.lastHist = null;
    return [];
  }
  const out = [];
  for (const t of rawBlock) {
    if (t.startsWith('- ')) {
      let body = t.slice(2).trim();
      const soIdx = body.lastIndexOf('. So: ');
      if (soIdx !== -1) body = body.slice(soIdx + 6).trim();
      const colon = body.indexOf(':');
      if (colon > 0) {
        const pToks = body.slice(0, colon).trim().split(' ');
        if (pToks.length === 2 && pToks[1] === 'times' && [...pToks[0]].every((c) => c >= '0' && c <= '9')) body = body.slice(colon + 1).trim();
      }
      let [said, result] = [body, ''];
      if (body.endsWith(')')) {
        for (let k = body.length - 1, d = 0; k >= 0; k -= 1) {
          if (body[k] === ')') d += 1;
          else if (body[k] === '(' && --d === 0) { [said, result] = [body.slice(0, k).trim(), body.slice(k + 1, -1).trim()]; break; }
        }
      }
      out.push({ said, result });
    } else if (out.length && t.startsWith('->')) out.at(-1).result = t.slice(2).trim();
    else {
      const dot = t.indexOf('. ');
      if (dot > 0 && [...t.slice(0, dot)].every((c) => c >= '0' && c <= '9')) out.push({ said: t.slice(dot + 2).trim(), result: '' });
    }
  }
  return stitchHistory(store, ir.jobText, out, isCut);
}

function parseAtCoords(said = '') {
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

function hasCounterResetToZero(raw = '') {
  const s = String(raw ?? '');
  let sawPositive = false;
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] !== '(') continue;
    const close = s.indexOf(')', i + 1);
    if (close <= i + 1 || close - i > 6) continue;
    const inner = s.slice(i + 1, close);
    if (![...inner].every((c) => c >= '0' && c <= '9')) continue;
    const n = Number(inner);
    if (n > 0) sawPositive = true;
    else if (n === 0 && sawPositive) return true;
    i = close;
  }
  return false;
}

function isStepCheckoutReset(step = {}) {
  const st = step?.outcome?.status;
  if (step?.held || st === 'held' || st === 'blocked' || st === 'refused' || st === 'noop' || st === 'unknown') return false;
  if (step?.outcome?.changed === false) return false;
  const code = String(step?.outcome?.code ?? '').toUpperCase();
  if (code && code !== 'OK') return false;
  return step?.outcome?.commitSucceeded === true || hasCounterResetToZero(step?.result ?? '');
}

function stepSig(s = {}) {
  const pt = Array.isArray(s.point) ? `${s.point[0]},${s.point[1]}` : '';
  return `${s.operationId ?? ''}\0${s.do ?? s.op ?? ''}\0${s.on ?? s.targetId ?? ''}\0${pt}\0${s.text ?? s.key ?? ''}\0${s.outcome?.status ?? ''}\0${s.outcome?.code ?? ''}\0${s.said ?? ''}\0${s.result ?? ''}`;
}

function resolveClickTarget(step, said, controls, view, fallbackPt) {
  const ref = step.on ?? step.targetId;
  const named = firstQuoted(said).toLowerCase(), owner = secondQuotedAfterFor(said).toLowerCase();
  const hit = step.targetControl ??
    (ref != null ? controls.find((c) => c.n === ref || c.tag === ref || c.id === ref) : null) ??
    (named && owner ? controls.find((c) => String(c.name ?? '').toLowerCase() === named && String(c.of ?? '').toLowerCase() === owner) : null) ??
    (named ? controls.find((c) => String(c.name ?? '').toLowerCase() === named) : null);
  const propPt = Array.isArray(step.point) ? normalizePointToView(step.point, step.coordSpace || 'view', view)
    : (Number.isFinite(step.x) && Number.isFinite(step.y) ? [step.x, step.y] : null);
  const [vx, vy] = (propPt && [Math.round(propPt[0]), Math.round(propPt[1])]) ?? parseAtCoords(said) ?? (hit ? [Math.round(hit.x), Math.round(hit.y)] : (fallbackPt ?? [320, 240]));
  return { hit, named, vx, vy, gx: Math.round((vx / view.width) * 1000), gy: Math.round((vy / view.height) * 1000) };
}

function stepToTurn(step, controls = [], view = VIEW_BOX, noteKey = '', fallbackPt = null, store = DEFAULT_STORE) {
  const { said = '', result = '', outcome = null } = step ?? {};
  const lowSaid = said.toLowerCase(), sToks = lowSaid.split(' ');
  const saved = noteKey ? store.selectNotes.get(noteKey) : null;
  if (saved?.type === 'select_all') {
    const ch = sanitizePromptVal(saved.chord, 48);
    return { did: `I pressed the following keys: ${ch}. All text in the focused field is selected; call action="type" with the full replacement text directly.`, answer: `<tool_call>${JSON.stringify({ name: 'computer_use', arguments: { action: 'key', keys: [saved.chord] } })}</tool_call>` };
  }
  if (saved?.type === 'no_goto') {
    const vis = controls.filter((c) => c.n > 0 && !c.out && c.name).slice(0, 8).map((c) => `"${sanitizePromptVal(c.name, 60)}"`).join(', ');
    return { did: `URL navigation (${sanitizePromptVal(saved.act, 40)}) is unavailable here (only left_click, type, key, scroll, wait, and terminate exist); stay on this page and click one of its visible controls${vis ? `: [${vis}]` : ''}.`, answer: `<tool_call>${JSON.stringify({ name: 'computer_use', arguments: { action: 'wait' } })}</tool_call>` };
  }
  const actKind = String(step?.do ?? step?.op ?? '').toLowerCase();
  let [did, args] = ['I waited for the page to change.', { action: 'wait' }];
  if (actKind === 'type' || sToks[0] === 'type') {
    const rawTyped = actKind === 'type' ? String(step.text ?? '') : firstQuoted(said);
    const typed = sanitizePromptVal(rawTyped, 160);
    [did, args] = [`I typed '${typed}'.`, { action: 'type', text: rawTyped }];
  } else if (actKind === 'key' || actKind === 'hotkey' || sToks[0] === 'press') {
    const rawK = (actKind === 'key' || actKind === 'hotkey') ? String(step.key || (Array.isArray(step.keys) ? step.keys.join('+') : '')).trim() : said.slice(6).trim();
    const k = sanitizePromptVal(rawK, 48);
    const extra = SELECT_ALL_CHORDS.has(rawK.toLowerCase()) || outcome?.code === 'MODIFIER_SELECT_ALL' ? ' All text in the focused field is selected; call action="type" with the full replacement text directly.' : '';
    [did, args] = [`I pressed the following keys: ${k}.${extra}`, { action: 'key', keys: [rawK] }];
  } else if (actKind === 'scroll' || sToks[0] === 'scroll') {
    const up = actKind === 'scroll' ? Number(step.dy) < 0 : sToks[1] === 'up';
    [did, args] = [`I scrolled ${up ? 'up' : 'down'}.`, { action: 'scroll', pixels: up ? 400 : -400 }];
  } else if (actKind === 'click' || sToks[0] === 'click') {
    const { hit, named, vx, vy, gx, gy } = resolveClickTarget(step, said, controls, view, fallbackPt);
    const safeHitName = sanitizePromptVal(hit?.name, 80);
    const safeHitOf = sanitizePromptVal(hit?.of, 80);
    const labelSuffix = safeHitName ? ` [${gx},${gy}] ${safeHitName}${safeHitOf ? ` (${safeHitOf})` : ''}` : '';
    [did, args] = [`I clicked at coordinates (${vx}.0, ${vy}.0)${labelSuffix ? ` -${labelSuffix}` : ''}.`, { action: 'left_click', coordinate: [gx, gy] }];
    if (hit?.kind === 'dropdown' || outcome?.code === 'SELECT_NEEDS_VALUE' || (sToks[0] === 'click' && sToks[1] === 'dropdown')) {
      const info = getDropdownInfo(hit), rawOpts = outcome?.options?.length ? outcome.options : info.options;
      const opts = rawOpts.map((o) => sanitizePromptVal(o, 80)).filter(Boolean);
      const safeChosen = sanitizePromptVal(info.chosen, 80);
      const dropLabel = safeHitName || sanitizePromptVal(named, 80);
      if (opts.length) did += ` The dropdown "${dropLabel}"${safeChosen ? ` already has "${safeChosen}" chosen and` : ''} has options: [${opts.join(', ')}]. Use action="type" with coordinate=[${gx}, ${gy}] and text="<exact option>" to select a different option.`;
    } else if (hit?.kind === 'slider' && hit.range) {
      const curNow = sanitizePromptVal(hit.value || hit.now, 60);
      did += ` Slider "${safeHitName}" has numeric range ${hit.range.min}..${hit.range.max} (now ${curNow}); use action="type" with the exact number.`;
    }
  }
  const safeSaid = sanitizePromptVal(said, 140), safeRes = sanitizePromptVal(result, 160);
  if (step?.held || outcome?.status === 'held' || outcome?.status === 'blocked') {
    did = `Action was not executed${safeSaid || safeRes ? ` (${safeSaid}${safeSaid && safeRes ? ' -> ' : ''}${safeRes})` : ''}.`;
    return { did, answer: `<tool_call>${JSON.stringify({ name: 'computer_use', arguments: args })}</tool_call>` };
  }
  const okAck = isStepCheckoutReset(step);
  const summary = safeSaid || (outcome?.status === 'refused' ? 'action refused' : '');
  if (summary || safeRes) {
    did += ` (${summary}${summary && safeRes ? ' -> ' : ''}${safeRes})${okAck ? ' Order/submission succeeded (the basket/form resets after checkout); call action="terminate" if nothing else was requested.' : ''}`;
  }
  return { did, answer: `<tool_call>${JSON.stringify({ name: 'computer_use', arguments: args })}</tool_call>` };
}

export function resolveMolmoSession(order, hist = [], isModifiedTurn = false, ir = null, ctx = null) {
  const store = storeFor(ir, ctx);
  const sig0 = hist.length ? stepSig(hist[0]) : '';
  const fresh = () => ({ turn0Order: order, activeOrder: order, lastNote: '', lastNoteAt: -2, notes: new Map(), slot: [] });
  const save = (k, v) => {
    if (k) {
      if (store.turnMem.size >= 16 && !store.turnMem.has(k)) store.turnMem.delete(store.turnMem.keys().next().value);
      store.turnMem.set(k, v);
    }
    return v;
  };
  if (!hist.length) {
    if (!graphOf(ir, ctx)) {
      store.selectNotes.clear();
      if (order) { store.histMem.delete(order); store.lastPt.delete(order); }
      store.lastHist = null;
    }
    store.activeSession = save(order, fresh());
    return store.activeSession;
  }
  let s = order ? store.turnMem.get(order) : null;
  if (s && s.slot.length && s.slot[0].sig !== sig0) s = null;
  if (!s) {
    const act = store.activeSession;
    const t0 = act && !act.slot.length && sharesOrderContext(act.turn0Order, order, Boolean(isModifiedTurn)) ? act : null;
    const match = t0 ?? (act?.slot[0]?.sig === sig0 ? act : [...store.turnMem.values()].find((v) => v?.slot?.[0]?.sig === sig0));
    if (match) s = save(order, match);
  }
  if (!s) s = save(order, fresh());
  if (order && order !== s.activeOrder) {
    s.notes.set(hist.length, formatOrderChange(s.activeOrder, order));
    s.lastNote = formatOrderChange(s.turn0Order, order);
    s.lastNoteAt = hist.length;
    s.activeOrder = order;
  }
  store.activeSession = s;
  return s;
}

export function formatMolmoExecutionHistory(order, ir = {}, ctx = {}, histIn = null) {
  const store = storeFor(ir, ctx);
  const hist = histIn ?? extractHistory(ir, ctx);
  const asToks = String(ir?.asSaid ?? '').toLowerCase().replaceAll(':', '').split(' ');
  const hasAsSaidDelta = asToks.some((w, i) => (w === 'changed' && asToks[i - 1] === 'they') || (w === 'now' && asToks[i - 1] === 'for' && asToks[i - 2] === 'asks'));
  const isModifiedTurn = Boolean(ir?.turnPhase === 'mid_job' || ir?.turnIntent?.turn_act === 'modify' || ir?.turnIntent?.references_prior_turn || hasAsSaidDelta);
  const sess = resolveMolmoSession(order, hist, isModifiedTurn, ir, ctx);
  const [controls, view, key] = [ir.controls ?? [], ir.view ?? VIEW_BOX, ir.jobText || ''];
  const [slot, lastPt] = [sess.slot, (key && store.lastPt.get(key)) || store.lastPt.get(sess.turn0Order) || null];
  const steps = hist.map((s, idx) => {
    const sig = stepSig(s);
    if (slot[idx]?.sig === sig) return slot[idx].turn;
    const noteKey = store.selectNotes.has(`${key}|${idx}`) ? `${key}|${idx}` : `${sess.turn0Order}|${idx}`;
    const turn = Object.freeze(stepToTurn(s, controls, view, noteKey, idx === hist.length - 1 ? lastPt : null, store));
    if (slot.length > idx) slot.length = idx;
    return (slot[idx] = { sig, turn }).turn;
  });
  const noteAt = (k) => (sess.notes.has(k) ? `\n${sess.notes.get(k)}` : '');
  const doneReceipt = hist.slice(Math.max(0, sess.lastNoteAt)).some((s) => isStepCheckoutReset(s));
  const tailNote = noteAt(hist.length) || (!doneReceipt && sess.lastNote ? `\n${sess.lastNote}` : (!doneReceipt && !sess.notes.size && isModifiedTurn ? `\nUpdated user request: ${sanitizePromptVal(order, 240)}` : ''));
  const turns = steps.map((st, idx) => ({ user: idx === 0 ? sess.turn0Order : `${steps[idx - 1].did}${noteAt(idx)}\n${NEXT_TURN}`, answer: st.answer }));
  const trimmed = turns.length > 61 ? [turns[0], ...turns.slice(-60)] : turns;
  return { steps, trimmed, tailNote };
}
