// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Multi-Surface Episodic Scene & State-Transition Graph with zero regular expressions and zero natural-language word lists:
// resolves structured ReferenceSpec queries, whole-token seed matching, partial-coverage 'unknown' state, and SessionHistoryView recall.
import { matchScopedControl } from '../../lib/identity_scope.mjs';
import { isSensitiveControl } from '../../lib/records.mjs';
import { bare, colourOf, containsTokenSequence, extractNumbers, hasCjkOrKana, inferLanguageFromScripts, normalizeTokens, segmentWords } from '../../lib/text.mjs';
import { asReferenceSpec } from '../../models/contracts.mjs';
import { controlCoverageState, fullStructuralSig, matchActedControlInObs, resolveScopedControlCandidates, resolveSessionHistoryCore } from './intent_constraints.mjs';
import { called } from './steps.mjs';
import { isMarked } from './words.mjs';

export { controlCoverageState, resolveScopedControlCandidates };
export const [MAX_RECENT_TARGETS, MAX_EPISODES, MAX_BELONGING_DISTANCE_PX, DEFAULT_SURFACE_ID] = [12, 16, 220, 'tab:active'];
const [DEFAULT_BOX_W, DEFAULT_BOX_H, ALIGN_SLACK_PX, BESIDE_Y_PAD_PX, MAX_EPISODE_FACTS, MAX_FRONTIER_HINTS, MIN_AXIS_DELTA_PX, DIRECTION_CONE_RATIO, CROSS_AXIS_PENALTY, RARE_IDF_RATIO] = [40, 20, 36, 36, 8, 4, 4, 1.6, 2.5, 0.12];
const [INTERACTIVE_ROLES, MEDIA_KINDS, NAV_KINDS, FILTER_INPUT_ROLES, ROW_ENTRY_KINDS] = [
  new Set(['button', 'link', 'checkbox', 'radio', 'switch', 'item', 'combobox', 'listbox', 'textbox', 'slider']),
  new Set(['picture', 'image', 'img']),
  new Set(['link', 'button', 'item']),
  new Set(['combobox', 'listbox', 'textbox', 'checkbox', 'radio', 'switch', 'slider']),
  new Set(['item', 'link', 'button', 'text']),
];
const WIRE_STEP_VERBS = new Set(['click', 'press', 'type']);
const CYAN_HUE = colourOf('rgb(0,255,255)').hue;
const COLOUR_CANON = new Map([
  ['red', 'red'], ['green', 'green'], ['blue', 'blue'], ['yellow', 'yellow'], ['orange', 'orange'],
  ['purple', 'purple'], ['pink', 'pink'], ['black', 'black'], ['white', 'white'], ['grey', 'grey'],
  ['gray', 'grey'], ['brown', 'brown'], [CYAN_HUE, CYAN_HUE],
]);

const isUpperLen = (v, min, max) => { const s = String(v ?? ''); return s.length >= min && s.length <= max && [...s].every((c) => c >= 'A' && c <= 'Z'); };
const isInteractiveKind = (k) => { const kind = String(k ?? '').toLowerCase(); return INTERACTIVE_ROLES.has(kind) || kind === 'radio button' || kind === 'dropdown' || kind.includes('field'); };
const isMediaKind = (k) => { const kind = String(k ?? '').toLowerCase(); return MEDIA_KINDS.has(kind) || kind === 'drawing' || normalizeTokens(kind)[0] === 'drawn' || kind.startsWith('shape'); };
const isFilterInputKind = (k) => { const kind = String(k ?? '').toLowerCase(); return FILTER_INPUT_ROLES.has(kind) || kind === 'radio button' || kind === 'dropdown' || kind.includes('field'); };
const hasCjkChar = (s) => hasCjkOrKana(s);
const isFailedStepEntry = (p) => {
  const r0 = normalizeTokens(p?.result ?? '')[0];
  return Boolean(!p || p.held || p.outcome?.changed === false || (p.outcome?.status && p.outcome.status !== 'ok') || (p.receiptStatus && p.receiptStatus !== 'ok') || (p.driverReceipt?.status && p.driverReceipt.status !== 'ok') || r0 === 'nothing' || r0 === 'not' || r0 === 'refused');
};
const isExecGraph = (g) => Boolean(g && typeof g.decisions === 'function' && typeof g.deriveOperationEvidence === 'function');

const SCENE_CACHE = new WeakMap();
const [asFact, refOf] = [(text, differs = false) => ({ text, ...(differs ? { differs: true } : {}), toString: () => text }), (one) => (isUpperLen(one.id, 1, 2) && isUpperLen(one.tag, 3, 24) ? one.id : (one.tag ?? one.id ?? one.n))];
const [labelOf, centerDist, boxGap] = [(node) => `${refOf(node.control ?? node)} (${called(node.control ?? node)})`, (a, b) => Math.hypot(a.x - b.x, a.y - b.y), (a, b) => Math.hypot(Math.max(0, Math.abs(a.x - b.x) - (a.w + b.w) / 2), Math.max(0, Math.abs(a.y - b.y) - (a.h + b.h) / 2))];
const sigOf = (surfaceId, nodes) => `${surfaceId}#${nodes.length}:${nodes.sig ?? 0}`;
const tokenize = (s) => {
  const str = String(s ?? '').toLowerCase(), out = [];
  for (const tok of [...segmentWords(str, inferLanguageFromScripts(str, 'und')), ...normalizeTokens(str)]) {
    const t = tok.toLowerCase();
    if ((t.length >= 2 || hasCjkChar(t)) && !out.includes(t)) out.push(t);
  }
  return out;
};
const extractColours = (text) => {
  const out = [];
  for (const tok of normalizeTokens(String(text ?? ''))) {
    const col = COLOUR_CANON.get(tok);
    if (col && !out.includes(col)) out.push(col);
  }
  return out;
};

function nodesOf(controls = []) {
  if (typeof controls === 'object' && controls !== null && SCENE_CACHE.has(controls)) return SCENE_CACHE.get(controls);
  let h = 2166136261;
  const nodes = controls.map((one, idx) => {
    const [x, y, w, hBox] = [Number(one.x ?? 0), Number(one.y ?? 0), Number(one.w || DEFAULT_BOX_W), Number(one.h || DEFAULT_BOX_H)];
    const colour = extractColours(`${one.colour ? (colourOf(one.colour)?.name ?? one.colour) : ''} ${one.name ?? ''} ${one.of ?? ''}`)[0] ?? '';
    const [bareName, bareOf, kind, nums] = [bare(one.name ?? ''), bare(one.of ?? ''), one.kind ?? '', extractNumbers(`${one.name ?? ''} ${one.value ?? ''} ${one.now ?? ''}`)];
    const entityKey = `${kind}|${bareName}|${bareOf}|${colour}`, stamp = `${entityKey}=${one.now ?? ''}=${one.value ?? ''}|`;
    for (let i = 0; i < stamp.length; i += 1) h = Math.imul(h ^ stamp.charCodeAt(i), 16777619);
    const tokens = tokenize(`${colour} ${one.name ?? ''} ${one.of ?? ''}`);
    return {
      idx, n: one.n, tag: refOf(one), kind, name: one.name ?? '', of: one.of ?? '', bareName, bareOf, colour,
      x, y, w, h: hBox, left: x - w / 2, right: x + w / 2, top: y - hBox / 2, bottom: y + hBox / 2, area: w * hBox,
      numVal: nums.length ? nums[0] : NaN, interactive: Boolean(one.n) && isInteractiveKind(kind), media: isMediaKind(kind),
      entityKey, key: `${entityKey}|${Math.round(x)},${Math.round(y)}`, tokens, tokenSet: new Set([...normalizeTokens(one.name ?? ''), ...normalizeTokens(one.of ?? ''), ...tokens]), control: one,
    };
  });
  nodes.sig = h >>> 0;
  if (typeof controls === 'object' && controls !== null) SCENE_CACHE.set(controls, nodes);
  return nodes;
}

export function createEpisodicGraph(maxTargets = MAX_RECENT_TARGETS, maxEpisodes = MAX_EPISODES) {
  let api = null;
  let [episodes, acted, bySurface, visits, edges, pending, epSeq, lifetimeCount, cursor] = [[], [], new Map(), new Map(), new Map(), null, 0, 0, { jobKey: '', count: 0, jobText: '' }];
  const [syncedAttemptIds, syncedObsIds] = [new Set(), new Set()];
  const linkEdge = (fromSig, node, toSig) => fromSig && node && fromSig !== toSig && (edges.get(fromSig) ?? edges.set(fromSig, new Map()).get(fromSig)).set(node.entityKey, { label: node.name || called(node.control), toSig });
  const observe = (controls = [], meta = {}) => {
    const [surfaceId, rawNodes, prevSurf] = [meta.surfaceId || DEFAULT_SURFACE_ID, nodesOf(controls), bySurface.get(meta.surfaceId || DEFAULT_SURFACE_ID)];
    const nodes = (meta.coverage === 'partial' || meta.coverage === 'viewport') && prevSurf?.nodes?.length ? nodesOf([...controls, ...prevSurf.nodes.map((n) => n.control).filter((c) => !controls.some((x) => (x.id ?? x.n) === (c.id ?? c.n)))]) : rawNodes;
    if (!nodes.length) return nodes;
    const [sig, prevEp] = [sigOf(surfaceId, nodes), episodes.at(-1)];
    if (pending && pending.surfaceId === surfaceId && pending.sig !== sig) { linkEdge(pending.sig, pending.node, sig); pending = null; }
    if (prevSurf?.sig !== sig) visits.set(sig, (visits.get(sig) ?? 0) + 1);
    if (prevEp?.sig !== sig || prevEp?.surfaceId !== surfaceId) {
      const df = new Map();
      for (const n of nodes) for (const t of new Set(n.tokens)) df.set(t, (df.get(t) ?? 0) + 1);
      const [rareTokens, facts] = [new Set([...df].filter(([, c]) => c <= Math.max(2, Math.ceil(RARE_IDF_RATIO * nodes.length))).map(([t]) => t)), nodes.filter((n) => !n.control?.redacted && !isSensitiveControl(n.control)).map((n) => (n.control.full ?? n.name ?? '').trim()).filter((s) => s.length >= 4).slice(0, MAX_EPISODE_FACTS)];
      const ep = { id: ++epSeq, precededBy: prevEp?.id ?? 0, surfaceId, edgeFromPrev: prevEp && prevEp.surfaceId !== surfaceId ? 'SWITCHED_SURFACE' : 'TRANSITIONED', sig, url: meta.url ?? '', job: meta.jobText ?? '', nodes, rareTokens, facts };
      episodes = [...episodes, ep].slice(-maxEpisodes);
      bySurface.set(surfaceId, ep);
    }
    return nodes;
  };
  const record = (raw, meta = {}) => {
    if (!raw) return;
    const [surfaceId, node, ordinal, fromSig] = [meta.surfaceId || DEFAULT_SURFACE_ID, raw.control ? raw : nodesOf([raw])[0], ++lifetimeCount, meta.fromSig || bySurface.get(meta.surfaceId || DEFAULT_SURFACE_ID)?.sig || ''];
    pending = fromSig ? { surfaceId, sig: fromSig, node } : null;
    acted = [...acted, { ...node, surfaceId, envInstanceId: meta.envInstanceId ?? '', docGeneration: meta.docGeneration != null ? Number(meta.docGeneration) : null, ordinal, actId: ordinal, precededBy: acted.at(-1)?.actId ?? 0, said: meta.said ?? '', jobText: meta.jobText ?? '' }].slice(-maxTargets);
  };
  const resolveOrdinal = (ord) => {
    const k = Number(ord), tOrd = !Number.isInteger(k) || k === 0 ? 0 : (k > 0 ? k : lifetimeCount + 1 + k);
    if (tOrd < 1 || tOrd > lifetimeCount) return Object.freeze({ found: false, evicted: false, ordinal: tOrd || k, node: null });
    const node = acted.find((a) => a.ordinal === tOrd) ?? null;
    return Object.freeze({ found: Boolean(node), evicted: !node, ordinal: tOrd, node });
  };
  const stateStatus = (controls = [], surfaceId = DEFAULT_SURFACE_ID) => {
    const [nodes, lastAct] = [nodesOf(controls), acted.at(-1)], sig = nodes.length ? sigOf(surfaceId, nodes) : '', triedMap = edges.get(sig);
    const [tried, unexplored] = [
      triedMap ? [...triedMap.values()].map((v) => v.label) : [],
      nodes.filter((n) => n.n && NAV_KINDS.has(n.kind.toLowerCase()) && n.name && !n.control?.asks && !triedMap?.has(n.entityKey)).slice(0, MAX_FRONTIER_HINTS),
    ];
    const pendingApply = lastAct && lastAct.surfaceId === surfaceId && isFilterInputKind(lastAct.kind)
      ? nodes.find((n) => n.n && n.kind === 'button' && !n.control?.asks && normalizeTokens(n.control?.now ?? '').join('_').includes('not_pressed_yet_since') && boxGap(lastAct, n) <= MAX_BELONGING_DISTANCE_PX) ?? null
      : null;
    return { cycle: (visits.get(sig) ?? 0) >= 2 && tried.length > 0, visits: visits.get(sig) ?? 0, tried, unexplored, pendingApply };
  };
  const syncExecutionGraph = (execGraph) => {
    if (!isExecGraph(execGraph)) return;
    for (const obs of execGraph.observations()) if (!obs.obsId || !syncedObsIds.has(obs.obsId)) { if (obs.obsId) syncedObsIds.add(obs.obsId); observe(obs.controls ?? [], { surfaceId: obs.surfaceKey, url: obs.url, coverage: obs.coverage }); }
    for (const dec of execGraph.decisions().filter((d) => d.verdict === 'authorized')) {
      const ev = execGraph.deriveOperationEvidence(dec.operationId), syncKey = ev.dispatches.at(-1)?.attemptId || dec.decisionId || dec.operationId;
      const hit = !syncedAttemptIds.has(syncKey) && ev.dispatches.length > 0 && ev.receipt?.status === 'ok' && ev.receipt?.stateDelta?.changed !== false && !['NO_CHANGE', 'REFUSED', 'VALIDATION_ERROR', 'HTTP_ERROR', 'UNSUPPORTED', 'UNREACHABLE'].includes(ev.receipt?.code ?? '') ? matchActedControlInObs(ev.sourceObs, dec) : null;
      if (hit) { syncedAttemptIds.add(syncKey); const disp = ev.dispatches.at(-1) ?? ev.dispatches[0]; record(hit, { surfaceId: disp?.surfaceKey || ev.sourceObs?.surfaceKey || DEFAULT_SURFACE_ID, envInstanceId: disp?.envInstanceId || ev.sourceObs?.envInstanceId || 'web:default', docGeneration: disp?.docGeneration ?? ev.sourceObs?.docGeneration ?? 0 }); }
    }
    if (api !== SESSION_GRAPH && (acted.length || episodes.length)) lastExternalGraph = api;
  };
  return api = {
    observe, record: (raw, meta = {}) => { record(raw, meta); if (api !== SESSION_GRAPH) lastExternalGraph = api; },
    stateStatus, syncExecutionGraph, resolveOrdinal, lifetimeCount: () => lifetimeCount,
    episodes: () => [...episodes], surface: (id = DEFAULT_SURFACE_ID) => bySurface.get(id) ?? null, surfaces: () => new Map(bySurface), recent: () => acted.map((a) => a.control ?? a), actedNodes: () => [...acted],
    reset: () => { syncedAttemptIds.clear(); syncedObsIds.clear(); [episodes, acted, bySurface, visits, edges, pending, epSeq, lifetimeCount, cursor] = [[], [], new Map(), new Map(), new Map(), null, 0, 0, { jobKey: '', count: 0, jobText: '' }]; },
    syncSteps(past = [], controls = [], jobText = '', surfaceId = DEFAULT_SURFACE_ID, url = '') {
      const eg = isExecGraph(past) ? past : isExecGraph(past?.executionGraph) ? past.executionGraph : isExecGraph(past?.episodicGraph?.__execGraph) ? past.episodicGraph.__execGraph : null;
      if (eg) return syncExecutionGraph(eg);
      if (!past.length && jobText && jobText !== cursor.jobText) { visits = new Map(); edges = new Map(); pending = null; bySurface.delete(surfaceId); }
      const [prevSurf, curNodes, valid] = [bySurface.get(surfaceId), nodesOf(controls), past.filter((p) => !isFailedStepEntry(p) && WIRE_STEP_VERBS.has(normalizeTokens(p.said ?? '')[0] ?? ''))];
      const [curSig, jobKey] = [curNodes.length ? sigOf(surfaceId, curNodes) : '', `${surfaceId}::${jobText}::${valid[0]?.said ?? ''}@${(valid[0]?.from ?? valid[0]?.at)?.join(',') ?? ''}`];
      if (!valid.length || jobKey !== cursor.jobKey || valid.length < cursor.count) cursor = { jobKey, count: 0, jobText };
      const prevSet = new Set(prevSurf?.sig && prevSurf.sig !== curSig ? prevSurf.nodes.filter((n) => n.n) : []), pool = [...prevSet, ...curNodes.filter((n) => n.n)];
      for (let i = cursor.count; i < valid.length; i += 1) {
        const [step, pt] = [valid[i], valid[i].from ?? valid[i].at];
        const hits = pool.filter((n) => step.said.includes(called(n.control)) || (n.name && step.said.includes(`"${n.name}"`)));
        if (pt && hits.length > 1) hits.sort((a, b) => Math.hypot(a.x - pt[0], a.y - pt[1]) - Math.hypot(b.x - pt[0], b.y - pt[1]));
        if (hits[0]) { record(hits[0], { said: step.said, jobText, surfaceId, fromSig: prevSet.has(hits[0]) ? prevSurf.sig : curSig }); if (prevSet.has(hits[0])) { linkEdge(prevSurf.sig, hits[0], curSig); pending = null; } }
      }
      observe(controls, { jobText, surfaceId, url });
      cursor = { jobKey, count: valid.length, jobText };
      if (api !== SESSION_GRAPH && (acted.length || episodes.length)) lastExternalGraph = api;
    },
  };
}

export const createTargetMemory = createEpisodicGraph;
let lastExternalGraph = null;
const SESSION_GRAPH = createEpisodicGraph();
const isGraph = (g) => Boolean(g && typeof g.observe === 'function');
const pickGraph = (explicit, ...holders) => isGraph(explicit) ? explicit : (holders.map((h) => h?.episodicGraph ?? h?.graph ?? h?.ctx?.episodicGraph ?? h?.job?.episodicGraph ?? h?.past?.episodicGraph).find(isGraph) ?? SESSION_GRAPH);
const inspectGraph = (g) => (isGraph(g) ? g : (SESSION_GRAPH.actedNodes().length || SESSION_GRAPH.episodes().length ? SESSION_GRAPH : (lastExternalGraph ?? SESSION_GRAPH)));
export const [resetTargetMemory, getRecentTargets, detectStateCycle] = [(g) => (isGraph(g) ? g.reset() : ((lastExternalGraph = null), SESSION_GRAPH.reset())), (g) => inspectGraph(g).recent(), (controls, surfaceId = DEFAULT_SURFACE_ID, g) => pickGraph(g, controls).stateStatus(controls, surfaceId)];

export function recordRelationalStep(pastOrEntry, controls = [], jobText = '', graph) {
  const g = pickGraph(graph, pastOrEntry, jobText);
  if (isExecGraph(pastOrEntry)) return g.syncExecutionGraph(pastOrEntry);
  if (Array.isArray(pastOrEntry)) return g.syncSteps(pastOrEntry, controls, typeof jobText === 'string' ? jobText : String(jobText?.written ?? ''));
  if (!pastOrEntry || typeof pastOrEntry !== 'object') return;
  const [surfaceId, nodes, ref] = [pastOrEntry.surfaceId || DEFAULT_SURFACE_ID, g.observe(pastOrEntry.controls ?? controls, { jobText: pastOrEntry.job ?? jobText, url: pastOrEntry.url ?? '', surfaceId: pastOrEntry.surfaceId }), pastOrEntry.step?.on];
  const hit = pastOrEntry.control ?? nodes.find((n) => n.tag === ref || n.n === ref || n.control?.id === ref)?.control;
  if (hit) g.record(hit, { said: pastOrEntry.said ?? '', jobText: pastOrEntry.job ?? jobText, surfaceId });
}

const isOtherSurface = (a, b) => Boolean(a && b && a !== b && a !== DEFAULT_SURFACE_ID && b !== DEFAULT_SURFACE_ID);
const relocateNode = (entry, nodes, surfaceOrScope = '') => {
  const sc = typeof surfaceOrScope === 'object' && surfaceOrScope ? surfaceOrScope : { surfaceKey: surfaceOrScope }, surfaceId = sc.surfaceKey ?? sc.surfaceId ?? '';
  if (!entry || isOtherSurface(entry.surfaceId, surfaceId) || (entry.envInstanceId && sc.envInstanceId && entry.envInstanceId !== sc.envInstanceId)) return null;
  const [live, id] = [nodes.filter((n) => n.n), entry.control?.id ?? null];
  const curScope = { ...(sc.envInstanceId && { envInstanceId: sc.envInstanceId }), ...(surfaceId && surfaceId !== DEFAULT_SURFACE_ID && { surfaceKey: surfaceId }), ...(sc.docGeneration != null && { docGeneration: sc.docGeneration }) };
  if (id !== null || entry.name || entry.of) {
    const hit = matchScopedControl({ envInstanceId: entry.envInstanceId || '', surfaceKey: entry.surfaceId !== DEFAULT_SURFACE_ID ? entry.surfaceId : '', docGeneration: entry.docGeneration, id, name: entry.name, kind: entry.kind, of: entry.of }, live.map((n) => n.control), curScope);
    return hit.control ? (live.find((n) => n.control === hit.control) ?? null) : null;
  }
  return entry.docGeneration != null && sc.docGeneration != null && Number(entry.docGeneration) !== Number(sc.docGeneration) ? null : (live.filter((n) => n.entityKey === entry.entityKey).sort((a, b) => centerDist(a, entry) - centerDist(b, entry))[0] ?? null);
};

// Wire `controlRole` / `control.kind` matching only (no natural-language synonyms).
function filterKind(pool, roleCue = '') {
  const tokens = normalizeTokens(String(roleCue ?? ''));
  if (!tokens.length) return pool;
  let hits = [];
  if (tokens.includes('button')) hits = pool.filter((n) => n.kind === 'button');
  else if (tokens.includes('link')) hits = pool.filter((n) => n.kind === 'link');
  else if (tokens.includes('checkbox')) hits = pool.filter((n) => n.kind === 'checkbox');
  else if (tokens.includes('radio')) hits = pool.filter((n) => n.kind.split(' ')[0] === 'radio');
  else if (tokens.includes('switch')) hits = pool.filter((n) => n.kind === 'switch');
  else if (tokens.some((x) => x === 'dropdown')) hits = pool.filter((n) => n.kind === 'dropdown');
  else if (tokens.includes('field')) hits = pool.filter((n) => { const kind = String(n.kind ?? ''); return kind.includes('field'); });
  else if (tokens.includes('picture') || tokens.includes('image') || tokens.some((x) => x === 'drawing')) hits = pool.filter((n) => n.media);
  else if (tokens.includes('row') || tokens.includes('item')) hits = pool.filter((n) => ROW_ENTRY_KINDS.has(n.kind));
  return hits.length ? hits : pool;
}

const SIZE_METRICS = new Map([
  ['largest', [(n) => n.area, -1]],
  ['smallest', [(n) => n.area, 1]],
  ['widest', [(n) => n.w, -1]],
  ['narrowest', [(n) => n.w, 1]],
  ['tallest', [(n) => n.h, -1]],
  ['highest', [(n) => n.numVal, -1]],
  ['lowest', [(n) => n.numVal, 1]],
]);
const rankSet = (pool, relation = '') => {
  const key = String(relation ?? '').trim().toLowerCase();
  const metric = SIZE_METRICS.get(key);
  if (!metric) return null;
  const s = pool.filter((n) => Number.isFinite(metric[0](n))).map((n) => ({ n, v: metric[0](n) })).sort((a, b) => metric[1] * (a.v - b.v));
  return s.length >= 2 && s[0].v !== s.at(-1).v ? { label: key, nodes: [s[0].n], ranked: s.map((x) => x.n) } : null;
};

// Wire `ReferenceSpec.relation` enum keys only.
const WIRE_EDGE_MAP = new Map([
  ['below', 'BELOW'], ['above', 'ABOVE'], ['right_of', 'RIGHT_OF'], ['left_of', 'LEFT_OF'],
  ['beside', 'BESIDE'], ['furthest', 'FURTHEST'], ['inside', 'INSIDE'], ['nearest', 'NEAREST'],
]);
const parseEdge = (rel) => WIRE_EDGE_MAP.get(String(rel ?? '').trim().toLowerCase()) ?? 'NEAREST';

function edgeCost(s, c, edge) {
  const [dx, dy, gap, crossX, crossY] = [c.x - s.x, c.y - s.y, boxGap(s, c), Math.max(0, Math.abs(c.x - s.x) - (s.w + c.w) / 2), Math.max(0, Math.abs(c.y - s.y) - (s.h + c.h) / 2)];
  if (edge === 'BELOW') return dy > MIN_AXIS_DELTA_PX && (crossX <= ALIGN_SLACK_PX || Math.abs(dx) <= dy * DIRECTION_CONE_RATIO) ? Math.max(0, c.top - s.bottom) + CROSS_AXIS_PENALTY * Math.abs(dx) : Infinity;
  if (edge === 'ABOVE') return dy < -MIN_AXIS_DELTA_PX && (crossX <= ALIGN_SLACK_PX || Math.abs(dx) <= -dy * DIRECTION_CONE_RATIO) ? Math.max(0, s.top - c.bottom) + CROSS_AXIS_PENALTY * Math.abs(dy) : Infinity;
  if (edge === 'RIGHT_OF') return dx > MIN_AXIS_DELTA_PX && (crossY <= ALIGN_SLACK_PX || Math.abs(dy) <= dx * DIRECTION_CONE_RATIO) ? Math.max(0, c.left - s.right) + CROSS_AXIS_PENALTY * Math.abs(dy) : Infinity;
  if (edge === 'LEFT_OF') return dx < -MIN_AXIS_DELTA_PX && (crossY <= ALIGN_SLACK_PX || Math.abs(dy) <= -dx * DIRECTION_CONE_RATIO) ? Math.max(0, s.left - c.right) + CROSS_AXIS_PENALTY * Math.abs(dy) : Infinity;
  if (edge === 'BESIDE') return Math.abs(dx) >= (s.w + c.w) / 2 - MIN_AXIS_DELTA_PX && Math.abs(dy) <= Math.max(s.h, c.h) / 2 + BESIDE_Y_PAD_PX ? gap + CROSS_AXIS_PENALTY * Math.abs(dy) : Infinity;
  if (edge === 'INSIDE') return (s.bareName && c.bareOf.includes(s.bareName)) || gap <= ALIGN_SLACK_PX ? gap : Infinity;
  return edge === 'FURTHEST' ? -centerDist(s, c) : gap + 0.01 * centerDist(s, c);
}

function hopSet(seeds, nodes, edge, roleCue = '', keepCluster = false) {
  const [typed, out] = [filterKind(nodes, roleCue), []];
  const wantsMedia = normalizeTokens(roleCue).some((k) => k === 'picture' || k === 'image' || k === 'drawing');
  const pool = wantsMedia ? typed : typed.filter((n) => n.n);
  for (const s of seeds) {
    const maxGap = s.media && roleCue ? MAX_BELONGING_DISTANCE_PX : Infinity;
    let scored = pool.filter((c) => c.key !== s.key && boxGap(s, c) <= maxGap).map((c) => ({ c, cost: edgeCost(s, c, edge) })).filter((x) => Number.isFinite(x.cost)).sort((a, b) => a.cost - b.cost);
    if (!scored.length && edge === 'BESIDE') scored = pool.filter((c) => c.key !== s.key).map((c) => ({ c, cost: edgeCost(s, c, 'NEAREST') })).sort((a, b) => a.cost - b.cost);
    for (const c of (keepCluster ? scored.filter((x) => boxGap(s, x.c) <= MAX_BELONGING_DISTANCE_PX).map((x) => x.c) : (scored[0] ? [scored[0].c] : []))) if (!out.some((o) => o.key === c.key)) out.push(c);
  }
  return out;
}

export const resolveSessionHistoryQuery = (query, sessionHistory, currentControls = [], scope = {}) => {
  const core = resolveSessionHistoryCore(query, sessionHistory, currentControls, scope);
  const matchedNode = core?.control ? (nodesOf(currentControls).find((n) => n.control === core.control) ?? nodesOf([core.control])[0]) : null;
  return core ? Object.freeze({ ...core, nodes: matchedNode ? [matchedNode] : [] }) : null;
};

function resolveCrossSurface(hintText, nodes, graph, surfaceId) {
  const [otherSurfs, hintToks] = [[...graph.surfaces().values()].filter((ep) => ep.surfaceId !== surfaceId), tokenize(hintText)];
  const targetSurf = otherSurfs.find((ep) => hintToks.some((t) => ep.surfaceId.toLowerCase().includes(t) || ep.url.toLowerCase().includes(t))) ?? otherSurfs.at(-1);
  const rare = new Set([...(targetSurf ? targetSurf.rareTokens : graph.episodes().slice(0, -1).flatMap((ep) => [...ep.rareTokens])), ...graph.actedNodes().flatMap((a) => a.tokens ?? [])]);
  const scored = filterKind(nodes.filter((n) => n.n), hintText).map((n) => ({ n, hits: n.tokens.filter((t) => rare.has(t)).length })).filter((x) => x.hits > 0).sort((a, b) => b.hits - a.hits);
  return scored.length ? { kind: 'episodic:page', nodes: [scored[0].n], surfaceEp: targetSurf } : targetSurf?.facts.length ? { kind: 'episodic:surface', nodes: [], surfaceEp: targetSurf, recalledFacts: targetSurf.facts } : { kind: 'none', nodes: [] };
}

function resolveOrdinalNode(graph, nodes, ord, kind, surfaceOrScope = '') {
  const res = typeof graph.resolveOrdinal === 'function' ? graph.resolveOrdinal(ord) : { found: Boolean(graph.actedNodes().at(ord > 0 ? ord - 1 : ord)), evicted: false, ordinal: ord, node: graph.actedNodes().at(ord > 0 ? ord - 1 : ord) ?? null };
  if (res.evicted) return { kind, found: false, evicted: true, ordinal: res.ordinal, nodes: [], control: null };
  const h = res.node ? relocateNode(res.node, nodes, surfaceOrScope) : null;
  return h ? { kind, found: true, evicted: false, ordinal: res.ordinal, nodes: [h], actIdx: graph.actedNodes().indexOf(res.node), control: h.control } : { kind: 'none', found: false, evicted: false, nodes: [] };
}

// Whole-token seed matching (`records2-04`): "Ann" matches whole token `ann`, never substring inside "Anna" or "Joanna".
function seedSet(cue, nodes) {
  const text = String(cue ?? '').trim();
  const [colours, cleanTokens] = [extractColours(text), tokenize(text)];
  const pool = filterKind(nodes, text).filter((n) => !colours.length || colours.includes(n.colour));
  const matchesToken = (n, tok) => n.tokenSet.has(tok) || (hasCjkChar(tok) && (`${n.name} ${n.of}`).includes(tok));
  const byTok = cleanTokens.length
    ? pool.map((n) => ({ n, s: cleanTokens.filter((t) => matchesToken(n, t)).length })).filter((x) => x.s > 0).sort((a, b) => b.s - a.s)
    : [];
  if ((cleanTokens.length && !byTok.length && !colours.length) || (!cleanTokens.length && !colours.length)) return { kind: 'none', nodes: [] };
  return { kind: 'lexical', nodes: byTok.length ? byTok.filter((x) => x.s === byTok[0].s).map((x) => x.n) : pool };
}

function buildExclusionResult(basePool, exclSeedNodes, past) {
  const exclKeys = new Set(exclSeedNodes.map((n) => n.key));
  const [excluded, matching] = [basePool.filter((n) => exclKeys.has(n.key)), basePool.filter((n) => !exclKeys.has(n.key))];
  if (!excluded.length || !matching.length) return null;
  const clicked = new Set(past.filter((p) => !isFailedStepEntry(p)).map((p) => p.said));
  const isDone = (n) => Boolean(n.control?.checked || n.control?.marked || isMarked(n.control)) || [...clicked].some((s) => s.includes(called(n.control)));
  return { kind: 'exclusion', matching, excluded, done: matching.filter(isDone), remaining: matching.filter((n) => !isDone(n)) };
}

function resolveReferenceSpec(rawSpec, nodes, { past = [], graph = SESSION_GRAPH, surfaceId = DEFAULT_SURFACE_ID, sessionHistory = null, controls = [], scope = {} } = {}) {
  const spec = asReferenceSpec(rawSpec), acted = graph.actedNodes();
  if (spec.scope === 'session_history') {
    if (sessionHistory && (rawSpec?.surfaceHint || rawSpec?.kind === 'job' || !acted.length)) { const sh = resolveSessionHistoryQuery(rawSpec, sessionHistory, controls, scope); if (sh) return sh; }
    if (spec.relation === 'other') {
      const [actedKeys, col] = [new Set(acted.map((a) => a.key)), extractColours(spec.anchorLabel)[0] ?? ''];
      const hit = filterKind(nodes.filter((n) => n.n && !actedKeys.has(n.key)), spec.controlRole || spec.anchorLabel).find((n) => (col ? n.colour === col : !spec.anchorLabel || containsTokenSequence(`${n.name} ${n.of}`, spec.anchorLabel)));
      return hit ? { kind: 'temporal:other', nodes: [hit], control: hit.control } : null;
    }
    const ord = spec.ordinal === 1 || spec.ordinal === 0 ? 1 : (spec.ordinal !== null && spec.ordinal > 1 ? spec.ordinal : (spec.ordinal === -2 || spec.relation === 'previous' || spec.relation === 'before' ? -2 : -1));
    const res = resolveOrdinalNode(graph, nodes, ord, ord >= 1 ? 'temporal:first' : ord === -2 ? 'temporal:previous' : 'temporal:last', { surfaceKey: surfaceId, ...scope });
    return res.evicted || res.nodes.length ? res : null;
  }
  if (spec.scope === 'prior_surface') {
    const res = resolveCrossSurface(`${spec.anchorLabel} ${spec.controlRole}`.trim(), nodes, graph, surfaceId);
    return res.kind === 'episodic:surface' || res.nodes?.length ? { ...res, control: res.nodes?.[0]?.control ?? null } : null;
  }
  if (spec.excludeLabels.length || spec.relation === 'exclusion') {
    const roleCue = spec.controlRole || '';
    const tokens = normalizeTokens(roleCue);
    const wantsBtn = tokens.includes('button');
    const basePool = filterKind(nodes.filter((n) => n.n), roleCue).filter((n) => wantsBtn || !(n.kind === 'button' && n.control?.asks));
    return buildExclusionResult(basePool, spec.excludeLabels.flatMap((lbl) => seedSet(lbl, basePool).nodes), past);
  }
  const seeds = spec.anchorId !== null ? nodes.filter((n) => n.n === spec.anchorId || n.tag === spec.anchorId || n.control?.id === spec.anchorId) : spec.anchorLabel ? seedSet(spec.anchorLabel, nodes).nodes : nodes.filter((n) => n.n);
  if (WIRE_EDGE_MAP.has(spec.relation.toLowerCase()) && spec.relation !== 'direct') {
    const hopped = hopSet(seeds, nodes, parseEdge(spec.relation), spec.controlRole, false);
    return hopped.length ? { kind: seeds[0]?.media ? 'belonging' : 'spatial', edge: parseEdge(spec.relation), anchor: seeds[0], nodes: [hopped[0]], hops: [...seeds.slice(0, 1), hopped[0]], control: hopped[0].control } : null;
  }
  const ranked = rankSet(seeds.filter((n) => n.n), spec.relation);
  return ranked ? { kind: 'rank', rankLabel: ranked.label, nodes: ranked.nodes, ranked: ranked.ranked, control: ranked.nodes[0]?.control ?? null } : seeds.length ? { kind: 'lexical', nodes: seeds, control: seeds[0].control } : null;
}

export function resolveGraphQuery(controls, query, opts = {}) {
  const [past, surfaceId, graph] = [opts.past ?? [], opts.surfaceId ?? opts.scope?.surfaceKey ?? DEFAULT_SURFACE_ID, pickGraph(opts.graph, opts, query, opts.past)];
  const sessionHistory = opts.sessionHistory ?? query?.sessionHistory ?? opts.past?.sessionHistory ?? graph?.__sessionHistory ?? null;
  const explicitScope = { ...(opts.scope ?? {}), ...(opts.envInstanceId && { envInstanceId: opts.envInstanceId }), ...((opts.surfaceKey || opts.surfaceId) && { surfaceKey: opts.surfaceKey || opts.surfaceId }) };
  const isObj = Boolean(query && typeof query === 'object' && !Array.isArray(query));
  const text = isObj ? String(query.written ?? query.text ?? '').trim() : String(query ?? '').trim();
  if (sessionHistory && (query?.surfaceHint || query?.kind === 'job' || !graph.actedNodes().length)) { const sh = resolveSessionHistoryQuery(query, sessionHistory, controls, explicitScope); if (sh) return sh; }
  const nodes = graph.observe(controls, { jobText: text, surfaceId });
  if (!nodes.length) return null;
  if (isObj && (query.relation || query.scope || query.ordinal !== undefined || query.excludeLabels || query.anchorLabel || query.anchorId !== undefined)) {
    return resolveReferenceSpec(query, nodes, { past, graph, surfaceId, sessionHistory, controls, scope: explicitScope });
  }
  if (isObj && Array.isArray(query.turnIntent?.references) && query.turnIntent.references.length) {
    const fromRef = resolveReferenceSpec(query.turnIntent.references[0], nodes, { past, graph, surfaceId, sessionHistory, controls, scope: explicitScope });
    if (fromRef) return fromRef;
  }
  if (!text) return null;
  const res = seedSet(text, nodes);
  const activeNodes = res.kind === 'lexical' && res.nodes?.length > 1 ? res.nodes.filter((n) => n.n) : [];
  if (activeNodes.length > 1 && new Set(activeNodes.map((n) => fullStructuralSig(n.control, 'web:default', surfaceId, 0))).size < activeNodes.length) {
    return { ...res, ambiguous: true, control: null, candidates: Object.freeze(activeNodes.map((n) => n.control)), prompt: 'Multiple indistinguishable controls match; please disambiguate.' };
  }
  return res.nodes?.length ? { ...res, ambiguous: false, control: res.nodes[0]?.control ?? null } : null;
}

const isSessionRef = (k) => { const head = typeof k === 'string' ? k.split(':')[0] : ''; return head === 'temporal' || head === 'episodic'; };
export const resolveTemporalReference = (c, q, g) => { const graph = isGraph(g) ? g : (pickGraph(null, q) !== SESSION_GRAPH ? pickGraph(null, q) : inspectGraph()); const r = resolveGraphQuery(c, q, { graph }); return r?.control && isSessionRef(r.kind) ? { kind: r.kind.split(':')[1], control: r.control } : null; };
export const areaRankControls = (c, q, g) => { const r = resolveGraphQuery(c, q, { graph: pickGraph(g, q) }); return r?.rankLabel ? { label: r.rankLabel, control: r.control, ranked: (r.ranked ?? r.nodes).map((n) => n.control) } : null; };
export const nearestControls = (a, cs, mode = 'nearest') => !a ? [] : nodesOf(cs).filter((n) => n.control !== a).map((n) => ({ control: n.control, edgeGap: boxGap(nodesOf([a])[0], n), distance: centerDist(nodesOf([a])[0], n) })).sort((x, y) => (mode === 'furthest' ? y.distance - x.distance : x.edgeGap - y.edgeGap || x.distance - y.distance));
export const linkMediaToControls = (c, q, g) => { const r = resolveGraphQuery(c, q, { graph: pickGraph(g, q) }); return r?.kind === 'belonging' && r.anchor ? { anchor: r.anchor.control, control: r.control, direction: r.edge.toLowerCase() } : null; };
export const resolveSpatialChain = (c, q, g) => { const r = resolveGraphQuery(c, q, { graph: pickGraph(g, q) }); return r && (r.kind === 'spatial' || r.kind === 'belonging') ? { hops: (r.hops ?? r.nodes).map((n) => n.control), control: r.control } : null; };
export const exclusionProgress = (c, p, q, g) => { const r = resolveGraphQuery(c, q, { past: p, graph: pickGraph(g, q, p) }); return r?.kind === 'exclusion' ? { matching: r.matching.map((n) => n.control), excluded: r.excluded.map((n) => n.control), done: r.done.map((n) => n.control), remaining: r.remaining.map((n) => n.control) } : null; };

const formatSessionRecall = (r) => {
  const desc = [...new Set([...(r.entities ?? []).map((e) => e.hint), ...(r.actedTargets ?? []).map((t) => t.name || t.of)].filter(Boolean))].join(', ') || r.summary || r.surfaceKey;
  return `Session history recall (${r.jobId} on ${r.surfaceKey}): ${r.nodes?.[0] ? `${desc} -> ${labelOf(r.nodes[0])}` : `${desc} (not on current screen)`}.`;
};
const formatFact = (r) => !r ? null
  : r.kind === 'exclusion' ? asFact(`Exclusion progress (${r.done.length}/${r.matching.length} done); remaining: ${r.remaining.map(labelOf).join(', ') || 'none'}.`, r.remaining.length > 0)
    : r.kind === 'session_history:job' ? asFact(formatSessionRecall(r))
      : r.kind === 'episodic:surface' ? asFact(`Cross-surface recall (${r.surfaceEp.surfaceId}): ${r.recalledFacts.join('; ')}.`)
        : r.kind === 'belonging' && r.anchor ? asFact(`Control ${r.edge.toLowerCase()} "${r.anchor.name || r.anchor.kind}": ${labelOf(r.nodes[0])}.`)
          : r.kind === 'spatial' ? asFact(`Spatial relation match: ${labelOf(r.nodes[0])}.`)
            : r.kind === 'rank' ? asFact(`Size rank (${r.rankLabel}): ${labelOf(r.nodes[0])}.`)
              : (r.control && isSessionRef(r.kind) ? asFact(`Session reference (${r.kind.split(':')[1]}): ${labelOf(r.nodes[0])}.`) : null);

export function relationalFacts(opts = {}) {
  const { job, controls = [], past = [], references = null } = opts, graph = pickGraph(opts.graph, opts, job, past);
  const [sessionHistory, scope] = [opts.sessionHistory ?? past?.sessionHistory ?? graph?.__sessionHistory ?? null, opts.scope ?? past?.scope ?? graph?.__activeScope ?? {}];
  const surfaceId = opts.surfaceId ?? scope?.surfaceKey ?? DEFAULT_SURFACE_ID;
  const qOpts = { past, graph, surfaceId, sessionHistory, scope: { ...scope, ...(opts.surfaceId && { surfaceKey: opts.surfaceId }) } };
  const [out, seen] = [[], new Set()], push = (f) => f && !seen.has(f.text) && (seen.add(f.text), out.push(f));
  const specs = references ?? (typeof job === 'object' ? (job?.turnIntent?.references ?? job?.references) : null);
  if (Array.isArray(specs) && specs.length) for (const spec of specs) push(formatFact(resolveGraphQuery(controls, spec, qOpts)));
  else if (job && typeof job === 'object') push(formatFact(resolveGraphQuery(controls, job, qOpts)));
  if (sessionHistory && typeof job === 'object' && (job?.turnIntent?.references_prior_turn || job?.turnIntent?.referencesPriorTurn)) push(formatFact(resolveSessionHistoryQuery(job, sessionHistory, controls, qOpts.scope)));
  const st = graph.stateStatus(controls, surfaceId);
  if (st.cycle) push(asFact(`Revisited page (cycle avoided): already tried ${st.tried.map((t) => `"${t}"`).join(', ')} from here; unexplored options: ${st.unexplored.map(labelOf).join(', ') || 'none'}.`));
  if (st.pendingApply) push(asFact(`Pending apply control after filter edit: ${labelOf(st.pendingApply)}.`, true));
  return out;
}
