// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Recursive N×M×K model graph: `(ir, ctx) => Promise<ir>` combinators (`leaf`, `route`, `parallel`, `pipe`, `iterate`).
import { collectNonLoopbackTopologyServers } from '../lib/endpoint.mjs';
import { isCommitControl, isSensitiveControl, syncPermissionEpoch } from '../lib/observation_store.mjs';
import { SAMPLE_RATE } from '../lib/protocol.mjs';
import { adapterCapabilities, asObservation, canUsePixelGrounding, classifyRawRole, decodeRole, deriveRoutingContext, encodeRole, evalTypedPredicate, extractLegacyJobText, hydrateObservation, inferAdapterForModel, intentToWireText, isConfirmPhase, isOpSupported, leadsOf, listModels, modelFor, negotiateRoleMedia, normalizeAdapterCapabilities, parseRequest, planToJobStep, planToWireText, question, rankCouncilPlans, reduceListeners, refinePlanWithPoint, requestQuestion, resolveEnvironmentCapabilities, ROUTE_PRED_KEYS, scheduleStrategistHint, VERIFICATION_STATUS, verifyRoleOutput } from '../models/index.mjs';
import { Questions, replyText } from './transport.mjs';
export { deriveRoutingContext, reduceListeners };

const GRAPH_TIMEOUT_MS = 30_000;
const PARENTS = { listener: 'default', planner: 'default', strategist: 'planner', grounder: 'planner', verifier: 'planner', speaker: 'listener', fallback: 'default', default: null };
const [NODE_KINDS, FALLBACK_CLIENTS] = [{ leaf: 1, route: 1, parallel: 1, pipe: 1, iterate: 1 }, new Map()];
const hasItem = (arr, x) => Array.isArray(arr) && arr.some((v) => v === x);
const toHttp = (u) => (u.startsWith('wss://') ? `https://${u.slice(6)}` : u.startsWith('ws://') ? `http://${u.slice(5)}` : u);
const originOf = (u) => { if (!u) return ''; try { return new URL(String(u).includes('://') ? toHttp(String(u)) : `http://${u}`).origin; } catch { return String(u); } };
const checkAbort = (s) => { if (s?.aborted) throw s.reason instanceof Error ? s.reason : new DOMException('Aborted', 'AbortError'); };
const spendBudget = (b, sig) => { checkAbort(sig); if (b && ++b.calls > b.maxCalls) throw new Error(`Model graph call budget (${b.maxCalls}) exceeded`); };
const effAdapterOf = (spec, fallbackModel = '') => spec?.adapter || inferAdapterForModel(spec?.model || fallbackModel);
const leafCapsOf = (spec, fallbackModel = '') => normalizeAdapterCapabilities(adapterCapabilities(effAdapterOf(spec, fallbackModel)), spec?.capabilities);
const getEndpointClient = (pool, env, spec, model) => {
  const [srv, mdl] = [spec.server || env.defaultServer || '', model || spec.model || env.defaultModel || ''], key = `${srv}|${mdl}`;
  if (!pool.has(key)) { const q = new Questions(mdl); if (srv) q.connect(new URL(String(srv).includes('://') ? toHttp(String(srv)) : `http://${srv}`)); pool.set(key, q); }
  return pool.get(key);
};
const askEndpoint = (pool, env, spec, body, signal, timeoutMs) => getEndpointClient(pool, env, spec, body?.model).ask(body, signal, timeoutMs ?? GRAPH_TIMEOUT_MS);
const resolveNodeSpec = (node, ir = {}, ctx = {}, pref = {}) => (typeof node?.__mgResolve === 'function' ? node.__mgResolve(ir, ctx, pref) : (node ? { customNode: node } : {}));
const withResolve = (fn, res) => ((fn.__mgResolve = res), fn);
const hydrateObs = (raw, screen, extra) => hydrateObservation(asObservation, raw, screen, extra);

const supportsModalities = (spec, { wantsAudioIn = false, wantsAudioOut = false } = {}) => (!spec || (!spec.adapter && !spec.capabilities) ? true : ((caps) => !(wantsAudioOut && !hasItem(caps.mediaOut, 'audio')) && !(wantsAudioIn && !hasItem(caps.mediaIn, 'audio') && !caps.audioTranscription))(leafCapsOf(spec)));
const carriesAudio = (body) => Boolean(body?.transcribeWav || (Array.isArray(body?.messages) && body.messages.some((m) => Array.isArray(m?.content) && m.content.some((c) => c?.type === 'input_audio'))));

function buildRawBody(input, model, adapter = '', caps = null) {
  if (!input || typeof input !== 'object') return input;
  if (Array.isArray(input.messages) || input.transcribeWav) return model ? { ...input, model } : input;
  const effCaps = caps ?? normalizeAdapterCapabilities(adapterCapabilities(adapter));
  let srcInput = input;
  if (Array.isArray(input.videoFrames) && input.videoFrames.length && hasItem(effCaps.mediaIn, 'image')) {
    const [after, imgs] = [input.after ?? [], [...new Set([...(input.after ?? []).filter((p) => p?.type === 'image_url').map((p) => p.image_url?.url), ...[...input.videoFrames].reverse()].filter(Boolean))]];
    srcInput = { ...input, videoFrames: [], after: [...imgs.map((url) => ({ type: 'image_url', image_url: { url } })), ...after.filter((p) => p?.type !== 'image_url')] };
  }
  const [maxTokens, full] = [srcInput.max_tokens ?? srcInput.maxTokens ?? 120, adapter ? listModels().find((m) => m.id === adapter) : null];
  const noContinue = Boolean(srcInput.begins && adapter && (full ? full.capabilities?.continueFinalMessage === false : adapterCapabilities(adapter)?.continueFinalMessage !== true));
  const normParts = noContinue ? { ...srcInput, begins: '', after: [...(srcInput.after ?? []), { type: 'text', text: `Begin your answer with: ${srcInput.begins}` }], maxTokens } : { ...srcInput, maxTokens };
  const allowAud = !normParts.silent && (hasItem(effCaps.mediaIn, 'audio') || effCaps.audioTranscription);
  const built = (full ? modelFor(adapter).question : question)(model, normParts, allowAud ? (srcInput.sound ?? []) : [], SAMPLE_RATE);
  return srcInput.temperature !== undefined ? { ...built, temperature: srcInput.temperature } : built;
}

export function parseEndpointSpec(spec) {
  if (!spec || typeof spec === 'object') { const obj = spec ?? {}, inf = !obj.adapter && obj.model ? inferAdapterForModel(obj.model) : ''; return inf ? { ...obj, adapter: inf } : obj; }
  const [lhs, adapter = ''] = String(spec).trim().split('@'), [p, s] = [lhs.indexOf('://'), lhs.indexOf('/', lhs.indexOf('://') + 3)];
  const base = p === -1 ? { model: lhs } : s === -1 ? { server: lhs } : { server: lhs.slice(0, s), model: lhs.slice(s + 1) };
  return { ...base, adapter: adapter || inferAdapterForModel(base.model) };
}
export function compilePred(w) {
  if (w == null || typeof w === 'boolean') return () => w !== false;
  if (typeof w === 'function') return (ir, ctx) => Boolean(w(ir, ctx));
  for (const k of Object.keys(w)) if (!ROUTE_PRED_KEYS.has(k)) throw new Error(`Unsupported route predicate "${k}"`);
  const [all, any, not, langs] = [w.all?.map(compilePred), w.any?.map(compilePred), w.not && compilePred(w.not), w.languageIn?.map((l) => l.toLowerCase())];
  const phases = Array.isArray(w.turnPhase) ? w.turnPhase : w.turnPhaseIn ?? (w.turnPhase ? [w.turnPhase] : null);
  return (ir = {}, ctx = {}) => (!all || all.every((f) => f(ir, ctx))) && (!any || any.some((f) => f(ir, ctx))) && (!not || !not(ir, ctx)) && evalTypedPredicate(w, ir, ctx, langs, phases);
}
export const matchFilter = (w, ir, ctx) => compilePred(w)(ir, ctx);

export function leaf(targetIn = {}) {
  const spec = parseEndpointSpec(targetIn);
  return withResolve(async (irIn, ctx = {}) => {
    checkAbort(ctx.signal);
    const effAdapter = effAdapterOf(spec, ctx.defaultModel);
    const [role, caps] = [(ctx.fallbackFrom ? ctx.role : spec.role) || ctx.role || 'planner', leafCapsOf(spec, ctx.defaultModel)];
    const explicitSilent = Boolean(ctx.silent || irIn?.silent || ctx.parts?.silent);
    const silent = explicitSilent || (role !== 'listener' && !caps.audioTranscription && (!hasItem(caps.mediaIn, 'audio') || Boolean(caps.silentWorker || spec.silent) || Boolean(spec.server && ctx.defaultServer && originOf(spec.server) !== originOf(ctx.defaultServer))));
    let ir = (irIn?.coverage === 'access_denied' || ctx?.screen?.coverage === 'access_denied') && irIn && typeof irIn === 'object'
      ? { ...irIn, screenshotUrl: '', extraImages: [], videoFrames: [] } : irIn;
    if (role === 'planner' && silent && !explicitSilent && ir?.sound?.length && (!ir.jobText || ir.jobText === 'what the person says in the recording') && typeof ctx.transcribeForPlanner === 'function') {
      const words = await ctx.transcribeForPlanner(ir, ctx);
      if (words) ir = { ...ir, jobText: words, asSaid: (!ir.asSaid || ir.asSaid === 'what the person says in the recording') ? words : ir.asSaid };
    }
    const transport = ctx.transport || 'http', mediaOpts = { transport };
    const negotiated = role === 'listener' && !explicitSilent ? negotiateRoleMedia(ir, { ...caps, mediaIn: [...caps.mediaIn, 'audio'] }, role, mediaOpts) : negotiateRoleMedia(silent && ir?.sound?.length ? { ...ir, sound: [] } : ir, caps, role, mediaOpts);
    const callSpec = (sp, b, sig = ctx.signal) => (spendBudget(ctx.budget, sig), sp.ask ? sp.ask(b, sig, sp) : (ctx.askTransport ? ctx.askTransport(sp, b, sig, spec.timeoutMs) : askEndpoint(FALLBACK_CLIENTS, ctx, sp, b, sig, spec.timeoutMs)));
    const body = encodeRole(effAdapter, role, negotiated, { ...ctx, transport, role, silent, model: spec.model || ctx.defaultModel, maxTokens: spec.maxTokens });
    if (role === 'listener' && !explicitSilent && ir?.sound?.length && !carriesAudio(body)) {
      throw new Error(`Listener adapter "${effAdapter || 'default'}" cannot accept audio input and no audio-capable fallback is configured`);
    }
    const [t0, raw] = [performance.now(), await callSpec(spec, body)];
    checkAbort(ctx.signal);
    ctx.trace?.({ role, node: spec.name || 'leaf', adapter: effAdapter || 'default', model: body.model || '', ms: Math.round(performance.now() - t0) });
    const clsSrv = spec.classifierServer || ctx.classifierServer || ctx.defaultServer || spec.server;
    const clsSpec = { ...(!clsSrv && spec.ask && { ask: spec.ask }), server: clsSrv, model: spec.classifierModel || ctx.classifierModel || ctx.defaultModel || spec.model };
    const canClassify = !ctx.budget || ctx.budget.calls < ctx.budget.maxCalls;
    const out = await decodeRole(effAdapter, role, raw, negotiated, { ...ctx, transport, role, askClassifier: canClassify ? (b, sig) => callSpec(clsSpec, b, sig) : undefined, classifierModel: clsSpec.model });
    return out?.irKind === 'plan' && out.pixelGrounder === undefined ? { ...out, pixelGrounder: Boolean(caps.pixelGrounder) } : out;
  }, () => spec);
}

export function route(branches = [], fallback) {
  const list = branches.map((b) => ({ ...b, pred: compilePred(b.when) }));
  return withResolve(async (ir, ctx = {}) => {
    for (const br of list) if (br.enabled !== false && br.pred(ir, ctx)) try { return await br.node(ir, ctx); } catch (e) { if (!br.fallbackOnError || ctx.signal?.aborted) throw e; }
    if (!fallback) throw new Error(`No matching route for role "${ctx.role ?? 'unknown'}"`);
    return fallback(ir, ctx);
  }, (ir = {}, ctx = {}, pref = {}) => {
    for (const br of list) if (br.enabled !== false && br.pred(ir, ctx)) return resolveNodeSpec(br.node, ir, ctx, pref);
    return fallback ? resolveNodeSpec(fallback, ir, ctx, pref) : {};
  });
}

export const votePlans = (plans, _errs = [], ir = {}, ctx = {}) => rankCouncilPlans(plans, ir, ctx);

export function parallel(nodes, reducer, opts = {}) {
  const [minQ, early] = [opts.minQuorum ?? 1, opts.earlyExitWhen !== undefined ? opts.earlyExitWhen : (r, ir, ctx) => r?.irKind === 'intent' && r.urgent === true && (r.action === 'stop' || r.action === 'agree_no' || !isConfirmPhase(ir, ctx))];
  return withResolve((ir, ctx = {}) => (checkAbort(ctx.signal), new Promise((resolve, reject) => {
    const [ctrls, ok, errs] = [nodes.map(() => new AbortController()), Array(nodes.length), []];
    let [left, got, done] = [nodes.length, 0, false];
    const [abortAll, onAbort, vals] = [(why) => ctrls.forEach((c) => !c.signal.aborted && c.abort(why)), () => ctrls.forEach((c) => !c.signal.aborted && c.abort(ctx.signal.reason)), () => ok.filter(Boolean).map((x) => x.v)];
    const end = (fn, v) => { if (!done) { done = true; ctx.signal?.removeEventListener('abort', onAbort); fn(v); } };
    const step = () => left === 0 && (got >= minQ ? end(resolve, reducer ? reducer(vals(), errs, ir, ctx) : vals()[0]) : end(reject, new AggregateError(errs, `Quorum failed (${got}/${minQ})`)));
    if (!left) return end(resolve, reducer ? reducer([], [], ir, ctx) : null);
    ctx.signal?.addEventListener('abort', onAbort, { once: true });
    nodes.forEach((n, i) => Promise.resolve().then(() => n(ir, { ...ctx, signal: ctrls[i].signal })).then(
      (r) => !done && (early?.(r, ir, ctx) ? (abortAll('preempted'), (r?.action === 'stop' || r?.action === 'agree_no') && ctx.onUrgentStop?.(r), end(resolve, reducer ? reducer([r], errs, ir, ctx) : r)) : ((ok[i] = { v: r }), (got += 1), (left -= 1), step())),
      (e) => !done && (errs.push(e), ctx.signal?.aborted ? end(reject, e) : ((left -= 1), step())),
    ));
  })), (ir = {}, ctx = {}, pref = {}) => {
    for (const n of nodes) {
      const s = resolveNodeSpec(n, ir, ctx, pref);
      if (s && (pref.wantsTranscribe ? adapterCapabilities(s.adapter).audioTranscription : !adapterCapabilities(s.adapter).audioTranscription)) return s;
    }
    return resolveNodeSpec(nodes[0], ir, ctx, pref);
  });
}

export function pipe(...stages) {
  const list = stages.map((s) => (typeof s === 'function' ? s : { ...s, pred: compilePred(s.when) }));
  return withResolve(async (ir, ctx = {}) => {
    let cur = ir;
    for (const st of list) {
      if ((checkAbort(ctx.signal), typeof st === 'function')) { cur = await st(cur, ctx); continue; }
      if (!st.pred(cur, ctx)) continue;
      const obs = ctx.observation ?? (ir?.irKind === 'observation' ? ir : null);
      const out = await st.node(st.input ? st.input(cur, ctx) : st.role === 'grounder' && obs ? { ...obs, targetQuery: cur?.targetLabel || obs.jobText } : cur, st.role ? { ...ctx, role: st.role } : ctx);
      cur = st.merge ? st.merge(cur, out, ctx) : cur?.irKind === 'plan' && out?.irKind === 'plan' ? refinePlanWithPoint(cur, out, obs?.controls ?? [], obs?.view) : out;
    }
    return cur;
  }, (ir = {}, ctx = {}, pref = {}) => resolveNodeSpec(typeof list[0] === 'function' ? list[0] : list[0]?.node, ir, ctx, pref));
}

export function iterate(spec, opts = {}) {
  const isDebate = Array.isArray(spec) || spec?.mode === 'debate';
  const [maxR, planners] = [Math.max(1, Math.min((isDebate ? opts.maxRounds ?? spec?.maxRounds : spec?.maxRounds ?? opts.maxRounds) ?? 2, 5)), isDebate ? (Array.isArray(spec) ? spec : spec.planners) : null];
  const round = isDebate ? parallel(planners, votePlans, { minQuorum: opts.minQuorum ?? 1, earlyExitWhen: null }) : null;
  const [proposer, critic, reviser, judge, until, cost, limit] = isDebate
    ? [round, null, round, opts.judge ?? spec?.judge, (_v, p) => Boolean(p?.consensus), planners.length, maxR - 1]
    : [spec.proposer, spec.critic, spec.reviser === undefined ? spec.proposer : spec.reviser, null, spec.until ?? ((v) => v?.verdict === 'approve'), 1, maxR];
  return withResolve(async (obs, ctx = {}) => {
    let plan = await proposer(obs, { ...ctx, role: 'planner' });
    const tCtrl = plan?.targetId != null ? (obs?.controls ?? []).find((c) => c && (c.n === plan.targetId || c.id === plan.targetId || c.tag === plan.targetId)) : null;
    const isRisky = ['commit', 'irreversible_commit', 'destructive_delete', 'security_bypass'].includes(plan?.risk) || Boolean(tCtrl && (tCtrl.asks === true || isCommitControl(tCtrl) || isSensitiveControl(tCtrl)));
    const skipCritic = Boolean(ctx?.skipCritic || (obs?.fixes?.gamePlay && obs?.gameState?.active && obs?.gameState?.tempo === 'real_time' && !isRisky));
    let approved = isDebate || !critic || skipCritic;
    for (let r = 0; !skipCritic && r < limit && (!ctx.budget || ctx.budget.calls < ctx.budget.maxCalls); r += 1) {
      const ver = critic ? await critic({ ...obs, proposals: [plan] }, { ...ctx, role: 'verifier' }) : null;
      if (until(ver, plan, r)) { approved = true; break; }
      if (!isDebate && r + 1 >= limit) break;
      if (!reviser || (ctx.budget && ctx.budget.calls + cost > ctx.budget.maxCalls)) break;
      plan = await reviser({ ...obs, proposals: plan?.allProposals ?? [plan], ...(ver && { critiques: [ver] }) }, { ...ctx, role: 'planner' });
    }
    if (!isDebate && critic && !approved) return { ...plan, verifierRejected: true, op: 'wait', blockedReason: 'verifier_rejected' };
    if (!judge || skipCritic) return plan;
    const judged = await judge({ ...obs, proposals: plan?.allProposals ?? [plan] }, { ...ctx, role: 'verifier' });
    return judged?.irKind === 'verify' ? (judged.verdict === 'approve' ? plan : { ...(judged.suggestedPlan ?? plan), verifierRejected: true, op: 'wait', blockedReason: 'verifier_rejected' }) : judged;
  }, (ir = {}, ctx = {}, pref = {}) => resolveNodeSpec(isDebate ? planners?.[0] : spec.proposer, ir, ctx, pref));
}

export function defineRole(name, spec, reg) {
  const parent = spec?.parent || 'planner';
  if (!name || typeof name !== 'string' || (!(parent in PARENTS) && !reg?.custom.has(parent))) throw new Error(`Invalid role "${name}" -> "${parent}"`);
  for (let cur = parent, d = 0; cur; cur = reg?.custom.get(cur)?.parent ?? PARENTS[cur], d += 1) if (cur === name || d > 16) throw new Error(`Role cycle detected involving "${name}"`);
  const entry = { name, parent, priority: spec.priority ?? 0, when: spec.when ?? true, pred: compilePred(spec.when ?? true), node: spec.node, enabled: spec.enabled !== false };
  if (reg) { reg.custom.set(name, entry); reg.compile(); }
  return entry;
}

function compileDesc(d) {
  if (typeof d === 'function') return d;
  if (!d || typeof d === 'string') return leaf(d || {});
  if (d.kind && !Object.hasOwn(NODE_KINDS, d.kind)) throw new Error(`Unknown topology node kind "${d.kind}"`);
  if (d.kind === 'route') return route((d.branches ?? []).map((b) => ({ ...b, node: compileDesc(b.node) })), d.fallback && compileDesc(d.fallback));
  if (d.kind === 'parallel') return parallel((d.nodes ?? []).map(compileDesc), d.reducer === 'listeners' ? reduceListeners : votePlans, d);
  if (d.kind === 'pipe') return pipe(...(d.stages ?? []).map((s) => (s.node ? { ...s, node: compileDesc(s.node) } : compileDesc(s))));
  return d.kind === 'iterate' ? (d.mode === 'debate' || Array.isArray(d.planners) ? iterate((d.planners ?? []).map(compileDesc), { ...d, judge: d.judge && compileDesc(d.judge) }) : iterate({ ...d, proposer: compileDesc(d.proposer), critic: compileDesc(d.critic), reviser: d.reviser && compileDesc(d.reviser) })) : leaf(d);
}

export function parseTopologySpec(raw) {
  if (!raw || typeof raw === 'object') return raw || null;
  const s = String(raw).trim();
  if (!s || s === 'single' || s === 'default') return null;
  if (s.startsWith('{')) return JSON.parse(s, (k, v) => (k === '__proto__' || k === 'constructor' || k === 'prototype' ? undefined : v));
  const sep = s.indexOf(':'), head = sep > 0 ? s.slice(0, sep) : '', rest = sep > 0 ? s.slice(sep + 1) : '';
  if ((head !== 'grounder' && head !== 'split') || !rest) throw new Error(`Invalid topology spec: ${s.slice(0, 60)}`);
  return { roles: { [head === 'grounder' ? 'grounder' : 'planner']: parseEndpointSpec(rest) }, ...(head === 'grounder' && { escalateGrounder: true }) };
}

export function resolveTopology(explicit) {
  if (explicit !== undefined) return parseTopologySpec(explicit);
  let urlTopo = new URLSearchParams(globalThis.location?.search ?? '').get('topology')?.trim() || '';
  if (urlTopo && globalThis.location?.protocol !== 'chrome-extension:') { try { if (collectNonLoopbackTopologyServers(parseTopologySpec(urlTopo)).length) urlTopo = ''; } catch { urlTopo = ''; } }
  const v = urlTopo || globalThis.TOPOLOGY_OVERRIDE || globalThis.document?.getElementById?.('topology-spec')?.value?.trim() || '';
  try { return parseTopologySpec(v || globalThis.localStorage?.getItem?.('vlive.topology') || ''); } catch { return v ? parseTopologySpec(v) : null; }
}

export function createModelGraph(topologyIn = null, env = {}) {
  const [topo, clients, baseNodes, reg, stats] = [parseTopologySpec(topologyIn) ?? {}, new Map(), new Map([['default', env.defaultNode ?? leaf({})]]), { custom: new Map(), compiled: new Map(), compile }, { calls: 0 }];
  const askTransport = (spec, body, signal, timeoutMs) => askEndpoint(clients, env, spec, body, signal, timeoutMs);
  for (const [role, desc] of Object.entries(topo.roles ?? {})) baseNodes.set(role, compileDesc(desc));
  if (topo.escalateGrounder || (topo.roles?.grounder && !topo.roles?.planner?.stages)) {
    const gWhen = (_c, ctx) => Boolean(_c?.needsGrounding && !_c.unreadable && _c.op !== 'wait' && _c.op !== 'invalid' && String(_c.targetLabel ?? '').trim()) && ctx?.observation?.coverage !== 'empty_loading' && ctx?.observation?.coverage !== 'access_denied';
    baseNodes.set('planner', pipe(baseNodes.get('planner') ?? baseNodes.get('default'), { role: 'grounder', when: gWhen, node: (ir, ctx) => run('grounder', ir, ctx) }));
  }
  const under = (r, root) => r === root || (Boolean(r && r !== 'default' && r !== 'speaker' && r !== 'fallback') && under(reg.custom.get(r)?.parent ?? PARENTS[r], root));
  const hasRole = (root) => Object.keys(topo.roles ?? {}).some((k) => under(k, root)) || [...reg.custom.values()].some((r) => r.enabled && under(r.parent, root));
  const hasOwnRole = (name) => Boolean(topo.roles?.[name]) || [...reg.custom.values()].some((r) => r.enabled && (r.name === name || r.parent === name));
  const compileRole = (role) => {
    const [kids, parent] = [[...reg.custom.values()].filter((r) => r.enabled && r.parent === role).sort((a, b) => b.priority - a.priority), reg.custom.get(role)?.parent ?? PARENTS[role]];
    const own = reg.custom.get(role)?.node ?? baseNodes.get(role) ?? (parent ? compileRole(parent) : baseNodes.get('default'));
    return kids.length ? route(kids.map((c) => ({ name: c.name, when: c.when, node: compileRole(c.name) })), own) : own;
  };
  function compile() { reg.compiled.clear(); for (const r of [...Object.keys(PARENTS), ...reg.custom.keys()]) reg.compiled.set(r, compileRole(r)); }
  for (const cr of topo.customRoles ?? []) defineRole(cr.name, { ...cr, node: compileDesc(cr.node) }, reg);
  compile();

  const matchesCustomListener = (ir, ctx) => [...reg.custom.values()].some((r) => {
    if (!r.enabled || !under(r.parent, 'listener')) return false;
    for (let cur = r; cur; cur = reg.custom.get(cur.parent)) if (!cur.enabled || !cur.pred(ir, ctx)) return false;
    return true;
  });
  const checkTurn1Listener = () => {
    if (!topologyIn) return false;
    const [pIr, pCtx] = [asObservation({ turnPhase: 'initial', sound: [new ArrayBuffer(2)], spoken: true }), { role: 'listener', turnPhase: 'initial', isTurn1: true, midJob: false, awaitingConfirm: false }];
    const baseL = topo.roles?.listener;
    return baseL ? (baseL.kind === 'route' ? Boolean((baseL.branches ?? []).some((b) => b.enabled !== false && compilePred(b.when)(pIr, pCtx)) || baseL.fallback) : true) : matchesCustomListener(pIr, pCtx);
  };
  const checkPlannerNeedsTranscript = () => {
    if (!topologyIn || !(hasRole('planner') || Boolean(topo.roles?.default))) return false;
    const pSpec = resolveNodeSpec(reg.compiled.get('planner') ?? reg.compiled.get('default'), asObservation({ sound: [new ArrayBuffer(2)], screenshotUrl: 'data:image/png;base64,AA==' }), { role: 'planner', defaultServer: env.defaultServer });
    if (!pSpec || pSpec.customNode) return false;
    const caps = leafCapsOf(pSpec, env.defaultModel);
    return !caps.audioTranscription && (!hasItem(caps.mediaIn, 'audio') || Boolean(caps.silentWorker || pSpec.silent) || Boolean(pSpec.server && env.defaultServer && originOf(pSpec.server) !== originOf(env.defaultServer)));
  };
  const transcribeForPlanner = async (ir, ctx) => String((await run('listener', asObservation({ sound: ir.sound, language: ir.language, turnPhase: 'initial' }), { ...ctx, role: 'listener', isTurn1: true, midJob: false, transcribeForPlanner: null }))?.transcript ?? '').trim();

  function run(role, ir, ctx = {}) {
    const hasExplicitEnv = Boolean(ctx.hasExplicitEnv || ctx.environment || ir?.environment || ctx.screen?.environment || ir?.envCaps || ctx.envCaps);
    const envCaps = ctx.envCaps ?? ir?.envCaps ?? resolveEnvironmentCapabilities(ctx.environment ?? ir?.environment ?? ctx.screen?.environment ?? null);
    const rCtx = { defaultServer: env.defaultServer, defaultModel: env.defaultModel, askTransport, transcribeForPlanner, trace: env.trace, onUrgentStop: env.onUrgentStop, ...ctx, envCaps, hasExplicitEnv, isDefaultWebEnv: !hasExplicitEnv, role, budget: ctx.budget ?? { calls: 0, maxCalls: topo.maxCalls ?? 12 }, observation: ir?.irKind === 'observation' ? ir : ctx.observation };
    const revoked = ir?.coverage === 'access_denied' || ctx.screen?.coverage === 'access_denied' || (ir?.capturePermissionEpoch !== undefined && ctx.screen && ir.capturePermissionEpoch !== syncPermissionEpoch(ctx.screen));
    if ((role === 'planner' || role === 'grounder' || role === 'strategist') && revoked) {
      return Promise.resolve({ irKind: 'plan', op: 'wait', do: 'wait', noMutationRequired: true, verificationStatus: VERIFICATION_STATUS.UNKNOWN, blockedReason: 'nothing was done: coverage_access_denied', why: '' });
    }
    const targetNode = reg.compiled.get(role) ?? reg.compiled.get('default');
    const reqMod = { wantsAudioIn: Boolean(!ir?.silent && !rCtx.silent && ir?.sound?.length && role === 'listener'), wantsAudioOut: Boolean(role === 'speaker' && (ir?.mode === 'tts' || rCtx.wantsAudioOut)) };
    const targetSpec = resolveNodeSpec(targetNode, ir, rCtx);
    if (!supportsModalities(targetSpec, reqMod) && hasOwnRole('fallback')) {
      const fbNode = reg.compiled.get('fallback');
      if (fbNode && supportsModalities(resolveNodeSpec(fbNode, ir, rCtx), reqMod)) {
        return Promise.resolve(fbNode(ir, { ...rCtx, role, fallbackFrom: targetSpec })).then((out) => verifyRoleOutput(role, out));
      }
    }
    return Promise.resolve(targetNode(ir, rCtx)).then((out) => verifyRoleOutput(role, out));
  }

  const planToStep = (plan, obs, c = {}) => planToJobStep(plan, obs, {
    coordinateTransform: obs?.coordinateTransform ?? obs?.coordTransform, frameObsId: obs?.frameObsId,
    allowNativeWait: c?.allowNativeWait, supportedOps: c?.supportedOps, envCaps: c?.envCaps ?? obs?.envCaps,
    hasExplicitEnv: Boolean(c?.hasExplicitEnv || obs?.environment || obs?.envCaps || c?.environment || c?.screen?.environment),
    fixes: obs?.fixes ?? c?.fixes, screen: c?.screen, task: c?.task,
  });

  async function askRaw(rawIn, signal, opts = {}) {
    const [curEpoch, capEpoch] = [opts?.screen ? syncPermissionEpoch(opts.screen) : undefined, rawIn?.capturePermissionEpoch ?? rawIn?.ir?.capturePermissionEpoch ?? opts?.ir?.capturePermissionEpoch];
    if (opts?.screen?.coverage === 'access_denied' || opts?.ir?.coverage === 'access_denied' || rawIn?.ir?.coverage === 'access_denied' || (capEpoch !== undefined && curEpoch !== undefined && capEpoch !== curEpoch)) {
      return opts?.mode === 'answer' ? { kind: 'unclear', error: 'coverage_access_denied' } : opts?.mode === 'complete' ? { cut: false, text: '', sound: undefined } : rawIn?.directPlan ? { do: 'wait', blockedReason: 'nothing was done: coverage_access_denied' } : '{"do":"wait"}';
    }
    const bodyOrParts = rawIn;
    const budget = opts.budget ?? bodyOrParts?.budget ?? { calls: 0, maxCalls: topo.maxCalls ?? 12 };
    spendBudget(budget, signal);
    stats.calls += 1;
    const [mode, role, t0] = [opts.mode || 'ask', classifyRawRole(bodyOrParts, opts), performance.now()];
    if (opts.preferWorkerFallback && !hasOwnRole(role) && !hasOwnRole('default') && typeof opts.fallback === 'function') {
      const out = await opts.fallback(bodyOrParts, signal, opts.timeoutMs ?? GRAPH_TIMEOUT_MS);
      env.trace?.({ role, node: 'worker_fallback', adapter: 'default', model: env.defaultModel || '', ms: Math.round(performance.now() - t0) });
      return out;
    }
    const wantsTranscribe = mode === 'transcribe' || Boolean(bodyOrParts?.transcribeWav);
    const wantsAudioOut = hasItem(bodyOrParts?.modalities, 'audio');
    const wantsAudioIn = wantsTranscribe || (Array.isArray(bodyOrParts?.messages) ? bodyOrParts.messages.some((m) => Array.isArray(m?.content) && m.content.some((c) => c?.type === 'input_audio')) : Boolean(!bodyOrParts?.silent && bodyOrParts?.sound?.length));
    const rCtx = { defaultServer: env.defaultServer, defaultModel: env.defaultModel, role, parts: Array.isArray(bodyOrParts?.messages) ? null : bodyOrParts, screen: opts.screen };
    let [traceNode, spec] = [role, resolveNodeSpec(reg.compiled.get(role) ?? reg.compiled.get('default'), opts.ir ?? bodyOrParts?.ir ?? {}, rCtx, { wantsTranscribe }) ?? {}];
    if (role === 'speaker' && !hasOwnRole('speaker') && !spec.customNode && (adapterCapabilities(spec.adapter).audioTranscription || adapterCapabilities(spec.adapter).silentWorker)) {
      spec = resolveNodeSpec(reg.compiled.get('default'), opts.ir ?? {}, rCtx, {}) ?? {};
    }
    if (!spec.customNode && !supportsModalities(spec, { wantsAudioIn, wantsAudioOut })) {
      for (const alt of [hasOwnRole('fallback') ? 'fallback' : '', 'default'].filter(Boolean)) {
        const altSpec = resolveNodeSpec(reg.compiled.get(alt), opts.ir ?? {}, rCtx, { wantsTranscribe }) ?? {};
        if ((altSpec.customNode || altSpec.ask || altSpec.server || env.defaultServer) && supportsModalities(altSpec, { wantsAudioIn, wantsAudioOut })) {
          [traceNode, spec] = [spec.name || alt, altSpec]; break;
        }
      }
    }
    if (!wantsTranscribe && !spec.customNode && adapterCapabilities(spec.adapter).audioTranscription) {
      const clsSrv = spec.classifierServer || env.defaultServer;
      if (clsSrv || (!spec.ask && spec.server) || typeof opts.fallback === 'function') {
        spec = { ...spec, adapter: '', ask: clsSrv ? undefined : (typeof opts.fallback === 'function' ? undefined : spec.ask), server: clsSrv || (typeof opts.fallback === 'function' ? '' : spec.server), model: spec.classifierModel || env.defaultModel || spec.model };
      }
    }
    const resolvedModel = spec.model || (Array.isArray(bodyOrParts?.messages) ? bodyOrParts.model : '') || env.defaultModel || '';
    const effAdapter = effAdapterOf(spec, resolvedModel);
    const [caps, askFn] = [leafCapsOf(spec, resolvedModel), spec.ask ?? spec.customNode];
    const timeoutMs = opts.timeoutMs ?? bodyOrParts?.patience ?? spec.timeoutMs ?? GRAPH_TIMEOUT_MS;
    const hasEndpoint = Boolean(askFn || spec.server || env.defaultServer);
    let out;
    if (!hasEndpoint && typeof opts.fallback === 'function') out = await opts.fallback(bodyOrParts, signal, timeoutMs);
    else if (typeof askFn === 'function') {
      const q = opts.question;
      const reqBody = mode === 'answer' ? requestQuestion(q, resolvedModel, opts.said, SAMPLE_RATE, opts.about)
        : mode === 'transcribe' ? { ...bodyOrParts, model: resolvedModel, transcribeWav: opts.wavBuffer } : buildRawBody(bodyOrParts, resolvedModel, effAdapter, caps);
      const raw = await askFn(reqBody, signal, spec);
      if (mode === 'answer') {
        const choice = typeof raw === 'object' && raw ? (raw.choices?.[0] ?? (raw.message ? raw : { message: { content: String(raw.text ?? '') } })) : { message: { content: String(raw ?? '') } };
        out = { ...(opts.parse ?? ((t) => parseRequest(q, t)))(replyText(choice.message)), ...(q?.leads && { leads: leadsOf(q, choice.logprobs) }) };
      } else if (mode === 'complete') {
        const choices = Array.isArray(raw?.choices) ? raw.choices : null, msgs = choices ? choices.map((c) => c.message).filter(Boolean) : [];
        out = typeof raw === 'object' && raw && ('text' in raw || 'sound' in raw) ? { cut: Boolean(raw.cut), text: String(raw.text ?? ''), sound: raw.sound }
          : choices ? { cut: choices.some((c) => c.finish_reason === 'length'), text: String(msgs.find((m) => m.content)?.content ?? '').trim(), sound: msgs.find((m) => m.audio)?.audio?.data }
            : { cut: false, text: String(raw ?? '').trim(), sound: undefined };
      } else out = typeof raw === 'string' ? raw : String((raw?.choices?.[0]?.message ? replyText(raw.choices[0].message) : undefined) ?? raw?.text ?? '');
    } else {
      const qClient = getEndpointClient(clients, env, spec, resolvedModel);
      out = mode === 'answer' ? await qClient.answer(opts.question, opts.said, signal, opts.parse, opts.about)
        : mode === 'complete' ? await qClient.complete(buildRawBody(bodyOrParts, resolvedModel, effAdapter, caps), signal, timeoutMs)
          : mode === 'transcribe' ? await qClient.transcribe(opts.wavBuffer, { ...bodyOrParts, model: resolvedModel }, signal, timeoutMs)
            : await qClient.ask(buildRawBody(bodyOrParts, resolvedModel, effAdapter, caps), signal, timeoutMs);
    }
    checkAbort(signal);
    env.trace?.({ role, node: spec.name || traceNode, adapter: effAdapter || 'default', model: resolvedModel, ms: Math.round(performance.now() - t0) });
    return out;
  }

  function guardEmptyOrNoAxSurface(obs, rCtx) {
    const epochBad = obs.capturePermissionEpoch !== undefined && rCtx?.screen && obs.capturePermissionEpoch !== syncPermissionEpoch(rCtx.screen);
    if (epochBad || obs.coverage === 'access_denied' || (obs.coverage === 'empty_loading' && !(obs.controls ?? []).length)) return { do: 'wait', noMutationRequired: true, verificationStatus: VERIFICATION_STATUS.UNKNOWN, blockedReason: `nothing was done: coverage_${epochBad ? 'access_denied' : obs.coverage}`, why: '' };
    if (!String(obs.jobText ?? '').trim() && (rCtx?.silent || !obs.sound?.length)) return { do: 'wait', noMutationRequired: true, verificationStatus: VERIFICATION_STATUS.UNKNOWN, blockedReason: 'nothing was done: empty_job_text', why: '' };
    if (!rCtx.envCaps.hasAccessibilityTree) {
      const gRole = hasOwnRole('grounder') ? 'grounder' : 'planner';
      const check = canUsePixelGrounding(obs, rCtx.envCaps, leafCapsOf(resolveNodeSpec(reg.compiled.get(gRole) ?? reg.compiled.get('default'), obs, { ...rCtx, role: gRole })));
      if (!check.ok) return { do: 'wait', noMutationRequired: true, verificationStatus: check.status, blockedReason: `nothing was done: ${check.reason}`, why: '' };
    }
    return null;
  }

  async function runPlannerObs(obs, parts, txts, signal, screen) {
    const hasExplicitEnv = Boolean(obs.environment || obs.envCaps || screen?.environment);
    const envCaps = obs.envCaps ?? resolveEnvironmentCapabilities(obs.environment ?? screen?.environment ?? null);
    const pCtx = {
      defaultServer: env.defaultServer, defaultModel: env.defaultModel, askTransport, transcribeForPlanner, trace: env.trace, onUrgentStop: env.onUrgentStop,
      signal, formattedMoment: txts || undefined, instructions: parts?.instructions, begins: parts?.begins, silent: Boolean(parts?.silent || obs.silent),
      conciseAction: Boolean(parts?.conciseAction), screen, envCaps, hasExplicitEnv, isDefaultWebEnv: !hasExplicitEnv,
      executionGraph: obs.executionGraph, role: 'planner', budget: parts?.budget ?? { calls: 0, maxCalls: topo.maxCalls ?? 12 }, observation: obs,
    };
    const pCaps = leafCapsOf(resolveNodeSpec(reg.compiled.get('planner') ?? reg.compiled.get('default'), obs, pCtx));
    const blockedStep = guardEmptyOrNoAxSurface(obs, pCtx);
    if (blockedStep) return parts?.returnPlan ? { op: 'wait', irKind: 'plan', ...blockedStep } : parts?.directPlan ? blockedStep : JSON.stringify({ do: 'wait' });
    const openedTab = (obs.past ?? []).some((s) => s?.do === 'open_tab' || s?.do === 'switch_tab' || s?.op === 'open_tab' || s?.op === 'switch_tab') || Boolean(obs.executionGraph?.decisions?.().some((d) => d.verdict === 'authorized' && (d.operation?.actionKind === 'open_tab' || d.operation?.actionKind === 'switch_tab')));
    const surf = ((obs.fixes?.multiTab && isOpSupported('open_tab', obs, pCtx)) || txts.includes('"open_tab"')) && Boolean(pCaps?.pixelGrounder && !pCaps?.actionFirst && env.defaultServer) && !openedTab;
    const plan = surf ? await baseNodes.get('default')(obs, pCtx) : await run('planner', obs, pCtx);
    const finalPlan = surf && plan?.needsGrounding ? refinePlanWithPoint(plan, await run('planner', { ...obs, targetQuery: plan.targetLabel || obs.jobText }, { ...pCtx, role: 'grounder' }), obs.controls, obs.view) : plan;
    return parts?.returnPlan ? finalPlan : parts?.directPlan ? planToStep(finalPlan, obs, pCtx) : planToWireText(finalPlan, obs.controls);
  }

  async function askParts(parts, signal, screen, fallback, extraOpts = {}) {
    if (screen && typeof screen === 'object') screen.__mgListenerActive = checkTurn1Listener();
    if (parts?.response_format) return askRaw(parts, signal, { screen, fallback: fallback && ((p, sig) => fallback(p, sig)) });
    const [all, beg, frm] = [[...(parts?.before ?? []), ...(parts?.after ?? [])], String(parts?.begins ?? ''), String(parts?.form ?? '')];
    const [imgs, txts] = [all.filter((c) => c?.type === 'image_url').map((c) => c.image_url?.url).filter(Boolean), all.filter((c) => c?.type === 'text').map((c) => c.text).join('\n')];
    const [isJobMerge, isSpeakerBeg] = [beg.split(':')[0] === 'The job is now', beg.split(' ').slice(0, 2).join(' ') === 'The speaker'];
    const phase = parts?.turnPhase || ((frm === 'yes' || frm.includes('"yes"')) ? 'confirm' : (isSpeakerBeg || frm.includes('stop_request') || (Boolean(parts?.before?.length) && !isJobMerge)) ? 'mid_job' : 'initial');
    const [mid, controls, cells] = [phase !== 'initial', Array.isArray(screen?.controls) ? screen.controls : [], Array.isArray(screen?.cells) ? screen.cells : []];
    const screenOps = typeof screen?.supportedOps === 'function' ? screen.supportedOps() : (typeof screen?.task?.supportedOps === 'function' ? screen.task.supportedOps() : null);
    if (!parts?.ir && !parts?.silent && parts?.sound?.length && !imgs.length && (hasRole('listener') || Boolean(topo.roles?.default))) {
      const [lObs, lCtx] = [asObservation({ sound: parts.sound, jobText: txts, turnPhase: phase }), { signal, midJob: mid, turnPhase: phase, awaitingConfirm: phase === 'confirm', isTurn1: !mid, parts }];
      if (Boolean(topo.roles?.listener || topo.roles?.default) || matchesCustomListener(lObs, lCtx)) {
        const intent = await run('listener', lObs, lCtx);
        const [lSpec, tr] = [resolveNodeSpec(reg.compiled.get('listener') ?? reg.compiled.get('default'), lObs, { ...lCtx, role: 'listener' }, { wantsTranscribe: true }), String(intent?.transcript ?? '').trim()];
        if (Array.isArray(parts.sound)) Object.defineProperties(parts.sound, { __mgAction: { value: intent?.action || '', configurable: true }, __mgTurnIntent: { value: intent?.turnIntent || null, configurable: true }, ...(tr && { __mgTranscript: { value: tr, configurable: true } }) });
        if (isJobMerge && tr && (leafCapsOf(lSpec, env.defaultModel).audioTranscription || intent?.turnIntent !== undefined)) {
          return askRaw({ ...parts, silent: true, sound: [], before: [{ type: 'text', text: `${txts} "${tr}"` }], after: [] }, signal, { screen, fallback: fallback && ((p, sig) => fallback(p, sig)), ...extraOpts });
        }
        return intentToWireText(intent, parts);
      }
    }
    if (parts?.ir && (parts.graphRole === 'planner' || !parts.graphRole)) {
      if (!(hasRole('planner') || Boolean(topo.roles?.default))) return askRaw(parts, signal, { role: 'planner', screen, fallback: fallback && ((p, sig) => fallback(p, sig)), ...extraOpts });
      const obs = hydrateObs({ ...parts.ir, ...(parts.silent && { silent: true, sound: [] }), controls: parts.ir.controls ?? controls, cells: parts.ir.cells ?? cells, ...(screenOps && !parts.ir.supportedOps && { supportedOps: screenOps }) }, screen, extraOpts);
      return runPlannerObs(obs, parts, txts, signal, screen);
    }
    if (!parts?.ir && imgs.length && (hasRole('planner') || Boolean(topo.roles?.default)) && Array.isArray(parts?.after) && !parts?.form && txts.split('\n').some((l) => l.split(': ')[0] === 'The job') && txts.split('\n').some((l) => { const h = l.split(':')[0]; return h === 'What can be seen' || h === 'What can be seen now' || h === 'Steps so far'; })) {
      const obs = hydrateObs({ jobText: extractLegacyJobText(txts), ...(parts.asSaid && { asSaid: parts.asSaid }), silent: Boolean(parts.silent), sound: parts.silent ? [] : (parts.sound ?? []), screenshotUrl: imgs[0] ?? '', extraImages: imgs.slice(1), ...(Array.isArray(parts.videoFrames) && parts.videoFrames.length && { videoFrames: parts.videoFrames }), controls, cells, past: parts.past ?? [], hints: parts.hints ?? [], ...(screenOps && { supportedOps: screenOps }) }, screen, extraOpts);
      return runPlannerObs(obs, parts, txts, signal, screen);
    }
    return askRaw(parts, signal, { screen, fallback: fallback && ((p, sig) => fallback(p, sig)), ...extraOpts });
  }

  return {
    isActive: Boolean(topologyIn && (Object.keys(topo.roles ?? {}).length || (topo.customRoles ?? []).length)),
    get hasTurn1Listener() { return checkTurn1Listener(); },
    get plannerRequiresTranscript() { return checkPlannerNeedsTranscript(); },
    hasOwnRole, stats, run, askRaw, askParts, planToStep,
    scheduleHint: (o = {}) => {
      const [scr, startEp] = [o?.screen ?? o?.ctx?.screen, o?.ir?.capturePermissionEpoch ?? (o?.screen ? syncPermissionEpoch(o.screen) : undefined)];
      const okEp = () => o?.ir?.coverage !== 'access_denied' && scr?.coverage !== 'access_denied' && (startEp === undefined || !scr || syncPermissionEpoch(scr) === startEp);
      if (!okEp()) return Promise.resolve('');
      const rawNode = o.node ?? ((hasOwnRole('strategist') || hasRole('planner') || Boolean(topo.roles?.default)) ? (ir, c) => run(hasOwnRole('strategist') ? 'strategist' : 'planner', hydrateObs(ir, c?.screen ?? scr, c), { ...c, screen: c?.screen ?? scr, skipCritic: true }) : null);
      return scheduleStrategistHint({ ...o, node: rawNode ? async (ir, c) => { if (!okEp()) return ''; const res = await rawNode(ir, c); return okEp() ? res : ''; } : null, onHint: o.onHint && ((txt, gen) => { if (okEp()) o.onHint(txt, gen); }) });
    },
    defineRole: (n, s) => defineRole(n, { ...s, node: compileDesc(s.node) }, reg),
    setRoleEnabled: (n, on) => { const r = reg.custom.get(n); if (r) { r.enabled = Boolean(on); compile(); } },
    connectDefault: (url) => { env.defaultServer = typeof url === 'string' ? url : url?.href ?? ''; },
    planJobStep: async (f, c = {}) => {
      const [hasExplicitEnv, envCaps] = [Boolean(f?.environment || f?.envCaps || c?.environment || c?.envCaps || c?.screen?.environment), c.envCaps ?? f?.envCaps ?? resolveEnvironmentCapabilities(c.environment ?? f?.environment ?? c.screen?.environment ?? null)];
      const o = hydrateObs(f, c.screen, { ...c, envCaps });
      return guardEmptyOrNoAxSurface(o, { ...c, envCaps, hasExplicitEnv }) ?? planToStep(await run('planner', o, { ...c, envCaps, hasExplicitEnv }), o, { ...c, envCaps, hasExplicitEnv });
    },
  };
}
export { createModelGraph as createSessionGraph };
