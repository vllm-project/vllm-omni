// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createHash, randomBytes } from 'node:crypto';
import { request } from 'node:http';
import { isIP } from 'node:net';
import { buildGameCdpPlan, createCdpInputTracker } from '../../../apps/vlive/web/tasks/job/game_input_cdp.mjs';
import { validateHostGameKey } from '../../../apps/vlive/web/lib/surface_driver.mjs';
import { normalizeIdentityText } from '../../../apps/vlive/web/lib/identity_scope.mjs';
import { actionsAreConsensusEqual } from '../../../apps/vlive/web/models/verifier_envelope.mjs';
import { isUniformLuma } from '../../../apps/vlive/web/lib/luma.mjs';
import { sha256Hex } from './gameplay_live_proxy.mjs';

const sleep = ms => new Promise(resolve => setTimeout(resolve, ms));
const check = (ok, message) => { if (!ok) throw new Error(message); };
function local(address, discovery = false) {
  const u = new URL(address), h = u.hostname;
  check(!u.username && !u.password && !u.hash && (h === 'localhost' || h === '[::1]' || isIP(h) === 4 && h.startsWith('127.')) &&
    (discovery ? ['http:', 'https:'].includes(u.protocol) && u.href === u.origin + '/' : u.protocol === 'ws:'), 'Expected a loopback endpoint');
  return u;
}
async function within(task, ms, signal) {
  const wait = Promise.withResolvers(), cancel = () => wait.reject(signal.reason);
  const timer = setTimeout(() => wait.reject(new Error('Operation timed out')), ms);
  signal?.addEventListener('abort', cancel, { once: true });
  if (signal?.aborted) cancel();
  try { return await Promise.race([task, wait.promise]); }
  finally { clearTimeout(timer); signal?.removeEventListener('abort', cancel); }
}

export async function discoverCdpPageWsUrl({ cdpHttpOrigin = 'http://127.0.0.1:9222', timeoutMs = 3000, fetchFn = fetch } = {}) {
  const origin = local(cdpHttpOrigin, true).origin, signal = AbortSignal.timeout(timeoutMs);
  const read = async (route, method) => {
    const res = await fetchFn(origin + route, { method, signal, redirect: 'error' });
    check(res.ok, 'CDP discovery failed');
    return res.json();
  };
  const pages = await within(read('/json/list', 'GET'), timeoutMs, signal);
  const target = pages.find(v => v.type === 'page' && v.webSocketDebuggerUrl) ?? await within(read('/json/new', 'PUT'), timeoutMs, signal);
  check(target.type === 'page', 'No CDP page');
  return local(target.webSocketDebuggerUrl).href;
}

// The upgrade yields a TCP socket. Preserve partial frames across reads, including the initial upgrade tail.
async function channel(address, ms, message, failed) {
  const url = local(address), nonce = randomBytes(16).toString('base64'), ready = Promise.withResolvers();
  const req = request('http://' + url.host + url.pathname + url.search, { agent: false, headers: {
    Connection: 'Upgrade', Upgrade: 'websocket', 'Sec-WebSocket-Key': nonce, 'Sec-WebSocket-Version': 13 } });
  req.on('error', ready.reject).on('response', r => { r.destroy(); ready.reject(new Error('WebSocket upgrade failed')); });
  req.on('upgrade', (r, socket, tail) => ready.resolve({ r, socket, tail })).end();
  const { r, socket, tail } = await within(ready.promise, ms).catch(e => { req.destroy(); throw e; });
  const expected = createHash('sha1').update(nonce + '258EAFA5-E914-47DA-95CA-C5AB0DC85B11').digest('base64');
  const closed = Promise.withResolvers();
  socket.on('error', failed).on('close', () => { closed.resolve(); failed(new Error('WebSocket closed')); });
  if (r.statusCode !== 101 || r.headers['sec-websocket-extensions'] || r.headers['sec-websocket-protocol'] ||
      r.headers['sec-websocket-accept'] !== expected || r.headers.upgrade?.toLowerCase() !== 'websocket') {
    socket.destroy(); throw new Error('Invalid WebSocket handshake');
  }
  let buffer = tail, pieces = [], size = 0, ending = false;
  function frame(op, body) {
    const n = body.length, more = n < 126 ? 0 : n < 65536 ? 2 : 8, bytes = Buffer.alloc(6 + more + n);
    bytes[0] = 128 | op; bytes[1] = 128 | (more ? more === 2 ? 126 : 127 : n);
    if (more === 2) bytes.writeUInt16BE(n, 2);
    if (more === 8) bytes.writeBigUInt64BE(BigInt(n), 2);
    const mask = randomBytes(4); mask.copy(bytes, 2 + more);
    for (let i = 0; i < n; i++) bytes[i + 6 + more] = body[i] ^ mask[i % 4];
    return bytes;
  }
  function end(body) { if (!ending && socket.writable) socket.end(frame(8, body)); ending = true; }
  function drain(chunk) {
    if (chunk) buffer = buffer.length ? Buffer.concat([buffer, chunk]) : chunk;
    try {
      while (!ending && buffer.length >= 2) {
        const [a, b] = buffer, op = a & 15, fin = a & 128, start = b < 126 ? 2 : b === 126 ? 4 : 10;
        check(!(a & 112) && b < 128 && [0, 1, 2, 8, 9, 10].includes(op), 'Invalid WebSocket frame');
        if (buffer.length < start) return;
        const n = start === 2 ? b : start === 4 ? buffer.readUInt16BE(2) : Number(buffer.readBigUInt64BE(2));
        check((b !== 126 || n >= 126) && (b !== 127 || n >= 65536) && !(op === 8 && n === 1), 'Invalid frame length');
        check(op >= 8 ? fin && n <= 125 : size + n <= 33554432 && (op === 0) === !!pieces.length, 'Invalid continuation');
        if (buffer.length < start + n) return;
        const data = buffer.subarray(start, start + n); buffer = buffer.subarray(start + n);
        if (op === 8) return end(data);
        if (op === 9) socket.write(frame(10, data));
        if (op >= 8) continue;
        pieces.push(data); size += n; if (!fin) continue;
        message(JSON.parse(new TextDecoder('utf-8', { fatal: true }).decode(Buffer.concat(pieces))));
        pieces = []; size = 0;
      }
    } catch (e) { failed(e); socket.destroy(); }
  }
  socket.on('data', drain); drain();
  return {
    send(obj) { check(!ending && socket.writable, 'WebSocket closed'); socket.write(frame(1, Buffer.from(JSON.stringify(obj)))); },
    async close() { end(Buffer.from([3, 232])); const timer = setTimeout(() => socket.destroy(), 250); await closed.promise; clearTimeout(timer); },
  };
}

export async function connectRawCdpSession({ cdpWsUrl, timeoutMs = 5000 }) {
  const calls = new Map(); let serial = 0;
  const ws = await channel(cdpWsUrl, timeoutMs, ({ id, result, error }) => {
    const p = calls.get(id);
    if (p) error ? p.reject(new Error(error.message)) : p.resolve(result);
  }, e => { for (const p of calls.values()) p.reject(e); });
  async function sendCdp(method, params = {}) {
    const id = ++serial, p = Promise.withResolvers(); calls.set(id, p);
    try { ws.send({ id, method, params }); return await within(p.promise, timeoutMs); }
    finally { calls.delete(id); }
  }
  async function evaluateJson(expression) {
    const reply = await sendCdp('Runtime.evaluate', { expression, returnByValue: true, awaitPromise: true });
    check(!reply.exceptionDetails, 'Page evaluation failed');
    return reply.result.value;
  }
  async function navigate(url) {
    const reply = await sendCdp('Page.navigate', { url });
    check(!reply.errorText, 'Navigation failed');
    const until = performance.now() + timeoutMs;
    do {
      const result = await evaluateJson("document.readyState === 'complete'").catch(() => false);
      if (result === true || result === 'complete') return;
      await sleep(20);
    } while (performance.now() < until);
    throw new Error('Navigation timed out');
  }
  async function captureScreenshot({ format = 'png' } = {}) {
    const { data } = await sendCdp('Page.captureScreenshot', { format });
    check(data, 'Empty screenshot');
    return 'data:image/' + format + ';base64,' + data;
  }
  try { await Promise.all([sendCdp('Page.enable'), sendCdp('Runtime.enable')]); } catch (e) { await ws.close(); throw e; }
  return { sendCdp, navigate, evaluateJson, captureScreenshot, close: ws.close };
}

const preset = (file, urlQuery, game, state, extra) => Object.freeze({ htmlPath: 'tests/apps/fixtures/' + file + '.html',
  urlQuery, game, stateExpr: 'window.' + state + ' && window.' + state + '()', ...extra });
export const ARENA_PRESETS = Object.freeze({
  '2048': preset('playable_arcade_showcase', '?mode=2048', '2048 Grid', '__vliveShowcaseState', { modeBootSelector: 'grid' }),
  cards: preset('card_and_strategy_showcase', '', 'Card & Strategy', '__vliveCardStrategyState'),
  tactical: preset('tactical_skillshot_arena', '?speed=normal', 'Skillshot Arena', '__vliveTacticalState'),
});
const controlsExpr = `Array.from(document.querySelectorAll('button,a,input,select,textarea,canvas,[role],[contenteditable],[data-risk],[data-asks],[data-price-amount],'+
  '[data-is-personal],[data-is-purchase],[data-is-destructive],[data-requires-confirmation],[data-is-privilege-escalation]'),(e,i)=>{
  const {x,y,width:w,height:h}=e.getBoundingClientRect(), d=e.dataset, flag=k=>e[k]===true || ['true','1',''].includes(d[k]);
  return {id:e.id,n:i+1,tag:d.tag,kind:e.role||e.localName,name:e.getAttribute('aria-label')||e.innerText,of:d.of,
    x:x+w/2,y:y+h/2,w,h,type:e.type,isEditable:e.isContentEditable||['input','textarea'].includes(e.localName),
    focused:e===document.activeElement,disabled:e.disabled,asks:flag('asks')||flag('requiresConfirmation'),
    isPurchase:flag('isPurchase'),isDestructive:flag('isDestructive'),isPrivilegeEscalation:flag('isPrivilegeEscalation'),
    isPersonal:flag('isPersonal')||e.type==='password',priceAmount:e.priceAmount??d.priceAmount,risk:e.risk??d.risk}
}).filter(c=>c.w&&c.h||c.focused)`;
const parse = x => typeof x === 'string' ? JSON.parse(x) : x;
function actions(value) {
  const v = parse(value), a = parse(v?.tool_calls ?? v?.function?.arguments ?? v?.arguments ?? v?.content ?? v);
  check(!v?.function || v.function.name === 'act', 'Unknown tool');
  const steps = a?.tool_calls ?? a?.steps ?? a?.actions ?? a?.burst ?? a;
  check(steps && (!Array.isArray(steps) || steps.length), 'Empty proposal');
  if (Array.isArray(steps)) return typeof steps[0] === 'object' ? steps.flatMap(actions) : [{ point: steps }];
  return [steps?.action ?? steps];
}
async function chat(ctx, model, text, images, signal) {
  const content = [{ type: 'text', text }, ...images.map(url => ({ type: 'image_url', image_url: { url } }))];
  const res = await fetch(local(ctx.proxyOrigin, true).origin + '/v1/chat/completions', { method: 'POST', redirect: 'error', signal,
    headers: { 'content-type': 'application/json', 'accept-encoding': 'identity' },
    body: JSON.stringify({ model, stream: false, messages: [{ role: 'user', content }] }) });
  check(res.ok, 'Model request failed: ' + res.status);
  return actions((await res.json()).choices[0].message);
}
async function realtime(ctx, model, instructions, ms) {
  const seen = new Set(), audio = Buffer.alloc(32000).toString('base64'); let pending, pace, soon, native = false, failure;
  const stop = () => { clearInterval(pace); clearTimeout(soon); pace = soon = null; };
  const tick = () => { if (pending) try { ws.send({ type: 'input_audio_buffer.append', audio }); } catch {} };
  const fail = e => { failure = e; stop(); pending?.reject(e); pending = null; };
  const ws = await channel(ctx.wsProxyUrl, ms, e => {
    if (e.type === 'error') return fail(new Error('Realtime error'));
    if (e.type === 'session.created' && e.session?.capabilities) { native = true; clearInterval(pace); pace = null; }
    const c = e.type === 'response.output_item.done' && e.item?.type === 'function_call' ? e.item : e.type === 'response.function_call_arguments.done' ? e : null;
    if (c?.name === 'act' && pending && typeof c.call_id === 'string' && c.call_id && !seen.has(c.call_id)) { seen.add(c.call_id); stop(); pending.resolve(c); pending = null; }
    else if (pending && ['response.listen', 'response.done'].includes(e.type) && !soon) soon = setTimeout(() => { soon = null; tick(); }, 20);
  }, fail);
  const s = { type: 'string' }, n = { type: 'number' }, p = { type: 'array', items: n }, tool = { type: 'function', name: 'act', parameters: {
    type: 'object', required: ['do'], properties: { do: s, key: s, k: s, on: s, button: s, btn: s, text: s, x: n, y: n, holdMs: n, ms: n, from: p, to: p }, additionalProperties: true } };
  ws.send({ type: 'session.update', session: { model, modalities: ['text'], instructions, tools: [tool], input_audio_format: 'pcm16', sample_rate_hz: 16000, extra_body: { auto_response: true } } });
  return { ...ws, async close() { stop(); try { ws.send({ type: 'session.close' }); } catch {} return ws.close(); }, async ask(image, signal) {
    if (failure) throw failure;
    const raw = image.startsWith('data:') ? image.slice(image.indexOf(',') + 1) : image;
    pending = Promise.withResolvers(); ws.send({ type: 'input_audio_buffer.append', video_frames: [raw], audio }); if (!native) pace = setInterval(tick, 1000);
    try { return await within(pending.promise, ms, signal); } finally { pending = null; stop(); }
  } };
}

const point = a => a.point ?? a.from ?? [a.x, a.y];
const agrees = (a, pair) => [a.x, a.y].every((v, i) => v == null || v === pair[i]);
const label = a => a.targetLabel ?? a.label ?? a.target;
const covers = (c, [x, y]) => Math.abs(c.x - x) <= (c.w ?? 0) * .5 && Math.abs(c.y - y) <= (c.h ?? 0) * .5;
const norm = v => normalizeIdentityText(v).toLowerCase();
async function prepare(raw, rows, boot, opts, arena, observed) {
  const a = { ...raw, key: raw.key ?? raw.k, button: raw.button ?? raw.btn, holdMs: raw.holdMs ?? raw.ms };
  const typing = ['type','dictate'].includes(a.do), denied = { action: typing ? { ...a, text: '[REDACTED]' } : a, authorizedVerdict: 'refused' };
  const ids = [a.targetId, a.elementId, a.localControlId].filter(v => v != null), on = ids[0] ?? a.on;
  if (!actionsAreConsensusEqual(a, a) || !Array.isArray(point(a)) || a.toOn != null || new Set(ids.map(String)).size > 1) return denied;
  const hits = rows.filter(c => on != null && on !== '' && c.id != null && String(c.id) === String(on));
  const byName = !Number.isFinite(point(a)[0]) && norm(label(a));
  const selected = ids.length || hits.length ? hits : rows.filter(c => on != null ?
    String(c.n) === String(on) || c.tag === on : byName && norm(c.name) === byName);
  if (selected.length > 1 || on != null && !selected.length) return denied;
  const focus = rows.find(c => c.focused), ctrl = selected[0];
  if (ctrl && a.on != null && ![ctrl.id, ctrl.n, ctrl.tag].some(v => v != null && String(v) === String(a.on))) return denied;
  if (ctrl && a.on == null) a.on = ctrl.id || ctrl.n;
  if (a.do === 'drag') a.from ??= a.point ?? (a.x != null ? [a.x, a.y] : undefined);
  const plan = buildGameCdpPlan(a, () => ctrl, { gameSurfaceActive: true });
  if (!plan || plan.kind === 'refused' || typing && (!focus || ctrl && ctrl !== focus) || a.button && a.button !== plan.button ||
      a.modifiers != null && a.modifiers !== (plan.modifiers ?? 0) || a.clickCount != null && (a.clickCount !== plan.clickCount || a.clickCount > 2)) return denied;
  const points = plan.kind === 'drag' ? [[plan.x1, plan.y1], [plan.x2, plan.y2]] :
    plan.hoverFirst ? [[plan.hoverFirst.x, plan.hoverFirst.y]] : plan.x != null ? [[plan.x, plan.y]] : [];
  if (points.some(([x,y]) => x < 0 || y < 0 || x >= (arena.viewportWidth ?? 640) || y >= (arena.viewportHeight ?? 480))) return denied;
  if (points.length) {
    if (ctrl && !covers(ctrl, points[0]) || !agrees(a, points[0]) || point(a).some((v, i) => v != null && points[0][i] !== v)) return denied;
    [a.x, a.y] = points[0];
  }
  const targets = rows.concat(observed).filter(c => c === ctrl || c.focused || points.some(p => covers(c, p)));
  if (targets.some(c => c.disabled) || boot && (a.do !== 'click' || !rows.some(c => covers(c, points[0]) &&
    (c.id === 'mode-2048' || c.id === 'grid' || c.tag === 'grid' || c.name === arena.game)))) return denied;
  const sensitive = targets.some(c => c.isPersonal || c.type === 'password' || c.redacted || c.secure);
  if (typing && sensitive || a.do === 'key' && !validateHostGameKey(a, { focusedCtrl: focus, isSensitive: sensitive,
    gameSurfaceActive: true, allowFullscreenKey: false }).ok) return denied;
  const target = ctrl ?? targets[0];
  const risk = targets.some(c => c.asks || c.isPurchase || c.isDestructive || c.isPrivilegeEscalation || c.requiresConfirmation ||
    c.priceAmount != null || ['irreversible_commit','destructive_delete','security_bypass'].includes(c.risk));
  const policy = await opts.authorizeControl?.({ ...target, control: target, action: a, step: a, controls: rows, targets }, a);
  const verdict = typeof policy === 'string' ? policy : policy?.authorizedVerdict ?? policy?.verdict ?? 'authorized';
  if (policy === false || policy?.ok === false) return denied;
  if (risk && opts.approvedCommit !== true && policy?.approvedCommit !== true || ['held','hold'].includes(verdict)) {
    return { ...denied, authorizedVerdict: 'held' };
  }
  if (verdict !== 'authorized') return denied;
  return { action: a, plan, authorizedVerdict: verdict, preInputRefused: sensitive || policy?.preInputRefused === true };
}

export function createAttestedGameplayDriver(opts) {
  const { browserPort, topology, model, grounderModel, maxTurns = 12, targetChangedMoves = 5, signal,
    captureMinGapMs = 556, turnTimeoutMs: ms = 15000, arenaPreset = '2048',
    promptText = 'Play the game and advance the score safely.' } = opts;
  const arena = typeof arenaPreset === 'object' ? arenaPreset : ARENA_PRESETS[arenaPreset];
  const duplex = topology === 'minicpm_o55_duplex', paired = !duplex && grounderModel;
  check(arena?.stateExpr && model && (duplex || topology === 'qwen3_molmo_http'), 'Invalid arena, topology or model');
  check([maxTurns,targetChangedMoves,captureMinGapMs,ms].every(n => Number.isSafeInteger(n) && n >= 0) && ms, 'Invalid limits');
  return async ctx => {
    if (signal?.aborted) return { turns: 0, changedMoves: 0, stalls: 0, captures: 0, delivered: 0, steps: 0, uniformReadback: true, aborted: true };
    const tracker = createCdpInputTracker(), page = await within(typeof browserPort === 'function' ? browserPort() : browserPort, ms, signal) ??
      await connectRawCdpSession({ cdpWsUrl: opts.cdpWsUrl ?? await discoverCdpPageWsUrl(opts), timeoutMs: ms });
    let ws, state, rows, obsId, prior, owner, failed, last = -Infinity, uniformReadback = true;
    let turns = 0, changedMoves = 0, stalls = 0, stepIndex = 0, captures = 0, delivered = 0;
    const stop = () => signal?.aborted || changedMoves >= targetChangedMoves || stalls >= 10;
    const controls = () => within(page.evaluateJson(arena.readControlsExpr ?? controlsExpr), ms);
    async function read() {
      const s = await within(page.evaluateJson(arena.stateExpr), ms);
      check(s && typeof s === 'object', 'No arena state');
      const { mode, score = 0, hits = 0, dodges = 0, moves = hits + dodges, blocked = [] } = s;
      const visible = [mode, score, moves, s.board, s.columns, s.stockCount, s.foundations, s.wasteTop, s.tttGrid, s.hero, s.aim];
      return { mode, score, moves, blocked, stateSig: s.stateSig || sha256Hex(JSON.stringify(visible)) };
    }
    async function capture() {
      while (performance.now() - last < captureMinGapMs) await within(sleep(Math.ceil(captureMinGapMs + last - performance.now())), ms, signal);
      const imageDataUrl = await within(page.captureScreenshot({ format: 'png' }), ms, signal);
      obsId = 'capture-' + captures++;
      ctx.recordCdpEvent({ method: 'Page.captureScreenshot', imageDataUrl, obsId });
      last = performance.now();
      if (opts.decodeLuma) uniformReadback = isUniformLuma(await within(opts.decodeLuma(imageDataUrl), ms, signal));
      return imageDataUrl;
    }
    async function send(method, params, emergency = false) {
      await within(page.sendCdp(method, params), ms).catch(e => { failed = true; throw e; });
      const up = params.type === 'keyUp' || params.type === 'mouseReleased';
      ctx.recordCdpEvent({ method, params, ...owner, isEmergencyRelease: up && (emergency || !!failed || !!signal?.aborted) });
      delivered++;
    }
    try {
      if (!browserPort) await page.sendCdp('Emulation.setDeviceMetricsOverride', { width: arena.viewportWidth ?? 640, height: arena.viewportHeight ?? 480, deviceScaleFactor: 1, mobile: false });
      await within(page.navigate(ctx.arenaUrl), ms, signal);
      state = await read(); rows = await controls(); ctx.recordSnapshot(state);
      const booting = () => arena.modeBootSelector && state.mode !== '2048';
      const instructions = () => promptText + (duplex ? ' Call act for one action.' : ' Return one JSON action.') + ' Set do to key, click or drag. Use key, on, x/y or from/to arrays in CSS pixels.' +
        (paired ? ' Images are NOW then BEFORE. For a visual target without coordinates set targetLabel.' : '') +
        (booting() ? ' First click 2048 Grid with {"do":"click","on":"mode-2048"}, then play with ArrowUp, ArrowLeft, ArrowDown or ArrowRight.' : '');
      if (duplex) ws = await realtime(ctx, model, instructions(), ms);
      if (paired) prior = await capture();
      while (turns < maxTurns && !stop()) {
        if (turns) rows = await controls();
        const image = await capture(), timeout = AbortSignal.timeout(ms), guard = signal ? AbortSignal.any([timeout, signal]) : timeout;
        const reply = ws && await ws.ask(image, guard);
        const steps = ws ? actions(reply.arguments) : await chat(ctx, model, instructions(), paired ? [image, prior] : [image], guard);
        prior = image; turns++;
        if (paired && steps.some(a => label(a) && point(a)[0] == null)) {
          const locate = 'Return JSON {"point":[x,y]} in CSS pixels for the requested target. For several, return an ordered array. ';
          const ground = await chat(ctx, grounderModel, locate + JSON.stringify(steps.map(label)), [image], guard);
          check(steps.length === ground.length, 'Grounding count mismatch');
          for (const [i, g] of ground.entries()) {
            const a = steps[i], [x,y] = point(g), [px,py] = point(a);
            const fields = ['do','button','btn','on','elementId','key','k','text','ms','holdMs','clickCount','modifiers'];
            check(agrees(g, [x,y]) && fields.every(k => g[k] == null || g[k] === a[k]) && (!g.to || !a.to || JSON.stringify(g.to) === JSON.stringify(a.to)) &&
              (px == null ? Number.isFinite(x) && Number.isFinite(y) : x == null || px === x && py === y), 'Conflicting grounding');
            if (px == null) steps[i] = { ...a, x, y, to: a.to ?? g.to };
          }
        }
        const output = []; let replySeq;
        for (const raw of steps) {
          const boot = booting(), observed = rows; rows = await controls();
          const proposal = stop() ? { action: raw, authorizedVerdict: 'held' } : await within(prepare(raw, rows, boot, opts, arena, observed), ms, guard);
          const { action, plan, authorizedVerdict, preInputRefused = false } = proposal;
          const decisionId = 'decision-' + stepIndex, attemptId = authorizedVerdict === 'authorized' ? 'attempt-' + stepIndex : null;
          owner = { decisionId, attemptId, obsId };
          const saved = ctx.recordDecision({ ...owner, stepIndex, operationId: 'op-' + stepIndex++, action, authorizedVerdict, replySeq, preInputRefused });
          replySeq ??= saved?.replySeq;
          const start = delivered; let next;
          try {
            if (attemptId && !preInputRefused) await tracker.runPlan({ send }, plan, { signal });
            next = await read();
          } catch (e) {
            if (attemptId) ctx.recordReceipt({ attemptId, driverReceipt: { status: 'failed', code: 'FAILED', issuedInput: { dispatchedToPage: delivered > start } } });
            throw e;
          }
          const sent = delivered > start, changed = sent && next.stateSig !== state.stateSig;
          const status = !attemptId ? authorizedVerdict : !sent ? 'refused' : changed ? 'ok' : 'noop';
          if (attemptId) ctx.recordReceipt({ attemptId, driverReceipt: { status, code: status.toUpperCase(), effectOccurred: changed, preInputRefused: !sent, issuedInput: { dispatchedToPage: sent, preInputRefused: !sent } } });
          state = next; ctx.recordSnapshot(state);
          if (changed && !boot && !booting()) changedMoves++;
          stalls = changed ? 0 : stalls + 1;
          output.push({ status, score: state.score, mode: state.mode });
        }
        ws?.send({ type: 'conversation.item.create', item: { type: 'function_call_output', call_id: reply.call_id, output: JSON.stringify(output) } });
      }
    } catch (e) { if (!signal?.aborted) throw e; }
    finally {
      await tracker.releaseAll((m, p) => send(m, p, true));
      await within(Promise.all([ws?.close(), page.close()]), ms);
    }
    return { turns, changedMoves, stalls, captures, delivered, steps: stepIndex, uniformReadback, aborted: !!signal?.aborted };
  };
}
