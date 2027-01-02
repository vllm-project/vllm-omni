// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { sha256Hex as hash, GENESIS_HASH as genesis } from './gameplay_live_proxy.mjs';
import { isProxy } from 'node:util/types';
import { auditGameplayTrace } from './gameplay_proof_auditor.mjs';
const client = 'client_to_server', server = 'server_to_client';
const digest = s => typeof s === 'string' && s.length === 64 && [...s].every(c => '0123456789abcdef'.includes(c));
const list = x => Array.isArray(x) ? x : [];
const validTime = n => Number.isFinite(n) && n >= 0;
function freeze(x) {
  if (x && typeof x === 'object' && !Object.isFrozen(x)) { Object.values(x).forEach(freeze); Object.freeze(x); }
  return x;
}
function canonical(x, depth = 0) {
  if (x === null || ['string', 'boolean'].includes(typeof x) || Number.isFinite(x)) return JSON.stringify(x);
  if (typeof x !== 'object' || isProxy(x) || depth > 96) throw new TypeError('Expected JSON data');
  const array = Array.isArray(x), keys = Reflect.ownKeys(x);
  if (array ? keys.pop() !== 'length' || keys.length !== x.length : ![null, Object.prototype].includes(Object.getPrototypeOf(x))) throw new TypeError();
  const fields = [];
  for (const key of array ? keys : keys.sort()) {
    const d = Object.getOwnPropertyDescriptor(x, key);
    if (!d.enumerable || typeof key !== 'string' || !Object.hasOwn(d, 'value')) throw new TypeError();
    if (!array && d.value === undefined) continue;
    fields.push((array ? '' : JSON.stringify(key) + ':') + canonical(d.value, depth + 1));
  }
  return array ? '[' + fields.join(',') + ']' : '{' + fields.join(',') + '}';
}
const equal = (a, b) => a === b || (a !== undefined && b !== undefined && canonical(a) === canonical(b));
const fault = (code, stepIndex = -1, detail = code) => ({ code, stepIndex, detail });
export function verifyWireEventChain(wireEvents) {
  const violations = [];
  let head = genesis; const last = new Map();
  try {
    const events = JSON.parse(canonical(wireEvents));
    if (!Array.isArray(events)) throw new TypeError();
    for (const [i, event] of events.entries()) {
      const { eventSha256, ...body } = event;
      const actual = hash(canonical(body));
      if (body.seq !== i || body.prevEventSha256 !== head || actual !== eventSha256 ||
          !validTime(body.atMonoNs) || !named(domain(body)) || body.atMonoNs < last.get(domain(body)) || !digest(body.frameSha256) ||
          ![client, server].includes(body.direction) || !body.summary) violations.push(fault('WIRE_CHAIN_BROKEN', i));
      last.set(domain(body), body.atMonoNs);
      head = actual;
    }
  } catch { violations.push(fault('WIRE_CHAIN_BROKEN')); }
  return freeze({ ok: !violations.length, chainHeadSha256: head, violations });
}
const domain = e => e?.clockDomain ?? 'local_monotonic';
const named = s => typeof s === 'string' && s.trim().length > 0;
const earlier = (a, b) => domain(a) === domain(b) && a?.atMonoNs < b?.atMonoNs;
const mcp = e => [e.method, e.kind, e.type].some(v => ['mcpInput', 'MCP.input', 'MCP.dispatchInput'].includes(v)) || !!e.mcpInput;
const capture = e => ['Page.captureScreenshot', 'mcpCapture', 'MCP.captureScreenshot'].includes(e.method);
const input = e => mcp(e) || (e.method?.startsWith('Input.') && !((e.isEmergencyRelease === true ||
  e.params?.isEmergencyRelease === true) && ((e.method === 'Input.dispatchKeyEvent' && e.params?.type === 'keyUp') ||
  (e.method === 'Input.dispatchMouseEvent' && e.params?.type === 'mouseReleased'))));
const tag = (e, k) => e[k] ?? e.params?.[k] ?? e.mcpInput?.[k];
const digests = req => list(req?.summary?.imageDigests ?? req?.summary?.videoFrameDigests);
const tokens = req => digests(req).map(id => 'sha256:' + id);
const parse = text => { try { return typeof text === 'string' ? JSON.parse(text) : text; } catch { return null; } };
function payload(raw) {
  const a = parse(raw), b = a?.choices?.[0]?.message ?? a;
  return parse(b?.tool_calls ?? b?.function?.arguments ?? b?.arguments ?? b?.content ?? b);
}
function gestures(raw) {
  const obj = payload(raw), a = obj?.tool_calls ?? obj?.steps ?? obj?.actions ?? obj?.burst ?? obj;
  return Array.isArray(a) && a.length && typeof a[0] === 'object' ? a.flatMap(gestures) : [gesture(a)];
}
function gesture(raw) {
  const obj = payload(raw), a = obj?.action ?? obj;
  if (!a) return {};
  const point = a.point ?? a.from ?? (Array.isArray(a) ? a : []);
  const fields = { do: a.do, key: a.key ?? a.k, button: a.button ?? a.btn, x: a.x ?? point[0], y: a.y ?? point[1],
    holdMs: a.holdMs ?? a.ms, on: a.on ?? undefined, elementId: a.elementId ?? undefined, text: a.text,
    clickCount: a.clickCount, modifiers: a.modifiers, to: a.to ?? a.toOn, dy: a.dy };
  return Object.fromEntries(Object.entries(fields).filter(([, v]) => v !== undefined));
}
// Pair a planner and its subsequent single-image grounder. Collapse duplicate WS notifications by call ID.
function turns(wire) {
  const result = [], video = new Map(), calls = new Map();
  for (const e of wire) {
    const s = e.summary, id = e.connectionId ?? 0;
    if (e.direction === client && s.videoFrameDigests?.length) video.set(id, e);
    if (e.direction !== server || !s.modelRawReply) continue;
    const http = e.transport === 'http', req = http ? wire[e.requestSeq] : video.get(id);
    const actions = gestures(s.modelRawReply), previous = result.at(-1);
    // An audio-only listener can complete between the two visual requests.
    if (http && req?.summary.hasInputAudio && !digests(req).length && !actions[0].do) continue;
    if (!http && (s.duplexFrameType === 'conversation.item.created' || s.toolName === '')) continue;
    if (!http && s.callId) {
      const key = JSON.stringify([id, s.callId]), seen = calls.get(key);
      if (seen && equal(seen, actions)) continue;
      calls.set(key, actions);
    }
    if (http && previous?.reply.transport === 'http' && previous.requests.length === 1 &&
        digests(previous.requests[0]).length === 2 && digests(req).length === 1 && previous.reply.seq < req.seq) {
      previous.requests.push(req); previous.planner = previous.reply; previous.reply = e;
      previous.ground = actions;
    } else result.push({ requests: [req], reply: e, planned: actions });
  }
  return result.flatMap((r, i) => r.planned.map((planned, j) => ({ ...r, planned, ground: r.ground?.[j] ?? {},
    burst: r.planned.length > 1, badPair: r.ground && r.ground.length !== r.planned.length, next: result[i + 1]?.reply })));
}
// A complete MCP primitive is a single gesture. A time window alone never grants ownership.
function nativeMatch(a, event) {
  const p = typeof event.mcpInput === 'object' && event.mcpInput || event.params || event;
  const raw = p.action ?? p.tool ?? p.name ?? p.toolName ?? p.do ?? p.operation ?? event.toolName ?? p.type;
  const v = typeof raw === 'object' ? raw : p.arguments ?? p.args ?? p;
  const op = String(v.action ?? v.do ?? raw).replace('openskydive_', '');
  const kind = ({ press: 'key', press_key: 'key', key_press: 'key', type_text: 'type', insert_text: 'type',
    mouse_click: 'click', act_point: 'click', mouse_move: 'hover', move: 'hover' })[op] ?? op;
  const same = (x, y) => x == null || equal(x, y);
  const dy = v.dy ?? (v.direction === 'up' ? -v.amount : v.direction === 'down' ? v.amount : null);
  const to = v.to ?? (v.end_x != null && v.end_y != null ? [v.end_x, v.end_y] : null);
  return kind === (a.do === 'dictate' ? 'type' : a.do) && same(a.x, v.x ?? v.start_x ?? v.point?.[0] ?? v.from?.[0]) &&
    same(a.y, v.y ?? v.start_y ?? v.point?.[1] ?? v.from?.[1]) && same(a.to, to) && same(a.dy, dy) && same(a.text, v.text) &&
    same(a.elementId ?? a.on, v.elementId ?? v.on) && (a.button ?? 'left') === (v.button ?? 'left') &&
    (a.clickCount ?? 1) === (v.clickCount ?? 1) && (a.modifiers ?? 0) === (v.modifiers ?? 0) &&
    (!a.key || String(a.key).toLowerCase() === String(v.key ?? v.k).toLowerCase());
}
function dispatches(action, events) {
  const a = gesture(action), parts = String(a.key ?? '').split('+'), base = parts.pop(), lower = base.toLowerCase();
  const chord = new Map([['shift', 8], ['ctrl', 2], ['control', 2], ['controlormeta', 2], ['meta', 4], ['cmd', 4], ['command', 4]]);
  const modifiers = a.modifiers ?? (parts.length === 1 ? chord.get(parts[0].toLowerCase()) : 0);
  const aliases = { space: ' ', esc: 'Escape', return: 'Enter', numpadenter: 'Enter' };
  const key = Object.hasOwn(aliases, lower) ? aliases[lower] : base.length === 1 ? (modifiers === 8 ? base.toUpperCase() : lower) : base;
  const code = lower === 'numpadenter' ? 'NumpadEnter' : key === ' ' ? 'Space' : key.length !== 1 ? key :
    ('0123456789'.includes(key) ? 'Digit' + key : 'Key' + key.toUpperCase());
  const vk = key.length === 1 ? key.toUpperCase().charCodeAt(0) :
    { Enter: 13, Escape: 27, Tab: 9, Backspace: 8, Delete: 46, ArrowLeft: 37, ArrowUp: 38, ArrowRight: 39, ArrowDown: 40 }[key];
  let pressed = false, ended = false, moved = false, channel, typed = false;
  const ids = [];
  for (const event of events) {
    const { method, params: p = {} } = event, t = p.type;
    if (ended) break;
    if (mcp(event)) {
      if (!ids.length && nativeMatch(a, event)) { pressed = true; ids.push(event.cdpSeq); break; }
      continue;
    }
    if (parts.length > 1 || (p.modifiers ?? 0) !== modifiers || (p.clickCount ?? 0) > (a.clickCount ?? 1)) continue;
    const at = (x, y) => x == null || (x === p.x && y === p.y);
    const mouse = method === 'Input.dispatchMouseEvent';
    if (p.clickCount != null && (!Number.isSafeInteger(p.clickCount) || p.clickCount < 0)) continue;
    if (mouse && p.buttons != null) {
      const mask = { left: 1, right: 2, middle: 4 }[a.button ?? 'left'];
      if (p.buttons !== (t === 'mousePressed' || (pressed && t === 'mouseMoved') ? mask : 0)) continue;
    }
    if (mouse && t === 'mouseMoved' && (!moved || (pressed && a.do === 'drag')) &&
        (['hover', 'click', 'drag'].includes(a.do) || (a.do === 'key' && a.x != null)) &&
        (pressed ? a.do === 'drag' : at(a.x, a.y))) {
      moved = true;
      if (a.do === 'hover') pressed = ended = true;
    } else if (mouse && a.do === 'scroll' && t === 'mouseWheel' && at(a.x, a.y) && p.deltaY === a.dy) pressed = ended = true;
    else if (channel && method !== channel) continue;
    else if (method === 'Input.dispatchKeyEvent' && a.do === 'key' &&
        (p.key === key || (p.key === undefined && p.code === code))) {
      if (a.x != null && !moved) continue;
      if (vk && [p.windowsVirtualKeyCode, p.nativeVirtualKeyCode].some(n => n && n !== vk)) continue;
      if ((p.code && p.code !== code) || (p.text && p.text !== (key === 'Enter' ? '\r' : key))) continue;
      if ((t === 'keyDown' || t === 'rawKeyDown') && (pressed ? p.autoRepeat && a.holdMs > 0 : !p.autoRepeat)) pressed = true;
      else if (pressed && t === 'keyUp') ended = true;
      else if (pressed && t === 'char' && !typed && p.text === key) typed = true;
      else continue;
    } else if (mouse && ['click', 'drag'].includes(a.do) && (p.button ?? 'left') === (a.button ?? 'left')) {
      if (t === 'mousePressed' && !pressed && at(a.x, a.y)) pressed = true;
      else if (t === 'mouseReleased' && pressed && (a.do === 'drag' ? at(a.to?.[0], a.to?.[1]) : at(a.x, a.y))) ended = true;
      else continue;
    } else if (method === 'Input.insertText' && ['type', 'dictate', 'insertText'].includes(a.do) && p.text === a.text) {
      pressed = ended = true;
    } else if (method === 'Input.dispatchTouchEvent' && ['tap', 'click', 'drag'].includes(a.do)) {
      if (!pressed && t === 'touchStart' && p.touchPoints?.length === 1 && (a.x == null || (p.touchPoints?.[0]?.x === a.x && p.touchPoints[0].y === a.y))) pressed = true;
      else if (pressed && ['touchEnd', 'touchCancel'].includes(t)) ended = true;
      else if (!pressed || t !== 'touchMove' || a.do !== 'drag') continue;
    } else if (method === 'Input.dispatchDragEvent' && a.do === 'drag') {
      if (!pressed && t === 'dragEnter' && at(a.x, a.y)) pressed = true;
      else if (pressed && (t === 'dragCancel' || (t === 'drop' && at(a.to?.[0], a.to?.[1])))) ended = true;
      else if (!pressed || t !== 'dragOver') continue;
    } else continue;
    if (pressed) channel = method;
    ids.push(event.cdpSeq);
  }
  return { ids, pressed };
}
const missing = 'ATTESTATION_MISSING', timing = 'CAUSAL_ORDER_VIOLATION', mismatch = 'IMAGE_DIGEST_MISMATCH';
const denied = 'DISPATCHED_WITHOUT_AUTHORIZATION', unbound = 'UNATTRIBUTED_CDP_INPUT';
const state = s => s && ({ stateSig: s.stateSig, score: s.score, moves: s.moves, blocked: s.blocked });
function project(wire, cdp, snapshots, decisions, fail = () => {}, legacy = false) {
  const rounds = turns(wire), steps = [], bindings = [], captures = cdp.filter(capture), inputs = cdp.filter(input);
  const spans = [], used = new Set(), known = new Set(), attempts = new Set();
  const explicit = decisions.length === rounds.length && decisions.length > 0 && !legacy &&
    decisions.every(d => d?.action && !d.inferred && named(d.decisionId) && named(d.authorizedVerdict) && Object.hasOwn(d, 'attemptId'));
  let independent = rounds.length > 0, last = -1;
  if (decisions.length && decisions.length !== rounds.length) fail(missing);
  for (const [i, { reply, requests, planned, ground, planner, burst, badPair, next }] of rounds.entries()) {
    const s = reply.summary, d = decisions[i] ?? {}, inferred = !decisions.length || !!d.inferred;
    const verdict = decisions.length ? d.authorizedVerdict : 'authorized', allowed = verdict === 'authorized';
    const action = d.action ?? { ...planned, ...ground }, refused = d.preInputRefused === true;
    const old = !['decisionId', 'replySeq', 'preInputRefused', 'attemptId'].some(k => Object.hasOwn(d, k));
    const decisionId = d.decisionId ?? 'decision-' + i, attemptId = old && allowed ? 'attempt-' + i : d.attemptId ?? null;
    const owns = e => tag(e, 'attemptId') === attemptId && attemptId != null || tag(e, 'decisionId') === decisionId;
    const window = inputs.filter(e => !earlier(e, reply) && (!next || domain(e) !== domain(next) || earlier(e, next)));
    if (known.has(decisionId) || !named(decisionId) || !named(domain(d)) || badPair ||
        d.replySeq !== undefined && d.replySeq !== reply.seq || d.preInputRefused != null && typeof d.preInputRefused !== 'boolean') fail(missing, i);
    known.add(decisionId);
    if (allowed && (!named(attemptId) || attempts.has(attemptId))) fail(missing, i);
    if (allowed) attempts.add(attemptId);
    const reported = d.receipt?.dispatchedToPage || d.receipt?.effectOccurred;
    if (!allowed && (attemptId !== null || refused || reported || inputs.some(owns) || !burst && window.length)) fail(denied, i);
    if (refused && (inputs.some(owns) || !burst && window.length || reported || d.receipt && (d.receipt.status !== 'refused' || d.receipt.stateDelta && d.receipt.stateDelta.preInputRefused !== true))) fail(missing, i);
    if (!refused && d.receipt?.stateDelta?.preInputRefused === true) fail(missing, i);
    const candidates = allowed && !refused ? window.filter(e => !used.has(e.cdpSeq) &&
      (domain(e) === domain(reply) || owns(e)) && (tag(e, 'attemptId') == null || tag(e, 'attemptId') === attemptId) &&
      (tag(e, 'decisionId') == null || tag(e, 'decisionId') === decisionId)) : [];
    const { ids, pressed } = dispatches(action, candidates), sent = candidates.filter(e => ids.includes(e.cdpSeq));
    if (sent.length && d.receipt?.dispatchedToPage === false || d.receipt && (!validTime(d.receipt.atMonoNs) || !named(domain(d.receipt)))) fail(missing, i);
    for (const id of ids) { if (id <= last) fail(timing, i); last = id; used.add(id); }
    if (d.atMonoNs != null && (!validTime(d.atMonoNs) || earlier(d, reply) || sent.some(e => earlier(e, d))) ||
        inputs.some(e => owns(e) && (earlier(e, reply) || earlier(e, d))) ||
        d.receipt && (earlier(d.receipt, d) || sent.some(e => earlier(d.receipt, e)))) fail(timing, i);
    const at = domain(d) === domain(reply) && validTime(d.atMonoNs) ? d.atMonoNs : reply.atMonoNs;
    const first = sent[0], end = sent.at(-1), local = first && domain(first) === domain(reply);
    const before = snapshots.findLast(v => v.atMonoNs <= (local ? first.atMonoNs : at));
    const after = snapshots.find(v => v.atMonoNs >= (local ? end.atMonoNs : at) && v.snapSeq !== before?.snapSeq);
    const nextInput = inputs.find(e => e.cdpSeq > last && earlier(reply, e));
    if (!before || !after || earlier(nextInput, after)) fail(timing, i);
    if (allowed && pressed && before && after) spans.push([before.snapSeq, after.snapSeq]);
    const recent = captures.filter(e => domain(e) === domain(requests[0]) && e.atMonoNs <= requests[0]?.atMonoNs);
    const shot = recent.at(-1);
    const images = requests.map(tokens), now = shot?.imageSha256, expected = now ? 'sha256:' + now : images[0]?.[0];
    const pair = requests.length === 2, previousShot = pair ? recent.at(-2) : undefined, prior = previousShot?.imageSha256;
    const obsId = d.obsId ?? shot?.obsId;
    if (!requests[0] || requests.some(q => q?.direction !== client || q.seq >= reply.seq ||
        q.transport !== reply.transport || q.path !== reply.path) || reply.statusCode >= 400 || planner?.statusCode >= 400 ||
        (allowed && (!s.modelRawReply || s.modelRawReply === '[REDACTED]' || planner?.summary.modelRawReply === '[REDACTED]' ||
          (!planned.do && !ground.do) || !refused && !pressed))) fail(missing, i);
    for (const part of [planned, ground]) if (allowed && Object.entries(part).some(([k, v]) => !equal(v, gesture(action)[k]))) fail(missing, i);
    if (reply.transport !== 'http' && (!['ws', 'websocket'].includes(reply.transport) ||
        ![1, 2].includes(reply.opcode) || ![1, 2].includes(requests[0]?.opcode) ||
        requests[0]?.summary?.duplexFrameType !== 'input_audio_buffer.append' || s.toolName !== 'act')) fail(missing, i);
    if (images.some(row => row[0] !== expected) || (pair && prior && images[0][1] !== 'sha256:' + prior) ||
        requests.some(q => digests(q).some(v => !digest(v))) || shot?.obsId != null && shot.obsId !== obsId ||
        sent.some(e => e.obsId != null && e.obsId !== obsId)) fail(mismatch, i);
    independent &&= digest(now) && images.every(row => row.length > 0 && row.every((token, j) => {
      const frame = recent.at(-1 - j);
      return digest(frame?.imageSha256) && !frame.conflict && token === 'sha256:' + frame.imageSha256;
    }));
    const identity = legacy ? {} : { decisionId, attemptId, replySeq: reply.seq, obsId, atMonoNs: d.atMonoNs,
      clockDomain: domain(d), preInputRefused: refused, receipt: d.receipt };
    const step = { stepIndex: d.stepIndex ?? i, source: 'model', modelRawReply: burst ? canonical(planned) : s.modelRawReply,
      operationId: d.operationId ?? (s.callId || 'op_' + i), authorizedVerdict: verdict, action, ...identity,
      rationale: d.rationale, beforeState: state(before), afterState: state(after), imagesSent: images.at(-1) ?? [],
      expectedNowImage: expected, isGrounderCall: pair, duplexFrameType: requests[0]?.summary?.duplexFrameType,
      captureAtMs: shot && shot.atMonoNs / 1e6, inferred };
    steps.push(step);
    const decisionSha256 = hash(canonical(legacy ? [step.operationId, action, verdict ?? null, step.rationale ?? null, inferred] : d));
    const observed = [shot ?? null, previousShot ?? null, sent, before ?? null, after ?? null];
    bindings.push({ stepIndex: i, ...identity, decisionSha256, requestSeqs: requests.map(q => q?.seq ?? null), requestImages: images,
      beforeCaptureSeq: previousShot?.cdpSeq, observationSha256: hash(canonical(observed)),
      plannerReplySeq: planner?.seq, replySeq: reply.seq, replyEventSha256: reply.eventSha256,
      responseId: s.responseId ?? '', callId: s.callId ?? '', cdpSeqs: ids, captureSeq: shot?.cdpSeq,
      beforeSnapSeq: before?.snapSeq, afterSnapSeq: after?.snapSeq, authorizedVerdict: verdict });
  }
  for (let j = 1; j < snapshots.length; j++) {
    const a = snapshots[j - 1], b = snapshots[j];
    if ((a.stateSig !== b.stateSig || a.score !== b.score || a.moves !== b.moves) &&
        !spans.some(([start, end]) => a.snapSeq >= start && b.snapSeq <= end)) fail('HARNESS_MOVE_INJECTED');
  }
  return { steps, bindings, attestation: { complete: explicit && independent, hasExplicitDecisions: explicit, hasIndependentCaptures: independent } };
}
export function correlateLiveProvenance({ game, topology, model, wireEvents, cdpEvents, stateSnapshots,
  decisions = [], envelope = null, forbiddenSecrets = [] }) {
  const secrets = forbiddenSecrets.filter(x => typeof x === 'string' && x);
  const clean = obj => JSON.parse(canonical(obj), function (key, v) {
    if (typeof v !== 'string' || !secrets.some(s => v.includes(s))) return v;
    if (digest(v) && !secrets.includes(v) && (key.endsWith('Sha256') || Array.isArray(this))) return v;
    return '[REDACTED]';
  });
  const cdp = JSON.parse(canonical(cdpEvents));
  for (const e of cdp.filter(capture)) if (typeof e.imageDataUrl === 'string') {
    const id = hash(e.imageDataUrl);
    if (e.imageSha256 && e.imageSha256 !== id) e.conflict = true;
    e.imageSha256 = id;
    delete e.imageDataUrl;
  }
  const data = clean({ wireEvents, cdpEvents: cdp, stateSnapshots, decisions, envelope });
  const { steps, bindings, attestation } = project(data.wireEvents, data.cdpEvents, data.stateSnapshots, data.decisions);
  const trace = { ...clean({ game, topology, model }), initialState: steps[0]?.beforeState, steps,
    forbiddenSecrets: secrets.length ? ['[REDACTED]'] : [] };
  return freeze(JSON.parse(canonical({ trace, ...data, bindings, attestation })));
}
export function verifyLiveProvenanceBundle(bundle, auditOpts = {}) {
  const violations = [], fail = (code, i = -1, detail) => violations.push(fault(code, i, detail));
  let data, attestation = { complete: false, hasExplicitDecisions: false, hasIndependentCaptures: false };
  try { data = JSON.parse(canonical(bundle)); } catch { fail(missing); }
  const { wireEvents: wire, cdpEvents: cdp, stateSnapshots: snaps, trace, bindings } = data ?? {};
  const chain = verifyWireEventChain(wire), traceAudit = auditGameplayTrace(trace, auditOpts);
  violations.push(...chain.violations, ...traceAudit.violations);
  const metrics = { wireEventCount: list(wire).length, boundCdpInputCount: 0, unattributedCdpInputCount: 0,
    traceSha256: traceAudit.metrics.traceSha256 };
  try {
    if (auditOpts.expectedTraceSha256 && metrics.traceSha256 !== auditOpts.expectedTraceSha256) fail(missing);
    if (auditOpts.expectedChainHeadSha256 && chain.chainHeadSha256 !== auditOpts.expectedChainHeadSha256) fail('WIRE_CHAIN_BROKEN');
    for (const e of wire) {
      if (trace.topology === 'minicpm_o55_duplex' && e.direction === client &&
          e.summary.duplexFrameType === 'input.text.append') fail('FORBIDDEN_DUPLEX_TEXT_APPEND');
      if (e.summary.omitted) fail(missing);
    }
    for (const [stream, field] of [[cdp, 'cdpSeq'], [snaps, 'snapSeq']]) {
      let seq = -1;
      const times = new Map();
      for (const e of stream) {
        if (!named(domain(e)) || !validTime(e.atMonoNs) || e.atMonoNs < times.get(domain(e)) ||
            !Number.isSafeInteger(e[field]) || e[field] <= seq) fail(timing);
        times.set(domain(e), e.atMonoNs); seq = e[field];
      }
    }
    const priorByDomain = new Map();
    for (const e of cdp.filter(capture)) {
      if ((e.atMonoNs - priorByDomain.get(domain(e))) / 1e6 < (auditOpts.minCaptureGapMs ?? trace.minCaptureGapMs ?? 550)) fail('CAPTURE_QUOTA_EXCEEDED');
      if (e.conflict || (e.imageSha256 !== undefined && !digest(e.imageSha256))) fail(mismatch);
      priorByDomain.set(domain(e), e.atMonoNs);
    }
    const legacy = !Object.hasOwn(data, 'decisions') && !Object.hasOwn(data, 'attestation');
    const fresh = project(wire, cdp, snaps, legacy ? trace.steps : data.decisions, fail, legacy);
    attestation = fresh.attestation;
    if (!legacy && !equal(attestation, data.attestation) || !equal(trace.initialState, fresh.steps[0]?.beforeState) ||
        bindings.length !== trace.steps.length || fresh.steps.length !== trace.steps.length) fail(missing);
    const owners = new Map(), claims = new Map();
    for (const [i, b] of bindings.entries()) {
      const step = trace.steps[i], wanted = fresh.bindings[i], expected = fresh.steps[i], reply = wire[b.replySeq];
      if ((trace.topology === 'minicpm_o55_duplex' && reply?.transport === 'http') ||
          (trace.topology === 'qwen_3model_http' && reply?.transport !== 'http') ||
          reply?.direction !== server || !equal(b, wanted) || !equal(step, expected)) fail(missing, i);
      if (!equal(b.requestImages, wanted?.requestImages) || !equal(b.requestSeqs, wanted?.requestSeqs) ||
          b.beforeCaptureSeq !== wanted?.beforeCaptureSeq || b.captureSeq !== wanted?.captureSeq ||
          !equal(step?.imagesSent, expected?.imagesSent) || step?.expectedNowImage !== expected?.expectedNowImage ||
          step?.isGrounderCall !== expected?.isGrounderCall) fail(mismatch, i);
      if (step?.captureAtMs !== expected?.captureAtMs || step?.atMonoNs !== expected?.atMonoNs) fail(timing, i);
      for (const id of list(b.cdpSeqs)) {
        owners.set(id, (owners.get(id) ?? 0) + 1);
        const e = cdp.find(ev => ev.cdpSeq === id);
        if (step?.authorizedVerdict !== 'authorized' || step.preInputRefused) fail(denied, i);
        if (earlier(e, reply) || earlier(e, step)) fail(timing, i);
        if (wanted?.authorizedVerdict === 'authorized' && wanted.cdpSeqs.includes(id) && b.attemptId === wanted.attemptId) {
          claims.set(id, (claims.get(id) ?? 0) + 1);
        } else fail(unbound, i);
      }
    }
    for (const e of cdp.filter(input)) {
      if (earlier(e, wire[fresh.bindings[0]?.replySeq])) fail(timing);
      const conflict = ['attemptId', 'decisionId'].some(k => new Set([e[k], e.params?.[k], e.mcpInput?.[k]].filter(v => v != null)).size > 1);
      if (!conflict && claims.get(e.cdpSeq) === 1 && owners.get(e.cdpSeq) === 1) metrics.boundCdpInputCount++;
      else { metrics.unattributedCdpInputCount++; fail(unbound, -1, 'Input must have one authorized owner.'); }
    }
  } catch { fail(missing); }
  if (auditOpts?.requireCompleteAttestation === true && !attestation.complete) fail(missing);
  return freeze({ ok: !violations.length, violations, attestation, traceAudit, chainHeadSha256: chain.chainHeadSha256, metrics });
}
function escape(value, secrets) {
  const text = String(value ?? 'Unreported');
  if (secrets.some(s => typeof s === 'string' && s && text.includes(s))) return '[REDACTED]';
  const control = n => n < 32 || (n >= 127 && n <= 160) || (n >= 0x200b && n <= 0x200f) ||
    (n >= 0x202a && n <= 0x202e) || (n >= 0x2066 && n <= 0x2069);
  return [...text].map(c => c.trim() === '' || control(c.codePointAt(0)) ? ' ' :
    '&<>|\\*`[]~'.includes(c) ? '&#' + c.codePointAt(0) + ';' : c).join('');
}
export function formatVerifiedLiveEvidence(entries, opts = {}) {
  const lines = ['## Purpose', '', 'Check recorded gameplay actions against upstream replies and external browser observations.', '',
    '## Design', '', 'Replay the wire chain, check image order and authorization, then reconcile every observed input with a move.', '',
    '## End-to-end evidence', '',
    '| Game | Topology | Model | Changed Moves | Score (Start -> End) | Wall Recoveries | Zero Injection | Verdict | Origin | Wire Chain Head | Unattributed CDP | VRAM (Used / Total MiB) |',
    '| --- | --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | ---: | ---: |'];
  const details = [], secrets = [...list(opts.forbiddenSecrets)];
  const data = list(entries).map(item => {
    try { return JSON.parse(canonical(item)) ?? {}; } catch { return {}; }
  });
  for (const item of data) secrets.push(...list(item.forbiddenSecrets), ...list((item.bundle ?? item).trace?.forbiddenSecrets));
  const cell = v => escape(v, secrets);
  let passed = 0;
  for (const item of data) {
    const b = item.bundle ?? item, t = b.trace ?? {}, env = b.envelope;
    const result = verifyLiveProvenanceBundle(b, opts.auditOpts), m = result.traceAudit.metrics;
    const gpu = env?.gpuSnapshot ?? env;
    const live = env?.originKind === 'live_gpu_upstream' && env?.telemetrySource === 'nvidia_smi' && typeof gpu?.gpuModel === 'string' && gpu.gpuModel.trim() &&
      Number.isFinite(gpu.vramTotalMiB) && gpu.vramTotalMiB > 0;
    const origin = live ? 'Live GPU upstream' : env?.originKind === 'loopback_upstream' && !gpu?.gpuModel ? 'Loopback test upstream' : 'Unverified upstream';
    const used = validTime(gpu?.vramUsedMiB) && gpu.vramUsedMiB <= gpu.vramTotalMiB ? gpu.vramUsedMiB : '—';
    const vram = live ? used + ' / ' + gpu.vramTotalMiB : '—';
    const head = result.chainHeadSha256, verdict = result.ok ? 'PASS' : 'FAIL';
    if (result.ok) passed++;
    lines.push('| ' + [t.game, t.topology, t.model, m.changedMoves, m.scoreStart + ' → ' + m.scoreEnd, m.wallRecoveries,
      result.ok && result.attestation.complete ? 'Yes' : 'Unverified', verdict, origin, head.slice(0, 12), result.metrics.unattributedCdpInputCount, vram].map(cell).join(' | ') + ' |');
    details.push('  - ' + cell(t.game) + ' · ' + verdict + ' · ' + origin + (live ? ' · ' + cell(gpu.gpuModel) : '') +
      ' · vLLM ' + cell(env?.vllmVersion) + ' · traceSha256 `' + cell(result.metrics.traceSha256) + '` · chainHeadSha256 `' + cell(head) + '`' +
      (!result.attestation.hasExplicitDecisions ? ' · inferred decisions' : '') + (!result.attestation.hasIndependentCaptures ? ' · missing independent captures' : ''));
  }
  lines.push('', '<details><summary>Details for agents</summary>', '',
    '- Base ' + cell(opts.baseSha) + ' · head ' + cell(opts.headSha) + '. Hardware details are caller-supplied.',
    '- ' + passed + ' of ' + data.length + ' bundles passed. Run `node --test tests/apps/zero_regex/gameplay_live_provenance.test.mjs`.',
    ...details, '- The zero-injection audit covers recorded inputs. Verify capture completeness and the chain head independently.',
    '- Codex implemented the verifier and fixtures. No independent review score is included.',
    '- A GPU snapshot cannot establish peak usage or inference performance.', '', '</details>', '');
  return lines.join('\n');
}
