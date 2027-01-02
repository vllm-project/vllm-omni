// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex drag (`left_click_drag`, `{"do":"drag"}`, `drag(<point/>, <point/>)`) and multi-tab surface
// role-codec extensions registered directly under `models/` with task-advertised `supportedOps` gating.
import { isCommitControl, isSensitiveControl } from '../lib/observation_store.mjs';

export const UNSUPPORTED_DRAG_RESULT = 'nothing was done: drag is not supported here';
const PERSONAL_REFUSAL = 'nothing was done: only the person types a password, a code or the number of a card';
const COMMIT_DRAG_REFUSAL = 'nothing was done: cannot drag a button that submits, pays, or deletes; use click so it can be checked';
const [VIEW_WIDTH, VIEW_HEIGHT, GRID_NORM100, GRID_NORM1000, HIT_PAD_PX] = [640, 480, 100, 1000, 2];
const SURFACE_OP_SET = new Set(['open_tab', 'switch_tab', 'navigate', 'back', 'forward']);
const OP_ALIASES = { open_new_tab: 'open_tab', new_tab: 'open_tab', switch_surface: 'switch_tab', goto: 'navigate', goto_url: 'navigate', open_url: 'navigate', go_back: 'back', go_forward: 'forward' };
const JSON_SURFACE_RULE = ' Surface ops when needed: {"op":"open_tab"|"navigate","url":"https://..."} or {"op":"switch_tab","to":"next"|"tab:2"} or {"op":"back"|"forward"}.';
const MOLMO_SURFACE_RULE = '\nSurface actions when requested: open_tab(url="https://..."), switch_tab(to="next"), navigate(url="https://..."), back(), forward().';
const isAsciiAlnum = (c = '') => (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');

function scaleCoord([px, py], space = 'norm1000', view = { width: VIEW_WIDTH, height: VIEW_HEIGHT }) {
  const [sx, sy] = space === 'norm1' ? [view.width, view.height] : space === 'norm100' ? [view.width / GRID_NORM100, view.height / GRID_NORM100] : space === 'norm1000' ? [view.width / GRID_NORM1000, view.height / GRID_NORM1000] : [1, 1];
  return [Math.round(Math.max(0, Math.min(view.width, Number(px) * sx))), Math.round(Math.max(0, Math.min(view.height, Number(py) * sy)))];
}

function readAttr(tag, name) {
  const low = tag.toLowerCase();
  for (let pos = 0, idx = low.indexOf(name, 0); idx !== -1; pos = idx + name.length, idx = low.indexOf(name, pos)) {
    let cur = idx + name.length;
    if (isAsciiAlnum(idx > 0 ? low[idx - 1] : ' ')) continue;
    while (cur < tag.length && tag[cur] <= ' ') cur += 1;
    if (tag[cur] !== '=') continue;
    cur += 1;
    while (cur < tag.length && tag[cur] <= ' ') cur += 1;
    const q = tag[cur] === '"' || tag[cur] === "'" ? tag[cur++] : '', start = cur;
    while (cur < tag.length && (q ? tag[cur] !== q : tag[cur] > ' ' && tag[cur] !== '/' && tag[cur] !== '>')) cur += 1;
    return tag.slice(start, cur);
  }
  return null;
}

const isCommitCtrl = (c) => Boolean(c && (isCommitControl(c) || ((c.kind === 'button' || c.kind === 'link' || c.type === 'submit') && (c.asks === true || c.type === 'submit'))));

function checkOpSupported(op, ir = {}, ctx = {}, api = null) {
  const lists = [
    ir?.supportedOps, ctx?.supportedOps, ir?.environment?.supportedOps, ir?.environment?.capabilities?.supportedOps,
    ctx?.environment?.supportedOps, ctx?.environment?.capabilities?.supportedOps,
    typeof ctx?.screen?.supportedOps === 'function' ? ctx.screen.supportedOps() : ctx?.screen?.supportedOps,
    typeof ctx?.task?.supportedOps === 'function' ? ctx.task.supportedOps(ir?.fixes ?? ctx?.fixes) : ctx?.task?.supportedOps,
  ].filter((v) => Array.isArray(v) || v instanceof Set);
  if (lists.length) return lists.every((ops) => (Array.isArray(ops) ? ops.includes(op) : ops.has(op)));
  const fx = ir?.fixes ?? ctx?.fixes ?? null;
  if (op === 'drag' || op === 'zoom') {
    if (fx && Object.hasOwn(fx, 'dragZoom')) return Boolean(fx.dragZoom);
    if (String(ctx?.formattedMoment ?? '').includes('"do": "drag"') || String(ctx?.instructions ?? '').includes('"do": "drag"')) return true;
    return !api && !fx && ir?.irKind !== 'observation';
  }
  if (SURFACE_OP_SET.has(op)) {
    if (fx && Object.hasOwn(fx, 'multiTab')) return Boolean(fx.multiTab);
    return Boolean(String(ctx?.formattedMoment ?? '').includes('Multi-tab & cross-site actions') || String(ctx?.instructions ?? '').includes('Multi-tab & cross-site actions'));
  }
  return true;
}

export function decodeDragToolCall(raw, opts = {}, ctx = {}, api = null) {
  const view = { width: opts?.view?.width ?? opts?.width ?? opts?.w ?? VIEW_WIDTH, height: opts?.view?.height ?? opts?.height ?? opts?.h ?? VIEW_HEIGHT };
  const [text, low, controls] = [String(raw ?? '').trim(), String(raw ?? '').trim().toLowerCase(), opts?.controls ?? []];
  let [fromRaw, toRaw, space, rationale, isExplicitDrag] = [null, null, 'norm1000', '', false];
  const tcStart = low.indexOf('<tool_call>'), tcEnd = tcStart !== -1 ? low.indexOf('</tool_call>', tcStart + 11) : -1;
  const jsonStart = tcStart === -1 ? text.indexOf('{') : -1, jsonEnd = jsonStart >= 0 ? text.lastIndexOf('}') : -1;
  const callBody = tcStart !== -1 ? (tcEnd === -1 ? text.slice(tcStart + 11) : text.slice(tcStart + 11, tcEnd)).trim() : (jsonStart >= 0 && jsonEnd > jsonStart ? text.slice(jsonStart, jsonEnd + 1) : '');
  if (callBody) {
    try {
      const parsed = JSON.parse(callBody), a = typeof parsed?.arguments === 'string' ? JSON.parse(parsed.arguments) : (parsed?.arguments ?? parsed), act = String(a?.action ?? a?.do ?? a?.op ?? '').toLowerCase();
      if (act === 'left_click_drag' || act === 'drag') {
        isExplicitDrag = true;
        [fromRaw, toRaw, space, rationale] = [a.start_coordinate ?? a.from ?? a.start, a.coordinate ?? a.to ?? a.end, a.coordSpace ?? ((a.do === 'drag' || a.op === 'drag') && !a.action ? 'view' : 'norm1000'), tcStart !== -1 ? text.slice(0, tcStart).trim() : (jsonStart > 0 ? text.slice(0, jsonStart).trim() : String(a.why ?? a.rationale ?? ''))];
      }
    } catch {}
  }
  if (!isExplicitDrag && low.includes('drag(')) {
    isExplicitDrag = true;
    const pts = [];
    for (let pos = 0, pi = low.indexOf('<point', 0); pi !== -1; pi = low.indexOf('<point', pos)) {
      const pe = text.indexOf('>', pi), tag = pe === -1 ? text.slice(pi) : text.slice(pi, pe), [xs, ys] = [readAttr(tag, 'x') ?? readAttr(tag, 'x1'), readAttr(tag, 'y') ?? readAttr(tag, 'y1')];
      if (xs !== null && ys !== null && Number.isFinite(Number(xs)) && Number.isFinite(Number(ys))) pts.push([Number(xs), Number(ys)]);
      pos = pe === -1 ? text.length : pe + 1;
    }
    if (pts.length >= 2) [fromRaw, toRaw, space] = [pts[0], pts[1], pts.some(([x, y]) => x > GRID_NORM100 || y > GRID_NORM100) ? 'norm1000' : 'norm100'];
  }
  const supported = checkOpSupported('drag', opts, ctx, api);
  const isCoordDrag = Array.isArray(fromRaw) && Array.isArray(toRaw) && fromRaw.length >= 2 && toRaw.length >= 2;
  if (!isCoordDrag) {
    if (!isExplicitDrag) return null;
    if (supported && !low.includes('left_click_drag') && !low.includes('drag(')) return null;
    const blockedReason = supported ? '' : UNSUPPORTED_DRAG_RESULT;
    return { irKind: 'plan', op: 'drag', targetId: null, from: null, to: null, place: null, rationale, needsGrounding: supported, confidence: 1, ...(supported ? {} : { unsupported: true }), blockedReason, wireStep: { do: 'drag', ...(rationale && { why: rationale }), ...(supported ? {} : { unsupported: true }), ...(blockedReason && { blockedReason }) } };
  }
  const [from, to] = [scaleCoord(fromRaw, space, view), scaleCoord(toRaw, space, view)];
  const hitsAt = ([vx, vy]) => controls.filter((c) => !c.out && c.w > 0 && c.h > 0 && Math.abs(vx - c.x) <= c.w / 2 + HIT_PAD_PX && Math.abs(vy - c.y) <= c.h / 2 + HIT_PAD_PX);
  const endpoints = [...hitsAt(from), ...hitsAt(to)];
  const blockedReason = !supported ? UNSUPPORTED_DRAG_RESULT : endpoints.some((c) => isSensitiveControl(c)) ? PERSONAL_REFUSAL : endpoints.some(isCommitCtrl) ? COMMIT_DRAG_REFUSAL : '';
  const startCtrl = hitsAt(from).filter((c) => c.n > 0 && c.kind !== 'scroll area' && c.kind !== 'drawing' && c.kind !== 'corners' && String(c.kind ?? '').split(' ')[0] !== 'drawn').sort((a, b) => a.w * a.h - b.w * b.h)[0] ?? null;
  return { irKind: 'plan', op: 'drag', targetId: startCtrl?.n ?? null, from, to, place: { from, to }, rationale, needsGrounding: false, confidence: 1, ...(!supported && { unsupported: true }), blockedReason, wireStep: { do: 'drag', ...(startCtrl && { on: startCtrl.n }), from, to, ...(rationale && { why: rationale }), ...(!supported && { unsupported: true }), ...(blockedReason && { blockedReason }) } };
}

export function extractSurfaceToolCall(rawText, multiTabEnabled = true) {
  const [s, spans] = [String(rawText ?? ''), []];
  let [depth, start, inStr, esc] = [0, -1, false, false];
  for (let i = 0; i < s.length; i += 1) {
    const ch = s[i];
    if (inStr) { if (esc) esc = false; else if (ch === '\\') esc = true; else if (ch === '"') inStr = false; }
    else if (ch === '"') inStr = true;
    else if (ch === '{') { if (depth === 0) start = i; depth += 1; }
    else if (ch === '}' && depth > 0) { depth -= 1; if (depth === 0 && start >= 0) spans.push([start, i + 1]); }
  }
  for (let idx = spans.length - 1; idx >= 0; idx -= 1) {
    let parsed = null;
    try { parsed = JSON.parse(s.slice(spans[idx][0], spans[idx][1])); } catch { parsed = null; }
    const obj = parsed?.arguments && typeof parsed.arguments === 'object' ? parsed.arguments : typeof parsed?.arguments === 'string' ? (() => { try { return JSON.parse(parsed.arguments); } catch { return null; } })() : parsed;
    if (!obj || typeof obj !== 'object') continue;
    const rawOp = String(obj.do ?? obj.op ?? obj.action ?? '').trim().toLowerCase();
    const mapped = SURFACE_OP_SET.has(rawOp) ? rawOp : multiTabEnabled ? OP_ALIASES[rawOp] : '';
    if (!mapped) continue;
    const url = String(obj.url ?? (mapped !== 'switch_tab' ? obj.to ?? obj.target ?? obj.text ?? '' : '')).trim();
    const to = String(obj.to ?? obj.surfaceId ?? obj.direction ?? obj.targetLabel ?? obj.target ?? obj.text ?? (mapped === 'switch_tab' ? 'next' : url)).trim();
    return { op: mapped, url, to, surfaceId: String(obj.surfaceId ?? ''), direction: String(obj.direction ?? ''), rationale: s.slice(0, spans[idx][0]).trim().slice(0, 200) };
  }
  return null;
}

function isJsonUserPayload(msg) {
  const txt = typeof msg?.content === 'string' ? msg.content : Array.isArray(msg?.content) ? msg.content.findLast((p) => p?.type === 'text')?.text : '';
  if (!txt || !txt.trim().startsWith('{')) return false;
  try { const obj = JSON.parse(txt); return Boolean(obj && typeof obj === 'object' && 'goal' in obj); } catch { return false; }
}

function appendSurfaceDialect(adapterId, req, ruleText, ctx = {}) {
  if (!Array.isArray(req?.messages) || (Array.isArray(req.tools) && JSON.stringify(req.tools).includes('"open_tab"'))) return req;
  const sysIdx = req.messages.findIndex((m) => m?.role === 'system');
  const sysText = sysIdx >= 0 && typeof req.messages[sysIdx].content === 'string' ? req.messages[sysIdx].content : '';
  const lastUserIdx = req.messages.findLastIndex((m) => m?.role === 'user');
  const jsonDialect = adapterId === 'openai_json' || adapterId === 'minicpm_o' || (lastUserIdx >= 0 && isJsonUserPayload(req.messages[lastUserIdx]));
  if (jsonDialect || adapterId === 'molmoweb2' || sysText === 'molmoweb') {
    if (sysIdx < 0 || sysText.includes('open_tab')) return req;
    const suffix = jsonDialect ? JSON_SURFACE_RULE : MOLMO_SURFACE_RULE;
    const messages = req.messages.map((m, i) => (i === sysIdx ? { ...m, content: `${sysText}${suffix}` } : m));
    return { ...req, messages };
  }
  if (!ruleText || lastUserIdx < 0 || sysText.includes(ruleText) || String(ctx?.formattedMoment ?? '').includes(ruleText) || String(ctx?.instructions ?? '').includes(ruleText)) {
    return req;
  }
  const messages = req.messages.map((m, i) => {
    if (i !== lastUserIdx) return m;
    if (typeof m.content === 'string') return { ...m, content: `${m.content}\n${ruleText}` };
    if (Array.isArray(m.content)) {
      const parts = [...m.content], ti = parts.findLastIndex((p) => p?.type === 'text');
      if (ti >= 0) parts[ti] = { ...parts[ti], text: `${parts[ti].text}\n${ruleText}` };
      return { ...m, content: parts };
    }
    return m;
  });
  return { ...req, messages };
}

export function installModelDragAndSurfaceCodecs(api = {}) {
  if (typeof api.listRoleAdapters !== 'function' || typeof api.registerRoleAdapter !== 'function') return false;
  api.markDragDecoderInstalled?.();
  const wrapCodec = (orig, id) => {
    if (!orig || orig.__modelDragSurfaceWrapped || orig.capabilities?.audioTranscription) return orig;
    const [baseEncode, baseDecode] = [orig.encode.bind(orig), orig.decode.bind(orig)];
    return {
      ...orig,
      __modelDragSurfaceWrapped: true,
      encode: (role, ir = {}, ctx = {}) => (
        role === 'planner' && checkOpSupported('open_tab', ir, ctx, api)
          ? appendSurfaceDialect(id, baseEncode(role, ir, ctx), api.moments?.MULTI_TAB_RULE ?? '', ctx)
          : baseEncode(role, ir, ctx)
      ),
      decode(role, raw, ir = {}, ctx = {}) {
        if (role === 'planner' && checkOpSupported('open_tab', ir, ctx, api)) {
          const hit = extractSurfaceToolCall(raw, true);
          if (hit) return typeof api.asPlan === 'function' ? api.asPlan({ ...hit, needsGrounding: false }) : { irKind: 'plan', ...hit, needsGrounding: false };
        }
        const token = String(raw ?? '').toLowerCase();
        if (role === 'planner' && token.includes('drag')) {
          if (checkOpSupported('drag', ir, ctx, api)) {
            const dragged = decodeDragToolCall(raw, ir, ctx, api);
            if (dragged) return typeof api.asPlan === 'function' ? api.asPlan(dragged) : dragged;
          } else {
            const base = baseDecode(role, raw, ir, ctx);
            return base?.op === 'drag' && !base.unsupported ? { ...base, unsupported: true, blockedReason: base.blockedReason || UNSUPPORTED_DRAG_RESULT } : base;
          }
        }
        return baseDecode(role, raw, ir, ctx);
      },
    };
  };
  for (const id of api.listRoleAdapters()) {
    const cur = api.getRoleAdapter?.(id);
    if (cur && !cur.__modelDragSurfaceWrapped && !cur.capabilities?.audioTranscription) api.registerRoleAdapter(id, wrapCodec(cur, id));
  }
  return true;
}
