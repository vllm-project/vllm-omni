// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Dual-tempo gameplay role-codec extensions (`+gamePlay` & `ir.gameState.active === true`),
// newest-first `[NOW, ...BEFORE]` frame labeling, action-field decoding (`hover`, `button`,
// `holdMs`, `point + key`, `burst`), and isolated-budget `scheduleStrategistHint` (zero RegExp).
import { isSensitiveControl } from '../lib/observation_store.mjs';
import {
  asPlan, isExtraOpAdvertised, normalizePointToView,
  PERSONAL_REFUSAL, resolvePointToControl as rawResolvePointToControl, VIEW_BOX,
} from './ir.mjs';
const resolvePointToControl = (pt, controls) => {
  const h = rawResolvePointToControl(pt, controls);
  return { control: h.control, sensitive: Boolean(h.sensitive || (h.control && isSensitiveControl(h.control))) };
};

export const GAME_FRAME_ORDER_RULE = 'Image 1 = current screen (NOW — use for all coordinates); Image 2 = previous screen (BEFORE last move).';
const MOLMO_MOVE_ACTS = new Set(['mouse_move', 'move', 'hover', 'cursor_move']);
const TYPABLE_KINDS = new Set(['text field', 'number field', 'date field', 'time field', 'search field', 'field', 'dropdown', 'list', 'slider']);
const isTypable = (k = '') => { const kind = String(k ?? ''); return TYPABLE_KINDS.has(kind) || kind.includes('field'); };

export const isGameplayActive = (ir = {}) => Boolean(ir?.fixes?.gamePlay && ir?.gameState?.active === true);

function collectNewestFirstImages(ir = {}) {
  const nowImg = String(ir?.screenshotUrl ?? '').trim();
  const beforeImgs = [...new Set((ir?.extraImages ?? []).map((u) => String(u ?? '').trim()).filter((u) => u && u !== nowImg))];
  return [...(nowImg ? [nowImg] : []), ...beforeImgs];
}

function sanitizeGameStatePayload(gs = {}, frameCount = 1) {
  return {
    active: true,
    tempo: gs.tempo === 'real_time' ? 'real_time' : 'turn_based',
    ...(Array.isArray(gs.board) && gs.board.length > 0 && { board: gs.board }),
    ...(Array.isArray(gs.hud) && gs.hud.length > 0 && { hud: gs.hud }),
    lastVisualChanged: Boolean(gs.lastVisualChanged),
    ...(gs.visualSensing && { visualSensing: String(gs.visualSensing) }),
    ...(gs.visualMotion && { visualMotion: gs.visualMotion }),
    ...(Array.isArray(gs.blockedOnCurrentState) && gs.blockedOnCurrentState.length > 0 && { blockedOnCurrentState: gs.blockedOnCurrentState }),
    ...(gs.macroHint && { macroHint: String(gs.macroHint) }),
    ...(frameCount > 1 && { frameOrder: GAME_FRAME_ORDER_RULE }),
  };
}

export function encodeGameplayPlannerContent(ir = {}, basePayload = {}) {
  if (!isGameplayActive(ir)) {
    const content = [...(ir?.screenshotUrl ? [{ type: 'image_url', image_url: { url: ir.screenshotUrl } }] : []), { type: 'text', text: JSON.stringify(basePayload) }];
    return { payload: basePayload, content, sysHint: '' };
  }
  const imgs = collectNewestFirstImages(ir);
  const payload = { ...basePayload, gameState: sanitizeGameStatePayload(ir.gameState, imgs.length) };
  const imgParts = imgs.length <= 1 ? imgs.map((url) => ({ type: 'image_url', image_url: { url } })) : imgs.flatMap((url, idx) => [
    { type: 'text', text: idx === 0 ? 'Frame 1 (NOW — current screen; use for all coordinates):' : `Frame ${idx + 1} (BEFORE${idx > 1 ? ` -${idx}` : ' — previous screen'}):` },
    { type: 'image_url', image_url: { url } },
  ]);
  const sysHint = ' Gameplay fields when needed: "button":"left"|"right"|"middle","holdMs":0..2000,"point":[x,y],"burst":[{"op":"key"|"hover"|"click","key":"","point":[x,y],"holdMs":0}] (<=3). Never repeat moves in gameState.blockedOnCurrentState.';
  return { payload, content: [...imgParts, { type: 'text', text: JSON.stringify(payload) }], sysHint };
}

export function encodeQwenGameplayParts(ir = {}, promptText = '') {
  if (!isGameplayActive(ir)) {
    const after = [...(ir?.screenshotUrl ? [{ type: 'image_url', image_url: { url: ir.screenshotUrl } }] : []), ...(ir?.extraImages ?? []).map((url) => ({ type: 'image_url', image_url: { url } })), { type: 'text', text: promptText }];
    return { after, instrHint: '' };
  }
  const [imgs, gs] = [collectNewestFirstImages(ir), ir.gameState ?? {}];
  const lines = [`tempo=${gs.tempo === 'real_time' ? 'real_time' : 'turn_based'}`];
  if (imgs.length > 1) lines.push(GAME_FRAME_ORDER_RULE);
  if (Array.isArray(gs.hud) && gs.hud.length) lines.push(`HUD: ${gs.hud.join(' | ')}`);
  if (Array.isArray(gs.board) && gs.board.length && !promptText.includes(gs.board[0])) lines.push(`Board:\n${gs.board.join('\n')}`);
  if (gs.visualMotion?.mutated) lines.push(`Visual motion: dx=${gs.visualMotion.delta?.[0] ?? 0}, dy=${gs.visualMotion.delta?.[1] ?? 0}, region=${gs.visualMotion.activeRegion || 'none'}`);
  if (Array.isArray(gs.blockedOnCurrentState) && gs.blockedOnCurrentState.length) lines.push(`Blocked moves on current state (DO NOT repeat): ${gs.blockedOnCurrentState.join(', ')}`);
  if (gs.macroHint) lines.push(`Strategy hint: ${gs.macroHint}`);
  const imgParts = imgs.length <= 1 ? imgs.map((url) => ({ type: 'image_url', image_url: { url } })) : imgs.flatMap((url, i) => [
    { type: 'text', text: i === 0 ? 'Frame 1 (NOW — current screen; use for all coordinates):' : `Frame ${i + 1} (BEFORE — previous screen):` },
    { type: 'image_url', image_url: { url } },
  ]);
  const instrHint = '\n\nGameplay actions when active: {"do":"hover","at":[x,y]}, {"do":"click","on":"A","button":"right"|"middle","holdMs":120}, {"do":"key","key":"ArrowRight"|"Space"|"w","at":[x,y],"holdMs":120,"burst":[...]}.';
  return { after: [...imgParts, { type: 'text', text: `${promptText}\n\nGame state:\n${lines.join('\n')}` }], instrHint };
}

function extractRawPoint(obj = {}, view = VIEW_BOX) {
  const raw = Array.isArray(obj.point ?? obj.at ?? obj.coordinate)
    ? (obj.point ?? obj.at ?? obj.coordinate)
    : (Number.isFinite(Number(obj.x)) && Number.isFinite(Number(obj.y)) ? [Number(obj.x), Number(obj.y)] : null);
  const vp = raw ? normalizePointToView(raw, obj.coordSpace || 'view', view) : null;
  return vp ? [Math.round(vp[0]), Math.round(vp[1])] : null;
}

function decodeBurstItem(sub = {}, ir = {}) {
  const view = ir?.view ?? VIEW_BOX;
  const pt = extractRawPoint(sub, view);
  const hit = pt ? resolvePointToControl(pt, ir?.controls ?? []) : { control: null, sensitive: false };
  const rawKey = sub.key !== undefined ? sub.key : sub.k;
  return asPlan({
    op: sub.op || sub.do || sub.action || (rawKey !== undefined ? 'key' : 'wait'),
    targetId: sub.targetId ?? (typeof sub.on === 'number' ? sub.on : null),
    ...(pt && { point: pt, coordSpace: 'view' }),
    ...(rawKey !== undefined && { key: rawKey }),
    ...(Array.isArray(sub.keys) && { keys: sub.keys }),
    ...(sub.button ?? sub.btn ? { button: sub.button ?? sub.btn } : {}),
    ...((sub.holdMs ?? sub.durationMs ?? sub.ms) !== undefined && { holdMs: sub.holdMs ?? sub.durationMs ?? sub.ms }),
    ...(sub.afterMs !== undefined && { afterMs: sub.afterMs }),
    needsGrounding: false,
    blockedReason: hit.sensitive ? PERSONAL_REFUSAL : '',
    burst: null,
  });
}

export function decodeGameplayPlanFields(obj, plan, ir = {}) {
  if (!obj || typeof obj !== 'object' || !plan) return plan;
  const view = ir?.view ?? VIEW_BOX;
  const burst = Array.isArray(obj.burst) && obj.burst.length > 0
    ? obj.burst.slice(0, 3).filter((s) => s && typeof s === 'object').map((s) => decodeBurstItem(s, ir))
    : plan.burst ?? null;
  const rawOp = String(obj.op ?? obj.do ?? obj.action ?? plan.op ?? 'wait').trim();
  const adoptFirst = rawOp.toLowerCase() === 'burst' && burst?.length > 0;
  const seed = adoptFirst ? burst[0] : plan;
  const pt = plan.point ?? extractRawPoint(obj, view) ?? seed.point ?? null;
  const hit = pt ? resolvePointToControl(pt, ir?.controls ?? []) : { control: null, sensitive: false };
  const macroText = typeof (obj.macroHint ?? obj.hint) === 'string' ? String(obj.macroHint ?? obj.hint).trim() : '';
  const merged = asPlan({
    ...seed,
    ...(pt && { point: pt, coordSpace: seed.coordSpace || 'view' }),
    ...((obj.button ?? obj.btn) !== undefined && { button: obj.button ?? obj.btn }),
    ...(rawOp.toLowerCase() === 'right_click' && { button: 'right' }),
    ...(rawOp.toLowerCase() === 'middle_click' && { button: 'middle' }),
    ...((obj.holdMs ?? obj.durationMs ?? obj.ms) !== undefined && { holdMs: obj.holdMs ?? obj.durationMs ?? obj.ms }),
    ...(obj.afterMs !== undefined && { afterMs: obj.afterMs }),
    ...(macroText && !seed.rationale && { rationale: macroText }),
    ...(macroText && { macroHint: macroText }),
    ...(hit.sensitive && !seed.blockedReason && { blockedReason: PERSONAL_REFUSAL }),
    burst,
  });
  const needsGrounding = merged.op === 'hover'
    ? (merged.targetId == null && !merged.point && !merged.targetSpec)
    : merged.op === 'key' ? false : merged.needsGrounding;
  return merged.needsGrounding === needsGrounding ? merged : { ...merged, needsGrounding };
}

function parseMolmoToolCall(raw) {
  const s = String(raw ?? ''), low = s.toLowerCase(), i = low.indexOf('<tool_call>');
  if (i === -1) return null;
  const j = low.indexOf('</tool_call>', i + 11), body = (j === -1 ? s.slice(i + 11) : s.slice(i + 11, j)).trim();
  if (!body) return null;
  try {
    const parsed = JSON.parse(body), inner = parsed?.arguments ?? parsed;
    const args = typeof inner === 'string' ? JSON.parse(inner) : inner;
    return args && typeof args === 'object' ? { args, thought: s.slice(0, i).trim().slice(0, 200) } : null;
  } catch { return null; }
}

export function wrapMolmoGameplayCodec(baseMolmo) {
  return {
    ...baseMolmo,
    capabilities: { ...baseMolmo.capabilities, singleImageOnly: true, multiImage: false },
    encode(role, ir = {}, ctx = {}) {
      if (!isGameplayActive(ir) || (role !== 'planner' && role !== 'grounder')) return baseMolmo.encode(role, ir, ctx);
      const req = baseMolmo.encode(role, { ...ir, extraImages: [] }, ctx);
      const gs = ir.gameState ?? {}, vm = gs.visualMotion;
      const parts = [];
      if (vm) parts.push(`visualMotion: dx=${vm.delta?.[0] ?? 0}, dy=${vm.delta?.[1] ?? 0}, activeRegion=${vm.activeRegion || 'none'}, changedCells=${vm.changedCells ?? 0}`);
      if (role === 'planner') {
        if (Array.isArray(gs.hud) && gs.hud.length) parts.push(`HUD: ${gs.hud.join(' | ')}`);
        if (Array.isArray(gs.blockedOnCurrentState) && gs.blockedOnCurrentState.length) parts.push(`Blocked moves (do NOT repeat): ${gs.blockedOnCurrentState.join(', ')}`);
        if (gs.macroHint) parts.push(`Strategy: ${gs.macroHint}`);
      }
      if (!parts.length || !Array.isArray(req?.messages)) return req;
      const messages = req.messages.map((m, idx) => {
        if (idx !== req.messages.length - 1 || !Array.isArray(m?.content)) return m;
        const content = [...m.content], ti = content.findLastIndex((p) => p?.type === 'text');
        if (ti >= 0) content[ti] = { ...content[ti], text: `${content[ti].text}\nHint: Game (${gs.tempo || 'turn_based'}) ${parts.join(' | ')}` };
        return { ...m, content };
      });
      return { ...req, messages };
    },
    decode(role, raw, ir = {}, ctx = {}) {
      const base = baseMolmo.decode(role, raw, ir, ctx);
      if (role !== 'planner') return base;
      const tc = parseMolmoToolCall(raw);
      if (!tc) return base;
      const { args, thought } = tc, act = String(args.action ?? args.do ?? '').trim().toLowerCase();
      const rawPt = args.coordinate ?? args.coordinates ?? args.point ?? (args.x != null && args.y != null ? [args.x, args.y] : null);
      const vp = Array.isArray(rawPt) && rawPt.length >= 2 ? normalizePointToView([Number(rawPt[0]), Number(rawPt[1])], 'norm1000', ir.view ?? VIEW_BOX) : null;
      const pt = vp ? [Math.round(vp[0]), Math.round(vp[1])] : null;
      const hit = pt ? resolvePointToControl(pt, ir.controls ?? []) : { control: null, sensitive: false };
      if (MOLMO_MOVE_ACTS.has(act) && isExtraOpAdvertised('hover', ir, ctx)) {
        return decodeGameplayPlanFields(args, asPlan({ op: 'hover', targetId: hit.control?.n ?? null, point: pt, coordSpace: pt ? 'view' : null, rationale: thought, needsGrounding: !pt && !hit.control, blockedReason: hit.sensitive ? PERSONAL_REFUSAL : '' }), ir);
      }
      if (act === 'key' && isGameplayActive(ir)) {
        const chord = [args.keys ?? args.key ?? []].flat().map((k) => (k === ' ' ? 'Space' : String(k).trim())).filter(Boolean).join('+');
        const hasFocusedField = (ir.controls ?? []).some((c) => c.n > 0 && !c.out && isTypable(c.kind) && Boolean(c.isFocused || c.focused));
        if (chord && !isTypable(hit.control?.kind) && !hasFocusedField) {
          return decodeGameplayPlanFields({ ...args, point: pt }, asPlan({ op: 'key', key: chord, ...(pt && { point: pt, coordSpace: 'view' }), rationale: thought, blockedReason: hit.sensitive ? PERSONAL_REFUSAL : '' }), ir);
        }
      }
      return decodeGameplayPlanFields({ ...args, ...(pt && !base.point && { point: pt }) }, base, ir);
    },
  };
}

export function scheduleStrategistHint({ node, ir = {}, ctx = {}, signal = null, generation = 0, maxHintChars = 160, onHint = null } = {}) {
  const ctrl = new AbortController();
  const abort = () => { if (!ctrl.signal.aborted) ctrl.abort(signal?.reason ?? 'aborted'); };
  if (signal?.aborted) abort();
  else signal?.addEventListener?.('abort', abort, { once: true });
  const budget = { calls: 0, maxCalls: 1 };
  const promise = (async () => {
    if (ctrl.signal.aborted || typeof node !== 'function') return '';
    const promptIr = { ...ir, jobText: `Give one short tactical gameplay hint (<= 20 words) for: ${ir.jobText || 'play the current game'}` };
    const out = await node(promptIr, { ...ctx, role: 'strategist', budget, signal: ctrl.signal, skipCritic: true, conciseAction: true });
    if (ctrl.signal.aborted) return '';
    const text = (typeof out === 'string' ? out : String(out?.macroHint ?? out?.hint ?? out?.rationale ?? out?.text ?? '')).trim().slice(0, maxHintChars);
    if (text && typeof onHint === 'function') onHint(text, generation);
    return text;
  })().catch(() => '').finally(() => signal?.removeEventListener?.('abort', abort));
  return Object.assign(promise, { promise, abort, signal: ctrl.signal, budget, generation });
}
