// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { randomUUID } from 'node:crypto';

export const FORBIDDEN_MCP_TOOLS = Object.freeze([
  'run_task', 'execute_goal', 'autonomous_run', 'openskydive_act',
  'bash', 'sh', 'zsh', 'powershell', 'cmd', 'exec', 'shell', 'terminal',
]);
const skydive = name => 'openskydive_' + name;
const generic = ['act', 'computer_act', 'act_point', 'act_element'];
const primitives = ['click', 'type_text', 'insert_text', 'press', 'press_key', 'key_press', 'scroll', 'drag', 'move',
  'hover', 'mouse_move', 'mouse_down', 'mouse_up', 'mouse_click', 'peek_scope'];
const lowLevel = new Set([...generic, ...primitives, 'read_state', 'computer_read', 'check_state', 'computer_check',
  ...['observe', 'screenshot', ...primitives].map(skydive)]);
const actions = ['click', 'hover', 'type', 'key', 'key_down', 'key_up', 'mouse_move', 'mouse_down', 'mouse_up', 'wheel'];
const error = code => Object.assign(new Error(code), { code });
const blocked = () => { throw error('SUBAGENT_DELEGATION_FORBIDDEN'); };
function allowedName(name) {
  const lower = String(name).trim().toLowerCase();
  if (FORBIDDEN_MCP_TOOLS.includes(lower) || lower.startsWith('autonomous_') || lower.startsWith('run_agent') ||
      !lowLevel.has(name)) blocked();
}
function guard(name, args) {
  allowedName(name);
  if (generic.includes(name) && !actions.includes(args.action)) blocked();
  const keys = ['action', 'elementId', 'button', 'key', 'modifiers', 'x', 'y', 'dy', 'text', 'repeat', 'code', 'vk',
    'start_x', 'start_y', 'end_x', 'end_y', 'direction', 'amount', 'actionId'];
  for (const [k, v] of Object.entries(args)) {
    if (!keys.includes(k) || !['undefined', 'string', 'number', 'boolean'].includes(typeof v)) blocked();
  }
}

export function createJsonRpcStdioMcpClient({
  stdin, stdout, clientInfo = { name: 'vlive-nmk-host-bridge', version: '1.0.0' }, timeoutMs = 3000, onClose = null,
} = {}) {
  if (!stdin?.write || !stdout?.on || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2147483647) throw new TypeError('Invalid MCP stream');
  let buffer = '', seq = 0, closed = false, startup, tools = Object.freeze([]);
  const pending = new Map();
  function settle(id, value, failure) {
    const slot = pending.get(id);
    if (!slot) return;
    clearTimeout(slot.timer);
    pending.delete(id);
    if (failure) slot.reject(failure);
    else slot.resolve(value);
  }
  function close() {
    if (closed) return;
    closed = true;
    for (const id of pending.keys()) settle(id, null, error('MCP_CLOSED'));
    stdout.off('data', receive);
    stdin.end?.();
    onClose?.();
  }
  function send(message) {
    if (closed) throw error('MCP_CLOSED');
    stdin.write(JSON.stringify({ jsonrpc: '2.0', ...message }) + '\n', e => { if (e) close(); });
  }
  function receive(chunk) {
    buffer += chunk;
    if (buffer.length > 33554432) return close();
    let cut;
    while (!closed && (cut = buffer.indexOf('\n')) >= 0) {
      const line = buffer.slice(0, cut).trim();
      buffer = buffer.slice(cut + 1);
      if (!line) continue;
      try {
        const msg = JSON.parse(line);
        if (msg?.jsonrpc !== '2.0' || msg.id == null) continue;
        if (typeof msg.method === 'string') {
          send({ id: msg.id, ...(msg.method === 'ping' ? { result: {} } : { error: { code: -32601, message: 'Unsupported' } }) });
        } else settle(msg.id, msg.result, msg.error || msg.result == null ? error('MCP_RPC_ERROR') : null);
      } catch { close(); }
    }
  }
  stdout.setEncoding('utf8');
  stdout.on('data', receive);
  for (const stream of [stdin, stdout]) { stream.once('error', close); stream.once('close', close); }
  stdout.once('end', close);
  function request(method, params) {
    return new Promise((resolve, reject) => {
      const id = ++seq, timer = setTimeout(() => settle(id, null, error('MCP_TIMEOUT')), timeoutMs);
      pending.set(id, { resolve, reject, timer });
      try { send({ id, method, params }); } catch (e) { settle(id, null, e); }
    });
  }
  async function start() {
    const protocolVersion = '2024-11-05';
    const init = await request('initialize', { protocolVersion, capabilities: {}, clientInfo });
    if (init.protocolVersion && init.protocolVersion !== protocolVersion) throw error('MCP_PROTOCOL_MISMATCH');
    send({ method: 'notifications/initialized' });
    const entries = [], seen = new Set();
    let cursor;
    do {
      if (seen.has(cursor) || seen.size >= 64) throw error('MCP_INVALID_CURSOR');
      seen.add(cursor);
      const page = await request('tools/list', cursor ? { cursor } : {});
      entries.push(...page.tools.filter(t => typeof t?.name === 'string').map(t => Object.freeze(t)));
      cursor = page.nextCursor;
    } while (cursor);
    return tools = Object.freeze(entries);
  }
  const connect = () => startup ??= start();
  async function callTool(name, args = {}) {
    allowedName(name);
    const copy = structuredClone(args);
    guard(name, copy);
    await connect();
    if (!tools.some(t => t.name === name)) throw error('MCP_MISSING_TOOL');
    const result = await request('tools/call', { name, arguments: copy });
    if (result.isError) throw error('MCP_TOOL_ERROR');
    return result;
  }
  return Object.freeze({ connect, callTool, listTools: connect, get tools() { return tools; }, close });
}

function bounds(n, w, h, scale, dx, dy) {
  const r = n.box ?? n.frame ?? n.bounds ?? n.rect ?? n.boundingRectangle ?? n.BoundingRectangle ?? n.AXFrame ?? n;
  const p = r.origin ?? r, s = r.size ?? r;
  const x = p.x ?? p.left ?? p.X ?? p.Left ?? r[0], y = p.y ?? p.top ?? p.Y ?? p.Top ?? r[1];
  const right = r.right ?? r.Right ?? x + (s.w ?? s.width ?? s.Width ?? r[2]);
  const bottom = r.bottom ?? r.Bottom ?? y + (s.h ?? s.height ?? s.Height ?? r[3]);
  if (![x, y, right, bottom].every(Number.isFinite)) return { box: null };
  const l = Math.max(x, 0), t = Math.max(y, 0), width = Math.min(w, right) - l, height = Math.min(h, bottom) - t;
  if (width <= 0 || height <= 0) return { box: null };
  const box = [dx + l * scale, dy + t * scale, width * scale, height * scale];
  return { box: box.map(Math.round), x: Math.round(box[0] + box[2] / 2), y: Math.round(box[1] + box[3] / 2),
    w: Math.round(box[2]), h: Math.round(box[3]) };
}
export function normalizeDesktopAxControls(rawNodes = [], {
  surfaceWidth = 1920, surfaceHeight = 1080, viewWidth = 640, viewHeight = 480, focusedElementId, isSensitiveFocus = false,
} = {}) {
  if (![surfaceWidth, surfaceHeight, viewWidth, viewHeight].every(n => Number.isFinite(n) && n > 0)) throw error('BAD_VIEW');
  const scale = Math.min(viewWidth / surfaceWidth, viewHeight / surfaceHeight), result = [];
  const dx = (viewWidth - surfaceWidth * scale) / 2, dy = (viewHeight - surfaceHeight * scale) / 2;
  const stack = (Array.isArray(rawNodes) ? rawNodes : [rawNodes]).map(n => [n, null]).reverse(), seen = new Set();
  while (stack.length) {
    const [item, privateOwner, of] = stack.pop();
    if (!item || typeof item !== 'object' || seen.has(item)) continue;
    if (seen.size >= 20000) throw error('AX_TREE_TOO_LARGE');
    seen.add(item);
    const n = { ...item.attributes, ...item };
    const children = n.children ?? n.AXChildren ?? n.nodes ?? n.elements;
    const id = n.elementId ?? n.id ?? n.AXIdentifier ?? n.automationId ?? n.AutomationId ?? n.nodeId;
    const focused = !!(n.focused || n.hasKeyboardFocus || n.HasKeyboardFocus || n.AXFocused || n.isFocused ||
      focusedElementId != null && id === focusedElementId);
    function descend(owner, context = of) {
      if (Array.isArray(children)) for (let i = children.length - 1; i >= 0; i--) stack.push([children[i], owner, context]);
    }
    // Secure controls can expose plain-text descendants. Keep only their focus on the owning field.
    if (privateOwner) { privateOwner.focused ||= focused; descend(privateOwner); continue; }
    const role = [n.role, n.roleName, n.kind, n.className, n.AXRole, n.subrole, n.AXSubrole, n.type, n.controlType, n.ControlType]
      .filter(Boolean).join(' ').toLowerCase();
    const label = String(n.name || n.label || n.title || n.AXTitle || n.AXDescription || n.Name || n.description || '');
    const personal = n.secure === true || n.isPassword === true || n.IsPassword === true || n.isPersonal === true ||
      n.redacted === true || n.protected === true || n.isSecure === true || role.includes('password') || role.includes('secure') || role.includes('credential');
    const button = ['button', 'menu', 'check', 'link', 'radio'].some(s => role.includes(s));
    const field = personal || n.isEditable === true || (!button && !role.includes('static') &&
      ['field', 'text', 'entry', 'edit', 'document'].some(s => role.includes(s)));
    const risk = n.risk ?? 'safe_ui';
    const asks = n.asks === true || n.requiresConfirmation === true || n.isPurchase === true || n.isPrivilegeEscalation === true ||
      n.isDestructive === true || n.priceAmount != null || ['irreversible_commit', 'destructive_delete', 'security_bypass'].includes(risk);
    const sensitive = personal || field && (isSensitiveFocus || ['one-time-code', 'current-password', 'new-password',
      'cc-number', 'cc-csc'].includes(n.autocomplete));
    const parent = label && (['group', 'container', 'row', 'window', 'panel', 'section', 'listitem'].some(s => role.includes(s)) ||
      !role && children) ? label : of;
    if (!field && !button && !asks) { descend(null, parent); continue; }
    const value = String(n.value ?? n.AXValue ?? n.Value ?? '');
    const safe = v => ['number', 'string'].includes(typeof v) && !(sensitive && value && String(v).includes(value));
    const index = result.length + 1, elementId = safe(id) ? id : undefined;
    result.push({ n: index, tag: String(safe(n.tag) ? n.tag : elementId ?? index), elementId,
      kind: field ? 'field' : role.includes('link') ? 'link' : 'button', name: sensitive ? 'Private field' : label,
      isEditable: field, isPersonal: sensitive, value: field && !sensitive ? value : '',
      ...(!sensitive && safe(n.priceAmount) && { priceAmount: n.priceAmount }),
      focused, asks, risk, of: of ?? n.of ?? n.ownerContext ?? '', ...bounds(n, surfaceWidth, surfaceHeight, scale, dx, dy) });
    descend(sensitive ? result.at(-1) : null, parent);
  }
  return result;
}
function unpack(raw) {
  if (raw?.isError) throw error('MCP_TOOL_ERROR');
  let result = {}, blackout = false, focus = false;
  function merge(data) {
    if (!data || typeof data !== 'object') return;
    for (const part of [data, data.state, data.windowState]) if (part) {
      blackout ||= denied(part);
      focus ||= !!part.isSensitiveFocus;
      result = { ...result, ...part };
    }
  }
  merge(raw);
  if (Array.isArray(raw?.content)) for (const block of raw.content) {
    if (block.type === 'text') {
      try { merge(JSON.parse(block.text)); } catch { /* Prose cannot attest a change. */ }
    }
    if (block.type === 'image' && typeof block.data === 'string') {
      result.pictureDataUrl = 'data:' + block.mimeType + ';base64,' + block.data;
    }
  }
  merge(raw?.structuredContent);
  if (!blackout && (result.ok === false || result.success === false)) throw error('MCP_TOOL_ERROR');
  return { ...result, accessDenied: blackout, isSensitiveFocus: focus };
}
const denied = state => !!(state.accessDenied || state.privacyBlackout || state.excludedApp);
const unchanged = () => ({ changed: false, receiptText: '', dispatched: false });
function receipt(value) {
  const c = value.checkReceipt ?? value;
  return { changed: c.changed === true, receiptText: typeof c.receiptText === 'string' ? c.receiptText : '' };
}

async function desktop(options, jiuwen) {
  const { mcpClient, os, width, height, id } = options;
  const listing = await mcpClient.connect();
  const result = listing?.tools ?? (Array.isArray(listing) ? listing : mcpClient.tools ?? await mcpClient.listTools());
  const tools = result?.tools ?? result;
  const names = new Map(tools.map(t => [t.name ?? t, t]));
  const pick = (...aliases) => aliases.find(name => names.has(name));
  const find = (...a) => pick(...(jiuwen ? a : a.map(skydive)));
  const read = jiuwen ? pick('read_state', 'computer_read') : find('observe', 'screenshot');
  if (!read) throw error('MCP_MISSING_TOOL');
  const act = jiuwen && pick('act', 'computer_act'), check = jiuwen && pick('check_state', 'computer_check');
  const element = jiuwen && (pick('act_element') ?? act), prop = t => names.get(t)?.inputSchema?.properties;
  const declared = t => names.get(t)?.supportedOps ?? names.get(t)?.capabilities?.supportedOps ?? prop(t)?.action?.enum;
  const supports = (t, op, fallback = false) => !!t && (declared(t) == null ? fallback :
    Array.isArray(declared(t)) && declared(t).includes(op));
  const text = find('insert_text', 'type_text'), key = find('press_key', 'press', 'key_press'), wheel = find('scroll');
  const move = find('move', 'mouse_move', 'hover'), press = find('mouse_down'), lift = find('mouse_up');
  const click = find('click', 'mouse_click', 'act_point'), drag = find('drag'), paired = move && press && lift;
  const rawDrag = ['mouse_down', 'mouse_move', 'mouse_up'].every(op => supports(act, op));
  const spec = names.get(element);
  const canType = supports(element, 'type', !!(spec?.supportsText || spec?.capabilities?.text || prop(element)?.text));
  const directed = ['click', 'hover', 'type'].filter(k => k === 'type' ? canType : supports(element, k, k === 'click'));
  const ops = { click: supports(click, 'click', true) || directed.includes('click') || paired || rawDrag,
    hover: move || directed.includes('hover') || supports(act, 'mouse_move'), drag: drag || paired || rawDrag,
    type: text || canType, key: key || supports(act, 'key_down') && supports(act, 'key_up'), scroll: wheel || supports(act, 'wheel') };
  const limits = [options.supportedOps, options.capabilities?.supportedOps, options.surfaceCapabilities?.supportedOps,
    listing?.supportedOps, result?.supportedOps, mcpClient.capabilities?.supportedOps].filter(Array.isArray);
  const enabled = Object.keys(ops).filter(k => ops[k] && limits.every(list => list.includes(k)));
  const directedOps = Object.freeze(directed.filter(k => enabled.includes(k)));
  const capabilities = Object.freeze({ kind: 'desktop', os, width, height, id, singleUseObservation: false,
    driverKind: jiuwen ? 'openjiuwen_mcp' : 'openskydive_mcp', hasAccessibilityTree: jiuwen || read === skydive('observe'),
    supportedOps: Object.freeze([...enabled, 'wait']), supportsDirectedElementAct: !!directedOps.length, directedOps });
  let frame, prior, down, cursor = { x: 0, y: 0 };
  async function call(tool, args = {}) {
    if (!names.has(tool)) throw error('MCP_MISSING_TOOL');
    guard(tool, args);
    return unpack(await mcpClient.callTool(tool, args));
  }
  function scope(raw, publish) {
    const r = { ...options, ...raw.source, ...raw.scope, ...raw }, windowId = r.windowId ?? r.window?.id ?? id;
    const title = r.windowTitle ?? r.window?.title, doc = r.documentId ?? r.docId;
    const replaced = prior && (prior.windowId !== windowId || (!r.windowId && title != null && prior.title !== title));
    const windowGeneration = r.windowGeneration ?? (prior?.windowGeneration ?? 1) + Number(!!replaced);
    const changed = prior && (replaced || windowGeneration !== prior.windowGeneration || doc != null && doc !== prior.doc);
    const docGeneration = r.docGeneration ?? (prior?.docGeneration ?? 1) + Number(!!changed);
    if (publish) prior = { windowId, windowGeneration, docGeneration, title, doc };
    const tree = r.nodes ?? r.axTree ?? r.accessibilityTree ?? r.controls ?? r.elements ?? r.tree ?? r.uiTree;
    const controls = denied(r) ? [] : normalizeDesktopAxControls(tree, { surfaceWidth: width, surfaceHeight: height,
      focusedElementId: r.focusedElementId, isSensitiveFocus: r.isSensitiveFocus });
    const focus = controls.find(c => c.focused);
    // When a peer also returns fresh controls, reject changed targets and approvals even within the same window.
    const targets = list => JSON.stringify(list.map(c =>
      [c.elementId, c.tag, c.kind, c.of, c.box, c.focused, c.asks, c.risk, c.isPersonal, c.priceAmount, c.asks && c.name]));
    if (!publish && frame && tree && targets(controls) !== targets(frame.controls)) throw error('MCP_SCOPE_CHANGED');
    return { ...(publish && { controls }), envInstanceId: r.envInstanceId ?? id, surfaceKey: r.surfaceKey ?? 'window:' + windowId,
      windowId, windowGeneration, docGeneration, taskRevision: r.taskRevision ?? 0, origin: r.origin ?? [0, 0],
      units: r.units ?? 'px', scale: r.scale ?? 1, focusedWindowId: r.focusedWindowId ?? windowId,
      focusedElementId: r.focusedElementId ?? focus?.elementId ?? null, windowTitle: String(title ?? ''),
      isSensitiveFocus: !!r.isSensitiveFocus || controls.some(c => c.focused && c.isPersonal) };
  }
  async function peekScope() {
    const live = options.peekScope ? await options.peekScope() : mcpClient.peekScope ? await mcpClient.peekScope() :
      await call(find('peek_scope') ?? read);
    if (!live || typeof live !== 'object') throw error('MISSING_SCOPE');
    const raw = unpack(live);
    return { ...scope(raw, false), accessDenied: denied(raw) };
  }
  function blackout() {
    down = null;
    return frame = { accessDenied: true, pictureDataUrl: '', controls: [], windowTitle: '', isSensitiveFocus: true };
  }
  async function observe() {
    frame = null;
    const raw = await call(read), src = scope(raw, true), obsId = randomUUID();
    const ids = { ...src, obsId, observationId: obsId, observation_id: obsId };
    if (denied(raw)) return frame = { ...ids, ...blackout(), hasImage: false };
    const shot = raw.pictureDataUrl ?? raw.screenshotDataUrl ?? raw.screenshot?.dataUrl ?? raw.screenshot ?? '';
    const pictureDataUrl = typeof shot === 'string' ? shot : '';
    return frame = { ...ids, accessDenied: false, pictureDataUrl, hasImage: !!pictureDataUrl, rgba: raw.rgba };
  }
  function ready() {
    if (!frame || frame.accessDenied) throw error('protected_window_blocked');
  }
  async function issue(tool, args) {
    const result = await call(tool, args);
    if (denied(result)) { blackout(); throw error('protected_window_blocked'); }
    if (!check) return receipt(result.checkReceipt ?? {});
    const verified = await call(check, result.actionId == null ? {} : { actionId: result.actionId });
    if (denied(verified)) { blackout(); throw error('protected_window_blocked'); }
    return receipt(verified);
  }
  async function actElement({ do: op, elementId, text, button, approvedCommit }) {
    ready();
    const action = op === 'dictate' ? 'type' : op;
    if (!element || !enabled.includes(action) || !capabilities.directedOps.includes(action)) blocked();
    const targets = frame.controls.filter(c => c.elementId != null && c.elementId === elementId);
    if (targets.length !== 1) throw error('unknown_element');
    if (targets[0].isPersonal || frame.isSensitiveFocus) throw error('sensitive_control');
    if (targets[0].asks && approvedCommit !== true) throw error('AWAITING_CONFIRMATION');
    const args = { action, elementId };
    if (action === 'type') args.text = text;
    if (action === 'click') args.button = button ?? 'left';
    return issue(element, args);
  }
  async function insertText(value) {
    ready();
    if (frame.isSensitiveFocus || typeof value !== 'string') throw error('sensitive_control');
    if (!enabled.includes('type')) blocked();
    return text ? issue(text, { text: value }) : issue(element, { action: 'type', text: value });
  }
  async function sendEvent(event) {
    const { type, x = cursor.x, y = cursor.y, button = 'left', modifiers = 0, dy, operation } = event;
    const up = type === 'mouse_up' || type === 'key_up';
    if (!up) ready();
    if (!up && operation && !enabled.includes(operation)) throw error('unsupported_operation');
    if (!actions.slice(4).includes(type)) blocked();
    if (type.startsWith('mouse_')) cursor = { x, y };
    const pointer = operation === 'drag' ? drag : supports(click, 'click', true) && click;
    const aim = ['hover', 'key'].includes(operation);
    if (type === 'mouse_move' && aim && move) return issue(move, { x, y });
    if (!pointer && !aim && paired && type.startsWith('mouse_')) {
      return issue(type === 'mouse_move' ? move : type === 'mouse_down' ? press : lift,
        type === 'mouse_move' ? { x, y } : { x, y, button });
    }
    if (act && (type.startsWith('mouse_') ? (aim || !pointer) : type === 'wheel' ? !wheel : !key)) {
      const action = type === 'mouse_move' && aim && !supports(act, type) ? 'hover' : type;
      if (!supports(act, action)) throw error('MCP_MISSING_TOOL');
      const fields = { action };
      for (const k of ['x', 'y', 'button', 'key', 'modifiers', 'code', 'vk', 'repeat', 'dy']) {
        if (event[k] != null) fields[k] = event[k];
      }
      return issue(act, fields);
    }
    if (type === 'mouse_move') {
      if (down) down.moved ||= down.x !== x || down.y !== y;
      else if (aim) throw error('MCP_MISSING_TOOL');
    } else if (type === 'mouse_down') {
      if (down) throw error('button_held');
      down = { x, y, button, moved: false };
    } else if (type === 'mouse_up') {
      const start = down;
      down = null;
      if (!start || start.button !== button || event.emergency) return unchanged();
      ready();
      if (start.moved || start.x !== x || start.y !== y || operation === 'drag') {
        return issue(drag, { start_x: start.x, start_y: start.y, end_x: x, end_y: y, button });
      }
      return issue(click, { x, y, button, ...(click === 'act_point' && { action: 'click' }) });
    } else if (type === 'key_down') {
      const chord = ['alt', 'ctrl', 'meta', 'shift'].filter((_, i) => modifiers & (1 << i));
      return issue(key, { key: [...chord, event.key === ' ' ? 'space' : event.key].join('+') });
    } else if (type === 'wheel' && dy) {
      return issue(wheel, { x, y, direction: dy > 0 ? 'down' : 'up', amount: Math.abs(dy) });
    }
    return unchanged();
  }
  return Object.freeze({ capabilities, observe, actElement, sendEvent, insertText, peekScope,
    get windowTitle() { return frame?.windowTitle; }, get accessDenied() { return frame?.accessDenied; },
    releaseAll() { down = null; }, close() { down = null; return mcpClient.close?.(); } });
}

export async function createOpenJiuwenMcpBackend({ os = 'linux', width = 1920, height = 1080, id = 'surface:openjiuwen', ...other } = {}) {
  return desktop({ ...other, os, width, height, id }, true);
}
export async function createOpenSkydiveMcpBackend({ os = 'macos', width = 1920, height = 1080, id = 'surface:openskydive', ...other } = {}) {
  return desktop({ ...other, os, width, height, id }, false);
}
