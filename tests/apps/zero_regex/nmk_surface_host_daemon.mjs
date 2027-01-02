// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createHash, randomUUID, timingSafeEqual } from 'node:crypto';
import { createServer } from 'node:http';
class HostError extends Error {}
const fail = (code, status = 400, preInputRefused = true) => { throw Object.assign(new HostError(code), { code, status, preInputRefused }); };
const buttons = ['left', 'middle', 'right'];
const keyNames = ['Enter', 'Escape', 'Tab', 'Backspace', 'Delete', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', ' '];
const xkeys = ['Return', 'Escape', 'Tab', 'BackSpace', 'Delete', 'Up', 'Down', 'Left', 'Right', 'space'];
const qkeys = ['ret', 'esc', 'tab', 'backspace', 'delete', 'up', 'down', 'left', 'right', 'spc'];
const macChars = 'asdfhgzxcv bqweryt123465=97-80]ou[ip lj k;___nm';
function keyInfo({ key, modifiers = 0 }) {
  if (typeof key !== 'string' || [...key].some(c => c.charCodeAt(0) > 127) || ![0, 2, 4, 8].includes(modifiers)) fail('invalid_key');
  const k = key.toLowerCase(), index = keyNames.indexOf(key);
  const fn = ['F1', 'F2', 'F3', 'F4', 'F6', 'F7', 'F8', 'F9', 'F10'].includes(key) ? Number(key.slice(1)) : 0;
  if (index < 0 && !fn && !(k.length === 1 && 'abcdefghijklmnopqrstuvwxyz0123456789'.includes(k))) fail('invalid_key');
  if ((modifiers === 4 && k !== 'a') || (modifiers === 2 && !['a', 'y', 'z'].includes(k))) fail('disallowed_shortcut_chord');
  const vk = [13, 27, 9, 8, 46, 38, 40, 37, 39, 32][index] ?? (fn ? 111 + fn : k.toUpperCase().charCodeAt(0));
  const mac = [36, 53, 48, 51, 117, 126, 125, 123, 124, 49][index] ??
    (fn ? [0, 122, 120, 99, 118, 96, 97, 98, 100, 101, 109][fn] : macChars.indexOf(k));
  const code = key === ' ' ? 'Space' : index >= 0 || fn ? key : vk < 58 ? 'Digit' + k : 'Key' + k.toUpperCase();
  return { vk, mac, code, q: qkeys[index] ?? k, x: xkeys[index] ?? (fn ? key : k),
    modifier: ({ 2: 'ctrl', 4: 'meta_l', 8: 'shift' })[modifiers] };
}
// This describes host API calls only. It never starts a process or evaluates command text.
export function buildOsActionCommands(osKind, event, { display = ':99', width = 1920, height = 1080 } = {}) {
  const { type, x, y, button = 'left', text, dy, modifiers = 0 } = event;
  const typing = ['type', 'insert_text', 'text'].includes(type), key = ['key_down', 'key_up'].includes(type);
  const down = type.endsWith('_down'), move = type === 'mouse_move', wheel = type === 'wheel';
  if (!typing && !key && !move && !wheel && !['mouse_down', 'mouse_up'].includes(type)) fail('unsupported_event');
  if (typing && (typeof text !== 'string' || text.includes('\0') || text.length > 16384)) fail('invalid_text');
  if (!buttons.includes(button) || (wheel && !Number.isFinite(dy))) fail('invalid_pointer');
  if (move && (![x, y, width, height].every(Number.isSafeInteger) || x < 0 || x >= width || y < 0 || y >= height)) fail('invalid_point');
  const k = key && keyInfo(event), index = buttons.indexOf(button), up = dy < 0;
  const axis = (v, n, max) => Math.round(v * max / Math.max(1, n - 1));
  if (wheel && dy === 0) return [];
  if (osKind === 'linux_x11') {
    const mod = k.modifier === 'meta_l' ? 'Super_L' : k.modifier;
    const args = typing ? ['type', '--', text] : key ? [down ? 'keydown' : 'keyup', mod ? mod + '+' + k.x : k.x] :
      move ? ['mousemove', String(x), String(y)] : wheel ? ['click', up ? '4' : '5'] :
      [down ? 'mousedown' : 'mouseup', String(index + 1)];
    return [{ file: 'xdotool', args, argv: ['xdotool', ...args], env: { DISPLAY: display } }];
  }
  if (osKind === 'macos_quartz') {
    if (typing) return [{ api: 'CGEventKeyboardSetUnicodeString', text }];
    if (key) return [{ api: 'CGEventCreateKeyboardEvent', keyCode: k.mac, down, flags: ({ 2: 262144, 4: 1048576, 8: 131072 })[modifiers] ?? 0 }];
    if (wheel) return [{ api: 'CGEventCreateScrollWheelEvent', pixels: -dy }];
    return [{ api: 'CGEventCreateMouseEvent', type, x, y, button: [0, 2, 1][index] }];
  }
  if (osKind === 'windows_win32') {
    const stroke = (wVk, dwFlags, wScan = 0) => ({ api: 'SendInput', kind: 'KEYBOARD', wVk, wScan, dwFlags });
    if (typing) return text.split('').flatMap(c => [stroke(0, 4, c.charCodeAt(0)), stroke(0, 6, c.charCodeAt(0))]);
    if (key) {
      const entries = [stroke(k.vk, (down ? 0 : 2) | (event.key.startsWith('Arrow') || k.vk === 46 ? 1 : 0))];
      if (k.modifier) entries[down ? 'unshift' : 'push'](stroke(({ 2: 17, 4: 91, 8: 16 })[modifiers], down ? 0 : 2));
      return entries;
    }
    const dwFlags = move ? 32769 : wheel ? 2048 : [2, 32, 8][index] * (down ? 1 : 2);
    return [{ api: 'SendInput', kind: 'MOUSE', dwFlags, mouseData: wheel ? -dy : 0,
      dx: move ? axis(x, width, 65535) : 0, dy: move ? axis(y, height, 65535) : 0 }];
  }
  if (osKind !== 'vm_qmp') fail('unsupported_os');
  const btn = (button, down) => ({ type: 'btn', data: { button, down } });
  const press = (data, down) => ({ type: 'key', data: { key: { type: 'qcode', data }, down } });
  const events = [];
  if (typing) {
    for (const c of text) {
      const { q } = keyInfo({ key: c === '\n' ? 'Enter' : c === '\t' ? 'Tab' : c });
      if (c !== c.toLowerCase()) events.push(press('shift', true));
      events.push(press(q, true), press(q, false));
      if (c !== c.toLowerCase()) events.push(press('shift', false));
    }
  } else if (key) {
    if (k.modifier && down && !event.repeat) events.push(press(k.modifier, true));
    events.push(press(k.q, down));
    if (k.modifier && !down) events.push(press(k.modifier, false));
  } else if (move) {
    for (const [name, value] of [['x', axis(x, width, 32767)], ['y', axis(y, height, 32767)]]) {
      events.push({ type: 'abs', data: { axis: name, value } });
    }
  } else if (wheel) {
    const b = up ? 'wheel-up' : 'wheel-down';
    events.push(btn(b, true), btn(b, false));
  } else events.push(btn(button, down));
  return [{ execute: 'input-send-event', arguments: { events } }];
}
const operations = ['click', 'hover', 'drag', 'type', 'key', 'scroll'];
const intersect = list => Object.freeze([...operations.filter(op => !list || list.includes(op)), 'wait']);
const identity = ['envInstanceId', 'surfaceKey', 'windowId', 'windowGeneration', 'docGeneration', 'taskRevision', 'units', 'scale'];
const refused = () => ({ ok: false, status: 'refused', reason: 'host_scope_changed', preInputRefused: true, effectOccurred: false });
const scopedClone = (v, backend = {}) => structuredClone(Object.fromEntries(
  [...identity, 'focusedWindowId', 'focusedElementId', 'origin'].map(k => [k, k in v ? v[k] : backend[k]])));
export function createVirtualFramebufferBackend({
  kind = 'desktop', os = 'linux', width = 1920, height = 1080, singleUseObservation = kind === 'vm_remote',
  windowTitle = 'Sandbox Desktop', sandboxRect = null, envInstanceId = kind === 'vm_remote' ? 'vm:qemu0' : 'desktop:local',
  windowId = 'win_A', surfaceKey, focusedWindowId, windowGeneration = 1, docGeneration = 1, taskRevision = 0,
  origin = [0, 0], units = 'px', scale = 1, supportedOps, controls = [],
} = {}) {
  const events = [], capabilities = Object.freeze({ id: 'surface:virtual', kind, os, width, height, singleUseObservation,
    supportedOps: intersect(supportedOps), hasAccessibilityTree: !!controls.length, supportsDirectedElementAct: false,
    driverKind: kind === 'vm_remote' ? 'vm_remote' : 'native_os' });
  let moves = 0;
  return {
    capabilities, events, sandboxRect, windowTitle, accessDenied: false, isSensitiveFocus: false, controls,
    envInstanceId, windowGeneration, docGeneration, taskRevision, origin, units, scale, focusedElementId: null,
    get windowId() { return windowId; },
    set windowId(id) { if (id !== windowId) { this.windowGeneration++; this.docGeneration++; windowId = id; } },
    get surfaceKey() { return surfaceKey ?? 'window:' + windowId; }, set surfaceKey(v) { surfaceKey = v; },
    get focusedWindowId() { return focusedWindowId ?? windowId; }, set focusedWindowId(v) { focusedWindowId = v; },
    peekScope() { return scopedClone(this); },
    getEvents: () => events.slice(),
    setWindowTitle(title) { this.windowTitle = title; },
    observe() {
      const colors = Array.from({ length: 256 }, (_, i) => (i * 3 + moves * 37) % 224);
      const data = colors.flatMap(v => [v, v, v, 255]), obsId = randomUUID();
      return { ...scopedClone(this), obsId, observationId: obsId, observation_id: obsId, hasImage: false,
        windowTitle: this.windowTitle, isSensitiveFocus: this.isSensitiveFocus, controls: this.controls,
        accessDenied: this.accessDenied, rgba: { width: 16, height: 16, data } };
    },
    sendEvent(e) {
      events.push(Object.freeze({ ...e }));
      if (e.type.endsWith('_down') || e.type === 'wheel' && e.dy || e.type === 'type' && e.text) moves++;
    },
    insertText(text) { this.sendEvent({ type: 'type', text }); },
  };
}
const digest = v => createHash('sha256').update(v).digest();
const endpoints = ['capabilities', 'observe', 'act', 'event', 'act_element', 'type', 'release'];
async function bodyOf(req) {
  const chunks = []; let bytes = 0;
  for await (const chunk of req) {
    if ((bytes += chunk.length) > 65536) fail('request_too_large', 413);
    chunks.push(chunk);
  }
  try {
    const value = bytes ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {};
    if (value && typeof value === 'object' && !Array.isArray(value)) return value;
  } catch {}
  fail('invalid_json');
}
const guardControl = (c, allowed) => {
  if (c?.isPersonal) fail('sensitive_control', 403);
  const asks = [c.asks, c.requiresConfirmation, c.isPrivilegeEscalation, c.isPurchase, c.isDestructive].includes(true) ||
    c.priceAmount != null || ['irreversible_commit', 'destructive_delete', 'security_bypass'].includes(c.risk);
  if (asks && !allowed) fail('AWAITING_CONFIRMATION', 403);
};
export async function createSurfaceHostDaemon({
  backend, authToken, host = '127.0.0.1', port = 0, allowedOrigins = [],
  blockedWindowTokens = ['password', 'keychain', '1password', 'sudo', 'polkit', 'uac', 'credential'],
  deadManTimeoutMs = 2500,
} = {}) {
  if (!['127.0.0.1', 'localhost', '[::1]', '::1'].includes(host)) fail('loopback_required');
  if (typeof authToken !== 'string' || authToken.length < 16 || [...authToken].some(c => c < '!' || c > '~')) fail('invalid_token');
  if (!Number.isInteger(deadManTimeoutMs) || deadManTimeoutMs < 1 || deadManTimeoutMs > 2147483647) fail('invalid_timeout');
  const secret = digest('Bearer ' + authToken), origins = new Set(allowedOrigins);
  const caps = { ...backend.capabilities, supportedOps: intersect(backend.capabilities.supportedOps) };
  const { width, height } = caps, scale = Math.min(640 / width, 480 / height);
  if (![width, height].every(v => Number.isSafeInteger(v) && v > 0)) fail('invalid_surface_dimensions');
  const dx = (640 - width * scale) / 2, dy = (480 - height * scale) / 2;
  const held = new Map(), sockets = new Set(), tokens = blockedWindowTokens.map(t => t.toLowerCase());
  let frame, spent, timer, closing, authority, cursor = { x: 0, y: 0 }, tail = Promise.resolve();
  function protectedState(state) {
    const title = [backend.windowTitle, state?.windowTitle].join(' ').toLowerCase();
    return backend.accessDenied || state?.accessDenied || state?.privacyBlackout || state?.excludedApp ||
      tokens.some(token => token && title.includes(token));
  }
  function inside(x, y) {
    if (![x, y].every(Number.isFinite) || x < 0 || x >= width || y < 0 || y >= height) return false;
    const r = backend.sandboxRect;
    if (!r) return true;
    const [l, t, w, h] = Array.isArray(r) ? r : [r.x, r.y, r.width ?? r.w, r.height ?? r.h];
    return [l, t, w, h].every(Number.isFinite) && x >= l && y >= t && x < l + w && y < t + h;
  }
  async function release() {
    clearTimeout(timer);
    const entries = [...held.values()]; held.clear();
    for (const e of entries) {
      const mouse = e.type === 'mouse_down';
      try { await backend.sendEvent({ ...e, ...(mouse ? cursor : {}), type: mouse ? 'mouse_up' : 'key_up', repeat: false, emergency: true }); }
      catch { /* Continue releasing other inputs even if a driver has disconnected. */ }
    }
    await backend.releaseAll?.();
    return { ok: true };
  }
  function arm() {
    clearTimeout(timer);
    if (held.size) timer = setTimeout(() => release().catch(() => {}), deadManTimeoutMs);
  }
  async function observe() {
    frame = spent = null;
    const r = await backend.observe(), src = scopedClone(r.source ?? r, backend);
    const obsId = String(r.obsId ?? r.observationId ?? r.observation_id ?? randomUUID());
    if (!obsId || !src.windowId || !src.surfaceKey || !src.envInstanceId || !['px', 'dip'].includes(src.units) ||
        !Number.isFinite(src.scale) || src.scale <= 0 || !Array.isArray(src.origin) || src.origin.length !== 2 ||
        !src.origin.every(Number.isFinite) || !Number.isSafeInteger(src.taskRevision) || src.taskRevision < 0 ||
        ![src.windowGeneration, src.docGeneration].every(v => Number.isSafeInteger(v) && v > 0)) fail('invalid_scope', 502);
    const ids = { ...src, obsId, observationId: obsId, observation_id: obsId, hasImage: !!r.pictureDataUrl };
    if (protectedState(r)) {
      await release();
      return frame = { ...ids, accessDenied: true, hasImage: false, windowTitle: '', controls: [], pictureDataUrl: '', isSensitiveFocus: true };
    }
    const controls = structuredClone(r.controls ?? []).map(c => c.isPersonal || c.secure || c.redacted ? {
      n: c.n, tag: c.tag, kind: 'field', name: 'Private field', isEditable: true, isPersonal: true, elementId: c.elementId,
      box: c.box, x: c.x, y: c.y, w: c.w, h: c.h, focused: !!c.focused, value: '' } : c);
    frame = { ...ids, accessDenied: false, windowTitle: r.windowTitle ?? '', controls,
      isSensitiveFocus: !!r.isSensitiveFocus || controls.some(c => c.focused && c.isPersonal) };
    const rgba = r.rgba && { width: r.rgba.width, height: r.rgba.height, data: Array.from(r.rgba.data) };
    return { ...frame, pictureDataUrl: r.pictureDataUrl ?? '', rgba };
  }
  // Reserve one VM frame for one logical gesture, including its constituent low-level events.
  function reserve(b, type) {
    if ((caps.singleUseObservation || b.frameObsId != null) && b.frameObsId !== frame.obsId) fail('stale_or_missing_frame_obs_id', 409);
    if (!caps.singleUseObservation) return;
    if (!spent) { spent = { id: b.actionId, operation: b.operation, aiming: type === 'mouse_move' }; return; }
    if (b.actionId != null && b.actionId === spent.id && b.operation === spent.operation) {
      const expected = b.operation === 'key' ? 'key_down' : ['click', 'drag'].includes(b.operation) ? 'mouse_down' : '';
      if (spent.aiming && type === expected) { spent.aiming = false; return; }
      if (b.operation === 'drag' && type === 'mouse_move' && held.has('mouse:left')) return;
    }
    fail('consumed_single_use_frame', 409);
  }
  function checkFocus(approved) {
    if (frame.isSensitiveFocus || backend.isSensitiveFocus) fail('sensitive_control', 403);
    for (const c of frame.controls) if (c.focused) guardControl(c, approved);
  }
  async function event(b, approved) {
    const e = b.event ?? b, { type, key, button = 'left', modifiers = 0 } = e;
    const keyboard = type === 'key_down' || type === 'key_up', up = type === 'key_up' || type === 'mouse_up';
    const down = type === 'key_down' || type === 'mouse_down';
    const id = keyboard ? 'key:' + key : 'mouse:' + button;
    const fields = { type, operation: b.operation, emergency: up && e.emergency === true };
    if (keyboard) {
      const info = keyInfo(e);
      if (!up && !['Tab', 'Escape'].includes(key)) checkFocus(approved);
      Object.assign(fields, { key, code: info.code, modifiers, vk: info.vk, repeat: e.repeat === true });
    } else {
      if (!['mouse_move', 'mouse_down', 'mouse_up', 'wheel'].includes(type) || !buttons.includes(button)) fail('invalid_event');
      const { x = cursor.x, y = cursor.y } = e;
      if (!Number.isSafeInteger(x) || !Number.isSafeInteger(y) || !inside(x, y)) fail('outside_sandbox_bounds', 403);
      Object.assign(fields, { x, y });
      if (type === 'wheel' && !Number.isFinite(e.dy)) fail('invalid_scroll');
      if (type === 'wheel') fields.dy = e.dy;
      if (down || up) fields.button = button;
      if ((down || up) && !fields.emergency) {
        checkFocus(approved);
        for (const c of frame.controls) if (c.box) {
          const [l, t, w, h] = c.box, vx = dx + x * scale, vy = dy + y * scale;
          if (vx >= l && vy >= t && vx < l + w && vy < t + h) guardControl(c, approved);
        }
      }
    }
    if ((up || fields.repeat) && (!held.has(id) || keyboard && held.get(id).modifiers !== modifiers)) fail('input_not_held', 409);
    if (fields.repeat && caps.singleUseObservation && b.frameObsId !== frame.obsId) fail('stale_or_missing_frame_obs_id', 409);
    if (down && !fields.repeat && held.has(id)) fail('input_already_held', 409);
    if (!up && !fields.repeat) reserve(b, type);
    if (down && !fields.repeat) held.set(id, fields);
    if (!keyboard) cursor = { x: fields.x, y: fields.y };
    if (down || type === 'mouse_move' && held.size) arm();
    try {
      const result = await backend.sendEvent(fields);
      if (up) { held.delete(id); arm(); }
      return result;
    } catch (e) { await release(); throw e; }
  }
  async function handle(route, b) {
    if (route === 'capabilities') return caps;
    if (route === 'release' || route === 'observe') return route === 'release' ? release() : observe();
    const expected = b.expectedScope;
    if (route === 'act') {
      if (!frame || !expected || expected.observationId !== frame.obsId) return refused();
      route = b.event || b.type ? 'event' : b.elementId != null ? 'act_element' : 'type';
    }
    if (!frame) await observe();
    if (protectedState(frame)) { await release(); fail('protected_window_blocked', 403); }
    let live;
    try { live = backend.peekScope ? await backend.peekScope() : backend; }
    catch { live = null; }
    if (!live || typeof live !== 'object') { if (held.size) await release(); return refused(); }
    if (protectedState(live)) { await release(); fail('protected_window_blocked', 403); }
    const same = v => v && identity.every(k => frame[k] === v[k]) && Array.isArray(v.origin) &&
      v.origin.length === 2 && frame.origin.every((n, i) => n === v.origin[i]);
    const scope = scopedClone(live, backend);
    if (!same(scope) || scope.focusedWindowId != null && scope.focusedWindowId !== frame.windowId ||
        frame.focusedWindowId != null && frame.focusedWindowId !== frame.windowId ||
        (scope.focusedElementId ?? null) !== (frame.focusedElementId ?? null) || live.isSensitiveFocus && !frame.isSensitiveFocus ||
        expected && (!same(expected) || expected.observationId !== frame.obsId ||
          expected.focusedWindowId != null && expected.focusedWindowId !== frame.windowId ||
          expected.focusedElementId != null && expected.focusedElementId !== frame.focusedElementId ||
          route === 'act_element' && expected.targetElementId !== b.elementId)) {
      if (held.size) await release();
      return refused();
    }
    const type = (b.event ?? b).type, pointer = ['click', 'drag', 'key'].includes(b.operation) ? b.operation : 'hover';
    const op = route === 'type' ? 'type' : route === 'act_element' ? b.do : ['key_down', 'key_up'].includes(type) ? 'key' :
      type === 'wheel' ? 'scroll' : type === 'mouse_move' ? pointer : b.operation === 'drag' ? 'drag' : 'click';
    if (expected?.targetElementId != null && route !== 'act_element') {
      const matches = frame.controls.filter(c => c.elementId === expected.targetElementId);
      if (matches.length !== 1) return refused();
      guardControl(matches[0], b.approvedCommit === true);
    }
    if (op && !caps.supportedOps.includes(op === 'dictate' ? 'type' : op)) fail('unsupported_operation', 403);
    const approved = b.approvedCommit === true;
    let result;
    if (route === 'event') result = await event(b, approved);
    else {
      checkFocus(approved);
      const action = route === 'type' ? 'type' : b.do;
      if (!['click', 'type', 'dictate', 'hover'].includes(action)) fail('unsupported_operation', 403);
      if (['type', 'dictate'].includes(action) && typeof b.text !== 'string') fail('invalid_text');
      if (route === 'type') {
        reserve(b, route);
        result = await backend.insertText(b.text);
      } else {
        const matches = frame.controls.filter(c => c.elementId != null && c.elementId === b.elementId);
        if (!caps.supportsDirectedElementAct || matches.length !== 1) fail('unknown_element', 403);
        const c = matches[0];
        guardControl(c, approved);
        if (backend.sandboxRect) {
          const [x, y, w, h] = c.box ?? [];
          if (!inside((x - dx) / scale, (y - dy) / scale) || !inside((x + w - dx) / scale - 1, (y + h - dy) / scale - 1)) {
            fail('outside_sandbox_bounds', 403);
          }
        }
        if (b.button != null && !buttons.includes(b.button)) fail('invalid_button');
        reserve(b, route);
        result = await backend.actElement({ do: action, elementId: b.elementId, button: b.button, text: b.text, approvedCommit: approved });
      }
    }
    if (result?.ok === false) fail('driver_refused', 403, result.preInputRefused === true && result.dispatched === false);
    const c = result?.checkReceipt ?? result;
    return { ok: true, dispatched: result?.dispatched !== false, checkReceipt: { changed: c?.changed === true, receiptText: c?.receiptText ?? '' } };
  }
  const server = createServer(async (req, res) => {
    res.setHeader('Cache-Control', 'no-store'); res.setHeader('Content-Type', 'application/json');
    try {
      const h = req.headers, list = req.headersDistinct;
      if (list.host?.length !== 1 || h.host.toLowerCase() !== authority) fail('host_forbidden', 403);
      if (list.origin) {
        if (list.origin.length !== 1 || !origins.has(h.origin) || h.origin === 'null') fail('origin_forbidden', 403);
        res.setHeader('Access-Control-Allow-Origin', h.origin);
        res.setHeader('Vary', 'Origin');
      }
      if (req.method === 'OPTIONS' && h.origin) {
        res.setHeader('Access-Control-Allow-Methods', 'GET, POST');
        res.setHeader('Access-Control-Allow-Headers', 'Authorization, Content-Type, X-VLive-Surface-Protocol');
        return res.writeHead(204).end();
      }
      if (list.authorization?.length !== 1 || !timingSafeEqual(digest(h.authorization), secret)) fail('unauthorized', 401);
      if (h['x-vlive-surface-protocol'] != null && h['x-vlive-surface-protocol'] !== '1') fail('protocol_mismatch', 400);
      const route = endpoints.find(v => req.url === '/v1/surface/' + v);
      if (!route) fail('not_found', 404);
      if (req.method !== (route === 'capabilities' ? 'GET' : 'POST')) fail('method_not_allowed', 405);
      const payload = route === 'capabilities' ? {} : await bodyOf(req);
      const work = tail.then(() => {
        if (closing || res.destroyed) fail('disconnected', 409);
        return handle(route, payload);
      });
      tail = work.catch(() => {});
      res.end(JSON.stringify(await work));
    } catch (e) {
      const { code, status, preInputRefused = false } = e instanceof HostError ? e : { code: 'driver_error', status: 502 };
      res.writeHead(status).end(JSON.stringify({ ok: false, code, error: code, preInputRefused }));
    }
  });
  server.on('connection', socket => { sockets.add(socket); socket.once('close', () => sockets.delete(socket)); });
  await new Promise((ok, bad) => {
    server.once('error', bad);
    server.listen(port, host.includes(':') ? '::1' : '127.0.0.1', () => { server.off('error', bad); ok(); });
  });
  authority = (host.includes(':') ? '[::1]' : '127.0.0.1') + ':' + server.address().port;
  const origin = 'http://' + authority;
  const close = () => closing ??= (async () => {
    const ended = new Promise(ok => server.close(ok));
    for (const socket of sockets) socket.destroy();
    await tail; await release(); await backend.close?.(); await ended;
  })();
  return Object.freeze({ origin, url: origin, bridgeOrigin: origin, port: server.address().port, close });
}
