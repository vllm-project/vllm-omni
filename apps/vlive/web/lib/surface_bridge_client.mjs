// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createRemoteSurfaceAdapter, createViewportTransform } from './surface_driver.mjs';
const bmp = 'data:image/bmp;base64,', maxPixels = 16777216;
const dimensions = (w, h) => Number.isSafeInteger(w) && Number.isSafeInteger(h) && w > 0 && h > 0 && w * h <= maxPixels;
const fault = (code, status = 0) => Object.assign(new Error(code), { code, status });
function checkToken(token) {
  if (typeof token !== 'string' || token.length < 16 || [...token].some(c => c < '!' || c > '~'))
    throw new TypeError('A bearer token of at least 16 visible ASCII characters is required');
}
function isSecret(v) {
  const s = String(v ?? ''), dig = c => c >= '0' && c <= '9', alnum = c => dig(c) || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z';
  if (s.length < 4) return false;
  if ([...s].filter(ch => '•●⚫∗✱'.includes(ch)).length >= 4) return true;
  for (let at = s.indexOf('****'); at >= 0; at = s.indexOf('****', at + 1)) {
    let j = at + 4, td = 0;
    while (j < s.length && (s[j] === ' ' || s[j] === '-')) j++;
    while (j < s.length && dig(s[j]) && td <= 5) { td++; j++; }
    if (td >= 2 && td <= 4 && !dig(s[j] ?? '')) return true;
  }
  for (let i = 0; i < s.length; i++) {
    if (!dig(s[i]) || alnum(s[i - 1] ?? '')) continue;
    let d = '', j = i;
    while (j < s.length && (dig(s[j]) || (s[j] === ' ' || s[j] === '-') && dig(s[j + 1] ?? ''))) { if (dig(s[j]) && d.length <= 20) d += s[j]; j++; }
    if (d.length > 19) { i = j - 1; continue; }
    if (d.length < 13 || alnum(s[j] ?? '') || [...d].every(x => x === d[0])) continue;
    let sum = 0, dbl = false;
    for (let k = d.length - 1; k >= 0; k--) { let n = d.charCodeAt(k) - 48; if (dbl && (n *= 2) > 9) n -= 9; sum += n; dbl = !dbl; }
    if (sum % 10 === 0) return true;
  }
  return false;
}
export function validateBridgeOrigin(bridgeOrigin, { allowRemoteHost = false, authToken } = {}) {
  if (authToken !== undefined) checkToken(authToken);
  const raw = String(bridgeOrigin), url = new URL(raw);
  const authority = raw.split('://')[1]?.split('/')[0]?.toLowerCase();
  const hosts = ['127.0.0.1', 'localhost', '[::1]'];
  if (!['http:', 'https:'].includes(url.protocol) || url.username || url.password || !authority ||
      authority.includes('@') || raw.includes('?') || raw.includes('#') || raw.includes('\\') ||
      ![url.protocol + '//' + authority, url.protocol + '//' + authority + '/'].includes(raw.toLowerCase()) ||
      (allowRemoteHost !== true && (!hosts.includes(url.hostname) ||
        !(authority === url.hostname || authority.startsWith(url.hostname + ':'))))) throw new TypeError('Invalid bridge origin');
  return url.origin;
}
export function encodeRgbaToBmpDataUrl({ width, height, data } = {}) {
  if (!dimensions(width, height) || data?.length !== width * height * 4) return null;
  const bytes = new Uint8Array(54 + data.length), header = new DataView(bytes.buffer);
  header.setUint16(0, 0x4d42, true);
  header.setUint32(2, bytes.length, true);
  header.setUint32(10, 54, true);
  header.setUint32(14, 40, true);
  header.setInt32(18, width, true);
  header.setInt32(22, -height, true);
  header.setUint16(26, 1, true);
  header.setUint16(28, 32, true);
  header.setUint32(34, data.length, true);
  for (let i = 0; i < data.length; i += 4) {
    bytes[i + 54] = data[i + 2]; bytes[i + 55] = data[i + 1];
    bytes[i + 56] = data[i]; bytes[i + 57] = data[i + 3];
  }
  // A multiple of three keeps base64 padding out of intermediate chunks.
  let url = bmp;
  for (let i = 0; i < bytes.length; i += 24576) url += btoa(String.fromCharCode(...bytes.subarray(i, i + 24576)));
  return url;
}
export function decodeBmpDataUrlToRgba(dataUrl) {
  if (typeof dataUrl !== 'string' || !dataUrl.startsWith(bmp) || dataUrl.length > 90000000) return null;
  try {
    const encoded = dataUrl.slice(bmp.length);
    if (encoded.length % 4) return null;
    const str = atob(encoded), bytes = new Uint8Array(str.length);
    for (let i = 0; i < str.length; i++) bytes[i] = str.charCodeAt(i);
    const h = new DataView(bytes.buffer), u32 = i => h.getUint32(i, true);
    const offset = u32(10), width = h.getInt32(18, true), rows = h.getInt32(22, true), height = Math.abs(rows);
    const size = width * height * 4;
    if (!dimensions(width, height) || h.getUint16(0, true) !== 0x4d42 || u32(2) !== bytes.length ||
        u32(14) !== 40 || offset < 54 || offset + size > bytes.length || h.getUint16(26, true) !== 1 ||
        h.getUint16(28, true) !== 32 || u32(30) !== 0 || (u32(34) && u32(34) !== size)) return null;
    const data = new Uint8Array(size);
    for (let y = 0; y < height; y++) {
      let j = offset + (rows < 0 ? y : height - 1 - y) * width * 4;
      for (let i = y * width * 4; i < (y + 1) * width * 4; i += 4, j += 4) {
        data[i] = bytes[j + 2]; data[i + 1] = bytes[j + 1]; data[i + 2] = bytes[j]; data[i + 3] = bytes[j + 3];
      }
    }
    return { width, height, data };
  } catch { return null; }
}
// Project native pixels into the same contain-fit view that the adapter inverts for input.
function project(rgba, { width, height }) {
  const t = createViewportTransform({ surfaceWidth: width, surfaceHeight: height });
  if (rgba.width === 640 && rgba.height === 480 && !t.viewOffsetX && !t.viewOffsetY) return rgba;
  const data = new Uint8Array(640 * 480 * 4);
  for (let y = 0; y < 480; y++) {
    const row = Math.floor((y + 0.5 - t.viewOffsetY) * t.scaleY * rgba.height / height);
    for (let x = 0; x < 640; x++) {
      const column = Math.floor((x + 0.5 - t.viewOffsetX) * t.scaleX * rgba.width / width);
      const i = (y * 640 + x) * 4, j = (row * rgba.width + column) * 4;
      if (row >= 0 && row < rgba.height && column >= 0 && column < rgba.width) {
        data[i] = rgba.data[j]; data[i + 1] = rgba.data[j + 1]; data[i + 2] = rgba.data[j + 2];
      }
      data[i + 3] = 255;
    }
  }
  return { width: 640, height: 480, data };
}
async function pixels(raw, picture) {
  const r = raw.rgba;
  if (Array.isArray(r) && dimensions(raw.width, raw.height) && r.length === raw.width * raw.height * 4) return { width: raw.width, height: raw.height, data: r };
  if (r && dimensions(r.width, r.height) && r.data?.length === r.width * r.height * 4) return r;
  if (picture.startsWith(bmp)) return decodeBmpDataUrlToRgba(picture);
  if (!picture || typeof createImageBitmap !== 'function' || typeof OffscreenCanvas !== 'function') return null;
  try {
    const binary = atob(picture.slice(picture.indexOf(',') + 1));
    const img = await createImageBitmap(new Blob([Uint8Array.from(binary, c => c.charCodeAt(0))]));
    try {
      if (!dimensions(img.width, img.height)) return null;
      const ctx = new OffscreenCanvas(img.width, img.height).getContext('2d');
      ctx.drawImage(img, 0, 0);
      return ctx.getImageData(0, 0, img.width, img.height);
    } finally { img.close(); }
  } catch { return null; }
}

export async function connectHttpSurfaceBridge({
  bridgeOrigin, authToken, allowRemoteHost = false, fetchFn = globalThis.fetch, timeoutMs = 3000, sleepFn, nowFn,
} = {}) {
  checkToken(authToken);
  const origin = validateBridgeOrigin(bridgeOrigin, { allowRemoteHost });
  if (typeof fetchFn !== 'function' || !Number.isSafeInteger(timeoutMs) || timeoutMs < 1 || timeoutMs > 2147483647)
    throw new TypeError('Invalid transport');
  let last = null, active = null, serial = 0, closing, reading = false, spent = false;
  async function request(route, body) {
    const controller = new AbortController();
    let timer;
    async function send() {
      const headers = { Authorization: 'Bearer ' + authToken, 'X-VLive-Surface-Protocol': '1' };
      if (body) headers['Content-Type'] = 'application/json';
      const res = await fetchFn(origin + '/v1/surface/' + route, { method: body ? 'POST' : 'GET', headers,
        body: body && JSON.stringify(body), redirect: 'error', credentials: 'omit', cache: 'no-store', signal: controller.signal });
      let data;
      try { data = await res.json(); } catch { throw fault('invalid_bridge_response', res.status); }
      if (!res.ok || !data || data.ok === false) throw Object.assign(fault(data?.reason || data?.code || data?.error || 'bridge_error', res.status), { preInputRefused: data?.preInputRefused === true });
      return data;
    }
    const timeout = new Promise((_, reject) => { timer = setTimeout(() => { reject(fault('bridge_timeout')); controller.abort(); }, timeoutMs); });
    try { return await Promise.race([send(), timeout]); } finally { clearTimeout(timer); }
  }
  const info = await request('capabilities'), meta = info.capabilities ?? info;
  if (!dimensions(meta.width, meta.height)) throw fault('invalid_surface_dimensions');
  async function readFrame() {
    last = null;
    const r = await request('observe', {}), s = r.source ?? r, obsId = String(r.obsId ?? s.observationId ?? 'bridge-' + ++serial);
    const ids = { obsId, observationId: obsId, observation_id: obsId, envInstanceId: s.envInstanceId,
      surfaceKey: s.surfaceKey, windowId: s.windowId, windowGeneration: s.windowGeneration, docGeneration: s.docGeneration,
      focusedWindowId: s.focusedWindowId, focusedElementId: s.focusedElementId ?? null, taskRevision: s.taskRevision,
      origin: Object.freeze([...(s.origin ?? [0, 0])]), units: s.units ?? 'px', scale: s.scale ?? 1 };
    const accessDenied = r.accessDenied === true || r.privacyBlackout === true || r.excludedApp === true;
    const raw = accessDenied ? {} : { width: meta.width, height: meta.height, ...r }, src = raw.pictureDataUrl;
    const picture = typeof src === 'string' && ['bmp', 'png', 'jpeg', 'webp'].some(kind => src.startsWith('data:image/' + kind + ';base64,')) ? src : '';
    const rgba = await pixels(raw, picture);
    const view = rgba && project(rgba, meta);
    const url = view ? encodeRgbaToBmpDataUrl(view) : picture.startsWith(bmp) ? '' : picture;
    if (closing) throw fault('closed');
    const rawList = Array.isArray(raw.controls) ? raw.controls : [];
    const ownPersonal = c => !!(c && (c.isPersonal || c.personal || c.secure || c.redacted || c.isPassword ||
      c.kind === 'password field' || c.controlType === 'password' || [c.value, c.name, c.placeholder].some(isSecret)));
    const byId = new Map(rawList.filter(c => c?.elementId != null).map(c => [c.elementId, c]));
    const hasPrivOwner = c => { for (let cur = c, hop = 0; cur && hop < 16; hop++) { if (ownPersonal(cur)) return true; cur = byId.get(cur.parentId ?? cur.ownerId); } return false; };
    const controls = rawList.map((c, i) => {
      const box = Array.isArray(c.box) && c.box.length === 4 && c.box.every(Number.isFinite) ? Object.freeze(c.box.slice()) : null;
      const isPersonal = hasPrivOwner(c), focused = !!(c.focused || c.isFocused);
      const pos = box && { x: Number.isFinite(c.x) ? Math.round(c.x) : Math.round(box[0] + box[2] / 2),
        y: Number.isFinite(c.y) ? Math.round(c.y) : Math.round(box[1] + box[3] / 2),
        w: Math.round(box[2]), h: Math.round(box[3]) };
      const hold = [c.asks, c.requiresConfirmation, c.isPurchase, c.isPrivilegeEscalation, c.isDestructive].includes(true) ||
        c.priceAmount != null || ['irreversible_commit', 'destructive_delete', 'security_bypass'].includes(c.risk);
      const asks = hold ? true : c.asks === false || ['safe_ui', 'cart_or_draft'].includes(c.risk) ? false : undefined;
      return Object.freeze({ n: c.n ?? i + 1, tag: c.tag, kind: c.kind, controlType: c.controlType, elementId: c.elementId, ...pos,
        box: box && Object.freeze(box.map(Math.round)), of: isPersonal ? '' : (c.of ?? c.ownerContext ?? ''), risk: c.risk,
        isPersonal, isEditable: !!c.isEditable, asks, focused, isFocused: focused,
        ...(!isPersonal && ['number', 'string'].includes(typeof c.priceAmount) && { priceAmount: c.priceAmount }),
        name: isPersonal ? 'Private field' : c.name, value: isPersonal ? '' : c.value });
    });
    const source = Object.freeze({ ...ids, hasImage: !!url, accessDenied });
    last = Object.freeze({ ...source, source, controls: Object.freeze(controls), windowTitle: raw.windowTitle ?? '',
      isSensitiveFocus: !!raw.isSensitiveFocus, pictureDataUrl: picture && rgba ? picture : url, viewPicture: url });
    spent = false;
    return { obsId, rgba };
  }
  async function sendEvent(event) {
    const a = active;
    if (!a) throw fault('no_active_dispatch');
    if (a.failure) throw a.failure;
    const response = await request('act', { ...event, ...a.context, emergency: !!a.cancelled || !!a.signal?.aborted })
      .catch(error => { a.failure = error; throw error; });
    a.dispatched ||= response.dispatched !== false;
    if (response.checkReceipt?.changed === true && (event.type !== 'mouse_move' || a.context.operation === 'hover')) a.checkReceipt = response.checkReceipt;
  }
  const core = createRemoteSurfaceAdapter({ id: meta.id, kind: meta.kind, os: meta.os, width: meta.width, height: meta.height,
    singleUseObservation: meta.singleUseObservation, readFrame, sendEvent, sleepFn, nowFn });
  const remoteMeta = Object.freeze({ ...core.capabilities, driverKind: meta.driverKind, hasAccessibilityTree: !!meta.hasAccessibilityTree,
    supportedOps: Object.freeze([...(meta.supportedOps ?? core.capabilities.supportedOps)]),
    directedOps: Object.freeze([...(meta.directedOps ?? ['click', 'hover', 'type'])]),
    supportsDirectedElementAct: meta.supportsDirectedElementAct === true });
  const refused = reason => ({ ok: false, status: 'refused', reason });
  async function perform(operation, opts, work) {
    if (closing || active || reading) return refused(closing ? 'closed' : 'bridge_busy');
    if (!last || last.accessDenied) return refused(last ? 'protected_window_blocked' : 'missing_observation');
    if (remoteMeta.singleUseObservation && spent) return refused('consumed_single_use_frame');
    if (opts.frameObsId != null && opts.frameObsId !== last.obsId) return refused('stale_or_missing_frame_obs_id');
    if (operation !== 'done' && !remoteMeta.supportedOps.includes(operation === 'dictate' ? 'type' : operation))
      return refused('unsupported_operation');
    const targetElementId = opts.targetElementId ?? opts.elementId ?? opts.expectedScope?.targetElementId ?? null;
    const expectedScope = { ...last.source, ...opts.expectedScope, targetElementId };
    const context = { frameObsId: last.obsId, actionId: ++serial, operation, expectedScope, approvedCommit: opts.approvedCommit === true };
    const a = active = { context, signal: opts.signal };
    try {
      const result = await work(context);
      a.dispatched ||= result.dispatched === true;
      if (a.cancelled || a.signal?.aborted) return { ...refused('aborted'), dispatched: !!a.dispatched };
      if (result.ok !== false && !['done', 'wait'].includes(operation)) spent = true;
      return { ...result, dispatched: !!a.dispatched, ...(a.checkReceipt && { checkReceipt: a.checkReceipt }) };
    } catch (e) { spent = true; e.dispatched = !!a.dispatched || !e.preInputRefused; throw e; }
    finally { active = null; }
  }
  const adapter = Object.freeze({
    capabilities: remoteMeta,
    get activeHeldCount() { return core.activeHeldCount; },
    async observe() {
      if (closing || active || reading) throw fault(closing ? 'closed' : 'bridge_busy');
      reading = true;
      try { const frame = await core.observe(); return { ...frame, ...last.source, source: last.source, hasImage: last.hasImage, accessDenied: last.accessDenied }; }
      finally { reading = false; }
    },
    dispatch(step, options = {}) { return perform(step.do, { ...step, signal: options.signal }, () => core.dispatch(step, options)); },
    releaseAll() { if (active) active.cancelled = true; return core.releaseAll(); },
  });
  async function release() { try { await adapter.releaseAll(); } finally { await request('release', {}); } }
  function close() { return closing ??= (async () => { try { await release(); } finally { last = null; } })(); }
  return Object.freeze({ adapter, remoteMeta, getLastObservation: () => last, sleepFn, nowFn,
    actElement: (payload, opts = {}) => perform(payload.do, { ...opts, elementId: payload.elementId }, ctx => request('act', { ...payload, ...ctx })),
    insertText: (text, opts = {}) => perform('type', opts, ctx => request('act', { text, ...ctx })), release, close });
}
