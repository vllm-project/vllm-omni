// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex URL validation for main and optional worker vLLM-Omni endpoints.
// Replaces HTML `<input pattern="(ws|http)s?://.+">` with native `URL` parsing and explicit scheme/host checks.

export const ALLOWED_ENDPOINT_PROTOCOLS = Object.freeze(['ws:', 'wss:', 'http:', 'https:']);
const PROTOCOL_SET = new Set(ALLOWED_ENDPOINT_PROTOCOLS);
const LOOPBACK_HOSTS = new Set(['localhost', '127.0.0.1', '[::1]', '::1']);

export const isLoopbackHost = (h) => LOOPBACK_HOSTS.has(String(h ?? '').trim().toLowerCase());

function hasControlOrSpace(text) {
  for (const ch of text) {
    const cp = ch.codePointAt(0) ?? 0;
    if (cp <= 0x20 || cp === 0x7f) return true;
  }
  return false;
}

export function parseEndpointUrl(raw, { allowEmpty = false } = {}) {
  const trimmed = String(raw ?? '').trim();
  if (!trimmed) {
    return allowEmpty
      ? { ok: true, empty: true, url: '', protocol: '', hostname: '', port: '', reason: '' }
      : { ok: false, empty: true, url: '', protocol: '', hostname: '', port: '', reason: 'Enter a server URL starting with ws://, wss://, http://, or https://' };
  }
  if (hasControlOrSpace(trimmed)) {
    return { ok: false, empty: false, url: '', protocol: '', hostname: '', port: '', reason: 'Server URL must not contain spaces or control characters' };
  }
  const schemeSep = trimmed.indexOf('://');
  if (schemeSep <= 0) {
    return { ok: false, empty: false, url: '', protocol: '', hostname: '', port: '', reason: 'Start with ws://, wss://, http://, or https://' };
  }
  const rawProtocol = `${trimmed.slice(0, schemeSep).toLowerCase()}:`;
  if (!PROTOCOL_SET.has(rawProtocol)) {
    return { ok: false, empty: false, url: '', protocol: rawProtocol, hostname: '', port: '', reason: `Unsupported protocol "${rawProtocol}" (use ws://, wss://, http://, or https://)` };
  }
  const afterSlashes = trimmed.slice(schemeSep + 3);
  if (!afterSlashes || afterSlashes.startsWith('/') || afterSlashes.startsWith('?') || afterSlashes.startsWith('#') || afterSlashes.startsWith(':')) {
    return { ok: false, empty: false, url: '', protocol: rawProtocol, hostname: '', port: '', reason: 'Server URL must include a valid host' };
  }
  let parsed;
  try {
    parsed = new URL(trimmed);
  } catch {
    return { ok: false, empty: false, url: '', protocol: rawProtocol, hostname: '', port: '', reason: 'Invalid server URL' };
  }
  if (!PROTOCOL_SET.has(parsed.protocol) || !parsed.hostname) {
    return { ok: false, empty: false, url: '', protocol: parsed.protocol, hostname: '', port: '', reason: 'Server URL must include a valid host and allowed scheme' };
  }
  return {
    ok: true,
    empty: false,
    url: parsed.href,
    origin: parsed.origin,
    protocol: parsed.protocol,
    hostname: parsed.hostname,
    host: parsed.host,
    port: parsed.port,
    reason: '',
  };
}

export function validateEndpointInput(inputEl, { allowEmpty = false } = {}) {
  if (!inputEl) return { ok: true, empty: true, url: '', protocol: '', hostname: '', port: '', reason: '' };
  const result = parseEndpointUrl(inputEl.value, { allowEmpty });
  inputEl.setCustomValidity?.(result.ok ? '' : result.reason);
  return result;
}

function serverFromShorthand(raw) {
  const s = String(raw ?? '').trim();
  if (!s || s === 'single' || s === 'default') return '';
  const sep0 = s.indexOf(':'), head = sep0 > 0 ? s.slice(0, sep0) : '';
  const body = (head === 'split' || head === 'grounder') ? s.slice(sep0 + 1) : s;
  const lhs = body.split('@')[0].trim();
  const sep = lhs.indexOf('://');
  if (sep === -1) return '';
  const slash = lhs.indexOf('/', sep + 3);
  return slash === -1 ? lhs : lhs.slice(0, slash);
}

export function collectNonLoopbackTopologyServers(obj) {
  const bad = [];
  const checkSrv = (raw) => {
    const s = String(raw ?? '').trim();
    if (!s) return;
    const norm = s.includes('://') ? s : `http://${s}`;
    const parsed = parseEndpointUrl(norm);
    if (!parsed.ok || !isLoopbackHost(parsed.hostname)) bad.push(s);
  };
  const walk = (cur) => {
    if (!cur) return;
    if (typeof cur === 'string') {
      const s = cur.trim();
      if (!s || s === 'single' || s === 'default') return;
      if (s.startsWith('{')) {
        try { walk(JSON.parse(s)); } catch { bad.push(s); }
        return;
      }
      const srv = serverFromShorthand(s);
      if (srv) checkSrv(srv);
      return;
    }
    if (Array.isArray(cur)) { for (const item of cur) walk(item); return; }
    if (typeof cur === 'object') {
      for (const [k, v] of Object.entries(cur)) {
        const prefix = typeof v === 'string' && v.includes(':') ? v.slice(0, v.indexOf(':')) : '';
        if (k === 'server' || k === 'classifierServer') checkSrv(v);
        else if (typeof v === 'string' && (v.includes('://') || prefix === 'split' || prefix === 'grounder' || v.startsWith('{'))) walk(v);
        else if (v && typeof v === 'object') walk(v);
      }
    }
  };
  walk(obj);
  return [...new Set(bad)];
}

export function inspectUrlSecurityOverrides(doc, loc, addLine) {
  const search = String(loc?.search ?? '');
  if (!search) return { blockedTopology: false, activeFixes: '' };
  const params = new URLSearchParams(search);
  const isExt = String(loc?.protocol ?? '') === 'chrome-extension:';
  let [blockedTopology, activeFixes] = [false, ''];
  if (params.has('topology')) {
    const rawTopo = String(params.get('topology') ?? '').trim();
    if (rawTopo) {
      let malformed = false;
      const sep = rawTopo.indexOf(':'), head = sep > 0 ? rawTopo.slice(0, sep) : '';
      if (rawTopo.startsWith('{')) {
        try { JSON.parse(rawTopo); } catch { malformed = true; }
      } else if (rawTopo !== 'single' && rawTopo !== 'default' && head !== 'split' && head !== 'grounder') {
        malformed = true;
      } else if ((head === 'split' || head === 'grounder') && !rawTopo.slice(sep + 1).trim()) {
        malformed = true;
      }
      const bad = malformed || isExt ? [] : collectNonLoopbackTopologyServers(rawTopo);
      if (malformed || bad.length > 0) {
        blockedTopology = true;
        addLine?.('Page', `Blocked untrusted ?topology= server from URL: ${bad.join(', ') || rawTopo}`);
      } else {
        const topoEl = doc?.getElementById?.('topology-spec');
        if (topoEl && !topoEl.value) topoEl.value = rawTopo;
        addLine?.('Page', `URL topology active: ${rawTopo}`);
      }
    }
  }
  if (params.has('fixes') || params.get('bare') === '1') {
    activeFixes = params.get('bare') === '1' ? 'bare' : String(params.get('fixes') ?? '');
    const box = doc?.getElementById?.('fixes-box');
    if (box) box.hidden = false;
    const specEl = doc?.getElementById?.('fixes-spec');
    if (specEl && !specEl.value) specEl.value = activeFixes;
    addLine?.('Page', `URL guard switches active: ${activeFixes || '(none)'}`);
  }
  return { blockedTopology, activeFixes };
}
