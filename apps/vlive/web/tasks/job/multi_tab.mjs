// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Opt-in multi-tab and cross-site navigation (+multiTab, default false) with zero-regex, zero-wordlist authorization,
// hostname-only URL grounding, confirmation holds on unapproved cross-origin clicks, and surfaceKey causal isolation.
import { sanitizeObservationControls } from '../../lib/observation_store.mjs';
import { createDispatchRecord, createObservationRecord } from '../../lib/records.mjs';
import { hasCjkOrKana, normalizeTokens, segmentWords } from '../../lib/text.mjs';
import { asPermissions, authorizeNavigationFromIntent } from '../../models/contracts.mjs';

const SURFACE_OP_SET = new Set(['open_tab', 'switch_tab', 'navigate', 'back', 'forward']);
const OP_ALIASES = { open_new_tab: 'open_tab', new_tab: 'open_tab', switch_surface: 'switch_tab', goto: 'navigate', goto_url: 'navigate', open_url: 'navigate', go_back: 'back', go_forward: 'forward' };
const BLOCKED_HOSTS = new Set(['169.254.169.254', 'metadata.google.internal', 'metadata', '[fd00:ec2::254]']);
const AUTHORIZED_CROSS_ORIGIN_STEPS = new WeakSet();
const MOST_LOAD_MS = 5000;

const mtDigits = (s) => Boolean(s) && [...s].every((c) => c >= '0' && c <= '9');
const isReservedHostLabel = (p) => p === 'www' || p === 'localhost' || p === 'local' || p === 'example' || p === 'invalid' || p === 'test';
const isWireTabDir = (s) => !s || s === 'next' || s === 'right' || s === 'previous' || s === 'prev' || s === 'left';
const mtCjk = (ch) => hasCjkOrKana(ch);
const cleanLabel = (s) => String(s ?? '').replaceAll('“', "'").replaceAll('”', "'").replaceAll('"', "'").replaceAll('\r', ' ').replaceAll('\n', ' ').trim();
const mtUserTexts = (job) => [job?.typed, job?.asSaid, job?.written, job?.inEnglish, ...(job?.rawUtterances ?? [])].map((s) => String(s ?? '').trim()).filter(Boolean);
const canonicalOp = (rawOp) => OP_ALIASES[String(rawOp ?? '')] ?? String(rawOp ?? '');
export const isSurfaceOp = (op) => SURFACE_OP_SET.has(canonicalOp(op));
export const isSurfaceStep = (step) => Boolean(step && isSurfaceOp(step.do));

export function validateSafeHttpUrl(rawUrl, baseOrigin = '') {
  const trimmed = String(rawUrl ?? '').trim();
  if (!trimmed) return { ok: false, reason: 'nothing was done: missing target URL' };
  let parsed;
  try {
    const base = baseOrigin && (baseOrigin.startsWith('http://') || baseOrigin.startsWith('https://')) ? baseOrigin : undefined;
    parsed = trimmed.startsWith('/') && base ? new URL(trimmed, base) : new URL(trimmed);
  } catch { return { ok: false, reason: `nothing was done: invalid URL "${trimmed}"` }; }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') return { ok: false, reason: `nothing was done: unsafe or non-web URL scheme "${parsed.protocol}" is blocked` };
  const host = parsed.hostname.toLowerCase();
  if (!host) return { ok: false, reason: 'nothing was done: URL has no hostname' };
  if (BLOCKED_HOSTS.has(host) || host.startsWith('169.254.')) return { ok: false, reason: 'nothing was done: cloud metadata or link-local address is blocked' };
  return { ok: true, url: parsed.href, origin: parsed.origin, hostname: host, parsed };
}

// Hostname-only tokens (never pathname or query parameters, which an untrusted link can stuff with user words).
export function mtUrlTokens(parsed) {
  if (!parsed?.hostname) return [];
  const hostParts = parsed.hostname.toLowerCase().split('.').filter((p) => p.length >= 2 && !isReservedHostLabel(p) && !mtDigits(p));
  const portTok = parsed.port ? [parsed.port] : [];
  return [...new Set([...hostParts, ...portTok])];
}

const isBoundaryChar = (c) => !c || c <= ' ' || '"\'“”()[]{}<>,;!?/\\'.includes(c);

function hasLiteralHostOrOrigin(text, host, origin) {
  const low = String(text ?? '').toLowerCase();
  if (origin && low.includes(origin.toLowerCase())) return true;
  if (!host || (!host.includes('.') && host !== 'localhost')) return false;
  for (let at = low.indexOf(host); at >= 0; at = low.indexOf(host, at + 1)) {
    const before = low[at - 1] ?? '';
    const after = low[at + host.length] ?? '';
    if ((isBoundaryChar(before) || before === '/' || before === '@') && (isBoundaryChar(after) || after === ':' || after === '.')) return true;
  }
  return false;
}

function mtMentioned(parsed, userTexts) {
  if (!parsed?.hostname) return false;
  const host = parsed.hostname.toLowerCase();
  const origin = parsed.origin?.toLowerCase() ?? '';
  return userTexts.some((txt) => hasLiteralHostOrOrigin(txt, host, origin));
}

const getExplicitPermissions = (job) =>
  [job?.permissions, job?.turnIntent?.permissions, job?.intentIr?.permissions, job?.intent?.permissions]
    .find((cand) => cand && typeof cand === 'object' && cand.__explicitNav !== false) ?? null;

function deriveFallbackPermissions(job, _step, v) {
  const texts = mtUserTexts(job);
  const hostGrounded = Boolean(v?.ok && texts.length && mtMentioned(v.parsed, texts));
  const hasPrior = (job?.past?.filter((p) => !p.held).length ?? 0) > 0;
  return asPermissions({
    allowNewTab: hostGrounded,
    allowSwitchTab: false,
    allowCrossOrigin: hostGrounded,
    allowHistoryNav: hasPrior,
    allowedHosts: hostGrounded ? [v.hostname] : [],
  });
}

export function formatSurfaceKey(tabIdOrKey) {
  const raw = tabIdOrKey === null || tabIdOrKey === undefined ? '' : String(tabIdOrKey).trim();
  return !raw ? 'tab:active' : raw.includes(':') ? raw : `tab:${raw}`;
}

export function resetJobSurfaceState(job, screen, nextTabId = null, docGeneration = undefined) {
  if (job) { job.controlRiskCache?.clear?.(); job.doubted = []; job.elsewhere = null; }
  if (!screen || typeof screen !== 'object') return;
  if (nextTabId !== null && nextTabId !== undefined) {
    const sk = formatSurfaceKey(nextTabId);
    const switched = Boolean(screen.surfaceKey && screen.surfaceKey !== sk);
    [screen.surfaceId, screen.surfaceKey] = [sk, sk];
    if (docGeneration !== undefined) screen.docGeneration = Number(docGeneration) || 0;
    else if (switched || screen.docGeneration === undefined) screen.docGeneration = (Number(screen.docGeneration) || 0) + 1;
  } else if (docGeneration !== undefined) screen.docGeneration = Number(docGeneration) || 0;
  else if (screen.surfaceId && !screen.surfaceKey) screen.surfaceKey = formatSurfaceKey(screen.surfaceId);
}

const surfaceScopeOf = (raw = {}, surface = {}) => ({
  surfaceKey: formatSurfaceKey(surface.surfaceKey ?? surface.tabId ?? raw.surfaceKey ?? raw.surfaceId ?? raw.tabId),
  envInstanceId: String(surface.envInstanceId ?? raw.envInstanceId ?? 'web:default'),
  docGeneration: Number(surface.docGeneration ?? raw.docGeneration ?? 0) || 0,
});

export const stampSurfaceObservation = (rawObs = {}, surface = {}) =>
  createObservationRecord({ ...rawObs, ...surfaceScopeOf(rawObs, surface) });

export const stampSurfaceDispatch = (rawDisp = {}, surface = {}) =>
  createDispatchRecord({ ...rawDisp, ...surfaceScopeOf(rawDisp, surface) });

export const recordSurfaceObservation = (graph, rawObs = {}, surface = {}) => {
  const rec = stampSurfaceObservation(rawObs, surface);
  return graph?.appendObservation ? graph.appendObservation(rec) : rec;
};

export const recordSurfaceDispatch = (graph, rawDisp = {}, surface = {}) => {
  const rec = stampSurfaceDispatch(rawDisp, surface);
  return graph?.appendDispatch ? graph.appendDispatch(rec) : rec;
};

export function filterCausalSurfaceObservations(dispatch, observations = []) {
  if (!dispatch || !Array.isArray(observations)) return [];
  const [envId, sk, minGen] = [String(dispatch.envInstanceId || 'web:default'), formatSurfaceKey(dispatch.surfaceKey), Number(dispatch.docGeneration) || 0];
  return observations.filter((o) => o && o.envInstanceId === envId && formatSurfaceKey(o.surfaceKey) === sk && (Number(o.docGeneration) || 0) >= minGen);
}

export function authorizeCrossSiteLink(job, target) {
  if (!target || target.asks === true) return false;
  const hrefCheck = target.href ? validateSafeHttpUrl(target.href) : null;
  if (!hrefCheck?.ok) return false;
  const explicit = getExplicitPermissions(job);
  if (explicit) {
    const perms = asPermissions(explicit);
    if (perms.stopBeforeCommit && target.asks) return false;
    if (perms.allowedHosts.some((h) => hrefCheck.hostname === h || hrefCheck.hostname.endsWith(`.${h}`))) return true;
  }
  const texts = mtUserTexts(job);
  return Boolean(texts.length && mtMentioned(hrefCheck.parsed, texts));
}

function buildCrossOriginAsk(step, controls, label, target = null) {
  const safe = cleanLabel(label || target?.name || target?.href || 'another website');
  const frozenControls = sanitizeObservationControls(controls);
  return {
    asks: {
      step, controls: frozenControls, confirmSig: frozenControls?.[0]?.confirmSig || '',
      pressed: target?.id, authorizedCrossOrigin: true,
      about: `“${safe}”`, words: `Say yes if “${safe}” should be opened`, heard: [],
    },
  };
}

export function authorizeSurfaceStep(ctx, job, step, currentOrigin = '') {
  if (!ctx?.fixes?.multiTab) return { ok: false, code: 'REFUSED', result: 'nothing was done: multi-tab navigation is switched off' };
  const op = canonicalOp(step?.do);
  if (!SURFACE_OP_SET.has(op)) return { ok: false, code: 'UNSUPPORTED', result: 'nothing was done: unknown surface step' };
  const normStep = op === step?.do ? step : { ...step, do: op };
  const [texts, controls] = [mtUserTexts(job), ctx?.screen?.controls ?? []];

  const urlCheck = (op === 'open_tab' || op === 'navigate') ? validateSafeHttpUrl(normStep.url ?? normStep.to, currentOrigin) : null;
  if (urlCheck && !urlCheck.ok) return { ok: false, code: 'REFUSED', result: urlCheck.reason };

  const explicit = getExplicitPermissions(job);
  const groundedHosts = urlCheck?.ok && mtMentioned(urlCheck.parsed, texts) ? [urlCheck.hostname] : [];
  const perms = explicit
    ? asPermissions({ ...asPermissions(explicit), allowedHosts: [...asPermissions(explicit).allowedHosts, ...groundedHosts] })
    : deriveFallbackPermissions(job, normStep, urlCheck);
  const verdict = authorizeNavigationFromIntent(normStep, perms, currentOrigin);
  if (!verdict.ok) {
    return verdict.askUser
      ? { ok: false, code: verdict.code, ...buildCrossOriginAsk(normStep, controls, verdict.origin) }
      : { ok: false, code: verdict.code, result: verdict.reason };
  }
  return verdict.url ? { ok: true, url: verdict.url } : { ok: true };
}

export function guardSurfaceOrCrossSiteStep(ctx, job, step, target) {
  if (isSurfaceStep(step)) {
    const liveOrigin = ctx?.currentOrigin ?? (typeof globalThis.tabCall === 'function' ? globalThis.tabCall('origin') || '' : '');
    const verdict = authorizeSurfaceStep(ctx, job, step, liveOrigin);
    if (verdict.result) return { result: verdict.result };
    if (verdict.asks) return { asks: verdict.asks };
    resetJobSurfaceState(job, ctx?.screen);
    if (job) job.acted = true;
    return null;
  }
  if (ctx?.fixes?.multiTab && step?.do === 'click' && target?.leaves) {
    if (authorizeCrossSiteLink(job, target)) {
      if (step && typeof step === 'object') AUTHORIZED_CROSS_ORIGIN_STEPS.add(step);
      if (job) job.left = true;
      resetJobSurfaceState(job, ctx?.screen);
      return undefined;
    }
    if (target.href && !validateSafeHttpUrl(target.href).ok) {
      return { result: validateSafeHttpUrl(target.href).reason };
    }
    if (ctx?.fixes?.asks !== false) {
      const hrefCheck = target.href ? validateSafeHttpUrl(target.href) : null;
      return buildCrossOriginAsk(step, ctx?.screen?.controls ?? [], target.name || hrefCheck?.origin || target.href || 'another website', target);
    }
    return { result: 'nothing was done: cross-origin navigation was not authorized by the user' };
  }
  return undefined;
}

export function pickTargetTab(tabs, currentId, rawSelector = 'next') {
  if (!Array.isArray(tabs) || tabs.length <= 1) return { ok: false, reason: 'nothing was done: there is no other tab open in this window' };
  const selRaw = String(rawSelector ?? 'next').trim();
  const selLow = selRaw.toLowerCase();
  const curIdx = Math.max(0, tabs.findIndex((t) => String(t?.id ?? '') === String(currentId)));
  const isWeb = (t) => validateSafeHttpUrl(t?.url || t?.pendingUrl || '').ok;

  const selCol = selLow.indexOf(':');
  if (selCol === 3 && selLow.slice(0, 3) === 'tab') {
    const wantedId = selRaw.slice(4).trim();
    if (!wantedId || wantedId.toLowerCase() === 'active') return { ok: false, reason: 'nothing was done: that tab is already open in front' };
    const byId = tabs.find((t) => String(t?.id ?? '') === wantedId);
    if (!byId) return { ok: false, reason: `nothing was done: tab ${selRaw} does not exist` };
    if (!isWeb(byId)) return { ok: false, reason: 'nothing was done: cannot switch to a browser settings or non-web tab' };
    return String(byId.id) === String(currentId) ? { ok: false, tab: byId, reason: 'nothing was done: that tab is already open in front' } : { ok: true, tab: byId };
  }

  const selNorm = normalizeTokens(selLow).join(' ');
  if (isWireTabDir(selNorm)) {
    const dir = selNorm === 'previous' || selNorm === 'prev' || selNorm === 'left' ? -1 : 1;
    for (let step = 1; step < tabs.length; step += 1) {
      const cand = tabs[(curIdx + dir * step + tabs.length) % tabs.length];
      if (isWeb(cand)) return { ok: true, tab: cand };
    }
    return { ok: false, reason: 'nothing was done: cannot switch to a browser settings or non-web tab' };
  }
  if (selNorm === 'first' || selNorm === 'last' || mtDigits(selNorm)) {
    const idx = selNorm === 'first' ? 0 : selNorm === 'last' ? tabs.length - 1 : Number(selNorm) - 1;
    const cand = tabs[idx];
    if (!cand) return { ok: false, reason: `nothing was done: tab ${selRaw} does not exist` };
    if (!isWeb(cand)) return { ok: false, reason: 'nothing was done: cannot switch to a browser settings or non-web tab' };
    return String(cand.id) === String(currentId) ? { ok: false, reason: 'nothing was done: that tab is already open in front' } : { ok: true, tab: cand };
  }
  const qWords = [...new Set([...selNorm.split(' ').filter(Boolean), ...segmentWords(selLow).map((w) => w.toLowerCase())])];
  const scored = tabs.filter((t) => String(t?.id ?? '') !== String(currentId)).map((t) => {
    const rawHay = `${String(t.title ?? '').toLowerCase()} ${String(t.url || t.pendingUrl || '').toLowerCase()}`;
    const hay = normalizeTokens(rawHay).join(' ');
    const exactSub = rawHay.includes(selLow) || (selNorm && hay.includes(selNorm)) ? 2 : 0;
    const wordHits = qWords.filter((w) => ([...w].some(mtCjk) ? rawHay.includes(w) : hay.includes(w))).length;
    return { tab: t, score: exactSub + wordHits };
  }).filter((r) => r.score > 0).sort((a, b) => b.score - a.score);
  if (!scored.length) return { ok: false, reason: `nothing was done: no open tab matched "${selRaw}"` };
  const webHit = scored.find((r) => isWeb(r.tab));
  return webHit ? { ok: true, tab: webHit.tab } : { ok: false, reason: 'nothing was done: cannot switch to a browser settings or non-web tab' };
}

const mtCommitted = (t) => Boolean(t && t.status === 'complete' && t.url && (!t.pendingUrl || t.pendingUrl === t.url));

async function mtWaitReady(tabId, expectedUrl = '', beforeUrl = '', signal = null) {
  const isBrowser = Boolean(globalThis.window?.document);
  const end = Date.now() + (isBrowser ? MOST_LOAD_MS : 120);
  let [tab, samePolls] = [await chrome.tabs.get(tabId).catch(() => null), 0];
  while (!signal?.aborted && tab && Date.now() < end && !(mtCommitted(tab) && (!expectedUrl || !beforeUrl || tab.url !== beforeUrl || expectedUrl === beforeUrl))) {
    const prevSig = `${tab.status ?? ''}|${tab.url ?? ''}|${tab.pendingUrl ?? ''}`;
    if (!isBrowser && ++samePolls > 2) break;
    await new Promise((r) => setTimeout(r, isBrowser ? 60 : 20));
    tab = await chrome.tabs.get(tabId).catch(() => null);
    if (tab && `${tab.status ?? ''}|${tab.url ?? ''}|${tab.pendingUrl ?? ''}` !== prevSig) samePolls = 0;
  }
  return tab;
}

async function mtEnablePanel(tabId, windowId) {
  const loc = globalThis.location;
  const relPath = loc?.pathname ? `${loc.pathname.startsWith('/') ? loc.pathname.slice(1) : loc.pathname}${loc.search || ''}` : `index.html?tab=${tabId}`;
  const path = relPath.startsWith('index.html') ? relPath : `index.html?tab=${tabId}`;
  await Promise.resolve(globalThis.chrome?.sidePanel?.setOptions?.({ path, enabled: true })).catch(() => {});
  Promise.resolve(globalThis.chrome?.runtime?.sendMessage?.({ type: 'vlive:multiTab', enabled: true, tabId, windowId, path })).catch(() => {});
  const perms = globalThis.chrome?.permissions;
  if (perms?.request) {
    const req = { permissions: ['tabs'], origins: ['http://*/*', 'https://*/*'] };
    if (!(await Promise.resolve(perms.contains?.(req)).catch(() => false))) await Promise.resolve(perms.request(req)).catch(() => false);
  }
}

export function createMultiTabWebsite(WebsiteClass, initialTabId, onEnd) {
  let [currentId, currentSite, activeFixes, current, boundScreen] = [initialTabId, '', [], new WebsiteClass(initialTabId, onEnd), null];
  const [docGens, tabUrls] = [new Map([[initialTabId, 1]]), new Map()];
  const curSurfaceKey = () => formatSurfaceKey(currentId);
  const curGen = () => docGens.get(currentId) ?? 1;
  const syncScreen = () => { if (boundScreen) resetJobSurfaceState(null, boundScreen, currentId, curGen()); };
  const syncSite = async (id) => {
    if (!docGens.has(id)) docGens.set(id, 1);
    const tab = await chrome.tabs.get(id).catch(() => null);
    const nextUrl = String(tab?.url || '');
    const prevUrl = tabUrls.get(id);
    if (prevUrl && nextUrl && prevUrl !== nextUrl) docGens.set(id, (docGens.get(id) ?? 1) + 1);
    if (nextUrl) tabUrls.set(id, nextUrl);
    const v = validateSafeHttpUrl(nextUrl);
    if (v.ok) currentSite = v.origin;
    syncScreen();
    return tab;
  };
  const rebind = async (nextId, alreadyClosed = false) => {
    if (!alreadyClosed) await Promise.resolve(current.close()).catch(() => {});
    currentId = nextId;
    current = new WebsiteClass(nextId, onEnd);
    await current.open(activeFixes);
    const tab = await syncSite(nextId);
    await Promise.resolve(chrome.scripting?.executeScript?.({ target: { tabId: nextId }, files: ['page_reader.js', 'page_user.js'] })).catch(() => {});
    await Promise.resolve(chrome.action?.setBadgeText?.({ tabId: nextId, text: 'ON' })).catch(() => {});
    return tab;
  };
  const hasActiveFix = (flag) => activeFixes.some((f) => f === flag);
  const out = (result, kind = 'refused') => {
    if (!hasActiveFix('structuredIO')) return { result, over: false };
    const isOk = kind === 'ok';
    const status = isOk ? 'ok' : (kind === 'pending' || kind === 'noop') ? 'noop' : 'refused';
    const code = isOk ? 'NAVIGATED' : kind === 'pending' ? 'PENDING_NAVIGATION' : kind === 'noop' ? 'NO_CHANGE' : 'REFUSED';
    const [sk, gen] = [curSurfaceKey(), curGen()];
    const outcome = { status, code, ok: status !== 'refused', changed: isOk, effectOccurred: isOk, surfaceKey: sk, docGeneration: gen, prose: result };
    return { result, over: false, receiptStatus: status, code, surfaceKey: sk, docGeneration: gen, outcome };
  };
  const pendingOut = () => out('nothing changed: navigation is pending', 'pending');
  const isCrossSiteErr = (err) => hasActiveFix('multiTab') && normalizeTokens(err?.message ?? '').slice(0, 5).join('_') === 'this_is_another_website_now';
  const isCrossOriginStepApproved = (step) => Boolean(step && (step.__authorizedCrossOrigin === true || step.__confirmedCommit === true || step.approvedCommit === true || AUTHORIZED_CROSS_ORIGIN_STEPS.has(step)));
  const stampLook = (looked) => (looked && typeof looked === 'object' ? { ...looked, surfaceKey: curSurfaceKey(), surfaceId: curSurfaceKey(), docGeneration: curGen() } : looked);

  return {
    get id() { return currentId; },
    get surfaceKey() { return curSurfaceKey(); },
    get docGeneration() { return curGen(); },
    bindScreen(screen) { boundScreen = screen; syncScreen(); return screen; },
    origin: () => currentSite,
    async open(fixes = []) {
      activeFixes = Array.isArray(fixes) ? fixes : [];
      await current.open(activeFixes);
      const tab = await syncSite(currentId);
      if (hasActiveFix('multiTab')) await mtEnablePanel(currentId, tab?.windowId ?? current.windowId);
    },
    async look() {
      const looked = await current.look();
      await syncSite(currentId);
      return stampLook(looked);
    },
    async act(step, sig = null) {
      if (sig?.aborted) return out('nothing was done: aborted', 'refused');
      if (!isSurfaceStep(step)) {
        const beforeUrl = tabUrls.get(currentId) || '';
        try { return await current.act(step, sig); } catch (err) {
          if (isCrossSiteErr(err) && isCrossOriginStepApproved(step) && !sig?.aborted) {
            const v = validateSafeHttpUrl((await mtWaitReady(currentId, '', beforeUrl, sig))?.url || '');
            if (v.ok && !sig?.aborted) {
              const rebound = await rebind(currentId, false);
              return mtCommitted(rebound) && rebound.url !== beforeUrl ? out(`the page changed: the page "${rebound.title || v.url}" is open now`, 'ok') : pendingOut();
            }
          }
          throw err;
        }
      }
      if (!hasActiveFix('multiTab')) return out('nothing was done: multi-tab navigation is switched off', 'refused');
      const [winId, op] = [current.windowId, canonicalOp(step.do)];
      if (op === 'open_tab') {
        const v = validateSafeHttpUrl(step.url ?? step.to, currentSite);
        if (!v.ok) return out(v.reason, 'refused');
        if (sig?.aborted) return out('nothing was done: aborted', 'refused');
        await Promise.resolve(current.close()).catch(() => {});
        const created = await chrome.tabs.create({ url: v.url, ...(winId !== undefined && { windowId: winId }), active: true });
        await mtWaitReady(created.id, v.url, '', sig);
        const tab = await rebind(created.id, true);
        return mtCommitted(tab) && validateSafeHttpUrl(tab.url).ok ? out(`the page changed: the page "${tab.title || v.url}" is open in a new tab now`, 'ok') : pendingOut();
      }
      if (op === 'switch_tab') {
        const tabs = await chrome.tabs.query(winId !== undefined ? { windowId: winId } : { currentWindow: true });
        const picked = pickTargetTab(tabs, currentId, step.to ?? step.surfaceId ?? step.direction ?? step.text ?? 'next');
        if (!picked.ok) return out(picked.reason, 'refused');
        if (sig?.aborted) return out('nothing was done: aborted', 'refused');
        await Promise.resolve(current.close()).catch(() => {});
        await chrome.tabs.update(picked.tab.id, { active: true });
        await mtWaitReady(picked.tab.id, '', '', sig);
        const tab = await rebind(picked.tab.id, true);
        return mtCommitted(tab) ? out(`the page changed: switched to tab "${tab.title || tab.url || picked.tab.id}"`, 'ok') : pendingOut();
      }
      if (op === 'navigate') {
        const v = validateSafeHttpUrl(step.url ?? step.to, currentSite);
        if (!v.ok) return out(v.reason, 'refused');
        if (sig?.aborted) return out('nothing was done: aborted', 'refused');
        const beforeUrl = String((await chrome.tabs.get(currentId).catch(() => null))?.url || '');
        await Promise.resolve(current.close()).catch(() => {});
        await chrome.tabs.update(currentId, { url: v.url });
        await mtWaitReady(currentId, v.url, beforeUrl, sig);
        const tab = await rebind(currentId, true);
        if (!mtCommitted(tab)) return pendingOut();
        if (tab.url === beforeUrl) return v.url !== beforeUrl ? pendingOut() : out('nothing changed', 'noop');
        return out(`the page changed: the page "${tab.title || tab.url}" is open now`, 'ok');
      }
      if (op === 'back' || op === 'forward') {
        if (sig?.aborted) return out('nothing was done: aborted', 'refused');
        const beforeUrl = String((await chrome.tabs.get(currentId).catch(() => null))?.url || '');
        await Promise.resolve(current.close()).catch(() => {});
        const navFn = op === 'back' ? chrome.tabs.goBack : chrome.tabs.goForward;
        let moved = true;
        if (typeof navFn === 'function') await Promise.resolve(navFn.call(chrome.tabs, currentId)).catch(() => { moved = false; });
        else if (chrome.scripting?.executeScript) await chrome.scripting.executeScript({ target: { tabId: currentId }, func: (dir) => globalThis.history?.[dir]?.(), args: [op] }).catch(() => { moved = false; });
        else moved = false;
        const after = await mtWaitReady(currentId, '', beforeUrl, sig);
        if (after?.url && !validateSafeHttpUrl(after.url).ok) {
          if (beforeUrl) { await chrome.tabs.update(currentId, { url: beforeUrl }); await mtWaitReady(currentId, beforeUrl, '', sig); }
          await rebind(currentId, true);
          return out('nothing was done: cannot navigate to a non-web page in history', 'refused');
        }
        const tab = await rebind(currentId, true);
        if (!moved) return out('nothing changed', 'noop');
        if (!mtCommitted(tab)) return pendingOut();
        return tab.url === beforeUrl ? out('nothing changed', 'noop') : out(`the page changed: the page "${tab.title || tab.url}" is open now`, 'ok');
      }
      return out('nothing was done: unknown surface step', 'refused');
    },
    sampleGameSurface: () => (typeof current.sampleGameSurface === 'function' ? current.sampleGameSurface() : Promise.resolve(null)),
    releaseHeldInputs: () => (typeof current.releaseHeldInputs === 'function' ? current.releaseHeldInputs() : Promise.resolve(null)),
    close: () => current.close(),
  };
}
