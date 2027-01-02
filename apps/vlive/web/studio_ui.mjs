// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Pure leaf DOM enhancer for the calm Studio UI (0 imports from models/runtime/tasks, 0 regexes, 0 natural-language word lists).

const QUESTION_MARKS = '?？؟¿;՞';
const ORB_ENUM_MAP = Object.freeze({
  idle: 'idle',
  ready: 'idle',
  listening: 'listening',
  hearing: 'listening',
  speech_started: 'listening',
  recording: 'listening',
  working: 'working',
  connecting: 'working',
  running: 'working',
  planning: 'working',
  confirm: 'confirm',
  held: 'confirm',
  hold: 'confirm',
  awaiting_confirmation: 'confirm',
  speaking: 'speaking',
  done: 'done',
  completed: 'done',
  ok: 'done',
  stopped: 'stopped',
  halted: 'stopped',
  error: 'stopped',
  refused: 'stopped',
  blocked: 'stopped',
  closed: 'stopped',
});

const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isEnumChar = (c) => isAsciiAlpha(c) || (c >= '0' && c <= '9') || c === '_' || c === '-';

function firstProtocolToken(raw) {
  const s = String(raw ?? '').trim();
  let i = 0;
  while (i < s.length && isEnumChar(s[i])) i += 1;
  return i > 0 ? s.slice(0, i).toLowerCase() : '';
}

export function formatModelBadge(raw) {
  const trimmed = String(raw ?? '').trim();
  if (!trimmed) return 'Model';
  const slash = trimmed.lastIndexOf('/');
  const base = slash >= 0 ? trimmed.slice(slash + 1) : trimmed;
  const low = base.toLowerCase();
  if (low.startsWith('minicpm-o-5_5')) return `MiniCPM-o 5.5${base.slice('MiniCPM-o-5_5'.length)}`;
  if (base.endsWith('-A3B-Instruct')) return base.slice(0, -'-A3B-Instruct'.length);
  if (base.endsWith('-Instruct')) return base.slice(0, -'-Instruct'.length);
  return base;
}

export function deriveOrbState(statusOrState, speakingHold = false) {
  if (speakingHold) return 'speaking';
  if (statusOrState && typeof statusOrState === 'object') {
    if (statusOrState.speakingHold || statusOrState.isSpeaking) return 'speaking';
    if (statusOrState.asksConfirmation || statusOrState.held === true) return 'confirm';
    if (statusOrState.isStopped || statusOrState.error) return 'stopped';
    if (statusOrState.isDone) return 'done';
    if (statusOrState.isListening) return 'listening';
    if (statusOrState.isWorking) return 'working';
    const rawEnum =
      statusOrState.state ??
      statusOrState.sessionState ??
      statusOrState.mode ??
      statusOrState.dataset?.state ??
      statusOrState.dataset?.sessionState ??
      statusOrState.dataset?.mode ??
      '';
    const enumKey = String(rawEnum).trim().toLowerCase();
    if (enumKey && Object.hasOwn(ORB_ENUM_MAP, enumKey)) return ORB_ENUM_MAP[enumKey];
    return deriveOrbState(statusOrState.statusText ?? statusOrState.textContent ?? '', false);
  }
  const raw = String(statusOrState ?? '').trim();
  if (!raw) return 'idle';
  if (QUESTION_MARKS.includes(raw.at(-1))) return 'confirm';
  const token = firstProtocolToken(raw);
  return Object.hasOwn(ORB_ENUM_MAP, token) ? ORB_ENUM_MAP[token] : 'idle';
}

function extractInlineLatency(text) {
  const s = String(text ?? '');
  const marker = ' s after ';
  const idx = s.indexOf(marker);
  if (idx <= 0) return '';
  let start = idx;
  while (start > 0) {
    const ch = s[start - 1];
    if ((ch >= '0' && ch <= '9') || ch === '.') start -= 1;
    else break;
  }
  const num = s.slice(start, idx);
  return num && Number.isFinite(Number(num)) ? `${num}s` : '';
}

export function initStudioUi(doc = globalThis.document, win = globalThis.window) {
  if (!doc || !doc.getElementById) return null;
  const byId = (id) => doc.getElementById(id);
  const statusEl = byId('status');
  const wordsEl = byId('words');
  const logEl = byId('log');
  const logEmptyEl = byId('log-empty');
  const orbEl = byId('voice-orb');
  const modelEl = byId('model');
  const modelNameEl = byId('studio-model-name') ?? byId('studio-model-pill');
  const drawerEl = byId('settings-drawer');
  const setupBtn = byId('setup-toggle');
  const taskEl = byId('task');
  const stageEl = byId('stage');
  const pulseMic = byId('pulse-mic');
  const pulseScreen = byId('pulse-screen');
  const pulseAct = byId('pulse-act');
  const pulseVoice = byId('pulse-voice');
  const latencyEl = byId('pulse-latency');

  const params = new URLSearchParams(win?.location?.search ?? '');
  const explicitCompact = params.get('compact');
  const hasTabParam = Boolean(params.get('tab'));
  const isNarrowSidePanel = () => hasTabParam && Number(win?.innerWidth) > 0 && Number(win?.innerWidth) <= 520;
  const nowMs = () => win?.performance?.now?.() ?? Date.now();

  let isCompact = explicitCompact === '1' || (explicitCompact !== '0' && isNarrowSidePanel());
  let userToggledDrawer = false;
  let speakingHold = false;
  let lastWords = String(wordsEl?.textContent ?? '').trim();
  let lastOrbState = 'idle';
  let lastStatusSig = '';
  let turnStartedAt = 0;
  const seenLogNodes = new WeakSet();

  const readStatusPayload = () => ({
    state: statusEl?.dataset?.state || statusEl?.dataset?.sessionState || doc.body?.dataset?.sessionState || '',
    mode: statusEl?.dataset?.mode || doc.body?.dataset?.sessionMode || '',
    statusText: statusEl?.textContent ?? '',
  });

  const setPulse = (el, on) => { if (el) el.setAttribute('data-active', on ? 'true' : 'false'); };
  const syncModelBadge = () => { if (modelNameEl && modelEl) modelNameEl.textContent = formatModelBadge(modelEl.value); };
  const syncSetupButton = () => { if (setupBtn && drawerEl) setupBtn.setAttribute('aria-expanded', drawerEl.open ? 'true' : 'false'); };

  const syncStageVisibility = () => {
    const taskVal = taskEl?.value || 'squares';
    if (doc.body?.dataset) {
      doc.body.dataset.compact = isCompact ? 'true' : 'false';
      doc.body.dataset.task = taskVal;
    }
    if (stageEl) stageEl.hidden = Boolean(isCompact && taskVal === 'job');
  };

  const syncOrbAndPulses = () => {
    const state = deriveOrbState(readStatusPayload(), speakingHold);
    lastOrbState = state;
    if (orbEl) orbEl.setAttribute('data-state', state);
    if (state === 'idle') {
      setPulse(pulseMic, false);
      setPulse(pulseScreen, false);
      setPulse(pulseAct, false);
      setPulse(pulseVoice, Boolean(String(wordsEl?.textContent ?? '').trim()));
    } else if (state === 'listening') setPulse(pulseMic, true);
    else if (state === 'working') { setPulse(pulseMic, true); setPulse(pulseScreen, true); }
    else if (state === 'speaking') setPulse(pulseVoice, true);
  };

  const processLogItem = (li) => {
    if (!li || li.tagName !== 'LI' || seenLogNodes.has(li)) return;
    seenLogNodes.add(li);
    const who = String(li.querySelector('b')?.textContent ?? '').trim();
    if (who && li.dataset.who !== who) li.dataset.who = who;
    if (who === 'Page' || who === 'Model') setPulse(pulseAct, true);
    if (who === 'Voice') setPulse(pulseVoice, true);
    if (who === 'You') {
      setPulse(pulseMic, true);
      if (!turnStartedAt || lastOrbState !== 'working') turnStartedAt = nowMs();
    }
    const parsedLatency = extractInlineLatency(li.textContent);
    if (parsedLatency && latencyEl) {
      latencyEl.textContent = parsedLatency;
      turnStartedAt = 0;
    } else if ((who === 'Page' || who === 'Model') && turnStartedAt > 0 && latencyEl) {
      const secs = Math.max(0.1, (nowMs() - turnStartedAt) / 1000);
      if (secs < 120) latencyEl.textContent = `${secs.toFixed(1)}s`;
      turnStartedAt = 0;
    }
  };

  const syncLogItems = (records = null) => {
    if (!logEl) return;
    if (records) {
      for (const rec of records) for (const node of rec.addedNodes) processLogItem(node);
    }
    const items = [...logEl.children];
    if (logEmptyEl) logEmptyEl.hidden = items.length > 0;
    for (const li of items) processLogItem(li);
  };

  const setCompact = (on) => {
    isCompact = Boolean(on);
    if (drawerEl) drawerEl.open = !isCompact;
    syncSetupButton();
    syncStageVisibility();
  };

  setCompact(isCompact);
  syncModelBadge();
  syncOrbAndPulses();
  lastStatusSig = JSON.stringify(readStatusPayload());
  syncLogItems();

  setupBtn?.addEventListener('click', () => {
    if (!drawerEl) return;
    userToggledDrawer = true;
    drawerEl.open = !drawerEl.open;
    syncSetupButton();
  });
  byId('settings-summary')?.addEventListener('click', () => { userToggledDrawer = true; });
  drawerEl?.addEventListener('toggle', syncSetupButton);
  win?.addEventListener?.('resize', () => {
    if (explicitCompact !== null || !hasTabParam) return;
    const next = isNarrowSidePanel();
    if (next === isCompact) return;
    isCompact = next;
    if (drawerEl && !userToggledDrawer) drawerEl.open = !isCompact;
    syncSetupButton();
    syncStageVisibility();
  });

  for (const ev of ['input', 'change']) modelEl?.addEventListener(ev, syncModelBadge);
  byId('phrasebook')?.addEventListener('change', () => setTimeout(syncModelBadge, 0));
  taskEl?.addEventListener('change', syncStageVisibility);
  byId('start')?.addEventListener('click', () => {
    speakingHold = false;
    turnStartedAt = 0;
    if (latencyEl) latencyEl.textContent = '—';
  });

  if (typeof MutationObserver === 'function') {
    if (statusEl) {
      new MutationObserver(() => {
        const payload = readStatusPayload();
        const sig = JSON.stringify(payload);
        if (sig !== lastStatusSig) {
          lastStatusSig = sig;
          speakingHold = false;
          const nextState = deriveOrbState(payload, false);
          if (nextState === 'listening') turnStartedAt = 0;
          else if (nextState === 'working') turnStartedAt = nowMs();
        }
        syncOrbAndPulses();
      }).observe(statusEl, { childList: true, characterData: true, subtree: true, attributes: true });
    }
    if (wordsEl) {
      new MutationObserver(() => {
        const cur = String(wordsEl.textContent ?? '').trim();
        if (cur && cur !== lastWords) { speakingHold = true; setPulse(pulseVoice, true); }
        else if (!cur) speakingHold = false;
        lastWords = cur;
        syncOrbAndPulses();
      }).observe(wordsEl, { childList: true, characterData: true, subtree: true });
    }
    if (logEl) new MutationObserver((records) => syncLogItems(records)).observe(logEl, { childList: true });
    if (taskEl) new MutationObserver(syncStageVisibility).observe(taskEl, { childList: true, attributes: true });
  }

  return { setCompact, getOrbState: () => orbEl?.getAttribute('data-state') || 'idle' };
}

if (globalThis.document) initStudioUi();
