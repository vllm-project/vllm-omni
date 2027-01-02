// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { activeModel } from '../models/index.mjs';

export const SERVER_BUSY = 'The server is busy with another session. Close that one, or press Start again in a minute.';
const RETRYABLE_REALTIME_CODES = new Set(['resource_exhausted', 'replica_unavailable', 'timeout', 'config_timeout']);

export const GAMEPLAY_DUPLEX_ACT_TOOL = Object.freeze({
  type: 'function', name: 'act', description: 'Perform one compact game or UI action on the active surface.',
  parameters: Object.freeze({
    type: 'object', required: Object.freeze(['do']), additionalProperties: false,
    properties: Object.freeze({
      do: Object.freeze({ type: 'string', enum: Object.freeze(['key', 'click', 'hover', 'drag', 'type', 'wait', 'done']) }),
      on: Object.freeze({ type: ['integer', 'string'] }), k: Object.freeze({ type: 'string' }),
      x: Object.freeze({ type: 'number' }), y: Object.freeze({ type: 'number' }),
      ms: Object.freeze({ type: 'integer', minimum: 0, maximum: 2000 }),
      btn: Object.freeze({ type: 'string', enum: Object.freeze(['left', 'right', 'middle']) }),
      to: Object.freeze({ type: ['array', 'integer', 'string'] }), text: Object.freeze({ type: 'string' }),
    }),
  }),
});
export const isRetryableRealtimeError = (errObj = {}, event = null) =>
  Boolean(errObj?.retryable === true || event?.retryable === true || event?.error?.retryable === true
    || RETRYABLE_REALTIME_CODES.has(String(errObj?.code ?? event?.error?.code ?? event?.code ?? '').trim().toLowerCase()));
export function supportsDuplexVideoFrames(capabilities = {}) {
  if (!capabilities || typeof capabilities !== 'object') return false;
  return capabilities.supports_video_input === true || [...(capabilities.optional_input_modalities ?? []), ...(capabilities.required_input_modalities ?? [])].some((m) => m === 'video');
}
export function negotiateVisualTransport(capabilities = {}, adapterCaps = null) {
  const [requiresVideo, hasVideo] = [Boolean(capabilities?.required_input_modalities?.some?.((m) => m === 'video')), supportsDuplexVideoFrames(capabilities)];
  const serverOrder = requiresVideo ? (hasVideo ? ['audio_paired_video_frames'] : []) : [...(capabilities?.supports_image_input === true ? ['still_image'] : []), ...(hasVideo ? ['audio_paired_video_frames'] : [])];
  if (!serverOrder.length) return 'none';
  const caps = adapterCaps ?? activeModel()?.capabilities ?? null;
  if (Array.isArray(caps?.visualTransports) && caps.visualTransports.length) return serverOrder.find((t) => caps.visualTransports.includes(t)) ?? 'none';
  const adapterHasVideo = Boolean(caps?.mediaIn?.some?.((m) => m === 'video'));
  return requiresVideo && !adapterHasVideo ? 'none' : (serverOrder.includes('still_image') && !adapterHasVideo ? 'still_image' : serverOrder[0]);
}
export const stripDataUrlPrefix = (raw = '') => { const str = String(raw ?? '').trim(), comma = str.startsWith('data:') ? str.indexOf(',') : -1; return comma >= 0 ? str.slice(comma + 1) : str; };
export function createDuplexResponseGuard({ maxCancelled = 256 } = {}) {
  const cap = Math.max(1, Number(maxCancelled) || 256);
  const [cancelled, plans, seenCalls, controllers, callNames] = [new Set(), new Map(), new Set(), new Map(), new Map()];
  let [activeId, lastId, sawTagged, untaggedOpen, epoch, untaggedCtrl] = ['', '', false, false, 0, new AbortController()];
  const evict = (col, has) => { if (col.size >= cap && !has) col.delete(col.keys().next().value); };
  const markCancelled = (k) => { if (k) { evict(cancelled, cancelled.has(k)); cancelled.add(k); } };
  const abortId = (id) => { const ctrl = controllers.get(id); if (ctrl) { ctrl.abort(); controllers.delete(id); } };
  function tombstone(rawId = undefined) {
    const [abortAll, id] = [rawId === undefined, String((rawId === undefined ? activeId : rawId) ?? '')];
    epoch += 1;
    if (abortAll) {
      for (const c of controllers.values()) c.abort();
      for (const k of new Set([activeId, lastId, ...plans.keys(), ...controllers.keys()])) markCancelled(k);
      controllers.clear(); plans.clear(); untaggedCtrl.abort(); untaggedCtrl = new AbortController();
      [activeId, lastId, untaggedOpen] = ['', '', false];
      return;
    }
    if (id) { abortId(id); plans.delete(id); markCancelled(id); } else { untaggedCtrl.abort(); untaggedCtrl = new AbortController(); }
    if (!id || id === activeId) [activeId, untaggedOpen] = ['', false];
    if (id && id === lastId) lastId = '';
  }
  return {
    get activeResponseId() { return activeId; },
    get cancelEpoch() { return epoch; },
    tombstone,
    isTombstoned: (rawId = '') => Boolean(rawId && cancelled.has(String(rawId))),
    planFor: (rawId = '') => (rawId ? plans.get(String(rawId)) : undefined),
    signalForResponse(rawId = '') {
      const id = String(rawId ?? '');
      if (!id) return untaggedCtrl.signal;
      if (cancelled.has(id)) { const c = new AbortController(); c.abort(); return c.signal; }
      if (!controllers.has(id)) { evict(controllers, false); controllers.set(id, new AbortController()); }
      return controllers.get(id).signal;
    },
    noteCall(callId = '', name = '') { const [k, n] = [String(callId ?? ''), String(name ?? '')]; if (k && n) { evict(callNames, callNames.has(k)); callNames.set(k, n); } },
    toolName: (callId = '') => callNames.get(String(callId ?? '')) ?? '',
    markCall(callId = '') { const key = String(callId ?? ''); if (key && seenCalls.has(key)) return false; if (key) { evict(seenCalls, false); seenCalls.add(key); } return true; },
    adoptIfUninitialized(rawId = '') {
      const nextId = typeof rawId === 'string' ? rawId : '';
      if (nextId && !sawTagged && !plans.size && !cancelled.has(nextId)) {
        [activeId, lastId, sawTagged] = [nextId, nextId, true];
        if (!controllers.has(nextId)) { evict(controllers, false); controllers.set(nextId, new AbortController()); }
      }
    },
    openResponse(rawId = '', planId = true) {
      const nextId = typeof rawId === 'string' ? rawId : '';
      [sawTagged, untaggedOpen] = [sawTagged || Boolean(nextId), !nextId];
      for (const prev of new Set([activeId, lastId])) if (prev && nextId && nextId !== prev) tombstone(prev);
      [activeId, lastId] = [nextId, nextId];
      if (nextId) { evict(plans, plans.has(nextId)); plans.set(nextId, planId); abortId(nextId); evict(controllers, false); controllers.set(nextId, new AbortController()); }
      else untaggedCtrl = new AbortController();
      return nextId;
    },
    finishResponse(event = {}) {
      const status = event?.type === 'response.cancelled' ? 'cancelled' : String(event?.response?.status ?? '');
      const [isAborted, did] = [status === 'cancelled' || status === 'failed', String(event?.response?.id ?? event?.response_id ?? (status === 'cancelled' || status === 'failed' ? activeId : '') ?? '')];
      const [priorActive, knownPlan] = [activeId, did ? plans.get(did) : undefined];
      sawTagged = sawTagged || Boolean(did);
      if (!did || !priorActive || did === priorActive) untaggedOpen = false;
      if (isAborted) tombstone(did || priorActive); else if (did && did === priorActive) activeId = '';
      return { status, isAborted, responseId: did, priorActive, matchesActive: !(did && priorActive && did !== priorActive), knownPlan };
    },
    isStale: (rawId = '') => { const id = String(rawId ?? ''); return !id ? (sawTagged && !untaggedOpen) : (cancelled.has(id) || (sawTagged && (activeId ? id !== activeId : !(lastId && id === lastId)))); },
    reset() {
      for (const c of controllers.values()) c.abort();
      [cancelled, plans, seenCalls, controllers, callNames].forEach((c) => c.clear());
      untaggedCtrl.abort();
      [activeId, lastId, sawTagged, untaggedOpen, epoch, untaggedCtrl] = ['', '', false, false, epoch + 1, new AbortController()];
    },
  };
}
