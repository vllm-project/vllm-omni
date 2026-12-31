// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const canonicalizePointStep = (s) => s;
export const [encodeGameplayPlannerContent, decodeGameplayPlanFields, scheduleStrategistHint] = [(_ir, b) => b, (_o, p) => p, () => {}];
const [adapterCapabilities, asPlan, getRoleAdapter, isOpSupported, listRoleAdapters, markDragDecoderInstalled, registerRoleAdapter] = [() => ({}), (p) => p, () => null, () => true, () => [], () => {}, () => {}];

// Single model-selection entry point for the entire application.
// No file outside `models/` may import a specific model subfolder directly.
import * as qwenCalls from './qwen_omni/calls.mjs';
import { buildEscalationTopology, buildTurnIntentRequest, classifyFastUtterance, createEscalationNode, DEFAULT_ASR_MODEL, encodePcm16Wav, fastAsr, shouldEscalatePlan, TURN_INTENT_SCHEMA, turnIntentToIntentIR, wavToBase64 } from './fast_asr.mjs';
registerRoleAdapter('fast_asr', fastAsr);
export { buildEscalationTopology, buildTurnIntentRequest, classifyFastUtterance, createEscalationNode, DEFAULT_ASR_MODEL, encodePcm16Wav, fastAsr, shouldEscalatePlan, TURN_INTENT_SCHEMA, turnIntentToIntentIR, wavToBase64 };
import { DEFAULT_MINICPM_MODEL, isMiniCpmModelId, minicpmO, parseMiniCpmXmlToolCall, stripThinkingBlocks } from './minicpm_o.mjs';
import * as qwenWords from './qwen_omni/index.mjs';
import { createRequestBuilder } from './request.mjs';
export const DEFAULT_QWEN_MODEL = 'Qwen/Qwen3-Omni-30B-A3B-Instruct';
export { DEFAULT_MINICPM_MODEL, isMiniCpmModelId, parseMiniCpmXmlToolCall, stripThinkingBlocks };
const qwenOmni = { id: 'qwen_omni', label: 'Qwen3-Omni (vLLM-Omni)', calls: qwenCalls, capabilities: { nativeTools: false, structuredJson: true, continueFinalMessage: true, logprobs: true, duplexTools: true }, words: qwenWords };

const REGISTRY = new Map([[qwenOmni.id, qwenOmni], [minicpmO.id, minicpmO]]);
let current = qwenOmni;
export const listModels = () => [...REGISTRY.values()].map(({ id, label, capabilities }) => ({ id, label, capabilities }));
export const activeModel = () => current;
export function modelFor(id) {
  const adapter = REGISTRY.get(id);
  if (!adapter) throw new Error(`Unknown model adapter: ${id}`);
  return { adapter, argumentsOf: adapter.calls.argumentsOf, ...createRequestBuilder(adapter.calls, adapter.capabilities) };
}
export const registerModel = (id, adapter) => { REGISTRY.set(id, { id, ...adapter, words: { ...qwenWords, ...adapter.words } }); };
export let { argumentsOf } = qwenCalls;
export let { requestQuestion, question, parseRequest, leadsOf } = createRequestBuilder(qwenCalls, qwenOmni.capabilities);
export let {
  agreement, agreeing, askEachDone, askMade, askPairs, askWhere, askWhichIsTrue, begun, belonging, belongingNews,
  BLOCKS_QUESTION, changing, clicking, COLOUR_QUESTION, computer, dictating, doing, drawings, entering, examples,
  finishing, halting, joined, listing, live, moments, nicknamed, pointing, practice, reallyStopping, recalling,
  recallingAgain, reply, replying, rules, sending, stopping, tables, talk, tell, transcribing, translating,
  whichParts, writeDown,
} = qwenWords;

export function selectModel(id) {
  const built = modelFor(id);
  current = built.adapter;
  ({ argumentsOf, requestQuestion, question, parseRequest, leadsOf } = built);
  ({
    agreement, agreeing, askEachDone, askMade, askPairs, askWhere, askWhichIsTrue, begun, belonging, belongingNews,
    BLOCKS_QUESTION, changing, clicking, COLOUR_QUESTION, computer, dictating, doing, drawings, entering, examples,
    finishing, halting, joined, listing, live, moments, nicknamed, pointing, practice, reallyStopping, recalling,
    recallingAgain, reply, replying, rules, sending, stopping, tables, talk, tell, transcribing, translating,
    whichParts, writeDown,
  } = current.words);
  return current;
}

const MODEL_FAMILY_MAP = { minicpm: 'minicpm_o', openbmb: 'minicpm_o', molmo: 'molmoweb2', molmoweb: 'molmoweb2', allenai: 'molmoweb2', whisper: 'fast_asr', qwen: 'qwen_omni' };
export function inferAdapterForModel(modelId) {
  const segs = [];
  let cur = '';
  for (const ch of String(modelId ?? '').trim().toLowerCase()) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) cur += ch;
    else if (cur) { segs.push(cur); cur = ''; }
  }
  if (cur) segs.push(cur);
  for (const seg of segs) {
    let base = seg;
    while (base && base.at(-1) >= '0' && base.at(-1) <= '9') base = base.slice(0, -1);
    const hit = MODEL_FAMILY_MAP[seg] || MODEL_FAMILY_MAP[base];
    if (hit) return hit;
  }
  return '';
}

export const resolveAdapterForModel = (modelId) => REGISTRY.get(inferAdapterForModel(modelId)) || current;

export function syncModelAdapterControls(modelEl, adapterEl) {
  const syncFromModel = () => {
    const id = inferAdapterForModel(modelEl?.value);
    if (!id || !REGISTRY.has(id)) return;
    if (adapterEl && (!adapterEl.options?.length || adapterEl.options.some?.((o) => o.value === id) || [...(adapterEl.options ?? [])].some((o) => o.value === id))) adapterEl.value = id;
    if (current.id !== id) selectModel(id);
  };
  const syncFromAdapter = () => {
    const id = adapterEl?.value || '';
    if (!id) return;
    const curVal = String(modelEl?.value ?? '').trim();
    if (modelEl && id === 'minicpm_o' && (!curVal || curVal === DEFAULT_QWEN_MODEL)) modelEl.value = DEFAULT_MINICPM_MODEL;
    else if (modelEl && id === 'qwen_omni' && (!curVal || curVal === DEFAULT_MINICPM_MODEL)) modelEl.value = DEFAULT_QWEN_MODEL;
    if (REGISTRY.has(id)) selectModel(id);
  };
  adapterEl?.addEventListener?.('change', syncFromAdapter);
  for (const ev of ['input', 'change']) modelEl?.addEventListener?.(ev, syncFromModel);
  syncFromModel();
}

export * from './qwen_omni/index.mjs';
