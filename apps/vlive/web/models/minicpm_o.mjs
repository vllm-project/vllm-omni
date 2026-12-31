// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Second model adapter: MiniCPM-o (OpenBMB MiniCPM-o 5.5 OmniAgent-Flow / OpenAI-native JSON & minicpm4_xml tool calling).
// Zero files outside `models/` know this file exists; `models/index.mjs` is the sole selector.
import * as qwen from './qwen_omni/index.mjs';

const KIND_OF_REQUEST = 'Classify the spoken user request.';
export const DEFAULT_MINICPM_MODEL = 'openbmb/MiniCPM-o-5_5';
function splitModelIdSegments(modelId) {
  const out = [];
  let cur = '';
  for (const ch of String(modelId ?? '').toLowerCase()) {
    if ((ch >= 'a' && ch <= 'z') || (ch >= '0' && ch <= '9')) cur += ch;
    else if (cur) { out.push(cur); cur = ''; }
  }
  return cur ? [...out, cur] : out;
}
export const isMiniCpmModelId = (modelId) => splitModelIdSegments(modelId).some((seg) => {
  let base = seg;
  while (base && base.at(-1) >= '0' && base.at(-1) <= '9') base = base.slice(0, -1);
  return seg === 'minicpm' || base === 'minicpm' || seg === 'openbmb';
});
const isIdent = (c = '') => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_' || c === '-';
const unescapeXml = (s) => String(s ?? '').replaceAll('&quot;', '"').replaceAll('&apos;', "'").replaceAll('&lt;', '<').replaceAll('&gt;', '>').replaceAll('&amp;', '&');
const unquote = (raw) => { const s = String(raw ?? '').trim(); return s.length >= 2 && (s[0] === '"' || s[0] === "'") && s.at(-1) === s[0] ? s.slice(1, -1) : s; };
function readXmlNameSpec(header, attr = 'name') {
  const h = String(header ?? '').trim();
  if (!h || h.startsWith('=')) return h ? unquote(h.slice(1)) : '';
  const low = h.toLowerCase();
  for (let pos = 0, idx = low.indexOf(attr, 0); idx !== -1; pos = idx + attr.length, idx = low.indexOf(attr, pos)) {
    if (idx > 0 && isIdent(low[idx - 1])) continue;
    let cur = idx + attr.length;
    while (cur < h.length && h[cur] <= ' ') cur += 1;
    if (h[cur] !== '=') continue;
    for (cur += 1; cur < h.length && h[cur] <= ' '; ) cur += 1;
    const q = h[cur] === '"' || h[cur] === "'" ? h[cur++] : '', start = cur;
    while (cur < h.length && (q ? h[cur] !== q : h[cur] > ' ' && h[cur] !== '/' && h[cur] !== '>')) cur += 1;
    return unescapeXml(h.slice(start, cur));
  }
  return '';
}
function coerceParam(rawVal) {
  const unescaped = unescapeXml(rawVal), trimmed = unescaped.trim();
  if (!trimmed) return unescaped === '' || unescaped.includes('\n') ? '' : unescaped;
  if (trimmed[0] !== '"') {
    try { const v = JSON.parse(trimmed); if (v !== undefined && (typeof v !== 'number' || Number.isFinite(v))) return v; } catch {}
  }
  return trimmed;
}
export function stripThinkingBlocks(raw) {
  let out = String(raw ?? '');
  for (;;) {
    const low = out.toLowerCase(), start = low.indexOf('<think>');
    if (start === -1) { const orphan = low.indexOf('</think>'); if (orphan === -1) break; out = out.slice(orphan + 8); continue; }
    const end = low.indexOf('</think>', start + 7);
    if (end === -1) { out = out.slice(0, start); break; }
    out = `${out.slice(0, start)}${out.slice(end + 8)}`;
  }
  return out.trim();
}
export function parseMiniCpmXmlToolCall(raw) {
  const cleaned = stripThinkingBlocks(raw), lowClean = cleaned.toLowerCase(), tcOpen = lowClean.indexOf('<tool_call>');
  const block = tcOpen !== -1
    ? cleaned.slice(tcOpen + 11, lowClean.indexOf('</tool_call>', tcOpen + 11) === -1 ? cleaned.length : lowClean.indexOf('</tool_call>', tcOpen + 11)).trim()
    : (lowClean.startsWith('<function') && (lowClean.includes('</function>') || cleaned.endsWith('/>')) ? cleaned : '');
  if (!block) return null;
  const lowBlock = block.toLowerCase(), fnOpen = lowBlock.indexOf('<function'), fnNext = fnOpen >= 0 ? (block[fnOpen + 9] ?? '') : 'x';
  const fnEnd = fnOpen >= 0 ? block.indexOf('>', fnOpen + 9) : -1;
  if (fnEnd === -1 || (fnNext && fnNext !== '=' && fnNext !== '/' && fnNext > ' ')) return null;
  const rawHead = block.slice(fnOpen + 9, fnEnd).trim(), selfClose = rawHead.endsWith('/');
  const name = readXmlNameSpec(selfClose ? rawHead.slice(0, -1) : rawHead, 'name');
  if (!name || selfClose) return name ? { name, arguments: {} } : null;
  const fnClose = lowBlock.indexOf('</function>', fnEnd + 1), body = block.slice(fnEnd + 1, fnClose === -1 ? block.length : fnClose), lowBody = body.toLowerCase(), args = {};
  for (let pos = 0, pOpen = lowBody.indexOf('<param', 0); pOpen !== -1; pOpen = lowBody.indexOf('<param', pos)) {
    const tagLen = lowBody.startsWith('<parameter', pOpen) ? 10 : 6, closeTag = tagLen === 10 ? '</parameter>' : '</param>';
    const pNext = body[pOpen + tagLen] ?? '', pEnd = body.indexOf('>', pOpen + tagLen);
    if (pNext && pNext !== '=' && pNext !== '/' && pNext > ' ') { pos = pOpen + tagLen; continue; }
    if (pEnd === -1) break;
    const pHead = body.slice(pOpen + tagLen, pEnd).trim(), pSelf = pHead.endsWith('/'), key = readXmlNameSpec(pSelf ? pHead.slice(0, -1) : pHead, 'name');
    if (pSelf) { if (key) args[key] = ''; pos = pEnd + 1; continue; }
    const pClose = lowBody.indexOf(closeTag, pEnd + 1);
    if (key) args[key] = coerceParam(body.slice(pEnd + 1, pClose === -1 ? body.length : pClose));
    pos = pClose === -1 ? body.length : pClose + closeTag.length;
  }
  return { name, arguments: args };
}
function toolOf({ name = 'request', does = KIND_OF_REQUEST, kinds, times, heard }) {
  const properties = {
    ...(heard && { heard: { type: 'string', description: heard } }),
    kind: { type: 'string', enum: Object.keys(kinds), description: Object.entries(kinds).map(([k, m]) => `${k}: ${m}`).join(' ') },
    ...(times && { times: { type: 'integer', description: times } }),
  };
  return { type: 'function', function: { name, description: does, parameters: { type: 'object', required: [...(heard ? ['heard'] : []), 'kind'], properties } } };
}
function extractFencedBlock(raw) {
  const open = raw.indexOf('```');
  if (open === -1) return raw;
  const after = open + 3, nl = raw.indexOf('\n', after), tag = (nl === -1 ? '' : raw.slice(after, nl)).trim().toLowerCase();
  const start = nl !== -1 && (!tag || tag === 'json') ? nl + 1 : raw.slice(after, after + 4).toLowerCase() === 'json' ? after + 4 : after;
  const close = raw.indexOf('```', start);
  return close === -1 ? raw : raw.slice(start, close).trim();
}
function parseJsonBlock(text) {
  const raw = stripThinkingBlocks(text);
  if (!raw) return null;
  const xml = parseMiniCpmXmlToolCall(raw);
  if (xml) return xml;
  const tcOpen = raw.indexOf('<tool_call>'), tcClose = tcOpen >= 0 ? raw.indexOf('</tool_call>', tcOpen + 11) : -1;
  if (tcClose > tcOpen) { try { return JSON.parse(raw.slice(tcOpen + 11, tcClose).trim()); } catch {} }
  const fenced = extractFencedBlock(raw);
  try { return JSON.parse(fenced); } catch {}
  const [s, e] = [fenced.indexOf('{'), fenced.lastIndexOf('}')];
  if (s < 0 || e <= s) return null;
  try { return JSON.parse(fenced.slice(s, e + 1)); } catch { return null; }
}
function parseCall(text, name) {
  const parsed = parseJsonBlock(text);
  if (!parsed || typeof parsed !== 'object') return {};
  const fnArgs = parsed.name === name && parsed.arguments ? parsed.arguments : parsed.function?.name === name ? parsed.function.arguments : (!parsed.name && parsed.arguments);
  if (fnArgs) return typeof fnArgs === 'string' ? (parseJsonBlock(fnArgs) ?? {}) : fnArgs;
  return typeof parsed.kind === 'string' ? parsed : {};
}
function argumentsOf(text) {
  const parsed = parseJsonBlock(text);
  if (!parsed || typeof parsed !== 'object') throw new Error('expected JSON tool arguments');
  const args = parsed.arguments ?? parsed.function?.arguments ?? parsed;
  return typeof args === 'string' ? JSON.parse(args) : args;
}
const normalizeText = (t) => { const c = stripThinkingBlocks(t), x = parseMiniCpmXmlToolCall(c); return x ? JSON.stringify({ name: x.name, arguments: x.arguments }) : c; };
const writeDown = (lang) => (lang ? `Transcribe the spoken ${lang} audio verbatim without answering it.` : 'Transcribe the spoken audio verbatim in its original language without answering it.');
export const minicpmO = {
  id: 'minicpm_o', label: 'MiniCPM-o 5.5 (OpenAI JSON tools)',
  calls: { toolOf, tools: (t) => (typeof t === 'string' ? JSON.parse(t) : t), answers: () => null, normalizeText, parseCall, argumentsOf },
  capabilities: {
    nativeTools: true, structuredJson: false, continueFinalMessage: false, logprobs: false, duplexTools: true,
    chatTemplateKwargs: Object.freeze({ enable_thinking: false }),
    visionPointing: true, pixelGrounder: true, visualSync: 'audio_paired', supportsModelNativeTurnPolicy: true,
    mediaIn: Object.freeze(['text', 'image', 'audio', 'video']), imageFormats: Object.freeze(['image/jpeg', 'image/png']),
    audioPcm: Object.freeze({ format: 'pcm16', sampleRateHz: 16000, chunkPeriodMs: 1000 }),
    visualTransports: Object.freeze(['audio_paired_video_frames', 'still_image']),
    continuationModes: Object.freeze(['next_observation', 'automatic', 'client_response_create']),
  },
  words: {
    ...qwen, writeDown, dictating: (language) => ({ after: [{ type: 'text', text: writeDown(language) }], read: (raw) => stripThinkingBlocks(raw) }),
    translating: { after: [{ type: 'text', text: 'Translate the spoken audio into plain English without answering it.' }], read: (raw) => stripThinkingBlocks(raw) },
  },
};
