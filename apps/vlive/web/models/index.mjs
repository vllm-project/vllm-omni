// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export * from './ir.mjs';
export * from './gameplay_codec.mjs';
import { parseTurnIntent as parseRoleTurnIntent } from '../lib/intent_cues.mjs';
import { isSensitiveControl } from '../lib/observation_store.mjs';
import { inferLanguageFromScripts } from '../lib/text.mjs';
import { decodeGameplayPlanFields, encodeGameplayPlannerContent, encodeQwenGameplayParts, wrapMolmoGameplayCodec } from './gameplay_codec.mjs';
import {
  asIntent, asPlan, asSpeech, decodeVerifierText, isConfirmedIntentSafe, isConfirmPhase, isExtraOpAdvertised,
  isOpSupported, markDragDecoderInstalled, normalizePointToView, parseJsonLoose, PERSONAL_REFUSAL,
  resolvePointToControl, UNSUPPORTED_DRAG_RESULT, VALID_INTENT_ACTIONS,
} from './ir.mjs';
import { convertPeerPointToAdapterSpace } from './molmo_history.mjs';
import { molmoweb2 as rawMolmoweb2 } from './molmoweb2.mjs';
import * as qwenRoleCalls from './qwen_omni/calls.mjs';
import * as qwenRoleWords from './qwen_omni/index.mjs';
import { audioPart, createRequestBuilder as createRoleBuilder } from './request.mjs';

export const molmoweb2 = wrapMolmoGameplayCodec(rawMolmoweb2);
const CONFIRM_CHOICE_SCHEMA = Object.freeze({ type: 'object', additionalProperties: false, required: ['answer'], properties: { answer: { type: 'string', enum: ['yes', 'not_yes'] } } });
const BASE_JSON_OPS = Object.keys({ click: 1, type: 1, scroll: 1, key: 1, hotkey: 1, wait: 1, tell: 1, done: 1 });
const TAB_JSON_OPS = ['open_tab', 'switch_tab', 'navigate', 'back', 'forward'];
const ROLE_ACT_MAP = { stop: 'stop', confirm_no: 'agree_no', confirm_yes: 'agree_yes', modify: 'change', aside: 'aside', task: 'new' };
function mapRoleTurnIntent(tiRaw, transcript = '', language = '') {
  const [lang, ti] = [language || inferLanguageFromScripts(transcript, 'en'), parseRoleTurnIntent(tiRaw, { strict: false, rejectBadConfirm: true })];
  if (!ti) return { irKind: 'intent', action: (tiRaw?.turn_act === 'confirm_yes' || String(tiRaw ?? '').includes('confirm_yes')) ? 'agree_no' : 'unclear', transcript, inEnglish: transcript, language: lang, urgent: false, confidence: 0, uncertain: true, turnIntent: null };
  const [act, defer] = [ROLE_ACT_MAP[ti.turn_act] || 'new', ti.uncertain === true];
  const conf = defer && ti.turn_act !== 'aside' ? 0.65 : ti.turn_act === 'stop' ? 0.99 : (ti.turn_act === 'confirm_yes' || ti.turn_act === 'confirm_no') ? 0.98 : ti.turn_act === 'aside' ? 0.92 : 0.9;
  return { irKind: 'intent', action: act, transcript, inEnglish: transcript, language: lang, urgent: !defer && (ti.turn_act === 'stop' || ti.turn_act === 'confirm_no'), confidence: conf, ...(defer && { uncertain: true }), turnIntent: ti };
}
const qwenRoleReq = createRoleBuilder(qwenRoleCalls, { nativeTools: false, structuredJson: false, continueFinalMessage: true, logprobs: true, duplexTools: true });
const isAsciiAlpha = (c) => (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z');
const letterToNum = (s) => (typeof s === 'string' && s.length >= 1 && s.length <= 2 && [...s].every(isAsciiAlpha) ? [...s.toUpperCase()].reduce((n, c) => 26 * n + c.charCodeAt(0) - 64, 0) : Number(s));
const numToLetter = (n) => (n > 26 ? numToLetter(Math.floor((n - 1) / 26)) + numToLetter(((n - 1) % 26) + 1) : String.fromCharCode(64 + n));
const isTalkPhaseParts = (parts) => { const b = String(parts?.begins ?? '').trim().toLowerCase().split(' '); return (b[0] === 'the' && b[1] === 'speaker') || String(parts?.form ?? '').includes('stop_request'); };

function decodeRoleListener(text, obj, ir = {}, ctx = {}) {
  const [lang, confirm] = [ir.language || 'en', isConfirmPhase(ir, ctx)];
  const reqScope = ctx?.parts?.requiredCommitScope ?? ir?.requiredCommitScope ?? 'submit_or_pay';
  const failClosed = () => asIntent({ action: confirm ? 'agree_no' : 'unclear', transcript: confirm ? 'not_yes' : '', language: lang, confidence: 0, urgent: false });
  const isTalk = Boolean(confirm || ctx?.midJob || (ctx?.turnPhase && ctx.turnPhase !== 'initial') || isTalkPhaseParts(ctx?.parts));
  if (obj?.turn_act) {
    const mapped = mapRoleTurnIntent(obj, obj.transcript ?? text, lang);
    return confirm && !isConfirmedIntentSafe(mapped, reqScope) ? failClosed() : mapped;
  }
  if (obj?.answer === 'yes' || obj?.answer === 'not_yes') {
    const cand = asIntent({ ...obj, action: obj.answer === 'yes' ? 'agree_yes' : 'agree_no', transcript: obj.answer, language: lang, urgent: false });
    return cand.action === 'agree_yes' && !isConfirmedIntentSafe(cand, reqScope) ? failClosed() : cand;
  }
  if (obj) {
    if (!obj.action || !VALID_INTENT_ACTIONS.has(obj.action) || obj.action === 'unclear') return failClosed();
    const cand = asIntent({ language: lang, ...obj });
    return confirm && !(cand.action === 'agree_yes' && isConfirmedIntentSafe(cand, reqScope)) ? failClosed() : cand;
  }
  const lower = text.toLowerCase();
  if (lower === 'yes' || lower === 'not_yes') return asIntent({ action: lower === 'yes' ? 'agree_yes' : 'agree_no', transcript: text, language: lang, urgent: false });
  const kind = qwenRoleWords.talk.read(text), map = { stop: 'stop', change: 'change', go_on: 'continue', new: 'new', else: 'aside' };
  if (!confirm && kind && map[kind]) return asIntent({ action: map[kind], transcript: text, language: lang });
  if (lower === 'stop' || lower === 'stop!') return asIntent({ action: 'stop', transcript: text, language: lang });
  return !text || isTalk || lower.includes('<tool_call>') ? failClosed() : asIntent({ action: 'new', transcript: text, language: lang });
}

function resolveTarget(rawOn, controls = [], letters = true) {
  if (rawOn == null || rawOn === '') return null;
  if (typeof rawOn === 'number' && Number.isInteger(rawOn)) return rawOn;
  const s = String(rawOn).trim(), n = letters ? letterToNum(s) : Number(s);
  if (Number.isInteger(n) && n > 0 && (!controls.length || controls.some((c) => c.n === n))) return n;
  const byName = controls.filter((c) => c.n && String(c.name ?? '').toLowerCase() === s.toLowerCase());
  return byName.length === 1 ? byName[0].n : null;
}

const normKeyTok = (k) => (k === ' ' ? 'Space' : String(k ?? '').trim());
const resolveKeyField = (obj = {}) => (Array.isArray(obj.keys) && obj.keys.length ? obj.keys.map(normKeyTok).filter(Boolean).join('+') : normKeyTok(obj.key));

function formatQwenProposalSummary(p, ir) {
  if (!p) return 'wait';
  const [tag, pt] = [p.targetId ? numToLetter(p.targetId) : (p.targetLabel || ''), convertPeerPointToAdapterSpace(p, 'view', ir)];
  return JSON.stringify({
    do: p.op ?? 'wait', ...(tag && { on: tag }), ...(pt && { at: pt }),
    ...(p.text && { text: p.text }), ...(p.key && { key: p.key }), ...(p.value !== undefined && { value: p.value }),
    ...(p.url && { url: p.url }), ...(p.surfaceId && { surfaceId: p.surfaceId }), ...(p.to != null && { to: p.to }),
  });
}

function summarizePastEntry(s) {
  if (s?.said) return `${s.said}${s.result ? ` (${s.result})` : ''}`;
  const [act, st] = [s?.do || s?.op || 'step', s?.outcome?.code || s?.outcome?.status || s?.result || ''];
  const tgt = s?.on != null ? ` on ${s.on}` : (Array.isArray(s?.point) ? ` at ${s.point[0]},${s.point[1]}` : '');
  return `${act}${tgt}${s?.text ? ` "${s.text}"` : ''}${st ? ` (${st})` : ''}`;
}

const qwenRoleCodec = {
  id: 'qwen_omni', label: 'Qwen3-Omni (XML & Letter Marks)',
  capabilities: { silentWorker: false, visionPointing: false, pixelGrounder: false, actionFirst: false, multiImage: true },
  encode(role, ir = {}, ctx = {}) {
    const model = ctx.model || 'Qwen/Qwen3-Omni-30B-A3B-Instruct';
    const wantSilent = Boolean(ctx.silent || ir.silent) || !ir.sound?.length;
    if (role === 'listener') {
      if (ctx.parts) {
        const { form, ...cleanParts } = ctx.parts, isConfirm = isConfirmPhase(ir, ctx);
        const instructions = isConfirm ? `${cleanParts.instructions ?? ''}\nReply ONLY with JSON: {"answer":"yes"} or {"answer":"not_yes"}.`.trim() : cleanParts.instructions;
        const req = qwenRoleReq.question(model, { ...cleanParts, ...(instructions && { instructions }), silent: wantSilent, maxTokens: isConfirm ? 24 : (cleanParts.maxTokens ?? ctx.maxTokens ?? 200) }, ir.sound ?? [], 16000);
        return isConfirm ? { ...req, response_format: { type: 'json_schema', json_schema: { name: 'confirm_choice', strict: true, schema: CONFIRM_CHOICE_SCHEMA } } } : req;
      }
      const prompt = ctx.midJob ? qwenRoleWords.talk.question({ job: ir.jobText || qwenRoleWords.moments.UNWRITTEN, state: 'running' }) : { after: [{ type: 'text', text: qwenRoleWords.writeDown(ir.language === 'zh' ? '' : 'English') }] };
      const { form: _dropped, ...cleanPrompt } = prompt;
      return qwenRoleReq.question(model, { ...cleanPrompt, silent: wantSilent, maxTokens: ctx.maxTokens ?? 160 }, ir.sound ?? [], 16000);
    }
    if (role === 'verifier') {
      const p = ir.proposals?.[0];
      return qwenRoleReq.question(model, { silent: true, after: [...(ir.screenshotUrl ? [{ type: 'image_url', image_url: { url: ir.screenshotUrl } }] : []), { type: 'text', text: `The job: ${ir.jobText}\nProposed step: ${formatQwenProposalSummary(p, ir)}.\nReply APPROVE or REVISE: <reason> with {"do": ...}.` }], maxTokens: ctx.maxTokens ?? 160 }, [], 16000);
    }
    if (role === 'grounder') {
      return qwenRoleReq.question(model, { silent: true, after: [...(ir.screenshotUrl ? [{ type: 'image_url', image_url: { url: ir.screenshotUrl } }] : []), { type: 'text', text: `Locate "${ir.targetQuery || ir.targetLabel || ir.jobText}" in the 640x480 image as JSON: {"at": [x, y]}.` }], maxTokens: ctx.maxTokens ?? 80 }, [], 16000);
    }
    if (role === 'speaker') return qwenRoleReq.question(model, { silent: true, after: [{ type: 'text', text: ir.text ?? '' }], maxTokens: 120 }, [], 16000);
    const fixes = { letters: true, tell: true, ...(ir.fixes ?? {}) };
    const list = (ir.controls ?? []).filter((c) => c.n && !c.out).map((c) => `${fixes.letters ? numToLetter(c.n) : c.n}. ${c.kind} "${c.name ?? ''}", at ${c.x},${c.y}`).join('\n');
    const pastBlock = !ctx.formattedMoment && (ir.past ?? []).length ? `\n\nSteps so far:\n${ir.past.map((s) => `- ${summarizePastEntry(s)}`).join('\n')}` : '';
    const hintsBlock = (ir.hints ?? []).length ? `\n\nReference hints:\n${ir.hints.map((h) => `- ${h.kind ?? 'ref'}: ${h.targetId ?? h.label ?? ''}`).join('\n')}` : '';
    const peers = (ir.proposals ?? []).length ? `\n\nPeer proposals:\n${ir.proposals.map((p) => `- ${formatQwenProposalSummary(p, ir)} (${p.rationale || 'peer'})`).join('\n')}` : '';
    const feedback = (ir.critiques ?? []).length ? `\n\nVerifier feedback: ${ir.critiques.flatMap((c) => c.issues).join(' ')}` : '';
    const promptText = (ctx.formattedMoment ?? `The job: ${ir.jobText}${pastBlock}\n\nWhat can be seen now:\n${list || '(nothing)'}\n\nWhat is the next step?`) + hintsBlock + peers + feedback;
    const baseInstr = ctx.instructions || (qwenRoleWords.rules(fixes, false, '') + qwenRoleWords.examples(fixes, []));
    const tabInstr = isExtraOpAdvertised('open_tab', ir, ctx) && !baseInstr.includes('"open_tab"') ? `\n\n${qwenRoleWords.moments.MULTI_TAB_RULE}` : '';
    const dragInstr = isExtraOpAdvertised('drag', ir, ctx) && !baseInstr.includes('"drag"') ? qwenRoleWords.dragZoomRule({ letters: fixes.letters, dragZoom: true }) : '';
    const { after, instrHint } = encodeQwenGameplayParts(ir, promptText);
    return qwenRoleReq.question(model, {
      silent: wantSilent, instructions: `${baseInstr}${dragInstr}${tabInstr}${instrHint}`, ...(ctx.begins && { begins: ctx.begins }),
      after, maxTokens: ctx.maxTokens ?? (ctx.conciseAction ? 220 : 260),
    }, wantSilent ? [] : (ir.sound ?? []), 16000);
  },
  decode(role, raw, ir = {}, ctx = {}) {
    const text = String(raw ?? '').trim(), obj = parseJsonLoose(text);
    if (role === 'listener') return decodeRoleListener(text, obj, ir, ctx);
    if (role === 'verifier') {
      let vIn = text;
      if (!vIn.startsWith('{') && !vIn.endsWith('?')) {
        const body = vIn.endsWith('.') && !vIn.endsWith('..') ? vIn.slice(0, -1).trimEnd() : vIn, col = body.indexOf(':');
        const h0 = (col > 0 ? body.slice(0, col) : body).trim().toLowerCase(), head = h0 === 'approved' ? 'approve' : h0;
        if (['approve', 'revise', 'reject'].includes(head)) {
          if (col < 0) vIn = head;
          else {
            let rest = body.slice(col + 1).trim(), suggestedPlan = null; const b = rest.indexOf('{');
            if (head === 'revise' && b >= 0 && rest.endsWith('}')) {
              try { suggestedPlan = JSON.parse(rest.slice(b)); } catch { suggestedPlan = '__bad__'; }
              rest = rest.slice(0, b).trimEnd();
              const rToks = rest.split(' ');
              if (rToks.at(-1)?.toLowerCase() === 'with') rest = rToks.slice(0, -1).join(' ').trimEnd();
            } else if (b >= 0) suggestedPlan = '__bad__';
            const lowR = ` ${rest.toLowerCase()} `;
            if (suggestedPlan !== '__bad__' && !['approve', 'approved', 'revise', 'reject'].some((w) => w !== head && lowR.includes(` ${w} `))) vIn = JSON.stringify({ verdict: head, issues: rest ? [rest] : [], ...(suggestedPlan && { suggestedPlan }) });
          }
        }
      }
      return decodeVerifierText(vIn, { parseSuggested: (s, o) => { const obj2 = o ?? (s && typeof s === 'object' ? s : null); return obj2?.do ? qwenRoleCodec.decode('planner', typeof s === 'string' ? s : JSON.stringify(obj2), ir) : null; } });
    }
    if (role === 'grounder') {
      const at = obj?.at ?? obj?.point;
      if (Array.isArray(at) && at.length >= 2) {
        const hit = resolvePointToControl([Number(at[0]), Number(at[1])], ir.controls ?? []);
        const sens = Boolean(hit.sensitive || (hit.control && isSensitiveControl(hit.control)));
        return asPlan({ op: 'click', targetId: hit.control?.n ?? null, targetLabel: ir.targetQuery || ir.targetLabel || '', point: [Number(at[0]), Number(at[1])], coordSpace: 'view', blockedReason: sens ? PERSONAL_REFUSAL : '' });
      }
      return asPlan({ op: 'wait', needsGrounding: true });
    }
    if (role === 'speaker') return asSpeech({ text, language: ir.language || 'en' });
    const why = text.split('{')[0].trim().slice(0, 240);
    if (!obj) return { ...asPlan({ op: 'wait', rationale: why, needsGrounding: true }), unreadable: true };
    const isCoordDragAct = String(obj.action || '').toLowerCase() === 'left_click_drag';
    const op = isCoordDragAct ? 'drag' : (obj.do || obj.op || 'wait');
    if (op === 'type' && obj.text == null) return asPlan({ op: 'invalid', rationale: obj.rationale || why, needsGrounding: true });
    if (isCoordDragAct || (op === 'drag' && !isOpSupported('drag', ir))) return asPlan({ op: 'drag', rationale: obj.rationale || why, unsupported: true, blockedReason: UNSUPPORTED_DRAG_RESULT });
    const isSurfOp = TAB_JSON_OPS.includes(String(op));
    const targetId = isSurfOp ? null : resolveTarget(obj.on ?? obj.targetId, ir.controls ?? [], ir.fixes?.letters !== false);
    const at = Array.isArray(obj.at ?? obj.point) ? (obj.at ?? obj.point) : null;
    const from = Array.isArray(obj.from) && obj.from.length >= 2 ? [Number(obj.from[0]), Number(obj.from[1])] : null;
    const rawTo = obj.to !== undefined && obj.to !== null && obj.to !== '' ? obj.to : (op === 'drag' && (Array.isArray(obj.value) || (typeof obj.value === 'string' && obj.value.trim() && !Number.isFinite(Number(obj.value)))) ? obj.value : null);
    const to = Array.isArray(rawTo) && rawTo.length >= 2 ? [Number(rawTo[0]), Number(rawTo[1])] : rawTo !== null ? (isSurfOp ? String(rawTo) : (resolveTarget(rawTo, ir.controls ?? [], ir.fixes?.letters !== false) ?? rawTo)) : null;
    const url = typeof obj.url === 'string' && obj.url.trim() ? obj.url.trim() : ((op === 'open_tab' || op === 'navigate') && typeof obj.to === 'string' ? obj.to.trim() : '');
    const surfaceId = typeof obj.surfaceId === 'string' && obj.surfaceId.trim() ? obj.surfaceId.trim() : '';
    const value = rawTo !== obj.value && obj.value !== undefined && obj.value !== null && obj.value !== '' && Number.isFinite(Number(obj.value)) ? Number(obj.value) : undefined;
    const scale = obj.scale !== undefined && obj.scale !== null && obj.scale !== '' && Number.isFinite(Number(obj.scale)) ? Number(obj.scale) : undefined;
    const direction = typeof obj.direction === 'string' ? obj.direction : '';
    const placeEntries = ['row', 'column', 'table', 'what'].filter((k) => obj[k] !== undefined && obj[k] !== null && obj[k] !== '').map((k) => [k, obj[k]]);
    const place = placeEntries.length ? Object.fromEntries(placeEntries) : null, targetCtrl = targetId != null ? (ir.controls ?? []).find((c) => c.n === targetId) : null;
    const isDrawingStep = (op === 'click' || op === 'type') && !at && (Boolean(obj.what) || targetCtrl?.kind === 'drawing' || targetCtrl?.kind === 'corners');
    const needsGrounding = !isSurfOp && (Boolean(obj.needsGrounding) || isDrawingStep || ((op === 'click' || op === 'type') && targetId == null && !at && !(place && (place.row !== undefined || place.column !== undefined))));
    const tLbl = obj.what || obj.target || obj.targetLabel || (isDrawingStep ? (targetCtrl?.name || '') : '') || (typeof obj.on === 'string' && targetId == null ? obj.on : '');
    if (!isSurfOp && (op === 'click' || op === 'type') && targetId == null && !at && !place && !tLbl) return asPlan({ op: 'invalid', rationale: obj.rationale || why, needsGrounding: true });
    const sens = Boolean(targetCtrl && isSensitiveControl(targetCtrl));
    return decodeGameplayPlanFields(obj, asPlan({
      op, targetId, targetLabel: tLbl,
      point: at ? [Number(at[0]), Number(at[1])] : null, coordSpace: obj.coordSpace || (at ? 'view' : null),
      ...(url && { url }), ...(surfaceId && { surfaceId }),
      ...(from && { from }), ...(to != null && { to }), ...(value !== undefined && { value }), ...(scale !== undefined && { scale }), ...(direction && { direction }), ...(typeof obj.risk === 'string' && obj.risk && { risk: obj.risk }),
      place, text: obj.text ?? '', dy: Number(obj.dy) || 0, key: resolveKeyField(obj), rationale: obj.rationale || why, needsGrounding,
      ...(sens && { blockedReason: PERSONAL_REFUSAL }),
    }), ir);
  },
};

function buildJsonPlannerOps(ir, ctx) {
  const candidates = [...BASE_JSON_OPS, ...(isExtraOpAdvertised('hover', ir, ctx) ? ['hover'] : []), ...(isExtraOpAdvertised('drag', ir, ctx) ? ['drag'] : []), ...(isExtraOpAdvertised('zoom', ir, ctx) ? ['zoom'] : []), ...(isExtraOpAdvertised('open_tab', ir, ctx) ? TAB_JSON_OPS : [])];
  return candidates.filter((op) => isOpSupported(op, ir, ctx));
}

const openAiJsonCodec = {
  id: 'openai_json', label: 'OpenAI Native JSON Schema',
  capabilities: { silentWorker: true, visionPointing: false, pixelGrounder: false, actionFirst: true, multiImage: true },
  encode(role, ir = {}, ctx = {}) {
    const model = ctx.model || 'gpt-4o-mini';
    if (role === 'verifier') {
      return {
        model, temperature: 0, max_tokens: ctx.maxTokens ?? 160,
        messages: [
          { role: 'system', content: 'Verify whether the proposed browser action matches the user goal and targets the right listed control (host policy handles confirmation and payment holds separately; approve when the action accurately executes what the user asked). Reply with JSON: {"verdict":"approve"|"revise"|"reject","issues":["..."],"suggestedPlan":null}.' },
          { role: 'user', content: JSON.stringify({ goal: ir.jobText, proposal: ((p) => p && { op: p.op, ...(p.targetId != null && { targetId: p.targetId }), ...(p.targetLabel && { targetLabel: p.targetLabel }), ...(p.text && { text: p.text }), ...(p.key && { key: p.key }), ...(p.point && { point: p.point }) })(ir.proposals?.[0]), controls: (ir.controls ?? []).filter((c) => c.n && !c.out).map(({ n, kind, name, now, value }) => ({ id: n, kind, name, ...(now && { now }), ...(value && { value }) })) }) },
        ],
      };
    }
    if (role === 'listener') {
      const hasAudio = !ctx.silent && !ir.silent && Array.isArray(ir.sound) && ir.sound.length > 0;
      const promptTxt = ir.transcript || ir.jobText || '';
      const userContent = hasAudio
        ? [audioPart(ir.sound, ctx.sampleRate || 16000), ...(promptTxt ? [{ type: 'text', text: promptTxt }] : [{ type: 'text', text: 'Classify the spoken user utterance as JSON.' }])]
        : promptTxt;
      return {
        model, temperature: 0, max_tokens: ctx.maxTokens ?? 120,
        messages: [{ role: 'system', content: 'Classify user utterance as JSON: {"action":"new"|"change"|"stop"|"continue"|"aside"|"agree_yes"|"agree_no","transcript":"...","language":"en"}.' }, { role: 'user', content: userContent }],
      };
    }
    if (role === 'speaker') {
      return {
        model, temperature: 0, max_tokens: ctx.maxTokens ?? 120, ...(ir.mode === 'tts' && { modalities: ['text', 'audio'] }),
        messages: [
          { role: 'system', content: 'Speak the requested text concisely in the requested language.' },
          { role: 'user', content: JSON.stringify({ text: ir.text ?? ir.jobText ?? '', language: ir.language || 'en', mode: ir.mode || 'read_aloud' }) },
        ],
      };
    }
    if (role === 'grounder') {
      const target = ir.targetQuery || ir.targetLabel || ir.jobText || '';
      return {
        model, temperature: 0, max_tokens: ctx.maxTokens ?? 100,
        messages: [
          { role: 'system', content: 'Locate the target in the 640x480 image and reply with pure JSON: {"point":[x,y],"coordSpace":"view","targetLabel":""}.' },
          { role: 'user', content: [...(ir.screenshotUrl ? [{ type: 'image_url', image_url: { url: ir.screenshotUrl } }] : []), { type: 'text', text: JSON.stringify({ targetQuery: target, targetLabel: ir.targetLabel || target, goal: ir.jobText || target }) }] },
        ],
      };
    }
    const ops = buildJsonPlannerOps(ir, ctx), hasTabs = ops.includes('open_tab');
    const payload = {
      goal: ir.jobText,
      controls: (ir.controls ?? []).filter((c) => c.n && !c.out).map(({ n, kind, name, now, value, x, y }) => ({ id: n, kind, name, ...(now && { now }), ...(value && { value }), x, y })),
      ...((ir.controls ?? []).some((c) => !c.n && c.kind === 'text' && !c.out && c.name) && { texts: (ir.controls ?? []).filter((c) => !c.n && c.kind === 'text' && !c.out && c.name).slice(0, 12).map((c) => c.name) }),
      proposals: (ir.proposals ?? []).map((p) => {
        const pt = convertPeerPointToAdapterSpace(p, 'view', ir);
        return { op: p.op, targetId: p.targetId, targetLabel: p.targetLabel, text: p.text, ...(pt && { point: pt, coordSpace: 'view' }) };
      }),
      critiques: (ir.critiques ?? []).map(({ verdict, issues }) => ({ verdict, issues })),
      ...((ir.past ?? []).length > 0 && { past: ir.past.map(summarizePastEntry) }),
      ...((ir.hints ?? []).length > 0 && { hints: ir.hints }),
      ...((Array.isArray(ir.supportedOps) || hasTabs || ops.includes('hover')) && { supportedOps: ops }),
    };
    const { content, sysHint } = encodeGameplayPlannerContent(ir, payload);
    const actionFirst = Boolean(ctx.conciseAction || (ctx.actionFirst ?? openAiJsonCodec.capabilities.actionFirst));
    const [opsEnum, surfFields] = [ops.map((o) => `"${o}"`).join('|'), hasTabs ? ',"url":"","surfaceId":"","to":""' : ''];
    const baseSys = actionFirst
      ? `Choose the next browser step as pure action-first JSON (emit "op" and target fields first; omit "rationale" unless needed): {"op":${opsEnum},"targetId":1,"targetLabel":"","text":"","key":""${surfFields},"needsGrounding":false}.`
      : `Choose the next browser step as pure JSON: {"op":${opsEnum},"targetId":1,"targetLabel":"","text":"","key":""${surfFields},"needsGrounding":false,"rationale":""}.`;
    return { model, temperature: 0, max_tokens: ctx.maxTokens ?? (ctx.conciseAction ? 120 : 200), messages: [{ role: 'system', content: `${baseSys}${sysHint}` }, { role: 'user', content }] };
  },
  decode(role, raw, ir = {}, ctx = {}) {
    const text = String(raw ?? '').trim(), obj = parseJsonLoose(text);
    if (role === 'listener') return decodeRoleListener(text, obj, ir, ctx);
    if (role === 'verifier') return decodeVerifierText(text, { parseSuggested: (sTxt, o) => ((o?.op || o?.do) ? openAiJsonCodec.decode('planner', sTxt, ir) : null) });
    if (role === 'speaker') return asSpeech({ text: obj?.text ?? text, language: ir.language || 'en' });
    if (role === 'grounder') {
      const rawPt = obj?.point ?? obj?.at ?? obj?.coordinate;
      const vp = rawPt ? normalizePointToView(rawPt, obj?.coordSpace || 'view') : null;
      const hit = vp ? resolvePointToControl(vp, ir.controls ?? []) : { control: null, sensitive: false };
      const sens = Boolean(hit.sensitive || (hit.control && isSensitiveControl(hit.control)));
      return asPlan({ op: 'click', targetId: hit.control?.n ?? null, targetLabel: obj?.targetLabel || ir.targetQuery || ir.targetLabel || '', point: vp ? [Math.round(vp[0]), Math.round(vp[1])] : null, coordSpace: vp ? 'view' : null, ...(obj?.targetSpec && { targetSpec: obj.targetSpec }), needsGrounding: !vp && !obj?.targetSpec, blockedReason: sens ? PERSONAL_REFUSAL : '' });
    }
    if (!obj) return { ...asPlan({ op: 'wait', rationale: text, needsGrounding: true }), unreadable: true };
    const rawPt = obj.point ?? obj.at;
    const vp = Array.isArray(rawPt) ? normalizePointToView(rawPt, obj.coordSpace || 'view') : null, hit = vp ? resolvePointToControl(vp, ir.controls ?? []) : { control: null, sensitive: false };
    const isCoordDragAct = String(obj.action || '').toLowerCase() === 'left_click_drag';
    const op = isCoordDragAct ? 'drag' : (obj.op || obj.do || 'wait'), isSurfOp = TAB_JSON_OPS.includes(String(op));
    if (op === 'type' && obj.text == null) return asPlan({ op: 'invalid', rationale: obj.rationale ?? '', needsGrounding: true });
    if (isCoordDragAct || (op === 'drag' && !isOpSupported('drag', ir))) return asPlan({ op: 'drag', rationale: obj.rationale ?? '', unsupported: true, blockedReason: UNSUPPORTED_DRAG_RESULT });
    const targetId = isSurfOp ? null : (obj.targetId ?? (op === 'key' ? null : hit.control?.n) ?? resolveTarget(obj.on, ir.controls ?? [], true));
    const tCtrl = targetId != null ? (ir.controls ?? []).find((c) => c.n === targetId) : null;
    const sens = Boolean(hit.sensitive || (hit.control && isSensitiveControl(hit.control)) || (tCtrl && isSensitiveControl(tCtrl)));
    const url = typeof obj.url === 'string' && obj.url.trim() ? obj.url.trim() : ((op === 'open_tab' || op === 'navigate') && typeof obj.to === 'string' ? obj.to.trim() : '');
    const surfaceId = typeof obj.surfaceId === 'string' && obj.surfaceId.trim() ? obj.surfaceId.trim() : '';
    const rawTo = obj.to != null && obj.to !== '' ? obj.to : (op === 'drag' && (Array.isArray(obj.value) || (typeof obj.value === 'string' && obj.value.trim() && !Number.isFinite(Number(obj.value)))) ? obj.value : null);
    const normTo = rawTo == null ? null : isSurfOp ? String(rawTo) : Array.isArray(rawTo) && rawTo.length >= 2 ? [Number(rawTo[0]), Number(rawTo[1])] : (resolveTarget(rawTo, ir.controls ?? [], true) ?? rawTo);
    const numVal = rawTo !== obj.value && obj.value !== undefined && obj.value !== null && obj.value !== '' && Number.isFinite(Number(obj.value)) ? Number(obj.value) : undefined;
    return decodeGameplayPlanFields(obj, asPlan({
      op, targetId, targetLabel: obj.targetLabel ?? '', point: vp ? [Math.round(vp[0]), Math.round(vp[1])] : null, coordSpace: vp ? 'view' : null,
      ...(url && { url }), ...(surfaceId && { surfaceId }), ...(normTo != null && { to: normTo }), ...(numVal !== undefined && { value: numVal }), ...(typeof obj.direction === 'string' && obj.direction && { direction: obj.direction }),
      ...(typeof obj.risk === 'string' && obj.risk && { risk: obj.risk }),
      text: obj.text ?? '', dy: Number(obj.dy) || 0, key: resolveKeyField(obj), rationale: obj.rationale ?? '',
      needsGrounding: !isSurfOp && (Boolean(obj.needsGrounding) || ((op === 'click' || op === 'type') && targetId == null && !vp)),
      blockedReason: sens ? PERSONAL_REFUSAL : '',
    }), ir);
  },
};

const KIND_TO_ACTION = { stop_request: 'stop', change_request: 'change', continuation_request: 'continue', words_to_someone_else: 'aside', new_request: 'new' };
const minicpmRoleCodec = {
  ...openAiJsonCodec, id: 'minicpm_o', label: 'MiniCPM-o 5.5 (OpenAI JSON)',
  capabilities: { silentWorker: false, visionPointing: true, pixelGrounder: true, multiImage: true, actionFirst: true, mediaIn: Object.freeze(['text', 'image', 'audio', 'video']), mediaOut: Object.freeze(['text', 'audio']) },
  encode(role, ir = {}, ctx = {}) {
    const req = openAiJsonCodec.encode(role, ir, { ...ctx, model: ctx.model || DEFAULT_MINICPM_MODEL });
    return { ...req, chat_template_kwargs: { enable_thinking: false, ...(req.chat_template_kwargs ?? {}) } };
  },
  decode(role, raw, ir = {}, ctx = {}) {
    const cleaned = stripThinkingBlocks(raw), xml = parseMiniCpmXmlToolCall(cleaned);
    if (!xml) return openAiJsonCodec.decode(role, cleaned, ir, ctx);
    const args = xml.arguments && typeof xml.arguments === 'object' ? xml.arguments : {};
    const payload = role === 'listener' && args.kind && !args.action
      ? { ...args, action: KIND_TO_ACTION[args.kind] || args.kind }
      : role === 'planner' && !args.op && !args.do && !args.action ? { op: xml.name, ...args } : args;
    return openAiJsonCodec.decode(role, JSON.stringify(payload), ir, ctx);
  },
};

const ROLE_ADAPTERS = new Map([['qwen_omni', qwenRoleCodec], ['molmoweb2', molmoweb2], ['openai_json', openAiJsonCodec], ['minicpm_o', minicpmRoleCodec]]);
export const registerRoleAdapter = (id, codec) => { ROLE_ADAPTERS.set(id, { id, ...codec }); };
export const getRoleAdapter = (id) => ROLE_ADAPTERS.get(id);
export const listRoleAdapters = () => [...ROLE_ADAPTERS.keys()];
function resolveRoleCodec(id) {
  const key = typeof id === 'string' ? id.trim() : (id == null ? '' : String(id).trim());
  if (!key) return qwenRoleCodec;
  return ROLE_ADAPTERS.get(key) ?? (() => { throw new Error(`Unknown role adapter: ${key}`); })();
}
export const adapterCapabilities = (id) => resolveRoleCodec(id).capabilities ?? {};
export const encodeRole = (id, role, ir, ctx) => resolveRoleCodec(id).encode(role, ir, ctx);
export const decodeRole = (id, role, raw, ir, ctx) => resolveRoleCodec(id).decode(role, raw, ir, ctx);

const TALK_WIRE_KIND = { stop: 'stop_request', agree_no: 'stop_request', change: 'change_request', continue: 'continuation_request', agree_yes: 'continuation_request', aside: 'words_to_someone_else', new: 'new_request' };

export function intentToWireText(intent, parts = {}) {
  if (isConfirmPhase(null, { parts })) return isConfirmedIntentSafe(intent, parts?.requiredCommitScope || 'submit_or_pay') ? 'yes' : 'not_yes';
  if (!intent || intent.action === 'unclear') return '';
  if (isTalkPhaseParts(parts)) {
    if (String(intent?.transcript ?? '').includes('"kind"')) return intent.transcript;
    const who = intent?.action === 'aside' ? 'someone else.' : 'the person working on the web page.';
    return `${who} Wants ${intent?.action || 'new'}.\n<tool_call>\n{"name": "request", "arguments": {"kind": "${TALK_WIRE_KIND[intent?.action] || 'new_request'}"}}\n</tool_call>`;
  }
  return intent?.transcript ?? '';
}

// Single model-selection entry point for the entire application.
// No file outside `models/` may import a specific model subfolder directly.
import * as qwenCalls from './qwen_omni/calls.mjs';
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
