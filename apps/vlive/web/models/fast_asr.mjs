// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Fast `/v1/audio/transcriptions` (Whisper / Qwen3-ASR) listener adapter, chunk-safe RIFF/WAV encoder,
// zero-regex vLLM `json_schema` `TURN_INTENT_SCHEMA` classifier, and typed 2-model escalation.
import { normalizeAuthorizedCommit, parseTurnIntent as parseCanonicalTurnIntent, TURN_INTENT_SCHEMA } from '../lib/intent_cues.mjs';
import { SAMPLE_RATE } from '../lib/protocol.mjs';
import { inferLanguageFromScripts } from '../lib/text.mjs';

export { normalizeAuthorizedCommit, TURN_INTENT_SCHEMA };

const [WAV_HEADER_BYTES, RIFF_TAIL_OFFSET, FMT_CHUNK_BYTES, PCM_FORMAT_CODE, MONO_CHANNELS, PCM_BYTES_PER_SAMPLE, PCM_BITS_PER_SAMPLE] = [44, 36, 16, 1, 1, 2, 16];
const [WAV_BASE64_CHUNK_BYTES, DEFAULT_STUCK_THRESHOLD, DEFAULT_MAX_ROUNDS, DEFAULT_MAX_CALLS, ESCALATION_PRIORITY, INTENT_MAX_TOKENS] = [8192, 2, 2, 14, 20, 200];
const [CONF_STOP, CONF_AGREE, CONF_ASIDE, CONF_DEFAULT, CONF_DEFER] = [0.99, 0.98, 0.92, 0.9, 0.65];
export const DEFAULT_ASR_MODEL = 'openai/whisper-large-v3-turbo';
const [DEFAULT_PRIMARY_PLANNER, DEFAULT_SECONDARY_PLANNER] = ['http://127.0.0.1:8092/allenai/molmoweb2_9B@molmoweb2', 'http://127.0.0.1:8091/Qwen/Qwen3-Omni-30B-A3B-Instruct@qwen_omni'];
const ACT_MAP = { stop: 'stop', confirm_no: 'agree_no', confirm_yes: 'agree_yes', modify: 'change', aside: 'aside', task: 'new' };
const FALSIFIED_OUTCOME_CODES = new Set(['NO_CHANGE', 'REFUSED', 'SELECT_NEEDS_VALUE', 'SCROLL_AT_BOUND']);
const INTENT_SYS = [
  'Classify user speech into strict JSON with all 10 required keys: {"turn_act":"task"|"stop"|"modify"|"confirm_yes"|"confirm_no"|"aside","expects_answer":bool,"authorized_commit":"none"|"cart_or_draft"|"submit_or_pay","withholds_commit":bool,"authorized_delete":bool,"references_prior_turn":bool,"goal_kind":"filter_or_view"|"prepare_or_cart"|"commit_action"|"answer_question"|"edit_fields","requirements":[short atomic targets/values],"requested_quantity":integer>=1,"uncertain":bool}.',
  'Remarks spoken to another person, family member, or child in the room (household reminders, doors, kitchen, shoes, packages, even containing "wait", "hold on", or "don\'t touch") are ALWAYS "aside", NEVER "stop".',
  'Use "stop" ONLY when directly telling the browser assistant to halt the web task without a replacement value; "modify" for mid-task edits; "confirm_yes"/"confirm_no" for confirmation replies.',
  'Set "withholds_commit":true and "authorized_commit":"none" whenever the speaker asks to wait, draft without sending, hold off, or stop before submitting.',
  'Set "requested_quantity" to how many separate units the speaker asks to add, order, or repeat ("two", "dos", "2" -> 2), else 1; set "uncertain":true when the speech is hesitant, ambiguous, or may be addressed to someone else.',
].join(' ');

const isNoise = (t) => !t || (t.startsWith('[') && t.endsWith(']')) || (((t.startsWith('(') && t.endsWith(')')) || (t.startsWith('*') && t.endsWith('*'))) && !t.includes(' '));
const toBytes = (p) => (p instanceof Uint8Array ? p : ArrayBuffer.isView(p) ? new Uint8Array(p.buffer, p.byteOffset, p.byteLength) : new Uint8Array(p));
const defaultIntent = (turn_act = 'task', goal_kind = 'edit_fields') => ({
  turn_act, expects_answer: false, authorized_commit: 'none', withholds_commit: false,
  authorized_delete: false, references_prior_turn: false, goal_kind, requirements: [], requested_quantity: 1, uncertain: false,
});

export function encodePcm16Wav(chunks = [], sampleRate = SAMPLE_RATE) {
  const views = chunks.filter(Boolean).map(toBytes), pcmBytes = views.reduce((sum, v) => sum + v.byteLength, 0);
  const out = new ArrayBuffer(WAV_HEADER_BYTES + pcmBytes), dv = new DataView(out), writeAscii = (at, s) => [...s].forEach((ch, i) => dv.setUint8(at + i, ch.charCodeAt(0)));
  writeAscii(0, 'RIFF'); dv.setUint32(4, RIFF_TAIL_OFFSET + pcmBytes, true); writeAscii(8, 'WAVEfmt ');
  dv.setUint32(16, FMT_CHUNK_BYTES, true); dv.setUint16(20, PCM_FORMAT_CODE, true); dv.setUint16(22, MONO_CHANNELS, true);
  dv.setUint32(24, sampleRate, true); dv.setUint32(28, sampleRate * MONO_CHANNELS * PCM_BYTES_PER_SAMPLE, true);
  dv.setUint16(32, MONO_CHANNELS * PCM_BYTES_PER_SAMPLE, true); dv.setUint16(34, PCM_BITS_PER_SAMPLE, true);
  writeAscii(36, 'data'); dv.setUint32(40, pcmBytes, true);
  const body = new Uint8Array(out, WAV_HEADER_BYTES);
  let offset = 0;
  for (const v of views) { body.set(v, offset); offset += v.byteLength; }
  return out;
}

export function wavToBase64(wavBuffer) {
  const [bytes, parts] = [toBytes(wavBuffer), []];
  for (let i = 0; i < bytes.length; i += WAV_BASE64_CHUNK_BYTES) {
    let [slice, end] = ['', Math.min(i + WAV_BASE64_CHUNK_BYTES, bytes.length)];
    for (let j = i; j < end; j += 1) slice += String.fromCharCode(bytes[j]);
    parts.push(slice);
  }
  return btoa(parts.join(''));
}

export function buildTurnIntentRequest(transcript, opts = {}) {
  const userText = `Awaiting confirmation: ${Boolean(opts.awaitingConfirm)}.${opts.priorJob ? ` Active/prior job: "${String(opts.priorJob).slice(0, 200)}".` : ''}\nTranscript: ${transcript}`;
  return { model: opts.model || 'Qwen/Qwen3-Omni-30B-A3B-Instruct', modalities: ['text'], temperature: 0, max_tokens: opts.maxTokens ?? INTENT_MAX_TOKENS, messages: [{ role: 'system', content: INTENT_SYS }, { role: 'user', content: userText }], response_format: { type: 'json_schema', json_schema: { name: 'turn_intent', strict: true, schema: TURN_INTENT_SCHEMA } } };
}

const parseTurnIntent = (raw) => parseCanonicalTurnIntent(raw, { strict: false, rejectBadConfirm: true });

export function turnIntentToIntentIR(turnIntent, transcript = '', language = '') {
  const lang = language || inferLanguageFromScripts(transcript, 'en');
  const parsed = parseTurnIntent(turnIntent);
  if (!parsed) {
    const rawStr = typeof turnIntent === 'string' ? turnIntent.trim() : '';
    const isConfirmAttempt = (turnIntent && typeof turnIntent === 'object' && turnIntent.turn_act === 'confirm_yes') ||
      (rawStr.startsWith('{') && rawStr.includes('confirm_yes'));
    if (isConfirmAttempt) {
      return { irKind: 'intent', action: 'agree_no', transcript, inEnglish: transcript, language: lang, urgent: false, confidence: 0, uncertain: true, turnIntent: null };
    }
    if ((turnIntent && typeof turnIntent === 'object') || rawStr.startsWith('{')) {
      return { irKind: 'intent', action: 'unclear', transcript, inEnglish: transcript, language: lang, urgent: false, confidence: 0, uncertain: true, turnIntent: null };
    }
    return turnIntentToIntentIR(defaultIntent('task'), transcript, lang);
  }
  const action = ACT_MAP[parsed.turn_act] || 'new';
  const defer = parsed.uncertain === true;
  const urgent = !defer && (parsed.turn_act === 'stop' || parsed.turn_act === 'confirm_no');
  const confidence = defer && parsed.turn_act !== 'aside' ? CONF_DEFER : parsed.turn_act === 'stop' ? CONF_STOP : (parsed.turn_act === 'confirm_yes' || parsed.turn_act === 'confirm_no') ? CONF_AGREE : parsed.turn_act === 'aside' ? CONF_ASIDE : CONF_DEFAULT;
  return { irKind: 'intent', action, transcript, inEnglish: transcript, language: lang, urgent, confidence, ...(parsed.uncertain && { uncertain: true }), turnIntent: parsed };
}

export function classifyFastUtterance(transcript, opts = {}) {
  if (transcript && typeof transcript === 'object' && transcript.turn_act) return turnIntentToIntentIR(transcript, opts.transcript ?? '', opts.language);
  const raw = String(transcript ?? '').trim(), lang = opts.language || inferLanguageFromScripts(raw, 'en');
  if (isNoise(raw)) return turnIntentToIntentIR(defaultIntent('aside', 'filter_or_view'), raw, lang);
  const sig = opts.signal ?? new AbortController().signal, ctx = { awaitingConfirm: Boolean(opts.awaitingConfirm), priorJob: opts.priorJob ?? '', language: lang };
  const unclearIr = () => ({ irKind: 'intent', action: ctx.awaitingConfirm ? 'agree_no' : 'unclear', transcript: raw, inEnglish: raw, language: lang, urgent: false, confidence: 0, turnIntent: null });
  if (opts.allowDirectJson !== false && !opts.ask && !opts.classifyIntent && raw.startsWith('{')) {
    const direct = parseTurnIntent(raw);
    if (direct) return turnIntentToIntentIR(direct, opts.transcript ?? raw, lang);
    return raw.includes('confirm_yes') || ctx.awaitingConfirm ? { ...unclearIr(), action: 'agree_no', uncertain: true } : unclearIr();
  }
  const fallbackIr = () => (ctx.awaitingConfirm || opts.midJob || opts.allowDirectJson === false ? unclearIr() : turnIntentToIntentIR(defaultIntent('task'), raw, lang));
  if (typeof opts.classifyIntent === 'function') {
    const out = opts.classifyIntent(raw, ctx, sig);
    return out && typeof out.then === 'function' ? out.then((r) => { const p = parseTurnIntent(r); return p ? turnIntentToIntentIR(p, raw, lang) : fallbackIr(); }, fallbackIr) : (parseTurnIntent(out) ? turnIntentToIntentIR(out, raw, lang) : fallbackIr());
  }
  if (typeof opts.ask === 'function') {
    const req = buildTurnIntentRequest(raw, { ...opts, awaitingConfirm: ctx.awaitingConfirm, priorJob: ctx.priorJob });
    return Promise.resolve().then(() => opts.ask(req, sig)).then((ans) => { const p = parseTurnIntent(ans); return p ? turnIntentToIntentIR(p, raw, lang) : fallbackIr(); }, fallbackIr);
  }
  return fallbackIr();
}

export function shouldEscalatePlan(obs = {}, plan = null, opts = {}) {
  const [controls, limit] = [obs.controls ?? [], opts.stuckThreshold ?? DEFAULT_STUCK_THRESHOLD];
  if (obs.pageCaps?.hasSlider === true || controls.some((c) => !c.out && (c.kind === 'slider' || c.type === 'range'))) {
    return { escalate: true, reason: 'range_slider' };
  }
  if ((obs.stepState?.lastOutcomeCode ?? obs.past?.at(-1)?.outcome?.code ?? '') === 'SELECT_NEEDS_VALUE') {
    return { escalate: true, reason: 'select_needs_value' };
  }
  let noops = obs.stepState?.consecutiveNoops;
  if (typeof noops !== 'number') {
    noops = 0;
    for (let i = (obs.past ?? []).length - 1; i >= 0; i -= 1) {
      const s = obs.past[i];
      const st = s?.outcome?.status;
      const code = s?.outcome?.code;
      if (s?.held || s?.outcome?.changed === false || st === 'noop' || st === 'refused' || FALSIFIED_OUTCOME_CODES.has(code)) {
        noops += 1;
      } else {
        break;
      }
    }
  }
  if (noops >= limit) return { escalate: true, reason: 'stuck_steps' };
  if (!plan) return { escalate: false, reason: 'none' };
  const tid = plan.targetId ?? plan.on;
  const t = tid != null ? controls.find((c) => c.n === tid || c.id === tid || c.tag === tid) : null;
  const isCommit = t && (t.asks === true || t.formMethod === 'post' || t.risk === 'irreversible_commit' || t.risk === 'destructive_delete');
  return plan.needsGrounding || plan.op === 'wait' || isCommit
    ? { escalate: true, reason: 'ambiguous_or_commit' }
    : { escalate: false, reason: 'none' };
}

export const createEscalationNode = ({ primary, council, ...opts }) => async (obs, ctx = {}) => {
  if (shouldEscalatePlan(obs, null, opts).escalate) return council(obs, ctx);
  const first = await primary(obs, ctx);
  return shouldEscalatePlan(obs, first, opts).escalate ? council({ ...obs, proposals: [first] }, ctx) : first;
};

export function buildEscalationTopology(opts = {}) {
  const [primary, secondary] = [opts.primaryPlanner || DEFAULT_PRIMARY_PLANNER, opts.secondaryPlanner || DEFAULT_SECONDARY_PLANNER];
  const when = opts.when ?? {
    any: [
      { stepState: { consecutiveNoopsMin: opts.stuckThreshold ?? DEFAULT_STUCK_THRESHOLD } },
      { stepState: { lastOutcomeCode: 'SELECT_NEEDS_VALUE' } },
    ],
  };
  return {
    maxCalls: opts.maxCalls ?? DEFAULT_MAX_CALLS,
    roles: {
      ...(opts.fastAsr && {
        listener: {
          kind: 'parallel',
          reducer: 'listeners',
          minQuorum: 1,
          nodes: [opts.fastAsr, opts.primaryListener || secondary],
        },
      }),
      planner: primary,
    },
    customRoles: [
      {
        name: 'escalated_council',
        parent: 'planner',
        priority: ESCALATION_PRIORITY,
        when,
        node: {
          kind: 'iterate',
          mode: opts.escalationMode || 'debate',
          maxRounds: opts.maxRounds ?? DEFAULT_MAX_ROUNDS,
          planners: [primary, secondary],
        },
      },
    ],
  };
}

const isConfirmCtx = (ctx) => Boolean(
  ctx?.awaitingConfirm || ctx?.turnPhase === 'confirm' || ctx?.parts?.turnPhase === 'confirm' ||
  String(ctx?.parts?.form ?? '').includes('not_yes'),
);

export const fastAsr = {
  id: 'fast_asr',
  label: 'Fast ASR Transcription & TurnIntent Classifier (/v1/audio/transcriptions + json_schema)',
  capabilities: {
    nativeTools: false, structuredJson: false, continueFinalMessage: false, logprobs: false,
    duplexTools: false, visionPointing: false, pixelGrounder: false, silentWorker: false, audioTranscription: true,
  },
  encode: (role, ir = {}, ctx = {}) => {
    const model = ctx.model || DEFAULT_ASR_MODEL;
    const chunks = ir?.sound?.length ? ir.sound : (role === 'listener' ? ctx?.observation?.sound ?? [] : []);
    if (chunks.length) {
      return {
        model,
        transcribeWav: encodePcm16Wav(chunks, ctx.sampleRate || SAMPLE_RATE),
        ...(ir.language && { language: ir.language }),
        responseFormat: 'json',
      };
    }
    return buildTurnIntentRequest(String(ir.transcript || ir.jobText || ''), {
      model,
      awaitingConfirm: isConfirmCtx(ctx),
      priorJob: ir?.asSaid || '',
    });
  },
  decode: (_r, raw, ir = {}, ctx = {}) => classifyFastUtterance(
    typeof raw === 'string' ? raw : String(raw?.text ?? ''),
    {
      language: ir?.language,
      midJob: Boolean(ctx?.midJob || (ctx?.turnPhase && ctx.turnPhase !== 'initial')),
      awaitingConfirm: isConfirmCtx(ctx),
      priorJob: ir?.jobText ?? '',
      classifyIntent: ctx?.classifyIntent,
      ask: ctx?.askClassifier,
      model: ctx?.classifierModel || ctx?.defaultModel,
      signal: ctx?.signal,
      allowDirectJson: false,
    },
  ),
};
