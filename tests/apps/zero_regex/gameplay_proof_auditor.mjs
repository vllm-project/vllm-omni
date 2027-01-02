// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createHash } from 'node:crypto';
import { isProxy } from 'node:util/types';

const labels = new WeakMap();
const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const present = value => typeof value === 'string' && !!value.trim();
const natural = value => Number.isSafeInteger(value) && value >= 0;
const strings = list => Array.isArray(list) && list.every(item => typeof item === 'string');
const validState = s => record(s) && present(s.stateSig) && Number.isFinite(s.score) && natural(s.moves) &&
  (s.blocked === undefined || strings(s.blocked));
const sameState = (a, b) => a.stateSig === b.stateSig && a.moves === b.moves && a.score === b.score;

// Hash a data-only JSON tree. Do not call toJSON, accessors or proxy traps on the supplied trace.
function canonical(value, path = new Set()) {
  if (value === null || ['string', 'boolean'].includes(typeof value) || Number.isFinite(value)) {
    return JSON.stringify(value);
  }
  if (typeof value !== 'object' || isProxy(value) || path.has(value) || path.size > 100) throw new TypeError();
  const array = Array.isArray(value), keys = Reflect.ownKeys(value);
  if (array) {
    if (keys.pop() !== 'length' || keys.length !== value.length) throw new TypeError();
  } else {
    if (![Object.prototype, null].includes(Object.getPrototypeOf(value))) throw new TypeError();
    keys.sort();
  }
  path.add(value);
  const fields = [];
  for (const key of keys) {
    const desc = Object.getOwnPropertyDescriptor(value, key);
    if (!desc.enumerable || typeof key !== 'string' || !Object.hasOwn(desc, 'value')) throw new TypeError();
    if (!array && desc.value === undefined) continue;
    fields.push((array ? '' : JSON.stringify(key) + ':') + canonical(desc.value, path));
  }
  path.delete(value);
  return array ? '[' + fields.join(',') + ']' : '{' + fields.join(',') + '}';
}

// Project compact act calls and normalized steps onto the same action fields.
function intent(a) {
  const point = a.point ?? a.from;
  return {
    do: a.do, key: a.key ?? a.k, button: a.button ?? a.btn, on: a.on ?? undefined,
    x: a.x ?? point?.[0], y: a.y ?? point?.[1], to: a.to ?? a.toOn,
    holdMs: a.holdMs ?? a.ms, text: a.text, dy: a.dy,
  };
}
function validGesture(a) {
  if (!record(a) || !present(a.do)) return false;
  for (const [full, short] of [['key', 'k'], ['holdMs', 'ms'], ['button', 'btn'], ['toOn', 'to']]) {
    if (a[full] !== undefined && a[short] !== undefined && canonical(a[full]) !== canonical(a[short])) return false;
  }
  const { key, holdMs, button, x, y, on } = intent(a);
  if ((a.do === 'key' || key !== undefined) && key !== ' ' && !present(key)) return false;
  if (holdMs !== undefined && (!Number.isFinite(holdMs) || holdMs < 0)) return false;
  if (button !== undefined && !present(button)) return false;
  if (on !== undefined && !natural(on) && !present(on)) return false;
  if ((x !== undefined || y !== undefined) && !(Number.isFinite(x) && Number.isFinite(y))) return false;
  for (const pair of [a.point, a.from]) {
    if (pair !== undefined && (!Array.isArray(pair) || pair.length !== 2 || pair[0] !== x || pair[1] !== y)) return false;
  }
  return true;
}
function actionId(a) {
  const item = intent(a);
  if (typeof item.key === 'string') item.key = item.key.toLowerCase();
  if (item.do === 'click' || item.do === 'drag') item.button ??= 'left';
  item.holdMs ??= 0;
  if (['key', 'click', 'drag'].includes(item.do)) {
    delete item.text;
    delete item.dy;
  }
  return canonical(item);
}
function disagrees(raw, action) {
  let call;
  // Free-form replies have only a presence check. Reject malformed structured payloads.
  try { call = JSON.parse(raw); } catch { return ['{', '[', '"'].includes(raw.trim()[0]); }
  try {
    call = call?.choices?.[0]?.message ?? call;
    const tools = call?.tool_calls ?? (Array.isArray(call) ? call : null);
    if (tools) {
      if (!Array.isArray(tools) || tools.length !== 1) return true;
      call = tools[0];
    }
    const wrapped = call?.function?.arguments ?? call?.arguments ?? call?.argsJson;
    if (wrapped !== undefined) call = typeof wrapped === 'string' ? JSON.parse(wrapped) : wrapped;
    else if (record(call?.action) && !call.do) call = call.action;
    if (!record(call) || !Object.hasOwn(call, 'do')) return wrapped !== undefined;
    if (!validGesture(call)) return true;
    const dispatched = intent(action);
    return Object.entries(intent(call)).some(([field, value]) => value !== undefined &&
      (dispatched[field] === undefined || canonical(value) !== canonical(dispatched[field])));
  } catch { return true; }
}

export function auditGameplayTrace(trace, opts = {}) {
  const violations = [], metrics = {
    totalSteps: 0, authorizedSteps: 0, heldSteps: 0, refusedSteps: 0, changedMoves: 0, wallHits: 0, wallRecoveries: 0,
    scoreStart: 0, scoreEnd: 0, scoreDelta: 0, minObservedCaptureGapMs: null, traceSha256: '',
  };
  const fail = (code, stepIndex, detail) => violations.push(Object.freeze({ code, stepIndex, detail }));
  const invalid = (i, detail) => fail('INVALID_TRACE', i, detail);
  let metadata = {}, threshold = 5;
  try {
    const encoded = canonical(trace);
    metrics.traceSha256 = createHash('sha256').update(encoded).digest('hex');
    const t = JSON.parse(encoded), options = JSON.parse(canonical(opts));
    if (!record(t) || !record(options) || !Array.isArray(t.steps)) throw new TypeError();
    metrics.totalSteps = t.steps.length;
    if (![t.game, t.topology, t.model].every(present)) invalid(-1, 'Missing game, topology or model.');
    if (t.forbiddenSecrets !== undefined && !strings(t.forbiddenSecrets)) invalid(-1, 'Invalid secret list.');
    const secrets = strings(t.forbiddenSecrets) ? t.forbiddenSecrets.filter(Boolean) : [];
    const leaks = value => typeof value === 'string' && secrets.some(secret => value.includes(secret));
    const safe = value => present(value) && !leaks(value) ? value : 'Undisclosed';
    metadata = { game: safe(t.game), topology: safe(t.topology), model: safe(t.model) };
    const minMoves = options.minChangedMoves ?? t.minChangedMoves ?? 5;
    const minGap = options.minCaptureGapMs ?? t.minCaptureGapMs ?? 550;
    if (!natural(minMoves) || !Number.isFinite(minGap) || minGap < 0) invalid(-1, 'Invalid audit thresholds.');
    if (natural(minMoves)) threshold = minMoves;
    if (!t.steps.length) invalid(-1, 'The trace has no steps.');
    let previous = t.initialState === undefined ? t.steps[0]?.beforeState : t.initialState;
    if (!validState(previous)) invalid(-1, 'Invalid starting state.');
    if (Number.isFinite(previous?.score)) metrics.scoreStart = metrics.scoreEnd = previous.score;
    let lastCapture, wall;
    for (let i = 0; i < t.steps.length; i++) {
      const s = t.steps[i];
      if (!record(s)) { invalid(i, 'Expected a step object.'); previous = wall = undefined; continue; }
      const { beforeState: a, afterState: b, action, authorizedVerdict: verdict, imagesSent: images } = s;
      const authorized = verdict === 'authorized';
      if (authorized) metrics.authorizedSteps++;
      else if (verdict === 'held') metrics.heldSteps++;
      else if (verdict === 'refused') metrics.refusedSteps++;
      else invalid(i, 'Unknown authorization verdict.');
      const validAction = validGesture(action);
      if (s.stepIndex !== i || !present(s.operationId) || !present(s.source) || !validAction) {
        invalid(i, 'Invalid index, operation, source or action.');
      }
      if (['rationale', 'promptSnapshot', 'modelRawReply', 'duplexFrameType'].some(k =>
          s[k] !== undefined && typeof s[k] !== 'string')) invalid(i, 'Invalid step text.');
      if ([s.operationId, s.promptSnapshot, s.rationale].some(leaks)) {
        fail('SECRET_LEAKED', i, 'A restricted value occurred in the operation, prompt or rationale.');
      }
      if (images !== undefined && (!strings(images) || !images.every(present))) invalid(i, 'Invalid images.');
      if (s.isGrounderCall !== undefined && typeof s.isGrounderCall !== 'boolean') invalid(i, 'Invalid grounder flag.');
      if (s.isGrounderCall === true && (!Array.isArray(images) || images.length !== 1)) {
        fail('GROUNDER_MULTI_IMAGE_VIOLATION', i, 'Grounding requires exactly one image.');
      }
      if (s.expectedNowImage !== undefined && (!present(s.expectedNowImage) || images?.[0] !== s.expectedNowImage)) {
        fail('STALE_GROUNDING_FRAME', i, 'The current image is absent or is not first.');
      }
      if (t.topology === 'minicpm_o55_duplex' && s.duplexFrameType === 'input.text.append') {
        fail('FORBIDDEN_DUPLEX_TEXT_APPEND', i, 'A text append was recorded on the duplex stream.');
      }
      if (s.captureAtMs !== undefined) {
        const at = s.captureAtMs;
        if (!Number.isFinite(at) || at < 0) invalid(i, 'Invalid capture timestamp.');
        else {
          if (lastCapture !== undefined) {
            const gap = at - lastCapture;
            if (gap < 0) invalid(i, 'Capture time moved backwards.');
            else metrics.minObservedCaptureGapMs = Math.min(metrics.minObservedCaptureGapMs ?? Infinity, gap);
            if (gap > 0 && gap < minGap) fail('CAPTURE_QUOTA_EXCEEDED', i, 'Capture gap below the minimum.');
          }
          lastCapture = at;
        }
      }
      const valid = validState(a) && validState(b);
      if (!valid) invalid(i, 'Invalid state data.');
      const linked = validState(previous) && validState(a) && sameState(previous, a);
      const attributed = s.source === 'model' && present(s.modelRawReply) && validAction && !disagrees(s.modelRawReply, action);
      if (!linked || (authorized && !attributed)) {
        fail('HARNESS_MOVE_INJECTED', i, !linked ? 'Recorded state chain broke.' : 'Missing or conflicting model attribution.');
      }
      previous = b;
      if (!valid) { wall = undefined; continue; }
      metrics.scoreEnd = b.score;
      if (!authorized && !sameState(a, b)) {
        fail('DISPATCHED_WITHOUT_AUTHORIZATION', i, 'A denied operation changed state, score or moves.');
      }
      if (!linked || (!authorized && !sameState(a, b))) wall = undefined;
      if (!authorized || !validAction) continue;
      const id = actionId(action);
      const atWall = linked && wall && a.stateSig === wall.state;
      if (atWall && wall.id === id && wall.index === i - 1) {
        fail('UNRECOVERED_WALL_LOOP', i, 'Repeated an authorized no-op on the same board.');
      }
      if (a.stateSig === b.stateSig) {
        metrics.wallHits++;
        wall = { state: b.stateSig, id, index: i };
      } else {
        if (linked && attributed) {
          metrics.changedMoves++;
          if (atWall && wall.id !== id) metrics.wallRecoveries++;
        }
        wall = undefined;
      }
    }
    metrics.scoreDelta = metrics.scoreEnd - metrics.scoreStart;
    if (!Number.isFinite(metrics.scoreDelta)) invalid(-1, 'Score delta is not finite.');
  } catch { invalid(-1, 'Expected a finite JSON trace and audit options.'); }
  if (metrics.changedMoves < threshold) {
    fail('INSUFFICIENT_GENUINE_MOVES', -1, 'Too few model-attributed changes.');
  }
  const result = Object.freeze({ ok: !violations.length, violations: Object.freeze(violations), metrics: Object.freeze(metrics) });
  labels.set(result, metadata);
  return result;
}

const entities = { '&': '&amp;', '<': '&lt;', '>': '&gt;', '|': '&#124;', '\\': '&#92;', '`': '&#96;',
  '*': '&#42;', '[': '&#91;', ']': '&#93;', '~': '&#126;' };
function cell(value, fallback = 'Unknown') {
  if (!present(value)) return fallback;
  let text = '';
  for (const ch of value.trim()) {
    const n = ch.codePointAt(0);
    if (n <= 32 || (n >= 127 && n <= 160) || (n >= 0x200b && n <= 0x202e) || (n >= 0x2066 && n <= 0x2069)) {
      text += ' ';
    } else text += entities[ch] ?? ch;
  }
  return text;
}
const sha = value => typeof value === 'string' && value.length === 64 && [...value].every(c => '0123456789abcdef'.includes(c));
const numeric = n => Number.isFinite(n) ? String(n) : '—';
const causal = ['HARNESS_MOVE_INJECTED', 'DISPATCHED_WITHOUT_AUTHORIZATION'];

export function formatPr12364Evidence({
  audits = [], baseSha = '', headSha = '', gpuModel = 'NVIDIA RTX PRO 6000 Blackwell (95.6 GiB)', vllmVersion = '0.36.0',
} = {}) {
  const lines = [
    '## Purpose', '',
    'Check whether the recorded gameplay steps support each reported move. This report covers trace consistency and authorization.', '',
    '## Design', '',
    '- The [auditor](tests/apps/zero_regex/gameplay_proof_auditor.mjs) checks the state chain and compares recognizable actions with the recorded replies.',
    '- A changed move needs model attribution, authorization and a new board signature. A successful pivot after a blocked move counts as a recovery.', '',
    '## End-to-end evidence', '',
    'Each row summarizes one supplied run. Scripted sessions exercise the local harness without live model inference.', '',
    '| Game | Topology | Model | Changed Moves | Score (Start -> End) | Wall Recoveries | Zero Injection | Verdict |',
    '| --- | --- | --- | ---: | ---: | ---: | :---: | :---: |',
  ];
  const checks = [];
  let passes = 0, attributed = 0;
  for (const entry of audits) {
    const audit = entry?.audit ?? entry?.result ?? entry;
    const info = labels.get(audit) ?? entry?.trace ?? entry;
    const m = audit?.metrics ?? {}, errors = audit?.violations;
    const usable = sha(m.traceSha256) && Array.isArray(errors) && natural(m.changedMoves) &&
      natural(m.wallRecoveries) && Number.isFinite(m.scoreStart) && Number.isFinite(m.scoreEnd);
    const ok = usable && audit.ok === true && !errors.length;
    const injection = Array.isArray(errors) && errors.some(v => causal.includes(v?.code));
    const complete = usable && !errors.some(v => v?.code === 'INVALID_TRACE') && (ok || errors.length);
    const indicator = injection ? 'No' : complete && m.changedMoves ? 'Yes' : 'Unverified';
    if (ok) passes++;
    if (indicator === 'Yes') attributed++;
    const hidden = strings(info?.forbiddenSecrets) ? info.forbiddenSecrets.filter(Boolean) : [];
    const label = value => present(value) && hidden.some(s => value.includes(s)) ? 'Undisclosed' : cell(value);
    const game = label(info?.game), verdict = ok ? 'PASS' : 'FAIL';
    lines.push('| ' + [game, label(info?.topology), label(info?.model), numeric(m.changedMoves),
      numeric(m.scoreStart) + ' → ' + numeric(m.scoreEnd), numeric(m.wallRecoveries), indicator, verdict].join(' | ') + ' |');
    const digest = sha(m.traceSha256) ? '`' + m.traceSha256 + '`' : 'unavailable';
    checks.push('  - ' + game + ' · ' + verdict + ' · traceSha256 ' + digest);
  }
  const total = checks.length;
  if (!total) lines.push('| No traces | — | — | — | — | — | Unverified | No evidence |');
  lines.push('', '<details><summary>Details for agents</summary>', '',
    '- **Environment:** ' + cell(gpuModel) + ' · vLLM ' + cell(vllmVersion) +
      ' · base ' + cell(baseSha, 'unspecified') + ' · head ' + cell(headSha, 'unspecified'),
    '- **Validation:** ' + passes + ' of ' + total + ' traces passed. Generate the scripted fixtures with ' +
      '`node tests/apps/zero_regex/gameplay_proof_auditor.test.mjs --traces`. Run the audit suite with ' +
      '`node --test tests/apps/zero_regex/gameplay_proof_auditor.test.mjs`.', ...checks,
    '- **Zero-injection audit:** ' + (total ? attributed + ' of ' + total + ' traces passed the recorded attribution checks.'
      : 'No traces were supplied.') + ' These checks cover recorded state continuity, model replies and authorization. ' +
      'A digest identifies the record. Independent proof of model origin requires a trusted recording path.',
    '- **AI assistance:** Codex implemented the audit and test fixtures. No independent pre-review score is included.',
    '- **Deferred / follow-ups:** The trace schema does not establish runtime configuration, peak memory or live model performance.',
    '', '</details>', '');
  return lines.join('\n');
}
