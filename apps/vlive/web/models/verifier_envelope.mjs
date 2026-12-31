// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const decisions = ['approve', 'revise', 'reject'];
const record = v => v !== null && typeof v === 'object' && !Array.isArray(v);
const conflict = 'contradictory_verifier_fields';

function envelope(verdict, issues = [], suggestedPlan = null, confidence = 0) {
  return Object.freeze({
    irKind: 'verify', verdict, issues: Object.freeze(issues), suggestedPlan,
    confidence: Number.isFinite(confidence) ? Math.max(0, Math.min(1, confidence)) : 0,
  });
}
const reject = issue => envelope('reject', [issue]);

// JSON.parse keeps only the last duplicate. Check decoded keys in each object
// of the already validated document, skipping quoted strings and escaped bytes.
function parseDocument(text) {
  const value = JSON.parse(text), stack = [];
  for (let i = 0; i < text.length; i++) {
    if (text[i] === '{') stack.push(new Set());
    if (text[i] === '}') stack.pop();
    if (text[i] !== '"') continue;
    const start = i;
    while (text[++i] !== '"') if (text[i] === '\\') i++;
    let end = i + 1;
    while (text[end] && !text[end].trim()) end++;
    if (text[end] !== ':') continue;
    const k = JSON.parse(text.slice(start, i + 1)), seen = stack.at(-1);
    if (seen.has(k)) throw conflict;
    seen.add(k);
  }
  return value;
}

function consistent(root) {
  const pending = [root];
  let seen;
  while (pending.length) {
    let obj = pending.pop();
    if (typeof obj === 'string') obj = parseDocument(obj);
    if (Array.isArray(obj)) {
      for (const child of obj) pending.push(child);
      continue;
    }
    if (!record(obj)) return false;
    for (const field of ['verdict', 'approved', 'decision']) {
      if (!Object.hasOwn(obj, field)) continue;
      const v = obj[field];
      if (field === 'approved' && typeof v !== 'boolean') return false;
      const decision = field === 'approved' ? (v ? 'approve' : 'reject') : v;
      if (seen !== undefined && decision !== seen) return false;
      seen = decision;
    }
    for (const key of ['arguments', 'result']) if (obj[key] != null) pending.push(obj[key]);
  }
  return true;
}

function fromJSON(text, parseSuggested) {
  try {
    const obj = parseDocument(text);
    if (!consistent(obj)) return reject(conflict);
    if (!Object.hasOwn(obj, 'verdict') || !decisions.includes(obj.verdict)) return reject('invalid_verifier_verdict');
    const issues = Array.isArray(obj.issues) ? obj.issues.filter(s => typeof s === 'string') : [];
    let plan = null;
    const suggestion = obj.suggestedPlan ?? obj.suggested;
    if (obj.verdict === 'revise' && suggestion != null) {
      try {
        const value = parseSuggested ? parseSuggested(suggestion) : suggestion;
        if (record(value) && typeof value.then !== 'function') plan = value;
      } catch { issues.push('malformed_suggested_plan'); }
    }
    return envelope(obj.verdict, issues, plan, obj.confidence);
  } catch (error) {
    return reject(error === conflict ? conflict : 'malformed_verifier_json');
  }
}

export function decodeVerifierEnvelope(raw, { adapterFormat = 'auto', parseSuggested = null } = {}) {
  if (typeof raw !== 'string' || !['auto', 'json_only', 'line_or_json', 'molmo_point'].includes(adapterFormat)) {
    return reject('invalid_verifier_envelope');
  }
  let text = raw.trim();
  const fence = '```';
  if (text.startsWith(fence) && text.endsWith(fence)) {
    text = text.slice(3, -3).trim();
    if (text.slice(0, 4).toLowerCase() === 'json' && !text[4]?.trim()) text = text.slice(4).trim();
  }
  if (text.startsWith('{') && text.endsWith('}')) return fromJSON(text, parseSuggested);
  if (adapterFormat === 'json_only') return reject('expected_verifier_json');

  // A whole-token grammar rules out prose, negation, questions and mixed decisions.
  let token = text.toLowerCase();
  if (token.startsWith('verdict')) {
    const rest = token.slice(7).trimStart();
    if (rest[0] === ':' || rest[0] === '=') token = rest.slice(1).trimStart();
  }
  if (token === 'approved') token = 'approve';
  return decisions.includes(token) ? envelope(token) : reject('invalid_verifier_verdict');
}

export function unwrapSpokenEnvelope(raw, { spoken = false } = {}) {
  const literal = String(raw ?? '');
  if (spoken !== true) return literal;
  const text = literal.trim();
  for (const prefix of ['What the person says in the recording:', 'What the person asks for in the recording:']) {
    if (!text.startsWith(prefix)) continue;
    const body = text.slice(prefix.length).trim();
    const close = body[0] === '“' ? '”' : body[0] === '"' ? '"' : null;
    if (close && body.length >= 2 && body.indexOf(close, 1) === body.length - 1) return body.slice(1, -1);
    return body;
  }
  return literal;
}

function token(value) {
  if (typeof value !== 'string') throw new TypeError('invalid_token');
  return value.trim().toLowerCase();
}
const aliases = new Map([['ctrl', 'control'], ['cmd', 'meta'], ['command', 'meta'], ['option', 'alt'], ['esc', 'escape'], ['return', 'enter']]);
function keyName(raw) { const name = raw === ' ' ? 'space' : token(raw); return aliases.get(name) ?? name; }

function chord(step) {
  const raw = step.key ?? step.k ?? step.keyChord ?? '';
  const keys = Array.isArray(raw) ? [...raw] : raw === '+' ? ['+'] : raw.split('+');
  const key = keyName(keys.pop()), mods = step.modifiers ?? step.mods ?? [];
  const names = ['alt', 'control', 'meta', 'shift'];
  if (typeof mods === 'number') {
    if (!Number.isInteger(mods) || mods < 0 || mods > 15) throw new TypeError('invalid_modifiers');
    names.forEach((name, i) => { if (mods & (1 << i)) keys.push(name); });
  } else if (record(mods)) {
    for (const k of Object.keys(mods)) if (mods[k] === true) keys.push(k);
  } else {
    for (const k of Array.isArray(mods) ? mods : mods.split('+')) keys.push(k);
  }
  for (const k of ['alt', 'ctrl', 'meta', 'shift']) {
    if (step[k] === true || step[k + 'Key'] === true) keys.push(k);
  }
  return [key, [...new Set(keys.map(keyName).filter(Boolean))].sort()];
}

function coord(p) {
  if (!record(p)) return p;
  if (p.x != null && p.y != null) return [p.x, p.y];
  return p.point ?? p.coord ?? p;
}

// Compact planner fields and expanded driver fields may coexist. A conflict
// would make the result depend on which consumer reads the proposal first.
function checkAliases(step) {
  for (const [a, b] of [['op', 'do'], ['button', 'btn'], ['key', 'k'], ['holdMs', 'ms'], ['coordinateSpace', 'space']]) {
    if (step[a] != null && step[b] != null && step[a] !== step[b]) throw new TypeError('conflicting_fields');
  }
  if (step.x != null || step.y != null) {
    if (![step.x, step.y].every(Number.isFinite)) throw new TypeError('invalid_point');
    if (step.point != null && serialize(coord(step.point)) !== serialize([step.x, step.y])) {
      throw new TypeError('conflicting_point');
    }
  }
}

function tuple(step, resolveEndpoint, substep) {
  if (!record(step)) throw new TypeError('invalid_action');
  checkAliases(step);
  const op = token(step.op ?? step.do ?? step.action ?? step.kind);
  if (!op) throw new TypeError('missing_operation');
  const target = step.targetId ?? step.localControlId ?? step.target?.id ?? step.on ??
    step.elementId ?? step.target ?? step.id;
  const point = step.resolvedPoint ?? step.point ?? step.coord ??
    (step.x != null ? [step.x, step.y] : step.target?.point ?? step.target?.coord);
  function resolve(value, role) {
    if (value == null) return null;
    return coord(resolveEndpoint?.(value, step, role) ?? value);
  }
  const location = point == null && target != null && resolveEndpoint
    ? coord(resolveEndpoint(target, step, 'point') ?? null) : resolve(point, 'point');
  const text = substep || op === 'type' || op === 'dictate' ? step.text ?? '' : null;
  if (text !== null && typeof text !== 'string') throw new TypeError('invalid_text');
  const id = typeof target === 'number' && Number.isFinite(target) ? String(target) : target;
  return [
    op, id, location, chord(step),
    token(step.button ?? step.btn ?? 'left'), step.holdMs ?? step.ms ?? 0, step.afterMs ?? 0, text,
    resolve(step.from ?? step.fromOn, 'from'), resolve(step.to ?? step.toOn, 'to'),
    step.value, step.scale, step.direction, Math.sign(step.dy ?? 0), step.surfaceId, step.url,
    step.coordinateSpace ?? step.space, step.clickCount ?? 1,
    step.on != null && String(step.on) !== id ? step.on : null,
  ];
}

// Delimiter-safe tuples with stable object field order. JSON would otherwise
// silently collapse non-finite numbers to null.
function serialize(value) {
  return JSON.stringify(value, (key, v) => {
    if (typeof v === 'number' && !Number.isFinite(v)) throw new TypeError('invalid_number');
    if (typeof v === 'function' || typeof v === 'symbol' || typeof v?.then === 'function') throw new TypeError('invalid_value');
    if (record(v)) return Object.fromEntries(Object.keys(v).sort().map(k => [k, v[k]]));
    return v;
  });
}

export function canonicalBurstSignature(burst = [], { resolveEndpoint = null } = {}) {
  if (!Array.isArray(burst)) throw new TypeError('invalid_burst');
  return serialize(Array.from(burst, step => tuple(step, resolveEndpoint, true)));
}

export function actionsAreConsensusEqual(planA, planB, { resolveEndpoint = null } = {}) {
  function signature(plan) {
    return serialize([tuple(plan, resolveEndpoint, false), canonicalBurstSignature(plan.burst ?? [], { resolveEndpoint })]);
  }
  try {
    return signature(planA) === signature(planB);
  } catch {
    return false;
  }
}
