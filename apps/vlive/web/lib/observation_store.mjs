// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { digitValueOf, normalizeTokens } from './text.mjs';

const SENSITIVE_AUTOCOMPLETE = new Set(['current-password', 'new-password', 'one-time-code']);
const MASK_BULLETS = new Set(['•', '●', '⚫', '∗', '✱']);
const NON_SENSITIVE_TYPES = new Set(['checkbox', 'radio', 'button', 'submit', 'reset', 'image', 'range', 'color']);
const ALWAYS_NON_SENSITIVE_KINDS = {
  checkbox: 1, radio: 1, 'radio button': 1, switch: 1, button: 1, link: 1, slider: 1,
  page: 1, picture: 1, 'scroll area': 1, drawing: 1, corners: 1,
};
const NON_TEXT_FORM_KINDS = { checkbox: 1, radio: 1, 'radio button': 1, switch: 1, dropdown: 1, list: 1 };
const NOTICE_KINDS = { ack: 1, error: 1, info: 1, background: 1, delivery: 1 };
const HIGH_RISK_CONTROLS = new Set(['irreversible_commit', 'destructive_delete', 'security_bypass']);
const CURRENCY_SYMBOLS = new Set([...'$€£¥₹₽₩₪₫₴₦₱₲₵₸₺₼₾₿＄￥']);
const QUESTION_MARKS = new Set(['?', '？', '؟', '¿', ';', '՞']);
const [SANITIZED_CONTROLS, SCREEN_PERM_STATE] = [new WeakSet(), new WeakMap()];

export const COMMIT_VERBS = new Set();
export const COMMIT_CJK = Object.freeze([]);

export function syncPermissionEpoch(screen) {
  if (!screen || (typeof screen !== 'object' && typeof screen !== 'function')) return 0;
  const denied = screen.coverage === 'access_denied' || screen.source?.accessDenied === true;
  let st = SCREEN_PERM_STATE.get(screen);
  if (!st) SCREEN_PERM_STATE.set(screen, (st = { epoch: Number(screen.permissionEpoch) || (denied ? 1 : 0), denied }));
  else if (denied && !st.denied) st.epoch += 1;
  st.denied = denied;
  try { if (Object.isExtensible(screen)) screen.permissionEpoch = st.epoch; } catch {}
  return st.epoch;
}

export function deepFreeze(val, seen = new WeakSet()) {
  if (!val || (typeof val !== 'object' && typeof val !== 'function') || seen.has(val)) return val;
  seen.add(val);
  if (Array.isArray(val)) for (let i = 0; i < val.length; i += 1) deepFreeze(val[i], seen);
  else {
    const proto = Object.getPrototypeOf(val);
    if (proto === Object.prototype || proto === null) {
      for (const key of Reflect.ownKeys(val)) { const d = Object.getOwnPropertyDescriptor(val, key); if (d && 'value' in d) deepFreeze(d.value, seen); }
    }
  }
  return Object.freeze(val);
}

export function deepClonePlain(val, seen = new WeakMap()) {
  if (!val || typeof val !== 'object') return val;
  if (seen.has(val)) return seen.get(val);
  if (Array.isArray(val)) {
    const copy = [];
    seen.set(val, copy);
    for (let i = 0; i < val.length; i += 1) copy.push(deepClonePlain(val[i], seen));
    return copy;
  }
  const proto = Object.getPrototypeOf(val);
  if (proto !== Object.prototype && proto !== null) return val;
  const copy = proto === null ? Object.create(null) : {};
  seen.set(val, copy);
  for (const key of Reflect.ownKeys(val)) {
    const desc = Object.getOwnPropertyDescriptor(val, key);
    if (desc) Object.defineProperty(copy, key, 'value' in desc ? { ...desc, value: deepClonePlain(desc.value, seen) } : desc);
  }
  return copy;
}

export const deepCloneFreeze = (val) => deepFreeze(deepClonePlain(val));

const isAsciiDigit = (c) => c >= '0' && c <= '9';
const isAsciiAlnum = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || isAsciiDigit(c);
const isEmailLocalChar = (c) => isAsciiAlnum(c) || c === '.' || c === '_' || c === '%' || c === '+' || c === '-';

export function isPanOrMaskedSecret(raw) {
  const s = String(raw ?? '').trim();
  if (!s) return false;
  let bullets = 0;
  for (const ch of s) if (MASK_BULLETS.has(ch) && ++bullets >= 4) return true;
  for (let i = 0; i < s.length; i += 1) {
    if (s[i] !== '*') continue;
    let stars = 0;
    while (i < s.length && s[i] === '*') { stars += 1; i += 1; }
    if (stars >= 4) {
      let [j, d] = [i, 0];
      while (j < s.length && (s[j] === ' ' || s[j] === '-')) j += 1;
      while (j < s.length && isAsciiDigit(s[j])) { d += 1; j += 1; }
      if (d >= 2 && d <= 4 && !isAsciiAlnum(s[j] ?? '')) return true;
    }
  }
  for (let i = 0; i < s.length; i += 1) {
    const prev = s[i - 1] ?? '';
    if (!isAsciiDigit(s[i]) || isAsciiAlnum(prev) || (prev === '-' && isAsciiAlnum(s[i - 2] ?? ''))) continue;
    let [digits, j] = [s[i], i + 1];
    while (j < s.length) {
      if (isAsciiDigit(s[j])) { digits += s[j]; j += 1; }
      else if ((s[j] === ' ' || s[j] === '-') && isAsciiDigit(s[j + 1] ?? '')) { digits += s[j + 1]; j += 2; }
      else break;
    }
    i = j - 1;
    const next = s[j] ?? '';
    if (isAsciiAlnum(next) || (next === '-' && isAsciiAlnum(s[j + 1] ?? ''))) continue;
    if (digits.length < 13 || digits.length > 19 || [...digits].every((d) => d === digits[0])) continue;
    let [sum, alt] = [0, false];
    for (let k = digits.length - 1; k >= 0; k -= 1) {
      let n = digits.charCodeAt(k) - 48;
      if (alt && (n *= 2) > 9) n -= 9;
      [sum, alt] = [sum + n, !alt];
    }
    if (sum % 10 === 0) return true;
  }
  return false;
}

export function isSensitiveControl(ctrl) {
  if (!ctrl || typeof ctrl !== 'object') return false;
  if (ctrl.redacted === true) return true;
  const cType = String(ctrl.inputType ?? ctrl.controlType ?? ctrl.type ?? '').trim().toLowerCase();
  if (cType && NON_SENSITIVE_TYPES.has(cType)) return false;
  const kind = String(ctrl.kind ?? '').trim().toLowerCase();
  if (Object.hasOwn(ALWAYS_NON_SENSITIVE_KINDS, kind) || kind.split(' ')[0] === 'drawn') return false;
  if (ctrl.isPersonal === true || ctrl.personal === true) return true;
  if (cType === 'password' || kind === 'password' || kind === 'password field') return true;
  const auto = String(ctrl.autocomplete ?? '').trim().toLowerCase();
  if (auto && auto.split(' ').some((p) => p && (SENSITIVE_AUTOCOMPLETE.has(p) || p.startsWith('cc-') || p.startsWith('transaction-')))) return true;
  return [ctrl.value, ctrl.placeholder, ctrl.now, ctrl.full, ctrl.chosen].some(isPanOrMaskedSecret);
}

export function sanitizeObservationControls(controls = []) {
  if (Array.isArray(controls) && SANITIZED_CONTROLS.has(controls)) return controls;
  const sanitized = (Array.isArray(controls) ? controls : []).map((ctrl) => {
    if (!ctrl || typeof ctrl !== 'object') return ctrl;
    const clone = deepClonePlain(ctrl);
    if (clone.id === undefined && clone.elementId !== undefined && clone.elementId !== null) clone.id = clone.elementId;
    if (ctrl.isFocused === true || ctrl.focused === true) {
      clone.isFocused = true;
      if ('focused' in clone) clone.focused = true;
    }
    if (!isSensitiveControl(ctrl)) { clone.redacted = false; return deepFreeze(clone); }
    const cleanNow = String(ctrl.now ?? '').split('; ').filter((p) => p && p !== 'empty' && p !== 'has the cursor').join('; ');
    const hadSecret = Boolean(ctrl.value || cleanNow || ctrl.full || ctrl.chosen);
    Object.assign(clone, { value: '', now: hadSecret ? 'redacted' : '', redacted: true });
    if ('full' in clone && clone.full !== undefined) clone.full = '';
    if ('chosen' in clone && clone.chosen) clone.chosen = '';
    if ('placeholder' in clone && clone.placeholder) clone.placeholder = '';
    return deepFreeze(clone);
  });
  const frozen = Object.freeze(sanitized);
  SANITIZED_CONTROLS.add(frozen);
  return frozen;
}

export function createFramePayloadStore(maxFrames = 3) {
  const [cap, ring] = [Math.max(0, Number(maxFrames) || 0), new Map()];
  const put = (obsId, dataUrl) => {
    const [id, url] = [String(obsId ?? ''), String(dataUrl ?? '')];
    if (!id || !url || cap === 0) return '';
    if (ring.has(id)) ring.delete(id);
    ring.set(id, url);
    while (ring.size > cap) ring.delete(ring.keys().next().value);
    return url;
  };
  const get = (obsId) => ring.get(String(obsId ?? '')) ?? '';
  const has = (obsId) => ring.has(String(obsId ?? ''));
  const bindFrame = (obsId, frameSpec = null) => {
    if (!frameSpec || typeof frameSpec !== 'object') return null;
    const [id, rest] = [String(frameSpec.obsId || obsId || ''), {}];
    for (const [k, v] of Object.entries(frameSpec)) if (k !== 'dataUrl' && k !== 'expired' && k !== 'obsId') rest[k] = deepClonePlain(v);
    rest.obsId = id;
    if (frameSpec.dataUrl) put(id, frameSpec.dataUrl);
    Object.defineProperties(rest, { dataUrl: { enumerable: true, get: () => get(id) }, expired: { enumerable: true, get: () => !has(id) } });
    return deepFreeze(rest);
  };
  return Object.freeze({ put, get, has, bindFrame, clear: () => ring.clear(), size: () => ring.size });
}

function fnvPair(str) {
  let [h1, h2] = [2166136261 >>> 0, (2166136261 ^ 0x9e3779b9) >>> 0];
  for (let i = 0; i < str.length; i += 1) {
    const cp = str.charCodeAt(i);
    h1 = Math.imul((h1 ^ cp) >>> 0, 16777619) >>> 0;
    h2 = Math.imul((h2 ^ (cp + i)) >>> 0, 16777619) >>> 0;
  }
  return `${h1.toString(36)}_${h2.toString(36)}`;
}

export const digestValue = (raw) => { const s = String(raw ?? ''); return s ? `vd_${fnvPair(s)}` : ''; };

export function createOperationIdRegistry() {
  let seq = 0;
  const [byKey, additiveSeq] = [new Map(), new Map()];
  return Object.freeze({
    resolve({ turnId = '', actionKind = '', targetKey = '', preControlStateSig = '', valueDigest = '', isAdditive = false, ordinal = 0 } = {}) {
      const valSig = valueDigest && !String(valueDigest).startsWith('vd_') ? digestValue(valueDigest) : String(valueDigest ?? '');
      const base = `${String(turnId)}::${String(actionKind)}::${String(targetKey)}::${String(preControlStateSig)}::${valSig}`;
      if (isAdditive) {
        const slot = ordinal > 0 ? ordinal : (additiveSeq.get(base) ?? 0) + 1;
        if (!ordinal) additiveSeq.set(base, slot);
        const addKey = `${base}#${slot}`;
        if (!byKey.has(addKey)) byKey.set(addKey, `op_${++seq}`);
        return byKey.get(addKey);
      }
      const key = ordinal > 0 ? `${base}#${ordinal}` : base;
      if (!byKey.has(key)) byKey.set(key, `op_${++seq}`);
      return byKey.get(key);
    },
    clear() { byKey.clear(); additiveSeq.clear(); },
  });
}

const isPriceGap = (c) => c === ' ' || c === '\t' || c === '\u00a0' || c === '\u202f' || c === '\u2009';

export function hasPurchasePriceCue(text) {
  const s = String(text ?? '');
  for (let i = 0; i < s.length; i += 1) {
    let j = i + 1;
    while (j < s.length && isPriceGap(s[j])) j += 1;
    if (CURRENCY_SYMBOLS.has(s[i]) && (digitValueOf(s[j] ?? '') >= 0 || ((s[j] === '.' || s[j] === ',') && digitValueOf(s[j + 1] ?? '') >= 0))) return true;
    if (digitValueOf(s[i]) >= 0 && CURRENCY_SYMBOLS.has(s[j] ?? '')) return true;
  }
  return false;
}

export function isCommitControl(ctrl) {
  if (!ctrl || typeof ctrl !== 'object') return false;
  if ((ctrl.asks === true && ctrl.defaultAsks !== true) || ctrl.sends === true || HIGH_RISK_CONTROLS.has(ctrl.risk)) return true;
  const [cType, fMethod, kind] = [String(ctrl.controlType ?? ctrl.type ?? '').toLowerCase(), String(ctrl.formMethod ?? '').toLowerCase(), String(ctrl.kind ?? '').toLowerCase()];
  const nonSearch = ctrl.asks !== false && ctrl.enter !== 'shows' && fMethod !== 'get' && String(ctrl.formRole ?? '').toLowerCase() !== 'search';
  if ((cType === 'submit' || (ctrl.inForm === true && kind.startsWith('button') && cType !== 'button' && cType !== 'reset')) && nonSearch) return true;
  if (fMethod === 'post' && cType !== 'button' && cType !== 'reset' && (!kind || kind.includes('button') || cType === 'submit' || cType === 'image')) return true;
  const label = `${ctrl.name ?? ''} ${ctrl.of ?? ''}`;
  return (kind.includes('button') || kind.includes('link') || kind === 'item') && ctrl.asks !== false && (ctrl.priceAmount != null || hasPurchasePriceCue(label) || [...label].some((ch) => CURRENCY_SYMBOLS.has(ch)));
}

export function computeGameplayStateSig({ boardSig = '', visualDigest = '', controlSig = '' } = {}) {
  const norm = (v) => (Array.isArray(v) ? v.join('\n') : String(v ?? '')).trim();
  const [b, v, c] = [norm(boardSig), norm(visualDigest), norm(controlSig)];
  return b || v || c ? `gs_${fnvPair(`${b}\u001f${v}\u001f${c}`)}` : '';
}

function hasEmailAddress(text) {
  for (let i = 0; i < text.length; i += 1) {
    if (text[i] === '@' && i > 0 && isEmailLocalChar(text[i - 1]) && isAsciiAlnum(text[i + 1] ?? '')) {
      let [j, dotAt] = [i + 1, -1];
      while (j < text.length && (isAsciiAlnum(text[j]) || text[j] === '.' || text[j] === '-')) { if (text[j] === '.') dotAt = j; j += 1; }
      if (dotAt > i + 1 && dotAt < j - 1 && isAsciiAlnum(text[dotAt + 1] ?? '')) return true;
    }
  }
  return false;
}

function hasEmailOrLongDigitRun(text) {
  if (hasEmailAddress(text)) return true;
  let digits = 0;
  for (let i = 0; i < text.length; i += 1) if ((digits = digitValueOf(text[i]) >= 0 ? digits + 1 : 0) >= 8) return true;
  return false;
}

const collapseHudWs = (s) => [...s].map((c) => (c <= ' ' || c === '\u00a0' || c === '\u3000' ? ' ' : c)).join('').split(' ').filter(Boolean).join(' ');

export function sanitizeGameHud(rawItems = []) {
  if (!Array.isArray(rawItems)) return Object.freeze([]);
  const [out, seen] = [[], new Set()];
  for (const entry of rawItems) {
    if (out.length >= 4) break;
    if (entry && typeof entry === 'object' && isSensitiveControl(entry)) continue;
    const clean = collapseHudWs(entry && typeof entry === 'object' ? String(entry.text ?? entry.name ?? '') : String(entry ?? ''));
    if (!clean || isPanOrMaskedSecret(clean) || hasEmailOrLongDigitRun(clean)) continue;
    const capped = clean.length > 60 ? clean.slice(0, 60).trimEnd() : clean;
    if (capped && !seen.has(capped)) { seen.add(capped); out.push(capped); }
  }
  return Object.freeze(out);
}

export function latestReceiptsByAttempt(receipts = []) {
  const [byAttempt, unkeyed] = [new Map(), []];
  for (const r of receipts) { if (r?.attemptId) byAttempt.set(r.attemptId, r); else unkeyed.push(r); }
  return [...byAttempt.values(), ...unkeyed];
}

export function hasDeliveryProof(obs, recipientHint = '') {
  if (!obs) return false;
  const want = recipientHint ? normalizeTokens(recipientHint) : [];
  return (obs.notices ?? []).some((n) => {
    if (!n || n.kind !== 'delivery') return false;
    const s = String(n.text ?? '');
    return ![...s].some((ch) => QUESTION_MARKS.has(ch)) && want.every((t) => normalizeTokens(s).includes(t));
  });
}

export function hasExistingControlDelta(sourceObs, postObs) {
  if (!sourceObs || !postObs) return false;
  const isNode = (c) => Boolean(c && !(c.n === 0 && c.kind === 'page') && (c.n !== 0 || c.id !== undefined));
  const [before, after] = [(sourceObs.controls ?? []).filter((c) => isNode(c) && !c.restless), (postObs.controls ?? []).filter(isNode)];
  if (!before.length) return false;
  const keyOf = (c) => (c.id !== undefined && c.id !== null ? `id:${c.id}` : `ord:${c.kind ?? ''}:${c.tag ?? c.n ?? ''}`);
  const afterMap = new Map(after.map((c) => [keyOf(c), c]));
  for (const prev of before) {
    const cur = afterMap.get(keyOf(prev));
    if (!cur) { if (postObs.coverage === 'full') return true; continue; }
    if (prev.name !== cur.name || prev.value !== cur.value || prev.now !== cur.now || Boolean(prev.checked) !== Boolean(cur.checked) || Boolean(prev.marked) !== Boolean(cur.marked) || Boolean(prev.disabled) !== Boolean(cur.disabled)) return true;
  }
  return false;
}

export function hasPositiveCommitEffect(ev, { strict = false } = {}) {
  const [rcpt, sd] = [ev.receipt, ev.receipt?.stateDelta ?? {}];
  if (!rcpt || rcpt.status !== 'ok') return false;
  if (sd.over === true || (sd.formSubmitted === true && !sd.submitCancelled && !(sd.invalidCount > 0))) return true;
  if (rcpt.code === 'RECONCILED_OK' || sd.targetEffect?.trustedOperationReceipt === true) return true;
  if (!(strict && sd.structured)) {
    const httpConfirmed = ['HTTP_200', 'HTTP_201', 'HTTP_204'].includes(String(rcpt.code ?? ''));
    if (rcpt.code === 'NAVIGATED' || httpConfirmed || sd.urlChanged === true) return true;
    if (ev.causalObservations.some((o) => (o.url && ev.sourceObs?.url && o.url !== ev.sourceObs.url) || o.docGeneration !== ev.sourceObs?.docGeneration)) return true;
    if (!sd.structured && ev.causalNotices.some((n) => (n.kind === 'ack' || n.kind === 'delivery') && n.inActedForm !== false)) return true;
  }
  if (sd.targetChanged === true && !sd.submitCancelled && !(strict && sd.formSubmitted === false)) return true;
  const [postObs, submitBlocked] = [ev.causalObservations.at(-1) ?? null, Boolean((sd.submitCancelled || sd.browserPath?.submitAttempted) && !sd.formSubmitted)];
  if (postObs && ev.sourceObs && !(strict && submitBlocked)) {
    const commitId = String(ev.decision?.operation?.targetSpec?.localControlId ?? '');
    if (commitId && ev.controlStateIn(ev.sourceObs, commitId) !== ev.controlStateIn(postObs, commitId)) return true;
    const preFilled = (ev.sourceObs.formState ?? []).filter((f) => Boolean(f.value));
    if (preFilled.some((f) => (postObs.formState ?? []).find((pf) => pf.localControlId === f.localControlId)?.value !== f.value)) return true;
    if (!submitBlocked && hasExistingControlDelta(ev.sourceObs, postObs)) return true;
  }
  if (sd.structured) return false;
  const prose = String(sd.prose ?? '').trim();
  if (!prose || prose === 'the page changed') return !strict;
  return Boolean(sd.changed !== false && !ev.causalNotices.some((n) => n.kind === 'error' && n.inActedForm !== false));
}

export function createScopedControlKey({ envInstanceId = 'web:default', surfaceKey = 'tab:active', docGeneration = 0, localControlId = '' } = {}) {
  return `${String(envInstanceId)}::${String(surfaceKey)}::g${Number(docGeneration) || 0}::${String(localControlId)}`;
}

export function sanitizeFormStateEntries(rawEntries, sanitizedControls, scope) {
  const redactedIds = new Set();
  for (const c of sanitizedControls) if (c?.redacted) for (const id of [c.id, c.tag, c.n]) if (id !== undefined && id !== null && id !== '') redactedIds.add(String(id));
  return Object.freeze((Array.isArray(rawEntries) ? rawEntries : []).map((entry) => {
    if (!entry || typeof entry !== 'object') return entry;
    const localControlId = String(entry.localControlId ?? entry.id ?? entry.n ?? '');
    const isRed = Boolean(entry.redacted || redactedIds.has(localControlId) || isSensitiveControl(entry));
    const key = String(entry.key || createScopedControlKey({ ...scope, localControlId }));
    return isRed
      ? deepCloneFreeze({ key, localControlId, n: entry.n ?? null, kind: String(entry.kind ?? ''), name: String(entry.name ?? ''), of: String(entry.of ?? ''), value: '', redacted: true })
      : deepCloneFreeze({ ...entry, key, localControlId, value: String(entry.value ?? ''), redacted: false });
  }));
}

export function buildRedactedFormState(controls = [], scope = {}) {
  const entries = [];
  for (const ctrl of sanitizeObservationControls(controls)) {
    if (!ctrl || ctrl.n === 0) continue;
    const kind = String(ctrl.kind ?? '').toLowerCase();
    const isForm = kind.includes('field') || kind === 'slider' || Object.hasOwn(NON_TEXT_FORM_KINDS, kind);
    if (!isForm && !ctrl.value && !ctrl.redacted) continue;
    const localControlId = String(ctrl.id ?? ctrl.tag ?? ctrl.n ?? '');
    entries.push(Object.freeze({
      key: createScopedControlKey({ ...scope, localControlId }), localControlId, n: ctrl.n ?? null,
      kind: String(ctrl.kind ?? ''), name: String(ctrl.name ?? ''), of: String(ctrl.of ?? ''),
      ...(ctrl.inputType && { inputType: String(ctrl.inputType) }), ...(ctrl.autocomplete && { autocomplete: String(ctrl.autocomplete) }), ...(ctrl.lines && { lines: true }),
      value: ctrl.redacted ? '' : String(ctrl.value || (ctrl.now && ctrl.now !== 'empty' ? ctrl.now : '')), redacted: Boolean(ctrl.redacted),
    }));
  }
  return Object.freeze(entries);
}

function isPureNumericAmount(val) {
  const s = String(val ?? '').trim();
  let hasDigit = false;
  for (const ch of s) {
    if (digitValueOf(ch) >= 0) hasDigit = true;
    else if (!CURRENCY_SYMBOLS.has(ch) && ch !== '.' && ch !== ',' && !isPriceGap(ch)) return false;
  }
  return hasDigit;
}

export function extractFormSummary(observation, step, resolvedControl) {
  let [recipient, amount] = ['', ''];
  const [contentParts, formEntries] = [[], observation?.formState ?? []];
  const editId = step?.do === 'type' && resolvedControl ? String(resolvedControl.id ?? resolvedControl.tag ?? resolvedControl.n) : '';
  const isNumEntry = (e, v) => { const [kind, t] = [String(e.kind ?? '').toLowerCase(), String(e.inputType ?? '').toLowerCase()]; return kind.includes('number') || kind === 'slider' || t === 'number' || hasPurchasePriceCue(v) || (kind.includes('field') && isPureNumericAmount(v)); };
  const isTextEntry = (e, v) => !isNumEntry(e, v) && !Object.hasOwn(NON_TEXT_FORM_KINDS, String(e.kind ?? '').toLowerCase());
  const resolvedVals = formEntries.map((e) => ({ e, val: editId && editId === e.localControlId ? String(step.text ?? '') : String(e.value ?? '') }));
  const textEntryCount = formEntries.filter((e, idx) => isTextEntry(e, resolvedVals[idx].val)).length;
  for (const { e, val } of resolvedVals) {
    if (!val) continue;
    const [kind, t, auto] = [String(e.kind ?? '').toLowerCase(), String(e.inputType ?? '').toLowerCase(), String(e.autocomplete ?? '').toLowerCase()];
    const autoParts = auto.split(' ');
    const isExplicitRecip = t === 'email' || t === 'tel' || autoParts.some((p) => p === 'email' || p === 'tel') || hasEmailAddress(val);
    const isMultiline = Boolean(e.lines || kind === 'textarea' || kind.split(' ').some((p) => p === 'area' || p === 'textarea'));
    if (!amount && isNumEntry(e, val)) amount = val;
    else if (!recipient && (isExplicitRecip || (textEntryCount >= 2 && !isMultiline && isTextEntry(e, val)))) recipient = val;
    else contentParts.push(val);
  }
  return { recipient, content: contentParts.join(' | '), amount };
}

export function classifyNoticeKind(raw = {}) {
  if (Object.hasOwn(NOTICE_KINDS, raw?.kind)) return raw.kind;
  if (raw?.timing === 'background' || raw?.scope === 'background') return 'background';
  if (String(raw?.role ?? '').toLowerCase() === 'alert' || raw?.ariaInvalid === true || raw?.invalid === true) return 'error';
  return 'info';
}

export function normalizeNotice(raw = {}, idx = 0, now = Date.now()) {
  const item = typeof raw === 'string' ? { text: raw } : (raw ?? {});
  return Object.freeze({
    id: String(item.id || `notice_${now}_${idx}`), scope: String(item.scope || 'page'), role: String(item.role || 'status'),
    kind: classifyNoticeKind(item), text: String(item.text ?? '').trim(), timing: String(item.timing || 'observed'),
    ...(typeof item.inActedForm === 'boolean' && { inActedForm: item.inActedForm }), ...(item.ariaInvalid === true && { ariaInvalid: true }),
    observedAt: Number(item.observedAt ?? now),
  });
}

const isConfirmCurrencyCp = (cp) => cp === 0x24 || (cp >= 0xa2 && cp <= 0xa5) || cp === 0x058f || cp === 0x060b || (cp >= 0x09f2 && cp <= 0x09f3) || cp === 0x0e3f || (cp >= 0x20a0 && cp <= 0x20cf) || cp === 0xfdfc || cp === 0xfe69 || cp === 0xff04 || (cp >= 0xffe0 && cp <= 0xffe6);
function hasConfirmClockTime(raw) {
  const s = String(raw ?? '');
  for (let i = 1; i + 2 < s.length; i += 1) {
    if (s[i] !== ':' || !isAsciiDigit(s[i - 1]) || !isAsciiDigit(s[i + 1]) || !isAsciiDigit(s[i + 2]) || (i + 3 < s.length && isAsciiDigit(s[i + 3]))) continue;
    if (Number(s.slice(i + 1, i + 3)) <= 59) return true;
  }
  return false;
}
function isRestlessConfirmClock(c, pressedId = 0) {
  const txt = c?.restless && c.kind === 'text' && (!pressedId || c.id !== pressedId) ? String(c.name ?? '').trim() : '';
  return Boolean(txt) && ![...txt].some((ch) => isConfirmCurrencyCp(ch.codePointAt(0) ?? 0)) && (hasConfirmClockTime(txt) || ([...txt].every(isAsciiDigit) && Number(txt) < 60));
}
export function computeListConfirmSig(controls = [], skipIds = null, pressedId = 0) {
  const rows = [];
  for (const c of controls ?? []) {
    if (!c || c.kind === 'page' || c.kind === 'scroll area' || isRestlessConfirmClock(c, pressedId) || (skipIds && c.id != null && skipIds.has(c.id))) continue;
    const cleanNow = String(c.now ?? '').split('; ').filter((p) => p && p !== 'has the cursor').join('; ');
    const sensitive = Boolean(c.isPersonal || c.redacted || isSensitiveControl(c));
    const hasSecret = sensitive && Boolean(c.now === 'redacted' || c.value || (cleanNow && cleanNow !== 'empty') || c.full);
    rows.push(sensitive ? `${c.kind}|${c.name ?? ''}||${hasSecret ? 'redacted' : ''}||${c.textSig ?? ''}|${c.formSig ?? ''}` : `${c.kind}|${c.name ?? ''}|${c.value ?? ''}|${cleanNow}|${c.full ?? ''}|${c.textSig ?? ''}|${c.formSig ?? ''}`);
  }
  const s = rows.join('\u001d');
  let h = 2166136261;
  for (let i = 0; i < s.length; i += 1) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
  return `${s.length}:${(h >>> 0).toString(16)}`;
}
export function areConfirmSigsEquivalent(before = [], after = [], restlessIds = null, pressedId = 0, askedSig = before?.[0]?.confirmSig, liveSig = after?.[0]?.confirmSig) {
  const [bSig, aSig] = [String(askedSig ?? ''), String(liveSig ?? '')];
  if (bSig === aSig) return true;
  if (!bSig || !aSig || !restlessIds?.size) return false;
  return bSig === computeListConfirmSig(before, null, 0) && aSig === computeListConfirmSig(after, null, 0) && computeListConfirmSig(before, restlessIds, pressedId) === computeListConfirmSig(after, restlessIds, pressedId);
}
