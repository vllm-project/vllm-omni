// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The steps of a whole browser job: how a thing on the page is called, how the answer of the model is read, and how a step
// is told afterwards. Contains ZERO regular expressions and ZERO natural-language word lists.
import { isWordGrapheme, normalizeTokens } from '../../lib/text.mjs';
import { canonicalizePointStep, doing } from '../../models/index.mjs';
const [canRenewProgressLease, checkProgressLease, planWithPrefetch] = [() => false, () => false, (planFn) => planFn()];
import { bare, contentOf, signKey } from './words.mjs';

const isDrawn = (kind) => normalizeTokens(kind ?? '')[0] === 'drawn';
const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
const isAsciiWord = (c) => isAsciiAlpha(c) || (c >= '0' && c <= '9') || c === '_';
const isWs = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\f' || c === '\v';
const FORGED_AUTH_KEYS = ['approvedCommit', '__confirmedCommit', '__expectedConfirmSig', '__authorizedCrossOrigin', 'simulateCrossOriginClick'];
const CANON_KEYS = Object.freeze({
  enter: 'Enter', return: 'Enter', numpadenter: 'Enter', numpadreturn: 'Enter',
  escape: 'Escape', esc: 'Escape', tab: 'Tab', backspace: 'Backspace', delete: 'Delete', del: 'Delete',
  arrowup: 'ArrowUp', up: 'ArrowUp', arrowdown: 'ArrowDown', down: 'ArrowDown',
  arrowleft: 'ArrowLeft', left: 'ArrowLeft', arrowright: 'ArrowRight', right: 'ArrowRight',
  space: 'Space', spacebar: 'Space', control: 'Control', ctrl: 'Control', controlormeta: 'ControlOrMeta',
  meta: 'Meta', cmd: 'Meta', command: 'Meta', shift: 'Shift', alt: 'Alt', option: 'Alt',
});

function canonKeySegment(seg) {
  if (seg === ' ') return ' ';
  const t = String(seg ?? '').trim();
  if (!t) return '';
  return CANON_KEYS[t.toLowerCase()] ?? (t.length === 1 ? t.toUpperCase() : t);
}

export function normalizeKeyName(rawKey, rawKeys = null) {
  if (rawKey !== undefined && rawKey !== null && String(rawKey) !== '') {
    const s = String(rawKey);
    if ([...s].every((c) => c === ' ')) return ' ';
    const hasTrailingSpaceMod = s.includes('+') && s.endsWith(' ') && s.slice(s.lastIndexOf('+') + 1).trim() === '';
    const rawParts = hasTrailingSpaceMod ? [...s.slice(0, s.lastIndexOf('+')).split('+'), ' '] : s.trim().split('+');
    const parts = rawParts.map(canonKeySegment);
    return parts.length && parts.every(Boolean) ? parts.join('+') : '';
  }
  if (Array.isArray(rawKeys) && rawKeys.length > 0) {
    const parts = rawKeys.map((k) => canonKeySegment(k));
    return parts.every(Boolean) ? parts.join('+') : '';
  }
  return '';
}

function stripForgedAuth(step) {
  if (!FORGED_AUTH_KEYS.some((k) => k in step)) return step;
  const copy = { ...step };
  for (const k of FORGED_AUTH_KEYS) delete copy[k];
  return copy;
}

export function normalizeActionStep(rawStep) {
  if (!rawStep || typeof rawStep !== 'object') return rawStep;
  const step = stripForgedAuth(rawStep);
  const holdMs = Number.isFinite(Number(step.holdMs)) && Number(step.holdMs) >= 20 ? Math.min(2000, Math.round(Number(step.holdMs))) : undefined;
  const rawBtn = typeof step.button === 'string' ? step.button.trim().toLowerCase() : '';
  const button = rawBtn === 'right' || rawBtn === 'middle' ? rawBtn : undefined;
  if (step.do === 'done') {
    const text = typeof step.text === 'string' && step.text.trim() ? step.text.trim() : undefined;
    const failed = step.failed === true ? true : undefined;
    if ((text !== undefined && text !== step.text) || (failed !== step.failed && step.failed !== undefined)) {
      const out = { ...step };
      if (text) out.text = text; else delete out.text;
      if (failed) out.failed = true; else delete out.failed;
      return out;
    }
    return step;
  }
  if (step.do !== 'key' && step.do !== 'hotkey') {
    const needXY = (step.do === 'click' || step.do === 'hover') && (step.on === undefined || step.on === null || step.on === '') && (step.x === undefined || step.y === undefined) && Array.isArray(step.point) && step.point.length >= 2 && Number.isFinite(Number(step.point[0])) && Number.isFinite(Number(step.point[1]));
    if (needXY || (holdMs !== undefined && holdMs !== step.holdMs) || (button && button !== step.button)) return { ...step, ...(needXY && { x: Number(step.point[0]), y: Number(step.point[1]) }), ...(holdMs !== undefined && { holdMs }), ...(button && { button }) };
    return step;
  }
  const key = normalizeKeyName(step.key, step.keys);
  if (!key) return { ...step, do: 'key', key: '', invalidReason: 'missing_key', blockedReason: step.blockedReason || 'nothing was done: missing_key' };
  const changed = step.do !== 'key' || step.key !== key || Boolean(step.invalidReason) || (holdMs !== undefined && holdMs !== step.holdMs);
  return changed ? { ...step, do: 'key', key, ...(holdMs !== undefined && { holdMs }) } : step;
}

export function resolveNavProtectedCommit(step, target, controls, canPressFn, targetsOfFn) {
  const presses = canPressFn(step, controls);
  const hit = target ?? (presses ? (targetsOfFn(step, controls)[0] ?? controls.find((c) => Boolean(c.isFocused) || String(c.now ?? '').split(';')[0].trim() === 'has the cursor')) : null);
  if (!hit) return null;
  const [cType, fMethod, kind, headKind] = [String(hit.controlType ?? hit.type ?? '').toLowerCase(), String(hit.formMethod ?? '').toLowerCase(), String(hit.kind ?? '').toLowerCase(), normalizeTokens(hit.kind ?? '')[0] ?? ''];
  const isField = kind.includes('field') || kind === 'dropdown' || kind === 'list' || kind === 'checkbox' || kind === 'radio' || kind === 'radio button' || kind === 'slider';
  const explicitAsks = hit.asks === true && hit.defaultAsks !== true;
  if (step?.do === 'type' && !presses) return explicitAsks ? hit : null;
  const formSubmit = !isField && (cType === 'submit' || (fMethod === 'post' && (headKind === 'button' || cType === 'image') && cType !== 'button' && cType !== 'reset') || (hit.inForm === true && headKind === 'button' && cType !== 'button' && cType !== 'reset')) && hit.asks !== false && hit.enter !== 'shows' && fMethod !== 'get' && String(hit.formRole ?? '').toLowerCase() !== 'search';
  return (explicitAsks || formSubmit || (presses && (hit.enter === 'asks' || hit.inForm === true))) ? hit : null;
}

export const letterFor = (n) =>
  n > 26 ? letterFor(Math.floor((n - 1) / 26)) + letterFor(((n - 1) % 26) + 1) : String.fromCharCode(64 + n);
const numberFor = (letters) =>
  typeof letters === 'string' && (letters.length === 1 || letters.length === 2) && [...letters].every(isAsciiAlpha)
    ? [...letters.toUpperCase()].reduce((n, one) => 26 * n + one.charCodeAt(0) - 64, 0)
    : NaN;
export const marked = (n, { letters }) => (letters ? letterFor(n) : doing.byNumber(n));

export function called({ kind, lines, name, of, place, cell, sign }) {
  if (kind === 'scroll area') return kind;
  if (kind === 'cell') return doing.cell(of, name, normalizeTokens(of ?? '')[0] === 'row');
  const what = !name && (sign === 'small circle' || sign === 'small box') ? sign : kind;
  return doing.thing({ kind: what, hasLines: lines, name, of, cell, place });
}

function numberOf(given, fixes, controls) {
  if ([undefined, null, ''].includes(given)) return undefined;
  const word = String(given).trim();
  const n = fixes.letters ? numberFor(word) : Number(word);
  const isNumber = Number.isInteger(n) && n > 0;
  if (!fixes.named) return isNumber ? n : undefined;
  if (isNumber && controls.some((one) => one.n === n)) return n;
  const key = signKey(word);
  const same = key ? controls.filter((one) => one.n && signKey(one.name) === key) : [];
  if (same.length === 1) return same[0].n;
  return isNumber ? n : word;
}

function parseOne(step, why, fixes, controls, inBurst = false) {
  const [fx, list] = Array.isArray(fixes) ? [controls ?? {}, fixes] : [fixes ?? {}, controls];
  const on = numberOf(step.on, fx, list);
  const { row, column, table, what } = step;
  const isPair = (pt) => Array.isArray(pt) && pt.length === 2 && pt.every(Number.isFinite);
  const isPlaced = fx.map && [row, column, what].some((one) => one !== undefined && one !== null && one !== '');
  const sliderClickAt = fx.dragZoom && step.do === 'click' && isPair(step.at) ? { x: step.at[0], y: step.at[1] } : {};
  const place = isPlaced
    ? { ...Object.fromEntries(Object.entries({ row, column, table, what }).filter(([, one]) => one !== undefined && one !== null)), ...sliderClickAt }
    : sliderClickAt;
  const known = on !== undefined || isPlaced;
  const gpOn = Boolean(fx.gamePlay);
  const rawBtn = gpOn && typeof step.button === 'string' ? step.button.trim().toLowerCase() : '';
  const button = rawBtn === 'right' || rawBtn === 'middle' ? rawBtn : '';
  const holdMs = gpOn && Number.isFinite(Number(step.holdMs)) && Number(step.holdMs) >= 20 ? Math.min(2000, Math.round(Number(step.holdMs))) : 0;
  const risk = typeof step.risk === 'string' && step.risk ? { risk: step.risk } : {};
  const gpExtra = { ...(button && { button }), ...(holdMs && { holdMs }), ...risk };
  switch (step.do) {
    case 'click': {
      const pt = isPair(step.at) ? step.at : (gpOn && isPair(step.point) ? step.point : (gpOn && Number.isFinite(step.x) && Number.isFinite(step.y) ? [step.x, step.y] : null));
      if (!step.on && (fx.point || gpOn) && pt) {
        return canonicalizePointStep({ do: 'click', x: pt[0], y: pt[1], ...gpExtra, why }, list, true);
      }
      return known ? { do: 'click', on, ...place, ...gpExtra, why } : null;
    }
    case 'hover': {
      if (!gpOn) return null;
      const pt = isPair(step.at) ? step.at : isPair(step.point) ? step.point : (Number.isFinite(step.x) && Number.isFinite(step.y) ? [step.x, step.y] : null);
      if (!step.on && pt) return { do: 'hover', x: pt[0], y: pt[1], why };
      return known ? { do: 'hover', on, ...place, why } : null;
    }
    case 'type':
      return known && step.text !== undefined ? { do: 'type', on, text: String(step.text), ...place, ...risk, why } : null;
    case 'scroll':
      return { do: 'scroll', ...(Number.isInteger(on) && { on }), dy: Number(step.dy) || 100, why };
    case 'open_tab':
    case 'navigate': {
      const url = String(step.url ?? step.to ?? step.text ?? '').trim();
      const ok = url.startsWith('/')
        ? !url.startsWith('//')
        : (() => { try { const p = new URL(url); return (p.protocol === 'http:' || p.protocol === 'https:') && Boolean(p.hostname); } catch { return false; } })();
      return fx.multiTab && ok ? { do: step.do, url, why } : null;
    }
    case 'switch_tab': {
      const to = String(step.to ?? step.surfaceId ?? step.direction ?? step.text ?? 'next').trim();
      return fx.multiTab && to ? { do: 'switch_tab', to, why } : null;
    }
    case 'back':
    case 'forward':
      return fx.multiTab ? { do: step.do, why } : null;
    case 'key':
    case 'hotkey': {
      const key = normalizeKeyName(step.key, step.keys);
      if (!key) return { do: 'key', key: '', invalidReason: 'missing_key', blockedReason: 'nothing was done: missing_key', why };
      const pt = gpOn ? (isPair(step.point) ? [step.point[0], step.point[1]] : isPair(step.at) ? [step.at[0], step.at[1]] : null) : null;
      const burst = gpOn && !inBurst && Array.isArray(step.burst)
        ? step.burst.slice(0, 3).map((sub) => (sub && typeof sub === 'object' ? parseOne(sub, '', fx, list, true) : null)).filter((sub) => sub && ['key', 'hover', 'click'].includes(sub.do))
        : [];
      return { do: 'key', key, ...(pt && { point: pt }), ...(holdMs && { holdMs }), ...(burst.length && { burst }), ...risk, why };
    }
    case 'done': {
      const doneText = typeof step.text === 'string' && step.text.trim() ? step.text.trim() : '';
      return {
        do: 'done',
        ...(doneText && { text: doneText }),
        ...(step.failed === true && { failed: true }),
        ...(step.notFoundOnPage === true && { notFoundOnPage: true }),
        ...(step.targetGone === true && { targetGone: true }),
        ...(Array.isArray(step.missingTargets) && step.missingTargets.length && { missingTargets: step.missingTargets.map(String) }),
        why,
      };
    }
    case 'drag': {
      if (!fx.dragZoom) return null;
      const startOn = Array.isArray(fixes) ? numberOf(step.on, fx, list) : on;
      const from = isPair(step.from) ? [step.from[0], step.from[1]] : undefined;
      const rawTo = step.to !== undefined
        ? step.to
        : (isPair(step.value) || (typeof step.value === 'string' && step.value.trim() && !Number.isFinite(Number(step.value))) ? step.value : undefined);
      const toOn = rawTo !== undefined && !Array.isArray(rawTo) ? numberOf(rawTo, fx, list) : undefined;
      const toCtrl = toOn !== undefined ? list.find(({ n }) => n === toOn) : undefined;
      const to = isPair(rawTo) ? [rawTo[0], rawTo[1]] : toCtrl ? [toCtrl.x, toCtrl.y] : undefined;
      const value = rawTo !== step.value && step.value !== undefined && step.value !== '' && Number.isFinite(Number(step.value)) ? Number(step.value) : undefined;
      if ((startOn === undefined && !from) || (!to && value === undefined && toOn === undefined)) return null;
      return {
        do: 'drag',
        ...(startOn !== undefined && { on: startOn }),
        ...(from && { from }),
        ...(to && { to }),
        ...(toOn !== undefined && { toOn }),
        ...(value !== undefined && { value }),
        why,
      };
    }
    case 'zoom': {
      if (!fx.dragZoom) return null;
      const targetOn = Array.isArray(fixes) ? numberOf(step.on, fx, list) : on;
      const at = isPair(step.at) ? [step.at[0], step.at[1]] : undefined;
      const rawScale = step.scale !== undefined && step.scale !== '' ? Number(step.scale) : NaN;
      const scale = Number.isFinite(rawScale) && rawScale > 0 ? rawScale : undefined;
      const direction = step.direction === 'out' || (scale !== undefined && scale < 1) ? 'out' : step.direction === 'in' || scale !== undefined ? 'in' : '';
      if ((targetOn === undefined && !at) || !direction) return null;
      return { do: 'zoom', ...(targetOn !== undefined && { on: targetOn }), ...(at && { at }), ...(scale !== undefined && { scale }), direction, why };
    }
    case 'wait':
      return fx.liveWatch ? { do: 'wait', dy: 0.1, liveWatch: true, why } : null;
    case 'tell':
      return fx.tell && [...String(step.text ?? '')].some(isWordGrapheme) ? { do: 'tell', text: String(step.text).trim(), why } : null;
    default:
      return null;
  }
}

function cleanWhyPrefix(prefix) {
  let [out, prevSp] = ['', true];
  for (let i = 0; i < prefix.length;) {
    if (prefix.startsWith('```', i)) {
      i += 3;
      while (i < prefix.length && isAsciiWord(prefix[i])) i += 1;
      if (!prevSp) { out += ' '; prevSp = true; }
      continue;
    }
    if (isWs(prefix[i])) {
      if (!prevSp) { out += ' '; prevSp = true; }
    } else {
      out += prefix[i];
      prevSp = false;
    }
    i += 1;
  }
  return out.trim().slice(0, 240);
}

const isStandaloneTokenChar = (c) => isWs(c) || c === '`' || c === '[' || c === ']' || c === ',' || c === ';';

function isEnclosedInProseQuote(raw, from, to) {
  let straightCount = 0;
  for (let i = 0; i < from; i += 1) if (raw[i] === '"' && raw[i - 1] !== '\\') straightCount += 1;
  if (straightCount % 2 === 1) return true;
  if ((raw[from - 1] === "'" && raw[to] === "'") || raw[from - 1] === '\\') return true;
  const openCurly = raw.lastIndexOf('“', from - 1);
  return openCurly !== -1 && openCurly > raw.lastIndexOf('”', from - 1) && raw.indexOf('”', to) !== -1;
}

function isStandaloneLineStep(raw, { from, to }) {
  if (isEnclosedInProseQuote(raw, from, to)) return false;
  const lineStart = raw.lastIndexOf('\n', from - 1) + 1;
  const nlAfter = raw.indexOf('\n', to);
  const lineEnd = nlAfter === -1 ? raw.length : nlAfter;
  const before = raw.slice(lineStart, from).trim();
  const after = raw.slice(to, lineEnd).trim();
  const beforeOk = !before || before === '```json' || [...before].every(isStandaloneTokenChar);
  const afterOk = !after || [...after].every(isStandaloneTokenChar);
  return beforeOk && afterOk;
}

const TOOL_STEP_OPS = { click: 1, hover: 1, type: 1, scroll: 1, open_tab: 1, navigate: 1, switch_tab: 1, back: 1, forward: 1, key: 1, hotkey: 1, done: 1, drag: 1, zoom: 1, wait: 1, tell: 1 };
function unwrapCandidateStep(parsed) {
  if (typeof parsed?.do === 'string') return parsed;
  if (typeof parsed?.name === 'string' && parsed.arguments !== undefined) {
    try {
      const [args, verb] = [typeof parsed.arguments === 'string' ? JSON.parse(parsed.arguments) : parsed.arguments, parsed.name.trim().toLowerCase()];
      if (args && typeof args === 'object' && !Array.isArray(args)) return typeof args.do === 'string' ? args : Object.hasOwn(TOOL_STEP_OPS, verb) ? { ...args, do: verb } : null;
    } catch { /* invalid tool arguments */ }
  }
  return null;
}

function contiguousSteps(text) {
  const [raw, found, opens] = [String(text), [], []];
  for (let i = 0; i < raw.length; i += 1) {
    if (raw[i] === '{') {
      opens.push(i);
      if (opens.length > 8) opens.shift();
    } else if (raw[i] === '}' && opens.length > 0) {
      for (let k = 0; k < opens.length; k += 1) {
        try {
          const step = unwrapCandidateStep(JSON.parse(raw.slice(opens[k], i + 1)));
          if (step) {
            while (found.length && found.at(-1).from >= opens[k]) found.pop();
            found.push({ step, from: opens[k], to: i + 1 });
            opens.length = k;
            break;
          }
        } catch { /* non-JSON or inner braces */ }
      }
    }
  }
  if (!found.length) return { items: [], why: '' };
  const standalone = found.filter((item) => isStandaloneLineStep(raw, item));
  let active = standalone;
  if (!active.length) {
    const unquotedTail = found.filter((item) => !isEnclosedInProseQuote(raw, item.from, item.to));
    const last = unquotedTail.at(-1);
    active = last && [...raw.slice(last.to)].every((c) => isWs(c) || c === '`' || c === ']') ? unquotedTail : [];
  }
  if (!active.length) return { items: [], why: '' };
  const isNext = ({ from }, before) => [...raw.slice(before.to, from)].every((c) => isWs(c) || c === ',' || c === ';' || c === '[' || c === ']');
  let first = active.length - 1;
  while (first > 0 && isNext(active[first], active[first - 1])) first -= 1;
  return { items: active.slice(first).map(({ step }) => step), why: cleanWhyPrefix(raw.slice(0, active[first].from).split('{')[0]) };
}

export function read(text, fixes, controls = []) {
  const { items, why } = contiguousSteps(text);
  return items.length ? parseOne(items[0], why, fixes, controls) : null;
}

export function readAll(text, fixes, controls = [], limit = 4) {
  const { items, why } = contiguousSteps(text);
  const parsed = [];
  for (const [index, raw] of items.slice(0, limit).entries()) {
    const one = parseOne(raw, index === 0 ? why : '', fixes, controls);
    if (!one) break;
    parsed.push(one);
  }
  return parsed;
}
read.all = readAll;

export const aimed = (controls, { on }) => (on ? controls.find(({ n }) => n === on) : undefined);

const nameless = (on, fixes) => (typeof on === 'string' ? doing.byName(on) : on ? marked(on, fixes) : doing.THE_PAGE);

function extractCovers(now) {
  for (const seg of String(now ?? '').split(';').map((p) => p.trim())) {
    const q1 = seg.indexOf('"');
    const q2 = q1 > 0 ? seg.indexOf('"', q1 + 1) : -1;
    if (q2 <= q1 + 1) continue;
    const headWords = seg.slice(0, q1).trim().split(' ');
    if (headWords.length === 4 && headWords.slice(0, 3).join('_') === 'it_covers_the' && [...headWords[3]].every(isAsciiWord)) {
      return seg.slice(0, q2 + 1);
    }
  }
  return '';
}

export function told(step, controls, fixes) {
  if (!step) return doing.NO_STEP;
  if (step.do === 'key') {
    const probed = canonicalizePointStep(step, controls, false);
    if (probed?.blockedReason && !Object.isFrozen(step)) step.blockedReason = probed.blockedReason;
  } else {
    canonicalizePointStep(step, controls, true);
  }
  if (step.spot) return doing.clickInside(step.spot.what, step.spot.name);
  const target = step.goal ?? aimed(controls, step);
  const covers = target && isDrawn(target.kind) ? extractCovers(target.now) : '';
  const isLost = !target && !step.on && [step.row, step.column].some((one) => one !== undefined);
  const meant = isLost && doing.lostCell(step);
  const what = target ? (covers ? doing.covering(target.kind, covers) : called(target)) : meant || nameless(step.on, fixes);
  const holdSuffix = step.holdMs >= 20 ? ` (hold ${Math.round(step.holdMs)}ms)` : '';
  switch (step.do) {
    case 'open_tab':
      return doing.openTab(step.url ?? step.to ?? '');
    case 'switch_tab':
      return doing.switchTab(step.to ?? step.surfaceId ?? step.direction ?? 'next');
    case 'navigate':
      return doing.navigateTo(step.url ?? step.to ?? '');
    case 'back':
      return doing.goBack();
    case 'forward':
      return doing.goForward();
    case 'click': {
      const base = step.on || meant ? doing.click(what) : doing.clickAt(Math.round(step.x), Math.round(step.y));
      const withBtn = (step.button === 'right' || step.button === 'middle') && base.split(' ')[0] === 'click' ? `${step.button}-${base}` : base;
      return `${withBtn}${holdSuffix}`;
    }
    case 'hover':
      return step.on || meant ? `hover over ${what}` : `hover at ${Math.round(step.x)},${Math.round(step.y)}`;
    case 'type':
      return doing.type(step.text, what);
    case 'scroll':
      return Math.abs(step.dy) < 1 ? doing.WAIT : doing.scroll(step.dy < 0, what);
    case 'key': {
      const kp = Array.isArray(step.point) && step.point.length === 2 ? step.point : (Number.isFinite(step.x) && Number.isFinite(step.y) ? [step.x, step.y] : null);
      return `${doing.press(step.key)}${kp ? ` at ${Math.round(kp[0])},${Math.round(kp[1])}` : ''}${holdSuffix}`;
    }
    case 'drag': {
      const start = step.on ? what : step.from ? `${Math.round(step.from[0])},${Math.round(step.from[1])}` : doing.THE_PAGE;
      const toCtrl = step.toOn !== undefined ? aimed(controls, { on: step.toOn }) : undefined;
      const dest = step.toOn !== undefined ? (toCtrl ? called(toCtrl) : nameless(step.toOn, fixes ?? {})) : step.to;
      return doing.drag(start, dest, step.value);
    }
    case 'zoom': {
      const where = step.on ? what : step.at ? `${Math.round(step.at[0])},${Math.round(step.at[1])}` : doing.THE_PAGE;
      return doing.zoom(step.direction || (step.scale < 1 ? 'out' : 'in'), where);
    }
    case 'wait':
      return doing.WAIT;
    case 'tell':
      return doing.tell(step.text);
    default:
      return doing.DONE;
  }
}

Object.assign(told, { checkLease: checkProgressLease, canRenew: canRenewProgressLease, planWithPrefetch });

export function unsaid({ past, asSaid, written }, controls) {
  const heard = new Set(bare(`${asSaid} ${written}`).split(' ').filter(Boolean));
  const isHeard = (word) => heard.has(word);
  const isMade = (words) =>
    past.some(({ said, held }) => !held && said.startsWith(`type "${words}" into `)) && !bare(words).split(' ').every(isHeard);
  return controls
    .filter(({ kind }) => kind === 'text field')
    .map((field) => ({ words: contentOf(field), name: field.name }))
    .filter(({ words }) => bare(words) && isMade(words));
}
