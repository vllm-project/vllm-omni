// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const empty = Object.freeze([]);
const singleton = n => Number.isFinite(n) ? Object.freeze([n]) : empty;
const digit = ch => ch >= '0' && ch <= '9';
const space = ch => ch === ' ' || ch === '\u00a0' || ch === '\u202f' || ch === '\u2009';
const decimalMark = ch => ch === '.' || ch === ',' || ch === '٫';

function canonicalChar(ch) {
  const cp = ch.codePointAt(0);
  for (const zero of [0x30, 0x660, 0x6f0, 0x966, 0x9e6, 0xe50, 0xff10]) {
    if (cp >= zero && cp <= zero + 9) return String(cp - zero);
  }
  if (space(ch)) return ' ';
  if (ch === '．') return '.';
  if (ch === '’') return "'";
  return ch;
}

// Keep everything between the first and last digits. Invalid interior characters
// must invalidate the whole value, even when both sides look like numbers.
function numericSpan(raw) {
  let text = '', first = -1, end = -1, sign = 0;
  for (const input of raw.trim()) {
    const ch = canonicalChar(input);
    if (digit(ch)) {
      if (first < 0) first = text.length;
      end = text.length + 1;
    } else if ('-−－+＋'.includes(ch)) {
      if (sign || first >= 0) return null;
      sign = '-−－'.includes(ch) ? -1 : 1;
    }
    text += ch;
  }
  if (first < 0) return null;
  let prefix = text.slice(0, first), core = text.slice(first, end);
  if (decimalMark(prefix.at(-1))) {
    core = '0' + prefix.at(-1) + core;
    prefix = prefix.slice(0, -1);
  }
  const left = prefix.trimEnd().at(-1), right = text.slice(end).trimStart()[0];
  if (decimalMark(left) || decimalMark(right) || left === '٬' || right === '٬') return null;
  return { core, sign: sign || 1 };
}

function readNumber(core, sign, decimal) {
  const cut = decimal ? core.indexOf(decimal) : -1;
  const integer = cut < 0 ? core : core.slice(0, cut);
  const fraction = cut < 0 ? '' : core.slice(cut + 1);
  for (const ch of fraction) if (!digit(ch)) return NaN;

  let digits = '', group = '', width = 0;
  for (const ch of integer) {
    if (digit(ch)) {
      digits += ch;
      width++;
      continue;
    }
    if (!".,٬ '".includes(ch) || (group && group !== ch)) return NaN;
    if (group ? width !== 3 : width < 1 || width > 3) return NaN;
    group = ch;
    width = 0;
  }
  if (!width || (group && width !== 3)) return NaN;
  return sign * Number(fraction ? digits + '.' + fraction : digits);
}

export function plausibleNumbersOf(raw, meta = {}) {
  if (Number.isFinite(meta?.valueAsNumber)) return singleton(meta.valueAsNumber);
  if (typeof raw === 'number') return singleton(raw);
  if (typeof raw !== 'string') return empty;
  const span = numericSpan(raw);
  if (!span) return empty;
  const { core, sign } = span;
  const parse = mark => readNumber(core, sign, mark);
  const specified = meta?.decimalSeparator;
  if (specified === '.' || specified === ',') return singleton(parse(specified));
  if (core.includes('٫')) return singleton(parse('٫'));

  const dot = core.lastIndexOf('.'), comma = core.lastIndexOf(',');
  if (dot >= 0 && comma >= 0) return singleton(parse(dot > comma ? '.' : ','));
  const pos = Math.max(dot, comma), mark = core[pos];
  if (pos < 0 || core.indexOf(mark) !== pos) return singleton(parse(''));

  const decimal = parse(mark);
  if (pos <= 3 && core[0] !== '0' && core.length - pos === 4) {
    const grouped = parse('');
    if (Number.isFinite(grouped) && grouped !== decimal) {
      return Object.freeze([decimal, grouped].sort((a, b) => a - b));
    }
  }
  return singleton(decimal);
}

function compare(v, bound, operator) {
  const equal = Math.abs(v - bound) <= 1e-9;
  switch (operator) {
    case 'eq': return equal;
    case 'neq': return !equal;
    case 'lt': return !equal && v < bound;
    case 'lte': return equal || v < bound;
    case 'gt': return !equal && v > bound;
    case 'gte': return equal || v > bound;
    default: return null;
  }
}

export function evaluatePlausibleCap(raw, cap, operator = 'lte', meta = {}) {
  const possible = plausibleNumbersOf(raw, meta), limits = plausibleNumbersOf(cap);
  if (!possible.length || limits.length !== 1) return 'hold';
  const results = possible.map(n => compare(n, limits[0], operator));
  if (results.every(v => v === true)) return 'allow';
  if (results.every(v => v === false)) return 'reject';
  return 'hold';
}

function searchText(value) {
  let text = '', gap = false;
  for (const ch of String(value ?? '').toLowerCase().normalize('NFD')) {
    const n = ch.codePointAt(0);
    if (n >= 0x0300 && n <= 0x036f || n >= 0x1ab0 && n <= 0x1aff ||
        n >= 0x1dc0 && n <= 0x1dff || n >= 0x20d0 && n <= 0x20ff ||
        n >= 0xfe20 && n <= 0xfe2f) continue;
    if (!ch.trim() || ch === '\u0085') {
      gap = text.length > 0;
    } else {
      if (gap) text += ' ';
      text += ch;
      gap = false;
    }
  }
  return text;
}

function result(ok) {
  const verdict = ok == null ? 'uncertain' : ok ? 'match' : 'mismatch';
  return Object.freeze({ verdict, ok: ok === true });
}

function state(value) {
  if (value === true || value === 'true') return true;
  if (value === false || value === 'false') return false;
  return null;
}

export function evaluateFieldComparison(actual, expected, options = {}) {
  const { kind = 'text', operator = 'eq', checked = false, byteExact = false, numMeta = null } = options;
  const literal = value => byteExact === true ? String(value ?? '') : String(value ?? '').normalize('NFC').trim();
  const equality = match => operator === 'eq' ? match : operator === 'neq' ? !match : null;

  if (kind === 'boolean' || kind === 'option' || kind === 'selected') {
    const supplied = Object.hasOwn(options, 'checked');
    const current = supplied ? state(checked) : state(actual) ?? false;
    const wanted = state(expected);
    if (wanted != null) return result(current != null && equality(current === wanted) === true);
    if (kind === 'boolean' || (supplied && current !== true)) return result(false);
    return result(equality(literal(actual) === literal(expected)) === true);
  }
  if (kind === 'number' || typeof expected === 'number' || ['lt', 'lte', 'gt', 'gte'].includes(operator)) {
    const verdict = evaluatePlausibleCap(actual, expected, operator, numMeta);
    return result(verdict === 'hold' ? null : verdict === 'allow');
  }
  if (operator === 'contains') return result(searchText(actual).includes(searchText(expected)));
  return result(equality(literal(actual) === literal(expected)));
}

export function compareFieldValues(actual, expected, opts = {}) {
  return evaluateFieldComparison(actual, expected, opts).ok;
}

export function parseStructuredQuantity(rawUtterance = '', requirements = [], structuredRefs = []) {
  if (!Array.isArray(structuredRefs) || structuredRefs.length !== 1) return 1;
  const ref = structuredRefs[0];
  return ref?.quantitySource === 'explicit_structured' && Number.isInteger(ref.quantity) && ref.quantity >= 1
    ? ref.quantity : 1;
}
