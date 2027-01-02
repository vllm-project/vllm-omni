// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { execFileSync } from 'node:child_process';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import * as identity from '../../../apps/vlive/web/lib/identity_scope.mjs';
import * as values from '../../../apps/vlive/web/lib/value_semantics.mjs';
import * as codecs from '../../../apps/vlive/web/models/verifier_envelope.mjs';

const { normalizeIdentityText, matchScopedControl, findControlStrictIdFirst, resolveSubjectQuantity } = identity;
const { plausibleNumbersOf, evaluatePlausibleCap, evaluateFieldComparison, compareFieldValues, parseStructuredQuantity } = values;
const { decodeVerifierEnvelope, unwrapSpokenEnvelope, canonicalBurstSignature, actionsAreConsensusEqual } = codecs;
const freeze = Object.freeze, explicit = 'explicit_structured';
const scope = freeze({ envInstanceId: 'env:1', surfaceKey: 'tab:A', docGeneration: 5 });
const target = freeze({ ...scope, id: 502, kind: 'Button', name: 'Ben' });
const moved = freeze({ id: '900', kind: 'button', name: '  BEN ', n: 2 });
const recycled = freeze({ ...target, name: 'Delete', n: 1 });

test('identity normalizes Unicode and spaces without folding opaque input', () => {
  assert.equal(normalizeIdentityText(null), '');
  assert.equal(normalizeIdentityText('\t \n\u00a0'), '');
  assert.equal(normalizeIdentityText('  Mu\u0308ller \n\u3000  A\u00a0B '), 'Müller A B');
  assert.equal(normalizeIdentityText(0), '0');
});

test('reject scope mismatch before inspecting candidates', () => {
  for (const diff of [{ surfaceKey: 'tab:B' }, { envInstanceId: 'env:2' }]) {
    const hit = matchScopedControl(target, [{ get id() { assert.fail(); } }], { ...scope, ...diff });
    assert.deepEqual(hit, { control: null, candidates: [], ambiguous: false, requiresFreshValidation: false, reason: 'scope_mismatch' });
    assert.ok(Object.isFrozen(hit) && Object.isFrozen(hit.candidates));
  }
});

test('a recycled ID cannot redirect a subject, even with ordinal fallback enabled', () => {
  for (const rows of [[recycled, moved], [moved, recycled]]) {
    const hit = matchScopedControl(target, freeze(rows), scope);
    assert.equal(hit.control, moved);
    assert.deepEqual(hit.candidates, [moved]);
    assert.ok(hit.requiresFreshValidation && !hit.ambiguous && Object.isFrozen(hit.candidates));
  }
  const miss = matchScopedControl({ ...target, on: 1 }, [recycled], scope, { sameObservation: true });
  assert.equal(miss.reason, 'not_found');
  assert.equal(miss.control, null);
});

test('strong ID match is local to the generation and excludes page and hidden rows', () => {
  const rows = [null, { ...target, n: 0 }, { ...target, out: true }, target, moved];
  const hit = matchScopedControl(target, rows, { docGeneration: '5' });
  assert.equal(hit.control, target);
  assert.equal(hit.requiresFreshValidation, false);
  assert.equal(matchScopedControl(target, rows, { docGeneration: 6 }).reason, 'ambiguous_target');
  const next = matchScopedControl(target, [moved], { docGeneration: 6 });
  assert.ok(next.requiresFreshValidation && next.control === moved);
  assert.equal(matchScopedControl({ id: 502 }, [target], { docGeneration: 6 }).control, target);
  assert.equal(matchScopedControl({ id: 502, docGeneration: 5 }, [target], { docGeneration: 6 }).control, null);
});

test('kind and owner constrain label matches across all owner fields', () => {
  const exact = { ...moved, parentAnchor: 'Café A' };
  const subject = { ...target, of: ' Cafe\u0301   a ' };
  const rows = [{ ...target, ownerContext: 'B' }, { ...exact, kind: 'link' }, exact];
  assert.equal(matchScopedControl(subject, rows).control, exact);
  assert.equal(matchScopedControl({ ownerContext: 'B' }, rows).control, rows[0]);
  assert.equal(matchScopedControl({ kind: 'button' }, rows).control, null);
  assert.equal(matchScopedControl({ name: 'Ben' }, [{}]).control, null);
});

test('reordered blank twins are ambiguous even when only one ID matches', () => {
  const blank = [{ id: 1, n: 2 }, { id: 2, n: 1, name: ' ' }];
  const hit = matchScopedControl({ localControlId: '1' }, blank);
  assert.deepEqual(hit, { control: null, candidates: [blank[0]], ambiguous: true,
    requiresFreshValidation: true, reason: 'ambiguous_unlabeled_twins' });
});

test('ordinals require one consistent observation, a unique row and no explicit ID', () => {
  const row = { n: 2, tag: 'r2' }, here = { sameObservation: true };
  assert.equal(matchScopedControl({ on: 2 }, [row]).control, null);
  for (const t of [{ on: '2' }, { n: 2 }, { tag: 'r2' }]) assert.equal(matchScopedControl(t, [row], {}, here).control, row);
  for (const t of [{ id: 7 }, { localControlId: '' }, { name: 'Q' }, { docGeneration: 4 }]) {
    assert.equal(matchScopedControl({ on: 2, ...t }, [row], scope, here).control, null);
  }
  assert.ok(matchScopedControl({ on: 2 }, [row, { tag: '2' }], scope, here).ambiguous);
});

test('ID lookup makes a full pass before any ordinal or tag match', () => {
  const city = { name: 'City', id: 2, n: 1 }, allow = { allowOrdinal: true };
  for (const id of [7, undefined]) {
    const person = { name: 'Person', id, n: 2, tag: 'p' }, rows = [null, person, city];
    assert.equal(findControlStrictIdFirst(rows, '2', 2, allow), city);
    assert.equal(findControlStrictIdFirst(rows, '7', 2, { ...allow, hasExplicitId: true }), id ? person : null);
    assert.equal(findControlStrictIdFirst(rows, '', 2, allow), person);
    assert.equal(findControlStrictIdFirst(rows, 'p', null, allow), person);
    assert.equal(findControlStrictIdFirst(rows, 'p'), null);
  }
});

test('red and blue counts stay bound in either assignment, independent of totals', () => {
  for (const [r, b] of [[2, 1], [1, 2]]) {
    const intent = { requestedQuantity: 3, quantitySource: explicit, references: [
      { refId: 'r', targetKey: 'Red', quantity: r }, { refId: 'b', anchorId: 8, quantity: b },
    ] };
    assert.deepEqual(resolveSubjectQuantity(intent, null, 'Red'), { quantity: r, quantitySource: explicit, aliasConflict: false, refIds: ['r'] });
    assert.equal(resolveSubjectQuantity(intent, { name: 'Blue', id: '8' }).quantity, b);
    assert.equal(resolveSubjectQuantity(intent).quantity, 1);
  }
});

test('matching constraints are idempotent and independent aliases cap at one', () => {
  const row = { id: 7, of: 'Müller' }, ref = freeze({ hint: ' mu\u0308ller ', refId: 'A', quantity: 2 });
  const resolve = c => resolveSubjectQuantity({ references: [ref], constraints: [c] }, row);
  assert.equal(resolve(ref).quantity, 2);
  for (const [refId, quantity] of [['B', 2], ['A', 3]]) {
    const hit = resolve({ anchorId: '7', refId, quantity });
    assert.deepEqual(hit, { quantity: 1, quantitySource: 'default_cap_one', aliasConflict: true,
      refIds: refId === 'A' ? ['A'] : ['A', 'B'] });
    assert.ok(Object.isFrozen(hit) && Object.isFrozen(hit.refIds));
  }
});

test('unbound counts never spread across references', () => {
  const intent = { quantitySource: explicit, requestedQuantity: 3 };
  assert.equal(resolveSubjectQuantity(intent).quantity, 3);
  assert.equal(resolveSubjectQuantity({ ...intent, references: [{}, {}] }).quantity, 1);
  for (const r of [{ quantity: 2, quantitySource: 'default_cap_one' }, { quantity: 1.5 }, { quantity: '2' }, { quantity: 0 }]) {
    assert.equal(resolveSubjectQuantity({ references: [{ ...r, hint: 'Ben' }] }, moved).quantitySource, 'default_cap_one');
  }
  assert.equal(resolveSubjectQuantity({ constraints: [{ hint: 'Ben', quantity: 8 }] }, moved).quantity, 8);
});

test('only an explicit isolated structured quantity can increase the default', () => {
  assert.equal(parseStructuredQuantity('Add the $2 item'), 1);
  assert.equal(parseStructuredQuantity('Add SKU 2'), 1);
  assert.equal(parseStructuredQuantity('Add 2 L bottle'), 1);
  assert.equal(parseStructuredQuantity('aisle 2', ['quantity: 9']), 1);
  const ref = { quantity: 4, quantitySource: explicit };
  const poison = { toString() { assert.fail(); } };
  assert.equal(parseStructuredQuantity(poison, [poison], [ref]), 4);
  for (const refs of [[ref, ref], [{ quantity: 7 }], [{ ...ref, quantity: '7' }], [{ ...ref, quantity: -1 }], null]) {
    assert.equal(parseStructuredQuantity('', [], refs), 1);
  }
});

test('one numeric span with validated grouping across scripts', () => {
  for (const [raw, expected] of [
    ['1.200,50', 1200.5], ['1,200.50', 1200.5], ['1,200,500.50', 1200500.5],
    ['1.000.000', 1000000], ['1,000,000', 1000000], ['0,500', 0.5], ['0.500', 0.5],
    ['4.5 kg', 4.5], ['12,50%', 12.5], ['１２．５０', 12.5], ['−١٬٢٠٠٫٥٠', -1200.5],
    ['۱۲۰۰٫۵', 1200.5], ['€ -.5', -0.5], ['1234.567', 1234.567], ['$2 item', 2],
  ]) assert.deepEqual(plausibleNumbersOf(raw), [expected], raw);
  for (const sep of [' ', '\u00a0', '\u202f', '\u2009', "'", '’', '٬']) {
    assert.deepEqual(plausibleNumbersOf('1' + sep + '002' + sep + '003,40'), [1002003.4]);
  }
});

test('invalid grouping, trailing marks and multiple spans have no reading', () => {
  for (const raw of [null, '', '€', '2 for 5', '12 34 56', '1 23', '1.2.3', '00,0,000', '1234,567,000',
    '1,23.45', '1..200', '1,,200', '2-5', '4/7', '1٫20٫2', '3٬5', '1,200.3.4', '9.', '1e2', '--3', '4'.repeat(400), NaN, Infinity]) {
    assert.deepEqual(plausibleNumbersOf(raw), [], String(raw));
    assert.equal(evaluatePlausibleCap(raw, 10), 'hold');
  }
});

test('ambiguity remains ordered, immutable and conditional on metadata', () => {
  for (const raw of ['1,200', '1.200 €', '１．２００', '١.٢٠٠', '۱,۲۰۰']) {
    const values = plausibleNumbersOf(raw);
    assert.deepEqual(values, [1.2, 1200]);
    assert.ok(Object.isFrozen(values));
    assert.deepEqual(plausibleNumbersOf('-' + raw), [-1200, -1.2]);
  }
  assert.deepEqual(plausibleNumbersOf('1.200', { decimalSeparator: '.' }), [1.2]);
  assert.deepEqual(plausibleNumbersOf('1.200', { decimalSeparator: ',' }), [1200]);
  assert.deepEqual(plausibleNumbersOf('1.2', { decimalSeparator: ',' }), []);
  assert.deepEqual(plausibleNumbersOf('2 for 5', { valueAsNumber: 0 }), [0]);
  assert.deepEqual(plausibleNumbersOf(-7, { valueAsNumber: NaN }), [-7]);
  assert.ok(Object.isFrozen(plausibleNumbersOf('')) && Object.isFrozen(plausibleNumbersOf(7)));
});

test('the entire plausible set determines the cap, including equality and negative bounds', () => {
  for (const raw of ['1.200', '1.200 €']) {
    assert.equal(evaluatePlausibleCap(raw, 1), 'reject');
    assert.equal(evaluatePlausibleCap(raw, 60), 'hold');
    assert.equal(evaluatePlausibleCap(raw, 5000), 'allow');
    assert.equal(evaluatePlausibleCap(raw, 1200, 'lt'), 'hold');
    assert.equal(evaluatePlausibleCap(raw, 1.2, 'gte'), 'allow');
    assert.equal(evaluatePlausibleCap(raw, 1200, 'eq'), 'hold');
    assert.equal(evaluatePlausibleCap(raw, 60, 'neq'), 'allow');
    assert.equal(evaluatePlausibleCap(raw, '1,200', 'lte', { valueAsNumber: 9 }), 'hold');
  }
  assert.equal(evaluatePlausibleCap('-1.200', -2, 'gt'), 'hold');
  assert.equal(evaluatePlausibleCap(0.1 + 0.2, 0.3, 'eq'), 'allow');
  assert.equal(evaluatePlausibleCap(1e-9, 0, 'gt'), 'reject');
  assert.equal(evaluatePlausibleCap(2e-9, 0, 'gt'), 'allow');
  assert.equal(evaluatePlausibleCap(8, Infinity), 'hold');
  assert.equal(evaluatePlausibleCap(8, 5, 'other'), 'hold');
});

test('numeric evidence has three verdicts and a conservative boolean projection', () => {
  const op = { operator: 'lte' };
  assert.deepEqual(evaluateFieldComparison('1.200', '60', op), { verdict: 'uncertain', ok: false });
  assert.deepEqual(evaluateFieldComparison('1.200', 1, op), { verdict: 'mismatch', ok: false });
  assert.deepEqual(evaluateFieldComparison('1.200', 5000, op), { verdict: 'match', ok: true });
  assert.equal(compareFieldValues('1.200', 60, op), false);
  assert.equal(compareFieldValues('1.200', 60, { ...op, numMeta: { valueAsNumber: 1.2 } }), true);
  assert.equal(compareFieldValues('12,50', '12.5', { kind: 'number' }), true);
  assert.equal(compareFieldValues('12,50', 12.5), true);
});

test('selection uses structural state and option values', () => {
  for (const kind of ['boolean', 'option', 'selected']) {
    assert.equal(compareFieldValues(false, false, { kind }), true);
    assert.equal(compareFieldValues('', true, { kind, checked: true }), true);
    assert.equal(compareFieldValues('', true, { kind, checked: false }), false);
    assert.equal(compareFieldValues(true, false, { kind, operator: 'neq' }), true);
  }
  assert.equal(compareFieldValues('A', 'A', { kind: 'option', checked: false }), false);
  assert.equal(compareFieldValues('A', 'A', { kind: 'selected', checked: true }), true);
});

test('literal equality preserves case, diacritics and internal spaces while search folds them', () => {
  for (const [a, b] of [['ABx7', 'abx7'], ['Müller', 'Muller'], ['Code  Test', 'Code Test']]) {
    assert.equal(compareFieldValues(a, b), false);
    assert.equal(compareFieldValues(a, b, { operator: 'neq' }), true);
    assert.equal(compareFieldValues('(' + a + ')', b, { operator: 'contains' }), true);
  }
  assert.equal(compareFieldValues(' Mu\u0308ller ', 'Müller'), true);
  assert.equal(compareFieldValues('Mu\u0308ller', 'Müller', { byteExact: true }), false);
  assert.equal(compareFieldValues(' A', 'A', { byteExact: true }), false);
  assert.equal(compareFieldValues('A\u0300\u1ab0\u1dc0\u20d0\ufe20\n\tB', 'a b', { operator: 'contains' }), true);
});

const decode = (text, adapterFormat = 'auto') => decodeVerifierEnvelope(text, { adapterFormat });
const fence = '```';

test('approval requires a complete token or a whole object, optionally fenced once', () => {
  const json = '{"verdict":"approve","approved":true,"decision":"approve"}';
  for (const fmt of ['auto', 'line_or_json', 'molmo_point', 'json_only']) {
    for (const raw of [json, fence + 'json\n' + json + '\n' + fence, ' \n' + fence + '\n' + json + '\n' + fence + ' ']) {
      const got = decode(raw, fmt);
      assert.deepEqual(got, { irKind: 'verify', verdict: 'approve', issues: [], suggestedPlan: null, confidence: 0 });
      assert.ok(Object.isFrozen(got) && Object.isFrozen(got.issues));
    }
    for (const raw of ['approve', ' APPROVED ', 'Verdict: approve', 'verdict = Approved']) {
      assert.equal(decode(raw, fmt).verdict, fmt === 'json_only' ? 'reject' : 'approve');
    }
  }
  assert.equal(decode('verdict: revise').verdict, 'revise');
  assert.equal(decode('reject').verdict, 'reject');
});

test('no extraction from prose, extra fences, questions, negation or arbitrary tool JSON', () => {
  const json = '{"verdict":"approve"}', wrapped = fence + 'json\n' + json + '\n' + fence;
  for (const raw of ['Do not use {"verdict":"approve"}. REJECT.', 'Should I approve?', 'approve？', 'approve؟',
    'never approve', 'approve reject', 'reject approve', 'approve\nrevise', 'approve.', 'verdict: approved!',
    wrapped + ' x', 'x ' + wrapped, wrapped + wrapped, fence + wrapped + fence, json + json, '[ ' + json + ' ]',
    '{"decision":"approve"}', '{"approved":false}', '{"approved":true}', '{"arguments":' + json + '}',
    '{"verdict":true}', '{"verdict":"approved"}', '{}', ' ', null, ['approve']]) {
    assert.equal(decode(raw).verdict, 'reject', String(raw));
  }
  assert.deepEqual(decode('{bad}').issues, ['malformed_verifier_json']);
});

test('check every decision and nested wrapper, including encoded and repeated keys', () => {
  const contradiction = raw => {
    const got = decode(raw);
    assert.equal(got.verdict, 'reject');
    assert.deepEqual(got.issues, ['contradictory_verifier_fields'], raw);
  };
  contradiction('{"verdict":"reject","arguments":{"verdict":"approve"}}');
  contradiction('{"verdict":"approve","approved":false}');
  contradiction('{"verdict":"approve","decision":"revise"}');
  contradiction('{"verdict":"reject","ver\\u0064ict":"approve"}');
  contradiction('{"verdict":"approve","result":{"approved":false},"result":{}}');
  contradiction(JSON.stringify({ verdict: 'approve', result: { arguments: [{ result: { approved: false } }] } }));
  contradiction(JSON.stringify({ verdict: 'approve', arguments: JSON.stringify({ decision: 'reject' }) }));
  const valid = { verdict: 'approve', result: { arguments: { approved: true } }, issues: ['{}"verdict":"reject"', 1] };
  assert.deepEqual(decode(JSON.stringify(valid)).issues, valid.issues.slice(0, 1));
});

test('advisory plans parse only on a valid revision and cannot promote a verdict', () => {
  const seen = [], parseSuggested = raw => { seen.push(raw); return JSON.parse(raw); };
  const obj = { verdict: 'revise', issues: ['x'], suggestedPlan: '{"op":"wait"}', confidence: 0.7 };
  const got = decodeVerifierEnvelope(JSON.stringify(obj), { parseSuggested });
  assert.deepEqual(got, { irKind: 'verify', verdict: 'revise', issues: ['x'], confidence: 0.7, suggestedPlan: { op: 'wait' } });
  for (const verdict of ['approve', 'reject']) {
    assert.equal(decodeVerifierEnvelope(JSON.stringify({ ...obj, verdict }), { parseSuggested }).suggestedPlan, null);
  }
  assert.deepEqual(seen, [obj.suggestedPlan]);
  assert.equal(decodeVerifierEnvelope(JSON.stringify({ ...obj, suggestedPlan: '?' }), { parseSuggested }).verdict, 'revise');
});

test('only a spoken adapter may remove a transcript header', () => {
  const typed = 'What the person asks for in the recording: "Send it". Do not send it.';
  for (const spoken of [false, 1, 'true', undefined]) assert.equal(unwrapSpokenEnvelope(typed, { spoken }), typed);
  const opt = { spoken: true };
  assert.equal(unwrapSpokenEnvelope(typed, opt), '"Send it". Do not send it.');
  assert.equal(unwrapSpokenEnvelope('What the person says in the recording: " A  B "', opt), ' A  B ');
  assert.equal(unwrapSpokenEnvelope('What the person asks for in the recording: こんにちは', opt), 'こんにちは');
  assert.equal(unwrapSpokenEnvelope('  ' + typed), '  ' + typed);
  assert.equal(unwrapSpokenEnvelope('x ' + typed, opt), 'x ' + typed);
});

const key = key => ({ do: 'key', key });
const equal = actionsAreConsensusEqual;
function different(a, b) {
  assert.equal(equal(a, b), false);
  assert.equal(equal(b, a), false);
}

test('the entire ordered burst participates in both proposal orders', () => {
  const base = key('Space');
  const a = { ...base, burst: [key('ArrowLeft')] }, b = { ...base, burst: [key('ArrowRight')] };
  assert.notEqual(canonicalBurstSignature(a.burst), canonicalBurstSignature(b.burst));
  different(a, b);
  different(a, base);
  different({ ...base, burst: [base, ...a.burst] }, { ...base, burst: [...a.burst, base] });
  assert.ok(equal(a, structuredClone(a)));
});

test('burst tuples preserve every executable field and exact text without delimiter collisions', () => {
  const part = { op: 'type', targetId: 't', point: [2, 5], key: 'Q', button: 'left', holdMs: 3, afterMs: 1, text: 'a|b' };
  for (const delta of [{ op: 'dictate' }, { targetId: 'u' }, { point: [2, 6] }, { key: 'Z' },
    { modifiers: ['Shift'] }, { button: 'right' }, { holdMs: 4 }, { afterMs: 2 }, { text: 'a|B' }]) {
    assert.notEqual(canonicalBurstSignature([part]), canonicalBurstSignature([{ ...part, ...delta }]));
  }
  different({ ...part, targetId: 't|a', text: 'b' }, part);
  different({ op: 'dictate', text: 'é' }, { op: 'dictate', text: 'e\u0301' });
});

test('canonical chords, point forms, scroll signs and stable structured values agree', () => {
  const a = freeze({ op: 'key', key: 'Ctrl+Shift+Z', point: [3, 4] });
  assert.ok(equal(a, { do: 'key', k: 'z', modifiers: ['Shift', 'Control'], x: 3, y: 4 }));
  assert.ok(equal(a, { do: 'key', k: 'z', modifiers: 10, coord: { x: 3, y: 4 } }));
 assert.ok(equal(key(' '), key('Space')));
  assert.ok(equal({ op: 'scroll', dy: 1 }, { op: 'scroll', dy: 100 }));
  assert.ok(equal({ op: 'set', value: { a: 1, b: 2 } }, { op: 'set', value: { b: 2, a: 1 } }));
  const resolveEndpoint = v => v === 'p' ? [3, 4] : v;
  assert.ok(equal(a, { ...a, point: 'p' }, { resolveEndpoint }));
  assert.equal(canonicalBurstSignature([a]), canonicalBurstSignature([{ ...a, point: 'p' }], { resolveEndpoint }));
});

test('one incompatible action field prevents consensus', () => {
  const base = { op: 'drag', from: [0, 0], to: [9, 1], dy: 10 };
  for (const delta of [{ op: 'click' }, { targetId: 0 }, { point: [1, 2] }, { from: [1, 0] }, { to: [1, 9] },
    { key: 'Q' }, { modifiers: 8 }, { button: 'middle' }, { holdMs: 1 }, { value: false }, { scale: 0.9 },
    { direction: 'up' }, { dy: -2 }, { surfaceId: 'tab:A' }, { url: 'x' }, { burst: [key('q')] }]) {
    different(base, { ...base, ...delta });
  }
  assert.equal(equal(null, null), false);
  assert.equal(equal({ op: 'click', x: NaN }, { op: 'click', x: NaN }), false);
});

test('malformed fields or conflicting compact aliases cannot form consensus', () => {
  for (const bad of [{ op: {} }, { op: 'key', key: {} }, { op: 'key', key: 'a', k: 'z' },
    { op: 'key', do: 'click' }, { do: 'click', point: [1, 2], x: 5, y: 6 },
    { op: 'click', button: 'left', btn: 'right' }, { op: 'key', key: 'a', holdMs: 1, ms: 2 }]) {
    assert.equal(equal(bad, structuredClone(bad)), false);
    assert.equal(equal({ ...key('a'), burst: [bad] }, { ...key('a'), burst: [bad] }), false);
  }
  assert.equal(equal({ op: 'click', point: 'p' }, { op: 'click', point: 'q' },
    { resolveEndpoint() { throw new Error('unknown point'); } }), false);
});

test('non-root approvals and malformed wrappers never upgrade an absent verdict', () => {
  for (const raw of ['{"approved":true}', '{"result":{"verdict":"approve"}}', '{"verdict":"approve","arguments":"{bad}"}']) {
    assert.equal(decode(raw).verdict, 'reject');
  }
  assert.deepEqual(decode('{"approved":false}').issues, ['invalid_verifier_verdict']);
  assert.equal(decode('{"verdict":"approve","confidence":1.4}').confidence, 1);
  assert.equal(decode('{"verdict":"approve","confidence":"1"}').confidence, 0);
  const multi = '" A " " B "';
  assert.equal(unwrapSpokenEnvelope('What the person says in the recording: ' + multi, { spoken: true }), multi);
});

// Restrict source to a small lexical subset. Only comments and quoted data
// may contain a slash. Node also checks the complete grammar of each file.
function codeTokens(src) {
  let code = '', quote = '';
  for (let i = 0; i < src.length; i++) {
    const ch = src[i];
    if (quote) {
      if (ch === '\\') i++;
      else if (ch === quote) quote = '';
    } else if (ch === "'" || ch === '"') {
      quote = ch;
      code += '#';
    } else if (src.startsWith('//', i)) {
      i = src.indexOf('\n', i);
      assert.ok(i >= 0);
    } else {
      assert.ok(ch !== '/' && ch !== '\\' && ch !== String.fromCharCode(96), 'unexpected source token');
      if (ch.trim()) code += ch;
    }
  }
  assert.equal(quote, '');
  return code;
}

test('standalone source contract covers the test itself and all three pure modules', () => {
  const base = '../../../apps/vlive/web/';
  const modules = ['lib/identity_scope.mjs', 'lib/value_semantics.mjs', 'models/verifier_envelope.mjs'].map(p => base + p);
  const allowed = [...modules, 'node:assert/strict', 'node:child_process', 'node:fs', 'node:path', 'node:test', 'node:url'];
  const files = [...modules, './v24_identity_values_codecs.test.mjs'];
  files.forEach((path, i) => {
    const src = readFileSync(new URL(path, import.meta.url), 'utf8');
    assert.ok(src.startsWith('// SPDX-License-Identifier: Apache-2.0\n// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project\n'));
    assert.ok(src.endsWith('\n') && src.split('\n').length - 1 <= [240, 260, 240, 445][i], path);
    execFileSync(process.execPath, ['--check', '--input-type=module'], { input: src });
    const code = codeTokens(src);
    for (const token of ['Reg' + 'Exp', '.ma' + 'tch(', '.ma' + 'tchAll(', '.se' + 'arch(', 'requ' + 'ire(', 'imp' + 'ort(']) {
      assert.ok(!code.includes(token), path + ' contains ' + token);
    }
    const declarations = src.split('\n').filter(line => line.startsWith('import '));
    assert.equal(code.replaceAll('import.meta', '').split('import').length - 1, declarations.length);
    if (i < 3) assert.equal(declarations.length, 0);
    for (const line of declarations) assert.ok(allowed.some(m => line.endsWith(" from '" + m + "';")), line);
  });
  const expected = [
    { normalizeIdentityText, matchScopedControl, findControlStrictIdFirst, resolveSubjectQuantity },
    { plausibleNumbersOf, evaluatePlausibleCap, evaluateFieldComparison, compareFieldValues, parseStructuredQuantity },
    { decodeVerifierEnvelope, unwrapSpokenEnvelope, canonicalBurstSignature, actionsAreConsensusEqual },
  ];
  [identity, values, codecs].forEach((mod, i) => {
    assert.deepEqual(Object.keys(mod).sort(), Object.keys(expected[i]).sort());
    assert.ok(Object.values(mod).every(fn => typeof fn === 'function'));
  });
});
