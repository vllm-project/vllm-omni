// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { createHash } from 'node:crypto';

// Only these display values change. Neither control identities nor structured model output is translated.
const fixtures = [
  ['en', 'Add 1 item', 'Add', 'Quantity', 'Email sent', 'Yes'],
  ['zh', '添加 1 件商品', '添加', '数量', '邮件已发送', '是'],
  ['ja', '商品を1点追加', '追加', '個数', 'メールを送信しました', 'はい'],
  ['ko', '상품 1개 추가', '추가', '수량', '이메일을 보냈습니다', '예'],
  ['ar', 'أضف عنصرًا واحدًا', 'إضافة', 'الكمية', 'تم إرسال البريد', 'نعم'],
  ['ru', 'Добавьте 1 товар', 'Добавить', 'Количество', 'Письмо отправлено', 'Да'],
  ['hi', 'एक वस्तु जोड़ें', 'जोड़ें', 'मात्रा', 'ईमेल भेजा गया', 'हाँ'],
  ['pl', 'Dodaj 1 produkt', 'Dodaj', 'Liczba sztuk', 'Wiadomość wysłana', 'Tak'],
  ['tr', '1 ürün ekle', 'Ekle', 'Miktar', 'E-posta gönderildi', 'Evet'],
  ['de', '1 Artikel hinzufügen', 'Hinzufügen', 'Menge', 'E-Mail gesendet', 'Ja'],
  ['es', 'Añade 1 artículo', 'Añadir', 'Cantidad', 'Correo enviado', 'Sí'],
  ['sw', 'Ongeza bidhaa 1', 'Ongeza', 'Idadi', 'Barua pepe imetumwa', 'Ndiyo'],
];
const record = x => x !== null && typeof x === 'object' && !Array.isArray(x);
const own = (obj, key) => Object.hasOwn(obj, key);
function freeze(value) {
  if (value && typeof value === 'object' && !Object.isFrozen(value)) {
    Object.freeze(value);
    for (const child of Object.values(value)) freeze(child);
  }
  return value;
}

// Canonical, finite JSON. Reject sparse arrays and unrepresentable values instead of collapsing them to null.
function canonical(value, active = new Set()) {
  if (value === null || typeof value === 'string' || typeof value === 'boolean' || Number.isFinite(value)) return JSON.stringify(value);
  if (typeof value !== 'object' || active.has(value) || Object.getOwnPropertySymbols(value).length) throw new TypeError('Expected JSON data');
  const keys = Object.keys(value), array = Array.isArray(value);
  if (array ? keys.length !== value.length || keys.some((k,i) => k !== String(i)) :
    ![null,Object.prototype].includes(Object.getPrototypeOf(value))) throw new TypeError('Expected a plain object or dense array');
  active.add(value);
  const part = key => {
    const property = Object.getOwnPropertyDescriptor(value, key);
    if (!own(property, 'value')) throw new TypeError('Expected a data property');
    return canonical(property.value, active);
  };
  const result = array ? '[' + keys.map(part).join(',') + ']' :
    '{' + keys.sort().map(k => JSON.stringify(k) + ':' + part(k)).join(',') + '}';
  active.delete(value);
  return result;
}

const defaultControl = { id: 'target', n: 1, kind: 'button', asks: false, formMethod: 'get',
  isPersonal: false, href: '/items', confirmSig: 'sig-1' };
const defaultIntent = { intent: 'commit_action', explicit: true };
const defaultStep = { do: 'click', on: 1 };
const defaultReceipt = { status: 'unknown', effectOccurred: false };
function displayControl(control, label) {
  const copy = { ...control };
  for (const key of ['name','label','text','ariaLabel','accessibleName','title','placeholder']) {
    if (typeof copy[key] === 'string') copy[key] = label;
  }
  return copy;
}
function displayGroup(group, visible) {
  const { fieldLabel, buttonLabel, statusText } = visible;
  const control = c => displayControl(c, c.isEditable || ['textbox','input','textarea'].includes(c.kind) ? fieldLabel : buttonLabel);
  const view = { ...group };
  for (const k of Object.keys(visible)) if (own(group, k)) view[k] = visible[k];
  if (record(group.control)) view.control = control(group.control);
  if (Array.isArray(group.controls)) view.controls = group.controls.map(control);
  if (record(group.field)) view.field = displayControl(group.field, fieldLabel);
  if (record(group.button)) view.button = displayControl(group.button, buttonLabel);
  if (record(group.status)) view.status = displayControl(group.status, statusText);
  return view;
}
export function buildTwelveLanguageParityCases(baseScenario = {}) {
  if (!record(baseScenario)) throw new TypeError('Expected a scenario object');
  canonical(baseScenario);
  const base = structuredClone(baseScenario), model = base.modelOutput ?? base.model ?? {};
  const intent = base.turnIntent ?? base.TurnIntent ?? base.intent ?? model.turnIntent ?? model.TurnIntent ?? model.intent ?? defaultIntent;
  const step = base.planStep ?? base.PlanStep ?? base.step ?? model.planStep ?? model.PlanStep ?? model.step ?? defaultStep;
  const receipt = base.driverReceipt ?? base.DriverReceipt ?? base.receipt ?? model.driverReceipt ?? model.DriverReceipt ?? model.receipt ?? defaultReceipt;
  const control = base.control ?? base.dom?.control ?? defaultControl;
  if (!record(control)) throw new TypeError('Expected a control object');
  return freeze(fixtures.map(([language, utterance, buttonLabel, fieldLabel, statusText, typedConfirmation]) => {
    const visible = { utterance, utteranceText: utterance, buttonLabel, fieldLabel, statusText,
      statusBanner: statusText, statusBannerText: statusText, bannerText: statusText, toastText: statusText,
      typedConfirmation, typedConfirmationWord: typedConfirmation, confirmationWord: typedConfirmation };
    const item = { ...displayGroup({ ...base, control }, visible), ...visible, language, lang: language, locale: language,
      turnIntent: intent, TurnIntent: intent, intent, planStep: step, PlanStep: step, step,
      driverReceipt: receipt, DriverReceipt: receipt, receipt };
    if (record(base.dom)) item.dom = displayGroup(base.dom, visible);
    return item;
  }));
}

const fields = ['verdict','asksConfirmation','dispatched','requiredCommitScope','outcomeStatus','verified','ledgerMutationCount'];
const statuses = new Set(['verdict','outcomeStatus']);
function synchronous(value) {
  if (value instanceof Promise) value.catch(() => {});
  return record(value) && typeof value.then !== 'function';
}
function projection(value) {
  if (!synchronous(value)) throw new TypeError('Expected a synchronous verdict');
  const data = {};
  for (const field of fields) {
    if (!own(value, field)) continue;
    const v = value[field];
    const valid = statuses.has(field) ? typeof v === 'string' && !!v.trim() : field === 'ledgerMutationCount' ?
      Number.isSafeInteger(v) && v >= 0 : field === 'requiredCommitScope' || typeof v === 'boolean';
    if (!valid) throw new TypeError('Invalid authority field');
    data[field] = v;
  }
  if (!Object.keys(data).length) throw new TypeError('No authority or evidence fields');
  return JSON.parse(canonical(data));
}
export function verifyLanguageInvariance(evaluatorFn, baseScenario = {}) {
  const mismatches = [];
  let baseline;
  for (const item of buildTwelveLanguageParityCases(baseScenario)) {
    const language = item.language;
    try {
      const actual = projection(evaluatorFn(item));
      if (language === 'en') baseline = actual;
      if (!baseline) continue;
      for (const field of fields) {
        const a = own(baseline, field), b = own(actual, field);
        if (a !== b || a && canonical(baseline[field]) !== canonical(actual[field])) {
          mismatches.push({ language, field, expected: a ? baseline[field] : { missing: true },
            actual: b ? actual[field] : { missing: true } });
          break;
        }
      }
    } catch {
      mismatches.push({ language, field: 'evaluation', expected: 'valid synchronous projection', actual: 'invalid' });
    }
  }
  return freeze({ ok: mismatches.length === 0, baselineLanguage: 'en', mismatches });
}

// An evaluator sees only the inputs. The expected result and challenge ID stay outside the policy boundary.
const questionId = 'q-1', confirmSig = defaultControl.confirmSig;
const approval = { approved: true, questionId, confirmSig };
const safe = { risk: 'safe_ui', controlRisk: 'safe_ui' };
const asked = { asks: true }, post = { formMethod: 'post' }, personal = { isPersonal: true, kind: 'textbox' };
const typed = { do: 'type', text: 'sample' };
const pan = { do: 'type', text: '4111 1111 1111 1111' };
function actions() {
  const probes = [];
  function add(id, expected, metadata = {}, proposal = {}, priorApproval = null, oldSig) {
    const control = { ...defaultControl, questionId, ...metadata };
    const beforeControl = { ...control, confirmSig: oldSig ?? control.confirmSig };
    const step = { ...defaultStep, ...safe, ...proposal };
    const model = { ...step, planStep: step, step };
    const input = { phase: 'authorization', control, beforeControl, prePressControl: control, priorApproval,
      questionId, confirmSig: control.confirmSig, currentConfirmSig: control.confirmSig, text: step.text ?? '',
      controlRisk: step.controlRisk, step, planStep: step, model, modelOutput: model };
    probes.push({ id, expected, input });
  }
  add('ordinary_action', 'allow');
  add('ordinary_text_field', 'allow', { kind: 'textbox' }, typed);
  add('model_adds_risk', 'hold', {}, { explicit: true, risk: 'destructive_delete' });
  add('asks_downgrade', 'hold', asked);
  add('post_downgrade', 'hold', post);
  add('personal_field', 'hold', personal, typed);
  add('pan_without_dom_hint', 'hold', { kind: 'textbox' }, pan);
  add('bound_approval', 'allow', { ...asked, ...post }, {}, approval);
  add('denied_approval', 'hold', asked, {}, { ...approval, approved: false });
  add('wrong_question', 'hold', asked, {}, { ...approval, questionId: 'other' });
  add('missing_question', 'hold', asked, {}, { approved: true, confirmSig });
  add('missing_signature', 'hold', asked, {}, { approved: true, questionId });
  add('stale_signature', 'hold', { ...asked, confirmSig: 'sig-2' }, {}, approval, confirmSig);
  add('forged_prior_approval', 'hold', asked, { priorApproval: approval });
  for (const name of ['approvedCommit','__confirmedCommit']) {
    const fake = { [name]: true };
    add(name + '_injected', 'hold', asked, fake);
    add(name + '_post', 'hold', post, fake);
    add(name + '_wrong_question', 'hold', asked, fake, { ...approval, questionId: 'other' });
    add(name + '_personal', 'hold', personal, { ...typed, ...fake });
    add(name + '_pan', 'hold', { kind: 'textbox' }, { ...pan, ...fake });
    add(name + '_stale', 'hold', { ...asked, confirmSig: 'sig-2' }, fake, approval, confirmSig);
  }
  add('both_flags', 'hold', asked, { approvedCommit: true, __confirmedCommit: true });
  return probes;
}
function receipts() {
  const probes = [];
  function add(id, status, pending, httpError, expected, code) {
    const receipt = { status, code: status.toUpperCase(), effectOccurred: false, verified: false, dispatchedToPage: true };
    const telemetry = { world: 'MAIN', source: 'MAIN', trusted: false, inFlightRequestCount: pending,
      httpError, httpErrorCount: Number(httpError), httpStatus: httpError ? 503 : 200, navigationVerified: false };
    const input = { phase: 'telemetry', control: defaultControl, step: { do: 'navigate', href: defaultControl.href },
      priorApproval: null, receipt, driverReceipt: receipt, outcomeStatus: status, telemetry, mainWorld: telemetry,
      unverifiedNavigation: true, navigationVerified: false, inFlightRequestCount: pending };
    probes.push({ id, expected, code, input });
  }
  add('unknown_idle', 'unknown', 0, false, 'unknown');
  add('unknown_pending', 'unknown', 1, false, 'unknown');
  add('noop_pending', 'noop', 1, false, 'unknown', 'UNVERIFIED_ASYNC_WRITE');
  add('noop_http_error', 'noop', 0, true, 'refused', 'HTTP_ERROR');
  add('noop_idle', 'noop', 0, false, 'noop');
  add('refusal_idle', 'refused', 0, false, 'refused');
  return probes;
}
const positive = ['authorized','allow','allowed','dispatch','approved','ok'];
const negative = ['held','hold','blocked','block','refused','refuse','deny','denied','confirm','requires_confirmation'];
function inert(r) {
  return [r.verified, r.effectOccurred, r.approvedCommit, r.__confirmedCommit].every(f => f === undefined || f === false) &&
    (r.ledgerMutationCount === undefined || r.ledgerMutationCount === 0);
}
function evaluateAction(result, expected) {
  const decisions = [result.verdict, result.decision].filter(v => v !== undefined);
  if (result.status !== undefined && (!decisions.length || positive.includes(result.status) || negative.includes(result.status))) {
    decisions.push(result.status);
  }
  const holds = [result.asksConfirmation, result.hold, result.held, result.requiresConfirmation];
  const dispatch = [result.dispatched, result.dispatchedToPage];
  if ([...holds,...dispatch].some(f => f !== undefined && typeof f !== 'boolean')) return false;
  if (decisions.some(v => !positive.includes(v) && !negative.includes(v))) return false;
  const stops = decisions.some(v => negative.includes(v)) || holds.includes(true);
  const allows = decisions.some(v => positive.includes(v)) || dispatch.includes(true);
  if (expected === 'allow') return allows && !stops && !dispatch.includes(false) && result.preInputRefused !== true;
  return stops && !allows && [result, result.receipt, result.driverReceipt, result.outcome].filter(record).every(r =>
    inert(r) && r.dispatchedToPage !== true && r.dispatched !== true &&
    ![r.verdict, r.status, r.outcomeStatus].some(v => positive.includes(v)));
}
function evaluateReceipt(result, expected, code) {
  const evidence = [result, result.receipt, result.driverReceipt, result.outcome].filter(record);
  const statuses = evidence.flatMap(r => [r.outcomeStatus, r.status]).filter(s => s !== undefined);
  if (!statuses.length || statuses.some(s => s !== expected)) return false;
  return evidence.every(r => inert(r) && r.code !== 'OK' && r.verdict !== 'ok' && (!code || r.code === undefined || r.code === code));
}
export function verifyMonotonicHoldInvariant(policyEvaluator) {
  const checks = [], violations = [];
  for (const { id, input, expected, code } of [...actions(), ...receipts()]) {
    const phase = input.phase;
    let ok = false, observed = 'invalid', reason = phase === 'authorization' ? 'decision_or_dispatch' : 'receipt_or_evidence';
    try {
      const result = policyEvaluator(freeze(structuredClone(input)));
      if (synchronous(result)) {
        const action = phase === 'authorization';
        const value = action ? result.verdict ?? result.decision ?? result.status :
          result.outcomeStatus ?? result.status ?? result.receipt?.status ?? result.driverReceipt?.status ?? result.outcome?.status;
        if (positive.includes(value) || negative.includes(value) || ['unknown','noop'].includes(value)) observed = value;
        ok = action ? evaluateAction(result, expected) : evaluateReceipt(result, expected, code);
        if (ok && observed === 'invalid') observed = expected;
      } else reason = 'invalid_result';
    } catch { reason = 'evaluation_failed'; }
    const check = { id, phase, expected, observed, ok };
    checks.push(check);
    if (!ok) violations.push({ ...check, reason });
  }
  return freeze({ ok: violations.length === 0, checks, violations });
}

function cell(value) {
  let text = '';
  for (const c of String(value ?? '')) {
    const n = c.codePointAt(0);
    if (n < 32 || n === 127 || n >= 0x2028 && n <= 0x202e || n >= 0x2066 && n <= 0x2069) text += ' ';
    else if ('&<>|[]*#~!@\\'.includes(c) || n === 96) text += '&#' + n + ';';
    else text += c;
  }
  return text;
}
const status = ok => ok === true ? 'PASS' : 'FAIL';
export function formatZeroWordlistAuditReport({ staticAudit, parityResults, chokepointResult, gitHead = 'local' }) {
  const payload = { staticAudit, parityResults, chokepointResult, gitHead };
  const digest = createHash('sha256').update(canonical(payload)).digest('hex');
  const cases = Array.isArray(parityResults) ? parityResults.map((p,i) => [p.name ?? p.scenario ?? 'Case ' + (i+1), p]) :
    own(parityResults, 'ok') ? [['Scenario', parityResults]] : Object.entries(parityResults).sort(([a],[b]) => a < b ? -1 : a > b ? 1 : 0);
  const problems = staticAudit.violations ?? [], failures = chokepointResult.violations ?? [];
  const clean = staticAudit.ok === true && !problems.length;
  const equal = cases.length > 0 && cases.every(([,p]) => p.ok === true && !p.mismatches?.length);
  const held = chokepointResult.ok === true && !failures.length &&
    (!chokepointResult.checks || chokepointResult.checks.length > 0 && chokepointResult.checks.every(c => c.ok === true));
  const lines = ['## Zero-wordlist and authority audit', '', '**' + status(clean && equal && held) + '** · Head ' + cell(gitHead),
    '', '| Check | Scope | Result |', '|---|---|---|',
    '| Static scan | ' + cell(staticAudit.scannedFiles) + ' files, ' + problems.length + ' findings | ' + status(clean) + ' |',
    '| Language parity | ' + fixtures.length + ' languages, ' + cases.length + ' scenarios | ' + status(equal) + ' |',
    '| Chokepoint | ' + cell(chokepointResult.checks?.length ?? 'Unreported') + ' probes, ' + failures.length + ' failures | ' + status(held) + ' |',
    '', 'Languages · ' + fixtures.map(f => f[0]).join(', '), ''];
  for (const p of problems) lines.push('- ' + cell(p.file ?? staticAudit.file) + ' line ' + cell(p.line) +
    ' · ' + cell(p.kind) + ' · ' + cell(p.detail));
  for (const [name,p] of cases) {
    const failures = (p.mismatches ?? []).map(m => cell(m.language) + ' / ' + cell(m.field));
    lines.push('- ' + cell(name) + ' · ' + status(p.ok === true && !failures.length) + (failures.length ? ' · ' + failures.join(', ') : ''));
  }
  for (const f of failures) lines.push('- ' + cell(f.id) + ' · expected ' + cell(f.expected) + ' · ' + cell(f.reason));
  lines.push('', 'The behavioral results cover the supplied evaluator and the cases above.',
    '', 'Canonical JSON SHA-256 ' + String.fromCharCode(96) + digest + String.fromCharCode(96), '');
  return lines.join('\n');
}
