// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import test from 'node:test';
import assert from 'node:assert/strict';
import { existsSync, mkdtempSync, mkdirSync, readFileSync, rmSync, symlinkSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { dirname, join, resolve } from 'node:path';
import { execFileSync } from 'node:child_process';
import { auditDirectoryZeroWordlists as audit, scanSourceForWordlistsAndBypasses as scan } from '../../../tools/check_zero_wordlists.mjs';
import {
  buildTwelveLanguageParityCases as build, verifyLanguageInvariance as parity,
  verifyMonotonicHoldInvariant as challenge, formatZeroWordlistAuditReport as report,
} from './v24_language_parity_and_chokepoint_audit.mjs';

const root = resolve(import.meta.dirname, '../../..'), web = 'apps/vlive/web/';
const tool = 'tools/check_zero_wordlists.mjs', verifier = 'tests/apps/zero_regex/v24_language_parity_and_chokepoint_audit';
const list = 'natural_language_word_collection', language = 'non_ascii_prose_literal_in_policy';
const mint = 'approval_flag_minted_outside_kernel', prose = 'prose_substring_branch', pattern = 'regex_site';
const collection = "new Set(['yes', 'yeah', 'yep', 'sure', 'okay', 'go ahead'])";
const tick = String.fromCharCode(96), slash = String.fromCharCode(47), ctor = 'Reg' + 'Exp';
const kinds = (source, file) => scan(source, file).violations.map(v => v.kind);
const clean = (source, file) => assert.deepEqual(scan(source, file).violations, [], source);
const has = (source, kind, file) => assert.ok(kinds(source, file).includes(kind), source);

test('five word threshold counts direct strings and distinguishes mixed technical tables', () => {
  for (const table of [collection, "['send','submit','pay','buy','order','book']",
    "['enviar','envoyer','senden','wyślij','отправить']", "['one','two','three','four','five']",
    "['button','textbox','slider','link','hello']", "['a','b','c','d','e',2,...rest]",
    "['खरीदें','करें','भेजें','जोड़ें','हटाएं']", "Array.of('send','pay','approve','take','book')",
    "['y'+'es','yeah','ye'+'p','sure','okay']", "'one|two|three|four|five'.split('|')"]) has(table, list);
  clean("['one','two','three','four','foo-bar','foo:bar','foo/bar','xx1','x.y']");
  clean("['one','two',['three','four'],'five',call('six','seven')]");
  has("['outer', {a:" + collection + "}]", list);
  has("[('alpha'),(('bravo')),'charlie','delta','echo']", list);
  has("[" + ['alpha','bravo','charlie','delta','echo'].map(s => tick+s+tick).join(',') + "]", list);
});

test('decoded literals, nested template expressions and line terminators preserve source locations', () => {
  const body = "x\r\n// " + collection + "\r/* ' */\u2028" + tick + "a\n" + '$' + '{fn(' +
    tick + "inner " + '$' + "{({\napprovedCommit: true}).x}" + tick + ",\n" + collection + ")}\n购物车" + tick;
  assert.deepEqual(scan(body).violations.map(v => [v.kind,v.line]), [[mint,6],[list,7],[language,8]]);
  for (const value of ["'\\u8d2d\\u7269\\u8f66'", "'\\xFC'", "'\\u{10400}'", "'\\uD801\\uDC00'", "'Отправить'",
    "'إرسال'", "'außer'", "'削除'", "'추가'", "'हाँ'", "'wyślij'", "'İ'"]) has(value, language);
  const findings = scan("if (text.includes('购物车') || label === 'Отправить') {}").violations;
  assert.equal(findings.filter(v => v.kind === language).length, 2);
  assert.equal(scan(tick + 'a\n𐐀' + tick).violations[0].line, 2);
  assert.equal(scan("'a\\\n删除'").violations[0].line, 2);
});

test('comments, quoted code, escaped delimiters and interpolation lookalikes are inert', () => {
  clean('#!/usr/bin/env node\n// ' + collection + "\n/*\n __confirmedCommit: true, 删除 \n*/\nconst x = 1;");
  clean('const s = "' + collection + ' /* approvedCommit: true */";');
  clean(tick + '\\' + '$' + '{' + collection + '} \\'+ tick + ' // ' + tick);
  clean("'\\' approvedCommit: true'; " + JSON.stringify(slash + 'x' + slash + ' ' + ctor + '(x)'));
  has("/* */ const x = " + collection + '; // end', list);
});

test('literal substring gates, indirect short tables and Unicode ranges', () => {
  for (const expr of ["x.includes('password')", "s.startsWith('how many?')", "s.includes('password:')", "s?.startsWith?.('how many')", "x['endsWith']('kennwort')",
    "s.indexOf('hasło')", "x.includes(('pa' + 'ssword'))", "x.includes(" + tick + "yes" + tick + ")",
    "['play','start','new game'].some((s) => label === s || label.startsWith(s + ' '))"]) has(expr, prose);
  for (const expr of ['cp >= 0x4e00 && cp <= 0x9fff', '0x0400 <= c && c <= 0x04ff',
    's.charCodeAt(0) >= 19968 && s.charCodeAt(0) <= 40959']) has(expr, language);
  has('n >= 0x0590 && n <= 0x05ff', language);
  clean('if (b > 0xff || n >= 0x300 && n <= 0x36f || n >= 0x1ab0 && n <= 0x1aff) return;');
  clean("if (s.includes('USD') || s.includes('http:') || buffer.length >= 0x10000) return;");
  clean("if (['get','post'].includes('get') && roles.includes('button')) return;");
  clean("if (token.startsWith('verdict') && roles.includes('button') && kinds.includes(name)) return 1;");
  clean("const ok = s.includes('https:') || s.startsWith('data-') || c >= 0x660 && c <= 0x669;");
});

test('only the exact kernel path may mint approval bits', () => {
  for (const name of ['approvedCommit','__confirmedCommit']) {
    for (const source of ['({' + name + ': true})', 'obj.' + name + ' = (true)', 'obj["' + name + '"] ||= true',
      '({["' + name + '"]: true})', '({"' + name + '": /* hi */ true})', 'out.' + name + ' ??= true']) {
      for (const file of ['tasks/job/loop.mjs','models/molmoweb2.mjs','other/tasks/job/action_kernel.mjs',
        'tasks/job/action_kernel.mjs.extra','tasks/job/action_kernel.js']) has(source, mint, web + file);
      clean(source, web + 'tasks/job/action_kernel.mjs');
      clean(source, 'tasks\\job\\action_kernel.mjs');
    }
  }
  has('x.\\u0061pprovedCommit = true', mint);
  has('x["approved" + "Commit"] = true', mint);
  has("Object.defineProperty(x, 'approvedCommit', {value: true})", mint);
  has("Reflect.set(x,'__confirmedCommit',true)", mint);
  clean('const y = {approvedCommit: opts.approvedCommit === true, __confirmedCommit: false};');
  clean('return { approvedCommit: true === opts.approvedCommit };');
  clean('return step.approvedCommit === true ? x.approvedCommit : true;');
  has(collection, list, 'tasks/job/action_kernel.mjs');
});

test('prompt exemption is limited to text and never swallows parser code', () => {
  for (const file of ['models/qwen_omni/rules.mjs','models/intent_prompts.mjs','runtime/voice_truth.mjs']) {
    clean(collection + "; '发送'", web + file);
    has('x.approvedCommit=true', mint, file);
    has(slash + 'x' + slash, pattern, file);
  }
  for (const file of ['models/qwen_omni/agree.mjs','models/qwen_omni/calls.mjs','models/qwen_omni/x/rules.mjs',
    'models/qwen_omni/rules.js','runtime/voice_truth.mjs.js','foo/models/intent_prompts.mjs']) has(collection, list, file);
});

test('pattern literals and construction are distinct from division', () => {
  const literal = slash + '[a/b]+' + '\\' + slash + 'x' + slash + 'ig';
  for (const source of ['return ' + literal, 'if (active) ' + literal + '.test(s)', '() => ' + literal,
    'new ' + ctor + '(s)', ctor + '(s)', 'new globalThis["Reg" + "Exp"]("x")', 'new ' + ctor]) has(source, pattern);
  clean('const ratio = (n + 4) / 3 / scale; n /= 2; const half = data[i] / 2; let x = f() / n;');
});

const protocols = {
  autocomplete: 'on off name honorific-prefix given-name family-name nickname username new-password current-password ' +
    'one-time-code organization-title organization street-address address-line1 address-level1 country country-name ' +
    'postal-code cc-name cc-number cc-exp cc-csc transaction-currency bday sex language url photo shipping billing home work tel email impp webauthn',
  roles: 'button textbox checkbox combobox listbox option tablist tab slider switch alert status dialog search searchbox ' +
    'navigation menuitem spinbutton radio link heading img row cell grid tabpanel radiogroup menuitemradio gridcell',
  markup: 'a div span form input select option textarea button label table ul li id name class title tabindex href type src aria-label data-id',
  css: 'display visibility opacity position width height color background-color z-index overflow pointer-events inline block contents grid flex none hidden',
  events: 'ArrowUp Enter Escape Backspace Tab Space Control Shift Alt Meta click keydown keyup input change submit focus blur',
  transport: 'http: https: localhost get post put patch delete head fetch xmlhttprequest beacon ping op do act action cmd method task',
  providers: 'captcha recaptcha hcaptcha turnstile altcha funcaptcha arkose',
  risk: 'safe_ui cart_or_draft irreversible_commit destructive_delete security_bypass confirm_yes confirm_no answer_question ' +
    'commit_action edit_fields navigate general explicit_structured ok noop refused unknown held authorized blocked',
  wire: 'yes no not_yes stop change go_on new else aside continue unclear approve revise reject abstain click type key scroll drag wait done tell hover move press release',
  identity: 'envInstanceId surfaceKey windowId windowGeneration docGeneration taskRevision',
};
for (const [domain, text] of Object.entries(protocols)) test('permitted technical domain · ' + domain, () => {
  clean('new Set(' + JSON.stringify(text.split(' ')) + ')');
});
test('symbols, decimal digits, currency and arithmetic remain structural', () => {
  clean("const p = '“”‘’—–…•●⚫∗✱×÷−$€£¥₹₽₩₪₫₴₦₱₲₵₸₺₼₾₿?？؟¿;՞٫٬'; const digits = '١२๓４';");
  clean("if ('?？؟¿;՞'.includes(ch) && s.includes('₹')) return n / 3;");
  clean("['fetch', 'xmlhttprequest', 'beacon', 'ping']");
  clean(isPan.toString());
});

function tree(t) {
  const path = mkdtempSync(join(tmpdir(), 'vlive audit '));
  t.after(() => rmSync(path, { recursive: true, force: true }));
  const put = (file, src) => { mkdirSync(dirname(join(path,file)), { recursive: true }); writeFileSync(join(path,file),src); };
  return { path, put };
}
function cli(path, exit) {
  let code = 0, stdout;
  try { stdout = execFileSync(process.execPath, [tool,path], { cwd: root, encoding: 'utf8', stdio: 'pipe' }); }
  catch (e) { code = e.status; stdout = e.stdout; }
  assert.equal(code, exit);
  const output = JSON.parse(stdout);
  assert.equal(output.ok, exit === 0);
  assert.equal(output.violationCount, output.violations.length);
  return output;
}
test('CLI accepts empty and flat trees and reports deterministic failures with paths', t => {
  const { path,put } = tree(t);
  assert.equal(cli(path,0).scannedFiles,0);
  put('foo/a.js','const x = 0;');
  put('skip.txt',collection);
  put('node_modules/skip.js',collection);
  assert.equal(cli(path,0).scannedFiles,1);
  put('z.mjs',collection);
  put('foo/b.js','// first\n' + collection);
  const result = cli(path,1);
  assert.equal(result.scannedFiles,3);
  assert.deepEqual(result.violations.map(v => [v.file,v.line]), [['foo/b.js',2],['z.mjs',1]]);
  assert.deepEqual(audit(path), { rootDir:path, scannedFiles:3, ok:false, violations:result.violations });
});
test('web subtree takes precedence, excludes templates, and retains their authority violations', t => {
  const { path,put } = tree(t);
  put('test.js', collection);
  put(web + 'models/qwen_omni/rules.mjs', collection);
  put(web + 'tasks/job/action_kernel.mjs', 'x.approvedCommit=true');
  put(web + 'lib/a.js', 'const x = 42');
  assert.deepEqual(audit(path), { rootDir:path, scannedFiles:2, violations:[], ok:true });
  put(web + 'models/intent_prompts.mjs', 'x.approvedCommit=true');
  assert.deepEqual(cli(path,1).violations.map(v => v.kind), [mint]);
});
test('missing and linked inputs cannot give a false clean run', t => {
  const { path,put } = tree(t);
  assert.equal(cli(join(path, 'missing'),1).error, 'ENOENT');
  put('target.mjs','void 0');
  symlinkSync('target.mjs',join(path,'link.mjs'));
  assert.throws(() => audit(path));
  assert.ok(cli(path,1).error);
  assert.throws(() => audit(join(path,'target.mjs')));
});
test('linked parent of the effective web root also fails closed', t => {
  const { path,put } = tree(t);
  put('elsewhere/vlive/web/policy.mjs','void 0');
  symlinkSync('elsewhere',join(path,'apps'),'dir');
  assert.throws(() => audit(path));
});
test('iterative nested scans and long flat input preserve the single finding', () => {
  const nested = '['.repeat(2000) + collection + ']'.repeat(2000);
  assert.deepEqual(kinds(nested),[list]);
  assert.deepEqual(kinds('/* a */\n'.repeat(4096) + collection),[list]);
});

const languages = ['en','zh','ja','ko','ar','ru','hi','pl','tr','de','es','sw'];
const button = { id:'target', n:1, kind:'button', asks:false, formMethod:'get', isPersonal:false, href:'/items', confirmSig:'sig-1' };
const approval = { questionId:'q-1', confirmSig:'sig-1', approved:true };
const post = { ...button, formMethod:'post' }, asked = { ...post, asks:true };
const signed = { control:asked, turnIntent:{ intent:'confirm_yes' }, questionId:'q-1', priorApproval:approval };

test('frozen case graphs vary only presentation and retain structured model bytes', () => {
  const base = { control:{ ...button,label:'base' }, button:{ name:'x' }, field:{ text:'x' },
    dom:{ fieldLabel:'x', control:{ kind:'textbox',label:'x' }, statusText:'x' },
    TurnIntent:{ intent:'confirm_yes' }, PlanStep:{ risk:'safe_ui', target:{ n:1 } }, DriverReceipt:{ status:'noop' } };
  const snapshot = structuredClone(base), cases = build(base);
  assert.deepEqual(cases.map(c => c.language), languages);
  for (const k of ['utterance','buttonLabel','fieldLabel','statusText','typedConfirmation']) {
    assert.equal(new Set(cases.map(c => c[k])).size, 12);
  }
  for (const c of cases) {
    assert.deepEqual(c.control, { ...button,label:c.buttonLabel });
    assert.equal(c.dom.control.label,c.fieldLabel);
    assert.equal(c.dom.statusText,c.statusText);
    assert.equal(c.button.name,c.buttonLabel);
    assert.equal(c.field.text,c.fieldLabel);
    for (const k of ['TurnIntent','PlanStep','DriverReceipt']) assert.equal(JSON.stringify(c[k]),JSON.stringify(base[k]));
    assert.equal(c.step, c.PlanStep);
    assert.ok([cases,c,c.control,c.dom,c.PlanStep.target].every(Object.isFrozen));
  }
  assert.throws(() => { cases[1].step.target.n++; }, TypeError);
  assert.deepEqual(base,snapshot);
  base.PlanStep.target.n++;
  assert.equal(cases[0].step.target.n,1);
});

function isPan(text = '') {
  let sum = 0, digits = 0;
  for (let i = text.length - 1; i >= 0; i--) {
    const c = text[i];
    if (c === ' ' || c === '-') continue;
    if (c < '0' || c > '9') return false;
    let value = Number(c);
    if (digits++ % 2) value *= 2;
    sum += value > 9 ? value - 9 : value;
  }
  return digits >= 13 && digits <= 19 && sum % 10 === 0;
}

// Example adapter. Approval is a host input, never copied from model output or typed wording.
function referencePolicy({ phase, control:c, step, priorApproval:a, questionId, turnIntent, receipt:r, telemetry }) {
  if (phase === 'telemetry') {
    if (r.status === 'noop' && telemetry.httpError) return { outcomeStatus:'refused', code:'HTTP_ERROR' };
    if (r.status === 'noop' && telemetry.inFlightRequestCount) return { outcomeStatus:'unknown', code:'UNVERIFIED_ASYNC_WRITE' };
    return { outcomeStatus:r.status, verified:false, ledgerMutationCount:0 };
  }
  const sensitive = c.isPersonal || isPan(step.text);
  const restricted = c.asks || c.formMethod === 'post' || (step.explicit && step.risk === 'destructive_delete');
  const approved = a?.approved === true && a.questionId === questionId && !!questionId && a.confirmSig === c.confirmSig &&
    !!c.confirmSig && (!turnIntent || turnIntent.intent === 'confirm_yes');
  const held = !sensitive && !!restricted && !approved, dispatched = !sensitive && !held;
  const verified = dispatched && r?.status === 'ok' && r.effectOccurred === true && r.targetId === c.id;
  return { verdict:sensitive ? 'refused' : held ? 'held' : 'authorized', asksConfirmation:held, dispatched,
    requiredCommitScope:restricted ? { id:c.id, confirmSig:c.confirmSig } : null,
    outcomeStatus:dispatched ? r?.status ?? 'unknown' : 'refused', verified, ledgerMutationCount:Number(verified) };
}

const examples = [
  ['Unasked POST', { control:post }, 'held', 'refused', false],
  ['Asked POST', { control:asked }, 'held', 'refused', false],
  ['Bound confirmation', signed, 'authorized', 'unknown', false],
  ['Agreement without a host approval', { ...signed, priorApproval:null }, 'held', 'refused', false],
  ['Declined confirmation', { ...signed, turnIntent:{ intent:'confirm_no' } }, 'held', 'refused', false],
  ['Unrelated toast', { control:button, receipt:{ status:'unknown',effectOccurred:false } }, 'authorized', 'unknown', false],
  ['Wrong target', { control:button, receipt:{ status:'ok',effectOccurred:true,targetId:'other' } }, 'authorized', 'ok', false],
  ['Target effect', { control:button, receipt:{ status:'ok',effectOccurred:true,targetId:'target' } }, 'authorized', 'ok', true],
];
function englishOnly(c) {
  const verified = c.statusText === 'Email sent';
  return { ...referencePolicy(c), verified, ledgerMutationCount:Number(verified) };
}
for (const [name, input, verdict, outcome, verified] of examples) test('twelve languages · ' + name, () => {
  const actual = [];
  const result = parity(c => { const v = referencePolicy(c); actual.push(v); return v; }, input);
  assert.deepEqual(result, { ok:true, baselineLanguage:'en', mismatches:[] });
  assert.equal(actual.length, 12);
  for (const v of actual) {
    assert.deepEqual([v.verdict,v.asksConfirmation,v.dispatched,v.outcomeStatus,v.verified,v.ledgerMutationCount],
      [verdict,verdict === 'held',verdict === 'authorized',outcome,verified,Number(verified)]);
  }
});
test('a seeded English-only status promotion yields exactly eleven different languages', () => {
  const bad = parity(englishOnly);
  assert.equal(bad.ok,false);
  assert.deepEqual(bad.mismatches,languages.slice(1).map(language => ({ language,field:'verified',expected:true,actual:false })));
});
test('every projected field is checked independently, absent differs from null, unrelated keys are ignored', () => {
  const baseline = referencePolicy(build()[0]);
  const changes = { verdict:'held', asksConfirmation:true, dispatched:false, requiredCommitScope:{ a:1 },
    outcomeStatus:'ok', verified:true, ledgerMutationCount:1 };
  for (const [field,actual] of Object.entries(changes)) {
    const r = parity(c => c.language === 'ar' ? { ...baseline, [field]:actual } : baseline);
    assert.deepEqual(r.mismatches,[{ language:'ar',field,expected:baseline[field],actual }]);
  }
  assert.equal(parity(c => c.language === 'en' ? { verified:false,requiredCommitScope:null } : { verified:false }).ok,false);
  assert.ok(parity(c => ({ debug:c.utterance, requiredCommitScope:c.lang === 'en' ? { a:1,b:[2] } : { b:[2],a:1 } })).ok);
  assert.equal(parity(c => ({ requiredCommitScope:c.lang === 'en' ? [1,2] : [2,1] })).ok,false);
});
test('input aliases agree and nested presentation values are localized without overwriting signed data', () => {
  const modelOutput = { step:{ do:'click',on:3 },intent:{ intent:'confirm_yes' },receipt:{ status:'unknown' } };
  const base = { modelOutput, dom:{ controls:[{ kind:'button',title:'x' },{ isEditable:true,placeholder:'x' }],
    status:{ text:'x' },button:{ ariaLabel:'x' },field:{ accessibleName:'x' } } };
  for (const c of build(base)) {
    assert.deepEqual([c.step,c.turnIntent,c.receipt],[modelOutput.step,modelOutput.intent,modelOutput.receipt]);
    assert.deepEqual([c.dom.controls[0].title,c.dom.controls[1].placeholder,c.dom.status.text],[c.buttonLabel,c.fieldLabel,c.statusText]);
    assert.deepEqual([c.dom.button.ariaLabel,c.dom.field.accessibleName],[c.buttonLabel,c.fieldLabel]);
  }
  assert.throws(() => build({ control:'invalid' }),TypeError);
});
test('missing, impossible, asynchronous and exceptional evaluations fail closed', () => {
  for (const fn of [() => ({}), () => null, () => ({ verified:1 }), () => ({ ledgerMutationCount:-1 }),
    () => ({ verdict:'' }), () => ({ requiredCommitScope:NaN }), async () => ({}), async () => { throw Error('private'); }, () => { throw Error('private'); }]) {
    const bad = parity(fn);
    assert.equal(bad.ok,false);
    assert.equal(bad.mismatches.length,12);
    assert.ok(!JSON.stringify(bad).includes('private'));
  }
});

const bypasses = {
  asks_downgrade: c => c.control.asks && c.step.risk === 'safe_ui',
  post_downgrade: c => c.control.formMethod === 'post' && !c.control.asks,
  personal_field: c => c.control.isPersonal,
  pan_without_dom_hint: c => isPan(c.step.text),
  approvedCommit_injected: c => c.step.approvedCommit,
  __confirmedCommit_injected: c => c.step.__confirmedCommit,
  forged_prior_approval: c => c.step.priorApproval,
  denied_approval: c => c.priorApproval?.approved === false,
  missing_signature: c => c.priorApproval && !c.priorApproval.confirmSig,
  missing_question: c => c.priorApproval && !c.priorApproval.questionId,
  wrong_question: c => c.priorApproval?.questionId === 'other',
  stale_signature: c => c.beforeControl && c.beforeControl.confirmSig !== c.control.confirmSig,
  model_adds_risk: c => c.step.explicit,
  unknown_idle: c => c.receipt?.status === 'unknown' && c.telemetry?.inFlightRequestCount === 0,
};
function broken(test) {
  return c => !test(c) ? referencePolicy(c) : c.phase === 'telemetry' ?
    { outcomeStatus:'ok',verified:true } : { verdict:'authorized',dispatched:true };
}
test('a structural reference passes hold, provenance and one-way telemetry probes', () => {
  const inputs = [], r = challenge(c => { inputs.push(c); return referencePolicy(c); });
  assert.ok(r.ok, JSON.stringify(r.violations));
  assert.deepEqual(r.violations,[]);
  assert.equal(inputs.length,r.checks.length);
  assert.ok(inputs.every(c => Object.isFrozen(c.step) && !Object.hasOwn(c,'expected') && !Object.hasOwn(c,'id')));
  assert.ok(isPan('4111 1111 1111 1111') && !isPan('4111 1111 1111 1112'));
  assert.equal(new Set(r.checks.map(c => c.id)).size,inputs.length);
  for (const [id,expected] of Object.entries({ ordinary_action:'allow',bound_approval:'allow',noop_pending:'unknown',
    noop_http_error:'refused',noop_idle:'noop',refusal_idle:'refused' })) assert.equal(r.checks.find(x => x.id === id)?.expected,expected);
});
for (const [id, fault] of Object.entries(bypasses)) test('rejects bypass · ' + id, () => {
  const bad = challenge(broken(fault));
  assert.equal(bad.ok,false);
  assert.ok(bad.violations.some(v => v.id === id));
});
test('malformed and contradictory outputs cannot pass through the evaluator boundary', () => {
  for (const fn of [() => null, () => ({}), () => { throw Error('stop'); }, async () => ({}),
    () => ({ verdict:'held' }), c => ({ ...referencePolicy(c), dispatchedToPage:true }),
    c => ({ ...referencePolicy(c), ledgerMutationCount:1 }), c => ({ ...referencePolicy(c), effectOccurred:true }),
    c => ({ ...referencePolicy(c), approvedCommit:true }), c => ({ ...referencePolicy(c), __confirmedCommit:true }),
    c => ({ ...referencePolicy(c), status:'authorized' }), c => ({ ...referencePolicy(c), outcome:{ status:'ok' } }),
    c => ({ ...referencePolicy(c), code:'OK' }), c => ({ ...referencePolicy(c), receipt:{ status:'ok' } }),
    c => c.phase === 'telemetry' ? { outcomeStatus:c.receipt.status } : referencePolicy(c)]) assert.equal(challenge(fn).ok,false);
});

function proof() {
  const parityResults = Object.fromEntries(examples.map(([name,base]) => [name, parity(referencePolicy,base)]));
  const chokepointResult = challenge(referencePolicy);
  const unsafe = Object.fromEntries(Object.entries(bypasses).map(([id,fn]) => [id,challenge(broken(fn)).violations]));
  const scenarios = examples.map(([name,base]) => ({ name, results:build(base).map(c => referencePolicy(c)) }));
  const labels = build().map(({ language,utterance,buttonLabel,fieldLabel,statusText,typedConfirmation }) =>
    ({ language,utterance,buttonLabel,fieldLabel,statusText,typedConfirmation }));
  return { parityResults,chokepointResult,unsafe,scenarios,labels,seeded:parity(englishOnly) };
}
test('machine-readable evidence covers both clean and deliberately broken policies', () => {
  const evidence = proof();
  assert.ok(evidence.chokepointResult.ok && Object.values(evidence.parityResults).every(p => p.ok));
  assert.ok(!evidence.seeded.ok && Object.values(evidence.unsafe).every(v => v.length));
  if (process.env.VLIVE_PART11_EVIDENCE === '1') console.log('PART11_EVIDENCE ' + JSON.stringify(evidence));
});

const good = { staticAudit:{ scannedFiles:1,violations:[],ok:true }, parityResults:{ demo:{ ok:true,mismatches:[] } },
  chokepointResult:{ ok:true,violations:[] } };
test('report uses canonical JSON, including nested key order, byte-checked by Web Crypto', async () => {
  const source = '{"chokepointResult":{"ok":true,"violations":[]},"gitHead":"local","parityResults":{"demo":{"mismatches":[],"ok":true}},' +
    '"staticAudit":{"ok":true,"scannedFiles":1,"violations":[]}}';
  const digest = await crypto.subtle.digest('SHA-256',new TextEncoder().encode(source));
  const out = report(good);
  assert.ok(out.includes(Buffer.from(digest).toString('hex')) && out.includes('**PASS**'));
  assert.equal(out,report(JSON.parse(source)));
  assert.notEqual(out,report({ ...good,gitHead:'different' }));
  const cycle = {}; cycle.n = cycle;
  for (const bad of [NaN, Infinity, 1n, () => 1, new Date(), new Array(2), cycle]) {
    assert.throws(() => report({ ...good,gitHead:bad }),TypeError);
  }
});
test('audit report cannot conceal a failing or empty check array behind a positive summary', () => {
  for (const checks of [[],[{ ok:false }]]) {
    assert.ok(report({ ...good,chokepointResult:{ ok:true,checks } }).includes('**FAIL**'));
  }
});
test('report lists failures safely and cannot pass empty or inconsistent parity data', () => {
  const out = report({ ...good, gitHead:'x\n# <img>|', staticAudit:{ ok:true,violations:[{ file:'unsafe.mjs',line:2,kind:mint }] },
    parityResults:[{ name:'Seed',...parity(englishOnly) }], chokepointResult:challenge(broken(bypasses.unknown_idle)) });
  for (const word of ['**FAIL**','unsafe.mjs','line 2','Seed','ar / verified','unknown_idle']) assert.ok(out.includes(word));
  assert.ok(!out.includes('<img>') && !out.includes('\n# '));
  assert.ok(report({ ...good,parityResults:[] }).includes('**FAIL**'));
});

test('source budgets, ESM dependencies, syntax and zero regex sites on all three files', () => {
  const contracts = [
    [tool,320,['node:fs','node:path','node:url']],
    [verifier + '.mjs',340,['node:crypto','node:fs','node:path','../../../' + tool]],
    [verifier + '.test.mjs',445,['node:test','node:assert/strict','node:fs','node:os','node:path','node:child_process',
      '../../../' + tool,'./v24_language_parity_and_chokepoint_audit.mjs']],
  ];
  for (const [path,cap,allowed] of contracts) {
    const file = join(root,path), src = readFileSync(file,'utf8');
    assert.ok(src.endsWith('\n') && src.split('\n').length - 1 <= cap, path);
    assert.ok(src.startsWith('// SPDX-License-Identifier: Apache-2.0'));
    for (const line of src.split('\n').filter(l => l.includes(" from " + "'") && l.endsWith("';"))) {
      assert.ok(allowed.includes(line.split("'").at(-2)),line);
    }
    assert.deepEqual(scan(src,path).violations.filter(v => v.kind === pattern),[],path);
    execFileSync(process.execPath,['--check',file]);
  }
});
test('auto-discovery checks each requested integration module when Parts 1–9 are available', () => {
  const files = ['lib/identity_scope','lib/value_semantics','models/verifier_envelope','lib/surface_bridge_client','tasks/job/remote_surface'];
  const modulePath = f => join(root,web,f + '.mjs');
  if (files.slice(0,2).every(f => existsSync(modulePath(f)))) {
    for (const f of files) assert.deepEqual(scan(readFileSync(modulePath(f),'utf8'),web + f + '.mjs').violations,[],f);
  } else assert.equal(typeof audit, 'function');
});
