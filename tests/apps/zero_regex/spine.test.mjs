// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex & language-independence test suite for Step 0 + Phase 1 Spine.
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { parseEndpointUrl, validateEndpointInput } from '../../../apps/vlive/web/lib/endpoint.mjs';
import {
  bare,
  colourOf,
  containsTokenSequence,
  detectWritingScripts,
  extractNumbers,
  goesOn,
  inferLanguageFromScripts,
  names,
  normalizeTokens,
  numericValuesEqual,
  parseFiniteNumber,
  plain,
  segmentSentences,
  segmentWords,
  tellsApart,
  unquoted,
  without,
} from '../../../apps/vlive/web/lib/text.mjs';
import {
  authorizeNavigationFromIntent,
  checkControlSatisfiesConstraint,
  evalTypedPredicate,
  matchControlsForConstraint,
  STEP_PLAN_JSON_SCHEMA,
  TURN_INTENT_JSON_SCHEMA,
} from '../../../apps/vlive/web/models/ir.mjs';
import { applyFixesSpec, job, resolveFixes } from '../../../apps/vlive/web/tasks/job/task.mjs';
import { tab as practiceTab } from '../../../apps/vlive/web/tasks/practice/task.mjs';
import { auditFixesUsage } from '../../../tools/ablate_fixes.mjs';
import { auditZeroRegex, scanHtmlSource, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

test('AST & HTML ratchet gate passes with 0 regexes across locked Spine paths, HTML, tools, and zero_regex suite', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.selfSites, 0);
  assert.equal(report.totals.htmlPatternSites, 0);
  assert.equal(report.totals.toolsJsSites, 0);
  assert.equal(report.totals.zeroRegexSuiteSites, 0);
  assert.deepEqual(report.lockedViolations, []);
  assert.deepEqual(report.ceilingViolations, []);
  assert.equal(report.ok, true);

  // Verify scanner catches JS literals, constructors, aliases, implicit .match/.matchAll/.search, two-hop wire regex, and allows local match() object literal
  const sampleJs = scanJsSource('const x = (10 + 4) / 2;\nconst a = /abc/gi;\nconst b = new RegExp("d");', 'sample.mjs');
  assert.equal(sampleJs.sites.length, 2);
  assert.equal(sampleJs.sites[0].kind, 'literal');
  assert.equal(sampleJs.sites[1].kind, 'constructor');

  const aliasJs = scanJsSource('const R = RegExp; R("a");', 'sample.mjs');
  assert.equal(aliasJs.sites.length, 1);
  assert.equal(aliasJs.sites[0].kind, 'constructor_alias');

  const globalAliasJs = scanJsSource('const G = globalThis.RegExp; new G("b");', 'sample.mjs');
  assert.equal(globalAliasJs.sites.length, 1);
  assert.equal(globalAliasJs.sites[0].kind, 'constructor_alias');

  for (const snippet of ['"abc".match("a")', 's.match(x)', 's.matchAll(x)', '"abc".search("a")']) {
    const out = scanJsSource(snippet, 'apps/vlive/web/example.mjs');
    assert.equal(out.sites.length, 1, `expected implicit regex flag on ${snippet}`);
    assert.equal(out.sites[0].kind, 'implicit_method');
  }

  const benignLocalObj = scanJsSource('const rule = { match() { return true; } }; rule.match("a");', 'apps/vlive/web/example.mjs');
  assert.equal(benignLocalObj.sites.length, 0);
  assert.equal(benignLocalObj.outboundSenders.length, 0);

  const directWire = scanJsSource('const x = { structured_outputs: { regex: "a" } };', 'apps/vlive/web/example.mjs');
  assert.equal(directWire.outboundSenders.length, 1);

  const twoHopWire = scanJsSource('const y = { regex: "a" }; ({ structured_outputs: y });', 'apps/vlive/web/example.mjs');
  assert.equal(twoHopWire.outboundSenders.length, 1);

  const sampleHtml = scanHtmlSource('<input id="s" type="url" pattern="https://.+">', 'sample.html');
  assert.equal(sampleHtml.length, 1);
});

test('index.html removes HTML regex pattern attributes and parseEndpointUrl matches all 20+ protocol/host cases', () => {
  const html = readFileSync(path.join(ROOT, 'apps/vlive/web/index.html'), 'utf8');
  assert.deepEqual(scanHtmlSource(html, 'apps/vlive/web/index.html'), []);
  assert.equal(html.includes('id="server"'), true);
  assert.equal(html.includes('id="worker-server"'), true);

  const validCases = [
    ['ws://localhost:8091', false, 'ws:', 'localhost'],
    ['wss://omni.example.com/v1/realtime', false, 'wss:', 'omni.example.com'],
    ['http://127.0.0.1:8000', false, 'http:', '127.0.0.1'],
    ['https://api.example.org:8443/v1/chat/completions', false, 'https:', 'api.example.org'],
    ['ws://[::1]:8091/realtime', false, 'ws:', '[::1]'],
    ['https://sub.domain.co.uk/path?x=1', false, 'https:', 'sub.domain.co.uk'],
    ['  wss://localhost:9000  ', false, 'wss:', 'localhost'],
    ['', true, '', ''],
    ['   ', true, '', ''],
  ];
  for (const [raw, allowEmpty, proto, host] of validCases) {
    const res = parseEndpointUrl(raw, { allowEmpty });
    assert.equal(res.ok, true, `expected valid endpoint for ${JSON.stringify(raw)}`);
    assert.equal(res.protocol, proto);
    assert.equal(res.hostname, host);
  }

  const invalidCases = [
    ['', false],
    ['   ', false],
    ['localhost:8091', false],
    ['ws://', false],
    ['wss://', false],
    ['http://', false],
    ['https://', false],
    ['http://   ', false],
    ['ws:///v1/realtime', false],
    ['https://?query=1', false],
    ['http://#hash', false],
    ['http://:8091', false],
    ['http:localhost:8091', false],
    ['ftp://example.com', false],
    ['file:///etc/passwd', false],
    ['javascript:alert(1)', false],
    ['data:text/plain,hello', false],
    ['ws://host with space:8091', false],
    ['ftp://worker.example.com', true],
    ['http://', true],
  ];
  for (const [raw, allowEmpty] of invalidCases) {
    const res = parseEndpointUrl(raw, { allowEmpty });
    assert.equal(res.ok, false, `expected invalid endpoint for ${JSON.stringify(raw)} (allowEmpty=${allowEmpty})`);
    assert.equal(res.reason.length > 0, true);
  }

  let validityMsg = 'unset';
  const fakeInput = { value: 'ftp://bad.host', setCustomValidity: (msg) => { validityMsg = msg; } };
  assert.equal(validateEndpointInput(fakeInput, { allowEmpty: false }).ok, false);
  assert.equal(validityMsg.length > 0, true);
  fakeInput.value = 'wss://good.host:8091';
  assert.equal(validateEndpointInput(fakeInput, { allowEmpty: false }).ok, true);
  assert.equal(validityMsg, '');
});

test('Intl.Segmenter text primitives handle multilingual tokens, diacritics, sentence boundaries, and CSS colours without regex', () => {
  assert.deepEqual(normalizeTokens('Zoë Smith'), ['zoe', 'smith']);
  assert.deepEqual(normalizeTokens('Abrir nueva pestaña'), ['abrir', 'nueva', 'pestana']);
  assert.deepEqual(normalizeTokens('Select Email  updates'), ['select', 'email', 'updates']);
  assert.equal(plain('Zoë Smith — Café'), 'zoe smith cafe');
  assert.equal(bare("don't send $3.50!"), 'don t send 3 50');
  assert.equal(unquoted('Click “Submit Order” or 「送信」 now'), 'Click   or   now');

  // Indic, Japanese, Korean, Arabic grapheme & word integrity
  assert.equal(segmentWords('हिन्दी भाषा').length, 2);
  assert.equal(segmentWords('한국어 탭 열기').length, 3);
  assert.equal(segmentWords('新しいタブを開く').length >= 3, true);
  assert.equal(segmentWords('افتح علامة تبويب جديدة').length, 4);

  // Sentence segmentation across abbreviations, decimals, and scripts
  assert.equal(segmentSentences('Write to Dr. Miller that I will stop by at 3 p.m. today.').length, 1);
  assert.equal(segmentSentences('Pay $3.50 and stop by at noon.').length, 1);
  assert.equal(segmentSentences('Press the button. Stop.').length, 2);
  assert.equal(segmentSentences('ボタンをクリックして。止めて。').length, 2);

  assert.equal(goesOn('Write to Paul that', 'Write to Paul that I will stop by at noon.'), true);
  assert.equal(goesOn('Enter Ann and', 'Enter Ann and stop by at noon.'), true);
  assert.equal(goesOn('Write that on Friday', 'Write that on Friday I will stop by.'), true);
  assert.equal(goesOn('Press the button.', 'Press the button. Stop.'), false);
  assert.equal(goesOn('Enter Ann', 'Enter Ann and press Submit, stop.', { turn_act: 'stop' }), false);
  for (const tail of ['stop.', 'hang on.', 'forget it.', '停', 'para', 'arrête', 'stopp', '止めて', '멈춰']) {
    assert.equal(goesOn('Enter Ann and press Submit', `Enter Ann and press Submit, ${tail}`, { turn_act: 'stop' }), false, `expected structured stop false for ${tail}`);
  }
  for (const [first, signOff] of [
    ['Enter Ann.', 'That is all.'],
    ['Enter Ann.', "That's all."],
    ['Enter Ann.', 'Thank you.'],
    ['Enter Ann.', 'Thanks.'],
    ['Haz clic.', 'Gracias.'],
    ['Cliquez ici.', 'Merci.'],
    ['输入安。', '谢谢。'],
    ['送信して。', '以上です。'],
    ['입력해 주세요.', '감사합니다.'],
  ]) {
    assert.equal(goesOn(first, `${first} ${signOff}`.replace('。 ', '。'), { turn_act: 'aside' }), true, `expected structured aside true for ${signOff}`);
  }
  assert.equal(goesOn('Press the button, please.', "Press the button, please. That's all right."), false);
  assert.equal(goesOn('Press the button, please.', 'Press the button, please. Hang on. Thank you.'), false);
  assert.equal(goesOn('点提交。', '点提交。停。谢谢。'), false);
  assert.equal(goesOn('Press the button.', 'Press the button. Merci!', { action: 'polite_ack', continuation: true }), true);
  assert.equal(goesOn('Press the button', 'Press the button, arrête.', { action: 'stop', continuation: false }), false);

  assert.equal(names('the invoice for May', 'invoicemay.txt'), true);
  assert.equal(tellsApart('the report for May', 'reportmay.txt', 'reportjune.txt'), true);
  assert.equal(without('Delete the poem, no, the cat.', 'the poem').trim(), 'delete no the cat');
  assert.deepEqual(colourOf('rgb(255, 0, 0)'), { name: 'red', hue: 'red' });
});

test('All 5 Category-6 language & numeric probes pass cleanly under Spine language-independent contracts', () => {
  // Probe 1: "Do not open a new tab" -> navigation authorization must return ok: false
  const denied = authorizeNavigationFromIntent(
    { do: 'open_tab', url: 'https://example.com/docs' },
    { allowNewTab: false },
    'https://example.com',
  );
  assert.equal(denied.ok, false);
  assert.equal(denied.code, 'REFUSED');

  // Probe 2: "Abrir nueva pestaña" (or any language producing structured allowNewTab: true) -> ok: true
  const spanishAllowed = authorizeNavigationFromIntent(
    { do: 'open_tab', url: 'https://example.com/ayuda' },
    { allowNewTab: true, allowedHosts: ['example.com'] },
    'https://example.com',
  );
  assert.equal(spanishAllowed.ok, true);
  assert.equal(spanishAllowed.code, 'OK');

  // Probe 3: Japanese and Korean text must NOT be routed as Chinese ('zh')
  assert.equal(inferLanguageFromScripts('新しいタブを開いてください'), 'ja');
  assert.equal(inferLanguageFromScripts('새 탭을 열어 주세요'), 'ko');
  assert.equal(inferLanguageFromScripts('打开一个新标签页'), 'zh');
  assert.equal(inferLanguageFromScripts('افتح الصفحة'), 'ar');
  assert.equal(detectWritingScripts('東京のホテル').has('Hiragana'), true);
  assert.equal(evalTypedPredicate({}, { jobText: '新しいタブを開いて' }, {}, ['zh'], null), false);
  assert.equal(evalTypedPredicate({}, { jobText: '新しいタブを開いて' }, {}, ['ja'], null), true);
  assert.equal(evalTypedPredicate({}, { jobText: '새 탭 열기' }, {}, ['zh'], null), false);
  assert.equal(evalTypedPredicate({}, { jobText: '새 탭 열기' }, {}, ['ko'], null), true);

  // Probe 4: "Set volume to 2" -> 2 and 2.0 pass; 12, 2.5, and 0.2 all fail; localized decimals & 3-digit grouping parse cleanly!
  assert.equal(parseFiniteNumber('2'), 2);
  assert.deepEqual(extractNumbers('Volume: 2.5'), [2.5]);
  assert.deepEqual(extractNumbers('Volume: 0.2'), [0.2]);
  assert.deepEqual(extractNumbers('Max 60,5 € or 12,75 or ٦٠٫٥ or ６０．５'), [60.5, 12.75, 60.5, 60.5]);
  assert.deepEqual(extractNumbers('Total 1,000 and 1,250,000 and 1,000.50'), [1000, 1250000, 1000.5]);
  assert.equal(parseFiniteNumber('60,5'), 60.5);
  assert.equal(parseFiniteNumber('٦٠٫٥'), 60.5);
  assert.equal(parseFiniteNumber('1,000'), 1000);
  assert.equal(numericValuesEqual('2', 2), true);
  assert.equal(numericValuesEqual('2.0', 2), true);
  assert.equal(numericValuesEqual('12', 2), false);
  assert.equal(numericValuesEqual('2.5', 2), false);
  assert.equal(numericValuesEqual('0.2', 2), false);

  const volConstraint = { targetLabel: 'Volume', kind: 'number', operator: 'eq', numberValue: 2, negated: false };
  assert.equal(checkControlSatisfiesConstraint({ n: 1, kind: 'slider', name: 'Volume', value: '2' }, volConstraint).satisfied, true);
  assert.equal(checkControlSatisfiesConstraint({ n: 1, kind: 'slider', name: 'Volume', value: '12' }, volConstraint).satisfied, false);
  assert.equal(checkControlSatisfiesConstraint({ n: 1, kind: 'slider', name: 'Volume', value: '2.5' }, volConstraint).satisfied, false);
  assert.equal(checkControlSatisfiesConstraint({ n: 1, kind: 'slider', name: 'Volume', value: '0.2' }, volConstraint).satisfied, false);

  // Probe 5: "Select Email  updates" (extra space) matches "Email updates"; negated "Do not select Email updates" expects unchecked
  assert.equal(containsTokenSequence('Select Email  updates', 'Email updates'), true);
  const controls = [{ n: 1, kind: 'checkbox', name: 'Email updates', now: 'off' }];
  const posConstraint = { targetLabel: 'Email  updates', kind: 'option', selected: true, negated: false };
  const matched = matchControlsForConstraint(controls, posConstraint);
  assert.equal(matched.length, 1);
  assert.equal(checkControlSatisfiesConstraint(matched[0], posConstraint).satisfied, false);
  const negConstraint = { targetLabel: 'Email updates', kind: 'option', selected: true, negated: true };
  assert.equal(checkControlSatisfiesConstraint(matched[0], negConstraint).satisfied, true);

  // Native JSON schemas ready for Stage-B Worker 2 replacement of structured_outputs.regex
  assert.equal(TURN_INTENT_JSON_SCHEMA.strict, true);
  assert.equal(STEP_PLAN_JSON_SCHEMA.strict, true);
});

test('Zero-regex task switch parser, URL query resolver, and ablate_fixes switch auditor preserve full parity', () => {
  const flipped = applyFixesSpec(job.fixes, '+map,-sure,+careful');
  assert.equal(flipped.map, true);
  assert.equal(flipped.sure, false);
  assert.equal(flipped.careful, true);

  const barePlus = resolveFixes(job.fixes, { storageSpec: '', inputSpec: '', search: '?bare=1&fixes=+letters,+asks' });
  assert.equal(barePlus.letters, true);
  assert.equal(barePlus.asks, true);
  assert.equal(barePlus.sure, false);

  const encoded = resolveFixes(job.fixes, { storageSpec: '', inputSpec: '', search: '?fixes=%2Bmap%2C+%2Bcareful%2C-sure' });
  assert.equal(encoded.map, true);
  assert.equal(encoded.careful, true);
  assert.equal(encoded.sure, false);

  const usage = auditFixesUsage();
  assert.equal(usage.usedInWeb.length > 30, true);
});

test('list_loop aborts cleanly with 0 late screen.take dispatches when cancellation-insensitive adapter resolves after stop or interrupt', async () => {
  const button = { name: 'Next', field: false, harmless: true, id: 7, n: 1, tag: 'A', kind: 'button', value: '', now: '', asks: false, x: 40, y: 80, w: 30, h: 20 };
  for (const mode of ['interrupt', 'stop']) {
    const started = Promise.withResolvers();
    const release = Promise.withResolvers();
    const taken = [];
    const screen = {
      controls: async () => [button],
      heard() {},
      async take(s) {
        taken.push(s.name ?? s.on);
        return true;
      },
    };
    const agent = new practiceTab.loop.Agent({
      task: practiceTab,
      screen,
      note() {},
      send() {},
      end() {},
      screenshot: () => 'data:image/png;base64,',
      recorded: () => ['Next'],
      ask: async (_payload, _signal) => {
        started.resolve();
        await release.promise;
        return JSON.stringify({ heard: 'Next', not_meant: '', wish: 'Next', steps: [{ press: 'Next' }], also_fits: [] });
      },
    });
    const pending = agent.said(false);
    await started.promise;
    if (mode === 'interrupt') agent.interrupt();
    else agent.stop();
    release.resolve();
    await pending;
    assert.deepEqual(taken, [], `expected 0 screen.take calls after ${mode}`);
  }
});
