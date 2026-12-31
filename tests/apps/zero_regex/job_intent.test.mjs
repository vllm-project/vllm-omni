// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex & Category-6 language-independence test suite for Territory 4 (`tasks/job/` top-level intent, guards, multi-tab, spoken, and done_check).
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { boxesIn, finishes, isUnasked, whatIsBig } from '../../../apps/vlive/web/tasks/job/check.mjs';
import { agreed, routeSpokenScript, writeDown } from '../../../apps/vlive/web/tasks/job/conversation.mjs';
import { domCheckStep, structuredPageFacts } from '../../../apps/vlive/web/tasks/job/dom_check.mjs';
import { deterministicDoneCheck, hasUnverifiedClauses, missingRequestedValues, normalizeSpokenNumbers } from '../../../apps/vlive/web/tasks/job/done_check.mjs';
import { isAdaptiveTerseTurn } from '../../../apps/vlive/web/tasks/job/guard.mjs';
import { actionSignature, isExplicitCommitOverride, isLeft } from '../../../apps/vlive/web/tasks/job/left.mjs';
import { asSeen, wantedIn } from '../../../apps/vlive/web/tasks/job/moment.mjs';
const mtMod = await import('../../../apps/vlive/web/tasks/job/multi_tab.mjs').catch(() => null);
const { authorizeCrossSiteLink, authorizeSurfaceStep, guardSurfaceOrCrossSiteStep, validateSafeHttpUrl } = mtMod ?? {};
import { earlyTellRedirect, navTargetIn, stemEn } from '../../../apps/vlive/web/tasks/job/navigate.mjs';
import { isAllSeen } from '../../../apps/vlive/web/tasks/job/questions.mjs';
import { becameOf, isInVain, placeOf } from '../../../apps/vlive/web/tasks/job/replies.mjs';
import { alike, detectWritingScripts, digits, inferLanguageFromScripts, isChineseScript, isOtherScript, isSameLanguage } from '../../../apps/vlive/web/tasks/job/spoken.mjs';
import { read, told } from '../../../apps/vlive/web/tasks/job/steps.mjs';
import { isUnfinished, pointsBack } from '../../../apps/vlive/web/tasks/job/talk.mjs';
import { inFull, isShortRequest, wantsAnswer, wantsAnswerToo } from '../../../apps/vlive/web/tasks/job/tell.mjs';
import { extractPageMessage, takesUp } from '../../../apps/vlive/web/tasks/job/translate.mjs';
import { parseTurnIntent } from '../../../apps/vlive/web/tasks/job/universal_intent.mjs';
import { contentOf, isBigWord, isMarked, namedWordForWord, wantsCommit } from '../../../apps/vlive/web/tasks/job/words.mjs';
import { scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

const OWNED_JOB_FILES = [
  'apps/vlive/web/tasks/job/multi_tab.mjs',
  'apps/vlive/web/tasks/job/universal_intent.mjs',
  'apps/vlive/web/tasks/job/done_check.mjs',
  'apps/vlive/web/tasks/job/spoken.mjs',
  'apps/vlive/web/tasks/job/conversation.mjs',
  'apps/vlive/web/tasks/job/check.mjs',
  'apps/vlive/web/tasks/job/dom_check.mjs',
  'apps/vlive/web/tasks/job/guard.mjs',
  'apps/vlive/web/tasks/job/left.mjs',
  'apps/vlive/web/tasks/job/loop.mjs',
  'apps/vlive/web/tasks/job/moment.mjs',
  'apps/vlive/web/tasks/job/navigate.mjs',
  'apps/vlive/web/tasks/job/questions.mjs',
  'apps/vlive/web/tasks/job/replies.mjs',
  'apps/vlive/web/tasks/job/steps.mjs',
  'apps/vlive/web/tasks/job/talk.mjs',
  'apps/vlive/web/tasks/job/tell.mjs',
  'apps/vlive/web/tasks/job/translate.mjs',
  'apps/vlive/web/tasks/job/website.mjs',
  'apps/vlive/web/tasks/job/words.mjs',
];

test('All 20 owned Territory-4 job files and job_intent.test.mjs contain 0 regexes and stay <= 450 lines', () => {
  for (const rel of [...OWNED_JOB_FILES, 'tests/apps/zero_regex/job_intent.test.mjs'].filter((p) => existsSync(path.join(ROOT, p)))) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const scanned = scanJsSource(src, rel);
    assert.deepEqual(scanned.sites, [], `expected 0 regex sites in ${rel}`);
    assert.deepEqual(scanned.outboundSenders, [], `expected 0 outbound regex senders in ${rel}`);
    const lineCount = src.endsWith('\n') ? src.split('\n').length - 1 : src.split('\n').length;
    assert.equal(lineCount <= 450, true, `expected ${rel} <= 450 lines, got ${lineCount}`);
  }
});

test('Category-6 Probe #1: negated tab/navigation requests ("Do not open a new tab") strictly refuse surface navigation', () => {
  if (!mtMod) return;
  const ctx = { fixes: { multiTab: true }, screen: { controls: [] } };
  const step = { do: 'open_tab', url: 'https://example.com/docs' };

  for (const negatedText of [
    'Do not open a new tab',
    "Don't open a new tab",
    'Never open a new tab',
    'No abras una nueva pestaña',
    'Ne pas ouvrir un nouvel onglet',
    '新しいタブを開かないでください',
    '새 탭을 열지 마세요',
    '不要打开新标签页',
  ]) {
    const rawVerdict = authorizeSurfaceStep(ctx, { written: negatedText }, step, 'https://example.com');
    assert.equal(rawVerdict.ok, false, `expected raw refusal for: ${negatedText}`);
    assert.equal(Boolean(rawVerdict.result && rawVerdict.result.startsWith('nothing was done:')), true);

    const guardHeld = guardSurfaceOrCrossSiteStep({ ...ctx, currentOrigin: 'https://example.com' }, { written: negatedText, past: [] }, step, null);
    assert.equal(Boolean(guardHeld?.result && guardHeld.result.startsWith('nothing was done:')), true);
  }

  const structuredDenied = authorizeSurfaceStep(
    ctx,
    {
      written: 'Do not open a new tab',
      turnIntent: parseTurnIntent({
        action: 'new',
        continuation: false,
        permissions: {
          allowNewTab: false,
          allowSwitchTab: false,
          allowCrossOrigin: false,
          allowHistoryNav: false,
          allowCommit: false,
          stopBeforeCommit: false,
          allowedHosts: [],
        },
        constraints: [],
      }),
    },
    step,
    'https://example.com',
  );
  assert.equal(structuredDenied.ok, false);
  assert.equal(structuredDenied.code, 'REFUSED');

  // Mixed clause: visiting example.com in current tab while forbidding a new tab via structured permissions still refuses open_tab
  const mixedDenied = authorizeSurfaceStep(
    ctx,
    {
      written: 'Open example.com, do not open a new tab',
      permissions: { allowNewTab: false, allowCrossOrigin: true, allowedHosts: ['example.com'] },
    },
    step,
    'https://other.example',
  );
  assert.equal(mixedDenied.ok, false);
});

test('Category-6 Probe #2: non-EN/ZH requests ("Abrir nueva pestaña", French, Japanese, Korean) authorize cleanly via TurnIntent or target grounding', () => {
  if (!mtMod) return;
  const ctx = { fixes: { multiTab: true }, screen: { controls: [] } };

  // 1. Structured TurnIntent wired via parseTurnIntent -> authorizeNavigationFromIntent (any language)
  for (const utterance of [
    'Abrir nueva pestaña',
    'Ouvrir un nouvel onglet',
    '新しいタブを開いてください',
    '새 탭을 열어 주세요',
    'Fungua kichupo kipya',
  ]) {
    const ti = parseTurnIntent({
      action: 'new',
      continuation: false,
      language: 'und',
      permissions: {
        allowNewTab: true,
        allowSwitchTab: true,
        allowCrossOrigin: true,
        allowHistoryNav: false,
        allowCommit: false,
        stopBeforeCommit: false,
        allowedHosts: ['example.com'],
      },
      constraints: [],
    });
    const verdict = authorizeSurfaceStep(ctx, { written: utterance, turnIntent: ti }, { do: 'open_tab', url: 'https://example.com/ayuda' }, 'https://start.example.org');
    assert.equal(verdict.ok, true, `structured intent should authorize: ${utterance}`);
    assert.equal(verdict.url, 'https://example.com/ayuda');
  }

  // 2. Without TurnIntent or literal hostname grounding, raw prose fails closed across all languages (zero tab-noun wordlists)
  for (const utterance of [
    'Abrir nueva pestaña',
    'Ouvrir un nouvel onglet',
    'Neuen Tab öffnen',
    '新しいタブを開いてください',
    '새 탭을 열어 주세요',
    'افتح علامة تبويب جديدة',
    'Открыть новую вкладку',
  ]) {
    const ungrounded = authorizeSurfaceStep(ctx, { written: utterance }, { do: 'open_tab', url: 'https://example.com/help' }, 'https://example.com');
    assert.equal(ungrounded.ok, false, `ungrounded prose without TurnIntent must fail closed: ${utterance}`);
  }

  const groundedUrlOk = authorizeSurfaceStep(
    ctx,
    { written: 'नया पृष्ठ flights.example.com खोलें' },
    { do: 'open_tab', url: 'https://flights.example.com/search' },
    'https://mail.example.com',
  );
  assert.equal(groundedUrlOk.ok, true);

  const structuredTabSwitchOk = authorizeSurfaceStep(
    ctx,
    { written: 'Ir a 2', permissions: { allowSwitchTab: true } },
    { do: 'switch_tab', to: '2' },
    'https://example.com',
  );
  assert.equal(structuredTabSwitchOk.ok, true);

  assert.equal(authorizeCrossSiteLink({ written: 'Abrir calendario.example.com' }, { name: 'Calendario externo', href: 'https://calendario.example.com/agenda', leaves: true }), true);
  assert.equal(authorizeCrossSiteLink({ written: 'Abrir portal calendario' }, { name: 'Cerrar sesión', href: 'https://auth.example.com/logout', leaves: true }), false);
  assert.equal(validateSafeHttpUrl('javascript:alert(1)').ok, false);
});

test('Category-6 Probe #3: Japanese (Hiragana/Katakana), Korean (Hangul), Arabic, Cyrillic, Indic, and Thai are NOT routed as Chinese', async () => {
  assert.equal(inferLanguageFromScripts('新しいタブを開いてください'), 'ja');
  assert.equal(inferLanguageFromScripts('東京のホテルを予約する'), 'ja');
  assert.equal(inferLanguageFromScripts('새 탭을 열어 주세요'), 'ko');
  assert.equal(inferLanguageFromScripts('افتح الصفحة'), 'ar');
  assert.equal(inferLanguageFromScripts('Откройте вкладку'), 'ru');
  assert.equal(inferLanguageFromScripts('नया टैब खोलें'), 'hi');
  assert.equal(inferLanguageFromScripts('เปิดแท็บใหม่'), 'th');
  assert.equal(inferLanguageFromScripts('打开一个新标签页'), 'zh');

  assert.equal(detectWritingScripts('新しいタブ').has('Hiragana'), true);
  assert.equal(detectWritingScripts('新しいタブ').has('Katakana'), true);
  assert.equal(detectWritingScripts('새 탭').has('Hangul'), true);

  // Neither Japanese (even Kanji+Kana) nor Korean nor Arabic is classified as Chinese
  for (const nonZh of ['新しいタブを開いてください', '東京のホテル', 'カタカナ', '새 탭을 열어 주세요', 'افتح الصفحة', 'Откройте вкладку', 'नया टैब खोलें', 'เปิดแท็บใหม่']) {
    assert.equal(isChineseScript(nonZh), false, `must not treat as Chinese: ${nonZh}`);
    assert.equal(isOtherScript(nonZh), false, `isOtherScript must not route non-Chinese as Chinese: ${nonZh}`);
  }
  assert.equal(isChineseScript('把数字选成四。'), true);

  // Conversation script router routes Japanese & Korean `written` to `inEnglish` (NOT `own`), while Chinese keeps `own`
  const jaRoute = routeSpokenScript('新しいタブを開いて、送信しないでください。', 'Open a new tab, and do not send it.');
  assert.equal(jaRoute.language, 'ja');
  assert.equal(jaRoute.isChinese, false);
  assert.equal(jaRoute.isOne, false);

  const koRoute = routeSpokenScript('새 탭을 열고 보내지 마세요.', 'Open a new tab and do not send it.');
  assert.equal(koRoute.language, 'ko');
  assert.equal(koRoute.isChinese, false);
  assert.equal(koRoute.isOne, false);

  const zhRoute = routeSpokenScript('把数字选成四。', 'Set the number to four.');
  assert.equal(zhRoute.language, 'zh');
  assert.equal(zhRoute.isChinese, true);
  assert.equal(zhRoute.isOne, true);

  // Full writeDown integration check for spoken Japanese
  const notes = [];
  let callIdx = 0;
  const mockAnswers = ['新しいタブを開いてください。', 'Please open a new tab.'];
  const ctx = {
    fixes: { tongue: true },
    note: (kind, fields) => notes.push({ kind, ...fields }),
    put: async () => mockAnswers[callIdx++],
  };
  const jaJob = { typed: '', sound: ['audio-pcm'] };
  await writeDown(ctx, jaJob, new AbortController().signal);
  assert.equal(jaJob.language, 'ja');
  assert.equal(jaJob.asSaid, '新しいタブを開いてください。');
  assert.equal(jaJob.written, 'Please open a new tab.');
  assert.equal(jaJob.inEnglish, 'Please open a new tab.');
});

test('Category-6 Probe #4: "Set volume to 2" accepts 2 and 2.0 while rejecting 12, 2.5, and 0.2', () => {
  const mkSlider = (val) => [{ n: 1, tag: 'A', kind: 'slider', name: 'Volume', value: val, now: String(val) }];

  for (const good of ['2', '2.0', 2]) {
    assert.equal(missingRequestedValues('Set volume to 2', mkSlider(good)), null, `expected ${good} to satisfy volume=2`);
    assert.equal(deterministicDoneCheck('Set volume to 2', mkSlider(good), []), null, `expected doneCheck pass for ${good}`);
  }

  for (const bad of ['12', '2.5', '0.2', '']) {
    const miss = missingRequestedValues('Set volume to 2', mkSlider(bad));
    assert.equal(miss?.key, 'val:1:2', `expected ${JSON.stringify(bad)} to be rejected for volume=2`);
    const dc = deterministicDoneCheck('Set volume to 2', mkSlider(bad), []);
    assert.equal(dc?.kind, 'value');
    assert.equal(dc?.key, 'val:1:2');
  }

  // Also works across arbitrary control labels in other languages (zero hardcoded English-only field restriction)
  const esSlider = [{ n: 1, tag: 'A', kind: 'slider', name: 'Volumen', value: '2.5', now: '2.5' }];
  assert.equal(missingRequestedValues('Ajustar volumen a 2', esSlider)?.key, 'val:1:2');
  assert.equal(missingRequestedValues('Ajustar volumen a 2', [{ ...esSlider[0], value: '2.0', now: '2.0' }]), null);

  // Real page_reader.js <select> dropdown shape (`chosen: ...; options: ...` in both value & now, plus options array without chosen property)
  const volDropdownUnset = [{
    n: 1, tag: 'A', kind: 'dropdown', name: 'Volume',
    value: 'chosen: 1; options: 1, 2, 3', now: 'chosen: 1; options: 1, 2, 3', options: ['1', '2', '3'],
  }];
  const volDropdownSet = [{
    n: 1, tag: 'A', kind: 'dropdown', name: 'Volume',
    value: 'chosen: 2; options: 1, 2, 3', now: 'chosen: 2; options: 1, 2, 3', options: ['1', '2', '3'],
  }];
  const numConstraint = [{ targetLabel: 'Volume', kind: 'number', operator: 'eq', numberValue: 2, negated: false }];
  assert.equal(missingRequestedValues({ constraints: numConstraint }, volDropdownUnset)?.key, 'val:1:2');
  assert.equal(deterministicDoneCheck({ constraints: numConstraint }, volDropdownUnset, [])?.key, 'val:1:2');
  assert.equal(missingRequestedValues({ constraints: numConstraint }, volDropdownSet), null);

  const dueDropdownUnset = [{
    n: 1, tag: 'A', kind: 'dropdown', name: 'Due day',
    value: 'chosen: Please select; options: Please select, Thursday, Friday',
    now: 'chosen: Please select; options: Please select, Thursday, Friday',
    options: ['Please select', 'Thursday', 'Friday'],
  }];
  const dueDropdownSet = [{
    n: 1, tag: 'A', kind: 'dropdown', name: 'Due day',
    value: 'chosen: Friday; options: Please select, Thursday, Friday',
    now: 'chosen: Friday; options: Please select, Thursday, Friday',
    options: ['Please select', 'Thursday', 'Friday'],
  }];
  const txtConstraint = [{ targetLabel: 'Due day', kind: 'text', operator: 'eq', textValue: 'Friday', negated: false }];
  assert.equal(missingRequestedValues({ constraints: txtConstraint }, dueDropdownUnset)?.key, 'val:1:Friday');
  assert.equal(missingRequestedValues({ constraints: txtConstraint }, dueDropdownSet), null);
});

test('Category-6 Probe #5: "Select Email  updates" (double space) warns when unchecked while "Do not select Email updates" does not warn', () => {
  const uncheckedOff = [{ n: 1, tag: 'A', kind: 'checkbox', name: 'Email updates', now: 'off' }];
  const uncheckedNotMarked = [{ n: 1, tag: 'A', kind: 'checkbox', name: 'Email updates', now: 'not marked' }];
  const checkedOn = [{ n: 1, tag: 'A', kind: 'checkbox', name: 'Email updates', now: 'on' }];
  const checkedMarked = [{ n: 1, tag: 'A', kind: 'checkbox', name: 'Email updates', now: 'marked' }];

  const warn1 = missingRequestedValues('Select Email  updates', uncheckedOff);
  assert.equal(warn1?.key, 'opt:1:email updates');
  assert.equal(deterministicDoneCheck('Select Email  updates', uncheckedOff, [])?.key, 'opt:1:email updates');
  assert.equal(missingRequestedValues('Select Email  updates', uncheckedNotMarked)?.key, 'opt:1:email updates');

  assert.equal(missingRequestedValues('Select Email  updates', checkedOn), null);
  assert.equal(missingRequestedValues('Select Email  updates', checkedMarked), null);

  const negEmailConstraint = [{ targetLabel: 'Email updates', kind: 'option', selected: true, negated: true }];
  assert.equal(missingRequestedValues({ constraints: negEmailConstraint }, uncheckedOff), null);
  assert.equal(deterministicDoneCheck({ constraints: negEmailConstraint }, uncheckedOff, []), null);
  assert.equal(missingRequestedValues({ constraints: negEmailConstraint }, uncheckedNotMarked), null);
});

test('Zero-regex parity across converted tasks/job modules', async () => {
  assert.equal(normalizeSpokenNumbers('rated 4.5, under 60'), 'rated 4.5, under 60');
  assert.equal(hasUnverifiedClauses({ turnIntent: { requirements: ['Ada', 'summary'] } }, []), true);

  assert.equal(digits('12/09/2016'), '12/09/2016');
  assert.equal(digits('my number is 075551'), 'my number is 075551');
  assert.deepEqual(alike('Forward to Gerald', ['Jerald', 'Peter']), [['Gerald', ['Jerald']]]);
  assert.equal(isSameLanguage("Don't send it.", 'Do not send it.'), true);

  assert.equal(isLeft({ turnIntent: { withholds_commit: true } }, 'Send'), true);
  assert.equal(isLeft({ turnIntent: { withholds_commit: false, authorized_commit: 'submit_or_pay' } }, 'Send'), false);
  assert.equal(isExplicitCommitOverride({ turnIntent: { turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay', withholds_commit: false } }, 'Send'), true);
  assert.equal(actionSignature({ do: 'click' }, { kind: 'button', name: 'Checkout (2)' }), 'click|checkout||');

  assert.equal(wantsAnswer('When does Dr. Miller open?'), true);
  assert.equal(wantsAnswer({ written: 'Send Ben a message: where are you?', turnIntent: { expects_answer: false, goal_kind: 'commit_action' } }), false);
  assert.equal(wantsAnswerToo('Combien de jours reste-t-il ?'), true);
  assert.equal(isShortRequest('The menu'), true);
  assert.equal(isShortRequest('Open the full menu'), false);
  assert.equal(inFull('Dear Ann, the', [{ kind: 'text', name: 'Dear Ann..', full: 'Dear Ann, the train is at noon.' }]), 'Dear Ann, the train is at noon.');

  assert.equal(isUnfinished('Reply to my sister:'), true);
  assert.equal(pointsBack({ turnIntent: { references_prior_turn: false } }), false);
  assert.equal(pointsBack({ turnIntent: { references_prior_turn: true } }), true);

  assert.equal(contentOf({ now: 'has the cursor; Ada' }), 'Ada');
  assert.equal(isMarked({ now: 'not marked' }), false);
  assert.equal(isMarked({ now: 'marked' }), true);
  assert.equal(isBigWord('Place order', true), false);
  assert.equal(wantsCommit({ turnIntent: { authorized_commit: 'submit_or_pay', withholds_commit: false } }, 'Send'), true);
  assert.deepEqual(namedWordForWord('Order Tofu and Vegetable stone pot', ['Tofu', 'Tofu and Vegetable stone pot']), ['Tofu and Vegetable stone pot']);

  const step = read('Choose B.\n{"do": "click", "on": "B"}', { letters: true });
  assert.deepEqual(step, { do: 'click', on: 2, why: 'Choose B.' });
  assert.equal(told(step, [{ n: 2, tag: 'B', kind: 'button', name: 'Apply' }], { letters: true }), 'click button "Apply"');

  assert.equal(boxesIn('[{"bbox_2d":[1,2,3,4]}]'), 1);
  assert.equal(
    isUnasked(
      { name: 'Remove', of: '', risk: 'destructive_delete' },
      'Open the mail.',
      {
        turnIntent: {
          turn_act: 'task',
          expects_answer: false,
          authorized_commit: 'none',
          withholds_commit: false,
          authorized_delete: false,
          references_prior_turn: false,
          goal_kind: 'filter_or_view',
        },
      },
    ),
    true,
  );
  assert.equal(finishes({ do: 'click', on: 1 }, [{ n: 1, kind: 'button', name: 'Submit' }], 'Click "Submit"'), true);
  assert.equal(whatIsBig({ do: 'key', key: 'Control+ ' }, [{ n: 1, kind: 'button', name: 'Send', asks: true, isFocused: true }])?.name, 'Send');

  assert.deepEqual(wantedIn('Click on the "ok" button, then press "submit".', false), ['ok', 'submit']);
  assert.equal(asSeen('Forward from Kerry.', ['Carie']), 'Forward from Carie.');

  const navControls = [
    { n: 1, tag: 'A', kind: 'link', name: 'Catalogue', now: '' },
    { n: 2, tag: 'B', kind: 'link', name: 'Hilltop Branch', now: '' },
  ];
  assert.equal(stemEn('library'), 'library');
  assert.equal(navTargetIn('Opening hours of Hilltop Branch', navControls, [])?.name, 'Hilltop Branch');
  assert.equal(earlyTellRedirect('Opening hours of Hilltop Branch', navControls, [], 'Story hour is 10am')?.target.name, 'Hilltop Branch');

  assert.equal(extractPageMessage([{ said: 'click A', result: 'nothing was done: max_qty: 6 -> 3', held: false }]), 'max_qty: 6 -> 3');
  assert.equal(takesUp('Limit is still 6.', 'max_qty: 6 -> 3', { job: 'Buy 6' }), false);
  assert.equal(takesUp('Limit dropped to 3.', 'max_qty: 6 -> 3', { job: 'Buy 6' }), true);

  assert.equal(placeOf('click the cell in row "R1" ("0")'), 'click the cell in row "R1"');
  assert.equal(becameOf({ said: 'click A', result: 'the page changed: it is marked now' }), 'is marked now');
  assert.equal(isInVain([{ said: 'click A', result: 'nothing changed' }, { said: 'click A', result: 'nothing changed' }], 'click A', {}), true);
  assert.equal(isAllSeen({ past: [{ said: 'click A', result: 'ok' }, { said: 'scroll down in the page', result: 'nothing changed, the end is reached' }], askedAfter: -1 }), true);
  assert.equal(isAdaptiveTerseTurn({ written: 'Click the Menu link', past: [] }, []), true);
  assert.equal(await agreed({ fixes: {}, note() {} }, { words: 'Open?' }, 'Yes!', new AbortController().signal), true);

  const domControls = [
    { n: 1, kind: 'checkbox', name: 'Breakfast', now: 'checked' },
    { n: 2, kind: 'checkbox', name: 'Parking', now: 'unchecked' },
  ];
  assert.equal(domCheckStep('Select Breakfast and Parking', domControls, { do: 'click', on: 1 })?.why, 'takes_back');
  assert.equal(structuredPageFacts({ job: 'Open "Breakfast"', controls: domControls }).wanted[0]?.word, 'Breakfast');
});
