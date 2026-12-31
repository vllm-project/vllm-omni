// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex & language-independence test suite for Territory 6 (`job-careful`: `tasks/job/careful/*` + `tasks/job/facts/*`).
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { asOutcomeIR, asValueConstraint } from '../../../apps/vlive/web/models/contracts.mjs';
import {
  asChoice,
  demanded,
  hasAllThere,
  isEachDone,
  isElsewhere,
  isMade,
  isMissing,
  isSecond,
  isUnmade,
  linkIn,
  marksAt,
  notHere,
  notSaved,
  notTriedAgain,
  openIn,
  parseDropdownState,
  partsIn,
  saysAlready,
  stoodOn,
  TAKES_BACK,
  takesAway,
  takesBack,
  wantsTwice,
  whereDone,
  whichIsTrue,
} from '../../../apps/vlive/web/tasks/job/careful/index.mjs';
import {
  almostIn,
  asEnter,
  cameInstead,
  inWords,
  isCopied,
  isCopy,
  isStillHere,
  notChosen,
  notMeant,
  notSaid,
  speaksOf,
  workedAlready,
} from '../../../apps/vlive/web/tasks/job/careful/meant.mjs';
import { counted, extremes, listedWords, nthWord, offers, wordsOf } from '../../../apps/vlive/web/tasks/job/facts/finds.mjs';
import { factsOf, remember } from '../../../apps/vlive/web/tasks/job/facts/index.mjs';
import { addressOf, closedEntry, entriesOn, spelledOtherwise, wrongMail } from '../../../apps/vlive/web/tasks/job/facts/mail.mjs';
import { inTheseLetters, moreOf, similarBoxes, twoPeople, wayTo, withoutPicture } from '../../../apps/vlive/web/tasks/job/facts/more.mjs';
import { pairing, pairsIn, pairsLeft } from '../../../apps/vlive/web/tasks/job/facts/pairs.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

const OWNED_FILES = [
  'apps/vlive/web/tasks/job/careful/index.mjs',
  'apps/vlive/web/tasks/job/careful/meant.mjs',
  'apps/vlive/web/tasks/job/facts/finds.mjs',
  'apps/vlive/web/tasks/job/facts/index.mjs',
  'apps/vlive/web/tasks/job/facts/mail.mjs',
  'apps/vlive/web/tasks/job/facts/more.mjs',
  'apps/vlive/web/tasks/job/facts/pairs.mjs',
  'tests/apps/zero_regex/job_careful.test.mjs',
];

function mkControls(items) {
  let n = 0;
  return items.map(([kind, name, extra = {}], idx) => {
    const passive = kind === 'text' || kind === 'picture' || kind === 'scroll area' || kind.startsWith('drawn');
    const usable = extra.n ?? !passive;
    if (usable) n += 1;
    const identity = usable ? { n, tag: String.fromCharCode(64 + n) } : { n: 0 };
    return { kind, name, now: '', value: '', of: '', place: '', x: 100, y: 40 * (idx + 1), w: 50, h: 20, ...identity, ...extra };
  });
}

test('AST scanner confirms 0 regexes and <= 450 lines across all 7 Territory-6 files and this test file', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.totals.zeroRegexSuiteSites, 0);
  for (const rel of OWNED_FILES) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const scanned = scanJsSource(src, rel);
    assert.deepEqual(scanned.sites, [], `expected 0 regexes in ${rel}`);
    assert.equal(report.byFile.get(rel), 0, `auditZeroRegex must report 0 sites for ${rel}`);
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.equal(lines <= 450, true, `${rel} has ${lines} lines (limit 450)`);
  }
});

test('careful/index uses OutcomeIR, ValueConstraint, DOM control fields, and Intl.Segmenter across languages', () => {
  const navControls = [
    { n: 1, tag: 'A', kind: 'link', name: 'Inicio', marked: true, now: '' },
    { n: 2, tag: 'B', kind: 'link', name: 'Externe', leaves: true, now: '' },
    { n: 3, tag: 'C', kind: 'button', name: '設定', leads: true, now: '' },
    { n: 4, tag: 'D', kind: 'link', name: '뒤로', isBack: true, now: '' },
  ];
  const q = whereDone('The job: Mute notifications.\n\nThe picture shows the page.', navControls);
  assert.equal(typeof q, 'string');
  assert.equal(q.includes('picture shows'), false);
  assert.equal(linkIn({ page: 'C' }, navControls), navControls[2]);
  assert.equal(linkIn('{"page":"A"}', navControls), undefined);
  assert.equal(linkIn('{"page":"B"}', navControls), undefined);
  assert.equal(isElsewhere(navControls[2]).includes('設定'), true);

  // Structured notFoundOnPage & targetGone flags work language-independently (e.g. Korean/Arabic/Japanese)
  const hint = notHere({ do: 'done', notFoundOnPage: true, why: '이 페이지에 없습니다.' }, navControls, []);
  assert.equal(hint?.why.includes('C. button "設定"'), true);
  assert.equal(notHere({ do: 'done', notFoundOnPage: true, targetGone: true, why: '삭제 완료' }, navControls, []), undefined);
  assert.equal(notHere({ do: 'scroll', dy: 200, notFoundOnPage: true }, [...navControls, { kind: 'scroll area', moreBelow: true }], []), undefined);

  // stoodOn recognizes structured OutcomeIR NAVIGATED without English result strings
  const navPast = [
    { said: 'click button "設定"', result: '', held: false },
    { said: 'click button "알림 끄기"', result: '', held: false },
    { said: 'click button "홈"', result: '', held: false, outcome: asOutcomeIR({ code: 'NAVIGATED' }) },
  ];
  assert.equal(stoodOn(['알림 끄기'], navPast, navControls).includes('C. button "設定"'), true);

  // notTriedAgain & demanded honor structured OutcomeIR prerequisite refusals and retryable notices
  const prereqOutcome = { ...asOutcomeIR({ code: 'REFUSED', refusedReason: '날짜를 먼저 선택하세요.' }), requiresPrerequisite: true };
  const pastRefused = [{ said: 'click button "예약"', result: '', held: false, outcome: prereqOutcome }];
  assert.equal(notTriedAgain(pastRefused)?.why.includes('날짜를 먼저 선택하세요.'), true);
  assert.equal(demanded(pastRefused, 'click button "예약"').includes('날짜를 먼저 선택하세요.'), true);
  const retryablePast = [{ said: 'click button "예약"', result: '', held: false, outcome: { ...prereqOutcome, retryable: true } }];
  assert.equal(demanded(retryablePast, 'click button "예약"'), '');

  // notSaved uses DOM keepsChanges & unsavedSince fields as well as localized labels
  const unsavedBtn = { n: 1, tag: 'A', kind: 'button', name: '저장', keepsChanges: true, unsavedSince: 'not pressed yet since "이름" was changed' };
  assert.equal(notSaved([unsavedBtn]).includes('저장'), true);

  // asChoice supports structured options/value and selectedOption
  const structuredDrop = { n: 2, tag: 'B', kind: 'dropdown', name: 'Idioma', value: 'Inglés', options: ['Inglés', 'Español', 'Francés'] };
  assert.deepEqual(asChoice({ do: 'click', on: 2, selectedOption: 'Español', why: 'Elegir español' }, [structuredDrop]), {
    do: 'type',
    on: 2,
    text: 'Español',
    why: 'Elegir español',
  });
  assert.equal(asChoice({ do: 'click', on: 2, why: 'I set it to "Francés".' }, [structuredDrop]).text, 'Francés');

  // Structured ValueConstraint satisfaction in saysAlready and numeric boundary protection in takesBack
  const volCtrl = { n: 5, tag: 'E', kind: 'slider', name: 'Volume', value: '2' };
  const volEq2 = asValueConstraint({ targetLabel: 'Volume', kind: 'number', operator: 'eq', numberValue: 2 });
  assert.equal(saysAlready({ constraint: volEq2, target: volCtrl }, '').includes('"2"'), true);
  assert.equal(saysAlready({ constraint: volEq2, target: { ...volCtrl, value: '2.5' } }, ''), '');
  assert.equal(saysAlready({ constraint: volEq2, target: { ...volCtrl, value: '12' } }, ''), '');
  assert.equal(saysAlready({ constraint: volEq2, target: { ...volCtrl, value: '0.2' } }, ''), '');

  const counterSaid = 'click the cell in row "Row 1", column "Count" ("2")';
  const counterPast = [{ said: 'click the cell in row "Row 1", column "Count" ("1")', result: 'the page changed: row "Row 1", column "Count" now says "2"', held: false }];
  assert.equal(takesBack(counterPast, { do: 'click', on: 7 }, counterSaid, 'Set row 1 count to 3.', { kind: 'cell' }), undefined);
  assert.equal(wantsTwice({ allowRepeat: true }), true);
  assert.equal(TAKES_BACK.test({ undoes: true }), true);

  // Completion helpers
  assert.deepEqual(partsIn({ parts: ['ouvrir l’onglet, sauf les archives'] }), ['ouvrir l’onglet, sauf les archives']);
  assert.deepEqual(openIn({ open: [2] }, ['part A', 'part B']), ['part B']);
  assert.equal(isMade('The job: test').includes('JSON'), true);
  assert.equal(whichIsTrue('The job: test').includes('{"true": 1}'), true);
  assert.equal(isEachDone('The job: test', ['a', 'b']).includes('1. a'), true);
  assert.equal(isUnmade({ done: false }), true);
  assert.equal(isSecond({ true: 2 }), true);
  assert.equal(isMissing('Missing item.\n{"done": false}').includes('Missing item.'), true);
  assert.equal(marksAt([{ said: 's', result: 'the page changed: the drawing looks different there now', held: false, at: [10, 10] }], { x: 11, y: 11 }, 's').isOn, true);
  assert.equal(hasAllThere({ do: 'click', on: 1, alreadyComplete: true, why: 'It is already done, nothing is missing and I press optional badge.' }, [{ n: 1, kind: 'button', name: 'Optional badge' }]).includes('nothing is missing'), true);
  assert.equal(takesAway({ do: 'click', on: 1 }, [{ n: 1, kind: 'button', name: 'Remove from list', of: 'Harbour tour', undoes: true }], 'Add the harbour tour.').includes('takes back'), true);
});

test('careful/meant handles Korean space tokens, Japanese scripts, European diacritics, ValueConstraints, and DOM isFocused', () => {
  // Korean (Hangul) is space-delimited, NOT misrouted as unspaced Chinese; Japanese and Chinese work accurately
  assert.equal(speaksOf('파란 머그컵 담아 주세요', '파란 머그컵'), true);
  assert.equal(speaksOf('파란 머그컵 담아 주세요', '빨간 접시'), false);
  assert.equal(almostIn('따뜻한 클립 램프 담아줘', '하얀 클립 램프'), '따뜻한 클립 램프');
  assert.equal(speaksOf('新しいタブで東京ホテルを開く', '東京ホテル'), true);
  assert.equal(speaksOf('Abrir nueva pestaña para Café', 'cafe'), true);
  assert.equal(speaksOf('Update the product catalog', 'Product catalogue'), true);

  const krRow = [
    { n: 1, tag: 'A', kind: 'button', name: '담기', of: '하얀 클립 램프', now: '' },
    { n: 2, tag: 'B', kind: 'button', name: '담기', of: '따뜻한 클립 램프', now: '' },
  ];
  const krDoubt = notMeant({ do: 'click', on: 1 }, krRow, '따뜻한 클립 램프 담아줘.');
  assert.equal(krDoubt?.isAway, false);
  assert.equal(krDoubt?.why.includes('B'), true);

  // Structured ValueConstraint in notChosen works for any language without English heuristics
  const jpDropdown = [{ n: 1, tag: 'A', kind: 'dropdown', name: '曜日', options: ['選択してください', '木曜日', '金曜日'], value: '選択してください' }];
  const jpConstraint = asValueConstraint({ targetLabel: '曜日', kind: 'text', textValue: '金曜日', negated: false });
  assert.equal(notChosen(jpDropdown, { constraints: [jpConstraint] }).includes('金曜日'), true);
  assert.equal(notChosen([{ ...jpDropdown[0], value: '金曜日' }], { constraints: [jpConstraint] }), '');

  // Live page_reader.js <select> output: value & now both carry 'chosen: ...; options: ...' while options: [...] is present without chosen
  const liveSelect = {
    n: 1,
    tag: 'A',
    kind: 'dropdown',
    name: 'Due day',
    value: 'chosen: Please select; options: Please select, Thursday, Friday',
    now: 'chosen: Please select; options: Please select, Thursday, Friday',
    options: ['Please select', 'Thursday', 'Friday'],
  };
  assert.deepEqual(parseDropdownState(liveSelect), {
    chosen: 'Please select',
    options: ['Please select', 'Thursday', 'Friday'],
    optionsText: 'Please select, Thursday, Friday',
  });
  const dueFriday = asValueConstraint({ targetLabel: 'Due day', kind: 'text', textValue: 'Friday', negated: false });
  assert.equal(notChosen([liveSelect], 'Set the due day to Friday.').includes('"Friday"'), true);
  assert.equal(notChosen([liveSelect], 'Set the due day to Friday.').includes('"Please select"'), true);
  assert.equal(notChosen([liveSelect], { constraints: [dueFriday] }).includes('"Friday"'), true);
  assert.equal(saysAlready({ constraint: dueFriday, target: liveSelect }, ''), '');
  const liveSelectedFriday = {
    ...liveSelect,
    value: 'chosen: Friday; options: Please select, Thursday, Friday',
    now: 'chosen: Friday; options: Please select, Thursday, Friday',
  };
  assert.equal(notChosen([liveSelectedFriday], 'Set the due day to Friday.'), '');
  assert.equal(notChosen([liveSelectedFriday], { constraints: [dueFriday] }), '');
  assert.equal(saysAlready({ constraint: dueFriday, target: liveSelectedFriday }, '').includes('"Friday"'), true);

  // asEnter uses DOM isFocused + search field kind without requiring English "has the cursor" text
  const searchField = { n: 1, tag: 'A', kind: 'search field', name: '검색', isFocused: true, enter: 'shows', now: '노트북' };
  assert.deepEqual(asEnter({ do: 'click', on: 1, why: 'I press Enter to run it.' }, [searchField]), {
    do: 'key',
    key: 'Enter',
    why: 'I press Enter to run it.',
  });
  assert.equal(isStillHere({ do: 'type', on: 1, text: 'x' }, [searchField, { n: 2, tag: 'B', kind: 'link', name: '장바구니' }], { n: 2, tag: 'B', kind: 'link', name: '장바구니' }), '');

  // notSaid, isCopy, isCopied, cameInstead, workedAlready (with OutcomeIR), and inWords
  const btns = [
    { n: 1, tag: 'A', kind: 'button', name: 'Borrow', of: 'Flute' },
    { n: 2, tag: 'B', kind: 'button', name: 'Borrow', of: 'Violin' },
  ];
  assert.equal(notSaid({ do: 'click', on: 2, why: 'I click "Borrow" for "Flute".' }, btns).includes('That is A'), true);
  const pastDone = [{ said: 'click button "Borrow" for "Flute"', result: 'the page changed', held: false, why: 'The user requested the flute score from the shelf.' }];
  assert.equal(isCopy('The user requested the flute score from the shelf.\n{"do":"click","on":"A"}', pastDone, 'click button "Borrow" for "Flute"'), true);
  assert.equal(isCopied({ why: 'So: click button "Borrow" for "Flute" (the page changed)' }, 'click button "Borrow" for "Violin"', pastDone).includes('done already'), true);
  assert.equal(
    cameInstead(
      { do: 'click', on: 1 },
      [{ n: 1, tag: 'A', kind: 'button', name: 'Return', of: 'Flute', undoes: true, x: 10, y: 40 }],
      [{ said: 'click button "Borrow" for "Flute"', result: 'the page changed: in sight now: "Return"', held: false }],
    )?.why.includes('came in place of'),
    true,
  );
  assert.equal(
    workedAlready('click button "Save"', [{ said: 'click button "Save"', result: 'the page changed: in sight now: "Saved ✓"', held: false, outcome: asOutcomeIR({ code: 'OK' }) }])?.includes('Saved ✓'),
    true,
  );
  assert.equal(
    workedAlready('click button "Save"', [{ said: 'click button "Save"', result: 'the page changed: in sight now: "Saved ✓"', held: false, outcome: asOutcomeIR({ code: 'REFUSED' }) }]),
    undefined,
  );
  assert.equal(inWords('So: click button "Borrow" for "Violin"', btns, { letters: true })?.on, 2);
});

test('facts modules (finds, index, mail, more, pairs) operate at 0 regexes with ValueConstraints, DOM fields, and Unicode tokens', () => {
  // pairs.mjs: structured & prose pairing + DOM checked boolean + submit button
  const pairControls = mkControls([
    ['checkbox', 'serene', { checked: true, now: 'on' }],
    ['checkbox', 'reply', { checked: false, now: 'off' }],
    ['checkbox', 'start', { checked: true, now: 'on' }],
    ['button', 'Enviar', { type: 'submit' }],
  ]);
  const pairJob = { written: 'Select words similar to serene, response and click Enviar.', similarWords: ['serene', 'response'] };
  assert.deepEqual(wordsOf(pairJob), ['serene', 'response']);
  assert.equal(listedWords(pairJob, [pairControls[0], pairControls[2]])[0].differs, false);
  assert.equal(typeof pairing(pairJob, pairControls), 'string');
  const parsedPairs = pairsIn({ pairs: [['serene', 'serene'], ['response', 'reply']] }, pairJob, pairControls);
  assert.deepEqual(parsedPairs, [['serene', 'serene'], ['response', 'reply']]);
  const left = pairsLeft(parsedPairs, { job: pairJob, things: pairControls, ref: (c) => c.tag });
  assert.equal(left?.differs, true);
  assert.equal(left?.text.includes('"reply" (B)'), true);

  // finds.mjs: counted, offers (with OutcomeIR), extremes, nthWord
  const drawnPage = mkControls([
    ['drawn circle', '', { n: false, colour: 'red', w: 10, h: 10 }],
    ['drawn rect', '', { n: false, colour: 'red', w: 32, h: 32 }],
    ['button', '1'],
  ]);
  assert.equal(counted({ job: { countedQuery: { words: 'small red shapes', size: 'small', colour: 'red', what: 'shape' } }, things: drawnPage, ref: (c) => c.tag })?.text.includes('"small red shapes"'), true);
  const flightPage = mkControls([
    ['text', '1h 20m'],
    ['button', 'Book for $420'],
    ['text', '55m'],
    ['button', 'Book for $510'],
  ]);
  assert.equal(extremes({ job: { extreme: { label: 'fastest', isMax: false, isTime: true } }, things: flightPage, ref: (c) => c.tag })[0]?.text.includes('55m, B'), true);
  assert.equal(nthWord({ job: { nthWord: 2 }, things: mkControls([['text', 'Café — crème brûlée.']]) })[0]?.text, 'Word 2 of the text is "crème".');

  const offerField = mkControls([['text field', 'City:', { now: 'it says "Osl"' }], ['item', 'Oslo, Norway']]);
  const offerPast = [{ said: 'type "Osl" into text field "City:"', result: 'the page changed: in sight now: "Oslo, Norway"' }];
  assert.equal(offers({ things: offerField, past: offerPast, ref: (c) => c.tag })[0]?.text.includes('Oslo, Norway'), true);
  const enterNoop = { said: 'press Enter', result: 'nothing changed', outcome: asOutcomeIR({ code: 'NO_CHANGE', changed: false }) };
  assert.equal(offers({ things: offerField, past: [...offerPast, enterNoop], ref: (c) => c.tag }).length, 1);

  // facts/index.mjs: double-space & negated ValueConstraints + pager remember
  const prefControls = mkControls([
    ['checkbox', 'Email updates', { checked: false, now: 'off' }],
    ['slider', 'Volume', { value: '12', now: '12' }],
  ]);
  const posEmail = asValueConstraint({ targetLabel: 'Email  updates', kind: 'option', selected: true, negated: false });
  const negEmail = asValueConstraint({ targetLabel: 'Email updates', kind: 'option', selected: true, negated: true });
  const volTwo = asValueConstraint({ targetLabel: 'Volume', kind: 'number', operator: 'eq', numberValue: 2, negated: false });
  assert.equal(factsOf({ job: 'Select Email  updates', controls: prefControls, constraints: [posEmail] }).some((f) => f.differs), true);
  assert.equal(factsOf({ job: 'Do not select Email updates', controls: prefControls, constraints: [negEmail] }).some((f) => f.differs), false);
  assert.equal(factsOf({ job: 'Set volume to 2', controls: prefControls, constraints: [volTwo] }).some((f) => f.differs), true);
  assert.equal(
    factsOf({ job: 'Set volume to 2', controls: [{ ...prefControls[1], value: '2.0', now: '2.0' }], constraints: [volTwo] }).some((f) => f.differs),
    false,
  );
  // Dropdown constraintFacts ignores unselected options inside value/now ('chosen: ...; options: ...') when options array is also attached
  const liveDrop = mkControls([
    [
      'dropdown',
      'Due day',
      {
        value: 'chosen: Please select; options: Please select, Thursday, Friday',
        now: 'chosen: Please select; options: Please select, Thursday, Friday',
        options: ['Please select', 'Thursday', 'Friday'],
      },
    ],
  ]);
  const dueFridayConstraint = asValueConstraint({ targetLabel: 'Due day', kind: 'text', textValue: 'Friday', negated: false });
  assert.equal(factsOf({ job: 'Set the due day to Friday.', controls: liveDrop, constraints: [dueFridayConstraint] }).some((f) => f.differs), true);
  const liveDropChosen = [
    {
      ...liveDrop[0],
      value: 'chosen: Friday; options: Please select, Thursday, Friday',
      now: 'chosen: Friday; options: Please select, Thursday, Friday',
    },
  ];
  assert.equal(factsOf({ job: 'Set the due day to Friday.', controls: liveDropChosen, constraints: [dueFridayConstraint] }).some((f) => f.differs), false);

  const seen = {};
  const page1 = mkControls([['link', 'Alpha'], ['link', '1', { place: 'number of a page', marked: true }]]);
  remember(seen, page1);
  assert.deepEqual(seen['1'], ['Alpha']);

  // mail.mjs: accented René and apostrophe O'Brien
  const inbox = mkControls([
    ['item', 'star', { of: 'René Bonjour' }],
    ['item', 'René Bonjour'],
    ['item', 'star', { of: "O'Brien Budget" }],
    ['item', "O'Brien Budget"],
  ]);
  assert.equal(entriesOn(inbox).length, 2);
  assert.equal(closedEntry({ job: { written: 'Forward the email from René to Ben.', mailAction: 'forward', senderHint: 'René' }, controls: inbox })[0]?.includes('René Bonjour'), true);
  const compose = mkControls([['item', 'send forward'], ['text field', 'to:', { now: "O'Brien" }]]);
  assert.equal(addressOf({ controls: compose, past: [], press: 'send forward' })?.whom, "O'Brien");
  assert.equal(spelledOtherwise({ controls: mkControls([['text field', 'to:', { now: 'Nanny' }]]), past: [], press: 'Send', names: ['Nani Hi'] }).length, 1);
  assert.equal(
    wrongMail({ job: { written: "Forward O'Brien's email to Ben.", mailAction: 'forward', senderHint: "O'Brien" }, controls: compose, past: [], entries: new Set(["O'Brien Budget"]), press: 'send forward' }).length,
    1,
  );

  // more.mjs: DOM opens=true sections, similarBoxes, wayTo, inTheseLetters, withoutPicture, twoPeople
  const sectionControls = mkControls([
    ['item', 'Section A', { opens: true, now: '', w: 80 }],
    ['item', 'Section B', { opens: true, now: '', w: 80 }],
  ]);
  const unopenedFact = moreOf({
    job: 'Expand the sections below and click on the link "Target".',
    controls: sectionControls,
    things: sectionControls,
    past: [],
    ref: (c) => c.tag,
    at: (c) => [c.name, c.tag],
  });
  assert.equal(unopenedFact[0]?.text.includes('"Section A" (A)'), true);
  assert.equal(similarBoxes({ job: pairJob, ref: (c) => c.tag, at: (c) => [c.name, c.tag] }, pairControls.slice(0, 3), [pairControls[0]]).length, 1);
  assert.equal(wayTo(2, { things: mkControls([['link', '2', { place: 'number of a page' }]]), ref: (c) => c.tag }), ' A opens page 2.');
  const caseLinks = mkControls([['link', 'urna'], ['link', 'Urna']]);
  assert.equal(inTheseLetters({ job: 'Click "Urna".', ref: (c) => c.tag, at: (c) => [c.name, c.tag] }, 'Urna', caseLinks).includes('capital and small'), true);
  const veganMenu = mkControls([
    ['picture', 'vegan', { of: 'Salad', n: false }],
    ['item', '-', { of: 'Salad' }],
    ['item', '+', { of: 'Salad' }],
    ['item', '-', { of: 'Bread' }],
    ['item', '+', { of: 'Bread' }],
  ]);
  assert.equal(
    withoutPicture(
      { job: 'Order 2 vegan items.', things: veganMenu, past: [{ said: 'click item "+" for "Bread"', result: 'the page changed' }], ref: (c) => c.tag },
      [{ name: 'Bread', amount: 1 }],
    )?.isSure,
    true,
  );
  assert.equal(twoPeople({ job: "Forward René O'Brien's email.", things: inbox }).length, 1);
});
