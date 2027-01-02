// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex & language-independence test suite for Territory 5 (`tasks/job/map/*` + `tasks/job/relational.mjs`).
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { beforeEach, test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { DAY, daysFacts, isCalendar, ORDINAL, weekdayIndexOf } from '../../../apps/vlive/web/tasks/job/map/days.mjs';
import { boardOf, changedIn, drawingFacts, isAlikeLook, isWhole, isYes, kindIn, lookIn, mapOf, thingsIn } from '../../../apps/vlive/web/tasks/job/map/drawing.mjs';
import { asThing, drawingsOn, gridLines, gridsOn, inGrids, isCell, isNowhere, mapRules, placed, spotIn } from '../../../apps/vlive/web/tasks/job/map/index.mjs';
import { aroundIt, inOrder, isAboutAmount, isAboutPlace, isBetween, isYou, namedIn, orderOnPlan, saysWhereIAm } from '../../../apps/vlive/web/tasks/job/map/order.mjs';
import { inTime, timeIn } from '../../../apps/vlive/web/tasks/job/map/times.mjs';
import { colouredIn, countedBack, countedDown, goesFromBottom, goesFromEnd, goesFurther, isAboutLack, isAboutRow, lacking, wantsRow, waysIn } from '../../../apps/vlive/web/tasks/job/map/ways.mjs';
import {
  areaRankControls,
  createEpisodicGraph,
  detectStateCycle,
  exclusionProgress,
  linkMediaToControls,
  nearestControls,
  recordRelationalStep,
  relationalFacts,
  resetTargetMemory,
  resolveGraphQuery,
  resolveSpatialChain,
  resolveTemporalReference,
} from '../../../apps/vlive/web/tasks/job/relational.mjs';
import { scanJsSource } from '../../../tools/check_zero_regex.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(THIS_FILE), '../../..');

const OWNED_FILES = [
  'apps/vlive/web/tasks/job/map/days.mjs',
  'apps/vlive/web/tasks/job/map/drawing.mjs',
  'apps/vlive/web/tasks/job/map/index.mjs',
  'apps/vlive/web/tasks/job/map/order.mjs',
  'apps/vlive/web/tasks/job/map/times.mjs',
  'apps/vlive/web/tasks/job/map/ways.mjs',
  'apps/vlive/web/tasks/job/relational.mjs',
  'tests/apps/zero_regex/job_map.test.mjs',
];

beforeEach(() => {
  resetTargetMemory();
});

test('all 8 Territory 5 files contain 0 regex sites and stay strictly within <= 450 lines', () => {
  for (const rel of OWNED_FILES) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const lineCount = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    const { sites, outboundSenders } = scanJsSource(src, rel);
    assert.deepEqual(sites, [], `${rel} must contain 0 regex sites`);
    assert.deepEqual(outboundSenders, [], `${rel} must contain 0 outbound regex senders`);
    assert.equal(lineCount <= 450, true, `${rel} has ${lineCount} lines (must be <= 450)`);
  }
});

test('relational.mjs resolves structured ReferenceSpec contracts across languages without English/Chinese keyword dependence', () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'button', name: 'Pequeño', colour: 'blue', of: '', x: 80, y: 100, w: 50, h: 24 },
    { n: 2, tag: 'B', kind: 'button', name: 'Gigante', colour: 'blue', of: '', x: 220, y: 100, w: 150, h: 64 },
    { n: 0, kind: 'picture', name: 'Orquídea', colour: '', of: '', x: 340, y: 100, w: 100, h: 70 },
    { n: 3, tag: 'C', kind: 'button', name: 'Comprar', colour: '', of: '', x: 340, y: 175, w: 90, h: 28 },
    { n: 4, tag: 'D', kind: 'checkbox', name: 'Option 1', colour: 'blue', checked: true, now: 'marked', of: '', x: 80, y: 240, w: 20, h: 20 },
    { n: 5, tag: 'E', kind: 'checkbox', name: 'Option 2', colour: 'red', checked: false, now: 'off', of: '', x: 80, y: 280, w: 20, h: 20 },
    { n: 6, tag: 'F', kind: 'checkbox', name: 'Option 3', colour: 'green', checked: false, now: 'off', of: '', x: 80, y: 320, w: 20, h: 20 },
    { n: 7, tag: 'G', kind: 'button', name: 'Submit', colour: '', now: '', of: '', x: 80, y: 380, w: 80, h: 30 },
  ];

  // 1. Japanese request + ReferenceSpec size rank (`largest`)
  const jaRank = areaRankControls(controls, {
    written: '一番大きい青いボタンをクリックしてください',
    turnIntent: { references: [{ scope: 'current_surface', relation: 'largest', anchorLabel: 'blue', controlRole: 'button' }] },
  });
  assert.equal(jaRank?.label, 'largest');
  assert.equal(jaRank?.control.tag, 'B');

  // 2. Spanish request + ReferenceSpec 2D media-to-control belonging (`below`)
  const esBelong = linkMediaToControls(controls, {
    scope: 'current_surface',
    relation: 'below',
    anchorLabel: 'Orquídea',
    controlRole: 'button',
  });
  assert.equal(esBelong?.control.tag, 'C');
  assert.equal(esBelong?.direction, 'below');

  // 3. French request + ReferenceSpec set exclusion (`excludeLabels`)
  const frExcl = exclusionProgress(controls, [], {
    scope: 'current_surface',
    relation: 'exclusion',
    controlRole: 'checkbox',
    excludeLabels: ['red'],
  });
  assert.deepEqual(frExcl?.matching.map((c) => c.tag), ['D', 'F']);
  assert.deepEqual(frExcl?.excluded.map((c) => c.tag), ['E']);
  assert.deepEqual(frExcl?.remaining.map((c) => c.tag), ['F']);

  // 4. Korean request + ReferenceSpec session_history (`first`, `last`, `previous`, `other`)
  recordRelationalStep({ step: { do: 'click', on: 'A' }, control: controls[0], controls, said: 'click button "Pequeño"', job: '1' });
  recordRelationalStep({ step: { do: 'click', on: 'C' }, control: controls[3], controls, said: 'click button "Comprar"', job: '2' });
  assert.equal(resolveTemporalReference(controls, { scope: 'session_history', ordinal: -1 })?.control.tag, 'C');
  assert.equal(resolveTemporalReference(controls, { scope: 'session_history', ordinal: 1 })?.control.tag, 'A');
  assert.equal(resolveTemporalReference(controls, { scope: 'session_history', relation: 'previous' })?.control.tag, 'A');
  assert.equal(resolveTemporalReference(controls, { scope: 'session_history', relation: 'other', anchorLabel: 'blue', controlRole: 'button' })?.control.tag, 'B');

  // 5. Cross-surface prior_surface recall via ReferenceSpec
  const graph = createEpisodicGraph();
  graph.observe([{ n: 0, kind: 'text', name: 'Flight JL407 — Gate 18B', of: '', x: 120, y: 80, w: 220, h: 30 }], { surfaceId: 'tab:airline', url: 'https://jal.example/status' });
  graph.observe(controls, { surfaceId: 'tab:notes', url: 'https://notes.example/' });
  const facts = relationalFacts({
    job: { written: 'メモにゲート番号を入力して', turnIntent: { references: [{ scope: 'prior_surface', anchorLabel: 'airline' }] } },
    controls,
    graph,
    surfaceId: 'tab:notes',
  });
  assert.equal(facts.some((f) => f.text.includes('Cross-surface recall (tab:airline)') && f.text.includes('Gate 18B')), true);

  // 6. 2D nearest vs furthest & cycle / pendingApply state edges
  const near = nearestControls(controls[0], controls.filter((c) => c.n));
  const far = nearestControls(controls[0], controls.filter((c) => c.n), 'furthest');
  assert.equal(near[0].control.tag, 'B');
  assert.equal(far[0].control.tag, 'G');
  assert.equal(resolveSpatialChain(controls, { scope: 'current_surface', relation: 'below', anchorLabel: 'Orquídea', controlRole: 'button' })?.control.tag, 'C');
  assert.equal(detectStateCycle(controls).cycle, false);
});

test('Intl.DateTimeFormat & Intl.RelativeTimeFormat power weekday, calendar, and time ordering across locales', () => {
  assert.equal(DAY.test('Tuesday'), true);
  assert.equal(DAY.test('Donnerstag'), true);
  assert.equal(DAY.test('mercredi'), true);
  assert.equal(DAY.test('miércoles'), true);
  assert.equal(DAY.test('周二'), true);
  assert.equal(DAY.test('火曜日'), true);
  assert.equal(DAY.test('화요일'), true);
  assert.equal(DAY.test('Prices'), false);
  assert.equal(weekdayIndexOf('Tuesday'), weekdayIndexOf('火曜日'));
  assert.equal(weekdayIndexOf('周四'), weekdayIndexOf('Donnerstag'));

  const calRows = Array.from({ length: 5 }, (_, w) => ({
    name: `W${w + 1}`,
    out: '',
    cells: Array.from({ length: 7 }, (_, d) => {
      const day = 7 * w + d + 1;
      return { column: d, n: 100 + day, text: day <= 31 ? (day === 10 ? '10 Dentist' : String(day)) : '', ...(day === 10 && { held: [10], beside: '10' }) };
    }),
  }));
  const grid = { kind: 'table', columns: ['月曜日', '火曜日', '水曜日', '木曜日', '金曜日', '土曜日', '日曜日'], heads: [], rows: calRows };
  assert.equal(isCalendar(grid), true);
  const jaFacts = daysFacts(grid, '2番目の火曜日を予約して');
  assert.equal(jaFacts.some((f) => f.includes('火曜日') && f.includes('2nd 9')), true);

  // Structured ReferenceSpec ordinal & offset on calendar
  const refFacts = daysFacts(grid, { written: 'Reservar', references: [{ relation: 'after', anchorLabel: 'Dentist' }] }, [calRows[1].cells[2]]);
  assert.equal(ORDINAL.test({ references: [{ ordinal: 2 }] }), true);
  assert.equal(Array.isArray(refFacts), true);

  // Time parsing & ordering parity
  assert.equal(timeIn('Today 09:45')?.kind, 'near');
  assert.equal(timeIn('2024-03-15')?.kind, 'date');
  assert.equal(timeIn('14.30 Uhr')?.value, 14 * 60 + 30);
  assert.equal(timeIn('下午2:30')?.value, 14 * 60 + 30);
  assert.equal(timeIn('We may be 3 people'), null);
  assert.equal(timeIn('10:00 CET'), null);
  assert.equal(timeIn('Lost glove Yesterday 20:05')?.kind, 'near');

  const ordered = inTime([
    { text: 'Today 11:32', where: 'A' },
    { text: 'Yesterday 20:05', where: 'B' },
    { text: 'Today 07:50', where: 'C' },
  ]);
  assert.equal(ordered.length, 1);
  assert.equal(ordered[0].includes('Yesterday 20:05 (B), Today 07:50 (C), Today 11:32 (A)'), true);
});

test('map/order.mjs, ways.mjs, drawing.mjs, and index.mjs preserve numeric, spatial, and canvas geometry invariants', () => {
  // Typed numeric ordering without regex
  const prices = inOrder([
    { text: '€ 1.250,50', where: '0' },
    { text: '85 €', where: '1' },
    { text: '900 € a week', where: '2' },
  ]);
  assert.deepEqual(prices, ['"€" from the lowest to the highest: 85 € (1), 900 € (2), €1.250,50 (0)']);
  assert.deepEqual(inOrder([{ text: 'Call 0555 01', where: '0' }, { text: 'Call 0444 02', where: '1' }, { text: 'Call 0777 03', where: '2' }]), []);
  assert.equal(isAboutAmount('Open the nest'), false);
  assert.equal(isAboutAmount({ turnIntent: { constraints: [{ kind: 'number', numberValue: 2 }] } }), true);
  assert.equal(isAboutPlace({ references: [{ relation: 'left_of', anchorLabel: 'Frank' }] }), true);
  assert.equal(isBetween({ references: [{ relation: 'between' }] }), true);
  assert.equal(saysWhereIAm("I'd like the one next to the bank"), false);
  assert.equal(saysWhereIAm({ references: [{ scope: 'self', relation: 'left_of' }] }), true);
  assert.equal(isYou({ text: 'Ida', isSelf: true }, ''), true);
  assert.equal(isYou('Ben: say thanks when you leave', ''), false);

  const places = [{ text: 'Mark' }, { text: 'Frank' }, { text: 'Will' }];
  assert.deepEqual(namedIn('Mark the seat left of Frank, it will be mine.', places).map((p) => p.text), ['Frank']);
  assert.deepEqual(waysIn({ references: [{ relation: 'above', anchorLabel: 'blue box' }] }), ['up']);
  assert.equal(goesFurther({ references: [{ relation: 'right_of', ordinal: 2 }] }), true);
  assert.equal(goesFromBottom({ references: [{ relation: 'from_bottom', ordinal: 2 }] }), true);
  assert.equal(goesFromEnd({ references: [{ relation: 'from_end', ordinal: -2 }] }), true);
  assert.equal(isAboutRow({ references: [{ scope: 'row', relation: 'all' }] }), true);
  assert.equal(wantsRow({ references: [{ scope: 'row', relation: 'all' }] }), true);
  assert.equal(isAboutLack({ references: [{ relation: 'without', excludeLabels: ['wifi'] }] }), true);
  assert.equal(colouredIn({ references: [{ anchorLabel: 'blue' }] }, [{ look: 'blue', hue: 'blue' }]).length, 1);
  assert.equal(countedBack({ references: [{ relation: 'from_right' }] }, ['1'], ['A', 'B']).length, 1);
  assert.equal(countedDown('the second sort', [{ name: '2', title: 'Kale' }, { name: '3', title: 'Leek' }], 'head').length, 1);
  assert.equal(lacking(['A; dog', 'B; dog', 'C', 'D; dog'].map((text, i) => ({ text, where: `p${i}` }))), 'Without "dog": p2');

  // Canvas & board 2D geometry
  assert.equal(kindIn('"parking bays"'), 'parking bays');
  assert.equal(kindIn('None.'), '');
  assert.equal(lookIn('{"ask": "Does this boat have a sail?"}'), 'Does this boat have a sail?');
  assert.equal(lookIn('{"ask": "Is this boat red?"}'), '');
  assert.equal(isWhole('[{"a": 1}]\n```'), true);
  assert.equal(isYes('Yes, clearly.'), true);
  assert.equal(isYes('No.'), false);
  assert.equal(isNowhere('There is no red gate in the picture.'), true);
  assert.deepEqual(spotIn('{"bbox_2d": [100, 200, 300, 400]}').map((v) => Math.round(v * 1000)), [200, 300]);

  const rawMap = '[{"bbox_2d": [100, 100, 130, 120], "text_content": "Toy"}, {"bbox_2d": [134, 100, 170, 120], "text_content": "Shop"}, {"bbox_2d": [300, 100, 360, 120], "text_content": "Caf\\u00e9"}]';
  const parsedMap = mapOf(rawMap, rawMap);
  assert.deepEqual(parsedMap.things.map((t) => t.name), ['Toy Shop', 'Café']);
  assert.equal(drawingFacts({ map: parsedMap, called: 'A' }, 'Click the shop to the right of the Toy Shop.')[0].includes('Café'), true);

  const lumaA = Array(64).fill(20);
  const lumaB = lumaA.map((v, idx) => (idx === 0 ? 90 : v));
  assert.equal(isAlikeLook(lumaA, lumaB, true), true);
  assert.equal(isAlikeLook(lumaA, lumaB, false), false);
  assert.equal(changedIn([{ name: 'x', box: [0, 0, 0.5, 0.5] }], lumaA, Array(64).fill(120)).length, 1);

  const boatsJson = `[${[0, 1, 2].flatMap((r) => [0, 1, 2].map((c) => `{"bbox_2d": [${100 + 200 * c}, ${100 + 250 * r}, ${160 + 200 * c}, ${180 + 250 * r}], "label": "boat"}`)).join(', ')}]`;
  const builtBoard = boardOf({ things: thingsIn(boatsJson), kind: 'boats', called: 'A' });
  assert.equal(builtBoard?.kind, 'board');
  assert.equal(isCell({ kind: 'cell' }), true);
  assert.equal(gridsOn([builtBoard]).length, 1);
  assert.equal(drawingsOn([{ n: 1, kind: 'drawing' }]).length, 1);
  assert.equal(mapRules([builtBoard]).includes('"row"'), true);
  assert.equal(inGrids([builtBoard]).size, 0);
  assert.equal(asThing({ on: 9, goal: { n: 9, kind: 'cell', name: 'Delete; all 14 drafts in it', of: 'row "1"' } }).name, 'Delete');
  assert.equal(gridLines(builtBoard, [builtBoard], 0, undefined, '').includes('board'), true);
  assert.deepEqual(placed({ do: 'click', on: '2,3' }, [builtBoard], []).spot?.at.map((v) => Math.round(v * 1000)), [530, 390]);
  assert.equal(aroundIt({ row: 0, column: 0, text: 'A', where: 'r1' }, [{ row: 0, column: 0, text: 'A', where: 'r1' }, { row: 0, column: 1, text: 'B', where: 'r2' }], false, { top: 0, rows: 1, left: 0, columns: 2 }).includes('B'), true);
  assert.equal(Boolean(orderOnPlan([{ row: 0, column: 0, text: '$10', where: 'c1' }, { row: 0, column: 1, text: '$5', where: 'c2' }, { row: 0, column: 2, text: '$20', where: 'c3' }])), true);
});
