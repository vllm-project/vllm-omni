// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// The switches `map` and `careful` of a browser job, without a browser: what the model reads of a table, where a step goes that
// names a cell or something in a drawing, and what the page makes of the answers to its two short questions.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { asChoice, isEachDone, isElsewhere, isStillOpen, linkIn, notSaved, notTriedAgain, openIn, partsIn, takesBack, whereDone } from '../../apps/vlive/web/tasks/job/careful/index.mjs';
import { gridLines, inGrids, isNowhere, locating, mapRules, placed, spotIn } from '../../apps/vlive/web/tasks/job/map/index.mjs';
import { inOrder, isAboutAmount, isAboutPlace, namedIn, orderOnPlan } from '../../apps/vlive/web/tasks/job/map/order.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { isInVain, isStuck } from '../../apps/vlive/web/tasks/job/replies.mjs';
import { inTime, timeIn } from '../../apps/vlive/web/tasks/job/map/times.mjs';
import { countedBack, lacking } from '../../apps/vlive/web/tasks/job/map/ways.mjs';
import { moment } from '../../apps/vlive/web/tasks/job/moment.mjs';
import { read, told } from '../../apps/vlive/web/tasks/job/steps.mjs';
import { whichParts } from '../../apps/vlive/web/models/index.mjs';

const fixes = { ...job.fixes, map: true, careful: true };
const cell = (column, n, text, more) => ({ column, n, text, ...more });
const table = {
  n: 0,
  kind: 'table',
  name: 'Prices',
  of: '',
  now: '',
  x: 100,
  y: 100,
  grid: {
    kind: 'table',
    columns: ['Fruit', 'May', 'June'],
    hasHead: true,
    heads: [0, 1, 2].map((column) => ({ column, n: 10 + column })),
    rows: [
      { name: 'Apple', out: '', cells: [cell(0, 20, 'Apple'), cell(1, 21, '3'), cell(2, 22, '')] },
      { name: 'Pear', out: '', cells: [cell(0, 30, 'Pear'), cell(1, 31, '5'), cell(2, 1, 'Buy', { tag: 'A' })] },
    ],
  },
};
const button = { n: 1, tag: 'A', kind: 'button', name: 'Buy', of: 'Pear', now: '', x: 5, y: 5 };
const cells = [20, 21, 22, 30, 31, 10, 11, 12].map((n) => ({ n, kind: 'cell', name: '', x: n, y: n }));
const drawing = { n: 2, tag: 'B', kind: 'drawing', name: 'Garden', of: '', now: '', x: 50, y: 50, w: 100, h: 100 };

const hasInLine = (text, ...parts) =>
  text.split('\n').some((line) => {
    let from = 0;
    for (const part of parts) {
      const at = line.indexOf(part, from);
      if (at === -1) return false;
      from = at + part.length;
    }
    return true;
  });

test('a table is told as rows and columns, with its empty cells and the letters inside', () => {
  const lines = gridLines(table, [table, button]);
  const lineList = lines.split('\n');
  assert.ok(lineList.includes('- table "Prices", 2 rows, columns: Fruit | May | June'));
  assert.ok(lineList.includes('  row "Apple": May: 3 | June: (empty)'));
  assert.ok(lineList.includes('  row "Pear": May: 5 | June: A. button "Buy"'));
  assert.deepEqual([...inGrids([table, button])], [1]);
});

test('a step goes to a cell by its row and column, and to the button that lies in it', () => {
  const at = (row, column) => placed({ do: 'click', row, column }, [table, button], cells);
  assert.equal(at('Apple', 'June').step.on, 22);
  assert.equal(at('apple', 'june').step.on, 22);
  assert.equal(at('Pear', 'June').step.on, 1);
  assert.equal(placed({ do: 'click', column: 'May' }, [table, button], cells).step.on, 11);
  assert.ok(at('Plum', 'May').why.includes('no row is called "Plum". The rows are "Apple", "Pear"'));
  assert.ok(at('Pear', 'July').why.includes('no such column. The columns are "Fruit", "May", "June"'));
});

test('something in a drawing is described, and the page looks for its place', () => {
  const step = { do: 'click', on: 2, what: 'the red gate' };
  assert.deepEqual(placed(step, [drawing], []).find, { drawing, what: 'the red gate' });
  assert.ok(placed({ do: 'click', on: 2 }, [drawing], []).why.includes('is a whole drawing. Say what to click in it'));
  assert.equal(locating('the red gate.'), 'Locate the object: the red gate.');
  assert.equal(locating('the red gate', true), 'Locate the object: the red gate. Answer with its bbox_2d as JSON.');
  assert.deepEqual(spotIn('{"bbox_2d": [100, 200, 300, 400]}').map((part) => Math.round(1000 * part)), [200, 300]);
  assert.equal(spotIn('The gate is on the left.'), null);
  assert.ok(isNowhere('There is no red gate in the image.'));
  assert.ok(!isNowhere('The gate is there.'));
});

test('the rules name only the ways of clicking that the page has something for', () => {
  assert.equal(mapRules([button]), '');
  assert.ok(mapRules([table]).includes('"row": "3", "column": "B"'));
  assert.ok(!mapRules([table]).includes('"what"'));
  assert.ok(mapRules([drawing]).includes('"what"'));
});

test('the new steps are read from an answer and told in words', () => {
  const step = read('It is the pear.\n{"do": "click", "row": "Pear", "column": "May"}', fixes, [table, button]);
  assert.deepEqual([step.do, step.row, step.column], ['click', 'Pear', 'May']);
  const { step: to, goal } = placed(step, [table, button], cells);
  assert.ok(told({ ...to, goal }, [table, button], fixes).includes('row "Pear", column "May"'));
});

const link = (n, tag, name) => ({ n, tag, kind: 'link', name, of: '', now: '', out: '', x: 1, y: 1 });
const situation = 'The job: Mute the chat.\n\nWhat can be seen now:\nA. link "Settings"\n\nThe picture shows the page now. The small red letters are ours, as in the list.\n\nWhat is the next step?';

test('before the first step the model is asked where the job is done, but only on a page that leads on', () => {
  const links = [link(1, 'A', 'Settings'), link(2, 'B', 'Help')];
  const question = whereDone(situation, links);
  assert.ok(question.includes('The job: Mute the chat.'));
  assert.ok(!question.includes('picture shows') && !question.includes('next step'));
  assert.equal(whereDone(situation, [button]), undefined);
  assert.equal(linkIn('In the settings.\n{"page": "A"}', links), links[0]);
  for (const answer of ['Here.\n{"page": "open"}', 'I cannot tell.', '{"page": "Z"}', undefined]) assert.equal(linkIn(answer, links), undefined);
  assert.equal(linkIn('{"page": "A"}', [button]), undefined);
  assert.ok(isElsewhere(links[0]).endsWith('on another page: A. link "Settings" opens it.'));
});

test('at “done” the model says which of the listed parts are still open', () => {
  assert.ok(whichParts('Fold it.').endsWith('The job: Fold it.'));
  assert.deepEqual(partsIn('{"parts": ["star all, except the bins", "tell the day, not Jonas"]}'), ['star all, except the bins', 'tell the day, not Jonas']);
  assert.deepEqual(partsIn('{"parts": ["not today, tomorrow", "note the plant"]}'), ['not today, tomorrow', 'note the plant']);
  for (const none of ['Two.', '{"parts": "one"}', undefined]) assert.deepEqual(partsIn(none), []);
  const parts = ['fold it', 'press Save'];
  const eachDone = isEachDone(situation, parts);
  assert.ok(eachDone.includes('has 2 parts:\n1. fold it\n2. press Save\n'));
  assert.ok(!eachDone.includes('picture shows') && !eachDone.includes('next step'));
  assert.deepEqual(openIn('Folded. {"open": [2]}', parts), ['press Save']);
  assert.deepEqual(openIn('{"open": ["2", 2, 7]}', parts), ['press Save']);
  assert.deepEqual(openIn('{"open": []}', parts), []);
  for (const unclear of ['All is done.', '{"open": ', '{"open": "press Save"}', '{"open": [1, 2]}', undefined]) assert.equal(openIn(unclear, parts), undefined);
  assert.ok(isStillOpen(['press Save']).endsWith('this part of the job is still open: press Save'));
});

test('a row or column that is written as a number or a list is understood, and a cell without a number is refused', () => {
  const at = (row, column) => placed({ do: 'click', row, column }, [table, button], cells);
  assert.equal(at('Apple', 2).step.on, 21);
  assert.equal(at(['Apple'], 'June').step.on, 22);
  assert.ok(at(3, true).why.includes('no row is called "3"'));
  const far = { ...table, grid: { ...table.grid, rows: [...table.grid.rows, { name: 'Fig', out: 'below', cells: [cell(0, undefined, 'Fig'), cell(1, undefined, '9')] }] } };
  assert.ok(placed({ do: 'type', row: 'Fig', column: 'May', text: '1' }, [far, button], cells).why.includes('too far away, scroll to it first'));
});

test('all tables together have one room for their rows out of sight', () => {
  const rows = Array.from({ length: 200 }, (_, at) => ({ name: `Row ${at}`, out: 'below', cells: [cell(0, undefined, `Row ${at}`), cell(1, undefined, 'x'.repeat(60))] }));
  const large = Array.from({ length: 6 }, (_, at) => ({ ...table, name: `Table ${at}`, grid: { ...table.grid, rows } }));
  const past = [];
  const words = moment({ job: 'Buy a pear.', written: 'Buy a pear.', spoken: false, past, controls: large, seen: {} }, fixes);
  assert.ok(words.length < 12000, `${words.length}`);
  assert.ok(words.includes('and 200 more rows'));
});

test('the link of the open page or of another website is not the page where the job is done', () => {
  assert.equal(linkIn('{"page": "A"}', [{ ...link(1, 'A', 'Settings'), now: 'marked' }]), undefined);
  assert.equal(linkIn('{"page": "A"}', [{ ...link(1, 'A', 'Shop'), leaves: true }]), undefined);
});

test('a small board is told whole, and its squares also go by "2,6"', () => {
  const squares = (row) => Array.from({ length: 3 }, (_, column) => ({ column, n: 30 + 3 * row + column, text: '', colour: row === 1 && column === 2 ? 'rgb(255, 0, 0)' : 'rgb(255, 255, 0)' }));
  const board = { n: 0, kind: 'board', name: '', of: '', out: '', x: 1, y: 1, grid: { kind: 'board', columns: ['1', '2', '3'], heads: [], rows: [0, 1].map((row) => ({ name: String(row + 1), out: '', cells: squares(row) })) } };
  const places = board.grid.rows.flatMap(({ name, cells: some }) => some.map(({ n, column }) => ({ n, kind: 'cell', name: '', of: `row "${name}", column "${column + 1}"` })));
  const words = moment({ job: 'Pin one.', written: 'Pin one.', spoken: false, past: [], controls: [board], seen: {} }, fixes);
  assert.ok(words.includes('row "2": 1: yellow | 2: yellow | 3: red'));
  for (const on of ['2,3', '(2, 3)', 'r2c3', 'row 2 column 3']) assert.equal(placed({ do: 'click', on }, [board], places).step.on, 35, on);
  assert.ok(placed({ do: 'click', on: '4' }, [board], places).why.includes('needs its row and column'));
});

test('cards are told as one line each, with what is in them', () => {
  const inCard = (id, title, at) => ({ group: 1, id, title, at, count: 3, layout: 'in 2 rows' });
  const thing = (n, tag, name, card) => ({ n, tag, kind: 'button', name, of: card.title, now: '', out: '', x: 1, y: 1, inCard: card });
  const [oak, fir, elm] = [inCard(1, 'Oak', 'row 1, 1st'), inCard(2, 'Fir', 'row 1, 2nd'), inCard(3, 'Elm', 'row 2, 1st')];
  const text = { n: 0, kind: 'text', name: '12 crowns', of: '', now: '', out: '', x: 1, y: 1, inCard: fir };
  const controls = [thing(1, 'A', 'Keep', oak), text, thing(2, 'B', 'Keep', fir), thing(3, 'C', 'Keep', elm)];
  const words = moment({ job: 'Keep one.', written: 'Keep one.', spoken: false, past: [], controls, seen: {} }, fixes);
  assert.ok(words.includes('- 3 entries in 2 rows:\n  row 1, 1st, "Oak": A. button "Keep"\n  row 1, 2nd, "Fir": 12 crowns | B. button "Keep"\n  row 2, 1st, "Elm": C. button "Keep"'));
});

test('in a table a step names its row, and what has only a sign is called by it', () => {
  const inRow = { ...button, name: 'Renew', of: '', place: 'the 2nd of 4', cell: { grid: 1, row: 'Pan', column: '3' } };
  // Seats without a name differ only in their column.
  assert.equal(told({ do: 'click', on: inRow.n }, [inRow], fixes), 'click button "Renew" in row "Pan", column "3"');
  assert.ok(told({ do: 'click', on: inRow.n }, [{ ...inRow, cell: { grid: 1, row: 'Pan', column: 'May' } }], fixes).endsWith('in row "Pan", column "May"'));
  assert.equal(told({ do: 'click', on: 5 }, [{ n: 5, kind: 'item', name: '', of: 'Buy paint', sign: 'small circle' }], fixes), 'click small circle for "Buy paint"');
});

test('with `careful` a step so far keeps the reason of the model', () => {
  const past = [{ said: 'click item "9:40"', result: 'it is marked now', why: 'The last free time is 9:40.' }];
  const words = (some) => moment({ job: 'Take the last free time.', written: '', spoken: false, past, controls: [button], seen: {} }, some);
  assert.ok(words(fixes).includes('- The last free time is 9:40. So: click item "9:40" (it is marked now)'));
  assert.ok(!words({ ...fixes, careful: false }).includes('So:'));
  // Once only, without a step that the model has copied into it, and not for what has done nothing.
  const lines = [['A', 'it is on now', 'It is A'], ['B', 'it is on now', 'It is A. So: click A'], ['C', 'nothing changed', 'It is C'], ['D', 'it is on now', 'It is D. So: click D']].map(([said, result, why]) => ({ said, result, why }));
  assert.ok(moment({ job: 'x', written: '', spoken: false, past: lines, controls: [button], seen: {} }, fixes).includes('- It is A. So: A (it is on now)\n- B (it is on now)\n- C (nothing changed)\n- It is D. So: D (it is on now)\n'));
});

test('at “done” the page itself says what was not saved, but never asks for a press that sends or deletes', () => {
  const save = { ...button, name: 'Save', of: '', keepsChanges: true, unsavedSince: 'not pressed yet since "Size" was changed', now: 'not pressed yet since "Size" was changed' };
  const unsaved = notSaved([save]);
  assert.ok(!unsaved.includes('\n') && unsaved.startsWith('not done yet: ') && unsaved.endsWith('button "Save" was not pressed yet since "Size" was changed'));
  for (const name of ['Send', 'Pay now', 'Delete', 'Submit', 'Place bid', 'Sign contract', 'Apply now', 'Valider', '提交']) {
    assert.equal(notSaved([{ ...save, name, keepsChanges: false, asks: true }]), '');
  }
  assert.equal(notSaved([button]), '');
});

test('the page tells what lies around the names of the job, also two rows further, and only if the job is about a place', () => {
  const rows = ['Leek', 'Kale', 'Peas', 'Onion'].map((name, at) => ({ name: String(at + 1), out: '', cells: [cell(0, 10 + at, String(at + 1)), cell(1, 20 + at, name), cell(2, 30 + at, `${[2.4, 1.2, 3, 0.9][at]}`)] }));
  const crops = { n: 0, kind: 'table', name: 'Crops', out: '', x: 1, y: 1, grid: { kind: 'table', columns: ['Nr', 'Crop', 'Price'], heads: [], rows } };
  const told = (job) => gridLines(crops, [crops], 0, undefined, job);
  assert.ok(told({ written: 'Click the one two rows below leek.', references: [{ relation: 'below', ordinal: 2, anchorLabel: 'Leek' }] }).includes('Named in the job: row "1", "Leek". Above it nothing; below it row "2", "Kale", 2 rows below row "3", "Peas", 3 rows below row "4", "Onion"'));
  assert.ok(told({ written: 'Click the cheapest.', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).includes('"Price" from the lowest to the highest: 0.9 (row "4", Onion), 1.2 (row "2", Kale), 2.4'));
  const leek = told('Click the leek.');
  assert.ok(!leek.includes('Named') && !leek.includes('lowest'));
});

test('“the third from the top” is counted without the names of the columns, and among those that the job names', () => {
  const texts = [['Crop', 'Packets', 'By'], ['Beetroot', '12', 'Orla'], ['Runner beans', '8', 'Tamsin'], ['Leek', '15', 'Orla'], ['Kale', '22', 'Orla'], ['Swede', '9', 'Tamsin']];
  const rows = texts.map((row, at) => ({ name: String(at + 1), out: '', cells: [cell(0, 10 + at, String(at + 1)), ...row.map((text, column) => cell(column + 1, 20 + 10 * at + column, text))] }));
  const sheet = { n: 0, kind: 'table', name: 'Order', out: '', x: 1, y: 1, grid: { kind: 'table', columns: ['', 'A', 'B', 'C'], heads: [], rows } };
  const told = (job) => gridLines(sheet, [sheet], 0, undefined, job);
  assert.ok(told({ written: 'Bei der dritten Sorte von oben „neu“ eintragen.', references: [{ ordinal: 3 }] }).includes('Counted from the top, without the names of the columns in row "1": 1st row "2", Beetroot; 2nd row "3", Runner beans; 3rd row "4", Leek; 4th row "5", Kale'));
  assert.ok(told({ written: 'Click the second one by Tamsin.', references: [{ ordinal: 2 }] }).includes('Counted from the top, only the rows with "Tamsin" in "C": 1st row "3", Runner beans; 2nd row "6", Swede'));
  for (const job of [{ written: 'Click the third row.', references: [{ scope: 'row', ordinal: 3 }] }, 'Click the leek.']) assert.ok(!told(job).includes('Counted from the top'));
});

test('only numbers of one kind are put in order, no times, codes, dates or phone numbers', () => {
  const order = (...texts) => inOrder(texts.map((text, at) => ({ text, where: String(at) })));
  assert.deepEqual(order('since 1991 · dog', 'since 1980', 'since 2004'), ['"since" from the earliest to the latest: 1980 (1), 1991 (0), 2004 (2)']);
  assert.deepEqual(order('€ 1.250,50', '85 €', '900 € a week'), ['"€" from the lowest to the highest: 85 € (1), 900 € (2), €1.250,50 (0)']);
  for (const texts of [['3 March', '1 March', '2 March'], ['at 12:30', 'at 9:15', 'at 10:00'], ['Call 0555 01', 'Call 0444 02', 'Call 0777 03'], ['1 bag', '2 bags', '3 cats'], ['5 min', '6 min', '7 min']]) assert.deepEqual(order(...texts), []);
  assert.deepEqual(
    [
      isAboutPlace('Trag mich für den Yogakurs ein'),
      isAboutPlace({ references: [{ relation: 'left_of' }] }),
      isAboutAmount('Open the nest'),
      isAboutAmount({ turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }),
    ],
    [false, true, false, true],
  );
});

test('the person’s own place is told with what lies around it, and a column letter never presses a cell by chance', () => {
  const words = [['Ola', 'Mia', 'free'], ['Ida; you live here, since 2002', 'Ben: say thanks when you leave', '']];
  const rows = words.map((row, at) => ({
    name: String(at + 1),
    out: '',
    cells: row.map((text, column) => cell(column, 1 + 3 * at + column, text, at === 1 && column === 0 ? { isSelf: true } : undefined)),
  }));
  const seats = { n: 0, kind: 'table', name: 'House', out: '', x: 1, y: 1, grid: { kind: 'table', columns: ['A', 'B', 'C'], heads: [], rows } };
  const places = rows.flatMap(({ cells: some }) => some.map(({ n, text }) => ({ n, kind: 'cell', name: text })));
  assert.ok(placed(read('{"do":"click","on":"B"}', fixes, [seats]), [seats], places).why.includes('needs its row and column'));
  assert.ok(moment({ job: 'x', written: { scope: 'self' }, spoken: false, past: [], controls: [seats], seen: {}, note: '' }, { map: true }).includes('own place: row "2", column "A"'));
});

test('a cell with several things in it is not clicked in its middle, where “Delete” could lie', () => {
  const inside = ['Edit', 'Delete for good', 'Hide'].map((name, at) => ({ ...button, n: 1 + at, tag: 'ABC'[at], name, of: '' }));
  const files = (held) => ({ ...table, grid: { ...table.grid, columns: ['File', 'Actions'], heads: [], rows: [{ name: 'Oak', out: '', cells: [cell(0, 20, 'Oak'), cell(1, 21, 'Edit Delete for good Hide', { held })] }] } });
  const at = (held) => placed({ do: 'click', row: 'Oak', column: 'Actions' }, [files(held), ...inside], cells);
  assert.ok(at([1, 2, 3]).why.includes('holds A. button "Edit", B. button "Delete for good", C. button "Hide". Say which by its letter'));
  assert.equal(at([1]).step.on, 1);
  // The letter of one of them in place of its column, but not of a button that stands in another row or outside.
  const byLetter = (row, column) => placed({ do: 'click', row, column }, [files([1, 2]), ...inside], cells);
  assert.equal(byLetter('Oak', 'A').step.on, 1);
  for (const [row, column] of [['Oak', 'C'], ['Elm', 'A']]) {
    const why = byLetter(row, column).why;
    assert.ok(why.includes('no such column') || why.includes('no row is called'));
  }
});

test('a score such as 2-1 is the cell that says so, and only on a board a square', () => {
  const rows = ['2-1', '1-2'].map((score, at) => ({ name: String(at + 1), out: '', cells: [cell(0, 20 + at, String(at + 1)), cell(1, 30 + at, score)] }));
  const games = { ...table, grid: { ...table.grid, columns: ['Nr', 'Score'], rows } };
  const said = rows.flatMap(({ cells: some }) => some.map(({ n, text }) => ({ n, kind: 'cell', name: text })));
  assert.equal(placed({ do: 'click', on: '2-1' }, [games], said).step.on, 30);
  assert.equal(placed({ do: 'click', on: '2-2' }, [games], said).step.on, '2-2');
});

test('the page puts numbers in order only if it can read each of them', () => {
  const order = (...texts) => inOrder(texts.map((text, at) => ({ text, where: 'ABCDE'[at] })))[0] ?? '';
  const ends = (...texts) => {
    const line = order(...texts);
    let out = '';
    for (let i = 0; i + 2 < line.length; i += 1) {
      if (line[i] === '(' && line[i + 1] >= 'A' && line[i + 1] <= 'E' && line[i + 2] === ')') {
        out += line.slice(i, i + 3);
        i += 2;
      }
    }
    return out;
  };
  assert.equal(ends('-5 °C', '3 °C', '7 °C', '1 °C'), '(A)(D)(B)(C)');
  assert.equal(ends('1 h 10 min', '20 min', '45 min', '30 min'), '(B)(D)(C)(A)');
  assert.equal(ends('$1500000', '$900000', '$950000'), '(B)(C)(A)');
  assert.ok(order('$10', 'Free', '$30', '$20', '$15').endsWith('without such a number: B, "Free"'));
  assert.equal(ends('1.250 kg', '2 kg', '3.5 kg', '1 kg'), '(D)(A)(B)(C)');
  assert.ok(order('1200 €', '1500 €', '1100 €').includes('lowest'));
  for (const texts of [
    ['$100 $60', '$90', '$70', '$85'],
    ['Room 2 100 €', 'Room 5 300 €', 'Hall 90 €', 'Den 50 €'],
    ['1.250 kg', '2 kg', '980 kg', '1 kg'],
    ['12 pm', '1 pm', '3 pm', '2 pm'],
    ['700 MB', '1.5 GB', '3 GB', '2 GB'],
  ]) assert.equal(order(...texts), '', texts.join());
  assert.equal(inOrder(['1.250', '2', '0.75'].map((text) => ({ text, where: text })), 'kg')[0], '"kg" from the lowest to the highest: 0.75 (0.75), 1.250 (1.250), 2 (2)');
});

const house = (rows, columns) => {
  const lines = rows.map((row, at) => ({ name: row[0].text ?? row[0], out: '', cells: row.map((one, column) => cell(one.column ?? column, 1 + 9 * at + column, one.text ?? one, one.text && one)) }));
  const plan = { n: 0, kind: 'table', name: 'House', of: '', out: '', x: 1, y: 1, grid: { kind: 'table', columns, heads: [], rows: lines } };
  return (written) => gridLines(plan, [plan], 0, undefined, written);
};

test('beside a place the page says nothing it isn’t sure of', () => {
  const flats = ['Floor', 'Flat A', 'Flat B', 'Flat C'];
  const merged = house([['2nd', { text: 'Ann', column: 1 }, { text: 'Lee family', column: 2, wide: 2 }], ['1st', 'Cleo', 'Dan', 'Eve']], flats);
  assert.ok(hasInLine(merged({ written: 'The one above Eve.', references: [{ relation: 'above', anchorLabel: 'Eve' }] }), '"Eve". Above it row "2nd", column "Flat B", "Lee family"; below it nothing; left of it ', '"Dan"; right of it nothing'));
  assert.ok(merged({ written: 'The one left of Ann.', references: [{ relation: 'left_of', anchorLabel: 'Ann' }] }).includes('left of it the first cell of the row, "2nd"'));
  assert.ok(!house([['2nd', 'Ann'], ['1st', 'Cleo', 'Dan', 'Eve']], flats)({ written: 'The one above Eve.', references: [{ relation: 'above', anchorLabel: 'Eve' }] }).includes('Above it'));
  const listed = house([['Oak', '4', 'x'], ['Rare trees'], ['Fir', '9', 'y']], ['Tree', 'Size', 'Place']);
  assert.ok(listed({ written: 'The one below Oak.', references: [{ relation: 'below', anchorLabel: 'Oak' }] }).includes('below it row "Rare trees", "Rare trees", 2 rows below row "Fir", "Fir"'));
});

test('a name counts only where the job means it', () => {
  const names = (written, ...texts) => namedIn(written, texts.map((text) => ({ text }))).map(({ text }) => text);
  const seats = ['Mark', 'Ann', 'Will', 'Frank'];
  assert.deepEqual(names('Mark the seat left of Frank, it will be mine.', ...seats), ['Frank']);
  assert.deepEqual(names('Mark is on the left.', ...seats), ['Mark']);
  assert.deepEqual(names('the seat left of frank', ...seats), ['Frank']);
  assert.deepEqual(names('李明华旁边的座位', '李明', '李明华', '王芳'), ['李明华']);
});

test('places with the same number are told together', () => {
  const at = ['85 €', '70 €', '85 €', '90 €'].map((text, column) => ({ text, row: 0, column, where: `column "${column + 1}"` }));
  const { ofAll, besides, inRow } = orderOnPlan(at);
  assert.ok(hasInLine(ofAll, 'lowest "€": 70 € ', ', highest: 90 € '));
  assert.ok(hasInLine(besides(at[0]), 'the next lower is 70 € ', ', the next higher is 90 € '));
  assert.ok(inRow(0, (column) => `${column + 1}`).includes('lowest "€": 70 € (2), highest: 90 € (4)'));
  assert.ok(besides(at[1]).includes('the next lower is none, the next higher is 85 € (column "1", "85 €" and column "3", "85 €")'));
  assert.equal(orderOnPlan(at.map((one) => ({ ...one, text: '85 €' }))).ofAll, '');
});

const step = (said, result, more) => ({ said, result, ...more });
test('a second click that would only take the first one back is held, unless the job asks for it', () => {
  const seat = (words) => `click the cell in row "2", column "C" ("${words}")`;
  const past = [step(seat('Ida'), 'the page changed: row "2", column "C" is marked now')];
  const click = { do: 'click', on: 30 };
  const [again] = [takesBack(past, click, seat('Ida ✓'), 'Mark the seat of Ida.')];
  assert.equal(again.why, 'not clicked again: it is marked already, and a second click would take that back. If nothing else is left to do, say that the job is done');
  assert.ok(again.isSure);
  for (const repeatJob of [{ text: 'Click the seat of Ida twice.', allowRepeat: true }, { text: '把它点3次', turnIntent: { requested_quantity: 3 } }]) {
    assert.equal(takesBack(past, click, seat('Ida'), repeatJob), undefined);
  }
  assert.equal(takesBack(past, click, seat('Ida').replace('"C"', '"D"'), 'Mark the seat of Ida.'), undefined);
  const star = 'click button "Star" for "Oak"';
  // Of a button nobody knows what the second click does, nor of the day of a calendar, where a journey can end on the day it begins.
  const held = (result, more = {}, said = star) => takesBack([step(said, result)], click, said, 'Star Oak.', { ...button, ...more });
  assert.deepEqual([held('the page changed: it is on now').isSure, held('the page changed: it is on now', { kind: 'switch' }).isSure, held('the page changed: it is open now', { kind: 'item' }).isSure], [false, true, false]);
  assert.equal(held('the page changed: row "2", column "C" is marked now', {}, seat('17')).isSure, false);
  assert.ok(held('the page changed: it is on now', { kind: 'radio' }).why.includes('would change nothing'));
  for (const result of ['the page changed: it is no longer marked', 'the page changed: new in sight: "3"', 'nothing changed']) assert.equal(held(result), undefined, result);
  const bus = 'click "the bus" in drawing "Street"';
  const at = (x, last) => takesBack([step(bus, 'the page changed: the drawing looks different there now', { at: last })], { ...click, x, y: 50, spot: { what: 'the bus' } }, bus, '');
  assert.deepEqual([at(100, [103, 52])?.isSure, at(100, [160, 52]), at(100)], [false, undefined, undefined]);
});

test('a cell that is switched on and off is noticed, whatever words it has by then', () => {
  const at = (words) => `click the cell in row "2", column "3" ("${words}")`;
  const marks = [step(at('Ida'), 'the page changed: row "2", column "3" is marked now'), step(at('Ida ✓'), 'the page changed: row "2", column "3" is no longer marked')];
  assert.ok(isInVain(marks, at('Ida'), fixes));
  assert.ok(!isInVain(marks, at('Ida').replace('"3"', '"4"'), fixes));
  const words = [step(at('free'), 'the page changed: row "2", column "3" now says "taken"'), step(at('taken'), 'the page changed: row "2", column "3" now says "free"')];
  assert.ok(isInVain(words, at('free'), fixes));
  assert.ok(isInVain([step('click "x" in drawing "D"', 'the page changed: the drawing looks different there now'), step('click "x" in drawing "D"', 'the page changed: the drawing looks as it was before')], 'click "x" in drawing "D"', fixes));
  assert.ok(!isStuck(marks, at('Ida')));
});

test('a click that the page has refused is remembered at “done” until it is tried again', () => {
  const join = 'click button "Join"';
  const refused = step(join, 'nothing changed; the page says: "Please read the rules. You have to tick them first."', {
    outcome: { code: 'REFUSED', requiresPrerequisite: true, refusedReason: 'Please read the rules. You have to tick them first.' },
  });
  const told = notTriedAgain([refused, step('click link "Rules"', 'the page changed: another page opened')]);
  assert.deepEqual([told.place, told.why], [join, 'not done yet: click button "Join" was answered with "Please read the rules. You have to tick them first.", and it was not tried again since']);
  assert.equal(notTriedAgain([refused, step(join, 'the page changed: no longer in sight: "Join"')]), undefined);
  assert.ok(notTriedAgain([refused, step(join, 'not done yet: something', { held: true })]));
  const isRefusal = (words, requiresPrerequisite) =>
    Boolean(notTriedAgain([step(join, `the page changed; the page says: "${words}"`, { outcome: { code: requiresPrerequisite ? 'REFUSED' : 'OK', requiresPrerequisite, refusedReason: words } })]));
  for (const words of ['Choose a size first.', 'Bitte wählen Sie zuerst eine Größe.', '请先选择尺寸']) assert.ok(isRefusal(words, true), words);
  for (const words of ['Thank you! Please check your inbox first.', '预约成功，请带身份证']) assert.ok(!isRefusal(words, false), words);
});

test('a click on a dropdown becomes the choice that the model has named', () => {
  const size = { n: 4, tag: 'D', kind: 'dropdown', name: 'Size', of: '', now: 'chosen: Small; options: Small, Large, Very large; not pressed yet since "Colour" was changed' };
  const chosen = (why, more = {}) => asChoice({ do: 'click', on: 4, why, ...more }, [size]);
  assert.deepEqual(chosen('The size has to be "Large".'), { do: 'type', on: 4, text: 'Large', why: 'The size has to be "Large".' });
  assert.equal(chosen('I set it to Very large.', { selectedOption: 'Very large' }).text, 'Very large');
  assert.equal(chosen('It is "Small" now, but the job needs a big one, so I change it from "Small" to "Large".').text, 'Large');
  assert.equal(chosen('The best fit is the "Very large" option.').text, 'Very large');
  const none = ['I open the sizes.', 'It is "Small" now.', 'To "Large" or to "Very large"?', 'Now the "Colour".', 'Do not choose Large here.'];
  for (const why of none) assert.equal(chosen(why).do, 'click', why);
  assert.equal(asChoice({ do: 'click', on: 1, why: 'to "Large"' }, [button]).do, 'click');
});

test('buttons of a menu lead to other pages as well as links', () => {
  const tab = { ...button, n: 3, tag: 'C', name: 'Settings', of: '', leads: true };
  const whereTabLine = whereDone(situation, [tab]).split('\n').at(-1);
  assert.ok(hasInLine(whereTabLine, 'one of the links or buttons above opens? ', ' letter of the link or button.') && whereTabLine.endsWith(' letter of the link or button.'));
  assert.equal(linkIn('{"page": "C"}', [tab]), tab);
  assert.equal(whereDone(situation, [{ ...tab, now: 'marked' }]), undefined);
  assert.ok(isElsewhere(tab).includes('button "Settings" opens it'));
});

test('a cell with a dropdown is set by its row and column, and one that can be used itself is clicked beside its things', () => {
  const inside = [{ ...button, n: 1, tag: 'A', kind: 'dropdown', name: 'Shift' }, { ...button, n: 2, tag: 'B', name: 'Clear' }];
  const plan = (more) => ({ ...table, grid: { ...table.grid, columns: ['Name', 'Mon'], heads: [], rows: [{ name: 'Ada', out: '', cells: [cell(0, 20, 'Ada'), cell(1, 21, 'Early Clear', { held: [1, 2], beside: '17', ...more })] }] } });
  const go = (step, more) => placed({ row: 'Ada', column: 'Mon', ...step }, [plan(more), ...inside], cells);
  assert.equal(go({ do: 'type', text: 'Late' }).step.on, 1);
  assert.ok(go({ do: 'click' }).why.includes('Say which by its letter'));
  assert.equal(go({ do: 'click' }, { isUsed: true }).step.on, 21);
  assert.equal(go({ do: 'click' }, { isUsed: true, held: [2] }).step.on, 21);
  assert.equal(go({ do: 'click' }, { isUsed: true, held: [2], beside: '' }).step.on, 2);
  assert.ok(gridLines(plan({ isUsed: true }), [plan({ isUsed: true }), ...inside]).includes('can be clicked too, by its row and column'));
  assert.ok(!gridLines(plan(), [plan(), ...inside]).includes('can be clicked too'));
});

test('in a month where only the entries can be clicked, the row and column of a day mean its entry', () => {
  const entry = { ...button, n: 1, tag: 'A', name: 'Choir 18:00' };
  const month = (isUsed) => ({ ...table, grid: { ...table.grid, columns: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri'], heads: [], rows: [{ name: '', out: '', cells: [1, 2, 3, 4, 5].map((day, at) => cell(at, 20 + at, day === 3 ? '3 Choir 18:00' : `${day}`, day === 3 ? { held: [1], beside: '3', isUsed } : {})) }] } });
  const go = (isUsed) => placed({ do: 'click', column: 'Wed', row: '' }, [month(isUsed), entry], cells).step.on;
  assert.equal(go(undefined), 1);
  assert.equal(go(true), 22);
});

test('the page goes two ways at once, also from a place that has only a colour', () => {
  const paint = { r: 'rgb(255, 0, 0)', y: 'rgb(255, 255, 0)', b: 'rgb(0, 0, 255)' };
  const rows = ['yry', 'yyb', 'yyy'].map((line, at) => ({ name: String(at + 1), out: '', cells: [...line].map((one, column) => cell(column, 1 + 3 * at + column, '', { colour: paint[one] })) }));
  const board = { n: 0, kind: 'board', name: '', of: '', out: '', x: 1, y: 1, grid: { kind: 'board', columns: ['1', '2', '3'], heads: [], rows } };
  const told = (job) => gridLines(board, [board], 0, undefined, job);
  assert.ok(hasInLine(told({ written: 'Click the one below the one to the right of the red square.', colour: 'red', ways: ['down', 'right'], references: [{ relation: 'below', anchorLabel: 'red' }] }), 'Named in the job: row "1", column "2", "red". ', 'below it and one to the right row "2", column "3", "blue"'));
  assert.ok(!told({ written: 'Click the one below the red square.', colour: 'red', ways: ['down'], references: [{ relation: 'below', anchorLabel: 'red' }] }).includes('one to the right'));
  assert.ok(!told({ written: 'Click below the yellow one.', colour: 'yellow', ways: ['down'] }).includes('Named in the job'));
  for (const job of ['Click below the dark red one.', { written: 'Click below the grey one.', colour: 'grey', ways: ['down'] }]) assert.ok(!told(job).includes('Named in the job'));
  // From one place to the next, however wide it is, and nothing where the two ways round end elsewhere.
  const flats = ['Flat 1', 'Flat 2', 'Flat 3', 'Flat 4'];
  const seats = house([[{ text: 'Ada', column: 0 }, { text: 'Ben', column: 1, wide: 2 }, { text: 'Cleo', column: 3 }], ['Dan', 'Eve', 'Finn', 'Gus']], flats);
  assert.ok(seats({ written: 'Two to the right of Ada.', references: [{ relation: 'right_of', ordinal: 2, anchorLabel: 'Ada' }] }).split('\n').some((line) => line.endsWith('; 2 to the right of it row "Ada", column "Flat 4", "Cleo"')));
  assert.ok(!seats({ written: 'The one below the one to the right of Ada.', ways: ['down', 'right'], references: [{ relation: 'below', anchorLabel: 'Ada' }] }).includes('one to the right'));
  const belowLeftCleo = seats({ written: 'The one below the one to the left of Cleo.', ways: ['down', 'left'], references: [{ relation: 'below', anchorLabel: 'Cleo' }] });
  assert.ok(belowLeftCleo.includes('Below it row "Dan"') || belowLeftCleo.includes('below it row "Dan", column "Flat 4", "Gus"'));
});

test('what is counted from the other side, or has something missing, is told by the page', () => {
  assert.deepEqual(countedBack({ references: [{ relation: 'from_right' }] }, ['1'], ['A', 'B', 'C']), ['Counted from the right, the columns are 1st "C", 2nd "B", 3rd "A"']);
  assert.deepEqual(countedBack({ references: [{ relation: 'from_end', ordinal: -2 }] }, ['Oak', 'Fir'], ['A', 'B']), ['Counted from the bottom, the rows are 1st "Fir", 2nd "Oak"']);
  assert.deepEqual(countedBack({ fromBottom: true }, ['甲', '乙'], []), ['Counted from the bottom, the rows are 1st "乙", 2nd "甲"']);
  assert.deepEqual(countedBack({ references: [{ relation: 'right_of' }] }, ['1', '2'], ['A', 'B']), []);
  const homes = ['Ann; since 2001 · dog', 'Ben; since 1990 · dog', 'Cleo; since 1995', 'Dan; since 2010 · dog', 'Eve; since 2012 · dog'].map((text, at) => ({ text, where: `flat ${at + 1}` }));
  assert.equal(lacking(homes), 'Without "dog": flat 3');
  assert.equal(lacking(homes.slice(0, 3)), '');
  const third = (text) => lacking(homes.map((one, at) => (at === 2 ? { ...one, text } : one)));
  for (const text of ['Cleo; dog: 2', 'Cleo; Dog, cat', 'Cleo; with his whole family; do…']) assert.equal(third(text), '', text);
  // In a list the first column only names its rows.
  const rooms = ['Alder', 'Birch', 'Cedar', 'Elm'].map((name, at) => ({ name, out: '', cells: [cell(0, 1 + 2 * at, name), cell(1, 2 + 2 * at, 'Desk; Wifi')] }));
  const list = { ...table, grid: { kind: 'table', columns: ['Room', 'Offers'], heads: [], rows: rooms } };
  assert.ok(!gridLines(list, [list], 0, undefined, 'Take the room with no wifi.').includes('Without'));
});

test('days of a calendar are told by their weekday', () => {
  const days = Array.from({ length: 5 }, (_, week) => ({ name: String(week + 1), out: '', cells: Array.from({ length: 7 }, (_, at) => 7 * week + at - 1).map((day, at) => cell(at, 100 + 7 * week + at, String(day < 1 ? 30 + day : day > 31 ? day - 31 : day))) }));
  const month = { ...table, name: 'May', grid: { kind: 'table', columns: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], heads: [], rows: days } };
  const told = (job) => gridLines(month, [month], 0, undefined, job);
  assert.ok(told('Book the second Tuesday.').includes('The days "Tue" of this month: 1st 7 (row "2"), 2nd 14 (row "3")'));
  assert.ok(told('Book the first Wednesday.').includes('The days "Wed" of this month: 1st 1 (row "1"), 2nd 8'));
  assert.ok(!told('Book the 14th.').includes('of this month'));
  // The words beside a day are not its number, and of two months in one table the page says nothing.
  const change = (at, more) => ({ ...month, grid: { ...month.grid, rows: days.map((row, week) => ({ ...row, cells: row.cells.map((one, day) => (7 * week + day === at ? { ...one, ...more } : one)) })) } });
  const second = (plan, job = 'Book the third Tuesday.') => gridLines(plan, [plan], 0, undefined, job);
  assert.ok(second(change(15, { text: '14 Club 1 event', beside: '14 1 event', held: [1] })).includes('3rd 21 (row "4")'));
  assert.ok(second({ ...month, grid: { ...month.grid, columns: ['周一', '周二', '周三', '周四', '周五', '周六', '周日'] } }, '预订第二个周二').includes('The days "周二" of this month: 1st 7'));
  assert.ok(!second(change(15, { text: '3 free' })).includes('of this month'));
  const both = { ...month, grid: { ...month.grid, rows: [...days, ...days.map((row) => ({ ...row, name: `${row.name}b` }))] } };
  assert.ok(!second(both).includes('of this month'));
});

test('the days of a calendar follow each other in time, with the weeks counted in the first column', () => {
  const on = { 5: 'Vet Mia · 9:00', 12: 'Club Leo · 10:00', 17: 'Choir Ann · 18:00', 20: 'Market Mia · 8:00', 29: 'Dentist Leo · 15:00' };
  const day = (one, at, week) => (one < 1 || one > 31 ? cell(at, 200 + 8 * week + at, '') : cell(at, 200 + 8 * week + at, on[one] ? `${one} ${on[one]}` : `${one}`, on[one] && { held: [one], beside: `${one}` }));
  const rows = Array.from({ length: 5 }, (_, week) => ({ name: `W${week + 1}`, out: '', cells: [cell(0, 100 + week, `W${week + 1}`), ...Array.from({ length: 7 }, (_, at) => day(7 * week + at + 1, at + 1, week))] }));
  const month = (change = (one) => one) => ({ ...table, name: 'July', grid: { kind: 'table', columns: ['Week', 'Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'], heads: [], rows: rows.map((row) => ({ ...row, cells: row.cells.map(change) })) } });
  const told = (job, plan = month()) => gridLines(plan, [plan], 0, undefined, job);
  assert.ok(told({ written: 'Mark what comes right after the Club.', references: [{ relation: 'after', anchorLabel: 'Club' }] }).includes('In time after day 12 (row "W2", column "Fri"), "Club Leo · 10:00" comes day 17 (row "W3", column "Wed"), "Choir Ann · 18:00"'));
  assert.ok(hasInLine(told({ written: 'Mark what comes right before the Vet.', references: [{ relation: 'before', anchorLabel: 'Vet' }] }), 'before day 5 ', ' comes nothing more'));
  assert.ok(told({ written: 'Mark what is 5 days after the Club.', dayOffset: 5, references: [{ relation: 'after', anchorLabel: 'Club' }] }).includes('5 days later is day 17 (row "W3", column "Wed"), "Choir Ann · 18:00"'));
  assert.ok(told({ written: 'Mark what is 3 days before the Market.', dayOffset: 3, references: [{ relation: 'before', anchorLabel: 'Market' }] }).includes('3 days earlier is day 17'));
  assert.ok(told({ written: 'Zwei Wochen nach dem Vet, was ist da?', dayOffset: 14, references: [{ relation: 'after', anchorLabel: 'Vet' }] }).includes('14 days later is day 19 (row "W3", column "Fri"), nothing on it'));
  assert.ok(told({ written: 'Choir 之后再过三天，那天有什么？', dayOffset: 3, references: [{ relation: 'after', anchorLabel: 'Choir' }] }).includes('3 days later is day 20'));
  assert.ok(told({ written: 'The week after the Vet, take the last thing.', references: [{ scope: 'week', relation: 'after', anchorLabel: 'Vet' }] }).includes('the week after it is row "W2", with 12 "Club Leo · 10:00" from its first day to its last'));
  assert.ok(hasInLine(told({ written: 'Star the second thing from the end of the month.', references: [{ relation: 'from_end', ordinal: -2 }] }), 'Counted from the end of the month: 1st day 29 ', '"Dentist Leo · 15:00"; 2nd day 20 '));
  assert.ok(hasInLine(told({ written: 'Star the third appointment.', ordinal: 3 }), 'Counted from the beginning of the month: 1st day 5 ', '; 2nd day 12 ', '; 3rd day 17 '));
  assert.ok(hasInLine(told({ written: 'Book the fourth Thursday.', ordinal: 4 }), 'The days "Thu" of this month: ', '4th 25 (row "W4")'));
  assert.ok(!told({ written: 'Book the fourth Thursday.', ordinal: 4 }).includes('Counted from'));
  // With two things on one day nobody knows which of them comes first.
  const two = month((one) => (one.held?.[0] === 17 ? { ...one, held: [17, 18], text: '17 Choir Ann Yoga Ben' } : one));
  for (const job of [
    { written: 'Mark what comes right after the Club.', references: [{ relation: 'after', anchorLabel: 'Club' }] },
    { written: 'Star the third appointment.', ordinal: 3 },
  ]) {
    const line = told(job, two);
    assert.ok(!line.includes('In time') && !line.includes('Counted from'));
  }
});

test('of several kinds of numbers on a shelf the one that the job is about is put in order', () => {
  const shelf = house([['Top', 'Oats; 500 g; $9', 'Rice; 900 g; $2', 'Salt; 100 g; $4'], ['Bottom', 'Tea; 50 g; $7', 'Jam; 300 g; $5', { text: 'Honey; 400 g; $8; Your usual', column: 3, isSelf: true }]], ['', '1', '2', '3']);
  assert.ok(shelf({ written: 'Take the cheapest one on the top shelf.', unitKind: '$', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).split('\n').some((line) => line.endsWith('In this row the lowest "$": $2 (2), highest: $9 (1)')));
  assert.ok(shelf({ written: 'Take the heaviest one on the top shelf.', unitKind: 'g', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).split('\n').some((line) => line.endsWith('In this row the lowest "g": 100 (3), highest: 900 (2)')));
  const dearer = shelf({ written: 'On this shelf only one is cheaper than the Honey, take the dearer one.', unitKind: '$', references: [{ scope: 'row', relation: 'all', anchorLabel: 'Honey' }], turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } });
  assert.ok(dearer.includes('In its row, "$" lower: $7 (1), $5 (2); higher: none') || dearer.includes('In its row, "$" lower: $5 (2), $7 (1); higher: none'));
  assert.ok(hasInLine(shelf({ written: 'Take the most.', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }), '"g"', '; lowest "$"'));
  const years = house([['Top', 'Lee; since 1990', 'Kim; since 2004', 'Roy; since 1985'], ['Bottom', 'Diaz; since 1999', 'Moss; since 2011', 'Ito; since 2001']], ['', 'A', 'B', 'C']);
  assert.ok(years({ written: 'Who moved in next after the Lee family?', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).includes('the next later is 1999 (row "Bottom", column "A", "Diaz")'));
  assert.ok(!years({ written: 'Who lives right of the Lee family?', references: [{ relation: 'right_of', anchorLabel: 'Lee' }] }).includes('1999 ('));
  for (const job of [
    { written: 'Take the second one from the right.', references: [{ relation: 'from_right', ordinal: 2 }] },
    { written: 'Take what is between the Oats and the Salt.', references: [{ relation: 'between' }] },
    'Take the Rice from the top shelf.',
  ]) assert.ok(!shelf(job).includes('lowest'));
  assert.ok(shelf({ written: 'Take what is between the Oats and the Salt.', references: [{ relation: 'between' }] }).includes('Between these two: row "Top", column "2", "Rice; 900 g; $2"'));
  assert.ok(hasInLine(shelf({ written: 'Take the one left of my usual.', scope: 'self', references: [{ scope: 'self', relation: 'left_of' }] }), 'The person\'s own place: row "Bottom", column "3"', 'left of it row "Bottom", column "2", "Jam"'));
  assert.ok(!shelf('Take the one left of the usual honey.').includes('own place'));
});

test('among the rows that the job names by a word the numbers are put in order for themselves', () => {
  const rows = [['Ann', 'waiting', '4'], ['Ben', 'served', '9'], ['Cleo', 'waiting', '7'], ['Dan', 'served', '1'], ['Eve', 'waiting', '5'], ['Finn', 'served', '2']].map((row, at) => ({ name: row[0], out: '', cells: row.map((text, column) => cell(column, 1 + 3 * at + column, text)) }));
  const queue = { ...table, grid: { kind: 'table', columns: ['Name', 'Status', 'Bags'], heads: [], rows } };
  assert.ok(gridLines(queue, [queue], 0, undefined, { written: 'Who has the most bags of those still waiting?', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).includes('Only the rows with "waiting" in "Status": "Bags" from the lowest to the highest: 4 (row "Ann", waiting), 5 (row "Eve", waiting), 7 (row "Cleo", waiting)'));
  const open = { ...queue, grid: { ...queue.grid, rows: rows.map((row) => ({ ...row, cells: row.cells.map((one) => ({ ...one, text: one.text === 'served' ? 'open' : one.text })) })) } };
  assert.ok(!gridLines(open, [open], 0, undefined, 'Open the one with the most bags.').includes('Only the rows'));
});

test('times are put in order only where nobody could doubt it', () => {
  const order = (...texts) => inTime(texts.map((text, at) => ({ text, where: 'ABCDE'[at] })))[0] ?? '';
  assert.equal(order('Today 07:50', 'Today 11:32', 'Yesterday 20:05', 'Mon 09:00'), 'Times from the earliest to the latest: Yesterday 20:05 (C), Today 07:50 (A), Today 11:32 (B); without such a time: D');
  assert.ok(order('9:30 pm', '10:15 am', '1 pm').includes('10:15 am (B), 1 pm (C), 9:30 pm (A)'));
  assert.ok(order('12.01.2024', '3. März 2024', '2023-12-30').includes('2023-12-30 (C), 12.01.2024 (A), 3. März 2024 (B)'));
  assert.ok(order('今天 18:30', '明天 9:00', '昨天 20:00').includes('昨天 20:00 (C), 今天 18:30 (A), 明天 9:00 (B)'));
  for (const texts of [['Mon 08:15', 'Tue 07:00', 'Wed 06:00'], ['12:00 to 13:00', '10:00 to 11:00', '9:00 to 9:30'], ['30 December', '4 January', '2 December'], ['1 Decke', '2 Mark', '3 Junge'], ['08:00', '09:00', '10:00']]) assert.equal(order(...texts), '', texts.join());
  assert.ok(order('下午2:30', '上午9:00', '下午8:00', '上午11:00').includes('上午9:00 (B), 上午11:00 (D), 下午2:30 (A), 下午8:00 (C)'));
  assert.ok(order('18 Uhr', '9 Uhr', '14.30 Uhr').includes('9 Uhr (B), 14.30 Uhr (C), 18 Uhr (A)'));
  const unsure = [
    ['3/14/2025 10:15 AM', '3/15/2025 8:05 AM', '3/12/2025 6:30 PM'],
    ['14.03. 18:30', '15.03. 9:30', '12.03. 10:00'],
    ['12 may 18:30', '12 dec 18:30', '3 may 9:00'],
    ['lun. 14:00', 'mié 09:00', 'Mo., 14:00'],
    ['週一 14:00', '礼拜一 13:00', '週二 9:00'],
    ['Week 2, 9:00', 'Week 1, 11:00', 'Week 3, 8:00'],
    ['12:30 de la tarde', '5:00 de la tarde', '9:00 de la mañana'],
    ['10:30', '1:15', '4:30', '11:45'],
    ['11:30 AM', '2:00', '3:00 PM'],
    ['3:45', '1:02:33', '12:10', '8:20'],
    ['22:00', '01:00', '23:30', '02:00'],
    ['22:15', '06:10 +1', '21:00'],
    ['20 Nov', '5 Dec', '8 March'],
    ['Today', 'Today 09:00', 'Yesterday 10:00'],
    ['open until 22:00', 'open until 18:00', 'open until 20:00'],
    ['10:00 CET', '09:30 GMT', '11:15 CET'],
  ];
  for (const texts of unsure) assert.equal(order(...texts), '', texts.join());
  const messages = ['House rules (pinned) Mon 08:15', 'Renske Oort Ladder to borrow? Today 07:50', 'Free moving boxes Today 11:32', 'Lost glove Yesterday 20:05', 'Piano lessons Yesterday 12:10'];
  assert.ok(order(...messages).includes('Yesterday 12:10 (E), Yesterday 20:05 (D), Today 07:50 (B), Today 11:32 (C); without such a time: A'));
  assert.equal(timeIn('We may be 3 people'), null);
});

test('when all of a page was seen without the thing, the model is asked again where the job is done', async () => {
  const [asked, notes, seen] = [[], [], []];
  const list = [{ ...button, name: 'Add', of: '', id: 1, w: 9, h: 9, out: '', value: '', place: '' }, { ...link(2, 'B', 'Settings'), id: 2, w: 9, h: 9, value: '', place: '' }];
  const screen = { controls: list, cells: [], heard() {}, look: async () => list, shown: () => 'p', take: async (step) => ({ over: false, result: step.do === 'scroll' ? 'the page was scrolled, the end is reached' : 'the page changed: another page opened' }) };
  const agent = new Agent({
    screen,
    task: { ...job, fixes },
    send() {},
    recorded: () => ['sound'],
    end() {},
    note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async (parts) => {
      const words = (parts.after ?? parts.before).at(-1).text;
      const kind = words.endsWith('What is the next step?') ? 'next' : words.includes('Where on this website') ? 'where' : 'other';
      asked.push(kind);
      if (kind === 'next') seen.push(words.includes('done on another page: B'));
      const nth = asked.filter((one) => one === kind).length;
      if (kind === 'where') return nth === 1 ? '{"page": "open"}' : '{"page": "B"}';
      return kind === 'next' ? ['{"do": "scroll", "dy": 100}', '{"do": "click", "on": "B"}', '{"do": "done"}'][Math.min(nth, 3) - 1] : 'none';
    },
  });
  await agent.typed('Paint every box green from now on');
  assert.equal(asked.filter((kind) => kind === 'where').length, 2);
  assert.deepEqual(seen.slice(0, 3), [false, true, false]);
});

// Plays a job on a page with two buttons. `says` answers the questions: which parts, which are open, and what is next.
async function play(says, more = async () => {}) {
  const [asked, notes] = [[], []];
  const both = ['Add milk', 'Add eggs'].map((name, at) => ({ ...button, n: 1 + at, tag: 'AB'[at], name, of: '', id: at, w: 9, h: 9, out: '', value: '', place: '' }));
  let clicks = 0;
  const screen = { controls: both, cells: [], heard() {}, look: async () => both, shown: () => 'p', take: async () => ({ over: false, result: `the page changed: ${(clicks += 1)}` }) };
  const kindOf = (words) => (words.endsWith('What is the next step?') ? 'next' : words.startsWith('Which parts') ? 'parts' : words.includes('"open"') ? 'open' : 'other');
  const agent = new Agent({
    screen,
    task: { ...job, fixes },
    send() {},
    recorded: () => ['sound'],
    end() {},
    note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async (parts, signal) => {
      const kind = kindOf((parts.after ?? parts.before).at(-1).text);
      asked.push(kind);
      const answer = await says(kind, asked.filter((one) => one === kind).length, agent);
      signal.throwIfAborted();
      if (answer === undefined) throw new Error('no answer');
      return answer;
    },
  });
  await agent.typed('Add milk and add eggs');
  await more(agent);
  return { asked, clicks: () => clicks, held: notes.filter(({ kind, does }) => kind === 'held' && does.includes('still open')).map(({ does }) => does) };
}
const stepOrDone = (count) => (count === 1 ? '{"do": "click", "on": "A"}' : count === 3 ? '{"do": "click", "on": "B"}' : '{"do": "done"}');
const PARTS = '{"parts": ["add milk", "add eggs"]}';

test('answers that change from one open part to the other come to an end', async () => {
  const { clicks, held } = await play((kind, count) => ({ next: stepOrDone(count), parts: PARTS, open: `{"open": [${(count % 2) + 1}]}` })[kind] ?? 'none');
  assert.equal(held.length, 2);
  assert.ok(clicks() <= 3, `${clicks()} clicks`);
});

test('without an answer to which parts a job has, it is asked again', async () => {
  const { asked, held } = await play((kind, count) => ({ next: stepOrDone(count), parts: count > 2 ? PARTS : undefined, open: '{"open": [2]}' })[kind] ?? (kind === 'parts' ? undefined : 'none'), (agent) => agent.typed('go on'));
  assert.ok(asked.filter((kind) => kind === 'parts').length > 1);
  assert.deepEqual(held.length, 1);
});

test('after the job was changed an open part is told again', async () => {
  let isChanged = false;
  const { held } = await play(
    (kind, count) => ({ next: count === 1 || (isChanged && count === 4) ? '{"do": "click", "on": "A"}' : '{"do": "done"}', parts: isChanged ? '{"parts": ["add milk", "add eggs", "add bread"]}' : PARTS, open: '{"open": [2]}' })[kind] ?? (isChanged ? '{"kind": "change_request"}' : 'none'),
    (agent) => ((isChanged = true), agent.typed('and add bread')),
  );
  assert.equal(held.length, 2);
});

test('without the switches the model reads what it has read before', () => {
  const past = [];
  const plain = { job: 'Buy a pear.', written: 'Buy a pear.', spoken: false, past, controls: [button], seen: {} };
  assert.equal(moment({ ...plain, note: '' }, job.fixes), moment(plain, job.fixes));
  assert.ok(!job.fixes.map && !job.fixes.careful);
});

test('the ends of a column that the job names are told, and cards in rows are counted from the right', () => {
  const cell = (column, text) => ({ column, text });
  const plan = { kind: 'table', name: 'Week', now: '', grid: { columns: ['Lesson', 'Mon', 'Tue', 'Wed'], rows: [['1st', 21, 30, 18], ['2nd', 34, 25, 32], ['3rd', 28, 19, 27]].map(([name, ...all]) => ({ name, cells: [cell(0, name), ...all.map((some, at) => cell(at + 1, `Room; ${some} people`))] })) } };
  assert.ok(gridLines(plan, [plan], 0, undefined, { written: 'Which lesson on Wednesday has the most people?', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).includes('In column "Wed" the lowest "people": 18 (row "1st", "Room"), highest: 32'));
  assert.ok(!gridLines(plan, [plan], 0, undefined, { written: 'Which lesson has the most people?', turnIntent: { constraints: [{ kind: 'number', numberValue: 1 }] } }).includes('In column'));
  const cards = [0, 1, 2, 3, 4, 5].map((at) => ({ n: at + 1, tag: 'ABCDEF'[at], kind: 'button', name: 'Pick', now: '', x: 9, y: 9, inCard: { id: at, group: 1, count: 6, layout: 'in 2 rows', at: `row ${Math.floor(at / 3) + 1}, ${(at % 3) + 1}.`, title: `Bike ${at + 1}`, seat: { row: Math.floor(at / 3), column: at % 3 } } }));
  const text = (line) => moment({ job: 'Pick', written: line, spoken: false, past: [], controls: cards, seen: {} }, { ...job.fixes, map: true });
  assert.ok(text({ written: 'Pick the second from the right in the top row.', references: [{ relation: 'from_right', ordinal: 2 }] }).includes('Counted from the right, row 1 is 1st "Bike 3", 2nd "Bike 2", 3rd "Bike 1"'));
  assert.ok(text({ written: 'Pick the first from the bottom on the left.', fromBottom: true }).includes('Counted from the bottom, column 1 is 1st "Bike 4", 2nd "Bike 1"'));
  assert.ok(!text('Pick the second one.').includes('Counted from'));
});
