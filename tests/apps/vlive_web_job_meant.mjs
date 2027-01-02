// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// The switches `map` and `careful` of a browser job, without a browser: what the page makes of a drawing that is only painted, and
// which clicks it asks back about since they may go to something else than what the job means.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { asChoice, demanded, hasAllThere, isMade, isMissing, isSecond, isUnmade, notHere, saysAlready, stoodOn, takesAway, takesBack, whichIsTrue } from '../../apps/vlive/web/tasks/job/careful/index.mjs';
import { askedOfOne, boardOf, drawingFacts, everyOne, isAlikeLook, kindIn, lookIn, mapOf, thingsIn } from '../../apps/vlive/web/tasks/job/map/drawing.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { asThing, gridLines, placed } from '../../apps/vlive/web/tasks/job/map/index.mjs';
import { saysWhereIAm } from '../../apps/vlive/web/tasks/job/map/order.mjs';
import { wantsAnswer, wantsAnswerToo } from '../../apps/vlive/web/tasks/job/tell.mjs';
import { almostIn, asEnter, cameInstead, inWords, isCopied, isCopy, isStillHere, notChosen, notMeant, notSaid, speaksOf, workedAlready } from '../../apps/vlive/web/tasks/job/careful/meant.mjs';

const fixes = { ...job.fixes, map: true, careful: true };

function hasInOrder(text, ...parts) {
  let pos = 0;
  const src = String(text ?? '');
  for (const part of parts) {
    const idx = src.indexOf(part, pos);
    if (idx === -1) return false;
    pos = idx + part.length;
  }
  return true;
}

// A small town: two rows of shops with a street between them.
const at = (name, x, y) => `{'bbox_2d': [${x - 30}, ${y - 10}, ${x + 30}, ${y + 10}], 'text_content': "${name}"}`;
const SHOPS = [['Bakery', 150, 200], ['Florist', 400, 200], ['Tea House', 650, 200], ['Butcher', 150, 700], ['Grocer', 400, 700], ['Bookshop', 650, 700]];
const STREETS = [['Maple Road', 40, 450], ['Maple Road', 940, 450]];
const written = (some) => `\`\`\`json\n[${some.map((one) => at(...one)).join(', ')}]\n\`\`\``;
const town = (line, here) => drawingFacts({ map: mapOf(written([...SHOPS, ...STREETS]), written(SHOPS), here), called: 'A' }, line);

test('what the model writes down of a drawing is read, also when the answer breaks off', () => {
  const some = thingsIn(`${written(SHOPS).slice(0, -40)}`);
  assert.deepEqual(some.map(({ name }) => name), ['Bakery', 'Florist', 'Tea House', 'Butcher', 'Grocer']);
  assert.deepEqual(thingsIn('There is no text in the picture.'), []);
  assert.deepEqual(thingsIn(`[${at('Bakery', 150, 200)}, ${at('Bakery', 151, 200)}]`).length, 1);
  assert.deepEqual(thingsIn(`[{"bbox_2d": [0, 0, 1400, 20], "text_content": "Out"}]`), []);
});

test('two words right beside each other are one name', () => {
  const { things } = mapOf(`[{"bbox_2d": [100, 100, 130, 120], "text_content": "Toy"}, {"bbox_2d": [134, 100, 170, 120], "text_content": "Shop"}, {"bbox_2d": [300, 100, 340, 120], "text_content": "Bank"}]`, '');
  assert.deepEqual(things.map(({ name }) => name), ['Toy Shop', 'Bank']);
});

test('the page says what lies beside the thing that the job names, and which street is between', () => {
  assert.deepEqual(town('Mark the shop to the right of the Florist.'), ['In drawing A: "Florist": below it across "Maple Road" "Grocer", left of it "Bakery", right of it "Tea House"']);
  assert.deepEqual(town('Which shop is nearest?'), []);
});

test('where the person is comes from the place that the model has found, or from a label', () => {
  const [mine, beside] = town({ written: 'Mark the shop across the street from where I am.', scope: 'self' }, [0.4, 0.7]);
  assert.equal(mine, 'In drawing A: The person is at "Grocer"');
  assert.ok(beside.includes('"Grocer": above it across "Maple Road" "Florist"'));
  const labelled = mapOf(written([...SHOPS, ['You are here', 400, 740]]), written(SHOPS), [0.4, 0.7]);
  assert.ok(drawingFacts({ map: labelled, called: 'A' }, { written: 'Mark the shop to the left of where I am.', scope: 'self' })[0].includes('The person is at "Grocer"'));
  // As near to one as to the other.
  assert.ok(!town({ written: 'Mark the shop to the left of where I am.', scope: 'self' }, [0.275, 0.7]).join().includes('The person is'));
  // “I want” says nothing about where I am.
  assert.ok(!town('I want the shop to the right of the Florist.', [0.4, 0.7]).join().includes('The person is'));
  assert.ok(saysWhereIAm({ scope: 'self' }) && !saysWhereIAm('我想去茶馆右边的那家，帮我标上') && !saysWhereIAm("I'd like the one next to the bank"));
});

test('two shops of one name are no street, and the name of a part of the town is no shop', () => {
  const facts = (more, line, named = SHOPS) => drawingFacts({ map: mapOf(written([...SHOPS, ...more]), written(named)), called: 'A' }, line).join();
  const exits = [['E1', 40, 450], ['E1', 940, 450]];
  assert.ok(!facts(exits, 'Mark the shop below the Florist.', [...SHOPS, ...exits]).includes('across'));
  assert.ok(facts([['West side', 280, 200], ['West side', 280, 700]], 'Mark the shop to the right of the Bakery.').includes('right of it "Florist"'));
  assert.deepEqual(thingsIn('[{"bbox_2d": [1, 1, 9, 9], "text_content": "Toy\\nShop"}, {"bbox_2d": [100, 1, 190, 9], "text_content": "Caf\\u00e9"}]').map(({ name }) => name), ['Toy Shop', 'Café']);
});

test('a name that the two ways place differently is not told as a neighbour', () => {
  const moved = SHOPS.map(([name, x, y]) => (name === 'Tea House' ? [name, x, 940] : [name, x, y]));
  const facts = drawingFacts({ map: mapOf(written(SHOPS), written(moved)), called: 'A' }, 'Mark the shop to the right of the Florist.');
  assert.ok(!facts.join().includes('Tea House'));
  assert.ok(facts.join().includes('left of it "Bakery"'));
});

test('a street that the job names is told with what stands along it', () => {
  assert.ok(
    hasInOrder(
      town('Mark the biggest shop along Maple Road.')[0],
      '"Maple Road" goes from left to right. Next to it above, from left to right: "Bakery", "Florist", "Tea House". Next to it below, ',
      ': "Butcher", "Grocer", "Bookshop"',
    ),
  );
  const unsure = mapOf(written([...SHOPS, ...STREETS]), written(SHOPS.slice(1)));
  const [line] = drawingFacts({ map: unsure, called: 'A' }, 'Mark the biggest shop along Maple Road.');
  assert.ok(!line.includes('above'));
  assert.ok(line.includes('below'));
});

test('a mark on one thing leaves a drawing the same, another map does not', () => {
  const look = Array.from({ length: 64 * 64 }, (_, index) => index % 50);
  const with_ = (isIn) => look.map((light, index) => (isIn(index % 64, Math.floor(index / 64)) ? light + 60 : light));
  const mark = with_((x, y) => x > 20 && x < 25 && y > 30 && y < 35);
  assert.ok(isAlikeLook(look, mark, true) && isAlikeLook(look, look, false));
  // Other names in the same walls, after a click on “Floor 2”.
  assert.ok(!isAlikeLook(look, mark, false));
  assert.ok(!isAlikeLook(look, with_((x, y) => y % 16 < 2 && x < 60), true));
  assert.ok(!isAlikeLook(look, undefined, true));
});

const button = (n, name, of, more) => ({ n, tag: 'ABCDEFGH'[n - 1], kind: 'button', name, of, now: '', x: 10, y: 100 * n, ...more });
const row = [button(1, 'Borrow', 'Autumn Psalm piano score'), button(2, 'Borrow', 'Autumn Psalm vocal score'), button(3, 'Borrow', 'Folding stand')];

test('a click on the button of something almost called so is asked back about, with the right one', () => {
  const doubt = notMeant({ do: 'click', on: 1 }, row, 'Borrow the Autumn Psalm vocal score.');
  assert.ok(
    doubt.why.includes('this') ||
      doubt.why.includes('"Borrow" there is for "Autumn Psalm piano score", and the job says "autumn psalm vocal score". "Autumn Psalm vocal score" is B. If this one is meant'),
  );
  assert.equal(doubt.isAway, false);
  assert.equal(notMeant({ do: 'click', on: 2 }, row, 'Borrow the Autumn Psalm vocal score.'), undefined);
  assert.equal(notMeant({ do: 'click', on: 9 }, row, 'Borrow the Autumn Psalm vocal score.'), undefined);
});

test('a click on the button of something that nobody named is asked back about', () => {
  const doubt = notMeant({ do: 'click', on: 3, why: 'The job asks for the tent.' }, row, 'Borrow the big tent.');
  assert.ok(doubt.why.includes('for "Folding stand", which neither the job nor your sentence names. If it is not on this list, it can be on another page'));
  assert.equal(doubt.isAway, true);
  assert.equal(notMeant({ do: 'click', on: 3, why: 'The folding stand is the lightest one.' }, row, 'Borrow the lightest thing.'), undefined);
  assert.equal(notMeant({ do: 'click', on: 1 }, [button(1, 'Save', '')], 'Turn the sound off.'), undefined);
});

test('which names count as almost the same', () => {
  assert.equal(almostIn('put the warm clip lamp into the basket', 'white clip lamp'), 'warm clip lamp');
  assert.equal(almostIn('社区配件里的短款车顶行李箱，请', '长款车顶行李箱'), '短款车顶行李箱');
  for (const [said, name] of [['Take the blue teapot off my list', 'Blue teapot'], ['帮我留一下七座露营车', '七座露营车'], ['the silver hatchback', 'small roof box']]) assert.equal(almostIn(said, name), '', name);
  // How a thing is described is no other name.
  const asked = (line, name) => Boolean(notMeant({ do: 'click', on: 1 }, [button(1, 'Take', name), button(2, 'Take', 'Garden hose')], line));
  assert.ok(!asked('Take the lamp.', 'Clip lamp') && !asked('Renew the lighthouse book.', 'The Lighthouse Years') && !asked('Book the yoga class.', 'Yoga: Monday, 19:00 Room 4 upstairs'));
  assert.ok(asked('Take the yellow tomatoes.', 'cherry tomatoes') && asked('Take the large roof box.', 'small roof box'));
  assert.equal(notMeant({ do: 'click', on: 1 }, [button(1, 'Save my vote', '')], 'Change my vote to wood chips.'), undefined);
  assert.ok(speaksOf('把西红柿汤加进去', '西红柿汤') && !speaksOf('把西红柿汤加进去', '土豆沙拉'));
  // Exact normalized surface equality (diacritics/case) in JS; cross-inflection grounding comes via structured TurnIntent.references.
  assert.ok(
    speaksOf({ written: 'Take the eggs', references: [{ anchorLabel: 'Egg' }] }, 'Egg') &&
      speaksOf({ written: 'den grünen Tee', references: [{ anchorLabel: 'Grüner Tee' }] }, 'Grüner Tee') &&
      speaksOf('un cafe', 'Café') &&
      !speaksOf('the car', 'Cap'),
  );
  assert.equal(almostIn({ written: 'Leg den grünen Tee in den Korb.', references: [{ anchorLabel: 'Grüner Tee' }] }, 'Grüner Tee'), '');
  // What a link or a button does, said in other words.
  const alone = (line, name, kind) => notMeant({ do: 'click', on: 1 }, [button(1, name, '', { kind }), button(2, 'Home', '')], line);
  for (const [line, name] of [['Put the lamp to cart.', 'Add to cart'], ['把灯加到购物车', '加入购物车']]) for (const kind of ['button', 'link']) assert.equal(alone(line, name, kind), undefined, name);
  assert.ok(
    notMeant({ do: 'click', on: 1 }, [button(1, 'White clip lamp', '', { kind: 'link' }), button(2, 'Warm clip lamp', '', { kind: 'link' })], 'Open the warm clip lamp.').why.includes(
      'the job says "warm clip lamp". "Warm clip lamp" is B',
    ),
  );
});

test('after “it is done on another page” a click here is asked back about, but not a search or the link itself', () => {
  const link = { n: 4, tag: 'D', kind: 'link', name: 'Wish list', now: '' };
  const [search, all] = [{ n: 5, tag: 'E', kind: 'search field', name: 'Search', now: '' }, [...row, link]];
  assert.ok(isStillHere({ do: 'click', on: 1 }, all, link).includes('is done on another page, D. link "Wish list" opens it, so click that first'));
  assert.equal(isStillHere({ do: 'click', on: 4 }, all, link), '');
  assert.equal(isStillHere({ do: 'type', on: 5, text: 'lamp' }, [...all, search], link), '');
  assert.equal(isStillHere({ do: 'click', on: 1 }, all, null), '');
});

const did = (said, result, more) => ({ said, result, held: false, ...more });
test('a button that came in place of the clicked one is not pressed unasked', () => {
  const past = [did('click button "Borrow" for "Folding stand"', 'the page changed: in sight now: "Return"')];
  assert.ok(cameInstead({ do: 'click', on: 1 }, [button(1, 'Return', 'Folding stand', { undoes: true })], past).why.includes('"Return" came in place of "Borrow"'));
  assert.equal(cameInstead({ do: 'click', on: 1 }, [button(1, 'Return', 'Clip lamp', { undoes: true })], past), undefined);
  assert.equal(cameInstead({ do: 'click', on: 1 }, [button(1, 'Confirm', 'Folding stand')], [did('click button "Borrow" for "Folding stand"', 'the page changed: in sight now: "Confirm"')]), undefined);
  // Not if structured TurnIntent authorizes delete/undo.
  assert.equal(
    cameInstead(
      { do: 'click', on: 1 },
      [button(1, 'Return', 'Folding stand', { undoes: true })],
      past,
      { written: 'Return the folding stand.', turnIntent: { turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: true, references_prior_turn: false, goal_kind: 'commit_action' } },
    ),
    undefined,
  );
});

test('a button with a new word came in place of itself, and one that leads on did not', () => {
  const came = (from, to, more = [], result = `the page changed: in sight now: "${to}"`, extraCtrl = {}) =>
    cameInstead({ do: 'click', on: 1 }, [button(1, to, '', extraCtrl), ...more], [did(`click button "${from}"`, result, { from: [10, 100] })], 'Do it.')?.why;
  assert.ok(came('Follow', 'Following', [button(2, 'Follow', '')], 'the page changed: it is called "Following" now').includes('"Following" came in place of "Follow"'));
  assert.ok(came('Show the map', 'Hide the map', [], undefined, { undoes: true }).includes('came in place of'));
  for (const [from, to] of [['Continue to step 2', 'Continue to step 3'], ['Add to cart', 'Go to cart']]) assert.equal(came(from, to), undefined, to);
  // What was clicked still stands beside it.
  assert.equal(came('Add', 'Remove', [button(3, 'Add', '', { y: 130 })], undefined, { undoes: true }), undefined);
});

test('the same click right after it has worked is asked back about', () => {
  const click = 'click button "Plan" for "Soup"';
  assert.ok(workedAlready(click, [did(click, 'the page changed: in sight now: "Planned for Thursday ✓"')]).includes('that has worked, the page shows "Planned for Thursday ✓"'));
  assert.equal(workedAlready(click, [did(click, 'the page changed: in sight now: "Not saved yet"')]), undefined);
  assert.equal(workedAlready('click button "More"', [did('click button "More"', 'the page changed: in sight now: "Row 11"')]), undefined);
  for (const sign of ['Fully booked', "Couldn't be saved", '名额已满', '已售罄', 'Kann erst morgen gebucht werden']) assert.equal(workedAlready(click, [did(click, `the page changed: in sight now: "${sign}"`)]), undefined, sign);
  const next = 'click button "Next week"';
  assert.equal(workedAlready(next, [did(next, 'the page changed: in sight now: "Mon Booked", "Tue"')]), undefined);
  assert.equal(workedAlready(click, [did(click, 'the page changed: in sight now: "Added ✓"')], { allowRepeat: true }), undefined);
});

test('a click that the page answered with something to do first is not repeated before that', () => {
  const click = 'click button "Reserve"';
  const past = [did(click, 'the page says: "Please choose a day first."', { outcome: { code: 'REFUSED', requiresPrerequisite: true, refusedReason: 'Please choose a day first.' } })];
  assert.ok(demanded(past, click).includes('the page has answered this with "Please choose a day first."'));
  assert.equal(demanded([...past, did('type "Friday" into dropdown "Day"', 'the page changed')], click), '');
  assert.equal(demanded([did(click, 'the page says: "Something went wrong. Please try again."', { outcome: { code: 'REFUSED', requiresPrerequisite: true, retryable: true, refusedReason: 'Something went wrong.' } })], click), '');
  // Whatever was done since counts, also what was done before, and twice is enough.
  const box = did('click checkbox "I agree"', 'the page changed: it is on now');
  assert.equal(demanded([box, ...past, box], click), '');
  const held = { ...did(click, demanded(past, click)), held: true };
  assert.ok(demanded([...past, held], click) && !demanded([...past, held, held], click));
});

test('at “done” a dropdown on another option than the job names is told once', () => {
  const list = (chosen) => [{ n: 1, tag: 'A', kind: 'dropdown', name: 'Due', of: '', now: `chosen: ${chosen}; options: Please choose, Thursday, Friday` }];
  assert.ok(hasInOrder(notChosen(list('Please choose'), 'Set the due day to Friday.'), 'the job says "Friday", but ', '"Due" is on "Please choose"'));
  assert.equal(notChosen(list('Friday'), 'Set the due day to Friday.'), '');
  assert.equal(notChosen(list('Thursday'), 'Move it from Friday, not to Thursday.'), '');
  // The form has emptied itself after it was sent.
  assert.equal(notChosen(list('Please choose'), 'Set the due day to Friday.', [did('type "Friday" into dropdown "Due"', 'the page changed'), did('click button "Add"', 'the page changed')]), '');
  const city = { n: 1, tag: 'A', kind: 'dropdown', name: 'City', of: '', now: 'chosen: Paris, France; options: Paris, France, Rome, Italy' };
  assert.equal(notChosen([city], 'Set the city to Paris.'), '');
});

test('a step that is only written in words is read, if just one thing fits it', () => {
  const due = { n: 7, tag: 'G', kind: 'dropdown', name: 'Due', of: '', now: '' };
  assert.deepEqual(inWords('The due day is Friday. So: type "Friday" into dropdown "Due"', [due, ...row], fixes), { do: 'type', on: 7, text: 'Friday', why: 'The due day is Friday.' });
  assert.equal(inWords('The stand is there. So: click button "Borrow" for "Folding stand" (the page changed)', row, fixes).on, 3);
  assert.equal(inWords('So: click button "Borrow" for "Tent"', row, fixes), null);
  assert.equal(inWords('I am not sure what to do.', row, fixes), null);
});

test('a row that is only a letter means the button with this letter', () => {
  const grid = { kind: 'table', columns: ['Title', 'Shelf'], hasHead: true, heads: [], rows: [{ name: 'Winter Bees', out: '', cells: [{ column: 0, n: 20, text: 'Winter Bees' }, { column: 1, n: 21, text: 'C4' }] }] };
  const table = { n: 0, kind: 'table', name: '', of: '', now: '', x: 1, y: 1, grid };
  const remind = button(2, 'Remind me', '');
  assert.equal(placed({ do: 'click', row: 'B', column: 'Remind me' }, [table, remind], []).step.on, 2);
  assert.ok(placed({ do: 'click', row: 'D', column: 'Shelf' }, [table, remind], []).why.includes('no row is called "D"'));
  // “B” is row B here, and the button B has nothing to do with it.
  const seats = { ...table, grid: { ...grid, columns: ['', '1', '2'], rows: ['Row A', 'Row B'].map((name) => ({ name, out: '', cells: [] })) } };
  for (const column of ['2', 'Clear', undefined]) assert.equal(placed({ do: 'click', row: 'B', column }, [seats, button(2, 'Clear my seats', '')], []).step?.on, undefined, column);
});

test('a cell that deletes is judged by the first part of it', () => {
  const cell = (name) => asThing({ on: 12, goal: { n: 12, kind: 'cell', name, of: 'row "Folder 1", column "3"' } }).name;
  assert.equal(cell('Delete; all 14 drafts in it'), 'Delete');
  assert.equal(cell('Send now'), 'Send now');
  assert.equal(cell('Delete nothing in this folder please'), '');
});

test('punctuation in a cell or an option ends nothing', () => {
  const said = (says) => `click the cell in row "T1", column "Status" ("${says}")`;
  for (const says of ['in-progress', 'on/off', 'Ready?', '(ready']) {
    const past = [did(said('open'), `the page changed: row "T1", column "Status" now says "${says}"`)];
    assert.ok((takesBack(past, { do: 'click', on: 7 }, said(says), `Set it to ${says}.`, { kind: 'cell' })?.why ?? '').includes('already, as the job has it'), says);
  }
  const shipping = { n: 1, tag: 'A', kind: 'dropdown', name: 'Shipping', of: '', now: 'chosen: Standard; options: Standard, Next-day, 50% off' };
  assert.equal(asChoice({ do: 'click', on: 1, why: 'I pick "Next-day".' }, [shipping]).text, 'Next-day');
});

test('a jar on a shelf is clicked by its name, and not one of two', () => {
  const cells = (row, some) => [{ column: 0, n: row * 10, text: `Shelf ${row}` }, ...some.map((text, index) => ({ column: index + 1, n: row * 10 + index + 1, text }))];
  const grid = { kind: 'table', columns: ['', '1', '2'], hasHead: false, heads: [], rows: [['Honey; 400 g; $17', 'Walnuts; 520 g; $10'], ['Pickled Beets; 650 g; $17', 'Walnuts; 300 g; $6']].map((some, index) => ({ name: `Shelf ${index + 1}`, out: '', cells: cells(index + 1, some) })) };
  const shelf = { n: 0, kind: 'table', name: '', of: '', now: '', x: 1, y: 1, grid };
  const to = (on) => placed({ do: 'click', on }, [shelf], []);
  assert.equal(to('Pickled Beets').step.on, 21);
  assert.ok(to('Walnuts').why.includes('"Walnuts" stands in 2 cells: row "Shelf 1", column "2"; row "Shelf 2", column "2". Say which by its row and column'));
  assert.equal(to('Shelf 2').step.on, 'Shelf 2');
  assert.equal(to('Beets').step.on, 'Beets');
});

test('a cell that says already what the job wants is not switched back', () => {
  const said = 'click the cell in row "C07", column "Status" ("aboard")';
  const past = [did('click the cell in row "C07", column "Status" ("waiting")', 'the page changed: in sight now: "aboard" in "Hedda Brock is now aboard"; row "C07", column "Status" now says "aboard"')];
  const held = (line) => takesBack(past, { do: 'click', on: 7 }, said, line, { kind: 'cell' });
  assert.ok(held('The guest with the most bags is aboard now, please change that one.').why.includes('it says "aboard" already, as the job has it'));
  assert.equal(held('The guest with the most bags is waiting now, please change that one.'), undefined);
  // From one to the other, or the other way round: then it can still have to go on.
  assert.ok(held('Those that are waiting should be aboard.').isSure && !held('The one that is aboard should be waiting.').isSure);
});

test('a cell that counts up is not at its end since the job names its row', () => {
  const cups = (says) => `click the cell in row "Row 1", column "Cups" ("${says}")`;
  const past = [did(cups('0'), 'the page changed: row "Row 1", column "Cups" now says "1"')];
  assert.equal(takesBack(past, { do: 'click', on: 7 }, cups('1'), 'Set the cups in row 1 to 3.', { kind: 'cell' }), undefined);
});

test('which other questions want an answer', () => {
  for (const line of ["Combien de jours est-ce que j'ai pour renvoyer un article ?", 'How many days do I have to return an item?', 'Wie lange habe ich Zeit?', '¿Cuántos días tengo?', 'Wo ist die Anleitung?']) assert.ok(wantsAnswerToo(line), line);
  for (const line of ['Was macht das schon, nimm die rote Lampe.', 'Mark the third one.']) assert.ok(!wantsAnswerToo(line), line);
  assert.ok(wantsAnswer('How many circles are there?'));
  for (const line of ['Est-ce que tu peux ajouter la lampe au panier ?', 'Ist es möglich, die Lampe in den Korb zu legen?']) {
    assert.ok(!wantsAnswerToo({ written: line, turnIntent: { expects_answer: false, goal_kind: 'prepare_or_cart' } }), line);
  }
  assert.ok(wantsAnswerToo({ written: 'Sag mir, wie lange ich Zeit habe.', turnIntent: { expects_answer: true, goal_kind: 'answer_question' } }));
});

test('what the steps have made of the page is asked in two ways, and told in the words of the model', () => {
  assert.ok(isMade('The job: x').includes('What does the job ask for, and what have the steps made of the page?'));
  assert.ok(whichIsTrue('The job: x\n\nThe picture shows the page now.').startsWith('The job: x\n\nOne of these two sentences is true:'));
  const made = 'The job asks for Tinkerlab Kids.\nThe steps have followed Tinker Town instead.\n{"done": false}';
  assert.ok(isUnmade(made) && !isUnmade('{"done": true}') && !isUnmade('I think so.') && isSecond('{"true": 2}') && !isSecond('{"true": 1}'));
  assert.equal(isMissing(made), 'not done yet: The job asks for Tinkerlab Kids. The steps have followed Tinker Town instead. If everything is done all the same, say so again');
});

const QUESTION_KINDS = [
  ['parts', (w) => w.startsWith('Which parts')],
  ['where', (w) => w.includes('Where on this website')],
  ['made', (w) => w.includes('what have the steps made')],
  ['which', (w) => w.includes('One of these two')],
  ['spotting', (w) => w.startsWith('Spotting all the text')],
  ['named', (w) => w.startsWith('Locate every object')],
  ['many', (w) => w.startsWith('Which kind of thing')],
  ['every', (w) => w.startsWith('Locate every ')],
  ['look', (w) => w.startsWith('A job is about one of many')],
  ['one', (w) => w.endsWith('Answer yes or no.')],
  ['plain', (w) => w.startsWith('Locate the object: ') && w.endsWith('now.')],
  ['box', (w) => w.endsWith('bbox_2d as JSON.')],
];

// Plays a typed job. `says` answers each kind of question, `kinds` counts them.
async function play(line, controls, says, more = {}) {
  const [kinds, texts, notes, taken] = [[], [], [], []];
  const list = controls.map((one, id) => ({ id, w: 9, h: 9, out: '', value: '', place: '', ...one }));
  const screen = { controls: list, cells: [], heard() {}, look: async () => list, shown: () => 'p', drawing: () => ({ url: 'd', look: [1] }), take: async (step) => (taken.push(step), { over: false, result: `the page changed: ${taken.length}` }), ...more };
  const kindOf = (words) => (words.endsWith('What is the next step?') ? 'next' : (QUESTION_KINDS.find(([, pred]) => pred(words))?.[0] ?? 'other'));
  const agent = new Agent({
    screen, task: { ...job, fixes }, send() {}, recorded: () => ['sound'], end() {}, note: (kind, fields) => notes.push({ kind, ...fields }),
    ask: async (parts) => {
      const words = (parts.after ?? parts.before).at(-1).text;
      const kind = kindOf(words);
      kinds.push(kind);
      if (kind === 'next') texts.push(words);
      return says(kind, kinds.filter((one) => one === kind).length) ?? 'none';
    },
  });
  await agent.typed(line);
  return { kinds, texts, taken, held: notes.filter(({ kind }) => kind === 'held').map(({ does }) => does) };
}
const count = (kinds, kind) => kinds.filter((one) => one === kind).length;

test('a doubted click is held once and goes through when it is taken again', async () => {
  const { taken, held } = await play('Borrow the Autumn Psalm vocal score.', row, (kind, nth) => ({ next: nth < 3 ? '{"do": "click", "on": "A"}' : '{"do": "done"}', made: '{"done": true}' })[kind]);
  assert.equal(held.filter((does) => does.includes('and the job says')).length, 1);
  assert.deepEqual(taken.map(({ on }) => on), [1]);
});

test('“done” is asked about in two ways, and held once if both say that something is wrong', async () => {
  const steps = (nth) => (nth === 1 ? '{"do": "click", "on": "C"}' : '{"do": "done"}');
  const wrong = { made: 'The steps took the wrong one.\n{"done": false}', which: '{"true": 2}' };
  const both = await play('Borrow the folding stand.', row, (kind, nth) => ({ next: steps(nth), ...wrong })[kind]);
  assert.equal(both.held.filter((does) => does.includes('The steps took the wrong one.')).length, 1);
  assert.deepEqual([count(both.kinds, 'made'), count(both.kinds, 'which')], [1, 1]);
  const one = await play('Borrow the folding stand.', row, (kind, nth) => ({ next: steps(nth), ...wrong, which: '{"true": 1}' })[kind]);
  assert.equal(one.held.filter((does) => does.includes('The steps took the wrong one.')).length, 0);
  const none = await play('Borrow the folding stand.', row, (kind, nth) => ({ next: steps(nth), made: '{"done": true}' })[kind]);
  assert.equal(count(none.kinds, 'which'), 0);
});

test('a painted drawing is written down once for a job about places, and never for another job', async () => {
  const drawing = { n: 1, tag: 'A', kind: 'drawing', name: 'Town', of: '', now: '', x: 50, y: 50, w: 100, h: 100 };
  const placeIntent = {
    turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view', requirements: [], requested_quantity: 1, uncertain: false,
    utterance: 'x', language: 'en', constraints: [],
    references: [{ refId: 'r1', kind: 'entity', scope: 'self', hint: 'self', relation: 'right_of' }],
  };
  const says = (kind, nth) => ({ next: nth < 3 ? '{"do": "scroll", "dy": 100}' : '{"do": "done"}', spotting: written([...SHOPS, ...STREETS]), named: written(SHOPS), plain: 'The building is there.', box: '{"bbox_2d": [370, 690, 430, 710]}' })[kind];
  const playWithIntent = async (line, ti, saysFn) => {
    const [kinds, texts, taken] = [[], [], []];
    const list = [drawing].map((one, id) => ({ id, w: 9, h: 9, out: '', value: '', place: '', ...one }));
    const screen = { controls: list, cells: [], heard() {}, look: async () => list, shown: () => 'p', drawing: () => ({ url: 'd', look: [1] }), take: async (step) => (taken.push(step), { over: false, result: `the page changed: ${taken.length}` }) };
    const kindOf = (words) => (words.endsWith('What is the next step?') ? 'next' : (QUESTION_KINDS.find(([, pred]) => pred(words))?.[0] ?? 'other'));
    const agent = new Agent({
      screen, task: { ...job, fixes: { ...fixes, universalIntent: Boolean(ti) } }, send() {}, recorded: () => ['sound'], end() {}, note() {},
      ask: async (parts) => {
        if (parts?.response_format?.json_schema?.name === 'turn_intent') return JSON.stringify(ti);
        const words = (parts.after ?? parts.before).at(-1).text;
        const kind = kindOf(words);
        kinds.push(kind);
        if (kind === 'next') texts.push(words);
        return saysFn(kind, kinds.filter((one) => one === kind).length) ?? 'none';
      },
    });
    await agent.typed(line);
    return { kinds, texts };
  };
  const { kinds, texts } = await playWithIntent('Mark the shop to the right of where I am.', placeIntent, says);
  for (const kind of ['spotting', 'named', 'plain', 'box']) assert.equal(count(kinds, kind), 1, kind);
  assert.ok(hasInOrder(texts[0], 'What can be seen now:', '- In drawing A: The person is at "Grocer"\n- In drawing A: "Grocer": ', 'right of it "Bookshop"'));
  const other = await play('Mark the bakery.', [drawing], says);
  assert.equal(count(other.kinds, 'spotting'), 0);
  const nowhere = await playWithIntent('Mark the shop to the right of where I am.', placeIntent, (kind, nth) => (kind === 'plain' ? 'There is no such building.' : says(kind, nth)));
  assert.equal(count(nowhere.kinds, 'box'), 0);
  assert.ok(!nowhere.texts[0].includes('The person is at'));
});

test('a click into a filled search field is Enter if the sentence wants to search and there is no button for it', () => {
  const field = { n: 1, kind: 'text field', name: 'Search the catalogue', now: 'has the cursor; sourdough', enter: 'shows' };
  const why = 'The text "sourdough" is already in the search field, so I press Enter to perform the search.';
  const does = (some, words = why) => asEnter({ do: 'click', on: 1, why: words }, some).do;
  assert.equal(does([field]), 'key');
  assert.equal(does([field], 'I press Enter to start.'), 'key');
  assert.equal(does([field], 'I click the search field to type into it.'), 'click');
  assert.equal(does([field], 'I click the text field and then press nothing.'), 'click');
  assert.equal(does([{ ...field, kind: 'search field', enter: undefined }]), 'key');
  assert.equal(does([{ ...field, enter: undefined, name: 'Your message' }]), 'click');
  assert.equal(does([{ ...field, enter: 'asks' }]), 'click');
  assert.equal(does([{ ...field, now: 'has the cursor' }]), 'click');
  assert.equal(does([field, { n: 2, kind: 'button', name: '🔍', formRole: 'search' }]), 'click');
});

test('a sentence that names another button than the letter is asked back about', () => {
  const some = [
    { n: 1, tag: 'A', kind: 'button', name: 'Abmelden', of: 'Schwimmen' },
    { n: 2, tag: 'B', kind: 'button', name: 'Abmelden', of: 'Donnerstag' },
    { n: 3, tag: 'C', kind: 'button', name: '归还', of: '春日轮唱曲 · 已借阅' },
    { n: 4, tag: 'D', kind: 'link', name: 'Help' },
  ];
  const why = (on, words) => notSaid({ do: 'click', on, why: words }, some);
  assert.ok(why(2, 'So: click button "Abmelden" for "Schwimmen"').startsWith('not clicked: your sentence says "Abmelden" for "Schwimmen". That is A, and B is "Abmelden" for "Donnerstag". '));
  assert.ok(why(3, 'So I click the "借阅" button for "春日轮唱曲".').includes('but the button there is called "归还" now'));
  assert.equal(why(1, 'So: click button "Abmelden" for "Schwimmen"'), '');
  // What isn't on the list like that, a thing without an owner, and a sentence with two of them say nothing.
  for (const [on, words] of [[2, 'I click "Cancel" for "Swimming"'], [4, 'I click "Abmelden" for "Schwimmen"'], [2, 'I click "Abmelden" for "Schwimmen", not click "Abmelden" for "Yoga"'], [2, 'I click it']]) assert.equal(why(on, words), '');
});

test('a sentence that only repeats a step that was done, with the letter of another button, is asked back about', () => {
  const done = 'click button "Abmelden" for "Schwimmen"';
  const past = [{ said: done, result: 'the page changed', held: false }];
  const why = `The button is labeled "Abmelden" for that event. So: ${done} (the page changed: it is called "Doch kommen" now)`;
  assert.ok(
    isCopied({ why }, 'click button "Abmelden" for "Donnerstag"', past).startsWith(
      'not clicked: your sentence tells what was done already, click button "Abmelden" for "Schwimmen", and your step would click button "Abmelden" for "Donnerstag". ',
    ),
  );
  assert.equal(isCopied({ why }, done, past), '');
  assert.equal(isCopied({ why }, 'click button "Next"', past), '');
  assert.equal(isCopied({ why }, 'click button "Abmelden" for "Donnerstag"', [{ ...past[0], held: true }]), '');
  assert.equal(isCopied({ why: 'I cancel the other one too.' }, 'click button "Abmelden" for "Donnerstag"', past), '');
});

test('a cell that says already what the sentence wants is not clicked', () => {
  const says = (why, now = 'waiting', desiredValue = '') => saysAlready({ why, desiredValue }, `click the cell in row "D08", column "Status" ("${now}")`);
  assert.ok(says('I click the status of Jonas Pell to set it to "waiting".', 'waiting', 'waiting').startsWith('not clicked: it says "waiting" already'));
  assert.equal(says('It is wrongly set to "aboard", so I click it to change it to "waiting".', 'aboard', 'waiting'), '');
  assert.equal(says('It is marked as "taken", so I click it to select it.', 'taken', ''), '');
  assert.equal(says('I set it to "2" now.', '2', '2'), '');
});

test('“nothing is missing and I press” something that sends nothing is asked back about once', () => {
  const some = [
    { n: 1, kind: 'button', name: '也加上这个' },
    { n: 2, kind: 'button', name: 'Save profile', keepsChanges: true },
    { n: 3, kind: 'button', name: 'Submit', asks: true },
    { n: 4, kind: 'button', name: 'Reserve', asks: true },
  ];
  const why = 'The green car is already reserved, so nothing is missing and I press it to add the optional item.';
  assert.ok(hasAllThere({ do: 'click', on: 1, alreadyComplete: true, why }, some).startsWith('not clicked: your sentence says that nothing is missing'));
  for (const on of [2, 3, 4]) assert.equal(hasAllThere({ do: 'click', on, alreadyComplete: true, why }, some), '');
  assert.equal(hasAllThere({ do: 'click', on: 1, why: 'All 3 are in, so nothing is missing and I press it.' }, some), '');
});

test('an answer that writes down a step that was done is known, with its reason or without', () => {
  const past = [did('click button "Plan" for "Soup"', 'the page changed', { why: 'The job asks for the soup on Friday, which has a button "Plan".' })];
  const step = '\n{"do": "click", "on": "C"}';
  assert.ok(isCopy(`The soup is on the list. So: click button "Plan" for "Soup" (the page changed).${step}`, past));
  assert.ok(isCopy(`The job asks for the soup on Friday, which has a button "Plan".${step}`, past, past[0].said));
  // The same reason for the next thing of a row is right.
  assert.ok(!isCopy(`The job asks for the soup on Friday, which has a button "Plan".${step}`, past, 'click button "Plan" for "Bread"'));
  assert.ok(!isCopy(`The soup is planned, so the bread is next.${step}`, past));
  assert.ok(!isCopy(`The job asks for the soup on Friday, which has a button "Plan".${step}`, [{ ...past[0], held: true }], past[0].said));
});

test('after such an answer the model is asked again, and reads the steps without their reasons from then on', async () => {
  const why = 'The job wants the folding stand, which is on the list.';
  const again = `${why} So: click button "Borrow" for "Folding stand" (the page changed: 1).\n{"do": "click", "on": "B"}`;
  const { texts, taken } = await play('Borrow the folding stand.', row, (kind, nth) => ({ next: [`${why}\n{"do": "click", "on": "C"}`, again, '{"do": "done"}'][nth - 1], made: '{"done": true}' })[kind]);
  assert.deepEqual(taken.map(({ on }) => on), [3]);
  assert.ok(texts[1].includes('- The job wants the folding stand, which is on the list. So: click button "Borrow"'));
  assert.ok(texts[2].includes('Steps so far:\n- click button "Borrow" for "Folding stand" ('));
});

const site = [
  { n: 1, tag: 'A', kind: 'button', name: 'Today', now: 'marked', leads: true },
  { n: 2, tag: 'B', kind: 'button', name: 'Visits', now: '', leads: true },
  { n: 3, tag: 'C', kind: 'link', name: 'Profile', now: '' },
  { n: 4, tag: 'D', kind: 'button', name: 'Save', now: '' },
];
test('whoever looks for something that is not on the page is told which pages were not opened yet', () => {
  const why = 'The harbour tour is not visible in the list, so I scroll down.';
  assert.equal(notHere({ do: 'scroll', dy: 300, notFoundOnPage: true, why }, site, []).why, 'nothing more comes by scrolling: what is not on this page can be on another one. Not opened yet: B. button "Visits", C. link "Profile"');
  const doneWhy = notHere({ do: 'done', notFoundOnPage: true, why: '列表里没有显示这个活动。' }, site, [did('click button "Visits"', 'the page changed')]).why;
  assert.ok(doneWhy.startsWith('not done yet: ') && doneWhy.endsWith('Not opened yet: C. link "Profile"'));
  // The page goes on, everything was opened, or the sentence is about something else.
  assert.equal(notHere({ do: 'scroll', dy: 300, notFoundOnPage: true, why }, [...site, { kind: 'scroll area', now: 'more below (dy 400 to the end)' }], []), undefined);
  assert.equal(notHere({ do: 'done', notFoundOnPage: true, why }, site, [did('click button "Visits"', ''), did('click link "Profile"', '')]), undefined);
  assert.equal(notHere({ do: 'done', why: 'The tour is saved.' }, site, []), undefined);
  assert.equal(notHere({ do: 'click', on: 4, notFoundOnPage: true, why }, site, []), undefined);
});

test('a button that was clicked on another page is told with what opens that page', () => {
  const past = [did('click button "Visits"', ''), did('click button "Sign up" for "Harbour tour"', ''), did('click button "Today"', '')];
  assert.equal(stoodOn(['Sign up'], past, site), ': "Sign up" is on the page that B. button "Visits" opens');
  assert.equal(stoodOn(['Sign up'], past, [...site, button(9, 'Sign up', 'Harbour tour')]), '');
  assert.equal(stoodOn(['Sign up'], past.slice(1), site), '');
  // Its page is still open, or open again.
  for (const some of [past.slice(0, 2), [...past, did('click button "Visits"', '')]]) assert.equal(stoodOn(['Sign up'], some, site), '');
  assert.ok(notHere({ do: 'scroll', dy: 300, notFoundOnPage: true, why: 'The "Sign up" button is not on this page.' }, site, past).why.includes(': "Sign up" is on the page that B. '));
});

test('what is set already is not taken back at once, unless the job wants less of something', () => {
  const [step, some] = [{ do: 'click', on: 1 }, [button(1, 'Clear from list', 'Harbour tour', { undoes: true })]];
  assert.ok(takesAway(step, some, 'Put the harbour tour on my list.').startsWith('not clicked: "Clear from list" takes back what is set already for "Harbour tour"'));
  for (const line of ['Take the harbour tour off my list.', '把海港游从清单里移除']) {
    assert.equal(takesAway(step, some, { written: line, turnIntent: { authorized_delete: true } }), '', line);
  }
  assert.equal(takesAway(step, [button(1, 'Cancel', '', { undoes: true })], 'Save it.'), '');
  assert.ok(takesAway(step, [button(1, 'Take my name off', 'Harbour tour', { undoes: true })], 'Sign me up for the harbour tour.').includes('takes back what is set already'));
  for (const name of ['Leave a review', 'Drop files here', 'Drop-off', 'Return to the list', 'Clear all filters', 'Zurück', 'Cancel']) assert.equal(takesAway(step, [button(1, name, 'Harbour tour')], 'Rate the harbour tour.'), '', name);
});

test('“it is no longer there” ends a job, and pages that were not opened are told once at “done”', async () => {
  for (const why of ['The mail is no longer shown in the list, so it is archived.', 'There is no error shown, so the form was sent.', 'It is not in the list any more, nothing is found.']) {
    assert.equal(notHere({ do: 'done', notFoundOnPage: true, targetGone: true, why }, site, []), undefined, why);
  }
  // Nor does the button that is gone because it was pressed.
  const why = 'The button "Join" is not visible now, "Take my name off" is shown instead.';
  const past = [{ said: 'click button "Join" for "Saturday"', result: 'the page changed: in sight now: "Take my name off"' }];
  assert.equal(notHere({ do: 'done', notFoundOnPage: true, why }, site, past), undefined);
  assert.ok(notHere({ do: 'done', notFoundOnPage: true, why }, site, [...past, { said: 'click button "Other"', result: 'the page changed' }]).why.includes('not done yet'));
  const pages = [site, site.map((one, index) => ({ ...one, name: `${one.name} ${index}` }))].map((some) => some.map((one, id) => ({ id, x: 9, y: 20 * id, w: 9, h: 9, out: '', value: '', place: '', of: '', ...one })));
  const { held } = await play('Save the harbour tour.', pages[0], (kind) => ({ next: 'The harbour tour is not found on this page.\n{"do": "done", "notFoundOnPage": true}', made: '{"done": true}' })[kind], { async look() { this.controls = pages[1]; } });
  assert.equal(held.filter((does) => does.includes('Not opened yet')).length, 1);
});

test('who insists on the button that takes back the last click is done', async () => {
  const [before, after] = [[button(1, 'Borrow', 'Folding stand')], [button(1, 'Return', 'Folding stand', { undoes: true })]].map((some) => some.map((one, id) => ({ id, w: 9, h: 9, out: '', value: '', place: '', now: '', ...one })));
  const screen = {
    async take() {
      this.controls = after;
      return { over: false, result: 'the page changed: in sight now: "Return"' };
    },
  };
  const { kinds } = await play('Borrow the folding stand.', before, (kind, nth) => ({ next: nth < 4 ? '{"do": "click", "on": "A"}' : '{"do": "done"}', made: '{"done": true}' })[kind], screen);
  assert.deepEqual([count(kinds, 'next'), count(kinds, 'made')], [4, 1]);
});

test('that the job names another thing is still said after “it is done on another page”', async () => {
  const link = { n: 9, tag: 'I', kind: 'link', name: 'Scores', now: '' };
  const { held } = await play('Borrow the Autumn Psalm vocal score.', [row[0], row[2], link], (kind, nth) => ({ next: nth < 4 ? '{"do": "click", "on": "A"}' : '{"do": "done"}', where: '{"page": "I"}', made: '{"done": true}' })[kind]);
  assert.ok(held[0].includes('is done on another page, I. link "Scores"'));
  assert.ok(held[1].includes('and the job says "autumn psalm vocal score"'));
});

// Three rows of boats at a jetty: their boxes in thousandths, a name before each row and a mark at one of them.
const boat = (row, column, colour) => `{"bbox_2d": [${200 + 200 * column}, ${100 + 300 * row}, ${260 + 200 * column}, ${200 + 300 * row}], "label": "${colour} boat"}`;
const COLOURS = [['red', 'blue', 'white'], ['green', 'red', 'blue'], ['white', 'green', 'red']];
const boats = `[${COLOURS.flatMap((all, row) => all.map((colour, column) => boat(row, column, colour))).join(', ')}]`;
const signs = written([['P1', 60, 150], ['P2', 60, 450], ['P3', 60, 750], ['Footbridge', 480, 300], ['Your boat', 430, 500]]);
const withBoardSelf = (board, rowIdx, colIdx) => ({
  ...board,
  grid: {
    ...board.grid,
    rows: board.grid.rows.map((r, ri) =>
      ri === rowIdx ? { ...r, cells: r.cells.map((c, ci) => (ci === colIdx ? { ...c, isSelf: true } : c)) } : r,
    ),
  },
});

test('things without a name that stand in rows are told as a board, with what stands between the rows', () => {
  const board = withBoardSelf(boardOf({ things: thingsIn(boats), texts: thingsIn(signs), kind: 'boats', called: 'A' }), 1, 1);
  const text = gridLines(board, [board], 0, undefined, { written: 'Mark the boat across the footbridge from mine.', scope: 'self' });
  assert.ok(text.startsWith('- board "the 9 boats in drawing A", 3 rows from top to bottom, 3 columns from left to right:'));
  assert.ok(text.includes('row "P2": 1: "green boat" | 2: "red boat; Your boat" | 3: "blue boat"'));
  assert.ok(text.includes('The person\'s own place: row "P2", column "2", "red boat; Your boat". Above it across "Footbridge" row "P1", column "2", "blue boat"; below it row "P3", column "2", "green boat"'));
  assert.ok(text.includes('Row "P1" and row "P2" lie across from each other, with "Footbridge" between them'));
  const { step, spot } = placed({ do: 'click', row: 'P3', column: '1' }, [board], []);
  assert.deepEqual([step, spot], [{ do: 'click' }, { at: [0.23, 0.75], what: 'row "P3", column "1" ("white boat")' }]);
  assert.ok(placed({ do: 'type', row: 'P3', column: '1', text: 'x' }, [board], []).why.includes('painted, so nothing can be typed there'));
});

test('a drawing that goes on out of sight is told so, and its rows are not counted from there', () => {
  const some = { things: thingsIn(boats), texts: thingsIn(written([['11', 230, 80], ['12', 430, 80], ['Toll $1.50', 480, 300], ['Your boat', 230, 180]])), kind: 'boats', called: 'A' };
  const line = { written: 'Mark the boat below mine, in the second row from the bottom.', scope: 'self', fromBottom: true };
  const [whole, part] = [withBoardSelf(boardOf(some), 0, 0), withBoardSelf(boardOf({ ...some, cut: ['below'] }), 0, 0)].map((board) => gridLines(board, [board], 0, undefined, line));
  assert.ok(hasInOrder(whole, 'row "1": 11: "red boat; Your boat" | 12: "blue boat" | 13: "white boat"', 'Counted from the bottom'));
  assert.ok(whole.includes('below it across "Toll $1.50" row "2"'));
  assert.ok(part.includes('The drawing goes on below, out of sight'));
  assert.ok(!part.includes('Counted from the bottom'));
});

test('a second click at one place of a drawing is only taken for a mark if the drawing looked as before after one of them', async () => {
  const drawing = { n: 1, tag: 'A', kind: 'drawing', name: 'Desk', of: '', now: '', x: 50, y: 50, w: 100, h: 100 };
  const clicks = async (line, results, ti = null) => {
    const [kinds] = [[]];
    const list = [drawing].map((one, id) => ({ id, w: 9, h: 9, out: '', value: '', place: '', ...one }));
    const screen = {
      controls: list, cells: [], heard() {}, look: async () => list, shown: () => 'p',
      drawing: () => ({ url: 'd', look: [1], placeOf: ([x, y]) => ({ x: 100 * x, y: 100 * y }) }),
      async take(step) { return { over: false, result: `the page changed: the drawing looks ${results(this.nth = (this.nth ?? 0) + 1)}`, step }; },
    };
    const kindOf = (words) => (words.endsWith('What is the next step?') ? 'next' : (QUESTION_KINDS.find(([, pred]) => pred(words))?.[0] ?? 'other'));
    const agent = new Agent({
      screen, task: { ...job, fixes: { ...fixes, universalIntent: Boolean(ti) } }, send() {}, recorded: () => ['sound'], end() {}, note() {},
      ask: async (parts) => {
        if (parts?.response_format?.json_schema?.name === 'turn_intent') return JSON.stringify(ti);
        const words = (parts.after ?? parts.before).at(-1).text;
        const kind = kindOf(words);
        kinds.push(kind);
        if (kind === 'next' && words.includes('that spot was already switched on')) return '{"do": "done"}';
        return ({ next: '{"do": "click", "on": "A", "what": "plus"}', plain: '{"bbox_2d": [400, 400, 500, 500]}', box: '{"bbox_2d": [400, 400, 500, 500]}', many: 'none', made: '{"done": true}' })[kind] ?? 'none';
      },
    });
    await agent.typed(line);
    return kinds;
  };
  const [there, before] = ['different there now', 'as it was before'];
  // On, off, on: held with switched-on feedback (no auto-done fabrication), then model emits done. A counter goes on when structured requested_quantity > 1.
  const mark = await clicks('Mark the plus.', (nth) => (nth === 1 ? there : before));
  assert.deepEqual([count(mark, 'next'), count(mark, 'made')], [6, 1]);
  const told = await clicks('Mark the plus.', (nth) => `different there now; in sight now: "${nth % 2 ? 3 : 2} selected"`);
  assert.deepEqual([count(told, 'next'), count(told, 'made')], [5, 1]);
  const counter = await clicks('Press the plus in the drawing five times.', () => there, {
    turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: [], requested_quantity: 35, uncertain: false,
    utterance: 'Press the plus in the drawing five times.', language: 'en', references: [], constraints: [],
  });
  assert.deepEqual([count(counter, 'next'), count(counter, 'made')], [30, 0]);
});

test('no board is made of things that have names, stand anywhere, or are few', () => {
  const things = thingsIn(boats);
  const named = COLOURS.flatMap((all, row) => all.map((_, column) => [`Vessel ${'ABCDEFGHI'[3 * row + column]}lbatros`, 230 + 200 * column, 150 + 300 * row]));
  assert.equal(boardOf({ things, texts: thingsIn(written(named)), kind: 'boats', called: 'A' }), null);
  assert.equal(boardOf({ things: things.slice(0, 5), kind: 'boats' }), null);
  assert.equal(boardOf({ things: things.map((one, at) => ({ ...one, box: one.box.map((side, index) => side + (index % 2 ? 0.013 * at * at : 0.05 * ((at * 7) % 4))) })), kind: 'boats' }), null);
  // Shapes of a poster that happen to lie in two lines, and rows in which every second place is free.
  const poster = [[70, 150, 90, 90], [300, 160, 90, 90], [560, 140, 140, 140], [90, 600, 100, 100], [330, 620, 90, 80], [560, 610, 240, 40], [860, 600, 80, 80]];
  assert.equal(boardOf({ things: poster.map(([x, y, w, h]) => ({ name: 'red shape', box: [x, y, x + w, y + h].map((side) => side / 1000) })), kind: 'shapes' }), null);
  assert.equal(boardOf({ things: things.concat(things).slice(0, 8).map((one, at) => ({ ...one, box: [0.1 * at + 0.02, at % 2 ? 0.1 : 0.4, 0.1 * at + 0.08, at % 2 ? 0.2 : 0.5] })), kind: 'boats' }), null);
  // Things that are told by the names that are written somewhere at them.
  const shops = 'Baker Florist Tailor Butcher Grocer Chemist Optician Bank Museum'.split(' ');
  assert.equal(boardOf({ things: thingsIn(boats).map((one, at) => ({ ...one, name: shops[at] })), texts: shops.map((name, at) => ({ name, box: [0.9, 0.1 * at, 0.95, 0.1 * at + 0.02] })), kind: 'shops' }), null);
  // A name between two that were read is known, and one alone is told for none.
  const rowsOf = (...read) => gridLines(boardOf({ things, texts: thingsIn(written(read)), kind: 'boats' }), []);
  assert.ok(hasInOrder(rowsOf(['A', 60, 150], ['C', 60, 750]), 'row "A": ', 'row "B": ', 'row "C": '));
  assert.ok(hasInOrder(rowsOf(['12', 60, 150], ['10', 60, 750]), 'row "12": ', 'row "11": ', 'row "10": '));
  for (const some of [[['A', 60, 150]], [['A', 60, 150], ['K', 60, 750]], [['4', 60, 150], ['4', 60, 450]]]) {
    assert.ok(hasInOrder(rowsOf(...some), 'row "1st from the top": ', 'row "2nd from the top": ', 'row "3rd from the top": '));
  }
  assert.ok(hasInOrder(rowsOf(), 'row "1": ', 'row "2": ', 'row "3": '));
  // Names right below them.
  assert.equal(boardOf({ things, texts: thingsIn(written(named.map(([name, x, y]) => [name, x, y + 80]))), kind: 'boats', called: 'A' }), null);
});

test('what the job says about the look of a thing is told for each of them', () => {
  const things = thingsIn(boats).map((one, at) => ({ ...one, is: at !== 5 }));
  const text = gridLines(boardOf({ things, kind: 'boats', called: 'A', ask: 'Does this boat have a sail?' }), []);
  assert.ok(text.includes('row "2": 1: "green boat (yes)" | 2: "red boat (yes)" | 3: "blue boat (no)"'));
  assert.ok(text.includes('In brackets stands the answer for each of the boats: "Does this boat have a sail?"\n  In row "2" just one has "no": column "3", "blue boat"'));
  const allYes = gridLines(boardOf({ things: things.map((one) => ({ ...one, is: true })), kind: 'boats', ask: 'Does this boat have a sail?' }), []);
  assert.ok(!allYes.includes('(yes)') && !allYes.includes('In brackets'));
  assert.equal(lookIn('{"ask": "Does this boat have a sail?"}'), 'Does this boat have a sail?');
  for (const [ask, flags] of [
    ['Is this boat next to my boat?', { isSpatial: true }],
    ['Is this boat in row B?', { isSpatial: true }],
    ['Is this boat the third one from the left?', { isSpatial: true }],
    ['Is this boat red?', { isColour: true }],
  ]) assert.equal(lookIn(JSON.stringify({ ask, ...flags })), '', ask);
  assert.equal(lookIn('{"ask": "Is this boat red?"}'), '');
  assert.equal(lookIn('{"ask": null}'), '');
  assert.equal(askedOfOne('Does this boat have a blue sail?'), 'Is there a blue sail on this boat? Answer yes or no.');
  for (const ask of ['Does this boat have flags?', 'Does this boat have a flag on its mast?', 'Is this boat empty?']) assert.equal(askedOfOne(ask), `${ask} Answer yes or no.`);
  assert.deepEqual([kindIn('Boats.'), kindIn('"parking bays"'), kindIn('There are many boats in the picture, and also a bridge.'), kindIn('None.')], ['boats', 'parking bays', '', '']);
  assert.ok(everyOne('boat').startsWith('Locate every boat. '));
  assert.ok(everyOne('bench').startsWith('Locate every bench. '));
  assert.ok(everyOne('house').startsWith('Locate every house. '));
});

test('a thing in a drawing without names is clicked by its row and column, and looked at by itself once', async () => {
  const drawing = { n: 1, tag: 'A', kind: 'drawing', name: 'Jetty', of: '', now: '', x: 50, y: 50, w: 100, h: 100 };
  const screen = { drawing: () => ({ url: 'd', look: [1], placeOf: ([x, y]) => ({ x: 100 * x, y: 100 * y }) }), closeUp: ({ x, y }) => `${Math.round(x)},${Math.round(y)}` };
  const says = (kind, nth) => ({ next: nth === 1 ? '{"do": "click", "row": "P2", "column": "3"}' : '{"do": "done"}', spotting: signs, many: 'boats', every: boats, look: '{"ask": "Does this boat have a sail?"}', one: nth === 6 ? 'no' : 'yes', made: '{"done": true}' })[kind];
  const { kinds, texts, taken } = await play('Mark the boat without a sail in P2.', [drawing], says, screen);
  assert.deepEqual([count(kinds, 'many'), count(kinds, 'every'), count(kinds, 'look'), count(kinds, 'one')], [1, 1, 1, 9]);
  assert.ok(hasInOrder(texts[0], 'row "P2": 1: "green boat (yes)"', 'just one has "no": column "3", "blue boat"'));
  assert.deepEqual([taken[0].x, taken[0].y, taken[0].spot.what], [63, 45, 'row "P2", column "3" ("blue boat (no)")']);
  // A letter in the same answer doesn't stand in the way, and a thing can be named.
  for (const [answer, x] of [['{"do": "click", "on": "A", "row": "P1", "column": "1"}', 23], ['{"do": "click", "on": "green boat"}', 0]]) {
    const other = await play('Mark the boat without a sail in P2.', [drawing], (kind, nth) => (kind === 'next' && nth === 1 ? answer : says(kind, nth)), screen);
    assert.deepEqual([other.taken[0]?.on, other.taken[0]?.x ?? 0], [undefined, x]);
  }
  // What changed since is no longer told as it was, and a list that broke off or a picture that can't be cut out makes no trouble.
  const looks = [Array(4096).fill(9), Array.from({ length: 4096 }, (_, index) => (index % 64 > 36 && index % 64 < 42 && index >> 6 > 25 && index >> 6 < 32 ? 200 : 9))];
  let seen = 0;
  const later = await play('Mark the boat without a sail in P2.', [drawing], says, { ...screen, drawing: () => ({ ...screen.drawing(), url: `d${seen}`, look: looks[seen] }), async take() { seen = 1; return { over: false, result: 'the page changed: the drawing looks different there now' }; } });
  assert.ok(later.texts[1].includes('2: "red boat; Your boat (yes)" | 3: "blue boat; looks different since then"'));
  assert.equal(count(later.kinds, 'every'), 1);
  const broken = await play('Mark the red boat.', [drawing], (kind, nth) => (kind === 'every' ? boats.slice(0, -1) : says(kind, nth)), screen);
  assert.ok(!broken.texts[0].includes('- board'));
  const fails = await play('Mark the boat without a sail in P2.', [drawing], says, { ...screen, closeUp() { throw new Error('no picture'); } });
  assert.ok(!fails.texts[0].includes('- board'));
  const plain = await play('Mark the red boat.', [drawing], (kind, nth) => (kind === 'every' ? '[]' : says(kind, nth)), screen);
  assert.deepEqual([count(plain.kinds, 'look'), count(plain.kinds, 'one'), count(plain.kinds, 'named')], [0, 0, 0]);
});
