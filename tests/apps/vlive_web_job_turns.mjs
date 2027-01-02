// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// What a browser job does first, and what it leaves alone once the user speaks. The model here answers by what it is asked, and
// the user speaks at every moment at which the page waits for something.
import assert from 'node:assert/strict';
import { test } from 'node:test';

import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { KIND, NAMED, WRITTEN } from '../../apps/vlive/web/tasks/job/map/drawing.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { dictating, translating } from '../../apps/vlive/web/models/index.mjs';

const later = () => new Promise((done) => setImmediate(done));
const thing = (n, kind, name, more) => ({
  n,
  tag: ' ABCDEF'[n],
  id: n,
  kind,
  name,
  of: '',
  now: '',
  value: '',
  place: '',
  out: '',
  x: 100,
  y: 60 * n,
  w: 60,
  h: 30,
  ...more,
});
const REMARK = 'Mia, put that down!';
const CAREFUL = { map: true, careful: true };

const box = (name, x, y) => `{"bbox_2d": [${x - 30}, ${y - 30}, ${x + 30}, ${y + 30}], "label": "${name}"}`;
const inRows = (...names) => `[${names.map((name, at) => box(name, 150 + 250 * (at % 3), at < 3 ? 200 : 700)).join(', ')}]`;
const PAINTING = [thing(1, 'drawing', 'Painting', { x: 200, y: 200, w: 400, h: 400 }), thing(2, 'button', 'Reload')];

// Each scene is one job that is said. The next step goes by how many were taken, and by what the model reads. `yes` is said when the
// page asks, `sees` is what the model finds in a drawing, and `why` is what it says before each step. `takes` is all that the page does
// when nobody disturbs it.
const SCENES = {
  'a form that is sent after a yes': {
    said: 'Enter Ann and press Submit.',
    list: [thing(1, 'text field', 'Name', { now: 'empty' }), thing(2, 'button', 'Submit', { asks: true })],
    steps: [() => ({ do: 'type', on: 'A', text: 'Ann' }), () => ({ do: 'click', on: 'B' })],
    yes: true,
    takes: ['type 1', 'click 2'],
  },
  'a job in two parts': {
    said: 'Add milk and add eggs.',
    fixes: CAREFUL,
    list: [thing(1, 'button', 'Add milk'), thing(2, 'button', 'Add eggs'), thing(3, 'link', 'Settings')],
    steps: [() => ({ do: 'click', on: 'A' }), (words) => (words.includes('still open: add eggs') ? { do: 'click', on: 'B' } : { do: 'done' })],
    parts: ['add milk', 'add eggs'],
    takes: ['click 1', 'click 2'],
  },
  'a car in a painted car park': {
    said: 'Click the red car with a roof rack.',
    fixes: CAREFUL,
    list: PAINTING,
    steps: [() => ({ do: 'click', on: 'A', what: 'the red car' })],
    sees: { kind: 'cars', things: inRows('red car', 'blue car', 'blue car', 'red car', 'blue car', 'blue car'), names: 'none' },
    takes: ['click 0.15,0.2'],
  },
  'a shop on a painted map': {
    said: 'Click the shop to the right of where I am.',
    fixes: CAREFUL,
    list: PAINTING,
    steps: [() => ({ do: 'click', on: 'A', what: 'the Florist' })],
    sees: { kind: 'none', things: 'none', names: inRows('Bakery', 'Florist', 'Grocer') },
    takes: ['click 0.15,0.2'],
  },
};

// Plays a scene. At each wait `meanwhile` may do something before the answer comes. The answer then comes all the same.
function play({ said, list, steps, yes, fixes, parts = [], sees = {}, results = [], outcomes = [], why = 'Because.', turnIntent = null }, meanwhile = () => {}) {
  const log = { asked: [], looks: 0, took: [], notes: [], sent: [], ended: [], heard: 0, waits: 0, unknown: [] };
  let sound = [said];
  const wait = async (answer) => {
    log.waits += 1;
    const at = log.waits;
    await later();
    await meanwhile(at, log);
    return answer();
  };
  const answerTo = ({ sound: heard = [], ...asked }) => {
    if (asked.response_format?.json_schema?.name === 'turn_intent' && turnIntent) return JSON.stringify(turnIntent);
    const words = (asked.after ?? asked.before).at(-1).text;
    if (words.endsWith('What is the next step?')) return `${why}\n${JSON.stringify(steps[log.took.length]?.(words) ?? { do: 'done' })}`;
    if ([dictating(), translating].some(({ after }) => after[0].text === words)) return said;
    if (String(asked.instructions ?? '').includes('whether the user has agreed')) return heard.includes('yes') ? 'yes' : 'not_yes';
    if (words.split('\n').some((line) => line.startsWith('Where on this website is that done'))) return 'It is right here. {"page": "open"}';
    if (words.startsWith('The job was ')) return 'Mia. The speaker wants her to stop. {"kind": "words_to_someone_else"}';
    if (words.startsWith('Which parts')) return JSON.stringify({ parts });
    if (words.includes('"open": [2]')) return `{"open": [${log.took.at(-1) === 'click 2' ? '' : 2}]}`;
    if (words.includes('{"done": false}')) return 'It asks for more. {"done": false}';
    if (words.includes('{"true": 2}')) return '{"true": 2}';
    if (words === KIND) return sees.kind;
    if (words === WRITTEN || words === NAMED) return sees.names;
    if (words.startsWith('Locate every')) return sees.things;
    if (words.includes('The things: ')) return '{"ask": "Is there a roof rack on this car?"}';
    if (words.startsWith('Locate the')) return words.includes('JSON') ? '[120, 170, 180, 230]' : 'It is on the left.';
    if (words.includes('yes or no')) return 'no';
    log.unknown.push(words);
    return 'none';
  };
  const screen = {
    controls: [],
    cells: [],
    heard: () => (log.heard += 1),
    look: () => ((log.looks += 1), wait(() => (screen.controls = list))),
    take: (one) => (
      log.took.push(`${one.do} ${one.on ?? [one.x, one.y]}`),
      wait(() => ({
        over: false,
        result: results[log.took.length - 1] ?? `the page changed: ${log.took.length}`,
        ...(outcomes[log.took.length - 1] && { outcome: outcomes[log.took.length - 1] }),
      }))
    ),
    shown: () => 'data:shown',
    cutOut: () => 'data:cut',
    wholePage: () => 'data:page',
    closeUp: () => 'data:close',
    drawing: () => ({ url: 'data:drawing', look: Array(16).fill(1), placeOf: ([x, y]) => ({ x, y }) }),
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, ...fixes } },
    recorded: () => sound,
    send: (event) => log.sent.push(event),
    note: (kind, fields) => log.notes.push({ kind, ...fields }),
    end: (reason) => log.ended.push(reason),
    ask: (parts) => (log.asked.push(parts), wait(() => answerTo(parts))),
  });
  const ending = () => log.notes.findLast(({ kind }) => kind === 'waiting')?.ending ?? '';
  const say = (words, continued = false) => {
    sound = [words];
    return agent.said(continued);
  };
  const speak = () => agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  // Says the job, and yes if the page asks for one.
  const whole = async () => {
    await say(said);
    if (yes && ending().startsWith('Say yes')) await say('yes');
  };
  return { agent, log, ending, say, speak, whole };
}

// What has been set going so far. A step that was on its way is still noted as done.
const setGoing = ({ asked, looks, took, notes }) => ({
  asked: asked.length,
  looks,
  took: took.length,
  told: notes.filter(({ kind }) => kind === 'waiting' || kind === 'wish' || kind === 'held').length,
});

// The job as it goes when nobody disturbs it. If a question gets another wording, the model here doesn't know it any more.
const undisturbed = async (scene) => {
  const all = play(scene);
  await all.whole();
  assert.deepEqual(all.log.unknown, []);
  assert.deepEqual(all.log.took, scene.takes);
  assert.ok(all.ending().startsWith('Done, as far as I can see'));
  return all;
};

for (const [name, scene] of Object.entries(SCENES)) {
  test(`once the user speaks nothing goes on by itself: ${name}`, async () => {
    const all = await undisturbed(scene);
    for (let nth = 1; nth <= all.log.waits; nth += 1) {
      let before;
      const one = play(scene, (at, log) => {
        if (at !== nth) return;
        one.speak();
        before = setGoing(log);
      });
      await one.whole();
      assert.deepEqual(setGoing(one.log), before, `after wait ${nth}`);
      assert.deepEqual(one.log.ended, []);
    }
  });

  test(`a remark to somebody else changes nothing, whenever it comes: ${name}`, async () => {
    const all = await undisturbed(scene);
    for (const isTyped of [false, true]) {
      for (let nth = 1; nth <= all.log.waits; nth += 1) {
        const remarks = [];
        const one = play(scene, (at) => {
          if (at !== nth) return;
          if (!isTyped) one.speak();
          remarks.push(isTyped ? one.agent.typed(REMARK) : one.say(REMARK));
        });
        await one.whole();
        await Promise.all(remarks);
        assert.equal(one.agent.continues(true), false, 'what comes after a remark is no part of the job');
        if (one.ending().startsWith('Say yes')) await one.say('yes');
        assert.deepEqual(one.log.took, all.log.took, `after wait ${nth}`);
        assert.equal(one.ending(), all.ending(), `after wait ${nth}`);
      }
    }
  });
}

test('a sentence that waits for a step is left alone too when the user goes on speaking', async () => {
  let waits, before;
  const one = play(SCENES['a form that is sent after a yes'], (at, log) => {
    if (log.took.length !== 1 || waits) return;
    one.speak();
    waits = one.say(REMARK);
    one.speak();
    before = setGoing(log);
  });
  await one.whole();
  await waits;
  assert.deepEqual(setGoing(one.log), before);
});

test('an error of the server ends the session while a job runs, and says why', async () => {
  const one = play(SCENES['a job in two parts'], (at) => {
    if (at === 2) one.agent.handle({ type: 'error', error: { code: 'other', message: 'The model is gone.' } });
  });
  await one.whole();
  assert.deepEqual(one.log.ended, ['The model is gone.']);
});

test('what the page still shows goes away as soon as the user speaks, types or is understood', async () => {
  const { agent, log, say, speak } = play(SCENES['a job in two parts']);
  speak();
  assert.equal(log.heard, 1);
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 900 });
  assert.deepEqual(log.sent, [{ type: 'input_audio_buffer.clear' }]);
  await say('Add milk.');
  assert.equal(log.heard, 2);
  const typed = agent.typed('Add eggs.');
  assert.equal(log.heard, 3);
  await typed;
  assert.equal(log.heard, 4);
  assert.deepEqual(log.notes.slice(0, 2), [
    { kind: 'speech_started', ms: 0 },
    { kind: 'speech_stopped', ms: 900 },
  ]);
});

// Every reason that keeps a step back is told by itself, in this order, since the model can only do one thing about it at a time.
const heldIn = async (scene) => {
  const { log, whole, ending } = play(scene);
  await whole();
  return {
    held: log.notes.filter(({ kind }) => kind === 'held').map(({ does }) => does.slice(does.indexOf('(') + 1, -1)),
    ending: ending(),
    took: log.took,
  };
};
const checkHeld = (told, checks) => {
  assert.equal(told.length, checks.length, told.join('\n'));
  checks.forEach((check, at) => {
    const ok = typeof check === 'function' ? check(told[at]) : told[at].includes(check);
    assert.ok(ok, told[at]);
  });
};

const NOTHING_CLICKED = 'Nothing was clicked, typed or chosen on this page yet.';

test('a press is held back for the link, then for the deleting, and then the user is asked', async () => {
  const { held, ending, took } = await heldIn({
    said: 'Open the order.',
    fixes: { universalIntent: true, strictSend: false },
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view', requirements: [], requested_quantity: 1, uncertain: false,
    },
    list: [thing(1, 'link', 'Delete', { leaves: true, asks: true, risk: 'destructive_delete' })],
    steps: [() => ({ do: 'click', on: 'A' })],
  });
  checkHeld(held, ['leads to another website', 'deletes']);
  assert.equal(ending, 'Say yes if “Delete” should be pressed');
  assert.deepEqual(took, []);
});

test('the check of the page comes before the press is left to the user, and is told then too', async () => {
  const { held, ending, took } = await heldIn({
    said: "Enter Ann, but don't submit it.",
    fixes: { universalIntent: true, strictSend: false },
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: true,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['Ann'], requested_quantity: 1, uncertain: false,
    },
    list: [thing(1, 'text field', 'Name', { now: 'empty' }), thing(2, 'button', 'Submit', { asks: true })],
    steps: [() => ({ do: 'click', on: 'B' })],
  });
  assert.ok(ending.endsWith('I stopped before “Submit”, as you said.'));
  assert.deepEqual(took, []);
});

test('at “done” the page first tells what it knows by itself, then what the model says about the parts, then about all of it', async () => {
  const { held, ending } = await heldIn({
    said: 'Enter Ann and choose the colour blue.',
    fixes: CAREFUL,
    parts: ['enter Ann', 'choose blue'],
    list: [
      thing(1, 'text field', 'Name', { now: 'empty' }),
      thing(2, 'dropdown', 'Colour', { now: 'chosen: red; options: red, blue' }),
      thing(3, 'button', 'Save changes', { keepsChanges: true, unsavedSince: 'not pressed yet since "Ann" was typed', now: 'not pressed yet since "Ann" was typed' }),
      thing(4, 'button', 'Check'),
      thing(5, 'link', 'Orders'),
    ],
    steps: [() => ({ do: 'click', on: 'D' }), () => ({ do: 'type', on: 'A', text: 'Ann' }), () => ({ do: 'done', notFoundOnPage: true }), () => ({ do: 'done' })],
    results: ['the page changed: the page says: "Please enter a name first"'],
    outcomes: [{ code: 'REFUSED', refusedReason: 'Please enter a name first', requiresPrerequisite: true }],
    why: 'The colour is not listed on this page.',
  });
  checkHeld(held, [
    'Not opened yet: E. link "Orders"',
    'it was not tried again since',
    '"Save changes" was not pressed yet',
    'the job says "blue"',
    'still open: choose blue',
    'It asks for more',
  ]);
  assert.ok(ending.startsWith('Done, as far as I can see'));
});

test('a name that is not on the page is told as such, then refused once, and in the end the page gives up', async () => {
  const { held, ending, took } = await heldIn({
    said: 'Open the order.',
    list: [thing(1, 'link', 'Orders')],
    steps: [() => ({ do: 'click', on: 'Bills' })],
  });
  checkHeld(held, [
    'nothing on the list is called "Bills"',
    'nothing on the list is called "Bills"',
    (text) => text.startsWith('refused, '),
    'nothing on the list is called "Bills"',
  ]);
  assert.ok(ending.startsWith('I am stuck.'));
  assert.deepEqual(took, []);
});

test('an answer is held back because it isn’t on the page, then for the name, and then delivered', async () => {
  const { held, ending } = await heldIn({
    said: 'Press Reload and read me what Nadia Brook wrote.',
    list: [thing(1, 'text field', 'Name', { now: 'empty' }), thing(2, 'button', 'Reload')],
    steps: [() => ({ do: 'tell', text: 'three euros' })],
  });
  checkHeld(held, [
    'these words do not stand on the page',
    'the job names "Nadia" and "Brook"',
  ]);
  assert.ok(ending.endsWith('three euros'));
});
