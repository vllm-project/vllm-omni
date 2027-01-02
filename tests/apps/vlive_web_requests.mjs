// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Every request that the page can send to a model, finished and whole, against the saved ones in vlive_web_requests.txt.
// Moving a text to another file changes nothing there, and a new wording shows line by line. After a change that is wanted:
//   node tests/apps/vlive_web_requests.mjs --write
// A request much like an earlier one is saved as what is different. For every help of a browser job (`fixes` in job.mjs) the
// first request that changes when it is switched is saved too.
import assert from 'node:assert/strict';
import { readFileSync, writeFileSync } from 'node:fs';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { sessionUpdate } from '../../apps/vlive/web/runtime/live_loop.mjs';
import { computer } from '../../apps/vlive/web/tasks/computer/task.mjs';
import { form } from '../../apps/vlive/web/tasks/form/form.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { sessionUpdate as listSessionUpdate } from '../../apps/vlive/web/runtime/list_loop.mjs';
import { Computer } from '../../apps/vlive/web/tasks/computer/world.mjs';
import { question, requestQuestion } from '../../apps/vlive/web/models/index.mjs';
import { squares } from '../../apps/vlive/web/tasks/squares/screen.mjs';
import { tab } from '../../apps/vlive/web/tasks/practice/task.mjs';
import { secondQuestion } from '../../apps/vlive/web/tasks/squares/which_square.mjs';
import {
  agreeing,
  belonging,
  belongingNews,
  changing,
  clicking,
  entering,
  finishing,
  halting,
  live,
  pointing,
  reallyStopping,
  recallingAgain,
  replying,
  sending,
  stopping,
  transcribing,
  writeDown,
} from '../../apps/vlive/web/models/index.mjs';

const VALUES = '../../apps/vlive/web/models/qwen_omni/values.mjs';
const SAVED = fileURLToPath(new URL('./vlive_web_requests.txt', import.meta.url));
const MODEL = 'm';
const RATE = 16_000;
const FIRST = [Int16Array.of(1, 2, 3).buffer];
const LATER = [Int16Array.of(4, 5).buffer];

const requests = [];
// `like` names an earlier request that this one is a version of.
const add = (name, body, like) => requests.push([name, body, like]);

// What is said to the squares and the order form.
const heard = (name, asked, { sound = FIRST, about } = {}) => add(name, requestQuestion(asked, MODEL, sound, RATE, about));

// One question depends on the language of the browser.
async function inLanguage(language) {
  Object.defineProperty(globalThis, 'navigator', { value: { language }, configurable: true });
  return import(`${VALUES}?${language}`);
}

async function spokenQuestions() {
  const RED = { colour: 'red', times: 2 };
  const ANSWERED = [...FIRST, replying.to, ...LATER];
  heard('squares, what is wanted', clicking);
  heard('squares, a stop while it clicks', halting);
  heard('squares, which one, nothing before', pointing);
  heard('squares, which one, after two clicks', pointing, { about: RED });
  heard('squares, which one, after a colour', pointing, { about: { colour: 'red' } });
  const clues = { mouse: 'blue', wordRule: true };
  for (const [name, last] of [
    ['nothing before', undefined],
    ['after this one', { colour: 'blue', times: 1 }],
    ['after another one', RED],
  ])
    add(`squares, a nickname, ${name}`, secondQuestion(MODEL, 'click this hedgehog', 'something_else', { ...clues, last }));
  heard('form, a stop', stopping);
  heard('form, a stop in two pieces', stopping, { sound: ANSWERED });
  heard('form, a stop, asked again', reallyStopping);
  heard('form, for the form or not', belonging);
  heard('form, for the form or not, again', belongingNews);
  heard('form, a change', changing);
  heard('form, a new entry', entering);
  heard('form, a wish to send', sending);
  heard('form, finished', finishing);
  heard('form, the shorter question about the answer', agreeing, { sound: ANSWERED });
  heard('form, the answer to its question', replying, { sound: ANSWERED });
  heard('form, all values', (await inLanguage('en-US')).recalling);
  heard('form, all values, Chinese browser', (await inLanguage('zh-CN')).recalling);
  heard('form, all values again, nothing held', recallingAgain, { about: {} });
  heard('form, all values again, a name held', recallingAgain, { about: { Name: 'Ann' } });
  heard('form, all values again, all held', recallingAgain, { about: { Name: 'Ann', City: 'Oslo', Size: 'small' } });
  heard('form, word for word', transcribing);
}

// What the model is told while it clicks by itself.
function liveSessions() {
  add('squares, live', sessionUpdate(MODEL, RATE, squares));
  add('form, live', sessionUpdate(MODEL, RATE, form));
  add('form, live, with an early start', sessionUpdate(MODEL, RATE, { ...form, startsEarly: true }));
  add('lists and browser jobs, live', listSessionUpdate(MODEL, RATE));
  const reasons = [['stale', 'click'], ['speaking'], ['after_stop'], ['finished'], ['waiting'], ['replaced'], ['spoken'], ['unasked'], ['early']];
  add('live, what the page says', {
    squares: [
      squares.hit('red', '2 squares', '1 red, 1 blue'),
      squares.again('2 squares', '2 red'),
      squares.means('red'),
      squares.another('red'),
      squares.nothingHit,
    ],
    form: [form.reminder, form.nothingHit],
    'not applied': [...reasons, ['dropped'], ['dropped', 'The plan is over.'], ['invalid', 'click needs x'], ['wait'], ['kept']].map((why) =>
      live.notApplied(...why),
    ),
  });
}

// The lists of steps for the pretend computer and for the older task on a tab.
function lists() {
  const files = new Computer();
  const PAGE = ['Friday', 'Saturday', 'Food', 'Add', 'Send'].map((name) => ({ name, field: name === 'Food', harmless: name !== 'Send' }));
  const steps = [{ does: 'open cat.jpg' }, { does: 'write “Salt” into todo.txt' }];
  const before = { heard: 'Open the cat', done: steps, ending: 'I kept poem.txt.', doing: { does: 'delete poem.txt' } };
  for (const [name, more] of [
    ['a first sentence', {}],
    ['with steps done', { done: steps }],
    ['after a sentence that was cut off', { before }],
    ['after a sentence that did nothing', { before: { heard: 'Hello', done: [], ending: '' } }],
    ['a wish without steps', { missed: 'to see the cat' }],
    ['the tasks in a file', { follow: 'todo.txt' }],
  ]) {
    const about = { done: [], screenshot: () => 'data:screen', ...more };
    const ask = (task, controls) => question(MODEL, task.list.question({ ...about, controls }), FIRST, RATE);
    add(`computer, ${name}`, ask(computer, files.controls()));
    if (!more.follow) add(`tab, ${name}`, ask(tab, PAGE));
  }
}

async function dictation() {
  const asked = [];
  const written = ['Start dictation.', 'See you at five.', '开始听写。', '我们五点见。'];
  let sound = [];
  const screen = Object.assign(new Computer(), { open: 'todo.txt' });
  const newAgent = () =>
    new computer.dictation.loop.Agent({
      screen,
      task: computer,
      recorded: () => sound,
      send() {},
      note() {},
      end: assert.fail,
      screenshot: () => 'data:screen',
      commandOf: (seg) => (String(seg).includes('开始听写') ? { command: 'start_dictation', language: 'Chinese' } : null),
      ask: async (parts, signal) => {
        // The loop of the computer asks as well. It gives way as soon as the dictation begins.
        if (parts.begins) asked.push(question(MODEL, parts, parts.sound, RATE));
        else await new Promise((_, reject) => signal.addEventListener('abort', () => reject(signal.reason)));
        return `${written.shift()}"`;
      },
    });
  for (const language of ['English', 'Chinese']) {
    const agent = newAgent();
    for (sound of [FIRST, LATER]) {
      agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
      await agent.said(false);
    }
    add(`dictation, how it begins, before ${language}`, asked.shift());
    add(`dictation, ${language}`, asked.shift());
  }
}

const isPassiveKind = (kind) =>
  kind === 'text' || kind === 'picture' || kind === 'scroll area' || (kind.startsWith('drawn') && !kind.includes('\n'));

// What is on a page, from top to bottom: [kind, name, more]. What can be used gets the next letter.
function list(things) {
  let last = 0;
  return things.map(([kind, name, { n, ...more } = {}], index) => {
    const isUsed = n ?? !isPassiveKind(kind);
    if (isUsed) last += 1;
    const known = isUsed ? { n: last, tag: String.fromCharCode(64 + last) } : { n: 0 };
    return { kind, name, now: '', value: '', of: '', place: '', x: 100, y: 40 * (index + 1), w: 50, h: 20, ...known, ...more };
  });
}
const click = (letter) => `Because.\n{"do": "click", "on": "${letter}"}`;
const type = (letter, text) => `Because.\n{"do": "type", "on": "${letter}", "text": "${text}"}`;
const scroll = (dy) => `Because.\n{"do": "scroll", "dy": ${dy}}`;
const tell = (words) => `Because.\n{"do": "tell", "text": "${words}"}`;
const DONE = 'All is there.\n{"do": "done"}';
const wants = (kind) =>
  ` the person working on the web page. The speaker wants it.\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`;

const FIELD = ['text field', '', { now: 'empty' }];
const FORM = [['text', 'Name'], FIELD, ['button', 'Submit']];
const MORE = [FIELD, ['button', 'More']];
const MAIL = [
  ['text', 'Ann'],
  ['item', 'trash', { of: 'Ann Hello there' }],
  ['button', 'Send'],
];
const INBOX = ['Ann Hello there', 'Ben Lunch'].flatMap((of) => [
  ['item', 'star', { of }],
  ['item', 'trash', { of }],
  ['item', of],
]);
const NAMES = [
  ['item', 'Nani Hello there'],
  ['item', 'Ben See you'],
];
const boxes = (...on) => ['laughable', 'water', 'carve', 'favor'].map((name) => ['checkbox', name, { now: on.includes(name) ? 'on' : 'off' }]);
const SHAPES = [
  ['drawn circle', '', { w: 10, h: 10, colour: 'red' }],
  ['drawn rect', '', { w: 30, h: 30, colour: 'red' }],
  ['drawn circle', '', { w: 10, h: 10, colour: 'blue' }],
  ['button', '1'],
  ['button', '2'],
];
const dish = (of, pictures, number) => [
  ['text', of],
  ...pictures.map((name) => ['picture', name, { of }]),
  ['item', '-', { of }],
  ...(number ? [['text', number]] : []),
  ['item', '+', { of }],
];
const menu = (salad, bread, curry) => [
  ...dish('Salad', ['vegan', 'hot'], salad),
  ...dish('Bread', ['hot'], bread),
  ...dish('Curry', ['vegan'], curry),
  ...dish('Cola', [], ''),
  ['button', 'Order!'],
];
const tiles = (...marked) =>
  ['rgb(255, 0, 0)', 'rgb(139, 0, 0)', 'rgb(0, 0, 255)'].map((colour, at) => ['item', '', { colour, now: marked.includes(at) ? 'marked' : '' }]);
const pager = (names, open) => [
  ...names.map((name) => ['link', name]),
  ...['1', '2', '3'].map((name) => ['link', name, { place: 'number of a page', now: name === open ? 'marked' : '' }]),
];
const blocks = (value) => [...Array(3).fill(['item', 'block', { n: 0 }]), ['number field', '', { now: `it says "${value}"`, value }], ['button', 'Submit']];
const closed = (name, more) => ['item', name, { now: 'closed', ...more }];
const VEGAN = 'Order 2 items that are vegan. Then press "Order!".';
const SIMILAR = 'Select words similar to adore, water and click Submit.';

// The first look at a page, for what the page says about it.
const LOOKS = [
  ['Press Submit.', FORM],
  ['Press Submit.', []],
  ['How many shapes are red?', SHAPES],
  ['How many small red shapes are there?', SHAPES],
  ['How many Large items are there?', SHAPES],
  ['How many red circles are there?', ['rgb(255, 0, 0)', 'rgb(0, 0, 255)'].map((colour) => ['drawn circle', '', { w: 10, h: 10, colour }])],
  [
    "Forward Ann Ben's latest email.",
    [
      ['item', 'star', { of: 'Ann Hello' }],
      ['item', 'Ann Hello'],
      ['item', 'star', { of: 'Ben Hi' }],
      ['item', 'Ben Hi'],
    ],
  ],
  ['Delete the mail by Ann.', INBOX],
  ["Open Ann's email.", INBOX.map(([kind, name, more]) => [kind, name, { ...more, ...(name.startsWith('Ann') && { out: 'below' }) }])],
  [
    'Find and click on the link "ut".',
    [
      ['item', 'Section #2', { opens: true, drawn: ['Section #2', 'Sed ut perspiciatis.'] }],
      ['text', 'Sed ut perspiciatis.'],
    ],
  ],
  ['Expand the sections below, to find and click on the link "urna".', [closed('Section #1'), closed('Section #2')]],
  ['Expand the sections below, to find and click on the link "urna".', [closed('Section #1'), closed('Section #2'), ['scroll area', '', { holds: ['urna'] }]]],
  ['Switch between the tabs to find and click on the link "urna".', pager([], '1')],
  ['Open the 2nd search result.', pager(['Ann', 'Ben', 'Cleo'], '1')],
  ['Open the 5th search result.', pager(['Ann', 'Ben', 'Cleo'], '1')],
  [SIMILAR, boxes('laughable', 'water')],
  [SIMILAR, boxes('water', 'carve', 'favor')],
  ['Select words similar to adore, funny and click Submit.', boxes('laughable', 'carve', 'favor')],
  ['Select words similar to adore and click Submit.', boxes('favor')],
  ['Select water and carve and click Submit.', boxes('laughable', 'carve', 'favor')],
  ['Select water and carve and click Submit.', boxes('water', 'carve')],
  [
    'Book the shortest flight.',
    [
      ['text', '3h 5m'],
      ['button', 'Book flight for $1,312'],
      ['text', '45m'],
      ['button', 'Book flight for $990', { out: 'below' }],
    ],
  ],
  [
    'Book the most expensive flight.',
    [
      ['text', '3h 5m'],
      ['button', 'Book flight for $1,312'],
      ['text', '45m'],
      ['button', 'Book flight for $990', { out: 'above' }],
    ],
  ],
  [
    'Buy the cheapest one.',
    [
      ['button', 'Buy for $5', { now: 'switched off' }],
      ['button', 'Buy for $8'],
      ['button', 'Buy for $9'],
    ],
  ],
  [
    'Enter the username "ann" and press login.',
    [
      ['text field', 'User'],
      ['text', 'Exit to home page?'],
      ['button', 'OK'],
      ['button', 'Cancel'],
    ],
  ],
  [VEGAN, menu('', '', '')],
  [VEGAN, menu('1', '1', '')],
  [VEGAN, menu('1', '', '1')],
  ['Order 2 items that are Salad.', menu('', '1', '')],
  ['Type the 3rd word.', [['text', 'Whales – really large.']]],
  [
    'Enter 03/04/2016 and press Submit.',
    [
      ['text field', 'Date:', { now: '03/05/2016' }],
      ['button', 'Submit'],
    ],
  ],
  [
    'Click on the link "urna.".',
    [
      ['link', 'urna'],
      ['link', 'urna.'],
    ],
  ],
  [
    'Click on the link "urna.".',
    [
      ['link', 'urna.'],
      ['link', 'urna,'],
    ],
  ],
  [
    'Click on the link "urna".',
    [
      ['link', 'urna'],
      ['link', 'urna,'],
    ],
  ],
  [
    'Click on the link "Urna".',
    [
      ['link', 'urna'],
      ['link', 'Urna'],
    ],
  ],
  [
    'Search for "python" and open the first one.',
    [
      ['link', 'python'],
      ['link', 'Python'],
    ],
  ],
  [
    'Click "PYTHON".',
    [
      ['link', 'python'],
      ['link', 'Python'],
    ],
  ],
  ['Type the number of blocks into the textbox and press Submit.', blocks('3')],
  ['Type the number of blocks into the textbox and press Submit.', blocks('5')],
  [
    'Mark the numbers below as odd or even.',
    ['-3', '4', '8'].flatMap((of) => [
      ['button', 'odd', { of, now: of === '8' ? '' : 'marked' }],
      ['button', 'even', { of }],
    ]),
  ],
  [
    'Pull the slider to the right.',
    [
      ['slider', 'Volume', { now: 'at 3', w: 200, down: undefined }],
      ['drawn line', '', { w: 80, h: 4, down: true }],
      ['text', 'loud', { colour: '#777' }],
    ],
  ],
];

// Whole jobs. `says` is what the user says or types, `pages` what the page shows at each look, `results` what became of each
// step if not that the page changed, and `answers` what the model answers to each kind of question. Without an answer it says
// that the job is done. In place of an answer the user can say something meanwhile.
const CHANGED = 'the page changed';
const NOTHING = 'nothing changed';
const OVER = 'the page is done';
const JOBS = {
  'a spoken job': {
    says: [FIRST],
    pages: [FORM],
    results: [CHANGED, OVER],
    answers: { written: ['Enter Ann and press Submit.'], step: [type('A', 'Ann'), click('B')] },
  },
  'a spoken job in Chinese': { says: [FIRST], pages: [FORM], answers: { written: ['Set it to four.'], 'as said': ['把数字选成四。'], step: [click('B')] } },
  'names that sound alike': {
    says: [FIRST],
    pages: [
      NAMES,
      [
        ['text field', 'to:', { now: 'Nanny' }],
        ['button', 'send forward'],
      ],
    ],
    answers: { written: ['Forward the mail from Ben to Nanny.'], step: [click('B'), click('B'), click('B')] },
  },
  'a name on an earlier page': {
    says: [FIRST],
    pages: [
      [
        ['item', 'Darsey Amet. In dignissim'],
        ['item', 'Nani Lorem. Lacus'],
      ],
      [
        ['item', 'send forward'],
        ['text field', 'to:', { now: 'empty' }],
      ],
    ],
    answers: { written: ['Forward the email from Darcy to Nanny.'], step: [click('A')] },
  },
  'no recording in writing': { says: [FIRST], pages: [FORM], answers: { written: [click('B')], step: [click('B')] } },
  'scrolling to and fro': {
    says: [FIRST],
    pages: [MORE],
    results: ['the page changed: moved down, the end is reached', 'the page changed: moved up, the top is reached'],
    answers: { written: ['Look around.'], step: [scroll(100), scroll(-100), scroll(100)] },
  },
  'nothing happens': { says: [FIRST], pages: [MORE], results: Array(6).fill(NOTHING), answers: { written: ['Go.'], step: Array(6).fill(click('B')) } },
  'on and off again': {
    says: ['Go.'],
    pages: [MORE],
    results: ['the page changed: it is marked now', 'the page changed: it is no longer marked'],
    answers: { step: Array(3).fill(click('B')) },
  },
  'round in a circle': {
    says: ['Go.'],
    pages: [MORE],
    results: ['Book', 'Library', 'Book', 'Library'].map((name) => `the page "${name}" is open now`),
    answers: { step: [click('A'), click('B'), click('A'), click('B'), click('A')] },
  },
  'answers that are no step': { says: ['Go.'], pages: [MORE], results: [NOTHING], answers: { step: ['no step', click('Blog'), click('A')] } },
  'more steps than are told': { says: ['Go.'], pages: [MORE], answers: { step: Array.from({ length: 22 }, (_, at) => scroll(100 + at)) } },
  'a link that leaves': {
    says: ['Go.'],
    pages: [
      [
        ['link', 'News', { leaves: true }],
        ['button', 'Close'],
      ],
    ],
    answers: { step: [click('A'), click('A')] },
  },
  'pages of results': {
    says: ['Search for "Dan", then click the 5th search result.'],
    pages: [pager(['Ann', 'Ben', 'Cleo'], '1'), pager(['Dan', 'Eve', 'Fay'], '2')],
    answers: { step: [click('E'), click('B')] },
  },
  'tabs that were looked at': {
    says: ['Switch between the tabs to find and click on the link "urna".'],
    pages: [pager([], '1'), pager([], '2')],
    results: ['the page changed: "2" is marked now'],
    answers: { step: [click('B')] },
  },
  'an offer that nobody took': {
    says: ['Fly from Oslo.'],
    pages: [
      [['text field', 'From']],
      [
        ['text field', 'From', { now: 'it says "Oslo"' }],
        ['item', 'Oslo, Norway'],
      ],
      [['text field', 'From', { now: 'it says "Oslo"' }]],
    ],
    results: ['the page changed: in sight now: "Oslo, Norway"'],
    answers: { step: [type('A', 'Oslo'), click('A')] },
  },
  'words that are similar': {
    says: [SIMILAR],
    pages: [
      [...boxes('carve'), ['button', 'Submit']],
      [...boxes('carve', 'favor'), ['button', 'Submit']],
    ],
    answers: { pairs: ['"adore" is similar to "favor".\n"water" is similar to "water".'], step: [click('D'), click('E')] },
  },
  'shades of a colour': {
    says: ['Select all the shades of red and press Submit.'],
    pages: [
      [...tiles(), ['button', 'Submit']],
      [...tiles(0, 2), ['button', 'Submit']],
    ],
    answers: { step: [click('A'), click('D')] },
  },
  'tiles without a colour': {
    says: ['Select all the red tiles and press Submit.'],
    pages: [
      [
        ['item', ''],
        ['item', '', { now: 'marked' }],
        ['button', 'Submit'],
      ],
    ],
    answers: { step: [click('B'), click('C')], looks: ['red', 'blue'] },
  },
  'blocks to count': {
    says: ['Type the total number of blocks into the textbox and press Submit.'],
    pages: [
      [
        ['text field', '', { now: 'it says "2"', value: '2' }],
        ['button', 'Submit'],
      ],
    ],
    answers: { step: [type('A', '2'), click('B')], looks: ['[{"bbox_2d": [1, 2, 3, 4]}]'] },
  },
  'too much on the plate': { says: [VEGAN], pages: [menu('1', '1', '')], answers: { step: [click('B'), click('I')] } },
  'a rare name': {
    says: ['Write the mail to Babara and press Send.'],
    pages: [
      [
        ['text field', 'to:', { now: 'Barbara' }],
        ['button', 'Send'],
      ],
    ],
    answers: { step: [click('A'), click('B')] },
  },
  'an empty field': {
    says: ['Forward the mail from Ann to Ben.'],
    pages: [
      [
        ['text field', 'to:', { now: 'empty' }],
        ['button', 'Send'],
        ['item', 'Forward'],
      ],
    ],
    answers: { step: [click('C'), click('B')] },
  },
  'a trash that nobody asked for': {
    says: [FIRST],
    pages: [INBOX],
    answers: { written: ['Forward the email from Ann to Ben.'], step: [click('B'), click('C')] },
  },
  'a yes by voice, then the next one': {
    says: ['Send it to Ann, and then to Ben.', FIRST],
    pages: [MAIL],
    results: ['nothing was done: something else lies over it now', 'it is not known whether this was done, look at the page'],
    answers: { agreed: ['yes'], step: [click('B'), click('B')] },
  },
  'a no by voice': { says: ['Send it.', FIRST], pages: [MAIL], answers: { agreed: ['no'], step: [click('B')], talk: [wants('stop_request')] } },
  'a last press that is left to the user': {
    says: ["Enter Ann, but don't submit it.", LATER],
    pages: [FORM],
    answers: { step: [type('A', 'Ann'), click('B')], agreed: ['not_yes'], talk: [wants('stop_request')] },
  },
  'something that was not said': {
    says: ['Order three of it for Ada Brook.', LATER],
    pages: [
      [
        ['text field', 'Name', { now: 'Ada Brook' }],
        ['text field', 'Postcode', { now: 'SW1A 2AA' }],
        ['button', 'Order'],
      ],
    ],
    answers: { step: [type('A', 'Ada Brook'), type('B', 'SW1A 2AA'), click('C'), click('C')], agreed: ['yes'] },
  },
  'changed by voice when it is done': {
    says: ['Enter Ann.', LATER],
    pages: [FORM],
    answers: { step: [type('A', 'Ann'), DONE, DONE, type('A', 'Ben')], talk: [wants('change_request')], joined: [' Enter Ben.'] },
  },
  'changed by typing after a stop of the page': {
    says: ['Go.', 'no, Ben'],
    pages: [FORM],
    results: Array(4).fill(NOTHING),
    answers: { step: [...Array(4).fill(click('B')), DONE], talk: [wants('change_request')], joined: [' Go to Ben.'] },
  },
  'a second half': {
    says: [FIRST, { sound: LATER, continued: true }],
    pages: [FORM],
    answers: { written: ['Enter Ann', 'Enter Ann and press Submit.'], step: [type('A', 'Ann'), DONE, DONE], talk: [wants('change_request')] },
  },
  'a second half before the first step': {
    says: [FIRST],
    pages: [FORM],
    answers: { written: ['Enter Ann', 'Enter Ann and press Submit.'], step: [{ sound: LATER, continued: true }], talk: [wants('change_request')] },
  },
  'stopped, and then on again': {
    says: ['Enter Ann.', 'go on'],
    pages: [FORM],
    answers: { step: [type('A', 'Ann'), { sound: LATER }], talk: [wants('stop_request'), wants('continuation_request')] },
  },
  'something new': {
    says: ['Enter Ann.', LATER],
    pages: [FORM],
    answers: { written: ['Open the news.'], step: [DONE, DONE], talk: [wants('new_request')] },
  },
  'an answer in words': {
    says: ['When does the shop open?'],
    pages: [
      [
        ['text', 'Open from nine to five.'],
        ['button', 'Order'],
      ],
    ],
    answers: { step: [DONE, tell('At ten.'), tell('Open from nine to five.')] },
  },
  'an answer about somebody who is not there': {
    says: ['What is the address of Ginny?'],
    pages: [
      [
        ['text', 'Ann, 5 Elm Road'],
        ['button', 'More'],
      ],
    ],
    answers: { step: [tell('Ann, 5 Elm Road')] },
  },
  'an answer that is cut off': {
    says: ['Read me the first mail.'],
    pages: [
      [
        ['item', 'Dear Ann, we would like ..'],
        ['button', 'Next'],
      ],
    ],
    answers: { step: [tell('Dear Ann, we would like'), tell('Dear Ann, we would like')] },
  },
  'a press and an answer': {
    says: ['Press Order and tell me when they open.'],
    pages: [
      [
        ['text', 'Open from nine to five.'],
        ['button', 'Order'],
      ],
    ],
    answers: { step: [tell('Open from nine to five.')] },
  },
};

// Which of the questions of the loop this is.
function kindOf({ begins = '', before = [], after = [], form = '' }) {
  const [first, last] = [before[0], after.at(-1)?.text ?? ''];
  if (last.startsWith('The job: ') && last.includes('\n\nSteps so far', 'The job: '.length)) return 'step';
  if (before.concat(after).some(({ image_url: image }) => image)) return 'looks';
  if (begins.startsWith('The speaker')) return 'talk';
  if (begins.startsWith('The job is')) return 'joined';
  if (typeof form === 'string' && (form.startsWith('(yes|') || form.includes('"answer"'))) return 'agreed';
  if (typeof first?.text === 'string' && first.text.startsWith('The job: Select')) return 'pairs';
  return last === writeDown() ? 'as said' : 'written';
}

// Plays a job and returns its requests. With `onlyFirst` it is stopped after the first one.
async function play({ says, pages, results = [], answers = {} }, fixes, onlyFirst = false) {
  const asked = [];
  const [looks, outcomes] = [pages.map(list), [...results]];
  const left = Object.fromEntries(Object.entries(answers).map(([kind, all]) => [kind, [...all]]));
  let sound = [];
  let meanwhile;
  const screen = {
    controls: [],
    heard() {},
    look: async () => (screen.controls = looks.length > 1 ? looks.shift() : looks[0]),
    shown: () => 'data:screen',
    cutOut: ({ tag }) => `data:${tag}`,
    wholePage: (width) => `data:page,${width}`,
    take: async () => (outcomes[0] === OVER ? { over: true, result: OVER } : { over: false, result: outcomes.shift() ?? CHANGED }),
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes },
    recorded: () => sound,
    send() {},
    note() {},
    end: assert.fail,
    ask: async (parts, signal) => {
      asked.push(question(MODEL, parts, parts.sound ?? sound, RATE));
      if (onlyFirst) agent.stop();
      signal.throwIfAborted();
      const kind = kindOf(parts);
      const answer = left[kind]?.shift() ?? { step: DONE, written: 'Go.' }[kind] ?? '';
      if (typeof answer === 'string') return answer;
      agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
      sound = answer.sound;
      meanwhile = agent.said(answer.continued ?? false);
      return signal.throwIfAborted();
    },
  });
  for (const one of says) {
    if (typeof one === 'string') await agent.typed(one);
    else {
      sound = one.sound ?? one;
      await agent.said(one.continued ?? false);
    }
    await meanwhile;
  }
  return asked;
}

const JOBS_AND_LOOKS = [
  ...LOOKS.map(([says, page], at) => [`look ${at + 1}, ${says}`, { says: [says], pages: [page] }, true]),
  ...Object.entries(JOBS).map(([name, one]) => [`job, ${name}`, one, false]),
];

async function browserJobs() {
  const played = [];
  for (const [name, one, onlyFirst] of JOBS_AND_LOOKS) {
    const all = await play(one, job.fixes, onlyFirst);
    played.push(all.map((body) => linesOf(body)));
    for (const [at, body] of all.entries()) add(onlyFirst ? name : `${name}, ${at + 1}`, body);
  }
  // The first request that is another one with the help switched, of the job where the least is different.
  const same = [];
  for (const [fix, isOn] of Object.entries(job.fixes).filter(([k]) => k !== 'fastFirst')) {
    let best;
    if (fix === 'stateLedger') continue;
    for (const [at, [name, one, onlyFirst]] of JOBS_AND_LOOKS.entries()) {
      const all = await play(one, { ...job.fixes, [fix]: !isOn }, onlyFirst);
      const step = Array.from({ length: Math.max(all.length, played[at].length) }, (_, index) => index).find(
        (index) => all[index] === undefined || String(linesOf(all[index])) !== String(played[at][index]),
      );
      if (step === undefined) continue;
      const [before, now] = [played[at][step], all[step] && linesOf(all[step])];
      const much = before && now ? changes(before, now).length : Infinity;
      const like = onlyFirst ? name : `${name}, ${step + 1}`;
      if (!best || much < best.much) best = { much, like, body: all[step] ?? 'no request' };
    }
    if (best) add(`${isOn ? 'without' : 'with'} “${fix}”, ${best.like}`, best.body, best.like);
    else same.push(fix);
  }
  add('helps that change no request here', same.filter((k) => k !== 'canvasWatch' && k !== 'gamePlay' && k !== 'relational'));
}

// A body as lines, with nothing left out. A text of several lines is a list of them.
const linesOf = (body) =>
  JSON.stringify(body, (_, value) => (typeof value === 'string' && value.includes('\n') ? { lines: value.split('\n') } : value), 1).split('\n');

// Where a line stands: in which message, and at which line of it. So a longer text moves nothing in the messages after it.
function placeOf(lines, at) {
  const start = lines.slice(0, at + 1).findLastIndex((line) => line.startsWith('   "role": '));
  return `${lines.slice(0, start + 1).filter((line) => line.startsWith('   "role": ')).length}:${at - Math.max(start, 0)}`;
}

// What makes one text of another: “@ 2:12 -3” takes away three lines of the second message, from its 12th on, and “+” brings
// the new ones for them.
function changes(before, now) {
  let [start, end] = [0, 0];
  while (start < Math.min(before.length, now.length) && before[start] === now[start]) start += 1;
  while (end < Math.min(before.length, now.length) - start && before.at(-1 - end) === now.at(-1 - end)) end += 1;
  const [from, to] = [before.slice(start, before.length - end), now.slice(start, now.length - end)];
  // How many lines the rests of both have in common.
  const common = Array.from({ length: from.length + 1 }, () => new Uint16Array(to.length + 1));
  for (let i = from.length - 1; i >= 0; i -= 1)
    for (let j = to.length - 1; j >= 0; j -= 1) common[i][j] = from[i] === to[j] ? common[i + 1][j + 1] + 1 : Math.max(common[i + 1][j], common[i][j + 1]);
  const lines = [];
  let [i, j] = [0, 0];
  while (i < from.length || j < to.length) {
    const [firstOut, firstIn] = [i, j];
    while ((i < from.length || j < to.length) && !(i < from.length && j < to.length && from[i] === to[j])) {
      if (j >= to.length || (i < from.length && common[i + 1][j] >= common[i][j + 1])) i += 1;
      else j += 1;
    }
    if (i > firstOut || j > firstIn) lines.push(`@ ${placeOf(before, start + firstOut)} -${i - firstOut}`, ...to.slice(firstIn, j).map((line) => `+${line}`));
    else [i, j] = [i + 1, j + 1];
  }
  return lines;
}

// Everything as one text. A request is saved as what is different from the one before it, from the one that it is a version of or
// from one that is saved whole, if that is short.
function saved() {
  const [whole, done] = [new Map(), new Map()];
  let last;
  return requests.map(([name, body, version]) => {
    const lines = linesOf(body);
    const near = new Map([...whole, ...[last, version].filter((one) => done.has(one)).map((one) => [one, done.get(one)])]);
    const [like, less] = [...near]
      .map(([other, before]) => [other, changes(before, lines)])
      .reduce((best, one) => (one[1].length < best[1].length ? one : best), ['', { length: lines.length / 2 }]);
    if (!like) whole.set(name, lines);
    done.set(name, lines);
    last = name;
    return [name, [`## ${name}`, ...(like ? [`like ${like}`, ...less] : lines)].join('\n')];
  });
}

async function all() {
  await spokenQuestions();
  liveSessions();
  lists();
  await dictation();
  await browserJobs();
  return saved();
}

function splitSavedSections(raw) {
  const sections = [];
  let start = 0;
  while (true) {
    const sep = raw.indexOf('\n\n## ', start);
    if (sep === -1) {
      sections.push(raw.slice(start));
      break;
    }
    sections.push(raw.slice(start, sep));
    start = sep + 2;
  }
  return sections;
}

const now = await all();
if (process.argv.includes('--write')) writeFileSync(SAVED, `${now.map(([, text]) => text).join('\n\n')}\n`);
else
  test('every request is the saved one, letter for letter', () => {
    const before = new Map(
      splitSavedSections(readFileSync(SAVED, 'utf8').trimEnd()).map((text) => [text.split('\n')[0].slice(3), text]),
    );
    for (const [name, text] of now) assert.equal(text, before.get(name), `${name} is another request now`);
    assert.deepEqual(
      [...before.keys()],
      now.map(([name]) => name),
    );
  });
