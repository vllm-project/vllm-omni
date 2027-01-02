// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { computer } from '../../apps/vlive/web/tasks/computer/task.mjs';
import { Agent } from '../../apps/vlive/web/runtime/list_loop.mjs';
import { names, tellsApart, without } from '../../apps/vlive/web/lib/text.mjs';
import { FILES } from '../../apps/vlive/web/tasks/computer/world.mjs';

const ALL = Object.keys(FILES);
let screen, agent, answers, questions, notes;

beforeEach(() => {
  mock.method(globalThis, 'setTimeout', (go) => setImmediate(go));
  [answers, questions, notes] = [[], [], []];
  screen = new computer.Screen();
  agent = new Agent({
    screen,
    task: computer,
    send: () => {},
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    recorded: () => ['a sentence'],
    end: assert.fail,
    ask: async (question) => {
      questions.push(question.before[1].text);
      return answers.shift();
    },
  });
});

const answer = (steps, more) => JSON.stringify({ heard: 'the words', not_meant: '', wish: 'something', cannot: '', follow: '', steps, also_fits: [], ...more });
const about = (more) => ({ controls: screen.controls(), done: [], screenshot: () => 'data:image/jpeg;base64,', ...more });
const read = (steps, more, now) => computer.list.read(answer(steps, more), about(now));
const does = (steps) => steps.map((step) => step.does);
const opened = (name) => ({ act: 'open', name, does: `open ${name}` });
const wrote = (text, name) => ({ act: 'write', name, text, does: `write “${text}” into ${name}` });
const ending = () => notes.findLast(({ kind }) => kind === 'waiting').ending;

test('the question offers only what is on this computer now', () => {
  delete screen.files['poem.txt'];
  const { tool, before } = computer.list.question(about({ done: [{ act: 'delete', name: 'poem.txt', does: 'delete poem.txt' }] }));
  const { required, properties } = JSON.parse(tool).function.parameters;
  const step = properties.steps.items.properties;
  assert.deepEqual(required, ['heard', 'not_meant', 'wish', 'cannot', 'follow', 'steps', 'also_fits']);
  assert.deepEqual(step.open.enum, ['todo.txt', 'cat.jpg', 'budget.txt', 'Files', 'Terminal']);
  assert.deepEqual(step.into.enum, ['todo.txt', 'budget.txt']);
  assert.deepEqual(step.delete.enum, ['todo.txt', 'cat.jpg', 'budget.txt']);
  assert.equal(before[0].type, 'image_url');
  assert.ok(before[1].text.startsWith('Already done for this request: delete poem.txt. '));
});

test('the list of the model becomes the steps that the page takes', () => {
  const steps = [{ open: 'cat.jpg' }, { write: 'Salt\nPepper\n', into: 'todo.txt' }, { run: 'ls\n' }, { undo: 'the last line' }];
  const heard = 'Show me the cat, and salt and pepper on the to-do list.';
  assert.deepEqual(read(steps, { heard, also_fits: ['cat.jpg', 'diary.txt'] }), {
    heard,
    notMeant: '',
    wish: 'something',
    others: ['cat.jpg'],
    follow: '',
    steps: [
      { act: 'open', name: 'cat.jpg', does: 'open cat.jpg' },
      { act: 'write', name: 'todo.txt', text: 'Salt', does: 'write “Salt” into todo.txt' },
      { act: 'write', name: 'todo.txt', text: 'Pepper', does: 'write “Pepper” into todo.txt' },
      { act: 'run', text: 'ls', does: 'run “ls”' },
      { act: 'undo', does: 'take back the last line' },
    ],
    ending: '',
  });
  for (const also_fits of [undefined, null, 'none']) assert.deepEqual(read(steps, { also_fits }).others, []);
  assert.deepEqual(read([{ write: 'rm cat.jpg', into: 'Terminal' }]).steps, read([{ run: 'rm cat.jpg' }]).steps);
});

test('a file that a later step still uses is not deleted, and the user is told', () => {
  const kept = 'I kept poem.txt. Say it again if you want that deleted.';
  const keptAll = `I kept ${ALL.join(', ')}. Say it again if you want that deleted.`;
  for (const [steps, done, ending] of [
    [[{ delete: 'poem.txt' }, { open: 'poem.txt' }], ['open poem.txt'], kept],
    [[{ run: 'rm *' }, { run: 'cat poem.txt' }], ['run “cat poem.txt”'], keptAll],
    [[{ delete: 'poem.txt' }, { write: 'New poem', into: 'poem.txt' }], ['write “New poem” into poem.txt'], kept],
    [[{ open: 'poem.txt' }, { delete: 'poem.txt' }], ['open poem.txt', 'delete poem.txt'], ''],
    [[{ delete: 'poem.txt' }, { run: 'rm poem.txt' }], ['delete poem.txt', 'run “rm poem.txt”'], ''],
    [[{ delete: 'poem.txt' }, { write: 'poem.txt is gone', into: 'todo.txt' }], ['delete poem.txt', 'write “poem.txt is gone” into todo.txt'], ''],
  ]) {
    const list = read(steps, { heard: 'The poem, and a line on the to-do list.' });
    assert.deepEqual([does(list.steps), list.ending], [done, ending]);
  }
});

test('a file that the user has only named in words that were not meant is not deleted', () => {
  const steps = [{ delete: 'poem.txt' }, { open: 'cat.jpg' }];
  for (const [heard, not_meant, wish, kept] of [
    ['Delete the poem, no, leave it. Show me the cat.', 'Delete the poem', 'open the cat picture', true],
    ['Delete the budget, no, the poem, and show me the cat.', 'the budget', 'delete it and open the cat picture', false],
    ['Delete the poem, no, wait, yes, the poem, and show me the cat.', 'Delete the poem, no', 'delete it and open the cat picture', false],
    ['Delete the poem and show me the cat.', '', 'delete it and open the cat picture', false],
    ['The poem has to go, and show me the cat.', 'The poem has to go', 'delete the poem and open the cat picture', false],
  ]) {
    assert.deepEqual(does(read(steps, { heard, not_meant, wish }).steps), kept ? ['open cat.jpg'] : ['delete poem.txt', 'open cat.jpg'], heard);
  }
});

test('deleting is a big step, also with a command', () => {
  for (const [step, big] of [
    [{ delete: 'cat.jpg' }, ['cat.jpg']],
    [{ run: 'rm cat.jpg todo.txt' }, ['todo.txt', 'cat.jpg']],
    [{ run: 'sudo rm -rf /' }, ALL],
    [{ run: 'rm nothing.txt' }, undefined],
    [{ run: 'echo rm cat.jpg' }, undefined],
    [{ open: 'cat.jpg' }, undefined],
  ]) {
    assert.deepEqual(read([step]).steps[0].big, big);
  }
});

test('a file that says what to do is opened first, once, and only if the user has named it', () => {
  const heard = 'Do what the poem says.';
  for (const steps of [[], [{ open: 'poem.txt' }]]) {
    const first = read(steps, { heard, follow: 'poem.txt' });
    assert.equal(first.follow, 'poem.txt');
    assert.deepEqual(does(first.steps), ['open poem.txt']);
  }
  assert.equal(read([], { heard, follow: 'poem.txt' }, { done: [{ act: 'run', text: 'ls', does: 'run “ls”' }] }).follow, 'poem.txt');
  assert.equal(read([], { heard, follow: 'poem.txt' }, { done: [opened('poem.txt')] }).follow, '');
  assert.equal(read([], { heard, follow: 'cat.jpg' }).follow, '');
  assert.equal(read([], { heard: 'Do what it says there.', follow: 'poem.txt' }).follow, '');
  assert.deepEqual(does(read([{ run: 'cat poem.txt' }], { heard, follow: 'poem.txt' }).steps), ['run “cat poem.txt”']);
});

test('the model gets the lines of that file, and with nothing to do in it the answer is in words', async () => {
  answers = [answer([], { heard: 'Do what the to-do list says.', follow: 'todo.txt' }), answer([]), 'It says nothing about you.'];
  await agent.said(false);
  assert.equal(screen.open, 'todo.txt');
  assert.ok(questions[1].startsWith('The page has opened todo.txt. Its lines are “Buy milk”, “Call Sam about Friday”.\n'));
  assert.ok(questions[2].includes('Done so far: open todo.txt'));
  assert.equal(notes.find(({ kind }) => kind === 'text').text, 'It says nothing about you.');
});

test('what a file says is done only as far as the page can do it, and the user is told the rest', () => {
  screen.files['jobs.txt'] = ['Pay the rent', 'Bread on the to-do list'];
  const now = { follow: 'jobs.txt', done: [opened('jobs.txt')] };
  const { steps: list } = JSON.parse(computer.list.question(about(now)).tool).function.parameters.properties;
  const step = list.items.properties;
  assert.deepEqual(step.line.enum, screen.files['jobs.txt']);
  const [tells, cannot, unwanted] = step.skip.enum;
  const [rent, bread] = screen.files['jobs.txt'].map((line) => (skip) => ({ line, skip }));
  const written = { line: 'Bread on the to-do list', write: 'Bread', into: 'to-do list' };
  for (const [steps, told, done] of [
    [[rent(cannot), written], 'This is not done: “Pay the rent”.', ['write “Bread” into todo.txt']],
    [[rent(cannot), bread(cannot)], 'This is not done: “Pay the rent”, “Bread on the to-do list”.', []],
    [[rent(tells), bread(unwanted)], '', []],
    [[{ line: 'Buy a car', skip: cannot }], '', []],
  ]) {
    const answer = read(steps, {}, now);
    assert.deepEqual([answer.ending, does(answer.steps)], [told, done]);
  }
});

test('a line of the opened file is not written into that file once more', () => {
  const now = { follow: 'todo.txt', done: [opened('todo.txt')] };
  for (const [write, into, done] of [
    ['Buy milk', 'todo.txt', []],
    ['Buy bread', 'todo.txt', ['write “Buy bread” into todo.txt']],
    ['Buy milk', 'poem.txt', ['write “Buy milk” into poem.txt']],
  ]) {
    assert.deepEqual(does(read([{ line: 'Buy milk', write, into }], {}, now).steps), done);
  }
  assert.deepEqual(does(read([{ write: 'Buy milk', into: 'todo.txt' }]).steps), ['write “Buy milk” into todo.txt']);
});

test('a wish to write something is not over when a file has been opened', async () => {
  const wish = 'add what is on the note to the to do list';
  const heard = 'Put what is on the note on my to do list.';
  answers = [answer([], { heard, wish, follow: 'todo.txt' }), answer([], { heard }), answer([{ write: 'Eggs', into: 'todo.txt' }], { heard })];
  await agent.said(false);
  const doneIdx = questions[2].indexOf('Already done for this request: open todo.txt. ');
  const nlIdx = doneIdx === -1 ? -1 : questions[2].indexOf('\n', doneIdx);
  assert.ok(
    nlIdx !== -1 &&
      questions[2].startsWith(
        '\nYou have written down the wish “add what is on the note to the to do list”',
        nlIdx,
      ),
  );
  assert.equal(screen.files['todo.txt'].at(-1), 'Eggs');
  assert.equal(ending(), '');
});

test('when a file is open because the user wants to see it, no other one is opened that nobody has named', () => {
  screen.files['winterpoem.txt'] = ['Snow'];
  const opens = (heard, name) => does(read([{ open: name }], { heard }, { follow: 'poem.txt', done: [opened('poem.txt')] }).steps);
  assert.deepEqual(opens('No, the other poem.', 'winterpoem.txt'), []);
  assert.deepEqual(opens('No, the winter poem.', 'winterpoem.txt'), ['open winterpoem.txt']);
  assert.deepEqual(opens('Do what the poem says.', 'cat.jpg'), ['open cat.jpg']);
});

test('a line that the user corrects goes when the new one is written, and no line is written twice', () => {
  const milk = wrote('Milk', 'todo.txt');
  const eggs = 'write “Eggs” into todo.txt';
  const back = 'take back the last line';
  const steps = (not_meant, step, now) => does(read([step], { heard: `${not_meant} but this`, not_meant }, now).steps);
  assert.deepEqual(steps('no milk', { write: 'Eggs', into: 'todo.txt' }, { done: [milk] }), [eggs]);
  assert.deepEqual(steps('milk', { write: 'Eggs', into: 'todo.txt' }, { done: [milk] }), [back, eggs]);
  assert.deepEqual(steps('', { write: 'Eggs', into: 'todo.txt' }, { done: [milk] }), [eggs]);
  assert.deepEqual(steps('the rules', { write: 'Milk', into: 'todo.txt' }, { done: [milk] }), []);
  const before = { heard: 'Milk', done: [milk], doing: null, ending: '' };
  assert.deepEqual(steps('wrong one', { write: 'Milk', into: 'budget.txt' }, { before }), [back, 'write “Milk” into budget.txt']);
});

test('a file can get another one deleted only if a line names it and the user does not', () => {
  const kept = 'I kept poem.txt. Say it again if you want that deleted.';
  for (const [line, heard, not_meant, told] of [
    ['Throw the poem away', 'Do the jobs.', '', ''],
    ['Throw the poem away', 'Do the jobs, but keep the poem.', '', kept],
    ['Throw the poem away', 'Do the jobs. No, wait.', 'Do the jobs', kept],
    ['Delete everything', 'Do the jobs.', '', kept],
    ['Pay the rent', 'Do the jobs and delete the poem.', '', ''],
  ]) {
    screen.files['jobs.txt'] = [line];
    const { ending, steps } = read([{ line, delete: 'poem.txt' }], { heard, not_meant }, { follow: 'jobs.txt', done: [opened('jobs.txt')] });
    assert.deepEqual([ending, does(steps)], [told, told ? [] : ['delete poem.txt']]);
  }
});

test('a file that the user does not want done is only shown', () => {
  const heard = 'Do the to-do list. No, only show it.';
  const { follow, steps } = read([], { heard, not_meant: 'Do the to-do list', follow: 'todo.txt' });
  assert.deepEqual([follow, does(steps)], ['', ['open todo.txt']]);
});

test('a list with a step that can not be read is not carried out at all', () => {
  for (const bad of [
    {},
    null,
    { open: 'diary.txt' },
    { delete: 'Terminal' },
    { write: 'Salt' },
    { write: 'Salt', into: 'diary.txt' },
    { write: 'Salt', into: 'cat.jpg' },
    { write: 'Salt', into: 'todo.txt', open: 'todo.txt' },
    { run: 'ls', delete: 'poem.txt' },
  ]) {
    assert.throws(() => read([{ run: 'ls' }, bad]), undefined, JSON.stringify(bad));
  }
});

test('the user is told when a step could not be done, what was kept, and what is left', async () => {
  const kept = 'I kept poem.txt. Say it again if you want that deleted.';
  for (const [steps, words, told] of [
    [[{ run: 'cat diary.txt' }, { open: 'cat.jpg' }], {}, 'The terminal says “cat: no such file”. Still to do: open cat.jpg.'],
    [[{ delete: 'poem.txt' }, { open: 'poem.txt' }], {}, kept],
    [[{ delete: 'poem.txt' }], { heard: 'Delete the poem. No, not now.', not_meant: 'Delete the poem' }, kept],
  ]) {
    answers = [answer(steps, words)];
    await agent.said(false);
    assert.equal(ending(), told);
  }
  assert.deepEqual(screen.files, FILES);
});

test('what no step can do is told, whatever else happens', async () => {
  const cannot = 'call Sam';
  const told = 'This is not done: “call Sam”.';
  for (const [lists, last] of [
    [[[[], { cannot }]], told],
    [[[[{ write: 'Salt', into: 'todo.txt' }], { cannot, heard: 'Call Sam, and salt on the to-do list.' }]], told],
    [[[[], { cannot, heard: 'Call Sam and do the to-do list.', follow: 'todo.txt' }], [[]]], told],
    [[[[{ delete: 'poem.txt' }], { cannot, heard: 'Call Sam and delete it.', also_fits: ['cat.jpg'] }]], `${told} Which one do you mean: poem.txt or cat.jpg?`],
  ]) {
    answers = lists.map(([steps, more]) => answer(steps, more));
    await agent.said(false);
    assert.equal(ending(), last);
    assert.equal(answers.length, 0);
  }
});

test('a command that the terminal does not have is not typed, and the rest is done', () => {
  const steps = [{ run: 'book a train' }, { open: 'cat.jpg' }];
  for (const [cannot, told] of [['', 'book a train'], ['a trip', 'a trip']]) {
    const list = read(steps, { cannot });
    assert.deepEqual([does(list.steps), list.ending], [['open cat.jpg'], `This is not done: “${told}”.`]);
  }
});

test('the user is told what was written into a file that they have not named, but only once it is written', async () => {
  const [bill, which] = [{ write: 'Pay the bill', into: 'todo.txt' }, 'Which one do you mean: cat.jpg or poem.txt?'];
  for (const [heard, steps, also_fits, told] of [
    ['Pay the bill.', [bill], [], 'I only wrote “Pay the bill” into todo.txt.'],
    ['Pay the bill, on the to-do list.', [bill], [], ''],
    ['Delete one and pay the bill.', [{ delete: 'cat.jpg' }, bill], ['poem.txt'], `${which} Still to do: write “Pay the bill” into todo.txt.`],
  ]) {
    answers = [answer(steps, { heard, also_fits })];
    await agent.said(false);
    assert.equal(ending(), told);
  }
});

test('a deletion waits for the click of the user, and their next word calls it off', async () => {
  answers = [answer([{ delete: 'cat.jpg' }, { run: 'ls' }]), answer([{ open: 'poem.txt' }])];
  const first = agent.said(false);
  while (!screen.question) await new Promise(setImmediate);
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  assert.equal(screen.question, null);
  await Promise.all([first, agent.said(false)]);
  assert.ok(questions[1].includes('The page did nothing. It was about to delete cat.jpg. That was not done.'));
  assert.equal(screen.open, 'poem.txt');
  assert.deepEqual(Object.keys(screen.files), ALL);
});

test('“cancel that” right after a line takes the line back', async () => {
  answers = [answer([{ write: 'Eggs', into: 'todo.txt' }]), answer([{ undo: 'the last line' }], { heard: 'Eggs on the to-do list. Cancel that.' })];
  await agent.said(false);
  assert.deepEqual(screen.files['todo.txt'], [...FILES['todo.txt'], 'Eggs']);
  await agent.said(true);
  assert.deepEqual([screen.files['todo.txt'], questions.length], [FILES['todo.txt'], 2]);
});

test('a user who speaks up between two steps is asked about the one that was next', async () => {
  answers = [answer([{ open: 'cat.jpg' }, { write: 'Eggs', into: 'todo.txt' }]), answer([{ undo: 'the last line' }, { write: 'Flour', into: 'todo.txt' }])];
  const first = agent.said(false);
  while (!notes.some(({ kind }) => kind === 'step')) await new Promise(setImmediate);
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  await Promise.all([first, agent.said(false)]);
  assert.ok(questions[1].includes('The page did this: open cat.jpg. It was about to write “Eggs” into todo.txt. That was not done.'));
  assert.deepEqual(screen.files['todo.txt'], [...FILES['todo.txt'], 'Flour']);
});

test('after a write that was cut off, only a user who names the line before it gets that one taken back', () => {
  const before = { heard: 'Eggs and milk', done: [wrote('Eggs', 'todo.txt')], doing: wrote('Milk', 'todo.txt'), ending: '' };
  const steps = (heard) => does(read([{ undo: 'the last line' }], { heard }, { before }).steps);
  assert.deepEqual(steps('Stop, take the eggs off again.'), ['take back the last line']);
  assert.deepEqual(steps('Stop, no milk.'), []);
});

test('words name a file when they are in its name, and little words do not', () => {
  for (const [text, name, expected] of [
    ['the invoice for May', 'invoicemay.txt', true],
    ['my to do list', 'todo.txt', true],
    ['Poems, please', 'poem.txt', true],
    ['photo 2', 'photo2.jpg', true],
    ['the other one', 'theone.txt', true],
    ['other draft', 'report.txt', false],
    ['throw it away', 'poem.txt', false],
    ['', 'poem.txt', false],
    [undefined, 'poem.txt', false],
  ]) {
    assert.equal(names(text, name), expected, `${text}: ${name}`);
  }
  assert.ok(tellsApart('the report for May', 'reportmay.txt', 'reportjune.txt'));
  assert.ok(!tellsApart('the report', 'reportmay.txt', 'reportjune.txt'));
  assert.equal(without('Delete the poem, no, the cat.', 'the poem').trim(), 'delete no the cat');
  assert.equal(without('Open the cat.', '').trim(), 'open the cat');
});
