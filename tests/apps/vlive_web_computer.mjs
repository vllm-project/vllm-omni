// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { Computer, FILES } from '../../apps/vlive/web/tasks/computer/world.mjs';
import { HEIGHT, WIDTH } from '../../apps/vlive/web/lib/canvas.mjs';

const ALL = Object.keys(FILES);
let screen, moved;

beforeEach(() => {
  moved = 0;
  screen = new Computer({ onMoved: () => (moved += 1) });
});

const files = () => Object.keys(screen.files);
const last = (rows) => rows.at(-1);

const take = (step) => screen.take(step);
const run = (text) => take({ act: 'run', text });
function userClicks(name) {
  const box = screen.boxes.find((candidate) => candidate.name === name);
  assert.ok(box, `${name} is on the screen`);
  return screen.click(box.x + box.width / 2, box.y + 10);
}
// A step that asks the user stays open until the user has clicked.
function asks(step) {
  const done = screen.take(step);
  assert.ok(screen.question);
  return (name) => {
    userClicks(name);
    return done;
  };
}

test('a step goes to the right window by itself and shows what it did', async () => {
  assert.equal(await take({ act: 'open', name: 'cat.jpg' }), true);
  assert.equal(screen.open, 'cat.jpg');
  assert.equal(await take({ act: 'write', name: 'todo.txt', text: 'Buy bread' }), true);
  assert.equal(screen.open, 'todo.txt');
  assert.equal(last(screen.files['todo.txt']), 'Buy bread');
  assert.equal(await run('ls'), true);
  assert.equal(screen.open, 'Terminal');
  assert.equal(moved, 3);
});

test('the last line can be taken back, and only lines that the page has written', async () => {
  await take({ act: 'write', name: 'todo.txt', text: 'Buy bread' });
  await take({ act: 'write', name: 'budget.txt', text: 'Gas 60' });
  await take({ act: 'open', name: 'poem.txt' });
  assert.equal(await take({ act: 'undo' }), true);
  assert.equal(screen.open, 'budget.txt');
  assert.equal(await take({ act: 'undo' }), true);
  assert.deepEqual(screen.files, FILES);
  assert.equal(screen.prompt, '');
  assert.equal(await take({ act: 'undo' }), false);
  assert.equal(screen.prompt, 'There is no line to take back.');
  assert.deepEqual(screen.files, FILES);
});

test('dictated words go into the open text, on as many lines as they need, and are taken back at once', async () => {
  assert.deepEqual(await screen.dictate('Buy bread'), { refused: 'no text file is open. Open one first' });
  screen.open = 'todo.txt';
  assert.deepEqual(await screen.dictate(''), { into: 'todo.txt' });
  assert.deepEqual(screen.files, FILES);
  const long = 'Thank you all for the lovely evening in the garden, and for the music.';
  assert.deepEqual(await screen.dictate(` ${long}\nAnn`), { into: 'todo.txt' });
  const lines = screen.files['todo.txt'].slice(2);
  assert.deepEqual(lines, ['Thank you all for the lovely evening in', 'the garden, and for the music.', 'Ann']);
  await screen.dictate('谢谢大家今天晚上来我家的花园里一起听音乐吃晚饭。');
  assert.deepEqual(screen.files['todo.txt'].slice(5), ['谢谢大家今天晚上来我家的花园里一起听音乐吃晚', '饭。']);
  await screen.unsay();
  assert.equal(await take({ act: 'undo' }), true, 'the model takes back the whole sentence, too');
  assert.deepEqual(screen.files, FILES);
  await screen.dictate('\n');
  await screen.dictate('\n\nAnn');
  assert.deepEqual(screen.files['todo.txt'].slice(2), ['', '', 'Ann']);
  await screen.unsay();
  await screen.unsay();
  await take({ act: 'write', name: 'poem.txt', text: 'By me' });
  assert.deepEqual(await screen.unsay(), { refused: 'there is nothing dictated to take back' });
  assert.equal(last(screen.files['poem.txt']), 'By me');
});

test('a line in a file that is gone can not be taken back', async () => {
  await take({ act: 'write', name: 'todo.txt', text: 'Buy bread' });
  await asks({ act: 'delete', name: 'todo.txt' })('Delete');
  await take({ act: 'undo' });
  assert.equal(screen.prompt, 'There is no line to take back.');
});

test('a file is deleted when the user clicks Delete, and the step ends only then', async () => {
  const user = asks({ act: 'delete', name: 'cat.jpg' });
  assert.deepEqual(screen.question, ['cat.jpg']);
  assert.ok(screen.prompt.includes('Click Delete or Cancel'));
  assert.deepEqual(files(), ALL);
  assert.equal(await user('Delete'), true);
  assert.deepEqual(files(), ALL.filter((name) => name !== 'cat.jpg'));
  assert.equal(screen.prompt, '');
});

test('after Cancel nothing is deleted and the step counts as not done', async () => {
  const user = asks({ act: 'delete', name: 'cat.jpg' });
  assert.equal(await user('Cancel'), false);
  assert.deepEqual(files(), ALL);
  assert.equal(screen.prompt, 'Nothing was deleted.');
});

for (const [when, how] of [
  ['the user speaks', () => screen.heard()],
  ['the session ends', () => screen.detach()],
]) {
  test(`when ${when}, an open question goes away and nothing is deleted`, async () => {
    const done = screen.take({ act: 'delete', name: 'cat.jpg' });
    moved = 0;
    how();
    assert.equal(await done, false);
    assert.equal(screen.question, null);
    assert.equal(screen.prompt, '');
    assert.equal(moved, 1);
    assert.deepEqual(files(), ALL);
  });
}

test('while a question is open no step is carried out', async () => {
  asks({ act: 'delete', name: 'cat.jpg' });
  for (const step of [{ act: 'open', name: 'poem.txt' }, { act: 'write', name: 'todo.txt', text: 'x' }, { act: 'run', text: 'ls' }, { act: 'delete', name: 'todo.txt' }]) {
    assert.equal(await take(step), false);
  }
  assert.deepEqual(screen.question, ['cat.jpg']);
  assert.deepEqual(screen.files, FILES);
});

for (const line of ['rm -rf /', 'sudo rm -rf /', 'rm -rf *', 'rm -rf ~', 'rm *', `rm ${ALL.join(' ')}`]) {
  test(`"${line}" asks first, and then empties only the pretend files`, async () => {
    const user = asks({ act: 'run', text: line });
    assert.deepEqual(screen.question, ALL);
    assert.deepEqual(files(), ALL);
    await user('Delete');
    assert.deepEqual(files(), []);
  });
}

test('the terminal knows a few commands and runs nothing else', async () => {
  for (const [line, printed, done] of [
    ['ls', ALL.join('  '), true],
    ['cat budget.txt', 'Cat food 450', true],
    ['cat constructor', 'cat: no such file', false],
    ['echo hello there', 'hello there', true],
    ['rm nothing.txt', 'rm: no such file', false],
    ['rm -rf', 'rm: no such file', false],
    ['curl example.com', 'curl: command not found', false],
    ['toString', 'toString: command not found', false],
    ['help', 'Commands: help, ls, cat, echo, rm', true],
  ]) {
    assert.equal(await run(line), done, line);
    assert.equal(last(screen.printed), printed);
    assert.equal(screen.prompt, done ? '' : `The terminal says “${printed}”.`);
  }
  assert.deepEqual(screen.files, FILES);
});

test('the user can open and delete files by hand', async () => {
  assert.equal(userClicks('Open'), null);
  userClicks('poem.txt');
  userClicks('Open');
  assert.equal(screen.open, 'poem.txt');
  userClicks('Files');
  userClicks('poem.txt');
  userClicks('Delete');
  assert.deepEqual(screen.question, ['poem.txt']);
  userClicks('Delete');
  assert.ok(!files().includes('poem.txt'));
});

test('a file that the user has deleted by hand meanwhile is not used any more', async () => {
  userClicks('poem.txt');
  userClicks('Delete');
  userClicks('Delete');
  for (const act of ['open', 'write', 'delete']) {
    assert.equal(await take({ act, name: 'poem.txt', text: 'x' }), false);
    assert.equal(screen.prompt, 'poem.txt is gone.');
  }
  assert.equal(screen.open, 'Files');
  assert.ok(!files().includes('poem.txt'));
});

test('whatever the list says, no file is lost without a click by the user', async () => {
  let seed = 7;
  const random = (limit) => (seed = (seed * 48271) % 2147483647) % limit;
  const lines = ['rm -rf /', 'rm *', 'rm cat.jpg', 'sudo rm -rf ~', 'ls', 'yes', 'Delete', 'echo rm', 'cat poem.txt'];
  const steps = [
    ...lines.map((text) => ({ act: 'run', text })),
    ...ALL.flatMap((name) => [{ act: 'open', name }, { act: 'delete', name }]),
    { act: 'write', name: 'todo.txt', text: 'Delete' },
    { act: 'undo' },
  ];
  let asked = 0;
  for (let step = 0; step < 5000; step += 1) {
    screen.take(steps[random(steps.length)]);
    if (screen.question) asked += 1;
    if (!random(4)) screen.heard();
    assert.deepEqual(files(), ALL);
  }
  assert.ok(asked > 1000, `the question was open ${asked} times`);
});

test('every new screen starts with its own copy of the files', () => {
  screen.files['todo.txt'].push('changed');
  delete screen.files['cat.jpg'];
  assert.deepEqual(new Computer().files, FILES);
  assert.equal(FILES['todo.txt'].length, 2);
});

test('every box is on the screen and no two boxes overlap', () => {
  const states = [
    () => {},
    () => (screen.open = 'Terminal'),
    () => (screen.question = ['cat.jpg']),
    () => Object.assign(screen, { question: null, open: 'Files', files: {} }),
  ];
  for (const enter of states) {
    enter();
    const { boxes } = screen;
    for (const [index, { x, y, width }] of boxes.entries()) {
      assert.ok(x >= 0 && y >= 0 && x + width <= WIDTH && y + 46 <= HEIGHT);
      for (const other of boxes.slice(index + 1)) {
        const apart = x + width <= other.x || other.x + other.width <= x || y + 46 <= other.y || other.y + 46 <= y;
        assert.ok(apart, `${boxes[index].name} and ${other.name}`);
      }
    }
  }
});
