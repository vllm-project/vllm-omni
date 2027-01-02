// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex & multilingual unit suite for Territory 3 (`toy-tasks`: `tasks/computer`, `tasks/form`, `tasks/squares`).
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { commandWords, Computer, deletedBy } from '../../../apps/vlive/web/tasks/computer/world.mjs';
import { hasMore, isRather, namesFrom, onTheList } from '../../../apps/vlive/web/tasks/form/spelling.mjs';
import { Form, SETTLE_MS } from '../../../apps/vlive/web/tasks/form/state.mjs';
import { Stopping } from '../../../apps/vlive/web/tasks/form/stop_decider.mjs';
import { timeAfter } from '../../../apps/vlive/web/tasks/squares/decider.mjs';
import { meaning, secondQuestion, secondWish, sortedWish } from '../../../apps/vlive/web/tasks/squares/which_square.mjs';
import { clicks, correctedWish, otherWishes } from '../../../apps/vlive/web/tasks/squares/words.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const HERE = path.dirname(THIS_FILE);
const ROOT = path.resolve(HERE, '../../..');

const TERRITORY_DIRS = [
  'apps/vlive/web/tasks/computer',
  'apps/vlive/web/tasks/form',
  'apps/vlive/web/tasks/squares',
];

test('tasks/computer, tasks/form, tasks/squares, and toy_tasks.test.mjs have 0 regex sites and <= 450 lines', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.selfSites, 0);
  assert.equal(report.totals.zeroRegexSuiteSites, 0);
  assert.equal(report.ok, true);

  for (const relDir of TERRITORY_DIRS) {
    const absDir = path.join(ROOT, relDir);
    const entries = readdirSync(absDir).filter((name) => name.endsWith('.mjs')).sort();
    assert.equal(entries.length > 0, true);
    for (const name of entries) {
      const rel = `${relDir}/${name}`;
      const src = readFileSync(path.join(ROOT, rel), 'utf8');
      const scanned = scanJsSource(src, rel);
      assert.deepEqual(scanned.sites, [], `expected 0 regex sites in ${rel}`);
      assert.equal(report.byFile.get(rel), 0, `expected 0 audited regex sites in ${rel}`);
      const lineCount = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
      assert.equal(lineCount <= 450, true, `expected ${rel} <= 450 lines, got ${lineCount}`);
    }
  }

  const selfSrc = readFileSync(THIS_FILE, 'utf8');
  assert.deepEqual(scanJsSource(selfSrc, 'tests/apps/zero_regex/toy_tasks.test.mjs').sites, []);
});

test('Computer dictation line wrapping and terminal command tokenization operate with zero regexes across scripts', async () => {
  assert.deepEqual(commandWords('  sudo   rm  -rf   /  '), ['rm', '-rf', '/']);
  assert.deepEqual(commandWords('sudo'), ['sudo']);
  assert.deepEqual(commandWords('   '), ['']);
  assert.deepEqual(deletedBy('sudo\trm\t-rf\t*', ['todo.txt', 'cat.jpg']), ['todo.txt', 'cat.jpg']);
  assert.deepEqual(deletedBy('rm poem.txt', ['todo.txt', 'poem.txt']), ['poem.txt']);

  const comp = new Computer();
  comp.open = 'todo.txt';
  const baseLen = comp.files['todo.txt'].length;

  // Leading newline stripped, long space-separated sentence wrapped <= 42 graphemes
  await comp.dictate('\nThank you all for the lovely evening in the garden, and for the music.');
  assert.deepEqual(comp.files['todo.txt'].slice(baseLen), [
    'Thank you all for the lovely evening in',
    'the garden, and for the music.',
  ]);
  await comp.unsay();

  // Wide scripts (Chinese Han, Japanese Hiragana/Katakana, Korean Hangul) wrap at 22 graphemes without splitting clusters
  await comp.dictate('谢谢大家今天晚上来我家的花园里一起听音乐吃晚饭。');
  assert.deepEqual(comp.files['todo.txt'].slice(baseLen), ['谢谢大家今天晚上来我家的花园里一起听音乐吃晚', '饭。']);
  await comp.unsay();

  await comp.dictate('きょうはとてもいい天気ですね、みんなで公園へ散歩に行きましょう。');
  const jaLines = comp.files['todo.txt'].slice(baseLen);
  assert.equal(jaLines.length, 2);
  assert.equal(jaLines[0].length, 22);
  await comp.unsay();

  // Single unbroken token > 42 graphemes wraps cleanly at 42 graphemes
  const unbroken = 'a'.repeat(50);
  await comp.dictate(unbroken);
  assert.deepEqual(comp.files['todo.txt'].slice(baseLen), ['a'.repeat(42), 'a'.repeat(8)]);
});

test('Form spelling, list normalization, script reconciliation, and whitespace collapsing work without regexes', () => {
  assert.deepEqual(namesFrom(' Nadia, São Paulo,,Nadia，赵雷、天津 '), ['Nadia', 'São Paulo', '赵雷', '天津']);
  assert.deepEqual(namesFrom(' , ， 、 '), []);

  const list = ['SGLang', 'São Paulo', 'Zoë', 'कमला', '赵雷'];
  assert.equal(onTheList(list, 's g lang'), 'SGLang');
  assert.equal(onTheList(list, 'Sao Paulo'), 'São Paulo');
  assert.equal(onTheList(list, 'Zoe'), 'Zoë');
  assert.equal(onTheList(list, 'कमला'), 'कमला');
  assert.equal(onTheList(list, 'कमल'), undefined);
  assert.equal(onTheList(list, '赵雷'), '赵雷');

  assert.equal(hasMore('Douglas Kerr', 'Douglas', 'My order: Douglas Care, size small.'), true);
  assert.equal(hasMore('Douglas Kerr', 'Douglas', 'My order: Douglas. Size small.'), false);
  assert.equal(hasMore('राहुल शर्मा', 'राहुल', 'राहुल वर्मा'), true);

  assert.equal(isRather('Jason Lee', 'Jason', ['Put Jason Lee there.']), true);
  assert.equal(isRather('down Albert', 'Albert', ['Put down Albert.']), false);
  assert.equal(isRather('Тверь Город', 'Тверь', ['Пиши Тверь Город.']), true);

  const form = new Form();
  assert.equal(form.fill('City', '  New \t\n York  '), 'City');
  assert.equal(form.values.City, 'New York');
  assert.equal(SETTLE_MS, 400);

  // Non-Latin first opinion in weighed() suppresses Latin-only spelling doubt; Latin triggers doubt
  const base = { Name: '-', City: '-', Size: '-', unclear: '-', send: 'no' };
  const cjkWeighed = form.weighed(
    { ...base, Name: '赵雷', City: '天津' },
    [{ first: { ...base, Name: '赵雷', City: '天津' }, second: { ...base, Name: 'Zhao Lei', City: '天津' }, held: {} }],
  );
  assert.equal(cjkWeighed.doubts, undefined);

  const latinWeighed = form.weighed(
    { ...base, Name: 'Monika' },
    [{ first: { ...base, Name: 'Monika' }, second: { ...base, Name: 'Monica' }, held: {} }],
  );
  assert.deepEqual(latinWeighed.doubts, ['Name']);
});

test('Form stop_decider distinguishes trailing ASCII and fullwidth question marks from declarative size strike-offs', async () => {
  async function runStopChange(heardText) {
    const form = new Form();
    form.values.Size = 'Small';
    const openEntry = { held: { Name: '', City: '', Size: 'Small' }, clicksAgain: true, sound: [] };
    const notes = [];
    const emptied = [];
    const stopping = new Stopping({
      task: {
        asksStop: {},
        asksChange: {},
        goesOnAfterChange: true,
      },
      screen: form,
      agent: { hold() {}, forgetKept() {}, understood() {}, changed() {} },
      recording: {
        sentence: ['chunk'],
        open: [openEntry],
        isSpeaking: false,
        emptied: (field) => emptied.push(field),
      },
      sentences: {
        signal: new AbortController().signal,
        alone: async () => ({ said: { Name: '-', City: '-', Size: '-' } }),
      },
      questions: {
        answer: async (q) => (q === stopping.task.asksStop ? { kind: 'stop' } : { heard: heardText }),
      },
      note: (kind, payload) => notes.push({ kind, ...payload }),
      idle: () => {},
    });
    stopping.said();
    await new Promise((resolve) => setTimeout(resolve, 20));
    return { size: form.values.Size, emptied };
  }

  const questionAscii = await runStopChange('Wait, is the small one big enough?  ');
  assert.equal(questionAscii.size, 'Small');
  assert.deepEqual(questionAscii.emptied, []);

  const questionFullwidth = await runStopChange('Wait, small size？ ');
  assert.equal(questionFullwidth.size, 'Small');
  assert.deepEqual(questionFullwidth.emptied, []);

  const declarative = await runStopChange("Strike the small, I'll ask my sister.");
  assert.equal(declarative.size, '');
  assert.deepEqual(declarative.emptied, ['Size']);
});

test('Squares timeAfter, sortedWish, secondWish, correctedWish, and otherWishes preserve full zero-regex parity', () => {
  assert.equal(timeAfter(undefined), 500);
  assert.equal(timeAfter(''), 0);
  assert.equal(timeAfter('The blue one,'), 2000);
  assert.equal(timeAfter('And then –'), 2000);
  assert.equal(timeAfter({ unfinished: true }), 2000);
  assert.equal(timeAfter('点红色的，'), 2000);
  assert.equal(timeAfter('No, um..'), 2000);
  assert.equal(timeAfter('Turn it on.'), 0);
  assert.equal(timeAfter('Click the one I am pointing to.'), 0);
  assert.equal(timeAfter('点击蓝色方块。'), 0);

  // Structured colourNamed guard across languages vs non-colour pointing
  for (const utterance of ['Click the red one.', 'Klick das Gelbe an.', 'Auf Grün, bitte.', 'Clique sur le bleu.', 'Dale al rojo.', '点红色的。']) {
    assert.equal(sortedWish({ heard: utterance, wish: 'clicks_on_pointed_square', colourNamed: true }, { mouse: 'blue', wordRule: true }), null);
  }
  assert.equal(
    sortedWish({ heard: 'Click this rotten thing.', wish: 'clicks_on_pointed_square', colourNamed: false }, { mouse: 'blue', wordRule: true }),
    'clicks_on_pointed_square',
  );
  assert.deepEqual(meaning('same_on_new_square', { last: { times: 3, colour: 'red' }, mouse: 'blue' }), {
    square: 'blue',
    pointed: true,
    repeats: 'again',
  });

  // Structured wish reconciliation & nickname follow-up (zero natural-language wordlists)
  assert.equal(correctedWish({ text: 'Not that one but this one, twice.', correctedWish: 'clicks_on_pointed_square' }, 'something_else', true), 'clicks_on_pointed_square');
  assert.equal(correctedWish({ text: 'The one under this one, five.', correctedWish: 'named_square' }, 'clicks_on_pointed_square', true), 'named_square');
  assert.equal(correctedWish('The one under my mouse, five.', 'clicks_on_pointed_square', true), 'clicks_on_pointed_square');
  assert.equal(correctedWish({ text: 'Same thing there one more time.', repeatsOnly: true }, 'same_on_new_square', true), 'same_square_again');
  assert.equal(correctedWish({ text: 'Same again here.', correctedWish: 'same_on_new_square' }, 'same_square_again', true), 'same_on_new_square');
  assert.equal(correctedWish({ text: 'Cut it out, would you.', denied: true }, 'not_sure', true), 'something_else');
  assert.equal(correctedWish({ text: 'Give that one a miss.', refused: true }, 'clicks_on_pointed_square', true), 'something_else');

  const clues = { last: { times: 2, colour: 'red' }, mouse: 'blue', wordRule: true, kind: 'number' };
  assert.deepEqual(otherWishes('Click this hedgehog again.', 'something_else', clues), {
    this: 'clicks_on_pointed_square',
    again: 'same_square_again',
  });
  assert.deepEqual(otherWishes('Click that hedgehog coloured one twice.', 'named_square', clues), {});
  assert.notEqual(secondQuestion('m', 'Click this hedgehog twice.', 'something_else', clues), null);
  assert.equal(secondWish(' This.\n', 'Click this hedgehog twice.', 'something_else', clues), 'clicks_on_pointed_square');
  assert.equal(secondWish('This is a remark.', 'Click this hedgehog twice.', 'something_else', clues), 'something_else');
  assert.equal(clicks(1), '1 click');
  assert.equal(clicks(3, 'more '), '3 more clicks');
});
