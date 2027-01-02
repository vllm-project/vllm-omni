// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { computer } from '../../apps/vlive/web/tasks/computer/task.mjs';
import { normalizeTokens } from '../../apps/vlive/web/lib/text.mjs';
import { classifyDictationCommand, dictatedIn, piecesOf, resolveStartLanguage, withDictation } from '../../apps/vlive/web/runtime/dictation.mjs';
import * as jobLoop from '../../apps/vlive/web/tasks/job/loop.mjs';
import { Computer } from '../../apps/vlive/web/tasks/computer/world.mjs';

const SHORT = 40;
const LONG = 200;
// What the model writes down of each sentence, and what it answers to the loop.
let written, answers, asked, notes, sent, ended, screen, agent, sound;

beforeEach(() => {
  [written, answers, asked, notes, sent, ended, sound] = [[], [], [], [], [], [], null];
  screen = new Computer();
  screen.open = 'todo.txt';
  agent = made(computer.dictation.loop.Agent, screen, computer);
});

const isWriting = ({ after = [] }) => typeof after[0]?.text === 'string' && after[0].text.startsWith('Transcribe the ');
const VALID_BEGINS_SUFFIXES = [
  'The original content of this audio is: "',
  'The original content of this audio is: “',
  '这段音频的原始内容是："',
  '这段音频的原始内容是：“',
];
const syncMockCommandOf = (segment) => {
  const s = String(segment ?? '').trim();
  const phrase = normalizeTokens(s).join(' ');
  if (['开始听写', '开始听写。', '音声入力を開始。', '받아쓰기 시작.'].includes(s) || ['start dictation', 'start the dictation', 'start the dictation please'].includes(phrase)) {
    return { command: 'start_dictation', uncertain: false };
  }
  if (['停止听写', '停止听写。', '停。', '音声入力を停止', '받아쓰기 중지'].includes(s) || ['stop', 'stop please', 'stop stop', 'stop dictation', 'end dictation', 'dictation', 'bitte diktat beenden', 'arretez la dictee', 'fin del dictado', 'para el dictado'].includes(phrase)) {
    return { command: 'stop_dictation', uncertain: false };
  }
  if (['换行', '改行', '새 줄'].includes(s) || ['new line', 'new line please', 'nouvelle ligne', 'nueva linea', 'neue zeile'].includes(phrase)) {
    return { command: 'newline', uncertain: false };
  }
  if (['另起一段', '新しい段落', '새 단락'].includes(s) || ['new paragraph', 'nuevo parrafo', 'nouveau paragraphe', 'neuer absatz'].includes(phrase)) {
    return { command: 'paragraph', uncertain: false };
  }
  if (['撤销', '取り消し', '방금 취소'].includes(s) || ['undo', 'undo that', 'scratch that', 'scratch that please', 'deshaz eso', 'annule ca', 'mach das ruckgangig'].includes(phrase)) {
    return { command: 'undo', uncertain: false };
  }
  return null;
};
const mockDictationCommandOf = async (segment) => syncMockCommandOf(segment);

const made = (Agent, view, task) =>
  new Agent({
    screen: view,
    task,
    commandOf: mockDictationCommandOf,
    recorded: () => sound,
    send: ({ type }) => sent.push(type),
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end: (reason) => ended.push(reason),
    ask: async (question, signal) => {
      asked.push(isWriting(question) ? [question.after[0].text, question.sound.length] : 'the loop');
      const text = await (isWriting(question) ? written : answers).shift();
      signal.throwIfAborted();
      if (text === undefined) throw new Error('no answer');
      if (!isWriting(question)) return text;
      assert.ok(VALID_BEGINS_SUFFIXES.some((suffix) => (question.begins ?? '').endsWith(suffix)));
      // The small model closes a Chinese sentence in this way.
      return text.endsWith('。') ? `${text.slice(0, -1)}"。` : `${text}"`;
    },
  });
const begins = () => agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
const ends = () => agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 0 });
function say(words, length = SHORT, continued = false) {
  written.push(words);
  sound = Array(length).fill(words);
  begins();
  ends();
  return agent.said(continued);
}
const later = () => new Promise((resolve) => setImmediate(resolve));
const steps = (...list) =>
  `<tool_call>\n${JSON.stringify({ name: 'steps', arguments: { heard: 'open the poem', not_meant: '', wish: 'open the poem', cannot: '', follow: '', steps: list, also_fits: [] } })}\n</tool_call>`;
const did = (kind) => notes.filter((one) => one.kind === kind).map(({ does }) => does);
const told = () => notes.findLast(({ kind }) => kind === 'waiting')?.ending;
const lines = () => screen.files['todo.txt'].slice(2);
const start = async () => {
  await say('Start dictation.');
  await later();
};

for (const [said, words, more = {}, structured = null] of [
  ['Please stop by at five.', 'Please stop by at five.'],
  ["Don't stop, the bus stops at the next stop.", "Don't stop, the bus stops at the next stop."],
  ['Okay, now the plan.', 'Okay, now the plan.'],
  ['Stop.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Stop, please.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Stop, stop!', '', { isOver: true }, { command: 'stop_dictation' }],
  ['停。', '', { isOver: true }, { command: 'stop_dictation' }],
  ['See you at five. Stop dictation.', 'See you at five.', { isOver: true }],
  ['Das war alles, bitte Diktat beenden.', 'Das war alles,', { isOver: true }, syncMockCommandOf],
  ['我们五点见。停止听写。', '我们五点见。', { isOver: true }, syncMockCommandOf],
  ['停止听写。', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Arrêtez la dictée.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Fin del dictado.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['End dictation.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Dictation.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['I like singing, and dictation.', 'I like singing, and dictation.'],
  ['Stop dictating to me what I should do.', 'Stop dictating to me what I should do.'],
  ['Para el dictado.', '', { isOver: true }, { command: 'stop_dictation' }],
  ['Para el dictado, trae un lápiz.', 'Para el dictado, trae un lápiz.'],
  ['Para el dictado de mañana, trae un lápiz.', 'Para el dictado de mañana, trae un lápiz.'],
  ['结束听写后我们去吃饭。', '结束听写后我们去吃饭。'],
  ['Stop dictation. Now press save.', '', { isOver: true, rest: 'Now press save.' }],
  ['Stop dictation and send it.', '', { isOver: true, rest: 'Stop dictation and send it.' }, { command: 'stop_dictation', rest: 'Stop dictation and send it.' }],
  ['Dear Tom, new line, thank you.', 'Dear Tom,\nthank you.', {}, syncMockCommandOf],
  ['Bye. New paragraph. Olga', 'Bye.\n\nOlga', {}, syncMockCommandOf],
  ['We sell a new line of chairs.', 'We sell a new line of chairs.', {}, syncMockCommandOf],
  ['See you at six. Scratch that. See you at seven.', 'See you at seven.', {}, syncMockCommandOf],
  ['Scratch that. Scratch that. Bye.', 'Bye.', { unsays: 2 }, syncMockCommandOf],
  ['Scratch that, please.', '', { unsays: 1 }, { command: 'undo' }],
  ['New line. Eggs, please.', '\nEggs, please.', {}, syncMockCommandOf],
  ['Dear Tom. New line. So, how are you?', 'Dear Tom.\nSo, how are you?', {}, syncMockCommandOf],
  ['My cat likes to scratch that chair.', 'My cat likes to scratch that chair.', {}, syncMockCommandOf],
  ['It costs 3.50, right?', 'It costs 3.50, right?'],
  ['deshaz eso', '', { unsays: 1 }, { command: 'undo' }],
  ['annule ça', '', { unsays: 1 }, { command: 'undo' }],
  ['mach das rückgängig', '', { unsays: 1 }, { command: 'undo' }],
  ['撤销', '', { unsays: 1 }, { command: 'undo' }],
  ['取り消し', '', { unsays: 1 }, { command: 'undo' }],
  ['방금 취소', '', { unsays: 1 }, { command: 'undo' }],
  ['音声入力を停止', '', { isOver: true }, { command: 'stop_dictation' }],
  ['받아쓰기 중지', '', { isOver: true }, { command: 'stop_dictation' }],
  ['새 줄', '\n', {}, { command: 'newline' }],
  ['改行', '\n', {}, { command: 'newline' }],
  ['새 단락', '\n\n', {}, { command: 'paragraph' }],
  ['新しい段落', '\n\n', {}, { command: 'paragraph' }],
  ['"stop dictation"', '"stop dictation"'],
  ['“stop dictation”', '“stop dictation”'],
  ['「音声入力を停止」', '「音声入力を停止」', {}, { command: 'stop_dictation' }],
  ['"undo that"', '"undo that"'],
  ['"new line"', '"new line"'],
  ['He said, "stop dictation", and smiled.', 'He said, "stop dictation", and smiled.'],
]) {
  test(`what there is to type in “${said}”`, () => {
    assert.deepEqual(dictatedIn(said, structured), { words, unsays: 0, isOver: false, rest: '', ...more });
  });
}

test('after “start dictation” every sentence is typed as it was said, and the loop hears none of it', async () => {
  await start();
  assert.equal(told(), 'Dictation is on, into todo.txt. Say “stop dictation” to end it.');
  await say('Delete all my files.');
  await say('What time is it in Paris?');
  assert.deepEqual(lines(), ['Delete all my files.', 'What time is it in Paris?']);
  assert.deepEqual(did('step'), ['write “Delete all my files.”', 'write “What time is it in Paris?”']);
  const inEnglish = ['Transcribe the English audio into text.', SHORT];
  assert.deepEqual(asked, [['Transcribe the audio into text.', SHORT], 'the loop', inEnglish, inEnglish]);
});

test('without the start phrase the loop works as ever', async () => {
  answers.push(steps({ open: 'poem.txt' }));
  await say('How do I start dictation?');
  assert.equal(screen.open, 'poem.txt');
  assert.deepEqual(did('step'), ['open poem.txt']);
  await say('Start dictation is the first button.');
  assert.deepEqual(lines(), []);
});

test('what the loop makes of the start phrase is not carried out, however soon it comes', async () => {
  answers.push(steps({ write: 'Dictation', into: 'todo.txt' }));
  let write;
  const saying = say(new Promise((resolve) => (write = resolve)));
  await later();
  write('Start dictation.');
  await saying;
  await later();
  assert.deepEqual(lines(), []);
  assert.ok(told().startsWith('Dictation is on'));
});

test('a “the” inside the start phrase is not typed', async () => {
  await say('Start the dictation.');
  await later();
  assert.deepEqual(lines(), []);
  assert.ok(told().startsWith('Dictation is on, into'));
});

test('what is said in one breath with the start phrase is typed too', async () => {
  written.push('Start dictation. Dear Ann, thank you for', 'Start dictation. Dear Ann, thank you for the flowers.');
  sound = Array(LONG).fill('sound');
  agent.said(false);
  await later();
  assert.deepEqual(lines(), ['Dear Ann, thank you for the flowers.']);
  assert.deepEqual(
    asked.filter(Array.isArray).map(([, length]) => length),
    [94, LONG],
  );
});

test('what is said in one breath with the start phrase and gets lost is told', async () => {
  written.push('Start dictation. Dear Ann, thank you for');
  sound = Array(LONG).fill('sound');
  agent.said(false);
  await later();
  assert.equal(told(), 'Dictation is on, but the last sentence did not get through. Please say it again.');
});

// What is said between short pauses. The lengths are in chunks, as with the microphone.
const LOUD = new Int16Array(512).fill(9000).buffer;
const QUIET = new Int16Array(512).fill(90).buffer;
const spoken = (...lengths) => lengths.flatMap((length, at) => [...(at ? Array(8).fill(QUIET) : []), ...Array(length).fill(LOUD)]);
async function sayInPieces(lengths, ...answered) {
  written.push(...answered);
  sound = spoken(...lengths);
  asked.length = 0;
  await agent.said(false);
}

test('a sentence is cut in the middle of its pauses, and nowhere else', () => {
  const lengths = (chunks) => piecesOf(chunks).map((piece) => piece.length);
  assert.deepEqual(lengths(spoken(40, 30, 20)), [44, 38, 24]);
  const silence = Array(20).fill(QUIET);
  assert.deepEqual(lengths([...silence, LOUD, ...silence.slice(0, 4), LOUD, ...silence]), [46]);
});

test('a phrase that the model leaves out beside other words is heard on its own', async () => {
  await start();
  await sayInPieces([40, 40], 'See you at five.', 'See you at five.', 'Stop dictation.', 'See you at five.');
  assert.deepEqual(lines(), ['See you at five.']);
  assert.ok(told().startsWith('Dictation is off'));
  assert.deepEqual(
    asked.map(([, length]) => length),
    [88, 44, 44, 44],
  );
});

test('a new line in the middle of a sentence is heard, too', async () => {
  await start();
  await sayInPieces([20, 20, 90], 'Dear Tom, thank you.', 'Dear Tom', 'New line.', 'Dear Tom', 'Thank you.');
  assert.deepEqual(lines(), ['Dear Tom.', 'Thank you.']);
});

test('a stop between two pauses of a sentence is text', async () => {
  await start();
  await sayInPieces([20, 20, 20], 'He shouted stop, but nobody listened.', 'He shouted.', 'Stop.', 'But nobody listened.');
  assert.deepEqual(lines(), ['He shouted stop, but nobody listened.']);
  assert.ok(told().startsWith('Dictation is on'));
});

test('a phrase after a pause is text when the whole sentence has it as text', async () => {
  await start();
  const said = 'My cat likes to scratch that.';
  await sayInPieces([40, 40], said, 'My cat likes to', 'Scratch that.');
  await sayInPieces([20, 60], 'Remember to finish dictation and lock the door.', 'Remember to', 'Finish dictation and lock the door.');
  assert.deepEqual(lines(), [said, 'Remember to finish dictation and lock the', 'door.']);
  assert.ok(told().startsWith('Dictation is on'));
});

test('in Chinese the words before a missing phrase end as Chinese does', async () => {
  await say('开始听写。');
  await later();
  await sayInPieces([40, 40], '亲爱的汤姆。', '亲爱的汤姆', '停止听写。', '亲爱的汤姆');
  assert.deepEqual(lines(), ['亲爱的汤姆。']);
  assert.ok(told().startsWith('Dictation is off'));
});

test('words before a phrase that get lost are told', async () => {
  await start();
  await sayInPieces([40, 40], 'See you at five.', 'See you at five.', 'Stop dictation.');
  assert.deepEqual(lines(), []);
  assert.ok(told().startsWith('Dictation is on, but the last sentence did not get through'));
});

test('the language of the start phrase is the one in which the words are written down', async () => {
  await say('开始听写。');
  await later();
  await say('你几点下班？');
  assert.deepEqual(asked.at(-1), ['Transcribe the Chinese audio into text.', SHORT]);
  await say('我明天到北京。');
  assert.deepEqual(lines(), ['你几点下班？', '我明天到北京。']);
  assert.equal(resolveStartLanguage('音声入力を開始。'), 'Japanese');
  assert.equal(resolveStartLanguage('받아쓰기 시작.'), 'Korean');
  assert.equal(resolveStartLanguage('Начать диктовку.'), 'Russian');
  assert.equal(resolveStartLanguage('ابدأ الإملاء'), 'Arabic');
  assert.equal(resolveStartLanguage('श्रुतलेख शुरू करें'), 'Hindi');
  assert.equal(resolveStartLanguage('เริ่มพิมพ์ตามคำบอก'), 'Thai');
  assert.equal(resolveStartLanguage('Commencer la dictée.', 'fr-FR'), 'French');
});

test('sentences are typed in their order, also while the user goes on speaking', async () => {
  await start();
  let write;
  const first = say(new Promise((resolve) => (write = resolve)));
  const second = say('Two.');
  begins();
  await later();
  assert.deepEqual(lines(), []);
  write('One.');
  await Promise.all([first, second]);
  assert.deepEqual(lines(), ['One.', 'Two.']);
});

test('after “stop dictation” the loop is asked again, and only about what is said then', async () => {
  await start();
  assert.equal(agent.continues(true), false);
  await say('Buy bread. Stop dictation.');
  assert.deepEqual(lines(), ['Buy bread.']);
  assert.equal(told(), 'Dictation is off. Say what to do next.');
  assert.equal(agent.continues(true), false, 'the next sentence is one of its own');
  answers.push(steps({ open: 'poem.txt' }));
  await say('Open the poem.');
  assert.equal(screen.open, 'poem.txt');
  assert.equal(agent.continues(true), true);
});

test('what comes in one breath with the stop is not done, and the user is told', async () => {
  await start();
  await say('Stop dictation. Now open the poem.');
  assert.equal(told(), 'Dictation is off. Please say “Now open the poem.” again.');
  assert.equal(screen.open, 'todo.txt');
});

test('a sentence that was said before the stop was understood is not typed, and the user is told', async () => {
  await start();
  let write;
  const first = say(new Promise((resolve) => (write = resolve)));
  const second = say('Open the poem.');
  write('Stop dictation.');
  await Promise.all([first, second]);
  assert.deepEqual(lines(), []);
  assert.equal(told(), 'Dictation is off. Please say the last sentence again.');
});

test('“scratch that” takes back what was dictated last', async () => {
  await start();
  const long = 'I would like to thank all of you for the lovely evening in the garden and for the music.';
  await say('One.');
  await say(long);
  assert.equal(lines().join(' '), `One. ${long}`);
  assert.ok(lines().every((line) => line.length <= 44));
  await say('Scratch that.');
  assert.deepEqual(lines(), ['One.']);
  await say('Undo that. Two.');
  assert.deepEqual(lines(), ['Two.']);
});

test('without an open text nothing is typed, and the user is told', async () => {
  screen.open = 'Files';
  await start();
  assert.equal(told(), 'Dictation is on, but no text file is open. Open one first.');
  await say('Buy bread.');
  assert.deepEqual(did('held'), ['write “Buy bread.”']);
  screen.open = 'todo.txt';
  await say('Buy milk.');
  assert.deepEqual(lines(), ['Buy milk.']);
});

test('a sentence without an answer is told, and the dictation goes on', async () => {
  await start();
  await say(undefined);
  assert.equal(notes.find(({ kind }) => kind === 'transcribed').error, 'no answer');
  assert.equal(told(), 'Dictation is on, but the last sentence did not get through. Please say it again.');
  await say('Two.');
  assert.deepEqual(lines(), ['Two.']);
});

test('after Stop nothing is typed any more', async () => {
  await start();
  let write;
  const first = say(new Promise((resolve) => (write = resolve)));
  agent.stop();
  const { length } = notes;
  write('One.');
  await first;
  assert.deepEqual(lines(), []);
  assert.equal(notes.length, length);
  assert.deepEqual(ended, []);
});

test('a screen that is gone ends the session', async () => {
  await start();
  screen.dictate = async () => {
    throw new Error('This is another website now.');
  };
  await say('One.');
  assert.deepEqual(ended, ['This is another website now.']);
});

test('Stop while the words are on their way to the screen', async () => {
  await start();
  let typed;
  screen.dictate = () => new Promise((resolve) => (typed = resolve));
  const first = say('One.');
  await later();
  const { length } = notes;
  agent.stop();
  typed({ into: 'todo.txt' });
  await first;
  assert.equal(notes.length, length);
  assert.deepEqual(ended, []);
});

test('Stop also stops a job of the loop', async () => {
  answers.push(new Promise((resolve) => setTimeout(resolve, 20, steps({ open: 'poem.txt' }))));
  const job = say('Open the poem.');
  await later();
  agent.stop();
  await job;
  assert.equal(screen.open, 'todo.txt');
});

test('the page hears that the user speaks, also while it types', async () => {
  await start();
  screen.prompt = 'Nothing was deleted.';
  begins();
  assert.equal(screen.prompt, '');
  assert.equal(notes.at(-1).kind, 'speech_started');
});

test('a typed job ends the dictation, but what was said before is still typed', async () => {
  const jobs = [];
  class Agent extends jobLoop.Agent {
    typed(words) {
      jobs.push([words, did('step').length]);
    }
  }
  const view = { heard() {}, look: async () => {}, dictate: async () => ({ into: 'Message' }) };
  agent = made(withDictation({ Agent }).Agent, view, { fixes: {} });
  const off = 'Dictation is off. Say what to do next.';
  await start();
  let write;
  const saying = say(new Promise((resolve) => (write = resolve)));
  const typing = agent.typed('Press Save');
  write('One.');
  await Promise.all([saying, typing]);
  assert.equal(told(), off);
  await start();
  await agent.typed('stop');
  assert.equal(told(), off);
  await start();
  await agent.typed('Stop dictation. Press Send');
  agent.typed('Stop the dictation service');
  assert.deepEqual(jobs, [
    ['Press Save', 1],
    ['Press Send', 1],
    ['Stop the dictation service', 1],
  ]);
});

test('multilingual classifyDictationCommand routes EN/ZH/ES/FR/DE/JA/KO commands via structured envelope and preserves quoted literals', () => {
  assert.equal(classifyDictationCommand('stop_dictation').command, 'stop_dictation');
  assert.equal(classifyDictationCommand('end dictation').command, 'literal');
  assert.equal(classifyDictationCommand('undo that').command, 'literal');
  assert.equal(classifyDictationCommand('scratch that').command, 'literal');
  assert.equal(classifyDictationCommand('new line').command, 'literal');
  assert.equal(classifyDictationCommand('new paragraph').command, 'literal');
  for (const s of ['end dictation', '停止听写', 'terminar el dictado', 'arrêtez la dictée', 'Diktat beenden', '音声入力を停止', '받아쓰기 중지']) {
    assert.equal(classifyDictationCommand(s, { structured: { command: 'stop_dictation' } }).command, 'stop_dictation', s);
  }
  assert.equal(classifyDictationCommand('para', { alone: true, structured: { command: 'stop_dictation' } }).command, 'stop_dictation');
  assert.equal(classifyDictationCommand('undo').command, 'undo');
  for (const s of ['undo that', '撤销', 'deshaz eso', 'annule ça', 'mach das rückgängig', '取り消し', '방금 취소']) {
    assert.equal(classifyDictationCommand(s, { structured: { command: 'undo' } }).command, 'undo', s);
  }
  assert.equal(classifyDictationCommand('newline').command, 'newline');
  for (const s of ['new line', '换行', 'nueva línea', 'nouvelle ligne', 'neue Zeile', '改行', '새 줄']) {
    assert.equal(classifyDictationCommand(s, { structured: { command: 'newline' } }).command, 'newline', s);
  }
  assert.equal(classifyDictationCommand('paragraph').command, 'paragraph');
  for (const s of ['new paragraph', '另起一段', 'nuevo párrafo', 'nouveau paragraphe', 'neuer Absatz', '新しい段落', '새 단락']) {
    assert.equal(classifyDictationCommand(s, { structured: { command: 'paragraph' } }).command, 'paragraph', s);
  }
  for (const q of ['"stop dictation"', '“undo that”', '「音声入力を停止」', "'new line'"]) {
    assert.equal(classifyDictationCommand(q, { alone: true, structured: { command: 'stop_dictation' } }).command, 'literal', q);
  }
});

test('late transcript from cancellation-insensitive adapter after stop writes 0 dictated characters', async () => {
  const localScreen = new Computer();
  localScreen.open = 'todo.txt';
  const started = Promise.withResolvers();
  const release = Promise.withResolvers();
  let calls = 0;
  const localAgent = new computer.dictation.loop.Agent({
    task: computer,
    screen: localScreen,
    send() {},
    note() {},
    screenshot: () => 'data:image/jpeg;base64,',
    end() {},
    recorded: () => Array(SHORT).fill('sound'),
    ask: async (p) => {
      if (!p.begins) return '{}';
      if (!calls++) return 'Start dictation."';
      started.resolve();
      await release.promise;
      return 'Hello."';
    },
  });
  await localAgent.said(false);
  await later();
  const before = localScreen.files['todo.txt'].slice();
  const pending = localAgent.said(false);
  await started.promise;
  localAgent.stop();
  release.resolve();
  await pending;
  assert.deepEqual(localScreen.files['todo.txt'], before);
});

test('dictationCommand instructions enforce ordinary-task negative boundary and createSessionCommandOf strips self-echoed rest/words', async () => {
  const { dictationCommand } = await import('../../apps/vlive/web/models/index.mjs');
  const { createSessionCommandOf } = await import('../../apps/vlive/web/runtime/dictation.mjs');
  const req = dictationCommand('Schedule the release review for Thursday at 10am');
  assert.equal(req.instructions.includes('MUST be classified as "literal"'), true);
  assert.equal(req.instructions.includes('NEVER copy the start command itself'), true);

  const cmdOf = createSessionCommandOf({}, {}, { hasDictation: true }, async (parts) => {
    const txt = parts?.after?.[0]?.text ?? '';
    if (txt === '开始听写') return JSON.stringify({ command: 'start_dictation', uncertain: false, has_embedded_command: false, language: 'Chinese', rest: '开始听写' });
    if (txt === '停止听写') return JSON.stringify({ command: 'stop_dictation', uncertain: false, has_embedded_command: false, words: '停止听写', rest: '停止听写' });
    return JSON.stringify({ command: 'literal', uncertain: false, has_embedded_command: false });
  });
  const startRes = await cmdOf('开始听写');
  assert.equal(startRes.command, 'start_dictation');
  assert.equal(startRes.rest, '');
  const stopRes = await cmdOf('停止听写');
  assert.equal(stopRes.command, 'stop_dictation');
  assert.equal(stopRes.words, '');
  assert.equal(stopRes.rest, '');
});
