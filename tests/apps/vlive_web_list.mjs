// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { Agent } from '../../apps/vlive/web/runtime/list_loop.mjs';
import { tab } from '../../apps/vlive/web/tasks/practice/task.mjs';

const PAGE = ['Friday', 'Saturday', 'Food', 'Add', 'Send', 'Delete plan'].map((name) => ({
  name,
  field: name === 'Food',
  harmless: !['Send', 'Delete plan'].includes(name),
}));
const APPLES = { add: 'apples', to: 'Food' };
const ONLY_USER = 'Press “Send” yourself';
let controls, screen, agent, answers, questions, sentence, sounds, took, notes, sent, ended, pauses;

beforeEach(() => {
  [controls, answers, questions, sentence, sounds, took, notes, sent, ended, pauses] = [PAGE, [], [], '', [], [], [], [], [], []];
  mock.method(globalThis, 'setTimeout', (go, ms) => (pauses.push(ms), setImmediate(go)));
  screen = {
    prompt: '',
    controls: async () => controls,
    heard: () => (screen.prompt = ''),
    look: async () => {},
    take: async ({ name, text, then }) => {
      if (name === 'Send') screen.prompt = ONLY_USER;
      else took.push(text ?? name, ...(then ? [then] : []));
      return name !== 'Send';
    },
  };
  agent = new Agent({
    screen,
    task: tab,
    send: (event) => sent.push(event.type),
    screenshot: () => 'data:image/jpeg;base64,',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    recorded: () => [sentence],
    end: (reason) => ended.push(reason),
    ask: async (question, signal) => {
      questions.push(question.before);
      if (question.sound) sounds.push(question.sound.join(' '));
      const answer = answers.shift();
      const text = await (typeof answer === 'function' ? answer() : answer);
      signal.throwIfAborted();
      return typeof text === 'string' ? text : call(text);
    },
  });
});

const call = (steps, also_fits = [], heard = 'the words', not_meant = '') =>
  `<tool_call>\n${JSON.stringify({ name: 'steps', arguments: { heard, not_meant, wish: 'something', steps, also_fits } })}\n</tool_call>`;
const kinds = () => notes.map(({ kind }) => kind);
const ending = () => notes.findLast(({ kind }) => kind === 'waiting').ending;
// What the model says about the last sentence by itself.
const meant = (kind) => `The speaker is talking to someone. The speaker wants it.\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind}"}}\n</tool_call>`;
const speak = () => agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });

test('the question names what is on the page and what is already done', () => {
  const { tool, before } = tab.list.question({ controls: PAGE, done: [{ does: 'press “Friday”' }, { does: 'write “apples” into Food' }] });
  assert.equal(
    before[0].text,
    'On the page, in this order: button “Friday”; button “Saturday”; text field “Food” with its button “Add”; button “Send”; button “Delete plan”.\n' +
      'Already done for this request: press “Friday”; write “apples” into Food. ' +
      'List only what is left. If nothing is left, the list is empty.\nWhat the user said: ',
  );
  const { properties } = JSON.parse(tool).function.parameters.properties.steps.items;
  assert.deepEqual(properties.press.enum, ['Friday', 'Saturday', 'Send', 'Delete plan']);
  assert.deepEqual(properties.to.enum, ['Food']);
  const [button] = PAGE;
  const alone = JSON.parse(tab.list.question({ controls: [button], done: [] }).tool);
  assert.deepEqual(Object.keys(alone.function.parameters.properties.steps.items.properties), ['press']);
});

test('the call of the model is read with or without its frame, and nothing else is', () => {
  const read = (text) => tab.list.read(text, { controls: PAGE });
  const args = { heard: 'Friday, with apples', not_meant: '', wish: 'something', steps: [{ press: 'Friday' }, APPLES], also_fits: ['Saturday'] };
  const list = {
    heard: 'Friday, with apples',
    notMeant: '',
    wish: 'something',
    others: ['Saturday'],
    follow: '',
    steps: [
      { name: 'Friday', text: null, does: 'press “Friday”' },
      { name: 'Food', text: 'apples', then: 'Add', does: 'write “apples” into Food' },
    ],
    ending: '',
  };
  assert.deepEqual(read(call(args.steps, args.also_fits, args.heard)), list);
  assert.deepEqual(read(JSON.stringify(args)), list);
  const [{ big }] = read(call([{ press: 'Send' }])).steps;
  assert.deepEqual(big, ['Send']);
  for (const none of [undefined, null, 'none', ['Lunch', 'Food']]) assert.deepEqual(read(call([{ press: 'Send' }], none)).others, []);
  for (const bad of ['Sure, I will press Friday.', '', '{}', 'null', '[]', call([]).replace(']}', ']'), call(args.steps) + call([])]) {
    assert.throws(() => read(bad), undefined, bad);
  }
});

test('a text goes into its field, and only the harmless button right after the field takes it over', () => {
  const names = (steps, controls = PAGE) =>
    tab.list.read(call(steps), { controls }).steps.map(({ name, text, then }) => [text ?? name, then].filter(Boolean).join(', then '));
  assert.deepEqual(names([APPLES, { add: 'pears', to: 'Food' }, { press: 'Friday' }]), ['apples, then Add', 'pears, then Add', 'Friday']);
  const noAdd = PAGE.filter(({ name }) => name !== 'Add');
  assert.deepEqual(names([APPLES], noAdd), ['apples']);
  const { tool, before } = tab.list.question({ controls: noAdd, done: [] });
  assert.ok(before[0].text.includes('text field “Food”; button “Send”'));
  assert.deepEqual(JSON.parse(tool).function.parameters.properties.steps.items.properties.press.enum, ['Friday', 'Saturday', 'Send', 'Delete plan']);
});

test('a list with a step that names nothing on the page is not carried out at all', async () => {
  for (const bad of [{ press: 'Save' }, { add: 'apples', to: 'Drinks' }, { add: 'apples' }, {}, 1, { name: 'steps', arguments: { steps: [] } }]) {
    answers = [[{ press: 'Friday' }, bad]];
    await agent.said(false);
    assert.ok(notes.at(-2).error.includes('which is not on the page'), JSON.stringify(bad));
  }
  assert.deepEqual(took, []);
});

test('the page carries out the list and does not ask again', async () => {
  answers = [[{ press: 'Friday' }, APPLES]];
  await agent.said(false);
  assert.deepEqual(took, ['Friday', 'apples', 'Add']);
  assert.equal(questions.length, 1);
  assert.deepEqual(kinds(), ['wish', 'step', 'step', 'waiting']);
  assert.deepEqual(pauses, [400, 400]);
});

test('the list ends at the first step that is not done, and the user is told what is left', async () => {
  answers = [[{ press: 'Friday' }, { press: 'Send' }, { press: 'Saturday' }]];
  await agent.said(false);
  assert.deepEqual(took, ['Friday']);
  assert.equal(ending(), `${ONLY_USER} Still to do: press “Saturday”.`);
  assert.equal(questions.length, 1);
});

test('the page asks again only when something new can be used, and at most three times', async () => {
  let more = 0;
  const { take } = screen;
  screen.take = async (step) => {
    controls = [...controls, { name: `Extra ${(more += 1)}`, field: false }];
    return take(step);
  };
  answers = Array(5).fill([{ press: 'Friday' }]);
  await agent.said(false);
  assert.equal(questions.length, 3);
  assert.ok(questions[1][0].text.includes('“Extra 1”.\nAlready done for this request: press “Friday”. '));
});

test('a wish without a step is asked about once more, with the wish in the question', async () => {
  answers = [[], [{ press: 'Friday' }], [], [], 'I pressed Friday.'];
  await agent.said(false);
  assert.ok(questions[1][0].text.includes('You have written down the wish “something”, but no step for it.'));
  assert.deepEqual(took, ['Friday']);
  assert.equal(ending(), '');
  await agent.said(false);
  assert.deepEqual(took, ['Friday']);
  assert.equal(ending(), 'Nothing was done.');
});

for (const [when, lists] of [
  ['the list stays empty', [[], []]],
  ['the model writes that there is nothing to do', [call([]).replace('something', 'Do nothing.')]],
]) {
  test(`when ${when}, the model answers in words and nothing is done`, async () => {
    answers = [...lists, ' It is a picnic plan. '];
    await agent.said(false);
    assert.deepEqual(took, []);
    const [picture, about] = questions.at(-1);
    assert.equal(questions.length, lists.length + 1);
    assert.equal(picture.type, 'image_url');
    assert.ok(
      about.text.startsWith('The user probably wants: something\nDone so far: nothing\n') ||
        about.text.startsWith('The user probably wants: Do nothing.\nDone so far: nothing\n'),
    );
    assert.equal(notes.find(({ kind }) => kind === 'text').text, 'It is a picnic plan.');
  });
}

for (const [how, cut] of [
  ['speech', speak],
  ['Stop', () => agent.stop()],
]) {
  test(`${how} ends the list between two steps, and also a question that is still open`, async () => {
    const { take } = screen;
    screen.take = async (step) => {
      const done = await take(step);
      if (step.text) cut();
      return done;
    };
    answers = [[{ press: 'Friday' }, APPLES], () => (cut(), [{ press: 'Saturday' }])];
    await agent.said(false);
    assert.deepEqual(took, ['Friday', 'apples', 'Add']);
    await agent.said(true);
    assert.ok(questions[1][0].text.includes('Already done for this request: press “Friday”; write “apples” into Food. '));
    assert.deepEqual(took, ['Friday', 'apples', 'Add']);
    assert.ok(!kinds().includes('waiting'));
  });

  test(`a big step that ${how} has cut off is not called done in the next question`, async () => {
    screen.take = async () => (cut(), false);
    answers = [[{ press: 'Send' }], [{ press: 'Friday' }]];
    await agent.said(false);
    assert.ok(!kinds().includes('waiting'));
    await agent.said(false);
    assert.ok(questions[1][0].text.includes('The page did nothing. It was about to press “Send”. That was not done. The user'));
  });
}

// Says one sentence after the other. Each one cuts off the answer about those before it.
const sayQuickly = async (...all) => {
  const [said, wanted] = [[], answers];
  for (const [index, words] of all.entries()) {
    const [asked, { promise: isCutOff, resolve: cutOff }] = [questions.length, Promise.withResolvers()];
    answers = index < all.length - 1 ? [() => isCutOff] : wanted;
    sentence = words;
    said.push(agent.said(index > 0));
    if (answers === wanted) break;
    while (questions.length === asked) await new Promise(setImmediate);
    speak();
    cutOff('');
  }
  await Promise.all(said);
};

test('a stop right after a sentence keeps the page from doing what was said before it', async () => {
  const friday = [{ press: 'Friday' }];
  for (const [said, heard, about] of [
    [['Friday, please.', 'Hang on.'], 'Friday, please. Hang on.', 'Hang on.'],
    [['Friday, please.', 'Hang on.'], 'Friday, please, hang on.', 'Hang on.'],
    // The model has left the stop out.
    [['Friday, please.', 'Hang on.'], 'Friday, please.', 'Hang on.'],
    [['Friday, please.', 'Hang on.', 'Mia, the door!'], 'Friday, please. Hang on. Mia, the door!', 'Hang on. Mia, the door!'],
  ]) {
    [took.length, sounds.length] = [0, 0];
    answers = [call(friday, [], heard), meant('stop_request'), said[0]];
    await sayQuickly(...said);
    assert.deepEqual([took, ending(), sounds], [[], 'Nothing was done.', [about, said[0]]], heard);
    assert.equal(agent.continues(true), false);
  }
});

test('after a stop the next sentence is a request of its own that knows what was not done', async () => {
  answers = [call([{ press: 'Friday' }], [], 'Friday, please.'), 'Friday.'];
  screen.take = async () => (speak(), false);
  await agent.said(false);
  screen.take = async ({ name }) => took.push(name);
  answers = [call([{ press: 'Friday' }], [], 'Friday, please. Hang on.'), meant('stop_request')];
  await agent.said(true);
  assert.ok(questions.at(-1)[0].text.startsWith('The job was "something" It has only just been asked for, and nothing of it is done. '));
  assert.equal(agent.continues(true), false);
  answers = [[{ press: 'Saturday' }]];
  await agent.said(false);
  assert.ok(questions.at(-1)[0].text.includes('The page did nothing. It was about to press “Friday”. That was not done.'));
  assert.deepEqual([took, agent.continues(true), agent.continues(false)], [['Saturday'], true, false]);
});

test('a stop after the first step leaves that step and does no other', async () => {
  const { take } = screen;
  answers = [call([{ press: 'Friday' }, { press: 'Saturday' }], [], 'Friday and Saturday.')];
  screen.take = async (step) => {
    const isTaken = await take(step);
    speak();
    return isTaken;
  };
  await agent.said(false);
  screen.take = take;
  answers = [call([{ press: 'Saturday' }], [], 'Friday and Saturday. Stop.'), meant('stop_request')];
  await agent.said(true);
  assert.deepEqual([took, ending()], [['Friday'], 'I stopped here.']);
});

test('a sentence after which nothing is left to do hides nothing that was done before it', async () => {
  answers = [[{ press: 'Friday' }]];
  await agent.said(false);
  answers = [[], [], 'You are welcome.'];
  await agent.said(true);
  assert.deepEqual([took, ending()], [['Friday'], 'Nothing more was done.']);
});

test('a second sentence that is no stop belongs to the first', async () => {
  for (const [said, heard, kind] of [
    [['Friday.', 'And apples.'], 'Friday. And apples.', 'change_request'],
    [['Friday.', 'Thank you.'], 'Friday. Thank you.', 'continuation_request'],
    [['Friday.', 'Darling, wait for me.'], 'Friday. Darling, wait for me.', 'words_to_someone_else'],
    // Structured model intent classifies polite sign-off as continuation rather than stop.
    [['Friday.', "That's all."], "Friday. That's all.", 'continuation_request'],
    // One sentence in two pieces.
    [['Write that on Friday', 'I will stop by.'], 'Write that on Friday I will stop by.', 'stop_request'],
    [['Hello. Write that on', 'Friday I will stop by.'], 'Hello. Write that on Friday I will stop by.', 'stop_request'],
    // No answer.
    [['Friday.', 'And apples.'], 'Friday. And apples.', ''],
  ]) {
    took.length = 0;
    answers = [call([{ press: 'Friday' }], [], heard), kind && meant(kind), said[0]];
    await sayQuickly(...said);
    assert.deepEqual(took, ['Friday'], heard);
    // What was no stop isn't asked about again.
    [sounds.length, answers] = [0, [call([{ press: 'Saturday' }], [], `${heard} And Saturday.`), meant('change_request')]];
    sentence = 'And Saturday.';
    await agent.said(true);
    assert.deepEqual([took, sounds], [['Friday', 'Saturday'], ['And Saturday.']], heard);
    speak();
  }
});

test('nothing that the server still sends after Stop starts anything', () => {
  speak();
  agent.stop();
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 900 });
  assert.deepEqual(kinds(), ['speech_started']);
  assert.deepEqual(sent, []);
});

test('a new request waits for the step that is still on its way', async () => {
  let done;
  const { take } = screen;
  screen.take = async (step) => {
    await new Promise((resolve) => (done = resolve));
    screen.prompt = 'refused late';
    return take(step);
  };
  answers = [[{ press: 'Friday' }], []];
  const first = agent.said(false);
  while (!done) await new Promise(setImmediate);
  speak();
  const second = agent.said(true);
  await new Promise(setImmediate);
  assert.equal(questions.length, 1);
  done();
  await Promise.all([first, second]);
  assert.ok(questions[1][0].text.includes('Already done for this request: press “Friday”. '));
  assert.equal(screen.prompt, '');
});

test('a sentence that nobody has listened to takes nothing over from the one before', async () => {
  let done;
  const { take } = screen;
  screen.take = async (step) => {
    await new Promise((resolve) => (done = resolve));
    return take(step);
  };
  answers = [call([{ press: 'Friday' }], [], 'Friday'), []];
  const { ask } = agent;
  let askedInVain = 0;
  agent.ask = (question, signal) => ((askedInVain += signal.aborted), ask(question, signal));
  const said = [agent.said(false)];
  while (!done) await new Promise(setImmediate);
  speak();
  said.push(agent.said(false));
  speak();
  said.push(agent.said(false));
  done();
  await Promise.all(said);
  assert.deepEqual([questions.length, askedInVain], [3, 0]);
  assert.ok(!questions[1][0].text.includes('Already done'));
  assert.ok(questions[1][0].text.includes('Just before, the user said “Friday”. The page did this: press “Friday”.'));
});

test('when the page can not be used any more, the session ends and says why', async () => {
  screen.controls = async () => {
    throw new Error('The practice page is not in front.');
  };
  await agent.said(false);
  assert.deepEqual(ended, ['The practice page is not in front.']);
  assert.ok(!kinds().includes('wish'));
});

test('the session also ends when the page goes away just after the user has spoken', async () => {
  mock.method(console, 'error', () => {});
  screen.controls = async () => {
    speak();
    throw new Error('The practice page is not in front.');
  };
  await agent.said(false);
  assert.deepEqual(ended, ['The practice page is not in front.']);
});

test('a new request is told what the user was told last', async () => {
  answers = [[{ press: 'Send' }], []];
  await agent.said(false);
  assert.ok(ending().startsWith('Press “Send” yourself'));
  await agent.said(false);
  assert.ok(questions[1][0].text.includes(` It told the user: “${notes.find(({ kind }) => kind === 'waiting').ending}”`), questions[1][0].text);
});

test('a new request is told what was done for the last one, so that the user can correct it', async () => {
  answers = [call([{ press: 'Friday' }], [], 'Friday'), [{ press: 'Friday' }]];
  await agent.said(false);
  assert.ok(!questions[0][0].text.includes('Just before'));
  await agent.said(false);
  assert.ok(!questions[1][0].text.includes('Already done'));
  assert.ok(questions[1][0].text.includes('Just before, the user said “Friday”. The page did this: press “Friday”. The user may correct that now'));
  assert.deepEqual(took, ['Friday', 'Friday']);
});

test('an answer that can not be read does nothing and says so', async () => {
  answers = ['Sure, I will press Friday.'];
  await agent.said(false);
  assert.deepEqual(took, []);
  assert.deepEqual(kinds(), ['wish', 'waiting']);
  assert.ok(notes[0].error.includes('JSON'));
  assert.ok(ending().startsWith('Not finished: '));
  answers = [[], ' '];
  await agent.said(false);
  assert.ok(ending().startsWith('Not finished: '));
});

test('when the words fit two big steps, the user is asked and neither is started', async () => {
  answers = [call([{ press: 'Friday' }, { press: 'Send' }, { press: 'Saturday' }], ['Delete plan'])];
  await agent.said(false);
  assert.deepEqual(took, ['Friday']);
  assert.equal(ending(), 'Which one do you mean: Send or Delete plan? Still to do: press “Saturday”.');
  assert.equal(screen.prompt, '');
});

test('the sentence after that question is its answer, and the user is not asked the same again', async () => {
  const unclear = call([{ press: 'Delete plan' }], ['Send']);
  answers = [call([{ press: 'Send' }], ['Delete plan']), unclear, unclear];
  await agent.said(false);
  await agent.said(false);
  assert.deepEqual(took, ['Delete plan']);
  await agent.said(false);
  assert.equal(ending(), 'Which one do you mean: Delete plan or Send?');
  assert.deepEqual(took, ['Delete plan']);
});

test('a small step is a guess, and two big steps are only taken if the user has named each or means several', async () => {
  answers = [call([{ press: 'Friday' }], ['Saturday'])];
  await agent.said(false);
  assert.deepEqual(took, ['Friday']);
  for (const [heard, asks] of [
    ['Do that', true],
    ['Send the plan and delete it', false],
    ['Do both', false],
  ]) {
    answers = [call([{ press: 'Send' }, { press: 'Delete plan' }], ['Send', 'Delete plan'], heard)];
    await agent.said(false);
    const taken = `${ONLY_USER} Still to do: press “Delete plan”.`;
    assert.equal(ending(), asks ? 'Which one do you mean: Send or Delete plan?' : taken, heard);
    agent = new Agent({ ...agent });
  }
});

test('the user is not asked which one when their own words tell the two apart', async () => {
  const send = [{ press: 'Send' }];
  for (const [heard, notMeant, asks] of [
    ['Send it', '', false],
    ['Do it now', '', true],
    ['The plan, delete it, no, do the other thing', 'The plan, delete it', false],
  ]) {
    answers = [call(send, ['Delete plan'], heard, notMeant)];
    await agent.said(false);
    assert.equal(ending(), asks ? 'Which one do you mean: Send or Delete plan?' : ONLY_USER, heard);
  }
});

test('the server is told to forget speech that nobody will answer, and an error there ends the session', () => {
  speak();
  assert.deepEqual(sent, []);
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 900 });
  assert.deepEqual(sent, ['input_audio_buffer.clear']);
  agent.handle({ type: 'error', error: { code: 'server_vad_unavailable', message: 'no speech detection' } });
  agent.handle({ type: 'error', error: { code: 'other', message: 'something else' } });
  assert.ok(ended[0].includes('Install vLLM-Omni with the server-vad extra'));
  assert.equal(ended[1], 'something else');
});
