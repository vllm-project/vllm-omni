// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Whole browser jobs on the page itself. The tab and the model are played by the test.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const CALLED = { capabilities: { tool_mode: 'declared', supports_image_input: true } };
// A page of 200 x 160 points under a line that does not belong to it, in a picture of three times that size.
const PART = { x: 0, y: 50, width: 200, height: 160 };
const SCALE = 3;
const CONTROLS = [
  { n: 1, tag: 'A', kind: 'text field', autocomplete: 'email', name: 'To', now: 'empty', value: '', of: '', x: 100, y: 70, w: 80, h: 20 },
  { n: 2, tag: 'B', kind: 'button', name: 'Send', asks: true, now: '', value: '', of: '', x: 150, y: 190, w: 40, h: 20 },
];
// A spoken job is written down twice at the same time, in English and as it was said.
const WRITTEN = ['Write to Ann."', 'Write to Ann."'];
const RED = [220, 30, 30];
const BLUE = [30, 30, 220];
let browser, server, origin;

before(async () => {
  server = http.createServer((request, response) => {
    const file = path.join(APP, request.url === '/' ? 'index.html' : new URL(request.url, 'http://page').pathname);
    // Some browsers ask for a favicon, too.
    if (!fs.existsSync(file)) return response.writeHead(404).end();
    response.setHeader('Content-Type', file.endsWith('.html') ? 'text/html' : 'text/javascript');
    response.end(fs.readFileSync(file));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
});

after(async () => {
  await browser?.close();
  server?.close();
});

// `slow` holds back what the tab says to a call. `results` is what comes of the steps, and `speaks` when the user begins and ends a sentence, in pieces of sound.
async function open(t, { answers = [], results = [], speaks = [], start = true, slow = {}, before = () => {} } = {}) {
  const page = await browser.newPage();
  const errors = [];
  page.on('pageerror', ({ message }) => errors.push(message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, [], 'the page threw nothing');
  });
  const fake = { page, questions: [], calls: [], socket: null };
  await page.goto(`${origin}/tasks/squares/screen.mjs`);
  const picture = await page.evaluate(
    ([controls, scale, red, blue]) => {
      const canvas = Object.assign(document.createElement('canvas'), { width: 200 * scale, height: 210 * scale });
      const context = canvas.getContext('2d');
      const fill = (colour, ...box) => {
        context.fillStyle = colour;
        context.fillRect(...box.map((side) => side * scale));
      };
      fill('white', 0, 0, 200, 210);
      controls.forEach(({ x, y, w, h }, index) => fill(`rgb(${index ? blue : red})`, x - w / 2, y - h / 2, w, h));
      return canvas.toDataURL('image/png');
    },
    [CONTROLS, SCALE, RED, BLUE],
  );
  await page.exposeFunction('tabCall', async (method, arg) => {
    fake.calls.push([method, arg]);
    await slow[method];
    if (method === 'close') throw new Error('the tab is gone');
    if (method === 'look') return { picture, scale: SCALE, part: PART, controls: CONTROLS };
    return method === 'act' ? { result: 'the page changed', over: false, ...results.shift() } : {};
  });
  await page.route('**/v1/chat/completions', async (route) => {
    fake.questions.push(route.request().postDataJSON());
    await route.fulfill({
      headers: { 'Access-Control-Allow-Origin': origin },
      json: { choices: [{ message: { content: answers.shift() ?? '{"do": "done"}' } }] },
    });
  });
  await page.routeWebSocket((url) => String(url).includes('/v1/realtime'), (socket) => {
    fake.socket = socket;
    const send = (event) => socket.send(JSON.stringify(event));
    let heard = 0;
    socket.onMessage((data) => {
      const { type, session } = JSON.parse(data);
      if (type === 'session.update') {
        fake.session = session;
        send({ type: 'session.created', session: CALLED });
      }
      if (type !== 'input_audio_buffer.append') return;
      heard += 1;
      for (const [from, to] of speaks) {
        if (heard === from) send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * (from - 5) });
        if (heard === to) send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
      }
    });
  });
  await page.goto(origin);
  await page.getByLabel('Task').selectOption('Browser job');
  await before(page);
  if (start) await page.getByRole('button', { name: 'Start' }).click();
  return fake;
}

const status = (page, words) => page.getByRole('status').filter({ hasText: words }).waitFor();
const acts = ({ calls }) => calls.filter(([method]) => method === 'act').map(([, step]) => step);
const near = (colour, wanted) => colour.every((part, index) => Math.abs(part - wanted[index]) < 12);

// Dictation listens again at pauses, and the microphone of the test browser beeps with pauses. So this one hums.
const readyToDictate = async (page) => {
  await page.evaluate(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      const context = new AudioContext();
      const [hum, microphone] = [context.createOscillator(), context.createMediaStreamDestination()];
      hum.connect(microphone);
      hum.start();
      return microphone.stream;
    };
  });
  await page.getByLabel('Dictation (experimental)').check();
};

// The colours of a picture at some places, and its size.
const look = (page, url, places) =>
  page.evaluate(
    async ([source, at]) => {
      const image = await createImageBitmap(await (await fetch(source)).blob());
      const context = new OffscreenCanvas(image.width, image.height).getContext('2d');
      context.drawImage(image, 0, 0);
      return { size: [image.width, image.height], colours: at.map(([x, y]) => [...context.getImageData(x, y, 1, 1).data].slice(0, 3)) };
    },
    [url, places],
  );

test('Stop while the tab is being opened closes it again once it is open', { timeout: 30_000 }, async (t) => {
  let opened;
  const { page, calls } = await open(t, { slow: { open: new Promise((resolve) => (opened = resolve)) } });
  while (!calls.length) await page.waitForTimeout(20);
  await page.getByRole('button', { name: 'Stop' }).click();
  await status(page, 'Stopped');
  opened();
  while (!calls.some(([method]) => method === 'look')) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  assert.deepEqual(
    calls.map(([method]) => method),
    ['open', 'close', 'look', 'close'],
  );
});

test('a step that ends after Stop does not come into the log of the next task', { timeout: 30_000 }, async (t) => {
  let done;
  const fake = await open(t, {
    speaks: [[20, 60]],
    answers: [...WRITTEN, 'It is empty.\n{"do": "type", "on": "A", "text": "Ann"}'],
    slow: { act: new Promise((resolve) => (done = resolve)) },
  });
  const { page } = fake;
  while (!acts(fake).length) await page.waitForTimeout(20);
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  assert.equal(await page.locator('#status').textContent(), 'Ready');
  done();
  await page.waitForTimeout(500);
  assert.equal(await page.locator('#log').textContent(), '');
});

test('a spoken job: the recording, the picture and the list, and the step reaches the tab', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, {
    speaks: [[20, 60]],
    answers: [...WRITTEN, 'It is empty.\n{"do": "type", "on": "A", "text": "Ann"}', 'Below it.\n{"do": "click", "at": [320, 400]}'],
    results: [{ result: 'the page changed: it now says "Ann"' }, { over: true, result: 'the page is done' }],
  });
  const { page, questions } = fake;
  await status(page, 'The page has ended the job.');
  assert.equal(fake.session.modalities.join(), 'text');
  assert.equal(questions.length, 4);
  const [asSaid, inEnglish, first, second] = questions.map(({ messages }) => messages.find(({ role }) => role === 'user').content);
  const [WRITES, ACTS] = ['user assistant', 'system user'];
  assert.deepEqual(
    questions.map(({ messages }) => messages.map(({ role }) => role).join(' ')),
    [WRITES, WRITES, ACTS, ACTS],
    'the rules are left out where the job is written down',
  );
  assert.deepEqual(
    asSaid.map(({ type }) => type),
    ['input_audio', 'text'],
  );
  assert.deepEqual(
    first.map(({ type }) => type),
    ['input_audio', 'image_url', 'text'],
  );
  for (const one of [inEnglish, first])
    assert.equal(one[0].input_audio.data, asSaid[0].input_audio.data, 'every question brings the same recording');
  assert.ok(second[2].text.includes(': Write to Ann.\n'));
  assert.ok(second[2].text.includes('- type "Ann" into text field "To" (the page changed: it now says "Ann")'));

  // The page is as large as it can be in 640 x 480, and the picture for the model is 448 x 336: 0.7 of that.
  const [field, button, above, outside] = [
    [224, 42],
    [329, 294],
    [224, 2],
    [4, 168],
  ];
  const { size, colours } = await look(page, first[1].image_url.url, [field, button, above, outside]);
  assert.deepEqual(size, [448, 336]);
  assert.ok(near(colours[0], RED), `the field is where the list says: ${colours[0]}`);
  assert.ok(near(colours[1], BLUE), `and so is the button: ${colours[1]}`);
  assert.ok(near(colours[2], [255, 255, 255]), 'the line above is left out');
  assert.ok(near(colours[3], [60, 64, 72]), 'there is grey around the page');
  assert.ok(first[2].text.includes('A. text field "To", now: empty, at 320,60\n'));

  const [typed, clicked] = acts(fake);
  assert.deepEqual(typed, { do: 'type', on: 1, text: 'Ann' });
  assert.ok(
    Math.abs(clicked.x - 100) < 0.01 && Math.abs(clicked.y - (50 + 400 / 3)) < 0.01,
    `a free place in points of the page: ${clicked.x},${clicked.y}`,
  );
});

test('a typed job waits for a typed yes before it sends', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, {
    answers: ['{"do": "type", "on": "A", "text": "Ann"}', '{"do": "click", "on": "B"}'],
    results: [{}, { over: true }],
  });
  const { page, questions } = fake;
  await status(page, 'Listening');
  const field = page.getByLabel('Or type the job');
  await field.fill('Write to Ann, then press "Send".');
  await field.press('Enter');
  await status(page, 'It goes to “Ann”. Say yes if “Send” should be pressed');
  assert.equal(await field.inputValue(), '');
  assert.equal(acts(fake).length, 1);
  assert.ok(questions.every(({ messages }) => messages[1].content.every(({ type }) => type !== 'input_audio')));
  assert.ok(questions[0].messages[1].content[1].text.startsWith('The job: Write to Ann, then press "Send".\n'));
  await field.fill('yes');
  await field.press('Enter');
  await status(page, 'The page has ended the job.');
  const lastAct = acts(fake).at(-1);
  assert.deepEqual({ do: lastAct.do, on: lastAct.on, approvedCommit: lastAct.approvedCommit }, { do: 'click', on: 2, approvedCommit: true });
  await page.locator('#log li', { hasText: 'You wrote “yes”' }).waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('button', { name: 'Start' }).waitFor();
  assert.equal(fake.calls.at(-1)[0], 'close', 'and its fault stops nothing');
});

test('dictation has to be switched on. Then the tab gets every sentence as it was said, and no job', { timeout: 30_000 }, async (t) => {
  // The start is written down for the job, too, and once more for the dictation.
  const fake = await open(t, {
    speaks: [
      [20, 60],
      [120, 160],
      [220, 260],
    ],
    answers: [
      'Start dictation.',
      'Start dictation.',
      'Start dictation.',
      'Send all of it to Ann.',
      '{"command":"literal","uncertain":false,"has_embedded_command":false}',
      'Stop dictation.',
    ],
    results: [{}, {}, { result: 'nothing was done: only the person types a password' }],
    before: readyToDictate,
  });
  const { page, questions } = fake;
  await status(page, 'Dictation is on, into the text box.');
  await status(page, 'Dictation is off.');
  assert.deepEqual(acts(fake), [
    { do: 'dictate', text: '' },
    { do: 'dictate', text: ' Send all of it to Ann.' },
  ]);
  assert.equal(questions.length, 6, 'nothing else is asked');
  const [asked, begun] = questions[3].messages;
  assert.equal(asked.content.at(-1).text, 'Transcribe the English audio into text.');
  assert.deepEqual(begun, { role: 'assistant', content: 'The original content of this audio is: "' });
  assert.equal(questions[4].response_format?.json_schema?.name, 'dictation_command');
  await page.locator('#log li', { hasText: 'write “Send all of it to Ann.”' }).waitFor();
  const refused = await page.evaluate(async () => {
    const { job } = await import('./tasks/job/task.mjs');
    return new job.Screen().dictate('');
  });
  assert.deepEqual(refused, { refused: 'only the person types a password' });
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('Moving squares');
  await page.getByLabel('Dictation (experimental)').waitFor({ state: 'hidden' });
});

test('Stop while dictated words are typed leaves the tab alone', { timeout: 30_000 }, async (t) => {
  let typed;
  const slow = { act: null };
  const fake = await open(t, {
    speaks: [
      [20, 60],
      [120, 160],
    ],
    answers: ['Start dictation.', 'Start dictation.', 'Start dictation.', 'See you at five.'],
    before: readyToDictate,
    slow,
  });
  const { page, calls } = fake;
  await status(page, 'Dictation is on, into the text box.');
  slow.act = new Promise((resolve) => (typed = resolve));
  while (acts(fake).length < 2) await page.waitForTimeout(20);
  await page.getByRole('button', { name: 'Stop' }).click();
  await status(page, 'Stopped');
  typed();
  await page.waitForTimeout(300);
  assert.equal(calls.at(-1)[0], 'close');
});

test('one thing by itself and the page without the grey', { timeout: 30_000 }, async (t) => {
  const { page, calls } = await open(t, { start: false });
  const [button, whole] = await page.evaluate(async () => {
    const { job } = await import('./tasks/job/task.mjs');
    const screen = new job.Screen();
    await screen.attach();
    return [screen.cutOut(screen.controls[1]), screen.wholePage(896)];
  });
  const small = await look(page, button, [
    [112, 112],
    [20, 112],
  ]);
  assert.deepEqual(small.size, [224, 224]);
  assert.ok(near(small.colours[0], BLUE) && near(small.colours[1], [255, 255, 255]), JSON.stringify(small.colours));
  const large = await look(page, whole, [
    [448, 90],
    [672, 627],
  ]);
  assert.deepEqual(large.size, [896, 704]);
  assert.ok(near(large.colours[0], RED) && near(large.colours[1], BLUE), JSON.stringify(large.colours));
  const [, fixes] = calls.find(([method]) => method === 'open');
  assert.ok(fixes.includes('letters') && !fixes.includes('empty'));
});

test('without a tab the task is not offered, and the field for typing belongs to it alone', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { start: false });
  await page.getByLabel('Or type the job').waitFor();
  await page.getByLabel('Task').selectOption('Order form');
  await page.getByLabel('Or type the job').waitFor({ state: 'hidden' });
  const other = await browser.newPage();
  t.after(() => other.close());
  await other.goto(origin);
  assert.deepEqual(await other.locator('#task option').allTextContents(), ['Moving squares', 'Order form', 'Pretend computer']);
});
