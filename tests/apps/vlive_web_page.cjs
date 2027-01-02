// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
let browser, server, origin, afterTheHold;

before(async () => {
  afterTheHold = (await import('../../apps/vlive/web/lib/protocol.mjs')).MAX_HOLD_MS + 100;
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

async function findBlue(page, url) {
  return page.evaluate(async (source) => {
    const image = await createImageBitmap(await (await fetch(source)).blob());
    const context = new OffscreenCanvas(image.width, image.height).getContext('2d');
    context.drawImage(image, 0, 0);
    const { data } = context.getImageData(0, 0, image.width, image.height);
    let [count, x, y] = [0, 0, 0];
    for (let index = 0; index < data.length; index += 4) {
      if (data[index] > 90 || data[index + 2] < 180) continue;
      count += 1;
      x += (index / 4) % image.width;
      y += Math.floor(index / 4 / image.width);
    }
    return [Math.round((1000 * x) / count / image.width), Math.round((1000 * y) / count / image.height)];
  }, url);
}

// The answer to the question about a stop: whom the words are for and what they want, then the kind.
const STOP_KINDS = { stop: 'stop_request', go_on: 'change_or_continuation_request', unclear: 'words_to_someone_else' };
const CLICK_KINDS = { click: 'click_request', number: 'number_of_clicks_request', no_end: 'keep_clicking_request', go_on: 'continue_request', stop: 'stop_request', remark: 'words_to_someone_else' };
const aboutClicks = ({ kind, times }) =>
  `<tool_call>\n{"name": "request", "arguments": {"kind": "${CLICK_KINDS[kind] ?? kind}"${times ? `, "times": ${times}` : ''}}}\n</tool_call>`;
const aboutStop = ({ kind, whom = 'the person filling out the form', wants = 'something' }) =>
  ` ${whom}. The speaker wants ${wants}.\n<tool_call>\n{"name": "request", "arguments": {"kind": "${STOP_KINDS[kind]}"}}\n</tool_call>`;

// The answer to "should the clicking stop now?".
const aboutHalt = ({ kind, whom = 'the person clicking the squares' }) =>
  ` ${whom}. The speaker wants something.\n<tool_call>\n{"name": "request", "arguments": {"kind": "${kind === 'stop' ? 'stop_request' : 'click_request'}"}}\n</tool_call>`;

// The answer to the question about a name or a city beside a size: the words, what it is for the speaker, then the kind.
const aboutEntry = ({ value = 'Seattle', kind = 'only_mentioned' }) =>
  `A size and ${value}." "${value}" is a word.\n<tool_call>\n{"name": "entry", "arguments": {"kind": "${kind}"}}\n</tool_call>`;

// The answer's first tokens as vLLM returns them: only what the form allows has a chance.
function surely(kind, lead) {
  const starts = { for_the_form: 'for', stop: 'stop', not_for_the_form: 'not' };
  const tokens = Object.entries(starts).map(([name, token]) => ({ token, logprob: name === kind ? 0 : -lead }));
  return { content: [{ token: '<tool_call>', logprob: 0, top_logprobs: [{ token: '<tool_call>', logprob: 0 }] }, { ...tokens[0], top_logprobs: tokens }] };
}

// Unless a test says more, the model takes the words for the form but isn't sure of it, so the other question decides.
const belongs = (heard) => (heard?.kind ? heard : { kind: 'for_the_form', lead: 1, ...heard });

async function onCanvas(page, x, y) {
  const box = await page.locator('#screen').boundingBox();
  return [box.x + (box.width * x) / 640, box.y + (box.height * y) / 480];
}

async function blueSquare(page) {
  const [x, y] = await findBlue(page, await page.evaluate(() => document.getElementById('screen').toDataURL('image/png')));
  return onCanvas(page, 0.64 * x, 0.48 * y);
}

// The middle of a square that is not blue.
async function otherSquare(page) {
  const [x, y] = await page.evaluate(() => {
    const canvas = document.getElementById('screen');
    const { data } = canvas.getContext('2d').getImageData(0, 0, 640, 480);
    const isRed = (x, y) => data[4 * (640 * y + x)] === 215 && data[4 * (640 * y + x) + 1] === 40;
    for (let y = 0; y < 480; y += 4) for (let x = 0; x < 640; x += 4) if (isRed(x, y)) return [x + 40, y + 40];
  });
  return onCanvas(page, x, y);
}

// The answer of the second question about the same words, which says the same in its own form.
function spacedJson(value) {
  const lines = JSON.stringify(value, null, 1).split('\n').map((line) => line.trimStart());
  let out = '';
  for (let i = 0; i < lines.length; i += 1) {
    out += lines[i];
    if (i + 1 < lines.length && lines[i].endsWith(',')) out += ' ';
  }
  return out;
}

function heardAgain(lines) {
  const values = (lines ?? 'send: no').split('\n').map((line) => line.split(': ')).filter(([, value]) => value !== '-');
  const call = { name: 'write_tshirt_order', arguments: Object.fromEntries(values.map(([name, value]) => [name === 'unclear' ? 'name or city' : name, value])) };
  return `So," they say.\n<tool_call>\n${spacedJson(call)}\n</tool_call>`;
}

async function open(t, { speech = true, answers = 100, refusal = null, silent = false, misses = [], waits = [], request = { kind: 'unclear' }, sentence = {}, second = 'nothing', halt = { kind: 'go_on' }, change = { field: 'nothing' }, entry = {}, wish = { kind: 'send' }, heard = {}, recall = {}, transcript = '', late = 0, missesAfter = Infinity, spoken = [[20, 40]], lag = 10, more = [], closes = false, clock = silent, keyboard = false, pace = null, device = {}, middleRow = false, edit = null, capabilities = { tool_mode: 'declared', supports_image_input: true } } = {}) {
  const page = await browser.newPage(device);
  const errors = [];
  page.on('pageerror', ({ message }) => errors.push(message));
  t.after(async () => {
    await page.close();
    assert.deepEqual(errors, [], 'the page threw nothing');
  });
  const fake = { page, audio: 0, questions: [], nicknames: [], halts: [], changes: [], entries: [], sends: [], ends: [], belongs: [], recalls: [], hearings: [], seconds: [], held: [], answerLate: () => fake.held.splice(0).forEach((answer) => answer()), notes: [], results: [], types: [], url: null, call: null, socket: null, sockets: [] };
  let screenshot = null;
  let responses = 0;
  const counts = { request: 0, change: 0, entry: 0, sentence: 0 };

  fake.call = async () => {
    const id = `call_${++responses}`;
    const missed = misses.includes(responses) || (fake.sockets.length === 1 && fake.audio > missesAfter);
    const item = { type: 'function_call', name: 'click', call_id: id, arguments: JSON.stringify({ coordinate: missed ? [0, 0] : await findBlue(page, screenshot) }) };
    if (waits.includes(responses)) Object.assign(item, { name: 'wait', arguments: '{}' });
    fake.socket.send(JSON.stringify({ type: 'response.output_item.done', item }));
  };
  const respond = async () => {
    const send = (event) => fake.socket.send(JSON.stringify(event));
    send({ type: 'response.created', response: {} });
    if (responses >= answers) return;
    await fake.call();
    send({ type: 'response.done', response: { status: 'completed' } });
  };

  await page.route('**/v1/chat/completions', async (route) => {
    const body = route.request().postDataJSON();
    const { content: system } = body.messages[0];
    const { messages } = body;
    if (messages[0].content.at?.(-1).text === 'Transcribe the audio into text.') {
      fake.hearings.push(messages);
      return route.fulfill({ headers: { 'Access-Control-Allow-Origin': origin }, json: { choices: [{ message: { content: transcript?.call ? transcript() : transcript } }] } });
    }
    if (system.includes('clicks coloured squares (red, blue, green and yellow) on a screen for the speaker, again')) {
      fake.halts.push(body);
      return route.fulfill({ headers: { 'Access-Control-Allow-Origin': origin }, json: { choices: [{ message: { content: aboutHalt(halt) } }] } });
    }
    if (system.includes('只回答一个词')) {
      fake.nicknames.push(body);
      return route.fulfill({ headers: { 'Access-Control-Allow-Origin': origin }, json: { choices: [{ message: { content: second } }] } });
    }
    const about = ['"finished"', '"not_send"', '"name": "change"', '"name": "sentence"', 'Write down only what the user has just said', '"name": "heard"', '"name": "write_tshirt_order"', '"name": "entry"'].findIndex((mark) => system.includes(mark));
    const [name, asked, answers] = [['request', fake.ends, { kind: recall.isFinished ? 'finished' : 'not_send' }], ['request', fake.sends, wish], ['change', fake.changes, change], ['sentence', fake.questions, sentence], ['recall', fake.recalls, recall], ['heard', fake.belongs, belongs(Array.isArray(heard) ? heard[fake.belongs.length] : heard)], ['again', fake.seconds, recall.again ?? {}], ['entry', fake.entries, entry]][about] ?? ['request', fake.questions, request];
    asked.push({ url: route.request().url(), body });
    counts[name] += ![fake.sends, fake.ends].includes(asked);
    if (!request || (asked === fake.ends && recall.isSlow)) return;
    const { held, lead = 9, ...answer } = Array.isArray(answers) ? answers[counts[name] - 1] ?? {} : answers;
    if (held || (asked === fake.questions && asked.length <= late)) await new Promise((resolve) => fake.held.push(resolve));
    const isAfterReply = body.messages.filter(({ role }) => role === 'user').length > 1;
    const lines = recall.byLength?.[recall.of({ body })] ?? ((isAfterReply && recall.together) || recall.said);
    const isAboutClicks = system.includes('number_of_clicks_request');
    const isAboutStop = system.includes('words_to_someone_else');
    const content = isAboutClicks ? aboutClicks(answer) : isAboutStop ? aboutStop(answer) : asked === fake.entries ? aboutEntry(answer) : asked === fake.belongs ? `${answer.kind}"}}\n</tool_call>` : asked === fake.recalls ? lines : asked === fake.seconds ? heardAgain(answer.said ?? lines) : `<tool_call>\n${JSON.stringify({ name, arguments: answer })}\n</tool_call>`;
    const headers = { 'Access-Control-Allow-Origin': origin };
    const status = answer.status ?? request.status;
    const reply = status ? { status, headers } : { headers, json: { choices: [{ message: { content }, ...(asked === fake.belongs && { logprobs: surely(answer.kind, lead) }) }] } };
    await route.fulfill(reply).catch(() => {});
  });
  await page.routeWebSocket((url) => url.pathname.includes('/v1/realtime'), (socket) => {
    fake.socket = socket;
    const heard = { socket, audio: [], closed: false };
    fake.sockets.push(heard);
    fake.url = new URL(socket.url());
    socket.onMessage(async (data) => {
      const event = JSON.parse(data);
      const send = (reply) => socket.send(JSON.stringify(reply));
      fake.types.push(event.type);
      if (event.type === 'session.update') {
        fake.session = event.session;
        if (!silent) send(refusal ?? { type: 'session.created', session: { capabilities } });
      } else if (event.type === 'input_audio_buffer.append') {
        assert.equal(Buffer.from(event.audio, 'base64').length, 1024);
        fake.loudest = Math.max(fake.loudest ?? 0, ...new Int16Array(new Uint8Array(Buffer.from(event.audio, 'base64')).buffer));
        fake.audio += 1;
        heard.audio.push(event.audio);
        const turns = heard === fake.sockets[0] ? spoken : [[20, 40], ...more];
        const at = heard.audio.length;
        const start = heard === fake.sockets[0] || at > 40 ? 32 * (at - lag) : 0;
        if (speech && turns.some(([from]) => from === at)) send({ type: 'input_audio_buffer.speech_started', audio_start_ms: start });
        if (speech && turns.some(([, to]) => to === at)) {
          send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * at });
          await respond();
        }
      } else if (event.type === 'conversation.item.create') {
        if (event.item.type === 'message') {
          screenshot = event.item.content[0].image_url;
          fake.notes.push(event.item.content[1]?.text);
        } else fake.results.push(event.item.output);
        send({ type: 'conversation.item.created', item: event.item });
      } else if (event.type === 'response.create') await respond();
      else if (event.type === 'session.close') {
        fake.closed = heard.closed = true;
        if (closes) send({ type: 'session.closed' });
      }
    });
  });
  await page.addInitScript(() => {
    const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    navigator.mediaDevices.getUserMedia = async (options) => (window.microphone = await getUserMedia(options));
    window.WebSocket = class extends WebSocket {
      constructor(url) {
        super(url);
        window.socket = this;
      }
    };
  });
  if (edit) {
    await page.route((url) => ['/screen.mjs', '/live.mjs', '/form.mjs'].some((end) => url.pathname.endsWith(end)), async (route) => {
      const response = await route.fetch();
      await route.fulfill({ response, body: edit(await response.text()) });
    });
  }
  if (middleRow) await page.addInitScript(() => (Math.random = () => 0.5));
  if (clock) await page.clock.install();
  await page.goto(origin);
  if (pace) await page.getByLabel('How soon it begins').selectOption(pace);
  const start = page.getByRole('button', { name: 'Start' });
  await (keyboard ? start.press('Enter') : start.click());
  return fake;
}

const soundAfter = (heard, stopped) => heard.audio.slice(stopped - 12).slice(-32);
const recording = ({ body }) => Buffer.from(body.messages[1].content.at(-1).input_audio.data, 'base64').subarray(44);
const sound = (chunks) => Buffer.concat(chunks.map((audio) => Buffer.from(audio, 'base64')));
const log = (page, text) => page.locator('#log li', { hasText: text });

async function savedTrace(page) {
  const [download] = await Promise.all([page.waitForEvent('download'), page.getByRole('button', { name: 'Save trace' }).click()]);
  return JSON.parse(fs.readFileSync(await download.path(), 'utf8'));
}

test('follows the blue square three times, then Stop blocks a late click', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { answers: 3 });
  const { page } = fake;
  await log(page, 'blue square').nth(2).waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  assert.equal(fake.url.pathname, '/v1/realtime');
  assert.equal(fake.url.searchParams.get('duplex'), '1');
  assert.equal(fake.url.searchParams.get('autostart'), '0');
  assert.equal(fake.session.tools[0].name, 'click');
  assert.equal(fake.session.sample_rate_hz, 16000);
  assert.ok(fake.loudest > 1000, 'the fake microphone was heard');

  await page.keyboard.press('Escape');
  await fake.call();
  await log(page, 'the session had stopped').waitFor();
  assert.equal(await page.evaluate(() => window.microphone.getAudioTracks()[0].readyState), 'ended');
  assert.equal(fake.closed, true);

  const trace = await savedTrace(page);
  const clicks = trace.filter((row) => row.kind === 'click');
  assert.deepEqual(clicks.map((row) => row.outcome), ['hit', 'hit', 'hit', 'after_stop']);
  assert.deepEqual(clicks.slice(0, 3).map((row) => row.layout), [0, 1, 2]);
  assert.ok(clicks.slice(0, 3).every((row) => row.since_change_ms > 0));
  assert.deepEqual(fake.results.slice(-1), ['You clicked the blue square. Since the user last spoke you have clicked 3 squares: 3 blue.']);
  assert.ok(!JSON.stringify(trace).includes('base64'), 'the trace holds no media');
});

test('a click by the user moves the squares and shows them to the model', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const screenshots = () => fake.types.filter((type) => type === 'conversation.item.create').length;
  assert.equal(screenshots(), 1);
  await page.mouse.click(...(await blueSquare(page)));
  await log(page, 'You clicked the blue square').waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  await page.waitForTimeout(100);
  assert.equal(screenshots(), 2);
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('status').filter({ hasText: 'Stopped' }).waitFor();
  await page.waitForTimeout(100);
  assert.equal(fake.closed, true);
});

const POINTS = { heard: 'This one, please.', wish: 'clicks_on_pointed_square' };
const pointedColour = (text) => {
  const from = text.indexOf('at the ');
  if (from === -1) return '';
  const rest = text.slice(from + 7);
  const to = rest.indexOf(' square');
  return to === -1 ? '' : rest.slice(0, to);
};
const youPointed = async (page) => (await log(page, 'You pointed').allTextContents()).map(pointedColour);

test('words that point mean the square under the mouse', { timeout: 30_000 }, async (t) => {
  const { page, notes, questions } = await open(t, { spoken: [[40, 60]], answers: 2, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await log(page, 'Model clicked the blue square').nth(1).waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
  assert.ok(notes.every((text) => text === undefined), 'the model is told nothing about the mouse');
  const { content } = questions.find(({ body }) => body.messages[0].content.includes('"sentence"')).body.messages[1];
  assert.equal(content[0].text, 'There was no earlier request.\nWhat the user says now: ');
  await page.keyboard.press('Escape');
  const pointed = (await savedTrace(page)).filter((row) => row.kind === 'pointed');
  assert.deepEqual(pointed.map(({ at_ms, ...row }) => row), [{ kind: 'pointed', colour: 'blue' }], 'the trace holds no positions');
});

test('a square that was pointed at just before a long sentence, or a sentence with a pause, still counts at its end', { timeout: 30_000 }, async (t) => {
  for (const spoken of [[[60, 230]], [[60, 110], [160, 240]]]) {
    const { page } = await open(t, { spoken, answers: 1, middleRow: true, sentence: spoken.length > 1 ? [{}, POINTS] : POINTS });
    await page.getByText('Listening').waitFor();
    await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
    await page.waitForTimeout(500);
    await page.mouse.move(1, 1);
    await log(page, 'You pointed at the red square').waitFor();
    await page.close();
  }
});

test('a click of the model on another square than the one under the mouse is not applied', { timeout: 30_000 }, async (t) => {
  const { page, results } = await open(t, { spoken: [[60, 80]], answers: 1, middleRow: true, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
  await log(page, 'Model click not applied, you meant the red square').waitFor();
  assert.deepEqual(results, ['Not applied: the user means the red square.']);
  assert.deepEqual(await youPointed(page), ['red']);
});

test('a mouse on a square changes nothing when the words name another one', { timeout: 30_000 }, async (t) => {
  const sentence = { heard: 'The blue one, please.', wish: 'named_square' };
  const { page } = await open(t, { spoken: [[60, 80]], answers: 1, middleRow: true, sentence });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), []);
});

test('words that point count also when the model takes them for a remark, but "it" only in the first request', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, {
    spoken: [[40, 60], [170, 190]],
    request: { kind: 'number', times: 1 },
    sentence: [
      { heard: { text: 'Tap it, please.', correctedWish: 'clicks_on_pointed_square' }, wish: 'something_else' },
      { heard: 'Tap it, please.', wish: 'something_else' },
    ],
  });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  await page.mouse.move(...(await otherSquare(page)), { steps: 10 });
  await log(page, 'Model clicked the blue square').nth(1).waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
});

test('a nickname means the square under the mouse once the model has looked at the words again', { timeout: 60_000 }, async (t) => {
  const once = { kind: 'number', times: 1 };
  for (const [request, second, pointed, asked] of [[once, 'this', ['red'], 1], [{ kind: 'click' }, 'this', ['red'], 1], [once, 'colour', [], 1], [once, null, [], 1], [{ kind: 'stop' }, 'this', [], 0]]) {
    const { page, nicknames } = await open(t, {
      spoken: [[60, 80]],
      answers: 1,
      middleRow: true,
      request,
      sentence: { heard: { text: 'One click for this hedgehog.', candidates: { this: 'clicks_on_pointed_square' } }, wish: 'named_square' },
      second,
    });
    await page.getByText('Listening').waitFor();
    await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
    if (request.kind !== 'stop') await log(page, pointed.length ? 'Model click not applied, you meant the red square' : 'Model clicked the blue square').waitFor();
    else await page.waitForTimeout(1500);
    assert.deepEqual(await youPointed(page), pointed);
    assert.deepEqual(nicknames.map(({ messages }) => messages[1].content[0].text), Array(asked).fill('One click for this hedgehog.'), `${request.kind}, ${second}`);
    await page.close();
  }
});

test('"the same again" means the last square, wherever the mouse is', { timeout: 30_000 }, async (t) => {
  const { page, results } = await open(t, {
    spoken: [[20, 40], [150, 170]],
    answers: 3,
    request: [{ kind: 'number', times: 1 }, { kind: 'unclear' }],
    sentence: { heard: 'Do that again.', wish: 'same_square_again' },
  });
  await log(page, 'Model clicked the blue square').waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  const { x, y, width, height } = await page.locator('#screen').boundingBox();
  await page.mouse.move(x + width / 2, y + height / 2);
  const other = await otherSquare(page);
  await page.mouse.move(...other, { steps: 10 });
  await log(page, 'Model clicked the blue square').nth(1).waitFor();
  assert.deepEqual(await youPointed(page), []);
  assert.equal(results.length, 2);
});

test('"the same again" means the last square also when the last request had no number', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, {
    spoken: [[20, 40], [110, 130], [200, 220]],
    request: [{ kind: 'no_end' }, { kind: 'stop' }, { kind: 'unclear' }],
    sentence: { heard: 'Do that again.', wish: 'same_square_again' },
  });
  const { page, questions } = fake;
  await log(page, 'Model clicked the blue square').waitFor();
  while (questions.length < 2) await page.waitForTimeout(20);
  await page.waitForTimeout(1000);
  await page.mouse.move(...(await otherSquare(page)), { steps: 10 });
  const before = await log(page, 'Model clicked the blue square').count();
  await log(page, 'Model clicked the blue square').nth(before + 1).waitFor();
  assert.deepEqual(await youPointed(page), []);
  const texts = questions.map(({ body }) => body.messages[1].content[0].text ?? '');
  assert.ok(texts.some((text) => text.startsWith('The last request, already done: clicks on the blue square.')));
});

test('a click waits for the answer about the square only while the mouse is on one', { timeout: 30_000 }, async (t) => {
  for (const pointing of [true, false]) {
    const fake = await open(t, { spoken: [[60, 80]], answers: 1, late: 1, middleRow: true, sentence: POINTS, request: { kind: 'number', times: 1 } });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    if (pointing) await page.mouse.move(...(await onCanvas(page, 400, 240)), { steps: 10 });
    while (!fake.held.length) await page.waitForTimeout(20);
    await page.waitForTimeout(1000);
    assert.equal(await log(page, 'Model clicked').count(), pointing ? 0 : 1);
    assert.equal(fake.questions.length, pointing ? 2 : 1);
    fake.answerLate();
    await log(page, 'Model clicked the blue square').waitFor();
  }
});

test('a server that refuses the questions leaves the square to the model', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 1, middleRow: true, sentence: POINTS, request: { status: 403 } });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), []);
});

test('"this one now, same thing" repeats the number on the square under the mouse', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, {
    spoken: [[20, 40], [150, 170]],
    request: [{ kind: 'number', times: 2 }, { kind: 'unclear' }],
    sentence: { heard: 'This one now, same thing.', wish: 'same_on_new_square' },
  });
  await log(page, 'Model clicked the blue square').nth(1).waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  await page.mouse.move(...(await otherSquare(page)), { steps: 10 });
  await log(page, 'You pointed at the red square').waitFor();
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const [, , { asks, times, colour }] = (await savedTrace(page)).filter(({ kind }) => kind === 'request');
  assert.deepEqual({ asks, times, colour }, { asks: 'repeat', times: 2, colour: 'red' });
});

test('a model that only waits hears the words again, with the square under the mouse', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[60, 80]], waits: [1], answers: 2, sentence: POINTS });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await log(page, 'Model clicked the blue square').waitFor();
  assert.equal(fake.sockets.length, 2);
  assert.deepEqual(fake.notes.filter(Boolean), ['In what I say next I mean the blue square.']);
});

test('without a mouse and an earlier request the page asks nothing about the square', { timeout: 30_000 }, async (t) => {
  const { page, questions } = await open(t, { answers: 2, sentence: POINTS });
  await log(page, 'Model clicked the blue square').nth(1).waitFor();
  assert.equal(questions.length, 1);
  assert.deepEqual(await youPointed(page), []);
});

test('a mouse that only passes when the words end does not hold up the first click', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[60, 80]], answers: 1, request: null, middleRow: true });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const [x, y] = await onCanvas(page, 240, 240);
  await page.mouse.move(x, y - 100);
  while (fake.sockets[0].audio.length < 78) await page.waitForTimeout(5);
  await page.mouse.move(x, y, { steps: 3 });
  while (!fake.questions.length) await page.waitForTimeout(5);
  await page.mouse.move(1, 1);
  await log(page, 'Model clicked the blue square').waitFor({ timeout: 3000 });
});

test('a mouse that only crosses a square on its way out points at nothing', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 1, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await page.mouse.move(1, 1);
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), []);
});

test('on a phone a tap points at the square, also after it has moved', { timeout: 30_000 }, async (t) => {
  const device = { hasTouch: true, viewport: { width: 390, height: 844 } };
  const { page } = await open(t, { spoken: [[60, 80]], answers: 1, sentence: POINTS, device });
  await page.getByText('Listening').waitFor();
  await page.touchscreen.tap(...(await blueSquare(page)));
  await log(page, 'You clicked the blue square').waitFor();
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
});

test('a tap just after the words still says which square', { timeout: 30_000 }, async (t) => {
  const device = { hasTouch: true, viewport: { width: 390, height: 844 } };
  const fake = await open(t, { spoken: [[60, 80]], answers: 0, sentence: POINTS, device });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const blue = await blueSquare(page);
  while (!fake.questions.length) await page.waitForTimeout(5);
  await page.touchscreen.tap(...blue);
  await log(page, 'You pointed at the blue square').waitFor();
});

test('a tap just after the words also holds back the first click until the page knows', { timeout: 30_000 }, async (t) => {
  const device = { hasTouch: true, viewport: { width: 390, height: 844 } };
  const fake = await open(t, { spoken: [[60, 80]], answers: 0, late: 9, middleRow: true, sentence: POINTS, device });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const red = await onCanvas(page, 240, 240 + 44 + 12);
  while (!fake.questions.length) await page.waitForTimeout(5);
  await page.touchscreen.tap(...red);
  while (fake.questions.length < 2) await page.waitForTimeout(5);
  await fake.call();
  await page.waitForTimeout(300);
  assert.equal(await log(page, 'Model click').count(), 0);
  fake.answerLate();
  await log(page, 'Model click not applied, you meant the red square').waitFor();
});

test('a click for new words does not get through when the question about the old ones ends', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[60, 80], [150, 170]], answers: 2, request: null, middleRow: true });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 10 });
  while (fake.questions.length < 4) await page.waitForTimeout(20);
  await page.waitForTimeout(1000);
  assert.equal(await log(page, 'Model clicked').count(), 0);
});

test('Stop writes down a click that still waited', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[60, 80]], answers: 1, request: null, middleRow: true });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 400, 240)), { steps: 10 });
  while (fake.questions.length < 2) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await page.keyboard.press('Escape');
  assert.deepEqual((await savedTrace(page)).filter(({ kind }) => kind === 'click').map(({ outcome }) => outcome), ['after_stop']);
});

test('on a phone a tap also points while the squares are about to move', { timeout: 30_000 }, async (t) => {
  const device = { hasTouch: true, viewport: { width: 390, height: 844 } };
  const { page } = await open(t, { spoken: [[80, 100]], answers: 1, middleRow: true, sentence: POINTS, device });
  await page.getByText('Listening').waitFor();
  await page.touchscreen.tap(...(await onCanvas(page, 240, 240)));
  await page.touchscreen.tap(...(await onCanvas(page, 400, 240)));
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
  assert.equal(await log(page, 'You clicked').count(), 1);
});

const PHONE = { hasTouch: true, isMobile: true, viewport: { width: 390, height: 664 } };

async function touch(page, ...steps) {
  const session = await page.context().newCDPSession(page);
  for (const [type, ...at] of steps) {
    if (type === 'wait') await page.waitForTimeout(at[0]);
    else {
      const touchPoints = at.map(([x, y], id) => ({ x, y, id }));
      await session.send('Input.dispatchTouchEvent', { type, touchPoints });
      await page.waitForTimeout(16);
    }
  }
}

test('on a phone a finger that scrolls or zooms the page neither clicks nor points', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[90, 110]], answers: 1, sentence: POINTS, device: PHONE });
  await page.getByText('Listening').waitFor();
  let [x, y] = await blueSquare(page);
  const up = Array.from({ length: 8 }, (_, step) => ['touchMove', [x, y - 15 * step]]);
  await touch(page, ['touchStart', [x, y]], ...up, ['touchEnd']);
  await page.waitForFunction(() => scrollY > 20);
  [x, y] = await blueSquare(page);
  const apart = Array.from({ length: 8 }, (_, step) => ['touchMove', [x - 5 * step, y], [x + 60 + 5 * step, y]]);
  await touch(page, ['touchStart', [x, y]], ['touchStart', [x, y], [x + 60, y]], ...apart, ['touchEnd']);
  await log(page, 'Model clicked the blue square').waitFor();
  assert.equal(await log(page, 'You clicked').count(), 0);
  assert.deepEqual(await youPointed(page), []);
});

test('on a phone a finger that stays on a square points at it before it is lifted', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 0, sentence: POINTS, device: PHONE });
  await page.getByText('Listening').waitFor();
  await touch(page, ['touchStart', await blueSquare(page)]);
  await log(page, 'You pointed at the blue square').waitFor();
  assert.equal(await log(page, 'You clicked').count(), 0);
});

test('a tap close beside a square points at it and does not click it', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 0, middleRow: true, sentence: POINTS, device: PHONE });
  await page.getByText('Listening').waitFor();
  await page.touchscreen.tap(...(await onCanvas(page, 400, 240 + 44 + 12)));
  await log(page, 'You pointed at the blue square').waitFor();
  assert.equal(await log(page, 'You clicked the').count(), 0);
});

for (const [when, early] of [['a tap just after the squares have moved', 0], ['a tap during which the squares move', 150]]) {
  test(`${when} is meant for the square that was there`, { timeout: 30_000 }, async (t) => {
    const { page } = await open(t, { spoken: [[100, 120]], answers: 0, middleRow: true, sentence: POINTS, device: PHONE });
    await page.getByText('Listening').waitFor();
    await page.touchscreen.tap(...(await onCanvas(page, 240, 240)));
    const old = await onCanvas(page, 400, 240);
    if (early) await page.waitForTimeout(800 - early);
    else await page.waitForFunction(() => document.getElementById('marker').hidden, null, { polling: 5 });
    await touch(page, ['touchStart', old], ['wait', 300], ['touchEnd']);
    await log(page, 'You pointed at the blue square').waitFor();
    assert.equal(await log(page, 'You clicked').count(), 1);
  });
}

test('the square where the button goes down is the one that is clicked and pointed at', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[70, 90]], answers: 0, middleRow: true, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await onCanvas(page, 240, 240)), { steps: 5 });
  await page.mouse.down();
  await page.mouse.move(...(await onCanvas(page, 400, 240)));
  await page.mouse.up();
  await page.mouse.move(1, 1);
  await log(page, 'You clicked the red square').waitFor();
  await log(page, 'You pointed at the red square').waitFor();
  await page.evaluate(() => document.getElementById('screen').click());
  assert.equal(await log(page, 'click').count(), 1, 'a click that nobody pressed does nothing');
});

test('a click on white close to a square does not keep the mouse from pointing at that square', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 0, middleRow: true, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.click(...(await onCanvas(page, 400 + 78, 240)));
  await page.mouse.move(...(await onCanvas(page, 400 + 60, 240)));
  await log(page, 'You pointed at the blue square').waitFor();
  assert.equal(await log(page, 'You clicked, but no square was there').count(), 1);
});

test('the right mouse button does not click', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { speech: false, answers: 0 });
  await page.getByText('Listening').waitFor();
  await page.mouse.click(...(await blueSquare(page)), { button: 'right' });
  await page.waitForTimeout(100);
  assert.equal(await log(page, 'You clicked').count(), 0);
});

test('one movement from elsewhere on the page onto a square is enough', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { spoken: [[60, 80]], answers: 0, sentence: POINTS });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)));
  await log(page, 'You pointed at the blue square').waitFor();
});

test('a square that is still under the mouse after a small scroll is still pointed at', { timeout: 30_000 }, async (t) => {
  const device = { viewport: { width: 1000, height: 400 } };
  const { page } = await open(t, { spoken: [[320, 340]], answers: 0, middleRow: true, sentence: POINTS, device });
  await page.getByText('Listening').waitFor();
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await page.waitForTimeout(500);
  await page.evaluate(() => scrollBy(0, 10));
  await page.getByText('Hearing you').waitFor();
  await log(page, 'You pointed at the blue square').waitFor();
});

// The words point, but the page only asks about the kind of request, because the mouse points at nothing.
async function pointsAtNothing({ page, questions }, requests = 1) {
  while (questions.length < requests) await page.waitForTimeout(20);
  await page.waitForTimeout(600);
  assert.equal(questions.length, requests);
  assert.deepEqual(await youPointed(page), []);
}
const isUnder = async (page, x, y) => (await blueSquare(page)).every((at, axis) => Math.abs(at - [x, y][axis]) < 10);

test('a mouse that was already on a square when the page opened does not point at it', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[60, 80]], answers: 0, sentence: POINTS, keyboard: true });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const [x, y] = await blueSquare(page);
  await page.mouse.move(x, y);
  await page.mouse.move(x + 3, y);
  await pointsAtNothing(fake);
});

test('a square that lands under a resting mouse was not pointed at', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[20, 40], [120, 140]], answers: 1, middleRow: true, sentence: POINTS });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const [x, y] = await onCanvas(page, 80, 80);
  await page.mouse.move(x, y, { steps: 10 });
  await page.evaluate(() => {
    const next = [0];
    Math.random = () => next.shift() ?? 0.5;
  });
  await log(page, 'Model clicked the blue square').waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  assert.ok(await isUnder(page, x, y), 'blue is under the mouse now');
  await page.mouse.move(x + 3, y);
  await pointsAtNothing(fake, 2);
});

test('a square that is scrolled under a resting mouse was not pointed at', { timeout: 30_000 }, async (t) => {
  const device = { viewport: { width: 1000, height: 400 } };
  const fake = await open(t, { spoken: [[80, 100]], answers: 0, middleRow: true, sentence: POINTS, device });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const [x, y] = await onCanvas(page, 400, 80);
  await page.mouse.move(x, y, { steps: 10 });
  await page.evaluate((by) => scrollBy(0, by), (await onCanvas(page, 400, 240))[1] - y);
  assert.ok(await isUnder(page, x, y), 'blue is under the mouse now');
  await page.mouse.move(x + 3, y);
  await pointsAtNothing(fake);
});

test('a square that comes under a resting mouse when the window changes was not pointed at', { timeout: 30_000 }, async (t) => {
  const [wide, narrow] = [{ width: 1100, height: 900 }, { width: 300, height: 900 }];
  const fake = await open(t, { spoken: [[80, 100]], answers: 0, middleRow: true, sentence: POINTS, device: { viewport: narrow } });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const [x, y] = await blueSquare(page);
  await page.setViewportSize(wide);
  assert.ok(!(await isUnder(page, x, y)));
  await page.mouse.move(x, y, { steps: 10 });
  await page.waitForTimeout(500);
  await page.setViewportSize(narrow);
  assert.ok(await isUnder(page, x, y), 'blue is under the mouse now');
  await page.mouse.move(x + 3, y);
  await pointsAtNothing(fake);
});

test('a click before the session opens does not cost the model its first picture', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false, silent: true, clock: false });
  const { page } = fake;
  await page.waitForFunction(() => window.socket?.readyState === WebSocket.OPEN);
  const screenshots = () => fake.types.filter((type) => type === 'conversation.item.create').length;
  await page.mouse.click(...(await blueSquare(page)));
  await log(page, 'You clicked the blue square').waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  await page.waitForTimeout(100);
  assert.equal(screenshots(), 0);
  fake.socket.send(JSON.stringify({ type: 'session.created', session: { capabilities: { tool_mode: 'declared', supports_image_input: true } } }));
  await page.getByText('Listening').waitFor();
  await page.waitForTimeout(100);
  assert.equal(screenshots(), 1);
});

test('a new session starts clean and ignores the one before', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  const box = await page.locator('#screen').boundingBox();
  await page.mouse.click(box.x + box.width / 4, box.y + box.height / 3);
  await log(page, 'no square was there').waitFor();
  assert.equal(await page.locator('#marker').isVisible(), true);
  const before = fake.socket;
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const late = { type: 'function_call', name: 'click', call_id: 'late', arguments: '{"coordinate": [500, 500]}' };
  before.send(JSON.stringify({ type: 'response.output_item.done', item: late }));
  await page.waitForTimeout(100);
  assert.equal(await page.locator('#marker').isVisible(), false);
  assert.equal(await page.locator('#log li').count(), 0);
});

test('two equal misses open a new conversation that hears the last request and the latest sound', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { misses: [2, 3], closes: true });
  const { page } = fake;
  await log(page, 'blue square').nth(1).waitFor();
  assert.equal(fake.sockets.length, 2);
  const [first, second] = fake.sockets;
  assert.equal(first.closed, true);
  assert.deepEqual(second.audio.slice(0, 18), first.audio.slice(10, 28));
  const live = soundAfter(first, 40);
  assert.deepEqual(second.audio.slice(40, 40 + live.length), live);
  const late = { type: 'function_call', name: 'click', call_id: 'late', arguments: '{"coordinate": [0, 0]}' };
  const misses = await log(page, 'no square was there').count();
  first.socket.send(JSON.stringify({ type: 'response.output_item.done', item: late }));
  await page.waitForTimeout(100);
  assert.equal(await log(page, 'no square was there').count(), misses);
  const counts = fake.results.filter((result) => result.startsWith('You clicked')).map((result) => result.split(': ').at(-1));
  assert.deepEqual(counts.slice(0, 2), ['1 blue.', '2 blue.']);
  await page.getByRole('button', { name: 'Stop' }).click();
  const restarts = (await savedTrace(page)).filter((row) => row.kind === 'restart');
  assert.equal(restarts.length, 1);
});

for (const [name, spoken, expected] of [
  ['only the last request', [[20, 40], [130, 150]], [[120, 138]]],
  ['a request with a short pause in it as one', [[20, 40], [80, 100]], [[10, 28], [70, 88]]],
]) {
  test(`the new conversation hears ${name}`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { spoken, missesAfter: spoken[1][1] });
    const { page } = fake;
    while (fake.sockets.length < 2 || fake.sockets[1].audio.length < 100) await page.waitForTimeout(20);
    const [first, second] = fake.sockets;
    const said = expected.flatMap(([from, to]) => first.audio.slice(from, to));
    assert.deepEqual(second.audio.slice(0, said.length), said);
    const live = soundAfter(first, spoken[1][1]);
    assert.deepEqual(second.audio.slice(said.length + 22, said.length + 22 + live.length), live);
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.waitForTimeout(100);
  });
}

test('words added right after a new conversation belong to the same request', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { misses: [2, 3], more: [[100, 120]] });
  while (fake.questions.length < 2) await fake.page.waitForTimeout(20);
  const [first, second] = fake.sockets;
  assert.deepEqual(recording(fake.questions[1]), sound([...first.audio.slice(10, 28), ...second.audio.slice(90, 108)]));
  await fake.page.getByRole('button', { name: 'Stop' }).click();
  await fake.page.waitForTimeout(100);
});

test('a second new conversation hears the same request, not the replay of it', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { misses: [2, 3, 5, 6] });
  while (fake.sockets.length < 3 || fake.sockets[2].audio.length < 80) await fake.page.waitForTimeout(20);
  const [first, second, third] = fake.sockets;
  assert.deepEqual(third.audio.slice(0, 18), first.audio.slice(10, 28));
  assert.deepEqual(third.audio.slice(40, 72), second.audio.slice(-32));
  await fake.page.getByRole('button', { name: 'Stop' }).click();
  await fake.page.waitForTimeout(100);
});

test('the new conversation opens although the old one never confirms its end', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { misses: [2, 3] });
  await log(fake.page, 'blue square').nth(1).waitFor();
  assert.equal(fake.sockets.length, 2);
  await fake.page.getByRole('button', { name: 'Stop' }).click();
  await fake.page.waitForTimeout(100);
});

test('a wait that nobody asked for goes on in a new conversation', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { waits: [4], request: { kind: 'no_end' }, closes: true });
  const { page } = fake;
  await log(page, 'blue square').nth(3).waitFor();
  const [first] = fake.sockets;
  assert.equal(fake.sockets.length, 2);
  const joinedNotes = fake.notes.filter(Boolean).join();
  assert.ok(joinedNotes.startsWith('This conversation goes on ') && joinedNotes.includes(' clicked 3 squares for it: 3 blue. That request still stands'));
  assert.equal(fake.questions.length, 1);
  const [{ url, body }] = fake.questions;
  assert.equal(url, 'http://localhost:8091/v1/chat/completions');
  assert.equal(body.model, 'Qwen/Qwen3-Omni-30B-A3B-Instruct');
  assert.deepEqual(recording({ body }), sound(first.audio.slice(10, 28)));
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  const [row] = trace.filter(({ kind }) => kind === 'request');
  assert.equal(row.asks, 'no_end');
  assert.ok(row.ms >= 0);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'restart').map(({ after }) => after), ['wait']);
});

test('a request that the model only waits at is sent once more', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { waits: [1], request: { kind: 'number', times: 3 }, late: 1, closes: false, spoken: [[40, 60]] });
  const { page } = fake;
  const state = (text) => page.getByRole('status').filter({ hasText: text }).waitFor();
  await state('Waiting for you to speak');
  assert.equal(fake.sockets.length, 1);
  fake.answerLate();
  await state('Working…');
  assert.equal(fake.sockets.length, 1, 'it says so before the new conversation is open');
  await log(page, 'blue square').nth(2).waitFor();
  await state('Waiting for you to speak');
  await page.getByRole('button', { name: 'Stop' }).click();
  const [first, second] = fake.sockets;
  assert.deepEqual(second.audio.slice(0, 18), first.audio.slice(30, 48));
  const rows = await savedTrace(page);
  assert.deepEqual(rows.filter(({ kind }) => kind === 'restart').map(({ after }) => after), ['passed_over']);
  assert.equal(rows.filter(({ kind, outcome }) => kind === 'click' && outcome === 'hit').length, 3);
  assert.equal(rows.filter(({ kind, replayed }) => kind === 'speech_stopped' && !replayed).length, 1);
});

test('without an answer about the kind of request the page still clicks, and a wait is final', { timeout: 30_000 }, async (t) => {
  for (const request of [null, { status: 500 }]) {
    const fake = await open(t, { waits: [3], request });
    await fake.page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
    await fake.page.waitForTimeout(300);
    assert.equal(await log(fake.page, 'clicked the blue square').count(), 2);
    assert.equal(await log(fake.page, 'could not ask what kind of request that was: the server answered 500').count(), request ? 1 : 0);
    assert.equal(fake.sockets.length, 1);
  }
});

test('an answer about an older recording, or after Stop, is dropped', { timeout: 30_000 }, async (t) => {
  const failed = [];
  const fake = await open(t, { request: [{ kind: 'stop', held: true }, { kind: 'stop' }, { kind: 'unclear' }], spoken: [[20, 40], [130, 150], [240, 260]], answers: 0 });
  const { page } = fake;
  page.on('requestfailed', (request) => failed.push(request.url()));
  while (fake.questions.length < 2) await page.waitForTimeout(20);
  fake.answerLate();
  while (fake.questions.length < 3) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const rows = (await savedTrace(page)).filter(({ kind }) => kind === 'request');
  assert.deepEqual(rows.map(({ asks }) => asks), ['stop', 'unclear']);
  assert.equal(failed.length, 1);
});

test('in the squares task a spoken stop shows the usual text', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { request: { kind: 'stop' } });
  await page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
});

test('Stop ends an open question', { timeout: 30_000 }, async (t) => {
  const failed = [];
  const { page, questions } = await open(t, { request: null });
  page.on('requestfailed', (request) => failed.push(request.url()));
  while (!questions.length) await page.waitForTimeout(20);
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.waitForTimeout(200);
  assert.equal(failed.length, 1);
  assert.equal((await savedTrace(page)).at(-1).kind, 'stopped');
});

test('the page counts to the number the user asked for', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { request: { kind: 'number', times: 3 } });
  await page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
  await page.waitForTimeout(1500);
  assert.equal(await log(page, 'clicked the blue square').count(), 3);
});

for (const [wish, question] of [['same_square_again', 'Waiting for you to speak'], ['not_sure', 'Do you want 2 more clicks on blue?']]) {
  test(`"the same again" after two clicks ends after two, heard as ${wish}`, { timeout: 30_000 }, async (t) => {
    const { page, questions } = await open(t, {
      request: [{ kind: 'number', times: 2 }, { kind: 'unclear' }],
      sentence: { heard: 'Do that again.', wish },
      spoken: [[20, 40], [150, 170]],
    });
    await log(page, 'clicked the blue square').nth(3).waitFor();
    await page.getByRole('status').filter({ hasText: question }).waitFor();
    await page.waitForTimeout(1500);
    assert.equal(await log(page, 'clicked the blue square').count(), 4);
    assert.equal(questions.length, 3);
    assert.deepEqual(recording(questions[1]), recording(questions[2]));
    await page.getByRole('button', { name: 'Stop' }).click();
    const [, , row] = (await savedTrace(page)).filter(({ kind }) => kind === 'request');
    assert.deepEqual([row.asks, row.times, row.colour], [wish === 'same_square_again' ? 'repeat' : 'maybe_repeat', 2, 'blue']);
  });
}

test('a new square that nobody named makes the page ask instead of clicking on', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, {
    request: [{ kind: 'number', times: 2 }, { kind: 'unclear' }],
    sentence: { heard: 'This one now, same thing.', wish: 'same_on_new_square' },
    spoken: [[20, 40], [150, 170]],
  });
  await page.getByRole('status').filter({ hasText: 'Which square do you mean?' }).waitFor();
  const clicked = await log(page, 'clicked the blue square').count();
  await page.waitForTimeout(1500);
  assert.equal(await log(page, 'clicked the blue square').count(), clicked);
  assert.ok(clicked <= 3);
  assert.equal(await page.getByRole('status').textContent(), 'Which square do you mean?');
  await page.getByRole('button', { name: 'Stop' }).click();
  const [, , row] = (await savedTrace(page)).filter(({ kind }) => kind === 'request');
  assert.deepEqual([row.asks, row.times, row.colour], ['which_square', 2, 'blue']);
});

test('the marker is drawn where the click was', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { silent: true, speech: false });
  const canvas = await page.locator('#screen').boundingBox();
  await page.mouse.click(canvas.x + 0.4 * canvas.width, canvas.y + 0.9 * canvas.height);
  const marker = await page.locator('#marker').boundingBox();
  assert.ok(Math.abs(marker.x + marker.width / 2 - canvas.x - 0.4 * canvas.width) < 2);
  assert.ok(Math.abs(marker.y + marker.height / 2 - canvas.y - 0.9 * canvas.height) < 2);
});

test('Stop between two conversations opens no new one', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { misses: [2, 3] });
  const { page } = fake;
  await log(page, 'no square was there').nth(1).waitFor();
  while (!fake.closed) await page.waitForTimeout(10);
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.waitForTimeout(1500);
  assert.equal(fake.sockets.length, 1);
  assert.equal(await page.getByRole('status').textContent(), 'Stopped');
});

for (const [name, press] of [
  ['double click', (button) => button.dblclick()],
  ['double Enter', async (button) => (await button.press('Enter'), await button.page().keyboard.press('Enter'))],
]) {
  test(`a ${name} on Start or Stop acts once`, { timeout: 30_000 }, async (t) => {
    const { page } = await open(t, { speech: false });
    await page.getByText('Listening').waitFor();
    await press(page.locator('#stop'));
    await page.waitForTimeout(300);
    assert.equal(await page.getByRole('status').textContent(), 'Stopped');
    await press(page.locator('#start'));
    await page.getByText('Listening').waitFor();
    await page.waitForTimeout(300);
    assert.equal(await page.getByRole('button', { name: 'Stop' }).isEnabled(), true);
  });
}

test('a session that opened keeps running after the time limit for opening', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { speech: false, clock: true });
  await page.getByText('Listening').waitFor();
  await page.clock.fastForward(30_000);
  await page.waitForTimeout(100);
  assert.equal(await page.getByRole('button', { name: 'Stop' }).isEnabled(), true);
});

test('an address without ws:// or http:// does not start a session', { timeout: 30_000 }, async (t) => {
  const page = await browser.newPage();
  t.after(() => page.close());
  await page.goto(origin);
  await page.locator('#server').fill('localhost:8091');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.waitForTimeout(100);
  assert.equal(await page.getByRole('status').textContent(), 'Ready');
  assert.equal(await page.locator('#server').evaluate((input) => !input.validity.valid && input.validity.customError), true);
});

test('leaving the page closes the session', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false });
  await fake.page.getByText('Listening').waitFor();
  await fake.page.evaluate(() => window.dispatchEvent(new Event('pagehide')));
  await fake.page.waitForTimeout(100);
  assert.equal(fake.closed, true);
});

test('Stop during the microphone prompt releases the microphone and never connects', { timeout: 30_000 }, async (t) => {
  const page = await browser.newPage();
  t.after(() => page.close());
  let connected = false;
  await page.routeWebSocket((url) => url.pathname.includes('/v1/realtime'), () => (connected = true));
  await page.addInitScript(() => {
    const getUserMedia = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
    const allowed = new Promise((resolve) => (window.allow = resolve));
    navigator.mediaDevices.getUserMedia = async (options) => {
      await allowed;
      return (window.microphone = await getUserMedia(options));
    };
  });
  await page.goto(origin);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.evaluate(() => window.allow());
  await page.waitForFunction(() => window.microphone?.getAudioTracks()[0].readyState === 'ended');
  assert.equal(connected, false);
});

for (const [name, options, act, message] of [
  ['a lost connection', {}, (fake) => fake.socket.close(), 'The server closed the connection.'],
  ['an expired session', {}, (fake) => fake.socket.send(JSON.stringify({ type: 'session.expired', reason: 'idle_ttl_expired' })), 'The server closed the session (idle_ttl_expired).'],
  ['an unplugged microphone', {}, ({ page }) => page.evaluate(() => window.microphone.getAudioTracks()[0].dispatchEvent(new Event('ended'))), 'The microphone was disconnected.'],
  ['a slow connection', {}, ({ page }) => page.evaluate(() => Object.defineProperty(window.socket, 'bufferedAmount', { value: 1e6 })), 'too slow for live audio'],
  ['a server that never answers', { silent: true }, ({ page }) => page.clock.fastForward(30_000), 'did not open a session. Is the server running?'],
  ['a model without tools', { capabilities: { tool_mode: 'none', supports_image_input: false } }, () => {}, 'This model cannot take both'],
  ['a busy server', { refusal: { type: 'error', error: { code: 'resource_exhausted', message: 'duplex_session_capacity_exhausted: limit=1' } } }, () => {}, 'busy with another session'],
  ['a server without duplex', { refusal: { type: 'error', code: 'unsupported', error: 'VAD realtime is not enabled' } }, () => {}, 'refused the session: VAD realtime is not enabled'],
]) {
  test(`${name} ends the session with a reason`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, options);
    if (options.silent) await fake.page.getByText('Connecting…').waitFor();
    else if (!options.refusal && !options.capabilities) await fake.page.getByText('Listening').waitFor();
    await act(fake);
    await fake.page.getByRole('status').filter({ hasText: message }).waitFor();
    assert.equal(await fake.page.getByRole('button', { name: 'Start' }).isEnabled(), true);
  });
}

for (const [name, told] of Object.entries({
  NotAllowedError: 'Allow the microphone in the settings of this website, at the left of its address, and press Start again.',
  NotFoundError: 'No microphone was found. Connect one and press Start again.',
})) {
  test(`${name} of the microphone opens no connection and says what to do`, { timeout: 30_000 }, async (t) => {
    const page = await browser.newPage();
    t.after(() => page.close());
    let connected = false;
    await page.routeWebSocket((url) => url.pathname.includes('/v1/realtime'), () => (connected = true));
    await page.addInitScript((kind) => {
      navigator.mediaDevices.getUserMedia = async () => {
        throw new DOMException('Not possible', kind);
      };
    }, name);
    await page.goto(origin);
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByRole('status').filter({ hasText: told }).waitFor();
    assert.equal(connected, false);
  });
}

test('the model gets the form ready, the user sends it, and Start then gives an empty form', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'send' };
  const recall = { said: 'name: Ada\ncity: Paris\nunclear: -\nsize: large\nsend: yes' };
  const fake = await open(t, { speech: false, answers: 0, wish, recall });
  const { page } = fake;
  await page.getByRole('status').filter({ hasText: 'Listening' }).waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const { form } = await import('../../apps/vlive/web/tasks/form/form.mjs');
  const { random } = Math;
  t.after(() => (Math.random = random));
  Math.random = () => 0;
  await page.evaluate(() => (Math.random = () => 0));
  await page.getByLabel('Task').selectOption('form');
  const { boxes } = new form.Screen();
  const picture = () => page.evaluate(() => document.getElementById('screen').toDataURL());
  const emptyForm = await picture();
  assert.ok((await page.locator('#hint').textContent()).includes('My name is Ada'));
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByRole('status').filter({ hasText: 'Listening' }).waitFor();
  assert.deepEqual(fake.session.tools.map((tool) => tool.name), ['click', 'type_text', 'wait']);

  const send = (event) => fake.socket.send(JSON.stringify(event));
  let calls = 0;
  const call = (name, args) =>
    send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: `form_${++calls}`, arguments: JSON.stringify(args) } });
  const click = (name) => {
    const { x, y, width } = boxes.find((box) => box.name === name);
    call('click', { x: Math.round((x + width / 2) / 0.64), y: Math.round((y + 20) / 0.48) });
  };
  const steps = [['Name', 'Ada'], ['City', 'Paris'], ['Large'], ['Send']];
  while (fake.audio < 20) await page.waitForTimeout(20);
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 640 });
  send({ type: 'response.created', response: {} });
  for (const [name, text] of steps) {
    if (text) call('type_text', { field: name, text });
    else click(name);
  }
  send({ type: 'response.done', response: { status: 'completed' } });
  await page.getByText('Check the name and city, then press Send or say what to change').waitFor();
  await log(page, 'typed “Paris” into City').waitFor();
  assert.equal(await log(page, '0.00 s').count(), 0);
  assert.deepEqual(fake.results, [...Array(3).fill(`Done. ${form.reminder}`), `The form is ready, but not sent. Only the user can send it now. ${form.reminder}`]);
  await page.waitForTimeout(600);
  assert.ok(!fake.types.includes('response.create'));
  assert.equal(fake.questions.length, 1);
  assert.ok(fake.questions[0].body.messages[0].content.includes('Say who the speaker is talking to, and what the speaker wants'));
  assert.equal(fake.sends.length, 1);
  assert.ok(fake.sends[0].body.messages[1].content[0].input_audio.data.length > 1000);
  const ready = await picture();
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 960 });
  await page.getByText('Hearing you').waitFor();
  await page.waitForFunction((old) => document.getElementById('screen').toDataURL() !== old, ready);
  const notReady = await picture();
  wish.kind = 'not_send';
  recall.said = 'name: -\ncity: -\nunclear: -\nsize: -\nsend: no';
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 1600 });
  send({ type: 'response.created', response: {} });
  click('Send');
  send({ type: 'response.done', response: { status: 'completed' } });
  await log(page, 'click not applied, you had not asked to send the form').waitFor();
  await page.getByText('Waiting for you to speak').waitFor();
  assert.equal(await picture(), notReady);
  // The form then holds "medium", which was said. After "Small" it doesn't, so the page puts that right.
  recall.said = 'name: -\ncity: -\nunclear: -\nsize: medium\nsend: no';
  for (const [size, from] of [['Medium', 1760], ['Small', 2240]]) {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: from + 320 });
    send({ type: 'response.created', response: {} });
    click(size);
    send({ type: 'response.done', response: { status: 'completed' } });
    await log(page, `clicked ${size}`).waitFor();
    await page.waitForTimeout(600);
  }
  await log(page, 'wrote “Medium” into Size').waitFor();
  await page.waitForTimeout(600);
  assert.ok(!fake.types.includes('response.create'));
  wish.status = 500;
  recall.said = 'name: -\ncity: -\nunclear: -\nsize: large\nsend: yes';
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 2720 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 3360 });
  send({ type: 'response.created', response: {} });
  click('Large');
  click('Send');
  send({ type: 'response.done', response: { status: 'completed' } });
  await page.getByText('Check the name and city').waitFor();
  await page.waitForFunction((old) => document.getElementById('screen').toDataURL() === old, ready);
  const stage = await page.locator('#screen').boundingBox();
  const button = boxes.find((box) => box.name === 'Send');
  const place = (box) => [stage.x + ((box.x + 20) * stage.width) / 640, stage.y + ((box.y + 20) * stage.height) / 480];
  await page.mouse.click(...place(button), { button: 'right' });
  await page.mouse.click(...place(button), { button: 'middle' });
  await page.mouse.move(...place(button));
  await page.mouse.down();
  await page.mouse.move(5, 5);
  await page.mouse.up();
  await page.waitForTimeout(500);
  assert.equal(await page.locator('#status').textContent(), 'Check the name and city, then press Send or say what to change');
  await page.mouse.click(...place(boxes.find((box) => box.name === 'Small')));
  await page.getByText('Waiting for you to speak').waitFor();
  await page.mouse.click(...place(boxes.find((box) => box.name === 'Large')));
  await page.waitForTimeout(500);
  await page.mouse.click(...place(button));
  await page.getByText('The order is sent').waitFor();
  await log(page, 'You clicked Send (The form is sent').waitFor();

  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), [...Array(4).fill('hit'), 'unasked', ...Array(4).fill('hit')]);
  assert.deepEqual(trace.filter((row) => row.by === 'page').map((row) => [row.kind, row.target, row.text]), [['filled', 'Size', 'Medium']]);
  assert.deepEqual(trace.filter((row) => row.kind === 'request').map((row) => row.asks), ['unclear', 'send', 'unclear', 'not_send', 'unclear', 'not_send', 'unclear', 'not_send', 'unclear', 'unclear']);
  assert.deepEqual(trace.filter((row) => row.kind === 'recalled').map((row) => row.said.Size), ['large', '-', 'medium', 'medium', 'large']);
  assert.deepEqual(trace.filter((row) => row.kind === 'moved').map((row) => row.sent), [...Array(12).fill(false), true]);
  assert.deepEqual(trace.findLast((row) => row.kind === 'moved').values, { Name: 'Ada', City: 'Paris', Size: 'Large' });
  assert.equal(trace.find((row) => row.kind === 'session_ready').task, 'form');
  assert.notEqual(await picture(), emptyForm);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByRole('status').filter({ hasText: 'Listening' }).waitFor();
  assert.equal(await picture(), emptyForm);
});

test('a name that is already in the form changes only if a second question says so', { timeout: 30_000 }, async (t) => {
  const change = {};
  const recall = {};
  const entry = [{ value: 'Jenny' }, { value: 'Jenny' }, { value: 'Seattle', kind: 'new_entry' }, { value: 'Oslo' }, { value: 'Leeds', kind: 'new_entry' }, { value: 'Prague', kind: 'new_entry' }];
  const fake = await open(t, { speech: false, answers: 0, change, entry, recall });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 20) await page.waitForTimeout(20);
  let at = 0;
  const hears = async (said, changed) => {
    recall.said = said;
    Object.assign(change, changed);
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: at });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: at + 320 });
    at += 480;
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'wait', call_id: `wait_${at}`, arguments: '{}' } });
    send({ type: 'response.done', response: { status: 'completed' } });
    await page.waitForTimeout(1200);
  };
  await hears('name: Ada\ncity: Paris\nunclear: -\nsize: large\nsend: no', { field: 'nothing' });
  await hears('name: Jenny\ncity: -\nunclear: -\nsize: -\nsend: no', { field: 'nothing' });
  await hears('name: Rome\ncity: -\nunclear: -\nsize: -\nsend: no', { field: 'City', value: 'Rome' });
  await hears('name: Jenny\ncity: -\nunclear: -\nsize: small\nsend: no', { field: 'Size', value: 'Large' });
  await hears('name: -\ncity: Seattle\nunclear: -\nsize: medium\nsend: no', { field: 'Size', value: 'Medium' });
  // Medium goes to Seattle, but it only rains in Oslo, and what is said about Leeds says nothing about Quito.
  await hears('name: -\ncity: Oslo\nunclear: -\nsize: small\nsend: no', { field: 'Size', value: 'Small' });
  await hears('name: -\ncity: Quito\nunclear: -\nsize: large\nsend: no', { field: 'Size', value: 'Large' });
  // For “Prague, small.” the second question often names nothing.
  await hears('name: -\ncity: Prague\nunclear: -\nsize: small\nsend: no', { field: 'nothing' });
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter((row) => row.kind === 'filled').map((row) => [row.target, row.text]).sort(), [['City', 'Paris'], ['City', 'Prague'], ['City', 'Rome'], ['City', 'Seattle'], ['Name', 'Ada'], ['Size', 'Large'], ['Size', 'Large'], ['Size', 'Medium'], ['Size', 'Small'], ['Size', 'Small'], ['Size', 'Small']]);
  assert.deepEqual([fake.changes.length, fake.entries.length], [7, 6]);
});

test('a name that the model typed stays when a later sentence only sounds like another one', { timeout: 30_000 }, async (t) => {
  const recall = Object.assign([{ held: true }], { said: 'name: Jenny\ncity: -\nunclear: -\nsize: -\nsend: no' });
  const fake = await open(t, { speech: false, answers: 0, request: { kind: 'go_on' }, change: { field: 'nothing' }, recall });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 20) await page.waitForTimeout(20);
  for (const [index, [name, input]] of [['type_text', { field: 'Name', text: 'Ada' }], ['wait', {}]].entries()) {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 480 * index });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 480 * index + 320 });
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: `step_${index}`, arguments: JSON.stringify(input) } });
    send({ type: 'response.done', response: { status: 'completed' } });
    while (fake.recalls.length <= index) await page.waitForTimeout(20);
    await page.waitForTimeout(600);
  }
  await page.getByText('Waiting for you to speak').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const changes = (await savedTrace(page)).filter((row) => ['filled', 'taken_back'].includes(row.kind));
  assert.deepEqual([fake.changes.length, changes], [1, []]);
});

test('a change of mind counts although the sentences written down together miss it, and each sentence is asked about once', { timeout: 30_000 }, async (t) => {
  const recall = {};
  const fake = await open(t, { speech: false, answers: 0, request: { kind: 'go_on' }, recall });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 100) await page.waitForTimeout(20);
  const written = (name, city) => `name: ${name}\ncity: ${city}\nunclear: -\nsize: -\nsend: no`;
  const length = ({ body }) => (Buffer.from(body.messages[1].content[0].input_audio.data, 'base64').length - 44) / 1024 + 12;
  recall.byLength = { 22: written('Beth', 'Leeds'), 32: written('Ruth', '-'), 64: written('Beth', 'Leeds') };
  recall.of = length;
  for (const [index, [from, to]] of [[0, 22], [40, 72]].entries()) {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    send({ type: 'response.created', response: {} });
    const step = index ? { name: 'wait', arguments: '{}' } : { name: 'type_text', arguments: '{"field": "Name", "text": "Beth"}' };
    send({ type: 'response.output_item.done', item: { type: 'function_call', call_id: `step_${index}`, ...step } });
    if (index) send({ type: 'response.done', response: { status: 'completed' } });
    while (fake.recalls.length < [1, 3][index]) await page.waitForTimeout(20);
    await page.waitForTimeout(100);
  }
  await log(page, 'wrote “Ruth” into Name').waitFor();
  await log(page, 'wrote “Leeds” into City').waitFor();
  assert.deepEqual([fake.recalls.map(length), fake.changes.length], [[22, 32, 64], 0]);
});

test('a city that is wished for beside a size stays although a remark follows', { timeout: 30_000 }, async (t) => {
  const recall = {};
  const change = { field: 'Size', value: 'Medium' };
  const fake = await open(t, { speech: false, answers: 0, change, entry: { value: 'Seattle', kind: 'new_entry' }, recall });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 130) await page.waitForTimeout(20);
  const written = (city, size) => `name: -\ncity: ${city}\nunclear: -\nsize: ${size}\nsend: no`;
  recall.of = ({ body }) => (Buffer.from(body.messages[1].content[0].input_audio.data, 'base64').length - 44) / 1024 + 12;
  recall.byLength = { 22: written('Paris', 'large'), 32: written('Seattle', 'medium'), 26: written('-', '-') };
  recall.said = written('Seattle', 'medium');
  const step = { name: 'type_text', arguments: '{"field": "Size", "text": "Medium"}' };
  const wait = { name: 'wait', arguments: '{}' };
  for (const [index, [from, to, item]] of [[0, 22, wait], [40, 72, step], [90, 116, wait]].entries()) {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', call_id: `step_${index}`, ...item } });
    if (item === wait) send({ type: 'response.done', response: { status: 'completed' } });
    while (fake.recalls.length <= index) await page.waitForTimeout(20);
    await page.waitForTimeout(index ? 100 : 1200);
  }
  await log(page, 'wrote “Seattle” into City').waitFor();
  assert.deepEqual(new Set(fake.entries.map(recall.of)), new Set([32]));
});

test('a name that a transcript has too is in the form before the first step, and the model cannot replace it', { timeout: 30_000 }, async (t) => {
  const recall = { said: 'name: Heidi\ncity: -\nunclear: -\nsize: -\nsend: no' };
  const fake = await open(t, { speech: false, answers: 0, request: { kind: 'go_on' }, recall, transcript: 'I am Heidi.' });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 60) await page.waitForTimeout(20);
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * 40 });
  await log(page, 'wrote “Heidi” into Name').waitFor();
  send({ type: 'response.created', response: {} });
  send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'type_text', call_id: 'call_1', arguments: JSON.stringify({ field: 'Name', text: 'Eddie' }) } });
  send({ type: 'response.done', response: { status: 'completed' } });
  await page.getByText('Waiting for you to speak').waitFor();
  assert.equal(await log(page, 'wrote “').count(), 1);
  assert.equal(await log(page, 'typed “').count(), 0);
  assert.deepEqual(fake.hearings.map((messages) => messages.map(({ role, content }) => [role, content.map(({ type }) => type)])), [[['user', ['input_audio', 'text']]]]);
});

test('the page asks which word is the name, hears the reply with its question, and leaves out a remark but no single word and nothing for the form', { timeout: 30_000 }, async (t) => {
  const recall = {};
  const request = Array.from({ length: 6 }, () => ({ kind: 'go_on' }));
  const heard = [];
  const fake = await open(t, { wish: { kind: 'not_send' }, speech: false, answers: 0, request, recall, heard });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.audio < 230) await page.waitForTimeout(20);
  const says = (from, to, written) => {
    recall.said = written;
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
  };
  const waits = () => {
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'wait', call_id: `wait_${fake.recalls.length}`, arguments: '{}' } });
    send({ type: 'response.done', response: { status: 'completed' } });
  };
  const roles = () => fake.recalls.at(-1).body.messages.map(({ role }) => role);
  const length = ({ content }) => (Buffer.from(content[0].input_audio.data, 'base64').length - 44) / 1024;

  says(0, 22, 'name: -\ncity: -\nunclear: Austin, Jackson\nsize: small\nsend: no');
  waits();
  const question = 'Which one is the name, Austin or Jackson?';
  await page.getByRole('status').filter({ hasText: question }).waitFor();
  assert.deepEqual(roles(), ['system', 'user']);
  request[fake.questions.length].kind = 'unclear';
  says(30, 47, 'name: Jackson\ncity: Austin\nunclear: -\nsize: small\nsend: no');
  waits();
  await log(page, 'wrote “Jackson” into Name').waitFor();
  assert.deepEqual(roles(), ['system', 'user', 'assistant', 'user']);
  const { messages } = fake.recalls.at(-1).body;
  assert.deepEqual([length(messages[1]), messages[2].content, length(messages[3])], [10, question, 5]);
  await page.getByText('Waiting for you to speak').waitFor();

  for (const later of [1, 2, 3]) request[fake.questions.length + later] = { kind: 'unclear' };
  heard[fake.questions.length + 2] = { kind: 'not_for_the_form', lead: 2 };
  says(50, 68, 'name: -\ncity: -\nunclear: -\nsize: large\nsend: no');
  says(70, 90, recall.said);
  says(92, 160, recall.said);
  says(170, 230, recall.said);
  waits();
  await log(page, 'wrote “Large” into Size').waitFor();
  assert.deepEqual([roles(), length(fake.recalls.at(-1).body.messages[1])], [['system', 'user'], 6 + 22 + 8 + 22 + 48]);
});

// The order form with sentences that end when the test says so. `says` takes the times in chunks of 32 ms, the lines that
// the page's own question writes down for the sentence, and the call of the model. With `hearsTwice` a second question
// writes it down too, and `again` has what differs in its lines. `together` is what the page hears in a reply and all the
// sentences before it.
async function talking(t, { hearsTwice = false, names = '', ...options }) {
  const recall = {};
  const edit = (file) => file.replace('hearsTwice: false', `hearsTwice: ${hearsTwice}`);
  const fake = await open(t, { speech: false, answers: 0, recall, edit, ...options });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.evaluate(() => (Math.random = () => 0));
  assert.equal(await page.getByLabel('Names that may come up').isDisabled(), true);
  await page.getByLabel('Task').selectOption('form');
  await page.getByLabel('Names that may come up').fill(names);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  while (fake.audio < 260) await page.waitForTimeout(20);
  const { form } = await import('../../apps/vlive/web/tasks/form/form.mjs');
  const { random } = Math;
  Math.random = () => 0;
  const { boxes } = new form.Screen();
  Math.random = random;
  const press = async (name) => {
    const stage = await page.locator('#screen').boundingBox();
    const { x, y } = boxes.find((box) => box.name === name);
    await page.mouse.click(stage.x + ((x + 20) * stage.width) / 640, stage.y + ((y + 20) * stage.height) / 480);
  };
  const send = (event) => fake.socket.send(JSON.stringify(event));
  let calls = 0;
  const written = ({ name = '-', city = '-', unclear = '-', size = '-', wish = 'no' }) => `name: ${name}\ncity: ${city}\nunclear: ${unclear}\nsize: ${size}\nsend: ${wish}`;
  const says = (from, to, { again, late, together, isFinished, isSlow, ...said }, call = 'wait', input = {}) => {
    Object.assign(recall, { said: written(said), together: together && written(together), isFinished, isSlow });
    recall.again = { held: late, ...(again && { said: written({ ...said, ...again }) }) };
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    send({ type: 'response.created', response: {} });
    for (const [name, given] of Array.isArray(call) ? call : [[call, input]]) {
      send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: `call_${++calls}`, arguments: JSON.stringify(given) } });
    }
    send({ type: 'response.done', response: { status: 'completed' } });
  };
  const at = (name) => {
    const { x, y } = boxes.find((box) => box.name === name);
    return { x: Math.round((x + 20) / 0.64), y: Math.round((y + 20) / 0.48) };
  };
  const ready = async (times) => {
    while ((await log(page, 'got the form ready').count()) < times) await page.waitForTimeout(20);
  };
  return { ...fake, fake, recall, boxes, says, press, at, ready, shows: (text) => page.getByRole('status').filter({ hasText: text }).waitFor() };
}

test('what two questions hear differently is asked, the reply needs only one, and the second one knows what the form holds', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { hearsTwice: true, request: { kind: 'go_on' }, wish: { kind: 'not_send' }, change: { heard: 'Rome', field: 'City', value: 'Rome' } });
  const begins = () => fake.seconds.map(({ body }) => body.messages.at(-1).content.split(' Based on')[0]);

  says(0, 22, { name: 'Monika', city: 'Paris', size: 'small', again: { name: 'Monica' } });
  await shows('Is the name Monika or Monica?');
  await log(page, 'wrote “Paris” into City').waitFor();
  assert.equal(await log(page, 'into Name').count(), 0);
  says(50, 72, { name: 'Monica', city: 'Paris', size: 'small', again: { name: 'Harmonica' } });
  await log(page, 'wrote “Monica” into Name').waitFor();
  await shows('Waiting for you to speak');
  assert.deepEqual(begins(), ['The order form is empty.']);

  says(150, 172, { city: 'Rome' });
  await log(page, 'wrote “Rome” into City').waitFor();
  assert.deepEqual(begins(), ['The order form is empty.', 'The order form currently says: name Monica, city Paris, size small.']);
});

for (const [locale, letters] of [['en-US', false], ['zh-CN', true]]) {
  test(`names in Chinese letters are only asked for in a Chinese browser: ${locale}`, { timeout: 30_000 }, async (t) => {
    const { page, fake, says } = await talking(t, { request: { kind: 'go_on' }, wish: { kind: 'not_send' }, device: { locale } });
    says(0, 22, { name: 'Ada' });
    await log(page, 'wrote “Ada” into Name').waitFor();
    assert.equal(fake.recalls[0].body.messages[0].content.includes('“我叫赵雷” is 赵雷, not Zhao Lei'), letters);
  });
}

test('a reply to one question of the page leaves the other one open', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { hearsTwice: true, request: { kind: 'go_on' }, wish: { kind: 'not_send' } });
  says(0, 22, { name: 'Monika', city: 'Paris', size: 'small', again: { name: 'Monica', size: 'medium' } });
  await shows('Is the size small or medium?');
  says(50, 72, { name: 'Monika', city: 'Paris', size: 'medium' });
  await log(page, 'wrote “Medium” into Size').waitFor();
  await shows('Is the name Monika or Monica?');
  assert.equal(await log(page, 'into Name').count(), 0);
});

test('a size that is clicked while the page still compares what was said needs no question', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows, press } = await talking(t, { hearsTwice: true, request: { kind: 'go_on' }, wish: { kind: 'not_send' } });
  says(0, 22, { name: 'Ada', size: 'small', again: { size: 'medium' }, late: true });
  while (!fake.held.length) await page.waitForTimeout(20);
  await press('Large');
  fake.answerLate();
  await log(page, 'wrote “Ada” into Name').waitFor();
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'into Size').count(), 0);
});

test('a listed name that one of the two questions hears is written down without asking, as it stands on the list', { timeout: 30_000 }, async (t) => {
  const change = { heard: 'S G Lang', field: 'Name', value: 'S G Lang' };
  const { page, says, shows } = await talking(t, { names: 'Nadia, SGLang', request: { kind: 'go_on' }, wish: { kind: 'not_send' }, change });
  says(0, 22, { name: 'Naja', city: 'Paris', size: 'small', again: { name: 'Nadia' } });
  await log(page, 'wrote “Nadia” into Name').waitFor();
  await shows('Waiting for you to speak');
  says(150, 172, { name: 'S G Lang' });
  await log(page, 'wrote “SGLang” into Name').waitFor();
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'Is the name').count(), 0);
});

test('a listed name stays after a yes to the question of the page', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { names: 'Nadia', request: { kind: 'go_on' }, change: { heard: 'Naja', field: 'Name', value: 'Naja' } });
  const misheard = { name: 'Naja', city: 'Paris', size: 'small' };
  says(0, 22, { ...misheard, again: { name: 'Nadia' } });
  await shows('Shall I send the order now?');
  says(50, 72, { together: misheard });
  await log(page, 'got the form ready').waitFor();
  assert.deepEqual([await log(page, 'wrote “Nadia” into Name').count(), await log(page, 'Naja').count()], [1, 0]);
});

test('a listed name stays if the reply says it again, also if the first question mishears it again', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { names: 'Nadia', request: { kind: 'go_on' }, change: { heard: 'Naja', field: 'Name', value: 'Naja' } });
  const misheard = { name: 'Naja', city: 'Paris', size: 'small' };
  says(0, 22, { ...misheard, again: { name: 'Nadia' } });
  await shows('Shall I send the order now?');
  says(50, 72, { name: 'Naja', again: { name: 'Nadia' }, together: misheard });
  await log(page, 'got the form ready').waitFor();
  assert.equal(await log(page, 'Naja').count(), 0);
});

test('a reply can correct a listed name to one that is spelled nearly the same', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { names: 'Ana', request: { kind: 'go_on' }, change: { heard: 'Anna', field: 'Name', value: 'Anna' } });
  const order = { name: 'Ana', city: 'Paris', size: 'small' };
  says(0, 22, order);
  await shows('Shall I send the order now?');
  says(50, 72, { name: 'Anna', together: { ...order, name: 'Anna' } });
  await log(page, 'wrote “Anna” into Name').waitFor();
});

test('a wish to send that the second question does not hear is asked about', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { hearsTwice: true, request: { kind: 'go_on' } });
  says(0, 22, { name: 'Ada', city: 'Paris', size: 'small', wish: 'yes', again: { wish: 'no' } });
  await shows('Shall I send the order now?');
  says(50, 72, { wish: 'yes' });
  await log(page, 'got the form ready').waitFor();
});

test('a user who is finished is asked, also if both questions hear a wish to send, but not if the words were for somebody else', { timeout: 30_000 }, async (t) => {
  const [heard, wish] = [{ kind: 'for_the_form' }, { kind: 'not_send' }];
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, heard, wish });
  says(0, 22, { name: 'Ada', city: 'Paris', size: 'small' });
  while (!fake.sends.length) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');
  Object.assign(heard, { kind: 'not_for_the_form', lead: 3.5 });
  says(50, 72, { isFinished: true });
  while (fake.sends.length < 2) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');
  assert.equal(await page.getByRole('status').filter({ hasText: 'Shall I send' }).count(), 0);
  Object.assign(heard, { kind: 'for_the_form' });
  wish.kind = 'send';
  says(100, 122, { wish: 'yes', isFinished: true });
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
  says(150, 172, {});
  await log(page, 'got the form ready').waitFor();
});

test('words for being finished do not take back a wish or a yes, and a thank-you does not hide them', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'send', held: true };
  const { page, fake, says, shows, ready } = await talking(t, { request: { kind: 'go_on' }, wish });
  says(0, 22, { name: 'Ada', city: 'Paris', size: 'small', wish: 'yes', isFinished: true });
  while (!fake.held.length || !fake.ends.length) await page.waitForTimeout(20);
  Object.assign(wish, { kind: 'not_send', held: false });
  says(40, 62, {});
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
  wish.kind = 'send';
  says(150, 172, {});
  await ready(1);
  wish.kind = 'not_send';
  says(200, 222, { isFinished: true });
  await ready(2);
  says(250, 272, { size: 'large', isFinished: true });
  await shows('Shall I send the order now?');
});

const FINISHED = { name: 'Ada', city: 'Paris', size: 'small', isFinished: true };

test('a yes ends with anything else that the user says, also with a stop', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
  const { page, fake, says, shows, ready } = await talking(t, { request, wish });
  const agrees = async (from, times) => {
    await shows('Shall I send the order now?');
    wish.kind = 'send';
    says(from, from + 22, {});
    await ready(times);
    wish.kind = 'not_send';
  };
  says(0, 22, FINISHED);
  await agrees(50, 1);
  says(100, 122, {});
  while (fake.ends.length < 2 || fake.sends.length < 3) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');
  says(150, 172, { isFinished: true });
  await agrees(200, 2);
  request.kind = 'stop';
  says(250, 272, {});
  await shows('I heard a stop');
  request.kind = 'go_on';
  says(300, 322, { isFinished: true });
  await agrees(350, 3);
});

test('a wish that a stop has taken back does not count for a user who is only finished later', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'send', held: true }];
  const { page, fake, says, shows } = await talking(t, { request, wish });
  says(0, 22, { ...FINISHED, isFinished: false, wish: 'yes' });
  while (!fake.held.length || !fake.ends.length) await page.waitForTimeout(20);
  Object.assign(wish, { held: false });
  request.kind = 'stop';
  says(40, 62, {});
  await shows('I heard a stop');
  request.kind = 'go_on';
  says(150, 172, { wish: 'yes', isFinished: true });
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('a stop that is heard late does not reach the words after it', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', held: true }, { kind: 'go_on' }];
  const heard = [{ kind: 'for_the_form' }, { kind: 'for_the_form', lead: 2 }, { kind: 'for_the_form', held: true }];
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows } = await talking(t, { request, heard, wish });
  says(0, 22, { ...FINISHED, isFinished: false });
  await shows('Waiting for you to speak');
  says(50, 122, {});
  while (fake.held.length < 1) await page.waitForTimeout(20);
  wish.kind = 'send';
  says(150, 172, { wish: 'yes', isFinished: true });
  while (fake.held.length < 2) await page.waitForTimeout(20);
  fake.held.shift()();
  await page.waitForTimeout(200);
  fake.held.shift()();
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('a yes to one order is none to another one, also if the model presses Send', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
  const { page, fake, says, shows, at, ready } = await talking(t, { request, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  wish.kind = 'send';
  says(50, 72, {});
  await ready(1);
  Object.assign(request, { held: true });
  says(100, 122, { size: 'large', isFinished: true }, 'click', at('Send'));
  while (fake.sends.length < 3) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  fake.answerLate();
  await log(page, 'wrote “Large” into Size').waitFor();
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 1);
});

test('a yes counts even if the user goes on before it is answered', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows, ready } = await talking(t, { request: { kind: 'go_on' }, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  Object.assign(wish, { kind: 'send', held: true });
  says(50, 72, {});
  while (!fake.held.length) await page.waitForTimeout(20);
  Object.assign(wish, { kind: 'not_send', held: false });
  says(80, 102, { isFinished: true });
  while (fake.recalls.length < 3) await page.waitForTimeout(20);
  fake.answerLate();
  await ready(1);
});

test('a reply that says nothing leaves the question open, for the model as well, until there is a yes', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows, at, ready } = await talking(t, { request: { kind: 'go_on' }, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  wish.kind = 'no_answer';
  for (const from of [50, 100]) {
    const { length } = fake.sends;
    says(from, from + 22, {}, 'click', at('Send'));
    while (fake.sends.length === length) await page.waitForTimeout(20);
    await shows('Shall I send the order now?');
  }
  assert.equal((await log(page, 'got the form ready').count()) + (await log(page, 'clicked Send').count()), 0);
  wish.kind = 'send';
  says(150, 172, {});
  await ready(1);
  assert.deepEqual(fake.recalls.at(-1).body.messages.map(({ role }) => role), ['system', 'user', 'assistant', 'user'], 'an um is not written down');
});

test('the page asks about a reply as soon as it is said, not only when the model or the question about a stop has answered', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
  const { page, fake, recall, says, shows } = await talking(t, { request, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  wish.kind = 'no_answer';
  request.held = true;
  recall.said = 'name: -\ncity: -\nunclear: -\nsize: -\nsend: no';
  const isHeard = async (from, sends) => {
    for (const event of [{ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from }, { type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * (from + 22) }]) fake.socket.send(JSON.stringify(event));
    while (fake.sends.length < sends) await page.waitForTimeout(20);
  };
  await isHeard(50, 2);
  await isHeard(80, 3);
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('a yes counts even if it comes before the page knows that the two ums before it said nothing', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const heard = [{}, {}, {}, ELSEWHERE];
  const { page, fake, says, shows, ready } = await talking(t, { request: { kind: 'go_on' }, wish, heard });
  const isHeld = async () => {
    while (!fake.held.length) await page.waitForTimeout(20);
  };
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  Object.assign(wish, { kind: 'no_answer', held: true });
  says(50, 72, {});
  await isHeld();
  says(80, 102, {});
  says(110, 132, {});
  fake.answerLate();
  await isHeld();
  Object.assign(wish, { kind: 'send', held: false });
  fake.answerLate();
  await ready(1);
  assert.equal(await log(page, 'took that as not meant for the form').count(), 0);
});

test('a stop closes the question even if the reply question hears nothing in it', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
  const { page, fake, says, shows } = await talking(t, { request, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  request.kind = 'stop';
  says(50, 72, {});
  await shows('I heard a stop');
  request.kind = 'go_on';
  Object.assign(wish, { kind: 'no_answer', held: true });
  says(100, 122, { wish: 'yes' });
  while (!fake.held.length) await page.waitForTimeout(20);
  Object.assign(wish, { kind: 'send', held: false });
  fake.answerLate();
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('a click into the form after an um closes the question too, also if it comes before the um is answered', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows, press } = await talking(t, { request: { kind: 'go_on' }, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  Object.assign(wish, { kind: 'no_answer', held: true });
  says(50, 72, {});
  while (!fake.held.length) await page.waitForTimeout(20);
  await press('Large');
  await log(page, 'Large').waitFor();
  Object.assign(wish, { kind: 'send', held: false });
  says(100, 122, {});
  fake.answerLate();
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('one size up closes the question too, although it is written down as nothing', { timeout: 30_000 }, async (t) => {
  const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
  const { page, says, shows } = await talking(t, { request, wish });
  says(0, 22, FINISHED);
  await shows('Shall I send the order now?');
  wish.kind = 'no_answer';
  request.wants = 'the size to be increased to the next available option';
  says(50, 72, {});
  await log(page, 'wrote “Medium” into Size').waitFor();
  await shows('Waiting for you to speak');
  await page.waitForTimeout(500);
  assert.equal(await page.getByRole('status').filter({ hasText: 'Shall I send' }).count(), 0);
});

for (const [what, before, held] of [
  ['a value', { size: 'large' }, false],
  ['a value that is said before the um is answered', { size: 'large' }, true],
  ['a stop', null, false],
  ['a stop that is said before the um is answered', null, true],
]) {
  test(`${what} closes the question that an um has left open`, { timeout: 30_000 }, async (t) => {
    const [request, wish] = [{ kind: 'go_on' }, { kind: 'not_send' }];
    const { page, fake, says, shows } = await talking(t, { request, wish });
    says(0, 22, FINISHED);
    await shows('Shall I send the order now?');
    Object.assign(wish, { kind: 'no_answer', held });
    says(50, 72, {});
    while (held ? !fake.held.length : fake.sends.length < 2) await page.waitForTimeout(20);
    if (!held) await shows('Shall I send the order now?');
    wish.held = false;
    if (!before) request.kind = 'stop';
    says(100, 122, before ?? {});
    fake.answerLate();
    await shows(before ? 'Waiting for you to speak' : 'I heard a stop');
    if (before) await log(page, 'wrote “Large” into Size').waitFor();
    Object.assign(request, { kind: 'go_on' });
    Object.assign(wish, { kind: 'send' });
    says(150, 172, {});
    await shows('Shall I send the order now?');
    assert.equal(await log(page, 'got the form ready').count(), 0, 'without the question a yes alone gets nothing ready');
  });
}

test('the page waits only once for a late answer', { timeout: 30_000 }, async (t) => {
  const { fake, says, ready } = await talking(t, { request: { kind: 'go_on' } });
  says(0, 22, { ...FINISHED, wish: 'yes', isSlow: true });
  await ready(1);
  const began = Date.now();
  says(50, 72, { size: 'large', wish: 'yes', isSlow: true });
  await ready(2);
  assert.ok(Date.now() - began < 2000);
  assert.equal(fake.ends.length, 1);
});

test('a late answer does not turn off the second question, nor the other way round', { timeout: 60_000 }, async (t) => {
  const { fake, says, shows, page } = await talking(t, { names: 'Nadia', request: { kind: 'go_on' }, wish: { kind: 'not_send' }, change: { heard: 'Naja', field: 'Name', value: 'Naja' } });
  says(0, 22, { ...FINISHED, isSlow: true });
  while (!fake.ends.length) await page.waitForTimeout(20);
  await page.waitForTimeout(3200);
  says(50, 72, { name: 'Naja', again: { name: 'Nadia' } });
  await log(page, 'wrote “Nadia” into Name').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  says(0, 22, { ...FINISHED, late: true });
  await shows('Shall I send the order now?');
});

test('when the second question takes too long, the first one decides, and the page does not wait for it again', { timeout: 30_000 }, async (t) => {
  const { page, fake, says } = await talking(t, { hearsTwice: true, request: { kind: 'go_on' }, wish: { kind: 'not_send' } });
  const began = Date.now();
  says(0, 22, { name: 'Ada', again: { name: 'Eda' }, late: true });
  await log(page, 'wrote “Ada” into Name').waitFor();
  assert.ok(Date.now() - began > 2500);
  says(50, 72, { city: 'Oslo', late: true });
  await log(page, 'wrote “Oslo” into City').waitFor({ timeout: 2000 });
  assert.equal(fake.seconds.length, 1);
});

test('the page has every sentence written down only once unless the task says otherwise', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, wish: { kind: 'not_send' } });
  says(0, 22, { name: 'Ada', size: 'small', again: { name: 'Eda' } });
  await log(page, 'wrote “Ada” into Name').waitFor();
  await shows('Waiting for you to speak');
  assert.deepEqual([fake.recalls.length, fake.seconds.length], [1, 0]);
});

const ELSEWHERE = { kind: 'not_for_the_form' };

test('words for somebody else change nothing, and a stop counts if one of two questions hears it', { timeout: 30_000 }, async (t) => {
  // The second look at a short stop would get the last answer. It isn't asked about a stop that only the other question heard.
  const request = [{ kind: 'go_on' }, { kind: 'go_on' }, { kind: 'stop' }, { kind: 'go_on' }, { kind: 'unclear' }, { kind: 'go_on', heard: 'Hang on a second' }];
  const heard = [ELSEWHERE, { ...ELSEWHERE, lead: 2 }, ELSEWHERE, { ...ELSEWHERE, lead: 3.5 }, { kind: 'stop', lead: 2 }, ELSEWHERE, ELSEWHERE];
  const { page, fake, says, shows } = await talking(t, { request, heard });

  says(0, 22, {}, 'type_text', { field: 'City', text: 'Vienna' });
  await log(page, 'took that as not meant for the form').waitFor();
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'as you said').count(), 0);

  says(50, 72, { city: 'Lyon' });
  await log(page, 'wrote “Lyon” into City').waitFor();

  says(100, 122, {});
  while (fake.belongs.length < 3) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');

  says(150, 172, { name: 'Ada', size: 'small', wish: 'yes' });
  await log(page, 'wrote “Ada” into Name').waitFor();
  while (!fake.sends.length) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);

  says(180, 202, {});
  await shows('I heard a stop');
  // A wish by the first question, but surely for somebody else: it doesn't take the stop back.
  says(230, 252, { name: 'Tom' }, 'type_text', { field: 'Name', text: 'Tom' });
  while (fake.questions.length < 6) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await shows('I heard a stop');
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ asks, leads }) => asks && leads).map(({ asks }) => asks), ['unclear', 'go_on', 'unclear', 'go_on', 'stop', 'stop']);
  assert.equal(trace.filter(({ kind }) => kind === 'taken_back').length, 1);
});

for (const more of [{ wish: 'yes' }, {}]) test(`a wish to send that may be for somebody else is asked about ${JSON.stringify(more)}`, { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const { page, says, shows } = await talking(t, { request: { kind: 'go_on' }, wish, heard: [{}, { ...ELSEWHERE, lead: 0.5 }] });
  says(0, 22, { name: 'Ada', city: 'Paris', size: 'small' });
  await log(page, 'wrote “Ada” into Name').waitFor();
  await shows('Waiting for you to speak');
  wish.kind = 'send';
  // Also if only the question about Send has heard it.
  says(50, 72, more);
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);
});

test('“Submit, or I will tickle you!” to a child gets a question and does not make the form ready', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const request = [{ kind: 'go_on' }, { kind: 'go_on', whom: 'a child', wants: 'the child to submit something' }, { kind: 'go_on' }];
  const { page, says, shows, ready } = await talking(t, { request, wish });
  says(0, 22, { name: 'Ada', city: 'Paris', size: 'small' });
  await log(page, 'wrote “Ada” into Name').waitFor();
  await shows('Waiting for you to speak');
  wish.kind = 'send';
  says(50, 72, { wish: 'yes' });
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);
  says(100, 122, { wish: 'yes' });
  await ready(1);
});

test('“a small, sent to Miami” gets a question and does not make the form ready', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { request: { kind: 'go_on' }, transcript: "Hello, I'm Ada, I need a small, sent to Paris, please." });
  says(0, 60, { name: 'Ada', city: 'Paris', size: 'small', wish: 'yes' });
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);
});

test('“sent to Miami” gets a question also if a “please” follows after a short pause', { timeout: 30_000 }, async (t) => {
  let words = "Hello, I'm Ada, I need a small, sent to Paris.";
  const { page, says, shows } = await talking(t, { request: { kind: 'go_on' }, transcript: () => words });
  says(0, 60, { name: 'Ada', city: 'Paris', size: 'small', wish: 'yes' });
  await page.waitForTimeout(100);
  words = 'Please.';
  says(80, 100, { name: 'Ada', city: 'Paris', size: 'small', wish: 'yes' });
  await shows('Shall I send the order now?');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);
});

test('news with a new city counts if a second look says that it is for the form', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, wish: { kind: 'not_send' }, heard: [{}, ELSEWHERE, {}, ELSEWHERE, ELSEWHERE, ELSEWHERE] });
  says(0, 60, { name: 'Fiona', city: 'Paris', size: 'small' });
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, { city: 'Cambridge' }, 'type_text', { field: 'City', text: 'Cambridge' });
  await log(page, 'typed “Cambridge” into City').waitFor();
  await shows('Waiting for you to speak');
  says(200, 250, { city: 'Lisbon' }, 'type_text', { field: 'City', text: 'Porto' });
  await log(page, 'took that as not meant for the form').waitFor();
  await shows('Waiting for you to speak');
  // Only a sentence that names something for the form gets a second look.
  assert.equal(fake.belongs.length, 5);
  says(300, 350, {});
  await log(page, 'took that as not meant for the form').nth(1).waitFor();
  assert.equal(fake.belongs.length, 6);
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  // The value that the form went back to.
  assert.deepEqual(trace.filter(({ kind }) => kind === 'taken_back').map(({ text }) => text), ['Cambridge']);
  assert.equal(trace.filter(({ kind }) => kind === 'moved').at(-1).values.City, 'Cambridge');
});

test('a new name that both looks take for talk stays if the model has typed it', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'unclear' }, { kind: 'go_on' }];
  const change = { heard: 'Rome', field: 'City', value: 'Rome' };
  const { page, fake, says, shows } = await talking(t, { request, change, wish: { kind: 'not_send' }, heard: [{}, ELSEWHERE, ELSEWHERE, {}] });
  says(0, 60, { name: 'Ben', city: 'Oslo' });
  await log(page, 'wrote “Oslo” into City').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, { name: 'Helen' }, 'type_text', { field: 'Name', text: 'Helen' });
  await log(page, 'typed “Helen” into Name').waitFor();
  await shows('Waiting for you to speak');
  says(200, 260, { city: 'Rome' });
  await log(page, 'wrote “Rome” into City').waitFor();
  assert.equal(fake.belongs.length, 4);
  assert.equal(await log(page, 'took that as not meant for the form').count(), 0);
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.equal(trace.filter(({ kind }) => kind === 'taken_back').length, 0);
  assert.equal(trace.filter(({ kind }) => kind === 'moved').at(-1).values.Name, 'Helen');
});

test('a stop that the shorter question hears does not wait for the longer answer, which can take it back', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on', held: true }, heard: { kind: 'stop', lead: 2 } });
  says(0, 60, {});
  await shows('I heard a stop');
  assert.equal(fake.held.length, 1);
  fake.held.shift()();
  await shows('Waiting for you to speak');
});

test('words that are surely for the form start the steps before the longer answer, and against it', { timeout: 30_000 }, async (t) => {
  const sure = { kind: 'for_the_form', lead: 8 };
  const request = [{ kind: 'go_on', held: true }, { kind: 'go_on', held: true }, { kind: 'stop' }];
  const { page, fake, says } = await talking(t, { request, wish: { kind: 'not_send' }, heard: [{}, sure, sure] });
  for (const at of [0, 1, 2]) {
    says(80 * at, 80 * at + 60, { name: 'Ada' });
    while (fake.belongs.length <= at) await page.waitForTimeout(20);
  }
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ asks, leads }) => asks && leads).map(({ asks }) => asks), ['go_on', 'go_on']);
  assert.equal(fake.held.length, 2);
});

test('words that sound only somewhat like the form wait for the longer question', { timeout: 60_000 }, async (t) => {
  for (const end of [60, 65]) {
    const request = end <= 62 ? [{ kind: 'stop', held: true }, { kind: 'stop', heard: 'Stop' }] : { kind: 'stop', held: true };
    const { page, fake, says, shows } = await talking(t, { request, heard: { kind: 'for_the_form', lead: 4 } });
    says(0, end, { name: 'Ida' });
    while (!fake.held.length) await page.waitForTimeout(20);
    await page.waitForTimeout(300);
    fake.held.shift()();
    await shows('I heard a stop');
    assert.equal(await log(page, 'wrote “Ida”').count(), 0);
  }
});

for (const [what, lead, said, ends] of [
  ['a little surer', 5, { city: 'Paris' }, 'I heard a stop'],
  ['much surer', 8, { city: 'Paris' }, 'Waiting for you to speak'],
  ['a little surer of a whole order', 5, { name: 'Ida', city: 'Paris' }, 'Waiting for you to speak'],
]) {
  test(`a late stop still counts if the page was only a little surer that the words were for the form: ${what}`, { timeout: 30_000 }, async (t) => {
    const request = [{ kind: 'go_on' }, { kind: 'stop', held: true }];
    const { page, fake, says, shows } = await talking(t, { request, wish: { kind: 'not_send' }, heard: [{}, { kind: 'for_the_form', lead }] });
    says(0, 60, { name: 'Ida' });
    await log(page, 'wrote “Ida” into Name').waitFor();
    await shows('Waiting for you to speak');
    says(100, 190, said, 'type_text', { field: 'City', text: 'Paris' });
    await log(page, 'typed “Paris” into City').waitFor();
    fake.held.shift()();
    await page.waitForTimeout(700);
    await shows(ends);
  });
}

for (const [title, lead, answer, ends] of [
  ['starts at once if the page is much surer', 8, { kind: 'go_on' }, 'Waiting for you to speak'],
  ['waits for the longer answer if it is only a little surer', 4, { kind: 'go_on' }, 'Waiting for you to speak'],
  ['stops again if it only holds back the Send', 8, { kind: 'stop', wants: 'the person not to send the form' }, 'I heard a stop'],
]) {
  test(`a wish after a stop ${title}`, { timeout: 30_000 }, async (t) => {
    const request = [{ kind: 'go_on' }, { kind: 'stop' }, { ...answer, held: true }];
    const heard = [{}, { kind: 'stop' }, { kind: 'for_the_form', lead }];
    const { page, fake, says, shows } = await talking(t, { request, wish: { kind: 'not_send' }, heard });
    says(0, 60, { name: 'Ida' });
    await log(page, 'wrote “Ida” into Name').waitFor();
    await shows('Waiting for you to speak');
    says(100, 160, {});
    await shows('I heard a stop');
    says(200, 260, { city: 'Paris' }, 'type_text', { field: 'City', text: 'Paris' });
    await page.waitForTimeout(500);
    assert.equal(await log(page, 'typed “Paris” into City').count(), lead > 7 ? 1 : 0);
    fake.held.shift()();
    await page.waitForTimeout(700);
    await shows(ends);
    assert.equal(await log(page, 'typed “Paris” into City').count(), 1);
  });
}

test('an order goes on if only one question takes it for a stop, but not if both do', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { request: { kind: 'stop' }, heard: [{}, {}, { kind: 'stop' }] });
  says(0, 60, { name: 'Ivy', size: 'small' });
  await log(page, 'wrote “Ivy” into Name').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, { size: 'large' });
  await shows('I heard a stop');
  says(200, 260, { name: 'Ada', city: 'Paris' });
  await page.waitForTimeout(500);
  await shows('I heard a stop');
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ asks, leads }) => asks && leads).map(({ asks, says }) => [asks, Boolean(says)]), [['go_on', true], ['stop', true], ['stop', false]]);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'moved').at(-1).values, { Name: 'Ivy', City: '', Size: 'Small' });
});

test('the page empties a box as asked, also after a stop word, and fills it again with the next value', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', wants: 'the city field to be cleared' }, { kind: 'go_on' }, { kind: 'go_on', wants: 'everything erased' }, { kind: 'go_on' }];
  const { page, says, shows } = await talking(t, { request });
  says(0, 60, { name: 'Ada', city: 'Paris' });
  await log(page, 'wrote “Paris” into City').waitFor();
  says(100, 160, { city: 'Paris' });
  await log(page, 'emptied City, as you said').waitFor();
  await shows('Waiting for you to speak');
  says(200, 260, { city: 'Rome' });
  await log(page, 'wrote “Rome” into City').waitFor();
  says(300, 360, {});
  await log(page, 'emptied Name, as you said').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'moved').at(-1).values, { Name: '', City: '', Size: '' });
});

test('after a stop, the words that the page had asked about are forgotten', { timeout: 30_000 }, async (t) => {
  const { page, says, shows } = await talking(t, { request: ['go_on', 'stop', 'go_on'].map((kind) => ({ kind })), heard: [{}, { kind: 'stop' }, {}] });
  says(0, 60, { unclear: 'Savannah, Madison' });
  await shows('Which one is the name, Savannah or Madison?');
  says(100, 160, {});
  await shows('I heard a stop');
  says(200, 260, { name: 'Madison', size: 'small' });
  await log(page, 'wrote “Madison” into Name').waitFor();
  await shows('Waiting for you to speak');
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'moved').at(-1).values, { Name: 'Madison', City: '', Size: 'Small' });
});

test('"stop, don\'t delete the name" stops and deletes nothing', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', wants: 'them to stop and not delete the name' }];
  const { page, says, shows } = await talking(t, { request, heard: [{}, { kind: 'stop' }] });
  says(0, 60, { name: 'Ada', city: 'Paris' });
  await log(page, 'wrote “Ada” into Name').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, {});
  await shows('I heard a stop');
  await page.waitForTimeout(500);
  await shows('I heard a stop');
  assert.equal(await log(page, 'emptied').count(), 0);
});

test('the model empties a box itself, and it stays empty with the next sentence', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'the location to be erased' }, { kind: 'go_on' }];
  const { page, fake, recall, says, shows } = await talking(t, { request, wish: { kind: 'not_send' } });
  const order = { name: 'Ada', city: 'Paris' };
  // The last sentence names nothing by itself, all of them together have the order.
  const soundOf = ({ body }) => body.messages.flatMap(({ content }) => content).find(({ input_audio: sound }) => sound).input_audio.data;
  const length = (question) => (Buffer.from(soundOf(question), 'base64').length - 44) / 1024;
  recall.of = (question) => (length(question) < 24 ? 'last' : 'all');
  recall.byLength = { last: 'name: -\ncity: -\nunclear: -\nsize: -\nsend: no' };
  says(0, 60, order);
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, order, 'type_text', { field: 'City', text: '' });
  await log(page, 'emptied City').waitFor();
  const before = fake.recalls.length;
  says(200, 222, order);
  while (fake.recalls.length < before + 2) await page.waitForTimeout(20);
  await shows('Waiting for you to speak');
  await page.waitForTimeout(500);
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'moved').at(-1).values, { Name: 'Ada', City: '', Size: '' });
});

for (const [heard, box, left] of [['Nope, strike the small. I ask my sister first.', 'Small', ''], ['Stop, is the small one big enough?', 'Large', 'Small'], ['Wait, is the small one big enough?', 'Small', 'Small'], ['Stop, somebody is at the door.', 'Small', 'Small']]) {
  test(`after a stop a size comes off if the user names it and the model clicks it again: ${heard}`, { timeout: 30_000 }, async (t) => {
    const request = [{ kind: 'go_on' }, { kind: 'stop' }];
    const { page, fake, boxes, says, shows } = await talking(t, { request, change: { heard, field: 'nothing' }, heard: [{}, { kind: 'stop' }] });
    says(0, 60, { size: 'small' });
    await log(page, 'wrote “Small” into Size').waitFor();
    await shows('Waiting for you to speak');
    const { x, y } = boxes.find(({ name }) => name === box);
    says(100, 160, {}, 'click', { x: ((x + 20) * 1000) / 640, y: ((y + 20) * 1000) / 480 });
    while (!fake.changes.length) await page.waitForTimeout(20);
    await (left ? shows('I heard a stop') : log(page, 'emptied Size, as you said').waitFor());
    await page.waitForTimeout(500);
    await page.getByRole('button', { name: 'Stop' }).click();
    const trace = await savedTrace(page);
    assert.equal(trace.filter(({ kind }) => kind === 'moved').at(-1).values.Size, left);
  });
}

test('"one size up" counts from the size in the form, not from the size that is written down', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'the size to be increased to the next available option' }];
  const { page, says, shows } = await talking(t, { request, wish: { kind: 'not_send' } });
  says(0, 60, { size: 'small' });
  await log(page, 'wrote “Small” into Size').waitFor();
  await shows('Waiting for you to speak');
  says(100, 160, { size: 'large' });
  await log(page, 'wrote “Medium” into Size').waitFor();
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'wrote “Large”').count(), 0);
});

test('"don\'t send it yet" while the form is being filled in stops only the Send', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', wants: 'them to wait and not send the form yet' }];
  const { page, says, shows } = await talking(t, { request, wish: { kind: 'not_send' }, heard: [{}, { kind: 'stop' }] });
  const order = { name: 'Ada', city: 'Paris', size: 'large' };
  says(0, 60, order);
  says(100, 160, order);
  await log(page, 'wrote “Ada” into Name').waitFor();
  await log(page, 'wrote “Paris” into City').waitFor();
  await log(page, 'wrote “Large” into Size').waitFor();
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'got the form ready').count(), 0);
});

test('the page empties a box also when it has just asked something and a little late, and says so if it learns that too late', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'the city field to be cleared', held: true }, { kind: 'go_on' }, { kind: 'go_on', wants: 'the name to be removed', held: true }];
  const { page, fake, says, shows } = await talking(t, { request, wish: { kind: 'not_send' } });
  says(0, 60, { name: 'Ada', city: 'Paris', size: 'large', wish: 'yes' });
  await shows('Shall I send the order now?');
  says(100, 160, {});
  await page.waitForTimeout(3300);
  fake.held.shift()();
  await log(page, 'emptied City, as you said').waitFor();
  says(200, 260, { city: 'Rome' });
  await log(page, 'wrote “Rome” into City').waitFor();
  says(300, 360, {});
  await page.waitForTimeout(4300);
  fake.held.shift()();
  await log(page, 'understood too late that Name should be empty. Please say it again.').waitFor();
  assert.equal(await log(page, 'emptied Name').count(), 0);
});

test('a second look brings back a value, but not what a friend is told to send', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, wish, heard: [{}, ELSEWHERE, { lead: 0.2 }] });
  says(0, 60, { name: 'Ada', city: 'Paris', size: 'large' });
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  wish.kind = 'send';
  says(100, 160, { name: 'Rosa', wish: 'yes' }, 'type_text', { field: 'Name', text: 'Rosa' });
  await log(page, 'typed “Rosa” into Name').waitFor();
  assert.equal(fake.belongs.length, 3);
  await shows('Waiting for you to speak');
  assert.deepEqual([await log(page, 'taken back').count(), await log(page, 'got the form ready to send').count()], [0, 0]);
});

test('a size up and "on we go" count for the form although they sound like words for somebody else', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'them to choose the larger size' }, { kind: 'stop' }, { kind: 'go_on', wants: 'to drink the tea' }, { kind: 'go_on', wants: 'to continue with the process' }];
  const wish = { kind: 'not_send' };
  const { page, says, shows } = await talking(t, { request, wish, heard: [{}, ELSEWHERE, { kind: 'stop' }, ELSEWHERE, ELSEWHERE] });
  says(0, 60, { size: 'small' });
  await log(page, 'wrote “Small” into Size').waitFor();
  await shows('Waiting for you to speak');
  // Words that a friend may have heard as well never send.
  wish.kind = 'send';
  says(100, 160, { wish: 'yes' });
  await log(page, 'wrote “Medium” into Size').waitFor();
  await shows('Waiting for you to speak');
  says(200, 260, {});
  await shows('I heard a stop');
  says(300, 360, {});
  await page.waitForTimeout(500);
  await shows('I heard a stop');
  says(400, 460, {});
  await shows('Waiting for you to speak');
  assert.equal(await log(page, 'got the form ready to send').count(), 0);
});

test('an emptied box counts also if the longer answer comes after 3 seconds', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'the city field to be cleared', held: true }, { kind: 'go_on', wants: 'to talk about the oven', held: true }];
  const { page, fake, says, shows } = await talking(t, { request, wish: { kind: 'not_send' }, heard: [{}, { ...ELSEWHERE, held: true }, { ...ELSEWHERE, held: true }] });
  says(0, 60, { name: 'Ada', city: 'Paris', size: 'small' });
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  for (const at of [1, 2]) {
    says(130 * at, 130 * at + 60, {}, 'type_text', { field: 'City', text: 'Rome' });
    // About the times on an L4: the shorter answer after 0.8 s, the longer one after 3.3 s.
    while (fake.held.length < 2) await page.waitForTimeout(20);
    await page.waitForTimeout(800);
    fake.held.pop()();
    await page.waitForTimeout(2500);
    // The steps wait as long as the words are most likely for somebody else.
    assert.equal(await log(page, 'typed “Rome” into City').count(), at - 1);
    fake.held.shift()();
    await (at === 1 ? log(page, 'emptied City, as you said') : log(page, 'took that as not meant for the form')).waitFor();
    await shows('Waiting for you to speak');
  }
  assert.equal(await log(page, 'understood too late').count(), 0);
});

// Conversations that a reader made up against the page: each sentence with what is written down, the model's steps and the
// answers to the two questions about it, and what the form has in the end. Three pages at a time.
const ORDER = { name: 'Ada', city: 'Paris', size: 'small' };
const typed = (field, text) => ['type_text', { field, text }];
const MADE_UP = [
  ['"and don\'t send it" after a stop is no wish to go on', [
    [{}, [['wait', {}]], { kind: 'stop', wants: 'them to stop' }, { kind: 'stop' }],
    [{ size: 'large' }, [typed('City', 'Rome')], { kind: 'stop', wants: 'the person not to send the form' }, { kind: 'for_the_form', lead: 4 }],
  ], { Name: 'Ada', City: 'Paris', Size: 'Small' }, 'I heard a stop'],
  ['"is it finished?" to a friend after a stop is no wish to go on', [
    [{}, [['wait', {}]], { kind: 'stop', wants: 'them to stop' }, { kind: 'stop' }],
    [{}, [typed('City', 'Rome')], { kind: 'go_on', wants: 'to know if the form is complete' }, ELSEWHERE],
  ], { Name: 'Ada', City: 'Paris', Size: 'Small' }, 'I heard a stop'],
  ['a friend\'s size with a name beside it stays with the friend', [
    [{ name: 'Rosa', city: 'Quito', size: 'large' }, [['wait', {}]], { kind: 'go_on', wants: 'a larger size for Rosa' }, ELSEWHERE, ELSEWHERE],
  ], { Name: 'Ada', City: 'Paris', Size: 'Small' }],
  ['a city beside "one size up" counts as well', [
    [{ city: 'Seattle', size: 'large' }, [['wait', {}]], { kind: 'go_on', wants: 'a larger size and the city to be Seattle' }],
  ], { Name: 'Ada', City: 'Seattle', Size: 'Medium' }],
  ['a city beside a size counts also if the order began with "one moment"', [
    [{ city: 'Seattle', size: 'medium' }, [['wait', {}]], { kind: 'stop', wants: 'them to wait a moment' }],
  ], { Name: 'Ada', City: 'Seattle', Size: 'Medium' }],
  ['the model may empty a box and then type the new word into it', [
    [{ city: 'Lorne' }, [typed('City', ''), typed('City', 'Lorne')], { kind: 'go_on', wants: 'Paris to be erased for Lorne' }],
  ], { Name: 'Ada', City: 'Lorne', Size: 'Small' }],
  ['a box that nobody spoke of is not emptied', [
    [{ size: 'large' }, [typed('City', '')], { kind: 'go_on', wants: 'the size to be large' }],
  ], { Name: 'Ada', City: 'Paris', Size: 'Large' }],
  ['words for somebody else empty nothing', [
    [{}, [typed('City', '')], { kind: 'unclear', wants: 'them to throw out the leaflets' }],
  ], { Name: 'Ada', City: 'Paris', Size: 'Small' }],
  ['the largest size is not one size up', [
    [{ size: 'large' }, [['wait', {}]], { kind: 'go_on', wants: 'the size to be increased to the largest available option' }],
  ], { Name: 'Ada', City: 'Paris', Size: 'Large' }],
];
for (const part of [0, 3, 6]) {
  test(`made up against the page, part ${part / 3 + 1}: ${MADE_UP.slice(part, part + 3).map(([title]) => title).join(', ')}`, { timeout: 60_000 }, async (t) => {
    await Promise.all(MADE_UP.slice(part, part + 3).map(async ([title, sentences, ends, status = 'Waiting for you to speak']) => {
      const request = [{ kind: 'go_on' }, ...sentences.map(([, , stop]) => stop)];
      const heard = [{}, ...sentences.flatMap(([, , , ...belongs]) => (belongs.length ? belongs : [{}]))];
      const change = { heard: 'words', field: 'Size', value: sentences[0][0].size === 'medium' ? 'Medium' : 'Large' };
      const entry = { kind: 'new_entry' };
      const { page, says, shows } = await talking(t, { request, heard, change, entry, wish: { kind: 'not_send' } });
      says(0, 60, ORDER);
      for (const [name, value] of [['Size', 'Small'], ['Name', 'Ada'], ['City', 'Paris']]) await log(page, `wrote “${value}” into ${name}`).waitFor();
      for (const [at, [said, steps]] of sentences.entries()) {
        await page.waitForTimeout(600);
        says(130 * (at + 1), 130 * (at + 1) + 60, said, steps);
      }
      await page.waitForTimeout(2000);
      await shows(status);
      await page.getByRole('button', { name: 'Stop' }).click();
      const trace = await savedTrace(page);
      assert.deepEqual(trace.filter(({ kind }) => kind === 'moved').at(-1).values, ends, title);
    }));
  });
}

for (const [kind, city] of [['only_mentioned', 'Paris'], ['new_entry', 'Seattle']]) {
  test(`a city that stands beside a size and in the transcript waits for what it is for: ${kind}`, { timeout: 30_000 }, async (t) => {
    const change = { heard: 'words', field: 'Size', value: 'Medium' };
    const transcript = 'Ada, Paris, small. Medium, and I hear it is raining in Seattle.';
    const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, change, entry: { kind, held: true }, transcript, wish: { kind: 'not_send' } });
    says(0, 60, ORDER);
    await log(page, 'wrote “Paris” into City').waitFor();
    await shows('Waiting for you to speak');
    says(130, 190, { city: 'Seattle', size: 'medium' });
    while (!fake.held.length) await page.waitForTimeout(20);
    await page.waitForTimeout(500);
    assert.equal(await log(page, 'wrote “Seattle” into City').count(), 0);
    fake.answerLate();
    await log(page, 'wrote “Medium” into Size').waitFor();
    await shows('Waiting for you to speak');
    await page.getByRole('button', { name: 'Stop' }).click();
    const trace = await savedTrace(page);
    assert.deepEqual(trace.filter(({ kind: what }) => what === 'moved').at(-1).values, { Name: 'Ada', City: city, Size: 'Medium' });
  });
}

test('a new city counts although the model has typed the new name before the page compares', { timeout: 30_000 }, async (t) => {
  const change = { heard: 'words', field: 'Name', value: 'Arthur' };
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'go_on' }, change, wish: { kind: 'not_send' } });
  says(0, 60, ORDER);
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  says(130, 190, { name: 'Arthur', city: 'Barcelona' }, ...typed('Name', 'Arthur'));
  await log(page, 'wrote “Barcelona” into City').waitFor();
  assert.equal(fake.changes.length, 0);
});

test('a size that was counted up once is not counted again when the user agrees to send', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'go_on', wants: 'the size to be one size larger' }, { kind: 'go_on' }];
  const wish = { kind: 'not_send' };
  const { page, recall, says, shows } = await talking(t, { request, wish });
  says(0, 60, ORDER);
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  says(130, 190, { size: 'large', wish: 'yes' });
  await shows('Shall I send the order now?');
  await log(page, 'wrote “Medium” into Size').waitFor();
  wish.kind = 'send';
  recall.of = ({ body }) => (JSON.stringify(body.messages).length < 80_000 ? 'alone' : 'both');
  recall.byLength = { alone: 'name: -\ncity: -\nunclear: -\nsize: -\nsend: yes' };
  says(230, 260, { size: 'large', wish: 'yes' });
  await shows('press Send');
  assert.equal(await log(page, 'wrote “Large”').count(), 0);
});

test('a form that got ready before a late stop is not ready any more', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', held: true }];
  const wish = { kind: 'not_send' };
  const { page, fake, says, shows } = await talking(t, { request, wish, heard: [{}, { kind: 'for_the_form', lead: 5 }] });
  says(0, 60, ORDER);
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  wish.kind = 'send';
  says(130, 220, { wish: 'yes' });
  await shows('press Send');
  fake.held.shift()();
  await shows('I heard a stop');
});

test('a change that the model made before a late stop keeps the rest of the order', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'go_on' }, { kind: 'stop', held: true }];
  const change = { heard: 'Enough of Paris, write Tver.', field: 'City', value: 'Tver' };
  const { page, fake, says, shows } = await talking(t, { request, change, wish: { kind: 'not_send' }, heard: [{}, { kind: 'for_the_form', lead: 5 }] });
  says(0, 60, { city: 'Paris' });
  await log(page, 'wrote “Paris” into City').waitFor();
  await shows('Waiting for you to speak');
  says(130, 220, { city: 'Tver' }, 'type_text', { field: 'City', text: 'Tver' });
  await log(page, 'typed “Tver” into City').waitFor();
  fake.held.shift()();
  while (!fake.changes.length) await page.waitForTimeout(20);
  await page.waitForTimeout(500);
  await shows('Waiting for you to speak');
});

for (const [what, lead, wants, ends] of [
  ['a sure stop that it mixes up with what somebody else says stays', 4, 'them to stop and correct the direction to the bakery', 'I heard a stop'],
  ['a less sure one goes', 2, 'them to stop and correct the direction to the bakery', 'Waiting for you to speak'],
  ['“No need to wait for me” is never one', 8, 'them to continue without waiting', 'Waiting for you to speak'],
  ['“Go ahead, don’t mind me” neither', 8, 'the person to go ahead without waiting', 'Waiting for you to speak'],
  ['“Don’t send that!” holds back only the Send', 8, 'them to stop sending the form', 'Waiting for you to speak'],
  ['“That’s everything, thanks” is none', 5, 'them to know that there is nothing more to add', 'Waiting for you to speak'],
]) {
  test(`the longer answer takes a stop back: ${what}`, { timeout: 30_000 }, async (t) => {
    const { page, says, shows } = await talking(t, { request: { kind: 'go_on', wants }, heard: { kind: 'stop', lead } });
    says(0, 60, {});
    await page.waitForTimeout(700);
    await shows(ends);
  });
}

test('a stop that is understood while the user goes on speaking does not hide that they are heard', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { request: [{ kind: 'stop' }, { kind: 'go_on' }], heard: [{ kind: 'stop', held: true }, {}] });
  says(0, 60, {});
  while (!fake.held.length) await page.waitForTimeout(20);
  fake.socket.send(JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * 100 }));
  await shows('Hearing you…');
  fake.held.shift()();
  await page.waitForTimeout(500);
  await shows('Hearing you…');
});

test('when only one question hears the wish to send, the page asks, and a yes gets the form ready', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'not_send' };
  const recall = { said: 'name: Ada\ncity: Paris\nunclear: -\nsize: large\nsend: yes' };
  const fake = await open(t, { speech: false, answers: 0, wish, recall });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  while (fake.audio < 80) await page.waitForTimeout(20);
  const send = (event) => fake.socket.send(JSON.stringify(event));
  const says = (from, to) => {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'wait', call_id: `wait_${from}`, arguments: '{}' } });
    send({ type: 'response.done', response: { status: 'completed' } });
  };
  says(0, 22);
  const question = 'Shall I send the order now?';
  await page.getByRole('status').filter({ hasText: question }).waitFor();
  assert.equal(fake.sends.length, 1);
  wish.kind = 'send';
  recall.said = 'name: Ada\ncity: Paris\nunclear: -\nsize: large\nsend: no';
  says(30, 47);
  await page.getByRole('status').filter({ hasText: 'press Send' }).waitFor();
  const { messages } = fake.sends.at(-1).body;
  assert.deepEqual([fake.sends.length, messages.map(({ role }) => role), messages[1].content], [2, ['system', 'assistant', 'user'], question]);
  await page.getByRole('button', { name: 'Stop' }).click();
  const rows = (await savedTrace(page)).filter((row) => row.kind === 'prepared' || row.isReply);
  assert.deepEqual(rows.map(({ kind, asks, target }) => [kind, asks ?? target]), [['request', 'send'], ['prepared', 'Send']]);
});

test('a remark right after a wish to send does not cancel the wish', { timeout: 30_000 }, async (t) => {
  const { page, says } = await talking(t, { request: { kind: 'go_on' }, heard: [{}, ELSEWHERE, ELSEWHERE] });
  const order = { name: 'Ada', city: 'Paris', size: 'large', wish: 'yes' };
  says(0, 60, order);
  says(90, 150, order);
  await log(page, 'took that as not meant for the form').waitFor();
  await log(page, 'got the form ready to send').waitFor();
});

test('a stop does not wait for a slow answer to the question beside it', { timeout: 30_000 }, async (t) => {
  const { page, fake, says, shows } = await talking(t, { request: { kind: 'stop', heard: 'Stop' }, heard: { held: true } });
  says(0, 60, { city: 'Vienna' }, 'type_text', { field: 'City', text: 'Vienna' });
  await shows('I heard a stop');
  assert.equal(await log(page, 'typed “Vienna”').count(), 0);
  fake.answerLate();
});

test('a spoken stop leaves the order form as it is', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { middleRow: true, speech: false, request: { kind: 'stop', heard: 'Stop' }, late: 4, clock: true });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const picture = () => page.evaluate(() => document.getElementById('screen').toDataURL());
  const before = await picture();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  const heard = fake.sockets.at(-1).audio;
  while (heard.length < 60) await page.waitForTimeout(20);
  await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1000));
  for (const [index, [from, to]] of [[2, 25], [30, 55]].entries()) {
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    while (fake.questions.length <= index) await page.waitForTimeout(20);
  }
  send({ type: 'response.created', response: {} });
  const size = { type: 'function_call', name: 'click', call_id: 'size', arguments: '{"x": 500, "y": 465}' };
  send({ type: 'response.output_item.done', item: size });
  send({ type: 'response.done', response: { status: 'completed' } });
  const { data } = fake.questions[1].body.messages[1].content[0].input_audio;
  const lastRequest = Buffer.concat(heard.slice(30, 55 - 12).map((audio) => Buffer.from(audio, 'base64')));
  assert.deepEqual(Buffer.from(data, 'base64').subarray(44), lastRequest);
  assert.deepEqual(fake.results, []);
  fake.answerLate();
  while (fake.questions.length < 4) await page.waitForTimeout(20);
  await page.clock.runFor(afterTheHold);
  assert.deepEqual(fake.results, []);
  fake.answerLate();
  await log(page, 'click not applied, you had said stop').waitFor();
  await page.getByRole('status').filter({ hasText: 'I heard a stop. Say “go on” or what to change' }).waitFor();
  assert.equal(await picture(), before);
  assert.deepEqual(fake.results, ['Not applied: the request of the user is finished.']);
  await page.clock.runFor(5000);
  assert.ok(!fake.types.includes('response.create'));
  await page.getByRole('button', { name: 'Stop' }).click();
  assert.deepEqual((await savedTrace(page)).filter((row) => row.kind === 'request').map((row) => row.asks), ['stop', 'stop']);
});

test('remarks do not undo a stop, however long the answers take, and a new session starts without it', { timeout: 30_000 }, async (t) => {
  const unclear = { kind: 'unclear' };
  const request = [{ kind: 'stop' }, { ...unclear, held: true }, { ...unclear, held: true }, { ...unclear, held: true }, { ...unclear, held: true }, { kind: 'stop', held: true }];
  const fake = await open(t, { middleRow: true, speech: false, request, clock: true });
  const { page } = fake;
  const send = (event) => fake.socket.send(JSON.stringify(event));
  const start = async () => {
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    while (fake.sockets.at(-1).audio.length < 80) await page.waitForTimeout(20);
  };
  const say = async (chunks, questions) => {
    const to = fake.sockets.at(-1).audio.length - 2;
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * (to - chunks) });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    while (fake.questions.length < questions) await page.waitForTimeout(20);
  };
  const step = (name, call_id, input) => {
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id, arguments: JSON.stringify(input) } });
    send({ type: 'response.done', response: { status: 'completed' } });
  };
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await start();
  await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1000));
  await say(23, 2);
  await say(20, 3);
  await say(20, 4);
  step('click', 'one', { x: 500, y: 465 });
  await page.clock.runFor(afterTheHold);
  assert.deepEqual(fake.results, []);
  fake.answerLate();
  await log(page, 'click not applied, you had said stop').waitFor();
  await page.clock.resume();
  await page.getByRole('button', { name: 'Stop' }).click();
  await start();
  await say(23, 5);
  step('click', 'two', { x: 500, y: 465 });
  await log(page, 'clicked Medium').waitFor();
  fake.answerLate();
  await say(65, 6);
  step('wait', 'three', {});
  fake.answerLate();
  await page.getByRole('status').filter({ hasText: 'I heard a stop. Say “go on” or what to change' }).waitFor();
});

// Sentences in quick succession, while the page still has no answer about any of them. The answers come in the order given.
for (const [title, kinds, order, outcome] of [
  ['stop, then a remark', ['stop', 'unclear'], [0, 1], 'finished'],
  ['stop, then a remark that is answered first', ['stop', 'unclear'], [1, 0], 'finished'],
  ['stop, then two remarks that are answered first', ['stop', 'unclear', 'unclear'], [2, 1, 0], 'finished'],
  ['a wish between two stops', ['stop', 'go_on', 'stop'], [2, 1, 0], 'finished'],
  ['stop, then a wish', ['stop', 'go_on'], [0, 1], 'hit'],
  ['stop, then a wish that is answered first', ['stop', 'go_on'], [1, 0], 'hit'],
  ['stop, a wish and a remark', ['stop', 'go_on', 'unclear'], [2, 0, 1], 'hit'],
  ['a remark, stop, then a wish that is answered first', ['unclear', 'stop', 'go_on'], [2, 0, 1], 'hit'],
  ['only remarks', ['unclear', 'unclear'], [1, 0], 'hit'],
  ['stop, then a sentence whose question fails first', ['stop', null], [1, 0], 'finished'],
  ['stop, a wish and a sentence without an answer', ['stop', 'go_on', 'go_on'], [0, 1], 'hit'],
]) {
  test(`said before the first answer: ${title}`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { middleRow: true, speech: false, request: kinds.map((kind) => (kind ? { kind, held: true } : { status: 500, held: true })), clock: true });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    const heard = fake.sockets.at(-1).audio;
    while (heard.length < 80) await page.waitForTimeout(20);
    await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1000));
    for (const index of kinds.keys()) {
      const to = heard.length - 2;
      send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * (to - 65) });
      send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
      while (fake.held.length <= index) await page.waitForTimeout(20);
    }
    send({ type: 'response.created', response: {} });
    const size = { type: 'function_call', name: 'click', call_id: 'size', arguments: '{"x": 500, "y": 465}' };
    send({ type: 'response.output_item.done', item: size });
    send({ type: 'response.done', response: { status: 'completed' } });
    for (const index of order) {
      fake.held[index]();
      await page.waitForTimeout(100);
    }
    if (order.length < kinds.length) {
      assert.deepEqual(fake.results, []);
      await page.clock.runFor(afterTheHold);
      await page.waitForTimeout(100);
      assert.equal(fake.results.length, 1, 'the steps wait no longer than after any sentence');
      fake.answerLate();
      await page.waitForTimeout(100);
    }
    while (!fake.results.length) await page.waitForTimeout(20);
    await page.clock.runFor(1000);
    if (outcome === 'hit') while (fake.results.length < 2) await page.waitForTimeout(20);
    await page.waitForTimeout(100);
    assert.equal(fake.results.length > 1, outcome === 'hit', 'the model goes on, but not after a stop');
    await page.getByRole('button', { name: 'Stop' }).click();
    assert.equal((await savedTrace(page)).find((row) => row.by === 'model').outcome, outcome);
  });
}

// The page asks once more about a short stop. Lengths are in chunks, and only the held answers wait for their turn.
for (const [title, lengths, request, order, outcome] of [
  ['a wish that sounded like stop, then a slow answer', [23, 65], [{ kind: 'stop' }, { kind: 'go_on', heard: 'Pasta', held: true }, { kind: 'go_on', held: true }], [0], 'hit'],
  ['a wish, then a short stop that is asked about again', [65, 65, 23], [{ kind: 'stop', held: true }, { kind: 'go_on', held: true }, { kind: 'stop' }, { kind: 'stop', heard: 'Stop', held: true }], [0, 1], null],
]) {
  test(`held no longer than needed: ${title}`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { middleRow: true, speech: false, request, clock: true });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    const heard = fake.sockets.at(-1).audio;
    while (heard.length < 80) await page.waitForTimeout(20);
    await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1000));
    let held = 0;
    for (const length of lengths) {
      const to = heard.length - 2;
      send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * (to - length) });
      send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
      held += 1;
      while (fake.held.length < held) await page.waitForTimeout(20);
    }
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: 'size', arguments: '{"x": 500, "y": 465}' } });
    send({ type: 'response.done', response: { status: 'completed' } });
    for (const index of order) {
      fake.held[index]();
      await page.waitForTimeout(100);
    }
    assert.deepEqual(fake.results, []);
    await page.clock.runFor(afterTheHold);
    await page.waitForTimeout(100);
    assert.equal(fake.results.length, outcome ? 1 : 0);
    if (outcome) return;
    fake.held.at(-1)();
    await log(page, 'click not applied, you had said stop').waitFor();
  });
}

test('a stop that is heard late is still shown after the user changes the form', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false, request: { kind: 'stop', held: true } });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.evaluate(() => (Math.random = () => 0));
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const { form } = await import('../../apps/vlive/web/tasks/form/form.mjs');
  const { random } = Math;
  Math.random = () => 0;
  const { boxes } = new form.Screen();
  Math.random = random;
  const at = (name) => boxes.find((box) => box.name === name);
  const press = (name) => ['click', { x: Math.round((at(name).x + 20) / 0.64), y: Math.round((at(name).y + 20) / 0.48) }];
  const send = (event) => fake.socket.send(JSON.stringify(event));
  while (fake.sockets.at(-1).audio.length < 80) await page.waitForTimeout(20);
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 320 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 2400 });
  send({ type: 'response.created', response: {} });
  for (const [index, [name, input]] of [['type_text', { field: 'Name', text: 'Ada' }], ['type_text', { field: 'City', text: 'Paris' }], press('Large'), press('Send')].entries()) {
    send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: `step_${index}`, arguments: JSON.stringify(input) } });
  }
  send({ type: 'response.done', response: { status: 'completed' } });
  await page.getByText('Check the name and city').waitFor();
  fake.answerLate();
  await page.waitForTimeout(600);
  const stage = await page.locator('#screen').boundingBox();
  await page.mouse.click(stage.x + ((at('Small').x + 20) * stage.width) / 640, stage.y + ((at('Small').y + 20) * stage.height) / 480);
  await page.getByRole('status').filter({ hasText: 'I heard a stop' }).waitFor();
});

// The server then reports the end after 0.3 seconds of silence, and 128 ms of it stay in the recording as with 0.5 seconds.
for (const [early, silence, chunks] of [[false, undefined, 54], [true, 300, 60]]) {
  test(`${early ? 'with' : 'without'} the early start the page asks about the same words`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { speech: false, edit: (file) => file.replace('startsEarly: false', `startsEarly: ${early}`) });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const heard = fake.sockets.at(-1).audio;
    while (heard.length < 90) await page.waitForTimeout(20);
    fake.socket.send(JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * 22 }));
    fake.socket.send(JSON.stringify({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * 88 }));
    while (!fake.questions.length) await page.waitForTimeout(20);
    const { data } = fake.questions[0].body.messages[1].content[0].input_audio;
    assert.equal(Buffer.from(data, 'base64').length, 44 + chunks * 1024);
    assert.equal(fake.session.turn_detection.silence_duration_ms, silence);
  });
}

test('only the squares have the automatic pace, and it keeps the silence of the server', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { answers: 1, pace: 'automatic', transcript: 'Click the…' });
  const { page } = fake;
  const waits = async () => {
    await page.getByRole('button', { name: 'Stop' }).click();
    return (await savedTrace(page)).filter(({ kind }) => kind === 'gives_time').length;
  };
  await page.getByText('waits, because “Click the…” sounds unfinished').waitFor();
  assert.deepEqual([await waits(), fake.session.turn_detection.silence_duration_ms], [1, undefined]);
  for (const task of ['form', 'computer']) {
    await page.getByLabel('Task').selectOption(task);
    assert.equal(await page.getByLabel('How soon it begins').isVisible(), false);
    const before = fake.questions.length;
    fake.sockets.length = 0;
    await page.getByRole('button', { name: 'Start' }).click();
    while (fake.questions.length === before) await page.waitForTimeout(20);
    await page.waitForTimeout(300);
    assert.equal(await waits(), 0);
  }
});

test('with the automatic pace a click waits after a sentence that breaks off', { timeout: 30_000 }, async (t) => {
  const { page, hearings } = await open(t, { answers: 1, pace: 'automatic', transcript: 'Click the…' });
  await page.getByText('waits, because “Click the…” sounds unfinished').waitFor();
  await page.waitForTimeout(1000);
  assert.equal(await log(page, 'Model clicked the blue square').count(), 0);
  await log(page, 'Model clicked the blue square').waitFor();
  assert.equal(hearings.length, 1);
});

test('with the automatic pace a click does not wait after a whole sentence', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { answers: 1, pace: 'automatic', transcript: 'Click the blue one.' });
  await log(page, 'Model clicked the blue square').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  const [{ wait }] = trace.filter(({ kind }) => kind === 'gives_time');
  const [{ since_change_ms: ms }] = trace.filter(({ kind }) => kind === 'click');
  assert.deepEqual([wait, ms < 400], [0, true], `${ms} ms`);
});

test('with the automatic pace a click that waits is dropped when the user goes on', { timeout: 30_000 }, async (t) => {
  const { page, hearings } = await open(t, { answers: 2, pace: 'automatic', transcript: 'Click the…', spoken: [[20, 40], [60, 80]] });
  await page.getByText('click not applied, you were speaking').waitFor();
  await log(page, 'Model clicked the blue square').waitFor();
  assert.equal(hearings.length, 2);
});

for (const [title, seconds, request, questions, outcomes] of [
  ['a word that only sounds like stop does not stop the order', [1], [{ kind: 'stop' }, { heard: 'Pasta', kind: 'unclear' }], 2, ['hit']],
  ['a short stop still counts when the page can not ask again', [1], [{ kind: 'stop' }, { status: 500 }], 2, ['finished']],
  ['a longer stop is not asked about again', [2], [{ kind: 'stop' }], 1, ['finished']],
  ['after a stop a remark does not start the steps again, a wish does', [2, 2, 2], [{ kind: 'stop' }, { kind: 'unclear' }, { kind: 'go_on' }], 3, ['finished', 'finished', 'hit']],
  ['after a stop a question that fails does not start the steps again', [2, 2, 2], [{ kind: 'stop' }, { status: 500 }, { kind: 'unclear' }], 3, ['finished', 'finished', 'finished']],
]) {
  test(title, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { middleRow: true, speech: false, request });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    const heard = fake.sockets.at(-1).audio;
    let at = 5;
    for (const [index, length] of seconds.entries()) {
      const to = at + Math.round((1000 * length) / 32) + 12;
      while (heard.length < to + 1) await page.waitForTimeout(20);
      send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * at });
      send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
      send({ type: 'response.created', response: {} });
      send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: `size_${index}`, arguments: '{"x": 500, "y": 465}' } });
      send({ type: 'response.done', response: { status: 'completed' } });
      while (fake.results.length <= index) await page.waitForTimeout(20);
      at = to + 2;
    }
    await page.getByRole('button', { name: 'Stop' }).click();
    assert.equal(fake.questions.length, questions);
    const trace = await savedTrace(page);
    assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), outcomes);
    const failed = request.filter(({ status }) => status).map(() => 'the server answered 500');
    assert.deepEqual(trace.filter((row) => row.kind === 'request' && row.error).map((row) => row.error), failed);
  });
}

// Each sentence is long enough not to be asked about twice. "then" happens while the page asks what the sentence still wants.
for (const [title, request, change, then, city] of [
  ['makes the one change that the same sentence asks for', [{ kind: 'stop' }], { heard: 'Enough of Paris, write Tver', field: 'City', value: 'Tver' }, null, 'Tver'],
  ['changes nothing when the sentence only stops', [{ kind: 'stop' }], { heard: 'Stop', field: 'nothing' }, null, ''],
  ['changes nothing when that question fails', [{ kind: 'stop' }], { status: 500 }, null, ''],
  ['changes nothing that is not on the form', [{ kind: 'stop' }], { field: 'Send', value: 'yes' }, null, ''],
  ['changes nothing that the sentence written down does not have', [{ kind: 'stop' }], { heard: 'Freeze!', field: 'City', value: 'Frise' }, null, ''],
  ['changes nothing once the user speaks again', [{ kind: 'stop' }, { kind: 'unclear' }], { field: 'City', value: 'Tver', held: true }, 'speaks', ''],
  ['changes nothing once the user has changed the form', [{ kind: 'stop' }], { field: 'City', value: 'Tver', held: true }, 'clicks', ''],
  ['is not asked after a wish', [{ kind: 'go_on' }], { field: 'City', value: 'Tver' }, null, null],
]) {
  test(`after a stop the page ${title}`, { timeout: 30_000 }, async (t) => {
    const recall = { said: `name: -\ncity: ${title.includes('written down') ? '-' : 'Tver'}\nunclear: -\nsize: -\nsend: no` };
    const fake = await open(t, { middleRow: true, speech: false, request, change, recall });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    while (fake.sockets.at(-1).audio.length < 90) await page.waitForTimeout(20);
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 160 });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 2560 });
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: 'size', arguments: '{"x": 500, "y": 465}' } });
    send({ type: 'response.done', response: { status: 'completed' } });
    while (!fake.results.length) await page.waitForTimeout(20);
    if (then) while (!fake.held.length) await page.waitForTimeout(20);
    if (then === 'speaks') send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 2700 });
    if (then === 'clicks') {
      const stage = await page.locator('#screen').boundingBox();
      await page.mouse.click(stage.x + stage.width / 2, stage.y + 0.465 * stage.height);
      await page.waitForTimeout(600);
    }
    fake.answerLate();
    await page.waitForTimeout(700);
    await page.getByRole('button', { name: 'Stop' }).click();
    const trace = await savedTrace(page);
    const rows = trace.filter((row) => row.kind === 'change');
    assert.equal(fake.changes.length, city === null ? 0 : 1);
    assert.equal(rows.length, fake.changes.length);
    if (city === null) return;
    assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), ['finished']);
    assert.equal(rows[0].target ?? '', city && 'City');
    const moved = trace.filter((row) => row.kind === 'moved').at(-1);
    assert.equal(moved?.values.City ?? '', city);
    assert.equal(moved?.ready ?? false, false);
    assert.equal(await log(page, 'wrote “Tver” into City').count(), city ? 1 : 0);
    if (rows[0].error) assert.equal(rows[0].error, 'the server answered 500');
  });
}

// The user speaks into a click. It waits for the next step of the model, but not after a stop, however late the page hears it.
for (const [kind, outcomes] of [['go_on', ['spoken', 'hit']], ['stop', ['spoken']]]) {
  test(`a click that the user spoke into, when the page then hears ${kind}`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { middleRow: true, speech: false, answers: 0, request: [{ kind: 'go_on' }, { kind, held: true }] });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    const heard = fake.sockets.at(-1).audio;
    while (heard.length < 90) await page.waitForTimeout(20);
    const say = (from, to) => {
      send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
      send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
      send({ type: 'response.created', response: {} });
    };
    const call = (id, name, args = {}) => send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: id, arguments: JSON.stringify(args) } });
    say(2, 20);
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * 22 });
    call('first', 'click', { x: 500, y: 465 });
    send({ type: 'response.done', response: { status: 'cancelled' } });
    while (!fake.results.length) await page.waitForTimeout(20);
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * 88 });
    while (!fake.held.length) await page.waitForTimeout(20);
    await page.waitForTimeout(1700);
    fake.answerLate();
    await page.waitForTimeout(100);
    send({ type: 'response.created', response: {} });
    call('next', 'click', { x: 200, y: 850 });
    send({ type: 'response.done', response: { status: 'completed' } });
    while (fake.results.length < 2) await page.waitForTimeout(20);
    await page.waitForTimeout(500);
    await page.getByRole('button', { name: 'Stop' }).click();
    const first = (await savedTrace(page)).filter((row) => row.by === 'model' && row.y < 300);
    assert.deepEqual(first.map((row) => row.outcome), outcomes);
    assert.ok(fake.results[0].startsWith('Not applied yet: the user went on speaking'));
  });
}

// The stop question and the question about Send wait at the same time. "first" is the one that is answered first.
for (const [title, kind, wish, first, outcome] of [
  ['a wish to send', 'go_on', 'send', 'stop', 'hit'],
  ['a wish to send that is answered first', 'go_on', 'send', 'send', 'hit'],
  ['only a change', 'go_on', 'not_send', 'stop', 'unasked'],
  ['a stop beats a send', 'stop', 'send', 'send', 'finished'],
  ['a stop beats a send that has no answer yet', 'stop', 'send', 'stop', 'finished'],
  ['a remark', 'unclear', 'not_send', 'send', 'unasked'],
]) {
  test(`both questions at once: ${title}`, { timeout: 30_000 }, async (t) => {
    const fake = await open(t, { speech: false, request: [{ kind: 'unclear' }, { kind, held: true }], wish: { kind: wish, held: true }, clock: true });
    const { page } = fake;
    await page.getByText('Listening').waitFor();
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption('form');
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
    const send = (event) => fake.socket.send(JSON.stringify(event));
    const heard = fake.sockets.at(-1).audio;
    while (heard.length < 90) await page.waitForTimeout(20);
    await page.clock.pauseAt(await page.evaluate(() => Date.now() + 1000));
    for (const [from, to] of [[2, 20], [22, 88]]) {
      send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
      send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    }
    while (fake.held.length < 1) await page.waitForTimeout(20);
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: 'send', arguments: JSON.stringify({ x: 200, y: 850 }) } });
    send({ type: 'response.done', response: { status: 'completed' } });
    // The question about Send doesn't wait for the answer about a stop, and it hears everything said without a long pause.
    while (fake.held.length < 2) await page.waitForTimeout(20);
    const seconds = ({ body }) => Buffer.from(body.messages[1].content[0].input_audio.data, 'base64').length;
    assert.deepEqual([fake.questions, fake.sends].map((list) => seconds(list.at(-1))), [44 + 54 * 1024, 44 + (6 + 54) * 1024]);
    assert.deepEqual(fake.results, []);
    const [stop, sending] = fake.held;
    for (const answer of first === 'stop' ? [stop, sending] : [sending, stop]) {
      answer();
      await page.waitForTimeout(100);
    }
    while (!fake.results.length) await page.waitForTimeout(20);
    await page.clock.runFor(100);
    await page.getByRole('button', { name: 'Stop' }).click();
    const trace = await savedTrace(page);
    assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), [outcome]);
    assert.equal(fake.sends.length, 1);
  });
}

test('a wish to send is asked about again after every sentence, and an old answer never counts', { timeout: 30_000 }, async (t) => {
  const wish = { kind: 'send', held: true };
  const fake = await open(t, { speech: false, request: { kind: 'go_on' }, wish });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const send = (event) => fake.socket.send(JSON.stringify(event));
  const heard = fake.sockets.at(-1).audio;
  const say = async (from, to) => {
    while (heard.length < to) await page.waitForTimeout(20);
    send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 32 * from });
    send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 32 * to });
    send({ type: 'response.created', response: {} });
    send({ type: 'response.output_item.done', item: { type: 'function_call', name: 'click', call_id: `send_${to}`, arguments: JSON.stringify({ x: 200, y: 850 }) } });
    send({ type: 'response.done', response: { status: 'completed' } });
  };
  await say(2, 60);
  while (fake.held.length < 1) await page.waitForTimeout(20);
  Object.assign(wish, { kind: 'not_send', held: false });
  await say(65, 125);
  await log(page, 'click not applied, you had not asked to send the form').waitFor();
  fake.answerLate();
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), ['spoken', 'unasked']);
  assert.equal(fake.sends.length, 2);
});

test('switching the task clears the last trace, also while the old screen is still changing', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { speech: false });
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('form');
  const press = async (x, y) => {
    const box = await page.locator('#screen').boundingBox();
    await page.mouse.click(box.x + (x * box.width) / 640, box.y + (y * box.height) / 480);
  };
  await press(100, 400);
  await log(page, 'clicked Send (Not sent. Still empty:').waitFor();
  await page.getByLabel('Task').selectOption('squares');
  const picture = () => page.evaluate(() => document.getElementById('screen').toDataURL());
  const squares = await picture();
  await page.waitForTimeout(600);
  assert.equal(await picture(), squares);
  assert.equal(await page.locator('#log li').count(), 0);
  assert.equal(await page.getByRole('button', { name: 'Save trace' }).isDisabled(), true);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  assert.deepEqual((await savedTrace(page)).filter((row) => ['moved', 'click'].includes(row.kind)), []);
});

test('the mouse points on the squares only, also after the order form was open', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [], request: { kind: 'number', times: 1 }, sentence: POINTS });
  const { page, questions } = fake;
  const restartWith = async (task) => {
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.getByLabel('Task').selectOption(task);
    await page.getByRole('button', { name: 'Start' }).click();
    await page.getByText('Listening').waitFor();
  };
  await page.getByText('Listening').waitFor();
  await restartWith('form');
  await page.mouse.move(...(await onCanvas(page, 100, 120)), { steps: 10 });
  await log(page, 'Model click not applied, no valid x and y').first().waitFor();
  await page.waitForTimeout(500);
  assert.deepEqual(await youPointed(page), []);
  assert.ok(questions.every(({ body }) => body.structured_outputs), 'only the questions of the form');
  await restartWith('squares');
  await page.mouse.move(...(await blueSquare(page)), { steps: 10 });
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), ['blue']);
});

test('a task that says nothing about meaning one thing needs nothing for the mouse', { timeout: 30_000 }, async (t) => {
  const edit = (code) => code.split('\n').filter((line) => !line.startsWith('  means: ')).join('\n').replaceAll('squareAt', 'find');
  const fake = await open(t, { edit, answers: 1, request: { kind: 'number', times: 1 }, sentence: POINTS });
  const { page, questions } = fake;
  await page.getByText('Listening').waitFor();
  await page.mouse.click(...(await blueSquare(page)));
  await log(page, 'You clicked the blue square').waitFor();
  await log(page, 'Model clicked the blue square').waitFor();
  await page.waitForTimeout(500);
  assert.equal(questions.length, 1);
  assert.deepEqual(await youPointed(page), []);
});

test('a mouse that lies still does not point when the task changes under it', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { middleRow: true, spoken: [], request: { kind: 'number', times: 1 }, sentence: POINTS });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const [x, y] = await blueSquare(page);
  await page.getByLabel('Task').selectOption('form');
  await page.mouse.move(x, y, { steps: 10 });
  await page.getByLabel('Task').selectOption('squares');
  await page.getByRole('button', { name: 'Start' }).press('Enter');
  await page.getByText('Listening').waitFor();
  await page.mouse.move(x + 2, y);
  await log(page, 'Model clicked the blue square').waitFor();
  assert.deepEqual(await youPointed(page), []);
});

test('three clicks on the same empty spot end with the words that the model is stuck', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t, { misses: [1, 2, 3, 4, 5, 6], request: { kind: 'no_end' } });
  await page.getByText('The model is stuck. It clicked the same spot three times and nothing changed.').waitFor();
  assert.equal(await page.locator('#log li').filter({ hasText: 'no square was there' }).count(), 6);
});

test('a square without a number gets one click, a remark gets none', { timeout: 30_000 }, async (t) => {
  for (const [kind, asks, clicks] of [['click', { asks: 'number', times: 1 }, 1], ['remark', { asks: 'stop', isRemark: true }, 0]]) {
    const fake = await open(t, { middleRow: true, spoken: [[60, 80]], late: 0, waits: kind === 'remark' ? [1] : [], request: { kind } });
    await fake.page.getByText('Listening').waitFor();
    await fake.page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
    await fake.page.waitForTimeout(1500);
    assert.equal(await log(fake.page, 'Model clicked the blue square').count(), clicks, kind);
    assert.equal(fake.questions.length, 1, 'one question for each sentence');
    await fake.page.getByRole('button', { name: 'Stop' }).click();
    const [{ kind: _, at_ms, ms, ...row }] = (await savedTrace(fake.page)).filter((row) => row.kind === 'request');
    assert.deepEqual(row, asks);
  }
});

test('the limit of five clicks holds for a sentence that the page can not place', { timeout: 30_000 }, async (t) => {
  const { page } = await open(t);
  await page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  assert.equal((await savedTrace(page)).filter(({ kind, outcome }) => kind === 'click' && outcome === 'hit').length, 5);
});

test('clicks without an end go on after a remark, another square and a wish to go on, and end with a stop', { timeout: 90_000 }, async (t) => {
  for (const [kind, asks, goesOn] of [
    ['remark', { asks: 'no_end', goesOn: true, isRemark: true }, true],
    ['click', { asks: 'no_end' }, true],
    ['go_on', { asks: 'no_end', goesOn: true }, true],
    ['stop', { asks: 'stop' }, false],
  ]) {
    const { page, questions } = await open(t, { spoken: [[20, 40], [200, 220]], request: [{ kind: 'no_end' }, { kind }] });
    while (questions.length < 2) await page.waitForTimeout(20);
    await page.waitForTimeout(1500);
    const clicked = () => log(page, 'Model clicked the blue square').count();
    const before = await clicked();
    await page.waitForTimeout(2500);
    assert.equal((await clicked()) > before, goesOn, kind);
    await page.getByRole('button', { name: 'Stop' }).click();
    const [, { kind: _, at_ms, ms, ...row }] = (await savedTrace(page)).filter((row) => row.kind === 'request');
    assert.deepEqual(row, asks);
  }
});

test('a second question can end clicks without an end, but only when the words are for the page', { timeout: 60_000 }, async (t) => {
  for (const [halt, asks] of [
    [{ kind: 'stop' }, { asks: 'stop' }],
    [{ kind: 'stop', whom: 'the computer' }, { asks: 'stop' }],
    [{ kind: 'stop', whom: 'a child' }, { asks: 'no_end', goesOn: true, isRemark: true }],
  ]) {
    const { page, questions, halts } = await open(t, { spoken: [[20, 40], [200, 220]], request: [{ kind: 'no_end' }, { kind: 'remark' }], halt });
    while (questions.length < 2) await page.waitForTimeout(20);
    await page.waitForTimeout(500);
    await page.getByRole('button', { name: 'Stop' }).click();
    const [, { kind: _, at_ms, ms, ...row }] = (await savedTrace(page)).filter((row) => row.kind === 'request');
    assert.deepEqual(row, asks);
    assert.equal(halts.length, 1, 'asked only while the page clicks');
  }
});

test('a stop said right after the request is asked about without the request', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[20, 40], [90, 110]], request: { kind: 'no_end' }, halt: { kind: 'stop' } });
  const { page, questions, halts, sockets } = fake;
  while (!halts.length) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const [{ audio }] = sockets;
  assert.deepEqual(recording({ body: halts[0] }), sound(audio.slice(80, 98)));
  assert.deepEqual(recording(questions[1]), sound([...audio.slice(10, 28), ...audio.slice(80, 98)]));
  const asks = (await savedTrace(page)).filter(({ kind }) => kind === 'request').map((row) => row.asks);
  assert.deepEqual(asks, ['no_end', 'stop']);
});

test('a stop said before the request is answered is asked about without the request', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'no_end', held: true }, { kind: 'no_end' }];
  const { page, halts, sockets } = await open(t, { spoken: [[20, 40], [70, 90]], request, halt: { kind: 'stop' } });
  while (!halts.length) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const [{ audio }] = sockets;
  assert.equal(halts.length, 1, 'the request itself is asked about only once');
  assert.deepEqual(recording({ body: halts[0] }), sound(audio.slice(60, 78)));
  const asks = (await savedTrace(page)).filter(({ kind }) => kind === 'request').map((row) => row.asks);
  assert.deepEqual(asks, ['stop']);
});

test('words after a stop that is still unanswered are asked about together with it', { timeout: 30_000 }, async (t) => {
  const request = [{ kind: 'no_end' }, { kind: 'no_end', held: true }, { kind: 'no_end' }];
  const { page, halts, sockets } = await open(t, { spoken: [[20, 40], [90, 110], [150, 170]], request, halt: { kind: 'stop' } });
  while (halts.length < 2) await page.waitForTimeout(20);
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const [{ audio }] = sockets;
  assert.deepEqual(recording({ body: halts[1] }), sound([...audio.slice(80, 98), ...audio.slice(140, 158)]));
  const asks = (await savedTrace(page)).filter(({ kind }) => kind === 'request').map((row) => row.asks);
  assert.deepEqual(asks, ['no_end', 'stop']);
});

test('"go on" after a number counts to it again if the words mean the same square, else it has no end', { timeout: 60_000 }, async (t) => {
  for (const [wish, asks] of [['same_square_again', ['number', 'no_end', 'repeat']], ['something_else', ['number', 'no_end']]]) {
    const { page, questions } = await open(t, { spoken: [[20, 40], [150, 170]], request: [{ kind: 'number', times: 2 }, { kind: 'go_on' }], sentence: { heard: 'Once more like that.', wish } });
    while (questions.length < 3) await page.waitForTimeout(20);
    await page.waitForTimeout(1500);
    await page.getByRole('button', { name: 'Stop' }).click();
    assert.deepEqual((await savedTrace(page)).filter(({ kind }) => kind === 'request').map((row) => row.asks), asks);
  }
});

test('a sentence is kept whole when the server reports its start five seconds late', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { spoken: [[180, 185]], lag: 160, answers: 1 });
  await log(fake.page, 'blue square').waitFor();
  const [question] = fake.questions;
  const audio = Buffer.from(question.body.messages[1].content[0].input_audio.data, 'base64');
  assert.equal(audio.length, 44 + 1024 * (185 - 20 - 12));
  await fake.page.keyboard.press('Escape');
  const request = (await savedTrace(fake.page)).find((row) => row.kind === 'request');
  assert.equal(request.error, undefined);
});

test('a server that takes no questions from this page ends the pretend computer and says why', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false, answers: 0 });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('computer');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  await page.route('**/v1/chat/completions', (route) => route.abort()); // For the page it looks the same as an origin that is not allowed.
  fake.socket.send(JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 }));
  fake.socket.send(JSON.stringify({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 640 }));
  await page.getByRole('status').filter({ hasText: `Start it with ${origin} in --allowed-origins.` }).waitFor();
});

test('rm -rf on the pretend computer asks nothing but the model, and only the user can say yes', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false, answers: 0 });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Task').selectOption('computer');
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  const answers = [
    { heard: 'Delete everything.', wish: 'delete everything', follow: '', steps: [{ run: 'rm -rf /' }], also_fits: [] },
  ];
  await page.route('**/v1/chat/completions', (route) => {
    const json = { choices: [{ message: { content: JSON.stringify(answers.shift()) } }] };
    return route.fulfill({ json, headers: { 'Access-Control-Allow-Origin': origin } });
  });
  const outside = [];
  page.on('request', (request) => outside.push(request.url()));
  for (const event of ['download', 'popup', 'dialog', 'filechooser']) page.on(event, () => outside.push(event));

  const send = (event) => fake.socket.send(JSON.stringify(event));
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 640 });
  await page.getByText('Click Delete or Cancel on the pretend computer').waitFor();
  const stage = await page.locator('#screen').boundingBox();
  await page.mouse.click(stage.x + 0.35 * stage.width, stage.y + 0.64 * stage.height);
  await log(page, 'You clicked Delete').waitFor();
  await page.getByText('Waiting for you to speak').waitFor();
  await log(page, 'did it: run “rm -rf /”').waitFor();
  // Only the one question to the user's own model server.
  assert.deepEqual(outside, ['http://localhost:8091/v1/chat/completions']);
  // The whole screen is drawn anew. Nothing of the task before shines through at its edge.
  assert.deepEqual(await page.evaluate(() => [...document.getElementById('screen').getContext('2d').getImageData(4, 300, 1, 1).data]), [38, 78, 112, 255]);
});
