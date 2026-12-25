// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../examples/online_serving/realtime_agent_web');
let browser, server, origin;

before(async () => {
  server = http.createServer((request, response) => {
    const file = path.join(APP, request.url === '/' ? 'index.html' : path.basename(request.url));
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

const pointAt = ({ x, y }) => JSON.stringify({ coordinate: [x, y] });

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
    return { x: Math.round((1000 * x) / count / image.width), y: Math.round((1000 * y) / count / image.height) };
  }, url);
}

async function open(t, { speech = true, answers = 100, refusal = null, silent = false, misses = [], waits = [], request = { kind: 'unclear' }, late = 0, missesAfter = Infinity, spoken = [[20, 40]], closes = false, clock = silent, capabilities = { tool_mode: 'declared', supports_image_input: true } } = {}) {
  const page = await browser.newPage();
  t.after(() => page.close());
  const fake = { page, audio: 0, questions: [], notes: [], results: [], types: [], url: null, call: null, socket: null, sockets: [] };
  let screenshot = null;
  let responses = 0;

  fake.call = async () => {
    const id = `call_${++responses}`;
    const missed = misses.includes(responses) || (fake.sockets.length === 1 && fake.audio > missesAfter);
    const item = { type: 'function_call', name: 'click', call_id: id, arguments: pointAt(missed ? { x: 0, y: 0 } : await findBlue(page, screenshot)) };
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
    fake.questions.push({ url: route.request().url(), body: route.request().postDataJSON() });
    if (!request) return;
    if (fake.questions.length <= late) await new Promise((resolve) => (fake.answerLate = resolve));
    const content = `<tool_call>\n${JSON.stringify({ name: 'request', arguments: request })}\n</tool_call>`;
    const headers = { 'Access-Control-Allow-Origin': origin };
    const reply = request.status ? { status: request.status, headers } : { headers, json: { choices: [{ message: { content } }] } };
    await route.fulfill(reply).catch(() => {});
  });
  await page.routeWebSocket(/\/v1\/realtime/, (socket) => {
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
        const turns = heard === fake.sockets[0] ? spoken : [[20, 40]];
        const at = heard.audio.length;
        const start = heard === fake.sockets[0] ? 32 * (at - 10) : 0;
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
  if (clock) await page.clock.install();
  await page.goto(origin);
  await page.getByRole('button', { name: 'Start' }).click();
  return fake;
}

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
  const blue = await findBlue(page, await page.evaluate(() => document.getElementById('screen').toDataURL('image/png')));
  const box = await page.locator('#screen').boundingBox();
  await page.mouse.click(box.x + (box.width * blue.x) / 1000, box.y + (box.height * blue.y) / 1000);
  await log(page, 'You clicked the blue square').waitFor();
  await page.waitForFunction(() => document.getElementById('marker').hidden);
  await page.waitForTimeout(100);
  assert.equal(screenshots(), 2);
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByRole('status').filter({ hasText: 'Stopped' }).waitFor();
  await page.waitForTimeout(100);
  assert.equal(fake.closed, true);
});

test('a click before the session opens does not cost the model its first picture', { timeout: 30_000 }, async (t) => {
  const fake = await open(t, { speech: false, silent: true, clock: false });
  const { page } = fake;
  await page.waitForFunction(() => window.socket?.readyState === WebSocket.OPEN);
  const screenshots = () => fake.types.filter((type) => type === 'conversation.item.create').length;
  const blue = await findBlue(page, await page.evaluate(() => document.getElementById('screen').toDataURL('image/png')));
  const box = await page.locator('#screen').boundingBox();
  await page.mouse.click(box.x + (box.width * blue.x) / 1000, box.y + (box.height * blue.y) / 1000);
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
  const late = { type: 'function_call', name: 'click', call_id: 'late', arguments: pointAt({ x: 500, y: 500 }) };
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
  assert.deepEqual(second.audio.slice(40, 72), first.audio.slice(-32));
  const late = { type: 'function_call', name: 'click', call_id: 'late', arguments: pointAt({ x: 0, y: 0 }) };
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
    assert.deepEqual(second.audio.slice(said.length + 22, said.length + 54), first.audio.slice(-32));
    await page.getByRole('button', { name: 'Stop' }).click();
    await page.waitForTimeout(100);
  });
}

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
  assert.match(fake.notes.filter(Boolean).join(), /^This conversation goes on .* clicked 3 squares for it: 3 blue\. That request still stands/);
  assert.equal(fake.questions.length, 1);
  const [{ url, body }] = fake.questions;
  assert.equal(url, 'http://localhost:8091/v1/chat/completions');
  assert.equal(body.model, 'Qwen/Qwen3-Omni-30B-A3B-Instruct');
  const recording = Buffer.from(body.messages[1].content[0].input_audio.data, 'base64').subarray(44);
  assert.deepEqual(recording, Buffer.concat(first.audio.slice(10, 28).map((audio) => Buffer.from(audio, 'base64'))));
  await page.getByRole('button', { name: 'Stop' }).click();
  const trace = await savedTrace(page);
  const [row] = trace.filter(({ kind }) => kind === 'request');
  assert.equal(row.asks, 'no_end');
  assert.ok(row.ms >= 0);
  assert.deepEqual(trace.filter(({ kind }) => kind === 'restart').map(({ after }) => after), ['wait']);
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

test('with the help turned off the page asks nothing and opens no new conversation', { timeout: 30_000 }, async (t) => {
  const { page, questions, sockets } = await open(t, { misses: [2, 3], waits: [5], request: { kind: 'no_end' } });
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  await page.getByLabel('Help the model').uncheck();
  questions.length = sockets.length = 0;
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByRole('status').filter({ hasText: 'Waiting for you to speak' }).waitFor();
  await page.waitForTimeout(300);
  assert.equal(await log(page, 'clicked the blue square').count(), 2);
  assert.deepEqual([questions.length, sockets.length], [0, 1]);
  await page.getByRole('button', { name: 'Stop' }).click();
  assert.equal((await savedTrace(page)).find(({ kind }) => kind === 'session_ready').help, false);
});

test('an answer about an older recording, or after Stop, is dropped', { timeout: 30_000 }, async (t) => {
  const failed = [];
  const fake = await open(t, { request: { kind: 'stop' }, late: 1, spoken: [[20, 40], [130, 150]], answers: 0 });
  const { page } = fake;
  page.on('requestfailed', (request) => failed.push(request.url()));
  while (fake.questions.length < 2) await page.waitForTimeout(20);
  fake.answerLate();
  await page.waitForTimeout(300);
  await page.getByRole('button', { name: 'Stop' }).click();
  const rows = (await savedTrace(page)).filter(({ kind }) => kind === 'request');
  assert.equal(rows.length, 1);
  assert.equal(failed.length, 1);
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
  assert.equal(await page.locator('#server').evaluate((input) => input.validity.patternMismatch), true);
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
  await page.routeWebSocket(/\/v1\/realtime/, () => (connected = true));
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
  ['a server that never answers', { silent: true }, ({ page }) => page.clock.fastForward(30_000), 'did not open a session.'],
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

test('a refused microphone never opens a connection', { timeout: 30_000 }, async (t) => {
  const page = await browser.newPage();
  t.after(() => page.close());
  let connected = false;
  await page.routeWebSocket(/\/v1\/realtime/, () => (connected = true));
  await page.addInitScript(() => {
    navigator.mediaDevices.getUserMedia = async () => {
      throw new DOMException('Permission denied', 'NotAllowedError');
    };
  });
  await page.goto(origin);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByRole('status').filter({ hasText: 'Permission denied' }).waitFor();
  assert.equal(connected, false);
});

test('the model gets the form ready, the user sends it, and Start then gives an empty form', { timeout: 30_000 }, async (t) => {
  const request = { kind: 'send' };
  const fake = await open(t, { speech: false, answers: 0, request });
  const { page } = fake;
  await page.getByText('Listening').waitFor();
  await page.getByRole('button', { name: 'Stop' }).click();
  const { form } = await import('../../examples/online_serving/realtime_agent_web/form.mjs');
  const { random } = Math;
  t.after(() => (Math.random = random));
  Math.random = () => 0;
  await page.evaluate(() => (Math.random = () => 0));
  await page.getByLabel('Task').selectOption('form');
  const { boxes } = new form.Screen();
  const picture = () => page.evaluate(() => document.getElementById('screen').toDataURL());
  const emptyForm = await picture();
  assert.match(await page.locator('#hint').textContent(), /My name is Ada/);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  assert.deepEqual(fake.session.tools.map((tool) => tool.name), ['click', 'type_text', 'wait']);

  const send = (event) => fake.socket.send(JSON.stringify(event));
  let calls = 0;
  const call = (name, args) =>
    send({ type: 'response.output_item.done', item: { type: 'function_call', name, call_id: `form_${++calls}`, arguments: JSON.stringify(args) } });
  const click = (name) => {
    const { x, y, width } = boxes.find((box) => box.name === name);
    call('click', { coordinate: [Math.round((x + width / 2) / 0.64), Math.round((y + 20) / 0.48)] });
  };
  const steps = [['Name'], ['Name', 'Ada'], ['City'], ['City', 'Paris'], ['Large'], ['Send']];
  while (fake.audio < 20) await page.waitForTimeout(20);
  send({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 640 });
  send({ type: 'response.created', response: {} });
  for (const [name, text] of steps) {
    if (text) call('type_text', { text });
    else click(name);
  }
  send({ type: 'response.done', response: { status: 'completed' } });
  await page.getByText('Check the name and city, then press Send or say what to change').waitFor();
  await log(page, 'typed “Paris” into City').waitFor();
  assert.equal(await log(page, '0.00 s').count(), 0);
  assert.deepEqual(fake.results, [...Array(5).fill(`Done. ${form.reminder}`), `The form is ready, but not sent. Only the user can send it now. ${form.reminder}`]);
  await page.waitForTimeout(600);
  assert.ok(!fake.types.includes('response.create'));
  assert.equal(fake.questions.length, 1);
  assert.match(fake.questions[0].body.structured_outputs.regex, /\(send\|not_send\)/);
  assert.ok(fake.questions[0].body.messages[1].content[0].input_audio.data.length > 1000);
  const ready = await picture();
  send({ type: 'input_audio_buffer.speech_started' });
  await page.getByText('Hearing you').waitFor();
  await page.waitForFunction((old) => document.getElementById('screen').toDataURL() !== old, ready);
  const notReady = await picture();
  request.kind = 'not_send';
  send({ type: 'input_audio_buffer.speech_stopped' });
  send({ type: 'response.created', response: {} });
  click('Send');
  send({ type: 'response.done', response: { status: 'completed' } });
  await log(page, 'click not applied, you had not asked to send the form').waitFor();
  await page.getByText('Waiting for you to speak').waitFor();
  assert.equal(await picture(), notReady);
  assert.ok(!fake.types.includes('response.create'));
  request.status = 500;
  send({ type: 'input_audio_buffer.speech_started' });
  send({ type: 'input_audio_buffer.speech_stopped' });
  send({ type: 'response.created', response: {} });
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
  assert.deepEqual(trace.filter((row) => row.by === 'model').map((row) => row.outcome), [...Array(6).fill('hit'), 'unasked', 'hit']);
  assert.deepEqual(trace.filter((row) => row.kind === 'request').map((row) => row.asks), ['send', 'not_send', 'unclear']);
  assert.deepEqual(trace.filter((row) => row.kind === 'moved').map((row) => row.sent), [...Array(10).fill(false), true]);
  assert.deepEqual(trace.findLast((row) => row.kind === 'moved').values, { Name: 'Ada', City: 'Paris', Size: 'Large' });
  assert.equal(trace.find((row) => row.kind === 'session_ready').task, 'form');
  assert.notEqual(await picture(), emptyForm);
  await page.getByRole('button', { name: 'Start' }).click();
  await page.getByText('Listening').waitFor();
  assert.equal(await picture(), emptyForm);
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
