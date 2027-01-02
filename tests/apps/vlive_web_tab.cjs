// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// The extension in Chromium. A test cannot press the toolbar button, so the copy that is tested may read every page:
// what it still refuses is refused by the code and not by Chrome.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { after, before, beforeEach, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
let folder, server, origin, context, worker, connected, asked;

before(async () => {
  server = http.createServer((request, response) => {
    const file = path.join(APP, new URL(request.url, 'http://page').pathname);
    response.setHeader('Content-Type', file.endsWith('.html') ? 'text/html' : 'text/javascript');
    response.end(fs.existsSync(file) ? fs.readFileSync(file) : '');
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'vlive-'));
  fs.cpSync(APP, folder, { recursive: true });
  const edit = (name, change) => fs.writeFileSync(path.join(folder, name), change(fs.readFileSync(path.join(folder, name), 'utf8')));
  edit('manifest.json', (text) => JSON.stringify({ ...JSON.parse(text), host_permissions: ['<all_urls>'] }));
  edit('tasks/practice/chrome_tab.mjs', (text) => text.replaceAll('http://127.0.0.1:7870', origin));
  context = await chromium.launchPersistentContext('', {
    headless: false,
    viewport: { width: 900, height: 700 },
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath(),
    args: ['--headless=new', '--no-sandbox', `--disable-extensions-except=${folder}`, `--load-extension=${folder}`, '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
  worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
  await context.routeWebSocket((url) => String(url).includes('/v1/realtime'), (socket) => connected(socket));
  await context.route('**/v1/chat/completions', (route) => asked(route));
});

after(async () => {
  await context?.close();
  server?.close();
  if (folder) fs.rmSync(folder, { recursive: true });
});

beforeEach(async () => {
  for (const page of context.pages().slice(1)) await page.close();
});

// The page in the tab, and the panel in a window of its own. The model is played by the test: `answers` are its lists and
// its words, in the order in which the page asks for them.
async function start({ url = `${origin}/practice.html`, press = true } = {}) {
  const tab = await context.newPage();
  await tab.goto(url);
  const tabId = await worker.evaluate(async () => (await chrome.tabs.query({ active: true, lastFocusedWindow: true }))[0].id);
  const fake = { tab, tabId, panel: null, socket: null, sent: [], answers: [], questions: [] };
  connected = (socket) => {
    fake.socket = socket;
    socket.onMessage((data) => {
      const event = JSON.parse(data);
      if (event.type !== 'input_audio_buffer.append') fake.sent.push(event);
      if (event.type === 'session.update') {
        socket.send(JSON.stringify({ type: 'session.created', session: { capabilities: { tool_mode: 'declared', supports_image_input: true } } }));
      }
    });
  };
  asked = async (route) => {
    const [, { content }] = route.request().postDataJSON().messages;
    fake.questions.push(content[0]);
    const answer = await fake.answers.shift();
    const words = typeof answer === 'string' ? answer : JSON.stringify({ wish: answer.length ? 'a wish' : 'nothing', steps: answer });
    // The session may have ended in the meantime.
    await route.fulfill({ json: { choices: [{ message: { content: words } }] }, headers: { 'Access-Control-Allow-Origin': '*' } }).catch(() => {});
  };
  const opened = context.waitForEvent('page');
  await worker.evaluate((address) => chrome.windows.create({ url: address, focused: false }), `index.html?tab=${tabId}`);
  const panel = await opened;
  // Start does nothing before the page has loaded its code.
  await panel.waitForLoadState();
  await panel.selectOption('#task', 'tab');
  fake.panel = panel;
  const send = (event) => fake.socket.send(JSON.stringify(event));
  let ms = 0;
  // Two sentences within two seconds are one request.
  fake.speechStarts = (pause = 5000) => send({ type: 'input_audio_buffer.speech_started', audio_start_ms: (ms += pause) });
  fake.speechStops = () => send({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: (ms += 640) });
  fake.say = (...answers) => {
    fake.answers.push(...answers);
    fake.speechStarts();
    fake.speechStops();
  };
  fake.status = () => panel.textContent('#status');
  fake.finished = async (text = 'Waiting for you to speak') => {
    await panel.waitForFunction((wanted) => document.querySelector('#status').textContent === wanted, text, { timeout: 5000 });
  };
  // The page does nothing for a second and a half.
  fake.busy = async () => {
    await tab.evaluate(() => {
      setTimeout(() => {
        const end = performance.now() + 1500;
        while (performance.now() < end);
      }, 50);
    });
    await tab.waitForTimeout(150);
  };
  fake.stop = () => panel.click('#stop');
  fake.chosen = () => tab.$$eval('[aria-pressed="true"]', (all) => all.map((one) => one.textContent).join());
  fake.food = () => tab.$$eval('#list li', (all) => all.map((one) => one.textContent));
  if (press) {
    await panel.click('#start');
    await panel.waitForFunction(() => !['Ready', 'Waiting for the microphone…', 'Connecting…'].includes(document.querySelector('#status').textContent));
  }
  return fake;
}

async function until(check, what) {
  for (let tries = 0; tries < 100; tries += 1) {
    if (await check()) return;
    await new Promise((resolve) => setTimeout(resolve, 50));
  }
  assert.fail(`waited in vain for ${what}`);
}

const add = (food) => ({ add: food, to: 'Food to bring' });

test('the page carries out the list of the model on the practice page', async () => {
  const { say, finished, chosen, food, questions, sent, panel } = await start();
  say([{ press: 'Saturday' }, add('apple cake'), add('cheese')]);
  await finished();
  assert.equal(await chosen(), 'Saturday');
  assert.deepEqual(await food(), ['apple cake', 'cheese']);
  assert.deepEqual(questions, [
    {
      type: 'text',
      text:
        'On the page, in this order: button “Friday”; button “Saturday”; button “Sunday”; text field “Food to bring” ' +
        'with its button “Add”; button “Send”; button “Delete plan”.\nWhat the user said: ',
    },
  ]);
  assert.deepEqual(sent.map(({ type }) => type), ['session.update', 'input_audio_buffer.clear']);
  const logText = await panel.textContent('#log');
  const didAt = logText.indexOf('did it: write “apple cake” into Food to bring');
  assert.ok(didAt !== -1 && logText.includes('is going to press “Saturday”, then write', didAt));
});

for (const [name, after] of [
  ['Send', 'Sent. Well, almost: this is only practice.'],
  ['Delete plan', 'The plan is empty.'],
]) {
  test(`only the user can press ${name}`, async () => {
    const { tab, say, finished, chosen } = await start();
    say([{ press: 'Friday' }, { press: name }, { press: 'Sunday' }]);
    await finished(`Press “${name}” in the tab yourself if you want that. Still to do: press “Sunday”.`);
    assert.equal(await chosen(), 'Friday');
    assert.equal(await tab.textContent('#result'), '');
    await tab.click(`button:text-is("${name}")`);
    assert.equal(await tab.textContent('#result'), after);
  });
}

test('a question is answered in words, with a picture of the page, and nothing is pressed', async () => {
  const { say, finished, chosen, food, questions, panel } = await start();
  say([], 'It is a plan for a picnic.');
  await finished();
  assert.ok(questions[1].image_url.url.startsWith('data:image/jpeg;base64,'));
  assert.ok((await panel.textContent('#log')).includes('Model said “It is a plan for a picnic.”'));
  assert.equal(await chosen(), '');
  assert.deepEqual(await food(), []);
});

test('the page asks again when a step has brought new buttons', async () => {
  const { tab, say, finished, food, questions } = await start();
  await tab.evaluate(() => {
    const add = document.getElementById('add');
    add.hidden = true;
    document.querySelector('fieldset').addEventListener('click', () => (add.hidden = false));
  });
  say([{ press: 'Friday' }], [add('cheese')]);
  await finished();
  assert.deepEqual(await food(), ['cheese']);
  assert.equal(questions.length, 2);
  assert.ok(!questions[0].text.includes('“Add”'));
  const addAt = questions[1].text.indexOf('button “Add”');
  const addNl = addAt === -1 ? -1 : questions[1].text.indexOf('\n', addAt);
  assert.ok(addNl !== -1 && questions[1].text.startsWith('\nAlready done for this request: press “Friday”. ', addNl));
});

test('speech ends the list, and what follows at once belongs to the same request', async () => {
  const { say, answers, speechStarts, speechStops, finished, chosen, food, questions } = await start();
  say([{ press: 'Friday' }, add('cheese')]);
  await until(async () => (await chosen()) === 'Friday', 'the first step');
  speechStarts(1000);
  await new Promise((resolve) => setTimeout(resolve, 1000));
  assert.deepEqual(await food(), []);
  answers.push([{ press: 'Sunday' }]);
  speechStops();
  await finished();
  assert.equal(await chosen(), 'Sunday');
  assert.ok(questions[1].text.includes('Already done for this request: press “Friday”. '));
  assert.deepEqual(await food(), []);
});

test('it refuses every other page', async () => {
  const { status, socket } = await start({ url: `${origin}/index.html` });
  assert.ok((await status()).includes('only on the practice page'));
  assert.equal(socket, null);
});

test('it ends when the tab goes to another page', async () => {
  const { tab, status } = await start();
  await tab.goto(`${origin}/index.html`);
  await until(async () => (await status()).includes('page was left'), 'the end');
});

test('it ends when another tab comes to the front', async () => {
  const { tabId, status } = await start();
  await worker.evaluate(async (tab) => chrome.tabs.create({ windowId: (await chrome.tabs.get(tab)).windowId, url: 'about:blank' }), tabId);
  await until(async () => (await status()).includes('Another tab is in front'), 'the end');
});

for (const [how, end] of [
  ['Stop in the panel', ({ stop }) => stop()],
  ['Esc in the tab', ({ tab }) => tab.keyboard.press('Escape')],
]) {
  test(`${how} ends the list, also while the page is busy`, async () => {
    const fake = await start();
    const { tab, say, busy, finished, chosen } = fake;
    let answer;
    say(new Promise((resolve) => (answer = resolve)));
    await busy();
    const ended = end(fake);
    answer([{ press: 'Saturday' }]);
    await ended;
    await finished('Stopped');
    await tab.waitForTimeout(1500);
    assert.equal(await chosen(), '');
  });
}

test('a step that waited too long for a busy page is not carried out', async () => {
  const { tab, answers, say, busy, finished, chosen, questions } = await start();
  let answer;
  say(new Promise((resolve) => (answer = resolve)));
  await until(() => questions.length === 1, 'the question');
  await busy();
  answer([{ press: 'Saturday' }, { press: 'Sunday' }]);
  await finished('“Saturday” was not used: the page was busy. Still to do: press “Sunday”.');
  await tab.waitForTimeout(500);
  assert.equal(await chosen(), '');
  assert.equal(answers.length, 0);
});

for (const [what, change, why] of [
  ['has got another name', () => document.querySelector('fieldset button').setAttribute('aria-label', 'Delete everything'), 'it is not on the page now'],
  ['is covered', () => document.body.append(Object.assign(document.createElement('div'), { style: 'position: fixed; inset: 0' })), 'it is not on the page now'],
  ['is there twice', () => document.querySelector('fieldset').append(document.querySelector('fieldset button').cloneNode(true)), 'the page has more than one'],
]) {
  test(`a button that ${what} since the question is not pressed`, async () => {
    const { tab, say, finished, chosen, questions } = await start();
    let answer;
    say(new Promise((resolve) => (answer = resolve)));
    await until(() => questions.length === 1, 'the question');
    await tab.evaluate(change);
    answer([{ press: 'Friday' }]);
    await finished(`“Friday” was not used: ${why}.`);
    assert.equal(await chosen(), '');
  });
}

test('text of the user is not replaced', async () => {
  const { tab, say, finished, food } = await start();
  await tab.fill('#food', 'bread and butter');
  say([add('apples')]);
  await finished('“Food to bring” was not used: your own text is in it.');
  assert.equal(await tab.inputValue('#food'), 'bread and butter');
  assert.deepEqual(await food(), []);
});

test('the model can correct its own text in one field after it wrote into another', async () => {
  const { tab, panel, tabId } = await start({ press: false });
  await tab.evaluate(() => document.querySelector('fieldset').append(Object.assign(document.createElement('input'), { ariaLabel: 'Friday' })));
  await tab.evaluate(() => document.querySelector('fieldset button').remove());
  const results = await panel.evaluate(async (id) => {
    const { ChromeTab } = await import('./tasks/practice/chrome_tab.mjs');
    const page = new ChromeTab(id);
    await page.open(() => {});
    const all = [];
    for (const [name, text] of [['Food to bring', 'apples'], ['Friday', 'two'], ['Food to bring', 'pears'], ['Friday', null], ['Saturday', 'x']]) all.push(await page.act(name, text));
    return all;
  }, tabId);
  assert.deepEqual(results, [null, null, null, '“Friday” was not used: it is a text field.', '“Saturday” was not used: it is not a text field.']);
  assert.equal(await tab.inputValue('#food'), 'pears');
});

test('a field that can not hold the text keeps what it had, and the user hears of it', async () => {
  const { tab, panel, tabId } = await start({ press: false });
  await tab.evaluate(() => (document.querySelector('#food').type = 'number'));
  const results = await panel.evaluate(async (id) => {
    const { ChromeTab } = await import('./tasks/practice/chrome_tab.mjs');
    const page = new ChromeTab(id);
    await page.open(() => {});
    return [await page.act('Food to bring', '3'), await page.act('Food to bring', 'three'), await page.act('Food to bring', '4')];
  }, tabId);
  assert.deepEqual(results, [null, '“Food to bring” was not used: the field does not take this text.', null]);
  assert.equal(await tab.inputValue('#food'), '4');
});

test('only the practice page itself is ever seen or used, also when another tab comes to the front', async () => {
  const { panel, tabId } = await start({ press: false });
  const other = () => worker.evaluate(async (id) => chrome.tabs.create({ windowId: (await chrome.tabs.get(id)).windowId, url: 'about:blank' }), tabId);
  await panel.evaluate(async (id) => {
    const { ChromeTab } = await import('./tasks/practice/chrome_tab.mjs');
    globalThis.page = new ChromeTab(id);
    await globalThis.page.open(() => {});
    // The picture is taken, and only then the other tab comes.
    const capture = chrome.tabs.captureVisibleTab.bind(chrome.tabs);
    chrome.tabs.captureVisibleTab = async (...args) => {
      const picture = await capture(...args);
      await new Promise((resolve) => (globalThis.goOn = resolve));
      return picture;
    };
    globalThis.picture = globalThis.page.picture().then(() => 'a picture', (error) => error.message);
  }, tabId);
  await panel.waitForFunction(() => globalThis.goOn);
  await other();
  assert.equal(await panel.evaluate(() => (globalThis.goOn(), globalThis.picture)), 'The practice page is not in front.');
  for (const use of ['controls', 'act', 'picture']) {
    assert.equal(await panel.evaluate((name) => globalThis.page[name]('Friday', null).then(() => 'used', (error) => error.message), use), 'The practice page is not in front.');
  }
});

test('Stop while the tab is being opened leaves it switched off', async () => {
  const { panel, tab, tabId } = await start({ press: false });
  const refused = await panel.evaluate(async (id) => {
    const { TabScreen } = await import('./tasks/practice/task.mjs');
    const screen = new TabScreen({ tabId: id, onMoved() {}, onEnd() {} });
    const attached = screen.attach();
    screen.detach();
    await attached;
    return screen.tab.act('Friday', null);
  }, tabId);
  assert.ok(refused.includes('switched off'));
  assert.equal(await tab.getAttribute('button:text-is("Friday")', 'aria-pressed'), 'false');
  assert.equal(await worker.evaluate((id) => chrome.action.getBadgeText({ tabId: id }), tabId), '');
});

test('nothing gets past the list of names, Stop or Esc, whatever the panel asks for', async () => {
  const { tab, tabId, panel } = await start({ press: false });
  const act = (before, name = 'Friday') =>
    panel.evaluate(
      async ([id, code, wanted]) => {
        const { ChromeTab } = await import('./tasks/practice/chrome_tab.mjs');
        globalThis.tab ??= new ChromeTab(id);
        await globalThis.tab.open(() => {});
        if (code === 'close') globalThis.tab.close();
        if (code === 'Esc') await chrome.scripting.executeScript({ target: { tabId: id }, func: () => document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape', bubbles: true })) });
        return globalThis.tab.act(wanted, null);
      },
      [tabId, before, name],
    );
  assert.ok((await act('close')).includes('switched off'));
  assert.ok((await act('Esc')).includes('switched off'));
  assert.equal(await tab.getAttribute('button:text-is("Friday")', 'aria-pressed'), 'false');
  assert.ok((await act('nothing', 'Send')).startsWith('Press “Send” in the tab yourself'));
  assert.equal(await tab.textContent('#result'), '');
  assert.equal(await act('nothing'), null);
  assert.equal(await tab.getAttribute('button:text-is("Friday")', 'aria-pressed'), 'true');
});
