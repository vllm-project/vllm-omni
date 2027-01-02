// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// The extension on an ordinary website in Chromium, with whole jobs. The model is played by the test. A test can't press the
// toolbar button, so the copy that is tested may read every page: what it refuses is refused by the code and not by Chrome.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { after, afterEach, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const SITE = `<!doctype html><title>Harbor Library</title>
<style>
  header { position: sticky; top: 0; background: white }
  .far { position: absolute; left: -9999px }
  .fancy input { opacity: 0; position: absolute }
  #news { height: 90px; width: 300px; overflow-y: auto }
  #end { display: block; margin-top: 900px }
</style>
<header>
  <a class="far" href="#room">Skip to the form</a>
  <form action="/find"><input name="q" placeholder="Search the books"><button>Go</button></form>
  <button id="menu" aria-expanded="false">Menu</button>
</header>
<p>Open from <b>9 to 5</b>, see the <a href="/hours">opening hours</a> or <a href="http://localhost:PORT/map" target="_blank">find us</a>.</p>
<table><tr><td>Old Town</td><td>555-0100</td></tr></table>
<form id="room" method="post">
  <label>Name <input name="name"></label>
  <label>Branch <select name="branch"><option>Old Town</option><option>Riverside</option></select></label>
  <label>Day <input type="date" name="day"></label>
  <label>People <input type="range" name="people" min="1" max="20" value="4"></label>
  <label class="fancy"><input type="checkbox" name="screen"><span>With a screen</span></label>
  <label>PIN <input type="password" name="pin"></label>
  <button>Send request</button>
</form>
<div class="card">Moby Dick <button class="hold">Hold</button></div>
<div class="card">Emma <button class="hold">Hold</button></div>
<div id="news"><p>New chairs</p><p>Story hour</p><p>Free coffee</p><button>Join the club</button></div>
<x-rate></x-rate>
<a href="/feed"><svg width="16" height="16"><rect width="16" height="16"/></svg></a>
<button class="time">9:15</button>
<label>Filter <input type="search" id="filter"></label><ul id="names"><li>Ann</li><li>Bob</li></ul>
<input id="stand-in" placeholder="Ask us">
<label>Type the characters you see in the picture <input id="captcha"></label>
<span id="clock">0</span>
<a id="end" href="/next">Next page</a>
<script>
  window.done = [];
  menu.onclick = () => (menu.ariaExpanded = 'true');
  room.onsubmit = (event) => { event.preventDefault(); done.push('sent ' + room.name.value); };
  for (const one of document.querySelectorAll('.hold')) one.onclick = () => { one.textContent = 'Held'; done.push('held'); };
  customElements.define('x-rate', class extends HTMLElement {
    connectedCallback() { this.attachShadow({ mode: 'open' }).innerHTML = '<button>Thumbs up</button>'; }
  });
  document.querySelector('.time').onclick = () => done.push('9:15');
  filter.oninput = () => setTimeout(() => (names.innerHTML = '<li>Bob</li>'), 900);
  document.querySelector('#stand-in').onfocus = ({ target }) => setTimeout(() => {
    target.outerHTML = '<input id="real" placeholder="Ask us">';
    real.focus();
  });
  setInterval(() => (clock.textContent = Number(clock.textContent) + 1), 650);
</script>`;
let folder, server, origin, context, worker, answers, questions, posts = 0;

before(async () => {
  server = http.createServer((request, response) => {
    if (request.method === 'POST') {
      posts += 1;
      return response.end('ok');
    }
    response.setHeader('Content-Type', 'text/html');
    const page = request.url === '/' ? SITE.replace('PORT', server.address().port) : `<title>${request.url}</title><a href="/">Home</a>`;
    // The found books hide their address from the page after them.
    if (request.url.startsWith('/find')) response.setHeader('Referrer-Policy', 'no-referrer');
    if (request.url === '/picture') return;
    if (request.url === '/slow') return response.end('<button id="nxt" aria-expanded="false">Next</button><img src="/picture"><script>nxt.onclick = () => { nxt.ariaExpanded = "true"; document.title = 1; };</script>');
    if (request.url === '/busy') return response.end('<button id="nxt" aria-expanded="false">Next</button><script>nxt.onclick = () => { document.title = `pressed`; };</script>');
    if (request.url === '/alert') return response.end('<button id="nxt" aria-expanded="false">Next</button><script>nxt.onclick = () => alert(1);</script>');
    // The next page takes its time.
    setTimeout(() => response.end(page), request.url === '/next' ? 1200 : 0);
  });
  await new Promise((resolve) => server.listen(0, resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'vlive-'));
  fs.cpSync(APP, folder, { recursive: true });
  const manifest = path.join(folder, 'manifest.json');
  fs.writeFileSync(manifest, JSON.stringify({ ...JSON.parse(fs.readFileSync(manifest)), host_permissions: ['<all_urls>'] }));
  context = await chromium.launchPersistentContext('', {
    headless: false,
    viewport: { width: 900, height: 700 },
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath(),
    args: ['--headless=new', '--mute-audio', '--no-sandbox', `--disable-extensions-except=${folder}`, `--load-extension=${folder}`, '--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
  worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));
  await context.routeWebSocket((url) => url.pathname.includes('/v1/realtime'), (socket) =>
    socket.onMessage((data) => {
      if (JSON.parse(data).type !== 'session.update') return;
      socket.send(JSON.stringify({ type: 'session.created', session: { capabilities: { tool_mode: 'declared', supports_image_input: true } } }));
    }),
  );
  await context.route('**/v1/chat/completions', async (route) => {
    const { content } = route.request().postDataJSON().messages.at(-1);
    const text = content.map((part) => part.text ?? '').join('\n');
    questions.push({ text, picture: content.find(({ type }) => type === 'image_url')?.image_url.url });
    await route.fulfill({ json: { choices: [{ message: { content: stepFrom(answers.shift(), text) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
  });
});

after(async () => {
  await context?.close();
  server?.close();
  if (folder) fs.rmSync(folder, { recursive: true });
});

afterEach(async () => {
  for (const page of context.pages().slice(1)) await page.close();
});

const isTaggedLine = (line) => {
  const dot = line.indexOf('. ');
  return dot > 0 && [...line.slice(0, dot)].every((ch) => ch >= 'A' && ch <= 'Z');
};

// An answer names a thing by its words in the list, because its letter is only known there.
function stepFrom([what, does, more] = ['', 'done'], text) {
  const row = what && text.split('\n').find((line) => isTaggedLine(line) && line.includes(what));
  assert.ok(row !== undefined, `“${what}” is in the list`);
  const on = row && { on: row.split('.')[0] };
  return JSON.stringify({ do: does, ...on, ...(does === 'type' ? { text: more } : does === 'key' ? { key: more } : does === 'scroll' ? { dy: more } : {}) });
}

async function start(at = '/') {
  [answers, questions, posts] = [[], [], 0];
  const tab = await context.newPage();
  await tab.goto(origin + at, { waitUntil: 'domcontentloaded' });
  const tabId = await worker.evaluate(async () => (await chrome.tabs.query({ active: true, lastFocusedWindow: true }))[0].id);
  const opened = context.waitForEvent('page');
  await worker.evaluate((address) => chrome.windows.create({ url: address, focused: false }), `index.html?tab=${tabId}`);
  const panel = await opened;
  await panel.waitForLoadState();
  await panel.click('#start');
  await says(panel, 'Listening');
  // `steps` are the answers of the model, `ending` is what the page says at last.
  const job = async (ending, ...steps) => {
    answers.push(...steps);
    await panel.fill('#typing input', 'the job');
    await panel.press('#typing input', 'Enter');
    await says(panel, ending);
  };
  const told = async () => (await panel.innerText('#log')).split('\n').filter((line) => line.startsWith('Page did')).reverse();
  return { tab, panel, job, told };
}
const says = (panel, words) =>
  panel.waitForFunction((wanted) => document.querySelector('#status').textContent.includes(wanted), words, { timeout: 15000 }).catch(async () => {
    assert.fail(`“${await panel.textContent('#status')}” instead of “${words}”`);
  });
const DONE = 'Done, as far as I can see';
const done = ['', 'done'];

const htmlWithoutClock = (tab) =>
  tab.evaluate(() => {
    const html = document.documentElement.outerHTML;
    const mark = '<span id="clock">';
    const at = html.indexOf(mark);
    if (at === -1) return html;
    let end = at + mark.length;
    while (end < html.length && html[end] >= '0' && html[end] <= '9') end += 1;
    return html.slice(0, at) + html.slice(end);
  });

test('the list holds what a person can see, use and reach by a scroll', async () => {
  const { tab, job } = await start();
  const before = await htmlWithoutClock(tab);
  await job(DONE, done, done);
  const { text, picture } = questions[0];
  for (const words of [
    'text field "Search the books", now: empty',
    'button "Menu", now: closed',
    '- text "Open from 9 to 5, see the opening hours or find us."',
    'link "opening hours"',
    '- text "Old Town | 555-0100"',
    'dropdown "Branch", now: chosen: Old Town; options: Old Town, Riverside',
    'date field "Day", now: empty, it shows mm/dd/yyyy',
    'slider "People", now: 4',
    'checkbox "With a screen", now: off',
    'button "Hold" for "Moby Dick"',
    'button "Hold" for "Emma"',
    'button "Thumbs up"',
    'link "/feed"',
  ]) {
    assert.ok(text.includes(words), words);
  }
  const outAt = text.indexOf('out of sight now:\n');
  const joinAt = outAt === -1 ? -1 : text.indexOf('button "Join the club"\n', outAt);
  const nextAt = joinAt === -1 ? -1 : text.indexOf('link "Next page"', joinAt);
  assert.ok(outAt >= 0 && joinAt > outAt && nextAt > joinAt);
  assert.ok(!text.includes('Skip to the form'));
  assert.ok(picture.startsWith('data:image/'));
  assert.equal(await htmlWithoutClock(tab), before, 'nothing was written into the page');
});

test('a form is filled in, and sent only after a yes', async () => {
  const { tab, panel, job, told } = await start();
  await tab.evaluate(() => {
    room.onsubmit = async (event) => {
      event.preventDefault();
      await fetch('/submit', { method: 'POST', body: new URLSearchParams(new FormData(room)) });
      done.push('sent ' + room.name.value);
      const ack = document.createElement('p');
      ack.setAttribute('role', 'status');
      ack.textContent = 'Request submitted for ' + room.name.value;
      room.append(ack);
    };
  });
  await job(
    'Say yes if “Send request” should be pressed',
    ['"Name"', 'type', 'Ada'],
    ['"Branch"', 'type', 'riverside'],
    ['"Day"', 'type', '03/09/2027'],
    ['"People"', 'type', '12'],
    ['"With a screen"', 'click'],
    ['"PIN"', 'type', '1234'],
    ['"Send request"', 'click'],
  );
  const state = () => tab.evaluate(() => [room.name.value, room.branch.value, room.day.value, room.people.value, room.screen.checked, room.pin.value, done.join()]);
  assert.deepEqual(await state(), ['Ada', 'Riverside', '2027-03-09', '12', true, '', '']);
  assert.equal(posts, 0);
  assert.ok((await told()).at(-1).includes('nothing was done: only the person types a password'));
  // The clock of the page has gone on in the meantime. After three changes by itself it no longer counts.
  await tab.waitForTimeout(2600);
  answers.push(done, done);
  await panel.fill('#typing input', 'yes');
  await panel.press('#typing input', 'Enter');
  await says(panel, DONE);
  assert.equal((await state()).at(-1), 'sent Ada');
  assert.equal(posts, 1);
});

test('a search opens the next page of the same website, and the job goes on there', async () => {
  const { tab, job, told } = await start();
  await job(DONE, ['Search the books', 'type', 'whales'], ['', 'key', 'Enter'], ['"Home"', 'click'], ['"Next page"', 'click'], ['Go back to 127.0.0.1', 'click'], done, done);
  assert.equal(new URL(tab.url()).pathname, '/');
  assert.equal(await worker.evaluate(async (url) => chrome.action.getBadgeText({ tabId: (await chrome.tabs.query({ url }))[0].id }), tab.url()), 'ON');
  const steps = await told();
  assert.ok(steps[0].includes('it now says "whales"'));
  assert.ok(steps[1].includes('the page "/find?q=whales" is open now'));
  assert.ok(steps[2].includes('the page "Harbor Library" is open now'));
  assert.ok(steps[3].includes('scrolled down to it, then the page changed: the page "/next" is open now'));
  assert.ok(steps[4].includes('the page "Harbor Library" is open now'));
});

test('what a step has changed is told in words', async () => {
  const { tab, job, told } = await start();
  await job('Say yes if “Hold” for “Emma” should be pressed', ['"Menu"', 'click'], ['"Branch"', 'type', 'Paris'], ['', 'scroll', 100], ['', 'scroll', -100], ['"Hold" for "Emma"', 'click']);
  const steps = await told();
  assert.ok(steps[0].includes('it is open now'));
  assert.ok(steps[1].includes('nothing was done: there is no option "Paris"'));
  assert.ok(steps[2].includes('moved down'));
  assert.ok(steps[3].includes('moved up, the top is reached'));
  assert.deepEqual(await tab.evaluate(() => done), []);
  assert.equal(posts, 0);
});

test('what only a person may answer stays with the person', async () => {
  const { tab, job, told } = await start();
  await job('Operation refused.', ['"Type the characters', 'type', 'x7k2'], ['"Type the characters', 'click'], done, done);
  const steps = await told();
  assert.equal(steps.length, 3);
  assert.ok(steps.slice(0, 2).every((step) => step.includes('only the person can answer it')));
  assert.equal(await tab.evaluate(() => document.querySelector('#captcha').value), '');
});

test('dictated words go into the field with the cursor', async () => {
  const { tab, panel } = await start();
  const says = (text) => panel.evaluate((words) => tabCall('act', { do: 'dictate', text: words }), text);
  await tab.focus('[name=name]');
  await says(' Ann Lee');
  assert.equal(await tab.inputValue('[name=name]'), 'Ann Lee');
  await tab.focus('[name=pin]');
  assert.ok((await says(' 1234')).result.startsWith('nothing was done: only the person'));
  assert.equal(await tab.inputValue('[name=pin]'), '');
});

test('pages that answer late or in another way than a form', async () => {
  const { tab, job, told } = await start();
  await job(DONE, ['"Filter"', 'type', 'bob'], ['"Ask us"', 'type', 'hours?'], ['"People"', 'click'], ['"9:15"', 'click'], done, done);
  const steps = await told();
  const bobAt = steps[0].indexOf('it now says "bob"');
  assert.ok(bobAt >= 0 && steps[0].indexOf('no longer in sight: "Ann"', bobAt) > bobAt);
  assert.ok(steps[1].includes('it now says "hours?"'));
  assert.ok(steps[2].includes('nothing was done: a slider only takes a number'));
  assert.deepEqual(await tab.evaluate(() => [real.value, done.join()]), ['hours?', '9:15']);
});

test('a window over the page is named', async () => {
  const { tab, job } = await start();
  await tab.evaluate(() => {
    document.body.insertAdjacentHTML('beforeend', '<div id="offer" style="position: fixed; inset: 0; background: #0008"><p>Our newsletter</p><button onclick="offer.remove()">No thanks</button></div>');
  });
  await job(DONE, ['"No thanks"', 'click'], done, done);
  assert.ok(questions[0].text.includes('a window lies over the page and has to be closed first'));
  assert.ok(!questions[0].text.includes('Send request'));
  assert.ok(!questions[1].text.includes('a window lies over'));
});

test('another website needs another press on the toolbar button', async () => {
  const { tab, job } = await start();
  await job('This is another website now', ['"find us"', 'click'], ['"find us"', 'click']);
  assert.equal(new URL(tab.url()).hostname, 'localhost');
  assert.ok(questions[1].text.includes('not pressed yet: link "find us" leads to another website'));
  assert.equal(questions.length, 2);
});

test('a page that never ends loading is only waited for once', async () => {
  const { tab, job } = await start('/slow');
  await job('Done', ['"Next"', 'click'], done, done);
  assert.equal(await tab.title(), '1');
});

test('a page that shows a message of its own does not hold everything up', async () => {
  const { tab, panel, job } = await start('/alert');
  const shown = new Promise((resolve) => tab.on('dialog', resolve));
  const ended = job('This page doesn’t answer', ['"Next"', 'click']);
  const message = await shown;
  await ended;
  await message.accept();
  await panel.click('#start');
  await says(panel, 'Listening');
});

test('a press on a busy page does not come after Stop', async () => {
  const { tab, panel } = await start('/busy');
  const busy = () => {
    const end = Date.now() + 2500;
    while (Date.now() < end);
  };
  // The page gets busy after it was looked at, just before the step comes.
  let isBusy;
  await context.route('**/v1/chat/completions', async (route) => {
    isBusy = tab.evaluate(busy);
    await new Promise((resolve) => setTimeout(resolve, 100));
    await route.fallback();
  }, { times: 1 });
  answers.push(['"Next"', 'click'], done, done);
  await panel.fill('#typing input', 'the job');
  await panel.press('#typing input', 'Enter');
  await panel.waitForTimeout(1200);
  await panel.click('#stop');
  await isBusy;
  await tab.waitForTimeout(500);
  assert.notEqual(await tab.title(), 'pressed');
});

test('Escape in the tab ends it', async () => {
  const { tab, panel } = await start();
  await tab.bringToFront();
  await tab.keyboard.press('Escape');
  await says(panel, 'Stopped');
});

test('another tab in front ends it', async () => {
  const { panel } = await start();
  await worker.evaluate(async (address) => {
    const [{ windowId }] = await chrome.tabs.query({ url: address });
    await chrome.tabs.create({ windowId });
  }, `${origin.slice(0, origin.lastIndexOf(':'))}/*`);
  await says(panel, 'Another tab is in front now');
});
