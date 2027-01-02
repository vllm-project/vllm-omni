// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const path = require('node:path');
const { after, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.mjs': 'text/javascript; charset=utf-8',
  '.js': 'text/javascript; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
};

let browser;
let server;
let origin;

before(async () => {
  server = http.createServer((request, response) => {
    const pathname = new URL(request.url, 'http://127.0.0.1').pathname;
    const rel = pathname === '/' ? 'index.html' : pathname.slice(1);
    const file = path.join(APP, rel);
    if (!file.startsWith(APP) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      return response.writeHead(404).end();
    }
    response.setHeader('Content-Type', MIME[path.extname(file)] || 'application/octet-stream');
    response.end(fs.readFileSync(file));
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;
  browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || undefined,
    args: [
      '--headless=new',
      '--mute-audio',
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
    ],
  });
});

after(async () => {
  await browser?.close();
  server?.close();
});

test('default studio UI keeps single role=status, open settings drawer, reactive voice orb, pulse bar, and verbatim #log innerText', async () => {
  const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  try {
    await page.goto(`${origin}/index.html`, { waitUntil: 'networkidle' });

    // 1. Strict single role="status" invariant
    assert.equal(await page.getByRole('status').count(), 1, 'must have exactly one role="status" element');
    assert.equal(await page.getByRole('status').textContent(), 'Ready');

    // 2. Default desktop load keeps settings drawer open so all 15 controls stay visible
    assert.equal(await page.locator('#settings-drawer').evaluate((el) => el.open), true);
    assert.equal(await page.locator('#task').isVisible(), true);
    assert.equal(await page.locator('#stage').isVisible(), true);

    // 3. Empty #log has empty textContent while sibling #log-empty shows calm placeholder
    assert.equal(await page.locator('#log').textContent(), '');
    assert.equal(await page.locator('#log-empty').isVisible(), true);
    assert.equal(await page.locator('#words').isVisible(), false);

    // 4. Top-bar #studio-model-pill reflects #model human-readable short label
    assert.ok((await page.locator('#studio-model-pill').textContent()).includes('Qwen3-Omni-30B'));
    await page.fill('#model', 'openbmb/MiniCPM-o-5_5');
    await page.locator('#model').dispatchEvent('input');
    assert.ok((await page.locator('#studio-model-pill').textContent()).includes('MiniCPM-o 5.5'));

    // 5. #voice-orb transitions data-state cleanly across status & spoken words updates
    assert.equal(await page.locator('#voice-orb').getAttribute('data-state'), 'idle');

    const setStatus = (txt) => page.evaluate((v) => { document.getElementById('status').textContent = v; }, txt);
    await setStatus('Hearing you…');
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'listening');
    assert.equal(await page.locator('#pulse-mic').getAttribute('data-active'), 'true');

    await setStatus('Working…');
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'working');
    assert.equal(await page.locator('#pulse-screen').getAttribute('data-active'), 'true');

    await setStatus('Shall I send the order now?');
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'confirm');

    await page.evaluate(() => {
      document.getElementById('words').textContent = 'The JR Sagano Line takes 15 minutes from Kyoto Station.';
    });
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'speaking');
    assert.equal(await page.locator('#words').isVisible(), true);
    assert.equal(await page.locator('#pulse-voice').getAttribute('data-active'), 'true');

    await setStatus('Done, as far as I can see. Please look at the page.');
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'done');

    await setStatus('Stopped');
    await page.waitForFunction(() => document.getElementById('voice-orb')?.dataset.state === 'stopped');

    // 6. Prepending <li><b>Who</b> text</li> tags data-who, hides #log-empty, updates pulse/latency, and preserves verbatim innerText
    await page.evaluate(() => {
      const log = document.getElementById('log');
      const add = (who, text) => {
        const li = document.createElement('li');
        const b = document.createElement('b');
        b.textContent = who;
        li.append(b, ` ${text}`);
        log.prepend(li);
      };
      add('You', 'wrote “Open Kyoto guide”');
      add('Page', 'did it: click link “Arashiyama”');
      add('Model', 'clicked blue square, 1.15 s after the server heard you stop');
      add('Voice', 'The JR Sagano Line takes 15 minutes.');
    });
    await page.waitForFunction(() => document.querySelector('#log li')?.dataset.who === 'Voice');
    assert.equal(await page.locator('#log-empty').isVisible(), false);
    assert.equal(await page.locator('#pulse-act').getAttribute('data-active'), 'true');
    assert.equal(await page.locator('#pulse-latency').textContent(), '1.15s');

    const lines = (await page.innerText('#log')).split('\n').map((s) => s.trim()).filter(Boolean);
    assert.equal(lines.some((line) => line.startsWith('Page did it: click link')), true, 'innerText must keep single-line "Page did it: ..."');
    assert.equal(lines.some((line) => line.startsWith('Voice The JR Sagano Line')), true);

    // Clearing #log restores #log-empty while keeping #log textContent === ''
    await page.evaluate(() => document.getElementById('log').replaceChildren());
    await page.waitForFunction(() => !document.getElementById('log-empty')?.hidden);
    assert.equal(await page.locator('#log').textContent(), '');
    assert.deepEqual(errors, []);
  } finally {
    await page.close();
  }
});

test('compact side-panel mode (?compact=1) collapses setup drawer, toggles via #setup-toggle, and hides #stage only on Browser job', async () => {
  const page = await browser.newPage({ viewport: { width: 384, height: 672 } });
  const errors = [];
  page.on('pageerror', (err) => errors.push(err.message));
  try {
    await page.addInitScript(() => {
      globalThis.tabCall = async () => ({ picture: 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII=', scale: 1, part: { x: 0, y: 0, width: 640, height: 480 }, controls: [] });
    });
    await page.goto(`${origin}/index.html?compact=1`, { waitUntil: 'networkidle' });

    assert.equal(await page.locator('#settings-drawer').evaluate((el) => el.open), false, '?compact=1 starts with setup drawer collapsed');
    // Default task right now is 'squares' (since tabId is absent), so #stage starts visible
    assert.equal(await page.locator('#stage').isVisible(), true);

    // Clicking #setup-toggle opens and closes #settings-drawer
    await page.click('#setup-toggle');
    assert.equal(await page.locator('#settings-drawer').evaluate((el) => el.open), true);

    // Selecting 'job' in ?compact=1 hides the redundant #stage thumbnail while keeping orb, pulse, words, typing, and log visible
    await page.selectOption('#task', 'job');
    await page.waitForFunction(() => document.getElementById('stage')?.hidden === true);
    assert.equal(await page.locator('#stage').isVisible(), false);
    assert.equal(await page.locator('#voice-orb').isVisible(), true);
    assert.equal(await page.locator('#typing').isVisible(), true);

    await page.click('#setup-toggle');
    assert.equal(await page.locator('#settings-drawer').evaluate((el) => el.open), false);

    // Switching back to 'squares' restores #stage visibility even in ?compact=1
    await page.click('#setup-toggle');
    await page.selectOption('#task', 'squares');
    await page.waitForFunction(() => document.getElementById('stage')?.hidden === false);
    assert.equal(await page.locator('#stage').isVisible(), true);
    assert.deepEqual(errors, []);
  } finally {
    await page.close();
  }
});

test('per-turn #pulse-latency refreshes across Turns 1..3 and narrow ?tab=<id> sidePanel auto-compacts without horizontal overflow', async () => {
  const narrow = await browser.newPage({ viewport: { width: 356, height: 672 } });
  const wide = await browser.newPage({ viewport: { width: 900, height: 700 } });
  const errors = [];
  narrow.on('pageerror', (err) => errors.push(err.message));
  wide.on('pageerror', (err) => errors.push(err.message));
  try {
    const mockSidePanel = () => {
      globalThis.chrome = {
        sidePanel: { setOptions: async () => {} },
        tabs: {
          onUpdated: { addListener: () => {} },
          onActivated: { addListener: () => {} },
          onRemoved: { addListener: () => {} },
        },
        scripting: { executeScript: async () => [{ result: null }] },
      };
    };
    await narrow.addInitScript(mockSidePanel);
    await wide.addInitScript(mockSidePanel);

    // 1. Real Chrome sidePanel opens index.html?tab=<id> (without &compact=1) at ~340-420px:
    //    must auto-compact, collapse Quick Setup, hide #stage on Browser job, and have 0 horizontal overflow.
    await narrow.goto(`${origin}/index.html?tab=7`, { waitUntil: 'networkidle' });
    assert.equal(await narrow.evaluate(() => document.body.dataset.compact), 'true');
    assert.equal(await narrow.locator('#settings-drawer').evaluate((el) => el.open), false);
    assert.equal(await narrow.locator('#stage').isVisible(), false);
    assert.equal(await narrow.locator('#mic-mode').isVisible(), true, 'Push-to-talk mode selector must stay visible in compact Browser job sidePanel');
    assert.equal(await narrow.locator('#ptt-talk').isVisible(), true, 'Hold-to-talk button must stay visible in compact Browser job sidePanel');
    const noOverflow356 = await narrow.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
    assert.equal(noOverflow356, true, '356px sidePanel must have zero horizontal overflow');

    // Even at Chrome's 320px minimum sidePanel width with a long model name, zero horizontal overflow
    await narrow.setViewportSize({ width: 320, height: 672 });
    const noOverflow320 = await narrow.evaluate(() => document.documentElement.scrollWidth <= window.innerWidth);
    assert.equal(noOverflow320, true, '320px sidePanel must have zero horizontal overflow');

    // 2. Wide ?tab=<id> window (900x700, used in vlive_web_tab.cjs / vlive_web_site.cjs) stays non-compact with open drawer
    await wide.goto(`${origin}/index.html?tab=7`, { waitUntil: 'networkidle' });
    assert.equal(await wide.evaluate(() => document.body.dataset.compact), 'false');
    assert.equal(await wide.locator('#settings-drawer').evaluate((el) => el.open), true);

    // 3. Per-turn #pulse-latency refreshes cleanly on every new turn instead of freezing on Turn 1
    const prependLog = (who, text) =>
      narrow.evaluate(([w, t]) => {
        const li = document.createElement('li');
        const b = document.createElement('b');
        b.textContent = w;
        li.append(b, ` ${t}`);
        document.getElementById('log').prepend(li);
      }, [who, text]);

    // Turn 1: fast (~0.1s)
    await narrow.evaluate(() => { document.getElementById('status').textContent = 'Working…'; });
    await narrow.waitForTimeout(110);
    await prependLog('Page', 'did it: click link “Arashiyama”');
    const turn1Lat = await narrow.locator('#pulse-latency').textContent();
    assert.notEqual(turn1Lat, '—');
    const turn1Sec = Number.parseFloat(turn1Lat);
    assert.ok(turn1Sec >= 0.1 && turn1Sec < 0.35, `expected ~0.1-0.2s on Turn 1, got ${turn1Lat}`);

    // Extra Page step inside Turn 1 keeps Turn 1's first-action latency steady
    await narrow.waitForTimeout(320);
    await prependLog('Page', 'did it: scroll down');
    assert.equal(await narrow.locator('#pulse-latency').textContent(), turn1Lat);

    // Turn 2: slower (~0.4-0.5s) triggered via Hearing you… -> Working…
    await narrow.evaluate(() => { document.getElementById('status').textContent = 'Hearing you…'; });
    await narrow.evaluate(() => { document.getElementById('status').textContent = 'Working…'; });
    await narrow.waitForTimeout(420);
    await prependLog('Page', 'did it: open_tab https://www.openstreetmap.org');
    const turn2Lat = await narrow.locator('#pulse-latency').textContent();
    const turn2Sec = Number.parseFloat(turn2Lat);
    assert.ok(turn2Sec >= 0.35, `Turn 2 must refresh #pulse-latency instead of freezing at ${turn1Lat} (got ${turn2Lat})`);

    // Turn 3: triggered via a new [You] log item (typed job) -> fast (~0.1s)
    await narrow.evaluate(() => { document.getElementById('status').textContent = 'Waiting for you to speak'; });
    await prependLog('You', 'wrote “Play 2048”');
    await narrow.waitForTimeout(110);
    await prependLog('Page', 'did it: key ArrowDown');
    const turn3Lat = await narrow.locator('#pulse-latency').textContent();
    const turn3Sec = Number.parseFloat(turn3Lat);
    assert.ok(turn3Sec < turn2Sec, `Turn 3 must refresh back down from ${turn2Lat} (got ${turn3Lat})`);

    assert.deepEqual(errors, []);
  } finally {
    await narrow.close();
    await wide.close();
  }
});
