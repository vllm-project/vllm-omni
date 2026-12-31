// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Headless muted Chromium DOM & driver tests for Task 5 (+gamePlay):
// 2-layer 2048 overlay board projection (zero "22" merge ghosts), 170 px cap lift, P1 non-game ALL parity,
// 5 M4 locks + P4 strict chord allowlist, holdMs + releaseAllHeldInputs(), right-click/hover/point+key,
// and <canvas> unapproved purchase/popup/cross-origin navigation blocking.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const { after, before, beforeEach, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const SCRIPTS = ['page_reader.js', 'page_user.js'].map((name) => fs.readFileSync(path.join(APP, name), 'utf8'));
const ALL_FIXES = ['letters', 'map', 'richReader', 'fullText', 'point', 'structuredIO', 'dragZoom', 'gamePlay'];

let browser;
let page;

before(async () => {
  browser = await chromium.launch({
    headless: true,
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath(),
    args: ['--headless=new', '--mute-audio'],
  });
  page = await browser.newPage({ viewport: { width: 900, height: 700 } });
  await page.route('**/*', (route) => route.fulfill({ contentType: 'text/html', body: '<!doctype html>' }));
});

after(async () => {
  await browser?.close();
});

beforeEach(async () => {
  await show('');
});

async function show(html) {
  await page.goto('http://localhost:9/');
  await page.setContent(`<!doctype html><script>window.done = [];</script>${html}`);
  for (const script of SCRIPTS) await page.evaluate(script);
}

const look = (fixes = ALL_FIXES) => page.evaluate((f) => vlive.look(f), fixes);
const sampleSurface = () => page.evaluate(() => vlive.sampleGameSurface());
const act = (step) => page.evaluate((s) => vlive.act({ until: Date.now() + 1000, ...s }), step);

const OVERLAY_2048_HTML = `
<style>
  .hud-bar { display: flex; gap: 12px; margin-bottom: 8px; font-family: sans-serif; }
  .game-board { position: relative; width: 320px; height: 320px; background: #bbada0; }
  .grid-container, .tile-container { position: absolute; inset: 0; }
  .grid-cell, .tile { position: absolute; width: 70px; height: 70px; display: flex; align-items: center; justify-content: center; font-weight: bold; }
  .grid-cell { background: #cdc1b4; }
  .tile { background: #eee4da; z-index: 2; }
</style>
<div class="hud-bar">
  <div class="score-box" role="status">SCORE: <span id="score">48</span></div>
  <div class="best-box" role="status">BEST: 128</div>
  <div class="timer-raw" role="status">01:23</div>
  <div class="timer-labeled" role="status">TIME: 00:45</div>
  <div class="leak-email" role="status">Account: player@example.org</div>
  <div class="leak-token" role="status">Card: 4532999988887777</div>
  <div class="leak-pin" role="status">PIN: ••••4821</div>
</div>
<div class="game-board" id="board2048">
  <div class="grid-container" id="slots"></div>
  <div class="tile-container" id="tiles"></div>
</div>
<script>
  const slots = document.getElementById('slots');
  for (let r = 0; r < 4; r += 1) {
    for (let c = 0; c < 4; c += 1) {
      const cell = document.createElement('div');
      cell.className = 'grid-cell';
      cell.style.left = (8 + c * 78) + 'px';
      cell.style.top = (8 + r * 78) + 'px';
      slots.appendChild(cell);
    }
  }
  const tiles = document.getElementById('tiles');
  function addTile(r, c, val, opts = {}) {
    const t = document.createElement('div');
    t.className = 'tile' + (opts.cls ? ' ' + opts.cls : '');
    t.style.left = (8 + c * 78) + 'px';
    t.style.top = (8 + r * 78) + 'px';
    if (opts.opacity !== undefined) t.style.opacity = String(opts.opacity);
    if (opts.zIndex !== undefined) t.style.zIndex = String(opts.zIndex);
    t.textContent = String(val);
    tiles.appendChild(t);
    return t;
  }
  // Normal tile at (0, 2) = "2"
  addTile(0, 2, '2');
  // Exiting opacity:0 ghost "2" + merged "4" at (1, 3) -> MUST read "4", never "24" or "22"!
  addTile(1, 3, '2', { opacity: 0 });
  addTile(1, 3, '4', { zIndex: 3 });
  // Mid-merge two live tiles at (2, 0): older "2" (zIndex 2) and newer topmost "8" (zIndex 5) -> MUST read "8", never "28"!
  addTile(2, 0, '2', { zIndex: 2 });
  addTile(2, 0, '8', { zIndex: 5 });
  // Equal-zIndex DOM-order tie-break at (3, 2): earlier "2" followed by later "16" at same zIndex -> later "16" MUST win!
  addTile(3, 2, '2', { zIndex: 2 });
  addTile(3, 2, '16', { zIndex: 2 });
  // Higher zIndex earlier in DOM at (3, 3): earlier "32" (zIndex 6) followed by later "2" (zIndex 2) -> "32" MUST win!
  addTile(3, 3, '32', { zIndex: 6 });
  addTile(3, 3, '2', { zIndex: 2 });
</script>
`;

test('2-layer CSS overlay 2048 board projects topmost visible tiles without "22" merge concatenation, lifts 170 px cap, and sanitizes gameHud', async () => {
  await show(OVERLAY_2048_HTML);

  // When gamePlay is OFF: overlay game surface stays inactive
  const offRes = await look(['letters', 'map']);
  const offSample = await sampleSurface();
  assert.equal(offSample.active, false);
  assert.equal(offRes.controls[0].primaryGameRect, undefined);

  // When gamePlay is ON: active surface, 4x4 cells projected, ghost/underneath tiles never concatenated
  const onRes = await look(ALL_FIXES);
  const sample = await sampleSurface();
  assert.equal(sample.active, true);
  assert.equal(sample.rect.isCanvas, false);
  assert.equal(sample.rect.w, 320);
  assert.equal(sample.boardLines.length, 4);

  const cells = onRes.controls.filter((c) => c.kind === 'cell');
  assert.equal(cells.length, 16);
  const cellAt = (r, c) => cells.find((x) => x.of === `row "${r}", column "${c}"`);
  assert.equal(cellAt(1, 3)?.name, '2');
  assert.equal(cellAt(2, 4)?.name, '4', 'opacity:0 ghost tile must be ignored, never concatenated into "24"');
  assert.equal(cellAt(3, 1)?.name, '8', 'topmost zIndex tile wins on overlap, never concatenated into "28"');
  assert.equal(cellAt(4, 3)?.name, '16', 'equal-zIndex tie-break picks later DOM tile');
  assert.equal(cellAt(4, 4)?.name, '32', 'higher-zIndex earlier DOM tile beats lower-zIndex later DOM tile');
  assert.equal(cellAt(1, 1)?.name, '');

  // Sanitized gameHud keeps SCORE & BEST while excluding MM:SS timers and redacting email, 16-digit card number, and PIN
  assert.equal(Array.isArray(onRes.controls[0].gameHud), true);
  assert.equal(onRes.controls[0].gameHud.some((h) => h.includes('SCORE: 48')), true);
  assert.equal(onRes.controls[0].gameHud.some((h) => h.includes('BEST: 128')), true);
  for (const forbidden of ['01:23', '00:45', 'player@example.org', '4532999988887777', '••••4821']) {
    assert.equal(JSON.stringify(onRes.controls[0].gameHud).includes(forbidden), false, `HUD included ${forbidden}`);
  }

  // Lifts 170 px cell cap on large full-viewport game boards (3x3 x 195px cells)
  await show(`
    <div id="big-board" role="region" aria-label="Puzzle Board" style="display:grid;grid-template-columns:repeat(3,195px);grid-template-rows:repeat(3,195px);gap:4px;width:600px;height:600px">
      ${Array.from({ length: 9 }, (_, i) => `<div style="width:195px;height:195px">${i === 4 ? 'X' : ''}</div>`).join('')}
    </div>
  `);
  const bigLook = await look(ALL_FIXES);
  const bigSample = await sampleSurface();
  assert.equal(bigSample.active, true);
  assert.equal(bigLook.controls.filter((c) => c.kind === 'cell').length, 9);
});

test('P1 non-game page parity under ALL fixes (including gamePlay: true): standard forms, tables, and 2x2 link cards keep active===false and enforce !isCursorThere()', async () => {
  await show(`
    <input type="search" aria-label="Search">
    <form onsubmit="done.push('submitted'); return false">
      <input id="comment" aria-label="Comment">
      <button type="submit">Send</button>
    </form>
    <table>
      <thead><tr><th>City</th><th>Price</th></tr></thead>
      <tbody><tr><td>Oslo</td><td>$40</td></tr><tr><td>Rome</td><td>$55</td></tr></tbody>
    </table>
    <div style="display:grid;grid-template-columns:repeat(2,140px);gap:8px">
      <a href="#p1" style="display:block;width:140px;height:90px">Blue Lamp</a>
      <a href="#p2" style="display:block;width:140px;height:90px">Red Chair</a>
      <a href="#p3" style="display:block;width:140px;height:90px">Desk Mat</a>
      <a href="#p4" style="display:block;width:140px;height:90px"> Oak Shelf</a>
    </div>
  `);
  await page.focus('[type=search]');
  const res = await look(ALL_FIXES);
  const sample = await sampleSurface();
  assert.equal(sample.active, false, 'non-game page must have sample.active === false even when gamePlay is in ALL_FIXES');
  assert.equal(res.controls[0].primaryGameRect, undefined);
  assert.equal(res.controls[0].gameHud, undefined);

  // Move cursor after look() -> key MUST still be refused with "the page has changed since you looked" (vlive_web_reader.cjs:318)
  await page.focus('#comment');
  const enterRes = await act({ do: 'key', key: 'Enter' });
  assert.equal(String(enterRes.refused ?? '').startsWith('nothing was done: the page has changed since you looked'), true);
  const wRes = await act({ do: 'key', key: 'w' });
  assert.equal(Boolean(wRes.refused), true);

  // hover is refused on non-game surfaces
  const hoverRes = await act({ do: 'hover', x: 50, y: 50 });
  assert.equal(Boolean(hoverRes.refused), true);

  // With map/richReader OFF, adding 'gamePlay' on a non-game page produces 100% byte-identical controls (zero leaked table cells/drawings)
  const plainLettersOnly = await look(['letters']);
  const gamePlayLettersOnly = await look(['letters', 'gamePlay']);
  assert.deepEqual(gamePlayLettersOnly, plainLettersOnly, 'non-game page with gamePlay:true and map:false must be byte-identical to gamePlay:false');
});

test('M4 5 safety locks + P4 strict chord allowlist + holdMs repeat ticks + releaseAllHeldInputs() on active <canvas> game surface', async () => {
  await show(`
    <div role="status">SCORE: 10</div>
    <canvas id="arcade" width="320" height="240" tabindex="0" style="display:block;width:320px;height:240px"></canvas>
    <button id="buy-btn" type="button">Buy Gems $4.99</button>
    <input id="chat-box" type="text" aria-label="Chat">
    <dialog id="pin-dialog">
      <input id="pin-input" type="password" aria-label="Account PIN">
    </dialog>
    <script>
      const c = document.getElementById('arcade');
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#112233';
      ctx.fillRect(0, 0, 320, 240);
      ctx.fillStyle = '#ffcc00';
      ctx.fillRect(120, 90, 60, 60);
      window.keyLog = [];
      addEventListener('keydown', (e) => window.keyLog.push({ type: 'down', key: e.key, code: e.code, shift: e.shiftKey, ctrl: e.ctrlKey, repeat: e.repeat, target: e.target.id || e.target.tagName }));
      addEventListener('keyup', (e) => window.keyLog.push({ type: 'up', key: e.key, code: e.code, target: e.target.id || e.target.tagName }));
    </script>
  `);

  await look(ALL_FIXES);
  const sample = await sampleSurface();
  assert.equal(sample.active, true);
  assert.equal(sample.rect.isCanvas, true);
  assert.equal(sample.uniformReadback, false);
  assert.equal(Array.isArray(sample.luma16x16) && sample.luma16x16.length === 256, true);

  // 1. Auto-focus <canvas> from body, unlock WASD / Space / Shift+q / Control+z
  assert.equal((await act({ do: 'key', key: 'w' })).refused, undefined);
  assert.equal((await act({ do: 'key', key: 'Space' })).refused, undefined);
  assert.equal((await act({ do: 'key', key: 'Shift+q' })).refused, undefined);
  assert.equal((await act({ do: 'key', key: 'Control+z' })).refused, undefined);

  let log = await page.evaluate(() => window.keyLog.splice(0));
  assert.equal(log.some((e) => e.type === 'down' && e.key === 'w' && e.target === 'arcade'), true);
  assert.equal(log.some((e) => e.type === 'down' && e.key === ' ' && e.code === 'Space'), true);
  assert.equal(log.some((e) => e.type === 'down' && e.key === 'Q' && e.shift === true), true);
  assert.equal(log.some((e) => e.type === 'down' && e.key === 'z' && e.ctrl === true), true);

  // 2. P4 strict chord allowlist: F5, F11, F12, Control+w, Control+f, Control+d, Control+Tab, Control+1, Alt+d, Alt+F4, Meta+r ALL refused
  for (const badChord of ['F5', 'F11', 'F12', 'Control+w', 'Control+f', 'Control+d', 'Control+Tab', 'Control+1', 'Alt+d', 'Alt+F4', 'Meta+r', 'Control+Shift+i']) {
    const r = await act({ do: 'key', key: badChord });
    assert.equal(Boolean(r.refused), true, `expected ${badChord} to be refused`);
  }
  assert.equal((await page.evaluate(() => window.keyLog.length)), 0, 'refused chords must dispatch 0 key events');

  // 3. !isCursorThere() relaxation rules:
  // Focus moved from body -> canvas after look(): ArrowRight allowed, Space/Enter when focus moved to button refused!
  await page.evaluate(() => document.body.focus());
  await look(ALL_FIXES);
  await page.focus('#arcade');
  assert.equal((await act({ do: 'key', key: 'ArrowRight' })).refused, undefined);
  await page.focus('#buy-btn');
  assert.equal(String((await act({ do: 'key', key: 'Space' })).refused ?? '').includes('changed since you looked'), true);
  assert.equal(String((await act({ do: 'key', key: 'Enter' })).refused ?? '').includes('changed since you looked'), true);

  // 4. Editable & PIN focus refusal (0 leaked digits/letters via do:'key', including Shift+<printable> in both DOM and CDP!)
  await page.focus('#chat-box');
  await look(ALL_FIXES);
  for (const k of ['a', 'Shift+a', 'Shift+4', 'Space', 'Shift+Space']) {
    assert.equal(Boolean((await act({ do: 'key', key: k })).refused), true, `DOM ${k} on editable input must be refused`);
    const cdpAttempt = await act({ do: 'key', key: k, __cdp: true });
    assert.equal(Boolean(cdpAttempt.refused), true, `CDP ${k} on editable input must be refused`);
    assert.equal(cdpAttempt.cdp, undefined);
  }
  assert.equal(await page.inputValue('#chat-box'), '');

  await page.evaluate(() => {
    const dlg = document.getElementById('pin-dialog');
    dlg.setAttribute('open', '');
    document.getElementById('pin-input').focus();
  });
  await look(ALL_FIXES);
  assert.equal((await sampleSurface()).dialogCount, 1);
  const pinKey = await act({ do: 'key', key: '4' });
  assert.equal(String(pinKey.refused ?? '').includes('only the person types a password'), true);
  assert.equal(await page.inputValue('#pin-input'), '');
  await page.evaluate(() => {
    document.getElementById('pin-dialog').removeAttribute('open');
    document.getElementById('arcade').focus();
  });

  // 5. holdMs repeat ticks + mid-hold releaseAllHeldInputs() cleanup
  await look(ALL_FIXES);
  await page.evaluate(() => { window.keyLog.length = 0; });
  const holdRes = await act({ do: 'key', key: 'ArrowRight', holdMs: 210 });
  assert.equal(holdRes.refused, undefined);
  log = await page.evaluate(() => window.keyLog.splice(0));
  assert.equal(log.filter((e) => e.type === 'down' && e.repeat === true).length >= 2, true, 'holdMs must emit repeat:true ticks');
  assert.equal(log.at(-1)?.type, 'up', 'holdMs must always finish with keyup');

  const midHold = await page.evaluate(async () => {
    window.keyLog.length = 0;
    const p = vlive.act({ do: 'key', key: 'ArrowLeft', holdMs: 1200, until: Date.now() + 200 });
    await new Promise((r) => setTimeout(r, 90));
    vlive.releaseAllHeldInputs();
    await p;
    return [...window.keyLog];
  });
  assert.equal(midHold.some((e) => e.type === 'down' && e.key === 'ArrowLeft'), true);
  assert.equal(midHold.at(-1)?.type, 'up', 'releaseAllHeldInputs() must dispatch keyup immediately');
});

test('Right-click contextmenu flag, hover, point+key, and <canvas> unapproved PaymentRequest / window.open / cross-origin navigation block (M7)', async () => {
  await show(`
    <div role="status">MINES: 3</div>
    <canvas id="shop-canvas" width="300" height="200" style="display:block;width:300px;height:200px"></canvas>
    <script>
      window.canvasEvents = [];
      const c = document.getElementById('shop-canvas');
      const ctx = c.getContext('2d');
      ctx.fillStyle = '#224466';
      ctx.fillRect(0, 0, 300, 200);
      c.addEventListener('contextmenu', (e) => { e.preventDefault(); window.canvasEvents.push('right:' + e.button); });
      c.addEventListener('mousemove', (e) => window.canvasEvents.push('move:' + Math.round(e.clientX) + ',' + Math.round(e.clientY)));
      addEventListener('keydown', (e) => window.canvasEvents.push('key:' + e.key));
      window.clickMode = 'safe';
      window.PaymentRequest = class FakePaymentRequest {
        show() {
          window.canvasEvents.push('payment_unblocked');
          return Promise.resolve({});
        }
      };
      c.addEventListener('click', () => {
        if (window.clickMode === 'popup') {
          const w = window.open('https://pay.evil.example/checkout', '_blank');
          if (w) window.canvasEvents.push('popup_opened');
        } else if (window.clickMode === 'payment') {
          new window.PaymentRequest().show().catch(() => {});
        } else if (window.clickMode === 'xorigin') {
          const a = document.createElement('a');
          a.href = 'https://pay.evil.example/redirect';
          document.body.appendChild(a);
          a.click();
        } else {
          window.canvasEvents.push('safe_click');
        }
      });
    </script>
  `);

  await look(ALL_FIXES);

  // 1. Right-click dispatches contextmenu with button===2
  const rClick = await act({ do: 'click', x: 80, y: 80, button: 'right' });
  assert.equal(rClick.refused, undefined);

  // 2. Hover & point + key (aim-and-cast moves pointer BEFORE keydown)
  assert.equal((await act({ do: 'hover', x: 110, y: 95 })).refused, undefined);
  await page.evaluate(() => { window.canvasEvents.length = 0; });
  assert.equal((await act({ do: 'key', key: 'e', point: [145, 115] })).refused, undefined);
  const aimSeq = await page.evaluate(() => window.canvasEvents.splice(0));
  const moveIdx = aimSeq.findIndex((s) => s === 'move:145,115');
  const keyIdx = aimSeq.findIndex((s) => s === 'key:e');
  assert.equal(moveIdx >= 0 && keyIdx > moveIdx, true, `expected move before key, got ${JSON.stringify(aimSeq)}`);

  // 3. Canvas free-point click triggering window.open, PaymentRequest.show, or cross-origin anchor click is intercepted & refused!
  for (const mode of ['popup', 'payment', 'xorigin']) {
    await page.evaluate((m) => { window.clickMode = m; window.canvasEvents.length = 0; }, mode);
    const res = await act({ do: 'click', x: 120, y: 90 });
    assert.equal(Boolean(res.refused), true, `expected unconfirmed ${mode} on canvas click to be refused`);
    const evs = await page.evaluate(() => window.canvasEvents);
    assert.equal(evs.includes('popup_opened'), false);
    assert.equal(evs.includes('payment_unblocked'), false);
    assert.equal(page.url().startsWith('http://localhost:9/'), true);
  }
});
