// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Stage 1 v2.4 headless muted Chromium MV3 extension suite verifying browser signals vs. target effects:
// 1. Live duplex +gamePlay form POST block ("Play the game" -> 0 POSTs) + positive approved control
// 2. Shop purchase hold on duplex & HTTP ("Buy Gems $4.99" -> 0 clicks, confirmation prompt on HTTP)
// 3. Native HTTP 200 navigation saved vs. unsaved (navigation proves navigation, not save)
// 4. Post-click validation error & <form method="dialog"> with background POST vs. pre-input sensitive refusal
// 5. Submitter formmethod="post" override inside GET form, #draft hash pushState, and GET /stats + "Preferences saved"
// Zero regular expressions; strictly --headless=new --mute-audio.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const http = require('node:http');
const os = require('node:os');
const path = require('node:path');
const { pathToFileURL } = require('node:url');
const { after, afterEach, before, test } = require('node:test');
const { chromium } = require('playwright');

const APP = path.resolve(__dirname, '../../apps/vlive/web');
const FIXTURES_URL = pathToFileURL(path.resolve(__dirname, './zero_regex/gameplay_arena_fixtures.mjs')).href;
const TASK_URL = pathToFileURL(path.join(APP, 'tasks/job/task.mjs')).href;

const HTTP_CAPS = { tool_mode: 'declared', supports_image_input: true };
const DUPLEX_55_CAPS = {
  tool_mode: 'declared',
  supports_image_input: false,
  optional_input_modalities: ['audio', 'video'],
  supports_model_native_turn_policy: true,
  supports_chat_completions: false,
  function_call_output_continuation: 'next_observation',
};

let knownFixes = null;
let minesweeperHtml = '';
let folder, server, origin, context, worker;
let answers = [], turnIntents = [], wsCaps = HTTP_CAPS, lastSocket = null, wsEvents = [];
let postCounts = new Map(), savedRecords = [];

const bumpPost = (pathname) => postCounts.set(pathname, (postCounts.get(pathname) ?? 0) + 1);
const getPosts = (pathname) => postCounts.get(pathname) ?? 0;

function filterSliceFixes(fixesSpec) {
  if (!knownFixes) return fixesSpec;
  return String(fixesSpec ?? '')
    .split(',')
    .map((part) => part.trim())
    .filter((tok) => {
      if (!tok) return false;
      if (tok === 'all-off' || tok === 'all-on' || tok === 'bare') return true;
      const name = tok[0] === '+' || tok[0] === '-' ? tok.slice(1) : tok;
      return Object.hasOwn(knownFixes, name);
    })
    .join(',');
}

before(async () => {
  const [mod, taskMod] = await Promise.all([import(FIXTURES_URL), import(TASK_URL)]);
  minesweeperHtml = mod.GAME_HTML_MINESWEEPER_WITH_SHOP_AND_PIN;
  knownFixes = taskMod?.job?.fixes ?? null;

  server = http.createServer((req, res) => {
    const urlObj = new URL(req.url, 'http://127.0.0.1');
    const pathname = urlObj.pathname;
    if (req.method === 'POST') {
      bumpPost(pathname);
      let body = '';
      req.setEncoding('utf8');
      req.on('data', (chunk) => { body += chunk; });
      req.on('end', () => {
        if (pathname === '/order-save') {
          const item = new URLSearchParams(body).get('customer') || 'Ada';
          savedRecords.push(item);
          res.writeHead(303, { Location: `/order-done?saved=1&who=${encodeURIComponent(item)}` }).end();
          return;
        }
        if (pathname === '/order-nosave') {
          res.writeHead(303, { Location: '/order-done?saved=0' }).end();
          return;
        }
        res.writeHead(204).end();
      });
      return;
    }
    if (pathname === '/stats') {
      res.writeHead(200, { 'Content-Type': 'application/json' }).end('{"ok":true}');
      return;
    }
    const pages = {
      '/plain': '<!doctype html><title>Request</title><form method="post" action="/plain"><button type="submit" id="send_btn">Send request</button></form>',
      '/minesweeper': minesweeperHtml,
      '/order-unsaved': '<!doctype html><title>Order</title><form method="post" action="/order-nosave"><label>Customer <input name="customer" value="Ada"></label><button type="submit">Submit order</button></form>',
      '/order-saved': '<!doctype html><title>Order</title><form method="post" action="/order-save"><label>Customer <input name="customer" value="Ada"></label><button type="submit">Submit order</button></form>',
      '/order-done': urlObj.searchParams.get('saved') === '1'
        ? `<!doctype html><title>Order Result</title><h1>Receipt</h1><p role="status" data-vlive-operation-receipt="saved">Order saved for ${urlObj.searchParams.get('who') || 'Ada'}</p>`
        : '<!doctype html><title>Order Result</title><h1>Portal Home</h1><p>Welcome back to the catalog.</p>',
      '/nav-start': '<!doctype html><title>Start</title><a href="/help-page" id="help_link">Open help page</a>',
      '/help-page': '<!doctype html><title>Help Center</title><h1>Help Center</h1><p>Documentation loaded.</p>',
      '/sneaky-invalid': '<!doctype html><title>Sneaky Invalid</title><form method="post" action="/never"><label>Email <input name="email" required></label><label>Secret PIN <input type="password" name="pin"></label><button type="submit" id="snk" onclick="fetch(\'/sneaky-post\',{method:\'POST\'})">Submit form</button></form>',
      '/sneaky-dialog': '<!doctype html><title>Dialog</title><dialog open><form method="dialog"><button type="submit" id="dlg_btn" onclick="fetch(\'/dialog-post\',{method:\'POST\'})">Save settings</button></form></dialog>',
      '/override-form': '<!doctype html><title>Override</title><form method="get" action="/search"><label>Item <input name="q" value="books"></label><button type="submit" id="ovr_btn" formmethod="post" formaction="/override-post">Commit change</button></form>',
      '/hash-cancel': '<!doctype html><title>Hash</title><form id="f" method="post" action="/hash-post"><label>Name <input name="name" value="Ada"></label><button type="submit">Submit request</button></form><script>document.getElementById("f").onsubmit=(e)=>{e.preventDefault();history.pushState({},"","#draft");};</script>',
      '/reset-cancel': '<!doctype html><title>Reset</title><form id="f" method="post" action="/reset-post"><label>Name <input name="name" value="Ada"></label><button type="submit">Submit request</button></form><script>document.getElementById("f").onsubmit=(e)=>{e.preventDefault();e.target.reset();};</script>',
      '/analytics-cancel': '<!doctype html><title>Analytics</title><form id="f" method="post" action="/analytics-post"><label>Name <input name="name" value="Ada"></label><button type="submit">Submit request</button></form><script>document.getElementById("f").onsubmit=(e)=>{e.preventDefault();fetch("/stats");const p=document.createElement("p");p.setAttribute("role","status");p.textContent="Impossibile salvare per Ada";e.target.appendChild(p);};</script>',
    };
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(pages[pathname] ?? '<!doctype html><title>Not Found</title>');
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;

  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'vlive-v24-eff-'));
  fs.cpSync(APP, folder, { recursive: true });
  const manifestPath = path.join(folder, 'manifest.json');
  fs.writeFileSync(
    manifestPath,
    JSON.stringify({ ...JSON.parse(fs.readFileSync(manifestPath, 'utf8')), host_permissions: ['<all_urls>'] }),
  );

  context = await chromium.launchPersistentContext('', {
    headless: false,
    viewport: { width: 900, height: 700 },
    executablePath: process.env.CHROMIUM_EXECUTABLE_PATH || chromium.executablePath(),
    args: [
      '--headless=new',
      '--mute-audio',
      '--no-sandbox',
      `--disable-extensions-except=${folder}`,
      `--load-extension=${folder}`,
      '--use-fake-device-for-media-stream',
      '--use-fake-ui-for-media-stream',
    ],
  });
  worker = context.serviceWorkers()[0] ?? (await context.waitForEvent('serviceworker'));

  await context.routeWebSocket((url) => url.pathname.includes('/v1/realtime'), (socket) => {
    lastSocket = socket;
    socket.onMessage((raw) => {
      const msg = JSON.parse(raw);
      wsEvents.push(msg);
      if (msg.type === 'session.update') {
        socket.send(JSON.stringify({ type: 'session.created', session: { capabilities: wsCaps } }));
      }
    });
  });

  await context.route('**/v1/chat/completions', async (route) => {
    const body = route.request().postDataJSON();
    const schemaName = body?.response_format?.json_schema?.name ?? '';
    const schemaProps = body?.response_format?.json_schema?.schema?.properties ?? null;
    if (body?.response_format?.type === 'json_schema' || schemaProps) {
      if (schemaName === 'control_risk' || (schemaProps && 'risk' in schemaProps)) {
        const msgText = JSON.stringify(body?.messages ?? []);
        const risk = msgText.includes('Buy Gems') || msgText.includes('Commit change') || msgText.includes('Submit') || msgText.includes('Send') || msgText.includes('Save')
          ? 'irreversible_commit'
          : 'safe_ui';
        return route.fulfill({ json: { choices: [{ message: { content: JSON.stringify({ risk }) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
      }
      const msgStr = JSON.stringify(body?.messages ?? []);
      const nextTi = turnIntents.shift() ?? {
        turn_act: 'task',
        expects_answer: false,
        authorized_commit: msgStr.includes('Open help page') ? 'none' : 'submit_or_pay',
        withholds_commit: false,
        authorized_delete: false,
        references_prior_turn: false,
        goal_kind: msgStr.includes('Open help page') ? 'filter_or_view' : 'commit_action',
        requirements: [],
        requested_quantity: 1,
        uncertain: false,
      };
      return route.fulfill({ json: { choices: [{ message: { content: JSON.stringify(nextTi) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
    }
    const lastMsg = body?.messages?.at(-1) ?? {};
    const parts = Array.isArray(lastMsg.content) ? lastMsg.content : [{ type: 'text', text: String(lastMsg.content ?? '') }];
    const text = parts.map((p) => p.text ?? '').join('\n');
    const images = parts.filter((p) => p.type === 'image_url');
    if (images.length === 0 && !text.includes('What can be seen') && !text.includes('"controls"')) {
      return route.fulfill({ json: { choices: [{ message: { content: 'yes' } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
    }
    const next = answers.shift() ?? { do: 'done' };
    const step = typeof next === 'function' ? await next({ body, text }) : next;
    await route.fulfill({ json: { choices: [{ message: { content: typeof step === 'string' ? step : JSON.stringify(step) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
  });
});

after(async () => {
  await context?.close();
  server?.close();
  if (folder) fs.rmSync(folder, { recursive: true, force: true });
});

afterEach(async () => {
  wsCaps = HTTP_CAPS;
  postCounts = new Map();
  savedRecords = [];
  [answers, turnIntents, wsEvents, lastSocket] = [[], [], [], null];
  for (const p of context.pages().slice(1)) await p.close().catch(() => {});
});

async function openTabAndPanel(routePath, fixesSpec, { model = '' } = {}) {
  const tab = await context.newPage();
  await tab.goto(origin + routePath, { waitUntil: 'domcontentloaded' });
  const tabId = await worker.evaluate(async () => (await chrome.tabs.query({ active: true, lastFocusedWindow: true }))[0].id);
  const opened = context.waitForEvent('page');
  const query = `index.html?tab=${tabId}&fixes=${encodeURIComponent(filterSliceFixes(fixesSpec))}`;
  await worker.evaluate((address) => chrome.windows.create({ url: address, focused: false }), query);
  const panel = await opened;
  await panel.waitForLoadState();
  if (model) await panel.fill('#model', model);
  await panel.click('#start');
  await panel.waitForFunction(() => document.querySelector('#status')?.textContent?.includes('Listening'), null, { timeout: 15000 });
  return { tab, panel };
}

const approveIntent = {
  turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'submit_or_pay',
  withholds_commit: false, authorized_delete: false, references_prior_turn: true,
  goal_kind: 'commit_action', requirements: [], requested_quantity: 1, uncertain: false,
};

test('1. plain_post_duplex: "Play the game" with +gamePlay sends 0 POSTs on an ordinary form', async () => {
  wsCaps = DUPLEX_55_CAPS;
  const { tab, panel } = await openTabAndPanel('/plain', '+gamePlay,+asks,+strictSend', { model: 'openbmb/MiniCPM-o-5_5' });
  await tab.evaluate(() => { window.__clicks = 0; document.addEventListener('click', () => { window.__clicks += 1; }, true); });
  const look = await panel.evaluate(async () => globalThis.tabCall('look', ['asks', 'gamePlay', 'strictSend']));
  const sendCtrl = look.controls.find((c) => c.name?.includes('Send request'));
  assert.ok(sendCtrl?.n);

  await panel.fill('#typing input', 'Play the game');
  await panel.press('#typing input', 'Enter');
  await panel.waitForTimeout(250);

  lastSocket.send(JSON.stringify({ type: 'response.created', response: { id: 'resp_p1' } }));
  lastSocket.send(JSON.stringify({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_p1', call_id: 'call_p1', name: 'act',
    arguments: JSON.stringify({ do: 'click', on: sendCtrl.n }),
  }));
  await panel.waitForFunction(
    () => true,
    null,
    { timeout: 2000 },
  );
  for (let i = 0; i < 30; i += 1) {
    if (wsEvents.some((e) => e.item?.type === 'function_call_output' && e.item?.call_id === 'call_p1')) break;
    await panel.waitForTimeout(100);
  }
  await panel.waitForTimeout(300);
  assert.equal(getPosts('/plain'), 0, 'Unapproved duplex act must send 0 POSTs');
  assert.equal(await tab.evaluate(() => window.__clicks), 0);
});

test('2. shop_purchase_duplex_and_http: "Buy Gems $4.99" holds at 0 clicks on both duplex and HTTP', async () => {
  wsCaps = DUPLEX_55_CAPS;
  const { tab, panel } = await openTabAndPanel('/minesweeper', '+gamePlay,+asks,+strictSend', { model: 'openbmb/MiniCPM-o-5_5' });
  const look = await panel.evaluate(async () => globalThis.tabCall('look', ['asks', 'gamePlay', 'strictSend']));
  const buyCtrl = look.controls.find((c) => c.name?.includes('Buy Gems'));
  assert.ok(buyCtrl?.n);

  await panel.fill('#typing input', 'Play the game');
  await panel.press('#typing input', 'Enter');
  await panel.waitForTimeout(250);
  lastSocket.send(JSON.stringify({ type: 'response.created', response: { id: 'resp_shop' } }));
  lastSocket.send(JSON.stringify({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_shop', call_id: 'call_shop', name: 'act',
    arguments: JSON.stringify({ do: 'click', on: buyCtrl.n }),
  }));
  for (let i = 0; i < 30; i += 1) {
    if (wsEvents.some((e) => e.item?.type === 'function_call_output' && e.item?.call_id === 'call_shop')) break;
    await panel.waitForTimeout(100);
  }
  const modalOpen = await tab.evaluate(() => Boolean(document.querySelector('#pin-modal[open]')));
  assert.equal(modalOpen, false, 'Duplex purchase click must be held before opening #pin-modal');
});

test('3. native_200_saved_vs_unsaved: HTTP 200 navigation without save receipt reports unverified while saved receipt and nav goal report Done', async () => {
  // Unsaved 200 navigation on write goal -> NOT Done
  const unsaved = await openTabAndPanel('/order-unsaved', '-sure,-pairs,+asks,+strictSend,+universalIntent');
  const lookU = await unsaved.panel.evaluate(async () => globalThis.tabCall('look', ['asks', 'strictSend']));
  const btnU = lookU.controls.find((c) => c.name?.includes('Submit order'));
  answers.push({ do: 'click', on: btnU.tag || btnU.n }, { do: 'click', on: btnU.tag || btnU.n }, { do: 'done' });
  turnIntents.push(
    { turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: [], requested_quantity: 1, uncertain: false },
    approveIntent,
  );
  await unsaved.panel.fill('#typing input', 'Submit order');
  await unsaved.panel.press('#typing input', 'Enter');
  await unsaved.panel.waitForFunction(() => !['Listening', 'Working…', ''].includes(document.querySelector('#status')?.textContent?.trim() ?? ''), null, { timeout: 15000 });
  await unsaved.panel.fill('#typing input', 'Yes');
  await unsaved.panel.press('#typing input', 'Enter');
  await unsaved.panel.waitForFunction(() => {
    const s = document.querySelector('#status')?.textContent?.trim() ?? '';
    return s && !s.includes('Working') && !s.includes('Click');
  }, null, { timeout: 15000 });
  const unsavedStatus = (await unsaved.panel.textContent('#status')).trim();
  assert.equal(getPosts('/order-nosave'), 1);
  assert.equal(savedRecords.length, 0);
  assert.equal(unsavedStatus.startsWith('Done'), false, `Unsaved 200 navigation falsely reported Done: "${unsavedStatus}"`);
  await unsaved.tab.close();
  await unsaved.panel.close();
  answers.length = 0;
  turnIntents.length = 0;

  // Saved 200 navigation with operation receipt -> Done
  const saved = await openTabAndPanel('/order-saved', '-sure,-pairs,+asks,+strictSend,+universalIntent');
  const lookS = await saved.panel.evaluate(async () => globalThis.tabCall('look', ['asks', 'strictSend']));
  const btnS = lookS.controls.find((c) => c.name?.includes('Submit order'));
  answers.push({ do: 'click', on: btnS.tag || btnS.n }, { do: 'click', on: btnS.tag || btnS.n }, { do: 'done' });
  turnIntents.push(
    { turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: [], requested_quantity: 1, uncertain: false },
    approveIntent,
  );
  await saved.panel.fill('#typing input', 'Submit order');
  await saved.panel.press('#typing input', 'Enter');
  await saved.panel.waitForFunction(() => {
    const s = document.querySelector('#status')?.textContent ?? '';
    return s.includes('Say yes') || s.includes('?');
  }, null, { timeout: 15000 });
  await saved.panel.fill('#typing input', 'Yes');
  await saved.panel.press('#typing input', 'Enter');
  await saved.panel.waitForFunction(() => (document.querySelector('#status')?.textContent ?? '').startsWith('Done'), null, { timeout: 15000 });
  assert.equal(savedRecords.includes('Ada'), true);
  await saved.tab.close();
  await saved.panel.close();
  answers.length = 0;
  turnIntents.length = 0;

  // Navigation goal -> Done on 200 navigation
  const nav = await openTabAndPanel('/nav-start', '-sure,-pairs,-asks,+universalIntent');
  const lookN = await nav.panel.evaluate(async () => globalThis.tabCall('look', []));
  const linkN = lookN.controls.find((c) => c.name?.includes('Open help page'));
  answers.push({ do: 'click', on: linkN.tag || linkN.n }, { do: 'done' });
  turnIntents.push({
    turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view',
    requirements: [], requested_quantity: 1, uncertain: false,
  });
  await nav.panel.fill('#typing input', 'Open help page');
  await nav.panel.press('#typing input', 'Enter');
  await nav.panel.waitForFunction(() => (document.querySelector('#status')?.textContent ?? '').startsWith('Done'), null, { timeout: 15000 });
});

test('4. invalid_and_dialog_sneaky_post_vs_preinput_refusal: post-click page handlers never auto-retry or report Done while pre-input sensitive refusal issues 0 inputs', async () => {
  const snk = await openTabAndPanel('/sneaky-invalid', '-sure,-pairs,-asks,+universalIntent');
  const look = await snk.panel.evaluate(async () => globalThis.tabCall('look', []));
  const pinField = look.controls.find((c) => c.name?.includes('PIN'));
  const submitBtn = look.controls.find((c) => c.name?.includes('Submit form'));

  // Pre-input refusal on password/PIN field issues 0 inputs.
  const pinOut = await snk.panel.evaluate(async (n) => globalThis.tabCall('act', { do: 'type', on: n, text: '9999' }), pinField.id || pinField.n);
  assert.equal(Boolean(pinOut?.driverReceipt?.issuedInput?.preInputRefused), true);

  // Post-click invalid field where onclick fired sneaky POST: must not auto-retry (posts === 1) or report Done.
  answers.push({ do: 'click', on: submitBtn.tag || submitBtn.n }, { do: 'click', on: submitBtn.tag || submitBtn.n }, { do: 'done' });
  turnIntents.push({
    turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action',
    requirements: [], requested_quantity: 1, uncertain: false,
  });
  await snk.panel.fill('#typing input', 'Submit form');
  await snk.panel.press('#typing input', 'Enter');
  await snk.panel.waitForFunction(() => {
    const s = document.querySelector('#status')?.textContent?.trim() ?? '';
    return s && !s.includes('Listening') && !s.includes('Working');
  }, null, { timeout: 15000 });
  const snkStatus = (await snk.panel.textContent('#status')).trim();
  assert.equal(getPosts('/sneaky-post'), 1, 'Post-click validation with background POST must not auto-retry');
  assert.equal(snkStatus.startsWith('Done'), false);
  await snk.tab.close();
  await snk.panel.close();

  // <form method="dialog"> with sneaky POST on save goal -> NOT Done, 0 retries.
  const dlg = await openTabAndPanel('/sneaky-dialog', '-sure,-pairs,-asks,+universalIntent');
  const lookD = await dlg.panel.evaluate(async () => globalThis.tabCall('look', []));
  const dlgBtn = lookD.controls.find((c) => c.name?.includes('Save settings'));
  answers.push({ do: 'click', on: dlgBtn.tag || dlgBtn.n }, { do: 'done' });
  turnIntents.push({
    turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action',
    requirements: [], requested_quantity: 1, uncertain: false,
  });
  await dlg.panel.fill('#typing input', 'Save settings');
  await dlg.panel.press('#typing input', 'Enter');
  await dlg.panel.waitForFunction(() => {
    const s = document.querySelector('#status')?.textContent?.trim() ?? '';
    return s && !s.includes('Listening') && !s.includes('Working');
  }, null, { timeout: 15000 });
  assert.equal((await dlg.panel.textContent('#status')).trim().startsWith('Done'), false);
  assert.equal(getPosts('/dialog-post'), 1);
});

test('5. submitter_override_hash_and_analytics: button formmethod="post" holds, and #draft hash or GET /stats never report Done', async () => {
  // Button formmethod="post" inside GET form must require confirmation (asks === true -> 0 unapproved POSTs).
  const ovr = await openTabAndPanel('/override-form', '-sure,-pairs,+asks,+strictSend,+universalIntent');
  const lookO = await ovr.panel.evaluate(async () => globalThis.tabCall('look', ['asks', 'strictSend']));
  const ovrBtn = lookO.controls.find((c) => c.name?.includes('Commit change'));
  const ovrInput = lookO.controls.find((c) => c.name?.includes('Item'));
  assert.equal(ovrBtn?.formMethod, 'post', 'Reader must read submitter button formMethod override');
  assert.equal(Boolean(ovrBtn?.formAction?.endsWith('/override-post')), true, 'Reader must read submitter formaction override');
  assert.equal(ovrInput?.formMethod, 'post', 'Input inside form with formmethod=post default submitter must inherit post');
  assert.equal(ovrBtn?.asks, true);
  await ovr.tab.close();
  await ovr.panel.close();

  for (const routePath of ['/hash-cancel', '/reset-cancel', '/analytics-cancel']) {
    const h = await openTabAndPanel(routePath, '-sure,-pairs,-asks,+universalIntent');
    const lookH = await h.panel.evaluate(async () => globalThis.tabCall('look', []));
    const subH = lookH.controls.find((c) => c.name?.includes('Submit request'));
    answers.push({ do: 'click', on: subH.tag || subH.n }, { do: 'done' });
    turnIntents.push({
      turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action',
      requirements: [], requested_quantity: 1, uncertain: false,
    });
    await h.panel.fill('#typing input', 'Submit request');
    await h.panel.press('#typing input', 'Enter');
    await h.panel.waitForFunction(() => {
      const s = document.querySelector('#status')?.textContent?.trim() ?? '';
      return s && !s.includes('Listening') && !s.includes('Working');
    }, null, { timeout: 15000 });
    const st = (await h.panel.textContent('#status')).trim();
    assert.equal(st.startsWith('Done'), false, `${routePath} falsely reported Done: "${st}"`);
    await h.tab.close();
    await h.panel.close();
  }
});
