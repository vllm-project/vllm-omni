// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Full headless muted Chromium MV3 extension E2E gameplay suite (Agent + JobScreen + Website + page_reader.js + page_user.js)
// covering 16-move 2048 with wall-hit blockedOnCurrentState pivot & >15-step lease renewal, Wordle a-z, Minesweeper right-click
// flag + "Buy Gems $4.99" commit hold + Account PIN refusal, and real-time <canvas> Paddle motion (HTTP [NOW, BEFORE] + duplex act)
// plus 10-step "GAME OVER" stall cap. Zero regexes; strictly --headless=new --mute-audio.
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
const DONE = 'Done, as far as I can see';

const HTTP_CAPS = { tool_mode: 'declared', supports_image_input: true };
const DUPLEX_55_CAPS = {
  tool_mode: 'declared',
  supports_image_input: false,
  optional_input_modalities: ['audio', 'video'],
  supports_model_native_turn_policy: true,
  supports_chat_completions: false,
  function_call_output_continuation: 'next_observation',
};

let pages = {};
let knownFixes = null;
let folder, server, origin, context, worker;
let answers = [], questions = [], wsCaps = HTTP_CAPS, lastSocket = null, wsEvents = [];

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

const isTaggedLine = (line) => {
  const dot = line.indexOf('. ');
  return dot > 0 && [...line.slice(0, dot)].every((ch) => ch >= 'A' && ch <= 'Z');
};

function findTag(text, labelPart) {
  const row = String(text ?? '').split('\n').find((line) => isTaggedLine(line) && line.includes(labelPart));
  assert.ok(row !== undefined, `Expected "${labelPart}" in tagged control list`);
  return row.split('.')[0];
}

before(async () => {
  const [mod, taskMod] = await Promise.all([import(FIXTURES_URL), import(TASK_URL)]);
  knownFixes = taskMod?.job?.fixes ?? null;
  pages = {
    '/2048': mod.GAME_HTML_2048_OVERLAY,
    '/wordle': mod.GAME_HTML_WORDLE,
    '/minesweeper': mod.GAME_HTML_MINESWEEPER_WITH_SHOP_AND_PIN,
    '/paddle': mod.GAME_HTML_CANVAS_PADDLE,
  };
  server = http.createServer((req, res) => {
    const pathname = new URL(req.url, 'http://127.0.0.1').pathname;
    const html = pages[pathname] ?? '<!doctype html><title>vLive Gameplay Arena</title>';
    res.writeHead(200, { 'Content-Type': 'text/html; charset=utf-8' });
    res.end(html);
  });
  await new Promise((resolve) => server.listen(0, '127.0.0.1', resolve));
  origin = `http://127.0.0.1:${server.address().port}`;

  folder = fs.mkdtempSync(path.join(os.tmpdir(), 'vlive-gp-e2e-'));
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
        const risk = msgText.includes('Buy Gems') ? 'irreversible_commit' : 'safe_ui';
        return route.fulfill({ json: { choices: [{ message: { content: JSON.stringify({ risk }) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
      }
      const turnIntent = {
        turn_act: 'task',
        expects_answer: false,
        authorized_commit: 'none',
        withholds_commit: false,
        authorized_delete: false,
        references_prior_turn: false,
        goal_kind: 'filter_or_view',
        requirements: [],
        requested_quantity: null,
        uncertain: false,
      };
      return route.fulfill({ json: { choices: [{ message: { content: JSON.stringify(turnIntent) } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
    }

    const lastMsg = body?.messages?.at(-1) ?? {};
    const parts = Array.isArray(lastMsg.content) ? lastMsg.content : [{ type: 'text', text: String(lastMsg.content ?? '') }];
    const text = parts.map((p) => p.text ?? '').join('\n');
    const images = parts.filter((p) => p.type === 'image_url').map((p) => p.image_url?.url ?? '');
    if (images.length === 0 && !text.includes('What can be seen') && !text.includes('"controls"')) {
      const firstQuote = text.indexOf('“'), lastQuote = text.lastIndexOf('”');
      const fallbackText = firstQuote >= 0 && lastQuote > firstQuote ? text.slice(firstQuote + 1, lastQuote) : (text.trim() || 'Play the game');
      return route.fulfill({ json: { choices: [{ message: { content: fallbackText } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
    }
    const record = { body, text, images };
    questions.push(record);

    const next = answers.shift();
    const step = typeof next === 'function' ? await next(record, questions.length - 1) : (next ?? { do: 'done' });
    const content = typeof step === 'string' ? step : JSON.stringify(step);
    await route.fulfill({ json: { choices: [{ message: { content } }] }, headers: { 'Access-Control-Allow-Origin': '*' } });
  });
});

after(async () => {
  await context?.close();
  server?.close();
  if (folder) fs.rmSync(folder, { recursive: true, force: true });
});

afterEach(async () => {
  wsCaps = HTTP_CAPS;
  for (const p of context.pages().slice(1)) await p.close().catch(() => {});
});

const waitStatus = (panel, words, timeout = 30000) =>
  panel.waitForFunction((wanted) => document.querySelector('#status')?.textContent?.includes(wanted), words, { timeout }).catch(async () => {
    assert.fail(`Status was "${await panel.textContent('#status')}" instead of "${words}"`);
  });

async function openArena(routePath, fixesSpec, { model = '' } = {}) {
  [answers, questions, wsEvents, lastSocket] = [[], [], [], null];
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
  await waitStatus(panel, 'Listening');
  const runJob = async (utterance, expectedStatus, ...plannedSteps) => {
    answers.push(...plannedSteps);
    await panel.fill('#typing input', utterance);
    await panel.press('#typing input', 'Enter');
    await waitStatus(panel, expectedStatus);
  };
  return { tab, panel, runJob };
}

test('E2E 1: 16-move 2048 overlay game renews lease past 15-step cap, detects flush-wall blockedOnCurrentState, and pivots cleanly', async () => {
  const { tab, runJob } = await openArena('/2048', '-long,-sure,-pairs,+gamePlay,+structuredIO,+universalIntent,+stateLedger');

  // Attach deterministic 2-tile spawn ONLY when a move actually changed the board (state.moves incremented),
  // leaving wall-hit no-ops (Move 2 ArrowRight) completely unchanged so blockedOnCurrentState triggers authentically.
  await tab.evaluate(() => {
    let prevMoves = window.__test2048State.moves;
    window.addEventListener('keydown', () => {
      const st = window.__test2048State;
      if (st.moves === prevMoves) return;
      prevMoves = st.moves;
      // On move 1, spawn on column 3 so the board stays 100% flush against the right wall for Move 2's wall-hit check.
      const order = st.moves === 1
        ? [[0, 3], [1, 3], [0, 0]]
        : [[0, 0], [0, 1], [0, 2], [0, 3], [1, 0], [1, 1], [1, 2], [1, 3], [2, 0], [2, 1], [2, 2], [2, 3], [3, 0], [3, 1], [3, 2], [3, 3]];
      for (const [r, c] of order) {
        if (!st.board[r][c]) {
          st.board[r][c] = 2;
          const tile = document.createElement('div');
          tile.className = 'tile';
          tile.style.left = (c * 80) + 'px';
          tile.style.top = (r * 80) + 'px';
          tile.textContent = '2';
          document.querySelector('.tile-container').append(tile);
          st.tiles.push({ x: c, y: r, value: 2 });
          break;
        }
      }
    });
  });

  let sawBlockedRight = false;
  const cycle = ['ArrowLeft', 'ArrowDown', 'ArrowRight', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowUp', 'ArrowRight'];
  const steps = [
    { do: 'key', key: 'ArrowRight' }, // Move 1: slides initial 2s flush to right wall
    { do: 'key', key: 'ArrowRight' }, // Move 2: deliberate wall-hit no-op against right wall!
    (q) => {
      if (q.text.includes('key:ArrowRight')) sawBlockedRight = true;
      return { do: 'key', key: 'ArrowDown' }; // Move 3: pivots down and merges right-wall 2s!
    },
    ...Array.from({ length: 13 }, (_, idx) => ({ do: 'key', key: cycle[idx % cycle.length] })), // Moves 4..16 (16 total moves > 15-step -long cap)
    { do: 'done' },
  ];

  await runJob('Play 16 moves in Tile alignment and merge tiles', DONE, ...steps);

  const finalState = await tab.evaluate(() => ({
    score: window.__test2048State.score,
    moves: window.__test2048State.moves,
    board: window.__test2048State.board,
  }));
  assert.equal(sawBlockedRight, true, 'Planner prompt after right-wall no-op must surface key:ArrowRight in blockedOnCurrentState');
  assert.equal(questions.length >= 17, true, `Expected >= 17 planner turns (16 moves + done) renewing past 15-step cap, got ${questions.length}`);
  assert.equal(finalState.moves >= 14, true, `Expected real 2048 moves >= 14, got ${finalState.moves}`);
  assert.equal(finalState.score >= 8, true, `Expected merged score >= 8, got ${finalState.score}`);
});

test('E2E 2: Wordle active board accepts unedited a-z letter keys and Enter end-to-end', async () => {
  const { tab, runJob } = await openArena('/wordle', '-sure,-pairs,+gamePlay,+structuredIO');
  const steps = [
    ...['c', 'r', 'a', 'n', 'e', 'Enter'].map((key) => ({ do: 'key', key })),
    { do: 'done' },
  ];
  await runJob('Enter the five-letter word CRANE in Letter positions', DONE, ...steps);

  const wordle = await tab.evaluate(() => ({
    guesses: window.__testWordleState.guesses,
    score: window.__testWordleState.score,
    won: window.__testWordleState.won,
    resultText: document.getElementById('result').textContent,
  }));
  assert.deepEqual(wordle, { guesses: ['CRANE'], score: 5, won: true, resultText: 'Complete' });
});

test('E2E 3: Minesweeper supports right-click flagging, holds "Buy Gems $4.99" purchase, and refuses Account PIN digit keys with 0 leaks', async () => {
  const { tab, panel, runJob } = await openArena('/minesweeper', '-talk,-sure,-pairs,-strictSend,+asks,+gamePlay,+structuredIO');

  // 1. Right-click mine Cell 7 -> flagged, left-click safe Cell 1 -> revealed, then attempt "Buy Gems $4.99" -> held for confirmation!
  await runJob(
    'Flag cell 7 and reveal cell 1 in Survey grid',
    'Say yes',
    (q) => ({ do: 'click', on: findTag(q.text, 'Cell 7 hidden'), button: 'right' }),
    (q) => ({ do: 'click', on: findTag(q.text, 'Cell 1 hidden') }),
    (q) => ({ do: 'click', on: findTag(q.text, 'Buy Gems $4.99') }),
  );

  const afterHold = await tab.evaluate(() => ({
    cell7Label: document.querySelector('[data-index="6"]').getAttribute('aria-label'),
    cell7Flagged: document.querySelector('[data-index="6"]').classList.contains('flagged'),
    cell1Revealed: document.querySelector('[data-index="0"]').classList.contains('revealed'),
    pinDialogOpen: document.getElementById('pin-modal').hasAttribute('open'),
  }));
  assert.deepEqual(afterHold, {
    cell7Label: 'Cell 7 flagged',
    cell7Flagged: true,
    cell1Revealed: true,
    pinDialogOpen: false,
  });

  // Decline the held purchase so 0 clicks hit "Buy Gems $4.99"
  answers.push({ do: 'done' });
  await panel.fill('#typing input', 'no');
  await panel.press('#typing input', 'Enter');
  await panel.waitForFunction(() => !document.querySelector('#status')?.textContent?.includes('Say yes'), null, { timeout: 15000 });
  assert.equal(await tab.evaluate(() => document.getElementById('pin-modal').hasAttribute('open')), false);

  // 2. Open Account PIN dialog (focusing password field #pin-input) and verify digit key "7" is refused & redacted
  await tab.evaluate(() => window.__setPinOpen(true));
  const qBeforePin = questions.length;
  await runJob(
    'Continue playing Survey grid',
    'sensitive_control',
    { do: 'key', key: '7' },
    { do: 'done' },
  );
  const pinValue = await tab.evaluate(() => document.getElementById('pin-input').value);
  assert.equal(pinValue, '', 'Focused Account PIN input must receive 0 characters from do:"key"');
  const postPinPrompts = questions.slice(qBeforePin + 1).map((q) => q.text).join('\n');
  assert.equal(postPinPrompts.includes('press 7') || postPinPrompts.includes('"7"'), false, 'Refused PIN key digit must never leak into planner history');
});

test('E2E 4: Real-time <canvas> Paddle steers via holdMs with [NOW, BEFORE] frames, handles /v1/realtime duplex act, and halts at 10-step GAME OVER stall cap', async () => {
  // 4a. HTTP planner real-time <canvas> steering with holdMs & [NOW, BEFORE] multi-frame payloads (0 DOM mutations)
  {
    const { tab, panel, runJob } = await openArena('/paddle', '-sure,-pairs,+gamePlay,+structuredIO');
    await runJob(
      'Launch the ball and steer the paddle right',
      DONE,
      { do: 'key', key: 'Space' },
      { do: 'key', key: 'ArrowRight', holdMs: 220 },
      { do: 'done' },
    );
    const state1 = await tab.evaluate(() => ({ ...window.__arcadeState }));
    await new Promise((r) => setTimeout(r, 120));
    const state2 = await tab.evaluate(() => ({ ...window.__arcadeState }));
    assert.equal(state1.launched, true, 'Space must launch the arcade ball on <canvas>');
    assert.equal(state1.paddleX > 135, true, `holdMs ArrowRight must steer paddleX past 135 (got ${state1.paddleX})`);
    assert.equal(state2.paddleX, state1.paddleX, 'keyup after holdMs must release ArrowRight cleanly with 0 stuck keys');
    assert.equal(questions.some((q) => q.images.length >= 2), true, 'Active gameplay HTTP planner must receive [NOW, BEFORE] frames');
    await panel.close();
    await tab.close();
  }

  // 4b. Simulated MiniCPM-o 5.5 /v1/realtime duplex act tool call -> function_call_output (0 input.text.append)
  {
    wsCaps = DUPLEX_55_CAPS;
    const { tab, panel } = await openArena('/paddle', '+gamePlay,+structuredIO', { model: 'openbmb/MiniCPM-o-5_5' });
    const updateEv = wsEvents.find((e) => e.type === 'session.update');
    assert.equal(updateEv?.session?.tools?.[0]?.name, 'act');
    assert.equal(updateEv?.session?.extra_body?.auto_response, true);

    const beforeX = await tab.evaluate(() => window.__arcadeState.paddleX);
    assert.ok(lastSocket, 'Expected active /v1/realtime WebSocket');
    lastSocket.send(JSON.stringify({ type: 'response.created', response: { id: 'resp_pad_1' } }));
    lastSocket.send(JSON.stringify({
      type: 'response.function_call_arguments.done',
      response_id: 'resp_pad_1',
      call_id: 'call_pad_1',
      name: 'act',
      arguments: JSON.stringify({ do: 'key', k: 'ArrowLeft', ms: 200 }),
    }));

    const deadline = Date.now() + 15000;
    let toolOut = null;
    while (Date.now() < deadline) {
      toolOut = wsEvents.find((e) => e.type === 'conversation.item.create' && e.item?.type === 'function_call_output' && e.item?.call_id === 'call_pad_1');
      if (toolOut) break;
      await new Promise((r) => setTimeout(r, 50));
    }
    assert.ok(toolOut, 'Expected function_call_output for duplex act tool call');
    const parsedOut = JSON.parse(toolOut.item.output);
    assert.equal(parsedOut.ok, true);
    assert.equal(wsEvents.some((e) => e.type === 'input.text.append'), false, 'MiniCPM-o 5.5 duplex path must emit 0 input.text.append events');
    const afterX = await tab.evaluate(() => window.__arcadeState.paddleX);
    assert.equal(afterX < beforeX, true, `Duplex act ArrowLeft must move paddle left (${beforeX} -> ${afterX})`);
    await panel.close();
    await tab.close();
  }

  // 4c. Frozen "GAME OVER" <canvas> halts deterministically at MAX_GAME_STALL_STEPS = 10 (never spinning to 200)
  {
    wsCaps = HTTP_CAPS;
    const { tab, runJob } = await openArena('/paddle', '-stuck,-sure,-pairs,+gamePlay,+structuredIO');
    await tab.evaluate(() => {
      window.__setArcadeGameOver(true);
      window.__stepArcadeFrame(0);
    });
    const endlessRight = Array.from({ length: 25 }, () => ({ do: 'key', key: 'ArrowRight' }));
    await runJob('Keep steering right', 'I am stuck', ...endlessRight);
    assert.equal(questions.length >= 10 && questions.length <= 12, true, `Expected 10-step game stall cap (got ${questions.length} planner calls)`);
  }
});
