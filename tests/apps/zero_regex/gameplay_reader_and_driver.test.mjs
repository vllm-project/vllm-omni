// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { Website } from '../../../apps/vlive/web/tasks/job/website.mjs';
import { auditZeroRegex } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '../../..');
const APP_WEB = path.join(REPO_ROOT, 'apps/vlive/web');
const READER_SRC = fs.readFileSync(path.join(APP_WEB, 'page_reader.js'), 'utf8');
const USER_SRC = fs.readFileSync(path.join(APP_WEB, 'page_user.js'), 'utf8');
const WEBSITE_SRC = fs.readFileSync(path.join(APP_WEB, 'tasks/job/website.mjs'), 'utf8');

function installMockImage() {
  const prevImage = globalThis.Image;
  const prevDoc = globalThis.document;
  globalThis.Image = class MockImage {
    constructor() {
      this.width = 640;
      this.height = 480;
      this.src = '';
    }
    async decode() {}
  };
  const pixels = new Uint8ClampedArray(640 * 480 * 4).fill(240);
  globalThis.document = {
    createElement: () => ({
      width: 640,
      height: 480,
      getContext: () => ({
        drawImage() {},
        fillRect() {},
        fillText() {},
        measureText: (s) => ({ width: String(s).length * 8 }),
        getImageData: () => ({ data: pixels }),
      }),
      toDataURL: () => 'data:image/png;base64,MARKED',
    }),
  };
  return () => {
    globalThis.Image = prevImage;
    globalThis.document = prevDoc;
  };
}

function makeChromeHarness({
  tabId = 17,
  debuggerAttached = false,
  onCdp = async () => ({}),
  onCaptureTab = async (n) => `data:image/png;base64,TAB_${n}`,
  onScript = async () => ({ width: 640, height: 480, controls: [{ n: 0, kind: 'page', name: 'Arena' }] }),
} = {}) {
  const noopEvent = { addListener() {}, removeListener() {} };
  let tabCaptures = 0;
  const cdpLog = [];
  const chromeMock = {
    tabs: {
      get: async (id) => ({ id, windowId: 1, url: 'https://arena.example/play', active: true, status: 'complete' }),
      captureVisibleTab: async () => {
        tabCaptures += 1;
        return onCaptureTab(tabCaptures);
      },
      onActivated: noopEvent,
      onRemoved: noopEvent,
    },
    runtime: { onMessage: noopEvent },
    action: { setBadgeText: async () => {} },
    debugger: {
      getTargets: async () => [{ tabId, attached: debuggerAttached }],
      sendCommand: async (_target, method, params) => {
        cdpLog.push({ method, params });
        return onCdp(method, params);
      },
    },
    scripting: {
      executeScript: async ({ func, args = [] }) => (!func ? [{}] : [{ result: await onScript(func, args) }]),
    },
  };
  return {
    chromeMock,
    cdpLog,
    getTabCaptures: () => tabCaptures,
  };
}

test('Website throttles chrome.tabs.captureVisibleTab to <= 1.8 calls/s (556 ms gap)', async () => {
  const origChrome = globalThis.chrome;
  const restoreImg = installMockImage();
  let fakeNow = 10_000;
  const h = makeChromeHarness({
    onScript: async (_fn, args) => {
      if (args[0] === 'look') {
        return {
          width: 640,
          height: 480,
          controls: [{ n: 0, kind: 'page', name: 'Game', primaryGameRect: { x: 0, y: 0, w: 320, h: 240, isCanvas: true, isWebGl: false } }],
        };
      }
      return {};
    },
  });
  globalThis.chrome = h.chromeMock;
  try {
    const site = new Website(17, () => {}, { nowFn: () => fakeNow });
    await site.open(['letters', 'map', 'gamePlay']);
    await site.look();
    assert.equal(h.getTabCaptures(), 1);
    // At +552 ms (< 556 ms strict <1.8/s gap), throttle serves cached frame
    fakeNow += 552;
    await site.look();
    assert.equal(h.getTabCaptures(), 1, '552 ms < 556 ms must stay throttled');
    // At +560 ms (>= 556 ms), fresh capture is allowed
    fakeNow += 8;
    await site.look();
    assert.equal(h.getTabCaptures(), 2);
    for (let i = 0; i < 6; i += 1) {
      fakeNow += 80;
      await site.look();
    }
    assert.equal(h.getTabCaptures(), 2, `expected 2 tab captures across 1040 ms, got ${h.getTabCaptures()}`);
    assert.equal(site.captureStats.calls, h.getTabCaptures());
    const noCdpSite = new Website(17, () => {}, { useDebugger: false });
    await noCdpSite.open(['letters']);
    await assert.doesNotReject(() => noCdpSite.releaseHeldInputs());
  } finally {
    restoreImg();
    globalThis.chrome = origChrome;
  }
});

test('Website.sampleGameSurface handles WebGL uniformReadback via CDP Page.captureScreenshot when attached and degrades cleanly when optional debugger is ungranted (P5)', async () => {
  const origChrome = globalThis.chrome;
  let fakeNow = 50_000;
  let attached = false;
  let permRequests = 0;
  const webglSample = {
    active: true,
    boardSig: '',
    boardLines: [],
    gameHud: ['SCORE: 12'],
    rect: { x: 20, y: 30, w: 320, h: 240, isCanvas: true, isWebGl: true },
    luma16x16: new Array(256).fill(0),
    uniformReadback: true,
    dialogCount: 0,
  };
  const h = makeChromeHarness({
    get debuggerAttached() { return attached; },
    onCdp: async (method) => (method === 'Page.captureScreenshot' ? { data: 'Q0RQX1BORw==' } : {}),
    onScript: async (_fn, args) => (args[0] === 'sampleGameSurface' ? webglSample : {}),
  });
  h.chromeMock.debugger.getTargets = async () => [{ tabId: 17, attached }];
  h.chromeMock.permissions = { request: async () => { permRequests += 1; return false; } };
  globalThis.chrome = h.chromeMock;
  try {
    const nonBlankLuma = Array.from({ length: 256 }, (_, i) => (i * 7) % 255);
    const site = new Website(17, () => {}, {
      useDebugger: true,
      nowFn: () => fakeNow,
      decodeLuma: async (url) => (String(url).includes('Q0RQX1BORw==') ? nonBlankLuma : null),
    });
    await site.open(['map', 'gamePlay']);

    // 1. Optional `debugger` NOT attached/granted -> degraded sensing via throttled captureVisibleTab, 0 permission prompts
    const degraded = await site.sampleGameSurface();
    assert.equal(degraded.visualSensing, 'degraded');
    assert.equal(h.cdpLog.length, 0);
    assert.equal(permRequests, 0);
    assert.equal(h.getTabCaptures(), 1);

    // Burst call 100 ms later hits 550 ms throttle cache instead of hammering captureVisibleTab
    fakeNow += 100;
    const degradedCached = await site.sampleGameSurface();
    assert.equal(degradedCached.visualSensing, 'degraded');
    assert.equal(h.getTabCaptures(), 1);

    // 2. `debugger` attached -> uses CDP Page.captureScreenshot with exact canvas clip & upgrades luma
    attached = true;
    const viaCdp = await site.sampleGameSurface();
    assert.equal(viaCdp.visualSensing, 'cdp');
    assert.equal(viaCdp.uniformReadback, false);
    assert.equal(viaCdp.luma16x16.length, 256);
    assert.equal(h.cdpLog.length, 1);
    assert.equal(h.cdpLog[0].method, 'Page.captureScreenshot');
    assert.deepEqual(h.cdpLog[0].params.clip, { x: 20, y: 30, width: 320, height: 240, scale: 1 });
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('Website CDP game actions support right-click bitmask, hover, point+key, holdMs STEP_LIMIT_MS extension, Escape tick re-stamping, and releaseHeldInputs on close()', async () => {
  const origChrome = globalThis.chrome;
  const cdpEvents = [];
  const escapeStamps = [];
  let inPageReleased = 0;
  let lastActPayload = null;
  let resolveSlowHold = null;

  const h = makeChromeHarness({
    onScript: async (fn, args) => {
      const fnSrc = fn.toString();
      if (fnSrc.includes('__vliveAgentEscapeAt')) {
        escapeStamps.push(args[0] ?? 0);
        return {};
      }
      if (fnSrc.includes('releaseAllHeldInputs')) {
        inPageReleased += 1;
        return {};
      }
      const [method, payload] = args;
      if (method === 'act') {
        lastActPayload = payload;
        return {
          page: 1,
          first: '',
          on: 2,
          dy: 0,
          isSearch: false,
          ...(payload.cdpPlan ? { cdp: payload.cdpPlan } : {}),
        };
      }
      if (method === 'result') return 'the page changed: visual frame updated';
      if (method === 'outcome') return { status: 'ok', code: 'OK', changed: true, prose: payload };
      return {};
    },
  });
  globalThis.chrome = h.chromeMock;
  try {
    const cdpSend = async (method, params) => {
      cdpEvents.push({ method, params });
      if (resolveSlowHold && method === 'Input.dispatchKeyEvent' && params.type === 'keyDown' && !params.autoRepeat) {
        resolveSlowHold();
      }
      return {};
    };
    const site = new Website(17, () => {}, { cdpSend });
    await site.open(['letters', 'map', 'gamePlay', 'structuredIO']);
    site.controls = [
      { n: 0, kind: 'page', name: 'Arena', primaryGameRect: { x: 0, y: 0, w: 320, h: 240, isCanvas: true, isWebGl: false } },
      { n: 1, tag: 'A', kind: 'drawing', isCanvas: true, name: 'Board', x: 160, y: 120, w: 320, h: 240, box: [0, 0, 320, 240] },
    ];

    // 1. Right-click dispatches button:'right', buttons:2 -> buttons:0
    const beforeAct = Date.now();
    await site.act({ do: 'click', on: 1, button: 'right', holdMs: 400 });
    assert.equal(lastActPayload.until >= beforeAct + 400 + 450, true, 'STEP_LIMIT_MS extended by clampHoldMs(holdMs)');
    const clickEvs = cdpEvents.filter((e) => e.method === 'Input.dispatchMouseEvent').map((e) => [e.params.type, e.params.button, e.params.buttons]);
    assert.deepEqual(clickEvs, [
      ['mouseMoved', 'none', 0],
      ['mousePressed', 'right', 2],
      ['mouseReleased', 'right', 0],
    ]);

    // 2. Hover + aim-and-cast (point + key)
    cdpEvents.length = 0;
    await site.act({ do: 'hover', x: 200, y: 150 });
    await site.act({ do: 'key', key: 'q', point: [210, 140] });
    assert.deepEqual(
      cdpEvents.map((e) => `${e.method}:${e.params.type}:${e.params.key ?? `${e.params.x},${e.params.y}`}`),
      [
        'Input.dispatchMouseEvent:mouseMoved:200,150',
        'Input.dispatchMouseEvent:mouseMoved:210,140',
        'Input.dispatchKeyEvent:keyDown:q',
        'Input.dispatchKeyEvent:keyUp:q',
      ],
    );

    // 3. Held Escape stamps __vliveAgentEscapeAt before keyDown and zeroes it after keyUp
    cdpEvents.length = 0;
    escapeStamps.length = 0;
    await site.act({ do: 'key', key: 'Escape', holdMs: 120 });
    assert.equal(escapeStamps.filter((t) => t > 0).length >= 1, true);
    assert.equal(escapeStamps.at(-1), 0, 'Escape guard stamp cleared after keyUp');

    // 4. Mid-hold close() / releaseHeldInputs() releases held CDP keys and calls in-page releaseAllHeldInputs()
    cdpEvents.length = 0;
    const keyDownStarted = new Promise((r) => { resolveSlowHold = r; });
    const holdPromise = site.act({ do: 'key', key: 'ArrowRight', holdMs: 1200 });
    await keyDownStarted;
    resolveSlowHold = null;
    await site.releaseHeldInputs();
    await holdPromise.catch(() => {});
    assert.equal(cdpEvents.some((e) => e.method === 'Input.dispatchKeyEvent' && e.params.type === 'keyUp' && e.params.key === 'ArrowRight'), true);
    assert.equal(inPageReleased >= 1, true);
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('Task 5 static hygiene: 0 regexes across page_reader.js, page_user.js, website.mjs, and website.mjs stays <= 445 lines with SIMPLE_SEAM_HUNKS intact', () => {
  const lineCount = WEBSITE_SRC.split('\n').length - (WEBSITE_SRC.endsWith('\n') ? 1 : 0);
  assert.equal(lineCount <= 445, true, `website.mjs must stay <= 445 lines, got ${lineCount}`);
  const expectedSeam = fs.existsSync(path.join(APP_WEB, 'tasks/job/structured_io.mjs'))
    ? "import { attachStructuredOutcome, guardDragEndpoints } from './structured_io.mjs';"
    : 'const [attachStructuredOutcome, guardDragEndpoints]';
  assert.equal(
    WEBSITE_SRC.includes(expectedSeam),
    true,
    'SIMPLE_SEAM_HUNKS seam line in website.mjs must match slice projection',
  );
  for (const [label, src] of [['page_reader.js', READER_SRC], ['page_user.js', USER_SRC], ['website.mjs', WEBSITE_SRC]]) {
    for (const banned of ['.match(', '.matchAll(', '.search(', 'new RegExp', 'RegExp(']) {
      assert.equal(src.includes(banned), false, `${label} must not contain ${banned}`);
    }
  }
  const report = auditZeroRegex(REPO_ROOT);
  assert.equal(report.ok, true);
  assert.equal(report.totals.allJsSites, 0);
});
