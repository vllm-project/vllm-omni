// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';

import * as models from '../../../apps/vlive/web/models/index.mjs';
import { createModelGraph, createSessionGraph, iterate, leaf } from '../../../apps/vlive/web/runtime/model_graph.mjs';

const {
  adapterCapabilities,
  asObservation,
  asPlan,
  createTargetSpec,
  decodeRole,
  encodeRole,
  negotiateRoleMedia,
  normalizeAdapterCapabilities,
  planSignature,
  planToJobStep,
} = models;

const SAMPLE_GAME_STATE = Object.freeze({
  active: true,
  tempo: 'real_time',
  board: ['Row 1: . | 2 | . | 4', 'Row 2: . | . | 8 | 16'],
  hud: ['SCORE: 48', 'BEST: 128'],
  lastVisualChanged: true,
  visualSensing: 'in_page',
  visualMotion: { mutated: true, changedCells: 14, delta: [2.5, -1.2], activeRegion: 'bottom_right' },
  blockedOnCurrentState: ['key:ArrowRight'],
  macroHint: 'Keep highest tile anchored in bottom-right corner.',
});

const extractImageUrls = (req) => (req?.messages ?? []).flatMap((m) => (
  Array.isArray(m?.content)
    ? m.content.filter((p) => p?.type === 'image_url').map((p) => p.image_url?.url).filter(Boolean)
    : []
));

test('M2 & M3: negotiateRoleMedia enforces newest-first [NOW, ...BEFORE] on HTTP, preserves videoFrames on realtime_duplex, and strips extraImages for grounders & MolmoWeb2', () => {
  const obsWithBoth = asObservation({
    jobText: 'Steer paddle under ball',
    screenshotUrl: 'data:image/png;base64,NOW_T3',
    videoFrames: ['data:image/png;base64,VID_T1', 'data:image/png;base64,VID_T2', 'data:image/png;base64,NOW_T3'],
    extraImages: ['data:image/png;base64,EXTRA_T0'],
  });

  // 1. Multi-image HTTP planners (including minicpm_o which has video in mediaIn!) fold videoFrames newest-first on HTTP
  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o']) {
    const caps = normalizeAdapterCapabilities(adapterCapabilities(id));
    const neg = negotiateRoleMedia(obsWithBoth, caps, 'planner', { transport: 'http' });
    assert.equal(neg.screenshotUrl, 'data:image/png;base64,NOW_T3', `${id} HTTP planner imgs[0] must be NOW`);
    assert.deepEqual(
      neg.extraImages,
      ['data:image/png;base64,VID_T2', 'data:image/png;base64,VID_T1', 'data:image/png;base64,EXTRA_T0'],
      `${id} HTTP planner extraImages must be deduplicated newest-to-oldest BEFORE frames`,
    );
    assert.deepEqual(neg.videoFrames, [], `${id} HTTP planner must clear videoFrames after folding`);
  }

  // 2. Chronological videoFrames without screenshotUrl picks newest frame as screenshotUrl and reverses older frames
  const videoOnly = asObservation({
    jobText: 'Catch falling star',
    videoFrames: ['data:image/jpeg;base64,F1', 'data:image/jpeg;base64,F2', 'data:image/jpeg;base64,F3'],
  });
  const negVideoOnly = negotiateRoleMedia(videoOnly, normalizeAdapterCapabilities(adapterCapabilities('minicpm_o')), 'planner');
  assert.equal(negVideoOnly.screenshotUrl, 'data:image/jpeg;base64,F3');
  assert.deepEqual(negVideoOnly.extraImages, ['data:image/jpeg;base64,F2', 'data:image/jpeg;base64,F1']);
  assert.deepEqual(negVideoOnly.videoFrames, []);

  // 3. Realtime duplex transport preserves videoFrames on video-capable adapters
  const negDuplex = negotiateRoleMedia(
    videoOnly,
    normalizeAdapterCapabilities(adapterCapabilities('minicpm_o')),
    'planner',
    { transport: 'realtime_duplex' },
  );
  assert.deepEqual(negDuplex.videoFrames, ['data:image/jpeg;base64,F1', 'data:image/jpeg;base64,F2', 'data:image/jpeg;base64,F3']);

  // 4. Grounder role and single-image pixelGrounder (molmoweb2) strip extraImages so coordinates map cleanly to NOW
  const molmoCaps = normalizeAdapterCapabilities(adapterCapabilities('molmoweb2'));
  const negMolmoPlanner = negotiateRoleMedia(obsWithBoth, molmoCaps, 'planner', { transport: 'http' });
  assert.equal(negMolmoPlanner.screenshotUrl, 'data:image/png;base64,NOW_T3');
  assert.deepEqual(negMolmoPlanner.extraImages, []);
  assert.deepEqual(negMolmoPlanner.videoFrames, []);

  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o', 'molmoweb2']) {
    const negGrounder = negotiateRoleMedia(obsWithBoth, normalizeAdapterCapabilities(adapterCapabilities(id)), 'grounder', { transport: 'http' });
    assert.equal(negGrounder.screenshotUrl, 'data:image/png;base64,NOW_T3');
    assert.deepEqual(negGrounder.extraImages, [], `${id} grounder must receive only single NOW frame`);
  }
});

test('M2, M3, & P1: gameplay_codec enriches [NOW, BEFORE] + gameState across all 4 adapters when active and stays 100% byte-identical when inactive', () => {
  assert.equal(typeof models.encodeGameplayPlannerContent, 'function');
  assert.equal(typeof models.decodeGameplayPlanFields, 'function');
  assert.equal(typeof models.scheduleStrategistHint, 'function');

  const controls = [
    { n: 1, tag: 'A', kind: 'button', name: 'New Game', x: 520, y: 60, w: 90, h: 32 },
    { n: 2, tag: 'B', kind: 'drawing', name: 'Arcade Canvas', isCanvas: true, x: 320, y: 260, w: 400, h: 300 },
  ];

  // P1: Non-game page with fixes.gamePlay: true (like frozen ALL preset) MUST be byte-identical to fixes.gamePlay: false!
  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o', 'molmoweb2']) {
    const baseObs = asObservation({
      jobText: 'Click New Game',
      screenshotUrl: 'data:image/png;base64,PAGE_NOW',
      controls,
      fixes: { letters: true, dragZoom: true, multiTab: false, gamePlay: false },
    });
    const inactiveGameObs = asObservation({
      jobText: 'Click New Game',
      screenshotUrl: 'data:image/png;base64,PAGE_NOW',
      controls,
      fixes: { letters: true, dragZoom: true, multiTab: false, gamePlay: true },
      gameState: { active: false, tempo: 'turn_based', board: ['ignored'], hud: ['SCORE: 99'] },
    });
    assert.deepEqual(
      encodeRole(id, 'planner', inactiveGameObs),
      encodeRole(id, 'planner', baseObs),
      `${id} request must be 100% byte-identical when gameState.active is false even if fixes.gamePlay is true`,
    );
  }

  // Active gameplay observation
  const activeObs = asObservation({
    jobText: 'Play 2048 and reach 64',
    screenshotUrl: 'data:image/png;base64,FRAME_NOW',
    extraImages: ['data:image/png;base64,FRAME_BEFORE'],
    controls,
    fixes: { letters: true, gamePlay: true },
    gameState: SAMPLE_GAME_STATE,
  });

  // Qwen, OpenAI JSON, and MiniCPM-o HTTP planners receive [FRAME_NOW, FRAME_BEFORE] in newest-first order
  for (const id of ['qwen_omni', 'openai_json', 'minicpm_o']) {
    const req = encodeRole(id, 'planner', activeObs);
    assert.deepEqual(extractImageUrls(req), ['data:image/png;base64,FRAME_NOW', 'data:image/png;base64,FRAME_BEFORE']);
    const serialized = JSON.stringify(req);
    assert.equal(serialized.includes('NOW'), true, `${id} must label NOW frame`);
    assert.equal(serialized.includes('BEFORE'), true, `${id} must label BEFORE frame`);
    assert.equal(serialized.includes('ArrowRight'), true, `${id} must surface blockedOnCurrentState`);
    assert.equal(serialized.includes('SCORE: 48'), true, `${id} must surface gameHud`);
    if (id === 'openai_json' || id === 'minicpm_o') {
      const userParts = req.messages.at(-1).content;
      const parsed = JSON.parse(userParts.at(-1).text);
      assert.equal(parsed.goal, 'Play 2048 and reach 64');
      assert.equal(parsed.gameState.active, true);
      assert.equal(parsed.gameState.tempo, 'real_time');
      assert.deepEqual(parsed.gameState.blockedOnCurrentState, ['key:ArrowRight']);
      assert.equal(parsed.gameState.macroHint, SAMPLE_GAME_STATE.macroHint);
      assert.equal(parsed.supportedOps.includes('hover'), true);
    }
  }

  // MolmoWeb2 planner & grounder receive ONLY 1 single NOW frame + text visualMotion
  for (const role of ['planner', 'grounder']) {
    const molmoReq = encodeRole('molmoweb2', role, activeObs);
    assert.deepEqual(extractImageUrls(molmoReq), ['data:image/png;base64,FRAME_NOW']);
    const molmoText = JSON.stringify(molmoReq.messages);
    assert.equal(molmoText.includes('bottom_right'), true, `molmoweb2 ${role} must include visualMotion activeRegion`);
    assert.equal(molmoText.includes('2.5'), true, `molmoweb2 ${role} must include visualMotion delta`);
  }
});

test('M2: buildRawBody and askParts keep NOW screenshotUrl at imgs[0] ahead of converted videoFrames on HTTP', async () => {
  const captured = [];
  const graph = createModelGraph({
    roles: {
      default: {
        name: 'still-node',
        adapter: 'qwen_omni',
        capabilities: { mediaIn: ['text', 'image'], mediaOut: ['text'] },
        ask: async (body) => {
          captured.push(body);
          return '{"do":"key","key":"ArrowLeft"}';
        },
      },
    },
  });
  const sig = new AbortController().signal;

  // 1. askRaw / buildRawBody path with existing NOW image in `after` + chronological videoFrames
  await graph.askRaw({
    silent: true,
    videoFrames: ['data:image/png;base64,OLD_V1', 'data:image/png;base64,MID_V2'],
    after: [
      { type: 'image_url', image_url: { url: 'data:image/png;base64,NOW_SCREEN' } },
      { type: 'text', text: 'Inspect motion' },
    ],
  }, sig);
  assert.deepEqual(
    extractImageUrls(captured.at(-1)),
    ['data:image/png;base64,NOW_SCREEN', 'data:image/png;base64,MID_V2', 'data:image/png;base64,OLD_V1'],
  );

  // 2. Legacy askParts planner path with [NOW, BEFORE] in `after`
  await graph.askParts({
    silent: true,
    after: [
      { type: 'image_url', image_url: { url: 'data:image/png;base64,NOW_LEGACY' } },
      { type: 'image_url', image_url: { url: 'data:image/png;base64,BEFORE_LEGACY' } },
      { type: 'text', text: 'The job: Move paddle\n\nWhat can be seen now:\nA. drawing "Board"' },
    ],
  }, sig, { controls: [{ n: 1, tag: 'A', kind: 'drawing', name: 'Board', x: 320, y: 240, w: 320, h: 240 }] });
  assert.deepEqual(
    extractImageUrls(captured.at(-1)),
    ['data:image/png;base64,NOW_LEGACY', 'data:image/png;base64,BEFORE_LEGACY'],
  );
});

test('PlanIR, planToJobStep, and all 4 codecs normalize & preserve hover, right/middle button, clamped holdMs, point+key, Space, and <=3 burst', () => {
  // 1. asPlan normalization & bounds
  const hoverPlan = asPlan({ op: 'mouse_move', point: [220, 180] });
  assert.equal(hoverPlan.op, 'hover');
  assert.equal(hoverPlan.button, 'left');
  assert.equal(hoverPlan.holdMs, 0);

  const clampedLow = asPlan({ op: 'key', key: ' ', holdMs: 5 });
  assert.equal(clampedLow.key, 'Space');
  assert.equal(clampedLow.holdMs, 20);

  const clampedHigh = asPlan({ op: 'right_click', targetId: 3, holdMs: 9999 });
  assert.equal(clampedHigh.op, 'click');
  assert.equal(clampedHigh.button, 'right');
  assert.equal(clampedHigh.holdMs, 2000);

  const burstPlan = asPlan({
    op: 'key',
    key: 'd',
    burst: [
      { op: 'key', key: 'd', holdMs: 80, afterMs: 40 },
      { op: 'hover', point: [300, 200] },
      { op: 'click', button: 'right', point: [300, 200] },
      { op: 'key', key: 'extra_dropped' },
    ],
  });
  assert.equal(burstPlan.burst.length, 3);
  assert.equal(burstPlan.burst[0].holdMs, 80);
  assert.equal(burstPlan.burst[1].op, 'hover');
  assert.equal(burstPlan.burst[2].button, 'right');

  // Council signature distinguishes left vs right click on same cell
  const controls = [{ n: 3, tag: 'C', kind: 'button', name: 'Cell 1,1', x: 120, y: 120, w: 40, h: 40 }];
  assert.notEqual(
    planSignature(asPlan({ op: 'click', targetId: 3, button: 'left' }), controls),
    planSignature(asPlan({ op: 'click', targetId: 3, button: 'right' }), controls),
  );

  // 2. planToJobStep preserves point+key, hover, button, holdMs, and burst (with and without coordinateTransform)
  const gameObs = asObservation({
    jobText: 'Aim and cast Q',
    controls,
    fixes: { gamePlay: true },
    gameState: SAMPLE_GAME_STATE,
    frameObsId: 'obs_game_1',
    coordinateTransform: {
      fromSpace: 'view', toSpace: 'surface', scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0,
      width: 640, height: 480, frameObsId: 'obs_game_1',
    },
  });

  const aimCastPlan = asPlan({ op: 'key', key: 'q', point: [410, 290], holdMs: 160 });
  const aimStepTx = planToJobStep(aimCastPlan, gameObs);
  assert.equal(aimStepTx.do, 'key');
  assert.equal(aimStepTx.key, 'q');
  assert.equal(aimStepTx.x, 410);
  assert.equal(aimStepTx.y, 290);
  assert.equal(aimStepTx.holdMs, 160);
  assert.equal(Boolean(aimStepTx.blockedReason), false);

  const hoverStep = planToJobStep(asPlan({ op: 'hover', point: [250, 190] }), gameObs);
  assert.equal(hoverStep.do, 'hover');
  assert.equal(hoverStep.x, 250);
  assert.equal(hoverStep.y, 190);
  assert.equal(Boolean(hoverStep.unsupported), false);

  const rightBurstStep = planToJobStep(burstPlan, { controls, fixes: { gamePlay: true }, gameState: SAMPLE_GAME_STATE });
  assert.equal(rightBurstStep.burst.length, 3);
  assert.equal(rightBurstStep.burst[1].do, 'hover');
  assert.equal(rightBurstStep.burst[1].x, 300);
  assert.equal(rightBurstStep.burst[2].button, 'right');

  // 3. Codec decode across openai_json, minicpm_o (XML & JSON), qwen_omni, and molmoweb2
  const jsonDecoded = decodeRole(
    'openai_json',
    'planner',
    '{"op":"click","point":[120,120],"button":"right","holdMs":120,"burst":[{"op":"key","key":"Space","holdMs":60},{"op":"hover","point":[200,200]}]}',
    gameObs,
  );
  assert.equal(jsonDecoded.op, 'click');
  assert.equal(jsonDecoded.button, 'right');
  assert.equal(jsonDecoded.holdMs, 120);
  assert.equal(jsonDecoded.burst.length, 2);
  assert.equal(jsonDecoded.burst[0].key, 'Space');

  const cpmXmlDecoded = decodeRole(
    'minicpm_o',
    'planner',
    '<tool_call><function=key><parameter=key>w</parameter><parameter=point>[320, 240]</parameter><parameter=holdMs>250</parameter></function></tool_call>',
    gameObs,
  );
  assert.equal(cpmXmlDecoded.op, 'key');
  assert.equal(cpmXmlDecoded.key, 'w');
  assert.deepEqual(cpmXmlDecoded.point, [320, 240]);
  assert.equal(cpmXmlDecoded.holdMs, 250);

  const qwenDecoded = decodeRole(
    'qwen_omni',
    'planner',
    'Flag the mine.\n{"do":"click","on":"C","button":"right","holdMs":90}',
    gameObs,
  );
  assert.equal(qwenDecoded.op, 'click');
  assert.equal(qwenDecoded.targetId, 3);
  assert.equal(qwenDecoded.button, 'right');
  assert.equal(qwenDecoded.holdMs, 90);

  const molmoRight = decodeRole(
    'molmoweb2',
    'planner',
    'Flagging mine.\n<tool_call>{"name":"computer_use","arguments":{"action":"right_click","coordinate":[500,500],"holdMs":100}}</tool_call>',
    gameObs,
  );
  assert.equal(molmoRight.op, 'click');
  assert.equal(molmoRight.button, 'right');
  assert.equal(molmoRight.holdMs, 100);
  assert.deepEqual(molmoRight.point, [320, 240]);

  const molmoHover = decodeRole(
    'molmoweb2',
    'planner',
    'Aiming cursor.\n<tool_call>{"name":"computer_use","arguments":{"action":"mouse_move","coordinate":[250,500]}}</tool_call>',
    gameObs,
  );
  assert.equal(molmoHover.op, 'hover');
  assert.deepEqual(molmoHover.point, [160, 240]);
  assert.equal(molmoHover.needsGrounding, false);

  const molmoWasd = decodeRole(
    'molmoweb2',
    'planner',
    'Move up.\n<tool_call>{"name":"computer_use","arguments":{"action":"key","key":"w","holdMs":180}}</tool_call>',
    gameObs,
  );
  assert.equal(molmoWasd.op, 'key');
  assert.equal(molmoWasd.key, 'w');
  assert.equal(molmoWasd.holdMs, 180);
});

test('B9: scheduleStrategistHint & graph.scheduleHint isolate maxCalls:1 budget, link abort to job signal, and iterate skips critic in real_time non-commit gameplay', async () => {
  // 1. scheduleStrategistHint aborts immediately when job signal aborts and never leaks late hints
  const jobAbort = new AbortController();
  const hintsReceived = [];
  let strategistAborted = false;
  const slowGraph = createSessionGraph({
    roles: {
      strategist: {
        name: 'slow-strategist',
        adapter: 'openai_json',
        ask: (_body, sig) => new Promise((resolve, reject) => {
          sig.addEventListener('abort', () => {
            strategistAborted = true;
            reject(new DOMException('Aborted', 'AbortError'));
          }, { once: true });
          setTimeout(() => resolve('{"macroHint":"Too late"}'), 200);
        }),
      },
    },
  });

  const turnBudget = { calls: 0, maxCalls: 2 };
  const handle = slowGraph.scheduleHint({
    ir: asObservation({ jobText: 'Play 2048', fixes: { gamePlay: true }, gameState: SAMPLE_GAME_STATE }),
    ctx: { budget: turnBudget },
    signal: jobAbort.signal,
    generation: 7,
    onHint: (text, gen) => hintsReceived.push({ text, gen }),
  });
  assert.equal(handle.budget.maxCalls, 1);
  assert.equal(turnBudget.calls, 0, 'strategist hint must use isolated budget, never charging caller turnBudget');

  jobAbort.abort('user_stop');
  const abortedHint = await handle;
  assert.equal(abortedHint, '');
  assert.equal(strategistAborted, true);
  assert.equal(hintsReceived.length, 0);

  // 2. Non-aborted strategist hint delivers hint with exact generation
  const fastGraph = createSessionGraph({
    roles: {
      strategist: {
        name: 'fast-strategist',
        adapter: 'openai_json',
        ask: async () => '{"macroHint":"Build descending snake along bottom row"}',
      },
    },
  });
  const okHint = await fastGraph.scheduleHint({
    ir: asObservation({ jobText: 'Play 2048', fixes: { gamePlay: true }, gameState: SAMPLE_GAME_STATE }),
    signal: new AbortController().signal,
    generation: 3,
    onHint: (text, gen) => hintsReceived.push({ text, gen }),
  });
  assert.equal(okHint, 'Build descending snake along bottom row');
  assert.deepEqual(hintsReceived, [{ text: 'Build descending snake along bottom row', gen: 3 }]);

  // 3. iterate skips multi-round critic ONLY when gamePlay && gameState.active && tempo === 'real_time' && risk !== 'commit'
  let criticCalls = 0;
  const makeLoop = (replyJson) => iterate({
    proposer: leaf({ adapter: 'openai_json', ask: async () => replyJson }),
    critic: leaf({ adapter: 'openai_json', ask: async () => { criticCalls += 1; return '{"verdict":"reject","issues":["slow"]}'; } }),
  });

  // Real-time non-commit -> skips critic (0 critic calls, plan passes straight through!)
  criticCalls = 0;
  const rtPlan = await makeLoop('{"op":"key","key":"ArrowLeft"}')(
    asObservation({ jobText: 'Dodge', fixes: { gamePlay: true }, gameState: SAMPLE_GAME_STATE }),
    {},
  );
  assert.equal(criticCalls, 0);
  assert.equal(rtPlan.op, 'key');
  assert.equal(rtPlan.key, 'ArrowLeft');

  // Real-time WITH risk === 'commit' -> MUST NOT skip critic!
  criticCalls = 0;
  const commitPlan = await makeLoop('{"op":"click","targetId":1,"risk":"commit"}')(
    asObservation({ jobText: 'Buy Gems', fixes: { gamePlay: true }, gameState: SAMPLE_GAME_STATE }),
    {},
  );
  assert.equal(criticCalls >= 1, true);
  assert.equal(commitPlan.op, 'wait');
  assert.equal(commitPlan.blockedReason, 'verifier_rejected');

  // Turn-based gameplay -> still runs critic normally
  criticCalls = 0;
  const tbPlan = await makeLoop('{"op":"key","key":"ArrowUp"}')(
    asObservation({ jobText: 'Play 2048', fixes: { gamePlay: true }, gameState: { ...SAMPLE_GAME_STATE, tempo: 'turn_based' } }),
    {},
  );
  assert.equal(criticCalls >= 1, true);
  assert.equal(tbPlan.op, 'wait');
});
