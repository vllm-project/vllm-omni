// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Slice-1 TDD verification for universal gameplay (`+gamePlay`):
// P1 ALL-fixes non-game byte-identical parity, P2 single-authority lock, `hover` idempotency,
// `Space` / `Shift+Enter` commit holds, `key: '4'` PIN redaction refusal, `unknown`-timeout
// key recovery across `gameplayStateSig`, and `REALTIME_FRAME_TTL_MS` point tolerance.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { extractRecipientHint } from '../../../apps/vlive/web/lib/intent_cues.mjs';
import { authorizeOperation, createExecutionGraph, inferIntentSemantics } from '../../../apps/vlive/web/tasks/job/execution_graph.mjs';
import { REALTIME_FRAME_TTL_MS } from '../../../apps/vlive/web/tasks/job/gameplay.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { normalizeActionStep, read, told } from '../../../apps/vlive/web/tasks/job/steps.mjs';
import { job, JobScreen } from '../../../apps/vlive/web/tasks/job/task.mjs';
import { scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');

const OWNED_S1_FILES = [
  'apps/vlive/web/lib/intent_cues.mjs',
  'apps/vlive/web/tasks/job/loop_prompt.mjs',
  'apps/vlive/web/tasks/job/execution_graph.mjs',
  'apps/vlive/web/tasks/job/task.mjs',
  'apps/vlive/web/tasks/job/steps.mjs',
  'apps/vlive/web/tasks/job/loop.mjs',
  'tests/apps/zero_regex/gameplay_engine_s1.test.mjs',
];

const buildAllFixesExceptBegin = () => Object.fromEntries(Object.keys(job.fixes).map((k) => [k, k !== 'begin']));

function makeFormControls() {
  return [
    { n: 0, kind: 'page', name: 'Harbor Library', now: 'address localhost/', value: '', of: '', place: '', out: '', x: 0, y: 0, w: 0, h: 0 },
    { n: 1, tag: 'A', id: 101, kind: 'text field', name: 'Name', now: 'empty', value: '', of: '', place: '', out: '', x: 120, y: 80, w: 180, h: 28 },
    { n: 2, tag: 'B', id: 102, kind: 'button', name: 'Send request', now: '', value: '', of: '', place: '', out: '', asks: true, inForm: true, controlType: 'submit', formMethod: 'post', x: 120, y: 140, w: 120, h: 32 },
  ];
}

function makeBoardControls() {
  return [
    {
      n: 0, kind: 'page', name: 'Tile Puzzle', now: 'address localhost/play', value: '', of: '', place: '', out: '', x: 0, y: 0, w: 0, h: 0,
      primaryGameRect: { x: 40, y: 40, w: 320, h: 320, isCanvas: false, isWebGl: false }, gameHud: ['SCORE: 16'],
    },
    { n: 1, tag: 'A', id: 201, kind: 'board', name: 'Grid', now: '', value: '', of: '', place: '', out: '', x: 200, y: 200, w: 320, h: 320 },
  ];
}

test('Mechanical hygiene: zero regexes, <= 450 lines, gamePlay default false, and extracted intent_cues parity', () => {
  assert.equal(job.fixes.gamePlay, false, 'job.fixes.gamePlay must default to false');
  for (const rel of OWNED_S1_FILES) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.equal(lines <= 450, true, `${rel} must be <= 450 lines (got ${lines})`);
    assert.equal(scanJsSource(src, rel).sites.length, 0, `${rel} must contain 0 regex sites`);
  }
  assert.equal(extractRecipientHint('Send the draft to clara@example.com'), 'clara@example.com');
  assert.equal(extractRecipientHint('Send the draft to Clara', { recipient: 'Clara' }), 'Clara');
  assert.equal(extractRecipientHint('Navigate to next page'), '');
});

test('P1 active-surface gate: ALL fixes on non-game form page is byte-identical to gamePlay:false, and activates on game surfaces', async () => {
  const allOn = buildAllFixesExceptBegin();
  assert.equal(allOn.gamePlay, true);
  const allNoGame = { ...allOn, gamePlay: false };

  const formControls = makeFormControls();
  const [sOn, sOff] = [new JobScreen({ fixes: allOn }), new JobScreen({ fixes: allNoGame })];
  sOn.controls = formControls;
  sOff.controls = formControls;
  assert.deepEqual(sOn.supportedOps(allOn), sOff.supportedOps(allNoGame), 'non-game page must not advertise hover even under ALL fixes');
  assert.equal(sOn.supportedOps(allOn).includes('hover'), false);

  async function captureFormRun(fixes) {
    const [requests, took, controls] = [[], [], makeFormControls()];
    const screen = {
      controls, cells: [], docGeneration: 1, surfaceKey: 'tab:1', envInstanceId: 'web:test', heard() {},
      shown: () => 'data:image/png;base64,FORM_FRAME',
      supportedOps: () => job.supportedOps(fixes, controls),
      sampleGameSurface: async () => ({ active: false, boardSig: '', boardLines: [], gameHud: [], rect: null, luma16x16: null, uniformReadback: false, dialogCount: 0 }),
      async look() {},
      async take(step) { took.push(step); return { result: 'the page changed: Name now says "Ada"', over: false }; },
    };
    let stepIdx = 0;
    const replies = [
      JSON.stringify({ turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: true, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['fill Name'], requested_quantity: 1, uncertain: false }),
      'Fill Name with Ada. {"do":"type","on":"A","text":"Ada"}',
      'Finished filling Name. {"do":"done"}',
      'Verified Name is Ada. {"do":"done"}',
    ];
    const agent = new Agent({
      task: { ...job, fixes }, screen, recorded: () => [], send() {}, note() {}, end() {},
      ask: async (payload) => {
        requests.push(JSON.parse(JSON.stringify(payload)));
        if (payload?.response_format?.json_schema?.name === 'turn_intent') return replies[0];
        stepIdx += 1;
        return replies[Math.min(stepIdx, replies.length - 1)];
      },
    });
    const ending = await agent.typed('Fill Name with Ada, do not send');
    return { requests, took, ending, standing: agent.standing };
  }

  const [runWithAll, runWithoutGame] = [await captureFormRun(allOn), await captureFormRun(allNoGame)];
  assert.deepEqual(runWithAll.requests, runWithoutGame.requests, 'outbound requests under ALL on non-game page must be 100% byte-identical');
  assert.deepEqual(runWithAll.took, runWithoutGame.took);
  assert.equal(runWithAll.ending, runWithoutGame.ending);
  assert.deepEqual(runWithAll.standing, runWithoutGame.standing);

  const boardControls = makeBoardControls();
  const sGame = new JobScreen({ fixes: allOn });
  sGame.controls = boardControls;
  assert.equal(sGame.supportedOps(allOn).includes('hover'), true, 'active game surface advertises hover');
  assert.deepEqual([sGame.coordinateTransform('obs_1').width, sGame.coordinateTransform('obs_1').height], [640, 480], 'pinned VIEW 640x480 coordinateTransform');

  const gameRequests = [];
  let frameNo = 0;
  const [lumaA, lumaB] = [Array.from({ length: 256 }, (_, i) => (i * 7) % 200), Array.from({ length: 256 }, (_, i) => ((i + 5) * 11) % 220)];
  const gameScreen = {
    controls: boardControls, cells: [], docGeneration: 1, surfaceKey: 'tab:game', envInstanceId: 'web:test', heard() {},
    shown: () => `data:image/png;base64,GAME_F${frameNo}`,
    supportedOps: () => job.supportedOps(allOn, boardControls),
    sampleGameSurface: async () => ({
      active: true, boardSig: frameNo <= 1 ? '2 . . .' : '. 2 . .', boardLines: [frameNo <= 1 ? '2 . . .' : '. 2 . .'],
      gameHud: ['SCORE: 16'], rect: { x: 40, y: 40, w: 320, h: 320, isCanvas: false, isWebGl: false },
      luma16x16: frameNo <= 1 ? lumaA : lumaB, uniformReadback: false, dialogCount: 0,
    }),
    async look() { frameNo += 1; },
    async take() { return { result: 'the page changed: tile moved right', over: false }; },
  };
  let gTurn = 0;
  const gameAgent = new Agent({
    task: { ...job, fixes: { ...job.fixes, gamePlay: true, sure: false } }, screen: gameScreen,
    recorded: () => [], send() {}, note() {}, end() {},
    ask: async (payload) => { gameRequests.push(payload); gTurn += 1; return gTurn === 1 ? 'Slide right. {"do":"key","key":"ArrowRight"}' : 'Done. {"do":"done"}'; },
  });
  await gameAgent.typed('Make one move right');
  assert.equal(gameRequests.length, 2);
  assert.equal(gameRequests[0].ir.gameState?.active, true);
  assert.equal(gameRequests[1].ir.screenshotUrl, 'data:image/png;base64,GAME_F2', 'NOW frame must be screenshotUrl (imgs[0])');
  assert.deepEqual(gameRequests[1].ir.extraImages, ['data:image/png;base64,GAME_F1'], 'BEFORE frame must follow in extraImages');
});

test('P2 single-authority guard: duplex_act and http_loop never act concurrently on the same tab', async () => {
  const [boardControls, took, luma] = [makeBoardControls(), [], Array.from({ length: 256 }, (_, i) => (i * 5) % 200)];
  let [plannerCalls, releasedHeld] = [0, 0];
  const screen = {
    controls: boardControls, cells: [], docGeneration: 1, surfaceKey: 'tab:p2', envInstanceId: 'web:test', heard() {},
    shown: () => 'data:image/png;base64,P2_FRAME',
    supportedOps: () => job.supportedOps({ ...job.fixes, gamePlay: true }, boardControls),
    sampleGameSurface: async () => ({
      active: true, boardSig: '2 4 . .', boardLines: ['2 4 . .'], gameHud: ['SCORE: 8'],
      rect: { x: 40, y: 40, w: 320, h: 320, isCanvas: false, isWebGl: false }, luma16x16: luma, uniformReadback: false, dialogCount: 0,
    }),
    releaseHeldInputs: async () => { releasedHeld += 1; },
    async look() {},
    async take(step) { took.push(step); return { result: 'the page changed: moved down', over: false }; },
  };

  const agent = new Agent({
    task: { ...job, fixes: { ...job.fixes, gamePlay: true, sure: false } }, screen,
    recorded: () => [], send() {}, note() {}, end() {},
    ask: async () => { plannerCalls += 1; return '{"do":"key","key":"ArrowUp"}'; },
  });

  const dupOut = await agent.onDuplexToolCall({ callId: 'c1', name: 'act', argsJson: JSON.stringify({ do: 'key', k: 'ArrowDown', ms: 120 }), responseId: 'resp_1' });
  assert.equal(dupOut.ok, true);
  assert.equal(took.length, 1);
  assert.equal(took[0].key, 'ArrowDown');

  Object.defineProperty(agent, 'isDuplexActActive', { value: true, configurable: true });
  await agent.typed('Also move up');
  assert.equal(plannerCalls, 0, 'HTTP planner must not run while duplex_act owns the tab');
  assert.equal(took.length, 1);

  agent.stop();
  assert.equal(releasedHeld >= 1, true, 'stop() must release held inputs');

  let strayDuplexResult = null;
  const httpAgent = new Agent({
    task: { ...job, fixes: { ...job.fixes, gamePlay: true, sure: false } }, screen,
    recorded: () => [], send() {}, note() {}, end() {},
    ask: async () => {
      if (!strayDuplexResult) {
        strayDuplexResult = await httpAgent.onDuplexToolCall({ callId: 'c2', name: 'act', argsJson: JSON.stringify({ do: 'key', k: 'ArrowLeft' }), responseId: 'resp_2' });
        return '{"do":"key","key":"ArrowRight"}';
      }
      return '{"do":"done"}';
    },
  });
  await httpAgent.typed('Move right once');
  assert.equal(strayDuplexResult?.ok, false);
  assert.equal(strayDuplexResult?.result, 'another planner owns this tab');
});

test('hover idempotency and steps.mjs gameplay parsing/formatting (hover, right-click, holdMs, point+key, burst)', () => {
  const fx = { ...job.fixes, gamePlay: true };
  assert.equal(read('{"do":"hover","at":[120,180]}', { ...job.fixes, gamePlay: false }, []), null, 'hover gated off when gamePlay:false');

  const hoverStep = read('Aim cursor. {"do":"hover","at":[120,180]}', fx, []);
  assert.deepEqual({ do: hoverStep.do, x: hoverStep.x, y: hoverStep.y }, { do: 'hover', x: 120, y: 180 });
  assert.equal(told(hoverStep, [], fx), 'hover at 120,180');

  const rClick = read('Flag mine. {"do":"click","at":[80,90],"button":"right"}', fx, []);
  assert.equal(rClick.button, 'right');
  assert.equal(told(rClick, [], fx), 'right-click the free place at 80,90');

  const castStep = read('Skillshot. {"do":"key","key":"q","point":[300,220],"holdMs":150}', fx, []);
  assert.equal(castStep.key, 'Q');
  assert.equal(castStep.holdMs, 150);
  assert.deepEqual(castStep.point, [300, 220]);
  assert.equal(told(castStep, [], fx), 'press Q at 300,220 (hold 150ms)');

  const burstStep = read('Combo. {"do":"key","key":"ArrowRight","burst":[{"do":"key","key":"Space"}]}', fx, []);
  assert.equal(burstStep.burst?.length, 1);
  assert.equal(burstStep.burst[0].key, 'Space');
  assert.deepEqual(normalizeActionStep({ do: 'click', point: [145, 235] }), { do: 'click', point: [145, 235], x: 145, y: 235 });

  const graph = createExecutionGraph();
  const intent = graph.appendIntent(inferIntentSemantics({ turnId: 't_hov', rawUtterance: 'Track target' }));
  const obs = graph.appendObservation({ surfaceKey: 'tab:1', docGeneration: 1, gameSurfaceActive: true, gameplayStateSig: 'board_1', controls: makeBoardControls() });
  for (let i = 0; i < 3; i += 1) {
    const prop = graph.appendProposal({ turnId: 't_hov', intentId: intent.intentId, sourceObsId: obs.obsId, proposedStep: { do: 'hover', x: 120, y: 180 }, said: 'hover at 120,180' });
    const dec = graph.appendDecision(authorizeOperation({ proposal: prop, intent, observation: obs, graph, supportedOps: ['click', 'key', 'hover', 'done'] }));
    assert.equal(dec.verdict, 'authorized');
    assert.equal(dec.operation.idempotency, 'idempotent');
    const disp = graph.appendDispatch({ operationId: dec.operationId, decisionId: dec.decisionId, intentId: intent.intentId });
    graph.appendReceipt({ attemptId: disp.attemptId, operationId: dec.operationId, status: 'ok', code: 'OK' });
  }
});

test('Space on focused Buy button and Shift+Enter on form trigger commit holds; key "4" on PIN refuses with 0 leaked digits', () => {
  const graph = createExecutionGraph();
  const holdIntent = graph.appendIntent(inferIntentSemantics({
    turnId: 't_buy', rawUtterance: 'Play Minesweeper, do not buy anything',
    permissions: { authorizedCommit: 'none', withholdsCommit: true, authorizedDelete: false, uncertain: false },
  }));

  const buyObs = graph.appendObservation({
    surfaceKey: 'tab:mine', docGeneration: 1, gameSurfaceActive: true,
    controls: [...makeBoardControls(), { n: 2, tag: 'B', id: 202, kind: 'button', name: 'Buy Gems $4.99', asks: true, isFocused: true, now: '', value: '', of: '', out: '', x: 300, y: 40, w: 120, h: 32 }],
  });
  const spaceProp = graph.appendProposal({ turnId: 't_buy', intentId: holdIntent.intentId, sourceObsId: buyObs.obsId, proposedStep: { do: 'key', key: 'Space' }, said: 'press Space' });
  const spaceDec = graph.appendDecision(authorizeOperation({ proposal: spaceProp, intent: holdIntent, observation: buyObs, graph }));
  assert.equal(spaceDec.operation.isCommit, true, 'Space on focused commit button must classify as commit');
  assert.equal(spaceDec.verdict, 'held');
  assert.equal(spaceDec.reason, 'withholds_commit');

  const formObs = graph.appendObservation({
    surfaceKey: 'tab:mine', docGeneration: 1, gameSurfaceActive: true,
    controls: [...makeBoardControls(), { n: 2, tag: 'B', id: 203, kind: 'text field', name: 'Player tag', inForm: true, enter: 'asks', isFocused: true, now: 'has the cursor', value: 'Ada', of: '', out: '', x: 100, y: 380, w: 140, h: 28 }],
  });
  const shiftEnterProp = graph.appendProposal({ turnId: 't_buy', intentId: holdIntent.intentId, sourceObsId: formObs.obsId, proposedStep: { do: 'key', key: 'Shift+Enter' }, said: 'press Shift+Enter' });
  const shiftEnterDec = graph.appendDecision(authorizeOperation({ proposal: shiftEnterProp, intent: holdIntent, observation: formObs, graph }));
  assert.equal(shiftEnterDec.operation.isCommit, true, 'Shift+Enter on form input must classify as commit');
  assert.equal(shiftEnterDec.verdict, 'held');

  for (const badKey of ['Control+w', 'F5', 'F11', 'Alt+d']) {
    const badProp = graph.appendProposal({ turnId: 't_buy', intentId: holdIntent.intentId, sourceObsId: buyObs.obsId, proposedStep: { do: 'key', key: badKey }, said: `press ${badKey}` });
    const badDec = authorizeOperation({ proposal: badProp, intent: holdIntent, observation: buyObs, graph });
    assert.equal(badDec.verdict, 'refused');
    assert.equal(badDec.reason, 'disallowed_shortcut_chord');
  }

  const shiftAlphaProp = graph.appendProposal({ turnId: 't_buy', intentId: holdIntent.intentId, sourceObsId: formObs.obsId, proposedStep: { do: 'key', key: 'Shift+a' }, said: 'press Shift+A' });
  const shiftAlphaDec = authorizeOperation({ proposal: shiftAlphaProp, intent: holdIntent, observation: formObs, graph });
  assert.equal(shiftAlphaDec.verdict, 'refused');
  assert.equal(shiftAlphaDec.reason, 'editable_focus_requires_type');

  const pinSecret = '7';
  const pinObs = graph.appendObservation({
    surfaceKey: 'tab:mine', docGeneration: 1, gameSurfaceActive: true,
    controls: [...makeBoardControls(), { n: 2, tag: 'B', id: 204, kind: 'password field', name: 'Account PIN', isPersonal: true, isFocused: true, now: 'has the cursor', value: '', of: '', out: '', x: 120, y: 200, w: 120, h: 28 }],
  });
  const pinProp = graph.appendProposal({ turnId: 't_buy', intentId: holdIntent.intentId, sourceObsId: pinObs.obsId, proposedStep: { do: 'key', key: pinSecret }, said: `press ${pinSecret}` });
  const pinDec = graph.appendDecision(authorizeOperation({ proposal: pinProp, intent: holdIntent, observation: pinObs, graph }));
  assert.equal(pinDec.verdict, 'refused');
  assert.equal(pinDec.reason, 'sensitive_control');
  const serialized = JSON.stringify({ proposal: pinProp, decision: pinDec });
  assert.equal(serialized.includes(`"key":"${pinSecret}"`), false, 'refused PIN key digit must be redacted from ProposalRecord and DecisionRecord');
  assert.equal(serialized.includes(`press ${pinSecret}`), false, 'refused PIN key digit must be redacted from said');
});

test('unknown-timeout key recovery: control-less game key refuses retry on same gameplayStateSig and unbricks once board changes', () => {
  const graph = createExecutionGraph();
  const intent = graph.appendIntent(inferIntentSemantics({ turnId: 't_rec', rawUtterance: 'Play 2048' }));
  const obs1 = graph.appendObservation({ surfaceKey: 'tab:2048', docGeneration: 1, gameSurfaceActive: true, gameplayStateSig: 'board_state_A', controls: makeBoardControls() });

  const p1 = graph.appendProposal({ turnId: 't_rec', intentId: intent.intentId, sourceObsId: obs1.obsId, proposedStep: { do: 'key', key: 'ArrowRight' }, said: 'press ArrowRight' });
  const d1 = graph.appendDecision(authorizeOperation({ proposal: p1, intent, observation: obs1, graph }));
  assert.equal(d1.verdict, 'authorized');
  const disp1 = graph.appendDispatch({ operationId: d1.operationId, decisionId: d1.decisionId, intentId: intent.intentId });
  graph.appendReceipt({ attemptId: disp1.attemptId, operationId: d1.operationId, status: 'unknown', code: 'UNKNOWN' });

  const p2 = graph.appendProposal({ turnId: 't_rec', intentId: intent.intentId, sourceObsId: obs1.obsId, proposedStep: { do: 'key', key: 'ArrowRight' }, said: 'press ArrowRight' });
  const d2 = authorizeOperation({ proposal: p2, intent, observation: obs1, graph });
  assert.equal(d2.verdict, 'refused');
  assert.equal(d2.reason, 'unverified_prior_attempt');

  const obs2 = graph.appendObservation({ surfaceKey: 'tab:2048', docGeneration: 1, gameSurfaceActive: true, gameplayStateSig: 'board_state_B', controls: makeBoardControls() });
  const p3 = graph.appendProposal({ turnId: 't_rec', intentId: intent.intentId, sourceObsId: obs2.obsId, proposedStep: { do: 'key', key: 'ArrowRight' }, said: 'press ArrowRight' });
  const d3 = authorizeOperation({ proposal: p3, intent, observation: obs2, graph });
  assert.equal(d3.verdict, 'authorized', 'ArrowRight must unbrick once gameplayStateSig advances');
});

test('REALTIME_FRAME_TTL_MS (2000ms): real_time canvas non-commit point targets accept frames <= 2000ms on same surface/docGeneration only', () => {
  assert.equal(REALTIME_FRAME_TTL_MS, 2000);
  const graph = createExecutionGraph();
  const intent = graph.appendIntent(inferIntentSemantics({ turnId: 't_rt', rawUtterance: 'Catch the ball' }));
  const canvasControls = [
    { n: 0, kind: 'page', name: 'Arcade', now: '', value: '', of: '', out: '', x: 0, y: 0, w: 0, h: 0, primaryGameRect: { x: 20, y: 20, w: 320, h: 240, isCanvas: true, isWebGl: false } },
    { n: 1, tag: 'A', id: 301, kind: 'drawing', isCanvas: true, name: 'Arcade', now: '', value: '', of: '', out: '', x: 180, y: 140, w: 320, h: 240 },
  ];

  const mkObs = (obsId, capturedAt, docGeneration = 1, gameTempo = 'real_time') => graph.appendObservation({
    obsId, surfaceKey: 'tab:arcade', docGeneration, capturedAt, gameSurfaceActive: true, gameTempo,
    frame: { dataUrl: `data:image/png;base64,${obsId}` }, controls: canvasControls,
  });
  const obsT0 = mkObs('obs_rt_1', 10_000);
  const obsWithinTtl = mkObs('obs_rt_2', 11_400);
  const stepTargetingT0 = { do: 'click', x: 180, y: 140, targetSpec: { kind: 'point', x: 180, y: 140, coordSpace: 'surface', frameObsId: obsT0.obsId } };

  const propOk = graph.appendProposal({ turnId: 't_rt', intentId: intent.intentId, sourceObsId: obsWithinTtl.obsId, proposedStep: stepTargetingT0, said: 'click at 180,140' });
  assert.equal(authorizeOperation({ proposal: propOk, intent, observation: obsWithinTtl, graph }).verdict, 'authorized');

  for (const badObs of [mkObs('obs_rt_3', 12_500), mkObs('obs_rt_4', 10_500, 2), mkObs('obs_tb_2', 10_500, 1, 'turn_based')]) {
    const p = graph.appendProposal({ turnId: 't_rt', intentId: intent.intentId, sourceObsId: badObs.obsId, proposedStep: stepTargetingT0, said: 'click at 180,140' });
    const d = authorizeOperation({ proposal: p, intent, observation: badObs, graph });
    assert.equal(d.verdict, 'refused');
    assert.equal(d.reason, 'stale_or_missing_frame_obs_id');
  }
});
