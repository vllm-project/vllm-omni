// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { test } from 'node:test';

import {
  adapterCapabilities,
  asIntent,
  asObservation,
  asPlan,
  asSpeech,
  asVerify,
  canonicalizePointStep,
  createIntentIR,
  createObservationIR,
  createPlanIR,
  createSpeechIR,
  createVerifyIR,
  decodeRole,
  DEFAULT_SURFACE_ID,
  encodeRole,
  getRoleAdapter,
  intentToWireText,
  isPlanFalsified,
  isSensitiveControl,
  listRoleAdapters,
  mergeGroundingIntoPlan,
  molmoweb2,
  normalizePointToView,
  PERSONAL_REFUSAL,
  planSignature,
  planToJobStep,
  planToWireText,
  rankCouncilPlans,
  refinePlanWithPoint,
  registerRoleAdapter,
  resolvePointToControl,
  SURFACE_OPS,
  talk,
  VIEW_BOX,
} from '../../apps/vlive/web/models/index.mjs';
import {
  compilePred,
  createModelGraph,
  createSessionGraph,
  defineRole,
  deriveRoutingContext,
  iterate,
  leaf,
  matchFilter,
  parallel,
  parseEndpointSpec,
  parseTopologySpec,
  pipe,
  reduceListeners,
  resolveTopology,
  route,
  votePlans,
} from '../../apps/vlive/web/runtime/model_graph.mjs';
import { Session } from '../../apps/vlive/web/runtime/session.mjs';
import { heldStep } from '../../apps/vlive/web/tasks/job/guard.mjs';
import { told } from '../../apps/vlive/web/tasks/job/steps.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const thing = (n, kind, name, more = {}) => ({
  n,
  tag: ' ABCDEFGH'[n],
  id: n,
  kind,
  name,
  of: '',
  now: '',
  value: '',
  place: '',
  out: '',
  x: 100,
  y: 60 * n,
  w: 80,
  h: 28,
  ...more,
});

test('Canonical IR zero-copy contracts, MolmoWeb2 mimicry codec, and custom adapter registration', () => {
  assert.deepEqual(VIEW_BOX, { width: 640, height: 480 });
  assert.ok(listRoleAdapters().includes('molmoweb2'));
  assert.equal(molmoweb2.id, 'molmoweb2');
  assert.equal(adapterCapabilities('molmoweb2').silentWorker, true);

  const rawSound = [new ArrayBuffer(32)];
  const rawControls = [thing(1, 'button', 'Menu', { x: 320, y: 120, w: 80, h: 24 })];
  const obs = createObservationIR({ jobText: 'Open Menu', sound: rawSound, controls: rawControls, screenshotUrl: 'data:img' });
  assert.equal(obs.sound, rawSound, 'must keep sound array by reference');
  assert.equal(obs.controls, rawControls, 'must keep controls array by reference');
  assert.equal(asIntent({ action: 'stop' }).urgent, true);
  assert.equal(createPlanIR({ op: 'done' }).op, 'done');
  assert.equal(createVerifyIR({ verdict: 'approve' }).verdict, 'approve');
  assert.equal(createSpeechIR({ text: 'Ready' }).text, 'Ready');
  assert.equal(asSpeech({ text: 'Hi' }).irKind, 'speech');
  assert.equal(asVerify({ verdict: 'revise' }).irKind, 'verify');

  // MolmoWeb2 prompt uses authentic system="molmoweb", zero Qwen <tools>, and decodes BOTH allenai/molmoweb2_9B <tool_call> (0..1000) and <point x="50.0" y="25.0"/>
  const req = encodeRole('molmoweb2', 'grounder', { ...obs, targetQuery: 'Menu button' }, {});
  assert.equal(req.messages[0].role, 'system');
  assert.equal(req.messages[0].content, 'molmoweb');
  assert.ok(req.messages.at(-1).content.at(-1).text.startsWith('\n'));
  const reqJson = JSON.stringify(req);
  assert.ok(!reqJson.includes('<tools>') && !reqJson.includes('<tool_call>'));
  const grounded = decodeRole('molmoweb2', 'grounder', '<point x="50.0" y="25.0" alt="Menu"/>', obs, {});
  assert.equal(grounded.targetId, 1);
  assert.deepEqual(grounded.point, [320, 120]);
  assert.deepEqual(normalizePointToView([500, 250], 'norm1000'), [320, 120]);

  // Authentic allenai/molmoweb2_9B <tool_call> wire outputs: left_click (0..1000), coordinate-less focused type, +pixels=up scroll, key, terminate, and multi-turn history
  const authControls = [
    thing(1, 'text field', 'Search', { x: 160, y: 80, w: 140, h: 28, isFocused: true, now: 'has the cursor' }),
    thing(2, 'button', 'Menu', { x: 320, y: 120, w: 80, h: 24 }),
  ];
  const authObs = createObservationIR({
    jobText: 'Search for mugs',
    controls: authControls,
    screenshotUrl: 'data:img',
    past: [{ said: 'click text field "Search"', result: 'the page changed: "Search" has the cursor', held: false }],
  });
  const multiTurnReq = encodeRole('molmoweb2', 'planner', authObs, {});
  assert.equal(multiTurnReq.messages[0].content, 'molmoweb');
  assert.ok(multiTurnReq.messages.at(-1).content.at(-1).text.includes('Here is the next screenshot. Think about what to do next.'));
  assert.equal(
    decodeRole('molmoweb2', 'planner', 'Clicking Menu.\n<tool_call>{"name":"molmoweb","arguments":{"action":"left_click","coordinate":[500,250]}}</tool_call>', authObs).targetId,
    2,
  );
  const typedFocused = decodeRole('molmoweb2', 'planner', 'Typing.\n<tool_call>{"arguments":{"action":"type","text":"ceramic mug"}}</tool_call>', authObs);
  assert.equal(typedFocused.op, 'type');
  assert.equal(typedFocused.targetId, 1);
  assert.equal(typedFocused.text, 'ceramic mug');
  assert.ok(decodeRole('molmoweb2', 'planner', '<tool_call>{"arguments":{"action":"scroll","pixels":400}}</tool_call>', authObs).dy < 0);
  assert.ok(decodeRole('molmoweb2', 'planner', '<tool_call>{"arguments":{"action":"scroll","pixels":-400}}</tool_call>', authObs).dy > 0);
  assert.equal(decodeRole('molmoweb2', 'planner', '<tool_call>{"arguments":{"action":"key","keys":["enter"]}}</tool_call>', authObs).key, 'Enter');
  assert.equal(decodeRole('molmoweb2', 'planner', '<tool_call>{"arguments":{"action":"terminate"}}</tool_call>', authObs).op, 'done');
  const qaAnswer = decodeRole(
    'molmoweb2',
    'planner',
    'Found the hours.\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","answer":"Open Tue-Sat 10 AM - 7 PM."}}</tool_call>',
    { ...authObs, jobText: 'What are the hours?' },
  );
  assert.equal(qaAnswer.op, 'tell');
  assert.equal(qaAnswer.text, 'Open Tue-Sat 10 AM - 7 PM.');
  const actionDone = decodeRole(
    'molmoweb2',
    'planner',
    'Added.\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","answer":"Added noodles to bag."}}</tool_call>',
    authObs,
    { instructions: 'Only click, type, scroll, key, or done.' },
  );
  assert.equal(actionDone.op, 'done');
  const indirectQuestionTell = decodeRole(
    'molmoweb2',
    'planner',
    'Found Friday hours.\n<tool_call>{"name":"computer_use","arguments":{"action":"terminate","answer":"Heron Café stays open until 11:30 PM on Fridays."}}</tool_call>',
    asObservation({ jobText: "I'd like to know how late the Heron Café stays open on Fridays.", controls: authControls }),
    {
      instructions: 'Only click, type, scroll, key, or done.',
      formattedMoment: "The job: I'd like to know how late the Heron Café stays open on Fridays.\n\nSteps so far:\n- say that the job is done (the job asks to be told something, and nothing was told yet)\n\nWhat can be seen now:\nA. text field",
    },
  );
  assert.equal(indirectQuestionTell.op, 'tell', 'NOT_TOLD hold must unlock terminate.answer -> op: tell on indirect questions');
  assert.equal(indirectQuestionTell.text, 'Heron Café stays open until 11:30 PM on Fridays.');
  // #312/#314: mid-job talk:change keeps Turn 0 immutable for 100% KV-prefix hit while highlighting exact diffSpan delta
  encodeRole('molmoweb2', 'planner', createObservationIR({ jobText: '茉莉奶绿要两杯，都是中杯，冰去掉，糖要三分，放到购物车里。', controls: authControls, screenshotUrl: 'data:img0' }), {});
  const teaChanged = encodeRole(
    'molmoweb2',
    'planner',
    createObservationIR({
      jobText: '茉莉奶绿要两杯，都是大杯，冰去掉，糖要三分，放到购物车里。',
      controls: authControls,
      screenshotUrl: 'data:img1',
      past: [{ said: 'click button "去冰"', result: 'the page changed', held: false }],
    }),
    {},
  );
  assert.equal(teaChanged.messages[1].content, '茉莉奶绿要两杯，都是中杯，冰去掉，糖要三分，放到购物车里。', 'Turn 0 order must stay immutable for KV prefix cache');
  const teaLiveText = teaChanged.messages.at(-1).content.find((p) => p.type === 'text').text;
  assert.ok(
    teaLiveText.includes(
      'USER CORRECTION — DO NOT FOLLOW "都是中杯", CHANGE "都是中杯" -> "都是大杯" BEFORE FINISHING: 茉莉奶绿要两杯，都是大杯，冰去掉，糖要三分，放到购物车里。',
    ),
  );
  const teaFollowUp = encodeRole(
    'molmoweb2',
    'planner',
    createObservationIR({
      jobText: '茉莉奶绿要两杯，都是大杯，冰去掉，糖要三分，放到购物车里。',
      controls: authControls,
      screenshotUrl: 'data:img2',
      past: [
        { said: 'click button "去冰"', result: 'the page changed', held: false },
        { said: 'click button "+"', result: 'the page changed', held: false },
      ],
    }),
    {},
  );
  assert.equal(teaFollowUp.messages[1].content, '茉莉奶绿要两杯，都是中杯，冰去掉，糖要三分，放到购物车里。');
  assert.ok(teaFollowUp.messages.at(-1).content.find((p) => p.type === 'text').text.includes('CHANGE "都是中杯" -> "都是大杯"'));
  // Direct raw spoken-wrapper encode (HEARD_AND_WRITTEN -> HEARD_AND_CHANGED without createObservationIR) must strip wrapper before diffSpan
  encodeRole('molmoweb2', 'planner', {
    jobText: 'what the person says in the recording. Written down from it, where a name may be spelled differently: Find the article about the arctic fox and add it to my reading list with the label school.',
    controls: authControls,
    screenshotUrl: 'data:fox0',
    past: [],
  }, {});
  const bearChanged = encodeRole('molmoweb2', 'planner', {
    jobText: 'what the person says in the recording, first the job and then what they changed. The job as it is now, where a name may be spelled differently: Find the article about the polar bear and add it to my reading list with the label school.',
    controls: authControls,
    screenshotUrl: 'data:fox1',
    past: [{ said: 'click button "Search"', result: 'the page changed', held: false }],
  }, {});
  assert.equal(bearChanged.messages[1].content, 'Find the article about the arctic fox and add it to my reading list with the label school.');
  assert.ok(
    bearChanged.messages
      .at(-1)
      .content.find((p) => p.type === 'text')
      .text.includes(
        'USER CORRECTION — DO NOT FOLLOW "arctic fox", CHANGE "arctic fox" -> "polar bear" BEFORE FINISHING: Find the article about the polar bear and add it to my reading list with the label school.',
      ),
  );
  const teaAfterCommit = encodeRole(
    'molmoweb2',
    'planner',
    createObservationIR({
      jobText: '茉莉奶绿要两杯，都是大杯，冰去掉，糖要三分，放到购物车里。',
      asSaid: 'The job was "...". What they changed: 大杯',
      controls: authControls,
      screenshotUrl: 'data:img3',
      past: [
        { said: 'click button "去冰"', result: 'the page changed', held: false },
        { said: 'click button "+"', result: 'the page changed', held: false },
        { said: 'click button "Place order"', result: 'the page changed: "Basket (1)" became "Basket (0)"; in sight now: "Thank you for your order", "Your basket is empty."', held: false },
      ],
    }),
    {},
  );
  const receiptLiveText = teaAfterCommit.messages.at(-1).content.find((p) => p.type === 'text').text;
  assert.ok(
    !receiptLiveText.includes('USER CORRECTION') && !receiptLiveText.includes('Updated user request'),
    'post-checkout receipt turn must not re-inject USER CORRECTION on thank-you screens',
  );
  assert.ok(
    receiptLiveText.includes('Order/submission succeeded (the basket/form resets after checkout)'),
    'post-checkout receipt must clarify empty basket',
  );
  assert.equal(
    decodeRole('molmoweb2', 'verifier', 'VERDICT: APPROVE', authObs).verdict,
    'approve',
  );
  assert.equal(
    decodeRole('molmoweb2', 'verifier', 'Clicking Branches is logical.\nDo not APPROVE.', authObs).verdict,
    'reject',
  );
  assert.equal(
    createObservationIR({ jobText: 'what the person says in the recording. Written down from it, where a name may be spelled differently: Read Hilltop hours' }).jobText,
    'Read Hilltop hours',
  );
  const bulletReq = encodeRole(
    'molmoweb2',
    'planner',
    createObservationIR({ jobText: 'Find pottery', controls: authControls, screenshotUrl: 'data:img', extraImages: ['data:crop'] }),
    { formattedMoment: 'The job: Find pottery\n\nSteps so far (the last 1):\n- Look up pottery. So: 2 times: click text field "Search" (the page changed)\n\nWhat can be seen now:\nA. text field "Search"' },
  );
  assert.equal(bulletReq.messages.at(-1).content.filter((p) => p.type === 'image_url').length, 1, 'molmoweb2 must not receive zoomed extraImages crop');
  assert.ok(JSON.stringify(bulletReq.messages).includes('computer_use'));
  const multiCtrlObs = createObservationIR({
    jobText: 'Search for pottery',
    controls: [
      thing(1, 'dropdown', 'Sort by', { x: 400, y: 80 }),
      thing(2, 'text field', 'Search catalogue', { x: 160, y: 80 }),
    ],
  });
  assert.equal(
    decodeRole('molmoweb2', 'planner', 'Typing.\n<tool_call>{"name":"computer_use","arguments":{"action":"type","text":"pottery"}}</tool_call>', multiCtrlObs).targetId,
    2,
  );
  const tablePlan = decodeRole('qwen_omni', 'planner', 'Update cell.\n{"do":"type","row":"Travel","column":"Amount","text":"450"}', multiCtrlObs);
  assert.equal(tablePlan.needsGrounding, false);
  assert.ok(planToWireText(tablePlan, multiCtrlObs.controls).includes('"row":"Travel","column":"Amount"'));
  const canvasControls = [thing(1, 'drawing', 'Poster Canvas', { x: 320, y: 240, w: 400, h: 300 })];
  const qwenCanvas = decodeRole('qwen_omni', 'planner', 'Click balloon.\n{"do":"click","on":"A","what":"red balloon"}', { controls: canvasControls });
  assert.equal(qwenCanvas.needsGrounding, true);
  const groundedCanvas = mergeGroundingIntoPlan(qwenCanvas, asPlan({ op: 'click', point: [500, 500], coordSpace: 'norm1000' }), canvasControls);
  assert.equal(groundedCanvas.targetId, null);
  assert.ok(planToWireText(groundedCanvas, canvasControls).includes('"at":[320,240]'));

  // Range slider track-click preserves BOTH on:"A" AND at:[x,y] so Item 16 interpolates slider value along the track
  const sliderControls = [thing(1, 'slider', 'Max Price', { x: 320, y: 180, w: 200, h: 24 })];
  const sliderClick = decodeRole(
    'molmoweb2',
    'planner',
    'Click slider at $60.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[438,375]}}</tool_call>',
    { controls: sliderControls },
  );
  assert.equal(sliderClick.targetId, 1);
  assert.ok(planToWireText(sliderClick, sliderControls).includes('"on":"A","at":[280,180]'));
  const sliderDragVal = decodeRole('qwen_omni', 'planner', 'Set price to 60.\n{"do":"drag","on":"A","value":60}', { controls: sliderControls });
  assert.ok(planToWireText(sliderDragVal, sliderControls).includes('"do":"drag","on":"A","value":60'));
  const zoomWire = decodeRole('qwen_omni', 'planner', 'Zoom in.\n{"do":"zoom","at":[320,240],"scale":1.5,"direction":"in"}', { controls: canvasControls });
  assert.ok(planToWireText(zoomWire, canvasControls).includes('"do":"zoom","at":[320,240],"scale":1.5,"direction":"in"'));

  // Extensible multi-surface / open-web / desktop ops & surfaceId round-trip cleanly without rejection
  assert.equal(obs.surfaceId, DEFAULT_SURFACE_ID);
  assert.ok(SURFACE_OPS.includes('navigate') && SURFACE_OPS.includes('switch_surface') && SURFACE_OPS.includes('hotkey'));
  const navPlan = asPlan({ op: 'navigate', surfaceId: 'tab:google', url: 'https://www.google.com', rationale: 'Search parade time' });
  const switchPlan = asPlan({ op: 'switch_surface', surfaceId: 'window:calendar' });
  const hotkeyPlan = asPlan({ op: 'hotkey', surfaceId: 'desktop:main', keys: ['Meta', 'Tab'] });
  assert.notEqual(planSignature(navPlan), planSignature(asPlan({ op: 'navigate', surfaceId: 'tab:google', url: 'https://calendar.google.com' })));
  assert.equal(planToJobStep(switchPlan).surfaceId, 'window:calendar');
  assert.equal(planToJobStep(hotkeyPlan).key, 'Meta+Tab');
  assert.ok(planToWireText(navPlan).includes('"do":"navigate","surfaceId":"tab:google","url":"https://www.google.com"'));

  // <select> dropdown zero-regex option matching (Turn 1 direct type + Turn 2 OutcomeIR/options context + MODIFIER_SELECT_ALL)
  const dropControls = [
    thing(1, 'text field', 'Pin Name', { x: 160, y: 80, w: 140, h: 28, isFocused: true, now: 'has the cursor; "集合点"' }),
    thing(2, 'dropdown', '清单', { x: 320, y: 180, w: 140, h: 28, options: ['收藏', '想去', '周末活动'], now: 'chosen: 收藏; options: 收藏, 想去, 周末活动' }),
  ];
  const dropClickPlan = decodeRole(
    'molmoweb2',
    'planner',
    'Choose 周末活动 in 清单.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,375]}}</tool_call>',
    { jobText: '我想在周末活动那个清单里存一个图钉', controls: dropControls },
  );
  assert.equal(dropClickPlan.op, 'type');
  assert.equal(dropClickPlan.targetId, 2);
  assert.equal(dropClickPlan.text, '周末活动');
  // #231 item 2: once "周末活动" is already chosen, clicking near dropdown must NOT re-type "周末活动"
  const alreadyChosenControls = [dropControls[0], { ...dropControls[1], now: 'chosen: 周末活动; options: 收藏, 想去, 周末活动' }];
  const afterChosenClick = decodeRole(
    'molmoweb2',
    'planner',
    'Already set.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click","coordinate":[500,375]}}</tool_call>',
    { jobText: '我想在周末活动那个清单里存一个图钉', controls: alreadyChosenControls },
  );
  assert.equal(afterChosenClick.op, 'click', 'must not re-type already-chosen dropdown option');

  const dropTurn2Req = encodeRole(
    'molmoweb2',
    'planner',
    createObservationIR({
      jobText: '存图钉',
      controls: dropControls,
      screenshotUrl: 'data:img',
      past: [{ said: 'click dropdown "清单"', result: 'nothing was done', outcome: { code: 'SELECT_NEEDS_VALUE', options: ['收藏', '想去', '周末活动'] }, held: false }],
    }),
    {},
  );
  assert.ok(JSON.stringify(dropTurn2Req.messages).includes('周末活动'));
  const dropUnfocusedType = decodeRole(
    'molmoweb2',
    'planner',
    '<tool_call>{"name":"computer_use","arguments":{"action":"type","text":"周末活动"}}</tool_call>',
    { jobText: '存图钉', controls: dropControls, past: [{ said: 'click dropdown "清单"', result: 'nothing was done', outcome: { code: 'SELECT_NEEDS_VALUE' }, held: false }] },
  );
  assert.equal(dropUnfocusedType.targetId, 2, 'type immediately after clicking dropdown must target dropdown ahead of focused field');

  // ControlOrMeta+a handling: forwards MODIFIER_SELECT_ALL when structuredIO is active and avoids invalid key loops standalone
  const selAllStructured = decodeRole(
    'molmoweb2',
    'planner',
    '<tool_call>{"name":"computer_use","arguments":{"action":"key","keys":["ControlOrMeta+a"]}}</tool_call>',
    { jobText: 'Fix phone', controls: dropControls, fixes: { structuredIO: true } },
  );
  assert.equal(selAllStructured.op, 'key');
  assert.equal(selAllStructured.key, 'ControlOrMeta+a');
  const selAllStandalone = decodeRole(
    'molmoweb2',
    'planner',
    '<tool_call>{"name":"computer_use","arguments":{"action":"key","keys":["ControlOrMeta+a"]}}</tool_call>',
    { jobText: 'Fix phone standalone', controls: dropControls },
  );
  assert.equal(selAllStandalone.op, 'wait');
  assert.equal(planToJobStep(selAllStandalone, dropControls).dy, 0.1, 'wait plan must emit dy=0.1 so told() formats as wait instead of scroll down');

  registerRoleAdapter('custom_test_dialect', {
    label: 'Custom Test Dialect',
    capabilities: { silentWorker: true },
    encode: (_r, ir) => ({ model: 'custom', messages: [{ role: 'user', content: ir.jobText }] }),
    decode: () => asPlan({ op: 'done', rationale: 'custom ok' }),
  });
  assert.ok(listRoleAdapters().includes('custom_test_dialect'));
});

test('K=3 parallel listeners: eager <50ms stop preemption aborts K-1 slow replicas, and minQuorum tolerates dead replica', async () => {
  const aborted = [false, false];
  let urgentHookCalled = false;

  const slow1 = async (_ir, ctx) =>
    new Promise((_resolve, reject) => {
      ctx.signal.addEventListener('abort', () => {
        aborted[0] = true;
        reject(new DOMException('Aborted', 'AbortError'));
      });
    });
  const slow2 = async (_ir, ctx) =>
    new Promise((_resolve, reject) => {
      ctx.signal.addEventListener('abort', () => {
        aborted[1] = true;
        reject(new DOMException('Aborted', 'AbortError'));
      });
    });
  const fastStop = leaf({
    role: 'listener',
    adapter: 'qwen_omni',
    ask: async () => {
      await new Promise((r) => setTimeout(r, 5));
      return 'stop';
    },
  });

  const t0 = performance.now();
  const par = parallel([slow1, fastStop, slow2], reduceListeners, { minQuorum: 1 });
  const intent = await par(asObservation({ jobText: 'Stop!' }), {
    role: 'listener',
    onUrgentStop: () => {
      urgentHookCalled = true;
    },
  });
  const elapsed = performance.now() - t0;

  assert.equal(intent.action, 'stop');
  assert.equal(intent.urgent, true);
  assert.ok(elapsed < 80, `expected <80ms eager preemption, got ${elapsed}ms`);
  assert.deepEqual(aborted, [true, true], 'both slow replicas must be synchronously aborted');
  assert.equal(urgentHookCalled, true);

  // Urgent agree_yes preempts slow sibling replicas WITHOUT triggering onUrgentStop
  let yesTriggeredStop = false;
  const fastYes = async () => createIntentIR({ action: 'agree_yes', transcript: '是的 确认', urgent: true });
  const slowPeer = async (_ir, ctx) => new Promise((_r, rej) => ctx.signal.addEventListener('abort', () => rej(new Error('aborted'))));
  const yesRes = await parallel([slowPeer, fastYes], reduceListeners)({ irKind: 'observation' }, { onUrgentStop: () => { yesTriggeredStop = true; } });
  assert.equal(yesRes.action, 'agree_yes');
  assert.equal(yesTriggeredStop, false, 'agree_yes early exit must never invoke onUrgentStop');

  // Fault tolerance: 1 replica throws 500, 2 succeed -> minQuorum: 2 succeeds cleanly
  const dead = async () => {
    throw new Error('HTTP 500');
  };
  const okA = async () => createIntentIR({ action: 'new', transcript: 'Open Settings', confidence: 0.7 });
  const okB = async () => createIntentIR({ action: 'new', transcript: 'Open Settings', confidence: 0.95 });
  const survived = await parallel([dead, okA, okB], reduceListeners, { minQuorum: 2, earlyExitWhen: null })(asObservation({}));
  assert.equal(survived.transcript, 'Open Settings');
  assert.equal(survived.confidence, 0.95);
});

test('N=2 cross-dialect planners collaborate via iterate (propose_critique & debate) and conditionally escalate via pipe to MolmoWeb2', async () => {
  const controls = [
    thing(1, 'button', 'Cancel', { x: 120, y: 120, w: 80, h: 24 }),
    thing(2, 'button', 'Save Draft', { x: 320, y: 120, w: 80, h: 24 }),
    thing(3, 'drawing', 'Canvas Map', { x: 320, y: 300, w: 300, h: 200 }),
  ];
  const obs = asObservation({ jobText: 'Save the draft', controls, screenshotUrl: 'data:img' });

  // 1. propose_critique: Qwen proposes A (Cancel) -> OpenAI JSON critic says revise -> Qwen receives re-encoded feedback (0 raw JSON tags) & picks B (Save Draft)
  let qwenTurn = 0;
  let sawFeedbackInQwenPrompt = false;
  const qwenProposer = leaf({
    role: 'planner',
    adapter: 'qwen_omni',
    ask: async (body) => {
      qwenTurn += 1;
      const text = JSON.stringify(body.messages);
      if (qwenTurn === 2) {
        sawFeedbackInQwenPrompt = text.includes('Verifier feedback:') && text.includes('Button A is Cancel');
        return 'Switching to Save Draft.\n{"do": "click", "on": "B"}';
      }
      return 'Clicking A.\n{"do": "click", "on": "A"}';
    },
  });
  const jsonCritic = leaf({
    role: 'verifier',
    adapter: 'openai_json',
    ask: async (body) => {
      const parsed = JSON.parse(body.messages[1].content);
      if (parsed.proposal.targetId === 1) {
        return JSON.stringify({ verdict: 'revise', issues: ['Button A is Cancel, choose Save Draft instead.'] });
      }
      return JSON.stringify({ verdict: 'approve', issues: [] });
    },
  });

  const collaborated = await iterate({ proposer: qwenProposer, critic: jsonCritic, maxRounds: 2 })(obs, {
    budget: { calls: 0, maxCalls: 6 },
  });
  assert.equal(collaborated.targetId, 2, 'revised plan must target Save Draft (n=2)');
  assert.equal(sawFeedbackInQwenPrompt, true, 'Qwen reviser must receive verifier critique in Qwen dialect');

  // 2. Cross-dialect debate: Qwen {"do":"click","on":"B"} + MolmoWeb2 click(<point x="50.0" y="25.0"/>) -> both hit n=2 (320,120) -> Round 0 consensus!
  let debateCalls = 0;
  const qwenDebater = leaf({
    role: 'planner',
    adapter: 'qwen_omni',
    ask: async () => {
      debateCalls += 1;
      return 'Click Save Draft.\n{"do": "click", "on": "B"}';
    },
  });
  const molmoDebater = leaf({
    role: 'planner',
    adapter: 'molmoweb2',
    ask: async () => {
      debateCalls += 1;
      return 'click(<point x="50.0" y="25.0" alt="Save Draft"/>)';
    },
  });
  const debated = await iterate([qwenDebater, molmoDebater], { mode: 'debate', maxRounds: 3 })(obs, {
    budget: { calls: 0, maxCalls: 8 },
  });
  assert.equal(debated.targetId, 2);
  assert.equal(planSignature(debated, controls), 'click|2|||0');
  assert.equal(debateCalls, 2, 'cross-dialect consensus in Round 0 must exit without extra debate rounds');

  // #231 item 1 + #266: discrete falsification filter + structural grounding rank (3 > 2 > 1 > 0) + decorative-SVG isolation
  assert.equal(adapterCapabilities('molmoweb2').pixelGrounder, true);
  assert.equal(adapterCapabilities('minicpm_o').pixelGrounder, true);
  assert.equal(adapterCapabilities('qwen_omni').pixelGrounder, false);
  const nonCanvasObs = asObservation({ jobText: 'Save the draft', controls: controls.slice(0, 2), screenshotUrl: 'data:img' });
  const slowPrimary = async () => { await new Promise((r) => setTimeout(r, 20)); return asPlan({ op: 'click', targetId: 2 }); };
  const fastSecondary = async () => { await new Promise((r) => setTimeout(r, 2)); return asPlan({ op: 'click', targetId: 1 }); };
  const tieWinner = await parallel([slowPrimary, fastSecondary], votePlans, { earlyExitWhen: null })(nonCanvasObs);
  assert.equal(tieWinner.targetId, 2, 'planners[0] must break 1-1 votePlans ties on equal-rank DOM clicks regardless of latency');

  // Unstuck <canvas> point (50%, 62.5% -> 320, 300 inside Canvas Map n=3) gets Rank 3 over Rank 2 DOM click; decorative drawing at y=300 does NOT hijack DOM button tie at y=120!
  const symCanvasLeaf = leaf({ role: 'planner', adapter: 'qwen_omni', ask: async () => 'Click A.\n{"do":"click","on":"A"}' });
  const pixCanvasLeaf = leaf({ role: 'planner', adapter: 'molmoweb2', ask: async () => 'click(<point x="50.0" y="62.5" alt="Canvas Map"/>)' });
  const canvasTie = await parallel([symCanvasLeaf, pixCanvasLeaf], votePlans, { earlyExitWhen: null })(obs);
  assert.deepEqual(canvasTie.point, [320, 300], 'point inside <canvas> with pixelGrounder=true must get Rank 3 when !stuck');
  const pixDomButtonLeaf = leaf({ role: 'planner', adapter: 'molmoweb2', ask: async () => 'click(<point x="50.0" y="25.0" alt="Save Draft"/>)' });
  const decorativeSvgDomTie = await parallel([symCanvasLeaf, pixDomButtonLeaf], votePlans, { earlyExitWhen: null })(obs);
  assert.equal(decorativeSvgDomTie.targetId, 1, 'decorative SVG elsewhere on page must not override planners[0] on DOM buttons');

  // Empirical falsification + discrete rank 3 (slider value) > rank 2 (DOM tag) > rank 1 (dead whitespace / wait) > rank 0 (needsGrounding)
  assert.equal(isPlanFalsified(asPlan({ op: 'click', point: [342, 189] }), [{ said: 'click the free place at 340,187', result: 'nothing changed' }], controls), true);
  assert.equal(isPlanFalsified(asPlan({ op: 'wait' }), [{ said: 'wait', result: 'nothing changed' }], controls), true, 'wait -> NO_CHANGE must falsify repeated static wait');
  assert.equal(isPlanFalsified(asPlan({ op: 'wait' }), [{ said: 'wait', result: 'the page changed while waiting: "75°C"' }], controls), false, 'ticking liveWatch wait must stay unfalsified');
  const helpControls = [thing(1, 'button', '家庭版：和家人一起用', { x: 320, y: 240, w: 220, h: 36 })];
  const hoverLink = decodeRole('molmoweb2', 'planner', 'Open result.\n<tool_call>{"name":"computer_use","arguments":{"action":"mouse_move","coordinates":[500,500]}}</tool_call>', { controls: helpControls });
  assert.equal(hoverLink.op, 'click');
  assert.equal(hoverLink.targetId, 1, 'mouse_move + coordinates on interactive control must activate control');
  const namedClickFallback = decodeRole('molmoweb2', 'planner', 'Search returned one result: "家庭版：和家人一起用". Click it.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click"}}</tool_call>', { controls: helpControls });
  assert.equal(namedClickFallback.op, 'click');
  assert.equal(namedClickFallback.targetId, 1);
  const stuckBalloonCtx = { formattedMoment: 'The job: Recolor\n\nSteps so far:\n- Try fill. So: 2 times: click the free place at 320,300 (nothing changed)\n\nWhat can be seen now:\nA. button "Fill"' };
  assert.equal(deriveRoutingContext(obs, stuckBalloonCtx).stepState.consecutiveNoops, 2, '"2 times:" collapsed noop must count as 2 noops');
  assert.equal(deriveRoutingContext(obs, { formattedMoment: 'Steps so far:\n- click A (not clicked again: it is on already)\n\nWhat can be seen' }).stepState.consecutiveNoops, 1);
  const balloonRescue = rankCouncilPlans(
    [asPlan({ op: 'click', targetId: 2 }), asPlan({ op: 'click', point: [320, 300], pixelGrounder: true })],
    obs,
    stuckBalloonCtx,
  );
  assert.equal(balloonRescue.targetId, 2, 'falsified <canvas> click at (320,300) must yield to unfalsified toolbar button');
  const sliderValueWin = votePlans([asPlan({ op: 'click', point: [57, 248] }), asPlan({ op: 'drag', targetId: 1, value: 60 })], [], nonCanvasObs);
  assert.equal(sliderValueWin.value, 60, 'Rank 3 explicit slider value must beat Rank 1 unbound pixel click');
  const checkboxTagWin = votePlans([asPlan({ op: 'click', point: [490, 247] }), asPlan({ op: 'click', targetId: 2 })], [], nonCanvasObs);
  assert.equal(checkboxTagWin.targetId, 2, 'Rank 2 DOM-tag click must beat Rank 1 dead-whitespace pixel miss');

  // 28-step rolling-window HIST_MEM stitcher preserves Turns 1..8 across "Steps so far (the last 20):"
  const first20 = Array.from({ length: 20 }, (_, k) => `- Step ${k + 1}. So: click button "${k === 0 ? 'Add Lavender' : `Btn${k}`}" (the page changed)`).join('\n');
  const slid20 = Array.from({ length: 20 }, (_, k) => `- Step ${k + 6}. So: click button "Btn${k + 5}" (the page changed)`).join('\n');
  encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Balcony basket 25', controls, screenshotUrl: 'data:img' }), { formattedMoment: `The job: Balcony basket 25\n\nSteps so far:\n${first20}\n\nWhat can be seen now:\nA. button` });
  const stitchedReq = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Balcony basket 25', controls, screenshotUrl: 'data:img' }), { formattedMoment: `The job: Balcony basket 25\n\nSteps so far (the last 20):\n${slid20}\n\nWhat can be seen now:\nA. button` });
  assert.ok(JSON.stringify(stitchedReq.messages).includes('Add Lavender'), 'HIST_MEM must stitch early steps across 20-step sliding window');

  // #273 Speedup D: immutable TURN_MEM freezes prior turn [vx, vy] prefix for 100% vLLM KV prefix cache hit even after controls scroll away, + actionFirst JSON
  const kvPage1Controls = [thing(1, 'button', 'Desk lamps', { x: 158, y: 197, w: 120, h: 32 })];
  const kvTurn1 = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'KV cache lamp test', controls: kvPage1Controls, screenshotUrl: 'data:img1' }), {
    formattedMoment: 'The job: KV cache lamp test\n\nSteps so far:\n- Pick category. So: click button "Desk lamps" (the page changed)\n\nWhat can be seen now:\nA. button "Desk lamps"',
  });
  const kvTurn2 = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'KV cache lamp test', controls: [thing(2, 'button', 'Price: low to high', { x: 520, y: 90, w: 120, h: 32 })], screenshotUrl: 'data:img2' }), {
    formattedMoment: 'The job: KV cache lamp test\n\nSteps so far:\n- Pick category. So: click button "Desk lamps" (the page changed)\n- Sort list. So: click button "Price: low to high" (the page changed)\n\nWhat can be seen now:\nB. button "Price: low to high"',
  });
  assert.deepEqual(kvTurn2.messages.slice(0, 3), kvTurn1.messages.slice(0, 3), 'messages[0..2] must stay bit-for-bit immutable after Desk lamps scrolls away');
  assert.ok(kvTurn2.messages[3].content.includes('(158.0, 197.0)'), 'frozen turn 0 must keep (158.0, 197.0) instead of mutating to (320.0, 240.0)');

  // #298 Causal Chronology across mid-job user change: Turn 0 order stays immutable ("Martin"), and "Julia" appears at the exact chronological turn where changed!
  encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Send my reading list to Martin', controls: kvPage1Controls, screenshotUrl: 'data:t0' }), { formattedMoment: 'The job: Send my reading list to Martin\n\nSteps so far:\nnone\n\nWhat can be seen now:\nA. button' });
  const martinTurn1 = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Send my reading list to Martin', controls: kvPage1Controls, screenshotUrl: 'data:t1' }), { formattedMoment: 'The job: Send my reading list to Martin\n\nSteps so far:\n- Type recipient. So: type "Martin" into text field "To" (the page changed)\n\nWhat can be seen now:\nA. button' });
  const juliaChangeTurn = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Send my reading list to Julia', controls: kvPage1Controls, screenshotUrl: 'data:t2' }), { formattedMoment: 'The job: Send my reading list to Julia\n\nSteps so far:\n- Type recipient. So: type "Martin" into text field "To" (the page changed)\n\nWhat can be seen now:\nA. button' });
  assert.equal(juliaChangeTurn.messages[1].content, martinTurn1.messages[1].content, 'Turn 0 user order must never be retroactively rewritten on mid-job change');
  assert.ok(
    juliaChangeTurn.messages
      .at(-1)
      .content[1].text.includes('USER CORRECTION — DO NOT FOLLOW "Martin", CHANGE "Martin" -> "Julia" BEFORE FINISHING: Send my reading list to Julia'),
    'mid-job change must surface chronologically on the turn where changed',
  );
  const juliaAfterStep = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Send my reading list to Julia', controls: kvPage1Controls, screenshotUrl: 'data:t3' }), { formattedMoment: 'The job: Send my reading list to Julia\n\nSteps so far:\n- Type recipient. So: type "Martin" into text field "To" (the page changed)\n- Switch recipient. So: type "Julia" into text field "To" (the page changed)\n\nWhat can be seen now:\nA. button' });
  assert.equal(juliaAfterStep.messages[1].content, 'Send my reading list to Martin');
  assert.ok(
    juliaAfterStep.messages[3].content.includes(
      'USER CORRECTION — DO NOT FOLLOW "Martin", CHANGE "Martin" -> "Julia" BEFORE FINISHING: Send my reading list to Julia',
    ),
    'USER CORRECTION stays frozen at its exact historical turn',
  );

  assert.equal(adapterCapabilities('molmoweb2').actionFirst, false);
  assert.equal(adapterCapabilities('openai_json').actionFirst, true);
  assert.equal(adapterCapabilities('minicpm_o').actionFirst, true);
  assert.equal(Object.keys(JSON.parse(planToWireText(asPlan({ op: 'click', targetId: 1, rationale: 'open' }), kvPage1Controls, { actionFirst: true })))[0], 'do');

  const prematureDoneWinner = votePlans([asPlan({ op: 'done' }), asPlan({ op: 'click', targetId: 2 })], [], nonCanvasObs);
  assert.equal(prematureDoneWinner.op, 'click', 'non-consensus op=done must not beat an actionable proposal');
  const consensusDoneWinner = votePlans([asPlan({ op: 'done' }), asPlan({ op: 'done' })], [], nonCanvasObs);
  assert.equal(consensusDoneWinner.op, 'done');
  assert.equal(consensusDoneWinner.consensus, true);

  // #324 Seam 2 (cafe_hours): held tell ("not told yet") preserves consecutiveNoops, falsifies repeated tell,
  // demotes ungrounded tell below grounded DOM exploration (Zoom in), and goto records no_goto + needsGrounding:true
  const cafeMapControls = [
    thing(4, 'button', 'Zoom in', { x: 600, y: 400, w: 32, h: 32 }),
    thing(5, 'button', 'Zoom out', { x: 600, y: 440, w: 32, h: 32 }),
  ];
  const heldTellMoment =
    "The job: I'd like to know how late the Heron Cafe stays open on Fridays.\n\nSteps so far:\n" +
    '- wait (nothing changed)\n' +
    '- tell the person "Open until 6 PM" (not told yet, these words do not stand on the page like this)\n\n' +
    'What can be seen now:\nD. button "Zoom in"';
  const heldTellObs = asObservation({ jobText: "I'd like to know how late the Heron Cafe stays open on Fridays.", controls: cafeMapControls });
  assert.equal(deriveRoutingContext(heldTellObs, { formattedMoment: heldTellMoment }).stepState.consecutiveNoops, 2, 'held tell must increment consecutiveNoops');
  const ungroundedVsZoom = rankCouncilPlans([asPlan({ op: 'tell', text: 'Open until 6 PM' }), asPlan({ op: 'click', targetId: 4 })], heldTellObs, { formattedMoment: heldTellMoment });
  assert.equal(ungroundedVsZoom.op, 'click', 'grounded DOM click (Zoom in) must outrank ungrounded unilateral tell');
  const ungroundedFreshVsZoom = rankCouncilPlans([asPlan({ op: 'tell', text: 'Closed on Fridays' }), asPlan({ op: 'click', targetId: 4 })], heldTellObs, {});
  assert.equal(ungroundedFreshVsZoom.op, 'click', 'ungrounded fresh tell (Rank 1) must lose to grounded DOM click (Rank 2)');
  const zoomedCafeObs = asObservation({
    jobText: "I'd like to know how late the Heron Cafe stays open on Fridays.",
    controls: [...cafeMapControls, thing(6, 'text', 'Heron Café — Friday | 8:00 AM - 11:30 PM', { x: 300, y: 200 })],
  });
  const groundedTellVsWait = rankCouncilPlans([asPlan({ op: 'wait' }), asPlan({ op: 'tell', text: 'Heron Café stays open until 11:30 PM on Fridays' })], zoomedCafeObs, {});
  assert.equal(groundedTellVsWait.op, 'tell', 'page-grounded tell (Rank 2) must beat wait (Rank 1)');
  const gotoPlan = decodeRole(
    'molmoweb2',
    'planner',
    'Navigate to search.\n<tool_call>{"name":"goto","arguments":{"url":"https://google.com"}}</tool_call>',
    asObservation({ jobText: 'Cafe goto test', controls: cafeMapControls }),
    {},
  );
  assert.equal(gotoPlan.needsGrounding, true, 'top-level tool name="goto" must flag needsGrounding:true (Rank 0)');
  const afterGotoReq = encodeRole(
    'molmoweb2',
    'planner',
    asObservation({ jobText: 'Cafe goto test', controls: cafeMapControls, screenshotUrl: 'data:img', past: [{ said: 'wait', result: 'nothing changed', held: false }] }),
    {},
  );
  assert.ok(JSON.stringify(afterGotoReq.messages).includes('URL navigation (goto) is unavailable here'), 'next turn must inform molmoweb2 that top-level name="goto" is unavailable');
  assert.ok(afterGotoReq.messages.at(-1).content.at(-1).text.includes('"Zoom in"'), 'no_goto turn must surface visible page controls');
  assert.ok(!afterGotoReq.messages[2].content.includes('"goto"'), 'assistant history must replay wait instead of self-priming goto');
  const heldVerbatimReq = encodeRole('molmoweb2', 'planner', heldTellObs, { formattedMoment: heldTellMoment });
  assert.ok(
    heldVerbatimReq.messages.at(-1).content.at(-1).text.includes('Reply with ONLY the exact requested words from the page'),
    'held tell must prompt exact page words without intro/summary',
  );
  const conciseTellReq = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Check item total', controls: cafeMapControls, screenshotUrl: 'data:img' }), { instructions: 'Use "tell" to answer.' });
  assert.ok(
    conciseTellReq.messages.at(-1).content.at(-1).text.includes('do not append unrequested totals or side metrics'),
    'tell-enabled planner turn must forbid unrequested side totals',
  );
  const plainActReq = encodeRole('molmoweb2', 'planner', asObservation({ jobText: 'Apply filter', controls: cafeMapControls, screenshotUrl: 'data:img' }), { instructions: 'Use click, type, or done.' });
  assert.ok(
    !plainActReq.messages.at(-1).content.at(-1).text.includes('do not append unrequested totals'),
    'non-tell planner turn must omit tell brevity hint',
  );
  const nonTextToggle = thing(9, 'checkbox', 'Pin entry', { id: 'pin-entry', type: 'checkbox', isPersonal: true, x: 60, y: 300, w: 18, h: 18 });
  assert.equal(isSensitiveControl(nonTextToggle), false, 'checkbox control must never trigger PERSONAL_REFUSAL');
  assert.equal(isSensitiveControl(thing(10, 'button', 'Reset password', { x: 80, y: 80, w: 90, h: 24 })), false, 'non-text button mentioning password must not be blocked');
  assert.equal(isSensitiveControl(thing(11, 'text field', 'Card number', { autocomplete: 'cc-number', x: 80, y: 120, w: 140, h: 24 })), true, 'text field for card number stays sensitive');
  assert.equal(canonicalizePointStep({ do: 'click', x: 60, y: 300 }, [nonTextToggle]).blockedReason, undefined, 'point click on checkbox must not set blockedReason');
  // #384/#386 (clinic.switch_doctor): model-agnostic dropdown option snapping in canonicalizePointStep/planToWireText + same-text type falsification
  const docControls = [
    thing(7, 'dropdown', 'Doctor', {
      x: 320, y: 220, w: 200, h: 28,
      options: ['Please choose', 'Dr. Martin Brooks, General medicine', 'Dr. Helen Carter, General medicine'],
      now: 'chosen: Please choose; options: Please choose, Dr. Martin Brooks, General medicine, Dr. Helen Carter, General medicine',
    }),
  ];
  const qwenDocPlan = decodeRole('qwen_omni', 'planner', 'Select Dr. Brooks.\n{"do":"type","on":"G","text":"Dr. Martin Brooks"}', { controls: [...cafeMapControls, ...docControls] });
  docControls[0].tag = 'G';
  assert.equal(planToJobStep({ ...qwenDocPlan, targetId: 7 }, docControls).text, 'Dr. Martin Brooks, General medicine', 'qwen_omni dropdown prefix must snap to unique full option');
  assert.equal(planToJobStep(asPlan({ op: 'type', targetId: 7, text: 'Dr. Brooks' }), docControls).text, 'Dr. Martin Brooks, General medicine', 'Dr. Brooks non-prefix surface-token subset must snap uniquely');
  assert.equal(
    isPlanFalsified(asPlan({ op: 'type', targetId: 7, text: 'Dr. Martin Brooks' }), [{ said: 'type "Dr. Martin Brooks" into dropdown "Doctor"', result: 'nothing was done: there is no option "Dr. Martin Brooks"' }], docControls),
    true,
    'repeated failing same-text type on same dropdown must be falsified',
  );
  assert.equal(
    isPlanFalsified(asPlan({ op: 'type', targetId: 7, text: 'Dr. Martin Brooks, General medicine' }), [{ said: 'type "Dr. Martin Brooks" into dropdown "Doctor"', result: 'nothing was done' }], docControls),
    false,
    'different option text on same dropdown must NOT be falsified',
  );

  let audioListenerCompleted = false;
  const deferredRoomStop = async () => ({ irKind: 'intent', action: 'stop', urgent: false, confidence: 0.65, transcript: 'Honey, wait!' });
  const audioRoomAside = async () => { await new Promise((r) => setTimeout(r, 15)); audioListenerCompleted = true; return createIntentIR({ action: 'aside', urgent: false, confidence: 1, transcript: 'aside' }); };
  const roomHeard = await parallel([deferredRoomStop, audioRoomAside])(nonCanvasObs, { role: 'listener' });
  // parallel without reducer returns vals()[0], while parallel with reduceListeners picks higher-confidence audio aside without aborting early:
  assert.equal(audioListenerCompleted, true, 'urgent:false must NOT preempt audio-capable listener early');
  assert.ok(roomHeard);

  // 3. Conditional pipe escalation: symbolic hit skips grounder (0 grounder calls); canvas target escalates to MolmoWeb2 grounder!
  let grounderCalls = 0;
  const symbolicOrCanvasPlanner = leaf({
    role: 'planner',
    adapter: 'openai_json',
    ask: async (body) => {
      const { goal } = JSON.parse(body.messages[1].content[1].text);
      return goal.includes('star')
        ? JSON.stringify({ op: 'click', targetLabel: 'red star on canvas', needsGrounding: true })
        : JSON.stringify({ op: 'click', targetId: 2, needsGrounding: false });
    },
  });
  const molmoGrounder = leaf({
    role: 'grounder',
    adapter: 'molmoweb2',
    ask: async () => {
      grounderCalls += 1;
      return '<point x="62.5" y="62.5" alt="red star"/>';
    },
  });
  const pipeline = pipe(symbolicOrCanvasPlanner, {
    role: 'grounder',
    when: { needsGrounding: true },
    node: molmoGrounder,
    merge: (plan, g) => mergeGroundingIntoPlan(plan, g, controls),
  });

  const fastPlan = await pipeline(obs, { observation: obs });
  assert.equal(fastPlan.targetId, 2);
  assert.equal(grounderCalls, 0, 'grounder must not run when symbolic planner already grounded targetId');

  const canvasObs = asObservation({ ...obs, jobText: 'Click the red star on the canvas' });
  const groundedPlan = await pipeline(canvasObs, { observation: canvasObs });
  assert.equal(grounderCalls, 1, 'grounder must run once when needsGrounding is true');
  assert.deepEqual(groundedPlan.point, [400, 300]);
  assert.deepEqual(refinePlanWithPoint(fastPlan, null, controls).targetId, 2);
});

test('Gmail-style hierarchical custom roles compile into O(1) route closures, toggle dynamically, and reject cycles', async () => {
  assert.throws(
    () => defineRole('bad_cycle', { parent: 'bad_cycle', node: async (x) => x }),
    (err) => err instanceof Error && (err.message.toLowerCase().includes('invalid role') || err.message.toLowerCase().includes('cycle')),
  );
  assert.deepEqual(parseEndpointSpec('http://127.0.0.1:8092/allenai/MolmoWeb2-9B@molmoweb2'), {
    server: 'http://127.0.0.1:8092',
    model: 'allenai/MolmoWeb2-9B',
    adapter: 'molmoweb2',
  });
  assert.equal(compilePred({ all: [{ hasDrawing: true }, { not: { languageIn: ['zh'] } }] })({ controls: [thing(1, 'drawing', 'Map')], jobText: 'Click pin' }), true);
  assert.equal(matchFilter({ any: [{ opIn: ['done'] }, { minControls: 2 }] }, { op: 'wait', controls: [1, 2] }), true);
  const rcCheck = deriveRoutingContext({ controls: [thing(1, 'slider', 'Vol'), thing(2, 'dropdown', 'Mode')], past: [{ said: 'click B', result: 'nothing changed', held: false }] });
  assert.equal(rcCheck.turnPhase, 'initial');
  assert.equal(rcCheck.pageCaps.hasSlider, true);
  assert.equal(rcCheck.pageCaps.hasSelect, true);
  assert.equal(rcCheck.stepState.consecutiveNoops, 1);
  // #227: initial dictating() (instructions + begins:'"', no before) stays turnPhase:'initial' and skips mid-job listener customRole
  assert.equal(deriveRoutingContext({}, { parts: { instructions: 'Transcribe the audio into text.', begins: '"' } }).turnPhase, 'initial');
  assert.equal(deriveRoutingContext({}, { parts: { before: [{ type: 'text', text: 'The job was "Open"' }], begins: 'The speaker is talking to' } }).turnPhase, 'mid_job');
  const confirmReq = encodeRole('qwen_omni', 'listener', { sound: [new ArrayBuffer(16)] }, { parts: { instructions: 'Agree?', form: '(yes|not_yes)' } });
  assert.ok(JSON.stringify(confirmReq.messages).includes('input_audio') && String(confirmReq.messages[0]?.content ?? '').includes('{"answer":"yes"}'));
  assert.equal(decodeRole('qwen_omni', 'listener', '{"answer":"not_yes"}', {}).urgent, false);

  const hits = [];
  const graph = createModelGraph({
    maxCalls: 4,
    roles: {
      default: leaf({ ask: async () => { hits.push('default'); return '{"do":"done"}'; } }),
      grounder: leaf({ adapter: 'molmoweb2', ask: async () => { hits.push('grounder'); return '<point x="25" y="25"/>'; } }),
    },
  });

  // Cycle A -> B -> A check on live registry
  graph.defineRole('role_a', { parent: 'planner', when: false, node: leaf({ ask: async () => '{"do":"done"}' }) });
  assert.throws(() => {
    graph.defineRole('role_b', { parent: 'role_a', node: leaf({}) });
    graph.defineRole('role_a', { parent: 'role_b', node: leaf({}) });
  }, (err) => err instanceof Error && err.message.toLowerCase().includes('cycle'));

  graph.defineRole('map_grounder', {
    parent: 'grounder',
    priority: 10,
    when: { hasDrawing: true },
    node: leaf({ adapter: 'molmoweb2', ask: async () => { hits.push('map_grounder'); return '<point x="75" y="50"/>'; } }),
  });
  graph.defineRole('council_planner', {
    parent: 'planner',
    priority: 5,
    when: { any: [{ pageCaps: { hasSlider: true } }, { stepState: { consecutiveNoopsMin: 1 } }, { stepState: { lastOutcomeCode: 'SELECT_NEEDS_VALUE' } }] },
    node: leaf({ adapter: 'openai_json', ask: async () => { hits.push('council_planner'); return '{"op":"done"}'; } }),
  });
  graph.defineRole('cjk_listener', {
    parent: 'listener',
    priority: 5,
    when: { turnPhase: ['initial', 'mid_job'], languageIn: ['zh'] },
    node: leaf({ adapter: 'openai_json', ask: async () => { hits.push('cjk_listener'); return '{"action":"new","transcript":"打开菜单","language":"zh"}'; } }),
  });

  await graph.run('grounder', asObservation({ jobText: 'Pin', controls: [thing(1, 'drawing', 'Map')] }));
  assert.equal(hits.at(-1), 'map_grounder');

  // Toggle map_grounder OFF -> falls back cleanly to parent `grounder`!
  graph.setRoleEnabled('map_grounder', false);
  await graph.run('grounder', asObservation({ jobText: 'Pin', controls: [thing(1, 'drawing', 'Map')] }));
  assert.equal(hits.at(-1), 'grounder');

  await graph.run('planner', asObservation({ jobText: 'Review order items', controls: [thing(1, 'slider', 'Price')] }));
  assert.equal(hits.at(-1), 'council_planner');
  await graph.run('planner', asObservation({ jobText: 'Retry click', controls: [], past: [{ said: 'click A', result: 'nothing changed', held: false }] }));
  assert.equal(hits.at(-1), 'council_planner');

  const zhIntent = await graph.run('listener', asObservation({ transcript: '打开设置页面' }));
  assert.equal(hits.at(-1), 'cjk_listener');
  assert.equal(zhIntent.language, 'zh');
});

test('Coordinate-to-DOM safety grounding blocks raw [x, y] and MolmoWeb2 <point> bypasses on Place Order and password fields, and multi-server HTTP Session works end-to-end', async () => {
  const controls = [
    thing(1, 'item', 'Order Summary Card', { x: 160, y: 120, w: 260, h: 120 }),
    thing(2, 'button', 'Place Order', { asks: true, x: 160, y: 120, w: 90, h: 26 }),
    thing(3, 'password field', 'Account Password', { x: 160, y: 240, w: 140, h: 28 }),
    thing(4, 'button', 'Open Details', { x: 400, y: 120, w: 90, h: 26 }),
  ];

  assert.equal(isSensitiveControl(controls[2]), true);
  // Smallest-area hit box resolves (160, 120) to inner "Place Order" (n=2), NOT outer card (n=1)
  assert.equal(resolvePointToControl([160, 120], controls).control?.n, 2);
  assert.ok(told({ do: 'click', x: 160, y: 120 }, controls, job.fixes).includes('button "Place Order"'));
  assert.equal(talk.read(intentToWireText(createIntentIR({ action: 'stop' }), { begins: 'The speaker is talking to' })), 'stop');
  assert.equal(intentToWireText(createIntentIR({ action: 'agree_yes' }), { form: '(yes|not_yes)' }), 'yes');

  // MolmoWeb2 <point x="25.0" y="25.0"/> -> (160, 120) -> canonicalized to on=2 -> heldStep requires user confirmation!
  const molmoPlan = decodeRole('molmoweb2', 'planner', 'click(<point x="25.0" y="25.0" alt="Place Order"/>)', { controls });
  const step = planToJobStep(molmoPlan, controls);
  assert.equal(step.on, 2);
  assert.equal(step.x, undefined);
  assert.ok(planToWireText(molmoPlan, controls).includes('"on":"B"'));

  const ctx = {
    screen: { controls, cutOut: () => 'data:c', wholePage: () => 'data:w' },
    fixes: { ...job.fixes },
    note() {},
    put: async () => '',
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const jobState = {
    typed: 'Buy the headphones now',
    written: 'Buy the headphones now',
    inEnglish: 'Buy the headphones now',
    past: [{ said: 'click D', result: 'the page changed', held: false }],
    since: 0,
    seen: {},
    met: new Set(),
    entries: new Set(),
    pressed: [],
    acted: true,
    told: [],
  };
  const heldOrder = await heldStep(ctx, jobState, { do: 'click', x: 160, y: 120 }, 'click at 160,120', new AbortController().signal);
  assert.ok(heldOrder?.asks?.words?.includes('Place Order'), 'raw pixel click on Place Order must trigger asks confirmation');

  // Password field hit at (160, 240) is blocked immediately with PERSONAL_REFUSAL
  const pwdStep = canonicalizePointStep({ do: 'click', x: 160, y: 240 }, controls);
  assert.equal(pwdStep.blockedReason, PERSONAL_REFUSAL);
  const heldPwd = await heldStep(ctx, jobState, { do: 'click', x: 160, y: 240 }, 'click at 160,240', new AbortController().signal);
  assert.equal(heldPwd.result, PERSONAL_REFUSAL);

  // Multi-endpoint HTTP routing test via Session + cached Questions transport (0 raw fetch in model_graph)
  const serverHits = [];
  const originalFetch = globalThis.fetch;
  globalThis.fetch = async (url, init) => {
    const parsed = JSON.parse(init.body);
    serverHits.push({ url: String(url), model: parsed.model, schema: parsed.response_format?.json_schema?.name ?? '' });
    if (parsed.response_format?.json_schema?.name === 'control_risk') {
      return { ok: true, async json() { return { choices: [{ message: { role: 'assistant', content: '{"risk":"safe_ui"}' } }] }; } };
    }
    const reply =
      parsed.model === 'molmo-grounder'
        ? '<point x="62.5" y="25.0" alt="Open Details"/>'
        : serverHits.length === 1
          ? JSON.stringify({ op: 'click', targetLabel: 'Open Details', needsGrounding: true, rationale: 'Find Open Details visually' })
          : JSON.stringify({ op: 'done', rationale: 'Finished' });
    return {
      ok: true,
      async json() {
        return { choices: [{ message: { role: 'assistant', content: reply } }] };
      },
    };
  };
  try {
    const topoJson = JSON.stringify({
      roles: {
        planner: { kind: 'leaf', server: 'http://127.0.0.1:8092', model: 'json-planner', adapter: 'openai_json' },
        grounder: { kind: 'leaf', server: 'http://127.0.0.1:8093', model: 'molmo-grounder', adapter: 'molmoweb2' },
      },
      escalateGrounder: true,
    });
    assert.ok(parseTopologySpec(topoJson));
    assert.equal(resolveTopology(null), null);
    assert.ok(route([{ when: false, node: leaf({}) }], leaf({ ask: async () => '{"do":"done"}' })));
    assert.ok(votePlans([asPlan({ op: 'done' })], [], { controls }));

    const took = [];
    const screen = {
      controls,
      cells: [],
      heard() {},
      async look() {},
      async take(s) {
        took.push(s);
        return { over: false, result: 'the page changed: opened details' };
      },
      shown: () => 'data:image/png;base64,AAAA',
      cutOut: () => 'data:image/png;base64,AAAA',
      wholePage: () => 'data:image/png;base64,AAAA',
    };
    const sess = new Session({
      run: { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', task: 'job' },
      topology: topoJson,
      task: { ...job, fixes: { ...job.fixes, check: false, finds: false, more: false, pairs: false, sure: false } },
      screen,
      inSidePanel: false,
      screenshot: () => '',
      note() {},
      status() {},
      idle() {},
      isReplaced: () => false,
      onEnd() {},
    });
    assert.ok(createSessionGraph(null));
    const schemaGraph = createSessionGraph(topoJson, { defaultServer: 'http://127.0.0.1:8092', defaultModel: 'json-planner' });
    const riskRaw = await schemaGraph.askParts(
      {
        silent: true,
        instructions: 'Return JSON.',
        after: [{ type: 'text', text: 'Control: button' }],
        max_tokens: 48,
        response_format: { type: 'json_schema', json_schema: { name: 'control_risk', strict: true, schema: { type: 'object' } } },
      },
      new AbortController().signal,
      screen,
      async () => '{}',
    );
    assert.equal(riskRaw, '{"risk":"safe_ui"}');
    assert.equal(serverHits.pop().schema, 'control_risk', 'askParts must preserve response_format.json_schema on wire');
    await sess.agent.typed('Open Details');
    assert.deepEqual(
      serverHits.map((h) => `${h.url}:${h.model}`),
      [
        'http://127.0.0.1:8092/v1/chat/completions:json-planner',
        'http://127.0.0.1:8093/v1/chat/completions:molmo-grounder',
        'http://127.0.0.1:8092/v1/chat/completions:json-planner',
      ],
    );
    assert.equal(took.length, 1);
    assert.equal(took[0].on, 4, 'MolmoWeb2 point (62.5%, 25% = 400, 120) must click Open Details (n=4)');

    // Surface ops preserve url, surfaceId, and to across qwen_omni and openai_json without hijacking "Next" buttons
    assert.equal(typeof getRoleAdapter('qwen_omni')?.decode, 'function');
    const nextControls = [{ n: 5, tag: 'E', kind: 'button', name: 'Next', x: 200, y: 80, w: 60, h: 24 }];
    for (const id of ['qwen_omni', 'openai_json', 'minicpm_o']) {
      const openPlan = decodeRole(id, 'planner', 'Open flights.\n{"do":"open_tab","url":"https://flights.example.com/lax"}', { controls: nextControls });
      assert.equal(openPlan.op, 'open_tab');
      assert.equal(openPlan.url, 'https://flights.example.com/lax');
      assert.equal(openPlan.needsGrounding, false);
      const swPlan = decodeRole(id, 'planner', 'Switch tab.\n{"do":"switch_tab","to":"next","surfaceId":"tab:2"}', { controls: nextControls });
      assert.equal(swPlan.op, 'switch_tab');
      assert.equal(swPlan.to, 'next', `${id} must not hijack switch_tab to:"next" onto a page button named Next`);
      assert.equal(swPlan.surfaceId, 'tab:2');
    }
  } finally {
    globalThis.fetch = originalFetch;
  }
});
