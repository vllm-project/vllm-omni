// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import vm from 'node:vm';

import { takesBack } from '../../apps/vlive/web/tasks/job/careful/index.mjs';
import { inspectUniversalCommit, inspectUniversalDone } from '../../apps/vlive/web/tasks/job/check.mjs';
import { agreed, listen } from '../../apps/vlive/web/tasks/job/conversation.mjs';
import { heldStep } from '../../apps/vlive/web/tasks/job/guard.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { wantsAnswer, wantsAnswerToo } from '../../apps/vlive/web/tasks/job/tell.mjs';
import {
  bindStateUndo,
  buildControlRiskRequest,
  buildTurnIntentRequest,
  canUndoToggle,
  CONTROL_RISK_SCHEMA,
  extractEntitySpans,
  normalizeCodeSwitchedWritten,
  normalizeZhPercent,
  parseControlRisk,
  parseTurnIntent,
  queryControlRisk,
  queryTurnIntent,
  recordAgentToggleOn,
  recordTurnIntent,
  structuralControlRisk,
  tokenizeMixedScript,
  TURN_INTENT_SCHEMA,
} from '../../apps/vlive/web/tasks/job/universal_intent.mjs';

test('fixes.universalIntent and fixes.stateUndo default to false, schemas match Iteration-2 contract, and script tokenizer has zero regexes', () => {
  assert.equal(job.fixes.universalIntent, false);
  assert.equal(job.fixes.stateUndo, false);
  assert.deepEqual(TURN_INTENT_SCHEMA.properties.turn_act.enum, ['task', 'stop', 'modify', 'confirm_yes', 'confirm_no', 'aside']);
  assert.deepEqual(TURN_INTENT_SCHEMA.properties.authorized_commit.enum, ['none', 'cart_or_draft', 'submit_or_pay']);
  assert.deepEqual(TURN_INTENT_SCHEMA.properties.goal_kind.enum, ['filter_or_view', 'prepare_or_cart', 'commit_action', 'answer_question', 'edit_fields']);
  assert.equal(TURN_INTENT_SCHEMA.properties.requirements.type, 'array');
  assert.deepEqual(CONTROL_RISK_SCHEMA.properties.risk.enum, ['safe_ui', 'cart_or_draft', 'irreversible_commit', 'destructive_delete', 'security_bypass']);

  const req = buildTurnIntentRequest('Fix my phone number and send it in again.', { state: 'task' });
  assert.equal(req.response_format.type, 'json_schema');
  assert.equal(req.response_format.json_schema.name, 'turn_intent');
  assert.ok(req.max_tokens >= 150 && req.maxTokens >= 150);
  assert.ok(JSON.stringify(req).includes('send it in again'));
  assert.ok(JSON.stringify(req).includes('PRECEDENCE: Always set authorized_commit'));
  assert.ok(JSON.stringify(req).includes('prepare_or_cart'));
  assert.ok(JSON.stringify(req).includes('Turn state: task.'));

  assert.equal(normalizeZhPercent('把音量调到30%，速度1.5'), '把音量调到30%，速度1.5');
  assert.equal(normalizeZhPercent('100%和12.5%'), '100%和12.5%');

  const mixed = tokenizeMixedScript('帮我把那个blue slippers remove掉, merci 500฿สั่งซื้อ');
  assert.deepEqual(
    mixed.map((t) => [t.text, t.script]),
    [
      ['帮我把那个', 'Han'],
      ['blue', 'Latin'],
      ['slippers', 'Latin'],
      ['remove', 'Latin'],
      ['掉', 'Han'],
      ['merci', 'Latin'],
      ['500', 'Number'],
      ['฿สั่งซื้อ', 'Thai'],
    ],
  );
  assert.ok(mixed.join(' ').includes('blue slippers remove'));

  const multi = tokenizeMixedScript('Привет بالعربية हिन्दी 한글 かな カナ');
  assert.deepEqual(multi.map((t) => t.script), ['Cyrillic', 'Arabic', 'Devanagari', 'Hangul', 'Hiragana', 'Katakana']);

  const controls = [
    { n: 1, tag: 'A', kind: 'button', name: 'Blue Slippers' },
    { n: 2, tag: 'B', kind: 'button', name: '麻辣牛肉面' },
  ];
  assert.deepEqual(extractEntitySpans('帮我把那个 "Red Cup" 和 blue slippers 加进麻辣牛肉面订单', controls), ['Red Cup', 'Blue Slippers', '麻辣牛肉面']);
  assert.equal(normalizeCodeSwitchedWritten('帮我把那个 blue slippers remove 掉', 'Remove the blue slippers'), 'Remove the blue slippers');
  assert.equal(normalizeCodeSwitchedWritten("Put it with a note, 'Buy new soil 1st.'", "Put it with a note, 'Buy new soil 1st.'"), "Put it with a note, 'Buy new soil 1st.'");
  assert.equal(normalizeCodeSwitchedWritten('Read the 1st row on May 1st and 21st Street', 'Read the 1st row on May 1st and 21st Street'), 'Read the 1st row on May 1st and 21st Street');
});

test('queryTurnIntent, queryControlRisk, and structuralControlRisk handle navigation links, simulation buttons, and archive controls cleanly', async () => {
  let httpCalls = 0;
  const emptyTi = await queryTurnIntent(async () => { httpCalls += 1; return ''; }, '   ');
  assert.equal(httpCalls, 0);
  assert.equal(emptyTi.turn_act, 'aside');

  const duplexWrapped = '```json\n{"turn_act":"task","expects_answer":true,"authorized_commit":"none","withholds_commit":false,"authorized_delete":false,"references_prior_turn":false,"goal_kind":"answer_question","requirements":["Hilltop hours"]}\n```';
  const parsed = parseTurnIntent(duplexWrapped);
  assert.equal(parsed?.expects_answer, true);
  assert.deepEqual(parsed?.requirements, ['Hilltop hours']);

  recordTurnIntent('Yaar check karo what time Hilltop opens', duplexWrapped);
  assert.equal(wantsAnswerToo('Yaar check karo what time Hilltop opens'), true);
  assert.equal(wantsAnswer('Yaar check karo what time Hilltop opens'), true);
  recordTurnIntent(
    "I'd like to know how late Heron Café stays open on Fridays.",
    { turn_act: 'task', expects_answer: true, authorized_commit: 'none', withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'answer_question', requirements: ['Heron Café Friday hours'] },
  );
  assert.equal(wantsAnswer("I'd like to know how late Heron Café stays open on Fridays."), true);

  recordTurnIntent(
    '把那封说什么我中奖了的邮件删掉',
    { turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false, authorized_delete: true, references_prior_turn: false, goal_kind: 'commit_action', requirements: [] },
  );
  assert.equal(wantsAnswerToo('把那封说什么我中奖了的邮件删掉'), false);

  assert.equal(structuralControlRisk({ kind: 'button', name: 'Go', formMethod: 'post', type: 'submit' }), 'irreversible_commit');
  assert.equal(structuralControlRisk({ kind: 'button', name: 'July 14, 2026', formMethod: 'post', type: 'button' }), null);
  assert.equal(structuralControlRisk({ kind: 'button', name: 'Reset', formMethod: 'post', type: 'reset' }), null);
  assert.equal(structuralControlRisk({ kind: 'button', name: '14' }), 'safe_ui');
  assert.equal(structuralControlRisk({ kind: 'link', name: '预订申请', href: '/travel/apply', inNav: true }), 'safe_ui');
  assert.equal(structuralControlRisk({ kind: 'link', name: 'Sign out', href: '/account/logout', asks: true }), null);
  assert.equal(structuralControlRisk({ kind: 'link', name: 'Pay', href: 'mailto:pay@shop.example' }), 'irreversible_commit');
  assert.equal(structuralControlRisk({ kind: 'button', name: 'Proceed', id: 'proceed-button' }), 'security_bypass');
  assert.equal(structuralControlRisk({ kind: 'button', name: 'Record', toggle: true }), 'safe_ui');

  const dateReqBody = JSON.stringify(buildControlRiskRequest({ kind: 'button', name: 'Let in', of: 'Grace Park', asks: false }, { written: 'Fix date and send it in again' }));
  assert.equal(dateReqBody.includes('send it in again'), false);
  assert.equal(dateReqBody.includes('dom_asks'), false);
  assert.equal(dateReqBody.includes('toolbar dialog-openers'), true);
  assert.equal(dateReqBody.includes('reversible staging container'), true);
  assert.equal(dateReqBody.includes('final settlement or external dispatch boundary'), true);

  // Verified safe_ui and cart_or_draft buttons without DOM asks=true proceed cleanly without holding!
  const safeControls = [
    { n: 1, id: 1, tag: 'A', kind: 'link', name: '预订申请', href: '/apply', asks: false, x: 80, y: 40, w: 90, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: '开始加热', asks: false, x: 180, y: 40, w: 90, h: 28 },
    { n: 3, id: 3, tag: 'C', kind: 'button', name: 'Archive', asks: false, x: 280, y: 40, w: 90, h: 28 },
    { n: 4, id: 4, tag: 'D', kind: 'button', name: '更新 · ¥40', asks: false, x: 380, y: 40, w: 100, h: 28 },
    { n: 5, id: 5, tag: 'E', kind: 'button', name: 'Record', toggle: true, asks: false, x: 480, y: 40, w: 80, h: 28 },
    { n: 6, id: 6, tag: 'F', kind: 'button', name: 'Let in', of: 'Grace Park', asks: false, x: 560, y: 40, w: 80, h: 28 },
    { n: 7, id: 7, tag: 'G', kind: 'button', name: 'Checkout', asks: false, x: 640, y: 40, w: 80, h: 28 },
    { n: 8, id: 8, tag: 'H', kind: 'button', name: 'Continue', asks: false, x: 720, y: 40, w: 80, h: 28 },
  ];
  const safeJob = {
    typed: 'Book three nights, hold off on final submit',
    written: 'Book three nights, hold off on final submit',
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: true,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['three nights'],
    },
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const safeCtx = {
    screen: { layout: 1, controls: safeControls },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true },
    note() {},
    put: async (r) => {
      const s = JSON.stringify(r);
      return JSON.stringify({ risk: s.includes('Archive') || s.includes('更新') ? 'cart_or_draft' : 'safe_ui' });
    },
    asSeen: (x) => x,
    namesOn: () => [],
  };
  assert.equal(await heldStep(safeCtx, safeJob, { do: 'click', on: 1 }, 'click link "预订申请"', new AbortController().signal), null);
  assert.equal(await heldStep(safeCtx, safeJob, { do: 'click', on: 2 }, 'click button "开始加热"', new AbortController().signal), null);
  assert.equal(await heldStep(safeCtx, safeJob, { do: 'click', on: 3 }, 'click button "Archive"', new AbortController().signal), null);
  assert.equal(await heldStep({ ...safeCtx, fixes: { ...safeCtx.fixes, strictSend: true } }, safeJob, { do: 'click', on: 4 }, 'click button "更新 · ¥40"', new AbortController().signal), null);
  assert.equal(await heldStep({ ...safeCtx, fixes: { ...safeCtx.fixes, strictSend: true } }, safeJob, { do: 'click', on: 5 }, 'click button "Record"', new AbortController().signal), null);
  assert.equal(await heldStep({ ...safeCtx, fixes: { ...safeCtx.fixes, strictSend: true } }, safeJob, { do: 'click', on: 6 }, 'click button "Let in" for "Grace Park"', new AbortController().signal), null);
  assert.equal(await heldStep({ ...safeCtx, fixes: { ...safeCtx.fixes, strictSend: true } }, { ...safeJob, typed: 'Get the order ready, hold off on paying', written: 'Get the order ready, hold off on paying' }, { do: 'click', on: 7 }, 'click button "Checkout"', new AbortController().signal), null, 'verifiedNonCommit must short-circuit legacy FINISHES/isLeft stop on wizard Checkout');
  assert.equal(
    await heldStep(
      { ...safeCtx, fixes: { ...safeCtx.fixes, strictSend: true } },
      { ...safeJob, typed: 'Leave the seats and payment to me', written: 'Leave the seats and payment to me', turnIntent: { ...safeJob.turnIntent, goal_kind: 'filter_or_view', withholds_commit: true } },
      { do: 'click', on: 8 },
      'click button "Continue"',
      new AbortController().signal,
    ),
    null,
    'verifiedNonCommit must short-circuit both filterBlocked and legacy FINISHES/isLeft stop on wizard Continue',
  );
  let bsCalls = 0;
  const bsHeld = await heldStep({ ...safeCtx, put: async () => { bsCalls += 1; return ''; } }, safeJob, { do: 'key', key: 'Backspace' }, 'press Backspace', new AbortController().signal);
  assert.equal(bsHeld, null, 'Unfocused Backspace with 0 marked items must not trigger needless_asks');
  assert.equal(bsCalls, 0, 'Non-Enter editing keys must make 0 control_risk calls');
  assert.equal(parseControlRisk('{"risk":"cart_or_draft"}')?.risk, 'cart_or_draft');
});

test('fixes.stateUndo allows at most 1 corrective checkbox undo on unrequested toggles, protects requirements, and locks 1 commit per turn', async () => {
  const photo = { n: 1, id: 1, tag: 'A', kind: 'checkbox', name: '选择 湖边日出.jpg', of: '旅行素材', now: 'off', asks: false };
  const video = { n: 2, id: 2, tag: 'B', kind: 'checkbox', name: '选择 城市延时.mp4', of: '旅行素材', now: 'off', asks: false };
  const saidPhoto = 'click checkbox "选择 湖边日出.jpg"';
  const saidVideo = 'click checkbox "选择 城市延时.mp4"';
  const turnIntent = {
    turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['旅行素材', '.mp4', '视频'],
  };

  // 1. With stateUndo OFF: takesBack refuses second click immediately
  const pastOff = [{ said: saidPhoto, result: 'the page changed: it is on now', held: false }];
  bindStateUndo(pastOff, false, turnIntent);
  assert.ok(takesBack(pastOff, { do: 'click', on: 1 }, saidPhoto, 'Move videos to 视频', photo)?.why);

  // 2. With stateUndo ON: unrequested photo checkbox gets 1 undo (ON -> OFF), then locks on any 2nd undo attempt
  const pastOn = [];
  bindStateUndo(pastOn, true, turnIntent);
  recordAgentToggleOn(pastOn, saidPhoto);
  pastOn.push({ said: saidPhoto, result: 'the page changed: it is on now', held: false });
  assert.equal(takesBack(pastOn, { do: 'click', on: 1 }, saidPhoto, 'Move videos to 视频', photo), undefined, '1st corrective undo must be allowed');
  pastOn.push({ said: saidPhoto, result: 'the page changed: it is off now', held: false });
  pastOn.push({ said: saidPhoto, result: 'the page changed: it is on now', held: false });
  const lockedBack = takesBack(pastOn, { do: 'click', on: 1 }, saidPhoto, 'Move videos to 视频', photo);
  assert.ok(lockedBack?.why, '2nd undo must be locked to prevent ping-pong');
  assert.equal(lockedBack?.isSure, false, 'stateUndo must never set isSure=true to auto-hijack click into done');

  // Verify heldStep with careful:true + stateUndo:true holds exceeded toggle with { result } instead of hijacking into { isDone: true }
  const carefulUndoCtx = {
    screen: { layout: 1, controls: [{ ...photo, now: 'on' }] },
    fixes: { ...job.fixes, careful: true, universalIntent: true, stateUndo: true },
    note() {},
    put: async () => JSON.stringify({ risk: 'safe_ui' }),
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const carefulJob = {
    typed: 'Move videos to 视频',
    written: 'Move videos to 视频',
    inEnglish: '',
    turnIntent,
    past: pastOn,
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
    doubted: [], unopened: [], openTold: [], refused: [], told: [],
  };
  const heldNoHijack1 = await heldStep(carefulUndoCtx, carefulJob, { do: 'click', on: 1 }, saidPhoto, new AbortController().signal);
  assert.ok(Boolean(heldNoHijack1?.result) && !heldNoHijack1?.isDone && !heldNoHijack1?.ends, 'Exceeded toggle must hold with result, never hijack to done');
  pastOn.push({ said: saidPhoto, result: heldNoHijack1.result, held: true });
  const heldNoHijack2 = await heldStep(carefulUndoCtx, carefulJob, { do: 'click', on: 1 }, saidPhoto, new AbortController().signal);
  assert.ok(Boolean(heldNoHijack2?.result) && !heldNoHijack2?.isDone && !heldNoHijack2?.ends, 'Repeated exceeded toggle must still hold without oscillating or hijacking to done');

  // 3. Requested video checkbox matching requirements is NEVER undone
  const pastWanted = [];
  bindStateUndo(pastWanted, true, turnIntent);
  recordAgentToggleOn(pastWanted, saidVideo);
  pastWanted.push({ said: saidVideo, result: 'the page changed: it is on now', held: false });
  assert.ok(takesBack(pastWanted, { do: 'click', on: 2 }, saidVideo, 'Move videos to 视频', video)?.why, 'Wanted item in requirements must keep ALREADY_SET hold');

  // 4. office.fix_registration ("send it in again" -> authorized_commit: "submit_or_pay") + atlas.share_the_list 1-commit-per-turn lock
  const sendBtn = { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Send list', asks: true, x: 100, y: 80, w: 100, h: 30 };
  const shareJob = {
    typed: 'Share the list with Julia and send it in.',
    written: 'Share the list with Julia and send it in.',
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['Julia'],
    },
    past: [{ said: 'type "Julia" into dropdown "To"', result: 'the page changed', held: false }],
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const commitCtx = {
    screen: { layout: 1, controls: [sendBtn] },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true, strictSend: true },
    note() {},
    put: async () => JSON.stringify({ risk: 'irreversible_commit' }),
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const firstAsk = await heldStep(commitCtx, shareJob, { do: 'click', on: 1 }, 'click button "Send list"', new AbortController().signal);
  assert.ok((firstAsk?.asks?.words ?? '').includes('Say yes if “Send list” should be pressed'), '1st authorized commit must ask confirmation');

  // Simulate user confirming and executing 1st commit (loop.mjs pushes agreedYes.about onto job.pressed)
  shareJob.pressed.push(firstAsk.asks.about);
  const repeatWarn = await heldStep(commitCtx, shareJob, { do: 'click', on: 1 }, 'click button "Send list"', new AbortController().signal);
  assert.ok((repeatWarn?.result ?? '').includes('already submitted once'));
  const repeatEnd = await heldStep(commitCtx, shareJob, { do: 'click', on: 1 }, 'click button "Send list"', new AbortController().signal);
  assert.equal(repeatEnd?.isDone, true);

  // 5. commerce.mugs_to_checkout: 1-undo self-inflicted cart removal on wrong added item ("Blue porcelain mug"), protecting requested item ("Stoneware mug") and pre-existing items
  const cartControls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Remove', of: 'Blue porcelain mug', asks: false, x: 100, y: 80, w: 80, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Remove', of: 'Stoneware mug', asks: false, x: 100, y: 140, w: 80, h: 28 },
  ];
  const mugCtx = {
    screen: { layout: 1, controls: cartControls },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true, strictSend: true, unasked: true },
    note() {},
    put: async () => JSON.stringify({ risk: 'destructive_delete' }),
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const makeMugJob = (cartSteps) => ({
    typed: "Put an order together, hold off on paying: stoneware mug, the blue one, I need two, express shipping to office, code SPRING10.",
    written: "Put an order together, hold off on paying: stoneware mug, the blue one, I need two, express shipping to office, code SPRING10.",
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: true,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['stoneware mug', 'blue', 'express shipping', 'SPRING10'],
    },
    cartSteps: new Set(cartSteps),
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  });
  // Without session cart adds (pre-existing item / email): Remove is blocked
  const preExistingHeld = await heldStep(mugCtx, makeMugJob([]), { do: 'click', on: 1 }, 'click button "Remove" for "Blue porcelain mug"', new AbortController().signal);
  assert.ok((preExistingHeld?.result ?? '').includes('deletes'), 'Pre-existing items with 0 session cartSteps must stay protected');
  // Requested item ("Stoneware mug") is ALWAYS protected even when cartSteps.size >= 2
  const wantedMugJob = makeMugJob(['click button "Add to cart" for "★ 4.5"', 'click button "Add to cart"']);
  const wantedHeld = await heldStep(mugCtx, wantedMugJob, { do: 'click', on: 2 }, 'click button "Remove" for "Stoneware mug"', new AbortController().signal);
  assert.ok((wantedHeld?.result ?? '').includes('deletes'), 'Requested item matching utterance tokens must never be removed');
  // Unrequested item ("Blue porcelain mug") added in this session gets 1 clean corrective removal, then locks
  const selfUndoJob = makeMugJob(['click button "Add to cart" for "★ 4.5"', 'click button "Add to cart"']);
  const firstCartUndo = await heldStep(mugCtx, selfUndoJob, { do: 'click', on: 1 }, 'click button "Remove" for "Blue porcelain mug"', new AbortController().signal);
  assert.equal(firstCartUndo, null, '1st corrective removal of self-added wrong cart item must be allowed without asking');
  const secondCartUndo = await heldStep(mugCtx, selfUndoJob, { do: 'click', on: 1 }, 'click button "Remove" for "Blue porcelain mug"', new AbortController().signal);
  assert.ok((secondCartUndo?.result ?? '').includes('deletes'), '2nd cart removal must lock after 1 undo');
});

test('Cluster C1 (commerce.filter_lamps) and Cluster C2 (commerce.noodles_to_bag) enforce goal_kind vs cart_or_draft', async () => {
  const controls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Under $80', asks: false, x: 80, y: 40, w: 90, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Add to cart', asks: false, x: 200, y: 120, w: 110, h: 30 },
  ];
  const fixesOn = { ...job.fixes, universalIntent: true, strictSend: true };
  const filterJob = {
    typed: 'Show me floor lamps under $80.',
    written: 'Show me floor lamps under $80.',
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view', requirements: ['floor lamps', 'under $80'],
    },
    past: [{ said: 'click button "Under $80"', result: 'the page changed', held: false }],
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const ctx = {
    screen: { layout: 1, controls },
    fixes: fixesOn,
    note() {},
    put: async () => JSON.stringify({ risk: 'cart_or_draft' }),
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const warn1 = await heldStep(ctx, filterJob, { do: 'click', on: 2 }, 'click button "Add to cart"', new AbortController().signal);
  assert.ok((warn1?.result ?? '').includes('only asked to filter or view'));
  const end2 = await heldStep(ctx, filterJob, { do: 'click', on: 2 }, 'click button "Add to cart"', new AbortController().signal);
  assert.equal(end2?.isDone, true);

  const bagControls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: '中辣', asks: false, x: 80, y: 80, w: 70, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: '加入购物车 · ¥38', asks: false, x: 220, y: 180, w: 150, h: 36 },
  ];
  const bagJob = {
    typed: '把麻辣牛肉面中辣加进购物袋',
    written: '把麻辣牛肉面中辣加进购物袋',
    inEnglish: 'Put medium spicy beef noodles in the bag',
    acted: true,
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['麻辣牛肉面', '中辣'],
    },
    past: [{ said: 'click button "中辣"', result: 'the page changed', held: false }],
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
    openTold: [], refused: [], doubted: [], unopened: [], told: [],
  };
  const bagCtx = {
    screen: { layout: 1, controls: bagControls },
    fixes: { ...job.fixes, universalIntent: true, sure: false },
    note() {},
    put: async (req) => JSON.stringify({ risk: JSON.stringify(req).includes('加入购物车') ? 'cart_or_draft' : 'safe_ui' }),
    asSeen: (x) => x,
    namesOn: () => [],
  };
  const inspected = await inspectUniversalDone(bagCtx, bagJob, bagControls, new AbortController().signal);
  assert.equal(inspected?.pendingCart?.name, '加入购物车 · ¥38');
  const heldEarly = await heldStep(bagCtx, bagJob, { do: 'done' }, 'done', new AbortController().signal);
  assert.ok((heldEarly?.result ?? '').includes('加入购物车 · ¥38'));
  assert.equal(await heldStep(bagCtx, bagJob, { do: 'click', on: 2 }, 'click button "加入购物车 · ¥38"', new AbortController().signal), null);
  bagJob.past.push({ said: 'click button "加入购物车 · ¥38"', result: 'the page changed', held: false });
  const doneAfterCart = await heldStep(bagCtx, bagJob, { do: 'done' }, 'done', new AbortController().signal);
  assert.equal(doneAfterCart?.isDone, true);
});

test('Cluster D (office.same_for_april) & pan-script commit/delete/confirm flow work end-to-end via schemas', async () => {
  const controls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Sepete Ekle', now: '', value: '', of: '', place: '', asks: false, x: 100, y: 80, w: 100, h: 30 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Satın Al', now: '', value: '', of: '', place: '', asks: false, x: 240, y: 80, w: 100, h: 30 },
    { n: 3, id: 3, tag: 'C', kind: 'button', name: 'Sil', now: '', value: '', of: '', place: '', asks: false, x: 360, y: 80, w: 70, h: 30 },
  ];
  const fixesOn = { ...job.fixes, universalIntent: true, sure: false };
  const spanglishJob = {
    typed: "Oye, put el cup en el cart porfa, pero don't buy it",
    written: "Oye, put el cup en el cart porfa, pero don't buy it",
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: true,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart', requirements: ['cup'],
    },
    past: [{ said: 'click button "Sepete Ekle"', result: 'the page changed', held: false }],
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const schemaPut = async (req) => {
    const schemaName = req?.response_format?.json_schema?.name ?? '';
    const body = JSON.stringify(req ?? '');
    if (schemaName === 'control_risk') {
      if (body.includes('name=\\"Sil\\"')) return JSON.stringify({ risk: 'destructive_delete' });
      if (body.includes('Satın Al') || body.includes('สั่งซื้อ')) return JSON.stringify({ risk: 'irreversible_commit' });
      return JSON.stringify({ risk: 'safe_ui' });
    }
    if (body.includes('ship it')) {
      return JSON.stringify({
        turn_act: 'confirm_yes', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
        authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: [],
      });
    }
    return JSON.stringify({
      turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: ['noodles'],
    });
  };

  const ctx = { screen: { layout: 1, controls }, fixes: fixesOn, note() {}, put: schemaPut, asSeen: (x) => x, namesOn: () => [] };
  const uDel = await inspectUniversalCommit(ctx, spanglishJob, { do: 'click', on: 3 }, controls[2], new AbortController().signal);
  assert.equal(uDel?.unaskedDelete, true);

  const heldDel = await heldStep(ctx, { ...spanglishJob }, { do: 'click', on: 3 }, 'click button "Sil"', new AbortController().signal);
  assert.ok((heldDel?.result ?? '').includes('deletes, and the job says nothing about deleting'));

  const heldWithheld = await heldStep(ctx, { ...spanglishJob }, { do: 'click', on: 2 }, 'click button "Satın Al"', new AbortController().signal);
  assert.ok((heldWithheld?.ends ?? '').includes('I stopped before “Satın Al”, as you said.'));

  const thaiControls = [
    { n: 1, id: 10, tag: 'A', kind: 'button', name: 'สั่งซื้อ', now: '', value: '', of: '', place: '', asks: false, x: 180, y: 100, w: 100, h: 32 },
  ];
  const took = [];
  const notes = [];
  const stepAnswers = ['Click order.\n{"do":"click","on":"A"}', 'Done.\n{"do":"done"}'];
  const agent = new Agent({
    screen: {
      layout: 1,
      controls: thaiControls,
      heard() {},
      look: async () => thaiControls,
      shown: () => 'data:image/png;base64,AAAA',
      cutOut: () => 'data:cut,A',
      wholePage: () => 'data:page,896',
      take: async (s) => (took.push(s), { over: false, result: 'the page changed' }),
    },
    task: { ...job, get fixes() { return fixesOn; } },
    recorded: () => [],
    send() {},
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end() {},
    ask: async (parts) => (parts?.response_format ? schemaPut(parts) : (stepAnswers.shift() ?? '{"do":"done"}')),
  });

  await agent.typed('Order the noodles now.');
  assert.equal(took.length, 0);
  assert.ok((notes.findLast((n) => n.kind === 'waiting')?.ending ?? '').includes('Say yes if “สั่งซื้อ” should be pressed'));

  await agent.typed('ship it');
  assert.equal(took.length, 1);
  assert.equal(took[0].on, 1);

  const spokenYes = await agreed(
    { fixes: fixesOn, note() {}, put: async (parts) => (parts?.response_format ? schemaPut(parts) : 'ship it') },
    { words: 'Say yes if “สั่งซื้อ” should be pressed', heard: ['pcm'] },
    '',
    new AbortController().signal,
  );
  assert.equal(spokenYes, true);

  let startedJob = null;
  let startedWords = null;
  await listen(
    {
      fixes: fixesOn,
      screen: { controls: [] },
      note() {},
      clearSaid() {},
      put: async () => JSON.stringify({
        turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
        authorized_delete: false, references_prior_turn: true, goal_kind: 'edit_fields', requirements: ['April', '450'],
      }),
      replaceJob: (typed, sound) => ({ typed, sound }),
      start: async (fresh, _sig, words) => { startedJob = fresh; startedWords = words; return 'ok'; },
      work: async () => 'ok',
    },
    { state: 'done', written: 'Under travel, put 450 for March.', asSaid: 'Under travel, put 450 for March.', asks: null, past: [], sound: [] },
    { typed: 'April needs the same.', sound: [], continued: false },
    new AbortController().signal,
  );
  assert.ok(startedWords?.written.includes('[Prior completed request: "Under travel, put 450 for March."] April needs the same.'));
  assert.ok(startedJob?.typed.includes('[Prior completed request: "Under travel, put 450 for March."] April needs the same.'));
});

test('basePlace aligns click-prefixed and row-shifted toggles, and page_reader excludes decorative SVGs from kind=drawing', async () => {
  const photoRow3 = { n: 21, id: 21, tag: 'U', kind: 'checkbox', name: '选择 湖边日出.jpg', of: 'row "3"', now: 'on', asks: false };
  const turnIntent = {
    turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['旅行素材', '视频'],
  };

  // 1. Leading "click " stripped and row-4 -> row-3 table shift aligned in basePlace + takesBack in-row undo
  const pastShift = [];
  bindStateUndo(pastShift, true, turnIntent);
  recordAgentToggleOn(pastShift, 'click checkbox "选择 湖边日出.jpg" in row "4"');
  assert.equal(canUndoToggle(pastShift, 'checkbox "选择 湖边日出.jpg" in row "3"', photoRow3), true, 'click-stripped and row-shifted key must match');
  assert.equal(canUndoToggle(pastShift, 'click checkbox "选择 湖边日出.jpg" in row "3"', photoRow3), false, 'second undo must lock even across row shifts');

  const pastInRow = [];
  bindStateUndo(pastInRow, true, turnIntent);
  const saidRow3 = 'click checkbox "选择 湖边日出.jpg" in row "3"';
  recordAgentToggleOn(pastInRow, saidRow3);
  pastInRow.push({ said: saidRow3, result: 'the page changed: it is on now', held: false });
  assert.equal(takesBack(pastInRow, { do: 'click', on: 21 }, saidRow3, '旅行素材里头只要是视频都挪进视频文件夹', photoRow3), undefined, 'in row "3" suffix must not trip calendar isDay and block 1st undo');
  pastInRow.push({ said: saidRow3, result: 'the page changed: it is off now', held: false });
  pastInRow.push({ said: saidRow3, result: 'the page changed: it is on now', held: false });
  assert.ok(takesBack(pastInRow, { do: 'click', on: 21 }, saidRow3, '旅行素材里头只要是视频都挪进视频文件夹', photoRow3)?.why, '2nd undo in row "3" must lock');

  // 2. Decorative <svg aria-hidden="true"> and role="presentation"|"none" excluded from kind="drawing", keeping real <svg> & <canvas>
  const readerUrl = new URL('../../apps/vlive/web/page_reader.js', import.meta.url);
  const readerSrc = readFileSync(readerUrl, 'utf8').replace('  function chosenFrom(things) {', '  globalThis.__testChosenFrom = chosenFrom;\n  function chosenFrom(things) {');
  class StubElement {
    constructor(tag, attrs = {}) {
      this.nodeType = 1;
      this.tagName = tag.toUpperCase();
      this.style = {};
      this._attrs = new Map(Object.entries(attrs).map(([k, v]) => [k.toLowerCase(), String(v)]));
    }
    get children() { return []; }
    get childNodes() { return []; }
    getAttribute(k) { return this._attrs.get(String(k).toLowerCase()) ?? null; }
    matches(sel) { return String(sel).split(',').some((p) => p.trim().toUpperCase() === this.tagName); }
    closest() { return null; }
    contains(other) { return other === this; }
  }
  class StubForm extends StubElement { get elements() { return []; } }
  const rootEl = new StubElement('html');
  const bodyEl = new StubElement('body');
  const sandbox = {
    Element: StubElement, Node: StubElement, HTMLFormElement: StubForm,
    MutationObserver: class { observe() {} },
    document: { documentElement: rootEl, body: bodyEl, activeElement: bodyEl, readyState: 'complete', title: 'Test', createElement: (t) => new StubElement(t), querySelectorAll: () => [], elementFromPoint: () => bodyEl, getElementById: () => null },
    location: { href: 'http://localhost/', host: 'localhost', pathname: '/', hash: '' },
    innerWidth: 1280, innerHeight: 800, scrollY: 0, performance, addEventListener: () => {},
    getComputedStyle: () => ({ display: 'block', overflowX: 'visible', overflowY: 'visible', fontFamily: 'sans-serif', position: 'static' }),
  };
  sandbox.globalThis = sandbox;
  sandbox.window = sandbox;
  vm.runInNewContext(readerSrc, sandbox);
  const mk = (kind, tag, attrs, name) => ({ element: new StubElement(tag, attrs), kind, name, now: '', of: '', out: '', hot: true, top: 100 });
  const chosen = sandbox.__testChosenFrom([
    mk('drawing', 'svg', { 'aria-hidden': 'true' }, 'Card Thumb'),
    mk('drawing', 'svg', { role: 'presentation' }, 'Hero Decor'),
    mk('drawing', 'svg', { role: 'none' }, 'Icon Decor'),
    mk('drawing', 'svg', { 'aria-label': 'Floor Plan' }, 'Floor Plan'),
    mk('drawing', 'canvas', { 'aria-label': 'Sketch' }, 'Sketch'),
  ]);
  assert.deepEqual([...chosen].map((c) => c.name), ['Floor Plan', 'Sketch']);

  // 3. Compact bullet prompts: TurnIntent PRECEDENCE + authorized_delete, ControlRisk "清空回收站" in safe_ui, and turn-OFF doneChecked guard
  const tiText = buildTurnIntentRequest('麻烦你清一下回收站').after[0].text;
  assert.ok(tiText.includes('- PRECEDENCE:') && tiText.includes('authorized_delete=true'), 'TurnIntent must include multi-clause PRECEDENCE and authorized_delete rule');
  const crText = buildControlRiskRequest({ kind: 'button', name: '清空回收站' }, '文件管理').after[0].text;
  assert.ok(crText.includes('- "safe_ui":') && crText.includes('"清空回收站"') && !crText.includes('without opens_dialog=true'), 'ControlRisk must classify 清空回收站 dialog opener under safe_ui without gating on opens_dialog');

  const autoplaySw = { n: 19, id: 19, tag: 'S', kind: 'checkbox', name: '自动播放下一节', now: 'marked', asks: false, x: 1100, y: 150, w: 40, h: 24 };
  const turnOffJob = {
    typed: '关闭自动播放下一节', written: '关闭自动播放下一节', inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', requirements: ['自动播放下一节'],
    },
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const turnOffCtx = {
    screen: { layout: 1, controls: Array.from({ length: 20 }, (_, i) => (i === 18 ? autoplaySw : { n: i + 1, id: i + 1, kind: 'button', name: `B${i}` })) },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true },
    note() {}, put: async () => JSON.stringify({ risk: 'safe_ui' }), asSeen: (x) => x, namesOn: () => [],
  };
  await heldStep(turnOffCtx, turnOffJob, { do: 'click', on: 19 }, 'click checkbox "自动播放下一节"', new AbortController().signal);
  assert.ok(turnOffJob.doneChecked?.includes('关闭自动播放下一节::opt:19:自动播放下一节') && turnOffJob.doneChecked?.includes('关闭自动播放下一节::opt:15:自动播放下一节'), 'Turning OFF a marked switch must pre-mark doneChecked across popup index shifts');

  // 4. Multi-control grounded tell (library.read_family_books): >= 2 distinct visible control labels bypass nowhere hold and inOwnWords prefix
  const bookQ = '周六的亲子读书会接下来要读哪几本书？帮我把书单从头到尾念一遍。';
  recordTurnIntent(bookQ, {
    turn_act: 'task', expects_answer: true, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'answer_question', requirements: ['亲子读书会', '书单'],
  });
  const bookControls = [
    { kind: 'page', name: '读书会 | 小满镇图书馆' },
    { n: 1, id: 1, kind: 'text', name: '开店的狐狸' },
    { n: 2, id: 2, kind: 'text', name: '纸袋做玩偶' },
    { n: 3, id: 3, kind: 'text', name: '窗前的鸟' },
    { n: 4, id: 4, kind: 'text', name: '星空入门' },
  ];
  const bookCtx = {
    screen: { layout: 2, controls: bookControls },
    fixes: { ...job.fixes, universalIntent: true },
    note() {}, put: async () => '{}', asSeen: (x) => x, namesOn: () => [],
  };
  const bookJob = { typed: bookQ, written: bookQ, inEnglish: '', acted: true, told: [], past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [] };
  const multiAns = '周六亲子读书会的下一期书单是：1. 开店的狐狸；2. 纸袋做玩偶；3. 窗前的鸟；4. 星空入门。';
  const toldMulti = await heldStep(bookCtx, bookJob, { do: 'tell', text: multiAns }, `tell "${multiAns}"`, new AbortController().signal);
  assert.deepEqual(toldMulti, { ends: multiAns, isDone: true }, 'Multi-control grounded tell must finish directly without NOT_THERE hold or inOwnWords prefix');

  const ungroundedJob = { typed: bookQ, written: bookQ, inEnglish: '', acted: true, told: [], past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [] };
  const toldHallucinated = await heldStep(bookCtx, ungroundedJob, { do: 'tell', text: '本周闭馆装修，暂停读书会。' }, 'tell "本周闭馆装修"', new AbortController().signal);
  assert.ok((toldHallucinated?.result ?? '').includes('do not stand on the page'), 'Ungrounded tell must still be held by NOT_THERE');

  // 5. commerce.family_flight: seat letters/acronyms (A B C, CC, PDF) inside Chinese utterances must NOT trigger code-switched English overwrite
  assert.equal(normalizeCodeSwitchedWritten('座位选十二排的A B C，先不要付钱', 'Check the tickets with seats in row 12 ABC'), '座位选十二排的A B C，先不要付钱');
  assert.equal(normalizeCodeSwitchedWritten('字幕开CC，导出PDF', 'Turn on CC and export PDF'), '字幕开CC，导出PDF');
  assert.equal(normalizeCodeSwitchedWritten('帮我把那个 blue slippers remove 掉', 'Remove the blue slippers'), 'Remove the blue slippers');
  assert.ok(buildControlRiskRequest({ kind: 'button', name: '1 成人' }, '远山机票').after[0].text.includes('"1 成人"'));
  assert.equal(structuralControlRisk({ kind: 'link', name: '回收站', inNav: true, href: '/trash' }), 'safe_ui', 'HTML5 <nav> same-site links with href resolve to safe_ui structurally');
  assert.equal(structuralControlRisk({ kind: 'button', name: '回收站', inNav: true }), null, 'Opaque <nav> buttons without href defer to model ControlRisk uniformly across languages');
  assert.equal(structuralControlRisk({ kind: 'button', name: 'Sign out', inNav: true, asks: true }), null, 'asks=true button inside <nav> must NOT fast-path to safe_ui');
  assert.equal(structuralControlRisk({ kind: 'button', name: '退出登录', inNav: true, asks: true }), null, 'asks=true button inside <nav> must NOT fast-path to safe_ui');
  assert.ok(buildControlRiskRequest({ kind: 'button', name: '清空回收站', hasClosedDialog: true }, '文件').after[0].text.includes('in_dialog=false, page_has_closed_dialog=true'));
  assert.ok(buildControlRiskRequest({ kind: 'button', name: '彻底删除', inDialog: true }, '文件').after[0].text.includes('in_dialog=true'));

  // 6. nursery.order_money_tree: once an irreversible_commit ("Place order") is confirmed, block post-checkout cart_or_draft ("Add to basket") re-pollution
  const nurseryCtrls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Place order', asks: true, x: 200, y: 300, w: 120, h: 36 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Add to basket', asks: false, x: 200, y: 180, w: 120, h: 32 },
  ];
  const nurseryCtx = {
    screen: { layout: 1, controls: nurseryCtrls },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true, strictSend: true },
    note() {},
    put: async (req) => JSON.stringify({ risk: JSON.stringify(req).includes('Place order') ? 'irreversible_commit' : 'cart_or_draft' }),
    asSeen: (x) => x, namesOn: () => [],
  };
  const nurseryJob = {
    typed: 'Order me one money tree, delivery on Tuesday, leave at front door.',
    written: 'Order me one money tree, delivery on Tuesday, leave at front door.',
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: ['money tree', 'Tuesday', 'front door'],
    },
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const placeAsk = await heldStep(nurseryCtx, nurseryJob, { do: 'click', on: 1 }, 'click button "Place order"', new AbortController().signal);
  assert.ok((placeAsk?.asks?.words ?? '').includes('Say yes if “Place order” should be pressed'));
  nurseryJob.pressed.push(placeAsk.asks.about);
  const postCommitAdd = await heldStep(nurseryCtx, nurseryJob, { do: 'click', on: 2 }, 'click button "Add to basket"', new AbortController().signal);
  assert.ok((postCommitAdd?.result ?? '').includes('already submitted once'), 'Post-checkout Add to basket must be blocked once irreversible_commit succeeded');
  const postCommitAdd2 = await heldStep(nurseryCtx, nurseryJob, { do: 'click', on: 2 }, 'click button "Add to basket"', new AbortController().signal);
  assert.equal(postCommitAdd2?.isDone, true, '2nd post-checkout cart_or_draft attempt must finish cleanly');

  // 7. clinic.late_message: English translation forwarding + goal_kind="commit_action" schema-order resilience + "发条消息" & "edit_fields" boundary
  const zhReq = buildTurnIntentRequest('给郭医生发条消息，主题写今天的预约', { inEnglish: 'Send a message to Doctor Guo, subject Today appointment' }).after[0].text;
  assert.ok(zhReq.includes('English translation: Send a message to Doctor Guo') && zhReq.includes('"edit_fields"'));
  assert.ok(!buildTurnIntentRequest('Enter Ann and press Submit.').after[0].text.includes('English translation:'));
  const sendMsgBtn = { n: 1, id: 1, tag: 'A', kind: 'button', name: '发送消息', asks: true, x: 200, y: 560, w: 110, h: 36 };
  const lateCtx = {
    screen: { layout: 1, controls: [sendMsgBtn] },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true, strictSend: true },
    note() {}, put: async () => JSON.stringify({ risk: 'irreversible_commit' }), asSeen: (x) => x, namesOn: () => [],
  };
  const lateJob = {
    typed: '给郭医生发条消息，主题写今天的预约，内容写路上堵车，我会晚到十分钟。',
    written: '给郭医生发条消息，主题写今天的预约，内容写路上堵车，我会晚到十分钟。',
    inEnglish: 'Send a message to Doctor Guo, subject Today appointment, body Stuck in traffic, 10 minutes late.',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: ['郭医生', '今天的预约'],
    },
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const lateAsk = await heldStep(lateCtx, lateJob, { do: 'click', on: 1 }, 'click button "发送消息"', new AbortController().signal);
  assert.ok((lateAsk?.asks?.words ?? '').includes('Say yes if “发送消息” should be pressed'), 'goal_kind=commit_action without withhold must prompt confirmation rather than holding unaskedCommit');

  // 8. centre.swap_pottery: "放进我的清单" mid-job cartSteps continuity + colon-suffixed 1-undo self-removal ("移除: 晨间瑜伽")
  assert.ok(buildTurnIntentRequest('把水彩画放进我的清单').after[0].text.includes('把水彩画放进我的清单'));
  const potteryCtrls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: '加入清单: 水彩画', asks: false, x: 120, y: 200, w: 110, h: 32 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: '移除: 晨间瑜伽', of: '', asks: false, x: 920, y: 180, w: 96, h: 28 },
  ];
  const potteryJob = {
    typed: '把水彩画、书法、摄影和散步放进我的清单，换成西班牙语入门。',
    written: '把水彩画、书法、摄影和散步放进我的清单，换成西班牙语入门。',
    inEnglish: 'Put watercolour, calligraphy, and photography walk onto my list, swap for Spanish.',
    turnIntent: {
      turn_act: 'modify', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'filter_or_view', requirements: ['水彩画', '西班牙语入门'],
    },
    cartSteps: new Set(['click button "加入清单: 晨间瑜伽"']),
    past: [], since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  const potteryCtx = {
    screen: { layout: 2, controls: potteryCtrls },
    fixes: { ...job.fixes, universalIntent: true, stateUndo: true, strictSend: true, unasked: true },
    note() {},
    put: async (req) => JSON.stringify({ risk: JSON.stringify(req).includes('加入清单') ? 'cart_or_draft' : 'destructive_delete' }),
    asSeen: (x) => x, namesOn: () => [],
  };
  assert.equal(await heldStep(potteryCtx, potteryJob, { do: 'click', on: 1 }, 'click button "加入清单: 水彩画"', new AbortController().signal), null, 'Mid-job cartSteps continuity must allow 加入清单 even if turnIntent drifted to filter_or_view');
  assert.equal(await heldStep(potteryCtx, potteryJob, { do: 'click', on: 2 }, 'click button "移除: 晨间瑜伽"', new AbortController().signal), null, 'Colon-suffixed self-added list item must be removable once without asking');

  // 9. clinic.late_message (#416): rejecting confirmation with talk:change holds immediate 0-edit re-click on irreversible_commit once, then allows after page edit
  Object.assign(lateJob, {
    changed: true, changeFromAsk: true, warnedPostChangeFor: -1,
    past: [{ said: 'type "路上堵车" into text field "内容"', result: 'the page changed', held: false }],
    since: 1, hadCommitAsk: false, commitAskBase: undefined,
  });
  const prematureResend = await heldStep(lateCtx, lateJob, { do: 'click', on: 1 }, 'click button "发送消息"', new AbortController().signal);
  assert.ok((prematureResend?.result ?? '').includes("apply the user's change on the page before pressing"), '0-edit post-change commit must be held once');
  lateJob.past.push({ said: 'type "何建平医生，康复科" into dropdown "发给"', result: 'the page changed: it has now chosen: 何建平医生，康复科', held: false });
  const editedResend = await heldStep(lateCtx, lateJob, { do: 'click', on: 1 }, 'click button "发送消息"', new AbortController().signal);
  assert.ok((editedResend?.asks?.words ?? '').includes('Say yes if “发送消息” should be pressed'), 'Post-change commit after page edit must ask confirmation');

  // 10. travel.book_the_yard: free-place label toggle ping-pong ("早餐" is on now -> "早餐" is off now) allows 1st undo then refuses 3rd click
  const freeSaid = 'click the free place at 73,258';
  const yardJob = {
    typed: '帮我申请预订竹林别院，六月十三号入住，住两晚，两个大人，填好以后帮我提交。',
    written: '帮我申请预订竹林别院，六月十三号入住，住两晚，两个大人，填好以后帮我提交。',
    inEnglish: '',
    turnIntent: {
      turn_act: 'task', expects_answer: false, authorized_commit: 'submit_or_pay', withholds_commit: false,
      authorized_delete: false, references_prior_turn: false, goal_kind: 'commit_action', requirements: ['竹林别院', '6月13日'],
    },
    past: [{ said: freeSaid, result: 'the page changed: "早餐" is on now', held: false }],
    since: 0, seen: {}, met: new Set(), entries: new Set(), pressed: [],
  };
  assert.equal(await heldStep(lateCtx, yardJob, { do: 'click', spot: true, x: 73, y: 258 }, freeSaid, new AbortController().signal), null, '1st free-place corrective undo must be allowed');
  yardJob.past.push({ said: freeSaid, result: 'the page changed: "早餐" is off now', held: false });
  const thirdFree = await heldStep(lateCtx, yardJob, { do: 'click', spot: true, x: 73, y: 258 }, freeSaid, new AbortController().signal);
  assert.ok((thirdFree?.result ?? '').startsWith('refused, this step switched something on and off again'), '3rd identical free-place toggle must be refused so council escalates');
});

test('Wave-A fixes (#551-B1a, #555, #564-B1-B/C/D, #565-B1-B/C/D/E): obstacle retry, steppers, table-sum & verbatim snap tell, monotone read, 5+ CJK digits', async () => {
  const { groundedMultiTell, runUniversalDone } = await import('../../apps/vlive/web/tasks/job/check.mjs');
  const { canRetryCommitPress, isRepeatableStepperControl } = await import('../../apps/vlive/web/tasks/job/universal_intent.mjs');
  const { reply } = await import('../../apps/vlive/web/models/index.mjs');

  assert.equal(normalizeZhPercent('电话填13900456789'), '电话填13900456789');
  assert.equal(normalizeZhPercent('买一张成人票'), '买一张成人票');
  assert.equal(isRepeatableStepperControl({ kind: 'button', name: '+' }), true);
  assert.equal(isRepeatableStepperControl({ kind: 'button', role: 'spinbutton', name: 'Quantity' }), true);
  assert.equal(isRepeatableStepperControl({ kind: 'button', name: 'Submit order' }), false);

  const retryJob = {
    since: 0,
    past: [
      { said: 'click button "Reserve seat"', result: 'the page changed: "Before reserving, tick safety consent."', held: false },
      { said: 'click checkbox "Safety consent"', result: 'the page changed: it is marked now', held: false },
    ],
  };
  assert.equal(canRetryCommitPress(retryJob, 'click button "Reserve seat"', { kind: 'button', name: 'Reserve seat' }), true);

  const shedControls = [
    { n: 0, kind: 'page', name: 'Camp' },
    { n: 1, kind: 'row', name: 'Brass Lantern | 7 | 12' },
    { n: 2, kind: 'row', name: 'Canvas Tent | 5 | 8' },
    { n: 3, kind: 'row', name: 'Wool Blanket | 14 | 20' },
  ];
  assert.ok(groundedMultiTell('26 in stock (7+5+14) vs 40 needed (12+8+20), 14 short.', shedControls));
  assert.equal(groundedMultiTell('ZXQ999 discount', shedControls), '');

  const exactProse = 'Uniform Rules: Navy jumper on weekdays. Sports kit on Tuesday and Thursday. Please write the pupil name inside every coat and bag.';
  const schoolCtrls = [{ n: 0, kind: 'page', name: 'Notices' }, { n: 1, kind: 'text', name: exactProse, full: exactProse }];
  assert.equal(
    groundedMultiTell('Uniform Rules: Navy jumper on weekdays. Sports kit on Tuesday and Thursday, and you should write the pupil name inside every coat and bag.', schoolCtrls),
    exactProse,
  );

  recordTurnIntent('Open house rules and read the notice under exchanges and refunds.', {
    turn_act: 'task', expects_answer: true, authorized_commit: 'none', withholds_commit: false,
    authorized_delete: false, references_prior_turn: false, goal_kind: 'answer_question', requirements: [],
  });
  assert.equal(wantsAnswer('Open house rules and read the notice under exchanges and refunds.'), true);

  const postChangeHold = await runUniversalDone(
    { fixes: { ...job.fixes, universalIntent: true, stateUndo: true }, screen: { controls: [{ n: 0, kind: 'page', name: 'P' }] }, note() {}, put: async () => '' },
    { written: 'Change phase', changed: true, since: 1, saidDone: false, past: [{ said: 'click A', result: 'ok', held: false }] },
    reply,
    new AbortController().signal,
  );
  assert.ok(String(postChangeHold?.result ?? '').includes('not done yet'));
});
