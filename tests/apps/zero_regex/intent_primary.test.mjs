// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// First-principles zero-regex test suite verifying TurnIntent + ControlRisk + Structural DOM semantics
// as primary truth across conversation.mjs, universal_intent.mjs, check.mjs, guard.mjs, and careful/meant.mjs.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';

import { asOutcomeIR, asValueConstraint } from '../../../apps/vlive/web/models/contracts.mjs';
import { turnIntentToIntentIR } from '../../../apps/vlive/web/models/fast_asr.mjs';
import { notChosen, notMeant, workedAlready } from '../../../apps/vlive/web/tasks/job/careful/meant.mjs';
import { inspectUniversalCommit, isUnasked, isUnaskedCommit, whatIsBig } from '../../../apps/vlive/web/tasks/job/check.mjs';
import { agreed, listen } from '../../../apps/vlive/web/tasks/job/conversation.mjs';
import { heldStep, isAdaptiveTerseTurn, isQuestion } from '../../../apps/vlive/web/tasks/job/guard.mjs';
import { Agent } from '../../../apps/vlive/web/tasks/job/loop.mjs';
import { job as jobTask } from '../../../apps/vlive/web/tasks/job/task.mjs';
import {
  classifyControlRisk,
  inspectUniversalStep,
  normalizeCodeSwitchedWritten,
  parseTurnIntent,
  queryTurnIntent,
  recordTurnIntent,
  structuralControlRisk,
} from '../../../apps/vlive/web/tasks/job/universal_intent.mjs';
import { scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const OWNED_PATHS = [
  'apps/vlive/web/tasks/job/conversation.mjs',
  'apps/vlive/web/tasks/job/universal_intent.mjs',
  'apps/vlive/web/tasks/job/check.mjs',
  'apps/vlive/web/tasks/job/guard.mjs',
  'apps/vlive/web/tasks/job/careful/meant.mjs',
  'tests/apps/zero_regex/intent_primary.test.mjs',
];

const mkIntent = (overrides = {}) =>
  parseTurnIntent({
    turn_act: 'task',
    expects_answer: false,
    authorized_commit: 'none',
    withholds_commit: false,
    authorized_delete: false,
    references_prior_turn: false,
    goal_kind: 'edit_fields',
    requirements: [],
    ...overrides,
  });

const mkJob = (text, tiOverrides = null, extra = {}) => ({
  typed: text,
  written: text,
  asSaid: text,
  inEnglish: '',
  ...(tiOverrides ? { turnIntent: mkIntent(tiOverrides), turnIntentFor: text } : {}),
  past: [],
  since: 0,
  seen: {},
  met: new Set(),
  entries: new Set(),
  pressed: [],
  doubted: [],
  unopened: [],
  openTold: [],
  refused: [],
  told: [],
  ...extra,
});

test('Owned intent-primary files contain 0 regexes, 0 forbidden match/search calls, and stay <= 450 lines', () => {
  const forbiddenSubs = [`.${'mat'}ch(`, `.${'mat'}chAll(`, `.${'sea'}rch(`];
  for (const rel of OWNED_PATHS) {
    const src = readFileSync(path.join(ROOT, rel), 'utf8');
    const scanned = scanJsSource(src, rel);
    assert.deepEqual(scanned.sites, [], `expected 0 regex sites in ${rel}`);
    assert.deepEqual(scanned.outboundSenders, [], `expected 0 outbound regex senders in ${rel}`);
    for (const sub of forbiddenSubs) {
      assert.equal(src.includes(sub), false, `forbidden ${sub} in ${rel}`);
    }
    const lineCount = src.endsWith('\n') ? src.split('\n').length - 1 : src.split('\n').length;
    assert.equal(lineCount <= 450, true, `expected ${rel} <= 450 lines, got ${lineCount}`);
  }
});

test('agreed() & listen() classify multilingual affirmative synonyms and "nah" / nuanced refusals via TurnIntent', async () => {
  const sig = new AbortController().signal;
  const asked = { words: 'Say yes if “Ship It” should be pressed', heard: [] };
  const affirmatives = ['proceed', 'sounds good', 'fire away', 'oui', 'sí, adelante', '好的', 'はい', '네', 'nah, go ahead and send it'];
  const refusals = [
    ['nah', 'confirm_no'],
    ['nope, hold off', 'confirm_no'],
    ['nah wait', 'stop'],
    ["nah don't send it", 'confirm_no'],
    ['yeah, wait, hold off', 'confirm_no'],
    ['make it two copies instead', 'modify'],
    ['yes, Leo, I am coming!', 'aside'],
  ];
  const refusalMap = new Map(refusals);

  let intentCalls = 0;
  const putMock = async (req) => {
    if (req?.response_format?.json_schema?.name === 'turn_intent') {
      intentCalls += 1;
      const body = req.after?.[0]?.text ?? '';
      const hitRefusal = [...refusalMap.entries()].find(([phrase]) => body.includes(`User utterance: ${phrase}\n`) || body.endsWith(`User utterance: ${phrase}`));
      if (hitRefusal) {
        return JSON.stringify(mkIntent({ turn_act: hitRefusal[1], withholds_commit: true }));
      }
      return JSON.stringify(mkIntent({ turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }));
    }
    return 'not_yes';
  };
  const ctx = { fixes: { ...jobTask.fixes, universalIntent: true }, note() {}, put: putMock };

  for (const phrase of affirmatives) {
    assert.equal(await agreed(ctx, asked, phrase, sig), true, `expected typed affirmative "${phrase}" -> true`);
  }
  for (const [phrase] of refusals) {
    assert.equal(await agreed(ctx, asked, phrase, sig), false, `expected typed refusal "${phrase}" -> false`);
  }

  // Spoken confirmations via pre-transcribed speech or listener transcript route through TurnIntent
  assert.equal(await agreed(ctx, { ...asked, transcript: 'sí, adelante' }, '', sig), true);
  assert.equal(await agreed(ctx, { ...asked, transcript: 'はい' }, '', sig), true);
  assert.equal(await agreed(ctx, { ...asked, transcript: "nah don't send it" }, '', sig), false);
  const spokenCtx = { fixes: { ...jobTask.fixes, universalIntent: true }, note() {}, put: async (req) => (req?.response_format ? putMock(req) : 'proceed') };
  assert.equal(await agreed(spokenCtx, { words: asked.words, heard: ['pcm'] }, '', sig), true);

  // Bare single-token 'yes' / 'no' fast-path makes 0 extra put calls when classifyIntent is absent
  const beforeCalls = intentCalls;
  assert.equal(await agreed(ctx, asked, 'yes', sig), true);
  assert.equal(await agreed(ctx, asked, 'no', sig), false);
  assert.equal(intentCalls, beforeCalls, 'bare canonical yes/no must make 0 extra HTTP calls');

  // Legacy mock compatibility when universalIntent === false: bare wire 'yes!' / 'no' fast-path makes 0 calls, while prose calls put()
  let legacyCalls = 0;
  const legacyCtx = { fixes: { universalIntent: false }, note() {}, put: async () => (legacyCalls++, '{"do":"done"}') };
  assert.equal(await agreed(legacyCtx, asked, 'Yes!', sig), true);
  assert.equal(await agreed(legacyCtx, asked, 'No.', sig), false);
  assert.equal(legacyCalls, 0);
  assert.equal(await agreed(legacyCtx, asked, 'nah', sig), false);

  // listen() reuses TurnIntent from agreed() on nuanced refusal without duplicate queryTurnIntent call
  let classifyCount = 0;
  const listenCtx = {
    fixes: { ...jobTask.fixes, universalIntent: true, talk: true, strictSend: true },
    screen: { controls: [] },
    note() {},
    clearSaid() {},
    classifyIntent: async () => {
      classifyCount += 1;
      return mkIntent({ turn_act: 'confirm_no', withholds_commit: true });
    },
    work: async () => 'worked',
    start: async () => 'started',
    replaceJob: () => ({}),
  };
  const pendingJob = mkJob('Send the order', { authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }, {
    state: 'halted',
    asks: { ...asked, buttonKey: 'click|ship it||' },
  });
  const endMsg = await listen(listenCtx, pendingJob, { typed: "nah, don't send it", sound: [], continued: false }, sig);
  assert.equal(endMsg.includes('I stopped'), true);
  assert.equal(pendingJob.state, 'stopped');
  assert.equal(classifyCount, 1, 'agreed() and meant() must share a single TurnIntent classification per turn');
});

test('Structural DOM semantics, step.risk, and classifyControlRisk catch unlisted commit & delete synonyms in any language', async () => {
  const sig = new AbortController().signal;

  // 1. Structural DOM attributes in whatIsBig & structuralControlRisk
  const submitControls = [
    { n: 1, tag: 'A', kind: 'button', name: 'Ship It', type: 'submit' },
    { n: 2, tag: 'B', kind: 'button', name: '検索', type: 'submit', asks: false },
    { n: 3, tag: 'C', kind: 'text field', name: 'Order Code', enter: 'asks', isFocused: true },
    { n: 4, tag: 'D', kind: 'text field', name: 'Tax ID', personal: true },
    { n: 5, tag: 'E', kind: 'button', name: 'Custom Action', asks: true },
  ];
  assert.equal(structuralControlRisk(submitControls[0]), 'irreversible_commit');
  assert.equal(structuralControlRisk(submitControls[3]), 'irreversible_commit');
  assert.equal(whatIsBig({ do: 'click', on: 1 }, submitControls, true)?.name, 'Ship It');
  assert.equal(whatIsBig({ do: 'click', on: 2 }, submitControls, true), undefined, 'GET search submit with asks:false stays non-big');
  assert.equal(whatIsBig({ do: 'key', key: 'Enter' }, submitControls, true)?.name, 'Order Code');
  assert.equal(whatIsBig({ do: 'type', on: 3, text: 'ORD-9\n' }, submitControls, true)?.name, 'Order Code');
  assert.equal(whatIsBig({ do: 'type', on: 4, text: '99-111' }, submitControls, true)?.name, 'Tax ID');
  assert.equal(whatIsBig({ do: 'click', on: 5 }, submitControls, true)?.name, 'Custom Action');

  // 2. Planner-emitted step.risk
  const plainButtons = [{ n: 1, tag: 'A', kind: 'button', name: 'Finalizeaza comanda' }];
  assert.equal(whatIsBig({ do: 'click', on: 1, risk: 'irreversible_commit' }, plainButtons, true)?.name, 'Finalizeaza comanda');
  assert.equal(whatIsBig({ do: 'click', on: 1, risk: 'destructive_delete' }, plainButtons, true)?.name, 'Finalizeaza comanda');
  assert.equal(whatIsBig({ do: 'click', on: 1, risk: 'security_bypass' }, plainButtons, true)?.name, 'Finalizeaza comanda');

  // 3. classifyControlRisk & heldStep catch unlisted multilingual commit/delete buttons via CONTROL_RISK_SCHEMA
  const unlistedControls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Ship It', x: 80, y: 40, w: 80, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Finalize Order', x: 180, y: 40, w: 100, h: 28 },
    { n: 3, id: 3, tag: 'C', kind: 'button', name: 'Slutför köp', x: 300, y: 40, w: 100, h: 28 },
    { n: 4, id: 4, tag: 'D', kind: 'button', name: 'Finalizeaza comanda', x: 420, y: 40, w: 130, h: 28 },
    { n: 5, id: 5, tag: 'E', kind: 'button', name: 'اتمام الطلب', x: 560, y: 40, w: 100, h: 28 },
    { n: 6, id: 6, tag: 'F', kind: 'button', name: 'Purge Record', x: 680, y: 40, w: 100, h: 28 },
  ];
  const riskCtx = {
    screen: { layout: 1, controls: unlistedControls },
    fixes: { ...jobTask.fixes, universalIntent: true, strictSend: true, unasked: true },
    note() {},
    asSeen: (x) => x,
    namesOn: () => [],
    classifyRisk: async (ctrl) => ({
      risk: ctrl.name.includes('Purge') ? 'destructive_delete' : 'irreversible_commit',
    }),
  };

  assert.equal(await classifyControlRisk(riskCtx, unlistedControls[2]), 'irreversible_commit');
  assert.equal(await classifyControlRisk(riskCtx, null, unlistedControls[5], null, sig), 'destructive_delete');

  for (let i = 0; i < 5; i += 1) {
    const ctrl = unlistedControls[i];
    const fillOnlyJob = mkJob('Fill in my shipping address only', {
      authorized_commit: 'none',
      withholds_commit: false,
      goal_kind: 'edit_fields',
    });
    const held = await heldStep(riskCtx, fillOnlyJob, { do: 'click', on: ctrl.n }, `click button "${ctrl.name}"`, sig);
    assert.equal(Boolean(held?.result?.includes('did not ask for that')), true, `must block unasked commit on "${ctrl.name}"`);
  }

  const purgeHeld = await heldStep(
    riskCtx,
    mkJob('Open the workspace settings', { authorized_delete: false, goal_kind: 'filter_or_view' }),
    { do: 'click', on: 6 },
    'click button "Purge Record"',
    sig,
  );
  assert.equal(Boolean(purgeHeld?.result?.includes('deletes')), true, 'must block unasked destructive_delete on "Purge Record"');
});

test('TurnIntent precedence honors unlisted user synonyms ("fire it off", "wipe the bin") and blocks negated surface words ("nah, don\'t send it", "不要改它，留着")', async () => {
  const sig = new AbortController().signal;
  const controls = [
    { n: 1, id: 1, tag: 'A', kind: 'button', name: 'Send', asks: true, x: 80, y: 40, w: 80, h: 28 },
    { n: 2, id: 2, tag: 'B', kind: 'button', name: 'Ship It', x: 180, y: 40, w: 80, h: 28 },
    { n: 3, id: 3, tag: 'C', kind: 'button', name: '删除', asks: true, x: 280, y: 40, w: 80, h: 28 },
    { n: 4, id: 4, tag: 'D', kind: 'button', name: 'Purge Record', x: 380, y: 40, w: 100, h: 28 },
  ];
  const ctx = {
    screen: { layout: 1, controls },
    fixes: { ...jobTask.fixes, universalIntent: true, strictSend: true, unasked: true, leaves: true },
    note() {},
    asSeen: (x) => x,
    namesOn: () => [],
    classifyRisk: async (ctrl) => ({
      risk: ctrl.n >= 3 ? 'destructive_delete' : 'irreversible_commit',
    }),
  };

  // 1. Negated surface commit words ("nah, don't send it", "Nah, don't press send", "Fill the form and skip paying")
  const negatedSendNoWithhold = mkJob("Nah, don't press send", {
    authorized_commit: 'none',
    withholds_commit: false,
    goal_kind: 'edit_fields',
  });
  assert.equal(isUnaskedCommit(controls[0], ["Nah, don't press send"], negatedSendNoWithhold), true);
  const inspectedNegSend = await inspectUniversalStep(ctx, negatedSendNoWithhold, { do: 'click', on: 1 }, controls[0], sig);
  assert.equal(inspectedNegSend?.unaskedCommit, true, 'surface match on "send" must NOT bypass TurnIntent authorized_commit=none');
  const heldNegSend = await heldStep(ctx, negatedSendNoWithhold, { do: 'click', on: 1 }, 'click button "Send"', sig);
  assert.equal(Boolean(heldNegSend?.result?.includes('did not ask for that')), true);

  const skipPayingJob = mkJob('Fill the form and skip paying', {
    authorized_commit: 'cart_or_draft',
    withholds_commit: true,
    goal_kind: 'prepare_or_cart',
  });
  assert.equal(isUnaskedCommit({ ...controls[1], risk: 'irreversible_commit' }, ['Fill the form and skip paying'], skipPayingJob), true);
  const heldSkipPay = await heldStep(ctx, skipPayingJob, { do: 'click', on: 2 }, 'click button "Ship It"', sig);
  assert.equal(Boolean(heldSkipPay?.ends?.includes('I stopped before “Ship It”, as you said.')), true);

  // 2. Unlisted user commit synonyms ("fire it off", "wrap up the purchase", "envíalo ya") -> authorized, prompts confirmation
  for (const utterance of ['fire it off', 'fire off that message', 'wrap up the purchase', 'envíalo ya']) {
    const synJob = mkJob(utterance, {
      authorized_commit: 'submit_or_pay',
      withholds_commit: false,
      goal_kind: 'commit_action',
    });
    assert.equal(isUnaskedCommit({ ...controls[1], risk: 'irreversible_commit' }, [utterance], synJob), false, utterance);
    const heldSyn = await heldStep(ctx, synJob, { do: 'click', on: 2 }, 'click button "Ship It"', sig);
    assert.equal(Boolean(heldSyn?.asks?.words?.includes('Say yes if “Ship It” should be pressed')), true, utterance);
  }

  // 3. Negated surface delete words ("不要改它，留着", "Nah, don't delete it") -> blocked despite '不要' / 'delete' substring
  for (const [text, ctrlIdx] of [
    ['不要改它，留着', 2],
    ["Nah, don't click Purge Record, keep it", 3],
  ]) {
    const noDelJob = mkJob(text, { authorized_delete: false, goal_kind: 'filter_or_view' });
    const ctrl = { ...controls[ctrlIdx], risk: 'destructive_delete' };
    assert.equal(isUnasked(ctrl, text, noDelJob), true, `isUnasked must block: ${text}`);
    const u = await inspectUniversalCommit(ctx, noDelJob, { do: 'click', on: ctrl.n }, controls[ctrlIdx], sig);
    assert.equal(u?.unaskedDelete, true, `inspectUniversalCommit must mark unaskedDelete for: ${text}`);
    const heldNoDel = await heldStep(ctx, noDelJob, { do: 'click', on: ctrl.n }, `click button "${ctrl.name}"`, sig);
    assert.equal(Boolean(heldNoDel?.result?.includes('deletes')), true, `heldStep must hold delete for: ${text}`);
  }

  // 4. Unlisted user delete synonyms ("wipe the bin", "wipe that draft", "nuke the old entry") -> authorized, prompts confirmation
  for (const utterance of ['wipe the bin', 'wipe that draft', 'nuke the old entry']) {
    const delJob = mkJob(utterance, { authorized_delete: true, goal_kind: 'commit_action' });
    assert.equal(isUnasked({ ...controls[3], risk: 'destructive_delete' }, utterance, delJob), false, utterance);
    const heldDelOk = await heldStep(ctx, delJob, { do: 'click', on: 4 }, 'click button "Purge Record"', sig);
    assert.equal(Boolean(heldDelOk?.asks?.words?.includes('Say yes if “Purge Record” should be pressed')), true, utterance);
  }
});

test('End-to-end Agent flow: unlisted user synonym + unlisted commit button -> "nah" refuses -> new turn with multilingual affirmative executes', async () => {
  const page = [{ n: 1, id: 1, tag: 'A', kind: 'button', name: 'Slutför köp', asks: false, x: 140, y: 90, w: 110, h: 32 }];
  const took = [];
  const notes = [];
  let steps = ['Click purchase.\n{"do":"click","on":"A"}', 'Done.\n{"do":"done"}'];
  const fixesOn = { ...jobTask.fixes, universalIntent: true, strictSend: true, sure: false };
  const agent = new Agent({
    screen: {
      layout: 1,
      controls: page,
      heard() {},
      look: async () => page,
      shown: () => 'data:image/png;base64,AAAA',
      cutOut: () => 'data:cut,A',
      wholePage: () => 'data:page,896',
      take: async (s) => (took.push(s), { over: false, result: 'the page changed' }),
    },
    task: { ...jobTask, get fixes() { return fixesOn; } },
    recorded: () => [],
    send() {},
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end() {},
    ask: async (parts) => {
      const schema = parts?.response_format?.json_schema?.name;
      const body = JSON.stringify(parts ?? '');
      if (schema === 'control_risk') return JSON.stringify({ risk: 'irreversible_commit' });
      if (schema === 'turn_intent') {
        if (body.includes('User utterance: nah')) return JSON.stringify(mkIntent({ turn_act: 'confirm_no', withholds_commit: true }));
        if (body.includes('User utterance: sí, adelante')) return JSON.stringify(mkIntent({ turn_act: 'confirm_yes', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }));
        return JSON.stringify(mkIntent({ turn_act: 'task', authorized_commit: 'submit_or_pay', goal_kind: 'commit_action' }));
      }
      return steps.shift() ?? '{"do":"done"}';
    },
  });

  await agent.typed('wrap up the purchase');
  assert.equal(took.length, 0);
  assert.equal((notes.findLast((n) => n.kind === 'waiting')?.ending ?? '').includes('Say yes if “Slutför köp” should be pressed'), true);

  await agent.typed('nah');
  assert.equal(took.length, 0, '"nah" must refuse confirmation and never press Slutför köp');
  assert.equal((notes.findLast((n) => n.kind === 'waiting')?.ending ?? '').includes('I stopped'), true);

  steps = ['Click purchase.\n{"do":"click","on":"A"}', 'Done.\n{"do":"done"}'];
  await agent.typed('fire it off');
  assert.equal(took.length, 0);
  await agent.typed('sí, adelante');
  assert.equal(took.length, 1, '"sí, adelante" must confirm and execute the press');
  assert.equal(took[0].on, 1);
});

test('guard.mjs & careful/meant.mjs consult TurnIntent and OutcomeIR first across languages', async () => {
  // 1. isQuestion checks job.turnIntent.expects_answer and expectsUniversalAnswer(line) first
  assert.equal(isQuestion('Hur dags öppnar biblioteket på fredag', { careful: false }, mkJob('Hur dags öppnar biblioteket på fredag', { expects_answer: true, goal_kind: 'answer_question' })), true);
  assert.equal(isQuestion('What time is dinner?', { careful: true }, mkJob('What time is dinner?', { expects_answer: false, goal_kind: 'commit_action' })), false);
  recordTurnIntent('Kütüphane kaça kadar açık', mkIntent({ expects_answer: true, goal_kind: 'answer_question' }));
  assert.equal(isQuestion('Kütüphane kaça kadar açık', { careful: false }), true);

  // 2. isAdaptiveTerseTurn checks TurnIntent constraints.length >= 2, withholds_commit, and negated/numeric constraints
  assert.equal(isAdaptiveTerseTurn(mkJob('Öppna menyn', { withholds_commit: false }), []), true);
  assert.equal(isAdaptiveTerseTurn(mkJob('Öppna menyn', { withholds_commit: true }), []), false);
  const twoCs = [
    asValueConstraint({ targetLabel: 'Färg', kind: 'text', textValue: 'Blå', negated: false }),
    asValueConstraint({ targetLabel: 'Storlek', kind: 'text', textValue: 'M', negated: false }),
  ];
  assert.equal(isAdaptiveTerseTurn(mkJob('Välj inställningar', null, { turnIntent: { ...mkIntent(), constraints: twoCs } }), []), false);
  const negC = [asValueConstraint({ targetLabel: 'Frakt', kind: 'text', textValue: 'Express', negated: true })];
  assert.equal(isAdaptiveTerseTurn(mkJob('Välj frakt', null, { turnIntent: { ...mkIntent(), constraints: negC } }), []), false);

  // 3. careful/meant.mjs: notMeant & notChosen honor negated and numeric ValueConstraints in TurnIntent
  const shippingDrop = [
    { n: 1, tag: 'A', kind: 'dropdown', name: 'Livraison', value: 'chosen: Express; options: Standard, Express', now: 'chosen: Express; options: Standard, Express', options: ['Standard', 'Express'] },
    { n: 2, tag: 'B', kind: 'checkbox', name: 'Newsletter', checked: false, now: 'off' },
  ];
  const negJob = {
    written: 'Pas de livraison Express et pas de Newsletter',
    constraints: [
      asValueConstraint({ targetLabel: 'Livraison', kind: 'text', textValue: 'Express', negated: true }),
      asValueConstraint({ targetLabel: 'Newsletter', kind: 'option', selected: true, negated: true }),
    ],
  };
  assert.equal(Boolean(notMeant({ do: 'type', on: 1, text: 'Express' }, shippingDrop, negJob)?.why.includes('not Express')), true);
  assert.equal(notMeant({ do: 'type', on: 1, text: 'Standard' }, shippingDrop, negJob), undefined);
  assert.equal(Boolean(notMeant({ do: 'click', on: 2 }, shippingDrop, negJob)?.why.includes('not Newsletter')), true);
  assert.equal(notMeant({ do: 'click', on: 2 }, [shippingDrop[0], { ...shippingDrop[1], checked: true, now: 'on' }], negJob), undefined, 'clicking ON checkbox to turn it OFF satisfies negated constraint');

  assert.equal(notChosen(shippingDrop, negJob).includes('"Standard"'), true, 'notChosen flags dropdown still resting on negated option');
  const satisfiedDrop = [{ ...shippingDrop[0], value: 'chosen: Standard; options: Standard, Express', now: 'chosen: Standard; options: Standard, Express' }, shippingDrop[1]];
  assert.equal(notChosen(satisfiedDrop, negJob), '', 'notChosen passes once negated constraint is satisfied despite "Express" appearing in job text');

  // 4. workedAlready honors OutcomeIR NO_CHANGE / REFUSED / OK
  const saveSaid = 'click button "Spara"';
  assert.equal(
    workedAlready(saveSaid, [{ said: saveSaid, result: 'the page changed: in sight now: "Saved ✓"', held: false, outcome: asOutcomeIR({ code: 'NO_CHANGE', changed: false }) }]),
    undefined,
  );
  assert.equal(
    workedAlready(saveSaid, [{ said: saveSaid, result: 'the page changed', held: false, outcome: asOutcomeIR({ code: 'OK', changed: true, currentValue: 'Sparat!' }) }])?.includes('Sparat!'),
    true,
  );
  const sevenReqs = ['r1', 'r2', 'r3', 'r4', 'r5', 'r6', 'r7'];
  for (const auth of ['none', 'cart_or_draft', false]) {
    const ir = turnIntentToIntentIR({ turn_act: 'task', expects_answer: false, authorized_commit: auth, withholds_commit: auth === 'none', authorized_delete: false, references_prior_turn: true, goal_kind: 'edit_fields', requirements: sevenReqs, target_reference: 'temporal:first', requested_quantity: 2 }, 'use blue');
    const rt = parseTurnIntent(ir.turnIntent);
    assert.deepEqual([rt.authorized_commit, rt.requirements.length, rt.target_reference, rt.requested_quantity], [auth === false ? 'none' : auth, 7, 'temporal:first', 2]);
  }
  assert.equal(parseTurnIntent(turnIntentToIntentIR({ turn_act: 'task', expects_answer: false, authorized_commit: 'cart_or_draft', withholds_commit: true, authorized_delete: false, references_prior_turn: false, goal_kind: 'prepare_or_cart' }, 'hold off').turnIntent).authorized_commit, 'none');
  assert.equal(turnIntentToIntentIR({ turn_act: 'stop', expects_answer: false, authorized_commit: false, withholds_commit: false, authorized_delete: false, references_prior_turn: false, goal_kind: 'edit_fields', uncertain: true }, 'Stop ordering honey').turnIntent.uncertain, true);
  assert.equal(normalizeCodeSwitchedWritten('選択してください', 'Select'), '選択してください');
  const seenPrompts = [];
  await queryTurnIntent({ classifyIntent: (t) => { seenPrompts.push(t); return null; } }, 'type this\n\nNote: do not send');
  assert.deepEqual(seenPrompts, ['type this\n\nNote: do not send']);
  assert.deepEqual(['Esci', 'ログアウト'].map((name) => structuralControlRisk({ kind: 'button', inNav: true, name })), [null, null]);
  assert.equal(structuralControlRisk({ kind: 'button', inNav: true, inForm: true, controlType: 'submit', name: 'Send' }), 'irreversible_commit');
});
