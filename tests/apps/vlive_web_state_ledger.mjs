// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import test from 'node:test';
import { fileURLToPath } from 'node:url';
import { moment } from '../../apps/vlive/web/tasks/job/moment.mjs';
import { createExecutionGraph, recordScreenObservation, runAuthorizedStep, syncJobIntent } from '../../apps/vlive/web/tasks/job/execution_graph.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { resolveTemporalReference } from '../../apps/vlive/web/tasks/job/relational.mjs';
import { applyTurnStateLedger, buildTurnStateLedger, deriveGraphStateLedger, isMutatingTurnStep } from '../../apps/vlive/web/tasks/job/state_ledger.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

const WEB_DIR = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../apps/vlive/web');

test('fixes.stateLedger defaults to false, exposes #stateLedger 1-click UI checkbox, and emits 0 tokens below 2 mutations', () => {
  assert.equal(job.fixes.stateLedger, false);
  const html = readFileSync(path.join(WEB_DIR, 'index.html'), 'utf8');
  assert.ok(html.includes('id="stateLedger"'), 'index.html must expose #stateLedger 1-click checkbox');

  assert.equal(isMutatingTurnStep({ said: 'scroll down in the page', result: 'scrolled down', held: false }), false);
  assert.equal(isMutatingTurnStep({ said: 'click button "Save"', result: 'nothing changed', held: false }), false);
  assert.equal(isMutatingTurnStep({ said: 'click button "Send"', result: 'not pressed yet', held: true }), false);
  assert.equal(isMutatingTurnStep({ said: 'type "Ada" into text field "Name"', result: 'the page changed', held: false }), true);

  // 0 steps and 1 mutating step -> 0 extra tokens!
  assert.equal(buildTurnStateLedger([], []), '');
  const oneMutation = [
    { said: 'scroll down in the page', result: 'scrolled down in the page', held: false },
    { said: 'type "Ada" into text field "Name"', result: 'the page changed', held: false },
  ];
  assert.equal(buildTurnStateLedger(oneMutation, []), '');
});

test('turn-scoped ledger deduplicates overwrites, counts repeated button clicks, cross-checks live DOM resets, and preserves balanced parens + KV prefix', () => {
  const controlsBeforeReset = [
    { n: 0, kind: 'page', name: 'Expense Tracker', now: '', value: '' },
    { n: 1, tag: 'A', kind: 'text field', name: 'Item', now: 'Lunch', value: 'Lunch', of: '', x: 120, y: 80, w: 140, h: 28 },
    { n: 2, tag: 'B', kind: 'number field', name: 'Amount', now: '18', value: '18', of: '', x: 280, y: 80, w: 80, h: 28 },
    { n: 3, tag: 'C', kind: 'checkbox', name: 'Billable', now: 'on', value: 'on', of: '', x: 400, y: 80, w: 22, h: 22 },
    { n: 4, tag: 'D', kind: 'button', name: 'Add row', now: '', value: '', of: '', x: 480, y: 80, w: 90, h: 28 },
  ];

  const past = [
    { said: 'type "Taxi (Airport)" into text field "Item"', result: 'the page changed', held: false },
    { said: 'type "24" into number field "Amount"', result: 'the page changed', held: false },
    { said: 'click button "Add row"', result: 'the page changed: in sight now: "Taxi $24"', held: false },
    { said: 'type "Lunch" into text field "Item"', result: 'the page changed', held: false },
    { said: 'type "18" into number field "Amount"', result: 'the page changed', held: false },
    { said: 'click checkbox "Billable"', result: 'the page changed: it is marked now', held: false },
    { said: 'click button "Add row"', result: 'the page changed: in sight now: "Lunch $18"', held: false },
  ];

  // 1. Overwrite deduplication + repeated button click counter + zero parentheses inside ledger text
  const ledgerLive = buildTurnStateLedger(past, controlsBeforeReset);
  assert.ok(ledgerLive.startsWith('Turn ledger: '), ledgerLive);
  assert.equal(ledgerLive.includes('(') || ledgerLive.includes(')'), false, 'ledger must contain zero parentheses so molmoweb2 balanced-(result) parser never breaks');
  assert.equal(ledgerLive.includes('Taxi'), false, 'overwritten Item="Taxi" must collapse to latest Item="Lunch"');
  assert.ok(ledgerLive.includes('Item="Lunch"'), ledgerLive);
  assert.ok(ledgerLive.includes('Amount="18"'), ledgerLive);
  assert.ok(ledgerLive.includes('Billable=on'), ledgerLive);
  assert.ok(ledgerLive.includes('Add row=clicked x2'), ledgerLive);

  // 2. Live-DOM cross-check: when form resets Item & Amount to empty and Billable to off on screen.controls, stale values never persist!
  const controlsAfterReset = [
    { n: 0, kind: 'page', name: 'Expense Tracker', now: '', value: '' },
    { n: 1, tag: 'A', kind: 'text field', name: 'Item', now: 'empty', value: '', of: '', x: 120, y: 80, w: 140, h: 28 },
    { n: 2, tag: 'B', kind: 'number field', name: 'Amount', now: 'empty', value: '', of: '', x: 280, y: 80, w: 80, h: 28 },
    { n: 3, tag: 'C', kind: 'checkbox', name: 'Billable', now: 'off', value: 'off', of: '', x: 400, y: 80, w: 22, h: 22 },
    { n: 4, tag: 'D', kind: 'button', name: 'Add row', now: '', value: '', of: '', x: 480, y: 80, w: 90, h: 28 },
  ];
  const ledgerReset = buildTurnStateLedger(past, controlsAfterReset);
  assert.ok(ledgerReset.includes('Item=empty'), `expected live reset Item=empty, got: ${ledgerReset}`);
  assert.ok(ledgerReset.includes('Amount=empty'), `expected live reset Amount=empty, got: ${ledgerReset}`);
  assert.ok(ledgerReset.includes('Billable=off'), `expected live reset Billable=off, got: ${ledgerReset}`);

  // 3. Turn-scoping (`turnSince`): when a user follow-up / change turn starts at since=6, <2 mutations in new turn emits 0 tokens!
  const scoped = Object.assign([...past], { turnSince: 6 });
  assert.equal(buildTurnStateLedger(scoped, controlsBeforeReset), '');

  // 4. KV-cache prefix stability: moment() with stateLedger=true appends ONLY to the final step line (0..k-2 stay untouched!)
  const offPrompt = moment({ job: 'Add expenses', written: 'Add expenses', spoken: false, past, controls: controlsBeforeReset, seen: {} }, { ...job.fixes, stateLedger: false });
  const onPrompt = moment({ job: 'Add expenses', written: 'Add expenses', spoken: false, past, controls: controlsBeforeReset, seen: {} }, { ...job.fixes, stateLedger: true });
  assert.equal(offPrompt.includes('Turn ledger:'), false);
  assert.equal(onPrompt.includes('Turn ledger:'), true);
  const onStepLines = onPrompt.split('\n\nWhat can be seen')[0].split('\n').filter((l) => l.startsWith('- '));
  assert.equal(onStepLines.slice(0, -1).some((l) => l.includes('Turn ledger:')), false, 'steps 0..k-2 must remain untouched for molmoweb2 KV-cache stability');
  assert.equal(onStepLines.at(-1)?.includes('Turn ledger:'), true, 'final step result must carry Turn ledger');

  // Direct applyTurnStateLedger idempotency check
  const told = [{ said: past[0].said, result: past[0].result }, { said: past[1].said, result: past[1].result }];
  applyTurnStateLedger(told, past.slice(0, 2), controlsBeforeReset);
  const once = told[1].result;
  applyTurnStateLedger(told, past.slice(0, 2), controlsBeforeReset);
  assert.equal(told[1].result, once);

  // 5. Multi-cell table grids (unlabeled row/col inputs, named multi-row inputs, editable cells, & "; in sight now:" dropdown slicing)
  const gridPast = [
    { said: 'type "Hotel" into text field in row "1", column "Item"', result: 'the page changed', held: false },
    { said: 'type "180" into text field in row "1", column "Amount"', result: 'the page changed', held: false },
    { said: 'type "45" into text field "Amount" in row "2", column "Amount"', result: 'the page changed', held: false },
    { said: 'type "10" into the cell in row "3", column "Tax" ("0")', result: 'the page changed', held: false },
    { said: 'type "12" into the cell in row "3", column "Tax" ("10")', result: 'the page changed', held: false },
    { said: 'click dropdown "Month"', result: 'the page changed: it has now chosen: April; in sight now: "April Breakdown"', held: false },
  ];
  const gridControls = [
    { n: 1, kind: 'text field', name: '', value: 'Hotel', now: 'Hotel', cell: { row: '1', column: 'Item' } },
    { n: 2, kind: 'text field', name: '', value: '180', now: '180', cell: { row: '1', column: 'Amount' } },
    { n: 3, kind: 'text field', name: 'Amount', value: '45', now: '45', cell: { row: '2', column: 'Amount' } },
  ];
  const gridLedger = buildTurnStateLedger(gridPast, gridControls);
  assert.ok(gridLedger.includes('1/Item="Hotel"'), `unlabeled row 1 Item must not collide with Amount: ${gridLedger}`);
  assert.ok(gridLedger.includes('1/Amount="180"'), `unlabeled row 1 Amount must stay distinct: ${gridLedger}`);
  assert.ok(gridLedger.includes('Amount [2/Amount]="45"'), `named row 2 Amount must not overwrite row 1: ${gridLedger}`);
  assert.ok(gridLedger.includes('cell [3/Tax]="12"') && !gridLedger.includes('"10"'), `repeat cell edit must deduplicate to "12": ${gridLedger}`);
  assert.ok(gridLedger.includes('Month="April"') && !gridLedger.includes('in sight now'), `dropdown chosen value must slice before "; in sight now:": ${gridLedger}`);
});

test('ExecutionGraph-backed ledger, 35/35 active memory, lifetime ordinal eviction, and cross-job Home coordinate isolation', async () => {
  // 1. Scoped ledger freezes Tab A (g1) labels/values across Tab B and Tab A (g2), and bounds causal notices
  const j = { jobId: 'test_scope', taskRevision: 1, typed: 'Edit text', executionGraph: createExecutionGraph() };
  syncJobIntent(j);
  const mkField = (id, name, value, n = 1) => ({ id, n, tag: n === 1 ? 'A' : 'B', kind: 'text field', name, of: '', value, now: value, place: '', x: 90, y: 70 + n * 40, w: 50, h: 24 });
  const screen = { surfaceKey: 'tab:A', docGeneration: 1, controls: [mkField(100, 'City', '', 1), mkField(101, 'Room', '', 2)] };
  recordScreenObservation(j, screen);
  for (const [on, text] of [[1, 'Paris'], [2, 'Lobby']]) {
    await runAuthorizedStep({
      job: j, screen, pageEpoch: 0, current: { do: 'type', on, text }, index: 0, signal: new AbortController().signal,
      takeFn: async () => {
        screen.controls[on - 1] = { ...screen.controls[on - 1], value: text, now: text };
        return { outcome: { status: 'ok', code: 'OK', stateDelta: { target: screen.controls[on - 1].name, after: text } } };
      },
    });
  }
  assert.equal(deriveGraphStateLedger(j.executionGraph, j.latestObs).text, 'Turn ledger: City="Paris" | Room="Lobby"');
  screen.surfaceKey = 'tab:B';
  screen.controls = [mkField(100, 'Movie', 'Titanic', 1), mkField(101, 'Theater', 'Cinema', 2)];
  recordScreenObservation(j, screen);
  assert.equal(deriveGraphStateLedger(j.executionGraph, j.latestObs).text, 'Turn ledger: City="Paris" | Room="Lobby"');
  screen.surfaceKey = 'tab:A';
  screen.docGeneration = 2;
  screen.controls = [mkField(100, 'Movie', 'Alien', 1), mkField(101, 'Theater', 'IMAX', 2)];
  recordScreenObservation(j, screen);
  assert.equal(deriveGraphStateLedger(j.executionGraph, j.latestObs).text, 'Turn ledger: City="Paris" | Room="Lobby"');

  // 2. Production Agent prompt excludes refused "Rechazado" steps from Turn ledger and EpisodicGraph, and respects -stateLedger / -relational
  const openCtrls = ['Ana', '세진', 'نور', '李', 'Κώστας', 'निशा', 'Ben', '莉娜'].map((of, i) => ({
    id: 500 + i, n: i + 1, tag: String.fromCharCode(65 + i), kind: 'button', name: 'Open', of, x: 90, y: 70 + i * 40, w: 50, h: 24, value: '', now: '', place: '',
  }));
  const runAgent = async (vis, words, steps, results, fixOverrides = {}) => {
    const requests = [];
    const s = { controls: vis, cells: [], heard() {}, look: async () => vis, shown: () => 'data:image/png;base64,AAAA', take: async () => results.shift() ?? { over: false, result: 'the page changed' } };
    const agent = new Agent({
      screen: s, task: { ...job, fixes: { ...job.fixes, relational: true, sure: false, talk: false, ...fixOverrides } },
      recorded: () => [], send() {}, note() {}, end() {}, ask: async (parts) => { requests.push(parts); return JSON.stringify(steps.shift() ?? { do: 'done' }); },
    });
    await agent.typed(words);
    return { agent, requests };
  };

  let exactRecall = 0;
  for (let size = 2; size <= 8; size += 1) {
    const vis = openCtrls.slice(0, size);
    for (const target of vis) {
      const { agent } = await runAgent(vis, `Open ${target.of}`, [{ do: 'click', on: target.tag }, { do: 'done' }], []);
      if (agent.episodicGraph.recent().at(-1)?.id === target.id) exactRecall += 1;
    }
  }
  assert.equal(exactRecall, 35, 'Agent active episodic memory must recall 35/35 exact duplicate-label targets');

  const ablated = await runAgent(openCtrls.slice(0, 2), 'Click the bigger Open button', [{ do: 'done' }], [], { relational: false, stateLedger: false });
  assert.equal(JSON.stringify(ablated.requests).includes('Session reference'), false);
  assert.equal(JSON.stringify(ablated.requests).includes('Turn ledger:'), false);

  const refusedRun = await runAgent(openCtrls, 'Open Ana, then open Ben', [{ do: 'click', on: 'A' }, { do: 'click', on: 'G' }, { do: 'done' }], [
    { result: 'Rechazado', outcome: { status: 'refused', code: 'REFUSED' } },
    { result: 'Rechazado', outcome: { status: 'refused', code: 'REFUSED' } },
  ], { stateLedger: true });
  assert.deepEqual(refusedRun.agent.episodicGraph.recent(), []);
  assert.equal(refusedRun.requests.some((p) => JSON.stringify(p.after ?? []).includes('Turn ledger:')), false, 'refused Rechazado actions must never emit =clicked in Turn ledger');

  // 3. 52 checks after 13..64 actions: resolveTemporalReference never returns oldest ring survivor as "first"
  const g64Btns = Array.from({ length: 64 }, (_, i) => ({ ...openCtrls[0], of: '', id: i + 77, n: i + 1, name: `Item ${i + 1}`, tag: String(i + 1) }));
  const { agent: agref } = await runAgent([openCtrls[0]], 'noop', [{ do: 'done' }], []);
  agref.episodicGraph.reset();
  agref.episodicGraph.observe(g64Btns);
  let [falseFirst, exactLatest] = [0, 0];
  for (const [idx, b] of g64Btns.entries()) {
    agref.episodicGraph.record(b);
    if (idx < 12) continue;
    if (resolveTemporalReference(g64Btns, { scope: 'session_history', ordinal: 1 }, agref.episodicGraph) !== null) falseFirst += 1;
    if (resolveTemporalReference(g64Btns, { scope: 'session_history', ordinal: -1 }, agref.episodicGraph)?.control.id === b.id) exactLatest += 1;
  }
  assert.deepEqual([falseFirst, exactLatest], [0, 52]);

  // 4. Cross-job SessionHistoryView never falls back to [x, y] coordinate proximity onto an unrelated "Home" screen
  const pairCtrls = ['Ana', 'Ben'].map((name, i) => ({ id: 500 + i, n: i + 1, tag: i ? 'B' : 'A', kind: 'button', name, of: '', x: 90, y: 70 + i * 40, w: 50, h: 24, value: '', now: '', place: '' }));
  const prompts = [];
  let qSteps = [];
  const hScreen = { controls: pairCtrls, cells: [], heard() {}, look: async () => hScreen.controls, shown: () => 'data:image/png;base64,AAAA', take: async () => ({ result: 'the page changed' }) };
  let isPriorRecallTurn = false;
  const hAgent = new Agent({
    screen: hScreen, task: { ...job, fixes: { ...job.fixes, relational: true, universalIntent: true, sure: false, talk: false } },
    recorded: () => [], send() {}, note() {}, end() {},
    ask: async (p) => {
      if (p?.response_format?.json_schema?.name === 'turn_intent') {
        return JSON.stringify({
          turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
          authorized_delete: false, references_prior_turn: isPriorRecallTurn, goal_kind: 'filter_or_view',
          requirements: [], requested_quantity: 1, uncertain: false,
          references: isPriorRecallTurn ? [{ refId: 'r_prev', kind: 'job', scope: 'session_history', relation: 'previous', ordinal: -2 }] : [],
        });
      }
      prompts.push(p);
      return JSON.stringify(qSteps.shift() ?? { do: 'done' });
    },
  });
  for (const [name, tag] of [['Ana', 'A'], ['Ben', 'B']]) {
    qSteps = [{ do: 'click', on: tag }, { do: 'done' }];
    await hAgent.typed(`Open for ${name}`);
  }
  hScreen.controls = [{ ...pairCtrls[0], id: 990, n: 9, tag: 'I', name: 'Home' }];
  prompts.length = 0;
  qSteps = [{ do: 'done' }];
  isPriorRecallTurn = true;
  await hAgent.typed('Actually, go back to the one before that');
  const promptDump = JSON.stringify(prompts);
  assert.equal(promptDump.includes('I (button \\"Home\\")'), false, 'must never project coordinate-matched Home as previous session target');
  assert.equal(promptDump.includes('Ana'), true, 'must project archived Ana reference into planner prompt');
});
