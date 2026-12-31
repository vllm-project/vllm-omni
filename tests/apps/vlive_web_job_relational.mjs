// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import assert from 'node:assert/strict';
import { beforeEach, test } from 'node:test';

import { factsOf } from '../../apps/vlive/web/tasks/job/facts/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { moment } from '../../apps/vlive/web/tasks/job/moment.mjs';
import {
  areaRankControls,
  createEpisodicGraph,
  createTargetMemory,
  DEFAULT_SURFACE_ID,
  detectStateCycle,
  exclusionProgress,
  getRecentTargets,
  linkMediaToControls,
  MAX_BELONGING_DISTANCE_PX,
  MAX_EPISODES,
  MAX_RECENT_TARGETS,
  nearestControls,
  recordRelationalStep,
  relationalFacts,
  resetTargetMemory,
  resolveGraphQuery,
  resolveSpatialChain,
  resolveTemporalReference,
} from '../../apps/vlive/web/tasks/job/relational.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { wantsAnswer } from '../../apps/vlive/web/tasks/job/tell.mjs';

const includesOnSameLine = (str, first, second) =>
  str.split('\n').some((line) => {
    const i = line.indexOf(first);
    return i !== -1 && line.includes(second, i + first.length);
  });

beforeEach(() => {
  resetTargetMemory();
});

test('fixes.relational defaults to false and leaves baseline moment prompts untouched when off', () => {
  assert.equal(job.fixes.relational, false);
  assert.equal(DEFAULT_SURFACE_ID, 'tab:active');
  assert.equal(MAX_RECENT_TARGETS, 12);
  assert.equal(MAX_EPISODES, 16);
  assert.equal(MAX_BELONGING_DISTANCE_PX, 220);

  const controls = [
    { n: 1, tag: 'A', kind: 'button', name: 'Blue Small', colour: 'blue', of: '', x: 80, y: 120, w: 50, h: 24 },
    { n: 2, tag: 'B', kind: 'button', name: 'Blue Large', colour: 'blue', of: '', x: 220, y: 120, w: 140, h: 64 },
  ];
  const promptText = 'Click the bigger blue button.';
  const sizeIntent = { references: [{ scope: 'current_surface', relation: 'largest', anchorLabel: 'blue', controlRole: 'button' }] };
  const offPrompt = moment({ job: promptText, written: promptText, past: [], controls, seen: {}, turnIntent: sizeIntent }, { ...job.fixes, relational: false });
  const onPrompt = moment({ job: promptText, written: promptText, past: [], controls, seen: {}, turnIntent: sizeIntent }, { ...job.fixes, relational: true });

  assert.ok(!offPrompt.includes('Size rank'));
  assert.ok(onPrompt.includes('Size rank (largest): B (button "Blue Large").'));
});

test('episodic target memory survives newJob() across consecutive Agent turns within a session', async () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'button', name: 'Blue Small', colour: 'blue', now: '', value: '', of: '', place: '', x: 80, y: 120, w: 50, h: 24 },
    { n: 2, tag: 'B', kind: 'button', name: 'Blue Giant', colour: 'blue', now: '', value: '', of: '', place: '', x: 210, y: 120, w: 140, h: 64 },
    { n: 3, tag: 'C', kind: 'button', name: 'Red Anchor', colour: 'red', now: '', value: '', of: '', place: '', x: 360, y: 120, w: 60, h: 26 },
  ];
  let answers = [];
  let asked = [];
  let results = [];
  const screen = {
    controls: [],
    heard: () => {},
    look: async () => (screen.controls = controls),
    shown: () => 'data:image/png;base64,AAAA',
    cutOut: ({ tag }) => `data:cut,${tag}`,
    wholePage: (w) => `data:page,${w}`,
    take: async () => ({ over: false, result: 'the page changed', ...results.shift() }),
  };
  const fixes = { ...job.fixes, relational: true, universalIntent: true, sure: false, talk: false };
  const agent = new Agent({
    screen,
    task: { ...job, get fixes() { return fixes; } },
    recorded: () => [],
    send: () => {},
    note: () => {},
    end: () => {},
    ask: async (parts) => {
      if (parts?.response_format?.json_schema?.name === 'control_risk') return '{"risk":"safe_ui"}';
      if (parts?.response_format?.json_schema?.name === 'turn_intent') {
        const isJob2 = JSON.stringify(parts).includes('just clicked');
        return JSON.stringify({
          turn_act: 'task', expects_answer: false, authorized_commit: 'none', withholds_commit: false,
          authorized_delete: false, references_prior_turn: isJob2, goal_kind: 'filter_or_view', requirements: [], requested_quantity: 2, uncertain: false,
          utterance: 'x', language: 'en', constraints: [],
          references: isJob2
            ? [
                { refId: 'r1', kind: 'button', scope: 'session_history', hint: '', relation: 'previous', ordinal: -2 },
                { refId: 'r2', kind: 'button', scope: 'session_history', hint: 'blue', relation: 'other', anchorLabel: 'blue', controlRole: 'button' },
              ]
            : [],
        });
      }
      asked.push(parts);
      return answers.shift();
    },
  });

  // Job 1 clicks A ("Blue Small"), then C ("Red Anchor")
  answers = ['First.\n{"do":"click","on":"A"}', 'Second.\n{"do":"click","on":"C"}', 'Done.\n{"do":"done"}'];
  results = [{}, {}];
  await agent.typed('Click the small blue button and then the red button.');
  assert.equal(getRecentTargets().length, 2);
  assert.equal(getRecentTargets()[0].name, 'Blue Small');
  assert.equal(getRecentTargets()[1].name, 'Red Anchor');

  // Job 2 starts fresh via newJob() (clearing job.past=[]), referencing prior session targets via ReferenceSpec
  asked = [];
  answers = ['Target found.\n{"do":"click","on":"A"}', 'Other blue.\n{"do":"click","on":"B"}', 'Done.\n{"do":"done"}'];
  results = [{}, {}];
  await agent.typed('Click the one before the one you just clicked, then the other blue one.');

  const firstPromptJob2 = (asked[0].after ?? asked[0].before).at(-1).text;
  assert.ok(firstPromptJob2.includes('Session history recall') || firstPromptJob2.includes('Session reference'));
  assert.ok(firstPromptJob2.includes('B (button "Blue Giant")'));

  const temporalLast = resolveTemporalReference(controls, { scope: 'session_history', ordinal: -1 });
  assert.equal(temporalLast?.control.tag, 'B');
  const temporalFirst = resolveTemporalReference(controls, { scope: 'session_history', ordinal: 1 });
  assert.equal(temporalFirst?.control.tag, 'A');
});

test('episodic scene graph deduplicates snapshots and resolves cross-page SAME_ENTITY rows via rare IDF tokens', () => {
  const graph = createEpisodicGraph();
  const aliasMem = createTargetMemory(4, 4);
  assert.equal(typeof aliasMem.observe, 'function');

  const page1 = [
    { n: 1, tag: 'A', kind: 'link', name: 'Directory Card', of: '', x: 100, y: 60, w: 140, h: 24 },
    { n: 2, tag: 'B', kind: 'link', name: 'Directory Card', of: '', x: 100, y: 95, w: 140, h: 24 },
    { n: 3, tag: 'C', kind: 'link', name: 'Directory Card', of: '', x: 100, y: 130, w: 140, h: 24 },
    { n: 4, tag: 'D', kind: 'link', name: 'Evelyn Park — Architect', of: '', x: 100, y: 165, w: 180, h: 24 },
  ];
  graph.observe(page1, { url: 'http://example.test/people', jobText: 'View directory', surfaceId: 'tab:dir' });
  graph.observe(page1, { url: 'http://example.test/people', jobText: 'View directory again', surfaceId: 'tab:dir' });
  assert.equal(graph.episodes().length, 1, 'identical DOM fingerprint must not duplicate episodes');

  const page2 = [
    { n: 1, tag: 'A', kind: 'item', name: 'Directory Card — Liam Patel', of: '', x: 240, y: 90, w: 220, h: 28 },
    { n: 2, tag: 'B', kind: 'item', name: 'Directory Card — Evelyn Park', of: '', x: 240, y: 135, w: 220, h: 28 },
  ];
  const hit = resolveGraphQuery(page2, { scope: 'prior_surface', anchorLabel: 'people', controlRole: 'item' }, { graph, surfaceId: 'tab:detail' });
  assert.equal(hit?.control.tag, 'B');
  assert.equal(graph.episodes().length, 2);
});

test('2D size rank, BESIDE vs 360-degree NEAREST, and cross-container sibling photo-to-button belonging', () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'text field', name: 'Search', colour: 'blue', of: '', x: 240, y: 24, w: 140, h: 28 },
    { n: 2, tag: 'B', kind: 'button', name: 'Small Action', colour: 'blue', of: '', x: 100, y: 100, w: 60, h: 24 },
    { n: 3, tag: 'C', kind: 'button', name: 'Big Action', colour: 'blue', of: '', x: 240, y: 100, w: 120, h: 48 },
    { n: 0, kind: 'picture', name: 'Fern', colour: '', of: '', x: 120, y: 210, w: 100, h: 70 },
    { n: 4, tag: 'D', kind: 'button', name: 'Buy Fern', colour: '', of: '', x: 120, y: 272, w: 80, h: 26 },
    { n: 0, kind: 'picture', name: 'Moth Orchid', colour: '', of: '', x: 320, y: 210, w: 100, h: 70 },
    { n: 5, tag: 'E', kind: 'button', name: 'Buy Orchid', colour: '', of: '', x: 320, y: 282, w: 80, h: 26 },
  ];

  // Size rank respects controlRole ("button" ignores wide text field A)
  const biggerBtn = areaRankControls(controls, { scope: 'current_surface', relation: 'largest', anchorLabel: 'blue button' });
  assert.equal(biggerBtn?.control.tag, 'C');
  const smallerBtn = areaRankControls(controls, { scope: 'current_surface', relation: 'smallest', anchorLabel: 'blue button' });
  assert.equal(smallerBtn?.control.tag, 'B');

  // Nearest vs furthest Euclidean ranking
  const near = nearestControls(controls[1], controls.filter((c) => c.n));
  assert.equal(near[0].control.tag, 'C');
  const far = nearestControls(controls[1], controls.filter((c) => c.n), 'furthest');
  assert.equal(far[0].control.tag, 'E');

  // 2-column sibling photo -> button belonging without `of`
  const mediaEn = linkMediaToControls(controls, { scope: 'current_surface', relation: 'below', anchorLabel: 'Moth Orchid', controlRole: 'button' });
  assert.equal(mediaEn?.control.tag, 'E');
  const mediaZh = linkMediaToControls(controls, { written: '点击Moth Orchid照片下面的按钮', turnIntent: { references: [{ scope: 'current_surface', relation: 'below', anchorLabel: 'Moth Orchid', controlRole: 'button' }] } });
  assert.equal(mediaZh?.control.tag, 'E');
});

test('ReferenceSpec spatial belonging, size ranking, and factsOf integration work across languages', () => {
  const controls = [
    { n: 1, id: 'A', tag: 'BUTTON', kind: 'button', name: 'Anchor Pin', colour: 'blue', of: '', x: 40, y: 100, w: 60, h: 26 },
    { n: 0, kind: 'picture', name: 'Diagonal Trap', colour: '', of: '', x: 40, y: 160, w: 40, h: 26 },
    { n: 0, kind: 'picture', name: 'Brass Lamp', colour: '', of: '', x: 165, y: 100, w: 80, h: 56 },
    { n: 2, id: 'B', tag: 'BUTTON', kind: 'button', name: 'Quick View', colour: '', of: '', x: 165, y: 152, w: 54, h: 22 },
    { n: 3, id: 'C', tag: 'BUTTON', kind: 'button', name: 'Select Lamp', colour: '', of: '', x: 165, y: 192, w: 112, h: 40 },
    { n: 4, id: 'D', tag: 'BUTTON', kind: 'button', name: 'East Tile', colour: 'green', of: '', x: 255, y: 100, w: 60, h: 26 },
    { n: 5, id: 'E', tag: 'BUTTON', kind: 'button', name: 'South Of East', colour: 'yellow', of: '', x: 255, y: 164, w: 60, h: 26 },
  ];

  const besideLamp = resolveSpatialChain(controls, { scope: 'current_surface', relation: 'beside', anchorLabel: 'Brass Lamp', controlRole: 'button' });
  assert.equal(besideLamp?.control.id, 'D');
  const belowEast = resolveSpatialChain(controls, { scope: 'current_surface', relation: 'below', anchorId: 'D', controlRole: 'button' });
  assert.equal(belowEast?.control.id, 'E');

  recordRelationalStep({ step: { do: 'press', on: 'A' }, control: controls[0], controls, said: 'press A ("Anchor Pin")', job: 'Click Anchor Pin.' });
  assert.equal(resolveTemporalReference(controls, { scope: 'session_history', ordinal: -1 })?.control.id, 'A');

  const belowLampSpec = { scope: 'current_surface', relation: 'below', anchorLabel: 'Brass Lamp', controlRole: 'button' };
  const facts = relationalFacts({ job: { written: 'Click the button under the Brass Lamp photo.', turnIntent: { references: [belowLampSpec] } }, controls, past: [] });
  assert.ok(facts.map((f) => f.text).join(' ').includes('Quick View'));
  assert.ok(factsOf({ job: 'Click the button under the Brass Lamp photo.', turnIntent: { references: [belowLampSpec] }, controls, past: [], relational: true }).some((f) => f.text.includes('Quick View')));
});

test('set-exclusion progress excludes commit buttons and tracks remaining items via ReferenceSpec', () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'checkbox', name: 'Alpha', colour: 'blue', now: 'marked', of: '', x: 80, y: 80, w: 20, h: 20 },
    { n: 2, tag: 'B', kind: 'checkbox', name: 'Beta', colour: 'red', now: 'off', of: '', x: 80, y: 120, w: 20, h: 20 },
    { n: 3, tag: 'C', kind: 'checkbox', name: 'Gamma', colour: 'green', now: 'off', of: '', x: 80, y: 160, w: 20, h: 20 },
    { n: 4, tag: 'D', kind: 'button', name: 'Submit', asks: true, colour: '', now: '', of: '', x: 80, y: 220, w: 80, h: 30 },
  ];

  const exclSpec = { scope: 'current_surface', relation: 'exclusion', controlRole: 'checkbox', excludeLabels: ['red'] };
  const exclEn = exclusionProgress(controls, [], exclSpec);
  assert.deepEqual(exclEn?.matching.map((c) => c.tag), ['A', 'C']);
  assert.deepEqual(exclEn?.excluded.map((c) => c.tag), ['B']);
  assert.deepEqual(exclEn?.done.map((c) => c.tag), ['A']);
  assert.deepEqual(exclEn?.remaining.map((c) => c.tag), ['C']);

  const exclZh = exclusionProgress(controls, [], { written: '除了红色以外所有复选框都勾上', turnIntent: { references: [exclSpec] } });
  assert.deepEqual(exclZh?.remaining.map((c) => c.tag), ['C']);

  const facts = relationalFacts({ job: { written: 'Check all checkboxes except red.', turnIntent: { references: [exclSpec] } }, controls, past: [] });
  assert.equal(facts[0].differs, true);
  assert.ok(includesOnSameLine(facts[0].text, '1/2 done', 'C (checkbox "Gamma")'));
});

test('wantsAnswer detects Unicode question marks and structured TurnIntent.expects_answer without natural-language wordlists', () => {
  for (const command of [
    '有封垃圾邮件，说什么我中奖了，你给删了吧。',
    '把那封说什么我中奖了的邮件删掉',
    'Delete the email about what I won.',
    "Delete it and don't say what is in it.",
  ]) {
    assert.equal(Boolean(wantsAnswer(command)), false, `expected command to NOT want spoken answer: ${command}`);
  }

  for (const question of [
    '图书馆周六营业时间是什么？',
    '那封邮件里说了什么？',
    'What are the opening hours?',
    { written: '营业时间是什么', turnIntent: { expects_answer: true, goal_kind: 'answer_question' } },
    { written: 'Tell me what I won.', turnIntent: { expects_answer: true, goal_kind: 'answer_question' } },
  ]) {
    assert.equal(Boolean(wantsAnswer(question)), true, `expected question to want spoken answer: ${JSON.stringify(question)}`);
  }
});

test('directed page-state transition edges detect A -> B -> A cycles, unexplored nav frontiers, and dirty-filter Apply', () => {
  const hubA = [
    { n: 1, tag: 'A', kind: 'link', name: 'About', of: '', x: 80, y: 40, w: 60, h: 24 },
    { n: 2, tag: 'B', kind: 'link', name: 'Visit us', of: '', x: 160, y: 40, w: 70, h: 24 },
    { n: 3, tag: 'C', kind: 'link', name: 'Branches', of: '', x: 250, y: 40, w: 80, h: 24 },
  ];
  const subB = [
    { n: 1, tag: 'A', kind: 'link', name: 'Home', of: '', x: 60, y: 40, w: 60, h: 24 },
    { n: 0, kind: 'text', name: 'Library history since 1924.', of: '', x: 160, y: 120, w: 220, h: 30 },
  ];

  recordRelationalStep([], hubA, 'Find Saturday library hours.');
  assert.equal(relationalFacts({ job: 'Find Saturday library hours.', controls: hubA }).length, 0);

  recordRelationalStep([{ said: 'click link "About"', result: 'the page changed' }], subB, 'Find Saturday library hours.');
  assert.equal(detectStateCycle(subB).cycle, false);

  recordRelationalStep(
    [
      { said: 'click link "About"', result: 'the page changed' },
      { said: 'click link "Home"', result: 'the page changed' },
    ],
    hubA,
    'Find Saturday library hours.',
  );
  const cyc = detectStateCycle(hubA);
  assert.equal(cyc.cycle, true);
  assert.deepEqual(cyc.tried, ['About']);
  assert.deepEqual(cyc.unexplored.map((n) => n.name), ['Visit us', 'Branches']);
  const cycFacts = relationalFacts({ job: 'Find Saturday library hours.', controls: hubA });
  assert.ok(
    includesOnSameLine(cycFacts.join(' '), 'already tried "About"', 'unexplored options: B (link "Visit us"), C (link "Branches")'),
  );

  // 1-hop dirty-filter -> pending Apply button
  resetTargetMemory();
  const filterPage = [
    { n: 1, tag: 'A', kind: 'dropdown', name: 'Status', now: 'Unpaid', of: '', x: 100, y: 50, w: 100, h: 26 },
    { n: 2, tag: 'B', kind: 'button', name: 'Apply', now: 'not pressed yet since Status changed', of: '', x: 215, y: 50, w: 72, h: 26 },
  ];
  recordRelationalStep([{ said: 'click dropdown "Status"', result: 'the page changed' }], filterPage, 'Show unpaid first.');
  assert.ok(
    relationalFacts({ job: 'Show unpaid first.', controls: filterPage })
      .map((f) => f.text)
      .join(' ')
      .includes('Pending apply control after filter edit: B (button "Apply")'),
  );
});

test('multi-surface episodic graph preserves per-tab snapshots, SWITCHED_SURFACE edges, and cross-tab fact recall', () => {
  const graph = createEpisodicGraph();
  const calendarControls = [
    { n: 1, tag: 'A', kind: 'text field', name: 'Event Time', now: 'empty', of: '', x: 180, y: 120, w: 160, h: 28 },
    { n: 2, tag: 'B', kind: 'button', name: 'Save Event', now: '', of: '', x: 180, y: 180, w: 100, h: 32 },
  ];
  const googleControls = [
    { n: 0, kind: 'text', name: 'LA Christmas Parade — Dec 23, 12:00 PM', of: '', x: 240, y: 140, w: 320, h: 40 },
    { n: 1, tag: 'A', kind: 'link', name: 'Official Parade Route', of: '', x: 240, y: 200, w: 200, h: 24 },
  ];

  graph.observe(calendarControls, { surfaceId: 'tab:calendar', url: 'https://calendar.example/day' });
  graph.observe(googleControls, { surfaceId: 'tab:google', url: 'https://google.com/search?q=la+christmas+parade' });
  graph.observe(calendarControls, { surfaceId: 'tab:calendar', url: 'https://calendar.example/day' });

  assert.equal(graph.episodes().at(-1)?.edgeFromPrev, 'SWITCHED_SURFACE');
  assert.equal(graph.surface('tab:calendar')?.nodes.length, 2);
  assert.ok((graph.surface('tab:google')?.facts[0] ?? '').includes('Dec 23, 12:00 PM'));
  assert.equal(graph.stateStatus(calendarControls, 'tab:calendar').cycle, false, 'returning to tab:calendar must not trigger intra-tab cycle');

  const recalled = relationalFacts({
    job: { written: 'Put that time from the google tab on my calendar.', turnIntent: { references: [{ scope: 'prior_surface', anchorLabel: 'google' }] } },
    controls: calendarControls,
    graph,
    surfaceId: 'tab:calendar',
  });
  assert.ok(includesOnSameLine(recalled.map((f) => f.text).join(' '), 'Cross-surface recall (tab:google): ', 'Dec 23, 12:00 PM'));
});
