// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { moments } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';
import { isShortRequest } from '../../apps/vlive/web/tasks/job/tell.mjs';

function capturePrompts(answers, extraFixes = {}) {
  const prompts = [];
  let index = 0;
  const controls = [
    { n: 1, tag: 'A', kind: 'field', name: 'Search', of: '', value: '', now: '', id: 1, x: 1, y: 1, w: 80, h: 20 },
    { n: 2, tag: 'B', kind: 'link', name: 'Menu', of: '', value: '', now: '', id: 2, x: 1, y: 30, w: 60, h: 20 },
  ];
  const screen = {
    controls,
    cells: [],
    heard() {},
    look: async () => controls,
    shown: () => 'pic',
    take: async () => ({ over: false, result: 'the page changed' }),
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, ...extraFixes } },
    send() {},
    recorded: () => ['sound'],
    end() {},
    note() {},
    ask: async (parts) => {
      const text = (parts.after ?? parts.before)?.at(-1)?.text ?? '';
      if (text.endsWith('What is the next step?')) prompts.push(text.split('\n')[0]);
      return answers[index++] ?? '{"do": "done"}';
    },
  });
  return { agent, prompts };
}

test('isShortRequest matches short unpunctuated noun-phrase requests across languages', () => {
  for (const phrase of [
    'The menu',
    'Drafts',
    "Women's shoes",
    'La carte',
    'Los borradores',
    'Modalità scura',
    'Öffnungszeiten bitte',
    '菜单，谢谢',
    '草稿箱',
  ]) {
    assert.equal(isShortRequest(phrase, phrase), true, `expected short request: ${phrase}`);
  }
});

test('isShortRequest excludes questions, imperative commands (including CJK), negations, and passive instructions', () => {
  for (const full of [
    'How much is the shortest trip?',
    'Wann macht die Bücherei am Samstag auf?',
    'No quiero recibir más el boletín.',
    'Zeig nur die blauen Schuhe in Größe vierzig.',
    'Check the first radio button and enter the number sixteen into the third text box.',
    'The mail by Barby should be forwarded to Neille.',
    'Go.',
    '打开菜单。',
    '清空购物车。',
    '切换到深色模式。',
    '刷新页面。',
    '退出登录。',
  ]) {
    assert.equal(isShortRequest(full, full), false, `expected full/question job: ${full}`);
  }
});

test('HEARD_SHORT sanitizes nested double quotes inside spoken transcripts', () => {
  assert.equal(
    moments.HEARD_SHORT('The "Menu" tab, please.'),
    'what the person asks for in the recording: "The \'Menu\' tab, please." (a name may be spelled differently)',
  );
  assert.equal(
    moments.HEARD_SHORT('La sección "Borradores"', 'The "Drafts" section'),
    'what the person asks for in the recording: "La sección \'Borradores\'" (in English: "The \'Drafts\' section"; a name may be spelled differently)',
  );
});

test('shortRequest uses "asks for" phrasing on step 0 for short spoken requests, then reverts on step 1', async () => {
  const { agent, prompts } = capturePrompts(
    ['La carte', 'The menu', '{"do": "click", "on": "B"}', '{"do": "done"}', '{"do": "done"}'],
    { sure: false, empty: false, pairs: false },
  );
  await agent.said(false);
  assert.equal(prompts.length, 2);
  assert.equal(
    prompts[0],
    'The job: what the person asks for in the recording: "La carte" (in English: "The menu"; a name may be spelled differently)',
  );
  assert.ok(prompts[1].startsWith('The job: what the person says in the recording. Written down from it'));
});

test('shortRequest never triggers on questions like tell.buy-ticket.4 and respects switch off', async () => {
  const q = capturePrompts(['How much is the shortest trip?', '{"do": "tell", "text": "Menu"}'], { tongue: false, sure: false, empty: false, pairs: false });
  await q.agent.said(false);
  assert.equal(q.prompts.length, 1);
  assert.ok(q.prompts[0].startsWith('The job: what the person says in the recording. Written down from it'));

  const off = capturePrompts(['The menu, please.', '{"do": "click", "on": "B"}', '{"do": "done"}'], { shortRequest: false, tongue: false, sure: false, empty: false, pairs: false });
  await off.agent.said(false);
  assert.ok(
    off.prompts[0].startsWith(
      'The job: what the person says in the recording. Written down from it, where a name may be spelled differently: The menu, please.',
    ),
  );
});
