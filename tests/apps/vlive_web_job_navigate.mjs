// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { test } from 'node:test';

import { examples } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { earlyTellRedirect, hasNavLinks, navTargetIn, shouldAskWhere, stemEn, tokensOf } from '../../apps/vlive/web/tasks/job/navigate.mjs';
import { job } from '../../apps/vlive/web/tasks/job/task.mjs';

function list(...things) {
  let last = 0;
  return things.map(([kind, name, { n, ...more } = {}], index) => {
    const isUsed = n ?? (kind !== 'text' && kind !== 'scroll area');
    if (isUsed) last += 1;
    const known = isUsed ? { n: last, tag: String.fromCharCode(64 + last) } : { n: 0 };
    return { kind, name, now: '', value: '', of: '', place: '', x: 100, y: 40 * (index + 1), w: 50, h: 20, ...known, ...more };
  });
}

const tell = (words) => `Reading it.\n{"do": "tell", "text": "${words}"}`;
const click = (letter) => `Opening it.\n{"do": "click", "on": "${letter}"}`;
const DONE = 'Finished.\n{"do": "done"}';

test('navigateFirst detects unopened target links across 5-test-jobs patterns', () => {
  const cases = [
    ['请问一下，星期六晚上这家面馆门店详情里几点打烊呀？', list(['text', '番茄牛腩面 ¥28'], ['link', '首页', { now: 'marked' }], ['link', '门店详情'], ['button', '加入购物车']), '门店详情'],
    ['What are the opening hours of the Hilltop Branch? Read me the whole week.', list(['text', 'Welcome to City Library. Story hour is Tuesday at 10am.'], ['link', 'Catalogue'], ['link', 'Hilltop Branch'], ['link', 'Riverside Branch']), 'Hilltop Branch'],
    ['Find the moth orchid and read me the care note about watering, the whole paragraph.', list(['text', 'Spring sale on indoor plants!'], ['link', 'Moth Orchid'], ['link', 'Lavender']), 'Moth Orchid'],
    ['Read me the list of what I have to bring to the pottery course.', list(['text', 'Spring courses open now.'], ['link', 'Pottery'], ['link', 'Yoga']), 'Pottery'],
    ['When is the reading room open? It must be somewhere on the visit page. Just read me the opening hours.', list(['text', 'News: New glacier exhibit opens Friday.'], ['link', 'Articles'], ['link', 'Visit']), 'Visit'],
    ['Have a look at Cedar Lodge for me. They have a notice about the pool, read it word for word.', list(['text', 'Cedar Lodge — Cozy retreat.'], ['link', 'Cedar Lodge'], ['link', 'Harbor House']), 'Cedar Lodge'],
    ['麻烦你清一下回收站，里面一个不留。', list(['link', '下载', { now: 'marked' }], ['link', '文档'], ['link', '回收站'], ['button', '删除']), '回收站'],
    ['Read out the list of books for the reading groups on Saturday.', list(['text', 'Library home page'], ['link', 'Catalogue'], ['link', 'Reading groups']), 'Reading groups'],
  ];
  for (const [text, controls, expected] of cases) {
    assert.equal(navTargetIn(text, controls, [])?.name ?? null, expected, text);
  }
});

test('stemEn, IDF scent weighting, and duplicate-link tie deduplication work cleanly', () => {
  assert.equal(stemEn('Pottery'), 'pottery');
  assert.equal(stemEn('Library'), 'library');
  assert.equal(stemEn('Branches'), 'branches');
  assert.ok(tokensOf('Pottery classes').has('pottery'));

  // Exact normalized token match without English stemming wordlists.
  assert.equal(navTargetIn('Sign up for pottery classes.', list(['link', 'Home'], ['link', 'Pottery'], ['link', 'Yoga']), [])?.name, 'Pottery');
  assert.equal(navTargetIn('Check branches hours.', list(['link', 'Home'], ['link', 'Branches'], ['link', 'Catalogue']), [])?.name, 'Branches');

  // Duplicate destination links (top nav + hero card both named "Hilltop Branch") must NOT tie-break to null!
  const dupNav = list(['link', 'Home', { now: 'marked' }], ['link', 'Hilltop Branch'], ['link', 'Riverside Branch'], ['link', 'Hilltop Branch']);
  assert.equal(navTargetIn('Check hours at Hilltop.', dupNav, [])?.name, 'Hilltop Branch');

  // Truly ambiguous equal-score links with different labels still abstain honestly (null).
  const realTie = list(['link', 'North Branch'], ['link', 'South Branch']);
  assert.equal(navTargetIn('Check the branch hours.', realTie, []), null);

  // IDF scent: rare token "Hilltop" (df=1) outranks generic shared token "Branch" (df=5).
  const manyBranches = list(['link', 'All Branches'], ['link', 'Oak Branch'], ['link', 'Pine Branch'], ['link', 'Hilltop Branch'], ['link', 'River Branch']);
  assert.equal(navTargetIn('Go to the Hilltop branch page.', manyBranches, [])?.name, 'Hilltop Branch');
});

test('navigateFirst stays quiet when already on the target page (English and Chinese)', () => {
  const cases = [
    ['做这道红烧肉，火调小了之后得炖多长时间啊？', list(['text', '红烧肉做法：五花肉切块焯水，炒糖色后加水没过肉面，大火烧开后转小火慢炖45分钟，最后大火收汁即可。'], ['link', '红烧肉'], ['link', '首页'])],
    ['What are the opening hours of the Hilltop Branch? Read me the whole week.', list(['text', 'Hilltop Branch Opening Hours: Mon-Fri 9:00 AM - 6:00 PM, Sat 10:00 AM - 4:00 PM.'], ['link', 'Hilltop Branch', { now: 'marked' }], ['link', 'Branches'])],
    ['Find the moth orchid and read me the care note about watering.', list(['text', 'Moth Orchid Care Guide — Watering: Soak the bark lightly once a week when roots look silvery.'], ['link', 'All Plants'], ['link', 'Moth Orchid', { now: 'marked' }])],
    ['停车场维修的那条公告，把正文念给我听。', list(['text', '停车场维修公告：本周六早八点至下午五点东区车位暂停使用，请停至西区。'], ['link', '公告', { now: 'marked' }], ['link', '首页'])],
    ['Enter Ann and click Submit.', list(['text field', 'Name'], ['button', 'Submit'], ['link', 'Help'])],
  ];
  for (const [text, controls] of cases) {
    assert.equal(navTargetIn(text, controls, []), null, text);
  }
});

test('earlyTellRedirect catches start-page blurbs even when they contain an unrelated time', () => {
  const controls = list(['text', 'Story hour is Tuesday at 10am.'], ['link', 'Hilltop Branch'], ['link', 'Riverside Branch']);
  const hit = earlyTellRedirect('What are the opening hours of the Hilltop Branch? Read me the whole week.', controls, [], 'Story hour is Tuesday at 10am.');
  assert.equal(hit?.target.name, 'Hilltop Branch');
});

test('navigateFirst adds a multi-page worked example only on pages with nav links', () => {
  const navPage = list(['link', 'Home'], ['link', 'Branches']);
  const formOnly = list(['text field', 'Name'], ['button', 'Submit']);
  assert.equal(hasNavLinks(navPage), true);
  assert.equal(hasNavLinks(formOnly), false);
  const withNav = examples({ letters: true, whole: true, inall: true, count: true, navigateFirst: true }, [], navPage);
  const withoutNav = examples({ letters: true, whole: true, inall: true, count: true, navigateFirst: true }, [], formOnly);
  assert.ok(withNav.includes('Oak Branch'));
  assert.ok(!withoutNav.includes('Oak Branch'));
  assert.equal(navTargetIn('Press Reload and read me what Nadia Brook wrote.', list(['text field', 'Name'], ['button', 'Reload']), []), null);
});

test('navigateFirst hints the target link on step 0 and holds premature start-page tell once', async () => {
  const home = list(['text', 'Welcome to City Library. Story hour is Tuesday at 10am.'], ['link', 'Catalogue'], ['link', 'Hilltop Branch']);
  const branch = list(['text', 'Hilltop Branch: Mon-Fri 9 AM to 6 PM, Sat 10 AM to 4 PM, Sun closed.'], ['link', 'Hilltop Branch', { now: 'marked' }]);
  const asked = [];
  const took = [];
  const notes = [];
  let pageAt = 0;
  const queue = [tell('Story hour is Tuesday at 10am.'), click('B'), tell('Hilltop Branch: Mon-Fri 9 AM to 6 PM, Sat 10 AM to 4 PM, Sun closed.')];
  const screen = {
    controls: [],
    heard() {},
    async look() {
      screen.controls = pageAt === 0 ? home : branch;
    },
    shown: () => 'data:image/png;base64,AAA',
    async take(step) {
      took.push(step);
      pageAt += 1;
      return { result: 'the page changed', over: false };
    },
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, navigateFirst: true } },
    recorded: () => [],
    send() {},
    note(kind, fields) {
      notes.push({ kind, ...fields });
    },
    end: assert.fail,
    async ask(parts) {
      asked.push(parts);
      return queue.shift() ?? DONE;
    },
  });
  await agent.typed('What are the opening hours of the Hilltop Branch? Read me the whole week.');
  assert.ok(asked[0].after.at(-1).text.includes('B. link "Hilltop Branch" matches the job'));
  assert.equal(took.length, 1);
  assert.equal(took[0].on, 2);
  assert.ok((notes.findLast((n) => n.kind === 'waiting')?.ending ?? '').includes('Mon-Fri 9 AM to 6 PM'));
});

test('navHintFor survives step-0 scrolls and earlyTellRedirect does not trigger isLost stuck abort', async () => {
  const home = list(
    ['scroll area', '', { now: 'more below (dy 300)' }],
    ['text', 'Welcome to City Library. Story hour is Tuesday at 10am.'],
    ['link', 'Catalogue'],
    ['link', 'Visit us'],
  );
  const visit = list(['text', 'Hilltop Branch: Mon-Fri 9 AM to 6 PM, Sat 10 AM to 4 PM.'], ['link', 'Visit us', { now: 'marked' }]);
  const asked = [];
  const took = [];
  const notes = [];
  let opened = false;
  let scrolls = 0;
  const scroll = 'Looking down.\n{"do": "scroll", "dy": 300}';
  const queue = [scroll, scroll, scroll, tell('Story hour is Tuesday at 10am.'), click('B'), tell('Hilltop Branch: Mon-Fri 9 AM to 6 PM, Sat 10 AM to 4 PM.')];
  const screen = {
    controls: home,
    heard() {},
    async look() {
      screen.controls = opened ? visit : home;
    },
    shown: () => 'data:image/png;base64,AAA',
    async take(step) {
      took.push(step);
      if (step.do === 'click') {
        opened = true;
        return { result: 'the page changed', over: false };
      }
      scrolls += 1;
      return { result: scrolls === 1 ? 'the page changed: scrolled down' : 'nothing changed, the end is reached', over: false };
    },
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, navigateFirst: true } },
    recorded: () => [],
    send() {},
    note(kind, fields) {
      notes.push({ kind, ...fields });
    },
    end: assert.fail,
    async ask(parts) {
      asked.push(parts);
      return queue.shift() ?? DONE;
    },
  });
  await agent.typed('What are the opening hours on the visit page? Read me the whole week.');
  assert.ok(asked[1].after.at(-1).text.includes('B. link "Visit us" matches the job'), 'hint survives after step-0 scroll');
  assert.equal(took.some((s) => s.do === 'click' && s.on === 2), true, 'agent gets a turn to click Visit us instead of aborting as stuck');
  assert.ok((notes.findLast((n) => n.kind === 'waiting')?.ending ?? '').includes('Mon-Fri 9 AM to 6 PM'));
});

test('shouldAskWhere skips extra askWhere call when target is already open or deterministically hinted, and passes screenshot when needed', async () => {
  const onTarget = list(['text', 'Hilltop Branch Opening Hours: Mon-Fri 9 AM - 6 PM.'], ['link', 'Hilltop Branch', { now: 'marked' }], ['link', 'Branches']);
  assert.equal(shouldAskWhere('What are the opening hours of the Hilltop Branch?', onTarget, []), false);

  const ambiguous = list(['text', 'Welcome home.'], ['link', 'About us'], ['link', 'Services']);
  assert.equal(shouldAskWhere('Where do I find the refund policy?', ambiguous, []), true);

  const asked = [];
  const screen = {
    controls: ambiguous,
    heard() {},
    async look() {},
    shown: () => 'data:image/png;base64,SHOT',
    async take() {
      return { result: 'the page changed', over: false };
    },
  };
  const agent = new Agent({
    screen,
    task: { ...job, fixes: { ...job.fixes, careful: true, navigateFirst: true } },
    recorded: () => [],
    send() {},
    note() {},
    end: assert.fail,
    async ask(parts) {
      asked.push(parts);
      return asked.length === 1 ? 'Services.\n{"page": "B"}' : DONE;
    },
  });
  await agent.typed('Where do I find the refund policy?');
  assert.equal(asked[0].before.some((p) => p.type === 'image_url'), true);
});
