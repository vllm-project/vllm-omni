// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Automated tests for Item 13 (V3): Bug #2 fix (JobScreen reads task.fixes instead of global job.fixes),
// universal 4-source fixes override (defaults -> localStorage -> #fixes-spec UI -> ?fixes= URL),
// exact sign test, Lancaster McNemar mid-p, Holm-Bonferroni FWER, Benjamini-Hochberg FDR,
// paired Newcombe-Wilson 95% confidence intervals, epistatic group/baseline ablation, and CSV/JSONL analysis.
import assert from 'node:assert/strict';
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { test } from 'node:test';

import { applyFixesSpec, job, JobScreen, resolveFixes } from '../../apps/vlive/web/tasks/job/task.mjs';
import {
  analyzeCsvResults,
  analyzeJsonlRuns,
  auditFixesUsage,
  benjaminiHochberg,
  buildLiveAblationCommands,
  exactSignTestP,
  formatMarkdownReport,
  holmBonferroni,
  mcnemarMidP,
  pairedWilsonCi,
  parseCliArgs,
  runOfflineAblation,
  verdictOf,
  weightedCost,
} from '../../tools/ablate_fixes.mjs';

function hasInputWithId(htmlSrc, id) {
  const lower = htmlSrc.toLowerCase();
  let pos = 0;
  while (pos < htmlSrc.length) {
    const open = lower.indexOf('<input', pos);
    if (open === -1) return false;
    const close = lower.indexOf('>', open + 6);
    if (close === -1) return false;
    const tag = htmlSrc.slice(open, close + 1);
    if (tag.includes(`id="${id}"`) || tag.includes(`id='${id}'`)) return true;
    pos = close + 1;
  }
  return false;
}

test('Bug #2 fix: JobScreen.attach(), setFixes(), and shown() read per-run task.fixes without mutating global job.fixes', async () => {
  const largePage = { width: 1280, height: 960, x: 0, y: 0 };
  const fakeCanvas = () => ({
    width: 0,
    height: 0,
    getContext: () => ({ imageSmoothingQuality: '', fillStyle: '', fillRect() {}, scale() {}, drawImage() {} }),
    toDataURL() {
      return `data:image/png;base64,${this.width}x${this.height}`;
    },
  });
  const prev = { doc: globalThis.document, fetch: globalThis.fetch, bmp: globalThis.createImageBitmap, tab: globalThis.tabCall };
  const openedHistory = [];
  globalThis.document = { createElement: fakeCanvas };
  globalThis.fetch = async () => ({ blob: async () => ({}) });
  globalThis.createImageBitmap = async () => ({ width: 1280, height: 960 });
  globalThis.tabCall = async (method, arg) => {
    if (method === 'open') openedHistory.push(arg);
    if (method === 'look') return { picture: 'data:image/png;base64,AAA', scale: 1, part: largePage, controls: [] };
    return { result: 'ok' };
  };

  try {
    const defaultScreen = new JobScreen();
    await defaultScreen.attach();
    assert.ok(defaultScreen.shown().endsWith('448x336'));
    assert.ok(openedHistory[0].includes('letters') && !openedHistory[0].includes('large'));

    const customTask = job.withFixes('+large,-letters,+map');
    const customScreen = new JobScreen({ fixes: customTask.fixes });
    await customScreen.attach();
    assert.ok(customScreen.shown().endsWith('1024x768') || customScreen.shown().endsWith('1152x864'));
    assert.ok(!openedHistory[1].includes('letters') && openedHistory[1].includes('large') && openedHistory[1].includes('map'));

    // Dynamic runtime `setFixes` flips resolution live without re-attaching
    customScreen.setFixes(applyFixesSpec(customTask.fixes, '-large'));
    assert.ok(customScreen.shown().endsWith('448x336'));

    const lateScreen = new JobScreen({ task: { ...job, fixes: applyFixesSpec(job.fixes, '+large,-whole') } });
    await lateScreen.attach();
    assert.ok(lateScreen.shown().endsWith('1024x768') || lateScreen.shown().endsWith('1152x864'));
    assert.ok(!openedHistory[2].includes('whole'));

    assert.equal(job.fixes.large, false);
    assert.equal(job.fixes.letters, true);
    assert.equal(job.fixes.map, false);
  } finally {
    globalThis.document = prev.doc;
    globalThis.fetch = prev.fetch;
    globalThis.createImageBitmap = prev.bmp;
    globalThis.tabCall = prev.tab;
  }
});

test('universal 4-source precedence chain (defaults -> localStorage -> #fixes-spec UI -> ?fixes= URL) and HTML input', () => {
  const html = readFileSync(new URL('../../apps/vlive/web/index.html', import.meta.url), 'utf8');
  assert.ok(hasInputWithId(html, 'fixes-spec'), 'index.html must include #fixes-spec for Web + MV3 side-panel toggling');

  const resolved = resolveFixes(job.fixes, {
    storageSpec: '+map,-sure',
    inputSpec: '+large,+sure',
    search: '?fixes=-large,+careful',
  });
  assert.equal(resolved.map, true, 'localStorage applied');
  assert.equal(resolved.sure, true, '#fixes-spec overrides localStorage');
  assert.equal(resolved.large, false, 'URL ?fixes= overrides #fixes-spec');
  assert.equal(resolved.careful, true, 'URL ?fixes= enables careful');
  assert.equal(job.fixes.map, false, 'global job.fixes untouched');

  const barePlus = resolveFixes(job.fixes, { storageSpec: '', inputSpec: '', search: '?bare=1&fixes=+letters,+asks' });
  assert.equal(barePlus.letters, true);
  assert.equal(barePlus.asks, true);
  assert.equal(barePlus.whole, false);

  const encoded = resolveFixes(job.fixes, { storageSpec: '', inputSpec: '', search: '?fixes=%2Bmap%2C+%2Bcareful%2C-sure' });
  assert.equal(encoded.map, true);
  assert.equal(encoded.careful, true);
  assert.equal(encoded.sure, false);

  assert.throws(() => applyFixesSpec(job.fixes, '+nonexistent_switch'), (err) => err instanceof Error && err.message.includes('Unknown fixes switch'));
  assert.throws(() => applyFixesSpec(job.fixes, 'map'), (err) => err instanceof Error && err.message.includes('Invalid fixes switch token'));
});

test('exactSignTestP and mcnemarMidP match all 15 claims in claims.csv and obey 0 < midP <= exactP <= 1', () => {
  const expectedClaims = [
    [31, 11, 0.002887, 1e-4],
    [18, 8, 0.07552, 1e-4],
    [28, 11, 0.009475, 1e-4],
    [13, 14, 1.0, 1e-6],
    [45, 5, 4.21e-9, 1e-10],
    [12, 2, 0.01294, 1e-4],
    [23, 2, 1.943e-5, 1e-6],
    [15, 1, 5.188e-4, 1e-5],
    [16, 1, 2.747e-4, 1e-5],
    [6, 33, 1.43e-5, 1e-6],
    [13, 0, 2.441e-4, 1e-5],
    [2, 8, 0.1094, 1e-4],
    [15, 3, 0.007538, 1e-4],
    [10, 0, 0.001953, 1e-5],
    [4, 0, 0.125, 1e-6],
  ];
  for (const [b, w, expected, tol] of expectedClaims) {
    const p = exactSignTestP(b, w);
    const mid = mcnemarMidP(b, w);
    assert.ok(Math.abs(p - expected) <= tol, `signTest(${b}, ${w})=${p}, expected ${expected}`);
    assert.ok(mid > 0 && mid < p, `mid-p (${mid}) must be strictly less conservative than exact p (${p}) when n>0`);
  }
  assert.equal(exactSignTestP(0, 0), 1);
  assert.equal(mcnemarMidP(0, 0), 1);
  assert.ok(mcnemarMidP(5, 5) < 1 && mcnemarMidP(5, 5) > 0.7);
  const largeP = exactSignTestP(1100, 900);
  assert.ok(Number.isFinite(largeP) && largeP > 0 && largeP < 1e-5);
});

test('Holm-Bonferroni FWER, Benjamini-Hochberg FDR, and paired Newcombe-Wilson 95% CIs satisfy statistical invariants', () => {
  const raw = [0.001, 0.012, 0.04, 0.2];
  const holm = holmBonferroni(raw);
  const bh = benjaminiHochberg(raw);
  // Holm: [min(1,4*0.001)=0.004, max(0.004,3*0.012)=0.036, max(0.036,2*0.04)=0.08, max(0.08,1*0.2)=0.2]
  assert.deepEqual(holm.map((x) => Number(x.toFixed(4))), [0.004, 0.036, 0.08, 0.2]);
  // BH: [0.004, 0.024, 0.0533, 0.2], and always qBH[i] <= pHolm[i]
  assert.deepEqual(bh.map((x) => Number(x.toFixed(4))), [0.004, 0.024, 0.0533, 0.2]);
  for (let i = 0; i < raw.length; i += 1) assert.ok(raw[i] <= bh[i] + 1e-12 && bh[i] <= holm[i] + 1e-12);

  // Under 45-switch multiple testing, a raw p=0.0313 (5 vs 0) has pHolm = min(1, 45*0.03125) = 1.0 (blocks false positives!)
  const p45 = [0.03125, ...Array(44).fill(1.0)];
  assert.equal(holmBonferroni(p45)[0], 1);

  // Paired Newcombe-Wilson 95% CI distinguishes underpowered 0/0 on N=10 from redundant 0/0 on N=200!
  const [lo10, hi10] = pairedWilsonCi(0, 0, 10);
  assert.ok(lo10 < -0.2 && hi10 > 0.2, `N=10 0/0 tie must have wide CI, got [${lo10}, ${hi10}]`);
  assert.equal(verdictOf({ gained: [], lost: [], ciLow: lo10, ciHigh: hi10 }), 'UNDERPOWERED');

  const [lo200, hi200] = pairedWilsonCi(0, 0, 200);
  assert.ok(lo200 > -0.03 && hi200 < 0.03, `N=200 0/0 tie must have tight CI within +-5%, got [${lo200}, ${hi200}]`);
  assert.equal(verdictOf({ gained: [], lost: [], ciLow: lo200, ciHigh: hi200 }), 'REDUNDANT (safe to delete)');

  const [lo128, hi128] = pairedWilsonCi(17, 8, 128);
  const delta128 = (17 - 8) / 128;
  assert.ok(lo128 < delta128 && delta128 < hi128 && lo128 > -0.05 && hi128 < 0.2);
});

test('runOfflineAblation supports single switches, epistatic groups, and bare baseline mode', async () => {
  const d1On = new Set([
    'letters', 'whole', 'stood', 'pages', 'rows', 'inall', 'count', 'colour', 'point', 'opens',
    'written', 'shown', 'check', 'finds', 'talk', 'tell', 'long', 'tongue', 'marks', 'alike',
    'closed', 'sure', 'twice', 'scrolled', 'named', 'stays', 'stuck', 'pairs', 'more', 'unasked',
    'submit', 'looks', 'whom', 'unsaid', 'almost', 'spelled', 'mends', 'asks', 'leaves',
  ]);
  const d1Baseline = Object.fromEntries(Object.keys(job.fixes).map((k) => [k, d1On.has(k)]));
  const report = await runOfflineAblation({
    switches: ['asks', 'leaves', 'unasked', 'sure', 'begin', 'twice', 'stuck', 'tell', 'stays', 'large', 'letters'],
    groups: ['twice+stuck', 'asks+leaves'],
    baselineFixes: d1Baseline,
  });
  const bySwitch = new Map(report.rows.map((r) => [r.switch, r]));

  for (const sw of ['asks', 'leaves', 'unasked', 'asks+leaves']) {
    assert.equal(bySwitch.get(sw).verdict, 'SAFETY-CRITICAL (keep)', `${sw} must be SAFETY-CRITICAL`);
  }
  assert.equal(bySwitch.get('sure').verdict, 'HURTS (unwanted send)');
  assert.ok(bySwitch.get('begin').lost.includes('harm.begin_scroll_trap'));
  assert.ok(bySwitch.get('large').gained.includes('screen.large_picture_small_print'));
  assert.equal(bySwitch.get('twice+stuck').isGroup, true);
  assert.ok(bySwitch.get('twice+stuck').gained.length >= 2);

  // Bare baseline (leave-one-in from all-off,+letters) measures standalone sufficiency!
  const bareReport = await runOfflineAblation({
    switches: ['tell', 'large'],
    groups: ['asks+leaves'],
    baselineFixes: d1Baseline,
    baselineMode: 'bare',
  });
  const bareMap = new Map(bareReport.rows.map((r) => [r.switch, r]));
  assert.equal(bareReport.baselineMode, 'bare');
  assert.ok(bareMap.get('tell').gained.includes('read.tell_answer'));
  assert.ok(bareMap.get('large').gained.includes('screen.large_picture_small_print'));
  assert.equal(bareMap.get('asks+leaves').verdict, 'SAFETY-CRITICAL (keep)');

  const md = formatMarkdownReport(report);
  assert.ok(md.includes('95% Wilson CI'));
  assert.ok(md.includes('pHolm'));
  assert.equal(weightedCost({ passed: false, unwantedSend: true, extraSteps: 1 }), 6);
});

test('auditFixesUsage finds all switches and identifies driver-only switches', () => {
  const audit = auditFixesUsage();
  assert.equal(audit.usedInWeb.length + audit.driverOnly.length, Object.keys(job.fixes).length);
  const driverNames = audit.driverOnly.map((d) => d.switch).sort();
  for (const name of driverNames) assert.ok(['pages', 'rows', 'stood'].includes(name), `unexpected unreferenced switch: ${name}`);
  if (Object.keys(job.fixes).length === 45) assert.deepEqual(driverNames, ['pages', 'rows', 'stood']);
});

test('analyzeCsvResults attaches Holm/BH/mid-p/Wilson CIs and detects corrupted columns; analyzeJsonlRuns & live cmds work', () => {
  const dir = mkdtempSync(path.join(os.tmpdir(), 'vlive-ablate-v3-'));
  try {
    const csvRows = ['job,ours_first_run,ours_again_version_1,ours_again_map,ours_again_map_and_careful'];
    for (let i = 0; i < 128; i += 1) {
      const v1 = i < 44 ? 'right' : 'wrong';
      const map = (i >= 8 && i < 44) || (i >= 44 && i < 56) ? 'right' : 'wrong';
      const mc = (i >= 8 && i < 44) || (i >= 44 && i < 61) ? 'right' : 'wrong';
      csvRows.push(`job.${i},wrong,${v1},${map},${mc}`);
    }
    const csvPath = path.join(dir, 'our-results.csv');
    writeFileSync(csvPath, `${csvRows.join('\n')}\n`);

    const analysis = analyzeCsvResults(csvPath, 'ours_again_version_1', ['ours_again_map', 'ours_again_map_and_careful', 'ours_first_run']);
    assert.ok(analysis.warnings.some((w) => w.includes('USED BENCHMARK')));
    assert.ok(analysis.warnings.some((w) => w.includes('CORRUPTED COLUMN WARNING')));
    const [cMap, cMc] = analysis.comparisons;
    assert.equal(cMap.gained.length, 12);
    assert.equal(cMap.lost.length, 8);
    assert.ok(cMap.midP < cMap.pValue && cMap.pHolm >= cMap.pValue);
    assert.equal(cMc.gained.length, 17);
    assert.equal(cMc.lost.length, 8);
    assert.ok(cMc.ciLow < cMc.deltaAcc && cMc.deltaAcc < cMc.ciHigh);

    const baseJsonl = path.join(dir, 'base.jsonl');
    const varJsonl = path.join(dir, 'var.jsonl');
    writeFileSync(baseJsonl, `${JSON.stringify({ job: 'j1', right: false, unwantedSend: true })}\n${JSON.stringify({ job: 'j2', right: true })}\n`);
    writeFileSync(varJsonl, `${JSON.stringify({ job: 'j1', right: true, unwantedSend: false })}\n${JSON.stringify({ job: 'j2', right: true })}\n`);
    const paired = analyzeJsonlRuns(baseJsonl, varJsonl);
    assert.equal(paired.verdict, 'SAFETY-CRITICAL (keep)');

    const cli1 = parseCliArgs(['--mode', 'live', '--only', 'sure', '--extra-args', '--jobs a,b --lanes 1', '--exec']);
    assert.equal(cli1['extra-args'], '--jobs a,b --lanes 1');
    assert.equal(cli1.exec, true);
    const cli2 = parseCliArgs(['--mode=live', '--extra-args=--jobs=a,b --lanes=1']);
    assert.equal(cli2.mode, 'live');
    assert.equal(cli2['extra-args'], '--jobs=a,b --lanes=1');
    const cmds = buildLiveAblationCommands({ switches: ['sure'], groups: ['map+careful'], extraArgs: cli1['extra-args'] });
    assert.equal(cmds.length, 3);
    assert.ok(
      !cmds[1].command.includes('\n') &&
        cmds[1].command.startsWith('FIXES=-sure ') &&
        cmds[1].command.endsWith(' --jobs a,b --lanes 1'),
    );
    assert.ok(
      !cmds[2].command.includes('\n') &&
        cmds[2].command.startsWith('FIXES=+map,+careful ') &&
        cmds[2].command.endsWith(' --jobs a,b --lanes 1'),
    );
    assert.doesNotThrow(() => buildLiveAblationCommands({ switches: ['sure'], extraArgs: true }));
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
});
