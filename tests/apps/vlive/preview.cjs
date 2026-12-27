// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
const { readFileSync } = require('node:fs');
const { spawn } = require('node:child_process');

async function run() {
  const [document, webRoot] = process.argv.slice(2);
  assert.ok(document && webRoot);
  const browser = await chromium.launch();
  const server = spawn(process.env.PYTHON || 'python3',
    ['-m', 'apps.vlive.desktop.macos.preview', document, '--web-root', webRoot],
    { stdio: ['ignore', 'pipe', 'inherit'] });
  const timeout = setTimeout(() => server.kill(), 20000);
  try {
    const url = await new Promise((resolve, reject) => {
      server.once('error', reject);
      server.once('exit', code => reject(new Error('Preview exited ' + code)));
      server.stdout.once('data', data => resolve(data.toString().trim()));
    });
    const page = await browser.newPage();
    await page.goto(url);
    await page.selectOption('#task', 'job');
    // Only the experimental desktop Web branch implements PCM and video.
    let audio = null;
    if (process.env.VLIVE_TEST_MEDIA === '1') {
      const wave = readFileSync('tests/assets/minicpmo_4_5/response_required_16k.wav');
      assert.equal(wave.readUInt32LE(24), 16000);
      const start = wave.indexOf('data') + 8;
      audio = wave.subarray(start, start + 4 * 32000).toString('base64');
      await page.selectOption('#task', 'video');
    }
    const result = await page.evaluate(async (encoded) => {
      const { JobScreen, job } = await import('./tasks/job/task.mjs');
      const screen = new JobScreen();
      await screen.attach();
      const field = screen.controls[0];
      let testedVideo = false;
      if (encoded !== null) {
        if (!screen.planSource) throw Error('missing media plan source');
        const agent = new job.loop.Agent({ screen, task: job });
        const old = screen.planSource;
        await agent.interrupt();
        await screen.look();
        if (screen.planSource.binding.task_revision !== old.binding.task_revision + 1) throw Error('missing interruption');
        const { VideoUnits } = await import('./tasks/job/video.mjs');
        const units = new VideoUnits(1000);
        const pcm = Uint8Array.from(atob(encoded), c => c.charCodeAt(0));
        const revision = screen.planSource.binding.task_revision;
        const image = screen.shown();
        const boundaries = [];
        for (let offset = 0; offset < pcm.length; offset += 1024) {
          const chunk = pcm.subarray(offset, offset + 1024);
          agent.hearPcm(chunk.slice().buffer);
          const frame = units.append(chunk.length / 2, image);
          if (!frame) continue;
          const bitmap = await createImageBitmap(await (await fetch('data:image/png;base64,' + frame)).blob());
          if (!bitmap.width || !bitmap.height) throw Error('invalid frame');
          bitmap.close();
          boundaries.push(offset / 1024 + 1);
        }
        if (screen.planSource) throw Error('speech did not invalidate the pending source');
        await screen.look();
        if (screen.planSource.binding.task_revision !== revision + 1) throw Error('local interruption did not reach Mac');
        agent.stop();
        if (String(boundaries) !== '32,63,94,125') throw Error('incorrect frame boundaries: ' + boundaries);
        testedVideo = true;
      } else {
        const revision = screen.source?.taskRevision;
        if (!Number.isInteger(revision)) throw Error('missing desktop source revision');
        await screen.interrupt();
        await screen.look();
        if (screen.source?.taskRevision !== revision + 1) throw Error('missing desktop interruption');
        // Correct an active turn while the first planner response is pending.
        const started = Promise.withResolvers();
        const corrected = Promise.withResolvers();
        let replacing = false;
        const initial = Promise.withResolvers();
        const answer = Promise.withResolvers();
        const agent = new job.loop.Agent({
          screen, task: { ...job, fixes: { ...job.fixes, talk: false } },
          recorded: () => [], send() {}, note() {}, end() {},
          ask: () => {
            if (replacing) {
              corrected.resolve();
              return answer.promise;
            }
            started.resolve();
            return initial.promise;
          },
        });
        try {
          const first = agent.typed('Type Rome into Document.');
          await Promise.race([started.promise, first.then(() => { throw Error('planner never started'); })]);
          const pending = screen.source.taskRevision;
          replacing = true;
          const correction = agent.typed('No, type Paris instead.');
          initial.resolve('');
          await Promise.race([corrected.promise, correction.then(() => { throw Error('correction never started'); })]);
          if (screen.source?.taskRevision !== pending + 1) throw Error('missing agent interruption');
          agent.stop();
          answer.resolve('');
          await Promise.all([first, correction]);
        } finally {
          initial.resolve('');
          answer.resolve('');
          agent.stop();
        }
      }
      const source = testedVideo ? screen.planSource : screen.source;
      const reply = await screen.take({ do: 'type', on: field.n, text: 'Rome' }, source);
      await screen.look();
      const seen = screen.shown().startsWith('data:image/');
      await globalThis.tabCall('close');
      return { testedVideo, seen, field: field.name, result: reply.result };
    }, audio);
    assert.deepEqual(result, { testedVideo: audio !== null, seen: true, field: 'Document', result: 'nothing was done: read-only session' });
    console.log(result);
  } finally {
    clearTimeout(timeout);
    server.kill();
    await browser.close();
  }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
