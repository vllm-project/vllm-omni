// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const { chromium } = require('playwright');
const assert = require('node:assert/strict');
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
    const actions = [];
    page.on('websocket', socket => socket.on('framesent', ({ payload }) => {
      if (typeof payload !== 'string' || !payload.startsWith('[')) return;
      const [method, arg] = JSON.parse(payload);
      if (method === 'act') actions.push(arg);
    }));
    await page.goto(url);
    await page.selectOption('#task', 'job');
    const { before, planned, refreshed, reply } = await page.evaluate(async () => {
      const { JobScreen } = await import('./tasks/job/task.mjs');
      const screen = new JobScreen();
      await screen.attach();
      const before = screen.source;
      await screen.interrupt();
      await screen.look();
      const planned = screen.source;
      const field = screen.controls.find(control => control.name === 'Document');
      await screen.look();
      const refreshed = screen.source;
      const reply = await screen.take({ do: 'type', on: field.n, text: 'Read-only probe' }, planned);
      await globalThis.tabCall('close');
      return { before, planned, refreshed, reply };
    });
    assert.ok(Number.isInteger(before.taskRevision));
    assert.equal(planned.taskRevision, before.taskRevision + 1);
    assert.ok(planned.observationId && planned.windowId && Number.isInteger(planned.windowGeneration));
    assert.equal(planned.windowId, before.windowId);
    assert.notEqual(refreshed.observationId, planned.observationId);
    assert.equal(actions.length, 1);
    const [step] = actions;
    assert.ok(step.action_id);
    assert.equal(step.observation_id, planned.observationId);
    assert.equal(step.window_id, planned.windowId);
    assert.equal(step.window_generation, planned.windowGeneration);
    assert.equal(step.task_revision, planned.taskRevision);
    assert.equal(reply.reason, 'read_only');
  } finally {
    clearTimeout(timeout);
    server.kill();
    await browser.close();
  }
}
run().catch(err => { console.error(err); process.exitCode = 1; });
