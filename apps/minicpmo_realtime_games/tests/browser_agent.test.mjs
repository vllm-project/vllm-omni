// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import test from 'node:test';

import {BrowserAgent} from '../web/browser_agent.mjs';

function setup(t, options) {
  let now = 0;
  t.mock.method(performance, 'now', () => now);
  const sent = [], calls = [];
  const agent = new BrowserAgent({
    task: '点击按钮', keys: ['ArrowUp'], tool: 'click', report() {}, stop() { agent.close(); },
    perform(...args) { calls.push(args); return true; }, ...options,
  });
  agent.seq = 0;
  agent.ready = true;
  agent.socket = {bufferedAmount: 0, close() {}};
  agent.send = e => sent.push(e);
  t.after(() => agent.close());
  return {
    agent, sent, calls,
    frame(time) {
      now = time;
      agent.observe({time, image: 'jpeg', revision: 7});
    },
    click(call_id, name = 'click') {
      return agent.receive({type: 'response.function_call_arguments.done', call_id, name, arguments: '{"x":50,"y":90}'});
    },
    processed(input_index) { return agent.receive({type: 'input_audio_buffer.processed', input_index}); },
  };
}

test('continue observing while dragging and discard decisions from before the gesture finished', async t => {
  let release;
  const {agent, sent, frame, click, processed} = setup(t, {
    tool: 'all', perform: t.mock.fn(() => new Promise(resolve => { release = resolve; })),
  });
  assert.deepEqual(agent.session.tools.map(tool => tool.name), ['click', 'move', 'drag', 'key_press']);
  frame(0);
  const drag = agent.receive({type:'response.function_call_arguments.done', call_id:'1', name:'drag',
    arguments:'{"x":0,"y":0,"to_x":1000,"to_y":1000}'});
  frame(500);
  frame(1000);
  assert.equal(sent.length, 2);
  assert.deepEqual(sent[1].video_frames, ['jpeg']);
  await processed(1);
  release(true);
  await drag;
  await click('1');
  await click('2');
  assert.equal(agent.perform.mock.callCount(), 1);
  assert.equal(sent.length, 4);
  assert.equal(JSON.parse(sent.at(-1).item.output).error, 'stale_frame');
});

test('single step admits only the requested tool and stops on the first dispatched action', async t => {
  const {agent, frame, click, sent, calls} = setup(t, {single: true});
  frame(0);
  frame(500);
  assert.equal(sent.length, 1);
  await click('move', 'move');
  assert.equal(JSON.parse(sent.at(-1).item.output).error, 'invalid_call');
  await click('first');
  assert.equal(agent.ready, false);
  await click('late');
  assert.deepEqual(calls, [[7, 'click', {x:50, y:90}]]);
});

test('voice supersedes a pending decision and the following frame carries the new PCM', async t => {
  const {agent, frame, click, sent, processed, calls} = setup(t, {mic:true});
  frame(0);
  frame(500);
  agent.hear(new Int16Array(1600).fill(900));
  await click('old');
  await processed(1);
  assert.equal(calls.length, 0);
  frame(1000);
  const pcm = Buffer.from(sent.at(-1).audio, 'base64');
  assert.equal(pcm.length, 32000);
  assert.equal(pcm.readInt16LE(31998), 900);
  await click('fresh');
  await click('duplicate');
  assert.equal(calls.length, 1);
});

test('ignore delayed decisions even when no newer action has run', async t => {
  const {frame, click, calls} = setup(t, {single:true});
  frame(0);
  frame(2600);
  await click('old');
  assert.equal(calls.length, 0);
});

test('wait for outstanding observations before renewing the model session', async t => {
  const {agent, frame, processed} = setup(t);
  const renew = t.mock.method(agent, 'connect', () => {});
  agent.seq = 47;
  frame(0);
  frame(500);
  assert.equal(renew.mock.callCount(), 0);
  await processed(48);
  frame(1000);
  assert.equal(renew.mock.callCount(), 1);
  assert.equal(agent.ready, false);
});

test('stop on a refused input or a failed model unit, invalidating other pending decisions', async t => {
  for (const failure of [{decision:'rejected'}, {units:[{decision:'listen'}, {decision:'timed_out'}]}]) {
    const {agent, frame, click, calls} = setup(t, {single: !!failure.units});
    frame(0);
    frame(500);
    await agent.receive({type:'input_audio_buffer.processed', input_index:1, ...failure});
    frame(16000);
    await click('queued');
    assert.deepEqual(calls, []);
    assert.equal(agent.ready, false);
  }
});
