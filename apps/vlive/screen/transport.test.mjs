// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

import { configure, decodePCM, endpoint, InputClock, MediaBudget, PACKET, Playback, probeLink, RATE } from './transport.mjs';

test('one native duplex URL, model name is not a URL or a second parameter', () => {
  const model = 'openbmb/MiniCPM-o-5_5&duplex=0';
  const url = new URL(endpoint(model));
  assert.equal(url.origin, 'ws://127.0.0.1:8091');
  assert.equal(url.pathname, '/v1/realtime');
  assert.deepEqual(Object.fromEntries(url.searchParams), { model, duplex: '1', autostart: '0' });
  const { session } = configure(model, 'hello');
  assert.equal(session.turn_detection, null);
  assert.equal(session.overlap_policy, 'listen_only');
  assert.equal(session.playback_commit_policy, 'ack_only');
  assert.deepEqual(session.modalities, ['audio', 'text']);
  assert.equal(session.extra_body.clock, 'input');
  assert.equal(session.extra_body.auto_response, true);
});

test('audio remains continuous when the display is attached and detached', () => {
  const input = new InputClock();
  const pcm = new Int16Array(PACKET);
  pcm.set([-32768, 0, 16384]);
  const frames = [];
  for (let i = 0; i < 250; i++) {
    const event = input.append(pcm, () => i < 10 || i >= 245 ? '' : String(i));
    assert.equal(event.type, 'input_audio_buffer.append');
    assert.equal(event.sample_rate_hz, RATE);
    assert.equal(atob(event.audio).length, 6400);
    if (event.video_frames) frames.push(...event.video_frames);
  }
  assert.deepEqual(frames, Array.from({ length: 47 }, (_, i) => String(10 + i * 5)));
  assert.equal(input.samples, RATE * 50);
  assert.throws(() => input.append(pcm.subarray(1), () => ''), /block/);
});

test('worklet retains the partial quantum and sends clipped, signed mono PCM', () => {
  const packets = [];
  let worklet;
  runInNewContext(readFileSync(new URL('recorder.js', import.meta.url), 'utf8'), {
    AudioWorkletProcessor: class { port = { postMessage: m => packets.push(structuredClone(m)) }; },
    sampleRate: RATE,
    registerProcessor: (_, Recorder) => { worklet = new Recorder({ processorOptions: { detect: false } }); },
  });
  for (let i = 0; i < 100; i++) {
    assert.ok(worklet.process([[new Float32Array(128).fill(i < 25 ? 1.1 : -1.1)]]));
  }
  assert.ok(packets.every(p => !p.onset));
  const blocks = packets.filter(p => p.pcm);
  assert.equal(blocks.length, 4);
  assert.ok(blocks.every(b => b.pcm.length === 3200));
  assert.equal(blocks[0].pcm[3199], 32767);
  assert.equal(blocks[1].pcm[0], -32768);
  assert.ok(blocks[0].rms > 1);
});

function fixture() {
  const sent = [], sources = [], states = [];
  const context = {
    currentTime: 5,
    createBuffer: (_, n, rate) => ({ duration: n / rate, copyToChannel() {} }),
    createBufferSource() {
      const source = { connect() {}, disconnect() {}, start(at) { this.at = at; }, stop() { this.stopped = true; } };
      sources.push(source);
      return source;
    },
  };
  const player = new Playback(context, m => sent.push(m), name => states.push(name));
  const event = {
    response_id: 'turn1', item_id: 'item-id-from-server', sample_rate_hz: 24000,
    delta: btoa(String.fromCharCode(...new Uint8Array(24000))),
  };
  return { player, context, sources, sent, states, event };
}

test('acknowledges the actual item only after playback, with cumulative milliseconds', () => {
  const { player, sources, sent, states, event } = fixture();
  player.push(event);
  player.push(event);
  assert.deepEqual(sent, []);
  assert.deepEqual(sources.map(s => s.at), [5, 5.5]);
  sources[0].onended();
  sources[1].onended();
  assert.deepEqual(sent.map(m => m.played_ms), [500, 1000]);
  assert.ok(sent.every(m => m.item_id === event.item_id && m.committed_ms === m.played_ms));
  assert.deepEqual(states, ['playback-started', 'playback-ended']);
});

test('interruption discards queued audio, rejects late chunks and preserves the next answer', () => {
  const { player, context, sources, sent, states, event } = fixture();
  player.push(event);
  player.push(event);
  const stale = sources[0].onended;
  context.currentTime = 5.125;
  player.interrupt('turn1');
  stale();
  player.push(event);
  assert.equal(sources.length, 2);
  assert.ok(sources.every(s => s.stopped));
  assert.equal(sent.length, 1);
  assert.equal(sent[0].played_ms, 125);
  assert.equal(sent[0].truncate, true);
  assert.equal(states.at(-1), 'interrupted');
  player.push({ ...event, response_id: 'turn2', item_id: 'item2' });
  player.interrupt('turn1', false);
  assert.equal(sources[2].at, 5.125);
  assert.ok(!sources[2].stopped);
  player.interrupt(null, false);
  assert.equal(sent.length, 1);
});

test('malformed or unsupported audio cannot be played', () => {
  assert.deepEqual([...decodePCM('AIAAAABA')], [-1, 0, 0.5]);
  assert.throws(() => decodePCM('AA=='));
  const { player, event, sources } = fixture();
  assert.throws(() => player.push({ ...event, format: 'mp3' }));
  assert.equal(sources.length, 0);
});

test('speech interruption is opt-in and does not gate microphone packets', () => {
  const { session } = configure('example', '', true);
  assert.equal(session.overlap_policy, 'barge_in_on_speech');
  assert.equal(session.turn_detection.type, 'server_vad');
  const events = [];
  let worklet;
  runInNewContext(readFileSync(new URL('recorder.js', import.meta.url), 'utf8'), {
    AudioWorkletProcessor: class { port = { postMessage: m => events.push(structuredClone(m)) }; },
    sampleRate: RATE,
    registerProcessor: (_, Recorder) => { worklet = new Recorder({ processorOptions: { detect: true } }); },
  });
  const signal = new Float32Array(16000);
  signal.fill(0.5, 0, 1536);
  signal.fill(0.5, 8000, 9600);
  for (let i = 0; i < signal.length; i += 128) worklet.process([[signal.subarray(i, i + 128)]]);
  assert.equal(events.filter(e => e.onset).length, 2);
  assert.equal(events.filter(e => e.pcm).length, 5);
});

test('both transport choices use fixed loopback endpoints', () => {
  assert.equal(new URL(endpoint('mini', true)).host, '127.0.0.1:7874');
  assert.equal(new URL(endpoint('mini', 'example.org')).host, '127.0.0.1:8091');
});

test('jitter reserve is bounded, applied once, and interruptible before playback', () => {
  const { player, sources, sent, event } = fixture();
  player.push({ ...event, vlive_buffer_ms: 600 });
  player.push({ ...event, vlive_buffer_ms: 600 });
  assert.deepEqual(sources.map(s => s.at), [5.6, 6.1]);
  player.interrupt('turn1');
  assert.equal(sent.at(-1).played_ms, 0);
  assert.ok(sent.at(-1).truncate);
  player.push({ ...event, response_id: 'turn2', item_id: 'b', vlive_buffer_ms: 30000 });
  assert.equal(sources[2].at, 5.7);
});

test('reject unavailable or incompatible relays before starting audio', async () => {
  const respond = (body, ok = true) => async () => ({ ok, json: async () => body });
  assert.equal(await probeLink(async () => { throw Error('unavailable'); }), null);
  assert.equal(await probeLink(respond(null, false)), null);
  assert.equal(await probeLink(respond({ protocol: 2, mode: 'opus' })), null);
  assert.equal(await probeLink(respond({ protocol: 1 })), null);
  assert.equal(await probeLink(respond({ protocol: 1, mode: 'unknown' })), null);
  assert.deepEqual(await probeLink(respond({ protocol: 1, mode: 'opus' })), { mode: 'opus' });
  assert.deepEqual(await probeLink(respond({ protocol: 1, mode: 'pcm' })), { mode: 'pcm' });
});

test('RMS onset does not cancel native playback and opt-in onset still truncates', () => {
  const { player, context, sources, sent, event } = fixture();
  player.push(event);
  context.currentTime = 5.2;
  player.speechStarted(false, event.response_id);
  player.push(event);
  assert.equal(sources.length, 2);
  assert.ok(!sources.some(x => x.stopped));
  assert.deepEqual(sent, []);
  player.speechStarted(true, event.response_id);
  assert.ok(sources.every(x => x.stopped));
  assert.equal(sent[0].played_ms, 200);
  assert.equal(sent[0].truncate, true);
  player.push(event);
  assert.equal(sources.length, 2);
});

test('an image backlog sheds frames without skipping a single PCM packet', () => {
  const media = new MediaBudget(), input = new InputClock();
  const blocks = [];
  const images = [];
  const audio = new Int16Array(PACKET);
  for (let n = 1; n <= 60; n++) {
    blocks.push(input.append(audio, () => {
      const budget = media.next(0);
      images.push(budget);
      return budget ? 'jpeg' : '';
    }));
    media.sent(200 * n);
  }
  assert.equal(blocks.length, 60);
  assert.ok(blocks.every(b => atob(b.audio).length === PACKET * 2));
  assert.equal(images[0], 28 * 1024);
  assert.ok(images.includes(14 * 1024));
  assert.ok(images.includes(0));
  assert.equal(media.next(40000), 0);
  media.processed(60, 12300);
  media.processed(40, 12301);
  assert.equal(media.next(0), 28 * 1024);
});

test('playback adapts to measured jitter, bounds the initial delay, and refills only after a gap', () => {
  const budget = new MediaBudget();
  for (const i of [1, 2, 3, 4]) {
    budget.sent(i * 1000);
    budget.processed(i, i * 1000 + (i === 4 ? 930 : 300));
    if (i === 3) assert.equal(budget.reserve(), 760);
  }
  assert.equal(budget.reserve(), 1500);
  for (let i = 0; i < 16; i++) budget.sent(6000 + i * 200);
  assert.equal(budget.reserve(), 0);
  const { player, context, sources, event, sent } = fixture();
  player.push(event, 3000);
  player.push(event, 1100);
  assert.deepEqual(sources.map(s => s.at), [6.5, 7]);
  context.currentTime = 7.6;
  player.push(event, 1100);
  assert.equal(player.underruns, 1);
  assert.ok(sources[2].at < 7.91 && sources[2].at >= 7.7);
  for (const s of sources) s.onended();
  assert.deepEqual(sent.map(s => s.played_ms), [500, 1000, 1500]);
});

test('a late audio unit can be absorbed without losing samples or acknowledging early', () => {
  const { player, sources, context, sent, event } = fixture();
  const budget = new MediaBudget();
  for (const [index, lag] of [300, 320, 800].entries()) {
    budget.sent(index * 1000);
    budget.processed(index + 1, index * 1000 + lag);
  }

  // An initial split, followed by one-second audio units and a delayed fifth block.
  const arrivals = [0, 360, 1370, 2060, 4360, 4660];
  const durations = [520, 480, 1000, 1000, 1000, 1000];
  for (const [i, ms] of arrivals.entries()) {
    context.currentTime = 5 + ms / 1000;
    const delta = btoa('\0'.repeat(48 * durations[i]));
    player.push({ ...event, delta }, budget.reserve());
  }
  assert.equal(player.underruns, 0);
  assert.equal(sources.length, arrivals.length);
  assert.deepEqual(sent, []);
  for (const [i, source] of sources.entries()) {
    if (i) assert.equal(source.at, sources[i - 1].at + sources[i - 1].buffer.duration);
    source.onended();
  }
  assert.deepEqual(sent.map(m => m.played_ms), [520, 1000, 2000, 3000, 4000, 5000]);
});
