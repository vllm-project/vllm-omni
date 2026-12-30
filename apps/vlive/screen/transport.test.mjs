// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { runInNewContext } from 'node:vm';

import { configure, decodePCM, endpoint, InputClock, PACKET, Playback, RATE } from './transport.mjs';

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
