// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from "node:assert/strict";
import test from "node:test";

import {
  ProxyCapture, SMOOTH_PLAYBACK_RATE, bufferedTurnPlaybackRate, continuousBufferEnd,
} from "../../examples/online_serving/invoker_render_game/proxy-capture.mjs";

const profile = {width: 2, height: 1, fps: 24, packet_frames: 17, tail_frames: 5, credit_frames: 56};
const ranges = pairs => ({length: pairs.length, start: i => pairs[i][0], end: i => pairs[i][1]});

test("turn playback speeds up only through a continuous range with a following frame", () => {
  const target = 30;
  assert.equal(bufferedTurnPlaybackRate(ranges([[0, 32 / 24]]), 1, target, 24), 1.35);
  assert.equal(bufferedTurnPlaybackRate(ranges([[0, 31 / 24]]), 1, target, 24), 1);
  assert.equal(bufferedTurnPlaybackRate(ranges([[0, 1.1], [1.2, 1.4]]), 1, target, 24), 1);
  assert.equal(bufferedTurnPlaybackRate(ranges([[0, 1.4]]), 1.25, target, 24), 1);
});

test("continuous playback reserve excludes a later disjoint buffer range", () => {
  assert.equal(continuousBufferEnd(ranges([[0, 0.8], [1.5, 2.5]]), 0.5), 0.8);
  assert.equal(continuousBufferEnd(ranges([[0, 0.8], [1.5, 2.5]]), 1), 1);
});

test("smooth playout keeps a frame reserve without changing server credit", () => {
  assert.equal(profile.fps * SMOOTH_PLAYBACK_RATE, 8);
  const capture = new ProxyCapture(
    {...profile, continuation_packet_frames: [5, 8, 5, 8, 8]}, {pairedLead: 17},
  );
  const record = index => capture.capture(new Uint8Array(6), index)?.header;
  for (let index = 0; index < 34; index++) record(index);
  capture.acknowledge({accepted_frames: 34, credit_frames: 56});
  capture.played(33 / 24);
  const packets = [];
  for (let index = 34; index < 51; index++) {
    const packet = record(index);
    if (packet) packets.push(packet.num_frames);
  }
  assert.deepEqual(packets, [5, 8]);
  assert.equal(capture.canCapture, false);
  capture.acknowledge({accepted_frames: 47, credit_frames: 0});
  capture.played(34 / 24);
  assert.equal(capture.canCapture, false);
  capture.acknowledge({accepted_frames: 47, credit_frames: 8});
  assert.equal(capture.canCapture, true);
});

test("sends two regular packets before the first window and five real samples at EOS", () => {
  const capture = new ProxyCapture(profile);
  const packets = [];
  capture.finish();
  for (let index = 0; index < 39; index++) {
    const packet = capture.capture(new Uint8Array(6).fill(index), index * 1000 / 24);
    if (packet) packets.push(packet);
  }
  assert.deepEqual(packets.map(({header}) => [header.input_seq, header.frame_start, header.num_frames, header.eos]), [
    [0, 0, 17, false], [1, 17, 17, false], [2, 34, 5, true],
  ]);
  assert.deepEqual(Array.from(packets[2].pixels.filter((_, index) => index % 6 === 0)), [34, 35, 36, 37, 38]);
  assert.equal(capture.canCapture, false);
});

test("pauses when awaiting playback reaches the credit limit and resumes as playback advances", () => {
  const capture = new ProxyCapture(profile);
  for (let index = 0; index < 56; index++) capture.capture(new Uint8Array(6), index);
  assert.equal(capture.sent, 51);
  assert.equal(capture.canCapture, false);
  capture.acknowledge({accepted_frames: 51, credit_frames: 39});
  assert.equal(capture.canCapture, false);
  capture.played(25 / 24);
  assert.equal(capture.displayed, 26);
  assert.equal(capture.canCapture, true);
  assert.throws(() => capture.acknowledge({accepted_frames: 10, credit_frames: 56}), /Invalid input credit/);
});

test("finishing can complete a partial packet when playback is held at its limit", () => {
  const capture = new ProxyCapture(profile);
  const record = index => capture.capture(new Uint8Array(6), index);
  for (let index = 0; index < 56; index++) record(index);
  capture.acknowledge({accepted_frames: 51, credit_frames: 39});
  capture.played(5 / 24);
  for (let index = 56; index < 62; index++) record(index);

  assert.equal(capture.sent, 51);
  assert.equal(capture.pending.length, 11);
  assert.equal(capture.canCapture, false);
  assert.equal(capture.finish(), null);
  assert.equal(capture.canCapture, true);

  const packets = [];
  for (let index = 62; index < 73; index++) {
    const packet = record(index);
    if (packet) packets.push(packet.header);
  }
  assert.deepEqual(packets.map(packet => [packet.frame_start, packet.num_frames, packet.eos]), [
    [51, 17, false], [68, 5, true],
  ]);
  assert.equal(capture.canCapture, false);
});

test("short packets can finish a pair while the muxer holds one frame", () => {
  const capture = new ProxyCapture({...profile, continuation_packet_frames: [5, 8, 5, 8, 8]});
  const record = index => capture.capture(new Uint8Array(6), index);
  for (let index = 0; index < 34; index++) record(index);
  capture.acknowledge({accepted_frames: 34, credit_frames: 56});
  assert.equal(capture.canCapture, false);
  capture.played(33 / 24);
  let packet;
  for (let index = 34; index < 39; index++) packet = record(index);
  assert.equal(packet.header.num_frames, 5);
  capture.played(37 / 24);
  for (let index = 39; index < 46; index++) record(index);
  assert.equal(capture.canCapture, true);
  assert.equal(capture.finish(), null);
  packet = record(46);
  assert.deepEqual([packet.header.frame_start, packet.header.num_frames, packet.header.eos], [39, 8, true]);
  assert.equal(capture.canCapture, false);
});
