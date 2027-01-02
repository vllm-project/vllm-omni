// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import assert from 'node:assert/strict';
import { existsSync, readFileSync } from 'node:fs';
import { test } from 'node:test';

import {
  createDuplexResponseGuard,
  GAMEPLAY_DUPLEX_ACT_TOOL,
  isRetryableRealtimeError,
  negotiateVisualTransport,
  SERVER_BUSY,
  stripDataUrlPrefix,
  supportsDuplexVideoFrames,
} from '../../../apps/vlive/web/runtime/duplex_guard.mjs';
import { withDictation } from '../../../apps/vlive/web/runtime/dictation.mjs';
import { Listening, sessionUpdate as listeningSessionUpdate } from '../../../apps/vlive/web/runtime/listening.mjs';
import * as liveLoop from '../../../apps/vlive/web/runtime/live_loop.mjs';
import { Session } from '../../../apps/vlive/web/runtime/session.mjs';

const MINICPM55_DUPLEX_CAPS = Object.freeze({
  supports_chat_completions: false,
  supports_model_native_turn_policy: true,
  supports_image_input: false,
  supports_text_only_turn: false,
  tool_mode: 'declared',
  required_input_modalities: [],
  optional_input_modalities: ['audio', 'video'],
  input_modes: ['append_audio_chunk'],
  function_call_output_continuation: 'next_observation',
  chunk_period_ms: 1000,
});

function withBrowserMocks(fn) {
  return async () => {
    const [prevWS, prevAC, prevAW, prevNav] = [
      globalThis.WebSocket,
      globalThis.AudioContext,
      globalThis.AudioWorkletNode,
      globalThis.navigator,
    ];
    const sockets = [];
    let micPort = null;
    class FakeWebSocket {
      static OPEN = 1;
      static CLOSED = 3;
      readyState = 1;
      bufferedAmount = 0;
      sent = [];
      constructor(url) {
        this.url = url;
        sockets.push(this);
      }
      send(raw) {
        this.sent.push(JSON.parse(raw));
      }
      close() {
        this.readyState = 3;
      }
    }
    globalThis.WebSocket = FakeWebSocket;
    Object.defineProperty(globalThis, 'navigator', {
      value: {
        mediaDevices: {
          getUserMedia: async () => {
            const track = { onended: null, stop() {} };
            return { getAudioTracks: () => [track], getTracks: () => [track] };
          },
        },
      },
      configurable: true,
    });
    globalThis.AudioContext = class {
      state = 'running';
      destination = {};
      audioWorklet = { addModule: async () => {} };
      createMediaStreamSource() {
        return { connect: () => ({ connect() {} }) };
      }
      close() {
        this.state = 'closed';
      }
    };
    globalThis.AudioWorkletNode = class {
      constructor() {
        this.port = { onmessage: null };
        micPort = this.port;
      }
      disconnect() {}
    };
    try {
      await fn({ sockets, getMicPort: () => micPort });
    } finally {
      globalThis.WebSocket = prevWS;
      globalThis.AudioContext = prevAC;
      globalThis.AudioWorkletNode = prevAW;
      Object.defineProperty(globalThis, 'navigator', { value: prevNav, configurable: true });
    }
  };
}

test('duplex_guard exports compact act tool, bounded DuplexResponseGuard, retryable error codes, and transport helpers re-exported by live_loop', () => {
  assert.equal(GAMEPLAY_DUPLEX_ACT_TOOL.type, 'function');
  assert.equal(GAMEPLAY_DUPLEX_ACT_TOOL.name, 'act');
  assert.deepEqual(GAMEPLAY_DUPLEX_ACT_TOOL.parameters.required, ['do']);
  assert.equal(GAMEPLAY_DUPLEX_ACT_TOOL.parameters.additionalProperties, false);
  for (const key of ['do', 'on', 'x', 'y', 'k', 'ms', 'btn', 'to', 'text']) {
    assert.ok(key in GAMEPLAY_DUPLEX_ACT_TOOL.parameters.properties, `missing property ${key}`);
  }

  if ('supportsDuplexVideoFrames' in liveLoop) {
    assert.equal(liveLoop.supportsDuplexVideoFrames, supportsDuplexVideoFrames);
    assert.equal(liveLoop.negotiateVisualTransport, negotiateVisualTransport);
    assert.equal(liveLoop.stripDataUrlPrefix, stripDataUrlPrefix);
  }

  assert.equal(stripDataUrlPrefix('data:image/jpeg;base64,ABC123'), 'ABC123');
  assert.equal(stripDataUrlPrefix('RAWB64'), 'RAWB64');
  assert.equal(supportsDuplexVideoFrames(MINICPM55_DUPLEX_CAPS), true);
  assert.equal(
    negotiateVisualTransport(
      { required_input_modalities: ['audio', 'video'], supports_image_input: true },
      { visualTransports: ['still_image'] },
    ),
    'none',
  );
  assert.equal(
    negotiateVisualTransport(MINICPM55_DUPLEX_CAPS, { visualTransports: ['audio_paired_video_frames', 'still_image'] }),
    'audio_paired_video_frames',
  );

  for (const code of ['resource_exhausted', 'replica_unavailable', 'timeout', 'config_timeout']) {
    assert.equal(isRetryableRealtimeError({ code, message: 'busy' }), true, `${code} must be retryable`);
  }
  assert.equal(isRetryableRealtimeError({ code: 'custom_code' }, { error: { code: 'custom_code', retryable: true } }), true);
  assert.equal(isRetryableRealtimeError({ code: 'unsupported', message: 'no vad' }), false);

  const guard = createDuplexResponseGuard({ maxCancelled: 3 });
  guard.openResponse('r1', 101);
  assert.equal(guard.isStale('r1'), false);
  assert.equal(guard.isStale('r2'), true);
  assert.equal(guard.isStale(''), true, 'untagged call while tagged response is active must be stale');
  assert.equal(guard.planFor('r1'), 101);

  guard.tombstone();
  assert.equal(guard.isStale('r1'), true);
  assert.equal(guard.isTombstoned('r1'), true);

  for (const id of ['r2', 'r3', 'r4']) {
    guard.openResponse(id, 1);
    guard.tombstone(id);
  }
  assert.equal(guard.isTombstoned('r1'), false, 'FIFO eviction must cap cancelled set at maxCancelled');
  assert.equal(guard.isTombstoned('r4'), true);
});

test('listening.sessionUpdate gates act tool and auto_response strictly on task.fixes.gamePlay', () => {
  const defaultQwen = listeningSessionUpdate('Qwen/Qwen3-Omni-30B-A3B-Instruct', 16000);
  assert.equal('tools' in defaultQwen.session, false);
  assert.equal(defaultQwen.session.extra_body.auto_response, false);

  const gameOffMiniCpm = listeningSessionUpdate('openbmb/MiniCPM-o-5_5', 16000, { fixes: { gamePlay: false } });
  assert.equal('tools' in gameOffMiniCpm.session, false);
  assert.equal(gameOffMiniCpm.session.extra_body.auto_response, false);

  const gameOnMiniCpm = listeningSessionUpdate('openbmb/MiniCPM-o-5_5', 16000, { fixes: { gamePlay: true } });
  assert.deepEqual(gameOnMiniCpm.session.tools, [GAMEPLAY_DUPLEX_ACT_TOOL]);
  assert.equal(gameOnMiniCpm.session.extra_body.auto_response, true);

  const gameOnQwen = listeningSessionUpdate('Qwen/Qwen3-Omni-30B-A3B-Instruct', 16000, { fixes: { gamePlay: true } });
  assert.deepEqual(gameOnQwen.session.tools, [GAMEPLAY_DUPLEX_ACT_TOOL]);
  assert.equal(gameOnQwen.session.extra_body.auto_response, false);
});

test('Listening 1 fps takeVideoFrames, act tool -> function_call_output (0 input.text.append), and speech_started/stop tombstoning', async () => {
  const [sent, calls] = [[], []];
  let frameIdx = 0;
  let releaseSlowCall = null;
  const screen = {
    moving: false,
    heard() {},
    shown: () => `data:image/jpeg;base64,GAME_${++frameIdx}`,
  };
  const listening = new Listening({
    screen,
    task: { fixes: { gamePlay: true } },
    send: (ev) => sent.push(ev),
    note() {},
    ask: async () => '',
    recorded: () => [],
    end() {},
    onDuplexToolCall: async (call) => {
      calls.push(call);
      if (call.callId === 'call_slow') {
        await new Promise((resolve) => {
          releaseSlowCall = resolve;
        });
      }
      return { ok: true, status: 'ok', result: 'moved right', board: ['2 . . 4'], hud: ['SCORE: 4'], blocked: [] };
    },
  });

  listening.setCapabilities(MINICPM55_DUPLEX_CAPS, { visualTransports: ['audio_paired_video_frames', 'still_image'] });
  assert.equal(listening.visualTransport, 'audio_paired_video_frames');
  assert.equal(listening.isDuplexActActive, true);

  // 1 fps sample-accurate video framing across 50 seconds (1,563 x 32 ms @ 16 kHz)
  let [samples, unitsWithFrame] = [0, 0];
  let pendingInUnit = 0;
  for (let i = 0; i < 1563; i += 1) {
    const frames = listening.takeVideoFrames(32);
    if (frames?.length) {
      assert.equal(frames[0].startsWith('GAME_'), true, 'data URL prefix must be stripped');
      pendingInUnit += frames.length;
    }
    samples += 512;
    if (samples >= 16000) {
      samples -= 16000;
      if (pendingInUnit >= 1) unitsWithFrame += 1;
      pendingInUnit = 0;
    }
  }
  assert.equal(unitsWithFrame, 50, 'all 50/50 1s units must carry a 1 fps video frame');
  screen.moving = true;
  assert.equal(listening.takeVideoFrames(32), null, 'moving screen must skip unstable frame capture');
  screen.moving = false;

  // Duplex speech_stopped must NOT wipe live duplex audio buffer when nativeTurnPolicy / isDuplexActActive is true
  listening.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  listening.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 400 });
  assert.equal(sent.some((e) => e.type === 'input_audio_buffer.clear'), false);

  // Valid act tool call -> function_call_output with 0 response.create and 0 input.text.append
  listening.handle({ type: 'response.created', response: { id: 'resp_1' } });
  listening.handle({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_1',
    call_id: 'call_1',
    name: 'act',
    arguments: '{"do":"key","k":"ArrowRight"}',
  });
  await new Promise((r) => setImmediate(r));

  assert.equal(calls.length, 1);
  assert.deepEqual(calls[0], {
    callId: 'call_1',
    name: 'act',
    argsJson: '{"do":"key","k":"ArrowRight"}',
    responseId: 'resp_1',
  });
  assert.equal(sent.length, 1);
  assert.equal(sent[0].type, 'conversation.item.create');
  assert.equal(sent[0].item.type, 'function_call_output');
  assert.equal(sent[0].item.call_id, 'call_1');
  assert.equal(JSON.parse(sent[0].item.output).result, 'moved right');
  assert.equal(sent.some((e) => e.type === 'response.create'), false);
  assert.equal(sent.some((e) => e.type === 'input.text.append'), false);

  // Barge-in speech_started tombstones active resp_2 both for late arrivals AND for an in-flight onDuplexToolCall
  sent.length = 0;
  listening.handle({ type: 'response.created', response: { id: 'resp_2' } });
  listening.handle({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_2',
    call_id: 'call_slow',
    name: 'act',
    arguments: '{"do":"key","k":"ArrowDown","ms":300}',
  });
  await new Promise((r) => setImmediate(r));
  listening.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 900 });
  // Late arrival on tombstoned resp_2 is dropped before calling onDuplexToolCall
  listening.handle({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_2',
    call_id: 'call_late_after_speech',
    name: 'act',
    arguments: '{"do":"key","k":"ArrowLeft"}',
  });
  releaseSlowCall?.();
  await new Promise((r) => setImmediate(r));
  assert.equal(calls.some((c) => c.callId === 'call_late_after_speech'), false);
  assert.equal(sent.length, 0, 'tombstoned in-flight tool call must not emit function_call_output after speech_started');

  // stop() tombstones active resp_3 and drops subsequent tool calls
  listening.handle({ type: 'response.created', response: { id: 'resp_3' } });
  listening.stop();
  assert.equal(listening.isDuplexActActive, false);
  listening.handle({
    type: 'response.function_call_arguments.done',
    response_id: 'resp_3',
    call_id: 'call_after_stop',
    name: 'act',
    arguments: '{"do":"key","k":"ArrowUp"}',
  });
  await new Promise((r) => setImmediate(r));
  assert.equal(calls.some((c) => c.callId === 'call_after_stop'), false);

  // Explicit-continuation server (!nativeTurnPolicy && !nextObsContinuation) emits response.create after function_call_output
  const explicitSent = [];
  const explicitListening = new Listening({
    screen: { heard() {} },
    task: { fixes: { gamePlay: true } },
    send: (ev) => explicitSent.push(ev),
    note() {},
    ask: async () => '',
    recorded: () => [],
    end() {},
    onDuplexToolCall: async () => ({ ok: true, result: 'clicked' }),
  });
  explicitListening.setCapabilities({ tool_mode: 'declared', supports_image_input: true });
  explicitListening.handle({ type: 'response.created', response: { id: 'rq_1' } });
  explicitListening.handle({
    type: 'response.function_call_arguments.done',
    response_id: 'rq_1',
    call_id: 'cq_1',
    name: 'act',
    arguments: '{"do":"click","x":120,"y":160}',
  });
  await new Promise((r) => setImmediate(r));
  assert.deepEqual(explicitSent.map((e) => e.item?.type ?? e.type), ['function_call_output', 'response.create']);
  assert.equal(explicitSent.some((e) => e.type === 'input.text.append'), false);
});

test(
  'Session wires gameplay duplex act tool on MiniCPM-o 5.5 :8099 and maps retryable relay errors to SERVER_BUSY',
  withBrowserMocks(async ({ sockets, getMicPort }) => {
    const [endedReasons, toolCalls] = [[], []];
    class GameListeningAgent extends Listening {
      async onDuplexToolCall(call) {
        toolCalls.push(call);
        return { ok: true, status: 'ok', result: 'ok', board: ['4 2 . .'], hud: ['SCORE: 8'], blocked: [] };
      }
    }
    const gameTask = {
      fixes: { gamePlay: true },
      loop: withDictation({ sessionUpdate: listeningSessionUpdate, Agent: GameListeningAgent }),
    };
    const session = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 },
      task: gameTask,
      screen: { heard() {}, shown: () => 'data:image/jpeg;base64,SESS_FRAME' },
      pointer: null,
      inSidePanel: false,
      screenshot: () => 'data:image/jpeg;base64,SESS_FRAME',
      note() {},
      status() {},
      idle() {},
      isReplaced: () => false,
      onEnd: (r) => endedReasons.push(r),
    });
    await session.open('ws://127.0.0.1:8099');
    const ws = sockets[0];
    ws.onopen();
    assert.deepEqual(ws.sent[0].session.tools, [GAMEPLAY_DUPLEX_ACT_TOOL]);
    assert.equal(ws.sent[0].session.extra_body.auto_response, true);

    ws.onmessage({ data: JSON.stringify({ type: 'session.created', session: { capabilities: MINICPM55_DUPLEX_CAPS } }) });
    assert.equal(session.ready, true);
    assert.equal(session.visualTransport, 'audio_paired_video_frames');
    assert.equal(session.agent.isDuplexActActive, true);

    getMicPort().onmessage({ data: new Int16Array(512).fill(7).buffer });
    assert.equal(
      ws.sent.some((e) => e.type === 'input_audio_buffer.append' && e.video_frames?.[0] === 'SESS_FRAME'),
      true,
    );

    ws.onmessage({ data: JSON.stringify({ type: 'response.created', response: { id: 'sr_1' } }) });
    ws.onmessage({
      data: JSON.stringify({
        type: 'response.function_call_arguments.done',
        response_id: 'sr_1',
        call_id: 'sc_1',
        name: 'act',
        arguments: '{"do":"key","k":"ArrowUp"}',
      }),
    });
    await new Promise((r) => setImmediate(r));
    const fco = ws.sent.find((e) => e.item?.type === 'function_call_output');
    assert.ok(fco, 'Session must emit function_call_output for gameplay act tool');
    assert.equal(fco.item.call_id, 'sc_1');
    assert.equal(ws.sent.some((e) => e.type === 'input.text.append'), false);
    assert.equal(ws.sent.some((e) => e.type === 'response.create'), false);
    session.end('done');

    // Retryable relay codes -> SERVER_BUSY
    for (const errPayload of [
      { type: 'error', error: { code: 'replica_unavailable', message: 'warming up' } },
      { type: 'error', error: { code: 'timeout', message: 'upstream timed out' } },
      { type: 'error', error: { code: 'config_timeout', message: 'session config timed out' } },
      { type: 'error', error: { code: 'custom_overload', message: 'try later', retryable: true } },
    ]) {
      let reason = '';
      const errSess = new Session({
        run: { model: 'openbmb/MiniCPM-o-5_5' },
        task: gameTask,
        screen: { heard() {} },
        pointer: null,
        inSidePanel: false,
        screenshot: () => '',
        note() {},
        status() {},
        idle() {},
        isReplaced: () => false,
        onEnd: (r) => {
          reason = r;
        },
      });
      await errSess.open('ws://127.0.0.1:8099');
      const errWs = sockets.at(-1);
      errWs.onopen();
      errWs.onmessage({ data: JSON.stringify(errPayload) });
      assert.equal(reason, SERVER_BUSY, `expected SERVER_BUSY for ${JSON.stringify(errPayload)}`);
    }
  }),
);

test('Task 3 runtime files obey line caps, acyclic imports (0 tasks/ imports), and exact SIMPLE_SEAM_HUNKS lines', () => {
  const base = new URL('../../../apps/vlive/web/runtime/', import.meta.url);
  const caps = [
    ['dictation.mjs', 450],
    ['duplex_guard.mjs', 115],
    ['listening.mjs', 245],
    ['session.mjs', 445],
    ['live_loop.mjs', 445],
  ];
  for (const [name, maxLines] of caps) {
    const src = readFileSync(new URL(name, base), 'utf8');
    const lines = src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
    assert.ok(lines <= maxLines, `${name} has ${lines} lines (cap ${maxLines})`);
    assert.equal(src.includes('../tasks/'), false, `${name} must not import upward into tasks/`);
  }
  const dgSrc = readFileSync(new URL('duplex_guard.mjs', base), 'utf8');
  assert.equal(dgSrc.includes('live_loop'), false, 'duplex_guard.mjs must not import live_loop.mjs');

  if (existsSync(new URL('speaker_gate.mjs', base))) {
    const listeningSrc = readFileSync(new URL('listening.mjs', base), 'utf8');
    assert.equal(listeningSrc.includes("import { PATIENT_PAUSE_MS, PTT_TAIL_MS, speakerGate } from './speaker_gate.mjs';"), true);
  }
  if (existsSync(new URL('model_graph.mjs', base))) {
    const sessionSrc = readFileSync(new URL('session.mjs', base), 'utf8');
    assert.equal(sessionSrc.includes("import { createSessionGraph, resolveTopology } from './model_graph.mjs';"), true);
  }
});
