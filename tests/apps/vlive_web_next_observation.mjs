// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Surgical mock-duplex verification for capability-driven `function_call_output_continuation: "next_observation"`
// (MiniCPM-o 5.5 #12930 duplex tool continuation vs Qwen3-Omni explicit `response.create`).
import assert from 'node:assert/strict';
import { beforeEach, mock, test } from 'node:test';

import { HEIGHT, WIDTH } from '../../apps/vlive/web/lib/canvas.mjs';
import { activeModel, clicking, selectModel } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/runtime/live_loop.mjs';
import { Session } from '../../apps/vlive/web/runtime/session.mjs';
import { form } from '../../apps/vlive/web/tasks/form/form.mjs';
import { HOLD_MS, Screen, squares } from '../../apps/vlive/web/tasks/squares/screen.mjs';

beforeEach(() => {
  mock.timers.reset();
});

function coordFor(square) {
  return JSON.stringify({ coordinate: [(square.x * 1000) / WIDTH, (square.y * 1000) / HEIGHT] });
}

test('next_observation duplex continuation: 1st click -> function_call_output -> moved observation frame -> 2nd click sends 0 response.create messages', () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  const [sent, notes] = [[], []];
  let agent;
  const screen = new Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    screen,
    send: (event) => sent.push(event),
    screenshot: () => 'data:image/jpeg;base64,FRAME',
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end: () => {},
    restart: () => {},
  });
  agent.setCapabilities({
    tool_mode: 'declared',
    supports_image_input: true,
    function_call_output_continuation: 'next_observation',
  });
  agent.start();
  for (const { item } of sent.filter((ev) => ev.item?.type === 'message')) {
    agent.handle({ type: 'conversation.item.created', item });
  }
  sent.length = 0;

  // User speaks; duplex server initiates Turn-1 response directly from live audio
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 600 });

  // 1st click from duplex server
  agent.handle({ type: 'response.created' });
  agent.handle({
    type: 'response.output_item.done',
    item: { type: 'function_call', name: 'click', call_id: 'call_1', arguments: coordFor(screen.squares.blue) },
  });
  agent.handle({ type: 'response.done', response: { status: 'completed' } });

  // Immediately after 1st click, only function_call_output is sent while square is moving
  assert.deepEqual(sent.map((e) => e.item?.type ?? e.type), ['function_call_output']);

  // Square finishes moving -> moved observation frame is sent WITHOUT response.create!
  mock.timers.tick(HOLD_MS);
  assert.deepEqual(sent.map((e) => e.item?.type ?? e.type), ['function_call_output', 'message']);
  assert.equal(sent.filter((e) => e.type === 'response.create').length, 0);

  // Mock duplex server admits the moved observation frame and automatically emits 2nd click
  const movedFrameItem = sent.find((e) => e.item?.type === 'message').item;
  agent.handle({ type: 'conversation.item.created', item: movedFrameItem });
  agent.handle({ type: 'response.created' });
  agent.handle({
    type: 'response.output_item.done',
    item: { type: 'function_call', name: 'click', call_id: 'call_2', arguments: coordFor(screen.squares.blue) },
  });
  agent.handle({ type: 'response.done', response: { status: 'completed' } });

  mock.timers.tick(HOLD_MS);
  assert.deepEqual(
    sent.map((e) => e.item?.type ?? e.type),
    ['function_call_output', 'message', 'function_call_output', 'message'],
  );
  assert.equal(sent.filter((e) => e.type === 'response.create').length, 0, '0 client response.create messages across multi-click duplex continuation');
  assert.deepEqual(notes.filter((r) => r.kind === 'click').map((r) => r.outcome), ['hit', 'hit']);
  agent.stop();
});

test('Session.#begin forwards capabilities.function_call_output_continuation over WebSocket into live_loop Agent', async () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  const [prevWS, prevAC, prevAW, prevNav] = [globalThis.WebSocket, globalThis.AudioContext, globalThis.AudioWorkletNode, globalThis.navigator];
  const sockets = [];
  class FakeWebSocket {
    static OPEN = 1;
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
    createMediaStreamSource() { return { connect: () => ({ connect() {} }) }; }
    close() { this.state = 'closed'; }
  };
  globalThis.AudioWorkletNode = class {
    port = { onmessage: null };
    disconnect() {}
  };
  try {
    let session;
    const screen = new Screen({ onMoved: () => session?.agent?.screenMoved() });
    screen.task = squares;
    session = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 },
      screen,
      task: squares,
      pointer: null,
      inSidePanel: false,
      screenshot: () => 'data:image/jpeg;base64,WSFRAME',
      status() {},
      note() {},
      idle() {},
      onEnd() {},
      isReplaced: () => false,
    });
    await session.open('http://127.0.0.1:8099');
    const ws = sockets[0];
    assert.ok(ws, 'Session.open must open a WebSocket');
    ws.onopen();
    ws.onmessage({
      data: JSON.stringify({
        type: 'session.created',
        session: {
          capabilities: {
            tool_mode: 'declared',
            supports_image_input: true,
            function_call_output_continuation: 'next_observation',
          },
        },
      }),
    });
    for (const ev of ws.sent.filter((e) => e.item?.type === 'message')) {
      ws.onmessage({ data: JSON.stringify({ type: 'conversation.item.created', item: ev.item }) });
    }
    ws.sent.length = 0;

    // 1st click -> function_call_output -> moved observation frame -> 2nd click over Session WebSocket
    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 }) });
    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 400 }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.created' }) });
    ws.onmessage({
      data: JSON.stringify({
        type: 'response.output_item.done',
        item: { type: 'function_call', name: 'click', call_id: 'ws_c1', arguments: coordFor(screen.squares.red) },
      }),
    });
    ws.onmessage({ data: JSON.stringify({ type: 'response.done', response: { status: 'completed' } }) });
    mock.timers.tick(HOLD_MS);

    const movedMsg = ws.sent.find((e) => e.item?.type === 'message');
    assert.ok(movedMsg, 'expected moved observation frame after function_call_output');
    ws.onmessage({ data: JSON.stringify({ type: 'conversation.item.created', item: movedMsg.item }) });
    ws.onmessage({ data: JSON.stringify({ type: 'response.created' }) });
    ws.onmessage({
      data: JSON.stringify({
        type: 'response.output_item.done',
        item: { type: 'function_call', name: 'click', call_id: 'ws_c2', arguments: coordFor(screen.squares.red) },
      }),
    });
    ws.onmessage({ data: JSON.stringify({ type: 'response.done', response: { status: 'completed' } }) });
    mock.timers.tick(HOLD_MS);

    const wireKinds = ws.sent.filter((e) => e.type !== 'session.close').map((e) => e.item?.type ?? e.type);
    assert.deepEqual(wireKinds, ['function_call_output', 'message', 'function_call_output', 'message']);
    assert.equal(ws.sent.filter((e) => e.type === 'response.create').length, 0);
    session.end('done');
  } finally {
    globalThis.WebSocket = prevWS;
    globalThis.AudioContext = prevAC;
    globalThis.AudioWorkletNode = prevAW;
    Object.defineProperty(globalThis, 'navigator', { value: prevNav, configurable: true });
  }
});

test('default session capabilities preserve explicit response.create continuation for Qwen3-Omni parity', () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  const sent = [];
  let agent;
  const screen = new Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    screen,
    send: (event) => sent.push(event),
    screenshot: () => 'data:image/jpeg;base64,DEFAULT',
    note() {},
    end() {},
    restart() {},
  });
  agent.setCapabilities({ tool_mode: 'declared', supports_image_input: true });
  agent.start();
  for (const { item } of sent.filter((ev) => ev.item?.type === 'message')) {
    agent.handle({ type: 'conversation.item.created', item });
  }
  sent.length = 0;

  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 });
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 500 });
  agent.handle({ type: 'response.created' });
  agent.handle({
    type: 'response.output_item.done',
    item: { type: 'function_call', name: 'click', call_id: 'q_1', arguments: coordFor(screen.squares.blue) },
  });
  agent.handle({ type: 'response.done', response: { status: 'completed' } });
  mock.timers.tick(HOLD_MS);

  assert.deepEqual(sent.map((e) => e.item?.type ?? e.type), ['function_call_output', 'message', 'response.create']);
  agent.stop();
});

test('Sample-accurate 50/50 duplex video-frame clock (with mid-unit staged frames & moving guard) and response_id barge-in cancellation guard', () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  let frameNo = 0;
  let agent;
  const [sent, notes] = [[], []];
  const screen = new Screen({ onMoved: () => agent.screenMoved() });
  agent = new Agent({
    screen,
    task: squares,
    send: (ev) => sent.push(ev),
    screenshot: () => `data:image/jpeg;base64,F_${++frameNo}`,
    note: (kind, fields) => notes.push({ kind, ...fields }),
    end() {},
    restart() {},
  });
  agent.setCapabilities({
    tool_mode: 'declared',
    supports_image_input: false,
    optional_input_modalities: ['audio', 'video'],
    chunk_period_ms: 1000,
    function_call_output_continuation: 'next_observation',
  });
  agent.start();

  // Simulate 1,563 chunks of 512 samples (32 ms @ 16 kHz = 50 full 16,000-sample units), with a mid-unit staged frame
  let [bufSamples, unitIdx] = [0, 0];
  const frameQueue = [];
  const unitFrames = [];
  for (let i = 1; i <= 1563; i += 1) {
    if (i === 410) {
      // Mid-unit layout change stages an intermediate frame without resetting the 1s sample accumulator
      screen.layout += 1;
      agent.screenMoved();
    }
    const frames = agent.takeVideoFrames(32);
    if (frames?.length) frameQueue.push(frames);
    bufSamples += 512;
    if (bufSamples >= 16000) {
      bufSamples -= 16000;
      unitIdx += 1;
      const attached = frameQueue.length ? frameQueue.shift() : [];
      unitFrames.push(attached.length);
    }
  }
  assert.equal(unitIdx, 50);
  assert.equal(unitFrames.filter((n) => n >= 1).length, 50, 'All 50/50 1-second units (including unit 43) must carry a video frame');

  // Cancelled response_A late function_call arriving during active response_B must dispatch 0 hits
  agent.handle({ type: 'response.created', response: { id: 'resp_A' } });
  const staleClickA = {
    type: 'response.output_item.done',
    response_id: 'resp_A',
    item: { type: 'function_call', name: 'click', call_id: 'call_A', arguments: coordFor(screen.squares.blue) },
  };
  agent.handle({ type: 'input_audio_buffer.speech_started', audio_start_ms: 1024 });
  agent.handle({ type: 'response.done', response: { id: 'resp_A', status: 'cancelled' } });
  agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 1500 });
  agent.handle({ type: 'response.created', response: { id: 'resp_B' } });
  agent.handle(staleClickA);
  assert.equal(screen.moving, false, 'Late function_call from cancelled resp_A must not click square during resp_B');
  assert.equal(notes.filter((n) => n.kind === 'click').length, 0);

  // Active response_B function_call succeeds, and takeVideoFrames returns null while screen.moving === true
  agent.handle({
    type: 'response.output_item.done',
    response_id: 'resp_B',
    item: { type: 'function_call', name: 'click', call_id: 'call_B', arguments: coordFor(screen.squares.blue) },
  });
  assert.equal(screen.moving, true);
  assert.equal(agent.takeVideoFrames(32), null, 'Must skip unstable video frames while screen.moving === true');
  assert.deepEqual(notes.filter((n) => n.kind === 'click').map((n) => n.outcome), ['hit']);
  agent.stop();
});

test('MiniCPM-o 5.5 #12930 native-turn duplex E2E: auto_response, video_frames only (0 response.create & 0 message items), standalone 0-HTTP guard, worker HTTP routing, and queued cancellation', async () => {
  mock.timers.enable({ apis: ['setTimeout'] });
  const [prevWS, prevAC, prevAW, prevNav, prevFetch] = [
    globalThis.WebSocket, globalThis.AudioContext, globalThis.AudioWorkletNode, globalThis.navigator, globalThis.fetch,
  ];
  const [sockets, httpCalls] = [[], []];
  let micPort = null;
  class FakeWebSocket {
    static OPEN = 1;
    readyState = 1;
    bufferedAmount = 0;
    sent = [];
    constructor(url) { this.url = url; sockets.push(this); }
    send(raw) { this.sent.push(JSON.parse(raw)); }
    close() { this.readyState = 3; }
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
    createMediaStreamSource() { return { connect: () => ({ connect() {} }) }; }
    close() { this.state = 'closed'; }
  };
  globalThis.AudioWorkletNode = class {
    constructor() { this.port = { onmessage: null }; micPort = this.port; }
    disconnect() {}
  };
  globalThis.fetch = async (url, init) => {
    httpCalls.push({ url: String(url), body: init?.body ? JSON.parse(init.body) : null });
    return {
      ok: true,
      async json() {
        return { choices: [{ message: { role: 'assistant', content: '<think>ok</think><tool_call><function=request><parameter=kind>stop_request</parameter></function></tool_call>' } }] };
      },
    };
  };

  // Exact upstream #12930 MiniCPMO55DuplexPlugin.capabilities().as_dict() wire shape (where supports_chat_completions is omitted from as_dict)
  const minicpm55Caps = {
    tool_mode: 'declared',
    supports_model_native_turn_policy: true,
    supports_image_input: false,
    supports_text_only_turn: false,
    required_input_modalities: [],
    optional_input_modalities: ['audio', 'video'],
    input_modes: ['append_audio_chunk'],
    function_call_output_continuation: 'next_observation',
    chunk_period_ms: 1000,
  };

  try {
    // 1. Standalone #12930 duplex session (even when activeModel() is still default qwen_omni, run.model is openbmb/MiniCPM-o-5_5)
    selectModel('qwen_omni');
    assert.equal(activeModel().id, 'qwen_omni');
    let session;
    const notes = [];
    const screen = new Screen({ onMoved: () => session?.agent?.screenMoved() });
    screen.task = squares;
    session = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 },
      screen,
      task: squares,
      pointer: null,
      inSidePanel: false,
      screenshot: () => 'data:image/jpeg;base64,LIVE55',
      status() {},
      note: (kind, fields) => notes.push({ kind, ...fields }),
      idle() {},
      onEnd() {},
      isReplaced: () => false,
    });
    await session.open('ws://127.0.0.1:8099');
    const ws = sockets[0];
    ws.onopen();
    assert.equal(ws.sent[0].session.extra_body.auto_response, true, 'sessionUpdate must resolve auto_response: true from run.model');
    ws.onmessage({ data: JSON.stringify({ type: 'session.created', session: { capabilities: minicpm55Caps } }) });
    assert.equal(session.ready, true);
    assert.equal(session.visualTransport, 'audio_paired_video_frames');

    // User speaks; standalone duplex session fires 0 HTTP /v1/chat/completions requests, 0 response.create, and 0 type:'message' items
    micPort.onmessage({ data: new Int16Array(512).fill(5).buffer });
    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_started', audio_start_ms: 0 }) });
    ws.onmessage({ data: JSON.stringify({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: 500 }) });
    mock.timers.tick(2500);
    assert.equal(httpCalls.length, 0, 'Standalone #12930 duplex session must fire 0 HTTP /v1/chat/completions calls');

    ws.onmessage({ data: JSON.stringify({ type: 'response.created', response: { id: 'r55_1' } }) });
    ws.onmessage({
      data: JSON.stringify({
        type: 'response.output_item.done',
        response_id: 'r55_1',
        item: { type: 'function_call', name: 'click', call_id: 'c55_1', arguments: coordFor(screen.squares.blue) },
      }),
    });
    ws.onmessage({ data: JSON.stringify({ type: 'response.done', response: { id: 'r55_1', status: 'completed' } }) });
    mock.timers.tick(HOLD_MS);
    micPort.onmessage({ data: new Int16Array(512).fill(5).buffer });
    // Even if server stays in <|listen|> for 12s, 0 response.create and 0 message items are emitted
    mock.timers.tick(12_000);
    assert.equal(ws.sent.filter((e) => e.type === 'response.create').length, 0, '0 response.create messages across Turn 1 and stalled continuation');
    assert.equal(ws.sent.filter((e) => e.item?.type === 'message').length, 0, '0 conversation.item.create message items when supports_text_only_turn is false');
    assert.equal(ws.sent.some((e) => e.type === 'input_audio_buffer.append' && Array.isArray(e.video_frames)), true);
    session.end('done');

    // 2. Hybrid #12930 duplex primary (:8099) + #76852 HTTP worker (:8098) routes side-channel HTTP questions to worker
    let hybridSession;
    const screen2 = new Screen({ onMoved: () => hybridSession?.agent?.screenMoved() });
    screen2.task = squares;
    hybridSession = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 },
      worker: { server: 'http://127.0.0.1:8098', model: 'openbmb/MiniCPM-o-5_5-AWQ', adapter: '' },
      screen: screen2,
      task: squares,
      pointer: null,
      inSidePanel: false,
      screenshot: () => 'data:image/jpeg;base64,HYBRID55',
      status() {},
      note() {},
      idle() {},
      onEnd() {},
      isReplaced: () => false,
    });
    await hybridSession.open('ws://127.0.0.1:8099');
    const ws2 = sockets[1];
    ws2.onopen();
    ws2.onmessage({ data: JSON.stringify({ type: 'session.created', session: { capabilities: { ...minicpm55Caps, supports_chat_completions: false } } }) });
    const ans = await hybridSession.questions.answer(clicking, [new ArrayBuffer(320)], new AbortController().signal);
    assert.deepEqual(ans, { kind: 'stop' });
    assert.equal(httpCalls.at(-1)?.url, 'http://127.0.0.1:8098/v1/chat/completions');
    assert.equal(httpCalls.at(-1)?.body?.model, 'openbmb/MiniCPM-o-5_5-AWQ');
    assert.deepEqual(httpCalls.at(-1)?.body?.chat_template_kwargs, { enable_thinking: false });
    hybridSession.end('done');

    // 3. Queued unexecuted step on held form is cancelled when response ends as cancelled/failed, and untagged late call is rejected
    const formScreen = new form.Screen({ onMoved() {} });
    formScreen.task = form;
    const formNotes = [];
    const formAgent = new Agent({
      screen: formScreen,
      task: form,
      send() {},
      screenshot: () => 'data:image/jpeg;base64,FORM',
      note: (k, f) => formNotes.push({ k, ...f }),
      end() {},
      restart() {},
    });
    formAgent.setCapabilities(minicpm55Caps);
    formAgent.start();
    formAgent.handle({ type: 'response.created', response: { id: 'held_old' } });
    formAgent.hold(200);
    formAgent.handle({
      type: 'response.output_item.done',
      response_id: 'held_old',
      item: { type: 'function_call', call_id: 'fc_held', name: 'type_text', arguments: JSON.stringify({ field: 'name', text: 'Ann' }) },
    });
    formAgent.handle({ type: 'response.done', response: { id: 'held_old', status: 'cancelled' } });
    // Late untagged function_call after tagged response cancellation must also be rejected
    formAgent.handle({
      type: 'response.output_item.done',
      item: { type: 'function_call', call_id: 'fc_untagged', name: 'type_text', arguments: JSON.stringify({ field: 'city', text: 'Rome' }) },
    });
    mock.timers.tick(250);
    assert.equal(formScreen.values.Name, '', 'Cancelled response queued type_text must not mutate form after hold expires');
    assert.equal(formScreen.values.City, '', 'Untagged late function_call after tagged session cancellation must be rejected');
    assert.deepEqual(formNotes.filter((n) => n.k === 'type_text').map((n) => n.outcome), ['cancelled']);
    formAgent.stop();

    // 4. Duplex 24 kHz audio output (`minicpmo_5_5_audio.yaml` / `supported_output_modalities: ['audio', 'text']`) vs thinker-only (`['text']`)
    const playedWavs = [];
    const audioNotes = [];
    const screen3 = new Screen({ onMoved() {} });
    screen3.task = squares;
    const audioSession = new Session({
      run: { model: 'openbmb/MiniCPM-o-5_5', pace: 0 },
      screen: screen3,
      task: squares,
      pointer: null,
      inSidePanel: false,
      readAloud: true,
      loadAudio: (wav) => {
        playedWavs.push(wav);
        const obj = { onpause: null, async play() { setTimeout(() => obj.onpause?.(), 0); }, pause() {} };
        return obj;
      },
      screenshot: () => 'data:image/jpeg;base64,AUDIO55',
      status() {},
      note: (k, f) => audioNotes.push({ k, ...f }),
      idle() {},
      onEnd() {},
      isReplaced: () => false,
    });
    await audioSession.open('ws://127.0.0.1:8099');
    const ws3 = sockets[2];
    ws3.onopen();
    assert.deepEqual(ws3.sent[0].session.modalities, ['text'], 'Initial session.update must open with text modality so thinker-only servers never reject');
    ws3.onmessage({
      data: JSON.stringify({
        type: 'session.created',
        session: { capabilities: { ...minicpm55Caps, supported_output_modalities: ['audio', 'text'] } },
      }),
    });
    const audioUpgrade = ws3.sent.find((e, idx) => idx > 0 && e.type === 'session.update');
    assert.deepEqual(audioUpgrade?.session?.modalities, ['text', 'audio'], 'Audio-capable duplex server upgrades to [text, audio] when readAloud is enabled');

    const pcm24k = new Int16Array(480).fill(1200);
    const pcmB64 = btoa(String.fromCharCode(...new Uint8Array(pcm24k.buffer)));
    ws3.onmessage({ data: JSON.stringify({ type: 'response.created', response: { id: 'ra_1' } }) });
    ws3.onmessage({ data: JSON.stringify({ type: 'response.output_audio.delta', response_id: 'ra_1', delta: pcmB64 }) });
    ws3.onmessage({ data: JSON.stringify({ type: 'response.output_audio_transcript.delta', response_id: 'ra_1', delta: 'Clicked blue.' }) });
    ws3.onmessage({ data: JSON.stringify({ type: 'response.done', response: { id: 'ra_1', status: 'completed' } }) });
    assert.equal(audioNotes.some((n) => n.k === 'duplex_audio' && n.sample_rate_hz === 24000 && n.bytes === 960), true);
    assert.equal(playedWavs.length, 1, 'Completed 24 kHz duplex audio response must encode WAV and invoke loadAudio');
    const wavHeader = Uint8Array.from(atob(playedWavs[0].slice(0, 64)), (c) => c.charCodeAt(0));
    const wavRate = new DataView(wavHeader.buffer).getUint32(24, true);
    assert.equal(wavRate, 24000, 'Encoded duplex WAV header must use 24 kHz output sample rate');
    audioSession.end('done');
  } finally {
    selectModel('qwen_omni');
    globalThis.WebSocket = prevWS;
    globalThis.AudioContext = prevAC;
    globalThis.AudioWorkletNode = prevAW;
    globalThis.fetch = prevFetch;
    Object.defineProperty(globalThis, 'navigator', { value: prevNav, configurable: true });
  }
});
