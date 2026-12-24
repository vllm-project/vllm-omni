const assert = require('node:assert/strict');
const { test } = require('node:test');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');
const root = path.resolve(__dirname, '../../examples/online_serving/realtime_web/app/static');
const context = vm.createContext({ URL, btoa: value => Buffer.from(value, 'binary').toString('base64') });
for (const name of ['common', 'minicpm_native', 'qwen3_turn', 'aura_ptt', 'joyai_turn', 'personaplex_native']) {
  vm.runInContext(fs.readFileSync(path.join(root, `profiles/${name}.js`), 'utf8'), context);
}
const profiles = context.OmniRealtimeProfiles;
const plain = (value) => JSON.parse(JSON.stringify(value));
const config = { model: 'Qwen/Qwen3-Omni-30B-A3B-Instruct', realtimePath: 'v1/realtime' };

test('PersonaPlex configures native duplex and sends exact float32 frames across capture chunks', () => {
  const profile = profiles['personaplex-native']();
  const url = new URL(profile.url({}, 'https://localhost/'));
  assert.equal(url.searchParams.get('duplex'), '1');
  assert.equal(url.searchParams.get('autostart'), '0');
  const [update] = profile.initialMessages({}, 'Help plan a trip.');
  assert.equal(update.session.model, 'nvidia/personaplex-7b-v1');
  assert.equal(update.session.instructions, 'Help plan a trip.');
  assert.equal(update.session.output_audio_format, 'pcm16');
  assert.equal(update.session.turn_detection, null);
  assert.equal(profile.appendMessages(new Int16Array(1000).fill(16384)).length, 0);
  const events = profile.appendMessages(new Int16Array(3000).fill(-16384));
  assert.equal(events.length, 2);
  for (const event of events) {
    assert.equal(event.format, 'pcm_f32le');
    assert.equal(event.sample_rate_hz, 24000);
    assert.equal(Buffer.from(event.audio, 'base64').length, 1920 * 4);
  }
  const first = Buffer.from(events[0].audio, 'base64');
  assert.equal(first.readFloatLE(0), 0.5);
  assert.equal(first.readFloatLE(1000 * 4), -0.5);
  profile.initialMessages({}, 'New session.');
  assert.equal(profile.appendMessages(new Int16Array(1760)).length, 0);
  assert.equal(profile.appendMessages(new Int16Array(160)).length, 1);
  assert.deepEqual(plain(profile.commitMessages()), []);
});

test('PersonaPlex caption grouping uses audio time and resets at a new response', () => {
  const profile = profiles['personaplex-native']();
  const text = (response_id, delta) => profile.mapEvent({ type: 'response.output_audio_transcript.delta', response_id, delta });
  assert.equal(text('r1', 'Hello').newTranscript, true);
  assert.equal(text('r1', ' there.').newTranscript, false);
  profile.mapEvent({ type: 'response.created', response: { id: 'r2' } });
  const next = text('r2', 'Hello');
  assert.equal(next.newTranscript, true);
  assert.equal(next.transcriptId, 'r2:caption-1');
  assert.equal(profile.mapEvent({ type: 'response.output_audio_transcript.done', response_id: 'r2', transcript: 'Hello' }).text, 'Hello');
});

test('PersonaPlex final captions preserve raw streamed spaces and Unicode offsets', () => {
  const profile = profiles['personaplex-native']();
  profile.mapEvent({ type: 'response.created', response: { id: 'r1' } });
  const prefix = ' Hello 🌍.';
  const suffix = ' Again.';
  profile.mapEvent({ type: 'response.output_audio_transcript.delta', response_id: 'r1', delta: prefix });
  profile.mapEvent({ type: 'response.output_audio.delta', response_id: 'r1',
    sample_rate_hz: 24000, delta: Buffer.alloc(2400 * 24 * 2).toString('base64') });
  profile.mapEvent({ type: 'response.output_audio_transcript.delta', response_id: 'r1', delta: suffix });
  const final = profile.mapEvent({ type: 'response.output_audio_transcript.done', response_id: 'r1',
    transcript: prefix + suffix });
  assert.equal(final.text, suffix);
  assert.equal(final.transcriptId, 'r1:caption-2');
});

test('MiniCPM keeps native flags, reference voice, camera, acknowledgements and no commits', () => {
  const native = profiles['minicpm-native']();
  const url = new URL(native.url({ ...config, model: 'MiniCPM' }, 'https://localhost/ui/'));
  assert.equal(url.protocol, 'wss:');
  assert.equal(url.searchParams.get('duplex'), '1');
  assert.equal(url.searchParams.has('native_duplex'), false);
  const [update] = native.initialMessages({ refAudio: 'data:audio/wav;base64,AA==' }, 'Prompt');
  assert.equal(update.session.ref_audio, 'data:audio/wav;base64,AA==');
  assert.equal(update.session.extra_body.native_duplex, undefined);
  assert.equal(update.session.instructions, 'Prompt');
  assert.deepEqual(plain(native.commitMessages()), []);
  assert.equal(native.append('PCM', 'JPEG').video_frames[0], 'JPEG');
  assert.equal(native.ack('r1', 200).type, 'playback.ack');
  assert.equal(native.halfDuplex, false);
});

test('manual turns use standard Realtime events and keep one session', () => {
  const manual = profiles['qwen3-turn'](config);
  const [update] = plain(manual.initialMessages(config, 'help'));
  assert.equal(update.type, 'session.update');
  assert.deepEqual(update.session, {
    type: 'realtime',
    model: config.model,
    audio: { input: {
      format: { type: 'audio/pcm', rate: 24000 },
      turn_detection: null,
    } },
    instructions: 'help',
  });
  assert.equal(manual.readyEvent, 'session.updated');
  assert.equal(manual.inputSampleRate, 24000);
  assert.deepEqual(plain(manual.append('PCM')), { type: 'input_audio_buffer.append', audio: 'PCM' });
  assert.deepEqual(plain(manual.commitMessages()), [
    { type: 'input_audio_buffer.commit' },
    { type: 'response.create' },
  ]);
  assert.equal(manual.reconnectEachTurn, undefined);
  assert.equal(manual.mapEvent({ type: 'response.output_audio.delta', delta: 'PCM' }).event.delta, 'PCM');
  assert.equal(manual.mapEvent({ type: 'response.output_audio.done' }).kind, 'drain');
  assert.equal(manual.mapEvent({ type: 'response.done' }).kind, 'done');
  assert.equal(manual.mapEvent({ type: 'response.output_audio_transcript.delta', delta: 'hello' }).role, 'assistant');
  assert.equal(manual.mapEvent({ type: 'input_audio_buffer.cleared' }).kind, 'ignore');
  assert.equal(manual.mapEvent({ type: 'transcription.delta', delta: 'hello' }).kind, 'ignore');
});

test('Qwen enables camera and playback ACK only for the duplex VAD profile', () => {
  for (const turnMode of ['manual', 'vad']) {
    const p = profiles['qwen3-turn']({ ...config, turnMode });
    const url = new URL(p.url({ ...config, realtimePath: 'wss://backend/v1/realtime?native_duplex=1&minicpmo45_native_duplex=1' }, 'http://localhost/'));
    assert.equal(url.protocol, 'wss:');
    assert.equal(url.searchParams.get('duplex'), turnMode === 'vad' ? '1' : '0');
    assert.equal(url.searchParams.has('native_duplex'), false);
    assert.equal(url.searchParams.has('minicpmo45_native_duplex'), false);
    assert.equal(p.append('PCM', 'JPEG').video_frames, undefined);
    assert.equal(plain(p.imageMessages('JPEG')).length, turnMode === 'vad' ? 1 : 0);
    assert.equal(p.ack('r', 100)?.type || null, turnMode === 'vad' ? 'playback.ack' : null);
    assert.equal(p.camera, turnMode === 'vad');
    assert.equal(p.mapEvent({ type: 'response.listen' }).kind, 'ignore');
  }
});

test('VAD uses nested format and interruptible endpoint detection', () => {
  const vad = profiles['qwen3-turn']({ ...config, turnMode: 'vad' });
  const [update] = vad.initialMessages(config, 'help');
  assert.equal(update.session.type, undefined);
  assert.equal(update.session.overlap_policy, 'barge_in_on_speech');
  assert.equal(update.session.instructions, 'help');
  assert.deepEqual(plain(update.session.audio.input), {
    format: { type: 'audio/pcm', rate: 24000 },
    turn_detection: { type: 'server_vad', threshold: 0.5, prefix_padding_ms: 300,
      silence_duration_ms: 500, create_response: true, interrupt_response: true },
  });
  assert.equal(update.session.extra_body, undefined);
  assert.deepEqual(plain(vad.commitMessages()), []);
  assert.equal(vad.mapEvent({ type: 'response.audio.done' }).kind, 'drain');
  assert.equal(vad.mapEvent({ type: 'response.done' }).kind, 'done');
  assert.equal(vad.mapEvent({ type: 'response.output_text.delta', delta: 'hello' }).text, 'hello');
  assert.equal(vad.mapEvent({ type: 'error', error: { code: 'input_backpressure' } }).kind, 'backpressure');
  assert.equal(vad.mapEvent({ type: 'input_audio_buffer.cleared' }).kind, 'backpressure');
  assert.match(vad.mapEvent({ type: 'error', code: 'unsupported', error: 'Unavailable' }).message, /session_mode: duplex/);
  assert.match(vad.mapEvent({ type: 'error', code: 'server_vad_initialization_failed' }).message, /Silero/);
});

test('Qwen semantic VAD is explicit and reports its extra dependency and latency', () => {
  const semantic = profiles['qwen3-turn']({ ...config, turnMode: 'semantic_vad' });
  const [update] = plain(semantic.initialMessages(config, 'help'));
  assert.deepEqual(update.session.audio.input.turn_detection, {
    type: 'semantic_vad', eagerness: 'high', create_response: true, interrupt_response: true,
  });
  assert.equal(new URL(semantic.url(config, 'https://localhost/')).searchParams.get('duplex'), '1');
  assert.match(semantic.description, /Smart Turn/);
  assert.match(semantic.description, /300 ms/);
  assert.match(semantic.description, /2 s/);
  const error = semantic.mapEvent({ type: 'error', error: { code: 'semantic_vad_unavailable', message: 'Missing model' } });
  assert.equal(error.kind, 'error');
  assert.equal(error.fatal, true);
  assert.match(error.message, /Smart Turn/);
  assert.match(error.message, /--vad/);
});

function shell(profileName, turnMode = 'manual', options = {}) {
  const elements = new Map();
  class Element {
    constructor() {
      this.style = {}; this.listeners = {}; this.children = []; this.value = ''; this.textContent = '';
      this.classList = { add() {}, remove() {}, toggle() {} };
      this.videoWidth = 0; this.videoHeight = 0;
    }
    get readyState() { return this.videoWidth && this.videoHeight ? 2 : 0; }
    getContext() { return { drawImage() {} }; }
    toDataURL() { return 'data:image/jpeg;base64,FRAME'; }
    addEventListener(name, callback) { this.listeners[name] = callback; }
    closest(selector) { return selector === '.call-stage' ? callStage : null; }
    toggleAttribute() {}
    setAttribute() {}
    append(...children) { this.children.push(...children); }
    appendChild(child) { this.children.push(child); }
    replaceChildren() { this.children = []; }
    remove() {}
    play() { return Promise.resolve(); }
  }
  const callStage = new Element();
  const document = {
    getElementById(id) { if (!elements.has(id)) elements.set(id, new Element()); return elements.get(id); },
    createElement() { return new Element(); },
  };
  const timers = new Map();
  const windowListeners = new Map();
  let timerId = 0;
  const sockets = [];
  const nodes = [];
  const mediaRequests = [];
  class Socket {
    static OPEN = 1;
    constructor() {
      this.readyState = 1; this.sent = []; sockets.push(this);
      queueMicrotask(() => {
        this.onopen?.();
        if (!options.silent) this.onmessage?.({ data: JSON.stringify(options.error || { type: 'session.updated' }) });
      });
    }
    send(value) { this.sent.push(JSON.parse(value)); }
    close() { this.readyState = 3; this.onclose?.({ code: 1000 }); }
  }
  class AudioContext {
    constructor(options) { this.sampleRate = options.sampleRate; this.audioWorklet = { addModule: async () => {} }; this.destination = {}; }
    createMediaStreamSource() { return { connect() {} }; }
    createGain() { return { gain: {}, connect() {} }; }
    decodeAudioData(bytes) { return options.decodeAudioData(bytes); }
    async resume() {}
    async close() {}
  }
  class AudioWorkletNode {
    constructor(_context, name) {
      this.name = name; this.sent = []; nodes.push(this);
      this.port = { postMessage: (message) => { this.sent.push(message); this.player?.handleMessage(message); } };
      if (options.realPlayback && name === 'fullduplex-pcm-playback') {
        let Playback;
        const node = this;
        const worker = vm.createContext({
          sampleRate: 24000,
          AudioWorkletProcessor: class {
            constructor() { this.port = { postMessage: message => queueMicrotask(() => node.port.onmessage?.({ data: message })) }; }
          },
          registerProcessor: (_name, cls) => { Playback = cls; },
        });
        vm.runInContext(fs.readFileSync(path.join(root, 'playback_worklet.js'), 'utf8'), worker);
        this.player = new Playback();
      }
    }
    connect(target) { return target; }
  }
  const ctx = vm.createContext({
    URL, AbortController, document, AudioContext, AudioWorkletNode, WebSocket: Socket,
    getComputedStyle: () => ({ objectFit: 'contain' }),
    HTMLMediaElement: { HAVE_CURRENT_DATA: 2 },
    ResizeObserver: class { observe() {} },
    navigator: { mediaDevices: {
      ...options.mediaDevices,
      async getUserMedia(constraints) {
        mediaRequests.push(constraints);
        return options.mediaDevices?.getUserMedia(constraints) ?? { getTracks: () => [{ stop() {} }], getVideoTracks: () => [] };
      },
    } },
    location: { href: 'https://localhost/' },
    OMNI_REALTIME_CONFIG: { ...config, profile: profileName, turnMode, speechInput: options.speechInput },
    addEventListener(name, callback) { windowListeners.set(name, callback); },
    setTimeout(fn, ms) { const id = ++timerId; timers.set(id, { fn, ms, interval: false }); return id; },
    clearTimeout(id) { timers.delete(id); },
    setInterval(fn, ms) { const id = ++timerId; timers.set(id, { fn, ms, interval: true }); return id; },
    clearInterval(id) { timers.delete(id); },
    btoa: (value) => Buffer.from(value, 'binary').toString('base64'),
    atob: (value) => Buffer.from(value, 'base64').toString('binary'),
  });
  ctx.window = ctx;
  for (const name of ['common', 'minicpm_native', 'qwen3_turn', 'aura_ptt', 'joyai_turn', 'personaplex_native']) {
    vm.runInContext(fs.readFileSync(path.join(root, `profiles/${name}.js`), 'utf8'), ctx);
  }
  // Expose closure controls only in the test VM; production has no test API.
  const source = fs.readFileSync(path.join(root, 'app.js'), 'utf8').replace(/\}\)\(\);\s*$/, `
    globalThis.testUI = { startSession, stopSession, startCamera, stopCamera, switchCamera, handleEvent, playbackDrained,
      microphoneUploadEnabled, flushCapture, setPttHeld, toggleMute, awaitQueue: () => audioChain,
      capture(samples = [100, 200]) { pendingCapture.push(new Int16Array(samples)); },
      pendingCaptureLength() { return pendingCapture.length; },
      setPendingFrame(frame) { cameraPendingFrame = frame; if (profile.stickyCamera) cameraLastFrame = frame; },
      queueVisionFrame(frame) { queueVisionFrame(frame); },
      visionFollowQueue() { return visionFollowQueue.slice(); },
      state() {
        return { running, connectionReady, assistantActive, pttHeld, turnSubmitted, visionTurnLocked,
          userVadActive, pendingVadInput, ignoreVadStartUntilCleared, cameraTimer,
          cameraStream: Boolean(cameraStream), playbackComplete };
      }
    };
  })();`);
  vm.runInContext(source, ctx);
  return { ui: ctx.testUI, elements, sockets, nodes, mediaRequests, windowListeners,
    timeout() { for (const timer of timers.values()) if (timer.ms === 15000) timer.fn(); },
    async echo() {
      for (const [id, timer] of timers) if (timer.ms === 300) { timers.delete(id); await timer.fn(); }
    },
    async turnWatchdog() {
      for (const [id, timer] of timers) if (timer.ms === 120000) { timers.delete(id); await timer.fn(); }
    },
    intervals() { return [...timers.values()].filter((timer) => timer.interval); },
    async until(promise) {
      let settled = false;
      const tracked = Promise.resolve(promise).finally(() => { settled = true; });
      for (let step = 0; step < 200 && !settled; step++) {
        await Promise.resolve();
        const waits = [...timers.entries()].filter(([, timer]) => timer.ms === 100 && !timer.interval);
        for (const [id, timer] of waits) {
          timers.delete(id);
          await timer.fn();
        }
      }
      await tracked;
    },
    waitingForCameraFrame() {
      return [...timers.values()].some(timer => timer.ms === 100 && !timer.interval);
    },
  };
}

test('switching cameras drops queued video and restores the previous lens on failure', async () => {
  const microphone = { stopped: false, stop() { this.stopped = true; } };
  let videoTrack;
  let rejectFront = false;
  const run = shell('aura-ptt', 'manual', {
    mediaDevices: {
      getSupportedConstraints: () => ({ facingMode: true }),
      enumerateDevices: async () => [{ kind: 'videoinput' }, { kind: 'videoinput' }],
      async getUserMedia({ audio, video }) {
        if (audio) return { getTracks: () => [microphone] };
        assert.ok(!videoTrack || videoTrack.stopped, 'release the previous camera before opening another');
        const facing = video.deviceId?.exact || video.facingMode?.exact || video.facingMode?.ideal;
        if (rejectFront && facing === 'user') throw Error('front camera unavailable');
        const track = {
          stopped: false,
          stop() { this.stopped = true; },
          getSettings: () => ({ facingMode: facing, deviceId: facing }),
        };
        videoTrack = track;
        return { getTracks: () => [track], getVideoTracks: () => [track] };
      },
    },
  });

  await run.ui.startSession();
  await run.ui.startCamera();
  const clips = () => run.sockets[0].sent.filter(event => event.video_frames?.length === 2);
  const commits = () => run.sockets[0].sent.filter(event => event.type === 'input_audio_buffer.commit');
  run.elements.get('cameraPreview').getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
  const boxes = () => run.elements.get('highlightLayer').children;
  async function deliverVision(turn, responseId, label) {
    await run.ui.handleEvent({ type: 'response.created', response_id: responseId });
    await run.ui.handleEvent({
      type: 'response.speak', response_id: responseId, metadata: { vllm_omni: { model_turn_id: turn } },
    });
    await run.ui.handleEvent({
      type: 'response.output_text.done', response_id: responseId,
      text: label + ' <|box_start|>(100,100),(500,500)<|box_end|>',
    });
  }
  run.ui.setPendingFrame('front-first');
  run.ui.flushCapture();
  run.ui.setPendingFrame('front-second');
  run.ui.flushCapture();
  await run.ui.handleEvent({
    type: 'input_audio_buffer.committed',
    event: { turn_id: 1, realtime_event_id: commits()[0].event_id },
  });
  run.ui.setPendingFrame('front');
  run.ui.flushCapture();
  assert.equal(clips().length, 1);
  const front = videoTrack;
  await run.ui.switchCamera();
  const rear = videoTrack;
  assert.equal(front.stopped, true);
  assert.equal(rear.getSettings().facingMode, 'environment');
  run.ui.setPendingFrame('rear-first');
  run.ui.flushCapture();
  assert.equal(clips().length, 1, 'a front and rear frame must not form one clip');
  run.ui.setPendingFrame('rear-second');
  run.ui.flushCapture();
  assert.deepEqual(clips().map(event => event.video_frames), [['front-first', 'front-second'], ['rear-first', 'rear-second']]);
  await run.ui.handleEvent({
    type: 'input_audio_buffer.committed',
    event: { turn_id: 2, realtime_event_id: commits()[1].event_id },
  });
  await deliverVision(1, 'front-response', 'Front view');
  assert.equal(boxes().length, 0, 'late front-camera boxes must not appear on the rear preview');
  assert.equal(run.elements.get('conversation').children.at(-1).children[1].textContent, 'Front view');
  await run.ui.handleEvent({ type: 'response.done', response_id: 'front-response' });
  await deliverVision(2, 'rear-response', 'Rear view');
  assert.equal(boxes().length, 1, 'a result from the rear camera can still draw a box');

  rejectFront = true;
  await run.ui.switchCamera();
  assert.equal(rear.stopped, true);
  assert.equal(videoTrack.getSettings().facingMode, 'environment');
  assert.match(run.elements.get('cameraNotice').textContent, /Restored the previous camera/);
  assert.equal(run.elements.get('cameraSwitchButton').disabled, false);
  assert.equal(microphone.stopped, false);
  assert.equal(run.sockets.length, 1);
  assert.equal(run.ui.state().connectionReady, true);
  await run.ui.stopSession({ terminal: false });
  assert.equal(videoTrack.stopped, true);
  assert.equal(microphone.stopped, true);
});

test('AURA grounding box is coordinates for the preview, not transcript text', () => {
  const aura = profiles['aura-ptt']();
  const only = aura.presentAssistantText('<|box_start|>(712.0,531.0),(888.0,662.0)<|box_end|>');
  assert.equal(only.displayText, '');
  assert.deepEqual(plain(only.boxes), [[712, 531, 888, 662]]);
  const mixed = aura.presentAssistantText('在這裡<|box_start|>10,20,30,40<|box_end|>。');
  assert.equal(mixed.displayText, '在這裡。');
  assert.deepEqual(plain(mixed.boxes), [[10, 20, 30, 40]]);
  const partial = aura.presentAssistantText('看<|box_start|>(1,2)');
  assert.equal(partial.displayText, '看');
  assert.deepEqual(plain(partial.boxes), []);
});

test('JoyAI profile sends camera commits and playback acknowledgements', () => {
  const profile = profiles['joyai-turn']();
  const url = new URL(profile.url({}, 'https://localhost/'));
  assert.equal(url.searchParams.get('duplex'), '1');
  assert.equal(url.searchParams.get('model'), 'jdopensource/JoyAI-VL-Interaction-Preview');
  assert.deepEqual(plain(profile.initialMessages({}, 'Watch the pot.')), [{
    type: 'session.update', session: { modalities: ['audio', 'text'], instructions: 'Watch the pot.',
      extra_body: { auto_response: false } },
  }]);
  assert.deepEqual(plain(profile.append(null, 'JPEG')), { type: 'input_audio_buffer.append', video_frames: ['JPEG'] });
  assert.deepEqual(plain(profile.commitMessages()), [{ type: 'input_audio_buffer.commit', final: true, create_response: true }]);
  assert.deepEqual(plain(profile.ack('r1', 1000)), { type: 'playback.ack', response_id: 'r1',
    item_id: 'item_r1', played_ms: 1000, committed_ms: 1000 });
  assert.equal(profile.mapEvent({ type: 'response.output_text.delta', delta: 'Smoke!' }).text, 'Smoke!');
  assert.equal(profile.mapEvent({ type: 'response.output_text.done', text: 'Smoke!' }).kind, 'text-final');
});

test('JoyAI observes without a microphone and waits for both response.done and playback', async () => {
  const app = shell('joyai-turn');
  await app.ui.startSession();
  assert.equal(app.mediaRequests.length, 0);
  assert.equal(app.nodes.some(node => node.name === 'fullduplex-pcm-capture'), false);
  assert.equal(app.elements.get('muteButton').hidden, true);
  assert.equal(app.elements.get('microphoneMeter').hidden, true);
  const socket = app.sockets[0];
  app.elements.get('sendTurnButton').listeners.click();
  assert.equal(socket.sent.length, 1, 'no commit without a frame');
  app.ui.setPendingFrame('frame-a'); app.ui.flushCapture();
  assert.deepEqual(socket.sent.slice(-2), [
    { type: 'input_audio_buffer.append', video_frames: ['frame-a'] },
    { type: 'input_audio_buffer.commit', final: true, create_response: true, event_id: 'web-commit-1' },
  ]);
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  app.ui.setPendingFrame('frame-b'); app.ui.flushCapture();
  assert.equal(socket.sent.length, 3, 'busy observations stay local');
  await app.ui.handleEvent({ type: 'response.output_audio.delta', delta: 'AAAAAA==', response_id: 'r1' });
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'r1', status: 'completed' } });
  await app.echo(); app.ui.flushCapture();
  assert.equal(socket.sent.filter(e => e.type === 'input_audio_buffer.commit').length, 1);
  app.ui.playbackDrained({ responseId: 'r1', playedMs: 1000 });
  assert.equal(socket.sent.at(-1).type, 'playback.ack');
  await app.echo();
  app.ui.setPendingFrame('frame-c'); app.ui.flushCapture();
  assert.deepEqual(socket.sent.at(-2).video_frames, ['frame-c'], 'only the latest frame is submitted');
  assert.equal(socket.sent.filter(e => e.type === 'input_audio_buffer.commit').length, 2);
  assert.equal(socket.sent.some(e => 'audio' in e), false);
});

test('JoyAI opt-in microphone commits speech and resumes camera observations', async () => {
  const app = shell('joyai-turn', 'manual', { speechInput: true });
  await app.ui.startSession();
  assert.equal(app.mediaRequests.length, 1);
  assert.equal(app.elements.get('pttButton').hidden, false);
  const socket = app.sockets[0];
  app.ui.setPttHeld(true);
  app.ui.capture();
  app.ui.setPendingFrame('speech-frame');
  app.ui.setPttHeld(false);
  assert.equal(socket.sent.at(-1).type, 'input_audio_buffer.commit');
  assert.equal(socket.sent.at(-2).format, 'pcm16');
  assert.equal(socket.sent.at(-2).sample_rate_hz, 16000);
  assert.deepEqual(socket.sent.at(-2).video_frames, ['speech-frame']);
  app.ui.setPendingFrame('pending-frame'); app.ui.flushCapture();
  assert.equal(socket.sent.filter(e => e.type === 'input_audio_buffer.commit').length, 1);
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'speech' } });
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'speech', status: 'completed' } });
  await app.echo(); app.ui.flushCapture();
  assert.deepEqual(socket.sent.at(-2), { type: 'input_audio_buffer.append', video_frames: ['pending-frame'] });
  assert.equal(socket.sent.at(-1).type, 'input_audio_buffer.commit');
});

test('JoyAI VAD microphone uses shared server commits and carries camera frames', () => {
  const profile = profiles['joyai-turn']({ speechInput: true, turnMode: 'vad' });
  assert.equal(profile.clientCommit, false);
  assert.equal(profile.videoOnly, false);
  assert.equal(profile.pushToTalk, false);
  assert.equal(profile.cameraObservations, false);
  const session = profile.initialMessages({}, 'Watch the pot.')[0].session;
  assert.equal(session.audio.input.turn_detection.type, 'server_vad');
  assert.equal(session.audio.input.turn_detection.create_response, true);
  assert.equal(session.audio.input.turn_detection.interrupt_response, true);
  assert.deepEqual(plain(profile.append('PCM', 'FRAME')), {
    type: 'input_audio_buffer.append', audio: 'PCM', format: 'pcm16', sample_rate_hz: 16000, video_frames: ['FRAME'],
  });
});

for (const profileName of ['joyai-turn', 'aura-ptt']) {
  for (const muted of [false, true]) {
    test(`${profileName} empty ${muted ? 'muted' : 'zero-sample'} PTT leaves camera turns available`, async () => {
      const app = shell(profileName, 'manual', { speechInput: true });
      await app.ui.startSession();
      if (muted) app.elements.get('muteButton').listeners.click();
      app.ui.setPttHeld(true);
      app.ui.capture(muted ? [100, 200] : []); // Captured samples are not an upload while muted.
      app.ui.setPttHeld(false);
      assert.equal(app.sockets[0].sent.some(event => event.type === 'input_audio_buffer.commit'), false);
      assert.equal(app.ui.state().assistantActive, false);
      assert.equal(app.ui.state().turnSubmitted, false);
      assert.equal(app.ui.state().visionTurnLocked, false);
      await app.turnWatchdog();
      assert.equal(app.ui.state().running, true);
      for (const frame of ['frame-a', 'frame-b']) {
        app.ui.setPendingFrame(frame); app.ui.flushCapture();
      }
      assert.equal(app.sockets[0].sent.filter(event => event.type === 'input_audio_buffer.commit').length, 1);
      await app.ui.stopSession({ terminal: false });
    });
  }
}

test('JoyAI rejects only its own pending commit and resumes camera observations without a watchdog', async () => {
  const app = shell('joyai-turn', 'manual', { speechInput: true });
  await app.ui.startSession();
  app.ui.setPttHeld(true); app.ui.capture(); app.ui.flushCapture(); app.ui.setPttHeld(false);
  const commit = app.sockets[0].sent.at(-1);
  assert.equal(commit.type, 'input_audio_buffer.commit', 'a previously flushed hold still commits');
  const error = { type: 'error', error: { code: 'input_audio_buffer_empty',
    message: 'Input buffer was empty', event_id: commit.event_id } };
  await app.ui.handleEvent({ ...error, error: { ...error.error, event_id: 'unrelated-operation' } });
  assert.equal(app.ui.state().assistantActive, true);
  await app.ui.handleEvent(error);
  assert.equal(app.ui.state().assistantActive, false);
  assert.equal(app.ui.state().turnSubmitted, false);
  assert.equal(app.elements.get('sendTurnButton').disabled, false);
  await app.turnWatchdog();
  assert.equal(app.ui.state().running, true);
  app.ui.setPendingFrame('after-rejection'); app.ui.flushCapture();
  assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['after-rejection']);
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.commit');
  await app.ui.handleEvent(error); // An old rejection must not release the new observation.
  assert.equal(app.ui.state().assistantActive, true);
  assert.equal(app.ui.state().turnSubmitted, true);
  await app.ui.stopSession({ terminal: false });
});

function settledCommit(kind, commit) {
  return kind === 'silent'
    ? { type: 'input_audio_buffer.committed', event: { no_response: true, realtime_event_id: commit.event_id } }
    : { type: 'error', error: { code: 'commit_aborted', message: 'Commit rejected', event_id: commit.event_id } };
}

test('JoyAI quiet nonempty PTT finishes without a response and leaves camera observations available', async () => {
  const app = shell('joyai-turn', 'manual', { speechInput: true });
  await app.ui.startSession();
  app.ui.setPttHeld(true); app.ui.capture([1, 1, 1, 1]); app.ui.setPttHeld(false);
  const commit = app.sockets[0].sent.at(-1);
  assert.equal(commit.type, 'input_audio_buffer.commit');
  assert.ok(app.sockets[0].sent.at(-2).audio);
  for (const event of [
    settledCommit('silent', {}), settledCommit('silent', { event_id: 'unrelated' }),
    { type: 'response.listen', reason: 'silence_or_noise' },
    { type: 'input_audio_buffer.committed', event: { realtime_event_id: commit.event_id } },
  ]) {
    await app.ui.handleEvent(event);
    assert.equal(app.ui.state().turnSubmitted, true, 'only the matching no-response acknowledgement settles a commit');
  }
  await app.ui.handleEvent(settledCommit('silent', commit));
  await app.ui.handleEvent({ type: 'response.listen', reason: 'silence_or_noise' });
  assert.equal(app.ui.state().turnSubmitted, false);
  assert.equal(app.ui.state().assistantActive, false);
  assert.equal(app.elements.get('sendTurnButton').disabled, false);
  await app.turnWatchdog();
  assert.equal(app.ui.state().running, true);
  app.ui.setPendingFrame('after-quiet-hold'); app.ui.flushCapture();
  assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['after-quiet-hold']);
  await app.ui.stopSession({ terminal: false });
});

for (const outcome of ['rejected', 'silent']) for (const responseStarted of [false, true]) {
  test(`JoyAI ${outcome} overlapping PTT preserves an older ${responseStarted ? 'active' : 'pending'} response`, async () => {
    const app = shell('joyai-turn', 'manual', { speechInput: true });
    await app.ui.startSession();
    app.ui.setPendingFrame('first'); app.ui.flushCapture();
    if (responseStarted) await app.ui.handleEvent({ type: 'response.created', response: { id: 'first' } });
    app.ui.setPttHeld(true); app.ui.capture(); app.ui.setPttHeld(false);
    const commit = app.sockets[0].sent.at(-1);
    await app.ui.handleEvent(settledCommit(outcome, commit));
    assert.equal(app.ui.state().assistantActive, true);
    assert.equal(app.ui.state().turnSubmitted, true);
    const count = app.sockets[0].sent.length;
    app.ui.setPendingFrame('waiting'); app.ui.flushCapture();
    assert.equal(app.sockets[0].sent.length, count);
    await app.ui.handleEvent({ type: 'response.done', response: { id: 'first', status: 'completed' } });
    await app.echo(); app.ui.flushCapture();
    assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['waiting']);
    await app.ui.stopSession({ terminal: false });
  });
}

for (const outcomes of [['rejected', 'rejected'], ['silent', 'silent'], ['silent', 'rejected']]) for (const reverseOrder of [false, true]) {
  test(`JoyAI releases busy after ${outcomes.join('/')} commits settle in ${reverseOrder ? 'reverse' : 'send'} order`, async () => {
    const app = shell('joyai-turn', 'manual', { speechInput: true });
    await app.ui.startSession();
    for (let index = 0; index < 2; index += 1) {
      app.ui.setPttHeld(true); app.ui.capture(); app.ui.setPttHeld(false);
    }
    const commits = app.sockets[0].sent.filter(event => event.type === 'input_audio_buffer.commit');
    assert.equal(commits.length, 2);
    const settled = commits.map((commit, index) => settledCommit(outcomes[index], commit));
    if (reverseOrder) settled.reverse();
    await app.ui.handleEvent(settled[0]);
    assert.equal(app.ui.state().assistantActive, true, 'the other commit may still succeed');
    assert.equal(app.ui.state().turnSubmitted, true);
    const before = app.sockets[0].sent.length;
    app.ui.setPendingFrame('after-rejections'); app.ui.flushCapture();
    assert.equal(app.sockets[0].sent.length, before);

    await app.ui.handleEvent(settled[1]);
    assert.equal(app.ui.state().assistantActive, false);
    assert.equal(app.ui.state().turnSubmitted, false);
    await app.turnWatchdog();
    assert.equal(app.ui.state().running, true, 'settled commits must disarm their watchdog');
    app.ui.flushCapture();
    assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['after-rejections']);
    const newCommit = app.sockets[0].sent.at(-1);
    for (const event of settled) await app.ui.handleEvent(event);
    assert.equal(app.ui.state().assistantActive, true, 'late acknowledgements do not release a newer pending commit');
    await app.ui.handleEvent({ type: 'response.created', response: { id: 'new-response' } });
    await app.ui.handleEvent(settledCommit(outcomes[0], newCommit));
    assert.equal(app.ui.state().assistantActive, true, 'a begun response owns its lifecycle');
    await app.ui.stopSession({ terminal: false });
  });
}

test('JoyAI resumes after a silent decision and supports manual observations', async () => {
  const app = shell('joyai-turn');
  await app.ui.startSession();
  app.ui.setPendingFrame('frame-a');
  app.elements.get('sendTurnButton').listeners.click();
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  await app.ui.handleEvent({ type: 'response.listen', response_id: 'r1' });
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'r1', status: 'completed' } });
  await app.echo();
  app.elements.get('sendTurnButton').listeners.click();
  assert.equal(app.sockets[0].sent.filter(e => e.type === 'input_audio_buffer.commit').length, 2);
  assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['frame-a']);
  assert.equal(app.sockets.length, 1);
});

test('shared shell sends standard manual turns and keeps the Realtime session open', async () => {
  const app = shell('qwen3-turn');
  await app.ui.startSession();
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  assert.deepEqual(app.sockets[0].sent[0], {
    type: 'session.update',
    session: {
      type: 'realtime',
      model: config.model,
      audio: { input: {
        format: { type: 'audio/pcm', rate: 24000 },
        turn_detection: null,
      } },
      instructions: profiles['qwen3-turn'](config).presets.assistant,
    },
  });
  app.ui.capture(); app.ui.flushCapture();
  const append = app.sockets[0].sent.at(-1);
  assert.equal(append.type, 'input_audio_buffer.append');
  assert.equal(typeof append.audio, 'string');
  assert.equal(append.format, undefined);
  assert.equal(append.sample_rate_hz, undefined);
  app.elements.get('sendTurnButton').listeners.click();
  assert.deepEqual(app.sockets[0].sent.slice(-2), [
    { type: 'input_audio_buffer.commit', event_id: 'web-commit-1' },
    { type: 'response.create' },
  ]);
  assert.equal(app.ui.microphoneUploadEnabled(), false);
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'turn-1' } });
  await app.ui.handleEvent({ type: 'response.output_audio.delta', delta: 'AAAAAA==', response_id: 'turn-1' });
  await app.ui.handleEvent({ type: 'response.output_audio.done' });
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'turn-1', status: 'completed' } });
  app.ui.playbackDrained({ responseId: 'turn-1', playedMs: 1 });
  await app.echo();
  assert.equal(app.sockets.length, 1, 'manual turns preserve the same Realtime session');
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  assert.equal(app.elements.get('cameraButton').hidden, true);
  assert.equal(app.sockets.flatMap(s => s.sent).some(e => e.type === 'playback.ack'), false);
  assert.equal(app.elements.get('pttButton').hidden, true);

  app.ui.capture(); app.ui.flushCapture();
  app.elements.get('sendTurnButton').listeners.click();
  assert.deepEqual(app.sockets[0].sent.slice(-2), [
    { type: 'input_audio_buffer.commit', event_id: 'web-commit-2' },
    { type: 'response.create' },
  ]);
  assert.equal(app.sockets.length, 1);
  await app.ui.stopSession({ terminal: false });
});

test('VAD keeps uploading while generating and waits for response.done after audio drain', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'error', code: 'input_backpressure' });
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  await app.ui.handleEvent({ type: 'response.audio.delta', delta: 'AAAAAA==', response_id: 'r1' });
  await app.ui.handleEvent({ type: 'response.audio.done', response_id: 'r1' });
  app.ui.playbackDrained({ responseId: 'r1', playedMs: 1 });
  await app.echo();
  assert.equal(app.ui.microphoneUploadEnabled(), true, 'continuous capture remains enabled');
  assert.equal(app.ui.state().assistantActive, true, 'audio drain must wait for response.done');
  assert.equal(app.sockets[0].sent.at(-1).type, 'playback.ack');
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'r1' } });
  await app.echo();
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  assert.equal(app.sockets.length, 1, 'VAD keeps its session');
  assert.equal(app.sockets[0].sent.some(e => e.type === 'input_audio_buffer.commit'), false);
  await app.ui.stopSession({ terminal: false });
});

test('a rejected operation is reported without hanging up the call', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'error', code: 'invalid_image', error: 'input_image requires a JPEG or PNG base64 data URL' });
  assert.equal(app.ui.state().running, true, 'one refused image must not end the session');
  assert.equal(app.ui.state().connectionReady, true);
  assert.match(app.elements.get('runtimeDetail').textContent, /JPEG or PNG/);
  await app.ui.stopSession({ terminal: false });
});

test('a session-level error still tears the call down', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'error', code: 'unknown_session', error: 'Unknown or closed duplex session' });
  assert.equal(app.ui.state().running, false);
  assert.equal(app.elements.get('connectionState').textContent, 'Error');
});

test('an interrupted response disarms the turn watchdog it left armed', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  await app.ui.handleEvent({ type: 'error', code: 'input_backpressure' });
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'r1', status: 'cancelled' } });
  await app.turnWatchdog();
  assert.equal(app.ui.state().running, true, 'barge-in must not time the session out two minutes later');
  await app.ui.stopSession({ terminal: false });
});

test('MiniCPM retains microphone upload while speaking and acknowledges speaker drain', async () => {
  const app = shell('minicpm-native');
  await app.ui.startSession();
  assert.equal(app.elements.get('pttButton').hidden, true);
  assert.equal(app.elements.get('sendTurnButton').hidden, true);
  await app.ui.handleEvent({ type: 'response.speak', response_id: 'native-r1' });
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  await app.ui.handleEvent({ type: 'response.output_audio.delta', delta: 'AAAAAA==', response_id: 'native-r1' });
  app.ui.playbackDrained({ responseId: 'native-r1', playedMs: 100 });
  assert.equal(app.sockets[0].sent.at(-1).type, 'playback.ack');
  assert.equal(app.sockets[0].sent.some(e => e.type === 'input_audio_buffer.commit'), false);
  await app.ui.stopSession({ terminal: false });
  await app.echo();
  assert.equal(app.ui.state().running, false);
});

test('VAD handshake errors remain visible after resource cleanup', async () => {
  const app = shell('qwen3-turn', 'vad', { error: { type: 'error', code: 'unsupported', error: 'Realtime API is not available' } });
  await app.ui.startSession();
  assert.equal(app.ui.state().running, false);
  assert.equal(app.elements.get('connectionState').textContent, 'Error');
  assert.match(app.elements.get('runtimeDetail').textContent, /session_mode: duplex/);
  assert.equal(app.sockets[0].readyState, 3);
});

test('missing Smart Turn stops the session and preserves actionable guidance', async () => {
  const app = shell('qwen3-turn', 'semantic_vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'error', error: { code: 'semantic_vad_unavailable', message: 'Missing model' } });
  assert.equal(app.ui.state().running, false);
  assert.equal(app.elements.get('connectionState').textContent, 'Error');
  assert.match(app.elements.get('runtimeDetail').textContent, /Smart Turn/);
  assert.match(app.elements.get('runtimeDetail').textContent, /--vad/);
});

test('missing session acknowledgement fails instead of leaving Start disabled forever', async () => {
  const app = shell('qwen3-turn', 'vad', { silent: true });
  const starting = app.ui.startSession();
  for (let i = 0; i < 20; i++) await Promise.resolve();
  app.timeout();
  await starting;
  assert.equal(app.ui.state().running, false);
  assert.equal(app.elements.get('callButton').disabled, false);
  assert.match(app.elements.get('runtimeDetail').textContent, /handshake timed out/);
});

test('AURA hides a box-only reply in the transcript', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  await app.ui.handleEvent({
    type: 'response.output_text.delta',
    delta: '<|box_start|>(712.0,531.0),(888.0,662.0)<|box_end|>',
    response_id: 'r-box',
  });
  const turns = app.elements.get('conversation').children;
  assert.equal(turns.length, 1);
  assert.equal(turns[0].hidden, true);
  assert.equal(turns[0].children[1].textContent, '');
  await app.ui.stopSession({ terminal: false });
});

test('AURA draws a box-only reply even after a newer commit from the same camera', async () => {
  const track = { stop() {} };
  const app = shell('aura-ptt', 'manual', {
    mediaDevices: {
      getUserMedia: async () => ({ getTracks: () => [track], getVideoTracks: () => [track] }),
    },
  });
  await app.ui.startSession();
  await app.ui.startCamera();
  app.elements.get('cameraPreview').getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
  for (const turn of [1, 2]) {
    app.ui.setPendingFrame(`frame-${turn}-first`);
    app.ui.flushCapture();
    app.ui.setPendingFrame(`frame-${turn}-second`);
    app.ui.flushCapture();
    const commit = app.sockets[0].sent.at(-1);
    assert.equal(commit.type, 'input_audio_buffer.commit');
    await app.ui.handleEvent({
      type: 'input_audio_buffer.committed', event: { turn_id: turn, realtime_event_id: commit.event_id },
    });
  }
  await app.ui.handleEvent({ type: 'response.created', response_id: 'box-response' });
  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.delta',
    response_id: 'box-response',
    delta: '<|box_start|>(100,100),(500,500)<|box_end|>',
    metadata: { vllm_omni: { model_turn_id: 1 } },
  });
  await app.ui.handleEvent({ type: 'response.done', response_id: 'box-response' });
  assert.equal(app.elements.get('highlightLayer')?.children.length ?? 0, 1);
  assert.equal(app.elements.get('conversation').children.at(-1).hidden, true);
  await app.ui.stopSession({ terminal: false });
});

test('AURA expires old camera commits when the backend omits client IDs', async () => {
  const track = { stop() {} };
  const app = shell('aura-ptt', 'manual', {
    mediaDevices: {
      getUserMedia: async () => ({ getTracks: () => [track], getVideoTracks: () => [track] }),
    },
  });
  await app.ui.startSession();
  await app.ui.startCamera();
  app.elements.get('cameraPreview').getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
  const ids = [];
  for (let turn = 1; turn <= 33; turn++) {
    for (const frame of ['first', 'second']) {
      app.ui.setPendingFrame(frame);
      app.ui.flushCapture();
    }
    ids.push(app.sockets[0].sent.at(-1).event_id);
    if (turn > 2) await app.ui.handleEvent({ type: 'input_audio_buffer.committed', event: { turn_id: turn } });
  }
  for (const turn of [1, 2]) {
    await app.ui.handleEvent({
      type: 'input_audio_buffer.committed', event: { turn_id: turn, realtime_event_id: ids[turn - 1] },
    });
    const responseId = `delayed-${turn}`;
    await app.ui.handleEvent({ type: 'response.created', response_id: responseId });
    await app.ui.handleEvent({
      type: 'response.output_text.done', response_id: responseId,
      text: `View ${turn} <|box_start|>(100,100),(500,500)<|box_end|>`,
      metadata: { vllm_omni: { model_turn_id: turn } },
    });
    assert.equal(app.elements.get('conversation').children.at(-1).children[1].textContent, `View ${turn}`);
    assert.equal(app.elements.get('highlightLayer')?.children.length ?? 0, turn === 1 ? 0 : 1);
    await app.ui.handleEvent({ type: 'response.done', response_id: responseId });
  }
  await app.ui.stopSession({ terminal: false });
});

function auraWithTwoCameras(turnMode) {
  return shell('aura-ptt', turnMode, {
    mediaDevices: {
      getSupportedConstraints: () => ({ facingMode: true }),
      enumerateDevices: async () => [{ kind: 'videoinput' }, { kind: 'videoinput' }],
      async getUserMedia({ video }) {
        const facingMode = video?.facingMode?.exact || video?.facingMode?.ideal;
        const track = { stop() {}, getSettings: () => ({ facingMode }) };
        return { getTracks: () => [track], getVideoTracks: () => [track] };
      },
    },
  });
}

for (const switchBeforeReply of [false, true]) {
  test(`AURA VAD matches speech to the camera before a delayed reply (switch=${switchBeforeReply})`, async () => {
    const app = auraWithTwoCameras('vad');
    const preview = app.elements.get('cameraPreview');
    preview.videoWidth = 400;
    preview.videoHeight = 300;
    preview.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
    await app.until(app.ui.startSession());
    app.ui.capture();
    app.ui.flushCapture();
    const audio = app.sockets[0].sent.at(-1);
    assert.ok(audio.audio && audio.event_id);
    assert.deepEqual(audio.video_frames, ['FRAME']);
    await app.ui.handleEvent({ type: 'input_audio_buffer.speech_stopped' });
    if (switchBeforeReply) {
      await app.ui.switchCamera();
      assert.equal(preview.srcObject.getVideoTracks()[0].getSettings().facingMode, 'environment');
    }
    await app.ui.handleEvent({
      type: 'input_audio_buffer.committed', event: { turn_id: 1, input_event_id: audio.event_id },
    });
    await app.ui.handleEvent({ type: 'response.created', response_id: 'vad-reply' });
    await app.ui.handleEvent({
      type: 'response.output_text.done', response_id: 'vad-reply',
      text: 'View <|box_start|>(100,100),(500,500)<|box_end|>',
      metadata: { vllm_omni: { model_turn_id: 1 } },
    });
    assert.equal(app.elements.get('conversation').children.at(-1).children[1].textContent, 'View');
    assert.equal(app.elements.get('highlightLayer').children.length, switchBeforeReply ? 0 : 1);
    await app.ui.stopSession({ terminal: false });
  });
}

for (const switchAfterRelease of [false, true]) {
  test(`AURA locks the lens during PTT and ${switchAfterRelease ? 'switches' : 'stays'} after release`, async () => {
    const app = auraWithTwoCameras('manual');
    await app.ui.startSession();
    const preview = app.elements.get('cameraPreview');
    preview.getBoundingClientRect = () => ({ left: 0, top: 0, width: 400, height: 300 });
    const lens = () => preview.srcObject.getVideoTracks()[0].getSettings().facingMode;
    const switchButton = app.elements.get('cameraSwitchButton');
    const socket = app.sockets[0];

    await app.ui.startCamera();
    assert.equal(switchButton.disabled, false);
    app.ui.setPttHeld(true);
    app.ui.setPendingFrame(lens());
    app.ui.capture();
    app.ui.flushCapture();
    await switchButton.listeners.click();
    app.ui.setPendingFrame(lens());
    app.ui.capture();
    const disabledDuringHold = switchButton.disabled;
    app.ui.setPttHeld(false);
    assert.deepEqual(
      socket.sent.filter(event => event.type.startsWith('input_audio_buffer.'))
        .map(event => event.video_frames ?? event.type),
      [['user'], ['user'], 'input_audio_buffer.commit'],
    );
    assert.equal(disabledDuringHold, true);
    assert.equal(switchButton.disabled, false);
    const commit = socket.sent.at(-1);
    if (switchAfterRelease) {
      const switching = switchButton.listeners.click();
      app.ui.setPttHeld(true);
      await switching;
      assert.equal(lens(), 'environment');
      assert.equal(switchButton.disabled, true, 'finishing the switch must respect the next hold');
      app.ui.setPendingFrame(lens());
      app.ui.capture();
      app.ui.setPttHeld(false);
      assert.deepEqual(socket.sent.at(-2).video_frames, ['environment']);
      assert.equal(socket.sent.at(-1).type, 'input_audio_buffer.commit');
      assert.equal(switchButton.disabled, false);
    }
    await app.ui.handleEvent({
      type: 'input_audio_buffer.committed', event: { turn_id: 1, realtime_event_id: commit.event_id },
    });
    await app.ui.handleEvent({ type: 'response.created', response_id: 'speech-response' });
    await app.ui.handleEvent({
      type: 'response.output_text.done',
      response_id: 'speech-response',
      text: 'View <|box_start|>(100,100),(500,500)<|box_end|>',
      metadata: { vllm_omni: { model_turn_id: 1 } },
    });
    assert.equal(app.elements.get('highlightLayer').children.length, switchAfterRelease ? 0 : 1);
    await app.ui.stopSession({ terminal: false });
  });
}

test('Qwen does not duplicate text and audio-transcript channels', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'response.audio_transcript.delta', delta: '' });
  await app.ui.handleEvent({ type: 'response.output_text.delta', delta: 'Hello' });
  await app.ui.handleEvent({ type: 'response.audio_transcript.delta', delta: 'Hello' });
  await app.ui.handleEvent({ type: 'response.output_text.done', text: 'Hello' });
  await app.ui.handleEvent({ type: 'response.done' });
  const turns = app.elements.get('conversation').children;
  assert.equal(turns.length, 1);
  assert.equal(turns[0].children[1].textContent, 'Hello');
  await app.ui.stopSession({ terminal: false });
});

test('PersonaPlex keeps input clocked while speaking and replaces muted capture with silence', async () => {
  const app = shell('personaplex-native');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  const capture = app.nodes.find(node => node.name === 'fullduplex-pcm-capture');
  const sendFrame = (samples = 1920) => {
    capture.port.onmessage({ data: new Int16Array(samples).fill(16384).buffer });
    app.ui.flushCapture();
    return Buffer.from(app.sockets[0].sent.at(-1).audio, 'base64');
  };
  const bufferedSpeechSamples = 480;
  assert.equal(sendFrame(1920 + bufferedSpeechSamples).readFloatLE(0), 0.5);
  const sent = app.sockets[0].sent.length;
  app.elements.get('muteButton').listeners.click();
  assert.equal(app.ui.microphoneUploadEnabled(), false);
  assert.equal(sendFrame(1920 - bufferedSpeechSamples).every(byte => byte === 0), true);
  assert.equal(app.sockets[0].sent.length, sent + 1);
  app.elements.get('muteButton').listeners.click();
  assert.equal(sendFrame().readFloatLE(0), 0.5);
  await app.ui.stopSession({ terminal: false });
});

test('PersonaPlex opens Assistant rows within one response without clearing playback', async () => {
  const app = shell('personaplex-native');
  await app.ui.startSession();
  const response_id = 'continuous-session-response';
  await app.ui.handleEvent({ type: 'response.created', response: { id: response_id } });
  const text = delta => app.ui.handleEvent({ type: 'response.output_audio_transcript.delta', response_id, delta });
  const audio = ms => app.ui.handleEvent({ type: 'response.output_audio.delta', response_id,
    format: 'pcm16', sample_rate_hz: 24000, delta: Buffer.alloc(ms * 24 * 2).toString('base64') });
  await text('First answer.');
  await audio(400);
  await text(' More detail.');
  await audio(2400);
  await text('Yes.');
  await audio(2400);
  await text('Yes.');
  await app.ui.handleEvent({ type: 'response.output_audio_transcript.done', response_id,
    transcript: 'First answer. More detail.Yes.Yes.' });
  const turns = app.elements.get('conversation').children;
  assert.deepEqual(turns.map(row => row.children[0].textContent), ['Assistant', 'Assistant', 'Assistant']);
  assert.deepEqual(turns.map(row => row.children[1].textContent), ['First answer. More detail.', 'Yes.', 'Yes.']);
  assert.equal(app.sockets.length, 1);
  assert.equal(app.sockets[0].sent.some(event => event.type === 'response.cancel'), false);
  const playback = app.nodes.find(node => node.name === 'fullduplex-pcm-playback');
  assert.equal(playback.sent.some(message => message.type === 'clear'), false);
  assert.ok(playback.sent.filter(message => message.type === 'audio').every(message => message.responseId === response_id));
  await app.ui.stopSession({ terminal: false });
});

const flushTasks = async () => { for (let i = 0; i < 40; i++) await Promise.resolve(); };

test('leaving the page closes the Qwen session and releases media without waiting for an acknowledgement', async () => {
  let microphoneStopped = false;
  const app = shell('qwen3-turn', 'semantic_vad', {
    mediaDevices: {
      getUserMedia: async () => ({ getTracks: () => [{ stop() { microphoneStopped = true; } }] }),
    },
  });
  await app.ui.startSession();
  const socket = app.sockets[0];
  const close = socket.close.bind(socket);
  socket.close = () => {
    assert.equal(socket.sent.at(-1).type, 'session.close', 'send the terminal event before closing the socket');
    close();
  };
  app.windowListeners.get('pagehide')?.();
  assert.equal(socket.readyState, 3);
  assert.equal(microphoneStopped, true);
  await flushTasks();
  assert.equal(app.ui.state().running, false);
});

test('leaving during explicit hangup has already released both capture tracks', async () => {
  const microphone = { stopped: false, stop() { this.stopped = true; } };
  const camera = { stopped: false, stop() { this.stopped = true; } };
  const app = shell('qwen3-turn', 'semantic_vad', {
    mediaDevices: {
      async getUserMedia({ audio }) {
        const track = audio ? microphone : camera;
        return { getTracks: () => [track], getVideoTracks: () => [track] };
      },
    },
  });
  await app.ui.startSession();
  await app.ui.startCamera();
  const socket = app.sockets[0];
  app.elements.get('callButton').listeners.click();
  const stopping = app.ui.stopSession();
  assert.equal(socket.sent.at(-1).type, 'session.close');
  app.windowListeners.get('pagehide')();
  assert.equal(socket.readyState, socket.constructor.OPEN, 'the explicit hangup still waits for session.closed');
  assert.equal(microphone.stopped, true);
  assert.equal(camera.stopped, true);
  socket.onmessage({ data: JSON.stringify({ type: 'session.closed' }) });
  await stopping;
  assert.equal(socket.readyState, 3);
});

test('leaving during microphone permission disposes the late stream and never opens a socket', async () => {
  let grantMicrophone;
  let stopped = false;
  const app = shell('qwen3-turn', 'semantic_vad', {
    mediaDevices: {
      getUserMedia: () => new Promise(resolve => { grantMicrophone = resolve; }),
    },
  });
  const starting = app.ui.startSession();
  await flushTasks();
  assert.equal(typeof grantMicrophone, 'function');
  app.windowListeners.get('pagehide')();
  await flushTasks();
  assert.equal(app.elements.get('callButton').disabled, false);
  grantMicrophone({ getTracks: () => [{ stop() { stopped = true; } }] });
  await starting;
  assert.equal(stopped, true);
  assert.equal(app.sockets.length, 0);
  assert.equal(app.ui.state().running, false);
});

test('leaving during the Realtime handshake stops a pending start immediately', async () => {
  const app = shell('qwen3-turn', 'semantic_vad', { silent: true });
  const starting = app.ui.startSession();
  await flushTasks();
  const socket = app.sockets[0];
  app.windowListeners.get('pagehide')();
  await flushTasks();
  assert.equal(app.elements.get('callButton').disabled, false);
  await starting;
  assert.equal(socket.readyState, 3);
  assert.equal(socket.sent.at(-1).type, 'session.close');
  assert.equal(app.ui.state().running, false);
});

test('closing socket accepts only session.closed and completes without the fallback timer', async () => {
  const app = shell('minicpm-native');
  await app.ui.startSession();
  const old = app.sockets[0];
  let stopped = false;
  const stopping = app.ui.stopSession().then(() => { stopped = true; });
  assert.equal(old.sent.at(-1).type, 'session.close');
  old.onmessage({ data: JSON.stringify({ type: 'session.updated' }) });
  await flushTasks();
  assert.equal(stopped, false);
  old.onmessage({ data: JSON.stringify({ type: 'session.closed' }) });
  await flushTasks();
  assert.equal(stopped, true, 'must finish without firing the timeout');
  await stopping;
  await app.ui.startSession();
  old.onmessage({ data: JSON.stringify({ type: 'session.closed' }) });
  old.onmessage({ data: '{broken' });
  await flushTasks();
  assert.equal(app.ui.state().running, true, 'stale socket cannot affect a new session');
  await app.ui.stopSession({ terminal: false });
});

test('malformed JSON before readiness rejects the handshake and cleans up', async () => {
  const app = shell('qwen3-turn', 'vad', { silent: true });
  const starting = app.ui.startSession();
  await flushTasks();
  app.sockets[0].onmessage({ data: '{broken' });
  await starting;
  assert.equal(app.ui.state().running, false);
  assert.equal(app.sockets[0].readyState, 3);
  assert.equal(app.elements.get('connectionState').textContent, 'Error');
  assert.match(app.elements.get('runtimeDetail').textContent, /Invalid server event/);
});

test('malformed JSON after readiness fails the session and releases resources', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  app.sockets[0].onmessage({ data: '{broken' });
  await flushTasks();
  assert.equal(app.ui.state().running, false);
  assert.equal(app.ui.microphoneUploadEnabled(), false);
  assert.equal(app.sockets[0].readyState, 3);
  assert.equal(app.elements.get('connectionState').textContent, 'Error');
  assert.match(app.elements.get('runtimeDetail').textContent, /Invalid server event/);
});


test('Qwen VAD interruption clears playback while continuing microphone upload', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  await app.ui.handleEvent({ type: 'response.audio.delta', delta: 'AAAAAA==', response_id: 'r1' });
  await app.ui.handleEvent({ type: 'output_audio_buffer.cleared', response_id: 'r1' });
  assert.equal(app.ui.state().assistantActive, false);
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  assert.ok(app.nodes.some(node => node.sent.some(message => message.type === 'clear')));
  await app.ui.stopSession({ terminal: false });
});


test('Qwen runtime errors do not suggest changing a working deployment', () => {
  const p = profiles['qwen3-turn']({ turnMode: 'vad' });
  const message = 'playback.ack arrived after a later user input was committed.';
  assert.equal(p.mapEvent({ type: 'error', code: 'playback_ack_too_late', error: message }).message, message);
});

test('interrupted playback reports its cursor before clear resets it', () => {
  let Playback;
  const messages = [];
  const ctx = vm.createContext({
    sampleRate: 24000,
    AudioWorkletProcessor: class { constructor() { this.port = { postMessage: m => messages.push(m) }; } },
    registerProcessor: (_name, cls) => { Playback = cls; },
  });
  vm.runInContext(fs.readFileSync(path.join(root, 'playback_worklet.js'), 'utf8'), ctx);
  const player = new Playback();
  player.handleMessage({ type: 'audio', responseId: 'old', pcm: new Int16Array(24000), initialBufferMs: 0 });
  player.process([], [[new Float32Array(2400)]]);
  player.handleMessage({ type: 'drain', responseId: 'old' });
  player.handleMessage({ type: 'audio', responseId: 'unplayed', pcm: new Int16Array(24000) });
  player.handleMessage({ type: 'drain', responseId: 'unplayed' });
  player.handleMessage({ type: 'clear' });
  const report = messages.find(m => m.type === 'playback-stopped');
  assert.equal(report.responseId, 'old');
  assert.equal(report.playedMs, 100);
  assert.equal(player.playedFrames, 0);
  assert.equal(player.bufferedFrames(), 0);
  player.handleMessage({ type: 'clear' });
  assert.equal(messages.filter(m => m.type === 'playback-stopped').length, 1);
  player.handleMessage({ type: 'audio', responseId: 'fresh', pcm: new Int16Array(4800), initialBufferMs: 0 });
  player.handleMessage({ type: 'drain', responseId: 'fresh' });
  player.process([], [[new Float32Array(4800)]]);
  assert.deepEqual(messages.filter(m => m.type === 'playback-drained').map(m => [m.responseId, m.playedMs]),
    [['fresh', 200]], 'clear must discard unplayed queued responses and reset the next cursor');
});

test('late interruption cursor acknowledges old response without finishing the new response', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  const player = app.nodes.find(n => n.name === 'fullduplex-pcm-playback');
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'old' } });
  await app.ui.handleEvent({ type: 'output_audio_buffer.cleared', response_id: 'old' });
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'new' } });
  player.port.onmessage({ data: { type: 'playback-stopped', responseId: 'old', playedMs: 100 } });
  const ack = app.sockets[0].sent.find(m => m.type === 'playback.ack');
  assert.equal(ack.response_id, 'old');
  assert.equal(ack.played_ms, 100);
  assert.equal(app.ui.state().assistantActive, true);
});


test('Qwen camera frames ride the OpenAI image interface, not the audio append', () => {
  const p = profiles['qwen3-turn']({ ...config, turnMode: 'vad' });
  assert.deepEqual(plain(p.append('PCM', 'JPEG')), { type: 'input_audio_buffer.append', audio: 'PCM' });

  const [created] = plain(p.imageMessages('JPEG'));
  assert.equal(created.type, 'conversation.item.create');
  assert.equal(created.item.role, 'user');
  assert.deepEqual(created.item.content, [
    { type: 'input_image', image_url: 'data:image/jpeg;base64,JPEG' },
  ]);
});

test('the camera retires its oldest image instead of exhausting the session budget', () => {
  const p = profiles['qwen3-turn']({ ...config, turnMode: 'vad' });
  const ids = [];
  for (let i = 0; i < 8; i++) {
    const messages = plain(p.imageMessages('JPEG'));
    assert.equal(messages.length, 1, 'nothing to retire while under the budget');
    ids.push(messages[0].item.id);
  }
  // The engine counts what it already stores, so the delete has to lead.
  const ninth = plain(p.imageMessages('JPEG'));
  assert.deepEqual(ninth[0], { type: 'conversation.item.delete', item_id: ids[0] });
  assert.equal(ninth[1].type, 'conversation.item.create');
  assert.equal(new Set(ids).size, 8, 'item ids must be distinct to be deletable');

  // A new call reopens the budget; stale ids from the old one must not linger.
  assert.equal(plain(p.initialMessages(config, 'x')).length > 0, true);
  assert.equal(plain(p.imageMessages('JPEG')).length, 1);
});

test('AURA PTT profile sets duplex, is_speech append, commit on release, and shell flags', () => {
  const aura = profiles['aura-ptt']();
  const url = new URL(aura.url({ ...config, model: 'aurateam/AURA' }, 'http://localhost/'));
  assert.equal(url.searchParams.get('duplex'), '1');
  assert.equal(url.searchParams.get('model'), 'aurateam/AURA');
  assert.equal(aura.pushToTalk, true);
  assert.equal(aura.clientCommit, false);
  assert.equal(aura.camera, true);
  assert.equal(aura.stickyCamera, true);
  assert.equal(aura.requireVideoFrames, false);
  assert.equal(aura.autoCamera, false);
  assert.equal(aura.cameraIntervalMs, 500);
  assert.equal(aura.visionFollowWhileSpeaking, true);
  assert.equal(aura.halfDuplex, false);
  assert.equal(aura.playbackAck, true);
  assert.equal(aura.holdPlaybackUntilSecondChunk, true);
  assert.equal(aura.append('PCM', 'JPEG', { isSpeech: true }).is_speech, true);
  assert.equal(aura.append('PCM', 'JPEG', { isSpeech: false }).is_speech, false);
  assert.equal(aura.append('PCM', 'JPEG', { isSpeech: false }).video_frames[0], 'JPEG');
  assert.deepEqual(plain(aura.commitMessages()), [
    { type: 'input_audio_buffer.commit', create_response: true },
  ]);
  assert.equal(aura.ack('r1', 50).type, 'playback.ack');
  const [update] = aura.initialMessages({}, 'Be brief');
  assert.equal(update.session.instructions, 'Be brief');
  assert.equal(update.session.extra_body.auto_response, true);
});

test('AURA VAD vision-follow commit is non-speech and speech committed still begins', () => {
  const aura = profiles['aura-ptt']({ turnMode: 'vad' });
  assert.equal(aura.requireVideoFrames, true);
  assert.equal(aura.autoCamera, true);
  assert.equal(aura.holdPlaybackUntilSecondChunk, false);
  assert.equal(profiles['aura-ptt']({ turnMode: 'semantic_vad' }).holdPlaybackUntilSecondChunk, false);
  assert.equal(profiles['aura-ptt']({ turnMode: 'semantic_vad' }).requireVideoFrames, true);
  assert.deepEqual(plain(aura.commitMessages()), []);
  assert.deepEqual(plain(aura.commitMessages({ visionFollow: true })), [
    { type: 'input_audio_buffer.commit', create_response: true, is_speech: false },
  ]);
  assert.equal(aura.mapEvent({ type: 'input_audio_buffer.committed' }).kind, 'begin');
  assert.equal(aura.mapEvent({ type: 'input_audio_buffer.speech_started' }).kind, 'interrupt');
  assert.equal(aura.mapEvent({ type: 'input_audio_buffer.speech_started' }).userSpeech, true);
  assert.equal(aura.mapEvent({ type: 'input_audio_buffer.cleared' }).kind, 'vadIdle');
});

test('AURA does not open a second bubble for the same sentence after response.done', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  const sentence = '你好，我看到一个戴眼镜、穿黑T恤的男生正对着镜头说话呢。';
  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.delta', response_id: 'r1', delta: sentence,
  });
  await app.ui.handleEvent({ type: 'response.done', response_id: 'r1' });
  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.done', response_id: 'r2', transcript: sentence,
  });
  const turns = [...app.elements.get('conversation').children].filter((row) => row.children.length);
  assert.equal(turns.length, 1);
  assert.equal(turns[0].children[1].textContent, sentence);
  await app.ui.stopSession({ terminal: false });
});

test('AURA holds vision-follow from a tool call until its follow-up answers', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  await app.ui.handleEvent({ type: 'response.created', response_id: 'r1' });
  assert.equal(app.ui.state().visionTurnLocked, true);
  await app.ui.handleEvent({
    type: 'response.done',
    response_id: 'r1',
    response: { id: 'r1', output: [{ type: 'function_call', name: 'calculator', call_id: 'c1', arguments: '{}' }] },
  });
  assert.equal(app.ui.state().visionTurnLocked, true);
  const notice = app.elements.get('conversation').children
    .flatMap(row => row.children.map(child => child.textContent))
    .join('\n');
  assert.match(notice, /正在調用計算機，請稍等。/);
  await app.ui.handleEvent({ type: 'response.created', response_id: 'r2' });
  await app.ui.handleEvent({ type: 'response.done', response_id: 'r2' });
  assert.equal(app.ui.state().visionTurnLocked, false);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD holds vision-follow from a tool call through silence listen', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  await app.ui.handleEvent({ type: 'response.created', response_id: 'r1' });
  assert.equal(app.ui.state().visionTurnLocked, true);
  await app.ui.handleEvent({
    type: 'response.done',
    response_id: 'r1',
    response: { id: 'r1', output: [{ type: 'function_call', name: 'calculator', call_id: 'c1', arguments: '{}' }] },
  });
  assert.equal(app.ui.state().visionTurnLocked, true);
  await app.ui.handleEvent({
    type: 'response.listen',
    response: { status: 'listening', metadata: { reason: 'silence_or_noise', input_event_id: 'append-sil' } },
  });
  assert.equal(app.ui.state().visionTurnLocked, true);
  const before = app.sockets[0].sent.length;
  app.ui.setPendingFrame('A');
  app.ui.flushCapture();
  app.ui.setPendingFrame('B');
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.length, before, 'silence listen must not unlock idle vision-follow');
  assert.equal(app.ui.state().visionTurnLocked, true);
  await app.ui.handleEvent({ type: 'response.created', response_id: 'r2' });
  await app.ui.handleEvent({ type: 'response.done', response_id: 'r2' });
  assert.equal(app.ui.state().visionTurnLocked, false);
  await app.ui.stopSession({ terminal: false });
});

function tonePcm(rate, hz = 200) {
  const pcm = new Int16Array(rate);
  for (let index = 0; index < pcm.length; index += 1) {
    pcm[index] = Math.round(12000 * Math.sin((2 * Math.PI * hz * index) / rate));
  }
  return pcm;
}

function collectHeard(player, rate) {
  const heard = [];
  let silent = 0;
  for (let frame = 0; frame < 400 && heard.length < rate; frame += 1) {
    const block = renderPlayback(player);
    const peak = block.reduce((max, sample) => Math.max(max, Math.abs(sample)), 0);
    if (peak < 1e-4) {
      silent += 1;
      if (heard.length > 0 && silent > 5) break;
      continue;
    }
    silent = 0;
    for (const sample of block) heard.push(sample);
  }
  return heard;
}

function prefers200Hz(heard) {
  const body = heard.slice(2000, 10000);
  const corr = (lag) => {
    let score = 0;
    for (let index = 0; index < body.length - lag; index += 4) score += body[index] * body[index + lag];
    return score;
  };
  // 200 Hz period is 120 samples at 24 kHz; 300 Hz would prefer lag 80.
  return corr(120) > corr(80);
}

test('AURA playback at 1x plays the full chunk without raising its pitch', async () => {
  // aura_ptt.js ships playbackSpeed: 1 (real-time). The old 1.5x length bound
  // fails once the profile stopped time-stretching.
  const app = shell('aura-ptt', 'manual', { realPlayback: true });
  await app.ui.startSession();
  receive(app, { type: 'response.created', response: { id: 'r1' } });
  const rate = 24000;
  const pcm = tonePcm(rate);
  receive(app, {
    type: 'response.output_audio.delta',
    response_id: 'r1',
    delta: Buffer.from(pcm.buffer, pcm.byteOffset, pcm.byteLength).toString('base64'),
    format: 'pcm16',
    sample_rate_hz: rate,
  });
  await app.ui.awaitQueue();
  receive(app, { type: 'response.output_audio.done', response_id: 'r1' });
  receive(app, { type: 'response.done', response: { id: 'r1', status: 'completed' } });
  await app.ui.awaitQueue();
  const player = app.nodes.find(node => node.name === 'fullduplex-pcm-playback').player;
  const heard = collectHeard(player, rate);
  assert.ok(heard.length > 22000 && heard.length < 26000, `played ${heard.length} samples`);
  assert.ok(prefers200Hz(heard), 'a 200 Hz tone must stay near 200 Hz at 1x');
  await app.ui.stopSession({ terminal: false });
});

test('playback worklet at 1.5x shortens audio without raising its pitch', () => {
  // Keep time-stretch coverage without changing the shipped AURA profile speed.
  let Playback;
  const ctx = vm.createContext({
    sampleRate: 24000,
    AudioWorkletProcessor: class {
      constructor() { this.port = { postMessage() {} }; }
    },
    registerProcessor: (_name, cls) => { Playback = cls; },
  });
  vm.runInContext(fs.readFileSync(path.join(root, 'playback_worklet.js'), 'utf8'), ctx);
  const player = new Playback();
  const rate = 24000;
  player.handleMessage({
    type: 'audio', responseId: 'r1', pcm: tonePcm(rate), initialBufferMs: 0, playbackSpeed: 1.5,
  });
  player.handleMessage({ type: 'drain', responseId: 'r1' });
  const heard = collectHeard(player, rate);
  assert.ok(heard.length > 12000 && heard.length < 19000, `played ${heard.length} samples`);
  assert.ok(prefers200Hz(heard), 'a 200 Hz tone must not become 300 Hz');
});

function visionAppends(app) {
  return app.sockets[0].sent.filter(e => e.type === 'input_audio_buffer.append' && e.is_speech === false);
}

test('AURA vision-follow and PTT commits stamp unique event ids', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  app.ui.setPendingFrame('IDLE1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('IDLE2');
  app.ui.flushCapture();
  const first = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.commit').at(-1);
  assert.equal(first.event_id, 'web-commit-1');
  assert.equal(first.is_speech, false);
  app.ui.setPttHeld(true);
  app.ui.capture();
  app.ui.flushCapture();
  app.ui.setPttHeld(false);
  const second = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.commit').at(-1);
  assert.equal(second.event_id, 'web-commit-2');
  assert.notEqual(second.event_id, first.event_id);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD settles a late idle commit without locking vision or ending speech', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.setPendingFrame('IDLE1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('IDLE2');
  app.ui.flushCapture();
  const first = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.commit').at(-1);
  assert.equal(first.event_id, 'web-commit-1');
  assert.equal(first.is_speech, false);
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
  await app.ui.handleEvent({
    type: 'input_audio_buffer.committed',
    event: { no_response: true, realtime_event_id: first.event_id },
  });
  assert.equal(app.ui.state().userVadActive, true);
  assert.equal(app.ui.state().visionTurnLocked, false);
  assert.equal(app.ui.state().assistantActive, false);
  await app.ui.handleEvent({ type: 'input_audio_buffer.cleared' });
  app.ui.setPendingFrame('IDLE3');
  app.ui.flushCapture();
  app.ui.setPendingFrame('IDLE4');
  app.ui.flushCapture();
  const commits = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.commit');
  assert.equal(commits.at(-1).event_id, 'web-commit-2');
  assert.equal(new Set(commits.map((event) => event.event_id)).size, commits.length);
  await app.ui.stopSession({ terminal: false });
});

test('AURA shell holds speech until PTT and opens one vision turn per two frames', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  assert.equal(app.elements.get('pttButton').hidden, false);
  assert.equal(app.elements.get('sendTurnButton').hidden, true);
  assert.equal(app.elements.get('cameraButton').hidden, false);
  assert.equal(app.ui.microphoneUploadEnabled(), false);

  app.ui.capture();
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.some(e => e.type === 'input_audio_buffer.append'), false);

  app.ui.setPendingFrame('IDLE1');
  app.ui.flushCapture();
  assert.equal(visionAppends(app).length, 0, 'one frame must not open a turn');
  app.ui.setPendingFrame('IDLE2');
  app.ui.flushCapture();
  const idle = visionAppends(app).at(-1);
  assert.equal(idle.is_speech, false);
  assert.deepEqual(idle.video_frames, ['IDLE1', 'IDLE2'], 'two frames gate the turn and both go out as one clip');
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.commit');
  assert.equal(app.ui.state().assistantActive, false);

  app.ui.setPttHeld(true);
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  app.ui.setPendingFrame('FRAME1');
  app.ui.capture();
  app.ui.flushCapture();
  const speech = app.sockets[0].sent.find(e => e.type === 'input_audio_buffer.append' && e.is_speech === true);
  assert.equal(speech.video_frames[0], 'FRAME1');
  assert.equal(visionAppends(app).length, 1, 'speech must not wait for a second frame');

  app.ui.setPttHeld(false);
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.commit');
  assert.equal(app.ui.state().pttHeld, false);

  await app.ui.handleEvent({ type: 'response.created', response: { id: 'aura-r1' } });
  app.ui.setPendingFrame('LOCKED1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('LOCKED2');
  app.ui.flushCapture();
  assert.equal(visionAppends(app).length, 1, 'open text turn blocks the next vision commit');

  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.done', response_id: 'aura-r1', transcript: '看到了。',
  });
  assert.equal(app.ui.state().assistantActive, true, 'text end must not wait for playback');
  app.ui.flushCapture();
  assert.deepEqual(visionAppends(app).at(-1).video_frames, ['LOCKED1', 'LOCKED2']);
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.commit');

  await app.ui.handleEvent({ type: 'response.created', response: { id: 'aura-r2' } });
  app.ui.setPendingFrame('SILENT1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('SILENT2');
  app.ui.flushCapture();
  assert.equal(visionAppends(app).length, 2);
  await app.ui.handleEvent({ type: 'response.listen', response_id: 'aura-r2' });
  app.ui.flushCapture();
  assert.deepEqual(visionAppends(app).at(-1).video_frames, ['SILENT1', 'SILENT2']);
  await app.ui.stopSession({ terminal: false });
});

test('AURA shows one bubble per item and keeps repeated syllables', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  const said = '哎，你看到我吗？';
  const reply = '看到了，我正盯着你呢。';
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.completed', transcript: said, item_id: 'u1',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.completed', transcript: said, item_id: 'u1',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.completed', transcript: said, item_id: 'u3',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.delta', delta: '哈', item_id: 'u2',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.delta', delta: '哈', item_id: 'u2',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.completed', transcript: '哈哈', item_id: 'u2',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.delta', delta: '哈', item_id: 'u4',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.input_audio_transcription.delta', delta: '哈哈', item_id: 'u4',
  });
  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.delta', delta: reply, response_id: 'a1',
  });
  await app.ui.handleEvent({
    type: 'response.output_audio_transcript.done', transcript: reply, response_id: 'a1',
  });
  await app.ui.handleEvent({
    type: 'conversation.item.done',
    item: { id: 'item_a1', role: 'assistant', content: [{ type: 'output_audio', transcript: reply }] },
  });
  await app.ui.handleEvent({
    type: 'response.output_audio.delta', text: reply, audio: '', response_id: 'a1',
  });
  const turns = [...app.elements.get('conversation').children];
  assert.deepEqual(turns.map(row => row.children[1].textContent), [said, said, '哈哈', '哈哈哈', reply]);
  await app.ui.stopSession({ terminal: false });
});

test('AURA hold-to-talk stops local playback and does not cancel the response', async () => {
  const app = shell('aura-ptt', 'manual', { realPlayback: true });
  await app.ui.startSession();
  receive(app, { type: 'response.created', response: { id: 'old' } });
  receive(app, audioChunk('old'));
  receive(app, audioChunk('old'));
  await app.ui.awaitQueue();
  const player = app.nodes.find(node => node.name === 'fullduplex-pcm-playback').player;
  for (let index = 0; index < 75; index++) renderPlayback(player);
  assert.ok(renderPlayback(player).some(sample => sample !== 0));
  const sentBefore = app.sockets[0].sent.length;
  app.ui.setPttHeld(true);
  assertSilent(player);
  const extra = app.sockets[0].sent.slice(sentBefore);
  assert.ok(extra.every(event => event.type === 'playback.ack'), 'hold must not abort the server response');
  receive(app, audioChunk('old'));
  await app.ui.awaitQueue();
  assertSilent(player);
  await app.ui.stopSession({ terminal: false });
});

test('AURA sticky camera reuses the last frame on speech without a fresh pending', async () => {
  const app = shell('aura-ptt');
  await app.ui.startSession();
  app.ui.setPendingFrame('STICKY');
  app.ui.setPttHeld(true);
  app.ui.capture();
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.at(-1).video_frames[0], 'STICKY');
  // Pending cleared; sticky last frame still available for the next speech flush.
  app.ui.capture();
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.at(-1).video_frames[0], 'STICKY');
  await app.ui.stopSession({ terminal: false });
});

// Exercise the real WebSocket dispatch queue together with the actual playback
// processor: sending a clear message alone does not prove the speaker is silent.
function receive(app, event) {
  app.sockets[0].onmessage({ data: JSON.stringify(event) });
}

function audioChunk(responseId, extra = {}) {
  const pcm = new Int16Array(24000).fill(12000);
  return { type: 'response.output_audio.delta', response_id: responseId,
    delta: Buffer.from(pcm.buffer).toString('base64'), format: 'pcm16', sample_rate_hz: 24000, ...extra };
}

function renderPlayback(player) {
  const output = new Float32Array(128);
  player.process([], [[output]]);
  return output;
}

for (const queueNextAudio of [false, true]) {
  test(`JoyAI overlapping PTT acknowledges each response with next audio ${queueNextAudio ? 'queued' : 'pending'}`, async () => {
    const app = shell('joyai-turn', 'manual', { speechInput: true, realPlayback: true });
    await app.ui.startSession();
    receive(app, { type: 'response.created', response: { id: 'old' } });
    receive(app, audioChunk('old'));
    await app.ui.awaitQueue();
    app.ui.setPttHeld(true); app.ui.capture([1, 1, 1, 1]); app.ui.setPttHeld(false);
    assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.commit');
    receive(app, { type: 'response.done', response: { id: 'old', status: 'completed' } });
    receive(app, { type: 'response.created', response: { id: 'new' } });
    if (queueNextAudio) {
      receive(app, audioChunk('new'));
      receive(app, { type: 'response.done', response: { id: 'new', status: 'completed' } });
    }
    await app.ui.awaitQueue();
    const player = app.nodes.find(node => node.name === 'fullduplex-pcm-playback').player;
    for (let i = 0; i < 188; i += 1) renderPlayback(player);
    await Promise.resolve();
    const acks = () => app.sockets[0].sent.filter(message => message.type === 'playback.ack');
    assert.deepEqual(acks().map(message => [message.response_id, message.played_ms]), [['old', 1000]]);
    assert.equal(app.ui.state().assistantActive, true, 'draining old audio must not finish the new turn');
    if (!queueNextAudio) {
      receive(app, audioChunk('new'));
      receive(app, { type: 'response.done', response: { id: 'new', status: 'completed' } });
      await app.ui.awaitQueue();
    }
    for (let i = 0; i < 188; i += 1) renderPlayback(player);
    await Promise.resolve();
    assert.deepEqual(acks().map(message => [message.response_id, message.played_ms]), [['old', 1000], ['new', 1000]]);
    await app.echo();
    assert.equal(app.ui.state().assistantActive, false);
    await app.ui.stopSession({ terminal: false });
  });
}

for (const outcome of ['rejected', 'silent']) for (const settleBeforeDrain of [false, true]) {
  test(`JoyAI ${outcome} PTT after response.done settles ${settleBeforeDrain ? 'before' : 'after'} playback drains`, async () => {
    const app = shell('joyai-turn', 'manual', { speechInput: true, realPlayback: true });
    await app.ui.startSession();
    receive(app, { type: 'response.created', response: { id: 'old' } });
    receive(app, audioChunk('old'));
    receive(app, { type: 'response.done', response: { id: 'old', status: 'completed' } });
    await app.ui.awaitQueue();
    const player = app.nodes.find(node => node.name === 'fullduplex-pcm-playback').player;
    assert.ok(player.bufferedFrames() > 0);
    app.ui.setPttHeld(true); app.ui.capture([1, 1, 1, 1]); app.ui.setPttHeld(false);
    const commit = app.sockets[0].sent.at(-1);
    if (settleBeforeDrain) await app.ui.handleEvent(settledCommit(outcome, commit));
    while (player.bufferedFrames()) renderPlayback(player);
    renderPlayback(player);
    await Promise.resolve(); // Deliver the worklet's playback-drained message.
    if (!settleBeforeDrain) {
      await app.echo();
      assert.equal(app.ui.state().turnSubmitted, true, 'the pending hold must remain owned');
      await app.ui.handleEvent(settledCommit(outcome, commit));
    }
    await app.echo();
    assert.equal(app.ui.state().assistantActive, false);
    assert.equal(app.ui.state().turnSubmitted, false);
    assert.ok(app.sockets[0].sent.some(event => event.type === 'playback.ack' && event.response_id === 'old'));
    await app.turnWatchdog();
    assert.equal(app.ui.state().running, true);
    app.ui.setPendingFrame('next'); app.ui.flushCapture();
    assert.deepEqual(app.sockets[0].sent.at(-2).video_frames, ['next']);
    await app.ui.stopSession({ terminal: false });
  });
}

async function playingVad(options = {}) {
  const app = shell(options.profile || 'qwen3-turn', 'vad', { realPlayback: true, speechInput: true, ...options });
  await app.ui.startSession();
  receive(app, { type: 'response.created', response: { id: 'old' } });
  receive(app, audioChunk('old'));
  await app.ui.awaitQueue();
  app.player = app.nodes.find(node => node.name === 'fullduplex-pcm-playback').player;
  // Advance through the initial 400 ms playback buffer.
  for (let index = 0; index < 75; index++) renderPlayback(app.player);
  assert.ok(renderPlayback(app.player).some(sample => sample !== 0));
  return app;
}

function assertSilent(player) {
  assert.equal(player.bufferedFrames(), 0, 'interrupted audio must leave the playback queue');
  assert.ok(renderPlayback(player).every(sample => sample === 0), 'speaker must output silence');
}

for (const terminal of [false, true]) {
  test(`Qwen speech interrupts actual playback after generation completed=${terminal}`, async () => {
    const app = await playingVad();
    if (terminal) {
      receive(app, { type: 'response.output_audio.done', response_id: 'old' });
      receive(app, { type: 'response.done', response: { id: 'old', status: 'completed' } });
      await app.ui.awaitQueue();
    }
    receive(app, { type: 'input_audio_buffer.speech_started', item_id: 'next', audio_start_ms: 1000 });
    await app.ui.awaitQueue();
    assertSilent(app.player);
    assert.equal(app.ui.microphoneUploadEnabled(), true);
    const ack = app.sockets[0].sent.find(event => event.type === 'playback.ack');
    assert.equal(ack.response_id, 'old');
    assert.equal(ack.played_ms, 5, 'ack only the 128 frames actually played, not all queued audio');
    await app.ui.stopSession({ terminal: false });
  });
}

test('Qwen cancellation preempts pending decode and does not delay the next response', async () => {
  let releaseDecode;
  const app = await playingVad({ decodeAudioData: () => new Promise(resolve => { releaseDecode = resolve; }) });
  receive(app, audioChunk('old', { format: 'wav' }));
  await flushTasks();
  assert.equal(typeof releaseDecode, 'function');
  receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
  await flushTasks();
  assertSilent(app.player);
  receive(app, { type: 'response.created', response: { id: 'new' } });
  receive(app, audioChunk('new'));
  await flushTasks();
  assert.equal(app.player.activeResponseId, 'new');
  assert.equal(app.player.bufferedFrames(), 24000);
  releaseDecode({ sampleRate: 24000, getChannelData: () => new Float32Array(24000).fill(0.4) });
  await flushTasks();
  assert.equal(app.player.bufferedFrames(), 24000, 'old decoded audio must not enter the new response');
  await app.ui.stopSession({ terminal: false });
});

test('Qwen interruption rejects queued and late audio for the cancelled response', async () => {
  const app = await playingVad();
  receive(app, audioChunk('old'));
  receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
  receive(app, audioChunk('old'));
  await app.ui.awaitQueue();
  assertSilent(app.player);
  await app.ui.stopSession({ terminal: false });
});

test('late cancellation of an old Qwen response does not clear a newer response', async () => {
  const app = await playingVad();
  receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
  await app.ui.awaitQueue();
  receive(app, { type: 'response.created', response: { id: 'new' } });
  receive(app, audioChunk('new'));
  await app.ui.awaitQueue();
  receive(app, { type: 'output_audio_buffer.cleared', response_id: 'old' });
  receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
  await app.ui.awaitQueue();
  assert.equal(app.player.activeResponseId, 'new');
  assert.equal(app.player.bufferedFrames(), 24000);
  assert.equal(app.ui.state().assistantActive, true);
  await app.ui.stopSession({ terminal: false });
});

test('Qwen speech interruption follows accepted turn detection; MiniCPM mapping stays unchanged', () => {
  const qwen = profiles['qwen3-turn']({ turnMode: 'vad' });
  const speech = { type: 'input_audio_buffer.speech_started', item_id: 'next' };
  assert.equal(qwen.mapEvent(speech).kind, 'interrupt');
  qwen.mapEvent({ type: 'session.updated', session: { audio: { input: { turn_detection: {
    type: 'server_vad', interrupt_response: false,
  } } } } });
  assert.equal(qwen.mapEvent(speech).kind, 'ignore');
  qwen.mapEvent({ type: 'session.updated', session: { audio: { input: { turn_detection: null } } } });
  assert.equal(qwen.mapEvent(speech).kind, 'ignore');
  qwen.mapEvent({ type: 'session.updated', session: { audio: { input: { turn_detection: {
    type: 'server_vad', interrupt_response: true,
  } } } } });
  assert.equal(qwen.mapEvent(speech).kind, 'interrupt');
  assert.equal(profiles['qwen3-turn']({ turnMode: 'manual' }).mapEvent(speech).kind, 'ignore');
  assert.equal(profiles['minicpm-native']().mapEvent(speech).kind, 'ignore');
});

test('late old-response controls cannot invalidate a newer pending decode', async () => {
  let releaseDecode;
  const app = await playingVad({ decodeAudioData: () => new Promise(resolve => { releaseDecode = resolve; }) });
  receive(app, { type: 'input_audio_buffer.speech_started', item_id: 'next', audio_start_ms: 1000 });
  await app.ui.awaitQueue();
  receive(app, { type: 'response.created', response: { id: 'new' } });
  receive(app, audioChunk('new', { format: 'wav' }));
  await flushTasks();
  assert.equal(typeof releaseDecode, 'function');
  receive(app, { type: 'output_audio_buffer.cleared', response_id: 'old' });
  receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
  releaseDecode({ sampleRate: 24000, getChannelData: () => new Float32Array(24000).fill(0.4) });
  await app.ui.awaitQueue();
  assert.equal(app.player.activeResponseId, 'new');
  assert.equal(app.player.bufferedFrames(), 24000);
  assert.equal(app.ui.state().assistantActive, true);
  await app.ui.stopSession({ terminal: false });
});

test('normal completion still waits for decoding before draining playback', async () => {
  let releaseDecode;
  const app = await playingVad({ decodeAudioData: () => new Promise(resolve => { releaseDecode = resolve; }) });
  receive(app, audioChunk('old', { format: 'wav' }));
  await flushTasks();
  receive(app, { type: 'response.output_audio.done', response_id: 'old' });
  receive(app, { type: 'response.done', response: { id: 'old', status: 'completed' } });
  await flushTasks();
  assert.equal(app.player.drain, null);
  releaseDecode({ sampleRate: 24000, getChannelData: () => new Float32Array(24000).fill(0.4) });
  await app.ui.awaitQueue();
  assert.equal(app.player.bufferedFrames(), 47872);
  assert.equal(app.player.drain.responseId, 'old');
  await app.ui.stopSession({ terminal: false });
});

test('interrupting an old decode preserves a newer response already waiting in the event queue', async () => {
  let releaseDecode;
  const app = await playingVad({ decodeAudioData: () => new Promise(resolve => { releaseDecode = resolve; }) });
  receive(app, audioChunk('old', { format: 'wav' }));
  await flushTasks();
  receive(app, { type: 'response.created', response: { id: 'new' } });
  receive(app, audioChunk('new'));
  receive(app, { type: 'output_audio_buffer.cleared', response_id: 'old' });
  await flushTasks();
  assert.equal(app.player.activeResponseId, 'new');
  assert.equal(app.player.bufferedFrames(), 24000);
  releaseDecode({ sampleRate: 24000, getChannelData: () => new Float32Array(24000).fill(0.4) });
  await flushTasks();
  assert.equal(app.player.bufferedFrames(), 24000);
  await app.ui.stopSession({ terminal: false });
});

for (const terminal of [false, true]) {
  for (const interrupt of [
    { type: 'input_audio_buffer.speech_started', item_id: 'next', audio_start_ms: 1000 },
    { type: 'output_audio_buffer.cleared', response_id: 'old' },
    { type: 'response.done', response: { id: 'old', status: 'cancelled' } },
  ]) {
    test(`JoyAI VAD ${interrupt.type} clears playback after generation completed=${terminal}`, async () => {
      const app = await playingVad({ profile: 'joyai-turn' });
      if (terminal) {
        receive(app, { type: 'response.done', response: { id: 'old', status: 'completed' } });
        await app.ui.awaitQueue();
      }
      receive(app, interrupt);
      await app.ui.awaitQueue();
      assertSilent(app.player);
      assert.equal(app.ui.microphoneUploadEnabled(), true);
      const ack = app.sockets[0].sent.find(event => event.type === 'playback.ack');
      assert.equal(ack.response_id, 'old');
      assert.equal(ack.played_ms, 5);
      receive(app, audioChunk('old'));
      await app.ui.awaitQueue();
      assertSilent(app.player);
      receive(app, { type: 'response.created', response: { id: 'new' } });
      receive(app, audioChunk('new'));
      await app.ui.awaitQueue();
      receive(app, { type: 'output_audio_buffer.cleared', response_id: 'old' });
      receive(app, { type: 'response.done', response: { id: 'old', status: 'cancelled' } });
      await app.ui.awaitQueue();
      assert.equal(app.player.activeResponseId, 'new');
      assert.equal(app.player.bufferedFrames(), 24000);
      assert.equal(app.ui.state().assistantActive, true);
      await app.ui.stopSession({ terminal: false });
    });
  }
}

test('JoyAI camera and PTT profiles keep their existing speech-start handling', () => {
  const speech = { type: 'input_audio_buffer.speech_started', item_id: 'next' };
  for (const config of [{}, { speechInput: true, turnMode: 'manual' }]) {
    assert.equal(profiles['joyai-turn'](config).mapEvent(speech).kind, 'ignore');
  }
});


test('MiniCPM muted microphone sends each fresh camera frame without audio or commit', async () => {
  const app = shell('minicpm-native');
  await app.ui.startSession();
  app.ui.capture();
  app.ui.flushCapture();
  app.ui.capture();
  app.ui.setPendingFrame('PRE_MUTE');
  app.ui.toggleMute();
  const audioSamples = app.sockets[0].sent
    .filter(e => typeof e.audio === 'string')
    .reduce((total, e) => total + Buffer.from(e.audio, 'base64').length / 2, 0);
  assert.equal(audioSamples, 16000, 'mute closes the open 1 s unit with silence');
  assert.deepEqual(app.sockets[0].sent.at(-1).video_frames, ['PRE_MUTE']);
  app.ui.setPendingFrame('VISION1');
  app.ui.flushCapture();
  assert.deepEqual(app.sockets[0].sent.at(-1), {
    type: 'input_audio_buffer.append', video_frames: ['VISION1'],
  });
  const count = app.sockets[0].sent.length;
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.length, count, 'no repeated frame or empty append');
  app.ui.setPendingFrame('VISION2');
  app.ui.flushCapture();
  assert.deepEqual(app.sockets[0].sent.at(-1).video_frames, ['VISION2']);
  app.ui.toggleMute();
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.length, count + 1, 'old captured audio was discarded');
  app.ui.capture();
  app.ui.setPendingFrame('OMNI');
  app.ui.flushCapture();
  assert.equal(typeof app.sockets[0].sent.at(-1).audio, 'string');
  assert.deepEqual(app.sockets[0].sent.at(-1).video_frames, ['OMNI']);
  assert.equal(app.sockets[0].sent.some(e => e.type === 'input_audio_buffer.commit'), false);
  const sentBeforeBoundaryMute = app.sockets[0].sent.length;
  app.ui.toggleMute();
  app.ui.toggleMute();
  const unitSamples = app.sockets[0].sent
    .filter(e => typeof e.audio === 'string')
    .reduce((total, e) => total + Buffer.from(e.audio, 'base64').length / 2, 0);
  assert.equal(unitSamples % 16000, 0, 'a second mute also lands on a unit boundary');
  app.ui.toggleMute();
  assert.equal(
    app.sockets[0].sent.length,
    sentBeforeBoundaryMute + 1,
    'muting on a unit boundary sends no extra silence',
  );
});

test('muted Qwen manual profile does not send MiniCPM frame-only input', async () => {
  const app = shell('qwen3-turn');
  await app.ui.startSession();
  app.ui.toggleMute();
  app.ui.setPendingFrame('FRAME');
  app.ui.flushCapture();
  assert.equal(app.sockets[0].sent.some(e => e.type === 'input_audio_buffer.append'), false);
});

test('Qwen3 camera startup does not poll for a buffered frame', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.ui.startSession();
  const opening = app.ui.startCamera();
  await Promise.race([
    opening,
    new Promise((_, reject) => {
      setTimeout(() => reject(new Error('Qwen3 startCamera waited for buffered frames')), 50);
    }),
  ]);
  assert.notEqual(app.ui.state().cameraTimer, null);
  app.ui.stopCamera();
  assert.equal(app.ui.state().cameraTimer, null);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD camera close during startup installs no camera timer', async () => {
  const app = shell('aura-ptt', 'vad');
  const preview = app.elements.get('cameraPreview');
  preview.videoWidth = preview.videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.stopCamera();
  preview.videoWidth = preview.videoHeight = 0;
  const opening = app.ui.startCamera();
  for (let i = 0; i < 50 && !app.waitingForCameraFrame(); i++) await Promise.resolve();
  assert.equal(app.waitingForCameraFrame(), true);
  assert.equal(app.ui.state().cameraStream, true);
  app.ui.stopCamera();
  await app.until(opening);
  assert.equal(app.ui.state().running, true);
  assert.equal(app.ui.state().cameraTimer, null);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD mute sends silence until speech_stopped', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.setPendingFrame('LIVE');
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
  assert.equal(app.ui.state().userVadActive, true);
  app.ui.toggleMute();
  const capture = app.nodes.find((node) => node.name === 'fullduplex-pcm-capture');
  capture.port.onmessage({ data: new Int16Array(160).fill(16384).buffer });
  app.ui.flushCapture();
  const last = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append').at(-1);
  assert.ok(last);
  assert.ok(Buffer.from(last.audio, 'base64').every((byte) => byte === 0));
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_stopped' });
  assert.equal(app.ui.state().userVadActive, false);
  app.ui.toggleMute();
  await app.ui.stopSession({ terminal: false });
});

test('overlap log keeps real decisions and filters silent drops', async () => {
  const app = shell('qwen3-turn', 'vad');
  const log = app.elements.get('eventLog');
  const before = log.children.length;
  await app.ui.handleEvent({ type: 'overlap.decision', action: 'drop', reason: 'silence_or_noise' });
  assert.equal(log.children.length, before);
  await app.ui.handleEvent({ type: 'overlap.decision', action: 'barge_in', reason: 'server_vad_speech_started' });
  assert.equal(log.children.length, before + 1);
});

test('silence before response.created leaves the turn interruptible', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  await app.ui.handleEvent({ type: 'input_audio_buffer.committed' });
  await app.ui.handleEvent({ type: 'response.listen', reason: 'silence_or_noise' });
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
  assert.equal(app.ui.state().visionTurnLocked, false);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD idle watch waits for playback drain after a later audio delta', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  await app.ui.handleEvent({ type: 'input_audio_buffer.committed' });
  await app.ui.handleEvent({ type: 'response.created', response: { id: 'r1' } });
  await app.ui.handleEvent({
    type: 'response.output_audio.delta', delta: 'AAAAAA==', response_id: 'r1',
  });
  await app.ui.awaitQueue();
  const playback = app.nodes.find((node) => node.name === 'fullduplex-pcm-playback');
  playback.port.onmessage({ data: { type: 'playback-started', responseId: 'r1' } });
  await app.ui.handleEvent({ type: 'input_audio_buffer.committed', event: { overlap_deferred: true } });
  assert.equal(app.ui.state().playbackComplete, false);
  await app.ui.handleEvent({
    type: 'response.output_audio.delta', delta: 'AAAAAA==', response_id: 'r1',
  });
  await app.ui.awaitQueue();
  await app.ui.handleEvent({ type: 'response.done', response: { id: 'r1', status: 'completed' } });
  assert.equal(app.ui.state().visionTurnLocked, false);
  assert.equal(app.ui.state().playbackComplete, false);
  const visionBefore = visionAppends(app).length;
  app.ui.setPendingFrame('TICK1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('TICK2');
  app.ui.flushCapture();
  assert.equal(visionAppends(app).length, visionBefore, 'no vision commit until drain');
  assert.equal(app.ui.microphoneUploadEnabled(), true);
  const sentBeforeMic = app.sockets[0].sent.length;
  app.ui.capture([11, 22]);
  app.ui.flushCapture();
  assert.ok(app.sockets[0].sent.length > sentBeforeMic);
  playback.port.onmessage({
    data: { type: 'playback-drained', responseId: 'r1', playedMs: 20, underrunMs: 0 },
  });
  assert.equal(app.ui.state().playbackComplete, true);
  app.ui.setPendingFrame('AFTER1');
  app.ui.flushCapture();
  app.ui.setPendingFrame('AFTER2');
  app.ui.flushCapture();
  assert.ok(visionAppends(app).length > visionBefore);
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD camera-off drops queued microphone audio', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.setPendingFrame('BEFORE');
  app.ui.capture([11, 22]);
  app.ui.stopCamera();
  assert.equal(app.ui.pendingCaptureLength(), 0);
  app.ui.capture([33, 44]);
  app.ui.flushCapture();
  const beforeOff = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append').length;
  app.ui.capture([33, 44]);
  app.ui.flushCapture();
  assert.equal(
    app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append').length,
    beforeOff,
  );
  app.ui.setPendingFrame('AFTER');
  app.ui.capture([55, 66]);
  app.ui.flushCapture();
  const after = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append');
  assert.ok(after.length > beforeOff);
  assert.equal(after.at(-1).video_frames[0], 'AFTER');
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD camera-off mid-utterance clears the turn so reopen starts fresh', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.setPendingFrame('LIVE');
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
  assert.equal(app.ui.state().userVadActive, true);
  app.ui.capture([11, 22]);
  app.ui.stopCamera();
  assert.equal(app.ui.pendingCaptureLength(), 0);
  assert.equal(app.ui.state().userVadActive, false);
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.clear');
  const capture = app.nodes.find((node) => node.name === 'fullduplex-pcm-capture');
  capture.port.onmessage({ data: new Int16Array(160).fill(16384).buffer });
  app.ui.flushCapture();
  const afterOff = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append');
  assert.ok(afterOff.every((event) => Array.isArray(event.video_frames) && event.video_frames.length));
  app.ui.setPendingFrame('AFTER');
  app.ui.capture([55, 66]);
  app.ui.flushCapture();
  const last = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append').at(-1);
  assert.equal(last.video_frames[0], 'AFTER');
  await app.ui.stopSession({ terminal: false });
});

for (const begin of [{ type: 'input_audio_buffer.committed' }, { type: 'response.created', response_id: 'old' }]) {
  test(`AURA VAD resumes idle observations after interrupting ${begin.type} and clearing`, async () => {
    const app = shell('aura-ptt', 'vad');
    app.elements.get('cameraPreview').videoWidth = 64;
    app.elements.get('cameraPreview').videoHeight = 64;
    await app.until(app.ui.startSession());
    await app.ui.handleEvent(begin);
    assert.equal(app.ui.state().visionTurnLocked, true);
    await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
    await app.ui.handleEvent({ type: 'response.done', response: { id: 'old', status: 'cancelled' } });
    app.ui.stopCamera();
    assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.clear');
    await app.ui.handleEvent({ type: 'input_audio_buffer.cleared' });
    await app.ui.startCamera();
    await app.ui.handleEvent({ type: 'response.listen', response: { metadata: { reason: 'silence_or_noise' } } });
    const before = app.sockets[0].sent.length;
    for (const frame of ['B', 'C']) {
      app.ui.setPendingFrame(frame);
      app.ui.flushCapture();
    }
    const sent = app.sockets[0].sent.slice(before);
    assert.equal(sent.length, 2);
    assert.deepEqual(plain(sent[0].video_frames), ['B', 'C']);
    assert.equal(sent[1].type, 'input_audio_buffer.commit');
    await app.ui.handleEvent({ type: 'response.created', response_id: 'new' });
    await app.ui.handleEvent({ type: 'output_audio_buffer.cleared', response_id: 'old' });
    assert.equal(app.ui.state().visionTurnLocked, true);
    await app.ui.stopSession({ terminal: false });
  });
}

test('AURA VAD camera-off before speech_started still clears and ignores the late start', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.setPendingFrame('LIVE');
  app.ui.capture([11, 22]);
  app.ui.flushCapture();
  assert.ok(app.sockets[0].sent.some((event) => event.type === 'input_audio_buffer.append'));
  app.ui.stopCamera();
  assert.equal(app.sockets[0].sent.at(-1).type, 'input_audio_buffer.clear');
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_stopped' });
  assert.equal(app.ui.state().ignoreVadStartUntilCleared, true);
  await app.ui.handleEvent({ type: 'input_audio_buffer.speech_started' });
  assert.equal(app.ui.state().userVadActive, false);
  await app.ui.handleEvent({ type: 'input_audio_buffer.cleared' });
  await app.ui.startCamera();
  app.ui.setPendingFrame('AFTER');
  app.ui.capture([55, 66]);
  app.ui.flushCapture();
  const last = app.sockets[0].sent.filter((event) => event.type === 'input_audio_buffer.append').at(-1);
  assert.equal(last.video_frames[0], 'AFTER');
  await app.ui.stopSession({ terminal: false });
});

test('AURA VAD camera-off drops a queued idle frame so reopen does not mix sessions', async () => {
  const app = shell('aura-ptt', 'vad');
  app.elements.get('cameraPreview').videoWidth = 64;
  app.elements.get('cameraPreview').videoHeight = 64;
  await app.until(app.ui.startSession());
  app.ui.queueVisionFrame('A');
  assert.deepEqual(plain(app.ui.visionFollowQueue()), ['A']);
  app.ui.stopCamera();
  assert.deepEqual(plain(app.ui.visionFollowQueue()), []);
  const sentBefore = app.sockets[0].sent.length;
  await app.ui.startCamera();
  app.ui.setPendingFrame('B');
  app.ui.flushCapture();
  assert.deepEqual(plain(app.ui.visionFollowQueue()), ['B']);
  assert.equal(
    app.sockets[0].sent.slice(sentBefore).filter((event) => event.is_speech === false && event.video_frames).length,
    0,
  );
  app.ui.setPendingFrame('C');
  app.ui.flushCapture();
  const follow = app.sockets[0].sent.slice(sentBefore).filter((event) => event.is_speech === false && event.video_frames);
  assert.deepEqual(plain(follow.at(-1).video_frames), ['B', 'C']);
  await app.ui.stopSession({ terminal: false });
});

test('Qwen3 camera-off keeps queued microphone audio', async () => {
  const app = shell('qwen3-turn', 'vad');
  await app.until(app.ui.startSession());
  app.ui.capture([11, 22]);
  assert.ok(app.ui.pendingCaptureLength() > 0);
  app.ui.stopCamera();
  assert.ok(app.ui.pendingCaptureLength() > 0);
  await app.ui.stopSession({ terminal: false });
});

test('Qwen server-managed camera history keeps all sources without client timestamp injection', () => {
  const profile = profiles['qwen3-turn']({ ...config, turnMode: 'vad', serverCameraHistory: true });
  for (let i = 1; i <= 600; i++) {
    const [event, extra] = plain(profile.imageMessages('JPEG'));
    assert.equal(extra, undefined);
    assert.equal(event.type, 'conversation.item.create');
    assert.equal(event.item.id, 'camera_' + i);
    assert.deepEqual(event.item.content, [{ type: 'input_image', image_url: 'data:image/jpeg;base64,JPEG' }]);
  }
});
