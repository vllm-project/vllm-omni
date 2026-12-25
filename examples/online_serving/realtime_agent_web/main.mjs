// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { Agent, errorOf } from './agent.mjs';
import { form } from './form.mjs';
import { qwen3Omni } from './qwen3_omni.mjs';
import { HEIGHT, squares, WIDTH } from './screen.mjs';

const SAMPLE_RATE = 16_000;
const MAX_UNSENT_BYTES = 256 * 1024;
const OPEN_TIMEOUT_MS = 30_000;
const CLOSE_TIMEOUT_MS = 1000;
const QUESTION_TIMEOUT_MS = 10_000;
const CHUNK_MS = 32;
const TRIM_CHUNKS = 12;
const RECENT_CHUNKS = 32;
const KEPT_CHUNKS = 100;
const SAME_REQUEST_GAP = 62;
const PAUSE = Array(22).fill(new ArrayBuffer(1024));
const SERVER_BUSY = 'The server is busy with another session. Close that one, or press Start again in a minute.';
const TASKS = { squares, form };
const NOUNS = { click: 'click', type_text: 'text' };
const OUTCOMES = {
  speaking: ({ kind }) => `${NOUNS[kind]} not applied, you were speaking`,
  finished: ({ kind }) => `${NOUNS[kind]} not applied, your request was finished`,
  waiting: ({ kind }) => `${NOUNS[kind]} not applied, the model had chosen to wait`,
  invalid: ({ kind }) => `${NOUNS[kind]} not applied, no valid ${kind === 'click' ? 'x and y' : 'text'}`,
  spoken: ({ kind }) => `${NOUNS[kind]} not applied, you had started to speak`,
  unasked: ({ kind }) => `${NOUNS[kind]} not applied, you had not asked to send the form`,
  replaced: ({ kind }) => `${NOUNS[kind]} not applied, a newer plan had started`,
  dropped: ({ kind }) => `${NOUNS[kind]} not applied, the plan had stopped before it`,
  after_stop: ({ kind }) => `${NOUNS[kind]} not applied, the session had stopped`,
};

const WAITING = 'Waiting for you to speak';

const byId = (id) => document.getElementById(id);
const canvas = byId('screen');
const context = canvas.getContext('2d');
let task;
let screen;
let session = null;
let trace = [];
let changedAt = null;
let prompted = '';

canvas.width = WIDTH;
canvas.height = HEIGHT;
showTask();

function showTask() {
  task = TASKS[byId('task').value];
  const made = new task.Screen({ onMoved: () => made === screen && screenMoved() });
  screen = made;
  screen.draw(context);
  canvas.setAttribute('aria-label', task.label);
  byId('hint').textContent = task.hint;
  byId('marker').hidden = true;
}

function clearLog() {
  trace = [];
  changedAt = null;
  byId('marker').hidden = true;
  byId('log').replaceChildren();
}

function status(text) {
  byId('status').textContent = text;
}

function note(kind, fields = {}) {
  const row = { at_ms: Math.round(performance.now() * 10) / 10, kind, ...fields };
  trace.push(row);
  if (kind === 'speech_started') status('Hearing you…');
  else if (kind === 'speech_stopped') {
    changedAt = { at: row.at_ms, what: 'the server heard you stop' };
    status('Working…');
  } else if (kind === 'waiting') status((!screen.moving && screen.prompt) || WAITING);
  else if (kind in NOUNS) showAction(row);
  else if (kind === 'text') addLine('Model', `said “${row.text}”`);
  else if (kind === 'request' && row.error) addLine('Page', `could not ask what kind of request that was: ${row.error}`);
  else if (kind === 'error') addLine('Server', row.message ?? row.code ?? 'unknown error');
}

function addLine(who, text) {
  const line = document.createElement('li');
  const name = document.createElement('b');
  name.textContent = who;
  line.append(name, ` ${text}`);
  byId('log').prepend(line);
}

function showAction(row) {
  const applied = row.outcome === 'hit' || row.outcome === 'empty';
  let text = (task.outcomes[row.outcome] ?? OUTCOMES[row.outcome])(row);
  if (applied) {
    if (screen.message) text += ` (${screen.message.replace(/\.$/, '')})`;
    if (row.kind === 'click') {
      const marker = byId('marker');
      marker.style.left = `${(100 * row.x) / WIDTH}%`;
      marker.style.top = `${(100 * row.y) / HEIGHT}%`;
      marker.dataset.by = row.by;
      marker.hidden = false;
    }
    if (row.by === 'model' && changedAt) {
      row.since_change_ms = Math.round(row.at_ms - changedAt.at);
      const seconds = (row.since_change_ms / 1000).toFixed(2);
      if (seconds !== '0.00') text += `, ${seconds} s after ${changedAt.what}`;
    }
  }
  addLine(row.by === 'model' ? 'Model' : 'You', text);
}

function screenMoved() {
  screen.draw(context);
  byId('marker').hidden = true;
  note('moved', { layout: screen.layout, ...screen.state });
  changedAt = { at: trace.at(-1).at_ms, what: task.changed };
  showPrompt();
  if (session?.ready) session.agent.screenMoved();
}

function showPrompt() {
  if (session && screen.prompt) status(screen.prompt);
  else if (session && prompted && byId('status').textContent === prompted) status(WAITING);
  prompted = screen.prompt;
}

function clicked(event) {
  const x = (event.offsetX * WIDTH) / canvas.clientWidth;
  const y = (event.offsetY * HEIGHT) / canvas.clientHeight;
  const layout = screen.layout;
  if (screen.moving) return;
  const target = screen.click(x, y, 'user');
  note('click', { by: 'user', outcome: target ? 'hit' : 'empty', [task.target]: target, x, y, layout });
}

canvas.addEventListener('pointerdown', (event) => task.plans || clicked(event));
canvas.addEventListener('click', (event) => task.plans && clicked(event));

function realtimeUrl(server, model) {
  const url = new URL('/v1/realtime', server.replace(/^http/, 'ws'));
  url.search = new URLSearchParams({ duplex: '1', autostart: '0', model });
  return url;
}

class Session {
  #media = null;
  #audio = null;
  #socket = null;
  #ended = false;
  #url = null;
  #chunks = [];
  #said = [];
  #from = null;
  #until = -Infinity;
  #waiting = null;
  #burst = 0;
  #question = null;

  constructor(setup, model, help) {
    this.setup = setup;
    this.model = model;
    this.help = help;
    this.ready = false;
    this.agent = new Agent({
      model: setup,
      screen,
      task,
      help,
      note: (kind, fields) => {
        const said = this.#said;
        this.#remember(kind, fields);
        note(kind, fields);
        if (!help || this.#said === said) return;
        this.#question?.abort();
        if (task.asksKind) this.#ask();
      },
      question: () => this.#ask(),
      restart: () => this.#restart(),
      send: (event) => this.#send(event),
      screenshot: () => canvas.toDataURL('image/jpeg', 0.9),
      end: (reason) => this.end(reason),
    });
  }

  async open(server) {
    try {
      const url = realtimeUrl(server, this.model);
      if (!navigator.mediaDevices) throw new Error('the microphone needs https or localhost.');
      status('Waiting for the microphone…');
      this.#media = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true },
      });
      if (this.#ended) return this.#closeMicrophone();
      this.#media.getAudioTracks()[0].onended = () => this.end('The microphone was disconnected.');
      this.#audio = new AudioContext({ sampleRate: SAMPLE_RATE });
      await this.#audio.audioWorklet.addModule('mic_worklet.mjs');
      if (this.#ended) return;
      const capture = new AudioWorkletNode(this.#audio, 'mic-capture');
      capture.port.onmessage = ({ data }) => this.#sendAudio(data);
      this.#audio.createMediaStreamSource(this.#media).connect(capture).connect(this.#audio.destination);
      status('Connecting…');
      this.#connect(url);
    } catch (error) {
      this.end(`Could not start: ${error.message}`);
    }
  }

  #remember(kind, { ms, replayed } = {}) {
    if (kind === 'speech_started') this.#from = replayed ? null : Math.floor(ms / CHUNK_MS);
    else if (kind === 'speech_stopped' && this.#from !== null) {
      const until = Math.ceil(ms / CHUNK_MS);
      const continued = this.#from - this.#until < SAME_REQUEST_GAP;
      this.#said = [...(continued ? this.#said : []), ...this.#chunks.slice(this.#from, until - TRIM_CHUNKS)];
      this.#until = until;
      this.#from = null;
    }
  }

  async #ask() {
    const { Help } = this.setup;
    const question = (this.#question = new AbortController());
    const asked = performance.now();
    let answer;
    try {
      const response = await fetch(new URL('/v1/chat/completions', this.#url.href.replace(/^ws/, 'http')), {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(Help.question(task.question, this.model, this.#said, SAMPLE_RATE)),
        signal: AbortSignal.any([question.signal, AbortSignal.timeout(QUESTION_TIMEOUT_MS)]),
      });
      if (!response.ok) throw new Error(`the server answered ${response.status}`);
      answer = Help.answer(task.question, (await response.json()).choices?.[0]?.message?.content);
    } catch (error) {
      answer = { kind: 'unclear', error: error.message };
    }
    if (question.signal.aborted) return;
    const { kind, ...rest } = answer;
    note('request', { asks: kind, ...rest, ms: Math.round(performance.now() - asked) });
    this.agent.understood(answer);
  }

  #restart() {
    const old = this.#socket;
    this.#socket = null;
    this.ready = false;
    this.#waiting = this.#chunks.slice(-RECENT_CHUNKS);
    old.onmessage = ({ data }) => JSON.parse(data).type === 'session.closed' && old.close();
    old.onclose = () => this.#ended || this.#connect(this.#url);
    old.send(JSON.stringify({ type: 'session.close' }));
    setTimeout(() => old.close(), CLOSE_TIMEOUT_MS);
  }

  #replay() {
    const live = this.#waiting;
    this.#waiting = null;
    this.#chunks = [];
    this.#from = null;
    this.#until = -Infinity;
    for (const pcm of [...this.#said, ...PAUSE, ...live]) this.#sendPcm(pcm);
    this.#burst = this.#socket.bufferedAmount;
    return this.#said.length * CHUNK_MS;
  }

  end(reason) {
    if (this.#ended) return;
    this.#ended = true;
    this.agent.stop();
    this.#question?.abort();
    note('stopped', { reason });
    this.#closeMicrophone();
    const socket = this.#socket;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'session.close' }));
      setTimeout(() => socket.close(), CLOSE_TIMEOUT_MS);
    } else socket?.close();
    session = null;
    status(reason);
    showRunning(false);
  }

  #connect(url) {
    this.#url = url;
    const socket = new WebSocket(url);
    this.#socket = socket;
    const opening = { type: 'session.update', session: this.setup.session(this.model, SAMPLE_RATE, task) };
    socket.onopen = () => socket.send(JSON.stringify(opening));
    const refused = `${url.host} did not open a session.`;
    setTimeout(() => socket === this.#socket && !this.ready && this.end(refused), OPEN_TIMEOUT_MS);
    socket.onclose = () => socket === this.#socket && this.end(this.ready ? 'The server closed the connection.' : refused);
    socket.onmessage = ({ data }) => {
      if (session && session !== this) return;
      if (socket !== this.#socket) return;
      const event = JSON.parse(data);
      if (event.type === 'session.closed' || event.type === 'session.expired') {
        socket.close();
        this.end(`The server closed the session${event.reason ? ` (${event.reason})` : ''}.`);
      } else if (this.ready) {
        this.agent.handle(event);
      } else if (event.type === 'error') {
        const { code, message } = errorOf(event);
        this.end(code === 'resource_exhausted' ? SERVER_BUSY : `The server refused the session: ${message}`);
      } else if (event.type === 'session.created') this.#begin(event.session?.capabilities ?? {});
    };
  }

  #begin(capabilities) {
    if (this.#ended) return;
    const refusal = this.setup.refuses(capabilities);
    if (refusal) return this.end(refusal);
    this.ready = true;
    note('session_ready', { model: this.model, task: byId('task').value, help: this.help });
    if (this.#waiting) this.agent.restarted(() => this.#replay());
    else this.agent.start();
    status('Listening');
  }

  #send(event) {
    if (this.#socket?.readyState === WebSocket.OPEN) this.#socket.send(JSON.stringify(event));
  }

  #sendAudio(pcm) {
    if (this.#ended) return;
    if (this.#waiting) this.#waiting.push(pcm);
    if (!this.ready || this.#waiting) return;
    if (this.#socket.bufferedAmount <= MAX_UNSENT_BYTES) this.#burst = 0;
    if (this.#socket.bufferedAmount > MAX_UNSENT_BYTES + this.#burst) {
      this.end('The connection is too slow for live audio.');
      return;
    }
    this.#sendPcm(pcm);
    if (this.#from === null) delete this.#chunks[this.#chunks.length - KEPT_CHUNKS];
  }

  #sendPcm(pcm) {
    this.#chunks.push(pcm);
    this.#send({ type: 'input_audio_buffer.append', audio: btoa(String.fromCharCode(...new Uint8Array(pcm))) });
  }

  #closeMicrophone() {
    for (const track of this.#media?.getTracks() ?? []) track.stop();
    if (this.#audio?.state !== 'closed') this.#audio?.close();
  }
}

function showRunning(running) {
  byId('start').disabled = running;
  byId('stop').disabled = !running;
  byId('settings').disabled = running;
  byId('download').disabled = running || trace.length === 0;
  byId('status').focus();
}

byId('controls').addEventListener('submit', (event) => {
  event.preventDefault();
  if (session) return;
  clearLog();
  if (screen.sent) showTask();
  session = new Session(qwen3Omni, byId('model').value.trim(), byId('help').checked);
  showRunning(true);
  session.open(byId('server').value.trim());
});

byId('task').addEventListener('change', () => {
  clearLog();
  byId('download').disabled = true;
  showTask();
});

const stop = () => session?.end('Stopped');
byId('stop').addEventListener('click', stop);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape') stop();
});

window.addEventListener('pagehide', stop);

byId('download').addEventListener('click', () => {
  const link = document.createElement('a');
  link.href = URL.createObjectURL(new Blob([JSON.stringify(trace, null, 2)], { type: 'application/json' }));
  link.download = 'realtime-agent-trace.json';
  link.click();
  URL.revokeObjectURL(link.href);
});
