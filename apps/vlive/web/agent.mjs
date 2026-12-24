// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { squares } from './screen.mjs';
import { COORDINATES, Steps, toolsOf } from './steps.mjs';

const REPROMPT_MS = 1000;
const AFTER_SPEECH_MS = 2000;
const UNANSWERED_MS = 3000;
const MAX_FRUITLESS = 3;
const ONE_COLOUR = 0.9;
const A_FEW = 5;
const SESSION_FULL = 'The server cannot take more input in this session. Press Start for a new one.';
const FATAL_ERRORS = {
  input_backpressure: SESSION_FULL,
  input_capacity_exceeded: SESSION_FULL,
  server_vad_unavailable: 'The server cannot detect speech. Install vLLM-Omni with the server-vad extra.',
};

const HOW_TO_ACT = `Always click with the click tool. ${COORDINATES} Do not describe what you do.`;
export function sessionUpdate(model, sampleRate, task = squares) {
  return {
    type: 'session.update',
    session: {
      model,
      modalities: ['text'],
      instructions: `${task.instructions} ${HOW_TO_ACT}`,
      tools: toolsOf(task),
      temperature: 0,
      input_audio_format: 'pcm16',
      sample_rate_hz: sampleRate,
      turn_detection: { type: 'server_vad' },
      overlap_policy: 'barge_in_on_speech',
      extra_body: { auto_response: false },
    },
  };
}

export function errorOf(event) {
  if (typeof event.error === 'string') return { code: event.code, message: event.error };
  return { code: event.error?.code ?? event.code, message: event.error?.message ?? event.message };
}

export class Agent {
  #timer = null;
  #screenshots = new Map();
  #steps;
  #plan = null;
  #calls = new Set();
  #asked = false;
  #askWhenMoved = false;
  #busy = false;
  #called = false;
  #waited = false;
  #fruitless = 0;
  #shownLayout = null;
  #last = null;
  #hits = 0;
  #request = null;
  #goesOn = false;
  #replayedMs = 0;
  #replayed = false;
  #restart = false;
  #replay = null;
  #admittedLayout = null;

  constructor({ screen, task = squares, send, screenshot, note, end, restart, question }) {
    Object.assign(this, { screen, task, send, screenshot, note, end, restart, question });
    this.active = true;
    this.#steps = new Steps({
      screen,
      task,
      note,
      refuses: () => (this.#finished() ? 'finished' : this.#waited && 'waiting'),
      allows: (input) => this.#allows(input),
      onStep: (step) => this.#stepped(step),
      onEnd: () => this.active && this.#released(),
    });
  }

  start() {
    this.#refresh();
  }

  restarted(replay) {
    this.#replay = replay;
    if (!this.screen.moving) this.#resume();
  }

  #resume() {
    const replay = this.#replay;
    this.#replay = null;
    this.#busy = false;
    this.#calls.clear();
    this.#show(this.#goesOn ? this.task.goOn(this.#steps.done) : null);
    this.#replayedMs = replay();
    this.note('restarted');
    this.#askIn(2 * AFTER_SPEECH_MS);
  }

  stop() {
    this.active = false;
    clearTimeout(this.#timer);
    this.#steps.stop();
  }

  understood(request) {
    this.#request = request;
    this.#steps.moved();
  }

  #allows(input) {
    if (!this.question || !this.screen.sends?.(input)) return true;
    if (!this.#request) {
      this.#request = { kind: 'asking' };
      this.question();
    }
    const { kind } = this.#request;
    return kind === 'asking' ? null : kind !== 'not_send';
  }

  screenMoved() {
    if (!this.active) return;
    if (this.#replay) return this.#resume();
    if (this.#steps.running) return this.#steps.moved();
    if (this.#askWhenMoved) this.#ask();
    else this.#refresh();
  }

  handle(event) {
    if (event.type === 'response.output_item.done' && event.item?.type === 'function_call') {
      this.#call(event.item);
    } else if (this.active) {
      this.#follow(event);
    }
  }

  #follow(event) {
    switch (event.type) {
      case 'conversation.item.created':
        this.#admittedLayout = this.#screenshots.get(event.item?.id) ?? this.#admittedLayout;
        break;
      case 'input_audio_buffer.speech_started':
        this.#replayed = event.audio_start_ms < this.#replayedMs;
        this.#askWhenMoved = false;
        clearTimeout(this.#timer);
        this.note('speech_started', { ms: event.audio_start_ms, replayed: this.#replayed });
        this.#steps.speechStarted();
        break;
      case 'input_audio_buffer.speech_stopped':
        this.#steps.speechStopped({ sameRequest: this.#replayed });
        if (!this.#replayed) {
          this.#request = null;
          this.#hits = 0;
        }
        this.#waited = false;
        this.#fruitless = 0;
        this.#restart = false;
        this.#last = null;
        this.note('speech_stopped', { ms: event.audio_end_ms, replayed: this.#replayed });
        this.#askIn(AFTER_SPEECH_MS);
        break;
      case 'response.created':
        clearTimeout(this.#timer);
        this.#asked = false;
        this.#askWhenMoved = false;
        this.#busy = true;
        this.#plan += 1;
        this.#steps.begin(this.#plan, this.#admittedLayout);
        this.#called = false;
        this.note('response_started', { layout: this.#admittedLayout });
        break;
      case 'response.output_item.done':
        for (const { text, transcript } of event.item?.content ?? []) {
          const said = (text ?? transcript ?? '').trim();
          if (said) this.note('text', { text: said });
        }
        break;
      case 'response.done':
        this.note('response_done', { status: event.response?.status });
        this.#steps.end(this.#plan);
        break;
      case 'error':
        this.#fail(errorOf(event));
        break;
    }
  }

  #call(item) {
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    this.#steps.add(this.#plan, item);
  }

  #stepped({ step, outcome, output }) {
    if (step.name === 'wait') {
      if (outcome === 'ok') this.#waited = true;
    } else {
      this.#called = true;
      if (outcome === 'hit') {
        this.#fruitless = 0;
        this.#hits += 1;
      } else if (!['stale', 'replaced', 'speaking', 'spoken', 'dropped'].includes(outcome)) this.#fruitless += 1;
      if (!this.task.plans && outcome === 'empty' && step.arguments === this.#last && this.#hits > 0) this.#restart = true;
      this.#last = step.arguments;
    }
    if (!this.active) return;
    this.send({
      type: 'conversation.item.create',
      item: { type: 'function_call_output', call_id: step.call_id, output },
    });
  }

  #fail({ code, message }) {
    this.note('error', { code, message });
    if (FATAL_ERRORS[code]) this.end(FATAL_ERRORS[code]);
    else if (this.#asked) this.#released();
  }

  #released() {
    this.#asked = false;
    this.#busy = false;
    if (!this.#called) this.#fruitless += 1;
    const goesOn = this.#waited && this.#stillStands();
    if (this.#steps.speaking) this.#refresh();
    else if (this.#finished()) this.#pause();
    else if (goesOn || (this.#restart && !this.#waited)) {
      this.#goesOn = goesOn;
      this.#restart = false;
      this.#waited = false;
      this.#hits = 0;
      this.#last = null;
      this.note('restart', { after: goesOn ? 'wait' : 'miss' });
      clearTimeout(this.#timer);
      this.#askWhenMoved = false;
      this.#busy = true;
      this.restart();
    } else if (this.#waited || this.#steps.handedBack || this.screen.sent || this.#fruitless >= MAX_FRUITLESS || this.#steps.done.length >= this.task.maxSteps) this.#pause();
    else if (this.#called) this.#askIn(0);
    else {
      this.#refresh();
      this.#askIn(REPROMPT_MS);
    }
  }

  #finished() {
    const { kind, times = A_FEW } = this.#request ?? {};
    return kind === 'stop' || (['number', 'a_few'].includes(kind) && this.#steps.done.length >= times);
  }

  #stillStands() {
    const same = Math.max(...this.#steps.done.map((one) => this.#steps.done.filter((hit) => hit === one).length));
    return this.#request?.kind === 'no_end' && this.#hits > 1 && same / this.#steps.done.length >= ONE_COLOUR;
  }

  #pause() {
    this.#refresh();
    this.note('waiting');
  }

  #askIn(delay) {
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => this.#ask(), delay);
  }

  #ask() {
    this.#askWhenMoved = this.screen.moving;
    if (this.#askWhenMoved || this.#busy) return;
    if (this.#finished()) return this.#pause();
    this.#show();
    this.#asked = true;
    this.#called = false;
    this.send({ type: 'response.create' });
    this.note('asked');
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => {
      this.note('unanswered');
      this.#released();
    }, UNANSWERED_MS);
  }

  #refresh() {
    const idle = !this.#asked && !this.#busy && !this.screen.moving;
    if (idle && this.#shownLayout !== this.screen.layout) this.#show();
  }

  #show(text = null) {
    const id = `screen_${this.#screenshots.size + 1}`;
    this.#shownLayout = this.screen.layout;
    this.#screenshots.set(id, this.#shownLayout);
    this.send({
      type: 'conversation.item.create',
      item: {
        id,
        type: 'message',
        role: 'user',
        content: [
          { type: 'input_image', image_url: this.screenshot() },
          ...(text ? [{ type: 'input_text', text }] : []),
        ],
      },
    });
    this.note('screenshot', { id, layout: this.screen.layout });
  }
}
