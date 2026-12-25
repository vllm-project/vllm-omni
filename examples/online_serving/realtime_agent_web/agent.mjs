// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { squares } from './screen.mjs';
import { COORDINATES, Steps } from './steps.mjs';

const REPROMPT_MS = 1000;
const AFTER_SPEECH_MS = 2000;
const UNANSWERED_MS = 3000;
const MAX_FRUITLESS = 3;
const SESSION_FULL = 'The server cannot take more input in this session. Press Start for a new one.';
const FATAL_ERRORS = {
  input_backpressure: SESSION_FULL,
  input_capacity_exceeded: SESSION_FULL,
  server_vad_unavailable: 'The server cannot detect speech. Install vLLM-Omni with the server-vad extra.',
};

const HOW_TO_ACT = `Always click with the click tool. ${COORDINATES} Do not describe what you do.`;
export const instructionsOf = (task) => `${task.instructions} ${HOW_TO_ACT}`;

export function errorOf(event) {
  if (typeof event.error === 'string') return { code: event.code, message: event.error };
  return { code: event.error?.code ?? event.code, message: event.error?.message ?? event.message };
}

/**
 * The loop between the user, the screen and a model. `task` is what is on the screen and what the user may want there.
 * `model` says how one model wants its session and its screenshots.
 */
export class Agent {
  #timer = null;
  #screenshots = new Map();
  #steps;
  #plan = null;
  #plans = new Map();
  #calls = new Set();
  #asked = false;
  #askWhenMoved = false;
  #busy = false;
  #called = false;
  #waited = false;
  #fruitless = 0;
  #shownLayout = null;
  #help;
  #opening = null;
  #replayedMs = 0;
  #replayed = false;
  #replay = null;
  #admitted = { layout: null };

  constructor({ model, screen, task = squares, send, screenshot, note, end, restart, question, help = true }) {
    Object.assign(this, { model, screen, task, send, screenshot, note, end, restart, question });
    this.#help = help ? new model.Help(task) : null;
    this.active = true;
    this.#steps = new Steps({
      screen,
      task,
      note,
      refuses: () => (this.#help?.finished(this.#steps.done) ? 'finished' : this.#waited && 'waiting'),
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
    this.#show(this.#opening);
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
    this.#help?.understood(request);
    this.#steps.moved();
  }

  #allows(input) {
    if (!this.#help || !this.question || !this.screen.sends?.(input)) return true;
    return this.#help.allows(this.question);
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
      this.#call(event.item, event.response_id);
    } else if (this.active) {
      this.#follow(event);
    }
  }

  #follow(event) {
    switch (event.type) {
      case 'conversation.item.created':
        this.#admitted = this.#screenshots.get(event.item?.id) ?? this.#admitted;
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
        this.#help?.heard({ replayed: this.#replayed });
        this.#waited = false;
        this.#fruitless = 0;
        this.note('speech_stopped', { ms: event.audio_end_ms, replayed: this.#replayed });
        this.#askIn(AFTER_SPEECH_MS);
        break;
      case 'response.created':
        clearTimeout(this.#timer);
        this.#asked = false;
        this.#askWhenMoved = false;
        this.#busy = true;
        this.#plan += 1;
        this.#plans.set(event.response?.id, this.#plan);
        this.#steps.begin(this.#plan, this.#admitted.layout, this.#admitted.screenshot);
        this.#called = false;
        this.note('response_started', { ...this.#admitted });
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

  #call(item, response) {
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    this.#steps.add(response ? this.#plans.get(response) : this.#plan, item);
  }

  #stepped({ step, outcome, output }) {
    if (step.name === 'wait') {
      if (outcome === 'ok') this.#waited = true;
    } else if (outcome !== 'replaced') {
      this.#called = true;
      if (outcome === 'hit') this.#fruitless = 0;
      else if (!['stale', 'speaking', 'spoken', 'dropped'].includes(outcome)) this.#fruitless += 1;
      if (!this.task.plans) this.#help?.called(outcome, step.arguments);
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
    if (this.#steps.speaking) return this.#refresh();
    if (this.#help?.finished(this.#steps.done)) return this.#pause();
    const restart = this.#help?.startsOver({ waited: this.#waited, clicked: this.#steps.done });
    if (restart) {
      this.#opening = restart.text;
      this.#waited = false;
      this.note('restart', { after: restart.after });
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
    if (this.#help?.finished(this.#steps.done)) return this.#pause();
    this.#refresh({ asking: true });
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

  #refresh({ asking = false } = {}) {
    const idle = !this.#asked && !this.#busy && !this.screen.moving;
    const changed = this.#shownLayout !== this.screen.layout;
    if (this.model.wantsScreenshot({ asking, idle, changed })) this.#show();
  }

  #show(text = null) {
    const id = `screen_${this.#screenshots.size + 1}`;
    const { layout } = this.screen;
    this.#shownLayout = layout;
    this.#screenshots.set(id, { layout, screenshot: id });
    this.send(this.model.screenshot(id, this.screenshot(), text));
    this.note('screenshot', { id, layout });
  }
}
