// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { colours, HEIGHT, total, WIDTH } from './screen.mjs';

const RANGE = 1000;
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

const COORDINATES = `x and y run from 0 to ${RANGE}, from the top left corner of the screen.`;
export const INSTRUCTIONS =
  'You operate a computer screen for the user. You see the screen as images and you hear the user. ' +
  'When the user asks for a square, click the centre of that square. The squares move after a click. ' +
  'When they have moved, click the requested square at its new place without waiting to be asked again. ' +
  'When the user asks for another square, switch to it. ' +
  'When the user asks you to stop, talks about something else, or asks for something that is not on the screen, ' +
  'call the wait tool. ' +
  `Always click with the click tool. ${COORDINATES} Do not describe what you do.`;
const CLICK_TOOL = {
  type: 'function',
  name: 'click',
  description: `Click the screen at one point, [x, y]. ${COORDINATES}`,
  parameters: {
    type: 'object',
    properties: { coordinate: { type: 'array', items: { type: 'integer' }, minItems: 2, maxItems: 2 } },
    required: ['coordinate'],
  },
};

const WAIT_TOOL = {
  type: 'function',
  name: 'wait',
  description: 'Stop clicking and wait until the user speaks again.',
  parameters: { type: 'object', properties: {} },
};

export const TOOLS = [CLICK_TOOL, WAIT_TOOL];

const RESULTS = {
  empty: 'No square is at this point. Look at the screenshot again and click the centre of the square.',
  stale: 'Not applied: the screen changed before this click.',
  replaced: 'Not applied: a newer answer has started.',
  speaking: 'Not applied: the user is speaking.',
  finished: 'Not applied: the request of the user is finished.',
  waiting: 'Not applied: you called wait.',
  invalid: `Not applied: click needs coordinate as [x, y], two numbers from 0 to ${RANGE}.`,
};

const hitResult = (clicked) =>
  `You clicked the ${clicked.at(-1)} square. ` +
  `Since the user last spoke you have clicked ${total(clicked)}: ${colours(clicked)}.`;

export function errorOf(event) {
  if (typeof event.error === 'string') return { code: event.code, message: event.error };
  return { code: event.error?.code ?? event.code, message: event.error?.message ?? event.message };
}

export function parsePoint(text) {
  let point;
  try {
    point = JSON.parse(text);
  } catch {
    return null;
  }
  const valid = (value) => Number.isFinite(value) && value >= 0 && value <= RANGE;
  const pair = point?.coordinate;
  if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(valid)) return null;
  return { x: (pair[0] * WIDTH) / RANGE, y: (pair[1] * HEIGHT) / RANGE };
}

/** The loop between the user, the screen and a model. `model` says how one model wants its session and its screenshots. */
export class Agent {
  #timer = null;
  #screenshots = new Map();
  #calls = new Set();
  #asked = false;
  #askWhenMoved = false;
  #busy = false;
  #speaking = false;
  #called = false;
  #waited = false;
  #fruitless = 0;
  #shownLayout = null;
  #clicked = [];
  #help;
  #opening = null;
  #replayedMs = 0;
  #replayed = false;
  #replay = null;
  #admitted = { layout: null };
  #seen = { layout: null };
  #response;
  #responses = new Map();

  constructor({ model, screen, send, screenshot, note, end, restart, help = true }) {
    Object.assign(this, { model, screen, send, screenshot, note, end, restart });
    this.#help = help ? new model.Help() : null;
    this.active = true;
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
  }

  understood(request) {
    this.#help?.understood(request);
  }

  screenMoved() {
    if (!this.active) return;
    if (this.#replay) return this.#resume();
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
        this.#speaking = true;
        this.#seen = { ...this.#seen, layout: null };
        this.#replayed = event.audio_start_ms < this.#replayedMs;
        this.#askWhenMoved = false;
        clearTimeout(this.#timer);
        this.note('speech_started', { ms: event.audio_start_ms, replayed: this.#replayed });
        break;
      case 'input_audio_buffer.speech_stopped':
        this.#speaking = false;
        this.#seen = { ...this.#seen, layout: null };
        if (!this.#replayed) this.#clicked = [];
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
        this.#called = false;
        this.#seen = this.#admitted;
        this.#response = event.response?.id;
        this.#responses.set(this.#response, this.#admitted.screenshot);
        this.note('response_started', { ...this.#seen });
        break;
      case 'response.output_item.done':
        for (const { text, transcript } of event.item?.content ?? []) {
          const said = (text ?? transcript ?? '').trim();
          if (said) this.note('text', { text: said });
        }
        break;
      case 'response.done':
        this.note('response_done', { status: event.response?.status });
        this.#released();
        break;
      case 'error':
        this.#fail(errorOf(event));
        break;
    }
  }

  #call(item, response = this.#response) {
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    if (response !== this.#response) return this.#replaced(item, this.#responses.get(response));
    if (item.name === 'wait') {
      this.#waited = true;
      this.note('wait', { call_id: item.call_id, ...this.#seen });
      this.#answer(item, 'ok');
      return;
    }
    this.#called = true;
    const point = item.name === 'click' ? parsePoint(item.arguments) : null;
    let outcome;
    let colour = null;
    if (!this.active) outcome = 'after_stop';
    else if (this.#speaking) outcome = 'speaking';
    else if (this.#help?.finished(this.#clicked)) outcome = 'finished';
    else if (this.#waited) outcome = 'waiting';
    else if (!point) outcome = 'invalid';
    else if (this.#seen.layout !== this.screen.layout) outcome = 'stale';
    else {
      colour = this.screen.click(point.x, point.y);
      outcome = colour ? 'hit' : 'empty';
    }
    const wrote = outcome === 'invalid' ? { wrote: item.arguments } : null;
    this.note('click', { by: 'model', outcome, colour, ...point, ...wrote, call_id: item.call_id, ...this.#seen });
    if (outcome === 'hit') {
      this.#fruitless = 0;
      this.#clicked.push(colour);
    } else if (!['stale', 'speaking'].includes(outcome)) this.#fruitless += 1;
    this.#help?.called(outcome, item.arguments);
    this.#answer(item, outcome === 'hit' ? hitResult(this.#clicked) : RESULTS[outcome]);
  }

  /** A call of an earlier response that arrives after the next one has started. */
  #replaced(item, screenshot) {
    const kind = item.name === 'wait' ? 'wait' : 'click';
    this.note(kind, { by: 'model', outcome: 'replaced', call_id: item.call_id, layout: null, screenshot });
    this.#answer(item, RESULTS.replaced);
  }

  #answer(item, output) {
    if (!this.active) return;
    this.send({
      type: 'conversation.item.create',
      item: { type: 'function_call_output', call_id: item.call_id, output },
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
    if (this.#speaking) return this.#refresh();
    if (this.#help?.finished(this.#clicked)) return this.#pause();
    const restart = this.#help?.startsOver({ waited: this.#waited, clicked: this.#clicked });
    if (restart) {
      this.#opening = restart.text;
      this.#waited = false;
      this.note('restart', { after: restart.after });
      clearTimeout(this.#timer);
      this.#askWhenMoved = false;
      this.#busy = true;
      this.restart();
    } else if (this.#waited || this.#fruitless >= MAX_FRUITLESS) this.#pause();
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
    if (this.#help?.finished(this.#clicked)) return this.#pause();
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
