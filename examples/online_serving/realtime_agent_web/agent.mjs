// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, WIDTH } from './screen.mjs';

const RANGE = 1000;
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

const COORDINATES = `x and y run from 0 to ${RANGE}, from the top left corner of the screen.`;
const INSTRUCTIONS =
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
  description: `Click the screen at x, y. ${COORDINATES}`,
  parameters: {
    type: 'object',
    properties: { x: { type: 'integer' }, y: { type: 'integer' } },
    required: ['x', 'y'],
  },
};

const WAIT_TOOL = {
  type: 'function',
  name: 'wait',
  description: 'Stop clicking and wait until the user speaks again.',
  parameters: { type: 'object', properties: {} },
};

const RESULTS = {
  empty: 'No square is at this point. Look at the screenshot again and click the centre of the square.',
  stale: 'Not applied: the screen changed before this click.',
  speaking: 'Not applied: the user is speaking.',
  finished: 'Not applied: the request of the user is finished.',
  waiting: 'Not applied: you called wait.',
  invalid: `Not applied: click needs x and y as two numbers from 0 to ${RANGE}.`,
};

const count = (clicked, colour) => clicked.filter((hit) => hit === colour).length;
const squares = (clicked) => `${clicked.length} square${clicked.length > 1 ? 's' : ''}`;
const colours = (clicked) => [...new Set(clicked)].map((colour) => `${count(clicked, colour)} ${colour}`).join(', ');

function hitResult(clicked) {
  return (
    `You clicked the ${clicked.at(-1)} square. ` +
    `Since the user last spoke you have clicked ${squares(clicked)}: ${colours(clicked)}.`
  );
}

function goOn(clicked) {
  return (
    'This conversation goes on from an earlier one. I said the first request you hear before, and since then ' +
    `you have clicked ${squares(clicked)} for it: ${colours(clicked)}. That request still stands, so go on with it.`
  );
}

export function sessionUpdate(model, sampleRate) {
  return {
    type: 'session.update',
    session: {
      model,
      modalities: ['text'],
      instructions: INSTRUCTIONS,
      tools: [CLICK_TOOL, WAIT_TOOL],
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

export function parsePoint(text) {
  let point;
  try {
    point = JSON.parse(text);
  } catch {
    return null;
  }
  const valid = (value) => Number.isFinite(value) && value >= 0 && value <= RANGE;
  const pair = Array.isArray(point?.x) && !('y' in point) ? point.x : [point?.x, point?.y];
  if (pair.length !== 2 || !pair.every(valid)) return null;
  return { x: (pair[0] * WIDTH) / RANGE, y: (pair[1] * HEIGHT) / RANGE };
}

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
  #last = null;
  #hits = 0;
  #clicked = [];
  #request = null;
  #goesOn = false;
  #replayedMs = 0;
  #replayed = false;
  #restart = false;
  #replay = null;
  #admittedLayout = null;
  #responseLayout = null;

  constructor({ screen, send, screenshot, note, end, restart, help = true }) {
    Object.assign(this, { screen, send, screenshot, note, end, restart, help });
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
    this.#show(this.#goesOn ? goOn(this.#clicked) : null);
    this.#replayedMs = replay();
    this.note('restarted');
    this.#askIn(2 * AFTER_SPEECH_MS);
  }

  stop() {
    this.active = false;
    clearTimeout(this.#timer);
  }

  understood(request) {
    this.#request = request;
  }

  screenMoved() {
    if (!this.active) return;
    if (this.#replay) return this.#resume();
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
        this.#speaking = true;
        this.#responseLayout = null;
        this.#replayed = event.audio_start_ms < this.#replayedMs;
        this.#askWhenMoved = false;
        clearTimeout(this.#timer);
        this.note('speech_started', { ms: event.audio_start_ms, replayed: this.#replayed });
        break;
      case 'input_audio_buffer.speech_stopped':
        this.#speaking = false;
        this.#responseLayout = null;
        if (!this.#replayed) {
          this.#clicked = [];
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
        this.#called = false;
        this.#responseLayout = this.#admittedLayout;
        this.note('response_started', { layout: this.#responseLayout });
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

  #call(item) {
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    if (item.name === 'wait') {
      this.#waited = true;
      this.note('wait');
      this.#answer(item, 'ok');
      return;
    }
    this.#called = true;
    const point = item.name === 'click' ? parsePoint(item.arguments) : null;
    let outcome;
    let colour = null;
    if (!this.active) outcome = 'after_stop';
    else if (this.#speaking) outcome = 'speaking';
    else if (this.#finished()) outcome = 'finished';
    else if (this.#waited) outcome = 'waiting';
    else if (!point) outcome = 'invalid';
    else if (this.#responseLayout !== this.screen.layout) outcome = 'stale';
    else {
      colour = this.screen.click(point.x, point.y);
      outcome = colour ? 'hit' : 'empty';
    }
    this.note('click', { by: 'model', outcome, colour, ...point, layout: this.#responseLayout });
    if (outcome === 'hit') {
      this.#fruitless = 0;
      this.#hits += 1;
      this.#clicked.push(colour);
    } else if (!['stale', 'speaking'].includes(outcome)) this.#fruitless += 1;
    if (this.help && outcome === 'empty' && item.arguments === this.#last && this.#hits > 0) this.#restart = true;
    this.#last = item.arguments;
    this.#answer(item, outcome === 'hit' ? hitResult(this.#clicked) : RESULTS[outcome]);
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
    const goesOn = this.#waited && this.#stillStands();
    if (this.#speaking) this.#refresh();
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
    } else if (this.#waited || this.#fruitless >= MAX_FRUITLESS) this.#pause();
    else if (this.#called) this.#askIn(0);
    else {
      this.#refresh();
      this.#askIn(REPROMPT_MS);
    }
  }

  #finished() {
    const { kind, times = A_FEW } = this.#request ?? {};
    return kind === 'stop' || (['number', 'a_few'].includes(kind) && this.#clicked.length >= times);
  }

  #stillStands() {
    const same = Math.max(...this.#clicked.map((colour) => count(this.#clicked, colour)));
    return this.#request?.kind === 'no_end' && this.#hits > 1 && same / this.#clicked.length >= ONE_COLOUR;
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
