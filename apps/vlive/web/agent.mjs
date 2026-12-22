// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, squares, WIDTH } from './screen.mjs';

const RANGE = 1000;
const REPROMPT_MS = 1000;
const AFTER_SPEECH_MS = 2000;
const UNANSWERED_MS = 3000;
const MAX_FRUITLESS = 3;
const ONE_COLOUR = 0.9;
const A_FEW = 5;
const MAX_TEXT = 60;
const SESSION_FULL = 'The server cannot take more input in this session. Press Start for a new one.';
const FATAL_ERRORS = {
  input_backpressure: SESSION_FULL,
  input_capacity_exceeded: SESSION_FULL,
  server_vad_unavailable: 'The server cannot detect speech. Install vLLM-Omni with the server-vad extra.',
};

const COORDINATES = `x and y run from 0 to ${RANGE}, from the top left corner of the screen.`;
const HOW_TO_ACT = `Always click with the click tool. ${COORDINATES} Do not describe what you do.`;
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

const TYPE_TOOL = {
  type: 'function',
  name: 'type_text',
  description: 'Type text into the selected text field. It replaces what is in the field.',
  parameters: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'] },
};

const WAIT_TOOL = {
  type: 'function',
  name: 'wait',
  description: 'Stop clicking and wait until the user speaks again.',
  parameters: { type: 'object', properties: {} },
};

const ACTIONS = {
  click: {
    tool: CLICK_TOOL,
    parse: parsePoint,
    apply: (screen, { x, y }) => screen.click(x, y),
    needs: `click needs x and y as two numbers from 0 to ${RANGE}`,
  },
  type_text: {
    tool: TYPE_TOOL,
    parse: parseText,
    apply: (screen, { text }) => screen.type(text),
    needs: `type_text needs a text of 1 to ${MAX_TEXT} characters`,
  },
};

function resultOf(outcome, { task, screen }, action, clicked) {
  switch (outcome) {
    case 'hit':
      if (task.hitResult) return task.hitResult(clicked);
      return task.reminder ? `${screen.message || 'Done.'} ${task.reminder}` : screen.message || 'ok';
    case 'empty':
      return screen.message || task.nothingHit;
    case 'stale':
      return `Not applied: the screen changed before this ${action === ACTIONS.type_text ? 'text' : 'click'}.`;
    case 'speaking':
      return 'Not applied: the user is speaking.';
    case 'finished':
      return 'Not applied: the request of the user is finished.';
    case 'waiting':
      return 'Not applied: you called wait.';
    case 'spoken':
      return 'Not applied: the user spoke before this.';
    case 'dropped':
      return `Not applied: ${screen.message || 'the plan stopped before this step.'}`;
    default:
      return `Not applied: ${(action ?? ACTIONS.click).needs}.`;
  }
}

export function sessionUpdate(model, sampleRate, task = squares) {
  return {
    type: 'session.update',
    session: {
      model,
      modalities: ['text'],
      instructions: `${task.instructions} ${HOW_TO_ACT}`,
      tools: [...task.actions.map((name) => ACTIONS[name].tool), WAIT_TOOL],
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

export function parseText(json) {
  let text;
  try {
    text = JSON.parse(json)?.text;
  } catch {
    return null;
  }
  if (typeof text !== 'string') return null;
  text = text.replace(/\s+/g, ' ').trim();
  return text && text.length <= MAX_TEXT ? { text } : null;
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
  #plan = [];
  #planned = 0;
  #cut = null;
  #handBack = false;
  #finishing = false;
  #fruitless = 0;
  #steps = 0;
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

  constructor({ screen, task = squares, send, screenshot, note, end, restart }) {
    Object.assign(this, { screen, task, send, screenshot, note, end, restart });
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
    this.#show(this.#goesOn ? this.task.goOn(this.#clicked) : null);
    this.#replayedMs = replay();
    this.note('restarted');
    this.#askIn(2 * AFTER_SPEECH_MS);
  }

  stop() {
    this.active = false;
    clearTimeout(this.#timer);
    this.#runPlan();
  }

  understood(request) {
    this.#request = request;
  }

  screenMoved() {
    if (!this.active) return;
    if (this.#replay) return this.#resume();
    if (this.#plan.length) return this.#runPlan();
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
        if (this.task.plans) {
          this.#cut = 'spoken';
          this.#runPlan();
        }
        this.screen.heard?.();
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
        this.#steps = 0;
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
        this.#planned = 0;
        this.#cut = this.task.plans && this.#speaking ? 'spoken' : null;
        this.#handBack = false;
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
        if (this.#plan.length) this.#finishing = true;
        else this.#released();
        break;
      case 'error':
        this.#fail(errorOf(event));
        break;
    }
  }

  #call(item) {
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    if (!this.task.plans) return this.#apply(item);
    this.#plan.push(item);
    this.#runPlan();
  }

  // The steps of one answer are carried out in order, each after the screen has shown the one before.
  #runPlan() {
    while (this.#plan.length && !(this.screen.moving && this.active && !this.#cut)) this.#apply(this.#plan.shift());
    if (this.#plan.length || !this.#finishing || !this.active) return;
    this.#finishing = false;
    this.#released();
  }

  #apply(item) {
    if (item.name === 'wait') {
      // A wait planned after steps that were not applied is not the end of the work.
      if (this.#cut && !this.#handBack) {
        this.note('wait', { outcome: this.#cut });
        this.#answer(item, 'Not applied: the steps before this were not finished.');
        return;
      }
      this.#waited = true;
      this.note('wait');
      this.#answer(item, 'ok');
      return;
    }
    this.#called = true;
    const action = this.task.actions.includes(item.name) ? ACTIONS[item.name] : null;
    const input = action?.parse(item.arguments) ?? null;
    let outcome;
    let target = null;
    if (!this.active) outcome = 'after_stop';
    else if (this.#speaking && !this.#cut) outcome = 'speaking';
    else if (this.#finished()) outcome = 'finished';
    else if (this.#waited) outcome = 'waiting';
    else if (this.#cut) outcome = this.#cut;
    else if (!input) outcome = 'invalid';
    else if (this.#responseLayout !== this.screen.layout) outcome = 'stale';
    else {
      target = action.apply(this.screen, input);
      outcome = target ? 'hit' : 'empty';
    }
    const kind = action ? item.name : 'click';
    this.note(kind, { by: 'model', outcome, [this.task.target]: target, ...input, layout: this.#responseLayout });
    if (outcome === 'hit') {
      this.#fruitless = 0;
      this.#steps += 1;
      this.#hits += 1;
      this.#clicked.push(target);
    } else if (!['stale', 'speaking', 'spoken', 'dropped'].includes(outcome)) this.#fruitless += 1;
    if (this.task.plans) this.#follows(outcome);
    else if (outcome === 'empty' && item.arguments === this.#last && this.#hits > 0) this.#restart = true;
    this.#last = item.arguments;
    this.#answer(item, resultOf(outcome, this, action, this.#clicked));
  }

  #follows(outcome) {
    if (outcome === 'hit') {
      this.#planned += 1;
      this.#responseLayout = this.screen.layout;
      this.#handBack = this.screen.turn === 'user';
      if (this.#handBack || this.#steps >= this.task.maxSteps) this.#cut = 'dropped';
    } else if (outcome === 'empty' && this.screen.already) this.#planned += 1;
    else if (outcome === 'stale') this.#cut = 'stale';
    else if (outcome === 'empty' || outcome === 'invalid') this.#cut = 'dropped';
  }

  // The user goes on after a whole plan, or when the screen needs something only the user can say.
  get #handedBack() {
    if (this.#cut) return this.#handBack && this.#cut !== 'spoken';
    return this.#planned > 1 && this.screen.turn !== 'model';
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
    } else if (this.#waited || this.#handedBack || this.screen.sent || this.#fruitless >= MAX_FRUITLESS || this.#steps >= this.task.maxSteps) this.#pause();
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
    const same = Math.max(...this.#clicked.map((one) => this.#clicked.filter((hit) => hit === one).length));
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
