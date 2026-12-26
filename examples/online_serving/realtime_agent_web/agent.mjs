// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, squares, WIDTH } from './screen.mjs';

const RANGE = 1000;
const REPROMPT_MS = 1000;
const AFTER_SPEECH_MS = 2000;
const UNANSWERED_MS = 3000;
const MAX_FRUITLESS = 3;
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
  description: `Click the screen at one point, [x, y]. ${COORDINATES}`,
  parameters: {
    type: 'object',
    properties: { coordinate: { type: 'array', items: { type: 'integer' }, minItems: 2, maxItems: 2 } },
    required: ['coordinate'],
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
    needs: `click needs coordinate as [x, y], two numbers from 0 to ${RANGE}`,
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
    case 'replaced':
      return 'Not applied: a newer answer has started.';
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

export const instructionsOf = (task) => `${task.instructions} ${HOW_TO_ACT}`;
export const toolsOf = (task) => [...task.actions.map((name) => ACTIONS[name].tool), WAIT_TOOL];

export function errorOf(event) {
  if (typeof event.error === 'string') return { code: event.code, message: event.error };
  return { code: event.error?.code ?? event.code, message: event.error?.message ?? event.message };
}

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

export function parsePoint(json) {
  const point = parseJson(json);
  const valid = (value) => Number.isFinite(value) && value >= 0 && value <= RANGE;
  const pair = point?.coordinate;
  if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(valid)) return null;
  return { x: (pair[0] * WIDTH) / RANGE, y: (pair[1] * HEIGHT) / RANGE };
}

export function parseText(json) {
  const input = parseJson(json)?.text;
  if (typeof input !== 'string') return null;
  const text = input.replace(/\s+/g, ' ').trim();
  return text && text.length <= MAX_TEXT ? { text } : null;
}

/**
 * The loop between the user, the screen and a model. `task` is what is on the screen and what the user may want there.
 * `model` says how one model wants its session and its screenshots.
 */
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
  #finishing = false;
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

  constructor({ model, screen, task = squares, send, screenshot, note, end, restart, help = true }) {
    Object.assign(this, { model, screen, task, send, screenshot, note, end, restart });
    this.#help = help ? new model.Help(task) : null;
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
    this.#runPlan();
  }

  understood(request) {
    this.#help?.understood(request);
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
        if (this.task.plans) {
          this.#cut = 'spoken';
          this.#runPlan();
        }
        this.screen.heard?.();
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
        this.#planned = 0;
        this.#cut = this.task.plans && this.#speaking ? 'spoken' : null;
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
        if (this.#plan.length) this.#finishing = true;
        else this.#released();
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
    if (!this.task.plans) return this.#apply(item);
    this.#plan.push(item);
    this.#runPlan();
  }

  #runPlan() {
    while (this.#plan.length && !(this.screen.moving && this.active && !this.#cut)) this.#apply(this.#plan.shift());
    if (this.#plan.length || !this.#finishing || !this.active) return;
    this.#finishing = false;
    this.#released();
  }

  #apply(item) {
    if (item.name === 'wait') {
      if (this.#cut && this.#cut !== 'handed_back') {
        this.note('wait', { outcome: this.#cut, call_id: item.call_id, ...this.#seen });
        this.#answer(item, 'Not applied: the steps before this were not finished.');
        return;
      }
      this.#waited = true;
      this.note('wait', { call_id: item.call_id, ...this.#seen });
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
    else if (this.#help?.finished(this.#clicked)) outcome = 'finished';
    else if (this.#waited) outcome = 'waiting';
    else if (this.#cut) outcome = this.#cut === 'handed_back' ? 'dropped' : this.#cut;
    else if (!input) outcome = 'invalid';
    else if (this.#seen.layout !== this.screen.layout) outcome = 'stale';
    else {
      target = action.apply(this.screen, input);
      outcome = target ? 'hit' : 'empty';
    }
    const kind = action ? item.name : 'click';
    this.note(kind, {
      by: 'model',
      outcome,
      [this.task.target]: target,
      ...input,
      ...(outcome === 'invalid' ? { wrote: item.arguments } : null),
      call_id: item.call_id,
      ...this.#seen,
    });
    if (outcome === 'hit') {
      this.#fruitless = 0;
      this.#clicked.push(target);
    } else if (!['stale', 'speaking', 'spoken', 'dropped'].includes(outcome)) this.#fruitless += 1;
    if (this.task.plans) this.#follows(outcome);
    else this.#help?.called(outcome, item.arguments);
    this.#answer(item, resultOf(outcome, this, action, this.#clicked));
  }

  #follows(outcome) {
    if (outcome === 'hit') {
      this.#planned += 1;
      this.#seen = { ...this.#seen, layout: this.screen.layout };
      if (this.screen.turn === 'user') this.#cut = 'handed_back';
      else if (this.#clicked.length >= this.task.maxSteps) this.#cut = 'dropped';
    } else if (outcome === 'empty' && this.screen.already) this.#planned += 1;
    else if (outcome === 'stale') this.#cut = 'stale';
    else if (outcome === 'empty' || outcome === 'invalid') this.#cut = 'dropped';
  }

  get #handedBack() {
    if (this.#cut) return this.#cut === 'handed_back';
    return this.#planned > 1 && this.screen.turn !== 'model';
  }

  /** A call of an earlier response that arrives after the next one has started. */
  #replaced(item, screenshot) {
    const kind = ['wait', ...this.task.actions].includes(item.name) ? item.name : 'click';
    this.note(kind, { by: 'model', outcome: 'replaced', call_id: item.call_id, layout: null, screenshot });
    this.#answer(item, resultOf('replaced', this));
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
    } else if (this.#waited || this.#handedBack || this.screen.sent || this.#fruitless >= MAX_FRUITLESS || this.#clicked.length >= this.task.maxSteps) this.#pause();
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
