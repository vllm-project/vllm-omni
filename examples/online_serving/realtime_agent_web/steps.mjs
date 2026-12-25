// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, WIDTH } from './screen.mjs';

const RANGE = 1000;
const MAX_TEXT = 60;

export const COORDINATES = `x and y run from 0 to ${RANGE}, from the top left corner of the screen.`;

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

export const toolsOf = (task) => [...task.actions.map((name) => ACTIONS[name].tool), WAIT_TOOL];

function resultOf(outcome, { task, screen, done }, action) {
  switch (outcome) {
    case 'hit':
      if (task.hitResult) return task.hitResult(done);
      return task.reminder ? `${screen.message || 'Done.'} ${task.reminder}` : screen.message || 'ok';
    case 'empty':
      return screen.message || task.nothingHit;
    case 'stale':
      return `Not applied: the screen changed before this ${action === ACTIONS.type_text ? 'text' : 'click'}.`;
    case 'speaking':
      return 'Not applied: the user is speaking.';
    case 'after_stop':
      return 'Not applied: the user pressed Stop.';
    case 'finished':
      return 'Not applied: the request of the user is finished.';
    case 'waiting':
      return 'Not applied: you called wait.';
    case 'replaced':
      return 'Not applied: a newer plan has started.';
    case 'spoken':
      return 'Not applied: the user spoke before this.';
    case 'unasked':
      return 'Not applied: the user has not asked to send the form.';
    case 'dropped':
      return `Not applied: ${screen.message || 'the plan stopped before this step.'}`;
    default:
      return `Not applied: ${(action ?? ACTIONS.click).needs}.`;
  }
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

const newPlan = (name, seen, screenshot) => ({ name, seen, screenshot, queue: [], followed: 0, cut: null, open: true, ending: false });

export class Steps {
  done = [];
  speaking = false;
  #plan = { ...newPlan(null, null), open: false };
  #stopped = false;
  #shown = new Map();

  constructor({ screen, task, onStep, onCut = () => {}, onEnd = () => {}, note = () => {}, refuses = () => null, allows = () => true }) {
    Object.assign(this, { screen, task, onStep, onCut, onEnd, note, refuses, allows });
  }

  get running() {
    return this.#plan.queue.length > 0;
  }

  get handedBack() {
    if (this.#plan.cut) return this.#plan.cut === 'handed_back';
    return this.#plan.followed > 1 && this.screen.turn !== 'model';
  }

  begin(name, seen, screenshot) {
    const old = this.#plan;
    this.#plan = newPlan(name, seen, screenshot);
    this.#shown.set(name, screenshot);
    if (this.task.plans && this.speaking) Object.assign(this.#plan, { cut: 'spoken', open: false });
    for (const step of old.queue.splice(0)) this.#report(old, step, 'replaced');
  }

  add(name, step) {
    if (name !== this.#plan.name) return this.#report(newPlan(name, null, this.#shown.get(name)), step, 'replaced');
    if (!this.task.plans) return this.#take(this.#plan, step);
    this.#plan.queue.push(step);
    this.moved();
  }

  end(name) {
    if (name !== this.#plan.name) return;
    this.#plan.ending = true;
    this.moved();
  }

  moved() {
    const plan = this.#plan;
    while (plan.queue.length > 0 && (plan.cut || this.#stopped || !this.#waits(plan))) this.#take(plan, plan.queue.shift());
    if (plan.queue.length > 0 || !plan.ending || plan !== this.#plan) return;
    plan.ending = false;
    plan.open = false;
    this.onEnd(plan.name);
  }

  #waits({ queue: [step], seen }) {
    if (this.screen.moving) return true;
    if (this.refuses() || seen !== this.screen.layout) return false;
    const input = this.#actionOf(step)?.parse(step.arguments);
    return Boolean(input) && this.allows(input) === null;
  }

  speechStarted() {
    this.speaking = true;
    this.#plan.seen = null;
    if (this.task.plans) {
      this.#plan.cut = 'spoken';
      this.#tell(this.#plan, 'spoken');
      this.moved();
    }
    this.screen.heard?.();
  }

  speechStopped({ sameRequest = false } = {}) {
    this.speaking = false;
    this.#plan.seen = null;
    if (!sameRequest) this.done = [];
  }

  stop() {
    this.#stopped = true;
    this.#tell(this.#plan, 'stopped');
    this.moved();
  }

  #tell(plan, reason) {
    if (!this.task.plans || !plan.open) return;
    plan.open = false;
    this.onCut({ plan: plan.name, reason });
  }

  #actionOf(step) {
    return this.task.actions.includes(step.name) ? ACTIONS[step.name] : null;
  }

  #take(plan, step) {
    const handedBack = plan.cut === 'handed_back';
    if (step.name === 'wait') return this.#report(plan, step, handedBack ? 'ok' : (plan.cut ?? 'ok'));
    const action = this.#actionOf(step);
    const input = action?.parse(step.arguments) ?? null;
    let outcome;
    let target = null;
    if (this.#stopped) outcome = 'after_stop';
    else if (this.speaking && !plan.cut) outcome = 'speaking';
    else if (this.refuses()) outcome = this.refuses();
    else if (plan.cut) outcome = handedBack ? 'dropped' : plan.cut;
    else if (!input) outcome = 'invalid';
    else if (plan.seen !== this.screen.layout) outcome = 'stale';
    else if (!this.allows(input)) outcome = 'unasked';
    else {
      target = action.apply(this.screen, input);
      outcome = target ? 'hit' : 'empty';
    }
    this.#report(plan, step, outcome, { input, target });
  }

  #report(plan, step, outcome, { input, target = null } = {}) {
    const report = { plan: plan.name, step, outcome };
    const from = { call_id: step.call_id, layout: plan.seen, screenshot: plan.screenshot };
    if (step.name === 'wait') {
      const ok = outcome === 'ok';
      this.note('wait', ok ? from : { outcome, ...from });
      return this.onStep({ ...report, output: ok ? 'ok' : 'Not applied: the steps before this were not finished.' });
    }
    const action = this.#actionOf(step);
    const row = { by: 'model', outcome, [this.task.target]: target, ...input, ...from };
    if (outcome === 'invalid') row.wrote = step.arguments;
    this.note(action ? step.name : 'click', row);
    if (outcome === 'hit') this.done.push(target);
    const output = resultOf(outcome, this, action);
    if (this.task.plans) this.#follow(plan, outcome);
    this.onStep({ ...report, output });
    if (plan.cut && plan === this.#plan) this.#tell(plan, plan.cut);
  }

  #follow(plan, outcome) {
    if (outcome === 'hit') {
      plan.followed += 1;
      plan.seen = this.screen.layout;
      if (this.screen.turn === 'user') plan.cut = 'handed_back';
      else if (this.done.length >= this.task.maxSteps) plan.cut = 'dropped';
    } else if (outcome === 'unasked') plan.cut = 'handed_back';
    else if (outcome === 'empty' && this.screen.already) plan.followed += 1;
    else if (outcome === 'stale') plan.cut = 'stale';
    else if (outcome === 'empty' || outcome === 'invalid') plan.cut = 'dropped';
  }
}
