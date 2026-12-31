// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, WIDTH } from '../lib/canvas.mjs';
import { live } from '../models/index.mjs';

const ACTIONS = {
  click: {
    tool: live.CLICK_TOOL,
    parse: parsePoint,
    apply: (screen, { x, y }) => screen.click(x, y),
    needs: live.NEEDS.click,
  },
  click_point: {
    tool: live.CLICK_POINT_TOOL,
    parse: parseCoordinate,
    apply: (screen, { x, y }) => screen.click(x, y),
    needs: live.NEEDS.click_point,
  },
  type_text: {
    tool: live.TYPE_TOOL,
    parse: parseText,
    apply: (screen, { field, text }) => screen.type(field, text),
    needs: live.NEEDS.type_text,
  },
};

export const toolsOf = (task) => [...task.actions.map((name) => ACTIONS[name].tool), live.WAIT_TOOL];

function resultOf(outcome, { task, screen, done, meant }, action) {
  if (meant() && ['another', 'empty'].includes(outcome)) return task.another(meant());
  switch (outcome) {
    case 'hit':
      if (task.hitResult) return task.hitResult(done);
      return task.reminder ? `${screen.message || live.DONE} ${task.reminder}` : screen.message || live.OK;
    case 'empty':
      return screen.message || task.nothingHit;
    case 'dropped':
      return live.notApplied(outcome, screen.message);
    case 'cancelled':
    case 'failed':
      return live.notApplied('dropped', `the response was ${outcome}.`);
    case 'invalid':
      return live.notApplied(outcome, (action ?? ACTIONS[task.actions[0]]).needs);
    default:
      return live.notApplied(outcome, action === ACTIONS.type_text ? 'text' : 'click');
  }
}

function parseJson(text) {
  try {
    return JSON.parse(text);
  } catch {
    return null;
  }
}

function pointAt(pair) {
  const valid = (value) => Number.isFinite(value) && value >= 0 && value <= live.RANGE;
  if (!Array.isArray(pair) || pair.length !== 2 || !pair.every(valid)) return null;
  return { x: (pair[0] * WIDTH) / live.RANGE, y: (pair[1] * HEIGHT) / live.RANGE };
}

export function parsePoint(json) {
  const point = parseJson(json);
  return pointAt(Array.isArray(point?.x) && !('y' in point) ? point.x : [point?.x, point?.y]);
}

export function parseCoordinate(json) {
  return pointAt(parseJson(json)?.coordinate);
}

function collapseSpaces(str) {
  let out = '';
  let inSpace = false;
  for (const ch of str) {
    if (ch.trim() === '') {
      if (out && !inSpace) inSpace = true;
    } else {
      if (inSpace) {
        out += ' ';
        inSpace = false;
      }
      out += ch;
    }
  }
  return out;
}

export function parseText(json) {
  const { field, text: input } = parseJson(json) ?? {};
  if (typeof field !== 'string' || typeof input !== 'string') return null;
  const text = collapseSpaces(input);
  return text.length <= live.MAX_TEXT ? { field, text } : null;
}

const newPlan = (name, seen) => ({ name, seen, queue: [], followed: 0, cut: null, open: true, ending: false, ended: false });

export class Steps {
  done = [];
  speaking = false;
  #plan = { ...newPlan(null, null), open: false };
  #stopped = false;
  #held = false;
  #letGo = null;

  constructor({ screen, task, onStep, onCut = () => {}, onEnd = () => {}, note = () => {}, refuses = () => null, allows = () => true, meant = () => null }) {
    Object.assign(this, { screen, task, onStep, onCut, onEnd, note, refuses, allows, meant });
  }

  get running() {
    return this.#plan.queue.length > 0;
  }

  get cut() {
    return this.#plan.cut;
  }

  get handedBack() {
    if (this.#plan.cut) return this.#plan.cut === 'handed_back';
    return this.#plan.followed > 1;
  }

  begin(name, seen) {
    const old = this.#plan;
    this.#plan = newPlan(name, seen);
    if (this.task.plans && this.speaking) Object.assign(this.#plan, { cut: 'spoken', open: false });
    for (const step of old.queue.splice(0)) this.#report(old, step, 'replaced');
  }

  add(name, step) {
    if (name !== this.#plan.name) return this.#report(newPlan(name, null), step, 'replaced');
    if (this.#plan.cut || (!this.task.plans && !this.#held)) return this.#take(this.#plan, step);
    this.#plan.queue.push(step);
    // Asks for permission at once, also while other steps are waiting, so that the waiting times don't add up.
    if (!this.#plan.cut && !this.#stopped && !this.refuses()) this.#allowed(step);
    this.moved();
  }

  cancelPlan(name, reason = 'cancelled') {
    if (name === null || name === undefined || name !== this.#plan.name) return;
    const cutReason = reason === 'failed' ? 'failed' : 'cancelled';
    this.#plan.cut ||= cutReason;
    this.#tell(this.#plan, this.#plan.cut);
    if (!this.#plan.ended) this.#plan.ending = true;
    this.moved();
  }

  end(name) {
    if (name !== this.#plan.name || this.#plan.ended) return;
    this.#plan.ending = true;
    this.moved();
  }

  // Keeps the steps of a plan waiting, for example until it is clear that the user didn't say stop.
  hold(ms) {
    clearTimeout(this.#letGo);
    this.#held = true;
    this.#letGo = ms ? setTimeout(() => this.release(), ms) : null;
  }

  // What the steps wait for takes longer. Steps that a stop holds, or that go on already, stay as they are.
  holdLonger(ms) {
    if (this.#held && this.#letGo) this.hold(ms);
  }

  release() {
    clearTimeout(this.#letGo);
    this.#held = false;
    this.moved();
  }

  // Steps from before the last sentence don't count any more once that turns out to be over.
  dropTold() {
    this.#plan.queue = this.#plan.queue.filter(({ told }) => !told);
  }

  moved() {
    const plan = this.#plan;
    if (this.#held && !plan.cut) return;
    while (plan.queue.length > 0 && (plan.cut || this.#stopped || !this.#waits(plan))) this.#take(plan, plan.queue.shift());
    if (plan.queue.length > 0 || !plan.ending || plan.ended || plan !== this.#plan) return;
    plan.ending = false;
    plan.ended = true;
    plan.open = false;
    this.onEnd(plan.name);
  }

  #waits({ queue: [step], seen }) {
    if (this.screen.moving) return true;
    if (this.refuses() || seen !== this.screen.layout) return false;
    return this.#allowed(step) === null;
  }

  #allowed(step) {
    const input = this.#actionOf(step)?.parse(step.arguments);
    return input ? this.allows(input) : true;
  }

  speechStarted() {
    this.speaking = true;
    this.#plan.seen = null;
    if (this.task.plans) {
      this.#plan.cut = 'spoken';
      this.#tell(this.#plan, 'spoken');
      this.release();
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
    this.release();
  }

  #tell(plan, reason) {
    if (!this.task.plans || !plan.open) return;
    plan.open = false;
    this.onCut({ plan: plan.name, reason });
  }

  #actionOf(step) {
    return this.task.actions.map((name) => ACTIONS[name]).find(({ tool }) => tool.name === step.name);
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
    else if (this.#isAnother(input)) outcome = 'another';
    else if ((outcome = this.allows(input)) === true) {
      target = action.apply(this.screen, input);
      outcome = target ? 'hit' : 'empty';
    }
    this.#report(plan, step, outcome, { input, target });
  }

  #isAnother({ x, y }) {
    const there = this.meant() && this.screen.squareAt(x, y);
    return there && there !== this.meant();
  }

  #report(plan, step, outcome, { input, target = null } = {}) {
    const report = { plan: plan.name, step, outcome };
    if (step.name === 'wait') {
      const ok = outcome === 'ok';
      this.note('wait', ok ? undefined : { outcome });
      return this.onStep({ ...report, output: ok ? live.OK : live.notApplied('wait') });
    }
    const action = this.#actionOf(step);
    const meant = outcome === 'another' ? { meant: this.meant() } : {};
    this.note(action ? step.name : 'click', { by: 'model', outcome, [this.task.target]: target, ...meant, ...input, layout: plan.seen });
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
    } else if (['unasked', 'early'].includes(outcome)) plan.cut = 'handed_back';
    else if (outcome === 'empty' && this.screen.already) plan.followed += 1;
    else if (outcome === 'stale') plan.cut = 'stale';
    else if (outcome === 'empty' || outcome === 'invalid') plan.cut = 'dropped';
  }
}
