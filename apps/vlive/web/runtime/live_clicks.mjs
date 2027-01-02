// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Click-counting, continuous-clicking continuation, stuck-click, kept-step, and pointing-wait state used by the live loop.
import { parseCoordinate, parsePoint } from './steps.mjs';

const [ONE_COLOUR, A_FEW, SAME_SPOT, MAX_STUCK] = [0.9, 5, 12, 3];

export class ClickTracker {
  last = null; hits = 0; meant = null; before = []; goesOn = false;
  #endless = false; #undecided = false; #patience = null; #held = []; #pressed = []; #kept = [];

  constructor(task) {
    this.task = task;
  }

  get clicksOn() {
    return this.#endless;
  }

  // A square without a number means one click. While the clicking goes on without an end, another square goes on like
  // that, and a remark changes nothing.
  inContext({ kind, ...rest }) {
    if (kind === 'click') return this.#endless ? { kind: 'no_end' } : { kind: 'number', times: 1 };
    if (kind !== 'remark') return { kind, ...rest };
    return { ...(this.#endless ? { kind: 'no_end', goesOn: true } : { kind: 'stop' }), isRemark: true };
  }

  updateEndless(request) {
    if (request.kind !== 'unclear') this.#endless = request.kind === 'no_end';
  }

  deciding(active) {
    this.#undecided = active;
  }

  decided() {
    this.#undecided = false;
    this.#letGo();
  }

  waitFor(ms) {
    clearTimeout(this.#patience);
    this.#patience = ms > 0 && !this.hits ? setTimeout(() => this.waitFor(0), ms) : null;
    this.#letGo();
    return Boolean(this.#patience);
  }

  later(go) {
    const waits = this.#undecided || this.#patience;
    if (waits) this.#held.push(go);
    return waits;
  }

  clearHeld() {
    this.#held = [];
  }

  #letGo() {
    if (this.#undecided || this.#patience) return;
    for (const go of this.#held.splice(0)) go();
  }

  keepLast(request, done) {
    const { kind, times, which } = request ?? {};
    if (which || (kind !== 'number' && !this.counted(done).length)) return;
    const colour = this.mostlyClicked(done) ?? null;
    this.last = { times: kind === 'number' && colour ? times : null, colour };
  }

  keepBefore(done) {
    const clicked = this.counted(done);
    if (clicked.length) this.before = clicked;
  }

  wantsClicks(request, done) {
    if (this.finished(request, done)) return false;
    return Boolean(this.meant) || (!request?.unsure && ['no_end', 'number'].includes(request?.kind));
  }

  finished(request, done) {
    const { kind, error, times = A_FEW } = request ?? {};
    const counts = kind === 'number' || (kind === 'unclear' && !error && !this.#endless);
    const ends = counts && !this.task.plans;
    return kind === 'stop' || (ends && this.counted(done).length >= times);
  }

  stillStands(request, done) {
    return request?.kind === 'no_end' && this.hits > 1 && this.mostlyClicked(done) !== undefined;
  }

  // A click on another square, from before the page knew which one the words mean, does not count.
  counted(done) {
    return done.filter((colour) => !this.meant || colour === this.meant);
  }

  mostlyClicked(done) {
    const clicked = this.counted(done);
    return clicked.find((colour) => clicked.filter((one) => one === colour).length / clicked.length >= ONE_COLOUR);
  }

  clearPressed() {
    this.#pressed = [];
  }

  recordPress(step, outcome) {
    if (step.name === 'click' && ['hit', 'empty'].includes(outcome)) {
      this.#pressed.push(parsePoint(step.arguments) ?? parseCoordinate(step.arguments));
    }
  }

  isStuck(moving) {
    if (!this.task.stopsWhenStuck || moving) return false;
    const last = this.#pressed.at(-1);
    return this.#pressed.filter(({ x, y }) => Math.hypot(x - last.x, y - last.y) <= SAME_SPOT).length >= MAX_STUCK;
  }

  keep(step, screen) {
    const kept = this.task.keepsSteps && step.name !== 'wait' && !screen.sends(parsePoint(step.arguments) ?? {});
    if (kept) this.#kept.push({ ...step, told: true, layout: screen.layout });
    return kept;
  }

  takeUp(admittedLayout) {
    return this.#kept.splice(0).filter(({ layout }) => layout === admittedLayout);
  }

  clearKept() {
    this.#kept = [];
  }
}
