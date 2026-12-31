// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const SETTLE_MS = 400;
const REMEMBER_MS = 4000;
const NEAR = 24;
const BACK = 8;
const TRAVEL = 20;
const AROUND_MS = 1000;

export class Pointer {
  // Where the mouse was when the page saw it first or things moved without it, until it moves itself.
  #from = null;
  #on = null;
  #path = [];
  #visit = 0;
  #crossed = null;
  #settling = null;
  #square = null;
  #until = 0;

  constructor(screen) {
    this.screen = screen;
  }

  // The square that the mouse points at, or pointed at less than four seconds before this time.
  pointedSince(time) {
    return this.#until > time ? this.#square : null;
  }

  #squareNear({ x, y }, squares) {
    return this.screen.squareAt(x, y, 0, squares) ?? this.screen.squareAt(x, y, NEAR, squares);
  }

  // For words that began at this time: whether the mouse points at a square, or has come to one and may stop there.
  points(began) {
    return Boolean(this.pointedSince(began) || this.#on);
  }

  // The square that the mouse pointed at last. Nothing is forgotten during the words, and a mouse that is on a square
  // when they end has the time to stop there.
  atTheEndOfTheWords(began) {
    return new Promise((resolve) => setTimeout(() => resolve(this.pointedSince(began)), SETTLE_MS));
  }

  // What somebody who presses here means. Right after the squares have moved, that is still where they were.
  aim(x, y) {
    const squares = this.screen.before ?? this.screen.squares;
    return { squares, colour: this.#squareNear({ x, y }, squares) };
  }

  move(x, y) {
    if (this.#from) {
      if (Math.hypot(x - this.#from.x, y - this.#from.y) < TRAVEL) return;
      this.#from = null;
      this.#stop();
    }
    const now = Date.now();
    const on = this.#squareNear({ x, y });
    if (on !== this.#on) this.#cross(on, now);
    if (!on || !this.#path) return;
    // A mouse that only passes never comes back to where it was on the square, or only once, on its way back.
    const back = this.#path.find((place) => place.visit !== this.#visit - 1 && Math.hypot(x - place.x, y - place.y) < BACK);
    this.#path.push({ x, y, at: now, visit: this.#visit });
    this.#settle(on, (back?.at ?? now) + SETTLE_MS - now);
  }

  // A finger touches the screen. If it scrolls or slides away, it didn't point.
  press(x, y) {
    this.#stop();
    this.#from = { x, y };
    this.#on = this.aim(x, y).colour;
    if (this.#on) this.#settle(this.#on, SETTLE_MS);
  }

  // The mouse left the canvas. It may only tremble at the edge.
  leave() {
    this.#cross(null, Date.now());
  }

  // The squares or the page moved, and the mouse didn't. It is at `place` now, if the page has seen it yet.
  // The square under it still counts if it is the same one, and so does one on which the mouse had just stopped.
  shifted(place) {
    const on = place && this.#squareNear(place);
    if (on && on === this.#on) return;
    this.#off();
    this.#from = place;
  }

  point(colour) {
    clearTimeout(this.#settling);
    this.#square = colour;
    if (this.#on === colour) {
      this.#path = null;
      this.#until = Infinity;
    } else this.#forgetLater();
  }

  // Going around a square or back and forth across it is one stay, if the mouse is not away for long.
  #cross(on, now) {
    const crossed = this.#path?.length ? { on: this.#on, path: this.#path, at: now } : this.#crossed;
    this.#stop();
    this.#on = on;
    if (on) this.#visit += 1;
    if (!on) this.#crossed = crossed;
    else if (on === crossed?.on && now - crossed.at < AROUND_MS) this.#path = crossed.path;
  }

  #stop() {
    this.#off();
    this.#crossed = null;
    clearTimeout(this.#settling);
  }

  #off() {
    if (!this.#path && this.#on === this.#square) this.#forgetLater();
    this.#on = null;
    this.#path = [];
  }

  #settle(on, delay) {
    clearTimeout(this.#settling);
    this.#settling = setTimeout(() => this.point(on), delay);
  }

  #forgetLater() {
    this.#until = Date.now() + REMEMBER_MS;
  }
}
