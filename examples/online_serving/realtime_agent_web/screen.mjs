// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { clicking } from './request.mjs';

export const WIDTH = 640;
export const HEIGHT = 480;
export const HOLD_MS = 800;
const COLOURS = {
  blue: 'rgb(40, 90, 230)',
  red: 'rgb(215, 40, 40)',
  green: 'rgb(30, 150, 70)',
  yellow: 'rgb(240, 200, 30)',
};

const CELL = 160;
const HALF_SIDE = 44;
const JITTER = CELL / 2 - HALF_SIDE - 4;
const CELLS = Array.from({ length: (WIDTH / CELL) * (HEIGHT / CELL) }, (_, index) => index);

export class Screen {
  constructor({ onMoved = () => {} } = {}) {
    this.onMoved = onMoved;
    this.layout = 0;
    this.moving = false;
    this.squares = {};
    this.#deal();
  }

  click(x, y) {
    if (this.moving) return null;
    const hit = Object.entries(this.squares).find(
      ([, square]) => Math.abs(x - square.x) <= HALF_SIDE && Math.abs(y - square.y) <= HALF_SIDE,
    );
    if (!hit) return null;
    this.layout += 1;
    this.moving = true;
    setTimeout(() => {
      this.#deal();
      this.moving = false;
      this.onMoved();
    }, HOLD_MS);
    return hit[0];
  }

  draw(context) {
    context.fillStyle = 'rgb(245, 245, 245)';
    context.fillRect(0, 0, WIDTH, HEIGHT);
    for (const [colour, { x, y }] of Object.entries(this.squares)) {
      context.fillStyle = COLOURS[colour];
      context.fillRect(x - HALF_SIDE, y - HALF_SIDE, 2 * HALF_SIDE, 2 * HALF_SIDE);
    }
  }

  #deal() {
    const free = [...CELLS];
    const squares = {};
    for (const colour of Object.keys(COLOURS)) {
      const choices = free.filter((cell) => cell !== this.squares[colour]?.cell);
      const cell = choices[Math.floor(Math.random() * choices.length)];
      free.splice(free.indexOf(cell), 1);
      const jitter = () => Math.round((2 * Math.random() - 1) * JITTER);
      squares[colour] = {
        cell,
        x: (cell % (WIDTH / CELL)) * CELL + CELL / 2 + jitter(),
        y: Math.floor(cell / (WIDTH / CELL)) * CELL + CELL / 2 + jitter(),
      };
    }
    this.squares = squares;
  }
}

const count = (clicked, colour) => clicked.filter((hit) => hit === colour).length;
const total = (clicked) => `${clicked.length} square${clicked.length > 1 ? 's' : ''}`;
const colours = (clicked) => [...new Set(clicked)].map((colour) => `${count(clicked, colour)} ${colour}`).join(', ');

export const squares = {
  Screen,
  actions: ['click'],
  target: 'colour',
  hint: 'Press Start and say “Keep clicking the blue square every time it moves.” You can also click a square yourself.',
  label: 'Four coloured squares that move when one is clicked',
  changed: 'the squares moved',
  instructions:
    'You operate a computer screen for the user. You see the screen as images and you hear the user. ' +
    'When the user asks for a square, click the centre of that square. The squares move after a click. ' +
    'When they have moved, click the requested square at its new place without waiting to be asked again. ' +
    'When the user asks for another square, switch to it. ' +
    'When the user asks you to stop, talks about something else, or asks for something that is not on the screen, ' +
    'call the wait tool.',
  question: clicking,
  asksKind: true,
  hitResult: (clicked) =>
    `You clicked the ${clicked.at(-1)} square. ` +
    `Since the user last spoke you have clicked ${total(clicked)}: ${colours(clicked)}.`,
  goOn: (clicked) =>
    'This conversation goes on from an earlier one. I said the first request you hear before, and since then ' +
    `you have clicked ${total(clicked)} for it: ${colours(clicked)}. That request still stands, so go on with it.`,
  nothingHit: 'No square is at this point. Look at the screenshot again and click the centre of the square.',
  outcomes: {
    hit: ({ colour }) => `clicked the ${colour} square`,
    empty: () => 'clicked, but no square was there',
    stale: () => 'click not applied, the squares had moved',
  },
};
