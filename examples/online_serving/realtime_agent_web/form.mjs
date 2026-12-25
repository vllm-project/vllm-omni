// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { sending } from './request.mjs';
import { WIDTH } from './screen.mjs';

export const SETTLE_MS = 400;
const QUESTIONS = { Name: null, City: null, Size: ['Small', 'Medium', 'Large'] };
const TOP = 72;
const ROW = 98;
const LEFT = 40;
const BOX = { height: 46, y: 30 };
const GAP = 16;
const BLUE = 'rgb(40, 90, 230)';
const RED = 'rgb(190, 30, 30)';
const INK = 'rgb(30, 34, 42)';
const LINE = 'rgb(140, 146, 158)';

export class Form {
  constructor({ onMoved = () => {} } = {}) {
    this.onMoved = onMoved;
    this.layout = 0;
    this.moving = false;
    this.values = { Name: '', City: '', Size: '' };
    this.selected = null;
    this.refusal = '';
    this.already = false;
    this.ready = false;
    this.sent = false;
    this.order = Object.keys(QUESTIONS);
    for (let index = this.order.length - 1; index > 0; index -= 1) {
      const other = Math.floor(Math.random() * (index + 1));
      [this.order[index], this.order[other]] = [this.order[other], this.order[index]];
    }
    this.boxes = this.order.flatMap((question, row) => {
      const y = TOP + row * ROW + BOX.y;
      const names = QUESTIONS[question] ?? [question];
      const width = (WIDTH - 2 * LEFT - (names.length - 1) * GAP) / names.length;
      return names.map((name, column) => ({ name, question, x: LEFT + column * (width + GAP), y, width }));
    });
    this.boxes.push({ name: 'Send', x: LEFT, y: TOP + this.order.length * ROW + 10, width: 170 });
  }

  #boxAt(x, y) {
    return this.boxes.find((at) => x >= at.x && x <= at.x + at.width && y >= at.y && y <= at.y + BOX.height);
  }

  sends({ x, y }) {
    return this.#boxAt(x, y)?.name === 'Send';
  }

  get state() {
    return { values: { ...this.values }, selected: this.selected, ready: this.ready, sent: this.sent };
  }

  get message() {
    if (this.sent) return 'The form is sent. Nothing is left to do.';
    if (this.ready) return 'The form is ready, but not sent. Only the user can send it now.';
    return this.refusal && `Not sent. ${this.refusal}.`;
  }

  get prompt() {
    if (this.sent) return 'The order is sent';
    return this.ready ? 'Check the name and city, then press Send or say what to change' : '';
  }

  get turn() {
    if (this.sent || this.ready || this.refusal) return 'user';
    return this.selected ? 'model' : null;
  }

  heard() {
    if (!this.ready) return;
    this.ready = false;
    if (this.moving) return;
    this.layout += 1;
    this.onMoved();
  }

  click(x, y, by = 'model') {
    this.already = false;
    if (this.moving || this.sent) return null;
    const box = this.#boxAt(x, y);
    if (!box) return null;
    const { name, question } = box;
    if (name === 'Send') {
      const missing = this.order.filter((key) => !this.values[key]);
      if (missing.length) this.refusal = `Still empty: ${missing.join(', ')}`;
      else this.refusal = this.selected ? `Nothing was typed into ${this.selected}` : '';
      this.selected = null;
      this.sent = by === 'user' && !this.refusal;
      this.already = by === 'model' && this.ready;
      if (this.already) return null;
      this.ready = by === 'model' && !this.refusal;
    } else {
      this.already = (QUESTIONS[question] ? this.values[question] : this.selected) === name;
      if (this.already) return null;
      if (QUESTIONS[question]) this.values[question] = name;
      else this.selected = name;
      this.refusal = '';
      this.ready = false;
    }
    return this.#changed(name);
  }

  type(text) {
    this.already = false;
    if (this.moving || this.sent || !this.selected) return null;
    const name = this.selected;
    this.values[name] = text;
    this.selected = null;
    this.refusal = '';
    return this.#changed(name);
  }

  draw(context) {
    const write = (text, x, y, font, colour = INK) => {
      context.font = `${font} sans-serif`;
      context.fillStyle = colour;
      context.fillText(text, x, y, WIDTH - x - LEFT);
    };
    context.fillStyle = 'rgb(245, 245, 245)';
    context.fillRect(0, 0, context.canvas.width, context.canvas.height);
    context.textBaseline = 'middle';
    write('T-shirt order', LEFT, 40, 'bold 28px');
    this.order.forEach((question, row) => write(question, LEFT, TOP + row * ROW + 14, '20px'));
    for (const { name, question, x, y, width } of this.boxes) {
      const isText = question && !QUESTIONS[question];
      const chosen = name === 'Send' ? !this.sent : this.values[question] === name;
      const active = isText && this.selected === name && !this.sent;
      const filled = chosen && !isText;
      context.fillStyle = filled ? BLUE : 'rgb(255, 255, 255)';
      context.fillRect(x, y, width, BOX.height);
      context.strokeStyle = active ? BLUE : LINE;
      context.lineWidth = active ? 5 : 2;
      context.strokeRect(x, y, width, BOX.height);
      const text = isText ? this.values[name] + (active ? '|' : '') : name;
      write(text, x + 14, y + BOX.height / 2, '22px', filled ? 'rgb(255, 255, 255)' : INK);
    }
    const { x, y, width } = this.boxes.at(-1);
    if (this.sent) write('Order sent', x + width + 20, y + BOX.height / 2, 'bold 22px');
    else if (this.ready) write('Ready. Press Send to confirm.', x + width + 20, y + BOX.height / 2, 'bold 22px');
    else if (this.refusal) write(this.refusal, x + width + 20, y + BOX.height / 2, '22px', RED);
  }

  #changed(name) {
    this.layout += 1;
    this.moving = true;
    setTimeout(() => {
      this.moving = false;
      this.onMoved();
    }, SETTLE_MS);
    return name;
  }
}

export const form = {
  Screen: Form,
  actions: ['click', 'type_text'],
  plans: true,
  question: sending,
  maxSteps: 20,
  target: 'target',
  hint:
    'Press Start and say “My name is Ada, I live in Paris and I want a large. Then send it.” ' +
    'The model gets the form ready, and only you can send it, by clicking Send.',
  label: 'A T-shirt order form with a name, a city, three sizes and a Send button',
  changed: 'the form changed',
  instructions:
    'You operate a computer screen for the user. You see the screen as images and you hear the user. ' +
    'The screen shows a form. Answer with all the steps for what the user has just said, in order, with one tool call ' +
    'for each step. To fill in a text field, click it and then call the type_text tool with the text for that field. ' +
    'The selected text field has a thick blue border. To choose an option, click it. ' +
    'When the user corrects something, change it. Do only what the user has said. ' +
    'Leave a field empty when the user has not said what goes in it, and never make up a value. ' +
    'A full form is not a reason to send it. Click Send only after the user has said to send it. ' +
    'When you have done what the user said, call the wait tool and leave the rest to the user. ' +
    'Also call it when the user asks you to stop or talks about something else.',
  reminder:
    'If you have done everything the user said, call wait. Do not click Send unless the user said to send it, ' +
    'and do not make up what the user has not said.',
  nothingHit:
    'Nothing changed. Look at the screenshot again. If the text field is already selected, type into it. ' +
    'Text can only go into a selected text field. If you have done everything the user said, call wait.',
  outcomes: {
    hit: ({ kind, target, text }) => (kind === 'click' ? `clicked ${target}` : `typed “${text}” into ${target}`),
    empty: ({ kind }) => `${kind === 'click' ? 'clicked' : 'typed'}, but nothing changed`,
    stale: ({ kind }) => `${kind === 'click' ? 'click' : 'text'} not applied, the form had changed`,
  },
};
