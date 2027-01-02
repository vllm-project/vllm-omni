// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// State model, interactive controls, and canvas rendering for the T-shirt order form.
import { BLUE, BOX_HEIGHT, boxAt, INK, LINE, MARGIN, panel, PAPER, RED, WHITE, WIDTH } from '../../lib/canvas.mjs';
import { holds, plain } from '../../lib/text.mjs';
import { live } from '../../models/index.mjs';
import * as reconcile from './reconcile.mjs';
import { QUESTIONS, TEXTS } from './reconcile.mjs';
import { onTheList } from './spelling.mjs';

export const SETTLE_MS = 400;
const TOP = 72;
const ROW = 98;
const BOX_Y = 30;
const GAP = 16;

function collapseSpaces(text) {
  let out = '';
  let inSpace = false;
  for (const ch of String(text ?? '')) {
    if (ch.trim() === '') {
      if (out) inSpace = true;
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

function layoutBoxes(order) {
  const boxes = order.flatMap((question, row) => {
    const y = TOP + row * ROW + BOX_Y;
    const names = QUESTIONS[question] ?? [question];
    const width = (WIDTH - 2 * MARGIN - (names.length - 1) * GAP) / names.length;
    return names.map((name, column) => ({ name, question, x: MARGIN + column * (width + GAP), y, width }));
  });
  boxes.push({ name: 'Send', x: MARGIN, y: TOP + order.length * ROW + 10, width: 170 });
  return boxes;
}

export class Form {
  constructor({ onMoved = () => {} } = {}) {
    Object.assign(this, {
      onMoved, layout: 0, moving: false, values: { Name: '', City: '', Size: '' }, settled: new Set(), fixed: {}, names: [],
      refusal: '', already: false, wasFixed: false, ready: false, sent: false, order: Object.keys(QUESTIONS),
    });
    this.forget();
    for (let index = this.order.length - 1; index > 0; index -= 1) {
      const other = Math.floor(Math.random() * (index + 1));
      [this.order[index], this.order[other]] = [this.order[other], this.order[index]];
    }
    this.boxes = layoutBoxes(this.order);
  }

  // What was said, asked, guessed or clicked for one request doesn't count for the next.
  forget() {
    Object.assign(this, {
      said: {}, sentences: [], step: '', clears: true, clearsLast: true, unsorted: [], either: [],
      asked: [], asking: null, answered: null, question: '', before: {}, replaced: {}, clicked: null, confirmed: {}, transcripts: null,
    });
  }

  sends({ x, y }) {
    return boxAt(this.boxes, x, y)?.name === 'Send';
  }

  isChosen(x, y) {
    const { name, question } = boxAt(this.boxes, x, y) ?? {};
    return question !== name && this.values[question] === name;
  }

  namesSize(words = '', written = {}) {
    const size = plain(this.values.Size);
    return Boolean(size) && holds(plain(words), size) && !plain(written.Size ?? '');
  }

  get complete() {
    return Object.values(this.values).every(Boolean);
  }

  isSizeOf(said, field, value) {
    return field === 'Size' && (Boolean(this.step) || plain(value) === plain(said.Size ?? ''));
  }

  saysSize(said) {
    return Boolean(plain(said.Size ?? ''));
  }

  spelled(text) {
    return onTheList(this.names, text) ?? text;
  }

  ask(said) {
    this.asking = said.question ? null : this.unsure(said);
    const name = this.asking;
    this.question = said.question ?? (name ? `Is the ${name.toLowerCase()} ${this.values[name]} or ${said[name]}?` : '');
    return this.question;
  }

  fillSure(said) {
    return reconcile.fillSure(this, said, (sure) => {
      this.#put(sure);
      this.#settle();
    });
  }

  get state() {
    return { values: { ...this.values }, ready: this.ready, sent: this.sent };
  }

  get message() {
    return this.sent ? live.FORM_SENT : this.ready ? live.FORM_READY : this.refusal && live.formNotSent(this.refusal);
  }

  get prompt() {
    if (this.sent) return 'The order is sent';
    return this.question || (this.ready ? 'Check the name and city, then press Send or say what to change' : '');
  }

  get turn() {
    return this.sent || this.ready || this.refusal ? 'user' : null;
  }

  heard() {
    this.settled.clear();
    if (this.asking) this.asked.push(this.asking);
    Object.assign(this, { fixed: {}, clicked: null, question: '', answered: this.asking, asking: null });
    if (!this.ready) return;
    this.ready = false;
    if (this.moving) return;
    this.layout += 1;
    this.onMoved();
  }

  click(x, y, by = 'model') {
    this.already = false;
    this.wasFixed = false;
    if (this.moving || this.sent) return null;
    const { name, question } = boxAt(this.boxes, x, y) ?? {};
    if (name === 'Send') return this.#press(by);
    this.already = question === name ? Boolean(name) : this.values[question] === name;
    if (question === name) return null;
    this.wasFixed = by === 'model' && reconcile.isFixedValue(this, question, name);
    if (by === 'model') return this.already ? null : this.#guess(question, name) && name;
    this.clicked = { [question]: name };
    if (this.said.doubts?.includes(question)) this.question = '';
    delete this.before[question];
    if (this.already) return null;
    this.write([[question, name]]);
    return name;
  }

  #press(by) {
    const missing = this.order.filter((key) => !this.values[key]);
    this.refusal = missing.length ? `Still empty: ${missing.join(', ')}` : '';
    this.sent = by === 'user' && !this.refusal;
    this.already = by === 'model' && this.ready;
    if (this.already) return null;
    this.ready = by === 'model' && !this.refusal;
    return this.#changed('Send');
  }

  prepare() {
    return this.#press('model');
  }

  type(label, text) {
    const question = this.order.find((name) => plain(name) === plain(label));
    const value = QUESTIONS[question]?.find((name) => plain(name) === plain(text)) ?? this.spelled(text);
    this.already = Boolean(question) && this.values[question] === value;
    this.wasFixed = reconcile.isFixedValue(this, question, value);
    return this.already ? null : this.#guess(question, value);
  }

  #guess(question, value) {
    this.already = this.wasFixed;
    if (this.already) return null;
    const before = this.before[question] ?? this.values[question];
    const filled = value ? this.fill(question, value) : this.#empty(question);
    if (filled) this.before[question] = before;
    return filled;
  }

  #empty(question) {
    if (this.moving || this.sent || !this.values[question]) return null;
    this.write([[question, '']]);
    return question;
  }

  given(said) {
    return this.order.filter((name) => plain(said?.[name] ?? '')).length;
  }

  hasTyped(said) {
    return TEXTS.some((name) => TEXTS.some((other) => reconcile.isNewValue(this, name, said?.[other])));
  }

  fill(question, text) {
    const typed = collapseSpaces(text);
    const value = TEXTS.includes(question) ? this.spelled(typed) : typed;
    if (this.moving || this.sent || !value || !Object.hasOwn(QUESTIONS, question)) return null;
    if (this.values[question] === value || QUESTIONS[question]?.includes(value) === false) return null;
    this.write([[question, value]]);
    return question;
  }

  write(values) {
    this.#put(values);
    this.#changed();
  }

  #put(values) {
    for (const [name, value] of values) {
      this.values[name] = value;
      this.settled.add(name);
      delete this.before[name];
    }
    Object.assign(this, { ready: false, already: false, refusal: '' });
  }

  draw(context) {
    const label = (text, x, y, font, colour = INK) => {
      context.font = `${font} sans-serif`;
      context.fillStyle = colour;
      context.fillText(text, x, y, WIDTH - x - MARGIN);
    };
    context.fillStyle = PAPER;
    context.fillRect(0, 0, context.canvas.width, context.canvas.height);
    context.textBaseline = 'middle';
    label('T-shirt order', MARGIN, 40, 'bold 28px');
    this.order.forEach((question, row) => label(question, MARGIN, TOP + row * ROW + 14, '20px'));
    for (const { name, question, x, y, width } of this.boxes) {
      const isText = question && !QUESTIONS[question];
      const chosen = name === 'Send' ? !this.sent : this.values[question] === name;
      const filled = chosen && !isText;
      panel(context, { x, y, width }, filled ? BLUE : WHITE, LINE);
      label(isText ? this.values[name] : name, x + 14, y + BOX_HEIGHT / 2, '22px', filled ? WHITE : INK);
    }
    const { x, y, width } = this.boxes.at(-1);
    if (this.sent) label('Order sent', x + width + 20, y + BOX_HEIGHT / 2, 'bold 22px');
    else if (this.ready) label('Ready. Press Send to confirm.', x + width + 20, y + BOX_HEIGHT / 2, 'bold 22px');
    else if (this.refusal) label(formRefusal(this), x + width + 20, y + BOX_HEIGHT / 2, '22px', RED);
  }

  #changed(name) {
    this.layout += 1;
    this.#settle();
    return name;
  }

  #settle() {
    this.moving = true;
    setTimeout(() => {
      this.moving = false;
      this.onMoved();
    }, SETTLE_MS);
  }
}

const formRefusal = (form) => form.refusal;
for (const [name, fn] of Object.entries(reconcile)) {
  if (name !== 'isSame' && typeof fn === 'function' && !Object.hasOwn(Form.prototype, name)) {
    Form.prototype[name] = function (...args) {
      return fn(this, ...args);
    };
  }
}
Form.prototype.isSame = reconcile.isSame;
