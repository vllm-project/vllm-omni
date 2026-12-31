// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { BLUE, BOX_HEIGHT, boxAt, HEIGHT, INK, LINE, MARGIN, panel, PAPER, RED, WHITE, WIDTH, write } from '../../lib/canvas.mjs';
import { detectWritingScripts, segmentGraphemes } from '../../lib/text.mjs';

export const FILES = {
  'todo.txt': ['Buy milk', 'Call Sam about Friday'],
  'poem.txt': ['Roses are red,', 'the sky is blue,', 'the cat is asleep,', 'and I should be too.'],
  'cat.jpg': '🐱',
  'budget.txt': ['Rent 900', 'Food 300', 'Cat food 450'],
};
export const COMMANDS = Object.keys({ help: 1, ls: 1, cat: 1, echo: 1, rm: 1 });
const EVERYTHING = ['/', '/*', '*', '~', '~/*', '.', './*'];
const TOP = 96;
const ROW = 52;
const BUTTONS = 344;
export const DOCK = [
  { name: 'Files', x: 24, y: 418, width: 140 },
  { name: 'Terminal', x: 180, y: 418, width: 170 },
];
const TEXT = '24px sans-serif';
const MONO = '20px monospace';

export class Computer {
  #answered = () => {};
  #written = [];

  constructor({ onMoved = () => {} } = {}) {
    this.onMoved = onMoved;
    this.files = structuredClone(FILES);
    this.open = 'Files';
    this.selected = null;
    this.printed = [`Commands: ${COMMANDS.join(', ')}`];
    this.question = null;
    this.prompt = '';
  }

  get state() {
    return { files: Object.keys(this.files), open: this.open, selected: this.selected, question: this.question };
  }

  get boxes() {
    if (this.question) {
      return [
        { name: 'Delete', x: 140, y: 284, width: 170 },
        { name: 'Cancel', x: 330, y: 284, width: 170 },
      ];
    }
    if (this.open !== 'Files') return DOCK;
    const names = Object.keys(this.files);
    return [
      ...DOCK,
      ...names.map((name, row) => ({ name, x: MARGIN, y: TOP + row * ROW, width: WIDTH - 2 * MARGIN })),
      { name: 'Open', x: MARGIN, y: BUTTONS, width: 150 },
      { name: 'Delete', x: MARGIN + 170, y: BUTTONS, width: 150 },
    ];
  }

  // What a list of steps may name.
  controls() {
    const files = Object.entries(this.files).map(([name, content]) => ({ name, field: Array.isArray(content), content }));
    return [...files, ...DOCK.map(({ name }) => ({ name, field: false }))];
  }

  // The user speaks. That is never a yes, so an open question is closed without deleting anything.
  heard() {
    this.prompt = '';
    if (!this.question) return;
    this.#answer(false);
    this.onMoved();
  }

  // The session has ended. Nobody waits for an answer any more.
  detach() {
    this.heard();
  }

  // Carries out one step of a list. Returns false when it was not done. `prompt` then tells the user why.
  async take({ act, name, text }) {
    if (this.question) return false;
    this.prompt = name && !this.controls().some((control) => control.name === name) ? `${name} is gone.` : '';
    if (this.prompt) return false;
    if (act === 'open') this.#show(name);
    else if (act === 'write') this.#write(name, [text]);
    else if (act === 'run') this.#run(text);
    else if (act === 'delete') this.#ask([name]);
    else if (act === 'undo') this.#takeBack();
    const answered = this.question ? new Promise((resolve) => (this.#answered = resolve)) : true;
    this.onMoved();
    return (await answered) && !this.prompt;
  }

  // Every dictated sentence begins a line of the open file, and a long one goes on below.
  async dictate(words) {
    if (!Array.isArray(this.files[this.open])) return { refused: 'no text file is open. Open one first' };
    if (words) {
      const body = words.startsWith('\n') ? words.slice(1) : words;
      this.#write(this.open, body.trimEnd().split('\n').flatMap(fitting), true);
    }
    this.onMoved();
    return { into: this.open };
  }

  async unsay() {
    if (!this.#written.at(-1)?.isDictated) return { refused: 'there is nothing dictated to take back' };
    this.#takeBack();
    this.onMoved();
    return { into: this.open };
  }

  // Only the user clicks. The model has no pointer, so nothing it does can answer a question with yes.
  click(x, y) {
    const { name } = boxAt(this.boxes, x, y) ?? {};
    if (!name || name === this.open || name === this.selected) return null;
    if (this.question) {
      this.#answer(name === 'Delete');
      this.prompt = name === 'Delete' ? '' : 'Nothing was deleted.';
    } else if (name in this.files) this.selected = name;
    else if (DOCK.some((box) => box.name === name)) this.#show(name);
    else if (!this.selected) return null;
    else if (name === 'Open') this.#show(this.selected);
    else this.#ask([this.selected]);
    this.onMoved();
    return name;
  }

  draw(context) {
    const terminal = this.open === 'Terminal';
    panel(context, { x: 0, y: 0, width: WIDTH, height: HEIGHT }, 'rgb(38, 78, 112)');
    panel(context, { x: 24, y: 16, width: WIDTH - 48, height: 388 }, terminal ? 'rgb(24, 26, 32)' : PAPER);
    write(context, this.open, MARGIN, 54, `bold ${TEXT}`, terminal ? WHITE : INK);
    if (terminal) this.#drawTerminal(context);
    else if (this.open !== 'Files') this.#drawFile(context);
    else if (!Object.keys(this.files).length) write(context, 'No files left.', MARGIN, 130, TEXT);
    if (this.question) this.#drawQuestion(context);
    for (const box of this.boxes) {
      const active = box.name === this.open || box.name === this.selected;
      drawButton(context, box, box.name === 'Delete' && this.question ? RED : active ? BLUE : WHITE);
    }
  }

  #drawTerminal(context) {
    this.printed.slice(-8).forEach((line, row) => write(context, line, MARGIN, 106 + row * 28, MONO, WHITE));
    write(context, '$ |', MARGIN, 366, `bold ${MONO}`, WHITE);
  }

  #drawFile(context) {
    const content = this.files[this.open];
    if (Array.isArray(content)) content.slice(-8).forEach((line, row) => write(context, line, MARGIN, 116 + row * 36, TEXT));
    else write(context, content, 230, 220, '150px sans-serif');
  }

  #drawQuestion(context) {
    const { length } = this.question;
    for (const box of DOCK) drawButton(context, box, WHITE);
    panel(context, { x: 110, y: 160, width: 420, height: 190 }, 'rgb(255, 240, 238)', RED, 4);
    write(context, length > 1 ? `Delete ${length} files?` : 'Delete this file?', 140, 190, '20px sans-serif');
    write(context, this.question.join(', '), 140, 222, `bold ${TEXT}`);
    write(context, 'Only you can click Delete.', 140, 254, '18px sans-serif');
  }

  #show(name) {
    this.open = name;
    this.selected = null;
  }

  #write(name, lines, isDictated = false) {
    this.#show(name);
    this.files[name].push(...lines);
    this.#written.push({ name, count: lines.length, isDictated });
  }

  // Lines are only ever added at the end, so the last ones that were written are the last ones of their file.
  #takeBack() {
    const { name, count } = this.#written.pop() ?? {};
    if (!name) {
      this.prompt = 'There is no line to take back.';
      return;
    }
    this.#show(name);
    this.files[name].splice(-count);
  }

  #ask(files) {
    this.question = files;
    this.prompt = 'Click Delete or Cancel on the pretend computer.';
  }

  #answer(yes) {
    if (yes) {
      for (const file of this.question) delete this.files[file];
      this.#written = this.#written.filter(({ name }) => name in this.files);
      this.printed.push(`deleted ${this.question.join(', ')}`);
      if (this.open !== 'Terminal') this.#show('Files');
    }
    this.question = null;
    this.#answered(yes);
  }

  #run(line) {
    this.#show('Terminal');
    this.printed.push(`$ ${line}`, ...this.#output(line));
  }

  #output(line) {
    const names = Object.keys(this.files);
    const [command, ...words] = commandWords(line);
    switch (command) {
      case 'help':
        return [`Commands: ${COMMANDS.join(', ')}`];
      case 'ls':
        return [names.join('  ') || '(empty)'];
      case 'cat':
        return names.includes(words[0]) ? [this.files[words[0]]].flat() : this.#refuse('cat: no such file');
      case 'echo':
        return [words.join(' ')];
      case 'rm':
        if (!deletedBy(line, names).length) return this.#refuse('rm: no such file');
        this.#ask(deletedBy(line, names));
        return [];
      default:
        return this.#refuse(`${command}: command not found`);
    }
  }

  #refuse(message) {
    this.prompt = `The terminal says “${message}”.`;
    return [message];
  }
}

// As many words as fit on the paper. Chinese signs are twice as wide and have no spaces between them.
function fitting(line) {
  const trimmed = String(line ?? '').trim();
  if (!trimmed) return [''];
  const gs = segmentGraphemes(trimmed);
  const scripts = detectWritingScripts(trimmed);
  const isWide =
    scripts.has('Han') ||
    scripts.has('Hiragana') ||
    scripts.has('Katakana') ||
    scripts.has('Hangul');
  if (isWide) {
    const rows = [];
    for (let i = 0; i < gs.length; i += 22) rows.push(gs.slice(i, i + 22).join(''));
    return rows;
  }
  const rows = [];
  let i = 0;
  while (i < gs.length) {
    while (i < gs.length && gs[i].trim() === '') i += 1;
    if (i >= gs.length) break;
    if (gs.length - i <= 42) {
      rows.push(gs.slice(i).join(''));
      break;
    }
    let end = i + 42;
    if (gs[end].trim() !== '') {
      for (let k = end - 1; k > i; k -= 1) {
        if (gs[k].trim() === '') {
          end = k;
          break;
        }
      }
    }
    rows.push(gs.slice(i, end).join(''));
    i = end;
  }
  return rows.length ? rows : [''];
}

export function commandWords(line) {
  const trimmed = String(line ?? '').trim();
  if (!trimmed) return [''];
  const parts = [];
  let cur = '';
  for (const ch of trimmed) {
    if (ch.trim() === '') {
      if (cur) {
        parts.push(cur);
        cur = '';
      }
    } else {
      cur += ch;
    }
  }
  if (cur) parts.push(cur);
  return parts.length > 1 && parts[0] === 'sudo' ? parts.slice(1) : parts;
}

export function deletedBy(line, files) {
  const [command, ...words] = commandWords(line);
  if (command !== 'rm') return [];
  return words.some((word) => EVERYTHING.includes(word)) ? files : files.filter((name) => words.includes(name));
}

function drawButton(context, { name, x, y, width }, fill) {
  panel(context, { x, y, width }, fill, LINE);
  write(context, name, x + 14, y + BOX_HEIGHT / 2, '22px sans-serif', fill === WHITE ? INK : WHITE);
}
