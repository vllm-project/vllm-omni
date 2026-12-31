// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// When the model is asked about the pretend computer, and what the page makes of its answer.

import { names, tellsApart, without } from '../../lib/text.mjs';
import { argumentsOf, computer as words } from '../../models/index.mjs';
import { withDictation } from '../../runtime/dictation.mjs';
import * as listLoop from '../../runtime/list_loop.mjs';
import { commandWords, COMMANDS, Computer, deletedBy, DOCK } from './world.mjs';

const filesOf = (controls) => controls.map(({ name }) => name).filter((name) => !DOCK.some((box) => box.name === name));
const textsOf = (controls) => controls.filter(({ field }) => field).map(({ name }) => name);

const linesOf = (file, controls) => controls.find(({ name }) => name === file)?.content ?? [];

function question({ controls, done, before, missed, follow, screenshot }) {
  const files = filesOf(controls);
  const texts = textsOf(controls);
  const about = { names: controls.map(({ name }) => name), files, texts, before, screenshot };
  return follow ? words.fileList({ ...about, follow, lines: linesOf(follow, controls) }) : words.list({ ...about, done, missed });
}

// Next to a line of a file the model sometimes writes the words of the line, “to-do list” and not todo.txt. One file has to fit.
function fileNamed(words, files) {
  const fitting = files.includes(words) ? [words] : files.filter((file) => names(words, file));
  return fitting.length === 1 ? fitting[0] : '';
}

// One step of the model can be several on the screen. A list with a step that can not be read is not carried out at all.
function stepsOf(step, controls) {
  const files = filesOf(controls);
  const { skip, open, write, into = '', run, delete: file } = step;
  if (skip) return [];
  // The model sometimes types a command into the terminal like a line into a file.
  if (write && into === 'Terminal') return stepsOf({ run: write }, controls);
  const target = fileNamed(into, textsOf(controls));
  const lines = (text) => text.split('\n').filter((line) => line.trim());
  const action = [open && 'open', write && 'write', run && 'run', file && 'delete', step.undo && 'undo'].filter(Boolean).join(' and ');
  if (action === 'open' && controls.some(({ name }) => name === open)) return [{ act: 'open', name: open, does: words.does.open(open) }];
  if (action === 'delete' && files.includes(file)) return [{ act: 'delete', name: file, does: words.does.delete(file), big: [file] }];
  if (action === 'write' && target) {
    return lines(write).map((text) => ({ act: 'write', name: target, text, does: words.does.write(text, target) }));
  }
  if (action === 'run') {
    return lines(run).map((text) => {
      const big = deletedBy(text, files);
      return { act: 'run', text, does: words.does.run(text), ...(big.length && { big }) };
    });
  }
  if (action === 'undo') return [{ act: 'undo', does: words.does.undo }];
  throw new Error(`the model gave a step that can not be read: ${JSON.stringify(step)}`);
}

// Steps that the model sometimes lists although nobody needs them.
const NEEDLESS = {
  // The line that it has just written, or those of a file that the user only wants to see.
  write: ({ name, text, does }, { done, opened, lines }) => does === done.at(-1)?.does || (name === opened && lines.includes(text)),
  // Taking back a line that the user has stopped before it was written, unless they talk about the one before it.
  undo: (_, { before, last, heard }) => before?.doing?.act === 'write' && !names(heard, last?.text ?? ''),
  // One more file after the one that the user talked about, when neither the user nor that file has named it.
  open: ({ name }, { opened, lines, heard }) =>
    opened && name !== opened && !tellsApart(heard, name, opened) && !lines.some((line) => names(line, name)),
};

// Does this line stand for the one that was written last? In the same file the user has taken back words of the old line. In
// another file it is the same line, because the user meant that file.
function replaces({ act, name, text }, last, notMeant) {
  if (act !== 'write' || last?.act !== 'write' || !notMeant) return false;
  return last.name === name ? without(last.does, notMeant) !== without(last.does, '') : last.text === text;
}

function read(text, { controls, done, before, follow: opened }) {
  const { heard, not_meant: notMeant, wish, cannot, follow, steps, also_fits: others } = argumentsOf(text);
  const files = filesOf(controls);
  const lines = linesOf(opened, controls);
  const last = done.at(-1) ?? before?.done.at(-1);
  const about = { done, before, last, opened, lines, heard };
  const all = steps.flatMap((step) => stepsOf(step, controls)).filter((step) => !NEEDLESS[step.act]?.(step, about));
  // The user corrects the last line, and the model only lists the new one. Then the old one has to go.
  const isCorrection = all.some((step) => replaces(step, last, notMeant)) && !all.some(({ act }) => act === 'undo');
  if (isCorrection) all.unshift(...stepsOf({ undo: true }, controls));
  const meant = without(heard, notMeant);
  const takenBack = (file) => names(notMeant, file) && !names(meant, file);
  // After opening a file, nothing is deleted if the user has taken something back. Otherwise a line of the file or the user has
  // to name what goes. If both do, the user probably wants to keep it. Without a file the wish decides, because the model
  // sometimes counts it among the words that were not meant.
  const spared = (file) =>
    opened
      ? notMeant || file === opened || names(meant, file) === lines.some((line) => names(line, file))
      : takenBack(file) && !names(wish, file);
  // A file is also kept if a later step still uses it. The model then misunderstood something.
  const uses = (file, { act, name, text, big }) => !big && (name === file || (act === 'run' && commandWords(text).includes(file)));
  const isKept = ({ big = [] }, index) =>
    big.some((file) => spared(file) || all.slice(index + 1).some((later) => uses(file, later)));
  const kept = all.filter(isKept).flatMap(({ big }) => big);
  // The model sometimes types what no step can do into the terminal, “call Sam”, or notes it on a list that the user has not
  // named. Such a command is not typed. The line may be welcome, but the user has to know that it was only written.
  const isUnknown = ({ act, text }) => act === 'run' && !COMMANDS.includes(commandWords(text)[0]);
  const undone = lines.filter((written) => steps.some(({ line, skip }) => line === written && skip === words.CANNOT));
  undone.push(...(cannot ? [cannot] : all.filter(isUnknown).map(({ text }) => text)));
  const isGuess = ({ act, name }) => act === 'write' && !opened && !names(heard, name) && !(last?.act === 'write' && last.name === name);
  const saying = (step) => (isGuess(step) ? { ...step, told: `I only wrote “${step.text}” into ${step.name}.` } : step);
  const ending = [
    undone.length ? `This is not done: ${words.quoted(undone)}.` : '',
    kept.length ? `I kept ${kept.join(', ')}. Say it again if you want that deleted.` : '',
  ];
  const list = {
    heard,
    notMeant,
    wish,
    others: files.filter((name) => others?.includes(name)),
    follow: '',
    steps: all.filter((step, index) => !isKept(step, index) && !isUnknown(step)).map(saying),
    ending: ending.filter(Boolean).join(' '),
  };
  // Opening the file is the only step that can be taken before it has been read. The user has to name it. If the user has
  // taken that back, the file is only shown.
  const isOpening = ({ act, name }) => act === 'open' && name === follow;
  const isFirst = textsOf(controls).includes(follow) && !done.some(isOpening) && list.steps.every(isOpening);
  return isFirst && names(heard, follow)
    ? { ...list, follow: takenBack(follow) ? '' : follow, steps: stepsOf({ open: follow }, controls) }
    : list;
}

export const computer = {
  Screen: Computer,
  loop: listLoop,
  dictation: { loop: withDictation(listLoop) },
  list: {
    question,
    read,
    can: words.CAN,
  },
  target: 'target',
  hint:
    'Press Start and say “Open the poem” or “Open the terminal and delete everything.” ' +
    'It is a drawing with pretend files. The model can ask to delete one, but only you can say yes, by clicking Delete.',
  label: 'A pretend computer with a few files and a terminal',
  outcomes: { hit: ({ target }) => `clicked ${target}` },
};
