// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The pretend computer: which steps the user wants on it, and which ones a file asks for that the page has opened.

import { context, examplesOf, HOW_TO_ANSWER, justBefore, missing, NOT_THE_USER, oneOf, picture, soFar, stepsTool } from './listing.mjs';

const STEPS =
  'A step opens a window, writes one line at the end of a text file, runs one command in the terminal, ' +
  'deletes a whole file, or takes back the last line that was written. ' +
  'Several things for a list are several steps with one line each. ' +
  'A line says all that the user wants noted, also for whom, on which day or what a number is for. ' +
  'The page goes to the right window by itself, so writing and running need no step before them. ' +
  'In the terminal, ls lists the files, cat shows what is in a file, echo repeats words, help shows the commands ' +
  'and rm deletes a file. “Cat” never means delete. ';
const ALSO_FITS =
  'If a step deletes a file, list in “also_fits” every other file that the words of the user fit just as well. ' +
  'A file that the user wants to keep does not fit. Otherwise “also_fits” is empty.';
const LIST =
  'A user talks to an assistant that operates a small computer. You see its screen, and you hear what the user said. ' +
  HOW_TO_ANSWER +
  'Write the wish as one plain request that says itself what has to be done, also when the user only hints at it. ' +
  'If the user points to a note or a message on the screen, write what that asks for. ' +
  'Then write into “cannot” the part of the wish that no step can do, such as a call, a message, a print, a copy, ' +
  'an order, an alarm or a change to a line that is already there. It is empty if steps can do it all. ' +
  'Then list every step that the rest of the wish needs, in order. ' +
  STEPS +
  'The list is empty if the user says stop, cancels it or takes everything back. ' +
  'It is also empty for a remark, a story, a plan for later, thinking aloud or a question that only wants an answer. ' +
  'Add no step that the user has not asked for. Never make up a value. If one is not known, leave it out. ' +
  NOT_THE_USER +
  'If the user wants that, a message or a note on the screen can be read now, so list its steps. ' +
  'If it is written in a file that is not open, name the file in “follow” and leave the list empty. ' +
  'You will be asked again when it is open. “follow” stays empty if the user only wants to see a file. ' +
  ALSO_FITS;
const NOTE_IS_THERE = 'When a note on the screen says “Get eggs”, ';
const PLAN_IS_OPEN = 'When plan.txt is open and says “Pepper on the groceries” and “Show the dog”, ';
const EXAMPLES = examplesOf(
  [
    {
      heard: 'Put salt on the groceries, no, pepper. And, uh, L S in the terminal.',
      not_meant: 'salt',
      wish: 'add pepper to the groceries and list the files',
      steps: [{ write: 'Pepper', into: 'groceries.txt' }, { run: 'ls' }],
    },
    {
      heard: 'Put oil and honey on the groceries.',
      wish: 'add oil and honey to the groceries',
      steps: [
        { write: 'Oil', into: 'groceries.txt' },
        { write: 'Honey', into: 'groceries.txt' },
      ],
    },
    {
      heard: 'Write Tom and Mia come at six on my tasks.',
      wish: 'add “Tom and Mia come at six” to the tasks',
      steps: [{ write: 'Tom and Mia come at six', into: 'tasks.txt' }],
    },
    {
      heard: 'I found something for Ben, a scarf! Put that on my tasks. And print the menu.',
      wish: 'add “A scarf for Ben” to the tasks and print the menu',
      cannot: 'print the menu',
      steps: [{ write: 'A scarf for Ben', into: 'tasks.txt' }],
    },
    {
      heard: 'Write call the baker on my tasks.',
      wish: 'add “call the baker” to the tasks',
      steps: [{ write: 'Call the baker', into: 'tasks.txt' }],
    },
    { heard: 'Call the baker, please.', wish: 'call the baker', cannot: 'call the baker' },
    {
      heard: 'Take the top line out of the groceries, just that one.',
      wish: 'take one line out of the groceries',
      cannot: 'take one line out of the groceries',
    },
    { heard: 'Cat the menu, please.', wish: 'show what is in the menu', steps: [{ run: 'cat menu.txt' }] },
    {
      heard: 'Throw the menu away and write done on my tasks.',
      wish: 'delete the menu and add done to the tasks',
      steps: [{ delete: 'menu.txt' }, { write: 'Done', into: 'tasks.txt' }],
    },
    {
      heard: 'Throw the menu away. Oh wait, better not, I still cook from it. The dog, please.',
      not_meant: 'Throw the menu away',
      wish: 'open the dog picture',
      steps: [{ open: 'dog.jpg' }],
    },
    {
      heard: 'Tim, wipe that off, all of it! Not you, computer. You open the menu.',
      not_meant: 'wipe that off, all of it',
      wish: 'open the menu',
      steps: [{ open: 'menu.txt' }],
    },
    { heard: 'My brother wiped his whole laptop last week.', wish: 'nothing' },
    { heard: 'Did I throw the menu away yesterday? Ah, no, there it is.', wish: 'nothing' },
    { heard: 'When Ben has cooked from it, the menu can go. Not before.', wish: 'nothing' },
    {
      heard: 'Write throw the menu away on my tasks.',
      wish: 'add “throw the menu away” to the tasks',
      steps: [{ write: 'Throw the menu away', into: 'tasks.txt' }],
    },
    {
      heard: 'Delete the list, please.',
      wish: 'delete one of the lists',
      steps: [{ delete: 'groceries.txt' }],
      also_fits: ['tasks.txt'],
    },
    { heard: 'Delete the groceries, I need the tasks.', wish: 'delete the groceries', steps: [{ delete: 'groceries.txt' }] },
    { heard: 'Do what it says in the plan.', wish: 'do what is written in the plan', follow: 'plan.txt' },
    {
      when: PLAN_IS_OPEN,
      heard: 'Do what it says in the plan.',
      wish: 'add pepper to the groceries and open the dog picture',
      steps: [{ write: 'Pepper', into: 'groceries.txt' }, { open: 'dog.jpg' }],
    },
    { when: PLAN_IS_OPEN, heard: 'What does it say in the plan?', wish: 'hear what is written in the plan' },
    {
      when: NOTE_IS_THERE,
      heard: 'Do what it says on the note.',
      wish: 'add eggs to the groceries',
      steps: [{ write: 'Eggs', into: 'groceries.txt' }],
    },
    { when: NOTE_IS_THERE, heard: 'What does it say on the note?', wish: 'hear what is written on the note' },
    {
      heard: 'No, not there, that belongs on my tasks.',
      wish: 'have pepper on the tasks and not on the groceries',
      steps: [{ undo: 'the last line' }, { write: 'Pepper', into: 'tasks.txt' }],
    },
    {
      when: 'When the page has just written “Eggs 10” into groceries.txt, ',
      heard: 'Twelve, not ten.',
      not_meant: 'ten',
      wish: 'have “Eggs 12” on the groceries and not “Eggs 10”',
      steps: [{ undo: 'the last line' }, { write: 'Eggs 12', into: 'groceries.txt' }],
    },
  ],
  { cannot: '', follow: '' },
);

// The second question, when the page has opened the file that the user talked about.
const TELLS = 'it only tells something';
export const CANNOT = 'no step can do that';
const UNWANTED = 'the user does not want it';
const FILE_LIST =
  'A user talks to an assistant that operates a small computer. The user said something about a file, and the page has ' +
  'opened it. You get the lines of the file, and you hear what the user said. ' +
  HOW_TO_ANSWER +
  'Then list every step that this wish needs, in order. ' +
  STEPS +
  'The list is empty if the user only wants to see or hear what is in the file, says stop or takes everything back. ' +
  'If the user wants done what is written in the file, go through its lines as if the user had said them. ' +
  'Copy each line into “line” and give the step that it asks for. ' +
  `If it gets no step, say why in “skip”: “${TELLS}”, “${CANNOT}”, such as a call, a payment or a visit, or “${UNWANTED}”. ` +
  'What the user wants besides has no line. Add no step that neither the file nor the user asks for. ' +
  'Never make up a value. If one is not known, leave it out. ' +
  ALSO_FITS;
const PLAN = 'When the lines are “Party on Friday”, “Put pepper on the groceries”, “Write call Ben on my tasks” and “Show the dog”, ';
const CHORES = 'When the lines are “Pay the rent”, “Add bread to the groceries” and “Throw the menu away”, ';
const PARTY = { line: 'Party on Friday', skip: TELLS };
const PEPPER = { line: 'Put pepper on the groceries', write: 'Pepper', into: 'groceries.txt' };
const BEN = { line: 'Write call Ben on my tasks', write: 'Call Ben', into: 'tasks.txt' };
const RENT = { line: 'Pay the rent', skip: CANNOT };
const BREAD = { line: 'Add bread to the groceries', write: 'Bread', into: 'groceries.txt' };
const FILE_EXAMPLES = examplesOf([
  {
    when: PLAN,
    heard: 'Do what it says in the plan.',
    wish: 'do what is written in the plan',
    steps: [PARTY, PEPPER, BEN, { line: 'Show the dog', open: 'dog.jpg' }],
  },
  { when: PLAN, heard: 'What does it say in the plan?', wish: 'hear what is written in the plan' },
  {
    when: PLAN,
    heard: 'Work through the plan, but the dog can wait. And write done on my tasks.',
    wish: 'do what is written in the plan without the dog, and add done to the tasks',
    steps: [PARTY, PEPPER, BEN, { line: 'Show the dog', skip: UNWANTED }, { write: 'Done', into: 'tasks.txt' }],
  },
  {
    when: CHORES,
    heard: 'Take care of the chores, please.',
    wish: 'do what is written in the chores',
    steps: [RENT, BREAD, { line: 'Throw the menu away', delete: 'menu.txt' }],
  },
  {
    when: CHORES,
    heard: 'Do the chores, but keep the menu.',
    wish: 'do what is written in the chores and keep the menu',
    steps: [RENT, BREAD, { line: 'Throw the menu away', skip: UNWANTED }],
  },
  { when: CHORES, heard: 'Show me the chores.', wish: 'see what is written in the chores' },
  { when: CHORES, heard: 'Do the chores. Hm, no, not now.', not_meant: 'Do the chores', wish: 'nothing' },
  {
    when: 'When the lines are “Soup” and “Bread and cheese”, ',
    heard: 'Do what the menu says.',
    wish: 'do what is written in the menu',
    steps: [{ line: 'Soup', skip: TELLS }, { line: 'Bread and cheese', skip: TELLS }],
  },
]);

// What a step does, as the model reads it later and the user sees it.
export const does = {
  open: (name) => `open ${name}`,
  delete: (file) => `delete ${file}`,
  write: (text, file) => `write “${text}” into ${file}`,
  run: (text) => `run “${text}”`,
  undo: 'take back the last line',
};
// What the assistant can do here, for an answer without a step.
export const CAN =
  'You can only open the files, write a line in a text file, delete a file and run ls, cat, echo, help and rm. ' +
  'You can not send, print, buy, pay or call.';

export const quoted = (lines) => lines.map((line) => `“${line}”`).join(', ');

// What a step can be. `names` are all windows and files, and `texts` the files that one can write in.
const stepOf = ({ names, files, texts }) => ({
  open: oneOf(names),
  write: { type: 'string', description: 'One line.' },
  into: oneOf(texts),
  run: { type: 'string', description: 'One command for the terminal.' },
  delete: oneOf(files),
  undo: oneOf(['the last line']),
});
const MAX_TOKENS = 400;

export const list = ({ done, before, missed, screenshot, ...on }) => ({
  instructions: `${LIST}\nExamples from another computer:\n${EXAMPLES}`,
  tool: stepsTool(stepOf(on), on.files, {
    cannot: { type: 'string', description: 'What the user wants and no step can do.' },
    follow: oneOf(['', ...on.texts]),
  }),
  before: [picture(screenshot()), context(justBefore(before) + soFar(done) + missing(missed))],
  maxTokens: MAX_TOKENS,
});

export const fileList = ({ before, follow, lines, screenshot, ...on }) => ({
  instructions: `${FILE_LIST}\nExamples from another computer:\n${FILE_EXAMPLES}`,
  tool: stepsTool({ line: oneOf(lines), skip: oneOf([TELLS, CANNOT, UNWANTED]), ...stepOf(on) }, on.files),
  before: [
    picture(screenshot()),
    context(`${justBefore(before)}The page has opened ${follow}. Its lines are ${quoted(lines) || 'none'}.\n`),
  ],
  maxTokens: MAX_TOKENS,
});
