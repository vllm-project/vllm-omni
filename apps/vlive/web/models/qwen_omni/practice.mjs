// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// The practice page: which steps the user wants on it.

import { context, examplesOf, HOW_TO_ANSWER, justBefore, missing, oneOf, soFar, stepsTool } from './listing.mjs';

const LIST =
  'A user talks to an assistant that operates a web page. You hear what the user said. ' +
  HOW_TO_ANSWER +
  'Write the wish as one plain request, also when the user only hints at it by saying what is missing, wanted or forgotten ' +
  'here, or who brings, makes or takes care of something for it. ' +
  'It does not matter whether that is said to the assistant. ' +
  'Then list the steps on this page that this wish needs, in order. ' +
  'A step presses a button or adds a text: it is typed into a text field and the button of that field is pressed. ' +
  'If the user says stop, cancels it or takes everything back, the list is empty. ' +
  'It is also empty for a question, a remark or thinking aloud. ' +
  'Add no step that the user has not asked for, and never make up a value. ' +
  'If something can only be chosen after another step has changed the page, list only the steps that are possible now. ' +
  'You will be asked again. ' +
  'List in “also_fits” every other button that the words of the user fit just as well as the one that you have listed. ' +
  'Otherwise “also_fits” is empty.\n' +
  'Examples from another page, with the buttons “Lunch” and “Dinner”, a text field “Guests” with its button ' +
  '“Add guest”, a text field “Drinks” with its button “Add drink”, and the buttons “Invite by mail” and ' +
  '“Invite by phone”:\n';
const EXAMPLES = examplesOf([
  {
    heard: 'Lunch, uh, no, make it dinner, and add Tom and Mia.',
    not_meant: 'Lunch',
    wish: 'have dinner and add Tom and Mia to the guests',
    steps: [
      { press: 'Dinner' },
      { add: 'Tom', to: 'Guests' },
      { add: 'Mia', to: 'Guests' },
    ],
  },
  { heard: 'We still need Ben.', wish: 'add Ben to the guests', steps: [{ add: 'Ben', to: 'Guests' }] },
  { heard: 'Oh, I forgot Kim!', wish: 'add Kim to the guests', steps: [{ add: 'Kim', to: 'Guests' }] },
  { heard: 'Oh, I forgot my umbrella.', wish: 'nothing' },
  { heard: 'Paul said he takes Ruth along.', wish: 'add Ruth to the guests', steps: [{ add: 'Ruth', to: 'Guests' }] },
  { heard: 'Ben still needs a new coat.', wish: 'nothing' },
  { heard: 'Grandma is doing the punch.', wish: 'add punch to the drinks', steps: [{ add: 'punch', to: 'Drinks' }] },
  { heard: 'Grandma is doing her taxes.', wish: 'nothing' },
  { heard: 'The juice is missing.', wish: 'add juice to the drinks', steps: [{ add: 'juice', to: 'Drinks' }] },
  { heard: 'My phone is missing.', wish: 'nothing' },
  {
    heard: 'My aunt brings Ida, and, um, Leo, no, only Ida.',
    not_meant: 'and, um, Leo',
    wish: 'add Ida to the guests',
    steps: [{ add: 'Ida', to: 'Guests' }],
  },
  {
    heard: 'Put Nina down. Nina? No, Lena.',
    not_meant: 'Put Nina down. Nina? No',
    wish: 'add Lena to the guests',
    steps: [{ add: 'Lena', to: 'Guests' }],
  },
  { heard: 'Invite them now, please.', wish: 'invite the guests', steps: [{ press: 'Invite by mail' }], also_fits: ['Invite by phone'] },
  { heard: 'Invite them by phone.', wish: 'invite the guests by phone', steps: [{ press: 'Invite by phone' }] },
  { heard: 'Invite them. Oh, wait, not yet.', not_meant: 'Invite them', wish: 'nothing' },
]);

// What a step does, as the model reads it later and the user sees it.
export const does = {
  write: (text, field) => `write “${text}” into ${field}`,
  press: (button) => `press “${button}”`,
};
// What the assistant can do here, for an answer without a step.
export const CAN = 'You can only press the buttons and fill in the text fields of this page.';

// `things` is what one can use on the page, in its order. A text field can have a button of its own.
export function list({ things, fields, buttons, done, before, missed }) {
  const add = fields.length && { add: { type: 'string' }, to: oneOf(fields) };
  const seen = things
    .map(({ name, field, own }) => `${field ? 'text field' : 'button'} “${name}”${own && ` with its button “${own}”`}`)
    .join('; ');
  return {
    instructions: LIST + EXAMPLES,
    tool: stepsTool({ ...add, press: oneOf(buttons) }, buttons),
    before: [context(`On the page, in this order: ${seen}.\n${justBefore(before)}${soFar(done)}${missing(missed)}`)],
    maxTokens: 400,
  };
}
