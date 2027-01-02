// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What the model is told while it works on the squares or the form: its task, its tools, and what became of each step. When a step
// isn't applied is decided by steps.mjs and agent.mjs.

export const RANGE = 1000;
export const MAX_TEXT = 60;

const COORDINATES = `x and y run from 0 to ${RANGE}, from the top left corner of the screen.`;

export const HOW_TO_ACT = `Always click with the click tool. ${COORDINATES} Do not describe what you do.`;
export const DUPLEX_GAMEPLAY = 'Always carry out the user request or play the active game with the act tool on the live screen frames. Coordinates x and y run from 0 to 640 and 0 to 480 from the top left corner of the screen. Do not describe what you do.';

export const CLICK_TOOL = {
  type: 'function',
  name: 'click',
  description: `Click the screen at x, y. ${COORDINATES}`,
  parameters: {
    type: 'object',
    properties: { x: { type: 'integer' }, y: { type: 'integer' } },
    required: ['x', 'y'],
  },
};

// The squares use this one and the form the other, because each task was tested with its own.
export const CLICK_POINT_TOOL = {
  type: 'function',
  name: 'click',
  description: `Click the screen at one point, [x, y]. ${COORDINATES}`,
  parameters: {
    type: 'object',
    properties: { coordinate: { type: 'array', items: { type: 'integer' }, minItems: 2, maxItems: 2 } },
    required: ['coordinate'],
  },
};

export const TYPE_TOOL = {
  type: 'function',
  name: 'type_text',
  description: 'Type text into a text field. It replaces what is in the field.',
  parameters: {
    type: 'object',
    properties: { field: { type: 'string', description: 'The label of the text field, as on the screen.' }, text: { type: 'string' } },
    required: ['field', 'text'],
  },
};

export const WAIT_TOOL = {
  type: 'function',
  name: 'wait',
  description: 'Stop clicking and wait until the user speaks again.',
  parameters: { type: 'object', properties: {} },
};

export const NEEDS = {
  click: `click needs x and y as two numbers from 0 to ${RANGE}`,
  click_point: `click needs coordinate as [x, y], two numbers from 0 to ${RANGE}`,
  type_text: `type_text needs the label of a field and a text of 1 to ${MAX_TEXT} characters`,
};

const NOT_APPLIED = {
  stale: (step) => `the screen changed before this ${step}.`,
  speaking: () => 'the user is speaking.',
  after_stop: () => 'the user pressed Stop.',
  finished: () => 'the request of the user is finished.',
  waiting: () => 'you called wait.',
  replaced: () => 'a newer plan has started.',
  spoken: () => 'the user spoke before this.',
  unasked: () => 'the user has not asked to send the form.',
  early: () => 'the form does not show yet what the user said.',
  dropped: (message) => message || 'the plan stopped before this step.',
  invalid: (needs) => `${needs}.`,
  wait: () => 'the steps before this were not finished.',
};

export const notApplied = (why, detail) =>
  why === 'kept'
    ? 'Not applied yet: the user went on speaking. It is applied before your next step, unless that is wait.'
    : `Not applied: ${NOT_APPLIED[why](detail)}`;

// What became of a step that was applied and has no words of its own.
export const OK = 'ok';
export const DONE = 'Done.';

// `clicked` holds the colour of each click, “3 squares” and “2 blue, 1 red”.
const count = (clicked, colour) => clicked.filter((hit) => hit === colour).length;
export const total = (clicked) => `${clicked.length} square${clicked.length > 1 ? 's' : ''}`;
export const colours = (clicked) => [...new Set(clicked)].map((colour) => `${count(clicked, colour)} ${colour}`).join(', ');

export const squares = {
  instructions:
    'You operate a computer screen for the user. You see the screen as images and you hear the user. ' +
    'When the user asks for a square, click the centre of that square. The squares move after a click. ' +
    'When they have moved, click the requested square at its new place without waiting to be asked again. ' +
    'When the user asks for another square, switch to it. ' +
    'When the user asks you to stop, talks about something else, or asks for something that is not on the screen, ' +
    'call the wait tool.',
  hit: (colour, times, all) => `You clicked the ${colour} square. Since the user last spoke you have clicked ${times}: ${all}.`,
  again: (times, all) =>
    'This conversation goes on from an earlier one. I said the first request you hear before, and since then ' +
    `you have clicked ${times} for it: ${all}. That request still stands, so go on with it.`,
  means: (colour) => `In what I say next I mean the ${colour} square.`,
  another: (colour) => `Not applied: the user means the ${colour} square.`,
  nothingHit: 'No square is at this point. Look at the screenshot again and click the centre of the square.',
};

// What the form says for itself, in the place of “Done.”
export const FORM_SENT = 'The form is sent. Nothing is left to do.';
export const FORM_READY = 'The form is ready, but not sent. Only the user can send it now.';
export const formNotSent = (why) => `Not sent. ${why}.`;

export const form = {
  instructions:
    'You operate a computer screen for the user. You see the screen as images and you hear the user. ' +
    'The screen shows a form. Answer with all the steps for what the user has just said, in order, with one tool call ' +
    'for each step. To fill in a text field, call the type_text tool with the label of that field and its text. ' +
    'To choose an option, click it. ' +
    'When the user corrects something, change it. Do only what the user has said. ' +
    'Leave a field empty when the user has not said what goes in it, and never make up a value. ' +
    'A full form is not a reason to send it. Click Send only after the user has said to send it. ' +
    'When you have done what the user said, call the wait tool and leave the rest to the user. ' +
    'Also call it when the user asks you to stop or talks about something else.',
  reminder:
    'If you have done everything the user said, call wait. Do not click Send unless the user said to send it, ' +
    'and do not make up what the user has not said.',
  nothingHit:
    'Nothing changed. Look at the screenshot again. If you have done everything the user said, call wait.',
};

export * as voice from './voice.mjs';
