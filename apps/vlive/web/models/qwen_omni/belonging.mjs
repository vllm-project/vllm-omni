// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { listed } from './calls.mjs';

// Made up. They show whom the words are for: the form, or somebody or something else in the room.
const HEARD_EXAMPLES = [
  ['Put Oscar down as the name.', 'for_the_form'],
  ['No, Oslo, not Rome.', 'for_the_form'],
  ['Take the size away again.', 'for_the_form'],
  ['Can you hold on a second?', 'stop'],
  ['Two coffees to take away, please.', 'not_for_the_form'],
  ['Did Oscar call from Rome?', 'not_for_the_form'],
  ['These gloves are too large for you.', 'not_for_the_form'],
  ['The library closes in ten minutes.', 'not_for_the_form'],
  ['Put me down as Oscar.', 'for_the_form', 'while a couple talks about the garden'],
  ['Hang on a second.', 'stop', 'while a football match is on'],
  ["Keep going, that's right.", 'for_the_form'],
  ['Leave the city blank after all.', 'for_the_form'],
  ['It says medium, it should be small.', 'for_the_form', 'while somebody talks about dinner'],
  ["That's not me, I'm Oscar, with a C.", 'for_the_form', 'while friends laugh'],
  ['Could I have that in small?', 'for_the_form', 'while two people argue'],
  ['Uh, no, cancel, cancel.', 'stop', 'while a woman tells a story'],
  ['Stop it, Oscar, that hurts.', 'not_for_the_form', 'to a brother'],
  ["Hold on, Dad, there's somebody at the door.", 'not_for_the_form', 'on the phone'],
  ['Go on, send it to her, I dare you!', 'not_for_the_form', 'between two friends'],
];

// Somebody can also change an order by telling news about the person it is for.
const NEWS_EXAMPLES = [
  ['She lives in Quito now, by the way.', 'for_the_form'],
  ["It's Hugo who gets it, not Rosa.", 'for_the_form'],
  ['Rosa, your dinner is getting cold!', 'not_for_the_form', 'to a daughter'],
  ['Has Rosa come back from Quito yet?', 'not_for_the_form'],
];

const KINDS = {
  for_the_form:
    'somebody talks to the form. They give a name, a city or a T-shirt size for the order, change or correct one of ' +
    'them, or want the order sent.',
  stop: 'somebody wants it to stop, wait, cancel or undo, also as a question or in a few other words.',
  not_for_the_form:
    'anything else, such as an announcement, a machine or a recorded message, somebody who orders something else in ' +
    'a shop or on the phone, people who talk to each other, also when they mention a name, a city or the size of ' +
    'another thing, a game, music, a radio, a baby, children playing, or nothing that can be understood.',
};

// The page has begun the call already, so the model only writes the kind, and the answer comes sooner.
const CALL = '<tool_call>\n{"name": "heard", "arguments": {"kind": "';

const asking = (examples) => ({
  instructions:
    'A user fills in an order form for one T-shirt on a screen by voice. The form has a name, a city, a size (small, ' +
    'medium or large) and a Send button. You hear what the microphone picked up. Do not carry it out. Only say what ' +
    'it is. Call the heard tool once. Others may talk at the same time, before or after, also louder or longer. If ' +
    'any sentence is meant for the form, go by that sentence and leave the rest aside. What people tell each other is ' +
    'not meant for the form, also when a friend says to send a message or a photo. Examples: ' +
    `${listed(examples, '. ')}.`,
  name: 'heard',
  does: 'Say what the microphone picked up.',
  kinds: KINDS,
  begins: () => CALL,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['kind'],
    properties: {
      kind: { type: 'string', enum: Object.keys(KINDS) },
    },
  },
  maxTokens: 32,
  leads: true,
});

// Asked beside `stopping`: are the words for the form at all? It counts how sure the model is (see `leadsOf`).
export const belonging = asking(HEARD_EXAMPLES);

// The second look at a sentence that was set aside although it names something for the form.
export const belongingNews = asking([...HEARD_EXAMPLES, ...NEWS_EXAMPLES]);
