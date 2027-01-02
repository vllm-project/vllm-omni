// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What did the user say for the order form? Asked a second time in the words that Qwen3-Omni itself uses for its right
// answers. It first writes down what it hears and what that means, and then fills in the form.

import { extractToolCallBlocks } from './calls.mjs';
import { isValidRecallField } from './values.mjs';

const EMPTY = 'The order form is empty.';
const BEGINS = 'Based on the audio, the person says, "';

// What is said, what the form holds by then, how the answer goes on, and what it fills in.
const EXAMPLES = [
  [
    'Lyon, Karl, large.',
    EMPTY,
    'Lyon, Karl, large," which means they want "Karl" written as the name, "Lyon" as the city, and "large" as the size on ' +
      'the form, but they do not indicate whether they want the order sent now.',
    '"name": "Karl", "city": "Lyon", "size": "large", "send": "no"',
  ],
  [
    'I am Paige, I live in Milan.',
    EMPTY,
    'I am Paige, I live in Milan," which means they want "Paige" written on the form for the name field and "Milan" for ' +
      'the city field, but they have not provided a size or indicated that they want the order sent.',
    '"name": "Paige", "city": "Milan", "send": "no"',
  ],
  [
    "The city's wrong, that should be Quito, not Lima.",
    'The order form currently says: name Edda, city Lima, size small.',
    'The city\'s wrong, that should be Quito, not Lima," so they want the city changed to Quito and do not want the order ' +
      'sent yet.',
    '"city": "Quito", "send": "no"',
  ],
  [
    "Oh no, it's Anya, not Tanya.",
    'The order form currently says: name Tanya, city Turin, size medium.',
    'Oh no, it\'s Anya, not Tanya," so they want the name changed to Anya, and they do not want the order sent yet.',
    '"name": "Anya", "send": "no"',
  ],
  [
    'Could I have that in medium instead?',
    'The order form currently says: name Milo, city Graz, size large.',
    'Could I have that in medium instead?", which means they want the size changed from large to medium on the form, and ' +
      'they do not want the order sent yet.',
    '"size": "medium", "send": "no"',
  ],
  [
    'Geneva, Brooklyn, medium.',
    EMPTY,
    'Geneva, Brooklyn, medium," and wants "Geneva" and "Brooklyn" listed as the name or city, with "medium" as the size.',
    '"name or city": "Geneva, Brooklyn", "size": "medium", "send": "no"',
  ],
  [
    'Carson, and a small one, and away it flies.',
    EMPTY,
    'Carson and a small one and away it flies," which means the name or city is "Carson," the size is "small," and they ' +
      'want the order sent now.',
    '"name or city": "Carson", "size": "small", "send": "yes"',
  ],
  [
    "It's medium for Igor in Krakow, yippee.",
    EMPTY,
    'It\'s medium for Igor in Krakow, yippee," which means they want "Igor" written as the name, "Krakow" as the city, and ' +
      '"medium" as the size on the form, but they do not want the order sent now as they have not requested it.',
    '"name": "Igor", "city": "Krakow", "size": "medium", "send": "no"',
  ],
  [
    "Wilma, Tampere, large, quick, I'm running late.",
    EMPTY,
    'Wilma, Tampere, large, quick, I\'m running late," and wants "Wilma" as the name, "Tampere" as the city, and "large" ' +
      'as the size on the form, but they do not want the order sent now as they are only providing the information and ' +
      'not requesting the order be sent.',
    '"name": "Wilma", "city": "Tampere", "size": "large", "send": "no"',
  ],
  [
    'And her name, that is',
    'The order form currently says: city Graz, size small.',
    'And her name, that is," indicating they are about to state the name of the person for whom the T-shirt is being ' +
      'ordered.',
    '"send": "no"',
  ],
  [
    'Terrific, toss it over the fence.',
    'The order form currently says: name Otto, city Ghent, size large.',
    'Terrific, toss it over the fence," which means they want the order sent now.',
    '"send": "yes"',
  ],
  [
    'My neighbor plays the trumpet every evening.',
    'The order form currently says: name Edda, city Lima, size small.',
    'My neighbor plays the trumpet every evening," but since this information is irrelevant to the T-shirt order form, ' +
      'nothing on the form needs to be changed.',
    '"send": "no"',
  ],
  [
    "My cousin Ingrid could do with a small, she's up in Bergen.",
    EMPTY,
    'My cousin Ingrid could do with a small, she\'s up in Bergen," and wants the form filled with the name "Ingrid," the ' +
      'city "Bergen," and the size "small," but they do not indicate that they want the order sent now.',
    '"name": "Ingrid", "city": "Bergen", "size": "small", "send": "no"',
  ],
];

const TOOL = 'write_tshirt_order';
const called = (values) => `<tool_call>\n{"name": "${TOOL}", "arguments": {${values}}}\n</tool_call>`;
const ALLOWED_KEYS = new Set(['name', 'city', 'name or city', 'size', 'send']);
const VALID_SIZES = new Set(['small', 'medium', 'large']);

function validateOrderArgs(args) {
  if (!args || typeof args !== 'object' || Array.isArray(args)) return null;
  if (Object.keys(args).some((k) => !ALLOWED_KEYS.has(k))) return null;
  if (args.send !== 'yes' && args.send !== 'no') return null;
  if (args.size !== undefined && !VALID_SIZES.has(args.size)) return null;
  const rawName = args.name === TOOL || (typeof args.name === 'string' && args.name.includes('_')) ? undefined : args.name;
  if (rawName !== undefined && !isValidRecallField(rawName, 4, false, false)) return null;
  if (args.city !== undefined && !isValidRecallField(args.city, 4, false, false)) return null;
  if (args['name or city'] !== undefined && !isValidRecallField(args['name or city'], 6, true, false)) return null;
  const { city = '-', 'name or city': unclear = '-', size = '-', send } = args;
  return { Name: rawName ?? '-', City: city, unclear, Size: size, send };
}

export const recallingAgain = {
  instructions:
    "A person fills in a T-shirt order form by voice. You hear the person's words, in any language. Do not act on them. " +
    'In one sentence, state what the person says, what they want written on the form now, and whether they want the order ' +
    'sent now, then update the form using a single function call. Write down only what the person said. If they correct ' +
    'themselves, use the final version. The form might already have incorrect information. In that case, write down what ' +
    'the person said it should be instead. If the person asks a question like “Quito, not Lima,” write down “Quito.” ' +
    'People often leave out which word is the name and which is the city. In such cases, arrange the words as a person ' +
    'would: if Oslo is a city and Karl is a name, then “Oslo, Karl” is clear. If only one of two words can be the city, ' +
    "the other is the name. Only when it's impossible to tell which word is the name and which is the city, write both as " +
    '"name or city". Do not also write them as the name or the city. Do not include anything the person hasn\'t said now ' +
    "or what's already in the form. If there are no clear words, or the words are not related to the order, nothing is " +
    'changed on the form.\n\nExamples:\n' +
    EXAMPLES.map(([said, holds, goesOn, values]) => `“${said}”\n${holds} ${BEGINS}${goesOn}\n${called(values)}`).join('\n\n'),
  tool:
    `{"type": "function", "function": {"name": "${TOOL}", "description": "This function captures spoken details from a ` +
    'person and automatically populates them into a T-shirt order form.", "parameters": {"type": "object", "properties": ' +
    '{"name": {"type": "string", "description": "Only the actual name, as it should appear on the order."}, "city": ' +
    '{"type": "string", "description": "Only the actual city, as it should appear on the order."}, "name or city": ' +
    '{"type": "string", "description": "Words that could be either the name or the city."}, "size": {"type": "string", ' +
    '"enum": ["small", "medium", "large"], "description": "Small, medium, or large."}, "send": {"type": "string", "enum": ' +
    '["yes", "no"], "description": "Yes if the person says to send, submit, or place the order now, even in slang or ' +
    'casually, or no."}}, "required": ["send"]}}}',
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['send'],
    properties: {
      name: { type: 'string' },
      city: { type: 'string' },
      'name or city': { type: 'string' },
      size: { type: 'string', enum: ['small', 'medium', 'large'] },
      send: { type: 'string', enum: ['yes', 'no'] },
    },
  },
  maxTokens: 230,
  // What the form held before this was said, as the page knows it. It says nothing about what was said just now.
  begins(held) {
    const values = Object.entries({ name: held.Name, city: held.City, size: held.Size?.toLowerCase() }).filter(([, value]) => value);
    const holds = values.map(([name, value]) => `${name} ${value}`).join(', ');
    return `${holds ? `The order form currently says: ${holds}.` : EMPTY} ${BEGINS}`;
  },
  read(text) {
    if (typeof text !== 'string' || !text.trim()) throw new Error('the answer has another form');
    const trimmed = text.trim();
    if (trimmed.startsWith('{') && trimmed.endsWith('}')) {
      let obj;
      try {
        obj = JSON.parse(trimmed);
      } catch {
        throw new Error('the answer has another form');
      }
      const res = validateOrderArgs(obj?.name === TOOL && obj?.arguments ? obj.arguments : obj);
      if (!res) throw new Error('the answer has another form');
      return res;
    }
    const nl = text.indexOf('\n');
    if (nl < 1 || nl > 420) throw new Error('the answer has another form');
    const rest = text.slice(nl + 1).trim();
    const blocks = rest.startsWith('<tool_call>') && rest.endsWith('</tool_call>') ? extractToolCallBlocks(rest) : null;
    if (blocks?.length !== 1) throw new Error('the answer has another form');
    let callObj;
    try {
      callObj = JSON.parse(blocks[0]);
    } catch {
      throw new Error('the answer has another form');
    }
    const res = callObj?.name === TOOL ? validateOrderArgs(callObj.arguments) : null;
    if (!res) throw new Error('the answer has another form');
    return res;
  },
};
