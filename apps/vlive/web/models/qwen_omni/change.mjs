// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { parseCall } from './calls.mjs';

// Made up as well. They show that a name, a city or a size that is only mentioned is not a change.
const CHANGE_EXAMPLES = [
  ['Enough about the city, the name is Rosa.', 'Name', 'Rosa'],
  ['Das mit Köln lassen wir, nimm Hamburg.', 'City', 'Hamburg'],
  ['别管别的，尺码要小号。', 'Size', 'Small'],
  ['Stop, stop. And make it a medium.', 'Size', 'Medium'],
  ["No, wait, it's Karl with a K.", 'Name', 'Karl'],
  ['Add my surname as well, Vogel.', 'nothing'],
  ["Don't write Boston yet.", 'nothing'],
  ['Espera, el nombre lo escribo yo.', 'nothing'],
  ['等等，先别写广州。', 'nothing'],
  ['Was it small or medium? Let me check.', 'nothing'],
  ['Not the large one, please.', 'nothing'],
  ["Arrête, Julie m'appelle.", 'nothing'],
  ["That's enough, thank you.", 'nothing'],
  ["Send it. No, wait, don't.", 'nothing'],
];

// Asked after a stop, while nothing moves: what does the same sentence still want in the order form?
export const changing = {
  instructions:
    'A user talks to an assistant that fills in a T-shirt order form for them. The form has three fields: Name, City ' +
    'and Size. You hear what the user has just said, in any language. Do not carry it out. Only write down the new ' +
    'content that the user asks the assistant to put into the form now. Often there is none. Then the field is ' +
    'nothing: when the user says what not to write, wants to write it themselves, only adds to what is there, still ' +
    'has to think or ask, only mentions a name, a city or a size, or only wants the assistant to stop. Call the ' +
    'change tool once.\n\nExamples:\n' +
    CHANGE_EXAMPLES.map(([said, field, value]) => `"${said}" is ${value ? `${field}: ${value}` : field}`).join('\n'),
  tool:
    '{"type": "function", "function": {"name": "change", "description": "Write down the new content that the user ' +
    'wants in the form.", "parameters": {"type": "object", "required": ["heard", "field"], "properties": {"heard": ' +
    '{"type": "string", "description": "What the user said, word for word."}, "field": {"type": "string", "enum": ' +
    '["Name", "City", "Size", "nothing"], "description": "The field that gets new content, or nothing."}, "value": ' +
    '{"type": "string", "description": "The new content, as the user says it. For Size one of Small, Medium, Large. ' +
    'Leave it out for nothing."}}}}}',
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['heard', 'field'],
    properties: {
      heard: { type: 'string', maxLength: 200 },
      field: { type: 'string', enum: ['Name', 'City', 'Size', 'nothing'] },
      value: { type: 'string', maxLength: 60 },
    },
  },
  maxTokens: 200,
  read(text, parse = parseCall) {
    const { heard, field = 'nothing', value } = parse(text, 'change');
    // Sometimes the model names the field and then says "nothing" as its new content. Over noise it can also repeat one
    // of the examples instead of what it heard, so nothing is taken from those.
    const none = [field, value].includes('nothing') || typeof value !== 'string' || CHANGE_EXAMPLES.some(([said]) => said === heard);
    return none ? { heard } : { heard, field, value };
  },
};
