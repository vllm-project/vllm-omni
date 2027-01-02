// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// What did the user say for the order form? The page compares it with what the boxes show.

// Made up as well. They show the form of the answer, and that a word is only unclear if nobody could sort it.
const RECALL_EXAMPLES = [
  ['Lyon, Karl, large.', { name: 'Karl', city: 'Lyon', size: 'large' }],
  ['I am Paige, I live in Milan.', { name: 'Paige', city: 'Milan' }],
  ["The city's wrong, that should be Quito, not Lima.", { city: 'Quito' }],
  ["Oh no, it's Anya, not Tanya.", { name: 'Anya' }],
  ['Could I have that in medium instead?', { size: 'medium' }],
  ['Geneva, Brooklyn, medium.', { unclear: 'Geneva, Brooklyn', size: 'medium' }],
  ['Carson, and a small one. Yes, send it.', { unclear: 'Carson', size: 'small', send: 'yes' }],
  ['And her name, that is', {}],
  ["My cousin Ingrid could do with a small, she's up in Bergen.", { name: 'Ingrid', city: 'Bergen', size: 'small' }],
];

const recallLines = ({ name = '-', city = '-', unclear = '-', size = '-', send = 'no' }) =>
  `name: ${name}\ncity: ${city}\nunclear: ${unclear}\nsize: ${size}\nsend: ${send}`;

const VALID_SIZES = new Set(['small', 'medium', 'large', '-']);
const VALID_SENDS = new Set(['yes', 'no']);
const FORBIDDEN_FIRST = new Set(['-', ' ', '\n', ',', ':', ';', '(', ')', '<', '>', '"', '!', '?', '.']);
const FORBIDDEN_INNER = new Set([' ', '\n', ',', ':', ';', '(', ')', '<', '>', '"', '!', '?']);

export function isValidRecallField(value, maxExtraWords = 4, allowComma = false, allowDash = true) {
  if (typeof value !== 'string' || !value) return false;
  if (value === '-') return allowDash;
  const parts = value.split(' ');
  if (parts.length < 1 || parts.length > 1 + maxExtraWords) return false;
  for (let idx = 0; idx < parts.length; idx += 1) {
    const rawPart = parts[idx];
    const word = allowComma && idx < parts.length - 1 && rawPart.endsWith(',') ? rawPart.slice(0, -1) : rawPart;
    if (word.length < 1 || word.length > 25 || FORBIDDEN_FIRST.has(word[0])) return false;
    if ([...word.slice(1)].some((ch) => FORBIDDEN_INNER.has(ch))) return false;
  }
  return true;
}

// Without it the model writes some Chinese names in Latin letters. With it, it makes a few more mistakes in English.
// Evaluated per request (OPINION.md Bug #6 fix) so runtime locale changes take effect without reloading modules.
const inTheirLetters = () =>
  String(globalThis.navigator?.language ?? '').toLowerCase().startsWith('zh')
    ? " Write the name and the city the way the user says them, in the letters of the user's own language: “我叫赵雷” is 赵雷, not Zhao Lei. " +
      'The size is always small, medium or large.'
    : '';

const RECALL_EXAMPLES_TEXT = RECALL_EXAMPLES.map(([said, written]) => `“${said}”\n${recallLines(written)}`).join('\n\n');

const RECALL_PREFIXES = ['name: ', 'city: ', 'unclear: ', 'size: ', 'send: '];

export const recalling = {
  get instructions() {
    return (
      'A user fills in a T-shirt order form by talking to an assistant. You hear what the user has just said, in any ' +
      'language. Do not carry it out. Write down only what the user has just said. ' +
      'If the user corrects themselves, the last version counts. The form may already hold something wrong. Then write ' +
      'down what it should say instead, also when the user asks for it as question: “Quito, not Lima” is Quito. ' +
      'People often leave out which word is the name and which is the city. Then sort the words as a person would: Oslo is a city and Karl is a name, so “Oslo, Karl” is clear. ' +
      'If only one of two words can be the city, the other one is the name. Only when nobody could tell which word is the ' +
      'name and which is the city, the words are unclear.\n' +
      'name: only the name itself that goes on the order, or -\ncity: only the city itself, or -\n' +
      'unclear: words that could just as well be the name as the city, or -\nsize: small, medium, large, or -\n' +
      'send: yes if the user tells the assistant to send, submit or place the order now, or no\n' +
      'Put - for everything the user has not said, also when there are no clear words or the words are not about the ' +
      `order. Words that are unclear do not go into name or city as well.${inTheirLetters()}\n\nExamples:\n${RECALL_EXAMPLES_TEXT}`
    ).replace('for it as question:', 'for it as a question:');
  },
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['name', 'city', 'unclear', 'size', 'send'],
    properties: {
      name: { type: 'string' },
      city: { type: 'string' },
      unclear: { type: 'string' },
      size: { type: 'string', enum: ['small', 'medium', 'large', '-'] },
      send: { type: 'string', enum: ['yes', 'no'] },
    },
  },
  maxTokens: 120,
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
      const [name, city, unclear, size, send] = [
        obj?.name ?? obj?.Name,
        obj?.city ?? obj?.City,
        obj?.unclear,
        obj?.size ?? obj?.Size,
        obj?.send,
      ];
      if (
        !isValidRecallField(name, 4, false) ||
        !isValidRecallField(city, 4, false) ||
        !isValidRecallField(unclear, 6, true) ||
        !VALID_SIZES.has(size) ||
        !VALID_SENDS.has(send)
      ) {
        throw new Error('the answer has another form');
      }
      return { Name: name, City: city, unclear, Size: size, send };
    }
    const rawLines = text.split('\n');
    if (rawLines.length !== 5 || !rawLines.every((line, i) => line.startsWith(RECALL_PREFIXES[i]))) {
      throw new Error('the answer has another form');
    }
    const values = rawLines.map((line, i) => line.slice(RECALL_PREFIXES[i].length));
    const [name, city, unclear, size, send] = values;
    if (
      !isValidRecallField(name, 4, false) ||
      !isValidRecallField(city, 4, false) ||
      !isValidRecallField(unclear, 6, true) ||
      !VALID_SIZES.has(size) ||
      !VALID_SENDS.has(send)
    ) {
      throw new Error('the answer has another form');
    }
    return { Name: name, City: city, unclear, Size: size, send };
  },
};
