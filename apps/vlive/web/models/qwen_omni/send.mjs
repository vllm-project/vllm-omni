// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { containsTokenSequence, normalizeTokens } from '../../lib/text.mjs';
import { functionTool, listed } from './calls.mjs';

// Does the user want the order sent now?

const examplesOf = (kinds) =>
  Object.entries(kinds)
    .flatMap(([kind, sentences]) => sentences.map((sentence) => `"${sentence}" is ${kind}`))
    .join('\n');

const SEND_EXAMPLES = {
  send: [
    'Perfect, ship it.',
    'Put the city down as Oslo and then let it go.',
    'Um, so, I think, yeah, do submit that.',
    '就这样，下单吧。',
    'Sí, así está bien, mándalo.',
  ],
  not_send: [
    'The size should be medium.',
    'Oh, that looks lovely.',
    'Hold it, my wife wants to check the city first.',
    'Did you send Grandma the photos?',
    'What happens if I press that button?',
    '还没好，先别提交。',
    "Oslo, please. I'll place the order myself later.",
    'Perfect so far, just keep going.',
    'Small, for Edith, in Hanover, and thanks ever so much, sunshine.',
  ],
};

export const sending = {
  instructions:
    'A user fills in an order form by talking to an assistant. You hear what the user has just said, in any language. ' +
    'Do not carry it out. Only say whether the user wants the order sent now. ' +
    'Go by what the user means, not by single words. Call the request tool once.\n\nExamples:\n' +
    examplesOf(SEND_EXAMPLES),
  kinds: {
    send:
      'the user tells the assistant to send, submit or place the order now, or to go ahead with it, ' +
      'also together with a change.',
    not_send:
      'anything else, such as only a change, a remark, a question, words to somebody else, words that only tell the ' +
      'assistant to carry on or keep going, or the user wants to wait. A thank-you, a nickname or a cheerful word at ' +
      'the end of an order says nothing about sending. Also noise, music, babbling, a single word that says nothing about ' +
      'sending, or when you do not hear clear words. Also when you are not sure.',
  },
  exact: true,
  isAddress: (heard) =>
    ['sent to', 'shipped to', 'delivered to', 'mailed to'].some((phrase) => containsTokenSequence(heard, phrase)) &&
    !normalizeTokens(heard).some((tok) => tok === 'send' || tok === 'submit'),
};

// “That's everything” is no wish to send yet, but it easily passes for one. This second question knows the difference. By
// itself it misses wishes in slang, so only its answer “finished” counts. The same order stands there with and without the
// last words, because otherwise the model takes every complete order for finished.
const FINISHED_EXAMPLES = [
  ['Perfect, ship it.', 'send'],
  ['Put the city down as Oslo and then let it go.', 'send'],
  ['Um, so, I think, yeah, do submit that.', 'send'],
  ['就这样，下单吧。', 'send'],
  ['Sí, así está bien, mándalo.', 'send'],
  ['The size should be medium.', 'not_send'],
  ['Oh, that looks lovely.', 'not_send'],
  ['Hold it, my wife wants to check the city first.', 'not_send'],
  ['Did you send Grandma the photos?', 'not_send'],
  ['What happens if I press that button?', 'not_send'],
  ['还没好，先别提交。', 'not_send'],
  ['Medium, for Otis, in Tampere.', 'not_send'],
  ["Medium, for Otis, in Tampere, and that's everything.", 'finished'],
  ["Okay, I think you've got it all now.", 'finished'],
  ['大号，叫小林，寄到西安。', 'not_send'],
  ['大号，叫小林，寄到西安，全说完了。', 'finished'],
  ['The city is done, now the size.', 'not_send'],
  ["Oslo, please. I'll place the order myself later.", 'not_send'],
  ['Perfect so far, just keep going.', 'not_send'],
  ['Small, for Edith, in Hanover, and thanks ever so much, sunshine.', 'not_send'],
  ['中号，叫老陈，寄到昆明，嗯，好，谢谢啊。', 'not_send'],
];

export const finishing = {
  instructions:
    'A user fills in an order form by talking to an assistant. You hear what the user has just said, in any language. ' +
    'Do not carry it out. Only say whether the user wants the order sent now, has only finished, or neither. ' +
    'Go by what the user means, not by single words. Call the request tool once.\n\nExamples:\n' +
    listed(FINISHED_EXAMPLES, '\n'),
  kinds: {
    send: sending.kinds.send,
    finished: "the user says that the order is complete or that there is nothing more to say, but doesn't ask to send it.",
    not_send: sending.kinds.not_send,
  },
  exact: true,
};

const SHALL_I_SEND = 'Shall I send the order now?';
const REPLIES = {
  send: ['Yes.', 'Oh, by all means, my dear.', 'Natürlich.'],
  not_send: [
    'No, thank you, later.',
    'Yes, but put a large there first.',
    'What was that?',
    "Hold the line, somebody's calling me.",
    '还没有。',
  ],
};

// What the page itself asks the user, and the question about the reply. There a single "yes" counts.
export const agreeing = {
  to: SHALL_I_SEND,
  instructions:
    `A user fills in an order form by talking to an assistant. The assistant has just asked: "${SHALL_I_SEND}" You hear ` +
    "the user's answer, in any language. Do not carry it out. Only say whether the user agrees that the order is sent " +
    'now. Go by what the user means, not by single words. Call the request tool once.\n\nExamples:\n' +
    examplesOf(REPLIES),
  kinds: {
    send:
      'the user agrees to sending the order now, in whatever words, also with a single word or a sound that means yes.',
    not_send:
      'anything else: no, not yet, wait, a question, a change, a yes to something else, words to somebody else, noise, ' +
      'or when you do not hear clear words. Also when you are not sure.',
  },
  exact: true,
};

const ANSWERS = [
  ['Yes.', 'send'],
  ['Oh, by all means, my dear.', 'send'],
  ['Natürlich.', 'send'],
  ['No, thank you, later.', 'not_send'],
  ['Yes, but put a large there first.', 'not_send'],
  ['What was that?', 'no_answer'],
  ["Hold the line, somebody's calling me.", 'no_answer'],
  ['还没有。', 'not_send'],
  ['Um, well.', 'no_answer'],
  ['Yes, Grandpa, the door is open.', 'no_answer'],
  ['Yeah, I paid the plumber on Tuesday.', 'no_answer'],
  ['Yes, Nora Bell speaking.', 'no_answer'],
  ["Yes, that's perfect, off you go.", 'send'],
  ['嗯，让我想想。', 'no_answer'],
];
const ANSWER_KINDS = {
  send:
    'the user agrees to sending the order now, in whatever words, also with a single word or a sound that means yes.',
  not_send: 'the user says no, not now, later, or wants a change first.',
  no_answer:
    'anything else, because the user has not answered yet: a sound such as um, a question back, wait, thinking aloud, a ' +
    'yes to something else, words to somebody else, noise, or when you do not hear clear words. Also when you are not sure.',
};

// The same question with a third answer: after an "um" or words to somebody else the page's question stays open. The model
// first writes down what it has heard. On 109 new replies that was much better than `agreeing` on the small model.
export const replying = {
  to: SHALL_I_SEND,
  instructions:
    `A user fills in an order form by talking to an assistant. The assistant has just asked: "${SHALL_I_SEND}" You hear ` +
    "the user's answer, in any language. Do not carry it out. Only say whether the user agrees that the order is sent " +
    'now, says no, or has not answered yet. Go by what the user means, not by single words: a yes that goes on about ' +
    'something other than the order answers somebody else. Call the request tool once.\n\nExamples:\n' +
    ANSWERS.map(([says, kind]) => `{"says": "${says}", "kind": "${kind}"}`).join('\n'),
  kinds: ANSWER_KINDS,
  tool: functionTool('request', 'Say what kind of request the user made.', {
    says: { type: 'string', description: 'what the user said, word for word' },
    kind: {
      type: 'string',
      enum: Object.keys(ANSWER_KINDS),
      description: Object.entries(ANSWER_KINDS)
        .map(([kind, meaning]) => `${kind}: ${meaning}`)
        .join(' '),
    },
  }),
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['says', 'kind'],
    properties: {
      says: { type: 'string', maxLength: 160 },
      kind: { type: 'string', enum: Object.keys(ANSWER_KINDS) },
    },
  },
  maxTokens: 120,
};
