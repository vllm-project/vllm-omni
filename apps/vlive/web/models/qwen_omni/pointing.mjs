// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { parseCall } from './calls.mjs';

const NUMBERS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'];
const clicks = (times, more = '') => `${NUMBERS[times] ?? times} ${more}click${times === 1 ? '' : 's'}`;

// Which square does the user mean, and does it repeat the last request?
// Asked with examples and clearer names, in Chinese. The question before, in English and without examples, got 1,098 of
// 1,185 recorded English sentences right, this one 1,137 (the compressed model 1,093 and 1,128). The compressed model
// does as well with this question in English, so the language isn't what helps it.
// The last four examples came later: with them and the shorter word rule, 234 instead of 205 of 300 hard new sentences
// were right with the compressed model, and 231 instead of 202 with the full one.
// In English it says: A user talks to an assistant that clicks coloured squares on a screen: red, blue, green and yellow.
// You are told what the user asked for last, and then you hear what they say now. Do not carry it out. Call the sentence
// tool once and only say what you heard. If the user corrects themselves, the last version counts.
const TASK =
  '用户用语音让助手点击屏幕上的彩色方块:红、蓝、绿、黄。' +
  '先告诉你用户上一次的请求,然后你会听到用户现在说的话。' +
  '不要执行。只调用一次 sentence 工具,只说明你听到了什么。' +
  '如果用户改口,以最后的说法为准。';
// Was there an earlier request, what does the user say, what is it.
const EXAMPLES = [
  [true, 'That one again.', 'same_square_again'],
  [true, 'Do it once more.', 'same_square_again'],
  [true, 'And that one.', 'same_on_new_square'],
  [true, 'The same for this thing.', 'same_on_new_square'],
  [false, 'This one.', 'clicks_on_pointed_square'],
  [true, 'That little fellow, twice.', 'clicks_on_pointed_square'],
  [false, 'Here, please, six.', 'clicks_on_pointed_square'],
  [true, 'The top one too.', 'named_square'],
  [false, 'Cornflower, four times.', 'named_square'],
  [true, 'That brick coloured one there, twice.', 'named_square'],
  [false, 'This honey one, please.', 'named_square'],
  [true, 'The one under this one, five.', 'named_square'],
  [false, 'That one over in the far corner.', 'named_square'],
  [true, 'Moss square, just once.', 'named_square'],
  [true, 'What does this do?', 'something_else'],
  [true, 'That was quick.', 'something_else'],
  [true, 'Not this.', 'something_else'],
  [false, 'Stop right now.', 'something_else'],
  [false, 'Give this old rascal a poke.', 'clicks_on_pointed_square'],
  [true, 'This sweetheart wants the same.', 'same_on_new_square'],
  [true, 'Let him have it again.', 'same_square_again'],
  [false, 'Might I trouble you to press this square?', 'clicks_on_pointed_square'],
];
const WISHES = {
  // the square that was just clicked once more, or once more without a square
  same_square_again: '把刚才点过的方块再来一次,或没有提到方块、只说再来一次。',
  // the last request on another square, which the user only points at with the mouse
  same_on_new_square: '把上一次的请求用在用户现在用鼠标指着的另一个方块上,例如 this one too、the same here。',
  // clicks on a square that the user only points at, but not the same as last time, or there was no request before
  clicks_on_pointed_square:
    '点击用户只是指着的方块,例如 this one、that thing、here、where my mouse is,次数或动作与上次不同,' +
    '或之前没有请求。',
  // the user tells which one by a colour, a thing of that colour, a place or a comparison, even next to this, that or here
  named_square:
    '用户用颜色、有这种颜色的东西(如 cherry、sky、lemon、grass)、位置或比较来说明是哪个方块,即使同时说了 this、that、' +
    'here、there。',
  // no clicks: stop, not this one, a question, a remark, or talk to somebody else
  something_else: '不要点击:停止、不要这个、提问、评论,或在跟别人说话。',
  // it could be either
  not_sure: '两种都有可能。',
};
const WISH = Object.entries(WISHES).map(([wish, meaning]) => `${wish}:${meaning}`).join('');
const TOOL =
  '{"type": "function", "function": {"name": "sentence", "description": "Say what the user said.", ' +
  '"parameters": {"type": "object", "required": ["heard", "wish"], "properties": ' +
  '{"heard": {"type": "string", "description": "What the user says now, word for word."}, ' +
  `"wish": {"type": "string", "enum": [${Object.keys(WISHES).map((wish) => `"${wish}"`).join(', ')}], "description": "${WISH}"}}}}}`;
const examples = () => {
  const lines = EXAMPLES.map(([earlier, says, wish]) => `${earlier ? 'After an' : 'No'} earlier request, "${says}" is ${wish}.`);
  return `\n\n例子:\n${lines.join('\n')}`;
};

export const pointing = {
  instructions: TASK + examples(),
  tool: TOOL,
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['heard', 'wish'],
    properties: {
      heard: { type: 'string', maxLength: 200 },
      wish: { type: 'string', enum: Object.keys(WISHES) },
    },
  },
  maxTokens: 128,
  before(last) {
    let before = `There was ${last ? 'an' : 'no'} earlier request.`;
    if (last?.colour) before = `The last request, already done: ${last.times ? clicks(last.times) : 'clicks'} on the ${last.colour} square.`;
    return `${before}\nWhat the user says now: `;
  },
  read(text, parse = parseCall) {
    const { heard, wish, ...more } = parse(text, 'sentence');
    return Object.keys(WISHES).includes(wish) ? { ...more, heard, wish } : {};
  },
};

// Is "this hedgehog" a colour, a remark, or the square under the mouse? Asked in words only about the copied words.
const nicknameTask = (before) =>
  '用户用语音让助手点击屏幕上的彩色方块:红、蓝、绿、黄。用户的鼠标指着其中一个方块。' +
  `${before}下面是用户现在说的一句话。判断用户要点击哪个方块,只回答一个词。\n` +
  'colour:用颜色说明的方块,或说的是大家都知道是红、蓝、绿、黄色的东西或动物,例如 cherry、sky、fire engine、frog、canary。\n' +
  'place:用位置或比较说明的方块。\n' +
  'this:鼠标指着的方块,用 this、that、here 说明,也可以叫它外号,例如 this old rascal、that sleepy bear、this customer。\n' +
  'again:把刚才点过的方块再点一次,例如 another one for him、two more on her。\n' +
  'nothing:没有请求点击,例如提问、评论,或不要点击。';

export function nicknamed(heard, { last, mouse }) {
  const colour = last?.colour ? `(${last.colour})` : '';
  const before = last ? `刚才已经点过${last.colour === mouse ? '这个' : '另一个'}方块${colour}。` : '之前没有点过。';
  return { instructions: nicknameTask(before), after: [{ type: 'text', text: String(heard) }], silent: true, maxTokens: 8 };
}
