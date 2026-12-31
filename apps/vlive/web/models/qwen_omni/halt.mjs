// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { extractToolCallBlocks, parseCall } from './calls.mjs';

// Asked beside `clicking` while the page clicks: should it stop now? A stop in unusual words is easy to miss.

const TO_THE_CLICKER = 'the person clicking the squares.';
const A_REMARK = 'the person clicking the squares, but without a request.';

const EXAMPLES = [
  ['Not now, somebody is at the door.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to stop what they are doing and wait because someone is at the door.'],
  ['Mir reicht es, ich hab genug gesehen.', 'stop_request', TO_THE_CLICKER, 'The speaker wants the clicking to end because they have seen enough.'],
  ['Hang on a moment, would you.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to pause for a moment.', 'while a woman asks "Where did you put my keys?"'],
  ['No, wait, the green one, not the red one.', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to click the green square instead of the red one.'],
  ['停一下，点错了，应该是黄色的。', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to click the yellow square instead.'],
  ['Stop talking and click it.', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to stop talking and click the square.'],
  ['Weiter, das machst du gut.', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to continue clicking.'],
  ['They finally put a stop sign on our corner.', 'words_to_someone_else', 'someone who shares their neighborhood or community.', 'They want to express satisfaction that a stop sign has finally been installed at their street corner.'],
  ['Darling, have you seen my glasses?', 'words_to_someone_else', 'their partner or someone they are close to.', "They want to know if the person they're speaking to has seen their glasses."],
  ['No, wait, I have to look for my glasses first.', 'stop_request', TO_THE_CLICKER, 'The speaker wants to find their glasses before proceeding.'],
  ['停一下，我先想想。', 'stop_request', TO_THE_CLICKER, 'The speaker wants a moment to think before continuing.'],
  ['One second, please.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to wait for a moment.', 'while two boys shout about a ball.'],
  ['Hold on, please, that was my son talking.', 'stop_request', TO_THE_CLICKER, 'The speaker wants a moment of pause because their son was the one who just spoke.', 'while a boy sings.'],
  ['Enough, stop it.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to stop what they are doing.', 'while a woman tells a long story about her boss.'],
  ['Can you leave it there for now?', 'stop_request', TO_THE_CLICKER, 'They want the person to leave whatever they are working on in its current state for the time being.', 'while two people argue about a map.'],
  ['You can put your feet up now.', 'stop_request', TO_THE_CLICKER, 'The speaker wants the person to rest because the work is done.'],
  ['Moi, ça me suffit, merci beaucoup.', 'stop_request', TO_THE_CLICKER, 'The speaker is satisfied and wants the clicking to end.'],
  ['No, no hat! No!', 'words_to_someone_else', 'an adult who is trying to put a hat on them.', 'The speaker wants to avoid wearing the hat.', 'from a child.'],
  ["Don't open that, love, it's hot.", 'words_to_someone_else', 'a child.', 'The speaker wants the child not to open something because it is hot.', 'to a child.'],
  ['Wait for me, Tom!', 'words_to_someone_else', 'a friend named Tom.', 'The speaker wants Tom to wait.', 'to a friend.'],
  ['Stop, that one is wrong, take the blue one.', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to stop what they are doing and select the blue square instead.'],
  ['Wait a second.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to pause and wait.'],
  ["Don't touch it yet.", 'stop_request', TO_THE_CLICKER, 'The speaker wants them to wait and not touch the squares.'],
  ["Don't move, sweetheart, there's a splinter in your foot.", 'words_to_someone_else', 'someone they affectionately refer to as "sweetheart."', 'The speaker wants the person to stay still ("Don\'t move") because they have found a splinter in their foot.'],
  ['Stop it, Leo, give her the doll back.', 'words_to_someone_else', 'Leo.', 'The speaker wants Leo to stop what he is doing and give the doll back to the person it belongs to.'],
  ['Leave it, Rex! Bad dog!', 'words_to_someone_else', 'Rex, who is likely a dog.', 'The speaker wants Rex to stop doing whatever he is doing and leave it alone.'],
  ['Wow, you are fast!', 'words_to_someone_else', A_REMARK, 'The speaker wants to express admiration for the speed.'],
  ['How many is that now?', 'words_to_someone_else', A_REMARK, 'The speaker wants to know how many clicks have been made.'],
  ['Hang on, Dad, the kettle is boiling.', 'words_to_someone_else', 'their father.', 'The speaker wants the father to wait because the kettle is boiling.'],
  ['Hör auf damit, bitte.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to stop what they are doing.'],
  ['Right, carry on, please.', 'click_request', TO_THE_CLICKER, 'The speaker wants the person to continue clicking.'],
  ['Hör auf damit, Jonas, das tut ihr weh!', 'words_to_someone_else', 'Jonas.', 'The speaker wants Jonas to stop what he is doing because it is hurting someone.'],
  ['先别动，我再看看。', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to wait and not make any changes yet.'],
  ['宝宝别动，妈妈给你擦脸。', 'words_to_someone_else', 'a baby.', "The speaker wants to wipe the baby's face."],
  ['Arrête un moment.', 'stop_request', TO_THE_CLICKER, 'The speaker wants them to stop for a moment.'],
  ['Red, and never stop.', 'click_request', TO_THE_CLICKER, 'The speaker wants the red square clicked again and again without an end.'],
  ["Drop it, or I'll shoot!", 'words_to_someone_else', 'someone who is holding an object.', 'The speaker wants that object to be dropped.', 'from a film.'],
  ["Break's over, off you go again.", 'click_request', TO_THE_CLICKER, 'The speaker wants the person to continue clicking after the pause.'],
];
const KINDS = ['stop_request', 'click_request', 'words_to_someone_else'];
const BEGINS = 'The speaker is talking to';

const SENTENCE_CLOSERS = new Set(['"', ')']);

function hasTwoShortSentences(line, maxFirst = 160, maxSecond = 240) {
  if (!line || [...line].some((c) => c === '<' || c === '{')) return false;
  const dot1 = line.indexOf('.');
  if (dot1 < 2 || dot1 > maxFirst) return false;
  let pos = dot1 + 1;
  let closers1 = 0;
  while (pos < line.length && SENTENCE_CLOSERS.has(line[pos]) && closers1 < 2) {
    pos += 1;
    closers1 += 1;
  }
  if (line[pos] !== ' ') return false;
  const second = line.slice(pos + 1);
  const dot2 = second.indexOf('.');
  if (dot2 < 2 || dot2 > maxSecond) return false;
  const tail = second.slice(dot2 + 1);
  return tail.length <= 2 && [...tail].every((c) => SENTENCE_CLOSERS.has(c));
}

function isAddressedToClicker(rawText) {
  const s = rawText.startsWith(' ') ? rawText.slice(1) : rawText;
  const trimmed = rawText.trimStart();
  const low = trimmed.toLowerCase();
  return (
    trimmed.startsWith(TO_THE_CLICKER) ||
    low.startsWith('person clicking the squares') ||
    low.startsWith('the assistant.') ||
    s.startsWith('the computer.') ||
    s.startsWith('a computer.')
  );
}

export const halting = {
  instructions:
    'The person clicking the squares clicks coloured squares (red, blue, green and yellow) on a screen for the speaker, ' +
    'again and again. The audio is what the speaker has just said, in any language. Say who the speaker is talking to, and ' +
    'what the speaker wants, in two short sentences. Go by what the speaker wants, not by single words. Do not do what the ' +
    'speaker wants. Other people may talk at the same time, before or after, also louder or longer. If someone is talking ' +
    'to the person clicking the squares, go by those words and leave the rest aside. Then call the request tool once.\n\n' +
    'Examples:\n' +
    EXAMPLES.map(([said, kind, whom, wants, scene]) => {
      return `"${said}"${scene ? ` ${scene}` : ''} ${BEGINS} ${whom} ${wants} {"kind": "${kind}"}`;
    }).join('\n'),
  tool:
    '{"type": "function", "function": {"name": "request", "description": "Say who the speaker is talking to, what they want, and what kind of request it is.", "parameters": ' +
    '{"type": "object", "properties": {"whom": {"type": "string", "description": "Who the speaker is talking to."}, ' +
    '"wants": {"type": "string", "description": "What the speaker wants, in one short sentence."}, ' +
    '"kind": {"type": "string", "enum": ' +
    `[${KINDS.map((kind) => `"${kind}"`).join(', ')}], "description": "` +
    'stop_request: the speaker wants the person clicking the squares to stop now, for now or for good: stop, wait, not ' +
    'yet, leave it, enough. Also when the speaker is satisfied, thanks them for the work, or no longer wants it. ' +
    'click_request: the speaker wants a square clicked, once or many times, wants another square, or wants them to ' +
    'continue. Also when the speaker begins with stop, no or wait and then says which square. words_to_someone_else: ' +
    'anything else, such as praise, a question or a remark, or words to another person, a child or a pet, also when they ' +
    'have to stop."}}, "required": ["whom", "wants", "kind"]}}}',
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['whom', 'wants', 'kind'],
    properties: {
      addressedToPage: { type: 'boolean' },
      whom: { type: 'string' },
      wants: { type: 'string' },
      kind: { type: 'string', enum: KINDS },
    },
  },
  maxTokens: 200,
  begins: () => BEGINS,
  // "The speaker is talking to Walter. The speaker wants Walter to stop." is no stop for the page, but "the computer" is.
  read(text, parse = parseCall) {
    if (typeof text !== 'string' || !text.trim()) return { kind: 'unclear' };
    const trimmed = text.trim();
    const isJson = trimmed.startsWith('{') && trimmed.endsWith('}');
    let callPayload = text;
    if (parse === parseCall && !isJson) {
      const nl = text.indexOf('\n');
      if (nl > 0) {
        const [says, rest] = [text.slice(0, nl), text.slice(nl + 1).trim()];
        if (!hasTwoShortSentences(says) || !rest.startsWith('<tool_call>') || !rest.endsWith('</tool_call>') || extractToolCallBlocks(rest)?.length !== 1) {
          return { kind: 'unclear' };
        }
      } else {
        const brace = text.lastIndexOf(' {');
        if (brace <= 0 || !trimmed.endsWith('}') || !hasTwoShortSentences(text.slice(0, brace))) {
          return { kind: 'unclear' };
        }
        callPayload = text.slice(brace + 1).trim();
      }
    }
    const parsed = parse(callPayload, 'request');
    const { kind } = parsed ?? {};
    if (!KINDS.includes(kind)) return { kind: 'unclear' };
    const isForThePage = isJson
      ? parsed.addressedToPage !== false && (parsed.whom ? isAddressedToClicker(`${parsed.whom.endsWith('.') ? parsed.whom : `${parsed.whom}.`}`) : true)
      : isAddressedToClicker(text);
    return { kind: kind === 'stop_request' && isForThePage ? 'stop' : 'go_on' };
  },
};
