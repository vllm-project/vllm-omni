// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { extractToolCallBlocks, parseCall } from './calls.mjs';

// What does a sentence about the squares ask for? What it means for the clicks also depends on what was asked before.
const KINDS = {
  click_request: { kind: 'click' },
  number_of_clicks_request: { kind: 'number' },
  keep_clicking_request: { kind: 'no_end' },
  continue_request: { kind: 'no_end', goesOn: true },
  stop_request: { kind: 'stop' },
  words_to_someone_else: { kind: 'remark' },
};

const EXAMPLES = [
  ['Tap the red square, would you?', 'click_request'],
  ['Blue next, dear.', 'click_request'],
  ['The square down in the corner.', 'click_request'],
  ['帮我点那个绿色的。', 'click_request'],
  ['Das rote da, bitte.', 'click_request'],
  ['¿Me tocas el amarillo?', 'click_request'],
  ['Green! No, wait, red!', 'click_request'],
  ['That one over there, love.', 'click_request'],
  ['Et le bleu, alors ?', 'click_request'],
  ['Red, six times.', 'number_of_clicks_request', 6],
  ['Give the blue one a single tap.', 'number_of_clicks_request', 1],
  ['Noch zwei auf Grün.', 'number_of_clicks_request', 2],
  ['Once more on that.', 'number_of_clicks_request', 1],
  ['再点三下。', 'number_of_clicks_request', 3],
  ['A couple of taps on yellow, then rest.', 'number_of_clicks_request', 2],
  ["One on the red one, that's all.", 'number_of_clicks_request', 1],
  ['Otras cuatro, en el mismo.', 'number_of_clicks_request', 4],
  ['Blue, and stay with it until I shout.', 'keep_clicking_request'],
  ['Hammer away on red.', 'keep_clicking_request'],
  ['Weiter, immer weiter.', 'continue_request'],
  ['一直点红色的，别停。', 'keep_clicking_request'],
  ["Okay, I'm here again, go ahead.", 'continue_request'],
  ['Pas de pause, toujours le vert.', 'keep_clicking_request'],
  ["No, don't stop, that was my brother talking.", 'continue_request'],
  ['Enough of green, stick with yellow now.', 'keep_clicking_request'],
  ['Vuelve a lo de antes.', 'continue_request'],
  ['That should be enough for today.', 'stop_request'],
  ["Lovely, you've earned a rest.", 'stop_request'],
  ['Genug jetzt.', 'stop_request'],
  ["Give me a second, there's the doorbell.", 'stop_request'],
  ['好了，够了。', 'stop_request'],
  ['Déjalo, ya no hace falta.', 'stop_request'],
  ["Parfait, on s'arrête là.", 'stop_request'],
  ['Leave the poor square alone.', 'stop_request'],
  ['Pack it in, pal.', 'stop_request'],
  ["Thanks, I've seen what I wanted.", 'stop_request'],
  ['Moment, ich such meine Brille.', 'stop_request'],
  ["Stop pulling the cat's tail, Ben!", 'words_to_someone_else'],
  ['Two coffees, please, and a biscuit.', 'words_to_someone_else'],
  ["What's the count so far?", 'words_to_someone_else'],
  ['Look, Grandma, it really works!', 'words_to_someone_else'],
  ['Lass das, Emil, das ist heiß.', 'words_to_someone_else'],
  ['四个人，对，靠窗的位子。', 'words_to_someone_else'],
  ['Has it done it?', 'words_to_someone_else'],
  ['Enough sweets now, Lily.', 'words_to_someone_else'],
  ['Wait for your brother, Mia.', 'words_to_someone_else'],
  ["It's quite fast, isn't it?", 'words_to_someone_else'],
  ['Attends-moi, Luc !', 'words_to_someone_else'],
  ['接着来吧。', 'continue_request'],
  ['And off we go again.', 'continue_request'],
  ["Reprends comme tout à l'heure.", 'continue_request'],
  ['Tap tap tap on the yellow one, all day long.', 'keep_clicking_request'],
  ['Sempre no azul, por favor.', 'keep_clicking_request'],
  ['Yellow too, please.', 'click_request'],
  ['Again, same one.', 'click_request'],
  ['Ich bin zufrieden, danke dir.', 'stop_request'],
  ['Good job, you may stand down.', 'stop_request'],
  ['Hang fire, I need a sip of water.', 'stop_request'],
  ["That's it, sweetheart, blow on your soup.", 'words_to_someone_else'],
  ['Yes, two adults and one child.', 'words_to_someone_else'],
  ["You're good at this!", 'words_to_someone_else'],
  ['Stay there, I knocked over the vase.', 'stop_request'],
  ['Halt, bitte, mir ist was runtergefallen.', 'stop_request'],
  ['Desist, if you please.', 'stop_request'],
  ['Un, deux, trois, partez !', 'words_to_someone_else'],
  ['Nine, ten, here I come, Oscar!', 'words_to_someone_else'],
  ['One more go.', 'number_of_clicks_request', 1],
  ['Encore une fois !', 'number_of_clicks_request', 1],
];

export const clicking = {
  instructions:
    'The person clicking the squares clicks coloured squares (red, blue, green and yellow) on a screen for the speaker. ' +
    'The audio is what the speaker has just said, in any language. Say what kind of request it is. Go by what the ' +
    'speaker wants, not by single words. Do not do what the speaker wants. If the speaker corrects themselves, the last ' +
    'version counts. Call the request tool once.\n\nExamples:\n' +
    EXAMPLES.map(([said, kind, times]) => `"${said}" {"kind": "${kind}"${times ? `, "times": ${times}` : ''}}`).join('\n'),
  tool:
    '{"type": "function", "function": {"name": "request", "description": "Say what kind of request it is.", "parameters": ' +
    '{"type": "object", "properties": {"kind": {"type": "string", "enum": ' +
    `[${Object.keys(KINDS).map((kind) => `"${kind}"`).join(', ')}], "description": "` +
    'click_request: the speaker wants a square clicked and does not say how many clicks. number_of_clicks_request: the ' +
    'speaker says how many clicks, also once, twice, a single one or another one. keep_clicking_request: the speaker ' +
    'names a square and wants it clicked without an end or until they say something. continue_request: the speaker wants ' +
    'the person to go on or start again with what they did before. stop_request: the speaker wants the person to stop ' +
    'now, for now or for good: stop, wait, enough, leave it. Also when the speaker is satisfied, says that it is done, or ' +
    'no longer wants it. words_to_someone_else: anything else, such as a remark, a question about the clicks, or words to ' +
    'another person, a child or a pet, also when they have to stop."}, "times": {"type": "integer", "description": "Only ' +
    'for number_of_clicks_request: how many clicks the speaker wants now."}}, "required": ["kind"]}}}',
  // vLLM's structured outputs hold the model to a JSON Schema that the page can read deterministically.
  schema: {
    type: 'object',
    additionalProperties: false,
    required: ['kind'],
    properties: {
      kind: { type: 'string', enum: Object.keys(KINDS) },
      times: { type: 'integer', minimum: 1, maximum: 999 },
    },
  },
  read(text, parse = parseCall) {
    if (parse === parseCall) {
      const raw = typeof text === 'string' ? text.trim() : '';
      if (!raw) return { kind: 'unclear' };
      const isFramed = raw.startsWith('<tool_call>') && raw.endsWith('</tool_call>') && extractToolCallBlocks(raw)?.length === 1;
      const isJson = raw.startsWith('{') && raw.endsWith('}');
      if (!isFramed && !isJson) return { kind: 'unclear' };
    }
    const args = parse(text, 'request');
    if (!args || typeof args !== 'object') return { kind: 'unclear' };
    if (Object.keys(args).some((k) => k !== 'kind' && k !== 'times')) return { kind: 'unclear' };
    const { kind, times } = args;
    if (!Object.hasOwn(KINDS, kind ?? '')) return { kind: 'unclear' };
    if (kind === 'number_of_clicks_request') {
      return Number.isInteger(times) && times > 0 && times <= 999 ? { ...KINDS[kind], times } : { kind: 'unclear' };
    }
    if (times !== undefined) return { kind: 'unclear' };
    return { ...KINDS[kind] };
  },
};
