// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

export const clicking = {
  instructions:
    'A user talks to an assistant that clicks coloured squares on a screen. You hear what the user said. ' +
    'Do not carry it out. Only say what kind of request it is. Call the request tool once. ' +
    'If the user corrects themselves, the last version counts. ',
  kinds: {
    stop: 'the user wants no more clicks.',
    number: 'the user says how many clicks they want, also once or twice.',
    a_few:
      'the user wants only some clicks and gives no exact number, so the clicking has an end that you can not count.',
    no_end:
      'the user wants a square clicked, says nothing about how many, or wants it to go on until they say something.',
    unclear: 'anything else, such as a question or a remark, or you are not sure.',
  },
  times: 'Only for number: how many clicks the user wants in total.',
};

const SEND_EXAMPLES = {
  send: [
    'Perfect, ship it.',
    'Put the city down as Oslo and then let it go.',
    'Um, so, I think, yeah, do submit that.',
    '\u5c31\u8fd9\u6837\uff0c\u4e0b\u5355\u5427\u3002',
    'S\u00ed, as\u00ed est\u00e1 bien, m\u00e1ndalo.',
  ],
  not_send: [
    'The size should be medium.',
    'Oh, that looks lovely.',
    'Hold it, my wife wants to check the city first.',
    'Did you send Grandma the photos?',
    'What happens if I press that button?',
    '\u8fd8\u6ca1\u597d\uff0c\u5148\u522b\u63d0\u4ea4\u3002',
    "Oslo, please. I'll place the order myself later.",
  ],
};

export const sending = {
  instructions:
    'A user fills in an order form by talking to an assistant. You hear what the user has just said, in any language. ' +
    'Do not carry it out. Only say whether the user wants the order sent now. ' +
    'Go by what the user means, not by single words. Call the request tool once.\n\nExamples:\n' +
    Object.entries(SEND_EXAMPLES)
      .flatMap(([kind, sentences]) => sentences.map((sentence) => `"${sentence}" is ${kind}`))
      .join('\n'),
  kinds: {
    send:
      'the user tells the assistant to send, submit or place the order now, or to go ahead with it, ' +
      'also together with a change.',
    not_send:
      'anything else, such as only a change, a remark, a question, words to somebody else, or the user wants to ' +
      'wait. Also noise, music, babbling, a single word that says nothing about sending, or when you do not hear ' +
      'clear words. Also when you are not sure.',
  },
  fixed: true,
};

function toolOf({ kinds, times }) {
  const names = Object.keys(kinds).map((kind) => `"${kind}"`);
  const meanings = Object.entries(kinds).map(([kind, meaning]) => `${kind}: ${meaning}`);
  return (
    '{"type": "function", "function": {"name": "request", "description": "Say what kind of request the user made.", ' +
    '"parameters": {"type": "object", "required": ["kind"], "properties": ' +
    `{"kind": {"type": "string", "enum": [${names.join(', ')}], "description": "${meanings.join(' ')}"}` +
    `${times ? `, "times": {"type": "integer", "description": "${times}"}` : ''}}}}}`
  );
}

const answerOf = ({ kinds }) =>
  `<tool_call>\\n\\{"name": "request", "arguments": \\{"kind": "(${Object.keys(kinds).join('|')})"\\}\\}\\n</tool_call>`;

const toolsOf = (question) => `

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
${toolOf(question)}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>`;

function wav(chunks, sampleRate) {
  const size = chunks.reduce((total, chunk) => total + chunk.byteLength, 0);
  const header = new DataView(new ArrayBuffer(44));
  const text = (at, value) => [...value].forEach((char, index) => header.setUint8(at + index, char.charCodeAt(0)));
  text(0, 'RIFF');
  header.setUint32(4, 36 + size, true);
  text(8, 'WAVEfmt ');
  header.setUint32(16, 16, true);
  header.setUint16(20, 1, true);
  header.setUint16(22, 1, true);
  header.setUint32(24, sampleRate, true);
  header.setUint32(28, 2 * sampleRate, true);
  header.setUint16(32, 2, true);
  header.setUint16(34, 16, true);
  text(36, 'data');
  header.setUint32(40, size, true);
  return btoa([header.buffer, ...chunks].map((part) => String.fromCharCode(...new Uint8Array(part))).join(''));
}

export function requestQuestion(question, model, chunks, sampleRate) {
  const audio = { type: 'input_audio', input_audio: { data: wav(chunks, sampleRate), format: 'wav' } };
  return {
    model,
    messages: [
      { role: 'system', content: question.instructions + toolsOf(question) },
      { role: 'user', content: [audio] },
    ],
    modalities: ['text'],
    temperature: 0,
    max_tokens: 64,
    ...(question.fixed && { structured_outputs: { regex: answerOf(question) } }),
  };
}

export function parseRequest(question, text) {
  const calls = [...(text ?? '').matchAll(/<tool_call>\s*(\{.*?\})\s*<\/tool_call>/gs)];
  let call;
  try {
    call = calls.length === 1 ? JSON.parse(calls[0][1]) : null;
  } catch {
    call = null;
  }
  const { kind, times } = call?.arguments ?? {};
  if (call?.name !== 'request' || !Object.hasOwn(question.kinds, kind)) return { kind: 'unclear' };
  if (kind !== 'number') return { kind };
  return Number.isInteger(times) && times > 0 ? { kind, times } : { kind: 'unclear' };
}
