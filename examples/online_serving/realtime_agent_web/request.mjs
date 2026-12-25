// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const KINDS = ['stop', 'number', 'a_few', 'no_end', 'unclear'];
const INSTRUCTIONS =
  'A user talks to an assistant that clicks coloured squares on a screen. You hear what the user said. ' +
  'Do not carry it out. Only say what kind of request it is. Call the request tool once. ' +
  'If the user corrects themselves, the last version counts. ';
const KIND =
  'stop: the user wants no more clicks. ' +
  'number: the user says how many clicks they want, also once or twice. ' +
  'a_few: the user wants only some clicks and gives no exact number, so the clicking has an end that you can not count. ' +
  'no_end: the user wants a square clicked, says nothing about how many, or wants it to go on until they say something. ' +
  'unclear: anything else, such as a question or a remark, or you are not sure.';
const TOOL =
  '{"type": "function", "function": {"name": "request", "description": "Say what kind of request the user made.", ' +
  '"parameters": {"type": "object", "required": ["kind"], "properties": ' +
  `{"kind": {"type": "string", "enum": [${KINDS.map((kind) => `"${kind}"`).join(', ')}], "description": "${KIND}"}, ` +
  '"times": {"type": "integer", "description": "Only for number: how many clicks the user wants in total."}}}}}';
const TOOLS = `

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
${TOOL}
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

export function requestQuestion(model, chunks, sampleRate) {
  const audio = { type: 'input_audio', input_audio: { data: wav(chunks, sampleRate), format: 'wav' } };
  return {
    model,
    messages: [
      { role: 'system', content: INSTRUCTIONS + TOOLS },
      { role: 'user', content: [audio] },
    ],
    modalities: ['text'],
    temperature: 0,
    max_tokens: 64,
  };
}

export function parseRequest(text) {
  const calls = [...(text ?? '').matchAll(/<tool_call>\s*(\{.*?\})\s*<\/tool_call>/gs)];
  let call;
  try {
    call = calls.length === 1 ? JSON.parse(calls[0][1]) : null;
  } catch {
    call = null;
  }
  const { kind, times } = call?.arguments ?? {};
  if (call?.name !== 'request' || !KINDS.includes(kind)) return { kind: 'unclear' };
  if (kind !== 'number') return { kind };
  return Number.isInteger(times) && times > 0 ? { kind, times } : { kind: 'unclear' };
}
