// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// How Qwen3-Omni is told what it can call, and what a call looks like when it makes one.

const KIND_OF_REQUEST = 'Say what kind of request the user made.';

export function toolOf({ name = 'request', does = KIND_OF_REQUEST, kinds, times, heard }) {
  const all = Object.keys(kinds).map((kind) => `"${kind}"`);
  const meanings = Object.entries(kinds).map(([kind, meaning]) => `${kind}: ${meaning}`);
  const first = heard ? `"heard": {"type": "string", "description": "${heard}"}, ` : '';
  return (
    `{"type": "function", "function": {"name": "${name}", "description": "${does}", ` +
    `"parameters": {"type": "object", "required": [${heard ? '"heard", ' : ''}"kind"], "properties": ` +
    `{${first}"kind": {"type": "string", "enum": [${all.join(', ')}], "description": "${meanings.join(' ')}"}` +
    `${times ? `, "times": {"type": "integer", "description": "${times}"}` : ''}}}}}`
  );
}

// Native JSON Schema constraining structured answers without provider-side regexes.
export const answers = ({ kinds, heard, times }) => ({
  type: 'object',
  additionalProperties: false,
  required: [...(heard ? ['heard'] : []), 'kind'],
  properties: {
    ...(heard && { heard: { type: 'string', maxLength: 200 } }),
    kind: { type: 'string', enum: Object.keys(kinds) },
    ...(times && { times: { type: 'integer', minimum: 1 } }),
  },
});

export const tools = (tool) => `

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
${tool}
</tools>

For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>`;

// JSON with a space after every comma and colon, as in the prompts that the model was trained on.
function spaced(value) {
  const lines = JSON.stringify(value, null, 1)
    .split('\n')
    .map((line) => line.trimStart());
  let out = '';
  for (let i = 0; i < lines.length; i += 1) {
    out += lines[i];
    if (i + 1 < lines.length && lines[i].endsWith(',')) out += ' ';
  }
  return out;
}

export const functionTool = (name, description, properties) =>
  spaced({
    type: 'function',
    function: { name, description, parameters: { type: 'object', required: Object.keys(properties), properties } },
  });

export function extractToolCallBlocks(text) {
  const src = String(text ?? '');
  const blocks = [];
  let pos = 0;
  while (pos < src.length) {
    const open = src.indexOf('<tool_call>', pos);
    if (open === -1) break;
    const close = src.indexOf('</tool_call>', open + 11);
    if (close === -1) return null;
    blocks.push(src.slice(open + 11, close).trim());
    pos = close + 12;
  }
  if (src.indexOf('</tool_call>', pos) !== -1) return null;
  return blocks;
}

function stripJsonCodeFence(raw) {
  let s = String(raw ?? '').trim();
  if (!s.startsWith('```')) return s;
  s = s.slice(3);
  if (s.slice(0, 4).toLowerCase() === 'json') s = s.slice(4);
  const close = s.lastIndexOf('```');
  return (close !== -1 ? s.slice(0, close) : s).trim();
}

// Qwen3-Omni answers with the call or with its arguments alone. Anything else throws.
export function argumentsOf(text) {
  const cleaned = stripJsonCodeFence(String(text ?? '').replaceAll('<tool_call>', '').replaceAll('</tool_call>', '').trim());
  const answer = JSON.parse(cleaned);
  return answer.arguments ?? answer;
}

export function parseCall(text, name) {
  const rawStr = String(text ?? '').trim();
  if (!rawStr.includes('<tool_call>') && rawStr.endsWith('</tool_call>')) {
    const inner = rawStr.slice(0, -12).trim();
    if (name === 'heard' && inner.endsWith('"}}')) {
      try { const obj = JSON.parse(`{"name":"heard","arguments":{"kind":"${inner}`); return obj?.arguments ?? {}; } catch {}
    }
  }
  const blocks = extractToolCallBlocks(text);
  if (!blocks) return {};
  try {
    if (blocks.length === 1) {
      const body = blocks[0];
      if (!body.startsWith('{') || !body.endsWith('}')) return {};
      const call = JSON.parse(body);
      return (call?.name === name && call.arguments && typeof call.arguments === 'object' && !Array.isArray(call.arguments) && call.arguments) || {};
    }
    if (blocks.length === 0) {
      const trimmed = stripJsonCodeFence(text);
      if (!trimmed.startsWith('{') || !trimmed.endsWith('}')) return {};
      const parsed = JSON.parse(trimmed);
      if (!parsed || typeof parsed !== 'object' || Array.isArray(parsed)) return {};
      if ('name' in parsed || 'arguments' in parsed) {
        return (parsed.name === name && parsed.arguments && typeof parsed.arguments === 'object' && !Array.isArray(parsed.arguments) && parsed.arguments) || {};
      }
      return parsed;
    }
    return {};
  } catch {
    return {};
  }
}

// The examples of a question, each with what it is and, if others talk, with who does.
export const listed = (examples, between) =>
  examples.map(([said, kind, scene]) => `"${said}"${scene ? ` ${scene}` : ''} is ${kind}`).join(between);
