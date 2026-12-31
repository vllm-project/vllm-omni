// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Model-agnostic HTTP request builder, WAV encoder, and logprobs lead calculator.
// Model-specific tool-call formatting and parsing are injected via `createRequestBuilder(calls)`.

const B64_CHUNK = 8192;
function toBase64(buffers) {
  let binary = '';
  for (const part of buffers) {
    const bytes = new Uint8Array(part);
    for (let i = 0; i < bytes.length; i += B64_CHUNK) {
      binary += String.fromCharCode(...bytes.subarray(i, i + B64_CHUNK));
    }
  }
  return btoa(binary);
}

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
  return toBase64([header.buffer, ...chunks]);
}

function recording(chunks, sampleRate) {
  return { type: 'input_audio', input_audio: { data: wav(chunks, sampleRate), format: 'wav' } };
}

function body(model, system, turns, maxTokens) {
  return {
    model,
    messages: [...(system ? [{ role: 'system', content: system }] : []), ...turns],
    modalities: ['text'],
    temperature: 0,
    max_tokens: maxTokens,
  };
}

export { recording as audioPart };

// The model goes on with the last message instead of beginning one of its own.
const GOES_ON = { continue_final_message: true, add_generation_prompt: false };

const user = (...content) => ({ role: 'user', content });

// A text between the chunks is what the page asked the user there.
function conversation(chunks, sampleRate) {
  const turns = [[]];
  for (const chunk of chunks) {
    if (typeof chunk === 'string') turns.push(chunk, []);
    else turns.at(-1).push(chunk);
  }
  return turns
    .filter((turn) => turn.length)
    .map((turn) => (typeof turn === 'string' ? { role: 'assistant', content: turn } : user(recording(turn, sampleRate))));
}

function trimLeadToken(token) {
  let s = String(token ?? '');
  let idx = 0;
  while (idx < s.length && (s[idx] === ' ' || s[idx] === '\t' || s[idx] === '\n' || s[idx] === '"')) idx += 1;
  return idx > 0 ? s.slice(idx) : s;
}

// How much surer the model is of each kind than of the best other one. Every kind begins with another word, so the first
// place where the form leaves a choice between them shows it. vLLM gives -9999 to a word that the form doesn't allow.
function leadsOf({ kinds }, logprobs) {
  const names = Object.keys(kinds);
  for (const { top_logprobs: tokens } of logprobs?.content ?? []) {
    const best = names.map((name) =>
      Math.max(
        ...tokens
          .filter(({ token, logprob }) => {
            const clean = trimLeadToken(token);
            return clean && logprob > -9999 && name.startsWith(clean);
          })
          .map(({ logprob }) => logprob),
      ),
    );
    if (best.filter(Number.isFinite).length < 2) continue;
    return Object.fromEntries(names.map((name, at) => [name, best[at] - Math.max(...best.filter((_, other) => other !== at))]));
  }
  return {};
}

const DEFAULT_CAPABILITIES = {
  nativeTools: false,
  structuredJson: true,
  continueFinalMessage: true,
  logprobs: true,
  duplexTools: true,
};

// Binds request/response builders to a model's tool-calling wire format and declared capabilities.
export function createRequestBuilder(calls, capabilities = DEFAULT_CAPABILITIES) {
  const { answers, normalizeText, parseCall, toolOf, tools } = calls;
  const caps = { ...DEFAULT_CAPABILITIES, ...capabilities };
  const chatTemplateKwargs = caps.chatTemplateKwargs && typeof caps.chatTemplateKwargs === 'object' ? caps.chatTemplateKwargs : null;
  const useStructuredJson = Boolean(
    capabilities && Object.hasOwn(capabilities, 'structuredJson')
      ? capabilities.structuredJson
      : !caps.nativeTools,
  );
  const asOpenAiTool = (tool) => (typeof tool === 'string' ? JSON.parse(tool) : tool);

  function resolveQuestionSchema(q) {
    if (q.schema && typeof q.schema === 'object') return q.schema;
    if (q.answers && typeof q.answers === 'object') return q.answers;
    if (q.exact && typeof answers === 'function') {
      const built = answers(q);
      if (built && typeof built === 'object') return built;
    }
    if (q.kinds && typeof q.kinds === 'object' && q.answers) {
      return {
        type: 'object',
        additionalProperties: false,
        required: [...(q.heard ? ['heard'] : []), 'kind'],
        properties: {
          ...(q.heard && { heard: { type: 'string' } }),
          kind: { type: 'string', enum: Object.keys(q.kinds) },
        },
      };
    }
    if (q.tool && q.answers) {
      const parsedTool = asOpenAiTool(q.tool);
      if (parsedTool?.function?.parameters) return parsedTool.function.parameters;
    }
    return null;
  }

  function requestQuestion(q, model, chunks, sampleRate, about) {
    const { instructions, kinds, before, after, begins, heard, response_format: responseFormat } = q;
    const jsonSchema = useStructuredJson ? resolveQuestionSchema(q) : null;
    const tool = q.tool ?? (kinds && toolOf(q));
    const turns = before
      ? [user({ type: 'text', text: before(about) }, recording(chunks, sampleRate))]
      : after
        ? [user(recording(chunks, sampleRate), { type: 'text', text: after })]
        : conversation(chunks, sampleRate);
    const prefix = begins ? begins(about) : '';
    if (prefix) {
      if (caps.continueFinalMessage) turns.push({ role: 'assistant', content: prefix });
      else turns.push(user({ type: 'text', text: `Begin your answer with: ${prefix}` }));
    }
    const system = tool && !caps.nativeTools ? instructions + tools(tool) : instructions;
    return {
      ...body(model, system, turns, q.maxTokens ?? (heard ? 160 : 64)),
      ...(tool && caps.nativeTools && { tools: [asOpenAiTool(tool)], tool_choice: 'auto' }),
      ...(jsonSchema && { structured_outputs: { json: jsonSchema } }),
      ...(responseFormat && { response_format: responseFormat }),
      ...(q.leads && caps.logprobs && { logprobs: true, top_logprobs: 5 }),
      ...(chatTemplateKwargs && { chat_template_kwargs: chatTemplateKwargs }),
      ...(prefix && caps.continueFinalMessage && GOES_ON),
    };
  }

  function question(model, { instructions, tool, schema, response_format: responseFormat, form, before = [], after = [], silent, begins, maxTokens }, chunks, sampleRate) {
    const said = silent ? [] : [recording(chunks, sampleRate)];
    const extra = begins && !caps.continueFinalMessage ? [{ type: 'text', text: `Begin your answer with: ${begins}` }] : [];
    const turns = [
      user(...before, ...said, ...after, ...extra),
      ...(begins && caps.continueFinalMessage ? [{ role: 'assistant', content: begins }] : []),
    ];
    const system = tool && !caps.nativeTools ? instructions + tools(tool) : instructions;
    const jsonSchema = useStructuredJson
      ? ((schema && typeof schema === 'object' ? schema : null) ?? (form && typeof form === 'object' ? form : null))
      : null;
    return {
      ...body(model, system, turns, maxTokens),
      ...(tool && caps.nativeTools && { tools: [asOpenAiTool(tool)], tool_choice: 'auto' }),
      ...(jsonSchema && { structured_outputs: { json: jsonSchema } }),
      ...(responseFormat && { response_format: responseFormat }),
      ...(chatTemplateKwargs && { chat_template_kwargs: chatTemplateKwargs }),
      ...(begins && caps.continueFinalMessage && GOES_ON),
    };
  }

  function parseRequest(q, text) {
    const clean = typeof normalizeText === 'function' ? normalizeText(text) : text;
    if (q.read) return q.read(clean, parseCall);
    const { kind, times, heard } = parseCall(clean, q.name ?? 'request');
    if (!Object.hasOwn(q.kinds, kind ?? '')) return { kind: 'unclear' };
    if (kind !== 'number') return q.heard ? { kind, heard } : { kind };
    return Number.isInteger(times) && times > 0 ? { kind, times } : { kind: 'unclear' };
  }

  return { requestQuestion, question, parseRequest, leadsOf };
}
