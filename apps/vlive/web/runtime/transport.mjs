// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { SAMPLE_RATE } from '../lib/protocol.mjs';
import {
  activeModel, leadsOf, modelFor, parseMiniCpmXmlToolCall,
  parseRequest, requestQuestion, resolveAdapterForModel, stripThinkingBlocks,
} from '../models/index.mjs';

export const QUESTION_TIMEOUT_MS = 25_000;

export function replyText(message) {
  const calls = (Array.isArray(message?.tool_calls) ? message.tool_calls : [])
    .map((c) => c?.function).filter(Boolean).map((fn) => {
      let args = fn.arguments;
      if (typeof args === 'string') { try { args = JSON.parse(args); } catch {} }
      return { name: fn.name, arguments: args };
    });
  if (!calls.length) return message?.content;
  const prose = typeof message?.content === 'string' ? message.content.trim() : '';
  if (!prose && calls.length === 1) return JSON.stringify(calls[0]);
  return [prose, ...calls.map((c) => `<tool_call>\n${JSON.stringify(c)}\n</tool_call>`)].filter(Boolean).join('\n');
}

function normalizeXmlFunctionText(raw) {
  if (typeof raw !== 'string' || !raw.toLowerCase().includes('<function')) return raw;
  const xml = parseMiniCpmXmlToolCall(raw);
  return xml ? JSON.stringify({ name: xml.name, arguments: xml.arguments }) : stripThinkingBlocks(raw);
}

function stripOuterQuotes(raw) {
  if (raw.length < 2) return raw;
  const [first, last] = [raw[0], raw.at(-1)];
  if ((first !== '"' && first !== '“') || (last !== '"' && last !== '”')) return raw;
  const inner = raw.slice(1, -1);
  return inner.includes('"') || inner.includes('“') || inner.includes('”') ? raw : inner;
}

// The one way to the model beside the live session. Every question goes out here and its answer comes back here.
export class Questions {
  #url = null;
  chatUnsupported = false;
  reached = false;

  constructor(model) {
    this.model = model;
  }

  // `url` is a ws://, wss://, http://, or https:// URL (string or URL).
  connect(url) {
    this.chatUnsupported = false;
    this.reached = false;
    const parsed = new URL(typeof url === 'string' ? url : url.href);
    if (parsed.protocol === 'ws:') parsed.protocol = 'http:';
    else if (parsed.protocol === 'wss:') parsed.protocol = 'https:';
    this.#url = new URL('/v1/chat/completions', parsed);
  }

  // What the model says to one of the questions in `models/`. Never throws: a question that failed is `unclear`.
  async answer(question, said, signal, parse = undefined, about = undefined) {
    if (this.chatUnsupported) return { kind: 'unclear', error: 'chat_completions_unsupported' };
    const resolved = resolveAdapterForModel?.(this.model);
    const builder = resolved && resolved.id !== activeModel()?.id ? modelFor(resolved.id) : null;
    const parseFn = parse ?? ((text) => (builder?.parseRequest ?? parseRequest)(question, text));
    const leadsFn = builder?.leadsOf ?? leadsOf;
    const body = (builder?.requestQuestion ?? requestQuestion)(question, this.model, said, SAMPLE_RATE, about);
    try {
      let choice;
      try {
        choice = await this.#choice(body, signal);
      } catch (err) {
        if (!body.logprobs || signal?.aborted) throw err;
        const { logprobs: _lp, top_logprobs: _tlp, ...withoutLogprobs } = body;
        choice = await this.#choice(withoutLogprobs, signal);
      }
      const { message, logprobs } = choice;
      return { ...parseFn(normalizeXmlFunctionText(replyText(message))), ...(question.leads && { leads: leadsFn(question, logprobs) }) };
    } catch (error) {
      return { kind: 'unclear', error: error.message };
    }
  }

  // The text that the model answers to a finished request (or `/v1/audio/transcriptions` when `body.transcribeWav` is set).
  async ask(body, signal, timeout) {
    if (body?.transcribeWav) return this.transcribe(body.transcribeWav, body, signal, timeout);
    if (this.chatUnsupported) throw new Error('chat_completions_unsupported');
    let choice = await this.#choice(body, signal, timeout);
    for (let cap = Number(body?.max_tokens) || 0, n = 0; choice.finish_reason === 'length' && cap > 0 && cap < 4096 && n < 2 && !signal?.aborted; n += 1) {
      cap = Math.min(4096, cap * 4);
      choice = await this.#choice({ ...body, max_tokens: cap }, signal, timeout);
    }
    if (choice.finish_reason === 'length' && Number(body?.max_tokens) > 0) throw new Error('the answer was cut off at the token limit');
    return normalizeXmlFunctionText(replyText(choice.message));
  }

  async transcribe(wavBuffer, opts = {}, signal = undefined, timeout = QUESTION_TIMEOUT_MS) {
    const form = new FormData();
    form.append('file', new Blob([wavBuffer], { type: 'audio/wav' }), 'speech.wav');
    form.append('model', opts.model || this.model);
    if (opts.language) form.append('language', opts.language);
    if (opts.prompt) form.append('prompt', opts.prompt);
    form.append('response_format', opts.responseFormat || 'json');
    const response = await fetch(new URL('/v1/audio/transcriptions', this.#url), {
      method: 'POST',
      body: form,
      signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)].filter(Boolean)),
    });
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    this.reached = true;
    return ((await response.json()) ?? {}).text ?? '';
  }

  async #choice(body, signal, timeout = QUESTION_TIMEOUT_MS) {
    const delays = [400, 1300];
    for (let attempt = 0; ; attempt += 1) {
      try {
        const response = await fetch(this.#url, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify(body),
          signal: AbortSignal.any([signal, AbortSignal.timeout(timeout)].filter(Boolean)),
        });
        this.reached = true;
        if (!response.ok) throw new Error(`the server answered ${response.status}`);
        return ((await response.json()) ?? {}).choices?.[0] ?? {};
      } catch (err) {
        if (signal?.aborted || err?.name !== 'TypeError' || attempt >= delays.length) {
          if (err && typeof err === 'object' && err.name === 'TypeError' && !this.reached) err.unreachedOrigin = true;
          throw err;
        }
        await new Promise((r) => setTimeout(r, delays[attempt]));
        if (signal?.aborted) throw err;
      }
    }
  }

  // Full response (text + optional audio + truncation flag) via the single Questions HTTP transport.
  async complete(body, signal, timeout = QUESTION_TIMEOUT_MS) {
    if (this.chatUnsupported) throw new Error('chat_completions_unsupported');
    const signals = [signal, AbortSignal.timeout(timeout)].filter(Boolean);
    const adapterKw = resolveAdapterForModel?.(this.model)?.capabilities?.chatTemplateKwargs;
    const reqBody = { model: this.model, ...(adapterKw && !body?.chat_template_kwargs && { chat_template_kwargs: adapterKw }), ...body };
    const response = await fetch(this.#url, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqBody),
      signal: AbortSignal.any(signals),
    });
    this.reached = true;
    if (!response.ok) throw new Error(`the server answered ${response.status}`);
    const choices = ((await response.json()) ?? {}).choices ?? [];
    const messages = choices.map(({ message }) => message).filter(Boolean);
    const rawText = stripThinkingBlocks(messages.find(({ content }) => content)?.content ?? '').trim();
    return {
      cut: choices.some(({ finish_reason: why }) => why === 'length'),
      text: stripOuterQuotes(rawText),
      sound: messages.find(({ audio }) => audio)?.audio.data,
    };
  }
}
