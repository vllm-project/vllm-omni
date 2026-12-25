// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { instructionsOf } from './agent.mjs';
import { parseRequest, requestQuestion } from './request.mjs';
import { toolsOf } from './steps.mjs';

const ONE_COLOUR = 0.9;
const A_FEW = 5;

/** What the page does for this model because it often fails without it. The loop also runs without it. */
class Help {
  static question = requestQuestion;
  static answer = parseRequest;
  #task;
  #request = null;
  #hits = 0;
  #last = null;
  #stuck = false;

  constructor(task) {
    this.#task = task;
  }

  heard({ replayed }) {
    if (!replayed) {
      this.#request = null;
      this.#hits = 0;
    }
    this.#last = null;
    this.#stuck = false;
  }

  understood(request) {
    this.#request = request;
  }

  called(outcome, json) {
    if (outcome === 'hit') this.#hits += 1;
    if (outcome === 'empty' && json === this.#last && this.#hits > 0) this.#stuck = true;
    this.#last = json;
  }

  /** Whether the user asked for what this step would set off, or null while the page is still asking. */
  allows(ask) {
    if (!this.#request) {
      this.#request = { kind: 'asking' };
      ask();
    }
    const { kind } = this.#request;
    return kind === 'asking' ? null : kind !== 'not_send';
  }

  finished(clicked) {
    const { kind, times = A_FEW } = this.#request ?? {};
    return kind === 'stop' || (['number', 'a_few'].includes(kind) && clicked.length >= times);
  }

  /** Why the model needs a new conversation now, and what to tell it there. */
  startsOver({ waited, clicked }) {
    const goesOn = waited && this.#stillStands(clicked);
    if (!goesOn && (waited || !this.#stuck)) return null;
    this.#hits = 0;
    this.#last = null;
    this.#stuck = false;
    return goesOn ? { after: 'wait', text: this.#task.goOn(clicked) } : { after: 'miss', text: null };
  }

  #stillStands(clicked) {
    const same = Math.max(...clicked.map((one) => clicked.filter((hit) => hit === one).length));
    return this.#request?.kind === 'no_end' && this.#hits > 1 && same / clicked.length >= ONE_COLOUR;
  }
}

export const qwen3Omni = {
  session: (model, sampleRate, task) => ({
    model,
    modalities: ['text'],
    instructions: instructionsOf(task),
    tools: toolsOf(task),
    temperature: 0,
    input_audio_format: 'pcm16',
    sample_rate_hz: sampleRate,
    turn_detection: { type: 'server_vad' },
    overlap_policy: 'barge_in_on_speech',
    extra_body: { auto_response: false },
  }),

  refuses: ({ tool_mode: tools, supports_image_input: images }) =>
    tools === 'declared' && images ? null : 'This model cannot take both screenshots and a click tool.',

  /** With every request, and between two answers when the screen has changed. Never between a call and its result. */
  wantsScreenshot: ({ asking, idle, changed }) => asking || (idle && changed),

  screenshot: (id, url, text) => ({
    type: 'conversation.item.create',
    item: {
      id,
      type: 'message',
      role: 'user',
      content: [{ type: 'input_image', image_url: url }, ...(text ? [{ type: 'input_text', text }] : [])],
    },
  }),

  Help,
};
