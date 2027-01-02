// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { lastMinute, SAMPLE_RATE } from '../../lib/protocol.mjs';
import { clicking, parseRequest, pointing, requestQuestion, transcribing } from '../../models/index.mjs';
import { QUESTION_TIMEOUT_MS } from '../../runtime/transport.mjs';
import { meaning, secondQuestion, secondWish, sortedWish } from './which_square.mjs';

export const CAREFUL_MS = 500;
const UNFINISHED_MS = 2000;
const TRANSCRIPT_TIMEOUT_MS = 3000;
const PAUSE_ENDINGS = new Set([',', ';', ':', '，', '；', '：', '、', '…', '–', '—', '-']);

export function timeAfter(words) {
  if (words === undefined) return CAREFUL_MS;
  if (words && typeof words === 'object') {
    return words.unfinished === true || words.incomplete === true ? UNFINISHED_MS : 0;
  }
  const trimmed = String(words ?? '').trimEnd();
  if (!trimmed) return 0;
  if (trimmed.endsWith('..') || PAUSE_ENDINGS.has(trimmed.at(-1))) return UNFINISHED_MS;
  return 0;
}

// Decides after every sentence how often to click, on which square, and how long to wait for more words.
export class Clicking {
  #session = new AbortController();
  #question = null;
  #toHalt = [];

  constructor({ task, pointer, agent, recording, questions, note }) {
    Object.assign(this, { task, pointer, agent, recording, questions, note });
  }

  said() {
    if (this.task.givesTime) this.#giveTime(this.recording.open.at(-1));
    if (this.task.asksKind) this.#askKind(this.recording.said);
  }

  stop() {
    this.#question?.abort();
    this.#session.abort();
  }

  async #giveTime(sentence) {
    const { agent, recording, questions } = this;
    const reported = performance.now();
    agent.waitFor(CAREFUL_MS);
    const inTime = AbortSignal.any([this.#session.signal, AbortSignal.timeout(TRANSCRIPT_TIMEOUT_MS)]);
    sentence.transcript ??= questions.answer(transcribing, lastMinute(sentence.sound), inTime);
    const { heard } = await sentence.transcript;
    const wait = timeAfter(heard);
    if (recording.isSpeaking || sentence !== recording.open.at(-1) || this.#session.signal.aborted) return;
    const ms = Math.round(performance.now() - reported);
    this.note('gives_time', { heard, wait: agent.waitFor(wait - ms) ? wait : 0, ms });
  }

  async #askKind(said) {
    const { task, agent, recording, questions } = this;
    this.#question?.abort();
    const { signal } = (this.#question = new AbortController());
    const asked = performance.now();
    const { last } = agent;
    const meant = this.#askMeaning(said, last, () => request, signal);
    const mayHalt = task.asksHalt && (agent.clicksOn || recording.continued);
    this.#toHalt = mayHalt ? [...this.#toHalt, ...recording.sentence] : [];
    const halts = mayHalt && questions.answer(task.asksHalt, this.#toHalt, signal);
    const request = questions.answer(clicking, said, signal);
    let heard = await request;
    if (heard.kind !== 'stop' && (await halts)?.kind === 'stop') heard = { kind: 'stop' };
    if (signal.aborted) return;
    this.#toHalt = [];
    const answer = agent.inContext(heard);
    const { kind, error, ...rest } = answer;
    this.note('request', { asks: kind, ...(error && error !== 'chat_completions_unsupported' && { error }), ...rest, ms: Math.round(performance.now() - asked) });
    agent.understood(answer);
    const mayRepeat = heard.kind === 'click' || heard.goesOn || (kind === 'unclear' && !heard.error);
    if (!mayRepeat || !last?.times) return;
    const { square, repeats } = (await meant) ?? { repeats: 'leave' };
    if (signal.aborted || repeats === 'leave') return;
    const { times, colour } = { ...last, ...(square && { colour: square }) };
    const asks = { again: 'repeat', ask: 'maybe_repeat', which: 'which_square' }[repeats];
    this.note('request', { asks, times, colour, ms: Math.round(performance.now() - asked) });
    if (repeats === 'which') agent.understood({ kind: 'stop', which: true });
    else agent.understood({ kind: 'number', times, ...(repeats === 'ask' && { unsure: last }) });
  }

  async #askMeaning(said, last, request, signal) {
    const { pointer, agent, questions } = this;
    if (!pointer) return { repeats: 'leave' };
    const { model } = questions;
    const { began } = this.recording;
    const mouse = pointer.atTheEndOfTheWords(began);
    mouse.then((colour) => (colour ? agent.deciding() : agent.means(null)));
    if (pointer.points(began)) agent.deciding();
    else if (!last?.times && !(await mouse)) return null;
    const inTime = AbortSignal.any([signal, AbortSignal.timeout(QUESTION_TIMEOUT_MS)]);
    const answer = questions.ask(requestQuestion(pointing, model, said, SAMPLE_RATE, last), inTime);
    const text = await answer.catch(() => null);
    const clues = { last, mouse: await mouse, wordRule: this.task.wordRule };
    const spoken = parseRequest(pointing, text);
    const wish = sortedWish(spoken, clues);
    let meant = meaning(wish, clues);
    if (wish && !meant.square) {
      clues.kind = (await request()).kind;
      const second = secondQuestion(model, spoken.heard, wish, clues);
      if (second) meant = meaning(secondWish(await questions.ask(second, inTime).catch(() => null), spoken.heard, wish, clues), clues);
    }
    if (signal.aborted) return meant;
    if (meant.pointed) this.note('pointed', { colour: meant.square });
    agent.means(meant.square);
    return meant;
  }
}
