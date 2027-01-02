// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { CHUNK_MS, PAUSE, silenceOf } from '../lib/protocol.mjs';

const KEPT_SILENCE_CHUNKS = 4;
const RECENT_CHUNKS = 32;
const KEPT_CHUNKS = 320;
const SAME_REQUEST_GAP = 62;
const MAX_OPEN = 20;

// The sound of a session, and where in it the user's sentences are.
export class Recording {
  // The sound of the last sentence, and of the whole request that it belongs to.
  sentence = [];
  said = [];
  // Every sentence that the screen may not show yet, the last one at the end. What is found out about one is kept in it:
  //   here              sound, answers (the page's question before it), held (the form then), continues, agreed, clicked,
  //                     emptied, clicksAgain
  //   sentences.mjs     alone, again, transcript, reply, end: the answer to each question, or that it is on its way
  //   stop_decider.mjs  elsewhere, isBroughtBack, isRemark, wants: on their way, and isStopped
  open = [];
  // If the last sentence goes on from the one before, and when the user began to speak.
  continued = false;
  began = null;
  // The order that the user has just agreed to send.
  agreed = null;
  #chunks = [];
  #from = null;
  #until = -Infinity;
  #question = '';
  #held = {};

  // `continues` decides if a sentence belongs to the request before it. It gets if the pause between them was short.
  constructor({ task, screen, continues }) {
    Object.assign(this, { task, screen, continues });
  }

  get isSpeaking() {
    return this.#from !== null;
  }

  // The silence that the server has waited for stays out of a recording, apart from its beginning.
  get #trimmed() {
    return Math.ceil(silenceOf(this.task) / CHUNK_MS) - KEPT_SILENCE_CHUNKS;
  }

  add(pcm) {
    this.#chunks.push(pcm);
  }

  forgetOld() {
    if (!this.isSpeaking) delete this.#chunks[this.#chunks.length - KEPT_CHUNKS];
  }

  remember(kind, { ms, replayed, leftOver, outcome, target, text, x, y } = {}) {
    const { screen, open } = this;
    if (kind === 'speech_started') {
      this.#from = replayed ? null : Math.floor(ms / CHUNK_MS);
      this.#question = screen.question;
      this.#held = { ...screen.values };
      if (open.length) open.at(-1).clicked = screen.clicked;
      if (!this.#goesOn()) this.began = Date.now();
    } else if (kind === 'speech_stopped' && this.isSpeaking) {
      const until = Math.ceil(ms / CHUNK_MS);
      this.sentence = this.#chunks.slice(this.#from, until - this.#trimmed).filter(Boolean);
      this.continued = this.#goesOn();
      this.said = [...(this.continued ? this.said : []), ...this.sentence];
      const sentence = { sound: this.sentence, answers: this.#question, held: this.#held, continues: this.continued, agreed: this.agreed };
      this.open = [...(leftOver ? open.slice(1 - MAX_OPEN) : []), sentence];
      this.agreed = null;
      this.#until = until;
      this.#from = null;
    } else if (kind === 'type_text' && target && !text && open.length) this.emptied(target);
    else if (['type_text', 'click'].includes(kind) && target) this.#refilled();
    else if (kind === 'click' && outcome === 'finished' && open.length && screen.isChosen?.(x, y)) open.at(-1).clicksAgain = true;
  }

  // As with what the user has asked for in words, so that the next sentence doesn't bring it back.
  emptied(name) {
    if (!this.open.length) return;
    const sentence = this.open.at(-1);
    sentence.emptied = [...(sentence.emptied ?? []), name];
  }

  // The model may empty a box first and then type the new word into it.
  #refilled() {
    for (const one of this.open) one.emptied = one.emptied?.filter((name) => !this.screen.values[name]);
  }

  // Words that go on after a short pause belong to the same request.
  #goesOn() {
    return this.continues(this.#from - this.#until < SAME_REQUEST_GAP);
  }

  // The last sentence and those that it goes on from after a short pause.
  sameRequest() {
    return this.open.slice(
      Math.max(
        0,
        this.open.findLastIndex(({ continues }) => !continues),
      ),
    );
  }

  // The connection is gone. Gives back the sound since the last sentence, for the next one.
  cut() {
    const start = Math.max(0, this.#until - this.#trimmed, this.#chunks.length - RECENT_CHUNKS);
    this.#until -= start;
    return this.#chunks.slice(start);
  }

  // The sound that a new connection hears first: the request, a pause, and what was said since. It is to be added again.
  replay(live) {
    this.#chunks = [];
    this.#from = null;
    this.#until += this.said.length + PAUSE.length;
    return [...this.said, ...PAUSE, ...live];
  }
}
