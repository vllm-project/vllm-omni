// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Order-form settlement and recall/Send reconciliation used by the live loop.
export class OrderSettlement {
  comparing = false;
  done = false;
  #send = null;
  #recalled = null;
  #transcribing = false;
  #lacked = Infinity;

  constructor({ agent, screen, task, note, onMoved, onDirtyLayout, onPause, onAskNow }) {
    Object.assign(this, { agent, screen, task, note, onMoved, onDirtyLayout, onPause, onAskNow });
  }

  get isOpen() {
    return this.#send?.isOpen;
  }

  reset() {
    this.#send = null;
    this.#recalled = null;
    this.#transcribing = false;
    this.screen.transcripts = null;
    this.#lacked = Infinity;
  }

  changed() {
    this.done = true;
    this.comparing = true;
  }

  // With `isFinished` the user has only said that they are finished, whatever kind it sounded like. With `isOpen` the reply
  // said nothing, as an “um” does, so the question of the page is still open.
  understoodSend({ kind, isReply, isFinished, isOpen }, goOn) {
    this.#send = { kind, isReply, isFinished, isOpen };
    this.onMoved();
    if (this.comparing) goOn();
  }

  recalled(said, request, speaking, goOn) {
    this.#recalled = { said };
    this.fillSure(request, speaking);
    this.onMoved();
    if (this.comparing) goOn();
  }

  // What a plain transcript has for each of the sentences.
  transcribed(sentences, request, speaking, goOn) {
    this.#transcribing = false;
    this.screen.transcribed(sentences, this.#recalled?.said ?? {});
    this.fillSure(request, speaking);
    this.onMoved();
    if (this.comparing) goOn();
  }

  ensureRecalled() {
    if (this.agent.askRecall) this.#recall();
  }

  // The model has typed a name or a city that the page has written down differently. So the page asks for a transcript.
  #waitsForWords(said) {
    if (!this.agent.askWords || !said) return false;
    if (this.screen.doubts(said).length) this.#transcribe();
    return this.#transcribing;
  }

  #transcribe() {
    if (this.#transcribing || this.screen.transcripts) return;
    this.#transcribing = true;
    this.agent.askWords();
  }

  // The model fills in one field after the other, and the next sentence can cut it short. So what the page has written down
  // and a transcript has too is filled in at once. The fields stay where they are, so the model's steps still fit, but the
  // model has to see the form again before it is asked for more.
  fillSure(request, speaking) {
    const isWish = request?.kind === 'go_on' && !speaking;
    if (!this.task.fillsSure || !this.agent.askWords || !isWish || this.screen.moving || this.screen.sent) return;
    const { said } = this.#recall();
    if (!said || !this.screen.lacks(said).length) return;
    this.#transcribe();
    const sure = this.screen.fillSure(said);
    if (sure.length) this.onDirtyLayout();
    for (const [target, text] of sure) this.note('filled', { by: 'page', target, text });
  }

  #wantsToSend() {
    if (!this.#send) {
      this.#send = { kind: 'asking' };
      this.agent.askSend();
    }
    return this.#send;
  }

  // Two questions have to hear a wish to send. If only one does, or if the user has only said that they are finished, the
  // page asks the user, and the reply decides alone.
  #settleSend(said) {
    const { kind, isReply, isFinished, isOpen } = this.#wantsToSend();
    if (kind === 'asking') return 'compare';
    const heard = [kind === 'send', isReply ? kind === 'send' : said.send === 'yes'];
    const isAsked = this.screen.complete && isFinished;
    if (heard.every(Boolean) && !isAsked) {
      this.note('prepared', { by: 'page', target: this.screen.prepare() });
      return 'compare';
    }
    if ((heard.some(Boolean) || isAsked || isOpen) && this.screen.complete && this.task.asksReply) this.screen.question = this.task.asksReply.to;
    return 'pause';
  }

  // A Send waits until the form shows what the user said and nothing else, so that it never gets ready with a wrong value.
  allows(input) {
    if (!this.agent.askSend || !this.screen.sends(input)) return true;
    const { kind, isReply, isFinished } = this.#wantsToSend();
    const { asking, said } = this.agent.askRecall ? this.#recall() : {};
    if (kind === 'not_send' || isFinished) return 'unasked';
    if (kind === 'asking' || asking || this.#waitsForWords(said)) return null;
    if (said?.send === 'no' && !isReply) return 'unasked';
    return said && (said.question || this.screen.unsure(said) || this.screen.unheard(said).length || this.screen.lacks(said).length) ? 'early' : true;
  }

  goOn(finished, request) {
    const next = this.#next(finished, request);
    this.comparing = next === 'compare';
    if (next === 'pause') this.onPause();
    else if (next === 'ask') this.onAskNow();
  }

  // The model goes on as long as each answer brings the form nearer to what the user said, else the page writes the rest.
  // With nothing missing the page asks no more, because the model would then send the form or make something up.
  #next(finished, request) {
    if (finished || this.screen.ready || this.screen.sent) return 'pause';
    const withoutRecall = this.done ? 'pause' : 'ask';
    if (!this.agent.askRecall) return withoutRecall;
    const { asking, said } = this.#recall();
    if (asking || this.screen.moving) return 'compare';
    if (!said) return withoutRecall;
    const waits = this.#waitsForWords(said);
    const unheard = this.screen.unheard(said);
    if (unheard.length && request) return this.#write(unheard, 'taken_back');
    const lacks = this.screen.lacks(said);
    // The model empties a box less often than it is asked to, so the page doesn't wait for it.
    const emptied = lacks.filter(([, value]) => !value);
    if (emptied.length && request) return this.#write(emptied, 'emptied');
    const nearer = lacks.length < this.#lacked;
    this.#lacked = lacks.length;
    if (lacks.length && nearer && !this.done && !this.screen.complete) return 'ask';
    if (!request || waits) return 'compare';
    if (lacks.length) return this.#write(lacks, 'filled');
    if (this.screen.ask(said)) return 'pause';
    const mayBeSent = said.send === 'yes' || this.screen.complete;
    return this.agent.askSend && mayBeSent && !this.screen.refusal ? this.#settleSend(said) : 'pause';
  }

  #write(values, kind) {
    this.screen.write(values);
    for (const [target, text] of values) this.note(kind, { by: 'page', target, text });
    return 'compare';
  }

  #recall() {
    if (!this.#recalled) {
      this.#recalled = { asking: true };
      this.agent.askRecall();
    }
    return this.#recalled;
  }
}
