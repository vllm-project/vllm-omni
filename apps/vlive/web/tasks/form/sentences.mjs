// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { lastMinute } from '../../lib/protocol.mjs';
import { parseRequest, transcribing } from '../../models/index.mjs';

// How much surer than of anything else the model has to be that words are for somebody else, chosen on 876 recorded
// sentences. A Send is easier to hold back, because it costs the user one more sentence and not a value.
export const NOT_FOR_THE_FORM = 4;
export const NOT_A_WISH_TO_SEND = 3;
const AGAIN_TIMEOUT_MS = 3000;

// What the user's sentences say, one by one. Whatever is asked about a sentence is asked only once and kept in it.
export class Sentences {
  #session = new AbortController();
  #last = new AbortController();
  #slow = new Set();

  constructor({ task, screen, recording, questions }) {
    Object.assign(this, { task, screen, recording, questions });
  }

  // Counts until the session ends.
  get signal() {
    return this.#session.signal;
  }

  // Counts until the user has said something else.
  get lastSignal() {
    return this.#last.signal;
  }

  said() {
    this.#last.abort();
    this.#last = new AbortController();
  }

  stop() {
    this.#session.abort();
    this.#last.abort();
  }

  writeDown(sound, signal) {
    const { asksRecall } = this.task;
    return this.questions.answer(asksRecall, sound, signal, (text) => ({ said: parseRequest(asksRecall, text) }));
  }

  // What one sentence says by itself.
  alone(wish) {
    wish.alone ??= this.writeDown(lastMinute(wish.sound), this.signal);
    return wish.alone;
  }

  // The same, heard by two questions if the task wants that or the user has listed names. If the second one fails or takes
  // too long, the first decides.
  async twice(wish) {
    const { hearsTwice, asksRecallAgain } = this.task;
    if ((hearsTwice || this.screen.names?.length) && !this.#slow.has(asksRecallAgain)) wish.again ??= this.#again(wish);
    const [{ said: first }, second] = await Promise.all([this.alone(wish), wish.again]);
    return { first, second: second?.said, held: wish.held };
  }

  #again({ sound, held }) {
    const { asksRecallAgain } = this.task;
    return this.#inTime(asksRecallAgain, sound, (text) => ({ said: parseRequest(asksRecallAgain, text) }), held);
  }

  // A small card needs longer for this answer than the user should wait after every sentence. So one late answer is the last.
  async #inTime(question, sound, ...how) {
    const late = AbortSignal.timeout(AGAIN_TIMEOUT_MS);
    const answer = await this.questions.answer(question, lastMinute(sound), AbortSignal.any([this.signal, late]), ...how);
    if (late.aborted && answer.error) this.#slow.add(question);
    return answer;
  }

  // The words of one sentence. What comes too late doesn't count.
  transcript(wish) {
    const inTime = AbortSignal.any([this.signal, AbortSignal.timeout(AGAIN_TIMEOUT_MS)]);
    wish.transcript ??= this.questions.answer(this.task.asksWords ?? transcribing, lastMinute(wish.sound), inTime);
    return wish.transcript;
  }

  // The words of the whole last request.
  async heard() {
    const all = await Promise.all(this.recording.sameRequest().map((one) => this.transcript(one)));
    return all.map(({ heard }) => heard).join(' ');
  }

  // The user has said this while the page was asking whether it should send.
  isAboutSend({ answers }) {
    return Boolean(answers) && answers === this.task.asksReply?.to;
  }

  // What it replies to that question, also if the user goes on before the answer is there.
  replied(wish) {
    wish.reply ??= this.questions.answer(this.task.asksReply, [wish.answers, ...wish.sound], this.signal);
    return wish.reply;
  }

  // A sentence that puts nothing into the form.
  #isEmpty(said) {
    return Boolean(said) && [...this.screen.order, 'unclear'].every((name) => said[name] === '-');
  }

  // An “um” is no reply. Whatever else the user has said with it, a value or a stop, is one.
  async isNoAnswer(wish) {
    if (!this.task.asksReply?.kinds.no_answer || !this.isAboutSend(wish) || wish.isStopped) return false;
    if ((await this.replied(wish)).kind !== 'no_answer') return false;
    const [{ said }, { empties, sizes }] = await Promise.all([this.alone(wish), wish.wants]);
    return this.#isEmpty(said) && !empties?.length && !sizes && !wish.isStopped;
  }

  // After an “um” the next sentence is the reply, also if it comes before the page knows that. By then the user may have
  // clicked something else, and that was another order.
  async passOn() {
    let before;
    for (const one of this.recording.open) {
      const isSame = before && JSON.stringify(before.held) === JSON.stringify(one.held);
      if (isSame && !one.answers && (await this.isNoAnswer(before))) one.answers = before.answers;
      before = one;
    }
  }

  // Asked beside the question about Send, which easily takes “that's everything” for a wish. Only its “finished” counts.
  #end(wish) {
    wish.end ??= this.#inTime(this.task.asksFinished, wish.sound);
    return wish.end;
  }

  // Whoever says “that's everything” is finished, but hasn't asked to send anything yet, unless another sentence did. If
  // they say nothing else, it takes nothing back from the order that they `agreed` to before.
  async finishes() {
    const { asksFinished } = this.task;
    if (!asksFinished || this.#slow.has(asksFinished)) return {};
    const replied = this.recording.open.findLastIndex((one) => this.isAboutSend(one));
    const since = this.recording.open.slice(replied + 1);
    const [leads, kinds] = await Promise.all([
      Promise.all(since.map(({ elsewhere }) => elsewhere)),
      Promise.all(since.map((one) => this.#end(one))),
    ]);
    const counts = since.map(({ answers, isStopped }, at) => !isStopped && (answers || !(leads[at] > NOT_A_WISH_TO_SEND)));
    const ends = kinds.map(({ kind }, at) => counts[at] && kind === 'finished');
    if (!ends.includes(true)) return {};
    const said = (await Promise.all(since.map((one) => this.alone(one)))).map((one) => one.said);
    if (said.some((one, at) => counts[at] && !ends[at] && one?.send === 'yes')) return {};
    const isAll = said.every((one, at) => ends[at] && this.#isEmpty(one));
    const reply = this.recording.open[replied];
    const agreed = reply ? (await this.replied(reply)).kind === 'send' && JSON.stringify(reply.held) : since[0].agreed;
    return { isFinished: true, agreed: isAll && agreed };
  }

  // Two friends can say "go on, send it" to each other. What answers the page is for the page. If the user asked to send
  // just before such words, that wish still counts.
  async isNoWishToSend(limit) {
    const last = this.recording.open.at(-1);
    const isNoSend = async (one) => (await one.isBroughtBack) || (await one.elsewhere) > limit;
    const earlier = this.recording.sameRequest().slice(0, -1);
    if (last.answers || !(await isNoSend(last))) return false;
    const wished = async (one) => !(await isNoSend(one)) && (await this.alone(one)).said?.send === 'yes';
    return !(await Promise.all(earlier.map(wished))).includes(true);
  }

  // Every sentence that the form may not show yet, without words for somebody else and without a remark that comes after a
  // wish. What answers a question of the page always counts, and so does "My wife is called Ada" if the model has typed
  // Ada for it.
  async wishes() {
    await this.passOn();
    const isTyped = async (one) => this.screen.hasTyped?.((await this.alone(one)).said);
    const isElsewhere = async (one) => !one.answers && (await one.elsewhere) > NOT_FOR_THE_FORM && !(await isTyped(one));
    const aside = await Promise.all(this.recording.open.map(async (one) => (await this.isNoAnswer(one)) || isElsewhere(one)));
    const open = this.recording.open.filter((_, at) => !aside[at]);
    const isRemark = async (one) => (await one.isRemark) && !(await isTyped(one));
    const remarks = open.length > 1 ? await Promise.all(open.map(isRemark)) : [];
    return open.filter(({ answers }, at) => answers || !remarks[at] || !remarks.slice(0, at).includes(false));
  }
}
