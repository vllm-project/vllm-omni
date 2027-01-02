// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { MAX_HOLD_MS } from '../../lib/protocol.mjs';
import { NOT_FOR_THE_FORM } from './sentences.mjs';
import { SETTLE_MS } from './state.mjs';

const ONE_WORD = 50;
// How much surer than of anything else the model has to be, chosen on 876 recorded sentences.
const HEARS_A_STOP = 1;
const SURELY_A_STOP = 3;
// 1 of 238 stops came further than that on the full model, 4 came further than 3. It costs 1 of 183 orders its early start.
const FOR_THE_FORM = 4;
// No stop came further than this on either model, so a stop in the longer answer counts no more.
const NO_STOP = 7;
// The steps wait 3 seconds for the question about a stop, so the one beside it has to be faster. Its second look, only at
// words that are most likely for somebody else, has as long again.
const BELONGING_TIMEOUT_MS = 2000;
const OVERRULING_TIMEOUT_MS = MAX_HOLD_MS - 200;
// What has to go again comes with the longer answer, on an L4 after 3.1 s in half of all sentences and at most 4.3 s.
const WANTS_TIMEOUT_MS = MAX_HOLD_MS + 1000;
const after = (ms, value) => new Promise((resolve) => setTimeout(resolve, ms, value));

// Decides after every sentence if the steps stop, wait or go on, and if the sentence is meant for the page at all.
export class Stopping {
  isStopped = false;
  #sentences = 0;
  #settled = 0;
  #stopper = 0;
  #stopped = false;

  // `idle` shows what the page waits for: a sentence, or a "go on" after a stop. With true only if it shows one of them now.
  constructor({ task, screen, agent, recording, sentences, questions, note, idle }) {
    Object.assign(this, { task, screen, agent, recording, sentences, questions, note, idle });
  }

  // A stop has to last until something clearer is said, so every sentence keeps its question, and what they mean is put
  // together in the order in which they were said.
  said() {
    const { task, sentences } = this;
    const { signal } = sentences;
    const said = this.recording.sentence;
    const open = this.recording.open.at(-1);
    const request = this.questions.answer(task.asksStop, said, signal);
    const belongs = task.asksBelonging ? this.#belongs(said, open, request, signal) : Promise.resolve({});
    const answer = this.#hear(request, belongs);
    // Not from both answers, or a late one about the stop would keep the form waiting.
    open.elsewhere = belongs.then(({ leads }) => leads?.not_for_the_form ?? 0);
    // The second look can only bring a value back. What a friend is told to send stays with the friend.
    open.isBroughtBack = belongs.then(({ isNews, overruled }) => Boolean(isNews || overruled));
    // The form waits for it a second longer than the steps wait for a stop.
    const asked = performance.now();
    const wants = request.then(async ({ kind, says, empties = [], sizes }) => {
      const isLate = performance.now() - asked > WANTS_TIMEOUT_MS;
      if (empties.length && isLate && !(await belongs).overruled) this.note('emptied_late', { targets: empties });
      const clears = says && kind !== 'unclear' && (kind === 'stop' || task.asksStop.clears?.(says));
      return { empties, sizes, ...(says && { clears: Boolean(clears), isToOther: task.asksStop.isToOther?.(says) }) };
    });
    const isOver = after(WANTS_TIMEOUT_MS).then(() => belongs);
    open.wants = Promise.race([wants, isOver.then(({ overruled }) => (overruled ? wants : {}))]);
    const isRemark = ({ kind, leads, error }) => kind === 'unclear' && !error && !(leads?.for_the_form > 0);
    open.isRemark = said.length > ONE_WORD && answer.then(isRemark);
    const [before, sentence] = [this.#stopped, ++this.#sentences];
    // The form waits for the answer about the reply, so it's asked now and not only when the form is compared.
    if (task.asksReply?.kinds.no_answer) sentences.passOn().then(() => sentences.isAboutSend(open) && sentences.replied(open));
    const understood = this.#understand(said, { answer, request }, open, before, sentence, signal);
    this.#stopped = understood.then(async (isStop) => {
      return isStop || ((await answer).isEarly && this.#stopLate(said, request, open, before, sentence, signal));
    });
  }

  // The steps have begun because the shorter answer was sure. If it was only a little surer, a stop in the longer one still
  // counts, but as always not one in an order. Of 62 wishes that sure, the longer answer took one for a stop, and three
  // more were to take the size off again, where stopping is right.
  async #stopLate(said, request, open, before, sentence, signal) {
    const [{ kind, says }, wasStopped] = await Promise.all([request, before]);
    const isStop = kind === 'stop' || (says && wasStopped && this.task.asksStop.holdsOnlySend?.(says));
    if (!isStop || (said.length <= ONE_WORD && !wasStopped) || this.screen.given((await this.sentences.alone(open)).said) > 1) return false;
    return !signal.aborted && this.#understand(said, { answer: request, request }, open, before, sentence, signal);
  }

  // "Fiona has moved to Cambridge" is news for the form if the shirt is for Fiona, but sounds like talk with somebody else.
  // So a sentence that names something for the form is set aside only if a second look agrees. "One size up" and "on we go"
  // name nothing, and there the longer answer about the stop decides. The size that is written down then is a guess.
  async #belongs(said, sentence, request, signal) {
    const { task, screen } = this;
    const ask = (question) => this.questions.answer(question, said, AbortSignal.any([signal, AbortSignal.timeout(BELONGING_TIMEOUT_MS)]));
    const first = await ask(task.asksBelonging);
    if (!task.asksBelongingAgain || !(first.leads?.not_for_the_form > NOT_FOR_THE_FORM)) return first;
    // What is most likely for somebody else can wait until the longer answer is there. On an L4 that takes about 3 s.
    this.agent.holdLonger(MAX_HOLD_MS);
    const again = async () => {
      const { said: written } = await this.sentences.alone(sentence);
      if (screen.given(written)) {
        const second = await ask(task.asksBelongingAgain);
        if (second.leads?.for_the_form > 0) return { ...second, isNews: true };
        if (screen.given({ ...written, Size: '' })) return first;
      }
      const { empties, sizes, continues } = await request;
      return empties || sizes || continues ? { overruled: first.leads } : first;
    };
    return Promise.race([again(), after(OVERRULING_TIMEOUT_MS, first)]);
  }

  // While somebody else talks, each of the two questions misses stops that the other one hears. If the second one is sure
  // that the words were for somebody else, they neither stop the steps nor start them again, unless the first one has
  // overruled it. Its answer is the shorter one, so where it decides alone, neither a stop nor an order waits for the other.
  // After a stop the steps begin again at once only if it is surer still, and "and don't send it" stops them again.
  async #hear(first, second) {
    const { leads, isNews, overruled } = await second;
    if (leads?.stop > HEARS_A_STOP) return { kind: 'stop', leads };
    if (leads?.not_for_the_form > NOT_FOR_THE_FORM) return { kind: 'unclear', leads };
    if (this.task.startsWhenSure && !isNews && leads?.for_the_form > (this.isStopped ? NO_STOP : FOR_THE_FORM)) {
      return { kind: 'go_on', leads, ...((this.isStopped || leads.for_the_form <= NO_STOP) && { isEarly: true }) };
    }
    return { ...(await first), ...(leads && { leads }), ...(overruled && { overruled }) };
  }

  async #understand(said, { answer: first, request }, open, before, sentence, signal) {
    const { task, screen, agent, sentences } = this;
    const asked = performance.now();
    const written = task.asksRecall && sentences.alone(open);
    if (task.fillsSure) sentences.transcript(open);
    if (this.isStopped) agent.hold();
    let answer = await first;
    if (answer.kind === 'stop' && sentence > this.#settled) {
      this.isStopped = true;
      this.#stopper = Math.max(this.#stopper, sentence);
      agent.hold();
      // The first question alone can't stop an order, because it also hears a stop in "Medium, no, wait, small, for Ivy".
      // Its second look asks the same question again, so it can't judge a stop that only the other question heard.
      const isFromFirst = !(answer.leads?.stop > HEARS_A_STOP);
      if (isFromFirst && written && screen.given((await written).said) > 1) answer.kind = 'go_on';
      else if (isFromFirst && task.asksAgain && said.length <= ONE_WORD) {
        const again = await this.questions.answer(task.asksAgain, said, signal);
        if (again.heard !== undefined) answer = again;
        else answer.error = again.error;
      } else if (!isFromFirst) {
        // "No need to wait for me" sounds like a stop to the shorter question. The page stops at once, but the longer one
        // can take that back. A sure stop stays one if the longer answer speaks of stopping as well, because that can mix
        // in what somebody else says: "to stop and correct the direction to the bakery".
        if (sentence === this.#sentences && !this.recording.isSpeaking) this.idle();
        const { kind, says, empties, sizes, continues } = await request;
        const isWish = empties || sizes || continues || !task.asksStop.saysStop?.(says ?? '');
        if (kind === 'go_on' && (isWish || answer.leads.stop <= SURELY_A_STOP)) answer = { ...answer, kind, says };
      }
    }
    const saidStop = answer.kind === 'stop';
    // After a stop, a remark doesn't start the steps again, and neither does a question that failed.
    // "And don't send it" after a stop holds back the Send as well, not only the Send.
    const isNoWish = answer.kind === 'unclear' || (answer.says && task.asksStop.holdsOnlySend?.(answer.says));
    if (isNoWish && (await before)) answer.kind = 'stop';
    if (signal.aborted) return false;
    this.#settled = Math.max(this.#settled, sentence);
    if (answer.kind === 'stop' && sentence === this.#settled) this.#forget(open);
    const { kind, error, ...rest } = answer;
    this.note('request', { asks: kind, ...(error && error !== 'chat_completions_unsupported' && { error }), ...rest, ms: Math.round(performance.now() - asked) });
    if (sentence === this.#sentences) {
      this.isStopped = kind === 'stop';
      agent.understood(answer);
    } else if (this.isStopped && kind !== 'stop' && sentence === this.#settled && this.#stopper <= sentence) {
      // A wish took the stop back, so what was said after it holds the steps no longer than usual.
      this.isStopped = false;
      agent.hold(MAX_HOLD_MS);
    }
    this.idle(true);
    const changed = saidStop && task.asksChange && sentence === this.#sentences && (await this.#change(said, sentence, signal));
    if (!changed || !task.goesOnAfterChange) return kind === 'stop';
    this.isStopped = false;
    this.idle();
    agent.changed();
    return false;
  }

  // After a stop the page brings back nothing from before it, also no yes, and a form that got ready in the meantime isn't
  // ready.
  #forget(last) {
    const { screen, recording } = this;
    if (screen.ready) screen.heard();
    this.agent.forgetKept();
    Object.assign(screen, { said: {}, either: [] });
    for (const one of recording.open.slice(0, recording.open.indexOf(last) + 1)) one.isStopped = true;
  }

  // "Enough of Paris, write Tver" can be taken for a stop. The page has stopped by now, so it can ask what the sentence
  // still wants, and makes that one change, if the sentence written down has the same value: alone, that question hears a
  // city in "Freeze!". Anything said or clicked in the meantime counts more. Says if it changed one.
  async #change(said, sentence, signal) {
    const { screen, recording } = this;
    const { layout } = screen;
    const open = recording.open.at(-1);
    const [{ heard, field, value, error }, { said: written }] = await Promise.all([
      this.questions.answer(this.task.asksChange, said, signal),
      this.sentences.alone(open),
    ]);
    if (screen.moving) await after(SETTLE_MS);
    if (signal.aborted) return false;
    const current = sentence === this.#sentences && !recording.isSpeaking && layout === screen.layout;
    const isWritten = field && screen.isSame(value, written?.[field]);
    // If the steps had begun, the model may have made the change before the stop was heard.
    const isMade =
      isWritten && current && [screen.values, open.held].map((held) => screen.isSame(value, held[field])).join() === 'true,false';
    const target = isWritten && current ? (isMade ? field : screen.fill(field, value)) : null;
    this.note('change', { by: 'page', heard, field, value, written: written?.[field], target, error });
    // "Strike the small, I'll ask my sister." The model clicks the size again to take it off, but that came after the stop.
    // But not after "Wait, is the small one big enough?"
    const trimmedHeard = String(heard ?? '').trimEnd();
    const isAsked = trimmedHeard.endsWith('?') || trimmedHeard.endsWith('？');
    const isStruck = !field && current && !isAsked && open.clicksAgain && screen.namesSize(heard, written);
    if (isStruck) {
      screen.write([['Size', '']]);
      this.note('emptied', { by: 'page', target: 'Size', text: '' });
      recording.emptied('Size');
    }
    return target !== null || isStruck;
  }
}
