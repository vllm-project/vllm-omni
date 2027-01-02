// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { lastMinute, PAUSE } from '../../lib/protocol.mjs';
import { NOT_A_WISH_TO_SEND, NOT_FOR_THE_FORM } from './sentences.mjs';

// "Send it to Grandma!" between friends can come close to that. From here on the page asks "Shall I send the order now?".
const MAYBE_NO_WISH_TO_SEND = 0;
const NOTHING = { send: 'no' };

// Decides what the form should hold after everything that was said, and if the user wants to send it.
export class Ordering {
  constructor({ task, screen, agent, recording, sentences, questions, stopping, note }) {
    Object.assign(this, { task, screen, agent, recording, sentences, questions, stopping, note });
  }

  // Only what was said last can be a wish to send, or the reply to the page's own question about it.
  async askSend() {
    const { task, screen, recording, sentences } = this;
    const signal = sentences.lastSignal;
    const asked = performance.now();
    const last = recording.open.at(-1);
    await sentences.passOn();
    if (signal.aborted) return;
    const isReply = sentences.isAboutSend(last);
    const [answer, isNoWish, isMaybeNone, { isFinished, agreed }, isOpen] = await Promise.all([
      isReply ? sentences.replied(last) : this.questions.answer(task.asksSend, recording.said, signal),
      sentences.isNoWishToSend(NOT_A_WISH_TO_SEND),
      sentences.isNoWishToSend(MAYBE_NO_WISH_TO_SEND),
      isReply ? {} : sentences.finishes(),
      sentences.isNoAnswer(last),
    ]);
    // “A small, sent to Miami, please” only says where it goes, and “Submit, or I'll tickle you!” is for a child. The
    // question easily takes both for a wish to send.
    const isNone = async () => task.asksSend.isAddress?.(await sentences.heard()) || (await last.wants)?.isToOther;
    const isMaybe = isMaybeNone || (answer.kind === 'send' && !isReply && (await isNone()));
    if (signal.aborted) return;
    const order = JSON.stringify(screen.values);
    const isAgreed = !isNoWish && (isReply ? answer.kind === 'send' : agreed === order);
    if (isAgreed) recording.agreed = order;
    const kind = isAgreed ? 'send' : isNoWish || isMaybe || answer.kind === 'no_answer' ? 'not_send' : answer.kind;
    // A wish that may be none is asked about, just like “that's everything”.
    const isAsked = !isNoWish && !isAgreed && (isFinished || (isMaybe && answer.kind === 'send'));
    const how = { ...((isReply || isAgreed) && { isReply: true }), ...(isOpen && { isOpen }), ...(isAsked && { isFinished: true }) };
    const cleanErr = answer.error && answer.error !== 'chat_completions_unsupported' ? answer.error : undefined;
    this.note('request', { asks: kind, ...(cleanErr && { error: cleanErr }), ...how, ms: Math.round(performance.now() - asked) });
    this.agent.understoodSend({ ...answer, kind, ...how });
  }

  async askRecall() {
    const { screen, recording, sentences } = this;
    const signal = sentences.lastSignal;
    const asked = performance.now();
    const last = recording.open.at(-1);
    const wishes = await sentences.wishes();
    if (signal.aborted) return;
    if (!last.answers && !wishes.includes(last) && (await last.elsewhere) > NOT_FOR_THE_FORM) this.note('elsewhere');
    const sound = lastMinute(wishes.flatMap(({ sound, answers }, at) => [...(at ? (answers ? [answers] : PAUSE) : []), ...sound]));
    // A reply says nothing without the question of the page, and then the first question decides alone, for the sentences
    // before it as well. Only a listed name can depend on what the reply says by itself. What the user has clicked counts
    // like a sentence.
    const reply = wishes.findLastIndex(({ answers }) => answers);
    const heardIn = async (one) => {
      const { empties = [], sizes, clears } = await one.wants;
      const wants = { empties: [...empties, ...((clears !== false && one.emptied) || [])], sizes, clears };
      const at = wishes.indexOf(one);
      if (one.answers) {
        // Only after "one size up" does the page need to know if the reply names a size.
        const isAfterStep = (await Promise.all(wishes.slice(0, at).map((other) => other.wants))).some((other) => other.sizes);
        const size = isAfterStep ? (await sentences.alone(one)).said?.Size : '';
        const { first, second } = screen.names?.length ? await sentences.twice(one) : {};
        return { answers: one.answers, held: one.held, size, ...(first && { reply: first, again: second }), ...wants };
      }
      const isAlone = at <= reply && !one.again;
      const heard = isAlone ? { first: (await sentences.alone(one)).said, held: one.held } : await sentences.twice(one);
      return { ...heard, ...wants };
    };
    const clicked = (one) => (one.clicked ? [{ first: { ...one.clicked, isClick: true } }] : []);
    const opinions = recording.open.flatMap((one) => [...(wishes.includes(one) ? [heardIn(one)] : []), ...clicked(one)]);
    const written = () => (wishes.length > 1 ? sentences.writeDown(sound, signal) : sentences.alone(wishes[0]));
    const { said: all, error } = wishes.length ? await written() : { said: NOTHING };
    const given = [...(await Promise.all(opinions)), ...clicked(screen)];
    const { said: listed, opinions: named } = screen.listed(all, given);
    const heard = screen.counted(named);
    const alone = heard.map(({ first }) => first ?? null);
    const isNoWish = await sentences.isNoWishToSend(NOT_A_WISH_TO_SEND);
    if (signal.aborted) return;
    const said = all && screen.weighed(screen.sorted(isNoWish ? { ...listed, send: 'no' } : listed, alone), heard);
    const [name, another] = said ? screen.differs(said) : [];
    const sure = name && !another ? await this.#askChanged(name, said, sound, wishes, signal) : said;
    if (signal.aborted) return;
    if (sure && !this.stopping.isStopped) screen.said = sure;
    const [once, again] = ['first', 'second'].map((which) => given.map((one) => one[which] ?? null));
    this.note('recalled', {
      said: sure,
      ...(once.length > 1 && { alone: once }),
      ...(again.some(Boolean) && { again }),
      ...(error && error !== 'chat_completions_unsupported' && { error }),
      ms: Math.round(performance.now() - asked),
    });
    this.agent.recalled(sure);
  }

  async askWords() {
    const { sentences } = this;
    const signal = sentences.lastSignal;
    const asked = performance.now();
    const all = await Promise.all((await sentences.wishes()).map((wish) => sentences.transcript(wish)));
    if (signal.aborted) return;
    const words = all.map(({ heard = null }) => heard);
    const trErr = all.find(({ error: e }) => e && e !== 'chat_completions_unsupported')?.error;
    this.note('transcribed', { sentences: words, ...(trErr && { error: trErr }), ms: Math.round(performance.now() - asked) });
    this.agent.transcribed(words);
  }

  // The question about a change names one field only, and for “Rome, small.” often none. So beside a size a third question
  // is asked about the name or city, at the same time.
  async #askChanged(name, said, sound, wishes, signal) {
    const { screen } = this;
    const isWanted = screen.saysSize(said) && this.#isWanted(said[name], name, wishes, signal);
    const change = await this.questions.answer(this.task.asksChange, sound, signal);
    const isOpen = !change.field || screen.isSizeOf(said, change.field, change.value);
    return isOpen && (await isWanted) ? said : screen.changed(name, said, change);
  }

  // “Medium, and it goes to Rome” is a wish, “Medium. I hear it's raining in Rome” only mentions it. The last sentence with
  // the name or city counts.
  async #isWanted(value, name, wishes, signal) {
    const { screen } = this;
    const isSame = (word) => screen.isSame(value, screen.spelled(word));
    const alone = await Promise.all(wishes.map((one) => this.sentences.alone(one)));
    const at = alone.findLastIndex(({ said }) => isSame(said?.[name]));
    const entry = await this.questions.answer(this.task.asksEntry, lastMinute(wishes.at(at).sound), signal);
    return entry.kind === 'new_entry' && isSame(entry.value);
  }
}
