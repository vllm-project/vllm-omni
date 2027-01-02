// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { FATAL_ERRORS } from '../lib/protocol.mjs';
import { extractNumbers, goesOn, normalizeTokens, tellsApart, without } from '../lib/text.mjs';
import { listing, talk, writeDown } from '../models/index.mjs';
import { Listening } from './listening.mjs';

// The loop of a task in which the page asks the model once which steps the user wants, and carries out only these.
const MOST_QUESTIONS = 3;
// Structured tool-field checks (`wish` from `steps` tool schema + `Intl.Segmenter` quantifier check).
const isNothingWish = (wish) => {
  const toks = normalizeTokens(wish);
  return (toks.length === 1 && toks[0] === 'nothing') || (toks.length === 2 && toks[0] === 'do' && toks[1] === 'nothing');
};
const STEP_WISH_HEADS = new Set(['add', 'write', 'put', 'run']);
const needsFurtherStep = (wished) => STEP_WISH_HEADS.has(normalizeTokens(wished)[0] ?? '');
const meansSeveralTargets = (meant, list = null) =>
  Boolean(list?.multipleTargets) ||
  extractNumbers(meant).some((n) => n >= 2) ||
  normalizeTokens(meant).some((tok) => tok === 'all' || tok === 'both');
// The user can see each step and speak up before the next one.
const PAUSE_MS = 400;
const NOTHING_DONE = 'Nothing was done.';
const NOTHING_MORE = 'Nothing more was done.';
const STOPPED = 'I stopped here.';
const NOT_UNDERSTOOD = 'Not finished: I could not find out what you want. Please say it again.';
const MORE_LEFT = 'I stopped here. Please say what is left to do.';

const answer = (can) => ({
  question: ({ screenshot, done, wish }) => ({
    instructions: listing.answering(can),
    before: [listing.picture(screenshot()), listing.context(listing.probably(wish, done))],
    maxTokens: 120,
  }),
  read: (text) => text.trim(),
});

const written = {
  question: ({ sound }) => ({ sound, after: [{ type: 'text', text: writeDown('English') }], maxTokens: 220 }),
  read: (text) => text.trim(),
};

export { sessionUpdate } from './listening.mjs';

export class Agent extends Listening {
  #before = null;
  #request = null;
  #stopped = false;

  stop() {
    this.#stopped = true;
    super.stop();
  }

  get standing() {
    const req = this.#request;
    if (!req) return null;
    return {
      job: req.heard,
      state: req.isStopped ? 'stopped' : req.ending ? 'halted' : 'done',
      ending: req.ending,
      question: '',
      answer: '',
      steps: req.done.map(({ does }) => `${does} (the page changed)`),
      pressed: [],
      submitted: [],
      waited: false,
    };
  }

  endingOf({ code, message }) {
    return FATAL_ERRORS[code] ?? message;
  }

  // Without the page the session can't go on, also when the user has said something else meanwhile.
  failed(error) {
    console.error(error);
    this.end(error.message);
  }

  // Whether the next sentence belongs to the one before, which came just before it if it is `soon`.
  continues(soon) {
    return soon && !this.#request?.isStopped;
  }

  // The user has finished a sentence. `continued` means that it belongs to the one before.
  async said(continued) {
    this.#stopped = false;
    const signal = this.newTurn();
    if (!continued || !this.#request) {
      if (this.#request?.heard) this.#before = this.#request;
      // `sound` is what the user has asked for, and `since` what they have said since then and may be a stop.
      this.#request = { heard: '', done: [], doing: null, offered: [], ending: '', sound: this.recorded(), since: [] };
    } else {
      this.#request.since = [...this.#request.since, ...this.recorded()];
    }
    const request = this.#request;
    const settle = (ending) => {
      request.ending = ending;
      this.#settle(request);
    };
    return this.inTurn(signal, () => this.#carryOut(request, signal), settle);
  }

  // Returns null when no answer came that can be used. The log then says why.
  async #put({ question, read }, about, signal) {
    const asked = question(about);
    const toWorker = this.isSplit && !asked.sound;
    const ask = toWorker ? (this.askWorker ?? this.ask) : this.ask;
    const payload = toWorker
      ? {
          ...asked,
          silent: true,
          ...(about.heard && { after: [...(asked.after ?? []), { type: 'text', text: `The user says: "${about.heard}"` }] }),
        }
      : asked;
    try {
      const raw = await ask(payload, signal);
      if (signal?.aborted || this.#stopped) return null;
      return read(raw, about);
    } catch (error) {
      if (!signal?.aborted && !this.#stopped) this.note('wish', { error: error.message });
      return null;
    }
  }

  // What was said since then is no stop, so it belongs to what the user has asked for.
  #settle(request) {
    Object.assign(request, { sound: [...request.sound, ...request.since], since: [] });
  }

  // Whether what the user said last means that nothing more is to be done. `list` is what all of it together asks for, and
  // `before` the words before it. They aren't known yet if the user went on speaking before their list came.
  async #isStop({ heard, wish, turnIntent = null }, before, { sound, since }, signal) {
    const question = (about) => ({ ...talk.question(about), sound: since });
    const wants = await this.#put({ question, read: talk.read }, { job: wish, state: 'new' }, signal);
    if (signal?.aborted || this.#stopped) return false;
    this.note('talk', { wants });
    if (wants !== 'stop') return false;
    const first = before || (await this.#put(written, { sound }, signal)) || '';
    if (signal?.aborted || this.#stopped) return false;
    const fullIntent = turnIntent && typeof turnIntent === 'object' ? turnIntent : null;
    return !goesOn(first, heard, fullIntent);
  }

  // Returns what the user is told at the end. It is empty when everything on the list is done.
  async #carryOut(request, signal) {
    const { screen, screenshot, task } = this;
    const before = request.heard;
    let [follow, wished, missed] = ['', '', ''];
    const told = [];
    const tell = (...more) => [...told, ...more].join(' ');
    if (signal?.aborted || this.#stopped) return '';
    if (this.isSplit && !request.heard && request.sound.length) {
      request.heard = (await this.#put(written, { sound: request.sound }, signal)) ?? '';
      if (signal?.aborted || this.#stopped) return '';
    }
    for (let asked = 1; asked <= MOST_QUESTIONS; asked += 1) {
      if (signal?.aborted || this.#stopped) return '';
      const controls = await screen.controls();
      if (signal?.aborted || this.#stopped) return '';
      const about = { controls, screenshot, done: request.done, before: this.#before, missed, follow, heard: request.heard };
      const list = await this.#put(task.list, about, signal);
      if (signal?.aborted || this.#stopped) return '';
      if (!list) return NOT_UNDERSTOOD;
      const { heard, wish, steps, ending } = list;
      if (ending && !told.includes(ending)) told.push(ending);
      this.note('wish', list);
      request.heard = heard || request.heard;
      if (!steps.length && !told.length && (asked === 1 || missed || follow)) {
        const isOver = follow ? !needsFurtherStep(wished) : isNothingWish(wish);
        if (missed || isOver) {
          const nothing = request.done.length ? NOTHING_MORE : NOTHING_DONE;
          const answered = await this.#answer({ ...about, wish }, signal);
          if (signal?.aborted || this.#stopped) return '';
          return answered || (missed && nothing);
        }
        missed = follow ? wished : wish;
        follow = '';
        continue;
      }
      missed = '';
      // “Cancel that” can also mean the last line, and the list then only takes it back.
      if (request.since.length && steps.some(({ act }) => act !== 'undo')) {
        const isStopped = await this.#isStop(list, before, request, signal);
        if (signal?.aborted || this.#stopped) return '';
        if (isStopped) {
          Object.assign(request, { isStopped, doing: steps[0], offered: [] });
          return request.done.length ? STOPPED : NOTHING_DONE;
        }
        this.#settle(request);
      }
      for (const [index, step] of steps.entries()) {
        if (signal?.aborted || this.#stopped) return '';
        const left = steps.slice(index + 1);
        request.doing = step;
        const options = step.big ? this.#options(step, list, request, follow) : [];
        if (options.length) {
          request.offered = [...step.big, ...options];
          const others = left.filter(({ big = [] }) => !big.some((name) => options.includes(name)));
          return tell(notFinished(`Which one do you mean: ${request.offered.join(' or ')}?`, others));
        }
        if (signal?.aborted || this.#stopped) return '';
        const taken = await this.screen.take(step);
        if (!taken) return signal?.aborted || this.#stopped ? '' : tell(notFinished(screen.prompt, left));
        request.doing = left[0] ?? null;
        request.done.push(step);
        if (step.told) told.push(step.told);
        this.note('step', { does: step.does });
        if (signal?.aborted || this.#stopped) return '';
        await new Promise((resolve) => setTimeout(resolve, PAUSE_MS));
        if (signal?.aborted || this.#stopped) return '';
      }
      [follow, wished] = [list.follow, wish];
      const isNew = ({ name }) => !controls.some((known) => known.name === name);
      const nextControls = await screen.controls();
      if (signal?.aborted || this.#stopped) return '';
      if (!follow && !nextControls.some(isNew)) return tell();
    }
    return tell(MORE_LEFT);
  }

  // What else could be meant. If the page has just asked which of them it is, this sentence is the answer. Several big steps
  // count as meant if the user has named each of them or says “both”, or if they come from the text that was opened.
  #options({ big }, list, { offered }, follow) {
    const { heard, notMeant, steps, others } = list;
    const meant = without(heard, notMeant);
    const listed = steps.flatMap((step) => step.big ?? []);
    const known = [...big, ...offered, ...(this.#before?.offered ?? []), ...(follow || meansSeveralTargets(meant, list) ? listed : [])];
    const ruledOut = (name) => big.some((one) => tellsApart(meant, one, name) || tellsApart(notMeant, name, one));
    return [...new Set([...listed, ...others])].filter((name) => !known.includes(name) && !ruledOut(name));
  }

  async #answer(about, signal) {
    if (signal?.aborted || this.#stopped) return '';
    await this.screen.look?.();
    if (signal?.aborted || this.#stopped) return '';
    const text = await this.#put(answer(this.task.list.can), about, signal);
    if (signal?.aborted || this.#stopped) return '';
    if (!text) return NOT_UNDERSTOOD;
    this.note('text', { text });
    return '';
  }
}

// `reason` is about the step that was not done, `left` is what would have come after it.
const notFinished = (reason, left) => (left.length ? `${reason} Still to do: ${listing.listed(left)}.` : reason);
