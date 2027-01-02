// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {
  belonging, belongingNews, changing, entering, finishing, live, reallyStopping, recalling, recallingAgain,
  replying, sending, stopping, transcribing,
} from '../../models/index.mjs';
import { Ordering } from './order_decider.mjs';
import { Sentences } from './sentences.mjs';
import { namesFrom } from './spelling.mjs';
import { Form, SETTLE_MS } from './state.mjs';
import { Stopping } from './stop_decider.mjs';

export { SETTLE_MS };

function createController({ task, screen, agent, recording, questions, note, idle }) {
  const sentences = new Sentences({ task, screen, recording, questions });
  const shared = { task, screen, agent, recording, sentences, questions, note };
  const stopping = new Stopping({ ...shared, idle });
  const ordering = new Ordering({ ...shared, stopping });
  return {
    get isStopped() {
      return stopping.isStopped;
    },
    said() {
      sentences.said();
      if (task.asksStop) stopping.said();
    },
    stop() {
      sentences.stop();
    },
    askSend: () => ordering.askSend(),
    askRecall: () => ordering.askRecall(),
    askWords: () => ordering.askWords(),
  };
}

export const form = {
  Screen: Form,
  actions: ['click', 'type_text'],
  plans: true,
  asksStop: stopping,
  asksAgain: reallyStopping,
  asksBelonging: belonging,
  startsWhenSure: true,
  asksBelongingAgain: belongingNews,
  asksChange: changing,
  asksEntry: entering,
  goesOnAfterChange: true,
  asksSend: sending,
  // Without this “that's a wrap” can get the form ready. It costs one more short question for every sentence.
  asksFinished: finishing,
  // With the shorter `agreeing` the question is gone after an “um”.
  asksReply: replying,
  keepsSteps: true,
  // Only for a model that answers in about 0.3 seconds, and only here: a step that comes too early can be undone, waits if
  // the user goes on, and is never a Send without a question.
  startsEarly: false,
  asksRecall: recalling,
  // A second question can write every sentence down too, and where the two differ the page asks. On 167 recorded orders
  // that was no better than the first question alone, and the page knew later what was said.
  hearsTwice: false,
  asksRecallAgain: recallingAgain,
  asksWords: transcribing,
  fillsSure: true,
  maxSteps: 20,
  stopsWhenStuck: true,
  createController,
  setNames: (screen, text) => (screen.names = namesFrom(text)),
  target: 'target',
  hint:
    'Press Start and say “My name is Ada, I live in Paris and I want a large. Then send it.” ' +
    'The model gets the form ready, and only you can send it, by clicking Send.',
  label: 'A T-shirt order form with a name, a city, three sizes and a Send button',
  changed: 'the form changed',
  ...live.form,
  outcomes: {
    hit: ({ kind, target, text }) => (kind === 'click' ? `clicked ${target}` : text ? `typed “${text}” into ${target}` : `emptied ${target}`),
    empty: ({ kind }) => `${kind === 'click' ? 'clicked' : 'typed'}, but nothing changed`,
    stale: ({ kind }) => `${kind === 'click' ? 'click' : 'text'} not applied, the form had changed`,
    finished: ({ kind }) => `${kind === 'click' ? 'click' : 'text'} not applied, you had said stop`,
  },
};
