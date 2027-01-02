// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { HEIGHT, WIDTH } from '../../lib/canvas.mjs';
import { argumentsOf, practice } from '../../models/index.mjs';
import * as listLoop from '../../runtime/list_loop.mjs';
import { ChromeTab } from './chrome_tab.mjs';

export class TabScreen {
  constructor({ tabId, onMoved, onEnd }) {
    Object.assign(this, { tab: new ChromeTab(tabId), onMoved, onEnd, message: '', prompt: '', picture: null, closed: true });
  }

  async attach() {
    this.closed = false;
    try {
      await this.tab.open((reason) => this.onEnd(reason));
    } finally {
      if (this.closed) this.tab.close();
    }
  }

  detach() {
    this.closed = true;
    this.tab.close();
  }

  heard() {
    this.prompt = '';
  }

  controls() {
    return this.tab.controls();
  }

  async take({ name, text, then }) {
    const refused = (await this.tab.act(name, text)) ?? (then && (await this.tab.act(then, null)));
    this.prompt = refused ?? '';
    return !refused;
  }

  async look() {
    this.picture = await this.tab.picture();
    this.onMoved();
  }

  click() {
    this.message = 'Click in the tab itself.';
    return null;
  }

  draw(context) {
    context.fillStyle = 'rgb(60, 64, 72)';
    context.fillRect(0, 0, WIDTH, HEIGHT);
    if (this.picture) {
      const { width, height } = this.picture;
      const scale = Math.min(WIDTH / width, HEIGHT / height);
      const [w, h] = [width * scale, height * scale];
      context.drawImage(this.picture, (WIDTH - w) / 2, (HEIGHT - h) / 2, w, h);
      return;
    }
    context.fillStyle = 'white';
    context.font = '24px sans-serif';
    context.fillText('When you ask about the page, the picture', 40, HEIGHT / 2 - 16, WIDTH - 80);
    context.fillText('that the model gets of it is shown here.', 40, HEIGHT / 2 + 20, WIDTH - 80);
  }
}

function usable(controls) {
  const things = controls.map((control, i) => {
    const next = controls[i + 1];
    return { ...control, own: control.field && next?.harmless && !next.field ? next.name : '' };
  });
  return things.filter(({ name }) => !things.some(({ own }) => own === name));
}

function question({ controls, done, before, missed }) {
  const things = usable(controls);
  const fields = things.filter(({ field }) => field).map(({ name }) => name);
  const buttons = things.filter(({ field }) => !field).map(({ name }) => name);
  return practice.list({ things, fields, buttons, done, before, missed });
}

function read(text, { controls }) {
  const { heard, not_meant: notMeant, wish, steps: named, also_fits: others } = argumentsOf(text);
  const things = usable(controls);
  const all = named.map(({ add, to, press }) =>
    add
      ? { name: to, text: add, then: things.find(({ name }) => name === to)?.own, does: practice.does.write(add, to) }
      : { name: press, text: null, does: practice.does.press(press) },
  );
  const wrong = all.find((step) => !controls.some(({ name }) => name === step.name));
  if (wrong) throw new Error(`the model named “${wrong.name}”, which is not on the page`);
  const buttons = controls.filter(({ field }) => !field).map(({ name }) => name);
  const big = controls.filter(({ harmless }) => !harmless).map(({ name }) => name);
  const steps = all.map((step) => (big.includes(step.name) ? { ...step, big: [step.name] } : step));
  return { heard, notMeant, wish, others: buttons.filter((name) => others?.includes(name)), follow: '', steps, ending: '' };
}

export const tab = {
  Screen: TabScreen,
  loop: listLoop,
  list: { question, read, can: practice.CAN },
  target: 'target',
  hint: 'Press Start and say what to do on the practice page. The model can use this one page and nothing else.',
  label: 'The last picture of the practice page that the model got',
  outcomes: {},
};
