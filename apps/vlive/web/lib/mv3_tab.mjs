// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Shared Chrome MV3 tab session lifecycle for `ChromeTab` (practice) and `Website` (browser jobs):
// tracks windowId, registers/cleans runtime & tab listeners (including `onRemoved`), executes tab scripts, and clears badges safely.
export const NOT_IN_FRONT = 'Another tab is in front now. Press Start to go on.';
const TAB_CLOSED = 'The tab was closed.';

export class Mv3Tab {
  #listeners = [];

  constructor(id) {
    this.id = id;
    this.windowId = undefined;
  }

  listen(event, listener) {
    if (!event?.addListener) return;
    event.addListener(listener);
    this.#listeners.push([event, listener]);
  }

  watchBase(onEnd) {
    this.listen(chrome.runtime?.onMessage, (message, sender) => {
      if (sender?.tab?.id === this.id && message === 'stop') onEnd('Stopped');
    });
    this.listen(chrome.tabs?.onRemoved, (id) => {
      if (id === this.id) onEnd(TAB_CLOSED);
    });
    this.listen(chrome.tabs?.onActivated, ({ tabId, windowId }) => {
      if (windowId === this.windowId && tabId !== this.id) onEnd(NOT_IN_FRONT);
    });
  }

  clearListeners() {
    for (const [event, listener] of this.#listeners.splice(0)) event.removeListener(listener);
  }

  setBadge(text) {
    return Promise.resolve(chrome.action.setBadgeText({ tabId: this.id, text })).catch(() => {});
  }

  async runFunc(func, ...args) {
    const [{ result } = {}] = await chrome.scripting.executeScript({ target: { tabId: this.id }, func, args });
    return result;
  }

  async runMainFunc(func, ...args) {
    const [{ result } = {}] = await chrome.scripting.executeScript({ target: { tabId: this.id }, world: 'MAIN', func, args });
    return result;
  }
}
