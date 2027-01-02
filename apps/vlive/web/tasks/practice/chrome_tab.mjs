// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Everything that touches the practice page in a real tab is in this file. website.mjs is for every other page.
import { Mv3Tab } from '../../lib/mv3_tab.mjs';

// The pages that the model may use, and the names of what it may use there. Everything else on them is the user's.
const PRACTICE = ['Friday', 'Saturday', 'Sunday', 'Food to bring', 'Add'];
const PAGES = new Map([
  ['http://localhost:7870/practice.html', PRACTICE],
  ['http://127.0.0.1:7870/practice.html', PRACTICE],
]);
const STEP_LIMIT_MS = 500;
const WRONG_PAGE = 'This works only on the practice page of the demo. Open it and press the toolbar button there.';

function stripQueryAndHash(url) {
  if (typeof url !== 'string' || !url) return '';
  let end = url.length;
  const q = url.indexOf('?');
  const h = url.indexOf('#');
  if (q !== -1 && q < end) end = q;
  if (h !== -1 && h < end) end = h;
  return url.slice(0, end);
}

const namesOn = (url) => PAGES.get(stripQueryAndHash(url));

export class ChromeTab extends Mv3Tab {
  async open(onEnd) {
    await this.#check();
    this.watchBase(onEnd);
    this.listen(chrome.tabs.onUpdated, (id, change) => {
      if (id === this.id && change.status === 'loading') onEnd('The page was left or loaded again. Press Start to go on.');
    });
    await this.runFunc(switchOn);
    await chrome.action.setBadgeText({ tabId: this.id, text: 'ON' });
  }

  close() {
    this.clearListeners();
    // The tab may already be gone or on another page. Then there is nothing left to switch off.
    this.runFunc(switchOff).catch(() => {});
    this.setBadge('');
  }

  // Everything that can be used on the visible part of the page. What is not known to be harmless only the user may press.
  async controls() {
    await this.#check();
    const controls = await this.runFunc(readControls);
    return controls.map((control) => ({ ...control, harmless: this.names.includes(control.name) }));
  }

  // Presses a button, or writes a text into a text field. Returns null, or tells the user why it was not done.
  async act(name, text) {
    await this.#check();
    if (!this.names.includes(name)) return `Press “${name}” in the tab yourself if you want that.`;
    const refused = await this.runFunc(applyStep, name, text, Date.now() + STEP_LIMIT_MS);
    return refused && `“${name}” was not used: ${refused}.`;
  }

  async picture() {
    await this.#check();
    const image = new Image();
    image.src = await chrome.tabs.captureVisibleTab(this.windowId, { format: 'jpeg', quality: 90 });
    await this.#check();
    await image.decode();
    return image;
  }

  async #check() {
    const { url, active, windowId } = await chrome.tabs.get(this.id);
    this.names = namesOn(url);
    if (!this.names) throw new Error(WRONG_PAGE);
    if (!active) throw new Error('The practice page is not in front.');
    this.windowId = windowId;
  }
}

// The functions below run inside the page. Chrome sends only their own source, so what they share is kept in
// `globalThis.vlivePractice`, which the scripts of the page itself can't see.

function switchOn() {
  globalThis.vlivePractice ??= {
    wrote: new WeakMap(),
    controls() {
      const all = [...document.querySelectorAll('button, input')].filter((element) => {
        const { x, y, width, height } = element.getBoundingClientRect();
        return !element.disabled && element.contains(document.elementFromPoint(x + width / 2, y + height / 2));
      });
      return all.map((element) => ({
        element,
        name: (element.getAttribute('aria-label') || element.innerText).trim(),
        field: element.localName === 'input',
      }));
    },
    stop(event) {
      if (event.key !== 'Escape' || !globalThis.vlivePractice.on) return;
      globalThis.vlivePractice.on = false;
      chrome.runtime.sendMessage('stop').catch(() => {});
    },
  };
  globalThis.vlivePractice.on = true;
  addEventListener('keydown', globalThis.vlivePractice.stop, true);
}

function switchOff() {
  if (globalThis.vlivePractice) globalThis.vlivePractice.on = false;
}

function readControls() {
  return globalThis.vlivePractice.controls().map(({ name, field }) => ({ name, field }));
}

function applyStep(name, text, until) {
  const { vlivePractice: vlive } = globalThis;
  if (!vlive?.on) return 'the model is switched off';
  if (Date.now() > until) return 'the page was busy';
  const found = vlive.controls().filter((control) => control.name === name);
  if (found.length !== 1) return found.length ? 'the page has more than one' : 'it is not on the page now';
  const [{ element, field }] = found;
  if (field !== (text !== null)) return field ? 'it is a text field' : 'it is not a text field';
  if (field && element.value && element.value !== vlive.wrote.get(element)) return 'your own text is in it';

  const makeEvent = (Ctor, type, init = {}) => {
    const Base = Ctor ?? globalThis.Event;
    const ev = new Base(type, init);
    for (const [k, v] of Object.entries(init)) {
      if (!(k in ev)) Object.defineProperty(ev, k, { value: v, configurable: true, enumerable: true });
    }
    return ev;
  };

  const focusTransition = (target) => {
    const prior = globalThis.document?.activeElement ?? null;
    if (prior === target) return;
    let blurred = false;
    let focusedNow = false;
    const onBlur = () => { blurred = true; };
    const onFocus = () => { focusedNow = true; };
    const canRemovePrior = typeof prior?.removeEventListener === 'function';
    const canRemoveTarget = typeof target?.removeEventListener === 'function';
    if (canRemovePrior) prior.addEventListener?.('blur', onBlur);
    if (canRemoveTarget) target.addEventListener?.('focus', onFocus);
    target.focus?.({ preventScroll: true });
    if (canRemovePrior) prior.removeEventListener('blur', onBlur);
    if (canRemoveTarget) target.removeEventListener('focus', onFocus);
    if (prior && prior !== target && !blurred) {
      prior.dispatchEvent?.(makeEvent(globalThis.FocusEvent, 'blur', { bubbles: false, composed: true, relatedTarget: target }));
      prior.dispatchEvent?.(makeEvent(globalThis.FocusEvent, 'focusout', { bubbles: true, composed: true, relatedTarget: target }));
    }
    if (!focusedNow) {
      target.dispatchEvent?.(makeEvent(globalThis.FocusEvent, 'focus', { bubbles: false, composed: true, relatedTarget: prior }));
      target.dispatchEvent?.(makeEvent(globalThis.FocusEvent, 'focusin', { bubbles: true, composed: true, relatedTarget: prior }));
    }
  };

  const setNativeValue = (target, nextVal) => {
    const candidates = [
      Object.getPrototypeOf(target),
      target?.constructor?.prototype,
      globalThis.HTMLInputElement?.prototype,
      globalThis.HTMLTextAreaElement?.prototype,
    ];
    for (const start of candidates) {
      for (let proto = start; proto && proto !== Object.prototype; proto = Object.getPrototypeOf(proto)) {
        const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (typeof setter === 'function') {
          try {
            setter.call(target, nextVal);
            return;
          } catch {}
        }
      }
    }
    Reflect.set(target, 'value', nextVal);
  };

  if (!field) {
    const rect = element.getBoundingClientRect();
    const clientX = (rect.left ?? rect.x ?? 0) + (rect.width ?? 0) / 2;
    const clientY = (rect.top ?? rect.y ?? 0) + (rect.height ?? 0) / 2;
    const viewOpt = globalThis.window ? { view: globalThis.window } : {};
    const base = { clientX, clientY, bubbles: true, cancelable: true, composed: true, ...viewOpt };
    const ptr = (buttons) => ({ ...base, buttons, button: 0, pointerId: 1, pointerType: 'mouse', isPrimary: true });
    const mse = (buttons, detail = 0) => ({ ...base, buttons, button: 0, detail });
    const PtrCtor = globalThis.PointerEvent ?? globalThis.MouseEvent;
    const MseCtor = globalThis.MouseEvent;

    element.dispatchEvent(makeEvent(PtrCtor, 'pointerover', ptr(0)));
    element.dispatchEvent(makeEvent(MseCtor, 'mouseover', mse(0, 0)));
    element.dispatchEvent(makeEvent(PtrCtor, 'pointermove', ptr(0)));
    element.dispatchEvent(makeEvent(MseCtor, 'mousemove', mse(0, 0)));
    element.dispatchEvent(makeEvent(PtrCtor, 'pointerdown', ptr(1)));
    const allowFocus = element.dispatchEvent(makeEvent(MseCtor, 'mousedown', mse(1, 1)));
    if (allowFocus !== false) focusTransition(element);
    element.dispatchEvent(makeEvent(PtrCtor, 'pointerup', ptr(0)));
    element.dispatchEvent(makeEvent(MseCtor, 'mouseup', mse(0, 1)));
    element.dispatchEvent(makeEvent(MseCtor, 'click', { clientX, clientY, bubbles: true, cancelable: true, composed: true, detail: 1, ...viewOpt }));
    return null;
  }

  const before = element.value;
  focusTransition(element);
  const beforeInputEv = makeEvent(globalThis.InputEvent, 'beforeinput', {
    bubbles: true,
    cancelable: true,
    composed: true,
    inputType: 'insertText',
    data: text,
  });
  if (!element.dispatchEvent(beforeInputEv) || beforeInputEv.defaultPrevented) {
    return 'the field does not take this text';
  }
  const keys = text.length > 0 ? [...text] : ['Backspace'];
  for (const k of keys) {
    element.dispatchEvent(makeEvent(globalThis.KeyboardEvent, 'keydown', { key: k, bubbles: true, cancelable: true, composed: true }));
  }
  setNativeValue(element, text);
  for (const k of keys) {
    element.dispatchEvent(makeEvent(globalThis.KeyboardEvent, 'keyup', { key: k, bubbles: true, cancelable: true, composed: true }));
  }
  // A field for a number or a date drops what it can not hold.
  if (element.value !== text) {
    setNativeValue(element, before);
    return 'the field does not take this text';
  }
  vlive.wrote.set(element, text);
  element.dispatchEvent(makeEvent(globalThis.InputEvent, 'input', {
    bubbles: true,
    composed: true,
    inputType: 'insertText',
    data: text,
  }));
  element.dispatchEvent(makeEvent(globalThis.Event, 'change', { bubbles: true }));
  return null;
}

export { applyStep, readControls, switchOff, switchOn };
