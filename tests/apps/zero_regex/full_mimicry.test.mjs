// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex full human browser input mimicry & optional trusted CDP bridge test suite.
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regular-expression literals or constructors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { Website } from '../../../apps/vlive/web/tasks/job/website.mjs';
import { ChromeTab } from '../../../apps/vlive/web/tasks/practice/chrome_tab.mjs';
import { auditZeroRegex, scanJsSource } from '../../../tools/check_zero_regex.mjs';

const THIS_FILE = fileURLToPath(import.meta.url);
const ROOT = path.resolve(path.dirname(THIS_FILE), '../../..');
const READER_SRC = readFileSync(path.join(ROOT, 'apps/vlive/web/page_reader.js'), 'utf8');
const USER_SRC = readFileSync(path.join(ROOT, 'apps/vlive/web/page_user.js'), 'utf8');
const CHROME_TAB_SRC = readFileSync(path.join(ROOT, 'apps/vlive/web/tasks/practice/chrome_tab.mjs'), 'utf8');
const WEBSITE_SRC = readFileSync(path.join(ROOT, 'apps/vlive/web/tasks/job/website.mjs'), 'utf8');
const MANIFEST = JSON.parse(readFileSync(path.join(ROOT, 'apps/vlive/web/manifest.json'), 'utf8'));
const countLines = (src) => src.split('\n').length - (src.endsWith('\n') ? 1 : 0);
const isIdent = (ch) => (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch === '-' || ch === '_';

function splitTop(str, sep) {
  const out = [];
  let [depth, cur] = [0, ''];
  for (const ch of str) {
    if (ch === '(' || ch === '[') depth += 1;
    else if (ch === ')' || ch === ']') depth -= 1;
    if (ch === sep && depth === 0) { if (cur.trim()) out.push(cur.trim()); cur = ''; } else cur += ch;
  }
  if (cur.trim()) out.push(cur.trim());
  return out;
}

function matchSimple(el, raw) {
  const s = raw.trim();
  if (!s || s === '*') return Boolean(s);
  if (s === ':disabled') return Boolean(el.disabled);
  if (s.startsWith(':scope > ')) return Boolean(el.parentElement) && matchCompound(el, s.slice(9));
  if (s.startsWith(':is(') && s.endsWith(')')) return splitTop(s.slice(4, -1), ',').some((p) => matchCompound(el, p));
  const notIdx = s.indexOf(':not(');
  if (notIdx !== -1 && s.endsWith(')')) {
    const base = s.slice(0, notIdx).trim();
    return (!base || matchSimple(el, base)) && !splitTop(s.slice(notIdx + 5, -1), ',').some((ex) => matchCompound(el, ex));
  }
  let i = 0;
  if (i < s.length && isIdent(s[i])) {
    let end = i;
    while (end < s.length && isIdent(s[end])) end += 1;
    if (el.tagName !== s.slice(i, end).toUpperCase()) return false;
    i = end;
  }
  while (i < s.length) {
    if (s[i] === '.') {
      let end = ++i;
      while (end < s.length && isIdent(s[end])) end += 1;
      if (!String(el.className ?? '').split(' ').filter(Boolean).includes(s.slice(i, end))) return false;
      i = end;
    } else if (s[i] === '[') {
      const close = s.indexOf(']', i + 1);
      if (close === -1) return false;
      const [body, eq] = [s.slice(i + 1, close), s.slice(i + 1, close).indexOf('=')];
      if (eq === -1) { if (el.getAttribute(body.trim()) === null) return false; } else {
        const [pref, attr] = [body[eq - 1] === '^', body.slice(0, body[eq - 1] === '^' ? eq - 1 : eq).trim()];
        let val = body.slice(eq + 1).trim();
        if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) val = val.slice(1, -1);
        const actual = el.getAttribute(attr);
        if (pref ? !String(actual ?? '').startsWith(val) : String(actual) !== val) return false;
      }
      i = close + 1;
    } else return false;
  }
  return true;
}

function matchCompound(el, sel) {
  const trimmed = sel.trim();
  if (!trimmed || trimmed.startsWith(':scope > ')) return trimmed ? matchSimple(el, trimmed) : false;
  const parts = splitTop(trimmed, ' ').filter((p) => p !== '>');
  if (parts.length <= 1) return matchSimple(el, trimmed);
  if (!matchSimple(el, parts.at(-1))) return false;
  let ancestor = el.parentElement;
  for (let idx = parts.length - 2; idx >= 0; idx -= 1) {
    while (ancestor && !matchSimple(ancestor, parts[idx])) ancestor = ancestor.parentElement;
    if (!ancestor) return false;
    ancestor = ancestor.parentElement;
  }
  return true;
}

const matchSel = (el, sel) => Boolean(el?.nodeType === 1 && splitTop(sel, ',').some((p) => matchCompound(el, p)));

function installReactValueTracker(el) {
  const desc = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el), 'value');
  assert.ok(desc?.get && desc?.set);
  let tracked = String(desc.get.call(el));
  Object.defineProperty(el, 'value', { configurable: true, get() { return desc.get.call(this); }, set(v) { tracked = String(v); desc.set.call(this, v); } });
  return { consumeTransition() { const actual = String(desc.get.call(el)); const changed = actual !== tracked; tracked = actual; return { changed, actual }; } };
}

function createMimicryDom({ width = 1280, height = 800, onRuntimeMessage = null } = {}) {
  class MockEvent {
    constructor(type, init = {}) { Object.assign(this, { type, bubbles: false, cancelable: false, composed: false, defaultPrevented: false, isTrusted: false }, init); }
    preventDefault() { if (this.cancelable) this.defaultPrevented = true; }
    composedPath() { const l = []; for (let c = this.target; c; c = c.parentElement) l.push(c); return l; }
  }
  class MockNode {
    constructor(t) { this.nodeType = t; this.parentElement = null; this._childNodes = []; }
    get childNodes() { return this._childNodes; }
    get isConnected() { for (let c = this; c; c = c.parentElement) if (c === doc.documentElement || c === doc.body) return true; return false; }
    getRootNode() { return doc; }
  }
  class MockText extends MockNode {
    constructor(d) { super(3); this.data = String(d); }
    get textContent() { return this.data; }
    set textContent(v) { this.data = String(v); }
  }
  const winCapture = new Map();
  class MockElement extends MockNode {
    constructor(tag, attrs = {}, rect = { left: 10, top: 10, width: 100, height: 30 }, style = {}) {
      super(1);
      Object.assign(this, {
        tagName: String(tag).toUpperCase(), localName: String(tag).toLowerCase(), _attrs: new Map(), _listeners: new Map(),
        _rect: { ...rect, x: rect.left, y: rect.top, right: rect.left + rect.width, bottom: rect.top + rect.height },
        _style: { display: 'block', overflowX: 'visible', overflowY: 'visible', cursor: 'auto', pointerEvents: 'auto', position: 'static', fontFamily: 'sans-serif', backgroundColor: 'rgba(0, 0, 0, 0)', fill: 'none', ...style },
        className: '', dataset: {}, scrollTop: 0, scrollHeight: rect.height, clientHeight: rect.height, clientWidth: rect.width,
        disabled: false, readOnly: false, isContentEditable: false, selectionStart: 0, selectionEnd: 0, _rawValue: '',
      });
      this.classList = { contains: (t) => String(this.className).split(' ').filter(Boolean).includes(t), *[Symbol.iterator]() { yield* String(this.className).split(' ').filter(Boolean); } };
      for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') this.className = String(v);
        else if (k === 'text') this.append(new MockText(v));
        else if (k === 'value') this._rawValue = String(v);
        else if (['type', 'min', 'max', 'step'].includes(k)) this[k] = String(v);
        else if (k === 'disabled' || k === 'readOnly') this[k] = Boolean(v);
        else { this._attrs.set(k, String(v)); if (k === 'id' || k === 'name') this[k] = String(v); if (k === 'aria-label') this.ariaLabel = String(v); }
      }
      if (this.tagName === 'INPUT' && !this.type) this.type = 'text';
    }
    get children() { return this._childNodes.filter((n) => n.nodeType === 1); }
    get childElementCount() { return this.children.length; }
    get textContent() { return this._childNodes.map((n) => n.textContent).join(''); }
    set textContent(v) { this._childNodes = [new MockText(v)]; }
    get innerText() { return this.textContent; }
    append(...ns) { for (const n of ns) { const nd = typeof n === 'string' ? new MockText(n) : n; nd.parentElement = this; this._childNodes.push(nd); } return this; }
    select() { this.selectionStart = 0; this.selectionEnd = String(this.value ?? '').length; }
    setSelectionRange(s, e) { this.selectionStart = s; this.selectionEnd = e; }
    getAttribute(n) { return n === 'class' ? (this.className || null) : n === 'type' ? (this.type ?? null) : (this._attrs.get(n) ?? null); }
    setAttribute(n, v) { this._attrs.set(n, String(v)); }
    matches(sel) { return matchSel(this, sel); }
    closest(sel) { for (let c = this; c; c = c.parentElement) if (matchSel(c, sel)) return c; return null; }
    contains(o) { for (let c = o; c; c = c?.parentElement) if (c === this) return true; return false; }
    querySelectorAll(sel) { const o = [], w = (n) => { for (const c of n._childNodes) if (c.nodeType === 1) { if (matchSel(c, sel)) o.push(c); w(c); } }; w(this); return o; }
    querySelector(sel) { return this.querySelectorAll(sel)[0] ?? null; }
    getBoundingClientRect() { return { ...this._rect }; }
    getClientRects() { return [this.getBoundingClientRect()]; }
    checkVisibility() { return this._style.display !== 'none'; }
    focus() { doc.activeElement = this; }
    scrollIntoView() {}
    scrollBy() {}
    addEventListener(t, fn) { if (!this._listeners.has(t)) this._listeners.set(t, []); this._listeners.get(t).push(fn); }
    removeEventListener(t, fn) { const l = this._listeners.get(t); if (l?.includes(fn)) l.splice(l.indexOf(fn), 1); }
    dispatchEvent(ev) {
      ev.target ??= this;
      for (const fn of winCapture.get(ev.type) ?? []) fn(ev);
      for (let cur = this; cur; cur = ev.bubbles ? cur.parentElement : null) for (const fn of [...(cur._listeners.get(ev.type) ?? [])]) fn(ev);
      return !ev.defaultPrevented;
    }
  }
  class MockInputElement extends MockElement {
    get value() { return this._rawValue; }
    set value(next) { const s = String(next ?? ''); this._rawValue = this.type === 'number' && s !== '' && Number.isNaN(Number(s)) ? '' : s; }
  }
  class MockTextAreaElement extends MockInputElement {}
  class MockSelectElement extends MockInputElement { get options() { return this.children.filter((c) => c.tagName === 'OPTION'); } }
  class MockFormElement extends MockElement { get elements() { return this.querySelectorAll('input, button, select, textarea'); } }
  const makeEl = (tag, a, r, st) => {
    const u = String(tag).toUpperCase();
    return new (u === 'INPUT' ? MockInputElement : u === 'TEXTAREA' ? MockTextAreaElement : u === 'SELECT' ? MockSelectElement : u === 'FORM' ? MockFormElement : MockElement)(tag, a, r, st);
  };
  const doc = {
    title: 'Mimicry Test Page', readyState: 'complete', activeElement: null, documentElement: null, body: null, scrollingElement: null,
    hasFocus: () => false, createElement: (t) => makeEl(t), getElementById: (id) => doc.body.querySelector(`[id="${id}"]`),
    querySelectorAll: (s) => doc.body.querySelectorAll(s), querySelector: (s) => doc.body.querySelector(s),
    elementFromPoint: (x, y) => {
      let hit = doc.body;
      const walk = (el) => { for (const c of el._childNodes) if (c.nodeType === 1 && c._style.display !== 'none' && x >= c._rect.left && x <= c._rect.right && y >= c._rect.top && y <= c._rect.bottom) { hit = c; walk(c); } };
      walk(doc.body);
      return hit;
    },
  };
  doc.documentElement = new MockElement('html', {}, { left: 0, top: 0, width, height });
  doc.body = new MockElement('body', {}, { left: 0, top: 0, width, height });
  doc.documentElement.append(doc.body);
  Object.assign(doc, { scrollingElement: doc.documentElement, activeElement: doc.body });
  const sandbox = {
    globalThis: null, window: null, document: doc, Node: Object.assign(MockNode, { TEXT_NODE: 3, ELEMENT_NODE: 1 }), Element: MockElement,
    HTMLInputElement: MockInputElement, HTMLTextAreaElement: MockTextAreaElement, HTMLSelectElement: MockSelectElement,
    HTMLFormElement: MockFormElement, HTMLAnchorElement: MockElement, SVGElement: class extends MockElement {},
    Event: MockEvent, MouseEvent: MockEvent, PointerEvent: MockEvent, DragEvent: MockEvent, WheelEvent: MockEvent,
    KeyboardEvent: MockEvent, FocusEvent: MockEvent, InputEvent: MockEvent, MutationObserver: class { observe() {} },
    addEventListener: (t, fn) => { if (!winCapture.has(t)) winCapture.set(t, []); winCapture.get(t).push(fn); },
    removeEventListener: (t, fn) => { const l = winCapture.get(t); if (l?.includes(fn)) l.splice(l.indexOf(fn), 1); },
    chrome: onRuntimeMessage ? { runtime: { id: 'vlive-ext', sendMessage: async (m) => onRuntimeMessage(m) } } : undefined,
    navigation: { entries: () => [], currentEntry: { index: 0 } },
    location: { href: 'http://localhost:7870/practice.html', host: 'localhost:7870', origin: 'http://localhost:7870', pathname: '/practice.html', hash: '', assign: () => {} },
    innerWidth: width, innerHeight: height, scrollY: 0, performance, setTimeout, clearTimeout, queueMicrotask, URL, getComputedStyle: (el) => el._style, el: makeEl,
  };
  sandbox.globalThis = sandbox.window = sandbox;
  vm.createContext(sandbox);
  return sandbox;
}

test('Static invariants: 0 regexes, <= 450 lines, optional debugger permission, and 0 raw .click() / .value =', () => {
  const report = auditZeroRegex(ROOT);
  assert.equal(report.ok && report.totals.appJsSites === 0 && report.totals.zeroRegexSuiteSites === 0, true);
  for (const [rel, src] of [['apps/vlive/web/tasks/practice/chrome_tab.mjs', CHROME_TAB_SRC], ['apps/vlive/web/tasks/job/website.mjs', WEBSITE_SRC], ['apps/vlive/web/page_user.js', USER_SRC], ['tests/apps/zero_regex/full_mimicry.test.mjs', readFileSync(THIS_FILE, 'utf8')]]) {
    assert.deepEqual(scanJsSource(src, rel).sites, [], `${rel} must contain 0 regexes`);
    if (rel.endsWith('.mjs')) assert.ok(countLines(src) <= 450, `${rel} must stay <= 450 lines`);
  }
  assert.deepEqual([MANIFEST.permissions, MANIFEST.optional_permissions], [['activeTab', 'scripting', 'sidePanel'], ['tabs']]);
  for (const src of [CHROME_TAB_SRC, USER_SRC]) {
    assert.equal(src.includes('.click(') || src.split('.value =').slice(1).some((after) => !after.startsWith('=')), false);
  }
});

test('(a) chrome_tab.mjs serialized applyStep emits full human click & typing event chains with invalid-input rollback', async () => {
  const dom = createMimicryDom();
  const friday = dom.el('button', { text: 'Friday' }, { left: 20, top: 40, width: 100, height: 40 });
  const saturday = dom.el('button', { text: 'Saturday' }, { left: 140, top: 40, width: 120, height: 40 });
  const food = dom.el('input', { 'aria-label': 'Food to bring', value: '' }, { left: 20, top: 110, width: 220, height: 36 });
  dom.document.body.append(friday, saturday, food);
  friday.focus();

  const origChrome = globalThis.chrome;
  const noopEvent = { addListener: () => {}, removeListener: () => {} };
  globalThis.chrome = {
    tabs: { get: async (id) => ({ id, url: 'http://localhost:7870/practice.html', active: true, windowId: 1 }), onUpdated: noopEvent, onActivated: noopEvent, onRemoved: noopEvent },
    runtime: { onMessage: noopEvent },
    action: { setBadgeText: async () => {} },
    scripting: { executeScript: async ({ func, args = [] }) => [{ result: vm.runInContext(`(${func.toString()})(...${JSON.stringify(args)})`, dom) }] },
  };
  try {
    const tab = new ChromeTab(9);
    await tab.open(() => {});

    const clickTrace = [];
    for (const evName of ['blur', 'focusout']) friday.addEventListener(evName, () => clickTrace.push(`friday:${evName}`));
    for (const evName of ['pointerover', 'mouseover', 'pointermove', 'mousemove', 'pointerdown', 'mousedown', 'focus', 'focusin', 'pointerup', 'mouseup', 'click']) {
      saturday.addEventListener(evName, (e) => {
        if (evName === 'focus' || evName === 'focusin') clickTrace.push(evName);
        else clickTrace.push(`${evName}:${e.buttons ?? ''}:${e.clientX},${e.clientY}:${e.detail ?? ''}`);
      });
    }
    assert.equal(await tab.act('Saturday', null), null);
    assert.deepEqual(clickTrace, [
      'pointerover:0:200,60:', 'mouseover:0:200,60:0', 'pointermove:0:200,60:', 'mousemove:0:200,60:0',
      'pointerdown:1:200,60:', 'mousedown:1:200,60:1', 'friday:blur', 'friday:focusout', 'focus', 'focusin',
      'pointerup:0:200,60:', 'mouseup:0:200,60:1', 'click::200,60:1',
    ]);

    const tracker = installReactValueTracker(food);
    const typeTrace = [];
    let reactSawChange = false;
    for (const evName of ['blur', 'focusout']) saturday.addEventListener(evName, () => typeTrace.push(`saturday:${evName}`));
    for (const evName of ['focus', 'focusin', 'beforeinput', 'keydown', 'keyup', 'input', 'change']) {
      food.addEventListener(evName, (e) => {
        if (evName === 'input') reactSawChange = tracker.consumeTransition().changed;
        typeTrace.push(evName === 'keydown' || evName === 'keyup' ? `${evName}:${e.key}` : `${evName}:${e.inputType ?? ''}:${e.data ?? ''}`);
      });
    }
    assert.equal(await tab.act('Food to bring', 'pie'), null);
    assert.equal(food.value, 'pie');
    assert.equal(reactSawChange, true);
    assert.deepEqual(typeTrace, [
      'saturday:blur', 'saturday:focusout', 'focus::', 'focusin::',
      'beforeinput:insertText:pie', 'keydown:p', 'keydown:i', 'keydown:e', 'keyup:p', 'keyup:i', 'keyup:e',
      'input:insertText:pie', 'change::',
    ]);

    food.type = 'number';
    assert.equal(await tab.act('Food to bring', '3'), null);
    let rejectedInputFired = 0;
    food.addEventListener('input', () => { rejectedInputFired += 1; });
    assert.equal(await tab.act('Food to bring', 'three'), '“Food to bring” was not used: the field does not take this text.');
    assert.equal(food.value, '3');
    assert.equal(rejectedInputFired, 0);
    assert.equal(await tab.act('Food to bring', '4'), null);
    assert.equal(food.value, '4');
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('(b) page_user.js supports React value trackers, respects beforeinput cancellation, and interpolates range slider drags', async () => {
  const dom = createMimicryDom();
  new vm.Script(READER_SRC, { filename: 'page_reader.js' }).runInContext(dom);
  new vm.Script(USER_SRC, { filename: 'page_user.js' }).runInContext(dom);
  dom.__vliveInstallHooks?.();
  dom.__vliveHookAct?.();

  const city = dom.el('input', { type: 'text', 'aria-label': 'City', value: 'Oslo' }, { left: 30, top: 30, width: 180, height: 30 });
  const arrival = dom.el('input', { type: 'date', 'aria-label': 'Arrival', value: '' }, { left: 30, top: 80, width: 180, height: 30 });
  const slider = dom.el('input', { type: 'range', 'aria-label': 'Volume', min: '0', max: '200', step: '20', value: '40' }, { left: 100, top: 150, width: 200, height: 24 });
  dom.document.body.append(city, arrival, slider);

  const [cityTr, dateTr, sliderTr] = [installReactValueTracker(city), installReactValueTracker(arrival), installReactValueTracker(slider)];
  const reactUpdates = [];
  city.addEventListener('input', () => { const t = cityTr.consumeTransition(); if (t.changed) reactUpdates.push(`city:${t.actual}`); });
  arrival.addEventListener('input', () => { const t = dateTr.consumeTransition(); if (t.changed) reactUpdates.push(`arrival:${t.actual}`); });
  slider.addEventListener('input', () => { const t = sliderTr.consumeTransition(); if (t.changed) reactUpdates.push(`slider:${t.actual}`); });

  const { controls } = dom.vlive.look(['letters', 'dragZoom']);
  const byName = (n) => controls.find((c) => c.name === n);
  assert.equal((await dom.vlive.act({ do: 'type', on: byName('City').n, text: 'Bergen', until: Date.now() + 5000 })).refused, undefined);
  assert.equal((await dom.vlive.act({ do: 'type', on: byName('Arrival').n, text: '05/19/2027', until: Date.now() + 5000 })).refused, undefined);

  let [cancelNext, canceledChanges] = [true, 0];
  city.addEventListener('beforeinput', (e) => { if (cancelNext) e.preventDefault(); });
  city.addEventListener('change', () => { if (cancelNext) canceledChanges += 1; });
  await dom.vlive.act({ do: 'type', on: byName('City').n, text: 'Stavanger', until: Date.now() + 5000 });
  assert.equal(city.value, 'Bergen');
  assert.equal(canceledChanges, 0);
  cancelNext = false;

  const sliderEvents = [];
  for (const evName of ['pointerdown', 'pointermove', 'mousemove', 'beforeinput', 'input', 'change', 'pointerup']) {
    slider.addEventListener(evName, (e) => sliderEvents.push({ type: evName, x: e.clientX }));
  }
  assert.equal((await dom.vlive.act({ do: 'drag', on: byName('Volume').n, to: [262, 162], until: Date.now() + 5000 })).refused, undefined);
  assert.equal(slider.value, '160');
  assert.deepEqual(sliderEvents.filter((e) => e.type === 'pointermove').map((e) => e.x), [160, 180, 200, 220, 240, 260]);
  assert.deepEqual(sliderEvents.filter((e) => e.type === 'mousemove').map((e) => e.x), [160, 180, 200, 220, 240, 260]);
  assert.equal(sliderEvents.find((e) => e.type === 'pointerdown').x, 140);
  assert.equal(sliderEvents.find((e) => e.type === 'pointerup').x, 260);
  assert.deepEqual(reactUpdates, ['city:Bergen', 'arrival:2027-05-19', 'slider:160']);
});

test('(c) Website optional cdpSend & useDebugger dispatch trusted Input.*, enforce isPersonal, and isolate agent vs human Escape', async () => {
  const runtimeMessages = [];
  const dom = createMimicryDom({ onRuntimeMessage: (msg) => runtimeMessages.push(msg) });
  new vm.Script(READER_SRC, { filename: 'page_reader.js' }).runInContext(dom);
  new vm.Script(USER_SRC, { filename: 'page_user.js' }).runInContext(dom);
  dom.__vliveInstallHooks?.();
  dom.__vliveHookAct?.();

  const nameField = dom.el('input', { type: 'text', 'aria-label': 'Guest Name', value: 'Old' }, { left: 40, top: 40, width: 180, height: 30 });
  const pinField = dom.el('input', { type: 'password', 'aria-label': 'PIN', value: '' }, { left: 40, top: 90, width: 180, height: 30 });
  const saveBtn = dom.el('button', { text: 'Preview' }, { left: 40, top: 150, width: 120, height: 34 });
  const card = dom.el('div', { draggable: 'true', 'aria-label': 'Item', text: 'Note' }, { left: 40, top: 220, width: 100, height: 40 });
  const zone = dom.el('div', { 'aria-label': 'Archive', text: 'Bin' }, { left: 260, top: 220, width: 120, height: 80 });
  let previewClicks = 0;
  saveBtn.addEventListener('click', () => { previewClicks += 1; saveBtn.textContent = 'Previewed'; });
  dom.document.body.append(nameField, pinField, saveBtn, card, zone);

  const cdpCalls = [];
  const simulateCdp = async (method, params) => {
    cdpCalls.push({ method, params });
    const active = dom.document.activeElement;
    if (method === 'Input.insertText' && active && 'value' in active) {
      const cur = String(active.value ?? '');
      active.value = cur.slice(0, active.selectionStart) + params.text + cur.slice(active.selectionEnd);
      active.selectionStart = active.selectionEnd = active.value.length;
      active.dispatchEvent(new dom.InputEvent('input', { bubbles: true, composed: true, inputType: 'insertText', data: params.text, isTrusted: true }));
    } else if (method === 'Input.dispatchMouseEvent' && params.type === 'mouseReleased') {
      dom.document.elementFromPoint(params.x, params.y)?.dispatchEvent(new dom.MouseEvent('click', { clientX: params.x, clientY: params.y, bubbles: true, cancelable: true, isTrusted: true }));
    } else if (method === 'Input.dispatchKeyEvent' && params.type === 'keyDown') {
      (active ?? dom.document.body).dispatchEvent(new dom.KeyboardEvent('keydown', { key: params.key, bubbles: true, cancelable: true, isTrusted: true }));
    }
  };

  const origChrome = globalThis.chrome;
  const noopEvent = { addListener: () => {}, removeListener: () => {} };
  let debuggerAttached = false;
  globalThis.chrome = {
    tabs: { get: async (id) => ({ id, windowId: 1, url: 'http://localhost:7870/app', active: true, status: 'complete' }), onActivated: noopEvent, onRemoved: noopEvent },
    runtime: { onMessage: noopEvent },
    action: { setBadgeText: async () => {} },
    debugger: { getTargets: async () => [{ tabId: 12, attached: debuggerAttached }], sendCommand: async (_t, method, params) => simulateCdp(method, params) },
    scripting: { executeScript: async ({ func, args = [] }) => (!func ? [{}] : [{ result: await vm.runInContext(`(${func.toString()})`, dom)(...args) }]) },
  };
  try {
    const { controls } = dom.vlive.look(['letters', 'dragZoom', 'point']);
    const byName = (n) => controls.find((c) => c.name === n);
    const site = new Website(12, () => {}, { cdpSend: simulateCdp });
    await site.open(['letters', 'dragZoom', 'point']);
    site.controls = controls;

    const typeRes = await site.act({ do: 'type', on: byName('Guest Name').n, text: 'Ada' });
    assert.equal(nameField.value, 'Ada');
    assert.equal(typeRes.result.includes('"Ada"'), true);
    assert.deepEqual(cdpCalls, [{ method: 'Input.insertText', params: { text: 'Ada' } }]);

    cdpCalls.length = 0;
    pinField.focus();
    const pinType = await site.act({ do: 'type', on: byName('PIN').n, text: '1234' });
    const pinDictate = await site.act({ do: 'dictate', text: '1234' });
    const pinClick = await site.act({ do: 'click', x: 90, y: 105 });
    const pinDrag = await site.act({ do: 'drag', from: [90, 105], to: [300, 250] });
    for (const r of [pinType, pinDictate, pinClick, pinDrag]) assert.equal(r.result.includes('only the person types a password'), true);
    assert.equal(pinField.value, '');
    assert.equal(cdpCalls.length, 0);

    await site.act({ do: 'click', on: byName('Preview').n });
    assert.equal(previewClicks, 1);
    assert.deepEqual(cdpCalls.map((c) => c.params.type), ['mouseMoved', 'mousePressed', 'mouseReleased']);

    cdpCalls.length = 0;
    await site.act({ do: 'drag', from: [90, 240], to: [310, 250] });
    assert.deepEqual(cdpCalls.map((c) => c.params.type), ['mouseMoved', 'mousePressed', 'mouseMoved', 'mouseMoved', 'mouseMoved', 'mouseMoved', 'mouseMoved', 'mouseMoved', 'mouseReleased']);

    cdpCalls.length = 0;
    nameField.focus();
    dom.vlive.look(['letters', 'dragZoom', 'point']);
    await site.act({ do: 'key', key: 'Escape' });
    assert.deepEqual(cdpCalls.map((c) => `${c.method}:${c.params.type}:${c.params.key}`), ['Input.dispatchKeyEvent:keyDown:Escape', 'Input.dispatchKeyEvent:keyUp:Escape']);
    assert.deepEqual(runtimeMessages, []);

    nameField.dispatchEvent(new dom.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, isTrusted: false }));
    assert.deepEqual(runtimeMessages, []);
    nameField.dispatchEvent(new dom.KeyboardEvent('keydown', { key: 'Escape', bubbles: true, isTrusted: true }));
    assert.deepEqual(runtimeMessages, ['stop']);

    cdpCalls.length = 0;
    const dbgSite = new Website(12, () => {}, { useDebugger: true });
    await dbgSite.open(['letters']);
    dom.vlive.look(['letters']);
    await dbgSite.act({ do: 'type', on: byName('Guest Name').n, text: 'Fallback' });
    assert.equal(nameField.value, 'Fallback');
    assert.equal(cdpCalls.length, 0);

    debuggerAttached = true;
    dom.vlive.look(['letters']);
    await dbgSite.act({ do: 'type', on: byName('Guest Name').n, text: 'ViaDebugger' });
    assert.equal(nameField.value, 'ViaDebugger');
    assert.deepEqual(cdpCalls, [{ method: 'Input.insertText', params: { text: 'ViaDebugger' } }]);
  } finally {
    globalThis.chrome = origChrome;
  }
});
