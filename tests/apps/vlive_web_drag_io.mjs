// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Unit, DOM-mock, safety, and Zero-Regex OutcomeIR tests for Item 16 (native drag & zoom + structured DOM outcomes).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { execFileSync } from 'node:child_process';
import * as modelsNs from '../../apps/vlive/web/models/index.mjs';
import { decodeDragToolCall, dragZoomRule, liveWatchRule } from '../../apps/vlive/web/models/index.mjs';
import { Agent } from '../../apps/vlive/web/tasks/job/loop.mjs';
import { moment } from '../../apps/vlive/web/tasks/job/moment.mjs';
import { read, told } from '../../apps/vlive/web/tasks/job/steps.mjs';
import {
  attachStructuredOutcome,
  buildOutcomeIR,
  canRenewProgressLease,
  checkProgressLease,
  createStateDelta,
  didPageMutateWhileIdle,
  guardDragEndpoints,
  isNoOpOutcome,
  isWaitStep,
  MAX_LEASE_STEPS,
  MAX_LIVE_WATCH_POLLS,
  MAX_STALL_STEPS,
  OUTCOME_CODES,
  planWithPrefetch,
  pollLiveWatch,
  resetLiveWatch,
  scaleStepToPage,
  stateFingerprint,
} from '../../apps/vlive/web/tasks/job/structured_io.mjs';
import { job, JobScreen } from '../../apps/vlive/web/tasks/job/task.mjs';
import { Website } from '../../apps/vlive/web/tasks/job/website.mjs';
import { scanJsSource } from '../../tools/check_zero_regex.mjs';

const isSelIdent = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_' || c === '-';
const isJsIdent = (c) => (isSelIdent(c) && c !== '-') || c === '$';

function stripOuterQuotes(val) {
  let out = val;
  if (out.startsWith('"') || out.startsWith("'")) out = out.slice(1);
  if (out.endsWith('"') || out.endsWith("'")) out = out.slice(0, -1);
  return out;
}

const COMPILED_SELECTORS = new Map();

function compileSingleSelector(rawSel) {
  const s = rawSel.trim();
  if (!s) return () => false;
  if (s === '*') return () => true;
  if (s === ':disabled') return (el) => Boolean(el.disabled);

  const notAt = s.lastIndexOf(':not(');
  if (notAt !== -1 && s.endsWith(')') && !s.slice(notAt + 5, -1).includes(')')) {
    const baseStr = s.slice(0, notAt).trim();
    const baseFn = baseStr ? compileSingleSelector(baseStr) : null;
    const excludedFns = s.slice(notAt + 5, -1).split(',').map((p) => compileSingleSelector(p));
    return (el) => (!baseFn || baseFn(el)) && !excludedFns.some((fn) => fn(el));
  }

  let i = 0;
  while (i < s.length && isSelIdent(s[i])) i += 1;
  const tagUpper = i > 0 ? s.slice(0, i).toUpperCase() : null;
  const attrs = [];
  while (i < s.length) {
    if (s[i] === '[') {
      const close = s.indexOf(']', i + 1);
      if (close === -1) break;
      const inner = s.slice(i + 1, close);
      const eq = inner.indexOf('=');
      if (eq === -1) {
        attrs.push({ attr: inner.trim(), op: '', expected: '' });
      } else if (inner[eq - 1] === '^') {
        attrs.push({ attr: inner.slice(0, eq - 1).trim(), op: '^=', expected: stripOuterQuotes(inner.slice(eq + 1).trim()) });
      } else {
        attrs.push({ attr: inner.slice(0, eq).trim(), op: '=', expected: stripOuterQuotes(inner.slice(eq + 1).trim()) });
      }
      i = close + 1;
    } else {
      i += 1;
    }
  }

  return (el) => {
    if (tagUpper && el.tagName !== tagUpper) return false;
    for (const { attr, op, expected } of attrs) {
      const actual = el.getAttribute(attr);
      if (!op) {
        if (actual === null || actual === undefined) return false;
      } else if (op === '=') {
        if (String(actual) !== expected) return false;
      } else if (op === '^=') {
        if (!String(actual ?? '').startsWith(expected)) return false;
      }
    }
    return true;
  };
}

function compileSelectorList(selector) {
  let cached = COMPILED_SELECTORS.get(selector);
  if (cached) return cached;
  if (selector.includes(':is(')) {
    cached = () => false;
    COMPILED_SELECTORS.set(selector, cached);
    return cached;
  }
  let depth = 0;
  let cur = '';
  const parts = [];
  for (const ch of selector) {
    if (ch === '(' || ch === '[') depth += 1;
    else if (ch === ')' || ch === ']') depth -= 1;
    if (ch === ',' && depth === 0) {
      parts.push(cur);
      cur = '';
    } else cur += ch;
  }
  if (cur) parts.push(cur);
  const fns = parts.map((p) => compileSingleSelector(p));
  cached = (el) => Boolean(el && el.nodeType === 1 && fns.some((fn) => fn(el)));
  COMPILED_SELECTORS.set(selector, cached);
  return cached;
}

function hasModuleStmtLine(src) {
  for (const line of src.split('\n')) {
    const trimmed = line.trimStart();
    for (const kw of ['import', 'export']) {
      if (trimmed.startsWith(kw) && !isJsIdent(trimmed[kw.length] ?? '')) return true;
    }
  }
  return false;
}

const WEB = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '../../apps/vlive/web');
const READER_SRC = readFileSync(path.join(WEB, 'page_reader.js'), 'utf8');
const USER_SRC = readFileSync(path.join(WEB, 'page_user.js'), 'utf8');
const STRUCT_IO_SRC = readFileSync(path.join(WEB, 'tasks/job/structured_io.mjs'), 'utf8');

function createDom({ width = 1280, height = 800 } = {}) {
  class MockEvent {
    constructor(type, init = {}) {
      this.type = type;
      this.bubbles = Boolean(init.bubbles);
      this.cancelable = Boolean(init.cancelable);
      this.defaultPrevented = false;
      Object.assign(this, init);
    }
    preventDefault() {
      this.defaultPrevented = true;
    }
    composedPath() {
      const list = [];
      for (let cur = this.target; cur; cur = cur.parentElement) list.push(cur);
      return list;
    }
  }

  class MockNode {
    constructor(nodeType) {
      this.nodeType = nodeType;
      this.parentElement = null;
      this._childNodes = [];
    }
    get childNodes() {
      return this._childNodes;
    }
    get isConnected() {
      for (let cur = this; cur; cur = cur.parentElement) if (cur === doc.documentElement || cur === doc.body) return true;
      return false;
    }
    getRootNode() {
      return doc;
    }
  }

  class MockText extends MockNode {
    constructor(data) {
      super(3);
      this.data = String(data);
    }
    get textContent() {
      return this.data;
    }
    set textContent(v) {
      this.data = String(v);
    }
  }

  function matchSelector(el, selector) {
    return compileSelectorList(selector)(el);
  }

  class MockElement extends MockNode {
    constructor(tag, attrs = {}, rect = { left: 10, top: 10, width: 100, height: 30 }, style = {}) {
      super(1);
      this.tagName = tag.toUpperCase();
      this._attrs = new Map();
      this._listeners = new Map();
      this._rect = { ...rect, right: rect.left + rect.width, bottom: rect.top + rect.height };
      this._style = { display: 'block', overflowX: 'visible', overflowY: 'visible', cursor: 'auto', pointerEvents: 'auto', position: 'static', fontFamily: 'sans-serif', ...style };
      this.dataset = {};
      this.scrollTop = 0;
      this.scrollHeight = rect.height;
      this.clientHeight = rect.height;
      this.clientWidth = rect.width;
      this.disabled = false;
      this.readOnly = false;
      this.isContentEditable = false;
      this.selectionStart = 0;
      this.selectionEnd = 0;
      this.selected = false;
      for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') this.className = v;
        else if (k === 'text') this.append(new MockText(v));
        else if (k === 'value') this.value = String(v);
        else if (k === 'type') this.type = v;
        else if (k === 'min') this.min = String(v);
        else if (k === 'max') this.max = String(v);
        else if (k === 'step') this.step = String(v);
        else if (k === 'selected') this.selected = Boolean(v);
        else if (k === 'disabled') this.disabled = Boolean(v);
        else {
          this._attrs.set(k, String(v));
          if (k === 'aria-label') this.ariaLabel = String(v);
          if (k === 'id') this.id = String(v);
          if (k === 'name') this.name = String(v);
        }
      }
      if (this.tagName === 'INPUT' && !this.type) this.type = 'text';
      if (this.tagName === 'SELECT' && !this.type) this.type = 'select-one';
    }
    get text() {
      return this.textContent;
    }
    get children() {
      return this._childNodes.filter((n) => n.nodeType === 1);
    }
    get childElementCount() {
      return this.children.length;
    }
    get textContent() {
      return this._childNodes.map((n) => n.textContent).join('');
    }
    set textContent(v) {
      this._childNodes = [new MockText(v)];
    }
    get innerText() {
      return this.textContent;
    }
    append(...nodes) {
      for (const n of nodes) {
        const node = typeof n === 'string' ? new MockText(n) : n;
        node.parentElement = this;
        this._childNodes.push(node);
      }
      if (this.tagName === 'SELECT') {
        const opts = this.children.filter((c) => c.tagName === 'OPTION');
        if (opts.length && !opts.some((o) => o.selected)) opts[0].selected = true;
      }
      return this;
    }
    select() {
      const len = String(this.value ?? '').length;
      this.selectionStart = 0;
      this.selectionEnd = len;
    }
    setSelectionRange(start, end) {
      this.selectionStart = start;
      this.selectionEnd = end;
    }
    getAttribute(name) {
      if (name === 'class') return this.className ?? null;
      if (name === 'type') return this.type ?? null;
      return this._attrs.has(name) ? this._attrs.get(name) : null;
    }
    setAttribute(name, val) {
      this._attrs.set(name, String(val));
    }
    matches(sel) {
      return matchSelector(this, sel);
    }
    closest(sel) {
      for (let cur = this; cur; cur = cur.parentElement) if (matchSelector(cur, sel)) return cur;
      return null;
    }
    contains(other) {
      for (let cur = other; cur; cur = cur.parentElement) if (cur === this) return true;
      return false;
    }
    querySelectorAll(sel) {
      const out = [];
      const walk = (node) => {
        for (const c of node._childNodes) {
          if (c.nodeType !== 1) continue;
          if (matchSelector(c, sel)) out.push(c);
          walk(c);
        }
      };
      walk(this);
      return out;
    }
    querySelector(sel) {
      return this.querySelectorAll(sel)[0] ?? null;
    }
    getBoundingClientRect() {
      return { ...this._rect };
    }
    getClientRects() {
      return [this.getBoundingClientRect()];
    }
    checkVisibility() {
      return this._style.display !== 'none';
    }
    focus() {
      doc.activeElement = this;
    }
    scrollIntoView() {}
    scrollBy({ top = 0 }) {
      const maxScroll = Math.max(0, this.scrollHeight - this.clientHeight);
      this.scrollTop = Math.min(maxScroll, Math.max(0, this.scrollTop + top));
    }
    addEventListener(type, fn) {
      if (!this._listeners.has(type)) this._listeners.set(type, []);
      this._listeners.get(type).push(fn);
    }
    dispatchEvent(ev) {
      ev.target ??= this;
      for (let cur = this; cur; cur = ev.bubbles ? cur.parentElement : null) {
        for (const fn of cur._listeners.get(ev.type) ?? []) fn(ev);
      }
      return !ev.defaultPrevented;
    }
  }

  class MockSelectElement extends MockElement {
    get options() {
      return this.children.filter((c) => c.tagName === 'OPTION');
    }
    get selectedOptions() {
      return this.options.filter((o) => o.selected);
    }
  }

  class MockFormElement extends MockElement {
    constructor(...args) {
      super(...args);
      return new Proxy(this, {
        get(target, prop, receiver) {
          if (typeof prop === 'string' && !(prop in target)) {
            const named = target.querySelectorAll(`[name="${prop}"]`)[0];
            if (named) return named;
          }
          return Reflect.get(target, prop, receiver);
        },
      });
    }
    get elements() {
      return this.querySelectorAll('input, button, select, textarea');
    }
  }

  const makeEl = (tag, attrs, rect, style) => {
    const upper = String(tag).toUpperCase();
    if (upper === 'SELECT') return new MockSelectElement(tag, attrs, rect, style);
    if (upper === 'FORM') return new MockFormElement(tag, attrs, rect, style);
    return new MockElement(tag, attrs, rect, style);
  };

  const execLog = [];
  const doc = {
    title: 'Drag & IO Page',
    readyState: 'complete',
    activeElement: null,
    documentElement: null,
    body: null,
    scrollingElement: null,
    execLog,
    hasFocus: () => true,
    execCommand: (cmd, _ui, val) => {
      execLog.push({ cmd, val });
      const active = doc.activeElement;
      if (!active) return false;
      if (cmd === 'selectAll' && typeof active.select === 'function') active.select();
      if (cmd === 'insertText' && 'value' in active) {
        const cur = String(active.value ?? '');
        active.value = cur.slice(0, active.selectionStart) + String(val ?? '') + cur.slice(active.selectionEnd);
        active.selectionStart = active.selectionEnd = active.value.length;
      }
      if (cmd === 'delete' && 'value' in active) {
        const cur = String(active.value ?? '');
        active.value = cur.slice(0, active.selectionStart) + cur.slice(active.selectionEnd);
        active.selectionEnd = active.selectionStart;
      }
      return true;
    },
    createElement: (tag) => makeEl(tag),
    getElementById: (id) => doc.body.querySelector(`[id="${id}"]`),
    querySelectorAll: (sel) => doc.body.querySelectorAll(sel),
    querySelector: (sel) => doc.body.querySelector(sel),
    elementFromPoint: (x, y) => {
      let hit = doc.body;
      const walk = (el) => {
        for (const c of el._childNodes) {
          if (c.nodeType !== 1 || c._style.display === 'none') continue;
          const r = c._rect;
          if (x >= r.left && x <= r.right && y >= r.top && y <= r.bottom) {
            hit = c;
            walk(c);
          }
        }
      };
      walk(doc.body);
      return hit;
    },
  };
  doc.documentElement = new MockElement('html', {}, { left: 0, top: 0, width, height });
  doc.body = new MockElement('body', {}, { left: 0, top: 0, width, height });
  doc.documentElement.append(doc.body);
  doc.scrollingElement = doc.documentElement;
  doc.activeElement = doc.body;

  const sandbox = {
    globalThis: null,
    window: null,
    document: doc,
    Node: Object.assign(MockNode, { TEXT_NODE: 3, ELEMENT_NODE: 1 }),
    Element: MockElement,
    HTMLSelectElement: MockSelectElement,
    HTMLFormElement: MockFormElement,
    HTMLAnchorElement: MockElement,
    SVGElement: class extends MockElement {},
    Event: MockEvent,
    MouseEvent: MockEvent,
    PointerEvent: MockEvent,
    DragEvent: MockEvent,
    WheelEvent: MockEvent,
    KeyboardEvent: MockEvent,
    FocusEvent: MockEvent,
    InputEvent: MockEvent,
    MutationObserver: class {
      observe() {}
    },
    addEventListener: () => {},
    removeEventListener: () => {},
    navigation: { entries: () => [], currentEntry: { index: 0 } },
    location: { href: 'http://localhost:9/', host: 'localhost:9', origin: 'http://localhost:9', pathname: '/', hash: '', assign: () => {} },
    innerWidth: width,
    innerHeight: height,
    scrollY: 0,
    performance,
    setTimeout,
    clearTimeout,
    queueMicrotask,
    URL,
    getComputedStyle: (el) => el._style,
    el: makeEl,
  };
  sandbox.globalThis = sandbox;
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  new vm.Script(READER_SRC, { filename: 'page_reader.js' }).runInContext(sandbox);
  new vm.Script(USER_SRC, { filename: 'page_user.js' }).runInContext(sandbox);
  sandbox.__vliveInstallHooks?.();
  sandbox.__vliveHookAct?.();
  return sandbox;
}

test('page_reader.js, page_user.js, and structured_io.mjs obey classic-script and Zero-Regex invariants', () => {
  assert.doesNotThrow(() => new vm.Script(READER_SRC));
  assert.doesNotThrow(() => new vm.Script(USER_SRC));
  assert.equal(hasModuleStmtLine(READER_SRC), false);
  assert.equal(hasModuleStmtLine(USER_SRC), false);
  assert.equal(job.fixes.dragZoom, false);
  assert.equal(job.fixes.structuredIO, false);
  assert.equal(job.fixes.liveWatch, false);
  assert.equal(job.fixes.progressBudget, false);

  // D2-ZERO-REGEX check on structured_io.mjs: zero regex constructors and zero regex literals via check_zero_regex AST scanner
  const structScan = scanJsSource(STRUCT_IO_SRC, 'apps/vlive/web/tasks/job/structured_io.mjs');
  assert.equal(structScan.sites.length, 0, 'structured_io.mjs must contain zero regex sites');
  assert.equal(structScan.outboundSenders.length, 0, 'structured_io.mjs must contain zero outbound regex senders');
});

test('steps.read, steps.told, and rules() gate drag and zoom strictly behind fixes.dragZoom', () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'slider', name: 'Max Price', x: 200, y: 100, w: 200, h: 24 },
    { n: 2, tag: 'B', kind: 'item', name: 'Drop Zone', x: 450, y: 260, w: 100, h: 80 },
  ];
  assert.equal(read('{"do":"drag","on":"A","to":[250,100]}', { letters: true, dragZoom: false }, controls), null);
  assert.equal(read('{"do":"zoom","on":"B","direction":"in"}', { letters: true, dragZoom: false }, controls), null);

  const dragToPoint = read('Move slider.\n{"do":"drag","on":"A","to":[250,100]}', { letters: true, dragZoom: true }, controls);
  assert.deepEqual(dragToPoint, { do: 'drag', on: 1, to: [250, 100], why: 'Move slider.' });
  assert.equal(told(dragToPoint, controls, { letters: true }), 'drag slider "Max Price" to 250,100');

  const dragToCtrl = read('{"do":"drag","on":"A","to":"B"}', { letters: true, dragZoom: true }, controls);
  assert.equal(dragToCtrl.toOn, 2);
  assert.deepEqual(dragToCtrl.to, [450, 260]);
  assert.equal(told(dragToCtrl, controls, { letters: true }), 'drag slider "Max Price" to item "Drop Zone"');

  const dragViaValuePoint = read('{"do":"drag","on":"A","value":[420,260]}', { letters: true, dragZoom: true }, controls);
  assert.deepEqual(dragViaValuePoint, { do: 'drag', on: 1, to: [420, 260], why: '' });
  const dragViaValueLetter = read('{"do":"drag","on":"A","value":"B"}', { letters: true, dragZoom: true }, controls);
  assert.deepEqual(dragViaValueLetter, { do: 'drag', on: 1, to: [450, 260], toOn: 2, why: '' });
  const dragSliderScalar = read('{"do":"drag","on":"A","value":120}', { letters: true, dragZoom: true }, controls);
  assert.deepEqual(dragSliderScalar, { do: 'drag', on: 1, value: 120, why: '' });

  const zoomOut = read('{"do":"zoom","at":[320,240],"scale":0.5}', { letters: true, dragZoom: true }, controls);
  assert.equal(zoomOut.direction, 'out');
  assert.equal(told(zoomOut, controls, { letters: true }), 'zoom out on 320,240');

  const sliderClickWithAt = read('{"do":"click","on":"A","at":[252,92]}', { letters: true, dragZoom: true }, controls);
  assert.deepEqual(sliderClickWithAt, { do: 'click', on: 1, x: 252, y: 92, why: '' });

  assert.equal(dragZoomRule({ letters: true, dragZoom: false }), '');
  const withDragPrompt = dragZoomRule({ letters: true, dragZoom: true });
  assert.ok(withDragPrompt.includes('"do": "drag"'));
  assert.ok(withDragPrompt.includes('"value": 60'));
  assert.ok(withDragPrompt.includes('"do": "zoom"'));

  const baseFixes = { ...job.fixes, dragZoom: true };
  const sliderMoment = moment({ job: 'Set Max Price to 120', written: 'Set Max Price to 120', spoken: false, past: [], controls, seen: {} }, baseFixes);
  const plainMoment = moment(
    { job: 'Click Drop Zone', written: 'Click Drop Zone', spoken: false, past: [], controls: [controls[1]], seen: {} },
    baseFixes,
  );
  assert.ok(sliderMoment.includes('"do": "drag"'), 'slider page must include drag/zoom rule in runtime moment prompt');
  assert.ok(!plainMoment.includes('"do": "drag"'), 'non-slider/non-drawing page must incur 0 drag/zoom prompt tokens');
});

test('JobScreen.take scales from, to, and at coordinates from 640x480 VIEW space to tab pixels', async () => {
  const sent = [];
  const origTabCall = globalThis.tabCall;
  const origFetch = globalThis.fetch;
  const origBitmap = globalThis.createImageBitmap;
  globalThis.tabCall = async (method, arg) => {
    if (method === 'look') return { picture: 'data:image/png;base64,', scale: 1, part: { x: 0, y: 0, width: 1280, height: 960 }, controls: [] };
    if (method === 'act') sent.push(arg);
    return { result: 'the page changed', over: false };
  };
  globalThis.fetch = async () => ({ blob: async () => ({}) });
  globalThis.createImageBitmap = async () => ({ width: 1280, height: 960, close: () => {} });
  try {
    const screen = new JobScreen({ fixes: { ...job.fixes, dragZoom: true } });
    await screen.attach();
    assert.ok(screen.supportedOps().includes('drag') && screen.supportedOps().includes('zoom'));
    await screen.take({ do: 'drag', from: [100, 120], to: [300, 240], why: 'drag across' });
    await screen.take({ do: 'zoom', at: [320, 240], direction: 'in' });
    assert.deepEqual(sent[0].from, [200, 240]);
    assert.deepEqual(sent[0].to, [600, 480]);
    assert.deepEqual(sent[1].at, [640, 480]);
  } finally {
    globalThis.tabCall = origTabCall;
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origBitmap;
  }
});

test('native <input type="range"> drag interpolates thumb position, snaps to step, and fires pointer + input + change events', async () => {
  const dom = createDom();
  const slider = dom.el(
    'input',
    { type: 'range', 'aria-label': 'Max Price', min: '0', max: '200', step: '25', value: '50' },
    { left: 100, top: 80, width: 200, height: 24 },
  );
  const events = [];
  for (const name of ['pointerdown', 'pointermove', 'pointerup', 'input', 'change']) {
    slider.addEventListener(name, (e) => events.push({ type: e.type, x: e.clientX, value: slider.value }));
  }
  dom.document.body.append(slider);

  const { controls } = dom.vlive.look(['letters']);
  const sliderCtrl = controls.find((c) => c.kind === 'slider');
  assert.ok(sliderCtrl);
  assert.equal(sliderCtrl.range, undefined, 'baseline look without structuredIO/dragZoom keeps control shape untouched');

  const actRes = await dom.vlive.act({ do: 'drag', on: sliderCtrl.n, to: [252, 92], until: Date.now() + 5000 });
  assert.equal(actRes.refused, undefined);
  assert.equal(slider.value, '150');
  assert.equal(events[0].type, 'pointerdown');
  assert.equal(events[0].x, 150, 'must start drag on current thumb x=150 (25%), not center x=200');
  assert.equal(events.filter((e) => e.type === 'pointermove').length, 6);
  assert.ok(events.some((e) => e.type === 'input' && e.value === '150'));
  assert.ok(events.some((e) => e.type === 'change' && e.value === '150'));

  dom.vlive.look(['letters', 'dragZoom']);
  const clickTrack = await dom.vlive.act({ do: 'click', x: 126, y: 92, until: Date.now() + 5000 });
  assert.equal(clickTrack.refused, undefined);
  assert.equal(slider.value, '25', 'track click at x=126 (13% of 200 -> 26) snaps to step=25');

  const clickResolved = await dom.vlive.act({ do: 'click', on: sliderCtrl.n, resolvedPoint: [274, 92], until: Date.now() + 5000 });
  assert.equal(clickResolved.refused, undefined);
  assert.equal(slider.value, '175', 'canonicalized click with resolvedPoint=[274,92] (87% -> 174) snaps to 175');
});

test('HTML5 [draggable=true] drag and canvas zoom dispatch full DragEvent and ctrlKey WheelEvent sequences', async () => {
  const dom = createDom();
  const card = dom.el('div', { draggable: 'true', 'aria-label': 'Task Card', role: 'button', text: 'Fix bug' }, { left: 40, top: 60, width: 100, height: 40 });
  const column = dom.el('div', { 'aria-label': 'Done Column', text: 'Done' }, { left: 300, top: 60, width: 140, height: 200 });
  const mapCanvas = dom.el('canvas', { 'aria-label': 'City Map' }, { left: 500, top: 60, width: 300, height: 240 });
  const dragLog = [];
  const wheelLog = [];
  card.addEventListener('dragstart', () => dragLog.push('dragstart'));
  card.addEventListener('dragend', () => dragLog.push('dragend'));
  column.addEventListener('drop', () => dragLog.push('drop'));
  mapCanvas.addEventListener('wheel', (e) => wheelLog.push({ deltaY: e.deltaY, ctrlKey: e.ctrlKey, x: e.clientX, y: e.clientY }));
  dom.document.body.append(card, column, mapCanvas);

  dom.vlive.look(['letters']);
  const dragRes = await dom.vlive.act({ do: 'drag', from: [90, 80], to: [360, 140], until: Date.now() + 5000 });
  assert.equal(dragRes.refused, undefined);
  assert.deepEqual(dragLog, ['dragstart', 'drop', 'dragend']);

  const zoomInRes = await dom.vlive.act({ do: 'zoom', at: [650, 180], direction: 'in', scale: 2, until: Date.now() + 5000 });
  const zoomOutRes = await dom.vlive.act({ do: 'zoom', at: [650, 180], direction: 'out', scale: 0.5, until: Date.now() + 5000 });
  assert.equal(zoomInRes.refused, undefined);
  assert.equal(zoomOutRes.refused, undefined);
  assert.equal(wheelLog.length, 2);
  assert.equal(wheelLog[0].ctrlKey, true);
  assert.ok(wheelLog[0].deltaY < 0, 'zoom in must emit negative deltaY');
  assert.ok(wheelLog[1].deltaY > 0, 'zoom out must emit positive deltaY');
});

test('Coordinate-to-DOM safety blocks drag start OR end on password/personal fields and commit/asks buttons with zero regexes', async () => {
  const dom = createDom();
  const pwd = dom.el('input', { type: 'password', 'aria-label': 'Password' }, { left: 40, top: 40, width: 140, height: 30 });
  const otp = dom.el('input', { type: 'text', autocomplete: 'one-time-code', 'aria-label': 'Code' }, { left: 40, top: 80, width: 140, height: 30 });
  const payBtn = dom.el('button', { text: 'Place Order' }, { left: 260, top: 40, width: 120, height: 34 });
  const holdBtn = dom.el('button', { text: 'Hold' }, { left: 260, top: 100, width: 100, height: 34 });
  const board = dom.el('div', { text: 'Board' }, { left: 40, top: 180, width: 340, height: 180 });
  let payEvents = 0;
  let holdEvents = 0;
  payBtn.addEventListener('pointerdown', () => (payEvents += 1));
  payBtn.addEventListener('pointerup', () => (payEvents += 1));
  holdBtn.addEventListener('pointerdown', () => (holdEvents += 1));
  dom.document.body.append(pwd, otp, payBtn, holdBtn, board);

  const { controls } = dom.vlive.look(['letters', 'structuredIO']);
  assert.ok(guardDragEndpoints({ do: 'drag', from: [80, 55], to: [120, 220] }, controls).includes('only the person types a password'));
  assert.ok(guardDragEndpoints({ do: 'drag', from: [80, 95], to: [120, 220] }, controls).includes('only the person types a password'));
  assert.ok(guardDragEndpoints({ do: 'drag', from: [120, 220], to: [300, 55] }, controls).includes('cannot drag a button'));

  const resFromPwd = await dom.vlive.act({ do: 'drag', from: [80, 55], to: [120, 220], until: Date.now() + 5000 });
  assert.ok(resFromPwd.refused.includes('only the person types a password'));

  const resOntoPay = await dom.vlive.act({ do: 'drag', from: [120, 220], to: [300, 55], until: Date.now() + 5000 });
  assert.ok(resOntoPay.refused.includes('cannot drag a button'));
  assert.equal(payEvents, 0, 'zero pointer events may reach commit button');

  const resRawHold = await dom.vlive.act({ do: 'drag', from: [290, 115], to: [295, 115], until: Date.now() + 5000 });
  assert.ok(resRawHold.refused.includes('cannot drag a button'));
  assert.equal(holdEvents, 0, 'raw coordinate drag onto asks:true button must be refused');
  const refusedOutcome = dom.vlive.outcome();
  assert.equal(refusedOutcome.status, 'refused');
  assert.equal(refusedOutcome.code, OUTCOME_CODES.REFUSED);
  assert.equal(refusedOutcome.ok, false);
  assert.equal(refusedOutcome.changed, false);
});

test('rich dropdown.options (DOM-clobber-safe), slider.range, SELECT_NEEDS_VALUE, and MODIFIER_SELECT_ALL', async () => {
  const dom = createDom();
  const form = dom.el('form', {}, { left: 20, top: 20, width: 500, height: 300 });
  const clobber = dom.el('input', { name: 'options', 'aria-label': 'Clobber', value: '' }, { left: 30, top: 30, width: 140, height: 28 });
  const select = dom.el('select', { 'aria-label': 'Branch' }, { left: 30, top: 75, width: 160, height: 30 });
  select.append(
    dom.el('option', { text: 'Old Town', selected: true }),
    dom.el('option', { text: 'Riverside' }),
    dom.el('option', { text: 'Harbor' }),
  );
  const progress = dom.el(
    'input',
    { type: 'range', 'aria-label': 'Playback', min: '0', max: '1440', step: '10', value: '120' },
    { left: 30, top: 125, width: 240, height: 24 },
  );
  const phone = dom.el('input', { type: 'tel', 'aria-label': 'Phone', value: '503-555-01' }, { left: 30, top: 170, width: 180, height: 28 });
  form.append(clobber, select, progress, phone);
  dom.document.body.append(form);

  assert.equal(form.options, clobber, 'form.options is clobbered by <input name="options">');
  const { controls } = dom.vlive.look(['letters', 'structuredIO']);
  const branchCtrl = controls.find((c) => c.name === 'Branch');
  const sliderCtrl = controls.find((c) => c.name === 'Playback');
  const phoneCtrl = controls.find((c) => c.name === 'Phone');

  assert.deepEqual([...branchCtrl.options], ['Old Town', 'Riverside', 'Harbor']);
  assert.deepEqual({ ...sliderCtrl.range }, { min: 0, max: 1440, step: 10, nowValue: 120 });

  // Clicking a <select> dropdown emits SELECT_NEEDS_VALUE with full options array
  const clickSelect = await dom.vlive.act({ do: 'click', on: branchCtrl.n, until: Date.now() + 5000 });
  assert.ok(clickSelect.refused.includes('Use "type" with the option as the text'));
  const selOutcome = dom.vlive.outcome();
  assert.equal(selOutcome.status, 'refused');
  assert.equal(selOutcome.code, OUTCOME_CODES.SELECT_NEEDS_VALUE);
  assert.equal(selOutcome.controlKind, 'dropdown');
  assert.deepEqual([...selOutcome.options], ['Old Town', 'Riverside', 'Harbor']);

  // Typing a non-existent option into <select> also emits SELECT_NEEDS_VALUE with options
  const badOption = await dom.vlive.act({ do: 'type', on: branchCtrl.n, text: 'Paris', until: Date.now() + 5000 });
  assert.ok(badOption.refused.includes('there is no option "Paris"'));
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.SELECT_NEEDS_VALUE);
  assert.deepEqual([...dom.vlive.outcome().options], ['Old Town', 'Riverside', 'Harbor']);

  // ControlOrMeta+a / Ctrl+a / Meta+a / Cmd+a select all text without "there is no such key" loop
  phone.focus();
  dom.vlive.look(['letters', 'structuredIO']);
  for (const combo of ['ControlOrMeta+a', 'Ctrl+a', 'Meta+a', 'Cmd+a']) {
    phone.setSelectionRange(0, 0);
    const did = await dom.vlive.act({ do: 'key', key: combo, until: Date.now() + 5000 });
    assert.equal(did.refused, undefined, `${combo} must succeed`);
    assert.equal(phone.selectionStart, 0);
    assert.equal(phone.selectionEnd, '503-555-01'.length);
    const prose = await dom.vlive.result(did);
    assert.equal(prose, 'the page changed: all text is selected');
    const keyOutcome = dom.vlive.outcome();
    assert.equal(keyOutcome.status, 'ok');
    assert.equal(keyOutcome.code, OUTCOME_CODES.MODIFIER_SELECT_ALL);
    assert.equal(keyOutcome.ok, true);
    assert.equal(keyOutcome.changed, true);
    assert.equal(keyOutcome.controlKind, 'text field');
  }
});

test('OutcomeIR covers OK, ALREADY_SET, NO_CHANGE, SCROLLED, SCROLL_AT_BOUND, NAVIGATED, and UNREACHABLE without prose regexes', async () => {
  const dom = createDom();
  const input = dom.el('input', { type: 'text', 'aria-label': 'City', value: 'Oslo' }, { left: 40, top: 40, width: 160, height: 30 });
  const modal = dom.el('button', { text: 'Apply Filter' }, { left: 40, top: 100, width: 120, height: 32 }, { display: 'none' });
  const inertBtn = dom.el('button', { text: 'More', 'aria-expanded': 'false' }, { left: 220, top: 40, width: 80, height: 30 });
  const offBtn = dom.el('button', { text: 'Submit', disabled: true }, { left: 320, top: 40, width: 90, height: 30 });
  const scrollBox = dom.el('div', {}, { left: 40, top: 180, width: 300, height: 100 }, { overflowY: 'auto' });
  scrollBox.scrollHeight = 400;
  scrollBox.clientHeight = 100;
  dom.document.body.append(input, modal, inertBtn, offBtn, scrollBox);

  const { controls } = dom.vlive.look(['letters', 'structuredIO']);
  const cityCtrl = controls.find((c) => c.name === 'City');
  const inertCtrl = controls.find((c) => c.name === 'More');
  const offCtrl = controls.find((c) => c.name === 'Submit');

  // 1. OK with full stateDelta
  dom.vlive.before();
  input.value = 'Bergen';
  modal._style.display = 'block';
  const prose = await dom.vlive.result({ page: performance.timeOrigin, on: cityCtrl.id, dy: 0, isSearch: false });
  assert.equal(prose, 'the page changed: it now says "Bergen"; in sight now: "Apply Filter"');
  const okOutcome = dom.vlive.outcome(prose);
  assert.equal(okOutcome.status, 'ok');
  assert.equal(okOutcome.code, OUTCOME_CODES.OK);
  assert.equal(okOutcome.ok, true);
  assert.equal(okOutcome.changed, true);
  assert.equal(okOutcome.controlKind, 'text field');
  assert.deepEqual(JSON.parse(JSON.stringify(okOutcome.stateDelta)), {
    urlChanged: false,
    scrollChanged: false,
    valueChanged: true,
    domMutated: true,
    target: 'City',
    before: 'Oslo',
    after: 'Bergen',
    appeared: ['Apply Filter'],
    disappeared: [],
  });
  assert.equal(isNoOpOutcome(okOutcome), false);

  // 2. ALREADY_SET when typing the exact value already present (even when focus moves onto the field, and again when already focused)
  dom.vlive.look(['letters', 'structuredIO']);
  const didSameUnfocused = await dom.vlive.act({ do: 'type', on: cityCtrl.n, text: 'Bergen', until: Date.now() + 5000 });
  const unfocusedProse = await dom.vlive.result(didSameUnfocused);
  assert.equal(unfocusedProse, 'the page changed: it has the cursor now');
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.ALREADY_SET);
  assert.equal(dom.vlive.outcome().changed, false);

  dom.vlive.look(['letters', 'structuredIO']);
  const didSame = await dom.vlive.act({ do: 'type', on: cityCtrl.n, text: 'Bergen', until: Date.now() + 5000 });
  const sameProse = await dom.vlive.result(didSame);
  assert.equal(sameProse, 'nothing changed');
  const alreadyOutcome = dom.vlive.outcome();
  assert.equal(alreadyOutcome.status, 'noop');
  assert.equal(alreadyOutcome.code, OUTCOME_CODES.ALREADY_SET);
  assert.equal(alreadyOutcome.ok, true);
  assert.equal(alreadyOutcome.changed, false);
  assert.equal(isNoOpOutcome(alreadyOutcome), true);

  // 3. NO_CHANGE when clicking an inert control that mutates nothing
  const didInert = await dom.vlive.act({ do: 'click', on: inertCtrl.n, until: Date.now() + 5000 });
  const inertProse = await dom.vlive.result(didInert);
  assert.equal(inertProse, 'nothing changed');
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.NO_CHANGE);

  // 4. SCROLLED then SCROLL_AT_BOUND
  const didScroll = await dom.vlive.act({ do: 'scroll', dy: 250, until: Date.now() + 5000 });
  await dom.vlive.result(didScroll);
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.SCROLLED);
  assert.equal(dom.vlive.outcome().stateDelta.scrollChanged, true);
  scrollBox.scrollTop = 300;
  dom.vlive.look(['letters', 'structuredIO']);
  const didBound = await dom.vlive.act({ do: 'scroll', dy: 250, until: Date.now() + 5000 });
  await dom.vlive.result(didBound);
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.SCROLL_AT_BOUND);
  assert.equal(dom.vlive.outcome().changed, false);

  // 5. NAVIGATED on cross-page timeOrigin change
  await dom.vlive.result({ page: performance.timeOrigin - 1000, on: 0, dy: 0, isSearch: false });
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.NAVIGATED);
  assert.equal(dom.vlive.outcome().stateDelta.urlChanged, true);

  // 6. UNREACHABLE on disabled control
  const freshOff = dom.vlive.look(['letters', 'structuredIO']).controls.find((c) => c.name === 'Submit');
  const didOff = await dom.vlive.act({ do: 'click', on: freshOff.n, until: Date.now() + 5000 });
  assert.ok(didOff.refused.includes('it is switched off'));
  assert.equal(dom.vlive.outcome().code, OUTCOME_CODES.UNREACHABLE);
  assert.equal(dom.vlive.outcome().ok, false);

  // 7. Direct structured_io builders
  const delta = createStateDelta({ valueChanged: true, target: 'Qty', before: '1', after: '2' });
  const built = buildOutcomeIR({ status: 'ok', code: OUTCOME_CODES.OK, controlKind: 'number field', stateDelta: delta }, 'the page changed');
  assert.equal(built.code, OUTCOME_CODES.OK);
  assert.equal(built.stateDelta.after, '2');
  assert.equal(attachStructuredOutcome({ result: prose, over: false }, ['letters']).outcome, undefined);
  assert.equal(attachStructuredOutcome({ result: prose, over: false }, ['letters', 'structuredIO'], okOutcome).outcome.code, OUTCOME_CODES.OK);
});

test('Website.act attaches typed OutcomeIR (including SELECT_NEEDS_VALUE options on refusals) only when structuredIO is enabled', async () => {
  const origChrome = globalThis.chrome;
  let nextActResult = { page: 1, first: '', on: 2, dy: 0, isSearch: false };
  let nextOutcome = {
    status: 'ok',
    code: 'OK',
    controlKind: 'slider',
    options: [],
    stateDelta: { urlChanged: false, scrollChanged: false, valueChanged: true, domMutated: true, target: 'Max Price', before: '50', after: '150', appeared: [], disappeared: [] },
  };
  globalThis.chrome = {
    tabs: { get: async (id) => ({ id, windowId: 1, url: 'https://example.org/map', active: true, status: 'complete' }) },
    runtime: { onMessage: { addListener: () => {}, removeListener: () => {} } },
    action: { setBadgeText: async () => {} },
    scripting: {
      executeScript: async ({ args }) => {
        if (!args) return [{}];
        const [method, val] = args;
        if (method === 'act') return [{ result: nextActResult }];
        if (method === 'result') return [{ result: 'the page changed: it now says "150"' }];
        if (method === 'outcome') return [{ result: { ...nextOutcome, prose: val } }];
        return [{}];
      },
    },
  };
  globalThis.chrome.tabs.onActivated = { addListener: () => {}, removeListener: () => {} };
  globalThis.chrome.tabs.onRemoved = { addListener: () => {}, removeListener: () => {} };
  try {
    const plainSite = new Website(7, () => {});
    await plainSite.open(['letters']);
    const plainRes = await plainSite.act({ do: 'drag', on: 1, to: [200, 80] });
    assert.equal(plainRes.result, 'the page changed: it now says "150"');
    assert.equal(plainRes.outcome, undefined);

    const structSite = new Website(7, () => {});
    await structSite.open(['letters', 'dragZoom', 'structuredIO']);
    const structRes = await structSite.act({ do: 'drag', on: 1, to: [200, 80] });
    assert.equal(structRes.result, 'the page changed: it now says "150"');
    assert.equal(structRes.outcome.code, 'OK');
    assert.equal(structRes.outcome.stateDelta.target, 'Max Price');
    assert.equal(structRes.outcome.stateDelta.before, '50');
    assert.equal(structRes.outcome.stateDelta.after, '150');

    nextActResult = { refused: 'nothing was done: a click doesn\'t choose anything in a dropdown. Use "type" with the option as the text' };
    nextOutcome = {
      status: 'refused',
      code: 'SELECT_NEEDS_VALUE',
      controlKind: 'dropdown',
      options: ['Old Town', 'Riverside'],
      stateDelta: createStateDelta({ target: 'Branch' }),
    };
    const dropRes = await structSite.act({ do: 'click', on: 3 });
    assert.equal(dropRes.outcome.code, 'SELECT_NEEDS_VALUE');
    assert.deepEqual(dropRes.outcome.options, ['Old Town', 'Riverside']);
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('fixes.liveWatch gates universal {"do":"wait"}, detects idle gauge mutations (kettle 65°C->75°C), treats static pages as noop, and caps at 15 polls', async () => {
  const controls = [{ id: 10, n: 0, kind: 'text', name: '65°C', value: '', now: '' }];
  assert.equal(read('{"do":"wait"}', { letters: true, liveWatch: false }, controls), null);
  assert.equal(liveWatchRule({ liveWatch: false }), '');

  const parsedWait = read('Wait for temperature.\n{"do":"wait"}', { letters: true, liveWatch: true }, controls);
  assert.deepEqual(parsedWait, { do: 'wait', dy: 0.1, liveWatch: true, why: 'Wait for temperature.' });
  assert.equal(told(parsedWait, controls, { letters: true }), 'wait');
  assert.equal(isWaitStep(parsedWait), true);
  assert.equal(isWaitStep({ do: 'scroll', dy: 0.1 }), true);
  assert.equal(isWaitStep({ do: 'scroll', dy: 100 }), false);

  const watchMoment = moment(
    { job: 'Stop kettle at 80°C', written: 'Stop kettle at 80°C', spoken: false, past: [], controls, seen: {} },
    { ...job.fixes, liveWatch: true },
  );
  assert.ok(watchMoment.includes('"do": "wait"'));

  // Direct snapshot mutation check (`didPageMutateWhileIdle`)
  assert.equal(didPageMutateWhileIdle(controls, controls).mutated, false);
  const heated = [{ id: 10, n: 0, kind: 'text', name: '75°C', value: '', now: '' }];
  const diff = didPageMutateWhileIdle(controls, heated);
  assert.equal(diff.mutated, true);
  assert.equal(diff.prose, 'the page changed while waiting: "65°C" became "75°C"');

  // Bounded 15-poll live watch via JobScreen.take + pollLiveWatch
  let temp = 60;
  let lookCount = 0;
  const origTabCall = globalThis.tabCall;
  const origFetch = globalThis.fetch;
  const origBitmap = globalThis.createImageBitmap;
  const origLiveWatch = job.fixes.liveWatch;
  const origStructIO = job.fixes.structuredIO;
  globalThis.tabCall = async (method) => {
    if (method === 'look') {
      lookCount += 1;
      if (lookCount > 1) temp += 5;
      return {
        picture: 'data:image/png;base64,',
        scale: 1,
        part: { x: 0, y: 0, width: 800, height: 600 },
        controls: [{ id: 10, n: 0, kind: 'text', name: `${temp}°C`, value: '', now: '', x: 100, y: 100, w: 80, h: 40 }],
      };
    }
    return { result: 'the page changed', over: false };
  };
  globalThis.fetch = async () => ({ blob: async () => ({}) });
  globalThis.createImageBitmap = async () => ({ width: 800, height: 600, close: () => {} });
  job.fixes.liveWatch = true;
  job.fixes.structuredIO = true;
  try {
    const screen = new JobScreen();
    await screen.attach();
    const res1 = await screen.take({ do: 'wait', dy: 0.1, watchDelayMs: 5 });
    assert.equal(res1.result, 'the page changed while waiting: "60°C" became "65°C"');
    assert.equal(res1.outcome.code, OUTCOME_CODES.OK);
    assert.equal(res1.outcome.changed, true);

    // Also works identically for PlanIR { op: 'wait' } mapped to { do: 'scroll', dy: 0.1 }
    await screen.look();
    const res2 = await screen.take({ do: 'scroll', dy: 0.1, watchDelayMs: 5 });
    assert.equal(res2.outcome.changed, true);

    // Static page returns NO_CHANGE noop
    const staticToken = {};
    const staticRes = await pollLiveWatch({
      screen: staticToken,
      beforeControls: controls,
      readControls: async () => controls,
      structuredIO: true,
      delayMs: 1,
      maxSubPolls: 2,
    });
    assert.equal(staticRes.result, 'nothing changed');
    assert.equal(staticRes.outcome.code, OUTCOME_CODES.NO_CHANGE);
    assert.equal(staticRes.outcome.changed, false);

    // Hard cap at MAX_LIVE_WATCH_POLLS (15) prevents infinite loop on endless clocks
    const capToken = {};
    resetLiveWatch(capToken);
    let tick = 0;
    for (let i = 0; i < MAX_LIVE_WATCH_POLLS; i += 1) {
      const r = await pollLiveWatch({
        screen: capToken,
        beforeControls: [{ id: 1, kind: 'text', name: String(tick) }],
        readControls: async () => [{ id: 1, kind: 'text', name: String((tick += 1)) }],
        structuredIO: true,
        delayMs: 0,
        maxSubPolls: 1,
      });
      assert.equal(r.outcome.changed, true);
    }
    const capped = await pollLiveWatch({
      screen: capToken,
      beforeControls: [{ id: 1, kind: 'text', name: String(tick) }],
      readControls: async () => [{ id: 1, kind: 'text', name: String((tick += 1)) }],
      structuredIO: true,
      delayMs: 0,
      maxSubPolls: 1,
    });
    assert.equal(capped.result, 'nothing changed', '16th consecutive watch poll must cap to noop');
    assert.equal(capped.outcome.changed, false);
  } finally {
    job.fixes.liveWatch = origLiveWatch;
    job.fixes.structuredIO = origStructIO;
    globalThis.tabCall = origTabCall;
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origBitmap;
  }
});

test('fixes.progressBudget renews lease past 30 steps on net-new DOM states (up to 120), ignores restless clocks, and halts state-cycling stalls at 10', async () => {
  const base = [
    { kind: 'page', name: 'Shop', now: 'address shop.test/' },
    { id: 1, n: 1, tag: 'A', kind: 'text field', name: 'Search', value: 'lamp', now: 'lamp' },
    { id: 9, n: 0, kind: 'text', name: '12:00:01', restless: true },
  ];
  const tickClockOnly = [base[0], base[1], { id: 9, n: 0, kind: 'text', name: '12:00:09', restless: true }];
  const newQuery = [base[0], { ...base[1], value: 'desk lamp', now: 'desk lamp' }, base[2]];
  assert.equal(stateFingerprint(base), stateFingerprint(tickClockOnly), 'restless clock ticks must not alter stateFingerprint');
  assert.notEqual(stateFingerprint(base), stateFingerprint(newQuery), 'real DOM value edits must produce a new stateFingerprint');
  assert.deepEqual(scaleStepToPage({ do: 'drag', from: [100, 100], to: [200, 200] }, null), { do: 'drag', from: [100, 100], to: [200, 200] });

  async function runSyntheticAgent(totalWorkSteps, progressBudget, cycleOnly = false) {
    let count = 0;
    const makeControls = () => [
      { kind: 'page', name: 'Batch Editor', now: 'address app.test/' },
      {
        id: 1,
        n: 1,
        tag: 'A',
        kind: 'button',
        name: cycleOnly ? `Tab ${count % 2}` : `Next Item ${count}`,
        value: '',
        now: '',
        x: 100,
        y: 80,
        w: 80,
        h: 30,
      },
    ];
    const screen = {
      controls: makeControls(),
      cells: [],
      heard: () => {},
      async look() {
        this.controls = makeControls();
      },
      async take() {
        count += 1;
        this.controls = makeControls();
        return { result: `the page changed: step ${count}`, over: false };
      },
      shown: () => 'data:image/png;base64,',
    };
    let lastEnding = '';
    const agent = new Agent({
      screen,
      task: { fixes: { ...job.fixes, progressBudget, sure: false, careful: false, twice: false } },
      recorded: () => [],
      note: (kind, fields) => {
        if (kind === 'waiting') lastEnding = fields?.ending ?? '';
      },
      end: () => {},
      ask: async () => (count < totalWorkSteps ? 'Advance.\n{"do":"click","on":"A"}' : 'All done.\n{"do":"done"}'),
    });
    await agent.typed('Process all items.');
    return { count, ending: lastEnding };
  }

  const withoutLease = await runSyntheticAgent(42, false, false);
  assert.equal(withoutLease.count, 30);
  assert.ok(withoutLease.ending.includes('stopped here after 30 steps'));

  const withLease = await runSyntheticAgent(42, true, false);
  assert.equal(withLease.count, 42, 'productive net-new DOM states must renew lease past 30 steps');
  assert.ok(withLease.ending.startsWith('Done'));

  const cycling = await runSyntheticAgent(42, true, true);
  assert.ok(cycling.count <= MAX_STALL_STEPS + 2, `state-cycling loop must halt around ${MAX_STALL_STEPS} steps, ran ${cycling.count}`);
  assert.ok(cycling.ending.toLowerCase().includes('stuck'));

  const simJob = { typed: 'Infinite scroll', past: [] };
  checkProgressLease(simJob, [{ id: 1, kind: 'text', name: 'row 0' }]);
  let fuseEnd = '';
  for (let i = 1; i <= MAX_LEASE_STEPS; i += 1) {
    simJob.past.push({ said: 'scroll down', result: 'the page changed: moved down', held: false });
    fuseEnd = checkProgressLease(simJob, [{ id: 1, kind: 'text', name: `row ${i}` }]);
  }
  assert.equal(simJob.stallSteps, 0);
  assert.equal(simJob.leaseSteps, MAX_LEASE_STEPS);
  assert.ok(fuseEnd.includes('stopped here after 120 steps'));
  assert.equal(canRenewProgressLease(simJob, 'I stopped here after 30 steps. Please say what is left to do.', { progressBudget: true }, null), false);
});

test('Speedup B (+large JPEG 0.9 encoding) and Speedup C (parallel Step-1 TurnIntent prefetch) preserve PNG baseline and overlap latency', async () => {
  // 1. Speedup B: JobScreen.shown() emits image/jpeg (quality 0.9) ONLY when large is ON and size < 1; baseline stays image/png
  const toDataCalls = [];
  const origDoc = globalThis.document;
  const origTabCall = globalThis.tabCall;
  const origFetch = globalThis.fetch;
  const origBitmap = globalThis.createImageBitmap;
  const origLarge = job.fixes.large;
  globalThis.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({
        fillStyle: '',
        imageSmoothingQuality: '',
        fillRect: () => {},
        scale: () => {},
        drawImage: () => {},
      }),
      toDataURL: (type, quality) => {
        toDataCalls.push({ type, quality });
        return `data:${type};base64,stub`;
      },
    }),
  };
  globalThis.tabCall = async (method) => {
    if (method === 'look') return { picture: 'data:image/png;base64,', scale: 1, part: { x: 0, y: 0, width: 1280, height: 960 }, controls: [] };
    return {};
  };
  globalThis.fetch = async () => ({ blob: async () => ({}) });
  globalThis.createImageBitmap = async () => ({ width: 1280, height: 960, close: () => {} });
  try {
    const screen = new JobScreen();
    await screen.attach();
    job.fixes.large = false;
    assert.equal(screen.shown(), 'data:image/png;base64,stub');
    assert.deepEqual(toDataCalls.at(-1), { type: 'image/png', quality: undefined });

    job.fixes.large = true;
    assert.equal(screen.shown(), 'data:image/jpeg;base64,stub');
    assert.deepEqual(toDataCalls.at(-1), { type: 'image/jpeg', quality: 0.9 });
  } finally {
    job.fixes.large = origLarge;
    globalThis.document = origDoc;
    globalThis.tabCall = origTabCall;
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origBitmap;
  }

  // 2. Speedup C: planWithPrefetch runs Step-1 TurnIntent warmup in parallel with planning, and skips when universalIntent is OFF
  let warmedOff = 0;
  const stepOff = await planWithPrefetch(
    async () => ({ do: 'done' }),
    async () => {
      warmedOff += 1;
    },
    { written: 'Filter desk lamps under 60' },
    { universalIntent: false, progressBudget: true },
    false,
    true,
  );
  assert.deepEqual(stepOff, { do: 'done' });
  assert.equal(warmedOff, 0);

  const jobObj = { written: 'Filter desk lamps under 60' };
  let [inFlight, maxInFlight, releaseOverlap] = [0, 0, null];
  const bothStarted = new Promise((r) => { releaseOverlap = r; });
  const t0 = performance.now();
  const stepOn = await planWithPrefetch(
    async () => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      if (maxInFlight >= 2) releaseOverlap();
      try {
        await Promise.race([bothStarted, new Promise((r) => setTimeout(r, 70))]);
        return { do: 'click', on: 1 };
      } finally {
        inFlight -= 1;
      }
    },
    async () => {
      inFlight += 1;
      maxInFlight = Math.max(maxInFlight, inFlight);
      if (maxInFlight >= 2) releaseOverlap();
      try {
        await Promise.race([bothStarted, new Promise((r) => setTimeout(r, 60))]);
        jobObj.turnIntent = { turn_act: 'task' };
      } finally {
        inFlight -= 1;
      }
    },
    jobObj,
    { universalIntent: true, progressBudget: true },
    true,
    true,
  );
  const elapsed = performance.now() - t0;
  assert.deepEqual(stepOn, { do: 'click', on: 1 });
  assert.deepEqual(jobObj.turnIntent, { turn_act: 'task' });
  assert.equal(maxInFlight, 2, 'plan and TurnIntent prefetch must overlap concurrently in flight');
  assert.ok(elapsed < 1500, `expected concurrent barrier completion (<1500ms), took ${elapsed.toFixed(1)}ms`);
});

test('non-text controls like checkbox#pin-review are never isPersonal, and CSS class / ::after toggle cells report marked state diffs (#551-B1b, #565-B1-A)', async () => {
  const sandbox = createDom();
  const { document: doc, el: makeEl } = sandbox;
  let pseudoCheck = false;
  const origGcs = sandbox.getComputedStyle;
  sandbox.getComputedStyle = (el, pseudo) => {
    if (pseudo === '::after' && el?.id === 'slot-cell') return { content: pseudoCheck ? '"✓"' : 'none' };
    return origGcs(el, pseudo);
  };

  const pinCheckbox = makeEl('input', { id: 'pin-review', type: 'checkbox', 'aria-label': 'Flag selected month for review' }, { left: 40, top: 40, width: 22, height: 22 });
  const pinText = makeEl('input', { id: 'card-pin', type: 'text', autocomplete: 'one-time-code', 'aria-label': 'Card PIN' }, { left: 40, top: 80, width: 120, height: 28 });
  const slotBtn = makeEl('div', { id: 'slot-cell', role: 'button', class: 'cell', 'aria-label': 'Tue 10:00' }, { left: 40, top: 130, width: 92, height: 92 });
  slotBtn.addEventListener('click', () => {
    pseudoCheck = !pseudoCheck;
    slotBtn.className = pseudoCheck ? 'cell chosen' : 'cell';
  });
  doc.body.append(pinCheckbox, pinText, slotBtn);

  const { vlive } = sandbox;
  assert.equal(vlive.isPersonal(pinCheckbox), false, 'checkbox#pin-review must never be classified as personal PIN input');
  assert.equal(vlive.isPersonal(pinText), true, 'text input#card-pin must remain personal');

  const snap = vlive.look(['structuredIO', 'dragZoom']);
  const pinCtrl = snap.controls.find((c) => c.name === 'Flag selected month for review');
  const textCtrl = snap.controls.find((c) => c.name === 'Card PIN');
  const slotCtrl = snap.controls.find((c) => c.name === 'Tue 10:00');
  assert.ok(pinCtrl && !pinCtrl.isPersonal);
  assert.equal(textCtrl?.isPersonal, true);
  assert.ok(slotCtrl, 'expected Tue 10:00 cell control');

  const act1 = await vlive.act({ do: 'click', on: slotCtrl.n });
  const res1 = await vlive.result(act1);
  assert.ok(res1.includes('is marked now'), `expected marked diff prose, got: ${res1}`);
  assert.equal(vlive.outcome().code, 'OK');
  assert.equal(vlive.outcome().stateDelta.domMutated, true);

  vlive.look(['structuredIO', 'dragZoom']);
  const act2 = await vlive.act({ do: 'click', on: slotCtrl.n });
  const res2 = await vlive.result(act2);
  assert.ok(res2.includes('is no longer marked'), `expected unmarked diff prose, got: ${res2}`);
  assert.equal(vlive.outcome().code, 'OK');
});


test('models/drag.mjs decodeDragToolCall, task.supportedOps advertisement, planner replay (MolmoWeb2 & Qwen), import independence, and unsupported-drag refusal', async () => {
  const controls = [
    { n: 1, tag: 'A', kind: 'slider', name: 'Max Price', x: 160, y: 120, w: 120, h: 24, out: '' },
    { n: 2, tag: 'B', kind: 'password field', name: 'Account PIN', x: 480, y: 240, w: 120, h: 28, out: '' },
  ];

  // 1. Direct models/drag.mjs decodeDragToolCall checks both endpoints & sensitive controls
  const qwenFixture = 'Drag slider to $60.\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click_drag","start_coordinate":[250,250],"coordinate":[750,250]}}</tool_call>';
  const molmoFixture = 'drag(<point x="25" y="25"/>, <point x="50" y="50"/>)';
  const sliderDrag = decodeDragToolCall(qwenFixture, { controls, fixes: { dragZoom: true, multiTab: false } });
  assert.equal(sliderDrag.op, 'drag');
  assert.equal(sliderDrag.targetId, 1);
  assert.deepEqual(sliderDrag.from, [160, 120]);
  assert.deepEqual(sliderDrag.to, [480, 120]);
  assert.equal(sliderDrag.blockedReason, '');

  const pointDrag = decodeDragToolCall(molmoFixture, { controls, fixes: { dragZoom: true, multiTab: false } });
  assert.equal(pointDrag.op, 'drag');
  assert.equal(pointDrag.targetId, 1);
  assert.deepEqual(pointDrag.from, [160, 120]);
  assert.deepEqual(pointDrag.to, [320, 240]);
  assert.equal(pointDrag.blockedReason, '');

  const unsafeEnd = decodeDragToolCall('<tool_call>{"arguments":{"action":"left_click_drag","start_coordinate":[100,100],"coordinate":[750,500]}}</tool_call>', { controls, fixes: { dragZoom: true } });
  assert.ok(unsafeEnd.blockedReason.includes('only the person types a password'));
  const unsafeStart = decodeDragToolCall('drag(<point x="75" y="50"/>, <point x="25" y="25"/>)', { controls, fixes: { dragZoom: true } });
  assert.ok(unsafeStart.blockedReason.includes('only the person types a password'));

  // 2. Task supportedOps advertisement
  assert.equal(job.supportedOps({ ...job.fixes, dragZoom: false, multiTab: false }).includes('drag'), false);
  assert.equal(job.supportedOps({ ...job.fixes, dragZoom: true, multiTab: false }).includes('drag'), true);
  assert.equal(job.supportedOps({ ...job.fixes, dragZoom: true, multiTab: false }).includes('open_tab'), false);
  assert.equal(job.supportedOps({ ...job.fixes, dragZoom: false, multiTab: true }).includes('open_tab'), true);

  // 3. Unsupported drag and zoom through JobLoop / JobScreen dispatch zero native/DOM actions (default, explicit-off, and task-off)
  const prevTabCall = globalThis.tabCall;
  const prevFetch = globalThis.fetch;
  const prevBitmap = globalThis.createImageBitmap;
  let actDispatches = 0;
  try {
    const tinyPng = 'data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC';
    globalThis.fetch = async () => ({ blob: async () => ({}) });
    globalThis.createImageBitmap = async () => ({ width: 640, height: 480, close: () => {} });
    globalThis.tabCall = async (method) => {
      if (method === 'look') return { picture: tinyPng, scale: 1, part: { x: 0, y: 0, width: 640, height: 480 }, controls };
      if (method === 'act') { actDispatches += 1; return { result: 'changed', over: false }; }
      return {};
    };
    const defaultScreen = new JobScreen();
    await defaultScreen.attach();
    const explicitOff = new JobScreen({ fixes: { ...job.fixes, dragZoom: false } });
    await explicitOff.attach();
    const taskOff = job.withFixes('-dragZoom,+careful');
    const screenOff = new JobScreen({ task: taskOff });
    await screenOff.attach();

    for (const [label, screen] of [['default JobScreen()', defaultScreen], ['explicit dragZoom:false', explicitOff], ['task -dragZoom,+careful', screenOff]]) {
      assert.equal(screen.supportedOps().includes('drag'), false, `${label} supportedOps must omit drag`);
      assert.equal(screen.supportedOps().includes('zoom'), false, `${label} supportedOps must omit zoom`);
      const dragRes = await screen.take({ do: 'drag', on: 1, from: [160, 120], to: [320, 240] });
      assert.equal(dragRes.result, 'nothing was done: drag is not supported here', `${label} must refuse drag`);
      const zoomRes = await screen.take({ do: 'zoom', at: [320, 240], direction: 'in' });
      assert.equal(zoomRes.result, 'nothing was done: zoom is not supported here', `${label} must refuse zoom`);
    }
    assert.equal(actDispatches, 0, 'JobScreen.take must not dispatch unsupported drag or zoom');

    for (const [op, promptLine, goal] of [
      ['drag', 'Drag slider Max Price to 60.\n{"do":"drag","on":"A","from":[160,120],"to":[320,120]}', 'Move Max Price to 60'],
      ['zoom', 'Zoom in on map.\n{"do":"zoom","at":[320,240],"direction":"in"}', 'Zoom in on map'],
    ]) {
      const answers = [promptLine, 'All set.\n{"do":"done"}'];
      const notes = [];
      const agent = new Agent({
        screen: {
          controls,
          cells: [],
          supportedOps: () => taskOff.supportedOps(),
          heard: () => {},
          look: async () => {},
          shown: () => tinyPng,
          take: async () => { actDispatches += 1; return { result: 'changed', over: false }; },
        },
        task: taskOff,
        ask: async () => answers.shift() ?? '{"do":"done"}',
        note: (kind, detail) => notes.push({ kind, ...detail }),
      });
      await agent.typed(goal);
      assert.equal(actDispatches, 0, `Unsupported ${op} in JobLoop must dispatch zero actions`);
      assert.ok(notes.some((n) => n.kind === 'held' && String(n.does).includes(`nothing was done: ${op} is not supported here`)));
    }
  } finally {
    globalThis.tabCall = prevTabCall;
    globalThis.fetch = prevFetch;
    globalThis.createImageBitmap = prevBitmap;
  }

  // 4. End-to-end ModelGraph.planJobStep replay (runs in BOTH 2 + 4 and 2 + 3 + 4!) + isolated subprocess import-independence check
  if (typeof modelsNs.registerRoleAdapter === 'function') {
    const mgUrl = new URL('../../apps/vlive/web/runtime/model_graph.mjs', import.meta.url);
    const { createModelGraph } = await import(mgUrl.href);

    const molmoGraph = createModelGraph({ roles: { planner: { adapter: 'molmoweb2', ask: async () => molmoFixture } } });
    const molmoSupported = await molmoGraph.planJobStep({ jobText: 'Move slider', controls, fixes: { dragZoom: true, multiTab: false } });
    assert.equal(molmoSupported.do, 'drag');
    assert.equal(molmoSupported.on, 1);
    assert.deepEqual(molmoSupported.from, [160, 120]);
    assert.deepEqual(molmoSupported.to, [320, 240]);

    const qwenGraph = createModelGraph({ roles: { planner: { adapter: 'qwen_omni', ask: async () => qwenFixture } } });
    const qwenSupported = await qwenGraph.planJobStep({ jobText: 'Move slider', controls, fixes: { dragZoom: true, multiTab: false } });
    assert.equal(qwenSupported.do, 'drag');
    assert.equal(qwenSupported.on, 1);
    assert.deepEqual(qwenSupported.from, [160, 120]);
    assert.deepEqual(qwenSupported.to, [480, 120]);

    // Unsupported drag through planJobStep (via dragZoom: false OR task.supportedOps without 'drag')
    const molmoUnsupported = await molmoGraph.planJobStep({ jobText: 'Move slider', controls, fixes: { dragZoom: false, multiTab: false } });
    assert.equal(molmoUnsupported.do, 'drag');
    assert.equal(molmoUnsupported.unsupported, true);
    assert.equal(molmoUnsupported.blockedReason, 'nothing was done: drag is not supported here');

    const qwenUnsupportedByTask = await qwenGraph.planJobStep(
      { jobText: 'Move slider', controls, fixes: { dragZoom: false, multiTab: false } },
      { task: job.withFixes('-dragZoom,-multiTab') },
    );
    assert.equal(qwenUnsupportedByTask.do, 'drag');
    assert.equal(qwenUnsupportedByTask.unsupported, true);
    assert.equal(qwenUnsupportedByTask.blockedReason, 'nothing was done: drag is not supported here');

    // Fresh Node process: verify identical MolmoWeb2 & Qwen drag output and untouched adapter registry BEFORE vs AFTER importing tasks/registry.mjs
    const repoRoot = path.resolve(WEB, '../../..');
    const probeScript = `
      import assert from 'node:assert/strict';
      import * as models from './apps/vlive/web/models/index.mjs';
      import { createModelGraph } from './apps/vlive/web/runtime/model_graph.mjs';
      const controls = [{ n: 1, tag: 'A', kind: 'slider', name: 'Max Price', x: 160, y: 120, w: 120, h: 24, out: '' }];
      const molmoFixture = 'drag(<point x="25" y="25"/>, <point x="50" y="50"/>)';
      const qwenFixture = 'Drag slider to $60.\\n<tool_call>{"name":"computer_use","arguments":{"action":"left_click_drag","start_coordinate":[250,250],"coordinate":[750,250]}}</tool_call>';
      const snapAdapters = () => models.listRoleAdapters().map((id) => [id, models.getRoleAdapter(id)]);
      const beforeAdapters = snapAdapters();
      const runBoth = async () => ({
        molmo: await createModelGraph({ roles: { planner: { adapter: 'molmoweb2', ask: async () => molmoFixture } } }).planJobStep({ jobText: 'Slider', controls, fixes: { dragZoom: true, multiTab: false } }),
        qwen: await createModelGraph({ roles: { planner: { adapter: 'qwen_omni', ask: async () => qwenFixture } } }).planJobStep({ jobText: 'Slider', controls, fixes: { dragZoom: true, multiTab: false } }),
        molmoOff: await createModelGraph({ roles: { planner: { adapter: 'molmoweb2', ask: async () => molmoFixture } } }).planJobStep({ jobText: 'Slider', controls, fixes: { dragZoom: false, multiTab: false } }),
      });
      const before = await runBoth();
      await import('./apps/vlive/web/tasks/registry.mjs');
      const afterAdapters = snapAdapters();
      const after = await runBoth();
      assert.equal(beforeAdapters.length, afterAdapters.length);
      for (let i = 0; i < beforeAdapters.length; i += 1) {
        assert.equal(beforeAdapters[i][0], afterAdapters[i][0]);
        assert.equal(beforeAdapters[i][1], afterAdapters[i][1], 'tasks/registry.mjs must not rewrite global role adapter ' + beforeAdapters[i][0]);
      }
      assert.deepEqual(before, after);
      assert.deepEqual([before.molmo.do, before.molmo.from, before.molmo.to], ['drag', [160, 120], [320, 240]]);
      assert.deepEqual([before.qwen.do, before.qwen.from, before.qwen.to], ['drag', [160, 120], [480, 120]]);
      assert.equal(before.molmoOff.unsupported, true);
      assert.equal(before.molmoOff.blockedReason, 'nothing was done: drag is not supported here');
    `;
    execFileSync(process.execPath, ['--input-type=module', '-e', probeScript], { cwd: repoRoot, stdio: 'pipe' });
  }
});
