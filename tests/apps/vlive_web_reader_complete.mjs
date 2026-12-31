// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
// Unit, DOM-mock, and large-page scale/timing tests for Item 5 (page_reader.js, page_user.js, JobScreen active fixes).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { placed } from '../../apps/vlive/web/tasks/job/map/index.mjs';
import { job, JobScreen } from '../../apps/vlive/web/tasks/job/task.mjs';
import { inFull } from '../../apps/vlive/web/tasks/job/tell.mjs';
import { Website, withMarks } from '../../apps/vlive/web/tasks/job/website.mjs';
import { scanJsSource } from '../../tools/check_zero_regex.mjs';

const isSelIdent = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_' || c === '-';
const isJsIdent = (c) => isSelIdent(c) && c !== '-' || c === '$';
const isAsciiWs = (c) => c === ' ' || c === '\t' || c === '\n' || c === '\r' || c === '\f';

function splitAsciiWs(str) {
  const out = [];
  let i = 0;
  while (i < str.length) {
    while (i < str.length && isAsciiWs(str[i])) i += 1;
    if (i >= str.length) break;
    const start = i;
    while (i < str.length && !isAsciiWs(str[i])) i += 1;
    out.push(str.slice(start, i));
  }
  return out;
}

function splitTopLevelWs(str) {
  const out = [];
  let depth = 0;
  let cur = '';
  for (let i = 0; i < str.length; i += 1) {
    const ch = str[i];
    if (ch === '(' || ch === '[') depth += 1;
    else if (ch === ')' || ch === ']') depth -= 1;
    if (depth === 0 && isAsciiWs(ch)) {
      if (cur) {
        out.push(cur);
        cur = '';
      }
    } else {
      cur += ch;
    }
  }
  if (cur) out.push(cur);
  return out;
}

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
  if (s.startsWith(':scope > ')) return compileSingleSelector(s.slice(9));

  const notAt = s.lastIndexOf(':not(');
  if (notAt !== -1 && s.endsWith(')') && !s.slice(notAt + 5, -1).includes(')')) {
    const baseStr = s.slice(0, notAt).trim();
    const baseFn = baseStr ? compileSingleSelector(baseStr) : null;
    const excludedFns = s.slice(notAt + 5, -1).split(',').map((p) => compileSingleSelector(p));
    return (el) => (!baseFn || baseFn(el)) && !excludedFns.some((fn) => fn(el));
  }

  if (!s.startsWith('[') && !s.includes(':is(')) {
    const parts = splitTopLevelWs(s);
    if (parts.length > 1) {
      const partFns = parts.map((p) => compileSingleSelector(p));
      const leafFn = partFns.at(-1);
      return (el) => {
        if (!leafFn(el)) return false;
        let ancestor = el.parentElement;
        for (let i = partFns.length - 2; i >= 0; i -= 1) {
          while (ancestor && !partFns[i](ancestor)) ancestor = ancestor.parentElement;
          if (!ancestor) return false;
          ancestor = ancestor.parentElement;
        }
        return true;
      };
    }
  }

  let i = 0;
  while (i < s.length && isSelIdent(s[i])) i += 1;
  const tagUpper = i > 0 ? s.slice(0, i).toUpperCase() : null;
  const attrs = [];
  const classes = [];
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
    } else if (s[i] === '.') {
      let end = i + 1;
      while (end < s.length && isSelIdent(s[end])) end += 1;
      if (end > i + 1) classes.push(s.slice(i + 1, end));
      i = end;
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
    if (classes.length) {
      const elClasses = splitAsciiWs(String(el.className ?? ''));
      for (const cls of classes) {
        if (!elClasses.includes(cls)) return false;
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

// Minimal realistic DOM harness for running classic page_reader.js + page_user.js inside Node vm.
function createDom({ width = 1280, height = 800 } = {}) {
  const stats = { rectCalls: 0, styleCalls: 0 };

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
      const pathList = [];
      for (let cur = this.target; cur; cur = cur.parentElement) pathList.push(cur);
      return pathList;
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
      this._style = { display: 'block', overflowX: 'visible', overflowY: 'visible', cursor: 'auto', pointerEvents: 'auto', position: 'static', fontFamily: 'sans-serif', backgroundColor: 'rgba(0, 0, 0, 0)', fill: 'none', ...style };
      this.dataset = {};
      this.scrollTop = 0;
      this.scrollHeight = rect.height;
      this.clientHeight = rect.height;
      this.clientWidth = rect.width;
      this.colSpan = 1;
      this.rowSpan = 1;
      this.disabled = false;
      this.readOnly = false;
      this.isContentEditable = false;
      for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') this.className = v;
        else if (k === 'text') this.append(new MockText(v));
        else if (k === 'value') this.value = v;
        else if (k === 'type') this.type = v;
        else if (k === 'contenteditable') this.isContentEditable = v === 'true' || v === true;
        else if (k === 'colSpan') this.colSpan = v;
        else if (k === 'rowSpan') this.rowSpan = v;
        else if (k.startsWith('data-')) this.dataset[k.slice(5)] = v;
        else this._attrs.set(k, String(v));
        if (k === 'aria-label') this.ariaLabel = v;
        if (k === 'aria-selected') this.ariaSelected = v;
        if (k === 'aria-expanded') this.ariaExpanded = v;
        if (k === 'aria-disabled') this.ariaDisabled = v;
        if (k === 'href') {
          this.href = v.startsWith('http') ? v : `http://localhost:9${v.startsWith('/') ? v : '/' + v}`;
          this.protocol = 'http:';
          this.origin = 'http://localhost:9';
          this.pathname = v;
          this.search = '';
        }
      }
      if (this.tagName === 'INPUT' && !this.type) this.type = 'text';
    }
    get children() {
      return this._childNodes.filter((n) => n.nodeType === 1);
    }
    get childElementCount() {
      return this.children.length;
    }
    get firstElementChild() {
      return this.children[0] ?? null;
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
    get rows() {
      return this.tagName === 'TABLE' ? this.querySelectorAll('tr') : undefined;
    }
    get cells() {
      return this.tagName === 'TR' ? this.children.filter((c) => c.tagName === 'TD' || c.tagName === 'TH') : undefined;
    }
    get options() {
      return this.tagName === 'SELECT' ? this.querySelectorAll('option') : undefined;
    }
    get selectedOptions() {
      return this.options ? this.options.filter((o) => o.selected) : undefined;
    }
    append(...nodes) {
      for (const n of nodes) {
        const node = typeof n === 'string' ? new MockText(n) : n;
        node.parentElement = this;
        this._childNodes.push(node);
      }
      return this;
    }
    getAttribute(name) {
      if (name === 'class') return this.className ?? null;
      if (name === 'type') return this.type ?? null;
      if (name === 'href') return this._attrs.get('href') ?? null;
      return this._attrs.has(name) ? this._attrs.get(name) : null;
    }
    setAttribute(name, val) {
      if (name === 'class') this.className = val;
      else this._attrs.set(name, String(val));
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
      stats.rectCalls += 1;
      return { ...this._rect };
    }
    getClientRects() {
      return [this.getBoundingClientRect()];
    }
    checkVisibility() {
      return this._style.display !== 'none' && this._style.visibility !== 'hidden';
    }
    focus() {
      doc.activeElement = this;
    }
    scrollIntoView() {}
    scrollBy({ top = 0 }) {
      this.scrollTop = Math.max(0, this.scrollTop + top);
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
    compareDocumentPosition(other) {
      const all = [];
      const walk = (n) => {
        all.push(n);
        for (const c of n.children) walk(c);
      };
      walk(doc.body);
      return all.indexOf(other) > all.indexOf(this) ? 4 : 2;
    }
  }

  class MockFormElement extends MockElement {
    constructor(attrs, rect, style) {
      super('form', attrs, rect, style);
      this.method = attrs.method ?? 'get';
    }
    get elements() {
      return this.querySelectorAll('input, button, select, textarea');
    }
  }

  class MockSvgElement extends MockElement {}

  const doc = {
    title: 'Test Page',
    readyState: 'complete',
    activeElement: null,
    documentElement: null,
    body: null,
    scrollingElement: null,
    hasFocus: () => true,
    createElement: (tag) => new MockElement(tag),
    getElementById: (id) => doc.body.querySelector(`[id="${id}"]`),
    querySelectorAll: (sel) => doc.body.querySelectorAll(sel),
    querySelector: (sel) => doc.body.querySelector(sel),
    elementFromPoint: (x, y) => {
      // Deepest visible element whose box contains (x, y)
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
    Node: Object.assign(MockNode, { TEXT_NODE: 3, ELEMENT_NODE: 1, DOCUMENT_POSITION_FOLLOWING: 4 }),
    Element: MockElement,
    HTMLFormElement: MockFormElement,
    HTMLAnchorElement: MockElement,
    SVGElement: MockSvgElement,
    Event: MockEvent,
    MouseEvent: MockEvent,
    PointerEvent: MockEvent,
    KeyboardEvent: MockEvent,
    FocusEvent: MockEvent,
    InputEvent: MockEvent,
    location: { href: 'http://localhost:9/', host: 'localhost:9', origin: 'http://localhost:9', pathname: '/', hash: '', assign: () => {} },
    innerWidth: width,
    innerHeight: height,
    scrollY: 0,
    performance,
    setTimeout,
    clearTimeout,
    URL,
    getComputedStyle: (el) => {
      stats.styleCalls += 1;
      return el._style;
    },
    el: (tag, attrs, rect, style) => {
      if (tag === 'form') return new MockFormElement(attrs, rect, style);
      if (['svg', 'rect', 'circle', 'path', 'polygon', 'g', 'text'].includes(tag)) return new MockSvgElement(tag, attrs, rect, style);
      return new MockElement(tag, attrs, rect, style);
    },
    textNode: (t) => new MockText(t),
    stats,
  };
  sandbox.globalThis = sandbox;
  sandbox.window = sandbox;
  vm.createContext(sandbox);
  new vm.Script(READER_SRC, { filename: 'page_reader.js' }).runInContext(sandbox);
  new vm.Script(USER_SRC, { filename: 'page_user.js' }).runInContext(sandbox);
  return sandbox;
}

test('page_reader.js and page_user.js are valid classic scripts with zero import/export statements', () => {
  assert.doesNotThrow(() => new vm.Script(READER_SRC));
  assert.doesNotThrow(() => new vm.Script(USER_SRC));
  assert.equal(hasModuleStmtLine(READER_SRC), false);
  assert.equal(hasModuleStmtLine(USER_SRC), false);
  assert.equal(scanJsSource(READER_SRC, 'apps/vlive/web/page_reader.js').sites.length, 0);
  assert.equal(scanJsSource(USER_SRC, 'apps/vlive/web/page_user.js').sites.length, 0);
});

test('fullText reads paragraphs whole (not clipped at 160 chars) and works end-to-end with tell.inFull', () => {
  const dom = createDom();
  const longPara =
    'Clinic ultrasound rules: please fast for eight hours before your morning appointment, drink two glasses of clear water one hour before arrival, bring your referral slip, and check in at Desk B on the second floor fifteen minutes early so the nurse can verify your records.';
  assert.ok(longPara.length > 240);
  const hugePara = 'Word '.repeat(1200).trim(); // 5999 chars
  dom.document.body.append(
    dom.el('p', { text: longPara }, { left: 20, top: 20, width: 600, height: 80 }),
    dom.el('p', { text: hugePara }, { left: 20, top: 120, width: 600, height: 120 }),
  );

  // Without fullText: clipped at 160 chars, no `full` field
  const off = dom.vlive.look(['letters']).controls;
  const pOff = off.find((c) => c.kind === 'text' && c.name.startsWith('Clinic ultrasound'));
  assert.ok(pOff.name.endsWith('…'));
  assert.equal(pOff.full, undefined);

  // With fullText: `name` stays compact (<=161), `full` holds entire paragraph, `inFull` returns complete text
  const on = dom.vlive.look(['letters', 'fullText']).controls;
  const pOn = on.find((c) => c.kind === 'text' && c.name.startsWith('Clinic ultrasound'));
  assert.equal(pOn.full, longPara);
  assert.equal(inFull('Clinic ultrasound rules: please fast for eight hours', on), longPara);

  const pHuge = on.find((c) => c.kind === 'text' && c.name.startsWith('Word Word'));
  assert.equal(pHuge.full.length, 4000, 'ultra-long text is safely capped at MOST_FULL=4000');
});

test('richReader exposes tables, rows, and cells that can be named via placed() and edited via page_user.js', async () => {
  const dom = createDom();
  const table = dom.el('table', {}, { left: 20, top: 40, width: 400, height: 120 });
  const trHead = dom.el('tr', {}, { left: 20, top: 40, width: 400, height: 30 });
  trHead.append(
    dom.el('th', { text: 'Item' }, { left: 20, top: 40, width: 120, height: 30 }),
    dom.el('th', { text: 'March' }, { left: 140, top: 40, width: 120, height: 30 }),
    dom.el('th', { text: 'April' }, { left: 260, top: 40, width: 120, height: 30 }),
  );
  const tr1 = dom.el('tr', {}, { left: 20, top: 70, width: 400, height: 30 });
  const editableCell = dom.el('td', { text: '12' }, { left: 260, top: 70, width: 120, height: 30 });
  // Simulate a spreadsheet cell that opens an <input> on double-click and commits on Enter!
  editableCell.addEventListener('dblclick', () => {
    const inp = dom.el('input', { value: editableCell.textContent }, { left: 260, top: 70, width: 120, height: 30 });
    inp.addEventListener('keydown', (e) => {
      if (e.key === 'Enter') editableCell.textContent = inp.value;
    });
    editableCell.append(inp);
    inp.focus();
  });
  tr1.append(
    dom.el('td', { text: 'Paper' }, { left: 20, top: 70, width: 120, height: 30 }),
    dom.el('td', { text: '10' }, { left: 140, top: 70, width: 120, height: 30 }),
    editableCell,
  );
  table.append(trHead, tr1);
  dom.document.body.append(table);

  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const tableCtrl = controls.find((c) => c.kind === 'table');
  const cellCtrls = controls.filter((c) => c.kind === 'cell');
  assert.ok(tableCtrl, 'table control emitted');
  assert.deepEqual([...tableCtrl.grid.columns], ['Item', 'March', 'April']);
  assert.equal(tableCtrl.grid.rows[0].name, 'Paper');

  const resolved = placed({ do: 'type', row: 'Paper', column: 'April', text: '42' }, controls.filter((c) => c.kind !== 'cell'), cellCtrls);
  assert.ok(resolved.step?.on, 'placed() resolved (Paper, April) to cell number');

  const actRes = await dom.vlive.act({ do: 'type', on: resolved.step.on, text: '42', until: Date.now() + 5000 });
  assert.equal(actRes.refused, undefined, `cell edit should succeed, got: ${actRes.refused}`);
  assert.equal(editableCell.textContent, '42', 'double-click cell editor updated cell text');
});

test('richReader attributes repeating card buttons to their exact item titles (inCard + of)', () => {
  const dom = createDom();
  const list = dom.el('div', { class: 'cart' }, { left: 20, top: 20, width: 500, height: 260 });
  for (const [idx, title] of ['Red Cup', 'Blue Slippers', 'Green Tea'].entries()) {
    const top = 20 + idx * 80;
    const card = dom.el('div', { class: 'cart-card' }, { left: 20, top, width: 460, height: 70 });
    card.append(
      dom.el('h3', { text: title }, { left: 30, top: top + 5, width: 200, height: 24 }),
      dom.el('button', { text: 'Remove' }, { left: 320, top: top + 15, width: 90, height: 30 }),
    );
    list.append(card);
  }
  dom.document.body.append(list);

  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const removes = [...controls].filter((c) => c.kind === 'button' && c.name === 'Remove');
  assert.equal(removes.length, 3);
  assert.deepEqual(
    removes.map((b) => b.of),
    ['Red Cup', 'Blue Slippers', 'Green Tea'],
    'each Remove button must know its exact card title',
  );
  assert.deepEqual(
    removes.map((b) => b.inCard?.title),
    ['Red Cup', 'Blue Slippers', 'Green Tea'],
  );
});

test('richReader choose() suggests nearest dropdown options when exact text is missing', async () => {
  const dom = createDom();
  const sel = dom.el('select', { 'aria-label': 'Doctor', type: 'select-one' }, { left: 20, top: 20, width: 200, height: 30 });
  const opt1 = dom.el('option', { text: 'Doctor Brooks (Cardiology)' }, { left: 20, top: 20, width: 200, height: 20 });
  const opt2 = dom.el('option', { text: 'Doctor Chen (Neurology)' }, { left: 20, top: 40, width: 200, height: 20 });
  opt1.text = 'Doctor Brooks (Cardiology)';
  opt2.text = 'Doctor Chen (Neurology)';
  sel.append(opt1, opt2);
  dom.document.body.append(sel);
  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const dd = [...controls].find((c) => c.kind === 'dropdown');
  const res = await dom.vlive.act({ do: 'type', on: dd.n, text: 'Dr. Brooks', until: Date.now() + 5000 });
  assert.ok(res.refused.includes('It has: Doctor Brooks (Cardiology), Doctor Chen (Neurology)'));
});

test('richReader names canvas & SVG drawings, supports coordinate clicks, and detects canvas pixel changes (plus tainted canvas safety)', async () => {
  const dom = createDom();
  let pixelVal = 10;
  const clicks = [];
  const canvas = dom.el('canvas', { 'aria-label': 'Town Map' }, { left: 50, top: 50, width: 300, height: 200 });
  canvas.width = 300;
  canvas.height = 200;
  canvas.getContext = () => ({
    getImageData: () => ({ data: new Uint8Array(64).fill(pixelVal) }),
  });
  canvas.addEventListener('click', (e) => {
    clicks.push([e.clientX, e.clientY]);
    pixelVal = 200; // simulate repainting the canvas on click
  });

  // Also add a CORS-tainted canvas whose getImageData throws SecurityError!
  const tainted = dom.el('canvas', { 'aria-label': 'Cross-Origin Map' }, { left: 400, top: 50, width: 200, height: 200 });
  tainted.width = 200;
  tainted.height = 200;
  tainted.getContext = () => ({
    getImageData: () => {
      throw new Error('SecurityError: tainted canvas');
    },
  });

  // Also add an SVG drawing with a named shape!
  const svg = dom.el('svg', { 'aria-label': 'Park Layout' }, { left: 50, top: 300, width: 240, height: 140 });
  const circle = dom.el('circle', { 'aria-label': 'Fountain' }, { left: 100, top: 330, width: 40, height: 40 }, { fill: 'rgb(0, 120, 255)' });
  svg.append(circle);

  dom.document.body.append(canvas, tainted, svg);

  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const drawings = controls.filter((c) => c.kind === 'drawing');
  assert.ok(drawings.some((d) => d.name === 'Town Map'), 'canvas emitted as drawing');
  assert.ok(drawings.some((d) => d.name === 'Park Layout'), 'SVG emitted as drawing');
  assert.ok(controls.some((c) => c.name === 'Fountain' && c.n > 0), 'named SVG shape emitted as clickable item');

  // Press coordinate (120, 140) inside the canvas
  const stepRes = await dom.vlive.act({ do: 'click', x: 120, y: 140, until: Date.now() + 5000 });
  assert.equal(stepRes.refused, undefined);
  assert.deepEqual(clicks, [[120, 140]]);

  // Verify canvas pixel diff is reported cleanly (and tainted canvas does not throw)
  const msg = await dom.vlive.result({ ...stepRes, page: performance.timeOrigin, dy: 1 });
  // dy: 0 path (fast-forward steppedAt so quiet() returns immediately without waiting 1s)
  const fastStep = await dom.vlive.act({ do: 'click', x: 125, y: 145, until: Date.now() + 5000 });
  pixelVal = 99;
  // Trigger an input event so quiet() finishes in ~300ms instead of 1000ms
  const resText = await dom.vlive.result({ ...fastStep, page: performance.timeOrigin });
  assert.ok(resText.includes('the drawing looks different there now'), `expected drawing change, got: ${resText}`);
  assert.ok(msg);
});

test('form with input named "children" or "matches" does not break page_reader.js', () => {
  const dom = createDom();
  const form = dom.el('form', {}, { left: 10, top: 10, width: 300, height: 100 });
  const badInput = dom.el('input', { type: 'text', value: 'x' }, { left: 20, top: 20, width: 100, height: 24 });
  form.append(badInput);
  // Shadow form.children and form.matches like real HTMLFormElement does!
  Object.defineProperty(form, 'children', { value: badInput });
  Object.defineProperty(form, 'matches', { value: badInput });
  dom.document.body.append(form);
  assert.doesNotThrow(() => dom.vlive.look(['letters', 'fullText', 'richReader']));
});

test('JobScreen.look() and detach() close replaced GPU ImageBitmaps so off-heap memory never leaks', async () => {
  const closed = [];
  const origTabCall = globalThis.tabCall;
  const origFetch = globalThis.fetch;
  const origBitmap = globalThis.createImageBitmap;
  let seq = 0;
  globalThis.tabCall = async (method) => {
    if (method === 'look') return { picture: 'data:image/png;base64,', scale: 1, part: { x: 0, y: 0, width: 640, height: 480 }, controls: [] };
    return {};
  };
  globalThis.fetch = async () => ({ blob: async () => ({}) });
  globalThis.createImageBitmap = async () => {
    const id = (seq += 1);
    return { id, width: 640, height: 480, close: () => closed.push(id) };
  };
  try {
    const screen = new JobScreen();
    await screen.attach();
    assert.deepEqual(closed, [], 'first bitmap stays live after attach');
    await screen.look();
    assert.deepEqual(closed, [1], 'second look() immediately closes bitmap #1');
    screen.detach();
    assert.deepEqual(closed, [1, 2], 'detach() immediately closes bitmap #2');
  } finally {
    globalThis.tabCall = origTabCall;
    globalThis.fetch = origFetch;
    globalThis.createImageBitmap = origBitmap;
  }
});

test('Website fixes OPINION.md Bug #3: open() initializes windowId & onRemoved, and close() swallows rejected setBadgeText', async () => {
  const origChrome = globalThis.chrome;
  const onRemovedListeners = [];
  const onActivatedListeners = [];
  const ended = [];
  globalThis.chrome = {
    tabs: {
      get: async (id) => ({ id, windowId: 77, url: 'https://example.org/shop', active: true, status: 'complete' }),
      onRemoved: {
        addListener: (fn) => onRemovedListeners.push(fn),
        removeListener: (fn) => onRemovedListeners.splice(onRemovedListeners.indexOf(fn), 1),
      },
      onActivated: {
        addListener: (fn) => onActivatedListeners.push(fn),
        removeListener: (fn) => onActivatedListeners.splice(onActivatedListeners.indexOf(fn), 1),
      },
    },
    runtime: {
      onMessage: { addListener: () => {}, removeListener: () => {} },
    },
    action: {
      setBadgeText: () => Promise.reject(new Error('No tab with id: 5')),
    },
  };
  try {
    const site = new Website(5, (why) => ended.push(why));
    await site.open(['letters']);
    assert.equal(site.windowId, 77, 'windowId initialized in open() before first look()');
    onActivatedListeners[0]({ tabId: 99, windowId: 77 });
    assert.equal(ended[0], 'Another tab is in front now. Press Start to go on.');
    onRemovedListeners[0](5);
    assert.equal(ended[1], 'The tab was closed.');
    await assert.doesNotReject(async () => site.close(), 'close() must never reject when tab is already gone');
    assert.equal(onRemovedListeners.length, 0);
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('withMarks() performs a single full-frame getImageData readback instead of 7*N per-box GPU flushes and skips cells', () => {
  const origDoc = globalThis.document;
  let getImageDataCalls = 0;
  const filledLabels = [];
  const w = 400;
  const h = 300;
  const pixels = new Uint8ClampedArray(w * h * 4).fill(255);
  globalThis.document = {
    createElement: () => ({
      width: 0,
      height: 0,
      getContext: () => ({
        drawImage: () => {},
        measureText: (tag) => ({ width: 8 * tag.length }),
        getImageData: (x, y, rw, rh) => {
          getImageDataCalls += 1;
          assert.deepEqual([x, y, rw, rh], [0, 0, w, h], 'must read full canvas frame in a single call');
          return { data: pixels };
        },
        fillRect: () => {},
        fillText: (tag) => filledLabels.push(tag),
      }),
      toDataURL: () => 'data:image/png;base64,ok',
    }),
  };
  try {
    const controls = [
      ...Array.from({ length: 50 }, (_, i) => ({
        n: i + 1,
        tag: `B${i + 1}`,
        out: '',
        kind: 'button',
        box: [20 + (i % 10) * 35, 20 + Math.floor(i / 10) * 45, 28, 22],
      })),
      { n: 51, tag: 'CELL', out: '', kind: 'cell', box: [10, 10, 40, 20] },
    ];
    const url = withMarks({ width: w, height: h }, controls, 1);
    assert.equal(url, 'data:image/png;base64,ok');
    assert.equal(getImageDataCalls, 1, '50 controls must trigger 1 getImageData readback, never 350');
    assert.equal(filledLabels.length, 50, '50 buttons marked; cell skipped');
    assert.ok(!filledLabels.includes('CELL'));
  } finally {
    globalThis.document = origDoc;
  }
});

test('large-page timing & scale budget: 2,000-element DOM (table + cards + text) completes quickly', () => {
  const dom = createDom();
  // 1. 250-row x 4-column table (~1,250 elements)
  const table = dom.el('table', {}, { left: 10, top: 10, width: 600, height: 5000 });
  const head = dom.el('tr', {}, { left: 10, top: 10, width: 600, height: 24 });
  for (let c = 0; c < 4; c += 1) head.append(dom.el('th', { text: `Col ${c}` }, { left: 10 + c * 150, top: 10, width: 150, height: 24 }));
  table.append(head);
  for (let r = 0; r < 250; r += 1) {
    const top = 34 + r * 20;
    const tr = dom.el('tr', {}, { left: 10, top, width: 600, height: 20 });
    for (let c = 0; c < 4; c += 1) tr.append(dom.el('td', { text: `R${r}C${c}` }, { left: 10 + c * 150, top, width: 150, height: 20 }));
    table.append(tr);
  }
  dom.document.body.append(table);

  // 2. 100 product cards (~400 elements)
  const catalog = dom.el('div', { class: 'catalog' }, { left: 620, top: 10, width: 400, height: 6000 });
  for (let i = 0; i < 100; i += 1) {
    const top = 10 + i * 60;
    const card = dom.el('div', { class: 'product-card' }, { left: 620, top, width: 380, height: 55 });
    card.append(
      dom.el('h4', { text: `Product ${i}` }, { left: 630, top: top + 5, width: 180, height: 20 }),
      dom.el('span', { text: `$${10 + i}` }, { left: 630, top: top + 28, width: 60, height: 18 }),
      dom.el('button', { text: 'Add to cart' }, { left: 820, top: top + 12, width: 100, height: 28 }),
    );
    catalog.append(card);
  }
  dom.document.body.append(catalog);

  // 3. 350 misc div/p blocks (~350 elements, total > 2,000 elements)
  const notes = dom.el('section', {}, { left: 10, top: 5100, width: 600, height: 7000 });
  for (let i = 0; i < 350; i += 1) {
    const wrap = dom.el('div', {}, { left: 10, top: 5100 + i * 20, width: 600, height: 18 });
    wrap.append(dom.el('span', { text: `Note entry ${i}` }, { left: 10, top: 5100 + i * 20, width: 200, height: 18 }));
    notes.append(wrap);
  }
  dom.document.body.append(notes);

  dom.stats.rectCalls = 0;
  dom.stats.styleCalls = 0;
  const t0 = performance.now();
  const res = dom.vlive.look(['letters', 'whole', 'fullText', 'richReader']);
  const elapsedMs = performance.now() - t0;

  assert.ok(res.controls.some((c) => c.kind === 'table'), 'large table detected');
  assert.ok(res.controls.some((c) => c.kind === 'cell'), 'cells emitted');
  assert.ok(
    elapsedMs < 2000 && dom.stats.rectCalls < 5000 && dom.stats.styleCalls < 3000,
    `rectCalls (${dom.stats.rectCalls}) and styleCalls (${dom.stats.styleCalls}) must stay tightly bounded on 2,000-element DOM (elapsed=${elapsedMs.toFixed(1)}ms)`,
  );
});
