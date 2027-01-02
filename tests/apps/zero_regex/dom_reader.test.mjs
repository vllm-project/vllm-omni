// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Zero-regex DOM reader, DOM user actor, and Practice ChromeTab test suite (Territory 1: dom-reader).
// Enforced by `tools/check_zero_regex.mjs` to contain ZERO regex literals and ZERO `RegExp` constructors.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import path from 'node:path';
import { test } from 'node:test';
import { fileURLToPath } from 'node:url';
import vm from 'node:vm';

import { ChromeTab } from '../../../apps/vlive/web/tasks/practice/chrome_tab.mjs';
import { deterministicDoneCheck, missingRequestedValues } from '../../../apps/vlive/web/tasks/job/done_check.mjs';
import { factsOf, wholePage } from '../../../apps/vlive/web/tasks/job/facts/index.mjs';
import { addressOf, wrongMail } from '../../../apps/vlive/web/tasks/job/facts/mail.mjs';
import { Website } from '../../../apps/vlive/web/tasks/job/website.mjs';
import { scanJsSource } from '../../../tools/check_zero_regex.mjs';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(HERE, '../../..');
const READER_REL = 'apps/vlive/web/page_reader.js';
const USER_REL = 'apps/vlive/web/page_user.js';
const TAB_REL = 'apps/vlive/web/tasks/practice/chrome_tab.mjs';
const SELF_REL = 'tests/apps/zero_regex/dom_reader.test.mjs';

const READER_SRC = readFileSync(path.join(ROOT, READER_REL), 'utf8');
const USER_SRC = readFileSync(path.join(ROOT, USER_REL), 'utf8');
const TAB_SRC = readFileSync(path.join(ROOT, TAB_REL), 'utf8');

function hasTopLevelModuleSyntax(src) {
  for (const rawLine of src.split('\n')) {
    const line = rawLine.trimStart();
    if (line.startsWith('import ') || line.startsWith('import{') || line.startsWith('export ')) return true;
  }
  return false;
}

// Zero-regex mock DOM harness for executing classic IIFE content scripts `page_reader.js` and `page_user.js` in Node `vm`.
function createZeroRegexDom({ width = 1280, height = 800 } = {}) {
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
      for (let cur = this; cur; cur = cur.parentElement) {
        if (cur === doc.documentElement || cur === doc.body) return true;
      }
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

  function splitTopLevelCommas(selector) {
    const parts = [];
    let depth = 0;
    let cur = '';
    for (const ch of selector) {
      if (ch === '(' || ch === '[') depth += 1;
      else if (ch === ')' || ch === ']') depth -= 1;
      if (ch === ',' && depth === 0) {
        parts.push(cur.trim());
        cur = '';
      } else {
        cur += ch;
      }
    }
    if (cur.trim()) parts.push(cur.trim());
    return parts;
  }

  function isIdentChar(ch) {
    return (ch >= 'a' && ch <= 'z') || (ch >= 'A' && ch <= 'Z') || (ch >= '0' && ch <= '9') || ch === '-' || ch === '_';
  }

  function matchSimpleToken(el, sel) {
    let s = sel.trim();
    if (!s) return false;
    if (s === '*') return true;
    if (s === ':disabled') return Boolean(el.disabled);
    if (s.startsWith(':scope > ')) {
      return Boolean(el.parentElement) && matchCompound(el, s.slice(9));
    }
    if (s.startsWith(':is(') && s.endsWith(')')) {
      return splitTopLevelCommas(s.slice(4, -1)).some((inner) => matchCompound(el, inner));
    }
    const notIdx = s.indexOf(':not(');
    if (notIdx !== -1 && s.endsWith(')')) {
      const base = s.slice(0, notIdx).trim();
      const excluded = splitTopLevelCommas(s.slice(notIdx + 5, -1));
      return (!base || matchSimpleToken(el, base)) && !excluded.some((ex) => matchCompound(el, ex));
    }
    let i = 0;
    if (i < s.length && isIdentChar(s[i])) {
      let end = i;
      while (end < s.length && isIdentChar(s[end])) end += 1;
      if (el.tagName !== s.slice(i, end).toUpperCase()) return false;
      i = end;
    }
    while (i < s.length) {
      if (s[i] === '.') {
        i += 1;
        let end = i;
        while (end < s.length && isIdentChar(s[end])) end += 1;
        if (!el.classList.contains(s.slice(i, end))) return false;
        i = end;
      } else if (s[i] === '[') {
        const close = s.indexOf(']', i + 1);
        if (close === -1) return false;
        const body = s.slice(i + 1, close);
        const eq = body.indexOf('=');
        if (eq === -1) {
          if (el.getAttribute(body.trim()) === null) return false;
        } else {
          const prefixOp = body[eq - 1] === '^';
          const attr = body.slice(0, prefixOp ? eq - 1 : eq).trim();
          let val = body.slice(eq + 1).trim();
          if ((val.startsWith('"') && val.endsWith('"')) || (val.startsWith("'") && val.endsWith("'"))) {
            val = val.slice(1, -1);
          }
          const actual = el.getAttribute(attr);
          if (prefixOp ? !String(actual ?? '').startsWith(val) : String(actual) !== val) return false;
        }
        i = close + 1;
      } else {
        return false;
      }
    }
    return true;
  }

  function splitDescendantParts(sel) {
    const out = [];
    let depth = 0;
    let cur = '';
    for (const ch of sel.trim()) {
      if (ch === '(' || ch === '[') depth += 1;
      else if (ch === ')' || ch === ']') depth -= 1;
      if (ch === ' ' && depth === 0) {
        if (cur && cur !== '>') out.push(cur);
        cur = '';
      } else {
        cur += ch;
      }
    }
    if (cur && cur !== '>') out.push(cur);
    return out;
  }

  function matchCompound(el, sel) {
    const trimmed = sel.trim();
    if (!trimmed) return false;
    if (trimmed.startsWith(':scope > ')) return matchSimpleToken(el, trimmed);
    const parts = splitDescendantParts(trimmed);
    if (parts.length <= 1) return matchSimpleToken(el, trimmed);
    if (!matchSimpleToken(el, parts.at(-1))) return false;
    let ancestor = el.parentElement;
    for (let idx = parts.length - 2; idx >= 0; idx -= 1) {
      while (ancestor && !matchSimpleToken(ancestor, parts[idx])) ancestor = ancestor.parentElement;
      if (!ancestor) return false;
      ancestor = ancestor.parentElement;
    }
    return true;
  }

  function matchSelector(el, selector) {
    if (!el || el.nodeType !== 1) return false;
    return splitTopLevelCommas(selector).some((part) => matchCompound(el, part));
  }

  class MockClassList {
    constructor(owner) {
      this._owner = owner;
    }
    _tokens() {
      return String(this._owner.className ?? '')
        .split(' ')
        .map((t) => t.trim())
        .filter(Boolean);
    }
    contains(tok) {
      return this._tokens().includes(tok);
    }
    *[Symbol.iterator]() {
      yield* this._tokens();
    }
  }

  class MockElement extends MockNode {
    constructor(tag, attrs = {}, rect = { left: 10, top: 10, width: 100, height: 30 }, style = {}) {
      super(1);
      this.tagName = String(tag).toUpperCase();
      this.localName = String(tag).toLowerCase();
      this._attrs = new Map();
      this._listeners = new Map();
      this._rect = { ...rect, right: rect.left + rect.width, bottom: rect.top + rect.height };
      this._style = {
        display: 'block',
        overflowX: 'visible',
        overflowY: 'visible',
        cursor: 'auto',
        pointerEvents: 'auto',
        position: 'static',
        fontFamily: 'sans-serif',
        backgroundColor: 'rgba(0, 0, 0, 0)',
        fill: 'none',
        ...style,
      };
      this.className = '';
      this.classList = new MockClassList(this);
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
      this.selectionStart = 0;
      this.selectionEnd = 0;
      for (const [k, v] of Object.entries(attrs)) {
        if (k === 'class') this.className = String(v);
        else if (k === 'text') this.append(new MockText(v));
        else if (k === 'value') this.value = String(v);
        else if (k === 'type') this.type = String(v);
        else if (k === 'checked') this.checked = Boolean(v);
        else if (k === 'selected') this.selected = Boolean(v);
        else if (k === 'disabled') this.disabled = Boolean(v);
        else if (k === 'readOnly') this.readOnly = Boolean(v);
        else if (k === 'scope') {
          this.scope = String(v);
          this._attrs.set('scope', String(v));
        } else if (k.startsWith('data-')) {
          this.dataset[k.slice(5)] = String(v);
          this._attrs.set(k, String(v));
        } else {
          this._attrs.set(k, String(v));
          if (k === 'id') this.id = String(v);
          if (k === 'name') this.name = String(v);
          if (k === 'placeholder') this.placeholder = String(v);
          if (k === 'aria-label') this.ariaLabel = String(v);
          if (k === 'aria-selected') this.ariaSelected = String(v);
          if (k === 'aria-pressed') this.ariaPressed = String(v);
          if (k === 'aria-current') this.ariaCurrent = String(v);
          if (k === 'aria-expanded') this.ariaExpanded = String(v);
          if (k === 'aria-haspopup') this.ariaHasPopup = String(v);
          if (k === 'aria-disabled') this.ariaDisabled = String(v);
          if (k === 'href') {
            const raw = String(v);
            this._attrs.set('href', raw);
            if (raw.startsWith('mailto:') || raw.startsWith('javascript:')) {
              this.href = raw;
              this.protocol = raw.slice(0, raw.indexOf(':') + 1);
              this.origin = 'null';
              this.pathname = '';
              this.search = '';
            } else {
              try {
                const u = new URL(raw, 'http://localhost:9/');
                this.href = u.href;
                this.protocol = u.protocol;
                this.origin = u.origin;
                this.pathname = u.pathname;
                this.search = u.search;
              } catch {
                this.href = raw;
                this.protocol = '';
                this.origin = 'null';
                this.pathname = '';
                this.search = '';
              }
            }
          }
        }
      }
      if (this.tagName === 'INPUT' && !this.type) this.type = 'text';
      if (this.tagName === 'SELECT' && !this.type) this.type = 'select-one';
    }
    get form() {
      return this.closest('form');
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
      if (name === 'class') return this.className || null;
      if (name === 'type') return this.type ?? null;
      return this._attrs.has(name) ? this._attrs.get(name) : null;
    }
    setAttribute(name, val) {
      if (name === 'class') this.className = String(val);
      else this._attrs.set(name, String(val));
    }
    matches(sel) {
      return matchSelector(this, sel);
    }
    closest(sel) {
      for (let cur = this; cur; cur = cur.parentElement) {
        if (matchSelector(cur, sel)) return cur;
      }
      return null;
    }
    contains(other) {
      for (let cur = other; cur; cur = cur.parentElement) {
        if (cur === this) return true;
      }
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
      return this._style.display !== 'none' && this._style.visibility !== 'hidden';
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
    constructor(attrs = {}, rect, style) {
      super('form', attrs, rect, style);
      this.method = String(attrs.method ?? 'get').toLowerCase();
    }
    get elements() {
      return this.querySelectorAll('input, button, select, textarea');
    }
    requestSubmit() {
      this.submitted = (this.submitted ?? 0) + 1;
    }
  }

  class MockSvgElement extends MockElement {}

  const doc = {
    title: 'Zero-Regex DOM Suite',
    readyState: 'complete',
    activeElement: null,
    documentElement: null,
    body: null,
    scrollingElement: null,
    hasFocus: () => true,
    execCommand: (cmd, _ui, val) => {
      const active = doc.activeElement;
      if (!active || !('value' in active)) return false;
      if (cmd === 'selectAll') active.select();
      else if (cmd === 'insertText') {
        const cur = String(active.value ?? '');
        active.value = cur.slice(0, active.selectionStart) + String(val ?? '') + cur.slice(active.selectionEnd);
        active.selectionStart = active.selectionEnd = active.value.length;
      } else if (cmd === 'delete') {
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

  function makeEl(tag, attrs = {}, rect, style) {
    const lower = String(tag).toLowerCase();
    if (lower === 'form') return new MockFormElement(attrs, rect, style);
    if (['svg', 'rect', 'circle', 'ellipse', 'path', 'polygon', 'g', 'text'].includes(lower)) {
      return new MockSvgElement(tag, attrs, rect, style);
    }
    return new MockElement(tag, attrs, rect, style);
  }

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
    HTMLSelectElement: MockElement,
    HTMLInputElement: MockElement,
    HTMLFormElement: MockFormElement,
    HTMLAnchorElement: MockElement,
    SVGElement: MockSvgElement,
    Event: MockEvent,
    MouseEvent: MockEvent,
    PointerEvent: MockEvent,
    KeyboardEvent: MockEvent,
    FocusEvent: MockEvent,
    InputEvent: MockEvent,
    MutationObserver: class {
      observe() {}
      disconnect() {}
      takeRecords() {
        return [];
      }
    },
    getSelection: () => ({
      isCollapsed: true,
      toString: () => '',
      modify: (_alter, _dir, _gran) => {
        const active = doc.activeElement;
        if (active && 'value' in active && _alter === 'extend' && _dir === 'backward') {
          active.selectionStart = Math.max(0, active.selectionStart - 1);
        }
      },
    }),
    addEventListener: () => {},
    removeEventListener: () => {},
    location: {
      href: 'http://localhost:9/',
      host: 'localhost:9',
      origin: 'http://localhost:9',
      pathname: '/',
      hash: '',
      assign: () => {},
    },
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

test('Territory 1 zero-regex AST gate: 0 regex sites across page_reader.js, page_user.js, chrome_tab.mjs, and dom_reader.test.mjs', () => {
  const selfSrc = readFileSync(path.join(ROOT, SELF_REL), 'utf8');
  for (const [rel, src] of [
    [READER_REL, READER_SRC],
    [USER_REL, USER_SRC],
    [TAB_REL, TAB_SRC],
    [SELF_REL, selfSrc],
  ]) {
    const res = scanJsSource(src, rel);
    assert.equal(res.sites.length, 0, `${rel} must have 0 regex sites, found ${JSON.stringify(res.sites)}`);
  }

  assert.doesNotThrow(() => new vm.Script(READER_SRC));
  assert.doesNotThrow(() => new vm.Script(USER_SRC));
  assert.equal(hasTopLevelModuleSyntax(READER_SRC), false, 'page_reader.js must stay a classic content script without ES imports');
  assert.equal(hasTopLevelModuleSyntax(USER_SRC), false, 'page_user.js must stay a classic content script without ES imports');
  assert.equal(TAB_SRC.split('\n').length <= 450, true, 'chrome_tab.mjs must remain <= 450 lines');
  assert.equal(READER_SRC.includes('  function chosenFrom(things) {'), true, 'chosenFrom signature line preserved');
});

test('W3C CSS/ARIA/DOM enums, PUA glyph cleaning, classList state tokens, and background-image asset labels work without regex', () => {
  const dom = createZeroRegexDom();
  const iconBtn = dom.el('button', { id: 'pua-btn' }, { left: 20, top: 20, width: 120, height: 32 });
  iconBtn.append(
    dom.el('i', { text: '\ue8b6' }, { left: 22, top: 24, width: 16, height: 16 }, { fontFamily: 'Material Symbols Outlined' }),
    '  \u200bSearch\u2060  \ue001 ',
  );
  const ariaCurrentTab = dom.el('button', { role: 'tab', 'aria-current': 'page', text: 'Overview' }, { left: 160, top: 20, width: 100, height: 32 });
  const chosenTab = dom.el('button', { role: 'tab', class: 'nav-tab is-selected', text: 'Billing' }, { left: 280, top: 20, width: 100, height: 32 });
  const negatedTab = dom.el('button', { role: 'tab', class: 'nav-tab un-selected not_active', text: 'History' }, { left: 400, top: 20, width: 100, height: 32 });
  const plane = dom.el(
    'div',
    { 'aria-label': 'Interactive Blueprint' },
    { left: 20, top: 80, width: 220, height: 140 },
    { cursor: 'url("/hand.cur"), grab' },
  );
  const board = dom.el('div', {}, { left: 280, top: 80, width: 240, height: 120 });
  for (let idx = 0; idx < 6; idx += 1) {
    const col = idx % 3;
    const row = Math.floor(idx / 3);
    const tile = dom.el(
      'button',
      { 'aria-label': '' },
      { left: 285 + col * 60, top: 85 + row * 50, width: 48, height: 42 },
      {
        backgroundColor: idx === 0 ? 'rgb(20, 120, 220)' : 'rgba(0, 0, 0, 0)',
        backgroundImage: idx === 0 ? 'url("https://cdn.test/icons/knight-white_24.svg?v=3#top")' : 'none',
      },
    );
    board.append(tile);
  }
  dom.document.body.append(iconBtn, ariaCurrentTab, chosenTab, negatedTab, plane, board);

  const { controls } = dom.vlive.look(['letters', 'richReader']);
  assert.equal(controls.find((c) => c.name === 'Search')?.kind, 'button');
  assert.equal(controls.find((c) => c.name === 'Overview')?.now, 'marked');
  assert.equal(controls.find((c) => c.name === 'Billing')?.now, 'marked');
  assert.equal(controls.find((c) => c.name === 'History')?.now, '');
  assert.equal(controls.some((c) => c.kind === 'drawing' && c.name === 'Interactive Blueprint'), true);
  const firstTile = controls.find((c) => c.seat?.row === '1' && c.seat?.column === '1');
  assert.equal(firstTile?.sign, 'knight white');
  assert.equal(firstTile?.colour, 'rgb(20, 120, 220)');
});

test('Table <th scope> & Intl.DateTimeFormat calendar week detection and multilingual card titles work across scripts', () => {
  const dom = createZeroRegexDom();

  // 1. Japanese calendar week grid (月..日 resolved dynamically via Intl.DateTimeFormat, zero hardcoded weekday lists)
  const calTable = dom.el('table', {}, { left: 20, top: 20, width: 490, height: 120 });
  const calHead = dom.el('tr', {}, { left: 20, top: 20, width: 490, height: 28 });
  const jaDays = ['月', '火', '水', '木', '金', '土', '日'];
  for (let i = 0; i < 7; i += 1) {
    calHead.append(dom.el('th', { scope: 'col', text: jaDays[i] }, { left: 20 + i * 70, top: 20, width: 68, height: 28 }));
  }
  const calRow = dom.el('tr', {}, { left: 20, top: 50, width: 490, height: 28 });
  for (let i = 0; i < 7; i += 1) {
    calRow.append(dom.el('td', { text: String(10 + i) }, { left: 20 + i * 70, top: 50, width: 68, height: 28 }));
  }
  calTable.append(calHead, calRow);

  // 2. Multilingual product cards (Japanese, Arabic, Devanagari) where numeric price precedes non-heading title span
  const shelf = dom.el('div', { class: 'shelf' }, { left: 20, top: 170, width: 600, height: 260 });
  const items = [
    ['¥1,200', '抹茶ラテ', '追加'],
    ['45', 'قهوة عربية', 'إضافة'],
    ['180', 'मसाला चाय', 'जोड़ें'],
  ];
  for (let i = 0; i < items.length; i += 1) {
    const [price, title, action] = items[i];
    const top = 175 + i * 75;
    const card = dom.el('div', { class: 'drink-card' }, { left: 25, top, width: 520, height: 66 });
    card.append(
      dom.el('span', { text: price }, { left: 30, top: top + 6, width: 80, height: 20 }),
      dom.el('span', { text: title }, { left: 30, top: top + 30, width: 200, height: 22 }),
      dom.el('button', { text: '＋' }, { left: 380, top: top + 16, width: 44, height: 30 }),
      dom.el('span', { text: action }, { left: 440, top: top + 18, width: 60, height: 24 }),
    );
    shelf.append(card);
  }
  dom.document.body.append(calTable, shelf);

  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const weekGrid = controls.find((c) => c.kind === 'table')?.grid;
  assert.equal(weekGrid?.isWeek, true, 'Japanese weekday header row must be recognized via Intl.DateTimeFormat');

  const plusButtons = [...controls].filter((c) => c.kind === 'button' && c.name === '＋');
  assert.deepEqual(
    plusButtons.map((b) => b.of),
    ['抹茶ラテ', 'قهوة عربية', 'मसाला चाय'],
    'card title attribution must skip pure numeric prices and pick Unicode letter titles across scripts',
  );
});

test('Structural sensitive-field, search-form, URL-route, and aria-controls disclosure guards operate with zero prose regexes', () => {
  const dom = createZeroRegexDom();
  const searchForm = dom.el('form', { role: 'search', method: 'get' }, { left: 20, top: 20, width: 320, height: 40 });
  const qInput = dom.el('input', { type: 'search', name: 'q', 'aria-label': '检索' }, { left: 25, top: 24, width: 200, height: 28 });
  const searchSubmit = dom.el('input', { type: 'submit', value: '検索' }, { left: 235, top: 24, width: 70, height: 28 });
  searchForm.append(qInput, searchSubmit);

  const postForm = dom.el('form', { method: 'post' }, { left: 20, top: 80, width: 320, height: 80 });
  const ccInput = dom.el('input', { type: 'text', autocomplete: 'billing cc-number', 'aria-label': 'Card' }, { left: 25, top: 85, width: 180, height: 28 });
  const postBtn = dom.el('button', { type: 'submit', text: 'Valider' }, { left: 220, top: 85, width: 80, height: 28 });
  postForm.append(ccInput, postBtn);

  const safeLink = dom.el('a', { href: '/docs/overview', text: 'Documentation' }, { left: 20, top: 180, width: 140, height: 26 });
  const logoutLink = dom.el('a', { href: 'https://auth.example.org/account/sign-out', text: 'Continue' }, { left: 180, top: 180, width: 120, height: 26 });
  const mailtoLink = dom.el('a', { href: 'mailto:billing@example.org', text: 'Email billing' }, { left: 180, top: 215, width: 120, height: 26 });
  const drawerPanel = dom.el('div', { id: 'nav-drawer' }, { left: 0, top: 0, width: 0, height: 0 }, { display: 'none' });
  const drawerToggle = dom.el('button', { 'aria-controls': 'nav-drawer', text: '☰' }, { left: 360, top: 20, width: 44, height: 32 });

  dom.document.body.append(searchForm, postForm, safeLink, logoutLink, mailtoLink, drawerPanel, drawerToggle);

  const { controls } = dom.vlive.look(['letters', 'structuredIO']);
  const pageCtrl = controls[0];
  assert.equal(pageCtrl.isClosed, true);
  assert.equal(pageCtrl.now.includes('"☰"'), true, 'aria-controls pointing to hidden drawer marks page isClosed without English menu regex');

  assert.equal(controls.find((c) => c.name === '检索')?.enter, 'shows');
  assert.equal(controls.find((c) => c.name === '検索')?.asks, false);
  assert.equal(controls.find((c) => c.name === 'Card')?.isPersonal, true);
  assert.equal(controls.find((c) => c.name === 'Valider')?.asks, true);
  assert.equal(controls.find((c) => c.name === 'Documentation')?.asks, false);
  assert.equal(controls.find((c) => c.name === 'Continue')?.leaves, true);
  assert.equal(controls.find((c) => c.name === 'Email billing')?.asks, true);
  assert.equal(controls.find((c) => c.name === '☰')?.asks, false);
});

test('page_user.js formats dates & times, ranks multilingual dropdown options via Intl.Segmenter, handles dictate/unsay, and blocks CAPTCHA widgets', async () => {
  const dom = createZeroRegexDom();
  const dateField = dom.el('input', { type: 'date', 'aria-label': 'Arrival', value: '' }, { left: 20, top: 20, width: 160, height: 28 });
  const timeField = dom.el('input', { type: 'time', 'aria-label': 'Slot', value: '' }, { left: 200, top: 20, width: 140, height: 28 });
  const select = dom.el('select', { 'aria-label': 'Department' }, { left: 20, top: 70, width: 220, height: 30 });
  select.append(
    dom.el('option', { text: '小児科外来', selected: true }),
    dom.el('option', { text: '循環器内科' }),
    dom.el('option', { text: '神経内科' }),
  );
  const noteInput = dom.el('input', { type: 'text', 'aria-label': 'Subject', value: '' }, { left: 20, top: 120, width: 240, height: 28 });
  const captchaBox = dom.el('div', { class: 'cf-turnstile', 'data-sitekey': 'site-123' }, { left: 20, top: 170, width: 200, height: 50 });
  const captchaBtn = dom.el('button', { text: 'Verify' }, { left: 30, top: 180, width: 120, height: 30 });
  captchaBox.append(captchaBtn);
  const searchLink = dom.el('a', { href: '/search', text: '🔍' }, { left: 260, top: 175, width: 60, height: 30 });

  dom.document.body.append(dateField, timeField, select, noteInput, captchaBox, searchLink);
  const { controls } = dom.vlive.look(['letters', 'richReader']);
  const byName = (name) => controls.find((c) => c.name === name);

  // Date & time parsing
  assert.equal((await dom.vlive.act({ do: 'type', on: byName('Arrival').n, text: '3/9/2027', until: Date.now() + 5000 })).refused, undefined);
  assert.equal(dateField.value, '2027-03-09');

  assert.equal((await dom.vlive.act({ do: 'type', on: byName('Slot').n, text: '2.45 p.m.', until: Date.now() + 5000 })).refused, undefined);
  assert.equal(timeField.value, '14:45');

  const badTime = await dom.vlive.act({ do: 'type', on: byName('Slot').n, text: '25:99', until: Date.now() + 5000 });
  assert.equal(String(badTime.refused ?? '').includes('09:05 AM'), true);

  // Multilingual nearestOptions via Intl.Segmenter
  const missOpt = await dom.vlive.act({ do: 'type', on: byName('Department').n, text: '循環器', until: Date.now() + 5000 });
  assert.equal(String(missOpt.refused ?? '').includes('It has: 循環器内科'), true);

  // Single-line input line-break collapsing + dictate spacing after opener
  assert.equal((await dom.vlive.act({ do: 'type', on: byName('Subject').n, text: 'Line 1\r\n  Line 2', until: Date.now() + 5000 })).refused, undefined);
  assert.equal(noteInput.value, 'Line 1 Line 2');

  noteInput.value = 'Note (';
  noteInput.selectionStart = noteInput.selectionEnd = noteInput.value.length;
  noteInput.focus();
  assert.equal((await dom.vlive.act({ do: 'dictate', text: ' draft\nready', until: Date.now() + 5000 })).refused, undefined);
  assert.equal(noteInput.value, 'Note (draft ready');
  assert.equal((await dom.vlive.act({ do: 'unsay', until: Date.now() + 5000 })).refused, undefined);

  // Structural CAPTCHA widget block & search-trigger type hint
  const capRes = await dom.vlive.act({ do: 'click', on: byName('Verify').n, until: Date.now() + 5000 });
  assert.equal(String(capRes.refused ?? '').includes('checks whether a person is there'), true);

  const searchTypeRes = await dom.vlive.act({ do: 'type', on: byName('🔍').n, text: 'lamps', until: Date.now() + 5000 });
  assert.equal(String(searchTypeRes.refused ?? '').includes('shows where to type'), true);
});

test('ChromeTab strips URL query and hash parameters without regexes and rejects non-practice origins', async () => {
  const origChrome = globalThis.chrome;
  let currentUrl = 'http://localhost:7870/practice.html?session=42#friday';
  globalThis.chrome = {
    tabs: {
      get: async (id) => ({ id, url: currentUrl, active: true, windowId: 3 }),
      onUpdated: { addListener: () => {}, removeListener: () => {} },
      onActivated: { addListener: () => {}, removeListener: () => {} },
      onRemoved: { addListener: () => {}, removeListener: () => {} },
    },
    runtime: {
      onMessage: { addListener: () => {}, removeListener: () => {} },
    },
    scripting: {
      executeScript: async () => [{ result: [{ name: 'Friday', field: false }, { name: 'Delete', field: false }] }],
    },
    action: {
      setBadgeText: async () => {},
    },
  };
  try {
    const tab = new ChromeTab(11);
    const listed = await tab.controls();
    assert.deepEqual(listed, [
      { name: 'Friday', field: false, harmless: true },
      { name: 'Delete', field: false, harmless: false },
    ]);

    currentUrl = 'http://127.0.0.1:7870/practice.html#top?x=1';
    const listedLocal = await tab.controls();
    assert.equal(listedLocal[0].harmless, true);

    currentUrl = 'https://example.com/practice.html?localhost:7870';
    await assert.rejects(() => tab.controls(), (err) => String(err.message).includes('practice page'));
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('withoutTwins merges only HTTP_PROTOCOLS links and leaves non-HTTP schemes and mapped fragments unmerged', () => {
  const cases = [
    ['https://example.com/item', true, true],
    ['/catalog/item', true, true],
    ['javascript:void(0)', false, false],
    ['data:text/html,hi', false, false],
    ['vbscript:msgbox(1)', false, false],
    ['mailto:a@b.org', false, false],
    ['blob:http://localhost:9/550e8400', false, false],
    ['http://[::1', false, false],
    ['#', true, false],
    ['#details', true, false],
  ];
  for (const [href, mergesUnmapped, mergesMapped] of cases) {
    for (const [fixes, shouldMerge] of [
      [['letters'], mergesUnmapped],
      [['letters', 'richReader'], mergesMapped],
    ]) {
      const dom = createZeroRegexDom();
      const imgLink = dom.el('a', { href }, { left: 20, top: 20, width: 60, height: 60 });
      imgLink.append(dom.el('img', { alt: '' }, { left: 22, top: 22, width: 56, height: 56 }));
      const titleLink = dom.el('a', { href, text: 'Product Title' }, { left: 90, top: 30, width: 140, height: 28 });
      dom.document.body.append(imgLink, titleLink);
      const links = dom.vlive.look(fixes).controls.filter((c) => c.kind === 'link');
      assert.equal(links.length, shouldMerge ? 1 : 2, `href=${href} fixes=${fixes.join(',')} expected ${shouldMerge ? 1 : 2} links`);
      if (shouldMerge) assert.equal(links[0].name, 'Product Title');
    }
  }
});

test('page_reader.js exports structural submit and container metadata (inForm, controlType, formMethod, inNav)', () => {
  const dom = createZeroRegexDom();
  const nav = dom.el('nav', {}, { left: 10, top: 10, width: 700, height: 80 });
  const navForm = dom.el('form', { method: 'post' }, { left: 15, top: 15, width: 420, height: 60 });
  const navInput = dom.el('input', { type: 'text', 'aria-label': 'Draft Subject' }, { left: 20, top: 20, width: 160, height: 28 });
  const navSend = dom.el('button', { text: 'Send' }, { left: 190, top: 20, width: 80, height: 28 });
  const navPreview = dom.el('button', { type: 'button', text: 'Preview' }, { left: 280, top: 20, width: 90, height: 28 });
  navForm.append(navInput, navSend, navPreview);
  const navDocs = dom.el('a', { href: '/docs', text: 'Docs' }, { left: 460, top: 20, width: 80, height: 28 });
  nav.append(navForm, navDocs);

  const searchForm = dom.el('form', { role: 'search', method: 'get' }, { left: 10, top: 110, width: 320, height: 50 });
  const searchBox = dom.el('input', { type: 'search', name: 'q', 'aria-label': 'Query' }, { left: 15, top: 115, width: 180, height: 28 });
  const postOverrideBtn = dom.el('button', { formmethod: 'post', text: 'OverrideGo' }, { left: 205, top: 115, width: 100, height: 28 });
  searchForm.append(searchBox, postOverrideBtn);

  const standaloneMenu = dom.el('button', { 'aria-expanded': 'false', text: 'Menu' }, { left: 360, top: 115, width: 80, height: 28 });
  dom.document.body.append(nav, searchForm, standaloneMenu);

  const { controls } = dom.vlive.look(['letters']);
  const byName = (n) => controls.find((c) => c.name === n);

  assert.deepEqual(
    [byName('Send').inForm, byName('Send').controlType, byName('Send').formMethod, byName('Send').inNav],
    [true, 'submit', 'post', true],
  );
  assert.deepEqual(
    [byName('Preview').inForm, byName('Preview').controlType, byName('Preview').formMethod, byName('Preview').inNav],
    [true, 'button', 'post', true],
  );
  assert.deepEqual(
    [byName('Draft Subject').inForm, byName('Draft Subject').controlType, byName('Draft Subject').formMethod, byName('Draft Subject').inNav],
    [true, 'text', 'post', true],
  );
  assert.deepEqual(
    [byName('Docs').inForm, byName('Docs').controlType, byName('Docs').formMethod, byName('Docs').inNav],
    [false, '', '', true],
  );
  assert.deepEqual(
    [byName('OverrideGo').inForm, byName('OverrideGo').controlType, byName('OverrideGo').formMethod, byName('OverrideGo').inNav],
    [true, 'submit', 'post', false],
  );
  assert.deepEqual(
    [byName('Menu').inForm, byName('Menu').controlType, byName('Menu').formMethod, byName('Menu').inNav],
    [false, 'button', '', false],
  );
});

test('page_user.js respects keydown defaultPrevented on Ctrl+A/Meta+A and resolves live-geometry toOn drags', async () => {
  const dom = createZeroRegexDom({ width: 640, height: 480 });
  const editor = dom.el('input', { type: 'text', 'aria-label': 'Editor', value: 'hello world' }, { left: 20, top: 20, width: 200, height: 28 });
  let preventSelectAll = true;
  editor.addEventListener('keydown', (e) => {
    if (preventSelectAll && (e.ctrlKey || e.metaKey) && e.key === 'a') e.preventDefault();
  });

  const card = dom.el('div', { role: 'button', 'aria-label': 'Card', text: 'Card', draggable: 'true' }, { left: 40, top: 100, width: 100, height: 40 });
  const archive = dom.el('div', { role: 'button', 'aria-label': 'Archive', text: 'Archive', draggable: 'true' }, { left: 210, top: 100, width: 100, height: 40 });
  const review = dom.el('div', { role: 'button', 'aria-label': 'Review', text: 'Review', draggable: 'true' }, { left: 380, top: 100, width: 100, height: 40 });
  const drops = [];
  archive.addEventListener('drop', () => drops.push('Archive'));
  review.addEventListener('drop', () => drops.push('Review'));
  dom.document.body.append(editor, card, archive, review);

  editor.focus();
  editor.setSelectionRange(0, 0);
  const { controls } = dom.vlive.look(['letters', 'structuredIO', 'dragZoom']);
  const cancelledDid = await dom.vlive.act({ do: 'key', key: 'Ctrl+a', until: Date.now() + 5000 });
  const cancelledProse = await dom.vlive.result(cancelledDid);
  assert.equal(editor.selectionStart, 0);
  assert.equal(editor.selectionEnd, 0);
  assert.equal(cancelledProse, 'nothing changed');
  assert.equal(dom.vlive.outcome().status, 'noop');
  assert.equal(dom.vlive.outcome().code, 'NO_CHANGE');

  preventSelectAll = false;
  const allowedDid = await dom.vlive.act({ do: 'key', key: 'Ctrl+a', until: Date.now() + 5000 });
  await dom.vlive.result(allowedDid);
  assert.equal(editor.selectionEnd, 'hello world'.length);
  assert.equal(dom.vlive.outcome().code, 'MODIFIER_SELECT_ALL');

  // Named drag after layout shift: Archive and Review swap boxes while step.to holds stale [260, 120]
  const cardCtrl = controls.find((c) => c.name === 'Card');
  const archiveCtrl = controls.find((c) => c.name === 'Archive');
  [archive._rect, review._rect] = [review._rect, archive._rect];
  const shiftedRes = await dom.vlive.act({
    do: 'drag',
    on: cardCtrl.n,
    toOn: archiveCtrl.n,
    to: [260, 120],
    until: Date.now() + 5000,
  });
  assert.equal(shiftedRes.refused, undefined);
  assert.deepEqual(drops, ['Archive'], 'named drag must follow live Archive geometry, never stale coordinates');

  // Occluded destination -> UNREACHABLE
  drops.length = 0;
  const shield = dom.el('div', { id: 'shield' }, { ...archive._rect });
  dom.document.body.append(shield);
  const occludedRes = await dom.vlive.act({
    do: 'drag',
    on: cardCtrl.n,
    toOn: archiveCtrl.n,
    to: [430, 120],
    until: Date.now() + 5000,
  });
  assert.equal(occludedRes.refused, 'nothing was done: drag destination is not reachable');
  assert.equal(occludedRes.code, 'UNREACHABLE');
  assert.equal(dom.vlive.outcome().code, 'UNREACHABLE');
  assert.deepEqual(drops, []);

  // Off-screen destination -> UNREACHABLE
  shield._style.display = 'none';
  archive._rect = { left: 900, top: 100, width: 100, height: 40, right: 1000, bottom: 140 };
  const offscreenRes = await dom.vlive.act({
    do: 'drag',
    on: cardCtrl.n,
    toOn: archiveCtrl.n,
    to: [430, 120],
    until: Date.now() + 5000,
  });
  assert.equal(offscreenRes.refused, 'nothing was done: drag destination is not reachable');
  assert.equal(offscreenRes.code, 'UNREACHABLE');
});

test('Website.act switch-safe driverReceipt reports submitCancelled, invalidCount, and formSubmitted while keeping outcome undefined when -structuredIO', async () => {
  const dom = createZeroRegexDom();
  const form = dom.el('form', { method: 'post' }, { left: 20, top: 20, width: 320, height: 140 });
  const nameInput = dom.el('input', { type: 'text', name: 'name', 'aria-label': 'Name', value: 'Ada' }, { left: 30, top: 30, width: 180, height: 28 });
  const sendBtn = dom.el('button', { type: 'submit', text: 'Send request' }, { left: 30, top: 80, width: 120, height: 32 });
  const news = dom.el('div', { id: 'news', text: 'Ready' }, { left: 20, top: 180, width: 280, height: 30 });
  form.append(nameInput, sendBtn);
  dom.document.body.append(form, news);

  let mode = 'cancelled';
  sendBtn.addEventListener('click', (ev) => {
    if (mode === 'button-cancelled') {
      ev.preventDefault();
      news.textContent = 'Something else changed';
      return;
    }
    if (mode === 'validation') {
      nameInput.setAttribute('aria-invalid', 'true');
      nameInput.dispatchEvent(new dom.Event('invalid', { bubbles: false, cancelable: true }));
      return;
    }
    const subEv = new dom.Event('submit', { bubbles: true, cancelable: true });
    if (mode === 'cancelled') {
      subEv.preventDefault();
      news.textContent = 'No se pudo enviar';
    }
    form.dispatchEvent(subEv);
  });

  const origChrome = globalThis.chrome;
  const noopEv = { addListener: () => {}, removeListener: () => {} };
  globalThis.chrome = {
    tabs: { get: async (id) => ({ id, windowId: 1, url: 'http://localhost:9/', active: true, status: 'complete' }), onActivated: noopEv, onRemoved: noopEv },
    runtime: { onMessage: noopEv },
    action: { setBadgeText: async () => {} },
    scripting: { executeScript: async ({ func, args = [] }) => (!func ? [{}] : [{ result: await vm.runInContext(`(${func.toString()})`, dom)(...args) }]) },
  };
  try {
    const site = new Website(9, () => {});
    await site.open(['letters']);
    const sendN = dom.vlive.look(['letters']).controls.find((c) => c.name === 'Send request').n;

    // 1. Submit event preventDefault() + unrelated DOM change -> outcome undefined, driverReceipt.submitCancelled === true, changed === false
    mode = 'cancelled';
    const res1 = await site.act({ do: 'click', on: sendN });
    assert.equal(res1.outcome, undefined, '-structuredIO must leave res.outcome === undefined');
    assert.equal(res1.driverReceipt?.submitCancelled, true);
    assert.equal(res1.driverReceipt?.formSubmitted, false);
    assert.equal(res1.driverReceipt?.changed, false);
    assert.equal(res1.driverReceipt?.targetChanged, false);

    // 2. Button click preventDefault() + unrelated DOM change -> submitCancelled === true
    mode = 'button-cancelled';
    dom.vlive.look(['letters']);
    const res2 = await site.act({ do: 'click', on: sendN });
    assert.equal(res2.outcome, undefined);
    assert.equal(res2.driverReceipt?.submitCancelled, true);
    assert.equal(res2.driverReceipt?.formSubmitted, false);
    assert.equal(res2.driverReceipt?.changed, false);

    // 3. Validation failure (invalid event / aria-invalid="true") -> invalidCount >= 1, code === 'VALIDATION_ERROR'
    mode = 'validation';
    dom.vlive.look(['letters']);
    const res3 = await site.act({ do: 'click', on: sendN });
    assert.equal(res3.outcome, undefined);
    assert.equal(res3.driverReceipt?.invalidCount >= 1, true);
    assert.equal(res3.driverReceipt?.code, 'VALIDATION_ERROR');
    assert.equal(res3.driverReceipt?.formSubmitted, false);
    assert.equal(res3.driverReceipt?.changed, false);

    // 4. Real native uncancelled form submit (even on HTTP 204 with zero DOM mutation) -> formSubmitted === true, status === 'ok'
    nameInput._attrs.delete('aria-invalid');
    mode = 'native';
    dom.vlive.look(['letters']);
    const res4 = await site.act({ do: 'click', on: sendN });
    assert.equal(res4.outcome, undefined);
    assert.equal(res4.driverReceipt?.formSubmitted, true);
    assert.equal(res4.driverReceipt?.submitCancelled, false);
    assert.equal(res4.driverReceipt?.status, 'ok');
    assert.equal(res4.driverReceipt?.changed, true);
    assert.equal(res4.driverReceipt?.targetChanged, true);
  } finally {
    globalThis.chrome = origChrome;
  }
});

test('facts visibility (!out), ISO YYYY-MM-DD dates, and done_check stopwords, unit numbers, negative choices, and structured revisions', () => {
  const dom = createZeroRegexDom();
  let top = 0;
  const add = (tag, attrs, extra = {}) => {
    const el = dom.el(tag, { ...attrs, ...extra }, { left: 30, top: (top += 38), width: 180, height: 28 });
    dom.document.body.append(el);
    return el;
  };
  add('input', { type: 'checkbox', 'aria-label': 'Gift wrap' }, { checked: true });
  add('input', { type: 'checkbox', 'aria-label': 'Insurance' }, { checked: false });
  add('button', { text: 'Submit' });
  const rating = add('select', { 'aria-label': 'Rating' });
  rating.append(dom.el('option', { text: 'Any', selected: true }), dom.el('option', { text: '4.5+' }));
  add('input', { type: 'date', 'aria-label': 'Arrival', value: '2026-07-08' });
  add('input', { type: 'email', 'aria-label': 'To:', value: 'Ben' });
  add('div', { role: 'option', text: 'Green', 'aria-selected': 'true' });
  add('input', { type: 'number', 'aria-label': 'Max price', value: '60.5' });

  const controls = dom.vlive.look(['letters']).controls;
  assert.equal(wholePage(controls).length, 9, 'out === "" controls from page_reader.js must all be visible in wholePage');
  assert.deepEqual(addressOf({ controls, past: [], press: 'Send' }), { name: 'To:', whom: 'Ben' });
  assert.equal(
    wrongMail({ job: 'Forward the email from Ben to Ann.', controls, past: [], press: 'Send', entries: new Set(['Ben Hi']) }).length,
    1,
    'self-forward warning restored when out === ""',
  );

  // ISO YYYY-MM-DD dates alongside MM/DD/YYYY
  const arrival = controls.find((c) => c.name === 'Arrival');
  assert.deepEqual(factsOf({ job: 'Book 07/09/2026', controls: [arrival] }).map((f) => f.differs), [true]);
  assert.deepEqual(
    factsOf({ job: 'Book 07/09/2026', controls: [{ ...arrival, value: '2026-07-09', now: '2026-07-09' }] }).map((f) => f.differs),
    [false],
  );

  // Short stopword exclusion ("To Max price 60" binds to Max price #8, never "To" #6) & structured Rating constraint ("4.5+")
  assert.equal(missingRequestedValues('To Max price 60', controls)?.key, 'val:8:60');
  assert.equal(
    missingRequestedValues('', [controls.find((c) => c.name === 'Rating')], [{ operator: 'eq', field: 'Rating', value: 4.5, negated: false }])?.key,
    'val:4:4.5',
  );

  // Negative checkbox mismatch warning
  const giftCtrl = controls.find((c) => c.name === 'Gift wrap');
  const uncheckGift = { operator: 'selected', field: 'Gift wrap', value: false, negated: false };
  assert.equal(missingRequestedValues('', [giftCtrl], [uncheckGift])?.key, 'opt:1:gift wrap');

  // Exact eq vs contains on structured constraints
  const toCtrl = controls.find((c) => c.name === 'To:');
  assert.equal(
    missingRequestedValues('', [{ ...toCtrl, value: 'Ann Marie', now: 'Ann Marie' }], [{ operator: 'eq', field: 'To:', value: 'Ann', negated: false }])?.key,
    'val:6:Ann',
  );
  assert.equal(
    missingRequestedValues('', [{ ...toCtrl, value: 'Ana+test@example.org', now: 'Ana+test@example.org' }], [{ operator: 'eq', field: 'To:', value: 'Ana.test@example.org', negated: false }])?.key,
    'val:6:Ana.test@example.org',
  );

  // Latest structured constraint authoritative across multilingual self-corrections + separate warnedConstraints tracking
  const volCtrl = { n: 1, tag: 'A', id: 101, kind: 'slider', name: 'Volume', value: '6', now: '6' };
  const c4 = { id: 'c_1', field: 'Volume', operator: 'eq', value: 4, negated: false };
  const c6 = { id: 'c_2', field: 'Volume', operator: 'eq', value: 6, negated: false };
  for (const q of ['Set volume to 4, actually 6', 'Set volume to 4, en realidad 6', 'Set volume to 4, en fait 6', 'Set volume to 4, 改成6']) {
    assert.equal(missingRequestedValues(q, [volCtrl], [c6]), null, q);
    assert.equal(missingRequestedValues(q, [volCtrl], [c4, c6]), null, `${q} with revision chain`);
  }
  const unsatJob = { typed: 'Set volume to 6', turnIntent: { constraints: [c6] }, past: [] };
  const wrongVol = { ...volCtrl, value: '4', now: '4' };
  const hit1 = deterministicDoneCheck(unsatJob, [wrongVol], unsatJob.past, []);
  assert.equal(hit1?.key, 'val:1:6');
  assert.deepEqual(unsatJob.warnedConstraints, ['val:1:6']);
  assert.equal(deterministicDoneCheck(unsatJob, [wrongVol], unsatJob.past, unsatJob.warnedConstraints), null);
  assert.equal(missingRequestedValues(unsatJob, [wrongVol])?.key, 'val:1:6', 'suppression in warnedConstraints never marks unsatisfied value satisfied');
});
