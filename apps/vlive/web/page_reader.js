// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Reads an ordinary web page as the list that a browser job needs (job.mjs says what a thing on it looks like), and tells in
// words what a step has changed. It runs inside the page, but in the world of its own that Chrome gives an extension, so the
// scripts of the page can't reach it. It only reads: nothing is ever written into the page here. page_user.js does the steps.
//
//   look(fixes)           { width, height, controls }
//   thing(n)              the element with that number in the last list
//   isAsListed(thing)     whether a press on it still is what it was when the list was made, and
//   isCursorThere()       whether the cursor still is where it was then
//   before()              remembers what the page is like now
//   result(step)          waits until the page is quiet and says what a step has changed: `page` is the page it was done on,
//                         `on` the id of the thing it went to, `dy` how far it has scrolled, `isSearch` whether it typed a search
//
// Beside what job.mjs asks for, a thing has its `box` in the window.
globalThis.vlive ??= (() => {
  const MOST_SEEN = 200;
  const MOST_BEYOND = 160;
  const MOST_LETTERS_BEYOND = 9000;
  const MOST_NAME = 160;
  const MOST_FULL = 4000;
  const MOST_BESIDE = 50;
  const MOST_OPTIONS = 20;
  const MOST_CELLS = 1500;
  const MOST_HELD = 4;
  const MOST_IN_CELL = 90;
  const MOST_GRID_SCAN = 250;
  const MOST_GRIDS = 12;
  const PROSE = 80;
  // A scroll of 100 is two fifths of what can be seen, as the model knows it from its rules.
  const VIEW = 250;
  // The page is done with a step when nothing has changed for this long. It may take longer until something changes at all.
  const QUIET_MS = 300;
  const FIRST_CHANGE_MS = 1000;
  // Some lists follow what is typed into a search field, but only when the typing has stopped.
  const FOLLOWS_MS = 1500;
  const MOST_WAIT_MS = 4000;
  const RESTLESS_AFTER = 3;
  const MOST_CHANGES = 5000;
  const MOST_CLOSED = 4;

  const USED =
    'a[href], button, input, select, textarea, summary, [onclick], [role=button], [role=link], [role=tab], [role=option], ' +
    '[role^=menuitem], [role=checkbox], [role=radio], [role=switch], [role=combobox], [role=treeitem], [role=searchbox], [role=textbox]';
  const NEVER = 'script, style, noscript, template, input[type=hidden], input[type=file]';
  const GRID = 'table:not([role=presentation], [role=none]), [role=grid], [role=table], [role=treegrid]';

  let isMapped = false;
  let isFullText = false;
  let isPoint = false;
  let isGamePlayEnabled = false;
  let lastLookFixes = [];
  let currentOverlay = undefined;

  // Per-scan WeakMap caches avoid O(N^2) layout/style reflows on large pages and clear at `endScan()` so live queries stay fresh.
  let caches = null;
  const beginScan = () => (caches = { rect: new WeakMap(), style: new WeakMap(), words: new WeakMap(), place: new WeakMap() });
  const endScan = () => (caches = null);
  const memo = (slot, el, fn) => {
    const map = caches?.[slot];
    if (!map) return fn(el);
    if (map.has(el)) return map.get(el);
    const val = fn(el);
    map.set(el, val);
    return val;
  };
  const rectOf = (el) => memo('rect', el, (one) => one.getBoundingClientRect());
  const styleOf = (el) => memo('style', el, (one) => getComputedStyle(one));

  const WORD_SEG = new Intl.Segmenter('und', { granularity: 'word' });
  const GRAPHEME_SEG = new Intl.Segmenter('und', { granularity: 'grapheme' });
  const ZERO_DIGIT_BASES = [0x0030, 0x0660, 0x06f0, 0x0966, 0x09e6, 0x0e50, 0xff10];
  const CHOICE_BOX_KINDS = new Set(['checkbox', 'radio']);
  const SELECT_KINDS = new Set(['dropdown', 'list']);
  const SUBMIT_INPUT_TYPES = new Set(['submit', 'image']);
  const SILENT_KINDS = new Set(['text', 'picture']);
  const HTTP_PROTOCOLS = new Set(['http:', 'https:']);
  const SCROLLABLE_OVERFLOW = new Set(['auto', 'scroll']);
  const INLINE_OR_HIDDEN_DISPLAY = new Set([
    'inline', 'inline-block', 'inline-flex', 'inline-grid', 'inline-table', 'inline-list-item', 'none', 'contents',
  ]);
  const DECORATIVE_SEPARATORS = new Set([' ', '•', '·', '|', '/', '–', '-']);
  const DRAWING_PLANE_CURSORS = new Set([
    'grab', 'grabbing', 'crosshair', 'move', 'all-scroll', 'zoom-in', 'zoom-out',
    '-webkit-grab', '-webkit-grabbing', '-webkit-zoom-in', '-webkit-zoom-out',
  ]);
  const STATE_CLASS_TOKENS = new Set(['selected', 'checked', 'open', 'on']);

  const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  const isAsciiDigit = (c) => c >= '0' && c <= '9';
  const isAsciiAlnum = (c) => isAsciiAlpha(c) || isAsciiDigit(c);
  const isWhitespaceCp = (cp) =>
    cp === 0x20 ||
    (cp >= 0x09 && cp <= 0x0d) ||
    cp === 0x00a0 ||
    cp === 0x1680 ||
    (cp >= 0x2000 && cp <= 0x200a) ||
    cp === 0x2028 ||
    cp === 0x2029 ||
    cp === 0x202f ||
    cp === 0x205f ||
    cp === 0x3000 ||
    cp === 0xfeff;
  const isIgnorableOrSpaceCp = (cp) => isWhitespaceCp(cp) || cp === 0x200b || cp === 0x2060 || (cp >= 0xe000 && cp <= 0xf8ff);

  function digitValueOf(ch) {
    const cp = ch?.codePointAt?.(0) ?? -1;
    for (const base of ZERO_DIGIT_BASES) {
      if (cp >= base && cp <= base + 9) return cp - base;
    }
    return -1;
  }
  const hasNormalizedAlnum = (ch) => [...String(ch ?? '').normalize('NFKD')].some(isAsciiAlnum);

  function isSingleCharWordLike(ch) {
    if (!ch || ch === '_') return false;
    if (hasNormalizedAlnum(ch)) return true;
    for (const sub of WORD_SEG.segment(ch)) {
      if (sub.isWordLike) return true;
    }
    return false;
  }

  function hasWordChar(text) {
    const s = String(text ?? '');
    if (!s) return false;
    for (let i = 0; i < s.length; i += 1) {
      if (isAsciiAlnum(s[i]) || hasNormalizedAlnum(s[i])) return true;
    }
    for (const seg of WORD_SEG.segment(s)) {
      if (!seg.isWordLike || seg.segment === '_') continue;
      for (const ch of seg.segment) {
        if (isSingleCharWordLike(ch)) return true;
      }
    }
    return false;
  }

  function hasLetter(text) {
    const s = String(text ?? '');
    if (!s) return false;
    for (const ch of s) {
      if (isAsciiAlpha(ch) || ch.toLowerCase() !== ch.toUpperCase()) return true;
    }
    for (const seg of WORD_SEG.segment(s)) {
      if (!seg.isWordLike || seg.segment === '_') continue;
      for (const ch of seg.segment) {
        if (digitValueOf(ch) < 0 && ![...ch.normalize('NFKD')].some(isAsciiDigit) && isSingleCharWordLike(ch)) return true;
      }
    }
    return false;
  }

  function splitWhitespace(text) {
    const s = String(text ?? '');
    const parts = [];
    let start = -1;
    for (let i = 0; i < s.length; i += 1) {
      if (isWhitespaceCp(s.charCodeAt(i))) {
        if (start !== -1) {
          parts.push(s.slice(start, i));
          start = -1;
        }
      } else if (start === -1) {
        start = i;
      }
    }
    if (start !== -1) parts.push(s.slice(start));
    return parts;
  }

  function splitIdentifierTokens(raw) {
    const s = String(raw ?? '');
    const tokens = [];
    let cur = '';
    for (let i = 0; i < s.length; i += 1) {
      const ch = s[i];
      if (isAsciiAlnum(ch)) {
        const prev = i > 0 ? s[i - 1] : '';
        if (cur && ch >= 'A' && ch <= 'Z' && prev >= 'a' && prev <= 'z') {
          tokens.push(cur.toLowerCase());
          cur = ch;
        } else {
          cur += ch;
        }
      } else if (cur) {
        tokens.push(cur.toLowerCase());
        cur = '';
      }
    }
    if (cur) tokens.push(cur.toLowerCase());
    return tokens;
  }

  // Signs that a font has drawn on places of its own are no words.
  function clean(text) {
    const s = String(text ?? '');
    if (!s) return '';
    let out = '';
    let pendingSpace = false;
    for (let i = 0; i < s.length; i += 1) {
      if (isIgnorableOrSpaceCp(s.charCodeAt(i))) {
        if (out) pendingSpace = true;
      } else {
        if (pendingSpace) {
          out += ' ';
          pendingSpace = false;
        }
        out += s[i];
      }
    }
    return out;
  }
  const cut = (text, most) => (text.length > most ? `${text.slice(0, most).trimEnd()}…` : text);
  const nth = (n) => `${n}${n % 100 > 10 && n % 100 < 14 ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th')}`;
  const hasFieldKind = (kind) => typeof kind === 'string' && kind.split(' ').at(-1) === 'field';
  const isField = (kind) => hasFieldKind(kind) || SELECT_KINDS.has(kind) || CHOICE_BOX_KINDS.has(kind) || kind === 'slider';
  const isClear = (css) => {
    if (!css || css === 'transparent') return true;
    if (!css.startsWith('rgba(') || !css.endsWith(')')) return false;
    const comma = css.lastIndexOf(',');
    if (comma === -1) return false;
    const alpha = css.slice(comma + 1, -1).trim();
    return alpha !== '' && Number(alpha) === 0;
  };
  const middleOf = ({ left, right, top, bottom }) => [(left + right) / 2, (top + bottom) / 2];

  // Open components of a page (shadow roots) are read like the rest of it.
  const parentOf = (element) => element.parentElement ?? element.getRootNode?.()?.host ?? null;
  // A form hands out its field of the name “children” instead of what is in it, and so with “matches” and every other name.
  const getterOf = (type, name) => Object.getOwnPropertyDescriptor(type.prototype, name).get;
  const [children, childNodes, fieldsOf] = [getterOf(Element, 'children'), getterOf(Node, 'childNodes'), getterOf(HTMLFormElement, 'elements')];
  const { closest, contains, matches } = Element.prototype;
  const fits = (element, selector) => Boolean(element && matches.call(element, selector));
  const closestOf = (element, selector) => (element ? closest.call(element, selector) : null);
  const partsOf = (element) => [...(element.shadowRoot?.children ?? []), ...children.call(element)];
  const childrenOf = (element) => [...children.call(element)];
  const holds = (outer, element) => {
    for (let one = element; one; one = parentOf(one)) if (one === outer) return true;
    return false;
  };
  function focused() {
    let element = document.activeElement;
    while (element?.shadowRoot?.activeElement) element = element.shadowRoot.activeElement;
    return element;
  }
  function topAt(x, y) {
    let top = document.elementFromPoint(x, y);
    for (let inner = top?.shadowRoot?.elementFromPoint(x, y); inner && inner !== top; inner = top.shadowRoot?.elementFromPoint(x, y)) top = inner;
    return top;
  }

  // Declarative role, ARIA name, graphic title, and state readers shared across HTML controls, table cells, and SVG drawings.
  const ROLE_AND_STATE_READERS = {
    types: {
      checkbox: 'checkbox', radio: 'radio', range: 'slider', number: 'number field', password: 'password field',
      date: 'date field', time: 'time field', color: 'colour field', submit: 'button', button: 'button',
      reset: 'button', image: 'button', 'select-one': 'dropdown', 'select-multiple': 'list',
    },
    roles: { checkbox: 'checkbox', switch: 'checkbox', radio: 'radio', link: 'link', button: 'button', textbox: 'text field', searchbox: 'text field' },
    tags: { A: 'link', BUTTON: 'button', SUMMARY: 'button' },
    ariaName: (el) => {
      const ids = splitWhitespace(el.getAttribute?.('aria-labelledby') ?? '');
      return clean(ids.map((id) => id && el.getRootNode?.().getElementById?.(id)?.textContent).join(' ')) || clean(el.ariaLabel ?? el.getAttribute?.('aria-label'));
    },
    graphicName: (el) => clean(el.querySelector?.('img[alt]:not([alt=""])')?.alt ?? el.querySelector?.('svg title, :scope > title')?.textContent),
    expanded: (el) => (el.ariaExpanded || el.tagName === 'SUMMARY' ? (el.ariaExpanded === 'true' || el.parentElement?.open ? 'open' : 'closed') : ''),
    isChosenClass: (el) => {
      const list = el?.classList ? [...el.classList] : splitWhitespace(el?.getAttribute?.('class') ?? el?.className?.baseVal ?? el?.className ?? '');
      return list.some((raw) => {
        const lower = raw.toLowerCase();
        if (STATE_CLASS_TOKENS.has(lower)) return true;
        const parts = lower.split('-').flatMap((p) => p.split('_')).filter(Boolean);
        return parts.length === 2 && parts[0] === 'is' && STATE_CLASS_TOKENS.has(parts[1]);
      });
    },
    isMarked: (el) => {
      if (!el) return false;
      const ariaCur = String(el.ariaCurrent ?? el.getAttribute?.('aria-current') ?? '').trim().toLowerCase();
      return Boolean(
        el.ariaSelected === 'true' ||
        el.getAttribute?.('aria-selected') === 'true' ||
        el.ariaPressed === 'true' ||
        el.getAttribute?.('aria-pressed') === 'true' ||
        (ariaCur && ariaCur !== 'false') ||
        el.checked === true ||
        el.selected === true ||
        ROLE_AND_STATE_READERS.isChosenClass(el),
      );
    },
  };

  const wordsInside = (node) => {
    if (node.nodeType === Node.TEXT_NODE) return node.data;
    if (node.tagName === 'STYLE' || node.tagName === 'SCRIPT') return '';
    const parts = node.tagName === 'SLOT' ? node.assignedNodes({ flatten: true }) : [...childNodes.call(node.shadowRoot ?? node)];
    return parts.map(wordsInside).join(' ');
  };
  const isComponent = (element) => element.shadowRoot || element.querySelector('slot') || [...element.querySelectorAll('*')].some((one) => one.shadowRoot);
  const wordsOf = (element) =>
    memo('words', element, (el) => {
      let text = el.innerText ?? el.textContent;
      if (!clean(text) && isComponent(el)) text = wordsInside(el);
      return clean(text);
    });
  const wordsAround = (element, inner) => clean([...childNodes.call(element)].map((node) => (contains.call(node, inner) ? '' : node.textContent)).join(' '));
  const labelOf = (field) => clean([...(field.labels ?? [])].map((label) => (contains.call(label, field) ? wordsAround(label, field) : wordsOf(label))).join(' '));

  function nameOf(element, kind) {
    const title = clean(element.getAttribute('title'));
    const given = ROLE_AND_STATE_READERS.ariaName(element);
    if (isField(kind)) {
      const drawn = CHOICE_BOX_KINDS.has(kind) && element.tagName !== 'INPUT' && wordsOf(element);
      return given || labelOf(element) || clean(element.placeholder ?? element.dataset?.placeholder) || title || drawn || '';
    }
    if (element.tagName === 'INPUT') return (element.type !== 'checkbox' && clean(element.value)) || given || clean(element.alt) || (element.type === 'submit' ? 'Submit' : '');
    const shown = wordsOf(element);
    if (hasWordChar(shown) && !given.toLowerCase().includes(shown.toLowerCase())) return shown;
    return given || ROLE_AND_STATE_READERS.graphicName(element) || title || shown || clean(element.innerText);
  }

  function leadsTo({ href }) {
    const raw = String(href ?? '');
    if (!raw.startsWith('http:') && !raw.startsWith('https:')) return '';
    try {
      const { host, pathname } = new URL(raw);
      return cut(host === location.host ? pathname : host + pathname, MOST_BESIDE);
    } catch {
      return '';
    }
  }

  // Passwords, payment cards, one-time codes, and verification widgets detected structurally via W3C HTML/Autofill/CSS/DOM attributes.
  const passwords = new WeakSet();
  const NON_PERSONAL_INPUTS = new Set(['checkbox', 'radio', 'button', 'submit', 'reset', 'image', 'range', 'color', 'file']);
  const NON_PERSONAL_TAGS = new Set(['BUTTON', 'SELECT', 'A', 'SUMMARY', 'OPTION']);
  const SENSITIVE_AUTOCOMPLETE = new Set(['current-password', 'new-password', 'one-time-code']);
  const MASK_BULLETS = new Set(['•', '●', '⚫', '∗', '✱']);
  const CARD_MAX_LENS = new Set([15, 16, 17, 18, 19, 22, 23]);

  function fnvSig(raw) {
    const s = String(raw ?? '');
    let h = 2166136261;
    for (let i = 0; i < s.length; i += 1) h = Math.imul(h ^ s.charCodeAt(i), 16777619);
    return `${s.length}:${(h >>> 0).toString(16)}`;
  }

  function isPanOrMaskedSecret(raw) {
    const s = String(raw ?? '');
    if (s.length < 4) return false;
    let bullets = 0;
    for (const ch of s) {
      if (MASK_BULLETS.has(ch) && ++bullets >= 4) return true;
    }
    for (let at = s.indexOf('****'); at >= 0; at = s.indexOf('****', at + 1)) {
      let [j, td] = [at + 4, 0];
      while (j < s.length && (s[j] === ' ' || s[j] === '-')) j += 1;
      while (j < s.length && isAsciiDigit(s[j]) && td <= 5) { td += 1; j += 1; }
      if (td >= 2 && td <= 4 && !isAsciiDigit(s[j] ?? '')) return true;
    }
    for (let i = 0; i < s.length; i += 1) {
      if (!isAsciiDigit(s[i]) || isAsciiAlnum(s[i - 1] ?? '')) continue;
      let [digits, j] = ['', i];
      while (j < s.length && (isAsciiDigit(s[j]) || ((s[j] === ' ' || s[j] === '-') && isAsciiDigit(s[j + 1] ?? '')))) {
        if (isAsciiDigit(s[j]) && digits.length <= 20) digits += s[j];
        j += 1;
      }
      if (digits.length > 19) { i = j - 1; continue; }
      if (digits.length < 13 || isAsciiAlnum(s[j] ?? '') || [...digits].every((d) => d === digits[0])) continue;
      let [sum, doubleIt] = [0, false];
      for (let k = digits.length - 1; k >= 0; k -= 1) {
        let d = digits.charCodeAt(k) - 48;
        if (doubleIt && (d *= 2) > 9) d -= 9;
        sum += d;
        doubleIt = !doubleIt;
      }
      if (sum % 10 === 0) return true;
    }
    return false;
  }

  function resolveLabelControl(labelEl) {
    if (!labelEl || labelEl.tagName !== 'LABEL') return null;
    if (labelEl.control) return labelEl.control;
    const htmlFor = labelEl.htmlFor || (Element.prototype.getAttribute ? Element.prototype.getAttribute.call(labelEl, 'for') : labelEl.getAttribute?.('for'));
    if (!htmlFor) return null;
    return labelEl.getRootNode?.()?.getElementById?.(htmlFor) ?? document.getElementById?.(htmlFor) ?? null;
  }

  function isPersonal(element) {
    if (!element) return false;
    if (element.tagName === 'LABEL') {
      const ctl = resolveLabelControl(element);
      return ctl ? isPersonal(ctl) : false;
    }
    const rawAttr = (k) => (element.nodeType === 1 && Element.prototype.getAttribute ? Element.prototype.getAttribute.call(element, k) : element.getAttribute?.(k));
    const elType = String(rawAttr('type') ?? element.type ?? '').toLowerCase();
    if (elType === 'password') passwords.add(element);
    if (!passwords.has(element) && !element.isContentEditable && (NON_PERSONAL_INPUTS.has(elType) || NON_PERSONAL_TAGS.has(String(element.tagName ?? '').toUpperCase()))) {
      return false;
    }
    if (passwords.has(element)) return true;
    const st = styleOf(element);
    const textSec = st?.webkitTextSecurity || st?.getPropertyValue?.('-webkit-text-security') || '';
    if (textSec && textSec !== 'none') return true;
    const acRaw = String(rawAttr('autocomplete') ?? '');
    for (const tok of splitWhitespace(acRaw.toLowerCase())) {
      if (SENSITIVE_AUTOCOMPLETE.has(tok) || tok.startsWith('cc-') || tok.startsWith('transaction-')) return true;
    }
    const curVal = element.isContentEditable
      ? (element.innerText || element.textContent || element.value || '')
      : (element.value ?? '');
    const phVal = rawAttr('placeholder') ?? element.placeholder ?? rawAttr('aria-placeholder') ?? '';
    if (isPanOrMaskedSecret(curVal) || isPanOrMaskedSecret(phVal)) {
      passwords.add(element);
      return true;
    }
    if (elType !== 'number' && elType !== 'search') {
      const inputMode = String(rawAttr('inputmode') ?? element.inputMode ?? '').trim().toLowerCase();
      const rawMax = rawAttr('maxlength');
      const maxLen = rawMax !== null && rawMax !== undefined && rawMax !== '' ? Number(rawMax) : Number(element.maxLength);
      if (Number.isFinite(maxLen) && maxLen > 0) {
        if ((inputMode === 'numeric' || inputMode === 'decimal' || elType === 'tel') && CARD_MAX_LENS.has(maxLen)) return true;
        if (maxLen === 1) {
          const scope = ('form' in element && element.form) || closestOf(element, 'form') || parentOf(parentOf(element)) || parentOf(element);
          let singleBoxes = 0;
          for (const inp of scope?.querySelectorAll?.('input') ?? []) {
            const m = Element.prototype.getAttribute ? Element.prototype.getAttribute.call(inp, 'maxlength') : inp.getAttribute?.('maxlength');
            if (Number(m ?? inp.maxLength) === 1) {
              singleBoxes += 1;
              if (singleBoxes >= 4) return true;
            }
          }
        }
        if (maxLen >= 4 && maxLen <= 8 && (inputMode === 'numeric' || elType === 'tel')) return true;
      }
    }
    return false;
  }

  const isEditor = (element) => element.isContentEditable && !element.parentElement?.isContentEditable;
  function kindOf(element) {
    if (element.tagName === 'SELECT') return element.multiple || getAttrSafe(element, 'multiple') !== null || element.type === 'select-multiple' ? 'list' : 'dropdown';
    if (fits(element, 'input:not([type=checkbox][role=button]), select, textarea')) return ROLE_AND_STATE_READERS.types[element.type] ?? 'text field';
    if (isEditor(element)) return 'text field';
    return ROLE_AND_STATE_READERS.roles[element.getAttribute('role')] ?? ROLE_AND_STATE_READERS.tags[element.tagName] ?? 'item';
  }

  function valueOf(element, kind) {
    if (CHOICE_BOX_KINDS.has(kind)) return element.checked || element.ariaChecked === 'true' ? 'on' : 'off';
    if (element.tagName === 'SELECT') {
      const all = [...element.options].map(({ text }) => clean(text));
      const more = all.length - MOST_OPTIONS;
      const chosen = [...element.selectedOptions].map(({ text }) => clean(text)).join(', ');
      return `chosen: ${chosen || 'nothing'}; options: ${all.slice(0, MOST_OPTIONS).join(', ')}${more > 0 ? ` and ${more} more` : ''}`;
    }
    if (isField(kind)) {
      const text = element.isContentEditable ? (element.innerText ?? element.textContent ?? '') : (element.value ?? element.innerText);
      return isPersonal(element) ? text && 'filled in' : cut(clean(text), MOST_NAME);
    }
    if (element.type === 'checkbox') return element.checked ? 'open' : 'closed';
    return ROLE_AND_STATE_READERS.expanded(element) || (ROLE_AND_STATE_READERS.isMarked(element) ? 'marked' : '');
  }

  const isOff = (element) => fits(element, ':disabled') || element.ariaDisabled === 'true';
  // The job ends on another website, because the person has not let the model in there.
  const isLeaving = (element) => fits(element, 'a[href]') && HTTP_PROTOCOLS.has(element.protocol) && element.origin !== location.origin;
  function stateOf(element, kind, value) {
    const empty = { 'date field': 'empty, it shows mm/dd/yyyy', 'time field': 'empty, it shows --:-- --' }[kind] ?? 'empty';
    return [
      isOff(element) ? 'switched off' : element.readOnly && "can't be typed in",
      hasFieldKind(kind) && element === focused() && 'has the cursor',
      isLeaving(element) && 'leads to another website',
      value || (isField(kind) && empty),
    ]
      .filter(Boolean)
      .join('; ');
  }

  const isScrolled = (element) => SCROLLABLE_OVERFLOW.has(styleOf(element).overflowY) && element.scrollHeight > element.clientHeight + 8;
  const root = () => document.scrollingElement;

  const isShown = (element) => {
    const { width, height } = rectOf(element);
    return width > 2 && height > 2 && element.checkVisibility({ visibilityProperty: true });
  };

  const placeOf = (element) => memo('place', element, computePlaceOf);
  function computePlaceOf(element) {
    const rect = [...element.getClientRects()].find(({ width, height }) => width > 2 && height > 2);
    if (!rect || !element.checkVisibility({ opacityProperty: true, visibilityProperty: true })) return null;
    const [left, right] = [Math.max(rect.left, 0), Math.min(rect.right, innerWidth)];
    const [top, bottom] = [Math.max(rect.top, 0), Math.min(rect.bottom, innerHeight)];
    if (right - left <= 2) return null;
    if (bottom - top > 2) {
      const there = topAt((left + right) / 2, (top + bottom) / 2);
      const letsThrough = there && holds(there, element) && styleOf(element).pointerEvents === 'none';
      // The box to tick can lie unseen over its label.
      if (there && (holds(element, there) || element.control === there || letsThrough)) return { left, top, width: right - left, height: bottom - top, out: '' };
    }
    const [x, y] = [(rect.left + rect.right) / 2, (rect.top + rect.bottom) / 2];
    const all = { left: rect.left, top: rect.top, width: rect.width, height: rect.height };
    for (let box = parentOf(element); box && box !== document.body; box = parentOf(box)) {
      const { overflowX, overflowY } = styleOf(box);
      if (overflowX === 'visible' && overflowY === 'visible') continue;
      const { left: from, right: to, top: high, bottom: low } = rectOf(box);
      if (overflowX !== 'visible' && (x < from || x > to)) return null;
      if (overflowY !== 'visible' && (y < high || y > low)) return isScrolled(box) ? { ...all, out: y < high ? 'above' : 'below' } : null;
    }
    if (rect.top >= innerHeight) return { ...all, out: 'below' };
    // What stands above the beginning of the page can't be reached, like a link for the keyboard alone.
    return rect.bottom <= 0 && rect.bottom + scrollY > 0 ? { ...all, out: 'above' } : null;
  }
  // A box to tick is often hidden under a nicer one. Its label is what can be seen and clicked then.
  const shownBy = (element) => (CHOICE_BOX_KINDS.has(element.type) && !placeOf(element) && element.labels?.[0]) || element;

  // From outside nobody can see what listens to a click. Where the mouse becomes a hand, something does.
  const hasHand = (element) => styleOf(element).cursor === 'pointer';
  function isUsed(element, owner) {
    // An entry of a list that holds nothing but a link is that link.
    const isShell = () => kindOf(element) === 'item' && [...element.querySelectorAll('a[href], button')].some((inner) => wordsOf(inner) === wordsOf(element));
    if (fits(element, USED) || isEditor(element)) return !isShell();
    if (owner || fits(element, 'label, [aria-hidden=true]') || !hasHand(element) || (element.parentElement && hasHand(element.parentElement))) return false;
    const words = wordsOf(element);
    // A heading around a button that says nearly the same is no thing of its own.
    return words.length <= MOST_NAME && ![...element.querySelectorAll(USED)].some((inner) => isField(kindOf(inner)) || 2 * wordsOf(inner).length >= words.length);
  }

  // A sentence with bold words and links in it is read as one, and so is a row of a table.
  function textOf(element) {
    const own = clean([...childNodes.call(element)].map((node) => (node.nodeType === Node.TEXT_NODE ? node.data : '')).join(' '));
    if (element.tagName === 'TR' && element.cells?.length > 1 && !element.querySelector('tr, p, ul, ol, input, select, textarea')) {
      return { text: [...element.cells].map(wordsOf).filter(Boolean).join(' | '), isWhole: true };
    }
    const isRead = () => own || [...element.querySelectorAll('*')].some((one) => !closestOf(one, USED) && [...childNodes.call(one)].some(({ nodeType, data }) => nodeType === Node.TEXT_NODE && clean(data)));
    return isLine(element) && isRead() ? { text: wordsOf(element), isWhole: true } : { text: own, isWhole: false };
  }
  const isInlineOrHiddenDisplay = (display) => {
    const d = String(display ?? '');
    return INLINE_OR_HIDDEN_DISPLAY.has(d) || d.startsWith('inline-');
  };
  const isLine = (element) =>
    [...children.call(element)].every((one) => isInlineOrHiddenDisplay(styleOf(one).display) && !fits(one, 'img, input, select, textarea, button') && isLine(one));

  // The things and texts of the page in the order of its code, as a screen reader has them.
  function read() {
    const things = [];
    const areas = [];
    const add = (element, kind, name, spot, more, rawVal = '') => {
      const clipped = cut(name, MOST_NAME);
      const full = isFullText && kind === 'text' && name.length > MOST_NAME ? name.slice(0, MOST_FULL) : undefined;
      const textSig = !isPersonal(element) && name.length + rawVal.length > MOST_NAME ? fnvSig(`${name}\u001f${rawVal}`) : undefined;
      things.push({ element, kind, name: clipped, ...(full && { full }), ...(textSig && { textSig }), value: '', now: '', of: '', place: '', hot: false, ...spot, ...more });
    };
    const visit = (element, owner, isTold) => {
      const { display } = styleOf(element);
      if (display === 'none' || fits(element, NEVER)) return;
      // A button in a link with the same words is the same thing.
      if (isUsed(element, owner) && !(owner && wordsOf(owner) === wordsOf(element))) {
        const [kind, spot] = [kindOf(element), placeOf(shownBy(element))];
        if (spot) {
          const rawName = nameOf(element, kind);
          const rawVal = isField(kind) && !CHOICE_BOX_KINDS.has(kind) && element.tagName !== 'SELECT' && !isPersonal(element)
            ? clean(element.value ?? element.innerText ?? '')
            : '';
          const value = valueOf(element, kind);
          const opens = (element.ariaHasPopup && element.ariaHasPopup !== 'false') || (fits(element, '[role=combobox]') && !isField(kind));
          add(element, kind, rawName, spot, { hot: true, value, now: stateOf(element, kind, value), opens: Boolean(opens), lines: element.tagName === 'TEXTAREA', isFocused: element === focused(), leaves: isLeaving(element) }, rawVal);
        }
        if (isField(kind)) return;
        owner = element;
      } else if (element.tagName === 'LABEL' && element.control) {
        // The words of a label are the name of its field already.
        isTold = true;
      } else if (!owner && !isTold) {
        // A frame holds a page of its own, which can't be read from here.
        const isPicture = fits(element, 'img, iframe');
        const { text, isWhole } = isPicture ? { text: clean(element.alt ?? element.getAttribute('title')) } : textOf(element);
        const spot = [...String(text ?? '')].some((ch) => !isWhitespaceCp(ch.charCodeAt(0)) && !DECORATIVE_SEPARATORS.has(ch)) && placeOf(element);
        if (spot) add(element, isPicture ? 'picture' : 'text', text, spot);
        isTold = isWhole;
      }
      if (element !== root() && isScrolled(element) && !fits(element, 'textarea')) areas.push(element);
      if (!(typeof SVGElement !== 'undefined' && element instanceof SVGElement)) for (const part of partsOf(element)) visit(part, owner, isTold);
    };
    visit(document.body, null, false);
    const all = withoutTwins(things);
    // Of a drawn sign without words only the address says where it leads.
    for (const one of all) if (one.kind === 'link') one.name ||= leadsTo(one.element);
    return { things: all, areas };
  }

  // A picture and its title often lead to the same page. One of them is enough, the one with words.
  function withoutTwins(things) {
    const canGroupLink = (element) => {
      if (!element.href) return false;
      if (isMapped) {
        const attr = String(element.getAttribute('href') ?? '').trim();
        if (attr === '' || attr.startsWith('#')) return false;
      }
      try {
        const resolved = new URL(element.href, document.baseURI || location.href);
        return HTTP_PROTOCOLS.has(resolved.protocol);
      } catch {
        return false;
      }
    };
    const same = Map.groupBy(things.filter(({ kind, element }) => kind === 'link' && canGroupLink(element)), ({ element }) => element.href);
    const isTwin = (one) => same.get(one.element.href)?.some((other) => other !== one && (one.name ? other.name === one.name && things.indexOf(other) < things.indexOf(one) : other.name));
    return things.filter((one) => one.kind !== 'link' || !isTwin(one));
  }

  // --- Rich reader helpers (gated behind `richReader` / `map`): tables, cells, cards, drawings ---
  const saysChosen = ROLE_AND_STATE_READERS.isChosenClass;
  const isMarkedCell = (element) => [element, element.firstElementChild].some((one) => one && (one.ariaChecked === 'true' || ROLE_AND_STATE_READERS.isMarked(one)));

  function extractCssUrl(bg) {
    const s = String(bg ?? '');
    const at = s.toLowerCase().indexOf('url(');
    if (at === -1) return '';
    let i = at + 4;
    while (i < s.length && isWhitespaceCp(s.charCodeAt(i))) i += 1;
    if (s[i] === '"' || s[i] === "'") i += 1;
    let end = i;
    while (end < s.length && s[end] !== '"' && s[end] !== "'" && s[end] !== ')') end += 1;
    return s.slice(i, end);
  }
  function humanizeAssetFilename(url) {
    let end = url.length;
    const q = url.indexOf('?');
    const h = url.indexOf('#');
    if (q !== -1 && q < end) end = q;
    if (h !== -1 && h < end) end = h;
    let base = url.slice(0, end).split('/').at(-1) ?? '';
    const dot = base.lastIndexOf('.');
    if (dot >= 0 && dot < base.length - 1 && [...base.slice(dot + 1)].every((c) => isAsciiAlnum(c) || c === '_')) {
      base = base.slice(0, dot);
    }
    let out = '';
    for (const ch of base) {
      out += ch === '-' || ch === '_' || isAsciiDigit(ch) ? ' ' : ch;
    }
    return clean(out);
  }

  function signOf(element) {
    const inner = fits(element, 'img, svg') ? element : element.querySelector('img, svg, [aria-label], [title]');
    const said =
      ROLE_AND_STATE_READERS.ariaName(element) || clean(element.getAttribute('title')) ||
      (inner && (ROLE_AND_STATE_READERS.ariaName(inner) || clean(inner.alt) || clean(inner.getAttribute?.('title')) || ROLE_AND_STATE_READERS.graphicName(inner)));
    if (said) return cut(said, MOST_BESIDE);
    const source = inner?.getAttribute?.('src') ?? (extractCssUrl(styleOf(element).backgroundImage) || '');
    return source.startsWith('data:') ? '' : humanizeAssetFilename(source);
  }

  function colourOf(element) {
    for (const one of [element, ...childrenOf(element)].slice(0, 4)) {
      const { backgroundColor, fill } = styleOf(one);
      if (typeof SVGElement !== 'undefined' && one instanceof SVGElement && fits(one, 'rect, circle, ellipse, path, polygon') && fill && fill !== 'none' && !fill.startsWith('url(')) return fill;
      if (!isClear(backgroundColor)) return backgroundColor;
    }
    return '';
  }

  const clustersOf = (places, gap) => {
    const ends = [];
    for (const place of [...places].sort((a, b) => a - b)) if (!ends.length || place - ends.at(-1) > gap) ends.push(place);
    return ends;
  };

  const rowsOf = (grid) => (grid.tagName === 'TABLE' ? [...(grid.rows ?? [])] : [...grid.querySelectorAll('[role=row]')].filter((row) => closestOf(row, GRID) === grid)).filter(isShown);
  const cellsOf = (row) =>
    (row.cells ? [...row.cells] : [...row.querySelectorAll('[role=gridcell], [role=cell], [role=columnheader], [role=rowheader]')].filter((cell) => closestOf(cell, '[role=row]') === row)).filter(isShown);
  const isHead = (cell) => {
    if (!cell || cell.nodeType !== 1) return false;
    const scope = String(cell.scope || (Element.prototype.getAttribute ? Element.prototype.getAttribute.call(cell, 'scope') : cell.getAttribute?.('scope')) || '').toLowerCase();
    if (cell.tagName === 'TH' && scope !== 'row' && scope !== 'rowgroup') return true;
    const role = String(Element.prototype.getAttribute ? Element.prototype.getAttribute.call(cell, 'role') : cell.getAttribute?.('role') || '').toLowerCase();
    if (role === 'columnheader' || closestOf(cell, 'thead')) return true;
    return fits(cell, 'th:not([scope=row]), [role=columnheader], thead *');
  };

  const isUpperColumnCode = (text) => (text.length === 1 || text.length === 2) && [...text].every((c) => c >= 'A' && c <= 'Z');
  function startsWithNumericValue(text) {
    for (const ch of String(text ?? '')) {
      if (digitValueOf(ch) >= 0) return true;
      if (ch === '_' || hasLetter(ch)) return false;
    }
    return false;
  }
  let weekdayHeaderSet = null;
  function getWeekdayHeaders() {
    if (weekdayHeaderSet) return weekdayHeaderSet;
    weekdayHeaderSet = new Set();
    const cands = [...(globalThis.navigator?.languages ?? [])];
    for (let a = 97; a <= 122; a += 1) {
      for (let b = 97; b <= 122; b += 1) cands.push(String.fromCharCode(a, b));
    }
    let locales = [];
    try { locales = Intl.DateTimeFormat.supportedLocalesOf(cands, { localeMatcher: 'lookup' }); } catch { locales = globalThis.navigator?.languages ?? []; }
    const refDays = Array.from({ length: 7 }, (_, i) => new Date(Date.UTC(2024, 0, 1 + i)));
    for (const loc of new Set(locales)) {
      for (const weekday of ['narrow', 'short', 'long']) {
        try {
          const fmt = new Intl.DateTimeFormat(loc, { weekday, timeZone: 'UTC' });
          for (const d of refDays) {
            const val = clean(fmt.format(d)).toLowerCase().replaceAll('.', '');
            if (!val) continue;
            weekdayHeaderSet.add(val);
            const gs = Array.from(GRAPHEME_SEG.segment(val), (s) => s.segment);
            if (gs.length >= 2) weekdayHeaderSet.add(gs[0] + gs[1]);
          }
        } catch {}
      }
    }
    return weekdayHeaderSet;
  }
  function isCalendarWeekGrid(head, body) {
    if (!head || head.length < 6) return false;
    const headers = getWeekdayHeaders();
    const matched = head.filter((text) => {
      const key = clean(text).toLowerCase().replaceAll('.', '');
      return Boolean(key && headers.has(key));
    }).length;
    if (matched >= 6) return true;
    if (head.length !== 7 || body.length < 3) return false;
    const days = body.flat().map((cell) => Number(clean(wordsOf(cell)))).filter((n) => Number.isInteger(n) && n >= 1 && n <= 31);
    return new Set(days).size >= 20;
  }

  function headOf([first, ...rest]) {
    const texts = first.map(wordsOf);
    const some = texts.filter(Boolean);
    const areHeads = first.every((cell, index) => isHead(cell) || !texts[index]);
    if (some.length < 2 || (!areHeads && new Set(some).size < some.length) || some.some((text) => text.length > MOST_BESIDE)) return null;
    const isLettered = some.every(isUpperColumnCode) && some.join() === [...some].sort((a, b) => a.length - b.length || (a < b ? -1 : 1)).join();
    const isOver = first.length > 2 && !first.some((cell) => fits(cell, 'th')) && rest.length > 1 && first.some((_, index) => index && rest.every((row) => !row[index] || startsWithNumericValue(wordsOf(row[index])))) && some.length >= first.length - 1 && some.every((text) => !startsWithNumericValue(text)) && rest.some((row) => row.some((cell) => startsWithNumericValue(wordsOf(cell))));
    return isLettered || areHeads || isOver ? texts : null;
  }

  function gridOf(element, kind, rows, names = null) {
    const head = names ? null : headOf(rows);
    const top = rows[0];
    const heads = top.map((cell) => rectOf(cell));
    const hasSpans = rows.some((row) => row.length !== rows[0].length || row.some((cell) => (cell.colSpan || 1) > 1 || (cell.rowSpan || 1) > 1));
    const counted = new Map();
    const taken = new Set();
    if (!head && hasSpans) {
      rows.forEach((row, down) => {
        let at = 0;
        for (const cell of row) {
          while (taken.has(`${down} ${at}`)) at += 1;
          counted.set(cell, at);
          for (let y = 0; y < Math.min(cell.rowSpan || 1, rows.length); y += 1) for (let x = 0; x < Math.min(cell.colSpan || 1, 50); x += 1) taken.add(`${down + y} ${at + x}`);
          at += cell.colSpan || 1;
        }
      });
    }
    const widest = Math.max(...rows.map((row) => (counted.has(row.at(-1)) ? counted.get(row.at(-1)) + (row.at(-1).colSpan || 1) : row.length)));
    const columns = head ? head.map((text, index) => text || (index ? `${index + 1}` : '')) : [];
    const columnOf = (cell, index) => {
      if (counted.has(cell)) return counted.get(cell);
      if (!head || !hasSpans) return head && index >= columns.length ? -1 : index;
      const rect = rectOf(cell);
      const x = (cell.colSpan || 1) > 1 ? rect.left + 4 : middleOf(rect)[0];
      return heads.findIndex(({ left, right }) => x >= left && x <= right);
    };
    const body = head ? rows.slice(1) : rows;
    const firsts = body.map((row) => (row[0] ? wordsOf(row[0]) : ''));
    const isWeek = Boolean(head && isCalendarWeekGrid(head, body));
    const hasNames = kind === 'table' && !isWeek && firsts.filter(Boolean).length === firsts.length && new Set(firsts).size === firsts.length && firsts.every((text) => text.length <= MOST_BESIDE);
    const isOnlyName = hasNames && !body.some(([cell]) => cell?.querySelector(USED));
    if (!head) for (let index = 0; index < widest; index += 1) columns.push(names?.[index] || (isOnlyName ? (index ? `${index}` : '') : `${index + 1}`));
    const times = new Map();
    if (!isWeek) columns.forEach((name, index) => name && times.set(name, (times.get(name) ?? 0) + 1) && times.get(name) > 1 && (columns[index] = `${name} ${times.get(name)}`));
    return {
      element,
      kind,
      isWeek,
      columns,
      hasHead: Boolean(head),
      heads: head ? top.map((cell, column) => ({ element: cell, column })).filter(({ column }) => columns[column]) : [],
      rows: body.map((row, at) => ({
        element: row[0]?.parentElement,
        name: hasNames ? firsts[at] : `${at + 1}`,
        cells: row.map((cell, index) => ({ element: cell, column: columnOf(cell, index) })).filter(({ column }) => column >= 0),
      })),
    };
  }

  function areLines(boxes) {
    const places = boxes.map((one) => rectOf(childrenOf(one)[0]));
    const [lefts, tops] = [clustersOf(places.map(({ left }) => left), 4), clustersOf(places.map(({ top }) => top), 4)];
    if (tops.length === boxes.length) return true;
    const isEven = (one) => clustersOf(childrenOf(one).map((part) => rectOf(part).height), 4).length === 1;
    return lefts.length === boxes.length && (boxes.every(isEven) || !boxes.some((one) => childrenOf(one).some((part) => part.querySelector('button, a, input'))));
  }

  function bucketGrid(cells, boxes, gapX, gapY, minCols, minRows, minFill) {
    const [lefts, tops] = [clustersOf(boxes.map(({ left }) => left), gapX), clustersOf(boxes.map(({ top }) => top), gapY)];
    if (lefts.length < minCols || tops.length < minRows || cells.length < minFill * lefts.length * tops.length || cells.length > lefts.length * tops.length) return null;
    const rows = tops.map(() => []);
    cells.forEach((cell, i) => (rows[tops.findLastIndex((end) => boxes[i].top >= end - 1)][lefts.findLastIndex((end) => boxes[i].left >= end - 1)] = cell));
    return { rows, lefts, count: cells.length };
  }

  function hasGameBoardCue(el) {
    for (let cur = el, depth = 0; cur && cur !== document.body && depth < 3; cur = parentOf(cur), depth += 1) {
      const role = String(cur.getAttribute?.('role') ?? '').toLowerCase();
      if (role === 'grid' || role === 'region' || role === 'application') return true;
    }
    return false;
  }

  function isExitingOverlayNode(el, stopAt) {
    for (let cur = el; cur && cur !== stopAt && cur !== document.body; cur = parentOf(cur)) {
      if (!isShown(cur) || cur.hidden || cur.getAttribute?.('aria-hidden') === 'true') return true;
      const st = styleOf(cur);
      const op = st.opacity === '' ? 1 : Number(st.opacity);
      if (st.display === 'none' || st.visibility === 'hidden' || (Number.isFinite(op) && op <= 0.05)) return true;
    }
    return false;
  }

  function isDisqualifiedGameContainer(box) {
    if (!box || fits(box, 'form, table, nav, header, footer, ul, ol, dl, select, a[href], button')) return true;
    if (closestOf(box, 'form, table, nav, select, svg, [role=listbox], [role=menu], [role=menubar], [role=dialog]')) return true;
    return Boolean(box.querySelector?.('input:not([type=button]), select, textarea, form, table'));
  }

  function isCalendarDayGrid(cells, cols) {
    if (cols !== 7 || cells.length < 21) return false;
    const days = cells.map((c) => Number(clean(wordsOf(c)))).filter((n) => Number.isInteger(n) && n >= 1 && n <= 31);
    return new Set(days).size >= 20;
  }

  function pickTopmostTile(a, b) {
    if (!a) return b;
    const za = parseInt(styleOf(a).zIndex, 10) || 0;
    const zb = parseInt(styleOf(b).zIndex, 10) || 0;
    if (zb !== za) return zb > za ? b : a;
    const pos = a.compareDocumentPosition ? a.compareDocumentPosition(b) : 0;
    return pos & 4 ? b : a;
  }

  function uniformSlotGridOf(container, maxCellPx) {
    const kids = partsOf(container).filter(isShown);
    const firstLen = kids[0] ? childrenOf(kids[0]).length : 0;
    const isRows = kids.length > 1 && firstLen > 1 && kids.every((row) => childrenOf(row).length === firstLen) && areLines(kids);
    const cells = (isRows ? kids.flatMap((row) => childrenOf(row)) : kids).filter(isShown);
    if (
      cells.length < 6 ||
      cells.length > 256 ||
      cells.some((cell) => fits(cell, 'a[href], option, li a, p, h1, h2, h3, br, label') || wordsOf(cell).length > 24 || cell.querySelector?.('a[href], input:not([type=button]), select, textarea, p, ul, ol'))
    ) {
      return null;
    }
    const boxes = cells.map(rectOf);
    const usual = (side) => boxes.map((one) => one[side]).sort((a, b) => a - b)[Math.floor(boxes.length / 2)];
    const [width, height] = [usual('width'), usual('height')];
    const isLike = (one) => Math.abs(one.width - width) <= 0.22 * width + 3 && Math.abs(one.height - height) <= 0.22 * height + 3;
    if (Math.min(width, height) < 12 || Math.max(width, height) > maxCellPx || width > 4 * height || height > 4 * width || !boxes.every(isLike)) return null;
    const grid = bucketGrid(cells, boxes, width / 2, height / 2, 2, 2, 0.7);
    if (!grid || grid.rows.length > 16 || grid.lefts.length > 16) return null;
    return { ...grid, cellWidth: width, cellHeight: height, cells, boxes };
  }

  function resolveSingleSlotWinner(slotCell) {
    const kids = childrenOf(slotCell).filter((k) => !isExitingOverlayNode(k, slotCell) && clean(k.getAttribute?.('aria-label') || k.textContent || ''));
    if (kids.length <= 1) {
      const allKids = childrenOf(slotCell);
      if (allKids.length > 1 && kids.length === 1 && allKids.some((k) => isExitingOverlayNode(k, slotCell))) return kids[0];
      return slotCell;
    }
    const sr = rectOf(slotCell);
    const overlapping = kids.filter((k) => {
      const kr = rectOf(k);
      return kr.width >= 0.4 * sr.width && kr.height >= 0.4 * sr.height;
    });
    if (overlapping.length < 2) return slotCell;
    return overlapping.reduce((best, cur) => pickTopmostTile(best, cur), null) ?? slotCell;
  }

  function overlayGameBoardOf(box) {
    if (!isGamePlayEnabled || isDisqualifiedGameContainer(box)) return null;
    const layers = childrenOf(box).filter(isShown);
    if (layers.length >= 2 && layers.length <= 6) {
      let slotLayer = null;
      let slotGrid = null;
      for (const layer of layers) {
        const g = uniformSlotGridOf(layer, 420);
        if (g && (!slotGrid || g.count > slotGrid.count)) {
          slotLayer = layer;
          slotGrid = g;
        }
      }
      if (slotLayer && slotGrid && !isCalendarDayGrid(slotGrid.cells, slotGrid.lefts.length)) {
        const boardRect = rectOf(box);
        const rows = slotGrid.rows.map((r) => r.map((c) => (c ? resolveSingleSlotWinner(c) : c)));
        const rowCenters = slotGrid.rows.map((r) => {
          const sample = r.find(Boolean);
          const rr = sample ? rectOf(sample) : boardRect;
          return rr.top + rr.height / 2;
        });
        const colCenters = Array.from({ length: slotGrid.lefts.length }, (_, ci) => {
          const sample = slotGrid.rows.map((r) => r[ci]).find(Boolean);
          const cr = sample ? rectOf(sample) : boardRect;
          return cr.left + cr.width / 2;
        });
        const winners = rows.map((r) => r.map(() => null));
        for (const layer of layers) {
          if (layer === slotLayer) continue;
          const candidates = childrenOf(layer).flatMap((child) => {
            const grand = childrenOf(child);
            return grand.length > 1 && !clean(child.getAttribute?.('aria-label') || '') && wordsOf(child).length > 8 ? grand : [child];
          });
          for (const tile of candidates) {
            if (isExitingOverlayNode(tile, layer)) continue;
            const txt = clean(tile.getAttribute?.('aria-label') || tile.textContent || '');
            const tr = rectOf(tile);
            if (!txt || txt.length > 16 || tr.width < 8 || tr.height < 8) continue;
            const cx = tr.left + tr.width / 2;
            const cy = tr.top + tr.height / 2;
            if (cx < boardRect.left - 8 || cx > boardRect.right + 8 || cy < boardRect.top - 8 || cy > boardRect.bottom + 8) continue;
            let bestR = 0;
            let bestDy = Infinity;
            for (let ri = 0; ri < rowCenters.length; ri += 1) {
              const dy = Math.abs(cy - rowCenters[ri]);
              if (dy < bestDy) { bestDy = dy; bestR = ri; }
            }
            let bestC = 0;
            let bestDx = Infinity;
            for (let ci = 0; ci < colCenters.length; ci += 1) {
              const dx = Math.abs(cx - colCenters[ci]);
              if (dx < bestDx) { bestDx = dx; bestC = ci; }
            }
            if (bestDx <= slotGrid.cellWidth * 0.85 && bestDy <= slotGrid.cellHeight * 0.85) {
              winners[bestR][bestC] = pickTopmostTile(winners[bestR][bestC], tile);
            }
          }
        }
        for (let ri = 0; ri < rows.length; ri += 1) {
          for (let ci = 0; ci < slotGrid.lefts.length; ci += 1) {
            if (winners[ri][ci]) rows[ri][ci] = winners[ri][ci];
          }
        }
        return { rows, lefts: slotGrid.lefts, count: slotGrid.count, isGameBoard: true };
      }
    }
    const direct = uniformSlotGridOf(box, 420);
    if (!direct || isCalendarDayGrid(direct.cells, direct.lefts.length)) return null;
    const isSquareish = Math.abs(direct.cellWidth - direct.cellHeight) <= 0.35 * Math.max(direct.cellWidth, direct.cellHeight) + 6;
    const compactCells = direct.cells.every((c) => clean(wordsOf(c)).length <= 4);
    const qualifies = hasGameBoardCue(box) || Math.max(direct.cellWidth, direct.cellHeight) > 170 || (isSquareish && compactCells && direct.count >= 9);
    if (!qualifies) return null;
    const rows = direct.rows.map((r) => r.map((c) => (c ? resolveSingleSlotWinner(c) : c)));
    return { rows, lefts: direct.lefts, count: direct.count, isGameBoard: true };
  }

  function boardOf(box) {
    if (isGamePlayEnabled) {
      const gameBoard = overlayGameBoardOf(box);
      if (gameBoard) return gameBoard;
    }
    const kids = partsOf(box).filter(isShown);
    const { length } = kids[0] ? childrenOf(kids[0]) : [];
    const isRows = kids.length > 1 && length > 1 && kids.every((row) => childrenOf(row).length === length) && areLines(kids);
    const cells = isRows ? kids.flatMap((row) => childrenOf(row)) : kids;
    if (cells.length < 6 || cells.length > 600 || cells.some((cell) => fits(cell, 'option, li a, p, h1, h2, h3, br, label') || wordsOf(cell).length > 24 || cell.querySelector('input, select, textarea, p, ul'))) return null;
    const boxes = cells.map(rectOf);
    const usual = (side) => boxes.map((one) => one[side]).sort((a, b) => a - b)[Math.floor(boxes.length / 2)];
    const [width, height] = [usual('width'), usual('height')];
    const isLike = (one) => Math.abs(one.width - width) <= 0.2 * width + 2 && Math.abs(one.height - height) <= 0.2 * height + 2;
    if (Math.min(width, height) < 12 || Math.max(width, height) > 170 || width > 4 * height || height > 4 * width || !boxes.every(isLike)) return null;
    return bucketGrid(cells, boxes, width / 2, height / 2, 2, 2, 0.7);
  }

  function sheetOf(box) {
    const kids = partsOf(box).filter(isShown);
    const { length } = kids[0] ? childrenOf(kids[0]) : [];
    const matching = kids.filter((row) => childrenOf(row).length === length);
    const isRows = kids.length > 2 && length > 2 && matching.length >= kids.length - 1 && areLines(matching);
    const cells = (isRows ? kids.flatMap((row) => childrenOf(row)) : kids).filter(isShown);
    if (cells.length < 9 || cells.length > MOST_CELLS || cells.some((cell) => fits(cell, 'option, li, p, h1, h2, h3, br, label') || wordsOf(cell).length > 80 || cell.querySelector('p, ul, h1, h2, h3, h4'))) return null;
    const boxes = cells.map(rectOf);
    if (boxes.some(({ height }) => height > 64 || height < 10)) return null;
    const grid = bucketGrid(cells, boxes, 4, 4, 3, 3, 0.85);
    return grid && { ...grid, isSheet: true };
  }

  function gridsOn() {
    const grids = [];
    const gridRoots = new Set();
    const isInside = (element) => {
      for (let one = element; one && one !== document.body; one = parentOf(one)) if (gridRoots.has(one)) return true;
      return false;
    };
    // 1. Semantic tables and ARIA grids first (direct selector, no full-DOM scan).
    for (const element of document.querySelectorAll(GRID)) {
      if (grids.length >= MOST_GRIDS) break;
      if (fits(element, NEVER) || element.querySelector(GRID) || !isShown(element)) continue;
      const rows = rowsOf(element).map(cellsOf).filter(({ length }) => length);
      if (rows.length < 2 || !rows.some(({ length }) => length > 1)) continue;
      const grid = gridOf(element, 'table', rows);
      if (grid.hasHead || !rows.flat().some((cell) => wordsOf(cell).length > PROSE)) {
        grids.push(grid);
        gridRoots.add(element);
      }
    }
    // 2. Heuristic div/section boards & sheets: scan only block containers with bounded child count.
    let scanned = 0;
    for (const element of document.querySelectorAll('div, section, ul, ol, main, article')) {
      if (grids.length >= MOST_GRIDS || scanned >= MOST_GRID_SCAN) break;
      const count = childrenOf(element).length;
      if (count < 2 || count > 300 || isInside(element) || closestOf(element, 'table, select, svg') || !isShown(element)) continue;
      scanned += 1;
      const board = boardOf(element) ?? sheetOf(element);
      if (!board) continue;
      const blank = document.createElement('i');
      const rows = board.rows.map((row) => Array.from({ length: board.lefts.length }, (_, index) => row[index] ?? blank));
      const gridKind = board.isGameBoard ? 'board' : (board.isSheet || rows[0].every(wordsOf) ? 'table' : 'board');
      const grid = gridOf(element, gridKind, rows, board.isGameBoard ? [] : board.names);
      if (board.isGameBoard) grid.isGameBoard = true;
      for (const row of grid.rows) row.cells = row.cells.filter(({ element: cell }) => cell !== blank);
      grids.push(grid);
      gridRoots.add(element);
    }
    return grids;
  }

  // What can only be pointed at: a canvas, a larger SVG drawing, or a pan/zoom drawing plane.
  function drawingsOn() {
    const found = [];
    for (const element of document.querySelectorAll('canvas, svg, div, section')) {
      const { width, height } = rectOf(element);
      if (width < 90 || height < 90 || !isShown(element) || found.some((one) => holds(one, element)) || closestOf(element, 'a[href], button')) continue;
      const isPlane = String(styleOf(element).cursor ?? '')
        .split(',')
        .some((part) => DRAWING_PLANE_CURSORS.has(part.trim().toLowerCase()));
      if (fits(element, 'canvas') || (fits(element, 'svg') && width >= 120) || (isPlane && !element.querySelector(GRID))) found.push(element);
    }
    return found;
  }

  const LEAST_CUT = 8;
  function cutOff(element) {
    const { left, right, top, bottom } = rectOf(element);
    let [from, to, high, low] = [0, innerWidth, 0, innerHeight];
    for (let box = parentOf(element); box && box !== document.body; box = parentOf(box)) {
      const { overflowX, overflowY } = styleOf(box);
      if (overflowX === 'visible' && overflowY === 'visible') continue;
      const rect = rectOf(box);
      if (overflowX !== 'visible') [from, to] = [Math.max(from, rect.left), Math.min(to, rect.right)];
      if (overflowY !== 'visible') [high, low] = [Math.max(high, rect.top), Math.min(low, rect.bottom)];
    }
    const sides = { above: high - top, below: bottom - low, left: from - left, right: right - to };
    return Object.keys(sides).filter((side) => sides[side] > LEAST_CUT);
  }

  const headingOver = (element) => {
    for (let box = element; box && box !== document.body; box = parentOf(box)) {
      const own = clean(box.ariaLabel) || clean(box.querySelector?.(':scope > figcaption, :scope > caption, :scope > legend')?.textContent);
      if (own) return cut(own, MOST_BESIDE);
      const heads = [...(box.querySelectorAll?.(':scope > :is(h1, h2, h3, h4, h5), :scope > :is(header, hgroup, div) > :is(h1, h2, h3, h4, h5)') ?? [])].filter((one) => wordsOf(one) && isShown(one));
      const over = heads.findLast((one) => one.compareDocumentPosition?.(element) & Node.DOCUMENT_POSITION_FOLLOWING) ?? heads.find((one) => holds(element, one));
      if (over) return cut(wordsOf(over), MOST_BESIDE);
    }
    return '';
  };

  const spotOf = (element) => {
    const { left, top, width, height } = rectOf(element);
    const [x, y] = [left + width / 2, top + height / 2];
    return x < 0 || x > innerWidth ? null : { left, top, width, height, out: y < 0 ? 'above' : y > innerHeight ? 'below' : '' };
  };

  const pointIn = new WeakMap();
  function isInside(shape, x, y) {
    const matrix = shape.getScreenCTM?.();
    return !shape.isPointInFill || !matrix || shape.isPointInFill(new DOMPoint(x, y).matrixTransform(matrix.inverse()));
  }
  function freeIn(shape) {
    const { left, top, width, height } = rectOf(shape);
    const places = [[0.5, 0.5], [0.5, 0.3], [0.5, 0.7], [0.3, 0.5], [0.7, 0.5], [0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]];
    const inner = fits(shape, 'g, a, use') ? null : shape;
    const inShape = places.map(([x, y]) => [left + x * width, top + y * height]).filter(([x, y]) => !inner || isInside(inner, x, y));
    const isFree = ([x, y]) => {
      const there = topAt(x, y);
      return !there || holds(shape, there) || y < 0 || y > innerHeight;
    };
    const free = inShape.find(isFree) ?? inShape.find(([x, y]) => fits(topAt(x, y), 'text, tspan'));
    return free && [(free[0] - left) / width, (free[1] - top) / height];
  }

  const labelIn = (one) => ROLE_AND_STATE_READERS.ariaName(one) || ROLE_AND_STATE_READERS.graphicName(one) || clean(one.dataset?.name) || '';
  function shapesOf(drawing, words) {
    const all = [...drawing.querySelectorAll('g, a, use, path, circle, ellipse, rect, polygon')].filter(isShown);
    const [whole, groups] = [rectOf(drawing), all.filter((one) => fits(one, 'g, a, use'))];
    const isGroup = (one) => groups.includes(one) && one.querySelectorAll('path, circle, ellipse, rect, polygon').length < 6 && (labelIn(one) || fits(one, 'a, [role=button], [onclick]') || (hasHand(one) && !hasHand(one.parentElement)) || (one.querySelectorAll('text').length === 1 && childrenOf(one).length > 1));
    const isFilled = (one) => {
      const { fill, pointerEvents, fillOpacity } = styleOf(one);
      const { width, height } = rectOf(one);
      return pointerEvents !== 'none' && ((fill && fill !== 'none' && !isClear(fill) && +(fillOpacity ?? 1) > 0.05) || labelIn(one)) && Math.min(width, height) >= 6 && width * height < 0.6 * whole.width * whole.height;
    };
    const chosen = [];
    for (const one of all) if (!chosen.some((other) => holds(other, one)) && (isGroup(one) || (!groups.includes(one) && isFilled(one)))) chosen.push(one);
    const told = chosen.length > 120 ? chosen.filter((one) => labelIn(one) || one.querySelector('text')) : chosen;
    if (told.length > 120) return [];
    const items = told.map((one) => ({ element: one, rect: rectOf(one), own: labelIn(one) || clean([...one.querySelectorAll('text')].map((text) => text.textContent).join(' ')) }));
    const free = words.filter((word) => !items.some((item) => holds(item.element, word.element)));
    const inside = new Map(items.map((item) => [item, []]));
    for (const word of free) {
      const [x, y] = middleOf(word.rect);
      const home = items.findLast((item) => !fits(item.element, 'g, a, use') && x >= item.rect.left && x <= item.rect.right && y >= item.rect.top && y <= item.rect.bottom && isInside(item.element, x, y));
      if (home) inside.get(home).push(word.name);
    }
    return items.flatMap(({ element, rect, own }, index) => {
      const spot = spotOf(element);
      const freeSpot = spot && (spot.out ? [0.5, 0.5] : freeIn(element));
      const name = own || inside.get(items[index]).join(', ') || '';
      if (!freeSpot || (!spot.out && fits(element, 'path, rect, circle') && !name && Math.max(rect.width, rect.height) < 10)) return [];
      pointIn.set(element, freeSpot);
      return [{ element, kind: 'item', name: cut(name, MOST_NAME), value: '', now: saysChosen(element) ? 'marked' : '', of: '', place: '', hot: true, ...spot, rect, colour: colourOf(element) }];
    });
  }

  function neighbours(items) {
    if (items.length < 3 || items.length > 40 || items.some(({ name }) => !name)) return;
    const share = (one, other, from, to) => (Math.min(one[to], other[to]) - Math.max(one[from], other[from])) / Math.min(one[to] - one[from], other[to] - other[from]);
    for (const item of items) {
      const { rect } = item;
      const [x, y] = middleOf(rect);
      const nearest = (faces, far) => items.filter((other) => other !== item && share(rect, other.rect, ...faces) > 0.34 && far(middleOf(other.rect)) > 0).sort((a, b) => far(middleOf(a.rect)) - far(middleOf(b.rect)))[0]?.name;
      const [wide, high] = [['left', 'right'], ['top', 'bottom']];
      item.beside = { above: nearest(wide, ([, to]) => y - to), below: nearest(wide, ([, to]) => to - y), left: nearest(high, ([to]) => x - to), right: nearest(high, ([to]) => to - x) };
    }
  }

  const shownIn = (element) => cut(wordsOf(element) || (fits(element, 'input, select, textarea') ? element.value : element.querySelector('input, textarea')?.value) || signOf(element), MOST_IN_CELL);
  const whereOf = (grid, row, column) => `row "${row.name}", column "${grid.columns[column]}"`;

  function plainLines(box, element) {
    const lines = [];
    const visit = (one) => {
      if (one === element || fits(one, NEVER) || fits(one, USED) || isEditor(one) || !isShown(one)) return;
      const own = clean([...childNodes.call(one)].map((node) => (node.nodeType === Node.TEXT_NODE ? node.data : '')).join(' '));
      if (own) lines.push(isLine(one) ? wordsOf(one) : own);
      if (!own || !isLine(one)) for (const part of partsOf(one)) visit(part);
    };
    for (const part of partsOf(box)) visit(part);
    return lines;
  }

  function titleIn(card, one) {
    const { element, name } = one;
    one.card = card;
    const heading = [...card.querySelectorAll('h1, h2, h3, h4, h5, h6, legend, caption, th, [role=heading]')].find((h) => !holds(element, h) && !holds(h, element) && wordsOf(h));
    if (heading) return cut(wordsOf(heading), MOST_BESIDE);
    const isTitle = (text) => hasLetter(text) && text !== name;
    const lines = plainLines(card, element);
    const links = [...card.querySelectorAll('a[href]')].filter((l) => l !== element && !holds(l, element)).map(wordsOf);
    return cut(lines.find((t) => isTitle(t) && !(t.length > 0 && digitValueOf(t[0]) >= 0)) || links.find(isTitle) || lines.find(isTitle) || lines.find((t) => t !== name) || '', MOST_BESIDE);
  }

  function titleOf(one, held, isAlone) {
    const { element } = one;
    let card = null;
    for (let box = parentOf(element); box && box !== document.body && !(held.get(box) > 1); box = parentOf(box)) {
      card = box;
      if (isAlone && plainLines(box, element).some(hasLetter)) break;
    }
    return card ? titleIn(card, one) : '';
  }

  const nowhere = document.createElement('i');
  function cardsIn(things) {
    const kindOfCard = ({ tagName, className }) => `${tagName}.${splitWhitespace(className?.baseVal ?? className ?? '')[0] ?? ''}`;
    const groups = new Map();
    for (const { card } of things) {
      if (!card?.parentElement || closestOf(card, 'table, [role=grid], [role=table]')) continue;
      const key = `${idOf(card.parentElement)} ${kindOfCard(card)}`;
      if (!groups.has(key)) groups.set(key, childrenOf(card.parentElement).filter((one) => kindOfCard(one) === kindOfCard(card) && isShown(one)));
    }
    const within = new Map([...groups.values()].flat().map((card) => [card, []]));
    for (const one of things) for (let box = one.element; box; box = parentOf(box)) within.get(box)?.push(one);
    const inside = (card) => within.get(card);
    const isPlain = (card) => !card.querySelector('table, canvas, [role=grid]') && !inside(card).some((one) => one.grid || one.kind === 'drawing' || one.kind === 'scroll area');
    const isSmall = (some) => some.every((card) => inside(card).length <= 16);
    const large = (some) => rectOf(some[0]).height * rectOf(some[0]).width;
    const [taken, around] = [new Set(), new Set()];
    const isTaken = (card) => {
      for (let box = card; box; box = parentOf(box)) if (taken.has(box)) return true;
      return around.has(card);
    };
    for (const some of [...groups.values()].filter((all) => all.length >= 2 && isSmall(all) && all.every(isPlain)).sort((a, b) => large(b) - large(a))) {
      if (some.some(isTaken)) continue;
      const boxes = some.map((card) => ({ card, rect: rectOf(card) }));
      const [lefts, tops] = [clustersOf(boxes.map(({ rect }) => rect.left), 20), clustersOf(boxes.map(({ rect }) => rect.top), 20)];
      const rowOf = ({ rect }) => (lefts.length === 1 || tops.length === 1 ? 0 : tops.findLastIndex((top) => rect.top >= top - 1));
      const layout = lefts.length === 1 ? 'from top to bottom' : tops.length === 1 ? 'from left to right' : `in ${tops.length} rows`;
      const rowOfCard = new Map();
      const nthOf = new Map();
      for (const [nr, row] of Map.groupBy(boxes, rowOf)) {
        row.sort((a, b) => (lefts.length === 1 ? a.rect.top - b.rect.top : a.rect.left - b.rect.left));
        row.forEach((box, index) => (rowOfCard.set(box, nr), nthOf.set(box, index + 1)));
      }
      for (const box of boxes) {
        const { card } = box;
        taken.add(card);
        for (let one = parentOf(card); one; one = parentOf(one)) around.add(one);
        const at = `${tops.length > 1 && lefts.length > 1 ? `row ${rowOfCard.get(box) + 1}, ` : ''}${nth(nthOf.get(box))}`;
        const mine = inside(card);
        const title = mine.find((one) => one.card === card && one.of)?.of ?? titleIn(card, { element: nowhere, name: '' });
        for (const one of mine) one.inCard = { group: idOf(some[0]), id: idOf(card), count: some.length, layout, title, at };
      }
    }
  }

  function mapOf(things) {
    for (const one of things) one.rect = rectOf(one.element);
    const insert = (one, element = one.element) => {
      const targetTop = rectOf(element).top;
      const at = things.findIndex((other) => (other.rect ?? rectOf(other.element)).top > targetTop);
      things.splice(at < 0 ? things.length : at, 0, one);
    };
    const grids = gridsOn();
    const gridRootSet = new Set(grids.map((g) => g.element));
    const headSet = new Set(grids.flatMap((g) => g.heads.map((h) => h.element)));
    const cells = new Map();
    for (const grid of grids) for (const row of grid.rows) for (const cell of row.cells) cells.set(cell.element, { grid, row, column: cell.column });
    const cellFor = (element) => {
      for (let one = element; one && one !== document.body; one = parentOf(one)) if (cells.has(one)) return cells.get(one);
      return null;
    };
    const inGridRoot = (element) => {
      for (let one = element; one && one !== document.body; one = parentOf(one)) if (gridRootSet.has(one) || headSet.has(one)) return true;
      return false;
    };
    for (const one of things) if (one.hot) one.cell = cellFor(one.element);
    const isTold = (one) => !one.hot && one.kind === 'text' && (cellFor(one.element) || inGridRoot(one.element));
    things.splice(0, things.length, ...things.filter((one) => !isTold(one)));
    const kept = [];
    const inCell = new Map();
    for (const one of things) if (one.hot) for (let at = one.element; at; at = parentOf(at)) if (cells.has(at)) { inCell.set(at, [...(inCell.get(at) ?? []), one]); break; }
    for (const grid of grids) {
      const all = grid.rows.flatMap((row) => row.cells);
      const used = (cell) => inCell.get(cell.element) ?? [];
      for (const cell of all) {
        const inside = used(cell);
        cell.thing = inside.length === 1 && (inside[0].element === cell.element || inside[0].name === wordsOf(cell.element)) ? inside[0] : null;
        cell.held = !cell.thing && inside.length && inside.length <= MOST_HELD && inside.every(({ element }) => element !== cell.element) ? inside : null;
      }
      const isListed = grid.kind === 'board' && all.every(({ thing: t }) => t);
      if (isListed) {
        for (const row of grid.rows) for (const { thing: t, column } of row.cells) Object.assign(t, { seat: { row: row.name, column: grid.columns[column], isPlain: !grid.hasHead }, ...(!t.name && { colour: colourOf(t.element), sign: signOf(t.element) }) });
        continue;
      }
      const spot = placeOf(grid.element) ?? placeOf(grid.rows.find(({ element }) => element && placeOf(element))?.element ?? grid.element);
      if (!spot) continue;
      kept.push(grid);
      insert({ element: grid.element, kind: grid.kind, name: headingOver(grid.element), value: '', now: '', of: '', place: '', hot: false, ...spot, rect: rectOf(grid.element), grid });
    }
    for (const element of drawingsOn()) {
      const spot = placeOf(element) ?? spotOf(element);
      if (!spot) continue;
      const isCanvasEl = fits(element, 'canvas');
      const drawing = {
        element,
        kind: 'drawing',
        name: cut(headingOver(element) || clean(element.ariaLabel) || clean(element.getAttribute('title')), MOST_NAME),
        value: '', now: '', of: '', place: '', hot: true, ...spot, rect: rectOf(element), cut: cutOff(element),
        ...(isGamePlayEnabled && isCanvasEl ? { isCanvas: true } : {}),
      };
      insert(drawing);
      if (!(typeof SVGElement !== 'undefined' && element instanceof SVGElement)) continue;
      const words = [...element.querySelectorAll('text')].filter((one) => isShown(one) && clean(one.textContent)).map((one) => ({ element: one, name: clean(one.textContent), rect: rectOf(one) }));
      const items = shapesOf(element, words);
      drawing.isTold = items.length > 0 && items.every((item) => item.name);
      neighbours(items);
      things.splice(things.indexOf(drawing) + 1, 0, ...items);
    }
    return kept;
  }

  const middle = (element) => {
    if (!pointIn.has(element)) return null;
    const { left, top, width, height } = element.getBoundingClientRect();
    const [x, y] = freeIn(element) ?? pointIn.get(element);
    return [left + x * width, top + y * height];
  };

  function besideHeld(n) {
    const one = isMapped && thing(n);
    const inside = one && listed.filter(({ hot, element }) => hot && element !== one.element && holds(one.element, element)).map((each) => each.element);
    if (!inside?.length) return undefined;
    const { element } = one;
    const isOwn = ([x, y]) => {
      const there = topAt(x, y);
      if (!(x > 0 && y > 0 && x < innerWidth && y < innerHeight && there && holds(element, there)) || inside.some((el) => holds(el, there))) return false;
      const label = closestOf(there, 'label');
      return !label || !holds(element, label) || label === element;
    };
    const { left, top, width, height } = element.getBoundingClientRect();
    const steps = [0.5, 0.1, 0.9, 0.3, 0.7];
    return steps.flatMap((down) => steps.map((across) => [left + across * width, top + down * height])).find(isOwn) ?? (inside.length > 1 ? null : undefined);
  }

  const saysIn = (n) => {
    const element = thing(n)?.element;
    return element?.isConnected ? shownIn(element) : null;
  };

  function editorAt(n) {
    const [element, now] = [thing(n)?.element, focused()];
    if (!element || !now || now === document.body) return false;
    if (!(now.isContentEditable || fits(now, 'textarea, input:not([type=checkbox], [type=radio], [type=button], [type=submit])'))) return false;
    const [cell, field] = [element, now].map((one) => one.getBoundingClientRect());
    return holds(element, now) || (field.left < cell.right && field.right > cell.left && field.top < cell.bottom && field.bottom > cell.top);
  }

  // Lightweight canvas pixel signature for detecting painted changes on <canvas> clicks.
  function canvasSignature(canvas) {
    try {
      const ctx = canvas.getContext?.('2d');
      const data = ctx && canvas.width && canvas.height ? ctx.getImageData(0, 0, Math.min(canvas.width, 64), Math.min(canvas.height, 64))?.data : null;
      if (!data) return null;
      let hash = 2166136261;
      for (let i = 0, step = Math.max(1, Math.floor(data.length / 256)); i < data.length; i += step) hash = Math.imul(hash ^ data[i], 16777619);
      return hash >>> 0;
    } catch {
      return null;
    }
  }

  // Of things that look alike the model has to know what each one belongs to: the words nearest around it, up to the box that
  // holds another one like it.
  function besideOf({ element, name }, held) {
    for (let box = parentOf(element); box && box !== document.body; box = parentOf(box)) {
      if (held.get(box) > 1) return '';
      const heading = box.querySelector('h1, h2, h3, h4, h5, h6, legend, caption, th');
      const words = clean((heading && !holds(element, heading) ? wordsOf(heading) : wordsOf(box)).replace(wordsOf(element) || '\0', ' ').replace(name || '\0', ' '));
      if (hasLetter(words)) return cut(words, MOST_BESIDE);
    }
    return '';
  }

  function tellApart(things) {
    const hot = things.filter((one) => one.hot);
    const alike = (key) => [...Map.groupBy(hot, key).values()];
    for (const group of alike(({ kind, name }) => `${kind}|${name}`)) {
      if (group.length < 2 && group[0].name) continue;
      // How many of them each box around them holds.
      const held = new Map();
      for (const { element } of group) for (let box = parentOf(element); box; box = parentOf(box)) held.set(box, (held.get(box) ?? 0) + 1);
      for (const one of group) one.of = isMapped ? (one.cell && !holds(one.element, one.cell.row.element) ? '' : titleOf(one, held, group.length < 2)) : besideOf(one, held);
    }
    const count = (group, what) => group.length > 1 && group.forEach((one, index) => (one.place ||= `the ${nth(index + 1)} of ${group.length}${what}`));
    for (const group of alike(({ kind, name, of }) => `${kind}|${name}|${of}`)) count(group, '');
    // Links of the same make under each other, such as the results of a search. A link inside a sentence is none of them.
    const isAlone = ({ parentElement: around }) => !(around && [...childNodes.call(around)].some(({ nodeType, data }) => nodeType === Node.TEXT_NODE && clean(data)));
    const links = hot.filter(({ kind, place, name, element }) => kind === 'link' && !place && name && isAlone(element));
    for (const group of Map.groupBy(links, ({ element, left }) => [Math.round(left / 4), element.className, element.parentElement?.tagName, element.parentElement?.className].join('|')).values()) {
      count(group, ' links');
    }
  }

  // Zero-regex typed OutcomeIR & rich dropdown/slider metadata for `vlive.outcome()`, keeping `vlive.result(...)` 100% string-valued.
  const selectOptionsGetter = Object.getOwnPropertyDescriptor(globalThis.HTMLSelectElement?.prototype ?? {}, 'options')?.get;
  const getAttrSafe = (el, k) => (el && el.nodeType === 1 ? Element.prototype.getAttribute.call(el, k) : null);
  function readOptionsOf(element) {
    if (!element || element.nodeType !== 1) return [];
    if (element.tagName === 'SELECT') {
      const raw = selectOptionsGetter ? selectOptionsGetter.call(element) : element.options;
      return raw && typeof raw[Symbol.iterator] === 'function'
        ? [...raw].map((opt) => clean(opt.text ?? opt.textContent)).filter(Boolean)
        : [];
    }
    if (fits(element, '[role=combobox], [role=listbox]')) {
      const roots = [element];
      for (const attr of ['aria-controls', 'aria-owns']) {
        const ref = getAttrSafe(element, attr);
        if (ref) for (const id of ref.split(' ')) if (id) roots.push(element.getRootNode()?.getElementById?.(id));
      }
      const items = roots.filter(Boolean).flatMap((r) => [...r.querySelectorAll('[role=option]')]);
      return [...new Set(items.map(wordsOf).filter(Boolean))];
    }
    return [];
  }
  function readSliderRangeOf(element) {
    const minRaw = parseFloat(element.min || getAttrSafe(element, 'aria-valuemin') || '0');
    const maxRaw = parseFloat(element.max || getAttrSafe(element, 'aria-valuemax') || '100');
    const stepStr = element.step || getAttrSafe(element, 'aria-valuestep') || '1';
    const stepNum = parseFloat(stepStr);
    const nowRaw = parseFloat(element.value ?? getAttrSafe(element, 'aria-valuenow') ?? '');
    const min = Number.isFinite(minRaw) ? minRaw : 0;
    const max = Number.isFinite(maxRaw) ? maxRaw : 100;
    return {
      min,
      max,
      step: stepStr === 'any' ? 0 : Number.isFinite(stepNum) && stepNum > 0 ? stepNum : 1,
      nowValue: Number.isFinite(nowRaw) ? nowRaw : (min + max) / 2,
    };
  }
  const emptyStateDelta = (target = '') => ({
    urlChanged: false,
    scrollChanged: false,
    valueChanged: false,
    domMutated: false,
    target,
    before: '',
    after: '',
    appeared: [],
    disappeared: [],
  });
  let lastDiff = null;
  let lastTypedOutcome = null;
  let lastAttempt = null;
  let lastStepMeta = { notices: [], changedControlIds: [], actedFormCleared: false, asyncRequestCount: 0 };
  let preNoticeTexts = new Set();
  let preFormSnapshots = new Map();
  let preResourceCount = 0;
  let isDragZoomEnabled = false;
  let isStructuredIOEnabled = false;
  const OUTCOME_NOTICE_SELECTOR = '[role=status], [role=alert], [aria-live], dialog[open], output';
  const ASYNC_INITIATOR_TYPES = new Set(['fetch', 'xmlhttprequest', 'beacon', 'ping']);
  function countAsyncResources() {
    const entries = typeof performance?.getEntriesByType === 'function' ? performance.getEntriesByType('resource') : [];
    let count = 0;
    for (const e of entries ?? []) {
      const t = String(e?.initiatorType ?? '').toLowerCase();
      if (ASYNC_INITIATOR_TYPES.has(t) && !(Number(e?.responseStatus) >= 400)) count += 1;
    }
    return count;
  }
  function classifyDomNotice(el, now, actedForm = null) {
    const text = clean(el?.innerText ?? el?.textContent ?? '').slice(0, 200);
    if (!text) return null;
    const rawRole = String(getAttrSafe(el, 'role') ?? '').toLowerCase();
    const role = rawRole || (el.tagName === 'DIALOG' ? 'dialog' : el.tagName === 'OUTPUT' ? 'status' : 'live');
    const scope = closestOf(el, 'form') ? 'form' : closestOf(el, 'dialog, [role=dialog]') ? 'dialog' : 'page';
    const inActedForm = Boolean(actedForm && (el === actedForm || holds(actedForm, el)));
    const hasErr = role === 'alert' || String(getAttrSafe(el, 'aria-invalid') ?? '').toLowerCase() === 'true';
    const kind = hasErr ? 'error' : 'info';
    return { scope, role, kind, text, inActedForm, timing: 'during_act', observedAt: now };
  }
  function formTextValues(form) {
    if (!form || form.nodeType !== 1) return [];
    const controls = typeof fieldsOf === 'function' ? [...(fieldsOf.call(form) ?? [])] : [...(form.querySelectorAll?.('input, textarea') ?? [])];
    return controls
      .filter((f) => f && f.nodeType === 1 && !NON_PERSONAL_INPUTS.has(String(getAttrSafe(f, 'type') ?? f.type ?? '').toLowerCase()) && !isPersonal(f))
      .map((f) => clean(f.value ?? ''))
      .filter(Boolean);
  }
  const TRANSIENT_CLASS_TOKENS = new Set(['hover', 'focus', 'focus-visible', 'focus-within']);
  const VISUAL_STATE_ATTRS = ['data-state', 'data-selected', 'data-checked'];
  const isVisualTrueVal = (v) => v === 'true' || v === '1' || STATE_CLASS_TOKENS.has(v);
  const UNSET_PSEUDO_CONTENT = new Set(['', 'none', 'normal', '""', "''"]);
  let visualBeforeByEl = new Map();
  let visualObserver = null;
  let observedVisualOld = new Map();
  function classTokensOf(rawClass) {
    return String(rawClass ?? '')
      .toLowerCase()
      .split(' ')
      .map((tok) => tok.trim())
      .filter((tok) => tok && !TRANSIENT_CLASS_TOKENS.has(tok));
  }
  function pseudoMarkOf(el) {
    if (!el || el.nodeType !== 1 || typeof getComputedStyle !== 'function') return '';
    const marks = [];
    for (const which of ['::before', '::after']) {
      try {
        const raw = String(getComputedStyle(el, which)?.content ?? '').trim();
        if (!UNSET_PSEUDO_CONTENT.has(raw)) marks.push(raw);
      } catch {}
    }
    return marks.join('|');
  }
  function dataStateSigOf(el) {
    return VISUAL_STATE_ATTRS.map((attr) => `${attr}=${String(getAttrSafe(el, attr) ?? '').trim().toLowerCase()}`).join(';');
  }
  function isVisualChosen(tokens, dataSig, pseudo) {
    if (pseudo) return true;
    if (tokens.some((tok) => STATE_CLASS_TOKENS.has(tok) || STATE_CLASS_TOKENS.has(tok.split('-').at(-1)) || STATE_CLASS_TOKENS.has(tok.split('_').at(-1)))) return true;
    for (const part of dataSig.split(';')) {
      const val = part.slice(part.indexOf('=') + 1);
      if (isVisualTrueVal(val)) return true;
    }
    return false;
  }
  function readVisualSnap(el) {
    const tokens = classTokensOf(getAttrSafe(el, 'class') ?? el?.className ?? '');
    const dataSig = dataStateSigOf(el);
    const pseudo = pseudoMarkOf(el);
    return {
      sig: `${tokens.join(' ')}||${dataSig}||${pseudo}`,
      marked: isVisualChosen(tokens, dataSig, pseudo),
    };
  }
  function captureVisualBaseline() {
    visualBeforeByEl = new Map();
    observedVisualOld = new Map();
    preNoticeTexts = new Set();
    preFormSnapshots = new Map();
    preResourceCount = countAsyncResources();
    lastStepMeta = { notices: [], changedControlIds: [], actedFormCleared: false, asyncRequestCount: 0 };
    for (const el of document.querySelectorAll?.(OUTCOME_NOTICE_SELECTOR) ?? []) {
      const t = clean(el.innerText ?? el.textContent ?? '');
      if (t) preNoticeTexts.add(t);
    }
    for (const form of document.querySelectorAll?.('form') ?? []) {
      const vals = formTextValues(form);
      if (vals.length) preFormSnapshots.set(form, vals);
    }
    for (const one of listed) {
      if (one?.element?.nodeType === 1 && !one.restless) visualBeforeByEl.set(one.element, readVisualSnap(one.element));
    }
    if (typeof MutationObserver === 'function' && (document.documentElement || document.body)) {
      if (!visualObserver) {
        visualObserver = new MutationObserver((records) => {
          for (const rec of records) {
            const el = rec?.target;
            if (!el || el.nodeType !== 1 || observedVisualOld.has(el)) continue;
            observedVisualOld.set(el, { attr: rec.attributeName, oldValue: rec.oldValue ?? '' });
          }
        });
      }
      visualObserver.disconnect?.();
      visualObserver.observe?.(document.documentElement || document.body, {
        subtree: true,
        attributes: true,
        attributeOldValue: true,
        attributeFilter: ['class', ...VISUAL_STATE_ATTRS],
      });
    }
  }
  function detectVisualToggleOutcome(arg) {
    if (visualObserver) {
      for (const rec of visualObserver.takeRecords?.() ?? []) {
        const el = rec?.target;
        if (el && el.nodeType === 1 && !observedVisualOld.has(el)) {
          observedVisualOld.set(el, { attr: rec.attributeName, oldValue: rec.oldValue ?? '' });
        }
      }
      visualObserver.disconnect?.();
    }
    const candidates = [];
    const targetId = arg?.on ?? lastAttempt?.onId ?? null;
    if (targetId) {
      const hit = listed.find((one) => idOf(one.element) === targetId);
      if (hit?.element) candidates.push(hit.element);
    }
    for (const [el] of visualBeforeByEl) if (!candidates.includes(el)) candidates.push(el);
    for (const [el] of observedVisualOld) if (!candidates.includes(el)) candidates.push(el);
    for (const el of candidates) {
      if (!el?.isConnected) continue;
      const item = listed.find((one) => one.element === el) ?? null;
      if (item?.restless) continue;
      let prev = visualBeforeByEl.get(el) ?? null;
      if (!prev && observedVisualOld.has(el)) {
        const oldRec = observedVisualOld.get(el);
        const oldTokens = oldRec.attr === 'class' ? classTokensOf(oldRec.oldValue) : classTokensOf(getAttrSafe(el, 'class') ?? '');
        const oldData = oldRec.attr !== 'class' ? `${oldRec.attr}=${String(oldRec.oldValue ?? '').trim().toLowerCase()}` : dataStateSigOf(el);
        prev = { sig: `${oldTokens.join(' ')}||${oldData}||`, marked: isVisualChosen(oldTokens, oldData, '') };
      }
      if (!prev) continue;
      const cur = readVisualSnap(el);
      if (cur.sig === prev.sig) continue;
      const dsLabel = el.dataset
        ? Object.entries(el.dataset)
            .filter(([k, v]) => v && !STATE_CLASS_TOKENS.has(k.toLowerCase()) && !isVisualTrueVal(String(v).toLowerCase()) && String(v).toLowerCase() !== 'false' && String(v) !== '0')
            .map(([, v]) => clean(String(v)))
            .filter(Boolean)
            .join(' ')
        : '';
      const rawLabel = clean(item?.name || item?.of || getAttrSafe(el, 'aria-label') || getAttrSafe(el, 'title') || el.textContent || dsLabel || '') || 'the item';
      const label = cut(rawLabel, MOST_NAME);
      const transition = !prev.marked && cur.marked
        ? { suffix: 'is marked now', before: 'unmarked', after: 'marked' }
        : prev.marked && !cur.marked
          ? { suffix: 'is no longer marked', before: 'marked', after: 'unmarked' }
          : { suffix: 'changed state', before: 'previous', after: 'updated' };
      return {
        prose: `the page changed: "${label}" ${transition.suffix}`,
        label,
        before: transition.before,
        after: transition.after,
        item,
      };
    }
    return null;
  }
  function recordTypedOutcome(raw = {}) {
    const status = raw.status === 'ok' || raw.status === 'refused' ? raw.status : 'noop';
    const d = raw.stateDelta && typeof raw.stateDelta === 'object' ? raw.stateDelta : emptyStateDelta(raw.target || '');
    lastTypedOutcome = {
      status,
      code: raw.code || (status === 'refused' ? 'REFUSED' : status === 'ok' ? 'OK' : 'NO_CHANGE'),
      ok: status !== 'refused',
      changed: status === 'ok',
      controlKind: typeof raw.controlKind === 'string' ? raw.controlKind : '',
      options: Array.isArray(raw.options) ? [...raw.options] : [],
      stateDelta: {
        urlChanged: Boolean(d.urlChanged),
        scrollChanged: Boolean(d.scrollChanged),
        valueChanged: Boolean(d.valueChanged),
        domMutated: Boolean(d.domMutated),
        target: typeof d.target === 'string' ? d.target : '',
        before: typeof d.before === 'string' ? d.before : '',
        after: typeof d.after === 'string' ? d.after : '',
        appeared: Array.isArray(d.appeared) ? [...d.appeared] : [],
        disappeared: Array.isArray(d.disappeared) ? [...d.disappeared] : [],
      },
      prose: typeof raw.prose === 'string' ? raw.prose : '',
    };
    return lastTypedOutcome;
  }
  function outcomeOf(givenProse) {
    const base = lastTypedOutcome ?? {
      status: 'noop',
      code: 'NO_CHANGE',
      ok: true,
      changed: false,
      controlKind: '',
      options: [],
      stateDelta: emptyStateDelta(),
      prose: '',
    };
    const prose = typeof givenProse === 'string' && givenProse ? givenProse : base.prose;
    return {
      ...base,
      options: [...base.options],
      stateDelta: { ...base.stateDelta, appeared: [...base.stateDelta.appeared], disappeared: [...base.stateDelta.disappeared] },
      ...(lastStepMeta.notices.length ? { notices: lastStepMeta.notices.map((n) => ({ ...n })) } : {}),
      ...(lastStepMeta.changedControlIds.length ? { changedControlIds: [...lastStepMeta.changedControlIds] } : {}),
      ...(lastStepMeta.actedFormCleared ? { actedFormCleared: true } : {}),
      ...(lastStepMeta.asyncRequestCount > 0 ? { asyncRequestCount: lastStepMeta.asyncRequestCount } : {}),
      ...(lastStepMeta.navigationOccurred ? { navigationOccurred: true } : {}),
      ...(lastStepMeta.nonFragmentUrlChanged ? { nonFragmentUrlChanged: true } : {}),
      ...(lastStepMeta.trustedOperationReceipt ? { trustedOperationReceipt: true } : {}),
      ...(lastStepMeta.targetValueBound ? { targetValueBound: true } : {}),
      ...(lastStepMeta.httpStatus >= 400 ? { httpStatus: lastStepMeta.httpStatus } : {}),
      prose,
    };
  }
  function isAttemptAlreadySet(mine, attempt) {
    if (!mine || !attempt || attempt.requestedValue === null || attempt.requestedValue === undefined) return false;
    const wanted = String(attempt.requestedValue).trim().toLowerCase();
    if (!wanted) return false;
    const rawVal = String(mine.value ?? '');
    if (mine.kind === 'dropdown' || mine.kind === 'list') {
      const head = rawVal.split('; ')[0] ?? '';
      const colon = head.indexOf(': ');
      const chosen = colon >= 0 ? head.slice(colon + 2) : head;
      return chosen.trim().toLowerCase() === wanted;
    }
    if (rawVal.trim().toLowerCase() === wanted) return true;
    const [numNow, numWanted] = [Number(rawVal), Number(wanted)];
    return rawVal.trim() !== '' && Number.isFinite(numNow) && Number.isFinite(numWanted) && numNow === numWanted;
  }
  const withoutCursor = (now) =>
    String(now ?? '')
      .split('; ')
      .filter((part) => part && part !== 'has the cursor')
      .join('; ');
  function recordStructuredDiff(mine, oldMine, fresh, gone, baseSaid, changedControlIds = []) {
    const labelOfItem = (item) => (item ? item.name || item.of || called(item) : '');
    const stateSummary = (item) => (item ? item.value || withoutCursor(item.now) || item.name || '' : '');
    const appeared = [...new Set(fresh.map(labelOfItem).filter(Boolean))];
    const disappeared = [...new Set(gone.map(labelOfItem).filter(Boolean))];
    const valueChanged = Boolean(
      mine &&
        oldMine &&
        (mine.value !== oldMine.value || mine.name !== oldMine.name || withoutCursor(mine.now) !== withoutCursor(oldMine.now)),
    );
    const otherChanged = baseSaid.slice(1).some(Boolean);
    const domMutated = Boolean(baseSaid.some(Boolean) || fresh.length || gone.length);
    const substantiveMutated = Boolean(valueChanged || otherChanged || fresh.length || gone.length);
    lastDiff = {
      mineItem: mine || null,
      target: labelOfItem(mine),
      before: stateSummary(oldMine),
      after: stateSummary(mine),
      valueChanged,
      domMutated,
      substantiveMutated,
      appeared,
      disappeared,
      changedControlIds: [...new Set(changedControlIds.filter(Boolean))],
    };
    installVliveOutcomeHooks();
  }
  const stripUrlFragment = (u) => { const s = String(u ?? ''); const h = s.indexOf('#'); return h >= 0 ? s.slice(0, h) : s; };
  function finalizeDomOutcome(prose, wasSnap, arg) {
    const rawUrlChanged = Boolean(wasSnap && wasSnap.address !== location.href);
    const nonFragmentUrlChanged = Boolean(wasSnap && stripUrlFragment(wasSnap.address) !== stripUrlFragment(location.href));
    const urlChanged = arg?.submitCancelled ? nonFragmentUrlChanged : rawUrlChanged;
    const diff = lastDiff;
    const domMutated = Boolean(diff?.domMutated || (prose !== 'nothing changed' && !rawUrlChanged));
    const mine = diff?.mineItem ?? null;
    const liveItem =
      (mine && listed.find((item) => idOf(item.element) === mine.id)) ||
      (lastAttempt?.onId && listed.find((item) => idOf(item.element) === lastAttempt.onId)) ||
      null;
    const controlKind = mine?.kind || liveItem?.kind || lastAttempt?.controlKind || '';
    const options = (controlKind === 'dropdown' || controlKind === 'list') && liveItem?.element ? readOptionsOf(liveItem.element) : [];
    const stateDelta = {
      urlChanged,
      nonFragmentUrlChanged,
      scrollChanged: Boolean(arg?.first),
      valueChanged: Boolean(diff?.valueChanged),
      domMutated,
      target: diff?.target || lastAttempt?.targetName || '',
      before: diff?.before || '',
      after: diff?.after || '',
      appeared: diff?.appeared ? [...diff.appeared] : [],
      disappeared: diff?.disappeared ? [...diff.disappeared] : [],
    };
    if (!urlChanged && !diff?.substantiveMutated && isAttemptAlreadySet(mine ?? liveItem, lastAttempt)) {
      return recordTypedOutcome({ status: 'noop', code: 'ALREADY_SET', controlKind, options, stateDelta: { ...stateDelta, domMutated: false }, prose });
    }
    if (urlChanged && !diff?.domMutated) return recordTypedOutcome({ status: 'ok', code: 'NAVIGATED', controlKind: 'page', options: [], stateDelta, prose });
    if (urlChanged || domMutated) return recordTypedOutcome({ status: 'ok', code: 'OK', controlKind, options, stateDelta, prose });
    return recordTypedOutcome({ status: 'noop', code: arg?.submitCancelled ? 'SUBMIT_CANCELLED' : 'NO_CHANGE', controlKind, options, stateDelta, prose });
  }
  function syncSnapshotResult(snap) {
    lastDiff = null;
    const is = state();
    const earlier = Array.isArray(snap?.controls) ? snap.controls.filter((c) => c.kind !== 'page') : (was?.things ?? []);
    const words = differences(earlier, is.things, null);
    const prose = words ? `the page changed: ${words}` : 'nothing changed';
    finalizeDomOutcome(prose, was, null);
    lastAttempt = null;
    return prose;
  }
  function installVliveOutcomeHooks() {
    const v = globalThis.vlive;
    if (!v || v.__ioHooked) return;
    v.__ioHooked = true;
    v.outcome = outcomeOf;
    const rawBefore = v.before;
    if (typeof rawBefore === 'function') {
      v.before = (...args) => {
        const res = rawBefore(...args);
        captureVisualBaseline();
        return res;
      };
    }
    const rawLook = v.look;
    v.look = (fixes = []) => {
      const list = Array.isArray(fixes) ? fixes : Object.keys(fixes || {}).filter((k) => fixes[k]);
      const fixSet = new Set(list);
      isDragZoomEnabled = fixSet.has('dragZoom');
      isStructuredIOEnabled = fixSet.has('structuredIO');
      isGamePlayEnabled = fixSet.has('gamePlay');
      const out = rawLook(list);
      if ((isStructuredIOEnabled || isDragZoomEnabled) && Array.isArray(out?.controls)) {
        const byId = new Map(listed.map((one) => [idOf(one.element), one]));
        for (const ctrl of out.controls) {
          const one = byId.get(ctrl.id);
          if (!one?.element) continue;
          if (ctrl.kind === 'dropdown' || ctrl.kind === 'list') ctrl.options = readOptionsOf(one.element);
          else if (ctrl.kind === 'slider') ctrl.range = readSliderRangeOf(one.element);
          if (isPersonal(one.element)) ctrl.isPersonal = true;
        }
      }
      return out;
    };
    const rawResult = v.result;
    v.result = async (arg, label) => {
      if (arg && typeof arg === 'object' && !('page' in arg) && ('controls' in arg || Array.isArray(arg) || typeof label === 'string')) {
        return syncSnapshotResult(arg);
      }
      if (arg?.selectAll) {
        lastAttempt = null;
        recordTypedOutcome(arg.selectAll);
        return arg.selectAll.prose;
      }
      const wasSnap = was;
      lastDiff = null;
      let prose = await rawResult(arg);
      const isNew = arg?.page !== performance.timeOrigin;
      let actedForm = null;
      const wantedFormId = Number(arg?.actedFormId) || 0;
      if (wantedFormId > 0) {
        for (const [f] of preFormSnapshots) {
          if (idOf(f) === wantedFormId) { actedForm = f; break; }
        }
        if (!actedForm) {
          for (const f of document.querySelectorAll?.('form') ?? []) {
            if (idOf(f) === wantedFormId) { actedForm = f; break; }
          }
        }
      } else if (v.__lastActedForm?.nodeType === 1) {
        actedForm = v.__lastActedForm;
      }
      v.__lastActedForm = null;
      const mergedNotices = [];
      const seenNoticeTexts = new Set();
      for (const item of Array.isArray(arg?.notices) ? arg.notices : []) {
        if (item?.text && !seenNoticeTexts.has(item.text)) {
          seenNoticeTexts.add(item.text);
          mergedNotices.push(item);
        }
      }
      if (!isNew) {
        const nowTs = Date.now();
        for (const el of document.querySelectorAll?.(OUTCOME_NOTICE_SELECTOR) ?? []) {
          const item = classifyDomNotice(el, nowTs, actedForm);
          if (!item || preNoticeTexts.has(item.text) || seenNoticeTexts.has(item.text)) continue;
          seenNoticeTexts.add(item.text);
          mergedNotices.push(item);
          if (mergedNotices.length >= 6) break;
        }
      }
      let actedFormCleared = false;
      if (!isNew && arg?.submitAttempted && actedForm) {
        const prevVals = preFormSnapshots.get(actedForm) ?? [];
        if (prevVals.length > 0 && (!actedForm.isConnected || !isShown(actedForm) || formTextValues(actedForm).length === 0)) {
          actedFormCleared = true;
        }
      }
      const asyncRequestCount = Math.max(
        Number(arg?.asyncRequestCount) || 0,
        !isNew ? Math.max(0, countAsyncResources() - preResourceCount) : 0,
      );
      const navHttpStatus = isNew ? (Number(globalThis.performance?.getEntriesByType?.('navigation')?.[0]?.responseStatus) || 0) : 0;
      const subVals = Array.isArray(arg?.submittedValues) ? arg.submittedValues : [];
      const hasErrNotice = mergedNotices.some((n) => n.kind === 'error') || (isNew && Boolean(document.querySelector?.('[role=alert]')));
      let trustedOperationReceipt = Boolean(arg?.trustedOperationReceipt && navHttpStatus < 400 && !hasErrNotice);
      if (!trustedOperationReceipt && navHttpStatus < 400 && !hasErrNotice) {
        for (const el of document.querySelectorAll?.('[data-vlive-operation-receipt]') ?? []) {
          const val = clean(getAttrSafe(el, 'data-vlive-operation-receipt') ?? '');
          if (!val) continue;
          if (subVals.length > 0) {
            const txt = clean(el?.innerText ?? el?.textContent ?? '').toLowerCase();
            if (!txt || !subVals.some((v) => txt.includes(String(v).toLowerCase()))) continue;
          }
          trustedOperationReceipt = true;
          break;
        }
      }
      let targetValueBound = Boolean(!isNew && arg?.targetValueBound);
      if (!targetValueBound && subVals.length > 0) {
        if (isNew) {
          targetValueBound = trustedOperationReceipt;
        } else {
          targetValueBound = mergedNotices.some((n) => n.inActedForm && n.kind !== 'error' && subVals.some((v) => n.text.toLowerCase().includes(String(v).toLowerCase())));
        }
      }
      const nonFragmentUrlChanged = isNew || Boolean(wasSnap && stripUrlFragment(wasSnap.address) !== stripUrlFragment(location.href));
      if (isNew) {
        visualObserver?.disconnect?.();
        recordTypedOutcome({
          status: navHttpStatus >= 400 ? 'refused' : 'ok',
          code: navHttpStatus >= 400 ? 'HTTP_ERROR' : 'NAVIGATED',
          controlKind: 'page',
          options: [],
          stateDelta: { ...emptyStateDelta(document.title || ''), urlChanged: true, nonFragmentUrlChanged: true, scrollChanged: Boolean(arg?.first), domMutated: true, after: location.href || '' },
          prose,
        });
      } else if (arg?.dy) {
        visualObserver?.disconnect?.();
        const is = state();
        const moved = is.areas.find(({ id, now }) => wasSnap?.areas?.some((area) => area.id === id && area.now !== now));
        recordTypedOutcome({
          status: moved ? 'ok' : 'noop',
          code: moved ? 'SCROLLED' : 'SCROLL_AT_BOUND',
          controlKind: 'scroll area',
          options: [],
          stateDelta: { ...emptyStateDelta(), scrollChanged: Boolean(moved), after: moved?.now || '' },
          prose,
        });
      } else {
        if (prose === 'nothing changed') {
          const visualToggle = detectVisualToggleOutcome(arg);
          if (visualToggle) {
            prose = visualToggle.prose;
            lastDiff = {
              mineItem: visualToggle.item ?? lastDiff?.mineItem ?? null,
              target: visualToggle.label,
              before: visualToggle.before,
              after: visualToggle.after,
              valueChanged: true,
              domMutated: true,
              substantiveMutated: true,
              appeared: [],
              disappeared: [],
              changedControlIds: visualToggle.item?.element ? [idOf(visualToggle.item.element)] : [],
            };
          }
        } else {
          visualObserver?.disconnect?.();
        }
        finalizeDomOutcome(prose, wasSnap, arg);
      }
      lastStepMeta = {
        notices: mergedNotices,
        changedControlIds: lastDiff?.changedControlIds ?? [],
        actedFormCleared,
        asyncRequestCount,
        navigationOccurred: isNew,
        nonFragmentUrlChanged,
        trustedOperationReceipt,
        targetValueBound,
        ...(navHttpStatus >= 400 ? { httpStatus: navHttpStatus } : {}),
      };
      lastAttempt = null;
      return prose;
    };
  }
  globalThis.__vliveInstallHooks = installVliveOutcomeHooks;
  globalThis.__vliveDragZoom = () => isDragZoomEnabled;
  globalThis.__vliveOutcome = outcomeOf;
  globalThis.__vliveRecordOutcome = recordTypedOutcome;
  globalThis.__vliveSetAttempt = (attempt) => {
    lastAttempt = attempt;
    captureVisualBaseline();
  };
  globalThis.__vliveOptionsOf = readOptionsOf;
  globalThis.__vliveControlForElement = (el) => listed.find((one) => one.element === el) ?? null;
  if (typeof queueMicrotask === 'function') queueMicrotask(installVliveOutcomeHooks);

  // Structural W3C HTML5, WAI-ARIA 1.2, and URL action/disclosure classification (zero natural-language regexes).
  const attrOf = (el, k) => (el && el.nodeType === 1 ? clean(Element.prototype.getAttribute.call(el, k)) : '');
  const FORM_METHODS = new Set(['get', 'post', 'dialog']);
  function resolveFormOwner(el) {
    if (!el || el.nodeType !== 1) return null;
    const raw = 'form' in el ? el.form : fits(el, 'button, input, select, textarea') ? closestOf(el, 'form') : null;
    return raw && raw.nodeType === 1 && raw.tagName === 'FORM' ? raw : null;
  }
  function controlTypeOf(el, formEl) {
    if (!el || el.nodeType !== 1) return '';
    const tag = el.tagName;
    const raw = attrOf(el, 'type').toLowerCase();
    if (tag === 'BUTTON') return raw === 'button' || raw === 'reset' || raw === 'submit' ? raw : formEl ? 'submit' : 'button';
    if (tag === 'INPUT') return raw || String(el.type || 'text').toLowerCase();
    if (tag === 'SELECT') return el.multiple || attrOf(el, 'multiple') !== '' || el.type === 'select-multiple' ? 'select-multiple' : 'select-one';
    if (tag === 'TEXTAREA') return 'textarea';
    return '';
  }
  function defaultFormSubmitterOf(formEl) {
    for (const cand of formEl?.querySelectorAll?.('button, input') ?? []) {
      if (!cand || cand.nodeType !== 1 || cand.disabled || attrOf(cand, 'disabled') !== '') continue;
      const ct = controlTypeOf(cand, formEl);
      if (ct === 'submit' || ct === 'image') return cand;
    }
    return null;
  }
  function formMethodOf(el, formEl) {
    if (!formEl) return '';
    const sub = controlTypeOf(el, formEl) === 'submit' || controlTypeOf(el, formEl) === 'image' ? el : defaultFormSubmitterOf(formEl);
    const override = (attrOf(sub, 'formmethod') || String(sub?.formMethod ?? '')).trim().toLowerCase();
    if (FORM_METHODS.has(override)) return override;
    const raw = attrOf(formEl, 'method').toLowerCase() || (typeof formEl.method === 'string' ? formEl.method.toLowerCase() : '');
    return FORM_METHODS.has(raw) ? raw : 'get';
  }
  function formActionOf(el, formEl) {
    if (!formEl) return '';
    const sub = controlTypeOf(el, formEl) === 'submit' || controlTypeOf(el, formEl) === 'image' ? el : defaultFormSubmitterOf(formEl);
    const subHas = Boolean(sub && (typeof sub.hasAttribute === 'function' ? sub.hasAttribute('formaction') : Boolean(sub.formAction)));
    if (subHas) return String(sub.formAction || attrOf(sub, 'formaction') || '').trim();
    const formHas = Boolean(typeof formEl.hasAttribute === 'function' ? formEl.hasAttribute('action') : Boolean(formEl.action));
    return formHas ? String(formEl.action || attrOf(formEl, 'action') || '').trim() : '';
  }
  const isDecorativeSvg = (one) =>
    one.kind === 'drawing' &&
    Boolean(one.element) &&
    fits(one.element, 'svg') &&
    (attrOf(one.element, 'aria-hidden').toLowerCase() === 'true' ||
      ['presentation', 'none'].includes(attrOf(one.element, 'role').toLowerCase()));
  const INTERSTITIAL_IDS = new Set(['proceed-button', 'advancedbutton', 'exceptiondialogbutton', 'ssl-override', 'bypass-warning']);
  const EXTERNAL_SCHEMES = ['mailto:', 'tel:', 'javascript:', 'blob:', 'data:'];
  const ACTION_QUERY_KEYS = new Set(['op', 'do', 'act', 'action', 'cmd', 'method', 'task']);
  const NON_TEXT_INPUT_TYPES = new Set(['hidden', 'submit', 'button', 'reset', 'image', 'checkbox', 'radio', 'range', 'color', 'file']);
  const MERIDIEM_TOKENS = new Set(['am', 'pm', 'a.m', 'p.m', 'am.', 'pm.', 'a.m.', 'p.m.']);
  const OPENS = '[aria-expanded]:not([onclick]), [aria-haspopup]:not([aria-haspopup=false], [onclick]), [role=tablist] [role=tab], [role=tab][aria-controls], [role=combobox], [role=option]:not(button, [onclick]), summary';
  // The parts of a page that open under their headings, whatever those say.
  const PARTS = ':is(h1, h2, h3, h4, h5, h6) [aria-expanded]';

  function formElementsOf(formEl) {
    if (!formEl || formEl.nodeType !== 1) return [];
    try {
      const raw = typeof fieldsOf === 'function' ? fieldsOf.call(formEl) : formEl.elements;
      if (raw && typeof raw[Symbol.iterator] === 'function') return Array.from(raw);
    } catch {}
    return Array.from(formEl.querySelectorAll?.('input, select, textarea, button') ?? []);
  }

  function computeFormSig(formEl) {
    const els = formElementsOf(formEl);
    if (!els.length) return '';
    const parts = els.map((el) => {
      if (!el || el.nodeType !== 1) return '';
      const t = attrOf(el, 'type').toLowerCase() || String(el.type || el.tagName || '').toLowerCase();
      const nm = attrOf(el, 'name') || String(el.name || '');
      const val = isPersonal(el) ? String(Boolean(el.value)) : String(el.value !== undefined ? el.value : attrOf(el, 'value'));
      return `${t}:${nm}=${val}:${Boolean(el.checked)}:${Number(el.selectedIndex ?? -1)}`;
    });
    return fnvSig(parts.join('\u001e'));
  }

  function isCurrencyCp(cp) {
    return (
      cp === 0x24 ||
      (cp >= 0xa2 && cp <= 0xa5) ||
      cp === 0x058f ||
      cp === 0x060b ||
      (cp >= 0x09f2 && cp <= 0x09f3) ||
      cp === 0x0e3f ||
      (cp >= 0x20a0 && cp <= 0x20cf) ||
      cp === 0xfdfc ||
      cp === 0xfe69 ||
      cp === 0xff04 ||
      (cp >= 0xffe0 && cp <= 0xffe6)
    );
  }

  function hasCurrencySymbol(words) {
    for (const part of words) {
      for (const ch of String(part ?? '')) {
        if (isCurrencyCp(ch.codePointAt(0) ?? 0)) return true;
      }
    }
    return false;
  }

  function hasSensitiveField(form) {
    return formElementsOf(form).some((f) => f?.nodeType === 1 && (attrOf(f, 'type').toLowerCase() === 'file' || isPersonal(f)));
  }

  function elementActsByStructure(element) {
    if (!element || element.nodeType !== 1 || fits(element, PARTS)) return false;
    if (INTERSTITIAL_IDS.has(attrOf(element, 'id').toLowerCase())) return true;
    if (fits(element, 'input') && attrOf(element, 'type').toLowerCase() === 'file') return true;
    const href = attrOf(element, 'href').toLowerCase();
    if (href && EXTERNAL_SCHEMES.some((scheme) => href.startsWith(scheme))) return true;
    const form = resolveFormOwner(element);
    if (!form) return false;
    const cType = controlTypeOf(element, form);
    if (!SUBMIT_INPUT_TYPES.has(cType)) return false;
    return formMethodOf(element, form) === 'post' || hasSensitiveField(form);
  }

  function hasActionQueryKey(search) {
    const raw = String(search ?? '');
    const q = raw.startsWith('?') ? raw.slice(1) : raw;
    if (!q) return false;
    for (const pair of q.split('&')) {
      if (!pair) continue;
      const eq = pair.indexOf('=');
      const key = (eq === -1 ? pair : pair.slice(0, eq)).trim().toLowerCase();
      if (ACTION_QUERY_KEYS.has(key)) return true;
    }
    return false;
  }

  // A time, a day or the number of a page is one choice of several.
  function isNumericOrTimeChoice(name) {
    const s = String(name ?? '').trim();
    if (!s) return false;
    if (s.length <= 3 && [...s].every(isAsciiDigit)) return true;
    const colon = s.indexOf(':');
    if (colon < 1 || colon > 2 || s.length < colon + 3) return false;
    const hh = s.slice(0, colon);
    const mm = s.slice(colon + 1, colon + 3);
    if (![...hh].every(isAsciiDigit) || ![...mm].every(isAsciiDigit)) return false;
    const rest = s.slice(colon + 3).trim().toLowerCase();
    return rest === '' || MERIDIEM_TOKENS.has(rest);
  }

  function isForSearch(element) {
    if (!element || element.nodeType !== 1) return false;
    if (fits(element, 'input[type=search], [role=searchbox]')) return true;
    if (attrOf(element, 'enterkeyhint').toLowerCase() === 'search') return true;
    const isLabeledTextarea = () => element.tagName === 'TEXTAREA' && Boolean(nameOf(element, 'text field'));
    if (closestOf(element, '[role=search], search')) return !isLabeledTextarea();
    if (attrOf(element, 'name').toLowerCase() === 'q') return !isLabeledTextarea();
    return false;
  }

  function isSearch(form) {
    if (!form || form.nodeType !== 1) return false;
    const method = formMethodOf(null, form) || 'get';
    if (method !== 'get' || hasSensitiveField(form)) return false;
    if (closestOf(form, '[role=search], search')) return true;
    const parts = formElementsOf(form).filter((p) => p && p.nodeType === 1);
    const hasExplicitAction = typeof form.hasAttribute === 'function' ? form.hasAttribute('action') : Boolean(attrOf(form, 'action'));
    if (!hasExplicitAction && !parts.some((p) => fits(p, 'input[type=search], [role=searchbox]'))) return false;
    if (!parts.some(isForSearch)) return false;
    let textInputs = 0;
    for (const p of parts) {
      if (p.tagName === 'TEXTAREA') {
        if (nameOf(p, 'text field')) return false;
        textInputs += 1;
      } else if (p.tagName === 'INPUT') {
        const t = attrOf(p, 'type').toLowerCase() || String(p.type || 'text').toLowerCase();
        if (t === 'email' || t === 'tel') return false;
        if (!NON_TEXT_INPUT_TYPES.has(t)) textInputs += 1;
      }
    }
    return textInputs <= 2;
  }

  function hasInlineChangeHandler(node) {
    if (!node || node.nodeType !== 1) return false;
    return Boolean(
      attrOf(node, 'onchange') ||
      attrOf(node, 'oninput') ||
      typeof node.onchange === 'function' ||
      typeof node.oninput === 'function' ||
      (typeof node.hasAttribute === 'function' && (node.hasAttribute('onchange') || node.hasAttribute('oninput'))),
    );
  }

  function autoSubmits(el) {
    if (!el || el.nodeType !== 1) return false;
    const formEl = resolveFormOwner(el);
    return hasInlineChangeHandler(el) || Boolean(formEl && hasInlineChangeHandler(formEl));
  }

  // A link leads to a page, or to a place on this one. What a script does with it can't be told.
  function isLeading(link) {
    if (
      !fits(
        link,
        'a[href]:not([onclick], [download], [data-turbo-method], [hx-post], [hx-delete], [hx-put], [hx-patch], [data-confirm], [role=button], [role^=menuitem])',
      ) ||
      !HTTP_PROTOCOLS.has(link.protocol)
    ) {
      return false;
    }
    const dm = attrOf(link, 'data-method').toLowerCase();
    if (dm && dm !== 'get') return false;
    const address = (link.getAttribute('href') ?? '').trim();
    if (address === '' || address.startsWith('#')) return address.length > 1 && Boolean(document.getElementById(address.slice(1)));
    return !hasActionQueryKey(link.search);
  }

  function controlsCollapsedTarget(element) {
    const targetId = splitWhitespace(attrOf(element, 'aria-controls'))[0];
    if (!targetId) return false;
    const target = element.getRootNode?.()?.getElementById?.(targetId) ?? document.getElementById?.(targetId);
    return Boolean(target && !isShown(target));
  }

  function onlyShows(element, name, one = null) {
    if (elementActsByStructure(element)) return false;
    const words = [name, clean(element.ariaLabel ?? attrOf(element, 'aria-label')), attrOf(element, 'title')].filter(Boolean);
    if (isLeading(element)) return true;
    if (fits(element, PARTS)) return true;
    if (hasCurrencySymbol(words)) return false;
    const formEl = resolveFormOwner(element);
    const ov = currentOverlay === undefined ? windowOverEl() : currentOverlay;
    if (ov && holds(ov, element) && !formEl) return true;
    if (isGamePlayEnabled && one?.cell?.grid?.isGameBoard && !formEl) return true;
    const cType = controlTypeOf(element, formEl);
    if (formEl && SUBMIT_INPUT_TYPES.has(cType) && !attrOf(element, 'onclick') && typeof element.onclick !== 'function') {
      return isSearch(formEl) && formMethodOf(element, formEl) === 'get';
    }
    return fits(element, OPENS) || controlsCollapsedTarget(element) || isNumericOrTimeChoice(name);
  }

  const HIGH_RISK_DATA = new Set(['commit', 'irreversible_commit', 'destructive_delete', 'security_bypass']);

  // What job_check.mjs has to know. A box in a form does nothing before the form is sent, but Enter in it sends the form.
  function guardOf(one, name) {
    const { element, kind, isBack } = one;
    if (kind === 'drawing' || kind === 'cell') return { asks: false };
    const formEl = resolveFormOwner(element);
    if (hasFieldKind(kind)) return { enter: (formEl ? isSearch(formEl) : isForSearch(element)) ? 'shows' : 'asks' };
    const enter = isField(kind) && formEl && fits(element, 'input') ? { enter: isSearch(formEl) ? 'shows' : 'asks' } : {};
    if (CHOICE_BOX_KINDS.has(kind)) {
      const boxAsks = formEl ? (autoSubmits(element) && !isSearch(formEl)) : (fits(element, '[role=switch]') || autoSubmits(element));
      return { asks: boxAsks, ...enter };
    }
    if (SELECT_KINDS.has(kind) && formEl && autoSubmits(element) && !isSearch(formEl)) {
      return { asks: true, ...enter };
    }
    if (isField(kind) || kind === 'scroll area') return enter;
    const asks = !isBack && !onlyShows(element, name, one);
    if (!asks) return { asks: false };
    const explicitAttr =
      attrOf(element, 'data-asks').toLowerCase() === 'true' ||
      attrOf(element, 'data-requires-confirmation').toLowerCase() === 'true' ||
      attrOf(element, 'data-is-purchase').toLowerCase() === 'true' ||
      Boolean(attrOf(element, 'data-price-amount').trim()) ||
      HIGH_RISK_DATA.has(attrOf(element, 'data-risk').toLowerCase());
    const words = [name, clean(element?.ariaLabel ?? attrOf(element, 'aria-label')), attrOf(element, 'title')].filter(Boolean);
    const defaultAsks = !explicitAttr && !elementActsByStructure(element) && !hasCurrencySymbol(words);
    return defaultAsks ? { asks: true, defaultAsks: true } : { asks: true };
  }

  // The model needs seconds for its answer, and the page doesn't wait.
  function isAsListed(one) {
    const { element, kind, isBack } = one;
    if (kind === 'cell' || kind === 'drawing') return Boolean(element.isConnected);
    const name = isBack ? one.name : cut(nameOf(element, kind) || (kind === 'link' ? leadsTo(element) : ''), MOST_NAME);
    const { asks, enter } = guardOf(one, name);
    return enter === one.enter && Boolean(asks) === Boolean(one.asks) && name === one.name;
  }

  const goes = (area) => {
    const inUnits = (points) => Math.round((points * VIEW) / innerHeight);
    const below = inUnits(area.scrollHeight - area.clientHeight - area.scrollTop);
    return [below > 1 && `more below (dy ${below} to the end)`, inUnits(area.scrollTop) > 1 && 'more above'].filter(Boolean).join(', ');
  };
  const isHeld = (area, { element }) => area === root() || holds(area, element);
  const namesOf = (things) => [...new Set(things.map(({ name }) => name).filter((name) => name && name.length <= 60))];

  // What the model gets: all that is in sight, and of the rest what is nearest.
  function chosenFrom(things) {
    const inSight = things.filter(({ out }) => !out);
    const kept = new Set([...inSight.filter(({ hot }) => hot), ...inSight.filter(({ hot }) => !hot)].slice(0, MOST_SEEN));
    const middleY = innerHeight / 2;
    const away = things.filter(({ out }) => out).sort((a, b) => Math.abs(a.top - middleY) - Math.abs(b.top - middleY));
    let letters = MOST_LETTERS_BEYOND;
    for (const one of away.slice(0, MOST_BEYOND)) {
      letters -= one.name.length + one.now.length + one.of.length;
      if (letters < 0) break;
      kept.add(one);
    }
    const hasClosedDlg = document.querySelectorAll('dialog:not([open])').length > 0;
    const formSigCache = new Map();
    for (const one of kept) {
      const el = one.element;
      if (attrOf(el, 'aria-pressed')) one.toggle = true;
      if (one.kind === 'link' && el) one.href = String(attrOf(el, 'href') || el.href || '');
      const inNav = Boolean(el?.nodeType === 1 && closest.call(el, 'nav, [role=navigation]'));
      if (one.hot) {
        const formEl = resolveFormOwner(el);
        one.inForm = Boolean(formEl);
        one.controlType = controlTypeOf(el, formEl);
        one.formMethod = formMethodOf(el, formEl);
        const fa = formActionOf(el, formEl);
        if (fa) one.formAction = fa;
        if (formEl) {
          if (!formSigCache.has(formEl)) formSigCache.set(formEl, computeFormSig(formEl));
          const fs = formSigCache.get(formEl);
          if (fs) one.formSig = fs;
        }
        one.inNav = inNav;
      } else if (inNav) {
        one.inNav = true;
      }
      if (el?.nodeType === 1 && closest.call(el, 'dialog, [role=dialog], [role=alertdialog]')) one.inDialog = true;
      else if (hasClosedDlg) one.hasClosedDialog = true;
    }
    return ['', 'below', 'above'].flatMap((side) => things.filter((one) => one.out === side && kept.has(one) && !isDecorativeSvg(one)));
  }

  // What keeps changing while nobody does a step. It must neither count as the result of one nor call off a yes.
  const changes = new Map();
  let changedAt = 0;
  let steppedAt = 0;
  let isStepping = false;
  let restless = new Set();
  function findRestless() {
    restless = new Set();
    for (const [element, { times }] of changes) {
      if (times < RESTLESS_AFTER || !element.isConnected) continue;
      for (const part of children.call(element)) restless.add(part);
      for (let one = element; one && !restless.has(one); one = parentOf(one)) restless.add(one);
    }
  }
  if (typeof MutationObserver !== 'undefined') {
    new MutationObserver((records) => {
      const now = performance.now();
      if (changes.size > MOST_CHANGES) changes.clear();
      for (const element of new Set(records.map(({ target }) => (target.nodeType === Node.ELEMENT_NODE ? target : target.parentElement)))) {
        if (!element) continue;
        const { times, at } = changes.get(element) ?? { times: 0, at: -Infinity };
        if (times < RESTLESS_AFTER) changedAt = now;
        if (!isStepping && now - at > 2 * QUIET_MS) changes.set(element, { times: times + 1, at: now });
      }
    }).observe(document, { subtree: true, childList: true, characterData: true, attributes: true });
  }
  globalThis.addEventListener?.('input', () => (changedAt = performance.now()), true);

  const ids = new WeakMap();
  let last = 0;
  const idOf = (element) => ids.get(element) ?? (ids.set(element, (last += 1)), last);

  let listed = [];
  let listedCells = [];
  let cursor = null;
  const isCursorThere = () => focused() === cursor;
  const letterFor = (n) => (n > 26 ? letterFor(Math.floor((n - 1) / 26)) : '') + String.fromCharCode(65 + ((n - 1) % 26));

  function numbered(grid, from) {
    let n = from;
    for (const head of grid.heads) {
      n += 1;
      listedCells.push({ n, element: head.element, kind: 'cell', name: grid.columns[head.column], of: 'the head of the table', out: grid.element ? (spotOf(head.element)?.out ?? '') : '', grid: idOf(grid.element), hot: true });
      head.n = n;
    }
    const outOf = ({ element }) => (element && placeOf(element)?.out) || '';
    for (const row of [...grid.rows].sort((a, b) => Boolean(outOf(a)) - Boolean(outOf(b)))) {
      const out = outOf(row);
      for (const cell of row.cells) {
        if (cell.thing || listedCells.length >= MOST_CELLS) continue;
        n += 1;
        listedCells.push({ n, element: cell.element, kind: 'cell', name: shownIn(cell.element), of: whereOf(grid, row, cell.column), out, grid: idOf(grid.element), hot: true });
        cell.n = n;
      }
    }
    return n;
  }

  const plainGrid = ({ columns, hasHead, isWeek, heads, rows, kind }) => ({
    isWeek,
    columns,
    heads: heads.map(({ column, n }) => ({ column, n })),
    hasHead,
    kind,
    rows: rows.map(({ name, element, cells }) => ({
      name,
      out: (element && placeOf(element)?.out) || '',
      cells: cells.map((cell) => ({ column: cell.column, wide: cell.element.colSpan > 1 ? cell.element.colSpan : undefined, deep: cell.element.rowSpan > 1 ? cell.element.rowSpan : undefined, n: cell.n ?? cell.thing?.n, tag: cell.thing?.tag, text: shownIn(cell.element), held: cell.held?.every(({ n }) => n) ? cell.held.map(({ n }) => n) : undefined, colour: kind === 'board' ? (colourOf(cell.element) || undefined) : undefined, isMarked: isMarkedCell(cell.element) || undefined, restless: restless.has(cell.element) || undefined })),
    })),
  });

  const plainCell = ({ element, hot, ...one }) => {
    const { left, top, width, height } = rectOf(element);
    return { ...one, id: idOf(element), now: '', value: '', place: '', x: Math.round(left + width / 2), y: Math.round(top + height / 2), w: Math.round(width), h: Math.round(height), box: [left, top, width, height].map(Math.round) };
  };

  const plain = ({ element, left, top, width, height, hot, isBack, rect, cell, grid, card, ...one }) => ({
    ...one,
    ...(cell && { cell: { grid: idOf(cell.grid.element), row: cell.row.name, column: cell.grid.columns[cell.column] } }),
    ...(grid && { grid: plainGrid(grid) }),
    id: idOf(element),
    x: Math.round(left + width / 2),
    y: Math.round(top + height / 2),
    w: Math.round(width),
    h: Math.round(height),
    box: [left, top, width, height].map(Math.round),
    ...(one.kind !== 'scroll area' && restless.has(element) && { restless: true }),
    ...(isPersonal(element) && { isPersonal: true }),
  });

  let lumaScratchCanvas = null;
  function readCanvasLuma16x16(canvas) {
    try {
      const is2d = Boolean(canvas.getContext?.('2d'));
      const isWebGl = !is2d || canvas.dataset?.webgl === 'true' || canvas.__isWebGl === true;
      lumaScratchCanvas ??= Object.assign(document.createElement('canvas'), { width: 16, height: 16 });
      const ctx = lumaScratchCanvas.getContext('2d', { willReadFrequently: true });
      if (!ctx) return { luma16x16: null, uniformReadback: true, isWebGl };
      ctx.clearRect(0, 0, 16, 16);
      ctx.drawImage(canvas, 0, 0, 16, 16);
      const rgba = ctx.getImageData(0, 0, 16, 16).data;
      const luma = new Array(256);
      let [lo, hi] = [255, 0];
      for (let i = 0; i < 256; i += 1) {
        const o = i * 4;
        const v = (77 * rgba[o] + 150 * rgba[o + 1] + 29 * rgba[o + 2]) >> 8;
        luma[i] = v;
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      return { luma16x16: luma, uniformReadback: hi - lo <= 2, isWebGl };
    } catch {
      return { luma16x16: null, uniformReadback: true, isWebGl: true };
    }
  }

  function hasEmailLikeAt(s) {
    for (let i = 1; i + 1 < s.length; i += 1) {
      if (s[i] === '@' && !isWhitespaceCp(s.codePointAt(i - 1)) && !isWhitespaceCp(s.codePointAt(i + 1))) return true;
    }
    return false;
  }

  function hasLongDigitRun(s, minRun = 8) {
    let run = 0;
    for (const ch of s) {
      if (digitValueOf(ch) >= 0) {
        run += 1;
        if (run >= minRun) return true;
      } else {
        run = 0;
      }
    }
    return false;
  }

  function hasClockTime(raw) {
    const s = String(raw ?? '');
    for (let i = 1; i + 2 < s.length; i += 1) {
      if (s[i] !== ':') continue;
      if (!isAsciiDigit(s[i - 1]) || !isAsciiDigit(s[i + 1]) || !isAsciiDigit(s[i + 2])) continue;
      if (i + 3 < s.length && isAsciiDigit(s[i + 3])) continue;
      const mm = Number(s.slice(i + 1, i + 3));
      if (mm >= 0 && mm <= 59) return true;
    }
    return false;
  }

  function isPureAsciiDigits(raw) {
    const s = String(raw ?? '').trim();
    return Boolean(s) && [...s].every(isAsciiDigit);
  }

  function isSafeHudString(raw) {
    const s = clean(raw);
    return Boolean(s && s.length <= 60 && !hasEmailLikeAt(s) && !hasLongDigitRun(s, 8) && !isPanOrMaskedSecret(s));
  }

  function isRestlessSubtree(el) {
    if (restless.has(el)) return true;
    for (const child of el.querySelectorAll?.('*') ?? []) {
      if (restless.has(child)) return true;
    }
    return false;
  }

  function collectSanitizedGameHud(boardOrCanvasEl) {
    const out = [];
    const seen = new Set();
    const candidates = [...document.querySelectorAll('[role=status], [aria-live], output')];
    for (const el of candidates) {
      if (out.length >= 4) break;
      if (!el || !isShown(el) || isPersonal(el) || isRestlessSubtree(el) || (boardOrCanvasEl && holds(boardOrCanvasEl, el))) continue;
      if (closestOf(el, 'form, dialog, [role=dialog]') || el.querySelector?.('input, textarea, select')) continue;
      const text = clean(el.innerText ?? el.textContent ?? '');
      if (!text || text.length > 60 || seen.has(text)) continue;
      if (hasClockTime(text) || !isSafeHudString(text)) continue;
      seen.add(text);
      out.push(text);
    }
    return out;
  }

  function countOpenDialogs() {
    let count = 0;
    for (const el of document.querySelectorAll('dialog[open], [role=dialog], [role=alertdialog]')) {
      if (el.tagName !== 'DIALOG' && el.getAttribute?.('aria-hidden') === 'true') continue;
      if (isShown(el)) count += 1;
    }
    return count;
  }

  function primaryGameElement() {
    if (!isGamePlayEnabled) return null;
    let bestCanvas = null;
    let bestArea = 0;
    for (const c of document.querySelectorAll('canvas')) {
      if (!isShown(c) || closestOf(c, 'a[href], button, form')) continue;
      const r = rectOf(c);
      if (r.width >= 120 && r.height >= 120 && r.width * r.height > bestArea) {
        bestCanvas = c;
        bestArea = r.width * r.height;
      }
    }
    if (bestCanvas) return bestCanvas;
    const gameGrid = gridsOn().find((g) => g.kind === 'board' && g.isGameBoard);
    return gameGrid?.element ?? null;
  }

  function sampleGameSurface(precomputedGrids = null) {
    const dialogCount = countOpenDialogs();
    if (!isGamePlayEnabled) {
      return { active: false, boardSig: '', boardLines: [], gameHud: [], rect: null, luma16x16: null, uniformReadback: false, dialogCount };
    }
    const ownScan = !caches;
    if (ownScan) beginScan();
    try {
      let bestCanvas = null;
      let bestCanvasRect = null;
      let bestArea = 0;
      for (const c of document.querySelectorAll('canvas')) {
        if (!isShown(c) || closestOf(c, 'a[href], button, form')) continue;
        const r = rectOf(c);
        if (r.width >= 120 && r.height >= 120 && r.width * r.height > bestArea) {
          bestCanvas = c;
          bestCanvasRect = r;
          bestArea = r.width * r.height;
        }
      }
      const grids = precomputedGrids ?? gridsOn();
      const gameGrid = grids.find((g) => g.kind === 'board' && g.isGameBoard) ?? null;
      if (!bestCanvas && !gameGrid) {
        return { active: false, boardSig: '', boardLines: [], gameHud: [], rect: null, luma16x16: null, uniformReadback: false, dialogCount };
      }
      const boardLines = [];
      const sigRows = [];
      if (gameGrid) {
        const colCount = gameGrid.columns.length;
        for (const row of gameGrid.rows) {
          const vals = Array.from({ length: colCount }, (_, ci) => {
            const hit = row.cells.find((c) => c.column === ci);
            return hit ? (shownIn(hit.element) || '.') : '.';
          });
          boardLines.push(`r${row.name}: ${vals.join(' | ')}`);
          sigRows.push(vals.join('\t'));
        }
      }
      if (bestCanvas && bestCanvasRect) {
        const { luma16x16, uniformReadback, isWebGl } = readCanvasLuma16x16(bestCanvas);
        const rect = {
          x: Math.round(bestCanvasRect.left), y: Math.round(bestCanvasRect.top),
          w: Math.round(bestCanvasRect.width), h: Math.round(bestCanvasRect.height),
          isCanvas: true, isWebGl,
        };
        return {
          active: true,
          boardSig: sigRows.join('\n'),
          boardLines,
          gameHud: collectSanitizedGameHud(bestCanvas),
          rect,
          luma16x16,
          uniformReadback,
          dialogCount,
        };
      }
      const gr = rectOf(gameGrid.element);
      const rect = {
        x: Math.round(gr.left), y: Math.round(gr.top),
        w: Math.round(gr.width), h: Math.round(gr.height),
        isCanvas: false, isWebGl: false,
      };
      return {
        active: true,
        boardSig: sigRows.join('\n'),
        boardLines,
        gameHud: collectSanitizedGameHud(gameGrid.element),
        rect,
        luma16x16: null,
        uniformReadback: false,
        dialogCount,
      };
    } finally {
      if (ownScan) endScan();
    }
  }

  function isRestlessClockItem(c, pressedId = 0) {
    if (!c?.restless || c.kind !== 'text' || (pressedId && c.id === pressedId)) return false;
    const txt = String(c.name ?? '').trim();
    if (!txt || hasCurrencySymbol([txt])) return false;
    return hasClockTime(txt) || (isPureAsciiDigits(txt) && Number(txt) < 60);
  }

  function confirmRowOf(c) {
    const cleanNow = withoutCursor(c.now);
    const sensitive = Boolean(c.isPersonal || c.redacted || isPanOrMaskedSecret(c.value) || isPanOrMaskedSecret(cleanNow) || isPanOrMaskedSecret(c.full));
    const hasSecret = sensitive && Boolean(c.now === 'redacted' || c.value || (cleanNow && cleanNow !== 'empty') || c.full);
    return sensitive
      ? `${c.kind}|${c.name ?? ''}||${hasSecret ? 'redacted' : ''}||${c.textSig ?? ''}|${c.formSig ?? ''}`
      : `${c.kind}|${c.name ?? ''}|${c.value ?? ''}|${cleanNow}|${c.full ?? ''}|${c.textSig ?? ''}|${c.formSig ?? ''}`;
  }

  function computeConfirmSigFromList(plainList, pressedId = 0) {
    const rows = [];
    for (const c of plainList) {
      if (!c || c.kind === 'page' || c.kind === 'scroll area' || isRestlessClockItem(c, pressedId)) continue;
      rows.push(confirmRowOf(c));
    }
    return fnvSig(rows.join('\u001d'));
  }

  function confirmSig(pressedId = 0) {
    const prevCaches = caches;
    const prevOverlay = currentOverlay;
    beginScan();
    try {
      findRestless();
      currentOverlay = windowOverEl();
      const { things, areas } = read();
      if (isMapped) mapOf(things);
      tellApart(things);
      if (isMapped) cardsIn(things);
      const selected = chosenFrom(things);
      const boxes = [root(), ...areas.filter((area) => placeOf(area)?.out === '')].flatMap((area) => {
        const now = goes(area);
        const isPage = area === root();
        const spot = isPage ? { left: 0, top: 0, width: innerWidth, height: innerHeight } : placeOf(area);
        const beyond = things.filter((one) => one.out && isHeld(area, one));
        return now ? [{ element: area, kind: 'scroll area', name: '', value: '', now, of: '', place: '', hot: false, out: '', ...spot, holds: namesOf(beyond) }] : [];
      });
      for (const box of boxes) box.hot = boxes.length > 1;
      selected.push(...boxes, ...wayBack());
      let n = 0;
      const prevSet = new Set(lastLookFixes);
      for (const one of selected) {
        one.n = one.hot ? (n += 1) : 0;
        if (one.n && prevSet.has('letters')) one.tag = letterFor(n);
        if (one.hot) Object.assign(one, guardOf(one, one.name));
      }
      return computeConfirmSigFromList(selected.map(plain), pressedId);
    } finally {
      caches = prevCaches;
      currentOverlay = prevOverlay;
    }
  }

  function look(rawFixes = []) {
    beginScan();
    try {
      const fixes = Array.isArray(rawFixes) ? rawFixes : Object.keys(rawFixes || {}).filter((k) => rawFixes[k]);
      const fixSet = new Set(fixes);
      lastLookFixes = fixes;
      isStepping = false;
      isGamePlayEnabled = fixSet.has('gamePlay');
      const baseMapped = fixSet.has('map') || fixSet.has('richReader');
      cursor = focused();
      findRestless();
      currentOverlay = windowOverEl();
      const hasActiveGame = isGamePlayEnabled && Boolean(primaryGameElement());
      isMapped = baseMapped || hasActiveGame;
      isFullText = fixSet.has('fullText') || baseMapped;
      isPoint = fixSet.has('point') || isMapped;
      const { things, areas } = read();
      const grids = isMapped ? mapOf(things) : [];
      tellApart(things);
      if (isMapped) cardsIn(things);
      listed = chosenFrom(things);
      const boxes = [root(), ...areas.filter((area) => placeOf(area)?.out === '')].flatMap((area) => {
        const now = goes(area);
        const isPage = area === root();
        const spot = isPage ? { left: 0, top: 0, width: innerWidth, height: innerHeight } : placeOf(area);
        const beyond = things.filter((one) => one.out && isHeld(area, one));
        return now ? [{ element: area, kind: 'scroll area', name: '', value: '', now, of: '', place: '', hot: false, out: '', ...spot, holds: namesOf(beyond) }] : [];
      });
      for (const box of boxes) box.hot = boxes.length > 1;
      listed.push(...boxes, ...wayBack());
      let n = 0;
      for (const one of listed) {
        one.n = one.hot ? (n += 1) : 0;
        if (one.n && fixSet.has('letters')) one.tag = letterFor(n);
        if (one.hot) Object.assign(one, guardOf(one, one.name));
      }
      listedCells = [];
      for (const grid of grids) n = numbered(grid, n);
      if (isMapped) for (const one of listed) if (!one.hot && SILENT_KINDS.has(one.kind)) one.silent = n += 1;
      const gameSample = isGamePlayEnabled ? sampleGameSurface(grids) : null;
      const closed = stillClosed();
      const plainListed = listed.map(plain);
      const now = [`address ${location.host}${location.pathname}`, Boolean(currentOverlay) && 'a window lies over the page and has to be closed first', closed];
      const page = {
        kind: 'page', name: document.title, now: now.filter(Boolean).join('; '), isClosed: Boolean(closed),
        n: 0, value: '', of: '', place: '', out: '', x: 0, y: 0, w: 0, h: 0,
        confirmSig: computeConfirmSigFromList(plainListed, 0),
        drawn: [...namesOf(things), ...listedCells.map(({ name }) => name).filter(Boolean)],
        ...(gameSample?.active ? { primaryGameRect: gameSample.rect, gameHud: gameSample.gameHud } : {}),
      };
      return { width: innerWidth, height: innerHeight, controls: [page, ...plainListed, ...listedCells.map(plainCell)] };
    } finally {
      currentOverlay = undefined;
      endScan();
    }
  }

  // What the job is about may be in a menu that nobody has opened yet.
  const sanitizeQuotedText = (s) => clean(String(s ?? '').replaceAll('"', '').replaceAll('“', '').replaceAll('”', '').replaceAll('\r', ' ').replaceAll('\n', ' ').replaceAll('\u2028', ' ').replaceAll('\u2029', ' '));
  function stillClosed() {
    const isClosed = ({ element, hot, out, kind, name, value, opens }) =>
      hot && !out && name && kind !== 'link' && (value === 'closed' || (value !== 'open' && (opens || controlsCollapsedTarget(element))));
    const names = [...new Set(listed.filter(isClosed).map(({ name }) => sanitizeQuotedText(cut(name, MOST_BESIDE))).filter(Boolean).map((n) => `"${n}"`))];
    return names.length && `still closed, with more inside: ${names.slice(0, MOST_CLOSED).join(', ')}`;
  }

  function windowOverEl() {
    const width = document.documentElement?.clientWidth || innerWidth;
    const height = document.documentElement?.clientHeight || innerHeight;
    if (!(width > 4 && height > 4)) return null;
    const pinned = (element) => {
      for (let one = element; one; one = parentOf(one)) if (styleOf(one).position === 'fixed') return one;
      return null;
    };
    const [first, ...others] = [[1, 1], [width - 2, 1], [1, height - 2], [width - 2, height - 2]].map(([x, y]) => pinned(topAt(x, y)));
    if (!first || !others.every((one) => one === first)) return null;
    const isBehind = (element) => !holds(first, element) && [...element.getClientRects()].some(({ top, bottom }) => bottom > 0 && top < height);
    return [...document.querySelectorAll('a[href], button, input, select, textarea')].some(isBehind) ? first : null;
  }

  function wayBack() {
    const lastUrl = globalThis.navigation?.entries?.()[globalThis.navigation?.currentEntry?.index - 1]?.url;
    if (!lastUrl) return [];
    const { host, pathname, hash } = new URL(lastUrl);
    if (pathname === location.pathname && hash === location.hash) return [];
    return [{ element: root(), kind: 'button', name: `Go back to ${cut(host + pathname, MOST_BESIDE)}`, value: '', now: '', of: '', place: '', out: '', hot: true, isBack: true, inForm: false, controlType: 'button', formMethod: '', inNav: false, left: 0, top: 0, width: 0, height: 0 }];
  }

  const thing = (n) => listed.find((one) => n && (one.n === n || one.silent === n)) ?? listedCells.find((one) => n && one.n === n);

  const cellsNow = () => new Map(gridsOn().flatMap((grid, nr) => grid.rows.flatMap((row) => row.cells.map(({ element, column }) => [`${nr} ${whereOf(grid, row, column)}`, { id: idOf(element), element, where: whereOf(grid, row, column), text: shownIn(element), isMarked: isMarkedCell(element) }]))));
  function cellChanges(earlier, on) {
    if (!earlier) return [];
    const changed = [...cellsNow()].flatMap(([key, is]) => {
      const old = earlier.get(key);
      if (!old || restless.has(is.element) || (old.text === is.text && old.isMarked === is.isMarked)) return [];
      const looks = is.isMarked ? 'is marked now' : 'is no longer marked';
      return [{ isMine: is.id === on || old.id === on, said: old.text !== is.text ? `${is.where} ${is.text ? `now says "${is.text}"` : 'is empty now'}` : `${is.where} ${looks}` }];
    });
    const sorted = [...changed.filter(({ isMine }) => isMine), ...changed.filter(({ isMine }) => !isMine)].map(({ said }) => said);
    return [...sorted.slice(0, 3), ...(sorted.length > 3 ? [`and ${sorted.length - 3} more cells`] : [])];
  }

  let was = null;
  const drawingHistory = [];
  function canvasSnapshots() {
    if (!isMapped) return new Map();
    const snaps = new Map();
    for (const c of document.querySelectorAll('canvas')) {
      const sig = canvasSignature(c);
      if (sig !== null) snaps.set(idOf(c), sig);
    }
    return snaps;
  }

  function before() {
    isStepping = true;
    steppedAt = performance.now();
    was = state();
  }
  function areaMeta(area) {
    const inUnits = (points) => Math.round((points * VIEW) / innerHeight);
    const below = inUnits(area.scrollHeight - area.clientHeight - area.scrollTop);
    const canDown = below > 1;
    const canUp = inUnits(area.scrollTop) > 1;
    const belowPart = canDown ? `more below (dy ${below} to the end)` : '';
    return { id: idOf(area), canDown, canUp, belowPart, now: [belowPart, canUp && 'more above'].filter(Boolean).join(', ') };
  }

  function state() {
    beginScan();
    try {
      findRestless();
      const { things, areas } = read();
      return {
        address: location.href,
        things: things.map((t) => ({ ...plain(t), __disabled: isOff(t.element) || Boolean(t.element?.readOnly) })),
        cells: isMapped ? cellsNow() : null,
        canvases: canvasSnapshots(),
        areas: [root(), ...areas].map(areaMeta),
      };
    } finally {
      endScan();
    }
  }

  async function quiet(start, isSeen, least = 0) {
    for (let now = start; now - start < MOST_WAIT_MS; now = performance.now()) {
      const isStill = document.readyState !== 'loading' && now - Math.max(changedAt, start) > QUIET_MS && now - start > least;
      if (isStill && (isSeen || changedAt > start || now - start > FIRST_CHANGE_MS)) return;
      await new Promise((resolve) => setTimeout(resolve, QUIET_MS / 6));
    }
  }

  async function result({ page, on, dy, isSearch: follows }) {
    const isNew = page !== performance.timeOrigin;
    await quiet(isNew ? performance.now() : steppedAt, isNew || dy, !isNew && follows ? FOLLOWS_MS : 0);
    if (isNew) return `the page changed: the page "${document.title}" is open now`;
    const is = state();
    const moved = dy && is.areas.find(({ id, now }) => was.areas.some((area) => area.id === id && area.now !== now));
    if (moved) {
      const isEnd = dy > 0 ? !moved.canDown : !moved.canUp;
      const rest = moved.belowPart ?? '';
      return `the page changed: moved ${dy > 0 ? `down, ${isEnd ? 'the end is reached' : rest}` : `up, ${isEnd ? 'the top is reached' : 'more above'}`}`;
    }
    if (dy) return `nothing changed: ${dy > 0 ? 'the end is reached' : 'the top is reached'}`;
    const inThings = differences(was.things, is.things, on);
    const inCells = isMapped ? cellChanges(was.cells, on) : [];
    const words = [inThings, ...inCells].filter(Boolean).join('; ');
    const isElsewhere = was.address !== is.address && `the page "${document.title}" is open now`;
    if (isElsewhere || words) return `the page changed: ${[isElsewhere, words].filter(Boolean).join('; ')}`;
    if (isMapped && was.canvases?.size) {
      for (const [cid, prevSig] of was.canvases) {
        const curSig = is.canvases.get(cid);
        if (curSig !== undefined && curSig !== prevSig) {
          const isBefore = drawingHistory.includes(curSig);
          drawingHistory.push(prevSig);
          if (drawingHistory.length > 6) drawingHistory.shift();
          return `the page changed: the drawing ${isBefore ? 'looks as it was before' : 'looks different there now'}`;
        }
      }
    }
    return 'nothing changed';
  }

  const quoted = (text) => `"${cut(text, 40)}"`;
  function called({ kind, name, of, value }) {
    if (name) return hasFieldKind(kind) ? `${kind} ${quoted(name)}` : quoted(name);
    if (of) return `${kind} for ${quoted(of)}`;
    return `a ${kind} ${hasFieldKind(kind) && value ? `with ${quoted(value)}` : 'without words'}`;
  }

  function changeOf(is, old, it) {
    const { kind, value, name } = is;
    const words = name === old.name ? '' : it === 'it' ? `it is called ${quoted(name)} now` : `${called(old)} became ${called(is)}`;
    if (value !== old.value) {
      if (SELECT_KINDS.has(kind)) return `${it} has now ${value.split('; options:')[0]}`;
      if (hasFieldKind(kind) || kind === 'slider') return value ? `${it} now says ${quoted(value)}` : `${it} is empty now`;
      return value ? `${it} is ${value} now` : `${it} is no longer ${old.value}`;
    }
    const cant = (item) => Boolean(item?.__disabled ?? (item?.disabled || item?.readOnly));
    const off = cant(is) === cant(old) ? '' : cant(is) ? `${it} is switched off now` : `${it} can be used now`;
    return [words, off].filter(Boolean).join(', ');
  }

  function differences(earlier, is, on) {
    const old = new Map();
    const free = new Set(earlier);
    const pair = (one, other) => other && old.set(one, other) && free.delete(other);
    const byId = new Map(earlier.map((one) => [one.id, one]));
    for (const one of is) pair(one, byId.get(one.id));
    const byWords = Map.groupBy(free, ({ kind, name }) => `${kind}|${name}`);
    for (const one of is) if (!old.has(one)) pair(one, byWords.get(`${one.kind}|${one.name}`)?.shift());

    const steady = is.filter(({ restless }) => !restless);
    const mine = on && steady.find((one) => old.get(one)?.id === on);
    const hasCursor = (one) => Boolean(one?.isFocused && hasFieldKind(one.kind));
    const mineDiff = mine && changeOf(mine, old.get(mine), 'it');
    const changedItems = steady.filter((one) => one !== mine && old.has(one)).map((one) => ({ one, text: changeOf(one, old.get(one), called(one)) })).filter(({ text }) => Boolean(text));
    const changed = changedItems.map(({ text }) => text);
    const changedControlIds = [
      ...(mineDiff && mine?.id ? [mine.id] : []),
      ...changedItems.map(({ one }) => one.id).filter(Boolean),
    ];
    const said = [
      mine && (mineDiff || (hasCursor(mine) && !hasCursor(old.get(mine)) && 'it has the cursor now')),
      ...changed.slice(0, 3),
      changed.length > 3 && `and ${changed.length - 3} more changes`,
    ];
    const some = (things) => {
      const names = [...new Set(things.map(called))];
      return names.slice(0, 5).join(', ') + (names.length > 5 ? ` and ${names.length - 5} more` : '');
    };
    const isThere = (one) => !one.out && !one.restless && (one.name || one.hot);
    const fresh = steady.filter((one) => isThere(one) && (!old.has(one) || old.get(one).out));
    const gone = earlier.filter((one) => isThere(one) && free.has(one));
    recordStructuredDiff(mine, mine && old.get(mine), fresh, gone, said, changedControlIds);
    if (fresh.length) said.push(`in sight now: ${some(fresh)}`);
    else if (gone.length) said.push(`no longer in sight: ${some(gone)}`);
    else if (steady.some((one) => !old.has(one))) said.push('something new is further down or up');
    return said.filter(Boolean).join('; ');
  }

  return {
    VIEW,
    USED,
    fits,
    look,
    thing,
    middle,
    besideHeld,
    saysIn,
    editorAt,
    isMapped: () => isMapped,
    isPoint: () => isPoint,
    isGamePlay: () => isGamePlayEnabled,
    sampleGameSurface: () => sampleGameSurface(),
    primaryGameElement,
    isAsListed,
    before,
    result,
    idOf,
    shownBy,
    placeOf,
    topAt,
    parentOf,
    focused,
    isCursorThere,
    syncCursor: () => (cursor = focused()),
    isScrolled,
    isOff,
    isPersonal,
    isPanOrMaskedSecret,
    confirmSig,
  };
})();
