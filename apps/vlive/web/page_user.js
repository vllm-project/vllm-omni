// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Carries out one step of a browser job on an ordinary web page. page_reader.js has to be there first.
//
//   vlive.act(step)   { refused } with the reason in words, or what vlive.result needs to say what has changed
//
// An extension has no hand on the real mouse and keyboard, so the page gets the events that they would cause. The few pages that
// insist on a real hand don't react to them, and the model then reads “nothing changed”.
globalThis.vlive.act ??= (() => {
  const {
    VIEW,
    USED,
    fits,
    thing,
    middle,
    besideHeld,
    saysIn,
    editorAt,
    isMapped,
    isPoint,
    isAsListed,
    before,
    idOf,
    shownBy,
    placeOf,
    topAt,
    parentOf,
    focused,
    isCursorThere,
    isScrolled,
    isOff,
    isPersonal,
    isPanOrMaskedSecret,
  } = globalThis.vlive;
  const MOST_OF_VIEW = 0.875;
  const SETTLES_MS = 100;
  const WORD_SEG = new Intl.Segmenter('und', { granularity: 'word' });
  const SELECT_KINDS = new Set(['dropdown', 'list']);
  const DATE_SEPARATORS = new Set(['/', '.', ' ', '-']);
  const DICTATION_OPENERS = new Set(['(', '[', '{', '“', '„', '«']);
  const CHALLENGE_DOM_TOKENS = new Set(['captcha', 'recaptcha', 'hcaptcha', 'turnstile', 'altcha', 'funcaptcha', 'arkose']);
  const KEYS = ['Enter', 'Escape', 'Tab', 'Backspace', 'Delete', 'ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight'];
  const BASE_KEY_META = {
    enter: { key: 'Enter', code: 'Enter', vk: 13, printable: false, isBaseKey: true },
    return: { key: 'Enter', code: 'Enter', vk: 13, printable: false, isBaseKey: true },
    numpadenter: { key: 'Enter', code: 'NumpadEnter', vk: 13, printable: false, isBaseKey: true },
    escape: { key: 'Escape', code: 'Escape', vk: 27, printable: false, isBaseKey: true },
    esc: { key: 'Escape', code: 'Escape', vk: 27, printable: false, isBaseKey: true },
    tab: { key: 'Tab', code: 'Tab', vk: 9, printable: false, isBaseKey: true },
    backspace: { key: 'Backspace', code: 'Backspace', vk: 8, printable: false, isBaseKey: true },
    delete: { key: 'Delete', code: 'Delete', vk: 46, printable: false, isBaseKey: true },
    arrowleft: { key: 'ArrowLeft', code: 'ArrowLeft', vk: 37, printable: false, isBaseKey: true },
    arrowup: { key: 'ArrowUp', code: 'ArrowUp', vk: 38, printable: false, isBaseKey: true },
    arrowright: { key: 'ArrowRight', code: 'ArrowRight', vk: 39, printable: false, isBaseKey: true },
    arrowdown: { key: 'ArrowDown', code: 'ArrowDown', vk: 40, printable: false, isBaseKey: true },
  };
  const GAME_KEY_TABLE = { ...BASE_KEY_META, space: { key: ' ', code: 'Space', vk: 32, printable: true, isBaseKey: false }, ' ': { key: ' ', code: 'Space', vk: 32, printable: true, isBaseKey: false } };
  for (let code = 97; code <= 122; code += 1) {
    const ch = String.fromCharCode(code);
    GAME_KEY_TABLE[ch] = { key: ch, code: `Key${ch.toUpperCase()}`, vk: code - 32, printable: true, isBaseKey: false };
  }
  for (let d = 0; d <= 9; d += 1) {
    GAME_KEY_TABLE[String(d)] = { key: String(d), code: `Digit${d}`, vk: 48 + d, printable: true, isBaseKey: false };
  }
  for (const fnNum of [1, 2, 3, 4, 6, 7, 8, 9, 10]) {
    GAME_KEY_TABLE[`f${fnNum}`] = { key: `F${fnNum}`, code: `F${fnNum}`, vk: 111 + fnNum, printable: false, isBaseKey: false };
  }
  const MOD_MAP = { shift: ['Shift', 8], ctrl: ['Control', 2], control: ['Control', 2], alt: ['Alt', 1], option: ['Alt', 1], meta: ['Meta', 4], cmd: ['Meta', 4], command: ['Meta', 4], controlormeta: ['ControlOrMeta', 2] };
  const BUTTON_NUM = { left: 0, middle: 1, right: 2 };
  const BUTTON_MASK = { left: 1, right: 2, middle: 4 };
  const clampHoldMs = (ms) => { const n = Math.round(Number(ms) || 0); return n <= 0 ? 0 : Math.max(20, Math.min(2000, n)); };
  const heldDomKeys = new Map();
  const heldDomPointers = new Map();
  const activeHoldCancelers = new Set();

  function releaseAllHeldInputs() {
    for (const cancel of [...activeHoldCancelers]) cancel();
    activeHoldCancelers.clear();
    for (const { target, init } of [...heldDomKeys.values()]) {
      const dst = target?.isConnected ? target : (document.body ?? target);
      dst?.dispatchEvent?.(new KeyboardEvent('keyup', init));
    }
    heldDomKeys.clear();
    for (const p of [...heldDomPointers.values()]) {
      const dst = p.target?.isConnected ? p.target : (document.body ?? p.target);
      dst?.dispatchEvent?.(new PointerEvent('pointerup', { ...p.mouse, button: p.buttonNum, buttons: 0 }));
      dst?.dispatchEvent?.(new MouseEvent('mouseup', { ...p.at, button: p.buttonNum, buttons: 0 }));
    }
    heldDomPointers.clear();
  }
  globalThis.vlive.releaseAllHeldInputs = releaseAllHeldInputs;
  globalThis.addEventListener?.('pagehide', releaseAllHeldInputs);
  globalThis.addEventListener?.('visibilitychange', () => {
    if (typeof document !== 'undefined' && document.visibilityState === 'hidden') releaseAllHeldInputs();
  });

  function waitHoldSlice(ms) {
    let timer = null;
    let done = false;
    let finish;
    const cancel = () => {
      if (done) return;
      done = true;
      if (timer !== null) clearTimeout(timer);
      activeHoldCancelers.delete(cancel);
      finish?.(false);
    };
    return new Promise((resolve) => {
      finish = resolve;
      activeHoldCancelers.add(cancel);
      timer = setTimeout(() => {
        if (done) return;
        done = true;
        activeHoldCancelers.delete(cancel);
        resolve(true);
      }, ms);
    });
  }

  const getActiveGameSample = () => (globalThis.vlive?.isGamePlay?.() ? (globalThis.vlive?.sampleGameSurface?.() ?? null) : null);
  const isActiveGameMode = () => Boolean(getActiveGameSample()?.active);

  function parseGameKeySpec(rawKey, gameActive) {
    if (rawKey === undefined || rawKey === null) return { ok: false, reason: 'missing_key' };
    const rawStr = String(rawKey);
    const isSingleSpace = rawStr === ' ';
    const trimmed = isSingleSpace ? 'space' : rawStr.trim();
    if (!trimmed) return { ok: false, reason: 'missing_key' };
    const parts = trimmed.split('+').map((p) => (p === '' ? '' : p.trim().toLowerCase())).filter(Boolean);
    if (!parts.length) return { ok: false, reason: 'missing_key' };
    const baseTok = parts.at(-1);
    if (baseTok === 'f5' || baseTok === 'f11' || baseTok === 'f12') return { ok: false, reason: 'disallowed_shortcut_chord' };
    const modSet = new Set();
    let cdpModifiers = 0;
    for (let i = 0; i < parts.length - 1; i += 1) {
      const m = MOD_MAP[parts[i]];
      if (!m) return { ok: false, reason: 'disallowed_shortcut_chord' };
      modSet.add(m[0]);
      cdpModifiers |= m[1];
    }
    const modifiers = [...modSet];
    const meta = GAME_KEY_TABLE[baseTok];
    if (!meta) return { ok: false, reason: 'unsupported_key' };
    const isUndoRedo = gameActive && modifiers.length === 1 && modSet.has('Control') && (baseTok === 'z' || baseTok === 'y');
    if (!gameActive) {
      if (modifiers.length > 0) return { ok: false, reason: 'disallowed_shortcut_chord' };
      if (!meta.isBaseKey) return { ok: false, reason: 'unsupported_key' };
    } else if (modifiers.length > 0 && !(modifiers.length === 1 && modSet.has('Shift')) && !isUndoRedo) {
      return { ok: false, reason: 'disallowed_shortcut_chord' };
    }
    const shiftLetter = modSet.has('Shift') && meta.key.length === 1 && isAsciiAlpha(meta.key);
    return {
      ok: true,
      key: shiftLetter ? meta.key.toUpperCase() : meta.key,
      code: meta.code,
      vk: meta.vk,
      modifiers,
      cdpModifiers,
      printable: meta.printable,
      isBaseKey: meta.isBaseKey,
      shiftKey: modSet.has('Shift'),
      ctrlKey: modSet.has('Control') || modSet.has('ControlOrMeta'),
      altKey: modSet.has('Alt'),
      metaKey: modSet.has('Meta'),
    };
  }

  function isEditableFocusEl(el) {
    if (!el || el === document.body || el === document.documentElement) return false;
    if (el.isContentEditable) return true;
    return Boolean(fits(el, 'textarea, select, input:not([type=button], [type=submit], [type=reset], [type=checkbox], [type=radio], [type=image]), [role=textbox], [role=searchbox], [role=combobox], [contenteditable=""], [contenteditable="true"]'));
  }

  function isActivatableControlEl(el) {
    if (!el || el === document.body || el === document.documentElement) return false;
    return Boolean(fits(el, 'button, a[href], summary, [role=button], [role=link], input[type=button], input[type=submit], input[type=reset], input[type=image]'));
  }
  const DELETES = { Backspace: 'delete', Delete: 'forwardDelete' };
  // Where in a thing a press can go to, the middle first.
  const SPOTS = [[0.5, 0.5], [0.1, 0.5], [0.9, 0.5], [0.5, 0.1], [0.5, 0.9], [0.1, 0.1], [0.9, 0.9]];
  const LIKE = { color: '#ff0000', month: '2000-01', week: '2000-W05', 'datetime-local': '2000-01-31T09:05' };
  const ONLY_A_PERSON = 'only the person types a password, a code or the number of a card';
  const ONLY_A_NUMBER = 'a slider only takes a number. Use "type" with the number as the text';
  const TAKES_TEXT = ['textarea', 'text', 'search', 'email', 'url', 'tel', 'number', 'password'];
  const isAsciiDigit = (c) => c >= '0' && c <= '9';
  const isAsciiAlpha = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  const isSpaceCp = (cp) =>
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
  const hasFieldKind = (kind) => typeof kind === 'string' && kind.includes('field');
  function splitWhitespace(text) {
    const s = String(text ?? '');
    const parts = [];
    let start = -1;
    for (let i = 0; i < s.length; i += 1) {
      if (isSpaceCp(s.charCodeAt(i))) {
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
  function splitAsciiTokens(raw) {
    const s = String(raw ?? '').toLowerCase();
    const out = [];
    let cur = '';
    for (const ch of s) {
      if (isAsciiAlpha(ch) || isAsciiDigit(ch)) cur += ch;
      else if (cur) {
        out.push(cur);
        cur = '';
      }
    }
    if (cur) out.push(cur);
    return out;
  }
  function isChallengeElement(el) {
    const rawAttr = (node, k) => (node?.nodeType === 1 && typeof Element !== 'undefined' && Element.prototype.getAttribute ? Element.prototype.getAttribute.call(node, k) : node?.getAttribute?.(k));
    if (el?.querySelector?.('altcha-widget, [data-sitekey]')) return true;
    for (let cur = el; cur && cur.nodeType === 1; cur = parentOf(cur)) {
      if (cur.tagName === 'ALTCHA-WIDGET' || rawAttr(cur, 'data-sitekey') !== null) return true;
      const fields = [rawAttr(cur, 'id') ?? cur.id, rawAttr(cur, 'name'), rawAttr(cur, 'class') ?? cur.className];
      if (fields.some((val) => typeof val === 'string' && splitAsciiTokens(val).some((tok) => CHALLENGE_DOM_TOKENS.has(tok)))) {
        return true;
      }
    }
    return false;
  }
  function collapseLineBreakRuns(text, lfOnly = false) {
    const s = String(text ?? '');
    let out = '';
    let i = 0;
    while (i < s.length) {
      if (!isSpaceCp(s.charCodeAt(i))) {
        out += s[i];
        i += 1;
        continue;
      }
      let j = i;
      let hasBreak = false;
      while (j < s.length && isSpaceCp(s.charCodeAt(j))) {
        if (s[j] === '\n' || (!lfOnly && s[j] === '\r')) hasBreak = true;
        j += 1;
      }
      out += hasBreak ? ' ' : s.slice(i, j);
      i = j;
    }
    return out;
  }
  function hasTrailingLineBreak(text) {
    const s = String(text ?? '');
    for (let i = s.length - 1; i >= 0; i -= 1) {
      if (s[i] === '\r' || s[i] === '\n') return true;
      if (!isSpaceCp(s.charCodeAt(i))) return false;
    }
    return false;
  }
  const plain = (text) => splitWhitespace(text).join(' ').toLowerCase();
  const refused = (why, code = '') => (code ? { refused: `nothing was done: ${why}`, code } : { refused: `nothing was done: ${why}` });

  function nearestOptions(text, all) {
    const words = (w) => {
      const out = [];
      for (const seg of WORD_SEG.segment(plain(w))) {
        if (seg.isWordLike && seg.segment !== '_' && [...seg.segment].length >= 2) out.push(seg.segment);
      }
      return out;
    };
    const wanted = words(text);
    const near = (opt) => words(opt).filter((w) => wanted.some((x) => w.startsWith(x.slice(0, 5)) || x.startsWith(w.slice(0, 5)))).length;
    const shown = all.map((o) => o.trim()).filter(Boolean).sort((a, b) => near(b) - near(a));
    return shown.length ? `. It has: ${shown.slice(0, 12).join(', ')}${shown.length > 12 ? ` and ${shown.length - 12} more` : ''}` : '';
  }

  function press(element, key) {
    const event = { key, code: key.length > 1 ? key : '', bubbles: true, cancelable: true, composed: true };
    const goesOn = element.dispatchEvent(new KeyboardEvent('keydown', event));
    return { goesOn, release: () => element.dispatchEvent(new KeyboardEvent('keyup', event)) };
  }

  // While the person talks to the panel beside it, the page doesn't have the keyboard and isn't told where the cursor is.
  function enter(element) {
    const from = focused();
    if (from === element) return;
    element.focus?.({ preventScroll: true });
    if (document.hasFocus?.()) return;
    from?.dispatchEvent(new FocusEvent('blur'));
    from?.dispatchEvent(new FocusEvent('focusout', { bubbles: true, composed: true, relatedTarget: element }));
    element.dispatchEvent(new FocusEvent('focus'));
    element.dispatchEvent(new FocusEvent('focusin', { bubbles: true, composed: true }));
  }

  const changed = (element) => element.dispatchEvent(new Event('change', { bubbles: true }));
  function makeInputEvent(type, init) {
    const Ctor = typeof InputEvent !== 'undefined' ? InputEvent : Event;
    const ev = new Ctor(type, init);
    for (const [k, v] of Object.entries(init)) {
      if (!(k in ev)) Object.defineProperty(ev, k, { value: v, configurable: true, enumerable: true });
    }
    return ev;
  }
  function resolveNativeValueSetter(element) {
    if (!element || typeof element !== 'object') return null;
    const candidates = [
      Object.getPrototypeOf(element),
      element.constructor?.prototype,
      typeof HTMLInputElement !== 'undefined' && element instanceof HTMLInputElement ? HTMLInputElement.prototype : null,
      typeof HTMLTextAreaElement !== 'undefined' && element instanceof HTMLTextAreaElement ? HTMLTextAreaElement.prototype : null,
      typeof HTMLSelectElement !== 'undefined' && element instanceof HTMLSelectElement ? HTMLSelectElement.prototype : null,
      element.tagName === 'TEXTAREA' ? globalThis.HTMLTextAreaElement?.prototype : null,
      element.tagName === 'SELECT' ? globalThis.HTMLSelectElement?.prototype : null,
      element.tagName === 'INPUT' ? globalThis.HTMLInputElement?.prototype : null,
    ];
    for (const start of candidates) {
      for (let proto = start; proto && proto !== Object.prototype; proto = Object.getPrototypeOf(proto)) {
        const setter = Object.getOwnPropertyDescriptor(proto, 'value')?.set;
        if (typeof setter === 'function') return setter;
      }
    }
    return null;
  }
  function writeNativeValue(element, rawValue) {
    const str = String(rawValue ?? '');
    const setter = resolveNativeValueSetter(element);
    if (setter) {
      try {
        setter.call(element, str);
        return;
      } catch {}
    }
    Reflect.set(element, 'value', str);
  }
  function applyNativeValue(element, nextValue, inputType = 'insertText', verifyAccepted = false) {
    const data = String(nextValue ?? '');
    const had = element.value;
    enter(element);
    const beforeEv = makeInputEvent('beforeinput', {
      bubbles: true,
      cancelable: true,
      composed: true,
      inputType,
      data,
    });
    if (!element.dispatchEvent(beforeEv) || beforeEv.defaultPrevented) {
      return { ok: false, canceled: true };
    }
    writeNativeValue(element, data);
    if (verifyAccepted && (data === '' || element.value !== data)) {
      writeNativeValue(element, had);
      return { ok: false, canceled: false };
    }
    try {
      if (typeof element.selectionStart === 'number' && typeof element.selectionEnd === 'number') {
        element.selectionStart = data.length;
        element.selectionEnd = data.length;
      }
    } catch {}
    element.dispatchEvent(makeInputEvent('input', {
      bubbles: true,
      composed: true,
      inputType,
      data,
    }));
    changed(element);
    return { ok: true, canceled: false };
  }
  function setTo(element, value, inputType = 'insertText') {
    return applyNativeValue(element, value, inputType);
  }

  // A link that wants a new tab opens in this one, where the job is.
  function stayHere(event) {
    const link = event.composedPath?.().find((one) => typeof HTMLAnchorElement !== 'undefined' && one instanceof HTMLAnchorElement && one.href);
    if (!link || event.defaultPrevented || ['', '_self', '_top', '_parent'].includes(link.target)) return;
    event.preventDefault();
    location.assign(link.href);
  }

  // A place in it where nothing else would get the press, such as a button on a card that is a link itself.
  function freeSpot(element) {
    const box = placeOf(element);
    if (!box) return null;
    const { left, top, width, height } = box;
    const letsThrough = getComputedStyle(element).pointerEvents === 'none';
    return SPOTS.map(([x, y]) => [left + x * width, top + y * height]).find(([x, y]) => {
      let one = topAt(x, y);
      while (one && one !== element && !fits(one, USED)) one = parentOf(one);
      return one ? one === element || one === element.control : letsThrough;
    });
  }

  function finishClickEvents(target, buttonName, at, mouse, detail) {
    if (buttonName === 'right') target.dispatchEvent(new MouseEvent('contextmenu', { ...at, buttons: 0 }));
    else if (buttonName === 'middle') target.dispatchEvent(new MouseEvent('auxclick', { ...at, buttons: 0 }));
    else {
      globalThis.addEventListener?.('click', stayHere, { once: true });
      target.dispatchEvent(new PointerEvent('click', mouse));
      globalThis.removeEventListener?.('click', stayHere);
      if (detail === 2) target.dispatchEvent(new MouseEvent('dblclick', at));
    }
    return { target };
  }

  function clickAt(clientX, clientY, element, detail = 1, useCdp = false, opts = {}) {
    const target = topAt(clientX, clientY) ?? element;
    if (!target) return refused('there is nothing at that place');
    const gameActive = isActiveGameMode();
    const buttonName = gameActive && ['left', 'right', 'middle'].includes(opts.button) ? opts.button : 'left';
    const holdMs = gameActive ? clampHoldMs(opts.holdMs) : 0;
    const buttonNum = BUTTON_NUM[buttonName] ?? 0;
    const buttonsMask = BUTTON_MASK[buttonName] ?? 1;
    if (useCdp) {
      if (buttonName === 'left') {
        globalThis.addEventListener?.('click', stayHere, { once: true });
        setTimeout(() => globalThis.removeEventListener?.('click', stayHere), 250);
      }
      return {
        target,
        cdp: {
          kind: 'click',
          x: clientX,
          y: clientY,
          clickCount: detail,
          ...(buttonName !== 'left' || gameActive ? { button: buttonName } : {}),
          ...(holdMs > 0 ? { holdMs } : {}),
        },
      };
    }
    const at = { clientX, clientY, button: buttonNum, bubbles: true, cancelable: true, composed: true, view: window, detail };
    const mouse = { ...at, pointerId: 1, pointerType: 'mouse', isPrimary: true };
    for (const type of ['pointerover', 'pointermove']) target.dispatchEvent(new PointerEvent(type, mouse));
    for (const type of ['mouseover', 'mousemove']) target.dispatchEvent(new MouseEvent(type, at));
    target.dispatchEvent(new PointerEvent('pointerdown', { ...mouse, buttons: buttonsMask }));
    if (target.dispatchEvent(new MouseEvent('mousedown', { ...at, buttons: buttonsMask }))) enter(element ?? target);
    if (holdMs <= 0) {
      target.dispatchEvent(new PointerEvent('pointerup', { ...mouse, buttons: 0 }));
      target.dispatchEvent(new MouseEvent('mouseup', { ...at, buttons: 0 }));
      return finishClickEvents(target, buttonName, at, mouse, detail);
    }
    return (async () => {
      heldDomPointers.set(buttonsMask, { target, at, mouse, buttonNum });
      try {
        for (let elapsed = 0; elapsed < holdMs; ) {
          const stepMs = Math.min(50, holdMs - elapsed);
          if (!(await waitHoldSlice(stepMs))) return { target };
          elapsed += stepMs;
        }
      } finally {
        if (heldDomPointers.has(buttonsMask)) {
          heldDomPointers.delete(buttonsMask);
          target.dispatchEvent(new PointerEvent('pointerup', { ...mouse, buttons: 0 }));
          target.dispatchEvent(new MouseEvent('mouseup', { ...at, buttons: 0 }));
        }
      }
      return finishClickEvents(target, buttonName, at, mouse, detail);
    })();
  }

  function click(element, one, useCdp = false, opts = {}) {
    const own = one?.n ? besideHeld?.(one.n) : undefined;
    const shapeSpot = middle?.(element);
    const spot = own ?? shapeSpot ?? freeSpot(element);
    if (!spot) return refused('something else that can be pressed lies on it');
    const out = clickAt(spot[0], spot[1], element, 1, useCdp, opts);
    const mapOut = ({ refused: why, cdp }) => (why ? { refused: why } : cdp ? { cdp } : {});
    return typeof out?.then === 'function' ? out.then(mapOut) : mapOut(out);
  }

  function hoverAt(clientX, clientY, fallbackEl = null, useCdp = false) {
    if (!Number.isFinite(clientX) || !Number.isFinite(clientY)) return refuseDrag('hover needs coordinates or a target control');
    if (clientX < 0 || clientY < 0 || clientX > innerWidth || clientY > innerHeight) return refuseDrag('that place is outside the window', 'UNREACHABLE');
    const target = topAt(clientX, clientY) ?? fallbackEl ?? document.body;
    if (target && isPersonal(target)) return refuseDrag(ONLY_A_PERSON);
    if (useCdp) return { cdp: { kind: 'hover', x: clientX, y: clientY } };
    const at = { clientX, clientY, button: 0, buttons: 0, bubbles: true, cancelable: true, composed: true, view: window };
    const mouse = { ...at, pointerId: 1, pointerType: 'mouse', isPrimary: true };
    for (const type of ['pointerover', 'pointerenter', 'pointermove']) target.dispatchEvent(new PointerEvent(type, mouse));
    for (const type of ['mouseover', 'mouseenter', 'mousemove']) target.dispatchEvent(new MouseEvent(type, at));
    return { target };
  }

  async function withCanvasPurchaseGuard(enabled, run, opts = {}) {
    if (!enabled || globalThis.__vliveMainGuard) return run();
    let blockedReason = '';
    let interceptedCommit = false;
    const interceptCommits = Boolean(opts?.interceptCommits);
    const origOpen = globalThis.open;
    const OrigPayReq = globalThis.PaymentRequest;
    const AnchorProto = globalThis.HTMLAnchorElement?.prototype;
    const origAnchorClick = AnchorProto?.click;
    const FormProto = globalThis.HTMLFormElement?.prototype;
    const origFormSubmit = FormProto?.submit;
    const origFormReqSubmit = FormProto?.requestSubmit;
    const origFetch = globalThis.fetch;
    const XhrProto = globalThis.XMLHttpRequest?.prototype;
    const origXhrOpen = XhrProto?.open;
    const origXhrSend = XhrProto?.send;
    const origBeacon = typeof globalThis.navigator?.sendBeacon === 'function' ? globalThis.navigator.sendBeacon : null;
    const curOrigin = typeof location !== 'undefined' ? location.origin : '';
    const snapshots = [];
    if (interceptCommits && typeof document?.querySelectorAll === 'function') {
      for (const el of document.querySelectorAll('input, select, textarea')) {
        if (snapshots.length >= 256) break;
        snapshots.push({ el, value: el.value, checked: el.checked, selectedIndex: el.selectedIndex });
      }
    }
    const restoreInputs = () => {
      for (const s of snapshots) {
        if (typeof s.checked === 'boolean' && s.el.checked !== s.checked) s.el.checked = s.checked;
        if (typeof s.selectedIndex === 'number' && s.el.tagName === 'SELECT' && s.el.selectedIndex !== s.selectedIndex) s.el.selectedIndex = s.selectedIndex;
        if (typeof s.value === 'string' && s.el.tagName !== 'SELECT' && s.el.value !== s.value) writeNativeValue(s.el, s.value);
      }
    };
    const isReadMethod = (m) => ['GET', 'HEAD', 'OPTIONS'].includes(String(m || 'GET').trim().toUpperCase());
    const isExternalHref = (rawHref) => {
      const h = String(rawHref ?? '').trim();
      if (!h || h.startsWith('#')) return false;
      try {
        const u = new URL(h, location.href);
        return (u.protocol !== 'http:' && u.protocol !== 'https:') || (Boolean(curOrigin) && u.origin !== curOrigin);
      } catch {
        return true;
      }
    };
    const onCaptureClick = (ev) => {
      const pathEls = ev.composedPath?.() ?? [ev.target];
      const link = pathEls.find((n) => n?.tagName === 'A' && n.href);
      if (link && isExternalHref(link.getAttribute?.('href') || link.href)) {
        ev.preventDefault();
        ev.stopImmediatePropagation();
        blockedReason ||= 'cross_origin_navigation_blocked';
      }
    };
    try {
      globalThis.open = () => {
        blockedReason ||= 'popup_window_blocked';
        return null;
      };
      if (typeof OrigPayReq === 'function') {
        const GuardedPR = function (...a) {
          const inst = Reflect.construct(OrigPayReq, a, new.target || OrigPayReq);
          Object.defineProperty(inst, 'show', {
            configurable: false,
            writable: false,
            enumerable: false,
            value: () => {
              blockedReason ||= 'payment_request_blocked';
              const ErrCtor = typeof DOMException === 'function' ? DOMException : Error;
              const p = Promise.reject(new ErrCtor('Unconfirmed payment blocked', 'NotAllowedError'));
              p.catch(() => {});
              return p;
            },
          });
          return inst;
        };
        GuardedPR.prototype = OrigPayReq.prototype;
        Object.setPrototypeOf(GuardedPR, OrigPayReq);
        globalThis.PaymentRequest = GuardedPR;
      }
      if (AnchorProto && typeof origAnchorClick === 'function') {
        AnchorProto.click = function guardedAnchorClick(...a) {
          if (isExternalHref(this?.getAttribute?.('href') || this?.href)) {
            blockedReason ||= 'cross_origin_navigation_blocked';
            return undefined;
          }
          return origAnchorClick.apply(this, a);
        };
      }
      if (interceptCommits) {
        if (typeof origFetch === 'function') {
          globalThis.fetch = function (input, init) {
            const m = init?.method || (typeof input === 'object' && input ? input.method : '') || 'GET';
            if (!isReadMethod(m)) {
              blockedReason = 'unconfirmed_commit_blocked';
              interceptedCommit = true;
              restoreInputs();
              return new Promise(() => {});
            }
            return origFetch.apply(this, arguments);
          };
        }
        if (XhrProto && typeof origXhrOpen === 'function' && typeof origXhrSend === 'function') {
          XhrProto.open = function (m, ...rest) { this.__vliveMethod = m; return origXhrOpen.call(this, m, ...rest); };
          XhrProto.send = function (...a) {
            if (!isReadMethod(this.__vliveMethod)) {
              blockedReason = 'unconfirmed_commit_blocked';
              interceptedCommit = true;
              restoreInputs();
              return undefined;
            }
            return origXhrSend.apply(this, a);
          };
        }
        if (origBeacon) {
          try {
            globalThis.navigator.sendBeacon = () => {
              blockedReason = 'unconfirmed_commit_blocked';
              interceptedCommit = true;
              restoreInputs();
              return false;
            };
          } catch {}
        }
        if (FormProto && typeof origFormSubmit === 'function') {
          FormProto.submit = function (...a) {
            if (String(this?.getAttribute?.('method') || this?.method || 'get').toLowerCase() !== 'dialog') {
              blockedReason = 'unconfirmed_commit_blocked';
              interceptedCommit = true;
              restoreInputs();
              return undefined;
            }
            return origFormSubmit.apply(this, a);
          };
        }
        if (FormProto && typeof origFormReqSubmit === 'function') {
          FormProto.requestSubmit = function (...a) {
            if (String(this?.getAttribute?.('method') || this?.method || 'get').toLowerCase() !== 'dialog') {
              blockedReason = 'unconfirmed_commit_blocked';
              interceptedCommit = true;
              restoreInputs();
              return undefined;
            }
            return origFormReqSubmit.apply(this, a);
          };
        }
      }
      globalThis.addEventListener?.('click', onCaptureClick, true);
      const out = await run();
      await Promise.resolve();
      if (interceptedCommit) return { ...refuseDrag('awaiting confirmation', 'INTERCEPTED_COMMIT'), interceptedCommit: true, dispatchedToPage: false };
      if (blockedReason) return refuseDrag(`unconfirmed purchase, popup, or external navigation blocked (${blockedReason})`, 'REFUSED', 'drawing');
      return out;
    } finally {
      globalThis.removeEventListener?.('click', onCaptureClick, true);
      globalThis.open = origOpen;
      if (OrigPayReq !== undefined) globalThis.PaymentRequest = OrigPayReq;
      if (AnchorProto && typeof origAnchorClick === 'function') AnchorProto.click = origAnchorClick;
      if (origFetch) globalThis.fetch = origFetch;
      if (XhrProto && origXhrOpen) XhrProto.open = origXhrOpen;
      if (XhrProto && origXhrSend) XhrProto.send = origXhrSend;
      if (origBeacon) {
        try { globalThis.navigator.sendBeacon = origBeacon; } catch {}
      }
      if (FormProto && origFormSubmit) FormProto.submit = origFormSubmit;
      if (FormProto && origFormReqSubmit) FormProto.requestSubmit = origFormReqSubmit;
    }
  }

  function choose(select, text) {
    const all = [...select.options];
    const find = (words) => all.find((option) => plain(option.text) === plain(words));
    const words = find(text) ? [text] : text.split(',').filter((one) => one.trim());
    const missing = words.filter((one) => !find(one)).map((one) => `"${one.trim()}"`);
    if (missing.length || !words.length) {
      const hint = isMapped?.() ? nearestOptions(missing.join(' '), all.map((o) => o.text)) : '';
      return refused(`there is no option ${missing.join(' and no option ') || '""'}${hint}`);
    }
    if (words.length > 1 && !select.multiple) return refused('a dropdown takes one option');
    enter(select);
    for (const option of all) option.selected = words.some((one) => find(one) === option);
    select.dispatchEvent(new Event('input', { bubbles: true, composed: true }));
    changed(select);
    return {};
  }

  const two = (n) => String(n).padStart(2, '0');
  const MODIFIER_SELECT_ALL_SET = new Set([
    'controlormeta+a',
    'control+a',
    'ctrl+a',
    'meta+a',
    'command+a',
    'cmd+a',
  ]);
  let pendingSelectAll = null;

  function selectAllKey(rawName) {
    const norm = String(rawName ?? '').trim().toLowerCase();
    if (!MODIFIER_SELECT_ALL_SET.has(norm)) return null;
    const element = focused() ?? document.body;
    if (isPersonal(element)) return refuseDrag(ONLY_A_PERSON, 'REFUSED', 'password field');
    const mod = norm.split('+')[0];
    const usesMeta = mod === 'meta' || mod === 'cmd' || mod === 'command';
    const init = {
      key: 'a',
      code: 'KeyA',
      ctrlKey: !usesMeta,
      metaKey: usesMeta || mod === 'controlormeta',
      bubbles: true,
      cancelable: true,
      composed: true,
    };
    const kdEvent = new KeyboardEvent('keydown', init);
    const goesOn = element.dispatchEvent(kdEvent) && !kdEvent.defaultPrevented;
    const listedCtrl = globalThis.__vliveControlForElement?.(element);
    const controlKind =
      listedCtrl?.kind ??
      (element.tagName === 'TEXTAREA' || element.tagName === 'INPUT' || element.isContentEditable ? 'text field' : '');
    const target = listedCtrl?.name ?? element.getAttribute?.('aria-label') ?? '';
    if (!goesOn) {
      element.dispatchEvent(new KeyboardEvent('keyup', init));
      pendingSelectAll = {
        status: 'noop',
        code: 'NO_CHANGE',
        controlKind,
        options: [],
        target,
        prose: 'nothing changed',
      };
      globalThis.__vliveRecordOutcome?.(pendingSelectAll);
      return {};
    }
    if (typeof element.select === 'function') element.select();
    if (typeof element.value === 'string' && typeof element.setSelectionRange === 'function') {
      try {
        element.setSelectionRange(0, element.value.length);
      } catch {}
    }
    document.execCommand?.('selectAll');
    element.dispatchEvent(new KeyboardEvent('keyup', init));
    pendingSelectAll = {
      status: 'ok',
      code: 'MODIFIER_SELECT_ALL',
      controlKind,
      options: [],
      target,
      prose: 'the page changed: all text is selected',
    };
    globalThis.__vliveRecordOutcome?.(pendingSelectAll);
    return {};
  }

  function keyStep(name, useCdp = false, step = null) {
    return selectAllKey(name) ?? key(name, useCdp, step);
  }

  function classifyRefusalOutcome(effectiveStep, res) {
    if (!res?.refused || res.__typedRecorded) return;
    const one = effectiveStep?.on ? thing(effectiveStep.on) : null;
    const expired = Date.now() > (effectiveStep?.until ?? Infinity);
    const isSelectTarget = one && (one.kind === 'dropdown' || one.kind === 'list') && one.element?.isConnected && !isOff(one.element);
    if (!expired && isSelectTarget && (effectiveStep?.do === 'click' || effectiveStep?.do === 'type')) {
      globalThis.__vliveRecordOutcome?.({
        status: 'refused',
        code: 'SELECT_NEEDS_VALUE',
        controlKind: one.kind,
        options: globalThis.__vliveOptionsOf?.(one.element) ?? [],
        target: one.name ?? '',
        prose: res.refused,
      });
      return;
    }
    const isPress = effectiveStep?.do === 'click' || effectiveStep?.do === 'type';
    const covered =
      Boolean(one && isPress && !one.isBack && one.kind !== 'cell' && one.kind !== 'drawing') &&
      (placeOf(shownBy(one.element))?.out !== '' || !freeSpot(shownBy(one.element)));
    const unreachable =
      expired ||
      Boolean(effectiveStep?.on && !one) ||
      Boolean(effectiveStep?.toOn !== undefined && !thing(effectiveStep.toOn)) ||
      Boolean(one && (!one.element?.isConnected || isOff(one.element))) ||
      covered;
    globalThis.__vliveRecordOutcome?.({
      status: 'refused',
      code: unreachable ? 'UNREACHABLE' : 'REFUSED',
      controlKind: one?.kind ?? '',
      options: [],
      target: one?.name ?? '',
      prose: res.refused,
    });
  }

  function installActHook() {
    const v = globalThis.vlive;
    if (!v?.act || v.act.__sliderClickHooked) return;
    const rawAct = v.act;
    const wrappedAct = async (step) => {
      pendingSelectAll = null;
      let effectiveStep = step;
      if (step?.do === 'click' && (globalThis.__vliveDragZoom?.() || step.dragZoom)) {
        const pt = Array.isArray(step.resolvedPoint)
          ? step.resolvedPoint
          : Array.isArray(step.at)
            ? step.at
            : Number.isFinite(step.x) && Number.isFinite(step.y)
              ? [step.x, step.y]
              : null;
        if (pt && pt.length === 2 && pt.every(Number.isFinite)) {
          const listedEl = step.on ? thing(step.on)?.element : null;
          const hitEl = pt[0] >= 0 && pt[1] >= 0 && pt[0] <= innerWidth && pt[1] <= innerHeight ? topAt(pt[0], pt[1]) : null;
          const slider = [listedEl, hitEl]
            .map((el) => (el?.type === 'range' || el?.getAttribute?.('role') === 'slider' ? el : el?.closest?.('input[type=range], [role=slider]')))
            .find(Boolean);
          if (slider) {
            effectiveStep = { ...step, do: 'drag', ...(step.on ? { on: step.on } : { from: pt }), to: pt };
          }
        }
      }
      if (
        effectiveStep?.do === 'key' &&
        MODIFIER_SELECT_ALL_SET.has(String(effectiveStep.key ?? '').trim().toLowerCase()) &&
        !isCursorThere() &&
        Date.now() <= (effectiveStep.until ?? Infinity)
      ) {
        before();
        const selRes = selectAllKey(effectiveStep.key);
        if (selRes?.refused) return selRes;
        return { page: performance.timeOrigin, first: '', on: undefined, dy: 0, isSearch: false, selectAll: pendingSelectAll };
      }
      const targetOne = effectiveStep?.on ? thing(effectiveStep.on) : null;
      globalThis.__vliveSetAttempt?.({
        do: effectiveStep?.do ?? '',
        onId: targetOne?.element ? idOf(targetOne.element) : 0,
        controlKind: targetOne?.kind ?? '',
        targetName: targetOne?.name ?? '',
        requestedValue:
          effectiveStep?.do === 'type'
            ? String(effectiveStep.text ?? '')
            : Number.isFinite(effectiveStep?.value)
              ? String(effectiveStep.value)
              : null,
      });
      const res = await rawAct(effectiveStep);
      if (pendingSelectAll && res && !res.refused) res.selectAll = pendingSelectAll;
      else if (res?.refused) classifyRefusalOutcome(effectiveStep, res);
      return res;
    };
    wrappedAct.__sliderClickHooked = true;
    v.act = wrappedAct;
  }

  globalThis.__vliveInstallHooks?.();
  globalThis.__vliveHookAct = installActHook;
  if (typeof queueMicrotask === 'function') queueMicrotask(installActHook);

  const DRAG_INTERPOLATION_STEPS = 6;
  const DEFAULT_ZOOM_DELTA = 120;
  const refuseDrag = (why, code = 'REFUSED', controlKind = '') => {
    const msg = `nothing was done: ${why}`;
    globalThis.__vliveRecordOutcome?.({ status: 'refused', code, controlKind, options: [], prose: msg });
    const out = { refused: msg, code };
    Object.defineProperty(out, '__typedRecorded', { value: true, enumerable: false });
    return out;
  };

  function belongsToElement(node, targetEl) {
    if (!node || !targetEl) return false;
    for (let cur = node; cur; cur = parentOf(cur)) {
      if (cur === targetEl || cur === targetEl.control) return true;
    }
    return false;
  }

  function resolveLiveDragDestination(toOne) {
    const rawEl = toOne?.element;
    if (!rawEl || !rawEl.isConnected || isOff(rawEl)) return null;
    if (toOne.kind !== 'cell' && toOne.kind !== 'drawing' && !isAsListed(toOne)) return null;
    if (placeOf(shownBy(rawEl))?.out) rawEl.scrollIntoView?.({ block: 'center', behavior: 'instant' });
    const destEl = shownBy(rawEl) || rawEl;
    if (!destEl?.isConnected) return null;
    if (typeof destEl.checkVisibility === 'function' && !destEl.checkVisibility({ opacityProperty: true, visibilityProperty: true })) {
      return null;
    }
    const tr = destEl.getBoundingClientRect();
    if (!(tr.width > 0 && tr.height > 0)) return null;
    const [left, right] = [Math.max(tr.left, 0), Math.min(tr.left + tr.width, innerWidth)];
    const [top, bottom] = [Math.max(tr.top, 0), Math.min(tr.top + tr.height, innerHeight)];
    if (right - left <= 2 || bottom - top <= 2) return null;
    for (const [fx, fy] of SPOTS) {
      const [tx, ty] = [left + fx * (right - left), top + fy * (bottom - top)];
      if (tx < 0 || ty < 0 || tx > innerWidth || ty > innerHeight) continue;
      const hit = topAt(tx, ty);
      if (hit && (belongsToElement(hit, destEl) || belongsToElement(hit, rawEl))) return [tx, ty];
    }
    return null;
  }

  function guardDragEndpoint(x, y, explicitOne) {
    const hit = Number.isFinite(x) && Number.isFinite(y) ? topAt(x, y) : null;
    for (const start of [explicitOne?.element, hit].filter(Boolean)) {
      for (let cur = start; cur; cur = parentOf(cur)) {
        if (isPersonal(cur)) return ONLY_A_PERSON;
        if (isChallengeElement(cur) && fits(cur, USED)) {
          return 'this checks whether a person is there, so only the person can answer it';
        }
        const isSliderOrDraggable = cur.type === 'range' || cur.getAttribute?.('role') === 'slider' || cur.getAttribute?.('draggable') === 'true';
        if (!isSliderOrDraggable && fits(cur, 'button, a[href], [role=button], input[type=submit], input[type=reset]')) {
          const listedCtrl = explicitOne ?? globalThis.__vliveControlForElement?.(cur);
          const rawButtonHit = !listedCtrl && fits(cur, 'button, [role=button], input[type=submit], input[type=reset]');
          if (listedCtrl?.asks || cur.type === 'submit' || rawButtonHit) {
            return 'cannot drag a button that submits, pays, or deletes; use click so it can be checked';
          }
        }
      }
    }
    return '';
  }

  function sliderBounds(slider) {
    const minRaw = parseFloat(slider.min || slider.getAttribute?.('aria-valuemin') || '0');
    const maxRaw = parseFloat(slider.max || slider.getAttribute?.('aria-valuemax') || '100');
    const stepStr = slider.step || slider.getAttribute?.('aria-valuestep') || '1';
    const stepRaw = stepStr === 'any' ? 0 : parseFloat(stepStr);
    const nowRaw = parseFloat(slider.value ?? slider.getAttribute?.('aria-valuenow') ?? '');
    const min = Number.isFinite(minRaw) ? minRaw : 0;
    const max = Number.isFinite(maxRaw) ? maxRaw : 100;
    return {
      min,
      max,
      isAny: stepStr === 'any',
      stepSize: Number.isFinite(stepRaw) && stepRaw > 0 ? stepRaw : 1,
      current: Number.isFinite(nowRaw) ? nowRaw : (min + max) / 2,
    };
  }

  function applyRangeSlider(slider, targetX, explicitValue) {
    if (isOff(slider) || slider.readOnly) return refuseDrag('it is switched off', 'UNREACHABLE', 'slider');
    const { min, max, isAny, stepSize, current } = sliderBounds(slider);
    const rect = slider.getBoundingClientRect();
    let raw = explicitValue;
    if (!Number.isFinite(raw)) {
      const ratio = rect.width > 0 ? Math.min(1, Math.max(0, (targetX - rect.left) / rect.width)) : 0;
      raw = min + ratio * (max - min);
    }
    const [lo, hi] = [Math.min(min, max), Math.max(min, max)];
    const snapped = isAny ? raw : min + Math.round((raw - min) / stepSize) * stepSize;
    const clamped = Number(Math.min(hi, Math.max(lo, snapped)).toFixed(6));
    const xAt = (v) => rect.left + (hi > lo ? Math.min(1, Math.max(0, (v - lo) / (hi - lo))) : 0.5) * rect.width;
    return {
      value: String(clamped),
      startX: xAt(current),
      endX: xAt(clamped),
      midY: rect.top + rect.height / 2,
    };
  }

  function dragStep(step, one, useCdp = false) {
    let [x1, y1] = Array.isArray(step.from) ? step.from : [NaN, NaN];
    const findSlider = (el) => (el?.type === 'range' || el?.getAttribute?.('role') === 'slider' ? el : el?.closest?.('input[type=range], [role=slider]'));
    if (one?.element) {
      if (!one.element.isConnected) return refuseDrag('it is no longer on the page', 'UNREACHABLE', one.kind);
      if (isOff(one.element)) return refuseDrag('it is switched off', 'UNREACHABLE', one.kind);
      if (placeOf(shownBy(one.element))?.out) one.element.scrollIntoView?.({ block: 'center', behavior: 'instant' });
      const ownSlider = findSlider(one.element);
      if ((!Number.isFinite(x1) || !Number.isFinite(y1)) && ownSlider) {
        const bounds = applyRangeSlider(ownSlider, NaN, sliderBounds(ownSlider).current);
        if (!bounds.refused) [x1, y1] = [bounds.startX, bounds.midY];
      }
      if (!Number.isFinite(x1) || !Number.isFinite(y1)) {
        const r = one.element.getBoundingClientRect();
        [x1, y1] = [r.left + r.width / 2, r.top + r.height / 2];
      }
    }
    if (!Number.isFinite(x1) || !Number.isFinite(y1)) return refuseDrag('a drag needs a start control or "from" coordinates');
    if (x1 < 0 || y1 < 0 || x1 > innerWidth || y1 > innerHeight) return refuseDrag('that place is outside the window', 'UNREACHABLE');

    const startEl = one?.element ?? topAt(x1, y1);
    const hasNamedDest = step.toOn !== undefined && step.toOn !== null;
    const toOne = hasNamedDest ? thing(step.toOn) : null;
    if (hasNamedDest && !toOne) return refuseDrag('drag destination is not reachable', 'UNREACHABLE');
    const slider = !hasNamedDest ? [startEl, topAt(x1, y1)].map(findSlider).find(Boolean) : null;

    let [x2, y2] = [NaN, NaN];
    if (hasNamedDest) {
      const liveDest = resolveLiveDragDestination(toOne);
      if (!liveDest) return refuseDrag('drag destination is not reachable', 'UNREACHABLE', toOne?.kind ?? '');
      [x2, y2] = liveDest;
    } else if (Array.isArray(step.to)) {
      [x2, y2] = step.to;
    }
    let sliderPlan = null;
    if (slider) {
      if (!Number.isFinite(x2) && !Number.isFinite(step.value)) return refuseDrag('a slider drag needs "to" coordinates or a "value"', 'REFUSED', 'slider');
      sliderPlan = applyRangeSlider(slider, x2, step.value);
      if (sliderPlan.refused) return sliderPlan;
      const clampX = (v) => Math.min(innerWidth, Math.max(0, v));
      const clampY = (v) => Math.min(innerHeight, Math.max(0, v));
      if (!Array.isArray(step.from) || (Array.isArray(step.to) && step.from[0] === step.to[0] && step.from[1] === step.to[1])) {
        [x1, y1] = [clampX(sliderPlan.startX), clampY(sliderPlan.midY)];
      }
      [x2, y2] = [clampX(sliderPlan.endX), clampY(sliderPlan.midY)];
    }
    if (!Number.isFinite(x2) || !Number.isFinite(y2)) return refuseDrag('a drag needs "to" coordinates');
    if (x2 < 0 || y2 < 0 || x2 > innerWidth || y2 > innerHeight) return refuseDrag('that place is outside the window', 'UNREACHABLE');

    const startBlock = guardDragEndpoint(x1, y1, one);
    if (startBlock) return refuseDrag(startBlock);
    const endBlock = guardDragEndpoint(x2, y2, toOne);
    if (endBlock) return refuseDrag(endBlock);

    if (useCdp) {
      return {
        cdp: {
          kind: 'drag',
          x1,
          y1,
          x2,
          y2,
          steps: DRAG_INTERPOLATION_STEPS,
          ...(slider && sliderPlan ? { sliderValue: sliderPlan.value } : {}),
        },
      };
    }

    const downTarget = topAt(x1, y1) ?? startEl ?? document.body;
    const draggableEl = downTarget?.closest?.('[draggable=true]');
    const baseOpts = { bubbles: true, cancelable: true, composed: true, view: window };
    const ptr = (cx, cy, buttons) => ({ ...baseOpts, clientX: cx, clientY: cy, buttons, pointerId: 1, pointerType: 'mouse', isPrimary: true });
    const mse = (cx, cy, buttons) => ({ ...baseOpts, clientX: cx, clientY: cy, buttons });
    downTarget.dispatchEvent(new PointerEvent('pointerover', ptr(x1, y1, 0)));
    downTarget.dispatchEvent(new MouseEvent('mouseover', mse(x1, y1, 0)));
    downTarget.dispatchEvent(new PointerEvent('pointerdown', ptr(x1, y1, 1)));
    downTarget.dispatchEvent(new MouseEvent('mousedown', mse(x1, y1, 1)));
    if (draggableEl) {
      const DragCtor = typeof DragEvent !== 'undefined' ? DragEvent : MouseEvent;
      draggableEl.dispatchEvent(new DragCtor('dragstart', mse(x1, y1, 1)));
    }

    for (let i = 1; i <= DRAG_INTERPOLATION_STEPS; i += 1) {
      const cx = x1 + ((x2 - x1) * i) / DRAG_INTERPOLATION_STEPS;
      const cy = y1 + ((y2 - y1) * i) / DRAG_INTERPOLATION_STEPS;
      const moveTarget = topAt(cx, cy) ?? downTarget;
      moveTarget.dispatchEvent(new PointerEvent('pointermove', ptr(cx, cy, 1)));
      moveTarget.dispatchEvent(new MouseEvent('mousemove', mse(cx, cy, 1)));
    }

    if (slider && sliderPlan) {
      if (slider.type === 'range') {
        applyNativeValue(slider, sliderPlan.value, 'insertText');
      } else {
        enter(slider);
        const beforeEv = makeInputEvent('beforeinput', {
          bubbles: true,
          cancelable: true,
          composed: true,
          inputType: 'insertText',
          data: sliderPlan.value,
        });
        if (slider.dispatchEvent(beforeEv) && !beforeEv.defaultPrevented) {
          slider.setAttribute?.('aria-valuenow', sliderPlan.value);
          slider.dispatchEvent(makeInputEvent('input', {
            bubbles: true,
            composed: true,
            inputType: 'insertText',
            data: sliderPlan.value,
          }));
          changed(slider);
        }
      }
    }

    const upTarget = topAt(x2, y2) ?? toOne?.element ?? downTarget;
    if (draggableEl) {
      const DragCtor = typeof DragEvent !== 'undefined' ? DragEvent : MouseEvent;
      upTarget.dispatchEvent(new DragCtor('dragenter', mse(x2, y2, 1)));
      upTarget.dispatchEvent(new DragCtor('dragover', mse(x2, y2, 1)));
      upTarget.dispatchEvent(new DragCtor('drop', mse(x2, y2, 0)));
      draggableEl.dispatchEvent(new DragCtor('dragend', mse(x2, y2, 0)));
    }
    upTarget.dispatchEvent(new PointerEvent('pointerup', ptr(x2, y2, 0)));
    upTarget.dispatchEvent(new MouseEvent('mouseup', mse(x2, y2, 0)));
    return {};
  }

  function zoomStep(step, one) {
    let [cx, cy] = Array.isArray(step.at) ? step.at : [NaN, NaN];
    if (one?.element) {
      if (!one.element.isConnected) return refuseDrag('it is no longer on the page', 'UNREACHABLE', one.kind);
      if (!Number.isFinite(cx) || !Number.isFinite(cy)) {
        const r = one.element.getBoundingClientRect();
        [cx, cy] = [r.left + r.width / 2, r.top + r.height / 2];
      }
    }
    if (!Number.isFinite(cx) || !Number.isFinite(cy)) return refuseDrag('a zoom needs a target control or "at" coordinates');
    if (cx < 0 || cy < 0 || cx > innerWidth || cy > innerHeight) return refuseDrag('that place is outside the window', 'UNREACHABLE');
    const target = topAt(cx, cy) ?? one?.element ?? document.body;
    const isOut = step.direction === 'out' || (Number.isFinite(step.scale) && step.scale < 1);
    const magnitude =
      Number.isFinite(step.scale) && step.scale > 0 && step.scale !== 1
        ? Math.max(40, Math.min(480, Math.round(Math.abs(Math.log2(step.scale)) * DEFAULT_ZOOM_DELTA)))
        : DEFAULT_ZOOM_DELTA;
    const deltaY = isOut ? magnitude : -magnitude;
    const WheelCtor = typeof WheelEvent !== 'undefined' ? WheelEvent : Event;
    const ev = new WheelCtor('wheel', {
      clientX: cx, clientY: cy, deltaX: 0, deltaY, deltaMode: 0, ctrlKey: true, bubbles: true, cancelable: true, composed: true,
    });
    if (!('deltaY' in ev)) Object.assign(ev, { clientX: cx, clientY: cy, deltaY, ctrlKey: true });
    target.dispatchEvent(ev);
    return {};
  }
  function readDigitsAt(s, pos, maxLen) {
    let end = pos;
    while (end < s.length && end - pos < maxLen && isAsciiDigit(s[end])) end += 1;
    return s.slice(pos, end);
  }
  function dayIn(text) {
    const s = String(text ?? '').trim();
    const month = readDigitsAt(s, 0, 2);
    if (!month) return s;
    const sep1 = s[month.length] ?? '';
    if (!DATE_SEPARATORS.has(sep1)) return s;
    const pos2 = month.length + 1;
    const day = readDigitsAt(s, pos2, 2);
    if (!day) return s;
    const sep2 = s[pos2 + day.length] ?? '';
    if (!DATE_SEPARATORS.has(sep2)) return s;
    const pos3 = pos2 + day.length + 1;
    const year = readDigitsAt(s, pos3, 4);
    const [mNum, dNum] = [Number(month), Number(day)];
    if (year.length !== 4 || pos3 + 4 !== s.length || mNum < 1 || mNum > 12 || dNum < 1 || dNum > 31) return s;
    return `${year}-${two(month)}-${two(day)}`;
  }
  function timeIn(text) {
    const s = String(text ?? '').trim();
    const hourStr = readDigitsAt(s, 0, 2);
    if (!hourStr) return '';
    const sep = s[hourStr.length] ?? '';
    if (sep !== ':' && sep !== '.') return '';
    const posMin = hourStr.length + 1;
    const minute = readDigitsAt(s, posMin, 2);
    if (minute.length !== 2) return '';
    const rest = s.slice(posMin + 2).trim().toLowerCase();
    let half = '';
    if (rest === 'am' || rest === 'a.m' || rest === 'am.' || rest === 'a.m.') half = 'a';
    else if (rest === 'pm' || rest === 'p.m' || rest === 'pm.' || rest === 'p.m.') half = 'p';
    else if (rest !== '') return '';
    const [h, minNum] = [Number(hourStr), Number(minute)];
    if (minNum > 59 || (half ? h > 12 : h > 23)) return '';
    return `${two(half ? (h % 12) + (half === 'p' ? 12 : 0) : h)}:${minute}`;
  }
  // Such a field makes something else of what it can't read, so that is looked at first.
  function fill(field, value, takes) {
    if (value === '') return refused(takes);
    const res = applyNativeValue(field, value, 'insertText', true);
    if (!res.ok && !res.canceled) return refused(takes);
    return {};
  }

  // Some pages answer the cursor with another field in the same place, so the typing starts a moment later.
  async function write(listed, words, useCdp = false) {
    const had = focused();
    enter(listed);
    await new Promise((resolve) => setTimeout(resolve, SETTLES_MS));
    const field = focused();
    const isInItsPlace = field !== had && fits(field, 'input, textarea, [contenteditable]') && placeOf(listed)?.out !== '';
    if (field !== listed && !isInItsPlace) return refused('the cursor does not go there');
    if (isPersonal(field)) return refused(ONLY_A_PERSON);
    const text = fits(field, 'input') ? collapseLineBreakRuns(words, false).trimEnd() : words;
    const pressEnter = fits(field, 'input') && hasTrailingLineBreak(words);
    if (useCdp && text.length > 0) {
      if (typeof field.select === 'function') field.select();
      else document.execCommand?.('selectAll');
      return { cdp: { kind: 'insertText', text, pressEnter } };
    }
    if ('value' in field && !field.isContentEditable) {
      const { goesOn, release } = press(field, text.at(-1) ?? 'Delete');
      if (goesOn) applyNativeValue(field, text, text ? 'insertText' : 'deleteContentBackward');
      release();
    } else {
      document.execCommand?.('selectAll');
      enterText(field, text);
    }
    return pressEnter ? key('Enter', useCdp) : {};
  }

  // Into a table cell: click (or double-click if needed) to open its editor, type the text, and commit with Tab or Enter.
  async function writeCell(one, words) {
    const { element, n } = one;
    const box = element.getBoundingClientRect();
    const [cx, cy] = [box.left + box.width / 2, box.top + box.height / 2];
    clickAt(cx, cy, element, 1);
    await new Promise((resolve) => setTimeout(resolve, 40));
    if (!editorAt?.(n)) {
      clickAt(cx, cy, element, 2);
      await new Promise((resolve) => setTimeout(resolve, 40));
    }
    let field = editorAt?.(n) ? focused() : element.querySelector?.('input, textarea, [contenteditable]') ?? (element.isContentEditable ? element : null);
    if (field) {
      if (isPersonal(field)) return refused(ONLY_A_PERSON);
      if ('value' in field) {
        setTo(field, words);
      } else {
        enter(field);
        if (typeof document.execCommand === 'function') {
          document.execCommand('selectAll');
          enterText(field, words);
        } else {
          field.textContent = words;
          field.dispatchEvent(new InputEvent('input', { bubbles: true, composed: true }));
        }
      }
      const endKey = field.form || fits(field, 'button, a, [role=button], summary') ? 'Tab' : 'Enter';
      key(endKey);
    } else {
      return refused('no editor opened in this cell');
    }
    await new Promise((resolve) => setTimeout(resolve, 40));
    const now = saysIn?.(n);
    if (now !== null && now !== undefined && plain(now) !== plain(words) && !(words && plain(now).includes(plain(words)))) {
      return refused(`the cell still says "${now}", no text went into it`);
    }
    return {};
  }

  function enterText(field, text) {
    const { goesOn, release } = press(field, text.at(-1) ?? 'Delete');
    if (goesOn) {
      if (typeof document.execCommand === 'function') {
        document.execCommand(text ? 'insertText' : 'delete', false, text);
      } else if ('value' in field) {
        const cur = String(field.value ?? '');
        const start = typeof field.selectionStart === 'number' ? field.selectionStart : cur.length;
        const end = typeof field.selectionEnd === 'number' ? field.selectionEnd : start;
        const next = cur.slice(0, start) + String(text ?? '') + cur.slice(end);
        applyNativeValue(field, next, text ? 'insertText' : 'deleteContentBackward');
      }
    }
    release();
  }

  // What was dictated into which field, for taking it back.
  const dictated = [];

  // Dictated words go to the cursor and overwrite nothing. A space at the beginning is only for after another word.
  async function dictate(words, useCdp = false) {
    const field = focused() ?? document.body;
    if (!field.isContentEditable && !TAKES_TEXT.includes(field.type)) return refused('no text box is chosen. Click into one first');
    if (isPersonal(field)) return refused(ONLY_A_PERSON);
    if (field.readOnly) return refused("it can't be typed in");
    const had = beforeCursor(field);
    const lastCh = had.at(-1) ?? '';
    const isAfterSpaceOrOpen = had.length === 0 || isSpaceCp(lastCh.charCodeAt(0)) || DICTATION_OPENERS.has(lastCh);
    const apart = isAfterSpaceOrOpen && words.startsWith(' ') ? words.slice(1) : words;
    const text = fits(field, 'input') ? collapseLineBreakRuns(apart, true) : apart;
    if (!text) return {};
    if (useCdp) return { cdp: { kind: 'insertText', text, dictate: true, had } };
    enterText(field, text);
    await new Promise((resolve) => setTimeout(resolve, SETTLES_MS));
    const has = beforeCursor(field);
    if (has === had) return refused('this box did not take the words');
    const added = 'value' in field ? has.slice(had.length) : text;
    dictated.push({ field, has, letters: [...added].length });
    return {};
  }

  globalThis.vlive.finishCdpDictate = (had, text) => {
    const field = focused() ?? document.body;
    const has = beforeCursor(field);
    if (has === had) return refused('this box did not take the words');
    const added = 'value' in field ? has.slice(had.length) : text;
    dictated.push({ field, has, letters: [...added].length });
    return {};
  };
  globalThis.vlive.applyNativeValue = (element, value, inputType) => applyNativeValue(element, value, inputType);

  function unsay() {
    const { field, has, letters } = dictated.at(-1) ?? {};
    if (!field || field !== focused() || beforeCursor(field) !== has) return refused('the last words are not before the cursor any more');
    dictated.pop();
    for (let left = letters; left > 0; left -= 1) getSelection().modify('extend', 'backward', 'character');
    enterText(field, '');
    return {};
  }

  function beforeCursor(field) {
    const selection = getSelection();
    const goBehind = () => (String(selection) || !selection.isCollapsed) && selection.modify('move', 'forward', 'character');
    goBehind();
    if ('value' in field) return field.value.slice(0, field.selectionEnd ?? undefined);
    selection.modify('extend', 'backward', 'documentboundary');
    const text = String(selection);
    goBehind();
    return text;
  }

  function isSearchTrigger(element) {
    if (!element || element.nodeType !== 1) return false;
    if (element.closest?.('[role=search], search')) return true;
    const href = String(element.getAttribute?.('href') ?? '').toLowerCase();
    const id = String(element.getAttribute?.('id') ?? element.id ?? '').toLowerCase();
    const cls = String(element.getAttribute?.('class') ?? element.className ?? '').toLowerCase();
    return splitAsciiTokens(`${href} ${id} ${cls}`).some((t) => t === 'search');
  }
  function noField({ element, kind, opens }) {
    if (opens) return 'it has to be pressed first, then it shows what can be chosen';
    return isSearchTrigger(element) ? 'it has to be pressed first, then it shows where to type' : `nobody can type into a ${kind}`;
  }

  function type(one, text, useCdp = false) {
    const { kind, element } = one;
    if (kind === 'cell') return writeCell(one, text);
    if (SELECT_KINDS.has(kind)) return choose(element, text);
    if (kind === 'slider') return fill(element, String(parseFloat(text.replace(',', '.'))), `this slider takes a number from ${element.min || 0} to ${element.max || 100}`);
    if (kind === 'date field') return fill(element, dayIn(text), 'a date field takes month/day/year, like 01/31/2000');
    if (kind === 'time field') return fill(element, timeIn(text), 'a time field takes a time like 09:05 AM');
    if (!hasFieldKind(kind)) return refused(noField(one));
    if (element.readOnly) return refused("it can't be typed in");
    if (element.type in LIKE) return fill(element, text.trim(), `it takes a text like ${LIKE[element.type]}`);
    return write(element, text, useCdp);
  }

  // In a field these keys do what they do for a person. Anywhere else it is up to the page whether they do something.
  function key(name, useCdp = false, step = null) {
    const gameActive = isActiveGameMode();
    const spec = parseGameKeySpec(name, gameActive);
    if (!spec.ok) {
      return spec.reason === 'disallowed_shortcut_chord'
        ? refuseDrag('disallowed shortcut chord', 'REFUSED')
        : refused('there is no such key');
    }
    let element = focused() ?? document.body;
    if (isPersonal(element) && spec.code !== 'Escape' && spec.code !== 'Tab') return refused(ONLY_A_PERSON);
    if (gameActive && isEditableFocusEl(element) && (spec.printable || spec.code === 'Space') && (spec.cdpModifiers & ~8) === 0) {
      return refuseDrag('editable focus requires type', 'REFUSED');
    }
    if (gameActive && (!element || element === document.body || element === document.documentElement)) {
      const gameEl = globalThis.vlive?.primaryGameElement?.();
      if (gameEl) {
        if (gameEl.tabIndex >= 0 || gameEl.getAttribute?.('tabindex') !== null) {
          enter(gameEl);
          globalThis.vlive?.syncCursor?.();
        }
        element = focused() && focused() !== document.body ? focused() : gameEl;
      }
    }
    let hoverFirst = null;
    if (gameActive && step && (Array.isArray(step.point) || (Number.isFinite(step.x) && Number.isFinite(step.y)))) {
      const [px, py] = Array.isArray(step.point) ? step.point : [step.x, step.y];
      if (!Number.isFinite(px) || !Number.isFinite(py) || px < 0 || py < 0 || px > innerWidth || py > innerHeight) {
        return refuseDrag('that place is outside the window', 'UNREACHABLE');
      }
      const ptEl = topAt(px, py);
      if (ptEl && isPersonal(ptEl)) return refused(ONLY_A_PERSON);
      if (useCdp) hoverFirst = { x: px, y: py };
      else {
        const hv = hoverAt(px, py, element, false);
        if (hv?.refused) return hv;
      }
    }
    const holdMs = gameActive ? clampHoldMs(step?.holdMs) : 0;
    if (useCdp) {
      if (spec.code === 'Escape') globalThis.__vliveAgentEscapeAt = Date.now();
      return {
        cdp: {
          kind: 'key',
          key: spec.key,
          code: spec.code,
          vk: spec.vk,
          modifiers: spec.cdpModifiers,
          holdMs,
          ...(hoverFirst ? { hoverFirst } : {}),
        },
      };
    }
    const init = {
      key: spec.key, code: spec.code, shiftKey: spec.shiftKey, ctrlKey: spec.ctrlKey,
      altKey: spec.altKey, metaKey: spec.metaKey, bubbles: true, cancelable: true, composed: true,
    };
    if (spec.code === 'Escape') globalThis.__vliveAgentEscapeAt = Date.now();
    const goesOn = element.dispatchEvent(new KeyboardEvent('keydown', init));
    if (goesOn && spec.cdpModifiers === 0 && spec.key in DELETES) document.execCommand?.(DELETES[spec.key]);
    if (goesOn && spec.cdpModifiers === 0 && spec.key === 'Enter') {
      const button = element.form?.querySelector('button:not([type]), [type=submit], [type=image]');
      if (fits(element, '[type=button], [type=reset], [type=submit], [type=image]')) {
        if (click(element).refused) {
          element.dispatchEvent(new MouseEvent('click', { bubbles: true, cancelable: true, composed: true, detail: 1 }));
        }
      } else if (!fits(element, 'input')) document.execCommand?.('insertLineBreak');
      else if (!button?.disabled) element.form?.requestSubmit?.(button);
    }
    if (holdMs <= 0) {
      if (spec.code === 'Escape') globalThis.__vliveAgentEscapeAt = 0;
      element.dispatchEvent(new KeyboardEvent('keyup', init));
      return {};
    }
    return (async () => {
      heldDomKeys.set(spec.code, { target: element, init });
      try {
        for (let elapsed = 0; elapsed < holdMs; ) {
          const stepMs = Math.min(50, holdMs - elapsed);
          if (!(await waitHoldSlice(stepMs))) return {};
          elapsed += stepMs;
          if (spec.code === 'Escape') globalThis.__vliveAgentEscapeAt = Date.now();
          if (elapsed < holdMs) element.dispatchEvent(new KeyboardEvent('keydown', { ...init, repeat: true }));
        }
      } finally {
        if (spec.code === 'Escape') globalThis.__vliveAgentEscapeAt = 0;
        if (heldDomKeys.has(spec.code)) {
          heldDomKeys.delete(spec.code);
          element.dispatchEvent(new KeyboardEvent('keyup', init));
        }
      }
      return {};
    })();
  }

  function areaFor(element, dy) {
    const canMove = (box) => (dy > 0 ? box.scrollTop + box.clientHeight < box.scrollHeight - 1 : box.scrollTop > 0);
    const page = document.scrollingElement;
    for (let box = element; box && box !== page; box = box.parentElement) if (isScrolled(box) && canMove(box)) return box;
    if (canMove(page)) return page;
    const size = ({ clientWidth, clientHeight }) => clientWidth * clientHeight;
    const boxes = [...document.querySelectorAll('*')].filter((box) => isScrolled(box) && canMove(box) && placeOf(box)?.out === '');
    return boxes.sort((a, b) => size(b) - size(a))[0] ?? page;
  }

  function scroll(element, dy) {
    const area = areaFor(element, dy);
    const far = Math.min((Math.abs(dy) * innerHeight) / VIEW, MOST_OF_VIEW * area.clientHeight);
    area.scrollBy({ top: Math.sign(dy) * far, behavior: 'instant' });
    return {};
  }

  async function carryOut(step, one) {
    const useCdp = step.__cdp === true;
    const clickOpts = { button: step.button, holdMs: step.holdMs };
    switch (step.do) {
      case 'click': {
        if (!one && Number.isFinite(step.x) && Number.isFinite(step.y)) {
          return clickAt(step.x, step.y, undefined, 1, useCdp, clickOpts);
        }
        if (SELECT_KINDS.has(one.kind)) return refused(`a click doesn't choose anything in a ${one.kind}. Use "type" with the option as the text`);
        if (one.kind === 'slider') return refused(ONLY_A_NUMBER);
        if (!one.isBack) {
          const guardCanvas = (isActiveGameMode() || one.isCanvas || one.element?.tagName === 'CANVAS') && step.__confirmedCommit !== true && step.approvedCommit !== true;
          return withCanvasPurchaseGuard(guardCanvas, () => click(shownBy(one.element), one, useCdp, clickOpts));
        }
        history.back();
        return {};
      }
      case 'hover': {
        if (!isActiveGameMode()) return refuseDrag('hover is only supported on active game surfaces');
        let [hx, hy] = Array.isArray(step.point) ? step.point : [step.x, step.y];
        if ((!Number.isFinite(hx) || !Number.isFinite(hy)) && one?.element) {
          const r = one.element.getBoundingClientRect();
          [hx, hy] = [r.left + r.width / 2, r.top + r.height / 2];
        }
        return hoverAt(hx, hy, one?.element, useCdp);
      }
      case 'type':
        return type(one, step.text, useCdp);
      case 'key':
        return keyStep(step.key, useCdp, step);
      case 'dictate':
        return dictate(step.text, useCdp);
      case 'unsay':
        return unsay();
      case 'drag':
        return dragStep(step, one, useCdp);
      case 'zoom':
        return zoomStep(step, one);
      default:
        return one?.kind === 'slider' ? refused(ONLY_A_NUMBER) : scroll(one?.element, step.dy);
    }
  }

  const AGENT_ESCAPE_GUARD_MS = 250;
  // Escape in the tab stops the model, but only a real press on the key (never an agent-issued CDP Escape).
  function stop({ key: name, isTrusted }) {
    if (name !== 'Escape' || !isTrusted) return;
    const agentAt = Number(globalThis.__vliveAgentEscapeAt ?? 0);
    if (agentAt > 0) {
      const age = Date.now() - agentAt;
      if (age >= -50 && age <= AGENT_ESCAPE_GUARD_MS) return;
    }
    releaseAllHeldInputs();
    globalThis.chrome?.runtime?.sendMessage?.('stop')?.catch?.(() => {});
  }
  if (globalThis.chrome?.runtime?.id || typeof globalThis.chrome?.runtime?.sendMessage === 'function') {
    addEventListener('keydown', stop, true);
  }

  const NOTICE_SELECTOR = '[role=status], [role=alert], [aria-live], dialog[open], output';
  const ASYNC_INITIATORS = new Set(['fetch', 'xmlhttprequest', 'beacon', 'ping']);
  function noticeElementsFrom(node, out) {
    if (!node) return;
    const el = node.nodeType === 1 ? node : parentOf(node);
    if (!el || el.nodeType !== 1) return;
    if (el.matches?.(NOTICE_SELECTOR)) out.add(el);
    else {
      const ancestor = el.closest?.(NOTICE_SELECTOR);
      if (ancestor) out.add(ancestor);
    }
    for (const child of el.querySelectorAll?.(NOTICE_SELECTOR) ?? []) out.add(child);
  }
  function getAsyncEntries() {
    const entries = typeof performance?.getEntriesByType === 'function' ? performance.getEntriesByType('resource') : [];
    return (entries ?? []).filter((e) => ASYNC_INITIATORS.has(String(e?.initiatorType ?? '').toLowerCase()));
  }
  function pathnameOfUrl(u) {
    if (!u) return '';
    try { return new URL(String(u), typeof location !== 'undefined' ? location.href : 'http://localhost/').pathname; } catch { return ''; }
  }
  function isNodeInForm(form, node) {
    if (!form || !node) return false;
    for (let cur = node.nodeType === 1 ? node : parentOf(node); cur; cur = parentOf(cur)) {
      if (cur === form) return true;
    }
    return false;
  }
  function formatActNotice(el, now, actedForm = null) {
    const text = splitWhitespace(el.innerText ?? el.textContent ?? '').join(' ').slice(0, 200);
    if (!text) return null;
    const rawRole = String(el.getAttribute?.('role') ?? '').toLowerCase();
    const role = rawRole || (el.tagName === 'DIALOG' ? 'dialog' : el.tagName === 'OUTPUT' ? 'status' : 'live');
    const scope = el.closest?.('form') ? 'form' : el.closest?.('dialog, [role=dialog]') ? 'dialog' : 'page';
    const inActedForm = isNodeInForm(actedForm, el);
    const hasErr = role === 'alert' || String(el.getAttribute?.('aria-invalid') ?? '').toLowerCase() === 'true';
    const kind = hasErr ? 'error' : 'info';
    return { scope, role, kind, text, inActedForm, timing: 'during_act', observedAt: now };
  }
  function collectSubmittedFormValues(actedForm) {
    if (!actedForm || actedForm.nodeType !== 1) return [];
    const vals = [];
    for (const f of actedForm.elements ?? []) {
      if (!f || f.nodeType !== 1 || isPersonal(f)) continue;
      const t = String(f.getAttribute?.('type') ?? f.type ?? '').toLowerCase();
      if (['submit', 'button', 'reset', 'image', 'hidden', 'checkbox', 'radio', 'file', 'password'].includes(t)) continue;
      const v = splitWhitespace(f.value ?? '').join(' ').trim();
      if (v.length >= 2 && !vals.includes(v)) vals.push(v.slice(0, 80));
      if (vals.length >= 8) break;
    }
    return vals;
  }
  function findDefaultSubmitter(actedForm) {
    for (const cand of actedForm?.querySelectorAll?.('button, input') ?? actedForm?.elements ?? []) {
      if (!cand || cand.nodeType !== 1 || cand.disabled || cand.hasAttribute?.('disabled')) continue;
      const ct = String(cand.getAttribute?.('type') ?? cand.type ?? '').toLowerCase();
      if ((cand.tagName === 'BUTTON' && ct !== 'button' && ct !== 'reset') || (cand.tagName === 'INPUT' && (ct === 'submit' || ct === 'image'))) {
        return cand;
      }
    }
    return null;
  }
  function resolveSubmitContext(step, one, freeTarget = null) {
    const el = one?.element ?? freeTarget ?? (step?.do === 'key' ? focused() : null);
    if (!el || el.nodeType !== 1) return { step, actedEl: null, actedForm: null, isSubmitTrigger: false, formMethod: '', formAction: '', hasExplicitAction: false, noValidate: false, submittedValues: [] };
    const actedForm = 'form' in el && el.form?.nodeType === 1 ? el.form : el.closest?.('form') ?? null;
    if (!actedForm) return { step, actedEl: el, actedForm: null, isSubmitTrigger: false, formMethod: '', formAction: '', hasExplicitAction: false, noValidate: false, submittedValues: [] };
    let isSubmitTrigger = false;
    let submitter = null;
    if (step?.do === 'click') {
      const rawType = String(el.getAttribute?.('type') ?? el.type ?? '').toLowerCase();
      const isDisclosure = Boolean(
        el.getAttribute?.('aria-expanded') || (el.getAttribute?.('aria-haspopup') && el.getAttribute?.('aria-haspopup') !== 'false'),
      );
      if (!isDisclosure && el.tagName === 'BUTTON' && rawType !== 'button' && rawType !== 'reset') { isSubmitTrigger = true; submitter = el; }
      else if (el.tagName === 'INPUT' && (rawType === 'submit' || rawType === 'image')) { isSubmitTrigger = true; submitter = el; }
    } else if (step?.do === 'key' && String(step.key ?? '').trim().toLowerCase() === 'enter') {
      if (!fits(el, 'textarea, [type=button], [type=reset]') && one?.enter !== 'shows') {
        isSubmitTrigger = true;
        submitter = findDefaultSubmitter(actedForm);
      }
    } else if (step?.do === 'type' && fits(el, 'input') && hasTrailingLineBreak(step.text) && one?.enter !== 'shows') {
      isSubmitTrigger = true;
      submitter = findDefaultSubmitter(actedForm);
    }
    const rawOverrideMethod = isSubmitTrigger && submitter ? String(submitter.getAttribute?.('formmethod') || submitter.formMethod || '').trim().toLowerCase() : '';
    const rawFormMethod = String(actedForm.getAttribute?.('method') ?? actedForm.method ?? 'get').trim().toLowerCase();
    const effMethod = ['get', 'post', 'dialog'].includes(rawOverrideMethod)
      ? rawOverrideMethod
      : (['get', 'post', 'dialog'].includes(rawFormMethod) ? rawFormMethod : 'get');
    const subHasAction = Boolean(isSubmitTrigger && submitter && (typeof submitter.hasAttribute === 'function' ? submitter.hasAttribute('formaction') : Boolean(submitter.formAction)));
    const formHasAction = Boolean(typeof actedForm.hasAttribute === 'function' ? actedForm.hasAttribute('action') : Boolean(actedForm.action));
    const rawSubAction = subHasAction ? String(submitter.formAction || submitter.getAttribute?.('formaction') || '').trim() : '';
    const rawFormAction = formHasAction ? String(actedForm.action || actedForm.getAttribute?.('action') || '').trim() : '';
    const formAction = rawSubAction || rawFormAction;
    const hasExplicitAction = Boolean(rawSubAction || rawFormAction);
    const noValidate = Boolean(
      (isSubmitTrigger && submitter && (submitter.formNoValidate === true || submitter.hasAttribute?.('formnovalidate'))) ||
      actedForm.noValidate === true ||
      actedForm.hasAttribute?.('novalidate'),
    );
    const submittedValues = isSubmitTrigger ? collectSubmittedFormValues(actedForm) : [];
    return { step, actedEl: el, actedForm, isSubmitTrigger, formMethod: effMethod, formAction, hasExplicitAction, noValidate, submittedValues };
  }
  async function withActNoticeObserver(run, submitCtx = {}) {
    const rootBody = typeof document !== 'undefined' ? document.body : null;
    const actedForm = submitCtx.actedForm?.nodeType === 1 ? submitCtx.actedForm : null;
    const actedFormId = actedForm ? idOf(actedForm) : 0;
    globalThis.vlive.__lastActedForm = actedForm;
    const preResourceLen = getAsyncEntries().length;
    const submitEvents = [];
    const clickEvents = [];
    const keydownEvents = [];
    const invalidTargets = new Set();
    const onSubmit = (ev) => {
      if (ev && actedForm && ev.target === actedForm) submitEvents.push(ev);
    };
    const onClick = (ev) => {
      if (!ev) return;
      if (!submitCtx.actedEl || ev.target === submitCtx.actedEl || isNodeInForm(submitCtx.actedEl, ev.target)) clickEvents.push(ev);
    };
    const onKeydown = (ev) => { if (ev) keydownEvents.push(ev); };
    const onInvalid = (ev) => {
      if (ev?.target && actedForm && (ev.target.form === actedForm || isNodeInForm(actedForm, ev.target))) {
        invalidTargets.add(ev.target);
      }
    };
    const eventRoot =
      typeof document?.addEventListener === 'function'
        ? document
        : typeof document?.documentElement?.addEventListener === 'function'
          ? document.documentElement
          : rootBody;
    const useCapture = eventRoot === document;
    eventRoot?.addEventListener?.('submit', onSubmit, useCapture);
    eventRoot?.addEventListener?.('click', onClick, useCapture);
    eventRoot?.addEventListener?.('keydown', onKeydown, useCapture);
    eventRoot?.addEventListener?.('invalid', onInvalid, useCapture);
    const formFields = !useCapture && actedForm?.elements ? [...actedForm.elements] : [];
    for (const f of formFields) f?.addEventListener?.('invalid', onInvalid);

    const preTexts = new Set();
    for (const existing of rootBody?.querySelectorAll?.(NOTICE_SELECTOR) ?? []) {
      const t = splitWhitespace(existing.innerText ?? existing.textContent ?? '').join(' ');
      if (t) preTexts.add(t);
    }
    const touched = new Set();
    const onRecords = (records) => {
      for (const rec of records ?? []) {
        noticeElementsFrom(rec.target, touched);
        for (const added of rec.addedNodes ?? []) noticeElementsFrom(added, touched);
      }
    };
    const observer = typeof MutationObserver === 'function' && rootBody ? new MutationObserver(onRecords) : null;
    const observing = Boolean(observer && typeof observer.observe === 'function');
    if (observing) {
      observer.observe(rootBody, {
        childList: true,
        subtree: true,
        characterData: true,
        attributes: true,
        attributeFilter: ['open', 'hidden', 'aria-hidden', 'role', 'aria-live', 'class'],
      });
    }
    let res;
    try {
      res = await run();
    } finally {
      if (observing) {
        onRecords(observer.takeRecords?.() ?? []);
        observer.disconnect?.();
      }
      eventRoot?.removeEventListener?.('submit', onSubmit, useCapture);
      eventRoot?.removeEventListener?.('click', onClick, useCapture);
      eventRoot?.removeEventListener?.('keydown', onKeydown, useCapture);
      eventRoot?.removeEventListener?.('invalid', onInvalid, useCapture);
      for (const f of formFields) f?.removeEventListener?.('invalid', onInvalid);
    }
    const now = Date.now();
    const notices = [];
    const seen = new Set();
    for (const el of touched) {
      const item = formatActNotice(el, now, actedForm);
      if (!item || preTexts.has(item.text) || seen.has(item.text)) continue;
      seen.add(item.text);
      notices.push(item);
      if (notices.length >= 6) break;
    }
    const newAsync = getAsyncEntries().slice(preResourceLen);
    const errAsync = newAsync.filter((e) => Number(e?.responseStatus) >= 400);
    const okAsync = newAsync.filter((e) => !(Number(e?.responseStatus) >= 400));
    const asyncRequestCount = okAsync.length;
    const asyncHttpErrorCount = errAsync.length;
    const asyncHttpErrorStatus = errAsync.length ? Number(errAsync[0]?.responseStatus) || 500 : 0;
    const beaconCount = newAsync.filter((e) => {
      const t = String(e?.initiatorType ?? '').toLowerCase();
      return t === 'beacon' || t === 'ping';
    }).length;
    const targetPath = submitCtx.hasExplicitAction ? pathnameOfUrl(submitCtx.formAction) : '';
    const matchingActionRequestCount = targetPath ? okAsync.filter((e) => pathnameOfUrl(e?.name) === targetPath).length : asyncRequestCount;
    const actedFormKey = actedForm
      ? String(actedForm.getAttribute?.('id') || actedForm.id || actedForm.getAttribute?.('name') || submitCtx.formAction || actedForm.tagName || '')
      : '';
    const isDialogForm = submitCtx.formMethod === 'dialog';
    const nativeSubmitted = submitEvents.some((ev) => !ev.defaultPrevented);
    const submitAttempted = Boolean(actedForm && (submitEvents.length > 0 || submitCtx.isSubmitTrigger || invalidTargets.size > 0));
    if (submitAttempted && actedForm && !submitCtx.noValidate && !isDialogForm) {
      try {
        for (const el of actedForm.querySelectorAll?.('[aria-invalid="true"]') ?? []) invalidTargets.add(el);
      } catch {}
      try {
        for (const el of actedForm.querySelectorAll?.(':invalid') ?? []) invalidTargets.add(el);
      } catch {}
      for (const f of actedForm.elements ?? []) {
        if ((typeof f?.checkValidity === 'function' && !f.checkValidity()) || f?.validity?.valid === false) invalidTargets.add(f);
      }
    }
    const invalidCount = invalidTargets.size;
    const keyEnterCancelled = Boolean(
      submitCtx.isSubmitTrigger &&
        submitCtx.step?.do === 'key' &&
        keydownEvents.some((ev) => String(ev.key ?? '').toLowerCase() === 'enter' && ev.defaultPrevented),
    );
    const clickCancelled = Boolean(submitCtx.isSubmitTrigger && submitEvents.length === 0 && clickEvents.some((ev) => ev.defaultPrevented));
    const submitEventCancelled = Boolean(submitEvents.length > 0 && !nativeSubmitted);
    const submitCancelled = Boolean(submitAttempted && !nativeSubmitted && (submitEventCancelled || clickCancelled || keyEnterCancelled));
    const validationBlockedDefault = Boolean(submitAttempted && !nativeSubmitted && invalidCount > 0);
    const formSubmitted = Boolean(nativeSubmitted && !isDialogForm && invalidCount === 0);
    const subVals = Array.isArray(submitCtx.submittedValues) ? submitCtx.submittedValues : [];
    const hasValidReceiptNode = (root) => {
      const cands = [
        ...(root?.hasAttribute?.('data-vlive-operation-receipt') ? [root] : []),
        ...(root?.querySelectorAll?.('[data-vlive-operation-receipt]') ?? []),
      ];
      return cands.some((el) => {
        const val = String(el?.getAttribute?.('data-vlive-operation-receipt') ?? '').trim();
        if (!val) return false;
        if (!subVals.length) return true;
        const txt = splitWhitespace(el?.innerText ?? el?.textContent ?? '').join(' ').toLowerCase();
        return Boolean(txt && subVals.some((v) => txt.includes(String(v).toLowerCase())));
      });
    };
    const trustedOperationReceipt = Boolean(asyncHttpErrorCount === 0 && [...touched].some(hasValidReceiptNode));
    const targetValueBound = Boolean(subVals.length > 0 && notices.some((n) => n.inActedForm && n.kind !== 'error' && subVals.some((v) => n.text.toLowerCase().includes(v.toLowerCase()))));
    globalThis.vlive.lastActNotices = notices;
    return {
      res,
      notices,
      telemetry: {
        actedFormId,
        actedFormKey,
        asyncRequestCount,
        beaconCount,
        matchingActionRequestCount,
        asyncHttpErrorCount,
        asyncHttpErrorStatus,
        submitAttempted,
        submitEventUncancelled: nativeSubmitted,
        formMethod: submitCtx.formMethod || '',
        formAction: submitCtx.formAction || '',
        hasExplicitAction: Boolean(submitCtx.hasExplicitAction),
        isDialogForm,
        validationBlockedDefault,
        formSubmitted,
        submitCancelled,
        invalidCount,
        submittedValues: subVals,
        trustedOperationReceipt,
        targetValueBound,
      },
    };
  }
  function packTelemetry(telemetry, notices) {
    return {
      ...(notices.length ? { notices } : {}),
      ...(telemetry.actedFormId ? { actedFormId: telemetry.actedFormId } : {}),
      ...(telemetry.actedFormKey ? { actedFormKey: telemetry.actedFormKey } : {}),
      ...(telemetry.asyncRequestCount > 0 ? { asyncRequestCount: telemetry.asyncRequestCount } : {}),
      ...(telemetry.beaconCount > 0 ? { beaconCount: telemetry.beaconCount } : {}),
      ...(telemetry.hasExplicitAction
        ? { hasExplicitAction: true, matchingActionRequestCount: telemetry.matchingActionRequestCount }
        : telemetry.matchingActionRequestCount > 0
          ? { matchingActionRequestCount: telemetry.matchingActionRequestCount }
          : {}),
      ...(telemetry.asyncHttpErrorCount > 0
        ? { asyncHttpErrorCount: telemetry.asyncHttpErrorCount, asyncHttpErrorStatus: telemetry.asyncHttpErrorStatus }
        : {}),
      ...(telemetry.formAction ? { formAction: telemetry.formAction } : {}),
      ...(telemetry.trustedOperationReceipt ? { trustedOperationReceipt: true } : {}),
      ...(telemetry.targetValueBound ? { targetValueBound: true } : {}),
      ...(telemetry.submittedValues?.length ? { submittedValues: telemetry.submittedValues } : {}),
      ...(telemetry.submitAttempted
        ? {
            submitAttempted: true,
            submitEventUncancelled: telemetry.submitEventUncancelled,
            formMethod: telemetry.formMethod,
            isDialogForm: telemetry.isDialogForm,
            validationBlockedDefault: telemetry.validationBlockedDefault,
            formSubmitted: telemetry.formSubmitted,
            submitCancelled: telemetry.submitCancelled,
            invalidCount: telemetry.invalidCount,
          }
        : telemetry.invalidCount > 0
          ? { invalidCount: telemetry.invalidCount }
          : {}),
    };
  }
  globalThis.vlive.takeActNotices = () => [...(globalThis.vlive.lastActNotices ?? [])];

  function canRelaxGameKeyCursor(step) {
    const sample = getActiveGameSample();
    if (!sample?.active || (sample.dialogCount ?? 0) > 0) return false;
    const cur = focused() ?? document.body;
    if (isEditableFocusEl(cur) || isPersonal(cur) || isActivatableControlEl(cur) || cur?.closest?.('form')) return false;
    const spec = parseGameKeySpec(step?.key, true);
    if (!spec.ok) return false;
    return spec.code !== 'Space' && spec.code !== 'Enter' && spec.code !== 'NumpadEnter';
  }

  return async (step) => {
    const gameActive = Boolean(step?.__gameActive || isActiveGameMode());
    const holdBudget = gameActive ? clampHoldMs(step?.holdMs) : 0;
    // A busy page gets to a step only later, and by then the person may have said stop.
    if (Date.now() > (step.until ?? Infinity) + holdBudget) return refused('the page was busy');
    if ((step.do === 'type' || step.do === 'dictate') && isPanOrMaskedSecret?.(step.text)) {
      return refused(ONLY_A_PERSON);
    }
    const useCdp = step.__cdp === true;
    const one = thing(step.on);
    const isPress = step.do === 'click' || step.do === 'type';
    const [fx, fy] = Array.isArray(step.point) && !Number.isFinite(step.x) ? step.point : [step.x, step.y];
    const isFreePoint = step.do === 'click' && !one && !step.on && Number.isFinite(fx) && Number.isFinite(fy) && (isPoint?.() || isMapped?.() || gameActive);
    if (!one && step.on) return refused('that is not on the page now');
    if (!one && isPress && !isFreePoint) return refused('a step on a website needs a thing from the list');
    if (isFreePoint) {
      if (fx < 0 || fy < 0 || fx > innerWidth || fy > innerHeight) return refused('that place is outside the window');
      const target = topAt(fx, fy);
      const isSliderEl = (el) => Boolean(el && (el.type === 'range' || el.getAttribute?.('role') === 'slider' || fits(el, 'input[type=range], [role=slider]')));
      let onDrawingOrSlider = false;
      for (let cur = target; cur; cur = parentOf(cur)) {
        const linked = cur.control || (cur.tagName === 'LABEL' && cur.htmlFor ? (cur.getRootNode?.()?.getElementById?.(cur.htmlFor) ?? document.getElementById?.(cur.htmlFor)) : null);
        if (isPersonal(cur) || (linked && isPersonal(linked))) return refused(ONLY_A_PERSON);
        const tag = String(cur.tagName ?? '').toUpperCase();
        if (tag === 'CANVAS' || tag === 'SVG' || (typeof SVGElement !== 'undefined' && cur instanceof SVGElement) || isSliderEl(cur)) onDrawingOrSlider = true;
        if (!isSliderEl(cur) && !isSliderEl(linked) && (fits(cur, USED) || (linked && fits(linked, USED)))) {
          return refused('use the letter of that button from the list so it can be checked');
        }
      }
      if (!gameActive && target && !onDrawingOrSlider) return refused('a step on a website needs a thing from the list');
      if (step.__expectedConfirmSig && globalThis.vlive?.confirmSig && globalThis.vlive.confirmSig(0) !== step.__expectedConfirmSig) {
        return { ...refused('the page has changed since you looked'), approvalStale: true };
      }
      const guardCanvas = (gameActive || target?.tagName === 'CANVAS') && step.__confirmedCommit !== true && step.approvedCommit !== true;
      before();
      const { res: freeOut, notices, telemetry } = await withActNoticeObserver(
        () => withCanvasPurchaseGuard(guardCanvas, () => clickAt(fx, fy, undefined, 1, useCdp, { button: step.button, holdMs: step.holdMs })),
        resolveSubmitContext(step, null, target),
      );
      if (freeOut?.refused) return freeOut;
      const { cdp } = freeOut ?? {};
      return {
        page: performance.timeOrigin,
        first: '',
        on: target && idOf(target),
        dy: 0,
        isSearch: false,
        dispatchedToPage: true,
        ...packTelemetry(telemetry, notices),
        ...(useCdp ? (cdp ? { cdp } : { cdpHandled: true }) : {}),
      };
    }
    if (one?.kind === 'scroll area' && isPress) return refused('a scroll area can only be scrolled');
    if (isPress && isOff(one.element)) return refused('it is switched off');
    if (isPress && one.kind !== 'link' && !isPersonal(one.element) && isChallengeElement(one.element)) {
      return refused('this checks whether a person is there, so only the person can answer it', 'HUMAN_CHALLENGE_DEFERRED');
    }
    let first = '';
    if (one?.out && isPress) {
      one.element.scrollIntoView({ block: 'center', behavior: 'instant' });
      first = `scrolled ${one.out === 'below' ? 'down' : 'up'} to it, then `;
    }
    if (isPress && !one.element.isConnected) return refused('it is no longer on the page');
    if (one ? isPress && !isAsListed(one) : step.do === 'key' && !isCursorThere() && !canRelaxGameKeyCursor(step)) {
      return refused('the page has changed since you looked');
    }
    if (isPress && !one.isBack && one.kind !== 'cell' && one.kind !== 'drawing' && placeOf(shownBy(one.element))?.out !== '') return refused('something else lies over it now');
    if (step.__expectedConfirmSig && globalThis.vlive?.confirmSig && globalThis.vlive.confirmSig(0) !== step.__expectedConfirmSig) {
      return { ...refused('the page has changed since you looked'), approvalStale: true };
    }
    before();
    const { res: actOut, notices, telemetry } = await withActNoticeObserver(
      () => carryOut(step, one),
      resolveSubmitContext(step, one),
    );
    if (actOut?.refused) return actOut;
    const { cdp } = actOut ?? {};
    return {
      page: performance.timeOrigin,
      first,
      on: one && idOf(one.element),
      dy: step.do === 'scroll' ? step.dy : 0,
      isSearch: step.do === 'type' && one.enter === 'shows',
      dispatchedToPage: true,
      ...packTelemetry(telemetry, notices),
      ...(useCdp ? (cdp ? { cdp } : { cdpHandled: true }) : {}),
    };
  };
})();
