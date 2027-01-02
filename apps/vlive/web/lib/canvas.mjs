// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

// Shared canvas dimensions, palette, and 2D drawing primitives for canvas-based tasks.

export const WIDTH = 640;
export const HEIGHT = 480;
export const MARGIN = 40;
export const BOX_HEIGHT = 46;
export const BLUE = 'rgb(40, 90, 230)';
export const RED = 'rgb(190, 30, 30)';
export const INK = 'rgb(30, 34, 42)';
export const LINE = 'rgb(140, 146, 158)';
export const PAPER = 'rgb(245, 245, 245)';
export const WHITE = 'rgb(255, 255, 255)';

export const boxAt = (boxes, x, y) =>
  boxes.find((box) => x >= box.x && x <= box.x + box.width && y >= box.y && y <= box.y + BOX_HEIGHT);

export function write(context, text, x, y, font, colour = INK) {
  context.font = font;
  context.fillStyle = colour;
  context.textBaseline = 'middle';
  context.fillText(text, x, y, WIDTH - x - MARGIN);
}

export function panel(context, { x, y, width, height = BOX_HEIGHT }, fill, border = fill, lineWidth = 2) {
  context.fillStyle = fill;
  context.fillRect(x, y, width, height);
  context.strokeStyle = border;
  context.lineWidth = lineWidth;
  context.strokeRect(x, y, width, height);
}

const MASK_BULLETS = new Set(['•', '●', '⚫', '∗', '✱']);

export function isPanOrMaskedSecret(raw) {
  const s = String(raw ?? '');
  if (s.length < 4) return false;
  const isDig = (c) => c >= '0' && c <= '9';
  const isAlnum = (c) => isDig(c) || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
  let bullets = 0;
  for (const ch of s) {
    if (MASK_BULLETS.has(ch) && ++bullets >= 4) return true;
  }
  for (let at = s.indexOf('****'); at >= 0; at = s.indexOf('****', at + 1)) {
    let [j, td] = [at + 4, 0];
    while (j < s.length && (s[j] === ' ' || s[j] === '-')) j += 1;
    while (j < s.length && isDig(s[j]) && td <= 5) { td += 1; j += 1; }
    if (td >= 2 && td <= 4 && !isDig(s[j] ?? '')) return true;
  }
  for (let i = 0; i < s.length; i += 1) {
    if (!isDig(s[i]) || isAlnum(s[i - 1] ?? '')) continue;
    let [digits, j] = ['', i];
    while (j < s.length && (isDig(s[j]) || ((s[j] === ' ' || s[j] === '-') && isDig(s[j + 1] ?? '')))) {
      if (isDig(s[j]) && digits.length <= 20) digits += s[j];
      j += 1;
    }
    if (digits.length > 19) { i = j - 1; continue; }
    if (digits.length < 13 || isAlnum(s[j] ?? '') || [...digits].every((d) => d === digits[0])) continue;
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

// Self-contained MAIN-world action guard and one-way network telemetry tracker (zero outer closures for executeScript).
export function mainWorldActGuard(phase, opts = {}) {
  const g = globalThis;
  const cur = g.__vliveMainGuard;
  const inToken = String(opts?.guardToken ?? '');
  if (phase === 'guard_settle' || phase === 'guard_uninstall') {
    return typeof cur === 'function' ? cur(phase, inToken) : null;
  }
  if (phase !== 'guard_install') return null;
  if (typeof cur === 'function') cur('guard_uninstall', String(opts?.prevToken ?? inToken));

  const state = {
    blocking: opts?.confirmedCommit !== true,
    interceptCommits: Boolean(opts?.interceptCommits),
    allowCrossOrigin: Boolean(opts?.allowCrossOrigin),
    blocked: '',
    interceptedCommit: false,
    inFlight: 0,
    beaconCount: 0,
    httpErrorCount: 0,
    lastErrorStatus: 0,
  };

  const snapshots = [];
  if (state.interceptCommits && typeof g.document?.querySelectorAll === 'function') {
    let count = 0;
    for (const el of g.document.querySelectorAll('input, select, textarea')) {
      if (!el || count >= 256) break;
      snapshots.push({ el, value: el.value, checked: el.checked, selectedIndex: el.selectedIndex });
      count += 1;
    }
  }
  const restoreInputs = () => {
    for (const snap of snapshots) {
      const { el } = snap;
      if (!el) continue;
      try {
        if (typeof snap.checked === 'boolean' && el.checked !== snap.checked) el.checked = snap.checked;
        if (typeof snap.selectedIndex === 'number' && el.tagName === 'SELECT' && el.selectedIndex !== snap.selectedIndex) {
          el.selectedIndex = snap.selectedIndex;
        }
        if (typeof snap.value === 'string' && el.tagName !== 'SELECT' && el.value !== snap.value) {
          const setter = Object.getOwnPropertyDescriptor(Object.getPrototypeOf(el) || {}, 'value')?.set;
          if (typeof setter === 'function') setter.call(el, snap.value);
          else el.value = snap.value;
        }
      } catch {}
    }
  };

  const isSafeReadMethod = (m) => {
    const u = String(m || 'GET').trim().toUpperCase();
    return u === 'GET' || u === 'HEAD' || u === 'OPTIONS';
  };
  const isStructuralSearchForm = (form) => {
    if (!form || typeof form.getAttribute !== 'function') return false;
    const m = String(form.getAttribute('method') || form.method || 'get').trim().toLowerCase();
    if (m !== 'get') return false;
    const qAll = typeof form.querySelectorAll === 'function' ? [...form.querySelectorAll('input, select, textarea')] : [];
    for (const f of qAll) {
      const t = String(f.getAttribute?.('type') || f.type || '').toLowerCase();
      if (t === 'password' || t === 'file') return false;
      const ac = String(f.getAttribute?.('autocomplete') || '').toLowerCase();
      for (const tok of ac.split(' ')) {
        if (tok === 'current-password' || tok === 'new-password' || tok === 'one-time-code' || tok.startsWith('cc-') || tok.startsWith('transaction-')) return false;
      }
    }
    if (typeof form.closest === 'function' && form.closest('[role=search], search')) return true;
    const hasExplicitSearch = qAll.some((f) => {
      const t = String(f.getAttribute?.('type') || f.type || '').toLowerCase();
      const role = String(f.getAttribute?.('role') || '').toLowerCase();
      const hint = String(f.getAttribute?.('enterkeyhint') || '').toLowerCase();
      return t === 'search' || role === 'searchbox' || hint === 'search';
    });
    const hasQ = hasExplicitSearch || qAll.some((f) => f.tagName !== 'TEXTAREA' && String(f.getAttribute?.('name') || f.name || '').toLowerCase() === 'q');
    if (!hasQ || (!hasExplicitSearch && !(typeof form.hasAttribute === 'function' && form.hasAttribute('action')))) return false;
    const nonText = new Set(['hidden', 'submit', 'button', 'reset', 'image', 'checkbox', 'radio', 'range', 'color', 'file']);
    let textCount = 0;
    for (const f of qAll) {
      const t = String(f.getAttribute?.('type') || f.type || 'text').toLowerCase();
      if (f.tagName === 'INPUT' && (t === 'email' || t === 'tel')) return false;
      if (f.tagName === 'TEXTAREA') return false;
      if (f.tagName === 'INPUT' && !nonText.has(t)) textCount += 1;
    }
    return textCount <= 2;
  };

  const curOrigin = typeof g.location?.origin === 'string' ? g.location.origin : '';
  const isExternalHref = (rawHref) => {
    const h = String(rawHref ?? '').trim();
    if (!h || h.startsWith('#')) return false;
    try {
      const u = new URL(h, g.location?.href || 'http://localhost/');
      return (u.protocol !== 'http:' && u.protocol !== 'https:') || (Boolean(curOrigin) && u.origin !== curOrigin);
    } catch {
      return true;
    }
  };

  const origOpen = g.open;
  const OrigPR = g.PaymentRequest;
  const AnchorProto = g.HTMLAnchorElement?.prototype;
  const origAnchorClick = AnchorProto?.click;
  const FormProto = g.HTMLFormElement?.prototype;
  const origFormSubmit = FormProto?.submit;
  const origFormReqSubmit = FormProto?.requestSubmit;
  const origFetch = g.fetch;
  const XhrProto = g.XMLHttpRequest?.prototype;
  const origXhrOpen = XhrProto?.open;
  const origXhrSend = XhrProto?.send;
  const nav = g.navigator;
  const origBeacon = typeof nav?.sendBeacon === 'function' ? nav.sendBeacon : null;

  const onCaptureClick = (ev) => {
    if (!state.blocking || state.allowCrossOrigin) return;
    const pathEls = ev?.composedPath?.() ?? [ev?.target];
    const link = pathEls.find((n) => n?.tagName === 'A' && (n.href || n.getAttribute?.('href')));
    if (link && isExternalHref(link.getAttribute?.('href') || link.href)) {
      ev.preventDefault?.();
      ev.stopImmediatePropagation?.();
      state.blocked ||= 'cross_origin_navigation_blocked';
    }
  };
  const onCaptureSubmit = (ev) => {
    if (!state.blocking) return;
    const form = ev?.target;
    const sub = ev?.submitter;
    const fa = sub?.getAttribute?.('formaction') || form?.getAttribute?.('action') || form?.action || '';
    if (!state.allowCrossOrigin && isExternalHref(fa)) {
      ev.preventDefault?.();
      ev.stopImmediatePropagation?.();
      state.blocked ||= 'cross_origin_navigation_blocked';
      return;
    }
    if (!state.interceptCommits) return;
    const fm = String(sub?.getAttribute?.('formmethod') || form?.getAttribute?.('method') || form?.method || 'get').trim().toLowerCase();
    if (fm === 'dialog') return;
    if (fm === 'post' || !isStructuralSearchForm(form)) {
      ev.preventDefault?.();
      ev.stopImmediatePropagation?.();
      state.blocked = 'unconfirmed_commit_blocked';
      state.interceptedCommit = true;
      restoreInputs();
    }
  };

  if (state.blocking) {
    g.open = () => {
      if (state.blocking) {
        state.blocked ||= 'popup_window_blocked';
        return null;
      }
      return typeof origOpen === 'function' ? origOpen() : null;
    };
    if (typeof OrigPR === 'function') {
      const GuardedPR = function (...a) {
        const inst = Reflect.construct(OrigPR, a, new.target || OrigPR);
        if (state.blocking) {
          Object.defineProperty(inst, 'show', {
            configurable: false,
            writable: false,
            enumerable: false,
            value: () => {
              state.blocked ||= 'payment_request_blocked';
              const ErrCtor = typeof g.DOMException === 'function' ? g.DOMException : Error;
              const p = Promise.reject(new ErrCtor('Unconfirmed payment blocked', 'NotAllowedError'));
              p.catch(() => {});
              return p;
            },
          });
        }
        return inst;
      };
      GuardedPR.prototype = OrigPR.prototype;
      Object.setPrototypeOf(GuardedPR, OrigPR);
      g.PaymentRequest = GuardedPR;
    }
    if (AnchorProto && typeof origAnchorClick === 'function' && !state.allowCrossOrigin) {
      AnchorProto.click = function (...a) {
        if (state.blocking && isExternalHref(this?.getAttribute?.('href') || this?.href)) {
          state.blocked ||= 'cross_origin_navigation_blocked';
          return undefined;
        }
        return origAnchorClick.apply(this, a);
      };
    }
    if (FormProto && (state.interceptCommits || !state.allowCrossOrigin)) {
      if (typeof origFormSubmit === 'function') {
        FormProto.submit = function (...a) {
          const fa = this?.getAttribute?.('action') || this?.action || '';
          if (state.blocking && !state.allowCrossOrigin && isExternalHref(fa)) {
            state.blocked ||= 'cross_origin_navigation_blocked';
            return undefined;
          }
          const fm = String(this?.getAttribute?.('method') || this?.method || 'get').trim().toLowerCase();
          if (state.blocking && state.interceptCommits && fm !== 'dialog' && (fm === 'post' || !isStructuralSearchForm(this))) {
            state.blocked = 'unconfirmed_commit_blocked';
            state.interceptedCommit = true;
            restoreInputs();
            return undefined;
          }
          return origFormSubmit.apply(this, a);
        };
      }
      if (typeof origFormReqSubmit === 'function') {
        FormProto.requestSubmit = function (sub, ...rest) {
          const fa = sub?.getAttribute?.('formaction') || this?.getAttribute?.('action') || this?.action || '';
          if (state.blocking && !state.allowCrossOrigin && isExternalHref(fa)) {
            state.blocked ||= 'cross_origin_navigation_blocked';
            return undefined;
          }
          const fm = String(sub?.getAttribute?.('formmethod') || this?.getAttribute?.('method') || this?.method || 'get').trim().toLowerCase();
          if (state.blocking && state.interceptCommits && fm !== 'dialog' && (fm === 'post' || !isStructuralSearchForm(this))) {
            state.blocked = 'unconfirmed_commit_blocked';
            state.interceptedCommit = true;
            restoreInputs();
            return undefined;
          }
          return origFormReqSubmit.call(this, sub, ...rest);
        };
      }
    }
    g.document?.addEventListener?.('click', onCaptureClick, true);
    g.document?.addEventListener?.('submit', onCaptureSubmit, true);
  }

  if (typeof origFetch === 'function') {
    g.fetch = function (input, init) {
      const m = init?.method || (typeof input === 'object' && input ? input.method : '') || 'GET';
      if (state.blocking && state.interceptCommits && !isSafeReadMethod(m)) {
        state.blocked = 'unconfirmed_commit_blocked';
        state.interceptedCommit = true;
        restoreInputs();
        return new Promise(() => {});
      }
      state.inFlight += 1;
      try {
        const p = origFetch.apply(this, arguments);
        if (p && typeof p.then === 'function') {
          p.then(
            (res) => {
              state.inFlight = Math.max(0, state.inFlight - 1);
              const st = Number(res?.status) || 0;
              if (st >= 400) {
                state.httpErrorCount += 1;
                state.lastErrorStatus ||= st;
              }
            },
            () => { state.inFlight = Math.max(0, state.inFlight - 1); },
          );
        } else {
          state.inFlight = Math.max(0, state.inFlight - 1);
        }
        return p;
      } catch (err) {
        state.inFlight = Math.max(0, state.inFlight - 1);
        throw err;
      }
    };
  }

  if (XhrProto && typeof origXhrOpen === 'function' && typeof origXhrSend === 'function') {
    XhrProto.open = function (method, ...rest) {
      this.__vliveMethod = String(method || 'GET');
      return origXhrOpen.call(this, method, ...rest);
    };
    XhrProto.send = function (...a) {
      if (state.blocking && state.interceptCommits && !isSafeReadMethod(this.__vliveMethod)) {
        state.blocked = 'unconfirmed_commit_blocked';
        state.interceptedCommit = true;
        restoreInputs();
        return undefined;
      }
      state.inFlight += 1;
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        state.inFlight = Math.max(0, state.inFlight - 1);
        const st = Number(this?.status) || 0;
        if (st >= 400) {
          state.httpErrorCount += 1;
          state.lastErrorStatus ||= st;
        }
      };
      if (typeof this.addEventListener === 'function') {
        this.addEventListener('loadend', finish, { once: true });
      }
      try {
        return origXhrSend.apply(this, a);
      } catch (err) {
        finish();
        throw err;
      }
    };
  }

  if (nav && origBeacon) {
    try {
      nav.sendBeacon = function (...a) {
        if (state.blocking && state.interceptCommits) {
          state.blocked = 'unconfirmed_commit_blocked';
          state.interceptedCommit = true;
          restoreInputs();
          return false;
        }
        const ok = origBeacon.apply(this, a);
        if (ok !== false) state.beaconCount += 1;
        return ok;
      };
    } catch {}
  }

  let settled = false;
  const settle = () => {
    if (settled) return;
    settled = true;
    state.blocking = false;
    g.document?.removeEventListener?.('click', onCaptureClick, true);
    g.document?.removeEventListener?.('submit', onCaptureSubmit, true);
    if (origOpen !== undefined) g.open = origOpen;
    if (OrigPR !== undefined) g.PaymentRequest = OrigPR;
    if (AnchorProto && origAnchorClick) AnchorProto.click = origAnchorClick;
    if (FormProto && origFormSubmit) FormProto.submit = origFormSubmit;
    if (FormProto && origFormReqSubmit) FormProto.requestSubmit = origFormReqSubmit;
  };
  const uninstall = () => {
    settle();
    if (origFetch) g.fetch = origFetch;
    if (XhrProto && origXhrOpen) XhrProto.open = origXhrOpen;
    if (XhrProto && origXhrSend) XhrProto.send = origXhrSend;
    if (nav && origBeacon) {
      try { nav.sendBeacon = origBeacon; } catch {}
    }
    if (g.__vliveMainGuard === ctrl) delete g.__vliveMainGuard;
    return { blocked: state.blocked, interceptedCommit: state.interceptedCommit, inFlightRequestCount: state.inFlight, beaconCount: state.beaconCount, httpErrorCount: state.httpErrorCount, lastErrorStatus: state.lastErrorStatus };
  };
  const expectedToken = inToken;
  const ctrl = Object.freeze((phaseArg, tok = '') => {
    if (expectedToken && String(tok ?? '') !== expectedToken) return null;
    if (phaseArg === 'guard_settle') return (settle(), { blocked: state.blocked, interceptedCommit: state.interceptedCommit });
    return phaseArg === 'guard_uninstall' ? uninstall() : null;
  });
  try { Object.defineProperty(g, '__vliveMainGuard', { value: ctrl, configurable: true, writable: false, enumerable: false }); } catch {}
  return { installed: true };
}

// Self-contained isolated-world point guard resolving <label> targets and restricting non-game point clicks (zero closures).
export function pointClickGuard(x, y, hoverOnly, inGame) {
  const v = globalThis.vlive;
  const top = v?.topAt?.(x, y);
  const isSlider = (el) => Boolean(el && (el.type === 'range' || el.getAttribute?.('role') === 'slider' || v.fits?.(el, 'input[type=range], [role=slider]')));
  let onDrawingOrSlider = false;
  for (let cur = top; cur; cur = v?.parentOf?.(cur)) {
    const linked = cur.control || (cur.tagName === 'LABEL' && cur.htmlFor ? (cur.getRootNode?.()?.getElementById?.(cur.htmlFor) ?? document.getElementById?.(cur.htmlFor)) : null);
    if (v.isPersonal?.(cur) || (linked && v.isPersonal?.(linked))) return 'nothing was done: only the person types a password, a code or the number of a card';
    const tag = String(cur.tagName ?? '').toUpperCase();
    if (tag === 'CANVAS' || tag === 'SVG' || (typeof SVGElement !== 'undefined' && cur instanceof SVGElement) || isSlider(cur)) onDrawingOrSlider = true;
    if (!hoverOnly && !isSlider(cur) && !isSlider(linked) && (v.fits?.(cur, v.USED) || (linked && v.fits?.(linked, v.USED)))) {
      return 'nothing was done: use the letter of that button from the list so it can be checked';
    }
  }
  if (!hoverOnly && !inGame && top && !onDrawingOrSlider) return 'nothing was done: a step on a website needs a thing from the list';
  return '';
}
