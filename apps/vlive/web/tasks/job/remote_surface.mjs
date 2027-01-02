// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { normalizePointStep, validateHostGameKey } from '../../lib/surface_driver.mjs';
import { diffCanvasLuma } from '../../lib/luma.mjs';

export const REMOTE_CAPTURE_MIN_GAP_MS = 556;
export const ONLY_A_PERSON_REFUSAL = 'nothing was done: only the person types a password, a code or the number of a card';
export const COMMIT_HOLD_REFUSAL = 'awaiting confirmation: action triggers a purchase, payment, or destructive OS operation';
const part = Object.freeze({ x: 0, y: 0, width: 640, height: 480 });
const rect = Object.freeze({ x: 0, y: 0, w: 640, h: 480 });
const empty = Object.freeze([]);
const protectedPage = Object.freeze({ kind: 'page', name: 'Protected surface', now: 'access_denied', accessDenied: true, n: 0 });
const ops = ['click', 'drag', 'hover', 'key', 'type', 'dictate', 'scroll', 'wait', 'done'];
const typing = op => op === 'type' || op === 'dictate';
function sameSource(a, b, checkFocus = true) {
  const keys = ['envInstanceId', 'surfaceKey', 'windowId', 'windowGeneration', 'docGeneration', 'taskRevision', 'units', 'scale',
    'focusedWindowId', 'focusedElementId'];
  return a && b && keys.every(k => a[k] === b[k] || k === 'focusedElementId' && !checkFocus ||
    ['focusedWindowId', 'focusedElementId'].includes(k) && !Object.hasOwn(b, k)) &&
    b.origin?.length === 2 && a.origin?.every((v, i) => b.origin[i] === v);
}
function outcome(frameObsId, reason, changed = false, mappedPoint = null, sent = !reason) {
  const status = reason ? (sent && reason === 'aborted' ? 'unknown' : 'refused') : changed ? 'ok' : 'noop';
  const code = status === 'unknown' ? 'UNKNOWN' : reason === COMMIT_HOLD_REFUSAL ? 'AWAITING_CONFIRMATION' : reason ? 'REFUSED' : changed ? 'OK' : 'NOOP';
  const result = reason || (changed ? 'the surface changed' : 'nothing changed');
  const preInputRefused = !!reason && !sent;
  const issuedInput = Object.freeze({ dispatchedToPage: sent, preInputRefused });
  const driverReceipt = Object.freeze({ status, code, changed, targetChanged: changed, mappedPoint, frameObsId,
    preInputRefused, issuedInput, effectOccurred: changed,
    formSubmitted: false, submitCancelled: false, actedFormCleared: false, asyncRequestCount: 0, invalidCount: 0,
    notices: reason ? Object.freeze([reason]) : empty });
  return { ...driverReceipt, ok: status === 'ok', result, reason, receiptStatus: status, driverReceipt };
}
function pointInView(p, space) {
  if (space !== 'norm1000' || !Array.isArray(p)) return p;
  if (![p[0], p[1]].every(Number.isFinite)) return null;
  return [p[0] * 0.64, p[1] * 0.48];
}
function hit(box, p) {
  if (!Array.isArray(box) || !p) return false;
  const [x, y, w, h] = box;
  return p[0] >= x && p[1] >= y && p[0] < x + w && p[1] < y + h;
}
function center(box) {
  return box && [box[0] + box[2] / 2, box[1] + box[3] / 2];
}
function named(controls, id) {
  const matches = controls.filter(c => id === c.n || typeof id === 'string' && (String(c.n) === id || c.tag === id));
  return matches.length === 1 ? matches[0] : null;
}

export class RemoteSurface {
  #bridge; #onEnd; #opts; #now; #sleep; #frame; #dirty = false; #game = false;
  #tail = Promise.resolve(); #closing; #generation = 0; #spent = new Set(); #published;
  #last = -Infinity; #finished = -Infinity; #count = 0; #hits = 0; #shortest = Infinity;
  constructor(bridge, onEnd = null, options = {}) {
    if (!bridge?.adapter || typeof bridge.getLastObservation !== 'function') throw new TypeError('Surface bridge required');
    this.#bridge = bridge;
    this.#onEnd = onEnd;
    this.#opts = { ...options };
    this.#now = options.nowFn ?? bridge.nowFn ?? (() => performance.now());
    this.#sleep = options.sleepFn ?? bridge.sleepFn ?? (ms => new Promise(resolve => setTimeout(resolve, ms)));
  }
  get capabilities() { return this.#bridge.remoteMeta ?? this.#bridge.adapter.capabilities; }
  get source() { return this.#frame?.look.source ?? null; }
  get envInstanceId() { return this.source?.envInstanceId; }
  get surfaceKey() { return this.source?.surfaceKey; }
  get docGeneration() { return this.source?.docGeneration; }
  supportedOps() { return this.capabilities.supportedOps ?? ops; }
  interrupt() { return this.releaseHeldInputs(); }
  get controls() { return this.#frame?.look.controls ?? empty; }
  get captureStats() {
    return Object.freeze({ count: this.#count, captures: this.#count, cacheHits: this.#hits,
      lastCaptureAt: this.#count ? this.#last : null, minGapMs: this.#count > 1 ? this.#shortest : null });
  }
  #queue(operation) {
    const result = this.#tail.then(() => {
      if (this.#closing) throw new Error('Surface closed');
      return operation();
    });
    this.#tail = result.catch(() => {});
    return result;
  }
  async open(fixes = []) {
    const game = this.#opts.gameSurface === true && (Array.isArray(fixes) ? fixes.includes('gamePlay') : fixes?.gamePlay === true);
    return this.#queue(async () => {
      if (this.#game !== game) this.#dirty = true;
      this.#game = game;
      return (await this.#publish()).look;
    });
  }
  async #capture() {
    // Host latency varies. A start-to-start timer can put actual remote screenshots too close together.
    let remaining = this.#finished + REMOTE_CAPTURE_MIN_GAP_MS - this.#now();
    if (remaining > 0) {
      if (this.#frame && !this.#dirty) { this.#hits++; return this.#frame; }
      let stalled = 0;
      while (remaining > 0) {
        const then = this.#now();
        await this.#sleep(Math.ceil(remaining));
        const now = this.#now();
        if (now <= then && ++stalled >= 3) throw new Error('Capture clock did not advance');
        remaining = this.#finished + REMOTE_CAPTURE_MIN_GAP_MS - now;
      }
    }
    if (this.#closing) throw new Error('Surface closed');
    const now = this.#now();
    this.#shortest = Math.min(this.#shortest, now - this.#last);
    this.#last = now;
    this.#count++;
    this.#dirty = true;
    let capture;
    try { capture = await this.#bridge.adapter.observe(); }
    finally { this.#finished = this.#now(); }
    if (this.#closing) throw new Error('Surface closed');
    const raw = this.#bridge.getLastObservation(), obsId = capture.obsId;
    const denied = !raw || raw.accessDenied === true, active = this.#game && !denied;
    const page = { kind: 'page', n: 0, name: raw?.windowTitle || 'Remote surface', now: obsId };
    if (active) page.primaryGameRect = rect;
    const controls = denied ? [protectedPage] : [Object.freeze(page), ...(raw.controls ?? [])];
    const picture = denied ? '' : raw.viewPicture ?? raw.pictureDataUrl ?? '';
    const fields = ['envInstanceId', 'surfaceKey', 'windowId', 'windowGeneration', 'docGeneration', 'taskRevision', 'units', 'scale'];
    const fallback = Object.fromEntries(fields.map(k => [k, raw?.[k]]));
    const singleUse = Boolean(this.capabilities?.singleUseObservation);
    const source = Object.freeze({ ...fallback, ...raw?.source, singleUse, hasImage: !!picture, accessDenied: denied, obsId, observationId: obsId, observation_id: obsId,
      origin: Object.freeze([...(raw?.source?.origin ?? [0, 0])]) });
    const look = Object.freeze({ ...source, source, singleUse, picture, hasImage: !!picture, accessDenied: denied,
      scale: source.scale ?? 1, part, controls: Object.freeze(controls) });
    const luma16x16 = denied || !capture.luma16x16 ? null : Object.freeze(capture.luma16x16.slice());
    const uniformReadback = !denied && capture.uniformReadback === true;
    const sample = Object.freeze({ ...source, source, active, kind: this.capabilities.kind, rect, luma16x16, uniformReadback,
      visualSensing: luma16x16 && !uniformReadback ? 'remote_rgba' : 'degraded', boardLines: empty, gameHud: empty });
    this.#dirty = false;
    return this.#frame = { look, sample, obsId, denied, sensitive: !!raw?.isSensitiveFocus };
  }
  async #publish() {
    const frame = await this.#capture();
    this.#published = frame;
    return frame;
  }
  async look() { return this.#queue(async () => (await this.#publish()).look); }
  async sampleGameSurface() { return this.#queue(async () => (await this.#publish()).sample); }
  #plan(input, frame) {
    const step = normalizePointStep(input), op = step.do;
    const { controls } = frame.look;
    if (frame.denied) return 'protected_window_blocked';
    if (!ops.includes(op)) return 'unsupported_operation';
    const target = step.on != null ? named(controls, step.on) : null;
    const dest = step.toOn != null ? named(controls, step.toOn) : null;
    if (step.on != null && !target || step.toOn != null && !dest) return 'unknown_control';
    const space = step.coordinateSpace ?? step.space ?? this.#opts.coordinateSpace ?? 'view';
    if (!['norm1000', 'view', 'view640'].includes(space)) return 'unknown_coordinate_space';
    const pixel = ['x', 'y', 'point', 'from', 'to'].some(k => step[k] !== undefined);
    const directed = this.capabilities.supportsDirectedElementAct === true && target?.elementId != null &&
      !pixel && (this.capabilities.directedOps ?? ['click', 'hover', 'type']).includes(typing(op) ? 'type' : op);
    const points = [];
    let missing = false;
    if (op === 'drag') {
      step.from = step.from == null ? center(target?.box) : pointInView(step.from, space);
      step.to = step.to == null ? center(dest?.box) : pointInView(step.to, space);
      points.push(step.from, step.to);
    } else if (!directed && (op === 'click' || op === 'hover' || op === 'key' && pixel)) {
      const point = pixel ? pointInView([step.x, step.y], space) : center(target?.box);
      if (!point) missing = true;
      else {
        [step.x, step.y] = point;
        step.point = point;
        points.push(point);
      }
    }
    const focused = controls.find(c => c.focused);
    const targets = [target, dest, ...controls.filter(c => c.focused || points.some(p => hit(c.box, p)))].filter(Boolean);
    const sensitive = frame.sensitive || targets.some(c => c.isPersonal);
    if (sensitive && (typing(op) || op === 'click' || op === 'drag' ||
        op === 'key' && !['escape', 'esc', 'tab'].includes(String(step.key).toLowerCase()))) return ONLY_A_PERSON_REFUSAL;
    if (targets.some(c => c.asks) && step.approvedCommit !== true) return COMMIT_HOLD_REFUSAL;
    if (op !== 'done' && !this.supportedOps().includes(typing(op) ? 'type' : op)) return 'unsupported_operation';
    if (missing) return 'missing_target';
    if (typing(op) && typeof step.text !== 'string') return 'missing_text';
    if (typing(op) && !directed && target && focused && focused !== target) return 'wrong_focus';
    if (step.button != null && !['left', 'right', 'middle'].includes(step.button)) return 'invalid_button';
    const opts = { focusedCtrl: focused ?? target, isSensitive: sensitive, gameSurfaceActive: frame.sample.active, signal: input.signal };
    if (op === 'key') {
      const auth = validateHostGameKey(step, opts);
      if (!auth.ok) return auth.refuse;
    }
    return { step: { ...step, frameObsId: frame.obsId }, opts, directed, target };
  }
  async act(step = {}) {
    const epoch = this.#generation, { signal, ...rest } = step;
    const input = { ...structuredClone(rest), signal };
    return this.#queue(() => this.#execute(input, epoch));
  }
  async #execute(input, epoch) {
    const cancelled = () => epoch !== this.#generation || input.signal?.aborted || this.#closing;
    const scope = input.expectedScope ?? input.source;
    const aliases = [input.frameObsId, input.targetSpec?.frameObsId, input.obsId, input.observationId, input.observation_id,
      scope?.observationId, scope?.obsId, scope?.observation_id].filter(v => v != null), requested = aliases[0];
    const single = this.capabilities.singleUseObservation;
    let id = requested ?? this.#published?.obsId, sent = false;
    const refuse = reason => outcome(id ?? '', reason, false, null, sent);
    if (cancelled()) return refuse('aborted');
    if (aliases.some(v => v !== requested)) return refuse('stale_or_missing_frame_obs_id');
    if (single && this.#spent.has(id)) return refuse('consumed_single_use_frame');
    if (!this.#frame) await this.#publish();
    let frame = this.#published ?? this.#frame;
    if (scope && !sameSource(frame.look.source, scope)) return refuse('host_scope_changed');
    id ??= frame.obsId;
    if (requested != null && requested !== frame.obsId) return refuse('stale_or_missing_frame_obs_id');
    let plan = this.#plan(input, frame);
    if (typeof plan === 'string') return refuse(plan);
    if (this.#dirty || frame !== this.#frame) {
      if (requested != null) return refuse('stale_or_missing_frame_obs_id');
      const prior = plan.target, before = frame.look.source;
      frame = await this.#capture();
      if (!sameSource(before, frame.look.source)) return refuse('host_scope_changed');
      plan = this.#plan(input, frame);
      if (typeof plan === 'string') return refuse(plan);
      // A live counter may update a label. Approval, however, must never follow a renamed purchase.
      const next = plan.target;
      if (prior && (prior.elementId !== next?.elementId || prior.kind !== next?.kind || prior.of !== next?.of ||
          prior.asks !== next?.asks || prior.risk !== next?.risk || prior.priceAmount !== next?.priceAmount ||
          prior.name !== next?.name && (prior.elementId == null || prior.asks || next?.asks || input.approvedCommit === true))) {
        return refuse('target_changed');
      }
    }
    this.#published = frame;
    id = frame.obsId;
    if (cancelled()) return refuse('aborted');
    const { step, directed, opts, target } = plan, { do: op, text, button } = step;
    const targetElementId = target?.elementId ?? null;
    if (scope?.targetElementId != null && scope.targetElementId !== targetElementId) return refuse('target_changed');
    const bridge = this.#bridge, ctx = { frameObsId: id, approvedCommit: step.approvedCommit === true, targetElementId,
      expectedScope: { ...frame.look.source, targetElementId }, signal: opts.signal };
    function invoke() {
      if (directed) return bridge.actElement({ do: op, elementId: target.elementId, text, button }, ctx);
      if (typing(op)) return bridge.insertText(text, ctx);
      return bridge.adapter.dispatch({ ...step, targetElementId, expectedScope: ctx.expectedScope }, opts);
    }
    const consume = () => {
      this.#dirty = true;
      if (!single) return;
      this.#spent.add(id);
      if (this.#spent.size > 32) this.#spent.delete(this.#spent.values().next().value);
    };
    let reply;
    try { reply = await invoke(); }
    catch (e) {
      sent = !!e.dispatched;
      consume();
      await this.releaseHeldInputs().catch(() => {});
      if (e.code === 'AWAITING_CONFIRMATION') return refuse(COMMIT_HOLD_REFUSAL);
      if (e.code === 'sensitive_control') return refuse(ONLY_A_PERSON_REFUSAL);
      return refuse(e.code || 'driver_error');
    }
    sent = reply?.dispatched ?? (reply?.ok !== false && !['wait', 'done'].includes(op));
    if (reply?.ok === false) {
      if (reply.reason === 'aborted') consume();
      return refuse(reply.reason ?? 'driver_refused');
    }
    if (op === 'wait' || op === 'done') return outcome(id, '', false, null, false);
    consume();
    if (cancelled()) return refuse('aborted');
    let changed = reply?.checkReceipt?.changed === true;
    if (!changed) {
      const after = await this.#capture();
      if (cancelled()) return refuse('aborted');
      if (after.denied) return refuse('protected_window_blocked');
      if (!sameSource(frame.look.source, after.look.source, false)) {
        if (after.look.source.envInstanceId !== frame.look.source.envInstanceId) return refuse('host_scope_changed');
        this.#published = after; changed = true;
      } else changed = diffCanvasLuma(frame.sample.luma16x16, after.sample.luma16x16).mutated;
    }
    return outcome(id, '', changed, reply?.mappedPoint, sent);
  }

  // Part 1 accepts compact x, y and k. Preserve point inputs before that parser discards extra fields.
  async handleDuplexActCall(tracker, call, options = {}) {
    let args;
    try { args = typeof call?.argsJson === 'string' ? JSON.parse(call.argsJson) : call?.arguments ?? call; }
    catch { return tracker.handleDuplexActCall(call, options); }
    if (!args || typeof args !== 'object') return tracker.handleDuplexActCall(call, options);
    const step = normalizePointStep(args);
    const denied = result => ({ ok: false, status: 'refused', result });
    if (step.point !== undefined && ![step.x, step.y].every(Number.isFinite)) return denied('non_finite_target');
    const desired = this.#opts.coordinateSpace ?? 'view', source = step.coordinateSpace ?? step.space ?? desired;
    if (source !== desired && (step.x !== undefined || step.y !== undefined)) {
      if (source !== 'norm1000' || !['view', 'view640'].includes(desired)) return denied('coordinate_space_mismatch');
      const mapped = pointInView([step.x, step.y], source);
      if (!mapped) return denied('non_finite_target');
      [step.x, step.y] = mapped;
    }
    step.k ??= step.key;
    step.btn ??= step.button;
    return tracker.handleDuplexActCall({ arguments: step }, { releaseHeldInputs: () => this.releaseHeldInputs(), ...options });
  }
  async releaseHeldInputs() {
    this.#generation++;
    if (this.#bridge.release) await this.#bridge.release();
    else await this.#bridge.adapter.releaseAll();
  }
  close() {
    return this.#closing ??= (async () => {
      this.#generation++;
      try {
        if (this.#bridge.close) await this.#bridge.close();
        else await this.releaseHeldInputs();
      } finally {
        await this.#tail;
        this.#published = this.#frame = null;
        await this.#onEnd?.();
      }
    })();
  }
}

export function attachRemoteSurface(surface, target = globalThis) {
  const previous = Object.getOwnPropertyDescriptor(target, 'tabCall');
  const methods = ['open', 'look', 'sampleGameSurface', 'act', 'releaseHeldInputs', 'close'];
  function tabCall(method, arg, sig) {
    if (!methods.includes(method)) throw new TypeError('Unsupported remote surface method');
    return method === 'act' && sig && arg && typeof arg === 'object' ? surface.act({ ...arg, signal: arg.signal ?? sig }) : surface[method](arg);
  }
  tabCall.interrupt = () => surface.interrupt();
  target.tabCall = tabCall;
  return () => {
    if (target.tabCall !== tabCall) return;
    if (previous) Object.defineProperty(target, 'tabCall', previous);
    else delete target.tabCall;
  };
}
