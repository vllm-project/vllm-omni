// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
const installJobScreenPlanSource = () => {};

// Whole jobs on a web page, said in one sentence. Something outside this page has the tab and offers it as `tabCall`:
//   open(fixes)   gets the names of the helps below that are on
//   look()        `{ picture, scale, part, controls }`: the picture of the tab as an address, how many of its points are one
//                 point of the page, the part of the page that the job is about, and everything that is on it
//   act(step)     carries out one step, `{ result, over }`
//                 Only the dictation has the steps “dictate”, which types where the cursor is, and “unsay”, which takes it back
//   close()
// A thing on the page has a number `n` and a letter `tag` if it can be used, a `kind`, a `name`, its state in `now` and
// `value`, what it belongs to in `of`, and its middle and size as x, y, w and h in points of the page. A driver can also say:
//   id, restless  the same thing keeps its `id`, and `restless` is one that changes by itself, such as a clock
//   asks          whether a press on it needs the yes of the user. Without it job_check.mjs goes by the name
//   enter         “shows” or “asks”: the same for the Enter key in this field
//   isFocused     the keys go to this one
//   opens, place  it opens more, and which one it is of several that look alike
//   leaves        a press on it leads to another website, where the job ends
//   out, holds    it is out of sight “above” or “below”, and what a box still has out of sight
//   full          the whole text where `name` was cut off
//   drawn         on the thing of the kind “page”: every name on it, also of what isn't on the list
//   isClosed      on the page too: something on it is still closed
import { sanitizeObservationControls } from '../../lib/observation_store.mjs';
import { withDictation } from '../../runtime/dictation.mjs';
import { hasActiveGameSurface } from './gameplay.mjs';
import * as jobLoop from './loop.mjs';
import { isCell } from './map/index.mjs';
import { checkProgressLease, isWaitStep, pollLiveWatch, resetLiveWatch, scaleStepToPage } from './structured_io.mjs';

const [VIEW, SHOWN, STEP] = [{ width: 640, height: 480 }, { width: 448, height: 336 }, { width: 128, height: 96 }];
const [WIDEST, MOST_SCALE, PATCH, TILE, CLOSE, EDGE, DRAWING, GREY] = [9, 3, 32, 224, 768, 0.18, 1024, 'rgb(60, 64, 72)'];
const call = (method, ...args) => globalThis.tabCall(method, ...args);

function canvasOf({ width, height }, draw, type = 'image/png', quality) {
  const canvas = Object.assign(document.createElement('canvas'), { width, height }), context = canvas.getContext('2d');
  context.imageSmoothingQuality = 'high'; draw(context); return canvas.toDataURL(type, quality);
}

// How light a picture is in each of its small squares, to see whether another one shows about the same.
const LOOK = 64;
function lookOf(draw) {
  const canvas = Object.assign(document.createElement('canvas'), { width: LOOK, height: LOOK }), context = canvas.getContext('2d', { willReadFrequently: true });
  draw(context); const { data } = context.getImageData(0, 0, LOOK, LOOK);
  return Array.from({ length: LOOK * LOOK }, (_, index) => Math.round((data[4 * index] + data[4 * index + 1] + data[4 * index + 2]) / 3));
}

export class JobScreen {
  prompt = ''; layout = 0; docGeneration = 1; moving = false; message = ''; coverage = 'full';
  controls = []; cells = []; notices = []; // The cells of the tables, which have no letter (job_map.mjs).
  #image = null; #view = null; #isOpen = false; #fixes = null; #task = null; #docKey = ''; #takeChain = Promise.resolve();

  constructor({ onMoved = () => {}, fixes = null, task = null, envCaps = null } = {}) {
    Object.assign(this, { onMoved, task: task ?? job, ...(envCaps && { envCaps }) });
    this.#task = task;
    this.#fixes = fixes ?? null;
  }
  supportedOps(fixes = this.#activeFixes) {
    const taskOps = (this.#task ?? job).supportedOps(fixes, this.controls);
    const envOps = this.envCaps?.supportedOps ?? this.environment?.supportedOps ?? null;
    const envSet = Array.isArray(envOps) ? new Set(envOps) : null;
    return envSet ? taskOps.filter((op) => envSet.has(op) || (op === 'key' && envSet.has('hotkey')) || op === 'done') : taskOps;
  }
  shownDimensions() {
    if (this.#view && this.#activeFixes?.large && this.#view.size < 1) {
      const steps = Math.min(WIDEST, Math.ceil(VIEW.width / this.#view.size / STEP.width));
      return { width: steps * STEP.width, height: steps * STEP.height };
    }
    return { ...SHOWN };
  }
  viewSignature() {
    const [p, d] = [this.#view?.part, this.shownDimensions()];
    return p ? `${p.x},${p.y},${p.width}x${p.height}@${this.#view.size}:${d.width}x${d.height}` : `${VIEW.width}x${VIEW.height}:${d.width}x${d.height}`;
  }
  coordinateTransform(frameObsId = '') {
    const shown = this.shownDimensions();
    return Object.freeze({ fromSpace: 'view', toSpace: 'surface', scaleX: 1, scaleY: 1, offsetX: 0, offsetY: 0, width: VIEW.width, height: VIEW.height, shownWidth: shown.width, shownHeight: shown.height, frameObsId: String(frameObsId || '') });
  }
  sampleGameSurface() { return this.#isOpen ? Promise.resolve().then(() => call('sampleGameSurface')).catch(() => null) : Promise.resolve(null); }
  releaseHeldInputs() { return this.#isOpen ? Promise.resolve().then(() => call('releaseHeldInputs')).catch(() => null) : Promise.resolve(null); }
  get #activeFixes() { return this.#fixes ?? this.#task?.fixes ?? job.fixes; }
  setFixes(fixes) { this.#fixes = fixes; }

  async attach(fixes) {
    if (fixes) this.#fixes = fixes;
    this.#isOpen = true;
    const active = this.#activeFixes;
    await call('open', Object.keys(active).filter((name) => active[name]));
    await this.look();
  }

  // The session ends whatever the tab says to this.
  detach() {
    this.#isOpen = false;
    Promise.resolve().then(() => call('close')).catch(() => {});
    this.#image?.close?.();
    this.#image = null;
  }

  heard() { this.prompt = ''; }

  async look() {
    const raw = (await call('look')) ?? {};
    const { picture = '', scale, part, controls = [] } = raw;
    if (raw.envInstanceId) this.envInstanceId = raw.envInstanceId;
    if (raw.surfaceKey) this.surfaceKey = raw.surfaceKey;
    if (raw.url) this.url = raw.url;
    this.coverage = raw.coverage || (picture ? 'full' : 'empty_loading');
    this.notices = Array.isArray(raw.notices) ? raw.notices : [];
    if (raw.docGeneration !== undefined && raw.docGeneration !== null) this.docGeneration = Number(raw.docGeneration) || this.docGeneration;
    else {
      const nextKey = String(raw.url ?? raw.page ?? controls?.find((c) => c?.n === 0 && c?.kind === 'page')?.url ?? '');
      if (this.#docKey && nextKey && nextKey !== this.#docKey) this.docGeneration += 1;
      if (nextKey) this.#docKey = nextKey;
    }
    const oldImage = this.#image;
    this.#image = picture && typeof fetch === 'function' && typeof createImageBitmap === 'function'
      ? await createImageBitmap(await (await fetch(picture)).blob()) : null;
    oldImage?.close?.();
    const effPart = part?.width > 0 && part?.height > 0 ? part : { x: 0, y: 0, width: VIEW.width, height: VIEW.height };
    const effScale = Number(scale) > 0 ? Number(scale) : 1;
    const size = Math.min(VIEW.width / effPart.width, VIEW.height / effPart.height, MOST_SCALE);
    this.#view = { part: effPart, scale: effScale, size, left: (VIEW.width - effPart.width * size) / 2, top: (VIEW.height - effPart.height * size) / 2 };
    const things = (Array.isArray(controls) ? controls : []).map((one) => ({ ...one, ...this.#shownAt(one) }));
    this.controls = sanitizeObservationControls(things.filter((one) => !isCell(one)));
    this.cells = sanitizeObservationControls(things.filter(isCell));
    this.layout += 1;
    this.onMoved();
  }

  // Places on the page as places in the view (supporting either center x/y/w/h or `[left, top, width, height]` box arrays).
  #shownAt({ x, y, w, h, box }) {
    const [bx, by, bw, bh] = Array.isArray(box) && box.length === 4 ? [box[0] + box[2] / 2, box[1] + box[3] / 2, box[2], box[3]] : [0, 0, 0, 0];
    const [px, py, pw, ph] = [Number.isFinite(x) ? x : bx, Number.isFinite(y) ? y : by, Number.isFinite(w) ? w : bw, Number.isFinite(h) ? h : bh];
    const { part, size, left, top } = this.#view;
    const place = { x: (px - part.x) * size + left, y: (py - part.y) * size + top, w: pw * size, h: ph * size };
    return Object.fromEntries(Object.entries(place).map(([name, value]) => [name, Math.round(value)]));
  }

  // Carries out one step serially so concurrent calls never interleave focus or cursor state.
  call(method, arg, sig) { return sig !== undefined ? call(method, arg, sig) : call(method, arg); }
  take(rawArg) {
    const run = async () => {
      const { why, goal, spot, signal, ...step } = rawArg ?? {};
      const sig = signal ?? this.turnSignal;
      if (sig?.aborted) {
        const driverReceipt = { status: 'refused', code: 'ABORTED', error: 'Stopped', changed: false, targetChanged: false, issuedInput: { dispatchedToPage: false, preInputRefused: true } };
        return { result: 'Stopped', over: false, status: 'refused', code: 'ABORTED', error: 'Stopped', receipt: driverReceipt, driverReceipt };
      }
      const fx = this.#activeFixes, ops = this.supportedOps(fx);
      const waitOk = isWaitStep(step) && (ops.includes('wait') || ops.includes('scroll'));
      if (step.unsupported || (step.do !== 'dictate' && step.do !== 'unsay' && !waitOk && !ops.includes(step.do))) {
        return { result: step.blockedReason || `nothing was done: ${step.do} is not supported here`, over: false };
      }
      if (isWaitStep(step)) {
        if (step.liveWatch || fx?.liveWatch) {
          return pollLiveWatch({ screen: this, beforeControls: [...this.controls, ...this.cells], readControls: async () => (await call('look'))?.controls ?? [], structuredIO: Boolean(fx?.structuredIO), delayMs: step.watchDelayMs });
        }
        return this.call('act', scaleStepToPage({ ...step, do: 'scroll', dy: step.dy ?? 0.1 }, this.#view), sig);
      }
      resetLiveWatch(this);
      const res = await this.call('act', scaleStepToPage(step, this.#view), sig);
      const navStepOk = ['navigate', 'back', 'forward'].includes(step.do) && res?.status !== 'refused' && res?.driverReceipt?.status !== 'refused' && res?.outcome?.status !== 'refused' && !res?.refused;
      if (res?.outcome?.code === 'NAVIGATED' || res?.driverReceipt?.code === 'NAVIGATED' || navStepOk) this.docGeneration += 1;
      return res;
    };
    const next = this.#takeChain.then(run, run);
    this.#takeChain = next.catch(() => {});
    return next;
  }

  checkProgressLease(curJob, controls = this.controls, stuckText, moreLeftFn) {
    return checkProgressLease(curJob, controls, this.cells, stuckText, moreLeftFn);
  }

  // Dictated words go to the cursor in the tab. No words only ask where that is.
  async dictate(words, signal) {
    if (signal?.aborted) return { aborted: true };
    return this.#written(await this.take({ do: 'dictate', text: words, ...(signal && { signal }) }));
  }

  async unsay(signal) {
    if (signal?.aborted) return { aborted: true };
    return this.#written(await this.take({ do: 'unsay', ...(signal && { signal }) }));
  }

  // After a stop the tab is left alone.
  async #written({ result, outcome, driverReceipt, status } = {}) {
    if (this.#isOpen) await this.look();
    const [colon, hasStruct] = [typeof result === 'string' ? result.indexOf(': ') : -1, Boolean(outcome || driverReceipt || status)];
    const isRefused = hasStruct ? (outcome?.status === 'refused' || driverReceipt?.status === 'refused' || status === 'refused') : colon >= 0;
    const refused = outcome?.refusedReason || (isRefused ? (colon >= 0 ? result.slice(colon + 2) : String(result ?? 'refused')) : '');
    return refused ? { refused } : { into: this.controls.find(({ isFocused }) => isFocused)?.name || 'the text box' };
  }

  // The picture that the model gets with the list.
  shown() {
    if (!this.#image || typeof document === 'undefined' || this.coverage === 'access_denied') return '';
    const dims = this.shownDimensions();
    if (this.#activeFixes.large && this.#view.size < 1) {
      return canvasOf(dims, (context) => { context.scale(dims.width / VIEW.width, dims.height / VIEW.height); this.draw(context); }, 'image/jpeg', 0.9);
    }
    const view = Object.assign(document.createElement('canvas'), VIEW);
    this.draw(view.getContext('2d'));
    return canvasOf(SHOWN, (context) => context.drawImage(view, 0, 0, SHOWN.width, SHOWN.height));
  }

  // One thing by itself, with as much around it as it is large.
  cutOut({ x, y, w, h }) {
    const { part, scale, size, left, top } = this.#view;
    const side = (2 * Math.max(w, h) * scale) / size;
    const [middleX, middleY] = [((x - left) / size + part.x) * scale, ((y - top) / size + part.y) * scale];
    return canvasOf({ width: TILE, height: TILE }, (ctx) => ctx.drawImage(this.#image, middleX - side / 2, middleY - side / 2, side, side, 0, 0, TILE, TILE));
  }

  // One small thing of a drawing in its own shape, from one corner to the other, with a narrow edge and much larger.
  closeUp(from, to) {
    const { part, scale, size, left, top } = this.#view;
    const [wide, high] = [to.x - from.x, to.y - from.y];
    const edge = EDGE * Math.max(wide, high);
    const inImage = (length) => (length * scale) / size;
    const [startX, startY] = [inImage(from.x - edge - left) + part.x * scale, inImage(from.y - edge - top) + part.y * scale];
    const [width, height] = [wide + 2 * edge, high + 2 * edge];
    const larger = CLOSE / Math.max(width, height);
    const shown = { width: Math.round(width * larger), height: Math.round(height * larger) };
    return canvasOf(shown, (context) => context.drawImage(this.#image, startX, startY, inImage(width), inImage(height), 0, 0, shown.width, shown.height));
  }

  // One drawing alone, larger, and where a place in this picture is in the view. Places are parts of its width and height.
  drawing({ x, y, w, h }) {
    const { part, scale, size, left, top } = this.#view;
    const [fromX, fromY] = [Math.max(left, x - w / 2), Math.max(top, y - h / 2)];
    const [toX, toY] = [Math.min(VIEW.width - left, x + w / 2), Math.min(VIEW.height - top, y + h / 2)];
    const [width, height] = [toX - fromX, toY - fromY];
    const larger = DRAWING / Math.max(width, height);
    const [wide, high] = [width, height].map((side) => Math.max(1, Math.round((side * larger) / PATCH)) * PATCH);
    const inPicture = (place, edge, start) => ((place - edge) / size + start) * scale;
    const source = [inPicture(fromX, left, part.x), inPicture(fromY, top, part.y), (width / size) * scale, (height / size) * scale];
    return {
      url: canvasOf({ width: wide, height: high }, (context) => context.drawImage(this.#image, ...source, 0, 0, wide, high)),
      placeOf: ([across, down]) => ({ x: fromX + across * width, y: fromY + down * height }),
      look: lookOf((context) => context.drawImage(this.#image, ...source, 0, 0, LOOK, LOOK)),
    };
  }

  // The page alone, without the grey around it.
  wholePage(width) {
    const { part } = this.#view;
    const size = { width, height: Math.max(1, Math.round((width * part.height) / part.width / PATCH)) * PATCH };
    return canvasOf(size, (context) => context.drawImage(this.#image, ...this.#source, 0, 0, size.width, size.height));
  }

  get #source() {
    const { part, scale } = this.#view;
    return [part.x, part.y, part.width, part.height].map((side) => side * scale);
  }

  click() { this.message = 'Click in the tab itself.'; return null; }
  interrupt() { return typeof globalThis.tabCall?.interrupt === 'function' ? globalThis.tabCall.interrupt() : undefined; }
  static { installJobScreenPlanSource(JobScreen); }

  draw(context) {
    context.fillStyle = GREY;
    context.fillRect(0, 0, VIEW.width, VIEW.height);
    if (!this.#image) return;
    const { part, size, left, top } = this.#view;
    context.imageSmoothingQuality = 'high';
    context.drawImage(this.#image, ...this.#source, left, top, part.width * size, part.height * size);
  }
}

const isSwitchChar = (c) => (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c === '_';

// Apply a switch-override specification (e.g. "+map,-sure", "all-off,+letters", "bare") without mutating `baseFixes`.
export function applyFixesSpec(baseFixes, spec) {
  const next = { ...baseFixes };
  if (!spec) return next;
  for (const token of String(spec).split(',').map((part) => part.trim()).filter(Boolean)) {
    if (token === 'all-off' || token === 'bare' || token === 'all-on') {
      for (const key of Object.keys(next)) next[key] = token === 'all-on';
      continue;
    }
    const [sign, name] = [token[0], token.slice(1)];
    if ((sign !== '+' && sign !== '-') || !name || ![...name].every(isSwitchChar)) {
      throw new Error(`Invalid fixes switch token "${token}" (expected +name, -name, all-off, all-on, or bare)`);
    }
    if (!Object.hasOwn(next, name)) throw new Error(`Unknown fixes switch "${name}"`);
    next[name] = sign === '+';
  }
  return next;
}

function readStoredFixesSpec() {
  try { return globalThis.localStorage?.getItem('vlive.fixes') ?? ''; } catch { return ''; }
}

function queryParam(search, key) {
  const body = String(search ?? '').split('#')[0];
  const q = body.startsWith('?') ? body.slice(1) : body.includes('?') ? body.slice(body.indexOf('?') + 1) : body;
  const hit = q.split('&').find((pair) => pair.split('=')[0] === key);
  if (!hit || !hit.includes('=')) return '';
  const raw = hit.slice(hit.indexOf('=') + 1);
  let decoded = raw;
  try { decoded = decodeURIComponent(raw); } catch { decoded = raw; }
  return decoded.split(',').map((seg) => (seg.startsWith('++') || seg.startsWith('+-') ? ` ${seg.slice(1)}` : seg === '+all-off' || seg === '+all-on' ? seg.slice(1) : seg)).join(',');
}

// Unified 4-source precedence chain (works identically in standalone tabs and Chrome MV3 side panels):
//   1. `baseFixes` defaults -> 2. `localStorage` ('vlive.fixes') -> 3. live `#fixes-spec` input -> 4. `?fixes=` / `?bare=1` / `FIXES_OVERRIDE`
export function resolveFixes(baseFixes = job.fixes, sources = {}) {
  const storageSpec = sources.storageSpec ?? readStoredFixesSpec();
  const inputSpec = sources.inputSpec ?? globalThis.document?.getElementById?.('fixes-spec')?.value ?? '';
  const search = sources.search ?? globalThis.location?.search ?? '';
  const urlParts = [
    queryParam(search, 'bare') === '1' ? 'all-off' : '',
    queryParam(search, 'fixes'),
    sources.overrideSpec ?? globalThis.FIXES_OVERRIDE ?? '',
  ].filter(Boolean);
  let active = { ...baseFixes };
  for (const spec of [storageSpec, inputSpec, urlParts.join(',')]) {
    if (spec) active = applyFixesSpec(active, spec);
  }
  return active;
}

export const job = {
  Screen: JobScreen,
  loop: jobLoop,
  dictation: { loop: withDictation(jobLoop) },
  size: VIEW,
  target: 'target',
  hint: 'Press Start and say what to do on the web page, the whole job in one sentence.',
  label: 'The web page as the model sees it, with a letter for everything that can be used',
  outcomes: {},
  withFixes(spec) { return { ...this, fixes: applyFixesSpec(this.fixes, spec) }; },
  resolveFixes(baseFixes = this.fixes, sources) { return resolveFixes(baseFixes, sources); },
  supportedOps(fixes = this.fixes, controls = null) {
    const fx = fixes ?? this.fixes;
    return ['click', 'type', 'scroll', 'key', 'done', ...(fx?.gamePlay && hasActiveGameSurface(controls) ? ['hover'] : []), ...(fx?.tell ? ['tell'] : []), ...(fx?.liveWatch ? ['wait'] : []), ...(fx?.dragZoom ? ['drag', 'zoom'] : []), ...(fx?.multiTab ? ['open_tab', 'switch_tab', 'navigate', 'back', 'forward'] : [])];
  },
  typed: true, // a job can also be typed
  // Every help by itself. Each line can be switched off.
  // Key order is preserved verbatim for `vlive_web_requests.txt` delta parity, with spaced section headers for patch isolation.
  fixes: {
    // ---- 1. Page list & reader representation (proven on practice jobs)
    letters: true, // letters instead of numbers, because a number can be a part of the job
    dragZoom: false, // native drag (including range sliders) and wheel zoom on drawings and maps
    structuredIO: false, // attach structured DOM outcome codes and diffs alongside legacy result prose
    liveWatch: false, // bounded 1s live-page snapshot polling on {"do": "wait"} for rising gauges and incoming events
    progressBudget: false, // renew step lease up to 120 on net-new DOM states while halting state-cycling stalls at 10
    whole: true, // also what is out of sight, and one step reaches it
    stood: true, // what a drawn point covers
    pages: true, // which number is a page of results, and which sign leads to the next one
    rows: true, // which one of several links under each other
    fastFirst: false, // overlap first-turn look + single-pass intake and concise first-step actions
    inall: true, // “3 items” are 3 in all
    count: true, // a worked example that counts one by one
    colour: true, // colours in words
    point: true, // a click on a free place of a drawing
    opens: true, // the entry of a menu that opens another one
    fullText: true, // carry full text of long paragraphs (`full` up to 4000 chars) so `tell` reads them whole
    richReader: false, // expose tables, rows, cells, repeating cards (`inCard`), and canvas/SVG drawings in `page_reader.js`
    //
    // (end of page list & reader representation)

    // ---- 2. Written job intake & baseline fact checks
    written: true, // the model writes down once what it has heard, for the checks of the page
    shown: true, // and reads it again beside the recording
    shortRequest: true, // short verbless requests use “asks for” wording on step 0 so small models do not type them into fields
    //
    // (end of written job intake)

    // ---- 3. Core page facts & mid-job talk
    check: true, // what the page finds out itself about the job, as a note under the list
    finds: true, // more such notes: the cheapest one, the Nth word, what is counted
    talk: true, // what is said during a job can stop it, change it, let it go on, be a new one, or be for somebody else
    midAside: false, // keep step budget on mid-job asides, rescue polite additions, and add multi-speaker own-style examples
    //
    // (end of core page facts & mid-job talk)

    // ---- 4. Read-back, step budget & spoken language
    tell: true, // a job can end with an answer in words: “read me the first paragraph”
    long: true, // up to 30 steps instead of 15
    tongue: true, // the model reads a job in the language in which it was said, not in English
    marks: true, // which tiles are marked, with their colours
    alike: true, // a name that sounds like one on the page
    closed: true, // a mail has to be opened before it can be forwarded
    terse: false, // allow JSON alone on easy steps instead of a full reason sentence every time
    batch: false, // run up to 4 independent non-destructive steps from one answer within the step budget
    prefetch: false, // pre-read the page (read-only, deduplicated) while the person finishes speaking
    //
    // (end of read-back, step budget & spoken language)

    // ---- 5. Completion, loop & off-site navigation guards
    sure: true, // the first “done” is asked about, with what wasn't used yet
    twice: true, // a step that did nothing twice, or switched something on and off again, is refused once
    multiTab: false, // opt-in multi-tab and cross-site navigation (open_tab, switch_tab, navigate, back, forward)
    scrolled: true, // a scroll that has been to the end of the page already, with only scrolls since, is refused
    named: true, // the name of a thing counts like its letter, and the model hears it if nothing is called that
    stays: true, // the first press of a link that `leaves` the website is held back once
    doneCheck: true, // check open suggestions, unapplied filter buttons, and requested values/options before accepting “done”
    //
    // (end of completion, loop & off-site navigation guards)

    // ---- 6. Stuck guard, word pairs & extended facts
    stuck: true, // if nothing came of five steps, the page stops and says so
    pairs: true, // which words are similar is asked once before the first click, and kept
    more: true, // still more notes: what isn't opened yet, how often a thing is there, which dishes carry the picture
    says_first: true, // live translator: ask plainly first, retry with "The job is ..., and the page says that" when a page notice is overlooked
    unasked: true, // a press that deletes, in a job that says nothing about it, goes to the model once before the user is asked
    //
    // (end of stuck guard, word pairs & extended facts)

    // ---- 7. Spatial map & careful-mode verification (off by default)
    map: false, // tables as rows and columns, a step to a cell and into a drawing
    careful: false, // the right page first, every part of the job before “done”, and doubted-target checks
    navigateFirst: true, // open the matching section or detail page before acting or answering from the page in front
    //
    // (end of spatial map & careful-mode verification)

    // ---- 8. Experimental / unproven switches (off by default)
    begin: false, // these notes as the first words of the model's own answer instead. More got worse than better with it
    domCheck: false, // zero-model DOM-vs-job check and structured page location facts for split or bare workers
    empty: false, // a smaller form of `sure`: only if nothing was done at all
    met: false, // a note about a name that sounds like one on an earlier page. The check `spelled` alone is better
    large: false, // a larger picture for a large page, not counted yet
    gamePlay: false, // opt-in active-surface turn-based and real-time gameplay
    //
    // (end of experimental switches)

    // ---- 9. Pre-submit checks & commit confirmation guards
    submit: true, // the check before the last press
    looks: true, // for that check also questions about small parts of the picture
    whom: true, // who a mail goes to, for that check and in the question to the user
    unsaid: true, // what was filled in without being said is told in that question too
    almost: true, // whether a field holds almost a word of a typed job
    spelled: true, // and whether an earlier page writes the name of a spoken job in another way
    canvasWatch: false, // 16x16 visual luma watch for canvas/video changes during wait steps
    mends: true, // what the check finds goes to the model once before the user is asked
    asks: true, // whatever sends, pays or deletes needs a yes of the user
    leaves: true, // “but don't send it” and “I'll do the rest myself” end the job before that press, with `submit`
    strictSend: true, // never send, pay, book, sign up or offer to unless the job asks for it, and keep that rule across changes
  },
};
