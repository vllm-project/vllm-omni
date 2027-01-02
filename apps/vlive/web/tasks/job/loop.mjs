// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { lumaDigest } from '../../lib/luma.mjs';
import { createFramePayloadStore, latestReceiptsByAttempt, sanitizeObservationControls } from '../../lib/observation_store.mjs';
import { createReceiptRecord, LOST_ACK_MESSAGE, MAX_SESSION_JOBS, SCREENSHOT_TTL_OBSERVATIONS } from '../../lib/records.mjs';
import { moments } from '../../models/index.mjs';
import { Listening } from '../../runtime/listening.mjs';
import { carryUnresolvedAttempts, ensureKernelGameplay } from './action_kernel.mjs';
import { agreed, asWritten, buildAgentStanding, carryPressedToNextJob, formatNoAnswerEnding, listen, NO_ANSWER, recordBurstSubsteps, recordDuplexActOutcome, resolveFinalizeWithFailedTurn, writeDown } from './conversation.mjs';
import { bindAgentPlanSource, bindStepPlanSource, boardOf, placedStep } from './drawing_session.mjs';
import { createExecutionGraph, createSessionHistoryView, finalizeJobVerification, reconcileBeforeRetry, recordScreenObservation, runAuthorizedStep, syncJobIntent, verifyGoal } from './execution_graph.mjs';
import { remember } from './facts/index.mjs';
import { entriesOn } from './facts/mail.mjs';
import { MAX_GAME_LEASE_STEPS } from './gameplay.mjs';
import { bindDuplexHeldQuestion, heldStep, isStaleOrInterceptedOutcome, normalizeCarefulStep, parseModelStep, reaskAfterInterceptOrMismatch, resolveAgreedYesOrReask, stampConfirmedDriverStep, STUCK } from './guard.mjs';
import { buildInWritingPrompt, buildPlannerRequest, safeStepWhy, textPart } from './loop_prompt.mjs';
import { asSeen, namesOn } from './moment.mjs';
import { findPage, isAllSeen, pairWords } from './questions.mjs';
const createEpisodicGraph = () => ({ syncSteps() {}, syncExecutionGraph() {}, reset() {}, recent: () => [] });
import { isLost, NOT_KNOWN } from './replies.mjs';
import { aimed, normalizeActionStep, told } from './steps.mjs';
import { ensureTurnIntent } from './words.mjs';

export { sessionUpdate } from '../../runtime/listening.mjs';

const [MOST_STEPS, MOST_WHEN_LONG, MOST_TOKENS, TRIES, PREFETCH_TTL_MS] = [15, 30, 220, 2, 4000];
const ENDED = 'The page has ended the job.';
const moreLeft = (steps) => `I stopped here after ${steps} steps. Please say what is left to do.`;
let jobSeq = 0;

// Job state grouped into three distinct regions (intake, history/guards, careful/verification) so patches stay disjoint.
const newJob = (typed, sound, episodicGraph = null, frameStore = null) => ({
  jobId: `job_${++jobSeq}`, executionGraph: createExecutionGraph({ frameStore }), taskRevision: 1, turnEpoch: 1, currentIntent: null, latestObs: null, verification: null,
  typed, sound, episodicGraph, ...asWritten(), changed: false, isLast: true, state: 'running', ending: '',
  stepsTaken: 0, midAside: false, lastTalk: '', gameplay: null, authoritySource: 'none',
  past: [], since: 0, seen: {}, met: new Set(), pairs: undefined, entries: new Set(),
  asks: null, pressed: [], pressedMeta: [], acted: false, told: [], checked: false, warned: false, left: false, waited: false,
  saidDone: false, elsewhere: null, askedAt: -1, askedAfter: undefined, parts: [], listed: '', openTold: [],
  refused: [], unsaved: false, unchosen: false, judged: false, doubted: [], isAway: false, isBare: false,
  unopened: [], drawn: [], board: null, closeUps: 0,
});

export class Agent extends Listening {
  #job = null; #said = null; #prefetched = null; #inFlightLook = null; #rawLook = null; #hookedLook = null;
  #taking = 0; #duplexInFlight = 0; #lastDuplexLookAt = 0; #pageEpoch = 0; #frameStore = createFramePayloadStore(SCREENSHOT_TTL_OBSERVATIONS);
  #episodicGraph = createEpisodicGraph(); #sessionHistory = createSessionHistoryView(MAX_SESSION_JOBS, { frameStore: this.#frameStore });
  onDuplexToolCall = (call) => this.#handleDuplexToolCall(call);

  get episodicGraph() { return this.#episodicGraph; } get executionGraph() { return this.#job?.executionGraph ?? null; }
  get sessionHistory() { return this.#sessionHistory; } get lastVerification() { return this.#job?.verification ?? null; } get asking() { return Boolean(this.#job?.asks); }
  resetEpisodicGraph() { this.#episodicGraph.reset(); } setCapabilities(c, a) { this.capabilities = c; super.setCapabilities(c, a); }
  stop() {
    this.#prefetched = null; this.#frameStore.clear();
    if (this.#job?.gameplay) void this.#job.gameplay.stop(() => this.screen?.releaseHeldInputs?.());
    else if (this.task.fixes?.gamePlay || this.#job?.executionGraph?.dispatches?.()?.length) void this.screen?.releaseHeldInputs?.();
    if (this.#job) this.#job.authoritySource = 'none';
    super.stop();
  }
  #makeNextJob(typed, sound) {
    const prev = this.#job;
    this.#archiveJob(prev);
    const next = carryPressedToNextJob(prev, newJob(typed, sound, this.#episodicGraph, this.#frameStore));
    carryUnresolvedAttempts(prev?.executionGraph, next.executionGraph);
    return (this.#job = next);
  }
  #ensureGameplay(curJob) {
    return ensureKernelGameplay(curJob, { screen: this.screen, fixes: this.task?.fixes, getPageEpoch: () => this.#pageEpoch, takeTracked: (j, s, d, g) => this.#takeTracked(j, s, d, g), notKnownText: NOT_KNOWN });
  }
  async #handleDuplexToolCall(call) {
    if (!this.task?.fixes?.gamePlay) return { ok: false, status: 'refused', result: 'gamePlay is disabled' };
    const curJob = (this.#job ??= newJob('', [], this.#episodicGraph, this.#frameStore)), gp = this.#ensureGameplay(curJob);
    if (curJob.asks) return { ok: false, status: 'held', reason: 'awaiting_authorization', result: 'awaiting user confirmation' };
    this.#duplexInFlight += 1;
    try {
      const out = await gp.handleDuplexActCall(call, { signal: call?.signal ?? null, stepCtx: { source: 'duplex_act', turnEpoch: curJob.turnEpoch ?? 1, responseSignal: call?.signal ?? null }, releaseHeldInputs: () => this.screen?.releaseHeldInputs?.() });
      recordDuplexActOutcome(this.#ctx(), curJob, call, out, this.screen?.controls, this.task?.fixes, (k, f) => this.note(k, f));
      if (!curJob.asks && this.isDuplexActActive && !this.#taking) { this.#lastDuplexLookAt = Date.now(); void this.#runRawLook().catch(() => {}); }
      return ((curJob.authoritySource = gp.authoritySource), out);
    } finally {
      this.#duplexInFlight -= 1;
      if (this.#duplexInFlight === 0 && (!this.isDuplexActActive || curJob.asks)) { gp?.releaseAuthority('duplex_act'); curJob.authoritySource = gp?.authoritySource ?? 'none'; }
    }
  }
  handle(event) { if (event?.type === 'input_audio_buffer.speech_started' && this.#job) this.#job.turnEpoch = (this.#job.turnEpoch ?? 1) + 1; super.handle(event); if (this.task.fixes.prefetch && event.type === 'input_audio_buffer.speech_started') this.#startPrefetch(); }
  takeVideoFrames(c) { if (this.isDuplexActActive && !this.#job?.asks && !this.#taking && !this.#inFlightLook && Date.now() - this.#lastDuplexLookAt >= 1000) { this.#lastDuplexLookAt = Date.now(); void this.#runRawLook().catch(() => {}); } return super.takeVideoFrames(c); }

  #ensureLookHook() {
    if (!this.screen?.look || this.screen.look === this.#hookedLook) return;
    const raw = (this.#rawLook = this.screen.look.bind(this.screen));
    this.screen.look = this.#hookedLook = () => (this.task.fixes.prefetch ? this.#lookFresh() : raw());
  }
  #runRawLook() {
    this.#ensureLookHook();
    if (this.#inFlightLook) return this.#inFlightLook;
    const p = Promise.resolve().then(() => this.#rawLook()).finally(() => this.#inFlightLook === p && (this.#inFlightLook = null));
    return (this.#inFlightLook = p);
  }
  #startPrefetch() {
    this.#ensureLookHook();
    if (this.#taking > 0) return void (this.#prefetched = null);
    if (!this.#inFlightLook || !this.#prefetched) this.#prefetched = { promise: this.#runRawLook().then(() => true, () => false), startedAt: Date.now(), epoch: this.#pageEpoch };
  }
  #bindAdaptiveTerse() {
    const fixes = this.task?.fixes;
    if (!fixes || fixes.__adaptiveTerse || !fixes.terse) return;
    const wrapped = { ...fixes };
    Object.defineProperty(wrapped, '__adaptiveTerse', { value: true });
    Object.defineProperty(wrapped, 'terse', { enumerable: true, configurable: true, get: () => Boolean(parseModelStep.isSimpleTerse(this.#job, this.screen?.controls)) });
    this.task = { ...this.task, fixes: wrapped };
  }
  async #lookFresh() {
    this.#ensureLookHook();
    const cached = this.#prefetched; this.#prefetched = null;
    const isFresh = () => cached && this.#taking === 0 && cached.epoch === this.#pageEpoch;
    if (isFresh() && Date.now() - cached.startedAt <= PREFETCH_TTL_MS && (await cached.promise) && isFresh()) return;
    if (this.#inFlightLook) await this.#inFlightLook.catch(() => {});
    await this.#runRawLook();
  }
  async #takeTracked(job, step, said, signal = null) {
    this.#taking += 1; this.#prefetched = null;
    try { return await this.#take(job, step, said, signal); } finally { this.#taking -= 1; this.#pageEpoch += 1; this.#prefetched = null; }
  }

  continues(soon) { return soon && Boolean(this.#job?.isLast) && !this.#job.asks && !this.#job.typed; }
  said(continued) { this.#bindAdaptiveTerse(); if (this.task.fixes.prefetch) this.#ensureLookHook(); return this.#begin('', this.recorded(), continued); }
  typed(wordsIn) {
    const words = wordsIn.trim();
    if (!words) return undefined;
    this.#bindAdaptiveTerse(); this.#prefetched = null; this.interrupt(); this.note('typed', { text: words });
    return this.#begin(words, [], false);
  }
  #archiveJob(prev) {
    if (prev?.executionGraph?.records().length) this.#sessionHistory.recordJob(prev.jobId, prev.executionGraph, { utterance: prev.typed || prev.written || prev.asSaid, summary: prev.ending, verification: prev.verification, reverify: () => verifyGoal({ intent: prev.currentIntent, graph: prev.executionGraph, latestObs: prev.executionGraph.latestObservation?.() ?? prev.latestObs, declinedCommit: Boolean(prev.declinedButtons?.size) }) });
  }
  #canChat() { return typeof this.hasChat === 'boolean' ? this.hasChat : Boolean(typeof this.ask === 'function' || this.isSplit || this.askWorker); }

  #ctx(controlsOverride = null) {
    bindAgentPlanSource(this, () => this.#job);
    const screen = controlsOverride ? new Proxy(this.screen, { get: (t, k) => (k === 'controls' ? controlsOverride : typeof t[k] === 'function' ? t[k].bind(t) : t[k]), set: (t, k, v) => ((t[k] = v), true) }) : this.screen;
    return {
      screen, task: this.task, fixes: this.task.fixes, hasChat: this.#canChat(), capabilities: this.capabilities, listenerCapabilities: this.listenerCapabilities, episodicGraph: this.#episodicGraph, executionGraph: this.#job?.executionGraph ?? null,
      sessionHistory: this.#sessionHistory, note: (kind, fields) => this.note(kind, fields), put: (parts, signal) => this.#put(parts, signal),
      inWriting: (job) => this.#inWriting(job), asSeen, namesOn, clearSaid: () => (this.#said = null),
      work: (job, signal, opts) => this.#lease(job, signal, opts), start: (job, signal, words) => this.#start(job, signal, words),
      replaceJob: (typed, sound) => this.#makeNextJob(typed, sound),
    };
  }
  async #lease(job, signal, opts, end = '') {
    const canGameRenew = (e) => !this.task.fixes.progressBudget && Boolean(this.task.fixes.gamePlay && job.gameplay?.isActive(this.screen.controls ?? [], job.__lastGameSample)) && !signal.aborted && !job.leaseEnd && !job.asks && job.state !== 'done' && e === moreLeft(this.task.fixes.long ? MOST_WHEN_LONG : MOST_STEPS) && job.past.length < MAX_GAME_LEASE_STEPS;
    for (end = await this.#work(job, signal, opts); told.canRenew(job, end, this.task.fixes, signal, moreLeft) || canGameRenew(end); ) end = await this.#work(job, signal, { isSeen: false, resumed: true });
    return job.leaseEnd || end;
  }

  #begin(typed, sound, continued) {
    if (!typed && !this.#canChat() && this.#job?.asks) return Promise.resolve('');
    if (this.task?.fixes?.gamePlay && this.isDuplexActActive && !this.#job?.asks) {
      const [signal, hadJob] = [this.newTurn(), Boolean(this.#job)];
      const cur = (this.#job ??= newJob(typed, sound, this.#episodicGraph, this.#frameStore));
      if (hadJob) {
        cur.turnEpoch = (cur.turnEpoch ?? 1) + 1;
        if (typed) Object.assign(cur, { typed, written: typed, asSaid: typed, turnIntent: null });
        if (sound?.length) cur.sound = continued ? [...(cur.sound ?? []), ...sound] : [...sound];
      }
      syncJobIntent(cur);
      const gp = this.#ensureGameplay(cur);
      gp?.claimAuthority('duplex_act'); cur.authoritySource = 'duplex_act';
      return this.inTurn(signal, async () => {
        await this.screen.look();
        const sample = typeof this.screen.sampleGameSurface === 'function' ? await this.screen.sampleGameSurface() : null;
        cur.__lastGameSample = sample;
        if (!gp?.isActive(this.screen.controls ?? [], sample) && this.#canChat()) {
          gp?.releaseAuthority('duplex_act'); cur.authoritySource = gp?.authoritySource ?? 'none';
          return this.#follow(cur, typed, signal);
        }
        return '';
      });
    }
    const [signal, asked, isTalk] = [this.newTurn(), this.#job?.asks, this.task.fixes.talk && Boolean(this.#job)];
    if (asked && sound?.length) {
      if (Array.isArray(asked.heard) && Object.isExtensible(asked.heard)) asked.heard.push(...sound);
      else this.#job.asks = Object.freeze({ ...asked, heard: Object.freeze([...(asked.heard ?? []), ...sound]) });
    }
    if (isTalk) this.#hear(typed, sound, continued);
    else if (!asked) {
      if (continued && this.#job) this.#job.sound = [...this.#job.sound, ...sound];
      else this.#makeNextJob(typed, sound);
    }
    const job = this.#job;
    if (job) { job.turnEpoch = (job.turnEpoch ?? 0) + 1; job.midAside = Boolean(this.task.fixes.midAside); job.episodicGraph ??= this.#episodicGraph; }
    const ctx = isTalk ? { ...this.#ctx(), note: (k, f) => (k === 'talk' && job && (job.lastTalk = f?.text ?? ''), this.note(k, f)) } : null;
    return this.inTurn(signal, () => (isTalk ? listen(ctx, job, this.#said, signal) : this.#follow(job, typed, signal)));
  }

  async #follow(before, typed, signal) {
    let [job, asked] = [before, before.asks];
    if (asked) {
      const yes = await agreed(this.#ctx(), asked, typed, signal);
      if (signal.aborted) return '';
      before.asks = null;
      if (yes) return this.#lease(before, signal, { asked });
      job = this.#makeNextJob(typed, typed ? [] : asked.heard);
    }
    return this.#start(job, signal);
  }

  async #start(job, signal, words = asWritten()) {
    const { fixes } = this.task, isUnwritten = !words.written && (job.typed || fixes.written || fixes.shown || this.isSplit);
    Object.assign(job, words, {
      pairs: undefined, saidDone: false, told: [], checked: false, warned: false, left: false, waited: false,
      openTold: [], unsaved: false, unchosen: false, judged: false, refused: [], doubted: [], unopened: [],
      isAway: false, elsewhere: null, askedAt: -1, askedAfter: undefined, doneAnswer: '', doneFailed: false,
    });
    await Promise.all([isUnwritten && writeDown(this.#ctx(), job, signal), this.screen.look()]);
    if (signal.aborted) return '';
    if (!job.typed && this.isSplit && !String(job.written || job.asSaid || '').trim()) return (Object.assign(job, { state: 'halted', ending: NO_ANSWER }), NO_ANSWER);
    syncJobIntent(job);
    return this.#lease(job, signal, { isSeen: true });
  }

  #hear(typed, sound, continued) {
    const { typed: before = '', sound: earlier = [], continued: belongs = continued } = this.#said ?? {};
    this.#said = { typed: [before, typed].filter(Boolean).join(' '), sound: [...earlier, ...sound], continued: belongs };
  }

  async #work(job, signal, { asked, isSeen = false, resumed = false } = {}) {
    if (this.task.fixes.midAside && !resumed && !asked) job.stepsTaken = 0;
    job.state = 'running';
    if (this.screen && typeof this.screen === 'object') this.screen.turnSignal = signal;
    syncJobIntent(job);
    let rawEnding = '';
    try { rawEnding = await this.#steps(job, signal, asked, isSeen, resumed); } finally {
      if (this.screen?.turnSignal === signal) this.screen.turnSignal = null;
      if (job.gameplay?.authoritySource === 'http_loop') { job.gameplay.releaseAuthority('http_loop'); job.authoritySource = job.gameplay.authoritySource; }
    }
    (job.episodicGraph ?? this.#episodicGraph)?.syncExecutionGraph?.(job.executionGraph);
    const { ending, state } = resolveFinalizeWithFailedTurn(job, rawEnding, ENDED, finalizeJobVerification);
    if (ending) { Object.assign(job, { ending, state }); this.#archiveJob(job); }
    return ending;
  }

  async #lookPage(job, needLook, signal, allowConfirmedDuplex = false) {
    if (needLook) await this.screen.look();
    if (signal.aborted || (await pairWords.shouldSkip?.(job, () => this.#ctx(), signal))) return null;
    let gpMeta = null;
    if (this.task.fixes.gamePlay) {
      const gp = this.#ensureGameplay(job), sample = typeof this.screen.sampleGameSurface === 'function' ? await this.screen.sampleGameSurface() : null;
      job.__lastGameSample = sample;
      if (gp.isActive(this.screen.controls ?? [], sample)) {
        if ((this.isDuplexActActive && !allowConfirmedDuplex) || !gp.claimAuthority('http_loop')) return ((job.authoritySource = gp.authoritySource), null);
        job.authoritySource = 'http_loop';
        if (!job.__probedGameTempo) { job.__probedGameTempo = true; await gp.probeTempo({ signal, hasCdp: Boolean(this.screen.hasCdp) }); if (signal.aborted) return null; }
        const hud = Array.isArray(sample?.gameHud) ? sample.gameHud : (this.screen.controls?.find((c) => c?.n === 0)?.gameHud ?? []);
        const boardSig = sample?.boardSig || (Array.isArray(sample?.boardLines) ? sample.boardLines.join('\n') : '');
        const vis = sample?.luma16x16 && !sample?.uniformReadback ? lumaDigest(sample.luma16x16) : (gp.visualDigest || job.lastVisualDigest || '');
        [job.lastVisualDigest, job.__gameplayStateSig] = [vis, `${boardSig}|${vis}|${hud.join('|')}`];
        gpMeta = { gameSurfaceActive: true, gameplayStateSig: job.__gameplayStateSig, gameTempo: gp.tempo };
      }
    }
    const obs = recordScreenObservation(job, this.screen, this.#pageEpoch, [], gpMeta);
    const controls = obs?.controls ?? sanitizeObservationControls(this.screen.controls ?? []);
    if (obs && job.executionGraph) {
      for (const g of [job.executionGraph, ...(job.executionGraph.__inheritedGraphs?.() ?? [])]) {
        for (const r of latestReceiptsByAttempt(g.receipts())) if (r.status === 'unknown') reconcileBeforeRetry({ graph: g, operationId: r.operationId, attemptId: r.attemptId, freshObservation: obs });
      }
      if (obs.gameSurfaceActive && obs.gameplayStateSig) {
        for (const r of latestReceiptsByAttempt(job.executionGraph.receipts())) {
          const ev = r.status === 'unknown' ? job.executionGraph.deriveOperationEvidence(r.operationId) : null;
          if (ev && !ev.decision?.operation?.isCommit && ev.sourceObs?.gameplayStateSig && ev.sourceObs.gameplayStateSig !== obs.gameplayStateSig) {
            job.executionGraph.appendReceipt(createReceiptRecord({ attemptId: r.attemptId, operationId: r.operationId, status: 'noop', code: 'RECONCILED_GAME_STATE', stateDelta: { changed: false, structured: true, reconciled: true } }));
          }
        }
      }
    }
    (job.episodicGraph ?? this.#episodicGraph)?.syncExecutionGraph?.(job.executionGraph);
    if (this.task.fixes.check) remember(job.seen, controls);
    for (const { name } of entriesOn(controls)) job.entries.add(name);
    return controls;
  }

  async #decideStep(baseCtx, job, controls, agreedYes, isFirst, signal) {
    const [fixes, ctx] = [this.task.fixes, this.#ctx(controls)];
    const gameActive = Boolean(fixes.gamePlay && job.gameplay?.isActive(controls, job.__lastGameSample));
    if (!agreedYes && gameActive && !fixes.progressBudget && job.past.length > 0) {
      const hud = job.__lastGameSample?.gameHud ?? controls.find((c) => c?.n === 0)?.gameHud ?? [];
      const lease = job.gameplay.checkLease({ stateSig: job.__gameplayStateSig, hud, actionDelta: Boolean(job.__lastGameActionDelta), stuckText: STUCK, moreLeftFn: moreLeft });
      if (lease.halt) return { ends: (job.leaseEnd = lease.ending) };
    }
    if (!agreedYes && fixes.progressBudget && (this.screen.checkProgressLease?.(job, controls, STUCK, moreLeft) ?? told.checkLease(job, controls, this.screen.cells, STUCK, moreLeft))) return { ends: job.leaseEnd };
    if (fixes.pairs && !agreedYes && job.pairs === undefined) await pairWords(ctx, job, signal);
    if (fixes.careful && !agreedYes && (job.past.length ? job.isAway || isAllSeen(job) : isFirst)) await findPage(ctx, job, signal);
    const rawKey = String(job.asSaid || job.typed || job.written || '').trim();
    const shouldWarm = Boolean(isFirst && !agreedYes && fixes.universalIntent && !job.turnIntent && !job.schemaMockUnsupported && rawKey && rawKey.toLowerCase() !== 'the job');
    let [warmPromise, warmTimer] = [null, null];
    const startWarm = () => (warmPromise ??= Promise.resolve().then(() => (signal.aborted ? null : ensureTurnIntent(ctx, job, signal))).catch(() => null));
    if (shouldWarm && ((fixes.relational && (this.#sessionHistory?.jobs?.()?.length ?? 0) > 0) || (fixes.map && controls?.some((c) => c?.kind === 'drawing')))) (await startWarm(), syncJobIntent(job));
    else if (shouldWarm && !(this.isSplit || fixes.progressBudget)) warmTimer = setTimeout(() => { warmTimer = null; startWarm(); }, 0);
    const runNext = async () => { try { return await this.#next(job, signal, controls); } finally { if (warmTimer !== null) { clearTimeout(warmTimer); warmTimer = null; } } };
    const rawWish = agreedYes ? bindStepPlanSource(this.screen, job, { ...agreedYes.step }, agreedYes.source) : await told.planWithPrefetch(runNext, startWarm, job, fixes, Boolean(this.isSplit), isFirst);
    if (warmPromise || (shouldWarm && rawWish?.do === 'done')) await startWarm();
    syncJobIntent(job);
    if (signal.aborted) return { aborted: true };
    if (rawWish === undefined) return { ends: formatNoAnswerEnding(job, NO_ANSWER) };
    const wish = normalizeActionStep(rawWish);
    const { step: aim, why } = fixes.map && wish && !agreedYes ? await placedStep(ctx, job, wish, signal) : { step: wish };
    const step = normalizeActionStep(!agreedYes && !why ? await normalizeCarefulStep(aim, controls, ctx, job, signal) : aim);
    if (signal.aborted) return { aborted: true };
    const said = told(step, controls, fixes);
    const blockedMove = !agreedYes && !why && gameActive ? job.gameplay.isMoveBlocked(step, job.__gameplayStateSig) : null;
    const held = agreedYes ? null : why ? { result: why } : blockedMove?.blocked ? { result: blockedMove.prose } : await heldStep(ctx, job, step, said, signal);
    syncJobIntent(job);
    if (signal.aborted) return { aborted: true };
    const stepUnchanged = step && rawWish && step.do === rawWish.do && step.on === rawWish.on && step.text === rawWish.text && step.key === normalizeActionStep(rawWish).key && step.x === rawWish.x && step.y === rawWish.y;
    const extra = agreedYes || why || !stepUnchanged ? [] : parseModelStep.extraOf(rawWish);
    if (isFirst) job.batchSteps = 0;
    return { step, said, held, extra };
  }

  async #applyDecision(job, { step, said, held, extra = [] }, controls, agreedYes, signal) {
    const { fixes } = this.task, most = fixes.long ? MOST_WHEN_LONG : MOST_STEPS, used = fixes.midAside ? (job.stepsTaken ?? 0) : (job.batchSteps ?? 0);
    const [queue, usedIds] = [[step, ...extra].slice(0, Math.max(1, most - used)), new Set()];
    let [batchControls, prevStep, prevOutcome, ran] = [controls, null, null, 0];
    for (const [index, current] of queue.entries()) {
      if (signal.aborted) return { ends: '' };
      if (index > 0 && !parseModelStep.canContinue(prevStep, prevOutcome, current, batchControls, usedIds, job.written)) break;
      const [curSaid, curCtx] = [index === 0 ? said : told(current, batchControls, fixes), this.#ctx(batchControls)];
      const curHeld = index === 0 ? held : await heldStep(curCtx, job, current, curSaid, signal);
      if (signal.aborted) return { ends: '' };
      const there = current && aimed(batchControls, current), from = there && { from: [there.x, there.y] };
      const gameActive = Boolean(fixes.gamePlay && job.gameplay?.isActive(batchControls, job.__lastGameSample));
      const auth = await runAuthorizedStep({
        job, screen: this.screen, pageEpoch: this.#pageEpoch, current, curSaid, curHeld, agreedYes, index, signal, turnEpoch: job.turnEpoch, notKnownText: NOT_KNOWN, fixes,
        onWish: (does) => this.note('wish', { steps: [{ does }] }),
        takeFn: async (normStep) => {
          const effStep = stampConfirmedDriverStep(this.screen, job, normStep ?? current, agreedYes, index);
          if (!gameActive) return this.#takeTracked(job, effStep, curSaid, signal);
          const beforeSample = job.__lastGameSample ?? (await this.screen.sampleGameSurface?.());
          const rawOut = await this.#takeTracked(job, effStep, curSaid, signal);
          const afterSample = (await job.gameplay.settleAfterAction({ signal })) ?? (await this.screen.sampleGameSurface?.());
          job.__lastGameSample = afterSample;
          const resolvedOut = job.gameplay.resolveStepOutcome(effStep, rawOut, beforeSample, afterSample);
          if (resolvedOut?.stateDelta?.visualDigest) job.lastVisualDigest = resolvedOut.stateDelta.visualDigest;
          job.__lastGameActionDelta = Boolean(resolvedOut?.changed || resolvedOut?.stateDelta?.visualMutated || beforeSample?.boardSig !== afterSample?.boardSig);
          return resolvedOut;
        },
      });
      if (auth.breakBatch) break;
      if (auth.ends !== undefined) return { ends: auth.ends };
      const { outcome, receipt, effectiveHeld, transportDropped, haltLostAck } = auth;
      if (isStaleOrInterceptedOutcome(outcome, receipt)) { await this.screen.look(); recordScreenObservation(job, this.screen, this.#pageEpoch); }
      const reaskWords = reaskAfterInterceptOrMismatch(curCtx, job, current, auth, outcome, receipt, job.latestObs?.controls ?? sanitizeObservationControls(this.screen.controls ?? batchControls), index === 0 ? agreedYes : null);
      if (reaskWords) return { ends: reaskWords };
      const [{ result, over }, safeSaid] = [outcome, auth.decision?.operation?.said || curSaid];
      job.acted ||= !effectiveHeld && ['click', 'type', 'key', 'hover'].includes(current.do);
      if (!transportDropped) job.past.push({ said: safeSaid, result, held: Boolean(effectiveHeld), ...(outcome?.outcome && { outcome: outcome.outcome }), ...(!effectiveHeld && current.why && { why: current.why }), ...(!effectiveHeld && current.spot && { at: [current.x, current.y] }), ...(fixes.careful && from) });
      if (agreedYes && index === 0 && String(result ?? '').split(':')[0] !== 'nothing was done') {
        job.pressed.push(agreedYes.about);
        (job.pressedMeta ??= []).push({ about: agreedYes.about, status: receipt?.status ?? (result === NOT_KNOWN ? 'unknown' : 'ok') });
      }
      this.note(effectiveHeld ? 'held' : 'step', { does: `${safeSaid} (${result})` });
      let burstAdded = 0;
      if (gameActive && !effectiveHeld && Array.isArray(current.burst) && current.burst.length > 0 && !signal.aborted) {
        const burstOut = await job.gameplay.runBurst(current.burst, { signal, singleUseObservation: Boolean(this.screen?.envCaps?.singleUseObservation), getDocGeneration: () => Number(this.screen?.docGeneration ?? 1), releaseHeldInputs: () => this.screen?.releaseHeldInputs?.(), stepCtx: { source: 'http_loop', turnEpoch: job.turnEpoch ?? 1, turnSignal: signal } });
        const rec = recordBurstSubsteps(curCtx, job, burstOut, batchControls, fixes, (k, f) => this.note(k, f));
        burstAdded = rec.added;
        if (rec.askWords) return { ends: rec.askWords };
      }
      [ran, job.batchSteps] = [ran + 1 + burstAdded, (job.batchSteps ?? 0) + 1 + burstAdded];
      if (haltLostAck) return { ends: LOST_ACK_MESSAGE };
      if (over) return ((job.state = 'done'), { ends: ENDED });
      if (signal.aborted) return { ends: '' };
      if (fixes.stuck && isLost(job.past.slice(job.since))) return { ends: STUCK };
      if (effectiveHeld) break;
      usedIds.add(current.on); prevStep = current; prevOutcome = { ...outcome, receipt };
      if (receipt?.status === 'ok') batchControls = parseModelStep.optimistic(batchControls, current);
    }
    return used + ran >= most ? { ends: moreLeft(most) } : null;
  }

  async #steps(job, signal, asked, isSeen, resumed = false) {
    const [fixes, ctx, most] = [this.task.fixes, this.#ctx(), this.task.fixes.long ? MOST_WHEN_LONG : MOST_STEPS];
    for (let steps = 0; (fixes.midAside ? job.stepsTaken : steps) < most; steps += 1) {
      const [pastBefore, controls] = [job.past.length, await this.#lookPage(job, steps > 0 || !isSeen, signal, steps === 0 && Boolean(asked))];
      if (!controls) return '';
      const { agreedYes, reaskWords } = steps === 0 && asked ? resolveAgreedYesOrReask(this.#ctx(controls), job, asked, controls) : { agreedYes: null, reaskWords: '' };
      if (reaskWords) return reaskWords;
      const decision = await this.#decideStep(ctx, job, controls, agreedYes, steps === 0 && !(fixes.midAside && resumed && job.askedAt >= 0), signal);
      if (decision.aborted) return '';
      if (decision.ends !== undefined) return decision.ends;
      const outcome = await this.#applyDecision(job, decision, controls, agreedYes, signal);
      if (fixes.midAside) job.stepsTaken += job.past.length - pastBefore;
      if (steps === 0 && asked && this.isDuplexActActive && job.gameplay?.authoritySource === 'http_loop') { job.gameplay.releaseAuthority('http_loop'); job.authoritySource = job.gameplay.authoritySource; }
      if (outcome) return outcome.ends;
    }
    return moreLeft(most);
  }

  async #take(job, step, said, signal = null) {
    const prevSig = this.screen?.turnSignal;
    try {
      if (this.screen && typeof this.screen === 'object' && signal) this.screen.turnSignal = signal;
      if (boardOf.takeLiveWatch) { const watched = await boardOf.takeLiveWatch(this.task.fixes, this.screen, job, step); if (watched) return watched; }
      return (await this.screen.take(step)) ?? { result: NOT_KNOWN };
    } catch (error) { job.past.push({ said, result: NOT_KNOWN }); throw error; }
    finally { if (this.screen && typeof this.screen === 'object' && signal && this.screen.turnSignal === signal) this.screen.turnSignal = prevSig ?? null; }
  }

  get standing() { return buildAgentStanding(this.#job, ENDED); }
  #inWriting(job) { return buildInWritingPrompt({ screen: this.screen, fixes: this.task.fixes, sessionHistory: this.#sessionHistory, job }); }

  async #next(job, signal, sanitizedControls = null) {
    const built = await buildPlannerRequest({ screen: this.screen, task: this.task, sessionHistory: this.#sessionHistory, graph: this.graph, ctxForControls: (c) => this.#ctx(c), job, signal, sanitizedControls, maxTokens: MOST_TOKENS });
    if (!built) return undefined;
    const { request, ir, controls, past, plannedSource } = built, answer = await this.#put(request, signal);
    if (answer === undefined) return undefined;
    if (answer && typeof answer === 'object') {
      const step = answer.irKind === 'plan' ? (this.graph?.planToStep?.(answer, ir) ?? answer) : answer;
      if (step?.why) this.note('text', { text: safeStepWhy(step, controls) });
      return bindStepPlanSource(this.screen, job, step, plannedSource);
    }
    const { step, copied } = parseModelStep(answer, controls, past, this.task.fixes);
    if (!job.isBare && copied) { job.isBare = true; this.note('copied', { text: answer }); return signal.aborted ? undefined : this.#next(job, signal, controls); }
    if (step?.why) this.note('text', { text: safeStepWhy(step, controls) });
    return bindStepPlanSource(this.screen, job, step, plannedSource);
  }

  async #put(parts, signal) {
    const toListener = !parts.silent && Boolean(parts.sound?.length) && !parts.ir?.screenshotUrl && !parts.after?.some((p) => p.type === 'image_url');
    const rawAsk = toListener ? this.ask : (this.askWorker ?? this.ask);
    const ask = this.graph?.isActive && !rawAsk?.__mgWrapped ? (p, sig) => this.graph.askParts(p, sig, this.screen, rawAsk) : rawAsk;
    let payload = !toListener && this.isSplit ? { ...parts, silent: true, ...(parts.ir && { ir: { ...parts.ir, sound: [] } }) } : parts;
    if (!toListener && this.isSplit && this.#job?.written && payload.after?.at(-1)?.type === 'text') {
      const { asSaid, written } = this.#job, prev = payload.after.at(-1).text, heardHead = `The job: ${moments.HEARD}`;
      if (prev.includes(heardHead)) {
        const updated = prev.replace(heardHead, `The job: ${moments.HEARD_AND_WRITTEN(moments.inEnglish(asSaid, written))}`);
        payload = { ...payload, after: [...payload.after.slice(0, -1), textPart(updated)] };
      }
    }
    for (let tries = 0; tries < TRIES && !signal.aborted; tries += 1) {
      try { return await ask(payload, signal); } catch (error) { if (error?.message === 'chat_completions_unsupported') break; if (!signal.aborted) this.note('error', { code: 'no_answer', message: error.message }); }
    }
    return undefined;
  }
}
