// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { CHUNK_MS, errorOf, FATAL_ERRORS, MAX_HOLD_MS, SAMPLE_RATE, silenceOf } from '../lib/protocol.mjs';
import { activeModel, live, resolveAdapterForModel } from '../models/index.mjs';
import {
  createDuplexResponseGuard,
  negotiateVisualTransport,
  stripDataUrlPrefix,
  supportsDuplexVideoFrames,
} from './duplex_guard.mjs';
import { ClickTracker } from './live_clicks.mjs';
import { OrderSettlement } from './live_order.mjs';
import { PATIENT_PAUSE_MS, speakerGate } from './speaker_gate.mjs';
import { Steps, toolsOf } from './steps.mjs';

export { negotiateVisualTransport, stripDataUrlPrefix, supportsDuplexVideoFrames };

const [REPROMPT_MS, AFTER_SPEECH_MS, UNANSWERED_MS, MAX_FRUITLESS] = [1000, 2000, 3000, 3];
const IGNORED_STEP_OUTCOMES = new Set(Object.keys({ stale: 1, replaced: 1, speaking: 1, spoken: 1, dropped: 1, cancelled: 1, failed: 1 }));

export function sessionUpdate(model, sampleRate, task) {
  const autoResponse = Boolean((resolveAdapterForModel?.(model) ?? activeModel())?.capabilities?.supportsModelNativeTurnPolicy);
  return {
    type: 'session.update',
    session: {
      model, modalities: ['text'], instructions: `${task.instructions} ${live.HOW_TO_ACT}`,
      tools: toolsOf(task), temperature: 0, input_audio_format: 'pcm16', sample_rate_hz: sampleRate,
      turn_detection: { type: 'server_vad', ...(task.startsEarly && { silence_duration_ms: silenceOf(task) }) },
      overlap_policy: 'barge_in_on_speech',
      extra_body: { auto_response: autoResponse, ...(task.keepsSteps && { function_call_interrupt_policy: 'keep' }) },
    },
  };
}

export class Agent {
  #timer = null; #patientTimer = null; #screenshots = new Map(); #steps; #order; #clicks; #plan = null; #calls = new Set();
  #asked = false; #askWhenMoved = false; #busy = false; #called = false; #waited = false; #fruitless = 0;
  #shownLayout = null; #last = null; #request = null; #replayedMs = 0; #replayed = false; #restart = false;
  #passedOver = false; #askedAgain = false; #replay = null; #admittedLayout = null; #settled = true;
  #nextObsContinuation = false; #awaitingNextObs = false; #nativeTurnPolicy = false; #supportsTextTurn = true;
  #visualTransport = 'still_image'; #videoEveryAppend = false; #chunkPeriodMs = 1000; #sampleRate = SAMPLE_RATE;
  #pcmSamples = 0; #needPeriodFrame = true; #stagedFrame = null; #lastFrameB64 = '';
  #respGuard = createDuplexResponseGuard();

  constructor({ screen, task = screen?.task, send, screenshot, note, end, restart, askSend, askRecall, askWords, capabilities }) {
    Object.assign(this, { screen, task, send, screenshot, note, end, restart, askSend, askRecall, askWords, active: true });
    if (capabilities) this.setCapabilities(capabilities);
    this.#clicks = new ClickTracker(task);
    this.#order = new OrderSettlement({
      agent: this, screen, task, note,
      onMoved: () => this.#steps.moved(), onDirtyLayout: () => (this.#shownLayout = null),
      onPause: () => this.#pause(), onAskNow: () => this.#askIn(0),
    });
    this.#steps = new Steps({
      screen, task, note,
      refuses: () => (this.#finished() ? 'finished' : this.#waited && 'waiting'),
      allows: (input) => this.#order.allows(input), meant: () => this.#clicks.meant,
      onStep: (step) => this.#stepped(step), onEnd: () => this.active && this.#released(),
    });
  }

  get last() { return this.#clicks.last; }
  set last(value) { this.#clicks.last = value; }
  start() { this.#refresh(); }
  get visualTransport() { return this.#visualTransport; }

  setCapabilities(capabilities = {}, adapterCaps = null) {
    const cont = capabilities?.function_call_output_continuation;
    this.#nextObsContinuation = cont === 'next_observation' || cont === 'automatic';
    if (!this.#nextObsContinuation) this.#awaitingNextObs = false;
    this.#nativeTurnPolicy = capabilities?.supports_model_native_turn_policy === true;
    this.#supportsTextTurn = capabilities?.supports_text_only_turn === true || (!this.#nativeTurnPolicy && capabilities?.supports_text_only_turn !== false);
    const transport = negotiateVisualTransport(capabilities, adapterCaps);
    if (transport !== 'none') this.#visualTransport = transport;
    this.#videoEveryAppend = Boolean(capabilities?.required_input_modalities?.some?.((m) => m === 'video'));
    const [period, sr] = [Number(capabilities?.chunk_period_ms), Number(capabilities?.sample_rate_hz)];
    this.#chunkPeriodMs = Number.isFinite(period) && period > 0 ? period : 1000;
    if (Number.isFinite(sr) && sr > 0) this.#sampleRate = sr;
  }

  takeVideoFrames(chunkOrMs = CHUNK_MS) {
    if (this.#visualTransport !== 'audio_paired_video_frames') return null;
    const periodSamples = Math.max(1, Math.round((this.#chunkPeriodMs * this.#sampleRate) / 1000));
    const pcmSamples = chunkOrMs && typeof chunkOrMs === 'object' && typeof chunkOrMs.byteLength === 'number'
      ? Math.floor(chunkOrMs.byteLength / 2)
      : Math.max(0, Math.round(((Number(chunkOrMs) || 0) * this.#sampleRate) / 1000));
    let out = null;
    if (this.screen?.moving) {
      if (this.#videoEveryAppend && this.#lastFrameB64) out = [this.#lastFrameB64];
    } else if (this.#stagedFrame) {
      const { rawB64, layout } = this.#stagedFrame;
      [this.#stagedFrame, this.#needPeriodFrame, this.#admittedLayout, out] = [null, false, layout, [rawB64]];
    } else if ((this.#videoEveryAppend || this.#needPeriodFrame) && (this.#lastFrameB64 || this.screenshot)) {
      const rawB64 = stripDataUrlPrefix(this.screenshot?.() ?? '') || this.#lastFrameB64;
      if (rawB64) [this.#lastFrameB64, this.#needPeriodFrame, this.#admittedLayout, this.#shownLayout, out] = [rawB64, false, this.screen.layout, this.screen.layout, [rawB64]];
    }
    this.#pcmSamples += pcmSamples;
    while (this.#pcmSamples >= periodSamples) {
      this.#pcmSamples -= periodSamples;
      this.#needPeriodFrame = true;
    }
    return out;
  }

  restarted(replay) { this.#replay = replay; if (!this.screen.moving) this.#resume(); }

  #resume() {
    const replay = this.#replay;
    clearTimeout(this.#patientTimer);
    [this.#patientTimer, this.#replay, this.#busy, this.#awaitingNextObs] = [null, null, false, false];
    this.#respGuard.tombstone();
    this.#calls.clear();
    const isEarlier = this.#request?.goesOn && !this.#steps.done.length;
    const clicked = isEarlier ? this.#clicks.before : this.#clicks.goesOn ? this.#steps.done : [];
    this.#show(clicked.length ? this.task.goOn(clicked) : this.#clicks.meant && this.task.means(this.#clicks.meant));
    this.#replayedMs = replay();
    this.note('restarted');
    this.#askIn(2 * AFTER_SPEECH_MS);
  }

  stop() {
    this.active = false;
    this.#respGuard.tombstone();
    clearTimeout(this.#timer);
    clearTimeout(this.#patientTimer);
    this.#patientTimer = null;
    this.screen.forget?.();
    this.#steps.stop();
    this.waitFor(0);
    this.#clicks.decided();
  }

  get clicksOn() { return this.#clicks.clicksOn; }
  inContext(request) { return this.#clicks.inContext(request); }

  understood(request) {
    const ended = this.#finished();
    this.#request = request;
    this.#order.fillSure(this.#request, this.#steps.speaking);
    this.#steps.release();
    if (this.#order.comparing) return this.#goOn();
    this.#clicks.updateEndless(request);
    if (request.which && this.#isIdle()) this.#askIn(0);
    else if (this.task.asksKind && !this.#passedOver && this.#isIdle() && !this.#asked) this.#carryOn(ended);
    else this.#reconsider();
  }

  // The answer can come after the clicking has paused.
  #carryOn(ended) {
    if (this.#waited && this.#clicks.stillStands(this.#request, this.#steps.done)) this.#startOver('wait', true);
    else if (ended && !this.#waited && !this.#finished()) this.#askIn(0);
  }

  // The sentence with the stop word asked for a change, and the page has made it. So the rest of the request goes on.
  changed() { this.#request = { kind: 'change' }; this.#settled = false; this.#order.changed(); }
  hold(ms) { this.#steps.hold(ms); }
  holdLonger(ms) { this.#steps.holdLonger(ms); }
  forgetKept() { this.#clicks.clearKept(); this.#steps.dropTold(); }
  understoodSend(answer) { this.#order.understoodSend(answer, () => this.#goOn()); }
  recalled(said) { this.#order.recalled(said, this.#request, this.#steps.speaking, () => this.#goOn()); }
  transcribed(sentences) { this.#order.transcribed(sentences, this.#request, this.#steps.speaking, () => this.#goOn()); }
  #goOn() { this.#order.goOn(this.#finished(), this.#request); }
  deciding() { this.#clicks.deciding(this.active); }

  // The words mean this square. With null the model decides.
  means(colour) {
    const finished = this.#finished();
    this.#clicks.meant = colour;
    this.#clicks.decided();
    if (finished && !this.#finished() && this.#isIdle()) this.#askIn(0);
    else this.#reconsider();
  }

  #isIdle() { return this.active && !this.#steps.speaking && !this.#busy; }
  waitFor(ms) { return this.#clicks.waitFor(ms); }
  #reconsider() { if (this.#passedOver && this.#isIdle()) this.#askAgain(); }

  screenMoved() {
    if (!this.active) return;
    if (!this.screen.unchanged) this.#clicks.clearPressed();
    if (this.#replay) return this.#resume();
    this.#order.fillSure(this.#request, this.#steps.speaking);
    if (this.#steps.running) return this.#steps.moved();
    if (this.#askWhenMoved) return this.#ask();
    this.#refresh();
    if (this.#order.comparing) this.#goOn();
  }

  handle(event) {
    const respId = String(event?.response_id ?? event?.item?.response_id ?? '');
    if (event.type === 'response.output_item.done' && this.#respGuard.isStale(respId)) return;
    if (event.type === 'response.output_item.done' && event.item?.type === 'function_call') this.#call(event.item, respId);
    else if (this.active) this.#follow(event);
  }

  #follow(event) {
    switch (event.type) {
      case 'session.created':
      case 'session.updated':
        if (event.session?.capabilities) this.setCapabilities(event.session.capabilities);
        break;
      case 'conversation.item.created':
        this.#admittedLayout = this.#screenshots.get(event.item?.id) ?? this.#admittedLayout;
        break;
      case 'input_audio_buffer.speech_started':
        if (this.#patientTimer) {
          clearTimeout(this.#patientTimer);
          this.#patientTimer = null;
          break;
        }
        this.#respGuard.tombstone();
        this.#replayed = event.audio_start_ms < this.#replayedMs;
        [this.#askWhenMoved, this.#awaitingNextObs, this.#order.comparing] = [false, false, false];
        clearTimeout(this.#timer);
        this.note('speech_started', { ms: event.audio_start_ms, replayed: this.#replayed });
        this.#steps.speechStarted();
        if (!this.#replayed) this.waitFor(0);
        this.#clicks.decided();
        break;
      case 'input_audio_buffer.speech_stopped':
        if (speakerGate.mode === 'patient' || Boolean(this.task?.fixes?.patientPause)) {
          clearTimeout(this.#patientTimer);
          this.#patientTimer = setTimeout(() => { this.#patientTimer = null; if (this.active) this.#finishSpeechStopped(event); }, PATIENT_PAUSE_MS);
          this.#patientTimer.unref?.();
          break;
        }
        this.#finishSpeechStopped(event);
        break;
      case 'response.created': {
        clearTimeout(this.#timer);
        const nextId = typeof event.response?.id === 'string' ? event.response.id : '';
        [this.#asked, this.#askWhenMoved, this.#awaitingNextObs, this.#busy, this.#called] = [false, false, false, true, false];
        this.#plan += 1;
        this.#respGuard.openResponse(nextId, this.#plan);
        this.#steps.begin(this.#plan, this.#admittedLayout);
        this.#clicks.clearHeld();
        this.note('response_started', { layout: this.#admittedLayout });
        break;
      }
      case 'response.output_item.done':
        for (const { text, transcript } of event.item?.content ?? []) {
          const said = (text ?? transcript ?? '').trim();
          if (said) this.note('text', { text: said });
        }
        break;
      case 'response.cancelled':
      case 'response.done': {
        const { status, isAborted, responseId: did, priorActive, matchesActive, knownPlan } = this.#respGuard.finishResponse(event);
        const planId = knownPlan ?? ((!did || did === priorActive) ? this.#plan : null);
        if (isAborted && planId !== null) this.#steps.cancelPlan?.(planId, status);
        if (!matchesActive) break;
        this.note('response_done', { status: status || event.response?.status });
        if (!isAborted && planId !== null) this.#steps.end(planId);
        break;
      }
      case 'error':
        this.#fail(errorOf(event));
        break;
    }
  }

  #finishSpeechStopped(event) {
    const leftOver = !this.#replayed && !this.#settled;
    if (!this.#replayed) {
      this.#clicks.keepLast(this.#request, this.#steps.done);
      this.#clicks.keepBefore(this.#steps.done);
      this.#order.reset();
      if (!leftOver) this.screen.forget?.();
      [this.#request, this.#settled, this.#clicks.meant, this.#clicks.hits, this.#askedAgain] = [null, false, null, 0, false];
    }
    this.#steps.speechStopped({ sameRequest: this.#replayed });
    [this.#passedOver, this.#waited, this.#fruitless, this.#restart, this.#last] = [false, false, 0, false, null];
    this.#clicks.clearPressed();
    if (this.task.asksStop) this.hold(MAX_HOLD_MS);
    this.note('speech_stopped', { ms: event.audio_end_ms, replayed: this.#replayed, ...(leftOver && { leftOver }) });
    this.#askIn(AFTER_SPEECH_MS);
  }

  #call(item, respId = '') {
    if (this.#respGuard.isStale(respId)) return;
    if (this.#clicks.later(() => this.#call(item, respId))) return;
    if (this.#calls.has(item.call_id)) return;
    this.#calls.add(item.call_id);
    const planId = this.#respGuard.planFor(respId) ?? this.#plan;
    if (item.name !== 'wait' && !this.#steps.cut) {
      for (const step of this.#clicks.takeUp(this.#admittedLayout)) this.#steps.add(planId, step);
      if (!this.#finished()) this.#order.ensureRecalled();
    }
    this.#steps.add(planId, item);
  }

  #stepped({ step, outcome, output }) {
    if (step.name === 'wait') {
      if (outcome === 'ok') this.#waited = true;
      if (!this.#called) this.forgetKept();
    } else {
      this.#called = true;
      if (outcome === 'hit') {
        this.#fruitless = 0;
        this.#clicks.hits += 1;
      } else if (!IGNORED_STEP_OUTCOMES.has(outcome) && !this.screen.wasFixed) this.#fruitless += 1;
      const missed = !this.task.plans && ['empty', 'another'].includes(outcome);
      if (missed && step.arguments === this.#last && this.#clicks.hits > 0) this.#restart = true;
      this.#last = step.arguments;
      // A kept step is older than the last sentence, so it doesn't settle what that sentence says.
      if (step.told && outcome === 'hit') this.screen.settled.delete(this.#steps.done.at(-1));
      this.#clicks.recordPress(step, outcome);
    }
    const kept = outcome === 'spoken' && this.#clicks.keep(step, this.screen);
    if (!this.active || step.told) return;
    this.send({
      type: 'conversation.item.create',
      item: { type: 'function_call_output', call_id: step.call_id, output: kept ? live.notApplied('kept') : output },
    });
    if (this.#nextObsContinuation) this.#awaitingNextObs = true;
  }

  #fail({ code, message }) {
    this.note('error', { code, message });
    if (FATAL_ERRORS[code]) this.end(FATAL_ERRORS[code]);
    else if (this.#asked) this.#released();
  }

  #released() {
    if (this.#clicks.later(() => this.active && this.#released())) return;
    const [{ cut, handedBack }, answered] = [this.#steps, this.#busy];
    if (cut !== 'spoken') this.#clicks.clearKept();
    [this.#asked, this.#busy] = [false, false];
    if (!this.#called) this.#fruitless += 1;
    const isOver = this.#waited || this.#fruitless >= MAX_FRUITLESS || this.#steps.done.length >= this.task.maxSteps;
    this.#order.done = isOver || handedBack || (Boolean(this.askRecall) && this.#fruitless > 0);
    const goesOn = this.#waited && this.#clicks.stillStands(this.#request, this.#steps.done);
    this.#passedOver = !this.#clicks.counted(this.#steps.done).length && (this.#waited || this.#fruitless >= MAX_FRUITLESS);
    if (this.#steps.speaking) this.#refresh();
    else if (this.#finished()) this.#pause();
    else if (goesOn || (this.#restart && !this.#waited)) this.#startOver(goesOn ? 'wait' : 'miss', goesOn);
    else if (this.#askAgain()) return;
    else if (isOver || (this.askRecall ? answered : this.#called || this.#order.done)) this.#goOn();
    else { this.#refresh(); this.#askIn(REPROMPT_MS); }
  }

  #askAgain() {
    if (!this.#passedOver || this.#askedAgain || !this.#clicks.wantsClicks(this.#request, this.#steps.done)) return false;
    this.#askedAgain = true;
    this.#fruitless = 0;
    this.#startOver('passed_over', false);
    return true;
  }

  #startOver(after, goesOn) {
    [this.#clicks.goesOn, this.#restart, this.#passedOver, this.#waited, this.#clicks.hits, this.#last] = [goesOn, false, false, false, 0, null];
    this.#clicks.clearPressed();
    this.note('restart', { after });
    clearTimeout(this.#timer);
    [this.#askWhenMoved, this.#busy] = [false, true];
    this.restart();
  }

  #finished() { return this.#clicks.finished(this.#request, this.#steps.done); }

  #pause() {
    this.#awaitingNextObs = false;
    this.#settled = this.#request?.kind !== 'stop' && !this.screen.question;
    this.#refresh();
    const { unsure, which } = (this.#finished() && this.#request) || {};
    const colour = this.#clicks.mostlyClicked(this.#steps.done) ?? unsure?.colour;
    const { isOpen } = this.#order;
    const stuck = this.#clicks.isStuck(this.screen.moving);
    const how = { ...(which && { which }), ...(isOpen && { isOpen }), ...(stuck && { stuck: true }) };
    this.note('waiting', { ...(unsure && { unsure: { ...unsure, colour } }), ...how });
  }

  #askIn(delay) { clearTimeout(this.#timer); this.#timer = setTimeout(() => this.#ask(), delay); }

  #ask() {
    this.#askWhenMoved = this.screen.moving;
    if (this.#askWhenMoved || this.#busy) return;
    if (this.#finished() || this.#clicks.isStuck(this.screen.moving)) { this.#awaitingNextObs = false; return this.#pause(); }
    this.#show();
    [this.#asked, this.#called] = [true, false];
    const suppressCreate = this.#nativeTurnPolicy || !this.#supportsTextTurn || (this.#nextObsContinuation && this.#awaitingNextObs);
    if (!suppressCreate) { this.#awaitingNextObs = false; this.send({ type: 'response.create' }); }
    this.note('asked');
    clearTimeout(this.#timer);
    this.#timer = setTimeout(() => { this.note('unanswered'); this.#released(); }, UNANSWERED_MS);
  }

  #refresh() {
    const idle = !this.#asked && !this.#busy && !this.screen.moving;
    if (idle && this.#shownLayout !== this.screen.layout) this.#show();
  }

  #show(text = null) {
    if (this.screen?.moving && !text) return;
    const id = `screen_${this.#screenshots.size + 1}`;
    const layout = this.screen.layout;
    this.#shownLayout = layout;
    this.#screenshots.set(id, layout);
    if (this.#visualTransport === 'audio_paired_video_frames') {
      const rawB64 = !this.screen?.moving ? stripDataUrlPrefix(this.screenshot?.() ?? '') : '';
      if (rawB64) [this.#stagedFrame, this.#lastFrameB64] = [{ id, layout, rawB64 }, rawB64];
      if (text && this.#supportsTextTurn) {
        this.send({ type: 'conversation.item.create', item: { id, type: 'message', role: 'user', content: [{ type: 'input_text', text }] } });
      }
      this.note('screenshot', { id, layout });
      return;
    }
    this.send({
      type: 'conversation.item.create',
      item: { id, type: 'message', role: 'user', content: [{ type: 'input_image', image_url: this.screenshot() }, ...(text ? [{ type: 'input_text', text }] : [])] },
    });
    this.note('screenshot', { id, layout });
  }
}
