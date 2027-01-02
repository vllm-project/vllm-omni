// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { syncPermissionEpoch } from '../lib/observation_store.mjs';
import { CHUNK_MS, errorOf, SAMPLE_RATE } from '../lib/protocol.mjs';
import { activeModel, live, resolveAdapterForModel } from '../models/index.mjs';
import {
  createDuplexResponseGuard, GAMEPLAY_DUPLEX_ACT_TOOL, isRetryableRealtimeError,
  negotiateVisualTransport, SERVER_BUSY, stripDataUrlPrefix, supportsDuplexVideoFrames,
} from './duplex_guard.mjs';
import { PATIENT_PAUSE_MS, PTT_TAIL_MS, speakerGate } from './speaker_gate.mjs';

// The live session only tells when the user speaks unless +gamePlay enables declared duplex act calls.
export function sessionUpdate(model, sampleRate, task) {
  const gamePlay = task?.fixes?.gamePlay === true;
  const autoResponse = Boolean(gamePlay && (resolveAdapterForModel?.(model) ?? activeModel())?.capabilities?.supportsModelNativeTurnPolicy);
  return {
    type: 'session.update',
    session: {
      model, modalities: ['text'], ...(gamePlay && { tools: [GAMEPLAY_DUPLEX_ACT_TOOL] }),
      ...(autoResponse && { instructions: live.DUPLEX_GAMEPLAY, overlap_policy: 'barge_in_on_speech' }),
      input_audio_format: 'pcm16', sample_rate_hz: sampleRate,
      turn_detection: autoResponse ? { type: 'server_vad' } : { type: 'server_vad', create_response: false },
      extra_body: { auto_response: autoResponse },
    },
  };
}

// The frame of a loop that asks the model itself. It listens, stops at once when the user speaks, does one thing at a time
// and says how each ended. What a loop does with a sentence is its own: it takes a new turn, and does its work in it.
export class Listening {
  #turn = new AbortController(); #running = null; #stopped = false; #capabilities = null;
  #visualTransport = 'still_image'; #noChat = false; #nativeTurnPolicy = false; #nextObsContinuation = false;
  #videoEveryAppend = false; #needPeriodFrame = true; #chunkPeriodMs = 1000; #sampleRate = SAMPLE_RATE;
  #pcmSamples = 0; #lastFrameB64 = ''; #permissionEpoch = 0; #awaitingPostRestoreFrame = false;
  #revokedFrameB64 = ''; #revokedDocGen = null; #revokedLayout = null; #respGuard = createDuplexResponseGuard();

  constructor({ screen, task, send, screenshot, note, ask, askWorker, isSplit = false, recorded, end, onDuplexToolCall, capabilities }) {
    Object.assign(this, { screen, task, send, screenshot, note, ask, askWorker, isSplit, recorded, end, ...(onDuplexToolCall && { onDuplexToolCall }) });
    if (capabilities) this.setCapabilities(capabilities);
  }

  get visualTransport() { return this.#visualTransport; }
  get hasChat() { return !this.#noChat || Boolean(this.isSplit || this.askWorker); }
  get permissionEpoch() { return Math.max(this.#permissionEpoch, syncPermissionEpoch(this.screen)); }
  get isDuplexActActive() {
    return Boolean(!this.#stopped && this.task?.fixes?.gamePlay === true && this.#capabilities?.tool_mode === 'declared' && (this.#noChat || this.#nativeTurnPolicy));
  }

  setCapabilities(capabilities = {}, adapterCaps = null) {
    this.#capabilities = capabilities && typeof capabilities === 'object' ? { ...capabilities } : {};
    const cont = capabilities?.function_call_output_continuation;
    [this.#nextObsContinuation, this.#nativeTurnPolicy] = [cont === 'next_observation' || cont === 'automatic', capabilities?.supports_model_native_turn_policy === true];
    const mods = [...(capabilities?.optional_input_modalities ?? []), ...(capabilities?.required_input_modalities ?? [])];
    const acceptsText = mods.some((m) => m === 'text') || Boolean(capabilities?.input_modes?.includes?.('append_text'));
    this.#noChat = capabilities?.supports_chat_completions === false
      || (capabilities?.supports_chat_completions !== true && this.#nativeTurnPolicy && capabilities?.supports_text_only_turn === false && !acceptsText);
    let transport = negotiateVisualTransport(capabilities, adapterCaps);
    if (transport === 'none' && !adapterCaps && supportsDuplexVideoFrames(capabilities) && capabilities?.supports_image_input !== true) transport = 'audio_paired_video_frames';
    if (transport !== 'none') this.#visualTransport = transport;
    this.#videoEveryAppend = Boolean(capabilities?.required_input_modalities?.some?.((m) => m === 'video'));
    const [period, sr] = [Number(capabilities?.chunk_period_ms), Number(capabilities?.sample_rate_hz)];
    this.#chunkPeriodMs = Number.isFinite(period) && period > 0 ? period : 1000;
    if (Number.isFinite(sr) && sr > 0) this.#sampleRate = sr;
  }

  takeVideoFrames(chunkOrMs = CHUNK_MS) {
    if (this.#visualTransport !== 'audio_paired_video_frames') return null;
    if (this.screen?.coverage === 'access_denied') {
      const ep = syncPermissionEpoch(this.screen);
      if (!this.#awaitingPostRestoreFrame) {
        [this.#permissionEpoch, this.#awaitingPostRestoreFrame] = [Math.max(this.#permissionEpoch + 1, ep), true];
        this.#revokedFrameB64 = this.#lastFrameB64 || stripDataUrlPrefix(this.screenshot?.() || this.screen?.shown?.() || '');
        [this.#revokedDocGen, this.#revokedLayout] = [this.screen?.docGeneration, this.screen?.layout];
      }
      this.#lastFrameB64 = '';
      return null;
    }
    this.#permissionEpoch = Math.max(this.#permissionEpoch, syncPermissionEpoch(this.screen));
    if (this.#awaitingPostRestoreFrame) {
      const candB64 = stripDataUrlPrefix(this.screenshot?.() || this.screen?.shown?.() || '');
      const hasFresh = Boolean((candB64 && candB64 !== this.#revokedFrameB64) || (this.screen?.docGeneration !== undefined && this.screen.docGeneration !== this.#revokedDocGen) || (this.screen?.layout !== undefined && this.screen.layout !== this.#revokedLayout));
      if (!hasFresh) return null;
      [this.#awaitingPostRestoreFrame, this.#revokedFrameB64, this.#needPeriodFrame] = [false, '', true];
    }
    const periodSamples = Math.max(1, Math.round((this.#chunkPeriodMs * this.#sampleRate) / 1000));
    const pcmSamples = chunkOrMs && typeof chunkOrMs === 'object' && typeof chunkOrMs.byteLength === 'number'
      ? Math.floor(chunkOrMs.byteLength / 2) : Math.max(0, Math.round(((Number(chunkOrMs) || 0) * this.#sampleRate) / 1000));
    let out = null;
    if (this.screen?.moving) { if (this.#videoEveryAppend && this.#lastFrameB64) out = [this.#lastFrameB64]; }
    else if (this.#videoEveryAppend || this.#needPeriodFrame) {
      const rawB64 = stripDataUrlPrefix(this.screenshot?.() || this.screen?.shown?.() || '') || this.#lastFrameB64;
      if (rawB64) [this.#lastFrameB64, this.#needPeriodFrame, out] = [rawB64, false, [rawB64]];
    }
    this.#pcmSamples += pcmSamples;
    while (this.#pcmSamples >= periodSamples) { this.#pcmSamples -= periodSamples; this.#needPeriodFrame = true; }
    return out;
  }

  stop() { this.#stopped = true; this.#respGuard.tombstone(); this.#turn.abort(); }

  #stopTimer = null; #emptyTapTimer = null; #deferredStopMs = null; #pttSpeaking = false; #lastMs = 0;
  #pttBound = (speakerGate.registerListener(this), true);

  onPttChange(held) {
    if (this.#stopped || speakerGate.mode !== 'ptt') return;
    clearTimeout(this.#stopTimer); clearTimeout(this.#emptyTapTimer);
    [this.#stopTimer, this.#emptyTapTimer] = [null, null];
    if (held) {
      [this.#pttSpeaking, this.#deferredStopMs] = [false, null];
      this.interrupt();
      this.note('speech_started', { ms: this.#lastMs, ptt: true });
    } else if (this.#deferredStopMs !== null) {
      this.#stopTimer = setTimeout(() => this.#flushDeferredStop(), PTT_TAIL_MS);
      this.#stopTimer.unref?.();
    } else if (!this.#pttSpeaking) {
      this.#emptyTapTimer = setTimeout(() => {
        this.#emptyTapTimer = null;
        if (!this.#stopped && !speakerGate.pttHeld && !this.#pttSpeaking && this.#deferredStopMs === null) this.note('waiting', {});
      }, PTT_TAIL_MS);
      this.#emptyTapTimer.unref?.();
    }
  }

  #flushDeferredStop() {
    const ms = this.#deferredStopMs;
    [this.#stopTimer, this.#deferredStopMs, this.#pttSpeaking] = [null, null, false];
    if (this.#stopped || ms === null) return;
    this.note('speech_stopped', { ms });
    if (!this.#nativeTurnPolicy && !this.isDuplexActActive) this.send({ type: 'input_audio_buffer.clear' });
  }

  async #dispatchDuplexToolCall(event) {
    const responseId = String(event.response_id ?? event.item?.response_id ?? '');
    if (this.#stopped || this.#respGuard.isStale(responseId)) return;
    if (responseId) this.#respGuard.adoptIfUninitialized(responseId);
    const [callId, rawArgs] = [String(event.call_id ?? event.item?.call_id ?? ''), event.arguments ?? event.item?.arguments];
    const name = String(event.name ?? event.item?.name ?? this.#respGuard.toolName(callId) ?? '');
    if ((!callId && !name) || (!name && event.type === 'response.function_call_arguments.done')) return;
    const argsJson = typeof rawArgs === 'string' ? rawArgs : JSON.stringify(rawArgs ?? {});
    if (callId && !this.#respGuard.markCall(callId)) return;
    if (name !== GAMEPLAY_DUPLEX_ACT_TOOL.name) {
      if (callId && !this.#stopped && !this.#respGuard.isTombstoned(responseId)) this.send({ type: 'conversation.item.create', item: { type: 'function_call_output', call_id: callId, output: JSON.stringify({ ok: false, status: 'refused', reason: 'unsupported_duplex_tool', result: 'unsupported tool' }) } });
      return;
    }
    if (typeof this.onDuplexToolCall !== 'function') return;
    const [epoch, responseSignal] = [this.#respGuard.cancelEpoch, this.#respGuard.signalForResponse(responseId)];
    const callPayload = Object.defineProperty({ callId, name, argsJson, responseId }, 'signal', { value: responseSignal });
    let resultPayload;
    try { resultPayload = await this.onDuplexToolCall(callPayload); }
    catch (err) { resultPayload = { ok: false, status: 'error', result: err?.message ?? String(err) }; }
    if (this.#stopped || responseSignal.aborted || this.#respGuard.isTombstoned(responseId) || (!responseId && this.#respGuard.cancelEpoch !== epoch)) return;
    const output = typeof resultPayload === 'string' ? resultPayload : JSON.stringify(resultPayload ?? { ok: true });
    this.send({ type: 'conversation.item.create', item: { type: 'function_call_output', call_id: callId, output } });
    if (!this.#nativeTurnPolicy && !this.#nextObsContinuation) this.send({ type: 'response.create' });
  }

  handle(event) {
    if (this.#stopped || !this.#pttBound) return;
    const isPtt = speakerGate.mode === 'ptt';
    const isPatient = !isPtt && (Boolean(this.task?.fixes?.patientPause) || speakerGate.mode === 'patient');
    switch (event.type) {
      case 'session.created': case 'session.updated': if (event.session?.capabilities) this.setCapabilities(event.session.capabilities); break;
      case 'response.created': this.#respGuard.openResponse(typeof event.response?.id === 'string' ? event.response.id : ''); break;
      case 'response.cancelled': case 'response.done': this.#respGuard.finishResponse(event); break;
      case 'conversation.item.added': case 'conversation.item.created': case 'response.output_item.added':
        if (event.item?.type === 'function_call') this.#respGuard.noteCall(event.item.call_id, event.item.name);
        break;
      case 'response.function_call_arguments.done':
        void this.#dispatchDuplexToolCall(event);
        break;
      case 'response.output_item.done':
        if (event.item?.type === 'function_call') void this.#dispatchDuplexToolCall(event);
        break;
      case 'input_audio_buffer.speech_started':
        clearTimeout(this.#emptyTapTimer);
        this.#emptyTapTimer = null;
        this.#lastMs = event.audio_start_ms ?? this.#lastMs;
        if (isPtt && !speakerGate.isPttOpen) break;
        if (this.#stopTimer || (isPtt && this.#pttSpeaking)) {
          clearTimeout(this.#stopTimer);
          [this.#stopTimer, this.#deferredStopMs] = [null, null];
          break;
        }
        if (isPtt) this.#pttSpeaking = true;
        this.interrupt();
        this.note('speech_started', { ms: event.audio_start_ms });
        break;
      case 'input_audio_buffer.speech_stopped':
        this.#lastMs = event.audio_end_ms ?? this.#lastMs;
        if (isPtt && speakerGate.pttHeld) { this.#deferredStopMs = event.audio_end_ms; break; }
        if (isPatient) {
          this.#deferredStopMs = event.audio_end_ms;
          clearTimeout(this.#stopTimer);
          this.#stopTimer = setTimeout(() => this.#flushDeferredStop(), PATIENT_PAUSE_MS);
          this.#stopTimer.unref?.();
          break;
        }
        [this.#pttSpeaking, this.#deferredStopMs] = [false, null];
        this.note('speech_stopped', { ms: event.audio_end_ms });
        if (!this.#nativeTurnPolicy && !this.isDuplexActActive) this.send({ type: 'input_audio_buffer.clear' });
        break;
      case 'error': {
        const err = errorOf(event), nonFatalDuplex = this.isDuplexActActive && (err.code === 'invalid_tool_call' || err.code === 'response_already_active');
        if (nonFatalDuplex) { this.#respGuard.tombstone(event.response_id); this.note?.('error', err); break; }
        this.end(this.endingOf(err, event));
        break;
      }
    }
  }

  endingOf(err, event = null) { return isRetryableRealtimeError(err, event) ? SERVER_BUSY : err.message; }

  interrupt() {
    this.#respGuard.tombstone();
    this.#turn.abort();
    this.screen.heard();
  }

  newTurn() {
    const [previous, next] = [this.#turn, new AbortController()];
    this.#turn = next;
    previous.abort();
    return next.signal;
  }

  async inTurn(signal, work, settle = () => {}) {
    await this.#running;
    if (signal.aborted) return;
    this.screen.heard();
    this.#running = work().catch((error) => this.failed(error, signal));
    const ending = await this.#running;
    if (signal.aborted) return;
    settle(ending);
    this.note('waiting', { ending });
    return ending;
  }

  failed(error, signal) { if (!signal.aborted) this.end(error.message); }
}
