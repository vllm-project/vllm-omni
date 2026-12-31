// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import { syncPermissionEpoch } from '../lib/observation_store.mjs';
import { CHUNK_MS, errorOf, SAMPLE_RATE, silenceOf } from '../lib/protocol.mjs';
import * as modelRegistry from '../models/index.mjs';
import { activeModel, question } from '../models/index.mjs';
import { createSessionCommandOf } from './dictation.mjs';
import { isRetryableRealtimeError, negotiateVisualTransport, SERVER_BUSY } from './duplex_guard.mjs';
import * as liveLoop from './live_loop.mjs';
import { Microphone, NO_MICROPHONE } from './microphone.mjs';
import { createSessionGraph, resolveTopology } from './model_graph.mjs';
import { Recording } from './recording.mjs';
import { Questions } from './transport.mjs';
import { Voice } from './voice.mjs';
import { computeRms, createDuplexAudioStream, SPEECH_RMS_FLOOR } from './voice_player.mjs';

const MAX_UNSENT_BYTES = 256 * 1024;
const OPEN_TIMEOUT_MS = 30_000;
const CLOSE_TIMEOUT_MS = 1000;
const LIST_TIMEOUT_MS = 30_000; // A small card with several users needs more than ten seconds for a list of steps.

function realtimeUrl(server, model) {
  const base = new URL(typeof server === 'string' ? server : server.href);
  if (base.protocol === 'http:') base.protocol = 'ws:';
  else if (base.protocol === 'https:') base.protocol = 'wss:';
  const url = new URL('/v1/realtime', base);
  url.search = new URLSearchParams({ duplex: '1', autostart: '0', model });
  return url;
}

// One session with the server, from the microphone to `onEnd`. It hands the server's messages to the loop of the task, and
// delegates task-specific sentence decisions to `task.createController` when the task provides one.
export class Session {
  #loop; #recording; #questions; #graphQuestions; #controller; #microphone; #duplexAudio = null;
  #socket = null; #url = null; #ended = false; #waiting = null; #burst = 0; #graph = null; #wantsDuplexAudio = false; #httpVad = null;

  constructor(config) {
    const { run, task, screen, pointer, inSidePanel, screenshot, note, status, idle, isReplaced, onEnd } = config;
    Object.assign(this, { run, task, screen, note, status, isReplaced, onEnd });
    this.ready = false;
    this.visualTransport = 'still_image';
    this.#wantsDuplexAudio = Boolean(config.readAloud || config.talkFreely || config.duplexAudio);
    const loadAudio = config.loadAudio ?? ((wav) => new Audio(`data:audio/wav;base64,${wav}`));
    this.#duplexAudio = createDuplexAudioStream({ loadAudio, note: (k, f) => this.note?.(k, f), playEnabled: Boolean(this.#wantsDuplexAudio || config.loadAudio) });
    this.#loop = task.loop ?? liveLoop;
    this.#recording = new Recording({ task, screen, continues: (soon) => this.agent.continues?.(soon) ?? soon });
    this.#questions = new Questions(run.model);
    this.#graphQuestions = this.#createGraphQuestions();

    // Bind ModelGraph topology BEFORE instantiating `this.#loop.Agent` (and any `withDictation(...)` wrapper)
    // so dictation and inner task agents capture graph-routed `ask` / `askWorker` callbacks from initialization.
    if (config.topology !== undefined) {
      if (config.topology) this.setTopology(config.topology);
    } else {
      try {
        const initialTopo = resolveTopology();
        if (initialTopo) this.setTopology(initialTopo);
      } catch (err) {
        note?.('error', { message: err?.message ?? String(err) });
      }
    }

    const [workerProps, sessionAsk] = [this.#initWorker(config.worker), this.#wrapGraphAsk((parts, signal) => this.#askList(parts, signal), false)];
    const commandOf = createSessionCommandOf(config, task, this.#loop, sessionAsk, this.#graphQuestions);
    this.agent = new this.#loop.Agent({
      screen, task, note: (kind, fields) => this.#noted(kind, fields), ask: sessionAsk, ...workerProps, ...(commandOf && { commandOf }),
      isSplit: Boolean(workerProps.isSplit || this.#graph?.plannerRequiresTranscript), recorded: () => this.#recording.sentence,
      askSend: task.asksSend && (() => this.#controller.askSend()), askRecall: task.asksRecall && (() => this.#controller.askRecall()),
      askWords: task.asksWords && (() => this.#controller.askWords()), restart: () => this.#restart(), send: (event) => this.#send(event),
      screenshot, end: (reason) => this.end(reason),
    });
    if (this.agent) this.agent.graph = this.#graph;
    this.#controller = task.createController?.({ task, screen, agent: this.agent, recording: this.#recording, questions: this.#graphQuestions, pointer, note, idle }) ?? null;
    this.#microphone = new Microphone({ inSidePanel, onSound: (pcm) => this.#sendAudio(pcm), onLost: () => this.end('The microphone was disconnected.') });
    if (config.readAloud || config.talkFreely) {
      this.#voice = new Voice({
        questions: this.#graphQuestions, sampleRate: SAMPLE_RATE, task, screen, recorded: () => this.#recording.sentence,
        screenshot, standing: () => this.agent.standing ?? null, loadAudio, note, readAloud: Boolean(config.readAloud), talkFreely: Boolean(config.talkFreely),
      });
      const rawNote = this.note;
      this.note = (kind, fields) => {
        const res = rawNote(kind, fields);
        if (res !== false && (kind === 'session_ready' || kind === 'stopped')) this.#voice?.noted({ kind, ...fields });
        return res;
      };
    }
  }

  // The user has said stop, and nothing since that takes it back.
  get isStopped() { return Boolean(this.#controller?.isStopped); }
  get questions() { return this.#graphQuestions; }

  #createGraphQuestions() {
    const [raw, self] = [this.#questions, this];
    return {
      get model() { return raw.model; },
      set model(v) { raw.model = v; },
      connect(url) {
        raw.connect(url);
        self.#graph?.connectDefault(url);
      },
      ask(body, signal, timeoutMs) {
        return self.#graph?.isActive
          ? self.#graph.askRaw(body, signal, { timeoutMs, screen: self.screen, fallback: (b, s, t) => raw.ask(b, s, t) })
          : raw.ask(body, signal, timeoutMs);
      },
      answer(q, said, signal, parse, about) {
        return self.#graph?.isActive
          ? self.#graph.askRaw({ model: raw.model }, signal, { mode: 'answer', question: q, said, parse, about, screen: self.screen, fallback: () => raw.answer(q, said, signal, parse, about) }).catch((error) => ({ kind: 'unclear', error: error.message }))
          : raw.answer(q, said, signal, parse, about);
      },
      complete(body, signal, timeoutMs) {
        return self.#graph?.isActive
          ? self.#graph.askRaw({ model: raw.model, ...body }, signal, { mode: 'complete', timeoutMs, screen: self.screen, fallback: (b, s, t) => raw.complete(b, s, t) })
          : raw.complete(body, signal, timeoutMs);
      },
      transcribe(wavBuffer, opts = {}, signal, timeoutMs) {
        return self.#graph?.isActive
          ? self.#graph.askRaw(opts, signal, { mode: 'transcribe', wavBuffer, timeoutMs, screen: self.screen, fallback: (o, s, t) => raw.transcribe(wavBuffer, o, s, t) })
          : raw.transcribe(wavBuffer, opts, signal, timeoutMs);
      },
    };
  }

  #wrapGraphAsk(fn, isWorker = false) {
    return Object.assign((parts, signal) => {
      if (!this.#graph?.isActive) return fn(parts, signal);
      let payload = parts && !parts.silent && parts.sound === undefined ? { ...parts, sound: this.#recording.said } : parts;
      const executionGraph = this.agent?.executionGraph ?? null;
      if (payload?.ir && !payload.ir.executionGraph && executionGraph) {
        payload = { ...payload, ir: { ...payload.ir, executionGraph } };
      }
      return this.#graph.askParts(payload, signal, this.screen, fn, {
        ...(isWorker && { preferWorkerFallback: true }),
        ...(executionGraph && { executionGraph }),
      });
    }, { __mgWrapped: true });
  }

  setTopology(spec) {
    this.#graph = spec
      ? createSessionGraph(spec, {
          defaultServer: this.#url?.href ?? '',
          defaultModel: this.run?.model ?? '',
          trace: (fields) => this.note?.('model_graph', fields),
          onUrgentStop: () => this.note?.('urgent_stop', {}),
        })
      : null;
    if (this.agent) {
      this.agent.graph = this.#graph;
      this.agent.isSplit = Boolean(this.#worker || this.#graph?.plannerRequiresTranscript);
    }
    if (this.screen && typeof this.screen === 'object') this.screen.__mgListenerActive = Boolean(this.#graph?.hasTurn1Listener);
    return this.#graph;
  }

  async open(server) {
    try {
      const url = realtimeUrl(server, this.run.model);
      this.#graph?.connectDefault(url);
      if (this.agent) this.agent.isSplit = Boolean(this.#worker || this.#graph?.plannerRequiresTranscript);
      await this.#microphone.check();
      await this.#attach(this.screen);
      if (this.#ended) return;
      this.status('Waiting for the microphone…');
      await this.#microphone.open();
      if (this.#ended) return;
      this.status('Connecting…');
      this.#connect(url);
    } catch (error) {
      this.end(NO_MICROPHONE[error.name] ?? `Could not start: ${error.message}`);
    }
  }

  // ---- Tab attachment lifecycle (separated from #noted and #askList so patches stay disjoint)
  //
  setFixes(fixes) {
    if (!this.task?.fixes) return;
    this.task = { ...this.task, fixes: { ...fixes } };
    this.agent.task = this.task;
    this.screen?.setFixes?.(this.task.fixes);
  }

  async #attach(tab) {
    try {
      const isBare = this.task?.bare === true || Boolean(globalThis.document?.getElementById?.('bare')?.checked);
      if (this.task?.fixes) this.setFixes(this.task.resolveFixes && !isBare ? this.task.resolveFixes(this.task.fixes) : this.task.fixes);
      await tab.attach?.(this.task?.fixes);
    } finally {
      if (this.#ended && !this.isReplaced()) tab.detach?.();
    }
  }
  //
  // (end of #attach)

  #voice = null;

  #noted(kind, fields) {
    const { said } = this.#recording;
    this.#recording.remember(kind, fields);
    if (this.note(kind, fields) === false) return;
    this.#voice?.noted({ kind, ...fields });
    if (this.#recording.said === said) return;
    this.#controller?.said();
    this.agent.said?.(this.#recording.continued);
  }

  // ---- HTTP question delivery for asking loops
  //
  #worker = null;

  #initWorker(worker) {
    const server = worker?.server?.trim() || '';
    const model = worker?.model?.trim() || '';
    const adapter = worker?.adapter?.trim() || '';
    if (!server && !model && !adapter) return {};
    const questions = new Questions(model || this.run.model);
    if (server) questions.connect(server);
    this.#worker = { server, model: model || this.run.model, adapter, questions };
    return {
      isSplit: true,
      askWorker: this.#wrapGraphAsk((parts, signal) => this.#askList(parts, signal, this.#worker), true),
    };
  }

  async #askList(parts, signal, worker = null) {
    const curEpoch = syncPermissionEpoch(this.screen);
    const epochRevoked = parts?.capturePermissionEpoch !== undefined && this.screen && parts.capturePermissionEpoch !== curEpoch;
    if (epochRevoked || this.screen?.coverage === 'access_denied' || parts?.ir?.coverage === 'access_denied') {
      return parts?.directPlan ? { do: 'wait', blockedReason: 'nothing was done: coverage_access_denied' } : '{"do":"wait"}';
    }
    const effWorker = !worker && this.#questions?.chatUnsupported && this.#worker?.questions ? this.#worker : worker;
    const runAdapter = modelRegistry.resolveAdapterForModel?.(effWorker ? effWorker.model : this.run?.model);
    const adapterId = effWorker?.adapter || (runAdapter && runAdapter.id !== activeModel()?.id ? runAdapter.id : '');
    const build = (adapterId && modelRegistry.modelFor?.(adapterId)?.question) || question;
    const [target, model] = effWorker ? [effWorker.questions, effWorker.model] : [this.#questions, this.run.model];
    const body = build(model, parts, parts.silent ? [] : (parts.sound ?? this.#recording.said), SAMPLE_RATE);
    const text = await target.ask(body, signal, parts.patience ?? LIST_TIMEOUT_MS).catch((error) => {
      if (!effWorker && target === this.#questions && this.#worker?.questions && (error?.status === 404 || error?.status === 405 || String(error?.message ?? '').includes('404') || String(error?.message ?? '').includes('405') || String(error?.message ?? '').includes('chat_completions_unsupported'))) { this.#questions.chatUnsupported = true; return this.#askList(parts, signal, this.#worker); }
      if (error.unreachedOrigin) this.end(`The server takes no questions from this page. Start it with ${location.origin} in --allowed-origins.`);
      throw error;
    });
    if (!text) throw new Error('the server gave no answer');
    return text;
  }
  //
  // (end of #askList)

  #openTimer = null;
  #clearOpenTimer() { if (this.#openTimer !== null) { clearTimeout(this.#openTimer); this.#openTimer = null; } }

  #restart() {
    this.#duplexAudio?.stop();
    const old = this.#socket;
    [this.#socket, this.ready, this.visualTransport, this.#httpVad] = [null, false, 'still_image', null];
    this.#clearOpenTimer();
    this.#waiting = this.#recording.cut();
    if (!old || old.readyState !== WebSocket.OPEN) {
      old?.close?.();
      if (!this.#ended && this.#url) this.#connect(this.#url);
      return;
    }
    old.onmessage = ({ data }) => JSON.parse(data).type === 'session.closed' && old.close();
    old.onclose = () => this.#ended || this.#connect(this.#url);
    old.send(JSON.stringify({ type: 'session.close' }));
    setTimeout(() => old.close(), CLOSE_TIMEOUT_MS);
  }

  #replay() {
    const live = this.#waiting;
    this.#waiting = null;
    for (const pcm of this.#recording.replay(live)) this.#sendPcm(pcm);
    this.#burst = this.#socket?.bufferedAmount ?? 0;
    return this.#recording.said.length * CHUNK_MS;
  }

  end(reason) {
    if (this.#ended) return;
    [this.#ended, this.#httpVad] = [true, null];
    this.#duplexAudio?.stop();
    this.agent.stop();
    this.screen.detach?.();
    this.#controller?.stop();
    this.note('stopped', { reason });
    this.#microphone.close();
    this.#clearOpenTimer();
    const socket = this.#socket;
    if (socket?.readyState === WebSocket.OPEN) {
      socket.send(JSON.stringify({ type: 'session.close' }));
      setTimeout(() => socket.close(), CLOSE_TIMEOUT_MS);
    } else socket?.close();
    this.onEnd(reason);
  }

  #connect(url) {
    this.#url = url;
    this.#graphQuestions.connect(url);
    if (this.agent) this.agent.isSplit = Boolean(this.#worker || this.#graph?.plannerRequiresTranscript);
    if (this.#worker && !this.#worker.server) this.#worker.questions.connect(url);
    const socket = new WebSocket(url);
    this.#socket = socket;
    socket.onopen = () => socket.send(JSON.stringify(this.#loop.sessionUpdate(this.run.model, SAMPLE_RATE, this.task)));
    const refused = `${url.host} did not open a session. Is the server running?`;
    this.#clearOpenTimer();
    this.#openTimer = setTimeout(() => socket === this.#socket && !this.ready && this.end(refused), OPEN_TIMEOUT_MS);
    socket.onclose = () => {
      if (socket !== this.#socket) return;
      this.#clearOpenTimer();
      if (!this.ready && !this.#ended && this.task?.loop) void this.#tryHttpFallback(url, refused);
      else this.end(this.ready ? 'The server closed the connection.' : refused);
    };
    socket.onmessage = ({ data }) => {
      if (this.isReplaced() || socket !== this.#socket) return;
      const event = JSON.parse(data);
      if (event.type === 'session.closed' || event.type === 'session.expired') {
        this.#clearOpenTimer();
        socket.close();
        this.end(`The server closed the session${event.reason ? ` (${event.reason})` : ''}.`);
      } else if (this.ready) {
        this.#duplexAudio?.handle(event);
        this.agent.handle(event);
      } else if (event.type === 'error') {
        this.#clearOpenTimer();
        const err = errorOf(event);
        this.end(isRetryableRealtimeError(err, event) ? SERVER_BUSY : `The server refused the session: ${err.message}`);
      } else if (event.type === 'session.created') {
        this.#clearOpenTimer();
        this.#begin(event.session?.capabilities ?? {});
      }
    };
  }

  #begin(capabilities) {
    if (this.#ended) return;
    const runAdapter = modelRegistry.resolveAdapterForModel?.(this.run?.model) ?? activeModel();
    const needsDuplexTools = !this.task.loop;
    if (needsDuplexTools && !runAdapter?.capabilities?.duplexTools) {
      this.end('This model adapter does not support realtime tool calls while listening.');
      return;
    }
    const requiresVideo = Array.isArray(capabilities?.required_input_modalities) && capabilities.required_input_modalities.some((m) => m === 'video');
    const visualTransport = negotiateVisualTransport(capabilities, runAdapter?.capabilities);
    this.visualTransport = visualTransport;
    if (requiresVideo && visualTransport !== 'audio_paired_video_frames') {
      this.end('This model cannot send the live video frames required by this server.');
      return;
    }
    if (needsDuplexTools && (capabilities.tool_mode !== 'declared' || visualTransport === 'none')) {
      this.end('This model cannot take both screenshots and a click tool.');
      return;
    }
    const mods = [...(capabilities?.optional_input_modalities ?? []), ...(capabilities?.required_input_modalities ?? [])];
    const acceptsText = mods.some((m) => m === 'text') || Boolean(capabilities?.input_modes?.includes?.('append_text'));
    const noChat = capabilities?.supports_chat_completions === false
      || (capabilities?.supports_chat_completions !== true && capabilities?.supports_model_native_turn_policy === true && capabilities?.supports_text_only_turn === false && !acceptsText);
    if (noChat) {
      if (this.#worker?.server) {
        this.#questions.connect(this.#worker.server);
        this.#questions.model = this.#worker.model || this.run.model;
      } else {
        this.#questions.chatUnsupported = true;
        this.#voice?.stop();
        this.#voice = null;
      }
    }
    if (this.#wantsDuplexAudio && capabilities?.supports_model_native_turn_policy === true && capabilities?.supported_output_modalities?.some?.((m) => m === 'audio')) {
      this.#send({ type: 'session.update', session: { modalities: ['text', 'audio'], output_audio_format: 'pcm16' } });
    }
    if (this.visualTransport === 'none') this.visualTransport = 'still_image';
    this.ready = true;
    this.note('session_ready', this.run);
    this.status('Listening');
    if (typeof this.agent.setCapabilities === 'function') this.agent.setCapabilities(capabilities, runAdapter?.capabilities);
    else this.agent.handle?.({ type: 'session.created', session: { capabilities } });
    if (this.#waiting) this.agent.restarted(() => this.#replay());
    else this.agent.start?.();
  }

  async #tryHttpFallback(url, refused) {
    try {
      const modelsUrl = new URL('/v1/models', url.protocol === 'wss:' ? `https://${url.host}` : `http://${url.host}`);
      const res = await fetch(modelsUrl, { signal: AbortSignal.timeout(2500) });
      const mime = String(res.headers?.get?.('content-type') ?? '').split(';')[0].trim().toLowerCase();
      const data = res.ok && mime === 'application/json' ? (await res.json())?.data : null;
      if (this.#ended || this.ready || !Array.isArray(data)) { if (!this.ready) this.end(refused); return; }
      [this.#socket, this.#httpVad] = [null, { speaking: false, hot: 0, quiet: 0, n: 0 }];
      this.#begin({ supports_chat_completions: true, supports_image_input: true });
    } catch { if (!this.ready) this.end(refused); }
  }

  #send(event) {
    if (this.#socket?.readyState === WebSocket.OPEN) this.#socket.send(JSON.stringify(event));
  }

  #sendAudio(pcm) {
    if (this.#ended) return;
    const gated = this.#duplexAudio ? this.#duplexAudio.hears(pcm) : pcm;
    const chunk = this.#voice ? this.#voice.hears(gated) : gated;
    if (this.#waiting) this.#waiting.push(chunk);
    if (!this.ready || this.#waiting) return;
    if (this.#socket) {
      if (this.#socket.bufferedAmount <= MAX_UNSENT_BYTES) this.#burst = 0;
      if (this.#socket.bufferedAmount > MAX_UNSENT_BYTES + this.#burst) { this.end('The connection is too slow for live audio.'); return; }
    }
    this.#sendPcm(chunk);
    this.#recording.forgetOld();
  }

  #sendPcm(pcm) {
    this.#recording.add(pcm);
    if (this.#httpVad) {
      const [v, rms] = [this.#httpVad, computeRms(pcm)];
      v.n += 1;
      if (!v.speaking) {
        v.hot = rms >= SPEECH_RMS_FLOOR ? v.hot + 1 : 0;
        if (v.hot >= 3) { [v.speaking, v.quiet] = [true, 0]; const ev = { type: 'input_audio_buffer.speech_started', audio_start_ms: Math.max(0, (v.n - 5) * CHUNK_MS) }; this.#duplexAudio?.handle(ev); this.agent.handle(ev); }
      } else if ((v.quiet = rms < SPEECH_RMS_FLOOR * 0.65 ? v.quiet + 1 : 0) >= Math.ceil(silenceOf(this.task) / CHUNK_MS)) {
        [v.speaking, v.hot, v.quiet] = [false, 0, 0];
        this.agent.handle({ type: 'input_audio_buffer.speech_stopped', audio_end_ms: v.n * CHUNK_MS });
      }
      return;
    }
    const transport = this.agent?.visualTransport ?? this.visualTransport;
    const videoFrames = transport === 'audio_paired_video_frames' ? this.agent?.takeVideoFrames?.(CHUNK_MS) : null;
    this.#send({
      type: 'input_audio_buffer.append',
      audio: btoa(String.fromCharCode(...new Uint8Array(pcm))),
      ...(videoFrames?.length ? { video_frames: videoFrames } : {}),
    });
  }
}
