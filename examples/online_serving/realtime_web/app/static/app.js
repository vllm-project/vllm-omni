(() => {
  'use strict';

  const config = window.OMNI_REALTIME_CONFIG || window.FULL_DUPLEX_CONFIG || {};
  const profile = window.OmniRealtimeProfiles[config.profile || 'minicpm-native'](config);
  const callButton = document.getElementById('callButton');
  const sendTurnButton = document.getElementById('sendTurnButton');
  const pttButton = document.getElementById('pttButton');
  const muteButton = document.getElementById('muteButton');
  const cameraButton = document.getElementById('cameraButton');
  const cameraPreview = document.getElementById('cameraPreview');
  const cameraSwitchButton = document.getElementById('cameraSwitchButton');
  const cameraNotice = document.getElementById('cameraNotice');
  const promptPreset = document.getElementById('promptPreset');
  const systemPromptInput = document.getElementById('systemPrompt');
  const connectionState = document.getElementById('connectionState');
  const modelState = document.getElementById('modelState');
  const playbackState = document.getElementById('playbackState');
  const sessionTimer = document.getElementById('sessionTimer');
  const meterFill = document.getElementById('meterFill');
  const conversation = document.getElementById('conversation');
  const emptyConversation = document.getElementById('emptyConversation');
  const eventLog = document.getElementById('eventLog');
  const eventCount = document.getElementById('eventCount');
  const runtimeDetail = document.getElementById('runtimeDetail');
  const clearLogButton = document.getElementById('clearLogButton');

  const INPUT_RATE = 16000;
  const OUTPUT_RATE = 24000;
  const SEND_INTERVAL_MS = 200;
  const ECHO_GUARD_MS = 300;
  const INITIAL_PLAYBACK_BUFFER_MS = 400;
  const SESSION_CLOSE_TIMEOUT_MS = 1000;
  const SILENT_PCM_SAMPLES = 160;

  const PROMPT_PRESETS = profile.presets;
  document.title = profile.title;
  document.getElementById('pageTitle').textContent = profile.title;
  document.getElementById('profileDescription').textContent = profile.description;
  document.getElementById('policyLabel').textContent = profile.policy;
  cameraButton.hidden = !profile.camera;
  muteButton.hidden = Boolean(profile.videoOnly);
  document.getElementById('microphoneMeter').hidden = Boolean(profile.videoOnly);
  if (profile.videoOnly) document.getElementById('welcomeTitle').textContent = 'Start a camera session';
  cameraPreview.closest('.call-stage').toggleAttribute('data-camera-first', Boolean(profile.cameraPreviewLarge));
  sendTurnButton.hidden = !profile.clientCommit;
  if (profile.cameraObservations) sendTurnButton.textContent = 'Send observation';
  pttButton.hidden = !profile.pushToTalk;
  promptPreset.replaceChildren();
  for (const name of [...Object.keys(PROMPT_PRESETS), 'custom']) {
    const option = document.createElement('option');
    option.value = name;
    option.textContent = name.replaceAll('_', ' ');
    promptPreset.appendChild(option);
  }
  systemPromptInput.value = Object.values(PROMPT_PRESETS)[0];
  document.getElementById('promptControls').hidden = !profile.instructions;

  let socket = null;
  let closingSocket = null;
  let mediaStream = null;
  let captureContext = null;
  let captureNode = null;
  let playbackContext = null;
  let playbackNode = null;
  let sendTimer = null;
  let clockTimer = null;
  let startedAt = 0;
  let running = false;
  let muted = false;
  // Input samples sent this session; locates the server's open model unit.
  let inputSamplesSent = 0;
  let assistantActive = false;
  let captureRate = INPUT_RATE;
  let cameraStream = null;
  let cameraRequest = 0;
  let cameraFacing = 'user';
  let cameraTimer = null;
  let cameraPendingFrame = null;
  let cameraLastFrame = null;
  // AURA vision clock only. Other profiles leave this empty and never read it.
  let visionFollowQueue = [];
  let visionTurnLocked = false;
  const cameraInputGenerations = new Map();
  const recentCameraTurns = new Map();
  const MAX_RECENT_CAMERA_TURNS = 32;
  const responseCameraGenerations = new Map();
  let speechCameraGeneration = null;
  let userVadActive = false;
  let pendingVadInput = false;
  let ignoreVadStartUntilCleared = false;
  let suppressedPlaybackId = null;
  let pttHeld = false;
  let pttUploadedInput = false;
  const cameraCanvas = document.createElement('canvas');
  let playbackRate = OUTPUT_RATE;
  let pendingCapture = [];
  let currentResponseId = null;
  let responseHasAudio = false;
  let logCount = 0;
  let liveUserTurn = null;
  let liveAssistantTurn = null;
  let sessionCloseResolver = null;
  let responseComplete = false;
  let playbackComplete = true;
  let turnSubmitted = false;
  const pendingCommits = new Set();
  let pendingCommitsOwnBusy = false;
  let commitCounter = 0;
  let echoTimer = null;
  let sessionGeneration = 0;
  let audioChain = Promise.resolve();
  // Retain interrupted IDs until startSession() resets the session. Queued
  // events and pending audio decodes can outlive response.done, so removing
  // IDs there could resume interrupted playback. This set grows with the
  // interruptions in a call; sessionGeneration rejects old-session decodes
  // after the set is cleared for a new session.
  const interruptedResponses = new Set();
  const pendingEvents = new Set();
  let assistantTextChannel = null;
  const assistantRowByResponse = new Map();
  let lastClosedAssistantText = '';
  let lastClosedUserText = '';
  let lastClosedUserItemId = '';
  let lastClosedUserAt = 0;
  let lastClosedRole = null;
  const transcriptDoneResponses = new Set();
  let connectionReady = false;
  let turnCounter = 0;
  let starting = null;
  let stopping = null;
  let turnTimeout = null;

  function markBusy() {
    assistantActive = true;
    if (profile.halfDuplex) pendingCapture = [];
  }

  function settleCommitWithoutResponse(eventId) {
    if (!pendingCommits.delete(eventId) || pendingCommits.size !== 0) return;
    // Release this group's idle-to-busy state only once every commit has
    // settled without a response. Another pending commit may still succeed.
    if (pendingCommitsOwnBusy && !currentResponseId) {
      clearTimeout(turnTimeout);
      turnSubmitted = false;
      assistantActive = false;
      responseComplete = false;
      sendTurnButton.disabled = !profile.clientCommit;
      if (!pttHeld) setModel(profile.waiting);
    }
    pendingCommitsOwnBusy = false;
    if (responseComplete) {
      clearTimeout(turnTimeout);
      finishResponseIfReady();
    }
  }

  function armTurnTimeout() {
    clearTimeout(turnTimeout);
    turnTimeout = window.setTimeout(() => {
      failSession('Timed out waiting for the model response. Check the backend event log and restart the session.');
    }, 120000);
  }

  async function failSession(message) {
    appendLog(message, true);
    await stopSession({ terminal: false });
    setConnection('Error', 'error');
    runtimeDetail.textContent = message;
  }

  function finishResponseIfReady() {
    if (!responseComplete || !playbackComplete || pendingCommits.size || echoTimer !== null) return;
    const generation = sessionGeneration;
    echoTimer = window.setTimeout(async () => {
      echoTimer = null;
      if (!running || generation !== sessionGeneration || pendingCommits.size) return;
      if (profile.reconnectEachTurn) {
        connectionReady = false;
        const previous = socket;
        socket = null;
        if (previous) { previous.onclose = null; previous.onmessage = null; previous.close(); }
        try { await openSocket(); }
        catch (error) { await failSession(error.message); return; }
        if (!running || generation !== sessionGeneration) return;
      }
      assistantActive = false;
      responseComplete = false;
      turnSubmitted = false;
      pendingCommits.clear();
      pendingCommitsOwnBusy = false;
      currentResponseId = null;
      responseHasAudio = false;
      assistantTextChannel = null;
      if (profile.halfDuplex) pendingCapture = [];
      sendTurnButton.disabled = !profile.clientCommit;
      if (!pttHeld) setModel(profile.waiting);
    }, ECHO_GUARD_MS);
  }

  function staticAssetUrl(path) {
    const version = String(config.appVersion || '').trim();
    return version ? `${path}?v=${encodeURIComponent(version)}` : path;
  }

  if (promptPreset && systemPromptInput) {
    promptPreset.addEventListener('change', () => {
      const preset = PROMPT_PRESETS[promptPreset.value];
      if (preset !== undefined) systemPromptInput.value = preset;
    });
    systemPromptInput.addEventListener('input', () => {
      promptPreset.value = 'custom';
    });
  }

  function realtimeUrl() {
    return profile.url(config, window.location.href);
  }

  function setConnection(label, kind) {
    connectionState.textContent = label;
    connectionState.className = `status status-${kind}`;
  }

  function toolWaitLabel(name) {
    return {
      calculator: '計算機',
      get_current_datetime: '時間',
      get_city_weather: '天氣',
      convert_currency: '匯率',
      DeepSeek: 'DeepSeek',
      get_current_location: '位置',
      WebSearch: '搜尋',
      BraveSearch: '搜尋',
      duckduckgo_search: '搜尋',
      WebFetch: '網頁',
    }[name] || '工具';
  }

  function announceToolWait(name) {
    const sentence = `正在調用${toolWaitLabel(name)}，請稍等。`;
    const turn = ensureTurn('assistant');
    turn.value = sentence;
    turn.text.textContent = sentence;
    finishTranscript('assistant');
    setModel(sentence);
  }

  function setModel(label) {
    modelState.textContent = label;
  }

  function setPlayback(label) {
    playbackState.textContent = label;
  }

  function compactEvent(event) {
    const fields = [];
    const payload = event.event || event;
    const responseId = responseIdOf(event);
    if (responseId) fields.push(`response=${responseId}`);
    if (event.item_id) fields.push(`item=${event.item_id}`);
    if (event.code) fields.push(`code=${event.code}`);
    if (event.response && event.response.status) fields.push(`status=${event.response.status}`);
    if (payload.played_ms !== undefined) fields.push(`played=${payload.played_ms}ms`);
    if (payload.committed_ms !== undefined) fields.push(`committed=${payload.committed_ms}ms`);
    if (payload.history_committed !== undefined) fields.push(`history=${payload.history_committed}`);
    return fields.join(' ');
  }

  function appendLog(message, error = false) {
    const time = new Date().toLocaleTimeString([], { hour12: false });
    const line = document.createElement('span');
    if (error) line.className = 'log-error';
    line.textContent = `${time}  ${message}\n`;
    eventLog.appendChild(line);
    eventLog.scrollTop = eventLog.scrollHeight;
    logCount += 1;
    eventCount.textContent = `${logCount} ${logCount === 1 ? 'event' : 'events'}`;
  }

  function appendEventLog(event) {
    if (event.type === 'overlap.decision' && event.action === 'drop' && event.reason === 'silence_or_noise') return;
    const detail = compactEvent(event);
    appendLog(`${event.type || 'unknown'}${detail ? `  ${detail}` : ''}`, event.type === 'error');
  }

  function responseIdOf(event) {
    return event.response_id || (event.response && event.response.id) || null;
  }

  function isSilenceOrNoiseListen(event) {
    if (!event) return false;
    if (event.reason === 'silence_or_noise') return true;
    const metadata = event.response && event.response.metadata;
    if (metadata && metadata.reason === 'silence_or_noise') return true;
    const details = event.details;
    return Boolean(details && details.reason === 'silence_or_noise');
  }

  let videoHighlightBoxes = [];

  function drawVideoHighlights(boxes) {
    videoHighlightBoxes = Array.isArray(boxes) ? boxes : [];
    const layer = document.getElementById('highlightLayer');
    if (!layer) return;
    layer.replaceChildren();
    if (!videoHighlightBoxes.length || cameraPreview.style.display === 'none') return;
    if (typeof cameraPreview.getBoundingClientRect !== 'function') return;
    const display = cameraPreview.getBoundingClientRect();
    if (display.width < 1 || display.height < 1) return;
    const frameW = cameraPreview.videoWidth || display.width;
    const frameH = cameraPreview.videoHeight || display.height;
    const scaleToFit = window.getComputedStyle(cameraPreview).objectFit === 'cover' ? Math.max : Math.min;
    const scale = scaleToFit(display.width / frameW, display.height / frameH);
    const drawnW = frameW * scale;
    const drawnH = frameH * scale;
    const drawnLeft = (display.width - drawnW) / 2;
    const drawnTop = (display.height - drawnH) / 2;
    const layerRect = typeof layer.getBoundingClientRect === 'function' ? layer.getBoundingClientRect() : display;
    const originX = display.left - layerRect.left;
    const originY = display.top - layerRect.top;
    const clipL = originX;
    const clipT = originY;
    const clipR = originX + display.width;
    const clipB = originY + display.height;
    for (const box of videoHighlightBoxes) {
      let left = originX + drawnLeft + drawnW * box[0] / 1000;
      let top = originY + drawnTop + drawnH * box[1] / 1000;
      let width = drawnW * (box[2] - box[0]) / 1000;
      let height = drawnH * (box[3] - box[1]) / 1000;
      if (left < clipL) { width -= clipL - left; left = clipL; }
      if (top < clipT) { height -= clipT - top; top = clipT; }
      if (left + width > clipR) width = clipR - left;
      if (top + height > clipB) height = clipB - top;
      if (width < 1 || height < 1) continue;
      const el = document.createElement('div');
      el.className = 'highlight-box';
      el.style.left = `${left}px`;
      el.style.top = `${top}px`;
      el.style.width = `${width}px`;
      el.style.height = `${height}px`;
      layer.appendChild(el);
    }
  }

  function showTurnText(turn, role) {
    if (role === 'assistant' && typeof profile.presentAssistantText === 'function') {
      const presented = profile.presentAssistantText(turn.value);
      turn.text.textContent = presented.displayText;
      turn.row.hidden = presented.displayText.length === 0;
      const responseId = turn.responseId?.replace(/^item_/, '');
      if (responseCameraGenerations.get(responseId) === cameraRequest) {
        drawVideoHighlights(presented.boxes);
      }
      return;
    }
    turn.text.textContent = turn.value;
    turn.row.hidden = false;
  }

  if (typeof profile.presentAssistantText === 'function') {
    const redrawHighlights = () => drawVideoHighlights(videoHighlightBoxes);
    new ResizeObserver(redrawHighlights).observe(cameraPreview);
    cameraPreview.addEventListener('resize', redrawHighlights);
  }

  function ensureTurn(role) {
    const existing = role === 'user' ? liveUserTurn : liveAssistantTurn;
    if (existing) return existing;
    if (emptyConversation) emptyConversation.remove();
    const row = document.createElement('div');
    row.className = `turn turn-${role} turn-live`;
    const label = document.createElement('div');
    label.className = 'turn-role';
    label.textContent = role === 'user' ? 'You' : 'Assistant';
    const text = document.createElement('div');
    text.className = 'turn-text';
    row.append(label, text);
    conversation.appendChild(row);
    conversation.scrollTop = conversation.scrollHeight;
    const turn = { row, text, value: '' };
    if (role === 'user') liveUserTurn = turn;
    else liveAssistantTurn = turn;
    return turn;
  }

  function addTranscript(role, delta, responseId) {
    if (!delta) return;
    const turn = ensureTurn(role);
    if (role === 'assistant') turn.responseId = responseId;
    // Deltas are incremental, including a longer one that starts with the
    // previous delta ("哈" then "哈哈"). Cumulative text arrives as text-final.
    turn.value += delta;
    showTurnText(turn, role);
    conversation.scrollTop = conversation.scrollHeight;
  }

  function rememberClosedTranscript(role, value, itemId = '') {
    const text = String(value || '').trim();
    if (!text) return;
    if (role === 'assistant') lastClosedAssistantText = text;
    if (role === 'user') {
      lastClosedUserText = text;
      lastClosedUserItemId = itemId || '';
      lastClosedUserAt = Date.now();
    }
    lastClosedRole = role;
  }

  function finishTranscript(role, finalText = '', itemId = '') {
    const turn = role === 'user' ? liveUserTurn : liveAssistantTurn;
    if (!turn && !finalText) return;
    const current = turn || ensureTurn(role);
    if (finalText) {
      current.value = finalText;
    }
    showTurnText(current, role);
    rememberClosedTranscript(role, current.value, itemId);
    current.row.classList.remove('turn-live');
    if (role === 'user') liveUserTurn = null;
    else liveAssistantTurn = null;
  }

  function int16ToBase64(pcm) {
    return window.OmniRealtimeProfiles.bytesToBase64(new Uint8Array(pcm.buffer, pcm.byteOffset, pcm.byteLength));
  }

  function base64ToBytes(encoded) {
    const binary = atob(encoded);
    const bytes = new Uint8Array(binary.length);
    for (let index = 0; index < binary.length; index += 1) bytes[index] = binary.charCodeAt(index);
    return bytes;
  }

  function resampleInt16(input, sourceRate, targetRate) {
    if (sourceRate === targetRate) return input;
    const ratio = sourceRate / targetRate;
    const output = new Int16Array(Math.floor(input.length / ratio));
    for (let index = 0; index < output.length; index += 1) {
      const start = Math.floor(index * ratio);
      const end = Math.max(start + 1, Math.min(input.length, Math.floor((index + 1) * ratio)));
      let sum = 0;
      for (let source = start; source < end; source += 1) sum += input[source];
      output[index] = sum / (end - start);
    }
    return output;
  }

  async function decodeAudioDelta(event) {
    const encoded = event.delta || (event.response && event.response.audio);
    if (!encoded) return null;
    const bytes = base64ToBytes(encoded);
    const format = String(event.format || event.audio_format || 'pcm16').toLowerCase();
    const sourceRate = Number(event.sample_rate_hz || event.sample_rate || OUTPUT_RATE);
    if (format.includes('f32')) {
      const floats = new Float32Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 4));
      const pcm = new Int16Array(floats.length);
      for (let index = 0; index < floats.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, floats[index]));
        pcm[index] = sample < 0 ? sample * 32768 : sample * 32767;
      }
      return { pcm, sourceRate };
    }
    if (format.includes('wav')) {
      const decoded = await playbackContext.decodeAudioData(bytes.buffer.slice(0));
      const channel = decoded.getChannelData(0);
      const pcm = new Int16Array(channel.length);
      for (let index = 0; index < channel.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, channel[index]));
        pcm[index] = sample < 0 ? sample * 32768 : sample * 32767;
      }
      return { pcm, sourceRate: decoded.sampleRate };
    }
    return {
      pcm: new Int16Array(bytes.buffer, bytes.byteOffset, Math.floor(bytes.byteLength / 2)),
      sourceRate,
    };
  }

  function updateMeter(pcm) {
    let peak = 0;
    for (let index = 0; index < pcm.length; index += 8) peak = Math.max(peak, Math.abs(pcm[index]));
    meterFill.style.width = `${Math.min(100, (peak / 32768) * 150).toFixed(0)}%`;
  }

  function microphoneUploadEnabled() {
    if (!running || !connectionReady || muted) return false;
    if (profile.pushToTalk) return pttHeld;
    return !profile.halfDuplex || !assistantActive;
  }

  function queueVisionFrame(frame) {
    visionFollowQueue.push(frame);
    if (visionFollowQueue.length > 2) visionFollowQueue.shift();
  }

  function rememberCameraGeneration(history, id, generation) {
    history.set(id, generation);
    if (history.size > MAX_RECENT_CAMERA_TURNS) history.delete(history.keys().next().value);
  }

  function trackAuraCameraResponse(event, responseId) {
    const inputId = event.event?.realtime_event_id ?? event.event?.input_event_id;
    if (event.type === 'input_audio_buffer.committed' && cameraInputGenerations.has(inputId)) {
      const generation = cameraInputGenerations.get(inputId);
      cameraInputGenerations.delete(inputId);
      const { turn_id: turnId, no_response: noResponse, overlap_deferred: deferred } = event.event;
      if (noResponse || deferred || !Number.isInteger(turnId)) return;
      const previous = recentCameraTurns.get(turnId);
      const sameCamera = previous === undefined || previous === generation;
      rememberCameraGeneration(recentCameraTurns, turnId, sameCamera ? generation : null);
      return;
    }
    if (event.type === 'error') {
      cameraInputGenerations.delete(event.error?.event_id);
      return;
    }
    const turnId = event.metadata?.vllm_omni?.model_turn_id;
    if (responseId && recentCameraTurns.has(turnId) && !responseCameraGenerations.has(responseId)) {
      responseCameraGenerations.set(responseId, recentCameraTurns.get(turnId));
      const turn = assistantRowByResponse.get(responseId);
      if (turn) showTurnText(turn, 'assistant');
    }
  }

  function commitVisionFollow() {
    // Two frames still gate the turn (client commit). Both frames are one clip;
    // the server packs them as a single <|video_pad|>, same as Native.
    const frames = visionFollowQueue.slice();
    visionFollowQueue = [];
    if (!frames.length || !socket || socket.readyState !== WebSocket.OPEN) return;
    const event = profile.visionFollowAppend
      ? profile.visionFollowAppend(frames)
      : profile.append(int16ToBase64(new Int16Array(SILENT_PCM_SAMPLES)), frames, { isSpeech: false });
    socket.send(JSON.stringify(event));
    sendCommitMessages({ visionFollow: true });
  }

  function releaseVisionTurn(responseId) {
    if (!profile.visionFollowWhileSpeaking || !visionTurnLocked) return;
    if (responseId && currentResponseId && responseId !== currentResponseId) return;
    visionTurnLocked = false;
  }

  function suppressLocalPlayback() {
    // Hold-to-talk cuts the speaker only. The in-flight response stays on the server.
    if (currentResponseId) suppressedPlaybackId = currentResponseId;
    if (playbackNode) playbackNode.port.postMessage({ type: 'clear' });
    playbackComplete = true;
    responseHasAudio = false;
    setPlayback('Idle');
  }

  function playbackSuppressed(responseId) {
    return Boolean(suppressedPlaybackId) && responseId === suppressedPlaybackId;
  }

  function flushCapture() {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;

    if (profile.videoOnly) {
      if (cameraPendingFrame) submitObservation(cameraPendingFrame);
      return;
    }

    // AURA: capture stays 2 fps, but a turn opens only every 2 frames, and
    // not until the previous response's text is done (or it listened).
    // Playback still running is not the lock. PTT speech is not batched here.
    if (profile.pushToTalk && profile.visionFollowWhileSpeaking && !pttHeld) {
      if (cameraPendingFrame) {
        queueVisionFrame(cameraPendingFrame);
        cameraPendingFrame = null;
      }
      if (!visionTurnLocked && visionFollowQueue.length >= 2) commitVisionFollow();
      return;
    }

    if (profile.pushToTalk && !pttHeld) {
      pendingCapture = [];
      if (profile.cameraObservations && cameraPendingFrame) submitObservation(cameraPendingFrame);
      return;
    }

    // VAD idle watch: video-only commits, never mic silence + JPEG (that was
    // dropped as echo). Locked while the user is speaking, a reply is in
    // flight, or that reply still has audio in the worklet.
    if (!profile.pushToTalk && profile.visionFollowWhileSpeaking) {
      const idleWatch = !userVadActive && !visionTurnLocked && playbackComplete;
      if (idleWatch && cameraPendingFrame) {
        queueVisionFrame(cameraPendingFrame);
        cameraPendingFrame = null;
      }
      if (idleWatch && visionFollowQueue.length >= 2) commitVisionFollow();
    }

    // MiniCPM VISION units advance on fresh camera frames even with a muted mic.
    // Never reuse a sticky frame at the faster audio flush cadence.
    if (profile.videoOnlyMessages && muted) {
      pendingCapture = [];
      if (running && connectionReady && cameraPendingFrame) {
        for (const event of profile.videoOnlyMessages(cameraPendingFrame)) {
          socket.send(JSON.stringify(event));
        }
        cameraPendingFrame = null;
      }
      return;
    }

    if (pendingCapture.length === 0) return;
    const mutedTurn = running && muted && (profile.silenceWhenMuted || userVadActive);
    if (!microphoneUploadEnabled() && !mutedTurn) {
      pendingCapture = [];
      return;
    }
    if (profile.requireVideoFrames && !(cameraPendingFrame || cameraLastFrame)) {
      pendingCapture = [];
      return;
    }
    sendCapturedAudio();
  }

  function sendCapturedAudio({ padToUnit = false } = {}) {
    const length = pendingCapture.reduce((total, chunk) => total + chunk.length, 0);
    const merged = new Int16Array(length);
    let offset = 0;
    for (const chunk of pendingCapture) {
      merged.set(chunk, offset);
      offset += chunk.length;
    }
    pendingCapture = [];
    let pcm = length ? resampleInt16(merged, captureRate, profile.inputSampleRate || INPUT_RATE) : merged;
    if (padToUnit && profile.inputUnitSamples) {
      const unit = profile.inputUnitSamples;
      const padded = new Int16Array(pcm.length + ((unit - ((inputSamplesSent + pcm.length) % unit)) % unit));
      padded.set(pcm);
      pcm = padded;
    }
    if (!pcm.length) return;
    inputSamplesSent += pcm.length;
    if (profile.appendMessages) {
      for (const event of profile.appendMessages(pcm)) socket.send(JSON.stringify(event));
      return;
    }
    const frame = cameraPendingFrame || (profile.stickyCamera ? cameraLastFrame : null);
    cameraPendingFrame = null;
    const appendEvent = profile.pushToTalk
      ? profile.append(int16ToBase64(pcm), frame, { isSpeech: true })
      : profile.append(int16ToBase64(pcm), frame);
    if (profile.pushToTalk) {
      pttUploadedInput = true;
      if (profile.visionFollowWhileSpeaking && appendEvent.video_frames?.length) {
        speechCameraGeneration = cameraRequest;
      }
    } else if (appendEvent.is_speech !== false && appendEvent.audio) {
      pendingVadInput = true;
      // VAD commits on the server and echoes the last audio append ID.
      if (profile.visionFollowWhileSpeaking && appendEvent.video_frames?.length) {
        appendEvent.event_id = `web-audio-${++commitCounter}`;
        rememberCameraGeneration(cameraInputGenerations, appendEvent.event_id, cameraRequest);
      }
    }
    socket.send(JSON.stringify(appendEvent));
  }

  function submitObservation(frame) {
    if (!frame || !running || !connectionReady || turnSubmitted || assistantActive) return;
    socket.send(JSON.stringify(profile.append(null, frame)));
    cameraPendingFrame = null;
    submitTurn();
  }

  function assignCommitEventId(event) {
    if (!event || event.type !== 'input_audio_buffer.commit') return event;
    if (typeof event.event_id !== 'string' || !event.event_id) {
      event.event_id = `web-commit-${++commitCounter}`;
    }
    return event;
  }

  function sendCommitMessages(opts) {
    if (!socket || socket.readyState !== WebSocket.OPEN) return;
    for (const event of profile.commitMessages(opts)) {
      assignCommitEventId(event);
      if (profile.visionFollowWhileSpeaking && event.type === 'input_audio_buffer.commit') {
        const generation = opts?.visionFollow ? cameraRequest : speechCameraGeneration;
        rememberCameraGeneration(cameraInputGenerations, event.event_id, generation);
      }
      socket.send(JSON.stringify(event));
    }
  }

  function submitTurn() {
    for (const event of profile.commitMessages()) {
      assignCommitEventId(event);
      if (event.type === 'input_audio_buffer.commit') {
        pendingCommits.add(event.event_id);
        if (!assistantActive && !turnSubmitted) pendingCommitsOwnBusy = true;
      }
      socket.send(JSON.stringify(event));
    }
    turnSubmitted = true;
    // A new hold can be rejected while the previous reply is still playing.
    // Its terminal state belongs to that reply until a new response begins.
    if (!currentResponseId) responseComplete = false;
    markBusy();
    armTurnTimeout();
    sendTurnButton.disabled = true;
    setModel('Thinking');
    appendLog('turn submitted');
  }

  function setPttHeld(held) {
    if (!profile.pushToTalk || !running || pttHeld === held) return;
    if (held) {
      pttHeld = true;
      if (profile.visionFollowWhileSpeaking) updateCameraSwitchButton();
      pttUploadedInput = false;
      speechCameraGeneration = null;
      if (!profile.cameraObservations) suppressLocalPlayback();
      pttButton.classList.toggle('is-active', true);
      setModel('Talking');
      appendLog('PTT down');
      return;
    }
    // Flush remaining speech while still held, then commit.
    flushCapture();
    const committed = pttUploadedInput && socket && socket.readyState === WebSocket.OPEN;
    if (committed) {
      if (profile.cameraObservations) submitTurn();
      else sendCommitMessages();
    }
    // Lock vision before clearing pttHeld. Stage0/1 are max_num_seqs=1: a
    // vision-follow commit in the gap before response.begin aborts the speech
    // turn (server sees a new ephemeral and kills the prior ASR request).
    if (committed && profile.visionFollowWhileSpeaking) {
      visionTurnLocked = true;
      visionFollowQueue = [];
    }
    pttHeld = false;
    if (profile.visionFollowWhileSpeaking) updateCameraSwitchButton();
    pttButton.classList.toggle('is-active', false);
    setModel(profile.waiting);
    appendLog(committed ? 'PTT up · commit' : 'PTT up · no input');
  }

  function beginAssistant(responseId) {
    pendingCommits.clear();
    pendingCommitsOwnBusy = false;
    currentResponseId = responseId || currentResponseId;
    responseHasAudio = false;
    assistantActive = true;
    responseComplete = false;
    playbackComplete = true;
    if (profile.halfDuplex) pendingCapture = [];
    setModel(profile.halfDuplex ? 'Thinking' : 'Speaking');
  }

  function feedPlayback(decoded, responseId) {
    if (playbackSuppressed(responseId || currentResponseId)) return;
    if (!decoded || !decoded.pcm || decoded.pcm.length === 0 || !playbackNode) return;
    const pcm = resampleInt16(decoded.pcm, decoded.sourceRate, playbackRate);
    responseHasAudio = true;
    playbackComplete = false;
    assistantActive = true;
    setPlayback('Buffering');
    playbackNode.port.postMessage({
      type: 'audio',
      pcm,
      responseId: responseId || currentResponseId,
      initialBufferMs: INITIAL_PLAYBACK_BUFFER_MS,
      playbackSpeed: profile.playbackSpeed || 1,
      holdUntilSecondChunk: profile.holdPlaybackUntilSecondChunk === true,
    }, [pcm.buffer]);
  }

  function requestPlaybackDrain(responseId) {
    if (!responseHasAudio) { playbackComplete = true; finishResponseIfReady(); return; }
    if (!playbackNode) return;
    playbackNode.port.postMessage({ type: 'drain', responseId: responseId || currentResponseId });
  }

  function sendPlaybackAck(responseId, playedMs) {
    if (!responseId || !socket || socket.readyState !== WebSocket.OPEN || playedMs <= 0) {
      if (!responseId && playedMs > 0) appendLog('playback ack skipped: missing response id', true);
      return;
    }
    const ack = profile.ack(responseId, playedMs);
    if (ack) socket.send(JSON.stringify(ack));
  }

  function playbackDrained(message) {
    const responseId = message.responseId || currentResponseId;
    if (profile.playbackAck) sendPlaybackAck(responseId, Number(message.playedMs) || 0);
    // Generation may advance before the previous response finishes playing.
    // ACK that response's own cursor without completing the newer UI turn.
    if (currentResponseId && responseId !== currentResponseId) return;
    setPlayback('Idle');
    playbackComplete = true;
    if (message.underrunMs > 0) appendLog(`playback underrun ${message.underrunMs} ms`);
    if (!profile.halfDuplex && !profile.waitForResponseDone) responseComplete = true;
    finishResponseIfReady();
  }

  async function handleAudioEvent(action) {
    const responseId = action.responseId || currentResponseId || `turn-${turnCounter}`;
    if (playbackSuppressed(responseId)) return;
    markBusy();
    currentResponseId = responseId;
    setModel('Speaking');
    const generation = sessionGeneration;
    const decoded = await decodeAudioDelta(action.event);
    if (
      generation === sessionGeneration
      && !interruptedResponses.has(responseId)
      && !playbackSuppressed(responseId)
    ) feedPlayback(decoded, responseId);
  }

  function handleTranscriptEvent(action) {
    const text = typeof action.text === 'string' ? action.text.trim() : '';
    if (
      action.role === 'user'
      && text
      && !liveUserTurn
      && lastClosedRole === 'user'
      && text === lastClosedUserText
      && action.itemId
      && action.itemId === lastClosedUserItemId
      && Date.now() - lastClosedUserAt < 3000
    ) {
      // Commit and ASR complete the same item twice. A new item with the same
      // words is a second utterance and keeps its own bubble.
      return;
    }
    if (action.role === 'assistant') {
      // Qwen may emit both text and audio-transcript representations.
      // Display one channel per response instead of duplicating the answer.
      // A channel chosen before any visible text must not hide the real reply.
      const visible = liveAssistantTurn && liveAssistantTurn.value;
      if (profile.deduplicateTranscript && assistantTextChannel && action.channel !== assistantTextChannel && visible) return;
      if (text) assistantTextChannel = action.channel || assistantTextChannel;
    }
    const responseId = action.responseId || null;
    if (action.kind === 'text-final' && action.role === 'assistant' && responseId) {
      transcriptDoneResponses.add(responseId);
    }
    if (action.role === 'assistant' && action.newTranscript) finishTranscript('assistant');
    const transcriptId = action.transcriptId || responseId;
    const existing = transcriptId && action.role === 'assistant' ? assistantRowByResponse.get(transcriptId) : null;
    if (existing) {
      if (action.kind === 'text') {
        if (!action.text) return;
        existing.value += action.text;
      } else if (action.text) {
        existing.value = action.text;
      }
      showTurnText(existing, 'assistant');
      liveAssistantTurn = existing;
      return;
    }
    if (
      action.role === 'assistant'
      && !action.newTranscript
      && !liveAssistantTurn
      && action.text
      && action.text === lastClosedAssistantText
    ) {
      // response.done already closed this sentence. A later full transcript,
      // including one stamped with a newer vision-follow response id, must
      // not open a second bubble with the same words.
      return;
    }
    if (action.kind === 'text') {
      addTranscript(action.role, action.text, responseId);
      if (action.role === 'assistant' && transcriptId && liveAssistantTurn) {
        assistantRowByResponse.set(transcriptId, liveAssistantTurn);
      }
      return;
    }
    if (profile.deduplicateTranscript && action.role === 'assistant') {
      if (action.text) {
        const turn = ensureTurn('assistant');
        turn.responseId = responseId;
        turn.value = action.text;
        showTurnText(turn, 'assistant');
        if (transcriptId) assistantRowByResponse.set(transcriptId, turn);
      }
    } else finishTranscript(action.role, action.text, action.itemId);
  }

  async function handleEvent(event, action = profile.mapEvent(event)) {
    appendEventLog(event);
    const responseId = action.responseId || responseIdOf(event);
    if (responseId && interruptedResponses.has(responseId) && action.kind !== 'interrupt') return;
    if (profile.visionFollowWhileSpeaking) trackAuraCameraResponse(event, responseId);
    switch (action.kind) {
      case 'connected':
        setConnection('Connected', 'online');
        if (!assistantActive) setModel(profile.waiting);
        break;
      case 'interrupt': {
        if (action.userSpeech) {
          if (ignoreVadStartUntilCleared || (profile.requireVideoFrames && !cameraStream)) break;
          userVadActive = true;
          visionFollowQueue = [];
        }
        if (responseId) interruptedResponses.add(responseId);
        // A late cancellation belongs to its own response, not the newer one
        // currently playing. Speech-start events interrupt the local playback.
        if (responseId && responseId !== currentResponseId) break;
        if (!responseComplete && (currentResponseId || assistantActive)) releaseVisionTurn(currentResponseId);
        if (currentResponseId) interruptedResponses.add(currentResponseId);
        sessionGeneration += 1;
        audioChain = Promise.resolve();
        // Move queued events off the interrupted decode, preserving any newer
        // response already received. Its chunks must not be lost with the old one.
        const queued = [...pendingEvents];
        pendingEvents.clear();
        for (const pending of queued) enqueueEvent(pending.event, pending.action, pending.source);
        clearTimeout(echoTimer);
        echoTimer = null;
        // Local playback completes immediately on interruption, including
        // when the server already completed generation.
        clearTimeout(turnTimeout);
        if (playbackNode) playbackNode.port.postMessage({ type: 'clear' });
        responseComplete = true;
        playbackComplete = true;
        responseHasAudio = false;
        assistantActive = false;
        currentResponseId = null;
        assistantTextChannel = null;
        finishTranscript('assistant');
        setPlayback('Idle');
        setModel(profile.waiting);
        break;
      }
      case 'vadIdle':
        userVadActive = false;
        pendingVadInput = false;
        if (event.type === 'input_audio_buffer.cleared') ignoreVadStartUntilCleared = false;
        break;
      case 'listen':
        // Mic-silence listen is not the end of the tool wait. Unlocking here
        // lets idle camera frames commit and cancel the follow-up.
        if (isSilenceOrNoiseListen(event) && visionTurnLocked) break;
        assistantActive = false;
        releaseVisionTurn(responseId);
        setModel(profile.waiting);
        break;
      case 'begin':
        // Speech-start owns userVadActive. A vision-follow commit also maps
        // committed→begin; clearing the flag here reopened idle camera commits
        // in the middle of an utterance and flushed VAD PCM as 1s turns.
        if (profile.halfDuplex) armTurnTimeout();
        if (echoTimer !== null) { clearTimeout(echoTimer); echoTimer = null; }
        beginAssistant(responseId);
        if (profile.visionFollowWhileSpeaking) visionTurnLocked = true;
        break;
      case 'audio':
        if (action.event && action.event.text) {
          const shown = responseId && assistantRowByResponse.get(responseId);
          const completedEcho = shown
            && transcriptDoneResponses.has(responseId)
            && action.event.text === shown.value;
          // Audio deltas can carry the transcript already closed by
          // output_audio_transcript.done. That copy is not a new delta.
          if (!completedEcho) {
            handleTranscriptEvent({
              kind: 'text',
              role: 'assistant',
              channel: 'audio',
              text: action.event.text,
              responseId,
            });
          }
        }
        if (action.event && (action.event.delta || action.event.audio)) await handleAudioEvent(action);
        break;
      case 'drain':
        requestPlaybackDrain(responseId);
        break;
      case 'text': case 'text-final':
        handleTranscriptEvent(action);
        if (action.kind === 'text-final' && action.role === 'assistant') releaseVisionTurn(responseId);
        break;
      case 'done':
        if (!currentResponseId) {
          pendingCommits.clear();
          pendingCommitsOwnBusy = false;
        }
        if (!pendingCommits.size) clearTimeout(turnTimeout);
        responseComplete = true;
        finishTranscript('assistant');
        responseCameraGenerations.delete(responseId);
        // Hold vision-follow until the tool follow-up answers, or a camera
        // commit can preempt it. Say so out loud: this turn has no speech of its own.
        if (action.toolCall) announceToolWait(action.toolCall);
        else releaseVisionTurn(responseId);
        requestPlaybackDrain(responseId);
        finishResponseIfReady();
        break;
      case 'backpressure':
        armTurnTimeout();
        markBusy();
        setModel('Thinking / Speaking');
        runtimeDetail.textContent = action.message;
        break;
      case 'ack':
        runtimeDetail.textContent = `Playback committed ${action.committedMs} ms`;
        break;
      case 'closed':
        if (sessionCloseResolver) sessionCloseResolver();
        sessionCloseResolver = null;
        break;
      case 'commit-settled':
        settleCommitWithoutResponse(action.eventId);
        break;
      case 'error':
        if (action.fatal) { await failSession(action.message); break; }
        settleCommitWithoutResponse(event.error?.event_id);
        // A rejected frame or a refused update costs one operation, not the
        // call: report it and keep listening.
        appendLog(action.message, true);
        runtimeDetail.textContent = action.message;
        break;
      default: break;
    }
  }

  async function openPlayback(signal) {
    playbackContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: OUTPUT_RATE });
    playbackRate = playbackContext.sampleRate;
    await playbackContext.audioWorklet.addModule(staticAssetUrl('static/playback_worklet.js'));
    signal.throwIfAborted();
    playbackNode = new AudioWorkletNode(playbackContext, 'fullduplex-pcm-playback');
    const currentPlaybackNode = playbackNode;
    playbackNode.port.onmessage = (message) => {
      if (playbackNode !== currentPlaybackNode) return;
      if (message.data.type === 'playback-started') setPlayback('Playing');
      else if (message.data.type === 'playback-stopped') {
        // The old response may report after the next one has started. ACK its
        // own cursor without changing the current response's UI state.
        if (profile.playbackAck) sendPlaybackAck(message.data.responseId, Number(message.data.playedMs) || 0);
      }
      else if (message.data.type === 'playback-drained') playbackDrained(message.data);
      else if (message.data.type === 'playback-underrun') {
        runtimeDetail.textContent = `Playback underrun ${message.data.underrunMs || 0} ms`;
      }
    };
    playbackNode.connect(playbackContext.destination);
    await playbackContext.resume();
  }

  async function openCapture(signal) {
    const stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: true,
        noiseSuppression: true,
        autoGainControl: true,
        sampleRate: { ideal: profile.inputSampleRate || INPUT_RATE },
      },
    });
    if (signal.aborted) {
      for (const track of stream.getTracks()) track.stop();
      signal.throwIfAborted();
    }
    mediaStream = stream;
    try {
      captureContext = new (window.AudioContext || window.webkitAudioContext)({ sampleRate: profile.inputSampleRate || INPUT_RATE });
    } catch (_error) {
      captureContext = new (window.AudioContext || window.webkitAudioContext)();
    }
    captureRate = captureContext.sampleRate;
    await captureContext.audioWorklet.addModule(staticAssetUrl('static/pcm_worklet.js'));
    signal.throwIfAborted();
    const source = captureContext.createMediaStreamSource(mediaStream);
    captureNode = new AudioWorkletNode(captureContext, 'fullduplex-pcm-capture');
    captureNode.port.onmessage = (message) => {
      const pcm = new Int16Array(message.data);
      updateMeter(pcm);
      if (profile.requireVideoFrames && !(cameraPendingFrame || cameraLastFrame)) {
        return;
      }
      if (microphoneUploadEnabled()) pendingCapture.push(pcm);
      else if (running && muted && (profile.silenceWhenMuted || userVadActive)) {
        pendingCapture.push(new Int16Array(pcm.length));
      }
    };
    const silentSink = captureContext.createGain();
    silentSink.gain.value = 0;
    source.connect(captureNode);
    captureNode.connect(silentSink).connect(captureContext.destination);
    await captureContext.resume();
  }

  function enqueueEvent(event, action, source) {
    const pending = { event, action, source };
    pendingEvents.add(pending);
    const generation = sessionGeneration;
    audioChain = audioChain.then(() => {
      if (!pendingEvents.delete(pending)) return;
      if (socket === source || action.kind === 'closed') return handleEvent(event, action);
    }).catch((error) => {
      if (generation === sessionGeneration) return failSession(`Server event failed: ${error.message}`);
    });
  }

  function openSocket(signal) {
    signal?.throwIfAborted();
    return new Promise((resolve, reject) => {
      const url = realtimeUrl();
      const current = new WebSocket(url);
      socket = current;
      connectionReady = false;
      turnCounter += 1;
      let settled = false;
      const timer = window.setTimeout(() => {
        if (settled) return;
        current.onclose = null;
        current.close();
        rejectOnce(`Session handshake timed out. ${profile.connectionHint}`);
      }, 15000);
      const finishHandshake = () => {
        settled = true;
        clearTimeout(timer);
        signal?.removeEventListener('abort', abortHandshake);
      };
      const abortHandshake = () => {
        finishHandshake();
        reject(signal.reason);
      };
      const rejectOnce = (message) => {
        if (settled) return;
        finishHandshake();
        reject(new Error(message));
      };
      signal?.addEventListener('abort', abortHandshake, { once: true });
      current.onopen = () => {
        if (socket !== current) return;
        const instructions = systemPromptInput.value.trim();
        for (const event of profile.initialMessages(config, instructions)) current.send(JSON.stringify(event));
        appendLog(`websocket open  ${url}`);
      };
      current.onmessage = (message) => {
        if (typeof message.data !== 'string' || (socket !== current && closingSocket !== current)) return;
        let event;
        try { event = JSON.parse(message.data); }
        catch (error) {
          if (socket !== current) return;
          const detail = `Invalid server event: ${error.message}`;
          if (!settled) rejectOnce(detail);
          else void failSession(detail);
          return;
        }
        // Shutdown has detached the active socket. Only its close acknowledgement
        // may pass, directly: the event queue can itself be awaiting cleanup.
        if (closingSocket === current) {
          if (event?.type === 'session.closed' && sessionCloseResolver) sessionCloseResolver();
          return;
        }
        const action = profile.mapEvent(event);
        if (action.kind === 'error' && !settled) {
          rejectOnce(action.message);
          return;
        }
        if (event.type === profile.readyEvent && !settled) {
          finishHandshake();
          connectionReady = true;
          runtimeDetail.textContent = `${captureRate} Hz capture / ${playbackRate} Hz playback`;
          resolve();
        }
        // Stop the speaker immediately, even while an old WAV is decoding.
        // Ordinary completion still waits for its preceding audio chunks.
        if (action.kind === 'interrupt') {
          void handleEvent(event, action);
          return;
        }
        enqueueEvent(event, action, current);
      };
      current.onerror = () => rejectOnce(`WebSocket connection failed. ${profile.connectionHint}`);
      current.onclose = (event) => {
        clearTimeout(timer);
        connectionReady = false;
        appendLog(`websocket closed  code=${event.code}`);
        if (!settled) rejectOnce(`Connection closed before session ready. ${profile.connectionHint}`);
        else if (running && socket === current) failSession(`Backend disconnected (${event.code}). ${profile.connectionHint}`);
      };
    });
  }

  function formatElapsed(seconds) {
    const minutes = Math.floor(seconds / 60);
    return `${String(minutes).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}`;
  }

  function startClock() {
    startedAt = Date.now();
    clockTimer = window.setInterval(() => {
      sessionTimer.textContent = formatElapsed(Math.floor((Date.now() - startedAt) / 1000));
    }, 1000);
  }

  async function startSession() {
    if (running || starting || stopping) return;
    const attempt = new AbortController();
    const { signal } = attempt;
    starting = attempt;
    callButton.disabled = true;
    setConnection('Connecting', 'connecting');
    runtimeDetail.textContent = profile.videoOnly ? 'Connecting to the server' : 'Requesting microphone access';
    try {
      sessionGeneration += 1;
      audioChain = Promise.resolve();
      interruptedResponses.clear();
      pendingEvents.clear();
      await openPlayback(signal);
      signal.throwIfAborted();
      if (profile.autoCamera) {
        runtimeDetail.textContent = 'Requesting camera access';
        await startCamera();
        signal.throwIfAborted();
        if (profile.requireVideoFrames && !cameraLastFrame && !cameraPendingFrame) {
          throw new Error('This profile needs a camera frame before audio can be sent.');
        }
      }
      if (!profile.videoOnly) await openCapture(signal);
      await openSocket(signal);
      signal.throwIfAborted();
      running = true;
      muted = false;
      inputSamplesSent = 0;
      pttHeld = false;
      assistantActive = false;
      visionFollowQueue = [];
      visionTurnLocked = false;
      userVadActive = false;
      pendingVadInput = false;
      ignoreVadStartUntilCleared = false;
      suppressedPlaybackId = null;
      sendTimer = window.setInterval(flushCapture, profile.sendIntervalMs || SEND_INTERVAL_MS);
      startClock();
      callButton.textContent = 'End session';
      callButton.classList.add('is-active');
      muteButton.disabled = Boolean(profile.videoOnly);
      cameraButton.disabled = !profile.camera;
      sendTurnButton.disabled = !profile.clientCommit;
      pttButton.disabled = !profile.pushToTalk;
      setConnection('Connected', 'online');
      setModel(profile.waiting);
      appendLog('session started');
    } catch (error) {
      if (signal.aborted) return;
      appendLog(`start failed: ${error.message || error}`, true);
      await stopSession({ terminal: false });
      setConnection('Error', 'error');
      runtimeDetail.textContent = String(error.message || error);
    } finally {
      if (starting === attempt) {
        starting = null;
        callButton.disabled = false;
      }
    }
  }

  function cameraRequestIsCurrent(request) {
    return request === cameraRequest && (running || Boolean(starting));
  }

  async function openCameraStream(video, request, preferredFacing) {
    const stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    if (!cameraRequestIsCurrent(request)) {
      for (const track of stream.getTracks()) track.stop();
      return false;
    }
    cameraStream = stream;
    const facing = stream.getVideoTracks()[0]?.getSettings?.().facingMode;
    cameraFacing = facing === 'user' || facing === 'environment' ? facing : preferredFacing;
    cameraPreview.srcObject = stream;
    cameraPreview.style.display = '';
    await cameraPreview.play().catch(() => {});
    if (!cameraRequestIsCurrent(request)) return false;
    // Profiles can cap the longest edge before JPEG encoding.
    // Interval is per-profile: AURA 2 fps, MiniCPM/Qwen stay at 1 s.
    const cameraIntervalMs = profile.cameraIntervalMs || 1000;
    const cameraJpegQuality = profile.cameraJpegQuality || 0.7;
    const captureCameraFrame = () => {
      if (!cameraStream || cameraPreview.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
      const scale = profile.cameraMaxDimension
        ? Math.min(1, profile.cameraMaxDimension / Math.max(cameraPreview.videoWidth, cameraPreview.videoHeight)) : 1;
      cameraCanvas.width = Math.max(1, Math.round(cameraPreview.videoWidth * scale));
      cameraCanvas.height = Math.max(1, Math.round(cameraPreview.videoHeight * scale));
      cameraCanvas.getContext('2d').drawImage(cameraPreview, 0, 0, cameraCanvas.width, cameraCanvas.height);
      const frame = cameraCanvas.toDataURL('image/jpeg', cameraJpegQuality).split(',')[1];
      if (profile.imageMessages) {
        if (connectionReady && socket?.readyState === WebSocket.OPEN) {
          for (const event of profile.imageMessages(frame)) socket.send(JSON.stringify(event));
        }
      } else {
        cameraPendingFrame = frame;
        if (profile.stickyCamera) cameraLastFrame = frame;
      }
    };
    // Do not make the first spoken turn race a one-second timer.
    captureCameraFrame();
    if (profile.requireVideoFrames) {
      for (let i = 0; i < 30 && !cameraLastFrame && !cameraPendingFrame; i++) {
        if (cameraStream !== stream) return false;
        await new Promise((resolve) => setTimeout(resolve, 100));
        if (cameraStream !== stream) return false;
        captureCameraFrame();
      }
    }
    cameraTimer = window.setInterval(captureCameraFrame, cameraIntervalMs);
    return true;
  }

  function releaseCameraStream() {
    if (cameraTimer !== null) clearInterval(cameraTimer);
    cameraTimer = null;
    if (cameraStream) {
      for (const track of cameraStream.getTracks()) track.stop();
    }
    cameraStream = null;
    if (profile.requireVideoFrames) {
      // AURA rejects audio-only silence. Drop the open VAD utterance instead
      // of padding zeros after the last JPEG is gone. Appends can leave before
      // speech_started, so userVadActive alone misses that race.
      if ((userVadActive || pendingVadInput) && socket && socket.readyState === WebSocket.OPEN) {
        ignoreVadStartUntilCleared = true;
        socket.send(JSON.stringify({ type: 'input_audio_buffer.clear' }));
      }
      pendingCapture = [];
      userVadActive = false;
      pendingVadInput = false;
    }
    cameraPendingFrame = null;
    cameraLastFrame = null;
    visionFollowQueue = [];
    cameraPreview.srcObject = null;
    drawVideoHighlights([]);
  }

  function setCameraNotice(text) {
    cameraNotice.textContent = text;
    cameraNotice.hidden = !text;
  }

  function updateCameraSwitchButton() {
    cameraSwitchButton.disabled = cameraSwitchButton.hidden || cameraTimer === null
      || (profile.visionFollowWhileSpeaking && pttHeld);
    const label = cameraFacing === 'environment' ? 'Switch to front camera' : 'Switch to rear camera';
    cameraSwitchButton.setAttribute('aria-label', label);
    cameraSwitchButton.title = label;
  }

  async function startCamera() {
    if (!profile.camera || cameraStream) return;
    if (!(starting && profile.autoCamera) && (!running || cameraButton.disabled)) return;
    const request = ++cameraRequest;
    const supportsFacing = navigator.mediaDevices?.getSupportedConstraints?.().facingMode;
    cameraButton.disabled = true;
    setCameraNotice('');
    try {
      const video = supportsFacing ? { facingMode: { ideal: cameraFacing } } : true;
      if (!await openCameraStream(video, request, cameraFacing)) return;
      cameraButton.textContent = 'Camera off';
      cameraButton.classList.add('is-active');
      appendLog(`camera on (${(1000 / (profile.cameraIntervalMs || 1000)).toFixed(0)} fps omni frames)`);
      if (supportsFacing) {
        const devices = await navigator.mediaDevices.enumerateDevices().catch(() => []);
        if (!cameraRequestIsCurrent(request)) return;
        cameraSwitchButton.hidden = devices.filter(device => device.kind === 'videoinput').length < 2;
        updateCameraSwitchButton();
      }
    } catch (error) {
      if (!cameraRequestIsCurrent(request)) return;
      stopCamera();
      if (starting) throw error;
      cameraButton.disabled = false;
      setCameraNotice('Could not start the camera.');
      appendLog(`camera failed: ${error.message || error}`, true);
    } finally {
      if (cameraRequestIsCurrent(request)) cameraButton.disabled = !running;
    }
  }

  async function switchCamera() {
    if (!running || !cameraStream || cameraSwitchButton.disabled) return;
    const request = ++cameraRequest;
    const previousFacing = cameraFacing;
    const previousDevice = cameraStream.getVideoTracks()[0]?.getSettings?.().deviceId;
    const nextFacing = previousFacing === 'environment' ? 'user' : 'environment';
    const nextLabel = nextFacing === 'environment' ? 'rear' : 'front';
    cameraSwitchButton.disabled = true;
    setCameraNotice('Switching camera…');
    releaseCameraStream();
    try {
      if (!await openCameraStream({ facingMode: { exact: nextFacing } }, request, nextFacing)) return;
      setCameraNotice('');
      appendLog(`switched to ${nextLabel} camera`);
    } catch (error) {
      if (!cameraRequestIsCurrent(request)) return;
      appendLog(`camera switch failed: ${error.message || error}`, true);
      releaseCameraStream();
      const previousVideo = previousDevice
        ? { deviceId: { exact: previousDevice } }
        : { facingMode: { ideal: previousFacing } };
      try {
        if (!await openCameraStream(previousVideo, request, previousFacing)) return;
        setCameraNotice(`Could not switch to the ${nextLabel} camera. Restored the previous camera.`);
      } catch (restoreError) {
        if (!cameraRequestIsCurrent(request)) return;
        stopCamera();
        setCameraNotice('Camera stopped. Tap the camera button to try again.');
        appendLog(`camera restore failed: ${restoreError.message || restoreError}`, true);
      }
    } finally {
      if (cameraRequestIsCurrent(request)) updateCameraSwitchButton();
    }
  }

  function stopCamera() {
    cameraRequest += 1;
    releaseCameraStream();
    cameraPreview.style.display = 'none';
    cameraButton.textContent = 'Camera';
    cameraButton.classList.remove('is-active');
    cameraSwitchButton.hidden = true;
    cameraSwitchButton.disabled = true;
    setCameraNotice('');
  }

  cameraButton.addEventListener('click', () => {
    if (cameraButton.classList.contains('is-active')) {
      stopCamera();
      appendLog('camera off');
      return;
    }
    void startCamera();
  });
  cameraSwitchButton.addEventListener('click', switchCamera);

  function waitForSessionClosed(targetSocket, timeoutMs) {
    if (!targetSocket || targetSocket.readyState !== WebSocket.OPEN) return Promise.resolve();
    return new Promise((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        clearTimeout(timer);
        if (sessionCloseResolver === finish) sessionCloseResolver = null;
        resolve();
      };
      sessionCloseResolver = finish;
      const timer = window.setTimeout(finish, timeoutMs);
    });
  }

  function stopSession(options = {}) {
    if (stopping) return stopping;
    stopping = cleanupSession(options).finally(() => { stopping = null; });
    return stopping;
  }

  async function cleanupSession({ terminal = true, waitForCloseAck = true } = {}) {
    starting?.abort();
    starting = null;
    sessionGeneration += 1;
    pendingEvents.clear();
    connectionReady = false;
    clearTimeout(echoTimer);
    clearTimeout(turnTimeout);
    echoTimer = null;
    responseComplete = false;
    playbackComplete = true;
    turnSubmitted = false;
    pendingCommits.clear();
    cameraInputGenerations.clear();
    recentCameraTurns.clear();
    responseCameraGenerations.clear();
    pendingCommitsOwnBusy = false;
    assistantTextChannel = null;
    assistantRowByResponse.clear();
    transcriptDoneResponses.clear();
    lastClosedAssistantText = '';
    lastClosedUserText = '';
    lastClosedUserItemId = '';
    lastClosedUserAt = 0;
    lastClosedRole = null;
    drawVideoHighlights([]);
    sendTurnButton.disabled = true;
    pttHeld = false;
    pttUploadedInput = false;
    pttButton.disabled = true;
    pttButton.classList.remove('is-active');
    running = false;
    assistantActive = false;
    visionFollowQueue = [];
    visionTurnLocked = false;
    suppressedPlaybackId = null;
    pendingCapture = [];
    if (sendTimer !== null) clearInterval(sendTimer);
    if (clockTimer !== null) clearInterval(clockTimer);
    sendTimer = null;
    clockTimer = null;
    if (mediaStream) {
      for (const track of mediaStream.getTracks()) track.stop();
    }
    mediaStream = null;
    stopCamera();
    cameraFacing = 'user';
    cameraButton.disabled = true;
    if (socket) {
      closingSocket = socket;
      socket = null;
      closingSocket.onclose = null;
      if (terminal && profile.closeSession && closingSocket.readyState === WebSocket.OPEN) {
        const closed = waitForCloseAck
          ? waitForSessionClosed(closingSocket, SESSION_CLOSE_TIMEOUT_MS)
          : null;
        closingSocket.send(JSON.stringify({ type: 'session.close' }));
        if (closed) await closed;
      }
      closingSocket.close(1000, 'client stop');
      closingSocket = null;
    }
    if (playbackNode) playbackNode.port.postMessage({ type: 'clear' });
    if (captureContext) await captureContext.close().catch(() => {});
    if (playbackContext) await playbackContext.close().catch(() => {});
    captureContext = null;
    captureNode = null;
    playbackContext = null;
    playbackNode = null;
    currentResponseId = null;
    responseHasAudio = false;
    finishTranscript('user');
    finishTranscript('assistant');
    meterFill.style.width = '0%';
    sessionTimer.textContent = '00:00';
    callButton.textContent = 'Start session';
    callButton.disabled = false;
    callButton.classList.remove('is-active');
    muteButton.textContent = 'Mute';
    muteButton.classList.remove('is-active');
    muteButton.disabled = true;
    setConnection('Offline', 'offline');
    setModel('Idle');
    setPlayback('Idle');
    if (runtimeDetail.textContent.startsWith('Playback committed')) return;
    if (!runtimeDetail.textContent.startsWith('start failed')) runtimeDetail.textContent = 'No active connection';
  }

  function toggleMute() {
    if (!running) return;
    // Frame-only units bypass a partial audio unit on the server, so close it
    // with silence (as a commit would) before unmuted audio splices onto it.
    if (!muted && profile.inputUnitSamples && socket?.readyState === WebSocket.OPEN && microphoneUploadEnabled()) {
      sendCapturedAudio({ padToUnit: true });
    }
    muted = !muted;
    if (muted) profile.onMute?.();
    pendingCapture = [];
    muteButton.textContent = muted ? 'Unmute' : 'Mute';
    muteButton.classList.toggle('is-active', muted);
    appendLog(muted ? 'microphone muted' : 'microphone unmuted');
  }

  callButton.addEventListener('click', () => {
    if (running) stopSession();
    else startSession();
  });
  sendTurnButton.addEventListener('click', () => {
    if (!running || !connectionReady || !profile.clientCommit || turnSubmitted) return;
    if (profile.videoOnly || (profile.cameraObservations && !pttHeld)) {
      submitObservation(cameraPendingFrame || cameraLastFrame);
      return;
    }
    flushCapture();
    submitTurn();
  });
  const pttDown = (event) => {
    event.preventDefault();
    setPttHeld(true);
  };
  const pttUp = (event) => {
    event.preventDefault();
    setPttHeld(false);
  };
  pttButton.addEventListener('pointerdown', pttDown);
  pttButton.addEventListener('pointerup', pttUp);
  pttButton.addEventListener('pointercancel', pttUp);
  pttButton.addEventListener('pointerleave', () => {
    if (pttHeld) setPttHeld(false);
  });
  window.addEventListener('pointerup', () => {
    if (pttHeld) setPttHeld(false);
  });
  muteButton.addEventListener('click', toggleMute);
  clearLogButton.addEventListener('click', () => {
    eventLog.textContent = '';
    logCount = 0;
    eventCount.textContent = '0 events';
  });
  window.addEventListener('pagehide', () => {
    void stopSession({ waitForCloseAck: false });
  });
})();
