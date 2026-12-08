/**
 * This file and the corresponding HTML file are needed to display a streamable video view in the Gradio demo.
 * Gradio's built-in video player does not support modern M4S streaming format.
 */
(function () {
  const playerId = "vllm-streaming-video-player";
  const statusId = "vllm-streaming-video-status";
  const logId = "vllm-streaming-video-log";
  let ws = null;
  let mediaSource = null;
  let sourceBuffer = null;
  let queue = [];
  let chunkCount = 0;
  let totalBytes = 0;
  let done = false;
  let objectUrl = null;
  let retainSeconds = 0;
  let promptUpdateTimers = [];
  let detachCamera = null;
  let pendingCameraStop = null;

  function el(id) {
    return document.getElementById(id);
  }

  function setStatus(text) {
    const node = el(statusId);
    if (node) node.textContent = text;
  }

  function log(line) {
    const node = el(logId);
    if (!node) return;
    node.textContent += "\n" + line;
    node.scrollTop = node.scrollHeight;
  }

  function setStartButton(disabled, label) {
    const btn = document.querySelector("#streaming-video-start button") || document.getElementById("streaming-video-start");
    if (!btn) return;
    btn.disabled = disabled;
    btn.textContent = label;
  }

  function chooseMime() {
    const candidates = [
      'video/mp4; codecs="avc1.42E01E"',
      'video/mp4; codecs="avc1.4D401F"',
      'video/mp4; codecs="avc1.64001F"',
      "video/mp4"
    ];
    for (const mime of candidates) {
      if (window.MediaSource && MediaSource.isTypeSupported(mime)) return mime;
    }
    return null;
  }

  function pump() {
    if (!sourceBuffer || sourceBuffer.updating || queue.length === 0) return;
    try {
      const before = el(playerId).currentTime - retainSeconds;
      if (retainSeconds > 0 && sourceBuffer.buffered.length && before > sourceBuffer.buffered.start(0) + 1) {
        sourceBuffer.remove(0, before);
        return;
      }
      sourceBuffer.appendBuffer(queue.shift());
    } catch (err) {
      done = true;
      setStatus("SourceBuffer error");
      setStartButton(false, "Restart");
      log("SourceBuffer append error: " + err.message);
      finishStream();
      stopCurrent();
    }
  }

  function finishStream() {
    if (!mediaSource || mediaSource.readyState !== "open") return;
    if (sourceBuffer && sourceBuffer.updating) return;
    if (queue.length > 0) return;
    try {
      mediaSource.endOfStream();
    } catch (_) { }
  }

  function clearPromptUpdateTimers() {
    for (const timer of promptUpdateTimers) {
      clearTimeout(timer);
    }
    promptUpdateTimers = [];
  }

  function enableCamera(socket, requestId) {
    const panel = el("vllm-camera-controls");
    const buttons = panel.querySelectorAll("button[data-trajectory]");
    const arrows = { ArrowLeft: "pan_left", ArrowRight: "pan_right", ArrowUp: "tilt_up", ArrowDown: "tilt_down" };
    const held = new Map();
    const listeners = new AbortController();
    const options = { signal: listeners.signal };
    let trajectory = null;
    let sequence = 0;

    function update() {
      const next = Array.from(held.values()).pop() || null;
      if (next === trajectory) return;
      trajectory = next;
      for (const button of buttons) button.setAttribute("aria-pressed", String(button.dataset.trajectory === next));
      if (socket.readyState !== WebSocket.OPEN) return;
      const eventId = requestId + "-camera-" + (++sequence);
      pendingCameraStop = next === null ? eventId : null;
      socket.send(JSON.stringify({
        type: "session.interaction",
        interaction: {
          event_id: eventId,
          event: { multi_modal_data: { camera: { camera_trajectory: next } } },
          transition_chunks: 0,
        },
      }));
      log("Sent camera " + (next || "stop") + ": event_id=" + eventId);
    }

    function releaseAll() {
      held.clear();
      update();
    }

    panel.addEventListener("keydown", (event) => {
      if (event.altKey || event.ctrlKey || event.metaKey) return;
      let direction = arrows[event.key];
      if (event.key === " " || event.key === "Enter") direction = event.target.dataset.trajectory;
      if (!direction) return;
      event.preventDefault();
      if (event.repeat || held.has(event.key)) return;
      held.set(event.key, direction);
      update();
    }, options);
    panel.addEventListener("keyup", (event) => {
      if (held.delete(event.key)) {
        event.preventDefault();
        update();
      }
    }, options);
    panel.addEventListener("pointerdown", (event) => {
      const button = event.target.closest("button[data-trajectory]");
      if (!button || event.button !== 0) return;
      event.preventDefault();
      button.focus({ preventScroll: true });
      button.setPointerCapture(event.pointerId);
      held.set(event.pointerId, button.dataset.trajectory);
      update();
    }, options);
    function releasePointer(event) {
      if (held.delete(event.pointerId)) update();
    }
    for (const type of ["pointerup", "pointercancel", "lostpointercapture"]) {
      panel.addEventListener(type, releasePointer, options);
    }
    panel.addEventListener("focusout", (event) => {
      if (!panel.contains(event.relatedTarget)) releaseAll();
    }, options);
    window.addEventListener("blur", releaseAll, options);
    document.addEventListener("visibilitychange", () => {
      if (document.hidden) releaseAll();
    }, options);

    for (const button of buttons) button.setAttribute("aria-pressed", "false");
    panel.hidden = false;
    return () => {
      listeners.abort();
      panel.hidden = true;
    };
  }

  function stopInputs() {
    pendingCameraStop = null;
    clearPromptUpdateTimers();
    if (detachCamera) {
      detachCamera();
      detachCamera = null;
    }
  }

  function schedulePromptUpdates(updates, socket) {
    clearPromptUpdateTimers();
    if (!Array.isArray(updates) || updates.length === 0) return;

    for (const [index, update] of updates.entries()) {
      const atSeconds = Number(update.at);
      if (!Number.isFinite(atSeconds) || atSeconds < 0) continue;

      const transitionChunks = Number.isFinite(Number(update.transition_chunks))
        ? Number(update.transition_chunks)
        : 3;

      const timer = setTimeout(() => {
        if (ws !== socket || socket.readyState !== WebSocket.OPEN) return;
        const payload = {
          type: "session.interaction",
          interaction: {
            event_id: "scheduled-prompt-" + index,
            event: { prompt: update.prompt },
            transition_chunks: transitionChunks,
          },
        };
        try {
          socket.send(JSON.stringify(payload));
          log("Sent session.interaction at t=" + atSeconds.toFixed(2) + "s: " + JSON.stringify(payload));
        } catch (err) {
          log("Failed to send session.interaction: " + err.message);
        }
      }, atSeconds * 1000);
      promptUpdateTimers.push(timer);
    }
  }

  function stopCurrent() {
    stopInputs();
    if (ws && ws.readyState === WebSocket.OPEN) {
      try { ws.send(JSON.stringify({ type: "session.stop" })); } catch (_) { }
    }
    if (ws) ws.close();
    ws = null;
    sourceBuffer = null;
    mediaSource = null;
    queue = [];
    if (objectUrl) URL.revokeObjectURL(objectUrl);
    objectUrl = null;
  }

  window.vllmStreamingVideoStart = function (configJson, hooks = {}) {
    stopCurrent();
    chunkCount = 0;
    totalBytes = 0;
    done = false;
    const logNode = el(logId);
    if (logNode) logNode.textContent = "Starting...";
    setStatus("Starting...");

    let config;
    try {
      config = JSON.parse(configJson);
    } catch (err) {
      setStatus("Invalid request");
      setStartButton(false, "Restart");
      log("Invalid request config: " + err.message);
      hooks.error?.(err.message);
      return configJson;
    }

    const mime = chooseMime();
    if (!mime) {
      setStatus("MSE unsupported");
      setStartButton(false, "Restart");
      log("This browser does not support MP4 Media Source Extensions playback.");
      hooks.error?.("This browser does not support MP4 Media Source Extensions playback.");
      return configJson;
    }

    const video = el(playerId);
    if (!video) return configJson;
    const sessionSource = new MediaSource();
    mediaSource = sessionSource;
    retainSeconds = Number.isFinite(config.retain_seconds) ? config.retain_seconds : 0;
    objectUrl = URL.createObjectURL(sessionSource);
    video.src = objectUrl;

    sessionSource.addEventListener("sourceopen", () => {
      if (mediaSource !== sessionSource) return;
      try {
        const buffer = sessionSource.addSourceBuffer(mime);
        sourceBuffer = buffer;
        sourceBuffer.mode = "segments";
        sourceBuffer.addEventListener("updateend", () => {
          if (sourceBuffer !== buffer) return;
          pump();
          if (done) finishStream();
        });
      } catch (err) {
        setStatus("SourceBuffer error");
        setStartButton(false, "Restart");
        log("SourceBuffer error: " + err.message);
        hooks.error?.(err.message);
        return;
      }

      const connection = new WebSocket(config.url);
      ws = connection;
      ws.binaryType = "arraybuffer";
      ws.onopen = () => {
        if (ws !== connection) return;
        setStatus("Streaming...");
        setStartButton(true, "Streaming...");
        log("Connected: " + config.url);
        ws.send(JSON.stringify(config.payload));
        hooks.open?.(connection);
        log("Sent session.start: " + JSON.stringify(config.payload));
      };
      ws.onmessage = (event) => {
        if (ws !== connection || done) return;
        if (typeof event.data === "string") {
          const msg = JSON.parse(event.data);
          if (msg.type === "video.start") {
            log("Video session started: request_id=" + (msg.request_id || "") + " format=" + (msg.format || ""));
            if (config.camera_controls === "hy_nomas" && !detachCamera) {
              detachCamera = enableCamera(connection, msg.request_id);
            }
            schedulePromptUpdates(config.prompt_updates, connection);
          } else if (msg.type === "video.chunk_metadata") {
            if (msg.completed_event_ids?.includes(pendingCameraStop)) pendingCameraStop = null;
            log("Chunk metadata: " + JSON.stringify(msg));
          } else if (msg.type === "session.interaction.queued") {
            log("Interaction queued by server: event_id=" + (msg.event_id || ""));
          } else if (msg.type === "session.done") {
            done = true;
            stopInputs();
            setStatus("Done");
            setStartButton(false, "Restart");
            log("Session complete: " + JSON.stringify(msg));
            finishStream();
          } else if (msg.type === "error") {
            if ((msg.code === "interaction_failed" || msg.code === "event_id_conflict") &&
              (!pendingCameraStop || msg.event_id !== pendingCameraStop)) {
              log("Interaction rejected: " + JSON.stringify(msg));
              return;
            }
            done = true;
            setStatus("Error");
            setStartButton(false, "Restart");
            log("ERROR: " + (msg.message || JSON.stringify(msg)));
            finishStream();
            stopCurrent();
          } else {
            log("Control message: " + JSON.stringify(msg));
          }
          hooks.control?.(msg, connection);
          return;
        }

        const data = event.data;
        if (data.byteLength === 0) return;
        queue.push(data);
        chunkCount += 1;
        totalBytes += data.byteLength;
        log(`[chunk ${String(chunkCount).padStart(3, "0")}] bytes=${data.byteLength} total_bytes=${totalBytes}`);
        pump();
      };
      ws.onerror = () => {
        if (ws !== connection) return;
        done = true;
        stopInputs();
        setStatus("Error");
        setStartButton(false, "Restart");
        log("ERROR: WebSocket error");
        hooks.error?.("WebSocket connection failed");
        finishStream();
      };
      ws.onclose = () => {
        if (ws !== connection) return;
        stopInputs();
        if (!done) {
          done = true;
          setStatus("Closed");
          setStartButton(false, "Restart");
          log("WebSocket closed before session.done");
          hooks.error?.("WebSocket closed before session.done");
          finishStream();
        }
      };
    }, { once: true });

    return configJson;
  };

  console.log("video-stream-view.html loaded");
})();
