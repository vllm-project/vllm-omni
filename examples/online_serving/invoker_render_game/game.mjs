// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import {
  ProxyCapture, SMOOTH_PLAYBACK_RATE, bufferedTurnPlaybackRate, continuousBufferEnd,
} from "./proxy-capture.mjs";

const el = id => document.getElementById(id);
const playfield = el("playfield");
const proxyCanvas = el("proxy");
const steeringKeys = new Set(["KeyA", "KeyD", "ArrowLeft", "ArrowRight"]);
const drivingKeys = new Set(["KeyW", "KeyS", "ArrowUp", "ArrowDown", ...steeringKeys]);
const uncapturedKeys = new Set();
const deferredKeyUps = new Set();
const video = el("vllm-streaming-video-player");
const renderWaiting = el("render-waiting");
const renderFormat = el("render-format");
const expectedFormat = renderFormat.textContent;
const sentFrames = el("sent-frames");
const playedFrames = el("played-frames");
const options = new URLSearchParams(location.search);
const smoothPlayback = options.get("playback") === "smooth";
const latencyProfile = options.get("low_latency");
const fastProfile = !smoothPlayback && latencyProfile === "fast";
const pairedPackets = smoothPlayback || latencyProfile === "1" || fastProfile;
let game;
let capture;
let socket;
let previousTick;
let nextCapture = 0;
let inSession = false;
let waitingForRender = false;
let waitingForPlayback = false;
let turnTarget = null;

function status(message, state = "idle") {
  el("status").textContent = message;
  el("session-status").dataset.state = state;
}

function close(message, state = "error") {
  inSession = false;
  waitingForRender = false;
  waitingForPlayback = false;
  if (!capture?.ended) capture = undefined;
  socket?.close();
  socket = undefined;
  releaseDrivingKeys();
  game?.setControlsSuspended(true);
  el("start").disabled = !game;
  el("finish").disabled = true;
  el("cancel").disabled = true;
  if (!renderWaiting.hidden) renderWaiting.textContent = "Generated video will play here once a session starts";
  status(message, state);
}

function forwardDrivingKey(event) {
  if (!inSession || !capture || capture.finishing || !drivingKeys.has(event.code)) return;
  if (event.type === "keydown" && (event.altKey || event.ctrlKey || event.metaKey)) return;
  event.preventDefault();
  if (event.type === "keydown") {
    if (!event.repeat) {
      uncapturedKeys.add(event.code);
      if (fastProfile && capture.sequence >= 2 && steeringKeys.has(event.code)) {
        turnTarget = capture.sent + capture.pending.length;
      }
    }
    deferredKeyUps.delete(event.code);
  } else if (uncapturedKeys.has(event.code)) {
    // Keep a tap through its first proxy frame when capture is backpressured.
    deferredKeyUps.add(event.code);
    return;
  }
  proxyCanvas.dispatchEvent(new KeyboardEvent(event.type, {code: event.code, repeat: event.repeat}));
}

function stopTurnPlayback() {
  if (turnTarget === null) return;
  turnTarget = null;
  video.playbackRate = 1;
}

function releaseDrivingKeys() {
  stopTurnPlayback();
  uncapturedKeys.clear();
  deferredKeyUps.clear();
  proxyCanvas.dispatchEvent(new FocusEvent("blur"));
}

playfield.addEventListener("keydown", forwardDrivingKey);
playfield.addEventListener("keyup", forwardDrivingKey);
playfield.addEventListener("blur", releaseDrivingKeys);
window.addEventListener("blur", releaseDrivingKeys);
playfield.addEventListener("pointerdown", event => {
  if (event.button === 0) playfield.focus({preventScroll: true});
});

function send(packet) {
  if (!packet) return;
  socket.send(JSON.stringify(packet.header));
  socket.send(packet.pixels);
  sentFrames.textContent = `${capture.sent} frames`;
  if (packet.header.eos) status("Draining generated video", "active");
}

function control(message, connection) {
  try {
    if (message.type === "video.start") {
      if (!message.proxy) throw new Error("Start the server with the Invoker-Render streaming config");
      const proxy = message.proxy;
      if (proxy.width !== game.width || proxy.height !== game.height) {
        throw new Error("This racing demo requires a 448×256 proxy canvas");
      }
      if (pairedPackets && !proxy.continuation_packet_frames?.length) {
        throw new Error("The server did not enable paired proxy packets");
      }
      socket = connection;
      const pairedLead = smoothPlayback ? 2 * Math.max(...proxy.continuation_packet_frames) + 1 : undefined;
      capture = new ProxyCapture(proxy, {pairedLead});
      game.prepareRun();
      game.setControlsSuspended(false);
      nextCapture = performance.now();
      el("finish").disabled = false;
      el("cancel").disabled = false;
      const bounds = playfield.getBoundingClientRect();
      playfield.focus({preventScroll: bounds.top >= 0 && bounds.bottom <= window.innerHeight});
      status("Driving", "active");
    } else if (message.type === "session.proxy.credit") {
      capture?.acknowledge(message);
    } else if (message.type === "session.done") {
      close(message.stopped ? "Cancelled" : "Completed", "idle");
    } else if (message.type === "error") {
      close(message.message);
    }
  } catch (error) {
    close(error.message);
  }
}

function tick(now) {
  requestAnimationFrame(tick);
  const delta = Math.min((now - (previousTick ?? now)) / 1000, 0.1);
  previousTick = now;
  if (!game || (inSession && !capture)) return;
  if (waitingForPlayback) {
    const available = continuousBufferEnd(video.buffered, video.currentTime) - video.currentTime;
    if (available + 0.001 >= (capture.pairedLead - 1) / capture.config.fps) {
      waitingForPlayback = false;
      const session = capture;
      video.play().catch(error => {
        if (inSession && capture === session) close(error.message);
      });
    }
  }
  if (turnTarget !== null) {
    const rate = video.readyState >= HTMLMediaElement.HAVE_FUTURE_DATA
      ? bufferedTurnPlaybackRate(video.buffered, video.currentTime, turnTarget, capture.config.fps)
      : 1;
    if (video.playbackRate !== rate) video.playbackRate = rate;
  }
  const blocked = inSession && !capture.canCapture;
  if (blocked !== waitingForRender) {
    waitingForRender = blocked;
    if (inSession && !capture.finishing) status(blocked ? "Waiting for rendered frames" : "Driving", "active");
  }
  if (blocked) return;
  try {
    if (!inSession) {
      game.render(delta);
      return;
    }
    if (now < nextCapture) return;
    const interval = 1000 / capture.config.fps;
    nextCapture += (Math.floor((now - nextCapture) / interval) + 1) * interval;
    const firstFrame = capture.sent === 0 && capture.pending.length === 0;
    game.render(firstFrame ? 0 : interval / 1000);
    send(capture.capture(game.capture(), performance.now()));
    for (const code of deferredKeyUps) {
      proxyCanvas.dispatchEvent(new KeyboardEvent("keyup", {code}));
    }
    uncapturedKeys.clear();
    deferredKeyUps.clear();
  } catch (error) {
    close(error.message);
  }
}

function fileUrl(file) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result);
    reader.onerror = () => reject(reader.error);
    reader.readAsDataURL(file);
  });
}

el("inputs").addEventListener("submit", async event => {
  event.preventDefault();
  if (!game || inSession) return;
  inSession = true;
  capture = undefined;
  waitingForPlayback = smoothPlayback;
  if (smoothPlayback) {
    video.autoplay = false;
    video.defaultPlaybackRate = SMOOTH_PLAYBACK_RATE;
    video.playbackRate = SMOOTH_PLAYBACK_RATE;
  }
  el("start").disabled = true;
  sentFrames.textContent = playedFrames.textContent = "0 frames";
  renderFormat.textContent = expectedFormat;
  renderWaiting.textContent = "Waiting for first frame";
  renderWaiting.hidden = false;
  status("Connecting to render server", "active");
  try {
    const image = await fileUrl(el("reference").files[0]);
    const url = new URL(el("endpoint").value);
    if (url.protocol !== "ws:" && url.protocol !== "wss:") throw new Error("Enter a valid ws:// or wss:// URL");
    window.vllmStreamingVideoStart(JSON.stringify({
      url: url.href,
      payload: {
        type: "session.start", prompt: el("prompt").value.trim(), seed: 42,
        image_reference: {image_url: image}, format: "m4s",
        ...(pairedPackets ? {extra_params: {invoker_render_paired_packets: true}} : {}),
      },
    }), {
      open: connection => {
        socket = connection;
        el("cancel").disabled = false;
      },
      control,
      error: message => { if (inSession) close(message); },
    });
  } catch (error) {
    close(error.message);
  }
});

el("finish").addEventListener("click", () => {
  el("finish").disabled = true;
  if (capture) {
    releaseDrivingKeys();
    status("Capturing tail frames", "active");
    send(capture.finish());
  }
});
el("cancel").addEventListener("click", () => {
  stopTurnPlayback();
  if (socket?.readyState === WebSocket.OPEN) socket.send(JSON.stringify({type: "session.stop"}));
  el("cancel").disabled = true;
});

function recordPlayback(mediaTime) {
  if (!capture) return;
  const before = capture.displayed;
  capture.played(mediaTime);
  if (turnTarget !== null && capture.displayed > turnTarget) stopTurnPlayback();
  if (capture.displayed !== before) playedFrames.textContent = `${capture.displayed} frames`;
}

video.addEventListener("loadeddata", () => {
  if (!capture) return;
  const fps = capture.config.fps * (smoothPlayback ? SMOOTH_PLAYBACK_RATE : 1);
  renderFormat.textContent = `${video.videoWidth} × ${video.videoHeight} · ${fps} FPS`;
  renderWaiting.hidden = true;
});

if (video.requestVideoFrameCallback) {
  const onFrame = (_, metadata) => {
    recordPlayback(metadata.mediaTime);
    video.requestVideoFrameCallback(onFrame);
  };
  video.requestVideoFrameCallback(onFrame);
} else {
  video.addEventListener("timeupdate", () => recordPlayback(video.currentTime));
}

el("start").disabled = true;
try {
  const {createGame} = await import("./codeworldmodel/game.js");
  game = createGame(proxyCanvas, {width: 448, height: 256, scene: "racing", canReset: () => !inSession});
  proxyCanvas.tabIndex = -1;
  el("start").disabled = false;
  status("Select a reference image matching the opening camera view to start");
  requestAnimationFrame(tick);
} catch (error) {
  close(`Failed to load racing scene: ${error.message}`);
}
