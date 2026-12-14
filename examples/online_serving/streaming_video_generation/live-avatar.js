// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

const element = id => document.getElementById(id);
const player = element("vllm-streaming-video-player");
const portrait = element("portrait");
const stage = document.querySelector(".stage");
const form = document.querySelector("form");
let session = null;
let selection = 0;

function showError(message) {
  element("error").hidden = !message;
  element("error").textContent = message || "";
}

function clock(seconds) {
  return [Math.floor(seconds / 60), Math.floor(seconds % 60)].map(n => String(n).padStart(2, "0")).join(":");
}

function updateTime(seconds) {
  element("time").textContent = clock(seconds) + " / " + clock(Number(element("duration").value));
}

function setup(active) {
  for (const field of form.querySelectorAll("input, select, textarea, #choose")) field.disabled = active;
  element("stop").hidden = !active;
  element("start").hidden = active;
  element("start").disabled = !portrait.src;
}

function showPortrait() {
  player.pause();
  player.removeAttribute("src");
  player.load();
  player.hidden = true;
  portrait.hidden = !portrait.src;
  element("empty").hidden = !!portrait.src;
}

async function selectPortrait(file) {
  if (!file || session) return;
  const id = ++selection;
  showError();
  element("start").disabled = true;
  try {
    if (!["image/jpeg", "image/png", "image/webp"].includes(file.type)) {
      throw new Error("Choose a JPEG, PNG or WebP portrait.");
    }
    if (file.size > 3000000) throw new Error("Choose a portrait smaller than 3 MB.");
    const image = new Image();
    image.src = await new Promise((resolve, reject) => {
      const reader = new FileReader();
      reader.onload = () => resolve(reader.result);
      reader.onerror = () => reject(reader.error);
      reader.readAsDataURL(file);
    });
    await image.decode();
    if (id !== selection) return;
    window.vllmStreamingVideoStop();
    portrait.src = image.src;
    showPortrait();
    element("choose").textContent = "Change portrait";
    element("state").textContent = "Ready";
    updateTime(0);
  } catch (error) {
    if (id === selection) showError(error.message);
  } finally {
    if (id === selection) element("start").disabled = !portrait.src;
  }
}

function releaseMic(current) {
  clearTimeout(current.timer);
  current.stream?.getTracks().forEach(track => track.stop());
  current.stream = null;
  current.context?.close();
  current.context = null;
  element("mic").textContent = "Off";
  element("level").firstElementChild.style.width = "0";
  element("state").classList.remove("live");
}

function finish(current, error, cancelled = false) {
  if (!current || session !== current) return;
  session = null;
  releaseMic(current);
  if (error || cancelled) {
    window.vllmStreamingVideoStop();
    showPortrait();
  }
  element("state").textContent = error ? "Session failed" : cancelled ? "Stopped" : "Generation complete";
  showError(error);
  setup(false);
}

function capture(current, socket, seconds) {
  clearTimeout(current.timer);
  const { context, stream } = current;
  const input = context.createMediaStreamSource(stream);
  const mic = new AudioWorkletNode(context, "microphone", { channelCount: 1, channelCountMode: "explicit" });
  let sent = 0;
  element("state").textContent = "Listening";
  element("state").classList.add("live");
  element("mic").textContent = "On";
  mic.onprocessorerror = () => finish(current, "Audio capture failed. Restart the session.");
  mic.port.onmessage = ({ data }) => {
    if (session !== current || !current.stream) return;
    if (typeof data === "number") {
      element("level").firstElementChild.style.width = Math.min(100, Math.sqrt(data) * 100) + "%";
      return;
    }
    if (socket.readyState !== WebSocket.OPEN || socket.bufferedAmount > 4 * data.byteLength) {
      finish(current, "Audio upload stalled. Check the server connection and restart.");
      return;
    }
    socket.send(data);
    sent += 0.5;
    updateTime(sent);
    if (sent === seconds) {
      releaseMic(current);
      element("state").textContent = "Finishing video";
    }
  };
  input.connect(mic).connect(context.destination);
}

form.addEventListener("submit", async event => {
  event.preventDefault();
  if (session || !portrait.src) return;
  const current = session = {};
  setup(true);
  showError();
  updateTime(0);
  showPortrait();
  try {
    const url = new URL(element("url").value);
    if (!["ws:", "wss:"].includes(url.protocol)) throw new Error("Enter a ws:// or wss:// server URL.");
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("Open the page on localhost or HTTPS to use a microphone.");
    const prompt = element("prompt").value.trim();
    if (!prompt) throw new Error("Enter a prompt before starting.");
    element("state").textContent = "Requesting microphone";
    current.context = new AudioContext({ sampleRate: 48000 });
    await current.context.resume();
    if (session !== current) return;
    await current.context.audioWorklet.addModule("microphone.js");
    if (session !== current) return;
    const stream = await navigator.mediaDevices.getUserMedia({ audio: { channelCount: 1, echoCancellation: true } });
    if (session !== current) {
      stream.getTracks().forEach(track => track.stop());
      return;
    }
    current.stream = stream;
    stream.getAudioTracks()[0].onended = () => finish(current, "Microphone disconnected. Check your input device.");
    const seconds = Number(element("duration").value);
    const payload = {
      type: "session.start", prompt, fps: 24, num_frames: 1 + 24 * seconds, seed: 42,
      image_reference: { image_url: portrait.src },
      extra_params: { backbone_resolution: element("resolution").value, live_pcm: true }
    };
    element("state").textContent = "Connecting";
    current.timer = setTimeout(() => finish(current, "Server did not start the session. Check the WebSocket URL."), 15000);
    window.vllmStreamingVideoStart(JSON.stringify({ url: url.href, payload }), {
      onStart(socket) {
        if (session !== current || current.started) return;
        current.started = true;
        try {
          capture(current, socket, seconds);
        } catch (error) {
          finish(current, error.message);
        }
      },
      onBuffered(ranges) {
        if (!ranges.length || ranges.end(0) < 0.6 || current.playing) return;
        current.playing = true;
        player.play().catch(error => {
          if (session === current && error.name !== "AbortError") {
            showError("Select Play on the video to enable playback.");
          }
        });
      },
      onEnd: error => finish(current, error)
    });
  } catch (error) {
    finish(current, error.name === "NotAllowedError" ? "Allow microphone access in your browser and try again." : error.message);
  }
});

player.addEventListener("loadeddata", () => {
  portrait.hidden = true;
  player.hidden = false;
});
player.addEventListener("waiting", () => {
  if (session?.playing) element("state").textContent = "Buffering video";
});
player.addEventListener("playing", () => {
  if (session) {
    showError();
    element("state").textContent = session.stream ? "Listening" : "Finishing video";
  }
});
player.addEventListener("error", () => {
  if (session) finish(session, "Video playback failed. Check H.264 and AAC support in your browser.");
});
element("stop").onclick = () => finish(session, null, true);
element("choose").onclick = () => element("file").click();
element("file").onchange = event => selectPortrait(event.target.files[0]);
element("duration").onchange = () => updateTime(0);
element("url").oninvalid = () => { form.querySelector("details").open = true; };
stage.ondragover = event => event.preventDefault();
stage.ondrop = event => {
  event.preventDefault();
  selectPortrait(event.dataTransfer.files[0]);
};
window.addEventListener("pagehide", () => {
  if (session) finish(session, null, true);
  else window.vllmStreamingVideoStop();
});
