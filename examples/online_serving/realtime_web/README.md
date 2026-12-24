# Shared Realtime Web UI

One browser shell provides microphone capture, speaker playback, a level meter,
conversation text, and an event log. Model profiles own the wire protocol.
This implements [RFC #7222](https://github.com/vllm-project/vllm-omni/issues/7222).

Select **Start call** to connect. The toolbar shows the controls available for
the selected profile. Open **Transcript** for conversation text or **Settings**
for the turn policy, supported prompt controls, and event log. The header
also provides a light/dark theme toggle.
Select **End session** or leave the page to end the call and release local media.

Select the camera preview to expand it and select it again to return to the
call view. Call controls remain available over the expanded video. Front and
rear camera selection is available when the browser exposes multiple cameras
and supports camera facing selection. Browser capture requires HTTPS or localhost.

| Profile | Turn control | Camera | Playback acknowledgement |
| --- | --- | --- | --- |
| `minicpm-native` | Model-controlled listen/speak, continuous audio input | Frames accompany audio | Yes |
| `qwen3-turn --manual` | Press **Send turn**; mic pauses while the reply plays | No | No |
| `qwen3-turn --vad` | Server detects trailing silence; speech interrupts replies | Sampled frames with each spoken turn | Yes |
| `qwen3-turn --semantic-vad` | Silero detects pauses; Smart Turn checks completion; speech interrupts replies | Sampled frames with each spoken turn | Yes |
| `aura-ptt` | Hold **Hold to talk**; release commits. Hold also stops local playback | Sticky frames with speech; vision-follow every 2 frames only while unlocked (locked from PTT release until text-final / listen) | Yes |
| `aura-ptt --vad` | Server detects trailing silence; speech interrupts replies | Sticky frames with speech; vision-follow is video-only between utterances | Yes |
| `aura-ptt --semantic-vad` | Silero detects pauses; Smart Turn checks completion; speech interrupts replies | Sticky frames with speech; vision-follow is video-only between utterances | Yes |
| `joyai-turn` | Latest observation once per second while idle, or **Send observation**; waits for response completion and playback | Camera frames without audio input | Yes |
| `joyai-turn --speech-input` | Hold to talk; release commits speech, then camera observations resume while idle | Latest frame with speech and camera-only observations | Yes |
| `joyai-turn --speech-input --vad` | Server detects trailing silence; speech interrupts replies | Latest frame with each utterance; no automatic camera-only commits | Yes |
| `personaplex-native` | Model-controlled conversation, continuous audio input | No | No |

Qwen3 VAD uses an engine-owned duplex plugin: microphone upload continues
while replies stream, and speech can interrupt generation and playback. The
checkpoint still generates committed turns; this is not native streaming-input
KV decoding.

## PersonaPlex: native duplex with Assistant captions

Start the PersonaPlex backend, then the shared WebUI in a second terminal:

```bash
vllm serve nvidia/personaplex-7b-v1 --omni --port 8091 \
    --deploy-config vllm_omni/deploy/personaplex.yaml

python -m examples.online_serving.realtime_web --profile personaplex-native \
    --ws-backend ws://127.0.0.1:8091 --port 7862
```

Open `http://localhost:7862`, set the role prompt, and start a session. The
profile uses the bundled `NATF2.pt` voice. Microphone upload continues while
the assistant speaks. Muting silences any buffered samples and keeps sending
80 ms frames of 24 kHz float32 PCM on schedule. Playback uses PCM16.

Assistant captions come from the model's native text tokens. User speech is
not transcribed, and no separate ASR is added. The WebUI does not save audio.
PersonaPlex keeps a continuous response ID, so the UI starts another
**Assistant** row after a caption gap of at least two seconds on the output
audio timeline. This is a display heuristic: short replies may share a row,
and long pauses within a reply may split it. It does not cancel generation or
clear playback, and network delays alone do not create rows.

## MiniCPM: existing command stays valid

Start your MiniCPM backend using the [existing deployment instructions](../minicpmo/README.md), then:

```bash
python -m examples.online_serving.minicpmo.realtime_web \
    --ws-backend ws://127.0.0.1:8099 \
    --ref-audio /path/to/ref_minicpm_signature.wav
```

The compatibility wrapper serves the shared assets with `minicpm-native`.
The current native query, `extra_body`, reference voice, continuous microphone
upload, camera frames and playback acknowledgements are retained.

With **Camera** enabled, **Mute** first closes the open one-second audio unit
with silence, then stops microphone uploads but keeps sending fresh video
frames at 1 fps. These are frame-only MiniCPM VISION inputs, without
synthetic silence or a client commit; the model decides whether to listen or
speak. **Unmute** resumes combined microphone/video input. Turning the camera
off while muted stops input uploads. This requires a backend with MiniCPM
video-only input support.

## AURA: duplex Realtime

Turn control is either **push-to-talk** (default) or engine VAD
(`--vad` / `--semantic-vad`). Start the duplex serve (see
[`aura_omni`](../aura_omni/README.md)), then the thin wrapper or the shared host
with `--profile aura-ptt`. Keep **Camera** on so sticky frames travel with audio.
MiniCPM / Qwen profiles do not set `pushToTalk`, so the PTT control stays hidden.

```bash
bash examples/online_serving/aura_omni/run_duplex_smoke_serve.sh

python -m examples.online_serving.aura_omni.realtime_web \
    --ws-backend ws://127.0.0.1:8099 --model aurateam/AURA --port 7862
```

Or:

```bash
python -m examples.online_serving.realtime_web --profile aura-ptt \
    --ws-backend ws://127.0.0.1:8099 --model aurateam/AURA --port 7862
```

Add `--vad` or `--semantic-vad` to either UI command. Open the UI, start a
session, and enable **Camera** for push-to-talk. VAD starts the camera
automatically and requires a frame before sending audio. Frames are captured at 2 fps.

### Push-to-talk (default)

**Hold to talk** streams `is_speech=true` PCM (with sticky camera frames).
**Release** sends `input_audio_buffer.commit`. Holding the button stops playback
in the browser only; the in-flight response is not cancelled on the server.
The camera switch is disabled while you hold the button. Release it to finish
the turn before switching between the front and rear cameras.

While the button is up, idle frames are committed once per two frames: a
frame-only `input_audio_buffer.append` (`video_frames`, `is_speech: false`, no
PCM) followed by an explicit `input_audio_buffer.commit`. Both frames of that
commit are packed as one video (`<|video_pad|>`). Turns still open from this
client commit, not from a server-side auto trigger, and only after the prior
spoken turn unlocks (text-final or `response.listen`). Release itself locks
vision immediately so a follow-up frame cannot abort the just-committed speech
turn on Stage0/1 (`max_num_seqs=1`). Audio still playing does not hold the next
vision turn once text is done.

### Server VAD (`--vad` and `--semantic-vad`)

These flags replace push-to-talk: the mic stays open, the Hold control is
hidden, and the engine commits after a pause. Speech can interrupt generation
and playback. Idle camera observations stay on, but they are video-only (no
silent PCM pad) so they do not look like speech to Silero.

`--vad` uses Silero `server_vad` (~500 ms of trailing silence).
`--semantic-vad` uses the same mic path plus Smart Turn (`eagerness: auto`:
about 1.2 s before a complete-turn check, up to 4 s if incomplete). See
[Semantic VAD](#semantic-vad-silero--smart-turn) for the artifact and eagerness
details.

The engine loads Silero / Smart Turn from the Hugging Face cache (it does not
download while serving). Optional `duplex_session.server_vad_model_path` and
`semantic_vad_model_path` pin local ONNX files; they are not required when the
pinned artifacts are already cached.

```bash
python -m examples.online_serving.realtime_web --profile aura-ptt --vad \
    --ws-backend ws://127.0.0.1:8099 --model aurateam/AURA --port 7862
```

```bash
python -m examples.online_serving.realtime_web --profile aura-ptt --semantic-vad \
    --ws-backend ws://127.0.0.1:8099 --model aurateam/AURA --port 7862
```

### Camera grounding

Camera grounding overlays with a separate `--ws-backend` require a backend
that echoes the client commit ID as `event.realtime_event_id` in
`input_audio_buffer.committed`. For VAD speech, the engine commits the turn
and returns the last audio append ID as `event.input_event_id`.
The UI uses the ID to match each reply to the camera that supplied its
frames. It keeps up to 32 unmatched input IDs. If the backend omits the ID,
the ID has expired, or the camera has changed, the transcript still appears
without the boxes.

## JoyAI: camera observations and spoken replies

Start the [JoyAI unified Realtime deployment](../../../recipes/JD/JoyAI-VL-Interaction.md#unified-realtime-session-textvideo), then:

```bash
python -m examples.online_serving.realtime_web --profile joyai-turn \
    --ws-backend ws://127.0.0.1:8099 --port 7862
```

Set the task in **System prompt** before starting the session, then enable
**Camera**. The client captures one frame per second and commits the latest
frame while idle. **Send observation** also submits the current frame. During
generation and playback, newer frames replace the pending observation; the
next turn starts after both `response.done` and local playback finish.

Replies stream as assistant text (`response.output_audio_transcript.delta` /
`response.output_text.delta`) while JoyAI is still generating, then play through
the existing speaker component, which sends `playback.ack`. This profile uses
camera input and text instructions;
the default does not request microphone access. The browser only requests camera
permission when **Camera** is enabled. Use localhost or HTTPS for browser capture.

For spoken instructions, start the `joyai_vl_interaction_asr_duplex.yaml`
deployment and add `--speech-input` to the UI command. **Hold to talk** captures
speech with the latest camera frame; releasing it commits only when that hold
uploaded audio. Empty or muted holds do not submit a turn. Camera-only
observations resume after the response and playback finish. Incoming speech may
be buffered during playback; holding the button does not cancel the response.

Add `--speech-input --vad` to commit speech automatically with shared server VAD
(Silero must be available on the server). Speech interrupts an active reply,
using the server's supported `interrupt_response: true` setting. Each utterance
includes the latest camera frame. In this mode automatic camera-only observations
are paused, so continuous silent watching uses the default camera mode or
push-to-talk mode.
The three-stage deployment rejects audio input; use the ASR deployment for both
microphone modes.

## Qwen3: explicit-turn Realtime

The shared UI sends OpenAI Realtime events to `/v1/realtime?duplex=0` and keeps
conversation history on the same connection:

Start the turn-based backend:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

In another terminal, check readiness and start the UI:

```bash
curl --fail http://127.0.0.1:8091/health
python -m examples.online_serving.realtime_web --profile qwen3-turn \
    --backend ws://127.0.0.1:8091 --manual --port 7863
```

Speak, then press **Send turn**. The client commits the audio and requests a
response; recording pauses while the reply plays.

## Qwen3 with Server VAD (automatic turns)

Run commands from the repository root with the vLLM-Omni environment activated.
The plugin uses the pinned Silero v6.2 ONNX artifact from
`istupakov/silero-vad-onnx` and does not download it while serving. Make it
available in the Hugging Face cache or set `server_vad_model_path` to a local
copy in the overlay below. The backend requires ONNX Runtime; setting `--vad`
on the UI alone does not enable VAD.

Create an overlay named `qwen3_vad.yaml`, replacing both paths with absolute paths
on the backend host:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  server_vad_model_path: /path/to/silero_vad.onnx
```

The base configuration enables duplex mode and sets the per-prompt audio and image limits.

Start the backend:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --deploy-config qwen3_vad.yaml
```

In a second terminal, wait until the health check succeeds, then start the UI:

```bash
curl --fail http://127.0.0.1:8091/health
python -m examples.online_serving.realtime_web --profile qwen3-turn \
    --backend ws://127.0.0.1:8091 --vad --port 7863
```

Open `http://localhost:7863` and start a session. Speak and pause: the server
commits the turn automatically after 500 ms of silence. No **Send turn** action
is needed. Defaults are a speech threshold of 0.5 and 300 ms of prefix padding.
Speak again to interrupt an answer. The engine owns input buffering, VAD,
request cancellation, playback acknowledgements, and conversation history.
Each committed utterance starts a normal Thinker → Talker → Code2Wav request;
it does not append input to a live Qwen KV cache. The capability response reports
`implementation_level: turn_based_duplex` and `supports_core_resumable_request: false`.

The default `full_history` policy retains original input audio and images until
their source items are deleted. Each request must fit the deployed model's
context and media limits; overflow returns `input_capacity_exceeded` without
clipping history. Select `recent` explicitly to use the legacy four-audio window
and 8 MiB base64 cache. One current utterance is bounded by the engine's
pending-input limit. The UI reports playback progress both on normal
drain and on interruption. Qwen does not provide text/audio alignment, so assistant
text enters history only after the complete audio response has been generated and
acknowledged as played. A partially played answer contributes no guessed text
prefix. Image conversation items remain available until deleted. Model context limits still apply.
The bundled MRv2 deployment inherits vLLM's per-request media-count defaults;
Session image admission and pending-input budgets still apply.
Use headphones to avoid speaker audio triggering VAD interruption. Reference
voices and tool calls are not supported by this plugin.

### Semantic VAD (Silero + Smart Turn)

Server-side `Duplex VAD` logs include the session ID and `semantic_decision`
(`smart_turn_complete`, `smart_turn_incomplete`, or `smart_turn_error`) at each
candidate pause. The final commit also records `commit_reason=semantic_complete`
or `commit_reason=silence_timeout`, with the last decision for that pause. This
distinguishes a low completion score from an inference failure when both wait
for the silence limit. Decisions are logged at candidate pauses and commits,
not on every audio chunk.

`turn_detection: {"type": "semantic_vad", "eagerness": "auto"}` keeps Silero
for speech activity and asks the [Smart Turn v3.2](https://github.com/pipecat-ai/smart-turn)
classifier whether the user has finished whenever Silero hears a pause. A
complete turn commits at once; a thinking pause stays inside the same utterance
until speech resumes or the silence reaches the limit. `eagerness` sets both:

| eagerness | pause that asks Smart Turn | longest wait |
| --- | --- | --- |
| `high` | 300 ms | 2 s |
| `medium` / `auto` | 1200 ms | 4 s |
| `low` | 1500 ms | 8 s |

The default favors avoiding interruptions during clause pauses. A complete
utterance also waits approximately 1.2 seconds before classification; use
`high` when lower latency matters more. Timing is measured from received audio
on Silero's 32 ms frame grid, not from gaps in network delivery. The longest
wait starts at the actual beginning of the detected silence.

Smart Turn runs once per candidate pause. An incomplete result waits for
new speech or the silence limit; silence alone does not trigger repeated
classification. The completion threshold is 0.5 for the pinned INT8 model.
False completions and false incompletions remain possible, and audio beyond
the most recent eight seconds is outside the classifier's context.
The scored window includes the candidate silence: `auto` normally uses about
1.2 seconds of that context for trailing silence. Changing eagerness therefore
changes both latency and classifier input; scores measured with a shorter pause
are not necessarily calibrated identically.

It is available on turn-based sessions; auto-responding (native duplex) sessions
refuse it.

The engine runs the pinned INT8 artifact
`pipecat-ai/smart-turn-v3/smart-turn-v3.2-cpu.onnx` on **CPUExecutionProvider**.
It does not require a GPU and does not download the artifact
while serving. Pre-download it into the Hugging Face cache, or point the overlay at a
local copy next to the Silero artifact:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  server_vad_model_path: /path/to/silero_vad.onnx
  semantic_vad_model_path: /path/to/smart-turn-v3.2-cpu.onnx
```

```bash
hf download pipecat-ai/smart-turn-v3 smart-turn-v3.2-cpu.onnx \
    --revision f766f81d3cfdf7737ac64aad813d91bbfd56bf93
```

A missing or mismatched artifact fails the session's first audio chunk with
`semantic_vad_unavailable`, and turn detection stays off for the rest of that
session.

### Using the Qwen3 web UI

The shared UI supports explicit turns, Server VAD and Semantic VAD. Use the
manual UI command above with the turn-based deployment. On a duplex deployment,
`--vad` retains Silero-only endpointing at 500 ms and requires no Smart Turn
artifact. Select Semantic VAD explicitly after preparing both model artifacts:

```bash
python -m examples.online_serving.realtime_web --profile qwen3-turn \
    --backend ws://127.0.0.1:8091 --semantic-vad --port 7863
```

Qwen3 semantic mode uses INT8 Smart Turn on CPU with the `high` setting.
It checks after 300 ms of silence and can wait up to 2 s when the turn seems
incomplete. A pause between clauses can end the turn early. Missing Smart Turn
artifacts stop the browser session and display setup guidance.

Stop the existing UI process before starting another on the same port, then
refresh the browser and reconnect. To enable VAD on a default backend, restart
that backend with the overlay. Make `--backend` match the actual backend port;
the UI and backend use separate ports. `Connection refused` means the target
backend is unavailable: check its startup log and `/health` before connecting.

VAD connects with `duplex=1` and sends nested `session.audio.input` configuration
with `create_response: true` and `interrupt_response: true`. It sends playback
ACKs when speaker audio drains. `response.audio.done` / `response.output_audio.done`
only drain playback; `response.done` terminates a turn. Backpressure displays a
notice without pausing the microphone. Failed handshakes time out after 15 seconds;
Silero initialization failures display a specific error.

After updating the backend Python code, restart the backend, refresh the UI, and
start a new session so the plugin and browser assets use the updated code. A
successful `/health` check confirms readiness, not which deployment mode is active.

## Qwen VAD camera input

After starting a session with `--vad`, click **Camera** and allow access. The UI
sends one JPEG per second, resized to a longest side of 448 pixels, independently
of microphone uploads (including while muted). Each frame is a user conversation
item using the [OpenAI Realtime image input](https://developers.openai.com/api/docs/guides/realtime-conversations#image-inputs) shape:

```json
{"type":"conversation.item.create","item":{"id":"camera_1","type":"message","role":"user","content":[{"type":"input_image","image_url":"data:image/jpeg;base64,..."}]}}
```

Images become conversation context immediately; they do not start a response.
Speak and let VAD commit your audio, or send `response.create` after adding an
image/text item. A manual `input_audio_buffer.commit` only commits audio; follow
it with `response.create` to generate. Images persist across audio commits,
interruptions, and audio-buffer clears. Remove them with `conversation.item.delete`.
By default, the browser retains eight camera items and deletes the oldest before adding a
ninth. Camera-off stops capture but leaves those items in the conversation.

Qwen accepts JPEG/PNG Base64 data URLs. External image URLs are unsupported.
The server defaults to 200 stored images and 32 MiB of encoded URLs for
`full_history` and `incremental`. The legacy `recent` policy accepts eight
images and 4 MiB. These limits are independent of browser eviction.

For long camera sessions, enable the [continuous video overlay](../../../docs/design/fullduplex.md#continuous-video-overlay)
on the backend and start the web server with `--server-camera-history`.
The browser then leaves frames in the Session. Compression reduces the model
input while the server retains the original items. At 1 fps, ten minutes
requires 600 image slots and enough bytes for all encoded URLs.

The overlay sets `duplex_session.model_custom_options.history_camera_timestamps: true`
so Qwen adds Session-relative arrival times to image-only messages in the
model prompt. This setting defaults to false and is independent of the
browser's frame retention. Arrival times include network delays. Client
timestamps and mixed image/text messages stay unchanged.

### Protocol compatibility boundary

Qwen VAD uses `session.update`, 24 kHz PCM16 `input_audio_buffer.append`,
`conversation.item.create` with `input_image`/`input_text`, and `response.create`.
The engine resamples input to Qwen's 16 kHz processing rate. Qwen rejects the
custom `video_frames` field on an append: it answers whole turns, so it has no
audio unit for a frame track to align to. MiniCPM keeps that field for its
native camera protocol, where Stage 0 interleaves frames at unit boundaries.

This is a supported subset, not full OpenAI Realtime API compatibility.
`duplex=1`, `overlap_policy`, `playback.ack`, and `session.close` remain vLLM-Omni
extensions. This demo does not add WebRTC or tool calling.

## Shared host options

The shared entry point can select a profile explicitly:

```bash
python -m examples.online_serving.realtime_web --profile qwen3-turn \
    --backend ws://127.0.0.1:8091 --vad --port 7863
```

This Qwen3 UI profile requires the server-VAD deployment above.

- `--backend` / `--ws-backend`: backend WebSocket origin (not the full `/v1/realtime` URL).
- `--model`: override the wrapper's model name.
- `--manual` / `--vad` / `--semantic-vad`: turn control; manual turns are
  the default. `--vad` uses Silero only; `--semantic-vad` is for `qwen3-turn`
  or `aura-ptt` and needs both Silero and Smart Turn artifacts (see
  [Semantic VAD](#semantic-vad-silero--smart-turn)).
- `--public-realtime-url`: optional browser-visible WebSocket URL; otherwise the
  static host proxies `/v1/realtime` on the same origin.
- `--host`, `--port`: UI bind address and port (default port 7862).
- `--ref-audio`: optional MiniCPM assistant voice override; the server uses the
  model-bundled `assets/HT_ref_audio.wav` when it is omitted. Rejected for
  Qwen3 and AURA.

WebFetch stays off unless `VLLM_REALTIME_WEB_TOOL_WEBFETCH=1` and the tool
profile is `safe`. The private-address check resolves the host once, then the
HTTP client resolves it again, so a DNS rebinding answer can still reach a
private address. Treat that check as best effort.

Microphone and camera access require `localhost` or HTTPS. For a remote backend,
use an SSH tunnel to the UI host or an HTTPS reverse proxy with WebSocket support.
An explicit `wss://` public URL retains its scheme.

## Validation

```bash
node --test tests/examples/test_realtime_web_profiles.cjs
pytest tests/examples/test_minicpmo_realtime_web_server.py \
       tests/examples/test_minicpmo_realtime_web_static.py \
       tests/examples/test_realtime_web_profiles.py
pytest -m cpu tests/model_executor/models/qwen3_omni/test_duplex_plugin.py \
       tests/engine/duplex/test_session_runner.py \
       tests/engine/test_duplex_orchestrator.py
```

These CPU tests cover profile message serialization, VAD terminal/drain ordering,
backpressure, native capture during playback, server config injection, and shared
worklets. Backend regressions cover current audio inclusion in history-based
prompts, delayed playback ACK ordering, and no extra generation during silence
after a completed VAD turn. Hardware acceptance still requires a MiniCPM call
with camera/barge-in and two Qwen turns against each enabled backend, including
speech interruption in VAD mode; simulated tests do not
establish model quality or hardware latency.
