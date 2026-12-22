# vLive

Start a live session with a microphone and the entire main
display on macOS. The user chooses the task at run time.

## Architecture

Choose either path independently. Both use the same Mac application.

| Path | Request flow | Deployment |
| --- | --- | --- |
| Single-model gateway | Mac → Python gateway → one Chat Completions backend | [backends/single_model/](backends/single_model/README.md) |
| Native Duplex | Mac → upstream Duplex service | Existing compatible endpoint |

The [client](client/) owns the connection, media, completed responses and
dispatch. [Endpoint](client/transport.py) selects the tool declarations and
decoder together. [Core](core/) owns device actions, receipts, audio and
safety checks. Neither inference path imports the other. The macOS adapter
lives in [platforms/macos/](platforms/macos/).

## Build the Python Mac client

The application uses Python 3.12, PyObjC and the in-tree vLLM-Omni client.
From the repository root on an Apple Silicon Mac, build a separate candidate.

```bash
uv venv --python 3.12 .local_private/vlive/venv
uv pip install --python .local_private/vlive/venv/bin/python --only-binary :all: -r apps/vlive/requirements-mac.txt
# Point to the checksum-pinned Silero ONNX artifact (see below).
export VLIVE_VAD_MODEL_PATH=/path/to/silero_vad.onnx
bash apps/vlive/run.sh --pin-signing
bash apps/vlive/run.sh --candidate
```

The build checks the [pinned Silero artifact](../../vllm_omni/engine/duplex/vad.py)
and packages it with CPU ONNX Runtime. The default local path is
`.local_private/vlive/models/silero_vad.onnx`. To fetch the pinned revision
with Hugging Face Hub installed, use
`hf download istupakov/silero-vad-onnx silero_vad.onnx --revision 8b14476858ef240c50b3884bb38cc67290c1cc70 --local-dir .local_private/vlive/models`.
Run the built executable with `--check-vad` to verify offline initialization.

This creates a signed bundle in a new private directory. It never replaces
the installed application. The default launcher opens the installed bundle,
which may still be an older version. To open a specific candidate, set
`VLIVE_APP_PATH` to its full .app path before running the launcher. All builds
require the pinned Apple Development certificate and its private key.

[Build code](platforms/macos/build.py) stages the upstream client modules
directly from this checkout with empty package initializers. This avoids
importing GPU model plugins or maintaining a fork of the WebSocket client.
The bundle takes its vLive code from `client/`, `core/` and `platforms/macos/`.
Keep shared contracts in `core/` so the Mac can build without the gateway
or diagnostic modules. Keep generated files outside the source tree.

## Choose a connection

The Mac client selects a protocol from local configuration and verifies
the service capabilities before capture. Model names are display labels.
Only control-capable endpoints may receive tool declarations.

| Connection | Mac settings | Server requirement |
| --- | --- | --- |
| Single-model gateway | `VLIVE_SOLO_PORT` (default 18602), optional `VLIVE_MODEL_LABEL` | Realtime gateway with a trusted model adapter |
| Native continuous observation | `VLIVE_STREAM_PORT` | Text output, model-native turns, independent audio/video and runner KV. Read-only. |
| Native tools | `VLIVE_DECLARED_PORT` | Native Duplex endpoint with declared functions |

Set multiple ports to show multiple choices. The stream is listed first
when configured. Check saved Mac defaults as well as environment variables.
For a native streaming check,
select the stream and start read-only chat. The gateway keeps its separate
turn-based inference and desktop controls.

## Single-model gateway

The bundled example uses Qwen3-Omni for audio, vision, planning and tool
calls. The gateway uses Chat Completions with overlapping audio prefixes
and text output. To use a different model, configure the backend and
[select its adapter](backends/single_model/README.md#add-a-model-or-device-capability).

The gateway uses the in-tree vLLM-Omni `DuplexToolRunner` and
`DuplexClientBase` over an in-process transport. Only completed tool
calls reach the runner. The Mac checks permissions and frame freshness.
A matching device receipt must arrive within 10 seconds. Interruption
cancels pending work but cannot undo an action already posted to macOS.
The client distinguishes posted input, observed system effects, failed
preflight checks and failures with unknown side effects. Only a recoverable
preflight failure with explicit evidence of zero side effects permits one
new plan after a fresh frame. A stale frame, a retry of the unchanged failed
call or a third consecutive identical call pauses execution. System effects
include `space_changed` and `app_frontmost`. Only a separate review can
mark the goal matched.

The gateway receives JPEGs up to 96,000 bytes.
While draining queued PCM, the client can batch up to one 400 ms unit of
already captured audio and skips video. A two-second backlog triggers
recovery with a fresh connection and an empty input queue.

The [gateway](backends/single_model/gateway.py) composes a [session](backends/single_model/session/runtime.py) with a
[model adapter](backends/single_model/adapters/base.py) selected at startup.
The [default Qwen implementation](backends/single_model/adapters/qwen.py) owns its
prompts and response parsing. The session owns prefix inference,
cancellation and action lifetimes. [Tool protocol](core/tool_protocol.py)
checks the original argument string against the Mac's declarations before
JSON normalization. [DesktopTools](backends/single_model/agent/tools.py) adapts completed
calls to the upstream runner and returns the matching device receipt. The
adapter has no access to session state. Run the gateway as a module from
the repository root so both `apps.vlive.backends.single_model` and `apps.vlive.core` resolve.

Frame IDs are `v` followed by a strictly increasing number per connection.
On receipt, the session records the largest frame index already received.
Only a newer image resumes inference. Stale images do not drop PCM in the
same append. The Mac discards queued pre-action images at dispatch.

[Edit contracts](core/desktop/contract.py) bind text edits to the observed selection.
[Verification](core/desktop/evidence.py) compares the actual inference frame
with subsequent frames in memory. For pointer clicks it also checks the
target neighborhood. After a receipt the session allows 2.5 seconds for
a fresh image, then up to 1.1 seconds for delayed change. With Accessibility
permission, the Mac can attach a bounded sample of foreground controls,
geometry, focus role, character count and selection length. Sampling runs
off the audio path. The client discards stale samples on takeover or focus
changes. Legacy control and slider selectors resolve to coordinate clicks.
The [shared element tools](#element-tools) use device-local handles. Missing metadata falls back to
visual input. Some applications expose little useful information.

Structured observations permit a read-only review before another action.
With only visual evidence a visible change may lead to another model
decision first. Weak pixel changes alone never authorize automatic retries.
The review uses the same model, original audio and a before/after image
composed by Omni's `concat_frames_b64`. It has no tools, requires JSON
and has a six-second timeout.

The Mac checks that a positive result references the last posted action
and its own fresh frame. Speech interruption, manual takeover and session
closure cancel pending checks. Each terminal check adds one inference.
The model assessment alone cannot establish task success.

On the GPU host, install this checkout of vLLM-Omni, vLLM and aiohttp
in the same Python 3.11+ environment. In two terminals run

Terminal 1. Skip this step if the model is already served.

```bash
bash apps/vlive/backends/single_model/deploy/backend.sh /path/to/Qwen3-Omni-30B-A3B-Instruct
```

Terminal 2. Run the vLive gateway from the repository root.

```bash
python -m apps.vlive.backends.single_model.gateway --vad client
```

Forward the private gateway at 127.0.0.1:18602 to the Mac. Set
`VLIVE_SOLO_PORT` to that local port when launching the new application.

The Mac runs [streaming Silero](backends/single_model/README.md#streaming-voice-detection)
locally. Use a gateway that accepts client speech markers.
The [gateway scheduler](backends/single_model/session/audio_input.py) receives continuous
16 kHz PCM and display previews at most every 400 ms. During speech it can
run cancellable prefix inference alongside voice detection. After 100 ms of
quiet it can start an early decision. Only a confirmed endpoint after at
least 320 ms of silence permits release for client validation. The Mac
revokes old actions locally on a confirmed speech onset. Continuous speech uses a rolling
30-second audio window. Earlier audio leaves the inference context.
Crossing that boundary does not dispatch actions or disconnect. Optional
transcription splits long input into separate records. A task can use
up to 32 tool receipts. Executable calls last for one attempt. Each next
step waits for a fresh image following a successful device receipt.
This is repeated prefix inference, without native streaming KV reuse.
When the gateway rejects a turn due to unconfirmed input, inference failure,
an invalid call or a device receipt failure, the Mac drops the current draft,
revokes action authority and keeps listening on the same connection. Protocol
and connection failures still leave the session.
Test first in read-only mode, and use reversible tasks for control.

## Live display

Desktop sessions have no elapsed-time or silence limit. Starting capture
requires a user action. [The application](platforms/macos/app.py)
keeps the user's choice separate from individual connections. On connection
or device failure, capture and input pause. Retries back off from one to
15 seconds without an attempt limit. Recovery waits for required permissions
and starts a fresh connection with a new trace ID. Each connection has a fresh transcript file. A resumed gateway continues
media IDs while resetting local action authority. Audio during an outage is lost.
Repeat an interrupted command after reconnection. Stop and window closure
also cancel pending retries. Quitting the app or losing the host still ends
the session. A remote model and tunnel must be available to answer.

1. Start the [gateway](backends/single_model/README.md) or connect to an existing native service, forward its private port and
   configure the connection as described above.
2. On macOS 15.2 or later use `apps/vlive/run.sh` for the installed client.
   For a first installation, pin a development identity as described below.
   Use `apps/vlive/run.sh --agent` to pipe completed replies as JSON (`model_reply`) to
   the local caller. The caller must treat the model's words as unverified.
3. Hide sensitive content, including notifications. Both modes share the
   main display, cursor and microphone when started. The vLive panel itself
   is visible. macOS can require Screen Recording and Microphone consent.
   Read-only chat posts no input. In gateway control mode, pointer actions
   address the entire shared main display, including the Dock, menus,
   other visible windows and System Settings. Keyboard input follows focus. Start
   with reversible tasks. The model can misunderstand a
   request, suggest an unintended action or describe work it never did.
   Click Stop or close the panel to end the desktop session. Manual input,
   including Escape, cancels pending actions while listening continues.
4. Check audio level, packet and frame counts, and
   visible feedback. A posted action alone does not establish task success.

If macOS restarts vLive after granting Screen Recording permission, it
launches the app without the Agent pipe. When stdout points to /dev/null,
the app writes metadata to a private file under `~/Library/Logs/vLive/`.
Relaunch with `apps/vlive/run.sh --agent` to reconnect the pipe. No microphone or full-screen stream starts at launch.

## Where to make a change

| Concern | Owner |
| --- | --- |
| GPU deployment, native audio/video, KV and scheduling | Upstream [Duplex](../../docs/design/fullduplex.md) |
| Model launch scripts | [Gateway backend](backends/single_model/deploy/) |
| Audio packets, bounded text history and tool receipts | [Audio](core/audio/pcm.py), [context](core/context.py) and [protocol](core/tool_protocol.py) |
| Audio turn markers and Silero | [Speech](core/audio/speech.py) |
| Desktop observation, edit checks and effect identity | [State](core/desktop/state.py), [contract](core/desktop/contract.py), [effects](core/desktop/effects.py) |
| Local dispatch authority and frame lifetime | [Client control](client/control.py) |
| Shared live tool vocabulary and model settings | [Tool declarations](core/desktop/actions.py) |
| Capture, user takeover, application focus and OS events | [macOS adapter](platforms/macos/) |
| Bounded video pacing and action freshness | [Frame gate and pacer](client/control.py) |

A foreground change retires the old input target. The client discards its
unsent image and invalidates earlier proposals. The same display stream and
Duplex session continue while waiting for a fresh frame. In single-model
mode WindowServer routes pointer events even without a focused AX window.
Window-bound input in the other modes still requires a verified window.

Coordinates use integer arguments. Each axis runs from 0 to 1000 relative to
the main display, starting at the top left.

| Tool | Argument |
| --- | --- |
| `open_app` | Unique running or installed name or bundle ID |
| `switch_desktop` | `left` or `right` using the macOS Control-arrow shortcut |
| `key` | Physical key or chord with modifiers joined by `+` |
| `type_text` | Unicode text |
| `move`, `click`, `double_click`, `right_click`, `middle_click`, `triple_click` | x y |
| `drag` | x1 y1 x2 y2 |
| `scroll` | Signed line count, positive down |
| `swipe` | Content direction, left, right, up or down |

### Element tools

In control mode the Mac samples the focused window on both routes.
It walks up to 512 nodes with an 80 ms soft budget, visiting at most
128 children per node. The sample can omit controls. It includes up to
three pages of 32 labeled elements, with tree paths, group roles, positions
and available operations. Labels are untrusted application data and may
contain private information. AX handles stay local. The sampler skips
secure text controls and does not request editor values. This does not
redact screen pixels.

The gateway receives the bounded sample and shows page zero by default.
If more pages exist, the adapter can answer one `inspect_ui(page)` request
per decision from the same observation.
Inspection never posts input.
A control ID such as `v12:3` belongs to one frame and expires on takeover,
a target change, eviction or dispatch.

| Tool | Capability required on the element |
| --- | --- |
| `activate_element` | AXPress |
| `focus_element` | Writable AXFocused on an editor |
| `select_element` | Writable AXSelected |
| `expand_element` | Writable AXExpanded |
| `scroll_to_element` | AXScrollToVisible |

Each operation takes a single `control_id`. The client compares the source
and latest observations, then checks the live path, handle, window and
capability again. An AX error never triggers an automatic coordinate click.
A posted action still needs a subsequent observation to verify its effect.
Use the existing pointer and keyboard tools for custom surfaces.

### Application and input checks

Application lookup uses running applications, installed bundle IDs and
case-insensitive names under Applications and System Utilities. A desktop change
requires an adjacent Space and enabled system shortcuts. macOS permissions
and Secure Input still apply.

A live click or drag checks the target region against the latest frame.
An unrelated clock or panel animation can change during generation.
Keys require verified focus. Untargeted scrolling uses the window center
or the display center when the gateway has no focused window. Manual input requires
a new confirmed speech onset before the model can act again. Silero
cannot determine who spoke. Click Stop for a persistent stop.

## Extending the client

- Implement [Device](core/device.py) for another host. Keep OS imports in
  the platform folder. A callback must recheck authorization before each post.
- [Transport](client/transport.py) adapts upstream DuplexClient for media IDs
  and context-only recovery using the public append_audio, resume_context
  and detach methods. A resumed connection requires a rotated token and
  a newer attachment generation.
- [Session](client/session.py) validates completed calls before serial dispatch.
  The Mac uses DuplexToolRunner for result delivery, settlement and batched
  continuation only. Never pass output items to its automatic handlers.
  Desktop execution requires a completed response and a valid observation.
- Extend [actions](core/desktop/actions.py) and the device implementation together.
  Use [tool_protocol](core/tool_protocol.py) to validate the same arguments
  at each boundary. Keep model choices out of device code.
- [Records](client/records.py) delegates bounded history to the same [TaskContext](core/context.py)
  as the server. Preserve the opt-in requirement and never restore tool calls.
  Noise can appear in an enabled transcript log but stays out of task memory.

## Upgrade and handoff

- Keep the installed bundle at `~/Applications/vLive.app`. Use an existing
  Apple Development certificate and private key in Keychain. Run
  `apps/vlive/run.sh --pin-signing` once. With multiple identities set
  `VLIVE_SIGN_IDENTITY` to the full fingerprint for that command.
  Use `--install` for a first install or `--candidate` to build separately.
  The launcher requires the local certificate pin and checks the Apple
  signature against it before opening any build. Launching does not require
  access to the private key. No ad hoc signature is accepted. If the signing identity
  expires or is unavailable, builds stop until it is renewed or replaced.
- Before replacing anything run
  `apps/vlive/run.sh --check-update /path/to/candidate.app`. If the installed
  designated requirement fails, keep the current build, report the failure
  and agree on a migration before replacing it. Never reset permissions
  as a routine update step. Installation refuses to overwrite an app.
- The launcher reports the running app's accessibility
  status. Do not claim readiness until the user-authorized microphone,
  shared display and one reversible control action with observed feedback
  have all been checked. Record failures and report each blocker immediately.

## Local controls

In control mode, ordinary mouse movement also revokes the current grant.
This is temporary. New speech can grant authority again. Use Stop to end
the session. With global monitoring available, two separate Escape presses
within one second in another app also stop the session. These events are
observed, not swallowed. The foreground app can receive both keys.

Keyboard input requires the same focused Accessibility element as the
captured frame. An unavailable focus can block input. Selected Command
shortcuts and recognized Send, Pay and Delete controls stop automation
for manual completion. This limited label and shortcut check cannot infer
the meaning of arbitrary coordinates, custom controls, or plain Return.
It is not a general approval system. Use read-only mode for sensitive work.

Gateway traces now default to metrics when a directory is configured.
See [trace settings](backends/single_model/README.md#private-model-and-device-traces).
This does not disable Mac transcript logging or the upstream service's own logs.

## Input and actions

- A persistent ScreenCaptureKit SCStream requests up to 15 Hz with the long
  edge capped at 896 pixels. Only complete buffers are accepted. A single
  pending buffer is replaced before JPEG encoding, preserving the capture
  timestamp across encoding and takeover. Idle notifications do not refresh
  an old frame. The display stream stops when the session exits.
  The client holds one unsent image and replaces it as new frames arrive.
  The gateway uses the joint frame budget above. Native independent
  streams send frames at 150–1200 ms intervals.
  The actual capture, send and inference rates can all differ.
- PortAudio via sounddevice supplies mono 16 kHz PCM16 every 20 ms.
  AVFoundation handles microphone permission. The client normally sends
  one packet per append and batches backlog up to a unit boundary. At 100 ms of queued
  audio the sender drains PCM first and retains only the latest pending image.
  A full 2 s queue retires the connection. Stopping cancels unsent work.
  Inspect the ordered sent packet IDs in the trace.
- The device executor runs serially while the client continues receiving
  model events and streaming media. Multiple calls in a response share the
  initial screen reference. After each dispatch the client waits up to three
  seconds for a newly sent frame and checks positional targets against the
  original image. A failure, takeover or change of focus retires the rest
  of the batch. The model can plan again on a subsequent observation.

## Tool transports

Use [direct tools](core/desktop/actions.py) for the gateway.
The initial session update selects a transport. The client checks the
server capabilities before capturing media.

- **Declared functions.** Set `VLIVE_DECLARED_PORT` to a local forwarded
  endpoint before launching. This requires a native Duplex service accepting
  independent audio and video, text output, `tool_mode=declared`, and all
  declared functions. The model chooses the calls. Ordinary text has no
  execution authority on this transport. A turn-commit service requires a
  different session adapter even if it supports function calling.

Native device calls require an endpoint that echoes the consumed
video event ID as `response.created.frame_id`. Missing, unknown or revoked IDs
cannot authorize an action. A standard service without that extension can
still return text. The client clears frame authority on interruption or
observed focus changes.
Revocation cannot undo events already posted to macOS.

For native calls the client correlates completed items by call ID and sends
`function_call_output` in the same session. A dispatch receipt does not prove
task success. Only services requesting `client_response_create` receive an
explicit continuation after pending responses and tool batches drain.
`tests/apps/vlive/run_mac_checks.sh` exercises these events with an in-memory
transport. Model invocation and live desktop outcomes require separate tests.

## Check a run

Use the printed trace path after stopping. Traces stay under
`.local_private/vlive/`. They include timing, target and action metadata.
They omit raw media, transcript deltas and session tokens.

### Task memory and transcription

Single-model control uses the same model to transcribe speech and keeps
task context in memory even with both disk settings off. This adds an
audio-only request. Chat only requests transcription when logging is enabled.
For persistent context in single-model control mode, enable both settings
before launching the installed app.

```bash
defaults write org.vllm.vlive.prototype VLIVE_TRANSCRIPT_LOG -bool true
defaults write org.vllm.vlive.prototype VLIVE_TASK_MEMORY -bool true
```

The Mac saves up to 12 turns in a private plaintext file at
`~/Library/Application Support/vLive/Memory/solo-<port>.json` with mode
0600. It retains up to 160 characters per utterance, the application, last
tool kind and outcome when available. Up to six previous turns enter a
model request as untrusted context. No audio, frames, arguments or live
calls are restored. Stop the app and delete the corresponding file to
forget its history. Disable `VLIVE_TASK_MEMORY` before reusing a port for
a different backend or user. A shared port identifies a profile, not a
person. Transcript logs are separate and require separate deletion.

Recognition starts after 100 ms of quiet in memory mode. A resumed
utterance invalidates speculation. The adapter uses the current transcript
alongside the audio, which may increase latency. Classification errors can
suppress a request or allow an unintended action. Review traces distinguish
device phase, observation availability and the number of steps included in
completed inference. Those counts cannot establish model understanding.

To save gateway transcripts to disk, run
`defaults write org.vllm.vlive.prototype VLIVE_TRANSCRIPT_LOG -bool true`
before opening the installed client. Use `false` to disable future logging.
This applies to both chat and control. The configured model adapter
transcribes each detected utterance asynchronously in a separate
audio-only request without tools. This adds inference load and recognition
can be wrong. The client stores the returned text verbatim in private
plaintext files under `~/Library/Logs/vLive/Transcripts/<trace_id>.jsonl`
(mode 0600). These persist until deleted. Avoid dictating secrets.
Join on `trace_id` and `voice_packet` in the `response.created` trace row,
then on `response` for dispatch and device feedback. No audio is written
by this logger. Log failures, invalid responses, backlog or disconnects
can leave gaps. A `transcription` event reports the save status.

## Offline tests

For deterministic checks without a model, system input, capture or a window,
run the following from the repository root. The offline check uses the same
client sources as the bundle. The full suite needs the server dependencies.

```bash
uv pip install --python .local_private/vlive/venv/bin/python pytest
VLIVE_PYTHON=.local_private/vlive/venv/bin/python bash tests/apps/vlive/run_mac_checks.sh --offline
python -m pytest -o addopts='' --confcutdir=tests/apps/vlive tests/apps/vlive -rs
```

The in-memory runner tests require vLLM and vLLM-Omni. Verify they actually
run in the serving environment before changing the tool adapter. A skip
does not establish runner compatibility.
