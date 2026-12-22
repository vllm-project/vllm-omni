# Single-model gateway

The gateway sends growing audio prefixes to one Chat Completions backend.
It exposes a Realtime socket to the Mac and uses the upstream wire codec
and tool runner. It requires no native Duplex server or visual planner.

Run commands from the repository root. [deploy/backend.sh](deploy/backend.sh)
sets defaults for the upstream CLI. Skip it for an existing compatible model.

## Python modules

Launch the gateway with `python -m apps.vlive.backends.single_model.gateway` from the checkout
root. Include both `apps/vlive/backends/single_model/` and [core/](../../core/) when deploying
the gateway. The client and gateway use the same [PCM contract](../../core/audio.py),
[text history](../../core/context.py) and [tool protocol](../../core/tool_protocol.py).

| Component | Responsibility |
| --- | --- |
| `gateway.py` | Gateway configuration, Realtime validation, upstream HTTP client and session composition |
| `runtime.py`, `audio_input.py` | Connection, audio turn boundaries, cancellation and frame delivery |
| `task_context.py`, `task_state.py` | Model contract, observations, task facts and review results |
| `interruption.py` | Revocable execution state, turn ownership, task revisions and pending transcripts |
| `agent_loop.py` | Decision scheduling, wait limits and conditions for acting on a proposal |
| `dispatch.py`, `review.py` | Argument validation, receipt processing and post-action observation |
| `omni_memory.py`, `resume.py` | Visual history and reconnects using the upstream context ledger and session attachment registry |
| `adapters/base.py` | Adapter selection, isolated input snapshots, optional capabilities and result normalization |
| `adapters/qwen.py`, `adapters/qwen_speech.py` | Qwen prompts, message formatting, transcription, tool parsing and read-only review |
| `journal.py` | Private event traces and correlation of model requests with turns |
| `desktop_tools.py` | Bridge to `DuplexToolRunner` and the upstream `ToolCallLedger` |
| `verification.py` | Frame comparison and action evidence |

## Task lifetime and authority

A session owns one active or paused task. A voice turn can start a task,
revise it, resume it, ask a question or stop it. On speech onset the Mac
revokes the old input grant. The gateway cancels outstanding work and
invalidates pending entries in the [upstream call ledger](../../../../vllm_omni/engine/duplex/session/tool_calls.py).
Transport acceptance says a receipt was consumed. Its device status and
the later task verdict are separate facts.

Only final speech can commit a new goal. An amendment retains the original
words, earlier amendments and observed progress. Predictions from the prior
goal are dropped. An explicit correction may wait for an unfinished earlier
transcription. A stop or manual takeover discards the task. No task state
restores an old tool call or carries authority across reconnection.

A device action must be a declared function. The model can also ask a
question, request a newer frame (two waits per attempt) or propose completion.
An initial completion proposal goes to a separate read-only call with the
same model. A post-action review can supply completed and remaining
milestones and a next step. These fields enter the next decision as data.
Only a new, validated function call can authorize another dispatch.
A device timeout with unknown side effects never authorizes automatic retry.

An attempt allows 32 actions, 48 actionable decisions and 180 seconds
from the first actionable decision. The last action can still receive a
read-only review. A changed focus or a late device fact invalidates a
pending action proposal. One refresh is allowed. An interrupted action
is compared by tool and normalized arguments across revisions. Late
receipts add facts only. Only confirmed non-execution releases that guard.
A short acknowledgement can resume a pending pre-action decision after
a fresh frame. An explicit pause requires a new instruction.

The acting context keeps up to four recent call/result pairs within
12,000 characters and summarizes older receipts with their failure phase.
Goal and amendment text over 4,096 characters triggers clarification.
These limits apply to the projection, not the optional private trace.

The implementation draws on [SGLive's revision test](https://github.com/sgl-project/sglang-omni/blob/cb19f90d9f921019a196bdb86a55df011d6e71a4/examples/sglive/tests/test_revision_prompt.py#L12-L42),
[openSkydive's steering rules](https://github.com/ThinkFlowLab/openSkydive/blob/98539708f9bcc538c2fb41ce56a10cc2f9a267e7/bridge/openskydive_bridge/live_brain.py#L161-L166),
[MiniSkydive's plan handoff](https://github.com/MiG-NJU/MiniSkydive/blob/d9555039c860867c6fe27537c10f096ded5e666f/src/skydive_agent/agent/runtime.py#L1149-L1157)
and [Freefall's command invalidation](https://github.com/colonelpanic8/freefall/blob/bc6cfdefedaa36554bd0c7927ee2109303499f10/src/session.rs#L1155-L1164).

The [turn tests](../../../../tests/apps/vlive/test_agent_loop.py) drive the
packet reader with scripted choices. The [wire tests](../../../../tests/apps/vlive/test_private_trace.py)
run the gateway over WebSocket with an HTTP model stub and simulated device.
They require the engine dependencies and never actuate a desktop.

## Connect a compatible model

An existing endpoint must support audio and image input, structured tools,
JSON responses, and the selected adapter's chat template. For the bundled
profile use a local Qwen3-Omni Instruct checkpoint or a model ID.

Backend host, terminal one. Skip if serving an existing model.

```bash
MODEL=/path/to/checkpoint VLIVE_MODEL_PORT=18601 bash apps/vlive/backends/single_model/deploy/backend.sh
```

Backend host, terminal two. The gateway defaults to Silero. Use the served
name from the backend. For a fresh installation, put the pinned ONNX file
in the local Hugging Face cache once on the gateway host.

```bash
python - <<'PYTHON'
from huggingface_hub import hf_hub_download
from vllm_omni.engine.duplex.vad import SILERO_VAD_FILENAME, SILERO_VAD_REPO_ID, SILERO_VAD_REVISION
hf_hub_download(SILERO_VAD_REPO_ID, SILERO_VAD_FILENAME, revision=SILERO_VAD_REVISION)
PYTHON
python -m apps.vlive.backends.single_model.gateway --upstream http://127.0.0.1:18601 --model vlive-solo --port 18602
```

Mac, after building the app and privately forwarding the gateway port.

```bash
VLIVE_SOLO_PORT=18602 VLIVE_MODEL_LABEL="My model" bash apps/vlive/run.sh
```

The gateway binds to loopback. Use a trusted private endpoint because
requests include microphone audio, display images, and optional history.
Check the gateway with `curl -f http://127.0.0.1:18602/health` and run a
read-only session before enabling desktop control. A healthy HTTP process
alone cannot prove model compatibility.

| Configuration | Scope |
| --- | --- |
| `MODEL`, `VLIVE_MODEL_NAME`, `VLIVE_MODEL_PORT`, `VLIVE_HOST` | Checkpoint, served name, backend port and bind address |
| `VLIVE_TOOL_PARSER`, `VLIVE_CHAT_TEMPLATE` | Backend parser and optional Jinja file |
| `VLIVE_MAX_MODEL_LEN`, `VLIVE_MAX_NUM_SEQS`, `VLIVE_GPU_UTILIZATION` | Resource limits. The launcher forwards extra vLLM arguments |
| `VLIVE_UPSTREAM`, `VLIVE_MODEL_NAME`, `VLIVE_GATEWAY_PORT` | Gateway upstream base URL, served name and loopback listener |
| `VLIVE_APP_PATH`, `VLIVE_SOLO_PORT`, `VLIVE_MODEL_LABEL` | Installed Mac bundle, forwarded gateway port and display label |

### Streaming voice detection

The [audio scheduler](audio_input.py) uses vLLM-Omni's
[SileroStreamingVAD](../../../../vllm_omni/engine/duplex/vad.py). The
[session](runtime.py) accepts continuous 20 ms PCM packets and sends
speculative audio prefixes to the model while one CPU worker scores the
same stream in order. The detector retains incomplete 32 ms frames. A
preview cannot dispatch a tool or consume a receipt. Silero confirms
onsets, guides interruption and ends a turn after at least 320 ms of
silence. The gateway can start a cancellable prediction after 100 ms of
quiet. Clearing input or skipping packets discards partial frames. The
gateway rejects a detector backlog above two seconds to avoid stale work.

The Mac retains its independent energy-based veto. Replies carry the
corresponding local packet number so a stale decision cannot acquire a
new grant. This gateway still uses repeated Chat Completions prefixes.
The native Duplex service has its own turn policy.

The shared ONNX backend verifies the upstream checksum. For offline
deployment set `--vad-model-path` or `VLIVE_VAD_MODEL_PATH` to that file.
With no explicit path the upstream provider can also use the optional
`silero-vad` package. Startup fails if Silero is unavailable. Explicitly
select `--vad energy` or `VLIVE_VAD=energy` for the legacy energy detector.
Check `session.capabilities.vlive_vad` in the handshake. The gateway owner
selects the detector. The socket's `turn_detection` setting stays null.

### Memory and reconnects

For the single-model gateway, enable the Mac transcript and task-memory
settings described in the [client guide](../../README.md). The Mac restores
up to 12 text turns. The gateway sends the six most recent eligible turns
and earlier visual reviews as untrusted context. A change in a source
revision invalidates dependent summaries. The visual store keeps at most
12 reviewed thumbnails in RAM, with groups of three reviews combined
without a second model request. These are historical model observations.
A new action requires a new observation on the active connection.

The Mac requests `context_resume: true` in `session.update`. A gateway
advertising that capability issues a private `resume_token`. Reconnect to
the same gateway and send `session.resume` first, with the session ID,
token and `last_received_server_event_seq` set to zero. Accept only the
same session ID with a rotated token and a higher attachment generation.
Continue the independent audio and video counters. Keep the token out of
logs and disk. No events, unfinished media, pending tools or device
permissions are replayed.

Each gateway process holds up to 16 detached sessions for 30 seconds.
An explicit `session.close` retires the session. After expiry, rejection
or a gateway restart, the Mac listening loop can open a new session with
its local text history. Route retries to the same process for continuity.
The gateway uses the Omni transport registry with a fresh inference and
tool runtime on each connection. It does not restore Chat Completions KV.

### Add a model or device capability

Implement [ModelAdapter](task_context.py) in an installed Python package.
Select it with `--adapter package.module:Adapter` or `VLIVE_ADAPTER` at startup.
The gateway loads only the selected implementation. [QwenAdapter](adapters/qwen.py)
is the default. Its explicit path is
`apps.vlive.backends.single_model.adapters.qwen:QwenAdapter`. The gateway
also accepts the previous `apps.vlive.backends.single_model.qwen:QwenAdapter`
setting. Only the operator can select this trusted Python code.
The constructor receives an async function taking a Chat Completions
request and returning one choice. Keep prompts, media encoding and response
parsing in the implementation.

[SessionModel](adapters/base.py) gives the adapter a snapshot of the observation,
history and available tools. It adds frame-specific controls when the device
declares `click`. The session keeps the original declarations for validation
and owns interruption, dispatch, retries and completion. The three required
async methods are listed below.

1. `transcribe` returns a transcript and optional model classification.
   In memory mode only a request can release a decision. Fragments remain
   available as context and prompt for clarification. Noise supplies no context.
   The Qwen adapter distinguishes action requests, questions, stop requests
   and requests that depend on context in the same transcription pass.
   Intent is local to the current utterance and grants no device permissions.
   A question first receives no tools. An explicit `action_request` can
   request one fresh decision on a misclassified imperative. A stop bypasses planning.
2. `decide` consumes the current audio, frame, optional structured controls,
   previous context and paired steps. Return a message or one declared
   structured call. The Mac remains the final authority for dispatch.
   Qwen receives native function declarations without competing JSON
   examples on the first action decision. Only a missing-call correction
   adds examples for asking, waiting, finishing or reporting a blocker.
   For an explicit action with no steps, the adapter can report a blocker
   (clarification, confirmation, unavailable capability or visible goal).
   Otherwise an ordinary text reply gets one correction attempt shared
   with argument validation. A second text reply ends as a zero-step
   blocked task. The gateway never interprets prose as a device command.
3. `review` consumes the observation and returns a `Review` with evidence
   and optional milestones. Legacy state and evidence pairs are supported.
   Only an explicit continuation on an eligible observation may reopen
   planning. Keep this check free of tools and assistant drafts.

Two async extensions are optional. With an eligible adjacent utterance,
`transcribe_context(pcm, classify, previous)` can use its words to resolve a
fragment. Otherwise the session calls `transcribe(pcm, classify)`.
`check_visible(request)` can examine a zero-action completion proposal.
Without this check the proposal stays unverified. Both review methods
receive an empty tool list and return a [Review](task_state.py).

### Speech, target identity and completion

The [speech decoder](adapters/qwen_speech.py) maps a single model intent to the existing
transcription fields. It accepts older two-field classifications. Feedback
does not enter the action planner. A continuation can use at most 160
characters of an unexecuted adjacent utterance. Speech must restart within
1.5 seconds and the continuation must end within 5 seconds of the earlier
speech. A manual takeover or a packet gap clears this context. An old
transcription never delays a stop.

[DesktopState](../../core/desktop_state.py) assigns each observed target a
frame-local ID such as `v12:3`. The device may supply its accessibility
tree path. Identical targets are collapsed. Same-name controls at different
positions retain distinct IDs. The gateway resolves `click_control` and
`set_position` against the source frame and rechecks the target on the
latest observation. Unique labels remain valid for older callers. A
structured `click` accepts either coordinates or a single control selector.
Mixed selectors and stale IDs fail validation. Only the declared coordinate
call reaches the legacy device executor.

A review without an action cannot report successful execution. For a
positive result the session requires a new observation, consumed receipts,
an eligible effect and a consistent task revision. A change outside the
pointer target cannot establish a hit. The client independently checks its
local action and frame IDs before displaying a positive result.

### Extending device tools

Declare new device tools in the platform adapter with flat required
integer or string fields. Extend its decoder and executor. Ordinary posted
input uses the default receipt. Additional evidence types require matching
validation in the wire contract and Mac review anchor. Validate a new adapter
with [the runtime tests](../../../../tests/apps/vlive/test_runtime.py) and
the runner and WebSocket tests in
[test_desktop_tools.py](../../../../tests/apps/vlive/test_desktop_tools.py).

### Private model and device traces

Set `VLIVE_TRACE_DIR` on the gateway to a private directory before startup
to enable full recording. Unset it to disable recording. Use a dedicated
owner-only directory (0700) outside the checkout. Each connection creates
a separate 0600 JSONL file named with its timestamp, session ID and random
suffix. A reconnect keeps the session ID and changes the attachment generation.
The client event `open.session` identifies the corresponding gateway files.

The files contain actual model inputs, including speech, screenshots,
history, control labels, tools and prompts. They also contain model replies
and device arguments, which may include sensitive text. Keep them private
and remove them when diagnosis is complete. There is no automatic expiry.
HTTP headers and session resume credentials are excluded.

1. Match `model_request` and `model_response` on `request_id`. Their `body`
   strings preserve the complete HTTP payloads. Parse JSON bodies once more
   to access messages, audio, images and choices. Inspect `model_error` for
   interruptions or failures. The stage is transcribe, decide or review.
2. Match `decision.span` to `tool_proposed.decision_span` to compare raw
   model calls with validated device arguments after control resolution.
   A proposal alone does not establish execution. Check `outbound` for
   the wire response, then `inbound` for the original device output.
3. Join `tool_result` on response ID and call ID, then inspect the final
   outbound response metadata for steps, feedback consumption and state.
   Look for stale replies, cancellation and validation failures separately.
4. Check for contiguous sequence numbers and a final `trace_end` with
   `lost=0`. A missing footer or a nonzero loss count means the recording
   may be incomplete. Disk writes run off the event loop with a bounded queue.
