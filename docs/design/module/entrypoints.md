---
title: Entrypoints and Serving Boundaries
kind: module
status: draft
architecture_state: current-plus-in-flight
owners:
  - "@alex-jw-brooks"
  - "@linyueqian"
  - "@NickCao"
  - "@wuli666"
document_stewards:
  - "@hsliuustc0106"
  - "@Gaohan123"
  - "@david6666666"
required_reviewers:
  - "@tzhouam"
  - "@herotai214"
  - "@yenuo26"
  - "@NickCao"
primary_code_paths:
  - vllm_omni/entrypoints/omni.py
  - vllm_omni/entrypoints/async_omni.py
  - vllm_omni/entrypoints/async_omni_base.py
  - vllm_omni/entrypoints/omni_base.py
  - vllm_omni/entrypoints/duplex_omni.py
  - vllm_omni/entrypoints/cli/**
  - vllm_omni/entrypoints/openai/**
  - vllm_omni/entrypoints/openpi/**
  - vllm_omni/entrypoints/positronic/**
  - vllm_omni/entrypoints/robot/**
  - vllm_omni/entrypoints/websocket.py
  - vllm_omni/entrypoints/serve/utils/realtime.py
  - vllm_omni/engine/realtime/**
  - vllm_omni/entrypoints/client_request_state.py
  - vllm_omni/entrypoints/stage_utils.py
  - vllm_omni/entrypoints/utils.py
  - vllm_omni/entrypoints/duplex/**
  - vllm_omni/clients/**
  - vllm_omni/protocol/**
primary_path_exceptions:
  - path: vllm_omni/entrypoints/openai/errors.py
    owner: error_contracts.md
  - path: vllm_omni/entrypoints/duplex/**
    owner: ../fullduplex.md
  - path: vllm_omni/entrypoints/openai/realtime/duplex/**
    owner: ../fullduplex.md
  - path: vllm_omni/entrypoints/duplex_omni.py
    owner: ../fullduplex.md
  - path: vllm_omni/clients/**
    owner: ../fullduplex.md
related_code_paths:
  - vllm_omni/errors.py
  - vllm_omni/inputs/**
  - vllm_omni/outputs/**
  - vllm_omni/engine/omni_engine_base.py
  - vllm_omni/engine/async_omni_engine.py
  - vllm_omni/engine/duplex_omni_engine.py
  - vllm_omni/config/**
  - vllm_omni/deploy/**
depends_on:
  - input_output_modality_contracts.md
  - error_contracts.md
  - engine_orchestration.md
validation_paths:
  - tests/protocol/**
  - tests/entrypoints/test_omni_entrypoints.py
  - tests/entrypoints/test_async_omni.py
  - tests/entrypoints/test_async_omni_pause_sleep_routing.py
  - tests/entrypoints/test_duplex_omni.py
  - tests/entrypoints/duplex/**
  - tests/engine/test_duplex_import_boundary.py
  - tests/entrypoints/positronic/**
  - tests/rl_rollout/**
  - tests/entrypoints/openai_api/test_duplex_api_server.py
  - tests/entrypoints/test_serve.py
  - tests/entrypoints/test_stream_finish_reason.py
  - tests/entrypoints/openai/**
  - tests/entrypoints/openai_api/**
  - tests/e2e/online_serving/**
upstream_refs:
  - vllm.engine.protocol.EngineClient
  - vllm.entrypoints.openai/**
  - vllm.entrypoints.serve/**
  - vllm.renderers/**
  - vllm.v1.engine.exceptions/**
invariant_namespace: ENTRY-INV
last_reviewed: 2026-08-07
last_verified_commit: 3d7fc3b9ba3cac88d579d4dc35b78b0b641675fc
---

# Entrypoints and serving boundaries

Entrypoints translate offline, CLI, and serving requests into stable engine
operations and translate engine outputs into public responses.

`AsyncOmni` explicitly rejects the process checkpoint methods exposed by newer
vLLM `EngineClient` versions (`checkpoint_prepare`, `checkpoint_restore`, and
`checkpoint_state`). This keeps ordinary serving instantiable without claiming
checkpoint support. All three raise `NotImplementedError` before accessing or
changing stage state; sleep and weight-transfer APIs retain their own contracts.

The `/v1/realtime` WebSocket is mounted by `entrypoints/openai/realtime/api_router.py`.
Its dispatcher selects the session handler before accepting the socket.
Native duplex sessions use `openai/realtime/duplex` for transport and
`engine/duplex` for the session runtime. Model-specific decisions, prompts and
output parsing belong to the model plugin, as in
`model_executor/models/joyai_vl_interaction/duplex`. See the
[full-duplex design](../fullduplex.md) for the plugin contract.

## Contract status

This document describes current entrypoint responsibilities plus the boundary
under review in the open roadmap
[#5227](https://github.com/vllm-project/vllm-omni/issues/5227) and helper-move
PR [#5453](https://github.com/vllm-project/vllm-omni/pull/5453). In-flight
helper locations are not treated as current paths.

## Server assembly and route ownership

`openai/api_server.py` builds the app, initializes services for the selected
engine and mounts routers in order. Duplex and all-diffusion engines have
dedicated initializers. An all-diffusion pipeline can split text encoding and
denoising across stages. Only engines without a task query default to
`generate`. An empty task set from a speech deployment stays empty.
Chat on a duplex deployment checks both the model's capability and the
generation task recorded on the application state.

| Request family | Owner under `entrypoints/openai/` |
| --- | --- |
| Chat and batch chat | `chat/api_router.py`, with streaming in `chat/streaming.py` and diffusion in `chat/diffusion.py` |
| Speech, voices and audio generation | `speech/api_router.py`, with voice storage and discovery in `speech/voices.py` |
| Image generation, editing and segmentation | `images/api_router.py` |
| Video generation and analysis | `video/generation/api_router.py` and `video/analysis.py` |
| Streaming video input and output | `video/streaming.py` |
| RL rollout sessions | `rollout_router.py` |

Image generation starts with each diffusion stage's defaults, merges
`extra_params`, then applies explicit model options. A supplied sampling
grid must be a nonempty list of finite numbers.
Multi-stage image edits accept ordinary input images and reject separate
`mask_image` and `reference_image` roles before loading media.

A streaming chat choice records which requested modalities have finished.
It ignores later output from a finished modality, including repeated audio
packets, while other choices and modalities can continue.
The last modality supplies a single terminal reason, preserving text truncation
and tool calls. If the engine omits a modality, the stream emits any pending
terminal reason at exhaustion. Each choice tracks completion independently.

The streaming audio metrics use the external request ID to find the matching
engine request. The engine indexes requests by an internal ID with a unique
suffix. The first audio packet identifies the stage and replica used to
report continuity when the stream ends.

## Realtime session ownership

A duplex deployment serves native duplex by default. Explicit `duplex=1`
requires that handler. An unavailable native handler returns `unsupported`
and closes with code 1008. The multi-worker guard runs before native session
admission. With `duplex=0`, or by default on a turn-based deployment, the
dispatcher uses `openai/realtime/registry.py` to check Hy-SimulMT, Ming3
and the ordinary turn handler in that order. A session-only deployment has no chat-backed turn service.
See the [serving guide](../../serving/README.md) for client selection.

The selected handler owns the handshake and cleanup. A turn connection
cancels outstanding generation and transcription on disconnect. A resumable
duplex session can detach and later replay events on a new connection.
Their lifetimes stay independent. The turn and Ming3 handlers share 24 kHz
PCM16 audio helpers. Duplex input keeps its own negotiated format and
model-specific conversion through `protocol/duplex`.

Turn and duplex share server-side voice activity detection and semantic
turn detection in `engine/realtime`. The original `engine/duplex` module
paths re-export those implementations. The startup wait lives in
`entrypoints/serve/utils/realtime.py`. Native warmup probes and session
scheduling remain with duplex. Live and Realtime share PCM16 decoding in
`protocol/realtime/audio.py` and retain separate output encoding and session
state.

Hy-SimulMT Realtime serving uses a negotiated replacement-hypothesis extension
on `/v1/realtime`, selected only for `HYV3SpeechForCausalLM`. The transport owns
PCM validation, acknowledgements and serialized WebSocket delivery; the
streaming controller owns admission and lifecycle. The model-serving adapter
uses the existing speech prompt interface, renderer and engine abort API.
See [the wire guide](../../serving/hy_simulmt_realtime.md) for configuration,
revision events and a client example.

This document owns offline API semantics, CLI and serve composition,
supported OpenAI-compatible routes, request validation and normalization,
response conversion, streaming/session behavior, and engine handoff.

An explicit model revision applies to startup prefetch and pipeline discovery.
In Hugging Face offline mode, these steps use the cached snapshot for that
revision.

`AsyncOmni.generate(priority=...)` forwards the value when creating a
stage-0 AR request, including the first ADD for streaming input and the
terminal ADD for an empty stream. The stage's scheduling policy determines
how that value is used; cross-stage priority propagation is outside this
entrypoint guarantee.

The Audio Generate request model rejects non-finite values in the top-level
`audio_length`, `audio_start`, and `frame_rate` fields, including a non-finite
end time derived from finite start and length values, before engine submission.
Duration limits specific to a model remain the pipeline's responsibility.

The serving composition removes inherited `/tokenize`, `/detokenize`, and
optional `/tokenizer_info` routes when no tokenization handler is configured
(including pure diffusion mode). These endpoints return HTTP 404 and are absent
from OpenAPI in that mode; configured handlers retain upstream vLLM routing.

The server uses the deployed model's generation tasks to initialize its speech,
audio generation, and video handlers. Unsupported speech and audio generation
requests return HTTP 404, and unsupported image and video generation requests
return HTTP 503 before reaching the engine. Diffusion image models also support
image generation through Chat Completions. Segmentation and depth routes check
their own model capabilities.

When a Chat Completions audio stage finishes without a waveform, a parsed
tool call on the same choice can still be returned without audio. This
applies whether the audio or text stage finishes first. A call on another
choice cannot excuse missing audio. A non-streaming reply without a call
still reports missing audio unless the stage explicitly skipped generation.
Streaming can receive empty chunks before the first audio samples arrive.

Image and video generation expose asynchronous jobs at `/v1/images` and `/v1/videos`. The synchronous endpoints remain `/v1/images/generations` and `/v1/videos/sync`. Both job APIs require a single API worker because `stores.JOB_STORE` and `stores.JOB_TASKS` are process-local. Each route checks the job type before accessing a record. Lists filter by type before pagination. Video continuation rejects image jobs and unfinished video jobs. With a configured latent cache directory, a persisted clip and its completion marker can supply a continuation source after a restart.

`generation_jobs.py` handles registration and rollback, status updates, errors, pagination, downloads, and deletion. Diffusion scheduler admission marks a job `in_progress`. Image pipelines without admission events mark it when generation starts. `images/jobs.py` handles image lifecycle events and saves the synchronous response as JSON, an image file, or a ZIP archive. Video generation handles encoding, upload cleanup, metrics, and optional LiDAR output. Jobs reach `completed` and 100% progress after all output writes finish.

Cancellation waits for pending writes before removing partial files. Deletion rechecks the job after the engine abort in case generation finished meanwhile. If the engine cannot confirm cancellation, active image jobs remain available for a DELETE retry (HTTP 409). Video jobs retain best-effort cancellation. The storage expiration callback removes records for expired files. If cleanup of a video's persisted latents fails, it retains the failed record for a deletion retry. Restarting the server clears all in-memory job records.

Diffusion pipelines can declare additional output modalities alongside their
default output. LingBot Video serves both images and videos; its image requests
must set `num_frames=1` to override shared video defaults. LingBot World retains
video-only serving capabilities because it requires causal multi-frame blocks.

An optional `--video-output-warmup` request runs through the streaming video
handler before HTTP serving starts. The frontend owns request validation,
draining generation and encoding, and the startup deadline. It does not expose
`/health` or admit traffic until that request completes successfully. Failure
aborts the internal request and unwinds engine startup. The request explicitly
supplies model-specific inputs and a finite frame count; playback pacing is
rejected because there is no player. Omitting the option skips this warmup.

When `--api-server-count` is greater than one, the serve composition root
starts the frontend process manager while a parent-owned `StageRuntime`
launches the shared local stage engines. Each frontend receives only its own
stage-client channel configuration and does not launch or retire backend
processes. CLI validation rejects unsupported distributed, diffusion,
fault-tolerant, elastic-EP, Ray, and runtime-LoRA combinations before startup.

`DuplexOmni` supports an optional session-only process runtime. See
[process runtime usage, ownership, and limits](../../serving/full_duplex_api.md#run-the-duplex-runtime-in-a-separate-process).

Ming3's default single-stage speech pipeline carries its model decode-limit
decision with the final audio chunk. The speech adapter rejects capped output
through the existing JSON or SSE error envelope, naming `max_new_tokens` and
the split-input alternative. Without that marker, Ming3 leaves the cutoff reason
unknown and omits the truncation flag. These deterministic failures do not trigger seed retries;
natural stop-head endings remain successful. Raw audio streams cannot add a
terminal JSON message after audio bytes have begun.

It does not own configuration precedence, cross-stage routing, stage
placement, payload implementation, or semantic error classification.
`entrypoints/openai/errors.py` is an explicit primary-path exception owned by
`error_contracts.md`.

It also owns `vllm_omni/protocol/**`, the shared wire codec promoted by RFC
[#6592](https://github.com/vllm-project/vllm-omni/issues/6592) P0a. It follows the three tiers
`docs/serving/realtime_duplex_api.md` already defines. `protocol/realtime/**`
is Tier 1, identical to OpenAI: 30 server events, 10 client commands, their
typed fields and pure wire rendering, audio-format negotiation,
conversation-item rules and the error-envelope shape. `protocol/duplex/**` is
Tier 2 (OpenAI names carrying vLLM-Omni extensions, each a subclass of its
Tier 1 twin declaring only what it adds) and Tier 3 (ours alone, including our
error-code vocabulary), kept separate so a GA-only consumer is not handed a
vocabulary its clients never send. That package sits
outside `entrypoints/` on purpose --- the engine depends on it, so it belongs
to neither layer --- but deciding what a Realtime client may put on the wire is
this document's subject, and the same reasoning already places
`vllm_omni/errors.py`, `inputs/` and `outputs/` under contract documents rather
than under a consumer.

Turn-based Realtime uses the shared session, item and speech events and
error fields directly. Its SDK models still validate client events and
serialize generated response deltas. Duplex uses the extended vocabulary
through `protocol/duplex`. The codec may not import engine, entrypoint or
model code. `tests/protocol/realtime/test_protocol_import_boundary.py`
enforces this rule.

## Candidate invariants

These identifiers are proposals while the document is `draft`.

### ENTRY-INV-001: Entrypoints adapt but do not orchestrate

**Rule:** Entrypoints MUST NOT implement cross-stage routing or stage lifecycle
policy.

### ENTRY-INV-002: The shared Realtime codec does not depend on its consumers

**Rule:** `vllm_omni/protocol/**` MUST NOT import `vllm_omni.engine`,
`vllm_omni.entrypoints`, `vllm_omni.model_executor`, `vllm_omni.worker` or
`vllm_omni.clients`; `protocol/duplex/**` MAY depend on `protocol/realtime/**`
but never the reverse, and a Tier 1 class MUST NOT carry a vLLM-Omni extension
field; and each protocol/codec behavior MUST have exactly one
implementation that every consumer uses. A wire type MUST NOT carry a
consumer's internal representation: the duplex mailbox rendering
(`DuplexCommand.payload()`, whose channel differs from the client event for
`session.update` and the `conversation.item.*` commands) stays engine-side.
A duplex consumer (`engine/duplex/**`, `entrypoints/duplex/**`,
`entrypoints/openai/realtime/duplex/**` or the duplex clients) MUST import `vllm_omni.protocol.duplex` and MUST NOT import
`vllm_omni.protocol.realtime` directly, so the tier boundary has exactly one
extension point.

### ENTRY-INV-100: Public requests are normalized once

**Rule:** Public protocol values MUST be validated and converted to internal
request contracts before engine submission.

### ENTRY-INV-101: Streaming preserves request identity

**Rule:** Every streamed response MUST remain associated with the request and
output modality that produced it.

The reviewer-proposed rule that model-specific behavior should stay behind a
common adapter or processor abstraction remains an unnumbered candidate until
the entrypoint refactor makes that boundary enforceable.

## Invariant namespace

`ENTRY-INV` reserves `001-099` for boundary and dependency direction,
`100-199` for normalization, sessions, and streaming, `200-299` for
disconnect, cancellation, rendering, and cleanup, and `300-399` for upstream
route and renderer compatibility. Numbers become append-only after normative
promotion.

## Safe-change guide

Test request validation, protocol conversion, model-adapter routing,
streaming, session identity, disconnect/cancellation, and error mapping for
each affected offline or serving entrypoint. Sleep must wait for in-flight
`generate()` admission before EngineCore offload; `wake_up` does not resume
admission — callers must `resume_generation()`. A wake that started before a
later sleep or pause must not reopen admission after that later transition
has taken the gate. Sleeping tags are tracked per
stage so `wake_up(stage_ids=[0])` does not skip a later `wake_up(stage_ids=[1])`.
Manual wake requests call `AsyncOmni.wake_up(stage_ids=...)` directly.
The engine enforces the automatic idle policy, blocks a pending level-2
transition and validates stage IDs before deciding whether to wake any stage.
The route reports `SKIPPED` only for an empty acknowledgement list. A completed
HTTP wake must not overwrite a newer sleep or lose stages recorded during a
partially failed sleep.
Streaming input pumps take an admission slot immediately before each EngineCore
ADD or update, not while waiting for the next client chunk. Frontend abort
keeps `request_states` until `generate()` consumes the terminal output.
Shutdown closes request registration and sends a fatal error to every live
request queue before cancelling the output pump, in one callback on the
serving event loop. It wakes generators parked on paused or sleeping admission
and releases first-input waiters before cancelling the input pump. Engine
teardown runs in the shutdown caller after the live serving loop has queued
the fatal errors and cancelled the output pump. Downstream stage submissions
await request-queue capacity so this callback can run under backpressure.
Shutdown, abort, and generator cleanup cancel each input pump only once so
its iterator can finish asynchronous cleanup. Duplex closes registered session
handles on the serving loop after closing admission.
Video output sessions shield final task cleanup and unfinished-request abort
from ASGI cancellation, including disconnects immediately after `session.done`.
Video encoding and encoder close run on one worker per stream so encoding does
not block control handling. Cancellation queues close after any running encode;
the event loop does not join that worker while it drains cleanup.
Abort cleanup bounds both its coroutine and the engine acknowledgement wait
with `ABORT_TIMEOUT_S`; an unresponsive orchestrator must not hold the shield
indefinitely.
Multi-API serving must preserve one client rank and one channel set per
frontend, include every frontend in readiness/failure observation, and keep
stage lifecycle ownership in the parent composition root.

## Promotion gate

- Reconcile the page after #5227's P0 ownership work and #5453's final
  disposition.
- Publish a supported route/transport matrix rather than claiming blanket
  OpenAI parity.
- Verify one normalization and handoff path per route family and one terminal
  outcome per streaming transport.
- Promote the `api_server.py` composition-root rule only after helper moves and
  import boundaries enforce it.
- Obtain approval from a technical owner and an independent validation
  reviewer.

## Robot transport boundary

OpenPI and Positronic keep their own wire formats and share
`RobotPolicyServing` in `entrypoints/robot/serving.py`. The OpenPI import
`ServingRealtimeRobotOpenPI` remains an alias. `build_request` creates an
engine request, `generate_result` returns the final structured policy output,
and `close_sessions` releases worker state. `get_policy_model_config` resolves
the model-owned configuration once for the adapters. `await_policy` in
`robot/connection.py` handles disconnects while policy work runs.
OpenPI `infer` additionally extracts and validates actions against the declared
shape contract. Control requests such as reservation and cleanup may have no
actions, so `generate_result` does not apply OpenPI action extraction.

Praxis deployments advertise a maximum/default horizon rather than an exact
horizon because the first chunk is shorter. The shared action validator retains
its exact-horizon semantics for policies that declare `action_horizon`.
