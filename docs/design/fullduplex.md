# Unified Full-Duplex Framework

This document is the design record of the full-duplex serving framework:
the engine-resident session model, the typed command/event contract, the
single model plugin, and the serving/API surfaces built on top of them. It is
the owner document for `vllm_omni/engine/duplex/**`,
`vllm_omni/engine/duplex_omni_engine.py`,
`vllm_omni/engine/duplex_orchestrator.py`,
`vllm_omni/entrypoints/duplex_omni.py`, `vllm_omni/entrypoints/duplex/**`,
`vllm_omni/clients/**` and the per-model `duplex/` packages.

`vllm_omni/protocol/realtime/**` (the OpenAI Realtime API) and
`vllm_omni/protocol/duplex/**` (vLLM-Omni's extension of it) are the shared
wire codec duplex is built on. Duplex is its first consumer but not its owner: the codec
is deliberately runtime-agnostic so a second Realtime surface can reuse it
(RFC #6592 P0a).

The public wire contract lives in
[`docs/serving/realtime_duplex_api.md`](../serving/realtime_duplex_api.md);
this page describes how it is produced.

Client-side camera-frame tiling lives in `vllm_omni.clients.video_stacking`.
The benchmark wire probe in `vllm_omni.clients.realtime` reuses the public
`EventCollector`; application sessions use `DuplexClient`. JoyAI's action parser
and prompts live under its model's `duplex` package.

## Purpose

A full-duplex model listens and speaks at the same time: audio streams into
the model while it produces audio, the model decides when to speak, and the
user can interrupt. Serving such a model needs a long-lived session with its
own identity (epoch, turn), ledgers (input, response, playback, history), a
lease (idle TTL, disconnect grace, resume) and a binding to the resumable
stage requests that carry the session's audio through the pipeline.

The framework gives that session exactly one owner, keeps the generic
turn-based stack free of duplex code, and exposes the same session to three
consumers: the OpenAI Realtime WebSocket route, the in-process Python API and
the model plugins.

Frame-locked plugins may declare `input_audio_channels` when their engine-side
PCM is interleaved multi-channel audio. The input clock counts scalar samples
per channel, while the model's append buffer validates complete channel frames;
the default remains mono for existing speech plugins.

## Runtime process placement

The optional process runtime isolates the orchestrator from the frontend GIL
and serves sessions only. See [process runtime usage, ownership, and limits](../serving/full_duplex_api.md#run-the-duplex-runtime-in-a-separate-process).

### MiniCPM-o encoder placement

By default, both audio and vision towers run inside the Thinker with Stage 0's
configured encoder graphs. Managed encoder separation (`duplex_encoder_config`),
early CPU frame preparation (`minicpmo_duplex_early_cpu_preprocessing`) and
local P/D rotation (`minicpmo_duplex_split_prefill_decode`) are all opt-in via
Stage 0 `additional_config` and disabled by default.
The Thinker always owns the language KV cache for combined prefill and decode.
Talker and Code2Wav remain downstream stages.

On Ascend910B1 and Ascend910_9382, Stage 0 batches compatible one-second
audio units by default when all three MRv2 stages share one NPU and the BF16
Whisper encoder uses SDPA. Stage 0 pairs units already scheduled together
and encodes unpaired units individually. Each session keeps its own KV cache
and runs attention at its actual history length. To disable audio batching,
set `duplex_audio_encoder_batching: false` under Stage 0
`engine_extras.hf_overrides`. The 910B1 vision and prefill optimizations
remain disabled on 9382.

#### Independent encoder engines

Stage 0 supports two ways to place a native encoder engine on a CUDA host.

- [Single-GPU deployment](../serving/full_duplex_api.md#run-minicpm-o-e-and-pd-on-one-gpu)
  sets `additional_config.duplex_encoder_config` to an object. The single-rank
  Thinker launches one E process on its own GPU, passes the checkpoint and
  dtype, then verifies the device UUID. E returns its private socket path
  over a control socket. Closing the control connection stops E and removes
  its temporary EC directory. An empty object selects the E defaults.
- `additional_config.duplex_encoder_endpoints` lists one or more separately
  launched encoder engines. The operator owns their lifetime.

When vLLM resolves a Hugging Face revision, the Thinker launches its managed
encoder with that commit hash. During the socket handshake, both managed and
external encoders must match the Thinker's model, revision and dtype. The
revision check uses the resolved commit when available, so a moving branch
cannot silently pair different checkpoints.

Each encoder runs
vLLM V1's encoder-only EngineCore, scheduler, MMEncoderModelRunner and
an EC producer. The unsharded audio and vision towers live
only on E. Each E has its own device, memory budget and scheduler limits.
Stage 0 uses its own parallel configuration. Only its first tensor parallel
rank contacts E and broadcasts the resulting embeddings to its peers.
Background encoding is disabled with tensor parallelism so that all ranks
enter collectives in scheduled order.

The [vLLM disaggregated encoder](https://docs.vllm.ai/en/v0.35.0/features/disagg_encoder/)
uses a proxy for independent prompts. Duplex appends instead carry state
across requests. Stage 0 routes a session's audio chunks and release to one
endpoint. Each connection has a private session namespace. Disconnecting
releases its audio histories. Stateless batches use round robin.
Online socket operations have a separate deadline from managed encoder
startup. A timed-out or broken socket invalidates only its own connection.
Stateless work can try another replica. An interrupted audio batch fails without replay because
the encoder may already have advanced its cache. New requests reconnect
to the same configured endpoint. They cannot recover the lost history.
E drops audio history for rejected batches, including failures before
scheduler admission. On shutdown the Thinker interrupts pending RPCs
before joining its workers, stopping the managed E and freeing IPC memory.

Ordinary multimodal chat requests can share a duplex Thinker. Each chat
multimodal batch reserves E's full token budget so it runs alone in an encoder
step while duplex media waits for the next step. When E
explicitly rejects a stateless batch, the worker retries each request
separately. Transport failures skip that retry. The worker reports errors
for the rows that need missing media,
including requests sharing a cache key. Other rows retain their embeddings.
A later request can supply fresh inputs for an unpopulated cache entry.
The worker pauses recovery scans when no active request references a failed
entry and forgets it when the scheduler evicts the entry or resets its cache.

The local socket carries processed inputs and cache descriptors. It lives
in a private directory shared by the two processes.

Each scheduled item represents one already batched duplex operation. A CPU
slot indexes its payload in the single-process executor. A unique identifier
per operation prevents reuse across different audio histories. The native
producer publishes the packed tensor. Stage 0 restores the frame and request
boundaries. This happens before the Thinker's duplex prefill because it builds
the language input from the returned embeddings. See the
[launch commands](../serving/full_duplex_api.md#run-independent-minicpm-o-encoder-engines).

The managed encoder uses `MiniCPMOIPCConnector` by default. Stage 0 owns
separate CUDA IPC buffers for scheduled requests and background vision.
The producer matches each scheduled cache key to its channel, waits on the
input event and records an output event before replying. Stage 0 copies the
result into its own storage before reusing the buffer. This lets the GPU
order data transfers without a host copy of the embeddings. Each RPC still waits for a reply on its calling thread.

For a managed single-rank encoder, PD can defer an accepted streaming update
while other requests run. The update retains its place in vLLM's waiting
queue and its KV ownership. At each admission attempt PD checks for completed
work; when [local P/D phase rotation](#local-pd-phase-rotation) is also
enabled, deferred updates stay out of prefill rotation so decode steps keep
running instead of taking an empty step. After 40 ms from the segment's first
deferral, or whenever PD has no runnable active work, prefill joins any
unfinished work directly. This bounds deliberate deferral at scheduling
opportunities. Consumers wait on CUDA events on their own stream.

Once frame preprocessing has queued packed vision, PD can queue one complete audio
unit per session for the immediate successor of its last prepared append.
At the end of the scheduling pass, a worker prepares the queued units and
sends compatible sessions together over the ordered audio connection. It
splits batches at the encoder token budget. One encoder request can therefore
carry several sessions even with `max_num_seqs=1`. The worker borrows each
session's mel processor and leaves token and window history to prefill.
First chunks, interrupts, incomplete input, foreground vision misses and
additional units use the existing prefill path.

When vLLM schedules several encoder requests together, the encoder combines
compatible audio or packed vision inputs in slot order and splits the results
back into separate EC entries. Audio entries sharing a session are kept apart.
Only stateless vision can fall back to individual calls after a batch failure.

Prefill checks the session, epoch, sequence and PCM before consuming the
embedding on its own stream. An ambiguous audio failure ends the request
without replay. A failed vision result also ends the request if pipelined
audio has already advanced the streaming state. Cancellation skips queued
audio and schedules cache release behind in-flight audio on the same worker,
so the scheduler can continue serving other requests. The first audio chunk
for a reused session ID waits for the previous release. External endpoints
and integrated encoders keep their existing scheduling behavior.

External endpoints, explicit `ECExampleConnector` configurations, channels
without an IPC mapping and oversized outputs use the host-backed connector.
Stage 0 removes the corresponding entry after loading it. If a host write
fails, the encoder removes the partial entry, discards the affected audio
history and reports an error only to that request. The managed encoder
shuts down before Stage 0 frees the exported buffers.

See the [MiniCPM-o quick start](../serving/full_duplex_api.md#minicpm-o-quick-start).

## Incremental text input

`AppendText` is admitted only when the model advertises `text` as an input
modality. MiniCPM-o consumes each fragment as a native TEXT unit in automatic
response mode. The manager rejects text that cannot be encoded as UTF-8 with a
request-scoped `bad_event`, then charges UTF-8 bytes before mailbox admission; the
runner keeps that charge until its ordered append task completes or is
cancelled. Text shares the audio/video append tail and epoch fencing, without
flushing partial PCM or advancing the first audio-encoder window. Before queuing
text, the runner submits any complete buffered media units through that same
append tail, preserving their input flags and leaving incomplete PCM buffered.
Eligible audio appends also submit every complete buffered unit on either
clock, including appends arriving after text has opened the response. An
overlap policy that defers an append still keeps its media buffered.

The MiniCPM plugin tokenizes off the owner loop and reserves exactly the
context/previous-unit closure, `<unit>`, and text tokens. Stage 0 embeds these
tokens using the native `streaming_prefill(text_list=...)` layout and retains
them in sliding-window units. Repeated prefill of the same append identity
reuses its embeddings. `force_listen` permits intermediate fragments to enter
the KV cache without generating a reply; an unforced text unit opens the
assistant turn once during prefill, since text has no microphone silence
marking the end of input. When no response is active, the runner creates one before submission;
an empty `<|chunk_eos|>` unit returns directly to the session to advance the
normal continuation clock instead of waiting for nonexistent Talker output.
This shortcut applies only to model-confirmed unforced text input. Empty audio
units retain their Talker handoff and segment boundary, including when the
chunk terminator is their only token, so input-clock acknowledgements keep
their unit ownership.
For a response released by unforced text, incomplete buffered PCM does not
block that clock. The PCM remains charged and unconsumed; queued appends,
reserved input, and complete audio or vision units retain priority over
generated silence. Stage 0 confirms this exception for the epoch and model turn
that consumed the text, using the bridge's turn snapshot before handoff. The
active response at text admission may still belong to the previous Talker turn;
it must not receive the new turn's continuation permission. An empty first unit
waits for the previous response's final audio and `response.done` before opening
the new response and continuing. Cancellation discards this deferred unit. The exception does not
carry over to a later audio-only response or a new epoch. Disabling silence continuation or
using the input clock still prevents synthetic units.
An empty Talker segment, such as a unit containing only `<|speak|>` and a
chunk terminator, uses the same deferred response transition when Stage 0 has
confirmed its text turn. It retains its normal handoff and segment boundary;
the session binds continuation to that text turn even if the previous response
has ended before the empty segment arrives.
For units returned directly to the session, the Talker handoff skips their
completed control tokens in cumulative output before aligning the next speech
unit's text and hidden states.
Replayed prefill cannot reopen an ended reply. This does not change the separate
conversation-item text-turn capability or replace assistant playback controls.

## Playback completion ownership

Cancellation of a retained model stream identifies the response owning its
queued audio, even after generation completes. The Realtime projection clears
that playback without emitting a second terminal for the completed response.

Deployment output capabilities are resolved after `configure_pipeline` using
`deployment_capabilities`. A topology consisting of one final text stage
advertises text output only and no playback ACK, audio truncation, or stage
handoff. Other topologies retain their model plugin's output contract.
`DuplexCapabilities.emits_audio` is the shared deployment predicate for output
projection, history, synthesis parameters and calibration. Both typed and
native truncation commands use one control-layer check of
`supports_audio_truncate`, including audio-capable models that disable it.
The engine capability property and session admission share this resolution.
Startup warmup uses the engine's output defaults and, for text output, seeds
an opening user turn and waits for a completed response containing text.

`DuplexSessionConfig.modalities=None` preserves omission until admission.
Both wire aliases are validated before defaults; unavailable output is rejected
before reserving a session replica or creating a stage request. Live updates
and response overrides validate a candidate before adopting configuration or
reserving response options. Modality names are normalized to lowercase before
validation. Explicit empty lists, normalized duplicates and conflicting aliases
fail.

A text-only deployment projects model results through existing text events.
Its data plane still owns native unit and turn boundaries. Text responses
reserve their history position before continued input, commit emitted text
on completion or cancellation regardless of playback policy, and release
playback bookkeeping without ACKs. Whitespace-only output creates no assistant
history item or snapshot; meaningful emitted text is preserved verbatim.
On text-only deployments, a response that starts while its user input is
still being received binds to that input's next commit. History places
that owning input before the reserved assistant slot, and later input
after it. A terminal native LISTEN follows normal response completion,
including when the continuation budget is exhausted.
The unconditional bypass is deployment-scoped. On audio-capable deployments,
a reply with zero generated/sent audio and no audio-completion dependency
commits text without an ACK through the zero-audio fallback. Replies whose
text depends on complete audio still follow alignment and playback checks.
Selecting text output alone does not implement per-request TTS skipping.
Cancellation rejects old-epoch results
through the existing fence. Audio calibration is not started for deployments
without audio output.

MiniCPM-o 4.5 registers `minicpmo_4_5_thinker_only`, a Stage 0-only pipeline
selected by a deploy config's `pipeline` key. Its data plane sends Stage 0
output as text and ends a unit at LISTEN, `chunk_eos` or `chunk_tts_eos`; a
unit ends the turn only when its final token before the terminator is
`<|turn_eos|>`. Later text or a speak decision keeps the response open.
The session requires a fast tokenizer and decodes cumulative tokens
in unit order, so a snapshot spanning turns keeps each turn's text separate.
Stage 0 metrics are cumulative snapshots under
`metadata.vllm_omni.stage_metrics`. `response.speak` carries the running
totals and text deltas omit them; the event that ends the response carries the
final values: `response.done`, or `audio.cancelled` when it is cancelled.
A snapshot that spans two turns is charged to the first reply, since the
engine reports one set of metrics per snapshot.
The first text delta carries server TTFT under
`metadata.vllm_omni.response_request_metrics`, including responses already
opened by `response.create` or `input_audio_buffer.commit`.

`DuplexEngineSession` owns response snapshots and playback cursors. Output
completion and a client's full `playback.ack` can arrive in either order.
On all deployments, continuation-limit endings discard uncommitted text and
release response state if the reply produced no audio. Failed responses and
`conversation: "none"` endings also release zero-audio state without committing
text to history. On audio-capable
deployments, a later ACK for that released response fails with
`playback_item_not_found` without restoring its state. Text-only deployments
reject ACKs with `unsupported_operation`. The built-in playback helper skips
finished replies with no audio.
`finalize_response_playback` is the shared check used by ACK processing,
normal response completion, draining response completion, and cancellation.
It retains state while that response is active, any of its requests are still
draining, or playback is partial without an explicit hard truncate. A hard
truncate means playback has stopped; once output ends, no further ACK is needed.
At that point, detach the stopped response from the current playback gate even
if calibration keeps its response-scoped cursor. Detach by cursor identity so
an older stop or delayed ACK cannot unblock or overwrite a newer response.
A final output
can add transcript or completion metadata after the ACK, so history is reconciled
against the retained cursor before releasing the snapshot and pending item state.
Deleted history is never reconstructed. Natural drain completion establishes
`audio_complete`; cancellation does not. A later response's cursor and history
position remain independent. Without calibration, aligned history keeps its
timing marks after a hard stop so a later explicit truncate can shorten the
stored prefix. Marks retain their original character offsets; repeated truncation
does not rescale them to the remaining text. Unaligned stops and retired
calibration evidence keep only the stored prefix and cutoff. Delayed progress
ACKs cannot change finalized history or restore unheard text. Plugin runtime
settlement follows all history writes, including cancellation writeback into a
reserved older turn; it must observe the final committed result.

Audio truncation is valid only for an item whose response produced audio.
The session checks its live cursor or retained audio provenance before any
history or playback mutation. Cursor cleanup preserves that provenance only
for stored history items; deleting or replacing finalized context removes it.
This distinguishes a retired audio reply from imported context or a reply that never emitted audio
without retaining its recording or full response snapshot. Realtime commands,
native truncate signals, and hard playback ACKs reject a no-audio target.
An ACK's implicit target is resolved before validation or mutation. Pending and
stored-item fallbacks must match `last_response_id`, which `begin_response`
updates together with the current playback cursor. A retained older reply cannot
consume the current reply's ACK, even when it is the only remaining history item.
Resolution looks up that current item directly in pending or stored history;
unrelated older or imported items do not make its identity ambiguous. This must
continue working when a partial ACK moves it from pending to stored history.
The stored-item fallback also requires the item's live or retained audio
provenance, including for audio-only replies, then passes the same ownership
and late-ACK validation as an explicit target. Imported context without audio
provenance is not selected, even if its ID starts with `item_`. Without an
identifiable target, ordinary ACKs
update only the current playback cursor and hard ACKs fail before any history or
cursor mutation.
The typed `AckPlayback` command preserves the wire `truncate` flag through
translation and mailbox delivery, so hard stops reach the same handler as
internal playback controls.

History edits pass the item's own timing marks and playback cursor explicitly;
the text-prefix calculation never reads the active response implicitly. If both
marks and duration of a known audio reply have been released, a new explicit
truncate cannot establish a heard prefix and clears the text conservatively.
Truncation preserves the empty assistant turn so the command's following playback ACK remains valid;
only deletion removes that turn. Ignored ACKs for finalized history report
`history_committed: false` and do not settle plugin runtime again, including
when calibration evidence has been retired.

Opt-in history calibration is a separate retention owner: incomplete or
hard-capped replies remain in its bounded cache for prefix correction. Every
completion path preserves that evidence until calibration retires it. Sessions
without calibration release stopped output immediately.

## Experimental Qwen history policy

Qwen defaults to `full_history` when `history_policy` is omitted from server-owned
`duplex_session.model_custom_options`. It sends all effective Session messages and
retained original input audio/images, without a recent-message window, automatic
summaries, media substitution or oldest-first eviction. Source deletion and
playback calibration still determine the effective Session records.

| `history_policy` | Model input | Capacity behavior |
| --- | --- | --- |
| `full_history` (default) | All effective original messages and media. | Reject the request if the complete input plus reserved output exceeds resolved token or per-request media limits. |
| `recent` | The legacy 16-message window and bounded input-audio cache. | Preserve the previous clipping behavior. |
| `incremental` | Published memory plus selected uncompressed turns. | Compress older sources and fit the foreground request to budget. |

To enable background compression, add this to a Qwen duplex deployment.

```yaml
duplex_session:
  model_custom_options:
    history_policy: incremental
```

A deployment overlay replaces the entire `duplex_session` section of its
`base_config`. When overriding history limits, include `history_policy` and
any other session settings you want to keep in the same section.

With the built-in `incremental` policy, compression starts when unsummarized
input exceeds 15360 tokens. Qwen aims to keep 8192 recent dialogue tokens
and 2048 recent image tokens. Dialogue summaries target 768 tokens with a
4096-token cap. Three intermediate visual summaries trigger a merge.
Media pressure can trigger earlier work. Standalone camera frames can be
summarized before the first question.
Clients can continue sending ordinary image items without timestamps.

For existing deployments, check the [migration table](#migrating-qwen-history-settings).
For longer video sessions see the [continuous video overlay](#continuous-video-overlay).
The server keeps the original Session items so that edits and deletions can
invalidate summaries. Size Session storage for the full recording.

Only `recent` applies the legacy four-audio/eight-image window. The
`incremental` policy uses the deployment's media counts, with audio additionally
bounded by `history_limits.max_audio_items`. Its retained-media byte budgets
and compression triggers remain separate from these per-request counts.

The default now changes from `recent` to `full_history`. Deployments that need the
previous bounded window must explicitly set `history_policy: recent`. Full-history
requests preserve system-message order and the existing tool-call protocol. They
keep pending tool-call anchors beyond the legacy 16-message window. Full history
uses original sources even when `context_keep_media_turns` is configured; select
`recent` to use that policy's media-dropped view.

The plugin checks the deployment's per-request audio/image counts and passes
the Thinker's resolved `max_model_len` and reserved output to stage 0. The engine renders
the input once, checks those actual expanded tokens before backend admission,
then passes the same rendered input and media features to `InputProcessor`.
Full-history validation does not run a separate HF processor pass. Overflow
raises a recoverable `input_capacity_exceeded` error without submitting a partial
request or deleting history. Clients can delete source items and retry. Session
input-admission limits still reject additional material before it is accepted.
The MRv2 duplex deployment leaves per-request media counts at vLLM defaults
(currently 999 per modality). Deployments can set `limit_mm_per_prompt` explicitly;
full history does not raise those limits automatically. Session image admission
remains bounded separately, as described below. Direct plugin
calls without a resolved model configuration leave validation to the downstream
engine.

Session-owned input readiness records authoritative history source IDs, including
rejected requests; unbound seed text keeps its existing notification count.
Deleting/recreating an item cannot rearm its old identity, while transcript
corrections retain that identity. Text and speech arriving during preparation
remain independently pending. The model deletion hook removes idle committed
PCM before a reused item ID can merge with the deleted source, and the Session
releases the corresponding reserved input bytes. A queued append retains the
same payload identity until consumption settles.

Full history retains original input PCM without the recent cache's item/byte
evictions. Merged commits preserve their item boundaries: deleting one source
removes only its PCM segment during the next prompt preparation. New commits
remain separate from previously rejected input. Closing the Session releases its
state. Storage can grow with the conversation, and the original history is counted
again for each request.

Every built-in, including `full_history` and `recent`, is a `QwenHistoryPolicy`
object. Their `select` methods choose the original groups to render.
`HistoryBehavior` declares original versus summary-aware rendering, the overflow
action, message and media retention limits, and whether an L1 media view applies.
The plugin consumes these choices without comparing the configured policy name.
`FullHistoryPolicy` selects all original groups and rejects overflow;
`RecentHistoryPolicy` selects the legacy window and declares its cache limits.
Custom original-history strategies can subclass either and override selection
or behavior. Session image admission is supplied by `session_image_limits`.
Existing custom bounded/compression strategies retain the four required hooks.

Audio retention is selected explicitly with `audio_retention`. `original` keeps
PCM until source deletion and requires both audio cache limits to be `None`.
`bounded` inherits `history_limits.max_audio_items` and `max_audio_bytes` when its
cache limits are `None`. A policy can set positive `audio_cache_items` and
`audio_cache_bytes` overrides; it keeps at least the newest binding, including when
that binding exceeds the byte target. Unsupported combinations fail at policy
construction. With original-message rendering, `original` also rejects selected
sources whose PCM is unavailable, independently of the context overflow action.
This check uses the selected source before L1 view formatting; a transcript view
cannot hide missing PCM and does not release retained original audio.

`DuplexAppendPlan.input_capacity` carries model-owned context and output limits
through `DuplexStageSubmission`. `DuplexOrchestrator` owns renderer adaptation and
checks expanded input before ordinary backend length validation and submission.
The shared worker delegates input processing and retains its serialization,
cancellation join and sender-cache cleanup. Capacity checks count prompt
embeddings as well as token IDs. Other plugins leave this optional field unset.

`incremental` folds older text and original audio into a bounded text memory,
and images into intermediate and long-term visual memories.
Model-specific selection, source retention, compression prompts and token budgets
remain in the Qwen plugin. Published dialogue and visual summaries are `SUMMARY`
nodes in `DuplexEngineSession.context_ledger`; the public history snapshot supplies
their source IDs and revisions. Qwen and JoyAI share `engine/duplex/text_folding.py`
for labeled text excerpts and `engine/duplex/visual_memory.py` for visual batching
and retention. `SessionVisualHistory` in `engine/duplex/session/visual_history.py`
binds visual sources to the public snapshot, resolves valid ledger text, and
publishes/retires visual summaries. Models supply decoded batches and prompt
formatting. `SessionMemoryRuntime` executes private requests with the Thinker
as both entry and final stage.

The Qwen implementation separates the following responsibilities.

| Module | Responsibility |
| --- | --- |
| `history_policy.py` | Select eligible turns, apply trigger and retention rules, and specify compression instructions and parsing. |
| `history_state.py` | Track source revisions, camera times, audio bindings, incomplete work and summary publication for one Session. |
| `input.py` | Buffer committed speech and normalize image data URLs for original and compressed history. |
| `history_prompt.py` | Format originals, ordered media and visual source ranges for both foreground requests and compression. |
| `history_runtime.py` | Share a proposal between scheduling and preparation, measure model inputs, fit requests and validate completions. |

Each Session holds `QwenDuplexSessionState.history_policy_state`. This state keeps
summary node IDs, selection progress, retained media and unfinished text excerpts.
Summary text is read from the Session ledger. Qwen's visual store keeps batch
metadata; its published text is also read from ledger nodes. Original Session
records and source dependencies remain retained, so the bounded prompt and media
limits do not bound total Session storage.

An assistant reply reserves a history position before becoming visible. When
generation or playback materializes that reply, unchanged camera sources can
move to later list positions. Their published visual summaries remain valid
while source IDs, revisions, image parts and URLs are unchanged. Pending
compression work still validates its original message labels and is retried
when those positions move.

Unanswered questions and intervening system messages form one protected turn.
Merged audio submissions retain their committed source IDs. Only the source
items whose PCM is present share that payload in the prompt, including on the
explicit `recent` path. Deleting an assistant reply can join older turns without
merging their existing audio bindings. Distinct bindings remain separate even
when their payload objects or PCM values are identical.
Foreground fitting preserves that complete turn, including original media, or
returns a recoverable capacity error. After removing oversized source items,
clients can retry the remaining input without submitting a new user item.
Background dialogue and visual compression preserve a question until its
assistant reply. Standalone camera observations are independently complete
groups while no question is pending. When a question follows a camera frame,
background compression protects the latest frame along with the question.
For a response, Qwen keeps the latest standalone frame, any intervening
system instructions and the pending question together. This also covers a
bare response request after the frame and instructions have been summarized.
An assistant reply ends this protection. Older summaries can be omitted from
the request to make room for the original frame and reserved output.
The foreground builder tries the complete selected suffix once, then bisects
its length if it exceeds token or media limits. Each check uses the exact Qwen
template and expanded media tokens. For image-only counts, the runtime avoids
preprocessing images for each intermediate prefix. It uses the image
processor's native patch-geometry method, expands the same image markers and
tokenizes the resulting text. It does not compute pixel features that would
be discarded after counting. Mixed audio,
unsupported image processors and unusual media markers retain the complete
processor path. The engine still extracts the image features used for inference.
`chunk_messages` is a batch target:
an indivisible audio turn can exceed it when its actual audio count, retained
bytes and processor-expanded input plus reserved output fit the hard limits.

The summary lifecycle is:

1. The Session owner supplies a current snapshot and refreshed ledger through
   `bind_history_context`. Qwen selects sources by position in that snapshot and
   captures their public `(source_id, revision)` references.
2. Scheduling and preparation share a plan for the same history and media
   revisions. Known original token counts can rule out a compression request.
   Unmeasured inputs and live audio still go through worker-side counting.
   While fitting a visual batch, the worker decodes each retained frame once
   and reuses those pixels for shorter prefixes. The existing
   `SessionMemoryRuntime` handles submission, cancellation, cleanup and retry.
3. Before applying its result, the runtime supplies the current snapshot again.
   Qwen checks source references and its selection progress, validates the model
   output, and publishes through `ledger.replace_summary` on the owner loop.
4. A rolling dialogue summary inherits all dependencies of the previous summary
   plus the new batch's sources. A long-term visual summary inherits all sources
   of its intermediate summaries. Replaced nodes are retired after publication.
5. Before foreground preparation, the owner refreshes the ledger against current
   history. Qwen reads surviving nodes and applies its own selection and token
   budget. Deletion, correction, transcript or playback revision changes revoke
   affected summaries, including when a tighter cutoff leaves visible text equal.

Replacing summaries flattens their source dependencies, so obsolete summary
nodes do not accumulate into a parent chain. Qwen rewinds its dialogue selection
progress after invalidation. A visual edit cancels the pending batch and
keeps the notes whose source revisions and image parts still match. For example,
deleting one frame in the middle of three summarized batches restores the
remaining images of that batch to the foreground. The first and third notes
stay visible. Later compression skips the images those notes already cover.
If the deleted frame contributed to a consolidated note, that note's remaining
frames become eligible for compression again. Merging an earlier repair
preserves the full range of its sources, even when that repair sits inside
an existing note. The long-term cap keeps the newest notes in source order.
An unchanged image that failed decoding keeps its unavailable marker.

Evicting a long-term visual summary also removes its ledger node. Visual writeback
first stages batch/cursor changes using copies of the small metadata lists, sharing
immutable encoded payloads. Only successful ledger publication adopts that state;
either validation failure leaves the previous visual store and ledger intact.
L1 nodes remain independent. A missing audio source records an omission and does
not block later work; the omitted source is not claimed as summary evidence. Media eligibility
remains independent of the recent text window.

External policies inherit `QwenHistoryPolicy` and supply four methods:

| Method | Decision |
| --- | --- |
| `select(state, limits)` | Original whole turns offered to the next foreground request; the runtime adds stored memory and fits the actual input. |
| `next_batch(state, limits, *, max_audio)` | Next unprocessed prefix to compress, or `None`. |
| `build_compression(batch, previous_memory, limits)` | Compression instructions, quoted source layout and temperature for a private Thinker request. |
| `parse_compression(text)` | Complete replacement memory, or rejection of the model output. |

For example, an extension can reuse incremental selection/batching while
replacing free-form summaries with a validated JSON fact list. Compression
instructions and result interpretation belong to the policy. The runtime owns
PCM binding, Qwen processing, actual token limits and committing valid results;
`SessionMemoryRuntime` still owns submission, cancellation and retry. The
extension does not implement a second model-execution loop.

Compression builders run in the joined CPU preparation worker on frozen
`CompressionMessage` values. Each step carries its role, text, batch-local
`CompressionAudioRef` and `CompressionImageRef` indices, and any function calls
or tool result ID. The default builder quotes the call ID, function name,
arguments and matching result as source data for the summarizer. Every media
reference must appear once in source order within its modality in the returned
`CompressionPrompt`. The same compression hooks construct and parse visual
summaries. `compress_visual_history=False` disables visual summarization;
If a batch must shrink
to fit context, the builder runs again on that actual smaller batch. Parsers
run on the Session loop and must be small and nonblocking. Both hooks are
stateless, perform no I/O and must not retain input material. Selection hooks
receive Session-owned state under a read-only contract; server-loaded Python
extensions are trusted code, not a sandbox.

Before invoking the parser, the runtime rejects stale, empty, truncated or
overlong model output. It also bounds the parsed text before committing memory
and source progress together. A parser can return `None` or raise `ValueError`
to reject malformed output without advancing progress. Memory remains bounded
text (including serialized JSON), inserted as reference data in foreground
input. The interface uses the same Qwen Thinker; it does not support external
summarization services, arbitrary retrieval stores or mid-session switching.

The built-in incremental parser also rejects output containing only source
delimiter markers, role labels, tool result headers, numbered visual-source
labels and the closing
instruction `Return the complete updated memory.` Rejection preserves published
memory, pending images and text, and compression progress for retry. Labels
accompanied by actual facts remain valid memory. These checks detect structural
echoes; they do not certify factual accuracy. Control-line matching ignores
surrounding whitespace but otherwise requires exact case and punctuation.

The default compression prompt separates role labels from source text. For
images, it requests observable content even without a stated user preference
and combines repeated observations across frames into one memory.

### Migrating Qwen history settings

The recommended defaults for experimental Qwen incremental history use a
15360-token trigger with no message window or message batch limit. The runtime
also applies these budgets to external `QwenHistoryPolicy` implementations
that define their own `next_batch()`. For ordinary text, it defers a proposed
batch until unsummarized input exceeds the trigger and trims the batch to
retain up to 8192 tokens of recent dialogue in whole turns.

If a custom policy controls its own trigger and retention, set
`compression_trigger_tokens: null` under `history_limits` to disable the
shared trigger and implicit retention targets. Model capacity and media
limits still apply.

`HistoryLimits` defines the shared budgets. The server resolves overrides once. Setting
`compression_trigger_tokens: 20000` changes only the trigger. Setting it to
15360 gives the same budgets as omitting it. On successful model binding,
the server logs the resolved window, summary targets and context length.

- Both message counts default to `null`. To restore the old eight-message
  window and batch size, set `recent_messages: 8` and `chunk_messages: 8`.
  To restore the previous summary budgets too, set
  `max_dialogue_summary_tokens: 512` and `visual_summaries_per_merge: 5`.
- The trigger must exceed the sum of both retention targets. The defaults
  total 10240 tokens. A trigger of 10240 or less requires smaller targets
  or explicit `null` values. For example, a 6000-token trigger works with
  `keep_recent_dialogue_tokens: 3000` and the default 2048 image tokens.
  Set both targets to `null` to use a trigger without separate retention
  targets. Invalid combinations fail during configuration.
- Choose a trigger that leaves room for memory, the current input and
  generated output. A trigger at or above stage 0's `max_model_len`
  produces a warning once per trigger and context length after validation.
  Each active summary output cap must be below the context limit. For
  contexts of 4096 tokens or less, lower
  `max_dialogue_summary_tokens` even for audio or text alone. When images
  are enabled, also lower `max_visual_summary_tokens`. The runtime keeps
  configured budgets across binds.

Update existing `duplex_session.model_custom_options` overlays before starting
the server. Qwen rejects removed names during server configuration, even
for an `incremental` overlay that only sets `summary_tokens`.

| Previous setting | Migration |
| --- | --- |
| `history_policy: bounded_recent` | No direct replacement. Choose a [supported policy](#experimental-qwen-history-policy) based on its retention and overflow behavior. |
| `history_limits.max_context_tokens` | Remove this key. There is no separate history cap. Stage 0 `max_model_len` applies to the entire Thinker stage. |
| `history_limits.recent_tokens` | Use `compression_trigger_tokens` for the unsummarized input threshold. |
| `history_limits.chunk_tokens` | Use `dialogue_input_tokens_per_summary` for the dialogue batch size. |
| `history_limits.summary_tokens` | Set both `max_dialogue_summary_tokens` and `max_visual_summary_tokens` to preserve the old output caps. |
| `history_limits.visual_chunk_images` | Use `max_images_per_summary`. The default changed from 8 to 100. |
| `history_limits.visual_mid_group` | Use `visual_summaries_per_merge`. The default changed from 5 to 3. |
| `history_limits.visual_max_long` | Use `max_long_term_visual_summaries`. |

The [migrated token example](#dialogue-and-visual-summary-limits) keeps both
512-token output caps and the old eight-frame batch size. The optional
`summary_target_tokens` only guides the dialogue prompt and must be below the
dialogue cap.

If the old history cap was 16384 with a 65536-token Thinker, removing it
raises the effective limit to 65536. Set stage 0 `max_model_len` to 16384
only if the lower limit should apply to the whole stage.

### Continuous video overlay

For ten minutes at one frame per second, allow at least 600 stored images.
This example allows 640 images and 128 MiB of encoded image URLs per Session.
The byte limit must also fit the actual frames. The model context must have
room for the trigger, memories, the current question and output. The example
sets the Thinker's context to 65536 tokens. Check these limits when changing the
input resolution, frame rate or model deployment.

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  model_custom_options:
    history_policy: incremental
    history_camera_timestamps: true
    history_limits:
      max_session_images: 640
      max_session_image_bytes: 134217728
      max_visual_items: 640
      max_visual_bytes: 134217728
      max_visual_pixel_bytes: 536870912
stages:
  - stage_id: 0
    max_model_len: 65536
```

Pass the overlay with `vllm serve ... --omni --deploy-config /path/to/history.yaml`.
The keys under `history_limits` are fields of `HistoryLimits`.
Python callers can use `HistoryLimits.from_options(options)` for the same
override rules as the deployment loader.
Omitting the policy selects `full_history`. Set `history_policy` to
`your_package.policy:YourPolicy` for
a server-importable class with a no-argument constructor. Subclass
`IncrementalHistoryPolicy` to reuse its selection and batching while
overriding compression.

For each foreground answer or background summary, the input and reserved
output must fit within stage 0's `max_model_len`. For example, with `max_model_len`
set to 65536 and `max_visual_summary_tokens` set to 4096, a frame summary
request can use up to 61440 input tokens, including instructions and frame labels.

When the combined cost of remaining originals crosses 15360 tokens, Qwen
tries old images first. If the dialogue still needs compression, Qwen selects
the older completed turns outside the recent dialogue target, subject to
model capacity. Recent dialogue includes audio. The two retention targets
are soft and their sum must be below the trigger. Output limits apply per
generation. Summary tokens and new input still need room in the model context.

By default, Qwen leaves image-only uploads unchanged. This overlay enables
`duplex_session.model_custom_options.history_camera_timestamps` to label
each image-only user message in the model input with elapsed seconds since
Session creation. For example, an image registered after 2.5 seconds gets
`<2.500000 seconds>`. Network and queueing delays affect this time. Mixed
messages, client timestamps and stored Session records stay unchanged.

To use ordinary uploads as the baseline, set `history_policy: full_history`
and leave `history_camera_timestamps` disabled. The `incremental` overlay
above enables timestamps for continuous video. The browser demo's
`--server-camera-history` option separately controls whether the browser
deletes old frames.

`keep_recent_image_tokens` only sets the desired size of the recent image
window. When you set it to `null`, Qwen uses the trigger as the image
retention target. Visual priority and removal of fully summarized
observations also apply with a message window.

### Dialogue and visual summary limits

For a fixed input target, set `dialogue_input_tokens_per_summary` and omit
`keep_recent_dialogue_tokens`. This replaces the default dialogue retention
target. The input target counts original dialogue, including
audio, selected for one summary. It excludes the previous summary, the
compression instructions and the generated output. A single audio turn can
exceed the target if it fits the model context and media limits.

For example, these settings trigger compression above 6000 original tokens.
With 7000 tokens of dialogue, Qwen selects roughly 2000 tokens from the
oldest turns and generates at most 512 summary tokens. About 5000 original
tokens remain alongside the summary. This example keeps the default image
retention target of 2048 tokens. For a trigger of 2048 tokens or less, lower
`keep_recent_image_tokens` below the trigger or set it to `null`.

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  model_custom_options:
    history_policy: incremental
    history_limits:
      compression_trigger_tokens: 6000
      dialogue_input_tokens_per_summary: 2000
      max_dialogue_summary_tokens: 512
      max_visual_summary_tokens: 512
      max_images_per_summary: 8
```

`max_dialogue_summary_tokens` limits dialogue and audio summary output
(default 4096). By default the prompt asks for the smaller of 768 tokens
and 75% of the cap, rounded down to at least one token. Setting
`summary_target_tokens: null` uses 75% of the cap even for larger budgets.
An explicit target must be below `max_dialogue_summary_tokens`. The
generation and storage limit stays the same. A length-truncated result
cannot advance source coverage.

Qwen formats the original messages retained by the history policy in the same
way as `full_history`. Consecutive user items form one message, with media
before text in the final user turn. For example, two camera frames followed
by a question share one user message. An assistant answer, even an empty one,
separates turns. Function calls and results keep the question open until the
answer arrives. Dialogue and visual summaries remain separate reference
messages before the original items, so the template cannot concatenate a
summary directly with the current question. This formatting only affects
model input. Session records and the order of images and audio stay intact.

All Qwen duplex policies decode original image data URLs locally, preserve the
aspect ratio, limit the longest side to 448 pixels and convert to RGB. The
visual compressor reads timestamps only for the selected frames or the two
endpoints of each note. Foreground recall and note consolidation use the
same source ranges. If either endpoint has no timestamp, the label keeps
the source message positions and omits the time range.

Built-in visual compression records a short chronological account of observed
events, interactions and state changes. Both original-frame batches and
consolidation of earlier visual notes use this contract, retaining source
ranges and distinguishing details. Conversation compression continues to
prioritize persistent user facts and decisions. Neither path accepts a
length-truncated result. Visual prompts do not specify a token-length target.
`max_visual_summary_tokens` independently bounds generation, raw and parsed output,
and storage for both frame summaries and visual-note consolidation. Changing
`max_dialogue_summary_tokens` or `summary_target_tokens` does not change those visual limits.
When image input and visual compression are enabled, `max_visual_summary_tokens` must be
below the Thinker's `max_model_len`. Initialization rejects an unusable reservation.
Noncompressing policies do not reserve visual summary output.
Both visual paths apply `visual_summary_repetition_penalty` (default 1.05) to
reduce repeated-token generation. The value must be finite and positive;
1.0 disables the penalty on the first attempt for comparison. This visual
setting does not change initial dialogue/audio summary sampling or foreground
answer sampling. Length-failure recovery adjusts summary decoding separately,
as described below. This decoding setting does not guarantee natural termination
or factual accuracy; incomplete output
remains rejected without advancing source coverage.

Qwen retries truncated dialogue and visual summaries. For both raw frames
and visual note merges, empty or otherwise invalid outputs, including bare
timestamps, count toward the same eight attempts even with the full output
budget. Visual retries shrink the batch down to one frame or note. Each
retry increases the repetition penalty by 0.05 from a base of at least 1.0
and gets a fresh scheduling identity.

On the eighth rejected merge, Qwen promotes the oldest validated note
unchanged to long-term memory so later frames can progress. After eight
rejected frame summaries, the frames remain pending. Qwen can still
summarize complete dialogue turns before the first pending frame. Exhausted
frame and dialogue batches stay stalled until their sources change. Their
original evidence and previous valid memory remain available.

Dialogue failure feedback records the full public source references of the
failed batch. Editing or deleting any captured source clears that feedback at
history reconciliation; an unrelated append after the captured prefix does not
reset the failed batch or its attempt limit. Dialogue and visual work have
independent retry budgets. If a frame batch stalls, complete dialogue turns
before the first unresolved image can still be summarized. This also applies
when the first frame exceeds the encoded or decoded byte limit, or when the
frame plus the reserved visual output exceeds the model context. The frame
stays pending without spending a generation attempt. A question
that needs the image waits. If a dialogue batch stalls, older images remain
eligible under image pressure, outside the recent-message window, or when
original tokens exceed the shared trigger. The current input stays protected.

For experimental deployments, the server option
`duplex_session.model_custom_options.history_summary_during_audio: true` lets
private Thinker summaries begin after that request's Thinker stage finishes,
while Talker and Code2Wav continue producing its audio. It defaults to `false`.
The runner checks the bound request, epoch, model turn and configuration before
releasing the stage. A pending question or an append still blocks new private
work; a successfully prepared question preempts running private work as before.
This scheduling option does not complete the response or truncate its audio.
It provides additional compute overlap, whose latency and throughput effects
must be measured for the actual stage placement.

`recent_messages` opts into a message window when there is no explicit
token trigger or retention target. `chunk_messages` limits how many eligible
messages go into one dialogue summary without splitting a turn. With a token
trigger, visual compression considers the full candidate range and uses
`max_images_per_summary` for its own batch limit. Both retention targets
remain in effect. An explicit
`dialogue_input_tokens_per_summary` takes precedence over the batch count.
An omitted count imposes no message limit. If both the trigger and
`recent_messages` are `null`, dialogue length alone cannot trigger compression.
Audio count, audio bytes and image count can independently trigger work.

The image retention target controls how many original frames Qwen tries
to keep after compression. In the video example, crossing 2048 image
tokens alone does not trigger a summary. A smaller target trades recent
visual detail for fewer compression requests. Audio pressure and
unfinished dialogue folds retain priority. The newest camera observation
can exceed the soft target, and a frame blocking a required dialogue fold
can be summarized earlier. The hard request limits still apply.

Fully summarized standalone camera observations add no per-frame placeholders
to the foreground prompt or the source count. Mixed questions, decoding
failures and partially covered observations retain their text and markers.
A current frame is always rendered from its original image, including when
deleting a newer message makes an earlier frame current again.

Counting runs in joined CPU workers. Dialogue targets sum the rendered token
costs of complete original turns, including their chat templates and expanded
audio/image tokens. Existing summaries, compression instructions and reserved
output are excluded from these source targets. The final rendered request
must still fit all of them within `max_model_len`. The shared `SourceTokenCache`
stores only scalar costs, public source references
and model-supplied media-view keys. Unchanged turns reuse their costs after an
append; edits, regrouping, audio rebinding and visual summary/omission changes
require a fresh count. Processed and removed groups are pruned. Token counting
adds CPU preparation work and does not bound total Session storage.
An append during counting preserves the captured original prefix; edits or
removals of captured sources discard the plan. This lets continuous camera
observations arrive without repeatedly invalidating older eligible material.

Visual frame batches and visual-note merges ignore
`dialogue_input_tokens_per_summary`. Qwen selects eligible visual sources
before fitting the dialogue batch. The image count or summary group size
limits the candidate batch. Qwen shrinks each batch until its rendered prompt
and `max_visual_summary_tokens` fit within `max_model_len`. Remaining sources
stay pending. If even the oldest visual note alone cannot fit with that output
reservation, Qwen limits its consolidation output to the remaining tokens.
If the prompt leaves no space for output, Qwen moves that complete note into
long-term memory unchanged. The same retention limit and foreground fitting
rules apply to these notes. Later frames can still be summarized with the full
output reservation.

`compression_trigger_tokens` still counts visual inputs when deciding
whether retained history needs compression. Visual planning also counts original
images independently to retain a recent suffix within that token target rather
than summarizing the entire eligible range. Image-count pressure can trigger
below the token target; it compresses older images while preserving the recent
suffix as far as the per-request image capacity permits. Camera observations
already covered by visual memory are excluded from dialogue compression, so
their timestamps and image-omission markers do not produce redundant dialogue
summaries. A camera-only dialogue prefix advances using its published visual
evidence without creating an empty dialogue summary.

Qwen splits an oversized text turn into labeled excerpts even when the
entire turn fits the model context. It publishes the updated summary only
after processing all excerpts.
If `dialogue_input_tokens_per_summary` leaves no room for excerpt labels,
Qwen logs the capacity issue and keeps the original source pending.

Incomplete implementations fail at server initialization. Selection is
stateless and may be cached while
the Session history revision, memory generation, retained-media revision and
audio-preparation ownership are unchanged. Reusing an already retained audio
payload for counting does not change its retained-media revision. Source checks still run before submitting or applying a summary.
Audio compression uses the renderer's effective per-request audio count and a
separate `audio_summary_trigger_bytes` setting (default 8 MiB). The trigger is
capped by the strategy's `max_audio_bytes` retention limit (default 32 MiB),
independently of the legacy recent cache. The policy receives the resolved
per-request count as `next_batch(..., max_audio=...)`. A still-valid foreground
source can be recovered for compression, but its worker references must fit the
strategy limits and remain charged until
feature preparation finishes. Current text/audio/image input is preserved independently of
background retention capacity; unavailable current audio is an explicit error.

Foreground rendering emits one debug record per successful prompt build with
`degraded`, `trimmed_turns` and `summary_dropped`. These count preparation-time
clipping, including plans cancelled before submission, rather than completed
responses. Worker logging does not mutate Session state.

When an indivisible text turn exceeds the compression input capacity, the
runtime folds labeled excerpts using private `HistoryFold` state. Each request
includes the previous intermediate memory. Only the final successful excerpt
publishes replacement memory and advances the processed position. Failed or
cancelled excerpts leave progress unchanged; source edits revoke partial state.
Text folding uses the same custom compression builder and parser as whole
batches. Raw audio is not split by the text algorithm.

Visual input uses existing `input_image` items with JPEG/PNG data URLs, including
client-extracted video frames. No video-file decoder or audio-append frame path
is added. Completed visual sources become eligible when selected dialogue needs
compression, when they leave the recent window, or when unsummarized
images reach the per-request image limit. The runtime processes up to
`max_images_per_summary` (default 100) at a time, shrinking to the actual processor
capacity. A long-term merge runs after `visual_summaries_per_merge` intermediate
notes (default 3). At most 15 long-term summaries
(`max_long_term_visual_summaries`) are retained. Each visual output is limited by `max_visual_summary_tokens`, default 4096. Oldest long-term
summaries are retired beyond this bound. Source message positions label visual
evidence. Frame labels retain only a standalone video timestamp from a text
part. Mixed-message questions stay in dialogue. A visual result containing
only labels and timestamps cannot retire frames. Visual-note consolidation and foreground memory include
source video time ranges when the source boundaries have valid timestamps.
Visual instructions distinguish source identifiers from elapsed video seconds;
dialogue instructions preserve prior answers needed by follow-up references.
Qwen installs visual limits when the
Session model state is constructed; planning does not rewrite live limits.
Both the history state and its deployment limits are required constructor
arguments, so callers cannot silently fall back to default visual limits.

An admitted JPEG/PNG can have a valid header but an undecodable body. For completed
history, the preparation worker identifies that source as unavailable.
`SessionVisualHistory` rechecks the source and capacity before committing the
valid frames, omissions and cursor together. A stale or over-budget batch leaves
the queue and cursor unchanged. A failed image contributes no summary dependency.
If foreground fitting encounters an undecodable optional image before that
commit, it trims older turns until the remaining input fits. Resource errors, including
Pillow decompression-bomb protection, and programming errors still fail
preparation without advancing visual progress. Original Session records remain
intact. An undecodable current image still fails foreground preparation.

Visual summaries are separate from dialogue memory. Source images remain
available until a valid visual result commits; dialogue compression waits for
its visual sources to be summarized or explicitly marked unavailable. Foreground requests include visual memories
and uncompressed images. A camera-only response can still use the last original
frame after the entire history has been summarized. Consumed images in
mixed messages use a neutral “original image omitted” marker, which remains accurate if visual memory is retired or excluded from this
request. If current input plus memories exceeds capacity, the
runtime removes dialogue memory and then oldest visual memories before failing
the current request. It subsequently adds older whole turns while they fit.
Each visual summary records its exact image parts by Session source ID,
revision and part index. Message positions supply display labels. For example,
deleting one frame from a two-frame note revokes the note and makes the other
frame available again. If the deleted frame was a standalone observation
excluded from a dialogue summary, Qwen keeps the dialogue summary and locates
its last covered message in the updated history. Until the new visual note
commits, the foreground can show the remaining image as a separate visual
memory in source order, with its message position and any camera timestamp.
Reopened camera observations stay separate from the current question even
if no dialogue summary covers their position. The latest camera frame still
accompanies a question about the current scene. When space is tight, Qwen drops these
recovered images before trimming recent turns. Retiring a long-term note at
the retention limit keeps its unchanged images covered across later edits.
Editing a retired frame makes the replacement eligible for compression again.
Until then, it appears as historical evidence, so a one-image request can
keep the current frame and earlier dialogue together. Changes to dialogue
evidence still revoke its summary.
Cancellation joins decoding and rendering before another preparation can own
the materials.

The plugin separately provides Session image admission limits. `full_history`
and `incremental` default to 200 stored images / 32 MiB of encoded
image URLs. Explicit `recent` retains the original Session defaults of 8 images /
4 MiB, named
`DEFAULT_IMAGE_HISTORY_MAX_ITEMS` and `DEFAULT_IMAGE_HISTORY_MAX_BYTES` in
`engine/duplex/config.py`. These records are not deleted by summarization.
Reaching this limit rejects additional images; deleting source items also revokes
memory derived from them. The visual preparation store has its own configurable
image count, encoded PNG byte and decoded pixel byte bounds. These are not
process RSS limits.

`incremental` accepts text/audio/images and declared tools.
See [tool result retention](#tool-result-retention) for the lifetime of settled calls.
`full_history` and `recent` retain the original image/tool rendering path.

## Architecture

```text
              Python users                                WebSocket clients
        ┌──────────────────────┐                    ┌────────────────────────┐
        │  InlineDuplexClient  │                    │      DuplexClient      │
        │  (DuplexClientBase)  │                    │   (DuplexClientBase)   │
        └──────────┬───────────┘                    └───────────┬────────────┘
                   │   DuplexSessionHandle                      │ /v1/realtime?duplex=1
                   │                                            ▼
                   │                          ┌──────────────────────────────────────┐
                   │                          │ OmniDuplexSessionHandler (thin)      │
                   │                          │  websocket I/O, command_from_realtime│
                   │                          │  event.to_realtime(), attachment /   │
                   │                          │  resume tokens / replay journal      │
                   │                          └──────────────────┬───────────────────┘
                   ▼                                             ▼   DuplexSessionHandle
        ┌──────────────────────────────────────────────────────────────────────────────┐
        │ DuplexOmni(AsyncOmni)                      [entrypoints/duplex_omni.py, thin] │
        │   open_session / get_session / resume_session / detach_session / close_session│
        │   DuplexSessionHandle: submit(DuplexCommand) / events() -> DuplexEvent       │
        └──────────────────────────────────────┬───────────────────────────────────────┘
                                               │ engine.open/close/resume/touch_session_async (RPC)
                                               │ engine.submit_command_async (one-way)
                                               ▼
        ┌──────────────────────────────────────────────────────────────────────────────┐
        │ DuplexOmniEngine(AsyncOmniEngine) [engine/duplex_omni_engine.py, thin]        │
        │   loads the plugin, validates session_mode, builds queue messages            │
        │  └─ DuplexOrchestrator(Orchestrator)            [engine/duplex_orchestrator.py]│
        │       template seams + DuplexStagePort over the shared stage machinery       │
        │       ├─ DuplexSessionManager      admission, backpressure, lease reaper,     │
        │       │                            open/close/resume/touch, command dispatch  │
        │       └─ DuplexSessionRunner ×N    ONE session state (DuplexEngineSession),   │
        │                                    ordered mailbox, append planning + stage   │
        │                                    submit, output projection, response /     │
        │                                    playback / history, VAD, typed events     │
        │       plugin: DuplexModelPlugin    (PipelineConfig.duplex_plugin, one/model)  │
        └──────────────────────────────────────────────────────────────────────────────┘
```

In each layer the duplex class extends the turn-based one, which extends
the shared base. The dependency runs duplex -> turn-based and never the
reverse, so the turn-based stack is unchanged and the duplex stack reuses
its request machinery instead of duplicating it:

```text
OmniBase                          OmniEngineBase                        OrchestratorBase
 ├─ Omni       (sync, turn)        └─ AsyncOmniEngine  (turn requests)   └─ Orchestrator        (turn-based admission)
 └─ AsyncOmniBase                      └─ DuplexOmniEngine (session msgs)    └─ DuplexOrchestrator  (hosts DuplexSessionManager,
     └─ AsyncOmni  (EngineClient)                                                                     implements DuplexStagePort)
         └─ DuplexOmni

AsyncOmni._create_engine  -> AsyncOmniEngine     AsyncOmniEngine._create_orchestrator  -> Orchestrator
DuplexOmni._create_engine -> DuplexOmniEngine    DuplexOmniEngine._create_orchestrator -> DuplexOrchestrator
```

Each concrete class constructs its collaborator in an explicit factory
method the base calls at the right moment: `OmniBase.__init__` calls
`self._create_engine(...)`; `OmniEngineBase._bootstrap_orchestrator` calls
`self._create_orchestrator(...)` on the orchestrator thread once the stages
are initialized. `DuplexOmniEngine._create_orchestrator` passes the loaded
plugin and the session runtime config to `DuplexOrchestrator` directly.

### Design rules

1. **One session authority.** The whole duplex session (config, epoch/turn,
   ledgers, lease, stage request resources, model state, projection state) is
   one object, `DuplexEngineSession`, owned by one `DuplexSessionRunner` on
   the orchestrator loop. Nothing above the engine keeps session state beyond
   a handle (session id, event queue, capabilities, public session object).
2. **Typed contract.** Commands into a session are `DuplexCommand`
   dataclasses (`engine/duplex/commands.py`); outputs are `DuplexEvent`
   dataclasses (`engine/duplex/events.py`). `command_from_realtime()` and
   `DuplexEvent.to_realtime()` derive the OpenAI Realtime JSON, so the wire
   format is never hand-built, and the websocket handler and the inline client
   share one conversion.
3. **Generic bases and the turn-based classes have zero duplex vocabulary.**
   `OmniBase`, `AsyncOmniBase`, `AsyncOmni`, `OmniEngineBase`,
   `AsyncOmniEngine`, `OrchestratorBase` and `Orchestrator` carry only
   template seams; `tests/engine/test_duplex_import_boundary.py` checks that
   importing the turn-based stack loads no duplex module.
4. **Deployment selects the serving stack.**
   `vllm-omni serve` constructs `DuplexOmni` when the pipeline declares
   `duplex_plugin` and the deploy configuration sets `session_mode: duplex`.
   An explicit `session_mode: turn` selects `AsyncOmni` instead, without
   changing the pipeline's duplex capability. In duplex mode, `/v1/realtime`
   serves duplex sessions by default. Clients can explicitly request duplex
   with `/v1/realtime?duplex=1`. The server also exposes `POST /v1/chat/completions`,
   `/v1/models` and `/health`. Other turn-based routes report "not available".
   When the plugin declares `DuplexCapabilities.supports_chat_completions`,
   the chat route uses the ordinary chat service on the duplex engine
   without opening a session.
   Turn-based deployments use the ordinary API initialization and retain
   model capability checks and endpoint restrictions.
5. **Serving is transport only.** The websocket handler does socket I/O,
   wire-envelope validation, command translation, event rendering and the
   attachment/resume/replay bookkeeping; it holds no session state.
6. **No `typing.Protocol`** in the duplex surfaces: the plugin, data plane,
   session state, PCM buffer, stage port and client transport seams are ABCs.
7. **The wire codec is not duplex, and a wire type is not a mailbox message.**
   The event and command *vocabulary* plus its wire rendering, the audio format
   negotiation, the conversation-item rules and the error envelope are model-
   and runtime-agnostic, and split along the three tiers
   [`docs/serving/realtime_duplex_api.md`](../serving/realtime_duplex_api.md)
   already defines: **Tier 1** (identical to OpenAI) is
   `vllm_omni/protocol/realtime/**`; **Tier 2** (OpenAI names carrying our
   extensions) and **Tier 3** (ours alone) are `vllm_omni/protocol/duplex/**`.
   A Tier 2 class *subclasses* its Tier 1 twin and declares only what it adds,
   so the OpenAI surface stays honestly pure --- `session.created` without
   `resume_token`, `input_audio_buffer.append` without `video_frames`. Our
   error **codes** are Tier 3 (`protocol/duplex/errors.py`); only the envelope
   shape and OpenAI's three `error.type` classes are Tier 1.
   What stays engine-side is everything that is *internal representation*
   rather than contract: `DuplexCommand.payload()` renders the session runner's
   mailbox dictionary, whose channel genuinely differs from the client event
   (`session.update` and the three `conversation.item.*` commands all travel on
   `turn.signal`); `engine/duplex/realtime_commands.py` decides which command a
   decoded event becomes; `engine/duplex/realtime_events.py` holds the
   session's projection state. The codec may not import the engine, the
   entrypoints, `model_executor` or the clients
   (`tests/protocol/realtime/test_protocol_import_boundary.py`), and there is
   exactly one implementation of each codec behaviour
   (`tests/protocol/realtime/test_realtime_codec_single_source.py`).
   The dependency chain is `protocol/realtime` <- `protocol/duplex` <- engine /
   entrypoints / clients, and a duplex consumer uses **only** the middle link:
   `protocol/duplex/**` re-exports the Tier 1 names it does not extend, so a
   helper that later needs a duplex-specific version (`convert_input_audio_with_rate`
   resamples to MiniCPM-o's 16 kHz rather than the client's rate) is overridden
   in one file instead of at every call site
   (`tests/protocol/duplex/test_duplex_protocol_facade.py`).
   `DuplexEvent` is therefore a plain alias of `RealtimeEvent` --- an event has
   no engine-internal half --- while `DuplexCommand` is a real class, because a
   command does.

## Package layout

```text
vllm_omni/
├── entrypoints/
│   ├── omni_base.py                 OmniBase (+ abstract _create_engine)
│   ├── async_omni_base.py           AsyncOmniBase (output pump, _route_engine_message seam)
│   ├── async_omni.py                AsyncOmni (turn-based requests)
│   ├── duplex_omni.py               DuplexOmni, DuplexSessionHandle (thin pipe)
│   ├── duplex/                      SERVING (thin)
│   │   ├── serving.py               OmniDuplexSessionHandler
│   │   ├── realtime_input.py        RealtimeEnvelope (query rules, first message), parse_resume_request
│   │   ├── session_attachment.py    DuplexSessionAttachmentRegistry (resume tokens, replay journal)
│   │   ├── audio_encoding.py        encode_audio, injected into DuplexOmniEngine for the plugin's data plane
│   │   ├── openai.py                dispatch_realtime_websocket (turn-based /v1/realtime, when duplex mode is not selected)
│   │   ├── warmup.py                startup warmup probe; holds native session admission after WebSocket acceptance
│   │   └── websocket.py             websocket send/close/receive helpers
│   └── openai/api_server.py         builds DuplexOmni for duplex models; session-backed app state
├── protocol/                        SHARED WIRE CODEC (no engine / no model / no transport)
│   ├── realtime/                    the OpenAI Realtime API itself
│   │   ├── events.py                RealtimeEvent + OpenAI's 30 server events (20 ship as Tier 1;
│   │   │                            10 have a Tier 2 twin in protocol/duplex)
│   │   ├── commands.py              RealtimeCommand + OpenAI's 10 client commands (8 Tier 1,
│   │   │                            2 with a Tier 2 twin) --- wire_type + fields, no payload()
│   │   ├── formats.py               audio format spellings, what is supported, per-session validation
│   │   ├── session.py               session-object readers; RealtimeInputDefaults (append defaults)
│   │   ├── items.py                 conversation item shape, truncation, transcripts, camera frames
│   │   ├── audio_input.py           decode_audio_append -> RealtimeAudioAppend; client speech hints
│   │   ├── audio.py                 PCM / G.711 / WAV decode, resample, re-encode
│   │   ├── errors.py                RealtimeProtocolError (the envelope's exception type)
│   │   └── capabilities.py          RealtimeProtocolCapabilities: what one consumer can serve
│   └── duplex/                      Tier 2 + Tier 3, and the one door a duplex consumer uses
│       ├── __init__.py              re-exports the Tier 1 helper functions (audio, formats,
│       │                            items, session, capabilities) so the engine never
│       │                            imports protocol/realtime directly
│       ├── events.py                the whole 44-event vocabulary: 20 Tier-1 re-exports,
│       │                            10 Tier-2 subclasses (session.created + resume_token, ...),
│       │                            14 Tier-3 events (listen/speak, playback, resume, ...);
│       │                            DuplexEvent = RealtimeEvent
│       ├── commands.py              the whole 17-command vocabulary: 8 Tier-1 re-exports,
│       │                            2 Tier-2 subclasses (append + hints, commit + final),
│       │                            7 Tier-3 commands (barge_in, playback.ack, ...)
│       └── errors.py                our error-code vocabulary (Tier 3) + RealtimeProtocolError
├── engine/
│   ├── omni_engine_base.py          OmniEngineBase (stage processes, orchestrator thread, queues, RPC)
│   ├── async_omni_engine.py         AsyncOmniEngine (turn-based request building)
│   ├── duplex_omni_engine.py        DuplexOmniEngine (session message surface, creates DuplexOrchestrator)
│   ├── orchestrator.py              OrchestratorBase + Orchestrator
│   ├── duplex_orchestrator.py       DuplexOrchestrator (+ DuplexOrchestratorRequestState; implements DuplexStagePort)
│   └── duplex/
│       ├── commands.py              mailbox half: DuplexCommand.payload() + the mailbox `type`,
│       │                            paired with each protocol command; command_from_realtime
│       ├── realtime_commands.py     duplex binding of the codec: decoded event -> DuplexCommand,
│       │                            DUPLEX_REALTIME_CAPABILITIES, duplex_response_format
│       ├── events.py                re-export shim (DuplexEvent = RealtimeEvent) + the runner's
│       │                            epoch-filter sets DOMAIN_TERMINAL_EVENTS / MODEL_OUTPUT_EVENTS
│       ├── delivery.py              DuplexOutputBuffer (bounded output shared with the session handle)
│       ├── realtime_events.py       RealtimeProjectionState: internal event -> typed events
│       ├── messages.py              queue envelopes (Open/Close/Resume/Touch/Command/Result/Event), DuplexSessionError
│       ├── config.py                DuplexSessionConfig, DuplexCapabilities, ResponseCreateOptions
│       ├── contracts.py             DuplexFence (session_id, epoch, turn_id), stage request records, DuplexStagePort
│       ├── plugin.py                DuplexModelPlugin, DuplexModelSessionState, DuplexDataPlane, PcmAppendBuffer ABCs
│       ├── turn_detection.py        server-side VAD turn detector used by the session
│       ├── audio.py                 compatibility re-export, via protocol/duplex
│       ├── vad.py / intermediate.py
│       ├── response_judge.py        post-ASR judge: does a committed turn need a reply
│       └── session/                 one engine-resident session and everything that runs it
│           ├── engine_session.py    DuplexEngineSession: ledgers, lease, fence, stage resources, append sequencing
│           ├── runner.py            DuplexSessionRunner (per-session mailbox on the orchestrator loop)
│           ├── manager.py           DuplexSessionManager (admission, backpressure, reaper, dispatch)
│           ├── context.py           DuplexSessionContext / DuplexRunState: what the runner shares with its components
│           ├── emitter.py           SessionEmitter: projection, epoch filter, domain effects of a terminal event
│           ├── model_channel.py     ModelChannel: submit an append, project stage output, continue a turn
│           ├── memory_runtime.py    SessionMemoryRuntime: execute private model-planned memory requests
│           ├── control.py           SessionControl: server VAD and the events that reconfigure it
│           ├── append_task.py       AppendAttempt: one append in flight and the rollback its failure owes
│           ├── input_clock.py       InputClock: model units and input acknowledgements of input-clocked sessions
│           ├── helpers.py           pure reads and payload builders over a session
│           ├── lease.py             DuplexLeaseState (idle TTL, disconnect grace, resume generation)
│           └── overlap_policy.py / commit_policy.py / playback_ledger.py
├── config/stage_config.py           PipelineConfig.duplex_plugin; DuplexSessionRuntimeConfig
├── model_executor/models/minicpmo_4_5/duplex/plugin.py   MiniCPMO45DuplexPlugin (+ data_plane, input, policy, ...)
├── model_executor/models/nemotron_voicechat/duplex/plugin.py   NemotronVoiceChatDuplexPlugin (+ data_plane, input, capabilities)
├── model_executor/models/personaplex/duplex/plugin.py   PersonaPlexDuplexPlugin (+ stage0, data_plane, input, policy)
├── model_executor/models/qwen3_omni/duplex/plugin.py   Qwen3OmniDuplexPlugin (+ input, session)
├── model_executor/models/aura_omni/duplex/plugin.py   AuraDuplexPlugin
└── clients/
    ├── duplex.py                    DuplexClientBase (ABC), DuplexClient (websocket), client-side events
    ├── inline_duplex.py             InlineDuplexClient (in-process, over DuplexOmni)
    ├── minicpmo_4_5.py              MiniCPM-o 4.5 session preset
    ├── nemotron_voicechat.py        Nemotron VoiceChat session preset
    └── personaplex.py               PersonaPlex session preset
```

## Session identity

- **The server allocates every session id.** `DuplexOmni.open_session`
  generates `duplex-<uuid4 hex>`; a `session_id` / `id` key inside the
  Realtime session object is ignored (Realtime clients echo the session object
  back). The allocated id reaches the client in `session.created` and is the
  only handle for `session.resume`, `close` and every command.
- **Ids are never reused** within an engine's lifetime, so the id alone
  identifies a session. There is no incarnation counter: stage request ids are
  `duplex-s.<b64 session id>.e.<epoch>.r.<role>`, model-side per-session state
  is keyed by `session_id` alone, and a command, close, touch or resume for an
  id the manager no longer holds is answered with `unknown_session`.
- **Request staleness inside a live session is epoch-based.** `DuplexFence
  (session_id, epoch, turn_id)` is an engine-internal identity: every stage
  request is bound to the fence it was submitted under, destructive cancels
  advance the epoch, and tracked tasks re-check the epoch after each `await`.
  Native MiniCPM interruption retains the request and epoch; an ordered
  control unit and model-turn filtering isolate cancelled output instead.
- A closed WebSocket detected while sending a control reply follows the same
  disconnect path as a failed read. Once the client has its resume token,
  a resumable session can reconnect during the engine lease grace period.
- **Resume identity** is `(session_id, resume_token, expected_lease_generation)`:
  the token belongs to the attachment registry, the lease generation is the
  engine-side compare-and-swap.

### Authoritative history snapshots

`DuplexEngineSession.history_snapshot()` synchronously captures a
`DuplexHistorySnapshot` on the session owner's loop, without an `await`.
Its aligned tuple columns are `messages`, public `item_ids` (possibly `None`),
internal `source_ids`, and `source_revisions`, together with one
`history_revision`. Unresolved history placeholders are omitted from every
column. The record is frozen; nested protocol dictionaries and lists are
detached, mutable copies for plugin compatibility. Text, bytes and opaque
media payloads are shared, rather than cloned. Consumers must treat opaque
payloads as read-only. Session mutation methods own authoritative writes.

Every non-placeholder history insertion must call `_track_history_message`,
and removal must call `_forget_history_message`, keeping the source map complete
for snapshot capture and hard-cutoff updates. Hidden placeholders are untracked.

The default prompt path uses `session.history_for_prompt()` to capture aligned
history and item IDs while preserving Qwen retained-PCM identity. Like
`session.history` and unlike `snapshot.messages`, it copies only top-level
message dictionaries; nested
protocol/media containers and payloads remain shared with authoritative history
and must be treated as read-only by prompt consumers.

A source ID is allocated monotonically when a message becomes visible and
is never reused within that session. Replacing a public item's contents
preserves its source ID. Deleting it retires the source; recreating the same
public item ID allocates a new source ID. A late item-ID binding preserves
the source ID and advances its revision. New sources start at revision zero.

Content edits, accepted changes to heard-prefix evidence, and tighter
permanent audio cutoffs advance the affected source revision and the global
history revision. A cutoff change can advance revisions even when the text
stays equal. Appending or deleting a source advances the global revision.
Equal-value replacements, rejected operations, hidden reservations, and
internal playback/cache cleanup alone do not. Revisions are monotonic change
tokens, not operation counts; one operation can perform multiple writes.

Epoch changes fence in-flight work independently of source validity.
Re-leasing the same live session on resume preserves IDs and revisions;
dropping the session drops this state. Snapshots do not imply persistence
across process restarts. Existing prompt construction remains unchanged;
stage views and Qwen L2 memory consume these snapshots without changing Session
history ownership.

### Derived context and per-stage views

`DuplexEngineSession.context_ledger` holds derived nodes. A node records the
`(source_id, revision)` pairs it was built from and the IDs of its parent
nodes; parents always have smaller IDs. Nodes never write to history or
advance a revision, and node IDs are never reused.

A node is valid only while every recorded source has the recorded revision in
the current snapshot and every parent is valid. `refresh(snapshot)` walks the
nodes in ID order and prunes the invalid ones, so a content edit, a transcript
update, a deleted source, an accepted heard prefix or a tighter hard cutoff
removes the affected nodes and all of their descendants. An epoch change alone
removes nothing. `add_node` admits a node only if its sources and parents are
valid against the snapshot it is given, so a result computed from older
sources is rejected when checked against a current snapshot. Admission with
a historical snapshot does not displace a newer L1 source lookup; duplicate
L1 nodes for the same source revision are rejected through either admission
API. Callers refresh against a current authoritative snapshot before reading
valid nodes.

`get(node_id)` reads a node after refresh. `remove(*node_ids)` explicitly retires
nodes and their descendants, preserving unrelated nodes and L1 lookup indexes.
`replace_summary(snapshot, sources=..., replaces=..., message=...)` validates new
source references and all replaced summaries against the supplied snapshot. It
copies the complete transitive source dependencies into the new `SUMMARY`, then
removes the old summaries and their descendants. The new node has no parent edges,
so retiring old summaries does not invalidate their replacement. Invalid sources,
missing replacements, non-summary replacements or message-copy failures leave the
ledger unchanged. This API does not refresh implicitly: the caller supplies the
current authoritative snapshot for result acceptance.

Admission detaches message dictionaries, lists and tuples from the caller while
sharing opaque payloads. Batch admission prepares every message before writing
nodes, so a preparation failure leaves the graph and next node ID unchanged.
The ledger owns admitted message containers; node readers must treat them and
opaque payloads as read-only. Rendered views are detached from ledger messages.

A plugin opts a stage in by returning a `DuplexContextViewPolicy` from
`context_view_policy(stage_id=..., runtime_config=...)`. The default is `None`:
the prompt config is built exactly as before and no L1 view is rendered. With a
policy, `conversation` stays the authoritative history and the stage also
receives `conversation_view`, a list aligned one-to-one with `conversation`:

- User messages before the `keep_media_user_turns` most recent user runs
  (consecutive user messages) drop their `audio_url` and `image_url` parts and
  keep their text. The transcript is added as a text part when no text part
  already carries it.
- A user run is never emptied. If every message in a run would be empty, the
  whole run is passed through unchanged.
- Assistant, system and tool messages are never rewritten. Assistant text
  already reflects the accepted heard prefix.

This is a candidate context view, not a complete prompt: with a zero-keep
policy, unanswered input is eligible too. Plugins must preserve current
request media from `conversation`, and keep binding audio and validating
sources against it. ModelChannel reuses the snapshot captured for item IDs
when rendering the view, so both come from the same capture. Policy config
is deployment-owned; plugin request runtime state is a separate input.

Qwen3-Omni opts in its Thinker stage when
`duplex_session.context_keep_media_turns` is set (default `null`). Its default
`recent` policy formats older user items from the view, including mixed
text/media items. The experimental Qwen history policies instead select original
turns and ledger summaries using their own context and media budgets; the L1
candidate view does not override that selection.
Dropped images are never decoded, and a text-only view replaces old audio
even while its payload remains in the retained audio slots. A turn whose
audio left those slots keeps its available transcript instead of being
dropped. The current unanswered user input remains verbatim, including during
tool continuations, after intervening system instructions, and for audio and
image items when the knob is `0`.
The 16-message window, the
audio-slot limits and the no-empty-run fallback are unchanged.

## Session lifecycle

```text
open   DuplexOmni.open_session(config)
         -> engine.open_session_async(session_id, DuplexSessionConfig)      [RPC]
         -> DuplexSessionManager.open: admission (max_sessions, bounded wait for closing slots),
            plugin.validate_client_extra_body / prepare_runtime_config, DuplexEngineSession,
            Stage0 request id reserved (ensure_stage_request), DuplexSessionRunner.start()
         -> first event: SessionCreated (announces the allocated id)
command  handle.submit(DuplexCommand)
         -> engine.submit_command_async -> DuplexSessionCommandMessage on the request queue [one-way]
         -> DuplexSessionManager.dispatch: unknown_session / input_backpressure checks, then runner mailbox
output   DuplexOrchestrator._intercept_stage_output -> runner.on_stage_output -> mailbox -> typed events
         -> session's bounded output buffer -> handle.events(); closure and errors without a live session
            use output_sink (DuplexSessionEventMessage) -> DuplexOmni._route_engine_message
detach   DuplexOmni.detach_session(expected_lease_generation) -> touch(DETACH): engine-owned disconnect
         grace, refused for a lease newer than the one the caller held; expiry -> SessionExpired
resume   DuplexOmni.resume_session(expected_lease_generation) -> lease CAS keyed by the control id (a replay
         answers with the generation it produced); the existing handle is re-entered. A caller cancelled
         mid-RPC observes the outcome afterwards (replaying until the engine answers) and settles a landed
         resume: the generation goes to the resume waiting to activate, else to the connection still
         attached, else the lease is detached again
close    DuplexOmni.close_session -> close RPC; the manager tears the runner down, then the stage cleanup
         (abort submitted requests, release reserved ids), then SessionClosed, then the RPC result.
         SessionClosed is emitted after the cleanup attempt (in a finally), so it is also sent when the
         stage cleanup failed; in that case the admission slot is intentionally retained and the cleanup
         is retried by the reaper. When the frontend is full, up to one open per closing slot
         can wait up to 15 seconds for actual release. An open that finds no available slot
         after that wait can still be refused with resource_exhausted.
reap     DuplexSessionManager.reaper_loop: idle TTL / disconnect grace expiry, cleanup retries
```

### Concurrency and ordering model of the runner

The runner's session state is owned by the orchestrator asyncio loop and
needs no lock. The output buffer shared with the caller thread uses a lock
for queue updates and the final validity check before delivery.

- **Single writer per session.** `DuplexEngineSession` is mutated only by its
  runner. Inputs reach the runner through one mailbox in this order: client
  commands (from `_request_handler`, in request-queue order), stage outputs
  (`on_stage_output` enqueues an internal item; it does not mutate the session
  inline), timers (silence continuation, bounded auto-response, the input
  clock's timeout check) and internal items (deferred overlap promotion,
  VAD-synthesized commits and markers of refused input in input-clocked
  sessions). Both input-clocked sessions and sessions requesting unit receipts
  queue stage progress behind output and settle append tasks on the mailbox.
  The default clock observer accounts for synthetic silence in stage order
  without advancing client audio time or awaiting response continuation.
  The mailbox worker processes items one at a time.
- **Slow work is not awaited inline.** An `AppendAudio` handler reserves
  bytes, then schedules a tracked append task on the per-session append tail:
  the task awaits `_offload(decode/resample/VAD)` on a dedicated
  `ThreadPoolExecutor` owned by the manager, then `plugin.plan_append`, then
  `stage_port.submit`. The worker returns to the mailbox immediately, so a
  later `CancelResponse` is not blocked behind an in-flight append.
- **Re-validation after every `await`.** A tracked task captures `(epoch,
  turn_id)` when it starts and re-checks them before the stage submit and
  before committing ledgers; a task that finds the epoch advanced rolls back
  its PCM reservation and exits.
- **Buffered commit prefixes.** A model buffer may reserve non-terminal units
  before its terminal commit payload. The runner submits these in wire order
  with `force_listen=True` and waits for append acceptance before acknowledging
  the commit. A commit that must wait for an active response holds those
  prefixes and submits them, still in wire order, when that response ends,
  before the retained terminal payload. Reservations keep their normal rollback
  ownership. MiniCPM uses this path to preserve separate buffered VISION units
  and a following speech tail in manual commit/response sessions. Native
  resumable responses also defer video-only commits. If response creation is
  disabled on the commit, a later explicit `response.create` must drain the
  held prefixes before submitting the terminal payload.
- **Input acceptance and consumption are distinct.** A native commit with
  `processing_required: true` acknowledges queue acceptance. The model carries
  the committed input item identity through Stage0; after that unit finishes,
  the session publishes `input.processed` with the same item and epoch and its
  listen decision. The Thinker-only pipeline classifies the acknowledgement
  on the session mailbox using the text projector's current token position.
  Multi-stage routing also bounds each decision to tokens produced since the
  previous Stage0 segment ended, including length stops. The terminal scheduler
  output supplies the generation token count before the request is reset.
  An earlier unit's listen cannot acknowledge the new input. Unattributed errors
  after commit can settle a failed sample at the full drain deadline.
  In a mixed prefill/decode batch, each row publishes its input identity only
  when that row finishes prefill. The orchestrator retains the first nonempty identity through the
  segment's terminal decode and clears it at the boundary. Intermediate
  snapshots carry only the identity. For a speaking unit the benchmark waits
  for the response belonging to its model turn to finish. If that response is
  already bound when Stage0 acknowledges the input, the acknowledgement carries
  its stable response ID. A response reserved during a resident interruption
  acquires its model turn when Stage0 confirms the interruption. A standalone tool
  call carries the same epoch and model turn ID on its response. Sage classifies
  a delegate with an empty query as a listen. A turn that ends
  without output, including at the continuation limit, emits a terminal listen
  with the same epoch and turn ID. A later padding
  unit's listen can arrive while that response is still in the Talker.
  Models opt in through `supports_input_processing_ack`; commits without a
  distinct submitted item do not advertise the barrier. This includes deferred
  commits that can still be coalesced behind an active response. Cancellation fences
  consumption events by epoch like other session outputs.
- **Coalesced camera commits.** Single-terminal models such as JoyAI combine
  frames from retained camera commits in capture order. The newest commit
  owns the response while earlier committed frames remain available to model
  memory. Retained frames continue to consume the pending-input byte budget
  until submission or cleanup. Before commit, the model's frame buffer applies
  its sampling policy, such as retaining only the latest camera frame.
- **Destructive cancel is atomic at the session.** By default, `CancelResponse` / `BargeIn` advance
  the epoch, cancel tracked append tasks, abort the owned stage bindings
  through the stage port and emit the cancelled terminal events before
  yielding. An append task already past its last check is harmless: its stage
  request is bound to the old epoch's request id, which the abort covers, and
  the base never emits session-owned outputs to a client.
- **Native MiniCPM interruption retains the Thinker.** For automatic resumable
  sessions, `response.cancel`, `output_audio_buffer.clear`, explicit barge-in
  and overlap-policy barge-in stop the response and invalidate its queued
  audio immediately. While a response is running, `silence_continuation_max_lead_units`
  (adaptive default `2` once `playback.ack` is observed; `0` or `false` disables)
  bounds how many unacknowledged audio units synthetic silence continuation may
  run ahead of client playback. Once a session sends `playback.ack`, the
  adaptive cap remains active for the rest of the session, so clients that opt
  into ACKs must keep advancing `playback.ack` during active playback (or set
  `0` / `false` if they only acknowledge at `response.done`). Each unit with
  outstanding PCM consumes one
  slot, even when it produces less audio than one input chunk period. Once
  playback catches up, clearing a partial
  real input also lets a deferred silence continuation resume.
  On interruption, `ModelChannel` resolves `rollback_after_seq` from the
  per-unit audio span ledger against `playback.ack`. The rollback boundary
  stays after the last unit with any acknowledged audio, or any emitted audio
  before the first acknowledgement. A hard truncate retains its cutoff for the
  latest response even after generation ends and its playback cursor is released.
  The native truncate signal uses the same validation and playback update as
  the Realtime item command. Beyond the most recent 128 submissions, settled
  audio-producing units retain their input sequence and playback span, alongside the first
  synthetic boundary in a silent stretch. Real LISTENs in that stretch add no
  rollback points. The session compacts its ledger as stage results settle, even
  when the client stops sending inputs. The next submission carries all newly
  settled idle ranges. The scheduler and worker release their checkpoints
  whether eviction precedes or follows that submission.
  Each unit enters the ledger before stage
  submission so early outputs can identify it. A failed submission removes
  its entry. When PCM arrives before the Stage-0 decisions, the session matches
  segments to SPEAK decisions in order. An interruption during that interval
  preserves the latest input that could have
  produced heard PCM, using segment order and the inputs submitted when each
  segment started. Each accepted interruption retires the
  preceding playback ledger. Units carried from an earlier epoch remain
  eligible for window eviction but cannot be rolled back by the new epoch.
  When trailing Stage-0 units exist after `rollback_after_seq`, the MiniCPM scheduler window policy
  rolls back the unplayed tail in place via
  `MiniCPMO45DuplexWindowManager.truncate_tail_blocks` (or falls back to
  `replace_streaming_prompt` when the duplex window manager is absent): unplayed
  `silence_continuation` units and their generated assistant speech leave KV and
  repetition-penalty history outright, including synthetic units that decided LISTEN.
  Both window modes retain the sampling boundary for evicted units that playback
  can still roll back. In-place compaction ends at a unit the worker has already
  closed. A header sharing a KV page with the first unit, eviction of the
  unit currently being finalized, and placement of a carried window all use
  prompt replacement. A barge-in after the audio has drained can still remove
  silent synthetic units belonging to the completed response.
  If a context window already folded an
  unheard unit into its previous-text prefix, the scheduler replaces the
  prompt and the worker restores the sampling history before that unit.
  Unplayed real media units still in the window replay
  from their cached Stage-0 pure input embeddings closed with `<|listen|></unit>`
  (`input_length + 2`) without re-running audio or vision encoders. If the worker
  lacks the planned inputs or their sampling-history boundary, it fails the
  affected request. Through the
  existing append tail, the plugin inserts
  `<|turn_eos|><|listen|></unit>` to close the preceding kept unit, replacing its
  uncomputed speech terminator, then opens an empty `<unit>` with forced LISTEN.
  Stage 0 uses its own EOS token ID, so audio-only sessions can interrupt
  without an orchestrator tokenizer. EOS must close the interrupted speech
  unit. Placing it in the new control unit can make the model continue the
  cancelled answer after a follow-up. Window accounting includes EOS in the
  closed unit. A successful interruption keeps the request and epoch. In-place
  truncation reuses the cached system and reference prefix and retained history.
  Prompt replacement rebuilds that prefix and the retained units from cached
  embeddings. A new epoch that inherits a window also inherits its accepted
  sampling history as the rollback point for the first input. Buffered and
  already submitted input remains owned by the stream.
  Stage 0 confirms the marked control when its segment stops on LISTEN, even
  if the previous segment reached its length limit immediately after turn EOS.
  This routing decision advances the bridge and releases output suppression
  for the next model turn. Late output from cancelled turns stays suppressed,
  including a Thinker length error from a cancelled unit. Audio waiting for
  its transcript can be delivered with terminal text on the same turn. The
  projector releases any remaining buffered audio when that turn closes.
  Late cumulative PCM advances the cursor only while it still belongs to the
  same waveform. When a restarted waveform grows past its first real prefix,
  delivery resumes at the end of that prefix even if the new snapshot has
  reached the old waveform's length. Older turns can no longer advance its
  cursor. The next Talker handoff starts its normal new-turn state. The
  session advances its output turn without invalidating input reservations
  already inside `submit`.
  Repeated interruptions retain their order relative to intervening inputs;
  output stays suppressed until all queued controls finish. An unforced text
  append or explicit audio commit can reserve a cancellable response during
  suppression. It keeps its ID and response options; the last control
  completion binds it to the confirmed next model turn before output resumes.
  It must not complete empty merely because admission captured the cancelled
  turn. Input-clocked
  sessions keep accounting for submitted units; the control carries zero input
  duration. Pending audio awaiting transcript belongs to its model turn;
  control completion discards cancelled turns' pending audio so it cannot
  consume the next turn's text. The Talker-to-Code2Wav bridge also discards
  buffered codec frames, transcript and left context when the model turn
  advances without a normal turn end. It starts a fresh vocoder cache epoch
  if the previous turn sent payloads, and rejects late older-turn callbacks.
  If no payload was sent, the next turn still owns the initial reference-audio
  payload. Normal turn ends advance the cache epoch only once.
  The first unforced text append that opens a response
  after interruption uses the seeded user/assistant role delimiters. Its
  user text follows the closed control unit and precedes the new assistant
  `<unit>`. This boundary distinguishes the question from speech already in KV
  if the cancelled reply spanned multiple units.
  The first unforced text reply after interruption starts with `<|tts_bos|>`:
  the text API requests an answer, rather than a continuation of the old speech
  or an empty turn. Forced-listen inputs retain this restart until a reply;
  generated speech consumes it, so later text does not restart an active turn.
  Audio input retains the native listen/speak decision.
  If control submission fails, including behind
  a rejected append, the runner uses destructive input cancellation with
  reason `interruption_control_failed`. This retires the epoch and queued
  input before allowing new replies; it does not wait indefinitely for LISTEN.
  `input.cancel`, manual response sessions, context invalidation and
  teardown retain destructive cancellation. Plugins opt into ordered interruption
  via `interruption_payload`. Only the `duplex_interruption` control enables the
  per-unit playback ledger. Fish Audio uses `resident_interruption` to stop
  downstream audio without tracking units for KV rollback. MiniCPM-derived tool
  plugins retain their epoch cancellation contract.
- **Tool calls settle once, and the epoch settles them.** A function call the
  runtime exposes to the client (`response.function_call_arguments.done`) is
  recorded in a session-owned ledger before it is emitted, and its
  `function_call_output` is admitted only against that record:
  `pending -> accepted | timed_out | cancelled`, one transition, no rebinding
  of a call id, and terminal records kept as tombstones until the session
  closes. A client can also settle one call with `function_call.cancel`. Conversation history is not admission authority -- it is history-wide
  and epoch-blind, so a result arriving after a barge-in could otherwise be
  admitted against a call the session had already moved past. The epoch
  consequences hang off the single epoch-advance path: pending calls from older
  epochs are cancelled (or, with `function_call_interrupt_policy: keep`, move to the new
  epoch and stay answerable), and a result the model accepted but never consumed is
  retired from the runtime so the new epoch cannot speak it. A retired or
  already-consumed generation stays *named* in the worker-facing runtime config
  (model-owned state is per resumable stage request, and a cancel moves the
  session to a different one), so the next request starts above what the
  previous one took instead of re-speaking it or rejecting the next result as
  missing; a generation that only *looks* missing is still refused by the
  worker. Eligibility is the
  origin epoch plus the settlement, never the current turn: a model turn
  completing while the client answers does not invalidate the result, and the
  continuation it triggers targets the turn that is current at admission.
  An optional deadline (`extra_body.tool_result_timeout_s`, off by default)
  times a pending call out; its timer callback only enqueues the call identity
  onto the session's mailbox, so the deadline decision is serialized with every
  other command instead of running inside an `asyncio` timer callback.
- **Ordered event stream.** Because the epoch bump and every emission happen
  on one loop in program order, nothing can be emitted for an old epoch after
  its terminal event; `runner.emit()` still drops a terminal carrying a stale
  epoch and stamps `epoch` on every event for clients that filter
  defensively. In this experimental follow-up, public output goes directly to
  one bounded buffer shared by the engine and `DuplexSessionHandle`. Accepted
  cancellation removes queued `AudioDelta` events for that response through
  the cancelled epoch. Text increments, audio/transcript completion markers,
  other responses and normal completion retain FIFO order. The consumer also
  checks an event already taken from the buffer: WebSocket delivery repeats
  that check under the connection lock, before sequencing and journaling.
  Already sequenced replay entries are unchanged; already delivered audio
  still requires the client to stop its own playback.
- **Backpressure before the mailbox.** `DuplexSessionManager.dispatch`
  checks `max_pending_input_bytes_per_session` and reserves a pending turn for
  `Commit` before the put; a rejected command is answered with
  `ErrorEvent(code="input_backpressure")`.
- **Per-response stage metrics.** `_route_output` computes the per-segment
  `StageMetrics` before calling `_intercept_stage_output`; the runner
  accumulates the snapshot into the active response, so
  `ResponseDone.stage_metrics` and `metadata.vllm_omni.stage_metrics` on the
  wire keep their meaning.
- **Session stats (busy RTF, RFC #8325).** Opt-in with
  `duplex_session.collect_stats`. `ModelChannel` stamps each Stage-0 append's
  envelope with `duplex.perf_chunk = [epoch, seq]` (a seq retried after a failed
  submit gets a fresh id, so the aborted submit's late spans are ignored).
  The orchestrator copies the producing step's chunk ID into forwarded updates.
  The runner includes it in connector payloads as `meta.duplex_perf_chunk`.
  Stage schedulers (`DuplexStageWorkRecorder`) time
  every step of a request that carries a chunk and return the spans on
  `OmniEngineCoreOutput.stage_work`, which the orchestrator hands to the
  session as it collects them. For MiniCPM-o 4.5 duplex, early audio and vision
  work can run on a separate encoder before Stage 0 schedules the append.
  The encoder measures host-side model dispatch with the same monotonic clock,
  excluding RPC queueing and embedding transfer. Stage 0 reports those spans
  when it consumes the prefetched embeddings. Fused requests share a span and
  the turn union counts overlapping work once. Foreground encoding already
  falls within a scheduled step. These intervals do not measure CUDA kernel
  duration. `DuplexEngineSession.perf`
  (`SessionPerfLedger`) groups chunks by turn with their acceptance times and
  spans (a chunk is done at its last span end), and records each turn's emitted audio through the
  response it belongs to; turns close on model-turn completion, barge-in or
  close. The runner answers `session.stats.get` from the ledger on
  the ordered mailbox; clients derive busy RTF and stall ratio
  (`vllm_omni.benchmarks.duplex_session_metrics`). A turn is reported final
  only after the model turn completed, its responses ended and every chunk was
  handled; cancelled turns never become final, and later spans are counted in
  `late_spans`. With the flag off nothing is stamped or attached, and stage
  schedulers check only newly scheduled requests. Single-host only: the API and
  stage processes must share one `CLOCK_MONOTONIC`. Both the head and
  headless replicas reject
  `--duplex-collect-stats` and `duplex_session.collect_stats: true` in
  distributed stage mode before starting workers. A distributed head can
  accept remote replicas after startup even if all initial replicas are local.
  Local multi-process deployments can collect statistics.

Model plugins may opt into one bounded auxiliary request per Session. The
Session-owned `SessionMemoryRuntime` gives it a separate resource identity,
submits and terminates it at the selected stage, and intercepts its output and
errors before response policy, speech routing, playback history or response
metrics. The plugin receives immutable
committed history and owns prompt/result formatting and source validation. Sources
can cover text, images or model-owned derived state. The helper checks the epoch,
session configuration revision, operation identity and plugin source validity before
mailbox writeback. Appending newer history can preserve a stable prefix; editing
or deleting its evidence invalidates it. Cancellation and close abort owned
requests. A failed cleanup retains its resource for teardown retry and prevents
new auxiliary work from accumulating behind it. Each auxiliary cleanup attempt
uses the shorter of five seconds and the model request timeout, keeping long
generation deadlines separate from this cancellation-safe cleanup wait.
The configuration revision tracks adopted Session settings; model-owned chunk
and tool progress retain their existing stage generation and preserve pending
memory work while its source remains valid.
The plugin supplies a stable work key and whether work can enter the existing
stage queue during an ordinary observation. Explicit user interaction takes
priority through cancellation after its append plan passes validation, and
suppresses restart until its turn completes. Rejected input leaves an in-flight
summary running so it can release memory capacity for the next input.
Qwen image-only `conversation.item.create` messages are observations and do not
park background scheduling. An optional exact `<12.500 seconds>` text part is
also treated as observation metadata. Text questions, mixed image/question
messages, audio commits and `response.create` retain interaction priority;
observations arriving afterward do not clear an already pending question.
Within Qwen's summary-aware history, standalone images with or without
timestamps form separate completed groups while no question is pending.
This lets compression progress before the first answer. Pending text, audio,
mixed image questions and the latest frame preceding a question stay
protected until an assistant reply. The default `full_history` renderer
continues to submit all originals and uses its original grouping rules.
Requests may specify short retry delays and a cooldown for subsequent attempts;
failures remain keyed to the same source as newer observations arrive. Background
failures are logged on the server. If a history edit invalidates a prepared
request or its completion, the runner discards it and checks for eligible work
again, even when the source key is unchanged. This does not consume a failure
retry. Success lets the next bounded chunk proceed without waiting for input.
Plugins with `uses_history_context=True` also receive
`bind_history_context(state=..., snapshot=..., ledger=...)` before foreground
preparation, auxiliary planning and auxiliary source validation. The owner first
refreshes the Session ledger; validation and result application run consecutively
on the owner loop without yielding. The hook supplies source authority while
leaving existing model-specific auxiliary request and compression interfaces
unchanged. Plugins that do not opt in retain their existing path.

The committed-history revision lets auxiliary events reuse an unchanged snapshot.
Plugins default to refreshing auxiliary policy while a private task runs. Qwen
sets `refresh_auxiliary_policy_while_running=False`: newly admitted camera items
remain in Session history, while its derived history view is refreshed at the
next preparation or source-validation boundary. This avoids copying and scanning
the growing conversation for each frame while that task already owns the slot.
Foreground preparation still binds current history, and submission and writeback
still validate current source revisions. An epoch change still cancels the task.
The ledger is still refreshed before use, and Qwen compares public source IDs and
revisions before submission and writeback. These checks can grow with retained
history and summary dependencies; they do not provide constant CPU or memory cost.
The runner delegates auxiliary lifecycle and retry state to this helper through
`DuplexSessionContext`, tracks its tasks, and dispatches completion events through
the existing mailbox. Model plugins retain the existing policy hooks and own
content policy, memory tiers, prompts and budgets. Recoverable input-capacity
rejection releases the unsubmitted request and its reservations while keeping
the Session open.

### Semantic turn decisions

`SessionControl` owns a detector per session and offloads its ordered audio
processing to the manager's executor. `SemanticTurnDetector` loads the shared
Smart Turn backend on the first audio chunk; the backend constructor warms the
CPU ONNX session. Silero's candidate pauses trigger subsequent scoring. Each
detector retains the current pause's semantic decision until speech resumes or
the turn resets. At commit, session-correlated logs distinguish a complete
semantic decision from the silence timeout, including whether the preceding
score was incomplete or inference failed. These diagnostics do not change the
wire protocol or the endpoint decision.

Only unfinished response-bound append tasks keep the response gate closed.
A completed task awaiting its cleanup callback does not block a new turn after
barge-in. Active responses and unplayed output retain their own gates.

### Experimental output limits

`max_pending_output_bytes_per_session` defaults to 2 MiB and
`max_pending_output_events_per_session` to 512. The byte limit counts compact
Realtime JSON, including base64 audio, not decoded PCM or Python object
overhead. Audio is already base64-encoded by the producer; counting its length
avoids serializing or decoding that large field again. Neither default has
been tuned from a performance study.

Errors and response endings have an additional 64 KiB / eight-event reserve
and retain FIFO order. One final session-closure notification has an independent
slot, so an exhausted reserve cannot prevent closure or break delivery to
other sessions. If that reserve also fills, an error or response-ending
notification may be omitted; the final session-closure notification still
has its independent slot. Oversized close details (over 4 KiB with generated identity)
are replaced by a compact reason, preserving terminal type and identity.
Late writes after closure are ignored; a locally ended iterator is not reopened
by a late terminal, and a failed open closes the abandoned handle. Events other
than errors are not forwarded once their session's buffer has been removed.
One event held by the consumer is outside the queued budget.

The overflow policy fails the active response without committing its partial
text to history and closes only the affected session. If overflow occurs while
a completion batch is being delivered, its not-yet-queued `ResponseDone` is
converted to failure with its identity and output preserved; any history entry
for that response is removed. An ending already accepted by the buffer is not
replaced or followed by a second ending. After overflow, newly
emitted ordinary events are suppressed, including text/audio completion,
content-part and output-item completion markers. Previously queued non-audio
events retain FIFO order; error and failed response-ending notifications may
use the reserve before the independent closure notification. This differs from
accepted cancellation, which removes only matching audio. See the
[public error and closure fields](../serving/realtime_duplex_api.md#output-limits-and-slow-consumers).
Response-only recovery is not implemented. These limits do not bound the runner's raw stage
output mailbox, replay journal, or client playback queues. The shared buffer
requires the current same-process, separate-thread engine arrangement; it is
not a cross-process delivery protocol. Direct handle iteration and WebSocket
delivery share buffer validity, but end-to-end client behavior still needs
independent real-model verification.

## Session-aware replica placement

The opt-in `duplex_session.replica_policy: least_sessions` policy places each
session on a replica group mapping every stage to a replica, including replicas
attached from headless runtimes on other hosts. The orchestrator owns a separate
session reservation ledger; StagePool's request
bindings continue to describe submitted requests only. Admission reserves a
group synchronously after taking the global admission slot. The group must
have space under `max_sessions_per_replica` on every member replica. Replicas
shared by groups share their capacity counter. Eligible groups are ordered by
maximum reserved-to-capacity ratio, total reserved count, and round-robin
tie-breaking.

The reservation covers opening, active and closing sessions. Failed opens
roll it back; ordinary request completion, response cancellation and epoch
changes do not release it. Session cleanup releases it only after the closing
session is finalized. Every Stage0 submission, downstream forward, prewarm and
derived request uses the session's pinned stage replica. Routing is fixed
before multimodal preprocessing and connector sender information are built.
A conflicting or unavailable pin fails instead of falling back to another
replica.

Replica failure marks the replica unavailable and closes every session in its
reverse index, including idle sessions without an in-flight request. Other
groups retain their reservations and can continue serving. This policy does
not migrate model state. Distributed pins use StagePool's explicit-routing
bindings and hub availability checks; detach notifications also close idle
sessions. Session reservations remain separate from request bindings.
Worker-local state capacity uses the per-replica cap, while `max_sessions`
remains the global service cap. The default `legacy` policy preserves the
existing routing, admission and worker capacity behavior. See the
[configuration reference](../configuration/stage_configs.md#duplex-replica-placement)
for group validation and model capability requirements.

With metrics enabled, `vllm_omni:duplex_reserved_sessions` reports reservations
by model, stage and replica, and `vllm_omni:duplex_admission_rejected_total`
counts global and replica capacity rejections. These collectors are created
on first use by this policy and carry no session ID labels.

### Multiple runtimes and hosts

A runtime is one `vllm serve --omni` invocation. In a stage-based deployment,
each stage-hosting runtime launches local replicas of one stage. One runtime is the head:
it omits `--headless`, serves the API, and owns the master and session
orchestration. Any stage runtime can take this role. The remaining runtimes
use `--headless` and connect to the same `--omni-master-address` and
`--omni-master-port`. A stage can span several runtimes, including runtimes on
different hosts.

For example, the declared stage totals `[1, 3, 1]` can be placed as follows:

| Host | Stage | Local replicas | Role | Runtime arguments |
| --- | --- | --- | --- | --- |
| host0 | 0 | 1 | headless | `--stage-id 0 --omni-dp-size-local 1 --headless` |
| host0 | 1 | 1 | head | `--stage-id 1 --omni-dp-size-local 1` |
| host1 | 1 | 2 | headless | `--stage-id 1 --omni-dp-size-local 2 --headless` |
| host0 | 2 | 1 | headless | `--stage-id 2 --omni-dp-size-local 1 --headless` |

The head's `stages[].num_replicas` declares the cluster total for each stage;
`--omni-dp-size-local` specifies the runtime's local share. For its own stage,
the head resolves the total to `max(configured_total, local_count)`, preserving
the existing CLI override when the configured count is smaller. The first
`local_count` slots launch locally; the remaining slots attach remotely.
Other stages attach remotely in their entirety. The existing unfiltered
`single_stage_mode=True` path keeps all configured replicas local.
The existing frontend-only head keeps all stage replicas remote.

Device pools are split against the runtime's local replica count. For example,
total `3`, local `2`, TP `1`, and `devices: "0,1"` assign GPUs 0/1 to the two
local replicas; the third registration slot has no local device assignment.

`DuplexReplicaPlacement` owns the startup group map and session reservations.
Omitting `replica_groups` generates the Cartesian product of the stage replica
slots, equivalent to a SQL `CROSS JOIN`, for both equal and unequal stage counts.
The example above automatically gets three groups `{0: 0, 1: i, 2: 0}` for
`i = 0, 1, 2`; `[2, 2]` gets all four pairs. The last stage's replica index
changes fastest when assigning group IDs.
Implicit paths are selected lazily from the least occupied replicas at each
stage, preserving the same group IDs and round-robin tie-breaking without
enumerating the product. Diagnostics record stage counts and the total group
count instead of expanding every implicit path. Explicit groups restrict the paths
instead of adding to the generated product. Each session reserves one path;
replicas shared across paths retain one capacity counter. Stage 0 and stage 2
each need a per-replica session cap of at
least three to admit three sessions concurrently. Registration-assigned replica
IDs identify replica slots, not durable host identities; explicit groups do
not establish host affinity.

StagePool owns dispatch and request bindings. A duplex pin reuses
`bind_requested_replica`, including attachment and hub-UP validation, and uses
the existing distributed address-affinity ledger. Internal routing errors are
translated to stage failures. There is no second distributed pin ledger and no
fallback to another replica after a required pin becomes unavailable.
`MembershipController` invalidates the removed address and notifies the
orchestrator. Duplex retirement marks the replica unavailable and closes every
session reserved on it, including sessions with no active request. Generic
request cleanup remains responsible for request bindings.

Group topology is fixed for the head's lifetime. Later attachments do not add
groups or recover closed sessions. This design adds neither elastic placement
nor session migration or automatic restoration of an unavailable group.
The distributed stage topology uses a single API frontend; the existing
`--api-server-count > 1` launcher rejects distributed stage arguments. The
local multi-frontend mode below is a separate deployment mode.

The master address must be reachable from every runtime. Each cross-host
pipeline edge also needs a connector with a suitable remote data plane;
`SharedMemoryConnector` requires its sender and receiver to share a host.
See [Disaggregated Inference](feature/disaggregated_inference.md) for transport
configuration. Control-plane registration alone does not validate a connector's
cross-host data path.

For MiniCPM-o 4.5 on CUDA, keep the deploy profile's native MRv2 runner on all
three stages when selecting `NixlConnector` for remote payload transfer.

### Multiple frontends

`--api-server-count K` reuses the existing local multi-API launcher. The parent
launches all stage cores, each core exposes one IPC endpoint pair per frontend,
and every frontend attaches to every replica. Each frontend has its own
`DuplexOrchestrator`, `DuplexSessionManager` and Python interpreter. Request
`client_index` routes engine output back to the submitting frontend; there is
no central per-frame session dispatcher.

Placement, rather than engine attachment, enforces exclusive ownership. Group
`g` belongs to frontend `g % K`, and only that frontend may reserve its replicas
or submit its session requests. Groups sharing a physical stage replica must
have the same owner, and `K` must not exceed the group count. This validation
also applies to automatically joined groups. Multi-stage joins usually share
replicas across frontend owners, so those deployments must supply explicit
groups with disjoint ownership, such as `[{0: 0, 1: 0}, {0: 1, 1: 1}]` for
two stages with two replicas and two frontends. The global session
budget is divided by floor/remainder across frontends and bounded by each
frontend's owned replica capacity; budgets do not move between frontends.
The reservation lifetime, strict stage pins and worker caps apply within each
owner's groups. With `K=1`, routing and admission behavior are unchanged.

The multi-frontend WebSocket guard allows only `least_sessions` and plugins
without session resume. Credentials, attachment state and replay journals
remain process-local. The shared public address does not provide resume
affinity; supporting resume-capable models would require a separate design.
INET listeners use the existing per-process `SO_REUSEPORT` path where available
(with a shared-socket fallback). Kernel connection distribution is not capacity
aware, so a locally full frontend can return `resource_exhausted` with
`retryable: true` even when another has room. Clients reconnect with backoff;
an established session never moves to another frontend.

With `--duplex-capacity-routing`, the API process accepting a Realtime
WebSocket waits for the initial settings before choosing an owner. It samples
local capacity directly and asks peers over private Unix sockets. It caches
reports briefly and subtracts its own pending opens when ranking owners.
The owner's session manager and replica placement decide admission. The
ingress tries other owners after an explicit capacity refusal, including
owners whose report was full. If a frontend is full while a session is closing,
a routed open gets an immediate refusal so it can try another owner. The
closing session holds its slot until stage cleanup finishes. If the open reply
never arrives, the ingress returns a retryable timeout and stops the
attempt. The owner closes any session it opened. Trying another owner
could create a duplicate session.

On equal capacity, the accepting worker prefers itself. It runs the local
handler directly on the client WebSocket. Only sessions owned by another
worker relay frames over a private Unix socket. The owner inherits the
client's trace. The client receives the owner's close code and reason.
A close frame without a code maps to 1000. Losing the owner connection
without a close frame after admission maps to 1011.

When enabled, warmup runs against the local engine and owned groups rather than
connecting through the public listener. PersonaPlex keeps its opt-in behavior:
`duplex_session.warmup_frames` must be positive. Each frontend keeps its own
warmup completion gate; clients wait at most `DUPLEX_WARMUP_CLIENT_WAIT_S` (180 s)
before being admitted, as in single-frontend mode; there is no all-frontend
warmup barrier. `/health`
retains the engine health check, and a 200 response does not guarantee admission
capacity on the frontend accepting a connection. Only the owner publishes its
replicas' reservation gauges, using Prometheus `livesum` aggregation;
admission rejection counters aggregate across
frontends without changing their label schema.

This mode keeps the current supervisor's whole-service fail-fast behavior on
an engine failure or a frontend's abnormal exit. It does not add frontend
restart, session migration or failure isolation. All-frontend engine attachment
and SHM notification fan-out are unchanged; narrowing SHM wakeups is a separate
optimization. See the [configuration reference](../configuration/stage_configs.md#multiple-duplex-frontends)
and [serving guide](../serving/realtime_duplex_api.md#multiple-frontends).

## Orchestrator seams

`OrchestratorBase` keeps the generic machinery (request handler skeleton,
abort, collective RPC, output loops, stage error and dead-replica handling,
`_route_output`, stage forwarding, prewarm, cleanup, shutdown) and offers
these seams. `DuplexOrchestrator` extends `Orchestrator` rather than sitting
beside it: a seam it does not override falls through to the turn-based
implementation, and `_dispatch_message` hands anything that is not a session
message to `super()`:

| Seam | `Orchestrator` | `DuplexOrchestrator` |
| --- | --- | --- |
| `_dispatch_message(msg) -> bool` | `add_request`, `streaming_update`, `add_companion_request`, `interaction` | open/command/close/resume/touch messages -> `DuplexSessionManager` |
| `_background_tasks()` | — | `[manager.reaper_loop()]` |
| `_shutdown_extensions()` | — | `await manager.shutdown()` |
| `_on_stage_submitted(stage_id, request_id, replica_id, req_state)` | — | bind the forwarded stage request to the owning session |
| `_intercept_stage_output(...) -> bool` | — | hand every session-owned output (Stage0 decision, Stage1 audio) plus its metric snapshot to `runner.on_stage_output`; `True` = do not forward |
| `_handle_forward_failure(...) -> bool` | — | fail the owning session's response and close the session, keep the loop alive |
| `_on_replica_removed(stage_id, replica_id)` | — | retire the detached replica and close its reserved sessions, including idle sessions |
| `_cleanup_request_ids(ids, abort=, release_owners=)` | ignores `release_owners` | brackets `super()` with `close_sessions_for_request_ids` / `defer_request_cleanups` / `finalize_closed_sessions` |
| `OrchestratorRequestState.session_owned` | never set | set by `ensure_request`: no synthetic terminal, no client emission, no terminal re-forward, no auto-cleanup on finish |

`DuplexOrchestrator` also implements the `DuplexStagePort` ABC the manager and
runner use (`stage_count`, `sampling_defaults`, `ensure_request`, `submit`,
`cleanup`, `abort_requests`): the resumable Stage0 request is preregistered at
open with `DuplexOrchestratorRequestState(session_owned=True, session_id,
fence)`, submitted with `submit_initial` on the first unit and
`submit_update` afterwards, and the request's `streaming.bridge_states["duplex"]`
carries the session identity (`session_id`, `fence`, `epoch`, `turn_id`,
`model_turn_id`), the public session config and the server-owned runtime
config for the worker-side model hooks.

## Model plugin

`DuplexModelPlugin` (ABC, `engine/duplex/plugin.py`) is the one class a model
provides, selected by `PipelineConfig.duplex_plugin`; "is a duplex model" is
`duplex_plugin is not None`. It merges the engine policy and the session
policy that used to be two separately configured objects:

| Half | Members |
| --- | --- |
| engine policy | `configure_sampling_params(runtime_config, defaults)`, `plan_append(...) -> DuplexAppendPlan` (the resumable Stage0 prompt for one unit), `decide_output(...) -> DuplexOutputDecision \| None` (e.g. the listen decision on a finished Stage0 segment) |
| session policy | `capabilities(max_sessions)`, `validate_client_extra_body`, `prepare_runtime_config(config, model_config)` (server-owned runtime keys, reference audio resolution), `runtime_config_for_update`, `parse_function_call` (recognize one call), `runtime_config_for_function_output` (feed an accepted result back into that model), `note_published_function_call` (plugin records the originating input), `has_pending_tool_followup` (plugin still has a tool result to answer), `extra_prompt_config`, `runtime_patch_for_submitted_prompt`, `runtime_config_after_response` (keep or drop a result after the response ends), `runtime_config_after_model_output` (consumption acknowledgement), `create_session_state() -> DuplexModelSessionState`, `data_plane: DuplexDataPlane` (projects raw stage outputs into internal events), `data_plane_context(...)` |

Action capture is the one plugin hook aimed at trainers rather than
serving: a model that declares `supports_action_capture` also overrides
`action_capture_stage_ids()` with the stages whose per-step deliveries carry
capture payloads. The contract, the ledger and the retrieval surface are
specified in [Duplex Action Capture](feature/duplex_action_capture.md).

The client supplies tools, receives calls, runs each function and sends
`function_call_output` with `call_id` and `output`. The server publishes
recognized calls through `model_channel._expose_function_call`. The Session
call book (#8758) validates each output and supplies the original `name` and
`arguments` to the plugin.

Qwen3-Omni `parse_function_call` reads Hermes `<tool_call>` tags. A Thinker
chunk can publish multiple calls. `note_published_function_call` records the
history position and source ID from the submitted request. On a result,
`runtime_config_for_function_output` requires the original name and arguments
and queues the pair at its originating position. Before a bare
`response.create`, Qwen drops waiting results whose source ID has been
deleted. When building a prompt, the source ID decides where the pair goes,
so deleting or adding other items does not move it to another question.
Compression preserves that ID. A surviving result can open a
conversation request through `has_pending_tool_followup`. `plan_append`
splices the pairs into the prompt, and `runtime_patch_for_submitted_prompt`
assigns them to the accepted response. Qwen rejects `tool_choice: none`.
Policies with a fixed tool anchor window reject expired calls.

`runtime_config_after_response` settles the pairs when the answer commits.
A response waiting for playback can still own a pair when another response
starts. Cancellation, clearing playback before committing audio and
`realtime_response_conversation: none` return the pair to the waiting list
with its response ID. A late playback acknowledgement can settle that pair.
If a failure prevents playback from ever committing the answer, the retry can
take ownership. See [Tool result retention](#tool-result-retention) for how
completed calls participate in Qwen dialogue.

Nemotron VoiceChat `parse_function_call` reads the data-plane function-channel
event. Its `runtime_config_for_function_output` places the result on a later
frame of the request that is still open. If two or more calls were pending
at the same time, each result includes its original function name and arguments
alongside the output, for example
`<TOOL_RESPONSE>[{"name":"temperature","arguments":{"city":"Tokyo"},"output":29}]</TOOL_RESPONSE>`.
A result can therefore reach the next frame before an earlier call returns.
The session remembers the overlap until each call settles, including a timeout
or cancellation. Suppressed retries retain this context and count as overlapping
with any pending calls. If the session call limit refuses a new call, the
model has still seen the second request, so the pending result also carries
its source. Isolated results keep the original value-only list.

The application-side `DuplexToolRunner` must consume events before generation
starts. It delivers tool output independently of generation, but only requests
continuation after all observed responses end and ACK-only playback is committed.
Results delivered before the same continuation share one follow-up. Failed result
writes stay visible in `undelivered_results` / `delivery_errors`; `retry_result`
resends the cached output after reconnecting without rerunning the handler.
A failed continuation write instead retains the call in `pending_continuations`
with its `continuation_errors` entry; `retry_continuation` retries only that
follow-up. Continuations reserve awaiting-response state before the send can
yield, so lifecycle events observed during the write remain authoritative.
Only results delivered before a follow-up begins are covered by that request.
An acknowledged hard playback truncate retires the targeted playback gate when
generation ends, including when the ACK precedes terminal metadata. Late ACKs
cannot reopen a retired gate; the early-stop marker is removed at response end.
A successful write is not proof of server acceptance, and the runner never sends
playback ACKs on behalf of the application.

The output-decision and concurrent-turn-release hooks receive the current
request's streaming context. A host plugin can use that context to share a
decision with its stage-input bridge without retaining request state on the
shared plugin. For the optional response judge, AURA returns its listen
decision from `decide_output`; the generic orchestrator does not interpret
judge output. AURA resolves its stage roles in `configure_pipeline`, before
serving requests, and rejects missing required roles or duplicate roles.

`DuplexOmniEngine._validate_deployment` loads the plugin before any stage
starts; `DuplexSessionManager.__init__` validates it against the stage
sampling defaults once the stage pools exist. Plugin hooks that may block
(`prepare_runtime_config` fetching `ref_audio`) are awaited in `open()` and
offloaded from the loop.

Input-clocked sessions (`extra_body.clock == "input"`, see the
[API reference](../serving/realtime_duplex_api.md#input-clocked-sessions))
track every model unit (one Stage0 submission) until all of its output has
been emitted. The clock lives in `session/input_clock.py` and exists only for
sessions created with the option; the runner calls it at explicit points: a
client input is admitted (indexed in wire order when the runner takes it on
its mailbox; an input the manager refuses at admission is indexed by an
explicit `runner.input_refused` call in each refusal branch, which only queues
a payload-free marker acknowledged as `rejected`, like an append the runner
refuses before its audio reaches the model, `_refuse_append`; an append server
VAD split into segments is refused from the refused segment on, the segments
before it stay buffered and its `audio_end_ms` says where they end), begins
and ends, a Stage0 submission is created / accepted / finishes, a committed turn is deferred or
its deferred audio is dropped, a cancel advances the epoch, and teardown. Each
stage output puts a `StageProgress` item on the session mailbox *after* the
events of that output, and an append's outcome and the timeout checks are
settled from the mailbox too, so an acknowledgement never overtakes the output
it covers. A command that waits on the mailbox for an append (a commit or
`session.update`) watches the timeouts of the appends still running and gives
up once one of their units is due or timed out, so a stalled submission
cannot keep the timeout check queued behind it from running. A unit takes its
ordinal among its epoch's Stage0 submissions when Stage0 accepts it, and the
n-th Stage0 segment end of the epoch decides that unit (also after the unit
was settled, so late output is never credited to the next unit; a unit
settled before Stage0 accepted it stays matchable until its submission
resolves, and a deferred turn submitted after its reserved slot was settled
takes that settled unit's place unless a client input submitted it); a
non-final stage only ends a unit through a decision, and only
the final stage completes a speaking unit. Two optional hooks carry what only
the model knows. `unit_decision(stage_id, decision, output, context,
runtime_config) -> DuplexUnitDecision | None` labels a decision of a stage
before the final one and says whether it ends the unit's pipeline (default:
any decision does, labelled `listen` when its metadata sets `model_listen`;
a plugin overrides this when some decisions do not end the unit); it is also
asked about every segment end of such a stage that carries no decision
(default: no classification), so a plugin can end a unit whose segment hands
the next stage nothing. It is called when the output arrives and reads the
live output at that moment. Decisions taken on the final stage are not
consulted. `unit_output_complete(unit, final_stage_id, new_output, new_context,
state, runtime_config) -> bool` says when the oldest speaking unit's
final-stage output is complete; `unit` carries only its session-wide index,
its epoch and its ordinal in that epoch, and two flags (the stage before the
final one ended its segment; the final stage ended its segment for it: the
final stage's segment ends go to the speaking units in order, so a unit that
still waits for its upstream segment end does not take the next unit's), and
the engine keeps no output history (default: the final
stage marks one segment end per unit; a final stage that streams across unit
boundaries keeps its own markers or coverage in `state`, which the engine
replaces with an empty dict whenever a cancel starts a new epoch, so frame
coverage is counted per epoch against the ordinal). Later-stage progress
that overtakes the Stage0 segment end of its unit (no unit is speaking yet,
or none still needs that stage's segment end) is held by the clock and
replayed in arrival order when the next unit of the epoch starts speaking.
It is held only while the epoch has a Stage0 submission without a segment
end yet (the unit it can belong to); otherwise, and once the epoch has no
such submission left, it is dropped with a warning, so it never ends a unit
submitted after it arrived. If more than 256 events are held, the clock
drops all of them and holds nothing more for that epoch (logged as an
error): the epoch's later units are left to the timeouts until a cancel.
Progress that arrives while a later unit of its epoch is pending is
attributed to that unit, so a plugin's later stages must not emit progress
(e.g. a repeated segment end) for a unit after it is complete.
A hook that raises is logged once per session and counts as "no decision" /
"not complete", which leaves the unit to the timeouts. A settled speaking
unit keeps its place for its final-stage output, so attribution stays
correct after a stall. Each acknowledgement reports only units created up
to its input. A plugin whose input buffer can cut several units from one
append implements `PcmAppendBuffer.prepare_backlog`; the runner then submits
all of them for that append. The timeouts' defaults are the same for every
model (a per-plugin default is a possible follow-up). A plugin enables the mode with
`supports_input_clock = True` once those hooks match its real unit
boundaries; sessions of other models that ask for it are refused
(`input_clock_unsupported`). A plugin whose committed turn can split into
several Stage-0 submissions for some input modality (vision units it
replays separately, `prepare_commit_prefix`) names the modalities its
clocked sessions do accept in `input_clock_input_modalities`; the session
is then created without the others (`apply_input_clock_capabilities`), so
the modality check refuses them (`invalid_input_modality`). MiniCPM-o 4.5
accepts optional frames alongside audio for automatic streaming only.
Manual and deferred commits can combine several audio units, so clocked
sessions reject video on those paths. The runner rejects
frame-only appends with a processed `rejected` acknowledgement, keeping
independent vision units out of the input clock. Clients align at most one
frame group with each model unit; queued groups are consumed in append order.
Its Code2Wav stage streams across unit boundaries, so
its `unit_output_complete` waits for the Talker segment end and the Code2Wav
output of the chunk that flushes the unit's remaining codes
(`tts_is_last_chunk`). The orchestrator reads each stage's stream
independently, so the flushes of several queued units can arrive before the
first Talker segment end while the engine hands every final-stage output to
the oldest speaking unit; the hook therefore counts the flags in `state` and
consumes them in unit order, the n-th flag completing the n-th speaking unit
(a Code2Wav segment end alone does not complete a unit, so a trailing
control-only turn-end snapshot of the previous unit cannot complete the next
one); a Stage-0 segment that
hands the Talker nothing (`<|speak|>` straight into `<|chunk_eos|>`, or the
chunk terminator drawn as the unit's first decision) is forwarded as an
empty hand-off, which the Talker closes like any segment, so every speaking
unit has a Talker segment end and a flagged Code2Wav output of its own and
the default `unit_decision` is enough; and its input buffer implements
`prepare_backlog`. The flag marks the end of what the bridge hands Code2Wav
for the unit, not of its audio: the vocoder's lookahead, and a remainder
shorter than 5 frames that the connector carries into the next unit's first
chunk, put the unit's last codec frames (usually 200–440 ms of audio; no
structural bound) into audio emitted with the next unit, as in real-time
operation, so the codec path is the same with and without the clock. Only
the chunk that ends the turn flushes everything; the API doc states this lag
in the model's entry.

What a plugin must guarantee before it opts in:

- Stage0 ends every accepted submission with exactly one segment end, in
  submission order, and the unit's decision (if any) is taken on that
  segment-ending output. An extra or missing segment end (e.g. a
  prefill-only append that produces none) shifts the epoch's later units onto
  the wrong segment ends: an acknowledgement may then arrive before its
  unit's output, or wait for the timeouts, until the next cancel starts a new
  epoch; the timeouts keep acknowledgements coming but do not resynchronise.
- The stage just before the final one (`final_stage_id - 1`) is the only
  one whose segment end sets a unit's `upstream_segment_finished`, and it
  ends exactly one segment per unit; an extra one is held for, or credited
  to, the next unit.
- With `final_stage_id == 0` (e.g. a text-only request), a unit completes at
  its Stage0 segment end whatever the hooks say.
- The default `unit_output_complete` assumes final-stage outputs of
  different units do not interleave (each unit's audio ends with its own
  segment end before the next unit's begins). A model whose final stage
  streams across unit boundaries must override it. Turns never overlap in
  an input-clocked session: the session is created without
  `supports_concurrent_turn_requests` (`apply_input_clock_capabilities`,
  the one place that decides it, so the advertised value and the runner's
  check cannot disagree), so a commit during a response waits for that
  response (the deferred-turn path),
  because the clock credits outputs to the speaking units in order.
  Crediting by request, which would let turns overlap, is future work.
- A unit is complete when everything the model emits for it has been
  emitted. A final stage that synthesises the end of a unit's output only
  together with later units' input (e.g. a vocoder lookahead, or a codec
  that emits several units per chunk) may complete the unit before that
  output, as real-time operation emits it; the lag is model-specific and
  each model documents its own in its model entry. The
  acknowledgement waits for a response continuation the output handler
  spawned (e.g. the `response.done` a non-resumable model sends from it);
  the wait is bounded (one second) and happens once per continuation, so a
  continuation that blocks is logged and acknowledged around rather than
  stalling the session, and delays only the acknowledgement that waited for it.

Every cancel that calls off appends of an input-clocked session advances the
epoch (an overlap barge-in does so too, where a session without the clock
keeps its epoch when nothing else was running), so a called-off submission
that already reached Stage0 has its output dropped instead of shifting the
count.

Frame-based plugins use `engine/duplex/intermediate.py::build_duplex_append_prompt`
for the shared request identity, sequencing and config snapshots. Token budgets,
PCM framing and model-specific worker fields remain in the plugins.

MiniCPM-o 4.5 preserves the complete reference waveform after resampling to
16 kHz. Its first-append context budget follows the whole-clip encoder:
ceil to 160-sample mel frames, ceil through the stride-2 CNN, then floor
through stride-5 pooling. Reference audio must not be cropped to a 100 ms
boundary to simplify budgeting: the remaining samples can change the
embeddings even when they do not add a pooled token.

The default `minicpmo_4_5.yaml` deployment selects MRv2 for all three stages
on CUDA, ROCm and NPU. The ROCm override changes runner selection while
preserving the shared duplex session, async-chunk, device, connector and stage
topology contracts. The CUDA-only reference-attention, FlashAttention, graph
and speculation behavior described below does not apply to ROCm. A ROCm FP16
Code2Wav configuration may select the shared fused CFM body with its SDPA
fallback; it does not enable NVIDIA tiled attention. Runner selection and this
dispatch coverage alone do not establish ROCm runtime or quality qualification.

MiniCPM-o native duplex does not apply a character cap unless
`max_speak_chars_per_chunk` is set to a positive value. The default is 0,
so the default length limit is the official 20-token budget; sampled chunk
terminators can still close a chunk earlier. A decoded prefix
ending in U+FFFD may continue to complete its UTF-8 bytes when a positive
cap is set. That cap keeps the token that crosses the target, then closes
the chunk before another draw. Hard token and request caps retain priority;
explicit `force_listen` bypasses only the soft character target.

The listen decision takes the released `streaming_generate` knobs. A session
created with `extra_body={"listen_prob_scale": s}` multiplies the listen logit
by `s` after the repetition penalty, and `extra_body={"listen_top_k": k}`
returns `<|listen|>` outright when it ranks within the top-`k` logits, before
the final draw. Both default to neutral (`1.0` / unset) and are validated at
session creation; they ride the append payload next to `force_listen` and
cannot change once the session exists. An early listen never enters the
repetition history, matching the reference decoder's early return.

MiniCPM-o preserves the stage-2 sampled `<|turn_eos|>`, including after text
without sentence-ending punctuation. The sampler does not infer whether an
answer is complete from its decoded tail or replace EOS with another candidate.
This matches the released `streaming_generate` turn-ending behavior and avoids
adding text to short answers such as `11` or `北京`. There is no worker-local
punctuation/continuation state for asynchronous lookahead to advance beyond the
scheduler's accepted span. The scheduler still supplies the canonical unit
content and terminator for the next append, including with sliding windows off.
Sentence-ending punctuation remains a Talker drain hint; it does not decide
whether the Thinker may end a turn.

An explicit `response.create` may open a latched assistant turn on its first
silence unit. The sampler consumes that opening marker once per request/unit,
even if the turn was already open, so repeated decode steps cannot undo a later
`<|turn_eos|>` decision. The consumed identity lives in the session state.
Opening a forced response permits the model to speak or listen. Its initial
listen decision is preserved and closes the response without audio; only an
already-speaking turn uses the normal listen-to-TTS continuation rewrite.

By default an open turn keeps that continuation rewrite. A MiniCPM-o session may
opt in to model-driven yielding with
`extra_body={"allow_speech_interruption": true}` (default `false`): a sampled
`<|listen|>` on a unit that carries the user's speech (`is_speech`) is then kept,
ends the turn and, in automatic-response sessions, closes the active response
instead of scheduling another continuation, after any speech the unit still
carries has drained, whether or not the unit also holds an earlier
`<|turn_eos|>`; an engine-forced listen never
does. Silent units, including the engine's silence continuations, keep the
rewrite. This is the yield path for
`overlap_policy: "listen_only"` sessions and RL rollouts where user speech streams
into Stage 0 mid-turn. It is distinct from Sage-Interaction's
`duplex_allow_speech_interruption`, which keeps the listen unconditionally. The
opt-in is fixed when the session opens; a `session.update` that changes it is
rejected with `allow_speech_interruption_update_unsupported`.

`<|turn_eos|>` does not terminate the input unit. The Thinker continues until
a chunk terminator, and the Talker receives all forwarded tokens and their
hidden states before that boundary, including any text after an intermediate
EOS. Such text or a later speak decision reopens the turn. The bridge and
Talker therefore report `turn_end` only when the final condition token is
`<|turn_eos|>`, or when the unit ends in a kept `<|listen|>` flagged
`duplex_speech_yield` by an opted-in session, not merely when EOS occurs
somewhere in the unit. A yielding unit that still carries speech is always
handed to the Talker, with or without an earlier `<|turn_eos|>`, and the
response closes after it drains. For example,
`<|speak|><|turn_eos|><|speak|>green<|chunk_eos|>` delivers `green` and keeps the
response open. Async lookahead after the actual chunk terminator is excluded.

If a speech unit has no text, its chunk boundary still
travels through Talker's empty-condition path. That path emits no audio but
preserves the TTS segment-end notification needed to schedule the next silence
unit; an empty speech chunk must not be dropped as if it were a listen unit.

Code2Wav attaches queued transcript text once per output payload. The data
plane deduplicates it by `(duplex_audio_cache_epoch, duplex_audio_chunk_seq)`
within a model turn, not by text equality or a shared prefix. Adjacent chunks
containing `1` and `1` must deliver `11`. Legacy outputs without a chunk
identity retain the cumulative-text snapshot handling.

The MiniCPM-o SigLIP vision tower defaults to reference attention for CUDA BF16 duplex
sessions. SDPA and eager produce different BF16 embeddings, which can change
scene descriptions during long video sessions. Turn-mode and non-CUDA vision
retain SDPA by default. An explicit engine or vision attention setting still
overrides the default.

The reference vision path fuses scaling and softmax for unmasked CUDA BF16
inputs, preserving BF16 score/probability rounding and FP32 accumulation.
Encoder CUDA graphs remain enabled. This avoids the full FP32 probability
buffer used by eager attention, but still materializes attention scores and
can reduce vision throughput compared with SDPA at larger image batches.
An explicit `vision_config._attn_implementation="sdpa"` keeps the SDPA path.

With reference vision attention, `vision_fused_layers: true` does not enable
fused encoder layers: `supports_fused_layers()` excludes this attention backend.
This also applies to the `minicpmo_4_5_duplex_h200.yaml` profile. Packed encoding,
vision CUDA graphs and the fused scaled softmax remain enabled in that profile.
Selecting SDPA explicitly allows fused encoder layers, but can change BF16 vision
outputs and requires rechecking long-video recognition for the workload.

### MiniCPM-o CUDA duplex capacity

On CUDA, `duplex_bf16_vision_input` opts a BF16 vision tower into CPU frame
packing. The processor uses the checkpoint's slicing and checks packed BF16
patches and grids against the checkpoint processor for each new layout. An
unsupported processor, a different tower dtype, or a mismatched layout uses
the checkpoint path.

The built-in `minicpmo_4_5.yaml` supports a higher session limit for a
local, single-GPU duplex service. The engine checks free memory on the
first visible CUDA device before starting workers. With at least 80 GiB
free it sets the frontend and all three stages to 64 sessions and
enables incremental audio features and BF16 camera packing. It keeps
the checkpoint weight precision, original image resolution and the
default Thinker temperature of 0.7. Explicit session sampling settings
still take precedence. Smaller devices and failed memory
queries retain 16 sessions and 8 GiB of Thinker KV. Only the pipeline
named in `duplex_memory_defaults.pipeline` can select this profile.
Sage-Interaction and Realtime-Venus keep their own defaults when they
inherit the MiniCPM-o deployment. Derived deploy files, distributed
stages, explicit stage overrides (including SDK
`stage_<id>_*` arguments), strategy overrides,
custom parallelism and explicit `max_num_seqs` or `gpu_memory_utilization`
bypass the automatic selection. Disabling chunked prefill or setting
`disable_chunked_mm_input=True` also bypasses it. A single video can
require 4,096 tokens, more than the automatic profile's 320-token budget.
In local deployments,
`--duplex-collect-stats` enables the session statistics used for busy RTF.

For the automatic 64-session setting, the Thinker uses FlashAttention and decodes
one token per row without n-gram proposals. This avoids reserving unused
query positions in short decode batches. The Talker's K-step policy
stays unchanged. Camera frames keep the same BF16 reference attention
in the vision tower and resampler at both capacities. Selecting a larger
session limit does not opt the model into SDPA or change image resolution.

On a multi-node NUMA host the same profile requests that vLLM launch
the colocated stages on the GPU's local CPU node. This requires
`numactl`, known GPU topology and an unrestricted process CPU set.
Explicit NUMA settings take precedence. vLLM can fall back to CPU-only
binding when the runtime disallows memory binding. Remove
`prefer_gpu_local_cpus` to retain the launcher's usual policy.

The 64-session CUDA profile enables `duplex_cache_default_reference`.
Stage 0 encodes the checkpoint's bundled reference voice once and keeps
one embedding keyed by the SHA-256 of its normalized PCM. It copies this
embedding into each new session and still builds the session's own text
and audio history. Explicit voice references and the stateful streaming
fallback bypass the cache. Reloading Thinker weights clears it.
Remove this override to encode the bundled voice for every session.

CPU prefetch uses at most two background workers to keep image
decoding and packing from competing with the runner during arrival
bursts. Scheduled frames still use a separate pool.

With `duplex_split_vision_grids`, two frames with different grid
dimensions can use separate vision graphs in input order. The image
size and patch count stay unchanged. Once the graph cache is full,
new shapes use eager execution instead of evicting active graphs.

The prefill CUDA graph capture budget matches the 320-token step
budget. Two regular camera and audio appends need about 158 tokens,
above the default of 128 on the tested single-token configuration.
Depending on the attention backend, vLLM may select piecewise prefill
graphs and full decode graphs.

With `duplex_cache_silent_start`, the audio encoder reuses one fixed
batch of initial silent windows. A single-row encoder caches one row.
Larger encoders cache a pair. Each row must have empty encoder history,
the expected initial geometry and features entirely equal to the silence
floor. Other batch sizes, mixed inputs and all later windows take the
original encoder path. Every session receives private embeddings and KV.
The model's post-load hooks discard both audio caches after checkpoint
and kernel-format weight updates, before another session can reuse them.

The opt-in CUDA deployment `minicpmo_4_5_duplex_c8.yaml` limits all
three stages to eight sessions. It keeps the 8 GiB Thinker KV pool,
uses the same BF16 camera input and reference attention as the
64-session deployment and admits one media append per step. The
192-token step budget covers a typical first append with the voice
prefix. During a reply up to two decode steps can run before admitting
more media, subject to the queued speech rule below. Talker and the
single Code2Wav replica can start without waiting to fill a batch.
These settings favor small batches and may increase queueing for
simultaneous arrivals. They leave the input clock and playback
acknowledgement policy unchanged.

For Omni-DuplexEval video at one frame per second the 64-session setting
reserves 26 GiB for Thinker KV. The admission limit and `max_num_seqs` alone
do not guarantee space for all active histories. Duplex sessions retain KV
between appends. Check the stage-0 KV utilization, running requests and
capacity waiters together when sizing the pool for a different workload.

The automatic 64-session setting uses the fixed C64 deployment with
overrides for Thinker attention, decode burst and optional CPU placement.
It admits up to two appends per step with a
320-token budget, including space for typical session prefixes.
Longer prompts can span steps. During decode, `ar_decode_burst: 2`
defers new media for up to two consecutive scheduler steps. When
at least four sessions have pending speech and only one row
is running, the scheduler admits media immediately to reduce first
audio latency. With this policy, a media step admits up to two appends
alongside one to three running rows, or one alongside more. A zero
burst restores continuous admission. The option requires streaming
turn priority, a positive prefill row cap and the model's decode policy.
Parked sessions retain their KV blocks but release their runner rows.
Below 80% KV usage, when both queues have work and the prefill row cap
allows admission, the FCFS scheduler alternates between KV holders and
the waiting queue. On the waiting queue's turn, vLLM can resume a
preempted request, admit a request whose grammar has finished compiling,
or skip a pending grammar and continue to the next request.

The optional `minicpmo_4_5_duplex_c64.yaml` fixes capacity at 64,
uses Triton attention for the Thinker text decoder and permits up to
three decode steps before admitting more media. It keeps the same BF16
vision attention and sampling parameters. Longer decode bursts can
delay first audio and increase client RTF. This profile bypasses the
free-memory check and automatic CPU placement. Use it only on a single
CUDA GPU with at least 80 GiB free and choose CPU placement for that
device.

With `ar_prioritize_streaming_turns`, active replies come first, followed
by the shortest queued path to speech. The policy reads the current
append and up to 64 already received updates, stopping at a stream
boundary. Quiet appends with more than six queued updates are
ranked with a 60-second offset to their arrival time. This caps how
far newer quiet inputs can overtake a backlog. It adds no timer and
does not alter the actual arrival time or hold idle GPU slots.
Every sixteenth contested media step gives the oldest ready append the
first slot, even if a promoted row could not fit earlier. Listeners
can wait longer under sustained speech. No input is dropped or
reordered within a session.

The incremental audio frontend skips the Fourier transform and mel
projection when the entire undithered sample buffer is zero. Both
normalization modes produce the same constant features. Any nonzero
sample in the window restores normal feature extraction.

With a positive `duplex_vision_cpu_prefetch_batches`, a CUDA Thinker with BF16 input packing
and a supported processor can decode and pack incoming frames on CPU before
scheduling. The single-process executor reuses the bounded prefetch and
scheduled worker pools described below. This option bounds the number
of queued or prepared appends. The 64-session setting retains up to 4096 batches, which can
require several GiB of host RAM at one frame per append. Unfinished work and mismatched
payloads fall back to normal frame preparation. The encoder also uses pinned audio
copies and CUDA graph buckets through 1450 cached audio positions. The
64-session setting captures batches of one and two. Larger batches replay
in groups. The encoder keeps its original context reset and eager fallback.

On Ascend, the default MiniCPM-o 4.5 duplex deployment prepares compatible
camera frames in an affinity-aware CPU pool when the three native MRv2 stages
share one 910B1 device and each stage has one replica. The two CPU pools share a
budget of up to eight workers, bounded by process CPU affinity and the
visible Linux cgroup CPU quota.
The MiniCPM-o plugin authorizes the path after checking the resolved placement.
The Thinker checks the device after receiving that decision. Operators can set
`_minicpmo_colocated_npu_duplex: false` in the Thinker stage's `additional_config`
to disable this preparation path. A Thinker-only or headless launch has no
placement decision for the full local pipeline.
It matches ready results by session, epoch, append sequence, and frame payload.
An unfinished prefetch falls back to ordinary frame preparation.
The frame path qualifies BF16 preprocessing per layout against the checkpoint processor.
The same deployment encodes compatible, ready audio units in pairs through Whisper SDPA.
It keeps each session's native KV cache so a unit can go back to the single-session path at any time.

The stock Thinker profile on this 910B1 placement uses FULL graphs and prefill
buckets of 80, 96, 160, 240, 320 and 400 tokens. Explicit CLI compilation
overrides, eager execution, custom prefill buckets, and turn deployments keep
their resolved graph settings.

Entirely zero PCM windows use the guarded log-mel shortcut, with
nonzero windows still processed by the checkpoint. The Thinker can pass prompt
IDs as a little-endian byte snapshot. The Talker accepts both packed snapshots
and legacy lists.

The 16-session default and fixed 64-session MiniCPM-o profiles use
`TRITON_ATTN` for CUDA stage 0. The automatic 64-session and fixed
eight-session profiles use `FLASH_ATTN`. The standalone 2-GPU, 3-GPU
and 8x4090 layouts and inherited replica and turn-mode profiles retain
`TRITON_ATTN`. Talker and NPU attention settings are unchanged.

The inherited CUDA duplex profile uses upstream `vllm_c` RMSNorm and fused
add-RMSNorm, `silu_and_mul`, and QK-normalization/RoPE fusion for Thinker stage 0.
The checkpoint's model and head dtypes are retained. The turn profile resets
`kernel_config` and `compilation_config` to upstream defaults, including its
MRv2 derivatives. Other platforms and Talker keep their existing settings;
explicit engine overrides retain precedence.

Tool result conversion is preparation until the session's final deadline/epoch
check and admission. `runtime_config_for_function_output` receives an isolated
item copy with `name` and `arguments` from the immutable session call origin,
when available. Client-supplied hints for those fields are ignored; a plugin
requiring absent metadata rejects the result before admission. The client
acknowledgement retains the submitted item. Parsing and conversion should not
consume a separate call-metadata cache before admission.

A preparation refusal leaves the call pending and does not reset its deadline.
Missing origin metadata cannot be repaired with client hints: a plugin that
requires it keeps refusing retries until the call times out or is cancelled.
When the optional timeout is disabled, cancellation or session teardown is
required to retire such a call.

`on_tool_call_settled` handles metadata-only terminal cleanup, including old
epochs; `on_tool_calls_closed` disposes registered call metadata during teardown.
Model recovery uses the mailbox-ordered `runtime_config_for_abandoned_tool_call`
for a call that timed out or was cancelled in the current epoch, and for a repeat
the session refused to expose. The hook shows a fixed status, never client text.
It defaults to a no-op, and each model adapter decides which reasons it can
deliver. Qwen, Nemotron and JoyAI implement it. Showing a notice does not
establish how a model behaves afterwards; validate that per model. Accepted
results use their prepared candidate, while effective epoch cancellation uses
`retire_pending_function_output` for queued work according to model policy.

The ledger keeps a fingerprint (name plus canonical JSON arguments) of each
pending, timed-out or cancelled call. A pending call needs this too: Qwen keeps
tool pairs out of history until a result arrives, so the model sees an unanswered
question on the next turn and asks again.
`model_channel._expose_function_call` refuses a matching call before registering
it, so a suppressed repeat uses no call budget and arms no timer. A repeat of a
pending call gets no notice, because its result may still arrive. The ledger takes the session's `user_turn_seq` only when
`function_call_retry_policy` is `user_turn` and the model declares
`clears_function_call_block_on_user_commit`, because a commit is not always a user turn:
JoyAI commits are camera observations and native models free-run. An entry stays
blocking until that counter moves past the turn it was abandoned in.

`function_call_interrupt_policy: keep` gives each record a mutable `admission_epoch`;
`ToolCallOrigin` stays immutable. An epoch advance moves the epoch forward instead
of settling the call, and admission and timeouts read it.

JoyAI-VL-Interaction uses the same call book for a different decision shape. Its
model emits an action token (`</response> <note> </delegation> <question>`), so
`parse_function_call` reads a call the plugin itself projected, not a native tool
schema, and the declared function is one opt-in `delegate` entry. A recognised
call short-circuits the rest of that stage output, so the plugin projects the call
alone and the spoken note on its own ordinary path; the note therefore still
reaches the audio stage while the call is published. An accepted result never
enters `session.history`. It becomes a `[Delegated Results]` block in later JoyAI
prompts, and `has_pending_tool_followup` reports whether one is still waiting.
JoyAI's interaction is chunk based: a result is carried by observations until a
stored reply answers it, reused once inside the chunk that answered it, and
expired when the turn that asked it is cancelled. The chunk id and the
"a reply of it stored text" flag live in the session runtime config rather than on
the plugin, because one plugin instance serves every session of a deployment.
Every hook that the session installs returns the complete runtime, not just its
own keys: the session replaces the whole config, so a partial return would drop
the model's TTS and prompt settings.

Nemotron's function-channel wire output is request-aligned. In runtime batches,the worker-provided spans select each request's last scheduled hidden row rather
than CUDA-graph padding; the worker's payload split preserves that mapping for
the session data plane. Intermediate prefill chunks expose no function token
and keep empty slots in mixed batches. The final prefill chunk and decode frames
can expose function tokens. Model-local postprocess feedback alone does not
expose a client tool call. Forced feedback remains queued until an eligible
frame's postprocess consumes it once.

Nemotron's Realtime E2E follow-up check waits for the matching tool-result
acceptance item, then requires non-silent PCM (RMS at least the configured
minimum), the configured expected text and a
successful completion on the same response. An unrelated response or an
`incomplete` continuation-limit ending cannot satisfy the check. Checking the
returned value is stronger than checking a generic phrase such as "random
number"; event correlation alone still does not establish semantic correctness
when later user questions overlap the pending result.

`tests/e2e/online_serving/test_nvidia_nemotronlabs_voicechat.py::test_delayed_tool_result_preserves_overlapping_user_input`
boots the native MRv2 deployment and streams the checkpoint's `tool_call.wav`
at its 80 ms cadence. Its two cases delay the random-number result by 10 seconds
or the weather result by 25 seconds while later speech continues. The test
requires actual speech overlapping the pending tool, completed audible replies
grounded in the returned values (31 and 8 degrees), and a distinct later clothing
answer grounded in the weather. Wrong tool arguments and random-number leakage
into the temperature fail the test. Set `NEMOTRON_VOICECHAT_MODEL_PATH` to a local
checkpoint containing that recording and `NEMOTRON_VOICECHAT_LLM_PATH` to the local
LLM, then run `pytest tests/e2e/online_serving/test_nvidia_nemotronlabs_voicechat.py`.
Each case retains wire events, output audio, workload settings and response timing
under pytest's temporary directory. Client E2E timing is explicitly measured
from `response.created` to `response.done`; it is not user end-of-speech latency.

Nemotron can leave its text channel on PAD after a spoken answer without
emitting EOS. Its data plane therefore also ends an automatic response when a
sentence has finished, rendered speech has been observed, audio has covered
the text, and both text PAD and near-silent codec output persist for 20 native
80 ms frames (1.6 seconds). Near-silence means frame RMS at most `1e-4`;
the observed idle codec RMS was about `2.5e-5`. PAD alone never ends speech. Pending native EOS and active function calls
exclude this fallback. Native EOS keeps its existing audio-coverage ordering.
A late EOS cannot end the same response twice. After a silence-derived end,
idle codec frames are suppressed until native
BOS or new text resumes speech. Suppression preserves frame accounting and
does not release the resident model request. Audio-only clients use the same
boundary policy without receiving text deltas. This policy can divide a
  multi-sentence answer at a sustained near-silent sentence pause. Speech-end
  detection does not guarantee that the model uses a delayed tool result in
  its answer.
Nemotron permits up to 128 automatic silence units (10.24 seconds) so codec
backlog after burst input can drain before this boundary is tested. A plugin
may size this budget with `auto_response_max_continuation_units`; `None` keeps
the shared 64-unit default. Explicit response budgets are unchanged. Exhausting
the model-sized budget without an end signal still reports `incomplete` with
reason `continuation_limit`.

Nemotron sessions declaring tools keep streaming input by default
(`tool_input_policy: realtime`). To queue overlapping speech on the
server-owned clock, set `extra_body.tool_input_policy` to `buffer`.
`NativeToolInput` retains audio, commits and `response.create` in wire order.
User audio in `conversation.item.create` reserves the wire bytes and one implicit
commit together. The mailbox applies earlier format updates, then charges the
decoded speech bytes before acknowledging the item. Clearing queued items or
deleting one releases the corresponding audio and turn reservations.
After replay begins, deletion returns `item_in_progress` until the implicit
commit seals the item. This keeps partial PCM out of the next message.
These parts replay in order alongside ordinary microphone frames.
Audio keeps its byte reservation. Each buffered commit or `response.create`
holds one pending turn until replay or discard. A model-owned mode selects ordinary input,
back-to-back silent call generation, a frozen timeline awaiting a result, or
80 ms silent reply draining. Only one eligible Stage-0 frame is in flight.
The scheduler allows two frame periods of microphone jitter before inserting
idle silence. It checks the result boundary on each Stage-0 completion so that
two consecutive tool calls cannot share a generated-frame budget.
If that frame produces no eligible completion metadata within 60 seconds, the
session closes with `tool_reply_stalled` and releases retained admission charges.
This frame deadline does not run while the native timeline is frozen awaiting
an external tool result. Nemotron does not advertise text input: text appends,
including the Realtime text-append aliases, are rejected at admission with
`native_text_append_unsupported` before reaching this queue.
Tool results and control commands bypass the retained audio queue. EOTR alone
does not release it: a speech boundary must cover content produced after that
result, so an older acknowledgement finishing in the codec cannot release
later microphone audio. Cancellation and teardown release retained charges;
input-buffer clear discards queued input without cancelling the tool.
Clearing or cancelling releases only the discarded commands' turn reservations.
Later mailbox entries retain their quota until replay or discard.
It also retires a refused microphone frame's pending retry, while preserving
the retry allowance already spent by a live tool or still-inflight frame.
The shared buffer limits call generation and reply decoding to 512 generated
frames each. This safety limit counts frames, so its duration depends on the
model cadence (40.96 seconds at 80 ms per frame). A capacity refusal retries
the generated frame once after one frame period without spending its allowance.
A second refusal closes the session and releases queued input. The same bounded
retry applies to refused microphone replay when an already admitted command can
resubmit the rolled-back PCM. A complete rolled-back frame goes first when
another microphone packet is queued.

A weight-sync refusal discards a raw microphone frame for the client to resend.
Once the server acknowledges a user audio item, it owns the replay. It keeps
each refused frame and its byte reservation ahead of later input, including
a partial final frame flushed by the implicit commit. An ordinary capacity
refusal gets one retry after a frame period. A second refusal closes the
session with `tool_reply_stalled` and releases the queued input. Weight sync
pauses submission until the gate reopens and neither spends nor resets that
retry. Resuming a frame does not repeat the commit or require a client resend.
Generated frames also wait for the gate to reopen without spending the capacity
retry.
Accepted forced result tokens receive their own
exact frame allowance, retained after
worker queue retirement. Returning to the tool wait ends that allowance.
Failure to finish closes with
`tool_reply_stalled`. Idle draining keeps the model's existing continuation
allowance and incomplete status. Paced silence pauses at the playback lead
limit until an acknowledgement or a configuration update permits more audio.
Fast call generation bypasses that limit. A non-retryable continuation failure
closes the session without waiting for more client input.
The model clock pauses during external tool
execution, matching the reference's two-phase call policy; queued speech adds
latency. No packet is dropped or compressed in this mode.

Rejected call registration and abandonment without a replacement result release
the input barrier once all ledger settlements have been applied in mailbox order.
An unapplied abandonment remains pending until its recovery hook runs, so queued
audio cannot overtake a replacement result.

The explicit input clock (`silence_continuation: false`) requires realtime
input. Requesting buffered input with it is refused. Tool input policy is fixed
when a tool-enabled session opens. Models that do not opt in keep their
existing scheduling and input handling.

Inside a call in realtime mode, and while a tool response is injected, Nemotron decodes back to
back. The thinker publishes `nvc_function_fast_path` on frames decoded while its
function head is inside a tool call, using the current frame's function decision
before MRv2 sampling commits the call state (value 1), and on frames that
inject a forced tool-response token (value 2). The session's plugin reports
`fast_path_active` only
for continuation scheduling. When synthetic silence continuation is permitted,
the session then
answers each such frame with its own silence unit at once instead of waiting for
the client's next 80 ms unit. One token per append still holds; only the frame
that feeds it changes. Client appends that arrive meanwhile, including during
a response injection, are dropped and are never buffered, appended or replayed.
Disabling
`silence_continuation`, using the input clock, or failing to schedule the next
synthetic unit preserves client-paced decoding instead. Session updates invalidate
queued fast appends, including an off/on update before that append runs.
The model's acknowledgement of a consumed tool-response batch also replaces
the runtime config, so it is applied before the frame's fast-path state is
recorded and does not invalidate the next fast append.
Stage-2 suppression follows each originating Stage-0 acoustic frame, not the
current scheduling flag: delayed call audio remains silent after `EOTC`, while
earlier speech still plays during a call. Suppressed frames still count toward
audio coverage and response completion. Coalesced codec chunks filter only the
call's frames. Fast steps do not
count against the response continuation limit: the plugin caps them
(`_FAST_PATH_MAX_STEPS`, like NVIDIA's `MAX_TOOL_TOKENS`) and the frame that
decodes `EOTC` clears the flag, after which client-paced continuation resumes.
Injection frames do not count toward that cap, since the queued response bounds
them; the first frame after the response clears their flag. Client audio is
therefore dropped for the whole injection of a long tool response, bounded by
the `_MAX_PENDING_FUNCTION_RESPONSE_BATCHES` (8) pending batches.
A finished or failed call request ends the fast path even when its last frame
still carried the flag, so the session returns to appending client frames.

Turn plugins may bind their stage identities in `configure_pipeline` and select
an append's entry with `input_stage_id(payload)` (default 0). The request context
and orchestrator retain that entry stage. Session prompt preparation receives
the request's complete `stage_sampling_params`, so a pipeline with an ASR prefix
budgets the JoyAI prompt against JoyAI's generation settings. Session model config
comes from the first tokenizer-owning stage, matching frontend comprehension
ownership. JoyAI's audio-free requests enter its `joyvl` stage directly; speech
enters ASR and carries the original observation context through the handoff.

JoyAI renders a retained visual observation's unheard response as an assistant
message containing only `</response>`. The Session history item remains empty;
the model prompt keeps JoyAI's action marker to close the previous observation.
This preserves the turn boundary in both direct and ASR-handoff prompts without
restoring unheard text or treating cancellation as a model silence decision.
The boundary follows the existing recent-history budget and disappears when
its history item is deleted.

Both text and speech queries precede their observation's frames inside the same
user message, matching the visual reference frontend. The ASR handoff and
reconstructed history preserve this query-before-frame format.
Spoken observations retain the public Session item ID and its non-reusable
source ID. JoyAI resolves the current text only while both identities match.
Deleting and recreating a public item ID must not attach the new item's text to
old frames, even when the text is identical. Observation ordering anchors also
retain user source IDs so recreated items cannot inherit old positions.
The retained transcript precedes the original frames in the same user message,
matching the ASR handoff. A later
camera observation must not move the transcript into a separate user turn.
Deleted transcripts stay absent; cancelled output does not discard an accepted
user transcript.

The default JoyAI silence persona keeps ongoing user instructions active across
replies: a completed answer does not finish an instruction about future
observations. Each new observation must be evaluated against applicable ongoing
instructions before choosing silence. This does not force a spoken response for
every camera commit; silence remains valid when no instruction or scene change
calls for speech. The absence of a new query is not by itself a reason to stay
silent: an ongoing instruction may require a reply to the newest observation.
Answered one-time questions and unmet conditions in ongoing instructions do not
require another reply. An explicit `joyai_system_prompt` still replaces the persona.

The ASR handoff retains frame timestamps and observation-to-history references,
so an old frame precedes its reply boundary and the new transcript accompanies
only the current observation. Both paths apply the image limit before selecting
recent history. An empty boundary is omitted when none of its observation's
frames survives prompt assembly; pending consolidation records alone do not
keep it alive. Non-empty committed replies
still referenced by the observation ledger remain eligible at the recent-history
boundary even after their frames leave the prompt.
Frame eviction removes only the standalone generated timestamp paired with the
frame; neighboring user text remains, even when it ends with a timestamp.

For a speech-only follow-up without a new or working-window frame, the ASR
handoff includes the latest frame still awaiting visual consolidation. It keeps
that frame's original timestamp and observation-to-history references, before
the new transcript's turn. Once the frame has been summarized, the summary
provides its context instead of restoring the cached raw frame.

While idle, JoyAI retains the latest camera frame and one input chunk of audio
pre-roll. Once speech starts, it keeps the utterance until commit. An idle
camera commit enters JoyAI directly; reserved-byte accounting includes the
pre-roll until the commit is consumed or rolled back.

Completed input transcriptions travel with stage outputs through the runner
mailbox. After checking the request fence, the runner updates the exact committed
audio history item and emits its transcription event. The append captures the
original native audio part before yielding and retains that identity on its
request resource; a reused public item ID does not confer transcript ownership.
Cancellation, item deletion or replacement cannot apply a late transcript to a
newer turn.

See [supported models and deployments](../serving/full_duplex_api.md#enable-full-duplex)
for the current plugin integrations and deployment configurations.

## Heard-text history calibration

With `ack_only`, the client reports how much output audio it played. Some
models have no text-to-audio alignment for an interrupted reply, so the
existing history policy may retain an empty assistant turn. Optional
calibration estimates a prefix of that reply's original text before the next
prompt is built. It remains experimental and disabled by default; configuration
and strategy limitations are described in the
[serving guide](../serving/realtime_duplex_api.md#optional-history-calibration-for-interrupted-qwen3-omni-replies).

### Ownership and callback contract

`DuplexModelPlugin.history_calibrator(runtime_config)` returns either `None`
or a `HistoryCalibrationPolicy`. The plugin selects the strategy and declares
whether it needs retained audio through `requires_audio`. The runner creates
one `HistoryCalibration` controller per session on its own asyncio loop. The
controller owns recordings, task deadlines and result versions;
`DuplexEngineSession` owns the authoritative conversation and validates every
writeback. The callback must yield during slow work and must not mutate session
history.

The async callback receives an immutable `HeardTextSnapshot`: response ID,
original text, client-confirmed playback cutoff in milliseconds, and mono
float32 PCM from the reply's start with its sample rate. A text-only policy
receives empty PCM and a zero sample rate. `complete_audio_duration_ms` is
present only after the final audio stage finishes; an interrupted generation's
partial audio duration cannot estimate the rate of its complete text. The
callback returns an exclusive character offset into the original text (`0`
means an accepted empty prefix), or `None` to keep the existing policy. It
never supplies replacement history text or an ASR transcript to insert.

### Runtime sequence and guarded writeback

1. `ModelChannel` records projected output in the controller. Under `ack_only`,
   cancellation of a response or input, output-audio clearing, barge-in,
   truncation and a final playback acknowledgement can trigger `request_ready()`.
   Each prompt build also calls it through `before_prompt()`, re-evaluating
   eligibility on every append. Only ended replies with a positive, partially
   played cutoff are eligible; active replies and replies whose TTS still drains
   wait.
2. The controller captures the original text and cutoff, starts the callback
   with `asyncio.wait_for`, and identifies the task's evidence by
   `(text, cutoff, retained_audio_bytes)`. Changed evidence replaces the task;
   unchanged evidence is not retried after failure. Callback failure, refusal
   or timeout preserves the existing conservative history policy.
3. Before freezing the stage request's runtime and preparing its conversation,
   `ModelChannel._append_via_data_plane` awaits `before_prompt()`. This has one
   `history_calibration_timeout_ms` budget (default 1000 ms) for all eligible
   tasks, including replacements; replacement work does not extend it. At the
   deadline, the controller revokes task ownership and cancels pending work.
   The append then checks the session epoch and open state before continuing,
   so cancellation or close during the wait cannot submit a stale prompt.
   History and tool runtime are captured after the wait, so a calibration that
   consumes a tool pair cannot leave that pair beside its stored answer in
   the submitted prompt.
4. A result may write back only while its controller is open, its task still
   owns that response and its evidence version still matches. The session
   additionally checks that the original response snapshot and conversation
   item exist, the original text is unchanged, the offset is in range, and
   the result's audio cutoff does not exceed the current permanent cutoff.
   Accepted results replace text at the original assistant item's position in
   history.
   Deletion, replacement, stricter truncation and close therefore reject stale
   results even if cancellation of an async callback arrives late.
5. After an accepted writeback, the controller notifies the runner. If the
   stored assistant item has nonempty text, the runner settles that response's
   runtime as committed, just as a playback ACK does. Qwen then consumes its
   tool pair without requiring another ACK. An empty prefix keeps the pair
   available for a retry, including late ACKs after its evidence is retired.
   Settlement runs outside the calibration-failure handler. A plugin failure
   while settling a stored answer emits `tool_call_settlement_failed` and closes
   that session; it cannot continue with history and tool runtime out of sync.

### Evidence lifetime and limits

The controller retains at most four replies and bounds retained PCM by
`history_audio_max_bytes_per_session` (default 8 MiB). It drops whole replies
rather than retaining a suffix that could be mistaken for audio starting at
zero. Text-only calibration retains no PCM. The byte limit excludes temporary
callback copies and does not bound the conversation's stored text.

Eviction and item deletion discard recordings and revoke pending tasks. For an
ended reply, `retire_history_calibration` also releases its original response
snapshot, playback cursor and pending reconciliation state. A still-generating
or draining reply defers retirement until its output no longer needs that
state. The stored prefix and compact cutoff metadata remain with an undeleted
conversation item. Late ACKs cannot expand a retired prefix; a later, stricter
explicit truncation clears it conservatively because its alignment evidence
has expired. Finishing calibration alone does not retire evidence that a
stricter truncation may still need. Session close closes the controller,
cancels its tasks and releases its recordings.

## Serving

`OmniDuplexSessionHandler.handle_realtime_session(websocket)`:

1. accept; build the `RealtimeEnvelope` (autostart / default session from
   query params, `event_id` correlation, error rendering through the typed
   `ErrorEvent`);
2. handshake: first message `session.update` -> `omni.open_session(session)`
   (the id inside the payload is ignored; the allocated id is announced in
   `session.created` together with `resume_token` / `attachment_generation`
   when the model supports resume); `session.resume(session_id, resume_token,
   last_received_server_event_seq)` -> `attachment.authenticate_resume` ->
   `omni.resume_session`;
3. reader loop: JSON -> `RealtimeEnvelope.translate` (`translate_realtime_command`
   with the session's declared audio defaults) -> `handle.submit`;
   envelope-level errors (invalid JSON, oversize frame, unknown type,
   event acks) are answered locally;
4. writer pump (session-scoped, survives reconnects): `async for ev in
   handle.events(): attachment.send_event(ev.to_realtime())`, journaling
   for replay until the journal overflows (`session.resync_required`);
5. disconnect: a resumable session is detached (`attachment.detach` +
   `omni.detach_session`, engine-owned grace); a superseded socket's
   disconnect is a no-op; a non-resumable session is closed. Takeover sends
   `session.replaced` to the old socket and closes it.

## Validation

- CPU suites: `tests/engine/duplex/**` (session, lease, manager, runner,
  plugin, events, commands), `tests/engine/test_duplex_orchestrator.py`,
  `tests/engine/test_duplex_omni_engine.py`,
  `tests/entrypoints/test_duplex_omni.py`,
  `tests/entrypoints/duplex/test_duplex_serving.py`,
  `tests/entrypoints/openai/test_duplex_session_attachment.py`,
  `tests/entrypoints/openai_api/test_duplex_api_server.py` (the duplex
  server: pipeline probe, app state, routes, warmup gate),
  `tests/entrypoints/duplex/test_duplex_warmup.py`,
  `tests/entrypoints/duplex/test_startup_warmup.py`,
  `tests/clients/**`, `tests/engine/test_duplex_import_boundary.py`,
  `tests/model_executor/models/minicpmo_4_5/duplex/**`,
  `tests/worker/test_native_duplex_hooks.py`.
- Calibration CPU suites: `tests/engine/duplex/test_history_calibration.py`
  covers cache eviction, live-suffix rejection and deferred retirement.
  `tests/model_executor/models/qwen3_omni/test_history_integration.py` covers
  task ownership, cancellation, prompt deadlines, failed-snapshot deduplication
  and the calibrated history in the next submitted prompt. The remaining Qwen
  `test_history_*.py` files cover prefix matching and token-rate estimates.
- GPU: `examples/online_serving/minicpmo/realtime_duplex_demo.py` (one turn
  over the websocket), `examples/online_serving/barge_in_client.py` (cancel
  during playback; `--inline` drives the same scenario through
  `InlineDuplexClient`), `tests/e2e/online_serving/run_minicpmo_realtime_duplex_multi_session.py`
  (admission, resume, takeover, expiry).

## MiniCPM-o 5.5 duplex

The [default CUDA deployment](../serving/realtime_duplex_api.md#minicpm-o-55)
uses `minicpmo_5_5.yaml` for both session modes. Checkpoint discovery reads
the selected pipeline from the same file as an explicit launch.
The optional [H200 deployment profile](gh-file:vllm_omni/deploy/minicpmo_5_5_h200.yaml)
restores the 32-session, 98,304-token duplex profile on larger GPUs.
With `VLLM_OMNI_MINICPMO_5_5_SESSION_MODE` unset or set to `duplex`,
the three-stage speech pipeline runs the full BF16 Thinker on GPU 0
and shares GPU 1 between the Talker and vocoder. Set it to `thinker`
for the eager TP2 Thinker with up to eight text-only sessions or
`turn` for turn-based speech with FP16 Flow and HiFT.
On Ascend, `turn` and `thinker` select an eager TP2 Thinker from the
same file. The Thinker-only profile uses an 8,192-token context and
does not require the speech decoder. The Ascend A3 cancellation test
limits admission and scheduling to two sessions.

The separate `minicpmo_5_5_audio.yaml` runs TP2 speech with an eight-session
limit shared by all three stages. On CUDA, only the Talker enables
decode graphs. Its 13-frame step matches the opening codec block described
below. The eager FP32 vocoder caches one reference setup per worker.
The legacy explicit YAML key `pipeline: minicpmo_5_5` selects the
Thinker-only pipeline independently of the default profile.
Turn mode uses the upstream 5.5 processor and its `<|image_pad|>` and
`<|video_pad|>` markers. The legacy image and video markers and the
checkpoint's unparenthesized audio marker reuse the same prompt ranges.
For turn-based speech the 5.5 bridge supplies its own TTS boundaries.
Only the final prompt token or a marker in the current reply can open a
speech span. Plain chat without a marker uses the assistant reply.
Realtime duplex reuses the MiniCPM-o 4.5 transport and session lifecycle.
Both model versions declare rotation, the reference audio key and the
chat audio handoff in `PipelineConfig.capabilities`. The chat handler reads
the selected pipeline. Stage construction passes rotation support to the
Thinker, where it still requires duplex mode and the deployment opt-in.
For older clients with only an architecture name, the registry uses the
capabilities only when all matching static pipelines agree.
`MiniCPMO55DuplexPlugin.plan_append` reserves tokens for each unsliced
frame grid and, when `slot_protocol` is enabled, for the slot boundaries
that Stage 0 inserts. Consecutive frames share one video slot. Without
tools, the next append closes the previous spoken slot. Forced listening
counts from the start of the current epoch across natural turn boundaries.
A forced interruption starts a fresh epoch and restarts the count.

At the start of each unit, the Thinker honors forced listening first and
continues an unfinished answer next. In a session without tools, an idle
turn stays in Listen on a non-speech unit unless a reply is pending, the
client requests a response, or `allow_proactive_speech` is enabled. Stage 0
marks user speech and standalone video as pending input, so a quiet unit
can still start the answer. The gate does not run during token decoding.

MiniCPM-o 5.5 advertises `tool_mode: declared`. Tool sessions require
`slot_protocol`. The Thinker closes the spoken slot within the unit and
continues decoding a non-spoken slot. Only spoken tokens condition the
Talker. Repetition and length penalties apply only to spoken text.
`ToolStream` carries unfinished XML into the next unit only when the
non-spoken budget runs out. It discards incomplete calls on abort,
no-action or EOS and validates completed calls against the declared
schema before the session publishes them. The tool adapter loads
`get_tool_serializer` and `OrdinaryTokenizer` from the trusted checkpoint.
It also accepts the earlier `get_o5_tool_serializer` and
`O5OrdinaryTokenizer` exports. The next accepted
observation carries queued tool events after the user input
slots. `reconcile_submitted_runtime` removes only the events in that append.

When a tool session commits several seconds of buffered audio, the plugin
splits it into one-second units. The runner queues them in order on the
same request. Each unit gets its own decode. When enabled, the input
clock counts only the original samples in each unit, excluding padding.
The original commit retains the byte reservation until the last unit
settles or a submission fails. Only the last unit carries the commit ID.

In a manual session, a commit with `create_response=False` can leave
audio pending. If either of two successive audio commits carries video,
the runner submits the retained audio as a listen-only prefix. This keeps
each frame group with its own audio even if the first unit has no frame.
The prefix keeps its byte reservation until submission or discard.
Unit receipts count the original PCM samples once, excluding frames
and any padding in the prefix or final unit. For audio-only commits,
the buffer preserves each unit's PCM byte count. With tools enabled,
two merged half-second commits yield receipts at 0.5 and 1.0 seconds.
Without tools, the merged audio yields one receipt at 1.0 seconds.

Tool start and result events supply context for the next decision. They
preserve an ongoing spoken turn and leave Listen available after a closed
turn. MiniCPM-o 4.5 retains its delegated backend response policy.

The Thinker maps each frame grid to three Canvas M-RoPE axes and carries
the position delta into decode. Turn-based requests use the native
Thinker's image positions and delta. Duplex preprocessing stores the
scheduled positions in each request's buffer. The native runner consumes
those slices in batch order using `seq_token_counts` and updates the static
position tensor before graph replay. The eager forward also accepts
unconsumed slices. The default `duplex` profile enables decode-only CUDA graphs
in vLLM and alternates prefill and decode in the local Thinker scheduler.
The optional `minicpmo_duplex_vision_graphs` path replays the native vision
tower for unpadded frames of one grid size. Patch embedding uses the
device grid. The final merger reads each grid as a Python list, so its
sizes stay on the CPU to avoid synchronizing the GPU during capture.
The separate
`minicpmo_duplex_prefill_graphs` path records short prefills on a single
worker after Canvas preparation. A mixed batch requires the ordered row
lengths from the scheduler. Distinct layouts get distinct graphs even if
their total token counts match. Replay refreshes the per-layer slot
mappings, FlashAttention block tables and recurrent GDN state indices.
Checkpointed prefills and unknown layouts use ordinary execution. The
graph key distinguishes an absent padding mask from one that aliases a
metadata tensor.
FlashAttention uses one split and computes its schedule at runtime. Reusing
an eager schedule would bind it to the KV lengths at capture time. The
GDN convolution launch metadata points to the same live batch and token
offset buffers as the recurrent kernels. Only buffers that already alias
each other can share a graph input.

The worker captures recurring signatures after two eager calls, warming
the capture stream on the second call and sharing one CUDA graph memory
pool per cache. The
capture stream waits for the caller before recording, with automatic
garbage collection paused during capture. The caller waits for that
stream before either replay or eager fallback. The worker copies
the outputs before another session can replay the graph and overwrite
them. A capture failure disables new captures for that cache. Previously
captured signatures remain usable. Random draws and host validation stay
outside the captured sampler.
The profile places the entire Thinker on device 0 and shares device 1 between the Talker and
Code2Wav. Use devices with enough memory for the unsharded Thinker.
Sliding-window eviction would require replaying the Canvas and recurrent
state. A forced interruption starts a new epoch and discards the old
request's KV cache. The Talker uses 1D rotary positions.

The `duplex` and `turn` profiles load the Thinker and its routed experts in BF16. Allow
enough memory on device 0 for the full weights, KV cache and CUDA graphs.
The Thinker enables FlashInfer autotuning on supported GPUs. The first
startup can take longer while FlashInfer builds and tunes its kernels.
The prefill admission limit bounds new prefills per scheduling step.
Paused streams retain their slots, and the scheduler restores the original
capacity before the next step. It does not cap the number of decodes.

The `duplex` profile also overlaps the encoders and prepares camera frames
on the CPU as soon as they arrive. Early preprocessing is limited to TP1.
The streaming audio encoder uses pinned host transfers and captures its
CUDA graphs during model loading, before KV cache sizing. It captures
batches of one and two and splits larger groups at replay. To keep long
listening intervals on the graph path, set the Thinker's
`duplex_audio_encoder_cuda_graph_cache_buckets` in the duplex
`hf_overrides` to
`[250, 500, 750, 900, 950, 1000, 1050, 1100, 1150, 1200, 1250, 1300, 1350, 1400]`.
Each extra bucket matches one 50-position step before the existing
1500-position cache reset. These extra captures consume GPU memory
that would otherwise be available for the Thinker's KV cache.

With vision graphs enabled, repeated camera sizes also reuse a graph for
bicubic resizing, patch packing and byte normalization. The resize uses Pillow's 22-bit fixed-point coefficients. It rounds
to bytes after each axis and falls back to Pillow for unsupported sizes
and axis orders. A camera graph owns its index and filter buffers, so
evicting a resolution from the coefficient cache cannot invalidate replay. The GPU normalizer indexes a table computed on the CPU
to avoid rounding differences at BF16 boundaries. The incremental
filterbank reuses unchanged STFT frames after a bitwise self-check against
the checkpoint processor. If that check fails, it recomputes the window.
For a new accelerator, check the selected MoE kernel and compare response
accuracy and busy RTF on the same sessions.

For live camera input, the `duplex` profile keeps the 448² target
area and all input frames. Scaled JPEG decoding can change pixel values.
A JPEG with a valid header and an undecodable body fails its own append.
Other sessions in the same batch retain their prepared frames.
The camera thread stages decoded RGB bytes in pinned host memory. For
bounded frame sizes, the GPU worker applies separable bicubic filters
with Pillow's per-axis byte rounding and packs the result in patch order.
Larger frames and shapes where Pillow may resize vertically first use the
CPU resampler. A 256-entry lookup table preserves the CPU processor's
FP32 normalization values before
the cast to the vision tower's dtype. The worker can start
encoding audio while a background thread decodes a camera frame.
When causal vocoder graphs are enabled, the worker folds weight normalization
into the fixed convolution filters before capture. With `tts_hift_fp16`
enabled, it also casts the waveform decoder's filters once while keeping
the pitch predictor in its native precision.
The Thinker admits one new prefill per scheduling step to limit the cost
of uncommon batch layouts. Up to 16 sessions can remain active and
share decode steps.

With `duplex_cache_ref_audio` enabled and no LoRA, each Thinker worker
caches one reference embedding keyed by the decoded PCM bytes, shape
and dtype. A hit returns a clone. This cache is independent of Thinker
KV prefix caching, which is disabled in the supplied profiles.
Changing `cache_salt` does not partition the reference embedding cache.
Set `duplex_cache_ref_audio: false` in the Thinker's `hf_overrides` to
disable this cross-session reuse. When vLLM finishes reloading weights
in checkpoint or kernel format, the worker clears the reference embedding,
cached marker embeddings and silent-prefix units.

The profile also enables `duplex_cache_silent_prefix` for a single
streaming audio input per encoder call. For up to 29 initial units
before the 1500-position cache reset with
exactly matching silent log-mel frames, the worker can copy the stored
embedding and new KV rows into the session's own buffers. Every unit
still advances the streaming processor and the Thinker. After any
non-silent input, cache discontinuity or different layout, the session
uses the normal encoder. A batched call clears the prefix cursor for
each participating session before encoding. A singleton consumes its
cursor even on a miss, so it cannot keep a retired KV buffer alive.
Conversation and synthesis state stay local to each session.

In tool sessions a spoken slot with no condition ends at the Thinker.
The `<|tts_pad|>` token is a Talker condition. It travels with its own
hidden row even when the slot contains no text. A turn end closes the text condition and
finishes within one codec unit. The Talker retains its KV cache across units
and starts a fresh repetition window for each unit. The causal vocoder owns
the lookahead, so the connector forwards only fresh codes. In duplex
mode the Talker verifies up to 13 frames per step. At the start of a
turn the connector can send the first 13 codes to the causal vocoder
while the Talker generates the rest. It then submits complete units to
reduce vocoder launches. A full unit contains 25 codes and spans one
second. The vocoder keeps its three lookahead codes across blocks. Only
a confirmed end of speech flushes the remaining lookahead. Short units
can finish without reaching the first block. The connector's
`codec_first_chunk_frames` sets the opening block size for transport and
vocoder warmup. If a split opening unit ends early and speech continues,
the vocoder fills the rest of the unit with silence codes before decoding.
This lets Flow and HiFT emit the delayed speech before the silence.
Empty initial chunks advance the sequence number without starting the vocoder.
If a Talker unit has no codes, the connector keeps its transcript for the
next unit with codes or the final flush, whichever comes first.
If the vocoder needs more codes before it can emit
audio, it holds the corresponding text and emits it once with the next
waveform. If a turn closes without producing audio, Code2Wav marks the
remaining transcript for delivery once. The speech bridge uses the fast
tokenizer's incremental decoder across spoken units so a UTF-8 sequence
can span two units. Each request and turn starts with fresh decoder state.

The MiniCPM and generic presets in `barge_in_client.py` write audio to files.
The client reserves the first response before sending the interruption
and updates the acknowledgement if additional audio arrives. It sets
`silence_continuation_max_lead_units` to zero so a long reply can finish
before the next acknowledgement. Live clients should acknowledge
playback as audio plays.

Changing block boundaries can change the waveform and the measured
interval between packets. Compare playback deadlines and audio duration
alongside packet latency.

The default `duplex` profile uses the same speech and sampling settings for all
sessions. All three stages share the 16-session limit. The
Thinker captures decode graphs for batches of one through eight and
for larger batches up to 16. For repeated sampling policies it replays
temperature, top-k, top-p and softmax in a CUDA graph. Random draws and
the check for the end of a chunk stay outside the graph.

For the 5.5 duplex Talker, set `duplex_talker_unit_graph: true` alongside
`duplex_talker_nonterminal_graph: true` in the Talker's `hf_overrides`
to replay the 13-frame decode loop for unit-aligned opening and closing
blocks. The option is off by default. These blocks can end
at any frame. The worker reads their packed results once per block,
advances each request's RNG through the stop frame and retains only
emitted codes in its history. Fixed-length continuations keep their
deferred host update. Speech flushes and conditions with special
turn-end draining rules still use frame-by-frame sampling.

The vocoder allows the first flush at eight buffered codes, including
the silence prefix. This covers the three-code Flow lookahead, four
codes of HiFT delay and one code of fresh audio.

The StepAudio2 solver can return views into shared scratch buffers. Before serving another
request the vocoder copies any such views into the current turn's state.
The scratch buffers hold only the configured number of Euler steps.
The default CUDA duplex profile runs ten Flow steps with `tts_flow_fp16`
and `tts_hift_fp16` enabled. FP16 HiFT requires causal CUDA graphs.
Reduced precision can change the generated waveform.
The optional
`tts_cache_setup` stores one reference setup snapshot. Each turn receives
private Flow and HiFT state, and evicting the voice drops its snapshot.
With `tts_causal_cuda_graphs` enabled, the worker captures recurring
Flow and causal HiFT shapes and processes up to 50 mel frames per internal
HiFT block. The vocoder still receives fresh codes and keeps its original
lookahead and final flush. Graph replay owns private copies of the returned
state. The causal graph path bypasses the eager TorchDynamo wrapper on
the StepAudio2 chunk encoder to avoid retracing live input shapes.
In the causal backend each stream owns its pitch history, source offsets
and HiFT counters. Warmup runs three complete units after a partial first
flush to fill both 100-frame histories before testing the final length.
The default profile enables both `tts_causal_cuda_graphs` and
`tts_warmup_variable_chunks` to capture partial first and final blocks
for the bundled voice. The extra graph buffers
can exhaust the GPU shared with the Talker, especially in FP32.
Other reference lengths may still need new graphs.
On CUDA MRv2, the n-gram configuration on stage 1 reserves the output
slots for the synchronous Talker loop. The Talker samples each frame
autoregressively and stops at the first stop control.

For text-to-speech over chat completions, set
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn` before launching the same
deployment. The Thinker uses full decode graphs and breakable prefill
graphs with separate capture sizes. Graph breaks let attention and GDN
read the metadata for the current batch. Turn mode loads Flow and
`hift_original.pt` from
the 5.5 checkpoint's `assets/token2wav_causal_vocoder` directory. This
path reuses the batched Flow and overlap-add HiFT backend with a
three-code overlap at the connector. The causal duplex backend must
receive fresh codes only. The Turn profile uses the bundled
`assets/ref_audio_en.wav` for graph warmup and as its fallback voice.
Supply per-request reference audio for voice cloning. Use the standalone
`s3tokenizer==0.3.0` for Turn reference graphs. Variants that call
`.item()` while generating the padding mask cannot be captured.
The fast profiles change the synthesis configuration,
so compare quality as well as latency before deploying them.

The CUDA turn deployment targets high-concurrency verbatim speech.
It needs two GPUs and the NVIDIA MPS control daemon on the executable path.
The BF16 Thinker runs alone on GPU 0 with a memory budget of 0.93.
The Talker (0.15) shares GPU 1 with two Code2Wav replicas (0.40 each).
The Thinker relies on vLLM's breakable CUDA graphs (leave
`VLLM_USE_BREAKABLE_CUDAGRAPH` unset or enabled) and verifies up to 15
prompt n-gram tokens per step. The replicas receive 50-code chunks, which can delay
the first packet at low load. Reference-based routing preserves cache
locality. Use the TTS template with greedy text decoding. The Talker
samples separately at temperature 0.65. The batched vocoder uses FP16 Flow/HiFT
with ten Flow steps (`token2wav_n_timesteps: 10`) and a classifier-free guidance rate of 0.25. Omit
`token2wav_cfg_rate` to keep the checkpoint's guidance rate.

## Realtime-Venus delegation speech condition

Realtime-Venus selects the native duplex engine by default through
`realtime_venus_omni.yaml`;
`realtime_venus_omni_turn.yaml` selects the ordinary turn engine. Both
profiles inherit the corresponding MiniCPM-o duplex or turn deployment,
including its Flow precision, step count and stage settings.

Realtime-Venus reuses the MiniCPM-o stage implementation. Its optional
`delegate_open_token_id` and `delegate_close_token_id` belong to the model
plugin's special-token metadata. At the native Thinker-to-Talker handoff,
the bridge removes delegation delimiters and their enclosed token/hidden-state
rows from speech conditioning while preserving the complete text output.
Delegation parsing uses the full current unit, including a delimiter sampled
in the opening decision slot. That decision updates the mute state even when
it has no speech-condition row; the remaining speech rows retain MiniCPM's
original alignment. Delimiter-only units still carry their text and mask
transition, so a closing decision in a later unit can resume speech.
The mask is request-local, continues across units, and resets at a new turn
or the turn-end token. Delegation can also mask the turn-end speech row;
dialogue termination is derived from the original Thinker unit.
Models without these optional IDs retain their existing handoff.

The Venus session plugin additionally projects one completed delegate span per
model turn as the shared Realtime `delegate(question)` function. Parsing is
request/turn-local and accepts spans split across text deltas. A repetition of
the same completed span within that model turn cannot execute a second call.
The application
executes the call; the shared session ledger owns result admission, deadlines,
repeat suppression and interruption policy. MiniCPM-o 4.5 advertises
`tool_mode: none`.

Accepted Venus results are tokenized as `<backend>result</backend>` into a
bounded private runtime queue. When delegations overlap across turns, the
frame carries the original question from the session ledger and the answer,
for example `<backend>{"question":"Tokyo temperature?","answer":"29"}</backend>`.
If JSON escaping would overflow the remaining queue, Venus tries a literal
`Question: …` line followed by `Answer: …` with a JSON string on the final
line. Both formats carry the entire original question and answer. They
remain self-contained after interruption or sliding-window eviction.
Protocol tags in either field are encoded as ordinary text.

Before publishing an overlapping call, Venus checks that each question fits
in an empty queue with room for a terminal notice. If either cannot fit,
the model has already seen both questions and a bare answer would be
ambiguous. Venus emits `invalid_delegate` for a new call or
`duplex.function_call.suppressed` for a retry of an abandoned call,
then closes the session with `tool_call_lifecycle`. No second call is
dispatched. Pending calls are released and late answers are rejected.
Repeating a still-pending call does not create a second question and
does not close the session. If the session call limit prevents dispatch
but the labels fit, the session stays open and the pending answer still
carries its question.
The queue still applies backpressure. A client whose result cannot fit
even after the queue drains must retry with a shorter answer.
Results wait for a projected turn-end or genuine model-listen boundary;
synthetic segment-complete listen events only schedule another unit and leave
the result queued. Closing a delegate span alone does not end the foreground turn.
An identical completed span repeated in a later unit also permits injection,
so a model waiting for its backend cannot strand the accepted result in a loop.
The next append reserves their exact token count and feeds them after that
unit's media in the existing Thinker KV. They also
belong to the unit's sliding-window history and reopen the speech gate after a
completed turn. Ownership transfers to the stage only on successful submission;
the commit removes only the submitted generations, retaining newer arrivals.
Cancellation clears unsubmitted results; submitted requests retain the ordinary
epoch fence. This is native duplex continuation, not HTTP `tool_calls` or the
external Venus Harness/memory runtime.

A fully muted unit following speech sets model-owned `meta.speech_flush`.
The Talker appends only its audio-begin embedding to the existing condition,
with a 26-token maximum and no minimum. The codec bridge drains pending frames
and closes the vocoder stream, but does not set the dialogue `turn_end` or mark
that dialogue turn as already terminal. These flags travel with the condition's
sequence identity so delayed outputs cannot flush a later condition. The flag
is explicitly false on subsequent units; it cannot stick through metadata merge.

Repeated muted units and a bare turn terminator after the flush produce no new
codec tokens. Speech resuming in the same dialogue turn replaces the Talker
prompt/KV and starts a fresh vocoder stream. The first speech after initial
delegation-only units also starts with fresh Talker prompt/KV and a zero minimum
codec-token budget, even though there was no earlier speech to flush. Subsequent
speech units continue normally. A new turn or request resets all delegation
state. This keeps speech lifecycle independent of dialogue lifecycle.

`meta.text_without_audio` opts Venus units into text delivery independent of
speech generation. It travels through Talker and Code2Wav for every unit,
including mixed delegation/speech units that sample codec EOS before producing
any audio frames. The codec bridge consumes their pending text at the unit
boundary; the data plane emits it once using the same cache-epoch/chunk-sequence
deduplication as audio. It does not wait for later speech or replay the text with
the next audible unit. Stock MiniCPM keeps its existing audio-gated delivery.
Zero-frame flushes on a live native request carry a scheduling placeholder so
the generation receiver retains their text and boundary metadata, including
speech-only flushes with `last_chunk=True`. `code_flat_numel=0` keeps the
placeholder out of vocoder input; it does not close the resumable request.

This filtering does not execute delegated work or supply the external Venus
memory runtime. The [Realtime-Venus recipe](gh-file:recipes/inclusionAI/Realtime-Venus.md)
defines the currently exposed serving scope and validation limitations.

## Tool result retention

Keep admission and recall separate. The call ledger validates an output once.
Replaying accepted evidence must never create a pending call, run the tool,
or emit another result event. History stays local to one session.

| Path | When evidence becomes historical | How the next input is constructed |
| --- | --- | --- |
| Qwen incremental | The answer that used the result enters history | Replay the call and result as dialogue steps in that turn. Count their tokens when fitting or compressing the turn. |
| JoyAI delegation | The existing ledger has recorded an answer | On a query with dialogue memory, include the last eight answered records as reference data. Keep pending delivery and chunk reuse independent. |
| Venus native window | The source unit leaves the window | Rebuild after the preserved prefix with at most eight whole result frames and 1024 tokens total. The scheduler accounts for the change in archive length. Stage 0 reconstructs embeddings from session-local token IDs. |

Under every Qwen history policy, each request retains the last Session source
ID in its input snapshot. If the request asks about Paris and a camera frame
arrives before the model calls a weather tool, the question still owns the
call. Deleting that frame keeps the result. Deleting the question removes it.
If the submitted request already ended with a frame or an earlier answer, that
message owns the call instead. Deleting it removes the result, and a bare
`response.create` then needs other unanswered input. Deleting only the question
keeps the result with that message.
With `incremental`, a summarized or clipped frame can still be a valid source.
Qwen inserts the call and result before any later original messages, even when
the frame itself is absent.
A pending result can supply the entire current input, even after compression
covers every original message. In that case every earlier turn is optional
when fitting the prompt. A capacity rejection leaves the result available for
retry. A response that only calls another function passes the results on to
the next response.

When the answer commits, including on playback acknowledgement, the Session
attaches the calls and results to that answer's source. The snapshot keeps
the original message indices and client-visible `session.history` unchanged.
Qwen replays pairs as `assistant.tool_calls` and `role=tool` after their
originating messages within the turn. At each prompt position, responses
appear in order of their first result. Calls of one response share one
assistant message, followed by their results in delivery order, even if
another response delivered a result in between. A result from an
earlier turn stays with the answer that consumed it. When results
trigger separate answers, each new batch follows the previously
committed results, even if it came from an earlier question. Playback
and compression preserve that order.
Deleting the answer or originating item removes the corresponding steps
and invalidates affected summaries.

A late tool response can extend the last dialogue turn while the summarizer
is folding it in parts. A private excerpt, pending request or retry remains
valid only while its sources match and its end is still a turn boundary.
When the turn grows, Qwen restarts that work from the last published
dialogue progress. Appending a separate question preserves the earlier fold.

For example, an answer based on nine lookups retains all nine pairs while its
turn fits. Clipping the turn removes all nine from the prompt. With
`incremental`, the summarizer sees those pairs together with the question and
answer. Once the summary commits, later prompts use the summary, which can
omit exact values. There is no separate count limit for completed Qwen tool
results. The Session retains source records, so their memory use can grow
with the conversation. `full_history` and `recent` keep their existing
original-message selection.

Venus uses explicit replacement instead of page reanchoring to retain noncontiguous
evidence. This trades additional prefill for exact replay. The low watermark
is evaluated before adding newly archived frames. No cross-session storage or
retrieval of evicted results is provided. MiniCPM-o 4.5 shares window code but
does not advertise native tools.

Run `tests/engine/duplex/test_tool_result_after_history_compression.py` to
check that Qwen consumes both results during compression and uses the committed
summary afterwards. The JoyAI and Venus cases check replay after a history
change. These tests verify model input only. The online tests separately check
what the model says. Use isolated servers and capture window replay or summary
commit logs alongside transcripts. Elapsed streaming time alone cannot prove
that compression ran.

## Independent early CPU frame preparation

MiniCPM-o Stage 0 accepts the opt-in boolean additional-config option
`minicpmo_duplex_early_cpu_preprocessing`. It defaults to `false`. In native duplex,
the option enables the existing append-admission CPU frame prefetch hook and
its CPU-budgeted worker pools even when the encoders remain in the Thinker.
The engine binds the hook only for `UniProcExecutor` (including subclasses)
when the visible CPU budget is at least four cores. On unsupported executors
or smaller CPU budgets, the option logs a warning once and falls back to
scheduled CPU preparation.
This does not move GPU encoder work to the CPU or change the unit payload,
session ownership or language KV placement. Prepared frames remain keyed by
session, epoch and append sequence. Pending or mismatched futures use the
existing scheduled fallback, and the pending-work bound remains unchanged.
The independent encoder and colocated NPU paths can also activate this
hook when the option is false. Enabling the option in turn mode or on non-Thinker stages logs a
warning once and leaves the duplex hook unbound.

## Local P/D phase rotation

The Stage 0 option `minicpmo_duplex_split_prefill_decode` defaults to
`false`. The default MiniCPM-o 5.5 `duplex` profile enables it.
It applies only to MiniCPM-o 4.5 and 5.5 native-duplex Thinkers. Enabling
it in turn mode, on the Talker or on other models logs a warning once
and keeps normal scheduling. When
enabled, ready prefill and decode requests run in separate local scheduler
steps while all running and queued requests use native duplex. An ordinary
chat request in either group, or an active seeded-isolation step, suspends
rotation for the step. Both phases share the Thinker's language weights
and KV cache. Rotation leaves encoder placement unchanged.
CPU frame preprocessing and local P/D rotation are independent options.

The scheduler alternates runnable prefill and decode work when both exist;
otherwise it serves the available phase. It respects upstream prefill
throttling, pause state, KV admission capacity and asynchronous output
placeholders. Temporary holds are restored after scheduling, including on
failure. This introduces no separate encoder worker, KV transfer or encoder
staging policy. Validate BusyRTF, client latency, throughput and correction
quality together; a lower recorded BusyRTF alone is not a serving speedup.
