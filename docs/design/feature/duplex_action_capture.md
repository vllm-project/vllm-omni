# Duplex Action Capture

Status: engine contract landed; MiniCPM-o 4.5 is the first producer.
Tracking: [RFC #10536](https://github.com/vllm-project/vllm-omni/issues/10536).

## Goal and ownership

A full-duplex session is a policy rollout: every model unit (an 80 ms frame, a
1 s chunk, whatever the model's cadence defines) the runtime decides whether
to speak and what to emit while input keeps arriving. On-policy training over
those decisions needs the engine to answer, per session, *what exactly was
sampled, from what distribution, under what forcing*. Action capture is that
answer: a per-session, opt-in record of every action token with its
log-probability under the policy, its forcing provenance, the input it
answered, and the sampling parameters and seed in effect.

The engine records provenance only. Masking, rewards and advantage estimation
stay in the trainer; nothing here carries training-framework vocabulary. The
contract is engine-side Python with no wire route: a trainer constructs
`DuplexOmni` from the same engine args as `AsyncOmni` and drains records in
process after the session closes.

This page owns `vllm_omni/protocol/duplex/action_records.py`,
`vllm_omni/engine/duplex/session/action_ledger.py`, the weight-sync fence in
`vllm_omni/engine/duplex/session/weight_sync_fence.py`, the capture fields on
`OmniSamplingOutput`, `OmniModelRunnerOutput` and `OmniEngineCoreOutput`, the
`action_capture_stage_ids` plugin hook, the terminal cache in
`vllm_omni/engine/duplex/session/manager.py`, and the model-side producer
module `vllm_omni/model_executor/duplex_action_capture.py`. The session
lifecycle they hang off is specified in [Full-Duplex Runtime](../fullduplex.md); the wire codec
lives in `vllm_omni/protocol/duplex/` and is not changed by capture.

## Capability and opt-in

`DuplexCapabilities.supports_action_capture` is plugin-declared, unlike
`supports_session_stats`, which the engine sets from a deployment flag: the
ability to emit per-action records is intrinsic to a model's sampler. A model
sets it only when its sampler can, on demand, attach one payload per sampled
decode step with finite log-probabilities for every sampled action. A model
whose action space has no token ids (a latent head) does not set it.

The deployment gate `duplex_session.allow_action_capture` (default `true`) is a
veto: `apply_action_capture_capability` ANDs it with the plugin's declaration
where capabilities are composed (`plugin.deployment_capabilities` at engine
start and session admission), so the advertised value and the admission check
cannot disagree. The opt-in is the per-session knob, not the gate:
`DuplexSessionConfig.action_capture` (default `false`) and `seed` (default
`None`) are set when the session opens and immutable afterwards. A
`session.update` that changes either is rejected with
`action_capture_update_unsupported`; an identical resend is accepted. A
mistyped seed raises `invalid_seed` and a non-boolean `action_capture` raises
`invalid_action_capture`; neither is silently ignored. Opening with
`action_capture` on a model or deployment whose effective capability is false is
rejected at admission with `action_capture_unsupported`.

When `seed` is set the plugin derives per-request generators for every
sampling stage; the derivation and the derived effective seed are the
plugin's, and each record carries the derived value.

With capture off nothing is stamped, packed or sent: no envelope on appends,
no payload on step outputs, no host-bound traffic, and generation behavior is
unchanged.

## Payload and transport

The producer side is the plugin's sampler. One payload per sampled decode step
rides the dedicated `OmniSamplingOutput.action_capture` field, keyed by
request id. It never rides `multimodal_outputs`, where a non-`None` value
replaces the forward's multimodal payload. The model runner encodes each
payload onto the `OmniModelRunnerOutput.action_capture_payloads` bytes carrier
and records, in `action_capture_expected`, which requests sampled a unit this
step. An entry keyed by anything but a request of the step's batch, a
non-mapping payload, or a payload that does not encode fails the step rather
than being reported as sampled-nothing. `OmniARModelRunner` is the only publish point.

The scheduler forwards both fields onto `OmniEngineCoreOutput` on every emit
arm that can carry a sampled token: both AR-scheduler arms (general and
fast-decode) and the generation scheduler's step arm. Finish-only and error
arms leave the off defaults (`None`, `false`), which mean "this delivery
sampled nothing".

The orchestrator delivers each capture-bearing poll on its own: a capture
step carrying `segment_capture_payload` and `segment_unit_bearing` on its
`DuplexOutputContext` is queued on the owning session's mailbox ahead of any
ordinary output of the same poll, terminal poll included. Ordinary outputs
carry no capture payload, so a capture stage's output kind cannot suppress
the step's actions: `RequestOutputKind.FINAL_ONLY` withholds its nonfinal
outputs, and the steps still reach the ledger in poll order. Ingest runs
before the data plane handles the poll's output, so a closed request still
delivers its final unit.

Payload presence is a per-step fact from the producer. A poll that sampled
nothing (prompt ingestion, a park, a closure after the last unit) is not
unit-bearing and is not routed; a unit-bearing step without its payload lost
it in transit and fails the session, whether or not the poll finished.

The payload is self-describing and versioned (`schema_version`), serialized
as compact JSON on the bytes carrier because the tensor-only
`multimodal_output` conversion drops nested non-tensor values. Decode and
strict validation happen at ledger ingest: `decode_unit_payload` in
`vllm_omni/protocol/duplex/action_records.py` rejects unknown schema versions,
unknown universal keys, parallel-column length mismatches, invalid action
kinds and non-finite log-probabilities. Unknown keys inside the namespaced
`model` extension pass through untouched. `model_actions` is an optional
column parallel to `token_ids`: one namespaced mapping per action, `null` for
an action without per-action provenance, absent when the producer sends none.

Payloads are unit-keyed, not row-keyed: deferred sampling rows and skipped
partial-prefill rows break row-to-unit identity, so the model stamps each
payload with its own monotone per-session `unit_index` and a per-scope `seq`,
and the engine validates ordering.

## Ledger and seal semantics

`SessionActionLedger` (one per capture-on session) assembles payloads into
sealed, columnar `DuplexActionRecordSet`s, one per scope: a response, or a
listening period (units sampled while no response is bound are policy too).
Consecutive payloads sharing a `unit_index` are one unit's decode steps and
fold into one record with several actions; `seq` must be strictly monotone per
scope and `unit_index` monotone non-decreasing. Gaps in `seq` are not checked:
the counter's cadence is the producer's, and a lost delivery is caught one
level earlier, by the producer's `action_capture_expected` flag making a
unit-bearing delivery without a payload session-fatal. Every check runs before
the ledger stores anything, so a rejected payload leaves the scope as it was.
The payload's `session_id`, epoch and stage must match the delivery and the
ledger's session, and `effective_seed` must be an integer or null. Every record
set is drawn from its own generator: an append's capture envelope carries a
scope index, a response's bind count for the appends submitted while that
response is bound, and for the appends submitted while no response is bound —
from the first after a response ends or the epoch advances until the next
response binds — `-(n + 1)` for the session's *n*-th listening scope; the
producer derives one seed and generator per `(session_id, epoch, scope index)`.
A unit still in flight when its scope seals folds back into that sealed set
while it is inside the retention window — the listening unit in flight at a
response bind, the response unit drawn before a cancel sealed its response. It
is recognized by the scope index it was drawn under, with or without a seed: a
response scope carries its index from its bind, so a response cancelled before
its first payload still claims its late unit; a listening scope is opened in the
ledger when its first append is submitted, so a bind that lands before that
append's payload still seals it with its index and the late payload folds back.
Beyond a set's first unit the straggler must continue that set's last unit. A
late unit of a set already spilled is dropped and counted in the ledger's
`dropped_stragglers` (once per unit) and one engine warning per dropped payload; it never folds into
another scope, so the trainer sees the spilled set as it was sealed.

Each record set carries flat token-level arrays (`token_ids`, `logprobs`,
`action_kinds`, `reason_codes`, `stream_names`), per-unit columns
(`unit_offsets`, `stage_ids`, input modality, origin and commit time, emission
time, effective sampling parameters, terminators, and `model_actions`: one
namespaced mapping per action of the unit, empty where the step carried none),
response-level fields (`response_id`, `epoch`, `turn_id`, `effective_seed`,
stream metadata) and the namespaced `model` extension, merged across a scope's
steps so that a step which resends a namespace with an empty body never erases
an earlier entry. `model` is the scope's: scalars overwrite, so a per-action
value (the draw a forced emission replaced) rides `model_actions`, which is
never merged. `DuplexActionRecord` is the derived per-unit view; each of its
`DuplexAction` carries its own `model_actions` entry as `model`.

Every action carries a kind: `sampled` (drawn from the policy, including after
an interruption), `forced` with a reason (resolved by the engine or the
environment rather than sampled), or `reemit` (a protocol re-emission of an
earlier action, no draw). Universal reason codes are pinned as they gain
payers; a model's codes ride its payload and the engine stores them opaque.
Records reflect actual RNG consumption: an action that implies a draw which
did not happen breaks fixed-seed replay.

Input units carry a modality and an origin: `client` for chunks the consumer
fed, `engine` for units the runtime injected (silence continuation, a resubmission
of committed audio the model already consumed, a model-minted continuation). A
commit flush that submits buffered audio for the first time is `client`: the
model has not seen it before. The trainer replays engine-injected units, so
only the engine can report them.

Retention is bounded and no sealed set is dropped. The ledger holds the open scope
plus the most recently sealed one; before every non-forced seal the session
spills the oldest sealed set into the manager-side terminal cache. The cache
entry's deadline (300 s by default) is refreshed by every spill and by the
close-time stash, and eviction never touches a session that is still open, so
a long episode keeps every spilled set until it closes; an abandoned closed
entry is dropped with one error naming the session and the dropped set count.
A ledger without a spill sink keeps the loud `action_capture_retention_overflow`.

The funnel that terminates a scope owns its seal status: a natural end seals
`completed`, a client `response.cancel` (once accepted) seals
`truncated_cancel`, a barge-in or user-speech interruption seals
`truncated_interruption`, and close or lease expiry seals `truncated_close`.
The seal happens before the epoch advances, so no path seals a scope twice. A
scope may seal empty and is kept. `STATUS_IN_PROGRESS` is exported beside the
four seal statuses for a consumer's vocabulary: it names a mid-flight snapshot
the engine never seals, which a consumer rejects rather than reads.

Validation failure is session-fatal and loud: a payload that fails schema
validation, a record with reordered steps, or a unit-bearing delivery
without a payload emits the typed error `action_capture_invalid` and closes
the session. Capture never silently degrades to off.

## Retrieval and errors

Retrieval is in-process and post-close only:
`DuplexOmni.collect_action_records(session_id, response_id=None)` pops one
sealed set from the terminal cache, most recent first when `response_id` is
`None`, and raises `DuplexSessionError(code="action_capture_not_retained")`
once the cache is empty, so a consumer drains until that error. There is no
in-flight read: a collect racing a live scope cannot win the one-sealed-set
window, and a collect on a session that is still open is refused with
`action_capture_session_open` before the cache is touched. A Realtime wire
route is deferred.

The typed error codes, on the existing error surfaces:

| Code | Class | Raised when |
| --- | --- | --- |
| `action_capture_unsupported` | `invalid_request_error` | A session opens with `action_capture` on against a false effective capability. |
| `action_capture_update_unsupported` | `invalid_request_error` | `session.update` changes `action_capture` or `seed` after open. |
| `invalid_seed` | `invalid_request_error` | A session seed is not an integer or null. |
| `invalid_action_capture` | `invalid_request_error` | `action_capture` is present but not a boolean. |
| `action_capture_invalid` | `server_error` | A payload fails validation, a scope's steps arrive out of order, or a unit-bearing delivery lost its payload. Session-fatal. |
| `action_capture_retention_overflow` | `rate_limit_error` | A ledger without a spill sink would exceed its retention window. |
| `action_capture_not_retained` | `invalid_request_error` | A post-close drain finds no retained set. |
| `action_capture_session_open` | `invalid_request_error` | A collect arrives while the session is still open. |

## Training readiness

Two invariants make a rollout usable for on-policy training. An open session
performs no forward: opening only reserves the stage-0 request, so a pre-warmed
session holds no KV and never blocks a weight update. And a session that has
appended data closes before the next weight update: its KV was computed under
the weights in force at each submit, so an update under it would sample from
mixed weights.

| Hazard | Rule | Where |
| --- | --- | --- |
| Weight update under an open session | The update is refused until every session that appended data has closed. | [Weight Transfer Engine](weight_transfer.md#lifecycle-and-ownership) |
| Close before the capture lands | A client close drains admitted audio into the ledger before it seals. | [Graceful capture close](#graceful-capture-close) |

### Weight-sync fence

`DuplexWeightSyncFence`, owned by the session manager behind one lock, is the
engine-side enforcement of the second invariant. `DuplexOmni` arms it around
every fenced entry point — `start_weight_update(update_id)`,
`update_weights(update_info)`, `finish_weight_update(weight_version)`,
`add_lora(lora_request)` and `remove_lora(adapter_id)` — and refuses the call
while any session is *appending*. A session is appending once one of its stage
submits completed or while one is in flight, until its stage cleanup completes;
a session that is closing, draining, or awaiting cleanup retry stays appending.
The submit site counts a submit in
flight before it awaits and notes the completed submit after it, each in the
same critical section as its gate check. An append that passed the gate before
the fence armed is therefore counted when the arming call reads the fence, and
one that arrives after is refused.

A fenced call holds the per-call arm from entry to exit, whether it raised or
not; overlapping calls hold it until the last one exits. A successful
`start_weight_update` opens an update session that keeps input refused until a
successful `finish_weight_update` closes it, including between chunks. When
`update_weights` or `finish_weight_update` raises, the update session stays
open and `dirty` is set because weights may be mixed; `start_weight_update` (a
retry), `update_weights` and `finish_weight_update` proceed so recovery can
complete (the base validates call order), and only a successful
`finish_weight_update` closes the session and clears `dirty`. `add_lora` and
`remove_lora` wait for `finish_weight_update`: they are refused while an update
session is open or `dirty`. A failed `start_weight_update`, `add_lora` or
`remove_lora` disarms and leaves the update session and `dirty` as they were.

| Code | Class | Raised when |
| --- | --- | --- |
| `weight_sync_sessions_open` | `invalid_request_error` | A fenced entry point runs while a session is appending. `DuplexSessionError`, `retryable=True`, naming the sorted session ids. |
| `weight_sync_dirty` | `invalid_request_error` | `add_lora` or `remove_lora` runs after an update failed and before `finish_weight_update` succeeds. `DuplexSessionError`, `retryable=True`, naming the remedy. |
| `weight_sync_in_progress` | `rate_limit_error` | An audio or text append, a commit or `response.create` arrives while an update session is open, a fenced call is in flight, or an update failed (an `error` with `retryable=True`; the session stays open and the client sends the input again after `finish_weight_update`); or `add_lora` / `remove_lora` runs while an update session is open (`DuplexSessionError`, `retryable=True`). |

Input is refused at admission like `input_backpressure`, with the client's
event id; an input-clocked session acknowledges it as `rejected` with that
code. An append admitted before the fence armed still meets the gate at its
submit site: it is refused there as a `DuplexInputCapacityError`, the
recoverable class, and dropped, so nothing of it stays buffered for a later
drain and the resend cannot double it.

The fence is in-process only. `ProcessDuplexEngineClient` has no reachable
manager, so on that backend the fenced calls proceed unfenced and log one
warning per process naming the backend. `DuplexOmni.duplex_weight_sync_state()`
returns `{"armed": bool, "dirty": bool, "sessions": list[str]}`: whether input
is refused (an update session is open, a fenced call is in flight, or the fence
is dirty), whether an update failed and has not yet finished cleanly, and the
sorted ids of the appending sessions. It is a check a driver consults before
opening
episodes or before a sync, not a quiesce: closing the named sessions and
waiting for the list to empty are the driver's job. On the process backend it
raises `unsupported_operation`. `pause_generation` holds `generate()` but no
duplex session, so the fence is the only admission gate a session has.

### Graceful capture close

A client close of a capture-enabled session drains before it seals. Expiry and
shutdown do not drain, and a capture-off session takes the old path. The drain
refuses new commands while the mailbox keeps ingesting the stage outputs in
flight, and polls the ledger's capture account every 10 ms. It is ready once no
submitted input note is outstanding; incomplete after 2 s
(`GRACEFUL_CLOSE_FIRST_UNIT_TIMEOUT_S`) when nothing has been recorded yet; at
5 s (`GRACEFUL_CLOSE_FLUSH_TIMEOUT_S`) ready if at most one note remains after
something was recorded, else incomplete. The one tolerated note is a partial
unit the model never sampled. The account counts units recorded under the
session's epoch and that epoch's unclaimed notes, so audio buffered but not yet
submitted never trips it. `incomplete` logs `action_capture_incomplete` at ERROR
with the session id and both counts, and the close proceeds either way: the
seal is `truncated_close`, with the tail units present when they landed. A
close while listening seals the open listening set as `truncated_close` too.

### Parked stage-0 sessions

A stage-0 request that stops on a unit terminator parks until its next input
arrives, and vLLM counts it against `max_num_seqs` because it keeps its
model-runner row. On duplex stage 0 the park instead lists the request in the
next step's `preempted_req_ids`: the runner frees the row before its next add,
the scheduler keeps the KV blocks, and the next input re-adds the request
through `scheduled_new_reqs` as a resumed one. That `schedule()` call admits
while fewer than `max_num_seqs` requests are running — the parked count is
folded once into the base cap before seeded-isolation clamping, running
requests still fill the cap, and the cap is restored after the call — so a
joining wave is bounded by the session capacity, not `max_num_seqs`.

## Log-probability measure

The recorded `logprob` of a sampled action is its log-probability under the
policy's pre-truncation distribution: the raw logits, the model's static
forbidden-token mask and the unit's temperature, before the repetition
penalty and before top-k/top-p truncation. Both engine and trainer can
evaluate this measure from inputs they hold (the logits, the mask, the
temperature); the truncated distribution the draw actually used is not
recorded, because reconstructing it trainer-side needs the repetition-penalty
history and the tie-share rule. Greedy draws record the argmax token's
log-probability at temperature 1 under the same rule. Ingest enforces the
per-kind shape: a sampled action carries a finite log-probability, a re-emitted
action carries none, and a forced action carries either none (resolved before
any draw) or the finite log-probability of the policy's own draw it was forced
to emit. Any other shape is a validation failure.

This point has no exact upstream `logprobs_mode`. vLLM's `raw_logprobs` is
read from the logits before any processor, temperature or truncation, and
`processed_logprobs` after all of them, penalties included. The capture measure
sits between the two: it equals `processed_logprobs` only when the request runs
no penalties and has top-k, top-p and min-p inactive, and it equals
`raw_logprobs` only when temperature is 1 and no processor or mask intervenes.
Populating vLLM's `SamplerOutput.logprobs_tensors` alongside is recommended
where a single categorical draw defines the action, but the capture payload is
authoritative.

## Model-side adoption

A model that sets `supports_action_capture` provides four things of its own:

- **Stage ids**: `action_capture_stage_ids()` names the stages whose sampler
  emits one payload per decode step.
- **Unit counter**: the per-session `unit_index` each payload is stamped with
  (MiniCPM-o: the session's `audio_chunk_idx`), constant across a unit's steps.
- **Policy measure**: the pre-truncation log-probability of each action under
  the rule above, computed only for capture rows.
- **Forcing taxonomy**: the reason code of every engine-resolved action.

`vllm_omni/model_executor/duplex_action_capture.py` is the recipe for everything
else. `DuplexActionCaptureProducer` (one per model instance, created lazily)
resolves the step's capture rows from their `DuplexSamplingRow` envelopes
(`begin_step`), derives and caches one generator per
`(session_id, epoch, response_index)` on the logits device — the envelope's
`response_index` is the scope index, a response's bind count (positive) or a
listening scope's `-(serial + 1)` (negative), so no two scopes of a session
share a seed or generator; a null index derives and caches under
`LISTENING_RESPONSE_INDEX`, `-1`; `capture_seed` is
the recorded `effective_seed`; `effective_generators` overrides the metadata's
generators for capture rows and returns the metadata's own map otherwise),
advances the strictly monotone per-scope `seq` from the envelope seq
(`next_seq`), queues payloads keyed by request id (`stash`, `take_step`) and
frees an ended session's state (`forget_sessions`). `masked_log_softmax` is the
stage measure: fp32 `log_softmax(mask(z) / T)` over the raw logits, before the
repetition penalty and any logit scaling, with greedy rows (`T <= 0`) at
`T = 1`. `capture_log` and `capture_log1m` floor a saturated boundary
probability at the fp32 `tiny` and its complement at `1e-7`, the consumer's
clamps. `publish_action_capture` sets `OmniSamplingOutput.action_capture` and
nothing else; the model's own `include_hidden_states` and `finalize_multimodal`
decisions stay in its sampler. The payload's universal `sampling_params` are
the truncation set `{temperature, top_k, top_p}`; every other distribution
input rides the namespaced `model` extension (MiniCPM-o: `repetition_penalty`,
and `listen_prob_scale` / `listen_top_k` when set). Scope constants ride `model`;
per-action provenance rides `model_actions` (MiniCPM-o: the draw a forced
emission replaced, as `sampled_token`, and `listen_top_k_early` on an early
return).

MiniCPM-o 4.5 records these classes on stage 0 (stream `boundary` when the
token is a chunk terminator, else `content`; greedy rows consume no RNG):

| Class | Kind | Reason | Logprob | RNG |
| --- | --- | --- | --- | --- |
| Sampled content | `sampled` | | `log(1 - p0) + stage-2 measure` | both draws |
| Boundary hit (`chunk_eos`) | `sampled` | | `log p0` on the raw softmax | boundary draw |
| Speak-length, character or request cap | `forced` | `chunk_token_cap`, `chunk_char_cap`, `request_token_cap` | none | none |
| Force-listen mask (payload flag or turn-ended latch) | `forced` | `force_listen` | none | draws run |
| Post-interruption text framing (`tts_bos` pin) | `forced` | `interrupt_reply_frame` | none | draws run |
| Listen early return (`listen_top_k`) | `forced` | `listen_top_k_early` | joint of the replaced draw | stage-2 draw rewound |
| Listen rewritten to `tts_bos` mid-turn | `forced` | `mid_turn_listen_rewrite` | joint of the replaced draw | both draws |
| Terminator lookahead | `reemit` | `terminator_reemit` | none | none |

A forced emission carries the replaced draw as `sampled_token` in its action's
`minicpmo_duplex` entry of `model_actions`, and an early return adds
`listen_top_k_early` to that same entry: the marker rides the action because a
mid-turn rewrite stacked on an early return takes the rewrite's reason,
`mid_turn_listen_rewrite`, so the reason alone cannot say which action rewound
its stage-2 draw. The recorded boundary probability `p0` is an fp32 softmax of
the raw logits; the draw compares against the probability in the logits' dtype,
so a BF16 row whose gap rounds `p0` to 1.0 still records `log p0 < 0`. A unit
marked `is_speech` keeps a sampled listen (the policy yields) and ends the turn;
silence during the model's own turn still rewrites listen to `tts_bos`.

With capture off no payload is built, no stage measure is computed and the
generator map is the sampling metadata's own.

## Testing

- `tests/engine/duplex/test_action_ledger.py`: schema strictness and the
  universal/namespaced split, ordering and stale-seq rejection, unit folding,
  per-action provenance kept per action, a unit in flight when its scope seals
  folding back into that set (listening at a bind, response at a cancel, a
  response cancelled before its first payload, a listening payload landing after
  a bind), a late unit of a spilled scope dropped and counted, a payload whose
  scope index matches no open or sealed scope rejected, the four seal statuses,
  retention overflow without a sink, the wire roundtrip.
- `tests/engine/duplex/test_action_capture_session.py`: the real manager,
  runner and model channel against scripted stage outputs — capture off
  stamps nothing, the scope index each append's envelope carries (a
  listening scope's negative serial, a response's bind count) and the seed
  each drained set derives from it, records reach the post-close drain with
  forced kinds and engine-origin units, each forced action's own provenance,
  validation failure closes the session, a late unit of a spilled scope dropped
  with one warning and never folded into the next response, close
  mid-response returns the partial set, a multi-turn episode spills and drains
  every set in order, the cancel and interruption funnels own their statuses,
  admission rejection, `session.update` immutability; the weight-sync fence
  counts a submit in flight, refuses input across an update session and after
  a failed chunk through a retried start until finish succeeds, drops an
  append that met the gate at its submit and forgets a closed session, with
  capture on or off.
- `tests/entrypoints/test_duplex_omni.py`: the fenced entry points refuse over
  an appending session and forward to `AsyncOmni` with the fence armed, input
  and LoRA calls are refused from `start_weight_update` until
  `finish_weight_update` succeeds (including across a failed chunk or finish
  and a retried start), the process backend proceeds unfenced with one warning.
- Scheduler forwarding, including a capture-only step and a step the model would
  otherwise withhold: `tests/core/sched/test_omni_ar_scheduler_fast_decode.py`
  and `tests/core/sched/test_omni_generation_scheduler_update_session.py`.
- Carrier roundtrip: `tests/engine/test_wire_multimodal_output.py`.
- Routing parity over the control vocabulary:
  `tests/engine/duplex/test_session_manager.py`.
- The producer module: `tests/model_executor/test_duplex_action_capture.py`.
- The MiniCPM-o producer against an independent fp32 recompute (BF16 logits
  included), its forcing taxonomy, two forced draws kept apart in one scope,
  the early-return marker kept on its own action, and the capture-off path:
  `tests/model_executor/models/minicpmo_4_5/test_duplex_action_capture.py`;
  the publish on the dedicated field in
  `tests/model_executor/models/minicpmo_4_5/test_minicpmo_duplex_sampling.py`.
