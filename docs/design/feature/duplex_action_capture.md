# Duplex Action Capture

Status: engine contract landed; the first model implementation follows.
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
`vllm_omni/engine/duplex/session/action_ledger.py`, the capture fields on
`OmniSamplingOutput`, `OmniModelRunnerOutput` and `OmniEngineCoreOutput`, the
`action_capture_stage_ids` plugin hook, and the terminal cache in
`vllm_omni/engine/duplex/session/manager.py`. The session lifecycle they hang
off is specified in [Full-Duplex Runtime](../fullduplex.md); the wire codec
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
than being reported as sampled-nothing. `worker_v2` is the only publish point.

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
`model` extension pass through untouched.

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
ledger's session, and `effective_seed` must be an integer or null. A unit
still in flight when listening seals folds back into that sealed set while it
is inside the retention window: it is recognized by
the submit-time `response_index` of the listening scope and by continuing that
scope's last unit, with or without a seed.

Each record set carries flat token-level arrays (`token_ids`, `logprobs`,
`action_kinds`, `reason_codes`, `stream_names`), per-unit columns
(`unit_offsets`, `stage_ids`, input modality, origin and commit time, emission
time, effective sampling parameters, terminators), response-level fields
(`response_id`, `epoch`, `turn_id`, `effective_seed`, stream metadata) and the
namespaced `model` extension, merged across a scope's steps so that a step
which resends a namespace with an empty body never erases an earlier entry.
`DuplexActionRecord` is the derived per-unit view.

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

Retention is bounded and nothing is dropped. The ledger holds the open scope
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

## Testing

- `tests/engine/duplex/test_action_ledger.py`: schema strictness and the
  universal/namespaced split, ordering and stale-seq rejection, unit folding,
  the four seal statuses, retention overflow without a sink, the wire
  roundtrip.
- `tests/engine/duplex/test_action_capture_session.py`: the real manager,
  runner and model channel against scripted stage outputs — capture off
  stamps nothing, records reach the post-close drain with forced kinds and
  engine-origin units, validation failure closes the session, close
  mid-response returns the partial set, a multi-turn episode spills and drains
  every set in order, the cancel and interruption funnels own their statuses,
  admission rejection, `session.update` immutability.
- Scheduler forwarding, including a capture-only step and a step the model would
  otherwise withhold: `tests/core/sched/test_omni_ar_scheduler_fast_decode.py`
  and `tests/core/sched/test_omni_generation_scheduler_update_session.py`.
- Carrier roundtrip: `tests/engine/test_wire_multimodal_output.py`.
- Routing parity over the control vocabulary:
  `tests/engine/duplex/test_session_manager.py`.
