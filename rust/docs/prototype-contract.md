# CPU replay contract v1

This document covers the linear, non-duplex prototype in [RFC 1](https://github.com/amy-why-3459/vllm-omni-rust-design/issues/1).
The prototype has no authority to submit, cancel or release real work.
It makes decisions using synthetic payloads and records observable actions.

## Ownership

| Owner | Inputs | Output |
| --- | --- | --- |
| Python reference harness | Pinned Python modules and synthetic scenarios | Expected actions and immutable input traces |
| `omni-wire-schema` | Python Coordinator JSON or a v1 trace | Strictly decoded snapshots and validated replay envelopes |
| `omni-coordinator` client | ZMQ SUB frames and local monotonic time | A read-only snapshot with a freshness state |
| `omni-orchestrator` | Events, attached clients, membership and round-robin cursors | Ordered actions |
| `omni-replay` | A recorded trace | Per-step comparisons and invariant checks |

The subscriber and replay runner are verified independently. Live subscription timing
cannot change a replay. There is a single Cargo workspace for the CPU prototype.
There are no Python bindings in the Rust graph. The frontend and the core schema
remain in separate directories for the eventual upstream workspace split.

## Snapshot semantics

The current publisher sends one JSON frame per full snapshot. Preserve the original
UTF-8 bytes. The lowercase SHA-256 digest identifies these bytes within a trace.
Re-encoding may change whitespace or numeric notation. Neither the digest nor the
publisher's wall-clock timestamp establishes a version order.

Only a fresh, valid snapshot is eligible for routing. A fresh empty snapshot
is a valid observation of no available members. Invalid input must leave the
last good snapshot and its reception time unchanged. Loss of the connection
invalidates eligibility until another valid snapshot arrives.

For a stage, iterate its UP entries in publisher order. Match each input address
against the local client attachment table for that stage. A local replica ID can
be reused across stages. Reuse a valid request binding without advancing the
round-robin cursor. Drop a stale binding and select again. The cursor is local to
the stage. No candidate yields a deferred preselection. Python retains its bounded
asynchronous retry policy.

### Live subscriber contract

The coordinator's optional `client` feature adds the ZMQ transport and Tokio.
The cache works without that feature. The initial connection is bounded by
`connect_timeout`. A monitor disconnect, transport error or closed monitor
invalidates the snapshot. The next connection alone cannot restore eligibility.

The consumer must keep polling `next_event`. Freshness uses local monotonic
time when a frame is received. The default maximum age is 15 seconds.
A silently lost peer can look healthy until expiry. A long pause in polling
can make buffered frames appear fresh. After such a stall, a closed monitor
or prolonged invalidation, discard the subscriber and create a new one.
There is no background watchdog, guaranteed reconnect or publisher epoch.
Lost updates depend on a later full broadcast for recovery.

### Encoding and validation

The codec accepts only object records with the pinned field set. It rejects
duplicate keys, duplicate stage and address pairs, and unknown status strings.
Re-encode for field equality. Preserve the original bytes for digest checks.

`TraceV1::from_bytes` validates the envelope, snapshot references, monotonic
offsets and attachment uniqueness. The replay runner checks stage IDs, decodes
events and compares generated actions with the recorded expectations.
Replay and shadow both construct a `replay::ClusterView` from the attachment
table before handling the event. A stage must be 0 or 1. Within each stage,
addresses must be nonblank and unique, and a slot must identify one address.
This two-stage limit applies only to the replay model. The live stage graph
accepts other stage counts.

## Trace envelope

Each file starts an independent run. Request IDs are unique for that run.
All information needed to reproduce decisions is part of the file.
The acceptance runner requires at least one route decision. A no-op trace
cannot demonstrate agreement. Request IDs must contain a non-space character.
Event and expected-action objects cannot contain duplicate fields.

| Key | Meaning |
| --- | --- |
| `version` | Integer 1 |
| `snapshots` | Map from content digest to the original JSON string |
| `cursors` | Initial round-robin cursors keyed by stage, defaulting to zero per missing stage |
| `steps` | Array in observation order |

A step has nondecreasing `time_ms`, a snapshot digest in `snapshot`, and
`attached` entries with `stage_id`, `input_addr` and `replica_id`.
The runner passes the step's `event` to the core. It compares the returned
actions to `expected` only after the decision. Events and actions carry
`kind` and request `id`. Their JSON representation is private to replay.

## State transitions

| Input | Effect |
| --- | --- |
| `bind` before admission | Seed an existing stage address for the request |
| `start` | Record the Stage 0 candidates and selected address, then submit or defer |
| `complete` at Stage 0 | Preselect Stage 1, then submit or defer |
| `complete` at Stage 1 | Release and finish successfully |
| Matching `fail` or `lost` | Model successful failure cleanup across both pools and end in failure |
| `cancel` | Issue pool-level aborts and await their result |
| `aborted` | Deliver the cancellation outcome, including any eligible partial output |

An abort targets each pool. Whether a pool forwards the request to a worker depends
on the local binding. The core keeps the last known input address for each stage-local
replica slot. Every step's attachment table updates it, whichever request the event
concerns. Detaching a client keeps the entry. Attaching a different address to the
slot evicts the previous address, and re-attaching that address restores it. A Stage 1
partial output is delivered only if the address that received the request still maps
to a slot when `aborted` arrives. This matches how Python resolves the binding after
the abort completes. The table grows with distinct slots, not with requests. Python
rejects moving a still-mapped address to another slot, so no trace covers that case.

An error during the second pool abort precedes resource
release. The waiting caller still receives an error acknowledgement. The prototype
cannot infer that Python released resources on this path. In this model,
a subsequent cancel RPC receives the original error while cleanup is unresolved.
This conservative rule prevents a false success. It does not implement a Python
retry or recovery protocol.

A lost binding is reported per request. A loss can concern a previously submitted
stage even after the request advanced. The model does not identify all affected
requests from a global eviction or handle a whole stage losing every replica.

Repeated ordinary outputs cannot revive a completed request. A deferred attempt
can be retried explicitly. A trace may stop at deferral. The model combines each
successful preselection and submission decision into a single step. Tests exercise
cancellation on either side of that step and while deferred. They cannot prove
the behavior of a real network write racing a cancellation.

## Scope of evidence

The input generation harness documents which Python behaviors are exercised.
The normalized action contract is smaller than a complete vLLM-Omni inference.
Raw media, CUDA, session KV affinity, arbitrary DAGs, actual Stage RPCs, SHM handles,
full duplex epochs and retries after transport errors are outside this prototype.
Terminal records live for the duration of a trace. A service needs a bounded
retention and request-ID policy before adopting this state machine.
