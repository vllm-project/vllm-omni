# Running the optional control modules

The Python engine has two independent process settings. Both default to
`python`. The Python package and the Rust replay CLI build without the
extension. To exercise the native modules on Linux, run from the repository
root with stable Rust, Cargo and the project's Python environment.

```bash
native=$(rust/scripts/build-native.sh)
export PYTHONPATH="$native:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMNI_CONTROL_BACKEND=rust
export OMNI_WIRE_BACKEND=rust
python3 -c 'import _omni_control as m; print(m.__file__, m.API_VERSION)'
```

Start the usual Python caller with those settings. Set them before creating
engine threads or coordinator clients. Every participating process needs the
extension on its import path if its setting is `rust`. A missing or incompatible
extension raises during selection. Roll back by unsetting either variable and
restarting the associated process. Existing sessions retain their original
owner. The adapter never retries a partially executed action in another backend.

| Setting | Rust responsibility | Existing Python responsibility |
| --- | --- | --- |
| `OMNI_CONTROL_BACKEND` | Drive the request queue, output polling or reader reconciliation, request registration and stage progress. Decide admission, continuation, affected requests on replica loss, next stage, prewarm, output delivery, streaming forwards, completion, abort and cleanup. On duplex requests, select session routing, segment handling, partial forwards and retirement actions. | Host asyncio tasks, retain payloads and session actors, invoke the model plugin, build stage inputs, submit work, handle RPCs and execute queue and cleanup effects. |
| `OMNI_WIRE_BACKEND` | Project `ReplicaEvent` and `ReplicaList` to and from the wire fields, including defaults, conversions and nested `ReplicaInfo`. | Use the same JSON encoder and decoder, ZMQ sockets, membership logic, heartbeat timers and Python dataclasses. |

## Scheduler boundary

The `omni-orchestrator` crate has no Python dependency. Its request and
output state machines each issue an effect and consume a reply. The native
host in `rust/bindings/python` drives the two machines on the engine's asyncio loop.
It passes exceptions and cancellation back through the active awaitable.
Both modes use existing queues, stage pools and output processors. The
event-driven scheduler compares live replicas with running readers and
decides when to reconcile, dispatch or stop. The polling scheduler chooses
the next stage and replica. Shared-weight admissions use the same native
message dispatcher.

The Rust registry keeps the Python request payload and exposes views of
stage progress. A registration generation distinguishes retries using the
same ID. The dispatcher stamps batches as they enter its queue and filters
results superseded there. An in-flight abort holds readmission of that ID
until stage cleanup returns. Other IDs and shutdown can proceed. A duplex
fence also identifies the session epoch. The session runner still owns
model state and epoch changes. The adapter does not copy tensors or start
a second session manager.

This replaces the Python scheduling loops within the Python engine. It
still uses Python methods for stage I/O, input construction, output and
cleanup effects, and session callbacks. It does not provide a standalone
inference server. Registration generations are local to the scheduler.
A worker result first observed after ID reuse needs a worker-side fence
or a unique internal ID to distinguish it from the new registration.

The live schema follows the Python peers' existing tolerance for omitted or
coerced fields. The stricter offline snapshot validator is still used for
replay. Neither switch changes the Coordinator's JSON frames or the
stage clients' EngineCore protocol.

## Rust host responsibilities

Use `Registry::submission` before issuing work. On success or failure,
`Registry::current_mut` checks the registration, session, epoch and turn
before lending the payload. Supply the current abort state at that point.
A turn change can invalidate a callback even if the generation stays fixed.
A submission captured without an entry can still match an absent entry via
`admits`, but cannot borrow a payload. Keep snapshots with their original
registry. Give each new turn a distinct session, epoch and turn tuple within
that registration. Reusing an old tuple would make the two turns
indistinguishable. Python retains its object and fence checks for the live adapter.

Use `RequestLoop::handler` to manage an input queue. A port with asynchronous
abort cleanup must report held IDs, store deferred messages and implement
release and shutdown handling. The single-message `RequestLoop::message`
dispatches immediately and cannot provide that ordering guarantee.

The subscriber exposes a fresh replica snapshot. A host must also check local
stage clients before routing. The strict snapshot decoder and the tolerant
Python field projections have separate input contracts. See the
[prototype contract](prototype-contract.md) for replay validation.

## Who commits a forward?

The engine selects its graph, lifecycle and duplex policies at construction.
The graph policy decides routing, prewarming and cleanup. The lifecycle
policy decides admission, continuation and failure handling. The duplex
policy classifies segment boundaries and partial forwards. The common
host executes the resulting stage and session operations once.
Both backends ask the model configuration adapter whether it accepts a
streaming request and use its rejection reason. Adding a model capability
does not require encoding model names in the Rust scheduler.

A resumable duplex request can keep its ID across turns. The host captures
the registration and session fence before preparing a downstream request.
If only the turn advances, an in-flight streaming LLM forward may finish.
The host records the send under the original turn so a later abort can
find the worker and subsequent chunks use an update. The session keeps
its newer fence. A replacement registration, epoch or stage owner invalidates
the old forward. A downstream reset discards a pending build or waits for
an in-flight send before aborting its worker. The lock covers one request
and destination stage.

Starting another prewarm, follow-up or deferred sentence and attributing
an error require the original turn, even before the request state is
refreshed. A stale prewarm stops at the receiver that accepted its last
placeholder. The reset or entry cleanup aborts the accepted workers.
If a turn ends during a final send or before a queued close can run, the
next partial forward resets the old stream before submitting new text.
A slow worker send can delay a reset for that stage. The [submission tests](../../tests/rust/integration/test_submit_fence.py)
hold the request builder and worker send independently on both backends.

While stage pools are aborting a request, both backends suppress normal
routing for that ID. A late stage output cannot trigger another forward or
ordinary completion during this window. The abort path still collects
eligible final-stage partial output and returns it through the existing
acknowledgement or output queue.

[Same-ID abort tests](../../tests/rust/integration/test_generation.py) record a
deliberate compatibility limit. Python checks object identity before
committing a submission, but its legacy abort cleanup uses the external ID.
If a retry is admitted while an abort RPC is pending, that cleanup can remove
the retry. The Rust backend delays same-ID admission and checks the original
generation before cleanup. A passing test matrix covers both outcomes.

Both backends use the same stage pool. The pool remembers the client that
received the first submission until the request binding is released.
A replica number alone cannot establish ownership after a worker restart.
Before sending an update, text append or queued interaction, the pool checks
the bound client. A mismatch fails the current request and removes the
stale route. This failure clears local processor state without returning
partial output. An explicit abort can still collect available partial output
before cleanup. It skips any replica whose client changed, even while
waiting for another replica in the same batch.

When a worker is replaced, the pool also discards the request's streaming
watermark state. If an audio chunk is still being processed, cleanup waits
for the job to finish even if its caller is cancelled repeatedly. The
pool drops queued and in-flight outputs and watermark errors belonging to
the retired registration. Reusing the ID starts a fresh stream.

One send ticket covers all children of a parallel sample request.
If the parent is released or its client is replaced, the pool stops
sending further children. Before reporting
success for a current submission, the pool checks that the original client
still occupies the slot. A late success from a displaced client fails that
submission without sending an abort to its replacement. A rejected or
cancelled send can roll back only its own binding. The pool checks
ownership again after the abort RPC before removing processor entries
or releasing that binding. This cannot retract a send the worker has
already accepted.

A diffusion session needs the same client instance to continue from a saved
chunk. Reusing the replica number does not transfer history. After replacement,
the caller must reset the session to start again.

The Rust queue holds streaming updates and new submissions for an ID
during its abort. An update ahead of a retry encounters a retired request
and is dropped. An update behind the retry reaches the replacement. Other
IDs and shutdown remain serviceable.

## Checking for regressions

```bash
cargo test --locked --manifest-path rust/Cargo.toml -p omni-orchestrator --test native_runtime
rust/scripts/check-native.sh
rust/scripts/check-native.sh --integration
```

The first command runs both schedulers with in-memory ports and no Python.
The second checks the adapter and runs [binding tests](../../tests/rust/bindings/)
with pytest and pyzmq, without loading the engine test fixtures. The third
also needs vLLM and the project test dependencies. The CPU compatibility
workflow runs this command with CPU PyTorch. It runs the
[integration](../../tests/rust/integration/) and
[equivalence](../../tests/rust/equivalence/) suites alongside the orchestrator,
StagePool rollback and coordinator tests for all four settings,
including the legacy polling and event-driven loops. Integration cases compare
three-stage inputs and terminal outputs, cancellation followed by late duplex
output, same-ID retries and live mixed Python and native schema peers.
The native queue tests disable the Python schedulers and exercise both
turn-based and duplex traffic. Run
`rust/scripts/check.sh` separately for pure Rust and pinned replay checks as
described in the [workspace instructions](../README.md).

When running pytest directly without the extension, Python cases still run.
Only cases that require the missing module skip. Explicit Rust selection
or a broken extension fails the check.
