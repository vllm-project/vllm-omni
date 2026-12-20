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
| `OMNI_CONTROL_BACKEND` | Decide admission, continuation, affected requests on replica loss, next stage, prewarm, output delivery, streaming forwards, completion, abort and cleanup. On duplex requests, select session routing, segment handling, partial forwards and retirement actions. | Run the event loop, retain request and session objects, invoke the model plugin, build stage inputs, submit work, handle RPCs and execute queue and cleanup effects. |
| `OMNI_WIRE_BACKEND` | Project `ReplicaEvent` and `ReplicaList` to and from the wire fields, including defaults, conversions and nested `ReplicaInfo`. | Use the same JSON encoder and decoder, ZMQ sockets, membership logic, heartbeat timers and Python dataclasses. |

The shared Rust crates have no Python dependency. The separate
`rust/python` workspace contains the ABI adapter. It reads the current state
when making a decision. A session runner remains the single owner of its
epoch and model state. No second session registry, replica selector or
persistent copy of a tensor is created. The public engine classes, event and
polling loops and their method contracts remain Python APIs. This is an
incremental integration, with no standalone Rust event loop.

The live schema follows the Python peers' existing tolerance for omitted or
coerced fields. The stricter offline snapshot validator is still used for
replay. The [experimental binary envelope and SHM descriptors](wire.md) have
their own byte-level checks. Neither switch changes the bytes on a live
transport to the proposed binary format. Any such migration requires agreement
between peers.

## Checking for regressions

```bash
rust/scripts/check-native.sh
rust/scripts/check-native.sh --integration
```

The first command checks the adapter and runs extension tests with pytest and
pyzmq. The second also needs vLLM and the project test dependencies. It runs
the upstream orchestrator and coordinator tests for all four settings,
including the legacy polling and event-driven loops. Integration cases compare
three-stage inputs and terminal outputs, cancellation followed by late duplex
output, and live mixed Python and native schema peers. Run
`rust/scripts/check.sh` separately for pure Rust and pinned replay checks as
described in the [workspace instructions](../README.md).
