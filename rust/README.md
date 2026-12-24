# vLLM-Omni control plane

The [optional runtime adapter](docs/runtime.md) runs the Rust request and output schedulers, coordinator message schemas, or both inside the current Python engine.

## Workspace layout

| Directory | Responsibility | Check from `rust/` |
| --- | --- | --- |
| [crates/](crates/) | Rust libraries, unit tests in `src/` and public API tests in each crate’s `tests/` | `cargo test --locked --workspace --all-features` |
| [bindings/python/](bindings/python/) | PyO3 extension in a separate Cargo workspace | `scripts/check-native.sh` |
| [validation/](validation/) | Reference fixtures, replay, coordinator interoperability, shadow checks and optional inference tools | `scripts/check.sh` for CPU checks |
| [../tests/rust/](../tests/rust/) | Python binding, integration and backend comparison tests | `scripts/check-native.sh --integration` |

## Choosing an API for a Rust host

Use the default `omni-orchestrator` library for live control. The
[standalone test host](crates/omni-orchestrator/tests/native_runtime.rs)
drives the request and output loops with an in-memory stage transport.
It covers polling, event delivery, cancellation and duplex turn changes.
A serving frontend still supplies stage clients, payloads, asynchronous I/O
and session actors. The library does not start a server.

| Need | Entry point |
| --- | --- |
| Live request and output scheduling | `requests::RequestLoop` and `outputs::OutputLoop` |
| Stage routing and request lifetime | `graph::StageGraph`, `lifecycle`, `duplex`, `registry::Registry` |
| JSON snapshot and coordinator fields | `omni_wire_schema::legacy_json` |
| Read-only snapshot cache and optional ZMQ subscriber | `omni_coordinator::client`, enable `client` for transport |
| Compare a fixed two-stage trace | `omni_orchestrator::replay::Orchestrator`, enable `replay` |

## Replay and shadow validation

This standalone Cargo workspace explores a [control-plane validation proposal](https://github.com/amy-why-3459/vllm-omni-rust-design/issues/1) related to [the Rust architecture RFC](https://github.com/vllm-project/vllm-omni/issues/12344).
It answers a narrow question. Given the same routing snapshot, local clients and events,
does Rust reproduce the expected actions for a two-stage request?

```text
Python Coordinator ── ZMQ PUB / JSON ──► Rust subscriber ──► snapshot cache

Pinned Python methods + synthetic requests ──► traces with reference actions
                                                    │
                     Rust replay CLI ◄──────────────┘
                            │
                     compare each step
```

The two paths can be checked separately. Playback never opens a socket. The live
test subscribes to a local Python Coordinator and never sends inference requests.
No GPU, model weights, PyO3 bindings or production configuration changes are required.

Replay and shadow validation leave Python in control. The optional extension builds separately from this workspace and the Python wheel. See the [engine orchestration](../docs/design/module/engine_orchestration.md) and [stage runtime](../docs/design/module/stage_runtime.md) contracts for the live behavior.

The workspace lockfile covers the pure Rust crates and replay tools.
The extension has its own Cargo workspace and lockfile under `bindings/python/` so
the core checks can run without resolving PyO3 or a Python interpreter.
When updating a shared crate, check both manifests with `--locked`.

## Try a recorded request

With stable Rust and Cargo installed, run from this directory.

```bash
cargo run --locked -p omni-orchestrator --features replay --bin omni-replay -- \
    validation/compat/fixtures/routing_round_robin.trace.json
```

A match prints the step and action counts. A mismatch identifies the step and
the first differing action, then exits with status 1. Input and argument errors
that prevent reading the file return 2. The checked-in compatibility cases are synthetic. The CLI also accepts a [sanitized local inference trace](validation/inference/README.md).

## Reproduce the reference checks

Use Linux, GNU Coreutils, Python 3.12, Git and stable Rust with Clippy and rustfmt.
The reference fetch creates a new sparse checkout at
`1729151118ce95b3afc69bbd3cee8d4f0759d5b9`. No full vLLM installation is needed.

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r validation/requirements.txt
export OMNI_SRC="$(mktemp -d)/omni-reference"
scripts/fetch-reference.sh "$OMNI_SRC"
scripts/check.sh
```

Reuse an existing checkout of the pinned revision by setting `OMNI_SRC` and
skipping the fetch. Use a trusted source tree because the suite executes Python
from it. The [coordinator checks](validation/coordinator/) run the built
`coord_subscriber` against the reference Python coordinator on ephemeral
loopback ports. The isolated interop check requires a successful exit and
a `PASS` line within 90 seconds.

After the Cargo dependencies have been cached, `scripts/check.sh --offline`
runs the Rust checks, CLI rejection tests and committed replays without fetching
the Python source or running the live Python Coordinator test. Rust socket tests
still require TCP loopback. The full suite also regenerates the
reference in memory, checks the fixtures, and runs the opt-in ZMQ test explicitly. It separately regenerates the same seven scenarios using the parent checkout at HEAD. The comparison fails if the traced decisions change or the Python source files differ from their committed blobs.

Pull requests touching the Rust workspace, [Python tests for Rust](../tests/rust/)
or the CPU workflow run pinned replay and the native binding checks. Changes confined to the monitored Python engine paths
run `scripts/check.sh --head-only` and the native checks. They compare current
Python decisions against the fixtures and Rust without fetching a historical
checkout. Matching pushes to `main` and manual runs execute the full suite.

## Compare decisions during execution

The [shadow checks](validation/shadow/README.md) feed the same inputs to Python
and a separate Rust worker. Only Python submits requests. The CPU suite includes
the differential scenarios, a deliberate routing divergence and two subscribers
connected to the same Python Coordinator. An optional single-host GPU check
observes a running Python orchestrator and compares its actions with Rust.

The two-stage TraceV1 adapter uses the same stage graph, forwarding,
completion and replica-loss policies as live routing. The trace supplies
its own snapshot order, replica placements and abort replies. It cannot
exercise the engine queues. The [live differential tests](../tests/rust/bindings/test_live_trace.py)
drive the Python and native request and output loops against the same
in-memory stage operations and compare the ordered results. They cover
a three-stage stream, ID reuse after abort and a new duplex turn during
a forward. Negative controls perturb live decisions to check that
the comparison detects a difference.

## Where to review

- [Replay contract and assumptions](docs/prototype-contract.md)
- [Snapshot codec and replay format](crates/omni-wire-schema/src)
- [Read-only coordinator client](crates/omni-coordinator/src/client)
- [Request state and routing](crates/omni-orchestrator/src)
- [Python reference generator and fixtures](validation/compat)

## Limits

The harness runs selected pinned Python methods with stand-ins for the surrounding
engine. It does not measure inference performance. The opt-in host is validated separately. Distributed rollout requires additional evidence. See the [opt-in local capture](validation/inference/README.md) for the narrower one-replica check. The subscriber observes freshness
at receive time. A future service must continuously poll and rebuild its subscriber
after prolonged stalls. A local digest or receipt counter cannot detect publisher
restarts or order two publishers.
