# Compare Python and Rust decisions during a run

Python owns the engine, output delivery and cleanup. A separate
[`omni-shadow` process](../../tools/omni-shadow/README.md) receives the
initial round-robin cursors and then a stream of snapshots, client attachments
and events. It has no engine connection. Its only output is an ordered list of
decisions per input. Python actions stay on the observer side of the pipe.

The caller enqueues each input before invoking the corresponding Python logic.
The worker and Python may finish in either order. The observer pairs results by
step and compares the complete ordered action lists. No engine call waits for
a decision from Rust. Input conversion and recording still run in the Python
process, so these checks cannot measure serving performance.

## CPU checks

Follow the [workspace setup](../../README.md#reproduce-the-reference-checks)
and run `scripts/check.sh` from `rust/`. To repeat the shadow checks alone
with the reference checkout in `OMNI_SRC`, run these commands.

```bash
cargo build --locked --workspace --all-features --bins --examples
bin="${CARGO_TARGET_DIR:-target}/debug"
python3 -m unittest discover -s validation/shadow -v
python3 -m unittest discover -s validation/coordinator -v
python3 -m unittest discover -s validation/inference -v
python3 validation/coordinator/check_subscribers.py "$bin/examples/coord_subscriber"
python3 validation/shadow/check_differential.py "$bin/omni-shadow" "$bin/omni-replay"
```

- The subscriber check uses two real SUB clients on a loopback Python
  Coordinator. It pairs identical publications by the SHA-256 digest of the
  original frame, then compares the decoded fields against the publisher JSON.
  It covers empty membership, three replicas on two stages, removal and
  recovery after restart. PUB/SUB can drop messages. The check requires a
  common publication for each transition and does not require identical
  delivery times or counts. A restart requires a new snapshot with a queue
  length unique to the new publisher. Pre-disconnect digests are ineligible.
- The decision check runs the [Python reference harness](../compat/README.md)
  alongside the worker. It covers multiple requests and replicas, failure,
  cancellation, slot reuse and reattachment. The full suite checks the
  reference revision and the current checkout. It deliberately advances one
  Rust cursor in a separate run and requires a mismatch reproducible with
  `omni-replay`. The nonzero replay exit in that negative control is expected.
- These tests use different boundaries. The decision check supplies a full
  snapshot on each step. It cannot detect subscriber stalls or message loss.

## Observe one real request

Use trusted sources and weights. Prepare the [pinned Python environment and
single-GPU deployment](../inference/README.md#deployment-for-a-single-gpu).
Set `REF` to a full checkout of the Python reference, `MODEL` to the local
CustomVoice checkpoint and `DEPLOY` to the single-GPU YAML. The sparse CPU
checkout lacks the engine dependencies and the example. Run from `rust/` in
a fresh process. The default source commit is the RFC pin
`1729151118ce95b3afc69bbd3cee8d4f0759d5b9`. To check the integration base,
use a checkout at `b839226cdc4ac480124551552978cebe446741f1` and pass
`--source-commit b839226cdc4ac480124551552978cebe446741f1`. The runner checks
the loaded pool, orchestrator and example file hashes. It does not verify an
entire checkout or environment.

```bash
cargo build --locked --release -p omni-shadow -p omni-orchestrator --features omni-orchestrator/replay --bins
bin="${CARGO_TARGET_DIR:-target}/release"
out="$(mktemp -d)/run.json"
PYTHONPATH="$REF${PYTHONPATH:+:$PYTHONPATH}" python3 validation/inference/live_shadow.py \
    --binary "$bin/omni-shadow" --output "$out" \
    --model "$MODEL" --deploy-config "$DEPLOY" \
    --example "$REF/examples/offline_inference/text_to_speech/qwen3_tts/end2end.py"
"$bin/omni-replay" "$out.trace.json"
```

If cold compilation of the FlashInfer sampler interferes with startup, set
`VLLM_USE_FLASHINFER_SAMPLER=0` for both reference runs and record that
setting with the results.

The hooks are scoped to this test process. They map admission to `start` and
finished stage outputs to `complete` before Python handles them. The comparison
uses the observed candidate list, selection, submitted replica and binding
cleanup. A successful terminal action also requires nonempty final audio.
Early stage submissions, mismatched request or replica IDs and extra
selections invalidate the comparison. This single-replica path verifies the
ordering of decisions. Only the CPU scenarios exercise a choice among
replicas. Audio content and model quality are outside this comparison.

This opt-in check covers a single local two-stage request with one available
replica per stage, no preselection or session routing, and async chunking
disabled. There is no Coordinator on this local path. The adapter projects
the observed local membership into an input snapshot with synthetic addresses,
zero counters and cursors, and a fixed request alias. It never sends the prompt,
audio or original request ID to the worker. Distributed inference, live aborts,
full duplex and Rust dispatch remain outside this check.

## Read the report

The observer accepts a bounded number of already sanitized events per run.
The default capacity is 256. The live check uses three. Lost inputs, missing
observations, worker failure, unsupported paths and timeouts invalidate the
comparison. The observer cannot issue retries or change Python's decision.
An unavailable output directory disables evidence collection and the test
exits unsuccessfully after Python runs. On POSIX, a timeout also terminates
the worker's process group to release inherited pipes.

| Status | Interpretation |
| --- | --- |
| `match` | The worker exited successfully and every observed step matched. |
| `mismatch` | At least one decision differed. `first_difference` gives the zero-based step, action index and differing values. |
| `incomplete` | Evidence is missing or unreliable. Do not count this run as equivalent. |

Inspect `overlap.first_response_before_last_input` and
`overlap.compared_before_finish` to distinguish work done during the request
from work drained at shutdown. A comparison alone does not establish overlap.
Use a new output path for each run. The companion `.trace.json` contains the
observed Python actions as expectations. A partial trace can cover only the
prefix with Python observations. A replay checks the Rust decisions for that
prefix and cannot reproduce transport or process faults.
