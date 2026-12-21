# RFC-1 cross-language compatibility fixtures

This directory generates the `TraceV1` replay fixtures from the pinned Python
reference ([vLLM-Omni `1729151118`](https://github.com/vllm-project/vllm-omni/commit/1729151118ce95b3afc69bbd3cee8d4f0759d5b9)),
and checks the `legacy_json` codec against the upstream hub decoder. It needs
only the Python 3.10+ stdlib and `git`. It does not use pip, the network,
torch, vllm or zmq.

| File | Purpose |
| --- | --- |
| `upstream_loader.py` | Checks the pinned sources, then uses `ast` to pull named symbols out of them. |
| `reference.py` | Runs the extracted upstream code with fakes and records contract actions. |
| `gen_traces.py` | Scenario inputs → `fixtures/*.trace.json` + `fixtures/MANIFEST.json`; `replay_trace()` re-derives a trace from its own inputs. |
| `hub_roundtrip.py` | Checks `ReplicaList` frames against the upstream hub decoder (stdin, Rust pipe, sample dump). |
| `test_compat.py` | unittest suite. The Rust checks are opt-in. |
| `fixtures/` | Checked-in, canonical traces. Regenerate them; don't hand-edit. Each top-level map entry or list item (one snapshot, one step) is one sorted JSON line. |

## Running

`OMNI_SRC` is required and has no default. It must name a vllm-omni git
checkout that contains the pinned commit.

```bash
export OMNI_SRC=<path to a vllm-omni checkout containing 1729151118>

python3 validation/compat/gen_traces.py            # regenerate fixtures
python3 validation/compat/gen_traces.py --check    # exit 1 if checked-in fixtures are stale
python3 -m unittest discover -s validation/compat -p 'test_*.py'

# optional: Rust codec + omni-replay (runs cargo; run from validation/compat)
cd validation/compat && OMNI_COMPAT_RUST=1 python3 -m unittest test_compat.RustTests -v
#   override commands: OMNI_COMPAT_CODEC_CMD, OMNI_COMPAT_REPLAY_CMD

# codec roundtrip: Rust example output on stdin -> upstream hub decoder
python3 validation/compat/hub_roundtrip.py --write-samples "$TMPDIR/frames"
cargo run -q -p omni-wire-schema --example codec < "$TMPDIR/frames/valid-empty.json" \
  | python3 validation/compat/hub_roundtrip.py --expect "$TMPDIR/frames/valid-empty.json"
python3 validation/compat/hub_roundtrip.py --rust-cmd "cargo run -q -p omni-wire-schema --example codec"
```

`hub_roundtrip.py` exit codes: 0 means OK. 1 means the frame decodes to a
different `ReplicaList` than `--expect`. 2 means the upstream hub would skip
the frame. 3 means schema drift: the frame has a field the lenient Python
decoder ignores or fills with a default, such as an extra key or a missing
`timestamp`. Byte identity with Python `json.dumps` is reported but not
required.

## Provenance

The loader checks that the pinned commit object exists in `$OMNI_SRC`
(`git cat-file -e`). It then reads `git ls-tree <commit>` for every file used
and checks the git blob hash of the file bytes on disk. The bytes that pass
this check are the bytes that get parsed. It never consults `HEAD`,
`FETCH_HEAD` or other checkout metadata, so any checkout with that commit and
unmodified files works. Upstream is never imported as a package. Only named
symbols are compiled. Their filenames are `<OMNI_SRC>/<relative path>` and they
keep upstream line numbers, so no machine path ends up in code objects or
fixtures. Any other upstream call fails loudly.

`fixtures/MANIFEST.json` records the commit, the blob hashes and the fixture
digests.

## Differential check against a newer checkout

The pinned check above is the default and the only mode that writes fixtures.
A separate, explicit check regenerates the traces from another verified
upstream commit and compares them with the committed, pin-generated traces.
Run it from this directory with a clean vllm-omni checkout:

```bash
OMNI_COMPARE_HEAD=1 OMNI_SRC="$PWD/.." python3 validation/compat/gen_traces.py --check
OMNI_COMPARE_HEAD=<40-hex commit> OMNI_SRC=<checkout> python3 validation/compat/gen_traces.py --check
```

`1` resolves `HEAD` of `$OMNI_SRC` once. A full commit id names that commit
instead. Any other non-empty value is rejected. The loader then applies the
same `git ls-tree` and blob checks to that commit, so modified used files fail
the check. Without `--check` the generator exits 2 and writes nothing.

The check first requires the committed traces to match the digests in
`MANIFEST.json` and that manifest to name the pinned commit. It prints whether
each used file is the same as at the pin, then compares every regenerated
`*.trace.json` byte for byte. `MANIFEST.json` is pin-specific and is not
regenerated. A difference prints `DIFFERS <file> at line <n>`. Because one step
is one line, the line identifies the step. The exit status is 1.

The same scenario inputs drive the newer code. The harness still extracts only
the listed symbols. Two upstream additions are handled without changing what
is modeled:

- `StagePool.__init__` sets `_has_native_mrv2_data_plane` through
  `uses_native_mrv2_data_plane`. When the source `stage_pool.py` references
  that name, the real function is lifted from
  `vllm_omni/core/sched/omni_scheduling_coordinator.py` and verified like the
  other files. The pinned run does not read that file.
- `release_binding` calls `retire_worker_request_id`. The method is extracted
  where the source defines it.

Pools get no stage config. Only the non-native CPU path is modeled: no async
chunk adapter and no MRv2 native data plane. `HarnessPool` raises if either
gate is set. Transfer-resource release stays a no-op. `test_compat.py` refuses
to import while `OMNI_COMPARE_HEAD` is set, so the pinned suite never runs
against another commit.

## Trace events

Events are `start`, `complete`, `fail`, `cancel`, `aborted` and `lost`, plus
one replay-only initialization event:

```json
{"kind": "bind", "id": "r", "stage": 0, "input_addr": "tcp://s0-c:7000"}
```

`bind` seeds an existing per-request address affinity for one stage before
`start`, using the real `StagePool.bind`, which writes `_affinity`. It never
produces actions. It is ignored once the request is known: active, deferred,
cancelling or terminal. The real `preselect_replica_id` then decides:

- A live binding (UP and attached) wins over the round-robin cursor and does
  not advance the cursor.
- A stale binding is evicted, and the balancer chooses again.

A single trace interleaves several requests. The trace envelope is unchanged.

## Modeled vs authentic

**Authentic (pinned upstream code, unmodified):**

- `messages.py`: `ReplicaStatus`, `ReplicaInfo`, `ReplicaList`.
- `load_balancer.py`: `RoundRobinBalancer`. It starts at the trace's
  `cursors`, with one instance per stage.
- `OmniCoordinator.get_active_replicas` + `publish_replica_list_update`. Every
  snapshot string is the exact frame the PUB socket would send, including the
  UP-only filter.
- `OmniCoordClientForHub._recv_loop` / `_decode_replica_list` /
  `get_replicas_for_stage`. Every snapshot reaches routing through the real hub
  decode path.
- `StagePool.__init__`, `add_client`/`remove_client` (from `attached`), `bind`,
  `preselect_replica_id`, `_collect_serviceable_replicas`,
  `get_bound_replica_id`, `release_bindings` and `abort_requests`:
    - `route.candidates` is `_collect_serviceable_replicas()`.
    - `selected`/`submit`/`deferred` come from `preselect_replica_id`, with
    `selected = _affinity[id]`.
- `OrchestratorBase._handle_abort`, `_abort_request_ids`,
  `_cleanup_request_ids`, `_release_request_bindings`:
    - Stage failure (`fail`) and replica loss (`lost`) run
    `_cleanup_request_ids(abort=True, trace_error=...)`, as pinned
    `_handle_stage_error` and `_handle_dead_replica` do. The recorded
    sequence is `abort` 0, `abort` 1, `release`, `terminal: failed`.
    - Cancel runs `_handle_abort`, and so `_cleanup_request_ids(abort=True)`.
    - Partial-output eligibility comes from the real `abort_requests` +
    `_abort_request_ids` filters. Only the final AR stage contributes, and
    only when the request is bound there.

**Synthetic mappings (how an action is observed):**

- `abort` is one call of a pool's `abort_requests` (a `StagePool` subclass
  that records the call, then runs the real method). The call is recorded for
  a request that still has orchestrator state, whether or not that pool holds
  a binding. Upstream `_abort_request_ids` invokes every pool. Pool calls for
  an unknown or already-terminal request (cancel after the end) are not
  recorded. For an unknown request the real `_abort_request_ids` still calls
  every pool's `release_bindings`. That drops a binding seeded by `bind`, so a
  later `start` is routed by the cursor. No `release` action is recorded.
- `release` is a `_release_request_bindings` call for a request that still
  has state.
- `terminal` comes from the faked request trace's `fail`/`end`.
- `ack`/`partial` are the `AbortResultMessage` / `OutputMessage` queue
  contents. `ErrorMessage`s from failure paths are frontend delivery and are
  not contract actions.

**Faked (no behavior of interest):** zmq sockets, engine clients (abort is a
no-op), the output processor (it returns one partial object per request bound
at that stage), message dataclasses, the trace span, and `time()`.

**Modeled (follows the RFC-1 replay contract, not pinned code paths):**

1. Event sequencing: what counts as a late or ignored event. Events after
   terminal or during cancellation are ignored, as are a completion for a
   stage the request isn't running at and a duplicate start or completion.
   Pinned Python has concurrent coroutines here, not a single event stream.
2. `fail`/`lost` apply only to a stage that was submitted, until terminal.
   Like pinned `_handle_dead_replica`'s `stage_submit_ts` scan, this covers a
   stage the request has already moved past. So losing the Stage 0 replica
   while Stage 1 runs or is deferred fails the request. A `fail`/`lost` for a
   stage that was never submitted (deferred) is stale and ignored.
   - `lost` additionally requires `get_bound_replica_id == replica_id`. The
     harness asserts that this equals the replica recorded at submit, so no
     fixture depends on address remapping.
   - `lost` is a per-request notification. The "stage has no live replica,
     fail everyone" fan-out and global eviction are outside the model.
3. Two-phase cancel. `cancel` runs the real `_handle_abort` until it awaits
   the final pool's abort. `aborted` resolves that await with the partial or
   the error. A normal cancel then releases, records `terminal: cancelled`
   and replies.
4. Abort error (`aborted` with `error`): the final (second) pool's abort
   raises inside `_cleanup_request_ids`, before `_release_request_bindings`.
   The real `_handle_abort` then still unblocks an RPC caller with the error
   (L953–969) or re-raises for fire-and-forget. The harness records
   `terminal: failed`, then the acks (`partial: null`, same error), and **no
   `release`**. This records what was observed. It does not infer any
   successful upstream cleanup. Pinned Python keeps the request state and
   bindings there (a leak). The harness only drops its own bookkeeping so
   that later events count as after terminal.
5. A concurrent second cancel doesn't start a second `_handle_abort`. Each
   extra RPC is acked after the first, with `partial: null` and the same
   error. Outstanding callers are idempotent by correlated RPC ID while the
   abort is pending: repeating an ID that is already waiting, including the
   first caller's, registers nothing and the ID is acked once. A
   fire-and-forget cancel never adds a caller. Its partial output, if it was
   the first cancel, is still delivered as a `partial` action. After the
   terminal transition every cancel RPC is a new call and is acked again.

## Coverage

The fixtures cover these cases:

- Round-robin routing, where snapshot order differs from replica-ID order.
- Nonzero initial cursors.
- A cursor carried across a membership change.
- Unattached or DOWN replicas.
- Seeded bindings:
    - A live binding different from the cursor pick, with the next fresh
    request showing the cursor did not move.
    - Stale bindings (DOWN, or UP but unattached) evicted and re-chosen.
    - `bind` while active or after terminal, which is ignored.
    - A seeded Stage 1 binding that a `lost` must not act on before submit.
    - `cancel` (RPC and fire-and-forget) before `start`, which drops the seeded
    binding.
- Stage-0 and stage-1 failure.
- Stage-0 `fail`/`lost` after the request advanced to Stage 1, both running
  and deferred.
- Stale `fail`/`lost` for a stage that was never submitted.
- Confirmed and unconfirmed replica loss.
- Deferral at both stages with retry, and a trace ending at `deferred`.
- Cancel while deferred at Stage 1. A late retry, made while Stage 1 is
  serviceable again, is ignored both during the abort and after terminal.
- RPC and fire-and-forget cancellation with partial output.
- Partial output dropped at stage 0, while deferred, or after an abort error.
- Late outputs after cancellation.
- Abort error with two RPC callers, and with fire-and-forget.
- Completion winning the race against cancel.
- Repeated cancel with distinct RPCs, and the same RPC ID repeated while the
  abort is pending (the first caller's, a later caller's, and after a
  fire-and-forget first cancel).
- A duplicate `aborted` event.

`test_compat.py` also checks these properties:

- Every fixture replays from its own inputs (`replay_trace`).
- Content-only edits of `expected` fail replay. The edits cover a wrong
  replica or selection, reordered candidates, a wrong status, a swapped abort
  order, a missing release, a wrong error, a wrong stage and an extra action.
  The Rust replay gets the same edits under `OMNI_COMPAT_RUST=1`.
- No file here contains a machine-specific path.

## Limitations

- These are synthetic fixtures. They cannot show equivalence with
  production. RFC-1 also requires a sanitized trace from a real inference
  run.
- After an abort error, the Python runtime may retry cleanup. The test
  harness cannot establish that outcome. The [prototype contract](../../docs/prototype-contract.md)
  requires a conservative acknowledgement until release is confirmed.
  The separate policy check in `validation/replay/check_interleavings.py` requires the
  original error for both the original and a new RPC ID. This is a model
  decision and is excluded from the upstream equivalence count.
- Concurrency between Python coroutines (for example, an error output
  arriving during an in-flight abort) is reduced to the sequencing rules
  above.
