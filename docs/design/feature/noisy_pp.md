# Noisy PP

> **Status:** `noisy_pp_plan` / `noisy_pp_executor` live under
> `vllm_omni.diffusion.distributed.noisy_pipeline_parallel` (request path).
> Mainline types KV only as `SupportsNoisyPPKV` (like stepwise
> `SupportsStepExecution`); concrete NoisyKV pools stay experimental
> (`vllm_omni.experimental.ar_diffusion.kv_cache.noisy`). AR-Diffusion
> engine/runner wiring remains experimental. Not a public HTTP schema.
>
> **Tracking:** [#102](https://github.com/JiusiServe/vllm-omni-project-manage/issues/102)
> (v0.31), quality [#103](https://github.com/JiusiServe/vllm-omni-project-manage/issues/103)
> (v0.32). PR [#8282](https://github.com/vllm-project/vllm-omni/pull/8282).

## Table of Contents

- [Overview](#overview)
    - [Symbols](#symbols)
    - [What is a cell?](#what-is-a-cell)
- [Scope](#scope)
- [Architecture](#architecture)
- [Noisy PP plan](#noisy-pp-plan)
- [Noisy PP executor](#noisy-pp-executor)
- [NoisyKV](#noisykv)
- [Configuration](#configuration)
- [Compatibility](#compatibility)
- [Testing](#testing)
- [Streaming](#streaming)
- [Open issues](#open-issues)
- [Related](#related)

## Overview

Noisy PP is the Cell path on Omni's existing **layer PP**. Scheduler and
worker exchange a single request; the cell pipeline runs to completion inside
that request (`forward` → `admit_cell_request` → `run_cell_pipeline` →
`emit_cell_output`).

### Symbols

| Symbol | Config | Meaning |
| --- | --- | --- |
| `N` | `num_chunks` | Chunks |
| `D` | `num_denoise_steps` | Noisy denoise steps only (not counting clean) |
| `S` | `step_replicas` | Step replicas on the denoise axis; `S ∈ {1, D, D+1}` |
| `G` | `layer_groups` | Layer groups per step replica; `world = S·G` |
| `B`, `K` | `blocks`, `blocks_per_rank` | DiT blocks; contiguous blocks per rank in a group |
| `H` | `kv_history_chunks` | History window — free (`≥0`) on every topology, independent of both the ordering and the clean step |
| Cell `(c,s,b)` | — | Schedule task + KV version (+ `req` when batched) |
| Tick | — | One cell on one rank (one block forward) |
| `R` | `max_batch_size` | Max micro-batch requests per rank per tick |

### What is a cell?

A **cell** `(c, s, b)` is the schedule/KV atom — one DiT **block** forward on
one tick — not a whole chunk and not a full denoise step.

| | | |
| --- | --- | --- |
| `c` | chunk | Temporal latent slice |
| `s` | step | Denoise index (`0…D-1` noisy; `D` clean when present) |
| `b` | block | Transformer block index |

```text
chunk c → step s → cell (c,s,b)   # one tick / rank = one block
```

History KV is matched on the **same** `b` only. With `K>1` local blocks, one
`(c,s)` spans multiple ticks.

Three orderings; Latest-KV and Same-Step share the diagonal (vertical) topology:

| Strategy | Advance | History KV |
| --- | --- | --- |
| **Self-Forcing** (`Ordering.SELF_FORCING`) | Finish one chunk before the next | Clean `(c', D, b)` only |
| **Latest-KV** (`Ordering.LATEST_KV`) | Diagonal cell overlap | Newest finished `(c', s*, b)` with completion tick strictly earlier |
| **Same-Step** (`Ordering.SAME_STEP`) | Same diagonal placement | Matching step `(c', s, b)`; fixed clean sink from chunk 0 |

`S = 1` is native layer PP. Vertical schedules use `S ∈ {D, D+1}`:
`S = D` (Same-Step; first-chunk sink uses the last replica) or `S = D+1` (one weight replica per noisy step
plus clean). Activations still follow PP (`next_rank` after the block that
feeds the next group). KV is keyed **per block** `b`: publish / transfer /
wait when that cell finishes; a remote reader of `b` does not wait for the
producer's other local blocks.

CausVidWan supports Self-Forcing (`S=1`), Latest-KV (`S=D+1`), and
Same-Step (`S=D`). Self-Forcing and Latest-KV run a clean pass for each
chunk. Same-Step runs one clean pass for the first chunk when its KV will be used.

Acceptance for #102: reproducible basic function + recorded config. No FPS /
speedup SLA. DreamZero / LingBot paged-session defaults must not regress.

## Scope

| Axis | Unit |
| --- | --- |
| **Model / weight split** | Unchanged PP: ranks own contiguous layer groups (`G = ⌈B/K⌉`); `pipeline_parallel_size = S·G` |
| **Schedule / KV** | Cell `(chunk, step, block)` — one transformer block per tick |

`cell_schedule` (request `extra_args`) must match the deployment topology:
`S=1` → Self-Forcing, `S=D+1` → Latest-KV, `S=D` → Same-Step. CausVidWan
defaults to `self_forcing` for `S=1` and `latest_kv` for `S>1`. Pass
`cell_schedule: same_step` explicitly to select Same-Step.
An optional session keeps the required history across generations
([Realtime AR-Diffusion sessions](realtime_ar_diffusion.md)).

## Architecture

```text
s = pp_rank // G ,   g = pp_rank % G ,   rank(s, g) = s·G + g
```

Layer split uses `(g, G)` via `get_pp_indices(B, pp_rank % G, G)`, not
`world = S·G`. Production Wan2.2 PP stays on its existing path.

```text
Optional Session
        │
        ▼
ARDiffusionModelRunner (experimental)
  ├─ Legacy → SupportsStepExecution + paged KV
  └─ Cell   → SupportsNoisyPPKV + CellPlan
        │
   noisy_pp_plan │ noisy_pp_executor (tick loop, PP P2P)
        │           (mainline; no import of NoisyKV types)
        └──── inject experimental NoisyKVState (implements SupportsNoisyPPKV)
```

### How it works

1. The pipeline builds a `CellSchedule` from request `extra_args` and calls
   `build_cell_plan()` (pure function, no torch).
2. `ARDiffusionModelRunner` binds an `ARDiffusionCellContext` over a
   `SupportsNoisyPPKV` backend (today: experimental `NoisyKVState` on a shared
   `NoisyKVCache`) for the request.
3. `run_cell_pipeline()` admits inflight plans, runs one cell per tick on each
   rank, and overlaps KV / activation P2P with compute.
4. Rank 0 gathers finished chunk latents (or streams them) for VAE decode.

## Noisy PP plan

Implemented in `vllm_omni/diffusion/distributed/noisy_pipeline_parallel/noisy_pp_plan.py`.

- **In:** `CellSchedule(N, D, S, G, B, K, ordering, H)`.
- **Out:** `CellPlan` — per-tick cells `(c,s,b)`, plus `sources` / `transfers` /
  `last_use` keyed by cell.

Visibility for history of the same block `b`:

```text
# Latest-KV / Self-Forcing (Self-Forcing exposes only clean by then)
s* = max { s | P(c', s, b) < current_tick }
src = (c', s*, b)

# Same-Step: same step × block → same rank → local only
src = (c', s_task, b)   # only if P(c', s_task, b) < current_tick
# no ordinary-history KV transfers under Same-Step; sink is an exception
```

Invariants:

- `S ∈ {1, D, D+1}`
- Same-Step ⇒ `S = D` (no per-chunk clean; `S=1` only when `D=1`); Self-Forcing ⇒ `S = 1` (layer PP); Latest-KV ⇒ `S = D+1` (clean)
- No Latest-KV edge inside the same micro-batch / tick
- Cross-rank KV ready before use (Latest-KV / Self-Forcing when remote)
- Ordinary Same-Step history never needs KV P2P; the clean sink is distributed once
- Finite `H` + `last_use` bounds residency
- Consumer of `b` never waits on producer's `b' ≠ b` (activation edges are separate)

## Noisy PP executor

Implemented in `vllm_omni/diffusion/distributed/noisy_pipeline_parallel/noisy_pp_executor.py`.

Per tick on each rank:

1. Wait transfers required by this cell's `sources` (same `b`).
2. Forward one block via `CellAdapter`; **publish KV immediately**.
3. Post planned KV `isend` (do not wait for remote recv).
4. Wait posted handles; `evict` versions past last-use once sends complete.

Received versions are readable only on a later tick. Same-tick producer /
consumer of the same version is forbidden.

On the request path, Runner `execute_model` / `execute_model_batch` share the
same Noisy KV lifecycle (`reset` before bind; `close_session` / ephemeral
release after success; fail-closed release on error), bind the KV pool, and
delegate to Pipeline `forward`, which admits via `admit_cell_request`, runs
`run_cell_pipeline` to completion, then `emit_cell_output`. A batch may not
schedule two requests on the same session id (batch-wide reset would otherwise
run before per-request execution). Admit / drop / fail-closed cleanup prevent
mid-request leaks of `VersionPool` slots.
`streaming_output=True` enables `async_chunk_decode`; non-streaming requests
can opt into decode overlap with `extra_args.async_chunk_decode=True`.
Decode requires a vertical topology or `S=1, G=1`, with a non-tiled,
single-owner VAE. Abort cancels any active `AsyncStreamDecodeJob`.

## NoisyKV

### KV lifecycle boundary

The [AR-Diffusion backend contract](ar_diffusion_kv_backends.md) describes the
shared preparation/publication, request/history lifetime, and compute-member
boundaries used by the legacy and Noisy paths. Storage remains backend-specific.

`KVCacheLifecycle[OwnerT]` separates `finish_request(owner)` from
`release_history(owner)`. Owners are backend-local: a legacy session/branch
adapter or a Noisy version namespace. The protocol does not require shared
token, layer or Cell coordinates.

Legacy window/segment commits and Noisy retention select history independently.
Finishing a request keeps that history and retires temporary execution state;
releasing history returns pool pages/slots, not their backing tensors. Model
computation must stop before either operation; storage communication must
complete before a page or slot is recycled.

Noisy `protect` can declare future products to retain, while `retain_history`
validates already-resident products. `finish_request` preserves those versions;
`release_history` rejects active owners and releases finished history. A later
request may bind the retained namespace using the existing continuation plan
and absolute chunk positions. `end_request(req, retain=...)` remains the
compatibility boundary; `retain=()` clears history explicitly.

Implemented in `vllm_omni/experimental/ar_diffusion/kv_cache/noisy.py`
(`NoisyKVCache` / `NoisyKVState`). Stays experimental; not graduated with
the plan/executor. Mainline only sees `SupportsNoisyPPKV` on the cell
context.

| | |
| --- | --- |
| Unit | K/V for `(req, c, s, b)` — one block |
| Storage | Per-layer `VersionPool` from `ARDiffusionNoisyKVSpec` |
| Transport | Planned PP-group P2P; post on cell complete |
| Eviction | `last_use` per cell; no in-place overwrite of live sends |

Per-tick KV traffic ≈ history depth × one block × tokens × heads × dim per
remote source. Mitigations: post-on-produce, dedupe `(version, dst)`, larger `G`.

Physis pipelines run chunk 0's denoising and clean pass before scheduling
the remaining chunks. Their tail plans set the internal
`same_step_external_sink=True`, so the plan's local chunk 0 is the first tail
chunk and follows the same rolling history policy as the other tail chunks.
Physis Wan runs the clean pass on the final step replica and sends each
layer's pre-RoPE K/V to the other replicas that read that layer. Noisy KV
keeps the three latent frames of sink K/V separately from ordinary
one-frame version slots. Attention applies RoPE after assembling the
sink and rolling window. If a Wan layer group fails to capture the sink, it
forwards a failure marker through the capture chain. All PP ranks agree on
capture success and geometry before sending sink K/V, then drop the failed
request on error. Physis LTX and H3 keep their transformer-local sink storage.

### Same-Step with a first-chunk clean sink

`Ordering.SAME_STEP` uses a first-chunk clean sink for multi-chunk requests and
persistent single-chunk bootstrap requests.
The topology stays `S=D`. The CausVid pipeline completes chunk 0's denoising
schedule, then runs a separate clean pass on the last replica using chunk 0's
final latent. When the replica spans layer groups, the last group sends that
latent back to the first group for the clean pass. All PP ranks check the
handoff result before scheduling the clean pass. Noisy KV publishes and
transfers the raw sink keys. On first read, each local layer materializes
a request-scoped paged view with CausVid's original absolute chunk-zero
RoPE. The raw pages are the versions retained across sessions.
The shipped Self-Forcing and Latest-KV presets set
`ar_diffusion_stage_config.allow_same_step: false` to omit the materialized
sink-key slot. Custom deployments may enable Same-Step and request a denoise
step count matching their replica count.
An ephemeral single-chunk request skips the unused clean pass. A persistent
single-chunk request retains the sink for continuation.

Each chunk reads the fixed clean sink plus its most recent `H` Same-Step
history chunks, deduplicating chunk 0 while it is in the window. `H=0` keeps
the sink. This mode currently admits one request at a time; checkpoint quality
requires separate validation.

## Configuration

| Layer | Key | Meaning |
| --- | --- | --- |
| `parallel_config` | `pipeline_parallel_size` | `S·G` |
| `ar_diffusion_stage_config` | `step_replicas` | `S` |
| | `max_batch_size` | `R` |
| | `max_history_chunks` | Cap for `H` |
| Request `extra_args` | `cell_schedule` | CausVidWan: `self_forcing` \| `latest_kv` \| `same_step`. Physis: `same_step`. |
| | `num_chunks`, `num_denoise_steps`, `kv_history_chunks` | `N`, `D`, `H` (clean scheduling follows the ordering and CellPlan shape) |

Backend: `ARDiffusionEngine` + mp executor from deploy YAML.
Last-noisy finish rank: `S=1` → `G-1`; vertical `S ∈ {D, D+1}` → `D·G-1`
(used for `chunk_timeline_file`). Remote `async_chunk_decode` `source_rank` is
that finish rank only when `S > 1`. `S=1` decodes locally: `G=1` (single
rank, which owns the VAE) keeps local `async_chunk_decode`; `G>1` rejects it
(fail fast — the finish rank `G-1` has no VAE).

## Compatibility

Only-`SupportsARDiffusionPipeline` paths keep today's behavior. Default
DreamZero / LingBot YAMLs must not silently enter `run_cell_pipeline`.

| Combination | Status |
| --- | --- |
| No session + Self-Forcing / Latest-KV | Supported (opt-in; CausVid) |
| No session + Same-Step | Supported schedule path with a clean sink; checkpoint quality requires validation |
| Session + legacy loop | Supported (unchanged) |
| Session + Cell path | Supported (single active session; see [#9758](https://github.com/vllm-project/vllm-omni/pull/9758)) |

**CausVidWan S=1 default:** if request `extra_args` omits `kv_history_chunks`,
`H` defaults to model `max_history_chunks` (not `0`) — that adds the history
window (and its KV reuse) versus the previous unset→`H=0` behavior; set
`kv_history_chunks: 0` to run without history. The clean step is unaffected:
`self_forcing` always runs it (ordering property).

**S=1 without the clean step is intentionally gone:** `self_forcing` always
runs the clean step regardless of `H`. Same-Step (`S=D`, including `S=1`
when `D=1`) runs clean only for chunk 0. `kv_history_chunks: 0` removes recent
history but retains the Same-Step sink.

KV assembly is `SupportsARDiffusionNoisyKV`: `ar_diffusion_noisy_kv_spec()`
and `bind_ar_diffusion_noisy_kv()`. The runner allocates, binds, and releases
that pool around the existing request entry. It does not open a Cell mode, and
it does not choose the executor from `noisy_kv_cache is not None`. The pipeline
builds the plan and calls `run_cell_pipeline` from its request `forward`.

## Testing

CPU: `tests/diffusion/distributed/noisy_pipeline_parallel/test_{noisy_pp_plan,noisy_pp_executor}.py`;
NoisyKV: `tests/diffusion/ar_diffusion/test_noisy_kv*.py`, `test_noisy_session.py`;
plus CausVid / Physis model resolve tests.

GPU (record config): `S=1` Self-Forcing; `S=D` Same-Step; `S=D+1` Latest-KV
(`benchmarks/` / recipe smoke).

## Streaming

With `streaming_output=True`, Request-mode CausVid sends ordered `CHUNK_READY`
video chunks to Engine during one forward, without enabling `step_execution`.
Engine owns client output; chunks do not advance the request scheduler, and
successful completion does not resend the clip. Gaps or out-of-order chunks
are errors; partial output does not suppress a later failure.

CausVid enables `supports_request_cancellation`; cell ticks call
`check_request_cancellation()` at PP-safe boundaries. Chunks route by active
`request_id`; `rpc_id` only correlates RPCs. Before returning or raising,
Worker closes emit callbacks and drains submitted chunks before the execution
reply can retire request state. A drain timeout stops the Worker.

## Open issues

- Streaming: multi-GPU end-to-end coverage and chunk reorder/buffering remain open.
- Paged session vs NoisyKV still separate prealloc; no TP × Noisy PP yet.
- Multi-session NoisyKV pool admission / bounded eviction (single-session is the
  current contract).
- Micro-batch packing (`R`): attention still loops per-member paged-KV views;
  DiT FFN/embed/unembed pack via executor-organized ``ComputeBatch`` +
  ``CellAdapter.forward`` when ``max_batch_size>1``. Varlen / pad merge
  and Legacy step Batch remain open.
- Plan with `K>1` multiplies ticks; activation inbox is keyed by
  `(chunk, step)` (R=1 friendly).

## Cell Batch (Noisy KV)

Batch is a Noisy PP execution contract, not a model feature. Same boundary as
Stepwise: the generic runtime organizes compute; the model consumes a batch.
Pipeline admits requests and passes a ``kv_id → CellAdapter`` map; it does not
own batch policy.

Per slot, ``run_cell_pipeline`` collects ready tasks, groups them with
``organize_batches`` (``compatibility_key`` + ``max_batch_size`` split, no
deferral to a later plan slot), maps each member's activation by request
identity for the consumer ``(chunk, step)``, then calls ``CellAdapter.forward``.

``ComputeBatch`` requires a shared DiT ``block`` only; each member keeps its
own ``(chunk, step, block)``, KV view, and output row. CausVid's ``WanCell``
keys on ``(block, latent_shape, dtype)``; chunk / step / timestep are member
inputs. ``forward`` packs per-member noise levels and chunk RoPE (e.g.
``timesteps=[800, 500]``, ``chunks=[0, 3]``) into embed / block / unembed.

Each member contributes exactly one tensor row and one KV view. Activation
payloads and model outputs validate that row count rather than broadcasting a
mismatched tensor. Local activation retention and PP boundary sends are decided
per member, independently of other requests in the slot. Local handoffs record
the expected consumer Cell and reject a different consumer. A missing send payload
is an execution error.

CausVid reuses conditioning and RoPE across blocks while the ordered prompt
tensors stay unchanged. Changing the member composition invalidates the caches;
noise levels remain part of the embedding key. Only the current noise-level embedding is cached; CPU noise levels form the
key before any device transfer, so cache hits need no GPU readback. RoPE
retention is bounded by the current pack size and refreshed on access.
Prompt tensors must remain immutable during execution. Physis continues to run
one member at a time through the same explicit member-map runtime entry.

Async VAE decode retains a separate temporal state per member. Each request in
an execution wave receives a deterministic Gloo tag from its input position;
sender and VAE owner use the same tag, so interleaved member chunks cannot match
another request's receives. Single-request execution uses tag 0. The Pipeline
joins all decode jobs before returning and cancels them on admission, compute,
or output failure. Cancellation drains posted latent transfers before the next
wave reuses tags; a failed drain stops the Worker rather than reusing an unsafe
communication group. Cancellation skips pending decode work and waits for the
active decoder before releasing VAE state. A sender, decoder, or transfer
cancellation timeout terminates the Worker; Ray kills the actor so the failure
monitor tears down peers. This does not change Engine dispatch or Request completion.

## Related

- [Realtime AR-Diffusion sessions](realtime_ar_diffusion.md)
- [AR-Diffusion pipeline capability](../ar_diffusion_pipeline_capability.md)
- [Pipeline Parallel](pipeline_parallel.md)
- Recipe: [`recipes/Physis-AI/CausVid-Wan.md`](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Physis-AI/CausVid-Wan.md)
- Code: `vllm_omni/diffusion/distributed/noisy_pipeline_parallel/{batch,noisy_pp_plan,noisy_pp_executor}.py`;
  NoisyKV: `vllm_omni/experimental/ar_diffusion/kv_cache/noisy.py`
