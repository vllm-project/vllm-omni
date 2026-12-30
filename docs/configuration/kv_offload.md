# KV Cache Offload (Thinker AR Stage)

When the thinker AR stage runs out of GPU KV blocks it must either preempt
requests and re-prefill them later, or push KV blocks somewhere else. This
recipe covers the second option: spilling KV (and hidden states) to a CPU
cache so a request can resume without recomputing prefill.

The established backend is **LMCache** via vLLM's `LMCacheConnectorV1`.
An opt-in Mooncake KV/HS backend for Qwen3-Omni MRv2 turn and duplex serving
is described below. Hidden states are
stored alongside KV because downstream stages (talker, code2wav) read the
full thinker HS sequence — restoring KV alone would leave a hole for the
cached prefix.

!!! note
    vLLM v1's `OffloadingConnector` is **not** wired up on this path. An
    earlier iteration used it but it was removed (per-step CPU overhead was
    too high), so all CPU spill flows through LMCache.

## Requirements

- A single GPU is sufficient.
- `pip install lmcache` and (optionally) a reachable LMCache server or
  config file.

## Configuration surface

All options live on the **per-stage** `omni_kv_config` field:

```yaml
omni_kv_config:
  kv_store_config:
    lmcache_config:
      config_file: ""               # "" -> LMCache defaults
                                    # path -> exported as LMCACHE_CONFIG_FILE
      # Any other key here is forwarded to LMCache as lmcache.<key>.
      # Example: max_local_cpu_size: 4.0
```

`lmcache.enable_hidden_state_cache` is forced on automatically whenever
`lmcache_config` is present, so the `HiddenStateStore` is created without
a manual flag.

## Usage

Override the thinker stage in the
[default Qwen2.5-Omni deploy config](gh-file:vllm_omni/deploy/qwen2_5_omni.yaml).
Add the LMCache block and disable in-GPU prefix caching on the same stage
(LMCache manages prefix-keyed CPU storage of its own):

```yaml
stages:
  - stage_id: 0
    enable_prefix_caching: false
    omni_kv_config:
      kv_store_config:
        lmcache_config:
          config_file: ""    # or /path/to/lmcache.yaml
```

```bash
vllm serve Qwen/Qwen2.5-Omni-3B --omni --port 8091 \
    --deploy-config /path/to/qwen2_5_omni_kv_offload.yaml
```

With this configuration the thinker stores per-layer hidden states into
LMCache alongside KV, keyed by the same chunk hashes. A later request that
hits the cached KV prefix will also recover the matching HS, so the talker
receives a complete HS sequence even though prefill was skipped for the
cached tokens.

If LMCache is not installed, the engine refuses to start (early, with a
clear error). Set `config_file` to a YAML when you need to point at a
remote LMCache instance or override defaults; an empty string uses
in-process defaults, which is the right pick for local testing.

## Python API

```python
from vllm_omni.entrypoints.omni import Omni

omni = Omni(
    model="Qwen/Qwen2.5-Omni-3B",
    deploy_config="qwen2_5_omni_kv_offload.yaml",
)
outputs = omni.generate(prompts, omni.default_sampling_params_list)
omni.close()
```

The end-to-end test
[tests/engine/test_kv_offload_with_model.py](gh-file:tests/engine/test_kv_offload_with_model.py)
is the canonical executable example.

## Operational notes

- `enable_prefix_caching` must be `false` on the stage that uses LMCache. The
  engine refuses the combination at kv-cache init: KV received through a
  connector is reported as `num_computed_tokens` too, and the omni prefix cache
  cannot tell it from a local hit. Prefix reuse still happens — it is served
  from LMCache rather than from GPU memory.
- Make sure `LMCACHE_CONFIG_FILE` (set automatically from
  `lmcache_config.config_file`) or the default config points at a reachable
  backend. Misconfiguration surfaces at engine init, not at first request.
- Partial HS retrieves can occur when LMCache's HS pool is smaller than the
  KV pool and the HS LRU evicts faster, which the shipped defaults already
  make likely (2 GB against 5 GB). The runner detects this per layer, logs an
  error, and restores nothing. The request still degrades: its KV hit has
  already skipped the prefill, so the talker is conditioned on the suffix
  alone. Sizing the HS pool at least as large as the KV pool makes this less
  likely, but it is not a correctness guarantee — the pools still evict
  independently. The guarantee needs the scheduler to cap the hit at what both
  tiers cover.
- This recipe targets the AR thinker stage. The diffusion / talker stages
  do not consume `omni_kv_config`.

## Mooncake KV and hidden-state caching (experimental)

The Mooncake backend stores prompt-prefix KV together with the captured input
embeddings and selected-layer hidden states required by Qwen3-Omni Talker.
It wraps vLLM's Mooncake Store **KV connector**. It is independent of Omni's
similarly named inter-stage `MooncakeStoreConnector`, which transports stage
outputs and does not add prefix reuse.

This implements milestone M1 (turn serving) of
[RFC #9908](https://github.com/vllm-project/vllm-omni/issues/9908) and adds
duplex sessions from milestone M2. For turn serving, set
`enable_prefix_caching: true` on the Thinker stage to combine local GPU KV reuse
with Mooncake; the CUDA `qwen3_omni_moe.yaml` turn profile already sets it.
Setting it to `false`, or leaving it unset in a profile that does not set it,
retains the Mooncake-only mode. Duplex sessions use only the Mooncake-only mode;
startup rejects `enable_prefix_caching: true` with `session_mode: duplex`. Without `mooncake_config`,
local prefix caching behaves as before. The
[design document](../design/feature/mooncake_kv_hs_cache.md) describes the
request lifecycle and two-level cooperation.

The original adapter integration used vLLM `0.33.0` at source revision
`4ba787ec9959e566d3b587a796dff07673324da5` and Mooncake `0.3.12.post1`.
This source checkout requires vLLM `0.35.0`; use the matching runtime from the
[installation guide](../getting_started/installation/README.md). Revalidate the
metadata and worker lookup integration when upgrading vLLM. CPU regression tests
and native host-memory Store tests do not validate GPU transfers or the complete
serving pipeline.

### Configuration

Use a Qwen3-Omni V2 deployment with CUDA and an unquantized
Thinker at TP=1: `qwen3_omni_moe.yaml` for turn serving or
`qwen3_omni_duplex.yaml` for duplex sessions. Both use the default V2 runner.
Runtime quantization is rejected
to prevent incompatible effective models from sharing cached KV and hidden
states. Keep the deployment's normal async-chunk handoff and downstream stage
settings. Set this on the Thinker stage, with `enable_prefix_caching: false`
for duplex sessions:

```yaml
stages:
  - stage_id: 0
    enable_prefix_caching: true
    env:
      VLLM_KV_CACHE_LAYOUT: BLNHC
    omni_kv_config:
      kv_store_config:
        mooncake_config:
          config_file: /path/to/mooncake-store.json
          namespace: qwen3-omni-turn-v1
          model_revision: 26291f793822fb6be9555850f06dfe95f2d7e695
          max_hs_bytes: 268435456
          max_pending_transfers: 16
          load_timeout_seconds: 30.0
```

The Thinker-only `BLNHC` setting uses a block-first physical KV layout, reducing
the number of destination segments per restored object. Keep this override on
the Thinker stage; the deployment's downstream layouts are independent. A layout
change starts a distinct cache population. Benchmark on the target hardware
and workload; external restores still copy KV and validate HS, while full local
hits bypass those operations.

Keep the multimodal processor cache enabled (vLLM's default,
`mm_processor_cache_gb: 4`); startup rejects `mm_processor_cache_gb: 0` when
local prefix caching is also off. With both disabled, vLLM names audio and images by a
per-process counter instead of their content. The names repeat after a
restart, so stored prefixes could be matched to different media.

`config_file` selects the upstream Mooncake Store JSON connection configuration.
Use a reachable Mooncake master and install the Mooncake package matching the
selected vLLM/CUDA environment. `namespace` separates cache populations;
`model_revision` must identify the exact checkpoint actually loaded, including
when loading a local directory. The load path and transformers version are not
part of the cache identity, so replicas that load the same revision from
different directories share entries when their model and cache configurations
match. The resolved physical KV layout is part of the identity: `LBHNC` and
`LBNHC` deployments cannot reuse each other's raw KV bytes. Startup requires a
resolved physical KV layout.
Entries written before layout was included in the identity become cold misses
after upgrading. Change the namespace for an incompatible cache deployment. Never reuse a
checkpoint identifier for different weights.

`max_hs_bytes` bounds temporary HS data, independently of Mooncake's configured
store capacity. `max_pending_transfers` bounds queued HS reads and, separately,
queued HS writes. Reads and writes also use separate worker threads, so a write
waiting for its KV object cannot delay a load. Each of the two HS readers adds
at most one I/O prefetch worker, only when its prefix spans more than one batch,
and at most two validation/decode workers, only when a batch holds more than
one block: at most two I/O and four decode workers across both readers. A
single-batch read or single-block batch runs on the reader itself. At most one
HS batch is read ahead. Each read drains its pools before its reservation is
released; its output and lookahead buffers remain within that reservation. KV reads use a
96 MiB whole-object batch target on the native receivers' Store service. `load_timeout_seconds` bounds
each prefix lookup and each HS load, and sets the KV-readiness polling budget
after HS writes finish. It does not bound the duration of blocking Store calls.
Lookups run asynchronously; one that
exceeds the deadline is treated as a miss, and later requests skip lookup until
the stalled reply returns. Account for GPU KV, the local CPU hidden-state
pool, temporary worker buffers, and Mooncake KV/HS/metadata storage separately.
The local pool scales with the number of GPU blocks; `max_hs_bytes` does not
bound it. Full local hits bypass external lookup and restoration. Mixed hits
load only the suffix beyond the local block boundary, and promote its captures
into the local pool before those KV blocks can serve another local hit.
The output tensors handed to Talker are accounted separately from transfer
staging. A timed-out or cancelled HS read can drain in the background,
retaining its staging reservation until it finishes. Native KV copies must
finish before their destination GPU blocks can be recycled, and the HS
deadline cannot interrupt them. A cancelled request's blocks are released as
soon as its native copy finishes, without waiting for its HS read.

The configuration bridge selects `OmniMooncakeStoreConnector` through vLLM's
connector extension mechanism and explicitly sets
`kv_load_failure_policy="recompute"`. Upstream's default is `"fail"`, which
terminates the request; it does not provide recomputation. Selecting Mooncake
together with LMCache, a separate `kv_transfer_config`, or a
producer-only/consumer-only role is rejected. Keep Talker prefix
caching disabled when comparing Thinker cache behavior.

Online connector reset is not supported: `reset_prefix_cache(reset_connector=True)`
returns `False`, and `POST /reset_prefix_cache?reset_external=true` reports
`"success": false`. The pinned
reset removes every object in the Store, including other namespaces, and does
not wait for HS writes. Entries written under earlier weights remain, so after
changing weights, restart with a new namespace or `model_revision`.

### Monitoring

The connector adds its operations to the native Mooncake telemetry, exported
as the `vllm:mooncake_store_operation_*` Prometheus families, labelled by
`operation` and `status`. Connector records accumulate across throttled
scheduler steps and are exported at the next statistics emission.

- `joint_load`: one record per load attempt. `ok` restored its blocks (keys);
  `hs_error`, `kv_error`, `timeout`, `rejected`, and `promotion_error` leave
  those blocks to recompute (failed keys). Restored tokens are keys times the
  block size.
- `prefix_tokens`: token counts in `num_keys`, with statuses `local`,
  `external`, and `recomputed`. External tokens count only after a successful
  load reaches an output step; a failed load contributes recomputed tokens
  when its retry runs.
- `joint_lookup` and `lookup_wait`: lookups, the blocks found without usable
  HS, and how long requests waited; a `timeout` or `skipped` wait was a miss
  without the cache.
- `hs_get`, `hs_put`, and `hs_commit`: HS reads, writes, and completion
  records. `hs_put` with status `skipped` means the save queue or staging
  budget was full, or an earlier save of the same request failed; `hs_commit`
  failed keys are blocks left unpublished.
- Native `load_get`, `save_put`, `lookup_exists`, and `save_exists` cover KV.

vLLM's `vllm:external_prefix_cache_hits` counts lookup hits when requests are
admitted, including loads that later fail, so it can exceed the restored
tokens that `joint_load` reports. The
[design document](../design/feature/mooncake_kv_hs_cache.md#telemetry) lists
every field.

### Correctness contract

- A lookup identifies a candidate prefix; it is not proof that loading worked.
  Both KV and HS must finish loading and validate before Thinker resumes.
- Restored prompt rows are combined with fresh rows in token order before
  Talker input construction. Each request attempt consumes the restored prefix
  once, so subsequent output chunks cannot prepend it again.
- A failed load clears incomplete restored state and bypasses external lookup
  for that request's recovery. Other requests still use the cache normally.
- Cache writes include only complete prompt blocks. Failed or skipped writes
  must not change the current response or publish an incomplete reusable entry.
- Cancellation and preemption invalidate the load attempt. GPU blocks are
  released once the native KV copy finishes; CPU buffers stay reserved while
  an HS read still accesses them. A late completion must never publish output
  for a cancelled attempt.

### Validation

Validation must cover first writes, confirmed full/partial hits, block-boundary
and chunked-prefill cases, corrupted/missing objects, failure recovery, and
request cleanup. Confirm the restored row positions and resulting Talker inputs
as well as text/audio output; matching text alone cannot validate HS restoration.

The vLLM `0.35.0` scheduler passes a request list to the save hook. The CPU
regression below exercises the real `build_connector_meta()` entry point with
both a local hit and an external hit. It checks that only the newly computed
complete blocks are scheduled for saving, including a case with no new block:

```bash
python -m pytest tests/distributed/test_mooncake_connector.py \
  -k test_build_connector_meta_saves_only_new_blocks_after_mixed_hit \
  -v --run-level core_model
```

With a running Mooncake master, separately check native Store publication and
read validation:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake-store.json \
  python -m pytest tests/distributed/test_mooncake_hs_store.py \
    -v --run-level core_model
```

These native tests use host-memory KV sentinels. They do not transfer model KV
on a GPU. Both native Store and GPU acceptance tests skip when
`MOONCAKE_CONFIG_PATH` is unset; a skipped run supplies no acceptance evidence.

The opt-in full-pipeline acceptance tests require two H100-class GPUs and a
running Store. `tests/engine/test_mooncake_duplex_consistency_qwen3.py` runs
scripted duplex sessions, including a cancelled reply, an injected HS read
failure, a history window shift, and changed audio, against a cache-off
server; see the design document for its assertions.

The turn test, `tests/engine/test_mooncake_turn_consistency_qwen3.py`, runs
two cache-off baselines before the cached arm, records
the actual restore count, and compares the prompt tensors before/after Talker
conversion, generated token IDs, and audio. It uses a fresh cache namespace
and includes chunked prefill, a complete hit, and a shared-prefix partial hit.
The test enables `VLLM_BATCH_INVARIANT=1` for exact comparisons across the
different prefill shapes produced by cache hits. All stages use greedy
sampling and serial request capacity, retaining the deployment's async
handoff and CUDA graphs:

```bash
MOONCAKE_CONFIG_PATH=/path/to/mooncake-store.json \
VLLM_BATCH_INVARIANT=1 \
  python -m pytest tests/engine/test_mooncake_turn_consistency_qwen3.py \
    -v --run-level advanced_model
```

Set `MOONCAKE_TEST_MODEL` to a local copy of the pinned Qwen checkpoint when
needed. Tensor and restore observations are retained in pytest's temporary
directory. The test requires exact baseline reproducibility; if that fails,
establish baseline-derived tolerances before evaluating cached results. The
test's file writes and save barriers are correctness instrumentation and must
not be used for performance measurements.

The same test file also compares local-only and combined caching with those
baselines, confirms the local/external token ranges, and covers mixed hits,
promotion followed by local reuse, failed mixed reads, and changed image/audio
content.

Record the Omni commit, vLLM and Mooncake versions, model revision, hardware,
deployment overrides, and actual test results together. After changing the
native scheduler or worker integration, rerun the native and full-pipeline
checks on that runtime. Earlier vLLM `0.33.0` results remain evidence for that
environment; the CPU save-hook regression alone does not establish GPU
correctness or performance on vLLM `0.35.0`.
