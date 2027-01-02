# Environment Variables

Environment variables are process-level configuration shared by the CLI,
deploy YAML, Python APIs, worker processes, and model integrations. They are
therefore documented under **User Guide → Configuration**, rather than under
CLI Reference.

This page describes the public vLLM-Omni environment-variable contract on the
`latest` documentation branch. Use the documentation for your installed
vLLM-Omni release when behavior differs.

!!! important "Public contract"
    Only names in [Public vLLM-Omni variables](#public-vllm-omni-variables) are
    public Omni configuration. A name found in source code is not automatically
    supported: model-specific, benchmark, platform, and internal variables have
    separate ownership and lifecycle rules.

## Naming and implementation boundary

New public variables owned by vLLM-Omni must use the `VLLM_OMNI_` prefix.
Existing public names with older prefixes remain supported for compatibility,
but they do not establish naming precedent for new settings. Inherited vLLM
and third-party names retain the prefix chosen by their owning project.

The source [environment-variable inventory](gh-file:vllm_omni/config/environment_variable_inventory.py)
records ownership, migration disposition, and redaction metadata. Unlike
`vllm.envs`, it is not an executable value resolver: existing consumers still
own parsing, defaults, precedence, and evaluation time. The public tables below
describe those live consumer contracts. Stable model or stage behavior should
move to typed configuration, and request-varying behavior should move to a
request schema instead of adding another environment variable.

## Precedence and evaluation time

There is no repository-wide rule that makes environment variables override (or
lose to) every CLI, YAML, or request option. The tables below state precedence
for each public setting. In general:

- request fields should control behavior that can vary per request;
- typed deploy or stage configuration should control stable model and stage
  behavior;
- environment variables are appropriate for process launch, platform
  integration, emergency diagnostics, and compatibility fallbacks.

An environment variable can be read while a module is imported, when server or
model configuration is constructed, when a worker is spawned, or whenever a
property is accessed. Set import- and startup-time variables before invoking
`vllm serve` or importing vLLM-Omni. Changing the parent shell after workers
start does not update existing worker environments.

The lifecycle labels used below are:

- **Stable** — reviewed public configuration; changes require compatibility
  consideration.
- **Experimental** — public for evaluation, but its contract may still evolve.
- **Diagnostic** — supported for investigation or temporary mitigation, not as
  a normal tuning interface.
- **Deprecated** — compatibility alias; migrate to the named replacement.

## Public vLLM-Omni variables

### Diffusion backend and cache selection

| Name | Type and default | Applies to and read time | Precedence and invalid values | Lifecycle |
| --- | --- | --- | --- | --- |
| `DIFFUSION_ATTENTION_BACKEND` | Backend name or `auto`; default `auto` (platform selection) | Diffusion stages; read when `OmniDiffusionConfig` is constructed | `diffusion_attention_config.default` wins. An unknown backend fails during backend resolution. | Stable fallback |
| `DIFFUSION_ATTENTION_QUANT` | `<dtype_qk>:<dtype_vo>[:<q_block_size>:<k_block_size>]`; default unset | Diffusion stages; read when `OmniDiffusionConfig` is constructed | Used only when `DIFFUSION_ATTENTION_BACKEND` sets a non-`auto` backend and no explicit attention default exists. Quantization support varies by backend. Malformed fields raise `ValueError`. | Stable fallback |
| `DIFFUSION_CACHE_BACKEND` | `none`, `cache_dit`, `tea_cache`, `mag_cache`, `step_cache`, `stepcache`, or `step_cache_dit`; default `none` | Diffusion runner startup | Explicit `cache_backend` in config wins. Otherwise this name wins over the deprecated alias. Unsupported values raise `ValueError` during runner setup. | Stable fallback |
| `DIFFUSION_CACHE_ADAPTER` | Same values as `DIFFUSION_CACHE_BACKEND`; default `none` | Diffusion runner startup | Used only when neither explicit `cache_backend` nor `DIFFUSION_CACHE_BACKEND` is set. Unsupported values raise `ValueError`. | Deprecated; use `DIFFUSION_CACHE_BACKEND` |
| `OMNI_DIFFUSION_PROMPT_EMBED_CACHE` | Boolean: `1`, `true`, `yes`, `on`, `0`, `false`, `no`, or `off`; default disabled | Each diffusion runner; resolved during model setup | A recognized environment value overrides the explicit enable setting. An unrecognized value is ignored. | Experimental |
| `OMNI_DIFFUSION_PROMPT_EMBED_CACHE_SIZE` | Positive integer; default `32` entries | Each diffusion runner; resolved during model setup | A valid environment value overrides the explicit cache size. A non-integer logs a warning; a non-positive value is ignored. | Experimental |
| `OMNI_DIFFUSION_SESSION_STATE_MANAGER` | Boolean with the same accepted spellings as the prompt cache; default disabled | Experimental diffusion session manager; model setup | A recognized environment value overrides the explicit enable setting. An unrecognized value is ignored. | Experimental |
| `OMNI_DIFFUSION_SESSION_STATE_MANAGER_MAX_SESSIONS` | Positive integer; default `64` | Experimental diffusion session manager; model setup | A valid environment value overrides the explicit maximum. A non-integer logs a warning; a non-positive value is ignored. | Experimental |
| `VLLM_OMNI_AR_DIFFUSION_KV_GATHER` | `1` enables; default `0` (off) | AR-diffusion KV manager at allocation and attention at dispatch; set before worker startup | Only the exact value `1` enables contiguous KV gathering. History staging additionally requires `ARDiffusionKVConfig.reuse_history_staging`. | Experimental |
| `VLLM_OMNI_RING_CE_TRANSPORT` | `1` enables; default `0` (off) | Ring attention (`ring_degree > 1`) on CUDA; read on every ring attention call in the worker, so set it before worker startup | Only the exact value `1` enables the copy-engine K/V transport, which writes each ring step's K/V into the next rank's symmetric-memory buffer instead of using NCCL send/recv. Where it cannot run (multi-node, no P2P, ROCm, `torch.compile` tracing, CUDA graph capture, or a non-CUDA symmetric-memory backend), it logs a warning and keeps NCCL. If the ranks agree that CE setup failed, that device and group stay on NCCL until the group is recreated. Only the flash-attention ring uses it: on Blackwell, where the default `CUDNN_ATTN` backend makes ring SP run the SDPA ring, select `DIFFUSION_ATTENTION_BACKEND=FLASH_ATTN` (with `vllm-omni[fa4]`). Output is bit-identical. An execution error after CE selection terminates the worker; the replica must be restarted before serving more requests. It holds a persistent buffer of four rank-local K/V blocks per ring group (`4 x B x S_local x H x D` elements; about 387 MB per GPU for Wan2.2 720p bf16 at ring degree 8, about 1.55 GB at ring degree 2). | Experimental performance control |

Backend names for `DIFFUSION_ATTENTION_BACKEND` are the members of
`DiffusionAttentionBackendEnum`, such as `FLASH_ATTN`, `TORCH_SDPA`,
`SAGE_ATTN`, `FLASHINFER_ATTN`, and `TRTLLM_ATTN`. Platform support still
depends on the installed kernels and model path.

For `DIFFUSION_ATTENTION_QUANT`, the dtype fields accept `float16`,
`bfloat16`, `int8`, or `fp8_e4m3`; the selected backend may support only a
subset. For example, `DIFFUSION_ATTENTION_BACKEND=TRTLLM_ATTN` with
`DIFFUSION_ATTENTION_QUANT=int8:bfloat16:1:16` selects INT8 Q/K SageAttention.
Explicit `diffusion_attention_config.default` takes precedence over both
environment variables.

### Serving and runtime

| Name | Type and default | Applies to and read time | Precedence and invalid values | Lifecycle |
| --- | --- | --- | --- | --- |
| `SPEAKER_SAMPLES_DIR` | Filesystem path; default `~/.cache/vllm-omni/speakers` | Speech server; read when speaker storage initializes | Environment-only setting. The directory is created; filesystem errors propagate. | Stable |
| `SPEAKER_MAX_UPLOADED` | Integer; default `1000` | Speech server; read when speaker storage initializes | Environment-only setting. A non-integer logs a warning and uses `1000`; range is not otherwise validated. | Stable |
| `VLLM_OMNI_ABORT_TIMEOUT` | Float seconds; default `2` | Engine abort wait for Videos DELETE and `generate()` cancel/error cleanup; read when `async_omni` imports | Environment-only setting. A non-float raises `ValueError` during import. | Experimental |
| `VLLM_OMNI_API_SERVER_TORCH_THREADS` | Non-negative integer; default `4`; `0` disables the cap | Process-wide Torch intra-op pool; read at API worker startup, including inline diffusion stages | Caps the existing count without increasing a lower count (e.g. from `OMP_NUM_THREADS`). Set a higher cap for CPU-heavy preprocessing or postprocessing; `0` preserves the existing count. A non-integer or negative value raises `ValueError` at startup. Separate stage processes are unaffected. | Stable operational control |
| `VLLM_OMNI_AR_SLEEP_DISCARD_WEIGHTS` | `1` enables; default `0` (off) | `AsyncOmni.sleep(level=2)` on AR stages; read on each sleep call | Only the exact value `1` lets AR stages wake after a level-2 sleep. The weights are discarded, not offloaded to host memory, so the caller must rewrite every parameter (an RL full-weight sync) before generating. Buffers and other non-parameter tensors are restored on wake. Diffusion stages still raise on wake after level 2. | Experimental |
| `VLLM_OMNI_ASYNC_OUTPUT_TIMEOUT` | Float seconds; default `600` | Diffusion engine async-output wait in `step_streaming`; resolved per call on the request path, not at import | Environment-only setting. A non-float or `<=0` value warns once and uses the default. | Experimental |
| `VLLM_OMNI_CODE2WAV_WATCHDOG_TIMEOUT_S` | Positive finite seconds; unset or `<=0` disables | MiniCPM-o 4.5 Code2Wav stage; read when each Code2Wav model instance initializes | Reports the current phase, bounded request details, and the blocked owner-thread Python stack once per operation without interrupting it. Invalid or non-finite values raise `ValueError` at model startup. | Diagnostic |
| `VLLM_OMNI_COSMOS3_MULTIVIEW_BACKEND` | `maskless` or `triton`; default: `maskless` with vLLM-bundled FA4/FA3/FA2, `triton` without FlashAttention | Cosmos3-Nano-Transfer-Auto pipeline at load time | Pins the multiview attention kernel strategy; both implement the same visibility rules. Unknown values, including the removed `fa4` strategy, fail at load. | Experimental |
| `VLLM_OMNI_DIFFUSION_REUSE_PINNED_D2H` | `1` enables; default `0` (off) | Diffusion worker async D2H staging in `vllm_omni/diffusion/ipc.py`; read on each non-CPU D2H transfer | Only the exact value `1` enables reusing a single thread-local pinned host staging buffer (capped at `256 MiB`) across consecutive D2H transfers instead of allocating and freeing a fresh pinned buffer per output. Payloads above `256 MiB` bypass the cache; pinned allocation OOM releases any cached buffer on the calling thread and falls back to pageable memory. Callers can reclaim the calling thread's buffer early via `release_pinned_d2h_buffer()`, which the diffusion async output thread invokes automatically on exit. | Experimental performance control |
| `VLLM_OMNI_DISABLE_VAE_NPU_GRAPH` | `0`/`1`-style truthy string; default `0` (graph on) | VoxCPM2 AudioVAE NPUGraph runner on NPU; read lazily at the first VAE decode per model instance | Truthy spellings (`1`/`true`/`yes`/`on`, case-insensitive, surrounding whitespace ignored) disable the AudioVAE NPUGraph so VAE decode runs eager. After a failed graph capture the runner refuses further in-process replay, so the intended use is: disable with this switch and **restart the stage process** — an in-process re-enable is not possible once a capture has failed. Anything other than a truthy spelling leaves the graph on. | Operational escape hatch |
| `VLLM_OMNI_DISABLE_VOXCPM2_NPU_PATCH` | `0`/`1`-style truthy string; default `0` (patch on) | VoxCPM2 LocDiT NPUGraph patch installation and per-model setup | Read at talker construction and at each per-model graph setup. Truthy spellings (`1`/`true`/`yes`/`on`, case-insensitive, surrounding whitespace ignored) disable the NPU patch so the LocDiT estimator runs eager; anything else leaves the patch on. Intended as the post-capture-failure escape hatch: a failed capture makes the runner refuse further in-process replay, so disable and restart the stage process. | Operational escape hatch |
| `VLLM_OMNI_ENABLE_RUN_ENDPOINT` | `1` to enable; default off | Read when the server initializes its endpoints | Indicates that `POST /v1/run` should be enabled for independent stage execution; this should only be used by trusted callers. | Experimental |
| `VLLM_OMNI_FASTH3_ASCEND_BSA_BACKEND` | `cann` (default), `eagle` | Set before startup | Selects the MindIE SD fine attention backend for BF16 and FP16. Mix always uses EagleQBSA. | Experimental |
| `VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT` | Unset (default), `vsa`, `bsa`, `dense` | Set before startup | Selects the MindIE SD mode for FastH3 video attention with `FASTVIDEO_VSA` on Ascend. Unset uses the existing NPU dispatch. | Experimental |
| `VLLM_OMNI_FASTH3_ASCEND_PRECISION` | `mix` (default), `bf16`, `fp16` | Set before startup | Selects the fine attention precision for explicit FastH3 Ascend modes. | Experimental |
| `VLLM_OMNI_FASTH3_ASCEND_SPARSITY` | Float in `[0, 1)` | Set before startup | Required for BSA. VSA defaults to checkpoint sparsity. Leave unset for dense or default dispatch. | Experimental |
| `VLLM_OMNI_EVENT_DRIVEN_ORCH` | Defaults to on; `0`, `false`, `no` or `off` selects the legacy poll loop | Orchestrator stage-output loop; resolved at `Orchestrator` construction | Unset selects event-driven orchestration for every pipeline. Values are stripped and case-normalized; `1`, `true`, `yes` or `on` keep it enabled and any other value selects the legacy poll loop. The serving-side final-output loop always wakes on orchestrator output, independent of this setting. Set before server startup. | Experimental |
| `VLLM_OMNI_IDLE_SLEEP_CONTROL_TIMEOUT_S` | Finite positive float seconds; default `120` | Automatic idle sleep/wake control operations; validated when idle sleep is enabled and read for each transition and its control RPCs | Environment-only setting, independent of `--idle-sleep-timeout`. Non-float, non-finite, zero, or negative values raise `ValueError`. | Experimental |
| `VLLM_OMNI_INPUT_WAIT_TIMEOUT_S` | Float seconds; default `600`; `<=0` disables | Full-payload input coordinator, not async-chunk transfer; read when the scheduler module imports in each worker | Environment-only setting. A non-float logs a warning and uses `600`. | Stable operational control |
| `VLLM_OMNI_MOE_PREFILL_WARMUP` | Defaults to on; `0`, `false`, `no` or `off` disables | AR stages with fused-MoE layers (CUDA/Triton); read in each worker during startup warmup | Environment-only. Unset or any other value keeps it on; values are stripped and case-normalized. When on, startup runs one dummy forward per fused-MoE tuning batch size and its odd `+1` neighbour, for sizes above the largest CUDA graph capture size up to `max_num_batched_tokens`, so `fused_moe_kernel` configs do not JIT-compile during the first requests. This adds startup time (tens of seconds on a cold cache for Qwen3-Omni). | Experimental performance control |
| `VLLM_OMNI_ORCH_MONITOR_PATH` | Filesystem path; default `<current-working-directory>/vllm_omni_orch_monitor_<timestamp>.json` | Orchestrator monitor enabled by `--enable-orch-monitor`; read when the monitor is created | Environment-only path override. Parent directories are created; write errors are logged. | Diagnostic |
| `VLLM_OMNI_NPU_DLO_PARALLEL_COPY` | `1` enables, default off | Ascend rank-local mmap, set before worker startup | Copy large contiguous CPU BF16 views in parallel. See [host staging](../user_guide/diffusion/offloader/distributed_layerwise_offload.md#ascend-host-staging). | Experimental performance control |
| `VLLM_OMNI_NPU_DLO_PIN_STAGING` | `1` enables, default off | Ascend rank-local mmap, read at slot allocation | Request pinned staging slots up to 8 GiB per pair. See [host staging](../user_guide/diffusion/offloader/distributed_layerwise_offload.md#ascend-host-staging). | Experimental performance control |
| `VLLM_OMNI_PACKED_QKV` | `1` enables; default `0` (off) | Diffusion Ulysses attention on any platform; read at strategy construction, before serving | Combines eligible strict Q/K/V exchanges into one collective using the process-group backend. Every Ulysses rank must use the same value. Other values disable it; unsupported layouts use the existing path. See [packed QKV exchanges](../design/feature/sequence_parallel.md#packed-qkv-exchanges) for eligibility and benchmarking guidance. | Experimental performance control |
| `VLLM_OMNI_ROCM_FUSED_QKV_PACK` | `1` enables; default `0` (off) | Packed-QKV staging on ROCm; read at each exchange, set before worker startup | Requires `VLLM_OMNI_PACKED_QKV=1`. Every Ulysses rank must use the same settings. Replaces the input/output staging copies with one Triton pack and one unpack; unsupported inputs or missing Triton retain portable packed staging. Other values disable it. See [fused ROCm staging](../design/feature/sequence_parallel.md#fused-rocm-staging-experimental). | Experimental performance control |
| `VLLM_OMNI_SPEAKER_REGISTRATION_POLICY` | `overwrite` or `immutable`; default `overwrite` | Speech server; read when speaker storage initializes | Environment-only setting. `immutable` rejects re-registering an existing uploaded voice name until it is deleted; any other value raises `ValueError` at startup. | Experimental |
| `VLLM_OMNI_SPEECH_CFG_VALUE` | Positive float; default = `voxcpm2_runtime_config.cfg_value` (dataclass default `2.0`) | VoxCPM2 CFM guidance strength; talker construction | Environment value overrides the deploy-yaml `cfg_value`; unset or empty falls back to it. Non-numeric values raise `ValueError` naming the variable; non-finite / ≤ 0 values raise `ValueError` naming the source (env or yaml). Tune upward for singing/run-away generations (OpenBMB/VoxCPM#136, #216); 3.5+ flattens prosody. | Deployment tuning knob |
| `VLLM_OMNI_SPEECH_EDGE_PAD` | `0`/`1`-style truthy string; default `1` (shaping on) | VoxCPM2 edge digit-run prosody shaping; request text frontend | Read per request in the TTS text path. Falsy spellings (`0`/`false`/`no`/`off`, case-insensitive, surrounding whitespace ignored) disable the shaping (the text passes through untouched); anything else keeps it on (comma lead-in for edge digit-runs, sentence-final stop for trailing runs, lone-zero sentinel) — the same truthy/falsy convention as the NPU patch switches. | Behavioral switch, default on |
| `VLLM_OMNI_SPEECH_INITIAL_BURST` | Integer; default `1` (off) | Streaming speech emission; resolved per request in `_generate_audio_chunks` | `N>=2` holds the first `N-1` audio chunks and emits them together with chunk N, so the client's playback clock starts with `N` chunks of reserve and absorbs the per-arrival prefill-tail block; a stream shorter than `N` flushes everything at end-of-stream. `1` or less disables the buffer. Values are clamped to a floor of 1; a malformed value (non-numeric or empty) warns and degrades to `1` instead of failing the stream. TTFP is recorded when a chunk is produced, before the hold, so the metric keeps measuring generation-side latency regardless of the buffer. Sizing guidance: start at `1` (off) and watch the server-side delivery metrics (`vllm_omni:audio_underrun_s` / `vllm_omni:audio_continuity_ok_total`, docs/usage/metrics.md) on real traffic — a positive underrun is a playback deficit, not by itself a diagnosis; a reserve helps only when the gaps are intermittent. When they appear, try `2` or `3` while measuring both the client's time to first audio and continuity — the reserve delays delivery without moving the server-side TTFP metric, so that metric alone misses the startup cost — and a three-arm A/B covered `1`/`2`/`3` on one deployment, but the setting that holds is the one measured on yours; the startup reserve is the sum of the buffered chunks' audio durations — equal to `N × chunk duration` only when the first `N` chunks are equal-sized (the buffer counts chunks without normalizing their lengths), and a stream shorter than `N` flushes fewer than `N` — so the chunk counts, not wall-clock figures, are the portable quantity. Sustained overload needs concurrency control, not a bigger reserve. | Experimental |
| `VLLM_OMNI_SPEECH_TEXT_NORMALIZE` | `0`/`1`-style truthy string; default `1` (TN on) | VoxCPM2 digit/symbol text normalization (TextNormalizer); request text frontend | Read per request in the TTS text path. Falsy spellings (`0`/`false`/`no`/`off`, case-insensitive) skip numeric normalization; anything else keeps it on when the optional `TextNormalizer` dependency imports (an unavailable normalizer degrades to the TN-off path for both values; the lone-zero sentinel handling is independent of this switch). | Behavioral switch, default on |
| `VLLM_OMNI_VIDEO_SYNC_TIMEOUT` | Float seconds; default `600` | Synchronous Videos API; read when the API server module imports | Environment-only setting. A non-float raises `ValueError` during import. | Experimental |
| `VLLM_OMNI_VOXCPM2_LOC_DIT_MAX_GRAPHS` | Integer; default `8` | VoxCPM2 LocDiT NPUGraph cache size (per estimator instance) | Read at each per-model graph setup. Clamped to a floor of 1; `0`/negative clamp to 1. Non-integer warns and falls back to `8`. Values above the CANN-validated limit `8` are honored with a warning (traceability for later capture failures). | Tunable; validated limit 8 |
| `VLLM_VIDEO_ASYNC_CHUNK` | `on` or `off`; default `on` | Streaming video output; read on attribute access | Environment-only setting. Values are trimmed and case-normalized; an invalid value warns once and uses `on`. | Experimental |
| `VLLM_VIDEO_AUDIO_DELTA_MODE` | `fast` or `slow`; default `fast` | Streaming video audio deltas; read on attribute access | Environment-only setting. Values are trimmed and case-normalized; an invalid value warns once and uses `fast`. | Experimental |

### NIXL stage transfer

| Name | Type and default | Applies to and read time | Precedence and invalid values | Lifecycle |
| --- | --- | --- | --- | --- |
| `VLLM_OMNI_NIXL_LEASE_S` | Float seconds; default `3600` | Unclaimed producer payload expiry; connector construction | Nonempty environment value overrides `lease_seconds`; empty falls back to config/default. Invalid floats raise `ValueError`. Claimed READ allocations never expire by time. | Experimental |
| `VLLM_OMNI_NIXL_XFER_TIMEOUT_S` | Float seconds; default `300` | Receiver READ wait; connector construction | Nonempty environment value overrides `transfer_timeout_s`; empty falls back to config/default. Invalid floats raise `ValueError`. Timeout does not cancel DMA or release active allocations. | Experimental |

### Server storage

Storage names use Pydantic's nested-settings delimiter (`__`). They are read
when `ServerSettings` is initialized, normally during server import/startup.
Invalid integer values raise a Pydantic validation error.

| Name | Type and default | Meaning | Lifecycle |
| --- | --- | --- | --- |
| `VLLM_OMNI_SERVER_STORAGE__PATH` | Path; default `/tmp/storage` | Directory for completed server files. | Stable |
| `VLLM_OMNI_SERVER_STORAGE__FILE_CONCURRENCY` | Integer; default `4` | Maximum concurrent file operations. No additional range validation is currently applied. | Stable |
| `VLLM_OMNI_SERVER_STORAGE__FILE_TTL` | Integer seconds or unset; default unset | Optional lifetime for locally stored files. | Stable |
| `VLLM_OMNI_SERVER_STORAGE__TTL_SWEEP_INTERVAL` | Integer seconds or unset | Sweep frequency. If file TTL is set and this is unset, the effective default is `300`. | Stable |
| `VLLM_OMNI_STORAGE_PATH` | Path | Deprecated alias for `VLLM_OMNI_SERVER_STORAGE__PATH`. The new name wins when both are set. | Deprecated |
| `VLLM_OMNI_STORAGE_MAX_CONCURRENCY` | Integer | Deprecated alias for `VLLM_OMNI_SERVER_STORAGE__FILE_CONCURRENCY`. The new name wins when both are set. | Deprecated |

The deprecated aliases emit `DeprecationWarning`. They do not affect file TTL
settings.

### Quantization diagnostics and performance

| Name | Type and default | Applies to and read time | Precedence and invalid values | Lifecycle |
| --- | --- | --- | --- | --- |
| `VLLM_OMNI_EVICT_SHARD_CACHE` | Boolean: `1` or `true` (case-insensitive); default false | `DiffusersPipelineLoader` safetensors loading on POSIX platforms when `safetensors_load_strategy` is unset or `"lazy"`; read when constructing the weight iterator | Environment-only. Forces serial shard loading (disabling multi-threaded safetensors loading) and issues a best-effort advisory OS page-cache release (`POSIX_FADV_DONTNEED`) after closing each shard; trades longer serial load time for lower peak OS file page cache and does not free live CPU tensor allocations. No-op when `os.posix_fadvise` is unavailable or when an explicit strategy other than `"lazy"` (e.g., `"eager"`, `"prefetch"`, `"torchao"`) is configured. | Experimental performance control |
| `VLLM_OMNI_FUSED_QK_NORM_ROPE_MIN_TOKENS` | Non-negative integer; unset or empty means each consumer's own default (Boogu-Image: `2048`; MammothModa2: `0`; Qwen-Image: `2048`; Z-Image: `0`) | Token gate of the shared `fused_qk_norm_rope` op: a rotary table is packed for the fused kernel only when it spans at least this many positions (`B*S` per stream; for Qwen-Image's joint text/image launch the combined `B*(S_txt+S_img)`); read at forward time | Environment-only. `0` = always fuse; a very large value disables the fused path. Any other value raises `ValueError` on the first forward. The crossover is host-dependent; re-benchmark before overriding. | Experimental performance control |
| `VLLM_OMNI_ROCM_NATIVE_DIFFUSION_OPS` | Boolean: `1` or `true` (case-insensitive); default false | ROCm only: the shared diffusion `RMSNorm` and `SiluAndMul` run in PyTorch instead of vLLM's precompiled kernels; read at each forward | Environment-only. Any other value means false. Set it only when the installed vLLM lacks kernels for the GPU arch (`hipErrorInvalidImage`); it applies to every diffusion model in the process. | Compatibility escape hatch |
| `VLLM_OMNI_SKIP_NVFP4_NAN_CLAMP` | Boolean truthy spellings: `1`, `true`, `yes`, `on`; default false | ModelOpt NVFP4 compatibility patch; read when `vllm_omni.patch` imports | Environment-only escape hatch. Any other value means false. Set only to diagnose the upstream NaN-scale issue. | Diagnostic and temporary |
| `VLLM_OMNI_USE_QUACK_FP8` | Boolean truthy spellings: `1`, `true`, `yes`, `on`; unset means hardware auto-detection | FP8 scaled matrix multiplication; evaluated when quack capability is selected | A set value overrides auto-detection. Any non-truthy value forces quack off. If quack cannot load, vLLM-Omni warns and falls back to FlashInfer. | Experimental performance control |

`QUACK_CACHE_DIR` is owned by the external quack library and is not an
Omni-owned variable, even though vLLM-Omni supplies a persistent default when
it is unset.

### Torch compilation

| Name | Type and default | Applies to and read time | Precedence and invalid values | Lifecycle |
| --- | --- | --- | --- | --- |
| `VLLM_OMNI_TORCH_DYNAMO_RECOMPILE_LIMIT` | Positive integer; unset preserves the current Torch setting | Process default for Torch Dynamo; read when `vllm_omni` is imported | Sets `torch._dynamo.config.recompile_limit` to the requested value. A non-positive or non-integer value raises `ValueError`. Later backend-specific overrides still take precedence. | Diagnostic |

Set this variable before launching Omni, for example:

```bash
export VLLM_OMNI_TORCH_DYNAMO_RECOMPILE_LIMIT=64
```

The setting applies across model families and platforms. vLLM compilation
contexts and backends can subsequently apply their own limits; this variable
does not replace those backend-specific policies.

## Per-stage environment

Deploy configurations can set arbitrary environment keys for one stage:

```yaml
stages:
  - stage_id: 0
    env:
      HCCL_IF_BASE_PORT: 23000
      MY_MODEL_CACHE: /mnt/model-cache
```

The legacy nested form under `runtime.env` is also accepted. vLLM-Omni converts
keys and values to strings, applies them while the stage engine or child process
is launched, logs keys but not values, and restores the parent process's prior
environment afterward. A child process inherits the scoped values. This keeps
sibling stages from permanently changing one another's parent environment.

This scoping has two consequences:

1. A setting read inside stage/model initialization can see the stage value.
2. A setting already cached by an import that occurred before stage launch
   cannot be changed retroactively with stage `env`.

Stage `env` is an escape hatch for process and third-party settings, not a
replacement for typed stage configuration. Do not put request-varying behavior
there. Secret values may reach child processes; logs and diagnostics must emit
their keys only.

## Inherited vLLM variables

vLLM-Omni also reads variables through its aligned vLLM dependency. Refer to
the [vLLM 0.34 environment-variable reference](https://github.com/vllm-project/vllm/blob/v0.34.0/docs/configuration/env_vars.md)
for their definitions. This includes vLLM launch, cache, logging, plugin, ROCm,
XPU, ModelScope, and FlashInfer workspace settings.

An inherited name does not become Omni-owned because Omni reads or forwards it.
Where behavior differs, the Omni-specific page should document only that
difference. For example, device-visibility values can be further narrowed by a
stage's `devices` setting.

## Platform, external, and secret variables

Hardware runtimes, distributed launchers, and third-party libraries retain
ownership of their variables. Common groups include:

- device visibility (`ASCEND_RT_VISIBLE_DEVICES`, `HIP_VISIBLE_DEVICES`, and
  `MUSA_VISIBLE_DEVICES`);
- distributed launch (`MASTER_ADDR`, `MASTER_PORT`, `RANK`, and `WORLD_SIZE`);
- Hugging Face cache and authentication (`HF_HOME`, `HF_TOKEN`, and related
  names);
- accelerator libraries such as NCCL, FlashInfer, MindIE, MORI, and quack.

Consult the owning project's documentation for accepted values and support.
The inventory marks `HF_TOKEN`, `HUGGINGFACE_HUB_TOKEN`, `OPENAI_API_KEY`,
`VLLM_API_KEY`, and `FDB_EXAMINER_API_KEY` for redaction. Never print their
values in environment collection, examples, bug reports, or logs.

## Model-specific variables

The inventory includes 121 variables read by a single model or pipeline family. They are
not listed as public usage options here because doing so would turn implementation
escape hatches into an accidental compatibility contract.

Every audited model-specific name has a migration disposition in the
[environment-variable inventory](gh-file:vllm_omni/config/environment_variable_inventory.py):

| Disposition | Count | Required outcome |
| --- | ---: | --- |
| Promote | 88 | Move a stable setting into typed stage or model configuration. |
| Request scope | 5 | Move request-varying behavior into a declared request-option schema. |
| External | 1 | Retain only when a supported third-party library owns the contract. |
| Internalize | 16 | Keep a debug or diagnostic switch out of public documentation and configuration. |
| Deprecate/remove | 11 | Remove a compatibility escape hatch that has no continuing contract. |

The disposition is a migration target, not a statement that the existing
environment switch is stable. Promote or request-scope work should land in
model-owner-reviewed follow-up changes with validation and model-page updates.
The family-sized migration packages and their ownership gate are tracked in
[#6232](https://github.com/vllm-project/vllm-omni/issues/6232).

## Environment collection and troubleshooting

Run the repository collector when preparing a bug report:

```bash
python collect_env.py
```

The environment section includes the safe public Omni allowlist, registered
vLLM variables, and selected platform prefixes. It omits names marked for
redaction and names containing common secret terms. Review the output before
sharing it. A key supplied through stage `env` is not collected merely because
it appears in deploy configuration; the same allowlist and prefix rules apply.

If a setting appears ineffective, first check its read time in the tables
above. Restart processes after changing import- or startup-time values, verify
that the variable reaches the intended worker, and check whether an explicit
typed configuration field takes precedence.

## Benchmark and internal variables

The reviewed inventory marks benchmark-specific variables as transitional while
benchmark configuration moves to CLI/request schemas in
[issue #5376](https://github.com/vllm-project/vllm-omni/issues/5376). They are not
part of the serving/runtime contract.

Internal process-coordination and debug variables are deliberately excluded
from this page. The CI scanner resolves string literals and module-level string
constants used by direct `os` access, local wrapper helpers, aliased `os`
imports, and environment membership checks. Server-storage names generated by
Pydantic settings are checked separately against their model fields.

Names assembled from cross-module metadata and arbitrary keys supplied through
stage `env` cannot be inferred reliably. Contributors must classify those names
explicitly. CI fails when a statically resolved name has no classification or
when a reviewed public name is absent from this page.
