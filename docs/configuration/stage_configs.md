# Pipeline and deploy configurations

In vLLM-Omni, a model's `PipelineConfig` defines its fixed stage topology, while a deploy configuration controls how those stages run.

!!! note
    Default deploy config YAMLs (for example, `vllm_omni/deploy/qwen2_5_omni.yaml`, `vllm_omni/deploy/qwen3_omni_moe.yaml`, and `vllm_omni/deploy/qwen3_tts.yaml`) are bundled and loaded automatically when `--deploy-config` is omitted. The resolved pipeline selects its default through `default_deploy_config_name`.

For diffusion sampling, explicit request fields override `--default-sampling-params`, which overrides deploy YAML defaults. CLI values are merged by stage ID, and `extra_args` is merged by key. Invalid CLI JSON fails startup; model-owned sampling constraints still apply.

## Pipeline configuration

`PipelineConfig` and its `StagePipelineConfig` entries are Python definitions
owned by the model implementation and registered in `OMNI_PIPELINES`. They
describe fixed model topology and are not accepted in deploy YAMLs.

Common `PipelineConfig` fields include:

| Field | Description |
| ------- | ------------- |
| `model_type` | Pipeline identifier used during model and config resolution. |
| `default_deploy_config_name` | Bundled deploy YAML loaded when the user does not pass `deploy_config`. |
| `duplex_plugin` | Dotted path of the model's `DuplexModelPlugin`. Set only for full-duplex models; it makes `vllm-omni serve` run the model through `DuplexOmni` (a server whose every surface runs on a duplex session) and the engine host a `DuplexOrchestrator` with the plugin loaded. |
| `model_arch` | Default Hugging Face architecture for the pipeline. |
| `hf_architectures` | Architecture names used to identify checkpoints whose `model_type` is shared. |
| `hf_config_predicate` | Optional predicate used to select between pipelines with otherwise identical HF metadata. |
| `diffusers_class_name` | Diffusers `_class_name` used to identify Diffusers-style repositories. |
| `stages` | Ordered tuple of fixed `StagePipelineConfig` definitions. |

Common `StagePipelineConfig` fields include:

| Field | Description |
| ------- | ------------- |
| `stage_id` | Stable stage identifier. |
| `model_stage` | Logical stage name used by runtime and strategy resolution. |
| `execution_type` | `LLM_AR`, `LLM_GENERATION`, or `DIFFUSION`. |
| `input_sources` | Upstream stage IDs that provide this stage's inputs. |
| `final_output` / `final_output_type` | Whether the stage produces a user-visible output and its modality. |
| `owns_tokenizer` | Whether this stage owns the pipeline tokenizer. |
| `model_arch`, `hf_config_name` | Stage-specific model architecture and nested HF config selector. |
| `scheduler_window_policy` | Optional dotted class path implementing `SchedulerWindowPolicy`. The scheduler creates one instance for this stage to handle window admission, appends and request lifecycle events. Defaults to `None`; the MiniCPM-o duplex Thinker stage supplies a policy. |
| `engine_output_type` | Canonical runtime output type: `text`, `image`, `audio`, `latent`, or `token_ids`. |
| `custom_process_input_func` | Processor applied to this stage's incoming payload. |
| `custom_process_next_stage_input_func` | Processor used for full-payload handoff to the next stage. |
| `async_chunk_process_next_stage_input_func` | Processor used for async chunk handoff. |
| `sampling_constraints` | Model-owned sampling constraints that deploy defaults cannot override. Scalar values replace deploy defaults; required `stop_token_ids` extend and deduplicate them. Values may be `LazyCfgValue` markers filled from the HF config at selection (see [below](#sourcing-pipeline-values-from-the-hf-config)). |

To add or change topology, define and register a new pipeline variant. Use
deploy YAML only for runtime placement, resource sizing, connectors, and other
deployment overrides.

### Sourcing pipeline values from the HF config

Pipeline definitions are static per model class, but some values vary per
*checkpoint* of the same architecture. The canonical example is the stop
token: Fish Speech S2 Pro stops on `151645` while Fish Omni (Drama 3) stops
on `248046`, and both values are declared by the checkpoint's top-level
`eos_token_id`. Wrap such a value in `LazyCfgValue` and it is filled in from
the model's HF config when the pipeline is resolved for a concrete model:

```python
from vllm_omni.config.stage_config import LazyCfgValue

sampling_constraints={
    "detokenize": False,
    "stop_token_ids": [LazyCfgValue("eos_token_id")],
},
```

Markers may appear anywhere a stage-config value does — inside
`sampling_constraints`, `extras`, or nested lists/tuples/dicts (values only,
never keys). Resolution rules:

- `path` is a dot-path evaluated against the root HF config: plain
  `"eos_token_id"` reads the top level; nested sub-configs work as
  `"text_config.eos_token_id"`.
- A marker inside a list resolves to its value; if the config declares a
  list (some checkpoints ship `eos_token_id: [a, b]`), it is spliced in one
  level, so both shapes produce a flat list.
- Resolution is loud by design: a missing attribute, a `null` value, or an
  unloadable HF config raises an error naming the pipeline, stage, field,
  and path — a checkpoint that changes or omits the field fails clearly
  instead of silently using a wrong value.
- `default=` opts a marker into an explicit fallback for genuinely optional
  fields; it is never implied.

The class-level pipeline definition is never mutated: each resolution
produces a finalized copy, so one registered definition serves many
checkpoints. Pipelines without markers are returned unchanged.

Use the mechanism that matches what actually varies:

| What varies | Mechanism |
| ------- | ------------- |
| A single value, per checkpoint (token IDs, sizes declared in config.json) | `LazyCfgValue` in the stage config |
| The stage topology (e.g. thinker-only vs thinker-talker) | `pipeline_cfg_resolver` callable selecting between registered pipelines |
| Which registered variant a checkpoint routes to (same `model_type` or architectures) | `hf_architectures` + `hf_config_predicate` |

When adding a model, do not hard-code a value the checkpoint's config
declares — read it with `LazyCfgValue`. If the value is not declared by the
config (tokenizer-resolved or internal control tokens), keep the literal and
say so in a comment, so the next reader knows it was a considered decision.

### Engine output types

`engine_output_type` is parsed when the LLM stage's output processor is built
during service initialization. Invalid values fail startup before requests
are accepted; engine replicas may already have been initialized at that point
and are cleaned up on failure.

Use the exact lowercase names listed above. Combinations such as `text+audio`
or `text,audio` remain supported, with every component canonical. Omitted or
`None` values retain the default behavior (`TEXT` in the output processor).
Empty strings, whitespace, case variants, and aliases are rejected.

For existing custom pipelines or direct callers, replace old aliases explicitly:

| Old value | Canonical value |
| ------- | ------- |
| `speech`, `wav`, `waveform` | `audio` |
| `images`, `pixel_values`, `pixels` | `image` |
| `latents` | `latent` |
| `tokens` | `text` for text output, or `token_ids` for discrete IDs |

`token_ids` is a separate type, not a `text` alias. It describes discrete
vocabulary or codebook indices, distinct from continuous latent representations.
Existing models using `latent` retain their historical payload contracts.
GLM-Image's AR stage keeps `engine_output_type="token_ids"`; generated IDs still
travel through `cumulative_token_ids`, and source-image IDs through
`ids.prior_image`.

Bare primary tensors and generic producer keys (`model_outputs` or `hidden`)
use the declared type as their default output key, including `token_ids`.
The normalizer does not inspect or convert their dtype. Distinct auxiliary
outputs must use explicit field names: `model_outputs` and `hidden` both map
to the same default key and must not represent two independent outputs.
GLM-Image disables auxiliary hidden output for its default GPU execution.
Some runner paths still attach it; that field is then named `token_ids` even
though it contains hidden states. The GLM-Image bridge ignores this auxiliary
field and reads generated IDs from `cumulative_token_ids` instead.

Token-ID tensors use the existing dimension-0 accumulation default, subject to
registered per-key overrides, and remain available after DELTA emissions.
This is separate from the existing accumulation of `cumulative_token_ids`.
`final_output_type` and Diffusion's `output_type` are separate settings and are
unchanged by these rules.

## Deploy configuration schema

The new deploy schema lives under `vllm_omni/deploy/` and is paired with a frozen `PipelineConfig` registered by the model's `pipeline.py`. Each deploy YAML has these top-level fields:

| Field | Type | Required | Default | Description |
| ------- | ------ | ---------- | --------- | ------------- |
| `base_config` | str (path) | optional | — | Overlay parent (relative or absolute). `stages:` / `platforms:` deep-merged by stage_id; other scalars overlay-wins. Intended for user-authored overlays; prod yamls stay flat. |
| `async_chunk` | bool | optional | `true` | Enable chunked streaming between stages. Pin to `false` if the pipeline runs end-to-end. |
| `session_mode` | str | optional | `"turn"` | Session behavior. For pipelines with a `duplex_plugin`, explicitly select `"duplex"` for the duplex engine or `"turn"` for the ordinary online serving stack. The shipped MiniCPM-o 4.5 default remains `"duplex"`. See [Full Duplex](../serving/full_duplex_api.md#enable-full-duplex). |
| `active_stream_window` | int | optional | `0` | Number of active downstream stream slots; `0` preserves all-stream cycling. |
| `duplex_session` | dict | optional | runtime defaults | Full-duplex session lifecycle, buffering, replay, and capacity limits. |
| `connectors` | dict | optional | `null` | Named connector specs (`{name, extra}`). Referenced by each stage's `input_connectors` / `output_connectors`. See [Connector schema](#connector-schema). |
| `edges` | list | optional | `null` | Explicit edge list for the KV transfer graph. Auto-derived from stage inputs if omitted. |
| `stages` | list | optional | `[]` | Per-stage runtime overrides matched by `stage_id`. Pipeline stages are still created from `PipelineConfig` when this list is empty. |
| `platforms` | dict | optional | `null` | Keyed by platform (`cuda`, `npu`, `rocm`, `xpu`, etc.). Each platform may provide `stages:` overrides, a `model_runner` selection, and named `connectors:` overrides deep-merged into the shared defaults. |
| `pipeline` | str | optional | `null` | Override the auto-detected pipeline registry key (used for structural variants like `qwen2_5_omni_thinker_only` / `qwen3_omni_moe_thinker_only`). |
| `trust_remote_code` | bool \| null | optional | `null` | **Pipeline-wide.** Trust HF remote code on model load; applies to every stage when specified. |
| `distributed_executor_backend` | str \| null | optional | `null` | **Pipeline-wide.** Distributed executor backend forwarded to vLLM (`"mp"`, `"ray"`, `"external_launcher"`). If omitted, vLLM auto-selects backend from runtime topology. |
| `dtype` | str \| null | optional | `null` | **Pipeline-wide.** Model dtype for every stage. |
| `quantization` | str \| null | optional | `null` | **Pipeline-wide.** Quantization method for every stage. |
| `enable_prefix_caching` | bool \| null | optional | `null` | **Pipeline-wide.** Prefix cache toggle applied to every stage when specified. |
| `enable_chunked_prefill` | bool \| null | optional | `null` | **Pipeline-wide.** Chunked prefill toggle applied to every stage. |
| `data_parallel_size` | int \| null | optional | `null` | **Pipeline-wide.** DP degree for every stage. |
| `pipeline_parallel_size` | int \| null | optional | `null` | **Pipeline-wide.** PP degree for every stage. |
| `custom_voice_dir` | str \| null | optional | `null` | **Pipeline-wide.** Directory containing custom voice profiles for supported TTS models. |
| `weight_transfer_config` | dict \| null | optional | `null` | **Pipeline-wide.** Weight transfer configuration for RL training. Enables dynamic model weight updates without engine restart. See [Weight Transfer](../user_guide/weight_transfer.md). |

### Duplex replica placement

The following fields belong under `duplex_session` and apply when
`session_mode: duplex`:

| Field | Type | Default | Description |
| --- | --- | --- | --- |
| `max_sessions` | int | `1` | Global session limit, including sessions being opened or closed. |
| `replica_policy` | `legacy` \| `least_sessions` | `legacy` | `legacy` preserves existing request routing and worker capacities. `least_sessions` reserves a replica group once when a session opens. |
| `max_sessions_per_replica` | int \| null | `null` | Required and at least `1` for `least_sessions`. Bounds reserved sessions and model-owned session resources on each replica of every stage. |
| `replica_groups` | list of stage-to-replica maps \| null | `null` | Omitted or `null` allows every combination of one replica per stage (a Cartesian product / SQL `CROSS JOIN`), selected lazily without expanding the product. Explicit maps restrict the allowed paths. Stage and replica IDs must be nonnegative integers. |

For example, a two-stage local pipeline with two replicas per stage can use:

```yaml
session_mode: duplex
duplex_session:
  max_sessions: 4
  replica_policy: least_sessions
  max_sessions_per_replica: 2
stages:
  - stage_id: 0
    num_replicas: 2
    devices: "0,1"
  - stage_id: 1
    num_replicas: 2
    devices: "2,3"
```

This example assumes one GPU per replica. Omitting `replica_groups` joins all
replicas across stages, yielding `{0: 0, 1: 0}`, `{0: 0, 1: 1}`, `{0: 1, 1: 0}`,
and `{0: 1, 1: 1}`. This also works with unequal counts: `[1, 3, 1]` yields the
three paths `{0: 0, 1: i, 2: 0}` for `i = 0, 1, 2`. Group IDs follow the
combination order, with the last stage's replica index changing fastest.
Specify groups explicitly to pair matching replica indexes or restrict paths.
Every explicit group must cover every pipeline stage, all
replica IDs must exist, every replica must belong to at least one group, and
duplicate groups are rejected. A replica shared by multiple groups has one
shared capacity counter; the global limit can therefore exceed the capacity
that the groups can actually admit.

Placement selects an eligible group by its highest reserved-to-capacity ratio,
then its total reserved count, with round-robin tie-breaking. Sessions keep
their group across turns, cancellation, epochs and reconnects. Idle sessions
hold their slots, and closing sessions release them after cleanup completes.
When a complete group is live and the frontend reaches its session limit, up
to one open per closing session can wait up to 15 seconds for a slot. The
server returns retryable `resource_exhausted` if no waiting position is
available or the frontend is still full when the wait ends. It also returns
this error if complete groups are live but none has enough replica capacity
to admit the session.

If replica failures leave this frontend with no complete group, opening a
session returns `replica_unavailable`. A frontend that starts in this state
logs a warning and skips duplex warmup. With multiple frontends, the client
can reconnect to try another frontend.

`least_sessions` supports replicas attached through distributed runtimes,
including multiple runtimes serving the same stage across hosts. Declare the
cluster-wide total with `stages[].num_replicas` and each runtime's local count
with `--omni-dp-size-local`. On the head, the local count is also the minimum
total, preserving the CLI override when the configured count defaults to `1`.
Any stage runtime can be the head by omitting `--headless`; the others connect
to its master address and port. Use a connector that supports the deployed
cross-host transport. Automatic groups join the cluster-wide replica slots;
they do not depend on how those replicas are split across runtimes or hosts.
Groups refer to registration-assigned replica IDs, not host identities.
The group topology is fixed at startup; attaching more replicas does not add
duplex groups or migrate existing sessions. See the
[multi-runtime design](../design/fullduplex.md#multiple-runtimes-and-hosts)
for a split-stage topology, ownership boundaries and validation scope.

A per-replica cap above `1` also requires the model plugin to support concurrent
sessions on one replica; use
`1` for plugins without that capability, including VoiceChat. A failed replica
closes all sessions assigned to it, including idle sessions. Those sessions
are not migrated, and other groups continue serving. Under `least_sessions`,
workers receive `max_sessions_per_replica` as `duplex_max_sessions`; under
`legacy`, they continue to receive the global `max_sessions` value.

#### Multiple duplex frontends

Use `--api-server-count K` to run separate API and duplex orchestrator processes
on one listening port. The default remains one frontend. Multiple frontends
require `replica_policy: least_sessions` and a plugin whose capabilities declare
`supports_session_resume: false`, such as PersonaPlex. Resume-capable models and
the `legacy` policy remain unsupported with multiple duplex frontends.

Group `g` (its zero-based position in the explicit or generated group list)
belongs to frontend `g % K`. `K` cannot exceed the number of groups.
Explicit groups sharing any stage replica must have the same frontend owner;
cross-owner sharing is rejected for both explicit and generated groups.
Automatic joins commonly share replicas across frontend owners; use explicit
groups with disjoint ownership for those multi-frontend deployments. For
example, two stages with two replicas and two frontends can use
`replica_groups: [{0: 0, 1: 0}, {0: 1, 1: 1}]`.
Each frontend places sessions only in its
owned groups, while workers still use `max_sessions_per_replica` as their cap.

The global `max_sessions` budget is split evenly: frontend `i` receives
`max_sessions // K + (i < max_sessions % K)` slots, bounded further by its owned
replica capacity. This bound is the smallest owned replica count across stages
multiplied by `max_sessions_per_replica`. Unused slots are not borrowed by another frontend. Choose
`max_sessions >= K`; otherwise frontends assigned zero slots accept no sessions
and skip warmup. For a single frontend, the existing global and per-replica
admission checks are unchanged.

For example, copy `vllm_omni/deploy/personaplex.yaml`, set `max_sessions: 64`,
`replica_policy: least_sessions` and `max_sessions_per_replica: 8` under
`duplex_session`, and set `num_replicas: 8` and `devices: "0,1,2,3,4,5,6,7"`
on **both existing stages**. With one GPU per replica this puts a complete
two-stage group on each GPU. Pass `--api-server-count 4` to give each frontend
two groups and a session budget of 16. Model memory settings still need to fit
the target GPU; frontend sharding does not change them.

Connections are distributed by the operating system, not by available session
capacity. A frontend can reject a new session while another has free slots;
capacity errors include `retryable: true`, so clients should back off and open
a new connection. `/health` returning 200 does not guarantee admission capacity
on the frontend accepting a connection. PersonaPlex startup warmup remains
opt-in: set `duplex_session.warmup_frames` to a positive frame count to warm
each frontend's owned groups locally. See
[serving guidance](../serving/realtime_duplex_api.md#multiple-frontends)
for readiness and failure behavior.

For fields whose deploy default is `null`, the deploy layer contributes no
override. The effective value may still come from a platform section, an
explicit CLI or stage override, or the downstream vLLM engine default.

Note: for the diffusion path, an omitted `distributed_executor_backend` selects
`uni` on a single GPU (in-process worker, no MessageQueue / `/dev/shm` output
segments) and `mp` when `num_gpus > 1`. Set `mp` explicitly to keep a worker
subprocess on one GPU. Set `ray` for Ray-managed single- or multi-node
diffusion workers. `external_launcher` is not supported yet.

The diffusion `ray` backend runs one worker actor per GPU and supports workers
spanning Ray nodes. Enable it in the deploy YAML:

```yaml
distributed_executor_backend: ray
```

The executor reuses Ray when already initialized; otherwise it calls
`ray.init()`, which handles cluster discovery or local startup and respects
`RAY_ADDRESS`. There is no diffusion-specific address setting. Ray must be
installed on every node.

Ray diffusion workers receive the driver's `VLLM_*`, `OMNI_*`, `DIFFUSION_*`,
`NCCL_*`, `TORCH_NCCL_*`, `UCX_*`, and Hugging Face environment settings,
plus `PYTHONPATH`, `CUDA_LAUNCH_BLOCKING`, and `OMP_NUM_THREADS`.
Explicit stage `runtime.env` entries are also forwarded and take precedence.
Device visibility, rank/rendezvous settings, worker host addresses, and `RAY_*`
variables are excluded so each worker retains its own assignment and identity.

For multiple nodes, start the cluster before launching Omni. For example,
with head IP `10.0.0.1`:

```bash
# On the head node:
ray start --head --node-ip-address=10.0.0.1 --port=6379

# On each additional worker node:
ray start --address=10.0.0.1:6379

# On the host launching Omni (MODEL and my_deploy.yaml are placeholders):
RAY_ADDRESS=10.0.0.1:6379 vllm serve MODEL --omni --deploy-config my_deploy.yaml
```

Omni creates actors on the resources of that cluster; it does not start Ray
on additional machines.

### Stage CPU placement

On Linux, stages can use vLLM's NUMA settings to select CPU lists. Add the
settings to the existing stage entries in your deploy configuration:

```yaml
stages:
  - stage_id: 0
    numa_bind: true
    numa_bind_nodes: [0]
    numa_bind_cpus: ["2-3"]
  - stage_id: 1
    numa_bind: true
    numa_bind_nodes: [0]
    numa_bind_cpus: ["4-7"]
```

These CPU and NUMA indices are examples; choose indices available to the
process or container. Use one CPU-list entry per visible GPU.
Binding requires `numactl` and
`VLLM_WORKER_MULTIPROC_METHOD=spawn`.

With an in-process executor (`uni`), the worker's CPU list applies to the
stage EngineCore itself. With a multiprocess executor (`mp`), workers use
their CPU lists and EngineCore retains its wider NUMA-node binding. Choose
CPU sets away from competing workloads; affinity does not reserve CPUs
exclusively.

### Stage-level runner selection

With vLLM 0.34, `model_runner: v2` is the default and the only supported
model runner. An individual stage can select `v2` explicitly. Configuration
resolution still applies platform overrides before stage selection; any
resolved `v1` stage raises an error. There is no V1 fallback. Runner selection
does not change `PipelineConfig` topology or the connector payload contract.

The default Qwen3-TTS and Qwen3-Omni profiles select V2 on CUDA, ROCm, NPU and
XPU. MiniCPM-o 4.5 selects V2 through its CUDA, ROCm and NPU platform overlays,
while Moss-TTS-local selects V2 on CUDA. The CUDA-tuned `*_mrv2.yaml` overlays
are not NPU profiles. A V2 worker implementation alone does not qualify every
model or deployment on a platform.

Profiles that still resolve to V1 are unavailable with this version. These
include Qwen3-TTS's and Qwen3-Omni's MUSA overrides, Fish-Omni's DAC stage,
PersonaPlex's Talker, VibeVoice, and the LFM3-Omni profiles. Selecting
`v2` manually does not establish support for those paths.
The complete PersonaPlex workflow is also unavailable: its Talker still
requires V1, although its Code2Wav stage has V2 components.
The Qwen3-TTS and Qwen3-Omni XPU profiles select V2; final-release XPU
hardware validation remains pending. Retained V1 profiles identify unavailable
workflows and preserve explicit configuration errors. They do not provide a V1
fallback.

YuE2's `yue2.yaml` uses the shared V2 AR runner with a model-owned sampler and
model-state lifecycle hooks. The sampler preserves phase-specific sampling and
paired CFG; the hooks release AR slots while NAR/VAE jobs complete and deliver audio by
request ID. Automatic ABC transitions reset the same request's phase state.
The profile requires one GPU, synchronous scheduling, and disabled prefix
caching and external KV transfer. See the [YuE2 recipe](gh-file:recipes/m-a-p/YuE2-3B.md).

Drama 3 / Fish-Omni serving and both LFM3-Omni speech and text-only profiles
are unavailable. Their retired serving E2E tests covered speech generation,
voice cloning, streaming, concurrency and request validation across those
workflows. Retained Fish AR and LFM3-Omni component tests are not complete V2
serving replacements; LFM3-Audio uses a different checkpoint and profile.
Drama jobs are removed from CUDA Weekly and AMD CI. The Merge matrix also
excludes VibeVoice. These exclusions do not count as passing V2 model tests.

Retiring V1 dispatch also reduces the following Weekly CI coverage:

| Retired selection | Retained V2 CI selection | Remaining coverage limit |
| --- | --- | --- |
| Audex offline TTS, S2T and TTA on CUDA L4 and AMD MI325 | H100 selects Audex offline S2S and online TTA/TTS. | No effective V2 CI owner is established for the three offline files. Their L4/MI325 markers exclude them from the H100 aggregate. |
| CUDA L4 Higgs V2/V3, IndexTTS2, and Ming/GLM online serving | AMD MI325 selects the corresponding offline/online files. H100 selects only the dedicated Higgs V3 full-response case. | These selections do not replace the retired L4 scenarios. |
| CUDA L4 CosyVoice3 offline inference | AMD MI325 selects the same offline expansion file. H100 selects CosyVoice3 online expansion. | Online coverage and another hardware backend do not replace L4 offline coverage. |

The existing Ming and GLM **offline L4** cases already use the default V2
runner and remain selected. These are CI source selections, not new passing
results or qualification of every model/platform combination. Retained test
source or another backend's CI lane does not establish support for a retired
workflow.

MRv2 native downstream receivers accept turn-based requests. A pipeline that
sets `supports_duplex_mrv2` also accepts duplex sessions on those stages;
Qwen3-Omni and MiniCPM-o 4.5 set that flag. Resumable streaming input without
a model-owned V2 implementation is unsupported. Pipeline parallelism and
prefill context parallelism greater than one remain unsupported by the Omni
V2 runner. These are source-defined limits, not a claim that model or hardware
validation has passed.

### Stage fields

#### Operator backends

AR stages accept `attention_backend`, `moe_backend`, and `linear_backend`.
Diffusion stages share `moe_backend` and `linear_backend`, but use their own
`diffusion_attention_config` (or the deprecated `diffusion_attention_backend`
shorthand), not AR's `attention_backend`.

These backend fields are stage-only: set them under each `stages` entry, not
at the deploy YAML top level, where they are ignored.

For a pipeline with AR stage 0 and diffusion stage 1, the deploy fragment is:

```yaml
stages:
  - stage_id: 0
    attention_backend: TRITON_ATTN
    moe_backend: auto
    linear_backend: torch
  - stage_id: 1
    diffusion_attention_config:
      default: TORCH_SDPA
    moe_backend: auto
    linear_backend: torch
```

The deploy fields default to `null` (no override). Effective MoE/linear
defaults remain `auto`, and explicit `auto` remains distinct from omission.
`KernelConfig` supplies validation and case/hyphen normalization. AR attention
continues to use upstream enum parsing and `auto`/`None` semantics.

CLI/runtime values retain their existing precedence. A first-class backend
field wins over the same `engine_extras` key, with a warning on conflict;
extras-only configurations remain supported. Existing backend fallback rules
are unchanged, and this PR does not claim support for unvalidated platforms.
For typed diffusion stages, an explicitly supplied model-config backend wins
over a different explicitly supplied diffusion-config backend, with a warning.
In vLLM 0.29, unquantized ROCm GEMM dispatch does not consult `linear_backend`;
NPU plugin behavior is not validated here. Plain `torch.nn.Linear` layers do
not consume vLLM's kernel configuration.

An offline CUDA component smoke test runs a tiny, randomly initialized native
FLUX transformer, checks the actual linear callable and SDPA implementation,
and executes a forward pass (no weights download or image-quality claim):

```bash
pytest -s -v tests/diffusion/models/flux/test_backend_selection.py -m 'local_model and cuda'
```

The CPU config regression suite is collected by the existing L1 job:

```bash
pytest -s -v tests/config/test_backend_selection.py -m 'core_model and cpu'
```

Both commands require matching vLLM/vLLM-Omni dependencies. The component smoke
test additionally needs one CUDA GPU; it is opt-in and not a performance claim.

#### Field reference

Each entry under `stages:` accepts any `StageDeployConfig` field directly (no nested `engine_args:`). Only fields whose value legitimately varies across stages live here; pipeline-wide settings (trust_remote_code, distributed_executor_backend, dtype, quantization, prefix/chunked prefill, DP/PP sizes) are declared at the top level and applied to every stage. Unknown keys fall through to `engine_extras:` and are forwarded to the engine. Frequently used fields are listed below; the source-of-truth schema is `StageDeployConfig` in `vllm_omni/config/stage_config.py`.

| Field | Type | Required | Default | Description |
| ------- | ------ | ---------- | --------- | ------------- |
| `stage_id` | int | required | — | Stage identity; matched against `PipelineConfig.stages[*].stage_id`. |
| `max_num_seqs` | int \| null | optional | `null` | Max concurrent sequences per stage. |
| `gpu_memory_utilization` | float \| null | optional | `null` | Per-stage total memory target; used for automatic KV-cache sizing. |
| `kv_cache_memory_bytes` | int \| null | optional | `null` | Explicit per-rank KV-cache budget in bytes; overrides automatic sizing. |
| `tensor_parallel_size` | int \| null | optional | `null` | TP degree for this stage. |
| `enforce_eager` | bool \| null | optional | `null` | Disable CUDA graphs. |
| `max_num_batched_tokens` | int \| null | optional | `null` | Per-stage prefill/token budget; also contributes to the native maximum in-flight token limit. |
| `max_model_len` | int \| null | optional | `null` | Per-sequence context or KV length; `-1` enables native cache-capacity auto-fitting, while values above the HF default auto-set `VLLM_ALLOW_LONG_MAX_MODEL_LEN=1`. |
| `async_scheduling` | bool \| null | optional | `null` | Per-stage async scheduling toggle. |
| `devices` | str \| null | optional | `null` | Device list assigned to this stage. The number of device ids must equal this stage's local world size (`tensor_parallel_size` × local data-parallel size × `pipeline_parallel_size`, or `num_replicas` × that product for a replica pool); a mismatch fails early — see the note below. |
| `output_connectors` | dict \| null | optional | `null` | Keyed by `to_stage_<n>`; values are names registered under top-level `connectors:`. |
| `input_connectors` | dict \| null | optional | `null` | Keyed by `from_stage_<n>`; values are names registered under top-level `connectors:`. |
| `default_sampling_params` | dict \| null | optional | `null` | Baseline sampling params. Merged with pipeline `sampling_constraints`; scalar constraints win, while required `stop_token_ids` are appended and deduplicated. |
| `engine_extras` | dict | optional | `{}` | Catch-all for engine fields not listed above; deep-merged across overlays and forwarded to the stage engine. |

**Note:** a stage's `devices` count must equal its local world size (`tensor_parallel_size` × `data_parallel_size_local` × `pipeline_parallel_size`, falling back to global `data_parallel_size` when the local size is unset), or `num_replicas` × that product for a replica pool. A mismatch fails early and names the offending stage. Use `--stage-overrides` or the stage's deploy entry to set `tensor_parallel_size` and `devices` together per stage.

### Connector schema

Each entry under top-level `connectors:` follows this shape:

```yaml
connectors:
  <connector_name>:
    name: <ConnectorClassName>     # required — class registered in vllm_omni.distributed
    extra:                         # optional — forwarded to the connector's __init__
      <key>: <value>
      # Additional connector-specific options
```

| Connector class          | Use case                                                              | `extra` keys                                                                                                      |
|--------------------------|-----------------------------------------------------------------------|-------------------------------------------------------------------------------------------------------------------|
| `SharedMemoryConnector`  | Same-host KV transfer between stages (default for bundled YAMLs).     | None. All payloads use shared memory.                                                                             |
| `MooncakeStoreConnector` | Cross-host KV transfer over TCP. Required for multi-node deployments. | `host`, `metadata_server`, `master`, `segment` (int bytes), `localbuf` (int bytes), `proto` (`"tcp"` / `"rdma"`). |

A stage references a connector by name in its `input_connectors` / `output_connectors`:

```yaml
connectors:
  shm:
    name: SharedMemoryConnector

stages:
  - stage_id: 0
    output_connectors: {to_stage_1: shm}
  - stage_id: 1
    input_connectors:  {from_stage_0: shm}
```

`platforms.<platform>.connectors` deep-merges named connector definitions,
including `extra`, through each `base_config` inheritance level and then onto
the shared connectors. A partial platform override retains the other inherited
platform values. This applies both to deploy
resolution and to the connector spec passed to workers. Unspecified keys retain
their shared values; other platforms retain the shared connector. To override a
platform-specific value in a user overlay, use the same platform block.

### CLI flags

| Flag | Description |
| ------ | ------------- |
| `--deploy-config PATH` | Load a deploy YAML. **Optional** — when omitted, the bundled `vllm_omni/deploy/<model_type>.yaml` is auto-loaded by the model registry. |
| `--stage-overrides JSON` | Per-stage JSON overrides, e.g. `'{"0":{"gpu_memory_utilization":0.5}}'`. Per-stage values always win over global flags. |
| `--async-chunk` / `--no-async-chunk` | Flip the deploy YAML's `async_chunk:` bool. Unset (default) leaves the YAML value in force. |

`--stage-overrides` logs a warning and ignores deploy-only fields such
as `session_mode` and `connectors`. Set those fields in the deploy YAML.

Stage-owned flags such as `--gpu-memory-utilization`, `--kv-cache-memory-bytes`,
`--max-model-len`, and `--tensor-parallel-size` reject a flat value that would override
multiple stages in `vllm serve --omni`. Use `--stage-overrides` or a
deploy YAML to specify the value for each intended stage. A numeric
`--stage-id` scopes these flags to the selected stage. Flat flags with a
single eligible recipient and pipeline-wide flags such as `--dtype`
continue to work.

A nested `parallel_config` in `--stage-overrides` takes precedence for that
stage. For example, `'{"1":{"parallel_config":{"tensor_parallel_size":1}}}'`
sets stage 1's tensor parallel size and lets a flat `--tensor-parallel-size`
apply to stage 0 in a two-stage pipeline.

### Stage-Based CLI Paradigm

The stage-based CLI paradigm facilitates the execution of discrete pipeline stages within isolated processes:

- **Stage 0** typically encapsulates the orchestrator and the primary API server. Invocation requires `--stage-id 0`,
  `--omni-master-address`, `--omni-master-port`, and standard port declarations (e.g., `--port`).
- **Worker Stages** operate without a distinct API server (i.e., using `--headless`), are assigned sequential `--stage-id` identifiers, and must reference the corresponding
  `--omni-master-address` and `--omni-master-port` parameters to successfully register with Stage 0.

You may also explicitly pass `--stage-id none` to run only the API server and orchestrator if you want to run every stage as headless, or pass `--stage-id N` with no `--omni-master-address` to start an API server that runs only stage N (for use in `/v1/run` calls only). See [Independent Stage Execution](../features/independent_stage_execution.md#one-server-per-stage).

For migrated architectures, the system automatically resolves and loads the bundled deployment YAML. Consequently, the primary execution path
does **not** necessitate the explicit definition of `--deploy-config`:
the example below uses `CUDA_VISIBLE_DEVICES=0` for Stage 0 and
`CUDA_VISIBLE_DEVICES=1` for Stage 1.

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --port 8091 \
    --stage-id 0 \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000

CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 1 \
    --headless \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

When instantiating a custom deployment YAML, append the `--deploy-config /path/to/override.yaml` directive to all node invocations.

In the context of standard initialization architectures, utilizing the `--stage-overrides` parameter operates as the optimal methodology
for delineating stage-specific tuning from the CLI interface:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --stage-overrides '{"1": {"gpu_memory_utilization": 0.5}}'
```

Conversely, in the context of the **stage-based CLI** paradigm, given that each execution process exclusively instantiates a single pipeline stage, configuration override attributes
can be defined uniformly via explicit CLI flags on the corresponding instantiation command, rendering composite `--stage-overrides` JSON strings unnecessary:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 1 \
    --headless \
    --gpu-memory-utilization 0.5 \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

### Precedence

From highest to lowest:

1. Per-stage overrides (`--stage-overrides` JSON)
2. Explicit CLI flags for the pipeline or a single eligible stage
3. Platform section (`platforms.npu.stages`, etc.) on top of the base `stages:`
4. Overlay YAML (via `base_config:`) on top of the base YAML
5. Parser defaults

### vLLM LoRA on LLM stages

AR and generation stage entries accept vLLM's LoRA engine options, such as
`enable_lora`, `max_lora_rank`, `max_loras`, `max_cpu_loras`,
`lora_target_modules`, and `fully_sharded_loras`. As in vLLM, the other options
take effect only on a stage that also sets `enable_lora: true`.

```yaml
stages:
  - stage_id: 0
    enable_lora: true
    max_lora_rank: 64
```

The equivalent CLI and Python forms are
`--stage-overrides '{"0": {"enable_lora": true, "max_lora_rank": 64}}'` and
`Omni(model, stage_overrides={"0": {"enable_lora": True, "max_lora_rank": 64}})`.

- Top-level `--enable-lora` (or `enable_lora=True`) works only on single-stage
  pipelines. Multi-stage pipelines reject global vLLM LoRA options and must use
  stage-scoped keys, including in the stage-based / `--headless` CLI, where each
  process resolves the whole pipeline.
- `AsyncOmni.generate(..., lora_request=...)` applies the adapter on stage 0.
- Diffusion stages reject `enable_lora` and configure LoRA through `lora_path`,
  `lora_scale`, and `lora_backend` instead; see [Diffusion LoRA](../user_guide/diffusion/lora.md).
- `max_cpu_loras` sizes the CPU LoRA cache of whichever stage type receives it.
  A global value on a pipeline with a diffusion stage sizes only the diffusion
  cache; set an LLM stage's value with a stage-scoped key.

The design is described in [LoRA](../design/feature/lora.md).

### Worked override example

Starting from the bundled `vllm_omni/deploy/qwen3_omni_moe.yaml`:

```yaml
# vllm_omni/deploy/qwen3_omni_moe.yaml (excerpt)
async_chunk: true
stages:
  - stage_id: 0
    gpu_memory_utilization: 0.9
    max_num_seqs: 32
  - stage_id: 1
    gpu_memory_utilization: 0.7
    max_num_seqs: 16
```

A user-authored overlay that inherits the base and overrides only stage 1:

```yaml
# my_overrides.yaml
base_config: /path/to/vllm_omni/deploy/qwen3_omni_moe.yaml
stages:
  - stage_id: 1
    gpu_memory_utilization: 0.5     # smaller GPU
```

Launch with stage-specific overrides:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --deploy-config my_overrides.yaml \
    --stage-overrides '{"0": {"max_num_seqs": 8, "max_model_len": 16384}, "1": {"max_model_len": 16384}}'
```

Within the stage-based CLI paradigm, equivalent configuration parameters can inherently be passed directly
as command-line arguments to the designated single-stage process instantiation:

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 0 \
    --max-num-seqs 8 \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

Effective config per stage after the merge:

| Stage | Field | Final value | Source |
| ------- | ------- | ------------- | -------- |
| 0 | `gpu_memory_utilization` | `0.9` | base YAML (overlay didn't touch stage 0) |
| 0 | `max_num_seqs` | `8` | per-stage CLI (`--stage-overrides`) — wins over base `32` |
| 0 | `max_model_len` | `16384` | per-stage CLI |
| 1 | `gpu_memory_utilization` | `0.5` | overlay YAML — wins over base `0.7` |
| 1 | `max_num_seqs` | `16` | base YAML (overlay didn't touch this field) |
| 1 | `max_model_len` | `16384` | per-stage CLI |
| 2 | (all defaults) | — | base YAML (no overrides apply) |

Therefore, as a core part of vLLM-Omni, a model's pipeline and deployment configurations have several main functions:

- Claim partition of stages and their corresponding class implementation in `model_executor/models`.
- The disaggregated configuration for each stage and the communication topology among them.
- Engine arguments for each engine within the stage.
- Input and output dependencies for each stage.
- Default input parameters.

To override specific parameters, explicitly inject the customized configuration schema
in both online and offline instantiation flows. Use the `--deploy-config` flag
when loading a deploy configuration.

Examples:

For offline inference (assuming the necessary dependencies have been imported):

```python
model_name = "Qwen/Qwen2.5-Omni-7B"
omni = Omni(model=model_name, deploy_config="/path/to/deploy_config.yaml")
```

For online serving:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091 --deploy-config /path/to/deploy_config.yaml
```

!!! important
    We are actively iterating on the definition of deployment configurations, and we welcome feedback from users and developers.

## Higgs-Audio V3 with Model Runner V2

Higgs-Audio V3 uses `model_runner: v2`, the only runner available with vLLM
0.34. Its `audio_mrv2_*` and `audio_async_*` switches are tri-state fields of
`HiggsAudioV3Config`: omitted values follow the runner selection, and explicit
values remain tuning overrides. `audio_async_payload` and
`audio_async_prompt_mode` are structural under V2 and cannot be disabled.
The talker requires `async_scheduling: true`.

| Profile | Runner | Intended use |
| --- | --- | --- |
| `higgs_multimodal_qwen3.yaml` | V2 | Default CUDA graph shape scaled to 16 sequences |
| `higgs_multimodal_qwen3_mrv2_h200.yaml` | V2 | Large-card tuning (64-sequence capacities, MPS) |

The default CUDA connector uses 25-frame chunks, 8-frame left context, and an
8-frame first chunk, matching the Stage-1 codec graph windows `[8, 33]`.
Non-CUDA platform overrides retain eager execution, prefix caching and the
previous connector geometry (25-frame context, 4-frame holdback, 1-frame first
chunk). They keep V2 and async scheduling enabled, but disable the six new
CUDA-tuned `audio_mrv2_*` optimizations. This preserves configuration behavior;
NPU, XPU, ROCm and MUSA hardware validation remains separate.

The `_high_throughput.yaml` and `_low_latency.yaml` names are retained for
compatibility, but both files are V2 profiles on vLLM 0.34. The former keeps
the eager local MLP graph; the latter uses the external `FULL_DECODE_ONLY`
graph. Neither file is a V1 opt-out. Use the default or H200 profile above;
selecting `model_runner: v1` is rejected.

The V2 sampler supports `temperature`, `top_p`, `top_k` and `seed`. Non-neutral
penalties, logprobs, min_tokens, min_p, allowed/bad token ids and logit_bias
are rejected at startup when present in `default_sampling_params`, or before
queue admission for individual requests. Remove unsupported parameters;
there is no V1 fallback.

## Qwen3-TTS with Model Runner V2

Qwen3-TTS selects Model Runner V2 by default on CUDA, ROCm, NPU and XPU. With
vLLM 0.34.0, V2 is the only supported model runner; the MUSA override that
selects V1 is rejected. MRV2 remains experimental for this model.
ROCm keeps Code2Wav eager because its decoder convolutions are not safe inside
the outer graph capture.
On NPU, the V2 Talker uses `FULL_AND_PIECEWISE`; Code2Wav retains
`PIECEWISE`. These settings do not establish hardware qualification.
Select one of these deployment profiles:

| Profile | Runner | Code2Wav graph batches | Intended use |
| --- | --- | --- | --- |
| `qwen3_tts.yaml` | V2 on CUDA/ROCm/NPU/XPU; MUSA V1 override unsupported | B1 | Shipped default; experimental |
| `qwen3_tts_high_concurrency_mrv2.yaml` | V2 | B1, B2 | Opt-in throughput tuning |
| `qwen3_tts_high_concurrency_mrv2_b4.yaml` | V2 | B1, B2, B3, B4 | Experimental throughput / buffered playback |
| `qwen3_tts_high_concurrency_mrv2_single_gpu.yaml` | V2 | B1–B8 | Experimental two-stage deployment on one GPU, with MPS |
| `qwen3_tts_high_concurrency.yaml` | V2 (default) | Existing defaults | Original high-concurrency tuning |
| `qwen3_tts_fused_single_gpu.yaml` | V2 | N/A (in-Talker decoder) | Opt-in single-stage CUDA pipeline on one GPU |

The former `qwen3_tts_mrv2.yaml` profile has been removed. Use
`qwen3_tts.yaml` instead; it selects V2 on CUDA, ROCm, NPU and XPU.

```bash
# Use the bundled V2 profile.
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base --omni \
  --deploy-config vllm_omni/deploy/qwen3_tts.yaml
```

The V2 profiles bound Talker prefill to 512 tokens per step and select the
Talker AR runner and the Code2Wav generation
runner together. Native inter-stage delivery carries codec payloads directly;
request-owned snapshots preserve buffers through asynchronous completion and
CUDA graph reuse. Terminal completion waits for upstream stage metrics before
releasing request state. The platform section that retains V1 on MUSA is
unsupported. XPU selects V2, but final-release XPU hardware qualification
remains pending.
Selecting V2 for a stage without `supports_native_mrv2_data_plane` emits a warning
when pipeline and deployment settings are merged. That stage retains the legacy
transport path; the warning does not establish support for that combination.

MRV2 model hooks use capability declarations rather than architecture or stage
names. Omni lifecycle flags select the model state, and `_returns_tuple` declares
the capture output contract. The optional batched predictor hook is `mtp`, with
an explicit `mtp_output_key` (a string or two-part payload key), optional
`mtp_validity_key`, and `mtp_graph_safe`/`mtp_disable_graph` capture controls.
Its inputs are token IDs, embeddings, previous hidden states and per-row
conditioning; it returns updated embeddings and prediction codes. Models may
supply `mtp_sampling_params` and `get_mtp_seed(sampling_params)` for model-local explicit seeds, and declare
`mtp_accepts_per_row_generators`, `mtp_accepts_req_infos`, or `mtp_sample_uniforms`
(with `mtp_sample_steps` and `mtp_sample_vocab_size`) as needed. A model whose
buffered noise must preserve eager per-step RNG call shapes can also declare
`mtp_sample_uniforms_preserve_eager_stream`; graph-padding rows then use a
constant and do not advance any generator. Qwen3-TTS retains
its existing `talker_mtp` entry point for V1.

### Selecting one or two Qwen3-TTS stages

Choose the deployment profile explicitly with `--deploy-config`. The default
`qwen3_tts` pipeline retains two stages: the Talker publishes codec chunks to
Code2Wav, which produces audio. Its stage devices can be placed on the same
GPU or on separate GPUs. `qwen3_tts_fused` is a separate, opt-in pipeline for
one CUDA GPU: the Talker owns the stateful codec decoder and emits PCM directly,
without a Code2Wav engine or stage connector.

```bash
# Two stages on one GPU; the two-stage pipeline remains independently selectable.
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni \
  --deploy-config vllm_omni/deploy/qwen3_tts_high_concurrency_mrv2_single_gpu.yaml

# One stage on one GPU; no inter-stage transport or Code2Wav scheduling.
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni \
  --deploy-config vllm_omni/deploy/qwen3_tts_fused_single_gpu.yaml
```

The single-stage profile requires CUDA, V2, asynchronous chunks, TP=PP=1,
an in-process worker and disabled prefix caching. Select the full profile;
adding `talker_stream_decode: true` to a two-stage Talker is rejected because
its latent output belongs to the Code2Wav input contract. Single-stage options
live in `stages[].additional_config`; two-stage transport and first-frame
options live in `connectors.*.extra`.

The single-stage profile defaults `talker_stream_first_audio` to `false` for
throughput. To opt into a separate first-frame delivery queue, save this
overlay beside the bundled deployment files and pass its path to
`--deploy-config`:

```yaml
base_config: qwen3_tts_fused_single_gpu.yaml
stages:
  - stage_id: 0
    additional_config:
      talker_stream_decode: true
      talker_stream_first_audio: true
      ref_code_context_frames: 72
      code_predictor_kv_cache: true
      code_predictor_fused_sampling: true
      code_predictor_fused: true
```

This queue uses PCM from the single-stage decoder. The two-stage
`talker_first_audio` option below uses its own first-frame decoder and does
not require single-stage execution. The two options cannot be enabled
together. Single-stage prefix-cache reset with
`reset_running_requests=True` returns `False` while requests are active;
wait for completion or abort them before retrying.

Reference-cloning context is selected independently by each profile. The
single-stage profile explicitly uses 72 reference frames, matching the
`qwen3_tts.yaml` context boundary. A shorter
`additional_config.ref_code_context_frames` (for example 25) can change
timbre continuity even when WER is similar;
the throughput measurements for CustomVoice do not qualify Base voice
cloning quality. Reference layout, grouping and priming are model hooks;
the shared worker does not select Qwen's context length or codebook layout.

### Qwen3-TTS first-frame delivery and rollback

The standard `qwen3_tts.yaml`, `qwen3_tts_high_concurrency.yaml`
and `qwen3_tts_high_concurrency_mrv2.yaml` profiles
enable the `talker_first_audio` connector option, as does the experimental
two-stage `qwen3_tts_high_concurrency_mrv2_single_gpu.yaml` profile.
This changes the default CUDA MRV2 streaming path:
residual prediction runs eagerly after the Talker sample, the Talker loads
an additional first-frame decoder with its weights and CUDA graphs, and the
orchestrator orders its audio before subsequent Code2Wav chunks.

Code2Wav retains full-audio prefix graphs alongside the optional state-only
graphs. Each request's delivery marker selects the graph and audio trimming;
enabling the option alone never suppresses audio or disables prefix batching
for requests that retain regular codec delivery.

The path requires asynchronous chunks, TP/PP 1, an in-process executor and
disabled prefix caching. Requests with reference codes and unsupported
runners or platforms retain regular Code2Wav delivery.

To restore regular codec delivery and avoid loading the Talker's additional
decoder, use a deploy overlay with the relevant base profile:

```yaml
base_config: qwen3_tts.yaml
connectors:
  connector_of_shared_memory:
    extra:
      talker_first_audio: false
```

First-packet latency measures when PCM starts arriving. Time to first audible
audio (TTFA) also includes any leading silence in the generated audio. An
earlier first packet therefore does not necessarily improve TTFA; measure
both for the intended voice and workload.

### Included performance work

- Request snapshots have a fast path for immutable scalar leaves, including
  waveform lists. Mutable containers, aliases and cycles keep deep-copy
  semantics. This is not the historical shallow `dict(prompt)` experiment.
- The API reference cache holds owned float32 arrays with a default capacity
  of 1024 entries and a 512 MiB waveform-payload budget. Cache hits return
  independent lists. Qwen3-TTS model artifact caches also default to 1024
  entries. These caches have different owners and eviction policies; equal
  entry limits do not make them a single coherent cache.
- Talker state stays on GPU where its lifecycle allows it. BOS/EOS projections
  are cached in their projection dtype and invalidated on weight loading.
- Code2Wav packs CPU codec inputs before device transfer. Optional B2/B4 graph
  buckets batch compatible requests without sharing their per-request state.
- Native output materialization runs in a bounded worker and drains before
  closing the data plane. The existing control-only shortcut avoids launching
  model work for a step that has only lifecycle events.

MTP prefix re-prefill remains disabled in the high-concurrency V2 profile.
Adding more graph shapes increases compilation cost and has not established a
stable end-to-end gain for this extracted version.

### Decoder batches and playback

Changing `decode_cudagraph_batch_sizes` selects the captured batch buckets.
Keep `decode_batch_max_size` consistent with the intended maximum too; the
stateful graph path currently groups according to the captured buckets, while
the stateless path also uses the explicit maximum.

B4 remains experimental. First-packet latency alone does not establish
uninterrupted playback. Validate inter-chunk arrival times, buffering, WER and
speaker similarity before adopting either batching preset for a production
workload. Floating-point decoder outputs can differ across batch sizes; this PR
does not claim bitwise or quality equivalence.

### Experimental MPS deployment

NVIDIA MPS lets colocated CUDA stage processes share GPU execution resources.
It is disabled by default. The experimental
`qwen3_tts_high_concurrency_mrv2_single_gpu.yaml` profile sets `cuda_mps: true`,
alongside cached residual prediction, fused sampling, time-major codec
convolutions, first-frame delivery, and larger graph batches.

A missing `nvidia-cuda-mps-control` binary, an MPS daemon that fails to start
or answer `get_server_list` (including an unreachable operator-managed
`CUDA_MPS_PIPE_DIRECTORY`), a stage that is not one numeric
CUDA GPU, `parallel_stage_init`, or a diffusion/remote stage disables MPS for
that configuration and continues. Use numeric GPU ordinals for stage placement
and visibility so initialization locks identify the physical GPU before MPS
remaps it. When MPS does start, it uses a private daemon for each selected
GPU and stops its own daemon after the stages exit. If
`CUDA_MPS_PIPE_DIRECTORY` already names an operator-managed daemon, the runtime
reuses it without stopping it. Diffusion and remote stages are unsupported.
Set `cuda_mps: false` in a deploy overlay to disable automatic MPS management.

Stage `env.CUDA_MPS_PIPE_DIRECTORY` overrides the parent setting when selecting
the daemon; an explicit empty string selects a private daemon. Stages sharing
a GPU reuse the first stage's daemon. Later stages may omit the setting or
explicitly match that policy; a conflicting explicit setting fails before
that stage starts. The parent environment is unchanged.

MPS can improve throughput under concurrent load while increasing first-packet
or first-audible-audio latency, particularly at low request rates. For a
latency-sensitive workload, compare the same profile with `cuda_mps: false`.
An inherited operator-managed MPS daemon must also be disabled by its owner
for that comparison; this switch only controls automatic MPS management.

MPS does not reserve a GPU. Use only assigned GPUs, explicitly place stages on
the intended GPU, and warm the complete pipeline before measuring performance.

## MOSS-TTS Local 1.5 with Model Runner V2

`OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5` uses one default deployment,
`moss_tts_local.yaml`. Omitting `--deploy-config` selects the same file:

```bash
vllm serve OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 --omni \
  --deploy-config vllm_omni/deploy/moss_tts_local.yaml
```

On CUDA, both stages use MRV2 and 128 stream slots on one GPU, with full-quota
private MPS, a 32 GiB Talker KV budget, prefix caching and Triton attention.
The Talker bounds prefill to 512 tokens and uses FULL CUDA graphs. The codec
uses `triton_slot`, Inductor compilation, codec-owned graphs through batch
128 and dispatch coalescing at 16 rows or 6 ms. Initial and steady chunks
remain 1 and 15 codec frames; the Stage0 first-frame path follows the Talker
capture sizes and safe-request/executor requirements.

These CUDA settings are validated on H200 and require memory for both stages
and their graph/state pools, plus `nvidia-cuda-mps-control` on `PATH`. Smaller
GPUs and services without MPS should provide deployment overrides for the
capacities, capture sizes, KV budget and `platforms.cuda.cuda_mps`. The
pipeline no longer changes configuration based on a GPU-memory or MPS probe.

Other platforms use V1 in the same file; NPU keeps its codec graph override.
On Ascend NPU, `moss_tts_local_npu_mrv2.yaml` is an opt-in profile that runs the
Talker (Stage0) and codec (Stage1) on MRV2. The Talker builds Ascend attention
metadata, and the codec inherits the NPU streaming graph settings from
`moss_tts_local.yaml`. The Stage0
first-frame direct decode is off on NPU because it needs CUDA-only kernels, so
Stage1 delivers every chunk:

```bash
vllm serve OpenMOSS-Team/MOSS-TTS-Local-Transformer-v1.5 --omni \
  --deploy-config vllm_omni/deploy/moss_tts_local_npu_mrv2.yaml
```

The 2/3-NPU files retain their distinct multi-device topology. These changes
do not enable MRV2 for MOSS Delay, Realtime or Nano. Local 1.5 emits 48 kHz
stereo; benchmark raw PCM with `VLLM_OMNI_BENCH_AUDIO_SAMPLE_RATE=48000` and
`VLLM_OMNI_BENCH_AUDIO_CHANNELS=2`. See the
[MOSS recipe](gh-file:recipes/OpenMOSS/MOSS-TTS.md#local-15-unified-deployment-and-slot-attention)
for the execution path and configuration overrides.

## MiniMax-Music3 with Model Runner V2

`minimax_music3.yaml` and `minimax_music3_2gpu.yaml` inherit the vLLM 0.34 MRV2
default for both stages. The serving validation for these profiles used CUDA. The MRV2 model state passes the batch rows, counts and per-request
arguments to the talker for CFG pairing, frame feedback and seeded sampling.
Stage 0 uses `async_scheduling: false` so the two members of a CFG pair
are sampled in the same engine step.

Each window reaches stage 1 as its codes, 200 frames x 8 codebooks =
1600 prompt tokens. A song's last window
can be one frame longer: 201 frames, 1608 tokens. A window is never split, so
in your own config keep stage 1's `max_num_batched_tokens` at least
`max_num_seqs` x 1608 on MRV2. With less, a few requests take every step and
the other streams wait.
