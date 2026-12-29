---
name: vllm-omni-npu-model-runner-upgrade
description: "Upgrade vllm-omni NPU model runners (NPUOmniV2RunnerMixin, NPUOmniARModelRunner, NPUGenerationModelRunnerV2) to align with the latest vllm-ascend NPUModelRunner while preserving omni-specific logic."
---

# vLLM-Omni NPU Model Runner Upgrade Skill

## Overview

This skill guides the process of upgrading vllm-omni's NPU model runners to align with the latest vllm-ascend codebase while preserving omni-specific enhancements. The NPU runners are designed to run omni multimodal models (like Qwen3-Omni, Bagel, MiMoAudio) on Ascend NPUs.

## File Structure

### NPU Model Runner Files

```text
vllm-omni/vllm_omni/platforms/npu/worker/
├── __init__.py
├── base.py
├── npu_omni_model_runner.py         # NPUOmniV2RunnerMixin & NPUOmniARModelRunner (AR)
├── npu_ar_worker.py                 # AR worker
├── npu_generation_model_runner.py   # NPUGenerationModelRunnerV2 (non-AR/generation)
└── npu_generation_worker.py         # Generation worker
```

### NPU Model State Files

```text
vllm-omni/vllm_omni/platforms/npu/models/
├── omni_model_state.py              # NPUOmniModelState (AscendModelState + OmniModelState)
└── qwen3_omni_model_state.py        # NPUQwen3OmniModelState
```

### GPU Reference Files (for omni-specific logic sync)

```text
vllm-omni/vllm_omni/worker/
├── __init__.py
├── omni_model_runner.py             # OmniGPUModelRunner
├── omni_ar_model_runner.py          # OmniARModelRunner
├── gpu_ar_worker.py
├── omni_generation_model_runner.py  # OmniGenerationModelRunner
├── gpu_generation_worker.py
├── mixins.py
├── base.py
├── ngram_adapter.py
├── prefix_cache.py
└── model_states/
```

### vllm-ascend Reference Files

```text
vllm-ascend/vllm_ascend/worker/v2/
├── model_runner.py                  # NPUModelRunner (MRv2 base class)
├── input_batch.py                   # AscendInputBatch / AscendInputBuffers
├── aclgraph_utils.py
└── model_states/
```

## Inheritance Hierarchy

```text
                    GPUModelRunner (vllm.v1.worker.gpu)
                         |
        +----------------+----------------+
        |                                 |
  OmniGPUModelRunner              NPUModelRunner (vllm_ascend.worker.v2)
  (vllm_omni/worker)                      |
        |                                 |
   +----+--------------------+            |
   |                         |            |
OmniARModelRunner   OmniGenerationModelRunner
   |                         |            |
   +--- NPUOmniV2RunnerMixin +------------+
   |                         |
NPUOmniARModelRunner   NPUGenerationModelRunnerV2
(autoregressive)       (non-autoregressive/generation)
```

## Architecture Principles

On Model Runner V2, NPU runners inherit core Omni execution, output materialization, and async-chunk lifecycle from `vllm_omni/worker/` (`OmniGPUModelRunner`, `OmniARModelRunner`, `OmniGenerationModelRunner`) and override only Ascend-specific integration points. Keep NPU overrides thin instead of duplicating upstream `NPUModelRunner` or GPU runner bodies.

## Key Methods Requiring Attention

### NPUOmniV2RunnerMixin (`npu_omni_model_runner.py`)

| Method | Description | Ascend / Omni Integration |
| --- | --- | --- |
| `__init__` | Ascend MRv2 runtime setup | Configures Ascend decode-graph defaults, PCP partition stub, and MoE comm context |
| `prepare_inputs` | Build Ascend input batch | Delegates directly to `NPUModelRunner.prepare_inputs(..., num_active_loras)` |
| `_make_dummy_input_batch` | Warmup/profiling dummy batch | Builds `AscendInputBatch.make_dummy(...)` using `self.input_buffers` |
| `_forward_context` | Forward context translation | Translates `cudagraph_runtime_mode` to `aclgraph_runtime_mode`, strips GPU-only kwargs (`slot_mapping`, `is_padding`), sets `model_instance`, and calls `set_ascend_forward_context` |
| `initialize_kv_cache` | KV cache setup and transfer binding | Wraps `maybe_create_adaptive_verification_manager` for kwargs compatibility, delegates to `NPUModelRunner.initialize_kv_cache`, and binds `_omni_kv_caches_for_transfer` |
| `_close_omni_aux_output` | Cleanup hook | No-op (V1 aux-output streams are not used) |

### NPUOmniARModelRunner (`npu_omni_model_runner.py`)

| Method | Description | Ascend / Omni Integration |
| --- | --- | --- |
| `__init__` | Scheduler Ngram flag setup | Initializes `self._scheduler_ngram = use_scheduler_ngram(self.vllm_config)` |
| `prepare_inputs` | Ngram draft upload | Uploads scheduler-provided spec decode tokens via `async_tensor_h2d` when `_scheduler_ngram` is enabled |
| `_can_skip_spec_cpu_length_sync` | Spec decode length sync guard | Skips CPU length sync when scheduler Ngram supplies rejection-adjusted lengths |
| `_propose_draft_tokens` | Draft proposal override | Returns empty runner drafts when scheduler Ngram owns drafting |
| `initialize_kv_cache` | Ngram graph & prefix-cache init | Configures `num_speculative_tokens_per_batch_size` for capture, calls `_extend_thinker_graphs()` when enabled, and runs `_init_omni_prefix_cache` |
| `_extend_thinker_graphs` | FA3 Ngram single-token graphs | Adds B2/B4/B8 single-token graphs via `add_ngram_single_token_graphs` and updates `capture_sizes` when supported by `vllm_ascend` |
| `load_model` | Model and model-state load | Delegates to `OmniGPUModelRunner.load_model` and verifies `self.model_state.uses_ascend_attn_metadata` |

### NPUGenerationModelRunnerV2 (`npu_generation_model_runner.py`)

`NPUGenerationModelRunnerV2` is a thin composition of `(NPUOmniV2RunnerMixin, OmniGenerationModelRunner, NPUModelRunner)`. Execution, async-chunk updates, and synchronous host output materialization come from `OmniGenerationModelRunner`; Ascend batch/context overrides come from `NPUOmniV2RunnerMixin` and `NPUModelRunner`.

## Upgrade Workflow

### Step 1: Preparation

1. **Identify target versions** (use `gh` CLI to check):
   - Use `vllm-omni` `main` branch
   - Check the target `vllm` and `vllm-ascend` versions/commits

2. **Check GPU-side runner changes**:

   ```bash
   cd /root/vllm-workspace/vllm-omni
   git log --oneline --since="<last-sync-date>" -- vllm_omni/worker/
   ```

3. **Read latest `vllm-ascend` MRv2 runner code**:
   - Inspect `/root/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_runner.py`, `input_batch.py`, `aclgraph_utils.py`, and `model_states/`
   - Check signature and MRO compatibility with `vllm_omni/worker/omni_model_runner.py`, `omni_ar_model_runner.py`, and `omni_generation_model_runner.py`

### Step 2: Audit NPU Overrides and Compatibility Shims

Review every override and compatibility helper in `vllm_omni/platforms/npu/worker/npu_omni_model_runner.py`, `npu_generation_model_runner.py`, and `vllm_omni/platforms/npu/models/`:

1. Verify `_bound_kv_caches_for_transfer`, `_install_pcp_partition_stub`, `_install_v2_moe_comm_context`, and `_default_ascend_decode_graph_flag` against the new `vllm-ascend` internals.
2. Remove shims that upstream `vllm-ascend` now handles natively, and keep fallbacks only where version skew still exists.

### Step 3: Update `NPUOmniV2RunnerMixin`

1. **Check `prepare_inputs` and `_make_dummy_input_batch`**:
   - Confirm signatures match `NPUModelRunner.prepare_inputs` and `AscendInputBatch.make_dummy`.
2. **Check `_forward_context`**:
   - Confirm `set_ascend_forward_context` parameter names (`aclgraph_runtime_mode`, `model_instance`, etc.).
3. **Check `initialize_kv_cache`**:
   - Verify `NPUModelRunner.initialize_kv_cache` signature, `maybe_create_adaptive_verification_manager` kwargs compatibility, and flat K/V cache binding in `_bound_kv_caches_for_transfer`.

### Step 4: Update `NPUOmniARModelRunner` and `NPUOmniModelState`

1. **Check `load_model` and model states**:
   - Verify `NPUOmniModelState` and `NPUQwen3OmniModelState` remain compatible with `AscendModelState` and `OmniModelState`, and still expose `uses_ascend_attn_metadata`.
2. **Check scheduler Ngram and graph extensions**:
   - Verify `prepare_inputs`, `_can_skip_spec_cpu_length_sync`, `_propose_draft_tokens`, `initialize_kv_cache`, and `_extend_thinker_graphs` against `vllm_ascend.worker.v2` graph capture APIs.
3. **Check MRv2 stage-output prefix cache**:
   - Verify `_init_omni_prefix_cache` still runs after KV cache initialization with the right `is_profiling` flag.

### Step 5: Verify `NPUGenerationModelRunnerV2`

1. Confirm the MRO `(NPUOmniV2RunnerMixin, OmniGenerationModelRunner, NPUModelRunner)` still resolves `prepare_inputs`, `_forward_context`, `initialize_kv_cache`, `execute_model`, and `sample_tokens` cleanly without needing extra overrides.

### Step 6: Update Imports

Check and update imports in `npu_omni_model_runner.py` and `npu_generation_model_runner.py`:

```python
# vllm-ascend MRv2 imports
from vllm_ascend.worker.v2 import model_runner as ascend_runner
from vllm_ascend.worker.v2.model_runner import NPUModelRunner

# Omni worker imports
from vllm_omni.worker.ngram_adapter import (
    add_ngram_single_token_graphs,
    scheduler_ngram_factory,
    use_scheduler_ngram,
)
from vllm_omni.worker.omni_ar_model_runner import OmniARModelRunner
from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner
from vllm_omni.worker.omni_model_runner import OmniGPUModelRunner
```

### Step 7: Sync GPU-Side Omni Changes

1. **Check recent GPU worker changes**:

   ```bash
   git diff <from-tag>..<to-tag> -- vllm_omni/worker/omni_model_runner.py
   git diff <from-tag>..<to-tag> -- vllm_omni/worker/omni_ar_model_runner.py
   git diff <from-tag>..<to-tag> -- vllm_omni/worker/omni_generation_model_runner.py
   ```

2. Verify any new hook or signature added on the GPU MRv2 runners works cleanly with `NPUOmniV2RunnerMixin` and `NPUOmniModelState`.

### Step 8: Validation

1. **Run syntax check and unit tests**:

   ```bash
   cd /root/vllm-workspace/vllm-omni
   python -m py_compile vllm_omni/platforms/npu/worker/npu_omni_model_runner.py
   python -m py_compile vllm_omni/platforms/npu/worker/npu_generation_model_runner.py
   pytest -q tests/platforms/npu/
   ```

2. **Run import test** (in an environment with `vllm_ascend` installed):

   ```bash
   python -c "from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniV2RunnerMixin, NPUOmniARModelRunner; from vllm_omni.platforms.npu.worker.npu_generation_model_runner import NPUGenerationModelRunnerV2"
   ```

3. **Run NPU model serving test** (on Ascend hardware):

   ```bash
   vllm serve <model-path> --trust-remote-code
   ```

## Common Pitfalls

### 1. Forward Context Differences

- GPU uses `set_forward_context` with `cudagraph_runtime_mode`
- NPU translates to `set_ascend_forward_context` with `aclgraph_runtime_mode` and drops GPU-only kwargs (`slot_mapping`, `is_padding`)

### 2. MRO and Cooperative Initialization

- `NPUOmniARModelRunner` and `NPUGenerationModelRunnerV2` compose `(NPUOmniV2RunnerMixin, Omni*ModelRunner, NPUModelRunner)`
- Watch for signature drift in `prepare_inputs`, `initialize_kv_cache`, and `_make_dummy_input_batch` between `vllm` and `vllm-ascend`

### 3. KV Cache Binding Layout

- Ascend MRv2's flat page-copy buffer list stores K and V separately; `_bound_kv_caches_for_transfer` must keep one logical attention layer per exported cache entry

### 4. Attention Metadata & Model States

- `NPUOmniARModelRunner.load_model` enforces `self.model_state.uses_ascend_attn_metadata`
- Verify `NPUOmniModelState` and `NPUQwen3OmniModelState` stay aligned with `vllm_ascend.worker.v2.model_states.default.AscendModelState`

### 5. Graph Capture & Ngram Verification

- `vllm-ascend` may change internal `cudagraph_manager` / `aclgraph_utils` helpers (e.g., `collect_sorted_captured_token_sizes`); keep optional imports guarded cleanly

## Checklist Before Commit

- [ ] MRO and method signatures match latest `vllm-ascend` `NPUModelRunner` (MRv2)
- [ ] `set_ascend_forward_context` kwargs translation (`aclgraph_runtime_mode`, `model_instance`) verified
- [ ] Compatibility shims audited and obsolete ones cleaned up
- [ ] `NPUOmniModelState` / `NPUQwen3OmniModelState` aligned with `AscendModelState`
- [ ] `initialize_kv_cache` preserves `_omni_kv_caches_for_transfer`, Ngram graph setup, and `_init_omni_prefix_cache`
- [ ] Type hints and `pre-commit` (`ruff`, `mypy`) pass
- [ ] `py_compile` and `tests/platforms/npu/` pass

## Reference Files for Comparison

When upgrading, keep these files open for reference:

1. **vllm-ascend NPUModelRunner**: `/root/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2/model_runner.py`
2. **vllm GPUModelRunner**: `/root/vllm-workspace/vllm/vllm/v1/worker/gpu/model_runner.py`
3. **vllm-omni OmniGPUModelRunner**: `/root/vllm-workspace/vllm-omni/vllm_omni/worker/omni_model_runner.py`
4. **vllm-omni OmniARModelRunner**: `/root/vllm-workspace/vllm-omni/vllm_omni/worker/omni_ar_model_runner.py`
5. **vllm-omni OmniGenerationModelRunner**: `/root/vllm-workspace/vllm-omni/vllm_omni/worker/omni_generation_model_runner.py`
