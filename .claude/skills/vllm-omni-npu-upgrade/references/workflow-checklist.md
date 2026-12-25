# NPU Model Runner Upgrade Workflow Checklist

> **Note**: On Model Runner V2, NPU runners inherit core Omni execution from `vllm_omni/worker/` and override only Ascend-specific hooks. Always verify method signatures and MRO directly against the current `vllm_omni/platforms/npu/worker/` and `vllm_ascend/worker/v2/` sources.

## Pre-Upgrade Preparation

### 1. Version Information

- [ ] Identify current vllm-omni version: `_________`
- [ ] Identify target vllm-ascend version: `_________`
- [ ] Identify target vllm version: `_________`
- [ ] Last sync date for GPU worker changes: `_________`

### 2. Gather Git History

```bash
# GPU-side omni changes since last sync
cd /root/vllm-workspace/vllm-omni
git log --oneline --since="YYYY-MM-DD" -- vllm_omni/worker/

# vllm-ascend NPUModelRunner changes
cd /root/vllm-workspace/vllm-ascend
git log --oneline <from-tag>..<to-tag> -- vllm_ascend/worker/v2/
```

### 3. Backup Current Files

- [ ] Create backup of current NPU runners:

  ```bash
  cp -r vllm_omni/platforms/npu/worker vllm_omni/platforms/npu/worker.backup
  ```

---

## `NPUOmniV2RunnerMixin` (`npu_omni_model_runner.py`)

### Read and Understand (`NPUOmniV2RunnerMixin`)

- [ ] Read current `vllm_omni/platforms/npu/worker/npu_omni_model_runner.py`
- [ ] Read latest `vllm_ascend/worker/v2/model_runner.py` and `input_batch.py`
- [ ] Read latest `vllm_omni/worker/omni_model_runner.py`

### Method: `__init__` and Compatibility Shims

- [ ] Verify `_default_ascend_decode_graph_flag`, `_install_pcp_partition_stub`, and `_install_v2_moe_comm_context` against the target `vllm-ascend`
- [ ] Remove shims that are no longer needed upstream

### Method: `prepare_inputs` and `_make_dummy_input_batch`

- [ ] Verify `NPUModelRunner.prepare_inputs` signature (`scheduler_output`, `batch_req_state`, `batch_desc`, `num_active_loras`)
- [ ] Verify `AscendInputBatch.make_dummy` signature and `self.input_buffers` usage

### Method: `_forward_context`

- [ ] Verify `cudagraph_runtime_mode` -> `aclgraph_runtime_mode` translation
- [ ] Verify GPU-only kwargs (`slot_mapping`, `is_padding`) are stripped and `model_instance` is passed to `set_ascend_forward_context`

### Method: `initialize_kv_cache`

- [ ] Verify `NPUModelRunner.initialize_kv_cache` signature and `maybe_create_adaptive_verification_manager` kwargs guard
- [ ] Verify `_bound_kv_caches_for_transfer` still exports one logical attention layer per entry for flat K/V page-copy buffers

### Imports (`NPUOmniV2RunnerMixin`)

- [ ] Update `vllm_ascend.worker.v2` imports to latest paths
- [ ] Verify `vllm_omni.worker.*` imports are clean and remove any deprecated imports

---

## `NPUOmniARModelRunner` (`npu_omni_model_runner.py`)

### Read and Understand (`NPUOmniARModelRunner`)

- [ ] Read `NPUOmniARModelRunner` in `npu_omni_model_runner.py`
- [ ] Read latest `vllm_omni/worker/omni_ar_model_runner.py` and `vllm_omni/worker/ngram_adapter.py`
- [ ] Read `vllm_omni/platforms/npu/models/omni_model_state.py` and `qwen3_omni_model_state.py`

### Method: `load_model`

- [ ] Verify `OmniGPUModelRunner.load_model` delegation
- [ ] Verify `self.model_state.uses_ascend_attn_metadata` guard and `NPUOmniModelState` / `NPUQwen3OmniModelState` compatibility with `AscendModelState`

### Scheduler Ngram Overrides

- [ ] Verify `__init__` sets `self._scheduler_ngram = use_scheduler_ngram(self.vllm_config)`
- [ ] Verify `prepare_inputs` H2D upload of `scheduler_output.scheduled_spec_decode_tokens`
- [ ] Verify `_can_skip_spec_cpu_length_sync` and `_propose_draft_tokens`

### Method: `initialize_kv_cache` and `_extend_thinker_graphs`

- [ ] Verify `num_speculative_tokens_per_batch_size` capture setup when `_scheduler_ngram` is enabled
- [ ] Verify `_extend_thinker_graphs` and `vllm_ascend.worker.v2.aclgraph_utils` optional import guard
- [ ] Verify `_init_omni_prefix_cache(is_profiling=...)` runs after KV cache initialization

---

## `NPUGenerationModelRunnerV2` (`npu_generation_model_runner.py`)

### Read and Understand (`NPUGenerationModelRunnerV2`)

- [ ] Read current `vllm_omni/platforms/npu/worker/npu_generation_model_runner.py`
- [ ] Read latest `vllm_omni/worker/omni_generation_model_runner.py`

### Composition and MRO Check

- [ ] Verify `(NPUOmniV2RunnerMixin, OmniGenerationModelRunner, NPUModelRunner)` MRO resolves `prepare_inputs`, `_forward_context`, `initialize_kv_cache`, `execute_model`, and `sample_tokens` cleanly
- [ ] Verify synchronous host output materialization and async-chunk slot lifecycle remain intact without unnecessary NPU-only duplication

---

## Post-Upgrade Validation

### Syntax Validation

- [ ] `python -m py_compile vllm_omni/platforms/npu/worker/npu_omni_model_runner.py`
- [ ] `python -m py_compile vllm_omni/platforms/npu/worker/npu_generation_model_runner.py`

### Import and Unit Test Validation

- [ ] `python -c "from vllm_omni.platforms.npu.worker.npu_omni_model_runner import NPUOmniV2RunnerMixin, NPUOmniARModelRunner"`
- [ ] `python -c "from vllm_omni.platforms.npu.worker.npu_generation_model_runner import NPUGenerationModelRunnerV2"`
- [ ] `pytest -q tests/platforms/npu/`

### Code Review

- [ ] `set_ascend_forward_context` parameter names match (`aclgraph_runtime_mode`, `model_instance`)
- [ ] No stale V1 runner imports or obsolete shims left behind
- [ ] `pre-commit` (`ruff`, `ruff-format`, `mypy`) passes cleanly

---

## Git Commit

### Commit Message Template

```text
[NPU] Upgrade model runners to align with vllm-ascend vX.Y.Z

- Align NPUOmniV2RunnerMixin and NPUOmniARModelRunner with latest NPUModelRunner (MRv2)
- Verify NPUGenerationModelRunnerV2 composition and NPU model states
- Sync GPU-side omni worker changes from vX.Y.Z

Changes from vllm-ascend:
- <list key changes>

Changes synced from GPU:
- <list key GPU-side omni changes>
```

### Files to Stage

- [ ] `vllm_omni/platforms/npu/worker/npu_omni_model_runner.py`
- [ ] `vllm_omni/platforms/npu/worker/npu_generation_model_runner.py`
- [ ] Any modified files under `vllm_omni/platforms/npu/models/` or `tests/platforms/npu/`

---

## Troubleshooting

### Import Errors

- Check if `vllm_ascend.worker.v2` module paths have changed
- Verify `PYTHONPATH` includes both `vllm-ascend` and `vllm-omni`

### Type / Signature Errors

- Check MRO method signatures between `Omni*ModelRunner` (`vllm_omni/worker/`) and `NPUModelRunner` (`vllm_ascend/worker/v2/`)

### Runtime Errors

- Enable debug logging: `export VLLM_LOGGING_LEVEL=DEBUG`
- Check graph capture issues: try `--enforce-eager`
- Check Ascend attention metadata errors: verify `self.model_state.uses_ascend_attn_metadata`

### Performance Regression

- Compare with previous version on the same model
- Verify ACLGraph capture and Ngram single-token graph registration (`_extend_thinker_graphs`)
- Verify SP/EP configurations and prefix-cache initialization logs
