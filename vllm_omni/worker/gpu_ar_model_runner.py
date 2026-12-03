# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""AR GPU Model Runner for vLLM-Omni.

Exposes per-request hidden representations via ModelRunnerOutput.pooler_output
and also outputs sampled tokens.
"""

from __future__ import annotations

import gc
from collections.abc import Callable, Sequence
from contextlib import nullcontext
from copy import copy
from dataclasses import replace
from typing import Any, NamedTuple, cast

import numpy as np
import torch
from vllm.config import CUDAGraphMode
from vllm.distributed.ec_transfer import get_ec_transfer, has_ec_transfer
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.parallel_state import get_pp_group, get_tp_group
from vllm.forward_context import set_forward_context
from vllm.logger import init_logger
from vllm.sequence import IntermediateTensors
from vllm.utils.mem_utils import format_gib
from vllm.utils.platform_utils import is_pin_memory_available
from vllm.v1.core.sched.output import GrammarOutput, SchedulerOutput
from vllm.v1.outputs import EMPTY_MODEL_RUNNER_OUTPUT, AsyncModelRunnerOutput, make_empty_encoder_model_runner_output
from vllm.v1.spec_decode.dflash import DFlashProposer
from vllm.v1.spec_decode.draft_model import DraftModelProposer
from vllm.v1.spec_decode.eagle import EagleProposer
from vllm.v1.spec_decode.extract_hidden_states import ExtractHiddenStatesProposer
from vllm.v1.spec_decode.gemma4 import Gemma4Proposer
from vllm.v1.structured_output.utils import apply_grammar_bitmask
from vllm.v1.utils import record_function_or_nullcontext
from vllm.v1.worker.gpu_model_runner import (
    AsyncGPUModelRunnerOutput,
)
from vllm.v1.worker.ubatch_utils import maybe_create_ubatch_slices

from vllm_omni.distributed.omni_connectors.kv_transfer_manager import OmniKVTransferManager
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRunnerMixin
from vllm_omni.outputs import OmniModelRunnerOutput
from vllm_omni.platforms import current_omni_platform
from vllm_omni.utils.device_copy import HostCopyBatch, index_to_device
from vllm_omni.worker.async_omni_output import (
    AsyncOmniOutputRunnerMixin,
    OmniAsyncGPUModelRunnerOutput,
    _clone_accel_tensor_payload,
)
from vllm_omni.worker.gpu_model_runner import OmniGPUModelRunner
from vllm_omni.worker.lmcache_model_runner_mixin import LMCacheHiddenStateMixin
from vllm_omni.worker.mamba_prefix_cache import prepare_mamba_prefix_cache
from vllm_omni.worker.omni_connector_model_runner_mixin import (
    OmniConnectorModelRunnerMixin,
    needs_omni_connector,
)
from vllm_omni.worker.runner_assisted_metadata import RunnerAssistedFullAttentionMetadataRequest
from vllm_omni.worker.sampling_utils import (
    call_model_sampler,
    clamp_prompt_ids_to_penalty_padding,
    sanitize_min_tokens_stop_ids,
)

_clone_cuda_tensor_payload = _clone_accel_tensor_payload

logger = init_logger(__name__)


class ExecuteModelState(NamedTuple):
    scheduler_output: SchedulerOutput
    logits: torch.Tensor | None
    spec_decode_metadata: Any
    spec_decode_common_attn_metadata: Any
    hidden_states: torch.Tensor
    # OMNI: device view of the scheduled rows for prefix-cache opt-out models;
    # sample_tokens moves it to host without syncing the forward.
    staged_hidden_states: torch.Tensor | None
    sample_hidden_states: torch.Tensor
    aux_hidden_states: list[torch.Tensor] | None
    ec_connector_output: Any
    cudagraph_stats: Any
    # OMNI: multimodal_outputs field for omni-specific multimodal handling
    multimodal_outputs: Any
    # slot_mappings for attention/drafter (aligned with upstream v1 API)
    slot_mappings: dict[str, torch.Tensor] | list[dict[str, torch.Tensor]] | None = None
    # OMNI: prefix-cache step id; the step context saved under it must be
    # consumed exactly once (materialize or discard_step) in sample_tokens.
    prefix_cache_step_id: int | None = None


class GPUARModelRunner(
    LMCacheHiddenStateMixin,
    OmniGPUModelRunner,
    OmniConnectorModelRunnerMixin,
    DuplexSamplingRunnerMixin,
    AsyncOmniOutputRunnerMixin,
):
    """Autoregressive GPU model runner that returns hidden states per request.

    Follows the v0.12 two-phase execute/sample flow from GPUModelRunner, and
    reuses Omni hooks for additional_information / multimodal outputs. This
    class only overrides sample_tokens to expose hidden states + multimodal
    outputs per request while keeping Async output semantics.
    """

    kv_extracted_req_ids: list[str] | None
    talker_mtp: Any
    # Coalesce decode steps into the prefix-cache block before writing.
    _prefix_cache_coalesce_decode = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # vLLM 0.28+ no longer assigns this on GPUModelRunner.
        if not hasattr(self, "calculate_kv_scales"):
            self.calculate_kv_scales = bool(getattr(self.cache_config, "calculate_kv_scales", False))
        self.kv_extracted_req_ids = None
        self.input_ids = self._make_buffer(self.max_num_tokens, dtype=torch.int32)
        # each model stage has their own hidden size
        self.hidden_size = self.model_config.hf_text_config.hidden_size
        # The width of embeddings received by this stage. It can differ from
        # the stage's internal hidden size (e.g., Qwen2.5-Omni Talker receives
        # 3584-wide Thinker states and projects them to a 896-wide hidden state).
        self.inputs_embeds_size = self.model_config.get_inputs_embeds_size()
        self.inputs_embeds = self._make_buffer(
            self.max_num_tokens,
            self.inputs_embeds_size,
            dtype=self.dtype,
            numpy=False,
        )
        # Initialize KV cache manager (preserve vllm_config fallback behavior)
        self.kv_transfer_manager = OmniKVTransferManager.from_vllm_config(self.vllm_config, self.model_config)
        self._async_chunk = getattr(self.model_config, "async_chunk", False)
        # Connector init is derived from pipeline capabilities and active
        # producer/KV/connector configuration. A stage needs it when it is:
        # - a full-payload consumer, or
        # - a producer (custom_process_next_stage_input_func is set, meaning
        #   it sends inter-stage data to a downstream consumer via connector), or
        # - explicitly configured with a connector role via stage_connector_config.
        if needs_omni_connector(self.model_config):
            self.init_omni_connectors(
                model_config=self.model_config,
                kv_transfer_manager=self.kv_transfer_manager,
            )
        self._downstream_payload_cache: dict[str, bool] = {}
        self._init_duplex_sampling_state()

    def load_model(self, *args, **kwargs) -> None:
        super().load_model(*args, **kwargs)
        self._resolve_duplex_sampling_hook(force=True)

    def _make_buffer(self, *size, dtype, numpy=True):
        # Prevent ray from pinning the buffer due to large size
        from vllm_omni.distributed.ray_utils.utils import (
            calculate_total_bytes,
            maybe_disable_pin_memory_for_ray,
        )

        total_bytes = calculate_total_bytes(size, dtype)

        # Use the context manager to temporarily disable pinning if needed
        with maybe_disable_pin_memory_for_ray(self, total_bytes):
            return super()._make_buffer(*size, dtype=dtype, numpy=numpy)

    def _build_model_sampler_output_token_ids(self) -> list[list[int]]:
        """Build decoded-token history for custom model samplers.

        vLLM only populates sampling_metadata.output_token_ids when penalties or
        logits processors require it. CosyVoice3's custom RAS sampler also
        depends on this history, so we reconstruct it directly from the input
        batch for prefer_model_sampler models.
        """
        req_output_token_ids = getattr(self.input_batch, "req_output_token_ids", [])
        req_ids = list(getattr(self.input_batch, "req_ids", []))
        output_token_ids = [list(req_output_token_ids[idx] or []) for idx in range(len(req_ids))]

        sampled_token_ids_cpu = getattr(self.input_batch, "sampled_token_ids_cpu", None)
        async_copy_ready_event = getattr(self.input_batch, "async_copy_ready_event", None)
        prev_req_id_to_index = getattr(self.input_batch, "prev_req_id_to_index", None)
        if sampled_token_ids_cpu is None or not output_token_ids or prev_req_id_to_index is None:
            return output_token_ids

        sampled_token_ids: list[list[int]] | None = None
        for index, req_id in enumerate(req_ids):
            prev_index = prev_req_id_to_index.get(req_id)
            if prev_index is None:
                continue
            req_history = output_token_ids[index]
            if not req_history or req_history[-1] != -1:
                continue
            if sampled_token_ids is None:
                assert async_copy_ready_event is not None
                async_copy_ready_event.synchronize()
                sampled_token_ids = sampled_token_ids_cpu.tolist()
            new_ids = list(sampled_token_ids[prev_index])
            if not new_ids:
                continue
            num_sampled_ids = len(new_ids) if new_ids[-1] != -1 else new_ids.index(-1)
            first_placeholder = req_history.index(-1)
            num_placeholders = len(req_history) - first_placeholder
            num_to_replace = min(num_sampled_ids, num_placeholders)
            req_history[first_placeholder : first_placeholder + num_to_replace] = new_ids[:num_to_replace]

        for index, req_history in enumerate(output_token_ids):
            if -1 in req_history:
                output_token_ids[index] = req_history[: req_history.index(-1)]

        return output_token_ids

    def _sampling_metadata_for_model_sampler(self, sampling_metadata):
        if getattr(self.model, "skips_model_sampler_output_token_history", False):
            return sampling_metadata
        output_token_ids = self._build_model_sampler_output_token_ids()
        if output_token_ids != sampling_metadata.output_token_ids:
            return replace(sampling_metadata, output_token_ids=output_token_ids)
        return sampling_metadata

    def _update_states(self, scheduler_output: SchedulerOutput) -> Callable | None:
        deferred_state_corrections_fn = super()._update_states(scheduler_output)
        self._update_duplex_sampling_states(scheduler_output)
        self._maybe_apply_duplex_window_reanchor(scheduler_output)
        return deferred_state_corrections_fn

    def _maybe_apply_duplex_window_reanchor(self, scheduler_output: SchedulerOutput | None = None) -> None:
        """Apply in-place KV reanchor and rotation on worker before model forward."""
        reanchor_hook = getattr(getattr(self, "model", None), "apply_duplex_kv_reanchor", None)
        if callable(reanchor_hook):
            try:
                reanchor_hook(self, scheduler_output=scheduler_output)
            except TypeError:
                reanchor_hook(self)
            return

        helper = getattr(self, "_duplex_window_helper", None)
        if helper is not None and hasattr(helper, "maybe_apply_reanchor"):
            try:
                helper.maybe_apply_reanchor(self, scheduler_output=scheduler_output)
            except TypeError:
                helper.maybe_apply_reanchor(self)
            return

        # Fallback for dynamic runner inspection without hardcoding model classes
        if not hasattr(self, "input_batch") or self.input_batch is None:
            return
        num_reqs = getattr(self.input_batch, "num_reqs", 0)
        req_ids = self.input_batch.req_ids[:num_reqs]
        has_reanchor = False
        for req_id in req_ids:
            info = self.model_intermediate_buffer.get(req_id)
            if isinstance(info, dict) and isinstance(info.get("duplex"), dict):
                if "stage0_reanchor" in info["duplex"]:
                    has_reanchor = True
                    break
        if not has_reanchor:
            return

        model_module = getattr(getattr(self, "model", None), "__module__", "")
        if "minicpmo_4_5" in model_module:
            from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import (
                MiniCPMO45DuplexWorkerHelper,
            )

            MiniCPMO45DuplexWorkerHelper.maybe_apply_reanchor(self, scheduler_output=scheduler_output)

    def _maybe_apply_stage0_reanchor(self) -> None:
        """Backward-compatible alias for _maybe_apply_duplex_window_reanchor."""
        self._maybe_apply_duplex_window_reanchor()

    def capture_model(self) -> int:
        result = super().capture_model()
        if not self._has_talker_mtp_graphs():
            return result
        torch.accelerator.synchronize()
        free_before = torch.accelerator.get_memory_info()[0]
        self._capture_talker_mtp_graphs()
        torch.accelerator.synchronize()
        # Report the MTP pool with the rest so the worker compares it against
        # profile_cudagraph_memory(), which includes it.
        return result + max(free_before - torch.accelerator.get_memory_info()[0], 0)

    def _has_talker_mtp_graphs(self) -> bool:
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        return bool(self.has_talker_mtp) and isinstance(self.talker_mtp, CUDAGraphWrapper)

    @torch.inference_mode()
    def profile_cudagraph_memory(self) -> int:
        # Upstream captures the dispatcher's graphs. For models with a talker,
        # _dummy_run also runs talker_mtp, so the FULL sizes include its graphs;
        # capture_model() adds the remaining sizes afterwards. Measure those.
        return super().profile_cudagraph_memory() + self._profile_talker_mtp_graph_memory()

    def _profile_talker_mtp_graph_memory(self) -> int:
        """Capture the talker MTP graphs into a throwaway pool and return their size.

        The capture needs the dispatcher keys that only exist while a KV cache
        is initialized, so this opens its own minimal profiling KV cache and
        tears it down the way upstream ``profile_cudagraph_memory`` does.

        At runtime the MTP graphs share the global graph pool with the decoder
        graphs, so adding this separate-pool size to upstream's estimate is an
        upper bound: the reserve exceeds the actual pool by whatever the two
        would share.
        """
        from vllm.compilation.counter import compilation_counter
        from vllm.config import set_current_vllm_config

        if not self._has_talker_mtp_graphs():
            return 0

        wrapper = self.talker_mtp
        original_pool = wrapper.graph_pool
        saved_num_cudagraph_captured = compilation_counter.num_cudagraph_captured
        with set_current_vllm_config(self.vllm_config):
            self._init_minimal_kv_cache_for_profiling()
        try:
            wrapper.graph_pool = current_omni_platform.graph_pool_handle()
            torch.accelerator.synchronize()
            torch.accelerator.empty_cache()
            free_before = torch.accelerator.get_memory_info()[0]
            self._capture_talker_mtp_graphs(skip_full=self._talker_mtp_runs_in_dummy_run())
            torch.accelerator.synchronize()
            estimate = max(free_before - torch.accelerator.get_memory_info()[0], 0)
        finally:
            wrapper.clear_graphs()
            wrapper.graph_pool = original_pool
            compilation_counter.num_cudagraph_captured = saved_num_cudagraph_captured
            for key_set in self.cudagraph_dispatcher.cudagraph_keys.values():
                key_set.clear()
            self.cudagraph_dispatcher.keys_initialized = False
            self._cleanup_profiling_kv_cache()
            torch.accelerator.empty_cache()
        logger.info("Estimated talker MTP CUDA graph memory: %s GiB", format_gib(estimate))
        return estimate

    def shutdown(self) -> None:
        """Release omni-specific GPU resources before upstream shutdown.

        Order of operations (must match upstream's expectation):
          1. Unfreeze Python GC so model weights are collected immediately
             when self.model is set to None (upstream Worker.init_device
             calls gc.freeze() / freeze_gc_heap()).
          2. Destroy omni-specific CUDA graphs (talker MTP) so references to
             model parameters are released before self.model = None.
          3. Clear GPU-side buffers (input_ids, inputs_embeds) and per-request
             caches that may hold GPU tensor references.
          4. Call CUDAGraphWrapper.clear_all_graphs() unconditionally (not just
             on ROCm) to ensure all CUDA graphs including talker MTP are
             released before model weight teardown.
          5. Call BreakableCUDAGraphWrapper.clear_all_graphs() as well, to
             match the upstream ROCm-only pattern but also protect CUDA.
          6. Delegate to upstream GPUModelRunner.shutdown() which sets
             self.model = None, clears KV caches, resets workspace, etc.

        This prevents abrupt GPU memory release during EngineCore subprocess
        exit that can trigger GPU OOM signals when the parent process
        concurrently cleans up its own GPU state.
        """
        # 1. Unfreeze GC so model weights and GPU tensors are collected
        #    immediately when references are dropped (upstream Worker.shutdown
        #    also does this before any teardown).
        gc.unfreeze()

        # 2. Destroy talker MTP CUDA graph wrapper to release captured graphs.
        if getattr(self, "talker_mtp", None) is not None:
            self.talker_mtp = None
        self.has_talker_mtp = False

        # 3. Clear GPU-side buffers (small tensors, but every MiB helps).
        if hasattr(self, "input_ids") and self.input_ids is not None:
            self.input_ids = None
        if hasattr(self, "inputs_embeds") and self.inputs_embeds is not None:
            self.inputs_embeds = None

        # 4. Clear per-request caches that may hold GPU tensor references.
        if hasattr(self, "_downstream_payload_cache"):
            self._downstream_payload_cache.clear()
        if hasattr(self, "model_intermediate_buffer"):
            self.model_intermediate_buffer.clear()
        self._clear_duplex_sampling()

        # 5. Release all CUDA graphs unconditionally (upstream only does this
        #    on ROCm; on CUDA the graphs are only freed by Python GC during
        #    interpreter shutdown, which is too late to prevent memory spikes).
        from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
        from vllm.compilation.cuda_graph import CUDAGraphWrapper

        CUDAGraphWrapper.clear_all_graphs()
        BreakableCUDAGraphWrapper.clear_all_graphs()

        # 6. Stop the prefix-cache committer before the CUDA context and the
        # tensors it copies from are torn down.
        self._shutdown_omni_prefix_cache()

        # 7. Drop the bound model method cached by load_model so it does not
        #    keep the model alive after upstream sets self.model = None.
        self._sampled_token_ids_cpu_override = None

        # 8. Delegate to upstream shutdown (model = None, KV caches, workspace).
        super().shutdown()

    def _capture_talker_mtp_graphs(self, skip_full: bool = False) -> None:
        """Capture the talker MTP graph for every capture size.

        ``skip_full`` leaves out the sizes that dispatch to FULL graphs, which
        ``_dummy_run`` captures with the decoder. Sizes whose graph already
        exists are not run again.
        """
        if not self._has_talker_mtp_graphs():
            return

        from vllm.compilation.monitor import set_cudagraph_capturing_enabled
        from vllm.distributed.parallel_state import graph_capture

        capture_sizes = self.compilation_config.cudagraph_capture_sizes
        num_warmups = self.compilation_config.cudagraph_num_of_warmups
        capture_sizes = sorted(capture_sizes, reverse=True)
        logger.info("Capturing talker_mtp graphs for sizes %s", capture_sizes)

        entries = self.talker_mtp.concrete_cudagraph_entries
        captured = 0
        existing = 0
        # FULL sizes the profiling pass left to _dummy_run but that it did not
        # capture, so the KV cache budget does not include them.
        unbudgeted: list[int] = []
        set_cudagraph_capturing_enabled(True)
        try:
            with torch.inference_mode(), graph_capture(device=self.device):
                for bsz in capture_sizes:
                    runtime_mode, batch_desc, _, _, _ = self._determine_batch_execution_and_padding(
                        num_tokens=bsz,
                        num_reqs=bsz,
                        num_scheduled_tokens_np=np.ones(bsz, dtype=np.int32),
                        max_num_scheduled_tokens=1,
                        use_cascade_attn=False,
                    )
                    if skip_full and runtime_mode == CUDAGraphMode.FULL:
                        continue
                    if batch_desc in entries:
                        existing += 1
                        continue
                    if runtime_mode == CUDAGraphMode.FULL and self._talker_mtp_runs_in_dummy_run():
                        unbudgeted.append(bsz)
                    n = batch_desc.num_tokens
                    ids = self.talker_mtp_input_ids.gpu[:n]
                    emb = self.talker_mtp_inputs_embeds.gpu[:n]
                    hid = self.last_talker_hidden.gpu[:n]
                    ts = self.text_step.gpu[:n]

                    for _ in range(num_warmups):
                        with set_forward_context(
                            None,
                            self.vllm_config,
                            cudagraph_runtime_mode=CUDAGraphMode.NONE,
                            batch_descriptor=batch_desc,
                        ):
                            self.talker_mtp(ids, emb, hid, ts)

                    with set_forward_context(
                        None,
                        self.vllm_config,
                        cudagraph_runtime_mode=CUDAGraphMode.FULL,
                        batch_descriptor=batch_desc,
                    ):
                        self.talker_mtp(ids, emb, hid, ts)
                    torch.accelerator.synchronize()
                    captured += 1

            logger.info("Captured talker_mtp graphs for %d sizes (%d already captured)", captured, existing)
            if unbudgeted:
                logger.warning(
                    "talker_mtp graphs for FULL sizes %s were not captured with the decoder graphs; "
                    "the KV cache budget does not include them",
                    unbudgeted,
                )
        except RuntimeError as e:
            raise RuntimeError(
                f"talker_mtp graph capture failed for a model that declared talker_mtp_graph_safe=True: {e}"
            ) from e
        finally:
            set_cudagraph_capturing_enabled(False)

    def _get_runner_assisted_full_attention_metadata_request(
        self,
        *,
        req_ids: Sequence[str],
        num_reqs: int,
        num_reqs_padded: int,
        num_scheduled_tokens_np: np.ndarray,
        num_computed_tokens_cpu: torch.Tensor | np.ndarray,
        max_num_scheduled_tokens: int,
    ) -> RunnerAssistedFullAttentionMetadataRequest | None:
        # Models without this hook keep the normal runner path. VoxCPM2 uses
        # it to ask the runner for padded FULL attention metadata while keeping
        # graph policy and lifecycle in the model layer.
        hook = getattr(self.model, "get_runner_assisted_full_attention_metadata_request", None)
        if not callable(hook):
            return None
        num_computed_tokens = num_computed_tokens_cpu
        if hasattr(num_computed_tokens, "numpy"):
            num_computed_tokens = num_computed_tokens.numpy()
        request = hook(
            req_ids=req_ids,
            num_reqs=num_reqs,
            num_scheduled_tokens=num_scheduled_tokens_np[:num_reqs],
            num_computed_tokens=num_computed_tokens,
            max_num_scheduled_tokens=max_num_scheduled_tokens,
        )
        if request is None:
            return None
        if not isinstance(request, RunnerAssistedFullAttentionMetadataRequest):
            raise TypeError(
                "runner-assisted full attention metadata hook must return "
                "RunnerAssistedFullAttentionMetadataRequest or None, got "
                f"{type(request).__name__}"
            )
        padded_num_reqs = max(
            num_reqs_padded,
            min(int(request.num_reqs_padded), self.scheduler_config.max_num_seqs),
        )
        return RunnerAssistedFullAttentionMetadataRequest(
            num_reqs_padded=padded_num_reqs,
            for_cudagraph_capture=bool(request.for_cudagraph_capture),
        )

    def _refresh_runner_assisted_full_attention_metadata_buffers(
        self,
        *,
        num_reqs: int,
        num_reqs_padded: int,
        num_scheduled_tokens_np: np.ndarray,
    ) -> None:
        num_computed_tokens = self.input_batch.num_computed_tokens_cpu[:num_reqs]
        if hasattr(num_computed_tokens, "numpy"):
            num_computed_tokens = num_computed_tokens.numpy()
        np.add(
            num_computed_tokens,
            num_scheduled_tokens_np,
            out=self.optimistic_seq_lens_cpu[:num_reqs].numpy(),
        )
        self.optimistic_seq_lens_cpu[num_reqs:num_reqs_padded].fill_(0)
        self.seq_lens.copy_(self.optimistic_seq_lens_cpu, non_blocking=True)

        cum_num_tokens = self._get_cumsum_and_arange(
            num_scheduled_tokens_np,
            self.query_pos.np,
        )
        self.query_start_loc.np[0] = 0
        self.query_start_loc.np[1 : num_reqs + 1] = cum_num_tokens
        self.query_start_loc.np[num_reqs + 1 : num_reqs_padded + 1].fill(cum_num_tokens[-1])
        self.query_start_loc.copy_to_gpu()

        self.input_batch.block_table.commit_block_table(num_reqs_padded)

    def _set_runner_assisted_full_attention_metadata_context(
        self,
        *,
        enabled: bool,
        num_reqs: int = 0,
    ) -> bool:
        hook = getattr(self.model, "set_runner_assisted_full_attention_metadata_context", None)
        if not callable(hook):
            return False
        hook(
            enabled=enabled,
            num_reqs=num_reqs,
        )
        return True

    def _merge_model_kv_transfer_metadata(
        self,
        finished_reqs: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, Any]]:
        """Merge model-provided KV-transfer metadata copy-on-write.

        The outer mapping is always new; a per-request dict is shallow-copied
        (with a fresh merged ``custom_metadata``) only when the model supplies
        metadata for it, and passes through unchanged otherwise.
        `scheduler_output` (and its per-request dicts) can be shared with the
        engine-core process, so nothing here mutates them — the ngram block
        in `execute_model` `replace()`-copies for exactly the same reason. The
        merged mapping is only consumed by
        `kv_transfer_manager.handle_finished_requests_kv_transfer`.
        """
        merged: dict[str, dict[str, Any]] = {}
        for req_id, data in finished_reqs.items():
            try:
                # NOTE: seq_len is the same as num_computed_tokens_cpu in current
                # async scheduling, since both exclude async placeholders. We use
                # seq_len since we control it, just in case upstream async scheduler
                # semantics change in the future.
                model_meta = self.model.get_kv_transfer_metadata(
                    req_id,
                    num_computed_tokens=data.get("seq_len"),
                )
            except Exception:
                # A swallowed failure here used to ship the KV transfer WITHOUT
                # the model's custom metadata and surface much later as a
                # corrupt/incomplete transfer on the consumer stage. Fail at
                # the point of the defect instead.
                logger.exception("Failed to get custom KV-transfer metadata from model for %s", req_id)
                raise
            if model_meta:
                data = {
                    **data,
                    "custom_metadata": {**(data.get("custom_metadata") or {}), **model_meta},
                }
            merged[req_id] = data
        return merged

    def _call_prepare_runner_inputs(
        self,
        prepare_runner_inputs: Callable[..., tuple[torch.Tensor, torch.Tensor]],
        *,
        req_ids: list[str],
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None,
        num_computed_tokens: np.ndarray,
        num_scheduled_tokens: np.ndarray,
        input_ids_buffer: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Keep opt-in request metadata outside captured model forwards."""
        if getattr(self.model, "accepts_runner_sampling_extra_args", False):
            return prepare_runner_inputs(
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                req_ids=req_ids,
                num_computed_tokens=num_computed_tokens,
                num_scheduled_tokens=num_scheduled_tokens,
                input_ids_buffer=input_ids_buffer,
                sampling_extra_args=[
                    params.extra_args if params and params.extra_args else {}
                    for params in (self.requests[rid].sampling_params for rid in req_ids)
                ],
                discard_mask=self.discard_request_mask.np[: len(req_ids)],
            )
        return prepare_runner_inputs(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            req_ids=req_ids,
            num_computed_tokens=num_computed_tokens,
            num_scheduled_tokens=num_scheduled_tokens,
            input_ids_buffer=input_ids_buffer,
        )

    @torch.inference_mode()
    def execute_model(
        self,
        scheduler_output: SchedulerOutput,
        intermediate_tensors: IntermediateTensors | None = None,
    ) -> OmniModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors | None:
        if self.execute_model_state is not None:  # type: ignore[has-type]
            raise RuntimeError("State error: sample_tokens() must be called after execute_model() returns None.")

        if not getattr(self, "_warmup_state_cleared", False):
            self._warmup_state_cleared = True
            if hasattr(self.model, "_clear_warmup_state"):
                self.model._clear_warmup_state()

        # Exactly once per real scheduler_output, before _update_states
        # (dummy/warmup runs never reach execute_model).
        self._prefix_cache_step_begin(scheduler_output)

        # [Omni] Handle KV transfer BEFORE updating states (which removes finished requests)
        finished_reqs = getattr(scheduler_output, "finished_requests_needing_kv_transfer", {})
        if finished_reqs and hasattr(self.model, "get_kv_transfer_metadata"):
            finished_reqs = self._merge_model_kv_transfer_metadata(finished_reqs)
        self.kv_extracted_req_ids = self.kv_transfer_manager.handle_finished_requests_kv_transfer(
            finished_reqs=finished_reqs,
            kv_caches=self.kv_caches,
            block_size=self.cache_config.block_size,
            cache_dtype=str(self.cache_config.cache_dtype),
            request_id_resolver=self._resolve_global_request_id,
        )

        if hasattr(self, "_omni_connector"):
            for request in getattr(scheduler_output, "pending_input_registrations", []):
                self.register_chunk_recv(request)
            self.recv_full_payload_inputs(scheduler_output)
            if self._pending_full_payload_send:
                flush_ids = set(getattr(scheduler_output, "finished_req_ids", set()))
                flush_ids.update({rid for rid in self._pending_full_payload_send if rid not in self.requests})
                if flush_ids:
                    self.flush_full_payload_outputs(flush_ids)

        # If ngram_gpu is used, we need to copy the scheduler_output to avoid
        # the modification has influence on the scheduler_output in engine core process.
        # The replace is much faster than deepcopy.
        if self.speculative_config is not None and self.speculative_config.use_ngram_gpu():
            num_scheduled_tokens_copy = scheduler_output.num_scheduled_tokens.copy()
            spec_decode_tokens_copy = scheduler_output.scheduled_spec_decode_tokens.copy()
            scheduler_output = replace(
                scheduler_output,
                num_scheduled_tokens=num_scheduled_tokens_copy,
                scheduled_spec_decode_tokens=spec_decode_tokens_copy,
            )

        if has_kv_transfer_group():
            kv_connector_metadata = scheduler_output.kv_connector_metadata
            if kv_connector_metadata is not None:
                get_kv_transfer_group().handle_preemptions(kv_connector_metadata)

        num_scheduled_tokens = scheduler_output.total_num_scheduled_tokens
        with (
            record_function_or_nullcontext("gpu_model_runner: preprocess"),
            self.synchronize_input_prep(),
        ):
            # Update persistent batch states.
            deferred_state_corrections_fn = self._update_states(scheduler_output)

            # Notify model of finished requests for state cleanup
            if scheduler_output.finished_req_ids and hasattr(self.model, "on_requests_finished"):
                self.model.on_requests_finished(scheduler_output.finished_req_ids)

            if has_ec_transfer() and not get_ec_transfer().is_consumer:
                with self.maybe_get_ec_connector_output(
                    scheduler_output,
                    encoder_cache=self.encoder_cache,
                ) as ec_connector_output:
                    self._execute_mm_encoder(scheduler_output)

                    kv_ids = self.kv_extracted_req_ids
                    self.kv_extracted_req_ids = None

                    output = make_empty_encoder_model_runner_output(scheduler_output)
                    if kv_ids:
                        output = copy(output)
                        output.kv_extracted_req_ids = kv_ids
                    return self.attach_omni_connector_output(output)

            # `<= 0`: upstream can schedule a negative span, which is truthy (#5196).
            if num_scheduled_tokens <= 0:
                if (
                    self.parallel_config.distributed_executor_backend == "external_launcher"
                    and self.parallel_config.data_parallel_size > 1
                ):
                    self._dummy_run(1)

                # Capture KV extraction results before early return;
                # sample_tokens() is skipped on this path so the IDs
                # would otherwise be silently overwritten next step.
                kv_ids = self.kv_extracted_req_ids
                self.kv_extracted_req_ids = None

                if not has_kv_transfer_group():
                    output = EMPTY_MODEL_RUNNER_OUTPUT
                else:
                    output = self.kv_connector_no_forward(scheduler_output, self.vllm_config)

                if kv_ids:
                    output = copy(output)
                    output.kv_extracted_req_ids = kv_ids

                return self.attach_omni_connector_output(output)

            if self.cache_config.kv_sharing_fast_prefill:
                assert not self.num_prompt_logprobs, (
                    "--kv-sharing-fast-prefill produces incorrect "
                    "logprobs for prompt tokens, tokens, please disable "
                    "it when the requests need prompt logprobs"
                )

            num_reqs = self.input_batch.num_reqs
            req_ids = self.input_batch.req_ids
            tokens = [scheduler_output.num_scheduled_tokens[i] for i in req_ids]
            num_scheduled_tokens_np = np.array(tokens, dtype=np.int32)
            max_num_scheduled_tokens = int(num_scheduled_tokens_np.max())
            num_tokens_unpadded = scheduler_output.total_num_scheduled_tokens

            logits_indices, spec_decode_metadata, max_num_sampled_tokens = self._prepare_inputs(
                scheduler_output, num_scheduled_tokens_np
            )

            (
                cudagraph_mode,
                batch_desc,
                should_ubatch,
                num_tokens_across_dp,
                cudagraph_stats,
            ) = self._determine_batch_execution_and_padding(
                num_tokens=num_tokens_unpadded,
                num_reqs=num_reqs,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                max_num_scheduled_tokens=max_num_scheduled_tokens,
                use_cascade_attn=False,
                num_encoder_reqs=len(scheduler_output.scheduled_encoder_inputs),
            )
            num_tokens_padded = batch_desc.num_tokens
            num_reqs_padded = batch_desc.num_reqs if batch_desc.num_reqs is not None else num_reqs
            num_computed_tokens_cpu = self.input_batch.num_computed_tokens_cpu[:num_reqs]

            runner_assisted_full_attn_request = self._get_runner_assisted_full_attention_metadata_request(
                req_ids=req_ids[:num_reqs],
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                num_computed_tokens_cpu=num_computed_tokens_cpu,
                max_num_scheduled_tokens=max_num_scheduled_tokens,
            )
            runner_assisted_full_attn_capture = False
            if runner_assisted_full_attn_request is not None:
                num_reqs_padded = runner_assisted_full_attn_request.num_reqs_padded
                runner_assisted_full_attn_capture = runner_assisted_full_attn_request.for_cudagraph_capture
                num_tokens_padded = max(
                    num_tokens_padded,
                    num_reqs_padded * max_num_scheduled_tokens,
                )
            runner_assisted_full_attn = runner_assisted_full_attn_request is not None

            ubatch_slices, ubatch_slices_padded = maybe_create_ubatch_slices(
                should_ubatch,
                num_scheduled_tokens_np,
                num_tokens_padded,
                num_reqs_padded,
                self.parallel_config.num_ubatches,
            )
            pad_attn = cudagraph_mode == CUDAGraphMode.FULL or runner_assisted_full_attn

            deferred_state_corrections_fn = prepare_mamba_prefix_cache(
                self, scheduler_output, num_reqs, deferred_state_corrections_fn
            )

            use_spec_decode = len(scheduler_output.scheduled_spec_decode_tokens) > 0
            ubatch_slices_attn = ubatch_slices_padded if pad_attn else ubatch_slices

            # True if any attention backend handles KV cache update separately
            # from forward() (i.e., forward_includes_kv_cache_update=False). When true,
            # slot_mappings must use padded dimensions to match the key/value tensors.
            from vllm.v1.kv_cache_interface import EncoderOnlyAttentionSpec

            has_separate_kv_update = not all(
                all(g.backend.forward_includes_kv_cache_update for g in self.attn_groups[id])
                for id, spec in enumerate(self.kv_cache_config.kv_cache_groups)
                if not isinstance(spec.kv_cache_spec, EncoderOnlyAttentionSpec)
            )

            slot_mappings_by_group, slot_mappings = self._get_slot_mappings(
                num_tokens_padded=num_tokens_padded if pad_attn or has_separate_kv_update else num_tokens_unpadded,
                num_reqs_padded=(num_reqs_padded if pad_attn or has_separate_kv_update else num_reqs),
                num_tokens_unpadded=num_tokens_unpadded,
                ubatch_slices=ubatch_slices_padded,
            )
            if runner_assisted_full_attn:
                self._refresh_runner_assisted_full_attention_metadata_buffers(
                    num_reqs=num_reqs,
                    num_reqs_padded=num_reqs_padded,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                )

            attn_num_reqs = num_reqs_padded if runner_assisted_full_attn else num_reqs
            attn_metadata, spec_decode_common_attn_metadata = self._build_attention_metadata(
                num_tokens=num_tokens_unpadded,
                num_tokens_padded=num_tokens_padded if pad_attn else None,
                num_reqs=attn_num_reqs,
                num_reqs_padded=num_reqs_padded if pad_attn else None,
                max_query_len=max_num_scheduled_tokens,
                ubatch_slices=ubatch_slices_attn,
                logits_indices=logits_indices,
                max_num_sampled_tokens=max_num_sampled_tokens,
                use_spec_decode=use_spec_decode,
                num_scheduled_tokens=scheduler_output.num_scheduled_tokens,
                slot_mappings=slot_mappings_by_group,
                for_cudagraph_capture=runner_assisted_full_attn_capture,
            )
            self._maybe_attach_attention_metadata_extensions(
                attn_metadata=attn_metadata,
                num_reqs=num_reqs,
                num_reqs_padded=num_reqs_padded,
                max_query_len=max_num_scheduled_tokens,
                pad_attn=pad_attn,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                for_cudagraph_capture=runner_assisted_full_attn_capture,
            )

            (
                input_ids,
                inputs_embeds,
                positions,
                intermediate_tensors,
                model_kwargs,
                ec_connector_output,
            ) = self._preprocess(scheduler_output, num_tokens_padded, intermediate_tensors)

        # Let the model adjust inputs before forward (e.g. restore input_ids
        # for multimodal position detection, fix decode position offsets).
        prepare_runner_inputs = getattr(self.model, "prepare_runner_inputs", None)
        if callable(prepare_runner_inputs):
            input_ids, positions = self._call_prepare_runner_inputs(
                prepare_runner_inputs,
                req_ids=req_ids[:num_reqs],
                input_ids=input_ids,
                positions=positions,
                inputs_embeds=inputs_embeds,
                num_computed_tokens=self.input_batch.num_computed_tokens_cpu[:num_reqs],
                num_scheduled_tokens=num_scheduled_tokens_np[:num_reqs],
                input_ids_buffer=self.input_ids.gpu[:num_tokens_padded],
            )

        # Set cudagraph mode to none if calc_kv_scales is true.
        # KV scales calculation involves dynamic operations that are incompatible
        # with CUDA graph capture.
        if self.calculate_kv_scales:  # type: ignore[has-type]
            cudagraph_mode = CUDAGraphMode.NONE
            runner_assisted_full_attn = False
            # Mark KV scales as calculated after the first forward pass
            self.calculate_kv_scales = False

        runner_assisted_context_enabled = False
        if runner_assisted_full_attn:
            runner_assisted_context_enabled = self._set_runner_assisted_full_attention_metadata_context(
                enabled=True,
                num_reqs=num_reqs,
            )
            runner_assisted_full_attn = runner_assisted_context_enabled

        # Run the model.
        # Use persistent buffers for CUDA graphs.
        # When spec decode is enabled, defer connector finalization
        # (wait_for_save + clear metadata) until after draft model runs.
        defer_kv_connector_finalize = self.speculative_config is not None
        try:
            with (
                nullcontext(),
                set_forward_context(
                    attn_metadata,
                    self.vllm_config,
                    num_tokens=num_tokens_padded,
                    num_tokens_across_dp=num_tokens_across_dp,
                    cudagraph_runtime_mode=(CUDAGraphMode.FULL if runner_assisted_full_attn else cudagraph_mode),
                    batch_descriptor=batch_desc,
                    ubatch_slices=ubatch_slices_padded,
                    slot_mapping=slot_mappings,  # OMNI: required for KV cache operations
                ),
                record_function_or_nullcontext("gpu_model_runner: forward"),
                self.maybe_get_kv_connector_output(
                    scheduler_output,
                    defer_finalize=defer_kv_connector_finalize,
                ) as kv_connector_output,
            ):
                # Restore HS from LMCache after KV load (start_load_kv already ran)
                if get_pp_group().is_last_rank:
                    self._maybe_restore_hs_from_lmcache(scheduler_output)

                model_output = self._model_forward(
                    input_ids=input_ids,
                    positions=positions,
                    intermediate_tensors=intermediate_tensors,
                    inputs_embeds=inputs_embeds,
                    **model_kwargs,
                    sampling_metadata=self.input_batch.sampling_metadata,
                    logits_index=logits_indices,
                    sampler=self.sampler,
                )

                # [Omni] Map pending ropes metadata to req_ids.
                flush_pending_metadata = getattr(self.model, "flush_pending_metadata", None)
                if callable(flush_pending_metadata):
                    flush_pending_metadata(req_ids[:num_reqs])

                # [Omni] Hand the model the batch's req_ids in logits order, for
                # models that gate logits per request. Only valid without spec
                # decode: there logits_indices carries several rows per request,
                # so row i no longer corresponds to req_ids[i].
                if spec_decode_metadata is None:
                    set_batch_req_ids = getattr(self.model, "set_batch_req_ids", None)
                    if callable(set_batch_req_ids):
                        set_batch_req_ids(req_ids[:num_reqs])
        finally:
            if runner_assisted_context_enabled:
                self._set_runner_assisted_full_attention_metadata_context(enabled=False)

        with record_function_or_nullcontext("gpu_model_runner: postprocess"):
            if self.use_aux_hidden_state_outputs:
                # True when EAGLE 3 is used.
                hidden_states, aux_hidden_states = model_output
            else:
                # Common case.
                hidden_states = model_output
                aux_hidden_states = None

            # A pooling stage skips mm extraction + the omni prefix cache (both assume an AR
            # [n_tok, hidden] output) and exits through the shared _pool() branch below.
            if self.is_pooling_model:
                multimodal_outputs = None
            else:
                hidden_states, multimodal_outputs = self.extract_multimodal_outputs(model_output)
            staged_hidden_states = None
            # Prefix-cache write: freeze + submit; policy gating (full
            # hidden, skip/deferred keys) happens inside the manager.
            prefix_cache_step_id = self._prefix_cache_save_step(
                hidden_states,
                multimodal_outputs,
                num_tokens_unpadded=num_tokens_unpadded,
                num_tokens_padded=num_tokens_padded,
            )
            if (
                prefix_cache_step_id is not None
                and not self._model_needs_full_prefix_hidden_states()
                and self._model_omni_pooler_payload_include_hidden()
            ):
                # Opt-out models keep the scheduled slice for the pooler
                # payload (runner-side bypass, legacy parity).
                staged_hidden_states = hidden_states[:num_tokens_unpadded].detach()

            # Store multimodal HS (layers "0", "24") + last layer to LMCache
            if get_pp_group().is_last_rank:
                self._maybe_store_hs_to_lmcache(
                    hidden_states,
                    multimodal_outputs,
                    num_tokens_unpadded,
                    scheduler_output,
                )

            if not self.broadcast_pp_output:
                # Common case.
                if not get_pp_group().is_last_rank:
                    # Return the intermediate tensors.
                    assert isinstance(hidden_states, IntermediateTensors)
                    self.kv_connector_output = kv_connector_output
                    return hidden_states

                if self.is_pooling_model:
                    # Return the pooling output.
                    return self._pool(
                        hidden_states,
                        num_scheduled_tokens,
                        num_scheduled_tokens_np,
                        kv_connector_output,
                    )

                sample_hidden_states = hidden_states[logits_indices.to(hidden_states.device)]
                # Try with sampling_metadata first; fall back to without for models that don't support it
                try:
                    logits = self.model.compute_logits(
                        sample_hidden_states, sampling_metadata=self.input_batch.sampling_metadata
                    )
                except TypeError:
                    logits = self.model.compute_logits(sample_hidden_states)
            else:
                # Rare case.
                assert not self.is_pooling_model

                sample_hidden_states = hidden_states[logits_indices.to(hidden_states.device)]
                if not get_pp_group().is_last_rank:
                    get_pp_group().send_tensor_dict(
                        hidden_states.tensors,
                        all_gather_group=get_tp_group(),
                    )
                    logits = None
                else:
                    # Try with sampling_metadata first; fall back to without for models that don't support it
                    try:
                        logits = self.model.compute_logits(
                            sample_hidden_states, sampling_metadata=self.input_batch.sampling_metadata
                        )
                    except TypeError:
                        logits = self.model.compute_logits(sample_hidden_states)

                model_output_broadcast_data: dict[str, Any] = {}
                if logits is not None:
                    model_output_broadcast_data["logits"] = logits.contiguous()

                broadcasted = get_pp_group().broadcast_tensor_dict(
                    model_output_broadcast_data, src=len(get_pp_group().ranks) - 1
                )
                assert broadcasted is not None
                logits = broadcasted["logits"]

        self.execute_model_state = ExecuteModelState(
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            staged_hidden_states,
            sample_hidden_states,
            aux_hidden_states,
            ec_connector_output,
            cudagraph_stats,
            multimodal_outputs,
            slot_mappings,  # OMNI: pass slot_mappings for drafter
            prefix_cache_step_id,
        )
        self.kv_connector_output = kv_connector_output

        if deferred_state_corrections_fn:
            deferred_state_corrections_fn()

        return None

    def _sample(
        self,
        logits: torch.Tensor | None,
        spec_decode_metadata: Any,
    ):
        """Sample tokens, preferring the model's own sampler when declared.

        Model-interface contract for `prefer_model_sampler` models: a custom
        `model.sample(logits, sampling_metadata)` may return ``None`` to
        DECLINE the step, and the runner then falls back to the default
        sampler. Declarers rely on this deliberately for empty-logits or
        inapplicable-stage steps (e.g. cosyvoice3, glm_tts), so the
        fallthrough is load-bearing, not an error path; it is logged once per
        model for visibility.
        """
        sampling_metadata = self.input_batch.sampling_metadata
        if spec_decode_metadata is None:
            model_sample = getattr(self.model, "sample", None)
            if logits is not None and callable(model_sample) and getattr(self.model, "prefer_model_sampler", False):
                can_defer = getattr(self.model, "can_defer_async_token_history", None)
                defer_history = (
                    getattr(self.model, "skips_model_sampler_output_token_history", False)
                    and callable(can_defer)
                    and can_defer(logits, sampling_metadata, self.input_batch)
                )
                if not defer_history:
                    self.input_batch.update_async_output_token_ids()
                # Apply logit bias (min_tokens, allowed_token_ids) before
                # the custom model sampler — the standard GPU sampler does
                # this internally, but prefer_model_sampler bypasses it.
                if hasattr(self.sampler, "logit_bias_state"):
                    self.sampler.logit_bias_state.apply_logit_bias(
                        logits,
                        self.input_batch.expanded_idx_mapping,
                        self.input_batch.idx_mapping_np,
                        self.input_batch.positions[self.input_batch.logits_indices],
                    )
                prepared_sampling_metadata = self._sampling_metadata_for_model_sampler(sampling_metadata)
                self._apply_duplex_sampling(logits, prepared_sampling_metadata)
                sampler_output = call_model_sampler(
                    self.model,
                    model_sample,
                    logits,
                    prepared_sampling_metadata,
                    input_batch=self.input_batch,
                    requests=getattr(self, "requests", None),
                )
                if defer_history:
                    # Submit GPU sampling before waiting for the previous D2H.
                    # Still repair every step: otherwise -1 placeholders pile
                    # up and corrupt history when a later batch needs it.
                    self.input_batch.update_async_output_token_ids()
                if sampler_output is not None:
                    return sampler_output
                # Contract: None => fall back to the default sampler (see
                # docstring). If a custom sampler returns None by accident,
                # its tokens silently come from the default sampler - the
                # one-time log is the visibility hook for that case.
                logger.warning_once(
                    "prefer_model_sampler model %s returned None from sample(); falling back to the default sampler.",
                    type(self.model).__name__,
                )
            else:
                self.input_batch.update_async_output_token_ids()
            return self.sampler(
                logits=logits,
                sampling_metadata=sampling_metadata,
            )

        return super()._sample(logits, spec_decode_metadata)

    def _run_post_sample_talker_mtp(
        self,
        *,
        req_ids: list[str],
        valid_sampled_token_ids: list[list[int]] | None,
        sampled_token_ids: torch.Tensor,
        invalid_req_indices: list[int],
        sample_hidden_states: torch.Tensor,
        multimodal_outputs: Any,
    ) -> Any:
        """Run an opt-in talker MTP with the token sampled in this step.

        Some frame-synchronous talkers need the current temporal hidden state
        and its newly sampled text token to produce the same frame's codec
        codes. A resumable ``max_tokens=1`` segment has no later decode
        preprocess in which to do that work, so those models expose
        ``post_sample_talker_mtp`` instead.

        Without ``valid_sampled_token_ids`` (before bookkeeping) rows are picked
        from ``invalid_req_indices``, as under async scheduling. Device codes
        reach the host with one non-blocking copy, ``_omni_post_sample_host_copies``.
        """
        model = getattr(self, "model", None)
        hook = getattr(model, "post_sample_talker_mtp", None)
        if not callable(hook):
            return multimodal_outputs

        selected_indices: list[int] = []
        selected_req_ids: list[str] = []
        selected_req_infos: list[dict[str, Any]] = []
        duplex_indices: list[int] = []
        invalid_indices = set(invalid_req_indices)
        use_async_scheduling = bool(getattr(self, "use_async_scheduling", False))
        for idx, req_id in enumerate(req_ids):
            req_info = self.model_intermediate_buffer.get(req_id)
            if not isinstance(req_info, dict):
                continue
            duplex = req_info.get("duplex")
            if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
                continue
            duplex_indices.append(idx)
            if use_async_scheduling or valid_sampled_token_ids is None:
                if idx in invalid_indices:
                    continue
            else:
                token_ids = valid_sampled_token_ids[idx] if idx < len(valid_sampled_token_ids) else []
                if not token_ids:
                    continue
                if len(token_ids) != 1:
                    raise ValueError(
                        "post_sample_talker_mtp requires exactly one sampled token "
                        f"per request, got {len(token_ids)} for {req_id}"
                    )
            selected_indices.append(idx)
            selected_req_ids.append(req_id)
            selected_req_infos.append(cast(dict[str, Any], req_info))

        if not selected_indices:
            return multimodal_outputs
        if sampled_token_ids.ndim != 2 or sampled_token_ids.shape[0] < len(req_ids):
            raise ValueError(
                "post_sample_talker_mtp sampled-token rows do not match requests: "
                f"shape={tuple(sampled_token_ids.shape)}, requests={len(req_ids)}"
            )
        if sampled_token_ids.shape[1] != 1:
            raise ValueError(
                "post_sample_talker_mtp does not support speculative token rows: "
                f"shape={tuple(sampled_token_ids.shape)}"
            )

        # Host placeholder: it only marks the row as having no frame this step.
        empty_audio = torch.empty(0, dtype=torch.long)
        merged = dict(multimodal_outputs) if isinstance(multimodal_outputs, dict) else {}
        existing_codes = merged.get("codes")
        codes_payload = dict(existing_codes) if isinstance(existing_codes, dict) else {}
        existing_audio = codes_payload.get("audio")
        if isinstance(existing_audio, list) and len(existing_audio) == len(req_ids):
            per_request_audio = list(existing_audio)
        elif (
            isinstance(existing_audio, torch.Tensor)
            and existing_audio.ndim > 0
            and existing_audio.shape[0] == len(req_ids)
        ):
            per_request_audio = list(existing_audio.split(1))
        else:
            per_request_audio = [empty_audio for _ in req_ids]
        for idx in duplex_indices:
            per_request_audio[idx] = empty_audio

        num_selected = len(selected_indices)
        if selected_indices == list(range(num_selected)):
            # The usual all-duplex step: the rows are already in place.
            input_ids = sampled_token_ids[:num_selected].reshape(-1).to(torch.long)
            hidden_states = sample_hidden_states[:num_selected]
        else:
            indices = index_to_device(selected_indices, sample_hidden_states.device)
            input_ids = sampled_token_ids.index_select(0, indices).reshape(-1).to(torch.long)
            hidden_states = sample_hidden_states.index_select(0, indices)
        codes = hook(
            input_ids=input_ids,
            hidden_states=hidden_states,
            req_ids=selected_req_ids,
            req_infos=selected_req_infos,
        )
        if not isinstance(codes, torch.Tensor) or codes.ndim != 2:
            raise TypeError(f"post_sample_talker_mtp must return a rank-2 Tensor, got {type(codes).__name__}")
        if codes.shape[0] != len(selected_req_ids):
            raise ValueError(
                f"post_sample_talker_mtp row count does not match requests: {codes.shape[0]} != {len(selected_req_ids)}"
            )
        if codes.device.type == "cpu":
            host_codes = codes.detach()
        elif ("codes", "audio") in getattr(model, "gpu_resident_buffer_keys", set()):
            # One owned snapshot of the batch instead of one clone per row.
            host_codes = codes.detach().clone()
        else:
            copies = HostCopyBatch(is_pin_memory_available())
            host_codes = copies.copy(codes)
            self._omni_post_sample_host_copies: HostCopyBatch | None = copies
        # Row views, stored as ``_update_intermediate_buffer`` would, without a copy per row.
        for idx, req_id, request_codes in zip(selected_indices, selected_req_ids, host_codes.split(1), strict=True):
            per_request_audio[idx] = request_codes
            req_state = self.requests.get(req_id)
            if req_state is None:
                continue
            existing = self.model_intermediate_buffer.setdefault(req_id, {})
            existing.setdefault("codes", {})["audio"] = request_codes
            setattr(req_state, "additional_information_cpu", existing)

        # Empty rows are intentional: they suppress replay of the previous
        # frame while a chunked prefill has not sampled a token yet.
        codes_payload["audio"] = per_request_audio
        merged["codes"] = codes_payload
        return merged

    @torch.inference_mode()
    def sample_tokens(
        self,
        grammar_output: GrammarOutput | None,
    ) -> OmniModelRunnerOutput | AsyncModelRunnerOutput | IntermediateTensors:
        kv_extracted_req_ids = getattr(self, "kv_extracted_req_ids", None)
        self.kv_extracted_req_ids = None

        if self.execute_model_state is None:
            kv_connector_output = self.kv_connector_output
            self.kv_connector_output = None
            # receive sampled token ids from the last PP rank.
            if self.use_async_scheduling and not get_pp_group().is_last_rank:
                self._pp_receive_prev_sampled_token_ids_to_input_batch()
            # In case of PP with kv transfer, we need to pass through the
            # kv_connector_output
            return self.attach_omni_connector_output(
                OmniModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)
            )

        # Unpack ephemeral state.
        (
            scheduler_output,
            logits,
            spec_decode_metadata,
            spec_decode_common_attn_metadata,
            hidden_states,
            staged_hidden_states,
            sample_hidden_states,
            aux_hidden_states,
            ec_connector_output,
            cudagraph_stats,
            multimodal_outputs,
            slot_mappings,  # OMNI: unpack slot_mappings for drafter
            prefix_cache_step_id,
        ) = self.execute_model_state
        self.execute_model_state = None  # type: ignore[assignment]

        # Apply structured output bitmasks if present.
        if grammar_output is not None:
            apply_grammar_bitmask(scheduler_output, grammar_output, self.input_batch, logits)

        # Correct padding values of prompt_token_ids to match the logits vocabulary size.
        if logits is not None and not self.input_batch.sampling_metadata.no_penalties:
            smd = self.input_batch.sampling_metadata
            if smd.prompt_token_ids is not None:
                logits_vocab = logits.shape[-1]
                if self.input_batch.vocab_size > logits_vocab:
                    smd.prompt_token_ids = clamp_prompt_ids_to_penalty_padding(smd.prompt_token_ids, logits_vocab)

        # Drop min-tokens stop ids the head cannot emit (e.g. the text
        # tokenizer EOS folded into all_stop_token_ids on a narrow codec
        # talker head); they would index_put_ out of bounds (#4962).
        if logits is not None:
            sanitize_min_tokens_stop_ids(
                self.input_batch.sampling_metadata.logitsprocs,
                logits.shape[-1],
            )

        with record_function_or_nullcontext("gpu_model_runner: sample"):
            sampler_output = self._sample(logits, spec_decode_metadata)

        self._update_states_after_model_execute(sampler_output.sampled_token_ids, scheduler_output)
        if self.use_async_scheduling:
            pp = get_pp_group()
            # Earlier PP ranks posted the matching async receive in the
            # connector-only branch above (inherited from vLLM). Without this
            # send their next `_prepare_input_ids` waits forever.
            # For torchrun external_launcher PP mode with broadcast_pp_output=True,
            # PP outputs have been broadcast to all ranks at logits computation,
            # so the sampled token ids must not be sent again.
            if not self.broadcast_pp_output and pp.world_size > 1 and pp.is_last_rank:
                self._pp_broadcast_prev_sampled_token_ids(sampler_output.sampled_token_ids)

        self._draft_token_ids = None
        self._draft_token_req_ids = None
        self.valid_sampled_token_count_gpu = None
        self.input_batch.prev_sampled_token_ids = None

        def propose_draft_token_ids(sampled_token_ids):
            assert spec_decode_common_attn_metadata is not None
            with record_function_or_nullcontext("gpu_model_runner: draft"):
                self._draft_token_ids = self.propose_draft_token_ids(
                    scheduler_output,
                    sampled_token_ids,
                    self.input_batch.sampling_metadata,
                    hidden_states,
                    sample_hidden_states,
                    aux_hidden_states,
                    spec_decode_metadata,
                    spec_decode_common_attn_metadata,
                    slot_mappings,  # OMNI: pass slot_mappings to drafter (upstream v1 API)
                )
                self._copy_draft_token_ids_to_cpu(scheduler_output)

        spec_config = self.speculative_config
        propose_drafts_after_bookkeeping = False
        if spec_config is not None:
            input_fits_in_drafter = self._input_fits_in_drafter(spec_decode_common_attn_metadata)
            use_gpu_toks = (
                spec_config.use_eagle() or spec_config.uses_draft_model() or spec_config.uses_extract_hidden_states()
            ) and not spec_config.disable_padded_drafter_batch
            if use_gpu_toks:
                assert isinstance(
                    self.drafter,
                    EagleProposer | DFlashProposer | DraftModelProposer | ExtractHiddenStatesProposer | Gemma4Proposer,
                )
                sampled_token_ids = sampler_output.sampled_token_ids
                if input_fits_in_drafter:
                    propose_draft_token_ids(sampled_token_ids)
                elif self.valid_sampled_token_count_event is not None:
                    assert spec_decode_common_attn_metadata is not None
                    next_token_ids, valid_sampled_tokens_count = self.drafter.prepare_next_token_ids_padded(
                        sampled_token_ids,
                        self.requests,
                        self.input_batch,
                        self.discard_request_mask.gpu,
                    )
                    self._copy_valid_sampled_token_count(next_token_ids, valid_sampled_tokens_count)
                    # Since we couldn't run the drafter,
                    # just use zeros for the draft tokens.
                    self._draft_token_ids = torch.zeros(1, device=self.device, dtype=torch.int32).expand(
                        len(self.input_batch.req_ids), self.num_spec_tokens
                    )
                    self._copy_draft_token_ids_to_cpu(scheduler_output, zeros_only=True)
            else:
                propose_drafts_after_bookkeeping = input_fits_in_drafter

        # Opt-in: without spec decode the post-sample rows are the rows the
        # discard mask keeps, so the MTP launches before bookkeeping, whose one
        # sync then covers the forward, the MTP and the codes' host copy.
        post_sample_before_bookkeeping = spec_config is None and self._runner_model_omni_flag(
            "post_sample_talker_mtp_before_bookkeeping"
        )
        if post_sample_before_bookkeeping:
            num_reqs = self.input_batch.num_reqs
            with record_function_or_nullcontext("gpu_model_runner: post_sample_talker_mtp"):
                multimodal_outputs = self._run_post_sample_talker_mtp(
                    req_ids=list(self.input_batch.req_ids),
                    valid_sampled_token_ids=None,
                    sampled_token_ids=sampler_output.sampled_token_ids,
                    invalid_req_indices=np.flatnonzero(self.discard_request_mask.np[:num_reqs]).tolist(),
                    sample_hidden_states=sample_hidden_states,
                    multimodal_outputs=multimodal_outputs,
                )

        with record_function_or_nullcontext("gpu_model_runner: bookkeep"):
            (
                num_nans_in_logits,
                num_nans,
                logprobs_lists,
                valid_sampled_token_ids,
                prompt_logprobs_dict,
                req_ids_output_copy,
                req_id_to_index_output_copy,
                invalid_req_indices,
            ) = self._bookkeeping_sync(
                scheduler_output,
                sampler_output,
                logits,
                hidden_states,
                scheduler_output.total_num_scheduled_tokens,
            )

        post_sample_mm = getattr(getattr(self, "model", None), "post_sample_multimodal_outputs", None)
        if callable(post_sample_mm):
            multimodal_outputs = post_sample_mm(
                req_ids=req_ids_output_copy,
                invalid_req_indices=invalid_req_indices,
                multimodal_outputs=multimodal_outputs,
            )

        if not post_sample_before_bookkeeping:
            multimodal_outputs = self._run_post_sample_talker_mtp(
                req_ids=req_ids_output_copy,
                valid_sampled_token_ids=valid_sampled_token_ids,
                sampled_token_ids=sampler_output.sampled_token_ids,
                invalid_req_indices=invalid_req_indices,
                sample_hidden_states=sample_hidden_states,
                multimodal_outputs=multimodal_outputs,
            )

        if propose_drafts_after_bookkeeping:
            # ngram and other speculative decoding methods use the sampled
            # tokens on the CPU, so they are run after bookkeeping.
            propose_draft_token_ids(valid_sampled_token_ids)

        # Finalize KV connector (wait_for_save + clear metadata) after
        # draft model runs. Deferred from target model forward to allow
        # draft model to also save its KV cache.
        if self.speculative_config is not None:
            self.finalize_kv_connector()

        with record_function_or_nullcontext("gpu_model_runner: eplb"):
            self.eplb_step()

        # kv_connector_output may be modified during drafting
        kv_connector_output = self.kv_connector_output
        self.kv_connector_output = None

        use_async_omni_output = self._should_use_async_omni_output()
        num_scheduled_tokens_np = getattr(self, "_omni_num_scheduled_tokens_np", None)
        if num_scheduled_tokens_np is None:
            num_scheduled_tokens_np = np.array(
                [scheduler_output.num_scheduled_tokens[rid] for rid in req_ids_output_copy],
                dtype=np.int32,
            )
        else:
            num_scheduled_tokens_np = np.asarray(num_scheduled_tokens_np, dtype=np.int32)
            if use_async_omni_output:
                num_scheduled_tokens_np = num_scheduled_tokens_np.copy()

        # Inline materialization finishes before the next execute_model can
        # mutate step metadata. Only the background builder needs snapshots.
        query_start_loc_cpu = self._get_query_start_loc_cpu(snapshot=use_async_omni_output)
        scheduler_output_snapshot = scheduler_output
        valid_sampled_token_ids_snapshot = valid_sampled_token_ids
        logprobs_lists_snapshot = logprobs_lists
        prompt_logprobs_dict_snapshot = prompt_logprobs_dict
        num_nans_in_logits_snapshot = num_nans_in_logits
        if use_async_omni_output:
            scheduler_output_snapshot = self._snapshot_scheduler_output_for_async_omni_output(scheduler_output)
            valid_sampled_token_ids_snapshot = [list(token_ids) for token_ids in valid_sampled_token_ids]
            logprobs_lists_snapshot = copy(logprobs_lists) if logprobs_lists is not None else None
            prompt_logprobs_dict_snapshot = dict(prompt_logprobs_dict) if prompt_logprobs_dict is not None else {}
            num_nans_in_logits_snapshot = (
                dict(num_nans_in_logits) if isinstance(num_nans_in_logits, dict) else num_nans_in_logits
            )
        # _bookkeeping_sync already detached these from the mutable input batch.
        req_ids_output_snapshot = req_ids_output_copy
        req_id_to_index_output_snapshot = req_id_to_index_output_copy
        omni_postprocess_already_applied = False
        # The async snapshot and the output builder read the post-sample codes.
        post_sample_host_copies = getattr(self, "_omni_post_sample_host_copies", None)
        if post_sample_host_copies is not None:
            self._omni_post_sample_host_copies = None
            post_sample_host_copies.wait()
        if use_async_omni_output:
            omni_postprocess_already_applied = self._maybe_run_eager_omni_postprocess_before_async_output(
                hidden_states=hidden_states,
                multimodal_outputs=multimodal_outputs,
                num_scheduled_tokens_np=num_scheduled_tokens_np,
                scheduler_output=scheduler_output,
                req_ids_output_copy=req_ids_output_copy,
                query_start_loc_cpu=query_start_loc_cpu,
            )
        output_tensor_snapshot = self._snapshot_omni_output_tensors_for_async_output(
            use_async_omni_output=use_async_omni_output,
            hidden_states=hidden_states,
            staged_hidden_states=staged_hidden_states,
            multimodal_outputs=multimodal_outputs,
        )
        # Runs a TP collective, so it must stay on the main thread: the builder
        # below runs on the async output thread, which would race execute_model().
        with record_function_or_nullcontext("omni_async_output:get_omni_connector_output"):
            omni_connector_output = self.get_omni_connector_output()
        # Taken here rather than read inside the builder: the builder can run
        # after a later step has already restored this request again, and it
        # would then consume the wrong step's prefix.
        restored_mm_snapshot = self._take_restored_mm(req_ids_output_snapshot)

        def output_builder() -> OmniModelRunnerOutput:
            if output_tensor_snapshot.async_payload is not None:
                with record_function_or_nullcontext("omni_async_output:wait_cpu_payload"):
                    output_tensor_snapshot.async_payload.wait()
            mm_snapshot = output_tensor_snapshot.multimodal_outputs
            finalize_snapshot = getattr(
                getattr(self, "model", None), "finalize_multimodal_outputs_from_cpu_snapshot", None
            )
            if callable(finalize_snapshot):
                mm_snapshot = finalize_snapshot(mm_snapshot)
            with record_function_or_nullcontext("omni_output_builder:total"):
                output = self._build_omni_model_runner_output_from_snapshot(
                    scheduler_output=scheduler_output_snapshot,
                    hidden_states=output_tensor_snapshot.hidden_states,
                    staged_hidden_states_cpu=output_tensor_snapshot.staged_hidden_states_cpu,
                    multimodal_outputs=mm_snapshot,
                    req_ids_output_copy=req_ids_output_snapshot,
                    req_id_to_index_output_copy=req_id_to_index_output_snapshot,
                    valid_sampled_token_ids=valid_sampled_token_ids_snapshot,
                    logprobs_lists=logprobs_lists_snapshot,
                    prompt_logprobs_dict=prompt_logprobs_dict_snapshot,
                    num_nans_in_logits=num_nans_in_logits_snapshot,
                    kv_connector_output=kv_connector_output,
                    ec_connector_output=ec_connector_output,
                    cudagraph_stats=cudagraph_stats,
                    kv_extracted_req_ids=kv_extracted_req_ids,
                    num_scheduled_tokens_np=num_scheduled_tokens_np,
                    query_start_loc_cpu=query_start_loc_cpu,
                    postprocess_already_applied=omni_postprocess_already_applied,
                    prefix_cache_step_id=prefix_cache_step_id,
                    restored_mm=restored_mm_snapshot,
                )
            output.omni_connector_output = omni_connector_output
            return output

        if not use_async_omni_output:
            output = output_builder()

            if not self.use_async_scheduling:
                return output
        with record_function_or_nullcontext("gpu_model_runner: AsyncGPUModelRunnerOutput"):
            async_output_cls = OmniAsyncGPUModelRunnerOutput if use_async_omni_output else AsyncGPUModelRunnerOutput
            async_output_kwargs = dict(
                sampled_token_ids=sampler_output.sampled_token_ids,
                logprobs_tensors=sampler_output.logprobs_tensors,
                invalid_req_indices=invalid_req_indices,
                async_output_copy_stream=self.async_output_copy_stream,
                vocab_size=self.input_batch.vocab_size,
                num_nans=num_nans,
            )
            if use_async_omni_output:
                async_output = async_output_cls(
                    model_runner_output_builder=output_builder,
                    device=self.device,
                    **async_output_kwargs,
                )
            else:
                async_output = async_output_cls(
                    model_runner_output=output,
                    **async_output_kwargs,
                )
        with record_function_or_nullcontext("gpu_model_runner: set_async_sampled_token_ids"):
            # Save ref of sampled_token_ids CPU tensor if the batch contains
            # any requests with sampling params that require output ids.
            self.input_batch.set_async_sampled_token_ids(
                async_output.sampled_token_ids_cpu,
                async_output.async_copy_ready_event,
            )

        return async_output

    def _resolve_global_request_id(self, req_id: str) -> str:
        """Resolve global request ID from request state."""
        req_state = self.requests.get(req_id)
        if not req_state:
            return req_id

        add_info = self.model_intermediate_buffer.get(req_id, {})
        global_id = add_info.get("global_request_id")
        if global_id:
            if isinstance(global_id, list) and global_id:
                global_id = global_id[0]
            if isinstance(global_id, bytes):
                return global_id.decode("utf-8")
            return str(global_id)
        return req_id
