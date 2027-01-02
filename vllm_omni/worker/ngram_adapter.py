# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Connect scheduler-owned MiniCPM-o Ngram drafts to Ascend MRv2."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace
from functools import wraps
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.cudagraph_utils import CudaGraphManager


def is_thinker_ngram(config: VllmConfig) -> bool:
    spec = config.speculative_config
    model = config.model_config
    return (
        spec is not None
        and spec.method in ("ngram", "ngram_gpu")
        and getattr(model, "model_stage", None) == "llm"
        and model.architecture == "MiniCPMO45OmniForConditionalGeneration"
    )


def use_duplex_turn_end(config: VllmConfig) -> bool:
    options = getattr(config, "additional_config", None)
    if not isinstance(options, dict) or options.get("minicpmo_duplex_turn_end") is not True:
        return False

    model = config.model_config
    spec = config.speculative_config
    parallel = config.parallel_config
    if (
        not is_thinker_ngram(config)
        or spec.method != "ngram"
        or spec.num_speculative_tokens != 1
        or spec.uses_dynamic_speculative_decoding()
        or model.session_mode != "duplex"
        or model.duplex_max_sessions != 1
        or not model.use_v2_model_runner
        or not model.enforce_eager
        or config.device_config.device_type != "cuda"
        or config.cache_config.enable_prefix_caching
        or config.scheduler_config.async_scheduling
        or config.scheduler_config.max_num_seqs != 1
        or parallel.world_size != 1
        or parallel.data_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.kv_transfer_config is not None
    ):
        raise ValueError(
            "MiniCPM-o duplex turn-end proposals require single-device, single-session CUDA MRv2 "
            "with synchronous eager execution, prefix caching disabled, and one fixed N-gram candidate."
        )
    return True


def duplex_turn_end_allowed(duplex: object) -> bool:
    if not isinstance(duplex, dict) or duplex.get("data_plane") is not True:
        return False
    capture = duplex.get("action_capture")
    payload = duplex.get("payload")
    window = duplex.get("stage0_window")
    session = duplex.get("session_config")
    return (
        isinstance(payload, dict)
        and not payload.get("force_listen")
        and not payload.get("tools")
        and not (isinstance(session, dict) and session.get("tools"))
        and not payload.get("duplex_interruption")
        and not (isinstance(capture, dict) and capture.get("enabled"))
        and not (isinstance(window, dict) and window.get("replay_cut"))
    )


def use_scheduler_ngram(config: VllmConfig) -> bool:
    if not is_thinker_ngram(config) or config.device_config.device_type != "npu":
        return False
    spec = config.speculative_config
    assert spec is not None
    if spec.method == "ngram_gpu":
        raise ValueError(
            "MiniCPM-o stage 0 speculative_config.method=ngram_gpu is unsupported on Ascend MRv2. "
            "Use method: ngram for MRv2."
        )

    parallel = config.parallel_config
    if (
        config.scheduler_config.async_scheduling
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or config.kv_transfer_config is not None
    ):
        raise ValueError(
            "MiniCPM-o stage 0 speculative_config.method=ngram on Ascend MRv2 requires "
            "async_scheduling: false and does not support PP, CP, or KV transfer."
        )
    return True


def add_ngram_single_token_graphs(manager: CudaGraphManager) -> bool:
    """Extend the static K=7 capture plan before MRv2 records the graphs."""
    try:
        from vllm.config import CUDAGraphMode
        from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
    except ImportError:
        return False

    if getattr(manager, "cudagraph_mode", None) != CUDAGraphMode.FULL_DECODE_ONLY:
        return False
    decode = getattr(manager, "_decode_descs", None)
    plans = getattr(manager, "_capture_descs", None)
    limits = getattr(manager, "decode_max_reqs", None)
    if not isinstance(decode, dict) or not isinstance(plans, dict) or not isinstance(limits, dict):
        return False
    # Dispatch keys are (uniform query length, active LoRAs, microbatches).
    # The native plan has a singleton ordinary decode and full-width verification.
    plain = decode.get((1, 0, 1))
    verify = decode.get((8, 0, 1))
    captures = plans.get(CUDAGraphMode.FULL)
    sizes = (2, 4, 8)
    if (
        getattr(manager, "_graphs_captured", True)
        or not isinstance(plain, list)
        or len(plain) != 2
        or not isinstance(verify, list)
        or len(verify) <= 8
        or not isinstance(captures, list)
        or limits.get(1) != 1
        or 8 not in limits
        or not all(isinstance(d, BatchExecutionDescriptor) and d.cg_mode == CUDAGraphMode.FULL for d in captures)
    ):
        return False

    def matches(desc: BatchExecutionDescriptor, n: int, width: int) -> bool:
        return desc in captures and (desc.num_reqs, desc.num_tokens, desc.uniform_token_count) == (n, n * width, width)

    if not matches(plain[1], 1, 1) or not all(matches(verify[n], n, 8) for n in (1, *sizes)):
        return False

    # Index zero is unused. Pad each live batch to the smallest covering graph.
    # B8 x 1 and B1 x 8 share a token count but have distinct descriptors.
    for n in sizes:
        desc = replace(plain[1], num_reqs=n, num_tokens=n)
        captures.append(desc)
        plain.extend([desc] * (n + 1 - len(plain)))
    captures.sort(key=lambda d: d.num_tokens, reverse=True)
    limits[1] = sizes[-1]
    return True


class _SchedulerNgramSpeculator:
    """Satisfy MRv2 warmup and verification while the scheduler proposes tokens."""

    supports_mm_inputs = False
    draft_logits = None
    num_query_per_req = 1
    num_extra_query_per_req = 0

    # The scheduler tracks request state and context limits for this proposer.
    def add_request(self, req_index: int, new_req_data: NewRequestData | None = None) -> None:
        pass

    def reset_state(self) -> None:
        pass

    def shutdown(self) -> None:
        pass

    def on_requests_finished(self, finished_req_ids: set[str]) -> None:
        pass

    def update_max_model_len(self, max_model_len: int) -> None:
        pass

    def init_cudagraph_manager(self, cudagraph_mode: object) -> None:
        pass

    def capture(self) -> None:
        pass

    def prepare_watermarking(self, sampler: object, idx_mapping: object) -> None:
        pass

    def propose(self, *, dummy_run: bool = False, **kwargs: Any) -> None:
        assert dummy_run, "The scheduler owns MiniCPM-o Ngram proposals."


def scheduler_ngram_factory(factory: Callable[..., Any]) -> Callable[..., Any]:
    @wraps(factory)
    def init_speculator(vllm_config: VllmConfig, *args: Any, **kwargs: Any) -> Any:
        if use_scheduler_ngram(vllm_config):
            return _SchedulerNgramSpeculator()
        return factory(vllm_config, *args, **kwargs)

    return init_speculator


def allow_ascend_scheduler_ngram() -> None:
    try:
        from vllm_ascend import mrv2_utils
    except ImportError:
        return

    original = getattr(mrv2_utils, "_v2_blacklist", None)
    if original is None:
        return

    @wraps(original)
    def blacklist(config: VllmConfig) -> list[str]:
        reasons = original(config)
        if use_scheduler_ngram(config):
            return [reason for reason in reasons if reason != "ngram speculative decoding"]
        return reasons

    mrv2_utils._v2_blacklist = blacklist
