# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from vllm.config import CacheConfig, DeviceConfig, SchedulerConfig, VllmConfig
from vllm.sampling_params import SamplingParams
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.engine import FinishReason
from vllm.v1.kv_cache_interface import FullAttentionSpec, KVCacheConfig, KVCacheGroupSpec
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request
from vllm.v1.structured_output import StructuredOutputManager

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, _should_emit_engine_output

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("async_chunk", "final_output", "use_v2", "stopped", "has_control", "expected"),
    [
        (True, False, True, False, False, False),  # async+v2 suppresses data
        (True, False, False, False, False, True),  # v1 continues to emit
        (True, False, True, True, False, True),  # stopped always emits
        (True, False, True, False, True, True),  # control-only still emits
    ],
)
def test_async_chunk_intermediate_stage_emits_only_control_outputs(
    async_chunk: bool,
    final_output: bool,
    use_v2: bool,
    stopped: bool,
    has_control: bool,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        async_chunk=async_chunk,
        final_output=final_output,
        use_v2_model_runner=use_v2,
    )

    assert (
        _should_emit_engine_output(
            model_config,
            stopped=stopped,
            has_control=has_control,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("stage_id", "connector_extra", "expected"),
    [
        (0, None, True),  # orchestrator-fed stage-0 (e.g. ASR) keeps emitting tokens
        (1, {"role": "none"}, True),  # explicit non-sender stage keeps emitting
        (1, {"role": "sender"}, False),  # connector sender still suppresses
        (2, None, False),  # legacy non-zero stage keeps IPC suppression
    ],
)
def test_async_chunk_orchestrator_fed_stage_keeps_emitting_tokens(
    stage_id: int,
    connector_extra: dict | None,
    expected: bool,
) -> None:
    model_config = SimpleNamespace(
        async_chunk=True,
        final_output=False,
        use_v2_model_runner=True,
        stage_id=stage_id,
        stage_connector_config={"extra": connector_extra} if connector_extra else None,
    )

    assert _should_emit_engine_output(model_config, stopped=False, has_control=False) is expected


def _build_mrv2_scheduler(stage_id: int, connector_extra: dict | None) -> OmniARScheduler:
    """A real OmniARScheduler wired like an MRv2 async-chunk stage.

    Only the model configuration and the runner output are synthetic; queueing,
    scheduling and output assembly are the production code paths. Mirrors
    tests/core/sched/test_omni_recompute_preemption.py.
    """
    # Explicit CPU device: platform inference fails on accelerator-less CI
    # runners (the session-wide default_vllm_config fixture does the same).
    config = VllmConfig(device_config=DeviceConfig(device="cpu"))
    # Avoid downloading model weights/config; all scheduler/cache objects are real.
    config.model_config = SimpleNamespace(
        multimodal_config=None,
        uses_mrope=False,
        is_encoder_decoder=False,
        max_model_len=64,
        runner_type="generate",
        is_diffusion=False,
        supports_multimodal_inputs=False,
        return_sampling_mask=False,
        # MRv2 async-chunk stage wiring under test.
        use_v2_model_runner=True,
        async_chunk=True,
        final_output=False,
        stage_id=stage_id,
        stage_connector_config=({"extra": connector_extra} if connector_extra is not None else None),
        supports_native_mrv2_data_plane=True,
    )
    config.scheduler_config = SchedulerConfig(
        max_model_len=64,
        max_num_seqs=2,
        max_num_batched_tokens=64,
        is_encoder_decoder=False,
    )
    config.cache_config = CacheConfig(block_size=16, enable_prefix_caching=False)
    config.cache_config.num_gpu_blocks = 64
    register_all_kvcache_specs(config)
    kv_config = KVCacheConfig(
        num_blocks=64,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layer"],
                FullAttentionSpec(block_size=16, num_kv_heads=1, head_size=8, dtype=torch.float16),
            )
        ],
    )
    return OmniARScheduler(config, kv_config, Mock(spec=StructuredOutputManager), 16)


def _runner_output(request: Request, token: int) -> ModelRunnerOutput:
    return ModelRunnerOutput(
        req_ids=[request.request_id],
        sampled_token_ids=[[token]],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[],
    )


@pytest.mark.parametrize(
    ("stage_id", "connector_extra", "expect_intermediate"),
    [
        (0, None, True),  # orchestrator-fed stage-0 (AURA ASR) streams tokens downstream
        (1, {"role": "none"}, True),  # explicit non-sender stage keeps emitting
        (1, {"role": "sender"}, False),  # connector sender keeps per-step IPC suppression
        (2, None, False),  # legacy non-zero stage keeps per-step IPC suppression
    ],
)
def test_mrv2_async_chunk_emission_through_real_scheduler(
    stage_id: int,
    connector_extra: dict | None,
    expect_intermediate: bool,
) -> None:
    scheduler = _build_mrv2_scheduler(stage_id, connector_extra)
    request = Request("req-0", list(range(8)), SamplingParams(max_tokens=3), None, client_index=0)
    # The engine attaches additional_information at admission; no payload here.
    request.additional_information = None
    scheduler.add_request(request)
    coordinator = scheduler.input_coordinator
    if coordinator is not None and coordinator.receives_chunks:
        # A chunk-fed stage runs only while upstream chunks keep arriving;
        # stand in for that stream so the request stays schedulable.
        coordinator.requests_with_ready_chunks.add(request.request_id)

    scheduled = scheduler.schedule()
    assert scheduled.num_scheduled_tokens.get(request.request_id, 0) == 8

    # Prefill output and one decode step: both are intermediate (non-terminal) tokens.
    for token in (11, 12):
        outputs = scheduler.update_from_output(scheduled, _runner_output(request, token))
        engine_outputs = outputs.get(0)
        emitted_ids = [tid for eco in (engine_outputs.outputs if engine_outputs else []) for tid in eco.new_token_ids]
        if expect_intermediate:
            assert emitted_ids == [token]
        else:
            assert emitted_ids == []
        if coordinator is not None and coordinator.receives_chunks:
            coordinator.requests_with_ready_chunks.add(request.request_id)
        scheduled = scheduler.schedule()

    # The terminal step must still emit on every stage: suppression is per-step only.
    outputs = scheduler.update_from_output(scheduled, _runner_output(request, 13))
    terminal = outputs.get(0)
    assert terminal is not None and terminal.outputs
    assert terminal.outputs[-1].finish_reason == FinishReason.LENGTH
    assert 13 in terminal.outputs[-1].new_token_ids


def test_aura_omni_pipeline_topology_emits_tokens_where_needed() -> None:
    """Production-shape check: build per-stage configs from the real AURA pipeline.

    Stage 0 (ASR) is orchestrator-fed, stage 1 and 3 are final outputs, and only
    stage 2 (Talker) is the connector sender whose per-step output stays suppressed.
    """
    from vllm_omni.model_executor.models.aura_omni.pipeline import AURA_OMNI_PIPELINE

    emits = {}
    for stage in AURA_OMNI_PIPELINE.stages:
        model_config = SimpleNamespace(
            async_chunk=True,
            final_output=bool(stage.final_output),
            use_v2_model_runner=True,
            stage_id=stage.stage_id,
            stage_connector_config=None,
        )
        emits[stage.stage_id] = _should_emit_engine_output(model_config, stopped=False, has_control=False)

    assert emits == {0: True, 1: True, 2: False, 3: True}
