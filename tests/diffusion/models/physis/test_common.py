# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from diffusers.video_processor import VideoProcessor

from vllm_omni.diffusion.data import DiffusionOutput, DiffusionParallelConfig
from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_plan import (
    CellSchedule,
    Ordering,
    build_cell_plan,
)
from vllm_omni.diffusion.media import (
    DiffusionMediaOutput,
    VideoMediaOutput,
    VideoTensorEncoding,
    VideoTensorLayout,
    VideoTensorSpec,
    VideoValueRange,
)
from vllm_omni.diffusion.models.physis.common import (
    build_physis_cell_plan,
    prepare_video_output,
    validate_physis_parallel_config,
    validate_physis_request,
)
from vllm_omni.diffusion.postprocess.device_reduction import reduce_video_to_uint8_frames
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import clean_history_cells
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.cpu, pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.parametrize("frames", [81, 121, 162])
def test_fixed_recipe_accepts_verified_frame_counts_and_optional_defaults(frames):
    params = OmniDiffusionSamplingParams(num_frames=frames, seed=17)
    validate_physis_request(params, num_frames=frames)
    assert params.seed == 17


@pytest.mark.parametrize(
    ("name", "value"),
    [
        ("height", 512),
        ("width", 1024),
        ("num_frames", 1),
        ("num_inference_steps", 50),
        ("guidance_scale", 7.0),
        ("guidance_scale_2", 3.0),
        ("num_outputs_per_prompt", 2),
        ("do_classifier_free_guidance", True),
        ("sigmas", [1.0, 0.0]),
    ],
)
def test_rejects_explicit_unsupported_sampling_settings(name, value):
    params = OmniDiffusionSamplingParams(num_frames=81)
    setattr(params, name, value)
    with pytest.raises(ValueError):
        validate_physis_request(params, num_frames=81)


def test_ltx_model_frame_rate_is_separate_from_output_playback_rate():
    params = OmniDiffusionSamplingParams(num_frames=121, fps=16.0, frame_rate=24.0)
    validate_physis_request(params, num_frames=121, frame_rate=24.0)
    params.frame_rate = 16.0
    with pytest.raises(ValueError, match="frame_rate=24"):
        validate_physis_request(params, num_frames=121, frame_rate=24.0)


def test_optional_fixed_settings_can_be_unspecified():
    params = OmniDiffusionSamplingParams(num_frames=None)
    validate_physis_request(params, num_frames=81)
    assert params.num_frames == 81


def test_supported_parallel_layout_is_accepted():
    validate_physis_parallel_config(DiffusionParallelConfig(pipeline_parallel_size=4))


@pytest.mark.parametrize(
    "name", ["tensor_parallel_size", "ulysses_degree", "ring_degree", "allgather_degree", "cfg_parallel_size"]
)
def test_unsupported_parallel_dimensions_are_rejected(name):
    parallel = DiffusionParallelConfig(pipeline_parallel_size=4, **{name: 2})
    with pytest.raises(ValueError, match=rf"{name}=2"):
        validate_physis_parallel_config(parallel)


def test_explicit_recipe_is_accepted():
    params = OmniDiffusionSamplingParams(
        height=480,
        width=832,
        num_frames=81,
        num_inference_steps=4,
        guidance_scale=1.0,
        num_outputs_per_prompt=1,
        seed=0,
    )
    validate_physis_request(params, num_frames=81)


@pytest.mark.parametrize("chunks", [19, 29, 14, 48])
@pytest.mark.parametrize("groups", [1, 2])
def test_shared_plan_preserves_model_schedule_and_task_order(chunks, groups):
    plan = build_physis_cell_plan(
        chunks=chunks, step_replicas=4, layer_groups=groups, blocks=8, blocks_per_rank=8 // groups
    )
    expected = build_cell_plan(
        CellSchedule(
            chunks=chunks - 1,
            num_denoise_steps=4,
            step_replicas=4,
            layer_groups=groups,
            ordering=Ordering.SAME_STEP,
            same_step_external_sink=True,
            kv_history_chunks=18,
            blocks=8,
            blocks_per_rank=8 // groups,
        )
    )
    assert plan.schedule == expected.schedule
    assert plan.num_slots == expected.num_slots
    assert all(
        plan.task(slot, rank) == expected.task(slot, rank)
        for slot in range(plan.num_slots)
        for rank in range(plan.world)
    )


@pytest.mark.parametrize("output_type", ["np", "latent"])
def test_prepare_video_output_leaves_legacy_output_unchanged(output_type):
    output = DiffusionOutput(output=torch.zeros(1, 3, 1, 2, 2))
    assert prepare_video_output(output, output_type=output_type) is output
    assert output.media is None


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("output_type", ["np", "latent"])
def test_video_output_preserves_legacy_values(dtype, output_type):
    video = torch.linspace(-2, 2, 257, dtype=dtype).reshape(1, 1, 1, 1, 257).repeat(1, 3, 2, 1, 1)
    output = DiffusionOutput(
        media=DiffusionMediaOutput(
            video=VideoMediaOutput(
                tensor=video,
                spec=VideoTensorSpec(
                    layout=VideoTensorLayout.BCTHW,
                    encoding=VideoTensorEncoding.NORMALIZED_FLOAT,
                    value_range=VideoValueRange.NEGATIVE_ONE_TO_ONE,
                ),
            )
        )
    )
    prepared = prepare_video_output(output, output_type=output_type)
    if output_type == "latent":
        assert prepared.media is None
        assert prepared.output is video
        return
    typed = prepared.media.video
    assert typed.tensor is video
    assert typed.spec.preserve_input_dtype
    actual = reduce_video_to_uint8_frames(
        typed.tensor, do_denormalize=True, preserve_input_dtype=typed.spec.preserve_input_dtype
    )
    floats = VideoProcessor(vae_scale_factor=8).postprocess_video(video, output_type="np")
    expected = np.rint(np.clip(floats, 0, 1) * 255).astype(np.uint8)
    np.testing.assert_array_equal(actual.numpy(), expected)


@pytest.mark.parametrize("groups", [1, 2])
def test_physis_plan_has_only_noisy_steps_and_matching_step_history(groups):
    plan = build_physis_cell_plan(
        chunks=24, step_replicas=4, layer_groups=groups, blocks=8, blocks_per_rank=8 // groups
    )
    cells = [
        plan.task(slot, rank)
        for slot in range(plan.num_slots)
        for rank in range(plan.world)
        if plan.task(slot, rank) is not None
    ]
    assert len(cells) == 23 * 4 * 8
    assert {step for _, step, _ in cells} == {0, 1, 2, 3}
    assert not plan.schedule.same_step_has_sink
    assert clean_history_cells(plan.schedule, num_blocks=8) == {cell for cell in cells if cell[0] >= 23 - 18}
    for slot in range(plan.num_slots):
        assert not plan.transfers(slot)
        for rank in range(plan.world):
            task = plan.task(slot, rank)
            if task is None:
                continue
            chunk, step, block = task
            assert [source.version for source in plan.sources(task, rank)] == [
                (previous, step, block) for previous in range(max(0, chunk - 18), chunk)
            ]


def test_physis_wan_sizes_external_sink_separately():
    from vllm_omni.diffusion.models.physis.wan.pipeline_physis_wan import PhysisWanPipeline

    pipeline = PhysisWanPipeline.__new__(PhysisWanPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.step_replicas = pipeline._default_denoise = 4
    pipeline.block_size = 1
    pipeline.max_chunk_tokens = 8
    pipeline.max_history_chunks = 18
    pipeline.latent_shape = (1, 16, 1, 2, 4)
    pipeline.transformer = SimpleNamespace(
        local_num_layers=2, num_heads=3, head_dim=8, seq_len_for_latent=lambda shape: shape[2] * shape[3] * shape[4]
    )

    spec = pipeline.ar_diffusion_noisy_kv_spec()

    assert spec.max_history_versions == 18
    assert spec.max_chunk_tokens == 8
    assert spec.max_external_sink_tokens == 24
    assert not spec.materialize_sink_key


@pytest.mark.parametrize("fail_at", ["capture", "adapter"])
def test_physis_wan_releases_external_sink_before_tail_on_failure(monkeypatch, fail_at):
    from vllm_omni.diffusion.distributed.noisy_pipeline_parallel.noisy_pp_executor import (
        ARDiffusionCellContext,
        CellRunSpec,
        CellTopology,
    )
    from vllm_omni.diffusion.models.physis.wan import pipeline_physis_wan as wan
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import ARDiffusionNoisyKVSpec, NoisyKVCache, NoisyKVState

    class Transformer(torch.nn.Linear):
        num_layers = local_num_layers = 1

        def prepare_cell(self, _prompt):
            pass

    pipeline = wan.PhysisWanPipeline.__new__(wan.PhysisWanPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.transformer = Transformer(1, 1)
    pipeline.profile = wan.WAN21_1_3B
    pipeline.latent_shape = (1, 1, 1, 1, 1)
    pipeline.block_size, pipeline.default_chunks = 1, 2
    pipeline.step_replicas, pipeline.layer_groups = 4, 1
    spec = ARDiffusionNoisyKVSpec(1, 1, 1, 1, 1, 18, max_external_sink_tokens=3)
    cache = NoisyKVCache(
        spec, dtype=torch.float32, device=torch.device("cpu"), layer_groups=1, max_batch_size=1, step_replicas=4
    )
    state = NoisyKVState(cache)
    ctx = ARDiffusionCellContext(CellRunSpec(CellTopology(4, 1)), state)
    pipeline._chunk_ctx = ctx
    monkeypatch.setattr(pipeline, "_encode_prompt", lambda *_: torch.zeros(1, 1, 1))
    monkeypatch.setattr(pipeline, "_sink_forward", lambda latent, *_, **__: torch.zeros_like(latent))
    page = torch.zeros(3, 1, 1)

    def capture(owner, _latent, *, pp, kv):
        assert (owner, pp, kv) == ("session", None, state)
        kv.store_external_sink(owner, 0, page, page)
        if fail_at == "capture":
            raise RuntimeError("injected sink capture failure")

    def create_adapter(*args, **kwargs):
        raise RuntimeError("injected sink adapter failure")

    monkeypatch.setattr(pipeline, "_prepare_clean_sink", capture)
    monkeypatch.setattr(wan, "PhysisWanCell", create_adapter)
    request = OmniDiffusionRequest(
        prompt="x",
        request_id="request",
        sampling_params=OmniDiffusionSamplingParams(num_frames=13, seed=0, extra_args={"session_id": "session"}),
    )
    with pytest.raises(RuntimeError, match=f"injected sink {fail_at} failure"):
        pipeline.forward(request)

    assert not ctx.pending
    state.store_external_sink("next", 0, page, page)
