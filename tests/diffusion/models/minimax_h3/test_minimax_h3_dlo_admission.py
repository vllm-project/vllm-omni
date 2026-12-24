# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MiniMax-H3 DLO wave membership before model execution."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.data import DiffusionParallelConfig, OmniDiffusionConfig
from vllm_omni.diffusion.registry import get_diffusion_pre_process_func
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched.request_scheduler import RequestScheduler
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.models.minimax_h3.conditioning import MiniMaxH3EncoderConditioning
from vllm_omni.model_executor.stage_input_processors.minimax_h3 import encoder2diffusion

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _config(tmp_path, *, parallel=None, partition="combined", **kwargs):
    return OmniDiffusionConfig(
        model=str(tmp_path),
        model_class_name="MiniMaxH3Pipeline",
        task_type=partition,
        max_num_seqs=2,
        parallel_config=DiffusionParallelConfig(data_parallel_size=2, **(parallel or {})),
        enable_distributed_layerwise_offload="diffusion_offload_config" not in kwargs,
        **kwargs,
    )


def _first_wave(config, prompts, *, frames=124, **extra):
    preprocess = get_diffusion_pre_process_func(config)
    scheduler = RequestScheduler()
    scheduler.initialize(config)
    for request_id, prompt in zip(("a", "b"), prompts, strict=True):
        sampling = OmniDiffusionSamplingParams(seed=0, num_frames=frames, extra_args=extra)
        request = OmniDiffusionRequest(prompt, sampling, request_id)
        scheduler.add_request(preprocess(request) if preprocess else request)
    return scheduler.schedule().scheduled_request_ids


@pytest.mark.parametrize(
    "parallel,media,expected",
    [
        ({}, {"image": "first.png"}, ["a", "b"]),
        ({}, {"video": "ref.mp4"}, ["a"]),
        ({"text_encoder_tp_size": 2}, {}, ["a"]),
        ({"vae_patch_parallel_size": 2}, {}, ["a"]),
        ({"ulysses_degree": 2}, {}, ["a"]),
    ],
)
def test_dlo_dp_wave_admission(tmp_path, parallel, media, expected):
    config = _config(tmp_path, parallel=parallel)
    assert _first_wave(config, ["text", {"prompt": "other", "multi_modal_data": media}]) == expected


def test_auto_partition_uses_checkpoint_layout(tmp_path):
    prompts = [{"prompt": key, "multi_modal_data": {key: key}} for key in ("image", "video")]
    (tmp_path / "fastvideo_inference.json").write_text('{"model_type": "ref2va"}')
    config = _config(tmp_path, partition="auto")
    config.model_class_name = "MiniMaxH3ModularPipeline"
    assert _first_wave(config, prompts) == ["a", "b"]
    assert _first_wave(config, prompts, long_video_mode="continuation") == ["a"]

    partition = tmp_path / "Ref2VA"
    partition.mkdir()
    (partition / "model_index.json").write_text("{}")
    assert _first_wave(config, prompts) == ["a"]
    assert _first_wave(_config(partition, partition="auto"), prompts, long_video_mode="continuation") == ["a", "b"]


def test_encoder_weight_collectives_preclude_independent_requests(tmp_path):
    config = _config(
        tmp_path,
        diffusion_offload_config={
            "mode": "layer",
            "components": ["dit", "text_encoder"],
            "layer_options": {
                "dit": {"weight_transfer": "allgather"},
                "text_encoder": {"weight_transfer": "allgather"},
            },
        },
    )
    assert _first_wave(config, ["text", "other"]) == ["a"]


@pytest.mark.parametrize("frames,expected", [(124, ["a", "b"]), (209, ["a"])])
@pytest.mark.parametrize("partition", ["combined", "fl2va"])
def test_continuation_uses_effective_windows(tmp_path, frames, expected, partition):
    prompts = ["text", {"prompt": "keyframe", "multi_modal_data": {"image": "first.png"}}]
    config = _config(tmp_path, partition=partition)
    assert _first_wave(config, prompts, frames=frames, long_video_mode="continuation") == expected


def _encoded_prompt(task, frames):
    payload = None
    if task:
        payload = MiniMaxH3EncoderConditioning(
            hidden_states=torch.zeros(3, 5120, dtype=torch.bfloat16),
            token_tags=torch.zeros(3, dtype=torch.long),
            task=task,
            height=32,
            width=32,
            num_frames=frames,
            latent_t=(frames - 5) // 17 * 5 + 2,
            audio_t=round(frames * 5 / 3),
            visual_condition=torch.ones(1, 96) if task != "t2va" else None,
            visual_condition_shapes=((1, 2, 2),) if task != "t2va" else (),
            keyframe_frame_indices=(0,) if task == "fl2va" else (),
        ).to_omni_payload()
    result = SimpleNamespace(outputs=[SimpleNamespace(multimodal_output=payload)])
    return encoder2diffusion([result], {"prompt": "source"})


@pytest.mark.parametrize(
    "task,frames,extra,expected",
    [
        ("fl2va", 124, {}, ["a", "b"]),
        ("ref2va", 124, {}, ["a"]),
        ("fl2va", 209, {"long_video_mode": "continuation"}, ["a"]),
        (None, 124, {}, ["a"]),
        (None, 124, {"task": "t2va"}, ["a", "b"]),
        (None, 124, {"task": "t2va", "long_video_mode": "continuation"}, ["a"]),
    ],
)
def test_split_stage_wave_admission(tmp_path, task, frames, extra, expected):
    config = _config(tmp_path, model_loaded={"text_encoder": False, "vae_encoder": False})
    prompts = [_encoded_prompt("t2va" if task else None, frames), _encoded_prompt(task, frames)]
    assert _first_wave(config, prompts, **extra) == expected


def test_split_stage_checks_encoded_duration_before_planning_windows(tmp_path):
    config = _config(tmp_path, model_loaded={"text_encoder": False, "vae_encoder": False})
    with pytest.raises(OmniClientError, match="output duration exceeds"):
        _first_wave(config, [_encoded_prompt("t2va", 379)] * 2, long_video_mode="continuation")


def test_continue_from_only_rejected_for_independent_requests(tmp_path):
    with pytest.raises(OmniClientError, match="continue_from.*DLO AllGather"):
        _first_wave(_config(tmp_path), ["a", "b"], continue_from="previous")
    shared = _config(tmp_path, parallel={"text_encoder_tp_size": 2})
    assert _first_wave(shared, ["a", "b"], continue_from="previous") == ["a"]
    assert get_diffusion_pre_process_func(_config(tmp_path, dlo_use_allgather=False)) is None


@pytest.mark.parametrize("mode", ["step_execution", "streaming_output"])
def test_step_scheduler_keeps_shared_conditioning(tmp_path, mode):
    config = _config(tmp_path, **{mode: True})
    assert get_diffusion_pre_process_func(config) is None
