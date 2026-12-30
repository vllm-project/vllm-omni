# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""
E2E offline tests for Omni model with video input and audio output.

``test_video_to_audio`` loads production ``qwen3_omni_moe.yaml``. Deploy
projection into ``VllmConfig`` and ``SamplingParams`` is covered by
``tests/engine/test_qwen3_omni_deploy_projection.py`` and does not launch
the 30B model.

Thinking stays on ``advanced_model`` (CUDA Merge). Captioner is ``slow``
so the weekly single-GPU sweep
(``slow and H100 and omni and cards_1``) runs it, and Merge/Nightly do not.
Each model still has its own OmniRunner.

Abort / sleep-admission coverage is in ``test_qwen3_omni_colocate_async.py``.
"""

import asyncio
import os

os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"

import pytest
from vllm import SamplingParams

from tests.helpers.mark import hardware_test
from tests.helpers.media import generate_synthetic_video
from tests.helpers.runtime import QWEN3_OMNI_COLD_STAGE_INIT_TIMEOUT_S, AsyncOmniParams
from tests.helpers.stage_config import get_deploy_config_path, modify_stage_config
from vllm_omni.platforms import current_omni_platform

models = ["Qwen/Qwen3-Omni-30B-A3B-Instruct"]
_CAPTIONER = "Qwen/Qwen3-Omni-30B-A3B-Captioner"
_THINKING = "Qwen/Qwen3-Omni-30B-A3B-Thinking"

# Packaged production deploy for the Instruct video case. Its ``platforms:``
# section selects rocm/xpu/cuda deltas. CUDA leaves ``enforce_eager`` unset
# (cudagraphs on). Thinker-only stays on the CI deploy, so it does not reuse
# this runner.
_PRODUCTION_DEPLOY = get_deploy_config_path("qwen3_omni_moe.yaml")

# Thinker-only cases stay on the CI deploy. Eager mode there is the existing
# smoke bound, not a production requirement. XPU's CI overlay already sets it.
_CI_DEPLOY = get_deploy_config_path("ci/qwen3_omni_moe.yaml")


def get_cuda_graph_config():
    return modify_stage_config(
        _CI_DEPLOY,
        updates={
            "stages": {
                0: {"enforce_eager": True},
                1: {"enforce_eager": True},
            },
        },
    )


if current_omni_platform.is_xpu():
    thinker_stage_configs = [_CI_DEPLOY]
else:
    thinker_stage_configs = [get_cuda_graph_config()]

# The third item is OmniRunner kwargs. Only ROCm receives the bounded per-stage
# cold-NFS allowance; the runner's existing 1800s overall deadline is retained.
_STAGE_INIT = {"stage_init_timeout": QWEN3_OMNI_COLD_STAGE_INIT_TIMEOUT_S} if current_omni_platform.is_rocm() else {}
test_params = [(model, _PRODUCTION_DEPLOY, _STAGE_INIT) for model in models]
# The resolver drops audio stages when the HF config has no audio output, so
# thinker-only models can load this CI deploy without the full pipeline.
captioner_test_params = [(_CAPTIONER, stage_config, _STAGE_INIT) for stage_config in thinker_stage_configs]
thinking_test_params = [(_THINKING, stage_config, _STAGE_INIT) for stage_config in thinker_stage_configs]


def get_question(prompt_type="video"):
    prompts = {
        "video": "Describe the video briefly.",
    }
    return prompts.get(prompt_type, prompts["video"])


@pytest.mark.advanced_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=2)
@pytest.mark.parametrize("omni_runner", test_params, indirect=True)
def test_video_to_audio(omni_runner, offline_client) -> None:
    """Test processing video, generating audio output."""
    video = generate_synthetic_video(224, 224, 300)["np_array"]

    request_config = {"prompts": get_question(), "videos": video, "modalities": ["audio"]}

    # Test single completion
    offline_client.send_omni_request(request_config)


def _check_thinker_only_request(offline_client) -> None:
    request_config = {"prompts": "what color is the sky?", "modalities": ["text"]}
    offline_client.send_omni_request(request_config)


@pytest.mark.slow
@pytest.mark.omni
@hardware_test(res={"cuda": ["H100", "B200"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_runner", captioner_test_params, indirect=True)
def test_captioner_thinker_only_model_request(omni_runner, offline_client) -> None:
    _check_thinker_only_request(offline_client)


@pytest.mark.advanced_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("omni_runner", thinking_test_params, indirect=True)
def test_thinking_thinker_only_model_request(omni_runner, offline_client) -> None:
    _check_thinker_only_request(offline_client)


def _codec_budget_deploy() -> str:
    return modify_stage_config(
        _CI_DEPLOY,
        updates={
            "async_chunk": False,
            "platforms.cuda.cuda_mps": False,
            "stages": {
                0: {"enforce_eager": True},
                1: {"enforce_eager": True},
                2: {
                    "devices": "1",
                    "enforce_eager": True,
                    "max_num_batched_tokens": 512,
                    "max_model_len": 512,
                    "gpu_memory_utilization": 0.15,
                },
            },
        },
    )


@pytest.mark.core_model
@pytest.mark.omni
@hardware_test(res={"cuda": "H100"}, num_cards=2)
@pytest.mark.asyncio
@pytest.mark.parametrize(
    "async_omni_runner_function",
    [AsyncOmniParams(model=models[0], deploy_config=_codec_budget_deploy())],
    indirect=True,
)
async def test_oversized_full_payload_is_request_local(async_omni_runner_function):
    """A 33-frame Talker output must not block a 32-frame Code2Wav input."""
    engine = async_omni_runner_function.engine
    prompt = {
        "prompt": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\nSay hello.<|im_end|>\n<|im_start|>assistant\n"
        )
    }

    async def generate(request_id: str, frames: int) -> int:
        # Force non-stop text and valid codec IDs so dummy weights produce exactly 16 tokens per frame.
        params = [
            SamplingParams(temperature=0, max_tokens=8, allowed_token_ids=[1000]),
            SamplingParams(temperature=0, max_tokens=frames, detokenize=False, allowed_token_ids=[1]),
            SamplingParams(temperature=0, max_tokens=1),
        ]
        samples = 0
        async for output in engine.generate(
            prompt, request_id=request_id, sampling_params_list=params, output_modalities=["audio"]
        ):
            if output.final_output_type == "audio":
                audio = output.multimodal_output["audio"]
                samples += sum(chunk.numel() for chunk in (audio if isinstance(audio, list) else [audio]))
        return samples

    async def expect_rejection() -> None:
        with pytest.raises(RuntimeError, match="full payload requires 528 tokens, but max_num_scheduled_tokens is 512"):
            await generate("oversized", 33)

    _, exact = await asyncio.wait_for(asyncio.gather(expect_rejection(), generate("exact", 32)), timeout=120)
    assert exact > 0
    assert await asyncio.wait_for(generate("after-error", 8), timeout=120) > 0
