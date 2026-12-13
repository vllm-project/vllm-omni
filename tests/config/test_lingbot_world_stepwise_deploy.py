# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The LingBot stepwise deploy config must keep serving on the AR-Diffusion path.

`WS /v1/realtime/video` only reaches the stepwise code when the stage selects the
AR-Diffusion runner and asks for streamed step execution, so those fields are
pinned here rather than left to drift.
"""

from __future__ import annotations

import pytest

from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.stage_config import load_deploy_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_DEPLOY = "lingbot_world_v2_stepwise.yaml"
_MULTI_DEPLOY = "lingbot_world_v2_stepwise_multi.yaml"


@pytest.fixture(params=[_DEPLOY, _MULTI_DEPLOY])
def stage(request):
    deploy = load_deploy_config(get_deploy_config_path(request.param))
    assert deploy.dtype == "bfloat16"
    (stage,) = deploy.stages
    return stage


def test_stage_selects_the_ar_diffusion_engine_and_pipeline(stage) -> None:
    assert stage.model_class_name == "LingBotWorldCausalDMDPipeline"
    assert stage.engine_extras["engine_backend"] == "vllm_omni.experimental.ar_diffusion.engine.ARDiffusionEngine"


def test_stage_requests_streamed_step_execution_on_one_sequence(stage) -> None:
    assert stage.step_execution is True
    assert stage.engine_extras["streaming_output"] is True
    # AR-Diffusion binds one session per runner invocation; batching requests
    # would break that contract, so the runner rejects max_num_seqs > 1.
    assert stage.max_num_seqs == 1
    assert stage.default_sampling_params["num_inference_steps"] == 4


def test_stage_declares_the_fixed_ar_cache_geometry(stage) -> None:
    model_config = stage.engine_extras["model_config"]
    # The KV cache geometry is fixed at load time, so a served request must ask
    # for exactly this resolution.
    assert model_config["lingbot_reuse_last_step_kv"] is False
    assert model_config["ar_diffusion_height"] == 480
    assert model_config["ar_diffusion_width"] == 832
    assert model_config["ar_diffusion_kv_config"]["gpu_memory_fraction"] == 0.6


def test_stepwise_single_device_profile_is_eager_bf16() -> None:
    deploy = load_deploy_config(get_deploy_config_path(_DEPLOY))
    (stage,) = deploy.stages
    model = stage.engine_extras["model_config"]
    assert not deploy.platforms
    assert stage.devices == "0"
    assert stage.enforce_eager is True
    assert stage.engine_extras.get("quantization_config") is None
    assert not model.get("lingbot_sp_fast_path")
    assert not model.get("lingbot_vae_decode_fast_path")
    assert model["ar_diffusion_kv_config"] == {"gpu_memory_fraction": 0.6, "warmup_cudagraph": True}


def test_stepwise_multi_device_profile_keeps_full_clean_kv_and_camera_precision() -> None:
    deploy = load_deploy_config(get_deploy_config_path(_MULTI_DEPLOY))
    (stage,) = deploy.stages
    model = stage.engine_extras["model_config"]
    assert stage.devices == "0,1"
    assert stage.enforce_eager is False
    assert stage.engine_extras["parallel_config"] == {
        "tensor_parallel_size": 1,
        "sequence_parallel_size": 2,
        "ulysses_degree": 2,
        "ring_degree": 1,
    }
    assert model["lingbot_sp_fast_path"] is True
    assert model["lingbot_vae_decode_fast_path"] == "fused"
    assert model["ar_diffusion_kv_config"]["warmup_cudagraph"] is True
    assert model["ar_diffusion_kv_config"]["superpage_tokens"] == 160
    assert stage.default_sampling_params["num_inference_steps"] == 4
    quant = stage.engine_extras["quantization_config"]
    assert quant["method"] == "fp8"
    assert set(quant["ignored_layers"]) == {
        *(f"transformer.blocks.{i}.cam_injector_layer{j}" for i in range(40) for j in (1, 2)),
        "transformer.c2ws_hidden_states_layer1",
        "transformer.c2ws_hidden_states_layer2",
    }
