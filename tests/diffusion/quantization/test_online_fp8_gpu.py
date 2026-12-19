# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exercise online FP8 loading and inference through the native CUDA path."""

import pytest
import torch
from torch.nn import functional as F
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.layers.linear import ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import Fp8PerTensorOnlineLinearMethod
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.parametrize("method", ["fp8", "fp8_per_tensor"])
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_online_fp8_loads_bf16_weights_and_runs_native_kernel(method):
    ignored_key = "ignored_layers" if method == "fp8" else "ignore"
    config = build_quant_config(method, **{ignored_key: ["skip"]})
    od_config = OmniDiffusionConfig(model="test", dtype=torch.bfloat16, quantization_config=config)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), od_config)

    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            backend="nccl",
        )
        with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16), torch.device("cuda:0"):
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
            layer = ReplicatedLinear(
                128, 128, bias=False, params_dtype=torch.bfloat16, quant_config=config, prefix="linear", disable_tp=True
            )
            assert isinstance(layer.quant_method, Fp8PerTensorOnlineLinearMethod)
            assert layer.weight.is_meta

            generator = torch.Generator(device="cuda").manual_seed(42)
            weights = torch.randn(128, 128, generator=generator, dtype=torch.bfloat16) / 128**0.5
            inputs = torch.randn(32, 128, generator=generator, dtype=torch.bfloat16)
            expected = F.linear(inputs, weights).float()

            # This is the loader installed by the native online quantizer.
            # It materializes and quantizes the BF16 checkpoint in one pass.
            layer.weight.weight_loader(layer.weight, weights)
            assert layer.weight.dtype == torch.float8_e4m3fn
            actual = layer(inputs)[0].float()
            relative_mse = (actual - expected).square().mean() / expected.square().mean()
            assert relative_mse.item() < 0.002

            ignored = ReplicatedLinear(
                128, 128, bias=False, params_dtype=torch.bfloat16, quant_config=config, prefix="skip", disable_tp=True
            )
            assert isinstance(ignored.quant_method, UnquantizedLinearMethod)
            assert ignored.weight.dtype == torch.bfloat16
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_wan_online_fp8_qk_bf16_v():
    from vllm_omni.diffusion.models.wan2_2.wan2_2_transformer import WanTransformer3DModel

    config = build_quant_config("fp8", wan_bf16_v_blocks="all")
    od_config = OmniDiffusionConfig(model="test", dtype=torch.bfloat16, quantization_config=config)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), od_config)
    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            backend="nccl",
        )
        with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16), torch.device("cuda:0"):
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
            model = WanTransformer3DModel(
                num_attention_heads=2,
                attention_head_dim=64,
                text_dim=128,
                freq_dim=128,
                ffn_dim=256,
                num_layers=1,
                layer_pp_world=1,
                quant_config=config,
            )
            attn = model.blocks[0].attn1
            generator = torch.Generator(device="cuda").manual_seed(11516)
            weights = {}
            for proj in "qkv":
                prefix = f"blocks.0.attn1.to_{proj}"
                weights[prefix + ".weight"] = torch.randn(128, 128, generator=generator) / 128**0.5
                weights[prefix + ".bias"] = torch.randn(128, generator=generator) / 128**0.5
            model.load_weights(weights.items())
            assert attn.to_qk.weight.dtype == torch.float8_e4m3fn
            assert attn.to_qk.weight.numel() == 2 * 128**2
            assert attn.to_v.weight.dtype == torch.bfloat16
            assert torch.equal(attn.to_v.weight, weights["blocks.0.attn1.to_v.weight"])
            inputs = torch.randn(2, 32, 128, generator=generator)
            for proj, output in zip("qkv", attn._project_qkv(inputs), strict=True):
                prefix = f"blocks.0.attn1.to_{proj}"
                expected = F.linear(inputs, weights[prefix + ".weight"], weights[prefix + ".bias"])
                if proj == "v":
                    torch.testing.assert_close(output, expected)
                else:
                    relative_mse = (
                        output.float() - expected.float()
                    ).square().mean() / expected.float().square().mean()
                    assert relative_mse.item() < 0.002
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


@pytest.mark.parametrize("projection", ["qkv", "row"])
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_bagel_generation_expert_online_fp8_loading(projection):
    from vllm_omni.diffusion.models.bagel.mot.mot_qkv_parallel_linear import MoTQKVParallelLinear
    from vllm_omni.diffusion.models.bagel.mot.mot_row_parallel_linear import MoTRowParallelLinear

    config = build_quant_config("fp8")
    od_config = OmniDiffusionConfig(model="test", dtype=torch.bfloat16, quantization_config=config)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), od_config)
    try:
        init_distributed_environment(
            world_size=1,
            rank=0,
            local_rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{get_open_port()}",
            backend="nccl",
        )
        with set_current_vllm_config(vllm_config), set_default_torch_dtype(torch.bfloat16), torch.device("cuda:0"):
            initialize_model_parallel(tensor_model_parallel_size=1, pipeline_model_parallel_size=1)
            kwargs = dict(bias=False, params_dtype=torch.bfloat16, quant_config=config, disable_tp=True)
            layer = (
                MoTQKVParallelLinear(128, 64, 2, **kwargs)
                if projection == "qkv"
                else MoTRowParallelLinear(128, 128, **kwargs)
            )
            generator = torch.Generator(device="cuda").manual_seed(42)
            expert_weights = []
            for expert in (layer, layer.gen_exp):
                shards = []
                for shard in ("q", "k", "v") if projection == "qkv" else (None,):
                    weights = torch.randn(128, 128, generator=generator, dtype=torch.bfloat16) / 128**0.5
                    shards.append(weights)
                    loader = expert.weight.weight_loader
                    if shard is None:
                        loader(expert.weight, weights)
                    else:
                        loader(expert.weight, weights, shard)
                expert_weights.append(torch.cat(shards))
                assert expert.weight.dtype == torch.float8_e4m3fn

            inputs = torch.randn(32, 128, generator=generator, dtype=torch.bfloat16)
            text_indices = torch.arange(0, 16)
            vae_indices = torch.arange(16, 32)
            expected = torch.cat([F.linear(inputs[:16], expert_weights[0]), F.linear(inputs[16:], expert_weights[1])])
            actual = layer(inputs, text_indices=text_indices, vae_indices=vae_indices)[0]
            relative_mse = (actual.float() - expected.float()).square().mean() / expected.float().square().mean()
            assert relative_mse.item() < 0.002
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
