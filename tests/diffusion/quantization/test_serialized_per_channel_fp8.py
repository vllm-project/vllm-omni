# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Serialized per-channel FP8 checkpoints on the Marlin W8A16 path (GPUs without FP8 GEMMs)."""

import pytest
import torch
from torch import nn
from vllm.config import set_current_vllm_config
from vllm.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm.model_executor.kernels.linear.scaled_mm.marlin import MarlinFP8ScaledMMLinearKernel
from vllm.model_executor.layers.linear import LinearBase, ReplicatedLinear, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import modelopt
from vllm.utils.network_utils import get_open_port
from vllm.utils.torch_utils import set_default_torch_dtype

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.vllm_config import create_diffusion_vllm_config
from vllm_omni.quantization.fp8_config import SerializedPerChannelFp8Config, _PerChannelFp8LinearMethod

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def _config() -> SerializedPerChannelFp8Config:
    return SerializedPerChannelFp8Config.from_config(
        {
            "fmt": "e4m3",
            "weight_scheme": "per_channel",
            "activation_scheme": "dynamic_per_token",
            "quantized_modules": r"blocks\.\d+\.attn\.to_q\.weight",
        }
    )


@pytest.mark.cpu
def test_quantized_linear_layers_use_the_orig_dtype_method():
    config = _config()
    layer = LinearBase.__new__(LinearBase)
    nn.Module.__init__(layer)
    assert isinstance(config.get_quant_method(layer, "blocks.0.attn.to_q"), _PerChannelFp8LinearMethod)
    assert isinstance(config.get_quant_method(layer, "blocks.0.attn.to_k"), UnquantizedLinearMethod)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_per_channel_fp8_loads_and_runs_with_forced_marlin(monkeypatch):
    """Marlin's weight preparation reads ``layer.orig_dtype``; vLLM's per-channel scheme does not set it."""
    real_init = modelopt.init_fp8_linear_kernel

    def force_marlin(*args, **kwargs):
        kwargs["force_kernel"] = MarlinFP8ScaledMMLinearKernel
        return real_init(*args, **kwargs)

    monkeypatch.setattr(modelopt, "init_fp8_linear_kernel", force_marlin)

    config = _config()
    od_config = OmniDiffusionConfig(model="test", dtype=torch.bfloat16, quantization_config=config)
    vllm_config = create_diffusion_vllm_config(torch.device("cuda:0"), od_config)
    k, n = 256, 128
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
                k,
                n,
                bias=False,
                params_dtype=torch.bfloat16,
                quant_config=config,
                prefix="blocks.0.attn.to_q",
                disable_tp=True,
            )

            generator = torch.Generator(device="cuda").manual_seed(0)
            weight = torch.randn(n, k, generator=generator, dtype=torch.float32) / 16
            scale = weight.abs().amax(dim=1) / torch.finfo(torch.float8_e4m3fn).max
            qweight = (weight / scale[:, None]).to(torch.float8_e4m3fn)
            layer.weight.weight_loader(layer.weight, qweight)
            layer.weight_scale.weight_loader(layer.weight_scale, scale)
            layer.quant_method.process_weights_after_loading(layer)
            assert isinstance(layer.quant_method.kernel, MarlinFP8ScaledMMLinearKernel)

            inputs = torch.randn(8, k, generator=generator, dtype=torch.bfloat16)
            output, _ = layer(inputs)
            expected = inputs.float() @ (qweight.float() * scale[:, None]).t()
            torch.testing.assert_close(output.float(), expected, rtol=2e-2, atol=2e-2)
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
