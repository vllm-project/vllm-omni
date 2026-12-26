# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check quantization routing through the FLUX.2-dev and Klein transformers."""

import pytest
from torch import nn
from vllm.model_executor.layers.linear import UnquantizedLinearMethod

from vllm_omni.diffusion.models.flux2 import flux2_transformer
from vllm_omni.diffusion.models.flux2_klein import flux2_klein_transformer
from vllm_omni.quantization import build_quant_config

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize("transformer", [flux2_transformer, flux2_klein_transformer], ids=["dev", "klein"])
def test_flux2_propagates_online_quant_config_to_all_transformer_blocks(mocker, transformer):
    tp = mocker.patch("vllm.distributed.parallel_state.get_tp_group").return_value
    tp.world_size, tp.rank_in_group = 1, 0
    mocker.patch.object(transformer, "Attention", nn.Identity)
    quant_config = build_quant_config("fp8")
    prefixes = {}

    def record_prefix(layer, prefix):
        prefixes[layer] = prefix
        return UnquantizedLinearMethod()

    mocker.patch.object(quant_config, "get_quant_method", side_effect=record_prefix)
    model = transformer.Flux2Transformer2DModel(
        in_channels=4,
        out_channels=4,
        num_layers=2,
        num_single_layers=3,
        attention_head_dim=8,
        num_attention_heads=2,
        joint_attention_dim=16,
        timestep_guidance_channels=8,
        axes_dims_rope=(2, 2, 2, 2),
        quant_config=quant_config,
    )

    expected = {
        f"transformer_blocks.{i}.{stream}.{projection}"
        for i in range(2)
        for stream in ("ff", "ff_context")
        for projection in ("linear_in", "linear_out")
    }
    expected.update(f"transformer_blocks.{i}.attn.to_qkv" for i in range(2))
    expected.update(f"single_transformer_blocks.{i}.attn.to_qkv_mlp_proj" for i in range(3))
    for name in expected:
        assert prefixes[model.get_submodule(name)] == name

    assert isinstance(model.x_embedder, nn.Linear)
    assert isinstance(model.context_embedder, nn.Linear)
    assert isinstance(model.proj_out, nn.Linear)
