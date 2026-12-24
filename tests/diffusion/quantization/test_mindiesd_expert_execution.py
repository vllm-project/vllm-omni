# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.parametrize(
    "mode",
    [
        pytest.param("int8", marks=[*hardware_marks(res={"npu": "A2"}), *hardware_marks(res={"npu": "A3"})]),
        pytest.param("mxfp8", marks=hardware_marks(res={"npu": "A5"})),
    ],
)
def test_online_and_serialized_experts_match_dense_reference(mode):
    import torch
    import torch.nn.functional as F
    import torch_npu
    from mindiesd.utils.get_platform import get_npu_device

    from vllm_omni.platforms.npu.layers.moe.expert_weight_quantization import quantize_expert_weight
    from vllm_omni.platforms.npu.layers.moe.mindiesd_moe import MindIESDFusedMoE, MindIESDRoutedExperts
    from vllm_omni.quantization.int8_config import DiffusionInt8Config
    from vllm_omni.quantization.mxfp8_config import DiffusionMXFP8Config

    if get_npu_device().name not in (("A5",) if mode == "mxfp8" else ("A2", "A3")):
        pytest.skip(f"{mode} requires a matching Ascend device")

    torch.manual_seed(42)
    hidden = 256
    weights = torch.randn(4, 3, hidden, hidden, dtype=torch.bfloat16) * 0.03
    inputs = torch.randn(16, hidden, dtype=torch.bfloat16)
    logits = torch.randn(16, 4)
    top_scores, ids = logits.topk(2)
    scores = top_scores.softmax(-1)
    reference = torch.zeros_like(inputs, dtype=torch.float32)
    for expert, (gate, up, down) in enumerate(weights.float()):
        result = F.linear(F.silu(F.linear(inputs.float(), gate)) * F.linear(inputs.float(), up), down)
        reference += result * ((ids == expert) * scores).sum(-1, keepdim=True)

    outputs = []
    for serialized in (False, True):
        config = (
            DiffusionMXFP8Config(is_checkpoint_mxfp8_serialized=serialized)
            if mode == "mxfp8"
            else DiffusionInt8Config(is_checkpoint_int8_serialized=serialized, quantize_experts=True)
        )
        runner = Mock(spec=MindIESDFusedMoE, create_expert_quant_method=MindIESDFusedMoE.create_expert_quant_method)
        method = config.get_quant_method(runner, "experts")
        experts = MindIESDRoutedExperts(4, hidden, hidden, None, None, method, torch.bfloat16).to("npu")
        for expert, matrices in enumerate(weights):
            for shard, matrix in zip(("w1", "w3", "w2"), matrices):
                name = "w2" if shard == "w2" else "w13"
                matrix = matrix.npu()
                if serialized:
                    matrix, scale = quantize_expert_weight(matrix, mode)
                    experts.weight_loader(
                        getattr(experts, name + "_weight_scale"), scale, name, shard_id=shard, expert_id=expert
                    )
                experts.weight_loader(
                    getattr(experts, name + "_weight"), matrix, name, shard_id=shard, expert_id=expert
                )
        if mode == "int8":
            with pytest.raises(RuntimeError, match="must be packed to NZ"):
                method.apply(experts, inputs, logits)
        method.process_weights_after_loading(experts)
        if mode == "int8":
            assert torch_npu.get_npu_format(experts.w13_weight) == 29
            assert torch_npu.get_npu_format(experts.w2_weight) == 29
        output = method.apply(experts, inputs.npu(), logits.npu(), num_experts=4, top_k=2, renormalize=True)
        outputs.append(output.cpu().float())
    torch.testing.assert_close(*outputs, atol=0, rtol=0)
    assert F.cosine_similarity(outputs[0].flatten(), reference.flatten(), dim=0) > 0.99
