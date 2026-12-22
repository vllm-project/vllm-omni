# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.cosmos3.transformer_cosmos3 import Cosmos3GatedMLP, Cosmos3NPUFusedGatedMLP

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.usefixtures("_single_rank_tensor_parallel")]


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("tokens", [28, 1024, 6440], ids=["text", "image", "video"])
@torch.inference_mode()
def test_packed_ffn_bf16_matches_separate_projections(tokens: int, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch_npu

    generator = torch.Generator().manual_seed(42)
    reference = Cosmos3GatedMLP(4096, 12288).to(device="npu", dtype=torch.bfloat16)
    packed = Cosmos3NPUFusedGatedMLP(4096, 12288, "mlp").to(device="npu", dtype=torch.bfloat16)
    for weight in reference.parameters():
        weight.copy_(torch.randn(weight.shape, generator=generator) * weight.shape[-1] ** -0.5)
    packed.gate_up_proj.weight.copy_(torch.cat((reference.gate_proj.weight, reference.up_proj.weight)))
    packed.down_proj.weight.copy_(reference.down_proj.weight)
    x = torch.randn(1, tokens, 4096, generator=generator).to(device="npu", dtype=torch.bfloat16)

    swiglu = torch_npu.npu_swiglu
    calls = []

    def capture_swiglu(tensor, dim):
        result = swiglu(tensor, dim=dim)
        calls.append((tensor, result))
        return result

    monkeypatch.setattr(torch_npu, "npu_swiglu", capture_swiglu)
    expected = reference(x)
    actual = packed(x)
    assert len(calls) == 1
    gate_up, activation = calls[0]
    gate, up = gate_up.chunk(2, dim=-1)
    torch.testing.assert_close(gate, reference.gate_proj(x), rtol=0.02, atol=0.02)
    torch.testing.assert_close(up, reference.up_proj(x), rtol=0.02, atol=0.02)
    torch.testing.assert_close(activation, F.silu(gate) * up, rtol=0.02, atol=0.02)
    assert actual.dtype == torch.bfloat16 and actual.shape == x.shape
    assert torch.isfinite(actual).all()
    torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.03)
    assert (actual.float() - expected.float()).norm() < 0.01 * expected.float().norm()
