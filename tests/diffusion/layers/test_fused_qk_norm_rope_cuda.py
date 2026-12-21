# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.diffusion.layers.test_fused_qk_norm_rope import _FLUX2_HEAD_DIM, _flux2_inputs
from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1), pytest.mark.diffusion]


# The eager chain it reproduces uses CUDA's vllm_c RMSNorm provider; ROCm's is native.
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
@pytest.mark.parametrize("cuda_rms_norm", [False, True])
def test_fused_joint_qkv_norm_rope_matches_flux2_eager_chain(cuda_rms_norm):
    """Against the chain Flux.2's double block runs today: vLLM RMSNorm per
    stream, cat (text first), interleaved RoPE via RotaryEmbedding. With
    ``cuda_rms_norm`` the fused output must be bit-identical to it."""
    from vllm import ir
    from vllm.config import VllmConfig, set_current_vllm_config
    from vllm.model_executor.layers.layernorm import RMSNorm

    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_joint_qkv_norm_rope
    from vllm_omni.diffusion.layers.rope import RotaryEmbedding, apply_rope_to_qk
    from vllm_omni.platforms import current_omni_platform

    batch, txt_len, img_len = 2, 128, 1024
    (q0, k0, v0, q1, k1, v1), weights, _ = _flux2_inputs(batch, txt_len, img_len, heads=8)
    norms = []
    config = VllmConfig()
    with set_current_vllm_config(config), current_omni_platform.get_default_ir_op_priority(config).set_priority():
        for w in weights:
            norm = RMSNorm(_FLUX2_HEAD_DIM, eps=1e-6).cuda().to(torch.bfloat16)
            norm.weight.data.copy_(w)
            norms.append(norm)
        norm_added_q, norm_added_k, norm_q, norm_k = norms
        # Flux2PosEmbed-style [S, D/2] theta-width cos/sin shared by the batch.
        freqs = torch.randn(txt_len + img_len, _FLUX2_HEAD_DIM // 2, device="cuda", dtype=torch.float32)
        cos, sin = torch.cos(freqs), torch.sin(freqs)
        rope = RotaryEmbedding(is_neox_style=False)

        # The production provider of the eager chain; the CUDA-matching mode reproduces it.
        assert ir.ops.rms_norm.dispatch(q1, norm_q.weight, 1e-6, None).provider == "vllm_c"
        exp_q = torch.cat([norm_added_q(q0), norm_q(q1)], dim=1)
        exp_k = torch.cat([norm_added_k(k0), norm_k(k1)], dim=1)
        exp_v = torch.cat([v0, v1], dim=1)
        exp_q, exp_k = apply_rope_to_qk(rope, exp_q, exp_k, (cos, sin))

    table = torch.cat((cos, sin), dim=-1).to(torch.bfloat16)
    table = table.unsqueeze(0).expand(batch, -1, -1).reshape(-1, _FLUX2_HEAD_DIM)
    act_q, act_k, act_v = fused_joint_qkv_norm_rope(
        q0,
        k0,
        v0,
        q1,
        k1,
        v1,
        norm_added_q.weight,
        norm_added_k.weight,
        norm_q.weight,
        norm_k.weight,
        table,
        1e-6,
        cuda_rms_norm=cuda_rms_norm,
    )
    if cuda_rms_norm:
        assert torch.equal(act_q.view(torch.int16), exp_q.view(torch.int16))
        assert torch.equal(act_k.view(torch.int16), exp_k.view(torch.int16))
    else:
        torch.testing.assert_close(act_q, exp_q, atol=0.0625, rtol=0.02)
        torch.testing.assert_close(act_k, exp_k, atol=0.0625, rtol=0.02)
    assert torch.equal(act_v, exp_v)
