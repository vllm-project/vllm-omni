# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.sam3 import sam3_model
from vllm_omni.diffusion.models.sam3.sam3_rope_kernel import can_use_rope_kernel, rope_pairs

pytestmark = [pytest.mark.core_model]


def _inputs(dtype, tokens=37, heads=3, batch=2, dim=64, device="cpu"):
    torch.manual_seed(0)
    qkv = torch.randn(batch, tokens, heads, 3 * dim, device=device).to(dtype)
    q, k = qkv[..., :dim].transpose(1, 2), qkv[..., dim : 2 * dim].transpose(1, 2)
    angles = torch.rand(1, tokens, dim // 2, device=device) * 6.0
    cos, sin = (f(angles).repeat_interleave(2, dim=-1) for f in (torch.cos, torch.sin))
    return q, k, cos, sin


def _eager(q, k, cos, sin):
    rotate = sam3_model.rotate_pairwise
    q_embed, k_embed = q.float(), k.float()
    return (q_embed * cos + rotate(q_embed) * sin).type_as(q), (k_embed * cos + rotate(k_embed) * sin).type_as(k)


@pytest.mark.cpu
def test_kernel_is_not_used_on_cpu_and_the_eager_path_is_unchanged():
    q, k, cos, sin = _inputs(torch.bfloat16)
    assert not can_use_rope_kernel(q, cos, sin)
    for out, ref in zip(sam3_model.apply_rotary_pos_emb_2d(q, k, cos, sin), _eager(q, k, cos, sin)):
        assert torch.equal(out, ref)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("tokens", [1, 37, 576])
def test_kernel_matches_eager_within_one_rounding_step(dtype, tokens):
    q, k, cos, sin = _inputs(dtype, tokens=tokens, device="cuda")
    assert can_use_rope_kernel(q, cos, sin)
    for out, ref in zip(sam3_model.apply_rotary_pos_emb_2d(q, k, cos, sin), _eager(q, k, cos, sin)):
        assert out.dtype == dtype and out.shape == ref.shape
        assert out.is_contiguous() or out.stride(-1) == 1
        eps = torch.finfo(dtype).eps
        torch.testing.assert_close(out.float(), ref.float(), atol=4 * eps, rtol=2 * eps)
    out = rope_pairs(q, cos, sin)
    assert out.shape == q.shape


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_kernel_declines_what_it_cannot_handle():
    q, _, cos, sin = _inputs(torch.bfloat16, device="cuda")
    assert not can_use_rope_kernel(q, cos.bfloat16(), sin.bfloat16()), "tables must be fp32 like the eager path"
    assert not can_use_rope_kernel(q[..., :48], cos[..., :48], sin[..., :48]), "dim must be a power of two"
    assert not can_use_rope_kernel(q.transpose(2, 3), cos, sin), "rows must be dense"
    assert not can_use_rope_kernel(q, cos[:, :5], sin[:, :5]), "tables must cover every token"


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
def test_kernel_is_only_used_on_rocm(monkeypatch):
    q, _, cos, sin = _inputs(torch.bfloat16, device="cuda")
    assert can_use_rope_kernel(q, cos, sin)
    monkeypatch.setattr(torch.version, "hip", None)
    assert not can_use_rope_kernel(q, cos, sin)
