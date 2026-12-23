# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GPU parity of the AITER MHA v4 backend's causal, span, prefix-slice and mask paths against SDPA."""

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.backends import aiter_mha_v4
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_HEADS = 4
_HEAD_DIM = 128


def _format_and_tolerance() -> tuple[str, float]:
    if current_omni_platform.get_gfx_arch() == "gfx950":
        return "bf16", 2e-2
    return "fp8", 1.5e-1


def _impl(causal: bool = False) -> aiter_mha_v4.AiterMhaV4Impl:
    format_name, _ = _format_and_tolerance()
    return aiter_mha_v4.AiterMhaV4Impl(
        num_heads=_HEADS,
        head_size=_HEAD_DIM,
        softmax_scale=_HEAD_DIM**-0.5,
        causal=causal,
        num_kv_heads=_HEADS,
        qkv_layout="BSHD",
        backend_kwargs={"format": format_name},
    )


def _qkv(batch: int, q_len: int, kv_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device="cuda").manual_seed(0)
    shape = (batch, q_len, _HEADS, _HEAD_DIM)
    query = torch.randn(shape, device="cuda", dtype=torch.bfloat16, generator=generator)
    key = torch.randn((batch, kv_len, _HEADS, _HEAD_DIM), device="cuda", dtype=torch.bfloat16, generator=generator)
    value = torch.randn((batch, kv_len, _HEADS, _HEAD_DIM), device="cuda", dtype=torch.bfloat16, generator=generator)
    return query, key, value


def _reference(query, key, value, attn_mask=None, is_causal=False) -> torch.Tensor:
    out = F.scaled_dot_product_attention(
        query.transpose(1, 2).float(),
        key.transpose(1, 2).float(),
        value.transpose(1, 2).float(),
        attn_mask=attn_mask,
        is_causal=is_causal,
        scale=_HEAD_DIM**-0.5,
    )
    return out.transpose(1, 2)


def _assert_close(actual: torch.Tensor, expected: torch.Tensor) -> None:
    _, tolerance = _format_and_tolerance()
    torch.testing.assert_close(actual.float(), expected, atol=tolerance, rtol=tolerance)


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_causal_matches_sdpa():
    query, key, value = _qkv(1, 384, 384)
    out = _impl(causal=True).forward_hip(query, key, value)
    _assert_close(out, _reference(query, key, value, is_causal=True))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_full_attention_spans_match_block_causal_sdpa():
    seq_len, prefix_len = 640, 256
    query, key, value = _qkv(1, seq_len, seq_len)
    spans = [[(prefix_len, seq_len)]]
    out = _impl().forward_hip(query, key, value, AttentionMetadata(full_attn_spans=spans))

    rows = torch.arange(seq_len, device="cuda")[:, None]
    cols = torch.arange(seq_len, device="cuda")[None, :]
    allowed = (cols <= rows) | (rows >= prefix_len)
    _assert_close(out, _reference(query, key, value, attn_mask=allowed))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_valid_kv_length_slices_padded_keys():
    query, key, value = _qkv(1, 512, 512)
    valid = 448
    metadata = AttentionMetadata(extra={"valid_kv_length": valid})
    out = _impl().forward_hip(query, key, value, metadata)
    _assert_close(out, _reference(query, key[:, :valid], value[:, :valid]))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("mask_rank", [2, 4])
@torch.inference_mode()
def test_interleaved_key_padding_matches_masked_sdpa(mask_rank):
    batch, seq_len = 2, 512
    query, key, value = _qkv(batch, seq_len, seq_len)
    key_valid = torch.ones(batch, seq_len, dtype=torch.bool, device="cuda")
    key_valid[0, 100:164] = False
    key_valid[1, 300:340] = False
    key_valid[1, 480:] = False
    attn_mask = key_valid if mask_rank == 2 else key_valid[:, None, None, :]
    out = _impl().forward_hip(query, key, value, AttentionMetadata(attn_mask=attn_mask))
    _assert_close(out, _reference(query, key, value, attn_mask=key_valid[:, None, None, :]))


@hardware_test(res={"rocm": "MI325"}, num_cards=1)
@torch.inference_mode()
def test_dense_mask_takes_the_reference_path():
    seq_len = 256
    query, key, value = _qkv(1, seq_len, seq_len)
    rows = torch.arange(seq_len, device="cuda")[:, None]
    cols = torch.arange(seq_len, device="cuda")[None, :]
    dense = ((rows // 64) >= (cols // 64))[None, None]
    out = _impl().forward_hip(query, key, value, AttentionMetadata(attn_mask=dense))
    _assert_close(out, _reference(query, key, value, attn_mask=dense))
