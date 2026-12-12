# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend parity tests for TaoMate-H3 streaming attention."""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_HEADS = 14
_HEAD_DIM = 128
_SCALE = _HEAD_DIM**-0.5


def _strided_rows(rows: int, dtype: torch.dtype, seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    stacked = torch.randn(rows, 3, _HEADS, _HEAD_DIM, generator=generator).to(dtype)
    return stacked.to("npu").unbind(1)[0]


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16], ids=["bf16", "fp16"])
@pytest.mark.parametrize(("query_rows", "kv_rows"), [(384, 384), (640, 2176)], ids=["condition", "media"])
def test_real_npu_streaming_attention_matches_fusion_operator_and_sdpa(monkeypatch, dtype, query_rows, kv_rows):
    torch_npu = pytest.importorskip("torch_npu")
    pytest.importorskip("mindiesd")
    if not torch.npu.is_available():
        pytest.skip("requires an available NPU")
    from vllm_omni.diffusion.models.taomate_h3.attention import _build_platform_attention, _dense_attention

    monkeypatch.delenv("MINDIE_SD_FA_TYPE", raising=False)
    query = _strided_rows(query_rows, dtype, 8301)
    key = _strided_rows(kv_rows, dtype, 8302)
    value = _strided_rows(kv_rows, dtype, 8303)
    attention = _build_platform_attention(
        num_heads=_HEADS, head_dim=_HEAD_DIM, softmax_scale=_SCALE, prefix="blocks.0.attn.stream"
    )

    with torch.inference_mode():
        actual = _dense_attention(query, key, value, scale=_SCALE, flash_attn_func=None, platform_attention=attention)
        fused = torch_npu.npu_fusion_attention(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            head_num=_HEADS,
            input_layout="TND",
            actual_seq_qlen=[query_rows],
            actual_seq_kvlen=[kv_rows],
            scale=_SCALE,
            keep_prob=1.0,
        )[0]
        reference = _dense_attention(
            query.cpu().float(), key.cpu().float(), value.cpu().float(), scale=_SCALE, flash_attn_func=None
        )

    assert attention.attn_backend.get_name() == "FLASH_ATTN"
    torch.testing.assert_close(actual, fused, rtol=0, atol=0)
    difference = torch.linalg.vector_norm(actual.cpu().float() - reference)
    assert difference / torch.linalg.vector_norm(reference) < 2e-2


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_npu(), reason="requires NPU")
@torch.inference_mode()
def test_per_channel_linear_matches_dequantized_operands():
    torch_npu = pytest.importorskip("torch_npu")

    from vllm_omni.quantization.factory import build_quant_config
    from vllm_omni.quantization.npu_fp8_per_channel import NPUPerChannelFP8Config, NPUPerChannelFP8Linear

    if not torch.npu.is_available():
        pytest.skip("requires an available NPU")

    layer = torch.nn.Linear(128, 64, device="npu", dtype=torch.bfloat16)
    config = build_quant_config("fp8_per_channel", ignore=["*patch_proj*"])
    assert isinstance(config, NPUPerChannelFP8Config)
    assert config.get_name() == "fp8_per_channel"
    assert config.ignore == ["*patch_proj*"]

    method = NPUPerChannelFP8Linear()
    method.process_weights_after_loading(layer)
    inputs = torch.randn(2, 8, 128, device="npu", dtype=torch.bfloat16)
    actual = method.apply(layer, inputs, layer.bias)
    quant, scale = torch_npu.npu_dynamic_quant(inputs.flatten(0, 1), dst_type=torch.float8_e4m3fn)
    tokens = quant.cpu().float() * scale.cpu().reshape(-1, 1)
    weights = layer.weight.cpu().float() * layer.weight_scale.cpu().reshape(-1, 1)
    expected = (tokens @ weights.T).bfloat16() + layer.bias.cpu()
    torch.testing.assert_close(actual.cpu(), expected.reshape_as(actual), atol=0.02, rtol=0.02)
