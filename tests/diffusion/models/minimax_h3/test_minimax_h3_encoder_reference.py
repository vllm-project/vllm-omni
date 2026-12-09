# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MiniMaxH3Qwen3VLEncoder,
    MiniMaxH3Qwen3VLTextDecoderLayer,
)
from vllm_omni.diffusion.models.minimax_h3.encoder_reference import (
    reference_attention,
    reference_decoder_forward,
    reference_precision,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import MiniMaxH3Pipeline

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_reference_decoder_matches_fp32_native_with_bf16_checkpoint() -> None:
    config = SimpleNamespace(
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=2,
        rms_norm_eps=1e-6,
    )
    group = SimpleNamespace(rank_in_group=0, world_size=1)
    with (
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
    ):
        layer = MiniMaxH3Qwen3VLTextDecoderLayer(group, config, torch.bfloat16)
    generator = torch.Generator().manual_seed(42)
    with torch.no_grad():
        for parameter in layer.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.2)
    x = torch.randn((1, 7, 8), generator=generator)
    angles = torch.randn((1, 7, 2), generator=generator)
    position = angles.cos(), angles.sin()
    with torch.inference_mode():
        actual = reference_decoder_forward(layer, x, position)
        assert actual.dtype == torch.float32
        assert all(p.dtype == torch.bfloat16 for p in layer.parameters())
        layer.float()
        with sdpa_kernel(SDPBackend.MATH):
            expected = layer(x, position)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-6)


def test_reference_attention_is_causal() -> None:
    generator = torch.Generator().manual_seed(4)
    query, key, value = [torch.randn((1, 2, 7, 4), generator=generator) for _ in range(3)]
    original = reference_attention(query, key, value, causal=True)
    changed = value.clone()
    changed[:, :, -1] += 1000
    actual = reference_attention(query, key, changed, causal=True)
    torch.testing.assert_close(original[:, :, :-1], actual[:, :, :-1], atol=0, rtol=0)
    assert not torch.equal(original[:, :, -1], actual[:, :, -1])


@pytest.mark.parametrize("precision", ["medium", "high", "highest"])
def test_reference_precision_restores_state_after_failure(precision: str) -> None:
    previous = torch.get_float32_matmul_precision()
    cudnn_tf32 = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision(precision)
        with pytest.raises(RuntimeError, match="test failure"):
            with reference_precision(torch.device("cuda")):
                assert torch.get_float32_matmul_precision() == "highest"
                assert not torch.backends.cudnn.allow_tf32
                raise RuntimeError("test failure")
        assert torch.get_float32_matmul_precision() == precision
        assert torch.backends.cudnn.allow_tf32 == cudnn_tf32
    finally:
        torch.set_float32_matmul_precision(previous)
        torch.backends.cudnn.allow_tf32 = cudnn_tf32


@pytest.mark.parametrize("invalid", ["true", 1, None])
def test_pipeline_rejects_invalid_reference_flag(invalid: object) -> None:
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(cfg_parallel_size=1),
        diffusion_attention_schedule=None,
        additional_config={"minimax_h3_encoder_fp32_reference": invalid},
    )
    with pytest.raises(ValueError, match="must be a boolean"):
        MiniMaxH3Pipeline(od_config=config)


def test_pipeline_rejects_reference_with_file_backing() -> None:
    config = SimpleNamespace(
        parallel_config=SimpleNamespace(cfg_parallel_size=1),
        diffusion_attention_schedule=None,
        additional_config={"minimax_h3_encoder_fp32_reference": True, "minimax_h3_file_backed_offload": True},
    )
    with pytest.raises(ValueError, match="does not support file-backed offload"):
        MiniMaxH3Pipeline(od_config=config)


def test_reference_rejects_tensor_parallel_encoder(monkeypatch: pytest.MonkeyPatch) -> None:
    from transformers import Qwen3VLConfig

    config = SimpleNamespace(image_token_id=1, video_token_id=2, quantization_config={})
    monkeypatch.setattr(Qwen3VLConfig, "from_pretrained", lambda *args, **kwargs: config)
    with pytest.raises(ValueError, match="text_encoder_tp_size=1"):
        MiniMaxH3Qwen3VLEncoder(
            "unused",
            device=torch.device("cpu"),
            load_model=True,
            encoder_group=SimpleNamespace(world_size=2),
            fp32_reference=True,
        )
