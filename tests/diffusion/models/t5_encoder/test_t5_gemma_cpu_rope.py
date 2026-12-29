# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for T5GemmaAttention CPU RoPE fallback."""

import pytest
import torch
from vllm.config import DeviceConfig, VllmConfig, set_current_vllm_config

from vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder import T5GemmaAttention

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_t5_gemma_attention_cpu_rope_uses_forward_static(monkeypatch, mocker) -> None:
    """Verify T5GemmaAttention runs on CPU without calling CUDA-only rotary_embedding."""
    module_path = "vllm_omni.diffusion.models.t5_encoder.t5_gemma_encoder"
    monkeypatch.setattr("vllm.model_executor.layers.linear.get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(f"{module_path}.get_tensor_model_parallel_world_size", lambda: 1)
    mock_tp_group = mocker.MagicMock()
    mock_tp_group.world_size = 1
    mock_tp_group.rank_in_group = 0
    mocker.patch("vllm.distributed.parallel_state.get_tp_group", return_value=mock_tp_group)

    torch.manual_seed(0)
    with set_current_vllm_config(VllmConfig(device_config=DeviceConfig(device="cpu"))):
        attn = T5GemmaAttention(
            hidden_size=32,
            num_heads=2,
            num_kv_heads=1,
            head_dim=16,
            max_position_embeddings=64,
            rope_theta=10000.0,
        ).to(dtype=torch.bfloat16)
    with torch.no_grad():
        for param in attn.parameters():
            torch.nn.init.normal_(param, std=0.02)

    positions = torch.arange(5, dtype=torch.long)
    hidden_states = torch.randn(1, 5, 32, dtype=torch.bfloat16)
    output = attn(positions, hidden_states)

    assert output.shape == hidden_states.shape
    assert output.device.type == "cpu"
    assert output.dtype == torch.bfloat16
    assert torch.isfinite(output).all()
