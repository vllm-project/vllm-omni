# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check nonpersistent rotary frequencies for both model construction paths."""

import pytest
import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLTextRotaryEmbedding

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.lingbot_vla_v2.qwen3vl_in_vla import Qwen3VLTextModel


@pytest.mark.core_model
@pytest.mark.diffusion
@hardware_test(res={"cuda": "H100"})
def test_text_rope_matches_cpu_initialization():
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA")
    config = Qwen3VLTextConfig(
        vocab_size=32, hidden_size=128, num_hidden_layers=0, num_attention_heads=1, num_key_value_heads=1, head_dim=128
    )
    config.rope_parameters = {**config.rope_parameters, "rope_theta": 5_000_000.0}
    with torch.device("cpu"):
        expected = Qwen3VLTextRotaryEmbedding(config).inv_freq
    with torch.device("cuda"):
        model = Qwen3VLTextModel(config)
    for buf in (model.rotary_emb.inv_freq, model.rotary_emb.original_inv_freq):
        assert buf.device == model.embed_tokens.weight.device
        torch.testing.assert_close(buf.cpu(), expected, rtol=0, atol=0)
