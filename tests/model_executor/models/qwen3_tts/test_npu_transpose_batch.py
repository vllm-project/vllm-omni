# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check that the NPU batch bucket never extends the visible audio or changes input rows."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2CausalTransConvNet,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class NpuInput(torch.Tensor):
    device = SimpleNamespace(type="npu")


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [23680, 46720, 46721])
def test_npu_bucket_gate(batch: int, length: int) -> None:
    block = Qwen3TTSTokenizerV2CausalTransConvNet(192, 96, 6, stride=3).eval()
    hidden = torch.zeros(batch, 1, 1, dtype=torch.bfloat16).expand(batch, 192, length)
    npu_input = hidden.as_subclass(NpuInput)
    with patch.object(block.conv, "forward", return_value=hidden[:, :1, :4]) as conv:
        with torch.enable_grad():
            block(npu_input)
            assert conv.call_args.args[0].shape[0] == batch
        with torch.inference_mode():
            block(hidden)
            assert conv.call_args.args[0].shape[0] == batch
            block(npu_input[:, :, :1].half().expand_as(npu_input))
            assert conv.call_args.args[0].shape[0] == batch
            block(npu_input)
            expected = 4 if batch in (2, 3) and length in (23680, 46720) else batch
            assert conv.call_args.args[0].shape[0] == expected
            block.train()
            block(npu_input)
            assert conv.call_args.args[0].shape[0] == batch


@pytest.mark.parametrize("batch", [2, 3])
@torch.inference_mode()
def test_npu_bucket_isolates_rows(monkeypatch: pytest.MonkeyPatch, batch: int) -> None:
    torch.manual_seed(0)
    block = Qwen3TTSTokenizerV2CausalTransConvNet(192, 96, 6, stride=3).bfloat16().eval()
    hidden = torch.randn(batch, 192, 48, dtype=torch.bfloat16)[:, :, ::2]
    original = hidden.clone()
    expected = block(hidden)
    monkeypatch.setattr(block, "NPU_UPSAMPLE_LENGTHS", (24,))
    with patch.object(block.conv, "forward", wraps=block.conv.forward) as conv:
        actual = block(hidden.as_subclass(NpuInput)).as_subclass(torch.Tensor)
        assert conv.call_args.args[0].shape[0] == 4
    assert actual.is_contiguous()
    assert actual.shape == (batch, 96, 72)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(hidden, original)
