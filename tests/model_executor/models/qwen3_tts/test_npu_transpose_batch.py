# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check that the NPU batch bucket never extends the visible audio or changes input rows."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2CausalTransConvNet,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("batch", [1, 2, 3, 4])
@pytest.mark.parametrize("length", [23680, 46720, 46721])
def test_npu_bucket_gate(batch, length):
    block = Qwen3TTSTokenizerV2CausalTransConvNet(192, 96, 6, stride=3).eval()
    x = SimpleNamespace(device=SimpleNamespace(type="npu"), dtype=torch.bfloat16, ndim=3, shape=(batch, 192, length))
    with torch.enable_grad():
        assert not block._use_npu_batch_four(x)
    with torch.inference_mode():
        assert block._use_npu_batch_four(x) == (batch in (2, 3) and length in (23680, 46720))
        block.train()
        assert not block._use_npu_batch_four(x)
        block.eval()
        x.dtype = torch.float16
        assert not block._use_npu_batch_four(x)
        x.dtype = torch.bfloat16
        x.device = torch.device("cpu")
        assert not block._use_npu_batch_four(x)


@pytest.mark.parametrize("batch", [2, 3])
@torch.inference_mode()
def test_npu_bucket_isolates_rows(monkeypatch, batch):
    block = Qwen3TTSTokenizerV2CausalTransConvNet(4, 2, 6, stride=3).eval()
    x = torch.randn(batch, 4, 48)[:, :, ::2]
    copy = x.clone()
    expected = block(x)
    monkeypatch.setattr(block, "_use_npu_batch_four", lambda _: True)
    seen = []
    handle = block.conv.register_forward_pre_hook(lambda _, args: seen.append(args[0].shape[0]))
    try:
        actual = block(x)
    finally:
        handle.remove()
    assert seen == [4]
    assert actual.is_contiguous() and actual.shape == (batch, 2, 72)
    torch.testing.assert_close(actual, expected)
    assert torch.equal(x, copy)
