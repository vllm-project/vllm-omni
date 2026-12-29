# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Regression tests for int64 pointer-offset indexing in MiniCPM-o scaled_softmax."""

import pytest
import torch
from vllm.triton_utils import HAS_TRITON

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.omni]


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
@pytest.mark.parametrize(("rows", "tokens"), [(19, 63), (65, 1040), (17, 2048)])
def test_scaled_softmax_normal_shape_parity(rows: int, tokens: int) -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.scaled_softmax import scaled_softmax

    generator = torch.Generator(device="cuda").manual_seed(rows * 31 + tokens)
    scores = torch.randn((rows, tokens), device="cuda", dtype=torch.bfloat16, generator=generator) * 8
    scale = 72**-0.5
    expected = (scores * scale).softmax(-1, dtype=torch.float32).to(scores.dtype)
    actual = scaled_softmax(scores, scale)
    torch.accelerator.synchronize()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.skipif(not HAS_TRITON, reason="Triton required")
def test_scaled_softmax_large_offsets_int64() -> None:
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.scaled_softmax import scaled_softmax

    torch.accelerator.empty_cache()
    free_bytes, _ = torch.accelerator.get_memory_info()
    if free_bytes < 12 * 1024**3:
        pytest.skip("Large scaled_softmax offset test requires at least 12 GiB free VRAM")

    # 1,048,577 * 2048 = 2,147,485,696 > 2^31 - 1; row 1,048,576 * 2048 == 2^31.
    rows, tokens = 1_048_577, 2048
    scale = 72**-0.5
    generator = torch.Generator(device="cuda").manual_seed(123)
    scores = torch.zeros((rows, tokens), device="cuda", dtype=torch.bfloat16)
    scores[:1] = torch.randn((1, tokens), device="cuda", dtype=torch.bfloat16, generator=generator) * 8
    scores[-1:] = torch.randn((1, tokens), device="cuda", dtype=torch.bfloat16, generator=generator) * 8

    actual = scaled_softmax(scores, scale)
    torch.accelerator.synchronize()

    expected_first = (scores[:1] * scale).softmax(-1, dtype=torch.float32).to(scores.dtype)
    expected_last = (scores[-1:] * scale).softmax(-1, dtype=torch.float32).to(scores.dtype)
    torch.testing.assert_close(actual[:1], expected_first, rtol=0, atol=0)
    torch.testing.assert_close(actual[-1:], expected_last, rtol=0, atol=0)
