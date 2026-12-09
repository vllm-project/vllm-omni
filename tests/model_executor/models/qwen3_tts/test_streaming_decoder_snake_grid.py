# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""StreamingCodecDecoder._snake must keep grid axis 1 within CUDA's 65535-block limit.

_snake launches one block per 32 rows on grid axis 1. The decoder's row count grows
with decode batch size, frames per call and upsampling, so large decode batches
can exceed CUDA's grid limit.
"""

import pytest
import torch

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model]

CUDA_MAX_GRID_YZ = 65535
ROWS_PER_BLOCK = 32
CHANNELS = 96


def _decoder_for_snake(device):
    from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import StreamingCodecDecoder
    dec = object.__new__(StreamingCodecDecoder)
    dec._dummy = torch.zeros(1, device=device)
    dec.parity = torch.zeros(1, device=device, dtype=torch.int32)
    dec.num_slots = 1
    return dec


@pytest.mark.parametrize("extra_blocks", [0, 1])
@torch.inference_mode()
@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA")
@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_snake_rows_at_cuda_grid_limit(extra_blocks):
    dec = _decoder_for_snake("cuda")
    rows = (CUDA_MAX_GRID_YZ + extra_blocks) * ROWS_PER_BLOCK
    g = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(rows, CHANNELS, device="cuda", dtype=torch.bfloat16, generator=g)
    alpha = torch.rand(CHANNELS, device="cuda", generator=g) + 0.5
    ibeta = torch.rand(CHANNELS, device="cuda", generator=g) + 0.5
    bias = torch.randn(CHANNELS, device="cuda", generator=g)

    out = dec._snake(x, (alpha, ibeta), bias)

    v = x.float() + bias
    ref = (v + ibeta * torch.sin(alpha * v) ** 2).to(torch.bfloat16)
    torch.testing.assert_close(out, ref, rtol=2e-2, atol=2e-2)
