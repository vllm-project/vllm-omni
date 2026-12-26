# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check overlapping KV moves against an out-of-place reference."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.duplex.window_kv import rotate_keys
from vllm_omni.model_executor.models.minicpmo_4_5.ops.relocate_kv import relocate_packed_kv

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)]


def test_relocate_overlapping_paged_kv():
    table = torch.tensor([3, 0, 2], device="cuda")
    freq = torch.arange(1, 65, device="cuda", dtype=torch.float32) / 64
    cache = torch.randn(4, 16, 2, 256, device="cuda", dtype=torch.bfloat16).transpose(1, 2)
    expected = cache.clone()
    src = torch.arange(11, 46, device="cuda")
    dst = src - 7
    rows = cache[table[src // 16], :, src % 16]
    rows[..., :128] = rotate_keys(rows[..., :128], 7, freq)
    expected[table[dst // 16], :, dst % 16] = rows
    relocate_packed_kv([cache], table, 11, 4, 35, 128, freq)
    torch.testing.assert_close(cache, expected, rtol=0, atol=0)
