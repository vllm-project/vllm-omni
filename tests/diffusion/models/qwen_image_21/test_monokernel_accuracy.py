# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the stage boundaries, shared storage and BF16 data flow on CPU."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.qwen_image_21.npu.monokernel.bf16.binding import HIDDEN, DecodePlan

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(("m", "p"), [(1, 0), (17, 28), (383, 128), (384, 129), (385, 4128)])
def test_workspace_layout(m, p):
    binding = object.__new__(DecodePlan)
    binding.m = m
    binding.p = p
    padded = (m + p + 127) // 128 * 128
    scratch = (5 * m + 2 * padded) * HIDDEN * 2
    binding.workspace = torch.empty(scratch + 64, dtype=torch.uint8)
    binding._bind_buffers()
    assert binding.q.shape == (1, m, 32, 128)
    assert binding.k.shape == binding.v.shape == (1, m + p, 32, 128)
    start = binding.workspace.data_ptr()
    assert binding.attn.data_ptr() == start
    assert binding.q.data_ptr() == start + 4 * m * HIDDEN * 2
    assert binding.k.data_ptr() == start + 5 * m * HIDDEN * 2
    assert binding.v.data_ptr() == start + (5 * m + padded) * HIDDEN * 2
    assert binding.fa_tmp.data_ptr() == start + scratch
    assert binding.fa_tmp.numel() == 64


def test_launch_order_and_tensor_identity():
    binding = object.__new__(DecodePlan)
    binding.m, binding.p = 1, 1
    binding.workspace = torch.empty(265 * HIDDEN * 2, dtype=torch.uint8)
    binding._bind_buffers()
    binding._validate = Mock()
    binding.stream = Mock()
    binding._pre, binding._fa, binding._post = "pre", "fa", "post"
    binding.rope = binding.meta = object()
    weights = SimpleNamespace(**{name: object() for name in ("qkv", "norm_q", "norm_k", "out", "up", "gate", "down")})
    launches = []

    def run(stream, stage, dims, tensors):
        assert stream is binding.stream.npu_stream
        launches.append(stage)
        if stage == "pre":
            assert tensors[10] is binding.q and tensors[11] is binding.k and tensors[12] is binding.v
            tensors[10].fill_(3)
        if stage == "fa":
            assert tensors[0] is binding.q and tensors[1] is binding.k and tensors[2] is binding.v
            tensors[3].copy_(tensors[0] + 1)
        if stage == "post":
            assert tensors[1] is binding.attn
            tensors[-1].copy_(tensors[1].view_as(tensors[-1]) + tensors[0])

    binding._launch = run
    x = torch.ones(1, 1, HIDDEN, dtype=torch.bfloat16)
    y = binding(x, weights, (None,) * 4, None, None)
    assert launches == ["pre", "fa", "post"]
    binding.stream.synchronize.assert_called_once_with()
    assert torch.equal(y, x * 5)
