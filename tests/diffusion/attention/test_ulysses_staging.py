# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Changing prompt lengths must reuse staging code and copy exact head slices."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.parallel.head_overlap import staging
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "H100"}, num_cards=1)]


@pytest.mark.parametrize("widths", [(1, 15), (5, 11), (8, 8)])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("query_prefix", [False, True])
def test_prompt_lengths_reuse_staging_kernel(monkeypatch, widths, rank, query_prefix):
    device = current_omni_platform.device_type
    torch.manual_seed(23)
    packed = torch.randn(1, 129, 3, 32, 128, dtype=torch.bfloat16, device=device)
    prefix = torch.randn(1, 1025, 3, 32, 128, dtype=torch.bfloat16, device=device).unbind(2)
    kernels = []
    original = staging._stage.warmup

    def observe(*args, **kwargs):
        kernel = original(*args, **kwargs)
        kernels.append(kernel)
        return kernel

    monkeypatch.setattr(staging._stage, "warmup", observe)
    for rows, kv_rows in ((127, 19), (128, 32), (129, 33), (127, 1024), (129, 1025)):
        qrows = min(kv_rows, 17) if query_prefix else 0
        inputs = (*packed[:, :rows].unbind(2), prefix[0][:, :qrows], *(p[:, :kv_rows] for p in prefix[1:]))
        plan = SimpleNamespace(
            s=rows,
            prefix=kv_rows,
            query_prefix=qrows,
            rank=rank,
            d=128,
            widths=widths,
            offsets=(0, widths[0]),
            local_inputs=[],
            prefix_inputs=[],
        )
        expected = []
        column = rank * sum(widths)
        for width in widths:
            # Offset contiguous destinations match this rank's region within
            # the larger attention input. Sources retain packed Q/K/V strides.
            targets = tuple(
                torch.empty(1, x.shape[1] + 6, width, 128, dtype=x.dtype, device=device)[:, 3 : 3 + x.shape[1]]
                for i, x in enumerate(inputs)
                if i != 3 or query_prefix
            )
            plan.local_inputs.append(targets[:3])
            plan.prefix_inputs.append(targets[3:])
            expected.extend(
                (t, x[:, :, column : column + width])
                for t, x in zip(targets, (x for i, x in enumerate(inputs) if i != 3 or query_prefix), strict=True)
            )
            column += width
        stage = staging.prepare_staging(plan, tuple(x.stride(1) for x in inputs))
        stage(tuple(x.data_ptr() for x in inputs))
        for actual, source in expected:
            torch.testing.assert_close(actual, source, rtol=0, atol=0)
    assert all(kernel is kernels[0] for kernel in kernels)
