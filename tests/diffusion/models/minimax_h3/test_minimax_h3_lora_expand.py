# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.npu import lora_expand

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "rows,compiling,counts",
    [
        (4104, False, [4104]),
        (4256, False, [1024] * 4 + [160]),
        (4312, False, [1024] * 4 + [216]),
        (5120, False, [5120]),
        (4312, True, [4312]),
    ],
)
def test_default_expand_only_tiles_validated_rows(monkeypatch, rows, compiling, counts):
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)
    monkeypatch.setattr(lora_expand, "_eligible_layout", lambda *args: True)
    calls = []
    addmm = torch.addmm

    def record(dst, a, b, *, out):
        calls.append(len(dst))
        return addmm(dst, a, b, out=out)

    monkeypatch.setattr(torch, "addmm", record)
    y = torch.ones(rows, 8)
    lora_expand.expand_default(y, torch.ones(rows, 2), torch.ones(8, 2))
    assert calls == counts
    assert torch.equal(y, torch.full_like(y, 3))
