# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The first-use log of the fused MXFP8 producers must not break a regionally compiled block."""

import pytest
import torch

from vllm_omni.diffusion.layers import fused_add_norm_quant as fan

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_first_use_log_is_skipped_inside_a_cold_fullgraph_compile(monkeypatch):
    monkeypatch.setattr(fan, "_logged_active", set())
    calls = []
    monkeypatch.setattr(fan.logger, "info", lambda *a, **k: calls.append(a))
    lin = torch.nn.Linear(8, 8)

    def block(x):
        fan._log_active_once("fused path", lin)
        return x * 2

    torch._dynamo.reset()
    # Cold call: no eager warmup, one graph, and Logger.info is never traced.
    out = torch.compile(block, fullgraph=True, backend="eager")(torch.ones(4))
    torch.testing.assert_close(out, torch.full((4,), 2.0))
    assert calls == [] and fan._logged_active == set()
    # Eager use logs once.
    block(torch.ones(4))
    block(torch.ones(4))
    assert len(calls) == 1 and fan._logged_active == {"fused path"}
