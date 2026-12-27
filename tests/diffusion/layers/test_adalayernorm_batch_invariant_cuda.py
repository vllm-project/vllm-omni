# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""A compiled AdaLayerNorm must round the same whatever batch it was compiled for."""

import pytest
import torch
from vllm import envs

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers.adalayernorm import AdaLayerNorm

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_compiled_rows_do_not_depend_on_the_first_batch(monkeypatch):
    """Inductor picks a kernel layout from the shapes of the first call, and layouts round differently."""
    monkeypatch.setitem(vars(envs), "VLLM_BATCH_INVARIANT", True)
    norm = AdaLayerNorm(3072).to("cuda", torch.bfloat16)
    generator = torch.Generator(device="cuda").manual_seed(0)
    x, scale, shift = (
        torch.randn(4, tokens, 3072, generator=generator, device="cuda", dtype=torch.bfloat16) for tokens in (512, 1, 1)
    )
    residual, gate = x.flip(1), scale.flip(-1)

    def block(x, residual, gate, scale, shift):
        return norm.forward_cuda(x + gate * residual, scale, shift)

    inputs = (x, residual, gate, scale, shift)
    outputs, options = [], {"batch_invariant": True, "fx_graph_cache": False}
    for first in (2, 4):
        torch.compiler.reset()
        compiled = torch.compile(block, dynamic=True, fullgraph=True, options=options)
        compiled(*(tensor[:first, :256].clone() for tensor in inputs))
        outputs.append(compiled(*inputs))

    assert torch.equal(*outputs)
