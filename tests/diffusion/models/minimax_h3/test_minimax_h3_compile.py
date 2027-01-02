# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Actual H3 regional graphs reuse ordinary blocks without unused layer-index guards."""

import logging

import pytest
import torch
from torch import nn
from vllm.model_executor.layers.linear import LinearBase

from tests.diffusion.models.minimax_h3.test_minimax_h3_controlnet import CPUAttention, tiny_arch
from tests.diffusion.models.minimax_h3.test_minimax_h3_controlnet import cpu_layers as _cpu_layers
from tests.diffusion.models.minimax_h3.test_minimax_h3_unified import unified as _unified
from vllm_omni.diffusion import compile as compilation
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3DiTBlock
from vllm_omni.diffusion.models.minimax_h3.reference_kv_cache import MiniMaxH3ReferenceKVTier2State

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
cpu_layers = _cpu_layers
unified = _unified


@pytest.fixture
def h3_blocks(cpu_layers):
    model = nn.Module()
    model._repeated_blocks = ["MiniMaxH3DiTBlock"]
    model._layerwise_offload_blocks_attrs = ["blocks"]
    model.blocks = nn.ModuleList(
        MiniMaxH3DiTBlock(tiny_arch(), None, prefix=f"blocks.{index}", layer_index=index) for index in range(9)
    )
    model.to(dtype=torch.bfloat16)
    for module in model.modules():
        if isinstance(module, LinearBase):
            module._cpu_skip_gemm_dispatch = True
            module.quant_method.process_weights_after_loading(module)
        if hasattr(module, "forward_native"):
            module._forward_method = module.forward_native
    generator = torch.Generator().manual_seed(19)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.copy_(torch.randn(parameter.shape, generator=generator, dtype=parameter.dtype) * 0.05)
    hidden = torch.randn(5, 8, generator=generator).bfloat16()
    arguments = dict(
        t_emb=torch.randn(1, 4, generator=generator).bfloat16(),
        combined_indices=torch.tensor([0, 1, 2, 0, 1]),
        rope_table=torch.cat((torch.ones(5, 3), torch.zeros(5, 3)), -1).bfloat16(),
        cu_seqlens=torch.tensor([0, 5], dtype=torch.int32),
        max_seqlen=5,
        packed_total=5,
    )
    return model, hidden, arguments


@pytest.mark.parametrize("weight_backend", ["legacy", "unified"])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_regional_h3_blocks_reuse_graphs_without_changing_compile_budget(
    h3_blocks, request, caplog, weight_backend, dynamic
):
    """Nine actual block indices must not exhaust Dynamo's unchanged default budget."""
    model, hidden, arguments = h3_blocks
    budget = torch._dynamo.config.recompile_limit
    assert budget == 8
    torch._dynamo.reset()
    if weight_backend == "unified":
        request.getfixturevalue("unified")
        compilation.register_component_residency(
            model, component="dit", fully_resident=True, blocks=tuple(model.blocks)
        )
    graphs, executions = [], []

    def backend(graph, inputs):
        graphs.append(graph)

        def run(*args):
            executions.append(graph)
            return graph.forward(*args)

        return run

    caplog.set_level(logging.WARNING, logger="torch._dynamo.convert_frame")
    try:
        with torch.no_grad():
            expected = [block(hidden, **arguments) for block in model.blocks]
            compilation.regionally_compile(model, backend=backend, dynamic=dynamic)
            counts, runs = [], []
            for _ in range(2):
                for block, reference in zip(model.blocks, expected):
                    before = len(executions)
                    actual = block(hidden, **arguments)
                    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
                    counts.append(len(graphs))
                    runs.append(len(executions) - before)
        assert "recompile_limit" not in caplog.text
        assert counts[0] > 0 and counts == [counts[0]] * len(counts)
        assert runs[0] > 0 and runs == [runs[0]] * len(runs)
        assert torch._dynamo.config.recompile_limit == budget
    finally:
        compilation.clear_component_residency(model)
        torch._dynamo.reset()


def test_h3_blocks_keep_active_reference_kv_layer_routing(h3_blocks, monkeypatch):
    """An active state still receives every original index at the packed-attention boundary."""
    model, hidden, arguments = h3_blocks
    state = MiniMaxH3ReferenceKVTier2State(
        num_layers=9, global_reference_rows=1, device=torch.device("cpu"), refresh_interval=1, pin_memory=False
    )
    routed = []
    original = CPUAttention.forward

    def attention(module, q, k, v, metadata):
        routed.append(metadata.extra["minimax_h3_reference_kv_post_parallel"])
        return original(module, q, k, v, metadata)

    monkeypatch.setattr(CPUAttention, "forward", attention)
    with torch.no_grad():
        for block in model.blocks:
            output = block(hidden, reference_kv_state=state, **arguments)
            assert output.shape == hidden.shape and torch.isfinite(output).all()
    assert [index for _, index, _ in routed] == list(range(9))
    assert all(owner is state and compact is False for owner, _, compact in routed)
