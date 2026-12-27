# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MAGI-2 attend_boundary varlen selection inside a real device graph capture."""

from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.attention import VarlenHandler
from vllm_omni.diffusion.models.magi2.magi_compile_boundaries import (
    bind_block_exec_context,
    install_layer_boundary_ops,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


class _RecordingAttention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.sinks = nn.Parameter(torch.zeros(1))
        self.seen: list[VarlenHandler] = []

    def attend(self, q, k, v, varlen_handler, cp_split_sizes):
        self.seen.append(varlen_handler)
        return q * 2


def _attend_once(capture: bool) -> tuple[VarlenHandler, torch.Tensor]:
    device = torch.device(current_omni_platform.device_type, 0)
    layer = SimpleNamespace(attention=_RecordingAttention().to(device), mlp=nn.Module())
    install_layer_boundary_ops(layer)
    q = torch.randn(7, 2, 8, device=device)
    cu_seqlens = torch.tensor([0, 3, 7], dtype=torch.int32, device=device)
    varlen = VarlenHandler(cu_seqlens_q=cu_seqlens, cu_seqlens_k=cu_seqlens)
    out: list[torch.Tensor] = []

    def run() -> None:
        out.append(layer.attention.attend(q, q, q, varlen, [7]))

    with bind_block_exec_context(varlen, [7]):
        if capture:
            graph = current_omni_platform.capture_graph(run)
            assert graph is not None
            current_omni_platform.replay_graph(graph, run)
        else:
            run()
    current_omni_platform.synchronize()
    (seen,) = layer.attention.seen
    torch.testing.assert_close(out[0], q * 2)
    return seen, cu_seqlens


@hardware_test(res={"cuda": "L4", "xpu": "B60"})
def test_attend_boundary_takes_host_max_seqlens_while_capturing() -> None:
    seen, cu_seqlens = _attend_once(capture=True)

    assert (seen.max_seqlen_q, seen.max_seqlen_k) == (4, 4)
    assert seen.cu_seqlens_q is cu_seqlens and seen.cu_seqlens_k is cu_seqlens


@hardware_test(res={"cuda": "L4", "xpu": "B60"})
def test_attend_boundary_keeps_device_varlen_outside_capture() -> None:
    seen, cu_seqlens = _attend_once(capture=False)

    assert (seen.max_seqlen_q, seen.max_seqlen_k) == (None, None)
    assert seen.cu_seqlens_q is cu_seqlens
