# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Linux physical CPU RSS reclaim after AdaLN host weight release."""

from __future__ import annotations

import sys

import torch
import torch.nn as nn

from vllm_omni.diffusion.models.minimax_h3.adaln_cache import (
    reclaim_host_tensor_rss,
    release_offloaded_adaln_weights,
    trim_host_allocator,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import MiniMaxH3AdalnProj


def _make_stub_adaln(*, offload_weights: bool, width: int = 256, height: int = 256) -> MiniMaxH3AdalnProj:
    mod = object.__new__(MiniMaxH3AdalnProj)
    nn.Module.__init__(mod)
    mod._offload_weights = offload_weights
    mod._online_checkpoint = False
    mod._weight_stager = object()
    mod._host_signature = ("sig",)
    mod.linear = nn.Linear(width, height, bias=True, dtype=torch.bfloat16)
    return mod


def test_reclaim_host_tensor_rss_handles_large_and_small_tensors() -> None:
    small = torch.ones(16, dtype=torch.bfloat16)
    assert reclaim_host_tensor_rss(small) == 0

    empty = torch.empty(0, dtype=torch.bfloat16)
    assert reclaim_host_tensor_rss(empty) == 0

    # 1 MiB CPU tensor spans many full OS pages.
    large = torch.ones((512, 1024), dtype=torch.bfloat16)
    advised = reclaim_host_tensor_rss(large)
    if sys.platform == "linux":
        assert advised > 0
        assert advised <= large.untyped_storage().nbytes()
    else:
        assert advised == 0


def test_release_host_weights_frees_cpu_storage_only_when_offloaded() -> None:
    resident = _make_stub_adaln(offload_weights=False)
    orig_numel = resident.linear.weight.numel()
    assert resident.release_host_weights() == 0
    assert resident.linear.weight.numel() == orig_numel

    offloaded = _make_stub_adaln(offload_weights=True, width=256, height=512)
    expected_bytes = (
        offloaded.linear.weight.numel() * offloaded.linear.weight.element_size()
        + offloaded.linear.bias.numel() * offloaded.linear.bias.element_size()
    )
    freed = release_offloaded_adaln_weights([resident, offloaded], trim_allocator=True)
    assert freed == expected_bytes
    assert offloaded.linear.weight.numel() == 0
    assert offloaded.linear.bias.numel() == 0
    assert offloaded.linear.weight.untyped_storage().nbytes() == 0
    assert offloaded._weight_stager is None
    assert offloaded._host_signature is None
    # Idempotent repeat call
    assert offloaded.release_host_weights() == 0
    assert isinstance(trim_host_allocator(), bool)
