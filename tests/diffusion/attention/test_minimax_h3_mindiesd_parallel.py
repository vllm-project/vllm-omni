# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.distributed_sparse_attention import MindIEParallelResource
from vllm_omni.diffusion.data import MindIEParallelConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu]


def test_ref_sparsity_reaches_mindiesd_with_overlap_and_reordering(monkeypatch):
    qkv = torch.zeros((1, 8, 4, 8), dtype=torch.bfloat16)
    sdk = ModuleType("mindiesd.parallel")
    sdk.ParallelState = SimpleNamespace
    sdk.distributed_sparse_attention = Mock(return_value=qkv)
    monkeypatch.setitem(sys.modules, sdk.__name__, sdk)

    resource = MindIEParallelResource(
        object(),
        qkv.device,
        MindIEParallelConfig(overlap_comm=True),
        precision="mix",
    )
    video_spans = [{"start": 6, "latent_shape": [2, 2, 2]}]
    image_spans = [{"start": 0, "latent_shape": [1, 2, 3]}]
    output = resource.execute(
        qkv,
        qkv,
        qkv,
        video_spans,
        used_len=14,
        scale=0.125,
        sparsity=0.8,
        pre_rearranged=True,
        image_spans=image_spans,
        image_sparsity=0.9,
    )

    sdk.distributed_sparse_attention.assert_called_once()
    options = sdk.distributed_sparse_attention.call_args.kwargs
    assert options["state"].overlap_comm is True
    assert options["pre_rearranged"] is True
    assert options["image_spans"] == image_spans
    assert options["image_sparsity"] == 0.9
    assert output is qkv
