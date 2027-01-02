# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for MiniMax H3 Image packed SDPA dispatch on Ascend."""

import sys
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch

from vllm_omni.diffusion import config
from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import SDPAImpl, _MiniMaxH3ImageNPUSDPA

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "length,case,packed",
    [
        (4095, "enabled", False),
        (4096, "default", True),
        (8192, "default", True),
        (4096, "enabled", True),
        (8192, "enabled", True),
        (8193, "enabled", False),
        (16767, "enabled", False),
        (16768, "enabled", True),
        (16769, "enabled", False),
        (16768, "default", False),
        (16768, "no_config", False),
        (16768, "wrong_type", False),
        (16768, "other_device", False),
        (16768, "overlap", False),
        (16768, "tp", False),
        (16768, "other_heads", False),
        (16768, "cross", False),
        (16768, "mask", False),
        (16768, "causal", False),
        (16768, "bad_kv", False),
        (16768, "no_padding", False),
        (16768, "fp16", False),
    ],
)
def test_packed_dispatch(monkeypatch, length, case, packed):
    op = Mock(return_value=("packed",))
    npu = SimpleNamespace(
        current_device=lambda: 0, get_device_name=lambda _: "Ascend910B2" if case == "other_device" else "Ascend910B3"
    )
    monkeypatch.setitem(sys.modules, "torch_npu", SimpleNamespace(npu=npu, npu_fusion_attention=op))
    monkeypatch.setattr(SDPAImpl, "forward_npu", lambda *_: "fallback")
    cfg = SimpleNamespace(
        model_class_name="MiniMaxH3ImagePipeline",
        num_gpus=4,
        additional_config={} if case == "default" else {"npu_h3_long_bsnd": "true" if case == "wrong_type" else True},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=2 if case == "tp" else 1,
            ulysses_degree=4,
            sequence_parallel_size=4,
            ulysses_overlap_chunks=2 if case == "overlap" else 0,
        ),
    )
    monkeypatch.setattr(config, "get_current_diffusion_config_or_none", lambda: None if case == "no_config" else cfg)
    heads = 8 if case == "other_heads" else 14
    layer = _MiniMaxH3ImageNPUSDPA(heads, 128, 0.125, causal=case == "causal")
    dtype = torch.float16 if case == "fp16" else torch.bfloat16

    def tensor(rows):
        return MagicMock(ndim=4, shape=(1, rows, heads, 128), dtype=dtype, device=SimpleNamespace(type="npu"))

    q = tensor(length)
    k, v = (tensor(length - 1 if case == "cross" else length) for _ in range(2))
    valid = length + 1 if case == "bad_kv" else length - 3
    meta = SimpleNamespace(
        attn_mask=object() if case == "mask" else None,
        packed_padding=None if case == "no_padding" else SimpleNamespace(kv_length=valid),
    )
    assert layer.forward_npu(q, k, v, meta) == ("packed" if packed else "fallback")
    if packed:
        k.__getitem__.assert_called_once_with((slice(None), slice(None, valid)))
        v.__getitem__.assert_called_once_with((slice(None), slice(None, valid)))
        op.assert_called_once_with(
            q,
            k.__getitem__.return_value,
            v.__getitem__.return_value,
            head_num=heads,
            input_layout="BSND",
            scale=0.125,
            keep_prob=1.0,
            inner_precise=0,
            sparse_mode=0,
        )
    else:
        op.assert_not_called()
