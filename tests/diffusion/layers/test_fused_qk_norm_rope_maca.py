# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_omni.diffusion.layers import fused_qk_norm_rope as ops

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "platform, compiling, interleaved, tokens, dtype, strided, path",
    [
        pytest.param("maca", False, False, 17, torch.bfloat16, False, "token", id="maca-eager"),
        pytest.param("maca", False, False, 17, torch.bfloat16, True, "per-tensor", id="maca-strided"),
        pytest.param("maca", True, False, 17, torch.bfloat16, False, "eager", id="maca-compiled"),
        pytest.param("cuda", True, False, 17, torch.bfloat16, False, "token", id="cuda-compiled"),
        pytest.param("cuda", False, False, 17, torch.bfloat16, True, "per-tensor", id="cuda-strided"),
        pytest.param("rocm", False, False, 17, torch.bfloat16, False, "eager", id="other-platform"),
        pytest.param("rdna4", False, False, 17, torch.bfloat16, False, "token", id="rdna4-token"),
        pytest.param("rdna4", False, False, 17, torch.bfloat16, True, "per-tensor", id="rdna4-strided"),
        pytest.param("maca", False, True, 17, torch.bfloat16, False, "eager", id="maca-interleaved"),
        pytest.param("maca", False, False, 0, torch.bfloat16, False, "token", id="maca-zero-tokens"),
        pytest.param("maca", False, False, 17, torch.float32, False, "eager", id="maca-fp32"),
    ],
)
def test_half_split_qk_rope_dispatch(monkeypatch, platform, compiling, interleaved, tokens, dtype, strided, path):
    monkeypatch.setattr(ops, "HAS_TRITON", True)
    monkeypatch.setattr(
        ops,
        "current_platform",
        SimpleNamespace(
            device_name=platform,
            is_cuda=lambda: platform == "cuda",
            is_rocm=lambda: platform in ("rocm", "rdna4"),
            is_xpu=lambda: False,
        ),
    )
    monkeypatch.setattr(ops, "current_omni_platform", SimpleNamespace(is_npu=lambda: False))
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: compiling)

    monkeypatch.setattr(ops, "_on_rocm_rdna4", lambda: platform == "rdna4")
    if platform in ("rocm", "rdna4"):
        for pairing in (False, True):
            available = ops.fused_qk_norm_rope_available(torch.device("cuda"), dtype, 128, 96, interleaved=pairing)
            assert available is (platform == "rdna4")

    custom_op = Mock(side_effect=ops._fused_qk_norm_rope_impl)
    launch_token = Mock(side_effect=lambda q, k, *_: (q, k))
    launch_per_tensor = Mock(side_effect=lambda x, *_: x)
    eager = Mock(side_effect=lambda q, k, *_: (q, k))
    monkeypatch.setattr(torch.ops.vllm_omni, "fused_qk_norm_rope", custom_op)
    monkeypatch.setattr(ops, "_launch_token_qk_norm_rope", launch_token)
    monkeypatch.setattr(ops, "_launch_fused_rms_norm_rope", launch_per_tensor)
    monkeypatch.setattr(ops, "_eager_qk_norm_rope", eager)

    with FakeTensorMode(), torch.inference_mode():
        if strided:
            qkv = torch.empty(21, tokens, 128, dtype=dtype, device="cuda").transpose(0, 1)
        else:
            qkv = torch.empty(tokens, 21, 128, dtype=dtype, device="cuda")
        q, k, _ = qkv.split(7, dim=1)
        q_weight = qkv.new_empty(128)
        k_weight = qkv.new_empty(128)
        rope_table = qkv.new_empty((tokens, 96))
        out_q, out_k = ops.fused_qk_norm_rope(q, k, q_weight, k_weight, rope_table, 1e-6, interleaved=interleaved)

    assert out_q is q and out_k is k
    assert custom_op.call_count == (path != "eager")
    assert launch_token.call_count == (path == "token")
    assert launch_per_tensor.call_count == (2 if path == "per-tensor" else 0)
    assert eager.call_count == (path == "eager")
    if path == "token":
        launch_token.assert_called_once_with(q, k, q_weight, k_weight, rope_table, 1e-6)
    elif path == "per-tensor":
        assert launch_per_tensor.call_args_list[0].args[0] is q
        assert launch_per_tensor.call_args_list[1].args[0] is k
