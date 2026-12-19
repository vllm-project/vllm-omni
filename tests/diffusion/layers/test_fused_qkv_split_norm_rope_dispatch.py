# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
from types import SimpleNamespace

import pytest
import torch
from pytest_mock import MockerFixture

from tests.diffusion.layers.test_fused_qk_norm_rope_npu import (
    _EPS,
    _HEAD_COUNTS,
    _HEAD_DIM,
    _packed_inputs,
    _reference,
)
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
@pytest.mark.parametrize(
    "device_type,device_name,is_npu,use_eagle",
    [
        ("npu", "Ascend910_9362", True, False),
        ("npu", "ASCEND910_9391", True, False),
        ("npu", "Ascend910C", True, False),
        ("npu", "Ascend910B4", True, True),
        ("npu", "Ascend910_9599", True, True),
        ("cpu", None, True, True),
        ("cpu", None, False, False),
    ],
)
def test_packed_qkv_device_dispatch(
    monkeypatch: pytest.MonkeyPatch,
    mocker: MockerFixture,
    device_type: str,
    device_name: str | None,
    is_npu: bool,
    use_eagle: bool,
) -> None:
    qkv, q_weight, k_weight, rope_table = _packed_inputs()
    packed = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM))
    q_raw, k_raw, v = packed.split(_HEAD_COUNTS, dim=1)
    q, k = _reference(q_raw, k_raw, q_weight, k_weight, rope_table)
    inputs = mocker.Mock(shape=qkv.shape, device=SimpleNamespace(type=device_type))
    inputs.unflatten.side_effect = qkv.unflatten
    device_query = mocker.Mock(return_value=device_name)
    if device_type == "cpu":
        device_query.side_effect = AssertionError("CPU input queried an NPU device name")
    monkeypatch.setattr(torch, "npu", SimpleNamespace(get_device_name=device_query), raising=False)
    monkeypatch.setattr(fused.current_omni_platform, "is_npu", mocker.Mock(return_value=is_npu))
    fallback = mocker.Mock(return_value=(q, k))
    monkeypatch.setattr(fused, "fused_qk_norm_rope", fallback)
    eagle = mocker.Mock(return_value=(q, k, v))
    if not use_eagle:
        eagle.side_effect = RuntimeError("aclnnEagleSplitNormRopeConcat: The tiling function does not exist")
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", SimpleNamespace(eagle_split_norm_rope_concat=eagle))

    actual = fused.fused_qkv_split_norm_rope(
        inputs,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        num_heads=_HEAD_COUNTS[0],
        num_kv_heads=_HEAD_COUNTS[1],
        head_dim=_HEAD_DIM,
    )

    for output, expected in zip(actual[:3], (q, k, v), strict=True):
        torch.testing.assert_close(output, expected, atol=0, rtol=0)
    if use_eagle:
        eagle.assert_called_once()
        fallback.assert_not_called()
        torch.testing.assert_close(eagle.call_args.args[0], packed, atol=0, rtol=0, check_stride=True)
        assert eagle.call_args.args[0].data_ptr() == qkv.data_ptr()
        assert actual[3:] == (None, None)
    else:
        eagle.assert_not_called()
        fallback.assert_called_once()
        assert fallback.call_args.args[2:] == (q_weight, k_weight, rope_table, _EPS)
        for output, expected in zip(actual[3:], (q_raw, k_raw), strict=True):
            torch.testing.assert_close(output, expected, atol=0, rtol=0, check_stride=True)
            assert output.data_ptr() == expected.data_ptr()
    if device_type == "cpu":
        device_query.assert_not_called()


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("device_name", ["Ascend910_9362", "Ascend910C"])
def test_a3_dispatch_with_real_npu_tensors(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, device_name: str
) -> None:
    qkv, q_weight, k_weight, rope_table = _packed_inputs("npu")
    packed = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM))
    q_raw, k_raw, v = packed.split(_HEAD_COUNTS, dim=1)
    expected_q, expected_k = fused.fused_qk_norm_rope(q_raw, k_raw, q_weight, k_weight, rope_table, _EPS)
    monkeypatch.setattr(torch.npu, "get_device_name", mocker.Mock(return_value=device_name))
    eagle = mocker.Mock(side_effect=RuntimeError("aclnnEagleSplitNormRopeConcat: The tiling function does not exist"))
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", SimpleNamespace(eagle_split_norm_rope_concat=eagle))

    actual = fused.fused_qkv_split_norm_rope(
        qkv,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        num_heads=_HEAD_COUNTS[0],
        num_kv_heads=_HEAD_COUNTS[1],
        head_dim=_HEAD_DIM,
    )

    eagle.assert_not_called()
    for output, expected in zip(actual, (expected_q, expected_k, v, q_raw, k_raw), strict=True):
        torch.testing.assert_close(output, expected, atol=0, rtol=0, check_stride=True)
    assert actual[3].data_ptr() == q_raw.data_ptr()
    assert actual[4].data_ptr() == k_raw.data_ptr()
