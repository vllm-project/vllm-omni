# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import sys
import types
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from pytest_mock import MockerFixture

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

_HEAD_DIM = 128
_ROTARY_DIM = 96
_EPS = 1e-5
_HEAD_COUNTS = (4, 2, 2)


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    rope_table: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    half = _ROTARY_DIM // 2

    def apply(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        x = F.rms_norm(x, (_HEAD_DIM,), weight, _EPS)
        cos = rope_table[..., :half].unsqueeze(1)
        sin = rope_table[..., half:].unsqueeze(1)
        return torch.cat(
            (
                x[..., :half] * cos - x[..., half:_ROTARY_DIM] * sin,
                x[..., half:_ROTARY_DIM] * cos + x[..., :half] * sin,
                x[..., _ROTARY_DIM:],
            ),
            dim=-1,
        )

    return apply(q, q_weight), apply(k, k_weight)


def _inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(7)
    tokens, heads = 11, 4
    q = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16)
    k = torch.randn(tokens, heads, _HEAD_DIM, dtype=torch.bfloat16)
    q_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16)
    k_weight = torch.randn(_HEAD_DIM, dtype=torch.bfloat16)
    freqs = torch.randn(tokens, _ROTARY_DIM // 2)
    rope_table = torch.cat((torch.cos(freqs), torch.sin(freqs)), dim=-1).to(torch.bfloat16)
    return q, k, q_weight, k_weight, rope_table


def _packed_inputs(device: str = "cpu"):
    q, k, q_weight, k_weight, rope_table = (tensor.to(device) for tensor in _inputs())
    k = k[:, : _HEAD_COUNTS[1]]
    v = -k
    qkv = torch.cat((q, k, v), dim=1).flatten(1)
    return qkv, q_weight, k_weight, rope_table


def _run_packed(qkv, q_weight, k_weight, rope_table, eps=_EPS):
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

    return fused_qkv_split_norm_rope(
        qkv,
        q_weight,
        k_weight,
        rope_table,
        eps,
        num_heads=_HEAD_COUNTS[0],
        num_kv_heads=_HEAD_COUNTS[1],
        head_dim=q_weight.shape[0],
    )


@pytest.mark.cpu
def test_npu_qk_norm_rope_uses_torch_npu_fused_primitives_without_mindiesd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    calls: dict[str, int] = {"rms_norm": 0, "rotary_mul": 0}

    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        return (F.rms_norm(x, (_HEAD_DIM,), gamma, epsilon),)

    def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        assert x.shape[-1] == _ROTARY_DIM
        assert cos.shape == (1, x.shape[1], 1, _ROTARY_DIM)
        assert sin.shape == cos.shape
        half = _ROTARY_DIM // 2
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm, npu_rotary_mul=npu_rotary_mul),
    )
    q, k, q_weight, k_weight, rope_table = _inputs()

    actual_q, actual_k = fused._npu_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        _ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == {"rms_norm": 2, "rotary_mul": 2}
    torch.testing.assert_close(actual_q, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(actual_k, expected_k, atol=0, rtol=0)


@pytest.mark.cpu
def test_npu_qk_norm_rope_ignores_installed_mindiesd(monkeypatch: pytest.MonkeyPatch) -> None:
    """Pin the #4042 contract: MindIE-SD stays unused even when importable.

    The NPU path always composes torch_npu's own fused primitives; a
    mindiesd install must never route ``_npu_apply_rope_table`` back to
    ``mindiesd.rotary_position_embedding``.
    """
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    calls: dict[str, int] = {"rms_norm": 0, "rotary_mul": 0, "mindiesd_rope": 0}

    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float):
        calls["rms_norm"] += 1
        return (F.rms_norm(x, (_HEAD_DIM,), gamma, epsilon),)

    def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor):
        calls["rotary_mul"] += 1
        assert x.shape[-1] == _ROTARY_DIM
        assert cos.shape == (1, x.shape[1], 1, _ROTARY_DIM)
        assert sin.shape == cos.shape
        half = _ROTARY_DIM // 2
        return torch.cat(
            (
                x[..., :half] * cos[..., :half] - x[..., half:] * sin[..., :half],
                x[..., half:] * cos[..., half:] + x[..., :half] * sin[..., half:],
            ),
            dim=-1,
        )

    def rotary_position_embedding(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, **kwargs):
        calls["mindiesd_rope"] += 1
        return x

    monkeypatch.setitem(
        sys.modules,
        "torch_npu",
        types.SimpleNamespace(npu_rms_norm=npu_rms_norm, npu_rotary_mul=npu_rotary_mul),
    )
    monkeypatch.setitem(
        sys.modules,
        "mindiesd",
        types.SimpleNamespace(rotary_position_embedding=rotary_position_embedding),
    )
    q, k, q_weight, k_weight, rope_table = _inputs()

    actual_q, actual_k = fused._npu_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        _ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == {"rms_norm": 2, "rotary_mul": 2, "mindiesd_rope": 0}
    torch.testing.assert_close(actual_q, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(actual_k, expected_k, atol=0, rtol=0)


@pytest.mark.cpu
def test_npu_eagle_receives_original_packed_qkv(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    qkv, expected_q_weight, expected_k_weight, rope_table = _packed_inputs()
    packed = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM))
    q, k, v = packed.split(_HEAD_COUNTS, dim=1)
    outputs = (q.neg(), k.neg(), v.clone())
    eps = 1e-6

    def eagle(
        qkv, q_weight, k_weight, rope_cos, rope_sin, split_sizes, norm_type, rope_mode, rotary_dim, epsilon, output_bnsd
    ):
        assert qkv.data_ptr() == packed.data_ptr()
        torch.testing.assert_close(qkv, packed, check_stride=True)
        assert q_weight is expected_q_weight and k_weight is expected_k_weight
        cos, sin = rope_table.chunk(2, dim=-1)
        torch.testing.assert_close(rope_cos, cos)
        torch.testing.assert_close(rope_sin, sin)
        assert rope_cos.is_contiguous() and rope_sin.is_contiguous()
        assert tuple(split_sizes) == _HEAD_COUNTS
        assert (norm_type, rope_mode, rotary_dim, epsilon, output_bnsd) == (3, 1, _ROTARY_DIM, eps, False)
        return outputs

    monkeypatch.setattr(fused.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(fused, "fused_qk_norm_rope", Mock(side_effect=AssertionError("unexpected fallback")))
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", types.SimpleNamespace(eagle_split_norm_rope_concat=eagle))

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, expected_q_weight, expected_k_weight, rope_table, eps)

    assert q_out is outputs[0] and k_out is outputs[1] and v_out is outputs[2]
    assert q_raw is None and k_raw is None


@pytest.mark.cpu
@pytest.mark.parametrize("is_npu", [True, False], ids=["npu-without-eagle", "non-npu-with-eagle"])
def test_packed_qkv_fallback(monkeypatch: pytest.MonkeyPatch, is_npu: bool) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    qkv, q_weight, k_weight, rope_table = _packed_inputs()
    q, k, v = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM)).split(_HEAD_COUNTS, dim=1)
    monkeypatch.setattr(fused.current_omni_platform, "is_npu", lambda: is_npu)
    eagle = Mock(side_effect=AssertionError("unexpected Eagle invocation"))
    module = None if is_npu else types.SimpleNamespace(eagle_split_norm_rope_concat=eagle)
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", module)

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, q_weight, k_weight, rope_table)

    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)
    torch.testing.assert_close(q_out, expected_q, atol=0, rtol=0)
    torch.testing.assert_close(k_out, expected_k, atol=0, rtol=0)
    torch.testing.assert_close(v_out, v, atol=0, rtol=0)
    assert q_raw is not None and k_raw is not None
    assert q_raw.data_ptr() == qkv.data_ptr()
    torch.testing.assert_close(q_raw, q, atol=0, rtol=0)
    torch.testing.assert_close(k_raw, k, atol=0, rtol=0)


def _eagle_with_partitions(packed, *args, num_head_partitions=1, **kwargs):
    qkv = packed.split(_HEAD_COUNTS, dim=1)
    if num_head_partitions == 1:
        return qkv
    return tuple(x.unflatten(1, (num_head_partitions, -1)).transpose(0, 1).contiguous() for x in qkv)


@pytest.mark.cpu
def test_packed_qkv_device_dispatch(
    monkeypatch: pytest.MonkeyPatch, mocker: MockerFixture, request: pytest.FixtureRequest
) -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    cases = (
        ("ASCEND910_9362", 2, False),
        ("Ascend910C", 1, False),
        ("Ascend910B4", 1, True),
        ("Ascend950", 2, True),
    )
    device_name = mocker.Mock(side_effect=[name for name, _, _ in cases])
    mocker.patch.object(torch, "npu", types.SimpleNamespace(get_device_name=device_name), create=True)
    mocker.patch.object(fused.current_omni_platform, "is_npu", return_value=True)
    is_a5 = mocker.patch("vllm_omni.platforms.npu.is_a5")
    ops = types.SimpleNamespace(eagle_split_norm_rope_concat=_eagle_with_partitions)
    eagle = mocker.spy(ops, "eagle_split_norm_rope_concat")
    monkeypatch.setitem(sys.modules, "mindiesd.fused_ops", ops)
    fused._is_a3.cache_clear()
    request.addfinalizer(fused._is_a3.cache_clear)

    qkv, q_weight, k_weight, rope_table = _packed_inputs()
    inputs = mocker.Mock(shape=qkv.shape)
    inputs.unflatten.side_effect = qkv.unflatten
    for index in (*range(len(cases)), 0):
        name, partitions, use_eagle = cases[index]
        inputs.device = types.SimpleNamespace(type="npu", index=index)
        is_a5.return_value = name == "Ascend950"
        assert fused.supports_eagle_head_partitions() == (use_eagle and partitions > 1)
        eagle.reset_mock()
        q, k, v, q_raw, k_raw = fused.fused_qkv_split_norm_rope(
            inputs,
            q_weight,
            k_weight,
            rope_table,
            _EPS,
            num_heads=_HEAD_COUNTS[0],
            num_kv_heads=_HEAD_COUNTS[1],
            head_dim=_HEAD_DIM,
            num_head_partitions=partitions,
        )
        if use_eagle:
            eagle.assert_called_once()
            assert eagle.call_args.kwargs.get("num_head_partitions", 1) == partitions
            assert q_raw is None and k_raw is None
        else:
            eagle.assert_not_called()
            assert q_raw is not None and k_raw is not None
        for output, heads in zip((q, k, v), _HEAD_COUNTS, strict=True):
            expected: tuple[int, ...] = (qkv.shape[0], heads, _HEAD_DIM)
            if use_eagle and partitions > 1:
                expected = (partitions, qkv.shape[0], heads // partitions, _HEAD_DIM)
            assert output.shape == expected
    assert device_name.call_args_list == [mocker.call(i) for i in range(len(cases))]


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_packed_qkv_a3_matches_split_qk() -> None:
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    qkv, q_weight, k_weight, rope_table = _packed_inputs("npu")
    assert fused._is_a3(qkv.device.index)
    q_raw, k_raw, v = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM)).split(_HEAD_COUNTS, dim=1)
    q, k = fused.fused_qk_norm_rope(q_raw, k_raw, q_weight, k_weight, rope_table, _EPS)

    actual = _run_packed(qkv, q_weight, k_weight, rope_table)

    for output, expected in zip(actual, (q, k, v, q_raw, k_raw), strict=True):
        torch.testing.assert_close(output, expected, atol=0, rtol=0, check_stride=True)
    for output, expected in zip(actual[2:], (v, q_raw, k_raw), strict=True):
        assert output.data_ptr() == expected.data_ptr()


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_fused_qk_norm_rope_npu_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise the split-Q/K entry point with real torch_npu primitives."""
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    q, k, q_weight, k_weight, rope_table = (tensor.to("npu") for tensor in _inputs())
    calls = 0
    original_npu_impl = fused._npu_qk_norm_rope

    def capture_npu_impl(*args, **kwargs):
        nonlocal calls
        calls += 1
        return original_npu_impl(*args, **kwargs)

    monkeypatch.setattr(fused, "_npu_qk_norm_rope", capture_npu_impl)
    actual_q, actual_k = fused.fused_qk_norm_rope(
        q,
        k,
        q_weight,
        k_weight,
        rope_table,
        _EPS,
        head_dim=_HEAD_DIM,
        rotary_dim=_ROTARY_DIM,
    )
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)

    assert calls == 1
    torch.testing.assert_close(actual_q, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(actual_k, expected_k, atol=2e-2, rtol=2e-2)


@hardware_test(res={"npu": "A2"}, num_cards=1)
def test_packed_qkv_eagle_npu_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    torch_npu = pytest.importorskip("torch_npu")
    from vllm_ascend.device.hardware import AscendDeviceType, device_type_from_runtime_soc

    if device_type_from_runtime_soc(torch_npu.npu.get_soc_version()) is AscendDeviceType.A3:
        pytest.skip("MindIE-SD EagleSplitNormRopeConcat is not registered for ascend910_93 (A3)")

    ops = pytest.importorskip("mindiesd.fused_ops")
    if not hasattr(ops, "eagle_split_norm_rope_concat"):
        pytest.skip("MindIE-SD Eagle is unavailable")
    eagle = Mock(wraps=ops.eagle_split_norm_rope_concat)
    monkeypatch.setattr(ops, "eagle_split_norm_rope_concat", eagle)
    qkv, q_weight, k_weight, rope_table = _packed_inputs("npu")
    q, k, v = qkv.unflatten(-1, (sum(_HEAD_COUNTS), _HEAD_DIM)).split(_HEAD_COUNTS, dim=1)

    q_out, k_out, v_out, q_raw, k_raw = _run_packed(qkv, q_weight, k_weight, rope_table)

    eagle.assert_called_once()
    expected_q, expected_k = _reference(q, k, q_weight, k_weight, rope_table)
    torch.testing.assert_close(q_out, expected_q, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k_out, expected_k, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v_out, v, atol=0, rtol=0)
    assert q_raw is None and k_raw is None


@pytest.mark.parametrize(("tokens", "partitions"), [(9440, 4), (4720, 8)])
@hardware_test(res={"npu": "A5"}, num_cards=1)
def test_eagle_head_partitions_match_ulysses_send_buffer(tokens, partitions):
    from vllm_omni.diffusion.layers import fused_qk_norm_rope as fused

    if not fused.supports_eagle_head_partitions():
        pytest.skip("MindIE-SD does not support head-partitioned Eagle outputs")

    heads = 56
    generator = torch.Generator().manual_seed(42)

    def sample(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, generator=generator).to("npu")

    args = (
        sample(tokens, 3 * heads * _HEAD_DIM),
        sample(_HEAD_DIM),
        sample(_HEAD_DIM),
        sample(tokens, _ROTARY_DIM),
        _EPS,
    )
    kwargs = dict(num_heads=heads, num_kv_heads=heads, head_dim=_HEAD_DIM)
    original = fused.fused_qkv_split_norm_rope(*args, **kwargs)
    grouped = fused.fused_qkv_split_norm_rope(*args, **kwargs, num_head_partitions=partitions)
    for snd, send in zip(original[:3], grouped[:3], strict=True):
        expected = snd.view(tokens, partitions, heads // partitions, _HEAD_DIM).transpose(0, 1).contiguous()
        assert send.is_contiguous()
        assert torch.equal(send.view(torch.int16), expected.view(torch.int16))
