# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Kernel-free CI contract and probe self-check tests for the fused MXFP8 producers."""

import pytest
import torch

from tests.helpers.mxfp8_real_linear import ref_add_layer_norm_quant, ref_mxfp8_quantize
from vllm_omni.diffusion.layers import fused_add_norm_quant as fan
from vllm_omni.diffusion.layers import fused_gelu_quant as fgq

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _Consumer(torch.nn.Module):
    def __init__(self, key: object, block_major: bool = False) -> None:
        super().__init__()
        self._input_quant_key = key
        self.mxfp8_block_major_a_scale = block_major


def _dequant(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    rows, hidden = q.shape
    return (q.float().view(rows, -1, 32) * s.to(torch.float32).contiguous().view(rows, -1, 1)).view(rows, hidden)


def _mx_close(got: torch.Tensor, ref: torch.Tensor) -> bool:
    blockmax = ref.abs().view(ref.shape[0], -1, 32).amax(-1, keepdim=True).expand(-1, -1, 32).reshape(ref.shape)
    return bool(((got - ref).abs() <= blockmax / 8 + 1e-6).all())


def _enable_cpu_add_ln(monkeypatch: pytest.MonkeyPatch, kernel: object) -> None:
    monkeypatch.setattr(fan, "_KERNEL", kernel)
    monkeypatch.setattr(fan, "_FUSED_ADD_LN_MXFP8", True)
    monkeypatch.setattr(fan, "_ADD_LN_PROBED", False)
    monkeypatch.setattr(fan, "_PROBE_DEVICE", "cpu")


def test_probe_accepts_valid_kernel_and_enables_consumer(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_cpu_add_ln(monkeypatch, ref_add_layer_norm_quant)
    consumer = _Consumer(fan.kMxfp8Dynamic)
    assert fan.has_fused_add_layernorm_consumer(consumer)
    assert fan._ADD_LN_PROBED and fan._FUSED_ADD_LN_MXFP8


@pytest.mark.parametrize(
    "defect",
    [
        "out_of_place",
        "dropped_gate",
        "wrong_tuple_order",
        "short_tuple",
        "transposed_scale",
        "wrong_modulation",
        "runtime_error",
    ],
)
def test_probe_disables_fusion_on_broken_kernel(monkeypatch: pytest.MonkeyPatch, defect: str) -> None:
    def bad_kernel(x, y, gate, weight, bias, eps=1e-6):
        if defect == "runtime_error":
            raise RuntimeError("kernel failure")
        if defect == "out_of_place":
            return ref_add_layer_norm_quant(x.clone(), y, gate, weight, bias, eps)
        if defect == "dropped_gate":
            return ref_add_layer_norm_quant(x, y, torch.ones_like(gate), weight, bias, eps)
        if defect == "wrong_modulation":
            return ref_add_layer_norm_quant(x, y, gate, torch.ones_like(weight), torch.zeros_like(bias), eps)
        q, s, out = ref_add_layer_norm_quant(x, y, gate, weight, bias, eps)
        if defect == "wrong_tuple_order":
            return out, q, s
        if defect == "short_tuple":
            return q, s
        assert defect == "transposed_scale"
        return q, s.t().contiguous().t(), out

    _enable_cpu_add_ln(monkeypatch, bad_kernel)
    consumer = _Consumer(fan.kMxfp8Dynamic)
    x = torch.ones((1, 4, 128), dtype=torch.bfloat16)
    assert not fan.has_fused_add_layernorm_consumer(consumer)
    assert not fan._FUSED_ADD_LN_MXFP8
    assert not fan.can_fuse_add_layernorm_quant(consumer, x)
    assert not fan.can_fuse_add_layernorm_quant_2seg(consumer, x)


def test_probe_disables_fusion_on_two_segment_mismatch(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = 0

    def second_segment_bad(x, y, gate, weight, bias, eps=1e-6):
        nonlocal calls
        calls += 1
        if calls == 3:
            return ref_add_layer_norm_quant(x, y, gate, torch.ones_like(weight), torch.zeros_like(bias), eps)
        return ref_add_layer_norm_quant(x, y, gate, weight, bias, eps)

    _enable_cpu_add_ln(monkeypatch, second_segment_bad)
    consumer = _Consumer(fan.kMxfp8Dynamic)
    assert not fan.has_fused_add_layernorm_consumer(consumer)
    assert calls == 3
    assert not fan._FUSED_ADD_LN_MXFP8


@pytest.mark.parametrize("block_major", [False, True])
@pytest.mark.parametrize("gated", [True, False])
def test_fused_add_layernorm_quant_wrapper_contract(
    monkeypatch: pytest.MonkeyPatch,
    block_major: bool,
    gated: bool,
) -> None:
    recorded: list[tuple[tuple[int, ...], tuple[int, ...], torch.Tensor, torch.Tensor, torch.Tensor, float]] = []

    def spy_kernel(x, y, gate, weight, bias, eps=1e-6):
        recorded.append((tuple(x.shape), tuple(y.shape), gate.clone(), weight.clone(), bias.clone(), eps))
        return ref_add_layer_norm_quant(x, y, gate, weight, bias, eps)

    _enable_cpu_add_ln(monkeypatch, spy_kernel)
    torch.manual_seed(0)
    B, S, K = 2, 5, 128
    x = torch.randn(B, S, K, dtype=torch.bfloat16)
    y = torch.randn(S, B, K, dtype=torch.bfloat16).transpose(0, 1)
    gate = torch.randn(1, 1, K, dtype=torch.bfloat16) if gated else None
    scale = 0.1 * torch.randn(1, 1, K, dtype=torch.bfloat16)
    shift = 0.1 * torch.randn(1, 1, K, dtype=torch.bfloat16)
    consumer = _Consumer(fan.kMxfp8Dynamic, block_major=block_major)
    assert fan.can_fuse_add_layernorm_quant(consumer, x, gate, scale, shift)
    recorded.clear()

    ref_res = (x + y * gate).to(x.dtype) if gate is not None else (x + y).to(x.dtype)
    ref_out = (
        torch.nn.functional.layer_norm(ref_res.float(), (K,), None, None, 1e-5) * (1 + scale.float()) + shift.float()
    )
    x_in = x.clone()
    res, qa = fan.fused_add_layernorm_quant(consumer, x_in, y, gate, 1 + scale, shift, 1e-5)
    assert len(recorded) == 1
    x_shape, y_shape, g_arg, w_arg, b_arg, eps_arg = recorded[0]
    assert x_shape == y_shape == (B * S, K)
    assert eps_arg == pytest.approx(1e-5)
    torch.testing.assert_close(w_arg, (1 + scale).reshape(K))
    torch.testing.assert_close(b_arg, shift.reshape(K))
    if gate is not None:
        torch.testing.assert_close(g_arg, gate.reshape(K))
    else:
        torch.testing.assert_close(g_arg, torch.ones(K, dtype=torch.bfloat16))
    assert res is x_in
    torch.testing.assert_close(res, ref_res)
    assert qa.orig_shape == (B, S, K) and qa.orig_dtype == torch.bfloat16
    assert qa.scale.shape == (B * S, K // 32)
    assert qa.scale.t().is_contiguous() if block_major else qa.scale.is_contiguous()
    assert _mx_close(_dequant(qa.data, qa.scale), ref_out.reshape(B * S, K))


@pytest.mark.parametrize("block_major", [False, True])
@pytest.mark.parametrize("seg", [0, 3, 8])
def test_fused_add_layernorm_quant_2seg_wrapper_contract(
    monkeypatch: pytest.MonkeyPatch,
    block_major: bool,
    seg: int,
) -> None:
    recorded: list[tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def spy_kernel(x, y, gate, weight, bias, eps=1e-6):
        recorded.append((x.shape[0], gate.clone(), weight.clone(), bias.clone()))
        return ref_add_layer_norm_quant(x, y, gate, weight, bias, eps)

    _enable_cpu_add_ln(monkeypatch, spy_kernel)
    torch.manual_seed(1)
    S, K = 8, 128
    x = torch.randn(1, S, K, dtype=torch.bfloat16)
    y = torch.randn(1, S, K, dtype=torch.bfloat16)
    gate = torch.randn(1, 2, K, dtype=torch.bfloat16)
    scale = 0.2 * torch.randn(1, 2, K, dtype=torch.bfloat16)
    shift = 0.2 * torch.randn(1, 2, K, dtype=torch.bfloat16)
    consumer = _Consumer(fan.kMxfp8Dynamic, block_major=block_major)
    assert fan.can_fuse_add_layernorm_quant_2seg(consumer, x, gate, scale, shift)
    recorded.clear()

    bounds = [0, seg, S]
    ref_res = torch.cat(
        [(x[:, bounds[i] : bounds[i + 1]] + y[:, bounds[i] : bounds[i + 1]] * gate[:, i : i + 1]) for i in range(2)],
        dim=1,
    ).to(x.dtype)
    normed = torch.nn.functional.layer_norm(ref_res.float(), (K,), None, None, 1e-6)
    ref_out = torch.cat(
        [
            normed[:, bounds[i] : bounds[i + 1]] * (1 + scale[:, i : i + 1].float()) + shift[:, i : i + 1].float()
            for i in range(2)
        ],
        dim=1,
    )

    x_in = x.clone()
    res, qa = fan.fused_add_layernorm_quant_2seg(consumer, x_in, y, gate, 1 + scale, shift, seg, 1e-6)
    expected_rows = [(i, bounds[i + 1] - bounds[i]) for i in range(2) if bounds[i + 1] > bounds[i]]
    assert len(recorded) == len(expected_rows)
    for (rows, g_arg, w_arg, b_arg), (seg_idx, want_rows) in zip(recorded, expected_rows):
        assert rows == want_rows
        torch.testing.assert_close(g_arg, gate[0, seg_idx])
        torch.testing.assert_close(w_arg, (1 + scale)[0, seg_idx])
        torch.testing.assert_close(b_arg, shift[0, seg_idx])
    assert res is x_in
    torch.testing.assert_close(res, ref_res)
    assert qa.scale.shape == (S, K // 32)
    assert qa.scale.t().is_contiguous() if block_major else qa.scale.is_contiguous()
    assert _mx_close(_dequant(qa.data, qa.scale), ref_out.reshape(S, K))


def test_fused_add_layernorm_custom_ops_fullgraph_compile(monkeypatch: pytest.MonkeyPatch) -> None:
    _enable_cpu_add_ln(monkeypatch, ref_add_layer_norm_quant)
    consumer = _Consumer(fan.kMxfp8Dynamic)
    assert fan.has_fused_add_layernorm_consumer(consumer)
    torch.manual_seed(2)
    x = torch.randn(1, 6, 128, dtype=torch.bfloat16)
    y = torch.randn(1, 6, 128, dtype=torch.bfloat16)
    gate = torch.randn(1, 2, 128, dtype=torch.bfloat16)
    weight = 1 + 0.1 * torch.randn(1, 2, 128, dtype=torch.bfloat16)
    bias = 0.1 * torch.randn(1, 2, 128, dtype=torch.bfloat16)

    def step(x_in, y_in):
        owned = x_in.clone()
        res, qa = fan.fused_add_layernorm_quant_2seg(consumer, owned, y_in, gate, weight, bias, 2, 1e-6)
        return res, qa.data, qa.scale

    torch._dynamo.reset()
    res, q, s = torch.compile(step, fullgraph=True, backend="aot_eager")(x, y)
    eager_res, eager_q, eager_s = step(x, y)
    torch.testing.assert_close(res, eager_res)
    assert torch.equal(q.view(torch.uint8), eager_q.view(torch.uint8))
    assert torch.equal(s.view(torch.uint8), eager_s.view(torch.uint8))


@pytest.mark.parametrize("block_major", [False, True])
@pytest.mark.parametrize("approximate", ["none", "tanh"])
def test_fused_gelu_quant_wrapper_contract(
    monkeypatch: pytest.MonkeyPatch,
    block_major: bool,
    approximate: str,
) -> None:
    calls: list[tuple[tuple[int, ...], int, str, bool]] = []

    def fake_gelu_mxfp8(out, x2, scales, group_size, approx, transposed):
        calls.append((tuple(x2.shape), group_size, approx, transposed))
        assert scales.t().is_contiguous() if transposed else scales.is_contiguous()
        q, s = ref_mxfp8_quantize(torch.nn.functional.gelu(x2.float(), approximate=approx))
        out.copy_(q)
        scales.copy_(s)

    monkeypatch.setattr(fgq, "_FUSED_GELU_MXFP8", True)
    monkeypatch.setattr(fgq, "_GELU_DEVICE", "cpu")
    monkeypatch.setattr(torch.ops._C, "fused_gelu_mxfp8_quant", fake_gelu_mxfp8, raising=False)
    torch.manual_seed(3)
    x = torch.randn(2, 5, 128, dtype=torch.bfloat16)
    qa = fgq.fused_gelu_quant(_Consumer(fgq.kMxfp8Dynamic, block_major=block_major), x, approximate)
    assert not isinstance(qa, torch.Tensor)
    assert calls == [((10, 128), 32, approximate, block_major)]
    assert qa.orig_shape == (2, 5, 128) and qa.orig_dtype == torch.bfloat16
    assert qa.scale.t().is_contiguous() if block_major else qa.scale.is_contiguous()
    ref = torch.nn.functional.gelu(x.float(), approximate=approximate).reshape(10, 128)
    assert _mx_close(_dequant(qa.data, qa.scale), ref)

    unfused = fgq.fused_gelu_quant(_Consumer(None, block_major=block_major), x, approximate)
    assert isinstance(unfused, torch.Tensor)
    torch.testing.assert_close(unfused, torch.nn.functional.gelu(x, approximate=approximate))
