# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-agnostic tests for the diffusion ``act_quant`` fusion pass.

A test-only quantizer and fused op stand in for a platform's kernels, so the
pattern, its validation and the replacement run through real Inductor on CPU.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
import torch.nn.functional as F
from torch.library import Library
from vllm.config import VllmConfig
from vllm.model_executor.layers.quantization.utils.quant_utils import kMxfp8Dynamic
from vllm.utils.torch_utils import direct_register_custom_op

from vllm_omni.diffusion.compilation import pass_manager as pm_module
from vllm_omni.diffusion.compilation.fusion_registry import ACT_SILU_AND_MUL, FusedOpSpec, FusionKey
from vllm_omni.diffusion.compilation.pass_manager import (
    INDUCTOR_POST_GRAD_OPTION,
    OmniPostGradPassManager,
    build_diffusion_pass_manager,
    with_fusion_passes,
)
from vllm_omni.diffusion.compilation.passes.act_quant_fusion import ActQuantFusionPass

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

GROUP = 32
_calls = {"quant": 0, "fused": 0}


def _ref_quant(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, f = h.shape
    group = GROUP if f % GROUP == 0 else f
    g = h.float().reshape(m, f // group, group)
    # Power-of-two e8m0 scales like MX quantizers; Inductor cannot codegen this dtype.
    scale = torch.exp2(torch.ceil(torch.log2(g.abs().amax(-1).clamp_min(1e-6))))
    return (g / scale[..., None]).reshape(m, f).to(h.dtype), scale.to(torch.float8_e8m0fnu)


def _quant_impl(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _calls["quant"] += 1
    return _ref_quant(h)


def _quant_fake(h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    m, f = h.shape
    group = GROUP if f % GROUP == 0 else f
    return h.new_empty((m, f)), h.new_empty((m, f // group), dtype=torch.float8_e8m0fnu)


def _fused_impl(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    _calls["fused"] += 1
    f = x.shape[-1] // 2
    return _ref_quant(F.silu(x[:, :f]) * x[:, f:])


def _fused_fake(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return _quant_fake(x.new_empty((x.shape[0], x.shape[1] // 2)))


_LIB = Library("omni_fusion_test", "FRAGMENT")
for _name, _impl, _fake in (("quant", _quant_impl, _quant_fake), ("silu_mul_quant", _fused_impl, _fused_fake)):
    if not hasattr(torch.ops.omni_fusion_test, _name):
        direct_register_custom_op(_name, _impl, mutates_args=[], fake_impl=_fake, target_lib=_LIB, dispatch_key="CPU")

QUANT = torch.ops.omni_fusion_test.quant.default
FUSED = torch.ops.omni_fusion_test.silu_mul_quant.default
KEY = FusionKey(ACT_SILU_AND_MUL, kMxfp8Dynamic)
SPEC = FusedOpSpec(quant_op=QUANT, fused_op=FUSED, group_size=GROUP)


class _Platform:
    def __init__(self, fused_ops=None, inductor: bool = True) -> None:
        self._fused_ops = {KEY: SPEC} if fused_ops is None else fused_ops
        self._inductor = inductor

    def supports_torch_inductor(self) -> bool:
        return self._inductor

    def get_diffusion_fused_ops(self):
        return self._fused_ops


def _silu_mul(x: torch.Tensor) -> torch.Tensor:
    d = x.shape[-1] // 2
    return F.silu(x[..., :d]) * x[..., d:]


def _run(fn, x: torch.Tensor, spec: FusedOpSpec = SPEC):
    torch._dynamo.reset()
    fusion = ActQuantFusionPass(VllmConfig(), {KEY: spec})
    options = {INDUCTOR_POST_GRAD_OPTION: OmniPostGradPassManager([fusion])}
    compiled = torch.compile(fn, backend="inductor", fullgraph=True, dynamic=False, options=options)
    _calls.update(quant=0, fused=0)
    # A warm FX graph cache would skip the pass, leaving matched_count at 0.
    with torch._inductor.config.patch(fx_graph_cache=False, fx_graph_remote_cache=False):
        out = compiled(x)
    return out, fusion.matched_count, dict(_calls)


def _quant_2d(x):
    return QUANT(_silu_mul(x))


def _quant_flat(x):
    h = _silu_mul(x)
    return QUANT(h.reshape(-1, h.shape[-1]))


@pytest.mark.parametrize("fn, shape", [(_quant_2d, (16, 4 * GROUP)), (_quant_flat, (2, 8, 4 * GROUP))])
def test_fuses_silu_mul_into_quantizer(fn, shape):
    x = torch.randn(shape, dtype=torch.bfloat16)
    (q, s), matched, calls = _run(fn, x)

    assert matched == 1
    assert calls == {"quant": 0, "fused": 1}
    ref_q, ref_s = fn(x)
    torch.testing.assert_close(q, ref_q)
    torch.testing.assert_close(s.float(), ref_s.float())


def _extra_consumer(x):
    h = _silu_mul(x)
    q, s = QUANT(h)
    return q, s, h.sum()


def _swapped_halves(x):
    d = x.shape[-1] // 2
    return QUANT(F.silu(x[..., d:]) * x[..., :d])


def _row_changing_reshape(x):
    h = _silu_mul(x)
    return QUANT(h.reshape(-1, h.shape[-1] // 2))


@pytest.mark.parametrize(
    "fn, shape, dtype",
    [
        pytest.param(_extra_consumer, (16, 4 * GROUP), torch.bfloat16, id="activation-has-other-users"),
        pytest.param(_swapped_halves, (16, 4 * GROUP), torch.bfloat16, id="gate-up-swapped"),
        pytest.param(_row_changing_reshape, (2, 8, 4 * GROUP), torch.bfloat16, id="reshape-changes-rows"),
        pytest.param(_quant_2d, (16, 3 * GROUP), torch.bfloat16, id="F-not-group-aligned"),
        pytest.param(_quant_2d, (16, 4 * GROUP), torch.float32, id="unsupported-dtype"),
    ],
)
def test_leaves_unsafe_matches_unfused(fn, shape, dtype):
    x = torch.randn(shape, dtype=dtype)
    out, matched, calls = _run(fn, x)

    assert matched == 0
    assert calls == {"quant": 1, "fused": 0}
    # Inductor may keep the unfused activation in fp32, which can flip a power-of-two
    # scale at a boundary, so compare dequantized values loosely.
    for got, ref in zip(_dequant(out), _dequant(fn(x))):
        torch.testing.assert_close(got, ref, atol=5e-2, rtol=5e-2)


def _dequant(out):
    q, s, *rest = out
    group = q.shape[-1] // s.shape[-1]
    deq = (q.float().unflatten(-1, (-1, group)) * s.float()[..., None]).flatten(-2)
    return [deq, *(r.float() for r in rest)]


def test_platform_validate_match_can_reject():
    spec = dataclasses.replace(SPEC, validate_match=lambda x: x.shape[0] > 1024)
    _, matched, calls = _run(_quant_2d, torch.randn(16, 4 * GROUP, dtype=torch.bfloat16), spec)

    assert matched == 0
    assert calls == {"quant": 1, "fused": 0}


def test_uuid_tracks_kernel_contract():
    base = ActQuantFusionPass(VllmConfig(), {KEY: SPEC}).uuid()
    bumped = ActQuantFusionPass(VllmConfig(), {KEY: dataclasses.replace(SPEC, variant_id="v2")}).uuid()

    assert base == ActQuantFusionPass(VllmConfig(), {KEY: SPEC}).uuid()
    assert base != bumped


@pytest.mark.parametrize(
    "passes, enforce_eager, platform",
    [
        (None, False, _Platform()),
        ([], False, _Platform()),
        (["act_quant"], True, _Platform()),
        (["act_quant"], False, _Platform(inductor=False)),
        (["act_quant"], False, _Platform(fused_ops={})),
    ],
)
def test_build_pass_manager_disabled(passes, enforce_eager, platform):
    assert build_diffusion_pass_manager(VllmConfig(), passes, enforce_eager=enforce_eager, platform=platform) is None


def test_build_pass_manager_rejects_unknown_pass():
    with pytest.raises(ValueError, match="bogus"):
        build_diffusion_pass_manager(VllmConfig(), ["bogus"], enforce_eager=False, platform=_Platform())


def test_with_fusion_passes_merges_inductor_options(monkeypatch):
    manager = build_diffusion_pass_manager(VllmConfig(), ["act_quant"], enforce_eager=False, platform=_Platform())
    assert manager is not None
    monkeypatch.setattr(pm_module, "_active_pass_manager", manager)

    kwargs = with_fusion_passes({"dynamic": True, "options": {"triton.cudagraphs": False}})
    assert kwargs["options"] == {"triton.cudagraphs": False, INDUCTOR_POST_GRAD_OPTION: manager}
    assert with_fusion_passes({"backend": "eager"}) == {"backend": "eager"}

    monkeypatch.setattr(pm_module, "_active_pass_manager", None)
    assert with_fusion_passes({"dynamic": True}) == {"dynamic": True}
