# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contracts and CUDA parity tests for the MAGI-2 v3 sorted two-pass BF16 MoE."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
import torch

from tests.diffusion.models.magi2.test_bf16_moe_wiring import _gpu_device, _moe_inputs, _reference_forward
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.layers.cuda import fused_moe_kernels as kernels
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_v3_route_buffers_single_workspace_and_no_retention():
    buffers = moe._allocate_bf16_v3_route_buffers(256, 2, 4, 2, 16, torch.device("cpu"))
    assert len(buffers) == 7
    base_storage = buffers[0].untyped_storage().data_ptr()
    prev_end = 0
    for buf in buffers:
        assert buf.dtype == torch.int32
        assert buf.is_contiguous()
        assert buf.untyped_storage().data_ptr() == base_storage
        offset_bytes = buf.storage_offset() * buf.element_size()
        assert offset_bytes % 128 == 0
        assert offset_bytes >= prev_end
        prev_end = offset_bytes + buf.numel() * buf.element_size()

    config = moe.Magi2MultiHeadMoEConfig(
        hidden_size=16,
        num_heads=1,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=16,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(config, ep_group=Magi2ParallelGroup(None, 1, 0))
    assert not hasattr(layer, "_bf16_v3_route_buffers")


@pytest.mark.cpu
def test_v3_supported_guards(monkeypatch):
    monkeypatch.setattr(moe, "HAS_TRITON", True)
    monkeypatch.setattr(moe.tl, "histogram", object(), raising=False)
    monkeypatch.setattr(moe.tl, "sort", object(), raising=False)
    monkeypatch.setattr(moe.tl, "associative_scan", object(), raising=False)
    assert moe._bf16_twopass_v3_supported(64, 3, 256, 6)
    assert not moe._bf16_twopass_v3_supported(0, 3, 256, 6)
    assert not moe._bf16_twopass_v3_supported(64, 16, 512, 6)
    assert not moe._bf16_twopass_v3_supported(4096 * 1024, 3, 256, 6)
    monkeypatch.setattr(moe, "tl", SimpleNamespace(histogram=object(), sort=object()))
    assert not moe._bf16_twopass_v3_supported(64, 3, 256, 6)


@pytest.mark.cpu
def test_sorted_bf16_out_of_resources_fallback_and_cache(monkeypatch):
    class ResourceError(Exception):
        pass

    monkeypatch.setattr(
        kernels,
        "triton",
        SimpleNamespace(
            cdiv=lambda a, b: (a + b - 1) // b,
            runtime=SimpleNamespace(errors=SimpleNamespace(OutOfResources=ResourceError)),
        ),
    )
    monkeypatch.setattr(kernels, "_RESOLVED_SORTED_BF16_CONFIG", {})

    launches = []
    fail_on_bk64 = False

    class Probe:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                bn, bk = args[-4], args[-3]
                launches.append((grid, bn, bk, kwargs["num_warps"], kwargs["num_stages"]))
                if bn == 256 and (not fail_on_bk64 or bk == 64):
                    raise ResourceError("shared memory out of resources")

            return launch

    monkeypatch.setattr(kernels, "_grouped_gemm_bf16_sorted_kernel", Probe())

    args = (
        torch.empty((1, 1, 256), dtype=torch.bfloat16),
        torch.empty((1, 256, 2048), dtype=torch.bfloat16),
        torch.empty((128, 2048), dtype=torch.bfloat16),
        torch.empty((1, 1, 2), dtype=torch.bfloat16),
        torch.empty((128,), dtype=torch.int32),
        torch.empty((1,), dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
        torch.empty((2, 256), dtype=torch.bfloat16),
    )
    common: dict[str, Any] = dict(
        num_tokens=1,
        num_heads=1,
        num_experts=1,
        top_k=2,
        d_head=256,
        d_expert=2048,
        capacity=128,
        bm=128,
        bn=256,
        bk=64,
        gm=8,
        num_warps=8,
        num_stages=3,
        fuse_swiglu=False,
    )
    fail_on_bk64 = True
    kernels.invoke_fused_moe_bf16_sorted(*args, **common)
    kernels.invoke_fused_moe_bf16_sorted(*args, **common)
    assert launches == [
        ((1,), 256, 64, 8, 3),
        ((1,), 256, 32, 8, 2),
        ((1,), 256, 32, 8, 2),
    ]

    launches.clear()
    kernels._RESOLVED_SORTED_BF16_CONFIG.clear()
    fail_on_bk64 = False
    kernels.invoke_fused_moe_bf16_sorted(*args, **common)
    kernels.invoke_fused_moe_bf16_sorted(*args, **common)
    assert launches == [
        ((1,), 256, 64, 8, 3),
        ((1,), 256, 32, 8, 2),
        ((2,), 128, 64, 4, 2),
        ((2,), 128, 64, 4, 2),
    ]


@pytest.mark.parametrize("device_type", [pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))])
@pytest.mark.parametrize(
    ("num_tokens", "num_heads", "hidden_size", "intermediate_size", "top_k", "num_experts", "non_contig", "zero_probs"),
    [
        (1, 1, 64, 96, 2, 4, False, False),
        (256, 3, 256, 768, 6, 8, False, False),
        (1024, 3, 256, 1280, 6, 16, True, False),
        (257, 2, 128, 2048, 4, 8, False, True),
        (4100, 1, 256, 2048, 2, 4, False, False),
    ],
)
def test_bf16_twopass_v3_forward_parity_on_cuda(
    device_type, num_tokens, num_heads, hidden_size, intermediate_size, top_k, num_experts, non_contig, zero_probs
):
    device = _gpu_device(device_type)
    inputs = list(
        _moe_inputs(
            num_tokens,
            num_heads,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            num_experts=num_experts,
            seed=17,
        )
    )
    if zero_probs:
        inputs[1] = torch.zeros_like(inputs[1])
    x, probabilities, indices, gate, up, down = (tensor.to(device) for tensor in inputs)
    if non_contig:
        x = torch.cat([x, torch.randn_like(x)], dim=-1)[..., :hidden_size]
        assert not x.is_contiguous()
    if num_tokens <= 1024:
        expected = _reference_forward(*inputs)
    else:
        gather_ids, sorted_probs, offsets = moe.global_sort_routes(probabilities, indices, num_experts)
        expected = moe.torch_mh_moe_forward(x, gather_ids, sorted_probs, offsets, gate, up, down).cpu()
    actual = moe._bf16_twopass_v3_forward(x, probabilities, indices, moe._pack_bf16_w13(gate, up), down).cpu()
    assert torch.isfinite(actual).all()
    if zero_probs:
        assert torch.all(actual == 0)
        return
    rel_l2 = (actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-6)
    cos = torch.nn.functional.cosine_similarity(actual.float().flatten(), expected.float().flatten(), dim=0)
    assert rel_l2 < 1e-2
    assert cos > 0.9999


@pytest.mark.parametrize("device_type", [pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}, num_cards=1))])
def test_end_to_end_local_forward_and_ephemeral_scratch(device_type):
    device = _gpu_device(device_type)
    cfg = moe.Magi2MultiHeadMoEConfig(
        hidden_size=256 * 2,
        num_heads=2,
        num_experts=16,
        top_k=4,
        expert_intermediate_size=256,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0)).to(device)
    with torch.no_grad():
        for p in layer.parameters():
            p.normal_(0, 0.2)
    layer.prepare_bf16_weights()

    x = torch.randn(256, 2, 256, device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        probs_ref, idx_ref = layer._route(x)
        ref_out = moe.torch_mh_moe_forward(
            x, *moe.global_sort_routes(probs_ref, idx_ref, layer.num_experts), layer.W_gate, layer.W_up, layer.W_down
        )
        out = layer._local_forward(x)
        assert out.shape == x.shape and out.dtype == torch.bfloat16
        assert torch.isfinite(out).all()
        rel_l2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp_min(1e-6)
        assert rel_l2 < 1e-2
        assert not hasattr(layer, "_bf16_v3_route_buffers")
        assert not hasattr(layer, "_z_cache") and not hasattr(layer, "_routed_cache")
        del out, rel_l2
        torch.accelerator.synchronize()
        mem_before = torch.accelerator.memory_allocated(device)
        out2 = layer._local_forward(x)
        del out2
        torch.accelerator.synchronize()
        assert torch.accelerator.memory_allocated(device) == mem_before

        graph = torch.cuda.CUDAGraph()
        static_x = x.clone()
        out_warm = layer._local_forward(static_x)
        with torch.cuda.graph(graph):
            static_out = layer._local_forward(static_x)
        graph.replay()
        torch.testing.assert_close(static_out, out_warm, rtol=0, atol=0)


@pytest.mark.cpu
def test_invoke_fused_moe_bf16_sorted_validates_inputs(monkeypatch):
    from vllm_omni.diffusion.models.magi2.layers.cuda.fused_moe_kernels import invoke_fused_moe_bf16_sorted

    x = torch.zeros((4, 2, 16), dtype=torch.bfloat16)
    w = torch.zeros((8, 32, 16), dtype=torch.bfloat16)
    z = torch.zeros((64, 16), dtype=torch.bfloat16)
    probs = torch.zeros((2, 4, 2), dtype=torch.float32)
    routes = torch.zeros((64,), dtype=torch.int32)
    experts = torch.zeros((1,), dtype=torch.int32)
    total = torch.tensor([64], dtype=torch.int32)
    out = torch.zeros((16, 16), dtype=torch.bfloat16)
    common: dict[str, Any] = dict(
        num_tokens=4,
        num_heads=2,
        num_experts=4,
        top_k=2,
        d_head=16,
        d_expert=16,
        capacity=64,
        bm=64,
        bn=64,
        bk=32,
        gm=8,
        num_warps=4,
        num_stages=2,
        fuse_swiglu=True,
    )

    with pytest.raises(ValueError, match="BF16"):
        invoke_fused_moe_bf16_sorted(x.float(), w, z, probs, routes, experts, total, out, **common)
    with pytest.raises(ValueError, match="probabilities"):
        invoke_fused_moe_bf16_sorted(
            x, w, z, torch.zeros((4, 2, 2), dtype=torch.float32), routes, experts, total, out, **common
        )
    with pytest.raises(ValueError, match="weight shape"):
        invoke_fused_moe_bf16_sorted(x, w[:, :-1, :], z, probs, routes, experts, total, out, **common)
    with pytest.raises(ValueError, match="block aligned"):
        invoke_fused_moe_bf16_sorted(
            x,
            w,
            torch.zeros((60, 16), dtype=torch.bfloat16),
            probs,
            routes,
            experts,
            total,
            out,
            **{**common, "capacity": 60},
        )
    with pytest.raises(ValueError, match="total_padded"):
        invoke_fused_moe_bf16_sorted(
            x, w, z, probs, routes, experts, torch.zeros((2,), dtype=torch.int32), out, **common
        )

    launched_bms: list[int] = []

    class _NoopKernel:
        def __getitem__(self, grid):
            def launch(*args, **kwargs):
                launched_bms.append(args[-5])

            return launch

    monkeypatch.setattr(kernels, "triton", SimpleNamespace(cdiv=lambda a, b: (a + b - 1) // b))
    monkeypatch.setattr(kernels, "_grouped_gemm_bf16_sorted_kernel", _NoopKernel())
    monkeypatch.setattr(kernels, "_RESOLVED_SORTED_BF16_CONFIG", {})
    for tokens in (64, 512, 2048, 8192):
        bm, (bn, bk, warps, stages, gm), _ = moe._bf16_v3_configuration(tokens, 16)
        cap = bm * 2
        invoke_fused_moe_bf16_sorted(
            x,
            w,
            torch.zeros((cap, 16), dtype=torch.bfloat16),
            probs,
            torch.zeros((cap,), dtype=torch.int32),
            torch.zeros((cap // bm,), dtype=torch.int32),
            torch.tensor([cap], dtype=torch.int32),
            out,
            **{
                **common,
                "capacity": cap,
                "bm": bm,
                "bn": bn,
                "bk": bk,
                "gm": gm,
                "num_warps": warps,
                "num_stages": stages,
            },
        )
    assert launched_bms == [16, 32, 64, 128]


@pytest.mark.cpu
def test_local_forward_threshold_and_v3_fallback_dispatch(monkeypatch):
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setattr(moe, "_FAILED_BF16_V3_SPECS", set())
    cfg = moe.Magi2MultiHeadMoEConfig(
        hidden_size=32,
        num_heads=2,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=16,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0))
    calls: list[str] = []

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

        @property
        def is_cuda(self):
            return True

    def make_fake(tokens: int):
        return torch.zeros((tokens, 2, 16), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)

    monkeypatch.setattr(
        layer, "_route", lambda x: (torch.ones((2, x.shape[0], 2)), torch.zeros((2, x.shape[0], 2), dtype=torch.long))
    )
    monkeypatch.setattr(layer, "_get_bf16_packed_w13", lambda: torch.zeros((8, 32, 16), dtype=torch.bfloat16))
    monkeypatch.setattr(layer, "_get_bf16_route_buffers", lambda *a, **kw: ())
    monkeypatch.setattr(moe, "global_sort_routes", lambda *a, **kw: (None, None, None))

    def _record_call(tag: str):
        def _fn(x, *a, **kw):
            calls.append(tag)
            return x

        return _fn

    monkeypatch.setattr(moe, "triton_mh_moe_forward", _record_call("triton"))
    monkeypatch.setattr(moe, "_bf16_twopass_v3_forward", _record_call("v3"))
    monkeypatch.setattr(moe, "_bf16_fused_moe_forward", _record_call("legacy"))
    monkeypatch.setattr(moe, "_DEFAULT_BF16_FUSED_MOE_FORWARD", moe._bf16_fused_moe_forward)

    monkeypatch.setattr(moe, "_bf16_twopass_v3_supported", lambda *a: True)
    layer._local_forward(make_fake(63))
    layer._local_forward(make_fake(64))
    assert calls == ["triton", "v3"]

    calls.clear()
    monkeypatch.setattr(moe, "_bf16_twopass_v3_supported", lambda *a: False)
    layer._local_forward(make_fake(64))
    layer._local_forward(make_fake(4096))
    assert calls == ["triton", "legacy"]

    class _FakeOutOfResourcesError(Exception):
        pass

    monkeypatch.setattr(moe, "HAS_TRITON", True)
    monkeypatch.setattr(
        moe,
        "triton",
        SimpleNamespace(
            runtime=SimpleNamespace(errors=SimpleNamespace(OutOfResources=_FakeOutOfResourcesError)),
            compiler=SimpleNamespace(errors=SimpleNamespace()),
        ),
    )
    monkeypatch.setattr(moe, "_bf16_twopass_v3_supported", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    calls.clear()
    transient_attempts = 0

    def transient_v3(x, *a, **kw):
        nonlocal transient_attempts
        transient_attempts += 1
        if transient_attempts == 1:
            raise RuntimeError("transient error")
        calls.append("v3")
        return x

    monkeypatch.setattr(moe, "_bf16_twopass_v3_forward", transient_v3)
    layer._local_forward(make_fake(64))
    layer._local_forward(make_fake(64))
    assert calls == ["triton", "v3"]
    assert transient_attempts == 2
    assert len(moe._FAILED_BF16_V3_SPECS) == 0

    calls.clear()
    v3_attempts: list[tuple[int, tuple[int, ...]]] = []

    def shape_scoped_v3(x, probs, indices, *a, **kw):
        v3_attempts.append((int(x.shape[0]), tuple(indices.stride())))
        if int(x.shape[0]) == 64 and indices.is_contiguous():
            raise _FakeOutOfResourcesError("shared memory")
        calls.append(f"v3:{int(x.shape[0])}:{indices.stride()}")
        return x

    monkeypatch.setattr(moe, "_bf16_twopass_v3_forward", shape_scoped_v3)
    layer._local_forward(make_fake(64))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    layer._local_forward(make_fake(64))
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    layer._local_forward(make_fake(128))
    monkeypatch.setattr(
        layer,
        "_route",
        lambda x: (
            torch.ones((2, x.shape[0], 2)),
            torch.zeros((x.shape[0], 2, 2), dtype=torch.long).transpose(0, 1),
        ),
    )
    layer._local_forward(make_fake(64))
    assert calls == [
        "triton",
        "triton",
        "v3:128:(256, 2, 1)",
        "v3:64:(2, 4, 1)",
    ]
    assert v3_attempts == [
        (64, (128, 2, 1)),
        (128, (256, 2, 1)),
        (64, (2, 4, 1)),
    ]


@pytest.mark.cpu
def test_v3_fallback_cache_isolates_all_specialized_strides(monkeypatch):
    monkeypatch.delenv("MAGI2_DETERMINISTIC", raising=False)
    monkeypatch.setattr(moe, "_FAILED_BF16_V3_SPECS", set())
    cfg = moe.Magi2MultiHeadMoEConfig(
        hidden_size=32,
        num_heads=2,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=16,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(cfg, ep_group=Magi2ParallelGroup(None, 1, 0))

    class _FakeCudaTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda", 0)

        @property
        def is_cuda(self):
            return True

    class _FakeOutOfResourcesError(Exception):
        pass

    x_contig = torch.zeros((64, 2, 16), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor)
    x_strided = torch.zeros((64, 2, 32), dtype=torch.bfloat16)[..., :16].as_subclass(_FakeCudaTensor)
    w13_contig = torch.zeros((8, 32, 16), dtype=torch.bfloat16)
    w13_strided = torch.zeros((8, 16, 32), dtype=torch.bfloat16).transpose(1, 2)
    w_down_contig = torch.nn.Parameter(torch.zeros((8, 16, 16), dtype=torch.bfloat16), requires_grad=False)
    w_down_strided = torch.nn.Parameter(torch.zeros((8, 16, 32), dtype=torch.bfloat16)[..., :16], requires_grad=False)
    probs_contig = torch.ones((2, 64, 2))
    probs_strided = torch.ones((64, 2, 2)).transpose(0, 1)
    idx_contig = torch.zeros((2, 64, 2), dtype=torch.long)
    idx_strided = torch.zeros((64, 2, 2), dtype=torch.long).transpose(0, 1)

    state: dict[str, Any] = {
        "w13": w13_contig,
        "probs": probs_contig,
        "indices": idx_contig,
    }
    monkeypatch.setattr(layer, "W_down", w_down_contig)
    monkeypatch.setattr(layer, "_get_bf16_packed_w13", lambda: state["w13"])
    monkeypatch.setattr(layer, "_route", lambda _x: (state["probs"], state["indices"]))
    monkeypatch.setattr(moe, "global_sort_routes", lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(moe, "HAS_TRITON", True)
    monkeypatch.setattr(
        moe,
        "triton",
        SimpleNamespace(
            runtime=SimpleNamespace(errors=SimpleNamespace(OutOfResources=_FakeOutOfResourcesError)),
            compiler=SimpleNamespace(errors=SimpleNamespace()),
        ),
    )
    monkeypatch.setattr(moe, "_bf16_twopass_v3_supported", lambda *a: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(moe, "_DEFAULT_BF16_FUSED_MOE_FORWARD", moe._bf16_fused_moe_forward)

    calls: list[str] = []
    attempts: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    def _triton_fallback(x, *a, **kw):
        calls.append("triton")
        return x

    def _v3_probe(x, probs, indices, packed_w13, w_down):
        sig = (
            tuple(x.stride()),
            tuple(packed_w13.stride()),
            tuple(w_down.stride()),
            tuple(probs.stride()),
            tuple(indices.stride()),
        )
        attempts.append(sig)
        if sig in {
            (
                tuple(x_contig.stride()),
                tuple(w13_contig.stride()),
                tuple(w_down_contig.stride()),
                tuple(probs_contig.stride()),
                tuple(idx_contig.stride()),
            ),
            (
                tuple(x_strided.stride()),
                tuple(w13_contig.stride()),
                tuple(w_down_contig.stride()),
                tuple(probs_contig.stride()),
                tuple(idx_contig.stride()),
            ),
        }:
            raise _FakeOutOfResourcesError("shared memory")
        calls.append("v3")
        return x

    monkeypatch.setattr(moe, "triton_mh_moe_forward", _triton_fallback)
    monkeypatch.setattr(moe, "_bf16_twopass_v3_forward", _v3_probe)

    layer._local_forward(x_contig)
    layer._local_forward(x_contig)
    assert calls == ["triton", "triton"]
    assert len(attempts) == 1

    layer._local_forward(x_strided)
    layer._local_forward(x_strided)
    assert calls == ["triton", "triton", "triton", "triton"]
    assert len(attempts) == 2

    state["w13"] = w13_strided
    layer._local_forward(x_contig)
    state["w13"] = w13_contig

    monkeypatch.setattr(layer, "W_down", w_down_strided)
    layer._local_forward(x_contig)
    monkeypatch.setattr(layer, "W_down", w_down_contig)

    state["probs"] = probs_strided
    layer._local_forward(x_contig)
    state["probs"] = probs_contig

    state["indices"] = idx_strided
    layer._local_forward(x_contig)
    state["indices"] = idx_contig

    assert calls == ["triton", "triton", "triton", "triton", "v3", "v3", "v3", "v3"]
    assert len(attempts) == 6
    assert len(moe._FAILED_BF16_V3_SPECS) == 2
