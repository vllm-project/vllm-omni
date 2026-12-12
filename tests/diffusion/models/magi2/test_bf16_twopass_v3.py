# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Contracts and CUDA parity tests for the MAGI-2 v3 sorted two-pass BF16 MoE."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from tests.diffusion.models.magi2.test_bf16_moe_wiring import _gpu_device, _moe_inputs, _reference_forward
from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.magi2.layers.cuda import fused_moe_kernels as kernels
from vllm_omni.diffusion.models.magi2.layers.cuda import mh_moe as moe
from vllm_omni.diffusion.models.magi2.parallel import Magi2ParallelGroup

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_v3_route_buffers_cache_reuse_and_invalidation():
    config = moe.Magi2MultiHeadMoEConfig(
        hidden_size=16,
        num_heads=1,
        num_experts=4,
        top_k=2,
        expert_intermediate_size=16,
        params_dtype=torch.bfloat16,
    )
    layer = moe.Magi2MultiHeadMoE(config, ep_group=Magi2ParallelGroup(None, 1, 0))
    first = layer._get_bf16_v3_route_buffers(256, 64, torch.device("cpu"))
    assert layer._get_bf16_v3_route_buffers(256, 64, torch.device("cpu")) is first
    second = layer._get_bf16_v3_route_buffers(257, 64, torch.device("cpu"))
    assert second is not first
    layer._apply(lambda t: t)
    assert layer._bf16_v3_route_buffers is None


@pytest.mark.cpu
def test_v3_supported_guards(monkeypatch):
    monkeypatch.setattr(moe, "HAS_TRITON", True)
    monkeypatch.setattr(moe.tl, "histogram", object(), raising=False)
    monkeypatch.setattr(moe.tl, "sort", object(), raising=False)
    assert moe._bf16_twopass_v3_supported(64, 3, 256, 6)
    assert not moe._bf16_twopass_v3_supported(0, 3, 256, 6)
    assert not moe._bf16_twopass_v3_supported(64, 16, 512, 6)
    assert not moe._bf16_twopass_v3_supported(4096 * 1024, 3, 256, 6)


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
        torch.empty((1, 256), dtype=torch.bfloat16),
        torch.empty((1, 256, 2048), dtype=torch.bfloat16),
        torch.empty((128, 2048), dtype=torch.bfloat16),
        torch.empty((1, 1, 2), dtype=torch.bfloat16),
        torch.empty((128,), dtype=torch.int32),
        torch.empty((1,), dtype=torch.int32),
        torch.tensor([128], dtype=torch.int32),
        torch.empty((2, 256), dtype=torch.bfloat16),
    )
    common = dict(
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
    probs_ref, idx_ref = layer._route(x)
    ref_out = moe.torch_mh_moe_forward(
        x, *moe.global_sort_routes(probs_ref, idx_ref, layer.num_experts), layer.W_gate, layer.W_up, layer.W_down
    )

    out = layer._local_forward(x)
    assert out.shape == x.shape and out.dtype == torch.bfloat16
    assert torch.isfinite(out).all()
    rel_l2 = (out.float() - ref_out.float()).norm() / ref_out.float().norm().clamp_min(1e-6)
    assert rel_l2 < 1e-2
    # Only lightweight routing buffers may be cached on the module; never intermediates.
    assert layer._bf16_v3_route_buffers is not None
    assert not hasattr(layer, "_z_cache") and not hasattr(layer, "_routed_cache")

    # Verify CUDA Graph capture & replay safety with ephemeral z/routed allocations.
    graph = torch.cuda.CUDAGraph()
    static_x = x.clone()
    out_warm = layer._local_forward(static_x)
    with torch.cuda.graph(graph):
        static_out = layer._local_forward(static_x)
    graph.replay()
    torch.testing.assert_close(static_out, out_warm, rtol=0, atol=0)
