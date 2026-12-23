# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Portable checks for native routing and the Triton expert route layout."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.musa.fused_moe_kernels import (
    _reference_global_sort_routes,
    global_sort_routes,
)
from vllm_omni.diffusion.models.magi2.layers.native.mh_moe import (
    _reference_topk_probs_and_indices,
    compute_topk_probs_and_indices,
    torch_mh_moe_forward,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]

REPO_ROOT = Path(__file__).resolve().parents[4]

# ``heads, tokens, experts, top_k``.  The released MAGI-2 Preview bank is
# ``(12, S, 256, 6)``; the rest cover padding, non-power-of-two banks and the
# degenerate top_k values.
ROUTING_SHAPES = [
    (12, 1024, 256, 6),
    (12, 1, 256, 6),
    (1, 37, 256, 6),
    (4, 512, 8, 2),
    (3, 100, 12, 5),
    (2, 77, 64, 1),
    (2, 64, 32, 32),
    (5, 129, 1024, 8),
]


def _router_inputs(
    heads: int,
    tokens: int,
    experts: int,
    *,
    device: str,
    with_bias: bool = True,
    seed: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    generator = torch.Generator(device=device).manual_seed(seed)
    logits = torch.randn(heads, tokens, experts, device=device, generator=generator)
    if not with_bias:
        return logits, None
    return logits, torch.randn(heads, experts, device=device, generator=generator) * 0.01


def _check_native_routes(logits, expert_bias, top_k, *, route_norm=True):
    probs, indices = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias, route_norm=route_norm)
    scores = logits.sigmoid()
    selection = scores if expert_bias is None else scores + expert_bias.reshape(logits.shape[0], 1, -1)
    expected_scores = selection.sort(dim=-1, descending=True).values[..., :top_k]
    torch.testing.assert_close(selection.gather(-1, indices), expected_scores, rtol=0, atol=0)
    assert (indices.sort(dim=-1).values.diff(dim=-1) > 0).all()
    expected = scores.gather(-1, indices)
    if route_norm:
        expected = expected / expected.sum(dim=-1, keepdim=True)
    torch.testing.assert_close(probs, expected, rtol=1e-6, atol=1e-6)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(("heads", "tokens", "experts", "top_k"), ROUTING_SHAPES)
@pytest.mark.parametrize("route_norm", [True, False])
def test_native_routing_matches_sorted_scores(
    heads: int, tokens: int, experts: int, top_k: int, route_norm: bool
) -> None:
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=DEVICE_TYPE)
    _check_native_routes(logits, expert_bias, top_k, route_norm=route_norm)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
def test_native_routing_without_bias() -> None:
    logits, _ = _router_inputs(12, 512, 256, device=DEVICE_TYPE, with_bias=False)
    _check_native_routes(logits, None, 6)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("bias_shape", [(4, 1), (4,), (4, 1, 1)])
def test_broadcast_expert_bias_matches_reference(bias_shape: tuple[int, ...]) -> None:
    logits, _ = _router_inputs(4, 128, 64, device=DEVICE_TYPE, with_bias=False)
    bias = torch.arange(4, device=DEVICE_TYPE, dtype=logits.dtype).reshape(bias_shape)
    _check_native_routes(logits, bias, 5)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("bias_dtype", [torch.bfloat16, torch.float16])
def test_narrow_dtype_expert_bias_matches_reference(bias_dtype: torch.dtype) -> None:
    logits, expert_bias = _router_inputs(4, 128, 64, device=DEVICE_TYPE)
    assert expert_bias is not None
    _check_native_routes(logits, expert_bias.to(bias_dtype), 5)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325", "xpu": "B60"}, num_cards=1)
def test_selection_bias_does_not_reach_the_route_weight() -> None:
    """A bias large enough to reorder selection must not change the weights."""

    logits, _ = _router_inputs(4, 256, 64, device=DEVICE_TYPE, with_bias=False)
    expert_bias = torch.zeros(4, 64, device=DEVICE_TYPE)
    expert_bias[:, ::2] = 5.0
    probs, indices = compute_topk_probs_and_indices(logits, 4, expert_bias=expert_bias, route_norm=False)

    # Every selected expert comes from the boosted half, and the returned weight
    # is the unbiased sigmoid score.
    assert (indices % 2 == 0).all()
    expected = torch.sigmoid(logits).gather(-1, indices)
    torch.testing.assert_close(probs, expected, rtol=1e-6, atol=1e-6)


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize(("heads", "tokens", "experts", "top_k"), ROUTING_SHAPES)
def test_global_sort_routes_is_bit_identical_to_reference(heads: int, tokens: int, experts: int, top_k: int) -> None:
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=DEVICE_TYPE)
    probs, indices = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    expected = _reference_global_sort_routes(probs, indices, experts)
    actual = global_sort_routes(probs, indices, experts)
    for reference_tensor, candidate, name in zip(expected, actual, ("gather_ids", "probs", "offsets"), strict=True):
        assert candidate.dtype == reference_tensor.dtype, name
        assert torch.equal(candidate, reference_tensor), name


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325", "xpu": "B60"}, num_cards=1)
def test_global_sort_routes_layout_invariants() -> None:
    heads, tokens, experts, top_k = 6, 333, 64, 3
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=DEVICE_TYPE)
    probs, indices = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    gather_ids, sorted_probs, offsets = global_sort_routes(probs, indices, experts)

    assert offsets.numel() == heads * experts + 1
    assert int(offsets[0]) == 0
    assert int(offsets[-1]) == heads * tokens * top_k
    assert (offsets.diff() >= 0).all()
    assert gather_ids.numel() == sorted_probs.numel() == heads * tokens * top_k
    assert int(gather_ids.min()) >= 0 and int(gather_ids.max()) < tokens

    # Each flat expert bucket holds exactly the tokens that routed to it, in
    # ascending token order -- the stability the expert kernel's tiling relies on.
    for flat_expert in range(0, heads * experts, 17):
        head, expert = divmod(flat_expert, experts)
        begin, end = int(offsets[flat_expert]), int(offsets[flat_expert + 1])
        bucket = gather_ids[begin:end].long()
        assert torch.equal(bucket, bucket.sort().values)
        expected_tokens = (indices[head] == expert).any(dim=-1).nonzero().flatten()
        assert torch.equal(bucket, expected_tokens.to(bucket.dtype))


@hardware_test(res={"cuda": ["B200", "L4"], "rocm": "MI325"}, num_cards=1)
def test_routes_drive_the_expert_kernel_identically() -> None:
    """The two route builders must produce interchangeable expert inputs."""

    heads, tokens, experts, top_k, head_dim, expert_dim = 3, 64, 16, 4, 32, 48
    device = DEVICE_TYPE
    generator = torch.Generator(device=device).manual_seed(7)
    logits, expert_bias = _router_inputs(heads, tokens, experts, device=device, seed=7)
    hidden = torch.randn(tokens, heads, head_dim, device=device, generator=generator)
    flat_experts = heads * experts
    w_gate = torch.randn(flat_experts, head_dim, expert_dim, device=device, generator=generator) * 0.05
    w_up = torch.randn(flat_experts, head_dim, expert_dim, device=device, generator=generator) * 0.05
    w_down = torch.randn(flat_experts, expert_dim, head_dim, device=device, generator=generator) * 0.05

    outputs = []
    for builder, layout in (
        (_reference_topk_probs_and_indices, _reference_global_sort_routes),
        (compute_topk_probs_and_indices, global_sort_routes),
    ):
        probs, indices = builder(logits, top_k, expert_bias=expert_bias)
        gather_ids, sorted_probs, offsets = layout(probs, indices, experts)
        outputs.append(torch_mh_moe_forward(hidden, gather_ids, sorted_probs, offsets, w_gate, w_up, w_down))
    torch.testing.assert_close(outputs[1], outputs[0], rtol=1e-5, atol=1e-5)


@pytest.mark.cpu
@pytest.mark.parametrize(("heads", "tokens", "experts", "top_k"), [(3, 40, 32, 4), (2, 16, 12, 3)])
def test_cpu_routing_falls_back_to_the_reference(heads: int, tokens: int, experts: int, top_k: int) -> None:
    logits, expert_bias = _router_inputs(heads, tokens, experts, device="cpu")
    reference = _reference_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    fallback = compute_topk_probs_and_indices(logits, top_k, expert_bias=expert_bias)
    assert torch.equal(fallback[0], reference[0])
    assert torch.equal(fallback[1], reference[1])

    expected = _reference_global_sort_routes(*reference, experts)
    actual = global_sort_routes(*reference, experts)
    for reference_tensor, candidate in zip(expected, actual, strict=True):
        assert torch.equal(candidate, reference_tensor)


@pytest.mark.cpu
def test_routing_rejects_malformed_inputs() -> None:
    logits = torch.randn(2, 8, 16)
    with pytest.raises(ValueError, match="heads,tokens,experts"):
        compute_topk_probs_and_indices(logits[0], 4)
    with pytest.raises(ValueError, match="top_k"):
        compute_topk_probs_and_indices(logits, 17)
    with pytest.raises(ValueError, match="top_k"):
        compute_topk_probs_and_indices(logits, 0)
    with pytest.raises(ValueError, match="unsupported routing score function"):
        compute_topk_probs_and_indices(logits, 4, score_func="argmax")  # type: ignore[arg-type]
    probs, indices = compute_topk_probs_and_indices(logits, 4)
    with pytest.raises(ValueError, match=r"\[H,S,K\] shape"):
        global_sort_routes(probs, indices[..., :2], 16)


# vLLM swaps ``triton``/``triton.language`` for stubs whose attributes are
# ``None`` as soon as it finds no active Triton driver, which is what any
# GPU-less worker sees -- the CPU/Gloo DLO tests, or a Ray actor before its
# CUDA context exists.  An unguarded module-level ``tl.constexpr(...)`` then
# raises ``TypeError: 'NoneType' object is not callable`` while ``mh_moe`` is
# still loading, and the caller only sees the child process exit.  Every such
# constant is behind ``HAS_TRITON``; this keeps the next one from slipping in.
# Import in a fresh interpreter with the stubs already in place: doing it
# in-process would pass no matter what, because Triton is loaded for real by
# then.
_STUBBED_TRITON_IMPORT = """
import importlib
import sys

import vllm.triton_utils as triton_utils
from vllm.triton_utils.importing import TritonLanguagePlaceholder, TritonPlaceholder

triton_utils.HAS_TRITON = False
triton_utils.triton = TritonPlaceholder()
triton_utils.tl = TritonLanguagePlaceholder()

for module_name in sys.argv[1:]:
    importlib.import_module(module_name)

import vllm_omni.diffusion.models.magi2.layers.cuda.mh_moe  # noqa: F401

kernels = importlib.import_module("vllm_omni.diffusion.models.magi2.layers.musa.fused_moe_kernels")
native = importlib.import_module("vllm_omni.diffusion.models.magi2.layers.native.mh_moe")
musa = importlib.import_module("vllm_omni.diffusion.models.magi2.layers.musa.mh_moe")
assert kernels.torch_mh_moe_forward is native.torch_mh_moe_forward
assert musa.triton_mh_moe_forward is kernels.triton_mh_moe_forward
"""


@pytest.mark.cpu
@pytest.mark.parametrize("import_order", ["kernel-first", "layers-first"])
def test_module_imports_without_an_active_triton_driver(import_order: str) -> None:
    """Both entry orders must load with placeholders and share native/MUSA owners."""

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ""
    env["HIP_VISIBLE_DEVICES"] = ""
    layers = "vllm_omni.diffusion.models.magi2.layers"
    kernel = layers + ".musa.fused_moe_kernels"
    modules = (kernel, layers) if import_order == "kernel-first" else (layers, kernel)
    result = subprocess.run(
        [sys.executable, "-c", _STUBBED_TRITON_IMPORT, *modules],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    assert result.returncode == 0, result.stderr
