# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""VDN-H3 operator and linear-branch tests.

Every case compares against the eager CPU reference in ``vdnh3.py`` (or an
fp64 solve oracle for the inverse), so a passing run means the NPU paths are
numerically equivalent, not merely runnable.
"""

from __future__ import annotations

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.minimax_h3 import vdnh3
from vllm_omni.diffusion.models.minimax_h3.npu import vdn_npu

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.fixture(scope="module")
def npu_device():
    pytest.importorskip("torch_npu")
    from vllm_omni.platforms import current_omni_platform

    if not current_omni_platform.is_npu():
        pytest.skip("requires an NPU")
    return current_omni_platform.get_torch_device()


def _spd_batch(frames: int, heads: int, tokens: int, dim: int, *, spread: float = 0.05):
    """A = K^T diag(beta) K with L2-normalized k, as ``_features`` produces."""
    torch.manual_seed(0)
    shared = torch.nn.functional.normalize(torch.randn(frames, heads, 1, dim), dim=-1)
    k = torch.nn.functional.normalize(
        torch.nn.functional.silu(shared + spread * torch.randn(frames, heads, tokens, dim)), dim=-1
    )
    beta = torch.sigmoid(torch.randn(frames, heads, tokens))
    a = (k * beta.unsqueeze(-1)).transpose(-1, -2) @ k
    return 0.5 * (a + a.transpose(-1, -2)), k, beta


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize(("frames", "heads"), [(1, 1), (4, 2)])
def test_delta_factors_match_fp64_solve(npu_device, frames, heads):
    dim, tokens = 128, 64
    a, _, _ = _spd_batch(frames, heads, tokens, dim)
    torch.manual_seed(1)
    b = torch.randn(frames, heads, dim, dim)
    alpha = torch.rand(frames, heads, dim) * 0.5 + 0.5

    transition, injection = vdnh3._delta_factors(a.to(npu_device), b.to(npu_device), alpha.to(npu_device))
    inverse = torch.linalg.inv(a.double() + torch.eye(dim).double())
    expected_transition = alpha.double().unsqueeze(-1) * inverse
    expected_injection = b.double() @ inverse
    torch.testing.assert_close(transition.cpu().double(), expected_transition, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(injection.cpu().double(), expected_injection, rtol=1e-4, atol=1e-5)
    assert torch.isfinite(transition).all() and torch.isfinite(injection).all()


@hardware_test(res={"npu": "A3"}, num_cards=1)
@pytest.mark.parametrize("tokens", [512, 1008])
def test_newton_schulz_residual_on_ill_conditioned_spectrum(npu_device, tokens):
    # A dominant shared direction drives the condition number into the
    # hundreds across both small and production frame token counts.
    dim, frames, heads = 128, 2, 2
    a, _, _ = _spd_batch(frames, heads, tokens, dim, spread=0.02)
    m = a.to(npu_device) + torch.eye(dim, device=npu_device)
    inverse = vdn_npu.newton_schulz_inverse(m)
    residual = (m @ inverse - torch.eye(dim, device=npu_device)).abs().amax(dim=(-1, -2))
    normalizer = m.abs().sum(-1).amax(-1) * inverse.abs().sum(-1).amax(-1)
    assert (residual / normalizer).max().item() < 1e-6
    assert residual.max().item() < 1e-3  # fp32 floor for this conditioning
    torch.testing.assert_close(inverse.cpu().double(), torch.linalg.inv(m.cpu().double()), rtol=1e-4, atol=1e-5)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_newton_schulz_handles_zero_and_reports_non_finite(npu_device):
    eye = torch.eye(8, device=npu_device)
    inverse = vdn_npu.newton_schulz_inverse(eye.expand(3, 2, 8, 8))
    torch.testing.assert_close(inverse, torch.eye(8, device=npu_device).expand(3, 2, 8, 8))
    # Non-finite statistics must propagate, never be silently replaced.
    broken = eye.expand(1, 1, 8, 8).clone()
    broken[0, 0, 0, 0] = float("nan")
    assert not torch.isfinite(vdn_npu.newton_schulz_inverse(broken)).all()


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_vdn_rejects_enabled_hf32_matmul(npu_device):
    previous = torch.npu.matmul.allow_hf32
    torch.npu.matmul.allow_hf32 = True
    try:
        with pytest.raises(RuntimeError, match="allow_hf32=False"):
            vdn_npu.newton_schulz_inverse(torch.eye(4, device=npu_device))
        with pytest.raises(RuntimeError, match="allow_hf32=False"):
            vdnh3._scan_bidirectional(
                torch.zeros(2, 1, 4, 4, device=npu_device),
                torch.zeros(2, 1, 4, 4, device=npu_device),
                torch.zeros(1, 4, 4, device=npu_device),
            )
    finally:
        torch.npu.matmul.allow_hf32 = previous


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_bidirectional_scan_matches_eager(npu_device):
    torch.manual_seed(0)
    transitions = torch.randn(4, 2, 16, 16) * 0.2
    injections = torch.randn(4, 2, 16, 16)
    start = torch.randn(2, 16, 16)

    prefix, suffix = vdnh3._scan_bidirectional(
        transitions.to(npu_device), injections.to(npu_device), start.to(npu_device)
    )
    expected_prefix = vdnh3._scan(transitions, injections, start, reverse=False)
    expected_suffix = vdnh3._scan(transitions, injections, start, reverse=True)
    # The recurrence accumulates in fp32; bound the error by the tensor's
    # global scale instead of a per-element tolerance.
    scale = max(1.0, expected_prefix.abs().max().item(), expected_suffix.abs().max().item())
    torch.testing.assert_close(prefix.cpu(), expected_prefix, rtol=1e-4, atol=1e-5 * scale)
    torch.testing.assert_close(suffix.cpu(), expected_suffix, rtol=1e-4, atol=1e-5 * scale)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_short_conv_matches_cpu(npu_device):
    torch.manual_seed(0)
    conv = vdnh3._ShortConv(channels=6, targets=("k",))
    for parameter in conv.parameters():
        parameter.data.normal_(0, 0.2)
    frames, height, width = 3, 2, 2
    tokens = torch.randn(frames * height * width, 2, 3, dtype=torch.bfloat16)
    expected = conv("k", tokens, (frames, height, width))
    conv.to(npu_device)
    previous = torch.npu.conv.allow_hf32
    torch.npu.conv.allow_hf32 = True
    try:
        got = conv("k", tokens.to(npu_device), (frames, height, width))
        assert not torch.npu.conv.allow_hf32
    finally:
        torch.npu.conv.allow_hf32 = previous
    torch.testing.assert_close(got.cpu(), expected, rtol=1e-5, atol=1e-6)


def _single_rank_tp(monkeypatch):
    from vllm.model_executor import parameter
    from vllm.model_executor.layers import linear

    monkeypatch.setattr(linear, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(linear, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(parameter, "get_tensor_model_parallel_world_size", lambda: 1)
    monkeypatch.setattr(vdnh3, "get_tensor_model_parallel_world_size", lambda: 1)


def _vdn_config(**overrides):
    values = dict(
        chunk=2,
        radius=1,
        anchor_frames="both",
        enable_softmax_gate=True,
        enable_text_state=True,
        bridge="alpha",
        short_conv=("k", "v"),
    )
    values.update(overrides)
    return vdnh3.VDNConfig(**values)


def _fill(module: torch.nn.Module, seed: int = 0) -> None:
    torch.manual_seed(seed)
    with torch.no_grad():
        for parameter in module.parameters():
            parameter.copy_(torch.randn_like(parameter) * 0.2)


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_linear_branch_matches_cpu_reference(npu_device, monkeypatch):
    _single_rank_tp(monkeypatch)
    hidden, heads, head_dim = 16, 2, 8
    config = _vdn_config()
    branch = vdnh3.VDNLinearBranch(hidden, heads, head_dim, config, prefix="test")
    _fill(branch)
    reference = vdnh3.VDNLinearBranch(hidden, heads, head_dim, config, prefix="test")
    reference.load_state_dict({name: value.detach().clone() for name, value in branch.state_dict().items()})
    branch.to(npu_device)

    text_len, num_frames, height, width = 3, 8, 2, 2
    per_frame = height * width
    used = text_len + num_frames * per_frame
    window = vdnh3.VDNLayout(
        used=used,
        text_len=text_len,
        video_start=text_len,
        num_frames=num_frames,
        frame_height=height,
        frame_width=width,
        chunk=config.chunk,
        radius=config.radius,
        anchor_frames=config.anchor_frames,
    )
    torch.manual_seed(7)
    x = torch.randn(used, hidden, dtype=torch.bfloat16)
    q, k, v = (torch.randn(used, heads, head_dim, dtype=torch.bfloat16) for _ in range(3))

    expected = reference(x, q, k, v, window)
    got = branch(x.to(npu_device), q.to(npu_device), k.to(npu_device), v.to(npu_device), window)
    assert expected is not None and got is not None
    assert expected[0] == got[0]
    torch.testing.assert_close(got[1].cpu(), expected[1], rtol=2e-2, atol=2e-2)
    assert torch.isfinite(got[1]).all()


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_hybrid_attention_branch_matches_cpu_reference(npu_device, monkeypatch):
    _single_rank_tp(monkeypatch)
    hidden, heads, head_dim = 16, 2, 8
    config = _vdn_config(enable_softmax_gate=True)
    hybrid = vdnh3.VDNH3HybridAttention(hidden, heads, head_dim, config, quant_config=None, prefix="test")
    _fill(hybrid, seed=3)
    reference = vdnh3.VDNH3HybridAttention(hidden, heads, head_dim, config, quant_config=None, prefix="test")
    reference.load_state_dict({name: value.detach().clone() for name, value in hybrid.state_dict().items()})
    hybrid.to(npu_device)

    text_len, num_frames, height, width = 2, 8, 2, 2
    per_frame = height * width
    used = text_len + num_frames * per_frame
    window = vdnh3.VDNLayout(
        used=used,
        text_len=text_len,
        video_start=text_len,
        num_frames=num_frames,
        frame_height=height,
        frame_width=width,
        chunk=config.chunk,
        radius=config.radius,
        anchor_frames=config.anchor_frames,
    )
    torch.manual_seed(11)
    x = torch.randn(used, hidden, dtype=torch.bfloat16)
    q, k, v = (torch.randn(used, heads, head_dim, dtype=torch.bfloat16) for _ in range(3))
    softmax_out = torch.randn(used, heads, head_dim, dtype=torch.bfloat16)
    base = torch.randn(used, hidden, dtype=torch.bfloat16)

    expected_gate = reference.gate_softmax(softmax_out, x)
    actual_gate = hybrid.gate_softmax(softmax_out.to(npu_device), x.to(npu_device))
    torch.testing.assert_close(actual_gate.cpu(), expected_gate, rtol=2e-2, atol=2e-2)

    expected = reference.add_linear(base.clone(), x, q, k, v, window)
    actual = hybrid.add_linear(
        base.clone().to(npu_device),
        x.to(npu_device),
        q.to(npu_device),
        k.to(npu_device),
        v.to(npu_device),
        window,
    )
    torch.testing.assert_close(actual.cpu(), expected, rtol=2e-2, atol=2e-2)
    assert torch.isfinite(actual).all()
