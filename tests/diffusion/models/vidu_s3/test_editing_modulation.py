# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Live Editing modulation must match both paths through the native block."""

import pytest
import torch

from vllm_omni.diffusion.models.vidu_s3 import dense_backbone as native
from vllm_omni.diffusion.models.vidu_s3.kernels.rope import RotaryPhases

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _cpu_attention(num_heads, head_dim, *, role):
    # Vidu passes BSND tensors. PyTorch SDPA expects BNSD.
    def attend(q, k, v):
        output = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return output.transpose(1, 2)

    return attend


@pytest.mark.parametrize("cache_sink", [False, True])
def test_editing_live_modulation_matches_precomputed_and_reused_source(monkeypatch, cache_sink):
    monkeypatch.setattr(native, "build_vidu_attention", _cpu_attention)
    dtype = torch.float32
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        block = native.DenseBlock(64, 1, 128, avatar=False, last=False, quantized=False, dtype=dtype)
        reference, caption, target, source = torch.randn(4, 4, 64).unbind()
        zero, time = torch.randn(2, 1, 64).unbind()
    time.requires_grad_()

    # A zero rotation isolates the modulation and source-cache contracts on CPU.
    def identity_rotation(x, phases, *, norm_weight=None, apply_norm=False, low_precision=False):
        if apply_norm:
            return torch.nn.functional.rms_norm(x, (x.shape[-1],), norm_weight, eps=1e-6)
        return x

    monkeypatch.setattr(native, "apply_rotary", identity_rotation)
    video = RotaryPhases(torch.ones(4, 32), torch.zeros(4, 32), (64,))
    pos = native.EditingPositions(video, video, video, 0)
    prefill = (reference, caption, video, video)
    live = block.prefill_editing_modulated(*prefill, block.x_adamod(zero), block.c_adamod(zero))
    predicted = block.forward_editing_modulated(
        target, source, live[2], [], pos, block.x_adamod(time), block.x_adamod(zero), cache_sink=cache_sink
    )
    predicted[0].square().mean().backward()
    assert time.grad is not None and torch.isfinite(time.grad).all() and time.grad.abs().max() > 0
    assert block.c_adamod.modulate_proj.weight.grad.abs().max() > 0

    with torch.no_grad():
        block.precompute_adaln((zero, time))
        fixed = block.prefill_editing(*prefill)
        torch.testing.assert_close(fixed, live)
        first = block.forward_editing(target, source, 1, fixed[2], [], pos, cache_sink=cache_sink)
        torch.testing.assert_close(first, predicted)
        reused = block.forward_editing(target, None, 1, fixed[2], [], pos, cache_sink=cache_sink, source_kv=first[3])
        assert reused[1] is None and reused[3] is first[3]
        torch.testing.assert_close(reused[0], predicted[0])
        torch.testing.assert_close(reused[2], predicted[2])
