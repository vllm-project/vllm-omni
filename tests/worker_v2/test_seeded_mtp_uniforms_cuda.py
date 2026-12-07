# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The fused noise must retain native values, stream positions and row identity."""

import pytest
import torch

from tests.helpers.mark import hardware_marks

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="CUDA required"),
]


@pytest.mark.parametrize("batch,padding", [(1, 1), (3, 4), (7, 8), (8, 8), (32, 32), (64, 64)])
@pytest.mark.parametrize("seed", [0, 42, (1 << 63) + 77])
def test_exact_seeded_uniforms_across_steps_order_and_padding(batch, padding, seed):
    from vllm_omni.worker_v2.model_states.seeded_mtp_uniforms import SeededMTPUniforms

    device = torch.device("cuda:0")
    native = [torch.Generator(device=device).manual_seed(seed + i) for i in range(batch)]
    fused = [torch.Generator(device=device).manual_seed(seed + i) for i in range(batch)]
    fuser = SeededMTPUniforms()
    for iteration in range(4):
        order = list(range(batch)) if iteration % 2 == 0 else list(reversed(range(batch)))
        expected = torch.full((padding, 15, 2048), 0.5, device=device)
        actual = torch.empty_like(expected)
        for step in range(15):
            for row, identity in enumerate(order):
                expected[row : row + 1, step, :].uniform_(1e-20, 1.0 - 1e-20, generator=native[identity])
        assert fuser.draw(actual, [fused[i] for i in order])
        assert torch.equal(actual, expected)
        for a, b in zip(native, fused, strict=True):
            assert torch.equal(a.get_state(), b.get_state())


def test_unsupported_rng_layout_leaves_native_state_untouched():
    from vllm_omni.worker_v2.model_states.seeded_mtp_uniforms import SeededMTPUniforms

    g = torch.Generator(device="cuda").manual_seed(42)
    saved = g.get_state()
    fuser = SeededMTPUniforms()
    assert not fuser.draw(torch.empty((1, 15, 17), device="cuda"), [g])
    assert not fuser.draw(torch.empty((2, 15, 2048), device="cuda"), [g, g])
    assert not fuser.draw(torch.empty((2, 15, 2048), device="cuda"), [g, None])
    assert torch.equal(saved, g.get_state())


def test_resumed_large_rng_offset_keeps_high_counter_bits():
    from vllm_omni.worker_v2.model_states.seeded_mtp_uniforms import SeededMTPUniforms

    device = torch.device("cuda:0")
    native = torch.Generator(device=device).manual_seed(17)
    fused = torch.Generator(device=device).manual_seed(17)
    for g in (native, fused):
        g.set_offset((1 << 40) + 12)
    expected = torch.empty((1, 15, 2048), device=device, dtype=torch.float32)
    for step in range(15):
        expected[:, step].uniform_(1e-20, 1.0 - 1e-20, generator=native)
    actual = torch.empty_like(expected)
    assert SeededMTPUniforms().draw(actual, [fused])
    assert torch.equal(actual, expected)
    assert torch.equal(native.get_state(), fused.get_state())


def test_same_padded_batch_reuses_seeded_uniform_kernel():
    from vllm_omni.worker_v2.model_states.seeded_mtp_uniforms import _seeded_uniform_kernel

    output = torch.empty((8, 15, 2048), device="cuda", dtype=torch.float32)
    metadata = torch.zeros((8, 2), device="cuda", dtype=torch.int64)
    launch = _seeded_uniform_kernel[(8, 15, 8)]
    compiled = launch(output, metadata, 7, 15, 256)
    for active_rows in (8, 7, 8):
        assert launch(output, metadata, active_rows, 15, 256) is compiled
