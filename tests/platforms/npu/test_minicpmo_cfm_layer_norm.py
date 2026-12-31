# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o Code2Wav FP32 residual LayerNorm on Ascend 950."""

from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test

pytestmark = [pytest.mark.core_model, pytest.mark.omni]


@pytest.mark.cpu
@pytest.mark.parametrize(
    ("batch", "frames", "explicit_tile", "a5", "expected_tile", "expect_a5_check"),
    [
        (8, 201, None, True, 16, True),
        (8, 201, None, False, 32, True),
        (2, 80, None, True, 4, False),
        (2, 80, 32, True, 16, True),
        (2, 80, 32, False, 32, True),
    ],
)
def test_fused_residual_layer_norm_tile_cap(
    monkeypatch, batch, frames, explicit_tile, a5, expected_tile, expect_a5_check
):
    from vllm_omni.platforms.npu.models import minicpmo_cfm_layer_norm as cfm_ln

    if not hasattr(cfm_ln.triton, "next_power_of_2"):
        monkeypatch.setattr(cfm_ln.triton, "next_power_of_2", lambda n: 1 << (n - 1).bit_length(), raising=False)

    launched_grid: tuple[int, ...] | None = None
    launched_kwargs: dict[str, object] = {}

    class _FakeKernel:
        def __getitem__(self, grid):
            nonlocal launched_grid
            launched_grid = grid

            def _launch(*args, **kwargs):
                launched_kwargs.update(kwargs)

            return _launch

    is_a5_mock = Mock(return_value=a5)
    monkeypatch.setattr(cfm_ln, "is_a5", is_a5_mock)
    monkeypatch.setattr(cfm_ln, "_gated_residual_layer_norm_kernel", _FakeKernel())

    x = torch.empty(batch, frames, 512, dtype=torch.float32)
    y = torch.empty_like(x)
    weight = torch.empty(512, dtype=torch.float32)
    bias = torch.empty(512, dtype=torch.float32)

    residual, output = cfm_ln.fused_residual_layer_norm(x, y, weight, bias, 1e-5, tile=explicit_tile)

    assert residual.shape == x.shape
    assert output.shape == x.shape
    assert launched_grid == ((batch * frames + expected_tile - 1) // expected_tile,)
    assert launched_kwargs["tile_rows"] == expected_tile
    if expect_a5_check:
        is_a5_mock.assert_called_once_with(x.device)
    else:
        is_a5_mock.assert_not_called()


@hardware_test(res={"npu": "A5"}, num_cards=1)
@pytest.mark.parametrize("gated", [False, True])
@torch.inference_mode()
def test_large_cfm_residual_layer_norm(gated):
    pytest.importorskip("torch_npu")
    pytest.importorskip("vllm_ascend")
    if not torch.npu.is_available():
        pytest.skip("requires an Ascend NPU")
    from vllm_omni.platforms.npu.models.minicpmo_cfm_layer_norm import fused_residual_layer_norm

    generator = torch.Generator().manual_seed(0)
    x, branch = torch.randn(2, 8, 201, 512, generator=generator, dtype=torch.float32).unbind()
    weight, bias, gate = torch.randn(3, 512, generator=generator, dtype=torch.float32).unbind()
    expected = x + (branch * gate if gated else branch)
    normalized = F.layer_norm(expected, (512,), weight, bias, 1e-5)

    x_npu, branch_npu = x.to("npu"), branch.to("npu")
    weight_npu, bias_npu = weight.to("npu"), bias.to("npu")
    gate_npu = gate.to("npu") if gated else None

    # Eager execution compiles the Triton kernel before NPUGraph capture and checks parity.
    residual, output = fused_residual_layer_norm(x_npu, branch_npu, weight_npu, bias_npu, 1e-5, gate=gate_npu)
    torch.testing.assert_close(residual.cpu(), expected, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(output.cpu(), normalized, atol=2e-5, rtol=2e-5)

    # Verify NPUGraph capture and replay with fresh inputs.
    graph_residual = torch.empty_like(x_npu)
    graph_output = torch.empty_like(x_npu)
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        captured_residual, captured_output = fused_residual_layer_norm(
            x_npu, branch_npu, weight_npu, bias_npu, 1e-5, gate=gate_npu
        )
        graph_residual.copy_(captured_residual)
        graph_output.copy_(captured_output)

    x2, branch2 = torch.randn(2, 8, 201, 512, generator=generator, dtype=torch.float32).unbind()
    x_npu.copy_(x2)
    branch_npu.copy_(branch2)
    expected2 = x2 + (branch2 * gate if gated else branch2)
    normalized2 = F.layer_norm(expected2, (512,), weight, bias, 1e-5)
    graph.replay()
    torch.npu.synchronize()
    torch.testing.assert_close(graph_residual.cpu(), expected2, atol=2e-5, rtol=2e-5)
    torch.testing.assert_close(graph_output.cpu(), normalized2, atol=2e-5, rtol=2e-5)
