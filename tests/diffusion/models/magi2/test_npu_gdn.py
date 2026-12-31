# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Qwen3.5 solve dispatch without loading a MAGI-2 checkpoint."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.npu import gdn

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_cpu_solve_is_unchanged():
    a = torch.eye(64).expand(1, 2, 3, 64, 64)
    b = torch.randn(1, 2, 3, 64, 128)
    with torch.inference_mode(), gdn.GdnSolveMode():
        result = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    torch.testing.assert_close(result, b, rtol=0, atol=0)


@hardware_test(res={"npu": "A3"}, num_cards=1)
@torch.inference_mode()
def test_unit_lower_solve_matches_reference(monkeypatch):
    pytest.importorskip("vllm_ascend.ops.triton.fla.solve_tril")
    generator = torch.Generator().manual_seed(42)
    # Include correlated keys and non-zero entries above and on the diagonal.
    keys = torch.randn(1, 4, 3, 64, 128, generator=generator)
    keys[:, 0] = 1
    keys = torch.nn.functional.normalize(keys, dim=-1)
    a = (0.95 * (keys @ keys.transpose(-1, -2))).to("npu")
    b = torch.randn(1, 4, 3, 64, 128, generator=generator).to("npu")
    expected = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    calls = []
    solve = gdn._solve

    def tracked(matrix, rhs):
        calls.append(matrix.shape)
        return solve(matrix, rhs)

    monkeypatch.setattr(gdn, "_solve", tracked)
    with gdn.GdnSolveMode():
        result = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
        torch.linalg.solve_triangular(a, b, upper=True, unitriangular=True)
        torch.linalg.solve_triangular(a[..., :32, :32], b[..., :32, :], upper=False, unitriangular=True)
    torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    assert calls == [a.shape]
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
