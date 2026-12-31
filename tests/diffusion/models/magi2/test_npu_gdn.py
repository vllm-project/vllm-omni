# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check Qwen3.5 solve dispatch without loading a MAGI-2 checkpoint."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.magi2.layers.npu import gdn
from vllm_omni.diffusion.models.magi2.text_encoder import FEATURE_LAYER, Magi2TextEncoder

pytestmark = [pytest.mark.diffusion, pytest.mark.core_model]


@pytest.mark.cpu
def test_cpu_solve_is_unchanged() -> None:
    a = torch.eye(64).expand(1, 2, 3, 64, 64)
    b = torch.ones(1, 2, 3, 64, 128)
    with torch.inference_mode(), gdn.GdnSolveMode():
        result = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    torch.testing.assert_close(result, b, rtol=0, atol=0)


@pytest.mark.cpu
@pytest.mark.parametrize("enabled", [False, True])
def test_encoder_scopes_dispatch_to_forward(enabled: bool) -> None:
    encoder = Magi2TextEncoder.__new__(Magi2TextEncoder)
    nn.Module.__init__(encoder)
    encoder.npu_gdn_solve = enabled
    encoder.model = nn.Module()
    encoder.model.weight = nn.Parameter(torch.ones(1))
    layer = nn.Identity()
    encoder.model.language_model = SimpleNamespace(layers={FEATURE_LAYER: layer})
    features = {
        "inputs_embeds": torch.ones(1, 2, 4),
        "position_ids": torch.arange(2).unsqueeze(0),
        "attention_mask": torch.ones(1, 2),
        "prompt_start": 1,
    }
    with patch.object(encoder.model, "forward", side_effect=lambda **inputs: layer(inputs["inputs_embeds"])):
        with patch.object(gdn, "GdnSolveMode", wraps=gdn.GdnSolveMode) as mode:
            encoded = encoder.encode_prepared(features)
    assert mode.called == enabled
    torch.testing.assert_close(encoded, torch.ones(1, 4, dtype=torch.bfloat16))


@hardware_test(res={"npu": "A3"}, num_cards=1)
@torch.inference_mode()
def test_unit_lower_solve_matches_reference() -> None:
    fla = pytest.importorskip("vllm_ascend.ops.triton.fla.solve_tril")
    generator = torch.Generator().manual_seed(42)
    keys = torch.randn(1, 4, 3, 64, 128, generator=generator)
    keys[:, 0] = 1
    keys = torch.nn.functional.normalize(keys, dim=-1)
    a = (0.95 * (keys @ keys.transpose(-1, -2))).to("npu")
    b = torch.randn(1, 4, 3, 64, 128, generator=generator).to("npu")
    expected = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    with patch.object(fla, "solve_tril", wraps=fla.solve_tril) as solve:
        with gdn.GdnSolveMode():
            result = torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
            torch.linalg.solve_triangular(a, b, upper=True, unitriangular=True)
            torch.linalg.solve_triangular(a[..., :32, :32], b[..., :32, :], upper=False, unitriangular=True)
        torch.linalg.solve_triangular(a, b, upper=False, unitriangular=True)
    solve.assert_called_once()
    torch.testing.assert_close(result, expected, atol=1e-5, rtol=1e-5)
