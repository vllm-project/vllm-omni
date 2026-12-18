# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""PImageOSSTextConnector matches the Diffusers reference math and checkpoint layout."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.diffusion.models.p_image_oss.text_connector import PImageOSSTextConnector

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_INDICES = (13, 19, 25, 31, 36)
_TEXT_HIDDEN = 8
_OUT = 6
_TOKENS = 4

# text_connector/diffusion_pytorch_model.safetensors of PrunaAI/P-Image-OSS at
# revision e6030847: every tensor is float32.
_CHECKPOINT = {
    "input_mean": (12800,),
    "input_std": (12800,),
    "output_mean": (5120,),
    "output_std": (5120,),
    "proj.weight": (5120, 12800),
    "sink_embedding": (5120,),
}


def _reference(hidden_states: list[torch.Tensor], p: dict[str, torch.Tensor]) -> torch.Tensor:
    """Diffusers 40992e40 PImageOSSTextConnector.forward, with a batch of one."""
    x = torch.cat([h[None] for h in hidden_states], dim=-1).to(torch.float32)
    x = (x - p["input_mean"]) / p["input_std"]
    x = (x @ p["proj.weight"].T) * p["output_std"] + p["output_mean"]
    sink = p["sink_embedding"].expand(1, 1, -1)
    return torch.cat([sink, x[:, 1:]], dim=1)[0]


def _randomized_connector() -> PImageOSSTextConnector:
    connector = PImageOSSTextConnector(_INDICES, text_hidden_size=_TEXT_HIDDEN, out_channels=_OUT)
    generator = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, param in connector.named_parameters():
            param.copy_(torch.randn(param.shape, generator=generator))
        connector.input_std.abs_().add_(0.5)
    return connector


def _hidden_states(dtype: torch.dtype) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(1)
    return [torch.randn(_TOKENS, _TEXT_HIDDEN, generator=generator).to(dtype) for _ in _INDICES]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_matches_reference_math(dtype):
    connector = _randomized_connector()
    hidden_states = _hidden_states(dtype)
    params = {name: p.detach() for name, p in connector.named_parameters()}

    out = connector(hidden_states)

    assert out.dtype == torch.float32
    assert out.shape == (_TOKENS, _OUT)
    torch.testing.assert_close(out, _reference(hidden_states, params), rtol=1e-6, atol=1e-6)


def test_first_row_is_the_sink_embedding():
    connector = _randomized_connector()

    out = connector(_hidden_states(torch.float32))

    torch.testing.assert_close(out[0], connector.sink_embedding.detach(), rtol=0, atol=0)


def test_parameters_match_checkpoint_and_stay_float32_under_bf16_default():
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device("meta"):
            connector = PImageOSSTextConnector()
    finally:
        torch.set_default_dtype(default)

    params = {name: p for name, p in connector.named_parameters()}
    assert {name: tuple(p.shape) for name, p in params.items()} == _CHECKPOINT
    assert all(p.dtype == torch.float32 for p in params.values())


def test_rejects_wrong_number_of_hidden_states():
    connector = _randomized_connector()

    with pytest.raises(ValueError, match="expected 5 hidden states"):
        connector(_hidden_states(torch.float32)[:4])
