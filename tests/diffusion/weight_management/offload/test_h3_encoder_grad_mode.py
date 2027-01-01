# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native H3 encoder entry points retain runtime tensor version semantics."""

import pytest
import torch
from torch import nn

from tests.diffusion.weight_management.offload import test_ring_rank_local as ring_cases
from vllm_omni.diffusion.models.minimax_h3.encoder import MiniMaxH3Qwen3VLEncoder

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
fixed_case = ring_cases.fixed_case
ring_case = ring_cases.ring_case


def encoder(unified):
    """Build the existing native encoder metadata fixture without checkpoint math."""
    model = MiniMaxH3Qwen3VLEncoder.__new__(MiniMaxH3Qwen3VLEncoder)
    nn.Module.__init__(model)
    model.text_model = nn.Embedding(4, 2)
    model.device_target = torch.device("cpu")
    model._unified_weights = unified
    return model


@pytest.mark.parametrize("entry", ["forward", "encode_ids"])
def test_unified_encoder_preserves_actual_ring_grad_mode(ring_case, monkeypatch, entry):
    """Both native entry points keep managed ring calls and outputs versioned."""
    case = ring_case
    model = encoder(True)
    modes = []
    original = case.runtime.enter_unit

    def enter(*args, **kwargs):
        """Record the mode at an actual production ring hook boundary."""
        modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        return original(*args, **kwargs)

    def encode(ids, **kwargs):
        """Run a real managed block in place of checkpoint-dependent encoder math."""
        return case.model.dit.blocks[0](torch.ones(1, 3))

    monkeypatch.setattr(case.runtime, "enter_unit", enter)
    monkeypatch.setattr(model, "_encode", encode)
    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    with case.runtime.execution(), case.runtime.grad_mode():
        assert not torch.is_inference_mode_enabled()
        output = getattr(model, entry)(torch.tensor([1, 2]))
        assert modes == [(False, False)]
        assert not output.is_inference()
        assert output._version >= 0
    assert torch.backends.cuda.cudnn_sdp_enabled() is cudnn


@pytest.mark.parametrize("entry", ["forward", "encode_ids"])
@pytest.mark.parametrize("unified", [False, True])
def test_encoder_preserves_unified_module_and_legacy_inference(monkeypatch, entry, unified):
    """Module callers retain inference mode and legacy callers still enter it."""
    model = encoder(unified)
    modes = []

    def encode(ids, **kwargs):
        """Observe the real entry-point mode without loading a checkpoint."""
        modes.append((torch.is_grad_enabled(), torch.is_inference_mode_enabled()))
        assert torch.backends.cuda.cudnn_sdp_enabled() is model.cudnn_sdp
        return torch.ones(2, 2)

    monkeypatch.setattr(model, "_encode", encode)
    cudnn = torch.backends.cuda.cudnn_sdp_enabled()
    context = torch.inference_mode() if unified else torch.no_grad()
    with context:
        output = getattr(model, entry)(torch.tensor([1, 2]))
        assert modes == [(False, True)]
        assert output.is_inference()
        with pytest.raises(RuntimeError, match="Inference tensors do not track version counter"):
            _ = output._version
    assert torch.backends.cuda.cudnn_sdp_enabled() is cudnn
