# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Protect the native FIR dispatch for non-finite activations."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.vae_audio_fir_channel_pack import _fir_forward

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


class _CpuStorageWithNpuDispatch(torch.Tensor):
    @property
    def device(self):
        return SimpleNamespace(type="npu")


@pytest.mark.parametrize("sample", [0.0, float("nan"), float("inf"), -float("inf")])
def test_only_finite_activations_use_packing(sample):
    signal = torch.zeros(2, 8, 64)
    signal[0, 1, 30] = sample
    finite = bool(signal.isfinite().all())
    signal = signal.as_subclass(_CpuStorageWithNpuDispatch)
    native = Mock(return_value="native")
    packed = Mock(return_value="packed")
    module = SimpleNamespace(filter=torch.zeros(1, 1, 12), training=False, _h3_fir_original=native)

    result = _fir_forward(module, signal, packed_forward=packed)

    assert result == ("packed" if finite else "native")
    assert packed.call_count == int(finite)
    assert native.call_count == int(not finite)
    assert getattr(module, "_h3_fir_c16_calls", 0) == int(finite)
    assert getattr(module, "_h3_fir_fallback_calls", 0) == int(not finite)
