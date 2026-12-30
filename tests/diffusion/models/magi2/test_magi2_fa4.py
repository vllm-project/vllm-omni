# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check MAGI-2's attention backend selection without requiring a CUDA installation."""

import sys
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.models.magi2 import ear_vae
from vllm_omni.diffusion.models.magi2.layers.cuda import attention_ops as ops

pytestmark = [pytest.mark.diffusion, pytest.mark.cpu, pytest.mark.core_model]


@pytest.mark.parametrize("mode", ["ordinary", "missing", "unsupported", "reference"])
def test_audio_reference_uses_fixed_length_attention(monkeypatch, mode):
    q, k, v = (Mock(is_cuda=True, device=torch.device("cuda:0")) for _ in range(3))
    monkeypatch.setattr(ear_vae.execution_policy, "deterministic", lambda: mode != "ordinary")
    monkeypatch.setattr(ear_vae.current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(
        ear_vae.current_omni_platform,
        "get_device_capability",
        lambda index: Mock(major=7 if mode == "unsupported" else 10),
    )
    flash, sdpa = Mock(), Mock()
    monkeypatch.setitem(sys.modules, "flash_attn", None if mode == "missing" else Mock(flash_attn_func=flash))
    monkeypatch.setattr(ear_vae.F, "scaled_dot_product_attention", sdpa)
    out = ear_vae._audio_attention(q, k, v)
    if mode == "reference":
        flash.assert_called_once_with(*(x.transpose.return_value for x in (q, k, v)))
        for x in (q, k, v):
            x.transpose.assert_called_once_with(1, 2)
        flash.return_value.transpose.assert_called_once_with(1, 2)
        assert out is flash.return_value.transpose.return_value
        sdpa.assert_not_called()
    else:
        sdpa.assert_called_once_with(q, k, v)
        assert out is sdpa.return_value
        flash.assert_not_called()


@pytest.mark.parametrize(
    "deterministic,available,expected",
    [(True, True, 2), (True, False, 4), (False, True, 4), (False, False, 4)],
)
def test_base_reference_uses_released_attention_when_available(monkeypatch, deterministic, available, expected):
    def resolve(requested=None):
        if requested is None:
            return 4
        assert requested == 2 and deterministic
        if not available:
            raise RuntimeError("FlashAttention 2 is unavailable on this device")
        return requested

    monkeypatch.setattr(ops, "resolve_vllm_flash_attn_version", resolve)
    assert ops.base_flash_attn_version(deterministic=deterministic) == expected
