# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU tests for the MiniMax-H3 laser Q/K fold exactness gate.

The Q/K fold (``qk_output_scale``) is only exact on the NPU laser flash path:
NPU + ``MINDIE_SD_FA_TYPE=ascend_laser_attention`` resolving to FLASH_ATTN
without ring sequence parallelism. Every other combination must keep the
scale at 1.0 so the backend's own elementwise compensation stays active.
"""

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.layer import Attention, StrategyAttention
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_blocks import (
    MINIMAX_H3_LASER_INPUT_SCALE,
    _minimax_h3_laser_qk_output_scale,
)
from vllm_omni.diffusion.models.minimax_h3.reference_isolation import MiniMaxH3ReferenceIsolation
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def _attention(backend_name: str, *, use_ring: bool = False):
    """Return a typed Attention mock with one resolved backend."""
    backend = Mock()
    backend.get_name.return_value = backend_name
    attention = Mock(spec=Attention)
    attention.use_ring = use_ring
    attention.skip_sequence_parallel = False
    attention._effective_kv_cache_dtype.return_value = None
    attention.effective_attention.return_value = (None, backend, None)
    return attention


@pytest.fixture
def npu_env(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")


def test_scale_enabled_only_on_npu_laser_flash_attn(npu_env):
    scale = _minimax_h3_laser_qk_output_scale(_attention("FLASH_ATTN"))
    assert scale == pytest.approx(1.0 / MINIMAX_H3_LASER_INPUT_SCALE)


def test_scale_disabled_off_npu(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "ascend_laser_attention")
    assert _minimax_h3_laser_qk_output_scale(_attention("FLASH_ATTN")) == 1.0


def test_scale_disabled_without_laser_env(npu_env, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("MINDIE_SD_FA_TYPE", "prompt_flash_attn")
    assert _minimax_h3_laser_qk_output_scale(_attention("FLASH_ATTN")) == 1.0


def test_scale_disabled_for_non_flash_backend(npu_env):
    assert _minimax_h3_laser_qk_output_scale(_attention("VDNH3_ATTN")) == 1.0


def test_scale_disabled_for_kv_cache_quantization(npu_env):
    attention = _attention("FLASH_ATTN")
    attention._effective_kv_cache_dtype.return_value = "fp8"
    assert _minimax_h3_laser_qk_output_scale(attention) == 1.0


def test_scale_disabled_for_strategy_attention(npu_env):
    strategy = object.__new__(StrategyAttention)
    assert _minimax_h3_laser_qk_output_scale(strategy) == 1.0


def test_scale_disabled_for_active_ring(npu_env):
    assert _minimax_h3_laser_qk_output_scale(_attention("FLASH_ATTN", use_ring=True)) == 1.0


def test_dense_metadata_preserves_laser_qk_prescaled():
    isolation = MiniMaxH3ReferenceIsolation(
        torch.tensor([0]),
        sequence_rows=8,
        used_rows=8,
        condition_timestep=0.5,
        device=torch.device("cpu"),
    )
    metadata = AttentionMetadata(
        extra={
            "laser_input_scale": MINIMAX_H3_LASER_INPUT_SCALE,
            "laser_qk_prescaled": True,
            "vsa_h3_tile_size": (128, 128),
        }
    )
    q = torch.zeros(1, 8, 2, 64)
    dense = isolation._dense_metadata(metadata, q, 8)
    assert dense.extra["laser_input_scale"] == MINIMAX_H3_LASER_INPUT_SCALE
    assert dense.extra["laser_qk_prescaled"] is True
    assert dense.extra["valid_kv_length"] == 8
    assert dense.extra["npu_attn_varlen"] is True
    # Only the dense-path allowlist propagates; layer extras must not leak.
    assert "vsa_h3_tile_size" not in dense.extra
