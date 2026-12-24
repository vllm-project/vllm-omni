# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import types

import pytest
import torch

from vllm_omni.diffusion.models.sensenova_u1 import pipeline_sensenova_u1 as pipeline_module
from vllm_omni.diffusion.models.sensenova_u1.pipeline_sensenova_u1 import (
    NEOVisionEmbeddings,
    NEOVisionModel,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _vision_config(**overrides):
    config = types.SimpleNamespace(
        hidden_size=16,
        llm_hidden_size=16,
        downsample_ratio=0.5,
        patch_size=2,
        num_channels=3,
        max_position_embeddings_vision=32,
        rope_theta_vision=10000.0,
    )
    config.__dict__.update(overrides)
    return config


def _record_rope_cos_dtypes(monkeypatch):
    """Record the dtype of the cos table handed to the RoPE kernel.

    ``NEOVisionEmbeddings.forward`` casts the cached cos/sin tables to the
    per-call dtype before calling ``_apply_rotary_emb_1d``, so recording the
    argument reports exactly which dtype each request used.
    """
    recorded = []
    real_apply = pipeline_module._apply_rotary_emb_1d

    def spy(x, cos_cached, sin_cached, positions):
        recorded.append(cos_cached.dtype)
        return real_apply(x, cos_cached, sin_cached, positions)

    monkeypatch.setattr(pipeline_module, "_apply_rotary_emb_1d", spy)
    return recorded


def _forward_once(module, **forward_kwargs):
    grid_hw = torch.tensor([[2, 2]], dtype=torch.long)
    pixels = torch.randn(4, 3, 2, 2)
    return module(pixels, grid_hw=grid_hw, **forward_kwargs)


def test_rope_dtype_defaults_to_fp32(monkeypatch):
    recorded = _record_rope_cos_dtypes(monkeypatch)
    embeddings = NEOVisionEmbeddings(_vision_config())

    out = _forward_once(embeddings)

    assert torch.isfinite(out).all()
    # Two calls (x / y halves) per forward, both on the default fp32 path.
    assert recorded == [torch.float32, torch.float32]


def test_rope_dtype_follows_each_call_not_module_state(monkeypatch):
    """Sequential mixed-modality regression.

    An IT2I request with guidance runs the vision chain in bf16; a follow-up
    request on the same instance must not inherit that dtype (fresh worker vs.
    reused worker must behave identically). The dtype travels through the
    request call path, so a call without ``rope_dtype`` is always fp32.
    """
    recorded = _record_rope_cos_dtypes(monkeypatch)
    embeddings = NEOVisionEmbeddings(_vision_config())

    _forward_once(embeddings, rope_dtype=torch.bfloat16)
    _forward_once(embeddings)

    assert recorded[:2] == [torch.bfloat16, torch.bfloat16]
    assert recorded[2:] == [torch.float32, torch.float32]


def test_vision_model_forwards_rope_dtype(monkeypatch):
    recorded = _record_rope_cos_dtypes(monkeypatch)
    model = NEOVisionModel(_vision_config())

    _forward_once(model, rope_dtype=torch.float16)

    assert recorded == [torch.float16, torch.float16]


@pytest.mark.parametrize(
    ("is_npu", "cfg_scale", "expected"),
    [
        (True, 4, torch.bfloat16),
        (True, 1, None),
        (False, 4, None),
        (False, 1, None),
    ],
)
def test_adaptive_rope_dtype_is_gated_to_npu(monkeypatch, is_npu, cfg_scale, expected):
    """The adaptive selection only opts in on NPU.

    ``None`` means the vision RoPE keeps the upstream fp32 path, so CUDA and
    every other platform behave exactly as before this change.
    """
    monkeypatch.setattr(
        pipeline_module,
        "current_omni_platform",
        types.SimpleNamespace(is_npu=lambda: is_npu),
    )

    assert pipeline_module._adaptive_vision_rope_dtype(cfg_scale) == expected
