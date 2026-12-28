# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.models.sensenova_u1 import pipeline_sensenova_u1 as pipeline_module
from vllm_omni.diffusion.models.sensenova_u1.pipeline_sensenova_u1 import (
    NEOVisionEmbeddings,
    NEOVisionModel,
    SenseNovaU1Pipeline,
)
from vllm_omni.transformers_utils.configs.sensenova_u1 import SenseNovaU1VisionConfig

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _vision_config():
    return SenseNovaU1VisionConfig(
        hidden_size=16,
        llm_hidden_size=16,
        downsample_ratio=0.5,
        patch_size=2,
        num_channels=3,
        max_position_embeddings_vision=32,
        rope_theta_vision=10000.0,
    )


def _record_rope_cos_dtypes(monkeypatch):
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
    assert recorded == [torch.float32, torch.float32]


def test_rope_dtype_follows_each_call_not_module_state(monkeypatch):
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
    ("is_npu", "use_guidance", "expected"),
    [
        (True, True, torch.bfloat16),
        (True, False, None),
        (False, True, None),
        (False, False, None),
    ],
)
def test_adaptive_rope_dtype_is_gated_to_npu(monkeypatch, is_npu, use_guidance, expected):
    monkeypatch.setattr(pipeline_module.current_omni_platform, "is_npu", lambda: is_npu)

    assert pipeline_module._adaptive_vision_rope_dtype(use_guidance) == expected


class _ReachedDenoisingError(Exception):
    pass


@pytest.mark.parametrize(
    ("is_it2i", "cfg_scale", "img_cfg_scale", "expected"),
    [
        (True, 2.0, 1.0, torch.bfloat16),
        (True, 1.0, 1.0, None),
        (True, 1.0, 2.0, torch.bfloat16),
        (False, 2.0, 1.0, torch.bfloat16),
        (False, 1.0, 1.0, None),
        (False, 1.0, 2.0, None),
    ],
)
def test_denoising_loop_selects_rope_dtype_from_cfg_steps(monkeypatch, is_it2i, cfg_scale, img_cfg_scale, expected):
    monkeypatch.setattr(pipeline_module.current_omni_platform, "is_npu", lambda: True)
    monkeypatch.setattr(pipeline_module, "_patchify", lambda *args, **kwargs: torch.zeros(4, 1))
    seen = []

    def extract_feature(pixel_values, gen_model=False, grid_hw=None, grid=None, rope_dtype=None):
        seen.append(rope_dtype)
        raise _ReachedDenoisingError

    pipeline = SimpleNamespace(
        merge_size=1,
        patch_size=1,
        model_cfg=SimpleNamespace(add_noise_scale_embedding=False),
        _extract_feature=extract_feature,
    )
    params = SimpleNamespace(
        cfg_interval=(0.2, 0.8),
        cfg_scale=cfg_scale,
        img_cfg_scale=img_cfg_scale,
        batch_size=1,
        num_steps=2,
    )
    schedule = SimpleNamespace(
        timesteps=torch.tensor([1.0, 0.5, 0.0]),
        grid_hw=torch.tensor([[2, 2]]),
        image_prediction=None,
        grid_h=2,
        grid_w=2,
    )

    with pytest.raises(_ReachedDenoisingError):
        SenseNovaU1Pipeline._run_denoising_loop(pipeline, schedule, None, params, is_it2i=is_it2i)

    assert seen == [expected]


@pytest.mark.parametrize(
    ("cfg_scale", "img_cfg_scale", "expected"),
    [(2.0, 1.0, torch.bfloat16), (1.0, 1.0, None), (1.0, 2.0, torch.bfloat16)],
)
def test_it2i_condition_encoders_select_rope_dtype_from_needs_cfg(monkeypatch, cfg_scale, img_cfg_scale, expected):
    monkeypatch.setattr(pipeline_module.current_omni_platform, "is_npu", lambda: True)
    seen = []

    def build_it2i_inputs(query, pixel_values=None, grid_hw=None, rope_dtype=None):
        seen.append((rope_dtype, pixel_values is not None))
        return torch.zeros(1), torch.zeros(1), None

    def stop(*args, **kwargs):
        raise _ReachedDenoisingError

    pipeline = SimpleNamespace(
        downsample_ratio=1,
        device="cpu",
        _init_noise_and_schedule=lambda p: SimpleNamespace(token_h=1, token_w=1),
        _prepare_input_images=lambda images: (torch.zeros(1), torch.tensor([[2, 2]])),
        _build_it2i_query=lambda prompt, images_info, think_mode: "query",
        _build_it2i_inputs=build_it2i_inputs,
        _it2i_prefix_forward=stop,
    )
    params = SimpleNamespace(prompt="edit", think_mode=False, cfg_scale=cfg_scale, img_cfg_scale=img_cfg_scale)

    with pytest.raises(_ReachedDenoisingError):
        SenseNovaU1Pipeline._forward_it2i(pipeline, params, [object()])

    image_conditioned = [dtype for dtype, has_images in seen if has_images]
    assert image_conditioned
    assert set(image_conditioned) == {expected}
