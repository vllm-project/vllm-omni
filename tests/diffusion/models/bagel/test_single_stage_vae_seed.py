# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-stage BAGEL img2img must seed before it samples the source-image VAE.

``forward_cache_update_vae`` samples the posterior of the source image from
the global RNG while the context is built. The pipeline used to seed only
before the DiT noise, so that draw followed whatever state the previous
request left (https://github.com/vllm-project/vllm-omni/issues/12068). The
reference app calls ``set_seed(seed)`` before it builds the context.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from PIL import Image

from vllm_omni.diffusion.models.bagel.pipeline_bagel import BagelPipeline

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _step_inputs(num_tokens: int = 2) -> tuple[dict, list[int], list[int]]:
    return {"packed_text_ids": torch.zeros(num_tokens, dtype=torch.long)}, [num_tokens], [num_tokens]


def _pipeline(vae_draws: list[torch.Tensor]) -> BagelPipeline:
    bagel = Mock()
    bagel.max_latent_size = 32
    bagel.latent_downsample = 16
    bagel.vit_patch_size = 14
    bagel.vit_max_num_patch_per_side = 70
    bagel.config.llm_config.num_hidden_layers = 1
    bagel.prepare_vae_images.side_effect = lambda **kwargs: _step_inputs()
    bagel.prepare_vit_images.side_effect = lambda **kwargs: _step_inputs()
    bagel.prepare_prompts.side_effect = lambda **kwargs: _step_inputs()

    def update_vae(vae, past_key_values, **kwargs):
        # Stands in for the posterior sample: mean + std * randn_like(mean).
        vae_draws.append(torch.randn(8))
        return past_key_values

    bagel.forward_cache_update_vae.side_effect = update_vae
    bagel.forward_cache_update_vit.side_effect = lambda past_key_values, **kwargs: past_key_values
    bagel.forward_cache_update_text.side_effect = lambda past_key_values, **kwargs: past_key_values
    bagel.prepare_vae_latent.side_effect = lambda **kwargs: {
        "packed_text_ids": torch.zeros(2, dtype=torch.long),
        "packed_position_ids": torch.zeros(2, dtype=torch.long),
        "packed_vae_position_ids": torch.zeros(2, dtype=torch.long),
    }
    bagel.prepare_vae_latent_cfg.side_effect = lambda **kwargs: {"cfg_packed_position_ids": torch.zeros(2)}

    pipeline = object.__new__(BagelPipeline)
    torch.nn.Module.__init__(pipeline)
    pipeline.__dict__.update(
        bagel=bagel,
        vae=object(),
        device=torch.device("cpu"),
        od_config=SimpleNamespace(dtype=torch.bfloat16),
        tokenizer=None,
        new_token_ids={},
        language_model=SimpleNamespace(vocab_size=10),
    )
    return pipeline


def _img2img(pipeline: BagelPipeline, seed: int | None) -> None:
    prompt = {
        "prompt": "add a hat",
        "modalities": ["img2img"],
        "multi_modal_data": {"img2img": Image.new("RGB", (64, 64))},
    }
    sampling = SimpleNamespace(
        height=None,
        width=None,
        extra_args={},
        num_inference_steps=2,
        past_key_values=None,
        seed=seed,
    )
    BagelPipeline._forward_single(pipeline, prompt, sampling, prepare_only=True)


def test_vae_sample_follows_the_request_seed_not_the_previous_request():
    draws: list[torch.Tensor] = []
    pipeline = _pipeline(draws)

    torch.manual_seed(1)
    _img2img(pipeline, seed=42)
    torch.manual_seed(2)  # a previous request with another seed
    torch.randn(100)
    _img2img(pipeline, seed=42)
    _img2img(pipeline, seed=7)

    assert len(draws) == 3
    assert torch.equal(draws[0], draws[1])
    assert not torch.equal(draws[0], draws[2])
    torch.manual_seed(42)
    assert torch.equal(draws[0], torch.randn(8))


def test_unseeded_img2img_does_not_reseed():
    draws: list[torch.Tensor] = []
    pipeline = _pipeline(draws)

    torch.manual_seed(3)
    _img2img(pipeline, seed=None)

    torch.manual_seed(3)
    assert torch.equal(draws[0], torch.randn(8))
