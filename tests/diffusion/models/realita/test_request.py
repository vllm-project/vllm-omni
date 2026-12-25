# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SenseNova-Realita request validation, generator handling and DiT attention selection."""

import numpy as np
import pytest
import soundfile as sf
import torch
from PIL import Image

from vllm_omni.diffusion.data import AttentionConfig
from vllm_omni.diffusion.models.sensenova_realita.pipeline_sensenova_realita import SenseNovaRealitaPipeline
from vllm_omni.diffusion.models.sensenova_realita.transformer import reject_attention_overrides
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _batch(tmp_path, **params) -> DiffusionRequestBatch:
    audio = tmp_path / "speech.wav"
    sf.write(audio, np.zeros(64000, dtype=np.float32), 32000)
    prompt = {
        "prompt": "a person talking",
        "multi_modal_data": {"image": Image.new("RGB", (64, 64)), "audio": str(audio)},
    }
    sampling = OmniDiffusionSamplingParams(
        height=64,
        width=64,
        extra_args={"segments": [{"end_frame": 38, "motion_text": "The person speaks."}]},
        **params,
    )
    return DiffusionRequestBatch(
        requests=[OmniDiffusionRequest(prompt=prompt, sampling_params=sampling, request_id="r")]
    )


def test_rejects_multiple_outputs_per_prompt(tmp_path):
    with pytest.raises(OmniClientError, match="one video per prompt"):
        SenseNovaRealitaPipeline._request(None, _batch(tmp_path, num_outputs_per_prompt=2))


def test_uses_the_callers_generator(tmp_path):
    generator = torch.Generator().manual_seed(7)
    _, rng, _ = SenseNovaRealitaPipeline._request(None, _batch(tmp_path, generator=generator))
    assert rng is generator


def test_rejects_several_generators(tmp_path):
    generators = [torch.Generator(), torch.Generator()]
    with pytest.raises(OmniClientError, match="one generator"):
        SenseNovaRealitaPipeline._request(None, _batch(tmp_path, generator=generators))


def test_seed_without_generator(tmp_path):
    _, rng, steps = SenseNovaRealitaPipeline._request(None, _batch(tmp_path, seed=42))
    assert (rng, steps) == (42, 4)


@pytest.mark.parametrize(
    "config",
    [
        AttentionConfig(),
        AttentionConfig(default={"backend": "SDPA"}),
        AttentionConfig(per_role={"cross": {"backend": "FLASH_ATTN"}}),
    ],
)
def test_accepts_sdpa_or_unset_dit_attention(config):
    reject_attention_overrides(config)


@pytest.mark.parametrize(
    "config",
    [
        AttentionConfig(default={"backend": "FLASH_ATTN"}),
        AttentionConfig(per_role={"minimax_h3.dit": {"backend": "FLASH_ATTN"}}),
        AttentionConfig(per_role={"self": {"backend": "FLASH_ATTN"}}),
    ],
)
def test_rejects_other_dit_attention_backends(config):
    with pytest.raises(ValueError, match="selects FLASH_ATTN"):
        reject_attention_overrides(config)
