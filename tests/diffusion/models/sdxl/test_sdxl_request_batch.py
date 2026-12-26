# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Request-level batching contract for the SDXL text2image pipeline."""

from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest
import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.models.sdxl import pipeline_sdxl
from vllm_omni.diffusion.models.sdxl.pipeline_sdxl import StableDiffusionXLPipeline
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]

HEIGHT = 64
WIDTH = 64
LATENT_CHANNELS = 4
VAE_SCALE = 8


def test_clip_embeddings_keep_prompt_order() -> None:
    """Token and pooled conditioning must identify the same prompt for every image."""
    pipeline = object.__new__(StableDiffusionXLPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.float32)
    pipeline.tokenizer_max_length = 2

    ids = torch.tensor([[1, 1], [2, 2]])
    tokenizer = Mock(return_value=SimpleNamespace(input_ids=ids))
    encoder_output = MagicMock()
    encoder_output.hidden_states = [ids.unsqueeze(-1).float()] * 2
    encoder_output.__getitem__.return_value = ids[:, :1].float()
    encoder = Mock(return_value=encoder_output)
    token, pooled = pipeline._get_clip_prompt_embeds(["A", "B"], tokenizer, encoder, 2, return_pooled=True)

    expected = [1, 1, 2, 2]
    assert token[:, 0, 0].tolist() == expected
    assert pooled is not None
    assert pooled[:, 0].tolist() == expected


class _StubScheduler:
    def __init__(self) -> None:
        self.timesteps = torch.tensor([9, 5], dtype=torch.int64)
        self.sigmas = torch.tensor([1.0, 0.5, 0.0])
        self.init_noise_sigma = 1.0
        self.set_timesteps_calls: list[int] = []

    def set_timesteps(self, num_steps: int) -> None:
        self.set_timesteps_calls.append(num_steps)


class _StubVAE:
    dtype = torch.float32
    config = SimpleNamespace(scaling_factor=0.13025)

    def decode(self, latents: torch.Tensor, return_dict: bool = True):
        # Emit one distinguishable image row per latent row so that the
        # per-request split can be asserted.
        batch = latents.shape[0]
        image = torch.stack([torch.full((3, HEIGHT, WIDTH), float(i)) for i in range(batch)])
        return (image,)


def _make_pipeline(recorder: dict) -> StableDiffusionXLPipeline:
    pipeline = object.__new__(StableDiffusionXLPipeline)
    nn.Module.__init__(pipeline)
    pipeline.device = torch.device("cpu")
    pipeline.od_config = SimpleNamespace(dtype=torch.float32)
    pipeline.vae_scale_factor = VAE_SCALE
    pipeline.default_sample_size = HEIGHT // VAE_SCALE
    pipeline.tokenizer_max_length = 77
    pipeline.output_type = "pt"
    pipeline.unet = SimpleNamespace(in_channels=LATENT_CHANNELS)
    pipeline.scheduler = _StubScheduler()
    pipeline.vae = _StubVAE()

    def _encode_prompt(prompt, num_images_per_prompt=1):
        recorder.setdefault("encoded_prompts", []).append(prompt)
        n = (1 if isinstance(prompt, str) else len(prompt)) * num_images_per_prompt
        return torch.ones(n, 77, 2048), torch.ones(n, 1280)

    def _diffuse(latents, **kwargs):
        recorder["diffuse_batch"] = latents.shape[0]
        recorder["diffuse_latents"] = latents.clone()
        recorder["diffuse_kwargs"] = kwargs
        return latents

    pipeline.encode_prompt = _encode_prompt
    pipeline.diffuse = _diffuse
    return pipeline


def _make_batch(
    prompts: list[str],
    latents: list[torch.Tensor] | None = None,
    guidance_scale: float | None = 1.0,
    negative_prompts: list[str | None] | None = None,
    num_outputs_per_prompt: int = 1,
) -> DiffusionRequestBatch:
    requests = []
    for idx, prompt in enumerate(prompts):
        sampling = OmniDiffusionSamplingParams(
            height=HEIGHT,
            width=WIDTH,
            num_inference_steps=2,
            guidance_scale=guidance_scale,
            num_outputs_per_prompt=num_outputs_per_prompt,
        )
        if latents is not None:
            sampling.latents = latents[idx]
        request_prompt = {"prompt": prompt}
        negative_prompt = negative_prompts[idx] if negative_prompts is not None else None
        if negative_prompt is not None:
            request_prompt["negative_prompt"] = negative_prompt
        requests.append(
            OmniDiffusionRequest(
                request_id=f"req-{idx}",
                prompt=request_prompt,
                sampling_params=sampling,
            )
        )
    return DiffusionRequestBatch(requests=requests)


def test_sdxl_declares_request_batch_support() -> None:
    """SDXL must opt in, otherwise DiffusionEngine rejects max_num_seqs > 1."""
    assert StableDiffusionXLPipeline.supports_request_batch is True


def test_forward_returns_one_output_per_request() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)
    batch = _make_batch(["a cat", "a dog", "a bird"])

    outputs = pipeline.forward(batch)

    assert isinstance(outputs, list)
    assert len(outputs) == batch.num_reqs
    assert all(isinstance(out, DiffusionOutput) for out in outputs)
    # All three prompts must ride in a single UNet forward.
    assert recorder["diffuse_batch"] == 3
    assert recorder["encoded_prompts"][0] == ["a cat", "a dog", "a bird"]


def test_forward_splits_output_rows_per_request() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)
    batch = _make_batch(["p0", "p1"])

    outputs = pipeline.forward(batch)

    # Request i must receive exactly its own image row (value i), not the
    # whole batched tensor.
    for idx, out in enumerate(outputs):
        assert out.output.shape[0] == 1
        assert torch.allclose(out.output[0], torch.full((3, HEIGHT, WIDTH), float(idx)))


def test_forward_collates_per_request_latents() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)
    shape = (1, LATENT_CHANNELS, HEIGHT // VAE_SCALE, WIDTH // VAE_SCALE)
    latents = [torch.full(shape, 1.0), torch.full(shape, 2.0)]
    batch = _make_batch(["p0", "p1"], latents=latents)

    pipeline.forward(batch)

    used = recorder["diffuse_latents"]
    assert used.shape[0] == 2
    assert torch.allclose(used[0], torch.full(shape[1:], 1.0))
    assert torch.allclose(used[1], torch.full(shape[1:], 2.0))


def test_forward_single_request_still_returns_list() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    outputs = pipeline.forward(_make_batch(["only"]))

    assert len(outputs) == 1
    assert recorder["diffuse_batch"] == 1


def test_omitted_guidance_scale_falls_back_to_model_default() -> None:
    """An omitted guidance_scale must use the diffusers default (5.0), not the 1.0 placeholder."""
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=None))

    assert pipeline.guidance_scale == 5.0
    assert recorder["diffuse_kwargs"]["do_cfg"] is True
    assert recorder["diffuse_kwargs"]["guidance_scale"] == 5.0


def test_explicit_guidance_scale_of_one_disables_cfg() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=1.0))

    assert pipeline.guidance_scale == 1.0
    assert recorder["diffuse_kwargs"]["do_cfg"] is False


def test_explicit_guidance_scale_is_preserved() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=7.5))

    assert pipeline.guidance_scale == 7.5
    assert recorder["diffuse_kwargs"]["do_cfg"] is True
    assert recorder["diffuse_kwargs"]["guidance_scale"] == 7.5


def _negative_embeds(recorder: dict) -> tuple[torch.Tensor, torch.Tensor]:
    kwargs = recorder["diffuse_kwargs"]
    return kwargs["negative_prompt_embeds"], kwargs["negative_added_cond_kwargs"]["text_embeds"]


def test_omitted_negative_prompt_uses_zero_embeddings() -> None:
    """Matches diffusers: no negative prompt + force_zeros_for_empty_prompt -> zero uncond embeddings."""
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=5.0))

    neg_embeds, neg_pooled = _negative_embeds(recorder)
    assert torch.count_nonzero(neg_embeds) == 0
    assert torch.count_nonzero(neg_pooled) == 0
    # Only the positive prompt is encoded; "" is never encoded as the negative.
    assert recorder["encoded_prompts"] == [["a cat"]]


def test_explicit_empty_negative_prompt_is_encoded() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=5.0, negative_prompts=[""]))

    neg_embeds, neg_pooled = _negative_embeds(recorder)
    assert recorder["encoded_prompts"] == [["a cat"], [""]]
    assert torch.all(neg_embeds == 1) and torch.all(neg_pooled == 1)


def test_omitted_negative_prompt_is_encoded_when_force_zeros_is_off() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)
    pipeline.force_zeros_for_empty_prompt = False

    pipeline.forward(_make_batch(["a cat"], guidance_scale=5.0))

    assert recorder["encoded_prompts"] == [["a cat"], [""]]
    neg_embeds, _ = _negative_embeds(recorder)
    assert torch.all(neg_embeds == 1)


def test_mixed_request_batch_zeroes_only_requests_without_negative_prompt() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)
    batch = _make_batch(
        ["a cat", "a dog"],
        guidance_scale=5.0,
        negative_prompts=[None, "blurry"],
        num_outputs_per_prompt=2,
    )

    pipeline.forward(batch)

    neg_embeds, neg_pooled = _negative_embeds(recorder)
    assert recorder["encoded_prompts"][1] == ["", "blurry"]
    # Rows 0-1 belong to request 0 (no negative prompt), rows 2-3 to request 1.
    assert neg_embeds.shape[0] == 4
    assert torch.count_nonzero(neg_embeds[:2]) == 0 and torch.count_nonzero(neg_pooled[:2]) == 0
    assert torch.all(neg_embeds[2:] == 1) and torch.all(neg_pooled[2:] == 1)


def test_no_negative_branch_without_cfg() -> None:
    recorder: dict = {}
    pipeline = _make_pipeline(recorder)

    pipeline.forward(_make_batch(["a cat"], guidance_scale=1.0))

    assert recorder["encoded_prompts"] == [["a cat"]]
    assert recorder["diffuse_kwargs"]["negative_prompt_embeds"] is None


@pytest.mark.parametrize(
    ("model_index", "expected"),
    [
        ({"force_zeros_for_empty_prompt": False}, False),
        ({"force_zeros_for_empty_prompt": True}, True),
        ({}, True),
        (None, True),
    ],
)
def test_resolve_force_zeros_for_empty_prompt(monkeypatch, model_index, expected) -> None:
    """A missing key or file defaults to True, as in diffusers; an explicit False is honored."""
    monkeypatch.setattr(pipeline_sdxl, "get_hf_file_to_dict", lambda *_args, **_kwargs: model_index)

    assert pipeline_sdxl.resolve_force_zeros_for_empty_prompt("stabilityai/stable-diffusion-xl-base-1.0") is expected


def test_resolve_force_zeros_for_empty_prompt_survives_lookup_failure(monkeypatch) -> None:
    def _raise(*_args, **_kwargs):
        raise OSError("model_index.json not reachable")

    monkeypatch.setattr(pipeline_sdxl, "get_hf_file_to_dict", _raise)

    assert pipeline_sdxl.resolve_force_zeros_for_empty_prompt("/local/sdxl") is True
