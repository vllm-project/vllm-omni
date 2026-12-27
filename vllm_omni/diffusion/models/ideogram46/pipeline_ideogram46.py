# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Copyright 2026 Ideogram AI and The HuggingFace Team. All rights reserved.
# Adapted from huggingface/diffusers/src/diffusers/pipelines/ideogram4_6/pipeline_ideogram4_6.py
# at 0fe91f0368fa636e43701120873fd4270a2e0915.

from __future__ import annotations

import math
from collections.abc import Iterable
from pathlib import Path
from typing import ClassVar

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.autoencoders.autoencoder_kl_flux2 import AutoencoderKLFlux2
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.utils import is_transformers_version
from diffusers.utils.torch_utils import randn_tensor
from torch import nn
from transformers import AutoTokenizer, Qwen3VLModel
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.model_loader.hub_prefetch import from_pretrained_with_prefetch, prefetch_subfolders
from vllm_omni.diffusion.models.interface import SupportsComponentDiscovery
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.utils.tf_utils import get_transformer_config_kwargs
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

from .ideogram46_transformer import IMAGE_POSITION_OFFSET, Ideogram46Transformer2DModel

_TEXT_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
_MAX_TEXT_TOKENS = 2048
_PATCH_SIZE = 2


def _logit_normal_sigmas(steps: int, height: int, width: int) -> list[float]:
    mu = 1.25 + 0.25 * math.log(height * width / (512 * 512))
    intervals = torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64, device="cpu")
    logit_normal = torch.special.expit(mu + 2.25 * torch.special.ndtri(intervals))
    time = (1.0 - logit_normal).clamp(1.0 / (1.0 + math.exp(9.0)), 1.0 / (1.0 + math.exp(-7.5)))
    return (1.0 - time).flip(0)[:-1].float().tolist()


def _position_ids(text_length: int, grid_h: int, grid_w: int, device: torch.device) -> torch.Tensor:
    text = torch.arange(text_length, device=device).unsqueeze(1).expand(-1, 3)
    rows = torch.arange(grid_h, device=device).repeat_interleave(grid_w)
    columns = torch.arange(grid_w, device=device).repeat(grid_h)
    image = torch.stack((torch.zeros_like(rows), rows, columns), dim=1)
    return torch.cat((text, image + IMAGE_POSITION_OFFSET), dim=0).unsqueeze(0)


def _validate_dimensions(height: int, width: int, token_side: int) -> None:
    if (
        min(height, width) < 256
        or max(height, width) > 8192
        or height * width > 4096**2
        or max(height, width) > 6 * min(height, width)
        or height % token_side
        or width % token_side
    ):
        raise OmniClientError(
            f"Ideogram 4.6-dev image size {width}x{height} is unsupported. "
            f"Use sides between 256 and 8192 pixels, divisible by {token_side}, up to 4096² pixels total,"
            " and an aspect ratio of at most 6:1."
        )


def get_ideogram46_post_process_func(od_config: OmniDiffusionConfig):
    processor = VaeImageProcessor()

    def post_process(images: torch.Tensor, sampling_params: OmniDiffusionSamplingParams | None = None):
        if (sampling_params and sampling_params.output_type == "latent") or od_config.output_type == "latent":
            return images
        return processor.postprocess(images)

    return post_process


class Ideogram46Pipeline(nn.Module, ProgressBarMixin, SupportsComponentDiscovery):
    """Native BF16 text-to-image pipeline for Ideogram 4.6-dev."""

    supports_request_batch = False
    default_num_inference_steps = 12
    support_image_input = False
    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        if od_config.dtype != torch.bfloat16 or od_config.quantization_config is not None:
            raise ValueError("Ideogram 4.6-dev requires the BF16 checkpoint without quantization.")
        if od_config.num_gpus != 1:
            raise ValueError("Ideogram 4.6-dev requires one GPU.")
        if is_transformers_version("<", "5.18.0"):
            raise ImportError("Ideogram 4.6-dev requires transformers>=5.18.0 for Qwen3-VL hidden states.")

        self.od_config = od_config
        self._execution_device = get_local_device()
        model = od_config.model
        revision = od_config.revision
        local_files_only = Path(model).exists()
        component_kwargs = {"revision": revision, "local_files_only": local_files_only}
        subfolders = ["scheduler", "text_encoder", "tokenizer", "vae"]
        prefetch_subfolders(model, subfolders, **component_kwargs)
        self.scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
            model, subfolder="scheduler", **component_kwargs
        )
        self.tokenizer = AutoTokenizer.from_pretrained(model, subfolder="tokenizer", **component_kwargs)
        self.text_encoder = from_pretrained_with_prefetch(
            Qwen3VLModel.from_pretrained,
            model,
            subfolder="text_encoder",
            prefetch_list=subfolders,
            dtype=od_config.dtype,
            **component_kwargs,
        ).to(self._execution_device)
        self.text_encoder.language_model.config.tie_last_hidden_states = False
        self.vae = from_pretrained_with_prefetch(
            AutoencoderKLFlux2.from_pretrained,
            model,
            subfolder="vae",
            prefetch_list=subfolders,
            dtype=od_config.dtype,
            **component_kwargs,
        ).to(self._execution_device)
        self.token_side = _PATCH_SIZE * 2 ** (len(self.vae.config.block_out_channels) - 1)

        transformer_kwargs = get_transformer_config_kwargs(od_config.tf_model_config, Ideogram46Transformer2DModel)
        transformer_prefix = f"{prefix}.transformer" if prefix else "transformer"
        self.transformer = Ideogram46Transformer2DModel(prefix=transformer_prefix, **transformer_kwargs)
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=model, subfolder="transformer", prefix="transformer.", revision=revision
            )
        ]

    def _encode_prompt(self, prompt: str, device: torch.device) -> torch.Tensor:
        formatted = f"<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
        text = self.tokenizer(formatted, return_tensors="pt", add_special_tokens=False)
        input_ids = text.input_ids.to(device)
        if input_ids.shape[1] > _MAX_TEXT_TOKENS:
            raise OmniClientError(f"Ideogram 4.6-dev supports up to {_MAX_TEXT_TOKENS} text tokens.")
        outputs = self.text_encoder(
            input_ids=input_ids,
            attention_mask=text.attention_mask.to(device),
            position_ids=torch.arange(input_ids.shape[1], device=device).unsqueeze(0),
            output_hidden_states=True,
            use_cache=False,
        )
        taps = [outputs.hidden_states[index + 1] for index in _TEXT_LAYERS]
        return torch.stack(taps, dim=-1).flatten(-2)

    def _decode_latents(self, latents: torch.Tensor, grid_h: int, grid_w: int) -> torch.Tensor:
        batch_size = latents.shape[0]
        mean = self.vae.bn.running_mean.to(device=latents.device, dtype=latents.dtype)
        std = (self.vae.bn.running_var + self.vae.config.batch_norm_eps).sqrt().to(latents)
        latents = latents * std + mean
        latents = latents.view(batch_size, grid_h, grid_w, _PATCH_SIZE, _PATCH_SIZE, self.vae.config.latent_channels)
        latents = latents.permute(0, 5, 1, 3, 2, 4).reshape(batch_size, -1, grid_h * _PATCH_SIZE, grid_w * _PATCH_SIZE)
        return self.vae.decode(latents.to(self.vae.dtype), return_dict=False)[0].float()

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        params = req.sampling_params
        is_warmup = req.is_dummy_run()
        prompt = req.prompts[0]
        if isinstance(prompt, dict):
            if (prompt.get("multi_modal_data") or {}).get("image") is not None:
                raise OmniClientError("Ideogram 4.6-dev currently supports text-to-image generation.")
            if prompt.get("negative_prompt"):
                raise OmniClientError("Ideogram 4.6-dev does not use negative prompts.")
            prompt = prompt.get("prompt") or ""
        if not is_warmup and params.guidance_scale not in (None, 1.0):
            raise OmniClientError("Ideogram 4.6-dev uses a guidance scale of 1.0.")
        if not is_warmup and params.sigmas is not None:
            raise OmniClientError("Ideogram 4.6-dev uses its built-in sigma schedule.")

        height, width = params.height, params.width
        if is_warmup:
            height = width = 256
        elif height is None and width is None:
            height = width = 2048
        if height is None or width is None:
            raise OmniClientError("Supply both height and width.")
        _validate_dimensions(height, width, self.token_side)
        steps = params.num_inference_steps
        if steps is None:
            steps = self.default_num_inference_steps
        if steps < 1:
            raise OmniClientError("The number of inference steps must be positive.")
        batch_size = params.num_outputs_per_prompt
        if batch_size < 1:
            raise OmniClientError("The number of outputs must be positive.")
        grid_h, grid_w = height // self.token_side, width // self.token_side

        device = self._execution_device
        dtype = self.transformer.input_proj.weight.dtype
        features = self._encode_prompt(prompt, device).to(dtype)
        text_condition = self.transformer.llm_cond_proj(self.transformer.llm_cond_norm(features))
        text_condition = text_condition.expand(batch_size, -1, -1)
        positions = _position_ids(features.shape[1], grid_h, grid_w, device).expand(batch_size, -1, -1)
        rotary = tuple(value.to(dtype) for value in self.transformer.rotary_emb(positions))

        shape = (batch_size, grid_h * grid_w, self.transformer.in_channels)
        if params.latents is None or is_warmup:
            latents = randn_tensor(shape, generator=params.generator, device=device, dtype=torch.float32)
        else:
            if params.latents.shape != shape:
                raise OmniClientError(f"Expected latents with shape {shape}, got {tuple(params.latents.shape)}.")
            latents = params.latents.to(device=device, dtype=torch.float32)

        sigmas = _logit_normal_sigmas(steps, height, width)
        self.scheduler.set_timesteps(sigmas=sigmas, device=device)
        with self.progress_bar(total=len(self.scheduler.timesteps)) as progress:
            for timestep in self.scheduler.timesteps:
                model_time = 1.0 - timestep.float() / self.scheduler.config.num_train_timesteps
                model_time = model_time.expand(batch_size).to(dtype)
                velocity = self.transformer(latents.to(dtype), model_time, text_condition, rotary).float()
                latents = self.scheduler.step(-velocity, timestep, latents, return_dict=False)[0]
                progress.update()

        if params.output_type == "latent" or self.od_config.output_type == "latent":
            return DiffusionOutput(output=latents)
        return DiffusionOutput(output=self._decode_latents(latents, grid_h, grid_w))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        return AutoWeightsLoader(self).load_weights(weights)
