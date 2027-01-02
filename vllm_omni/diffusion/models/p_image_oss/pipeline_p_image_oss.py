# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS text-to-image on the MiniMax-H3 DiT.

Per request:
1. One generator seeded with the request seed draws the image noise
   ``[1, 24, 1, H/16, W/16]``, then the noise of the 2 x 2 audio rows the DiT
   denoises next to the image. The audio rows are discarded at the end.
2. The prompt is tokenized verbatim (no chat template, no special tokens);
   the text connector maps five Qwen3-VL hidden states to the DiT text rows.
3. The checkpoint's sigma grid runs MiniMax-H3's eta-0 Euler sampler on the
   packed ``[text | audio | image]`` sequence. There is no CFG.
4. The ViT decoder turns the latent into ``[0, 1]`` pixels.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.schedulers.scheduling_minimax_h3 import MiniMaxH3Scheduler
from torch import nn
from transformers import Qwen2TokenizerFast
from vllm.logger import init_logger
from vllm.model_executor.models.utils import AutoWeightsLoader

from vllm_omni.diffusion.cancellation import check_request_cancellation
from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import (
    MINIMAX_H3_AUDIO_ROW_WIDTH,
    MINIMAX_H3_IMGVID_COND_TIMESTEP,
    MiniMaxH3DenoiseBranch,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel
from vllm_omni.diffusion.models.minimax_h3.packed_sequence import minimax_h3_packed_sequence
from vllm_omni.diffusion.models.minimax_h3.packed_tokens import (
    minimax_h3_patchify_video_latent,
    minimax_h3_unpatchify_video_tokens,
)
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.errors import OmniClientError
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific
from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization import resolve_component_quant_config

from .text_connector import PImageOSSTextConnector
from .text_encoder import PImageOSSQwen3VLEncoder
from .vae import PImageOSSVAE

logger = init_logger(__name__)

_LATENT_CHANNELS = 24
_PATCH = (1, 2, 2)
_NUM_AUDIO_LATENTS = 2
_AUDIO_CHANNELS = 2
_PIXEL_GRID = 32
_DEFAULT_SIZE = 2912
_MAX_PROMPT_TOKENS = 4096


def get_p_image_oss_post_process_func(od_config: OmniDiffusionConfig):
    """The reference's image processor; decoded pixels are already in ``[0, 1]``."""
    del od_config
    image_processor = VaeImageProcessor(vae_scale_factor=16, do_normalize=False)

    def post_process_func(
        images: torch.Tensor,
        output_type: str = "pil",
        *,
        sampling_params: OmniDiffusionSamplingParams | None = None,
    ):
        """Decoded pixels to the request's ``output_type``; ``"latent"`` returns them unchanged."""
        if sampling_params is not None:
            output_type = sampling_params.output_type or output_type
        if output_type == "latent":
            return images
        return image_processor.postprocess(images, output_type=output_type)

    return post_process_func


def p_image_oss_initial_rows(
    generator: torch.Generator, latent_h: int, latent_w: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Packed image noise rows, then audio noise rows, drawn in the reference order."""
    noise = torch.randn(
        (1, _LATENT_CHANNELS, 1, latent_h, latent_w), generator=generator, device=generator.device, dtype=torch.float32
    )
    audio = torch.randn(
        (_NUM_AUDIO_LATENTS * _AUDIO_CHANNELS, MINIMAX_H3_AUDIO_ROW_WIDTH),
        generator=generator,
        device=generator.device,
        dtype=torch.float32,
    )
    return minimax_h3_patchify_video_latent(noise, patch_size=_PATCH), audio


def p_image_oss_packed_layout(text_len: int, latent_h: int, latent_w: int) -> dict[str, Any]:
    """The ``[text | audio | image]`` layout of one text-to-image request."""
    return minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=1,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=_NUM_AUDIO_LATENTS,
        audio_channel=_AUDIO_CHANNELS,
        include_keyframe_cond=False,
    )


def p_image_oss_resolve_size(sampling: OmniDiffusionSamplingParams) -> tuple[int, int]:
    """The ``(height, width)`` to generate, in pixels.

    Both sides must be positive multiples of ``_PIXEL_GRID`` (the 16x VAE times
    the 2x DiT patch). Off-grid sizes raise instead of being rounded as the
    reference does, so the caller gets exactly the requested size or an error.
    ``_DEFAULT_SIZE``, the reference default near 8 megapixels, applies to a
    side the request leaves out.
    """
    sides = []
    for name in ("height", "width"):
        value = getattr(sampling, name)
        side = _DEFAULT_SIZE if value is None or getattr(sampling, f"{name}_not_provided", False) else int(value)
        if side < _PIXEL_GRID or side % _PIXEL_GRID:
            raise OmniClientError(f"{name} must be a positive multiple of {_PIXEL_GRID}, got {value!r}")
        sides.append(side)
    return sides[0], sides[1]


class PImageOSSPipeline(nn.Module, ProgressBarMixin):
    """P-Image-OSS text-to-image (one image per request)."""

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        del prefix
        super().__init__()
        self.od_config = od_config
        self.device = get_local_device()
        parallel = od_config.parallel_config
        if int(parallel.cfg_parallel_size) != 1:
            raise ValueError("P-Image-OSS runs one positive branch; cfg_parallel_size must be 1")
        if getattr(parallel, "use_hsdp", False):
            raise ValueError("P-Image-OSS does not support HSDP")

        model = str(od_config.model)
        root = Path(model) if os.path.isdir(model) else self._download_root(model, od_config.revision)
        index = json.loads((root / "modular_model_index.json").read_text(encoding="utf-8"))
        self.sigmas = [float(sigma) for sigma in index["sample_sigmas"]]
        self.num_steps = len(self.sigmas) - 1
        connector_config = json.loads((root / "text_connector" / "config.json").read_text(encoding="utf-8"))
        hidden_state_indices = tuple(int(index) for index in connector_config["hidden_state_indices"])

        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=model,
                subfolder=subfolder,
                revision=od_config.revision,
                prefix=f"{subfolder}.",
                fall_back_to_pt=False,
            )
            for subfolder in ("transformer", "text_encoder", "text_connector")
        ]
        self.transformer = MiniMaxH3DiTModel(
            od_config, quant_config=resolve_component_quant_config(od_config.quantization_config, "transformer")
        )
        self.tokenizer = Qwen2TokenizerFast.from_pretrained(str(root), subfolder="tokenizer", local_files_only=True)
        self.text_encoder = PImageOSSQwen3VLEncoder(
            str(root / "text_encoder"),
            device=self.device,
            hidden_state_indices=hidden_state_indices,
        )
        self.text_connector = PImageOSSTextConnector(
            hidden_state_indices=hidden_state_indices,
            text_hidden_size=int(connector_config["text_hidden_size"]),
            out_channels=int(connector_config["out_channels"]),
        )
        self.vae = PImageOSSVAE.from_pretrained(root / "vae").to(self.device)

    def setup_compile(self) -> None:
        """Keep the DiT eager, as MiniMax-H3-Image does for the same DiT.

        Each prompt length packs a new sequence shape; see that pipeline's
        ``setup_compile`` for why regional compilation of these blocks is off.
        """
        logger.info("P-Image-OSS: the DiT stays eager")

    @staticmethod
    def _download_root(model: str, revision: str | None) -> Path:
        """Download the configs, tokenizer, connector and VAE that ``__init__`` reads directly."""
        patterns = ["modular_model_index.json", "tokenizer/*", "text_encoder/config.json", "text_connector/*", "vae/*"]
        return Path(download_weights_from_hf_specific(model, None, patterns, revision=revision, require_all=True))

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the DiT, text encoder and connector; ``PImageOSSVAE.from_pretrained`` loaded the VAE."""
        loaded = AutoWeightsLoader(self).load_weights(weights)
        self.transformer.post_load_weights()
        return loaded | {f"vae.{name}" for name, _ in self.vae.named_parameters()}

    def _parse_request(self, request: DiffusionRequestBatch) -> dict[str, Any]:
        """Validate one text-to-image request and resolve its generation settings.

        The startup dummy run skips the step and guidance checks and runs a
        prefix of the sigma grid.
        """
        if len(request.prompts) != 1:
            raise OmniClientError("P-Image-OSS generates one image per request")
        raw = request.prompts[0]
        sampling = request.sampling_params
        if isinstance(raw, str):
            prompt, media, negative = raw, {}, None
        else:
            prompt = raw.get("prompt")
            media = raw.get("multi_modal_data") or {}
            negative = raw.get("negative_prompt")
        if not isinstance(prompt, str) or not prompt.strip():
            raise OmniClientError("prompt must be a non-empty string")
        if media.get("image") is not None:
            raise OmniClientError("P-Image-OSS image editing is not supported yet")
        if negative:
            raise OmniClientError("negative_prompt is not supported: P-Image-OSS runs without CFG")
        if int(getattr(sampling, "num_outputs_per_prompt", 1) or 1) != 1:
            raise OmniClientError("P-Image-OSS produces exactly one image per request")
        steps = sampling.num_inference_steps
        if request.is_dummy_run():
            run_steps = min(max(1, int(steps or 1)), self.num_steps)
        else:
            if getattr(sampling, "guidance_scale_provided", False) and sampling.guidance_scale not in (None, 1, 1.0):
                raise OmniClientError("P-Image-OSS runs without CFG: guidance_scale must be 1 or omitted")
            if steps is not None and steps != self.num_steps:
                raise OmniClientError(
                    f"P-Image-OSS samples a fixed {self.num_steps}-step grid, "
                    f"so num_inference_steps must be {self.num_steps} or omitted, got {steps!r}"
                )
            if sampling.sigmas is not None:
                raise OmniClientError("P-Image-OSS samples the checkpoint's fixed sigma grid: sigmas must be omitted")
            run_steps = self.num_steps
        height, width = p_image_oss_resolve_size(sampling)
        device = sampling.generator_device or current_omni_platform.device_type
        return {
            "prompt": prompt,
            "height": height,
            "width": width,
            "seed": int(sampling.seed if sampling.seed is not None else 0),
            "steps": run_steps,
            "generator_device": "cpu" if device == "cpu" else current_omni_platform.device_type,
            "output_type": sampling.output_type or "pil",
        }

    def _encode_prompt(self, prompt: str) -> torch.Tensor:
        """The ``[num_tokens, 5120]`` text rows of the DiT: float32 connector output cast to bf16."""
        ids = self.tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if len(ids) > _MAX_PROMPT_TOKENS:
            raise OmniClientError(f"prompt must be at most {_MAX_PROMPT_TOKENS} tokens, got {len(ids)}")
        hidden_states = self.text_encoder.encode_ids(torch.tensor(ids, dtype=torch.long))
        embeds = self.text_connector(list(hidden_states.to(self.device)))
        return embeds.to(torch.bfloat16)

    def _denoise(
        self,
        *,
        text_embeds: torch.Tensor,
        video_rows: torch.Tensor,
        audio_rows: torch.Tensor,
        latent_h: int,
        latent_w: int,
        num_steps: int,
    ) -> torch.Tensor:
        """Run the eta-0 Euler sampler; image and audio rows each step with their own scheduler."""
        packed = p_image_oss_packed_layout(int(text_embeds.shape[0]), latent_h, latent_w)
        branch = MiniMaxH3DenoiseBranch(
            packed=packed, text_embeddings=text_embeds, token_tags=packed["token_tags"], device=self.device
        )
        branch.prepare_rope_table(self.transformer)
        video_scheduler, audio_scheduler = MiniMaxH3Scheduler(), MiniMaxH3Scheduler()
        video_scheduler.set_timesteps(sigmas=self.sigmas, device=self.device)
        audio_scheduler.set_timesteps(sigmas=self.sigmas, device=self.device)
        video_rows = video_rows.to(self.device)
        audio_rows = audio_rows.to(self.device)
        with self.progress_bar(total=num_steps) as progress_bar:
            for t in video_scheduler.timesteps[:num_steps]:
                check_request_cancellation()
                kwargs = branch.forward_kwargs(
                    video_rows=video_rows,
                    audio_rows=audio_rows,
                    t_video=float(t),
                    t_audio=float(t),
                    imgvid_cond_timestep=MINIMAX_H3_IMGVID_COND_TIMESTEP,
                    audio_ref_cond_timestep=1.0,
                )
                video_velocity, audio_velocity = self.transformer(**kwargs)
                video_rows = video_scheduler.step(video_velocity.float(), t, video_rows, return_dict=False)[0]
                audio_rows = audio_scheduler.step(audio_velocity.float(), t, audio_rows, return_dict=False)[0]
                progress_bar.update()
        return video_rows

    @torch.no_grad()
    def forward(self, request: DiffusionRequestBatch) -> DiffusionOutput:
        """Generate one image, or its latent when ``output_type`` is ``latent``."""
        check_request_cancellation()
        parsed = self._parse_request(request)
        latent_h, latent_w = parsed["height"] // 16, parsed["width"] // 16
        generator = torch.Generator(device=parsed["generator_device"]).manual_seed(parsed["seed"])
        video_rows, audio_rows = p_image_oss_initial_rows(generator, latent_h, latent_w)

        text_embeds = self._encode_prompt(parsed["prompt"])
        video_rows = self._denoise(
            text_embeds=text_embeds,
            video_rows=video_rows,
            audio_rows=audio_rows,
            latent_h=latent_h,
            latent_w=latent_w,
            num_steps=parsed["steps"],
        )
        latent = minimax_h3_unpatchify_video_tokens(
            video_rows, latent_shape=(1, latent_h // 2, latent_w // 2, _LATENT_CHANNELS), patch_size=_PATCH
        )
        if parsed["output_type"] == "latent":
            return DiffusionOutput(output=latent)
        check_request_cancellation()
        return DiffusionOutput(output=self.vae.decode(latent))


__all__ = ["PImageOSSPipeline", "get_p_image_oss_post_process_func"]
