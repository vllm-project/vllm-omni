# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Matrix-Game 3.0 image + keyboard/mouse to video pipeline.

Follows ``pipeline/inference_pipeline.py`` of the reference ``Matrix-Game-3``
code: a 57-frame first segment, then 40 new frames per segment. Each later
segment re-injects the last 4 latents of the previous one and attends five
memory latents retrieved by camera-view overlap.
"""

from __future__ import annotations

import json
import os
from typing import ClassVar

import numpy as np
import PIL.Image
import torch
import torch.nn.functional as F
from diffusers.pipelines.wan.pipeline_wan import prompt_clean
from torch import nn
from transformers import AutoTokenizer, UMT5EncoderModel

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.distributed.autoencoders.autoencoder_kl_wan import DistributedAutoencoderKLWan
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader
from vllm_omni.diffusion.models.interface import SupportImageInput, SupportsComponentDiscovery
from vllm_omni.diffusion.models.progress_bar import ProgressBarMixin
from vllm_omni.diffusion.models.schedulers import FlowUniPCMultistepScheduler
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2 import retrieve_latents
from vllm_omni.diffusion.models.wan2_2.pipeline_wan2_2_s2v import _WAN_UMT5_CONFIG, _load_wan_t5_as_umt5
from vllm_omni.diffusion.request import resolve_video_num_frames
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.transformers_utils.repo_utils import hf_api

from .camera import plucker_rays, poses_from_actions, relative_poses, select_memory_frames
from .matrix_game3_transformer import MatrixGame3Transformer3DModel

_FIRST_SEGMENT_FRAMES = 57
_SEGMENT_FRAMES = 56  # each later segment overlaps the previous one by 16 frames
_NEW_FRAMES = 40
_REINJECTED_LATENTS = 4
_MEMORY_OFFSETS = range(1, 34, 8)  # memory queries: 1, 9, 17, 25, 33 frames before the segment end
_DEFAULT_NUM_FRAMES = _FIRST_SEGMENT_FRAMES + 11 * _NEW_FRAMES  # the reference's 12 iterations
_TEXT_LEN = 512
_NEGATIVE_PROMPT = (
    "Vibrant colors, overexposure, static, blurred details, subtitles, style, artwork, painting, still image, "
    "overall grayness, worst quality, low quality, JPEG compression residue, ugly, mutilated, extra fingers, "
    "poorly drawn hands, poorly drawn faces, deformed, disfigured, malformed limbs, fused fingers, still image, "
    "cluttered background, three legs, crowded background, walking backwards"
)


def get_matrix_game3_post_process_func(od_config: OmniDiffusionConfig):
    del od_config
    from diffusers.video_processor import VideoProcessor

    video_processor = VideoProcessor(vae_scale_factor=16)

    def post_process_func(video: torch.Tensor, output_type: str = "np", sampling_params=None):
        if sampling_params is not None:
            output_type = sampling_params.output_type or output_type
        if output_type == "latent":
            return video
        return video_processor.postprocess_video(video, output_type=output_type)

    return post_process_func


def _latent_index(frame: int) -> int:
    return (frame - 1) // 4 + 1


class MatrixGame3I2VPipeline(nn.Module, SupportImageInput, SupportsComponentDiscovery, ProgressBarMixin):
    """Matrix-Game 3.0 (``Skywork/Matrix-Game-3.0``) offline generation."""

    _dit_modules: ClassVar[list[str]] = ["transformer"]
    _encoder_modules: ClassVar[list[str]] = ["text_encoder"]
    _vae_modules: ClassVar[list[str]] = ["vae"]
    dummy_run_num_frames: ClassVar[int] = 0

    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = "") -> None:
        super().__init__()
        del prefix
        self.od_config = od_config
        self.device = get_local_device()
        dtype = getattr(od_config, "dtype", torch.bfloat16)
        model_config = getattr(od_config, "model_config", None) or {}
        # ``base_distilled_model`` (3-step DMD, no CFG) or ``base_model`` (50 steps with CFG).
        subfolder = model_config.get("transformer_subfolder", "base_distilled_model")
        self.distilled = subfolder == "base_distilled_model"

        root = od_config.model
        if not os.path.isdir(root):
            patterns = [f"{subfolder}/*", "Wan2.2_VAE.pth", "models_t5_umt5-xxl-enc-bf16.pth", "google/umt5-xxl/*"]
            root = hf_api().snapshot_download(root, allow_patterns=patterns)

        self.tokenizer = AutoTokenizer.from_pretrained(os.path.join(root, "google", "umt5-xxl"))
        with torch.device("meta"):
            text_encoder = UMT5EncoderModel(_WAN_UMT5_CONFIG)
        self.text_encoder = _load_wan_t5_as_umt5(
            text_encoder, os.path.join(root, "models_t5_umt5-xxl-enc-bf16.pth"), dtype=dtype
        ).to(self.device)

        vae_state = torch.load(os.path.join(root, "Wan2.2_VAE.pth"), map_location="cpu", weights_only=True)
        self.vae = DistributedAutoencoderKLWan.from_wan22_state_dict(vae_state).to(self.device, dtype)
        self.vae.init_distributed()

        with open(os.path.join(root, subfolder, "config.json")) as f:
            self.transformer = MatrixGame3Transformer3DModel(json.load(f))
        self.weights_sources = [
            DiffusersPipelineLoader.ComponentSource(
                model_or_path=root, subfolder=subfolder, revision=None, prefix="transformer.", fall_back_to_pt=False
            )
        ]

    def load_weights(self, weights) -> set[str]:
        prefix = "transformer."
        loaded = self.transformer.load_weights((name.removeprefix(prefix), w) for name, w in weights)
        return {prefix + name for name in loaded}

    def encode_prompt(self, prompt: str) -> torch.Tensor:
        """umT5 states of the prompt's real tokens: [1, L, 4096]."""
        tokens = self.tokenizer(
            [prompt_clean(prompt)],
            padding="max_length",
            max_length=_TEXT_LEN,
            truncation=True,
            add_special_tokens=True,
            return_attention_mask=True,
            return_tensors="pt",
        )
        mask = tokens.attention_mask.to(self.device)
        hidden = self.text_encoder(tokens.input_ids.to(self.device), mask).last_hidden_state
        return hidden[:, : int(mask.sum())]

    def _image_tensor(self, image: PIL.Image.Image, height: int, width: int) -> torch.Tensor:
        """Center-crop to the target aspect, resize (bicubic, antialiased) and scale to [-1, 1]."""
        pixels = torch.from_numpy(np.array(image.convert("RGB"))).permute(2, 0, 1)[None].float() / 255.0
        h, w = pixels.shape[-2:]
        crop_h, crop_w = (int(w * height / width), w) if h / w > height / width else (h, int(h * width / height))
        top, left = round((h - crop_h) / 2), round((w - crop_w) / 2)
        pixels = pixels[..., top : top + crop_h, left : left + crop_w]
        pixels = F.interpolate(pixels, size=(height, width), mode="bicubic", align_corners=True, antialias=True)
        return (pixels * 2 - 1).unsqueeze(2)

    def _latent_stats(self) -> tuple[torch.Tensor, torch.Tensor]:
        mean = torch.tensor(self.vae.config.latents_mean, device=self.device).view(1, -1, 1, 1, 1)
        std = torch.tensor(self.vae.config.latents_std, device=self.device).view(1, -1, 1, 1, 1)
        return mean, std

    @torch.no_grad()
    def forward(self, req: DiffusionRequestBatch) -> DiffusionOutput:
        if len(req.prompts) != 1 or isinstance(req.prompts[0], str):
            raise ValueError("Matrix-Game 3.0 takes one prompt with multi_modal_data.image per request.")
        prompt = req.prompts[0]
        image = (prompt.get("multi_modal_data") or {}).get("image")
        if isinstance(image, (str, os.PathLike)):
            image = PIL.Image.open(image)
        if not isinstance(image, PIL.Image.Image):
            raise ValueError("Matrix-Game 3.0 requires one image in multi_modal_data.image.")

        sampling = req.sampling_params
        height, width = sampling.height or 704, sampling.width or 1280
        if height % 32 or width % 32:
            raise ValueError(f"height and width must be multiples of 32, got {height}x{width}.")
        num_frames = resolve_video_num_frames(
            sampling.num_frames, default_num_frames=_DEFAULT_NUM_FRAMES, is_dummy_run=req.is_dummy_run()
        )
        if num_frames < _FIRST_SEGMENT_FRAMES or (num_frames - _FIRST_SEGMENT_FRAMES) % _NEW_FRAMES:
            raise ValueError(f"num_frames must be 57 + 40 * k, got {num_frames}.")
        extra = sampling.extra_args or {}
        keyboard = np.asarray(extra.get("keyboard_condition", np.zeros((num_frames, 6))), dtype=np.float32)
        mouse = np.asarray(extra.get("mouse_condition", np.zeros((num_frames, 2))), dtype=np.float32)
        if keyboard.shape != (num_frames, 6) or mouse.shape != (num_frames, 2):
            raise ValueError(
                f"keyboard_condition must be [{num_frames}, 6] and mouse_condition [{num_frames}, 2], "
                f"got {list(keyboard.shape)} and {list(mouse.shape)}."
            )
        default_guidance = 1.0 if self.distilled else 5.0
        guidance_scale = sampling.guidance_scale if sampling.guidance_scale_provided else default_guidance
        generator = sampling.generator
        if generator is None:
            generator = torch.Generator(device=self.device)
            generator.seed()

        latents = self.generate(
            image=image,
            prompt=prompt.get("prompt") or "",
            negative_prompt=prompt.get("negative_prompt") or _NEGATIVE_PROMPT,
            keyboard=keyboard,
            mouse=mouse,
            height=height,
            width=width,
            num_inference_steps=sampling.num_inference_steps or (3 if self.distilled else 50),
            guidance_scale=guidance_scale,
            flow_shift=float(extra.get("flow_shift", 5.0)),
            generator=generator,
        )
        if sampling.output_type == "latent":
            return DiffusionOutput(output=latents)
        mean, std = self._latent_stats()
        video = self.vae.decode((latents.float() * std + mean).to(self.vae.dtype), return_dict=False)[0]
        return DiffusionOutput(output=video)

    def generate(
        self,
        *,
        image: PIL.Image.Image,
        prompt: str,
        negative_prompt: str,
        keyboard: np.ndarray,
        mouse: np.ndarray,
        height: int,
        width: int,
        num_inference_steps: int,
        guidance_scale: float,
        flow_shift: float,
        generator: torch.Generator,
    ) -> torch.Tensor:
        """Return the normalized latents of the whole video: [1, 48, 1 + (num_frames - 1) // 4, H/16, W/16]."""
        dtype = self.transformer.dtype
        device = self.device
        num_frames = len(keyboard)
        lat_h, lat_w = height // 16, width // 16
        c2ws = poses_from_actions(keyboard, mouse).to(device)
        keyboard_all = torch.from_numpy(keyboard).to(device, dtype)[None]
        mouse_all = torch.from_numpy(mouse).to(device, dtype)[None]
        context = self.encode_prompt(prompt)
        negative_context = self.encode_prompt(negative_prompt) if guidance_scale > 1 else None

        mean, std = self._latent_stats()
        pixels = self._image_tensor(image, height, width).to(device, self.vae.dtype)
        image_latent = retrieve_latents(self.vae.encode(pixels), sample_mode="argmax")
        reinjected = ((image_latent.float() - mean) / std).to(dtype)

        segments: list[torch.Tensor] = []
        num_segments = (num_frames - _FIRST_SEGMENT_FRAMES) // _NEW_FRAMES + 1
        with self.progress_bar(total=num_segments * num_inference_steps) as progress_bar:
            for segment in range(num_segments):
                first = segment == 0
                end = _FIRST_SEGMENT_FRAMES + segment * _NEW_FRAMES
                start = 0 if first else end - _SEGMENT_FRAMES
                lat_start, lat_end = _latent_index(start), _latent_index(end)
                # One camera pose per latent frame: frames 0, 4, ... (first) or start + 3, start + 7, ... (later).
                pose_frames = list(range(0 if first else start + 3, end, 4))
                camera = plucker_rays(relative_poses(c2ws[pose_frames], framewise=True), height, width, lat_h, lat_w)
                predict_indices = torch.arange(lat_start, lat_end)
                conditions = {
                    "keyboard": keyboard_all[:, start:end],
                    "mouse": mouse_all[:, start:end],
                }
                null_conditions = {
                    "keyboard": -torch.ones_like(conditions["keyboard"]),
                    "mouse": torch.ones_like(conditions["mouse"]),
                    "context": negative_context,
                    "camera": camera.to(dtype),
                    "frame_indices": predict_indices,
                }
                memory = None
                if not first:
                    memory_frames = select_memory_frames(c2ws, start, [end - o for o in _MEMORY_OFFSETS])
                    memory_frames[-1] = 4  # the reference always keeps the opening frames in memory
                    memory_latents = [_latent_index(f) for f in memory_frames]
                    memory_cameras = []
                    for frame, query in zip(memory_frames, (end - o for o in _MEMORY_OFFSETS)):
                        block_end = (frame - 1) // 4 * 4 + 4  # last frame of the memory latent's 4-frame block
                        pair = relative_poses(torch.stack([c2ws[query], c2ws[block_end]]), framewise=False)
                        memory_cameras.append(plucker_rays(pair[1:], height, width, lat_h, lat_w))
                    camera = torch.cat([*memory_cameras, camera], dim=2)
                    memory = torch.cat(segments, dim=2)[:, :, memory_latents]
                    predict_indices = torch.cat([torch.tensor(memory_latents), predict_indices])
                    conditions["keyboard_memory"] = -torch.ones(1, len(memory_frames), 6, device=device, dtype=dtype)
                    conditions["mouse_memory"] = torch.ones(1, len(memory_frames), 2, device=device, dtype=dtype)
                conditions.update(context=context, camera=camera.to(dtype), frame_indices=predict_indices)

                scheduler = FlowUniPCMultistepScheduler()
                scheduler.set_timesteps(num_inference_steps, device=device, shift=flow_shift)
                noise = torch.randn(
                    (1, 48, lat_end - lat_start, lat_h, lat_w), generator=generator, device=device, dtype=dtype
                )
                fixed = reinjected.shape[2]
                latents = torch.cat([reinjected, noise[:, :, fixed:]], dim=2)
                for t in scheduler.timesteps:
                    # The reference builds timesteps in the latent dtype, so the model sees them rounded.
                    timestep = torch.full((1, latents.shape[2]), float(t), device=device, dtype=dtype).float()
                    timestep[:, :fixed] = 0
                    if memory is None:
                        noise_pred = self.transformer(latents, timestep, **conditions)
                    else:
                        memory_timestep = torch.zeros(1, memory.shape[2], device=device)
                        noise_pred = self.transformer(
                            torch.cat([memory, latents], dim=2), torch.cat([memory_timestep, timestep], 1), **conditions
                        )[:, :, memory.shape[2] :]
                    if guidance_scale > 1:
                        noise_uncond = self.transformer(latents, timestep, **null_conditions)
                        noise_pred = noise_uncond + guidance_scale * (noise_pred - noise_uncond)
                    latents = scheduler.step(noise_pred, t, latents, return_dict=False)[0]
                    latents = torch.cat([reinjected, latents[:, :, fixed:]], dim=2)
                    progress_bar.update()

                reinjected = latents[:, :, -_REINJECTED_LATENTS:]
                segments.append(latents if first else latents[:, :, -(_NEW_FRAMES // 4) :])
        return torch.cat(segments, dim=2)
