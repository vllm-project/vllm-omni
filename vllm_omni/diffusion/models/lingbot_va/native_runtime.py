# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# Copyright 2024-2025 The Robbyant Team Authors. All rights reserved.
# Adapted from lingbot-va commit 7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb,
# wan_va/wan_va_server.py and wan_va/modules/utils.py, under Apache License 2.0.
"""Device-selectable LingBot-VA LIBERO runtime for one resident checkpoint."""

from __future__ import annotations

import hashlib
import json
import os
import types
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .native_model import WanTransformer3DModel
from .native_scheduler import FlowMatchScheduler
from .protocol import (
    AGENT_CAMERA_KEY,
    WRIST_CAMERA_KEY,
    LingBotContextFeedback,
    LingBotObservation,
)


@dataclass(frozen=True)
class LingBotLiberoRuntimeConfig:
    """Frozen inference constants from the validated LIBERO recipe."""

    height: int = 128
    width: int = 128
    action_dim: int = 30
    action_per_frame: int = 4
    frame_chunk_size: int = 4
    attn_window: int = 30
    patch_size: tuple[int, int, int] = (1, 2, 2)
    guidance_scale: float = 5.0
    action_guidance_scale: float = 1.0
    num_inference_steps: int = 20
    action_num_inference_steps: int = 50
    video_exec_step: int = -1
    snr_shift: float = 5.0
    action_snr_shift: float = 0.05
    used_action_channel_ids: tuple[int, ...] = (0, 1, 2, 3, 4, 5, 6)
    action_norm_method: str = "quantiles"
    action_q01: tuple[float, ...] = (
        -0.6589285731315613,
        -0.84375,
        -0.9375,
        -0.12107142806053162,
        -0.15964286029338837,
        -0.26571428775787354,
        -1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    action_q99: tuple[float, ...] = (
        0.8999999761581421,
        0.8544642925262451,
        0.9375,
        0.17142857611179352,
        0.1842857152223587,
        0.34392857551574707,
        1.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    )
    camera_keys: tuple[str, str] = (AGENT_CAMERA_KEY, WRIST_CAMERA_KEY)

    def __post_init__(self) -> None:
        if len(self.action_q01) != self.action_dim or len(self.action_q99) != self.action_dim:
            raise ValueError("The LIBERO normalization statistics must cover all 30 action channels")
        if tuple(sorted(self.used_action_channel_ids)) != self.used_action_channel_ids:
            raise ValueError("used_action_channel_ids must be sorted")
        if any(i < 0 or i >= self.action_dim for i in self.used_action_channel_ids):
            raise ValueError("used_action_channel_ids exceeds action_dim")
        if self.action_norm_method != "quantiles":
            raise ValueError("Only the locked quantile action normalization is supported")

    def sha256(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":")).encode()
        return hashlib.sha256(payload).hexdigest()


def _bind_legacy_wan_rms_norm(vae: nn.Module) -> None:
    """Restore the diffusers 0.36 WanRMS_norm numerics used by the M0 reference.

    diffusers 0.42.1 casts inputs to float32 inside WanRMS_norm before
    normalizing and casts the result back. The reference service ran
    diffusers 0.36.0, which normalized in the input dtype.
    """

    try:
        from diffusers.models.autoencoders.autoencoder_kl_wan import WanRMS_norm
    except ImportError:
        return

    def forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(x, dim=(1 if self.channel_first else -1)) * self.scale * self.gamma + self.bias

    for module in vae.modules():
        if isinstance(module, WanRMS_norm):
            module.forward = types.MethodType(forward, module)


def _legacy_rms_norm_forward(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Match torch 2.10 NPU torch.nn.RMSNorm numerics used by the M0 reference.

    torch 2.13's NPU rms_norm kernel rounds differently. The 2.10 result equals
    this float32 formula followed by a cast back to the input dtype.
    """

    eps = self.eps if self.eps is not None else torch.finfo(x.dtype).eps
    x_fp32 = x.float()
    normalized = x_fp32 * torch.rsqrt(x_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
    if self.weight is not None:
        normalized = normalized * self.weight.float()
    return normalized.to(x.dtype)


def _bind_legacy_attention_rms_norm(module: nn.Module) -> None:
    """Bind the transformer's attention RMSNorm modules to the 2.10 formula."""

    for submodule in module.modules():
        if isinstance(submodule, nn.RMSNorm):
            submodule.forward = types.MethodType(_legacy_rms_norm_forward, submodule)


class _StreamingVAE:
    """Encode observation chunks while retaining the reference conv caches."""

    def __init__(self, vae: nn.Module) -> None:
        self.vae = vae
        self.encoder = vae.encoder
        self.quant_conv = vae.quant_conv
        if hasattr(vae, "_cached_conv_counts"):
            self.enc_conv_num = vae._cached_conv_counts["encoder"]
        else:
            self.enc_conv_num = sum(module.__class__.__name__ == "WanCausalConv3d" for module in self.encoder.modules())
        self.feature_cache: list[Any] | None = None
        self.clear_cache()

    def clear_cache(self) -> None:
        self.feature_cache = [None] * self.enc_conv_num

    def encode_chunk(self, video: torch.Tensor) -> torch.Tensor:
        patch_size = getattr(self.vae.config, "patch_size", None)
        if patch_size is not None and int(patch_size) != 1:
            batch, channels, frames, height, width = video.shape
            video = video.view(
                batch, channels, frames, height // patch_size, patch_size, width // patch_size, patch_size
            )
            video = video.permute(0, 1, 6, 4, 2, 3, 5).contiguous()
            video = video.view(
                batch, channels * patch_size * patch_size, frames, height // patch_size, width // patch_size
            )
        output = self.encoder(video, feat_cache=self.feature_cache, feat_idx=[0])
        return self.quant_conv(output)


def _mesh_id(f: int, h: int, w: int, t: int, f_w: int = 1, f_shift: int = 0, action: bool = False) -> torch.Tensor:
    """Build the reference spatiotemporal grid for video or action tokens."""

    f_idx = torch.arange(f_shift, f + f_shift) * f_w
    h_idx = torch.arange(h)
    w_idx = torch.arange(w)
    ff, hh, ww = torch.meshgrid(f_idx, h_idx, w_idx, indexing="ij")
    if action:
        ff_offset = (torch.ones([h]).cumsum(0) / (h + 1)).view(1, -1, 1)
        ff = ff + ff_offset
        hh = torch.ones_like(hh) * -1
        ww = torch.ones_like(ww) * -1
    grid = torch.cat([ff.unsqueeze(0), hh.unsqueeze(0), ww.unsqueeze(0)], dim=0).flatten(1)
    return torch.cat([grid, torch.full_like(grid[:1], t)], dim=0)


def _sequence_to_patches(
    patch_size: tuple[int, int, int],
    data: torch.Tensor,
    frames: int,
    height: int,
    width: int,
    batch_size: int,
) -> torch.Tensor:
    p_t, p_h, p_w = patch_size
    data = data.reshape(
        batch_size,
        frames // p_t,
        height // p_h,
        width // p_w,
        p_t,
        p_h,
        p_w,
        -1,
    )
    data = data.permute(0, 7, 1, 4, 2, 5, 3, 6)
    return data.flatten(6, 7).flatten(4, 5).flatten(2, 3)


class LingBotNativeRuntime:
    """Run the frozen reference action algorithm on CPU, CUDA or Ascend NPU.

    torch_npu is imported only when an NPU device is requested explicitly.
    Model loading and inference keep the reference call order and RNG timing so
    fixed inputs can be compared with the native M0 recording.
    """

    def __init__(
        self,
        checkpoint: str | os.PathLike[str],
        *,
        device: str = "cpu",
        dtype: str = "bfloat16",
        config: LingBotLiberoRuntimeConfig | None = None,
        attention_backend: str = "auto",
    ) -> None:
        self.checkpoint = Path(checkpoint)
        self.device = self._resolve_device(device)
        dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if dtype not in dtypes:
            raise ValueError(f"Unsupported LingBot runtime dtype: {dtype}")
        self.dtype = dtypes[dtype]
        self.config = config or LingBotLiberoRuntimeConfig()
        if attention_backend == "auto":
            attention_backend = "npu_reference" if self.device.type == "npu" else "torch"
        if attention_backend not in {"torch", "npu_reference"}:
            raise ValueError(f"Unsupported LingBot attention backend: {attention_backend}")
        if attention_backend == "npu_reference" and self.device.type != "npu":
            raise ValueError("The npu_reference attention backend requires an NPU device")
        self.attention_backend = attention_backend
        if attention_backend == "npu_reference":
            from vllm_omni.platforms.npu.models import lingbot_va as native_npu

            from . import native_model

            if not getattr(native_model.WanAttention.forward, "_lingbot_cann_fusion", False):
                # Preserve the M0 patch, including its Ascend950 fallback from
                # fused attention to the model's torch SDPA path.
                native_npu.install(native_model, rms=False, rope=True, attention=True)

        self.use_cfg = self.config.guidance_scale > 1 or self.config.action_guidance_scale > 1
        self.cache_name = "pos"
        self.frame_st_id = 0
        self.init_latent: torch.Tensor | None = None
        self.prompt_embeds: torch.Tensor | None = None
        self.negative_prompt_embeds: torch.Tensor | None = None
        self.action_mask: torch.Tensor | None = None
        self.actions_q01: torch.Tensor | None = None
        self.actions_q99: torch.Tensor | None = None
        self.vae: nn.Module | None = None
        self.streaming_vae: _StreamingVAE | None = None
        self.tokenizer: Any = None
        self.text_encoder: nn.Module | None = None
        self.transformer: WanTransformer3DModel | None = None
        self.scheduler = FlowMatchScheduler(shift=self.config.snr_shift, sigma_min=0.0, extra_one_step=True)
        self.action_scheduler = FlowMatchScheduler(
            shift=self.config.action_snr_shift, sigma_min=0.0, extra_one_step=True
        )
        self.scheduler.set_timesteps(1000, training=True)
        self.action_scheduler.set_timesteps(1000, training=True)
        self._loaded = False

    @staticmethod
    def _resolve_device(device: str) -> torch.device:
        resolved = torch.device(device)
        if resolved.type == "npu":
            import torch_npu  # noqa: F401

            if resolved.index is not None:
                torch.npu.set_device(resolved)
        return resolved

    def load(self) -> None:
        """Load the four reference components from an existing local checkpoint."""

        if self._loaded:
            return
        root = self.checkpoint
        for relative in ("vae", "tokenizer", "text_encoder", "transformer"):
            if not (root / relative).is_dir():
                raise FileNotFoundError(f"LingBot checkpoint component is missing: {root / relative}")

        from diffusers import AutoencoderKLWan
        from transformers import T5TokenizerFast, UMT5EncoderModel

        try:
            self.vae = (
                AutoencoderKLWan.from_pretrained(str(root / "vae"), torch_dtype=self.dtype, local_files_only=True)
                .to(self.device)
                .eval()
            )
            _bind_legacy_wan_rms_norm(self.vae)
            self.streaming_vae = _StreamingVAE(self.vae)
            self.tokenizer = T5TokenizerFast.from_pretrained(str(root / "tokenizer"), local_files_only=True)
            self.text_encoder = (
                UMT5EncoderModel.from_pretrained(
                    str(root / "text_encoder"),
                    torch_dtype=self.dtype,
                    # transformers 4.55 used by the M0 reference defaulted to eager
                    # attention; 5.19 defaults to sdpa, which changes bf16 rounding.
                    attn_implementation="eager",
                    local_files_only=True,
                )
                .to(self.device)
                .eval()
            )
            self.transformer = (
                WanTransformer3DModel.from_pretrained(
                    str(root / "transformer"),
                    torch_dtype=self.dtype,
                    # The reference constructor knows only torch/flashattn/flex.
                    # On NPU, native_npu.install replaces its attention forward.
                    attn_mode="torch",
                    local_files_only=True,
                )
                .to(self.device)
                .eval()
            )
        except Exception as exc:
            self.close()
            raise RuntimeError(f"Failed to load LingBot checkpoint from {root}: {exc}") from exc
        # The native service wraps the frozen transformer in FSDP with
        # MixedPrecisionPolicy(param_dtype=bfloat16). Diffusers otherwise keeps
        # selected modules (RMSNorm and time projections) in fp32 after loading
        # with torch_dtype. Cast parameters as the inference wrapper does while
        # leaving RoPE frequency buffers in their original precision.
        for parameter in self.transformer.parameters():
            if parameter.is_floating_point() and parameter.dtype != self.dtype:
                parameter.data = parameter.data.to(self.dtype)
        if any(parameter.requires_grad for parameter in self.transformer.parameters()):
            self.transformer.requires_grad_(False)
        _bind_legacy_attention_rms_norm(self.transformer)
        self._loaded = True

    def _require_loaded(self) -> None:
        if not self._loaded or self.transformer is None or self.vae is None or self.streaming_vae is None:
            raise RuntimeError("LingBot runtime is not loaded")
        if self.text_encoder is None or self.tokenizer is None:
            raise RuntimeError("LingBot text encoder is not loaded")

    @torch.no_grad()
    def reset(self, prompt: str, seed: int | None = None) -> None:
        self._require_loaded()
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("LingBot runtime requires a non-empty prompt")
        if seed is not None and type(seed) is not int:
            raise TypeError("LingBot reset seed must be an int or None")
        # The locked native wrapper seeds before the reset request enters the
        # reference server. No random operation may precede this block.
        if seed is not None:
            torch.manual_seed(seed)
            if self.device.type == "npu":
                torch.npu.manual_seed_all(seed)

        cfg = self.config
        self.frame_st_id = 0
        self.init_latent = None
        self.prompt_embeds = None
        self.negative_prompt_embeds = None
        self.transformer.clear_cache(self.cache_name)
        self.streaming_vae.clear_cache()
        self.latent_height = cfg.height // 16
        self.latent_width = cfg.width // 16 * len(cfg.camera_keys)
        patch = cfg.patch_size
        latent_tokens = (cfg.frame_chunk_size * self.latent_height * self.latent_width) // (
            patch[0] * patch[1] * patch[2]
        )
        action_tokens = cfg.frame_chunk_size * cfg.action_per_frame
        self.transformer.create_empty_cache(
            self.cache_name,
            cfg.attn_window,
            latent_tokens,
            action_tokens,
            dtype=self.dtype,
            device=self.device,
            batch_size=2 if self.use_cfg else 1,
        )
        self.action_mask = torch.zeros([cfg.action_dim], dtype=torch.bool, device=self.device)
        self.action_mask[list(cfg.used_action_channel_ids)] = True
        # Reference normalization runs on CPU float32 before moving action
        # inputs to the model device and again on CPU after denoising.
        self.actions_q01 = torch.tensor(cfg.action_q01, dtype=torch.float32).reshape(-1, 1, 1)
        self.actions_q99 = torch.tensor(cfg.action_q99, dtype=torch.float32).reshape(-1, 1, 1)
        self._encode_prompt(prompt)

    def _encode_prompt(self, prompt: str) -> None:
        from diffusers.pipelines.wan.pipeline_wan import prompt_clean

        def encode(text: str) -> torch.Tensor:
            cleaned = prompt_clean(text)
            inputs = self.tokenizer(
                [cleaned],
                padding="max_length",
                max_length=512,
                truncation=True,
                add_special_tokens=True,
                return_attention_mask=True,
                return_tensors="pt",
            )
            ids = inputs.input_ids.to(self.device)
            mask = inputs.attention_mask.to(self.device)
            seq_len = mask.gt(0).sum(dim=1).long()
            encoded = self.text_encoder(ids, mask).last_hidden_state.to(device=self.device, dtype=self.dtype)
            encoded = encoded[:, : int(seq_len[0])]
            return F.pad(encoded, (0, 0, 0, 512 - encoded.shape[1]))

        self.prompt_embeds = encode(prompt)
        if self.use_cfg:
            self.negative_prompt_embeds = encode("")
        else:
            self.negative_prompt_embeds = None

    @torch.no_grad()
    def infer_actions(self, observation: LingBotObservation) -> np.ndarray:
        self._require_loaded()
        batch = {
            self.config.camera_keys[0]: observation.agentview_rgb,
            self.config.camera_keys[1]: observation.eye_in_hand_rgb,
        }
        actions, _ = self._infer({"obs": [batch]}, frame_st_id=self.frame_st_id)
        return actions

    @torch.no_grad()
    def update_context(self, feedback: LingBotContextFeedback) -> None:
        self._require_loaded()
        frames = [
            {self.config.camera_keys[0]: obs.agentview_rgb, self.config.camera_keys[1]: obs.eye_in_hand_rgb}
            for obs in feedback.key_frames
        ]
        self._compute_kv_cache({"obs": frames, "state": feedback.state})

    @torch.no_grad()
    def _infer(self, obs: dict[str, Any], frame_st_id: int) -> tuple[np.ndarray, torch.Tensor]:
        cfg = self.config
        if frame_st_id == 0:
            init_latent = self._encode_obs(obs)
            if init_latent is None:
                raise RuntimeError("LingBot action generation requires an observation")
            self.init_latent = init_latent
        if self.init_latent is None:
            raise RuntimeError("LingBot action generation requires initial latents")

        latents = torch.randn(
            1,
            48,
            cfg.frame_chunk_size,
            self.latent_height,
            self.latent_width,
            device=self.device,
            dtype=self.dtype,
        )
        actions = torch.randn(
            1,
            cfg.action_dim,
            cfg.frame_chunk_size,
            cfg.action_per_frame,
            1,
            device=self.device,
            dtype=self.dtype,
        )
        self.scheduler.set_timesteps(cfg.num_inference_steps)
        self.action_scheduler.set_timesteps(cfg.action_num_inference_steps)
        timesteps = F.pad(self.scheduler.timesteps, (0, 1), mode="constant", value=0)
        if cfg.video_exec_step != -1:
            timesteps = timesteps[: cfg.video_exec_step]
        action_timesteps = F.pad(self.action_scheduler.timesteps, (0, 1), mode="constant", value=0)

        with torch.no_grad():
            for index, timestep in enumerate(timesteps):
                last_step = index == len(timesteps) - 1
                latent_cond = self.init_latent[:, :, 0:1].to(self.dtype) if frame_st_id == 0 else None
                inputs = self._prepare_input(
                    latents, None, timestep, timestep, latent_cond, None, frame_st_id=frame_st_id
                )
                prediction = self.transformer(
                    self._repeat_for_cfg(inputs["latent_res_lst"]),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=False,
                )
                if not last_step or cfg.video_exec_step != -1:
                    prediction = _sequence_to_patches(
                        cfg.patch_size,
                        prediction,
                        cfg.frame_chunk_size,
                        self.latent_height,
                        self.latent_width,
                        batch_size=2 if self.use_cfg else 1,
                    )
                    if cfg.guidance_scale > 1:
                        prediction = prediction[1:] + cfg.guidance_scale * (prediction[:1] - prediction[1:])
                    else:
                        prediction = prediction[:1]
                    latents = self.scheduler.step(prediction, timestep, latents, return_dict=False)
                if latent_cond is not None:
                    latents[:, :, 0:1] = latent_cond

            for index, timestep in enumerate(action_timesteps):
                last_step = index == len(action_timesteps) - 1
                action_cond = None
                if frame_st_id == 0:
                    action_cond = torch.zeros(
                        [1, cfg.action_dim, 1, cfg.action_per_frame, 1],
                        device=self.device,
                        dtype=self.dtype,
                    )
                inputs = self._prepare_input(
                    None, actions, timestep, timestep, None, action_cond, frame_st_id=frame_st_id
                )
                prediction = self.transformer(
                    self._repeat_for_cfg(inputs["action_res_lst"]),
                    update_cache=1 if last_step else 0,
                    cache_name=self.cache_name,
                    action_mode=True,
                )
                if not last_step:
                    # Preserve the reference 'b (f n) c -> b c f n 1' layout.
                    prediction = (
                        prediction.reshape(prediction.shape[0], cfg.frame_chunk_size, -1, prediction.shape[-1])
                        .permute(0, 3, 1, 2)
                        .unsqueeze(-1)
                    )
                    if cfg.action_guidance_scale > 1:
                        prediction = prediction[1:] + cfg.action_guidance_scale * (prediction[:1] - prediction[1:])
                    else:
                        prediction = prediction[:1]
                    actions = self.action_scheduler.step(prediction, timestep, actions, return_dict=False)
                if action_cond is not None:
                    actions[:, :, 0:1] = action_cond

        actions[:, ~self.action_mask] *= 0
        return self._postprocess_action(actions), latents

    def _prepare_input(
        self,
        latent_input: torch.Tensor | None,
        action_input: torch.Tensor | None,
        latent_t: torch.Tensor | float,
        action_t: torch.Tensor | float,
        latent_cond: torch.Tensor | None,
        action_cond: torch.Tensor | None,
        *,
        frame_st_id: int,
    ) -> dict[str, dict[str, Any]]:
        cfg = self.config
        patch = cfg.patch_size
        result: dict[str, dict[str, Any]] = {}
        if latent_input is not None:
            entry = {
                "noisy_latents": latent_input,
                "timesteps": torch.ones([latent_input.shape[2]], dtype=torch.float32, device=self.device) * latent_t,
                "grid_id": _mesh_id(
                    latent_input.shape[-3] // patch[0],
                    latent_input.shape[-2] // patch[1],
                    latent_input.shape[-1] // patch[2],
                    0,
                    1,
                    frame_st_id,
                ).to(self.device),
                "text_emb": self.prompt_embeds.to(self.dtype).clone(),
            }
            if latent_cond is not None:
                entry["noisy_latents"][:, :, 0:1] = latent_cond[:, :, 0:1]
                entry["timesteps"][0:1] *= 0
            result["latent_res_lst"] = entry
        if action_input is not None:
            entry = {
                "noisy_latents": action_input,
                "timesteps": torch.ones([action_input.shape[2]], dtype=torch.float32, device=self.device) * action_t,
                "grid_id": _mesh_id(
                    action_input.shape[-3],
                    action_input.shape[-2],
                    action_input.shape[-1],
                    1,
                    1,
                    frame_st_id,
                    action=True,
                ).to(self.device),
                "text_emb": self.prompt_embeds.to(self.dtype).clone(),
            }
            if action_cond is not None:
                entry["noisy_latents"][:, :, 0:1] = action_cond[:, :, 0:1]
                entry["timesteps"][0:1] *= 0
            entry["noisy_latents"][:, ~self.action_mask] *= 0
            result["action_res_lst"] = entry
        return result

    def _repeat_for_cfg(self, inputs: dict[str, Any]) -> dict[str, Any]:
        if self.use_cfg:
            inputs["noisy_latents"] = inputs["noisy_latents"].repeat(2, 1, 1, 1, 1)
            inputs["text_emb"] = torch.cat(
                [self.prompt_embeds.to(self.dtype).clone(), self.negative_prompt_embeds.to(self.dtype).clone()], dim=0
            )
            inputs["grid_id"] = inputs["grid_id"][None].repeat(2, 1, 1)
            inputs["timesteps"] = inputs["timesteps"][None].repeat(2, 1)
        else:
            # The reference always hands the transformer a leading batch
            # dimension, with or without classifier-free guidance.
            inputs["grid_id"] = inputs["grid_id"][None]
            inputs["timesteps"] = inputs["timesteps"][None]
        return inputs

    @torch.no_grad()
    def _encode_obs(self, obs: dict[str, Any]) -> torch.Tensor | None:
        images = obs["obs"]
        if not isinstance(images, list):
            images = [images]
        if not images:
            return None
        videos = []
        for key in self.config.camera_keys:
            video = torch.from_numpy(np.stack([frame[key] for frame in images])).float().permute(3, 0, 1, 2)
            video = F.interpolate(
                video, size=(self.config.height, self.config.width), mode="bilinear", align_corners=False
            ).unsqueeze(0)
            videos.append(video)
        videos = torch.cat(videos, dim=0) / 255.0 * 2.0 - 1.0
        vae_device = next(self.vae.parameters()).device
        encoded = self.streaming_vae.encode_chunk(videos.to(vae_device).to(self.dtype))
        mu, _logvar = torch.chunk(encoded, 2, dim=1)
        latents_mean = torch.tensor(self.vae.config.latents_mean).to(mu.device)
        latents_std = torch.tensor(self.vae.config.latents_std).to(mu.device)
        mu_norm = ((mu.float() - latents_mean.view(1, -1, 1, 1, 1)) * (1.0 / latents_std).view(1, -1, 1, 1, 1)).to(mu)
        return torch.cat(mu_norm.split(1, dim=0), dim=-1).to(self.device)

    def _preprocess_action(self, action: np.ndarray) -> torch.Tensor:
        cfg = self.config
        padded = F.pad(
            torch.from_numpy(action), [0, 0, 0, 0, 0, cfg.action_dim - action.shape[0]], mode="constant", value=0
        )
        inverse = [cfg.action_dim - len(cfg.used_action_channel_ids)] * cfg.action_dim
        for index, channel in enumerate(cfg.used_action_channel_ids):
            inverse[channel] = index
        padded = padded[inverse]
        normalized = (padded - self.actions_q01) / (self.actions_q99 - self.actions_q01 + 1e-6) * 2.0 - 1.0
        return normalized.unsqueeze(0).unsqueeze(-1)

    def _postprocess_action(self, action: torch.Tensor) -> np.ndarray:
        cfg = self.config
        action = action.cpu()[0, ..., 0]
        action = (action + 1) / 2 * (self.actions_q99 - self.actions_q01 + 1e-6) + self.actions_q01
        result = action.squeeze(0).detach().cpu().numpy()
        return result[list(cfg.used_action_channel_ids)]

    @torch.no_grad()
    def _compute_kv_cache(self, obs: dict[str, Any]) -> None:
        self.transformer.clear_pred_cache(self.cache_name)
        latent_input = self._encode_obs(obs)
        if self.frame_st_id == 0:
            if latent_input is None:
                latent_input = self.init_latent
            else:
                latent_input = torch.cat([self.init_latent, latent_input], dim=2)
        action_input = self._preprocess_action(obs["state"]).to(latent_input)
        inputs = self._prepare_input(latent_input, action_input, 0, 0, None, None, frame_st_id=self.frame_st_id)
        self.transformer(
            self._repeat_for_cfg(inputs["latent_res_lst"]),
            update_cache=2,
            cache_name=self.cache_name,
            action_mode=False,
        )
        self.transformer(
            self._repeat_for_cfg(inputs["action_res_lst"]),
            update_cache=2,
            cache_name=self.cache_name,
            action_mode=True,
        )
        self.frame_st_id += latent_input.shape[2]

    def close(self) -> None:
        """Release session state. Loaded weights stay resident for a later reset."""

        if self.transformer is not None:
            self.transformer.clear_cache(self.cache_name)
        if self.streaming_vae is not None:
            self.streaming_vae.clear_cache()
        self.init_latent = None
        self.prompt_embeds = None
        self.negative_prompt_embeds = None
        self.frame_st_id = 0
