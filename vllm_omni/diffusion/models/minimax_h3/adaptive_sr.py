# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request-mode two-stage Ref2VA sampler. No train-time or global LoRA mutation."""

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
from torch import nn

from vllm_omni.diffusion.sampler import ModelEvaluation

from . import hybrid_sr
from .latent_upscaler import MiniMaxH3LatentRefineSpec
from .packed_tokens import (
    minimax_h3_pack_audio_latent,
    minimax_h3_patchify_video_latent,
    minimax_h3_unpack_audio_tokens,
    minimax_h3_unpatchify_video_tokens,
)


def resolve_split(value, total, trained_lr):
    """Return the LR step count. An explicit split may redistribute the same Turbo budget."""
    if value is True:
        return trained_lr
    if not isinstance(value, dict) or value.keys() != {"lr_steps", "refine_steps"}:
        raise ValueError("adaptive_sr requires true or an object with lr_steps and refine_steps")
    lr, hr = value["lr_steps"], value["refine_steps"]
    if any(type(n) is not int or n < 1 for n in (lr, hr)) or lr + hr != total:
        raise ValueError(f"lr_steps and refine_steps must be positive integers summing to {total}")
    return lr


@dataclass(frozen=True)
class HighbandRefine(MiniMaxH3LatentRefineSpec):
    """Use the native refine schedule but only re-noise the video high band."""

    low_hw: tuple[int, int]

    def renoise_rows(self, init_latents, *, noise_video, noise_audio, sigma_video, sigma_audio):
        video, audio = init_latents
        t, h, w = video.shape[-3:]
        noise = minimax_h3_unpatchify_video_tokens(
            noise_video, latent_shape=(t, h // 2, w // 2, 24), patch_size=(1, 2, 2)
        ).to(video.device)
        audio_noise = minimax_h3_unpack_audio_tokens(noise_audio, audio_t=audio.shape[-1] * 2, audio_channel=2).to(
            audio.device
        )
        return (
            minimax_h3_patchify_video_latent(highband(video, noise, self.low_hw, sigma_video), patch_size=(1, 2, 2)),
            minimax_h3_pack_audio_latent((1 - sigma_audio) * audio + sigma_audio * audio_noise),
        )


def _basis(n, dtype):
    x = torch.arange(n, device="cpu", dtype=dtype)
    matrix = torch.cos((math.pi / n) * x[:, None] * (x[None, :] + 0.5)) * math.sqrt(2 / n)
    matrix[0] *= math.sqrt(0.5)
    return matrix


def paired_noise(high, low_hw):
    h, w = low_hw
    if high.dtype != torch.float32 or high.ndim != 5:
        raise ValueError("Expected FP32 BCTHW noise")
    if high.shape[-2:] == (h * 2, w * 2):
        return high.reshape(*high.shape[:-2], h, 2, w, 2).sum(dim=(4, 6)) / 2

    def project(lo, hi):
        if not 0 < lo <= hi <= 2 * lo:
            raise ValueError("SR scale must be between 1 and 2 on both axes")
        return (_basis(lo, torch.float64).T @ _basis(hi, torch.float64)[:lo]).float().to(high.device)

    return (project(h, high.shape[-2]) @ high) @ project(w, high.shape[-1]).T


def highband(video, noise, low_hw, sigma):
    if video.shape != noise.shape:
        raise ValueError("HR noise and bridge shapes differ")
    h, w = low_hw
    a, b = (_basis(n, torch.float32).to(video.device) for n in video.shape[-2:])
    coeff = (a @ (noise - video)) @ b.T
    coeff[..., :h, :w] = 0
    return video + sigma * ((a.T @ coeff) @ b)


def _residual(layer, x):
    features = torch.cat((x, torch.zeros_like(x)), 1).to(layer[0].weight.dtype)
    return x + layer(features).float()


def _student(parts, module, args, result):
    y = result[0] if isinstance(result, tuple) else result
    x = args[0].reshape(-1, args[0].shape[-1])
    chunks = y.reshape(-1, y.shape[-1]).split([b.shape[0] for a, b in parts], dim=-1)
    out = (
        torch.cat(
            [torch.addmm(chunk.to(a.dtype), x.to(a.dtype) @ a.T, b.T) for chunk, (a, b) in zip(chunks, parts)], dim=-1
        )
        .view_as(y)
        .to(y.dtype)
    )
    return (out, *result[1:]) if isinstance(result, tuple) else out


def student_weights(state, device, rank, *, attention_only=False):
    projections = {
        "attn.qkv_proj": (3, 5376, 7168),
        "attn.out_proj": (1, 7168, 5376),
        "mlp.fc1": (2, 5376, 14336),
        "mlp.fc2": (1, 14336, 5376),
        "adaln_proj.linear": (1, 2688, 96768),
    }
    if attention_only:
        projections = {k: v for k, v in projections.items() if k.startswith("attn.")}
    layers = {}
    for i in range(50):
        for name, (count, nin, nout) in projections.items():
            key = f"training_blocks.{i}.{name}"
            parts = []
            for j in range(count):
                a, b = (state[f"{key}.student_{suffix}.{j}"] for suffix in ("a", "b"))
                if a.shape != (rank, nin) or b.shape != (nout, rank):
                    raise ValueError(f"Incompatible student projection: {key}")
                parts.append((a.to(device, torch.bfloat16), b.to(device, torch.bfloat16)))
            layers[f"blocks.{i}.{name}"] = parts
    if len(state) != sum(2 * len(parts) for parts in layers.values()):
        raise ValueError("Unexpected student tensors")
    return layers


@contextmanager
def apply_student(transformer, weights):
    handles = []
    cache = getattr(transformer, "adaln_cache", None)
    if cache is not None:
        if cache.sidecar is not None:
            raise ValueError("Disable the AdaLN sidecar when switching students")
        cache.clear()
    try:
        for name, parts in weights.items():
            layer = transformer.get_submodule(name)
            handles.append(layer.register_forward_hook(partial(_student, parts)))
        yield
    finally:
        for handle in handles:
            handle.remove()
        if cache is not None:
            cache.clear()


def _adapter(state, name, conv, channels, device):
    weights = {k.split(".", 1)[1]: v for k, v in state.items() if k.startswith(name + ".")}
    hidden = weights["0.weight"].shape[0]
    layer = nn.Sequential(conv(2 * channels, hidden, 1), nn.SiLU(), conv(hidden, channels, 1))
    layer.load_state_dict(weights, strict=True)
    return layer.eval().requires_grad_(False).to(device=device, dtype=weights["0.weight"].dtype)


class PikaPreview:
    def __init__(self, path, device):
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        rank = state["training_blocks.0.attn.qkv_proj.student_a.0"].shape[0]
        self.weights = student_weights(state, device, rank, attention_only=True)

    def run(self, pipe, kwargs):
        t, h, w = (kwargs[k] for k in ("latent_t", "latent_h", "latent_w"))
        seed = kwargs["seed"]
        high = torch.randn((1, 24, t, 2 * h, 2 * w), generator=torch.Generator().manual_seed(seed), dtype=torch.float32)
        video = minimax_h3_patchify_video_latent(paired_noise(high.to(pipe.device), (h, w)), patch_size=(1, 2, 2))
        audio = torch.randn(
            (2 * kwargs["audio_t"], 32), generator=torch.Generator().manual_seed(seed), dtype=torch.float32
        )
        from vllm_omni.diffusion.layers.indexed_modulation import training_math

        with training_math(), apply_student(pipe._transformer_for_task("ref2va"), self.weights):
            return pipe.diffuse(
                **kwargs,
                request_context={
                    "precomputed_initial_noise": (video, audio),
                    "pika_sampler": PairedPikaSampler(t, h, w, kwargs["audio_t"]),
                },
            )


class PairedPikaSampler:
    def __init__(self, t, h, w, audio_t):
        self.shape = (1, 24, t, 2 * h, 2 * w)
        self.audio_t = audio_t
        base = torch.tensor([1.0, 0.75, 0.5, 0.25, 0.1, 0.04, 0.0], dtype=torch.float64)
        self.sigmas = tuple((k * base / (1 + (k - 1) * base)).float().tolist() for k in (12, 3))

    def sample(self, model, states, *, callback, step_context):
        (state,) = states
        generator = torch.Generator(device="cpu").manual_seed(127)
        for i in range(6):
            with step_context(states):
                sigmas = tuple(s[i] for s in state.sigmas)
                (clean,) = model([ModelEvaluation(state, state.latents, sigmas)])
                if i < 5:
                    high = torch.randn(self.shape, generator=generator, dtype=torch.float32)
                    low = paired_noise(high.to(clean[0].device), (self.shape[-2] // 2, self.shape[-1] // 2))
                    audio = torch.randn((2, 32, self.audio_t), generator=generator, dtype=torch.float32)
                    noise = (
                        minimax_h3_patchify_video_latent(low, patch_size=(1, 2, 2)),
                        minimax_h3_pack_audio_latent(audio),
                    )
                    clean = tuple(
                        (1 - s[i + 1]) * x + s[i + 1] * n.to(x.device)
                        for x, s, n in zip(clean, state.sigmas, noise, strict=True)
                    )
                state.latents = tuple(clean)
                state.step_index += 1
                callback(state)


class AdaptiveSR:
    """One immutable deployment bundle, loaded lazily on each SP rank."""

    def __init__(self, path, device, stats, turbo, allow_preview=False):
        data = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        cfg = data["config"]
        if data.get("contract") != "minimax-h3-sr-three-stage-v1" or not data.get("completed"):
            raise ValueError("Expected a completed FlashGen inference bundle")
        schedule = cfg["schedule"]
        self.lr_steps, total = schedule["lr_steps"], schedule["hr_steps"]
        if (
            any(type(schedule[k]) is not int for k in ("lr_steps", "hr_steps", "bridge_step"))
            or not 0 < self.lr_steps == schedule["bridge_step"] < total
            or (total, schedule["video_shift"], schedule["audio_shift"])
            != (turbo.denoise_steps, turbo.video_shift, turbo.audio_shift)
        ):
            raise ValueError("Bundle schedule must match the Turbo steps, shifts and LR/HR boundary")
        geometry = cfg["unified_lr"]
        if (geometry["height"], geometry["width"]) != (384, 672) or cfg["model"]["upscaler_type"] != "3d":
            raise ValueError("Requires unified384 with 3D upscaler")
        if cfg.get("sr_policy", hybrid_sr.POLICY) != hybrid_sr.POLICY:
            raise ValueError("Incompatible SR policy in deployment bundle")
        self.turbo = Path(cfg["model"]["turbo_lora"]).name
        if self.turbo != turbo.filename:
            raise ValueError("Wrong Turbo adapter for this bundle")
        self.preview = cfg["phase"] == "B" and data["objective"] == f"clean_hr{total}_lr{self.lr_steps}_joint"
        self.renoise_variant = cfg.get("renoise_variant", "highband")
        if self.renoise_variant not in ("highband", "fullband"):
            raise ValueError("Unknown adaptive SR renoise_variant")
        if cfg["phase"] == "C":
            expected = f"hr{total}_renoise_{self.renoise_variant}"
            if data["objective"] != expected or cfg.get("objective", expected) != expected:
                raise ValueError("C objective does not match the schedule and renoise_variant")
        elif not (self.preview and allow_preview is True):
            raise ValueError("C checkpoint required. B preview requires adaptive_sr_allow_preview=true")
        rank = cfg["model"]["lora_rank"]
        self.lr = student_weights(data["lr_lora"], device, rank)
        self.hr = {} if self.preview else student_weights(data["hr_lora"], device, rank)
        self.video = _adapter(data["adapter"], "video", nn.Conv3d, 24, device)
        self.audio = _adapter(data["adapter"], "audio", nn.Conv1d, 32, device)
        self.sr2d, self.sr = hybrid_sr.build_upscalers(data["sr"], stats, device)

    def bridge(self, video, audio, shape, requested_short):
        clean = hybrid_sr.upscale(self.sr2d, self.sr, video, shape, requested_short)
        return _residual(self.video, clean), _residual(self.audio, audio)

    def run(self, pipe, kwargs, low, cancel, *, requested_short, lr_steps):
        transformer = pipe._transformer_for_task("ref2va")
        h, w, t = (kwargs[k] for k in ("latent_h", "latent_w", "latent_t"))
        lh, lw = (dim // 16 for dim in low)
        video_rows, audio_rows = pipe._initial_noise(
            seed=kwargs["seed"], latent_t=t, latent_h=h, latent_w=w, audio_t=kwargs["audio_t"]
        )
        device_rows = video_rows.to(pipe.device)
        high = minimax_h3_unpatchify_video_tokens(
            device_rows, latent_shape=(t, h // 2, w // 2, 24), patch_size=(1, 2, 2)
        )
        initial = paired_noise(high, (lh, lw))
        del high
        lr = dict(kwargs, latent_h=lh, latent_w=lw, num_steps=lr_steps, pad_seq_len=None)
        with apply_student(transformer, self.lr):
            video, audio = pipe.diffuse(
                **lr,
                request_context={
                    "precomputed_initial_noise": (
                        minimax_h3_patchify_video_latent(initial, patch_size=(1, 2, 2)),
                        audio_rows,
                    )
                },
            )
        cancel()
        video, audio = self.bridge(video, audio, (t, h, w), requested_short)
        cancel()
        total = kwargs["num_steps"]
        strength = (total - lr_steps) / total
        refine: MiniMaxH3LatentRefineSpec
        if self.renoise_variant == "fullband":
            refine = MiniMaxH3LatentRefineSpec(strength=strength)
        else:
            video_rows = device_rows
            refine = HighbandRefine(strength=strength, low_hw=(lh, lw))
        with apply_student(transformer, self.hr):
            return pipe.diffuse(
                **kwargs,
                init_latents=(video, audio),
                refine=refine,
                request_context={"precomputed_initial_noise": (video_rows, audio_rows)},
            )
