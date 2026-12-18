# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ref2VA and HyperFlow contracts of Open-H3-Regenerate-2K-IC."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import torch
from safetensors import safe_open

from vllm_omni.diffusion.offloader.config import DIT_COMPONENT, OffloadStrategy, resolve_offload
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule
from vllm_omni.errors import OmniClientError

from ..minimax_h3.fasth3 import MiniMaxH3WeightFusion, _ParamPatch, _resolve_native_target
from ..minimax_h3.regenerate import REGENERATE_UPSCALER_FILE as IC_UPSCALER_FILE
from ..minimax_h3.regenerate import MiniMaxH3RegenerateError as RegenerateICError
from ..minimax_h3.regenerate import _read_lora_patches

IC_LORA_FILE = "lora/open_h3_regenerate_2k_ic_lora.safetensors"
IC_HYPERFLOW_FILE = "lora/minimax_h3_hyperflow_8step_v1.0.safetensors"
IC_SHARP_FILE = "lora/minimax_h3_lms_v1.0_r64.safetensors"
IC_SILENCE_FILE = "assets/silence_audio_124f.safetensors"
IC_GATE = 0.25
IC_RAW_SIGMAS = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)


def ic_schedule(steps: int) -> DMD2SigmaSchedule:
    if type(steps) is not int or steps not in (3, 4, 8):
        raise OmniClientError("Regenerate-2K-IC requires 3 (up3), 4 (up4), or 8 (hf8) steps")
    return DMD2SigmaSchedule.from_positions(IC_RAW_SIGMAS[-steps - 1 :])


def ic_shifted_sigmas(steps: int) -> list[float]:
    raw = torch.tensor(ic_schedule(steps).base_schedule, dtype=torch.float32)
    return (12.0 * raw / (1.0 + 11.0 * raw)).tolist()


def ic_initial_noise(reference: torch.Tensor, *, rows: int, seed: int, device: torch.device):
    generator = torch.Generator(device=device).manual_seed(seed % (1 << 62))
    reference = reference.to(device=device, dtype=torch.float32)
    anchor = 0.999 * reference + 0.001 * torch.randn(reference.shape, generator=generator, device=device)
    target = torch.randn((1, rows, 96), generator=generator, device=device, dtype=torch.float32)
    return anchor, target[0]


def _read_factors(path: Path, rank: int):
    """The two auxiliary adapters ship only A/B pairs at unit scale."""
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        modules = {key.removesuffix(".lora_A.weight") for key in keys if key.endswith(".lora_A.weight")}
        if keys != {f"{name}.lora_{side}.weight" for name in modules for side in "AB"}:
            raise RegenerateICError(f"Expected paired LoRA factors in {path}")
        for name in sorted(modules):
            a, b = (f.get_tensor(f"{name}.lora_{side}.weight") for side in "AB")
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != rank or b.shape[1] != rank:
                raise RegenerateICError(f"Invalid rank-{rank} LoRA factors for {name}")
            yield name, a, b


def _read_hyperflow(path: Path, ic: dict[str, _ParamPatch]) -> dict[str, _ParamPatch]:
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
    expected = {
        "hyperflow": "true",
        "hyperflow_version": "1.0",
        "hyperflow_video_shift": "12.0",
        "time_embedder_dtype": "fp32",
        "lora_rank": "256",
    }
    if (
        not expected.items() <= meta.items()
        or float(meta.get("lora_alpha", 0)) != 256
        or float(meta.get("hyperflow_gate", 0)) != IC_GATE
        or json.loads(meta.get("hyperflow_sigmas", "[]")) != list(IC_RAW_SIGMAS)
    ):
        raise RegenerateICError("IC requires the released HyperFlow v1.0 grid, gate and rank-256 weights")
    patches: dict[str, _ParamPatch] = {}
    for name, a, b in _read_factors(path, 256):
        module = name.removeprefix("transformer.")
        endpoint = module.startswith("endpoint_time_embedder.")
        target = _resolve_native_target(module.removeprefix("endpoint_") if endpoint else module)
        if target is None:
            raise RegenerateICError(f"Unknown HyperFlow projection: {name}")
        native, layout, _ = target
        if endpoint:
            native = native.replace("time_embedder.", "hyperflow_endpoint.")
        patch = patches.setdefault(native + ".weight", _ParamPatch(layout=layout))
        if layout in patch.low_rank:
            raise RegenerateICError(f"Duplicate HyperFlow projection: {name}")
        patch.low_rank[layout] = a, b
    times = {
        f"{root}.{proj}.weight" for root in ("time_embedder", "hyperflow_endpoint") for proj in ("proj_in", "proj_out")
    }
    if patches.keys() != ic.keys() | times or any(
        patches[k].low_rank.keys() != v.low_rank.keys() for k, v in ic.items()
    ):
        raise RegenerateICError("HyperFlow must cover the IC projections and both time embedders")
    return patches


def _read_sharp(path: Path, ic: dict[str, _ParamPatch], blocks: int) -> dict[str, _ParamPatch]:
    """Sharp stores gate-first FC1 in native layout and QKV as three contiguous projections."""
    patches = {}
    curves = {f"blocks.{i}.adaln_proj.linear" for i in range(blocks)}
    for name, a, b in _read_factors(path, 64):
        module = name.removeprefix("diffusion_model.")
        key = module + ".weight"
        if module in curves:
            if a.shape[1] != 8 or bool(b.any()):
                raise RegenerateICError("IC requires inert 8-D LMS Sharp curve branches")
            curves.remove(module)
        elif key not in ic or key in patches:
            raise RegenerateICError(f"Unknown or duplicate LMS Sharp projection: {name}")
        elif module.endswith(".attn.qkv_proj"):
            if b.shape[0] % 3:
                raise RegenerateICError("LMS Sharp QKV must contain three complete projections")
            patches[key] = _ParamPatch(
                {slot: (a, part) for slot, part in zip("qkv", b.chunk(3), strict=True)}, layout="q"
            )
        else:
            patches[key] = _ParamPatch({"plain": (a, b)})
    if curves:
        raise RegenerateICError("IC LMS Sharp must contain all block curves")
    return patches


@dataclass
class MiniMaxH3RegenerateICAdapter:
    source: Path
    fusion: MiniMaxH3WeightFusion
    hyperflow: MiniMaxH3WeightFusion
    sharp: MiniMaxH3WeightFusion
    schedule = staticmethod(ic_schedule)
    video_shift: ClassVar[float] = 12.0

    @property
    def upscaler_path(self) -> Path:
        return self.source / IC_UPSCALER_FILE

    @classmethod
    def from_path(cls, path, *, head_dim: int, num_blocks: int, num_refiner_blocks: int):
        root = Path(path)
        if not (root / IC_LORA_FILE).is_file():
            return None
        config = json.loads((root / "config.json").read_text())
        if config.get("name") != "Open-H3-Regenerate-2K-IC" or config.get("base_component") != "transformer_ref":
            raise RegenerateICError("IC bundle must identify the original Ref2VA transformer")
        if not (root / IC_UPSCALER_FILE).is_file() or not (root / IC_SILENCE_FILE).is_file():
            raise RegenerateICError("IC bundle needs its latent upscaler and released silence latent")
        ic = _read_lora_patches(root / IC_LORA_FILE, num_blocks=num_blocks, num_refiner_blocks=num_refiner_blocks)
        if sum(len(p.low_rank) for p in ic.values()) != 6 * (num_blocks + num_refiner_blocks):
            raise RegenerateICError("IC must cover all six projections of every block and token refiner")
        if any(
            a.shape[0] != 384 or b.shape[1] != 384 or a.dtype != torch.float32 or b.dtype != torch.float32
            for patch in ic.values()
            for a, b in patch.low_rank.values()
        ):
            raise RegenerateICError("IC requires the released FP32 rank-384 factors")
        patches = _read_hyperflow(root / IC_HYPERFLOW_FILE, ic)
        sharp = _read_sharp(root / IC_SHARP_FILE, ic, num_blocks)
        return cls(
            source=root,
            fusion=MiniMaxH3WeightFusion(source=root / IC_LORA_FILE, patches=ic, head_dim=head_dim),
            hyperflow=MiniMaxH3WeightFusion(source=root / IC_HYPERFLOW_FILE, patches=patches, head_dim=head_dim),
            sharp=MiniMaxH3WeightFusion(source=root / IC_SHARP_FILE, patches=sharp, head_dim=head_dim),
        )

    def install(self, model) -> None:
        from ..minimax_h3.minimax_h3_transformer import MiniMaxH3TimeEmbedder

        device = next(model.time_embedder.parameters()).device
        model.hyperflow_endpoint = MiniMaxH3TimeEmbedder(model.arch, prefix="hyperflow_endpoint").to(device)
        model.hyperflow_gate = IC_GATE
        model._mark_missing_params_required()

    @staticmethod
    def _with_endpoint(weights):
        """Start both time embedders from the original base weights and biases."""
        for name, value in weights:
            if name.startswith("time_embedder."):
                yield name.replace("time_embedder.", "hyperflow_endpoint.", 1), value
            yield name, value

    def apply(self, weights):
        """Round back to the checkpoint dtype after each adapter, in release order."""
        stream = self.hyperflow.apply(self._with_endpoint(weights))
        return self.fusion.apply(self.sharp.apply(stream))

    def validate_fully_applied(self, loaded=None) -> None:
        required = {
            f"hyperflow_endpoint.{linear}.{kind}" for linear in ("proj_in", "proj_out") for kind in ("weight", "bias")
        }
        if loaded is not None and not required <= set(loaded):
            raise RegenerateICError("IC endpoint time embedder did not receive all original base tensors")
        for fusion in (self.hyperflow, self.sharp, self.fusion):
            fusion.validate_fully_applied(loaded)

    def check_serving_contract(self, *, partition: str, od_config) -> None:
        if partition != "ref2va":
            raise ValueError("Regenerate-2K-IC needs --task-type ref2va")
        offload = resolve_offload(od_config)
        if offload.strategy is not OffloadStrategy.NONE and offload.offloads(DIT_COMPONENT):
            raise ValueError("IC fuses the DiT weights at load time and cannot offload the DiT")
        cache_backend = str(od_config.cache_backend or "none").lower()
        if cache_backend not in ("none", "cache_dit"):
            raise ValueError(f"IC requires uncached denoising; serve without --cache-backend {cache_backend}")
        if od_config.step_execution or od_config.quantization_config is not None or not od_config.enforce_eager:
            raise ValueError("IC currently requires eager unquantized request execution")

    def check_request(self, sampling) -> int:
        if sampling.lora_request is not None or sampling.lora_scale != 1.0:
            raise OmniClientError("IC bundles its released adapters at scale 1; remove the LoRA override")
        if any(getattr(sampling, key, None) is not None for key in ("timesteps", "sigmas")):
            raise OmniClientError("IC uses the released HyperFlow grid; custom timesteps/sigmas are unsupported")
        if any(getattr(sampling, key, None) not in (None, 1.0) for key in ("guidance_scale", "true_cfg_scale")):
            raise OmniClientError("IC requires CFG 1")
        steps = sampling.num_inference_steps if sampling.num_inference_steps is not None else 3
        ic_schedule(steps)
        extra = sampling.extra_args or {}
        for key, expected in (("flow_shift", 12.0), ("sampler", "euler")):
            if extra.get(key, expected) != expected:
                raise OmniClientError(f"IC requires {key}={expected}")
        if extra.get("latent_refine") not in (None, False):
            raise OmniClientError("IC selects its own refinement schedule")
        return steps

    def silence_rows(self, *, num_frames: int, audio_t: int) -> torch.Tensor:
        from ..minimax_h3.packed_tokens import minimax_h3_pack_audio_latent

        if num_frames != 124:
            raise OmniClientError("The released IC silence latent requires 124 frames at 24 fps")
        with safe_open(self.source / IC_SILENCE_FILE, framework="pt", device="cpu") as f:
            audio = f.get_tensor("audio_latents")
        if audio.shape != (2, 32, audio_t):
            raise RegenerateICError("IC silence latent does not match the requested audio duration")
        return minimax_h3_pack_audio_latent(audio).float()
