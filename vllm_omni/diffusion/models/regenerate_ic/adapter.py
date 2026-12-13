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

from ..minimax_h3.fasth3 import MiniMaxH3WeightFusion, _ParamPatch, _resolve_native_target, _split_adapter_key

IC_UPSCALER_FILE = "latent_upsampler/minimax_h3_latent_upscaler_3d_conv_v1_bf16.safetensors"
IC_LORA_FILE = "lora/open_h3_regenerate_2k_ic_lora.safetensors"
IC_HYPERFLOW_FILE = "lora/minimax_h3_hyperflow_8step_v1.0.safetensors"
IC_SHARP_FILE = "lora/minimax_h3_lms_v1.0_r64.safetensors"
IC_SILENCE_FILE = "assets/silence_audio_124f.safetensors"
IC_RAW_SIGMAS = (1.0, 0.931506, 0.839236, 0.703462, 0.5, 0.296538, 0.160764, 0.068494, 0.0)


def ic_schedule(steps: int) -> DMD2SigmaSchedule:
    if steps not in (3, 4, 8):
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


class RegenerateICError(ValueError):
    """The IC bundle does not match the released transformer contract."""


def _read_lora_patches(path: Path, *, num_blocks: int, num_refiner_blocks: int) -> dict[str, _ParamPatch]:
    patches: dict[str, _ParamPatch] = {}
    blocks_seen: dict[str, set[int]] = {}
    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        metadata = checkpoint.metadata() or {}
        if metadata.get("format") != "lora":
            raise RegenerateICError(f"{path} is not a 'lora' artifact: {metadata.get('format')!r}")
        for name in checkpoint.keys():
            split = _split_adapter_key(name.removeprefix("transformer."))
            target = None if split is None or split[1] not in ("lora_a", "lora_b") else _resolve_native_target(split[0])
            if target is None:
                raise RegenerateICError(f"{path} has a tensor that names no H3 LoRA target: {name}")
            native_module, layout, block = target
            if block is not None:
                blocks_seen.setdefault(block[0], set()).add(block[1])
            patch = patches.setdefault(f"{native_module}.weight", _ParamPatch(layout=layout))
            a, b = patch.low_rank.get(layout, (None, None))
            tensor = checkpoint.get_tensor(name)
            patch.low_rank[layout] = (tensor, b) if split[1] == "lora_a" else (a, tensor)
    for native_param, patch in patches.items():
        for slot, (a, b) in patch.low_rank.items():
            if a is None or b is None or a.shape[0] != b.shape[1]:
                raise RegenerateICError(f"{path} has an unpaired LoRA factor for {native_param} slot {slot!r}")
    for prefix, count in (("blocks.", num_blocks), ("token_refiner.blocks.", num_refiner_blocks)):
        if blocks_seen.get(prefix, set()) != set(range(count)):
            raise RegenerateICError(
                f"{path} edits {len(blocks_seen.get(prefix, set()))} of the model's {count} {prefix}* blocks; "
                "it is not the IC LoRA for this checkpoint"
            )
    return patches


def _insert(patches: dict[str, _ParamPatch], module: str, a: torch.Tensor, b: torch.Tensor) -> None:
    endpoint = module.startswith("endpoint_time_embedder.")
    public = module.replace("endpoint_time_embedder.", "time_embedder.", 1) if endpoint else module
    target = _resolve_native_target(public)
    if target is None:
        raise RegenerateICError(f"Unknown IC/HyperFlow projection: {module}")
    name, layout, _ = target
    if endpoint:
        name = name.replace("time_embedder.", "hyperflow_endpoint.", 1)
    if a.ndim != 2 or b.ndim != 2 or a.shape[0] != b.shape[1]:
        raise RegenerateICError(f"Invalid IC/HyperFlow factors for {module}")
    patch = patches.setdefault(name + ".weight", _ParamPatch(layout=layout))
    if layout in patch.low_rank:
        raise RegenerateICError(f"Duplicate IC/HyperFlow projection: {module}")
    patch.low_rank[layout] = a, b


def _read_hyperflow(path: Path) -> tuple[dict[str, _ParamPatch], float]:
    patches: dict[str, _ParamPatch] = {}
    with safe_open(path, framework="pt", device="cpu") as f:
        metadata = f.metadata() or {}
        expected = {
            "hyperflow": "true",
            "hyperflow_version": "1.0",
            "hyperflow_video_shift": "12.0",
            "time_embedder_dtype": "fp32",
        }
        if any(metadata.get(k) != v for k, v in expected.items()):
            raise RegenerateICError("IC needs the released HyperFlow v1.0 FP32 time embedder")
        if json.loads(metadata.get("hyperflow_sigmas", "[]")) != list(IC_RAW_SIGMAS):
            raise RegenerateICError("Unsupported IC HyperFlow sigma grid")
        rank, alpha = int(metadata["lora_rank"]), float(metadata["lora_alpha"])
        gate = float(metadata["hyperflow_gate"])
        if rank != 256 or alpha != 256 or gate != 0.25:
            raise RegenerateICError("Invalid IC HyperFlow rank, alpha or gate")
        keys = set(f.keys())
        consumed = set()
        for key in sorted(keys):
            if not key.endswith(".lora_A.weight"):
                continue
            split = _split_adapter_key(key.removeprefix("transformer."))
            other = key.removesuffix(".lora_A.weight") + ".lora_B.weight"
            if split is None or other not in keys:
                raise RegenerateICError(f"Unpaired IC HyperFlow factor: {key}")
            a, b = f.get_tensor(key), f.get_tensor(other)
            if a.shape[0] != rank:
                raise RegenerateICError(f"Wrong IC HyperFlow rank: {key}")
            _insert(patches, split[0], a, b.float() * (alpha / rank))
            consumed.update((key, other))
        if keys != consumed:
            raise RegenerateICError("Unexpected IC HyperFlow tensors")
    required = {
        f"{root}.{linear}.weight"
        for root in ("time_embedder", "hyperflow_endpoint")
        for linear in ("proj_in", "proj_out")
    }
    if not required <= patches.keys():
        raise RegenerateICError("IC HyperFlow must carry both time embedders")
    return patches, gate


def _read_sharp(path: Path, *, blocks: int) -> dict[str, _ParamPatch]:
    patches: dict[str, _ParamPatch] = {}
    curves = set()
    with safe_open(path, framework="pt", device="cpu") as f:
        keys = set(f.keys())
        consumed = set()
        for key in sorted(keys):
            if not key.endswith(".lora_A.weight"):
                continue
            source = key.removeprefix("diffusion_model.").removesuffix(".lora_A.weight")
            other = key.removesuffix(".lora_A.weight") + ".lora_B.weight"
            if other not in keys:
                raise RegenerateICError(f"Unpaired LMS Sharp factor: {key}")
            a, b = f.get_tensor(key).float(), f.get_tensor(other).float()
            if a.ndim != 2 or b.ndim != 2 or a.shape[0] != 64 or b.shape[1] != 64:
                raise RegenerateICError(f"LMS Sharp requires paired rank-64 factors: {source}")
            consumed.update((key, other))
            if source.endswith(".adaln_proj.linear") and a.shape[1] == 8:
                index = source.removeprefix("blocks.").split(".", 1)[0]
                if not index.isdigit() or a.ndim != 2 or b.shape != (b.shape[0], a.shape[0]):
                    raise RegenerateICError(f"Invalid LMS Sharp curve branch: {source}")
                if bool(b.any()):
                    raise RegenerateICError("IC supports the released LMS Sharp with inert curve branches only")
                curves.add(int(index))
                continue
            module = source.replace("token_refiner.blocks.", "token_refiner.refiner_blocks.")
            if module.startswith("blocks."):
                module = "transformer_blocks." + module.removeprefix("blocks.")
            module = module.replace("final_layer.adaln_proj.linear", "norm_out.linear")
            if module.endswith(".attn.qkv_proj"):
                if b.shape[0] % 3:
                    raise RegenerateICError("LMS Sharp QKV must contain three complete projections")
                for part, value in zip(("q", "k", "v"), b.chunk(3), strict=True):
                    _insert(patches, module.removesuffix("qkv_proj") + "to_" + part, a, value)
            elif module.endswith(".mlp.fc1"):
                gate, up = b.chunk(2)
                _insert(patches, module.removesuffix(".mlp.fc1") + ".ff.net.0.proj", a, torch.cat((up, gate)))
            else:
                module = module.replace(".attn.out_proj", ".attn.to_out.0").replace(".mlp.fc2", ".ff.net.2")
                _insert(patches, module, a, b)
        if consumed != keys or curves != set(range(blocks)):
            raise RegenerateICError("IC LMS Sharp must contain all block curves and only paired factors")
    return patches


@dataclass
class MiniMaxH3RegenerateICAdapter:
    source: Path
    fusion: MiniMaxH3WeightFusion
    hyperflow: MiniMaxH3WeightFusion | None = None
    sharp: MiniMaxH3WeightFusion | None = None
    gate: float = 0.25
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
        patches, gate = _read_hyperflow(root / IC_HYPERFLOW_FILE)
        sharp = _read_sharp(root / IC_SHARP_FILE, blocks=num_blocks)
        ic = _read_lora_patches(root / IC_LORA_FILE, num_blocks=num_blocks, num_refiner_blocks=num_refiner_blocks)
        if sum(len(p.low_rank) for p in ic.values()) != 6 * (num_blocks + num_refiner_blocks):
            raise RegenerateICError("IC must cover all six projections of every block and token refiner")
        if any(
            a.shape[0] != 384 or b.shape[1] != 384 or a.dtype != torch.float32 or b.dtype != torch.float32
            for patch in ic.values()
            for a, b in patch.low_rank.values()
        ):
            raise RegenerateICError("IC requires the released FP32 rank-384 factors")
        ordinary = set(patches) - {
            name for name in patches if name.startswith(("time_embedder.", "hyperflow_endpoint."))
        }
        if ordinary != set(ic):
            raise RegenerateICError("HyperFlow and IC must cover the same transformer projections")
        return cls(
            source=root,
            fusion=MiniMaxH3WeightFusion(source=root / IC_LORA_FILE, patches=ic, head_dim=head_dim),
            hyperflow=MiniMaxH3WeightFusion(source=root / IC_HYPERFLOW_FILE, patches=patches, head_dim=head_dim),
            sharp=MiniMaxH3WeightFusion(source=root / IC_SHARP_FILE, patches=sharp, head_dim=head_dim),
            gate=gate,
        )

    def install(self, model) -> None:
        from ..minimax_h3.minimax_h3_transformer import MiniMaxH3TimeEmbedder

        device = next(model.time_embedder.parameters()).device
        model.hyperflow_endpoint = MiniMaxH3TimeEmbedder(model.arch, prefix="hyperflow_endpoint").to(device)
        model.hyperflow_gate = self.gate
        model._mark_missing_params_required()

    def apply(self, weights):
        assert self.hyperflow is not None and self.sharp is not None
        for name, value in weights:
            if name.startswith("time_embedder."):
                endpoint = name.replace("time_embedder.", "hyperflow_endpoint.", 1)
                yield endpoint, self.hyperflow.fuse(endpoint, value)
            yield name, self.fusion.fuse(name, self.sharp.fuse(name, self.hyperflow.fuse(name, value)))

    def validate_fully_applied(self, loaded=None) -> None:
        assert self.hyperflow is not None and self.sharp is not None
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
        if type(steps) is not int:
            raise OmniClientError("IC step count must be an integer")
        ic_schedule(steps)
        extra = sampling.extra_args or {}
        for key, expected in (("flow_shift", 12.0), ("sampler", "euler")):
            if extra.get(key, expected) != expected:
                raise OmniClientError(f"IC requires {key}={expected}")
        if extra.get("latent_refine") not in (None, False):
            raise OmniClientError("IC selects its own refinement schedule")
        return steps

    def schedule(self, steps: int) -> DMD2SigmaSchedule:
        return ic_schedule(steps)

    def silence_rows(self, *, num_frames: int, audio_t: int) -> torch.Tensor:
        from ..minimax_h3.packed_tokens import minimax_h3_pack_audio_latent

        if num_frames != 124:
            raise OmniClientError("The released IC silence latent requires 124 frames at 24 fps")
        with safe_open(self.source / IC_SILENCE_FILE, framework="pt", device="cpu") as f:
            audio = f.get_tensor("audio_latents")
        if audio.shape != (2, 32, audio_t):
            raise RegenerateICError("IC silence latent does not match the requested audio duration")
        return minimax_h3_pack_audio_latent(audio).float()
