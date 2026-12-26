# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from Pika-Labs/Pika-H3-Flex f961d7e (Apache-2.0), Copyright © 2026 Mellis, Inc.

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import regex as re
import torch

from vllm_omni.diffusion.sampler import RenoiseNoiseSource
from vllm_omni.model_executor.models.minimax_h3.long_video import resolve_long_video_mode

from .packed_tokens import minimax_h3_patchify_video_latent

if TYPE_CHECKING:
    from vllm_omni.diffusion.request import OmniDiffusionRequest
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

PIKA_BASE_REPO = "MiniMaxAI/MiniMax-H3"
PIKA_BASE_REVISION = "42ed227ee7df40d41602854ae760620d6eb651fe"
PIKA_KNOTS = (1000, 750, 500, 250, 100, 40, 0)
PIKA_VIDEO_SHIFT = 12.0
PIKA_AUDIO_SHIFT = 3.0
PIKA_RANK = 128
PIKA_ALPHA = 128
PIKA_TARGET_MODULES = ("to_q", "to_k", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2")
PIKA_NOISE_VERSION = "pika-flex-noise-v1"
PIKA_RENOISE_SEED_OFFSET = 1
PIKA_AUGMENTATION_SEED_OFFSET = 7919
PIKA_CONDITION_NOISE_AUG = 0.999
PIKA_NUMERICS_POLICY = {"ref2va": "fp32_conditioning_v1", "fl2va": "bf16_conditioning_v1"}
PIKA_REQUEST_TASKS = {"ref2va": frozenset({"ref2va"}), "fl2va": frozenset({"t2va"})}
PIKA_TIERS = (
    (480, 832 * 480),
    (544, 960 * 544),
    (768, 1344 * 768),
    (1088, 1920 * 1088),
    (1440, 2560 * 1440),
    (2176, 3840 * 2176),
)


def pika_sigmas(shift: float) -> list[float]:
    base = torch.tensor(PIKA_KNOTS, dtype=torch.float64) / 1000
    return (shift * base / (1 + (shift - 1) * base)).float().tolist()


def pika_reference_short_edge(height: int, width: int) -> int:
    return 1024 if min(height, width) <= 544 else 2048


def pika_tier(height: int, width: int) -> tuple[int, int]:
    return next((tier for tier in PIKA_TIERS if tier[0] >= min(height, width)), PIKA_TIERS[-1])


def pika_reference_sizing(height: int, width: int) -> tuple[int, tuple[int, int]]:
    return pika_reference_short_edge(height, width), pika_tier(height, width)


def describe_pika_sigmas() -> str:
    video, audio = pika_sigmas(PIKA_VIDEO_SHIFT), pika_sigmas(PIKA_AUDIO_SHIFT)
    return "video=" + ",".join(f"{s:.8f}" for s in video) + " audio=" + ",".join(f"{s:.8f}" for s in audio)


@dataclass(frozen=True)
class PikaSpec:
    task: str
    sha256: str
    release_id: str
    numerics_policy: str
    weights_path: str

    name: ClassVar[str] = "Pika H3 Flex"
    denoise_steps: ClassVar[int] = len(PIKA_KNOTS) - 1

    @property
    def conditioning_dtype(self) -> torch.dtype:
        return torch.float32 if self.numerics_policy == "fp32_conditioning_v1" else torch.bfloat16

    @property
    def base_schedule(self) -> tuple[float, ...]:
        return tuple(knot / 1000 for knot in PIKA_KNOTS)

    @property
    def video_sigmas(self) -> list[float]:
        return pika_sigmas(PIKA_VIDEO_SHIFT)

    @property
    def audio_sigmas(self) -> list[float]:
        return pika_sigmas(PIKA_AUDIO_SHIFT)

    def fill_request_defaults(self, request: OmniDiffusionRequest) -> OmniDiffusionRequest:
        if request.sampling_params.num_inference_steps is None:
            request.sampling_params.num_inference_steps = self.denoise_steps
        return request

    def check_request(self, sampling: OmniDiffusionSamplingParams, task: str) -> None:
        if task not in PIKA_REQUEST_TASKS[self.task]:
            if self.task == "fl2va" and task == "fl2va":
                raise ValueError(
                    f"{self.name} fl2va adapter: first/last-frame conditioning (Pika i2va / l2va / fl2va) is not "
                    "ported to vLLM-Omni yet; send task=t2va without images"
                )
            raise ValueError(f"{self.name} {self.task} adapter cannot serve task={task}")
        steps = sampling.num_inference_steps
        if steps is not None and int(steps) != self.denoise_steps:
            raise ValueError(
                f"{self.name} requires num_inference_steps={self.denoise_steps} (transformer forwards) or omitted, "
                f"got {steps}"
            )
        if sampling.timesteps is not None or sampling.sigmas is not None:
            raise ValueError(f"{self.name} samples its release knots; remove the request timesteps and sigmas")
        extra = sampling.extra_args or {}
        for key, value in (("flow_shift", PIKA_VIDEO_SHIFT), ("audio_flow_shift", PIKA_AUDIO_SHIFT)):
            raw = extra.get(key, value)
            try:
                ok = float(raw) == value
            except (TypeError, ValueError):
                ok = False
            if not ok:
                raise ValueError(f"{self.name} requires {key}={value:g} (or omitted), got {raw!r}")
        if extra.get("sampler") is not None:
            raise ValueError(f"{self.name} uses its own re-noising sampler; remove sampler={extra['sampler']!r}")
        if resolve_long_video_mode(extra, task) != "full" or extra.get("continuation_prompts") is not None:
            raise ValueError(
                f"{self.name} generates one window per request (no long_video_mode=continuation or "
                "continuation_prompts; send long_video_mode=full with long_video)"
            )
        if extra.get("continue_from") is not None:
            raise ValueError(f"{self.name} serves single requests; continue_from is not supported")
        if extra.get("audio_mode", "native") != "native":
            raise ValueError(f"{self.name} requires audio_mode=native")
        if extra.get("regenerate", False):
            raise ValueError(f"{self.name} does not support regenerate")
        if extra.get("keep_steps") is not None:
            raise ValueError(f"{self.name} does not support keep_steps")
        if extra.get("reference_resize_mode") is not None:
            raise ValueError(
                f"{self.name} sizes image references by its release rule; remove "
                f"reference_resize_mode={extra['reference_resize_mode']!r}"
            )
        if sampling.quality == "high":
            raise ValueError(f"{self.name} requires uncached denoising (Cache-DiT skips steps); use quality=lossless")
        if sampling.lora_request is not None:
            raise ValueError(f"{self.name} serves its startup adapter at scale 1; remove the request-level lora field")
        num_outputs = sampling.num_outputs_per_prompt
        if num_outputs is not None and (isinstance(num_outputs, bool) or num_outputs != 1):
            raise ValueError(
                f"{self.name} produces one output per request (num_outputs_per_prompt=1); "
                f"got {num_outputs!r}. Send one request per seed and do not use adjacent seeds"
            )


_PIKA_MODEL_FIELD = re.compile(rb'"model"\s*:\s*"pika-flex"')


def _require(manifest: Mapping[str, object], key: str, expected: object) -> None:
    if manifest.get(key) != expected:
        raise ValueError(f"Unsupported Pika manifest {key}: expected {expected!r}, got {manifest.get(key)!r}")


def read_pika_spec(path: str | Path) -> PikaSpec | None:
    path = Path(path)
    root = path if path.is_dir() else path.parent
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        if path.is_dir() and any((path / task / "manifest.json").is_file() for task in PIKA_NUMERICS_POLICY):
            raise ValueError("Select the Pika ref2va/ (or fl2va/) adapter directory, not the repository root")
        return None
    weights = root / "adapter.safetensors"
    try:
        raw = manifest_path.read_bytes()
    except FileNotFoundError:
        return None
    except OSError as exc:
        if weights.is_file():
            raise ValueError(f"Cannot read manifest.json next to adapter.safetensors: {manifest_path}: {exc}") from exc
        return None
    try:
        manifest = json.loads(raw.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        if weights.is_file() and _PIKA_MODEL_FIELD.search(raw):
            raise ValueError(f"Unreadable Pika manifest: {manifest_path}: {exc}") from exc
        return None
    if not isinstance(manifest, dict) or manifest.get("model") != "pika-flex":
        return None
    task = manifest.get("task")
    if task not in PIKA_NUMERICS_POLICY:
        raise ValueError(f"Unsupported Pika task: {task!r}")
    _require(manifest, "format_version", 1)
    _require(manifest, "release_id", f"pika-flex-{task}-v1")
    _require(manifest, "rank", PIKA_RANK)
    _require(manifest, "alpha", PIKA_ALPHA)
    _require(manifest, "trunk", "transformer_ref" if task == "ref2va" else "transformer")
    _require(manifest, "numerics_policy", PIKA_NUMERICS_POLICY[task])
    _require(manifest, "base", {"repo_id": PIKA_BASE_REPO, "revision": PIKA_BASE_REVISION})
    _require(
        manifest,
        "sampling",
        {
            "knots": list(PIKA_KNOTS),
            "video_shift": PIKA_VIDEO_SHIFT,
            "audio_shift": PIKA_AUDIO_SHIFT,
            "method": "renoise",
        },
    )
    _require(manifest, "target_modules", list(PIKA_TARGET_MODULES))
    digest = manifest.get("sha256", "")
    if not isinstance(digest, str) or len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError("Pika manifest must include a lowercase hex SHA-256 digest")
    if not path.is_dir() and path != weights:
        raise ValueError("A Pika manifest applies only to its sibling adapter.safetensors")
    if not weights.is_file():
        raise ValueError(f"Pika adapter weights not found: {weights}")
    return PikaSpec(
        task=task,
        sha256=digest,
        release_id=manifest["release_id"],
        numerics_policy=manifest["numerics_policy"],
        weights_path=str(weights),
    )


def read_startup_pika_spec(lora_path: str | list[str] | None) -> PikaSpec | None:
    if isinstance(lora_path, (list, tuple)):
        if len(lora_path) != 1:
            if any(read_pika_spec(path) is not None for path in lora_path):
                raise ValueError("Pika H3 Flex must be the only --lora-path adapter")
            return None
        lora_path = lora_path[0]
    return read_pika_spec(lora_path) if lora_path else None


def mismatched_base_revision(revision: str | None, model: str | None) -> str | None:
    served = revision
    if served is None and model:
        parts = Path(model).parts
        if "snapshots" in parts[:-1]:
            served = parts[parts.index("snapshots") + 1]
    if served is None or not 7 <= len(served) <= 40 or any(c not in "0123456789abcdef" for c in served.lower()):
        return None
    return None if PIKA_BASE_REVISION.startswith(served.lower()) else served


def verify_pika_weights(spec: PikaSpec) -> None:
    digest = hashlib.sha256()
    with open(spec.weights_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != spec.sha256:
        raise ValueError(f"Pika adapter checksum mismatch: {spec.weights_path}")


class PikaNoise(RenoiseNoiseSource):
    def __init__(
        self,
        *,
        seed: int,
        device: torch.device | str,
        latent_t: int,
        latent_h: int,
        latent_w: int,
        audio_t: int,
    ) -> None:
        self.seed = int(seed)
        self.device = torch.device(device)
        self.video_shape = (1, int(latent_t), 24, int(latent_h), int(latent_w))
        self.audio_shape = (1, int(audio_t), 64)
        self.initial = torch.Generator(device=self.device).manual_seed(self.seed)
        self.renoise = torch.Generator(device=self.device).manual_seed(self.seed + PIKA_RENOISE_SEED_OFFSET)
        self.augmentation = torch.Generator(device=self.device).manual_seed(self.seed + PIKA_AUGMENTATION_SEED_OFFSET)

    def video(self, generator: torch.Generator, shape: Sequence[int] | None = None) -> torch.Tensor:
        noise = torch.randn(
            tuple(shape or self.video_shape), generator=generator, device=self.device, dtype=torch.float32
        )
        return minimax_h3_patchify_video_latent(noise.permute(0, 2, 1, 3, 4), patch_size=(1, 2, 2))

    def audio(self, generator: torch.Generator) -> torch.Tensor:
        noise = torch.randn(self.audio_shape, generator=generator, device=self.device, dtype=torch.float32)
        steps = self.audio_shape[1]
        return noise.reshape(steps, 2, 32).permute(1, 0, 2).reshape(2 * steps, 32).contiguous()

    def initial_rows(self) -> tuple[torch.Tensor, torch.Tensor]:
        video = self.video(self.initial)
        audio = self.audio(self.initial)
        return video, audio

    def visual_anchor(
        self,
        rows: torch.Tensor,
        shapes: Sequence[Sequence[int]],
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        rows = rows.to(device=self.device, dtype=dtype).float()
        output = []
        offset = 0
        t = PIKA_CONDITION_NOISE_AUG
        for latent_t, latent_h, latent_w in shapes:
            noise = self.video(self.augmentation, (1, int(latent_t), 24, int(latent_h), int(latent_w)))
            count = int(noise.shape[0])
            output.append(t * rows[offset : offset + count] + (1.0 - t) * noise)
            offset += count
        if offset != int(rows.shape[0]):
            raise ValueError(
                f"Pika visual condition rows ({rows.shape[0]}) do not match their latent shapes ({offset})"
            )
        return torch.cat(output)

    def draw(self, step_index: int, like: Sequence[torch.Tensor | None]) -> tuple[torch.Tensor | None, ...]:
        if len(like) != 2:
            raise ValueError("Pika re-noising expects (video, audio) streams")
        out: list[torch.Tensor | None] = []
        for index, reference in enumerate(like):
            if reference is None:
                out.append(None)
                continue
            noise = self.video(self.renoise) if index == 0 else self.audio(self.renoise)
            if tuple(noise.shape) != tuple(reference.shape):
                raise ValueError(
                    f"Pika re-noise shape {tuple(noise.shape)} does not match the request rows {tuple(reference.shape)}"
                )
            out.append(noise.to(device=reference.device))
        return tuple(out)
