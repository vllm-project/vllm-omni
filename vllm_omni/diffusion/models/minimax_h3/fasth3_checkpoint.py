# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sampling contract for FastVideo FastH3 full checkpoints."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch

from vllm_omni.diffusion.attention.ops.block_sparse import require_fastvideo_sparse, resolve_block_sparse_provider
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

from .fasth3 import FASTH3_BASE_MODEL, _resolve_dit_attention_backend, _resolve_dit_attention_spec
from .variant import FASTH3_OMNI, FASTH3_V2, H3Variant

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import AttentionSpec, OmniDiffusionConfig
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

FASTH3_V2_MODEL_ID = "FastVideo/FastVideo-FastH3-8-Step-V2"
FASTH3_V2_BASE_SCHEDULE = DMD2SigmaSchedule.from_positions((0.999, 0.874, 0.749, 0.624, 0.5, 0.375, 0.25, 0.125, 0.0))
# The public V2 export omits provenance.json. This is the Omni adapter's native
# VAE compatibility pin, not a claim about the release's training provenance.
FASTH3_V2_NATIVE_VAE_REVISION = "9bfb6693f2cf6de171db46d1aa586f67d773a1da"
# H3 builds its attention operands in BF16 whatever --dtype is: the DiT builds its hidden stream in BF16, and every
# op on the way to attention keeps that dtype. The runtime resolves the sparse provider with the query dtype, so the
# startup checks use BF16 too.
_H3_ATTENTION_DTYPE = torch.bfloat16


def _scheduled_vsa_specs(od_config: OmniDiffusionConfig) -> list[tuple[str, AttentionSpec]]:
    """The self-attention spec of each schedule profile that selects FASTVIDEO_VSA, with its name."""
    schedule = getattr(od_config, "diffusion_attention_schedule", None)
    if schedule is None:
        return []
    specs = []
    for name, profile in schedule.profiles.items():
        spec, _ = profile.resolve_with_source("minimax_h3.dit", "self")
        if spec is not None and spec.backend.upper() == "FASTVIDEO_VSA":
            specs.append((name, spec))
    return specs


def _resolve_vsa_provider(spec: AttentionSpec, dtype: torch.dtype, tile_size: int) -> None:
    """Resolve the sparse provider and precision ``spec`` runs with on this worker's device and tile."""
    provider = resolve_block_sparse_provider(
        spec.fastvideo_vsa_provider,
        spec.fastvideo_vsa_precision,
        get_local_device(),
        dtype,
        128,
        block_size=tile_size,
    )
    if provider == "fastvideo" and tile_size == 64:
        # At tile64 the resolver returns fastvideo unchecked when it is explicit or when auto runs off CUDA;
        # the attention step imports this kernel.
        require_fastvideo_sparse()


def check_base_vsa_provider(spec: AttentionSpec | None, *, name: str, tile_size: int) -> None:
    """Resolve the DiT's base VSA provider on this worker's device and tile.

    H3 skips warm-up, so a provider the device can't run would otherwise fail the first request.
    """
    if spec is None or str(spec.backend).upper() != "FASTVIDEO_VSA":
        return
    try:
        _resolve_vsa_provider(spec, _H3_ATTENTION_DTYPE, tile_size)
    except (ImportError, ValueError) as exc:
        raise ValueError(f"{name} cannot run its base attention: {exc}") from exc


def check_scheduled_vsa_providers(od_config: OmniDiffusionConfig, *, name: str, tile_size: int) -> None:
    """Resolve each scheduled VSA profile on this worker's device and tile.

    H3 skips warm-up, so a profile the device can't run would otherwise fail on the first step that selects it,
    after the server has started.
    """
    for profile, spec in _scheduled_vsa_specs(od_config):
        try:
            _resolve_vsa_provider(spec, _H3_ATTENTION_DTYPE, tile_size)
        except (ImportError, ValueError) as exc:
            raise ValueError(f"{name} cannot run attention schedule profile {profile!r}: {exc}") from exc


@dataclass(frozen=True)
class FastH3CheckpointSpec:
    """The full V2 release has its own schedule and trained attention policy.

    This is independent of ``FastH3WeightFusion``: the released weights already
    contain the entire student, including its learned compression gates.
    """

    name: ClassVar[str] = "FastH3 V2"
    variant: ClassVar[H3Variant] = FASTH3_V2
    partition: ClassVar[str] = "fl2va"
    transformer_component: ClassVar[str] = "transformer"
    video_shift: ClassVar[float] = 10.0
    vsa_tile_size: ClassVar[int] = 64
    vsa_ref_policy: ClassVar[str | None] = None
    vsa_ref_keep_rate: ClassVar[float | None] = None
    # The V2 student's VSA gates were trained without adapters; Omni takes ordinary ones.
    accepts_request_lora: ClassVar[bool] = False
    vsa_sparsity: float = 0.8

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object]) -> FastH3CheckpointSpec:
        """Validate the release's own fastvideo_inference.json."""
        if metadata.get("model_type") == "ref2va":
            return FastH3OmniCheckpointSpec.from_metadata(metadata)
        required = {
            "model_id": FASTH3_V2_MODEL_ID,
            "schema_version": "fasth3-inference-contract-v1",
            "dmd_denoising_steps": [999, 874, 749, 624, 500, 375, 250, 125],
            "transformer_forwards": 8,
            "video_scheduler_shift": 10.0,
            "audio_scheduler_shift": 3.0,
            "guidance_scale": 1.0,
            "attention_backend": "VIDEO_SPARSE_ATTN_H3",
            "vsa_sparsity": 0.8,
            "vsa_tile_size": 64,
            "task": "t2av",
        }
        for key, expected in required.items():
            if metadata.get(key) != expected:
                raise ValueError(f"unsupported FastH3 contract: {key}={metadata.get(key)!r}, expected {expected!r}")
        return cls()

    def release_metadata(self) -> dict[str, object]:
        """Express the sampling policy in the existing H3 pipeline schema."""
        return {
            "partition": "fl2va",
            "tasks": ["t2va"],
            "sigma_shift_scales": {"video": 10.0, "audio": 3.0},
            "base_schedule": list(FASTH3_V2_BASE_SCHEDULE.base_schedule),
        }

    def _native_vae_revision(self, model_root: Path) -> str:
        """Honor an explicit provenance pin, else the adapter's compatibility pin."""
        revision = FASTH3_V2_NATIVE_VAE_REVISION
        provenance_path = model_root / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            base = provenance.get("base_model", "")
            prefix = f"hf://{FASTH3_BASE_MODEL}@"
            if not isinstance(base, str) or not base.startswith(prefix) or not base[len(prefix) :]:
                raise ValueError(f"{self.name} provenance must pin a MiniMaxAI/MiniMax-H3 base revision")
            revision = base[len(prefix) :]
        return revision

    def resolve_native_vaes(self, model_root: Path, *, load_vaes: bool = True) -> Path:
        """Reuse the frozen base VAEs with Omni's native tiled/parallel runtime.

        Only VAE components are fetched; the student and text encoder come
        directly from the FastVideo release. Honor an explicit provenance pin;
        public V2 exports without that file use the adapter's compatibility pin.
        A worker that loads neither VAE skips this fetch altogether.
        """
        if not load_vaes:
            return model_root
        revision = self._native_vae_revision(model_root)
        return (
            Path(
                download_weights_from_hf_specific(
                    model_name_or_path=FASTH3_BASE_MODEL,
                    cache_dir=None,
                    allow_patterns=["FL2VA/video_vae/**", "FL2VA/audio_vae/**"],
                    revision=revision,
                    require_all=True,
                )
            )
            / "FL2VA"
        )

    def resolve_native_vae_config(self, model_root: Path) -> Path:
        """Fetch only the native video VAE config needed by the upscaler stats.

        An external-decode worker never downloads the VAE weights, but a
        configured latent upscaler still normalizes with the VAE's per-channel
        statistics. Keep that dependency to the single config file so FastH3
        releases that do not ship the VAE locally still start.
        """
        return (
            Path(
                download_weights_from_hf_specific(
                    model_name_or_path=FASTH3_BASE_MODEL,
                    cache_dir=None,
                    allow_patterns=["FL2VA/video_vae/config.json"],
                    revision=self._native_vae_revision(model_root),
                    require_all=True,
                )
            )
            / "FL2VA"
            / "video_vae"
        )

    def check_serving_contract(self, *, partition: str, od_config: OmniDiffusionConfig) -> None:
        if partition != self.partition:
            raise ValueError(f"{self.name} requires --task-type {self.partition}")
        if getattr(od_config, "lora_path", None):
            raise ValueError(f"{self.name} is a full checkpoint; additional LoRA adapters are unsupported")
        attention = _resolve_dit_attention_spec(od_config)
        if _resolve_dit_attention_backend(od_config) != "FASTVIDEO_VSA":
            raise ValueError(f"{self.name} requires --diffusion-attention-backend FASTVIDEO_VSA")
        if getattr(attention, "fastvideo_vsa_topk", None) is not None:
            raise ValueError(
                f"{self.name} pins VSA sparsity={self.vsa_sparsity}; remove the fixed fastvideo_vsa_topk override"
            )
        parallel = getattr(od_config, "parallel_config", None)
        if any(int(getattr(parallel, key, 1) or 1) != 1 for key in ("ring_degree", "allgather_degree")):
            raise ValueError(f"{self.name} supports local attention or pure Ulysses sequence parallelism")
        check_base_vsa_provider(attention, name=self.name, tile_size=self.vsa_tile_size)
        for name, spec in _scheduled_vsa_specs(od_config):
            if spec.fastvideo_vsa_topk is not None:
                raise ValueError(
                    f"{self.name} pins VSA sparsity={self.vsa_sparsity}; remove the fixed fastvideo_vsa_topk "
                    f"override from attention schedule profile {name!r}"
                )
        check_scheduled_vsa_providers(od_config, name=self.name, tile_size=self.vsa_tile_size)

    def check_request(self, sampling: OmniDiffusionSamplingParams, *, step_execution: bool = False) -> None:
        if step_execution:
            # StepScheduler admits requests before the pipeline hook runs and
            # derives its lifetime from these fields.  The pinned schedule must
            # therefore be explicit and cannot be overridden by custom arrays.
            if sampling.num_inference_steps != FASTH3_V2_BASE_SCHEDULE.num_inference_steps:
                raise OmniClientError(f"{self.name} step execution requires num_inference_steps=8")
            if sampling.timesteps is not None or sampling.sigmas is not None:
                raise OmniClientError(f"{self.name} step execution does not support custom timesteps or sigmas")
        if sampling.timesteps is not None or sampling.sigmas is not None:
            raise OmniClientError(f"{self.name} does not support custom timesteps or sigmas")
        if sampling.lora_request is not None and not self.accepts_request_lora:
            raise OmniClientError(f"{self.name} does not support per-request LoRA adapters")
        steps = sampling.num_inference_steps
        if steps is not None and steps != FASTH3_V2_BASE_SCHEDULE.num_inference_steps:
            raise OmniClientError(f"{self.name} requires num_inference_steps=8 (nine sigma points), or omitted")
        extra = sampling.extra_args or {}
        for key, expected in (("flow_shift", self.video_shift), ("audio_flow_shift", 3.0)):
            try:
                value = float(extra.get(key, expected))
            except (TypeError, ValueError) as exc:
                raise OmniClientError(f"{self.name} requires {key}={expected:g}") from exc
            if not math.isclose(value, expected):
                raise OmniClientError(f"{self.name} requires {key}={expected:g}, got {value:g}")
        if sampling.guidance_scale is not None and sampling.guidance_scale != 1.0:
            raise OmniClientError(f"{self.name} requires guidance_scale=1")


@dataclass(frozen=True)
class FastH3OmniCheckpointSpec(FastH3CheckpointSpec):
    """Ref2VA PDD release, with frozen components from a pinned native base."""

    name: ClassVar[str] = "FastH3 Omni"
    variant: ClassVar[H3Variant] = FASTH3_OMNI
    partition: ClassVar[str] = "ref2va"
    transformer_component: ClassVar[str] = "transformer_ref"
    video_shift: ClassVar[float] = 12.0
    vsa_tile_size: ClassVar[int] = 128
    vsa_ref_policy: ClassVar[str] = "p2_multi_region"
    vsa_ref_keep_rate: ClassVar[float] = 0.1
    accepts_request_lora: ClassVar[bool] = True
    vsa_sparsity: float = 0.9
    base_revision: str = ""

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object]) -> FastH3OmniCheckpointSpec:
        from vllm_omni.model_executor.models.minimax_h3.checkpoint import fasth3_base_revision

        required = {
            "schema_version": "fasth3-inference-contract-v1",
            "model_type": "ref2va",
            "transformer_component": "transformer_ref",
            "conditioning": "fixed_ordered_references_target_only_flow",
            "pdd_steps": 32,
            "pdd_step_indices": list(range(0, 33, 4)),
            "grid_max_t": 0.999,
            "num_inference_steps": 8,
            "transformer_forwards": 8,
            "video_scheduler_shift": 12.0,
            "audio_scheduler_shift": 3.0,
            "guidance_scale": 1.0,
            "attention_backend": "VIDEO_SPARSE_ATTN_H3",
            "vsa_sparsity": 0.9,
            "vsa_tile_size": 128,
            "vsa_ref_keep_rate": 0.1,
            "vsa_ref_policy": "p2_multi_region",
        }
        for key, expected in required.items():
            if metadata.get(key) != expected:
                raise ValueError(
                    f"unsupported FastH3 Omni contract: {key}={metadata.get(key)!r}, expected {expected!r}"
                )
        return cls(base_revision=fasth3_base_revision(metadata))

    def release_metadata(self) -> dict[str, object]:
        # Used for admission/step counts only; the PDD sampler applies its own
        # 0.999-fixed-point shift, rather than DMD2SigmaSchedule.shifted_sigmas.
        return {
            "partition": "ref2va",
            "tasks": ["ref2va"],
            "sigma_shift_scales": {"video": 12.0, "audio": 3.0},
            "base_schedule": [0.999 * (1 - i / 32) for i in range(0, 33, 4)],
        }

    def resolve_base_components(self, *, load_text_encoder: bool, load_vaes: bool = True) -> Path:
        patterns: list[str] = []
        if load_vaes:
            patterns += ["Ref2VA/video_vae/**", "Ref2VA/audio_vae/**"]
        if load_text_encoder:
            patterns += ["Ref2VA/text_encoder/**", "Ref2VA/tokenizer/**", "Ref2VA/processor/**"]
        if not patterns:
            # A text-only worker with the encoder bundled in the release needs
            # no base fetch; the returned path is not read by any VAE factory.
            return Path(FASTH3_BASE_MODEL)
        return (
            Path(
                download_weights_from_hf_specific(
                    model_name_or_path=FASTH3_BASE_MODEL,
                    cache_dir=None,
                    allow_patterns=patterns,
                    revision=self.base_revision,
                    require_all=True,
                )
            )
            / "Ref2VA"
        )

    def resolve_native_vaes(self, model_root: Path, *, load_vaes: bool = True) -> Path:
        return self.resolve_base_components(load_text_encoder=False, load_vaes=load_vaes)

    def resolve_native_vae_config(self, model_root: Path) -> Path:
        """Fetch only the native video VAE config for the upscaler's statistics."""
        return (
            Path(
                download_weights_from_hf_specific(
                    model_name_or_path=FASTH3_BASE_MODEL,
                    cache_dir=None,
                    allow_patterns=["Ref2VA/video_vae/config.json"],
                    revision=self.base_revision,
                    require_all=True,
                )
            )
            / "Ref2VA"
            / "video_vae"
        )

    def check_request(self, sampling: OmniDiffusionSamplingParams, *, step_execution: bool = False) -> None:
        super().check_request(sampling, step_execution=step_execution)
        extra = sampling.extra_args or {}
        if extra.get("task", "ref2va") != "ref2va":
            raise OmniClientError("FastH3 Omni supports Ref2VA requests only")
        if any(extra.get(key) is not None for key in ("pdd_step_indices", "pdd_steps", "grid_max_t")):
            raise OmniClientError("FastH3 Omni pins its PDD grid in the checkpoint contract")
        if extra.get("latent_refine") not in (None, False):
            raise OmniClientError("FastH3 Omni does not support partial-schedule latent refinement")
