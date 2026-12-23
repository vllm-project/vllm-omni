# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Sampling contract for FastVideo FastH3 full checkpoints."""

from __future__ import annotations

import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.fasth3_ascend import (
    require_mindie_vsa_attention,
    resolve_fasth3_ascend_attention,
)
from vllm_omni.diffusion.attention.ops.block_sparse import require_fastvideo_sparse, resolve_block_sparse_provider
from vllm_omni.diffusion.distributed.utils import get_local_device
from vllm_omni.diffusion.sched.sigma_schedule import DMD2SigmaSchedule
from vllm_omni.errors import OmniClientError
from vllm_omni.model_executor.model_loader.weight_utils import download_weights_from_hf_specific

from .fasth3 import (
    FASTH3_BASE_MODEL,
    _resolve_dit_attention_backend,
    _resolve_dit_attention_spec,
    check_fasth3_vsa_strategy,
)
from .variant import FASTH3_OMNI, FASTH3_TRIM, FASTH3_V2, H3Variant

if TYPE_CHECKING:
    from vllm_omni.diffusion.data import AttentionSpec, OmniDiffusionConfig
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

logger = init_logger(__name__)

FASTH3_V2_MODEL_ID = "FastVideo/FastVideo-FastH3-8-Step-V2"
FASTH3_TRIM_MODEL_ID = "FastVideo/FastVideo-FastH3-Trim-8-Step"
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
    device = get_local_device()
    if device.type == "npu" and tile_size in (64, 128):
        mode, _ = resolve_fasth3_ascend_attention()
        if mode is not None:
            require_mindie_vsa_attention(validate_signature=True)
        return
    provider = resolve_block_sparse_provider(
        spec.fastvideo_vsa_provider,
        spec.fastvideo_vsa_precision,
        device,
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


def _read_json_file(path: Path, *, what: str) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise ValueError(f"{what} is missing at {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"{what} at {path} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"{what} at {path} must be a JSON object")
    return data


def _local_base_root(base_root: Path | str | None) -> Path | None:
    """A local MiniMax-H3 snapshot standing in for the Hub base components."""
    value = base_root if base_root is not None else os.environ.get("VLLM_OMNI_MINIMAX_H3_BASE_PATH")
    if not value:
        return None
    path = Path(value)
    if path.name in {"FL2VA", "Ref2VA"}:
        path = path.parent
    if not path.is_dir():
        raise ValueError(f"local MiniMax-H3 base path does not exist: {path}")
    return path


def _checked_component_dir(base_root: Path, component: str) -> Path:
    path = base_root / component
    marker = "model_index.json" if component in {"FL2VA", "Ref2VA"} else "config.json"
    if not (path / marker).is_file():
        raise ValueError(f"local MiniMax-H3 base has no {component} component at {path}")
    return path


def _transformer_config_path(model_root: Path, component: str) -> Path:
    path = model_root / component / "config.json"
    if not path.is_file() and component == "transformer":
        path = model_root / "config.json"
    return path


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
    def from_metadata(cls, metadata: Mapping[str, object], *, model_root: Path | None = None) -> FastH3CheckpointSpec:
        """Validate the release's own fastvideo_inference.json.

        ``model_root`` is required to distinguish FastH3 Trim, whose released
        sidecar omits ``model_id``: its identity lives in the pruned 42-block
        transformer config (``source_num_layers``/``kept_block_indices``) and
        its shared rank-16 AdaLN basis (``adaln_rank``).
        """
        if metadata.get("model_type") == "ref2va":
            return FastH3OmniCheckpointSpec.from_metadata(metadata)
        model_id = metadata.get("model_id")
        if model_root is not None and (
            model_id == FASTH3_TRIM_MODEL_ID
            or (model_id is None and FastH3TrimCheckpointSpec.matches(metadata, model_root))
        ):
            return FastH3TrimCheckpointSpec.from_metadata(metadata, model_root=model_root)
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

    def resolve_native_vaes(self, model_root: Path, *, base_root: Path | str | None = None) -> Path:
        """Reuse the frozen base VAEs with Omni's native tiled/parallel runtime.

        Only VAE components are fetched; the student and text encoder come
        directly from the FastVideo release. Honor an explicit provenance pin;
        public V2 exports without that file use the adapter's compatibility pin.
        """
        local = _local_base_root(base_root)
        if local is not None:
            partition = _checked_component_dir(local, "FL2VA")
            _checked_component_dir(partition, "video_vae")
            _checked_component_dir(partition, "audio_vae")
            logger.info("%s native VAEs: local MiniMax-H3 snapshot %s", self.name, partition)
            return partition
        revision = FASTH3_V2_NATIVE_VAE_REVISION
        provenance_path = model_root / "provenance.json"
        if provenance_path.exists():
            provenance = json.loads(provenance_path.read_text(encoding="utf-8"))
            base = provenance.get("base_model", "")
            prefix = f"hf://{FASTH3_BASE_MODEL}@"
            if not isinstance(base, str) or not base.startswith(prefix) or not base[len(prefix) :]:
                raise ValueError(f"{self.name} provenance must pin a MiniMaxAI/MiniMax-H3 base revision")
            revision = base[len(prefix) :]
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

    def check_serving_contract(self, *, partition: str, od_config: OmniDiffusionConfig) -> None:
        if partition != self.partition:
            raise ValueError(f"{self.name} requires --task-type {self.partition}")
        if getattr(od_config, "lora_path", None):
            raise ValueError(f"{self.name} is a full checkpoint; additional LoRA adapters are unsupported")
        check_fasth3_vsa_strategy(od_config)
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

    def resolve_base_components(self, *, load_text_encoder: bool) -> Path:
        patterns = ["Ref2VA/video_vae/**", "Ref2VA/audio_vae/**"]
        if load_text_encoder:
            patterns += ["Ref2VA/text_encoder/**", "Ref2VA/tokenizer/**", "Ref2VA/processor/**"]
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

    def resolve_native_vaes(self, model_root: Path, *, base_root: Path | str | None = None) -> Path:
        local = _local_base_root(base_root)
        if local is not None:
            partition = _checked_component_dir(local, "Ref2VA")
            _checked_component_dir(partition, "video_vae")
            _checked_component_dir(partition, "audio_vae")
            logger.info("%s native VAEs: local MiniMax-H3 snapshot %s", self.name, partition)
            return partition
        return self.resolve_base_components(load_text_encoder=False)

    def check_request(self, sampling: OmniDiffusionSamplingParams, *, step_execution: bool = False) -> None:
        super().check_request(sampling, step_execution=step_execution)
        extra = sampling.extra_args or {}
        if extra.get("task", "ref2va") != "ref2va":
            raise OmniClientError("FastH3 Omni supports Ref2VA requests only")
        if any(extra.get(key) is not None for key in ("pdd_step_indices", "pdd_steps", "grid_max_t")):
            raise OmniClientError("FastH3 Omni pins its PDD grid in the checkpoint contract")
        if extra.get("latent_refine") not in (None, False):
            raise OmniClientError("FastH3 Omni does not support partial-schedule latent refinement")


_FASTH3_TRIM_GEOMETRY = {
    "_class_name": "MiniMaxH3Transformer3DModel",
    "hidden_size": 5376,
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "ffn_dim": 14336,
    "in_channels": 24,
    "audio_in_channels": 32,
    "text_dim": 5120,
    "time_embed_hidden_dim": 5376,
    "time_embed_dim": 2688,
    "freq_dim": 256,
    "rope_freq_dim": 16,
    "num_refiner_layers": 2,
}


@dataclass(frozen=True)
class FastH3TrimCheckpointSpec(FastH3CheckpointSpec):
    """Pruned FastH3 Trim: 42 transformer blocks and a shared rank-16 AdaLN basis.

    The public release's ``fastvideo_inference.json`` omits ``model_id``. Its
    identity is therefore the transformer config: ``num_layers`` blocks kept
    from the 50-block base (``source_num_layers``/``kept_block_indices``), and
    ``adaln_rank`` selecting the shared basis every block's projection uses.
    """

    name: ClassVar[str] = "FastH3 Trim"
    variant: ClassVar[H3Variant] = FASTH3_TRIM
    num_layers: int = 42
    source_num_layers: int = 50
    adaln_rank: int = 16
    kept_block_indices: tuple[int, ...] = ()
    token_refiner_num_layers: int = 2

    @classmethod
    def matches(cls, metadata: Mapping[str, object], model_root: Path) -> bool:
        if metadata.get("schema_version") != "fasth3-inference-contract-v1":
            return False
        if metadata.get("model_type") == "ref2va":
            return False
        try:
            config = _read_json_file(
                _transformer_config_path(Path(model_root), "transformer"),
                what="FastH3 Trim transformer config",
            )
        except ValueError:
            return False
        num_layers = config.get("num_layers")
        source = config.get("source_num_layers")
        rank = config.get("adaln_rank")
        kept = config.get("kept_block_indices")
        return (
            type(num_layers) is int
            and num_layers > 0
            and type(source) is int
            and source == 50
            and num_layers < source
            and type(rank) is int
            and rank > 0
            and isinstance(kept, list)
            and len(kept) == num_layers
        )

    @classmethod
    def from_metadata(cls, metadata: Mapping[str, object], *, model_root: Path) -> FastH3TrimCheckpointSpec:
        """Validate the public Trim sidecar and its pruned transformer config."""
        required = {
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
                raise ValueError(
                    f"unsupported FastH3 Trim contract: {key}={metadata.get(key)!r}, expected {expected!r}"
                )
        model_id = metadata.get("model_id")
        if model_id not in (None, FASTH3_TRIM_MODEL_ID):
            raise ValueError(f"unsupported FastH3 Trim model_id={model_id!r}")

        root = Path(model_root)
        config = _read_json_file(
            _transformer_config_path(root, "transformer"),
            what="FastH3 Trim transformer config",
        )
        for key, expected in _FASTH3_TRIM_GEOMETRY.items():
            if config.get(key) != expected:
                raise ValueError(
                    f"unsupported FastH3 Trim transformer geometry: {key}={config.get(key)!r}, expected {expected!r}"
                )
        num_layers = config.get("num_layers")
        source = config.get("source_num_layers")
        rank = config.get("adaln_rank")
        kept = config.get("kept_block_indices")
        if type(num_layers) is not int or not 0 < num_layers < 50:
            raise ValueError(f"FastH3 Trim num_layers must be in (0, 50), got {num_layers!r}")
        if type(source) is not int or source != 50:
            raise ValueError(f"FastH3 Trim source_num_layers must be the 50-block base H3, got {source!r}")
        if type(rank) is not int or not 0 < rank <= int(config.get("time_embed_dim", 2688)):
            raise ValueError(f"FastH3 Trim adaln_rank must be a positive rank <= time_embed_dim, got {rank!r}")
        if not isinstance(kept, list) or len(kept) != num_layers or any(type(index) is not int for index in kept):
            raise ValueError(
                f"FastH3 Trim kept_block_indices must list {num_layers} integer source block indices, got {kept!r}"
            )
        if any(left >= right for left, right in zip(kept, kept[1:])) or kept[0] < 0 or kept[-1] >= 50:
            raise ValueError("FastH3 Trim kept_block_indices must be strictly increasing within [0, 50)")
        spec = cls(
            num_layers=num_layers,
            source_num_layers=source,
            adaln_rank=rank,
            kept_block_indices=tuple(kept),
            token_refiner_num_layers=int(config.get("num_refiner_layers", 2)),
        )
        spec.check_checkpoint(root)
        logger.info(
            "FastH3 Trim checkpoint: %d/%d blocks, kept=%s, shared AdaLN rank=%d",
            num_layers,
            source,
            list(kept),
            rank,
        )
        return spec

    def check_checkpoint(self, model_root: Path) -> None:
        """Validate the checkpoint index against the pruned architecture.

        A wrong depth or a missing AdaLN basis/gate would otherwise surface
        only as a warning from the weight loader, after the server had already
        switched to the Trim sampling contract.
        """
        component = Path(model_root) / self.transformer_component
        index_path = component / "diffusion_pytorch_model.safetensors.index.json"
        if index_path.is_file():
            index = _read_json_file(index_path, what="FastH3 Trim transformer index")
            weight_map = index.get("weight_map")
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError(f"FastH3 Trim transformer index at {index_path} has no weight_map")
            keys = set(weight_map)
            for shard in set(weight_map.values()):
                shard_path = component / str(shard)
                if not shard_path.is_file() or shard_path.stat().st_size <= 8:
                    raise ValueError(f"FastH3 Trim transformer shard is missing or empty: {shard_path}")
        else:
            shards = sorted(component.glob("*.safetensors"))
            if len(shards) != 1:
                raise ValueError(
                    f"FastH3 Trim transformer at {component} needs either a safetensors index or one shard; "
                    f"found {len(shards)} shards"
                )
            from safetensors import safe_open

            with safe_open(shards[0], framework="pt", device="cpu") as handle:
                keys = set(handle.keys())

        required = {"adaln_basis.weight"}
        for index in range(self.num_layers):
            prefix = f"transformer_blocks.{index}"
            required.update(
                {
                    f"{prefix}.adaln_proj.linear.weight",
                    f"{prefix}.adaln_proj.linear.bias",
                    f"{prefix}.attn.to_gate_compress.weight",
                    f"{prefix}.attn.norm_q.weight",
                    f"{prefix}.attn.norm_k.weight",
                    f"{prefix}.attn.to_q.weight",
                    f"{prefix}.attn.to_k.weight",
                    f"{prefix}.attn.to_v.weight",
                    f"{prefix}.attn.to_out.0.weight",
                    f"{prefix}.ff.net.0.proj.weight",
                    f"{prefix}.ff.net.2.weight",
                }
            )
        for index in range(self.token_refiner_num_layers):
            required.add(f"token_refiner.refiner_blocks.{index}.attn.to_q.weight")
        missing = sorted(required - keys)
        if missing:
            raise ValueError(f"FastH3 Trim checkpoint is missing {len(missing)} required tensors, e.g. {missing[:5]}")
        block_indices = {
            int(key.split(".")[1])
            for key in keys
            if key.startswith("transformer_blocks.") and key.split(".")[1].isdigit()
        }
        expected_blocks = set(range(self.num_layers))
        if block_indices != expected_blocks:
            raise ValueError(
                "FastH3 Trim transformer blocks do not match num_layers="
                f"{self.num_layers}: missing={sorted(expected_blocks - block_indices)}, "
                f"unexpected={sorted(block_indices - expected_blocks)}"
            )

    def resolve_native_vaes(self, model_root: Path, *, base_root: Path | str | None = None) -> Path:
        path = super().resolve_native_vaes(model_root, base_root=base_root)
        logger.warning(
            "FastH3 Trim ships a lightweight 26-block AutoencoderKLMiniMaxH3 video VAE; "
            "this runtime keeps the native MiniMax-H3 video/audio VAEs at %s instead of "
            "loading the Trim VAE.",
            path,
        )
        return path

    def resolve_text_encoder_root(
        self, model_root: Path, *, base_root: Path | str | None = None, device: torch.device
    ) -> Path:
        """The Trim checkpoint's NVFP4 text encoder is unusable on NPU.

        Trim's Qwen3-VL text encoder is NVFP4-packed (4 shards, ~16.5 GB) and
        its packed linear requires NVIDIA Blackwell FlashInfer. On an Ascend
        NPU (or any non-CUDA device) the runtime requires an explicit local
        MiniMax-H3 BF16 snapshot; it never silently picks another encoder.
        """
        root = Path(model_root)
        config = _read_json_file(root / "text_encoder" / "config.json", what="FastH3 Trim text encoder config")
        quant = config.get("quantization_config")
        method = quant.get("quant_method") if isinstance(quant, dict) else None
        if method != "nvfp4":
            return root
        if device.type == "cuda":
            return root
        local = _local_base_root(base_root)
        if local is None:
            raise ValueError(
                "FastH3 Trim ships an NVFP4 text encoder, and packed NVFP4 linear is not supported on "
                f"{device.type}. Point VLLM_OMNI_MINIMAX_H3_BASE_PATH (or additional_config."
                "minimax_h3_base_path) at a local BF16 MiniMax-H3 snapshot to use its 50-layer BF16 "
                "text encoder explicitly."
            )
        partition = _checked_component_dir(local, "FL2VA")
        encoder_dir = _checked_component_dir(partition, "text_encoder")
        encoder_config = _read_json_file(encoder_dir / "config.json", what="local base text encoder config")
        encoder_quant = encoder_config.get("quantization_config")
        if isinstance(encoder_quant, dict) and encoder_quant.get("quant_method") == "nvfp4":
            raise ValueError(
                f"local base text encoder at {encoder_dir} is also packed NVFP4; a BF16 snapshot is required"
            )
        text_config = encoder_config.get("text_config")
        layers = int(text_config.get("num_hidden_layers", 0)) if isinstance(text_config, dict) else 0
        if layers < 50:
            raise ValueError(
                f"local base text encoder at {encoder_dir} has {layers} layers; MiniMax-H3 needs at least 50"
            )
        logger.warning(
            "FastH3 Trim text encoder is NVFP4-packed; %s cannot run packed NVFP4 linear. "
            "Using the BF16 MiniMax-H3 text encoder at %s (its first 50 layers), as explicitly "
            "selected by VLLM_OMNI_MINIMAX_H3_BASE_PATH.",
            device.type,
            encoder_dir,
        )
        return partition
