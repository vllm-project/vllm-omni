# adapted from sglang and fastvideo
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""OmniDiffusionConfig and request/output records shared across diffusion boundaries."""

import copy
import json
import math
import os
import random
import warnings
from collections.abc import Callable, Iterator, Mapping
from dataclasses import asdict, dataclass, field, fields
from enum import Enum
from typing import TYPE_CHECKING, Any

import diffusers
import huggingface_hub
import numpy as np
import torch
from PIL import Image
from pydantic import model_validator
from typing_extensions import Self
from vllm.config import KernelConfig
from vllm.config.utils import config
from vllm.logger import init_logger
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
)
from vllm.transformers_utils.repo_utils import get_model_path

from vllm_omni.diffusion.attention.backends.sla_attention.config import SLASpec
from vllm_omni.diffusion.attention.backends.trtllm_calibration import (
    collect_calibration_specs,
    propagate_skip_softmax_calibration,
)
from vllm_omni.diffusion.attention.schedule import (
    AttentionSchedule,
    AttentionSigmaSchedule,
    parse_attention_schedule,
    parse_attention_sigma_schedule,
    validate_attention_profile_name,
    validate_attention_schedule,
    validate_attention_sigma_schedule,
)
from vllm_omni.diffusion.diffusion_kv.config import (
    DiffusionKVCacheMode,
    parse_diffusion_kv_cache_mode,
)
from vllm_omni.diffusion.lora.manager import LoRABackend
from vllm_omni.diffusion.media import DiffusionMediaOutput
from vllm_omni.diffusion.model_metadata import get_diffusion_model_metadata
from vllm_omni.diffusion.utils.flow_matching import normalize_shift
from vllm_omni.diffusion.utils.network_utils import is_port_available
from vllm_omni.errors import client_error_metadata
from vllm_omni.quantization import build_quant_config

if TYPE_CHECKING:
    from vllm.config import KVTransferConfig, ProfilerConfig

    from vllm_omni.distributed.weight_sharing.session import SharedWeightGroupConfig
    from vllm_omni.experimental.ar_diffusion.tick_protocol import ARDiffusionTickRequest

# Import after TYPE_CHECKING to avoid circular imports at runtime
# The actual import is deferred to __post_init__ to avoid import order issues

logger = init_logger(__name__)

ULYSSES_A2A_BACKENDS = ("auto", "nccl", "copy_engine")

# Accepted values for ``OmniDiffusionConfig.vae_fast_path``.
VAE_FAST_PATH_LEVELS: tuple[str, ...] = ("off", "lossless", "channels_last")


# Cache backends that synchronize their skip decision across the FSDP shard
# group, so ranks serving different requests still issue identical collectives.
HSDP_DATA_PARALLEL_CACHE_BACKENDS: frozenset[str] = frozenset({"sea_cache"})

# Default admission wait for hsdp_data_parallel. Without it, the first request
# of a burst is dispatched alone and the rest wait a full generation for the
# next wave.
HSDP_DATA_PARALLEL_DEFAULT_BATCH_WAIT_MS = 500.0

MH_MOE_PREFETCH_OVERLAP_LAYERS: tuple[int, ...] = (0, 1)


def uses_rank_local_dp_concurrency(od_config: object) -> bool:
    """Whether sharded weights serve different requests on each rank."""
    from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

    parallel_config = getattr(od_config, "parallel_config", None)
    if (getattr(parallel_config, "data_parallel_size", 1) or 1) <= 1:
        return False
    return bool(
        getattr(parallel_config, "hsdp_data_parallel", False) or execution_offload_facts(od_config).weight_collectives
    )


def _move_diffusion_alias(
    normalized: dict[str, Any],
    legacy_name: str,
    canonical_name: str,
) -> None:
    legacy_value = normalized.pop(legacy_name, None)
    if legacy_value is None:
        return
    if normalized.get(canonical_name) is not None:
        raise ValueError(f"Diffusion config fields {legacy_name!r} and {canonical_name!r} cannot both be provided.")
    warnings.warn(
        f"Diffusion config field {legacy_name!r} is deprecated; use {canonical_name!r}.",
        FutureWarning,
        stacklevel=3,
    )
    normalized[canonical_name] = legacy_value


_UNIFIED_BOOLEAN_FLAGS = (
    "enable_cpu_offload",
    "enable_submodule_offload",
    "enable_prompt_embed_cache",
    "enable_layerwise_offload",
    "enable_distributed_layerwise_offload",
)


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("0", "false", "no", "off", "n", "f", ""):
            return False
        if lowered in ("1", "true", "yes", "on", "y", "t"):
            return True
    return bool(value)


def validate_weight_backend(config: object) -> str:
    """Validate weight backend and policy choices before terminal topology resolution."""
    from vllm_omni.diffusion.weight_management.errors import ConfigError
    from vllm_omni.diffusion.weight_management.policy import (
        HostPolicy,
        merge_offload_pair,
        parse_policy_choice,
        registration_limit,
        reject_unified_only_fields,
    )
    from vllm_omni.diffusion.weight_management.startup import WeightBackend, parse_weight_backend

    values = config if isinstance(config, Mapping) else vars(config)
    try:
        limit = values.get("host_registration_limit_gib", 0)
        registration_limit(0 if limit is None else limit)
        backend = parse_weight_backend(values.get("weight_backend"))
        merge_offload_pair({}, values)
        additional = values.get("additional_config")
        if backend is WeightBackend.LEGACY:
            reject_unified_only_fields(config)
        elif isinstance(additional, Mapping) and additional.get("minimax_h3_file_backed_offload"):
            raise ConfigError("minimax_h3_file_backed_offload requires --weight-backend legacy")
        if values.get("diffusion_offload") is not None:
            parse_policy_choice(values["diffusion_offload"], None, host=HostPolicy(True, 0))
        return backend.value
    except ConfigError as exc:
        exc.stage_id = values.get("stage_id")
        raise


def validate_diffusion_policy_options(config: object) -> None:
    """Validate raw policy documents and unified public LoRA ranks before coercion."""
    from vllm_omni.diffusion.weight_management.errors import ConfigError
    from vllm_omni.diffusion.weight_management.policy import parse_policy_document, validate_lora_rank

    values = config if isinstance(config, Mapping) else vars(config)
    document = values.get("diffusion_offload_policy")
    try:
        if document is not None:
            parse_policy_document(document)
        if values.get("weight_backend") == "unified":
            validate_lora_rank(values.get("max_lora_rank"))
    except ConfigError as exc:
        exc.stage_id = values.get("stage_id")
        raise


def normalize_omni_diffusion_kwargs(
    raw_kwargs: Mapping[str, Any],
    *,
    apply_defaults: bool = True,
) -> dict[str, Any]:
    """Return normalized diffusion inputs without mutating raw_kwargs.

    apply_defaults defers terminal defaults until sources are merged when false.
    Conflicting field spellings and invalid dtype values raise ValueError or
    TypeError before downstream configuration construction.
    """
    config_kwargs = dict(raw_kwargs)

    dtype = config_kwargs.get("dtype")
    if dtype is None:
        if apply_defaults:
            config_kwargs["dtype"] = "auto"
    elif isinstance(dtype, torch.dtype):
        config_kwargs["dtype"] = str(dtype).removeprefix("torch.")
    elif not isinstance(dtype, str):
        raise TypeError(f"Provided dtype must be a string or torch.dtype, got {type(dtype).__name__}")

    rank = config_kwargs.pop("diffusion_max_lora_rank", None)
    if rank is not None:
        if config_kwargs.get("max_lora_rank") is not None:
            raise ValueError("diffusion_max_lora_rank and max_lora_rank cannot both be provided to a diffusion stage")
        config_kwargs["max_lora_rank"] = rank

    for legacy, canonical in (
        ("static_lora_scale", "lora_scale"),
        ("quantization", "quantization_config"),
        ("diffusion_quantization_config", "quantization_config"),
        ("max_batch_size", "max_num_seqs"),
        ("kv_cache_skip_steps", "diffusion_kv_cache_skip_steps"),
        ("kv_cache_skip_layers", "diffusion_kv_cache_skip_layers"),
    ):
        _move_diffusion_alias(config_kwargs, legacy, canonical)
    _move_diffusion_alias(config_kwargs, "kv_cache_dtype", "diffusion_kv_cache_dtype")

    # Handle "diffusion_attention_backend" shorthand: merge into
    # diffusion_attention_config before field filtering.
    diffusion_attn_backend = config_kwargs.pop("diffusion_attention_backend", None)
    fastvideo_vsa_topk = config_kwargs.pop("fastvideo_vsa_topk", None)
    if diffusion_attn_backend is not None or fastvideo_vsa_topk is not None:
        if diffusion_attn_backend is not None:
            warnings.warn(
                "Diffusion config field 'diffusion_attention_backend' is deprecated; use 'diffusion_attention_config'.",
                FutureWarning,
                stacklevel=2,
            )
        existing = config_kwargs.get("diffusion_attention_config")
        config_kwargs["diffusion_attention_config"] = parse_attention_config(
            existing,
            attention_backend=diffusion_attn_backend,
            fastvideo_vsa_topk=fastvideo_vsa_topk,
        )

    # Check environment variable as fallback for cache_backend.
    # Support both old DIFFUSION_CACHE_ADAPTER and new DIFFUSION_CACHE_BACKEND.
    if "cache_backend" not in config_kwargs and apply_defaults:
        cache_backend = os.environ.get("DIFFUSION_CACHE_BACKEND") or os.environ.get("DIFFUSION_CACHE_ADAPTER")
        config_kwargs["cache_backend"] = cache_backend.lower() if cache_backend else "none"
    elif "cache_backend" in config_kwargs and config_kwargs["cache_backend"] is None and apply_defaults:
        # Callers (e.g. example CLIs with `default=None`) pass an explicit
        # None for "no cache"; canonicalize it so every consumer sees the
        # declared `str` value instead of relying on per-model None handling.
        config_kwargs["cache_backend"] = "none"

    cache_config = config_kwargs.get("cache_config")
    if isinstance(cache_config, str):
        try:
            config_kwargs["cache_config"] = json.loads(cache_config)
        except json.JSONDecodeError:
            logger.warning("Invalid cache_config JSON, using backend defaults.")
            config_kwargs.pop("cache_config", None)

    if config_kwargs.get("streaming_output") is None and config_kwargs.get("diffusion_streaming_output") is not None:
        config_kwargs["streaming_output"] = config_kwargs["diffusion_streaming_output"]
    config_kwargs.pop("diffusion_streaming_output", None)

    # Convert optional YAML null values to empty containers.
    for key in ("diffusers_load_kwargs", "diffusers_call_kwargs"):
        if key in config_kwargs and config_kwargs[key] is None:
            config_kwargs[key] = {}

    return config_kwargs


def validate_host_weight_runtime_options(*, mode: object, root: object) -> None:
    """Validate HWR policy without touching the configured storage domain.

    Filesystem locality and store construction belong to the eligible loader
    path. Keeping this check purely structural is what lets disabled and
    AllGather DLO configurations retain zero HWR interaction.
    """
    if mode not in {"disabled", "preferred", "required"}:
        raise ValueError("host_weight_runtime_mode must be disabled, preferred, or required")
    if mode != "disabled" and (not isinstance(root, str) or not root.strip()):
        raise ValueError("enabled Host Weight Runtime requires host_weight_runtime_root")


def validate_diffusion_sleep(
    model_class_name: str | None,
    additional_config: Mapping[str, Any],
    custom_pipeline_args: Mapping[str, Any] | None = None,
) -> None:
    """Reject sleep when retained DiT weights live outside the sleep allocator."""
    # Some stage configs leave pipeline selection to the worker at load time.
    if (
        model_class_name in (None, "MiniMaxH3ImagePipeline")
        and additional_config.get("minimax_h3_retain_resident_cores") is True
    ):
        raise ValueError("minimax_h3_retain_resident_cores is incompatible with sleep mode")
    key = "magi2_dlo_retain_resident"
    if (
        model_class_name in (None, "Magi2VideoPipeline")
        and (custom_pipeline_args or {}).get(key, additional_config.get(key)) is True
    ):
        raise ValueError("magi2_dlo_retain_resident is incompatible with sleep mode")


def validate_dlo_host_registration_options(
    *,
    limit_gib: object,
    enable_dlo: bool,
    use_allgather: bool,
    hwr_mode: object,
) -> float:
    """Validate the optional transport budget without probing CUDA or HWR."""
    if not isinstance(limit_gib, (int, float, str)):
        raise TypeError(f"dlo_host_registration_limit_gib must be a number; got {type(limit_gib).__name__}")
    value = float(limit_gib)
    if not math.isfinite(value) or value < 0:
        raise ValueError("dlo_host_registration_limit_gib must be finite and >= 0")
    if value and (not enable_dlo or use_allgather or hwr_mode == "disabled"):
        raise ValueError("dlo_host_registration_limit_gib requires enabled no-AllGather DLO and Host Weight Runtime")
    return value


def validate_omni_diffusion_kwargs(
    kwargs: Mapping[str, Any],
    allowed_fields: set[str] | frozenset[str],
    *,
    stage_id: int | str | None = None,
) -> None:
    """Reject every field without an owner."""
    unknown = set(kwargs) - allowed_fields
    if unknown:
        names = ", ".join(repr(name) for name in sorted(unknown))
        suffix = "" if stage_id is None else f" for stage {stage_id}"
        raise ValueError(f"Unknown diffusion config field(s){suffix}: {names}")


def parse_kv_cache_skip_selector(
    selector: str | list[int] | tuple[int, ...] | set[int] | None,
) -> set[int] | None:
    """Parse a non-negative index selector such as "0-9,20,25-30"."""
    if selector is None:
        return None
    values: set[int]
    if isinstance(selector, set):
        values = selector
    elif isinstance(selector, (list, tuple)):
        values = set(selector)
    elif isinstance(selector, str):
        text = selector.strip()
        if not text:
            return None
        values = set()
        for chunk in text.split(","):
            token = chunk.strip()
            if not token:
                continue
            if "-" in token:
                start_str, end_str = token.split("-", 1)
                try:
                    start = int(start_str.strip())
                    end = int(end_str.strip())
                except ValueError as exc:
                    raise ValueError(f"Invalid range token '{token}' in selector '{selector}'.") from exc
                if start < 0 or end < 0 or start > end:
                    raise ValueError(f"Invalid range token '{token}' in selector '{selector}'.")
                values.update(range(start, end + 1))
            else:
                try:
                    index = int(token)
                except ValueError as exc:
                    raise ValueError(f"Invalid index token '{token}' in selector '{selector}'.") from exc
                if index < 0:
                    raise ValueError(f"Negative index '{index}' is not allowed in selector '{selector}'.")
                values.add(index)
    else:
        raise TypeError(f"Unsupported selector type: {type(selector)!r}")

    for idx in values:
        if not isinstance(idx, int):
            raise TypeError(f"Selector index must be int, got {type(idx)!r}")
        if idx < 0:
            raise ValueError("Selector indices must be non-negative.")
    return values


@config
@dataclass
class DiffusionParallelConfig:
    """Configuration for diffusion model distributed execution."""

    pipeline_parallel_size: int = 1
    """Number of pipeline parallel stages."""

    data_parallel_size: int | None = None
    """Number of data parallel groups. Inferred from WORLD when omitted."""

    tensor_parallel_size: int = 1
    """Number of tensor parallel groups."""

    enable_expert_parallel: bool = False
    """Enable expert parallelism for MoE layers (TP is still used for non-MoE layers)."""

    sequence_parallel_size: int | None = None
    """Number of sequence parallel groups.
    sequence_parallel_size = ulysses_degree * ring_degree * allgather_degree."""

    ulysses_degree: int = 1
    """Number of GPUs used for ulysses sequence parallelism."""

    ring_degree: int = 1
    """Number of GPUs used for ring sequence parallelism."""

    allgather_degree: int = 1
    """Number of GPUs used for AllGather-KV sequence parallelism (causal=False only).
    Composable with ``ulysses_degree``; not with ``ring_degree > 1``."""

    ulysses_mode: str = "strict"
    """Ulysses sequence-parallel mode.

    - "strict": Require divisibility constraints (fastest, default).
    - "advanced_uaa": Enable UAA ("Ulysses Anything Attention") to support
      uneven sequence lengths and non-divisible head counts.

    Note:
    - Ring attention does not support `attention_mask`, so models that rely on
      mask-based auto-padding are still incompatible with Ring.
    - When used in hybrid Ulysses+Ring, Ring requires consistent per-rank
      sequence shapes across the ring group.
    """

    ulysses_a2a_backend: str = "auto"
    """Transport for the strict Ulysses all-to-all: ``"auto"``, ``"nccl"`` or ``"copy_engine"``.

    On CUDA, ``"copy_engine"`` uses CE (copy engines) on a single node whose GPUs have CUDA peer access (NVLink or PCIe
    P2P). On NPU it selects the eager, pure Ulysses implementation over WORLD in one HCCS domain, using TorchNPU's
    NPUSHMEM allocator, Triton-Ascend and a symmetric-memory runtime; ``"auto"`` keeps NPU on its default exchange.

    ``"auto"`` uses the copy engine when the Ulysses group is on one node with CUDA peer access between every pair of
    ranks and torch symmetric memory, and NCCL otherwise (and always with CUDA-graphed denoising).
    """

    ulysses_overlap_chunks: int = 0
    """Overlap the strict-Ulysses exchange with attention in this many head chunks (0 disables).

    On CUDA this applies when the transport is the copy engine (ignored when ``"auto"`` resolves to NCCL). On NPU
    the overlap is a chunked HCCL pipeline that works over the default transport and does not need symmetric memory.
    Both require strict pure Ulysses. Each chunk's Q/K/V move to their head owners while earlier chunks compute, and
    outputs return as each chunk finishes. The first call for each attention kernel and shape runs the overlap and
    the standard path on every rank and keeps the overlap only if all ranks are bit-identical, so results match the
    unchunked path exactly; other kernels and shapes keep the standard exchange.
    """

    cfg_parallel_size: int = 1
    """Number of ranks used to execute guidance passes in parallel."""

    vae_patch_parallel_size: int = 1
    """Number of ranks used for VAE patch/tile parallelism (decode/encode)."""

    text_encoder_tp_size: int = 1
    """Number of ranks used to tensor-parallel shard the diffusion text encoder.

    Defaults to 1, which keeps a full encoder copy (historical behavior).
    Values > 1 shard the encoder and run the encode with collectives over the
    encoder process group:

    - MiniMax-H3 shards its Qwen3-VL encoder across the first
      ``text_encoder_tp_size`` DiT ranks.
    - Pipelines using ``maybe_shard_text_encoder`` (Qwen-Image family, incl. Qwen-Image-2.1) shard a
      Hugging Face encoder with its ``base_model_tp_plan``; groups tile each
      data-parallel replica, so the size must divide the replica's rank count
      (world size / data_parallel_size).
    """

    vae_parallel_mode: str = "tile"
    """VAE parallel decode strategy.

    - "tile": Patch/tile parallel decode (default). Each rank decodes a subset
      of spatial tiles and the results are stitched on rank 0.
    - "batch": Decode complete images on different ranks, preserving their
      batch order. Requires AutoencoderKL/Flux2 and DP/PP/CFG sizes of 1.
    - "spatial_shard_height": Spatially-sharded decode that splits decoder
      feature maps along height and exchanges halo rows around spatial
      convolutions.
    - "spatial_shard_width": Same as "spatial_shard_height" but sharded along width.

    The "spatial_shard_*" modes are decode-only. Wan requires
    ``vae_patch_parallel_size`` to match the DiT group size; a mismatch uses
    its tile-parallel fallback for non-streaming decode above the tile threshold.
    Qwen-Image VAEs (including Ming-Image) require the size to match the VAE
    executor process-group size and raise ValueError on mismatch, without
    falling back to tile decode.
    """

    use_hsdp: bool = False
    """Enable Hybrid Sharded Data Parallel (HSDP) for model weight sharding."""

    hsdp_data_parallel: bool = False
    """Run one independent request per HSDP rank.

    HSDP still gathers sharded parameters collectively, but each rank computes
    different activations. This requires all other model-parallel dimensions
    to be one and compatible requests to execute in lockstep.
    """

    mask_sp_padding: bool = False
    """If True, generate a boolean attention mask for zero-padded SP tokens
    when sequence length is not divisible by the SP world size. The mask
    routes attention through the varlen path (unpad→kernel→repad), which is
    correct but carries additional overhead. When False (default), padding
    tokens are left unmasked; since _shard_with_auto_pad always pads with
    zeros, their contribution to attention output is negligible."""

    hsdp_shard_size: int = -1
    """Number of GPUs to shard weights across within each replica group. -1 means auto-calculate."""

    hsdp_replicate_size: int = 1
    """Number of replica groups for HSDP. Each replica holds a full sharded copy."""

    hsdp_shard_layers: int = -1
    """Number of leading DiT blocks to shard under HSDP. -1 shards every block."""

    @model_validator(mode="after")
    def _validate_parallel_config(self) -> Self:
        """Validates the config relationships among the parallel strategies."""
        assert self.pipeline_parallel_size > 0, "Pipeline parallel size must be > 0"
        assert self.data_parallel_size is None or self.data_parallel_size > 0, "Data parallel size must be > 0"
        assert self.tensor_parallel_size > 0, "Tensor parallel size must be > 0"
        assert self.sequence_parallel_size is not None
        assert self.sequence_parallel_size > 0, "Sequence parallel size must be > 0"
        assert self.ulysses_degree > 0, "Ulysses degree must be > 0"
        assert self.ring_degree > 0, "Ring degree must be > 0"
        assert self.allgather_degree > 0, "AllGather degree must be > 0"
        assert self.cfg_parallel_size > 0, "CFG parallel size must be > 0"
        if self.hsdp_shard_layers == 0 or self.hsdp_shard_layers < -1:
            raise ValueError(
                "hsdp_shard_layers must be -1 (shard every block) or a positive layer count, "
                f"got {self.hsdp_shard_layers}"
            )
        if self.hsdp_shard_layers > 0 and not self.use_hsdp:
            raise ValueError("hsdp_shard_layers requires use_hsdp")
        assert self.vae_patch_parallel_size > 0, "VAE patch parallel size must be > 0"
        if self.ulysses_a2a_backend not in ULYSSES_A2A_BACKENDS:
            raise ValueError(
                f"ulysses_a2a_backend must be one of {ULYSSES_A2A_BACKENDS}, but got {self.ulysses_a2a_backend!r}."
            )
        assert self.vae_parallel_mode in {"tile", "batch", "spatial_shard_height", "spatial_shard_width"}, (
            "vae_parallel_mode must be one of {'tile', 'batch', 'spatial_shard_height', 'spatial_shard_width'}, "
            f"but got {self.vae_parallel_mode!r}."
        )
        if self.vae_parallel_mode == "batch" and (
            self.data_parallel_size not in (None, 1) or self.pipeline_parallel_size != 1 or self.cfg_parallel_size != 1
        ):
            raise ValueError("VAE batch parallel decode requires DP, PP, and CFG parallel sizes to be 1")
        if self.allgather_degree > 1 and self.ring_degree > 1:
            raise ValueError(
                "AllGather-KV (allgather_degree>1) cannot be composed with Ring (ring_degree>1). "
                "The supported two-dimensional topology is Ulysses x AllGather-KV "
                "(ulysses_degree > 1 with ring_degree == 1). "
                f"Got ulysses_degree={self.ulysses_degree}, ring_degree={self.ring_degree}, "
                f"allgather_degree={self.allgather_degree}."
            )
        expected_sp_size = self.ulysses_degree * self.ring_degree * self.allgather_degree
        assert self.sequence_parallel_size == expected_sp_size, (
            f"Sequence parallel size must be {expected_sp_size}, but got {self.sequence_parallel_size}"
        )
        assert self.ulysses_mode in {"strict", "advanced_uaa"}, (
            f"ulysses_mode must be one of {{'strict','advanced_uaa'}}, but got {self.ulysses_mode!r}."
        )
        if self.ulysses_overlap_chunks < 0:
            raise ValueError(f"ulysses_overlap_chunks must be >= 0, but got {self.ulysses_overlap_chunks}")
        if self.ulysses_overlap_chunks > 0:
            # On NPU the overlap is a chunked HCCL pipeline and works over the default transport, so
            # ``"nccl"`` is a valid choice there; on CUDA it needs the copy-engine transport.
            from vllm_omni.platforms import current_omni_platform

            default_transport_ok = self.ulysses_a2a_backend == "nccl" and current_omni_platform.is_npu()
            if (
                (self.ulysses_a2a_backend == "nccl" and not default_transport_ok)
                or self.ulysses_mode != "strict"
                or self.ring_degree != 1
                or self.allgather_degree != 1
            ):
                raise ValueError(
                    "ulysses_overlap_chunks requires the copy-engine transport (ulysses_a2a_backend 'auto' or "
                    "'copy_engine') and strict pure Ulysses (ulysses_mode='strict', ring_degree=1, "
                    "allgather_degree=1). "
                    f"Got ulysses_a2a_backend={self.ulysses_a2a_backend!r}, ulysses_mode={self.ulysses_mode!r}, "
                    f"ring_degree={self.ring_degree}, allgather_degree={self.allgather_degree}."
                )

        # Validate HSDP configuration
        if self.use_hsdp:
            assert self.hsdp_replicate_size > 0, "HSDP replicate size must be > 0"
            assert self.hsdp_shard_size > 0, "HSDP shard size must be > 0 (should be set in __post_init__)"
        return self

    def __post_init__(self) -> None:
        if self.sequence_parallel_size is None:
            self.sequence_parallel_size = self.ulysses_degree * self.ring_degree * self.allgather_degree

        # Until the runtime WORLD size is known, an omitted DP dimension means
        # one replica. OmniDiffusionConfig resolves it against num_gpus below.
        data_parallel_size = self.data_parallel_size or 1
        world_size_dp_factor = 1 if self.use_hsdp and self.hsdp_data_parallel else data_parallel_size
        other_parallel_world_size = (
            self.pipeline_parallel_size
            * world_size_dp_factor
            * self.tensor_parallel_size
            * self.sequence_parallel_size
            * self.cfg_parallel_size
        )

        # Handle HSDP configuration
        # HSDP can work in two modes:
        # 1. Standalone: when other parallelism is all 1, HSDP determines world_size
        # 2. Combined: HSDP overlays on top of other parallelism
        if self.use_hsdp:
            incompatible = []
            if self.tensor_parallel_size > 1:
                incompatible.append("TP")
            if data_parallel_size > 1 and not self.hsdp_data_parallel:
                incompatible.append("DP")
            if self.pipeline_parallel_size > 1:
                incompatible.append("PP")
            if self.enable_expert_parallel:
                incompatible.append("EP")
            if incompatible:
                raise ValueError("HSDP (FSDP2) is not compatible with " + ", ".join(incompatible))
            if self.hsdp_data_parallel and (
                self.tensor_parallel_size
                * self.sequence_parallel_size
                * self.pipeline_parallel_size
                * self.cfg_parallel_size
                != 1
            ):
                raise ValueError(
                    "hsdp_data_parallel requires tensor, sequence, pipeline, and CFG parallel sizes to all be 1"
                )
            if self.hsdp_data_parallel and self.text_encoder_tp_size > 1:
                # Encoder TP collectives require every encoder rank to process
                # the same input, while HSDP request ranks own different prompts.
                raise ValueError("hsdp_data_parallel requires text_encoder_tp_size to be 1")
            if self.hsdp_data_parallel and self.vae_patch_parallel_size > 1:
                # Patch-parallel VAE decode splits and stitches tiles across WORLD,
                # which would mix latents from the different requests on each rank.
                raise ValueError("hsdp_data_parallel requires vae_patch_parallel_size to be 1")
            if self.hsdp_shard_size == -1:
                # Auto-calculate: use other_parallel_world_size as shard_size
                if self.hsdp_replicate_size <= 0:
                    raise ValueError("hsdp_replicate_size must be > 0")
                if other_parallel_world_size == 1:
                    raise ValueError(
                        "Cannot auto-calculate hsdp_shard_size when other parallelism is all 1. "
                        "Please specify hsdp_shard_size explicitly for standalone HSDP."
                    )
                if other_parallel_world_size % self.hsdp_replicate_size != 0:
                    raise ValueError(
                        f"Invalid HSDP configuration: replicate_size ({self.hsdp_replicate_size}) "
                        f"must evenly divide world_size ({other_parallel_world_size}) when shard_size is -1."
                    )
                self.hsdp_shard_size = other_parallel_world_size // self.hsdp_replicate_size
                self.world_size = other_parallel_world_size
            else:
                # Explicit shard_size: HSDP can work standalone or combined
                hsdp_world_size = self.hsdp_replicate_size * self.hsdp_shard_size
                if other_parallel_world_size == 1:
                    # Standalone HSDP: world_size is determined by HSDP
                    self.world_size = hsdp_world_size
                else:
                    # Combined: HSDP must match other parallelism world_size
                    if hsdp_world_size != other_parallel_world_size:
                        raise ValueError(
                            f"HSDP dimensions "
                            f"({self.hsdp_replicate_size} × {self.hsdp_shard_size} = {hsdp_world_size}) "
                            f"must equal world_size from other parallelism ({other_parallel_world_size})"
                        )
                    self.world_size = other_parallel_world_size
            if self.hsdp_data_parallel:
                if data_parallel_size not in (1, self.world_size):
                    raise ValueError(
                        f"hsdp_data_parallel data_parallel_size must be 1 or HSDP world size "
                        f"({self.world_size}), but got {data_parallel_size}"
                    )
                self.data_parallel_size = self.world_size
        else:
            if self.hsdp_data_parallel:
                raise ValueError("hsdp_data_parallel requires use_hsdp=True")
            self.world_size = other_parallel_world_size

    def resolve_data_parallel_size(self, world_size: int) -> int:
        """Resolve or validate diffusion DP against the actual WORLD size."""
        if world_size <= 0:
            raise ValueError(f"WORLD size must be > 0, but got {world_size}")

        if self.use_hsdp:
            allowed_dp_sizes = (None, 1, world_size) if self.hsdp_data_parallel else (None, 1)
            if self.data_parallel_size not in allowed_dp_sizes:
                expected = f"1 or WORLD size ({world_size})" if self.hsdp_data_parallel else "1"
                raise ValueError(f"HSDP (FSDP2) requires data_parallel_size to be {expected}")
            expected_world_size = self.hsdp_replicate_size * self.hsdp_shard_size
            if world_size != expected_world_size:
                raise ValueError(
                    f"WORLD size ({world_size}) must equal HSDP size "
                    f"({self.hsdp_replicate_size} x {self.hsdp_shard_size} = {expected_world_size})"
                )
            inferred_data_parallel_size = world_size if self.hsdp_data_parallel else 1
            if self.vae_parallel_mode == "batch" and inferred_data_parallel_size != 1:
                raise ValueError("VAE batch parallel decode requires DP, PP, and CFG parallel sizes to be 1")
            self.data_parallel_size = inferred_data_parallel_size
            self.world_size = world_size
            return self.data_parallel_size

        assert self.sequence_parallel_size is not None
        non_dp_size = (
            self.pipeline_parallel_size
            * self.tensor_parallel_size
            * self.sequence_parallel_size
            * self.cfg_parallel_size
        )
        if world_size % non_dp_size != 0:
            raise ValueError(f"WORLD size ({world_size}) must be divisible by non-DP parallel size ({non_dp_size})")
        inferred_data_parallel_size = world_size // non_dp_size
        if self.vae_parallel_mode == "batch" and inferred_data_parallel_size != 1:
            raise ValueError("VAE batch parallel decode requires DP, PP, and CFG parallel sizes to be 1")
        if self.data_parallel_size is not None and self.data_parallel_size != inferred_data_parallel_size:
            raise ValueError(
                f"data_parallel_size ({self.data_parallel_size}) does not match WORLD-derived value "
                f"({inferred_data_parallel_size})"
            )
        self.data_parallel_size = inferred_data_parallel_size
        self.world_size = world_size
        return inferred_data_parallel_size

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffusionParallelConfig":
        """
        Create DiffusionParallelConfig from a dictionary.

        Args:
            data: Dictionary containing parallel configuration parameters

        Returns:
            DiffusionParallelConfig instance with parameters set from dict
        """
        if not isinstance(data, dict):
            raise TypeError(f"Expected parallel config dict, got {type(data)!r}")
        return cls(**data)

    @classmethod
    def from_stage_overrides(cls, kwargs: Mapping[str, Any]) -> "DiffusionParallelConfig":
        """Resolve nested or flat stage inputs through the config's own defaults."""
        parallel_config = kwargs.get("parallel_config")
        if isinstance(parallel_config, cls):
            return parallel_config

        valid_fields = {item.name for item in fields(cls) if item.init}
        if isinstance(parallel_config, Mapping):
            return cls.from_dict(dict(parallel_config))
        elif parallel_config is not None and hasattr(parallel_config, "__dict__"):
            return cls.from_dict(dict(vars(parallel_config)))
        elif parallel_config is not None:
            raise TypeError(
                f"parallel_config must be a mapping or DiffusionParallelConfig, got {type(parallel_config).__name__}"
            )
        else:
            values = {key: value for key, value in kwargs.items() if key in valid_fields}

        return cls(**{key: value for key, value in values.items() if value is not None})


@dataclass
class TransformerConfig:
    """Container for raw transformer configuration dictionaries."""

    params: dict[str, Any] = field(default_factory=dict)
    quant_method: str | None = None
    quant_config: "QuantizationConfig | None" = None

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TransformerConfig":
        if not isinstance(data, dict):
            raise TypeError(f"Expected transformer config dict, got {type(data)!r}")
        params = dict(data)  # copy to avoid mutating caller's dict

        quant_method: str | None = None
        quant_config: QuantizationConfig | None = None
        disk_qc = params.get("quantization_config")
        if isinstance(disk_qc, dict):
            raw_quant_method = disk_qc.get("quant_method", disk_qc.get("method"))
            quant_config = build_quant_config(disk_qc)
            if quant_config is not None:
                quant_method = raw_quant_method if raw_quant_method is not None else quant_config.get_name()

        return cls(params=params, quant_method=quant_method, quant_config=quant_config)

    def to_dict(self) -> dict[str, Any]:
        return dict(self.params)

    def get(self, key: str, default: Any | None = None) -> Any:
        return self.params.get(key, default)

    def __getattr__(self, item: str) -> Any:
        params = object.__getattribute__(self, "params")
        try:
            return params[item]
        except KeyError as exc:
            raise AttributeError(item) from exc


@dataclass
class DiffusionCacheConfig:
    """
    Configuration for cache adapters (TeaCache, cache-dit, MagCache, etc.).

    This dataclass provides a unified interface for cache configuration parameters.
    It can be initialized from a dictionary and accessed via attributes.

    Common parameters:
        - TeaCache: rel_l1_thresh, coefficients (optional)
        - cache-dit: Fn_compute_blocks, Bn_compute_blocks, max_warmup_steps,
                    residual_diff_threshold, enable_taylorseer, taylorseer_order,
                    scm_steps_mask_policy, scm_steps_policy
        - MagCache: mag_threshold, mag_max_skip_steps, mag_retention_ratio,
                    mag_ratios, mag_calibrate
        - SeaCache: sea_threshold, sea_residual_order,
                    sea_max_consecutive_cached, sea_power_exp
        - step_cache: step_cache_dit_enabled, velocity_sim_thresholds,
                          velocity_skip_countdowns, step_cache_dit_min_history

    Example:
        >>> # From dict (user-facing API) - partial config uses defaults for missing keys
        >>> config = DiffusionCacheConfig.from_dict({"rel_l1_thresh": 0.3})
        >>> # Access via attribute
        >>> print(config.rel_l1_thresh)  # 0.3 (from dict)
        >>> print(config.Fn_compute_blocks)  # 8 (default)
        >>> # Empty dict defers model-specific defaults to the TeaCache backend
        >>> default_config = DiffusionCacheConfig.from_dict({})
        >>> print(default_config.rel_l1_thresh)  # None
    """

    # TeaCache parameters [tea_cache only]
    # None defers to the model-specific TeaCache default (0.2 fallback).
    rel_l1_thresh: float | None = None
    coefficients: list[float] | None = None  # Uses model-specific defaults if None

    # SeaCache parameters [sea_cache only]
    sea_threshold: float = 0.25
    sea_residual_order: int = 1
    sea_max_consecutive_cached: int = 2
    sea_power_exp: float = 3.0

    # MagCache parameters [mag_cache only]
    # Default: 0.24 threshold for accumulated magnitude error
    mag_threshold: float = 0.24
    # Default: 5 maximum consecutive skip steps (K)
    mag_max_skip_steps: int = 5
    # Default: 0.1 fraction of initial steps where skipping is disabled (stability)
    mag_retention_ratio: float = 0.1
    # Default: None magnitude ratios (model-specific, required for inference)
    mag_ratios: list[float] | None = None
    # Default: False calibration mode (computes mag_ratios on first run)
    mag_calibrate: bool = False

    # cache-dit parameters [cache-dit only]
    # Default: 1 forward compute block (optimized for single-transformer models)
    # Use 1 as default instead of cache-dit's 8, optimized for single-transformer models
    # This provides better performance while maintaining quality for most use cases
    Fn_compute_blocks: int = 1
    # Default: 0 backward compute blocks (no fusion by default)
    Bn_compute_blocks: int = 0
    # Default: 4 warmup steps (optimized for few-step distilled models like Z-Image with 8 steps)
    # Use 4 as default warmup steps instead of 8 in cache-dit, making DBCache work
    # for few-step distilled models (e.g., Z-Image with 8 steps)
    max_warmup_steps: int = 4
    # Default: -1 (unlimited cached steps) - DBCache disables caching when previous cached steps exceed this value
    # to prevent precision degradation. Set to -1 for unlimited caching (cache-dit default).
    max_cached_steps: int = -1
    # Default: 0.24 residual difference threshold (higher for more aggressive caching)
    # Use a relatively higher residual diff threshold (0.24) as default to allow more
    # aggressive caching. This is safe because we have max_continuous_cached_steps limit.
    # Without this limit, a lower threshold like 0.12 would be needed.
    residual_diff_threshold: float = 0.24
    # Default: Limit consecutive cached steps to 3 to prevent precision degradation
    # This allows us to use a higher residual_diff_threshold for more aggressive caching
    max_continuous_cached_steps: int = 3
    # Default: Disable TaylorSeer (not suitable for few-step distilled models)
    # TaylorSeer is not suitable for few-step distilled models, so we disable it by default.
    # References:
    # - From Reusing to Forecasting: Accelerating Diffusion Models with TaylorSeers
    # - Forecast then Calibrate: Feature Caching as ODE for Efficient Diffusion Transformers
    enable_taylorseer: bool = False
    # Default: 1st order TaylorSeer polynomial
    taylorseer_order: int = 1
    # Default: None SCM mask policy (disabled by default)
    scm_steps_mask_policy: str | None = None
    # Default: "dynamic" steps policy for adaptive caching
    scm_steps_policy: str = "dynamic"
    # Used by cache-dit for scm mask generation. If this value changes during inference,
    # we will re-generate the scm mask and refresh the cache context.
    num_inference_steps: int | None = None
    # Force refresh the cache at a specific step index hint, useful for models like
    # GLM-Image (image preprocessing step in editing mode).
    force_refresh_step_hint: int | None = None
    # Policy for force refresh: "once" refreshes only at the hint step,
    # "repeat" refreshes every force_refresh_step_hint steps.
    force_refresh_step_policy: str = "once"

    # step_cache parameters [step_cache only] — DreamZero velocity schedule
    step_cache_dit_enabled: bool = True
    velocity_sim_thresholds: list[float] = field(default_factory=lambda: [0.95, 0.93])
    velocity_skip_countdowns: list[int] = field(default_factory=lambda: [4, 2])
    step_cache_dit_min_history: int = 2
    step_cache_dit_max_history: int = 2

    # Additional parameters that may be passed but not explicitly defined
    _extra_params: dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "DiffusionCacheConfig":
        """
        Create DiffusionCacheConfig from a dictionary.

        Args:
            data: Dictionary containing cache configuration parameters

        Returns:
            DiffusionCacheConfig instance with parameters set from dict
        """
        if not isinstance(data, dict):
            raise TypeError(f"Expected cache config dict, got {type(data)!r}")

        # Get all dataclass field names automatically
        field_names = {f.name for f in fields(cls)}

        # Extract parameters that match dataclass fields (excluding private fields)
        known_params = {k: v for k, v in data.items() if k in field_names and not k.startswith("_")}

        # Store extra parameters
        extra_params = {k: v for k, v in data.items() if k not in field_names}

        # Create instance with known params (missing ones will use defaults)
        # Then update _extra_params after creation since it's a private field
        instance = cls(**known_params, _extra_params=extra_params)
        return instance

    def __getattr__(self, item: str) -> Any:
        """
        Allow access to extra parameters via attribute access.

        This enables accessing parameters that weren't explicitly defined
        in the dataclass fields but were passed in the dict.
        """
        if item == "_extra_params" or item.startswith("_"):
            return object.__getattribute__(self, item)

        extra = object.__getattribute__(self, "_extra_params")
        if item in extra:
            return extra[item]

        raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{item}'")


def resolve_model_class_name(
    model: str | None,
    diffusion_load_format: str = "default",
    revision: str | None = None,
) -> str | None:
    """Resolve the diffusion pipeline class name from the model config.

    Read-only counterpart of ``OmniDiffusionConfig.enrich_config``, safe to call
    client-side. Returns ``None`` if the pipeline can't be determined.
    """
    from vllm.transformers_utils.config import get_hf_file_to_dict

    from vllm_omni.diffusion.utils.hf_utils import get_diffusion_model_index, resolve_native_diffusion_model_class

    if not model:
        return None
    native_model_class = resolve_native_diffusion_model_class(model)
    if native_model_class is not None:
        return native_model_class

    is_lance_subfolder = os.path.basename(str(model).rstrip("/")) in {"Lance_3B", "Lance_3B_Video"}

    # Diffusers models: read _class_name from the pipeline index. Missing
    # local paths can otherwise be interpreted as invalid Hub repo IDs.
    try:
        model_index = get_diffusion_model_index(model, revision=revision)
    except Exception:
        model_index = None
    if model_index is not None:
        return model_index.get("_class_name")
    if diffusion_load_format == "diffusers":
        return "DiffusersAdapterPipeline"

    # Other models: map model_type / architecture from config.json.
    try:
        cfg = get_hf_file_to_dict("config.json", model, revision=revision) or {}
    except Exception:
        cfg = {}
    model_type = cfg.get("model_type")
    architectures = cfg.get("architectures") or []

    from vllm_omni.diffusion.utils.hf_utils import _looks_like_flux3, _looks_like_hidream_o1, is_dm1_flash_config

    if is_dm1_flash_config(cfg):
        return "DM1FlashPipeline"
    if model_type == "praxis":
        return "Praxis1Pipeline"
    if _looks_like_hidream_o1(model, cfg, revision=revision):
        return "HiDreamO1ImagePipeline"
    if _looks_like_flux3(model, cfg):
        return "Flux3Pipeline"
    if model_type == "bagel" or "BagelForConditionalGeneration" in architectures:
        return "BagelPipeline"
    if (
        model_type == "lance"
        or "LancePipeline" in architectures
        or cfg.get("model_name") == "Lance"
        or is_lance_subfolder
    ):
        return "LancePipeline"
    if model_type == "neo_chat":
        return "SenseNovaU1Pipeline"
    if "BailingMM2NativeForConditionalGeneration" in architectures or model_type in (
        "bailingmm_moe_v2_lite",
        "ming_flash_omni",
        "ming_flash_omni_thinker",
    ):
        try:
            transformer_config = get_hf_file_to_dict("transformer/config.json", model, revision=revision)
        except (OSError, ValueError) as exc:
            logger.warning("Could not read Ming transformer metadata for %s: %s", model, exc)
            transformer_config = None
        if isinstance(transformer_config, Mapping) and transformer_config.get("_class_name") == "DiffusionTransformer":
            return "MingImageDiffusionPipeline"
        return "MingImagePipeline"
    if model_type == "nextstep":
        return "NextStep11Pipeline"
    if model_type == "s2v":
        return "WanS2VPipeline"
    if model_type == "vla":
        from vllm_omni.diffusion.utils.hf_utils import _looks_like_dreamzero

        return "DreamZeroPipeline" if _looks_like_dreamzero(model, revision=revision) else None
    if len(architectures) == 1:
        return architectures[0]
    return None


def uses_diffusers_adapter(od_config: object) -> bool:
    """Return whether execution uses the Diffusers adapter backend.

    A custom pipeline takes precedence over ``diffusion_load_format`` in the
    worker, so adapter-specific behavior must only apply when no custom
    pipeline override is configured.
    """
    return (
        getattr(od_config, "custom_pipeline_args", None) is None
        and getattr(od_config, "diffusion_load_format", "default") == "diffusers"
    )


@dataclass
class VideoOutputTransportConfig:
    enable_device_postprocess: bool = False
    enable_registered_shm: bool = False
    enable_borrowed_frames: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.enable_device_postprocess, bool):
            raise TypeError("enable_device_postprocess must be a bool")
        if not isinstance(self.enable_registered_shm, bool):
            raise TypeError("enable_registered_shm must be a bool")
        if not isinstance(self.enable_borrowed_frames, bool):
            raise TypeError("enable_borrowed_frames must be a bool")


@dataclass
class OmniDiffusionConfig:
    """Own resolved diffusion settings and worker-populated runtime state.

    Sharing and deployment state are excluded from construction, representation
    and equality; public inputs pass through ``from_kwargs`` normalization.
    """

    # Model and path configuration (for convenience)
    stage_id: int = 0

    execution_device: str | None = field(default=None, init=False, repr=False)

    model: str | None = None

    model_class_name: str | None = None

    # Multi-stage diffusion role. ``None``/"dit"/"diffusion" run the full
    # pipeline (text-encode + denoise + decode) in one stage. "text_encode"
    # runs only the text encoder and emits prompt embeddings for a downstream
    # diffusion stage (Encode/Generation (EG) disaggregation).
    model_stage: str | None = None

    # Structured diffusion stage role (encode / denoise / decode / full).
    # This supersedes the free-form ``model_stage`` string: it is the
    # model-agnostic axis that drives role-based component loading and stage
    # dispatch so any DiT model can be disaggregated via config. When ``None``
    # it is derived from ``model_stage`` (see ``resolve_diffusion_stage_role``).
    stage_role: str | None = None

    # Optional model-defined startup task. Pipelines may use this to select
    # task-specific components or weights before serving requests.
    task_type: str | None = None

    dtype: torch.dtype = torch.bfloat16

    model_config: dict[str, Any] = field(default_factory=dict)
    tf_model_config: TransformerConfig = field(default_factory=TransformerConfig)

    # Attention
    diffusion_attention_config: "AttentionConfig" = field(default_factory=lambda: AttentionConfig())
    diffusion_attention_schedule: "AttentionScheduleConfig | None" = None
    fa_deterministic: bool = False
    # Run the positive and negative CFG branches as one batched denoiser call
    # when CFG is not split across ranks. Only pipelines that declare
    # ``supports_cfg_batching`` use it; it halves the denoiser calls per step.
    # Off by default: opt in with ``--enable-cfg-batching``.
    enable_cfg_batching: bool = False

    # Running mode
    # mode: ExecutionMode = ExecutionMode.INFERENCE

    # Workload type
    # workload_type: WorkloadType = WorkloadType.T2V

    # Cache strategy (legacy)
    cache_strategy: str = "none"
    parallel_config: DiffusionParallelConfig = field(default_factory=DiffusionParallelConfig)

    # Cache backend configuration (NEW)
    cache_backend: str | None = "none"  # "tea_cache", "deep_cache", etc.
    cache_config: DiffusionCacheConfig | dict[str, Any] = field(default_factory=dict)
    video_output_transport: VideoOutputTransportConfig = field(default_factory=VideoOutputTransportConfig)
    enable_cache_dit_summary: bool = False
    enable_execution_summary: bool = False

    # Prompt-embedding cache. When enabled, ``DiffusionModelRunner`` wraps the
    # pipeline's ``encode_prompt`` so repeated calls with identical prompt
    # arguments (e.g. GRPO rollouts that sample the same prompt many times
    # with different seeds) reuse the text-encoder output instead of re-running
    # it. Safe against inputs that cannot be hashed (tensors, PIL images):
    # those calls transparently bypass the cache.
    enable_prompt_embed_cache: bool = False
    prompt_embed_cache_size: int = 32

    # Opt-in: route per-session world-model state through the shared
    # SessionStateManager (RFC #4480) instead of the model's bespoke cache.
    # Default off; the bespoke path remains the default. A *set*
    # OMNI_DIFFUSION_SESSION_STATE_MANAGER environment variable overrides this
    # in both directions. See docs/features/session_state_manager.md.
    enable_session_state_manager: bool = False

    # Distributed executor backend. ``None`` means auto: ``"uni"`` at
    # ``num_gpus == 1``, ``"mp"`` otherwise. Explicit ``"mp"`` keeps a
    # worker subprocess (process isolation and RPC timeouts).
    distributed_executor_backend: str | None = None
    nccl_port: int | None = None

    # Weight transfer configuration for RL training (pipeline-wide deploy
    # field). A dict matching upstream vLLM ``WeightTransferConfig`` fields
    # (e.g. ``{"backend": "ipc"}``); converted to the typed config when the
    # diffusion VllmConfig is built. ``None`` disables weight transfer.
    weight_transfer_config: dict[str, Any] | None = None

    # Engine backend selection, resolved by ``DiffusionEngine.resolve_engine_class``
    # (mirrors ``DiffusionExecutor.get_class``). Config files use a string:
    # "default" -> DiffusionEngine, or an import path (set e.g. by a deploy
    # config). Programmatic callers may pass a DiffusionEngine subclass
    # directly — hence ``str | type`` (structured-config mirrors should expose
    # the string form only).
    engine_backend: str | type = "default"

    # Local Diffusion KV ownership and cache-layout mode.
    diffusion_kv_mode: DiffusionKVCacheMode = DiffusionKVCacheMode.DENSE_LEGACY
    # Reuse block-aligned, immutable diffusion prefixes across requests when
    # Scheduler-owned paged KV is active.
    enable_prefix_caching: bool = False
    # Maximum number of native BlockTable rows one public request can own
    # (sequences plus independent contexts). The model adapter defines it.
    diffusion_kv_max_rows_per_request: int | None = None

    # Optional override for the diffusion model runner class (import path).
    # Precedence in the worker: this override > the runner declared by the
    # selected engine class (``default_diffusion_model_runner_cls``) > the
    # platform default. Never mutated by engines.
    diffusion_model_runner_cls: str | None = None

    # HuggingFace specific parameters
    trust_remote_code: bool = False
    revision: str | None = None

    num_gpus: int | None = None

    dist_timeout: int | None = None  # timeout for torch.distributed

    # pipeline_config: PipelineConfig = field(default_factory=PipelineConfig, repr=False)

    # LoRA parameters
    controlnet_model_path: str | None = None
    """Local original H3 Fun ControlNet Union safetensors checkpoint."""
    lora_path: str | list[str] | None = None
    lora_scale: float | list[float] = 1.0
    lora_backend: LoRABackend = LoRABackend.PEFT  # available choices: ["peft", "distill"]
    lora_application: str = "runtime"
    enable_moe_lora: bool = False
    max_cpu_loras: int | None = None

    output_type: str = "pil"

    # CPU offload parameters. Keep the public mapping raw so stage configs can
    # serialize it across processes; __post_init__ validates it once and caches
    # the internal typed resolution used at runtime.
    diffusion_offload_config: dict[str, Any] | None = None
    kv_offload_config: dict[str, Any] | None = None
    kv_isolate: bool = False
    # Compatibility aliases. Some model-specific legacy stage lifecycles are
    # intentionally broader than the compact dit/text_encoder selector.
    # When enabled, DiT and encoders swap GPU access (mutual exclusion):
    # - Text encoders run on GPU while DiT is on CPU
    # - DiT runs on GPU while encoders are on CPU
    enable_cpu_offload: bool = False
    # Layer-wise offloading (block-level offloading) parameters
    enable_layerwise_offload: bool = False
    # Distributed layer-wise offloading with H2D + AllGather overlap (RFC-1)
    enable_distributed_layerwise_offload: bool = False
    # Sub-module level offloading: stream attn/mlp/adaln weights independently
    # within each DiT block, overlapping H2D with sub-module compute.
    enable_submodule_offload: bool = False
    # If True: shard weights 1/dp_size + AllGather (saves CPU memory, requires
    # concurrent requests in DP mode). If False: each rank streams the standard
    # loader's rank-local tensors (including TP-local shards) via H2D only.
    # This avoids AllGather synchronization, while host memory follows the
    # loader's existing rank-local layout instead of adding a second DP shard.
    dlo_use_allgather: bool = True
    dlo_chunk_size_mb: int = 64
    # Leading main-DiT blocks kept resident by distributed layerwise offload.
    dlo_resident_layers: int = 0
    mh_moe_num_head_groups: int = 0
    mh_moe_prefetch_overlap_layers: int = 0
    # Final-layout Host Weight Runtime policy. The loader only activates this
    # for eligible no-AllGather DLO; all other configurations preserve their
    # existing loader/storage path.
    host_weight_runtime_mode: str = "disabled"
    host_weight_runtime_root: str | None = None
    # Optional per-worker ceiling for registering final-layout HWR mappings.
    # Zero adds no ceiling; pin_cpu_memory controls whether registration is tried.
    dlo_host_registration_limit_gib: float = 0.0

    pin_cpu_memory: bool = True  # Use pinned memory for faster transfers when offloading

    # VAE memory optimization parameters
    vae_use_slicing: bool = False
    vae_use_tiling: bool = False
    vae_stack_tiles: bool = True
    vae_tile_auto_batch: bool = False
    vae_tile_graph: bool = False
    # Wan VAE decoder fast path. ``"lossless"`` installs the bit-exact fused
    # kernels on every diffusers Wan VAE, ``"channels_last"`` additionally
    # converts decoder convolution weights to channels-last memory format and
    # fuses RMSNorm+SiLU (faster, not bit-exact), ``"off"`` keeps the reference
    # diffusers implementation.
    vae_fast_path: str = "lossless"
    # Independent encoder fast path for the residual, patchified Wan VAE used
    # by Cosmos3. Levels have the same numerical contract as the decoder.
    vae_encode_fast_path: str = "lossless"
    # Latent frames per spatial-shard decode chunk after the first; None selects
    # min(4, spatial group size) for installed channels_last, otherwise 1.
    vae_spatial_temporal_chunk_size: int | None = None

    # STA (Sliding Tile Attention) parameters
    mask_strategy_file_path: str | None = None
    # STA_mode: STA_Mode = STA_Mode.STA_INFERENCE
    skip_time_steps: int = 15

    # Reuse upstream kernel selection; "auto" preserves platform defaults.
    moe_backend: str = "auto"
    linear_backend: str = "auto"

    # Compilation
    enforce_eager: bool = False
    # Capture fixed-shape KV-cache decode (denoising) steps into CUDA graphs.
    # Currently only Qwen-Image-2.1's transformer implements this; other models
    # ignore the flag. This is a per-model diffusion path, independent of the
    # AR engine's ``compilation_config.cudagraph_mode`` (which does not apply
    # to diffusion stages). It stacks with ``diffusion_compile_granularity``:
    # the DiT blocks are still torch.compile'd and graph capture records the
    # compiled (fused) kernels, while inductor's own cudagraphs stay off.
    # ``enforce_eager=True`` forces eager decode and
    # disables capture regardless of this flag; unsupported configurations
    # (SP/TP, ring, HSDP, dynamic LoRA, padded masks, quantized prefix KV, or
    # a second in-flight request aliasing the same graph key) log and fall
    # back to eager decode.
    enable_cuda_graph_decode: bool = True
    # Opt-in retention of captured decode-graph entries across requests
    # (#8586 A2, Qwen-Image-2.1). None defers to the transformer constructor /
    # checkpoint default (False): idle entries are dropped each request
    # (#8831 reclaim). True keeps idle entries for re-adoption so a repeated
    # key replays without recapture, trading VRAM (one prefix K/V copy per
    # retained entry, bounded by the cuda_graph_max_decode_graphs LRU cap —
    # entries, not bytes) for recapture latency. Set via
    # --cuda-graph-persistent-decode or the stage YAML field of the same name;
    # only effective when enable_cuda_graph_decode is on.
    cuda_graph_persistent_decode: bool | None = None
    # Controls the generic compilation path used when a pipeline does not
    # provide its own setup_compile() implementation.
    diffusion_compile_granularity: str = "regional"
    diffusion_compile_dynamic: bool = True
    # Capture the per-step denoise forward into a device graph (CUDA graph /
    # XPU graph) and replay it for the following steps. Off by default: it only
    # pays on a launch-bound denoise step, and pipelines opt in explicitly (see
    # vllm_omni/diffusion/graph.py for the safety requirements).
    diffusion_use_graph: bool = False
    # With diffusion_use_graph: drop the captured denoise graphs after each denoise
    # loop so their memory pools are free for VAE decode. Every request then
    # recaptures, trading the reuse across requests for lower peak memory.
    diffusion_graph_release_after_denoise: bool = False

    # Parallel weight loading (for faster diffusion model startup)
    enable_multithread_weight_load: bool = True
    enable_broadcast_weight_load: bool = False
    num_weight_load_threads: int = 4

    weight_backend: str = "legacy"
    diffusion_offload: str | None = None
    diffusion_offload_policy: Mapping[str, Any] | str | None = None
    host_registration_limit_gib: float = 0.0
    max_lora_rank: int | None = None
    # Read rank-local checkpoint slices into sharded storage.
    hsdp_weight_load_strategy: str = "full"

    # Enable sleep mode
    enable_sleep_mode: bool = False

    disable_autocast: bool = False

    # VSA parameters
    VSA_sparsity: float = 0.0  # inference/validation sparsity

    # V-MoBA parameters
    moba_config_path: str | None = None
    # moba_config: dict[str, Any] = field(default_factory=dict)

    # Master port for distributed inference
    # TODO: do not hard code
    master_port: int | None = None

    # Worker extension class for custom functionality
    worker_extension_cls: str | None = None

    # Internal transport of explicit stage runtime.env to remote Ray actors.
    ray_worker_env: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    # Custom pipeline arguments for custom pipelines
    custom_pipeline_args: dict[str, Any] | None = None

    # Diffusion model loading format
    # "default", "custom_pipeline", "dummy", "diffusers" (HF diffusers adapter)
    diffusion_load_format: str = "default"

    # Diffusers adapter kwargs
    # kwargs forwarded to DiffusionPipeline.from_pretrained()
    diffusers_load_kwargs: dict[str, Any] = field(default_factory=dict)
    # kwargs forwarded to pipeline.__call__()
    diffusers_call_kwargs: dict[str, Any] = field(default_factory=dict)
    # Actual diffusers pipeline object (to determine inputs of the dummy run)
    diffusers_pipeline_cls: type[diffusers.DiffusionPipeline] | None = None  # pyright: ignore[reportPrivateImportUsage]

    # http server endpoint config, would be ignored in local mode
    host: str | None = None
    port: int | None = None

    scheduler_port: int = 5555

    # Stage verification
    enable_stage_verification: bool = True

    # Prompt text file for batch processing
    prompt_file_path: str | None = None

    # model paths for correct deallocation
    model_paths: dict[str, str] = field(default_factory=dict)
    model_loaded: dict[str, bool] = field(
        default_factory=lambda: {
            "transformer": True,
            "vae": True,
            "text_encoder": True,
            "vae_encoder": True,
        }
    )
    override_transformer_cls_name: str | None = None

    # # DMD parameters
    # dmd_denoising_steps: List[int] | None = field(default=None)

    # MoE parameters used by Wan2.2
    boundary_ratio: float | None = None
    # Scheduler flow_shift for Wan2.2 (12.0 for 480p, 5.0 for 720p)
    flow_shift: float | None = None

    # Support multi-image inputs and expose any model-specific request limit
    # through a generic config field so serving code stays model-agnostic.
    supports_multimodal_inputs: bool = False
    max_multimodal_image_inputs: int | None = None
    supports_mixed_reference_inputs: bool = False

    log_level: str = "info"

    # Omni configuration (injected from stage config)
    omni_kv_config: dict[str, Any] = field(default_factory=dict)
    # Native vLLM KV connector configuration. PR0 only assembles the connector;
    # the native page data path is owned by the follow-up landing PR.
    kv_transfer_config: "KVTransferConfig | None" = None
    additional_config: dict[str, Any] = field(default_factory=dict)

    profiler_config: "ProfilerConfig | dict[str, Any] | None" = None

    # Model-specific function for collecting CFG KV caches (set at runtime)
    cfg_kv_collect_func: Any | None = None

    # Conditioning keys fetched from the upstream stage over the omni connector
    # rather than carried inline through the orchestrator. Empty disables the
    # worker-side connector receive path.
    stage_input_payload_keys: tuple[str, ...] = ()
    stage_input_optional_payload_keys: tuple[str, ...] = ()

    # Keys handed to the next stage over the omni connector. Empty disables the
    # worker-side connector send path.
    stage_output_payload_keys: tuple[str, ...] = ()

    # Quantization: str method name, dict config, QuantizationConfig, or None.
    # str is resolved to {"method": <str>} internally.
    # Per-component: {"transformer": {"method": "fp8"}, "vae": None}
    quantization_config: str | QuantizationConfig | dict[str, Any] | None = None
    # Internal provenance, retained across config projection and worker transport.
    quantization_config_is_auto_detected: bool = False
    # Explicit runtime override for ModelOpt FP8 diffusion checkpoints. This
    # does not enable FP8 by itself; it only selects CUTLASS once the checkpoint
    # has already resolved to vLLM's ModelOpt FP8 linear method.
    force_cutlass_fp8: bool = False
    # FlashInfer autotune for diffusion GEMMs: the first request of each new shape runs in FlashInfer's tune mode
    # and later ones reuse the tactics, cached per rank across restarts. Without it the stage keeps FlashInfer's
    # heuristic tactics, because vLLM autotunes FlashInfer only in its LLM worker warm-up. None (default) = auto:
    # on for CUDA SM100+ with FlashInfer installed; True / False force it. The first request of a new shape is slower.
    diffusion_flashinfer_autotune: bool | None = None

    # Runtime diffusion attention method (not vLLM's --kv-cache-dtype for AR models).
    # None/"auto" keeps native dtype; other values are validated by the selected backend.
    diffusion_kv_cache_dtype: str | None = None
    # Optional skip selectors for KV-cache quantization. Format: "0-9,20,25-30".
    # Listed steps/layers skip quantization; others keep quantized execution.
    diffusion_kv_cache_skip_steps: str | None = None
    diffusion_kv_cache_skip_layers: str | None = None
    diffusion_kv_cache_skip_step_indices: set[int] | None = None
    diffusion_kv_cache_skip_layer_indices: set[int] | None = None

    # Diffusion pipeline Profiling config
    enable_diffusion_pipeline_profiler: bool = False

    # Mixed-resolution batch packing (MixFusion). Server-level default for the
    # scheduler shape-relaxation and the pipeline ragged-latent pass; requests
    # can still opt in/out per-request via extra_args.
    enable_mixfusion: bool = False
    mixfusion_min_chunk_tokens: int = 256
    mixfusion_max_chunks: int = 128

    # Step mode settings
    step_execution: bool = False

    # Streaming mode settings
    streaming_output: bool = False  # Start (video) generation with initial prompt, but streaming output in chunks

    # Maximum number of sequences to generate in a batch
    max_num_seqs: int = 1

    # Native vLLM KV-cache sizing inputs used only by paged_scheduler mode.
    # These mirror the structured stage cache/scheduler config until all
    # diffusion runtime construction consumes VllmOmniConfig directly.
    kv_cache_memory_bytes: int | None = None
    gpu_memory_utilization: float = 0.9
    max_num_batched_tokens: int | None = None
    max_model_len: int | None = None

    # Request-mode batch admission: wait briefly for compatible requests to
    # accumulate in the scheduler waiting queue before the first schedule() of
    # a wave.  Improves fused forward batch sizes under bursty HTTP ingress.
    # 0 disables admission. None resolves to
    # HSDP_DATA_PARALLEL_DEFAULT_BATCH_WAIT_MS with hsdp_data_parallel, else 0.
    request_batch_max_wait_ms: float | None = None

    # Supplementary model specific parameters
    extras: dict[str, Any] = field(default_factory=dict)

    weight_sharing: "SharedWeightGroupConfig | None" = field(default=None, init=False, repr=False, compare=False)
    deployment_id: str | None = field(default=None, init=False, repr=False, compare=False)

    @property
    def is_moe(self) -> bool:
        num_experts = self.tf_model_config.get("num_experts", None)
        if not isinstance(num_experts, (list, tuple, int)):
            return False
        if isinstance(num_experts, int):
            return num_experts > 0

        if isinstance(num_experts, (list, tuple)):
            return any(isinstance(n, int) and n > 0 for n in num_experts)

        return False

    def _resolve_master_port(self) -> int:
        """Resolve torch.distributed master port without unnecessary random jitter.

        Precedence:
        1. ``MASTER_PORT`` environment variable (set by orchestrators for multi-replica launch).
        2. Explicit ``master_port`` passed at construction time.
        3. An OS-assigned ephemeral port when neither is provided.
        """
        from vllm.utils.network_utils import get_open_port

        from vllm_omni.diffusion import envs

        env_port = envs.MASTER_PORT
        if env_port is not None:
            return self.settle_port(env_port, port_inc=37)
        if self.master_port is not None:
            return self.settle_port(self.master_port, port_inc=37)
        return self.settle_port(get_open_port(), port_inc=37)

    def settle_port(self, port: int, port_inc: int = 42, max_attempts: int = 100) -> int:
        """
        Find an available port with retry logic.

        Args:
            port: Initial port to check
            port_inc: Port increment for each attempt
            max_attempts: Maximum number of attempts to find an available port

        Returns:
            An available port number

        Raises:
            RuntimeError: If no available port is found after max_attempts
        """
        attempts = 0
        original_port = port

        while attempts < max_attempts:
            if is_port_available(port):
                if attempts > 0:
                    logger.info(f"Port {original_port} was unavailable, using port {port} instead")
                return port

            attempts += 1
            if port < 60000:
                port += port_inc
            else:
                # Wrap around with randomization to avoid collision
                port = 5000 + random.randint(0, 1000)

        raise RuntimeError(
            f"Failed to find available port after {max_attempts} attempts (started from port {original_port})"
        )

    def __post_init__(self):
        """Normalize terminal settings and initialize validated runtime metadata.

        Malformed or incompatible policy and legacy controls raise ConfigError
        or ValueError before runtime initialization. Existing engine fields keep
        their own validation, defaulting and metadata-loading behavior.
        """
        self.weight_backend = validate_weight_backend(self)
        if self.weight_backend == "unified":
            for name in _UNIFIED_BOOLEAN_FLAGS:
                setattr(self, name, _as_bool(getattr(self, name)))
        from vllm_omni.diffusion.kv_offload_config import parse_reference_kv_config, validate_kv_isolate

        if type(self.dlo_chunk_size_mb) is not int or self.dlo_chunk_size_mb <= 0:
            raise ValueError(f"dlo_chunk_size_mb must be a positive integer, got {self.dlo_chunk_size_mb!r}")
        if type(self.mh_moe_num_head_groups) is not int or self.mh_moe_num_head_groups < 0:
            raise ValueError(
                f"mh_moe_num_head_groups must be a non-negative integer, got {self.mh_moe_num_head_groups!r}"
            )
        if (
            type(self.mh_moe_prefetch_overlap_layers) is not int
            or self.mh_moe_prefetch_overlap_layers not in MH_MOE_PREFETCH_OVERLAP_LAYERS
        ):
            raise ValueError(
                f"mh_moe_prefetch_overlap_layers must be one of {MH_MOE_PREFETCH_OVERLAP_LAYERS}, "
                f"got {self.mh_moe_prefetch_overlap_layers!r}"
            )

        validate_kv_isolate(self.kv_isolate)
        if not self.kv_isolate:
            parse_reference_kv_config(self.kv_offload_config)
        if self.hsdp_weight_load_strategy not in {"full", "pre_sharded"}:
            raise ValueError(
                f"hsdp_weight_load_strategy must be 'full' or 'pre_sharded', got {self.hsdp_weight_load_strategy!r}"
            )
        from vllm_omni.diffusion.offloader.config import (
            DIT_COMPONENT,
            OffloadStrategy,
            materialize_legacy_offload_flags,
            resolve_offload,
        )

        self.stage_input_payload_keys = tuple(self.stage_input_payload_keys)
        self.stage_input_optional_payload_keys = tuple(self.stage_input_optional_payload_keys)
        self.stage_output_payload_keys = tuple(self.stage_output_payload_keys)
        for name in ("vae_tile_auto_batch", "vae_tile_graph"):
            enabled = getattr(self, name)
            if not isinstance(enabled, bool):
                raise TypeError(f"{name} must be a bool, got {type(enabled)!r}")
            if enabled and not self.vae_use_tiling:
                raise ValueError(f"{name}=True requires vae_use_tiling=True")
        if self.vae_spatial_temporal_chunk_size is not None and (
            isinstance(self.vae_spatial_temporal_chunk_size, bool)
            or not isinstance(self.vae_spatial_temporal_chunk_size, int)
            or self.vae_spatial_temporal_chunk_size < 1
        ):
            raise ValueError("vae_spatial_temporal_chunk_size must be a positive integer")
        if self.vae_fast_path not in VAE_FAST_PATH_LEVELS:
            raise ValueError(f"vae_fast_path must be one of {list(VAE_FAST_PATH_LEVELS)}, got {self.vae_fast_path!r}")
        kernels = KernelConfig(moe_backend=self.moe_backend, linear_backend=self.linear_backend)
        self.moe_backend = kernels.moe_backend
        self.linear_backend = kernels.linear_backend

        if self.vae_encode_fast_path not in VAE_FAST_PATH_LEVELS:
            raise ValueError(
                f"vae_encode_fast_path must be one of {list(VAE_FAST_PATH_LEVELS)}, got {self.vae_encode_fast_path!r}"
            )
        if self.diffusion_compile_granularity not in {"regional", "full"}:
            raise ValueError(
                "diffusion_compile_granularity must be 'regional' or 'full', "
                f"got {self.diffusion_compile_granularity!r}"
            )
        if not isinstance(self.diffusion_compile_dynamic, bool):
            raise TypeError(f"diffusion_compile_dynamic must be a bool, got {type(self.diffusion_compile_dynamic)!r}")
        if not isinstance(self.diffusion_use_graph, bool):
            raise TypeError(f"diffusion_use_graph must be a bool, got {type(self.diffusion_use_graph)!r}")
        if not isinstance(self.diffusion_graph_release_after_denoise, bool):
            raise TypeError(
                "diffusion_graph_release_after_denoise must be a bool, "
                f"got {type(self.diffusion_graph_release_after_denoise)!r}"
            )
        self.diffusion_kv_mode = parse_diffusion_kv_cache_mode(self.diffusion_kv_mode)
        if not isinstance(self.enable_prefix_caching, bool):
            raise TypeError("enable_prefix_caching must be a bool")
        if self.enable_prefix_caching and self.diffusion_kv_mode is not DiffusionKVCacheMode.PAGED_SCHEDULER:
            raise ValueError(
                "enable_prefix_caching=True requires diffusion_kv_mode='paged_scheduler'; "
                "set diffusion_kv_mode='paged_scheduler' or disable enable_prefix_caching"
            )
        if self.enable_prefix_caching and self.enable_sleep_mode:
            raise ValueError(
                "Diffusion prefix caching cannot be combined with sleep mode: "
                "sleep discards KV pages without invalidating cached prefixes; "
                "disable enable_prefix_caching or enable_sleep_mode"
            )
        if self.diffusion_kv_max_rows_per_request is not None and (
            type(self.diffusion_kv_max_rows_per_request) is not int or self.diffusion_kv_max_rows_per_request <= 0
        ):
            raise ValueError("diffusion_kv_max_rows_per_request must be a positive integer when set")
        if (
            self.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER
            and self.diffusion_kv_max_rows_per_request is None
        ):
            raise ValueError("paged_scheduler requires diffusion_kv_max_rows_per_request to be set")
        if self.kv_cache_memory_bytes is not None and self.kv_cache_memory_bytes < 0:
            raise ValueError("kv_cache_memory_bytes must be non-negative")
        if not 0.0 < self.gpu_memory_utilization <= 1.0:
            raise ValueError("gpu_memory_utilization must be in (0, 1]")
        if self.max_num_batched_tokens is not None and self.max_num_batched_tokens <= 0:
            raise ValueError("max_num_batched_tokens must be positive")
        if self.max_model_len is not None and self.max_model_len != -1 and self.max_model_len <= 0:
            raise ValueError("max_model_len must be positive or -1")

        if self.omni_kv_config is None:
            self.omni_kv_config = {}
        elif isinstance(self.omni_kv_config, Mapping):
            self.omni_kv_config = dict(self.omni_kv_config)
        else:
            raise TypeError("omni_kv_config must be a mapping")
        if self.diffusion_kv_mode is DiffusionKVCacheMode.PAGED_SCHEDULER and self.omni_kv_config.get(
            "need_recv_cache", False
        ):
            raise ValueError(
                "paged_scheduler Diffusion KV does not support imported AR KV; "
                "disable need_recv_cache until connector-aware import is implemented"
            )

        if self.kv_transfer_config is not None:
            from vllm_omni.diffusion.diffusion_kv.kv_connector import parse_kv_transfer_config

            if any(self.omni_kv_config.get(name, False) for name in ("need_send_cache", "need_recv_cache")):
                raise ValueError(
                    "native kv_transfer_config cannot be combined with legacy omni_kv_config transfer; "
                    "configure exactly one KV transfer path"
                )
            if self.diffusion_kv_mode is not DiffusionKVCacheMode.PAGED_SCHEDULER:
                raise ValueError("native kv_transfer_config requires diffusion_kv_mode='paged_scheduler'")
            self.kv_transfer_config = parse_kv_transfer_config(self.kv_transfer_config)
            if self.enable_prefix_caching and self.kv_transfer_config is not None:
                raise ValueError(
                    "Diffusion prefix caching cannot be combined with native kv_transfer_config; "
                    "disable enable_prefix_caching for AR KV import or remove kv_transfer_config for local DiT reuse"
                )
            if self.enable_sleep_mode:
                raise ValueError("Native KV transfer does not support sleep mode: registered pages must remain mapped")

        self.master_port = self._resolve_master_port()
        if self.request_batch_max_wait_ms is not None:
            self.request_batch_max_wait_ms = float(self.request_batch_max_wait_ms)
            if not math.isfinite(self.request_batch_max_wait_ms) or self.request_batch_max_wait_ms < 0:
                raise ValueError(
                    "request_batch_max_wait_ms must be a finite non-negative number, "
                    f"got {self.request_batch_max_wait_ms}."
                )
        if self.flow_shift is not None:
            self.flow_shift = normalize_shift(self.flow_shift, name="flow_shift")

        if isinstance(self.profiler_config, dict):
            from vllm.config import ProfilerConfig

            self.profiler_config = ProfilerConfig(**self.profiler_config)

        if self.additional_config is None:
            self.additional_config = {}
        elif isinstance(self.additional_config, Mapping):
            self.additional_config = dict(self.additional_config)
        else:
            raise TypeError(f"additional_config must be a mapping or None, got {type(self.additional_config)!r}")

        # Convert parallel_config dict/DictConfig to DiffusionParallelConfig
        # Use Mapping to handle both plain dicts and OmegaConf DictConfig
        if isinstance(self.parallel_config, Mapping):
            self.parallel_config = DiffusionParallelConfig.from_dict(dict(self.parallel_config))
        elif not isinstance(self.parallel_config, DiffusionParallelConfig):
            self.parallel_config = DiffusionParallelConfig()

        if self.num_gpus is None:
            if self.parallel_config is not None:
                self.num_gpus = self.parallel_config.world_size
            else:
                self.num_gpus = 1

        self.parallel_config.resolve_data_parallel_size(self.num_gpus)
        if (
            self.parallel_config.hsdp_data_parallel
            and self.cache_backend not in (None, "none")
            and self.cache_backend not in HSDP_DATA_PARALLEL_CACHE_BACKENDS
        ):
            raise ValueError(
                f"cache_backend={self.cache_backend!r} cannot be combined with hsdp_data_parallel: "
                "rank-local cache decisions can skip different FSDP weight collectives. "
                f"Use one of {sorted(HSDP_DATA_PARALLEL_CACHE_BACKENDS)} or disable cache_backend."
            )
        if self.request_batch_max_wait_ms is None:
            self.request_batch_max_wait_ms = (
                HSDP_DATA_PARALLEL_DEFAULT_BATCH_WAIT_MS if self.parallel_config.hsdp_data_parallel else 0.0
            )
        # Resolve offload only after DP/SP normalization so cached policy
        # validation observes the actual execution topology.
        from vllm_omni.diffusion.weight_management.policy import parse_unified_config
        from vllm_omni.diffusion.weight_management.startup import is_unified

        unified_policy = None
        if is_unified(self):
            unified_policy = parse_unified_config(self)
            offload_strategy = OffloadStrategy.NONE
        else:
            offload_strategy = materialize_legacy_offload_flags(self)
        validate_diffusion_policy_options(self)
        # Match vLLM's config flow: parse entrypoint shorthands before the
        # config object is built, and keep a single runtime truth source.
        self.diffusion_attention_config = build_attention_config(self.diffusion_attention_config)
        # Parsed before the 'full' check, which needs the normalized value: a schedule without
        # profiles parses to None.
        self.diffusion_attention_schedule = parse_attention_schedule_config(self.diffusion_attention_schedule)

        if self.diffusion_compile_granularity == "full":
            incompatible_features = []
            assert self.parallel_config.sequence_parallel_size is not None
            if self.parallel_config.use_hsdp:
                incompatible_features.append("HSDP")
            ring_recipe = (
                self.diffusion_attention_config.strategy is not None
                and self.parallel_config.ring_degree == self.parallel_config.sequence_parallel_size
            )
            if self.parallel_config.sequence_parallel_size > 1 and not ring_recipe:
                incompatible_features.append("sequence parallelism")
            if offload_strategy is not OffloadStrategy.NONE:
                incompatible_features.append(
                    {
                        OffloadStrategy.MODEL_LEVEL: "CPU offload",
                        OffloadStrategy.LAYER_WISE: "layerwise offload",
                        OffloadStrategy.DISTRIBUTED_LAYER_WISE: "distributed layerwise offload",
                        OffloadStrategy.SUBMODULE: "submodule offload",
                    }[offload_strategy]
                )
            if unified_policy is not None:
                incompatible_features.append("diffusion offload")
            if self.diffusion_attention_schedule is not None:
                # The scheduled_attention op and its eager fallback are tested only under
                # regional compilation.
                incompatible_features.append("diffusion_attention_schedule profiles")
            if incompatible_features:
                features = ", ".join(incompatible_features)
                from vllm_omni.diffusion.weight_management.errors import ConfigError

                error_type = ConfigError if is_unified(self) else ValueError
                error = error_type(
                    "diffusion_compile_granularity='full' is incompatible with "
                    f"{features}; use 'regional' compilation instead"
                )
                if isinstance(error, ConfigError):
                    error.stage_id = self.stage_id
                raise error

        # Convert string dtype to torch.dtype if needed
        if isinstance(self.dtype, str):
            dtype_map = {
                "auto": torch.bfloat16,
                "bfloat16": torch.bfloat16,
                "bf16": torch.bfloat16,
                "float16": torch.float16,
                "fp16": torch.float16,
                "half": torch.float16,
                "float32": torch.float32,
                "fp32": torch.float32,
                "float": torch.float32,
            }
            dtype_lower = self.dtype.lower()
            if dtype_lower in dtype_map:
                self.dtype = dtype_map[dtype_lower]
            else:
                logger.warning(f"Unknown dtype string '{self.dtype}', defaulting to bfloat16")
                self.dtype = torch.bfloat16

        # Convert cache_config dict to DiffusionCacheConfig if needed
        if isinstance(self.cache_config, dict):
            self.cache_config = DiffusionCacheConfig.from_dict(self.cache_config)
        elif not isinstance(self.cache_config, DiffusionCacheConfig):
            # If it's neither dict nor DiffusionCacheConfig, convert to empty config
            self.cache_config = DiffusionCacheConfig()

        if self.video_output_transport is None:
            self.video_output_transport = VideoOutputTransportConfig()
        elif isinstance(self.video_output_transport, Mapping):
            self.video_output_transport = VideoOutputTransportConfig(**dict(self.video_output_transport))
        elif not isinstance(self.video_output_transport, VideoOutputTransportConfig):
            raise TypeError("video_output_transport must be a VideoOutputTransportConfig or mapping")

        # Auto-detect quantization from TransformerConfig if not explicitly set.
        # This covers the case where tf_model_config is passed at construction
        # time. For late (post-construction) assignment, callers should use
        # set_tf_model_config() which propagates quant_config automatically.
        self._propagate_quantization_from_tf_config(self.tf_model_config)

        # Resolve quantization_config: str/dict -> QuantizationConfig via build_quant_config.
        if self.quantization_config is not None:
            if isinstance(self.quantization_config, QuantizationConfig):
                pass  # Already built
            elif isinstance(self.quantization_config, str):
                self.quantization_config = build_quant_config(self.quantization_config)
            elif isinstance(self.quantization_config, Mapping):
                self.quantization_config = build_quant_config(dict(self.quantization_config))
            else:
                raise TypeError(
                    f"quantization_config must be str, dict, QuantizationConfig, or None, "
                    f"got {type(self.quantization_config)!r}"
                )

        if self.diffusion_attention_schedule is not None:
            configs = {"baseline": self.diffusion_attention_config}
            configs.update(
                (f"profile {name!r}", profile) for name, profile in self.diffusion_attention_schedule.profiles.items()
            )
            for source, config in configs.items():
                for role, spec in (("default", config.default), *config.per_role.items()):
                    if isinstance(spec, BlockSparseAttentionSpec):
                        raise ValueError(
                            f"diffusion_attention_schedule does not support block_sparse in {source} ({role}); "
                            "use block_sparse with fixed roles or remove it from the scheduled configuration."
                        )
        if self.parallel_config.allgather_degree > 1:
            for config in (
                self.diffusion_attention_config,
                *(self.diffusion_attention_schedule.profiles.values() if self.diffusion_attention_schedule else ()),
            ):
                for spec in (config.default, *config.per_role.values()):
                    block_sparse = getattr(spec, "block_sparse", None)
                    parallel = block_sparse.parallel if block_sparse is not None else None
                    if parallel is not None and not parallel.get("rainfusion_reorder_hoist", True):
                        raise ValueError(
                            "CP x Ulysses requires rainfusion_reorder_hoist=true; otherwise use pure Ulysses"
                        )

        from vllm_omni.diffusion.attention.strategy import validate_strategy_runtime

        validate_strategy_runtime(self)
        validate_kv_cache_dtype_vs_attention_specs(
            self.diffusion_kv_cache_dtype, self.diffusion_attention_config, self.diffusion_attention_schedule
        )
        self.diffusion_kv_cache_skip_step_indices = parse_kv_cache_skip_selector(self.diffusion_kv_cache_skip_steps)
        self.diffusion_kv_cache_skip_layer_indices = parse_kv_cache_skip_selector(self.diffusion_kv_cache_skip_layers)

        if self.lora_application not in ("runtime", "merged", "startup-merge"):
            raise ValueError("lora_application must be runtime, merged, or startup-merge")
        if self.lora_application == "merged":
            if self.lora_backend != LoRABackend.PEFT:
                raise ValueError("Merged LoRA requires lora_backend='peft'")
            if self.quantization_config is not None or self.parallel_config.use_hsdp:
                raise ValueError("Merged LoRA requires unquantized weights without HSDP")
            if offload_strategy is not OffloadStrategy.NONE or unified_policy is not None:
                raise ValueError("Merged LoRA does not support inference weight offloading")
            if self.is_moe:
                raise ValueError("Merged LoRA does not support MoE adapters")
            if (
                self.weight_transfer_config is not None
                and self.weight_transfer_config.get("backend") != "omni_lora_ipc"
            ):
                raise ValueError("Merged LoRA weight updates require backend='omni_lora_ipc'")
        elif self.weight_transfer_config is not None and self.weight_transfer_config.get("backend") == "omni_lora_ipc":
            raise ValueError("omni_lora_ipc requires lora_application='merged'")
        if self.lora_application == "startup-merge":
            if self.lora_backend != LoRABackend.PEFT:
                raise ValueError("startup-merge requires lora_backend='peft'")
            if isinstance(self.lora_path, list) and len(self.lora_path) == 1:
                self.lora_path = self.lora_path[0]
            if not isinstance(self.lora_path, str) or not self.lora_path:
                raise ValueError("startup-merge requires exactly one startup lora_path")
            if isinstance(self.lora_scale, list) and len(self.lora_scale) == 1:
                self.lora_scale = self.lora_scale[0]
            if isinstance(self.lora_scale, list) or not math.isfinite(self.lora_scale):
                raise ValueError("startup-merge requires one finite lora_scale")
            if self.parallel_config.use_hsdp or self.enable_sleep_mode:
                raise ValueError("startup-merge does not support HSDP or sleep mode")
            if offload_strategy in (
                OffloadStrategy.MODEL_LEVEL,
                OffloadStrategy.LAYER_WISE,
                OffloadStrategy.SUBMODULE,
            ) and resolve_offload(self).offloads(DIT_COMPONENT):
                raise ValueError("startup-merge only supports distributed layerwise offload (DLO) for the DiT")
            if offload_strategy is OffloadStrategy.DISTRIBUTED_LAYER_WISE and (
                self.step_execution or self.streaming_output
            ):
                raise ValueError("startup-merge with DLO requires request-mode generation")
            if self.weight_transfer_config is not None or self.host_weight_runtime_mode != "disabled":
                raise ValueError("startup-merge does not support weight transfer or host weight artifacts")
        if self.max_cpu_loras is None:
            self.max_cpu_loras = 1
        elif self.max_cpu_loras < 1:
            raise ValueError("max_cpu_loras must be >= 1 for diffusion LoRA")

        validate_host_weight_runtime_options(
            mode=self.host_weight_runtime_mode,
            root=self.host_weight_runtime_root,
        )
        self.dlo_host_registration_limit_gib = validate_dlo_host_registration_options(
            limit_gib=self.dlo_host_registration_limit_gib,
            enable_dlo=(self.enable_distributed_layerwise_offload or self.enable_submodule_offload),
            use_allgather=self.dlo_use_allgather,
            hwr_mode=self.host_weight_runtime_mode,
        )

        if is_unified(self):
            from vllm_omni.diffusion.weight_management.policy import check_late

            check_late(self)

        if self.diffusion_load_format != "diffusers" and (self.diffusers_load_kwargs or self.diffusers_call_kwargs):
            raise ValueError(
                "diffusers_load_kwargs and diffusers_call_kwargs are only "
                "valid together with diffusion_load_format=diffusers"
            )

        # when use hf offline, replace model to local model path
        # align with ar stage behavior, see vllm/engine/arg_utils.py
        if huggingface_hub.constants.HF_HUB_OFFLINE and self.model:
            model_id = self.model
            self.model = get_model_path(self.model, self.revision)
            if model_id != self.model:
                logger.info(
                    "HF_HUB_OFFLINE is True, replace model_id [%s] to model_path [%s]",
                    model_id,
                    self.model,
                )

    @property
    def offload_enabled(self) -> bool:
        """Whether the selected weight backend uses generic weight offloading."""
        from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

        return execution_offload_facts(self).enabled

    @property
    def is_single_file(self) -> bool:
        return isinstance(self.model, str) and os.path.isfile(self.model)

    def _propagate_quantization_from_tf_config(self, tf_config: "TransformerConfig") -> None:
        if tf_config.quant_config is None:
            return

        is_checkpoint_fp8 = bool(getattr(tf_config.quant_config, "is_checkpoint_fp8_serialized", False))
        is_checkpoint_nvfp4 = bool(getattr(tf_config.quant_config, "is_checkpoint_nvfp4_serialized", False))
        should_use_checkpoint_config = (
            self.quantization_config is None
            or (is_checkpoint_fp8 and self._is_generic_fp8_quant_config(self.quantization_config))
            or (is_checkpoint_nvfp4 and self._is_generic_nvfp4_quant_config(self.quantization_config))
        )
        if should_use_checkpoint_config:
            if self.quantization_config is None:
                self.quantization_config_is_auto_detected = True
            self.quantization_config = tf_config.quant_config
            logger.info(
                "Auto-detected quantization '%s' from model config",
                tf_config.quant_method,
            )

    @staticmethod
    def _is_generic_fp8_quant_config(quant_config: object) -> bool:
        if isinstance(quant_config, str):
            return quant_config.lower() == "fp8"
        if isinstance(quant_config, Mapping):
            method = quant_config.get("method", quant_config.get("quant_method"))
            return isinstance(method, str) and method.lower() == "fp8"
        if hasattr(quant_config, "get_name"):
            return quant_config.get_name() == "fp8"
        return False

    @staticmethod
    def _is_generic_nvfp4_quant_config(quant_config: object) -> bool:
        if isinstance(quant_config, str):
            return quant_config.lower() in {"fp4", "nvfp4", "modelopt_fp4"}
        if isinstance(quant_config, Mapping):
            method = quant_config.get("method", quant_config.get("quant_method"))
            return isinstance(method, str) and method.lower() in {"fp4", "nvfp4", "modelopt_fp4"}
        if hasattr(quant_config, "get_name"):
            return quant_config.get_name() == "modelopt_fp4"
        return False

    def set_tf_model_config(self, tf_config: "TransformerConfig") -> None:
        """Assign `tf_model_config` and propagate quantization if detected.

        In the normal startup flow `OmniDiffusionConfig` is created
        *before* the transformer `config.json` is loaded from disk, so
        `__post_init__` sees an empty `TransformerConfig`.  Callers
        that load the config later should use this method instead of bare
        assignment so that an embedded `quant_config` is propagated to
        `self.quantization_config` automatically.

        Args:
            tf_config: Transformer configuration, typically built via
                `TransformerConfig.from_dict`.
        """
        self.tf_model_config = tf_config
        self._propagate_quantization_from_tf_config(tf_config)
        self._propagate_skip_softmax_calibration(tf_config)

    def _propagate_skip_softmax_calibration(self, tf_config: "TransformerConfig") -> None:
        cfg = self.diffusion_attention_config
        # The baseline plus every schedule profile, so a profile the service default never
        # references still has its calibration discovered. The loader uses the same helper.
        baseline = cfg if isinstance(cfg, AttentionConfig) else None
        specs = collect_calibration_specs(baseline, self.diffusion_attention_schedule)
        if not specs:
            return

        propagate_skip_softmax_calibration(specs, self.model, tf_config)

    def update_multimodal_support(self) -> None:
        # Resolve serving-visible multimodal behavior from shared metadata
        # instead of importing concrete pipeline modules into the config layer.
        metadata = get_diffusion_model_metadata(self.model_class_name)
        self.supports_multimodal_inputs = metadata.supports_multimodal_inputs
        self.max_multimodal_image_inputs = metadata.max_multimodal_image_inputs
        self.supports_mixed_reference_inputs = metadata.supports_mixed_reference_inputs

    def _load_component_transformer_config(self) -> bool:
        """Load a registered pipeline's component-level DiT configuration."""
        from vllm.transformers_utils.config import get_hf_file_to_dict

        from vllm_omni.model_extras import get_transformer_config_subfolder

        transformer_subfolder = get_transformer_config_subfolder(
            self.model_class_name,
            model=self.model,
            revision=self.revision,
        )
        tf_config_dict = get_hf_file_to_dict(
            f"{transformer_subfolder}/config.json",
            self.model,
            revision=self.revision,
        )
        if tf_config_dict is None:
            tf_config_dict = get_hf_file_to_dict("unet/config.json", self.model, revision=self.revision)
        if tf_config_dict is None:
            return False
        self.set_tf_model_config(TransformerConfig.from_dict(tf_config_dict))
        return True

    @staticmethod
    def _looks_like_lance_subfolder(model: str | None) -> bool:
        """Return True when ``--model`` points at a Lance per-component subfolder.

        Lance's HF repo bundles ``Lance_3B/``, ``Lance_3B_Video/`` and
        ``Qwen2.5-VL-ViT/`` under a single top-level ``config.json``; users may
        reasonably hand the AR-style sub-checkpoint path directly.  The
        ``LancePipeline`` constructor knows to walk up to the repo root from
        either subfolder name.
        """
        if not model:
            return False
        base = os.path.basename(str(model).rstrip("/"))
        return base in {"Lance_3B", "Lance_3B_Video"}

    def enrich_config(self) -> None:
        """Resolve model metadata and validate late unified feature combinations."""
        self._enrich_config()
        from vllm_omni.diffusion.weight_management.startup import is_unified

        if is_unified(self):
            from vllm_omni.diffusion.weight_management.policy import check_late

            check_late(self)

    def _enrich_config(self) -> None:
        """Load model metadata from HuggingFace and populate config fields.

        Diffusers models expose a pipeline index with ``_class_name``. Native
        checkpoints can resolve their pipeline from their layout. Other models
        fall back to their root ``config.json``.
        """
        from vllm.transformers_utils.config import get_hf_file_to_dict

        from vllm_omni.diffusion.registry import resolve_native_single_file
        from vllm_omni.diffusion.utils.hf_utils import (
            _looks_like_flux3,
            get_diffusion_model_index,
            is_dm1_flash_config,
            resolve_native_diffusion_model_class,
        )

        assert self.model is not None

        native_single_file_model = resolve_native_single_file(self.model_class_name)
        if self.is_single_file and native_single_file_model is not None:
            self.diffusion_load_format = "default"
            self.model_class_name = native_single_file_model
            self.diffusers_pipeline_cls = None
            self.set_tf_model_config(TransformerConfig())
            return

        try:
            config_dict = get_diffusion_model_index(
                self.model,
                revision=self.revision,
            )
            # Mixed Flux3 packages also ship a Diffusers index. Native loading
            # must resolve variant quantization from the package config below.
            if (
                config_dict is not None
                and self.diffusion_load_format != "diffusers"
                and _looks_like_flux3(self.model, revision=self.revision)
            ):
                config_dict = None
            if config_dict is not None:
                if self.model_class_name is None:
                    self.model_class_name = config_dict.get("_class_name", None)
                    if self.model_class_name is None and self.diffusion_load_format == "diffusers":
                        self.model_class_name = "DiffusersAdapterPipeline"
                self.update_multimodal_support()

                # Model-level sampling grid (e.g. Qwen-Image-2.1-Turbo; see
                # diffusers PR #14950). An explicit extras value wins.
                sample_sigmas = config_dict.get("sample_sigmas")
                if sample_sigmas is not None and self.extras.get("sample_sigmas") is None:
                    self.extras["sample_sigmas"] = sample_sigmas

                # Skip transformer config loading for diffusers adapter
                # (non-DiT models don't have a separate transformer folder/config)
                if self.diffusion_load_format == "diffusers":
                    self.set_tf_model_config(TransformerConfig())
                    try:
                        diffusers_pipeline_cls_name = config_dict["_class_name"]
                        self.diffusers_pipeline_cls = getattr(diffusers, diffusers_pipeline_cls_name)
                    except (KeyError, AttributeError) as exc:
                        logger.warning(
                            "Could not find a valid _class_name in the Diffusers pipeline index: %s. "
                            "Without the underlying pipeline class the dummy run may omit required inputs.",
                            exc,
                        )
                else:
                    if not self._load_component_transformer_config():
                        self.set_tf_model_config(TransformerConfig())
            else:
                raise FileNotFoundError("Diffusers pipeline index not found")
        except (AttributeError, OSError, ValueError, FileNotFoundError):
            # Skip transformer config loading for diffusers adapter
            # (non-DiT models don't have a separate transformer folder/config)
            if self.diffusion_load_format == "diffusers":
                if self.model_class_name is None:
                    self.model_class_name = "DiffusersAdapterPipeline"
                self.set_tf_model_config(TransformerConfig())
                logger.warning(
                    "Could not find a valid pipeline index per Diffusers format. "
                    "This model is likely unsupported by the diffusers backend. "
                    "Also, without knowing the underlying pipeline class from its index, "
                    "the dummy run will input only text prompt, which may cause errors for pipelines "
                    "that require additional inputs."
                )
            else:
                native_model_class = resolve_native_diffusion_model_class(self.model)
                if native_model_class is not None:
                    if self.model_class_name is None:
                        self.model_class_name = native_model_class
                    config_path = get_diffusion_model_metadata(self.model_class_name).native_transformer_config_path
                    if config_path is not None:
                        transformer_config = get_hf_file_to_dict(config_path, self.model, revision=self.revision)
                        if transformer_config is None:
                            raise ValueError(f"{self.model_class_name} requires {config_path}")
                        self.set_tf_model_config(TransformerConfig.from_dict(transformer_config))
                    elif self.model_class_name == native_model_class or not self._load_component_transformer_config():
                        self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                    return

                cfg = get_hf_file_to_dict("config.json", self.model, revision=self.revision)
                if cfg is None:
                    # Lance ships its top-level config.json one directory above
                    # the per-checkpoint subfolders (``Lance_3B/`` or
                    # ``Lance_3B_Video/``).  Try to recover that case before
                    # raising.
                    if self._looks_like_lance_subfolder(self.model):
                        self.model_class_name = "LancePipeline"
                        self.set_tf_model_config(TransformerConfig())
                        self.update_multimodal_support()
                        return
                    # An explicit topology or CLI override can select a native,
                    # registered pipeline whose repository contains component
                    # configs but no root HF config or Diffusers index. Trust
                    # that explicit class selection only when its component
                    # transformer config is present.
                    from vllm_omni.diffusion.registry import DiffusionModelRegistry

                    if (
                        self.model_class_name in DiffusionModelRegistry.get_supported_archs()
                        and self._load_component_transformer_config()
                    ):
                        logger.info(
                            "Using explicitly selected diffusion pipeline %r with component-level configuration.",
                            self.model_class_name,
                        )
                        self.update_multimodal_support()
                        return
                    # Some native checkpoints (for example the Flux3
                    # format) intentionally contain only component weights
                    # and configs. When stage resolution or the caller has
                    # already selected a registered pipeline, that explicit
                    # class is sufficient to continue loading without a
                    # top-level Hugging Face config.
                    elif self.model_class_name is not None:
                        self.set_tf_model_config(TransformerConfig())
                        self.update_multimodal_support()
                        return
                    raise ValueError(f"Could not find config.json or a Diffusers pipeline index for {self.model}")

                self.set_tf_model_config(TransformerConfig.from_dict(cfg))
                model_type = cfg.get("model_type")
                architectures = cfg.get("architectures") or []

                if is_dm1_flash_config(cfg):
                    self.model_class_name = "DM1FlashPipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                    return

                if model_type == "praxis":
                    self.model_class_name = "Praxis1Pipeline"
                    self.update_multimodal_support()
                    return

                from vllm_omni.diffusion.utils.hf_utils import _looks_like_hidream_o1

                assert self.model is not None
                is_hidream_o1 = _looks_like_hidream_o1(self.model, cfg, revision=self.revision)
                is_flux3 = _looks_like_flux3(self.model, cfg)
                if self.model_class_name == "HiDreamO1ImagePipeline" and not is_hidream_o1:
                    raise ValueError(f"Checkpoint {self.model} does not have the HiDream-O1 signature")

                if is_hidream_o1:
                    self.model_class_name = "HiDreamO1ImagePipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif is_flux3:
                    from vllm_omni.diffusion.utils.flux3_package import _resolve_flux3_package_selection

                    self.model_class_name = "Flux3Pipeline"
                    # Resolve variant metadata before the loader snapshots quantization.
                    selection = _resolve_flux3_package_selection(self.model, self.additional_config)
                    if selection.quantization is not None:
                        raise ValueError(
                            f"Flux3 quantized variant {selection.quantization!r} is not supported by the "
                            "BF16 base pipeline"
                        )
                    self.set_tf_model_config(TransformerConfig.from_dict(selection.package_config))
                    self.update_multimodal_support()
                elif model_type == "bagel" or "BagelForConditionalGeneration" in architectures:
                    self.model_class_name = "BagelPipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif (
                    model_type == "lance"
                    or "LancePipeline" in architectures
                    or cfg.get("model_name") == "Lance"
                    or self._looks_like_lance_subfolder(self.model)
                ):
                    # Lance ships a non-HF top-level config.json (model_name only)
                    # plus per-component subfolders; resolve to the Lance pipeline.
                    # Also accept --model pointing directly at the ``Lance_3B`` or
                    # ``Lance_3B_Video`` subfolder by walking up to the repo root.
                    self.model_class_name = "LancePipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif model_type == "neo_chat":
                    self.model_class_name = "SenseNovaU1Pipeline"
                    self.tf_model_config = TransformerConfig()
                    self.update_multimodal_support()
                elif "BailingMM2NativeForConditionalGeneration" in architectures or model_type in (
                    "bailingmm_moe_v2_lite",
                    "ming_flash_omni",
                    "ming_flash_omni_thinker",
                ):
                    # Shared Bailing metadata also appears on Ming-Image checkpoints.
                    if self.model_class_name is None:
                        self.model_class_name = resolve_model_class_name(self.model, revision=self.revision)
                    from vllm_omni.model_executor.models.ming_image.pipeline import MING_IMAGE_PIPELINE

                    if self.model_class_name in (
                        MING_IMAGE_PIPELINE.diffusers_class_name,
                        *MING_IMAGE_PIPELINE.diffusers_class_aliases,
                    ):
                        if not self._load_component_transformer_config():
                            self.set_tf_model_config(TransformerConfig())
                    else:
                        self.tf_model_config = TransformerConfig()
                    self.update_multimodal_support()
                elif model_type == "nextstep":
                    if self.model_class_name is None:
                        self.model_class_name = "NextStep11Pipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif model_type == "s2v":
                    if self.model_class_name is None:
                        self.model_class_name = "WanS2VPipeline"
                    self.tf_model_config = TransformerConfig()
                    self.update_multimodal_support()
                elif model_type == "Gr00tN1d7" or "Gr00tN1d7" in architectures:
                    self.model_class_name = "Gr00tN1d7Pipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif model_type == "vla":
                    from vllm_omni.diffusion.utils.hf_utils import _looks_like_dreamzero

                    assert self.model is not None
                    if _looks_like_dreamzero(self.model, revision=self.revision):
                        self.model_class_name = "DreamZeroPipeline"
                        self.set_tf_model_config(TransformerConfig())
                        self.update_multimodal_support()
                    else:
                        raise
                elif cfg.get("type") == "pi0":
                    # π0 (Pi-Zero) VLA — the LeRobot config.json uses ``type: "pi0"``.
                    if self.model_class_name is None:
                        self.model_class_name = "Pi0Pipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif cfg.get("type") == "pi05":
                    if self.model_class_name is None:
                        self.model_class_name = "Pi05Pipeline"
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif model_type in ("ti2v", "ci2v") and self.model_class_name == "ABotWorldCausalPipeline":
                    self.set_tf_model_config(TransformerConfig())
                    self.update_multimodal_support()
                elif architectures and len(architectures) == 1:
                    architecture = architectures[0]
                    from vllm_omni.diffusion.registry import DiffusionModelRegistry

                    if (
                        self.model_class_name is None
                        or DiffusionModelRegistry._try_load_model_cls(architecture) is not None
                    ):
                        self.model_class_name = architecture
                    self.update_multimodal_support()
                else:
                    raise

    @classmethod
    def normalize_init_kwargs(cls, raw_kwargs: Mapping[str, Any]) -> dict[str, Any]:
        valid_fields = frozenset(f.name for f in fields(cls) if f.init)
        config_kwargs = normalize_omni_diffusion_kwargs(raw_kwargs)
        validate_omni_diffusion_kwargs(config_kwargs, valid_fields)
        # Remaining ``None`` values mean "unset" at the CLI/deploy boundary.
        # Drop them so non-optional dataclass defaults are not overwritten.
        # Fields where ``None`` has normalization semantics (for example dtype
        # and nullable container inputs) are handled above before this filter.
        return {key: value for key, value in config_kwargs.items() if key in valid_fields and value is not None}

    @classmethod
    def from_kwargs(cls, **kwargs: Any) -> "OmniDiffusionConfig":
        return cls(**cls.normalize_init_kwargs(kwargs))


DIFFUSION_REQUEST_LIFECYCLE_KEY = "_diffusion_request_lifecycle"
DIFFUSION_REQUEST_STARTED = "started"


def is_diffusion_request_started_output(output: Any) -> bool:
    custom_output = getattr(output, "custom_output", None)
    return (
        isinstance(custom_output, dict)
        and custom_output.get(DIFFUSION_REQUEST_LIFECYCLE_KEY) == DIFFUSION_REQUEST_STARTED
    )


@dataclass(frozen=True)
class ARDiffusionChunkMetadata:
    """Identity metadata returned with one generated AR block."""

    session_id: str
    request_id: str
    chunk_index: int
    applied_event_ids: tuple[int, ...] = ()

    @classmethod
    def from_tick(cls, tick: "ARDiffusionTickRequest") -> "ARDiffusionChunkMetadata":
        return cls(
            session_id=tick.session_id,
            request_id=tick.request_id,
            chunk_index=tick.chunk_index,
            applied_event_ids=tick.applied_event_ids,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "request_id": self.request_id,
            "chunk_index": self.chunk_index,
            "applied_event_ids": list(self.applied_event_ids),
        }


@dataclass
class DiffusionOutput:
    """
    Final output (after pipeline completion)
    """

    output: torch.Tensor | tuple[Any, ...] | dict[str, Any] | None = None

    # Legacy compatibility fields. Decoded video uses ``media``; other new
    # payloads should be carried by output["payload"] instead.
    trajectory_timesteps: torch.Tensor | dict[str, Any] | None = None
    trajectory_latents: torch.Tensor | dict[str, Any] | None = None
    trajectory_log_probs: torch.Tensor | dict[str, Any] | None = None
    trajectory_decoded: list[Image.Image] | None = None
    # Internal non-final-stage payload consumed by StagePool.
    custom_output: dict[str, Any] = field(default_factory=dict)
    async_output_id: str | None = None
    error: str | None = None
    error_status_code: int | None = None
    error_type: str | None = None
    aborted: bool = False
    abort_message: str | None = None

    post_process_func: Callable[..., Any] | None = None

    # logged timings info, directly from Req.timings
    # timings: Optional["RequestTimings"] = None

    # Streaming info (the defaults should make sense for non-streaming mode)
    finished: bool = True
    chunk_index: int = 0
    total_chunks: int | None = 1
    started_event_ids: list[str] = field(default_factory=list)
    active_event_ids: list[str] = field(default_factory=list)
    completed_event_ids: list[str] = field(default_factory=list)
    coalesced_event_ids: list[str] = field(default_factory=list)

    # logged duration of stages
    stage_durations: dict[str, float] = field(default_factory=dict)

    # Engine-side async materialization wait (seconds), separate from model stages.
    output_ready_wait_time: float = 0.0

    # memory usage info
    peak_memory_mb: float = 0.0

    # KV-recv wall-clock (ms) from the runner; feeds vllm_omni:diffusion_kv_load_s.
    kv_recv_ms: float = 0.0

    # When True, move tensor fields to CPU at construction time. Useful when
    # the output is shipped across process boundaries (e.g. step-execution
    # mode) and the receiving side must not initialise a stray CUDA context.
    to_cpu: bool = False

    # Internal control-plane event emitted on first scheduler admission.
    request_started: bool = False

    # Typed video-media contract. Appended so the pre-existing positional
    # constructor order (output, trajectory_timesteps, ...) that out-of-tree
    # pipelines rely on is preserved. Mutually exclusive with ``output``.
    media: DiffusionMediaOutput | None = None

    # Compatibility adapter for joint (video, audio) outputs that have not
    # migrated to typed media. Only this tuple entry is eligible for video
    # transport optimizations; unmarked legacy outputs retain their old path.
    video_output_index: int | None = None

    # Host-side playback diagnostics; carried through the existing output metadata.
    streaming_metrics: dict[str, float | int] = field(default_factory=dict)

    num_completed_steps: int | None = None
    num_cached_steps: int | None = None
    execution_facts: dict[str, Any] | None = None
    execution_runtime: dict[str, Any] | None = None

    # In-process ownership only; never part of the pipeline constructor contract.
    _ready_event: torch.Event | None = field(default=None, init=False, repr=False, compare=False)
    _ready_tensors: tuple[torch.Tensor, ...] = field(default=(), init=False, repr=False, compare=False)

    def _record_device_ready(self) -> None:
        """Capture the producer stream before UNI hands output to another thread."""

        def tensors(value: object) -> Iterator[torch.Tensor]:
            if isinstance(value, torch.Tensor):
                if value.device.type not in ("cpu", "meta"):
                    yield value
            elif isinstance(value, dict):
                for item in value.values():
                    yield from tensors(item)
            elif isinstance(value, (tuple, list)):
                for item in value:
                    yield from tensors(item)

        self._ready_tensors = tuple(
            tensor
            for value in (
                self.output,
                self.media.video.tensor if self.media is not None else None,
                self.trajectory_timesteps,
                self.trajectory_latents,
                self.trajectory_log_probs,
                self.custom_output,
            )
            for tensor in tensors(value)
        )
        if not self._ready_tensors:
            return

        from vllm_omni.platforms import current_omni_platform

        self._ready_event = current_omni_platform.record_device_event()
        if self._ready_event is None:
            # Backends without events must still finish producing the output.
            current_omni_platform.synchronize()

    def _wait_device_ready(self) -> None:
        """Order consumer reads and keep storage alive on the consuming stream."""
        if self._ready_event is not None:
            self._ready_event.wait()
        for tensor in self._ready_tensors:
            tensor.record_stream(torch.accelerator.current_stream(tensor.device))
        self._ready_event = None
        self._ready_tensors = ()

    def output_nbytes(self) -> int:
        """Payload bytes retained by one decoded output, excluding model workspace."""

        def size(value: Any) -> int:
            if isinstance(value, torch.Tensor):
                return value.untyped_storage().nbytes()
            if isinstance(value, np.ndarray):
                return value.nbytes
            if isinstance(value, Image.Image):
                return value.width * value.height * len(value.getbands())
            if isinstance(value, (bytes, bytearray, memoryview)):
                return len(value)
            if isinstance(value, dict):
                return sum(size(item) for item in value.values())
            if isinstance(value, (tuple, list)):
                return sum(size(item) for item in value)
            return 0

        return sum(
            size(value)
            for value in (
                self.media.video.tensor if self.media is not None else self.output,
                self.trajectory_timesteps,
                self.trajectory_latents,
                self.trajectory_log_probs,
                self.trajectory_decoded,
            )
        )

    def __post_init__(self) -> None:
        if self.media is not None and not isinstance(self.media, DiffusionMediaOutput):
            raise TypeError(f"media must be DiffusionMediaOutput, got {type(self.media).__name__}")
        if self.media is not None and self.output is not None:
            raise ValueError("DiffusionOutput cannot contain both media and legacy output")
        if self.media is not None and self.post_process_func is not None:
            raise ValueError("Typed diffusion media cannot carry a model-specific post_process_func")
        if not self.to_cpu:
            return

        def _maybe_to_cpu(value: Any) -> Any:
            if isinstance(value, torch.Tensor):
                return value.detach().cpu()
            if isinstance(value, dict):
                return {key: _maybe_to_cpu(item) for key, item in value.items()}
            if isinstance(value, list):
                return [_maybe_to_cpu(item) for item in value]
            if isinstance(value, tuple):
                return tuple(_maybe_to_cpu(item) for item in value)
            return value

        self.output = _maybe_to_cpu(self.output)
        if self.media is not None:
            if not self.media.prepared_for_transport:
                raise ValueError("Diffusion media must be prepared before to_cpu=True")
            self.media = self.media.to_cpu()
        self.trajectory_timesteps = _maybe_to_cpu(self.trajectory_timesteps)
        self.trajectory_latents = _maybe_to_cpu(self.trajectory_latents)
        self.trajectory_log_probs = _maybe_to_cpu(self.trajectory_log_probs)
        self.custom_output = _maybe_to_cpu(self.custom_output)

    @classmethod
    def from_exception(cls, exc: BaseException) -> "DiffusionOutput":
        status_code, error_type = client_error_metadata(exc)
        return cls(
            error=str(exc),
            error_status_code=status_code,
            error_type=error_type,
        )


class AsyncOutputKind(Enum):
    """Message kind for ``AsyncDiffusionOutput`` — routes async results.

    * ``RPC_RESULT`` — ordinary RPC return (sleep, wake, profile, etc.)
    * ``COMPUTE_DONE`` — worker forward finished, GPU can start next request
    * ``OUTPUT_READY`` — background D2H/SHM packing finished, final output
      is available via ``async_output_id``
    * ``CHUNK_READY`` — one in-order decoded chunk from a still-running
      request forward. Does not complete the RPC future and does not mark
      compute done. The final ``COMPUTE_DONE`` / ``OUTPUT_READY`` pair is
      still the execution return.
    """

    RPC_RESULT = "rpc_result"
    COMPUTE_DONE = "compute_done"
    OUTPUT_READY = "output_ready"
    CHUNK_READY = "chunk_ready"


@dataclass
class AsyncDiffusionOutput:
    """Async protocol envelope for ``result_mq`` messages.

    In request-mode (``step_execution=False``), all ``result_mq``
    messages use this envelope.  The ``kind`` field routes the message
    to the correct consumer.

    ``CHUNK_READY`` carries the active request id
    plus ``chunk_index``. The executor caches the
    unpacked payload under ``async_output_id`` and notifies the engine.
    It must not resolve ``_rpc_futures``.
    """

    kind: AsyncOutputKind
    rpc_id: str | None = None
    async_output_id: str | None = None
    result: Any | None = None
    output: DiffusionOutput | None = None
    error: str | None = None
    request_id: str | None = None
    chunk_index: int | None = None


class DiffusionRequestAbortedError(RuntimeError):
    """Raised when a diffusion request ends via user-visible abort."""


def _in_range(value: Any, name: str, lo: float, hi: float | None) -> float | None:
    """Validate an optional numeric control at config-parse time."""
    if value is None:
        return None
    x = float(value)
    if not math.isfinite(x) or x < lo or (hi is not None and x > hi):
        rng = f"in [{lo}, {hi}]" if hi is not None else f">= {lo}"
        raise ValueError(f"{name} must be finite and {rng}; got {value!r}.")
    return x


@dataclass
class SkipSoftmaxSpec:
    """User-facing skip-softmax controls for the TRTLLM_ATTN backend.

    ``target_sparsity`` uses the checkpoint's calibrated curve (a·exp(b·s)); ``threshold``
    is the calibration-free absolute skip threshold. They are mutually exclusive.
    """

    target_sparsity: float | None = None
    threshold: float | None = None
    disabled_until_timestep: float = 0.0

    def __post_init__(self) -> None:
        self.target_sparsity = _in_range(self.target_sparsity, "skip_softmax.target_sparsity", 0.0, 1.0)
        self.threshold = _in_range(self.threshold, "skip_softmax.threshold", 0.0, None)
        self.disabled_until_timestep = (
            _in_range(self.disabled_until_timestep, "skip_softmax.disabled_until_timestep", 0.0, 1.0) or 0.0
        )
        if self.target_sparsity is not None and self.threshold is not None:
            raise ValueError("skip_softmax: set either target_sparsity or threshold, not both.")

    @property
    def enabled(self) -> bool:
        return self.threshold is not None or self.target_sparsity is not None


@dataclass
class AttnQuantSpec:
    dtype_qk: str | None = None
    dtype_vo: str | None = None
    q_block_size: int = 1
    k_block_size: int = 16
    flashinfer_backend: str | None = None
    precision: str | None = None
    fp8_fa_mode: str | None = None
    mxfp4_scale_alg: int | None = None
    mxfp4_dst_type_max: float | None = None

    _VALID_DTYPES = frozenset({"float16", "bfloat16", "int8", "fp8_e4m3"})
    _VALID_BLOCK_SIZES = frozenset({1, 4, 16})
    _VALID_PRECISIONS = frozenset({"fp8", "mxfp8", "mxfp4"})
    _VALID_FP8_FA_MODES = frozenset({"HIGH_PRECISION", "C8V16_TILING512"})

    def __post_init__(self) -> None:
        for name, v in (("dtype_qk", self.dtype_qk), ("dtype_vo", self.dtype_vo)):
            if v is not None and v not in self._VALID_DTYPES:
                raise ValueError(f"quant.{name}={v!r} unsupported; use one of {sorted(self._VALID_DTYPES)}.")
        for block_name, block_value in (("q_block_size", self.q_block_size), ("k_block_size", self.k_block_size)):
            if block_value not in self._VALID_BLOCK_SIZES:
                raise ValueError(
                    f"quant.{block_name}={block_value!r} unsupported; "
                    f"kernels exist only for {sorted(self._VALID_BLOCK_SIZES)}."
                )
        if self.precision is not None and self.precision not in self._VALID_PRECISIONS:
            raise ValueError(
                f"quant.precision={self.precision!r} unsupported; use one of {sorted(self._VALID_PRECISIONS)}."
            )
        if self.fp8_fa_mode is not None and self.fp8_fa_mode not in self._VALID_FP8_FA_MODES:
            raise ValueError(
                f"quant.fp8_fa_mode={self.fp8_fa_mode!r} unsupported; use one of {sorted(self._VALID_FP8_FA_MODES)}."
            )

    @property
    def enabled(self) -> bool:
        return any(
            value is not None
            for value in (
                self.dtype_qk,
                self.dtype_vo,
                self.flashinfer_backend,
                self.precision,
                self.fp8_fa_mode,
                self.mxfp4_scale_alg,
                self.mxfp4_dst_type_max,
            )
        )


@dataclass
class SpargeAttnSpec:
    """Typed controls for SPARGE INT8 sparse attention on XPU.

    ``topk`` is the fraction of logical K blocks retained per query block.
    ``q_block_tokens``, ``k_block_tokens``, and ``q_tile_override`` tune the
    sparse routing and prefill tiling. ``None`` keeps the backend's
    head-dimension-specific default.
    """

    topk: float = 0.5
    q_block_tokens: int | None = None
    k_block_tokens: int | None = None
    q_tile_override: int | None = None

    _VALID_Q_BLOCK_TOKENS = frozenset({64, 256})
    _VALID_Q_TILE_OVERRIDES = frozenset({0, 64, 128, 256})

    def __post_init__(self) -> None:
        topk = _in_range(self.topk, "sparge.topk", 0.0, 1.0)
        if topk is None:
            raise ValueError("sparge.topk must be greater than 0 and at most 1.")
        self.topk = topk
        if self.topk <= 0.0:
            raise ValueError("sparge.topk must be greater than 0 and at most 1.")
        if self.q_block_tokens is not None and self.q_block_tokens not in self._VALID_Q_BLOCK_TOKENS:
            raise ValueError(
                f"sparge.q_block_tokens={self.q_block_tokens!r} unsupported; "
                f"use one of {sorted(self._VALID_Q_BLOCK_TOKENS)}."
            )
        if self.k_block_tokens is not None and self.k_block_tokens != 64:
            raise ValueError("sparge.k_block_tokens must be 64 when set.")
        if self.q_tile_override is not None and self.q_tile_override not in self._VALID_Q_TILE_OVERRIDES:
            raise ValueError(
                f"sparge.q_tile_override={self.q_tile_override!r} unsupported; "
                f"use one of {sorted(self._VALID_Q_TILE_OVERRIDES)}."
            )


# Backends that select key blocks instead of attending densely, and so accept
# a ``block_sparse`` spec. Each maps the same knobs onto its own kernel.
_BLOCK_SPARSE_TYPES = {
    "RAINFUSION_ATTN": (None, "rf_v2", "rf_v3"),
    "FASTVIDEO_VSA": ("vsa",),
}
BLOCK_SPARSE_BACKENDS = frozenset(_BLOCK_SPARSE_TYPES)
_BLOCK_SPARSE_UNSET: Any = object()


class RainFusionPrecision(str, Enum):
    """Execution precision for block-sparse RainFusion (rf_v3) attention.

    ``bf16``: no quantization, pure BF16 sparse attention (official baseline).
    ``fp8``: BSA FP8 path - Hadamard rotation then full FP8 block quantization
        of Q/K/V before the BSA kernel.
    ``mix``: EagleQBSA mixed precision - Q/K per-block INT8 + V per-channel FP8.
    """

    BF16 = "bf16"
    FP16 = "fp16"
    FP8 = "fp8"
    MIX = "mix"
    MXFP8 = "mxfp8"


def resolve_mindie_sparse_backend(sparse_type: str, precision: str, backend: str | None = None) -> str:
    """Validate the four distributed sparse paths before allocating SDK resources."""
    if sparse_type == "rf_v2" and precision in ("bf16", "fp16"):
        required = "cann"
    elif sparse_type == "rf_v3" and precision in ("bf16", "fp16", "mix", "mxfp8"):
        required = "cann" if precision == "mxfp8" else "eagle"
    else:
        raise ValueError(f"Unsupported MindIE parallel sparse_type={sparse_type!r}, precision={precision!r}")
    if backend is not None and backend != required:
        raise ValueError(f"MindIE parallel {sparse_type}/{precision} requires bsa_backend={required!r}")
    return required


@dataclass(frozen=True)
class MindIEParallelConfig:
    """Controls for the complete MindIE-SD executor and request-level RF reorder."""

    overlap_comm: bool = True
    rainfusion_reorder_hoist: bool = True
    optimize_attention_pipeline: bool = True
    quantized_comm: bool = False

    def __post_init__(self) -> None:
        for name in ("overlap_comm", "rainfusion_reorder_hoist", "optimize_attention_pipeline", "quantized_comm"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"MindIE parallel {name} must be a boolean and agree across ranks")


@dataclass
class BlockSparseSpec:
    """User-facing controls shared by block-sparse attention backends.

    ``sparsity`` is the nominal fraction of key blocks dropped per query block.
    VSA defaults to checkpoint sparsity and ``mix`` precision. RainFusion defaults
    to 0.8 and ``bf16`` and treats an explicit ``sparsity=None`` as zero.
    ``start_step`` and ``end_step`` keep the first and last N denoise steps dense.
    ``skip_layers`` exempts individual DiT blocks by index (for example, "0-3,38").
    ``precision`` selects the kernel precision mode (see ``RainFusionPrecision``).
    Leave ``sparse_type`` unset for the consuming backend's default (rf_v2 for
    BF16 RainFusion and rf_v3 for MAGI-2 mixed precision).
    """

    sparsity: float | None = _BLOCK_SPARSE_UNSET
    start_step: int = 0
    end_step: int = 0
    precision: str = _BLOCK_SPARSE_UNSET
    skip_layers: str | list[int] | None = None
    skip_layer_indices: set[int] | None = field(default=None, repr=False)
    sparse_type: str | None = None
    bsa_backend: str | None = None
    parallel: dict | None = None
    image_sparsity: float = 0.0

    def __post_init__(self) -> None:
        is_vsa = self.sparse_type in _BLOCK_SPARSE_TYPES["FASTVIDEO_VSA"]
        if self.sparsity is _BLOCK_SPARSE_UNSET:
            self.sparsity = None if is_vsa else 0.8
        if self.precision is _BLOCK_SPARSE_UNSET:
            self.precision = "mix" if is_vsa else RainFusionPrecision.BF16.value
        for name, value in (("sparsity", self.sparsity), ("image_sparsity", self.image_sparsity)):
            if isinstance(value, bool):
                raise ValueError(f"block_sparse.{name} cannot be a boolean")
        if is_vsa:
            # Check before set conversion merges True with 1 and False with 0.
            if isinstance(self.skip_layers, (list, tuple, set)) and any(isinstance(i, bool) for i in self.skip_layers):
                raise ValueError("block_sparse.skip_layers cannot contain booleans")
        self.sparsity = _in_range(self.sparsity, "block_sparse.sparsity", 0.0, 1.0)
        self.image_sparsity = _in_range(self.image_sparsity, "block_sparse.image_sparsity", 0.0, 1.0) or 0.0
        if is_vsa:
            valid = {"bf16", "fp16", "mix"}
            if self.parallel is not None:
                raise ValueError("FastH3 does not support block_sparse.parallel")
            if self.image_sparsity:
                raise ValueError("Nonzero block_sparse.image_sparsity requires RainFusion")
            if self.sparsity == 1.0:
                raise ValueError("FastH3 block_sparse.sparsity must be in [0, 1)")
        elif self.sparse_type in _BLOCK_SPARSE_TYPES["RAINFUSION_ATTN"]:
            valid = {member.value for member in RainFusionPrecision}
            self.sparsity = self.sparsity or 0.0
            if self.parallel is not None:
                MindIEParallelConfig(**self.parallel)
        else:
            raise ValueError(f"Unknown block_sparse.sparse_type: {self.sparse_type!r}")
        for name, value in (("start_step", self.start_step), ("end_step", self.end_step)):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"block_sparse.{name} must be a non-negative integer; got {value!r}.")
        precision = self.precision.value if isinstance(self.precision, RainFusionPrecision) else self.precision
        if precision not in valid:
            raise ValueError(f"block_sparse.precision must be one of {sorted(valid)}; got {self.precision!r}.")
        self.precision = precision
        if self.bsa_backend not in (None, "cann", "eagle"):
            raise ValueError("block_sparse.bsa_backend must be cann or eagle")
        if self.parallel is not None:
            self.bsa_backend = resolve_mindie_sparse_backend(self.sparse_type or "rf_v2", precision, self.bsa_backend)
        self.skip_layer_indices = parse_kv_cache_skip_selector(self.skip_layers)


@dataclass
class AttentionSpec:
    """Specifies a backend and its typed backend-specific config for one attention role."""

    backend: str
    skip_softmax: SkipSoftmaxSpec | None = None
    quant: AttnQuantSpec | None = None
    fastvideo_vsa_topk: int | None = None
    fastvideo_vsa_provider: str = "auto"
    fastvideo_vsa_precision: str = "bf16"
    sparge: SpargeAttnSpec | None = None
    block_sparse: BlockSparseSpec | None = None
    sla: SLASpec | None = None
    skip_calibration: dict | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not isinstance(self.backend, str):
            raise TypeError(f"Expected str for AttentionSpec.backend, got {type(self.backend)!r}")
        self.skip_softmax = self._coerce(self.skip_softmax, SkipSoftmaxSpec, "skip_softmax")
        self.quant = self._coerce(self.quant, AttnQuantSpec, "quant")
        self.sparge = self._coerce(self.sparge, SpargeAttnSpec, "sparge")
        backend = self.backend.upper()
        if backend == "FASTVIDEO_VSA" and isinstance(self.block_sparse, Mapping):
            self.block_sparse = {"sparse_type": "vsa", **self.block_sparse}
        self.block_sparse = self._coerce(self.block_sparse, BlockSparseSpec, "block_sparse")
        self.sla = self._coerce(self.sla, SLASpec, "sla")
        if self.backend.upper() == "SLA_ATTN":
            self.sla = self.sla or SLASpec()
        elif self.sla is not None:
            raise ValueError("sla options require the SLA_ATTN backend.")
        if self.skip_softmax is not None and self.backend.upper() != "TRTLLM_ATTN":
            raise ValueError(
                f"skip_softmax is only supported by the TRTLLM_ATTN backend, but backend={self.backend!r}. "
                "Remove skip_softmax or set backend to TRTLLM_ATTN."
            )
        if self.quant is not None:
            q = self.quant
            if self.backend.upper() not in ("TRTLLM_ATTN", "FLASHINFER_ATTN", "FLASH_ATTN"):
                raise ValueError(
                    f"quant is only supported by the TRTLLM_ATTN, FLASHINFER_ATTN and FLASH_ATTN backends, but "
                    f"backend={self.backend!r}. Remove quant or set a supported backend."
                )
            if self.backend.upper() == "FLASH_ATTN":
                if q.dtype_qk is not None or q.dtype_vo is not None or q.flashinfer_backend is not None:
                    raise ValueError(
                        "FLASH_ATTN quant supports only MindIE precision and execution options; "
                        "use quant.precision to select the quantization precision."
                    )
            elif (
                q.precision is not None
                or q.fp8_fa_mode is not None
                or q.mxfp4_scale_alg is not None
                or q.mxfp4_dst_type_max is not None
            ):
                raise ValueError("MindIE quant options require the FLASH_ATTN backend.")
        if self.fastvideo_vsa_provider not in ("auto", "fastvideo", "flashinfer", "cudnn", "triton", "xpu"):
            raise ValueError("fastvideo_vsa_provider must be auto, fastvideo, flashinfer, cudnn, triton or xpu")
        if self.fastvideo_vsa_precision not in ("bf16", "sage"):
            raise ValueError("fastvideo_vsa_precision must be bf16 or sage")
        if self.fastvideo_vsa_precision == "sage" and self.fastvideo_vsa_provider in (
            "fastvideo",
            "cudnn",
            "triton",
            "xpu",
        ):
            raise ValueError("Sage VSA precision requires the FlashInfer provider")
        if self.backend.upper() != "FASTVIDEO_VSA" and (
            self.fastvideo_vsa_provider not in ("auto", "fastvideo") or self.fastvideo_vsa_precision != "bf16"
        ):
            raise ValueError("VSA provider/precision require the FASTVIDEO_VSA backend")
        if self.fastvideo_vsa_topk is not None:
            if self.backend.upper() != "FASTVIDEO_VSA":
                raise ValueError("fastvideo_vsa_topk is only supported by the FASTVIDEO_VSA backend.")
            if self.fastvideo_vsa_topk <= 0:
                raise ValueError("fastvideo_vsa_topk must be positive.")
        if self.sparge is not None and self.backend.upper() != "SPARGE_ATTN":
            raise ValueError(
                f"sparge is only supported by the SPARGE_ATTN backend, but backend={self.backend!r}. "
                "Remove sparge or set backend to SPARGE_ATTN."
            )
        if backend == "RAINFUSION_ATTN":
            self.block_sparse = self.block_sparse or BlockSparseSpec()
        if self.block_sparse is None:
            return
        if backend not in BLOCK_SPARSE_BACKENDS:
            raise ValueError(
                f"block_sparse is only supported by the {sorted(BLOCK_SPARSE_BACKENDS)} backends, but "
                f"backend={self.backend!r}. Remove block_sparse or set a supported backend."
            )
        if self.block_sparse.sparse_type not in _BLOCK_SPARSE_TYPES[backend]:
            sparse_type = self.block_sparse.sparse_type or "rf_v2"
            raise ValueError(f"Unsupported block_sparse.sparse_type={sparse_type!r} for {backend}")
        if backend == "FASTVIDEO_VSA" and (
            self.fastvideo_vsa_topk is not None
            or self.fastvideo_vsa_provider != "auto"
            or self.fastvideo_vsa_precision != "bf16"
        ):
            raise ValueError("FastH3 block_sparse cannot be combined with fastvideo_vsa_topk/provider/precision")

    @staticmethod
    def _coerce(value: Any, cls: type, field_name: str) -> Any:
        if value is None or isinstance(value, cls):
            return value
        if isinstance(value, Mapping):
            return cls(**dict(value))
        raise TypeError(f"Expected dict or {cls.__name__} for {field_name}, got {type(value)!r}")

    def backend_kwargs(self) -> dict[str, Any] | None:
        """Serialize typed backend config into the kwargs dict the backend impl consumes."""
        kw: dict[str, Any] = {}
        if self.sla is not None:
            kw["sla"] = asdict(self.sla)
        if self.backend.upper() == "FASTVIDEO_VSA" and self.fastvideo_vsa_provider != "auto":
            kw["provider"] = self.fastvideo_vsa_provider
        if self.fastvideo_vsa_precision != "bf16":
            kw["precision"] = self.fastvideo_vsa_precision
        if self.skip_softmax is not None:
            ss = self.skip_softmax
            if ss.threshold is not None:
                kw["skip_softmax_threshold"] = ss.threshold
            if ss.target_sparsity is not None:
                kw["target_sparsity"] = ss.target_sparsity
            if ss.disabled_until_timestep:
                kw["disabled_until_timestep"] = ss.disabled_until_timestep
        if self.quant is not None:
            q = self.quant
            quant_kw: dict[str, Any] = {}
            if q.dtype_qk is not None or q.dtype_vo is not None:
                quant_kw["dtype_qk"] = q.dtype_qk
                quant_kw["q_block_size"] = q.q_block_size
                quant_kw["k_block_size"] = q.k_block_size
                if q.dtype_vo is not None:
                    quant_kw["dtype_vo"] = q.dtype_vo
            if q.flashinfer_backend is not None:
                quant_kw["flashinfer_backend"] = q.flashinfer_backend
            for name in ("precision", "fp8_fa_mode", "mxfp4_scale_alg", "mxfp4_dst_type_max"):
                value = getattr(q, name)
                if value is not None:
                    quant_kw[name] = value
            if quant_kw:
                kw["quant"] = quant_kw
        if self.fastvideo_vsa_topk is not None:
            kw["topk"] = self.fastvideo_vsa_topk
        if self.sparge is not None:
            sp = self.sparge
            kw["sparge_topk"] = sp.topk
            if sp.q_block_tokens is not None:
                kw["sparge_q_block_tokens"] = sp.q_block_tokens
            if sp.k_block_tokens is not None:
                kw["sparge_k_block_tokens"] = sp.k_block_tokens
            if sp.q_tile_override is not None:
                kw["sparge_q_tile_override"] = sp.q_tile_override
        if self.block_sparse is not None:
            bs = self.block_sparse
            kw["sparsity"] = bs.sparsity
            if bs.image_sparsity:
                kw["image_sparsity"] = bs.image_sparsity
            kw["start_step"] = bs.start_step
            kw["end_step"] = bs.end_step
            kw["precision"] = bs.precision
            if bs.sparse_type in ("rf_v2", "rf_v3"):
                kw["sparse_type"] = bs.sparse_type
            if bs.bsa_backend is not None:
                kw["bsa_backend"] = bs.bsa_backend
            if bs.parallel is not None:
                kw["parallel"] = dict(bs.parallel)
            if bs.skip_layer_indices:
                kw["skip_layers"] = sorted(bs.skip_layer_indices)
            if self.backend.upper() == "FASTVIDEO_VSA":
                return {"block_sparse": kw}

        return kw or None


@dataclass
class BlockSparseAttentionSpec:
    """Configuration for block selection and sparse attention execution."""

    name: str
    config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._validate_fields()
        from vllm_omni.diffusion.attention.block_selection.registry import normalize_selection

        self.config = {
            "block_size": self._normalize_block_size(),
            "selection": normalize_selection(copy.deepcopy(self.config.get("selection"))),
            "backend": self._normalize_backend(),
        }

    def _validate_fields(self) -> None:
        if self.name != "block_sparse":
            raise ValueError("BlockSparseAttentionSpec requires name='block_sparse'")
        if not isinstance(self.config, Mapping):
            raise TypeError("Block-sparse attention config must be a mapping")
        unknown = self.config.keys() - {"block_size", "selection", "backend"}
        if unknown:
            raise ValueError(f"Unknown block_sparse config fields: {sorted(unknown)}")

    def _normalize_block_size(self) -> list[int]:
        block_size = self.config.get("block_size", [64, 64])
        if (
            not isinstance(block_size, (list, tuple))
            or len(block_size) != 2
            or any(isinstance(size, bool) or not isinstance(size, int) or size <= 0 for size in block_size)
        ):
            raise ValueError("block_size must contain two positive integers [Bq, Bkv]")
        return list(block_size)

    def _normalize_backend(self) -> dict[str, Any]:
        backend = self.config.get("backend", {"require": "FLASH_ATTN"})
        if not isinstance(backend, Mapping) or backend.keys() - {"require", "prefer", "implementation"}:
            raise ValueError("Invalid block_sparse backend fields")
        if "prefer" in backend:
            raise ValueError(
                "block_sparse backend.prefer is not supported; use backend.require to pin one provider "
                "until request-time provider selection is implemented"
            )
        provider = backend.get("require")
        if not isinstance(provider, str) or not provider:
            raise ValueError("block_sparse backend.require must be a provider name")
        from vllm_omni.diffusion.attention.backends.registry import DiffusionAttentionBackendEnum

        if provider not in DiffusionAttentionBackendEnum.__members__:
            raise ValueError(f"Unknown attention provider: {provider}")
        implementation = backend.get("implementation", "auto")
        if not isinstance(implementation, str) or not implementation:
            raise ValueError("implementation must be a nonempty backend-provided ID or 'auto'")
        return copy.deepcopy(dict(backend))

    @property
    def backend(self) -> str:
        return self.config["backend"]["require"]

    @property
    def implementation(self) -> str:
        return self.config["backend"].get("implementation", "auto")

    @property
    def block_size(self) -> tuple[int, int]:
        return tuple(self.config["block_size"])

    @property
    def selection(self) -> dict[str, Any]:
        return copy.deepcopy(self.config["selection"])


@dataclass
class AttentionConfig:
    """Per-role attention backend configuration.

    Lookup precedence for a given (role, role_category):
      1. per_role[role]         — exact match
      2. per_role[role_category] — category fallback (e.g. "ltx2.audio_to_video" → "cross")
      3. default                — global default
      4. platform default       — unchanged platform logic
    """

    default: AttentionSpec | BlockSparseAttentionSpec | None = None
    per_role: dict[str, AttentionSpec | BlockSparseAttentionSpec] = field(default_factory=dict)
    presets: dict[str, AttentionSpec | BlockSparseAttentionSpec] = field(default_factory=dict)
    layout: dict[str, Any] | None = None
    layouts: dict[str, Any] | None = None
    schedule: dict[str, Any] | None = None
    small_request: dict[str, Any] | None = None
    additional_schedules: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        active = any(value is not None for value in (self.layout, self.layouts, self.schedule))
        if active and (self.default is not None or self.per_role):
            raise ValueError("An active strategy is mutually exclusive with default and per_role")
        if self.default is not None:
            self.default = self._coerce_spec_or_none(self.default, "default")

        normalized_per_role: dict[str, AttentionSpec | BlockSparseAttentionSpec] = {}
        for role_key, spec_data in self._normalize_per_role_mapping(self.per_role).items():
            spec = self._coerce_spec_or_none(spec_data, f"per_role[{role_key!r}]")
            if spec is not None:
                normalized_per_role[role_key] = spec
        self.per_role = normalized_per_role
        if not isinstance(self.presets, Mapping):
            raise ValueError("presets must be a mapping")
        normalized_presets = {}
        for name, raw in self.presets.items():
            if not isinstance(name, str) or not name:
                raise ValueError("Preset names must be nonempty strings")
            spec = self._coerce_spec(raw, f"presets[{name!r}]")
            normalized_presets[name] = spec
        self.presets = normalized_presets
        self.strategy = None
        if active:
            from vllm_omni.diffusion.attention.strategy import AttentionStrategy

            self.strategy = AttentionStrategy(
                self.presets, self.layout, self.layouts, self.schedule, self.small_request, self.additional_schedules
            )
        elif self.additional_schedules:
            raise ValueError("Named schedules require an active attention strategy")
        elif self.small_request is not None:
            raise ValueError("small_request requires an active strategy with layouts and a schedule")

    @staticmethod
    def _coerce_spec(spec_data: Any, field_name: str) -> AttentionSpec | BlockSparseAttentionSpec:
        if isinstance(spec_data, (AttentionSpec, BlockSparseAttentionSpec)):
            return spec_data
        if isinstance(spec_data, str):
            return AttentionSpec(backend=spec_data)
        if isinstance(spec_data, Mapping):
            if "name" in spec_data or "config" in spec_data:
                if spec_data.keys() - {"name", "config"}:
                    raise ValueError("Cannot mix backend-specific fields with name/config")
                return BlockSparseAttentionSpec(**dict(spec_data))
            return AttentionSpec(**dict(spec_data))
        raise TypeError(f"Expected str, dict, or AttentionSpec for {field_name}, got {type(spec_data)!r}")

    @classmethod
    def _coerce_spec_or_none(cls, spec_data: Any, field_name: str) -> AttentionSpec | BlockSparseAttentionSpec | None:
        spec = cls._coerce_spec(spec_data, field_name)
        if spec.backend.lower() == "auto":
            return None
        return spec

    @classmethod
    def _normalize_per_role_mapping(cls, raw_per_role: Any) -> dict[str, Any]:
        if raw_per_role is None:
            return {}
        if not isinstance(raw_per_role, Mapping):
            raise TypeError(f"Expected dict for AttentionConfig.per_role, got {type(raw_per_role)!r}")

        normalized: dict[str, Any] = {}
        for role_key, spec_data in raw_per_role.items():
            cls._flatten_per_role_entry([role_key], spec_data, normalized)
        return normalized

    @classmethod
    def _flatten_per_role_entry(
        cls,
        path: list[str],
        node: Any,
        normalized: dict[str, Any],
    ) -> None:
        role = ".".join(path)
        if not isinstance(node, Mapping):
            normalized[role] = node
            return

        spec_keys = {
            "backend",
            "skip_softmax",
            "quant",
            "fastvideo_vsa_topk",
            "fastvideo_vsa_provider",
            "fastvideo_vsa_precision",
            "sparge",
            "block_sparse",
            "sla",
            "name",
            "config",
        }
        node_dict = dict(node)
        node_keys = set(node_dict)
        if node_keys & spec_keys:
            if not node_keys <= spec_keys:
                raise ValueError(
                    f"Invalid per_role entry for role {role!r}: cannot mix backend/skip_softmax with nested role keys."
                )
            normalized[role] = node_dict
            return

        if not node_dict:
            raise ValueError(f"Empty per_role entry for role {role!r}")

        for child_key, child_value in node_dict.items():
            cls._flatten_per_role_entry([*path, child_key], child_value, normalized)

    def resolve_with_source(
        self,
        role: str = "self",
        role_category: str | None = None,
    ) -> tuple[AttentionSpec | BlockSparseAttentionSpec | None, str | None]:
        """Resolve the AttentionSpec and report which config entry matched."""
        if self.strategy is not None:
            raise ValueError("Active attention strategies require operation/layout resolution, not a single role spec")
        spec = self.per_role.get(role)
        if spec is not None:
            return spec, f"attention_config.per_role[{role!r}]"
        if role_category is not None:
            spec = self.per_role.get(role_category)
            if spec is not None:
                return spec, f"attention_config.per_role[{role_category!r}] (role_category fallback)"
        if self.default is not None:
            return self.default, "attention_config.default"
        return None, None


@dataclass
class AttentionScheduleConfig:
    """Startup-owned profiles with default integer-step ranges or sigma windows.

    Profiles resolve their own roles, without merging the baseline or its
    environment fallback. Candidate construction and hardware validation happen
    later, with the actual model layers available.
    """

    profiles: dict[str, AttentionConfig] = field(default_factory=dict)
    default: AttentionSchedule = ()
    # Ascending [low, high) windows; high=1 also includes 1. Cannot coexist with default ranges.
    sigma: AttentionSigmaSchedule = ()

    def __post_init__(self) -> None:
        if not isinstance(self.profiles, Mapping):
            raise TypeError("diffusion_attention_schedule.profiles must be a mapping")
        normalized = {}
        for name, profile in self.profiles.items():
            validate_attention_profile_name(name)
            if not isinstance(profile, (AttentionConfig, Mapping)):
                raise TypeError(f"attention profile {name!r} must be an AttentionConfig or mapping")
            normalized[name] = parse_attention_config(copy.deepcopy(profile))
        self.profiles = normalized
        default = parse_attention_schedule(self.default)
        if default is None:
            raise TypeError("diffusion_attention_schedule.default must be a list of ranges, not None")
        validate_attention_schedule(default, profiles=self.profiles)
        self.default = default
        sigma = parse_attention_sigma_schedule(self.sigma)
        if sigma is None:
            raise TypeError("diffusion_attention_schedule.sigma must be a list of windows, not None")
        validate_attention_sigma_schedule(sigma, profiles=self.profiles)
        if self.default and sigma:
            raise ValueError(
                "diffusion_attention_schedule cannot combine default step ranges with sigma windows; "
                "leave one of them empty"
            )
        self.sigma = sigma


def parse_attention_schedule_config(
    value: AttentionScheduleConfig | Mapping[str, Any] | str | None,
) -> AttentionScheduleConfig | None:
    """Normalize service config without initializing backends or reading env vars.

    A config without profiles can never select a candidate (its default and sigma must then be empty), so it
    is returned as None: no schedule, and no compile boundary on the attention layers.
    """
    if value is None:
        return None
    if isinstance(value, str):
        value = json.loads(value)
    if isinstance(value, AttentionScheduleConfig):
        config = AttentionScheduleConfig(profiles=value.profiles, default=value.default, sigma=value.sigma)
    elif isinstance(value, Mapping):
        config = AttentionScheduleConfig(**dict(value))
    else:
        raise TypeError(
            "diffusion_attention_schedule must be an AttentionScheduleConfig, mapping, JSON object, or None"
        )
    return config if config.profiles else None


def parse_attention_config(
    attention_config: AttentionConfig | Mapping[str, Any] | None = None,
    *,
    attention_backend: str | None = None,
    fastvideo_vsa_topk: int | None = None,
) -> AttentionConfig:
    """Pure type-conversion: coerce *attention_config* to an AttentionConfig.

    Optionally merges an ``attention_backend`` shorthand into the config's
    ``default`` field.  This does **not** read environment variables —
    use :func:`build_attention_config` for the full normalisation that
    should happen exactly once in ``OmniDiffusionConfig.__post_init__``.
    """
    if attention_config is None:
        normalized = AttentionConfig()
    elif isinstance(attention_config, AttentionConfig):
        normalized = copy.deepcopy(attention_config)
    elif isinstance(attention_config, Mapping):
        normalized = AttentionConfig(**dict(attention_config))
    else:
        raise TypeError(
            f"attention_config must be an AttentionConfig, mapping, or None; got {type(attention_config)!r}"
        )

    if attention_backend is not None:
        if normalized.strategy is not None:
            raise ValueError("An active strategy is mutually exclusive with --diffusion-attention-backend")
        if normalized.default is not None:
            raise ValueError(
                "--diffusion-attention-backend is mutually exclusive with --diffusion-attention-config.default.backend."
            )
        if attention_backend.lower() != "auto":
            normalized.default = AttentionSpec(backend=attention_backend)

    if fastvideo_vsa_topk is not None:
        if normalized.default is None:
            raise ValueError("--fastvideo-vsa-topk requires --diffusion-attention-backend FASTVIDEO_VSA.")
        if not isinstance(normalized.default, AttentionSpec) or normalized.default.backend.upper() != "FASTVIDEO_VSA":
            raise ValueError("--fastvideo-vsa-topk is only valid with the FASTVIDEO_VSA backend.")
        normalized.default.fastvideo_vsa_topk = fastvideo_vsa_topk
        normalized.default.__post_init__()

    return normalized


def build_attention_config(
    attention_config: AttentionConfig | Mapping[str, Any] | None = None,
) -> AttentionConfig:
    """Normalize diffusion attention config — the single authoritative entry point.

    Called exactly once in ``OmniDiffusionConfig.__post_init__``.
    Handles type-conversion **and** env-var fallback
    (``DIFFUSION_ATTENTION_BACKEND`` and ``DIFFUSION_ATTENTION_QUANT``).
    """
    normalized = parse_attention_config(attention_config)

    if normalized.strategy is not None or normalized.default is not None:
        return normalized

    env_attention_backend = os.environ.get("DIFFUSION_ATTENTION_BACKEND")
    if env_attention_backend is None:
        return normalized

    if env_attention_backend.lower() == "auto":
        return normalized

    # If config file doesn't explicitly setup quantization specs, optionally set
    # from the env-var.
    quant = None
    env_attention_quant = os.environ.get("DIFFUSION_ATTENTION_QUANT")
    if env_attention_quant is not None:
        fields = [field.strip() for field in env_attention_quant.split(":")]
        if len(fields) not in (2, 4) or not all(fields):
            raise ValueError(
                "DIFFUSION_ATTENTION_QUANT must have the format <dtype_qk>:<dtype_vo>[:<q_block_size>:<k_block_size>]."
            )
        quant_kwargs: dict[str, Any] = {
            "dtype_qk": fields[0],
            "dtype_vo": fields[1],
        }
        if len(fields) == 4:
            q_block_size, k_block_size = int(fields[2]), int(fields[3])
            if (q_block_size, k_block_size) != (0, 0):
                quant_kwargs.update(
                    q_block_size=q_block_size,
                    k_block_size=k_block_size,
                )
        quant = AttnQuantSpec(**quant_kwargs)

    normalized.default = AttentionSpec(backend=env_attention_backend, quant=quant)
    logger.info(
        "Parsed attention config from DIFFUSION_ATTENTION_BACKEND '%s': default=%s, per_role=%s",
        env_attention_backend,
        normalized.default,
        {k: v.backend for k, v in normalized.per_role.items()},
    )
    return normalized


def validate_kv_cache_dtype_vs_attention_specs(
    kv_cache_dtype: str | None,
    attention_config: "AttentionConfig | None",
    schedule: "AttentionScheduleConfig | None" = None,
) -> None:
    """Validate precision selectors and precision-specific execution options.

    ``diffusion_kv_cache_dtype`` requests quantized attention for every layer;
    explicit ``quant.dtype_qk``, ``quant.dtype_vo`` or ``quant.precision`` overrides
    conflict with it.
    Execution options such as ``flashinfer_backend`` or MindIE modes may coexist
    with the global knob when no quant dtype or precision is set. Attention
    schedule profiles follow the same rule, because a scheduled step keeps the
    global knob. MindIE execution options must match the spec's precision or
    the global precision before skip-step, skip-layer and model opt-outs apply.
    Raise ValueError for conflicting selectors or incompatible options.
    """
    global_dtype = None if kv_cache_dtype in (None, "auto", "float") else kv_cache_dtype
    configs = {"diffusion_attention_config": attention_config}
    if schedule is not None:
        configs |= {
            f"diffusion_attention_schedule profile {name!r}": profile for name, profile in schedule.profiles.items()
        }
    specs = [
        (source, spec)
        for source, source_config in configs.items()
        if source_config is not None
        for spec in (source_config.default, *source_config.per_role.values())
    ]
    for source, spec in specs:
        if not isinstance(spec, AttentionSpec) or spec.quant is None:
            continue
        quant = spec.quant
        if global_dtype is not None and any(
            value is not None for value in (quant.dtype_qk, quant.dtype_vo, quant.precision)
        ):
            raise ValueError(
                f"diffusion_kv_cache_dtype conflicts with a {source} quant spec: "
                "the unified knob already requests quantized attention. Remove the explicit "
                "quant spec, or set diffusion_kv_cache_dtype to 'auto' and keep the spec."
            )
        if spec.backend.upper() != "FLASH_ATTN":
            continue
        precision = quant.precision or global_dtype
        for option, required_precision in (
            ("fp8_fa_mode", "fp8"),
            ("mxfp4_scale_alg", "mxfp4"),
            ("mxfp4_dst_type_max", "mxfp4"),
        ):
            if getattr(quant, option) is not None and precision != required_precision:
                raise ValueError(
                    f"{source}: quant.{option} requires precision {required_precision!r}, "
                    f"but resolved precision is {precision!r}. "
                    "Set a matching quant.precision or diffusion_kv_cache_dtype, or remove the option."
                )


@dataclass
class OmniACK:
    """
    Handshake payload from Workers to Orchestrator.
    """

    task_id: str
    status: str
    stage_id: int | None = None
    rank: int | None = None
    freed_bytes: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)
    """
    Additional telemetry such as:
    - max_contiguous_block: for fragmentation analysis.
    - cuda_graph_recalled: boolean if graphs were successfully destroyed/rebuilt.
    - latency_ms: time taken for the D2H/H2D transfer.
    """
    error_msg: str | None = None


@dataclass
class OmniSleepTask:
    """Structured sleep instruction."""

    task_id: str
    level: int = 2
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class OmniWakeTask:
    """Structured wake-up instruction."""

    task_id: str
    tags: list[str] | None = None


class CuMemTag(str, Enum):
    """Tags representing specific CuMem allocations for sleep/wake state tracking."""

    WEIGHTS = "weights"
    WEIGHT_SLOTS = "weight_slots"
    KV_CACHE = "kv_cache"


# Special message broadcast via scheduler queues to signal worker shutdown.
SHUTDOWN_MESSAGE = {"type": "shutdown"}
