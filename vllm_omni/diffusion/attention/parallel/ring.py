# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from vllm.logger import init_logger

# import torch.distributed as dist # Not used directly here, but good practice if needed
from vllm_omni.diffusion.attention.backends.ring import xpu_ring_attn
from vllm_omni.diffusion.attention.backends.ring.ring_globals import (
    FA3_SUPPORTED_CUDA_MAJORS,
    HAS_AITER,
    HAS_FA3,
    HAS_FA4,
    HAS_FLASH_ATTN,
    HAS_PPU_FA3,
    IS_PPU,
    bundled_flash_attn_version,
)
from vllm_omni.diffusion.attention.backends.ring.ring_selector import AttnType
from vllm_omni.diffusion.attention.parallel.base import (
    ParallelAttentionContext,
    # ParallelAttentionStrategy, # Not used in type hint below currently
)
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelGroupCoordinator

if TYPE_CHECKING:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

logger = init_logger(__name__)


def _can_use_vllm_flash_attn(device: torch.device) -> bool:
    return bundled_flash_attn_version(device) is not None


def _can_use_fa3(device: torch.device) -> bool:
    """Return whether the installed FA3 kernels support ``device``.

    Importing an extension only proves that its Python module is installed.
    When the source publishes a supported-major contract, also check it before
    entering a CUDA launcher that may abort instead of raising an exception.
    """
    if not HAS_FA3 or device.type != "cuda":
        return False
    if IS_PPU:
        return HAS_PPU_FA3
    if FA3_SUPPORTED_CUDA_MAJORS is None:
        return True
    major, _minor = torch.cuda.get_device_capability(device)
    return major in FA3_SUPPORTED_CUDA_MAJORS


def _can_use_fa4(device: torch.device) -> bool:
    """Return whether the installed FA4 kernels support ``device``."""
    if not HAS_FA4 or device.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major >= 10


def _can_use_fa2(device: torch.device) -> bool:
    """Return whether the FA2 backend supports ``device``.

    FA2's CUDA backend supports Ampere, Ada, and Hopper.  Blackwell support is
    provided by the separate FA4 implementation.
    """
    if not HAS_FLASH_ATTN or device.type != "cuda":
        return False
    major, _minor = torch.cuda.get_device_capability(device)
    return major in (8, 9)


@dataclass(frozen=True, slots=True)
class _RingCtx(ParallelAttentionContext):
    """Per-forward context for Ring sequence-parallel attention."""

    # Ring attention typically doesn't need complex context for post-processing
    # as the output is already correctly sharded along sequence dimension.
    pass


class RingParallelAttention:
    """Ring sequence-parallel strategy.

    This strategy prepares inputs for Ring Attention.
    Key responsibilities:
    - Concatenate joint_query (Text) to query (Image) if present.
    - Keep joint_key/value separate in metadata for the Ring kernel to handle as static prefix.
    """

    def __init__(
        self,
        sp_group: SequenceParallelGroupCoordinator,
        attn_backend_pref: str | None = None,
        attn_backend_explicit: bool = False,
        backend_kwargs: Mapping[str, Any] | None = None,
        attn_spec: Any | None = None,
    ) -> None:
        self._sp_group = sp_group
        self.attn_backend_pref = attn_backend_pref
        self.attn_backend_explicit = attn_backend_explicit
        self.backend_kwargs = dict(backend_kwargs or {})
        self.attn_spec = attn_spec
        self._ring_group_key = xpu_ring_attn.register_ring_process_group(getattr(sp_group, "ring_group", None))

    @property
    def enabled(self) -> bool:
        return True

    @property
    def name(self) -> str:
        return "ring"

    def pre_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
    ):
        joint_tensor_query = None
        joint_strategy = "front"

        if attn_metadata is not None:
            joint_tensor_query = attn_metadata.joint_query
            joint_strategy = attn_metadata.joint_strategy

        if joint_tensor_query is not None:
            supported_joint_strategy = ["front", "rear"]
            if joint_strategy not in supported_joint_strategy:
                raise ValueError(f"joint_strategy: {joint_strategy} not supported.")

            if joint_strategy == "front":
                query = torch.cat([joint_tensor_query, query], dim=1)
            else:
                query = torch.cat([query, joint_tensor_query], dim=1)

            # Note: We do NOT concatenate joint_key/value here.
            # They are preserved in attn_metadata and will be passed
            # explicitly to ring_flash_attn_func.

        ctx = _RingCtx(name=self.name)
        return query, key, value, attn_metadata, ctx

    def post_attention(self, attn_output: torch.Tensor, ctx: ParallelAttentionContext | None) -> torch.Tensor:
        # Ring attention output is already sharded correctly along sequence dimension.
        return attn_output

    def _ring_topology(self) -> tuple[int, int]:
        world = getattr(self._sp_group, "ring_world_size", None)
        rank = getattr(self._sp_group, "ring_rank", None)
        if (
            isinstance(world, int)
            and not isinstance(world, bool)
            and isinstance(rank, int)
            and not isinstance(rank, bool)
        ):
            return world, rank
        ring_group = getattr(self._sp_group, "ring_group", None)
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_world_size(ring_group)), int(torch.distributed.get_rank(ring_group))
        return 1, 0

    def _run_xpu_deepsymm(
        self,
        *,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        joint_key: torch.Tensor | None,
        joint_value: torch.Tensor | None,
        valid_kv_length: int | None,
        joint_strategy: str,
        joint_sharded: bool,
        has_attn_mask: bool,
        has_joint_attn_mask: bool,
        softmax_scale: float,
        causal: bool,
        fail_fast: bool,
    ) -> torch.Tensor | None:
        config = xpu_ring_attn.resolve_deepsymm_ring_config(
            self.attn_backend_pref,
            backend_kwargs=self.backend_kwargs,
            attn_spec=self.attn_spec,
        )
        backend_label = self.attn_backend_pref or "SageAttention"
        if not xpu_ring_attn.is_xe3p_xpu_ring():
            if fail_fast:
                raise ValueError(f"{backend_label} Ring SP on XPU uses DeepSymm and requires an Xe3P device.")
            return None
        deepsymm_available, import_error = xpu_ring_attn.deepsymm_ring_api_status()
        if not deepsymm_available:
            if fail_fast:
                raise ImportError(import_error)
            return None
        ring_world_size, ring_rank = self._ring_topology()
        support_error = xpu_ring_attn.deepsymm_support_error(
            query=query,
            key=key,
            value=value,
            joint_key=joint_key,
            joint_value=joint_value,
            valid_kv_length=valid_kv_length,
            ring_rank=ring_rank,
            ring_world_size=ring_world_size,
            precision=config.precision,
            softmax_scale=softmax_scale,
            causal=causal,
            joint_strategy=joint_strategy,
            joint_sharded=joint_sharded,
            has_attn_mask=has_attn_mask,
            has_joint_attn_mask=has_joint_attn_mask,
            outlier_heads=config.outlier_heads,
            main_head_method=config.main_head_method,
            outlier_mode=config.outlier_mode,
            fallback_backend=config.fallback_backend,
            fallback_qk_rotation=config.fallback_qk_rotation,
            fallback_rotation_seed=config.fallback_rotation_seed,
            fallback_smooth_v=config.fallback_smooth_v,
            hmt=config.hmt,
        )
        if support_error is not None:
            if fail_fast:
                raise ValueError(
                    f"{backend_label} Ring SP on XPU with DeepSymm does not support this input: {support_error}"
                )
            logger.debug("XPU Ring SP falling back to TORCH_SDPA: %s", support_error)
            return None
        return xpu_ring_attn.dispatch_deepsymm_ring_attention(
            query=query,
            key=key,
            value=value,
            joint_key=joint_key,
            joint_value=joint_value,
            valid_kv_length=valid_kv_length,
            process_group_key=self._ring_group_key,
            ring_rank=ring_rank,
            ring_world_size=ring_world_size,
            precision=config.precision,
            softmax_scale=softmax_scale,
            joint_strategy=joint_strategy,
            joint_sharded=joint_sharded,
            smooth_v=config.smooth_v,
            qk_rotation=config.qk_rotation,
            rotation_seed=config.rotation_seed,
            outlier_heads=config.outlier_heads,
            main_head_method=config.main_head_method,
            outlier_mode=config.outlier_mode,
            fallback_backend=config.fallback_backend,
            fallback_qk_rotation=config.fallback_qk_rotation,
            fallback_rotation_seed=config.fallback_rotation_seed,
            fallback_smooth_v=config.fallback_smooth_v,
            hmt=config.hmt,
        )

    def run_attention(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None,
        softmax_scale: float | None = None,
        causal: bool = False,
    ) -> torch.Tensor:
        """Run the actual Ring Attention kernel."""
        if softmax_scale is None:
            softmax_scale = query.shape[-1] ** -0.5

        backend_pref = self.attn_backend_pref
        if backend_pref is not None:
            backend_pref = backend_pref.lower()

        # Extract joint tensors
        joint_key, joint_value = None, None
        joint_strategy = "front"
        joint_sharded = False
        has_attn_mask = False
        has_joint_attn_mask = False
        valid_kv_length = None
        if attn_metadata is not None:
            joint_key = attn_metadata.joint_key
            joint_value = attn_metadata.joint_value
            valid_kv_length = attn_metadata.extra.get("valid_kv_length")
            if attn_metadata.joint_strategy is not None:
                joint_strategy = attn_metadata.joint_strategy
            joint_sharded = attn_metadata.joint_sharded
            has_attn_mask = attn_metadata.attn_mask is not None
            has_joint_attn_mask = attn_metadata.joint_attn_mask is not None

        def _run_sdpa() -> torch.Tensor:
            from vllm_omni.diffusion.attention.backends.ring_pytorch_attn import ring_pytorch_attn_func

            return ring_pytorch_attn_func(
                query,
                key,
                value,
                softmax_scale=softmax_scale,
                causal=causal,
                group=self._sp_group.ring_group,
                op_type="efficient",
                joint_tensor_key=joint_key,
                joint_tensor_value=joint_value,
                joint_strategy=joint_strategy,
                valid_kv_length=valid_kv_length,
            )

        # Ring only implements local Flash/AITER and SDPA kernels. HuggingFace
        # Hub FA and other non-local backends can use the SDPA ring path only
        # when they came from automatic platform selection. An explicit
        # request must never silently substitute local FA4/FA3/FA2.
        _sdpa_prefs = {
            "sdpa",
            "torch",
            "torch_sdpa",
        }
        _non_ring_prefs = {
            "cudnn_attn",
            "flashinfer_attn",
            "trtllm_attn",
            "flash_attn_hub",
            "flash_attn_3_hub",
        }
        if backend_pref in _sdpa_prefs:
            return _run_sdpa()
        is_xpu = xpu_ring_attn.is_xpu_ring_tensor(query)
        if backend_pref in {"sage_attn", "sage_attn_3"}:
            if not is_xpu:
                if self.attn_backend_explicit:
                    raise ValueError(
                        f"{self.attn_backend_pref} was explicitly selected, but ring sequence parallelism "
                        "has no implementation for that backend. Select TORCH_SDPA/FLASH_ATTN or use Ulysses SP."
                    )
                return _run_sdpa()
            fail_fast = backend_pref == "sage_attn" or self.attn_backend_explicit
            result = self._run_xpu_deepsymm(
                query=query,
                key=key,
                value=value,
                joint_key=joint_key,
                joint_value=joint_value,
                valid_kv_length=valid_kv_length,
                joint_strategy=joint_strategy,
                joint_sharded=joint_sharded,
                has_attn_mask=has_attn_mask,
                has_joint_attn_mask=has_joint_attn_mask,
                softmax_scale=softmax_scale,
                causal=causal,
                fail_fast=fail_fast,
            )
            if result is not None:
                return result
            return _run_sdpa()
        if backend_pref in _non_ring_prefs:
            if self.attn_backend_explicit:
                raise ValueError(
                    f"{self.attn_backend_pref} was explicitly selected, but ring sequence parallelism "
                    "has no implementation for that backend. Select TORCH_SDPA/FLASH_ATTN or use Ulysses SP."
                )
            return _run_sdpa()

        if query.dtype == torch.float32:
            if self.attn_backend_explicit:
                raise ValueError(
                    f"{self.attn_backend_pref} was explicitly selected for ring attention, "
                    "but its ring kernel does not support float32. Select TORCH_SDPA or use a supported dtype."
                )
            return _run_sdpa()

        if is_xpu:
            result = self._run_xpu_deepsymm(
                query=query,
                key=key,
                value=value,
                joint_key=joint_key,
                joint_value=joint_value,
                valid_kv_length=valid_kv_length,
                joint_strategy=joint_strategy,
                joint_sharded=joint_sharded,
                has_attn_mask=has_attn_mask,
                has_joint_attn_mask=has_joint_attn_mask,
                softmax_scale=softmax_scale,
                causal=causal,
                fail_fast=False,
            )
            if result is not None:
                return result

        # SAIL's CUDA-compatible device type must not enable NVIDIA kernels.
        can_use_vllm_fa = not IS_PPU and _can_use_vllm_flash_attn(query.device)
        can_use_fa4 = not IS_PPU and _can_use_fa4(query.device)
        can_use_fa3 = _can_use_fa3(query.device)
        can_use_fa2 = not IS_PPU and _can_use_fa2(query.device)
        can_use_aiter = not IS_PPU and not is_xpu and HAS_AITER
        if not any((can_use_vllm_fa, can_use_fa4, can_use_fa3, can_use_fa2, can_use_aiter)):
            if self.attn_backend_explicit:
                raise RuntimeError(
                    f"{self.attn_backend_pref} was explicitly selected, but no compatible ring kernel "
                    f"is available for device {query.device}."
                )
            logger.warning_once(
                "Automatic ring backend selection chose TORCH_SDPA because no compatible "
                "vLLM FA/FA2/FA3/FA4/AITER ring kernel is available for this device."
            )
            return _run_sdpa()

        from vllm_omni.diffusion.attention.backends.ring_flash_attn import ring_flash_attn_func

        if can_use_vllm_fa:
            attn_type = AttnType.VLLM_FA
        elif can_use_fa4:
            attn_type = AttnType.FA4
        # Prefer FA3 over FA2 on Ampere/Ada/Hopper. On ROCm, use AITER.
        elif can_use_fa3:
            attn_type = AttnType.FA3
        elif can_use_aiter:
            attn_type = AttnType.AITER
        elif can_use_fa2:
            attn_type = AttnType.FA
        else:
            raise RuntimeError("No compatible Flash Attention backend is available for ring attention.")

        return ring_flash_attn_func(
            query,
            key,
            value,
            dropout_p=0.0,
            softmax_scale=softmax_scale,
            causal=causal,
            window_size=(-1, -1),
            softcap=0.0,
            alibi_slopes=None,
            deterministic=False,
            group=self._sp_group.ring_group,
            attn_type=attn_type,
            joint_tensor_key=joint_key,
            joint_tensor_value=joint_value,
            joint_strategy=joint_strategy,
            valid_kv_length=valid_kv_length,
        )
