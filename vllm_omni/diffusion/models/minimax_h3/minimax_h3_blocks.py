# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared architecture and DiT blocks for MiniMax H3 and its control branch."""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from vllm.lora.layers import BaseLayerWithLoRA
from vllm.model_executor.layers.linear import (
    ColumnParallelLinear,
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionBackend,
    AttentionMetadata,
    PackedPaddingMetadata,
    VideoTokenLayout,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend
from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout
from vllm_omni.diffusion.attention.fasth3_ascend import resolve_fasth3_ascend_attention
from vllm_omni.diffusion.attention.layer import Attention, ScheduleCandidate, StrategyAttention, build_attention
from vllm_omni.diffusion.attention.strategy import AttentionOperation
from vllm_omni.diffusion.forward_context import get_forward_context, is_forward_context_available
from vllm_omni.diffusion.kv_offload_config import REFERENCE_ISOLATION
from vllm_omni.diffusion.layers.activation import SiluAndMul
from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope
from vllm_omni.diffusion.layers.indexed_modulation import (
    indexed_gate,
    indexed_gate_rms_norm_scale_shift,
    rms_norm_indexed_scale_shift,
)
from vllm_omni.diffusion.layers.norm import RMSNorm
from vllm_omni.diffusion.layers.rope import RotaryEmbedding
from vllm_omni.diffusion.offloader.module_residency import BoundedAllocatorCache, PinnedModuleStager
from vllm_omni.platforms import current_omni_platform

from .adaln_cache import MiniMaxH3RuntimeAdalnCache
from .ops.fc1_swiglu import fc1_swiglu, fc1_swiglu_supported
from .vdnh3 import VDNConfig, VDNH3HybridAttention

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from .reference_isolation import MiniMaxH3ReferenceIsolation
    from .reference_kv_cache import MiniMaxH3ReferenceKVTier2State

_BF16_DTYPE = torch.bfloat16
_FP32_DTYPE = torch.float32


# AdaLN modality count: token tags carry -1 for padding and 0/1/2 for
# video/text/audio tokens (padding is clamped to 0 before the embedding
# lookup and masked out afterwards).
MINIMAX_H3_ADALN_MODALITY_NUM = 3


# Opt-in fp16-range protection for the NPU ascend_laser_attention kernel
# (consumed only via the "laser_input_scale" extra key; other backends and
# platforms ignore it). The kernel stores unscaled QK^T in an fp16 GM
# workspace, and H3's outlier activations (per-element amax in the hundreds)
# push dot products past fp16 max 65504, turning whole 128-row blocks NaN.
# 256 is a power of two, so pre-dividing q/k/v and the compensating
# kernel-scale/output multiplies are exact in floating point.
MINIMAX_H3_LASER_INPUT_SCALE = 256.0
_LASER_FOLD_ALLOWED_DTYPES = (torch.bfloat16, torch.float32)


# Packed multi-request forwards require the attention backend to actually
# consume cu_seqlens as a block-diagonal plan (not a padding-mask rebuild that
# spans the full packed row). The pipeline gates on this capability before
# packing, and ``_run_packed_attention`` re-checks it per forward; a name-only
# gate would let FLASH_ATTN's NPU/XPU code paths through even though those
# variants would silently attend across request boundaries.
def _ring_sequence_parallel_is_active(attention_layer: Attention) -> bool:
    """Match :meth:`Attention._get_active_parallel_strategy` for Ring."""
    if not getattr(attention_layer, "use_ring", False) or getattr(attention_layer, "skip_sequence_parallel", False):
        return False
    if is_forward_context_available() and not get_forward_context().sp_active:
        return False
    return True


def _attention_isolates_packed_requests(attention_layer: Any, backend: type[AttentionBackend] | None = None) -> bool:
    """True if this attention layer keeps N-document packed boundaries.

    Requires a backend advertising ``supports_multi_doc_packed_varlen`` *and*
    that the layer is not running under ring sequence parallelism (the ring
    kernel dispatches through its own attention that ignores the packed
    cu_seqlens regardless of the configured backend). ``backend`` defaults to
    the layer's baseline; a forward passes the backend it will run.
    """
    if backend is None:
        backend = getattr(attention_layer, "attn_backend", None)
    if backend is None or not backend.supports_multi_doc_packed_varlen():
        return False
    return not _ring_sequence_parallel_is_active(attention_layer)


def _candidate_excludes_packed_padding(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check: every DiT forward pads its packed documents to the sequence alignment."""
    backend = record.backend_cls
    if (
        backend.supports_packed_mask_free()
        or backend.supports_prefix_kv_slicing
        or backend.supports_attention_mask(record.spec)
    ):
        return None
    return (
        "MiniMax H3 pads every packed document, and this backend supports neither mask-free packed "
        "padding, prefix K/V slicing nor an attention mask, so it cannot exclude the padding rows"
    )


def _fasth3_requires_vsa_candidate(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check for FastH3 VSA students, registered once their gates are built."""
    if record.backend_cls.get_name() == "FASTVIDEO_VSA":
        return None
    return (
        "the FastH3 student was distilled for FASTVIDEO_VSA and its compression gates are read only by "
        "that backend, so every DiT profile must select FASTVIDEO_VSA"
    )


def _vdn_requires_vdnh3_candidate(record: ScheduleCandidate) -> str | None:
    """Schedule candidate check for VDN-H3 checkpoints, registered by MiniMaxH3Attention.enable_vdn."""
    if record.backend_cls.get_name() == "VDNH3_ATTN":
        return None
    return (
        "the VDN-H3 checkpoint pairs its learned attention half with the VDNH3_ATTN frame window, which "
        "every other backend ignores, so every DiT profile must select VDNH3_ATTN"
    )


@dataclass
class MiniMaxH3DiTArchConfig:
    num_layers: int = 50
    token_refiner_num_layers: int = 2
    hidden_size: int = 5376
    num_attention_heads: int = 56
    attention_head_dim: int = 128
    ffn_hidden_size: int = 14336
    latents_dim: int = 24
    audio_latents_dim: int = 32
    patch_size: tuple[int, int, int] = (1, 2, 2)
    text_dim: int = 5120
    timestep_input_dim: int = 256
    time_embed_hidden_size: int = 5376
    time_embed_dim: int = 2688
    adaln_out_features: int = 18 * 5376
    final_adaln_out_features: int = 2 * 5376
    rope_inv_freq_len: int = 16
    norm_eps: float = 1e-5
    qk_norm_eps: float = 1e-5
    final_norm_eps: float = 1e-5
    pdd_steps: int | None = None
    # False for an image checkpoint without the audio input/output projections
    # (audio_patch_proj, final_layer.audio_out); it serves no audio rows.
    audio_enabled: bool = True

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> MiniMaxH3DiTArchConfig:
        # The modular Diffusers checkpoint uses these spellings for the same
        # architecture. Normalize before constructing the existing native DiT.
        aliases = {
            "num_refiner_layers": "token_refiner_num_layers",
            "ffn_dim": "ffn_hidden_size",
            "in_channels": "latents_dim",
            "audio_in_channels": "audio_latents_dim",
            "freq_dim": "timestep_input_dim",
            "time_embed_hidden_dim": "time_embed_hidden_size",
            "rope_freq_dim": "rope_inv_freq_len",
        }
        config = {aliases.get(name, name): value for name, value in config.items()}
        fields = cls.__dataclass_fields__
        values = {name: config[name] for name in fields if name in config}
        if "patch_size" in values:
            values["patch_size"] = tuple(values["patch_size"])
        arch = cls(**values)
        if type(arch.audio_enabled) is not bool:
            raise ValueError(f"audio_enabled must be a bool, got {arch.audio_enabled!r}")
        if not arch.audio_enabled and arch.pdd_steps is not None:
            raise ValueError("an audio-free MiniMax H3 DiT cannot use the FastH3 pdd_steps heads")
        if len(arch.patch_size) != 3:
            raise ValueError(f"patch_size must contain three values, got {arch.patch_size!r}")
        return arch


def _norm(size: int, *, eps: float, dtype: torch.dtype = _BF16_DTYPE) -> RMSNorm:
    # RMSNorm uses fp32 accumulation with bf16 inputs and outputs.
    # torch.nn.RMSNorm upcasts reduced-precision inputs for the variance
    # reduction, matching that accumulation semantic.
    return RMSNorm(size, eps=eps, dtype=dtype)


class MiniMaxH3Attention(nn.Module):
    enrc_partitions: int = 1
    # Full sparse checkpoints pin a ratio; legacy adapters use backend top-k.
    vsa_sparsity: float | None = None
    vsa_tile_size: int = 64
    vsa_ref_policy: str | None = None
    vsa_ref_keep_rate: float | None = None
    # Class-level defaults keep folding disabled on instances that bypass
    # __init__ (e.g., object.__new__ stubs) or return early for StrategyAttention.
    _allow_laser_weight_fold: bool = False
    _laser_input_scale_folded: bool = False
    _laser_fold_checked: bool = False
    _laser_folded_weight_ptrs: tuple[tuple[int, int], ...] | None = None

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        role: str = "self",
        role_category: str | None = None,
        operation: AttentionOperation | None = None,
        skip_sequence_parallel: bool = False,
        allow_laser_weight_fold: bool = True,
    ) -> None:
        super().__init__()
        self.total_num_heads = arch.num_attention_heads
        self.head_dim = arch.attention_head_dim
        inner_dim = self.total_num_heads * self.head_dim
        self.softmax_scale = self.head_dim**-0.5
        self.qkv_proj = QKVParallelLinear(
            hidden_size=arch.hidden_size,
            head_size=self.head_dim,
            total_num_heads=self.total_num_heads,
            total_num_kv_heads=self.total_num_heads,
            bias=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.qkv_proj",
            return_bias=True,
        )
        self.num_heads = self.qkv_proj.num_heads
        self.num_kv_heads = self.qkv_proj.num_kv_heads
        self.rot_dim = 6 * arch.rope_inv_freq_len
        self.q_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.k_norm = _norm(arch.attention_head_dim, eps=arch.qk_norm_eps)
        self.rope = RotaryEmbedding(is_neox_style=True, half_head_dim=False)
        self.out_proj = RowParallelLinear(
            inner_dim,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.out_proj",
        )
        # VSA compression gate. A FastH3 VSA artifact assigns this projection
        # with ``.set_weight``; the dense path never builds it, so the module is
        # created only once the loader knows a VSA artifact is coming.
        self.to_gate_compress: ColumnParallelLinear | None = None
        self._gate_hidden_size = arch.hidden_size
        self._gate_quant_config = quant_config
        self._gate_prefix = f"{prefix}.to_gate_compress"
        # VDN-H3 hybrid attention; built by enable_vdn for a VDN checkpoint.
        self.vdn: VDNH3HybridAttention | None = None
        self._prefix = prefix
        from .attention.fastvideo_h3 import MiniMaxH3VSAImpl

        if role == "self" and prefix.startswith("blocks."):
            role = "minimax_h3.dit"
            if role_category is None:
                role_category = "self"

        self.attention = build_attention(
            operation=operation,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_size=self.head_dim,
            softmax_scale=self.softmax_scale,
            causal=False,
            # Packed rows reach the impl as [B, S, N, D].
            qkv_layout="BSND",
            role=role,
            role_category=role_category,
            skip_sequence_parallel=skip_sequence_parallel,
            prefix=prefix,
            impl_overrides={"FASTVIDEO_VSA": MiniMaxH3VSAImpl},
        )
        self.sla_module: nn.Module | None = None
        if isinstance(self.attention, StrategyAttention):
            return
        if self.attention.attn_backend.get_name() == "SLA_ATTN":
            from vllm_omni.diffusion.attention.backends.sla_attn import SLAAttentionImpl

            impl = self.attention.attention
            assert isinstance(impl, SLAAttentionImpl)
            if self.attention.use_ring or self.attention.parallel_strategy.name not in ("none", "ulysses"):
                raise ValueError("MiniMax-H3 SLA supports local attention or pure Ulysses only (ring_degree=1).")
            self.sla_module = impl.sla_module
            for parameter in self.sla_module.proj_l.parameters():
                parameter.is_checkpoint_optional = impl.config.zero_init
                parameter.is_checkpoint_required = not impl.config.zero_init
        self.attention.add_schedule_candidate_check(self._sla_candidate_check)
        self._allow_laser_weight_fold: bool = bool(allow_laser_weight_fold)
        self._laser_input_scale_folded: bool = False
        self._laser_fold_checked: bool = False
        self._laser_folded_weight_ptrs: tuple[tuple[int, int], ...] | None = None

    def disable_laser_weight_fold(self) -> None:
        """Disable LaserAttention weight folding (e.g., when a block offloader reloads weights)."""
        if self._laser_input_scale_folded:
            raise RuntimeError(
                f"{self._prefix}: cannot disable LaserAttention weight folding after weights were already folded."
            )
        self._allow_laser_weight_fold = False

    def _current_laser_weight_ptrs(self) -> tuple[tuple[int, int], ...]:
        return tuple(
            (id(w), int(w.data_ptr()))
            for w in (
                self.q_norm.weight,
                self.k_norm.weight,
                self.qkv_proj.weight,
                self.out_proj.weight,
            )
        )

    def _attention_supports_fixed_laser_prefix_path(self) -> bool:
        """Return True only when this layer is pinned to NPU FLASH_ATTN without ring/SP/schedule switching."""
        attn = getattr(self, "attention", None)
        if attn is None or isinstance(attn, StrategyAttention):
            return False
        if (
            getattr(attn, "_schedule_configured", False)
            or getattr(attn, "use_ring", False)
            or getattr(attn, "causal", False)
            or getattr(attn, "_has_custom_attention", False)
            or getattr(attn, "_scheduler_paged_kv", False)
            or getattr(attn, "_has_spec_quantization", False)
            or getattr(attn, "_explicit_cross_contract", False)
        ):
            return False
        parallel_strategy = getattr(attn, "parallel_strategy", None)
        if parallel_strategy is not None and (
            getattr(parallel_strategy, "enabled", False) or getattr(parallel_strategy, "name", "none") != "none"
        ):
            return False
        backend = getattr(attn, "attn_backend", None)
        if backend is None or backend.get_name() != "FLASH_ATTN":
            return False
        effective_attention = getattr(attn, "effective_attention", None)
        if callable(effective_attention):
            _, effective_backend, _ = effective_attention()
            if effective_backend is None or effective_backend.get_name() != "FLASH_ATTN":
                return False
        return True

    def _fold_laser_input_scale(self, input_scale: float = MINIMAX_H3_LASER_INPUT_SCALE) -> bool:
        """Fold ``MINIMAX_H3_LASER_INPUT_SCALE`` (256.0 = 2^8) into eligible BF16/FP32 weights once.

        Absorbs ``1 / 256`` into ``q_norm.weight``, ``k_norm.weight``, and the V
        slice of ``qkv_proj.weight``, and ``256`` into ``out_proj.weight``.
        Restricted to BF16/FP32 weights (FP16 is rejected to avoid subnormal
        underflow on V weights) and to fixed non-offloaded NPU FLASH_ATTN layers
        pinned to the ``ascend_laser_attention`` prefix-KV-slice path.
        """
        scale = float(input_scale)
        if scale != MINIMAX_H3_LASER_INPUT_SCALE:
            return False
        if self._laser_input_scale_folded:
            return True
        if not self._allow_laser_weight_fold:
            return False
        if not self._attention_supports_fixed_laser_prefix_path():
            return False
        # Fake MXFP4 subclasses UnquantizedLinearMethod but quantizes activations in apply().
        from vllm_omni.quantization.mxfp4_fake_config import MXFP4FakeLinearMethod

        if (
            self.vdn is not None
            or self.to_gate_compress is not None
            or getattr(self, "sla_module", None) is not None
            or isinstance(self.qkv_proj, BaseLayerWithLoRA)
            or isinstance(self.out_proj, BaseLayerWithLoRA)
            or not isinstance(getattr(self.qkv_proj, "quant_method", None), UnquantizedLinearMethod)
            or not isinstance(getattr(self.out_proj, "quant_method", None), UnquantizedLinearMethod)
            or isinstance(getattr(self.qkv_proj, "quant_method", None), MXFP4FakeLinearMethod)
            or isinstance(getattr(self.out_proj, "quant_method", None), MXFP4FakeLinearMethod)
            or getattr(self.qkv_proj, "bias", None) is not None
            or getattr(self.out_proj, "bias", None) is not None
            or getattr(self.q_norm, "weight", None) is None
            or getattr(self.k_norm, "weight", None) is None
        ):
            return False

        weights = (
            self.q_norm.weight,
            self.k_norm.weight,
            self.qkv_proj.weight,
            self.out_proj.weight,
        )
        if any(w.numel() == 0 or w.dtype not in _LASER_FOLD_ALLOWED_DTYPES for w in weights):
            return False

        v_start = (self.num_heads + self.num_kv_heads) * self.head_dim
        expected_qkv_rows = (self.num_heads + 2 * self.num_kv_heads) * self.head_dim
        if self.qkv_proj.weight.shape[0] != expected_qkv_rows or v_start >= expected_qkv_rows:
            return False

        inv_scale = 1.0 / scale
        with torch.no_grad():
            self.q_norm.weight.data.mul_(inv_scale)
            self.k_norm.weight.data.mul_(inv_scale)
            self.qkv_proj.weight.data[v_start:].mul_(inv_scale)
            self.out_proj.weight.data.mul_(scale)
        self._laser_input_scale_folded = True
        self._laser_folded_weight_ptrs = self._current_laser_weight_ptrs()
        return True

    @torch.compiler.disable
    def _maybe_fold_laser_input_scale(
        self,
        x: torch.Tensor,
        *,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_compact: bool = False,
        reference_isolation: MiniMaxH3ReferenceIsolation | None = None,
        vdn_window: VDNLayout | None = None,
        attention_layout: int | None = None,
    ) -> None:
        if self._laser_fold_checked:
            return
        self._laser_fold_checked = True
        if (
            self._allow_laser_weight_fold
            and x.device.type == "npu"
            and x.dtype in _LASER_FOLD_ALLOWED_DTYPES
            and os.environ.get("VLLM_OMNI_MINIMAX_H3_LASER_WEIGHT_FOLD", "0") == "1"
            and os.environ.get("MINDIE_SD_FA_TYPE", "") == "ascend_laser_attention"
            and "blocks." in self._prefix
            and "refiner" not in self._prefix
            and num_requests == 1
            and sp_seq_lens is None
            and reference_kv_state is None
            and not reference_kv_compact
            and reference_isolation is None
            and vdn_window is None
            and attention_layout is None
        ):
            self._fold_laser_input_scale(MINIMAX_H3_LASER_INPUT_SCALE)

    def _assert_folded_laser_contract(
        self,
        *,
        backend: type[AttentionBackend] | None,
        strategy: bool,
        use_ring: bool,
        num_requests: int,
        gate_compress: torch.Tensor | None,
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None,
        reference_kv_compact: bool,
        reference_isolation: MiniMaxH3ReferenceIsolation | None,
        vdn_window: VDNLayout | None,
        attention_layout: int | None,
    ) -> None:
        if (
            os.environ.get("MINDIE_SD_FA_TYPE", "") != "ascend_laser_attention"
            or strategy
            or use_ring
            or backend is None
            or backend.get_name() != "FLASH_ATTN"
            or num_requests != 1
            or gate_compress is not None
            or reference_kv_state is not None
            or reference_kv_compact
            or reference_isolation is not None
            or vdn_window is not None
            or attention_layout is not None
        ):
            raise RuntimeError(
                f"{self._prefix}: LaserAttention weights were folded for 2^8 prefix-KV-slice execution, "
                "but this call violates the fixed FLASH_ATTN ascend_laser_attention contract; "
                "refusing silent fallback with uncompensated Q/K scale."
            )
        if (
            self._laser_folded_weight_ptrs is not None
            and self._current_laser_weight_ptrs() != self._laser_folded_weight_ptrs
        ):
            raise RuntimeError(
                f"{self._prefix}: attention weight tensors were replaced/reloaded after LaserAttention "
                "weight folding; refusing to run with mismatched folded flag."
            )

    def configure_enrc_partitions(self) -> None:
        """Resolve the send layout once, outside the per-step SP context."""
        attention = self.attention
        if isinstance(attention, StrategyAttention) or attention.attn_backend.get_name() != "FLASH_ATTN":
            return
        partitions = getattr(attention.parallel_strategy, "qkv_head_partitions", 1)
        if (
            partitions > 1
            and self.num_heads % partitions == 0
            and self.num_kv_heads % partitions == 0
            and attention._effective_kv_cache_dtype() is None
        ):
            self.enrc_partitions = partitions

    def _sla_candidate_check(self, record: ScheduleCandidate) -> str | None:
        if self.sla_module is not None or record.backend_cls.get_name() == "SLA_ATTN":
            return "MiniMax-H3 SLA does not support attention schedules; select a fixed per-role backend."
        return None

    def enable_vsa_gate(self) -> None:
        """Build the VSA compression gate this attention would otherwise lack.

        Called before ``load_weights`` so the artifact's ``.set_weight`` tensor
        has a parameter to land on. Zero-initialized like the Wan VSA layers, so
        a gate that never receives weights degrades to sparse-only selection
        rather than to garbage.
        """
        if self.to_gate_compress is not None:
            return
        self.to_gate_compress = ColumnParallelLinear(
            self._gate_hidden_size,
            self.total_num_heads * self.head_dim,
            bias=False,
            params_dtype=_BF16_DTYPE,
            quant_config=self._gate_quant_config,
            prefix=self._gate_prefix,
        )
        if hasattr(self.to_gate_compress, "weight"):
            nn.init.zeros_(self.to_gate_compress.weight)
        self.attention.add_schedule_candidate_check(_fasth3_requires_vsa_candidate)

    def _vsa_candidate_needs_gate(self, record: ScheduleCandidate) -> str | None:
        """Schedule candidate check: MiniMaxH3VSAImpl routes by H3 segments only when a VSA gate exists.

        A gateless layer whose baseline is already FASTVIDEO_VSA runs the same dense fallback without
        a schedule, so the candidate changes nothing there. This covers transformers_ref in the
        combined partition under FastH3 VSA, which gates only self.transformer while the FastH3
        contract resolves every self role to FASTVIDEO_VSA, and base H3 served with that baseline.
        """
        if record.backend_cls.get_name() != "FASTVIDEO_VSA" or self.to_gate_compress is not None:
            return None
        if self.attention.attn_backend.get_name() == "FASTVIDEO_VSA":
            return None
        return (
            "this attention has no VSA compression gate, so it never passes vsa_h3_prefix_segments and "
            "FASTVIDEO_VSA would run dense SDPA at every scheduled step; serve a FastH3 VSA checkpoint or "
            "select another backend for the profile"
        )

    def enable_vdn(self, config: VDNConfig) -> None:
        """Attach the learned half of VDN-H3 hybrid attention (see ``vdnh3.py``)."""
        backend = self.attention.attn_backend.get_name()
        if backend != "VDNH3_ATTN":
            raise ValueError(f"VDN-H3 attention needs the VDNH3_ATTN backend, but {self._prefix} resolved {backend}")
        self.vdn = VDNH3HybridAttention(
            self._gate_hidden_size,
            self.total_num_heads,
            self.head_dim,
            config,
            quant_config=self._gate_quant_config,
            prefix=f"{self._prefix}.vdn",
        )
        self.attention.add_schedule_candidate_check(_vdn_requires_vdnh3_candidate)

    def _apply_rope(self, x: torch.Tensor, freqs: torch.Tensor) -> torch.Tensor:
        """Rotate the first rot_dim head dims; pass the rest through.

        x: [T, heads, head_dim]; freqs: [T, rot_dim]. In the unfused path, cos/sin
        are cast to the activation dtype before the elementwise math.
        """
        rot_dim = self.rot_dim
        x_rot, x_pass = x[..., :rot_dim], x[..., rot_dim:]
        cos = torch.cos(freqs).to(x.dtype)  # [T, rot_dim]
        sin = torch.sin(freqs).to(x.dtype)
        x_rot = self.rope(x_rot, cos, sin)
        return torch.cat((x_rot, x_pass), dim=-1)

    @torch.compiler.disable
    def _run_packed_attention_eager(self, *args, **kwargs):
        return self._run_packed_attention(*args, **kwargs)

    def _run_packed_attention(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        gate_compress: torch.Tensor | None = None,
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        reference_isolation: MiniMaxH3ReferenceIsolation | None = None,
        vdn_window: VDNLayout | None = None,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        """Build packed metadata and run the selected attention executor.

        On a compact reuse step Q contains target rows only. Tier2 captures
        reference K/V after Ulysses has exchanged sequence rows for head shards,
        then prepends the balanced cached head shard as a K/V-only prefix. This
        avoids both rebuilding reference QKV and redistributing cached K/V.
        """
        if not 0 < max_seqlen <= packed_total:
            raise ValueError(
                f"max_seqlen must be within the packed sequence, got {max_seqlen} for length {packed_total}"
            )
        if reference_kv_compact and num_requests != 1:
            raise ValueError("compacted reference KV currently supports one request")

        reference_rows = 0
        if reference_kv_state is not None:
            if reference_kv_layer_index is None:
                raise RuntimeError("reference-KV cache requires a main-DiT layer index")
            if reference_kv_compact:
                reference_rows = reference_kv_state.global_reference_rows

        kv_total = packed_total + reference_rows
        kv_max_seqlen = max_seqlen + reference_rows
        if reference_rows:
            kv_cu_seqlens = cu_seqlens.clone()
            kv_cu_seqlens[1:] += reference_rows
        else:
            kv_cu_seqlens = cu_seqlens

        attn_mask = None
        mask_free_packed_padding = False
        strategy = isinstance(self.attention, StrategyAttention)
        attention = self.attention.for_layout(attention_layout) if strategy else self.attention
        use_ring = False if strategy else _ring_sequence_parallel_is_active(attention)
        # Read once per forward: during an active scheduled denoise step this is
        # the candidate the layer dispatches to, and the packed layout below
        # must match that backend rather than the baseline.
        backend = attention.attn_backend if strategy else attention.effective_attention()[1]
        if self._laser_input_scale_folded:
            self._assert_folded_laser_contract(
                backend=backend,
                strategy=strategy,
                use_ring=use_ring,
                num_requests=num_requests,
                gate_compress=gate_compress,
                reference_kv_state=reference_kv_state,
                reference_kv_compact=reference_kv_compact,
                reference_isolation=reference_isolation,
                vdn_window=vdn_window,
                attention_layout=attention_layout,
            )
        if getattr(self, "sla_module", None) is not None and (
            reference_kv_state is not None
            or reference_kv_compact
            or (reference_isolation is not None and reference_isolation.reference_rows > 0)
            or vdn_window is not None
        ):
            raise ValueError("MiniMax-H3 SLA does not support reference-KV reuse, reference isolation or VDN windows.")
        if num_requests > 1:
            if not _attention_isolates_packed_requests(attention, backend):
                backend_name = backend.get_name()
                raise ValueError(
                    f"MiniMax H3 packed a {num_requests}-request batch, but the resolved "
                    f"attention ({backend_name}, use_ring={getattr(attention, 'use_ring', False)}) "
                    "does not isolate multi-document packed cu_seqlens. Run one request "
                    "per forward on this backend."
                )
            used_q = packed_total
            used_kv = kv_total
        else:
            used_q = min(max_seqlen, packed_total)
            used_kv = min(kv_max_seqlen, kv_total)
            mask_free_packed_padding = not use_ring and (
                (reference_isolation is not None and reference_isolation.reference_rows > 0)
                or backend.supports_packed_mask_free()
                or (
                    reference_kv_compact
                    and backend.get_name() == "RAINFUSION_ATTN"
                    and FlashAttentionBackend.supports_packed_mask_free()
                )
            )
            no_mask = not use_ring and (backend.supports_prefix_kv_slicing or mask_free_packed_padding)
            # Hybrid Ulysses reshards Q to one ring partition before the ring
            # kernel runs, so a global key mask cannot pass its query-length
            # check. Ring consumes valid_kv_length directly.
            if used_kv < kv_total and not no_mask and not use_ring:
                attn_mask = torch.arange(kv_total, device=q.device)[None] < used_kv

        if self._laser_input_scale_folded and attn_mask is not None:
            raise RuntimeError(
                f"{self._prefix}: LaserAttention weights were folded for mask-free 2^8 prefix-KV-slice "
                "execution, but an explicit attn_mask was constructed; refusing silent fallback."
            )

        extra: dict[str, Any] = {
            "cu_seqlens_q": cu_seqlens,
            "cu_seqlens_k": kv_cu_seqlens,
            "max_seqlen_q": max_seqlen,
            "max_seqlen_k": kv_max_seqlen,
            "valid_kv_length": used_kv,
            # Conditioning remains eligible for pruning in the sparse experiment.
            "protected_kv_prefix": 0,
            "npu_attn_varlen": not use_ring,
            "laser_input_scale": MINIMAX_H3_LASER_INPUT_SCALE,
            **({"laser_input_scale_folded": True} if self._laser_input_scale_folded else {}),
            **({"vsa_h3_sparsity": self.vsa_sparsity} if self.vsa_sparsity is not None else {}),
            "vsa_h3_tile_size": self.vsa_tile_size,
            "vsa_h3_ref_policy": self.vsa_ref_policy,
            "vsa_h3_ref_keep_rate": self.vsa_ref_keep_rate,
        }
        if q.ndim == 4:
            extra["qkv_head_partitions"] = q.shape[0]
        else:
            q, k, v = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
        if gate_compress is not None:
            extra["gate_compress"] = gate_compress.unsqueeze(0)
        ascend_vsa = current_omni_platform.is_npu() and resolve_fasth3_ascend_attention()[0] is not None
        if (gate_compress is not None or ascend_vsa) and video_layout is not None and video_layout.video_spans:
            extra["vsa_h3_prefix_segments"] = vsa_prefix_segments
        if reference_isolation is not None and reference_isolation.reference_rows:
            extra[REFERENCE_ISOLATION] = (reference_isolation, reference_kv_compact)
        if vdn_window is not None:
            extra["vdn_window"] = vdn_window
        if reference_kv_compact:
            extra["minimax_h3_compact_reference_rows"] = reference_rows
        if reference_kv_state is not None:
            extra["minimax_h3_reference_kv_post_parallel"] = (
                reference_kv_state,
                reference_kv_layer_index,
                reference_kv_compact,
            )
            if reference_kv_compact:
                kv_video_layout = getattr(reference_kv_state, "_reference_kv_video_layout", None)
                if kv_video_layout is not None:
                    extra["minimax_h3_reference_kv_video_layout"] = kv_video_layout

        metadata = AttentionMetadata(
            attn_mask=attn_mask,
            packed_padding=(
                PackedPaddingMetadata(
                    q_length=used_q,
                    kv_length=used_kv,
                    cu_seqlens_q=cu_seqlens[:2],
                    cu_seqlens_k=kv_cu_seqlens[:2],
                )
                if mask_free_packed_padding
                else None
            ),
            extra=extra,
            video_layout=video_layout,
        )
        return attention(q, k, v, metadata).squeeze(0)

    def _project_qkv(
        self, x: torch.Tensor, rope_table: torch.Tensor | None, vdn_window: VDNLayout | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        """Project/normalize/rotate QKV, retaining raw Q/K for the VDN branch."""
        qkv, _ = self.qkv_proj(x)
        if self.vdn is not None and vdn_window is None:
            raise ValueError(f"{self._prefix} is VDN-H3 hybrid attention but received no VDN window")
        head_counts = [self.num_heads, self.num_kv_heads, self.num_kv_heads]
        if rope_table is None:
            packed = qkv.unflatten(-1, (-1, self.head_dim))
            q_raw, k_raw, v = packed.split(head_counts, dim=1)
            q = self.q_norm(q_raw)
            k = self.k_norm(k_raw)
            return q, k, v, q_raw, k_raw

        q, k, v, q_raw, k_raw = fused_qkv_split_norm_rope(
            qkv,
            self.q_norm.weight,
            self.k_norm.weight,
            rope_table,
            self.q_norm.variance_epsilon,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            head_dim=self.head_dim,
            num_head_partitions=self.enrc_partitions,
        )
        if self.vdn is not None and q_raw is None:
            packed = qkv.unflatten(-1, (-1, self.head_dim))
            q_raw, k_raw, _ = packed.split(head_counts, dim=1)
        return q, k, v, q_raw, k_raw

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int | None = None,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_layer_index: int | None = None,
        reference_kv_compact: bool = False,
        reference_isolation: MiniMaxH3ReferenceIsolation | None = None,
        vdn_window: VDNLayout | None = None,
        attention_layout: int | None = None,
    ) -> torch.Tensor:
        """x: [T, hidden] packed thd rows -> [T, hidden].

        Operation order: fused qkv projection -> per-head q/k RMSNorm -> RoPE
        on q/k -> variable-length non-causal flash attention -> output projection.

        With Ulysses sequence parallelism, x holds this rank's row shard;
        qkv/norm/RoPE run locally, an all-to-all trades sequence for heads.
        Each rank attends the full sequence with heads/world_size local heads,
        so cu_seqlens retains global packed-document semantics. The inverse
        all-to-all restores the row shard before the output projection.
        """
        if not self._laser_fold_checked:
            self._maybe_fold_laser_input_scale(
                x,
                num_requests=num_requests,
                sp_seq_lens=sp_seq_lens,
                reference_kv_state=reference_kv_state,
                reference_kv_compact=reference_kv_compact,
                reference_isolation=reference_isolation,
                vdn_window=vdn_window,
                attention_layout=attention_layout,
            )
        total = x.shape[0]
        if reference_kv_compact:
            if reference_kv_state is None or reference_kv_layer_index is None:
                raise RuntimeError("compacted reference KV requires state and layer index")
            reference_kv_state.record_projection_skip(
                reference_kv_layer_index,
                reference_kv_state.local_sequence_rows,
                projected_rows=total,
            )
        q, k, v, q_raw, k_raw = self._project_qkv(x, rope_table, vdn_window)

        # The gate is projected from the same local rows as Q. Pure Ulysses
        # reshards it alongside Q/K/V in UlyssesParallelAttention so each VSA
        # rank receives the full sequence for its local head shard.
        gate_compress = None
        if self.to_gate_compress is not None and (
            not current_omni_platform.is_npu() or resolve_fasth3_ascend_attention()[0] == "vsa"
        ):
            gate_result = self.to_gate_compress(x)
            gate_compress = gate_result[0] if isinstance(gate_result, tuple) else gate_result
            gate_compress = gate_compress.view(total, self.num_heads, self.head_dim)

        # Each request contributes a document for its rows plus one for any
        # nonempty alignment padding. Local/Ulysses backends unpad it, while
        # Ring keeps aligned rows for fixed-size P2P buffers.
        run_attention = (
            self._run_packed_attention
            if isinstance(self.attention, StrategyAttention)
            else self._run_packed_attention_eager
        )
        out = run_attention(
            q,
            k,
            v,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            # Before Ulysses, q contains only this rank's row shard. The
            # backend receives the global sequence after all-to-all, so carry
            # its Python length explicitly instead of inferring it from q.
            packed_total=packed_total if packed_total is not None else total,
            num_requests=num_requests,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            gate_compress=gate_compress,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=reference_kv_layer_index,
            reference_kv_compact=reference_kv_compact,
            reference_isolation=reference_isolation,
            vdn_window=vdn_window,
            **({"attention_layout": attention_layout} if attention_layout is not None else {}),
        )
        if self.vdn is not None:
            out = self.vdn.gate_softmax(out, x)
        out = out.reshape(total, self.num_heads * self.head_dim)
        out, _ = self.out_proj(out)
        if self.vdn is not None:
            out = self.vdn.add_linear(out, x, q_raw, k_raw, v, vdn_window)
        return out


class MiniMaxH3MLP(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.fc1 = MergedColumnParallelLinear(
            arch.hidden_size,
            [arch.ffn_hidden_size, arch.ffn_hidden_size],
            bias=False,
            gather_output=False,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc1",
        )
        self.act_fn = SiluAndMul()
        # Chunk the fused fc1 output as [gate, up], then compute
        # silu(gate) * up.
        self.fc2 = RowParallelLinear(
            arch.ffn_hidden_size,
            arch.hidden_size,
            bias=False,
            input_is_parallel=True,
            params_dtype=_BF16_DTYPE,
            quant_config=quant_config,
            prefix=f"{prefix}.fc2",
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fuse_fc1_swiglu(x):
            hidden = fc1_swiglu(x, self.fc1.weight)
        else:
            hidden, _ = self.fc1(x)
            hidden = self.act_fn(hidden)
        out, _ = self.fc2(hidden)
        return out

    def _fuse_fc1_swiglu(self, x: torch.Tensor) -> bool:
        fc1 = self.fc1
        return (
            not isinstance(fc1, BaseLayerWithLoRA)
            and type(getattr(fc1, "quant_method", None)) is UnquantizedLinearMethod
            and fc1.bias is None
            and fc1_swiglu_supported(x, fc1.weight)
        )


class MiniMaxH3AdalnProj(nn.Module):
    """SiLU + zero-init linear over unique condition embeddings.

    Per block, three modalities each produce six H-wide vectors:
    [M, t_dim] -> [M, 3*6H] -> view(M*3, 6H) -> chunk(6).
    The final layer uses one modality and produces two H-wide vectors:
    [M, t_dim] -> [M, 2H] -> chunk(2).
    """

    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        out_features: int,
        quant_config: QuantizationConfig | None,
        *,
        expand_ratio: int,
        modality_num: int,
        prefix: str,
        adaln_cache: MiniMaxH3RuntimeAdalnCache | None = None,
    ) -> None:
        super().__init__()
        if out_features != expand_ratio * arch.hidden_size * modality_num:
            raise ValueError(
                f"adaln out_features mismatch: {out_features} != {expand_ratio}*{arch.hidden_size}*{modality_num}"
            )
        self._adaln_cache = adaln_cache
        self._offload_weights = adaln_cache is not None and adaln_cache.offload_weights
        self._online_checkpoint = adaln_cache is not None and adaln_cache.online_checkpoint
        self._weight_stager: PinnedModuleStager | None = None
        self._host_signature: tuple[Any, ...] | None = None
        if (self._offload_weights or self._online_checkpoint) and quant_config is not None:
            raise ValueError("MiniMax H3 AdaLN offload/online precomputation requires unquantized BF16 weights")
        self._cache_name = prefix + ".linear"
        self.expand_ratio = expand_ratio
        self.modality_num = modality_num
        self.hidden_size = arch.hidden_size
        if self._online_checkpoint:
            # SGLang-style online AdaLN: do not retain the 24.2 GiB projection weights.
            self.linear = None
        else:
            # Allocate host weights from the start: moving them after construction
            # would still require enough VRAM for the complete resident model.
            with torch.device("cpu") if self._offload_weights else nullcontext():
                self.linear = ColumnParallelLinear(
                    arch.time_embed_dim,
                    out_features,
                    bias=True,
                    gather_output=True,
                    params_dtype=_BF16_DTYPE,
                    quant_config=quant_config,
                    prefix=f"{prefix}.linear",
                )

    def _apply(self, fn, recurse=True):
        self._weight_stager = None
        self._host_signature = None
        if self._adaln_cache is not None:
            self._adaln_cache.clear()
        if not self._offload_weights:
            return super()._apply(fn, recurse=recurse)

        def keep_on_host(tensor):
            result = fn(tensor)
            return result if result.is_meta else result.cpu()

        return super()._apply(keep_on_host, recurse=recurse)

    def _offload_signature(self) -> tuple[Any, ...] | None:
        assert self._adaln_cache is not None
        try:
            return self._adaln_cache._signature(self.linear)
        except RuntimeError:
            # Weights created in inference_mode have no version counter.
            # Re-snapshot on every miss instead of trusting an immutable master.
            return None

    def _prepare_weight_stager(self, device: torch.device) -> None:
        if not self._offload_weights:
            return
        if device.type not in {"cuda", "npu"} or torch.is_grad_enabled() or torch.compiler.is_compiling():
            raise RuntimeError("MiniMax H3 AdaLN offload requires eager CUDA or NPU inference")
        assert self._adaln_cache is not None
        if self._adaln_cache._has_forward_hooks(self.linear):
            raise RuntimeError("MiniMax H3 AdaLN offload does not support projection forward hooks")
        signature = self._offload_signature()
        if (
            signature is None
            or self._weight_stager is None
            or self._weight_stager.device != device
            or self._host_signature != signature
        ):
            # Re-snapshot on parameter replacement, in-place edits or moves.
            # The CPU master remains the registered parameter storage between
            # calls, so normal cache version checks and weight loaders apply.
            self._weight_stager = PinnedModuleStager(self.linear, device, cache_retention=BoundedAllocatorCache(device))
            self._host_signature = self._offload_signature()

    def _project_many(self, embeddings: Sequence[torch.Tensor]) -> tuple[torch.Tensor, ...]:
        stager = self._weight_stager
        if stager is not None:
            stager.load()
        try:
            return tuple(self.linear(nn.functional.silu(embedding).to(_BF16_DTYPE))[0] for embedding in embeddings)
        finally:
            if stager is not None:
                stager.offload()

    def prefill_projections(self, embeddings: Mapping[str, torch.Tensor]) -> None:
        if not embeddings or self._adaln_cache is None or not self._offload_weights:
            return
        self._prepare_weight_stager(next(iter(embeddings.values())).device)
        output_bytes_per_row = self.modality_num * self.expand_ratio * self.hidden_size * _BF16_DTYPE.itemsize
        self._adaln_cache.prefill_projection(
            self._cache_name, self.linear, embeddings, self._project_many, output_bytes_per_row=output_bytes_per_row
        )

    def _project(self, t_emb: torch.Tensor) -> torch.Tensor:
        if self._online_checkpoint:
            assert self._adaln_cache is not None
            return self._adaln_cache.lookup_online(self._cache_name, t_emb)
        if self._offload_weights and self._weight_stager is None:
            self._prepare_weight_stager(t_emb.device)

        def project() -> torch.Tensor:
            self._prepare_weight_stager(t_emb.device)
            return self._project_many((t_emb,))[0]

        return (
            project()
            if self._adaln_cache is None
            else self._adaln_cache.project(self._cache_name, self.linear, t_emb, project)
        )

    @torch.compiler.disable
    def _project_cached(self, t_emb: torch.Tensor) -> torch.Tensor:
        # Cache decisions, TP hit voting and CPU storage rebinding are host
        # control flow. Keep this small boundary eager while the surrounding
        # norms, attention projections and MLP remain eligible for compilation.
        return self._project(t_emb)

    def forward(self, t_emb: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """t_emb: [M, t_dim] -> expand_ratio tensors of [M*modality_num, H]."""
        use_cache_boundary = self._adaln_cache is not None and (
            self._adaln_cache.max_bytes > 0 or self._offload_weights or self._online_checkpoint
        )
        x = self._project_cached(t_emb) if use_cache_boundary else self._project(t_emb)
        m = x.shape[0]
        x = x.view(m * self.modality_num, self.expand_ratio * self.hidden_size)
        return tuple(x.chunk(self.expand_ratio, dim=-1))


class MiniMaxH3DiTBlock(nn.Module):
    def __init__(
        self,
        arch: MiniMaxH3DiTArchConfig,
        quant_config: QuantizationConfig | None,
        *,
        prefix: str,
        layer_index: int,
        adaln_cache: MiniMaxH3RuntimeAdalnCache | None = None,
        operation: AttentionOperation | None = None,
        attention_cls: type[MiniMaxH3Attention] = MiniMaxH3Attention,
        allow_laser_weight_fold: bool = True,
    ) -> None:
        super().__init__()
        self.layer_index = int(layer_index)
        self.norm1 = _norm(arch.hidden_size, eps=arch.norm_eps)
        self.norm2 = _norm(arch.hidden_size, eps=arch.norm_eps)
        # The prefix also carries the block index that block-sparse attention
        # backends match against their skip_layers selector.
        # ``attention_cls`` lets a derived model (for example the TaoMate-H3
        # streaming variant) swap in a subclass of ``MiniMaxH3Attention`` that
        # keeps the checkpoint layout but changes the attention kernel path.
        self.attn = attention_cls(
            arch,
            quant_config,
            prefix=f"{prefix}.attn",
            operation=operation,
            role="minimax_h3.dit",
            role_category="self",
            allow_laser_weight_fold=allow_laser_weight_fold,
        )
        # Startup checks for attention schedule candidates. Only DiT blocks see
        # padded packed documents and can carry a VSA gate. The token refiner's
        # text rows are unpadded, and FASTVIDEO_VSA falls back to dense SDPA
        # there for the baseline too, so the refiner registers neither check.
        if not isinstance(self.attn.attention, StrategyAttention):
            self.attn.attention.add_schedule_candidate_check(_candidate_excludes_packed_padding)
            self.attn.attention.add_schedule_candidate_check(self.attn._vsa_candidate_needs_gate)
        self.mlp = MiniMaxH3MLP(
            arch,
            quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.adaln_proj = MiniMaxH3AdalnProj(
            arch,
            arch.adaln_out_features,
            quant_config,
            expand_ratio=6,
            modality_num=MINIMAX_H3_ADALN_MODALITY_NUM,
            prefix=f"{prefix}.adaln_proj",
            adaln_cache=adaln_cache,
        )

    def forward(
        self,
        x: torch.Tensor,
        *,
        t_emb: torch.Tensor,
        combined_indices: torch.Tensor,
        rope_table: torch.Tensor,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        packed_total: int,
        num_requests: int = 1,
        sp_seq_lens: list[int] | None = None,
        video_layout: VideoTokenLayout | None = None,
        vsa_prefix_segments: tuple[int, ...] = (),
        reference_kv_state: MiniMaxH3ReferenceKVTier2State | None = None,
        reference_kv_compact: bool = False,
        reference_isolation: MiniMaxH3ReferenceIsolation | None = None,
        vdn_window: VDNLayout | None = None,
        attention_layout: int | None = None,
        pending_gate: tuple[torch.Tensor, torch.Tensor] | None = None,
        defer_gate: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """x: [T, H]; t_emb: [M, t_dim]; combined_indices: [T]
        (= inverse_indices * modality_num + token_tags.clamp(min=0)).

        Each block computes AdaLN parameters once, then applies
        norm1 -> scale/shift -> attention -> gated residual, followed by
        norm2 -> scale/shift -> MLP -> gated residual.
        """
        (
            shift_msa,
            scale_msa,
            gate_msa,
            shift_mlp,
            scale_mlp,
            gate_mlp,
        ) = self.adaln_proj(t_emb)

        if pending_gate is None:
            residual = x
            h = rms_norm_indexed_scale_shift(
                x,
                self.norm1.weight,
                shift_msa,
                scale_msa,
                combined_indices,
                self.norm1.variance_epsilon,
            )
        else:
            residual, h = indexed_gate_rms_norm_scale_shift(
                x,
                pending_gate[0],
                pending_gate[1],
                self.norm1.weight,
                shift_msa,
                scale_msa,
                combined_indices,
                self.norm1.variance_epsilon,
            )
        h = self.attn(
            h,
            rope_table=rope_table,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            packed_total=packed_total,
            num_requests=num_requests,
            sp_seq_lens=sp_seq_lens,
            video_layout=video_layout,
            vsa_prefix_segments=vsa_prefix_segments,
            reference_kv_state=reference_kv_state,
            reference_kv_layer_index=self.layer_index if reference_kv_state is not None else None,
            reference_kv_compact=reference_kv_compact,
            reference_isolation=reference_isolation,
            vdn_window=vdn_window,
            **({"attention_layout": attention_layout} if attention_layout is not None else {}),
        )
        x, h = indexed_gate_rms_norm_scale_shift(
            residual,
            gate_msa,
            h,
            self.norm2.weight,
            shift_mlp,
            scale_mlp,
            combined_indices,
            self.norm2.variance_epsilon,
        )
        residual = x
        h = self.mlp(h)
        if defer_gate:
            return residual, (gate_mlp, h)
        return indexed_gate(residual, gate_mlp, h, combined_indices)
