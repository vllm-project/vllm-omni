# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.

"""Typed ``model_config`` settings for SparkStreamer-H3 serving.

All SparkStreamer serving knobs live under ``model_config`` with the
``sparkstreamer_*`` prefix (matching ``vllm_omni/deploy/sparkstreamer_h3.yaml``)
so no model-specific environment variables are required.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

_TRUTHY = frozenset({"1", "true", "yes", "on"})
_FALSY = frozenset({"0", "false", "no", "off", ""})


def _as_bool(value: Any, *, default: bool) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return value != 0
    raw = str(value).strip().lower()
    if raw in _TRUTHY:
        return True
    if raw in _FALSY:
        return False
    raise ValueError(f"Expected a boolean value, got {value!r}")


def _as_optional_bool(value: Any) -> bool | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    return _as_bool(value, default=False)


def _as_int(value: Any, *, default: int, name: str) -> int:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    try:
        return int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be an integer, got {value!r}") from exc


def _as_optional_int(value: Any, *, name: str) -> int | None:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return None
    return _as_int(value, default=0, name=name)


def _as_float(value: Any, *, default: float, name: str) -> float:
    if value is None or (isinstance(value, str) and value.strip() == ""):
        return default
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a float, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a float, got {value!r}") from exc


def _as_str(value: Any, *, default: str = "") -> str:
    if value is None:
        return default
    return str(value).strip()


def _as_optional_str(value: Any) -> str | None:
    if value is None:
        return None
    raw = str(value).strip()
    return raw or None


def _as_devices(value: Any) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        return tuple(d.strip() for d in value.split(",") if d.strip())
    return tuple(str(d).strip() for d in value if str(d).strip())


def reject_removed_switches(model_config: Mapping[str, Any] | None) -> None:
    """Reject removed post-training quantization switches."""
    if not model_config:
        return
    value = model_config.get("sparkstreamer_ptq")
    if value not in (None, "", "0", 0, False):
        raise ValueError(
            f"sparkstreamer_ptq={value!r} was removed with post-training quantization: "
            "quantization is trained (QAT) and replayed as trained "
            "(sparkstreamer_quant='auto'/'on'). Use sparkstreamer_qat_pack='kernels' "
            "with a QAT-trained adapter checkpoint instead."
        )


def resolve_vae_two_phase(
    model_config: Mapping[str, Any] | None = None,
    *,
    step_execution: bool = False,
    vae_layerwise: bool | None = None,
) -> bool:
    """Validate and resolve two-phase VAE decode mode from ``model_config``."""
    cfg = model_config or {}
    enabled = _as_bool(cfg.get("sparkstreamer_vae_two_phase"), default=False)
    if not enabled:
        return False
    if step_execution:
        raise ValueError("sparkstreamer_vae_two_phase requires full rollout mode, not AR step execution")
    layerwise = (
        _as_bool(cfg.get("sparkstreamer_vae_layerwise"), default=False)
        if vae_layerwise is None
        else bool(vae_layerwise)
    )
    if layerwise:
        raise ValueError("sparkstreamer_vae_two_phase is mutually exclusive with sparkstreamer_vae_layerwise")
    return True


_SINGLE_CARD_DEFAULTS: dict[str, Any] = {
    "adaln_offload": True,
    "adaln_precompute": True,
    "encoder_layerwise": True,
    "vae_layerwise": True,
    "offload_blocks": 50,
    "offload_mode": "streaming",
    "decode_async": False,
    "qat_cache_dequant": False,
}


@dataclass(frozen=True)
class SparkStreamerConfig:
    """Resolved SparkStreamer-H3 runtime configuration parsed from ``model_config``."""

    # Checkpoint and stage controls
    checkpoint_path: str | None = None
    merged_transformer: str | None = None
    checkpoint_weights: str = "live"
    stage: str = ""
    stage_steps: int | None = None
    sgf_plus_writer: str | None = None
    sgf_plus_warmup: bool = True

    # Quantization controls
    quant: str = "auto"
    qat_pack: str = "0"
    qat_gemm: str = "auto"
    qat_triton: bool = True
    qat_cache_dequant: bool = True

    # RoLA sparse attention controls
    rola_enabled: bool = False
    rola_enabled_explicit: bool = False
    rola_rank: int = 128
    rola_topk_ratio: float = 0.1
    rola_block_size: int = 64
    rola_provider: str = "triton"
    rola_fallback: str = "error"
    rola_force_current_block: bool = True
    rola_dense_chunks: int = 1
    rola_lowrank: bool = True
    tile_sizes_memo: bool = True
    bsa_stages: int | None = None
    bsa_warps: int | None = None
    bsa_tma: bool = False
    bsa_ws: bool = False

    # Audio-video layout controls
    audio_layout: str = ""
    audio_lag: int = 0
    audio_window: str = "time_trim"
    av_window_cache: str = "auto"

    # Attention / fastpath / graph controls
    fast: bool = False
    fast_vae_graph: bool = True
    fast_vae_spread: bool = True
    fast_capture: str = "warmup"
    fast_vae_devices: tuple[str, ...] = ()
    prefix_mlp_cache: bool = False
    segment_cache: bool = False
    visible_buffer: bool = False
    fused_bs: int = 8
    fused_warps: int = 4
    prefix_probe: bool = False
    fuse_rope_prope: bool = False
    warmup: bool = True

    # KV cache, offload, and parallelism controls
    history_chunks: int = 5
    kv_offload: str = "0"
    kv_gpu_chunks: int | None = None
    kv_pin: bool = False
    allow_tp: bool = False
    single_card: bool = False
    adaln_offload: bool | None = None
    adaln_precompute: bool = True
    offload_blocks: int = 0
    offload_mode: str = "sync"
    offload_profile: bool = False
    offload_min_free: float = 0.10
    mem_report: bool = False

    # Text encoder and video VAE controls
    text_encoder_device: str | None = None
    encoder_layerwise: bool = False
    encoder_layerwise_pin: bool = True
    encoder_resident: bool | None = None
    video_vae_device: str | None = None
    video_vae_dtype: str = "float32"
    vae_layerwise: bool = False
    vae_tiling: bool = False
    vae_tiles: bool = False
    vae_tiles_pipeline: bool = False
    vae_tiles_async: bool = True
    vae_tiles_pending: int = 2
    vae_two_phase: bool = False
    vae_narrow_half: bool = True
    decode_async: bool = False
    anchor_on_gpu: bool = False

    @classmethod
    def from_model_config(cls, model_config: Mapping[str, Any] | None) -> SparkStreamerConfig:
        """Build a validated ``SparkStreamerConfig`` from ``od_config.model_config``."""
        cfg = model_config or {}
        reject_removed_switches(cfg)

        single_card = _as_bool(cfg.get("sparkstreamer_single_card"), default=False)
        topk_raw = cfg.get("sparkstreamer_rola_topk_ratio", cfg.get("sparkstreamer_rola_topk"))
        block_raw = cfg.get("sparkstreamer_rola_block_size", cfg.get("sparkstreamer_rola_block"))
        enc_dev_raw = cfg.get("sparkstreamer_text_encoder_device", cfg.get("sparkstreamer_encoder_device"))

        resolved = cls(
            checkpoint_path=_as_optional_str(cfg.get("sparkstreamer_checkpoint_path")),
            merged_transformer=_as_optional_str(cfg.get("sparkstreamer_merged_transformer")),
            checkpoint_weights=_as_str(cfg.get("sparkstreamer_checkpoint_weights"), default="live") or "live",
            stage=_as_str(cfg.get("sparkstreamer_stage"), default=""),
            stage_steps=_as_optional_int(cfg.get("sparkstreamer_stage_steps"), name="sparkstreamer_stage_steps"),
            sgf_plus_writer=_as_optional_str(cfg.get("sparkstreamer_sgf_plus_writer")),
            sgf_plus_warmup=_as_bool(cfg.get("sparkstreamer_sgf_plus_warmup"), default=True),
            quant=_as_str(cfg.get("sparkstreamer_quant"), default="auto") or "auto",
            qat_pack=_as_str(cfg.get("sparkstreamer_qat_pack"), default="0").lower(),
            qat_gemm=_as_str(cfg.get("sparkstreamer_qat_gemm"), default="auto").lower() or "auto",
            qat_triton=_as_bool(cfg.get("sparkstreamer_h3_qat_triton"), default=True),
            qat_cache_dequant=_as_bool(cfg.get("sparkstreamer_qat_cache_dequant"), default=True),
            rola_enabled_explicit=cfg.get("sparkstreamer_rola_enabled") is not None,
            rola_enabled=_as_bool(cfg.get("sparkstreamer_rola_enabled"), default=False),
            rola_rank=_as_int(cfg.get("sparkstreamer_rola_rank"), default=128, name="sparkstreamer_rola_rank"),
            rola_topk_ratio=_as_float(topk_raw, default=0.1, name="sparkstreamer_rola_topk_ratio"),
            rola_block_size=_as_int(block_raw, default=64, name="sparkstreamer_rola_block_size"),
            rola_provider=_as_str(cfg.get("sparkstreamer_rola_provider"), default="triton") or "triton",
            rola_fallback=_as_str(cfg.get("sparkstreamer_rola_fallback"), default="error") or "error",
            rola_force_current_block=_as_bool(cfg.get("sparkstreamer_rola_force_current_block"), default=True),
            rola_dense_chunks=_as_int(
                cfg.get("sparkstreamer_rola_dense_chunks"),
                default=1,
                name="sparkstreamer_rola_dense_chunks",
            ),
            rola_lowrank=_as_bool(cfg.get("sparkstreamer_rola_lowrank"), default=True),
            tile_sizes_memo=_as_bool(cfg.get("sparkstreamer_tile_sizes_memo"), default=True),
            bsa_stages=_as_optional_int(cfg.get("sparkstreamer_bsa_stages"), name="sparkstreamer_bsa_stages"),
            bsa_warps=_as_optional_int(cfg.get("sparkstreamer_bsa_warps"), name="sparkstreamer_bsa_warps"),
            bsa_tma=_as_bool(cfg.get("sparkstreamer_bsa_tma"), default=False),
            bsa_ws=_as_bool(cfg.get("sparkstreamer_bsa_ws"), default=False),
            audio_layout=_as_str(cfg.get("sparkstreamer_audio_layout"), default=""),
            audio_lag=_as_int(cfg.get("sparkstreamer_audio_lag"), default=0, name="sparkstreamer_audio_lag"),
            audio_window=_as_str(cfg.get("sparkstreamer_audio_window"), default="time_trim") or "time_trim",
            av_window_cache=_as_str(cfg.get("sparkstreamer_av_window_cache"), default="auto").lower() or "auto",
            fast=_as_bool(cfg.get("sparkstreamer_fast"), default=False),
            fast_vae_graph=_as_bool(cfg.get("sparkstreamer_fast_vae_graph"), default=True),
            fast_vae_spread=_as_bool(cfg.get("sparkstreamer_fast_vae_spread"), default=True),
            fast_capture=_as_str(cfg.get("sparkstreamer_fast_capture"), default="warmup") or "warmup",
            fast_vae_devices=_as_devices(cfg.get("sparkstreamer_fast_vae_devices")),
            prefix_mlp_cache=_as_bool(cfg.get("sparkstreamer_prefix_mlp_cache"), default=False),
            segment_cache=_as_bool(cfg.get("sparkstreamer_segment_cache"), default=False),
            visible_buffer=_as_bool(cfg.get("sparkstreamer_visible_buffer"), default=False),
            fused_bs=_as_int(cfg.get("sparkstreamer_fused_bs"), default=8, name="sparkstreamer_fused_bs"),
            fused_warps=_as_int(cfg.get("sparkstreamer_fused_warps"), default=4, name="sparkstreamer_fused_warps"),
            prefix_probe=_as_bool(cfg.get("sparkstreamer_prefix_probe"), default=False),
            fuse_rope_prope=_as_bool(cfg.get("sparkstreamer_fuse_rope_prope"), default=False),
            warmup=_as_bool(cfg.get("sparkstreamer_warmup"), default=True),
            history_chunks=_as_int(
                cfg.get("sparkstreamer_history_chunks"),
                default=5,
                name="sparkstreamer_history_chunks",
            ),
            kv_offload=_as_str(cfg.get("sparkstreamer_kv_offload"), default="0").lower(),
            kv_gpu_chunks=_as_optional_int(
                cfg.get("sparkstreamer_kv_gpu_chunks"),
                name="sparkstreamer_kv_gpu_chunks",
            ),
            kv_pin=_as_bool(cfg.get("sparkstreamer_kv_pin"), default=False),
            allow_tp=_as_bool(cfg.get("sparkstreamer_allow_tp"), default=False),
            single_card=single_card,
            adaln_offload=_as_optional_bool(cfg.get("sparkstreamer_adaln_offload")),
            adaln_precompute=_as_bool(cfg.get("sparkstreamer_adaln_precompute"), default=True),
            offload_blocks=_as_int(
                cfg.get("sparkstreamer_offload_blocks"),
                default=0,
                name="sparkstreamer_offload_blocks",
            ),
            offload_mode=_as_str(cfg.get("sparkstreamer_offload_mode"), default="sync").lower() or "sync",
            offload_profile=_as_bool(cfg.get("sparkstreamer_offload_profile"), default=False),
            offload_min_free=_as_float(
                cfg.get("sparkstreamer_offload_min_free"),
                default=0.10,
                name="sparkstreamer_offload_min_free",
            ),
            mem_report=_as_bool(cfg.get("sparkstreamer_mem_report"), default=False),
            text_encoder_device=_as_optional_str(enc_dev_raw),
            encoder_layerwise=_as_bool(cfg.get("sparkstreamer_encoder_layerwise"), default=False),
            encoder_layerwise_pin=_as_bool(cfg.get("sparkstreamer_encoder_layerwise_pin"), default=True),
            encoder_resident=_as_optional_bool(cfg.get("sparkstreamer_encoder_resident")),
            video_vae_device=_as_optional_str(cfg.get("sparkstreamer_video_vae_device")),
            video_vae_dtype=_as_str(cfg.get("sparkstreamer_video_vae_dtype"), default="float32") or "float32",
            vae_layerwise=_as_bool(cfg.get("sparkstreamer_vae_layerwise"), default=False),
            vae_tiling=_as_bool(cfg.get("sparkstreamer_vae_tiling"), default=False),
            vae_tiles=_as_bool(cfg.get("sparkstreamer_vae_tiles"), default=False),
            vae_tiles_pipeline=_as_bool(cfg.get("sparkstreamer_vae_tiles_pipeline"), default=False),
            vae_tiles_async=_as_bool(cfg.get("sparkstreamer_vae_tiles_async"), default=True),
            vae_tiles_pending=_as_int(
                cfg.get("sparkstreamer_vae_tiles_pending"),
                default=2,
                name="sparkstreamer_vae_tiles_pending",
            ),
            vae_two_phase=_as_bool(cfg.get("sparkstreamer_vae_two_phase"), default=False),
            vae_narrow_half=_as_bool(cfg.get("sparkstreamer_vae_narrow_half"), default=True),
            decode_async=_as_bool(cfg.get("sparkstreamer_decode_async"), default=False),
            anchor_on_gpu=_as_bool(cfg.get("sparkstreamer_anchor_on_gpu"), default=False),
        )

        if single_card:
            updates: dict[str, Any] = dict(_SINGLE_CARD_DEFAULTS)
            forced_fast = resolved.fast
            updates["fast"] = False
            if cfg.get("sparkstreamer_kv_offload") in (None, ""):
                updates["kv_offload"] = "auto"
            resolved = replace(resolved, **updates)
            logger.info(
                "[single-card] fast path off; DiT blocks streamed=%s mode=%s "
                "adaln=host vae=layerwise encoder=layerwise kv=%s%s",
                resolved.offload_blocks,
                resolved.offload_mode,
                resolved.kv_offload,
                " (sparkstreamer_fast was set, ignored)" if forced_fast else "",
            )

        return resolved

    def to_model_config_overrides(self) -> dict[str, Any]:
        """Return normalized ``model_config`` overrides for downstream components."""
        overrides: dict[str, Any] = {
            "sparkstreamer_allow_tp": self.allow_tp,
            "sparkstreamer_offload_blocks": self.offload_blocks,
            "sparkstreamer_offload_mode": self.offload_mode,
            "sparkstreamer_offload_profile": self.offload_profile,
            "sparkstreamer_offload_min_free": self.offload_min_free,
            "sparkstreamer_vae_layerwise": self.vae_layerwise,
        }
        if self.rola_enabled or self.rola_enabled_explicit:
            overrides["sparkstreamer_rola_enabled"] = self.rola_enabled
        if self.rola_enabled:
            overrides.update(
                {
                    "sparkstreamer_rola_rank": self.rola_rank,
                    "sparkstreamer_rola_topk_ratio": self.rola_topk_ratio,
                    "sparkstreamer_rola_block_size": self.rola_block_size,
                    "sparkstreamer_rola_provider": self.rola_provider,
                    "sparkstreamer_rola_fallback": self.rola_fallback,
                    "sparkstreamer_rola_force_current_block": self.rola_force_current_block,
                    "sparkstreamer_rola_dense_chunks": self.rola_dense_chunks,
                }
            )
        return overrides


def configure_single_card(model_config: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Compute the single-card serving plan without mutating process environment."""
    cfg = model_config or {}
    if not _as_bool(cfg.get("sparkstreamer_single_card"), default=False):
        return {"enabled": False, "applied": {}}
    forced = _as_bool(cfg.get("sparkstreamer_fast"), default=False)
    resolved = SparkStreamerConfig.from_model_config(cfg)
    applied: dict[str, dict[str, Any]] = {}
    for field_name, target_value in _SINGLE_CARD_DEFAULTS.items():
        key = f"sparkstreamer_{field_name}"
        previous = cfg.get(key)
        if previous != target_value:
            applied[key] = {"from": previous, "to": target_value}
    if cfg.get("sparkstreamer_kv_offload") in (None, ""):
        applied["sparkstreamer_kv_offload"] = {"from": None, "to": "auto"}
    return {
        "enabled": True,
        "applied": applied,
        "fast_forced_off": forced,
        "blocks": resolved.offload_blocks,
        "stream_mode": resolved.offload_mode,
    }


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    """Propagate ``SparkStreamerConfig`` knobs to submodules without env vars."""
    from . import attention, cache, quantization, rola
    from .ops import block_sparse, rope_prope

    attention.apply_runtime_config(cfg)
    cache.apply_runtime_config(cfg)
    rola.apply_runtime_config(cfg)
    rope_prope.apply_runtime_config(cfg)
    block_sparse.apply_runtime_config(cfg)
    quantization.set_qat_gemm_backend(cfg.qat_gemm)
