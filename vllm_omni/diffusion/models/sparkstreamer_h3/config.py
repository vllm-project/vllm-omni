# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2026 Alibaba Group Holding Limited.

"""Typed ``model_config`` settings for SparkStreamer-H3 serving.

All SparkStreamer serving knobs live under ``model_config`` with the
``sparkstreamer_*`` prefix so no model-specific environment variables are required.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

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


def reject_removed_switches(model_config: Mapping[str, Any] | None) -> None:
    """Reject removed post-training quantization switches."""
    if not model_config:
        return
    value = model_config.get("sparkstreamer_ptq")
    if value not in (None, "", "0", 0, False):
        raise ValueError(
            f"sparkstreamer_ptq={value!r} was removed with post-training quantization: "
            "use a packed merged checkpoint with --quantization sparkstreamer_qat."
        )


@dataclass(frozen=True)
class SparkStreamerConfig:
    """Resolved SparkStreamer-H3 runtime configuration parsed from ``model_config``."""

    checkpoint_path: str | None = None
    merged_transformer: str | None = None
    checkpoint_weights: str = "live"
    stage: str = ""
    sgf_plus_writer: str | None = None
    sgf_plus_split_rola: bool = False

    qat_gemm: str = "auto"

    rola_enabled: bool = False
    rola_enabled_explicit: bool = False
    rola_checkpoint_path: str | None = None
    rola_rank: int = 128
    rola_topk_ratio: float = 0.1
    rola_block_size: int = 64
    rola_provider: str = "triton"
    rola_fallback: str = "error"
    rola_force_current_block: bool = True
    rola_dense_chunks: int = 1
    rola_lowrank: bool = True
    bsa_stages: int | None = None
    bsa_warps: int | None = None

    audio_layout: str = ""
    audio_lag: int = 0
    audio_window: str = "time_trim"

    history_chunks: int = 5
    allow_tp: bool = False
    adaln_offload: bool = False

    text_encoder_device: str | None = None
    encoder_resident: bool | None = None
    video_vae_device: str | None = None
    video_vae_dtype: str = "float32"
    vae_tiling: bool = False

    @classmethod
    def from_model_config(cls, model_config: Mapping[str, Any] | None) -> SparkStreamerConfig:
        """Build a validated ``SparkStreamerConfig`` from ``od_config.model_config``."""
        cfg = model_config or {}
        reject_removed_switches(cfg)

        topk_raw = cfg.get("sparkstreamer_rola_topk_ratio", cfg.get("sparkstreamer_rola_topk"))
        block_raw = cfg.get("sparkstreamer_rola_block_size", cfg.get("sparkstreamer_rola_block"))
        enc_dev_raw = cfg.get("sparkstreamer_text_encoder_device", cfg.get("sparkstreamer_encoder_device"))

        return cls(
            checkpoint_path=_as_optional_str(cfg.get("sparkstreamer_checkpoint_path")),
            merged_transformer=_as_optional_str(cfg.get("sparkstreamer_merged_transformer")),
            checkpoint_weights=_as_str(cfg.get("sparkstreamer_checkpoint_weights"), default="live") or "live",
            stage=_as_str(cfg.get("sparkstreamer_stage"), default=""),
            sgf_plus_writer=_as_optional_str(cfg.get("sparkstreamer_sgf_plus_writer")),
            sgf_plus_split_rola=_as_bool(cfg.get("sparkstreamer_sgf_plus_split_rola"), default=False),
            qat_gemm=_as_str(cfg.get("sparkstreamer_qat_gemm"), default="auto").lower() or "auto",
            rola_enabled_explicit=cfg.get("sparkstreamer_rola_enabled") is not None,
            rola_enabled=_as_bool(cfg.get("sparkstreamer_rola_enabled"), default=False),
            rola_checkpoint_path=_as_optional_str(cfg.get("sparkstreamer_rola_checkpoint_path")),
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
            bsa_stages=_as_optional_int(cfg.get("sparkstreamer_bsa_stages"), name="sparkstreamer_bsa_stages"),
            bsa_warps=_as_optional_int(cfg.get("sparkstreamer_bsa_warps"), name="sparkstreamer_bsa_warps"),
            audio_layout=_as_str(cfg.get("sparkstreamer_audio_layout"), default=""),
            audio_lag=_as_int(cfg.get("sparkstreamer_audio_lag"), default=0, name="sparkstreamer_audio_lag"),
            audio_window=_as_str(cfg.get("sparkstreamer_audio_window"), default="time_trim") or "time_trim",
            history_chunks=_as_int(
                cfg.get("sparkstreamer_history_chunks"),
                default=5,
                name="sparkstreamer_history_chunks",
            ),
            allow_tp=_as_bool(cfg.get("sparkstreamer_allow_tp"), default=False),
            adaln_offload=_as_bool(cfg.get("sparkstreamer_adaln_offload"), default=False),
            text_encoder_device=_as_optional_str(enc_dev_raw),
            encoder_resident=_as_optional_bool(cfg.get("sparkstreamer_encoder_resident")),
            video_vae_device=_as_optional_str(cfg.get("sparkstreamer_video_vae_device")),
            video_vae_dtype=_as_str(cfg.get("sparkstreamer_video_vae_dtype"), default="float32") or "float32",
            vae_tiling=_as_bool(cfg.get("sparkstreamer_vae_tiling"), default=False),
        )

    def to_model_config_overrides(self) -> dict[str, Any]:
        """Return normalized ``model_config`` overrides for downstream components."""
        overrides: dict[str, Any] = {
            "sparkstreamer_allow_tp": self.allow_tp,
            "sparkstreamer_rola_provider": self.rola_provider,
        }
        if self.rola_enabled or self.rola_enabled_explicit:
            overrides["sparkstreamer_rola_enabled"] = self.rola_enabled
        if self.rola_checkpoint_path is not None:
            overrides["sparkstreamer_rola_checkpoint_path"] = self.rola_checkpoint_path
        if self.sgf_plus_split_rola:
            overrides["sparkstreamer_sgf_plus_split_rola"] = True
        if self.rola_enabled:
            overrides.update(
                {
                    "sparkstreamer_rola_rank": self.rola_rank,
                    "sparkstreamer_rola_topk_ratio": self.rola_topk_ratio,
                    "sparkstreamer_rola_block_size": self.rola_block_size,
                    "sparkstreamer_rola_fallback": self.rola_fallback,
                    "sparkstreamer_rola_force_current_block": self.rola_force_current_block,
                    "sparkstreamer_rola_dense_chunks": self.rola_dense_chunks,
                }
            )
        return overrides


def apply_runtime_config(cfg: SparkStreamerConfig) -> None:
    """Propagate ``SparkStreamerConfig`` knobs to submodules without env vars."""
    from . import quantization, rola, runtime
    from .ops import block_sparse

    runtime.apply_runtime_config(cfg)
    rola.apply_runtime_config(cfg)
    block_sparse.apply_runtime_config(cfg)
    quantization.set_qat_gemm_backend(cfg.qat_gemm)
