# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Checkpoint configuration, resolution, and loading for RightNowAI/duplex-v0.

Handles reading both published ``.safetensors`` + ``.json`` pairs and ``.pt``
checkpoints, validating required architecture fields, and resolving artifacts
from explicit local paths, a local model directory, or the pinned snapshot in
the local Hugging Face cache.

Primary symbols: :class:`AudioEncoderConfig`, :class:`TurnControllerConfig`,
:class:`ResolvedDuplexV0Artifacts`, :class:`DuplexV0ControllerUnavailableError`,
:func:`read_duplex_v0_checkpoint`, :func:`load_audio_encoder`,
:func:`load_turn_controller`, and :func:`resolve_duplex_v0_artifacts`.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch

from vllm_omni.model_executor.models.duplex_v0.streaming import (
    ENCODER_OUT_DIM,
    DuplexV0AudioEncoder,
    DuplexV0TurnController,
)

DUPLEX_V0_REPO_ID = "RightNowAI/duplex-v0"
DUPLEX_V0_REVISION = "f59071192f2deb8c18b2e696ff62d505359b8b14"
DEFAULT_ENCODER_WEIGHTS_RELPATH = "checkpoints/encoder.safetensors"
DEFAULT_ENCODER_CONFIG_RELPATH = "checkpoints/encoder.json"
DEFAULT_CONTROLLER_WEIGHTS_RELPATH = "checkpoints/controller.safetensors"
DEFAULT_CONTROLLER_CONFIG_RELPATH = "checkpoints/controller.json"


class DuplexV0ControllerUnavailableError(RuntimeError):
    """Raised when duplex-v0 encoder/controller artifacts cannot be resolved or loaded."""


@dataclass(frozen=True, slots=True)
class AudioEncoderConfig:
    """Architecture config for :class:`DuplexV0AudioEncoder`."""

    dim: int = 512
    layers: int = 12
    heads: int = 8
    window: int = 250
    out_dim: int = ENCODER_OUT_DIM

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> AudioEncoderConfig:
        """Validate and parse required encoder architecture fields from ``raw``."""
        cfg = _extract_cfg_dict(raw, "encoder")
        dim = _require_positive_int(cfg, "dim", kind="encoder")
        layers = _require_positive_int(cfg, "layers", kind="encoder")
        heads = _require_positive_int(cfg, "heads", kind="encoder")
        window = _require_positive_int(cfg, "window", kind="encoder")
        out_dim = _require_positive_int(cfg, "out_dim", kind="encoder")
        _validate_head_geometry(dim, heads, kind="encoder")
        return cls(dim=dim, layers=layers, heads=heads, window=window, out_dim=out_dim)


@dataclass(frozen=True, slots=True)
class TurnControllerConfig:
    """Architecture config for :class:`DuplexV0TurnController`."""

    feat_dim: int = ENCODER_OUT_DIM
    dim: int = 768
    layers: int = 12
    heads: int = 12
    window: int = 375

    @classmethod
    def from_mapping(cls, raw: Mapping[str, object]) -> TurnControllerConfig:
        """Validate and parse required controller architecture fields from ``raw``."""
        cfg = _extract_cfg_dict(raw, "controller")
        feat_dim = _require_positive_int(cfg, "feat_dim", kind="controller")
        dim = _require_positive_int(cfg, "dim", kind="controller")
        layers = _require_positive_int(cfg, "layers", kind="controller")
        heads = _require_positive_int(cfg, "heads", kind="controller")
        window = _require_positive_int(cfg, "window", kind="controller")
        _validate_head_geometry(dim, heads, kind="controller")
        return cls(feat_dim=feat_dim, dim=dim, layers=layers, heads=heads, window=window)


@dataclass(frozen=True, slots=True)
class ResolvedDuplexV0Artifacts:
    """Resolved local filesystem paths for encoder and turn controller checkpoints."""

    encoder_weights: Path
    encoder_config: Path | None
    controller_weights: Path
    controller_config: Path | None


def _extract_cfg_dict(raw: Mapping[str, object], kind: str) -> Mapping[str, object]:
    """Unwrap an optional outer ``'cfg'`` mapping and validate it is a mapping."""
    inner = raw.get("cfg", raw)
    if not isinstance(inner, Mapping):
        raise DuplexV0ControllerUnavailableError(
            f"Invalid duplex-v0 {kind} config: expected mapping under 'cfg', got {type(inner).__name__}"
        )
    return inner


def _require_positive_int(cfg: Mapping[str, object], key: str, *, kind: str) -> int:
    """Extract a required strictly positive integer field or raise :class:`DuplexV0ControllerUnavailableError`."""
    if key not in cfg:
        raise DuplexV0ControllerUnavailableError(f"Missing required duplex-v0 {kind} config field {key!r}")
    value = cfg[key]
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise DuplexV0ControllerUnavailableError(
            f"Invalid duplex-v0 {kind} config field {key!r}: expected positive int, got {value!r}"
        )
    return value


def _validate_head_geometry(dim: int, heads: int, *, kind: str) -> None:
    """Ensure ``dim`` divides evenly into ``heads`` with even RoPE ``head_dim``."""
    if dim % heads != 0 or (dim // heads) % 2 != 0:
        raise DuplexV0ControllerUnavailableError(
            f"Invalid duplex-v0 {kind} head geometry: dim ({dim}) must be divisible by heads ({heads}) "
            "with an even head_dim"
        )


def read_duplex_v0_checkpoint(
    weights_path: str | Path,
    *,
    config_path: str | Path | None = None,
) -> tuple[dict[str, object], dict[str, torch.Tensor]]:
    """Read ``(cfg, state_dict)`` from a ``.safetensors`` + ``.json`` pair or a ``.pt`` checkpoint.

    Raises :class:`DuplexV0ControllerUnavailableError` if the checkpoint or
    sidecar config is missing, malformed, or if an external ``config_path`` is
    supplied for a non-safetensors ``.pt`` checkpoint.
    """
    path = Path(weights_path).expanduser()
    if not path.is_file():
        raise DuplexV0ControllerUnavailableError(f"Duplex-v0 checkpoint file does not exist: {path}")

    if path.suffix == ".safetensors":
        cfg_file = Path(config_path).expanduser() if config_path is not None else path.with_suffix(".json")
        if not cfg_file.is_file():
            raise DuplexV0ControllerUnavailableError(
                f"Duplex-v0 safetensors checkpoint requires sidecar config JSON: {cfg_file}"
            )
        try:
            raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise DuplexV0ControllerUnavailableError(f"Failed to read duplex-v0 config JSON: {cfg_file}") from exc
        if not isinstance(raw_cfg, Mapping):
            raise DuplexV0ControllerUnavailableError(f"Expected JSON object in {cfg_file}")
        from safetensors.torch import load_file

        try:
            state_dict = load_file(str(path), device="cpu")
        except Exception as exc:
            raise DuplexV0ControllerUnavailableError(f"Failed to load duplex-v0 safetensors: {path}") from exc
        return dict(_extract_cfg_dict(raw_cfg, path.stem)), state_dict

    if config_path is not None:
        raise DuplexV0ControllerUnavailableError(
            f"External config_path ({config_path}) is not supported for non-safetensors checkpoint {path}; "
            ".pt checkpoints embed their config"
        )

    try:
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    except Exception as exc:
        raise DuplexV0ControllerUnavailableError(f"Failed to load duplex-v0 checkpoint: {path}") from exc
    if not isinstance(checkpoint, Mapping) or "cfg" not in checkpoint or "model" not in checkpoint:
        raise DuplexV0ControllerUnavailableError(
            f"Unsupported duplex-v0 checkpoint format in {path}: expected mapping with 'cfg' and 'model' keys"
        )
    cfg = checkpoint["cfg"]
    state = checkpoint["model"]
    if not isinstance(cfg, Mapping) or not isinstance(state, Mapping):
        raise DuplexV0ControllerUnavailableError(f"Invalid 'cfg' or 'model' entry in {path}")
    return dict(cfg), dict(state)


def load_audio_encoder(
    weights_path: str | Path,
    *,
    config_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> DuplexV0AudioEncoder:
    """Instantiate and load :class:`DuplexV0AudioEncoder` with ``strict=True`` in eval mode."""
    raw_cfg, state_dict = read_duplex_v0_checkpoint(weights_path, config_path=config_path)
    cfg = AudioEncoderConfig.from_mapping(raw_cfg)
    model = DuplexV0AudioEncoder(
        dim=cfg.dim,
        layers=cfg.layers,
        heads=cfg.heads,
        window=cfg.window,
        out_dim=cfg.out_dim,
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, KeyError, ValueError) as exc:
        raise DuplexV0ControllerUnavailableError(
            f"Incompatible duplex-v0 audio encoder weights in {weights_path}"
        ) from exc
    return model.to(torch.device(device)).eval()


def load_turn_controller(
    weights_path: str | Path,
    *,
    config_path: str | Path | None = None,
    device: torch.device | str = "cpu",
) -> DuplexV0TurnController:
    """Instantiate and load :class:`DuplexV0TurnController` with ``strict=True`` in eval mode."""
    raw_cfg, state_dict = read_duplex_v0_checkpoint(weights_path, config_path=config_path)
    cfg = TurnControllerConfig.from_mapping(raw_cfg)
    model = DuplexV0TurnController(
        feat_dim=cfg.feat_dim,
        dim=cfg.dim,
        layers=cfg.layers,
        heads=cfg.heads,
        window=cfg.window,
    )
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, KeyError, ValueError) as exc:
        raise DuplexV0ControllerUnavailableError(
            f"Incompatible duplex-v0 turn controller weights in {weights_path}"
        ) from exc
    return model.to(torch.device(device)).eval()


def _resolve_from_local_dir(root: Path) -> ResolvedDuplexV0Artifacts:
    """Resolve the fixed four checkpoint files under local directory ``root``.

    Does not call ``Path.resolve()`` so Hugging Face snapshot directories whose
    entries symlink to sibling ``../../blobs/<hash>`` files retain their
    ``.safetensors`` filename suffix. Raises
    :class:`DuplexV0ControllerUnavailableError` if any required file is absent.
    """
    enc_w = root / DEFAULT_ENCODER_WEIGHTS_RELPATH
    enc_c = root / DEFAULT_ENCODER_CONFIG_RELPATH
    ctl_w = root / DEFAULT_CONTROLLER_WEIGHTS_RELPATH
    ctl_c = root / DEFAULT_CONTROLLER_CONFIG_RELPATH
    for label, candidate in (
        ("encoder weights", enc_w),
        ("encoder config", enc_c),
        ("controller weights", ctl_w),
        ("controller config", ctl_c),
    ):
        if not candidate.is_file():
            raise DuplexV0ControllerUnavailableError(f"Missing duplex-v0 {label} in {root}: expected {candidate}")
    return ResolvedDuplexV0Artifacts(
        encoder_weights=enc_w,
        encoder_config=enc_c,
        controller_weights=ctl_w,
        controller_config=ctl_c,
    )


def _resolve_from_hf_cache() -> ResolvedDuplexV0Artifacts:
    """Resolve the four pinned checkpoint files from the local Hugging Face cache.

    Queries the exact four paths pinned by :data:`DUPLEX_V0_REVISION` directly
    via ``try_get_local_file`` without requiring a separate root ``config.json``.
    """
    from vllm.transformers_utils.repo_utils import try_get_local_file

    def _require_cached(relpath: str) -> Path:
        try:
            cached = try_get_local_file(
                model=DUPLEX_V0_REPO_ID,
                file_name=relpath,
                revision=DUPLEX_V0_REVISION,
            )
        except Exception as exc:
            raise DuplexV0ControllerUnavailableError(
                f"Failed to resolve {DUPLEX_V0_REPO_ID}/{relpath} at revision {DUPLEX_V0_REVISION} "
                "from the local Hugging Face cache"
            ) from exc
        if isinstance(cached, Path) and cached.is_file():
            return cached
        raise DuplexV0ControllerUnavailableError(
            f"duplex-v0 controller requires {DUPLEX_V0_REPO_ID}/{relpath} at revision "
            f"{DUPLEX_V0_REVISION} in the local Hugging Face cache, or explicit "
            "model_path / encoder_path + controller_path"
        )

    return ResolvedDuplexV0Artifacts(
        encoder_weights=_require_cached(DEFAULT_ENCODER_WEIGHTS_RELPATH),
        encoder_config=_require_cached(DEFAULT_ENCODER_CONFIG_RELPATH),
        controller_weights=_require_cached(DEFAULT_CONTROLLER_WEIGHTS_RELPATH),
        controller_config=_require_cached(DEFAULT_CONTROLLER_CONFIG_RELPATH),
    )


def validate_artifact_args(
    *,
    model_path: str | Path | None = None,
    encoder_path: str | Path | None = None,
    controller_path: str | Path | None = None,
    encoder_config_path: str | Path | None = None,
    controller_config_path: str | Path | None = None,
) -> None:
    """Validate explicit path combinations before artifact resolution; raises ``ValueError`` on conflicts."""
    if (encoder_path is None) != (controller_path is None):
        raise ValueError("encoder_path and controller_path must either both be set or both be omitted")
    if encoder_config_path is not None and encoder_path is None:
        raise ValueError("encoder_config_path requires encoder_path")
    if controller_config_path is not None and controller_path is None:
        raise ValueError("controller_config_path requires controller_path")
    if model_path is not None and encoder_path is not None:
        raise ValueError("model_path cannot be combined with explicit encoder_path / controller_path")


def resolve_duplex_v0_artifacts(
    *,
    model_path: str | Path | None = None,
    encoder_path: str | Path | None = None,
    controller_path: str | Path | None = None,
    encoder_config_path: str | Path | None = None,
    controller_config_path: str | Path | None = None,
) -> ResolvedDuplexV0Artifacts:
    """Resolve checkpoint files from explicit paths, a local directory, or the pinned HF cache.

    Explicit local paths never fall back to the Hugging Face cache. Raises
    ``ValueError`` on partial or conflicting path arguments and
    :class:`DuplexV0ControllerUnavailableError` when configured files or
    directories are missing or incompatible.
    """
    validate_artifact_args(
        model_path=model_path,
        encoder_path=encoder_path,
        controller_path=controller_path,
        encoder_config_path=encoder_config_path,
        controller_config_path=controller_config_path,
    )
    if encoder_path is not None and controller_path is not None:
        enc_w = Path(encoder_path).expanduser()
        ctl_w = Path(controller_path).expanduser()
        if not enc_w.is_file():
            raise DuplexV0ControllerUnavailableError(f"Configured encoder checkpoint does not exist: {enc_w}")
        if not ctl_w.is_file():
            raise DuplexV0ControllerUnavailableError(f"Configured controller checkpoint does not exist: {ctl_w}")
        if encoder_config_path is not None and enc_w.suffix != ".safetensors":
            raise DuplexV0ControllerUnavailableError(
                f"encoder_config_path is only supported for .safetensors checkpoints; got {enc_w}"
            )
        if controller_config_path is not None and ctl_w.suffix != ".safetensors":
            raise DuplexV0ControllerUnavailableError(
                f"controller_config_path is only supported for .safetensors checkpoints; got {ctl_w}"
            )
        enc_c = (
            Path(encoder_config_path).expanduser()
            if encoder_config_path is not None
            else (enc_w.with_suffix(".json") if enc_w.suffix == ".safetensors" else None)
        )
        ctl_c = (
            Path(controller_config_path).expanduser()
            if controller_config_path is not None
            else (ctl_w.with_suffix(".json") if ctl_w.suffix == ".safetensors" else None)
        )
        if enc_c is not None and not enc_c.is_file():
            label = "Configured encoder config" if encoder_config_path is not None else "Encoder sidecar config JSON"
            raise DuplexV0ControllerUnavailableError(f"{label} does not exist: {enc_c}")
        if ctl_c is not None and not ctl_c.is_file():
            label = (
                "Configured controller config"
                if controller_config_path is not None
                else "Controller sidecar config JSON"
            )
            raise DuplexV0ControllerUnavailableError(f"{label} does not exist: {ctl_c}")
        return ResolvedDuplexV0Artifacts(
            encoder_weights=enc_w,
            encoder_config=enc_c,
            controller_weights=ctl_w,
            controller_config=ctl_c,
        )

    if model_path is not None:
        local_dir = Path(model_path).expanduser()
        if not local_dir.exists():
            raise DuplexV0ControllerUnavailableError(f"Configured duplex-v0 model_path does not exist: {local_dir}")
        if not local_dir.is_dir():
            raise DuplexV0ControllerUnavailableError(f"Configured duplex-v0 model_path is not a directory: {local_dir}")
        return _resolve_from_local_dir(local_dir)

    return _resolve_from_hf_cache()
