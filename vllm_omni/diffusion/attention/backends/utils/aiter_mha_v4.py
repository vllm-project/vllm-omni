# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Calls into AITER's ``mha_v4`` for each AITER_MHA_V4 operand format.

``_RECIPES`` maps each format to its Q/K format, its V format and whether Q/K use E8M0 block
scales. ``"fp8"`` there is the GPU's native FP8 format: OCP on gfx950, FNUZ on gfx942.

The AITER import is optional: on a machine without ``aiter.ops.mha_v4`` this module still
imports, and ``check_aiter_mha_v4_available`` reports the import error.
"""

import functools
import inspect
from collections.abc import Callable

import torch

try:
    from aiter.ops.mha_v4 import (
        AttentionFormat as _AiterAttentionFormat,
    )
    from aiter.ops.mha_v4 import (
        AttentionScaleMode as _AiterAttentionScaleMode,
    )
    from aiter.ops.mha_v4 import (
        mha_v4 as _aiter_mha_v4,
    )
    from aiter.ops.mha_v4 import (
        native_fp8_format as _aiter_native_fp8_format,
    )

    _MHA_V4_IMPORT_ERROR: ImportError | None = None
except ImportError as exc:
    _AiterAttentionFormat = None
    _AiterAttentionScaleMode = None
    _aiter_mha_v4 = None
    _aiter_native_fp8_format = None
    _MHA_V4_IMPORT_ERROR = exc

_MHA_V4_REQUIRED_KWARGS = ("softmax_scale", "q_scale_mode", "k_scale_mode", "v_scale_mode")

_RECIPES: dict[str, tuple[str, str, bool]] = {
    "bf16": ("BF16", "BF16", False),
    "fp8": ("fp8", "fp8", False),
    "i8fp8": ("INT8", "fp8", False),
    "mxfp8": ("fp8", "fp8", True),
    "mxfp6": ("MXFP6", "fp8", False),
    "mxfp4": ("MXFP4", "MXFP4", False),
    "f8f6": ("fp8", "MXFP6", False),
    "f6f4": ("MXFP6", "MXFP4", False),
}


def mha_v4_accepts(name: str) -> bool:
    """Return whether the installed ``mha_v4`` takes the keyword argument ``name``."""
    return _aiter_mha_v4 is not None and name in inspect.signature(_aiter_mha_v4).parameters


def check_aiter_mha_v4_available() -> None:
    """Raise ``RuntimeError`` if the installed AITER lacks the ``mha_v4`` API used in this module."""
    if _MHA_V4_IMPORT_ERROR is not None:
        raise RuntimeError(
            "AITER_MHA_V4 requires an AITER build providing aiter.ops.mha_v4 "
            f"(AttentionFormat, AttentionScaleMode, mha_v4, native_fp8_format): {_MHA_V4_IMPORT_ERROR}. "
            "Please install or upgrade aiter."
        ) from _MHA_V4_IMPORT_ERROR
    missing = [name for name in _MHA_V4_REQUIRED_KWARGS if not mha_v4_accepts(name)]
    if missing:
        raise RuntimeError(
            f"AITER_MHA_V4 requires a newer AITER: mha_v4 does not accept {missing}. Please upgrade aiter."
        )


def _aiter_format(name: str):
    return _aiter_native_fp8_format() if name == "fp8" else getattr(_AiterAttentionFormat, name)


def _mha_v4(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    format_name: str,
    softmax_scale: float | None = None,
    kv_splits: str | None = None,
    seqlens_k: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run AITER ``mha_v4`` on ``[B, S, H, D]`` tensors in the operand formats of ``format_name``.

    ``kv_splits`` and ``seqlens_k`` are passed only when set; the caller checks that the
    installed ``mha_v4`` accepts them.
    """
    qk_name, v_name, block_scaled = _RECIPES[format_name]
    qk_format = _aiter_format(qk_name)
    kwargs: dict = {}
    if block_scaled:
        kwargs["q_scale_mode"] = _AiterAttentionScaleMode.E8M0_PER_1X32
        kwargs["k_scale_mode"] = _AiterAttentionScaleMode.E8M0_PER_1X32
        kwargs["v_scale_mode"] = _AiterAttentionScaleMode.F32_PER_TENSOR
    if kv_splits is not None:
        kwargs["kv_splits"] = kv_splits
    if seqlens_k is not None:
        kwargs["seqlens_k"] = seqlens_k
    return _aiter_mha_v4(
        query.contiguous(),
        key.contiguous(),
        value.contiguous(),
        qk_format,
        qk_format,
        _aiter_format(v_name),
        softmax_scale=softmax_scale,
        **kwargs,
    )


def get_forward_fn(format_name: str) -> Callable[..., torch.Tensor]:
    """Return the ``mha_v4`` call for ``format_name`` (one of the keys of ``_RECIPES``)."""
    return functools.partial(_mha_v4, format_name=format_name.lower())
