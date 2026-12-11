# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import os


def resolve_fasth3_ascend_attention() -> tuple[str, float | None]:
    mode = os.environ.get("FASTH3_ASCEND_EXPERIMENT", "dense")
    raw_sparsity = os.environ.get("FASTH3_ASCEND_SPARSITY")
    presets = {"vsa09": ("vsa", 0.9), "bsa08": ("bsa", 0.8), "bsa09": ("bsa", 0.9)}
    if mode in presets:
        if raw_sparsity is not None:
            raise ValueError("Use vsa or bsa with FASTH3_ASCEND_SPARSITY instead of a legacy preset")
        return presets[mode]
    if mode not in ("vsa", "bsa", "dense"):
        raise ValueError(f"Unknown FastH3 Ascend mode: {mode}")
    if raw_sparsity is None:
        if mode == "bsa":
            raise ValueError("BSA requires FASTH3_ASCEND_SPARSITY")
        return mode, None
    if mode == "dense":
        raise ValueError("FASTH3_ASCEND_SPARSITY requires vsa or bsa mode")
    try:
        sparsity = float(raw_sparsity)
    except ValueError as exc:
        raise ValueError("FASTH3_ASCEND_SPARSITY must be in [0, 1)") from exc
    if not 0 <= sparsity < 1:
        raise ValueError("FASTH3_ASCEND_SPARSITY must be in [0, 1)")
    return mode, sparsity
