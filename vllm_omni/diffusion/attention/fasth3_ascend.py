# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import inspect
import os


def require_mindie_vsa_attention(*, validate_signature: bool = False):
    try:
        from mindiesd import vsa_attention

        if not callable(vsa_attention):
            raise TypeError("vsa_attention is not callable")
        if validate_signature:
            inspect.signature(vsa_attention).bind(
                None,
                None,
                None,
                prefix_segments=None,
                video_regions=None,
                tile_shape=None,
                mode=None,
                precision=None,
                bsa_backend=None,
                scale=None,
                sparsity=None,
                reference_keep_rate=None,
                gate_compress=None,
            )
    except (ImportError, TypeError, ValueError) as exc:
        raise ImportError(
            "FastH3 Ascend requires the MindIE SD vsa_attention API from "
            "revision 884ea0403ca3ca23d7341f4ec07ac9aa7c67ca69 or a compatible revision"
        ) from exc
    return vsa_attention


def resolve_fasth3_ascend_attention() -> tuple[str | None, float | None]:
    mode = os.environ.get("VLLM_OMNI_FASTH3_ASCEND_EXPERIMENT")
    raw_sparsity = os.environ.get("VLLM_OMNI_FASTH3_ASCEND_SPARSITY")
    if mode not in (None, "vsa", "bsa", "dense"):
        raise ValueError(f"Unknown FastH3 Ascend mode: {mode}")
    if raw_sparsity is None:
        if mode == "bsa":
            raise ValueError("BSA requires VLLM_OMNI_FASTH3_ASCEND_SPARSITY")
        return mode, None
    if mode in (None, "dense"):
        raise ValueError("VLLM_OMNI_FASTH3_ASCEND_SPARSITY requires vsa or bsa mode")
    try:
        sparsity = float(raw_sparsity)
    except ValueError as exc:
        raise ValueError("VLLM_OMNI_FASTH3_ASCEND_SPARSITY must be in [0, 1)") from exc
    if not 0 <= sparsity < 1:
        raise ValueError("VLLM_OMNI_FASTH3_ASCEND_SPARSITY must be in [0, 1)")
    return mode, sparsity
