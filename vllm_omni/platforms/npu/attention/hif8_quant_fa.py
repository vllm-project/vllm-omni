# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HiFloat8 Q/K/V attention through CANN's ``quant_flash_attn`` (Ascend NPU only).

Vendor binding for the opt-in ``HIF8_ATTN`` diffusion backend. ``torch_npu``
and ``cann_ops_transformer`` are imported inside functions, so importing this
module on a non-NPU host has no side effects.

Numerics, measured on MiniMax-H3's DiT shape (BSND, MHA, head_dim 128,
non-causal) against a bf16 reference:

* Q, K and V are encoded per tensor as HiFloat8 with ``scale = amax / 15``.
  The dequantization scale is passed to the operator, which multiplies the
  decoded codes by it, so the original magnitude is recovered inside the
  kernel.
* The attention probability matrix is FP8 E4M3 inside the kernel. It is not
  HiFloat8, so this is not an all-HiFloat8 attention.
* Cosine similarity to bf16 is about 0.9985 (2026-12-04).

The first call in a process resolves the aclnn operator with a clean
``ASCEND_CUSTOM_OPP_PATH``: vllm-omni and MindIE-SD prepend their vendor OPP
directories to that variable before spawning workers, and the operator lookup
segfaults while scanning them.

That call also has to happen before MindIE-SD's vendor op library is loaded.
``aclnnQuantFlashAttnMetadataGetWorkspaceSize`` exists both in CANN and in
MindIE-SD's vendor library (``mindiesd/ops/vendors/aie_ascendc``), with
different ABIs, and the extension binds to whichever library is loaded first.
In a serve worker MindIE-SD is imported while the model is loaded, before any
attention backend code runs, so the first call has to come from process start:
deployments call :func:`warm_up` from a ``sitecustomize`` that runs in spawned
workers. The backend constructor calls it as well, which covers processes that
have not imported MindIE-SD, and both places raise a clear error instead of
segfaulting once MindIE-SD is in the process.
"""

from __future__ import annotations

import os
import sys
import threading

import torch
from vllm.logger import init_logger

logger = init_logger(__name__)

ANCHOR = 15.0
HIF8_DTYPE = 290
SUPPORTED_SOC_PREFIXES = ("Ascend950PR", "Ascend950DT")

_OPP_PATH_ENV = "ASCEND_CUSTOM_OPP_PATH"
_warm_lock = threading.Lock()
_warmed = False
_fused_encode_ok = True
_quant_fa = None
_quant_fa_metadata = None


def is_available() -> bool:
    """Whether the operator package can be imported in this runtime."""
    try:
        _load_operator()
    except Exception as exc:
        logger.warning("HiFloat8 attention is unavailable: %r", exc)
        return False
    return True


def check_device_supported() -> str:
    """Return the current device name after checking that it can run HiFloat8 per-tensor quantization.

    ``npu_dynamic_quant`` supports HiFloat8 with ``quant_mode="pertensor"`` on Ascend 950PR/950DT
    (Atlas A5) only, so another NPU device is rejected while the model is being built instead of
    failing when the first attention call is dispatched.
    """
    import torch_npu

    name = str(torch_npu.npu.get_device_name(torch_npu.npu.current_device()))
    if not name.startswith(SUPPORTED_SOC_PREFIXES):
        raise RuntimeError(f"HIF8_ATTN needs an Ascend 950PR/950DT device (Atlas A5); this device reports {name!r}.")
    return name


def mindiesd_vendor_lib_loaded(maps_path: str = "/proc/self/maps") -> bool:
    """Whether MindIE-SD's vendor op library is mapped into this process.

    MindIE-SD ships its own ``libcust_opapi.so`` under ``ops/vendors/aie_ascendc``
    that exports the quant_flash_attn aclnn entry points with a different ABI.
    """
    try:
        with open(maps_path, encoding="utf-8", errors="ignore") as maps:
            return any("libcust_opapi.so" in line and ("mindiesd" in line or "aie_ascendc" in line) for line in maps)
    except OSError:
        return False


def check_can_warm() -> None:
    """Raise if warming the operator now would bind to MindIE-SD's implementation."""
    if not _warmed and ("mindiesd" in sys.modules or mindiesd_vendor_lib_loaded()):
        raise RuntimeError(
            "HIF8_ATTN: MindIE-SD is already loaded in this process, and its vendor op library exports "
            "aclnnQuantFlashAttnMetadataGetWorkspaceSize with an incompatible ABI. quant_flash_attn must be "
            "warmed once per worker process before MindIE-SD loads, otherwise the first attention call "
            "segfaults. Deployments do this from a sitecustomize that calls "
            "vllm_omni.platforms.npu.attention.hif8_quant_fa.warm_up() in spawned workers."
        )


def _load_operator():
    """Import ``quant_flash_attn`` and its metadata builder (cached)."""
    global _quant_fa, _quant_fa_metadata
    if _quant_fa is None:
        from cann_ops_transformer.ops.attention import quant_flash_attn as qfa

        _quant_fa = qfa.quant_flash_attn
        _quant_fa_metadata = qfa.quant_flash_attn_metadata
    return _quant_fa, _quant_fa_metadata


def _encode_per_tensor(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode ``x`` as HiFloat8 with one scale for the whole tensor.

    Returns ``(codes, descale)``: ``codes`` is a uint8 tensor holding the
    HiFloat8 codes of ``x / descale`` and ``descale`` is a one-element fp32
    tensor equal to ``amax(x) / ANCHOR``.
    """
    global _fused_encode_ok
    if _fused_encode_ok and x.dim() >= 2:
        try:
            import torch_npu

            codes, scale = torch_npu.npu_dynamic_quant(
                x,
                smooth_scales=None,
                group_index=None,
                dst_type=HIF8_DTYPE,
                quant_mode="pertensor",
                dst_type_max=ANCHOR,
            )
            return codes.view(torch.uint8).contiguous(), scale.view(1).contiguous()
        except Exception as exc:
            _fused_encode_ok = False
            logger.warning("HiFloat8 encode: npu_dynamic_quant failed (%r); using the reference encoder", exc)

    import torch_npu
    from torch_npu._C import _cd

    amax = x.float().abs().amax()
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax, torch.ones_like(amax))
    scale = (amax / ANCHOR).float()
    codes = _cd.cast_to_fp8(x.float() / scale, _cd.DType.hifloat8)
    return codes.view(torch.uint8).contiguous(), scale.view(1).contiguous()


def _forward(query: torch.Tensor, key: torch.Tensor, value: torch.Tensor, softmax_scale: float) -> torch.Tensor:
    batch, seq_q, heads_q, head_dim = query.shape
    heads_kv = key.shape[2]
    seq_kv = key.shape[1]

    q_codes, q_scale = _encode_per_tensor(query)
    k_codes, k_scale = _encode_per_tensor(key)
    v_codes, v_scale = _encode_per_tensor(value)

    quant_fa, build_metadata = _load_operator()
    mask_mode = quant_fa.MaskMode.NO_MASK
    device = query.device
    seqused_q = torch.full((batch,), seq_q, dtype=torch.int32, device=device)
    seqused_kv = torch.full((batch,), seq_kv, dtype=torch.int32, device=device)
    metadata = build_metadata(
        num_heads_q=heads_q,
        num_heads_kv=heads_kv,
        head_dim=head_dim,
        quant_mode=0,
        batch_size=batch,
        max_seqlen_q=seq_q,
        max_seqlen_kv=seq_kv,
        mask_mode=mask_mode,
        layout_q="BSND",
        layout_q_descale="BSND",
        layout_kv="BSND",
        layout_out="BSND",
    )
    out, _lse = quant_fa(
        q_codes,
        k_codes,
        v_codes,
        q_scale,
        k_scale,
        v_scale,
        quant_mode=0,
        metadata=metadata,
        seqused_q=seqused_q,
        seqused_kv=seqused_kv,
        attn_mask=None,
        softmax_scale=softmax_scale,
        mask_mode=mask_mode,
        layout_q="BSND",
        layout_q_descale="BSND",
        layout_kv="BSND",
        layout_out="BSND",
    )
    return out.to(torch.bfloat16).contiguous()


def warm_up() -> None:
    """Bind the operator with one tiny attention call on the current device.

    Call this once per process, before MindIE-SD loads. Once the extension has
    bound the aclnn symbols against the default CANN libraries, loading
    MindIE-SD's vendor library later no longer matters. A second call is a
    no-op. The device is left initialized.
    """
    if _warmed:
        return
    check_can_warm()

    import torch_npu  # noqa: F401

    q = torch.zeros(1, 8, 1, 128, dtype=torch.bfloat16, device="npu")
    quant_fa_forward(q, q, q, softmax_scale=128**-0.5)
    torch.npu.synchronize()


def quant_fa_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    softmax_scale: float,
) -> torch.Tensor:
    """HiFloat8-QKV attention over BSND bf16 inputs; returns BSND bf16.

    ``softmax_scale`` reaches the operator unchanged. The first call in a
    process runs with ``ASCEND_CUSTOM_OPP_PATH`` unset so the operator
    resolves without scanning vendor OPP directories; the variable is
    restored afterwards and later calls run normally.
    """
    global _warmed
    if _warmed:
        return _forward(query, key, value, softmax_scale)
    with _warm_lock:
        if _warmed:
            return _forward(query, key, value, softmax_scale)
        saved = os.environ.pop(_OPP_PATH_ENV, None)
        try:
            out = _forward(query, key, value, softmax_scale)
        finally:
            if saved is not None:
                os.environ[_OPP_PATH_ENV] = saved
        _warmed = True
        return out
