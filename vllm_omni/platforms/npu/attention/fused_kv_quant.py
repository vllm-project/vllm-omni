# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Isolated fused paged K/V gather + layout + block FP8 quantization prototype.

This path reproduces MindIE-SD's ``C8V16_TILING512`` block-FP8 protocol after
fusing the paged gather, layout conversion and ``npu_dynamic_block_quant``
steps. MindIE-SD does not yet expose a public pre-quantized Q/K/V + scale
attention entry point, so attention execution currently uses the installed
``fused_infer_attention_score_v2`` adapter directly. Keep this opt-in
(``quant.fp8_kv_prepare='fused_quant'``) for isolated validation until a stable
public MindIE-SD interface exists.
"""

from __future__ import annotations

import torch
from vllm.triton_utils import HAS_TRITON, tl, triton

from vllm_omni.platforms.npu.attention.head_major_kv_gather import _validate_kv_inputs

_E4M3_MAX = 448.0
_SUPPORTED_MODE = "C8V16_TILING512"
_SCALE_TABLES: dict[torch.device, torch.Tensor] = {}


def _scale_table(device: torch.device) -> torch.Tensor:
    """Exact float32 ``bf16(max_abs) / 448`` table indexed by BF16 bits.

    The CANN dynamic block quant division is correctly rounded, while Triton's
    vector division on Ascend can differ by one fp32 ulp. Since the reduction
    result is always a BF16-representable magnitude, a 64K-entry table gives
    bit-identical scales with one cached load per block.
    """
    table = _SCALE_TABLES.get(device)
    if table is None:
        bits = torch.arange(65536, dtype=torch.int32).to(torch.int16)
        values = bits.view(torch.bfloat16).float()
        table = (values / _E4M3_MAX).to(device=device, dtype=torch.float32).contiguous()
        _SCALE_TABLES[device] = table
    return table


_SPEC = {
    "q_block": 128,
    "q_col_block": 128,
    "k_block": 256,
    "k_col_block": 128,
    "v_block": 512,
    "v_col_block": 64,
    "query_quant_mode": 7,
    "key_quant_mode": 7,
    "value_quant_mode": 12,
    "inner_precise": 4,
}


def _resolve_mode_spec(fa_mode: str | None) -> dict[str, int]:
    if fa_mode != _SUPPORTED_MODE:
        raise ValueError(f"fused KV block quantization requires fp8_fa_mode={_SUPPORTED_MODE!r}, got {fa_mode!r}.")
    try:
        from mindiesd.layers.flash_attn import fused_infer_attention_score as mindie_fia
    except ImportError:
        mindie_fia = None
    if mindie_fia is not None:
        installed = getattr(mindie_fia, "_FP8_FA_MODE_SPEC", {}).get(_SUPPORTED_MODE)
        if installed is not None:
            expected = {
                "q_block": installed["q_block"],
                "q_col_block": 128,
                "k_block": installed["k_block"],
                "k_col_block": 128,
                "v_block": installed["v_block"],
                "v_col_block": installed["v_col_block"],
                "query_quant_mode": installed["query_quant_mode"],
                "key_quant_mode": installed["key_quant_mode"],
                "value_quant_mode": installed["value_quant_mode"],
                "inner_precise": installed.get("inner_precise") or 4,
            }
            if expected != _SPEC:
                raise RuntimeError(
                    "Installed MindIE-SD C8V16_TILING512 block spec no longer matches the fused kernel: "
                    f"expected {_SPEC}, got {expected}."
                )
    return _SPEC


@triton.jit
def _gather_block_quant_kernel(
    source_ptr,
    block_ids_ptr,
    out_ptr,
    scale_ptr,
    scale_table_ptr,
    length,
    page_size: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    row_block: tl.constexpr,
    col_block: tl.constexpr,
    tile_rows: tl.constexpr,
):
    """Gather one (head, row block, col block) and write FP8 + one float32 scale."""
    head = tl.program_id(0)
    row_block_idx = tl.program_id(1)
    col_block_idx = tl.program_id(2)
    col_blocks: tl.constexpr = dim // col_block
    row_blocks = (length + row_block - 1) // row_block
    col = col_block_idx * col_block + tl.arange(0, col_block)

    max_val = 0.0
    for tile_idx in tl.static_range(0, row_block // tile_rows):
        rows = row_block_idx * row_block + tile_idx * tile_rows + tl.arange(0, tile_rows)
        valid = rows < length
        page = tl.load(block_ids_ptr + rows // page_size, mask=valid, other=0).to(tl.int32)
        physical = page * page_size + rows % page_size
        src = ((physical[:, None] * heads + head) * dim) + col[None, :]
        values = tl.load(source_ptr + src, mask=valid[:, None], other=0.0).to(tl.float32)
        tile_max = tl.max(tl.max(tl.abs(values), axis=1), axis=0)
        max_val = tl.maximum(max_val, tile_max)

    scale = tl.load(scale_table_ptr + (max_val.to(tl.uint32, bitcast=True) >> 16))
    tl.store(scale_ptr + (head * row_blocks + row_block_idx) * col_blocks + col_block_idx, scale)

    for tile_idx in tl.static_range(0, row_block // tile_rows):
        rows = row_block_idx * row_block + tile_idx * tile_rows + tl.arange(0, tile_rows)
        valid = rows < length
        page = tl.load(block_ids_ptr + rows // page_size, mask=valid, other=0).to(tl.int32)
        physical = page * page_size + rows % page_size
        src = ((physical[:, None] * heads + head) * dim) + col[None, :]
        values = tl.load(source_ptr + src, mask=valid[:, None], other=0.0).to(tl.float32)
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        quantized = tl.where(scale > 0.0, values / safe_scale, 0.0).to(tl.float8e4nv)
        dst = ((head * length + rows) * dim)[:, None] + col[None, :]
        tl.store(out_ptr + dst, quantized, mask=valid[:, None])


@triton.jit
def _round_to_bf16_f32(values):
    """Round fp32 values to nearest-even BF16 and return exact fp32 values.

    MindIE-SD rotates K in BF16 (``torch.matmul(key, k_rot)``) and quantizes
    the rounded BF16 result. A plain ``to(tl.bfloat16).to(tl.float32)`` pair
    can be folded away by the compiler, so perform the rounding on the bits.
    """
    bits = values.to(tl.uint32, bitcast=True)
    lsb = (bits >> 16) & 1
    rounded = (bits + 0x7FFF + lsb) >> 16
    return (rounded << 16).to(tl.float32, bitcast=True)


@triton.jit
def _gather_rotate_block_quant_kernel(
    key_ptr,
    rotation_ptr,
    block_ids_ptr,
    out_ptr,
    scale_ptr,
    scale_table_ptr,
    length,
    page_size: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    row_block: tl.constexpr,
    tile_rows: tl.constexpr,
):
    """Gather K, apply the BF16 rotation, then block-quantize with one scale per row block."""
    head = tl.program_id(0)
    row_block_idx = tl.program_id(1)
    row_blocks = (length + row_block - 1) // row_block
    channels = tl.arange(0, dim)
    rotation = tl.load(rotation_ptr + channels[:, None] * dim + channels[None, :])

    max_val = 0.0
    for tile_idx in tl.static_range(0, row_block // tile_rows):
        rows = row_block_idx * row_block + tile_idx * tile_rows + tl.arange(0, tile_rows)
        valid = rows < length
        page = tl.load(block_ids_ptr + rows // page_size, mask=valid, other=0).to(tl.int32)
        physical = page * page_size + rows % page_size
        src = ((physical[:, None] * heads + head) * dim) + channels[None, :]
        keys = tl.load(key_ptr + src, mask=valid[:, None], other=0.0)
        rotated = _round_to_bf16_f32(tl.dot(keys, rotation))
        tile_max = tl.max(tl.max(tl.abs(rotated), axis=1), axis=0)
        max_val = tl.maximum(max_val, tile_max)

    scale = tl.load(scale_table_ptr + (max_val.to(tl.uint32, bitcast=True) >> 16))
    tl.store(scale_ptr + head * row_blocks + row_block_idx, scale)

    for tile_idx in tl.static_range(0, row_block // tile_rows):
        rows = row_block_idx * row_block + tile_idx * tile_rows + tl.arange(0, tile_rows)
        valid = rows < length
        page = tl.load(block_ids_ptr + rows // page_size, mask=valid, other=0).to(tl.int32)
        physical = page * page_size + rows % page_size
        src = ((physical[:, None] * heads + head) * dim) + channels[None, :]
        keys = tl.load(key_ptr + src, mask=valid[:, None], other=0.0)
        rotated = _round_to_bf16_f32(tl.dot(keys, rotation))
        safe_scale = tl.where(scale > 0.0, scale, 1.0)
        quantized = tl.where(scale > 0.0, rotated / safe_scale, 0.0).to(tl.float8e4nv)
        dst = ((head * length + rows) * dim)[:, None] + channels[None, :]
        tl.store(out_ptr + dst, quantized, mask=valid[:, None])


def _block_quant_public(
    input_bnsd: torch.Tensor, *, block_size: int, col_block_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """MindIE-compatible block quant for already dense BNSD tensors (Q path)."""
    if input_bnsd.ndim != 4 or input_bnsd.shape[0] != 1:
        raise ValueError(f"Dense block quant requires a singleton BNSD input, got {tuple(input_bnsd.shape)}.")
    import torch_npu

    quantized, scale = torch_npu.npu_dynamic_block_quant(
        input_bnsd.squeeze(0),
        dst_type=torch_npu.float8_e4m3fn,
        row_block_size=block_size,
        col_block_size=col_block_size,
    )
    return quantized.unsqueeze(0), scale.unsqueeze(0)


def fused_gather_block_quant(
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    length: int,
    rotation: torch.Tensor,
    *,
    fa_mode: str | None = _SUPPORTED_MODE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Read paged BF16 K/V once per pass and write FP8 payloads plus float32 scales."""
    spec = _resolve_mode_spec(fa_mode)
    page_size, heads, dim, length = _validate_kv_inputs(key_cache, value_cache, block_ids, length)
    if dim != 128:
        raise ValueError(f"Fused K/V block quantization requires head_dim=128, got {dim}.")
    if key_cache.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"Fused K/V block quantization requires NPU caches, got {key_cache.device}.")
    if rotation.shape != (dim, dim) or rotation.dtype != torch.bfloat16 or rotation.device != key_cache.device:
        raise ValueError(
            "Fused K/V block quantization requires a [128, 128] BF16 rotation on the cache device, "
            f"got {tuple(rotation.shape)} {rotation.dtype} {rotation.device}."
        )
    if not rotation.is_contiguous():
        raise ValueError("Fused K/V block quantization requires a contiguous rotation matrix.")
    if not HAS_TRITON:
        raise RuntimeError("Fused K/V block quantization requires Triton.")
    if not block_ids.is_contiguous():
        block_ids = block_ids.contiguous()

    k_blocks = (length + spec["k_block"] - 1) // spec["k_block"]
    v_blocks = (length + spec["v_block"] - 1) // spec["v_block"]
    k_col_blocks = dim // spec["k_col_block"]
    v_col_blocks = dim // spec["v_col_block"]
    device = key_cache.device
    key_fp8 = torch.empty((1, heads, length, dim), dtype=torch.float8_e4m3fn, device=device)
    value_fp8 = torch.empty((1, heads, length, dim), dtype=torch.float8_e4m3fn, device=device)
    key_scale = torch.empty((1, heads, k_blocks, k_col_blocks), dtype=torch.float32, device=device)
    value_scale = torch.empty((1, heads, v_blocks, v_col_blocks), dtype=torch.float32, device=device)
    scale_table = _scale_table(device)
    tile_rows = 64

    _gather_rotate_block_quant_kernel[(heads, k_blocks)](
        key_cache,
        rotation,
        block_ids,
        key_fp8,
        key_scale,
        scale_table,
        length,
        page_size,
        heads,
        dim,
        spec["k_block"],
        tile_rows,
    )
    _gather_block_quant_kernel[(heads, v_blocks, v_col_blocks)](
        value_cache,
        block_ids,
        value_fp8,
        value_scale,
        scale_table,
        length,
        page_size,
        heads,
        dim,
        spec["v_block"],
        spec["v_col_block"],
        tile_rows,
    )
    return key_fp8, key_scale, value_fp8, value_scale


def _prequantized_fp8_fia(
    query_fp8: torch.Tensor,
    key_fp8: torch.Tensor,
    value_fp8: torch.Tensor,
    query_scale: torch.Tensor,
    key_scale: torch.Tensor,
    value_scale: torch.Tensor,
    *,
    scale: float,
    out_dtype: torch.dtype,
    fa_mode: str | None = _SUPPORTED_MODE,
) -> torch.Tensor:
    spec = _resolve_mode_spec(fa_mode)
    try:
        from mindiesd.layers.flash_attn.fused_infer_attention_score import fused_infer_attention_score_v2
    except ImportError as exc:
        raise ImportError(
            "Fused gather+layout+block-quant FP8 requires MindIE-SD's fused_infer_attention_score_v2 "
            "pre-quantized FA adapter. Install a compatible MindIE-SD build or disable quant.fp8_kv_prepare."
        ) from exc
    if not callable(fused_infer_attention_score_v2):
        raise ImportError("MindIE-SD requires callable fused_infer_attention_score_v2 for pre-quantized FP8.")
    heads = query_fp8.shape[1]
    output = fused_infer_attention_score_v2(
        query_fp8,
        key_fp8,
        value_fp8,
        input_layout="BNSD",
        num_query_heads=heads,
        num_key_value_heads=key_fp8.shape[1],
        softmax_scale=float(scale),
        pre_tokens=2147483647,
        next_tokens=2147483647,
        query_quant_mode=spec["query_quant_mode"],
        key_quant_mode=spec["key_quant_mode"],
        value_quant_mode=spec["value_quant_mode"],
        dequant_scale_query=query_scale,
        dequant_scale_key=key_scale,
        dequant_scale_value=value_scale,
        inner_precise=spec["inner_precise"],
        out_dtype=out_dtype,
    )[0]
    if output.shape != query_fp8.shape or output.dtype != out_dtype:
        raise RuntimeError(
            "MindIE-SD pre-quantized FP8 FIA output contract mismatch: "
            f"expected {tuple(query_fp8.shape)} {out_dtype}, got {tuple(output.shape)} {output.dtype}."
        )
    return output


def run_fused_fp8_kv_attention(
    query_flat: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    block_ids: torch.Tensor,
    kv_len: int,
    *,
    scale: float,
    fa_mode: str | None = _SUPPORTED_MODE,
) -> torch.Tensor:
    """Run C8V16 FP8 paged attention with fused K/V gather+layout+block quantization."""
    spec = _resolve_mode_spec(fa_mode)
    if query_flat.ndim != 3 or query_flat.dtype != torch.bfloat16 or query_flat.shape[-1] != 128:
        raise ValueError(
            "Fused K/V block quantization requires rank-three BF16 query with head_dim=128, "
            f"got {tuple(query_flat.shape)} {query_flat.dtype}."
        )
    if query_flat.device.type not in ("npu", "privateuseone"):
        raise ValueError(f"Fused K/V block quantization requires an NPU query, got {query_flat.device}.")
    if key_cache.shape[2:] != query_flat.shape[1:]:
        raise ValueError(
            "Q/K/V head shapes must match, got "
            f"{tuple(query_flat.shape[1:])}, {tuple(key_cache.shape[2:])}, {tuple(value_cache.shape[2:])}."
        )
    from vllm_omni.platforms.npu.quant.kv_quant_npu import get_quant_attention_rotation

    rotation = get_quant_attention_rotation(query_flat.device, query_flat.dtype, query_flat.shape[-1])
    key_fp8, key_scale, value_fp8, value_scale = fused_gather_block_quant(
        key_cache, value_cache, block_ids, kv_len, rotation, fa_mode=fa_mode
    )
    query_bnsd = query_flat.permute(1, 0, 2).unsqueeze(0).contiguous()
    query_rotated = torch.matmul(query_bnsd, rotation)
    query_fp8, query_scale = _block_quant_public(
        query_rotated, block_size=spec["q_block"], col_block_size=spec["q_col_block"]
    )
    output = _prequantized_fp8_fia(
        query_fp8,
        key_fp8,
        value_fp8,
        query_scale,
        key_scale,
        value_scale,
        scale=scale,
        out_dtype=query_flat.dtype,
        fa_mode=fa_mode,
    )
    return output[0].permute(1, 0, 2).contiguous()
