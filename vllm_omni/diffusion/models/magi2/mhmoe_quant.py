# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""NPU-only helpers for loading/validating MAGI-2 MHMoE mixed quant weights.

The quantized checkpoint format was inspected on the real sample
``MAGI-2-preview-realquant`` (``conversion.json`` format
``magi2-pr1021-mixed-v1``).  Each MoE layer file
``pr1021_mixed/layer-XX.safetensors`` stores 14 ``uint8`` tensors:

* routed experts (3072 rows = 12 heads x 256 experts, flattened):
  ``w_gate_q [3072,1280,128]``, ``w_gate_s [3072,1280,8]`` (same for
  ``w_up``) and ``w_down_q [3072,256,640]``, ``w_down_s [3072,256,40]``;
* shared expert: ``w_sh_fc1_q [2560,3072]``, ``w_sh_fc1_s [2560,96]``,
  ``w_sh_fc2_q [3072,1280]``, ``w_sh_fc2_s [3072,40]``;
* modality experts: ``w_mod_fc1_q [3,2560,3072]``, ``w_mod_fc1_s [3,2560,96]``,
  ``w_mod_fc2_q [3,3072,1280]``, ``w_mod_fc2_s [3,3072,40]``.

The runtime stacks shared + 3 modality experts into the kernel's ``[4,...]``
operand and slices only this rank's routed rows.  This module owns the whole
MAGI-2 weight-quantization business logic (offline format checks and the
online BF16 -> MXFP4/MXFP8 quantizers); MindIE-SD only consumes the already
packed ``uint8`` weights + E8M0 scales.
"""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

QUANT_FORMAT = "magi2-pr1021-mixed-v1"
MX_GROUP_SIZE = 32

# IEEE-754 FP32 constants matching the Ascend 950 kernel bit-for-bit:
_INV_FP4_7_25_F32: float = struct.unpack("<f", struct.pack("<I", 0x3E0D3DCB))[0]
_INV_E4M3_MAX_F32: float = struct.unpack("<f", struct.pack("<I", 0x3B124925))[0]

_QUANT_BRANCH_CONTRACTS: dict[str, dict[str, Any]] = {
    "routed": {
        "algo": "w4a4_mxfp4",
        "weight_dtype": "e2m1",
        "scale_dtype": "e8m0",
        "group_size": MX_GROUP_SIZE,
        "clip": 7.25,
    },
    "shared": {
        "algo": "w8a8_mxfp8",
        "weight_dtype": "e4m3fn",
        "scale_dtype": "e8m0",
        "group_size": MX_GROUP_SIZE,
        "clip": None,
    },
    "modality": {
        "algo": "w8a8_mxfp8",
        "weight_dtype": "e4m3fn",
        "scale_dtype": "e8m0",
        "group_size": MX_GROUP_SIZE,
        "clip": None,
    },
}

# Buffer names installed as non-persistent buffers on each MoE module.
STATE_KEYS = (
    "w_gate_q",
    "w_gate_scale",
    "w_up_q",
    "w_up_scale",
    "w_down_q",
    "w_down_scale",
    "w_shared_fc1_q",
    "w_shared_fc1_scale",
    "w_shared_fc2_q",
    "w_shared_fc2_scale",
)

BUFFER_PREFIX = "_mhmoe_quant_"

# Expected per-layer shapes for the stacked [4, ...] shared/modality buffers.
SHARED_SHAPES: dict[str, tuple[int, ...]] = {
    "w_shared_fc1_q": (4, 2560, 3072),
    "w_shared_fc1_scale": (4, 2560, 96),
    "w_shared_fc2_q": (4, 3072, 1280),
    "w_shared_fc2_scale": (4, 3072, 40),
}

# BF16 parameter suffixes that are replaced by quantized buffers.  They are
# dropped before strict checkpoint loading in offline mode.
_DROPPED_BF16_SUFFIXES = (
    ".moe_mlp.W_gate",
    ".moe_mlp.W_up",
    ".moe_mlp.W_down",
    ".mlp.shared_expert_fc1.weight",
    ".mlp.shared_expert_fc2.weight",
    ".mlp.modality_specific_shared_expert_fc1.weight",
    ".mlp.modality_specific_shared_expert_fc2.weight",
)


def quant_buffer_name(key: str) -> str:
    """Return the module attribute/buffer name for a quant state key."""
    if key not in STATE_KEYS:
        raise KeyError(f"unknown MHMoE quant state key {key!r}")
    return BUFFER_PREFIX + key


def is_dropped_bf16_moe_weight(name: str) -> bool:
    """Return True if a Preview parameter name is replaced by quant weights."""
    return any(name.endswith(suffix) for suffix in _DROPPED_BF16_SUFFIXES)


def load_conversion_meta(quant_root: str | Path) -> dict[str, Any]:
    """Read and validate ``conversion.json`` from the offline quant sample."""
    root = Path(quant_root)
    meta_path = root / "conversion.json"
    if not meta_path.is_file():
        raise ValueError(f"quantized MAGI-2 checkpoint is missing {meta_path}")
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot parse {meta_path}: {exc}") from exc
    if not isinstance(meta, dict):
        raise ValueError(f"{meta_path} must contain a JSON object")
    fmt = meta.get("format")
    if fmt != QUANT_FORMAT:
        raise ValueError(f"unsupported quantized checkpoint format {fmt!r} in {meta_path}; expected {QUANT_FORMAT!r}")
    experts = meta.get("experts")
    if experts is not None and int(experts) != 12 * 256:
        raise ValueError(f"quantized checkpoint conversion.json experts={experts} does not match 3072")
    layers = meta.get("layers")
    if layers is not None and not isinstance(layers, list):
        raise ValueError("conversion.json layers must be a list of layer indices")
    return meta


def layer_quant_path(quant_root: str | Path, layer_id: int) -> Path:
    return Path(quant_root) / "pr1021_mixed" / f"layer-{int(layer_id):02d}.safetensors"


def load_layer_quant_state(
    quant_root: str | Path,
    layer_id: int,
    *,
    row_start: int,
    row_count: int,
    device: torch.device | str | None = None,
) -> dict[str, torch.Tensor]:
    """Load one layer's quantized weights, slicing only this rank's routed rows.

    ``row_start``/``row_count`` are global row offsets into the 3072-row
    flattened routed weight (e.g. G=4,P=2 grid -> 384 rows per rank).
    Returns a dict keyed by :data:`STATE_KEYS` (shared buffers already stacked
    to N=4).
    """
    try:
        from safetensors import safe_open
    except ImportError as exc:  # pragma: no cover
        raise ImportError("safetensors is required to load quantized MAGI-2 checkpoints") from exc

    if row_start < 0 or row_count <= 0 or row_start + row_count > 3072:
        raise ValueError(f"invalid routed row slice [{row_start}, {row_start + row_count}) for 3072 rows")
    path = layer_quant_path(quant_root, layer_id)
    if not path.is_file():
        raise ValueError(f"quantized MAGI-2 checkpoint is missing layer file {path}")
    dev = "cpu" if device is None else device
    state: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        required = {
            "w_gate_q",
            "w_gate_s",
            "w_up_q",
            "w_up_s",
            "w_down_q",
            "w_down_s",
            "w_sh_fc1_q",
            "w_sh_fc1_s",
            "w_sh_fc2_q",
            "w_sh_fc2_s",
            "w_mod_fc1_q",
            "w_mod_fc1_s",
            "w_mod_fc2_q",
            "w_mod_fc2_s",
        }
        missing = required - keys
        if missing:
            raise ValueError(f"{path} is missing quant keys {sorted(missing)}")
        extra = keys - required
        if extra:
            raise ValueError(f"{path} has unexpected quant keys {sorted(extra)}")

        def _routed(ckpt_key: str, expect_last: tuple[int, ...]) -> torch.Tensor:
            tensor = handle.get_slice(ckpt_key)[row_start : row_start + row_count]
            expected = (row_count, *expect_last)
            if tuple(tensor.shape) != expected:
                raise ValueError(f"{path}:{ckpt_key} sliced shape {tuple(tensor.shape)} != {expected}")
            if tensor.dtype != torch.uint8:
                raise ValueError(f"{path}:{ckpt_key} dtype must be uint8, got {tensor.dtype}")
            return tensor.contiguous()

        state["w_gate_q"] = _routed("w_gate_q", (1280, 128))
        state["w_gate_scale"] = _routed("w_gate_s", (1280, 8))
        state["w_up_q"] = _routed("w_up_q", (1280, 128))
        state["w_up_scale"] = _routed("w_up_s", (1280, 8))
        state["w_down_q"] = _routed("w_down_q", (256, 640))
        state["w_down_scale"] = _routed("w_down_s", (256, 40))

        def _full(ckpt_key: str, expected_shape: tuple[int, ...]) -> torch.Tensor:
            tensor = handle.get_slice(ckpt_key)[:]
            if tuple(tensor.shape) != expected_shape:
                raise ValueError(f"{path}:{ckpt_key} shape {tuple(tensor.shape)} != {expected_shape}")
            if tensor.dtype != torch.uint8:
                raise ValueError(f"{path}:{ckpt_key} dtype must be uint8, got {tensor.dtype}")
            return tensor

        sh1_q = _full("w_sh_fc1_q", (2560, 3072)).unsqueeze(0)
        sh1_s = _full("w_sh_fc1_s", (2560, 96)).unsqueeze(0)
        mod1_q = _full("w_mod_fc1_q", (3, 2560, 3072))
        mod1_s = _full("w_mod_fc1_s", (3, 2560, 96))
        sh2_q = _full("w_sh_fc2_q", (3072, 1280)).unsqueeze(0)
        sh2_s = _full("w_sh_fc2_s", (3072, 40)).unsqueeze(0)
        mod2_q = _full("w_mod_fc2_q", (3, 3072, 1280))
        mod2_s = _full("w_mod_fc2_s", (3, 3072, 40))
        state["w_shared_fc1_q"] = torch.cat((sh1_q, mod1_q), dim=0).contiguous()
        state["w_shared_fc1_scale"] = torch.cat((sh1_s, mod1_s), dim=0).contiguous()
        state["w_shared_fc2_q"] = torch.cat((sh2_q, mod2_q), dim=0).contiguous()
        state["w_shared_fc2_scale"] = torch.cat((sh2_s, mod2_s), dim=0).contiguous()

    expected_shapes: dict[str, tuple[int, ...]] = {
        "w_gate_q": (row_count, 1280, 128),
        "w_gate_scale": (row_count, 1280, 8),
        "w_up_q": (row_count, 1280, 128),
        "w_up_scale": (row_count, 1280, 8),
        "w_down_q": (row_count, 256, 640),
        "w_down_scale": (row_count, 256, 40),
        **SHARED_SHAPES,
    }
    for key in STATE_KEYS:
        tensor = state[key]
        if tuple(tensor.shape) != expected_shapes[key]:
            raise ValueError(f"quant state {key} shape mismatch: {tuple(tensor.shape)} != {expected_shapes[key]}")
        state[key] = tensor.to(device=dev)
    return state


def validate_mhmoe_quant_config(config: object) -> dict[str, Any]:
    """Validate the mixed-quant switch mapping built by the pipeline.

    MindIE-SD performs no weight quantization itself; the mapping describes the
    MAGI-2 mixed scheme omni implements: routed W4A4 MXFP4 (E2M1 + E8M0, group
    32, clip 7.25) and shared/modality W8A8 OCP MXFP8 (E4M3FN + E8M0, group 32).
    """
    if not isinstance(config, Mapping):
        raise TypeError(f"mhmoe quant config must be a mapping, got {type(config).__name__}")
    for branch, expected in _QUANT_BRANCH_CONTRACTS.items():
        if branch not in config:
            raise ValueError(f"mhmoe quant config is missing branch {branch!r}")
        spec = config[branch]
        if not isinstance(spec, Mapping):
            raise TypeError(f"mhmoe quant config branch {branch!r} must be a mapping, got {type(spec).__name__}")
        for key in ("algo", "weight_dtype", "scale_dtype", "group_size"):
            actual = spec.get(key)
            if actual != expected[key]:
                raise ValueError(
                    f"mhmoe quant config branch {branch!r} {key} must be {expected[key]!r}, got {actual!r}"
                )
        clip = spec.get("clip")
        if expected["clip"] is None:
            if clip is not None:
                raise ValueError(f"mhmoe quant config branch {branch!r} must not set clip, got {clip!r}")
        elif clip is None or float(clip) != float(expected["clip"]):
            raise ValueError(f"mhmoe quant config branch {branch!r} clip must be {expected['clip']!r}, got {clip!r}")
    return dict(config)


def _e8m0_to_f32(e_i32: torch.Tensor) -> torch.Tensor:
    """Decode OCP MX E8M0 biased exponents (0..255) to exact IEEE-754 FP32."""
    e = e_i32.to(torch.int32)
    bits = torch.bitwise_left_shift(e, 23)
    zero_bits = torch.tensor(0x00400000, dtype=torch.int32, device=e.device)
    nan_bits = torch.tensor(0x7FC00000, dtype=torch.int32, device=e.device)
    bits = torch.where(e == 0, zero_bits, bits)
    bits = torch.where(e == 0xFF, nan_bits, bits)
    return bits.view(torch.float32)


def _compute_e8m0_ceil(amax_f32: torch.Tensor, inv_max_f32: float) -> torch.Tensor:
    """Compute exact IEEE-754 clamp((bits(amax * inv_max) + 0x7FFFFF) >> 23, 1, 253)."""
    inv_t = torch.tensor(inv_max_f32, dtype=torch.float32, device=amax_f32.device)
    scaled = (amax_f32.to(torch.float32) * inv_t).contiguous()
    bits = scaled.view(torch.int32) & 0x7FFFFFFF
    return torch.clamp(torch.bitwise_right_shift(bits + 0x007FFFFF, 23), 1, 253)


def _quantize_fp4_e2m1_codes_rne_i32(x_f32: torch.Tensor) -> torch.Tensor:
    """Round FP32 values to 4-bit OCP FP4 E2M1 codes using exact RNE."""
    x_c = x_f32.contiguous()
    sign = (x_c.view(torch.int32) < 0).to(torch.int32) << 3
    ax = x_c.abs()
    mag = (
        (ax > 0.25).to(torch.int32)
        + (ax >= 0.75).to(torch.int32)
        + (ax > 1.25).to(torch.int32)
        + (ax >= 1.75).to(torch.int32)
        + (ax > 2.50).to(torch.int32)
        + (ax >= 3.50).to(torch.int32)
        + (ax > 5.00).to(torch.int32)
    )
    return mag | sign


def _pack_fp4_e2m1(x_f32: torch.Tensor) -> torch.Tensor:
    """Quantize FP32 [..., K] (even K) -> packed uint8 [..., K // 2] (lo=even, hi=odd)."""
    if x_f32.shape[-1] % 2 != 0:
        raise ValueError(f"Last dimension must be even for FP4 packing, got {tuple(x_f32.shape)}")
    codes = _quantize_fp4_e2m1_codes_rne_i32(x_f32)
    packed = codes[..., 0::2] | (codes[..., 1::2] << 4)
    return packed.to(torch.uint8).contiguous()


def _encode_f32_to_e4m3fn_u8(val_f32: torch.Tensor) -> torch.Tensor:
    """Encode FP32 to OCP FP8 E4M3FN uint8 using exact RNE (saturates to +/-448)."""
    x = val_f32.to(torch.float32).contiguous()
    sign = (x.view(torch.int32) < 0).to(torch.int32) << 7
    ax = x.abs().clamp(max=448.0).contiguous()
    ax_i32 = ax.view(torch.int32)

    e32 = torch.bitwise_right_shift(ax_i32, 23) & 0xFF
    m32 = ax_i32 & 0x7FFFFF
    m3 = torch.bitwise_right_shift(m32, 20)
    rem = m32 & 0xFFFFF
    inc = ((rem > 0x80000) | ((rem == 0x80000) & ((m3 & 1) == 1))).to(torch.int32)
    code_norm = (torch.bitwise_left_shift(e32 - 120, 3) | m3) + inc
    code_sub = torch.round(ax * 512.0).to(torch.int32)

    mag = torch.where(ax_i32 < 0x3C800000, code_sub, code_norm)
    return (sign | mag).to(torch.uint8).contiguous()


def quantize_mxfp4_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> MXFP4 clip725 (q_u8, s_u8)."""
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k // 2), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_best = _compute_e8m0_ceil(amax, _INV_FP4_7_25_F32)
        inv_scale = _e8m0_to_f32(254 - e_best).unsqueeze(-1)
        q_out[r0:r1] = _pack_fp4_e2m1((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_best.to(torch.uint8)

    return q_out.reshape(*lead, k // 2).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


def quantize_mxfp8_tensor(
    w: torch.Tensor,
    *,
    chunk_rows: int = 65536,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP32 [..., K] (K % 32 == 0) -> OCP MXFP8 E4M3FN (q_u8, s_u8)."""
    if isinstance(chunk_rows, bool) or not isinstance(chunk_rows, int) or chunk_rows <= 0:
        raise ValueError(f"chunk_rows must be a positive int, got {chunk_rows!r}")
    if w.shape[-1] % MX_GROUP_SIZE != 0:
        raise ValueError(f"Last dim K must be a multiple of {MX_GROUP_SIZE}, got {tuple(w.shape)}")

    lead = w.shape[:-1]
    k = int(w.shape[-1])
    n_groups = k // MX_GROUP_SIZE
    flat_w = w.detach().reshape(-1, k)
    total_rows = int(flat_w.shape[0])
    dev = w.device

    q_out = torch.empty((total_rows, k), dtype=torch.uint8, device=dev)
    s_out = torch.empty((total_rows, n_groups), dtype=torch.uint8, device=dev)
    for r0 in range(0, total_rows, chunk_rows):
        r1 = min(r0 + chunk_rows, total_rows)
        g = flat_w[r0:r1].to(torch.float32).contiguous().reshape(r1 - r0, n_groups, MX_GROUP_SIZE)
        amax = g.abs().amax(dim=-1)
        e_code = _compute_e8m0_ceil(amax, _INV_E4M3_MAX_F32)
        inv_scale = _e8m0_to_f32(254 - e_code).unsqueeze(-1)
        q_out[r0:r1] = _encode_f32_to_e4m3fn_u8((g * inv_scale).reshape(r1 - r0, k))
        s_out[r0:r1] = e_code.to(torch.uint8)

    return q_out.reshape(*lead, k).contiguous(), s_out.reshape(*lead, n_groups).contiguous()


def quantize_mhmoe_layer_weights(
    gate_weight: torch.Tensor,
    up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    *,
    w_shared_fc1: torch.Tensor,
    w_shared_fc2: torch.Tensor,
    modality_group_sizes: tuple[int, ...] | None = None,
    shared_fc1_interleaved: bool = True,
) -> dict[str, torch.Tensor]:
    """Quantize local BF16 weights into the MAGI-2 mixed quant state.

    ``gate_weight``/``up_weight`` are ``[R, D_HEAD, D_EXPERT]`` and
    ``down_weight`` is ``[R, D_EXPERT, D_HEAD]`` (this rank's local head
    slice).  ``w_shared_fc1`` is ``[N, 2 * I_SH, HIDDEN]`` (row-interleaved
    gate/up) and ``w_shared_fc2`` is ``[N, HIDDEN, I_SH]`` with ``N = 1 + 3``
    modality experts.  Returns a dict keyed by :data:`STATE_KEYS`.
    """
    routed = (("gate_weight", gate_weight), ("up_weight", up_weight), ("down_weight", down_weight))
    for name, tensor in routed:
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"online quantization requires BF16 {name}, got {tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError(f"{name} must be contiguous for online quantization")
        if tensor.ndim != 3:
            raise ValueError(f"{name} must be 3-D, got shape {tuple(tensor.shape)}")
    rows, d_head, d_expert = (int(size) for size in gate_weight.shape)
    if tuple(up_weight.shape) != tuple(gate_weight.shape):
        raise ValueError(f"up_weight shape {tuple(up_weight.shape)} must match gate_weight {tuple(gate_weight.shape)}")
    expected_down = (rows, d_expert, d_head)
    if tuple(down_weight.shape) != expected_down:
        raise ValueError(f"down_weight shape must be {expected_down}, got {tuple(down_weight.shape)}")
    device = gate_weight.device
    if up_weight.device != device or down_weight.device != device:
        raise ValueError("routed BF16 weights must share one device")

    for name, tensor in (("w_shared_fc1", w_shared_fc1), ("w_shared_fc2", w_shared_fc2)):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError(f"{name} must be a torch.Tensor, got {type(tensor).__name__}")
        if tensor.dtype != torch.bfloat16:
            raise ValueError(f"shared/modality online weights must be torch.bfloat16, got {name}={tensor.dtype}")
        if not tensor.is_contiguous():
            raise ValueError("shared/modality weights must be contiguous")
        if tensor.ndim != 3:
            raise ValueError("shared/modality weights must be 3-D [N, out, in]")
    count = int(w_shared_fc1.shape[0])
    if int(w_shared_fc2.shape[0]) != count:
        raise ValueError(f"w_shared_fc1/w_shared_fc2 must share N, got {count} and {int(w_shared_fc2.shape[0])}")
    if int(w_shared_fc1.shape[2]) != int(w_shared_fc2.shape[1]):
        raise ValueError(
            f"w_shared_fc2 hidden dim must be {int(w_shared_fc1.shape[2])}, got {int(w_shared_fc2.shape[1])}"
        )
    if int(w_shared_fc1.shape[1]) != 2 * int(w_shared_fc2.shape[2]):
        raise ValueError(
            f"w_shared_fc1 rows must be 2 * shared intermediate ({2 * int(w_shared_fc2.shape[2])}), "
            f"got {int(w_shared_fc1.shape[1])}"
        )
    if w_shared_fc1.device != device or w_shared_fc2.device != device:
        raise ValueError("shared/modality weights must live on the routed weight device")
    if count == 1:
        if modality_group_sizes is not None:
            raise ValueError("modality_group_sizes must be None when N == 1")
    else:
        if not isinstance(modality_group_sizes, tuple) or len(modality_group_sizes) != count - 1:
            raise ValueError(f"modality_group_sizes must be a tuple of {count - 1} entries for N={count}")

    gate_q, gate_s = quantize_mxfp4_tensor(gate_weight.transpose(-1, -2).contiguous())
    up_q, up_s = quantize_mxfp4_tensor(up_weight.transpose(-1, -2).contiguous())
    down_q, down_s = quantize_mxfp4_tensor(down_weight.transpose(-1, -2).contiguous())
    if shared_fc1_interleaved:
        stacked_fc1 = torch.cat((w_shared_fc1[:, 0::2, :], w_shared_fc1[:, 1::2, :]), dim=1).contiguous()
    else:
        stacked_fc1 = w_shared_fc1.contiguous()
    shared_fc1_q, shared_fc1_s = quantize_mxfp8_tensor(stacked_fc1)
    shared_fc2_q, shared_fc2_s = quantize_mxfp8_tensor(w_shared_fc2.contiguous())
    return {
        "w_gate_q": gate_q,
        "w_gate_scale": gate_s,
        "w_up_q": up_q,
        "w_up_scale": up_s,
        "w_down_q": down_q,
        "w_down_scale": down_s,
        "w_shared_fc1_q": shared_fc1_q,
        "w_shared_fc1_scale": shared_fc1_s,
        "w_shared_fc2_q": shared_fc2_q,
        "w_shared_fc2_scale": shared_fc2_s,
    }


__all__ = [
    "BUFFER_PREFIX",
    "MX_GROUP_SIZE",
    "QUANT_FORMAT",
    "SHARED_SHAPES",
    "STATE_KEYS",
    "is_dropped_bf16_moe_weight",
    "layer_quant_path",
    "load_conversion_meta",
    "load_layer_quant_state",
    "quant_buffer_name",
    "quantize_mhmoe_layer_weights",
    "quantize_mxfp4_tensor",
    "quantize_mxfp8_tensor",
    "validate_mhmoe_quant_config",
]
