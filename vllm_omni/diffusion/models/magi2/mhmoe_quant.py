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
operand and slices only this rank's routed rows.  No quantization math is
performed here; the actual check/ref/quantize algorithms live in MindIE-SD.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

QUANT_FORMAT = "magi2-pr1021-mixed-v1"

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


__all__ = [
    "BUFFER_PREFIX",
    "QUANT_FORMAT",
    "SHARED_SHAPES",
    "STATE_KEYS",
    "is_dropped_bf16_moe_weight",
    "layer_quant_path",
    "load_conversion_meta",
    "load_layer_quant_state",
    "quant_buffer_name",
]
