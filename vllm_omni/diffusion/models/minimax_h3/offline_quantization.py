# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming readers for offline ModelSlim H3 component checkpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from vllm.logger import init_logger

logger = init_logger(__name__)

MX8_SCHEME = "W8A8_MXFP8"
MX4_DUAL_SCHEME = "W4A4_MXFP4_DUALSCALE"
MX4_SINGLE_SCHEME = "W4A4_MXFP4"
MX4_W4A8_SCHEME = "W4A8_MXFP"
MX4_W4A8_ALIAS_SCHEME = "W4A8_MXFP4"
MX4_W4A8_SCHEMES = frozenset({MX4_W4A8_SCHEME, MX4_W4A8_ALIAS_SCHEME})
MX4_SCHEMES = frozenset({MX4_SINGLE_SCHEME, MX4_DUAL_SCHEME, *MX4_W4A8_SCHEMES})
MX_SCHEMES = frozenset({*MX4_SCHEMES, MX8_SCHEME})
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_RECONSTRUCT_ROW_CHUNK = 4096


def is_ascend_a5_name(device_name: str) -> bool:
    return device_name.upper().replace("_", "").replace("-", "").startswith("ASCEND950")


@lru_cache(maxsize=16)
def _require_a5_index(index: int) -> None:
    import torch_npu

    device_name = torch_npu.npu.get_device_name(index)
    if not is_ascend_a5_name(device_name):
        raise ValueError(f"unsupported H3 native MX NPU: {device_name}")


def require_native_mx_device(device: torch.device | None = None) -> None:
    if device is not None and device.type != "npu":
        raise ValueError("H3 native MX weights require an Ascend950 NPU")
    try:
        import torch_npu
    except ImportError as exc:
        raise ValueError("H3 native MX requires torch_npu; use execution_mode='dequantize' on CPU") from exc
    index = device.index if device is not None else None
    _require_a5_index(torch_npu.npu.current_device() if index is None else index)


def _build_fp4_byte_lut() -> torch.Tensor:
    vals = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32)
    signed = torch.cat((vals, -vals))
    b = torch.arange(256, dtype=torch.int64)
    return torch.stack((signed[b & 15], signed[b >> 4]), dim=-1).contiguous()


_FP4_BYTE_LUT = _build_fp4_byte_lut()


def unpack_fp4(weight: torch.Tensor) -> torch.Tensor:
    """Decode ModelSlim E2M1: the first K element occupies the low nibble."""
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("packed FP4 weight must be a uint8 matrix")
    lut = _FP4_BYTE_LUT if weight.device.type == "cpu" else _FP4_BYTE_LUT.to(weight.device)
    return lut[weight.to(torch.int32)].flatten(-2)


def reconstruct_mx_weight(
    weight: torch.Tensor, scale: torch.Tensor, dual_scale: torch.Tensor | None = None
) -> torch.Tensor:
    """Reconstruct MX weights retaining both scale levels via ``torch.ldexp``."""
    if scale.dtype != torch.uint8 or scale.ndim != 2 or torch.any(scale == 255):
        raise ValueError("MX scale must be a finite E8M0 uint8 matrix")
    if weight.ndim != 2:
        raise ValueError("MX weight must be a 2D matrix")
    n, packed_k = weight.shape
    k = packed_k * (2 if weight.dtype == torch.uint8 else 1)
    groups = (k + 31) // 32
    if scale.shape != (n, groups):
        raise ValueError("MX scale shape must be [N, ceil(K/32)]")
    if dual_scale is not None:
        if dual_scale.ndim != 3 or dual_scale.shape[0] != n or dual_scale.shape[-1] != 1 or dual_scale.shape[1] == 0:
            raise ValueError("dual scale must have shape [N, G, 1]")
        if groups % dual_scale.shape[1] or not torch.isfinite(dual_scale).all() or torch.any(dual_scale <= 0):
            raise ValueError("dual scale must be finite, positive, and divide MX scale groups")
    out = torch.empty((n, k), dtype=torch.float32, device=weight.device)
    pad_cols, repeat = (32 - k % 32) % 32, (groups // dual_scale.shape[1] if dual_scale is not None else 0)
    for start in range(0, n, _RECONSTRUCT_ROW_CHUNK):
        end = min(start + _RECONSTRUCT_ROW_CHUNK, n)
        w = weight[start:end]
        num = unpack_fp4(w) if w.dtype == torch.uint8 else w.float()
        if pad_cols:
            num = torch.nn.functional.pad(num, (0, pad_cols))
        blocks = torch.ldexp(
            num.double().reshape(end - start, groups, 32), (scale[start:end].to(torch.int32) - 127).unsqueeze(-1)
        )
        if dual_scale is not None:
            blocks = blocks * dual_scale[start:end].repeat_interleave(repeat, dim=1)
        out[start:end].copy_(blocks.flatten(1)[:, :k].float())
    return out


class TensorSpec(NamedTuple):
    file: Path
    dtype: str
    shape: tuple[int, ...]


class OfflineComponentCheckpoint:
    """Indexed CPU reader for offline ModelSlim H3 component checkpoints."""

    def __init__(self, path: str | Path, execution_mode: str = "dequantize") -> None:
        self.path = Path(path).resolve()
        self.execution_mode = execution_mode
        self.single_scale_mx4 = False
        self.description = json.loads((self.path / "quant_model_description.json").read_text(encoding="utf-8"))
        index: dict[str, str] | None = None
        for manifest in sorted(p for p in self.path.glob("*.safetensors.index.json") if p.is_file()):
            data = json.loads(manifest.read_text(encoding="utf-8"))
            mapping = data.get("weight_map") if isinstance(data, dict) else None
            if not isinstance(mapping, dict) or not all(isinstance(v, str) for v in mapping.values()):
                raise ValueError(f"{manifest}: invalid weight_map")
            if index is not None and mapping != index:
                raise ValueError(f"conflicting safetensors index files in {self.path}: {manifest.name}")
            index = mapping
        filenames = sorted(
            set(index.values()) if index is not None else (p.name for p in self.path.glob("*.safetensors"))
        )
        self.tensors: dict[str, TensorSpec] = {}
        for filename in filenames:
            file = (self.path / filename).resolve()
            if not file.is_relative_to(self.path) or not file.is_file():
                raise ValueError(f"invalid or missing offline weight shard: {filename}")
            with safe_open(str(file), framework="pt", device="cpu") as reader:
                for name in reader.keys():
                    if index is not None and index.get(name) != filename:
                        raise ValueError(f"offline tensor {name} does not match index entry for {filename}")
                    if name in self.tensors:
                        raise ValueError(f"duplicate offline tensor: {name}")
                    view = reader.get_slice(name)
                    self.tensors[name] = TensorSpec(file, view.get_dtype(), tuple(view.get_shape()))
        if index is not None and (missing := sorted(index.keys() - self.tensors.keys())):
            raise ValueError(f"missing indexed offline tensors: {missing[:5]}")
        schemes: set[str] = set()
        for name, spec in self.tensors.items():
            scheme = self.description.get(name, "FLOAT")
            if scheme not in {"FLOAT", *MX_SCHEMES}:
                raise ValueError(f"unsupported offline MX scheme {scheme!r} for {name}")
            if scheme == "FLOAT":
                continue
            module, _, kind = name.rpartition(".")
            if kind in {"bias", "mul_scale"} and spec.dtype in _FLOAT_DTYPES:
                continue
            if kind in {"weight_scale", "weight_dual_scale"}:
                if self.description.get(module + ".weight") != scheme:
                    raise ValueError(f"orphan or inconsistent quantization scale: {name}")
                continue
            expected_dtype = "F8_E4M3" if scheme == MX8_SCHEME else "U8"
            if kind != "weight" or spec.dtype != expected_dtype or len(spec.shape) != 2:
                raise ValueError(f"{name}: {scheme} requires {expected_dtype} matrix, got {spec}")
            n, packed_k = spec.shape
            groups = (packed_k * (2 if scheme in MX4_SCHEMES else 1) + 31) // 32
            scale = self.tensors.get(module + ".weight_scale")
            if scale is None or scale.dtype != "U8" or scale.shape != (n, groups):
                raise ValueError(f"{name}: missing or invalid weight_scale")
            dual_name = module + ".weight_dual_scale"
            if scheme == MX4_DUAL_SCHEME and dual_name not in self.tensors:
                if dual_name in self.description:
                    raise ValueError(f"{name}: missing declared weight_dual_scale")
                self.single_scale_mx4 = True
            elif dual_name in self.tensors and (scheme != MX4_DUAL_SCHEME or self.tensors[dual_name].dtype != "F32"):
                raise ValueError(f"{name}: invalid or disallowed weight_dual_scale")
            schemes.add(scheme)
        if not schemes:
            raise ValueError(f"offline checkpoint contains no quantized weights: {self.path}")
        self.schemes = frozenset(schemes)
        if self.single_scale_mx4:
            logger.warning("%s: FP4 weights lack weight_dual_scale; reconstructing single-scale MXFP4", self.path)

    @property
    def diffusers_weights(self) -> bool:
        return any(name.startswith("transformer_blocks.") for name in self.tensors)

    def iter_weights(self) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream tensors and reconstruct MX weights at load time."""
        with ExitStack() as stack:
            readers = {
                file: stack.enter_context(safe_open(str(file), framework="pt", device="cpu"))
                for file in {spec.file for spec in self.tensors.values()}
            }
            for name, spec in self.tensors.items():
                kind = name.rpartition(".")[2]
                scheme = "FLOAT" if kind in {"bias", "mul_scale"} else self.description.get(name, "FLOAT")
                if scheme != "FLOAT" and kind != "weight":
                    continue
                weight = readers[spec.file].get_tensor(name)
                if scheme != "FLOAT":
                    prefix = name.removesuffix("weight")
                    scale = readers[self.tensors[prefix + "weight_scale"].file].get_tensor(prefix + "weight_scale")
                    dk = prefix + "weight_dual_scale"
                    dual = (
                        readers[self.tensors[dk].file].get_tensor(dk)
                        if scheme == MX4_DUAL_SCHEME and dk in self.tensors
                        else None
                    )
                    weight = reconstruct_mx_weight(weight, scale, dual)
                if weight.is_floating_point() and not torch.isfinite(weight).all():
                    raise ValueError(f"{name}: weight must be finite")
                yield name, weight


def resolve_offline_components(config: Mapping[str, object] | None) -> dict[str, OfflineComponentCheckpoint]:
    """Resolve the supplied delivery root or explicit component paths."""
    if config is None:
        return {}
    if unknown := set(config) - {"path", "components", "execution_mode"}:
        raise ValueError(f"unknown offline_quantization options: {sorted(unknown)}")
    mode = config.get("execution_mode", "native_auto")
    if mode not in {"native_auto", "dequantize", "native_mx"}:
        raise ValueError("offline execution_mode must be native_auto, native_mx, or dequantize")
    if mode != "dequantize":
        require_native_mx_device()
        mode = "native_mx"
    if "path" in config and "components" in config:
        raise ValueError("specify offline path or components, not both")
    paths = {"transformer": config["path"]} if "path" in config else config.get("components")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("offline_quantization requires path or nonempty components")
    if unknown_components := set(paths) - {"transformer", "video_vae", "audio_vae", "text_encoder"}:
        raise ValueError(f"unsupported offline components: {sorted(unknown_components)}")
    if not all(isinstance(p, (str, Path)) and str(p).strip() for p in paths.values()):
        raise ValueError("offline component paths must be non-empty")
    return {k: OfflineComponentCheckpoint(p, str(mode)) for k, p in paths.items() if isinstance(p, (str, Path))}


def load_offline_vae_weights(model: torch.nn.Module, checkpoint: OfflineComponentCheckpoint) -> None:
    """Replace VAE state before inference patches (supports bias aliases & legacy weight_norm)."""
    state = model.state_dict(keep_vars=True)
    loaded: set[str] = set()
    stream = checkpoint.iter_weights()
    try:
        with torch.no_grad():
            for name, weight in stream:
                source_name = name
                if name.endswith(".weight_quantizer.bias"):
                    canonical = name.removesuffix("weight_quantizer.bias") + "bias"
                    spec = checkpoint.tensors.get(canonical)
                    if spec is None or canonical not in state:
                        raise ValueError(f"offline VAE bias alias lacks canonical target: {name}")
                    with safe_open(str(spec.file), framework="pt", device="cpu") as reader:
                        bias = reader.get_tensor(canonical)
                    if weight.dtype != bias.dtype or weight.shape != bias.shape or not torch.equal(weight, bias):
                        raise ValueError(f"offline VAE bias alias conflicts with canonical tensor: {name}")
                    continue
                if name not in state and name.endswith((".weight_g", ".weight_v")):
                    module, _, kind = name.rpartition(".")
                    name = f"{module}.parametrizations.weight.original{0 if kind == 'weight_g' else 1}"
                target = state.get(name)
                if target is None or target.shape != weight.shape:
                    raise ValueError(f"offline VAE tensor does not match original architecture: {name}")
                if name in loaded:
                    raise ValueError(f"duplicate offline VAE target: {name}")
                if (not target.is_floating_point() or not weight.is_floating_point()) and weight.dtype != target.dtype:
                    raise ValueError(f"{source_name}: offline VAE tensor dtype {weight.dtype} != {target.dtype}")
                if weight.is_floating_point() and target.is_floating_point():
                    checked = weight if weight.dtype == target.dtype else weight.to(dtype=target.dtype)
                    if not torch.isfinite(checked).all():
                        raise ValueError(f"{source_name}: offline VAE weight is non-finite in {target.dtype}")
                    weight = checked
                target.copy_(weight)
                loaded.add(name)
    finally:
        if callable(close := getattr(stream, "close", None)):
            close()
    if missing := state.keys() - loaded:
        raise ValueError(f"offline VAE checkpoint is incomplete: {sorted(missing)[:8]}")
