# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming readers for offline ModelSlim H3 component checkpoints."""

from __future__ import annotations

import json
from collections.abc import Callable, Iterator, Mapping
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
MX4_SCHEMES = frozenset({MX4_SINGLE_SCHEME, MX4_DUAL_SCHEME})
MX_SCHEMES = frozenset({*MX4_SCHEMES, MX8_SCHEME})
INT8_SCHEME = "W8A8_DYNAMIC"
INT4_SCHEME = "W4A4_DYNAMIC"
INT_SCHEMES = frozenset({INT4_SCHEME, INT8_SCHEME})
_SUPPORTED_SCHEMES = frozenset({"FLOAT", *MX_SCHEMES, *INT_SCHEMES})
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_RECONSTRUCT_ROW_CHUNK = 4096


def is_ascend_a5_name(device_name: str) -> bool:
    return device_name.upper().replace("_", "").replace("-", "").startswith("ASCEND950")


def npu_quant_family(device_name: str) -> str:
    """Explicit device allowlist; unknown NPU generations never guess a format."""
    if is_ascend_a5_name(device_name):
        return "mx"
    name = device_name.upper().replace("_", "").replace("-", "")
    if name.startswith(("ASCEND910C", "ASCEND91093")):
        return "int"
    raise ValueError(f"unsupported H3 native quantization NPU: {device_name}")


@lru_cache(maxsize=16)
def _device_quant_family(index: int) -> str:
    import torch_npu

    return npu_quant_family(torch_npu.npu.get_device_name(index))


def resolve_npu_quant_family(device: torch.device | str | None = None) -> str:
    try:
        import torch_npu
    except ImportError as exc:
        raise ValueError("H3 native quantization requires torch_npu; use execution_mode='dequantize' on CPU") from exc
    if isinstance(device, str):
        index = torch.device(device).index
    elif device is not None:
        index = getattr(device, "index", None)
    else:
        index = None
    return _device_quant_family(torch_npu.npu.current_device() if index is None else index)


def require_native_family(family: str, device: torch.device | None = None) -> None:
    if device is not None and device.type != "npu":
        raise ValueError(f"H3 native {family} weights require a compatible Ascend NPU")
    if resolve_npu_quant_family(device) != family:
        raise ValueError(f"H3 native {family} weights are incompatible with the selected NPU")


def require_native_mx_device(device: torch.device | None = None) -> None:
    require_native_family("mx", device)


def require_native_int_device(device: torch.device | None = None) -> None:
    require_native_family("int", device)


def unpack_fp4(weight: torch.Tensor) -> torch.Tensor:
    """Decode ModelSlim E2M1: the first K element occupies the low nibble."""
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("packed FP4 weight must be a uint8 matrix")
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=weight.device)
    return values[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Decode signed two's-complement INT4 int32 words (8 nibbles/word, low nibble first)."""
    if packed.dtype != torch.int32 or packed.ndim != 2:
        raise ValueError("INT4 packed checkpoint must be an int32 matrix")
    codes = torch.stack([(packed.to(torch.int64) >> (4 * i)) & 15 for i in range(8)], -1)
    return torch.where(codes >= 8, codes - 16, codes).flatten(-2).to(torch.int8)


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
        expected_dtypes = {
            MX8_SCHEME: {"F8_E4M3"},
            MX4_SINGLE_SCHEME: {"U8"},
            MX4_DUAL_SCHEME: {"U8"},
            INT8_SCHEME: {"I8"},
            INT4_SCHEME: {"I8", "I32"},
        }
        for name, spec in self.tensors.items():
            scheme = self.description.get(name, "FLOAT")
            if scheme not in _SUPPORTED_SCHEMES:
                raise ValueError(f"unsupported offline scheme {scheme!r} for {name}; static W8A8 is not dynamic W8A8")
            if scheme == "FLOAT":
                continue
            module, _, kind = name.rpartition(".")
            if kind == "bias" and spec.dtype in _FLOAT_DTYPES:
                continue
            if kind in {"weight_scale", "weight_dual_scale", "weight_offset"}:
                weight_name = name[: -len(kind)] + "weight"
                if weight_name not in self.tensors or self.description.get(weight_name) != scheme:
                    raise ValueError(f"{name}: {scheme} scale requires matching {weight_name}")
                continue
            if kind != "weight" or spec.dtype not in expected_dtypes[scheme] or len(spec.shape) != 2:
                raise ValueError(f"{name}: {scheme} requires {sorted(expected_dtypes[scheme])} matrix, got {spec}")
            n, packed_k = spec.shape
            prefix = name.removesuffix("weight")
            sk, dk = prefix + "weight_scale", prefix + "weight_dual_scale"
            scale = self.tensors.get(sk)
            if scheme in INT_SCHEMES:
                if scale is None or scale.dtype != "F32" or scale.shape not in {(n,), (n, 1)}:
                    raise ValueError(f"{name}: missing or invalid integer weight_scale")
                if self.description.get(sk) != scheme:
                    raise ValueError(f"{name}: weight_scale scheme mismatch")
            else:
                groups = (packed_k * (2 if scheme in MX4_SCHEMES else 1) + 31) // 32
                if (
                    scale is None
                    or scale.dtype != "U8"
                    or scale.shape != (n, groups)
                    or self.description.get(sk) != scheme
                ):
                    raise ValueError(f"{name}: missing or invalid weight_scale")
                if scheme == MX4_DUAL_SCHEME and dk not in self.tensors:
                    if dk in self.description:
                        raise ValueError(f"{name}: missing declared weight_dual_scale")
                    self.single_scale_mx4 = True
                elif dk in self.tensors and (
                    scheme != MX4_DUAL_SCHEME or self.tensors[dk].dtype != "F32" or self.description.get(dk) != scheme
                ):
                    raise ValueError(f"{name}: invalid or disallowed weight_dual_scale")
            schemes.add(scheme)
        for name, spec in self.tensors.items():
            module, _, kind = name.rpartition(".")
            if self.description.get(module + ".weight") in INT_SCHEMES:
                if kind in {"input_scale", "input_offset", "quant_bias", "deq_scale", "weight_dual_scale"}:
                    raise ValueError(f"{name}: static/grouped integer corrections are unsupported")
                if kind == "weight_offset":
                    rows = self.tensors[module + ".weight"].shape[0]
                    if spec.dtype != "F32" or spec.shape not in {(rows,), (rows, 1)}:
                        raise ValueError(f"{name}: invalid integer weight_offset shape/dtype")
        if not schemes:
            raise ValueError(f"offline checkpoint contains no quantized weights: {self.path}")
        self.schemes = frozenset(schemes)
        if self.single_scale_mx4:
            logger.warning("%s: FP4 weights lack weight_dual_scale; reconstructing single-scale MXFP4", self.path)

    def _decode_int_weight(
        self, name: str, scheme: str, read: Callable[[str], torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        prefix = name.removesuffix("weight")
        weight, scale = read(name), read(prefix + "weight_scale")
        if not torch.isfinite(scale).all() or torch.any(scale <= 0):
            raise ValueError(f"{name}: integer scale must be finite and positive")
        offset = prefix + "weight_offset"
        if offset in self.tensors and torch.any(read(offset) != 0):
            raise ValueError(f"{offset}: asymmetric integer weights are unsupported")
        if scheme == INT4_SCHEME:
            weight = unpack_int4(weight) if weight.dtype == torch.int32 else weight
            if torch.any(weight < -8) or torch.any(weight > 7):
                raise ValueError(f"{name}: INT4 signed codes must be in [-8, 7]")
        return weight, scale

    def integer_weight(self, name: str) -> tuple[torch.Tensor, torch.Tensor]:
        """Read exact signed integer codes and FP32 scales without requantizing."""
        scheme = self.description.get(name)
        if scheme not in INT_SCHEMES or not name.endswith(".weight"):
            raise ValueError(f"not an integer checkpoint weight: {name}")

        def read(key: str) -> torch.Tensor:
            with safe_open(str(self.tensors[key].file), framework="pt", device="cpu") as reader:
                return reader.get_tensor(key)

        return self._decode_int_weight(name, scheme, read)

    @property
    def diffusers_weights(self) -> bool:
        return any(name.startswith("transformer_blocks.") for name in self.tensors)

    def iter_weights(self, *, dequantize: bool | None = None) -> Iterator[tuple[str, torch.Tensor]]:
        """Stream tensors, preserving exact integer codes/scales when native_int."""
        reconstruct = self.execution_mode != "native_int" if dequantize is None else dequantize
        with ExitStack() as stack:
            readers = {
                file: stack.enter_context(safe_open(str(file), framework="pt", device="cpu"))
                for file in {spec.file for spec in self.tensors.values()}
            }
            read = lambda key: readers[self.tensors[key].file].get_tensor(key)  # noqa: E731
            for name, spec in self.tensors.items():
                kind = name.rpartition(".")[2]
                scheme = "FLOAT" if kind == "bias" else self.description.get(name, "FLOAT")
                if scheme != "FLOAT" and kind != "weight":
                    if not reconstruct and scheme in INT_SCHEMES and kind == "weight_scale":
                        scale = read(name)
                        if not torch.isfinite(scale).all() or torch.any(scale <= 0):
                            raise ValueError(f"{name}: integer scale must be finite and positive")
                        yield name, scale
                    continue
                if scheme in INT_SCHEMES:
                    weight, scale = self._decode_int_weight(name, scheme, read)
                    if reconstruct:
                        weight = weight.float() * scale.reshape(-1, 1)
                else:
                    weight = read(name)
                    if reconstruct and scheme != "FLOAT":
                        prefix = name.removesuffix("weight")
                        dk = prefix + "weight_dual_scale"
                        dual = read(dk) if scheme == MX4_DUAL_SCHEME and dk in self.tensors else None
                        weight = reconstruct_mx_weight(weight, read(prefix + "weight_scale"), dual)
                    elif not reconstruct and scheme != "FLOAT":
                        raise ValueError("native MX loading requires load-time reconstruction")
                if weight.is_floating_point() and not torch.isfinite(weight).all():
                    raise ValueError(f"{name}: weight must be finite")
                yield name, weight


def resolve_offline_components(config: Mapping[str, object] | None) -> dict[str, OfflineComponentCheckpoint]:
    """Resolve the supplied delivery root or explicit component paths."""
    if config is None:
        return {}
    if not isinstance(config, Mapping):
        raise ValueError("offline_quantization must be a mapping")
    if unknown := set(config) - {"path", "components", "execution_mode"}:
        raise ValueError(f"unknown offline_quantization options: {sorted(unknown)}")
    mode = config.get("execution_mode", "native_auto")
    if mode not in {"native_auto", "dequantize", "native_mx", "native_int"}:
        raise ValueError("offline execution_mode must be native_auto, native_mx, native_int, or dequantize")
    if "path" in config and "components" in config:
        raise ValueError("specify offline path or components, not both")
    paths = {"transformer": config["path"]} if "path" in config else config.get("components")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("offline_quantization requires path or nonempty components")
    if unknown_components := set(paths) - {"transformer", "video_vae", "audio_vae"}:
        raise ValueError(f"unsupported offline components: {sorted(unknown_components)}")
    if not all(isinstance(p, (str, Path)) and str(p).strip() for p in paths.values()):
        raise ValueError("offline component paths must be non-empty")
    if mode == "native_mx":
        require_native_mx_device()
    elif mode == "native_int":
        require_native_int_device()
    elif mode == "native_auto":
        mode = f"native_{resolve_npu_quant_family()}"
    checkpoints = {k: OfflineComponentCheckpoint(p, str(mode)) for k, p in paths.items() if isinstance(p, (str, Path))}
    if mode != "dequantize":
        expected = MX_SCHEMES if mode == "native_mx" else INT_SCHEMES
        if any(not cp.schemes <= expected for cp in checkpoints.values()):
            label = "MXFP8/MXFP4" if mode == "native_mx" else "dynamic INT4/INT8"
            raise ValueError(f"{mode} requires {label} component checkpoints; format conversion is never implicit")
    return checkpoints


def load_offline_vae_weights(model: torch.nn.Module, checkpoint: OfflineComponentCheckpoint) -> None:
    """Replace VAE state before inference patches (supports bias aliases & legacy weight_norm)."""
    state = model.state_dict(keep_vars=True)
    loaded: set[str] = set()
    stream = (
        checkpoint.iter_weights(dequantize=True)
        if checkpoint.execution_mode == "native_int"
        else checkpoint.iter_weights()
    )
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
