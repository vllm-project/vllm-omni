# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Streaming readers for offline ModelSlim H3 component checkpoints."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping
from contextlib import ExitStack
from dataclasses import dataclass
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
_FLOAT_DTYPES = {"F16", "BF16", "F32", "F64"}
_RECONSTRUCT_ROW_CHUNK = 4096


def npu_quant_family(device_name: str) -> str:
    """Explicit device allowlist; unknown NPU generations never guess a format."""
    if device_name.upper().replace("_", "").replace("-", "").startswith("ASCEND950"):
        return "mx"
    raise ValueError(f"unsupported H3 native MX NPU: {device_name}")


@lru_cache(maxsize=16)
def _device_quant_family(index: int) -> str:
    import torch_npu

    return npu_quant_family(torch_npu.npu.get_device_name(index))


def resolve_npu_quant_family(device: str | None = None) -> str:
    try:
        import torch_npu
    except ImportError as exc:
        raise ValueError("H3 native MX requires torch_npu; use execution_mode='dequantize' on CPU") from exc
    index = torch.device(device).index if device is not None else None
    return _device_quant_family(torch_npu.npu.current_device() if index is None else index)


def require_native_family(family: str, device: torch.device) -> None:
    if device.type != "npu" or resolve_npu_quant_family(str(device)) != family:
        raise ValueError(f"H3 native {family} weights are incompatible with the selected NPU")


def unpack_fp4(weight: torch.Tensor) -> torch.Tensor:
    """Decode ModelSlim E2M1: the first K element occupies the low nibble."""
    if weight.dtype != torch.uint8 or weight.ndim != 2:
        raise ValueError("packed FP4 weight must be a uint8 matrix")
    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2).long()
    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float32, device=weight.device)
    return values[codes & 7] * torch.where(codes & 8 != 0, -1.0, 1.0)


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


_VALID_PREFIX_BITS = frozenset({"all", "w4_only"})


@dataclass(frozen=True)
class OfflinePrefixBF16Config:
    """Optional BF16 timestep prefix fallback configuration for offline checkpoints."""

    steps: int = 0
    master_mode: str = "stream"
    bits_filter: str = "all"
    source_path: Path | None = None

    def __post_init__(self) -> None:
        from vllm_omni.quantization.timestep_bf16_fallback import VALID_MASTER_MODES

        if isinstance(self.steps, bool) or not isinstance(self.steps, int) or self.steps < 0:
            raise ValueError(f"prefix_bf16_steps must be a non-negative integer, got {self.steps!r}")
        if self.master_mode not in VALID_MASTER_MODES:
            raise ValueError(
                f"prefix_bf16_master_mode must be one of {sorted(VALID_MASTER_MODES)}, got {self.master_mode!r}"
            )
        if self.bits_filter not in _VALID_PREFIX_BITS:
            raise ValueError(f"prefix_bf16_bits must be one of {sorted(_VALID_PREFIX_BITS)}, got {self.bits_filter!r}")

    @property
    def enabled(self) -> bool:
        return self.steps > 0

    def matches_bits(self, bits: int) -> bool:
        return self.enabled and (self.bits_filter == "all" or bits == 4)


def resolve_bf16_transformer_dir(source: str | Path) -> Path:
    """Resolve a BF16 transformer directory from either a component or partition root."""
    candidate = Path(source).resolve()
    if not candidate.is_dir():
        raise ValueError(f"BF16 prefix source directory does not exist: {candidate}")
    if any(candidate.glob("*.safetensors")):
        return candidate
    nested = candidate / "transformer"
    if nested.is_dir() and any(nested.glob("*.safetensors")):
        return nested
    raise ValueError(f"BF16 prefix source contains no safetensors weights: {candidate}")


def iter_bf16_transformer_delta(
    source_dir: str | Path,
    target_modules: set[str],
    *,
    diffusers_weights: bool | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream only BF16 weight matrices matching ``target_modules`` from safetensors."""
    from .fasth3 import _resolve_native_target

    root = resolve_bf16_transformer_dir(source_dir)
    indices = [
        root / name
        for name in (
            "model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors.index.json",
        )
        if (root / name).is_file()
    ]
    index = json.loads(indices[0].read_text(encoding="utf-8"))["weight_map"] if indices else None
    filenames = sorted(set(index.values())) if index is not None else sorted(p.name for p in root.glob("*.safetensors"))
    if not filenames:
        raise ValueError(f"BF16 prefix source has no safetensors files: {root}")

    if diffusers_weights is None:
        if index is not None:
            diffusers_weights = any(k.startswith("transformer_blocks.") for k in index)
        else:
            with safe_open(str((root / filenames[0]).resolve()), framework="pt", device="cpu") as reader:
                diffusers_weights = any(k.startswith("transformer_blocks.") for k in reader.keys())

    selected_by_file: dict[Path, list[str]] = {}
    matched_targets: set[str] = set()
    for filename in filenames:
        file = (root / filename).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"invalid or missing BF16 prefix shard: {filename}")
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for name in reader.keys():
                if not name.endswith(".weight"):
                    continue
                module = name.removesuffix(".weight")
                if diffusers_weights:
                    resolved = _resolve_native_target(module)
                    if resolved is None:
                        continue
                    native_module = resolved[0]
                else:
                    native_module = module
                if native_module not in target_modules:
                    continue
                view = reader.get_slice(name)
                if view.get_dtype() not in _FLOAT_DTYPES:
                    raise ValueError(
                        f"BF16 prefix weight {name} in {root} has non-floating dtype {view.get_dtype()!r}; "
                        "pass the unquantized BF16 checkpoint as prefix_bf16_source"
                    )
                selected_by_file.setdefault(file, []).append(name)
                matched_targets.add(native_module)

    if missing := sorted(target_modules - matched_targets):
        raise ValueError(f"BF16 prefix source {root} is missing {len(missing)} quantized target weights: {missing[:8]}")

    for file, names in selected_by_file.items():
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for name in names:
                tensor = reader.get_tensor(name)
                if tensor.dtype != torch.bfloat16:
                    tensor = tensor.to(dtype=torch.bfloat16)
                yield name, tensor


def iter_fp32_preserved_tensors(
    source_dir: str | Path,
    target_params: set[str],
    *,
    diffusers_weights: bool | None = None,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Stream exact FP32 tensors from ``source_dir`` matching ``target_params``.

    Offline quantization exports (such as ModelSlim) can serialize non-quantized
    boundary layers (e.g. patch embedders, timestep embedders, final output
    projections) in BF16 even though the model declares them FP32. Reloading
    those small FP32 parameters from the unquantized source checkpoint restores
    exact step-0..K-1 fidelity without extra device memory.
    """
    if not target_params:
        return
    from .fasth3 import _resolve_native_target

    root = resolve_bf16_transformer_dir(source_dir)
    indices = [
        root / name
        for name in (
            "model.safetensors.index.json",
            "diffusion_pytorch_model.safetensors.index.json",
        )
        if (root / name).is_file()
    ]
    index = json.loads(indices[0].read_text(encoding="utf-8"))["weight_map"] if indices else None
    filenames = sorted(set(index.values())) if index is not None else sorted(p.name for p in root.glob("*.safetensors"))
    if not filenames:
        return

    if diffusers_weights is None:
        if index is not None:
            diffusers_weights = any(k.startswith("transformer_blocks.") for k in index)
        else:
            with safe_open(str((root / filenames[0]).resolve()), framework="pt", device="cpu") as reader:
                diffusers_weights = any(k.startswith("transformer_blocks.") for k in reader.keys())

    selected_by_file: dict[Path, list[tuple[str, str]]] = {}
    for filename in filenames:
        file = (root / filename).resolve()
        if not file.is_relative_to(root) or not file.is_file():
            raise ValueError(f"invalid or missing BF16 prefix shard: {filename}")
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for raw_name in reader.keys():
                if diffusers_weights:
                    module, _, kind = raw_name.rpartition(".")
                    resolved = _resolve_native_target(module)
                    if resolved is None or kind not in {"weight", "bias"}:
                        continue
                    native_name = f"{resolved[0]}.{kind}"
                else:
                    native_name = raw_name
                if native_name not in target_params:
                    continue
                if reader.get_slice(raw_name).get_dtype() != "F32":
                    continue
                selected_by_file.setdefault(file, []).append((raw_name, native_name))

    for file, entries in selected_by_file.items():
        with safe_open(str(file), framework="pt", device="cpu") as reader:
            for raw_name, native_name in entries:
                yield native_name, reader.get_tensor(raw_name).to(dtype=torch.float32)


class OfflineComponentCheckpoint:
    """Indexed CPU reader for offline ModelSlim H3 component checkpoints."""

    def __init__(self, path: str | Path, execution_mode: str = "dequantize") -> None:
        self.path = Path(path).resolve()
        self.execution_mode = execution_mode
        self.single_scale_mx4 = False
        self.prefix_bf16 = OfflinePrefixBF16Config()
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
                    if name in self.tensors:
                        raise ValueError(f"duplicate offline tensor: {name}")
                    view = reader.get_slice(name)
                    self.tensors[name] = TensorSpec(file, view.get_dtype(), tuple(view.get_shape()))
        schemes: set[str] = set()
        for name, spec in self.tensors.items():
            scheme = self.description.get(name, "FLOAT")
            if scheme not in {"FLOAT", *MX_SCHEMES}:
                raise ValueError(f"unsupported offline MX scheme {scheme!r} for {name}")
            if scheme == "FLOAT":
                continue
            module, _, kind = name.rpartition(".")
            if kind in {"weight_scale", "weight_dual_scale"} or (kind == "bias" and spec.dtype in _FLOAT_DTYPES):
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
                scheme = "FLOAT" if kind == "bias" else self.description.get(name, "FLOAT")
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
    if not isinstance(config, Mapping):
        raise ValueError("offline_quantization must be a mapping")
    allowed_keys = {
        "path",
        "components",
        "execution_mode",
        "prefix_bf16_steps",
        "prefix_bf16_master_mode",
        "prefix_bf16_bits",
        "prefix_bf16_source",
    }
    if unknown := set(config) - allowed_keys:
        raise ValueError(f"unknown offline_quantization options: {sorted(unknown)}")
    mode = config.get("execution_mode", "native_auto")
    if mode not in {"native_auto", "dequantize", "native_mx"}:
        raise ValueError("offline execution_mode must be native_auto, native_mx, or dequantize")
    if mode != "dequantize":
        mode = f"native_{resolve_npu_quant_family()}"
    raw_prefix_source = config.get("prefix_bf16_source")
    prefix_cfg = OfflinePrefixBF16Config(
        steps=config.get("prefix_bf16_steps", 0),  # type: ignore[arg-type]
        master_mode=str(config.get("prefix_bf16_master_mode", "stream")),
        bits_filter=str(config.get("prefix_bf16_bits", "all")),
        source_path=Path(str(raw_prefix_source)) if raw_prefix_source is not None else None,
    )
    if prefix_cfg.enabled and mode == "dequantize":
        raise ValueError("prefix_bf16_steps requires native offline execution, not execution_mode='dequantize'")
    if "path" in config and "components" in config:
        raise ValueError("specify offline path or components, not both")
    paths = {"transformer": config["path"]} if "path" in config else config.get("components")
    if not isinstance(paths, Mapping) or not paths:
        raise ValueError("offline_quantization requires path or nonempty components")
    if unknown_components := set(paths) - {"transformer"}:
        raise ValueError(f"unsupported offline components: {sorted(unknown_components)}")
    if not all(isinstance(p, (str, Path)) and str(p).strip() for p in paths.values()):
        raise ValueError("offline component paths must be non-empty")
    if prefix_cfg.enabled and "transformer" not in paths:
        raise ValueError("prefix_bf16_steps requires an offline transformer component")
    checkpoints = {k: OfflineComponentCheckpoint(p, str(mode)) for k, p in paths.items() if isinstance(p, (str, Path))}
    if "transformer" in checkpoints:
        checkpoints["transformer"].prefix_bf16 = prefix_cfg
    return checkpoints
