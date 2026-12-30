# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""ConvRot online quantization for diffusion transformers: rotated W8A8 and W4A4.

ConvRot (arXiv:2512.03673) splits the input dimension of each linear into
groups of ``rotation_group_size`` channels and rotates every group of both the
activation and the weight by the same normalized regular Hadamard matrix ``H``
(Kronecker powers of a regular 4x4 Hadamard). ``H`` is orthogonal, so
``X W^T = sum_i (X_i H)(W_i H)^T`` is unchanged, while row- and column-wise
outliers are spread across their group before per-token/per-channel
quantization. The group-wise rotation is a reshape plus one small matmul, so it
costs linear rather than quadratic time in the hidden size.

Weights are rotated in FP32 once at load time; activations are rotated on every
forward. ``convrot_int8`` quantizes both to INT8 (dynamic per-token
activations, per-output-channel weights) through vLLM's INT8 kernels.
``convrot_int4`` quantizes both to INT4 with the same granularity, keeps the
weight packed two values per byte, and runs the product on INT8 tensor cores,
which compute the INT4 values exactly on GPUs without INT4 MMA (e.g. Hopper).
Its ``int8_layers`` keep sensitive layers on rotated INT8, the paper's mixed
W4A4 + INT8 setting.
"""

from __future__ import annotations

import functools
import math
from typing import TYPE_CHECKING, Any

import torch
from torch.nn import Module
from vllm import _custom_ops as ops
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig, QuantizeMethodBase
from vllm.model_executor.model_loader.weight_utils import initialize_single_dummy_weight
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter

from vllm_omni.platforms import current_omni_platform
from vllm_omni.quantization._copy_missing_attrs import copy_missing_attrs as _copy_missing_attrs
from vllm_omni.quantization.int8_config import (
    BaseInt8LinearMethod,
    DiffusionInt8Config,
    Int8OnlineLinearMethod,
    LazyWeightMixin,
)

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

DEFAULT_ROTATION_GROUP_SIZE = 256
INT4_MAX = 7

# Eq. (9) of the paper: every row and column sums to 2 = sqrt(4).
_REGULAR_HADAMARD_4 = ((1, 1, 1, -1), (1, 1, -1, 1), (1, -1, 1, 1), (-1, 1, 1, 1))


@functools.cache
def regular_hadamard(size: int) -> torch.Tensor:
    """Normalized regular Hadamard matrix of a power-of-four ``size`` (FP32, CPU).

    Its entries are ``+-2^-k``, so they are exact in BF16 and FP16 as well.
    """
    if size < 4 or 4 ** round(math.log(size, 4)) != size:
        raise ValueError(f"ConvRot rotation group size must be a power of four >= 4, got {size}")
    base = torch.tensor(_REGULAR_HADAMARD_4, dtype=torch.float32)
    matrix = base
    while matrix.shape[0] < size:
        matrix = torch.kron(matrix, base)
    return matrix / math.sqrt(size)


def rotation_group_size(in_features: int, requested: int) -> int | None:
    """The largest power-of-four group <= ``requested`` that tiles ``in_features``, if any."""
    size = requested
    while size >= 4:
        if in_features % size == 0:
            return size
        size //= 4
    return None


def rotate(x: torch.Tensor, hadamard: torch.Tensor) -> torch.Tensor:
    """Rotate each contiguous group of the last dimension by ``hadamard``."""
    size = hadamard.shape[0]
    return torch.matmul(x.reshape(*x.shape[:-1], x.shape[-1] // size, size), hadamard).reshape(x.shape)


def quantize_int4(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric per-row INT4 values (held in INT8) and FP32 scales of shape ``[rows, 1]``."""
    x = x.float()
    scale = (x.abs().amax(dim=-1, keepdim=True) / INT4_MAX).clamp_(min=torch.finfo(torch.float32).tiny)
    return torch.round(x / scale).clamp_(-INT4_MAX - 1, INT4_MAX).to(torch.int8), scale


def pack_int4(values: torch.Tensor) -> torch.Tensor:
    """Pack INT4 values in INT8 storage two per byte, low nibble first, along the last dimension."""
    if values.shape[-1] % 2:
        raise ValueError("INT4 packing needs an even last dimension")
    nibbles = values.to(torch.uint8) & 0xF
    return nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)


def unpack_int4(packed: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`pack_int4`, sign-extending each nibble to INT8."""
    low = (packed & 0xF).to(torch.int8)
    high = (packed >> 4).to(torch.int8)
    values = torch.stack(((low ^ 8) - 8, (high ^ 8) - 8), dim=-1)
    return values.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def _materialized_weight(layer: Module) -> torch.Tensor:
    """The loaded BF16/FP16 weight; a never-loaded meta weight gets dummy values (dummy load format)."""
    if layer.weight.device == torch.device("meta"):
        weight = ModelWeightParameter(
            data=torch.empty_like(layer.weight, device=layer._load_device),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight.weight_loader,
        )
        _copy_missing_attrs(layer.weight, weight)
        layer.register_parameter("weight", weight)
        initialize_single_dummy_weight(layer.weight)
    return layer.weight


def _rotated_weight(layer: Module, requested_group: int) -> torch.Tensor:
    """The FP32 weight rotated in place of its input groups; registers the activation rotation.

    A layer whose input no power-of-four group tiles keeps no rotation.
    """
    weight = _materialized_weight(layer).data.float()
    group = rotation_group_size(layer.input_size_per_partition, requested_group)
    hadamard = None if group is None else regular_hadamard(group).to(device=weight.device)
    layer.register_buffer(
        "convrot_hadamard", None if hadamard is None else hadamard.to(layer.orig_dtype), persistent=False
    )
    return weight if hadamard is None else rotate(weight, hadamard)


class DiffusionConvRotConfig(QuantizationConfig):
    """Online ConvRot quantization of every non-ignored diffusion linear layer."""

    weight_bits: int = 8

    def __init__(
        self,
        rotation_group_size: int = DEFAULT_ROTATION_GROUP_SIZE,
        ignored_layers: list[str] | None = None,
        int8_layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        regular_hadamard(rotation_group_size)  # validate eagerly
        if int8_layers and self.weight_bits != 4:
            raise ValueError("int8_layers selects rotated INT8 layers inside convrot_int4 only")
        self.rotation_group_size = rotation_group_size
        self.ignored_layers = ignored_layers or []
        self.int8_layers = int8_layers or []
        # The INT8 layers reuse vLLM's dynamic per-token INT8 kernel setup.
        self._int8 = DiffusionInt8Config(ignored_layers=self.ignored_layers)

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def apply_vllm_mapper(self, hf_to_vllm_mapper: WeightsMapper) -> None:
        self.ignored_layers = hf_to_vllm_mapper.apply_list(self.ignored_layers)
        self.int8_layers = hf_to_vllm_mapper.apply_list(self.int8_layers)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> DiffusionConvRotConfig:
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None) or cls.get_from_keys_or(
            config, ["modules_to_not_convert"], None
        )
        kwargs: dict[str, Any] = {
            "rotation_group_size": cls.get_from_keys_or(config, ["rotation_group_size"], DEFAULT_ROTATION_GROUP_SIZE),
            "ignored_layers": ignored_layers,
        }
        if cls.weight_bits == 4:
            kwargs["int8_layers"] = cls.get_from_keys_or(config, ["int8_layers"], None)
        return cls(**kwargs)

    def _matches(self, prefix: str, layers: list[str]) -> bool:
        """Whether ``prefix`` contains one of ``layers`` as whole path components.

        ``attn.out_proj`` selects that module in every block and ``token_refiner``
        every layer below it; ``proj`` does not select ``out_proj``. A fused
        layer matches through its own name or any shard name.
        """
        if not layers:
            return False
        name = prefix.rsplit(".", 1)[-1]
        base = prefix[: len(prefix) - len(name)]
        candidates = [prefix, *(base + shard for shard in self.packed_modules_mapping.get(name, ()))]
        return any(f".{layer.strip('.')}." in f".{candidate}." for candidate in candidates for layer in layers)

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        if self._matches(prefix, self.ignored_layers):
            return UnquantizedLinearMethod()
        if not current_omni_platform.is_cuda():
            raise NotImplementedError("ConvRot quantization currently runs on CUDA only.")
        if self.weight_bits == 8 or self._matches(prefix, self.int8_layers):
            return ConvRotInt8OnlineLinearMethod(self)
        return ConvRotInt4OnlineLinearMethod(self)


class DiffusionConvRotInt8Config(DiffusionConvRotConfig):
    weight_bits = 8

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "convrot_int8"  # type: ignore[return-value]


class DiffusionConvRotInt4Config(DiffusionConvRotConfig):
    weight_bits = 4

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "convrot_int4"  # type: ignore[return-value]


class ConvRotInt8OnlineLinearMethod(Int8OnlineLinearMethod):
    """Rotated W8A8: per-output-channel INT8 weights and dynamic per-token INT8 activations."""

    def __init__(self, quant_config: DiffusionConvRotConfig):
        super().__init__(quant_config._int8)
        self.rotation_group_size = quant_config.rotation_group_size

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        layer.weight.data = _rotated_weight(layer, self.rotation_group_size).to(layer.orig_dtype)
        super().process_weights_after_loading(layer)

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if layer.convrot_hadamard is not None:
            x = rotate(x, layer.convrot_hadamard)
        return super().apply(layer, x, bias)


class ConvRotInt4OnlineLinearMethod(LazyWeightMixin, BaseInt8LinearMethod):
    """Rotated W4A4: packed per-output-channel INT4 weights and dynamic per-token INT4 activations."""

    def __init__(self, quant_config: DiffusionConvRotConfig):
        super().__init__(quant_config._int8)
        self.rotation_group_size = quant_config.rotation_group_size

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        qweight, scale = quantize_int4(_rotated_weight(layer, self.rotation_group_size))
        replace_parameter(layer, "weight", torch.nn.Parameter(pack_int4(qweight), requires_grad=False))
        replace_parameter(layer, "weight_scale", torch.nn.Parameter(scale.t().contiguous(), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if layer.convrot_hadamard is not None:
            x = rotate(x, layer.convrot_hadamard)
        rows = x.reshape(-1, x.shape[-1])
        qx, x_scale = quantize_int4(rows)
        weight = unpack_int4(layer.weight)
        # INT4 values are exact in INT8, so INT8 tensor cores compute the W4A4 product.
        out = ops.cutlass_scaled_mm(qx, weight.t(), x_scale, layer.weight_scale, x.dtype, bias)
        return out.reshape(*x.shape[:-1], -1)


CONVROT_CHUNK_ROWS = 2048
HADAMARD_CACHE_SIZE = 16


@functools.lru_cache(maxsize=HADAMARD_CACHE_SIZE)
def device_hadamard(group: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Share the small rotation matrix across layers on the same device."""
    return regular_hadamard(group).to(device=device, dtype=dtype)


_ROTATE_QUANT_DST_DTYPE_INT8 = 1
_ROTATE_QUANT_MIN_FEATURES = 128
_ROTATE_QUANT_MAX_FEATURES = 16000
_ROTATE_QUANT_MIN_GROUP_SIZE = 16


def _can_use_npu_rotate_quant(
    x: torch.Tensor, h: torch.Tensor, group_size: int, torch_npu: Any
) -> bool:
    """Whether ``torch_npu.npu_rotate_quant`` accepts these inputs."""
    if not hasattr(torch_npu, "npu_rotate_quant"):
        return False
    if not isinstance(group_size, int) or group_size < _ROTATE_QUANT_MIN_GROUP_SIZE:
        return False
    if group_size % 8 != 0:
        return False
    if x.numel() == 0:
        return False
    if x.shape[-1] < _ROTATE_QUANT_MIN_FEATURES or x.shape[-1] > _ROTATE_QUANT_MAX_FEATURES:
        return False
    if x.shape[-1] % group_size != 0:
        return False
    if h.shape != (group_size, group_size):
        return False
    if h.device != x.device or h.dtype != x.dtype:
        return False
    return True


def ascend_convrot_int8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group_size: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Row-wise dynamic INT8 linear for serialized ConvRot weights on Ascend.

    ``weight`` is an already rotated ``[N, K]`` INT8 tensor and
    ``weight_scale`` is scalar or per-output-channel FP32. Activations are
    rotated by the matching regular Hadamard matrix and quantized per row
    (fused through ``npu_rotate_quant`` when available), then multiplied by
    ``npu_quant_matmul``.
    """
    try:
        import torch_npu
    except ImportError as exc:  # pragma: no cover - NPU only
        raise RuntimeError("Ascend INT8 ConvRot requires torch-npu") from exc

    orig_shape = x.shape
    if x.shape[-1] != weight.shape[-1]:
        raise ValueError(
            "Input and weight inner dimensions must match, "
            f"got {x.shape[-1]} and {weight.shape[-1]}"
        )
    weight = weight.to(device=x.device)
    if weight.storage_offset() != 0 or not weight.is_contiguous():
        # DLO stages weights as as_strided views with a nonzero storage offset;
        # npu_quant_matmul mis-reads those on Ascend.
        weight = weight.clone().contiguous()
    weight_scale = weight_scale.to(device=x.device, dtype=torch.float32)
    if weight_scale.storage_offset() != 0 or not weight_scale.is_contiguous():
        weight_scale = weight_scale.clone().contiguous()
    weight_scale = weight_scale.reshape(-1)
    if weight_scale.numel() not in (1, weight.shape[0]):
        raise ValueError(
            "INT8 weight scale must be scalar or per-output-channel, "
            f"got {tuple(weight_scale.shape)} for weight shape {tuple(weight.shape)}"
        )
    x_2d = x.reshape(-1, x.shape[-1]).contiguous()
    if x.shape[-1] % group_size != 0:
        raise ValueError(
            f"ConvRot group size {group_size} does not divide input features {x.shape[-1]}"
        )
    hadamard = device_hadamard(group_size, x.device, x.dtype)
    if _can_use_npu_rotate_quant(x_2d, hadamard, group_size, torch_npu):
        quantized_x, activation_scale = torch_npu.npu_rotate_quant(
            x_2d,
            hadamard.contiguous(),
            dst_dtype=_ROTATE_QUANT_DST_DTYPE_INT8,
            axis=-1,
            round_mode="rint",
            scale_alg=0,
            dst_type_max=0.0,
            transpose_y=False,
        )
    else:
        if not hasattr(torch_npu, "npu_dynamic_quant"):
            raise RuntimeError("torch-npu does not provide npu_dynamic_quant")
        rotated = rotate(x_2d, hadamard)
        quantized_x, activation_scale = torch_npu.npu_dynamic_quant(rotated)
    if not hasattr(torch_npu, "npu_quant_matmul"):
        raise RuntimeError("torch-npu does not provide npu_quant_matmul")
    npu_bias = None
    if bias is not None:
        npu_bias = bias.to(device=x.device, dtype=out_dtype).reshape(-1).contiguous()
    result = torch_npu.npu_quant_matmul(
        quantized_x,
        weight.t(),
        weight_scale.contiguous(),
        pertoken_scale=activation_scale.reshape(-1).contiguous(),
        bias=npu_bias,
        output_dtype=out_dtype,
    )
    return result.reshape(*orig_shape[:-1], weight.shape[0])


class SerializedConvRotInt8Config(DiffusionInt8Config):
    """Already rotated INT8 weights with FP32 output-channel scales."""

    is_checkpoint_quantized = True

    def __init__(self, modules: dict[str, int]) -> None:
        super().__init__(is_checkpoint_int8_serialized=True)
        if not modules:
            raise ValueError("SerializedConvRotInt8Config requires at least one quantized module")
        self.modules: dict[str, int] = {}
        for prefix, group in modules.items():
            if not isinstance(prefix, str) or not prefix:
                raise ValueError(f"Invalid ConvRot module prefix: {prefix!r}")
            if isinstance(group, bool) or not isinstance(group, int):
                raise ValueError(f"ConvRot group size for {prefix} must be an integer, got {group!r}")
            regular_hadamard(group)
            self.modules[prefix.removeprefix("transformer.")] = group

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "serialized_convrot_int8"  # type: ignore[return-value]

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> QuantizeMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        group = self.modules.get(prefix.removeprefix("transformer."))
        if group is None:
            return UnquantizedLinearMethod()
        if current_omni_platform.is_npu():
            return SerializedConvRotInt8LinearMethod(self, group, on_npu=True)
        if current_omni_platform.is_cuda():
            return SerializedConvRotInt8LinearMethod(self, group, on_npu=False)
        raise NotImplementedError("Serialized INT8 ConvRot requires CUDA or Ascend NPU")

    @classmethod
    def from_dit(cls, path: str | Path) -> SerializedConvRotInt8Config:
        import json
        from pathlib import Path as _Path

        from safetensors import safe_open

        modules: dict[str, int] = {}
        with safe_open(str(_Path(path)), framework="pt", device="cpu") as handle:
            keys = set(handle.keys())
            for key in sorted(keys):
                if not key.endswith(".comfy_quant"):
                    continue
                prefix = key.removesuffix(".comfy_quant")
                metadata = json.loads(bytes(handle.get_tensor(key).cpu().numpy().tobytes()))
                if not isinstance(metadata, dict):
                    raise ValueError(f"{prefix}.comfy_quant must be a JSON object")
                if metadata.get("format") != "int8_tensorwise" or metadata.get("convrot") is not True:
                    raise ValueError(f"unsupported quantization on {prefix}: {metadata}")
                group = metadata.get("convrot_groupsize", DEFAULT_ROTATION_GROUP_SIZE)
                if isinstance(group, bool) or not isinstance(group, int):
                    raise ValueError(f"{prefix} has invalid convrot_groupsize {group!r}")
                regular_hadamard(group)
                weight_key = prefix + ".weight"
                scale_key = prefix + ".weight_scale"
                if weight_key not in keys or scale_key not in keys:
                    raise ValueError(f"incomplete INT8 ConvRot projection: {prefix}")
                weight_slice = handle.get_slice(weight_key)
                scale_slice = handle.get_slice(scale_key)
                if weight_slice.get_dtype() != "I8" or scale_slice.get_dtype() != "F32":
                    raise ValueError(f"{prefix} must store I8 weights with F32 scales")
                rows, width = weight_slice.get_shape()
                if scale_slice.get_shape() != [rows, 1]:
                    raise ValueError(f"{prefix}.weight_scale must have shape [{rows}, 1], got {scale_slice.get_shape()}")
                if width % group:
                    raise ValueError(f"{prefix} input width {width} is not divisible by ConvRot group {group}")
                modules[prefix] = group
        if not modules:
            raise ValueError(f"no INT8 ConvRot projections found in {path}")
        return cls(modules)


class SerializedConvRotInt8LinearMethod(BaseInt8LinearMethod):
    """Rotate only activations; keep checkpoint INT8 weights in row order."""

    def __init__(self, config: SerializedConvRotInt8Config, group: int, *, on_npu: bool) -> None:
        super().__init__(config)
        self.group = int(group)
        self.on_npu = bool(on_npu)

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        if layer.weight.shape[-1] % self.group:
            raise ValueError(
                f"ConvRot input features {layer.weight.shape[-1]} are not divisible by group {self.group}"
            )
        layer.weight.data = layer.weight.data.contiguous()
        layer.weight_scale.data = layer.weight_scale.data.reshape(-1, 1).to(torch.float32).contiguous()
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if self.on_npu:
            return ascend_convrot_int8_linear(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                group_size=self.group,
                out_dtype=x.dtype,
            )
        flat = x.reshape(-1, x.shape[-1])
        output = x.new_empty((flat.shape[0], layer.weight.shape[0]))
        hadamard = device_hadamard(self.group, x.device, x.dtype)
        for start in range(0, flat.shape[0], CONVROT_CHUNK_ROWS):
            rows = slice(start, start + CONVROT_CHUNK_ROWS)
            rotated = rotate(flat[rows], hadamard)
            quantized, scale, _ = ops.scaled_int8_quant(rotated.contiguous(), None, symmetric=True)
            output[rows] = ops.cutlass_scaled_mm(
                quantized,
                layer.weight.t(),
                scale_a=scale,
                scale_b=layer.weight_scale,
                out_dtype=x.dtype,
                bias=bias,
            )
        return output.reshape(*x.shape[:-1], output.shape[-1])
