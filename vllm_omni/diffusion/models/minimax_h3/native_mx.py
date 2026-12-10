# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend native MX execution for ModelSlim H3 component deliveries."""

from __future__ import annotations

from types import MethodType
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import LazyWeightMixin

from .offline_quantization import (
    MX4_DUAL_SCHEME,
    MX4_SINGLE_SCHEME,
    MX4_W4A8_SCHEMES,
    MX8_SCHEME,
    MX_SCHEMES,
    require_native_mx_device,
)

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint

logger = init_logger(__name__)
_OUTPUT_CHUNK = 32768


def _target_spec(scheme: str) -> tuple[int, int] | None:
    if scheme in {MX4_SINGLE_SCHEME, MX4_DUAL_SCHEME}:
        return (4, 4)
    if scheme in MX4_W4A8_SCHEMES:
        return (4, 8)
    return (8, 8) if scheme == MX8_SCHEME else None


def _target_bits(scheme: str) -> int | None:
    spec = _target_spec(scheme)
    return spec[0] if spec is not None and spec[0] == spec[1] else None


@torch.no_grad()
def quantize_mx_weight(weight: torch.Tensor, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a reconstructed matrix once into plain uint8 MX weight and E8M0 scale."""
    import torch_npu

    require_native_mx_device(device)
    if bits not in (4, 8) or weight.ndim != 2 or min(weight.shape) <= 0:
        raise ValueError("H3 native MX requires a non-empty 2D weight and bits=4 or bits=8")
    padded_k = (weight.shape[1] + 63) // 64 * 64
    dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    weights, scales = [], []
    for chunk in weight.split(_OUTPUT_CHUNK, dim=0):
        chunk = chunk.to(dtype=torch.bfloat16)
        if not torch.isfinite(chunk).all():
            raise ValueError("native MX weight must remain finite after BF16 staging")
        chunk = nn.functional.pad(chunk.to(device=device), (0, padded_k - weight.shape[1]))
        q, scale = torch_npu.npu_dynamic_mx_quant(
            chunk, dst_type=dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
        )
        weights.append(q.view(torch.uint8))
        scales.append(scale.reshape(chunk.shape[0], -1, 2))
    return torch.cat(weights).contiguous(), torch.cat(scales).contiguous()


def native_mx_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    bits: int,
    bias: torch.Tensor | None,
    *,
    act_bits: int | None = None,
    mul_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dynamic MX activation quant + chunked native low-bit GEMM on Ascend A5 (W4A4/W4A8/W8A8)."""
    a_bits = bits if act_bits is None else act_bits
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("native MX activations must be FP16, BF16, or FP32")

    import torch_npu

    if x.device.type != "npu" or weight.device != x.device or scale.device != x.device:
        raise ValueError("native MX inputs, weight, and scale must reside on the same NPU")
    require_native_mx_device(x.device)
    if bits not in (4, 8) or a_bits not in (4, 8) or x.ndim < 1 or weight.ndim != 2 or weight.dtype != torch.uint8:
        raise ValueError("native MX requires bits=4/8, byte matrix storage, and a floating activation")
    if scale.dtype != torch.uint8 or scale.shape != (
        weight.shape[0],
        (weight.shape[1] * (2 if bits == 4 else 1)) // 64,
        2,
    ):
        raise ValueError("native MX scale layout must match weight output rows and K groups")
    if bias is not None and (
        bias.shape != (weight.shape[0],) or not bias.is_floating_point() or bias.device != x.device
    ):
        raise ValueError("native MX bias must match floating output channels on the same NPU")
    if mul_scale is not None:
        if mul_scale.device != x.device or mul_scale.ndim != 1 or mul_scale.shape[0] != x.shape[-1]:
            raise ValueError("native MX mul_scale must match input channels on the same NPU")
        x = x * mul_scale.to(dtype=x.dtype)
    shape, output_dtype = x.shape, x.dtype
    padded_k = weight.shape[1] * (2 if bits == 4 else 1)
    if shape[-1] > padded_k:
        raise ValueError("native MX input exceeds the prepared weight width")
    x = nn.functional.pad(x.reshape(-1, shape[-1]).to(torch.bfloat16), (0, padded_k - shape[-1]))
    act_mx_dtype = torch_npu.float4_e2m1fn_x2 if a_bits == 4 else torch_npu.float8_e4m3fn
    w_mx_dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    xq, xs = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=act_mx_dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
    )
    outputs = []
    for offset in range(0, weight.shape[0], _OUTPUT_CHUNK):
        w = weight[offset : offset + _OUTPUT_CHUNK]
        if bits == 4 and w.storage_offset() != 0:
            w = w.clone()
        elif bits == 8:
            w = w.view(torch.float8_e4m3fn)
        mm_kwargs: dict[str, object] = {
            "x2_dtype": w_mx_dtype,
            "scale_dtype": torch_npu.float8_e8m0fnu,
            "pertoken_scale": xs,
            "pertoken_scale_dtype": torch_npu.float8_e8m0fnu,
            "output_dtype": torch.bfloat16,
            "group_sizes": [0, 0, 32] if (bits == 4 and a_bits == 8) else [1, 1, 32],
        }
        if not (bits == 4 and a_bits == 8):
            mm_kwargs["x1_dtype"] = act_mx_dtype
        outputs.append(
            torch_npu.npu_quant_matmul(
                xq,
                w.transpose(0, 1),
                scale[offset : offset + _OUTPUT_CHUNK].transpose(0, 1),
                **mm_kwargs,
            )
        )
    output = torch.cat(outputs, dim=-1).to(output_dtype)
    if bias is not None:
        output = output + bias.to(output_dtype)
    return output.reshape(*shape[:-1], weight.shape[0])


class NativeMXLinear(nn.Module):
    """VAE Linear with packed uint8 storage and floating input/output contract."""

    def __init__(self, linear: nn.Linear, bits: int, device: torch.device) -> None:
        super().__init__()
        self.in_features, self.out_features, self.bits = linear.in_features, linear.out_features, bits
        weight, scale = quantize_mx_weight(linear.weight, bits, device)
        storage_device = linear.weight.device
        self.packed_weight = nn.Parameter(weight.to(storage_device), requires_grad=False)
        self.weight_scale = nn.Parameter(scale.to(storage_device), requires_grad=False)
        self.register_parameter("bias", linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != self.in_features:
            raise ValueError("native MX input does not match logical Linear width")
        return native_mx_linear(x, self.packed_weight, self.weight_scale, self.bits, self.bias)


def _native_mx_causal_attention(self: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Checkpoint audio attention routing QKV through NativeMXLinear with external biases."""
    batch, sequence, _ = x.shape
    qkv = self.qkv(x) + torch.cat((self.q_bias, self.zero_k_bias, self.v_bias)).to(dtype=x.dtype)
    q, k, v = qkv.reshape(batch, sequence, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4).unbind(0)
    x = nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=True)
    if self.in_dim > self.out_dim:
        x = torch.mean(x, dim=1)
        if self.in_dim // self.num_heads != self.out_dim:
            x = nn.functional.adaptive_avg_pool1d(x, self.out_dim)
    else:
        x = x.transpose(1, 2).reshape(batch, sequence, -1)
    return self.proj(x)


def _install_native_mx_audio_attention(model: nn.Module) -> None:
    """Bind instance-local forward on patched audio attention modules without mutating globals."""
    for module in model.modules():
        qkv = getattr(module, "qkv", None)
        if not isinstance(qkv, NativeMXLinear) or not hasattr(module, "q_bias"):
            continue
        if qkv.bias is not None or not all(
            hasattr(module, a) for a in ("zero_k_bias", "v_bias", "in_dim", "out_dim", "num_heads", "head_dim", "proj")
        ):
            raise ValueError(
                "unsupported native MX audio attention contract: expected bias-free QKV and external biases"
            )
        module.forward = MethodType(_native_mx_causal_attention, module)


def install_native_mx_vae(model: nn.Module, checkpoint: OfflineComponentCheckpoint, device: torch.device) -> int:
    """Replace only delivery-quantized Linear modules before staging is built."""
    count = 0
    for name in checkpoint.tensors:
        if not name.endswith(".weight"):
            continue
        scheme = checkpoint.description.get(name, "FLOAT")
        if scheme == "FLOAT":
            continue
        bits = _target_bits(scheme)
        if bits is None:
            raise ValueError(f"native MX VAE incompatible delivery format: {scheme}")
        path = name.removesuffix(".weight")
        linear = model.get_submodule(path)
        if not isinstance(linear, nn.Linear):
            raise ValueError(f"native MX VAE weight does not target Linear: {path}")
        parent_path, _, child = path.rpartition(".")
        parent = model.get_submodule(parent_path) if parent_path else model
        try:
            setattr(parent, child, NativeMXLinear(linear, bits, device))
        except ValueError as exc:
            raise ValueError(f"{path}: {exc}") from exc
        count += 1
    if count:
        _install_native_mx_audio_attention(model)
    logger.info("Installed H3 native MX VAE mode=%s matrices=%d", checkpoint.execution_mode, count)
    return count


class NativeMXLinearMethod(LazyWeightMixin, LinearMethodBase):
    """TP-aware lazy loading followed by native MX conversion once per layer."""

    supports_dlo_allgather_plain_bytes = True

    def __init__(self, bits: int, act_bits: int | None = None, *, has_mul_scale: bool = False) -> None:
        self.bits = bits
        self.act_bits = bits if act_bits is None else act_bits
        self.has_mul_scale = has_mul_scale

    def create_weights(
        self,
        layer: nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        super().create_weights(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )
        if self.has_mul_scale:
            mul_param = nn.Parameter(
                torch.ones(input_size_per_partition, device=layer._load_device, dtype=torch.float32),
                requires_grad=False,
            )

            def _load_mul_scale(
                param: nn.Parameter,
                loaded_weight: torch.Tensor,
                loaded_shard_id: str | int | None = None,
            ) -> None:
                if loaded_weight.ndim != 1:
                    raise ValueError(f"native MX mul_scale must be 1D, got shape {tuple(loaded_weight.shape)}")
                tp_size = getattr(layer, "_tp_size", 1)
                if loaded_weight.shape[0] == input_size_per_partition:
                    shard = loaded_weight
                elif tp_size > 1 and loaded_weight.shape[0] == input_size_per_partition * tp_size:
                    tp_rank = getattr(layer, "_tp_rank", 0)
                    shard = loaded_weight.narrow(0, tp_rank * input_size_per_partition, input_size_per_partition)
                else:
                    raise ValueError(
                        f"native MX mul_scale length {loaded_weight.shape[0]} does not match "
                        f"input partition {input_size_per_partition} (tp_size={tp_size})"
                    )
                target = shard.to(device=param.device, dtype=param.dtype)
                if loaded_shard_id is not None and getattr(layer, "_mul_scale_loaded", False):
                    if not torch.equal(param.data, target):
                        raise ValueError("native MX fused projections must share identical mul_scale")
                    return
                param.data.copy_(target)
                layer._mul_scale_loaded = True

            mul_param.weight_loader = _load_mul_scale  # type: ignore[attr-defined]
            layer.register_parameter("mul_scale", mul_param)

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return
        from vllm_omni.diffusion.distributed.utils import get_local_device

        storage_device = layer.weight.device
        weight, scale = quantize_mx_weight(layer.weight, self.bits, get_local_device())
        replace_parameter(layer, "weight", weight.to(storage_device))
        layer.register_parameter("weight_scale", nn.Parameter(scale.to(storage_device), requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        if x.ndim < 1 or x.shape[-1] != layer.input_size_per_partition:
            raise ValueError("native MX input does not match logical TP width")
        return native_mx_linear(
            x,
            layer.weight,
            layer.weight_scale,
            self.bits,
            bias,
            act_bits=self.act_bits,
            mul_scale=getattr(layer, "mul_scale", None),
        )


class H3NativeMXConfig(QuantizationConfig):
    """Delivery-driven model-local MX config; no global quantization override."""

    def __init__(self, targets: dict[str, int]) -> None:
        super().__init__()
        self.targets = targets

    def get_name(self) -> str:
        return "h3_native_mx"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> H3NativeMXConfig:
        raise ValueError("H3 native MX is selected through offline_quantization.execution_mode")

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        bits = self.targets.get(prefix.removeprefix("transformer."))
        return NativeMXLinearMethod(bits) if bits else UnquantizedLinearMethod()

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            n: m.quant_method.bits
            for n, m in model.named_modules()
            if isinstance(getattr(m, "quant_method", None), NativeMXLinearMethod)
        }
        if installed != self.targets:
            diff = {k: p for k in self.targets | installed if (p := (self.targets.get(k), installed.get(k)))[0] != p[1]}
            raise ValueError(f"native MX target mismatch: {diff}")

    @classmethod
    def from_checkpoint(cls, checkpoint: OfflineComponentCheckpoint) -> H3NativeMXConfig:
        from .fasth3 import _resolve_native_target

        schemes: dict[str, set[str]] = {}
        for name in checkpoint.tensors:
            if not name.endswith(".weight"):
                continue
            module = name.removesuffix(".weight")
            if checkpoint.diffusers_weights:
                if (target := _resolve_native_target(module)) is None:
                    raise ValueError(f"unsupported native MX H3 projection: {module}")
                module = target[0]
            scheme = checkpoint.description.get(name, "FLOAT")
            if scheme != "FLOAT" and _target_bits(scheme) is None:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(module, set()).add(scheme)
        targets = {}
        for name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(f"native MX fused projections must share one delivery scheme: {name}")
            if (bits := _target_bits(next(iter(values)))) is not None:
                targets[name] = bits
        logger.info("H3 native MX mode=%s target_modules=%d", checkpoint.execution_mode, len(targets))
        return cls(targets)


class H3TextEncoderNativeMXConfig(QuantizationConfig):
    """Delivery-driven native MX config for 50-layer MiniMax-H3 Qwen3-VL text encoder."""

    delivery_schemes = MX_SCHEMES

    def __init__(
        self,
        targets: dict[str, tuple[int, int]],
        mul_scale_targets: set[str] | None = None,
    ) -> None:
        super().__init__()
        self.targets = targets
        self.mul_scale_targets = mul_scale_targets or set()

    def get_name(self) -> str:
        return "h3_text_encoder_native_mx"

    def get_supported_act_dtypes(self) -> list[torch.dtype]:
        return [torch.bfloat16, torch.float16, torch.float32]

    @classmethod
    def get_min_capability(cls) -> int:
        return 0

    @staticmethod
    def get_config_filenames() -> list[str]:
        return []

    @classmethod
    def from_config(cls, config: dict) -> H3TextEncoderNativeMXConfig:
        raise ValueError("H3 text_encoder native MX is selected through offline_quantization.execution_mode")

    def get_quant_method(self, layer: nn.Module, prefix: str) -> LinearMethodBase | None:
        if not isinstance(layer, LinearBase):
            return None
        key = prefix.removeprefix("text_encoder.")
        spec = self.targets.get(key)
        if spec is None:
            return UnquantizedLinearMethod()
        w_bits, a_bits = spec
        return NativeMXLinearMethod(w_bits, a_bits, has_mul_scale=(key in self.mul_scale_targets))

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            name: (module.quant_method.bits, module.quant_method.act_bits)
            for name, module in model.named_modules()
            if isinstance(getattr(module, "quant_method", None), NativeMXLinearMethod)
        }
        if installed != self.targets:
            missing = sorted(self.targets.keys() - installed.keys())
            mismatched = sorted(
                name for name in self.targets.keys() & installed.keys() if installed[name] != self.targets[name]
            )
            extra = sorted(installed.keys() - self.targets.keys())
            raise ValueError(
                f"text_encoder native MX targets mismatch; "
                f"missing={missing[:8]} bits_mismatch={mismatched[:8]} extra={extra[:8]}"
            )

    @classmethod
    def from_checkpoint(cls, checkpoint: OfflineComponentCheckpoint) -> H3TextEncoderNativeMXConfig:
        from .encoder import MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER

        schemes: dict[str, set[str]] = {}
        mul_scale_targets: set[str] = set()
        for name in checkpoint.tensors:
            if not name.startswith("model.language_model.layers."):
                continue
            rest = name[len("model.language_model.") :]
            parts = rest.split(".", 2)
            if len(parts) < 3 or not parts[1].isdigit() or int(parts[1]) >= MINIMAX_H3_QWEN3VL_SELECTED_LM_LAYER:
                continue
            kind = rest.rpartition(".")[2]
            if kind not in {"weight", "mul_scale"}:
                continue
            mod_rel = rest.rpartition(".")[0]
            if mod_rel.endswith((".self_attn.q_proj", ".self_attn.k_proj", ".self_attn.v_proj")):
                target_mod = "text_model." + mod_rel.rpartition(".")[0] + ".qkv_proj"
            elif mod_rel.endswith((".mlp.gate_proj", ".mlp.up_proj")):
                target_mod = "text_model." + mod_rel.rpartition(".")[0] + ".gate_up_proj"
            else:
                target_mod = "text_model." + mod_rel
            if kind == "mul_scale":
                mul_scale_targets.add(target_mod)
                continue
            scheme = checkpoint.description.get(name, "FLOAT")
            if scheme != "FLOAT" and scheme not in cls.delivery_schemes:
                raise ValueError(f"{cls.__name__} incompatible delivery format: {scheme}")
            schemes.setdefault(target_mod, set()).add(scheme)

        targets: dict[str, tuple[int, int]] = {}
        for mod_name, values in schemes.items():
            if len(values) != 1:
                raise ValueError(
                    f"text_encoder native MX fused projections must share one delivery scheme: {mod_name}: {values}"
                )
            spec = _target_spec(next(iter(values)))
            if spec is not None:
                targets[mod_name] = spec

        w4a8_n = sum(1 for v in targets.values() if v == (4, 8))
        w8a8_n = sum(1 for v in targets.values() if v == (8, 8))
        w4a4_n = sum(1 for v in targets.values() if v == (4, 4))
        logger.info(
            "H3 text_encoder native MX mode=%s target_modules=%d w4a8=%d w8a8=%d w4a4=%d mul_scale=%d",
            checkpoint.execution_mode,
            len(targets),
            w4a8_n,
            w8a8_n,
            w4a4_n,
            len(mul_scale_targets),
        )
        return cls(targets, mul_scale_targets=mul_scale_targets)
