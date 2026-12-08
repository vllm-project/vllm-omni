# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend native MX execution for ModelSlim H3 component deliveries."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from torch import nn
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase, UnquantizedLinearMethod
from vllm.model_executor.layers.quantization.base_config import QuantizationConfig
from vllm.model_executor.model_loader.weight_utils import default_weight_loader
from vllm.model_executor.utils import replace_parameter

from vllm_omni.quantization.int8_config import LazyWeightMixin
from vllm_omni.quantization.timestep_bf16_fallback import (
    TimestepBF16FallbackLinearMethod,
    TimestepBF16Policy,
    attach_bf16_fallback_weight,
    create_cpu_bf16_load_parameter,
    iter_bf16_fallback_layers,
    unwrap_linear_method,
)

from .offline_quantization import MX4_SCHEMES, MX8_SCHEME, require_native_family

if TYPE_CHECKING:
    from .offline_quantization import OfflineComponentCheckpoint, OfflinePrefixBF16Config

logger = init_logger(__name__)
_OUTPUT_CHUNK = 32768


def _target_bits(scheme: str) -> int | None:
    return 4 if scheme in MX4_SCHEMES else (8 if scheme == MX8_SCHEME else None)


@torch.no_grad()
def quantize_mx_weight(weight: torch.Tensor, bits: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert a reconstructed matrix once into plain uint8 MX weight and E8M0 scale."""
    import torch_npu

    require_native_family("mx", device)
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
    x: torch.Tensor, weight: torch.Tensor, scale: torch.Tensor, bits: int, bias: torch.Tensor | None
) -> torch.Tensor:
    """Dynamic MX activation quant + chunked native low-bit GEMM on Ascend A5."""
    if x.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        raise ValueError("native MX activations must be FP16, BF16, or FP32")

    import torch_npu

    if x.device.type != "npu" or weight.device != x.device or scale.device != x.device:
        raise ValueError("native MX inputs, weight, and scale must reside on the same NPU")
    require_native_family("mx", x.device)
    shape, output_dtype = x.shape, x.dtype
    padded_k = weight.shape[1] * (2 if bits == 4 else 1)
    if shape[-1] > padded_k:
        raise ValueError("native MX input exceeds the prepared weight width")
    x = x.reshape(-1, shape[-1]).to(torch.bfloat16)
    if padded_k > shape[-1]:
        x = nn.functional.pad(x, (0, padded_k - shape[-1]))
    mx_dtype = torch_npu.float4_e2m1fn_x2 if bits == 4 else torch_npu.float8_e4m3fn
    xq, xs = torch_npu.npu_dynamic_mx_quant(
        x, dst_type=mx_dtype, axis=-1, block_size=32, round_mode="rint", scale_alg=0
    )
    outputs = []
    for offset in range(0, weight.shape[0], _OUTPUT_CHUNK):
        w = weight[offset : offset + _OUTPUT_CHUNK]
        if bits == 4 and w.storage_offset() != 0:
            w = w.clone()
        elif bits == 8:
            w = w.view(torch.float8_e4m3fn)
        outputs.append(
            torch_npu.npu_quant_matmul(
                xq,
                w.transpose(0, 1),
                scale[offset : offset + _OUTPUT_CHUNK].transpose(0, 1),
                x1_dtype=mx_dtype,
                x2_dtype=mx_dtype,
                scale_dtype=torch_npu.float8_e8m0fnu,
                pertoken_scale=xs,
                pertoken_scale_dtype=torch_npu.float8_e8m0fnu,
                output_dtype=torch.bfloat16,
                group_sizes=[1, 1, 32],
            )
        )
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
    if output.dtype != output_dtype:
        output = output.to(output_dtype)
    if bias is not None:
        output = output + bias.to(output_dtype)
    return output.reshape(*shape[:-1], weight.shape[0])


class NativeMXLinearMethod(LazyWeightMixin, LinearMethodBase):
    """TP-aware lazy loading followed by native MX conversion once per layer."""

    supports_dlo_allgather_plain_bytes = True

    def __init__(self, bits: int) -> None:
        self.bits = bits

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
        return native_mx_linear(x, layer.weight, layer.weight_scale, self.bits, bias)


class H3NativeMXConfig(QuantizationConfig):
    """Delivery-driven model-local MX config; no global quantization override."""

    def __init__(
        self,
        targets: dict[str, int],
        *,
        prefix_bf16: OfflinePrefixBF16Config | None = None,
    ) -> None:
        super().__init__()
        self.targets = targets
        self.prefix_bf16 = prefix_bf16
        self.prefix_bf16_steps = prefix_bf16.steps if prefix_bf16 is not None else 0
        self.prefix_bf16_master_mode = prefix_bf16.master_mode if prefix_bf16 is not None else "stream"
        self._prefix_policy = (
            TimestepBF16Policy.from_prefix(prefix_bf16.steps, prefix_bf16.master_mode)
            if prefix_bf16 is not None and prefix_bf16.enabled
            else None
        )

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
        if not bits:
            return UnquantizedLinearMethod()
        method: LinearMethodBase = NativeMXLinearMethod(bits)
        if self._prefix_policy is not None and self.prefix_bf16 is not None and self.prefix_bf16.matches_bits(bits):
            return TimestepBF16FallbackLinearMethod(method, self._prefix_policy, quant_config=self)
        return method

    def prefix_target_modules(self) -> set[str]:
        if self.prefix_bf16 is None or not self.prefix_bf16.enabled:
            return set()
        return {name for name, bits in self.targets.items() if self.prefix_bf16.matches_bits(bits)}

    def validate_model_targets(self, model: nn.Module) -> None:
        installed = {
            n: unwrapped.bits
            for n, m in model.named_modules()
            if isinstance(
                (unwrapped := unwrap_linear_method(getattr(m, "quant_method", None))),
                NativeMXLinearMethod,
            )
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
        prefix_bf16 = getattr(checkpoint, "prefix_bf16", None)
        logger.info(
            "H3 native MX mode=%s target_modules=%d prefix_bf16_steps=%d prefix_mode=%s",
            checkpoint.execution_mode,
            len(targets),
            prefix_bf16.steps if prefix_bf16 is not None else 0,
            prefix_bf16.master_mode if prefix_bf16 is not None else "none",
        )
        return cls(targets, prefix_bf16=prefix_bf16)


@torch.no_grad()
def load_h3_bf16_prefix_weights(
    transformer: nn.Module,
    source_dir: str | Path,
    *,
    diffusers_weights: bool | None = None,
) -> int:
    """Load only BF16 delta matrices for wrapped H3 linears using H3's exact row/TP layout."""
    from .fasth3 import _resolve_native_target
    from .minimax_h3_transformer import _reorder_grouped_qkv_to_qkv
    from .offline_quantization import iter_bf16_transformer_delta

    wrapped_layers = {name: layer for name, layer, _ in iter_bf16_fallback_layers(transformer)}
    if not wrapped_layers:
        return 0

    cpu_params = {name: create_cpu_bf16_load_parameter(layer) for name, layer in wrapped_layers.items()}
    loaded_modules: set[str] = set()
    qkv_parts: dict[str, set[str]] = {}
    arch = getattr(transformer, "arch", None)

    for raw_name, loaded_weight in iter_bf16_transformer_delta(
        source_dir,
        set(wrapped_layers.keys()),
        diffusers_weights=diffusers_weights,
    ):
        layout = "plain"
        module = raw_name.removesuffix(".weight")
        is_diffusers = diffusers_weights if diffusers_weights is not None else module.startswith("transformer_blocks.")
        if is_diffusers:
            target = _resolve_native_target(module)
            if target is None:
                continue
            module, layout = target[0], target[1]
        param = cpu_params.get(module)
        if param is None:
            continue
        weight_loader = getattr(param, "weight_loader", None) or default_weight_loader
        if layout in {"q", "k", "v"}:
            weight_loader(param, loaded_weight, layout)
            qkv_parts.setdefault(module, set()).add(layout)
            if qkv_parts[module] == {"q", "k", "v"}:
                loaded_modules.add(module)
        elif module.endswith(".attn.qkv_proj"):
            if arch is None:
                raise RuntimeError("MiniMaxH3 transformer arch metadata required to reorder grouped QKV")
            reordered = _reorder_grouped_qkv_to_qkv(
                loaded_weight,
                num_query_groups=arch.num_attention_heads,
                heads_per_group=1,
                head_dim=arch.attention_head_dim,
            )
            weight_loader(param, reordered)
            loaded_modules.add(module)
        elif module.endswith(".mlp.fc1"):
            if loaded_weight.shape[0] % 2:
                raise ValueError(
                    "MiniMax H3 fc1 BF16 prefix rows must split evenly into gate/up matrices, "
                    f"got {tuple(loaded_weight.shape)}"
                )
            first, second = loaded_weight.chunk(2, dim=0)
            gate, up = (second, first) if layout == "swap_halves" else (first, second)
            weight_loader(param, gate, 0)
            weight_loader(param, up, 1)
            loaded_modules.add(module)
        else:
            weight_loader(param, loaded_weight)
            loaded_modules.add(module)

    if missing := sorted(wrapped_layers.keys() - loaded_modules):
        raise ValueError(f"Incomplete H3 BF16 prefix delta load; missing={missing[:8]}")

    for name, layer in wrapped_layers.items():
        attach_bf16_fallback_weight(layer, cpu_params[name].detach())

    # Restore any unquantized FP32 parameters (e.g. patch/time embedders, final
    # output heads) that the offline exporter silently downcast to BF16.
    from .offline_quantization import iter_fp32_preserved_tensors

    wrapped_names = set(wrapped_layers.keys())
    fp32_params = {
        name: param
        for name, param in transformer.named_parameters()
        if param.dtype == torch.float32 and name.rpartition(".")[0] not in wrapped_names
    }
    restored_fp32 = 0
    restored_fp32_bytes = 0
    if fp32_params:
        for param_name, fp32_weight in iter_fp32_preserved_tensors(
            source_dir,
            set(fp32_params.keys()),
            diffusers_weights=diffusers_weights,
        ):
            param = fp32_params[param_name]
            loader = getattr(param, "weight_loader", None) or default_weight_loader
            loader(param, fp32_weight)
            restored_fp32 += 1
            restored_fp32_bytes += param.numel() * param.element_size()
        if restored_fp32 and getattr(transformer, "adaln_cache", None) is not None:
            transformer.adaln_cache.clear()

    total_bytes = sum(cpu_params[n].numel() * 2 for n in wrapped_layers)
    logger.info(
        "Loaded H3 BF16 prefix delta: layers=%d total=%.2f GiB restored_fp32=%d (%.2f MiB) source=%s",
        len(wrapped_layers),
        total_bytes / (1024**3),
        restored_fp32,
        restored_fp32_bytes / (1024**2),
        source_dir,
    )
    return len(wrapped_layers)
