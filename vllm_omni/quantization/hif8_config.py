# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""HiFloat8 (HiF8) W8A8 online quantization for the MiniMax-H3 DiT on Ascend NPU.

Mirrors the DiffusionInt8Config / LinearMethodBase framework of
``vllm_omni/quantization/int8_config.py`` in a separate file so the INT8 path is left
untouched. Only the DiT trunk linears are quantized (``is_layer_skipped_hif8``); weights
and activations each carry a single per-tensor scale anchored at 15.
"""

import math
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional

import torch
from torch.nn import Module
from vllm.logger import init_logger
from vllm.model_executor.layers.linear import (
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationMethods
from vllm.model_executor.layers.quantization.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from vllm.model_executor.parameter import ModelWeightParameter

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

HIF8_ANCHOR = 15.0

HIF8_SUPPORTED_SOC_PREFIXES = ("Ascend950PR", "Ascend950DT")

HIF8_LINEAR_NAMES = ("qkv_proj", "out_proj", "fc1", "fc2")
HIF8_SKIP_NAMES = (
    "adaln",
    "patch_embed",
    "time_embedder",
    "final_layer",
    "pos_embed",
    "proj_in",
    "proj_out",
    "conv_in",
    "conv_out",
)


def _hif8_dtype() -> torch.dtype:
    """Return torch_npu's HiFloat8 dtype (dtype code 290).

    torch_npu is imported lazily so that CUDA CI can import this module.
    """
    import torch_npu

    if not hasattr(torch_npu, "hifloat8"):
        raise RuntimeError(
            "torch_npu has no 'hifloat8' attribute (dtype code 290). "
            "This build/runtime lacks HiF8 dtype — cannot run HiF8 quantization. "
            "Check torch_npu version / CANN runtime (requires CANN 9.2)."
        )
    return torch_npu.hifloat8


def _validated_anchor(anchor: float) -> float:
    """Return the anchor as a float after checking that it is a positive integer.

    The anchor is the largest code value a scale is divided by (``amax / anchor``). The weight
    path uses the float, while ``npu_dynamic_quant`` takes the same value as an integer
    (``dst_type_max``, where 0 means the operator's full-range default), so a fractional or
    non-positive anchor would make the two paths disagree.
    """
    value = float(anchor)
    if not math.isfinite(value) or value <= 0 or not value.is_integer():
        raise ValueError(f"HiF8 anchor must be a positive integer, got {anchor!r}")
    return value


@lru_cache(maxsize=1)
def _validate_hif8_device() -> str:
    """Return the current device name after checking that it can run HiFloat8 per-tensor quantization.

    ``npu_dynamic_quant`` supports HiFloat8 with ``quant_mode="pertensor"`` on Ascend 950PR/950DT
    (Atlas A5) only. Another NPU device is rejected here, before the layers are created, instead of
    failing when the first quantized operation is dispatched. ``_hif8_dtype`` is checked too, so a
    build without the HiFloat8 dtype fails at the same point.
    """
    import torch_npu

    name = str(torch_npu.npu.get_device_name(torch_npu.npu.current_device()))
    if not name.startswith(HIF8_SUPPORTED_SOC_PREFIXES):
        raise NotImplementedError(
            f"HiF8 quantization needs an Ascend 950PR/950DT device (Atlas A5); this device reports {name!r}."
        )
    _hif8_dtype()
    return name


def is_layer_skipped_hif8(prefix: str) -> bool:
    """Allowlist: only the 4 kinds of DiT trunk (transformer.blocks) linears are quantized.

    - Only layers whose prefix contains ``transformer.blocks.N`` match (keeping the text encoder,
      audio/video VAE and other components out)
    - The layer name must be one of HIF8_LINEAR_NAMES (qkv/out/fc1/fc2)
    - Allowlisted layers (adaln/patch/final, ...) are not quantized
    """
    is_dit_trunk = ("transformer.blocks." in prefix) or prefix.startswith("blocks.")
    if not is_dit_trunk:
        return True
    last = prefix.split(".")[-1]
    if last not in HIF8_LINEAR_NAMES:
        return True
    return any(skip in prefix for skip in HIF8_SKIP_NAMES)


def _hif8_scale(x: torch.Tensor, anchor: float = HIF8_ANCHOR) -> torch.Tensor:
    """Per-tensor weight scale = amax / anchor."""
    xf = x.float() if x.device.type == "cpu" else x
    amax = xf.abs().amax()
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax, torch.ones_like(amax))
    return (amax / anchor).float()


def _hif8_encode(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """bf16 [N,K] weight -> HiF8 carrier (uint8), output layout [K,N].

    - The scale must be divided out before quantizing (matching the verified E1: npu_quantize(x/s)
      rather than a bare cast, otherwise the matmul applying the scale again double-scales and the
      numerics collapse, see E4 0.81)
    - The weight is laid out as [N,K] (output, input) in vllm while the matmul x2 needs [K,N],
      hence the transpose + contiguous here.
    """
    import torch_npu

    if scale.dim() == 0:
        scale = scale.reshape(1)
    x_kn = x.t().contiguous()
    h = torch_npu.npu_quantize(x_kn, scale, None, _hif8_dtype())
    return h.view(torch.uint8)


class Hif8OnlineLinearMethod(LinearMethodBase):
    """A5-native HiF8 W8A8 linear: weights are converted to HiF8 at load time, activations are
    quantized per tensor dynamically.

    Mirrors NPUInt8OnlineLinearMethod of int8_config.py (LazyWeightMixin + LinearMethodBase),
    but the weight encoding goes through HiF8 (cast_to_fp8 -> uint8 carrier + scale).
    """

    def __init__(self, quant_config: "DiffusionHif8Config"):
        self.quant_config = quant_config
        self.anchor = getattr(quant_config, "anchor", HIF8_ANCHOR)
        self._already_called_process_weights_after_loading = False

    def create_weights(
        self,
        layer: LinearBase,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Create the weight parameters: only the bf16 weight (with weight_loader) + scale.

        The weight uses the per-partition sizes vLLM passes
        (``input_size_per_partition`` / ``output_partition_sizes``) so that
        ``MergedColumnParallelLinear`` / ``QKVParallelLinear`` loaders TP-shard
        gate/up and q/k/v correctly.

        The HiF8 carrier (uint8) is allocated later in
        ``process_weights_after_loading`` to avoid holding bf16 and uint8 copies
        at once during loading.
        """
        weight = ModelWeightParameter(
            data=torch.empty(sum(output_partition_sizes), input_size_per_partition, dtype=params_dtype),
            input_dim=1,
            output_dim=0,
            weight_loader=extra_weight_attrs.get("weight_loader"),
        )
        weight.requires_grad_(False)
        layer.register_parameter("weight", weight)
        weight_scale = torch.nn.Parameter(
            torch.ones(1, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("weight_scale", weight_scale)

    def process_weights_after_loading(self, layer: Module) -> None:
        """Online bf16 -> HiF8 (uint8 carrier + scale) at load time, then release bf16.

        The hif8 carrier is only allocated here (deferred allocation), so peak memory = full
        bf16 + one layer of uint8.
        """
        if self._already_called_process_weights_after_loading:
            return
        self._already_called_process_weights_after_loading = True

        w = layer.weight.data
        if w.dtype != torch.bfloat16:
            w = w.to(torch.bfloat16)
        scale = _hif8_scale(w, self.anchor)
        hif8 = _hif8_encode(w, scale)
        layer.register_parameter(
            "hif8_weight",
            torch.nn.Parameter(hif8, requires_grad=False),
        )
        layer.weight_scale.data.copy_(scale)
        if getattr(self.quant_config, "drop_bf16_weight", True):
            layer.register_parameter(
                "weight",
                torch.nn.Parameter(torch.empty(0, dtype=torch.bfloat16), requires_grad=False),
            )

    def apply(self, layer: LinearBase, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
        """Per-tensor dynamic activation quantization -> npu_quant_matmul (x1/x2 both hif8).

        The bias is fused into the matmul, which takes it in fp32; adding it afterwards reads and
        writes the whole output a second time.
        """
        import torch_npu

        ori_shape = x.shape
        x = x.reshape(-1, ori_shape[-1])

        hif8_dtype = _hif8_dtype()
        a_q, a_scale = torch_npu.npu_dynamic_quant(
            x,
            smooth_scales=None,
            group_index=None,
            dst_type=hif8_dtype,
            quant_mode="pertensor",
            dst_type_max=int(self.anchor),
        )
        a_q = a_q.contiguous()

        w_scale = layer.weight_scale.float()

        out = torch_npu.npu_quant_matmul(
            a_q,
            layer.hif8_weight,
            w_scale,
            bias=bias.float() if bias is not None else None,
            pertoken_scale=a_scale,
            x1_dtype=hif8_dtype,
            x2_dtype=hif8_dtype,
            output_dtype=torch.bfloat16,
        )
        out = out.reshape(*ori_shape[:-1], -1)
        return out


class DiffusionHif8Config(QuantizationConfig):
    """HiF8 quantization config for the H3 DiT (two-level injection: top-level symlink + inner
    FL2VA config).

    quantization_config: {"transformer": {"method": "hif8"}}
    """

    def __init__(
        self,
        quantization_config: dict[str, Any] | None = None,
        anchor: float = HIF8_ANCHOR,
        drop_bf16_weight: bool = True,
    ) -> None:
        super().__init__()
        self.quantization_config = quantization_config or {
            "transformer": {"method": "hif8"},
        }
        self.anchor = _validated_anchor(anchor)
        self.drop_bf16_weight = drop_bf16_weight

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "hif8"

    @classmethod
    def get_supported_act_dtypes(cls) -> list[torch.dtype]:
        return [torch.bfloat16]

    @classmethod
    def get_min_capability(cls) -> int:
        return 80

    @classmethod
    def get_config_filenames(cls) -> list[str]:
        return []

    def apply_vllm_mapper(self, hf_to_vllm_mapper: "WeightsMapper") -> None:
        """No-op: the layer scope is hard-coded by prefix, so there is no layer list to remap."""

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "DiffusionHif8Config":
        return cls(
            quantization_config=config.get("quantization_config"),
            anchor=config.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=config.get("drop_bf16_weight", True),
        )

    def get_quant_method(self, layer: torch.nn.Module, prefix: str) -> Optional["QuantizeMethodBase"]:
        """Return the quantization method for a layer prefix; allowlisted layers get
        UnquantizedLinearMethod. A quantized layer requires an Ascend 950PR/950DT device, which is
        checked before the method is created.
        """
        if not current_omni_platform.is_npu():
            raise NotImplementedError("The current platform is not supported hif8 online quant.")
        if is_layer_skipped_hif8(prefix):
            return UnquantizedLinearMethod()
        _validate_hif8_device()
        return Hif8OnlineLinearMethod(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quantization_config": self.quantization_config,
            "anchor": self.anchor,
            "drop_bf16_weight": self.drop_bf16_weight,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "DiffusionHif8Config":
        return cls(
            quantization_config=d.get("quantization_config"),
            anchor=d.get("anchor", HIF8_ANCHOR),
            drop_bf16_weight=d.get("drop_bf16_weight", True),
        )
