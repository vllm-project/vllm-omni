# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""W4 groupwise symmetric INT4 online quantization for diffusion transformers.

Deployed as the MAGI-2 "W4A8C8" serving preset. What the hardware actually
executes on 950PR (CANN 9.3, torch_npu 2.10.0.post4, validated eagerly):

  * weights: true INT4 storage (8 values per INT32 via
    ``npu_convert_weight_to_int4pack``) with per-64 BF16 group scales —
    ~1/4 of the BF16 weight memory plus ~3% scale overhead
  * GEMM: fused ``npu_weight_quant_batchmatmul`` dequantizes the int4
    weights on the fly against **BF16 activations**; the SoC rejects the
    kernel's activation-quant (``quant_scale``) input, so the A8 part of
    W4A8 is not fused today (single-GEMM cosine vs BF16 ~0.994)
  * C8 (INT8 KV-cache): diffusion serving recomputes attention every
    denoising step and holds no cross-request KV cache — not applicable
    by design; text_encoder/VAE stages stay BF16 (transformer-only, same
    as mxfp8/int8)

Online mode only, like the existing MAGI-2 int8/mxfp8 methods: the BF16
checkpoint is quantized once at the end of ``load_weights`` (via
``process_quant_weights`` / ``process_weights_after_loading``).

Architecture (mirrors int8_config.py):

  DiffusionW4A8Config            – config + duck-typed get_quant_method routing
  NPUW4A8OnlineLinearMethod      – NPU online: quantize BF16 -> packed int4 at
                                   load time, fused W4 GEMM at forward
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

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
from vllm.model_executor.layers.quantization.utils.quant_utils import (
    is_layer_skipped,
)
from vllm.model_executor.parameter import ModelWeightParameter
from vllm.model_executor.utils import replace_parameter

from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.model_executor.models.utils import WeightsMapper

logger = init_logger(__name__)

# npu_convert_weight_to_int4pack packs 8 int4 values per INT32 along N; the
# GEMM additionally needs a group size in [32, K-1] dividing K. Layers that
# violate either stay in BF16 (a small minority of MAGI-2's widths).
_W4_N_ALIGNMENT = 8


def _w4_shapes_quantizable(in_features: int, out_features: int) -> bool:
    from vllm_omni.quantization.w4a8_ops import _resolve_w4_group_size

    return out_features % _W4_N_ALIGNMENT == 0 and _resolve_w4_group_size(in_features) is not None


def _fell_back_to_unquantized_w4(layer: torch.nn.Module, prefix: str) -> bool:
    """Swap a shape-incompatible layer to BF16 instead of failing the load.

    The int4 packer requires N % 8 == 0 and the kernel requires a group
    size in [32, K-1] dividing K (64 preferred, 32 for narrow layers).
    MAGI-2's production widths satisfy both; tiny test configs and exotic
    shards may not.
    """
    in_features = int(
        getattr(layer, "input_size_per_partition", 0)
        or getattr(layer, "local_in_features", 0)
        or getattr(layer, "in_features", 0)
    )
    out_features = int(
        getattr(layer, "output_size_per_partition", 0)
        or getattr(layer, "local_out_features", 0)
        or getattr(layer, "out_features", 0)
    )
    if _w4_shapes_quantizable(in_features, out_features):
        return False
    logger.warning_once(
        "Keeping %s (%d, %d) unquantized: W4 int4 packing needs N %% 8 == 0 and a valid K group (%%32, in [32, K-1]).",
        prefix,
        out_features,
        in_features,
    )
    layer.quant_method = UnquantizedLinearMethod()
    return True


class DiffusionW4A8Config(QuantizationConfig):
    """W4 groupwise INT4 quantization config for diffusion transformers.

    Online (BF16 checkpoint -> quantize at load time) mode only; the
    serialized-checkpoint mode raises like the other MAGI-2 methods.
    """

    def __init__(
        self,
        is_checkpoint_w4a8_serialized: bool = False,
        ignored_layers: list[str] | None = None,
    ) -> None:
        super().__init__()
        self.is_checkpoint_w4a8_serialized = is_checkpoint_w4a8_serialized
        self.ignored_layers = ignored_layers or []

    @classmethod
    def get_name(cls) -> QuantizationMethods:
        return "w4a8"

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
        if self.ignored_layers:
            self.ignored_layers = hf_to_vllm_mapper.apply_list(self.ignored_layers)

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> DiffusionW4A8Config:
        is_serialized = cls.get_from_keys_or(config, ["is_checkpoint_w4a8_serialized"], False)
        ignored_layers = cls.get_from_keys_or(config, ["ignored_layers"], None)
        if not ignored_layers:
            ignored_layers = cls.get_from_keys_or(config, ["modules_to_not_convert"], None)
        return cls(
            is_checkpoint_w4a8_serialized=is_serialized,
            ignored_layers=ignored_layers,
        )

    def get_quant_method(
        self,
        layer: torch.nn.Module,
        prefix: str,
    ) -> QuantizeMethodBase | None:
        # Duck-typed extension point: model-owned linear layers that are not
        # vLLM ``LinearBase`` subclasses (e.g. MAGI-2's Magi2GroupedLinear)
        # opt in through this class attribute. They build their own 2-D
        # ``(N, K)`` BF16 weight and reuse the W4 online method contract.
        if getattr(layer, "accepts_diffusion_w4a8_quant", False):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            if self.is_checkpoint_w4a8_serialized:
                raise NotImplementedError(
                    "Model-owned grouped W4 layers (e.g. MAGI-2) currently support "
                    "online mode only (is_checkpoint_w4a8_serialized=True checkpoints "
                    "are not wired up yet)."
                )
            if not current_omni_platform.is_npu():
                raise NotImplementedError(
                    "Model-owned grouped W4 layers (e.g. MAGI-2) are only supported "
                    "on Ascend NPU; the int4 pack/GEMM kernels require torch_npu."
                )
            in_features = getattr(layer, "local_in_features", layer.in_features)
            out_features = getattr(layer, "local_out_features", layer.out_features)
            if not _w4_shapes_quantizable(in_features, out_features):
                logger.warning_once(
                    "Keeping %s unquantized: W4 needs out %% 8 == 0 and a valid K group (N=%d, K=%d).",
                    prefix,
                    out_features,
                    in_features,
                )
                return UnquantizedLinearMethod()
            return NPUW4A8OnlineLinearMethod(self)
        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix=prefix,
                ignored_layers=self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            if self.is_checkpoint_w4a8_serialized:
                raise NotImplementedError("W4 serialized checkpoints are not wired up yet (online mode only).")
            if not current_omni_platform.is_npu():
                raise NotImplementedError("The current platform does not support W4 online quant.")
            if _fell_back_to_unquantized_w4(layer, prefix):
                return layer.quant_method
            return NPUW4A8OnlineLinearMethod(self)
        return None


class NPUW4A8OnlineLinearMethod(LinearMethodBase):
    """NPU W4 online linear method: BF16 checkpoint -> packed int4 at load.

    Layer contract after ``process_weights_after_loading``:

      weight      : (K, N // 8) INT32 — int4x8 packed GEMM operand (K-major)
      weight_scale: (K // 64, N) BF16 — per-group dequant scales

    ``apply`` flattens (B, S, K) activations, runs the fused W4 GEMM with
    BF16 activations (see module docstring for the SoC A8 caveat) and
    restores the input shape.
    """

    def __init__(self, quant_config: DiffusionW4A8Config) -> None:
        self.quant_config = quant_config
        self.out_dtype = torch.get_default_dtype()

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        # Online mode: keep the plain BF16 (N, K) parameter path — the
        # weight is quantized in process_weights_after_loading. Model-owned
        # grouped linears (Magi2GroupedLinear) never call this; they carry
        # their own weight and hand it to process_weights_after_loading.
        output_size_per_partition = sum(output_partition_sizes)
        weight_loader = extra_weight_attrs.get("weight_loader")
        layer.logical_widths = output_partition_sizes
        layer.input_size_per_partition = input_size_per_partition
        layer.output_size_per_partition = output_size_per_partition
        layer.orig_dtype = params_dtype
        layer.weight_block_size = None
        layer.register_parameter(
            "weight",
            ModelWeightParameter(
                data=torch.empty(
                    output_size_per_partition,
                    input_size_per_partition,
                    dtype=params_dtype,
                ),
                input_dim=1,
                output_dim=0,
                weight_loader=weight_loader,
            ),
        )

    def process_weights_after_loading(self, layer: Module) -> None:
        if getattr(layer, "_already_called_process_weights_after_loading", False):
            return

        from vllm_omni.quantization.w4a8_ops import npu_w4_pack_weight

        packed, scale = npu_w4_pack_weight(layer.weight.data)
        replace_parameter(layer, "weight", torch.nn.Parameter(packed, requires_grad=False))
        replace_parameter(layer, "weight_scale", torch.nn.Parameter(scale, requires_grad=False))
        layer._already_called_process_weights_after_loading = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        from vllm_omni.quantization.w4a8_ops import npu_w4_quant_matmul

        ori_shape = x.shape
        output = npu_w4_quant_matmul(
            x.reshape(-1, ori_shape[-1]),
            None,
            layer.weight,
            layer.weight_scale,
            output_dtype=self.out_dtype if self.out_dtype != torch.float32 else x.dtype,
            bias=bias,
        )
        return output.reshape(*ori_shape[:-1], -1)


__all__ = ["DiffusionW4A8Config", "NPUW4A8OnlineLinearMethod"]
