# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Format-agnostic schedule state, linear discovery, and dispatch."""

from __future__ import annotations

from collections import Counter
from typing import Literal

import torch
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe import UnquantizedFusedMoEMethod
from vllm.model_executor.layers.linear import LinearBase, LinearMethodBase
from vllm.model_executor.models.utils import PPMissingLayer

from .config import Cosmos3MixedPrecisionConfig
from .moe import RecordedMoE, ensure_supported_moe_method, install_moe_dispatch
from .strategy import (
    Cosmos3PrecisionStrategy,
    Fp8W8A8W8A16Strategy,
    Int8W8A8W8A16Strategy,
    Nvfp4W4A4W4A16Strategy,
)

logger = init_logger(__name__)

PrecisionPath = Literal["reasoner", "generation"]
_STRATEGIES: tuple[Cosmos3PrecisionStrategy, ...] = (
    Fp8W8A8W8A16Strategy(),
    Int8W8A8W8A16Strategy(),
    Nvfp4W4A4W4A16Strategy(),
)


def _strategy_for(method: object | None) -> Cosmos3PrecisionStrategy | None:
    return next((strategy for strategy in _STRATEGIES if strategy.accepts(method)), None)


class Cosmos3MixedPrecisionLinearMethod(LinearMethodBase):
    """Dispatch between a checkpoint-native method and dense A16."""

    def __init__(
        self,
        base_method: LinearMethodBase,
        strategy: Cosmos3PrecisionStrategy,
        runtime: Cosmos3MixedPrecisionRuntime,
        module_name: str,
        path: PrecisionPath,
    ) -> None:
        self.base_method = base_method
        self.strategy = strategy
        self.runtime = runtime
        self.module_name = module_name
        self.path = path

    def get_base_quant_method(self) -> LinearMethodBase:
        """Expose the storage/backend method while retaining MAPS dispatch."""
        return self.base_method

    def create_weights(self, *args, **kwargs) -> None:
        self.base_method.create_weights(*args, **kwargs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.strategy.validate_before_processing(
            self.base_method,
            layer,
            self.module_name,
        )
        self.base_method.process_weights_after_loading(layer)
        self.strategy.validate_after_processing(layer, self.module_name)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self.runtime.use_high_precision(self.path):
            return self.strategy.apply_native(self.base_method, layer, x, bias)
        return self.strategy.apply_high(layer, x, bias)


class Cosmos3MixedPrecisionRuntime:
    """Own one transformer's schedule state and wrapped layer inventory."""

    def __init__(self, config: Cosmos3MixedPrecisionConfig) -> None:
        self.config = config
        self.routed_experts: list[RecordedMoE] = []
        # TODO: Make this request-local before Cosmos3 supports interleaved
        # denoising requests on one transformer instance.
        self._generation_high_precision = False

    def install(self, transformer: torch.nn.Module) -> None:
        components: dict[PrecisionPath, torch.nn.Module] = {
            "generation": transformer.gen_layers,
        }
        # Under pipeline parallelism the UND reasoner lives only on the first
        # stage; later stages hold a PPMissingLayer placeholder without layers.
        if self.config.reasoner == "a16" and not isinstance(transformer.language_model, PPMissingLayer):
            components["reasoner"] = transformer.language_model.layers

        wrapped_counts: Counter[str] = Counter()
        for path, component in components.items():
            for local_name, layer in component.named_modules():
                if not isinstance(layer, LinearBase):
                    continue
                base_method = getattr(layer, "quant_method", None)
                strategy = _strategy_for(base_method)
                if strategy is None:
                    continue
                module_name = getattr(layer, "prefix", None) or f"{path}.{local_name}"
                layer.quant_method = Cosmos3MixedPrecisionLinearMethod(
                    base_method,
                    strategy,
                    self,
                    module_name,
                    path,
                )
                wrapped_counts[strategy.format_name] += 1

        for path, component in components.items():
            for local_name, module in component.named_modules():
                routed_experts = getattr(module, "routed_experts", None)
                if not isinstance(routed_experts, torch.nn.Module):
                    continue
                base_method = routed_experts.quant_method
                if isinstance(base_method, UnquantizedFusedMoEMethod):
                    continue
                module_name = getattr(routed_experts, "layer_name", None) or f"{path}.{local_name}.routed_experts"
                ensure_supported_moe_method(base_method, module_name)
                install_moe_dispatch(base_method, self, path, module_name)
                self.routed_experts.append(RecordedMoE(routed_experts, base_method, module_name, path))

        if not wrapped_counts and not self.routed_experts:
            raise ValueError(
                "Cosmos3 mixed precision found no compatible FP8 or NVFP4 ModelOpt linears, serialized INT8 linears, "
                "or FP8 routed experts"
            )

        logger.info(
            "Cosmos3 mixed precision wrapped linears: fp8=%d, int8=%d, nvfp4=%d",
            wrapped_counts["fp8"],
            wrapped_counts["int8"],
            wrapped_counts["nvfp4"],
        )

    @property
    def has_routed_experts(self) -> bool:
        return bool(self.routed_experts)

    def use_high_precision(self, path: PrecisionPath) -> bool:
        return self.config.reasoner == "a16" if path == "reasoner" else self._generation_high_precision

    def set_step(self, step_index: int, num_steps: int) -> None:
        for record in self.routed_experts:
            if record.routed_experts.quant_method is not record.base_method:
                raise RuntimeError(
                    f"Cosmos3 mixed precision lost control of {record.module_name}: its routed-expert quant method "
                    "was replaced (e.g. by the LoRA MoE wrapper)"
                )
        self._generation_high_precision = self.config.use_high_precision(step_index, num_steps)

    def reset(self) -> None:
        self._generation_high_precision = False
