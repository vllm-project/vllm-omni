# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Startup contracts, independent of attention assignments and model names."""

from dataclasses import dataclass


@dataclass(frozen=True)
class MethodCapabilities:
    local_execution: bool
    uses_request_context: bool = False

    def validate_strategy(self):
        if not self.local_execution or self.uses_request_context:
            raise ValueError("Attention method does not declare immutable local execution")


def validate_strategy_attention(spec, provider):
    """Validate the selected executor, without inheriting a dense provider's sparse support."""
    from vllm_omni.diffusion.data import BlockSparseAttentionSpec

    if isinstance(spec, BlockSparseAttentionSpec):
        from vllm_omni.diffusion.attention.block_sparse import BlockSparseBackend

        backend = BlockSparseBackend
    else:
        backend = provider
    capabilities = backend.strategy_capabilities
    if capabilities is None:
        raise ValueError(f"{backend.__name__} has no attention strategy execution contract")
    capabilities.validate_strategy()
    if not isinstance(spec, BlockSparseAttentionSpec):
        backend.validate_strategy_preset(spec)


@dataclass(frozen=True)
class StrategyModelSupport:
    """Declared by a transformer implementing explicit operation/layout dispatch."""

    prepares_inputs: bool = False
    ulysses: bool = False
    ring: bool = False
    tensor_parallel: bool = False


@dataclass(frozen=True)
class AttentionExecutionEnvironment:
    """Bound once from execution configuration, not inferred from an active layout."""

    strategy_enabled: bool = False
    host_prepared: bool = False
    ulysses_degree: int = 1
    ring_degree: int = 1

    @property
    def single_device_strategy(self) -> bool:
        """Whether strategy execution bypasses sequence-parallel coordination."""
        return self.strategy_enabled and self.ulysses_degree == self.ring_degree == 1

    @classmethod
    def for_model(cls, config, support):
        validate_strategy_parallel(config)
        parallel = getattr(config, "parallel_config", None)
        degree = getattr(parallel, "ulysses_degree", 1)
        if degree > 1 and not support.ulysses:
            raise ValueError("This model does not declare Ulysses attention strategy support")
        ring = getattr(parallel, "ring_degree", 1)
        tp = getattr(parallel, "tensor_parallel_size", 1)
        if tp > 1 and not support.tensor_parallel:
            raise ValueError("This model does not declare tensor-parallel attention strategy support")
        if ring > 1 and not support.ring:
            raise ValueError("This model does not declare Ring attention strategy support")
        return cls(
            strategy_enabled=True,
            host_prepared=support.prepares_inputs,
            ulysses_degree=degree,
            ring_degree=ring,
        )


def validate_strategy_parallel(config):
    """Admit pure TP or single-device, strict Ulysses, or pure Ring execution per CFG branch.

    CFG-parallel ranks each run one complete guidance branch with the same
    denoising schedule and exchange only the final noise predictions. Layout
    selection uses the logical step, block selection is rank-local, and Ulysses
    collectives use the per-branch Ulysses group, so attention strategies need
    no coordination across CFG ranks.
    """
    from vllm_omni.diffusion.offloader.config import OffloadStrategy, resolve_offload_strategy

    parallel = getattr(config, "parallel_config", None)
    degree = getattr(parallel, "ulysses_degree", 1) or 1
    ring = getattr(parallel, "ring_degree", 1) or 1
    sp = degree * ring
    tp = getattr(parallel, "tensor_parallel_size", 1) or 1
    cfg = getattr(parallel, "cfg_parallel_size", 1) or 1
    world = sp * tp * cfg
    if tp > 1 and (sp != 1 or cfg != 1):
        raise ValueError("Tensor-parallel attention strategies require pure TP")
    if (
        (degree > 1 and ring > 1)
        or getattr(config, "num_gpus", world) != world
        or (getattr(parallel, "world_size", world) or world) != world
        or (getattr(parallel, "sequence_parallel_size", sp) or sp) != sp
        or any(
            (getattr(parallel, name, 1) or 1) != 1
            for name in (
                "allgather_degree",
                "pipeline_parallel_size",
                "data_parallel_size",
            )
        )
        or getattr(parallel, "use_hsdp", False)
        or resolve_offload_strategy(config) is OffloadStrategy.DISTRIBUTED_LAYER_WISE
    ):
        raise ValueError(
            "Attention strategies require pure TP, or single-device, pure Ring, or strict Ulysses per CFG branch"
        )
    if degree > 1:
        if getattr(parallel, "ulysses_mode", "strict") != "strict":
            raise ValueError("Attention strategies currently require strict Ulysses mode")
        if (
            not getattr(config, "enforce_eager", False)
            and getattr(config, "diffusion_compile_granularity", "full") != "regional"
        ):
            raise ValueError("Ulysses attention strategies require regional compilation or eager execution")


DEFAULT_ATTENTION_EXECUTION = AttentionExecutionEnvironment()


def bind_attention_execution(model, environment):
    """Bind one immutable environment to participating modules before compilation."""
    for module in model.modules():
        if module is model or hasattr(module, "attention_execution"):
            module.attention_execution = environment
