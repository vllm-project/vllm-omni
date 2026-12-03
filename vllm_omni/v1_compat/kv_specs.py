# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Spec-level sliding window, vendored from upstream vLLM.

Upstream removed ``SlidingWindowSpec`` from ``vllm.v1.kv_cache_interface``
when the allocation policy moved out of ``KVCacheSpec`` (upstream #61452,
present at pin eff4de9be3); window reach now lives in the manager config.
Omni's chunk-window / duplex-window stacks
(``vllm_omni.experimental.ar_diffusion.kv_cache.paged``,
``minicpmo_4_5.duplex.window_kv``) are spec-driven: they read
``spec.sliding_window`` and the spec-level admission/retention helpers, so
the class is vendored from the last revision that shipped it.

Origin: vllm/v1/kv_cache_interface.py @ 62d4bc3c7e (vLLM v0.34.0),
``class SlidingWindowSpec``; ``FullAttentionSpec`` is vendored from the same
revision (upstream folded it into ``AttentionSpec`` at the same #61452
change). Deviations: none (both subclass the pin's ``AttentionSpec``, which
kept the shared geometry fields).
"""

from dataclasses import dataclass

from vllm.config import VllmConfig
from vllm.utils.math_utils import cdiv
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheSpec,
    KVCacheSpecKind,
    MambaSpec,
    ManagerConfig,
    MLAAttentionSpec,
)


@dataclass(frozen=True, kw_only=True)
class FullAttentionSpec(AttentionSpec):
    """Verbatim from the retired ``vllm.v1.kv_cache_interface`` (@ 62d4bc3c7e).

    When hybrid allocator is disabled and the model contains both full
    attention layers and sliding window attention layers, sliding
    window attention are regarded as full attention in KV cache manager
    (blocks are allocated for all tokens), while computed as sliding window
    attention in model runner.
    In this case, we use FullAttentionSpec and record the sliding window size.
    """

    sliding_window: int | None = None
    """
    Default to None for not using sliding window attention.
    """

    attention_chunk_size: int | None = None

    non_causal: bool = False
    """
    Whether the layer attends non-causally (e.g. Prefix LM). Carried on the
    spec so the engine core, which collects specs from all workers before the
    scheduler is built, can adjust scheduling policy (chunked prefill / prefix
    caching) regardless of tensor-parallel layout. It does not affect the KV
    cache layout itself.
    """

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        max_model_len = vllm_config.model_config.max_model_len
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        if self.dcp_sharded and dcp_world_size > 1:
            max_model_len = cdiv(max_model_len, dcp_world_size)
        return cdiv(max_model_len, self.block_size) * self.page_size_bytes

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        """Verbatim from the retired ``AttentionSpec`` base (@ 62d4bc3c7e).

        The pin's ``AttentionSpec`` dropped the helper when allocation moved
        to ``KVCacheGroup``; flat-group consumers (and the vendored
        ``KVCacheGroupSpec``) still derive capacities from the spec.
        """
        parallel_config = vllm_config.parallel_config
        kv_shard_count = parallel_config.decode_context_parallel_size if self.dcp_sharded else 1
        return cdiv(max_len, self.block_size * kv_shard_count)


@dataclass(frozen=True, kw_only=True)
class SlidingWindowSpec(AttentionSpec):
    sliding_window: int
    # The trailing edge of the window is extended by ``extra_retained_tokens``
    # so that those extra trailing tokens' blocks are retained (but not
    # attended). This is needed for multi-module spec decoding which can
    # re-prefill the last num_spec_prefill_tokens - 1 tokens from the end
    # of the sequence, and thus needs to delay freeing/caching of blocks.
    extra_retained_tokens: int = 0

    @property
    def num_retained_tokens(self) -> int:
        """Tokens below a request's first scheduled position that must stay
        readable. The worker nulls a step's block-table entries wholly below
        that many tokens.
        """
        return self.sliding_window - 1 + self.extra_retained_tokens

    def max_admission_blocks_per_request(self, max_in_flight_tokens: int, max_model_len: int) -> int:
        """Per-request admission cap, in blocks.

        Single source of truth for both startup pool sizing
        (`max_memory_usage_bytes`) and the runtime admission gate. Per-request
        real-held blocks plateau at this bound because
        `SlidingWindowManager.remove_skipped_blocks` runs from `allocate_slots`
        before each chunk's `get_num_blocks_to_allocate`.

        `max_in_flight_tokens` is the max tokens scheduled but not yet settled
        (one batch per concurrent step); see `VllmConfig.max_in_flight_tokens`.
        """
        # During chunked prefill, we hold KV for the last `sliding_window-1`
        # computed tokens plus the in-flight tokens (frees happen on the
        # processed-token basis); never more than `max_model_len`. An additional
        # `extra_retained_tokens` trailing tokens are kept alive below the
        # window for multi-module spec decoding, and must be accounted here too.
        num_tokens = min(
            self.sliding_window - 1 + self.extra_retained_tokens + max_in_flight_tokens,
            max_model_len,
        )
        # +1 because the sliding window may not start from the beginning of
        # the block. E.g. block size 4 and num_token 4 needs two blocks
        # [XXCD][EF] to store the 6-token window [CDEF].
        return cdiv(num_tokens, self.block_size) + 1

    def max_memory_usage_bytes(self, vllm_config: VllmConfig) -> int:
        assert not self.dcp_sharded or vllm_config.parallel_config.decode_context_parallel_size == 1, (
            "DCP not support sliding window."
        )
        max_blocks = self.max_admission_blocks_per_request(
            max_in_flight_tokens=vllm_config.max_in_flight_tokens,
            max_model_len=vllm_config.model_config.max_model_len,
        )
        return max_blocks * self.page_size_bytes

    def is_uniform_with_collection(self, kv_cache_specs: dict[str, KVCacheSpec]) -> bool:
        return all(
            isinstance(spec, SlidingWindowSpec) and spec.sliding_window == self.sliding_window
            for spec in kv_cache_specs.values()
        )


@dataclass
class KVCacheGroupSpec:
    """A group of layers sharing one KV cache block table (pre-#61452 shape).

    Origin: vllm/v1/kv_cache_interface.py @ 62d4bc3c7e (vLLM v0.34.0),
    ``class KVCacheGroupSpec``. The pin replaced it with ``KVCacheGroup``
    (spec dict + ``ManagerConfig``); omni's ar-diffusion experimental stack
    still constructs the flat group-spec shape. Deviations: none, plus the
    pin-style accessors ``block_size`` / ``max_num_blocks_per_req`` so the
    same consumers can read either group shape.
    """

    # The names of model layers in this group
    layer_names: list[str]
    # The KV cache spec of this manager layer
    kv_cache_spec: KVCacheSpec
    # Whether this group holds draft layers and takes the EAGLE last-block drop.
    is_eagle_group: bool = False
    # Host groups use the dedicated HiSparse pool; others share the device pool.
    host_resident: bool = False
    # Whether this group is part of the externally transferable KV state.
    enable_kv_transfer: bool = True

    @property
    def block_size(self) -> int:
        """Tokens per block, as the pin's ``KVCacheGroup`` exposes it."""
        return self.kv_cache_spec.block_size

    @property
    def dcp_sharded(self) -> bool:
        """DCP sharding, as the pin's ``KVCacheGroup`` exposes it."""
        return getattr(self.kv_cache_spec, "dcp_sharded", False)

    @property
    def kv_cache_specs(self) -> dict[str, KVCacheSpec]:
        """Per-layer spec mapping, as the pin's ``KVCacheGroup`` exposes it.

        The flat group is uniform by construction (one spec for every layer
        name), so the mapping repeats the single spec.
        """
        return {name: self.kv_cache_spec for name in self.layer_names}

    @property
    def distinct_specs(self) -> tuple[KVCacheSpec, ...]:
        """The group's distinct specs, as the pin's ``KVCacheGroup`` exposes it."""
        return (self.kv_cache_spec,)

    @property
    def unprojected_specs(self) -> tuple[KVCacheSpec, ...]:
        """No pipeline projection on the flat shape."""
        return ()

    @property
    def manager_config(self):  # -> vllm ManagerConfig
        """Allocation policy, as the pin's ``KVCacheGroup`` exposes it.

        Resolved through the vendored registry when the spec registered a
        manager; otherwise the default pairing mirrors the diffusion planning
        entry: a compat ``SlidingWindowSpec`` keeps its window manager,
        everything else is allocated as full attention.
        """
        from vllm.v1.core.single_type_kv_cache_manager import (
            FullAttentionManager,
            SlidingWindowManager,
        )

        from vllm_omni.v1_compat.kv_cache_spec_registry import KVCacheSpecRegistry

        manager_cls = KVCacheSpecRegistry.get_manager_class(self.kv_cache_spec)
        if manager_cls is None:
            manager_cls = (
                SlidingWindowManager if isinstance(self.kv_cache_spec, SlidingWindowSpec) else FullAttentionManager
            )
        params: dict[str, object] = {}
        if "sliding_window" in getattr(manager_cls.Params, "__annotations__", {}):
            params["sliding_window"] = getattr(self.kv_cache_spec, "sliding_window", None)
        return ManagerConfig(manager_cls, manager_cls.Params(**params))

    @property
    def manager_cls(self):
        """The resolved manager class, as the pin's ``KVCacheGroup`` exposes."""
        return self.manager_config.manager_cls

    def max_num_blocks_per_req(self, vllm_config: VllmConfig, max_len: int) -> int:
        """Per-request block capacity, as the pin's ``KVCacheGroup`` exposes it."""
        return self.kv_cache_spec.max_num_blocks_per_req(vllm_config, max_len)


def get_kv_cache_spec_kind(kv_cache_spec: KVCacheSpec) -> KVCacheSpecKind:
    """Classify a KV cache spec, vendored from upstream vLLM.

    Origin: vllm/v1/kv_cache_interface.py @ 62d4bc3c7e (vLLM v0.34.0),
    ``get_kv_cache_spec_kind``. Upstream #61452 retired the helper together
    with the spec classes it dispatched on. Deviations: the retired classes
    (``UniformTypeKVCacheSpecs``, ``SinkFullAttentionSpec``,
    ``SlidingWindowMLASpec``, ``ChunkedLocalAttentionSpec``,
    ``EncoderOnlyAttentionSpec``, ``CrossAttentionSpec``) have no
    counterpart at the pin, so their branches are dropped. Cross attention
    is now a manager-level distinction (`CrossAttentionManager`) that a
    spec-only helper cannot see; no omni consumer switches on
    ``KVCacheSpecKind.CROSS_ATTENTION``.
    """
    # Keep subclass checks before base classes so specialized specs keep their
    # more precise kind.
    if isinstance(kv_cache_spec, MLAAttentionSpec):
        return KVCacheSpecKind.MLA_ATTENTION
    if isinstance(kv_cache_spec, SlidingWindowSpec):
        return KVCacheSpecKind.SLIDING_WINDOW
    if isinstance(kv_cache_spec, MambaSpec):
        return KVCacheSpecKind.MAMBA
    if isinstance(kv_cache_spec, AttentionSpec):
        return KVCacheSpecKind.FULL_ATTENTION
    return KVCacheSpecKind.UNKNOWN
