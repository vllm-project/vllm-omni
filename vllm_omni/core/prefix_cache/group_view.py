# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""KV-cache group access for the omni prefix cache.

The sole path through which the prefix cache interprets vLLM KV-cache group
configuration and derives per-step slot mappings. Group-spec rejection
happens at kv-cache init via ``check_prefix_cache_kv_groups``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, cast

import numpy as np
import torch

from vllm_omni.core.prefix_cache.interface import ModelCachePolicy, OmniPrefixCacheUnmatchError, PrefixCacheConfig


class BlockLedgerGroupView:
    """View for Model Runner V2, whose block table has no host copy.

    Block ids come from the adapter's per-request ledger (built from the
    scheduler output it already translates); positions and batch order from
    the ``InputBatch`` bound for the step being saved. Nothing is read back
    from the device and the runner's ``BlockTables`` is not touched.
    """

    def __init__(self, adapter: Any, block_size: int):
        self._adapter = adapter
        self.block_size = block_size
        self._input_batch: Any = None

    def bind(self, input_batch: Any) -> None:
        self._input_batch = input_batch

    def _batch(self) -> Any:
        if self._input_batch is None:
            raise OmniPrefixCacheUnmatchError("prefix-cache block ledger has no bound input batch")
        return self._input_batch

    def batch_req_ids(self) -> list[str]:
        batch = self._batch()
        return list(batch.req_ids[: batch.num_reqs])

    def step_slots_cpu(self, req_ids: list[str], num_scheduled: dict[str, int]) -> torch.Tensor:
        batch = self._batch()
        row_of = {req_id: row for row, req_id in enumerate(batch.req_ids[: batch.num_reqs])}
        bs = self.block_size
        parts: list[np.ndarray] = []
        for req_id in req_ids:
            count = int(num_scheduled.get(req_id, 0))
            if count <= 0:
                continue
            row = row_of.get(req_id)
            if row is None or int(batch.num_scheduled_tokens[row]) != count:
                raise OmniPrefixCacheUnmatchError(
                    f"req {req_id}: scheduled {count} tokens, bound input batch disagrees"
                )
            blocks = self._adapter.block_ids(req_id)
            pos = np.arange(count, dtype=np.int64) + int(batch.num_computed_tokens_np[row])
            idx = pos // bs
            if int(idx[-1]) >= len(blocks):
                raise OmniPrefixCacheUnmatchError(
                    f"req {req_id}: position {int(pos[-1])} lies past its {len(blocks)} recorded blocks"
                )
            parts.append(np.asarray(blocks, dtype=np.int64)[idx] * bs + pos % bs)
        if not parts:
            return torch.empty((0,), dtype=torch.long)
        return torch.from_numpy(np.concatenate(parts))


def check_prefix_cache_layout(*, block_sizes: list[int], block_size: int, dcp_size: int) -> None:
    """Reject layouts the block ledger cannot mirror.

    MRv2 block tables hold allocator block ids and its slot mapping uses the
    allocator block size; kernel-block splitting stays inside attention
    metadata, so only DCP striping and a size mismatch need refusing.
    """
    if dcp_size != 1:
        raise OmniPrefixCacheUnmatchError(
            f"omni prefix caching does not support decode context parallel (dcp_world_size={dcp_size}); "
            "disable enable_prefix_caching"
        )
    if not block_sizes or int(block_sizes[0]) != int(block_size):
        raise OmniPrefixCacheUnmatchError(
            f"omni prefix caching block_size {block_size} does not match the kv-cache block table ({block_sizes})"
        )


def check_prefix_cache_kv_groups(kv_cache_groups: Iterable[Any] | None) -> None:
    """Reject hybrid / multi-group models at kv-cache init, not first step.

    Only needs ``kv_cache_config.kv_cache_groups``. ``AttentionSpec`` /
    ``FullAttentionManager`` are imported here so ``tests/core`` can load
    this module without vllm.
    """
    groups = list(cast(Iterable[object], kv_cache_groups or ()))
    if len(groups) != 1:
        raise OmniPrefixCacheUnmatchError(
            "omni prefix caching requires a single full-attention kv-cache group; "
            f"found {len(groups)}. disable enable_prefix_caching for this model"
        )
    from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager
    from vllm.v1.kv_cache_interface import AttentionSpec

    group = groups[0]
    # Upstream #61452 moved the group's specs into ``KVCacheGroup.kv_cache_specs``
    # and manager selection into ``manager_config``; hand-built groups and test
    # fakes may still carry the pre-refactor scalar ``kv_cache_spec``.
    specs = getattr(group, "kv_cache_specs", None)
    if specs is None:
        spec = getattr(group, "kv_cache_spec", None)
        specs = {"layer": spec} if spec is not None else {}
    manager_config = getattr(group, "manager_config", None)
    if manager_config is not None and manager_config.manager_cls is not FullAttentionManager:
        raise OmniPrefixCacheUnmatchError(
            "omni prefix caching requires a single full-attention kv-cache group; "
            f"found {manager_config.manager_cls.__name__}. disable enable_prefix_caching for this model"
        )
    specs = dict(cast(Iterable[tuple[str, object]], specs.items()))
    windowed = [spec for spec in specs.values() if getattr(spec, "sliding_window", None) is not None]
    if windowed or not all(isinstance(spec, AttentionSpec) for spec in specs.values()):
        spec = next(iter(specs.values()), None)
        raise OmniPrefixCacheUnmatchError(
            "omni prefix caching requires a single full-attention kv-cache group; "
            f"found {type(spec).__name__}. disable enable_prefix_caching for this model"
        )


def check_prefix_cache_kv_transfer(kv_transfer_config: object) -> None:
    """Reject kv_consumer / kv_both stages.

    KV loaded from a producer also shows up as ``num_computed_tokens``; the
    manager would read it as a local hit with no rows behind it.
    """
    from vllm_omni.distributed.kv_transfer.mooncake.config import is_omni_mooncake_connector

    if is_omni_mooncake_connector(kv_transfer_config):
        return
    if kv_transfer_config is not None and getattr(kv_transfer_config, "is_kv_consumer", False):
        raise OmniPrefixCacheUnmatchError(
            "omni prefix caching cannot tell locally cached tokens from KV received "
            "through a KV connector; disable enable_prefix_caching on kv_consumer / "
            "kv_both stages"
        )


def check_prefix_cache_token_accounting(cache_config: object, speculative_config: object) -> None:
    """Reject configs where ``num_computed_tokens`` stops meaning "first
    scheduled position, block aligned".

    Speculative decoding: with async scheduling vLLM keeps
    ``num_computed_tokens_cpu`` optimistic (all drafts accepted) during the
    forward and corrects it after; ``step_slots_cpu`` would read the
    uncorrected value and mirror rows at the wrong slots. Refused as a
    whole until that path is verified. ``prefix_match_unit`` smaller than
    the block enables sub-block hits, which the hit registry rejects as
    unaligned on the first hit; refuse at init instead.
    """
    if speculative_config is not None:
        raise OmniPrefixCacheUnmatchError(
            "omni prefix caching is not supported together with speculative decoding; "
            "disable enable_prefix_caching on this stage"
        )
    unit = getattr(cache_config, "prefix_match_unit", None)
    block_size = getattr(cache_config, "block_size", None)
    if unit is not None and block_size is not None and int(unit) != int(block_size):
        raise OmniPrefixCacheUnmatchError(
            f"omni prefix caching requires block-aligned hits; prefix_match_unit={unit} with block_size={block_size} "
            "enables sub-block hits. Unset prefix_match_unit or disable enable_prefix_caching"
        )


def stage_prefix_cache_config(
    *,
    kv_cache_config: object,
    cache_config: object,
    kv_transfer_config: object,
    scheduler_config: object,
    model_config: object,
    is_pooling_model: bool,
    speculative_config: object = None,
    model_cache_policy: ModelCachePolicy = ModelCachePolicy(),
) -> PrefixCacheConfig | None:
    """Runner-side gate shared by the GPU and NPU model runners.

    Returns None when the stage does not run an omni prefix cache
    (``enable_prefix_caching`` off, a pooling stage that never saves, or
    an explicit native-KV-only model). Native-only stages leave native KV
    cache configuration and its validation untouched.
    Otherwise refuses kv_consumer / kv_both, speculative decoding,
    sub-block matching and hybrid kv groups, then sizes the config from
    the scheduler. One place so a platform runner cannot silently skip a
    refusal the other one has.
    """
    if not getattr(cache_config, "enable_prefix_caching", False) or is_pooling_model:
        return None
    if model_cache_policy.native_kv_cache_only:
        return None
    check_prefix_cache_kv_transfer(kv_transfer_config)
    check_prefix_cache_token_accounting(cache_config, speculative_config)
    check_prefix_cache_kv_groups(getattr(kv_cache_config, "kv_cache_groups", None))
    return PrefixCacheConfig.from_vllm_config(
        num_blocks=kv_cache_config.num_blocks,  # type: ignore[attr-defined]
        block_size=cache_config.block_size,  # type: ignore[attr-defined]
        scheduler_config=scheduler_config,
        model_config=model_config,
    )


# Preserve imports for external runners using the previous public names.
MRv2FullAttentionGroupView = BlockLedgerGroupView
check_mrv2_prefix_cache_layout = check_prefix_cache_layout
