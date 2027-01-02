# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# Adapted from: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/distributed/parallel_state.py
# Copyright 2023 The vLLM team.
# Adapted from
# https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/parallel_state.py
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
# Copyright 2024 xDiT team.
# Adapted from
# https://github.com/xdit-project/xDiT/blob/main/xfuser/core/distributed/utils.py
# https://github.com/vllm-project/vllm/blob/main/vllm/distributed/parallel_state.py
# Copyright 2023 The vLLM team.
# Copyright (c) 2022, NVIDIA CORPORATION. All rights reserved.
"""vLLM-Omni distributed state.

It takes over the control of the distributed environment from PyTorch.
The typical workflow is:

- call `init_distributed_environment` to initialize the distributed environment.
- call `initialize_model_parallel` or `ensure_model_parallel_initialized` to
 initialize the model parallel groups.

- any code dealing with the distributed stuff

- call `destroy_model_parallel` to destroy the model parallel groups.
- call `destroy_distributed_environment` to destroy the distributed environment.

If you only need to use the distributed environment without model parallelism,
 you can skip the model parallel initialization and destruction steps.
"""

import inspect
import sys
from math import prod

import torch
import torch.distributed
import vllm.distributed.parallel_state as vllm_parallel_state
from vllm.logger import init_logger

from vllm_omni.diffusion import envs
from vllm_omni.diffusion.forward_context import get_forward_context
from vllm_omni.platforms import current_omni_platform

from .group_coordinator import (
    GroupCoordinator,
    PipelineGroupCoordinator,
    SequenceParallelGroupCoordinator,
)

env_info = envs.PACKAGES_CHECKER.get_packages_info()

HAS_FLASH_ATTN = env_info["has_flash_attn"]

logger = init_logger(__name__)


_WORLD: GroupCoordinator | None = None
# get _TP&_EP from vllm.distributed.parallel_state
_SP: SequenceParallelGroupCoordinator | None = None
_PP: PipelineGroupCoordinator | None = None
_CFG: GroupCoordinator | None = None
_DP: GroupCoordinator | None = None
_FS: GroupCoordinator | None = None  # Fully Sharded (HSDP shard dimension)
_HSDP_REPLICATE: GroupCoordinator | None = None  # HSDP replica dimension
_VAE_ENCODER_GROUP: GroupCoordinator | None = None
_TEXT_ENCODER_TP: GroupCoordinator | None = None  # generic HF text-encoder TP

# Rank-layout metadata for expert parallelism. This is not a process group;
# it is reused by platform-specific runtimes that must build companion groups
# with the same rank layout as vLLM EP.
_EXPERT_PARALLEL_GROUP_RANKS: list[list[int]] | None = None


def generate_masked_orthogonal_rank_groups(
    world_size: int, parallel_size: list[int], mask: list[bool]
) -> list[list[int]]:
    r"""Generate orthogonal parallel groups based on the parallel size and mask.

    Arguments:
        world_size (int): world size

        parallel_size (list[int]):
            The parallel size of each orthogonal parallel type. For example, if
            tensor_parallel_size = 2, pipeline_model_parallel_group = 3, data_parallel_size = 4,
            and the parallel mapping order is tp-pp-dp, then the parallel_size = [2, 3, 4].

        mask (list[bool]):
            The mask controls which parallel methods the generated groups represent. If mask[i] is
            True, it means the generated group contains the i-th parallelism method. For example,
            if parallel_size = [tp_size, pp_size, dp_size], and mask = [True, False , True], then
            the generated group is the `tp-dp` group, if the mask = [False, True, False], then the
            generated group is the `pp` group.

    Algorithm:
        For orthogonal parallelism, such as tp/dp/pp/cp, the global_rank and
        local_rank satisfy the following equation:
            global_rank = tp_rank + dp_rank * tp_size + pp_rank * tp_size * dp_size (1)
                tp_rank \in [0, tp_size)
                dp_rank \in [0, dp_size)
                pp_rank \in [0, pp_size)

        If we want to get the `dp_group` (tp_size * pp_size groups of dp_size ranks each.
        For example,  if the gpu size is 8 and order is 'tp-pp-dp', size is '2-2-2', and the
        dp_group here is [[0, 4], [1, 5], [2, 6], [3, 7]].)
        The tp_rank and pp_rank will be combined to form the `dp_group_index`.
            dp_group_index = tp_rank + pp_rank * tp_size (2)

        So, Given that tp_rank and pp_rank satisfy equation (2), and dp_rank in
        range(0, dp_size), the ranks in dp_group[dp_group_index] satisfies the
        equation (1).

        This function solve this math problem.

    For example, if the parallel_size = [tp_size, dp_size, pp_size] = [2, 3, 4],
    and the mask = [False, True, False]. Then,
        dp_group_index(0) = tp_rank(0) + pp_rank(0) * 2
        dp_group_index(1) = tp_rank(1) + pp_rank(0) * 2
        ...
        dp_group_index(7) = tp_rank(1) + pp_rank(3) * 2

        dp_group[0] = 0 + range(0, 3) * 2 + 0 = [0, 2, 4]
        dp_group[1] = 1 + range(0, 3) * 2 + 0 = [1, 3, 5]
        ...
        dp_group[7] = 1 + range(0, 3) * 2 + 3 * 2 * 3 = [19, 21, 23]
    """

    def prefix_product(a: list[int], init=1) -> list[int]:
        r = [init]
        for v in a:
            init = init * v
            r.append(init)
        return r

    def inner_product(a: list[int], b: list[int]) -> int:
        return sum([x * y for x, y in zip(a, b)])

    def decompose(index, shape, stride=None):
        """
        This function solve the math problem below:
            There is an equation:
                index = sum(idx[i] * stride[i])
            And given the value of index, stride.
            Return the idx.
        This function will used to get the pp/dp/pp_rank
        from group_index and rank_in_group.
        """
        if stride is None:
            stride = prefix_product(shape)
        idx = [(index // d) % s for s, d in zip(shape, stride)]
        # stride is a prefix_product result. And the value of stride[-1]
        # is not used.
        assert sum([x * y for x, y in zip(idx, stride[:-1])]) == index, (
            f"idx {index} with shape {shape} mismatch the return idx {idx}"
        )
        return idx

    masked_shape = [s for s, m in zip(parallel_size, mask) if m]
    unmasked_shape = [s for s, m in zip(parallel_size, mask) if not m]

    global_stride = prefix_product(parallel_size)
    masked_stride = [d for d, m in zip(global_stride, mask) if m]
    unmasked_stride = [d for d, m in zip(global_stride, mask) if not m]

    group_size = prefix_product(masked_shape)[-1]
    num_of_group = world_size // group_size

    ranks = []
    for group_index in range(num_of_group):
        # get indices from unmaksed for group_index.
        decomposed_group_idx = decompose(group_index, unmasked_shape)
        rank = []
        for rank_in_group in range(group_size):
            # get indices from masked for rank_in_group.
            decomposed_rank_idx = decompose(rank_in_group, masked_shape)
            rank.append(
                inner_product(decomposed_rank_idx, masked_stride) + inner_product(decomposed_group_idx, unmasked_stride)
            )
        ranks.append(rank)
    return ranks


class RankGenerator:
    def __init__(
        self,
        tp: int,
        sp: int,
        pp: int,
        cfg: int,
        dp: int,
        order: str = "tp-sp-pp-cfg-dp",
        rank_offset: int = 0,
    ) -> None:
        self.tp = tp
        self.sp = sp
        self.pp = pp
        self.cfg = cfg
        self.dp = dp
        self.rank_offset = rank_offset

        self.name_to_size = {
            "tp": self.tp,
            "sp": self.sp,
            "pp": self.pp,
            "cfg": self.cfg,
            "dp": self.dp,
        }
        order = order.lower()

        for name in self.name_to_size.keys():
            if name not in order and self.name_to_size[name] != 1:
                raise RuntimeError(
                    f"The size of ({name}) is ({self.name_to_size[name]}), "
                    f"but you haven't specified the order ({order})."
                )
            elif name not in order:
                order = order + "-" + name

        self.order = order
        self.ordered_size = []

        for token in order.split("-"):
            self.ordered_size.append(self.name_to_size[token])

    def get_mask(self, order: str, token: str):
        ordered_token = order.split("-")
        tokens = token.split("-")
        mask = [False] * len(ordered_token)
        for t in tokens:
            mask[ordered_token.index(t)] = True
        return mask

    def get_ranks(self, token):
        """Get rank group by input token.

        Arguments:
            token (str):
                Specify the ranks type that want to get. If we want
                to obtain multiple parallel types, we can use a hyphen
                '-' to separate them. For example, if we want to obtain
                the TP_DP group, the token should be 'tp-dp'.
        """
        mask = self.get_mask(self.order, token)
        ranks = generate_masked_orthogonal_rank_groups(prod(self.ordered_size), self.ordered_size, mask)
        if self.rank_offset:
            return [[rank + self.rank_offset for rank in rank_group] for rank_group in ranks]
        return ranks


# * QUERY
def get_world_group() -> GroupCoordinator:
    assert _WORLD is not None, "world group is not initialized"
    return _WORLD


# SP
def get_sp_group() -> SequenceParallelGroupCoordinator:
    assert _SP is not None, "pipeline model parallel group is not initialized"
    return _SP


def get_sequence_parallel_world_size():
    """Return world size for the sequence parallel group."""
    return get_sp_group().world_size


def get_sequence_parallel_rank():
    """Return my rank for the sequence parallel group."""
    return get_sp_group().rank_in_group


def get_ulysses_parallel_world_size():
    return get_sp_group().ulysses_world_size


def get_ulysses_parallel_rank():
    return get_sp_group().ulysses_rank


def get_ring_parallel_world_size():
    return get_sp_group().ring_world_size


def get_ring_parallel_rank():
    return get_sp_group().ring_rank


def get_allgather_parallel_world_size():
    return get_sp_group().allgather_world_size


def get_allgather_parallel_rank():
    return get_sp_group().allgather_rank


def get_expert_parallel_group_ranks() -> list[list[int]]:
    assert _EXPERT_PARALLEL_GROUP_RANKS is not None, "expert parallel group ranks are not initialized"
    return _EXPERT_PARALLEL_GROUP_RANKS


# PP
def get_pp_group() -> PipelineGroupCoordinator:
    assert _PP is not None, "pipeline model parallel group is not initialized"
    return _PP


def get_pipeline_parallel_world_size():
    """Return world size for the pipeline model parallel group."""
    return get_pp_group().world_size


def get_pipeline_parallel_rank():
    """Return my rank for the pipeline model parallel group."""
    return get_pp_group().rank_in_group


def is_pipeline_first_stage():
    """Return True if in the first pipeline model parallel stage, False otherwise."""
    return get_pipeline_parallel_rank() == 0


def is_pipeline_last_stage():
    """Return True if in the last pipeline model parallel stage, False otherwise."""
    return get_pipeline_parallel_rank() == (get_pipeline_parallel_world_size() - 1)


# CFG
def is_cfg_group_initialized() -> bool:
    """Return whether the classifier-free-guidance group has been created."""
    return _CFG is not None


def get_cfg_group() -> GroupCoordinator:
    assert _CFG is not None, "classifier_free_guidance parallel group is not initialized"
    return _CFG


def get_classifier_free_guidance_world_size():
    """Return world size for the classifier_free_guidance parallel group."""
    return get_cfg_group().world_size


def get_classifier_free_guidance_rank():
    """Return my rank for the classifier_free_guidance parallel group."""
    return get_cfg_group().rank_in_group


# DP
def get_dp_group() -> GroupCoordinator:
    assert _DP is not None, "pipeline model parallel group is not initialized"
    return _DP


def get_data_parallel_world_size():
    """Return world size for the data parallel group."""
    return get_dp_group().world_size


def get_data_parallel_rank():
    """Return my rank for the data parallel group."""
    return get_dp_group().rank_in_group


# FS (Fully Shard / HSDP shard dimension)
def get_fs_group() -> GroupCoordinator:
    assert _FS is not None, "fully shard group is not initialized"
    return _FS


def get_hsdp_replicate_group() -> GroupCoordinator:
    assert _HSDP_REPLICATE is not None, "HSDP replicate group is not initialized"
    return _HSDP_REPLICATE


def is_dp_last_group():
    """Return True if in the last data parallel group, False otherwise."""
    return (
        get_sequence_parallel_rank() == (get_sequence_parallel_world_size() - 1)
        and get_classifier_free_guidance_rank() == (get_classifier_free_guidance_world_size() - 1)
        and get_pipeline_parallel_rank() == (get_pipeline_parallel_world_size() - 1)
    )


# * SET


def get_vae_encoder_group(size: int) -> GroupCoordinator:
    """Contiguous groups of ranks tiling the same input, created once by all workers."""
    global _VAE_ENCODER_GROUP
    world = get_world_group()
    if size < 2 or world.world_size % size or (_DP is not None and _DP.world_size > 1):
        raise ValueError("Parallel VAE encoding needs equal groups in a single request replica")
    if size == world.world_size:
        return world
    if _VAE_ENCODER_GROUP is None:
        _VAE_ENCODER_GROUP = init_model_parallel_group(
            group_ranks=[world.ranks[i : i + size] for i in range(0, world.world_size, size)],
            local_rank=world.local_rank,
            backend=torch.distributed.get_backend(world.device_group),
            parallel_mode="tensor",
        )
    if _VAE_ENCODER_GROUP.world_size != size:
        raise ValueError("The VAE encoder group size cannot change within a worker")
    return _VAE_ENCODER_GROUP


def get_text_encoder_tp_group(tp_size: int) -> GroupCoordinator:
    """Return the text-encoder tensor-parallel group, creating it on first use.

    The groups tile each data-parallel replica into consecutive blocks of
    ``tp_size`` ranks (``[0..n-1], [n..2n-1], ...``), so every rank belongs to
    exactly one group and gets the full encoder output without a broadcast.
    Groups never span replicas: different DP replicas encode different
    requests, and a shared all-reduce would mix their activations.  Creation
    is a collective: every world rank must call this with the same ``tp_size``.
    """
    global _TEXT_ENCODER_TP
    if _TEXT_ENCODER_TP is not None:
        if _TEXT_ENCODER_TP.world_size != tp_size:
            raise ValueError(
                f"text encoder TP group already initialized with size {_TEXT_ENCODER_TP.world_size}, got {tp_size}"
            )
        return _TEXT_ENCODER_TP
    world = get_world_group()
    dp_size = _DP.world_size if _DP is not None else 1
    replica_size = world.world_size // dp_size
    if tp_size < 1 or replica_size % tp_size != 0:
        raise ValueError(
            f"text_encoder_tp_size ({tp_size}) must evenly divide the ranks of one data-parallel replica "
            f"({replica_size} = world size {world.world_size} / data_parallel_size {dp_size})"
        )
    # DP is the outermost rank dimension ("tp-sp-pp-cfg-dp"), so replica r owns
    # world ranks [r * replica_size, (r + 1) * replica_size) and tiles of a
    # divisor of replica_size stay inside one replica.  Check that layout.
    if _DP is not None and dp_size > 1:
        expected_dp_ranks = world.ranks[world.rank_in_group % replica_size :: replica_size]
        if list(_DP.ranks) != expected_dp_ranks:
            raise RuntimeError(
                f"text encoder TP expects DP-outermost rank layout; DP group {_DP.ranks} != {expected_dp_ranks}"
            )
    group_ranks = [world.ranks[i : i + tp_size] for i in range(0, world.world_size, tp_size)]
    _TEXT_ENCODER_TP = init_model_parallel_group(
        group_ranks=group_ranks,
        local_rank=world.local_rank,
        backend=torch.distributed.get_backend(world.device_group),
        parallel_mode="tensor",
    )
    return _TEXT_ENCODER_TP


def init_world_group(ranks: list[int], local_rank: int, backend: str) -> GroupCoordinator:
    return GroupCoordinator(
        group_ranks=[ranks],
        local_rank=local_rank,
        torch_distributed_backend=backend,
    )


def init_distributed_environment(
    world_size: int = -1,
    rank: int = -1,
    distributed_init_method: str = "env://",
    local_rank: int = -1,
    backend: str | None = None,
):
    if backend is None:
        backend = current_omni_platform.dist_backend
    logger.debug(
        "world_size=%d rank=%d local_rank=%d distributed_init_method=%s backend=%s",
        world_size,
        rank,
        local_rank,
        distributed_init_method,
        backend,
    )
    if not torch.distributed.is_initialized():
        assert distributed_init_method is not None, (
            "distributed_init_method must be provided when initializing distributed environment"
        )
        # this backend is used for WORLD
        torch.distributed.init_process_group(
            backend=backend,
            init_method=distributed_init_method,
            world_size=world_size,
            rank=rank,
        )
        if current_omni_platform.device_type != "cpu":
            device_id = torch.distributed.get_rank() % current_omni_platform.get_device_count()
            current_omni_platform.set_device(current_omni_platform.get_torch_device(device_id))
    # set the local rank
    # local_rank is not available in torch ProcessGroup,
    # see https://github.com/pytorch/pytorch/issues/122816
    if local_rank == -1:
        # local rank not set, this usually happens in single-node
        # setting, where we can use rank as local rank
        if distributed_init_method == "env://":
            local_rank = envs.LOCAL_RANK
        else:
            local_rank = rank
    global _WORLD
    if _WORLD is None:
        ranks = list(range(torch.distributed.get_world_size()))
        _WORLD = init_world_group(ranks, local_rank, backend)
    else:
        assert _WORLD.world_size == torch.distributed.get_world_size(), (
            "world group already initialized with a different world size"
        )

    # Now, initialize vLLM's distributed environment; we need to do this before initializing
    # model parallel in Omni. Otherwise, if we use vLLM's native coordinator, we may run into
    # issues with _NODE_COUNT / _WORLD (in vLLM, not the Omni _WORLD var above) being unset.
    vllm_parallel_state.init_distributed_environment(
        world_size=world_size,
        rank=rank,
        distributed_init_method=distributed_init_method,
        local_rank=local_rank,
        backend=backend,
    )


def model_parallel_is_initialized():
    """Check if tensor and pipeline parallel groups are initialized."""
    return (
        _DP is not None
        and _CFG is not None
        and _SP is not None
        and _PP is not None
        and vllm_parallel_state._TP is not None
    )


def init_model_parallel_group(
    group_ranks: list[list[int]],
    local_rank: int,
    backend: str,
    parallel_mode: str,
    **kwargs,
) -> GroupCoordinator:
    assert parallel_mode in [
        "data",
        "pipeline",
        "tensor",
        "expert",
        "sequence",
        "classifier_free_guidance",
        "fully_shard",
    ], f"parallel_mode {parallel_mode} is not supported"
    if parallel_mode == "pipeline":
        return PipelineGroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
        )
    elif parallel_mode == "sequence":
        return SequenceParallelGroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
            **kwargs,
        )
    else:
        return GroupCoordinator(
            group_ranks=group_ranks,
            local_rank=local_rank,
            torch_distributed_backend=backend,
        )


def init_vllm_model_parallel_group(
    group_ranks: list[list[int]],
    local_rank: int,
    backend: str,
    group_name: str,
    use_all2all: bool = False,
) -> vllm_parallel_state.GroupCoordinator:
    # vLLM 0.27's MoE oracle (make_unquantized_moe_kernel ->
    # get_ep_all2all_manager) asserts that the EP group's device communicator
    # carries an all2all_manager, and vLLM only builds one when the group is
    # created with use_all2all=True. Older vLLM has neither the kwarg nor the
    # requirement, so forward it only when supported.
    kwargs = {}
    if use_all2all and "use_all2all" in inspect.signature(vllm_parallel_state.init_model_parallel_group).parameters:
        kwargs["use_all2all"] = True
    return vllm_parallel_state.init_model_parallel_group(
        group_ranks=group_ranks,
        local_rank=local_rank,
        backend=backend,
        group_name=group_name,
        use_device_communicator=True,
        **kwargs,
    )


def build_ulysses_allgather_rank_groups(
    sp_group_ranks: list[list[int]],
    sp_ulysses_degree: int,
    sp_allgather_degree: int,
) -> tuple[list[list[int]], list[list[int]]]:
    """Rank lists of every Ulysses / AllGather-KV group in the composed topology.

    Pure function (no ``torch.distributed``). Position ``p`` inside one SP
    group maps to ``ulysses_rank = p % U`` and ``allgather_rank = p // U``::

        SP group [0 1 2 3] (U=2, A=2):  Ulysses [0 1] [2 3]   AllGather [0 2] [1 3]

    This is the layout invariant of the composed topology, chosen to match the
    flat contiguous sharding of ``sp_shard`` (position ``p`` owns chunk ``p``):
    a contiguous Ulysses group jointly holds one contiguous region, so its
    all-to-all reproduces that region in order, and the stride-U AllGather
    group holds regions in ``allgather_rank`` order, so the K/V all-gather
    rebuilds the global sequence. Any other layout permutes the sequence.

    Returns:
        ``(ulysses_groups, allgather_groups)`` in a deterministic order, so
        every rank issues the same ``new_group`` sequence.
    """
    ulysses_groups: list[list[int]] = []
    allgather_groups: list[list[int]] = []
    for group_ranks in sp_group_ranks:
        if len(group_ranks) != sp_ulysses_degree * sp_allgather_degree:
            raise ValueError(
                f"Invalid sp_group_ranks entry: expected size "
                f"{sp_ulysses_degree * sp_allgather_degree}, got {len(group_ranks)}."
            )
        # Ulysses groups: contiguous regions of U ranks. One region per
        # AllGather rank, so region index == allgather_rank.
        for region in range(sp_allgather_degree):
            ulysses_groups.append(list(group_ranks[region * sp_ulysses_degree : (region + 1) * sp_ulysses_degree]))
        # AllGather-KV groups: stride-U, so index inside the group == allgather_rank.
        for ulysses_rank in range(sp_ulysses_degree):
            allgather_groups.append(list(group_ranks[ulysses_rank::sp_ulysses_degree]))
    return ulysses_groups, allgather_groups


def validate_hccl_overlap_config(mode: int | None, chunks: int, device: torch.device) -> None:
    """Reject the A5 AIV/chunking combination before creating communicators."""
    if type(mode) is not int or mode != 3 or chunks <= 0 or not current_omni_platform.is_npu():
        return
    from vllm_omni.platforms.npu import is_a5

    if is_a5(device):
        raise ValueError(
            "A5 hccl_expansion_mode=3 (AIV) is not performance-qualified with ulysses_overlap_chunks>0; "
            "use mode 2 or disable native Ulysses chunking"
        )


def _new_sequence_parallel_group(ranks: list[int], kind: str, mode: int | None):
    """Apply the selected HCCL engine to both Ulysses and AllGather-KV."""
    if mode is None:
        return torch.distributed.new_group(ranks)
    if type(mode) is not int or mode not in (2, 3) or not current_omni_platform.is_npu():
        raise ValueError("hccl_expansion_mode requires NPU and mode 2 (AICPU) or 3 (AIV)")
    import torch_npu

    options = torch_npu._C._distributed_c10d.ProcessGroupHCCL.Options()
    options.hccl_config = {"hccl_op_expansion_mode": mode}
    logger.debug("Creating %s HCCL group ranks=%s expansion_mode=%d", kind, ranks, mode)
    return torch.distributed.new_group(ranks, backend="hccl", pg_options=options)


def _set_ulysses_allgather_pg(
    sp_ulysses_degree: int,
    sp_allgather_degree: int,
    rank: int,
    world_size: int,
    sp_group_ranks: list[list[int]] | None,
    hccl_expansion_mode: int | None = None,
) -> tuple[torch.distributed.ProcessGroup, torch.distributed.ProcessGroup, torch.distributed.ProcessGroup]:
    """Build the orthogonal process groups of the Ulysses x AllGather-KV topology.

    See ``build_ulysses_allgather_rank_groups`` for the rank-layout invariant.
    ``ring_degree == 1`` is required, so every rank's Ring group is a singleton.
    """
    sp_size = sp_ulysses_degree * sp_allgather_degree
    if sp_group_ranks is None:
        sp_group_ranks = [list(range(offset, offset + sp_size)) for offset in range(0, world_size, sp_size)]
    if len(sp_group_ranks) * sp_size != world_size or any(len(ranks) != sp_size for ranks in sp_group_ranks):
        raise ValueError(f"Invalid sp_group_ranks: expected {world_size // sp_size} groups of size {sp_size}.")

    ulysses_pg = ring_pg = allgather_pg = None
    ulysses_groups, allgather_groups = build_ulysses_allgather_rank_groups(
        sp_group_ranks,
        sp_ulysses_degree,
        sp_allgather_degree,
    )
    for ranks in ulysses_groups:
        group = _new_sequence_parallel_group(ranks, "Ulysses", hccl_expansion_mode)
        if rank in ranks:
            ulysses_pg = group
    for ranks in allgather_groups:
        group = _new_sequence_parallel_group(ranks, "AllGather-KV", hccl_expansion_mode)
        if rank in ranks:
            allgather_pg = group
    for singleton_rank in range(world_size):
        group = torch.distributed.new_group([singleton_rank])
        if rank == singleton_rank:
            ring_pg = group
    assert ulysses_pg is not None and ring_pg is not None and allgather_pg is not None
    return ulysses_pg, ring_pg, allgather_pg


def _new_ring_group(ranks: list[int]) -> torch.distributed.ProcessGroup:
    """Create a Ring attention group whose NCCL work runs on a high-priority stream.

    Ring attention issues the next K/V send/recv before the local attention block. With
    equal stream priorities, the already-queued attention kernel's remaining CTAs are
    dispatched first, so the P2P kernel starts near the end of that block and the next
    block waits for it. A high-priority stream lets the P2P CTAs take the first free SMs.
    """
    if (
        len(ranks) > 1
        and torch.distributed.is_initialized()
        and torch.distributed.get_backend() == "nccl"
        and torch.distributed.is_nccl_available()
    ):
        options = torch.distributed.ProcessGroupNCCL.Options()
        options.is_high_priority_stream = True
        return torch.distributed.new_group(ranks, pg_options=options)
    return torch.distributed.new_group(ranks)


# adapted from https://github.com/feifeibear/long-context-attention/blob/main/yunchang/globals.py
def set_seq_parallel_pg(
    sp_ulysses_degree: int,
    sp_ring_degree: int,
    rank: int,
    world_size: int,
    use_ulysses_low: bool = True,
    sp_group_ranks: list[list[int]] | None = None,
    sp_allgather_degree: int = 1,
    hccl_expansion_mode: int | None = None,
) -> tuple[torch.distributed.ProcessGroup, torch.distributed.ProcessGroup, torch.distributed.ProcessGroup]:
    """
    Initialize Ulysses, Ring, and AllGather-KV process groups.

    AllGather-KV may be composed with Ulysses (the orthogonal
    Ulysses x AllGather-KV topology), but not with Ring.

    Args:
        sp_ulysses_degree: Size of each Ulysses subgroup.
        sp_ring_degree: Size of each Ring subgroup.
        rank: Global rank of the current process.
        world_size: Total number of processes.
        use_ulysses_low: If True, Ulysses groups are contiguous chunks and Ring
            groups are strided within each SP group. If False, the opposite.
        sp_group_ranks: Optional explicit SP groups. Each entry must be a list
            of length sp_ulysses_degree * sp_ring_degree * sp_allgather_degree.
            When provided, groups are built from these ranks instead of
            auto-generated contiguous ranges.

    Returns:
        ulysses_pg (torch.distributed.ProcessGroup): The Ulysses process group
            for this rank.
        ring_pg (torch.distributed.ProcessGroup): The Ring process group for
            this rank.
        allgather_pg (torch.distributed.ProcessGroup): The AllGather-KV process
            group for this rank.

    Raises:
        ValueError: If sp_group_ranks length does not match world_size, any
            entry has the wrong size, or an unsupported degree combination is
            requested.
        AssertionError: If world_size is not divisible by sp_size.

    Behavior:
        - If sp_group_ranks is provided, groups are built per entry and each
          entry is further split into Ulysses/Ring groups according to
          use_ulysses_low.
        - If sp_group_ranks is None, groups are auto-generated within each DP
          slice using offsets of size sp_size.
    """
    if sp_allgather_degree > 1:
        if sp_ring_degree > 1:
            raise ValueError(
                "AllGather-KV cannot be composed with Ring: the supported two-dimensional "
                "topology is Ulysses x AllGather-KV (ulysses_degree > 1 with ring_degree == 1). "
                f"Got ulysses_degree={sp_ulysses_degree}, ring_degree={sp_ring_degree}, "
                f"allgather_degree={sp_allgather_degree}."
            )
        if sp_ulysses_degree > 1:
            logger.info(
                "Building orthogonal Ulysses x AllGather-KV process groups "
                f"(ulysses={sp_ulysses_degree}, allgather={sp_allgather_degree})."
            )
            return _set_ulysses_allgather_pg(
                sp_ulysses_degree=sp_ulysses_degree,
                sp_allgather_degree=sp_allgather_degree,
                rank=rank,
                world_size=world_size,
                sp_group_ranks=sp_group_ranks,
                hccl_expansion_mode=hccl_expansion_mode,
            )

        sp_size = sp_allgather_degree
        if sp_group_ranks is None:
            sp_group_ranks = [list(range(offset, offset + sp_size)) for offset in range(0, world_size, sp_size)]
        if len(sp_group_ranks) * sp_size != world_size or any(len(ranks) != sp_size for ranks in sp_group_ranks):
            raise ValueError(f"Invalid sp_group_ranks: expected {world_size // sp_size} groups of size {sp_size}.")

        ulysses_pg = ring_pg = allgather_pg = None
        for group_ranks in sp_group_ranks:
            group = _new_sequence_parallel_group(group_ranks, "AllGather-KV", hccl_expansion_mode)
            if rank in group_ranks:
                allgather_pg = group
        for singleton_rank in range(world_size):
            group = torch.distributed.new_group([singleton_rank])
            if rank == singleton_rank:
                ulysses_pg = group
        for singleton_rank in range(world_size):
            group = torch.distributed.new_group([singleton_rank])
            if rank == singleton_rank:
                ring_pg = group
        assert ulysses_pg is not None and ring_pg is not None and allgather_pg is not None
        return ulysses_pg, ring_pg, allgather_pg

    sp_size = sp_ring_degree * sp_ulysses_degree
    dp_size = world_size // sp_size

    assert world_size % sp_size == 0, f"world_size {world_size} % sp_size {sp_ulysses_degree} == 0"

    num_ulysses_pgs = sp_ring_degree  # world_size // sp_ulysses_degree
    num_ring_pgs = sp_ulysses_degree  # world_size // sp_ring_degree

    if sp_group_ranks is not None:
        if len(sp_group_ranks) * sp_size != world_size:
            raise ValueError(
                f"Invalid sp_group_ranks: expected {world_size // sp_size} groups of size {sp_size}, "
                f"but got {len(sp_group_ranks)} groups."
            )
        logger.info(
            "Building SP subgroups from explicit sp_group_ranks "
            f"(sp_size={sp_size}, ulysses={sp_ulysses_degree}, ring={sp_ring_degree}, "
            f"use_ulysses_low={use_ulysses_low})."
        )
        local_sp_group = None
        local_ulysses = None
        local_ring = None
        for group_ranks in sp_group_ranks:
            if len(group_ranks) != sp_size:
                raise ValueError(f"Invalid sp_group_ranks entry: expected size {sp_size}, got {len(group_ranks)}.")
            if rank in group_ranks:
                local_sp_group = list(group_ranks)
            if use_ulysses_low:
                # Ulysses groups are contiguous chunks; Ring groups are strided.
                for i in range(num_ulysses_pgs):
                    ulysses_ranks = group_ranks[i * sp_ulysses_degree : (i + 1) * sp_ulysses_degree]
                    group = _new_sequence_parallel_group(ulysses_ranks, "Ulysses", hccl_expansion_mode)
                    if rank in ulysses_ranks:
                        ulysses_pg = group
                        local_ulysses = list(ulysses_ranks)
                for i in range(num_ring_pgs):
                    ring_ranks = group_ranks[i::num_ring_pgs]
                    group = _new_ring_group(ring_ranks)
                    if rank in ring_ranks:
                        ring_pg = group
                        local_ring = list(ring_ranks)
            else:
                # Ring groups are contiguous chunks; Ulysses groups are strided.
                for i in range(num_ring_pgs):
                    ring_ranks = group_ranks[i * sp_ring_degree : (i + 1) * sp_ring_degree]
                    group = _new_ring_group(ring_ranks)
                    if rank in ring_ranks:
                        ring_pg = group
                        local_ring = list(ring_ranks)
                for i in range(num_ulysses_pgs):
                    ulysses_ranks = group_ranks[i::num_ulysses_pgs]
                    group = _new_sequence_parallel_group(ulysses_ranks, "Ulysses", hccl_expansion_mode)
                    if rank in ulysses_ranks:
                        ulysses_pg = group
                        local_ulysses = list(ulysses_ranks)
        if local_sp_group is not None:
            logger.info(
                "SP group details for rank %d: sp_group=%s, ulysses_group=%s, ring_group=%s",
                rank,
                local_sp_group,
                local_ulysses,
                local_ring,
            )
    else:
        if use_ulysses_low:
            for dp_rank in range(dp_size):
                offset = dp_rank * sp_size
                for i in range(num_ulysses_pgs):
                    ulysses_ranks = list(
                        range(
                            i * sp_ulysses_degree + offset,
                            (i + 1) * sp_ulysses_degree + offset,
                        )
                    )
                    group = _new_sequence_parallel_group(ulysses_ranks, "Ulysses", hccl_expansion_mode)
                    if rank in ulysses_ranks:
                        ulysses_pg = group

                for i in range(num_ring_pgs):
                    ring_ranks = list(range(i + offset, sp_size + offset, num_ring_pgs))
                    group = _new_ring_group(ring_ranks)
                    if rank in ring_ranks:
                        ring_pg = group

        else:
            for dp_rank in range(dp_size):
                offset = dp_rank * sp_size
                for i in range(num_ring_pgs):
                    ring_ranks = list(range(i * sp_ring_degree + offset, (i + 1) * sp_ring_degree + offset))
                    group = _new_ring_group(ring_ranks)
                    if rank in ring_ranks:
                        ring_pg = group

                for i in range(num_ulysses_pgs):
                    ulysses_ranks = list(range(i + offset, sp_size + offset, num_ulysses_pgs))
                    group = _new_sequence_parallel_group(ulysses_ranks, "Ulysses", hccl_expansion_mode)
                    if rank in ulysses_ranks:
                        ulysses_pg = group

    allgather_pg = None
    for singleton_rank in range(world_size):
        group = torch.distributed.new_group([singleton_rank])
        if rank == singleton_rank:
            allgather_pg = group
    assert allgather_pg is not None
    return ulysses_pg, ring_pg, allgather_pg


def _initialize_model_parallel(
    data_parallel_size: int | None = None,
    cfg_parallel_size: int = 1,
    sequence_parallel_size: int | None = None,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    allgather_degree: int = 1,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    fully_shard_degree: int = 1,
    enable_expert_parallel: bool = False,
    use_hsdp: bool = False,
    hsdp_data_parallel: bool = False,
    backend: str | None = None,
    hccl_expansion_mode: int | None = None,
) -> None:
    global _FS, _HSDP_REPLICATE

    if backend is None:
        backend = current_omni_platform.dist_backend
    """
    Initialize model parallel groups.

    Arguments:
        data_parallel_size: number of data parallelism groups.
        cfg_parallel_size: number of GPUs used for Classifier Free Guidance (CFG) parallelism.
        sequence_parallel_size: number of GPUs used for sequence parallelism.
            Equals ``ulysses_degree * ring_degree * allgather_degree``.
        ulysses_degree: number of GPUs used for ulysses sequence parallelism.
        ring_degree: number of GPUs used for ring sequence parallelism.
        allgather_degree: number of GPUs used for AllGather-KV sequence parallelism
            (causal=False only). May be composed with ulysses_degree as the
            orthogonal Ulysses x AllGather-KV topology; cannot be combined with
            ring_degree > 1.
        tensor_parallel_size: number of GPUs used for tensor parallelism.
        pipeline_parallel_size: number of GPUs used for pipeline parallelism.
        fully_shard_degree: number of GPUs used for the HSDP shard dimension.
        backend: distributed backend of pytorch collective comm.

    Let's say we have a total of 16 GPUs denoted by g0 ... g15 and we
    use 2 groups to parallelize the batch dim(dp), 2 groups to parallelize
    split batch caused by CFG, and 2 GPUs to parallelize sequence.

    dp_size (2) * cfg_size (2) * sp_size (2) * pp_size (2) = 16.

    The present function will create 8 data-parallel groups,
    8 CFG group, 8 pipeline-parallel group, and
    8 sequence-parallel groups:
        8 data-parallel groups:
            [g0, g8], [g1, g9], [g2, g10], [g3, g11],
            [g4, g12], [g5, g13], [g6, g14], [g7, g15]
        8 CFG-parallel groups:
            [g0, g4], [g1, g5], [g2, g6], [g3, g7],
            [g8, g12], [g9, g13], [g10, g14], [g11, g15]
        8 sequence-parallel groups:
            [g0, g1], [g2, g3], [g4, g5], [g6, g7],
            [g8, g9], [g10, g11], [g12, g13], [g14, g15]
        8 pipeline-parallel groups:
            [g0, g2], [g4, g6], [g8, g10], [g12, g14],
            [g1, g3], [g5, g7], [g9, g11], [g13, g15]
    Note that for efficiency, the caller should make sure adjacent ranks
    are on the same DGX box. For example if we are using 2 DGX-1 boxes
    with a total of 16 GPUs, rank 0 to 7 belong to the first box and
    ranks 8 to 15 belong to the second box.
    """
    # Get world size and rank. Ensure some consistencies.
    if not torch.distributed.is_initialized():
        raise RuntimeError("torch.distributed must be initialized before model parallel initialization")
    if model_parallel_is_initialized():
        raise RuntimeError("model parallel groups are already initialized")
    world_size: int = torch.distributed.get_world_size()
    backend = backend or torch.distributed.get_backend(get_world_group().device_group)

    if allgather_degree > 1 and ring_degree > 1:
        raise ValueError(
            "AllGather-KV (allgather_degree>1) cannot be composed with Ring (ring_degree>1). "
            "The supported two-dimensional topology is Ulysses x AllGather-KV "
            "(ulysses_degree > 1 with ring_degree == 1). "
            f"Got ulysses_degree={ulysses_degree}, ring_degree={ring_degree}, "
            f"allgather_degree={allgather_degree}."
        )

    expected_sequence_parallel_size = ring_degree * ulysses_degree * allgather_degree
    if sequence_parallel_size is None:
        sequence_parallel_size = expected_sequence_parallel_size
        logger.info("sequence_parallel_size is not provided, using %d", sequence_parallel_size)

    if sequence_parallel_size != expected_sequence_parallel_size:
        raise ValueError(
            f"sequence_parallel_size must be {expected_sequence_parallel_size} for the configured SP mode, "
            f"but got {sequence_parallel_size}"
        )

    non_dp_size = cfg_parallel_size * sequence_parallel_size * pipeline_parallel_size * tensor_parallel_size
    if world_size % non_dp_size != 0:
        raise ValueError(f"WORLD size ({world_size}) must be divisible by non-DP parallel size ({non_dp_size})")
    if hsdp_data_parallel and not use_hsdp:
        raise ValueError("hsdp_data_parallel requires use_hsdp=True")
    if use_hsdp:
        if hsdp_data_parallel:
            if non_dp_size != 1:
                raise ValueError(
                    "HSDP data-parallel requests require tensor, sequence, pipeline, and CFG parallel sizes to all be 1"
                )
            if data_parallel_size not in (None, 1, world_size):
                raise ValueError(
                    f"HSDP data-parallel request size must be WORLD size ({world_size}), but got {data_parallel_size}"
                )
            data_parallel_size = world_size
        else:
            if data_parallel_size not in (None, 1):
                raise ValueError("HSDP (FSDP2) requires data_parallel_size to be 1")
            if non_dp_size not in (1, world_size):
                raise ValueError(
                    f"HSDP non-DP parallel size must be 1 or WORLD size ({world_size}), but got {non_dp_size}"
                )
            data_parallel_size = 1
        if fully_shard_degree <= 0:
            raise ValueError(f"fully_shard_degree must be positive, got {fully_shard_degree}")
        if world_size % fully_shard_degree != 0:
            raise ValueError(
                f"WORLD size ({world_size}) must be divisible by fully_shard_degree ({fully_shard_degree})"
            )
    else:
        inferred_data_parallel_size = world_size // non_dp_size
        if data_parallel_size is not None and data_parallel_size != inferred_data_parallel_size:
            raise ValueError(
                f"data_parallel_size ({data_parallel_size}) does not match WORLD-derived value "
                f"({inferred_data_parallel_size})"
            )
        data_parallel_size = inferred_data_parallel_size

    rank_generator: RankGenerator = RankGenerator(
        tensor_parallel_size,
        sequence_parallel_size,
        pipeline_parallel_size,
        cfg_parallel_size,
        data_parallel_size,
        order="tp-sp-pp-cfg-dp",
    )

    def get_rank_groups(token: str) -> list[list[int]]:
        if use_hsdp and not hsdp_data_parallel and non_dp_size == 1:
            return [[rank] for rank in range(world_size)]
        return rank_generator.get_ranks(token)

    use_moe_parallel_mapping = False
    if enable_expert_parallel:
        od_config = get_forward_context().omni_diffusion_config
        use_moe_parallel_mapping = bool(od_config and od_config.is_moe)
        if not use_moe_parallel_mapping:
            raise RuntimeError("Expert parallelism enabled for a non-MoE model")

    sp_group_ranks = get_rank_groups("sp")
    global _DP
    assert _DP is None, "data parallel group is already initialized"
    _DP = init_model_parallel_group(
        group_ranks=get_rank_groups("dp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="data",
    )
    if hsdp_data_parallel:
        # Omni uses the all-rank DP group above to select a different request
        # on each HSDP rank. vLLM model layers must see singleton DP groups so
        # they construct full, unpartitioned parameters for HSDP to shard.
        vllm_parallel_state._DP = init_model_parallel_group(
            group_ranks=[[rank] for rank in range(world_size)],
            local_rank=get_world_group().local_rank,
            backend=backend,
            parallel_mode="data",
        )
        if get_world_group().rank_in_group == 0:
            logger.info(
                "HSDP rank-local requests: Omni request DP size=%d, vLLM model-layout DP size=1",
                world_size,
            )
    else:
        vllm_parallel_state._DP = _DP

    global _CFG
    assert _CFG is None, "classifier_free_guidance group is already initialized"
    _CFG = init_model_parallel_group(
        group_ranks=get_rank_groups("cfg"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="classifier_free_guidance",
    )
    global _PP
    assert _PP is None, "pipeline model parallel group is already initialized"
    _PP = init_model_parallel_group(  # type: ignore[assignment]
        group_ranks=get_rank_groups("pp"),
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="pipeline",
    )
    vllm_parallel_state._PP = _PP

    global _SP
    assert _SP is None, "sequence parallel group is already initialized"
    ulysses_pg, ring_pg, allgather_pg = set_seq_parallel_pg(
        sp_ulysses_degree=ulysses_degree,
        sp_ring_degree=ring_degree,
        sp_allgather_degree=allgather_degree,
        rank=get_world_group().rank_in_group,
        world_size=world_size,
        sp_group_ranks=sp_group_ranks,
        hccl_expansion_mode=hccl_expansion_mode,
    )
    _SP = init_model_parallel_group(  # type: ignore[assignment]
        group_ranks=sp_group_ranks,
        local_rank=get_world_group().local_rank,
        backend=backend,
        parallel_mode="sequence",
        ulysses_group=ulysses_pg,
        ring_group=ring_pg,
        allgather_group=allgather_pg,
    )
    if use_moe_parallel_mapping:
        # Diffusion normally uses its own SP group. Map it to vLLM PCP only for
        # expert-parallel runtimes that rely on vLLM FusedMoE group semantics.
        # vLLM 0.24 MoE kernels require GroupCoordinator.device_communicator
        # and reduce_scatter(), which the diffusion SP coordinator intentionally
        # does not own. Keep the rank layout but build a vLLM coordinator.
        vllm_parallel_state._PCP = init_vllm_model_parallel_group(
            group_ranks=sp_group_ranks,
            local_rank=get_world_group().local_rank,
            backend=backend,
            group_name="pcp",
        )

    assert vllm_parallel_state._TP is None, "Tensor parallel group is already initialized"
    tp_group_ranks = get_rank_groups("tp")
    if use_moe_parallel_mapping:
        vllm_parallel_state._TP = init_vllm_model_parallel_group(
            group_ranks=tp_group_ranks,
            local_rank=get_world_group().local_rank,
            backend=backend,
            group_name="tp",
        )
    else:
        vllm_parallel_state._TP = init_model_parallel_group(
            group_ranks=tp_group_ranks,
            local_rank=get_world_group().local_rank,
            backend=backend,
            parallel_mode="tensor",
        )
    if use_moe_parallel_mapping:
        # CFG is a diffusion-specific replica dimension. Fold it into vLLM DP
        # only when constructing the vLLM EP layout for expert-parallel paths.
        vllm_parallel_state._DP = init_vllm_model_parallel_group(
            group_ranks=get_rank_groups("cfg-dp"),
            local_rank=get_world_group().local_rank,
            backend=backend,
            group_name="dp",
        )

    if use_hsdp:
        assert _FS is None, "fully shard group is already initialized"
        # HSDP builds its mesh from arange(world_size).reshape(replicate, shard),
        # so each consecutive rank run is one fully-sharded group.
        fs_group_ranks = [
            list(range(start, start + fully_shard_degree)) for start in range(0, world_size, fully_shard_degree)
        ]
        _FS = init_model_parallel_group(
            group_ranks=fs_group_ranks,
            local_rank=get_world_group().local_rank,
            backend=backend,
            parallel_mode="fully_shard",
        )
        if world_size > fully_shard_degree:
            # The HSDP mesh's columns are replica groups: each column contains
            # the same shard position across all replica rows.
            hsdp_replicate_group_ranks = [
                list(range(offset, world_size, fully_shard_degree)) for offset in range(fully_shard_degree)
            ]
            _HSDP_REPLICATE = init_model_parallel_group(
                group_ranks=hsdp_replicate_group_ranks,
                local_rank=get_world_group().local_rank,
                backend=backend,
                parallel_mode="fully_shard",
            )

    global _EXPERT_PARALLEL_GROUP_RANKS
    _EXPERT_PARALLEL_GROUP_RANKS = get_rank_groups("tp-sp-cfg-dp")
    if use_moe_parallel_mapping:
        vllm_parallel_state._EP = init_vllm_model_parallel_group(
            group_ranks=_EXPERT_PARALLEL_GROUP_RANKS,
            local_rank=get_world_group().local_rank,
            backend=backend,
            group_name="ep",
            use_all2all=True,
        )


def initialize_model_parallel(
    data_parallel_size: int | None = None,
    cfg_parallel_size: int = 1,
    sequence_parallel_size: int | None = None,
    ulysses_degree: int = 1,
    ring_degree: int = 1,
    allgather_degree: int = 1,
    tensor_parallel_size: int = 1,
    pipeline_parallel_size: int = 1,
    fully_shard_degree: int = 1,
    enable_expert_parallel: bool = False,
    use_hsdp: bool = False,
    hsdp_data_parallel: bool = False,
    backend: str | None = None,
    hccl_expansion_mode: int | None = None,
) -> None:
    """Atomically initialize diffusion parallel groups.

    Configuration is validated before group creation. Any failure tears down
    groups created by this attempt, including vLLM-bound coordinators.
    """
    existing_groups = {
        "dp": _DP,
        "cfg": _CFG,
        "sp": _SP,
        "pp": _PP,
        "fs": _FS,
        "hsdp_replicate": _HSDP_REPLICATE,
        "vllm_tp": vllm_parallel_state._TP,
        "vllm_dp": vllm_parallel_state._DP,
        "vllm_pp": vllm_parallel_state._PP,
        "vllm_ep": vllm_parallel_state._EP,
        "vllm_pcp": vllm_parallel_state._PCP,
    }
    initialized_names = [name for name, group in existing_groups.items() if group is not None]
    if initialized_names:
        raise RuntimeError(
            "model parallel state must be empty before initialization; found " + ", ".join(initialized_names)
        )
    try:
        _initialize_model_parallel(
            data_parallel_size=data_parallel_size,
            cfg_parallel_size=cfg_parallel_size,
            sequence_parallel_size=sequence_parallel_size,
            ulysses_degree=ulysses_degree,
            ring_degree=ring_degree,
            allgather_degree=allgather_degree,
            tensor_parallel_size=tensor_parallel_size,
            pipeline_parallel_size=pipeline_parallel_size,
            fully_shard_degree=fully_shard_degree,
            enable_expert_parallel=enable_expert_parallel,
            use_hsdp=use_hsdp,
            hsdp_data_parallel=hsdp_data_parallel,
            backend=backend,
            hccl_expansion_mode=hccl_expansion_mode,
        )
    except BaseException:
        destroy_model_parallel()
        raise


def warmup_device_communicators() -> None:
    """Create the device communicator of every multi-rank group now, in one fixed order on all ranks.

    Called at worker startup where ``current_omni_platform.eager_device_communicator_init()`` holds.
    Some backends build a group's communicator at the group's first collective; with CFG parallel
    that is the distributed VAE's all_reduce in the middle of the first request, after the ring
    buffers exist, and that lazy creation has hung on such a platform. Creating every communicator
    at startup, before any ring buffer exists, avoids it.

    Each rank belongs to exactly one group of each kind, so walking the kinds in the same order on
    every rank cannot deadlock. Single-rank groups need no communicator and are skipped.
    """
    groups = []
    seen: set[int] = set()

    def add_group(group) -> None:
        if group is not None and id(group) not in seen:
            seen.add(id(group))
            groups.append(group)

    for coordinator in (
        _WORLD,
        _DP,
        _CFG,
        _PP,
        _SP,
        vllm_parallel_state._DP,
        vllm_parallel_state._PP,
        vllm_parallel_state._PCP,
        vllm_parallel_state._TP,
        vllm_parallel_state._EP,
        _FS,
        _HSDP_REPLICATE,
    ):
        if coordinator is not None:
            add_group(coordinator.device_group)
            for group in getattr(coordinator, "device_groups", ()):
                add_group(group)
            add_group(getattr(coordinator, "skip_device_group", None))
        if coordinator is _SP and _SP is not None:
            add_group(_SP.ulysses_group)
            add_group(_SP.ring_group)
            add_group(_SP.allgather_group)
    device = current_omni_platform.get_torch_device(get_world_group().local_rank)
    probe = torch.zeros(1, device=device)
    created = 0
    for group in groups:
        if group is None or torch.distributed.get_world_size(group) < 2:
            continue
        torch.distributed.all_reduce(probe, group=group)
        created += 1
    current_omni_platform.synchronize()
    logger.info("Created %d device communicators at startup.", created)


def destroy_model_parallel():
    """Set the groups to none and destroy them."""
    global _DP, _CFG, _SP, _PP, _FS, _HSDP_REPLICATE, _TEXT_ENCODER_TP, _EXPERT_PARALLEL_GROUP_RANKS

    # The optional fused transport owns collective symmetric allocations.
    # Release them while all process groups are still alive, without importing
    # NPU build dependencies for other backends.
    a2a_permute = sys.modules.get("vllm_omni.diffusion.distributed.a2a_permute")
    if a2a_permute is not None:
        a2a_permute.clear_a2a_permute_workspaces()

    current_omni_platform.release_ring_kv_comms()

    if vllm_parallel_state._DP and vllm_parallel_state._DP is not _DP:
        vllm_parallel_state._DP.destroy()
    vllm_parallel_state._DP = None

    if _DP:
        _DP.destroy()
    _DP = None

    if _FS:
        _FS.destroy()
    _FS = None

    if _HSDP_REPLICATE:
        _HSDP_REPLICATE.destroy()
    _HSDP_REPLICATE = None

    global _VAE_ENCODER_GROUP
    if _VAE_ENCODER_GROUP is not None:
        _VAE_ENCODER_GROUP.destroy()
    _VAE_ENCODER_GROUP = None
    if _TEXT_ENCODER_TP:
        _TEXT_ENCODER_TP.destroy()
    _TEXT_ENCODER_TP = None

    if _CFG:
        _CFG.destroy()
    _CFG = None

    if vllm_parallel_state._PCP and vllm_parallel_state._PCP is not _SP:
        vllm_parallel_state._PCP.destroy()
    vllm_parallel_state._PCP = None

    if _SP:
        _SP.destroy()
    _SP = None

    if vllm_parallel_state._TP:
        vllm_parallel_state._TP.destroy()
    vllm_parallel_state._TP = None

    if vllm_parallel_state._EP:
        vllm_parallel_state._EP.destroy()
    vllm_parallel_state._EP = None
    _EXPERT_PARALLEL_GROUP_RANKS = None

    if vllm_parallel_state._PP and vllm_parallel_state._PP is not _PP:
        vllm_parallel_state._PP.destroy()
    vllm_parallel_state._PP = None

    if _PP:
        _PP.destroy()
    _PP = None


class BorrowedWorld:
    """Track coordinators created while attaching to a caller's default process group."""

    def __enter__(self):
        self.omni = _WORLD
        self.vllm = vllm_parallel_state._WORLD
        self.node_count = vllm_parallel_state._NODE_COUNT
        self.inner = vllm_parallel_state._INNER_DP_WORLD

    def __exit__(self, *args):
        self.created_omni = _WORLD if self.omni is None else None
        self.created_vllm = vllm_parallel_state._WORLD if self.vllm is None else None
        current = vllm_parallel_state._INNER_DP_WORLD
        self.created_inner = current if current is not self.inner else None

    def close(self) -> None:
        global _WORLD
        if self.created_inner is not None and vllm_parallel_state._INNER_DP_WORLD is self.created_inner:
            vllm_parallel_state._INNER_DP_WORLD = self.inner
            if self.created_inner is not vllm_parallel_state._WORLD:
                self.created_inner.destroy()
        if self.created_omni is not None and _WORLD is self.created_omni:
            _WORLD = None
            self.created_omni.destroy()
        if self.created_vllm is not None and vllm_parallel_state._WORLD is self.created_vllm:
            vllm_parallel_state._WORLD = None
            vllm_parallel_state._NODE_COUNT = self.node_count
            self.created_vllm.destroy()


def destroy_distributed_environment():
    global _WORLD
    if _WORLD:
        _WORLD.destroy()
    _WORLD = None
    # We only need to destroy / clear the Omni world; this takes care of the torch process groups
    vllm_parallel_state.destroy_distributed_environment()


def destroy_distributed_env():
    if model_parallel_is_initialized():
        destroy_model_parallel()
    destroy_distributed_environment()
