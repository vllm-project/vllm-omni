# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Tests for Ulysses + Ring sequence-parallel attention correctness.

What is tested
--------------
* ``test_sequence_parallel`` verifies that the ``Attention`` layer produces
  numerically equivalent results whether the sequence is processed on a single
  rank (baseline, SP=1) or sharded across multiple ranks via Ulysses / Ring /
  AllGather-KV SP.  The test spawns two separate multi-process runs with
  ``torch.multiprocessing.spawn``:
  1. Baseline   – world_size=1, no SP.
  2. SP run     – world_size=ulysses_degree*ring_degree*allgather_degree, each
                  rank holds a contiguous slice of the full sequence.
  After both runs, rank-0 output tensors are compared element-wise with a
  tolerance appropriate for the dtype (bfloat16).

* The ``_Mock*`` tests pin the communication contract of the parallel attention
  strategies on CPU, without a GPU or a process group.  For the composed
  Ulysses x AllGather-KV strategy in particular they assert the *ordering* of
  the collectives (Ulysses first, then the K/V AllGather, then joint re-attach),
  which the multi-process equivalence test cannot observe on its own: softmax
  attention is invariant to a permutation of the K/V slots, so a wrong region
  order only shows up when a mask or sparse index makes the slot position
  meaningful.

SP-plan hooks are NOT applied in this test
------------------------------------------
``ForwardContext.sp_plan_hooks_applied`` remains ``False``.  As a result,
``ForwardContext.sp_active`` falls back to the "no hooks" branch: SP is
considered active whenever ``parallel_config.sequence_parallel_size > 1``.
This makes the test self-contained and suitable for standalone CI runs that
do not exercise the full model-registry pipeline.
"""

import os
import pickle
import tempfile
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
import torch.distributed

from tests.helpers.mark import hardware_marks, hardware_test
from vllm_omni.diffusion import forward_context
from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionImpl,
    AttentionMetadata,
    PackedPaddingMetadata,
    QueryRange,
)
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.attention.backends.flash_attn_hub import FlashAttention3HubImpl, FlashAttentionHubImpl
from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
from vllm_omni.diffusion.attention.layer import Attention
from vllm_omni.diffusion.attention.parallel.allgather_kv import (
    AllGatherKVParallelAttention,
)
from vllm_omni.diffusion.attention.parallel.ulysses import UlyssesParallelAttention
from vllm_omni.diffusion.attention.parallel.ulysses_allgather import (
    UlyssesAllGatherKVParallelAttention,
)
from vllm_omni.diffusion.config import set_current_diffusion_config
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionScheduleConfig,
    AttentionSpec,
    DiffusionParallelConfig,
    OmniDiffusionConfig,
)
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.distributed.parallel_state import (
    destroy_distributed_env,
    init_distributed_environment,
    initialize_model_parallel,
)
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, SequenceParallelInput
from vllm_omni.diffusion.forward_context import set_forward_context
from vllm_omni.diffusion.hooks.sequence_parallel import SequenceParallelSplitHook
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


def update_environment_variables(envs_dict: dict[str, str]):
    """Update multiple environment variables with logging."""
    for k, v in envs_dict.items():
        os.environ[k] = v


def seed_everything(seed: int):
    torch.manual_seed(seed)
    current_omni_platform.manual_seed(seed)


def _sp_kind_label(ulysses_degree: int, ring_degree: int, allgather_degree: int) -> str:
    if allgather_degree > 1 and ulysses_degree > 1:
        return f"ulysses={ulysses_degree}, allgather={allgather_degree}"
    if allgather_degree > 1:
        return f"allgather={allgather_degree}"
    return f"ulysses={ulysses_degree}, ring={ring_degree}"


class TestAttentionModel(torch.nn.Module):
    """Test model using Attention layer."""

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        hidden_size: int,
        causal: bool = False,
        num_kv_heads: int | None = None,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        use_sync: bool = False,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_size = head_size
        self.hidden_size = hidden_size
        self.attention = Attention(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=1.0 / (head_size**0.5),
            num_kv_heads=num_kv_heads,
            scatter_idx=scatter_idx,
            gather_idx=gather_idx,
            use_sync=use_sync,
        )
        # Linear projection layers for Q, K, V
        self.q_proj = torch.nn.Linear(hidden_size, num_heads * head_size)
        self.k_proj = torch.nn.Linear(hidden_size, (num_kv_heads or num_heads) * head_size)
        self.v_proj = torch.nn.Linear(hidden_size, (num_kv_heads or num_heads) * head_size)
        self.o_proj = torch.nn.Linear(num_heads * head_size, hidden_size)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass through attention layer."""
        batch_size, seq_len, _ = hidden_states.shape

        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape to (batch_size, seq_len, num_heads, head_size)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_size)
        k = k.view(batch_size, seq_len, k.shape[-1] // self.head_size, self.head_size)
        v = v.view(batch_size, seq_len, v.shape[-1] // self.head_size, self.head_size)

        # Apply attention
        attn_output = self.attention(q, k, v)

        # Reshape back and project
        attn_output = attn_output.view(batch_size, seq_len, -1)
        output = self.o_proj(attn_output)

        return output


class TestMultiLayerAttentionModel(torch.nn.Module):
    """Test model with multiple attention layers."""

    def __init__(
        self,
        num_layers: int,
        num_heads: int,
        head_size: int,
        hidden_size: int,
        causal: bool = True,
        num_kv_heads: int | None = None,
        scatter_idx: int = 2,
        gather_idx: int = 1,
        use_sync: bool = False,
    ):
        super().__init__()
        self.num_layers = num_layers
        self.layers = torch.nn.ModuleList(
            [
                TestAttentionModel(
                    num_heads=num_heads,
                    head_size=head_size,
                    hidden_size=hidden_size,
                    causal=causal,
                    num_kv_heads=num_kv_heads,
                    scatter_idx=scatter_idx,
                    gather_idx=gather_idx,
                    use_sync=use_sync,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward pass through multiple attention layers."""
        for layer in self.layers:
            hidden_states = hidden_states + layer(hidden_states)
        return hidden_states


class _MockAllGatherSPGroup:
    def __init__(self, *, rank: int, gather_chunks: list[list[torch.Tensor]]) -> None:
        self.allgather_group = object()
        self.allgather_world_size = len(gather_chunks[0])
        self.allgather_rank = rank
        self._gather_chunks = list(gather_chunks)
        self.gathered_input_shapes: list[tuple[int, ...]] = []

    def all_gather(self, input_: torch.Tensor, dim: int = 0, separate_tensors: bool = False, group=None):
        assert not separate_tensors
        assert group is self.allgather_group
        self.gathered_input_shapes.append(tuple(input_.shape))
        chunks = self._gather_chunks.pop(0)
        return torch.cat(chunks, dim=dim)


def _joint_mask_worker(rank: int, impl_cls: type[AttentionImpl], init_method: str):
    init_distributed_environment(world_size=2, rank=rank, distributed_init_method=init_method)
    try:
        initialize_model_parallel(sequence_parallel_size=2, allgather_degree=2)
        strategy = AllGatherKVParallelAttention(parallel_state.get_sp_group())
        impl = impl_cls(num_heads=1, head_size=64, softmax_scale=0.125)
        query = torch.zeros(2, 2, 1, 64, device=current_omni_platform.get_torch_device(rank), dtype=torch.bfloat16)
        device = query.device
        joint = torch.zeros(2, 4, 1, 64, device=device, dtype=query.dtype)
        joint_mask = torch.tensor([[True, True, True, False], [True, False, False, False]], device=device)
        for joint_strategy in ("front", "rear"):
            metadata = AttentionMetadata(
                joint_attn_mask=joint_mask,
                joint_query=joint,
                joint_key=joint,
                joint_value=joint_mask[:, :, None, None].expand_as(joint).to(query.dtype),
                joint_strategy=joint_strategy,
            )
            q, k, v, metadata, _ = strategy.pre_attention(query, query, torch.ones_like(query), metadata)
            output = impl.forward(q, k, v, metadata)
            torch.testing.assert_close(output, torch.ones_like(output))
            expected_equal_qk = torch.ones_like(v) if impl_cls is SDPAImpl else v
            torch.testing.assert_close(impl.forward(k, k, v, metadata), expected_equal_qk, atol=0, rtol=1e-2)
    finally:
        destroy_distributed_env()


@pytest.mark.parametrize(
    "impl_cls",
    [
        pytest.param(
            FlashAttentionImpl, marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=2)
        ),
        pytest.param(SDPAImpl, marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325", "xpu": "B60"}, num_cards=2)),
        pytest.param(
            FlashAttentionHubImpl,
            marks=hardware_marks(res={"cuda": ["L4", "RTX5090"]}, num_cards=2),
        ),
        pytest.param(FlashAttention3HubImpl, marks=hardware_marks(res={"cuda": "H100"}, num_cards=2)),
    ],
)
def test_allgather_joint_key_mask_reaches_backend(impl_cls, tmp_path):
    from vllm_omni.diffusion.attention.backends.utils.fa import _is_hopper

    if current_omni_platform.get_device_count() < 2:
        pytest.skip("AllGather-KV requires two devices")
    if issubclass(impl_cls, FlashAttentionHubImpl) and not current_omni_platform.is_cuda():
        pytest.skip("FlashAttention Hub requires CUDA GPUs")
    if impl_cls is FlashAttention3HubImpl and not _is_hopper():
        pytest.skip("FA3 Hub requires Hopper GPUs")
    torch.multiprocessing.spawn(_joint_mask_worker, args=(impl_cls, f"file://{tmp_path}/store"), nprocs=2)


@pytest.mark.cpu
@pytest.mark.parametrize("mask_shape", [(2, 4), (1, 6), (1, 2, 6)])
def test_allgather_preserves_existing_full_mask(mask_shape):
    key = torch.zeros(1, mask_shape[-1], 1, 1)
    mask = torch.ones(mask_shape, dtype=torch.bool)
    metadata = AttentionMetadata(attn_mask=mask, joint_key=key[:, :2] if mask_shape[-1] == 6 else None)
    assert AllGatherKVParallelAttention._merge_joint_attn_mask(metadata, key) is metadata
    assert metadata.attn_mask is mask


@pytest.mark.cpu
def test_allgather_kv_slices_full_dense_mask_to_local_query_rows():
    rank = 1
    joint_len = 1
    img_seq_local = 2
    img_seq_full = 4
    key_chunks = [
        torch.full((1, img_seq_local, 1, 1), 10.0),
        torch.full((1, img_seq_local, 1, 1), 20.0),
    ]
    value_chunks = [
        torch.full((1, img_seq_local, 1, 1), 30.0),
        torch.full((1, img_seq_local, 1, 1), 40.0),
    ]
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
    )

    query = torch.zeros((1, img_seq_local, 1, 1))
    key = key_chunks[rank]
    value = value_chunks[rank]
    joint = torch.ones((1, joint_len, 1, 1))
    mask = torch.arange((joint_len + img_seq_full) * (joint_len + img_seq_full))
    mask = (mask % 2 == 0).view(1, 1, joint_len + img_seq_full, joint_len + img_seq_full)
    metadata = AttentionMetadata(
        attn_mask=mask,
        joint_query=joint,
        joint_key=joint,
        joint_value=joint,
        joint_strategy="front",
    )

    q_local, k_full, v_full, metadata_local, _ = strategy.pre_attention(query, key, value, metadata)

    expected_rows = torch.cat(
        [
            mask[..., :joint_len, :],
            mask[
                ...,
                joint_len + rank * img_seq_local : joint_len + (rank + 1) * img_seq_local,
                :,
            ],
        ],
        dim=-2,
    )
    assert q_local.shape[1] == joint_len + img_seq_local
    assert k_full.shape[1] == joint_len + img_seq_full
    assert v_full.shape[1] == joint_len + img_seq_full
    torch.testing.assert_close(k_full[:, joint_len:], torch.cat(key_chunks, dim=1))
    torch.testing.assert_close(v_full[:, joint_len:], torch.cat(value_chunks, dim=1))
    assert metadata_local is not None
    assert torch.equal(metadata_local.attn_mask, expected_rows)


def _packed_metadata(cu: list[int], max_len: int, valid_kv_length: int | None = None, **kwargs):
    extra = {
        "cu_seqlens_q": torch.tensor(cu, dtype=torch.int32),
        "cu_seqlens_k": torch.tensor(cu, dtype=torch.int32),
        "max_seqlen_q": max_len,
        "max_seqlen_k": max_len,
    }
    if valid_kv_length is not None:
        extra["valid_kv_length"] = valid_kv_length
    return AttentionMetadata(extra=extra, **kwargs)


@pytest.mark.cpu
def test_allgather_kv_remaps_packed_query_boundaries():
    """Packed backends consume cu_seqlens_q, not query_ranges: remap per rank.

    The review's example: two packed requests of 8 and 4 tokens, global
    boundaries [0, 8, 12], allgather_degree=2. Rank 0 holds Q rows 0-5 of
    request A; rank 1 holds A6 A7 | B0..B3. Each document keeps one local
    entry (zero-length on rank 0 for B) so the one-to-one pairing with the
    global cu_seqlens_k documents survives.
    """
    img_seq_local = 6
    img_seq_full = 12
    cu = [0, 8, 12]
    expected = {0: [0, 6, 6], 1: [0, 2, 6]}
    expected_max_q = {0: 6, 1: 4}  # exact per-rank maxima, for reference

    for rank in (0, 1):
        key_chunks = [torch.zeros((1, img_seq_local, 1, 1)) for _ in range(2)]
        value_chunks = [torch.zeros_like(chunk) for chunk in key_chunks]
        strategy = AllGatherKVParallelAttention(
            _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
        )
        metadata = _packed_metadata(cu, max_len=8)
        query = torch.zeros((1, img_seq_local, 1, 1))

        q_local, k_full, _, metadata_local, _ = strategy.pre_attention(
            query, key_chunks[rank], value_chunks[rank], metadata
        )

        assert q_local.shape[1] == img_seq_local
        assert k_full.shape[1] == img_seq_full
        assert metadata_local is not None
        assert metadata_local.query_ranges is not None
        assert metadata_local.extra["cu_seqlens_q"].tolist() == expected[rank]
        # Key side stays global: K/V were gathered.
        assert metadata_local.extra["cu_seqlens_k"].tolist() == cu
        # max_seqlen_q keeps the producer bound (a safe upper bound of every
        # local segment, e.g. >= expected_max_q[rank], without a host sync).
        assert metadata_local.extra["max_seqlen_q"] >= expected_max_q[rank]
        assert metadata_local.extra["max_seqlen_q"] == 8


@pytest.mark.cpu
def test_allgather_kv_packed_document_without_local_rows_keeps_entry():
    """A document fully outside this rank's span keeps a zero-length entry.

    Docs [0, 4, 12] with allgather_degree=2: rank 1's span [6, 12) holds no
    row of document 0, which must still appear as a zero-length entry so the
    Q/K document pairing stays one-to-one.
    """
    img_seq_local = 6
    rank = 1
    cu = [0, 4, 12]
    key_chunks = [torch.zeros((1, img_seq_local, 1, 1)) for _ in range(2)]
    value_chunks = [torch.zeros_like(chunk) for chunk in key_chunks]
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
    )
    metadata = _packed_metadata(cu, max_len=8)

    _, _, _, metadata_local, _ = strategy.pre_attention(
        torch.zeros((1, img_seq_local, 1, 1)), key_chunks[rank], value_chunks[rank], metadata
    )

    assert metadata_local is not None
    local_cu = metadata_local.extra["cu_seqlens_q"].tolist()
    assert local_cu == [0, 0, 6], "document 0 must keep a zero-length local entry"
    assert metadata_local.extra["cu_seqlens_k"].tolist() == cu


@pytest.mark.cpu
def test_allgather_kv_packed_single_request_with_padding():
    """The [real, pad] single-document packing narrows to the local valid prefix.

    Global packing [0, 10] with 8 valid rows (valid_kv_length=8) and
    allgather_degree=2: each rank owns 5 rows, of which rank 0 has 5 valid
    and rank 1 has 3. packed_padding narrows q_length accordingly while the
    key side keeps the global valid prefix.
    """
    img_seq_local = 5
    cu = [0, 10]
    for rank, local_valid in ((0, 5), (1, 3)):
        key_chunks = [torch.zeros((1, img_seq_local, 1, 1)) for _ in range(2)]
        value_chunks = [torch.zeros_like(chunk) for chunk in key_chunks]
        strategy = AllGatherKVParallelAttention(
            _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
        )
        cu_q = torch.tensor(cu, dtype=torch.int32)
        metadata = _packed_metadata(
            cu,
            max_len=8,
            valid_kv_length=8,
            packed_padding=PackedPaddingMetadata(
                q_length=8,
                kv_length=8,
                cu_seqlens_q=cu_q[:2].clone(),
                cu_seqlens_k=cu_q[:2].clone(),
            ),
        )

        _, _, _, metadata_local, _ = strategy.pre_attention(
            torch.zeros((1, img_seq_local, 1, 1)), key_chunks[rank], value_chunks[rank], metadata
        )

        assert metadata_local is not None
        assert metadata_local.extra["cu_seqlens_q"].tolist() == [0, img_seq_local]
        packed = metadata_local.packed_padding
        assert packed is not None
        assert packed.q_length == local_valid
        assert packed.kv_length == 8, "key side keeps the global valid prefix"
        assert packed.cu_seqlens_q.tolist() == [0, img_seq_local]
        assert packed.cu_seqlens_k.tolist() == [0, 10]


@pytest.mark.cpu
def test_allgather_kv_rejects_packed_metadata_with_joint():
    """Packed cu_seqlens combined with joint attention is undefined; fail closed."""
    rank = 1
    joint_len = 1
    img_seq_local = 2
    key_chunks = [torch.zeros((1, img_seq_local, 1, 1)) for _ in range(2)]
    value_chunks = [torch.zeros_like(chunk) for chunk in key_chunks]
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
    )
    joint = torch.ones((1, joint_len, 1, 1))
    metadata = _packed_metadata([0, 4], max_len=4)
    metadata.joint_query = joint
    metadata.joint_key = joint
    metadata.joint_value = joint

    with pytest.raises(NotImplementedError, match="packed cu_seqlens_q combined with joint"):
        strategy.pre_attention(torch.zeros((1, img_seq_local, 1, 1)), key_chunks[rank], value_chunks[rank], metadata)


@pytest.mark.cpu
def test_allgather_kv_slices_rear_joint_dense_mask():
    rank = 1
    joint_len = 1
    img_seq_local = 2
    img_seq_full = 4
    key_chunks = [torch.zeros((1, img_seq_local, 1, 1)) for _ in range(2)]
    value_chunks = [torch.zeros_like(chunk) for chunk in key_chunks]
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks]),
    )
    query = torch.zeros((1, img_seq_local, 1, 1))
    joint = torch.ones((1, joint_len, 1, 1))
    mask = torch.arange((img_seq_full + joint_len) ** 2)
    mask = (mask % 2 == 0).view(1, 1, img_seq_full + joint_len, img_seq_full + joint_len)
    metadata = AttentionMetadata(
        attn_mask=mask,
        joint_query=joint,
        joint_key=joint,
        joint_value=joint,
        joint_strategy="rear",
    )

    q_local, _, _, metadata_local, _ = strategy.pre_attention(query, key_chunks[rank], value_chunks[rank], metadata)

    img_start = rank * img_seq_local
    expected_rows = torch.cat(
        [
            mask[..., img_start : img_start + img_seq_local, :],
            mask[..., img_seq_full : img_seq_full + joint_len, :],
        ],
        dim=-2,
    )
    assert q_local.shape[1] == img_seq_local + joint_len
    assert metadata_local is not None
    assert torch.equal(metadata_local.attn_mask, expected_rows)


@pytest.mark.cpu
def test_allgather_kv_rejects_invalid_joint_strategy():
    chunks = [[torch.zeros((1, 2, 1, 1)) for _ in range(2)] for _ in range(2)]
    strategy = AllGatherKVParallelAttention(_MockAllGatherSPGroup(rank=0, gather_chunks=chunks))
    joint = torch.ones((1, 1, 1, 1))
    metadata = AttentionMetadata(
        joint_query=joint,
        joint_key=joint,
        joint_value=joint,
        joint_strategy="back",
    )

    with pytest.raises(ValueError, match="Unsupported joint_strategy"):
        strategy.pre_attention(torch.zeros((1, 2, 1, 1)), chunks[0][0], chunks[1][0], metadata)


@pytest.mark.cpu
def test_allgather_kv_preserves_global_spans_and_sets_query_ranges():
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(
            rank=1,
            gather_chunks=[
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
            ],
        ),
    )
    query = torch.zeros((1, 2, 1, 1))
    key = torch.zeros((1, 2, 1, 1))
    value = torch.zeros((1, 2, 1, 1))
    joint = torch.ones((1, 1, 1, 1))
    metadata = AttentionMetadata(
        joint_query=joint,
        joint_key=joint,
        joint_value=joint,
        full_attn_spans=[
            [
                (0, 1),  # joint span: kept on every rank.
                (2, 5),  # image span crossing rank 0 and rank 1 image shards.
            ]
        ],
    )

    _, _, _, metadata_out, _ = strategy.pre_attention(query, key, value, metadata)

    assert metadata_out is not None
    assert metadata_out.full_attn_spans == [[(0, 1), (2, 5)]]
    assert metadata_out.query_ranges == (
        QueryRange(0, 1, 0),
        QueryRange(1, 3, 3),
    )


@pytest.mark.cpu
def test_allgather_kv_query_ranges_include_reused_prefix_offset():
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(
            rank=1,
            gather_chunks=[
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
            ],
        ),
    )
    query = torch.zeros((1, 2, 1, 1))
    key = torch.zeros((1, 2, 1, 1))
    value = torch.zeros((1, 2, 1, 1))
    joint_query = torch.ones((1, 1, 1, 1))
    # K/V retain two reused AR-prefix tokens that have already been removed
    # from Q and from the attention mask's query rows.
    joint_key = torch.ones((1, 3, 1, 1))
    joint_value = torch.ones((1, 3, 1, 1))
    mask = torch.arange(5 * 7).view(1, 1, 5, 7)
    metadata = AttentionMetadata(
        attn_mask=mask,
        joint_query=joint_query,
        joint_key=joint_key,
        joint_value=joint_value,
        full_attn_spans=[[(0, 7)]],
    )

    _, _, _, metadata_out, _ = strategy.pre_attention(query, key, value, metadata)

    assert metadata_out is not None
    assert metadata_out.query_ranges == (
        QueryRange(0, 1, 2),
        QueryRange(1, 3, 5),
    )
    expected_mask = torch.cat([mask[..., :1, :], mask[..., 3:5, :]], dim=-2)
    assert torch.equal(metadata_out.attn_mask, expected_mask)


@pytest.mark.cpu
def test_allgather_kv_allows_empty_full_attn_spans():
    strategy = AllGatherKVParallelAttention(
        _MockAllGatherSPGroup(
            rank=0,
            gather_chunks=[
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
                [torch.zeros((1, 2, 1, 1)), torch.zeros((1, 2, 1, 1))],
            ],
        ),
    )
    query = torch.zeros((1, 2, 1, 1))
    key = torch.zeros((1, 2, 1, 1))
    value = torch.zeros((1, 2, 1, 1))
    metadata = AttentionMetadata(full_attn_spans=[[]])

    _, _, _, metadata_out, _ = strategy.pre_attention(query, key, value, metadata)

    assert metadata_out is not None
    assert metadata_out.full_attn_spans == [[]]
    assert metadata_out.query_ranges == (QueryRange(0, 2, 0),)


@pytest.mark.cpu
def test_allgather_kv_keeps_gathered_kv_compressed_for_gqa():
    rank = 0
    img_seq_local = 2
    kv_heads = 2
    repeat_num = 2
    q_heads = kv_heads * repeat_num
    key_chunks = [
        torch.arange(1 * img_seq_local * kv_heads * 1, dtype=torch.float32).view(1, img_seq_local, kv_heads, 1),
        torch.arange(100, 100 + 1 * img_seq_local * kv_heads * 1, dtype=torch.float32).view(
            1, img_seq_local, kv_heads, 1
        ),
    ]
    value_chunks = [chunk + 1000 for chunk in key_chunks]
    sp_group = _MockAllGatherSPGroup(rank=rank, gather_chunks=[key_chunks, value_chunks])
    strategy = AllGatherKVParallelAttention(sp_group)

    query = torch.zeros((1, img_seq_local, q_heads, 1))
    _, k_full, v_full, _, _ = strategy.pre_attention(query, key_chunks[rank], value_chunks[rank], AttentionMetadata())

    assert sp_group.gathered_input_shapes == [
        (1, img_seq_local, kv_heads, 1),
        (1, img_seq_local, kv_heads, 1),
    ]
    assert k_full.shape == (1, img_seq_local * 2, kv_heads, 1)
    assert v_full.shape == (1, img_seq_local * 2, kv_heads, 1)
    expected_key = torch.cat(key_chunks, dim=1)
    expected_value = torch.cat(value_chunks, dim=1)
    torch.testing.assert_close(k_full, expected_key)
    torch.testing.assert_close(v_full, expected_value)


class _MockComposedSPGroup(_MockAllGatherSPGroup):
    """AllGather SP-group stub extended with the Ulysses sub-group fields."""

    def __init__(self, *, rank: int, allgather_world_size: int, gather_chunks: list[list[torch.Tensor]]) -> None:
        super().__init__(rank=rank, gather_chunks=gather_chunks)
        self.allgather_world_size = allgather_world_size
        self.ulysses_group = object()
        self.ulysses_world_size = 2
        self.ulysses_rank = rank % 2


@pytest.mark.cpu
def test_composed_strategy_orders_ulysses_before_allgather(monkeypatch):
    """K/V must be gathered *after* the Ulysses reshard, and joint K/V after that.

    Gathering pre-Ulysses shards would concatenate the strided head layout of
    different regions (a permuted sequence), and folding joint K/V in before the
    gather would replicate them once per AllGather rank. Both are pinned here by
    the recorded gather shapes and the final key length.
    """
    rank = 1
    img_local = 2  # S / (U * A), the rank's own shard
    region = 4  # S / A, after the Ulysses all-to-all
    heads_local = 2
    joint_len = 1
    head_dim = 1

    key_chunks = [torch.full((1, region, heads_local, head_dim), 10.0 + i) for i in range(2)]
    value_chunks = [torch.full((1, region, heads_local, head_dim), 20.0 + i) for i in range(2)]
    sp_group = _MockComposedSPGroup(rank=rank, allgather_world_size=2, gather_chunks=[key_chunks, value_chunks])

    seen: dict[str, object] = {}

    def fake_pre_attention(self, query, key, value, attn_metadata, defer_joint=False):
        seen["defer_joint"] = defer_joint
        seen["ulysses_input_seq_len"] = query.shape[1]
        joint = torch.ones(1, joint_len, heads_local, head_dim)
        if attn_metadata is not None:
            attn_metadata.joint_query = joint
            attn_metadata.joint_key = joint
            attn_metadata.joint_value = joint
        return (
            torch.zeros(1, region, heads_local, head_dim),
            torch.full((1, region, heads_local, head_dim), 10.0 + rank),
            torch.full((1, region, heads_local, head_dim), 20.0 + rank),
            attn_metadata,
            "ulysses-ctx",
        )

    def fake_post_attention(self, attn_output, ctx):
        seen["post_ctx"] = ctx
        return attn_output

    monkeypatch.setattr(UlyssesParallelAttention, "pre_attention", fake_pre_attention)
    monkeypatch.setattr(UlyssesParallelAttention, "post_attention", fake_post_attention)

    strategy = UlyssesAllGatherKVParallelAttention(sp_group, scatter_idx=2, gather_idx=1, use_sync=False)
    # Skip the one-time region-length collective: it is covered separately.
    strategy._validated_region_len = region

    query = torch.zeros(1, img_local, 4, head_dim)
    key = torch.zeros(1, img_local, 4, head_dim)
    value = torch.zeros(1, img_local, 4, head_dim)

    q_out, k_out, v_out, _, ctx = strategy.pre_attention(query, key, value, AttentionMetadata(joint_strategy="front"))

    assert seen["defer_joint"] is True
    assert seen["ulysses_input_seq_len"] == img_local, "Ulysses must see the local shard, not the gathered one"
    # The gather consumed post-Ulysses K/V, exactly once each, on the AllGather group.
    assert sp_group.gathered_input_shapes == [(1, region, heads_local, head_dim)] * 2
    # Joint K/V are re-attached after the gather, so they appear exactly once.
    assert k_out.shape[1] == joint_len + 2 * region
    assert v_out.shape[1] == joint_len + 2 * region
    assert q_out.shape[1] == joint_len + region
    torch.testing.assert_close(k_out[:, joint_len:], torch.cat(key_chunks, dim=1))
    torch.testing.assert_close(v_out[:, joint_len:], torch.cat(value_chunks, dim=1))

    # The reverse transform stays Ulysses', on the same ctx.
    assert strategy.post_attention(q_out, ctx) is q_out
    assert seen["post_ctx"] == "ulysses-ctx"
    assert strategy.name == "ulysses_allgather_kv"


@pytest.mark.cpu
def test_composed_strategy_normalizes_image_only_mask(monkeypatch):
    """A 2D image-only mask must cover the gathered *global* image keys.

    With ``_merge_joint_attn_mask`` owning all 2D key-mask handling there is
    no blanket 2D rejection anymore: the mask is validated against the
    rebuilt global image layout and normalized in place. A shard-local or
    stale-length mask fails closed.
    """
    region = 4
    make = _composed_mask_mocks(monkeypatch, region=region, joint_len=1, joint_fields=())
    query = torch.zeros(1, 2, 4, 1)

    img_mask = torch.tensor([[True, True, False, True, True, True, True, True]])
    _, strategy = make()
    _, k_out, _, merged, _ = strategy.pre_attention(query, query, query, AttentionMetadata(attn_mask=img_mask))

    assert k_out.shape[1] == 2 * region
    assert merged.attn_mask is not None
    assert merged.attn_mask.shape == (1, 2 * region)
    assert merged.attn_mask.dtype == torch.bool
    torch.testing.assert_close(merged.attn_mask, img_mask)

    _, strategy = make()
    with pytest.raises(ValueError, match="global image keys"):
        strategy.pre_attention(
            query, query, query, AttentionMetadata(attn_mask=torch.ones(1, 2 * region - 1, dtype=torch.bool))
        )


def _composed_mask_mocks(
    monkeypatch,
    *,
    rank: int = 1,
    region: int = 4,
    heads_local: int = 2,
    joint_len: int = 1,
    joint_fields: tuple[str, ...] = ("query", "key", "value"),
):
    """Wire the composed strategy to a fake Ulysses half and mocked gathers.

    Returns a factory building a fresh (sp_group, strategy) pair; each
    ``pre_attention`` call consumes one key-chunks and one value-chunks list.
    ``joint_fields`` picks which joint tensors the deferred Ulysses records:
    the default records all three, ``("key", "value")`` mimics cached-KV reuse
    (empty joint query), and ``()`` records none.
    """
    head_dim = 1

    def make():
        key_chunks = [torch.full((1, region, heads_local, head_dim), 10.0 + i) for i in range(2)]
        value_chunks = [torch.full((1, region, heads_local, head_dim), 20.0 + i) for i in range(2)]
        sp_group = _MockComposedSPGroup(rank=rank, allgather_world_size=2, gather_chunks=[key_chunks, value_chunks])
        return sp_group, UlyssesAllGatherKVParallelAttention(sp_group, scatter_idx=2, gather_idx=1, use_sync=False)

    def fake_pre_attention(self, query, key, value, attn_metadata, defer_joint=False):
        if attn_metadata is not None and joint_fields:
            joint = torch.ones(1, joint_len, heads_local, head_dim)
            if "query" in joint_fields:
                attn_metadata.joint_query = joint
            if "key" in joint_fields:
                attn_metadata.joint_key = joint
            if "value" in joint_fields:
                attn_metadata.joint_value = joint
        return (
            torch.zeros(1, region, heads_local, head_dim),
            torch.full((1, region, heads_local, head_dim), 10.0 + rank),
            torch.full((1, region, heads_local, head_dim), 20.0 + rank),
            attn_metadata,
            "ulysses-ctx",
        )

    monkeypatch.setattr(UlyssesParallelAttention, "pre_attention", fake_pre_attention)
    monkeypatch.setattr(UlyssesParallelAttention, "post_attention", lambda self, attn_output, ctx: attn_output)
    return make


@pytest.mark.cpu
@pytest.mark.parametrize("strategy_cls", [AllGatherKVParallelAttention, UlyssesAllGatherKVParallelAttention])
@pytest.mark.parametrize(
    ("joint_strategy", "joint_len", "joint_mask", "image_mask", "expected"),
    [
        ("front", 0, [[]], None, None),
        ("front", 1, [[False]], None, [[False, True, True, True, True]]),
        ("rear", 1, [[False]], None, [[True, True, True, True, False]]),
        ("front", 1, None, [[True, False, True, True]], [[True, True, False, True, True]]),
        ("front", 1, [[False]], [[True, False, True, True]], [[False, True, False, True, True]]),
        ("rear", 1, [[False]], [[True, False, True, True]], [[True, False, True, True, False]]),
    ],
)
def test_allgather_merges_joint_masks(strategy_cls, joint_strategy, joint_len, joint_mask, image_mask, expected):
    """Both strategies merge against final keys, preserving empty and padded masks."""
    metadata = AttentionMetadata(
        attn_mask=None if image_mask is None else torch.tensor(image_mask),
        joint_attn_mask=None if joint_mask is None else torch.tensor(joint_mask, dtype=torch.bool),
        joint_key=torch.zeros(1, joint_len, 1, 1),
        joint_strategy=joint_strategy,
    )
    merged = strategy_cls._merge_joint_attn_mask(metadata, torch.zeros(1, joint_len + 4, 1, 1))
    assert merged is not None
    torch.testing.assert_close(merged.attn_mask, None if expected is None else torch.tensor(expected))


@pytest.mark.cpu
def test_composed_strategy_sizes_joint_mask_from_joint_key(monkeypatch):
    """Cached-KV reuse: ``joint_query`` may be empty, but joint K/V still gather.

    The joint mask segment must be sized from ``joint_key`` (1 key here), not
    from the absent joint query, and the image side must be True-filled to the
    gathered global image length.
    """
    region, joint_len = 4, 1
    make = _composed_mask_mocks(monkeypatch, region=region, joint_len=joint_len, joint_fields=("key", "value"))
    query = torch.zeros(1, 2, 4, 1)
    joint_mask = torch.tensor([[False]])

    _, strategy = make()
    q_out, k_out, _, merged, _ = strategy.pre_attention(
        query, query, query, AttentionMetadata(attn_mask=None, joint_attn_mask=joint_mask, joint_strategy="front")
    )
    assert q_out.shape[1] == region, "no joint query rows when joint_query is absent"
    assert k_out.shape[1] == joint_len + 2 * region, "joint keys still participate as keys"
    assert merged.attn_mask is not None
    assert merged.attn_mask.shape == (1, joint_len + 2 * region)
    assert not merged.attn_mask[0, 0]
    assert bool(merged.attn_mask[0, 1:].all())


@pytest.mark.cpu
@pytest.mark.parametrize("strategy_cls", [AllGatherKVParallelAttention, UlyssesAllGatherKVParallelAttention])
@pytest.mark.parametrize(
    ("image_shape", "joint_shape", "error"),
    [
        ((1, 4), (1, 1), "global image keys"),
        ((1, 9), (1, 1), "global image keys"),
        (None, (1, 2), "joint_attn_mask inconsistent"),
        ((2, 8), (1, 1), "global image keys"),
    ],
)
def test_allgather_rejects_inconsistent_2d_masks(strategy_cls, image_shape, joint_shape, error):
    """Shape mismatches fail closed with the expected layout in the message."""
    metadata = AttentionMetadata(
        attn_mask=None if image_shape is None else torch.ones(image_shape, dtype=torch.bool),
        joint_attn_mask=torch.ones(joint_shape, dtype=torch.bool),
        joint_key=torch.zeros(1, 1, 1, 1),
    )
    with pytest.raises(ValueError, match=rf"^{strategy_cls.__name__} .*{error}"):
        strategy_cls._merge_joint_attn_mask(metadata, torch.zeros(1, 9, 1, 1))


@pytest.mark.cpu
def test_composed_strategy_rejects_joint_mask_without_joint_kv(monkeypatch):
    """A joint mask without joint K/V describes keys that never gather."""
    make = _composed_mask_mocks(monkeypatch, region=4, joint_len=1, joint_fields=())
    _, strategy = make()
    query = torch.zeros(1, 2, 4, 1)
    metadata = AttentionMetadata(attn_mask=None, joint_attn_mask=torch.ones(1, 1, dtype=torch.bool))

    with pytest.raises(ValueError, match="without joint K/V"):
        strategy.pre_attention(query, query, query, metadata)


@pytest.mark.cpu
def test_composed_strategy_rejects_4d_mask_with_joint_mask(monkeypatch):
    """A 2D joint mask cannot be merged into a 4D image mask; fail closed."""
    region, joint_len = 4, 1
    make = _composed_mask_mocks(monkeypatch, region=region, joint_len=joint_len)
    _, strategy = make()
    query = torch.zeros(1, 2, 4, 1)
    local_q, full_k = joint_len + region, joint_len + 2 * region
    metadata = AttentionMetadata(
        attn_mask=torch.ones(1, 1, local_q, full_k, dtype=torch.bool),
        joint_attn_mask=torch.ones(1, joint_len, dtype=torch.bool),
        joint_strategy="front",
    )

    with pytest.raises(NotImplementedError, match="cannot merge a 2D joint_attn_mask"):
        strategy.pre_attention(query, query, query, metadata)


@pytest.mark.cpu
def test_composed_strategy_skips_region_len_collective_with_auto_pad(monkeypatch):
    """advanced_uaa + framework-managed auto_pad needs no length collective."""
    make = _composed_mask_mocks(monkeypatch)
    _, strategy = make()

    collective_calls: list[int] = []

    def fake_all_gather(gathered, local, group=None):
        collective_calls.append(1)
        for tensor in gathered:
            tensor.fill_(4)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.parallel.ulysses_allgather.get_ulysses_mode",
        lambda *, default="strict": "advanced_uaa",
    )
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.parallel.ulysses_allgather.is_forward_context_available",
        lambda: True,
    )

    ctx_equal = SimpleNamespace(sp_rank_local_seq_lens_equal=True)
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.parallel.ulysses_allgather.get_forward_context",
        lambda: ctx_equal,
    )
    strategy._assert_equal_region_lengths(4, torch.device("cpu"))
    assert collective_calls == [], "auto_pad contract makes the per-forward collective redundant"

    ctx_unequal = SimpleNamespace(sp_rank_local_seq_lens_equal=False)
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.parallel.ulysses_allgather.get_forward_context",
        lambda: ctx_unequal,
    )
    strategy._assert_equal_region_lengths(4, torch.device("cpu"))
    assert collective_calls == [1], "manual sharding keeps the per-forward check"


@pytest.mark.cpu
def test_composed_strategy_detects_uneven_allgather_regions(monkeypatch):
    """Uneven regions fail closed, and the check is skipped in strict mode."""
    sp_group = _MockComposedSPGroup(
        rank=0,
        allgather_world_size=2,
        gather_chunks=[[torch.zeros(1, 2, 1, 1)] * 2, [torch.zeros(1, 2, 1, 1)] * 2],
    )
    strategy = UlyssesAllGatherKVParallelAttention(sp_group, scatter_idx=2, gather_idx=1, use_sync=False)

    collective_calls: list[int] = []

    def fake_all_gather(gathered, local, group=None):
        collective_calls.append(1)
        for tensor in gathered:
            tensor.fill_(4)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather)

    # Strict mode (default without a forward context): the Ulysses all-to-all
    # already guarantees equal region lengths, so the check costs no collective.
    strategy._assert_equal_region_lengths(4, torch.device("cpu"))
    strategy._assert_equal_region_lengths(4, torch.device("cpu"))
    assert collective_calls == []

    # advanced_uaa: rank-local region lengths may legitimately differ, so the
    # check runs on every call and fails closed when they do.
    monkeypatch.setattr(
        "vllm_omni.diffusion.attention.parallel.ulysses_allgather.get_ulysses_mode",
        lambda *, default="strict": "advanced_uaa",
    )
    uaa_strategy = UlyssesAllGatherKVParallelAttention(sp_group, scatter_idx=2, gather_idx=1, use_sync=False)

    def fake_all_gather_uneven(gathered, local, group=None):
        gathered[0].fill_(4)
        gathered[1].fill_(5)

    monkeypatch.setattr(torch.distributed, "all_gather", fake_all_gather_uneven)
    with pytest.raises(ValueError, match="equally long region"):
        uaa_strategy._assert_equal_region_lengths(4, torch.device("cpu"))


@pytest.mark.parametrize(
    "test_model_cls",
    [
        TestMultiLayerAttentionModel,
    ],
)
@pytest.mark.parametrize(
    ("ulysses_degree", "ring_degree", "allgather_degree", "num_kv_heads"),
    [
        pytest.param(
            2, 2, 1, None, id="ulysses-ring", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=4)
        ),
        pytest.param(
            1, 1, 2, None, id="allgather-kv", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)
        ),
        pytest.param(
            2,
            1,
            2,
            None,
            id="ulysses-allgather-kv",
            marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=4),
        ),
        pytest.param(1, 2, 1, 2, id="ring-gqa", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)),
        pytest.param(1, 2, 1, 1, id="ring-mqa", marks=hardware_marks(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)),
    ],
)
@pytest.mark.parametrize("batch_size", [2])
@pytest.mark.parametrize("seq_len", [16])
@pytest.mark.parametrize("num_heads", [8])
@pytest.mark.parametrize("head_size", [8])
@pytest.mark.parametrize("causal", [False])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("use_sync", [False])
@pytest.mark.parametrize("dynamic", [False])
@pytest.mark.parametrize("use_compile", [False])
def test_sequence_parallel(
    ulysses_degree: int,
    ring_degree: int,
    allgather_degree: int,
    test_model_cls: type[torch.nn.Module],
    dtype: torch.dtype,
    causal: bool,
    use_sync: bool,
    dynamic: bool,
    use_compile: bool,
    batch_size: int,
    seq_len: int,
    num_heads: int,
    head_size: int,
    num_kv_heads: int | None,
):
    """Compare Ulysses/Ring, AllGather-KV and Ulysses x AllGather-KV SP against a single-rank run."""
    sequence_parallel_size = ulysses_degree * ring_degree * allgather_degree

    # Skip if not enough GPUs available
    available_gpus = current_omni_platform.get_device_count()
    if available_gpus < sequence_parallel_size:
        pytest.skip(f"Test requires {sequence_parallel_size} GPUs but only {available_gpus} available")

    # Create temporary files to share results between processes
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp_file:
        baseline_output_file = tmp_file.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp_file:
        sp_output_file = tmp_file.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp_file:
        model_state_file = tmp_file.name
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pkl") as tmp_file:
        input_data_file = tmp_file.name

    try:
        # Step 1: Run without SP (baseline with ulysses_degree=1, ring_degree=1)
        print("\n[Baseline] Running without SP (ulysses_degree=1, ring_degree=1)...")
        torch.multiprocessing.spawn(
            ulysses_attention_on_test_model,
            args=(
                1,  # num_processes = 1 for baseline
                test_model_cls,
                batch_size,
                seq_len,
                num_heads,
                head_size,
                num_kv_heads,
                dtype,
                causal,
                use_sync,
                dynamic,
                use_compile,
                1,  # ulysses_degree = 1
                1,  # ring_degree = 1
                1,  # allgather_degree = 1 (baseline: no AllGather-KV SP)
                1,  # sequence_parallel_size = 1
                baseline_output_file,
                model_state_file,
                input_data_file,
                True,  # is_baseline
            ),
            nprocs=1,
        )

        # Step 2: Run with SP enabled
        print(
            "\n[SP Test] Running with SP "
            f"(ulysses={ulysses_degree}, ring={ring_degree}, allgather={allgather_degree})..."
        )
        torch.multiprocessing.spawn(
            ulysses_attention_on_test_model,
            args=(
                sequence_parallel_size,  # num_processes
                test_model_cls,
                batch_size,
                seq_len,
                num_heads,
                head_size,
                num_kv_heads,
                dtype,
                causal,
                use_sync,
                dynamic,
                use_compile,
                ulysses_degree,
                ring_degree,
                allgather_degree,
                sequence_parallel_size,
                sp_output_file,
                model_state_file,
                input_data_file,
                False,  # is_baseline
            ),
            nprocs=sequence_parallel_size,
        )

        # Step 3: Verify input consistency and compare outputs
        print(f"\n{'=' * 80}")
        print("Verifying input data consistency...")
        with open(input_data_file, "rb") as fh:
            input_data = pickle.load(fh)
        input_checksum = hash(input_data.tobytes())
        print(f"  Input data shape: {input_data.shape}")
        print(f"  Input data checksum: {input_checksum}")
        print("  ✓ Both baseline and SP used the same input data")

        print(f"\n{'=' * 80}")
        print("Comparing outputs between baseline and SP...")
        with open(baseline_output_file, "rb") as fh:
            baseline_output = pickle.load(fh)
        with open(sp_output_file, "rb") as fh:
            sp_output = pickle.load(fh)

        # Convert to tensors for comparison
        baseline_tensor = torch.tensor(baseline_output)
        sp_tensor = torch.tensor(sp_output)

        print(f"  Baseline output shape: {baseline_tensor.shape}")
        print(f"  SP output shape: {sp_tensor.shape}")
        assert baseline_tensor.shape == sp_tensor.shape, "Output shapes must match!"

        # Calculate differences
        abs_diff = torch.abs(baseline_tensor - sp_tensor)
        max_abs_diff = abs_diff.max().item()
        mean_abs_diff = abs_diff.mean().item()

        # Calculate relative difference (avoid division by zero)
        baseline_abs = torch.abs(baseline_tensor)
        relative_diff = abs_diff / (baseline_abs + 1e-8)
        max_relative_diff = relative_diff.max().item()
        mean_relative_diff = relative_diff.mean().item()

        print(f"\n{'=' * 80}")
        print("Output Difference Analysis:")
        print(f"  - Max absolute difference: {max_abs_diff:.6e}")
        print(f"  - Mean absolute difference: {mean_abs_diff:.6e}")
        print(f"  - Max relative difference: {max_relative_diff:.6e}")
        print(f"  - Mean relative difference: {mean_relative_diff:.6e}")
        print(f"  - Baseline output range: [{baseline_tensor.min().item():.6e}, {baseline_tensor.max().item():.6e}]")
        print(f"  - SP output range: [{sp_tensor.min().item():.6e}, {sp_tensor.max().item():.6e}]")
        print(f"{'=' * 80}\n")

        # Assert that differences are within acceptable tolerance
        # For FP16/BF16, we expect some numerical differences due to different computation order under parallelism.
        # If we use the same backend (e.g. Flash Attention) for both baseline and SP, differences should be smaller.
        if dtype == torch.float16:
            atol, rtol = 5e-2, 5e-2  # Increased tolerance for Ring Attention
        elif dtype == torch.bfloat16:
            atol, rtol = 5e-2, 5e-2  # Increased tolerance for Ring Attention
        else:
            atol, rtol = 1e-5, 1e-4

        assert max_abs_diff < atol or max_relative_diff < rtol, (
            f"Output difference too large: max_abs_diff={max_abs_diff:.6e}, "
            f"max_relative_diff={max_relative_diff:.6e}, "
            f"tolerance: atol={atol}, rtol={rtol}"
        )

        print("✓ Test passed: SP output matches baseline within tolerance")

    finally:
        # Clean up temporary files
        for path in [baseline_output_file, sp_output_file, model_state_file, input_data_file]:
            if os.path.exists(path):
                os.remove(path)


def ulysses_attention_on_test_model(
    local_rank: int,
    world_size: int,
    test_model_cls: type[torch.nn.Module],
    batch_size: int,
    seq_len: int,
    num_heads: int,
    head_size: int,
    num_kv_heads: int | None,
    dtype: torch.dtype,
    causal: bool,
    use_sync: bool,
    dynamic: bool,
    use_compile: bool,
    ulysses_degree: int,
    ring_degree: int,
    allgather_degree: int,
    sequence_parallel_size: int,
    output_file: str,
    model_state_file: str,
    input_data_file: str,
    is_baseline: bool,
):
    """Run Ulysses attention test on a test model and save results for comparison."""
    # Use fixed seed for reproducibility across baseline and SP runs
    RANDOM_SEED = 42
    seed_everything(RANDOM_SEED)

    sp_kind = _sp_kind_label(ulysses_degree, ring_degree, allgather_degree)
    mode_str = "Baseline (no SP)" if is_baseline else f"SP ({sp_kind})"
    print(f"\n[{mode_str}] Rank {local_rank}/{world_size} - Random seed set to {RANDOM_SEED}")

    device = torch.device(f"{current_omni_platform.device_type}:{local_rank}")
    current_omni_platform.set_device(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "12345",
        }
    )
    # Initialize distributed environment
    init_distributed_environment()

    # Set up OmniDiffusionConfig with parallel config
    parallel_config = DiffusionParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        sequence_parallel_size=sequence_parallel_size,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        allgather_degree=allgather_degree,
        cfg_parallel_size=1,
    )

    od_config = OmniDiffusionConfig.from_kwargs(
        model="test_model",
        dtype=dtype,
        parallel_config=parallel_config,
        # This regression targets pytorch_attn_forward(). Do not let an
        # installed FA/FA3 backend silently bypass the SDPA Ring path.
        diffusion_attention_backend="TORCH_SDPA",
    )

    # Initialize model parallel
    initialize_model_parallel(
        data_parallel_size=1,
        cfg_parallel_size=1,
        sequence_parallel_size=sequence_parallel_size,
        ulysses_degree=ulysses_degree,
        ring_degree=ring_degree,
        allgather_degree=allgather_degree,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )

    # Set the config so Attention can access it during init and forward
    with set_forward_context(omni_diffusion_config=od_config), set_current_diffusion_config(od_config):
        # Create model
        hidden_size = num_heads * head_size

        # Create model with appropriate parameters
        model_kwargs = {
            "num_heads": num_heads,
            "head_size": head_size,
            "hidden_size": hidden_size,
            "causal": causal,
            "num_kv_heads": num_kv_heads,
            "scatter_idx": 2,
            "gather_idx": 1,
            "use_sync": use_sync,
        }

        if test_model_cls == TestMultiLayerAttentionModel:
            model_kwargs["num_layers"] = 2

        model = test_model_cls(**model_kwargs)
        model = model.to(device).to(dtype)

        # For baseline: Generate and save model state and input data
        # This ensures both baseline and SP use exactly the same initialization
        if is_baseline and local_rank == 0:
            # Save model state for reuse (before any computation)
            model_state = {k: v.cpu() for k, v in model.state_dict().items()}
            with open(model_state_file, "wb") as f:
                pickle.dump(model_state, f)

            full_hidden_states = torch.randn(
                (batch_size, seq_len, hidden_size),
                dtype=dtype,
                device="cpu",
            )
            with open(input_data_file, "wb") as f:
                pickle.dump(full_hidden_states.detach().cpu().float().numpy(), f)

            print("[Baseline] Saved model state and input data")

        # Synchronize to ensure baseline has saved data before SP loads it
        if world_size > 1:
            torch.distributed.barrier()

        # IMPORTANT: Both baseline and SP load the same model state and input data
        # This ensures exact same initialization and input for fair comparison
        with open(model_state_file, "rb") as f:
            model_state = pickle.load(f)
        model.load_state_dict({k: v.to(device).to(dtype) for k, v in model_state.items()})

        with open(input_data_file, "rb") as f:
            full_hidden_states_np = pickle.load(f)
        full_hidden_states = torch.from_numpy(full_hidden_states_np).to(device).to(dtype)

        print(f"[Rank {local_rank}] Loaded model state and full input data with shape {full_hidden_states.shape}")

        # Split input sequence according to sequence parallel BEFORE model forward
        # Each rank gets a contiguous chunk of the sequence dimension
        local_seq_len = seq_len // sequence_parallel_size
        start_idx = local_rank * local_seq_len
        end_idx = start_idx + local_seq_len
        hidden_states = full_hidden_states[:, start_idx:end_idx, :].contiguous()

        print(
            f"[Rank {local_rank}] Split input: local_seq_len={local_seq_len}, "
            f"indices=[{start_idx}:{end_idx}], local_shape={hidden_states.shape}"
        )

        if dynamic:
            torch._dynamo.mark_dynamic(hidden_states, 0)
            torch._dynamo.mark_dynamic(hidden_states, 1)

        # Compile model if requested
        if use_compile:
            model = torch.compile(model)

        # Run forward pass with local sequence chunk
        print(f"[Rank {local_rank}] Running forward pass...")
        output = model(hidden_states)
        print(f"[Rank {local_rank}] Forward pass completed, output shape: {output.shape}")

        # Verify output shape
        assert output.shape == (batch_size, local_seq_len, hidden_size), (
            f"Output shape mismatch: expected {(batch_size, local_seq_len, hidden_size)}, got {output.shape}"
        )

        # Gather outputs from all ranks AFTER computation
        if world_size > 1:
            print(f"[Rank {local_rank}] Gathering outputs from all {world_size} ranks...")
            # Gather all outputs to rank 0
            gathered_outputs = [torch.zeros_like(output) for _ in range(world_size)]
            torch.distributed.all_gather(gathered_outputs, output)
            if local_rank == 0:
                # Concatenate along sequence dimension to reconstruct full sequence
                full_output = torch.cat(gathered_outputs, dim=1)
                print(f"[Rank 0] Gathered and concatenated outputs: {full_output.shape}")
                # Verify the full output shape matches expected
                assert full_output.shape == (batch_size, seq_len, hidden_size), (
                    f"Gathered output shape mismatch: expected {(batch_size, seq_len, hidden_size)}, "
                    f"got {full_output.shape}"
                )
            else:
                full_output = None
        else:
            # For baseline (world_size=1), output is already complete
            full_output = output
            print(f"[Rank 0] No gather needed (world_size=1), output shape: {full_output.shape}")

        # Save output from rank 0 for comparison
        if local_rank == 0:
            output_np = full_output.detach().cpu().float().numpy()
            with open(output_file, "wb") as f:
                pickle.dump(output_np, f)

            sp_kind = _sp_kind_label(ulysses_degree, ring_degree, allgather_degree)
            mode_str = "baseline (no SP)" if is_baseline else f"SP ({sp_kind})"
            print(
                f"\n[{mode_str}] ✓ Saved output with shape {full_output.shape}:\n"
                f"  - batch_size={batch_size}, seq_len={seq_len}\n"
                f"  - num_heads={num_heads}, head_size={head_size}\n"
                f"  - dtype={dtype}, causal={causal}, use_sync={use_sync}\n"
            )

        destroy_distributed_env()


def _packed_fa_worker(
    local_rank: int,
    world_size: int,
    docs: list[int],
    num_heads: int,
    head_size: int,
    dtype: torch.dtype,
    output_file: str,
):
    """Run packed FlashAttention varlen with or without AllGather-KV SP.

    Every rank generates the identical global packed input from the same
    seed, then feeds only its contiguous query shard (with the *global*
    packed metadata, as a producer would) to the production Attention layer.
    Under SP the AllGather-KV strategy gathers global K/V and must remap the
    packed query boundaries per rank before the real CUDA varlen kernel.
    """
    seed_everything(42)
    device = torch.device(f"{current_omni_platform.device_type}:{local_rank}")
    current_omni_platform.set_device(device)
    torch.set_default_device(device)
    torch.set_default_dtype(dtype)

    update_environment_variables(
        {
            "RANK": str(local_rank),
            "LOCAL_RANK": str(local_rank),
            "WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": "12347",
        }
    )
    init_distributed_environment()

    total = docs[-1]
    local_len = total // world_size
    parallel_config = DiffusionParallelConfig(
        pipeline_parallel_size=1,
        data_parallel_size=1,
        tensor_parallel_size=1,
        sequence_parallel_size=world_size,
        ulysses_degree=1,
        ring_degree=1,
        allgather_degree=world_size,
        cfg_parallel_size=1,
    )
    od_config = OmniDiffusionConfig.from_kwargs(
        model="test_model",
        dtype=dtype,
        parallel_config=parallel_config,
        diffusion_attention_backend="FLASH_ATTN",
    )
    initialize_model_parallel(
        data_parallel_size=1,
        cfg_parallel_size=1,
        sequence_parallel_size=world_size,
        ulysses_degree=1,
        ring_degree=1,
        allgather_degree=world_size,
        tensor_parallel_size=1,
        pipeline_parallel_size=1,
    )

    with set_forward_context(omni_diffusion_config=od_config), set_current_diffusion_config(od_config):
        attn = Attention(
            num_heads=num_heads,
            head_size=head_size,
            causal=False,
            softmax_scale=1.0 / (head_size**0.5),
            scatter_idx=2,
            gather_idx=1,
            use_sync=False,
        )
        q = torch.randn(1, total, num_heads, head_size)
        k = torch.randn(1, total, num_heads, head_size)
        v = torch.randn(1, total, num_heads, head_size)
        max_len = max(b - a for a, b in zip(docs[:-1], docs[1:]))
        cu = torch.tensor(docs, dtype=torch.int32, device=device)
        metadata = AttentionMetadata(
            extra={
                "cu_seqlens_q": cu,
                "cu_seqlens_k": cu,
                "max_seqlen_q": max_len,
                "max_seqlen_k": max_len,
            }
        )
        start = local_rank * local_len
        out = attn(
            q[:, start : start + local_len],
            k[:, start : start + local_len],
            v[:, start : start + local_len],
            metadata,
        )
        with open(f"{output_file}.{local_rank}", "wb") as f:
            pickle.dump(out.detach().cpu().float().numpy(), f)

    destroy_distributed_env()


@torch.inference_mode()
def _ulysses_decode_worker(rank: int, init_method: str, backend: str) -> None:
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import _RUNNERS
    from vllm_omni.diffusion.distributed import a2a_permute
    from vllm_omni.diffusion.distributed.ulysses_transport import copy_engine_unsupported_reason

    device = torch.device("cuda", rank)
    current_omni_platform.set_device(device)
    init_distributed_environment(world_size=2, rank=rank, local_rank=rank, distributed_init_method=init_method)
    initialize_model_parallel(data_parallel_size=1, sequence_parallel_size=2, ulysses_degree=2)
    try:
        group = parallel_state.get_sp_group().ulysses_group
        supported = copy_engine_unsupported_reason(group, 2) is None
        torch.manual_seed(11132 + rank)
        for dtype in (torch.bfloat16, torch.float16):
            config = OmniDiffusionConfig.from_kwargs(
                dtype=dtype,
                parallel_config=DiffusionParallelConfig(
                    ulysses_degree=2, sequence_parallel_size=2, ulysses_overlap_chunks=2, ulysses_a2a_backend=backend
                ),
                diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="TORCH_SDPA")),
                enforce_eager=True,
            )
            with set_forward_context(omni_diffusion_config=config), set_current_diffusion_config(config):
                prefix_rng = torch.Generator(device=device).manual_seed(42)
                for kv_len, kv_heads, prefix in [(64, 8, 16), (81, 8, 0), (51, 4, 9), (64, 8, 16)]:
                    attn = Attention(
                        num_heads=8, num_kv_heads=kv_heads, head_size=64, softmax_scale=0.125, causal=False
                    )
                    strategy = attn.parallel_strategy
                    assert isinstance(strategy, UlyssesParallelAttention)
                    chunks = strategy.ce_overlap_chunks
                    assert chunks == (2 if supported else 0)
                    q = torch.randn(1, 64, 8, 64, device=device, dtype=dtype)
                    k, v = torch.randn(1, kv_len, 2 * kv_heads, 64, device=device, dtype=dtype).chunk(2, dim=2)
                    metadata = AttentionMetadata()
                    if prefix:
                        cached = torch.randn(
                            1, prefix, 2 * kv_heads, 64, device=device, dtype=dtype, generator=prefix_rng
                        )
                        pk, pv = cached.chunk(2, dim=2)
                        metadata = AttentionMetadata(joint_query=q[:, :0], joint_key=pk, joint_value=pv)
                    strategy.ce_overlap_chunks = 0
                    expected = attn(q, k, v, replace(metadata))
                    strategy.ce_overlap_chunks = chunks
                    first = attn(q, k, v, metadata if supported else replace(metadata))
                    torch.testing.assert_close(first, expected, atol=0, rtol=0)
                    if supported:
                        runner = _RUNNERS[(group.group_name, device)]
                        epoch = runner.epoch
                    actual = attn(q, k, v, metadata)
                    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
                    if supported:
                        assert runner.epoch == epoch + 1
                    else:
                        assert not _RUNNERS

                if supported:
                    _check_saturated_ulysses_warmup(device, dtype)
    finally:
        a2a_permute.clear_a2a_permute_workspaces()
        destroy_distributed_env()


def _check_saturated_ulysses_warmup(device: torch.device, dtype: torch.dtype) -> None:
    attn = Attention(num_heads=32, head_size=128, softmax_scale=128**-0.5, causal=False)
    strategy = attn.parallel_strategy
    assert isinstance(strategy, UlyssesParallelAttention)
    q = torch.zeros(1, 128, 32, 128, dtype=dtype, device=device)
    k, v = torch.zeros_like(q), torch.zeros_like(q)
    pk = torch.zeros_like(k[:, :16])
    pv = torch.zeros_like(pk)
    q[:, ::2, :, 0], q[:, 1::2, :, 0] = 128, -128
    pk[:, 0, :, 0], pk[:, 1, :, 0] = 128, -128
    pv[:, 0], pv[:, 1] = 1, -1
    metadata = AttentionMetadata(joint_query=q[:, :0], joint_key=pk, joint_value=pv)
    warmup = attn(q, k, v, replace(metadata))
    assert warmup[:, ::2].eq(1).all() and warmup[:, 1::2].eq(-1).all()
    for x in (q, k, v):
        x.normal_()
    rng = torch.Generator(device=device).manual_seed(11132)
    pk.normal_(generator=rng)
    pv.normal_(generator=rng)
    actual = attn(q, k, v, replace(metadata))
    strategy.ce_overlap_chunks = 0
    expected = attn(q, k, v, metadata)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("auto", marks=hardware_marks(res={"cuda": "L4"}, num_cards=2)),
        pytest.param("copy_engine", marks=hardware_marks(res={"cuda": ["H100", "B200"]}, num_cards=2)),
    ],
)
def test_ulysses_decode_overlap_matches_standard_exchange(tmp_path, backend):
    """Exercise the verified, steady-state runner on peer GPUs and the automatic NCCL fallback elsewhere."""
    if not current_omni_platform.is_cuda() or current_omni_platform.get_device_count() < 2:
        pytest.skip("Requires two CUDA GPUs")
    if backend == "copy_engine" and not all(torch.cuda.can_device_access_peer(i, 1 - i) for i in range(2)):
        pytest.skip("The copy-engine backend requires bidirectional CUDA peer access")
    torch.multiprocessing.spawn(_ulysses_decode_worker, args=(f"file://{tmp_path / 'decode'}", backend), nprocs=2)


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=2)
def test_packed_allgather_matches_unsplit_flash_varlen():
    """Real CUDA varlen kernel: AllGather-KV SP output == unsplit packed attention.

    Two packed requests (8 + 4 tokens, boundaries [0, 8, 12]) with
    allgather_degree=2: document 0 spans the shard boundary, so rank 0 keeps
    6 of its query rows and rank 1 keeps 2 plus all 4 rows of request 1
    (local cu_seqlens_q [0, 6, 6] / [0, 2, 6]). The baseline is the same
    FlashAttention varlen kernel on the unsplit sequence with the global
    boundaries. This pins the review's reproduction end-to-end: request
    isolation, boundary legality, and numerical agreement.
    """
    if current_omni_platform.get_device_count() < 2:
        pytest.skip("Test requires 2 GPUs but only fewer are available")

    from vllm_omni.diffusion.attention.backends.utils.fa import flash_attn_varlen_func

    if flash_attn_varlen_func is None:
        pytest.skip("flash_attn_varlen_func is unavailable")

    docs = [0, 8, 12]
    num_heads, head_size = 8, 64

    with tempfile.TemporaryDirectory() as tmpdir:
        base_file = os.path.join(tmpdir, "baseline.pkl")
        sp_file = os.path.join(tmpdir, "sp.pkl")

        # Baseline: single rank, no SP, global packed metadata as-is.
        torch.multiprocessing.spawn(
            _packed_fa_worker,
            args=(1, docs, num_heads, head_size, torch.bfloat16, base_file),
            nprocs=1,
        )
        # SP: two ranks with allgather_degree=2, each feeding its shard with
        # the producer's *global* packed metadata.
        torch.multiprocessing.spawn(
            _packed_fa_worker,
            args=(2, docs, num_heads, head_size, torch.bfloat16, sp_file),
            nprocs=2,
        )

        with open(base_file + ".0", "rb") as fh:
            baseline = torch.tensor(pickle.load(fh))
        sp_rows = []
        for rank in range(2):
            with open(f"{sp_file}.{rank}", "rb") as fh:
                sp_rows.append(torch.tensor(pickle.load(fh)))
        sp_output = torch.cat(sp_rows, dim=1)

        assert sp_output.shape == baseline.shape
        torch.testing.assert_close(sp_output, baseline, atol=5e-2, rtol=5e-2)


# Auto-pad probes only the baseline backend at pad time. Startup validation checks the
# schedule profiles, and only when the model masks SP padding.


def _auto_pad_hook():
    metadata = {"hidden_states": SequenceParallelInput(split_dim=1, expected_dims=3, auto_pad=True)}
    return SequenceParallelSplitHook(metadata, SequenceParallelConfig(ulysses_degree=2))


def _patch_sp_env(monkeypatch, *, od_config, world_size=2, rank=0, ring_world_size=1):
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_world_size", lambda: world_size)
    monkeypatch.setattr(parallel_state, "get_sequence_parallel_rank", lambda: rank)
    monkeypatch.setattr(parallel_state, "get_ring_parallel_world_size", lambda: ring_world_size)
    ctx = forward_context.ForwardContext(omni_diffusion_config=od_config)
    monkeypatch.setattr(forward_context, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(forward_context, "get_forward_context", lambda: ctx)
    return ctx


@pytest.mark.cpu
def test_auto_pad_accepts_mask_free_schedule_profile(monkeypatch):
    # The real selector resolves the baseline; only the SP world and forward context are patched.
    schedule = AttentionScheduleConfig(
        profiles={"mask_free": AttentionConfig(default=AttentionSpec(backend="TRTLLM_ATTN"))},
        default=[{"start": 0, "end": None, "profile": "mask_free"}],
    )
    od_config = OmniDiffusionConfig(
        diffusion_attention_config=AttentionConfig(default=AttentionSpec(backend="CUDNN_ATTN")),
        diffusion_attention_schedule=schedule,
    )
    ctx = _patch_sp_env(monkeypatch, od_config=od_config)

    shard = _auto_pad_hook()._shard_with_auto_pad(torch.zeros((1, 5, 4)), 1, None)

    assert shard.shape == (1, 3, 4)
    assert ctx.sp_padding_size == 1


@pytest.mark.cpu
@pytest.mark.parametrize("backend_supports_mask", [False, True], ids=["mask-free-backend", "mask-backend"])
def test_auto_pad_ring_without_padded_ring_kernel_raises_ring_error(monkeypatch, backend_supports_mask):
    # Without a platform padded-ring kernel, a non-divisible sequence under ring attention raises the
    # ring error before the backend's attention_mask check, whatever the backend supports.
    from vllm_omni.diffusion.attention import selector

    class _Backend:
        @staticmethod
        def get_name():
            return "FAKE_ATTN"

        @staticmethod
        def supports_attention_mask(attention_spec=None):
            return backend_supports_mask

    monkeypatch.setattr(selector, "get_attn_backend_for_capability", lambda **kwargs: _Backend)
    monkeypatch.setattr(type(current_omni_platform), "supports_padded_ring_attention", classmethod(lambda cls: False))
    _patch_sp_env(monkeypatch, od_config=OmniDiffusionConfig(), ring_world_size=2)

    with pytest.raises(ValueError, match="Cannot use Ring attention which does not support attention_mask"):
        _auto_pad_hook()._shard_with_auto_pad(torch.zeros((1, 5, 4)), 1, None)
