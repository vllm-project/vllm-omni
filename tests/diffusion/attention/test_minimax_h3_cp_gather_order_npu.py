# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.rainfusion_attn import (
    RainFusionAttentionBackend,
    RainFusionAttentionImpl,
    RainFusionConfig,
)
from vllm_omni.diffusion.attention.distributed_sparse_attention import try_distributed_sparse_attention
from vllm_omni.diffusion.attention.parallel.ulysses_allgather import UlyssesAllGatherKVParallelAttention
from vllm_omni.diffusion.data import MindIEParallelConfig
from vllm_omni.diffusion.distributed import parallel_state
from vllm_omni.diffusion.distributed.group_coordinator import SequenceParallelResources
from vllm_omni.diffusion.distributed.sp_plan import SequenceParallelConfig, SequenceParallelOutput
from vllm_omni.diffusion.distributed.sp_sharding import sp_shard
from vllm_omni.diffusion.hooks.sequence_parallel import SequenceParallelGatherHook
from vllm_omni.diffusion.models.minimax_h3.attention.rf_reorder_hoist import maybe_hoist_branch
from vllm_omni.diffusion.models.minimax_h3.denoise_loop import MiniMaxH3DenoiseBranch

BLOCK = 128
ULYSSES, CP = 4, 2
WORLD = ULYSSES * CP
HEADS = WORLD
SCALE = BLOCK**-0.5
GRID = (8, 16, 16)
VIDEO_START = 128
TARGET_START = VIDEO_START + math.prod(GRID)
USED = TARGET_START + math.prod(GRID)
PACKED = USED + WORLD
TOKEN_BITS = PACKED.bit_length()

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"npu": "A5"}, num_cards=WORLD),
    pytest.mark.skipif(
        "LOCAL_RANK" not in os.environ or os.environ.get("WORLD_SIZE") != str(WORLD),
        reason="Run with torchrun --standalone --nproc-per-node=8",
    ),
]
SPANS = (
    {"start": VIDEO_START, "latent_grid": GRID, "role": "reference"},
    {"start": TARGET_START, "latent_grid": GRID, "role": "target"},
)


def make_branch(device):
    text = torch.arange(64)
    audio = torch.arange(64, 128)
    video = torch.arange(VIDEO_START, USED)
    packed = {
        "seq_len": PACKED,
        "text_pos": text,
        "audio_pos": audio,
        "img_pos": video,
        "update_mask": video >= TARGET_START,
        "audio_update_mask": audio >= 96,
        "cu_seqlens": torch.tensor([0, USED, PACKED]),
        "img_position_ids": torch.arange(PACKED)[:, None].expand(-1, 3),
        "video_spans": SPANS,
        "vsa_prefix_segments": (64, 64, math.prod(GRID)),
    }
    return MiniMaxH3DenoiseBranch(
        packed=packed,
        text_embeddings=torch.zeros(len(text), 2),
        token_tags=torch.arange(PACKED),
        device=device,
    )


def make_attention(group, overlap):
    impl = RainFusionAttentionImpl.__new__(RainFusionAttentionImpl)
    impl.layer_idx, impl._rf_skip_layer = 0, False
    impl.qkv_layout = "BSND"
    impl.softmax_scale = SCALE
    impl.rainfusion = RainFusionConfig(
        sparse_type="rf_v3",
        precision="mix",
        bsa_backend="eagle",
        sparsity=0.8,
        parallel=MindIEParallelConfig(
            quantized_comm=False,
            overlap_comm=overlap,
            rainfusion_reorder_hoist=True,
            optimize_attention_pipeline=overlap,
        ),
    )
    strategy = UlyssesAllGatherKVParallelAttention(group, scatter_idx=2, gather_idx=1, use_sync=True)
    return SimpleNamespace(
        causal=False,
        qkv_layout="BSND",
        _has_custom_attention=False,
        is_paged_kv_active=lambda: False,
        paged_kv_cache_role=None,
        _with_kv_cache_dtype=lambda meta: meta,
        effective_attention=lambda: (impl, RainFusionAttentionBackend, None),
        _get_active_parallel_strategy=lambda: strategy,
    )


def inputs(device, inverse):
    original = torch.arange(PACKED)
    value = torch.zeros((1, PACKED, HEADS, BLOCK), dtype=torch.bfloat16)
    token_bits = (original[:, None] >> torch.arange(TOKEN_BITS)) & 1
    value[0, :, :, :TOKEN_BITS] = token_bits[:, None]
    value[0, :, :, TOKEN_BITS] = (original < 64)[:, None]
    value[0, :, :, TOKEN_BITS + 1] = ((original >= 64) & (original < VIDEO_START))[:, None]
    value[0, :, :, TOKEN_BITS + 2] = ((original >= VIDEO_START) & (original < TARGET_START))[:, None]
    value[0, :, :, TOKEN_BITS + 3] = ((original >= TARGET_START) & (original < USED))[:, None]
    head_start = TOKEN_BITS + 4
    value[0, :, :, head_start : head_start + HEADS] = torch.eye(HEADS, dtype=value.dtype)[None]
    identity = torch.eye(BLOCK, dtype=torch.bfloat16, device=device)
    slots = inverse % BLOCK
    positions = identity.index_select(0, slots).view(1, PACKED, 1, BLOCK)
    query = (positions * 32).expand(-1, -1, HEADS, -1).contiguous()
    return query, query.clone(), value.to(device)


def fixed_mask(device):
    blocks = torch.arange(USED // BLOCK)
    columns = (blocks + len(blocks) // 2 + 1) % len(blocks)
    return torch.nn.functional.one_hot(columns, num_classes=len(blocks)).to(device=device, dtype=torch.int8)


def single_rank_reference(qkv, mask):
    from mindiesd.parallel import _layers

    qkv = tuple(x[:, :USED].contiguous() for x in qkv)
    options = {
        "block_sparse_mask": mask[None, None].contiguous(),
        "scale_value": SCALE,
        "inner_precise": _layers.A5_INNER_PRECISE,
        "actual_seq_lengths": [USED],
        "actual_seq_lengths_kv": [USED],
    }
    return torch.cat(
        [
            _layers.run_bf16_bsa("mix", tuple(x[:, :, i : i + 1].contiguous() for x in qkv), options)
            for i in range(HEADS)
        ],
        dim=2,
    )


def check_case(device, group, overlap):
    import mindiesd
    from mindiesd.parallel import hybrid_sparse_attention

    attention = make_attention(group, overlap)
    branch = make_branch(device)
    position_fields = (
        "text_pos_dev",
        "img_pos_dev",
        "audio_pos_dev",
        "video_target_pos_dev",
        "video_cond_pos_dev",
        "audio_target_pos_dev",
        "audio_cond_pos_dev",
    )
    original_positions = {name: getattr(branch, name).clone() for name in position_fields}
    model = SimpleNamespace(blocks=[SimpleNamespace(attn=SimpleNamespace(attention=attention))])
    assert maybe_hoist_branch(branch, model)
    permutation = branch.token_tags_dev
    inverse = torch.argsort(permutation)
    assert not torch.equal(permutation, torch.arange(PACKED, device=device))
    local_length = PACKED // WORLD
    assert (permutation // local_length != torch.arange(PACKED, device=device) // local_length).any().item()
    sdk_plan = mindiesd.build_rf_attention_plan(
        video_spans=[{"start": span["start"], "latent_shape": span["latent_grid"]} for span in SPANS],
        sequence_len=USED,
        pool_size=BLOCK,
        input_layout="BSND",
        device="cpu",
    )
    torch.testing.assert_close(permutation[:USED].cpu(), sdk_plan.permutation, rtol=0, atol=0)

    qkv = tuple(x.index_select(1, permutation) for x in inputs(device, inverse))
    mask = fixed_mask(device)
    window = hybrid_sparse_attention.derive_query_window(dist.get_rank(group.allgather_group), PACKED // CP, USED)
    assert PACKED // CP % BLOCK != 0
    assert window["boundary_exchange"]
    queries = mask[window["start"] // BLOCK : (window["end"] + BLOCK - 1) // BLOCK]
    calls = []

    def use_fixed_mask(query_pool, key_pool, retained, *, scale, sparsity):
        assert retained.shape[-2:] == queries.shape
        assert scale == SCALE and sparsity == 0.8
        calls.append(1)
        return queries[None, None].expand(1, query_pool.shape[2], -1, -1).contiguous()

    meta = AttentionMetadata(video_layout=branch.static_kwargs["video_token_layout"], extra={"max_seqlen_q": USED})
    shards = tuple(sp_shard(x, dim=1).contiguous() for x in qkv)
    with patch.object(hybrid_sparse_attention, "rectangular_rf_mask", use_fixed_mask):
        local = try_distributed_sparse_attention(attention, *shards, meta)
    assert local is not None and len(calls) == HEADS // ULYSSES
    gather = SequenceParallelGatherHook(
        SequenceParallelOutput(gather_dim=0, expected_dims=2),
        SequenceParallelConfig(ulysses_degree=ULYSSES, allgather_degree=CP),
    )
    gathered = gather.post_forward(torch.nn.Identity(), local.flatten(2).squeeze(0))[:USED]
    reference = single_rank_reference(qkv, mask).flatten(2).squeeze(0)
    restored = gathered.index_select(0, inverse[:USED])
    reference_original = reference.index_select(0, sdk_plan.inverse.to(device))
    torch.testing.assert_close(restored, reference_original, atol=0, rtol=0)

    for name, original in original_positions.items():
        rows = gathered.index_select(0, getattr(branch, name))
        expected = reference_original.index_select(0, original)
        torch.testing.assert_close(rows, expected, atol=0, rtol=0)

    expected_key = mask.cpu().argmax(dim=1).repeat_interleave(BLOCK) * BLOCK + torch.arange(USED) % BLOCK
    expected_key = expected_key.to(device)
    oracle = qkv[2][0, expected_key].flatten(1)
    torch.testing.assert_close(reference > 0.5, oracle > 0.5, atol=0, rtol=0)
    assert torch.unique((restored[:, :TOKEN_BITS] > 0.5).cpu(), dim=0).size(0) == USED
    assert (gathered != reference_original).any().item()
    return {
        "overlap": overlap,
        "valid_tokens": USED,
        "packed_tokens": PACKED,
        "heads": HEADS,
        "mask_calls_per_rank": len(calls),
        "max_abs_diff": float((restored - reference_original).abs().max().item()),
        "cp_boundary_exchange": window["boundary_exchange"],
        "modality_checks": list(position_fields),
    }


@pytest.fixture(scope="module")
def distributed_npu():
    import torch_npu  # noqa: F401

    rank = int(os.environ["RANK"])
    local_rank = int(os.environ["LOCAL_RANK"])
    device = torch.device("npu", local_rank)
    torch.npu.set_device(device)
    parallel_state.init_distributed_environment(world_size=WORLD, rank=rank, local_rank=local_rank, backend="hccl")
    try:
        parallel_state.initialize_model_parallel(ulysses_degree=ULYSSES, allgather_degree=CP, backend="hccl")
        yield rank, device, parallel_state.get_sp_group()
    finally:
        parallel_state.destroy_distributed_env()


@pytest.mark.parametrize("overlap", [False, True], ids=["serial", "overlap"])
def test_fixed_mask_gather_restores_original_order(distributed_npu, overlap):
    rank, device, group = distributed_npu
    try:
        result = {"rank": rank, **check_case(device, group, overlap)}
    finally:
        group.resources.close()
        group.resources = SequenceParallelResources()

    output_dir = os.environ.get("MINIMAX_H3_CP_GATHER_RESULTS_DIR")
    if output_dir:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        mode = "overlap" if overlap else "serial"
        (output / f"rank{rank}-{mode}.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result), flush=True)
