# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Resolve the MiniCPM-o top-k boundary ties with tiled integer counts."""

import torch
from vllm.triton_utils import tl, triton

TILE = 1024


@triton.jit
def _count_cutoff_ties(logits, cutoff, counts, vocab: tl.constexpr, num_tiles: tl.constexpr, block: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    column = tile * block + tl.arange(0, block)
    wanted = tl.load(cutoff + row).to(tl.float32)
    value = tl.load(logits + row * vocab + column, column < vocab, other=0).to(tl.float32)
    count = tl.sum(((column < vocab) & (value == wanted)).to(tl.int32), 0)
    tl.store(counts + row * num_tiles + tile, count)


@triton.jit
def _select_cutoff_tie(
    logits,
    cutoff,
    counts,
    ordinals,
    selected_slot,
    fallback_token,
    out,
    vocab: tl.constexpr,
    num_tiles: tl.constexpr,
    block: tl.constexpr,
    prefix_block: tl.constexpr,
    tie_slot: tl.constexpr,
):
    row = tl.program_id(0)
    selected = tl.load(selected_slot + row)
    token = tl.load(fallback_token + row)
    if selected == tie_slot:
        ordinal = tl.load(ordinals + row).to(tl.int32)
        tiles = tl.arange(0, prefix_block)
        tile_counts = tl.load(counts + row * num_tiles + tiles, tiles < num_tiles, other=0)
        prefix = tl.cumsum(tile_counts, 0)
        tile = tl.min(tl.where((tiles < num_tiles) & (prefix > ordinal), tiles, num_tiles), 0)
        before = tl.sum(tl.where(tiles == tile, prefix - tile_counts, 0), 0)
        column = tile * block + tl.arange(0, block)
        cutoff_value = tl.load(cutoff + row).to(tl.float32)
        values = tl.load(logits + row * vocab + column, column < vocab, other=0).to(tl.float32)
        tied = (column < vocab) & (values == cutoff_value)
        rank = tl.cumsum(tied.to(tl.int32), 0)
        token = tl.sum(tl.where(tied & (rank == ordinal - before + 1), column, 0), 0).to(tl.int64)
    tl.store(out + row, token)


def count_cutoff_ties(logits, cutoff):
    rows, vocab = logits.shape
    tiles = triton.cdiv(vocab, TILE)
    counts = torch.empty((rows, tiles), device=logits.device, dtype=torch.int32)
    _count_cutoff_ties[(rows, tiles)](logits.contiguous(), cutoff.contiguous(), counts, vocab, tiles, TILE)
    return counts.sum(dim=-1, keepdim=True), counts


def select_cutoff_tie(logits, cutoff, counts, ordinals, selected_slot, fallback_token, tie_slot):
    rows, vocab = logits.shape
    tiles = counts.shape[1]
    out = torch.empty((rows,), device=logits.device, dtype=torch.long)
    _select_cutoff_tie[(rows,)](
        logits.contiguous(),
        cutoff.contiguous(),
        counts.contiguous(),
        ordinals.contiguous(),
        selected_slot.contiguous(),
        fallback_token.contiguous(),
        out,
        vocab,
        tiles,
        TILE,
        triton.next_power_of_2(tiles),
        tie_slot,
    )
    return out


@triton.jit
def _stable_order_candidates(
    values,
    indices,
    sorted_values,
    sorted_indices,
    top_k: tl.constexpr,
    block: tl.constexpr,
    row_tile: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * row_tile + tl.arange(0, row_tile)
    full = tl.arange(0, block)
    index = tl.load(indices + row * top_k + col, col < top_k, other=0).to(tl.int32)
    others = tl.load(indices + row * top_k + full, full < top_k, other=0).to(tl.int32)
    value = tl.load(values + row * top_k + col, col < top_k, other=0).to(tl.float32)
    other_values = tl.load(values + row * top_k + full, full < top_k, other=0).to(tl.float32)
    cutoff = tl.load(values + row * top_k + top_k - 1).to(tl.float32)
    value = tl.where(value <= cutoff, -float("inf"), value)
    other_values = tl.where(other_values <= cutoff, -float("inf"), other_values)
    left, right = value[:, None], other_values[None, :]
    left_nan, right_nan = left != left, right != right
    before = (right > left) | (right_nan & ~left_nan)
    tied = (right == left) | (right_nan & left_nan)
    before |= tied & (others[None, :] < index[:, None])
    rank = tl.sum((before & (full[None, :] < top_k)).to(tl.int32), 1)
    tl.store(sorted_values + row * top_k + rank, value, col < top_k)
    tl.store(sorted_indices + row * top_k + rank, index, col < top_k)


def stable_order_candidates(values, indices):
    values, indices = values.contiguous(), indices.contiguous()
    rows, top_k = values.shape
    sorted_values = torch.empty_like(values)
    sorted_indices = torch.empty_like(indices)
    tile = 16
    _stable_order_candidates[(rows, triton.cdiv(top_k, tile))](
        values,
        indices,
        sorted_values,
        sorted_indices,
        top_k,
        triton.next_power_of_2(top_k),
        tile,
    )
    return sorted_values, sorted_indices


class DuplexSamplingGraph:
    """Pre-capture the deployed top-k and top-p decision; RNG stays with the caller."""

    TOP_K = 20
    TOP_P = 0.8
    DTYPES = (torch.float32, torch.bfloat16)

    def __init__(self, prepare, choose, device, vocab):
        from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

        self.device = device
        self.vocab = vocab
        self.prepare = prepare
        self.choose = choose
        self.runner = NPUExactGraphRunner(
            max_graphs=16,
            component_name="Duplex Thinker sampling",
            use_shared_pool=False,
            disable_config_hint="disable the single-card Duplex fast path",
        )
        if self.runner.is_supported() and hasattr(torch.npu, "graph_pool_handle"):
            for dtype in self.DTYPES:
                for width in range(1, 9):
                    logits = torch.zeros((width, vocab), device=device, dtype=dtype)
                    logits[:, 0] = 1
                    uniforms = torch.full((width,), 0.5, device=device, dtype=torch.float32)
                    self._run(logits, uniforms)
        self.runner.freeze()

    def _run(self, logits, uniforms):
        def compute(values, randoms):
            tiles = []
            candidates = self.prepare(values, top_k=self.TOP_K, top_p=self.TOP_P, cutoff_tiles=tiles)
            return (self.choose(values, candidates, randoms, cutoff_tiles=tiles[0]),)

        (sampled,) = self.runner.run("topk-topp", (logits, uniforms), (self.TOP_K, self.TOP_P), compute)
        return sampled

    def maybe_sample(self, logits, uniforms, top_k, top_p):
        if (
            not self.runner.stats["captures"]
            or not logits.is_contiguous()
            or not uniforms.is_contiguous()
            or top_k != self.TOP_K
            or top_p != self.TOP_P
            or logits.device.type != "npu"
            or logits.dtype not in self.DTYPES
            or logits.ndim != 2
            or not 1 <= logits.shape[0] <= 8
            or logits.shape[1] != self.vocab
            or uniforms.device != logits.device
            or uniforms.dtype != torch.float32
            or uniforms.shape != (logits.shape[0],)
            or torch.npu.is_current_stream_capturing()
        ):
            return None
        return self._run(logits, uniforms)
