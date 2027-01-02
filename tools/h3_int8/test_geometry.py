# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real per-rank geometry on CPU. Simulate the peers, verify byte order and all scale indices."""

import sys
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).parents[2] / "vllm_omni/diffusion/attention"))
from backends.int8_ulysses import Shard, exchange, pack_received, restore_padding  # noqa: E402
from test_dist import cpu_layout  # noqa: E402

ROWS, H, W = 13192, 56, 8
N = 105527
torch.set_num_threads(3)


def markers(src, first, heads):
    result = torch.empty((3, ROWS, heads, 128), dtype=torch.int8)
    for role in range(3):
        result[role] = (
            (
                torch.arange(ROWS)[:, None, None]
                + src * 23
                + role * 17
                + torch.arange(first, first + heads)[None, :, None] * 5
            )
            % 127
        ).to(torch.int8)
        result[role, :, :, 1] = src
        result[role, :, :, 2] = torch.arange(first, first + heads)[None, :]
        result[role, :, :, 3] = role
    return result


def message(src, first, heads):
    shard = Shard(src, W, ROWS, H, N)
    blocks = torch.arange(shard.slots) + shard.start // 128
    ih = torch.arange(first, first + heads)[:, None]
    vals = 1000 * ih + blocks + 1
    return torch.cat((vals, vals + 100000, ih + 300000), 1).float()


def test():
    rank = 6
    spec = Shard(rank, W, ROWS, H, N)
    first = rank * 7
    payload = markers(rank, 0, 56)
    local = message(rank, 0, H)
    code_scales = local[:, :-1].reshape(H, 2, -1).transpose(0, 1).contiguous()
    size = []

    def simulate(out, send, group):
        assert group == 123
        size.append(send.numel() * send.element_size())
        for src in range(W):
            if send.dtype == torch.int8:
                part = markers(src, first, 7)
                outgoing = markers(rank, src * 7, 7)
            else:
                assert send.dtype == torch.float32
                part = message(src, first, 7)
                outgoing = message(rank, src * 7, 7)
            assert torch.equal(send[src], outgoing)
            out[src].copy_(part)

    with patch("torch.distributed.all_to_all_single", simulate):
        direct = payload.view(3, ROWS, W, 7, 128).permute(2, 0, 1, 3, 4).contiguous()
        received = exchange(direct, code_scales, local[:, -1].contiguous(), spec, 123)
    del payload
    for src in range(W):
        expected = markers(src, first, 7)
        for role, item in enumerate(received):
            start = src * ROWS
            assert torch.equal(item.data[0, start : start + ROWS], expected[role, : min(ROWS, N - start)])
    for role, item in enumerate(received[:2]):
        expected = torch.arange(825)[None, :] + torch.arange(first, first + 7)[:, None] * 1000 + 1 + role * 100000
        assert torch.equal(item.scale[0], expected.float())
    assert torch.equal(received[2].scale, torch.arange(first, first + 7).float() + 300000)
    packed = pack_received(received, layout=cpu_layout)
    for t in (packed.q, packed.k):
        assert t.data.shape == (1, 7, 105728, 128) and t.scale.shape == (1, 7, 826)
        assert not t.scale[:, :, 825:].count_nonzero() and not t.data[:, :, N:].count_nonzero()
    restored = restore_padding(packed.q.data.bfloat16(), N, ROWS * W)
    assert restored.shape == (1, 105536, 7, 128) and not restored[:, N:].count_nonzero()
    assert size == [3 * ROWS * H * 128, H * (2 * spec.slots + 1) * 4]
    print("PASS simulated 8 sources 13192x56 -> 105527x7 logical=825 physical=826 reverse=105536")
    print("per-rank collective input bytes", size, "MAX", 15 * H * 4, "route", 11 * 4)


if __name__ == "__main__":
    test()
