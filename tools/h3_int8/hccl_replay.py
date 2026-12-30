# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""On-device Ulysses regression. A rank-specific permutation of phase-9 raw data supplies all inputs."""

import os
import sys
from pathlib import Path

import mindiesd  # noqa: F401 - register the custom operators
import torch
import torch.distributed as dist
import torch.nn.functional as F
import torch_npu  # noqa: F401 - register the NPU device

root = Path(__file__).resolve().parent
sys.path.insert(0, str(root.parents[1] / "vllm_omni/diffusion/attention"))
from backends.int8_ulysses import pack_received, restore_padding, transport  # noqa: E402
from backends.route10 import agree  # noqa: E402


def compare(a, b):
    if not torch.isfinite(b.float()).all():
        raise RuntimeError("nonfinite")
    x, y = a.float(), b.float()
    return [
        (x != y).float().mean().item(),
        (x - y).abs().max().item(),
        ((x - y).norm() / x.norm().clamp_min(1e-12)).item(),
    ]


def main():
    rank = int(os.environ["LOCAL_RANK"])
    torch.npu.set_device(rank)
    dist.init_process_group("hccl")
    group = dist.group.WORLD
    assert dist.get_world_size() == 8
    x, wq, wk, t, q, k, eps = torch.load(root / "raw.pt", map_location="cpu", weights_only=True)
    x = x.view(13192, 3, 56, 128)
    rows = 13192
    n = 105527
    total = rows * 8

    def pick(rank):
        return (torch.arange(56) + rank * 5) % 56

    data = x.index_select(2, pick(rank)).reshape(rows, -1).contiguous().npu()
    wq, wk, t = [a.contiguous().npu() for a in (wq, wk, t)]
    extra = dict(dense07_layer=0, dense07_step=0, max_seqlen_q=n)
    expected = []
    for val in (q, k, x[:, 2]):
        expected.append(
            torch.cat([val.index_select(1, pick(src)[rank * 7 : rank * 7 + 7]) for src in range(8)])[:n]
            .contiguous()
            .npu()
            .unsqueeze(0)
        )
    del x, q, k
    a, b, c = expected
    torch.npu.synchronize()
    agree(group, data.device, extra, None, rows, total)
    items = transport(data, wq, wk, t, eps, n, group)
    original = pack_received(items)
    rows_first = transport(data, wq, wk, t, eps, n, group, row_major=True)
    encoded = pack_received(rows_first)
    for old, new in zip((original.q, original.k, original.v), (encoded.q, encoded.k, encoded.v)):
        assert torch.equal(old.data, new.data) and torch.equal(old.scale, new.scale)
    assert len({t.data.untyped_storage().data_ptr() for t in rows_first}) == 1
    print("received", rank, [list(y.data.shape) for y in items], [list(y.scale.shape) for y in items], flush=True)
    s = c.abs().view(n, 7 * 128).amax(0).view(7, 128).amax(1).float().clamp_min(1e-9) / 127
    op = torch.ops.mindiesd
    before = (*op.laser_vpack(a, b, c, s, n), s)
    after = tuple(host.data for host in (encoded.q, encoded.k, encoded.v)) + tuple(
        host.scale for host in (encoded.q, encoded.k, encoded.v)
    )
    stats = [compare(base, new) for base, new in zip(before, after)]
    assert stats[2] == stats[5] == [0.0, 0.0, 0.0], stats
    assert all(stats[i][1] <= 1 and stats[i][2] < 0.005 for i in (0, 1)), stats
    assert max(stats[3][2], stats[4][2]) < 0.005, stats
    ya, yb = [op.laser_pv_fuse(*inputs, (-n) % 256, 7) for inputs in (before, after)]
    errors = compare(ya[:, :, :n], yb[:, :, :n])
    cos = F.cosine_similarity(ya[:, :, :n].float().flatten(), yb[:, :, :n].float().flatten(), dim=0).item()
    assert errors[2] < 0.02 and cos > 0.999, (errors, cos)
    output = restore_padding(yb, n, total)
    send = output.reshape(8, rows, 7, 128)
    recv = torch.empty_like(send)
    dist.all_to_all_single(recv, send, group=group)
    restored = recv.transpose(0, 1).reshape(rows, 56, 128)
    assert restored.shape == (13192, 56, 128)
    if rank == 7:
        assert not restored[-9:].count_nonzero()
    print("PASS", rank, stats, "laser", errors, "cos", cos, "inverse", list(restored.shape), flush=True)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
