# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eight-process c10d test with unique sources and independent full-sequence reference."""

import argparse
import sys
import tempfile
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[2] / "vllm_omni/diffusion/attention"))
from backends.int8_ulysses import pack_received, restore_padding, transport  # noqa: E402


def project(x, wq, wk, table, eps):
    q, k, v = x.view(len(x), 3, -1, 128).unbind(1)
    c, s = table.float().view(len(x), 1, 96).chunk(2, dim=-1)

    def rotate(t, weight):
        z = t.float()
        z = (z * (z.square().mean(-1, keepdim=True) + eps).rsqrt() * weight).bfloat16().float()
        a, b, tail = z.split((48, 48, 32), -1)
        return torch.cat((a * c - b * s, b * c + a * s, tail), -1).bfloat16().float()

    return rotate(q, wq), rotate(k, wk), v.float()


class CPU:
    @staticmethod
    def encode_rows(*args):
        codes, scales, vscale = CPU.encode_shards(*args, qk8=True, pv8=True)
        return codes.transpose(1, 2).contiguous(), scales, vscale

    @staticmethod
    def statistics(x, wq, wk, table, eps, spec, *, qk8, pv8):
        n, h, w = spec.valid, spec.heads, spec.world
        all_stats = x.new_zeros((1 + 2 * (w - 1), h), dtype=torch.float32)
        q, k, v = project(x[:n], wq, wk, table[:n], eps)
        all_stats[0] = v.abs().amax((0, 2))
        for side, active in enumerate((spec.left, spec.right)):
            if active:
                edge = spec.rank - 1 + side
                start = 0 if not side else 128 * (spec.blocks - 1) - spec.prefix
                end = 128 - spec.prefix if not side else n
                for i, val in enumerate((q, k)):
                    all_stats[1 + 2 * edge + i] = val[start:end].abs().amax((0, 2))
        return all_stats[int(not pv8) :] if qk8 else all_stats[:1]

    @staticmethod
    def encode(x, wq, wk, table, eps, spec, stats):
        q, k, v = project(x, wq, wk, table, eps)
        result = x.new_zeros((3, spec.rows, spec.heads, 128), dtype=torch.int8)
        scales = x.new_zeros((2, spec.heads, spec.slots), dtype=torch.float32)
        for role, t in enumerate((q, k)):
            for b in range(spec.blocks):
                start, end = max(0, b * 128 - spec.prefix), min(spec.valid, (b + 1) * 128 - spec.prefix)
                block = t[start:end]
                peak = block.abs().amax((0, 2))
                if b == 0 and spec.left:
                    peak = stats[1 + 2 * (spec.rank - 1) + role]
                if b == spec.blocks - 1 and spec.right:
                    peak = stats[1 + 2 * spec.rank + role]
                gain = 127 / peak.masked_fill(peak == 0, 1.0)
                scales[role, :, b] = torch.where(peak == 0, 0.0, 1 / gain)
                result[role, start:end] = (block * gain[None, :, None]).round().to(torch.int8)
        vscale = stats[0].clamp_min(1e-9) / 127
        result[2, : spec.valid] = (v[: spec.valid] / vscale[None, :, None]).round().to(torch.int8)
        return result, scales, vscale

    @staticmethod
    def encode_shards(x, wq, wk, table, eps, spec, pooled, *, qk8, pv8):
        stats = pooled.new_zeros((1 + 2 * (spec.world - 1), spec.heads))
        if pv8:
            stats[0] = pooled[0]
        if qk8:
            stats[1:] = pooled[int(pv8) :]
        codes, scales, vs = CPU.encode(x, wq, wk, table, eps, spec, stats)
        selected = codes[:2] if not pv8 else codes[2:] if not qk8 else codes
        send = selected.view(-1, spec.rows, spec.world, spec.local_heads, 128).permute(2, 0, 1, 3, 4)
        return send.contiguous(), scales if qk8 else None, vs if pv8 else None


def source(rank, rows, heads):
    rng = torch.Generator().manual_seed(378 + rank)
    x = torch.randn((rows, 3, heads, 128), generator=rng, dtype=torch.bfloat16)
    x[:, 2].mul_(rank + 1)
    x[:, 2, :, 0] = torch.arange(heads) + 16 * rank
    x[0, :, 0] = 0
    angles = torch.randn((rows, 48), generator=rng)
    return x.flatten(1), torch.cat((angles.cos(), angles.sin()), dim=1).bfloat16()


def ref(shards, wq, wk, n, first, count):
    xs, tables = zip(*shards)
    q, k, v = project(torch.cat(xs)[:n], wq, wk, torch.cat(tables)[:n], 1e-5)
    ref_codes = []
    ref_scales = []
    for data in (q, k):
        whole = F.pad(data[:, first : first + count], (0, 0, 0, 0, 0, (-n) % 128)).view(-1, 128, count, 128)
        peak = whole.abs().amax((1, 3))
        gain = 127 / peak.masked_fill(peak == 0, 1.0)
        ref_codes.append((whole * gain[:, None, :, None]).round().to(torch.int8).view(1, -1, count, 128)[:, :n])
        ref_scales.append(torch.where(peak == 0, 0.0, 1 / gain).T.contiguous().unsqueeze(0))
    vf = v[:, first : first + count]
    vs = vf.abs().amax((0, 2)).clamp_min(1e-9) / 127
    ref_codes.append((vf / vs[None, :, None]).round().to(torch.int8)[None])
    ref_scales.append(vs)
    return ref_codes, ref_scales


def cpu_layout(x, transpose):
    y = F.pad(x.transpose(1, 2), (0, 0, 0, (-x.size(1)) % 256))
    if transpose:
        y = y.view(1, x.size(2), -1, 128, 128).transpose(-1, -2)
    return y.contiguous().view(1, x.size(2), -1, 128)


def assert_agreement(rank, group):
    import os
    from types import SimpleNamespace
    from unittest.mock import patch

    from backends.quant_abi import ContractError
    from backends.route10 import agree, agree_step, verify_switches

    strategy = SimpleNamespace(name="ulysses", enabled=True, _ulysses_pg=group)
    attn = SimpleNamespace(use_ring=False, _get_active_parallel_strategy=lambda: strategy)
    layer = SimpleNamespace(attention=attn)
    for name in ("PROJECTION", "QK", "PV"):
        with patch.dict(os.environ, {"ATTN_QUANT_" + name: str(int(rank == 0))}, clear=True):
            try:
                verify_switches(layer, "cpu")
            except ContractError as exc:
                assert str(exc) == "ulysses_rank_disagreement"
            else:
                raise AssertionError("inconsistent startup switches accepted")
    with patch.dict(os.environ, {}, clear=True):
        verify_switches(layer, "cpu")
        with patch.object(dist, "all_gather_into_tensor", side_effect=AssertionError("duplicate check")):
            verify_switches(layer, "cpu")
    if rank == 0:
        print("PASS startup agreement including disabled ranks and one-time check")
    extra = dict(dense07_layer=1, dense07_step=6, max_seqlen_q=1087)
    agree(group, "cpu", extra, None, 137, 1096)
    for reason, rows in (("sparse" if rank else None, 137), (None, 137 + int(rank == 1))):
        try:
            agree(group, "cpu", extra, reason, rows, 1096)
        except ContractError as exc:
            assert str(exc) == "ulysses_rank_disagreement"
        else:
            raise AssertionError("inconsistent route was accepted")
    extra["dense07_mode"] = "both"
    routes = ("dense", "sparse", "dynamic") + ("dense",) * 47
    agree_step(group, "cpu", extra, 137, 1096, routes)
    for field in ("route", "length", "step", "mode", "layout", "legacy", "deferred"):
        peer = dict(extra)
        altered = list(routes)
        if rank == 1:
            if field == "route":
                altered[-1] = "sparse"
            elif field == "deferred":
                altered[2] = "deferred"
            elif field == "length":
                peer["max_seqlen_q"] -= 1
            elif field == "step":
                peer["dense07_step"] += 1
            elif field == "mode":
                peer["dense07_mode"] = "pv8"
        try:
            if field == "legacy" and rank == 1:
                agree(group, "cpu", peer, None, 137, 1096)
            else:
                agree_step(group, "cpu", peer, 137, 1096, altered, row_major=field == "layout" and rank == 1)
        except ContractError as exc:
            assert str(exc) == "ulysses_rank_disagreement"
        else:
            raise AssertionError(f"inconsistent step accepted: {field}")
    if rank == 0:
        print("PASS mixed step, mismatched late layer, length, step and mode")
    extra["dense07_mode"] = "pv8" if rank else "qk8_all"
    try:
        agree(group, "cpu", extra, None, 137, 1096)
    except ContractError as exc:
        assert str(exc) == "ulysses_rank_disagreement"
    else:
        raise AssertionError("inconsistent wire formats accepted")
    if rank == 0:
        print("PASS all ranks reject mismatched schedule and geometry")


def worker(rank, world, url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=url, rank=rank, world_size=world, timeout=timedelta(seconds=90))
    group = dist.group.WORLD
    try:
        assert_agreement(rank, group)
        for rows, pad in ((137, 9), (128, 0), (231, 10)):
            heads = world * 2
            n = rows * world - pad
            shards = [source(i, rows, heads) for i in range(world)]
            shards[-1][0][rows - pad :].fill_(1e15)
            wq = torch.linspace(-2, 1, 128).bfloat16()
            wk = torch.linspace(2, -1, 128).bfloat16()
            x, table = shards[rank]
            received = transport(x, wq, wk, table, 1e-5, n, group, kernels=CPU)
            expected, scales = ref(shards, wq, wk, n, rank * 2, 2)
            for i, item in enumerate(received):
                torch.testing.assert_close(item.data, expected[i], rtol=0, atol=0)
                torch.testing.assert_close(item.scale, scales[i], rtol=0, atol=0)
            interleaved = transport(x, wq, wk, table, 1e-5, n, group, kernels=CPU, row_major=True)
            assert len({item.data.untyped_storage().data_ptr() for item in interleaved}) == 1
            for a, b in zip(received, interleaved):
                assert b.data.stride(1) == 3 * 2 * 128
                assert torch.equal(a.data, b.data) and torch.equal(a.scale, b.scale)
            inputs = pack_received(interleaved, layout=cpu_layout)
            assert inputs.kernel == "LaserPvFuse"
            for tensor, expected_values in zip((inputs.q, inputs.k, inputs.v), expected):
                assert torch.equal(tensor.data, cpu_layout(expected_values, tensor.role == "v"))
                tensor.audit_values()

            def normalize(q, k, rope):
                raw = torch.stack((q, k, torch.zeros_like(q)), dim=1).flatten(1)
                a, b, _ = project(raw, wq, wk, rope, 1e-5)
                return a.bfloat16(), b.bfloat16()

            q, k, v = project(
                torch.cat([p[0] for p in shards])[:n], wq, wk, torch.cat([p[1] for p in shards])[:n], 1e-5
            )
            floats = [tensor[:, rank * 2 : rank * 2 + 2].bfloat16()[None] for tensor in (q, k, v)]
            for mode in ("qk8_all", "pv8"):
                qk8 = mode == "qk8_all"
                received_mixed = transport(
                    x, wq, wk, table, 1e-5, n, group, mode=mode, kernels=CPU, normalize=normalize
                )
                packed = pack_received(received_mixed, layout=cpu_layout)
                assert packed.kernel == ("LaserTuned" if qk8 else "LaserPvOnly")
                for i, (raw, item) in enumerate(zip(received_mixed, (packed.q, packed.k, packed.v))):
                    quantized = (i < 2) == qk8
                    assert raw.quantized == quantized
                    if quantized:
                        torch.testing.assert_close(raw.data, expected[i], rtol=0, atol=0)
                        torch.testing.assert_close(raw.scale, scales[i], rtol=0, atol=0)
                        assert torch.equal(item.data, cpu_layout(expected[i], i == 2))
                    else:
                        assert raw.dtype == torch.bfloat16 and raw.scale is None
                        assert torch.equal(raw.data, floats[i])
                        target_fp = cpu_layout(floats[i].float() / 256, False).to(item.data.dtype)
                        assert torch.equal(item.data, target_fp)
                    item.audit_values()
            if rank == 0:
                print("PASS QK-only and PV-only payload, packing, dtype, scale and consumer", rows)
            out = restore_padding(inputs.q.data.bfloat16(), n, rows * world)
            assert out.size(1) == world * rows and not out[:, n:].count_nonzero()
            parts = out.view(world, rows, 2, 128).contiguous()
            inverse = torch.empty_like(parts)
            dist.all_to_all_single(inverse, parts, group=group)
            local = inverse.transpose(0, 1).reshape(rows, heads, 128)
            all_q = ref(shards, wq, wk, n, 0, heads)[0][0]
            target = F.pad(all_q, (0, 0, 0, 0, 0, pad))[0, rank * rows : (rank + 1) * rows]
            assert torch.equal(local, target.bfloat16())
            if rank == 0:
                print(f"PASS world={world} rows={rows} valid={n} distinct_sources={world} QKV+scales+VT+inverse")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--world", type=int, default=8)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rendezvous = (Path(tmp) / "group").as_uri()
        mp.spawn(worker, args=(args.world, rendezvous), nprocs=args.world)
