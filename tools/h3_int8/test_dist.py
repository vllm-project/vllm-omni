"""Eight-process c10d test with unique sources and independent full-sequence reference."""
import argparse
from datetime import timedelta
from pathlib import Path
import sys
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parents[2] / "vllm_omni/diffusion/attention"))
from backends.int8_ulysses import Shard, pack_received, restore_padding, transport


def project(x, wq, wk, table, eps):
    q, k, v = x.view(len(x), 3, -1, 128).unbind(1)
    c, s = table.float().view(len(x), 1, 96).chunk(2, dim=-1)

    def rotate(t, weight):
        z = t.float()
        z = (z * (z.square().mean(-1, keepdim=True) + eps).rsqrt() * weight).bfloat16().float()
        a, b, tail = z.split((48, 48, 32), -1)
        return torch.cat((a*c - b*s, b*c + a*s, tail), -1).bfloat16().float()

    return rotate(q,wq), rotate(k,wk), v.float()


class CPU:
    @staticmethod
    def statistics(x, wq, wk, table, eps, spec):
        n, h, w = spec.valid, spec.heads, spec.world
        all_stats = x.new_zeros((1 + 2*(w-1), h), dtype=torch.float32)
        q,k,v = project(x[:n],wq,wk,table[:n],eps)
        all_stats[0] = v.abs().amax((0,2))
        for side, active in enumerate((spec.left,spec.right)):
            if active:
                edge = spec.rank - 1 + side
                start = 0 if not side else 128*(spec.blocks-1) - spec.prefix
                end = 128 - spec.prefix if not side else n
                for i,val in enumerate((q,k)):
                    all_stats[1+2*edge+i] = val[start:end].abs().amax((0,2))
        return all_stats

    @staticmethod
    def encode(x, wq, wk, table, eps, spec, stats):
        q,k,v = project(x,wq,wk,table,eps)
        result = x.new_zeros((3, spec.rows, spec.heads,128), dtype=torch.int8)
        scales = x.new_zeros((2, spec.heads, spec.slots), dtype=torch.float32)
        for role,t in enumerate((q,k)):
            for b in range(spec.blocks):
                start, end = max(0,b*128-spec.prefix), min(spec.valid,(b+1)*128-spec.prefix)
                block = t[start:end]
                peak = block.abs().amax((0,2))
                if b == 0 and spec.left:
                    peak = stats[1+2*(spec.rank-1)+role]
                if b == spec.blocks-1 and spec.right:
                    peak = stats[1+2*spec.rank+role]
                gain = 127 / peak.masked_fill(peak==0,1.)
                scales[role,:,b] = torch.where(peak==0,0.,1/gain)
                result[role,start:end] = (block*gain[None,:,None]).round().to(torch.int8)
        vscale = stats[0].clamp_min(1e-9) / 127
        result[2,:spec.valid] = (v[:spec.valid]/vscale[None,:,None]).round().to(torch.int8)
        return result, scales, vscale


def source(rank, rows, heads):
    rng = torch.Generator().manual_seed(378+rank)
    x = torch.randn((rows,3,heads,128), generator=rng, dtype=torch.bfloat16)
    x[:,2].mul_(rank+1)
    x[:,2,:,0] = torch.arange(heads) + 16 * rank
    x[0,:,0] = 0
    angles = torch.randn((rows,48),generator=rng)
    return x.flatten(1), torch.cat((angles.cos(),angles.sin()),dim=1).bfloat16()


def ref(shards,wq,wk,n,first,count):
    xs, tables = zip(*shards)
    q,k,v = project(torch.cat(xs)[:n],wq,wk,torch.cat(tables)[:n],1e-5)
    ref_codes = []
    ref_scales = []
    for data in (q,k):
        whole = F.pad(data[:,first:first+count],(0,0,0,0,0,(-n)%128)).view(-1,128,count,128)
        peak = whole.abs().amax((1,3))
        gain = 127/peak.masked_fill(peak==0,1.)
        ref_codes.append((whole * gain[:,None,:,None]).round().to(torch.int8).view(1,-1,count,128)[:,:n])
        ref_scales.append(torch.where(peak==0,0.,1/gain).T.contiguous().unsqueeze(0))
    vf = v[:,first:first+count]
    vs = vf.abs().amax((0,2)).clamp_min(1e-9)/127
    ref_codes.append((vf/vs[None,:,None]).round().to(torch.int8)[None])
    ref_scales.append(vs)
    return ref_codes,ref_scales


def cpu_layout(x,transpose):
    y = F.pad(x.transpose(1,2),(0,0,0,(-x.size(1))%256))
    if transpose:
        y=y.view(1,x.size(2),-1,128,128).transpose(-1,-2)
    return y.contiguous().view(1,x.size(2),-1,128)


def assert_agreement(rank, group):
    from backends.route10 import agree
    from backends.quant_abi import ContractError

    extra = dict(dense07_layer=1, dense07_step=6, max_seqlen_q=1087)
    agree(group, "cpu", extra, None, 137, 1096)
    for reason, rows in (("sparse" if rank else None,137), (None,137+int(rank==1))):
        try:
            agree(group, "cpu", extra, reason, rows,1096)
        except ContractError as exc:
            assert str(exc) == "ulysses_rank_disagreement"
        else:
            raise AssertionError("inconsistent route was accepted")
    if rank==0:
        print("PASS all ranks reject mismatched schedule and geometry")


def worker(rank,world,url):
    torch.set_num_threads(1)
    dist.init_process_group("gloo",init_method=url,rank=rank,world_size=world,timeout=timedelta(seconds=90))
    group=dist.group.WORLD
    try:
        assert_agreement(rank,group)
        for rows,pad in ((137,9),(128,0),(231,10)):
            heads = world*2
            n = rows*world-pad
            shards = [source(i,rows,heads) for i in range(world)]
            shards[-1][0][rows-pad:].fill_(1e15)
            wq=torch.linspace(-2,1,128).bfloat16()
            wk=torch.linspace(2,-1,128).bfloat16()
            x,table=shards[rank]
            received=transport(x,wq,wk,table,1e-5,n,group,kernels=CPU)
            expected, scales=ref(shards,wq,wk,n,rank*2,2)
            for i,item in enumerate(received):
                torch.testing.assert_close(item.data,expected[i],rtol=0,atol=0)
                torch.testing.assert_close(item.scale,scales[i],rtol=0,atol=0)
            inputs=pack_received(received,layout=cpu_layout)
            assert inputs.kernel=="LaserPvFuse"
            for tensor,expected_values in zip((inputs.q,inputs.k,inputs.v),expected):
                assert torch.equal(tensor.data,cpu_layout(expected_values,tensor.role=="v"))
                tensor.audit_values()
            # Stand-in consumer returns head-specific codes for each source position.
            out=restore_padding(inputs.q.data.bfloat16(),n,rows*world)
            assert out.size(1)==world*rows and not out[:,n:].count_nonzero()
            parts=out.view(world,rows,2,128).contiguous()
            inverse=torch.empty_like(parts)
            dist.all_to_all_single(inverse,parts,group=group)
            local=inverse.transpose(0,1).reshape(rows,heads,128)
            all_q=ref(shards,wq,wk,n,0,heads)[0][0]
            target=F.pad(all_q,(0,0,0,0,0,pad))[0,rank*rows:(rank+1)*rows]
            assert torch.equal(local,target.bfloat16())
            if rank==0:
                print(f"PASS world={world} rows={rows} valid={n} distinct_sources={world} QKV+scales+VT+inverse")
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--world",type=int,default=8)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        rendezvous=(Path(tmp)/"group").as_uri()
        mp.spawn(worker,args=(args.world,rendezvous),nprocs=args.world)
