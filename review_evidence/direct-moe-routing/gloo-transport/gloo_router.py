"""Run the live Hunyuan router over CPU/Gloo; the tensor collective never touches an accelerator."""
import hashlib
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
from vllm.distributed.device_communicators.all2all import AgRsAll2AllManager
from vllm.distributed.device_communicators.cpu_communicator import CpuCommunicator
from vllm.model_executor.layers.fused_moe.router.custom_routing_router import CustomRoutingRouter
from vllm.model_executor.layers.fused_moe.runner import moe_runner
from vllm_omni.model_executor.models.hunyuan_image3 import hunyuan_image3 as model

def raw(rank, rows, dtype):
    gen=torch.Generator().manual_seed(421 + rank)
    h=torch.randn(rows,32,generator=gen).to(dtype)
    g=torch.randn(rows,64,generator=gen)
    g[0,:]=0
    g[1,:9]=torch.linspace(9.999,10.001,9)
    return h,g

def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()

def main():
    arm, dest = sys.argv[1:]
    dist.init_process_group("gloo")
    rank=dist.get_rank()
    world=dist.get_world_size()
    assert world==2
    communicator=SimpleNamespace(world_size=world,dist_module=dist,device_group=dist.group.WORLD)
    def all_gather(x,dim=0):
        return CpuCommunicator.all_gather(communicator,x,dim)
    def all_gatherv(tensors,dim,sizes):
        assert dim==0
        padded=[]
        for tensor in tensors:
            temporary=tensor.new_zeros((max(sizes),*tensor.shape[1:]))
            temporary[:tensor.shape[0]].copy_(tensor)
            joined=all_gather(temporary,dim=0)
            chunks=joined.split(max(sizes))
            padded.append(torch.cat([chunk[:rows] for chunk,rows in zip(chunks,sizes)]))
        return padded
    results=[]
    for path,rows_per_rank in (("pcp",[4,4]),("ep_equal",[4,4]),("ep_ragged",[3,5])):
        ep=path.startswith("ep")
        group=SimpleNamespace(rank_in_group=rank,world_size=2,all_gather=all_gather,all_gatherv=all_gatherv)
        manager=SimpleNamespace(_get_comm_group=lambda sp:group,_get_sizes=lambda rows,g:rows_per_rank)
        group.dispatch_router_logits=lambda h,g,sp:AgRsAll2AllManager.dispatch_router_logits(manager,h,g,sp)
        runner=SimpleNamespace(do_naive_dispatch_combine=ep,moe_config=SimpleNamespace(is_sequence_parallel=True,pcp_size=1 if ep else 2,moe_parallel_config=SimpleNamespace(use_all2all_kernels=False)),_quantizes_before_pcp_gather=lambda:False)
        for dtype in (torch.bfloat16,torch.float32):
            for topk in (1,8):
                h,logits=raw(rank,rows_per_rank[rank],dtype)
                def experts(hidden_states,router_logits):
                    with patch.object(moe_runner,"get_pcp_group",return_value=group), patch.object(moe_runner,"get_ep_group",return_value=group):
                        gather_h,gather_g,scale=moe_runner.MoERunner._maybe_dispatch(runner,hidden_states,router_logits)
                    assert scale is None
                    fn=model._hunyuan_image3_topk if arm=="candidate" else model._hunyuan_image3_unpack_packed_topk
                    custom=CustomRoutingRouter(top_k=topk,global_num_experts=64,custom_routing_function=fn,renormalize=False)
                    weights,ids=custom._compute_routing(gather_h,gather_g,indices_type=None)
                    ref_logits=torch.cat([raw(r,rows,dtype)[1] for r,rows in enumerate(rows_per_rank)])
                    v,i=torch.topk(torch.softmax(ref_logits,dim=-1,dtype=torch.float32),topk,dim=-1)
                    w=(v/v.sum(dim=-1,keepdim=True).clamp(min=1e-8)).to(dtype).float()
                    assert torch.equal(w.view(torch.uint8),weights.view(torch.uint8)) and torch.equal(i.int(),ids)
                    results.append(dict(kind=path,topk=topk,dtype=str(dtype),rank=rank,rows=rows_per_rank,local_router_bytes=router_logits.numel()*router_logits.element_size(),gathered_router_bytes=gather_g.numel()*gather_g.element_size(),weight_bytes=digest(weights),expert_ids=digest(ids),exact=True))
                    return hidden_states
                block=SimpleNamespace(gate=lambda x:(logits,None),experts=experts,top_k=topk)
                model.HunyuanImage3SparseMoeBlock.forward(block,h)
    dist.destroy_process_group()
    Path(dest,f"{arm}-rank{rank}.json").write_text(json.dumps(results,indent=2)+"\n")

if __name__=="__main__":
    main()
