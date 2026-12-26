"""Replay actual patched H3 forward/packed-attention methods with CPU fixtures."""
import ast
import os
import sys
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

ROOT=Path(__file__).parent
from types import ModuleType
for pkg in ("vllm_omni","vllm_omni.diffusion","vllm_omni.diffusion.attention"):
    mod = ModuleType(pkg)
    mod.__path__ = [str(ROOT.parents[1].joinpath(*pkg.split(".")))]
    sys.modules[pkg] = mod
from vllm_omni.diffusion.attention.backends import route10 as route
from vllm_omni.diffusion.attention.backends.quant_abi import ContractError

PREFIX = "vllm_omni.diffusion"
sys.modules[PREFIX+".forward_context"]=NS(is_forward_context_available=lambda:False, get_forward_context=lambda:None)
sys.modules[PREFIX+".attention.parallel.ulysses"]=NS(
    UlyssesParallelAttention=object,get_ulysses_mode=lambda **kw:"strict",_UlyssesCtx=NS)
calls=[]


def normalize(q,k,*args):
    calls.append("normalized")
    return q+1, k+2


def methods():
    path=ROOT.parents[1]/"vllm_omni/diffusion/models/minimax_h3/minimax_h3_blocks.py"
    tree=ast.parse(path.read_text(encoding="utf-8"))
    model=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=="MiniMaxH3Attention")
    fields={"_project_raw","_normalize_projection","_project_qkv","_run_packed_attention","forward"}
    methods=[n for n in model.body if isinstance(n,ast.FunctionDef) and n.name in fields]
    assert len(methods)==len(fields)
    for method in methods:
        method.decorator_list=[]
    model.body=methods
    model.bases=[]
    scope=dict(torch=torch,os=os,__package__=PREFIX+".models.minimax_h3",fused_qk_norm_rope=normalize,
               _ring_sequence_parallel_is_active=lambda a:False,MINIMAX_H3_LASER_INPUT_SCALE=256.,
               AttentionMetadata=lambda **kw:NS(**kw,full_attn_spans=None),PackedPaddingMetadata=NS)
    tree.body=[ast.ImportFrom(module="__future__",names=[ast.alias(name="annotations")],level=0),model]
    exec(compile(ast.fix_missing_locations(tree),str(path),"exec"),scope)
    return scope["MiniMaxH3Attention"]


class Impl:
    name="RAINFUSION_ATTN"
    supports_prefix_kv_slicing=True
    supports_packed_mask_free=staticmethod(lambda:False)
    get_name=classmethod(lambda cls: cls.name)
    sparse=False
    def _resolve_plan(self,meta):
        calls.append("plan")
        return object() if self.sparse else None
    def __call__(self,q,k,v,metadata):
        calls.append("old_path")
        assert (q==1).all() and (k==2).all()
        return q
    def effective_attention(self):
        return self,Impl,None
    def _get_active_parallel_strategy(self):
        return NS(enabled=True,name="ulysses",_ulysses_pg=None)
    def _assert_metadata_compatible(self,*a,**kw):
        pass
    use_ring=False
    is_paged_kv_active=staticmethod(lambda:False)
    _effective_kv_cache_dtype=staticmethod(lambda:None)


def project(x):
    calls.append("projection")
    return torch.zeros((len(x),56*384),dtype=torch.bfloat16),None


def dense_standin(module,meta,x,table,total):
    impl,why=route._route(module.attention,meta)
    if why=="sparse":
        return None
    assert impl is module.attention.dense_fallback and meta.extra["dense07_mode"]=="both"
    assert total==105536 and meta.extra["max_seqlen_q"]==105527
    calls.append("dense")
    return torch.ones((len(x),56,128),dtype=torch.bfloat16)


def test_model():
    module=methods()()
    module.dense07_layer=0
    module.num_heads=module.num_kv_heads=56
    module.head_dim=128
    module.vdn=module.to_gate_compress=module.vsa_sparsity=None
    module.vsa_tile_size=128
    module.vsa_ref_policy='none'
    module.vsa_ref_keep_rate=1.0
    module.qkv_proj=project
    module.out_proj=lambda tensor:(tensor,None)
    module.q_norm=module.k_norm=NS(weight=torch.ones(128),variance_epsilon=1e-5)
    module.attention=Impl()
    module.attention.dense_fallback=object()
    table=torch.zeros((2,96),dtype=torch.bfloat16)
    cu=torch.tensor((0,105527,105536))
    for mode,sparse,on,expected in [
        ("both",False,True,["projection","plan","dense"]),
        ("both",True,True,["projection","plan","normalized","old_path"]),
        ("qk8_all",False,True,["projection","normalized","old_path"]),
        ("pv8",False,True,["projection","normalized","old_path"]),
        ("bf16",False,True,["projection","normalized","old_path"]),
        ("both",False,False,["projection","normalized","old_path"]),
    ]:
        calls.clear()
        module.attention.sparse=sparse
        with patch.dict(os.environ,{"H3_DENSE07":mode,"ATTN_QUANT_ULYSSES":str(int(on))},clear=True), \
                patch.object(route,"try_dense",dense_standin):
            y=module.forward(torch.zeros((2,128)),rope_table=table,cu_seqlens=cu,max_seqlen=105527,
                             packed_total=105536)
            assert y.shape==(2,56*128) and torch.all(y==1)
            assert calls==expected,(calls,expected)
            print("PASS model",mode,"sparse",sparse,"enabled",on,calls)
    with patch.dict(os.environ,{"H3_ABI_STRICT":"1"},clear=True):
        try:
            route._defer({},"test_decline",strict=True)
        except ContractError:
            print("PASS strict refusal")
        else:
            raise AssertionError("strict refusal")

def test_route():
    """Execute the actual preflight, consumption and reverse boundary with a fixture group."""
    class MockPg:
        name="ulysses"
        enabled=True
        _ulysses_pg="local"
        _scatter_idx=2
        _gather_idx=1
        _use_sync=False
        def post_attention(self,y,ctx):
            assert ctx.name=="ulysses" and y.shape==(1,1024,7,128)
            calls.append("reverse")
            return torch.zeros((1,128,56,128),dtype=torch.bfloat16).as_subclass(NPUProjection)
    strategy=MockPg()
    class FakeDense:
        causal=False
        softmax_scale=128**-0.5
        def _resolve_packed_seq_npu(self,q,k,info):
            assert q.shape==k.shape==(1,1024,7,128)
            return [1015,1024],[1015,1024]
    class NPUInfo:
        type="npu"
    impl=Impl()
    impl.dense_fallback=FakeDense()
    impl._get_active_parallel_strategy=lambda:strategy
    module=NS(attention=impl,num_heads=56,num_kv_heads=56,head_dim=128)
    extra=dict(max_seqlen_q=1015,max_seqlen_k=1015,dense07_layer=3,dense07_mode="both",
               dense07_step=35,laser_input_scale=256,npu_attn_varlen=True)
    md=NS(extra=extra,attn_mask=None,full_attn_spans=None)
    x=torch.empty((128,21504),dtype=torch.bfloat16)
    table=torch.zeros((128,96),dtype=torch.bfloat16)
    w=torch.empty(128,dtype=x.dtype)
    ctx=sys.modules[PREFIX+".attention.parallel.ulysses"]
    from contextlib import ExitStack
    device = NPUInfo()
    class NPUProjection(torch.Tensor):
        @property
        def device(self):
            return device
    x,table,w=[p.as_subclass(NPUProjection) for p in (x,table,w)]
    module.q_norm=module.k_norm=NS(weight=w,variance_epsilon=1e-5)
    items=[NS(data=torch.empty((1,1015,7,128),dtype=torch.int8),
              scale=torch.ones(7) if i==2 else torch.ones(1,7,8),dtype=torch.int8) for i in range(3)]
    with ExitStack() as changes:
        changes.enter_context(patch.object(ctx,"UlyssesParallelAttention",MockPg))
        changes.enter_context(patch.object(route.dist,"get_world_size",lambda g:8))
        changes.enter_context(patch.object(route.dist,"get_rank",lambda g:0))
        changes.enter_context(patch.object(route,"agree",lambda *a:calls.append("agree")))
        changes.enter_context(patch.object(route,"transport",lambda *a:items))
        changes.enter_context(patch.object(route,"attend",lambda *a:torch.zeros((1,1024,7,128),dtype=torch.bfloat16)))
        changes.enter_context(patch.object(route.torch.ops.mindiesd,"laser_vpack",object(),create=True))
        changes.enter_context(patch.object(route.torch.ops.mindiesd,"laser_pv_fuse",object(),create=True))
        changes.enter_context(patch.dict(os.environ,{"MINDIE_SD_FA_TYPE":"ascend_laser_attention","H3_ABI_STRICT":"1"}))
        y=route.try_dense(module,md,x,table,1024)
        assert y.shape==(128,56,128)
        impl.sparse=True
        assert route.try_dense(module,md,x,table,1024) is None
        impl.sparse=False
        extra["dense07_block"]="vdn"
        try:
            route.try_dense(module,md,x,table,1024)
        except ContractError as e:
            assert str(e)=="vdn"
        else:
            raise AssertionError
        print("PASS route selection, plan skip, laser entry, post_attention and strict rejection")

if __name__=="__main__":
    test_model()
    test_route()
