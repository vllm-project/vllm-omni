# SPDX-License-Identifier: Apache-2.0
"""A2 single-request dense consumers. No dtype fallback inside a consumer."""

import json
import os
import warnings
from contextvars import ContextVar
import torch
from .quant_abi import ContractError, bind

_active = ContextVar("h3_route", default=None)


def fallback(extra, code):
    if extra.get("dense07_mode","bf16") == "bf16":
        return
    state = _active.get()
    if state is not None:
        if state.get("fallback"):
            return
        state["fallback"] = code
    log("fallback", abi=1, requested=extra["dense07_mode"], layer=extra.get("dense07_layer"),
        step=extra.get("dense07_step"), reason=code)
    if os.getenv("H3_ABI_STRICT") == "1":
        raise ContractError(code)
    warnings.warn("H3 quantized dense fallback: " + code, RuntimeWarning)


def dispatch(callback, query, key, value, metadata):
    extra = metadata.extra
    state = {}
    token = _active.set(state)
    try:
        if extra.get("kv_cache_dtype") not in (None, "float", "auto"):
            fallback(extra, "precision_conflict")
        elif extra.get("dense07_block"):
            fallback(extra, extra["dense07_block"])
        result = callback(query,key,value,metadata)
        if not state.get("consumed") and not state.get("fallback"):
            fallback(extra, "backend_bypass")
        return result
    finally:
        _active.reset(token)


def record_inputs(bundle,layer,step):
    if os.getenv("H3_TRACE") or os.getenv("H3_ABI_VALUES")=="1":
        args = (bundle.q,bundle.k,bundle.v)
        if os.getenv("H3_ABI_VALUES")=="1":
            for t in args:
                t.audit_values()
        log("quant_inputs",abi=1,layer=layer,step=step,kernel=bundle.kernel,
            inputs=[t.metadata() for t in args],softmax="float",history="fp32")

def log(event, **values):
    dest = os.environ.get("H3_TRACE")
    if dest:
        with open(f"{dest}/{os.getpid()}.jsonl", "a") as f:
            f.write(json.dumps(dict(event=event, rank=os.getenv("RANK"), **values)) + "\n")


def reason(layer, q, k, v, valid, scale, extra):
    if layer in (45, 49) and extra.get("dense07_mode") == "qk8":
        return "sensitive"
    if extra.get("dense07_block"):
        return extra["dense07_block"]
    if extra.get("minimax_h3_compact_reference_rows"):
        return "reference_compact"
    if extra.get("kv_cache_dtype") not in (None, "auto", "float"):
        return "precision_conflict"
    if extra.get("laser_input_scale") != 256 or scale != 128**-0.5:
        return "scale"
    if not q.dtype == k.dtype == v.dtype == torch.bfloat16:
        return "dtype"
    if q.device != k.device or q.device != v.device:
        return "device"
    if any(t.ndim != 4 for t in (q,k,v)):
        return "shape"
    if q.shape[0] != 1 or k.shape[0] != 1 or q.shape[2:] != (7, 128) or k.shape[2:] != (7, 128) or k.shape != v.shape:
        return "shape"
    if not (0 < valid <= q.size(1) <= 131072 and 0 < k.size(1) <= 131072):
        return "length"
    mode = extra.get("dense07_mode")
    if mode not in ("bf16","qk8","qk8_all","both","pv8"):
        return "unsupported_mode"
    required = {"both":("laser_vpack","laser_pv_fuse"),"pv8":("laser_pv_only",)}
    if not all(hasattr(torch.ops.mindiesd, name)
               for name in required.get(mode,("laser_pack","laser_tuned"))):
        return "missing_kernel"
    return None


def run(q, k, v, n, mode, layer=-1, step=None):
    if mode in ("qk8", "qk8_all"):
        qi, ki, vt, qs, ks = torch.ops.mindiesd.laser_pack(q.contiguous(), k.contiguous(), v.contiguous(), n)
        args = bind(q,k,v,n,qi,ki,vt,qs,ks,qk8=True,pv8=False)
        record_inputs(args,layer,step)
        a,b,c=args.q,args.k,args.v
        y = torch.ops.mindiesd.laser_tuned(a.data,b.data,c.data,a.scale,b.scale,(-b.valid)%256)
        out = y[:, :, : q.size(1)].transpose(1, 2) * 256.0
    elif mode in ("pv8", "both"):
        from .pv5 import pv_attention
        out = pv_attention(q.contiguous(), k.contiguous(), v.contiguous(), n, mode == "both",layer,step)
    else:
        raise ValueError(mode)
    if out.device != q.device or out.shape != q.shape or out.dtype != q.dtype:
        raise RuntimeError("output_contract")
    if os.getenv("H3_TRACE"):
        log(
            "dense",
            step=step,
            layer=layer,
            mode=mode,
            valid=n,
            kernel={"qk8_all":"LaserTuned","qk8":"LaserTuned","pv8":"LaserPvOnly","both":"LaserPvFuse"}[mode],
            out=str(out.dtype),
        )
    state = _active.get()
    if state is not None:
        state["consumed"] = True
    return out


_current="bf16"
def select_mode(layer):
    global _current
    if layer==0:
        with open(os.environ["H3_MODE_FILE"]) as f:
            _current=f.read().strip()
        if _current not in ("bf16","qk8","qk8_all","pv8","both"):
            raise RuntimeError("invalid dense mode")
    return _current

def switch(name):
    value = os.getenv("ATTN_QUANT_" + name)
    if value not in (None, "0", "1"):
        raise ValueError(f"ATTN_QUANT_{name} must be 0 or 1")
    return None if value is None else value == "1"


def dense_mode(layer):
    qk, pv = switch("QK"), switch("PV")
    if qk is None and pv is None:
        return select_mode(layer) if os.getenv("H3_DENSE07") == "dynamic" else os.getenv("H3_DENSE07", "bf16")
    return ("bf16", "qk8_all", "pv8", "both")[int(bool(qk)) + 2 * int(bool(pv))]
