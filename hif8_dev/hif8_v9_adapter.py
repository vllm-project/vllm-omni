#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_v9_adapter — V9 all-hiF8 PFA kernel 的 ctypes 运行时适配层。

结构迁移自本地 CPU dry-run 版，但 `_call_v9_kernel` 已填充为真正的
aclnn ctypes 绑定（在 target 容器内运行，torch_npu 2.10.0 + CANN 9.1.0 + 重编译 v9 opp）。

接口：
  BSND bf16 -> per-tensor×15 hif8 encode (cast_to_fp8) -> (B*H, S, D) hif8 uint8
  -> v9 aclnn kernel (ctypes) -> (B*H, S, D) bf16 -> 回 BSND

位点映射：
  B  QKV 进 FA 前  -> 本 adapter 入口 hif8 encode（per-tensor×15）
  P  attention 概率矩阵 -> v9 kernel 内静态×15（烧进 kernel）

MOCK 开关：HIF8_V9_MOCK=1 时返回 bf16 参考实现（不调 v9 kernel）。

ctypes 绑定依赖（target 容器）：
  - libcust_opapi.so   (v9 custom opp, CANN 9.1.0 重编译版)
  - libascendcl.so / libnnopbase.so (CANN runtime / aclCreateTensor)
  - aclnnPfaFdV9Allhif8Kernel[GetWorkspaceSize]
"""
from __future__ import annotations

import ctypes
import os
from typing import Optional, Tuple

import torch

HIF8_ANCHOR = 15.0

# MOCK 开关：1 -> 返回 bf16 参考实现（不调 v9 kernel）
HIF8_V9_MOCK = os.environ.get("HIF8_V9_MOCK", "0") == "1"

_TORCH_NPU = None
_ACL_INFO = None


def _get_acl():
    """延迟初始化 ctypes aclnn 绑定（仅 NPU 环境）。返回模块级单例。"""
    global _ACL_INFO
    if _ACL_INFO is not None:
        return _ACL_INFO
    try:
        import torch_npu
    except Exception:
        raise RuntimeError("hif8 v9 kernel requires torch_npu")
    import numpy as np

    opapi_path = os.environ.get(
        "V9_OPAPI_LIB",
        "/home/h00638954/v9_deploy/opp_91/customize/op_api/lib/libcust_opapi.so",
    )
    try:
        opapi = ctypes.CDLL(opapi_path)
        ascendcl = ctypes.CDLL("libascendcl.so")
        nnopbase = ctypes.CDLL("libnnopbase.so")
    except OSError as e:
        raise RuntimeError(f"ctypes load failed for v9 op: {e}")

    GetWs = opapi.aclnnPfaFdV9Allhif8KernelGetWorkspaceSize
    GetWs.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint64), ctypes.POINTER(ctypes.c_void_p),
    ]
    GetWs.restype = ctypes.c_int32
    Run = opapi.aclnnPfaFdV9Allhif8Kernel
    Run.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_void_p, ctypes.c_void_p]
    Run.restype = ctypes.c_int32

    sync = ascendcl.aclrtSynchronizeStream
    sync.argtypes = [ctypes.c_void_p]
    sync.restype = ctypes.c_int32

    aclCreateTensor = nnopbase.aclCreateTensor
    aclCreateTensor.argtypes = [
        ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_int64, ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64), ctypes.c_uint64, ctypes.c_void_p,
    ]
    aclCreateTensor.restype = ctypes.c_void_p
    aclDestroyTensor = nnopbase.aclDestroyTensor
    aclDestroyTensor.argtypes = [ctypes.c_void_p]
    aclDestroyTensor.restype = ctypes.c_int32

    _ACL_INFO = dict(
        opapi=opapi, ascendcl=ascendcl, nnopbase=nnopbase,
        GetWs=GetWs, Run=Run, sync=sync,
        aclCreateTensor=aclCreateTensor, aclDestroyTensor=aclDestroyTensor,
    )
    return _ACL_INFO


# fused encode 开关：npu_dynamic_quant(dst_type=290, dst_type_max=15) 首次失败后粘性回退
_FUSED_ENCODE_OK = True


def _hif8_encode_per_tensor(x: torch.Tensor, anchor: float = HIF8_ANCHOR) -> Tuple[torch.Tensor, torch.Tensor]:
    """per-tensor×15 hif8 encode（device 端，无 host sync）。返回 (hif8_uint8, scale)。

    优先走 torch_npu.npu_dynamic_quant fused 算子（dst_type=290=hifloat8,
    dst_type_max=anchor），2026-11-14 A5 probe 实证与三趟参考逐位一致
    （code match 1.0000），37888x3072 bf16 上 ~6.5x；首次失败后粘性回退。
    """
    global _FUSED_ENCODE_OK
    if _FUSED_ENCODE_OK and x.dim() >= 2:
        try:
            import torch_npu
            y, scale = torch_npu.npu_dynamic_quant(
                x, smooth_scales=None, group_index=None,
                dst_type=290, quant_mode="pertensor", dst_type_max=float(anchor))
            return y.view(torch.uint8), scale
        except Exception:
            _FUSED_ENCODE_OK = False
    import torch_npu
    from torch_npu._C import _cd as _cd
    amax = x.float().abs().amax()
    amax = torch.where(torch.isfinite(amax) & (amax > 0), amax,
                       torch.ones_like(amax))
    scale = (amax / anchor).float()
    # encode x/(amax/anchor) so the code spans the +-anchor range; the v9
    # kernel decodes with the implicit anchor (15). Encoding raw x is wrong.
    h = _cd.cast_to_fp8(x.float() / scale, _cd.DType.hifloat8)
    return h.view(torch.uint8), scale


def _make_acl_tensor(aclCreateTensor, t: torch.Tensor, is_out: bool = False):
    """构造 aclTensor（device 指针 + ND 连续布局）。"""
    ACL_UINT8, ACL_BF16, ACL_FORMAT_ND = 4, 27, 2
    ptr = ctypes.c_void_p(t.data_ptr())
    dims = list(t.shape)
    nd = len(dims)
    dims_c = (ctypes.c_int64 * nd)(*dims)
    strides = [1] * nd
    acc = 1
    for i in range(nd - 1, -1, -1):
        strides[i] = acc
        acc *= dims[i]
    strides_c = (ctypes.c_int64 * nd)(*strides)
    dtype_enum = ACL_UINT8 if t.dtype == torch.uint8 else ACL_BF16
    return aclCreateTensor(dims_c, nd, dtype_enum, strides_c, 0, ACL_FORMAT_ND,
                           dims_c, nd, ptr)


class Hif8V9Adapter:
    """V9 all-hiF8 PFA kernel ctypes 适配器。"""

    def __init__(self, anchor: float = HIF8_ANCHOR, mock: Optional[bool] = None):
        self.anchor = anchor
        self.mock = HIF8_V9_MOCK if mock is None else mock

    def forward(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                valid_kv_length: Optional[torch.Tensor] = None,
                scale: float = 1.0) -> torch.Tensor:
        """BSND bf16 -> hif8 encode -> v9 aclnn kernel -> BSND bf16。"""
        if self.mock:
            return self._mock_forward(query, key, value, valid_kv_length, scale)
        B, S, N, D = query.shape
        q = query.permute(0, 2, 1, 3).reshape(B * N, S, D)
        k = key.permute(0, 2, 1, 3).reshape(B * N, S, D)
        v = value.permute(0, 2, 1, 3).reshape(B * N, S, D)
        # kv 前缀（valid_kv_length 零拷贝）
        if valid_kv_length is not None:
            kv_len = int(valid_kv_length.min().item())
            k = k[:, :kv_len, :]
            v = v[:, :kv_len, :]
        out = self._call_v9_kernel(q, k, v)
        out = out.reshape(B, N, S, D).permute(0, 2, 1, 3)
        return out.to(torch.bfloat16)

    # -- v9 kernel aclnn 调用 -------------------------------------------------
    def _call_v9_kernel(self, q, k, v):
        """q/k/v: (B*H, S, D) bf16 device -> (B*H, S, D) bf16 device。"""
        info = _get_acl()
        import torch_npu

        # official test.cpp semantics: (q, k, v, B=heads, MQ=seq, N=kv_seq,
        # D=head_dim, out); q/k/v are flat 2D (B*MQ, D) device tensors and the
        # kernel takes B (heads) explicitly. q: (nb, mq, d) -> (nb*mq, d).
        nb = q.shape[0]
        mq = q.shape[1]
        kv = k.shape[1]
        d = q.shape[2]
        B = nb

        # hif8 encode（per-tensor）-> uint8 device
        q_h, _ = _hif8_encode_per_tensor(q, self.anchor)
        k_h, _ = _hif8_encode_per_tensor(k, self.anchor)
        v_h, _ = _hif8_encode_per_tensor(v, self.anchor)

        out_t = torch.empty((nb * mq, d), dtype=torch.bfloat16, device=q.device)

        aclc = info["aclCreateTensor"]
        tq = _make_acl_tensor(aclc, q_h.reshape(nb * mq, d))
        tk = _make_acl_tensor(aclc, k_h.reshape(nb * kv, d))
        tv = _make_acl_tensor(aclc, v_h.reshape(nb * kv, d))
        to = _make_acl_tensor(aclc, out_t)

        dev = q.device.index if q.device.index is not None else 0
        stream_ptr = torch_npu._C._npu_getCurrentRawStream(dev)
        stream = ctypes.c_void_p(stream_ptr)

        GetWs = info["GetWs"]
        Run = info["Run"]
        ws = ctypes.c_uint64(0)
        execp = ctypes.c_void_p()
        r = GetWs(tq, tk, tv, B, mq, kv, d, to,
                  ctypes.byref(ws), ctypes.byref(execp))
        if r != 0:
            info["aclDestroyTensor"](tq); info["aclDestroyTensor"](tk)
            info["aclDestroyTensor"](tv); info["aclDestroyTensor"](to)
            raise RuntimeError(f"v9 GetWorkspaceSize failed: {r}")
        if ws.value:
            ws_t = torch.empty(ws.value, dtype=torch.uint8, device=q.device)
            ws_ptr = ctypes.c_void_p(ws_t.data_ptr())
        else:
            ws_t, ws_ptr = None, None
        r = Run(ws_ptr, ws.value, execp.value, stream)
        info["aclDestroyTensor"](tq); info["aclDestroyTensor"](tk)
        info["aclDestroyTensor"](tv); info["aclDestroyTensor"](to)
        if r != 0:
            raise RuntimeError(f"v9 Run failed: {r}")
        info["sync"](stream)
        return out_t

    # -- MOCK 参考实现 ------------------------------------------------------
    def _mock_forward(self, query, key, value, valid_kv_length, scale):
        B, S, N, D = query.shape
        q = query.permute(0, 2, 1, 3).reshape(B * N, S, D)
        k = key.permute(0, 2, 1, 3).reshape(B * N, S, D)
        v = value.permute(0, 2, 1, 3).reshape(B * N, S, D)
        if valid_kv_length is not None:
            kv_len = int(valid_kv_length.min().item())
            k = k[:, :kv_len, :]
            v = v[:, :kv_len, :]
        out = _bf16_reference(q, k, v, scale)
        return out.reshape(B, N, S, D).permute(0, 2, 1, 3).to(torch.bfloat16)


def _bf16_reference(query, key, value, scale):
    d = query.shape[-1]
    s = query.shape[1]
    kv = key.shape[1]
    scores = (query.float() @ key.float().transpose(-1, -2)) * (scale / (d ** 0.5))
    mask = torch.tril(torch.ones(s, kv, device=query.device, dtype=torch.bool))
    scores = scores.masked_fill(~mask, float("-inf"))
    probs = torch.softmax(scores, dim=-1)
    return probs @ value.float()


def _selftest():
    """接线级自检：MOCK 参考实现 + 形状流（CPU，零占卡）。"""
    adapter = Hif8V9Adapter(mock=True)
    B, S, N, D = 1, 8, 2, 4
    torch.manual_seed(0)
    q = torch.randn(B, S, N, D, dtype=torch.bfloat16)
    k = torch.randn(B, S, N, D, dtype=torch.bfloat16)
    v = torch.randn(B, S, N, D, dtype=torch.bfloat16)
    out = adapter.forward(q, k, v, scale=1.0)
    assert out.shape == (B, S, N, D) and out.dtype == torch.bfloat16
    out2 = adapter.forward(q, k, v, valid_kv_length=torch.tensor([5]), scale=1.0)
    assert out2.shape == (B, S, N, D)
    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
