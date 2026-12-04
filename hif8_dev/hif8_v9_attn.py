#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_v9_attn — HIF8_V9 diffusion attention backend（覆盖 FLASH_ATTN）。

容器 vllm-omni v0.30.0-a5 的真实框架是：
  - backend 类提供 get_impl_cls() 返回 AttentionImpl
  - AttentionImpl.forward_npu(query, key, value, attn_metadata) 实现 NPU 前向

本适配层：
  - Hif8V9AttentionBackend(FlashAttentionBackend)：覆盖 FLASH_ATTN 的 impl，
    通过 register_diffusion_backend(DiffusionAttentionBackendEnum.FLASH_ATTN, ...) 注入；
    serve 配置 --diffusion-attention-backend FLASH_ATTN 即走 v9。
  - Hif8V9AttentionImpl(FlashAttentionImpl)：重写 forward_npu——
    满足 v9 约束（D=128, 非 packed 单请求, 非 GQA, 非 ring）时走 V9 adapter，
    否则回退 CANN 9.2 quant_flash_attn（QKV=HiF8 per-tensor, P=FP8-E4M3），
    默认绝不静默回退 bf16（仅 HIF8_QFA_ALLOW_BF16_LASTRESORT=1 时允许）。
"""
from __future__ import annotations

import os
from typing import Optional

import torch

try:
    from hif8_dev.hif8_v9_adapter import Hif8V9Adapter, HIF8_V9_MOCK
except Exception:
    from hif8_v9_adapter import Hif8V9Adapter, HIF8_V9_MOCK

try:
    from hif8_dev.hif8_qfa import (
        quant_fa_forward as _qfa_forward,
        is_available as _qfa_available,
    )
except Exception:
    try:
        from hif8_qfa import (
            quant_fa_forward as _qfa_forward,
            is_available as _qfa_available,
        )
    except Exception:
        _qfa_forward = None
        _qfa_available = None

# ---------------------------------------------------------------------------
# vllm-omni 框架导入
# ---------------------------------------------------------------------------
try:
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import (
        FlashAttentionBackend, FlashAttentionImpl,
    )
    from vllm_omni.diffusion.attention.backends.registry import (
        DiffusionAttentionBackendEnum, register_diffusion_backend,
    )
    HAS_VLLM_OMNI = True
except Exception:  # pragma: no cover - CPU dry-run
    HAS_VLLM_OMNI = False
    class FlashAttentionBackend:
        pass
    class FlashAttentionImpl:
        def __init__(self, num_heads=None, head_size=None, softmax_scale=1.0,
                     causal=False, num_kv_heads=None, **kw):
            self.num_heads = num_heads
            self.head_size = head_size
            self.num_kv_heads = num_kv_heads
            self.softmax_scale = softmax_scale
            self.causal = causal
        def forward_npu(self, query, key, value, attn_metadata=None):
            raise NotImplementedError
    # fallback enums/dict for dry-run
    class _EnumMeta(type):
        pass

V9_HEAD_DIM = int(os.environ.get("HIF8_V9_HEAD_DIM", "128"))

# v9 all-hiF8 kernel 的数值至今未通过校验（serve env 下实测 rel ~1021），
# 默认直接走 quant_flash_attn HiF8（已验证 cos ~0.9985）。
# HIF8_V9_ENABLE=1 才会尝试 v9（失败/不可用时仍回退 quant_flash_attn）。
V9_ENABLE = os.environ.get("HIF8_V9_ENABLE", "0") == "1"


class Hif8V9AttentionImpl(FlashAttentionImpl):
    """V9 all-hiF8 PFA 的 AttentionImpl。

    仅覆盖 NPU varlen 单请求、D=128、非 GQA、非 ring 分支；不满足约束或
    v9 forward 失败时回退 CANN 9.2 quant_flash_attn（HiF8 量化 FA），
    默认绝不静默回退 bf16。
    """

    def __init__(self, *args, **kwargs):
        self.head_size = kwargs.get("head_size", V9_HEAD_DIM)
        self.num_kv_heads = kwargs.get("num_kv_heads", kwargs.get("num_heads"))
        super().__init__(*args, **kwargs)
        self.v9_adapter = Hif8V9Adapter(mock=HIF8_V9_MOCK)

    # -- 回退判定 ------------------------------------------------------------
    def _should_use_v9(self, attn_metadata) -> bool:
        # D 必须为 128（v9 kernel 约束）
        if self.head_size is not None and int(self.head_size) != V9_HEAD_DIM:
            return False
        # GQA：num_kv_heads != num_heads 回退
        if self.num_kv_heads is not None and self.num_heads is not None and \
                int(self.num_kv_heads) != int(self.num_heads):
            return False
        if attn_metadata is None:
            return True
        # packed / 多请求（含 padding）回退
        if getattr(attn_metadata, "packed_padding", None):
            return False
        extra = getattr(attn_metadata, "extra", None) or {}
        packed_keys = ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k")
        if any(k in extra for k in packed_keys):
            return False
        # 显式多请求
        if extra.get("num_requests", 1) and extra.get("num_requests", 1) > 1:
            return False
        # full_attn_spans（piecewise）回退
        if getattr(attn_metadata, "full_attn_spans", None):
            return False
        return True

    # -- NPU 前向 ------------------------------------------------------------
    def forward_npu(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                    attn_metadata: "AttentionMetadata | None" = None) -> torch.Tensor:
        """NPU: 默认 quant_flash_attn HiF8；HIF8_V9_ENABLE=1 时 v9 优先、
        不满足约束或 v9 失败时仍回退 quant_flash_attn。绝不静默回退 bf16。"""
        self._last_attn_metadata = attn_metadata
        if not getattr(self, "_logged_path", False):
            import vllm.logger as _vlog
            _vlog.init_logger(__name__).info(
                "Hif8V9AttentionImpl attention path: %s",
                "v9-first (HIF8_V9_ENABLE=1)" if V9_ENABLE
                else "quant_flash_attn HiF8 (v9 disabled by default)")
            self._logged_path = True
        if V9_ENABLE and self._should_use_v9(attn_metadata):
            kv_len = None
            if attn_metadata is not None:
                kv_len = (getattr(attn_metadata, "extra", None) or {}).get("valid_kv_length")
            try:
                return self.v9_adapter.forward(
                    query, key, value,
                    valid_kv_length=kv_len if kv_len is not None else None,
                    scale=1.0,
                )
            except Exception as e:  # pragma: no cover - 真机回退兜底
                import vllm.logger as _vlog
                _vlog.init_logger(__name__).warning(
                    "HIF8_V9 forward failed (%s); falling back to quant_flash_attn HiF8", e)
        return self._quant_fa_fallback(query, key, value)

    # -- quant_flash_attn HiF8 兜底 -------------------------------------------
    def _quant_fa_fallback(self, query, key, value) -> torch.Tensor:
        """CANN 9.2 quant_flash_attn（QKV=HiF8 per-tensor, P=FP8-E4M3）。

        quant_flash_attn 的 HIF8 模式与 v9 一样只支持 head_dim=128。
        默认绝不静默回退 bf16；仅当 HIF8_QFA_ALLOW_BF16_LASTRESORT=1 且
        quant_flash_attn 不可用/抛错（或 D!=128 物理不支持）时，才允许父类
        bf16 forward_npu 兜底。
        """
        allow_bf16 = os.environ.get("HIF8_QFA_ALLOW_BF16_LASTRESORT", "0") == "1"
        import vllm.logger as _vlog
        _log = _vlog.init_logger(__name__)
        if self.head_size is not None and int(self.head_size) != V9_HEAD_DIM:
            if not allow_bf16:
                raise RuntimeError(
                    "head_dim=%s != %s: v9 and quant_flash_attn HiF8 both only "
                    "support head_dim=128, and bf16 last-resort is not allowed "
                    "(set HIF8_QFA_ALLOW_BF16_LASTRESORT=1 to permit bf16)"
                    % (self.head_size, V9_HEAD_DIM))
            _log.warning("head_dim != 128; LAST-RESORT bf16 forward_npu")
            return super().forward_npu(
                query, key, value, getattr(self, "_last_attn_metadata", None))
        if _qfa_forward is not None and _qfa_available():
            try:
                return _qfa_forward(
                    query, key, value,
                    softmax_scale=getattr(self, "softmax_scale", None)
                                  or float(self.head_size) ** -0.5,
                    causal=bool(getattr(self, "causal", False)),
                )
            except Exception as e:
                if not allow_bf16:
                    raise RuntimeError(
                        "quant_flash_attn HiF8 fallback failed and bf16 last-resort "
                        "is not allowed (set HIF8_QFA_ALLOW_BF16_LASTRESORT=1 to "
                        "permit bf16): %s" % e) from e
                _log.warning("quant_flash_attn failed (%s); LAST-RESORT bf16 forward_npu", e)
        else:
            if not allow_bf16:
                raise RuntimeError(
                    "quant_flash_attn unavailable (need CANN 9.2 cann_ops_transformer "
                    "in PYTHONPATH + LD_LIBRARY_PATH) and bf16 last-resort is not "
                    "allowed (set HIF8_QFA_ALLOW_BF16_LASTRESORT=1 to permit bf16)")
            _log.warning("quant_flash_attn unavailable; LAST-RESORT bf16 forward_npu")
        # 仅 HIF8_QFA_ALLOW_BF16_LASTRESORT=1 时到达
        return super().forward_npu(
            query, key, value, getattr(self, "_last_attn_metadata", None))


class Hif8V9AttentionBackend(FlashAttentionBackend):
    """覆盖 FLASH_ATTN 的 diffusion backend：V9 all-hiF8 impl。"""

    @staticmethod
    def get_name() -> str:
        return "HIF8_V9_ATTN"

    @staticmethod
    def get_impl_cls() -> type:
        return Hif8V9AttentionImpl


def _register():
    """把 Hif8V9 接到 FLASH_ATTN 上（容器真实 run 通过 FLASH_ATTN 走到 v9）。"""
    if not HAS_VLLM_OMNI:
        return
    # Let the upstream interface layer dispatch to our impl.
    FlashAttentionBackend.get_impl_cls = staticmethod(lambda: Hif8V9AttentionImpl)
    try:
        register_diffusion_backend(
            DiffusionAttentionBackendEnum.FLASH_ATTN,
            "hif8_dev.hif8_v9_attn.Hif8V9AttentionBackend",
        )
    except Exception:  # pragma: no cover
        pass


_register()


# ---------------------------------------------------------------------------
# 自检（CPU dry-run）
# ---------------------------------------------------------------------------
def _selftest():
    print("HAS_VLLM_OMNI:", HAS_VLLM_OMNI)
    print("HIF8_V9_MOCK:", HIF8_V9_MOCK)
    from hif8_v9_adapter import Hif8V9Adapter
    impl = Hif8V9AttentionImpl(num_heads=14, head_size=128, softmax_scale=0.1,
                               causal=True, num_kv_heads=14)
    assert impl.head_size == 128
    class M:
        packed_padding = None
        full_attn_spans = None
        extra = {}
    assert impl._should_use_v9(M()) is True
    m = M()
    m.packed_padding = object()
    assert impl._should_use_v9(m) is False
    m = M(); m.extra = {"cu_seqlens_q": [0, 5]}
    assert impl._should_use_v9(m) is False
    impl2 = Hif8V9AttentionImpl(num_heads=14, head_size=64, softmax_scale=0.1,
                                causal=True, num_kv_heads=14)
    assert impl2._should_use_v9(M()) is False  # D != 128
    impl3 = Hif8V9AttentionImpl(num_heads=14, head_size=128, softmax_scale=0.1,
                                causal=True, num_kv_heads=7)
    assert impl3._should_use_v9(M()) is False  # GQA
    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
