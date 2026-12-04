#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_attn — HIF8_V9 diffusion attention backend（覆盖 FLASH_ATTN）。

QFA 与 V9 是同级的两种 HiF8 FA 实现（HIF8_ATTN_IMPL 二选一），本模块是
attention 侧总入口：backend 注册 + 守卫判定 + 单文档契约 + 实现分发。

容器 vllm-omni v0.30.0-a5 的真实框架是：
  - backend 类提供 get_impl_cls() 返回 AttentionImpl
  - AttentionImpl.forward_npu(query, key, value, attn_metadata) 实现 NPU 前向

本适配层：
  - Hif8AttnBackend(FlashAttentionBackend)：覆盖 FLASH_ATTN 的 impl，
    通过 register_diffusion_backend(DiffusionAttentionBackendEnum.FLASH_ATTN, ...) 注入；
    serve 配置 --diffusion-attention-backend FLASH_ATTN 即走 v9。
  - Hif8AttnImpl(FlashAttentionImpl)：重写 forward_npu——
    满足 v9 约束（D=128, 非 GQA, 非 ring, 单请求）时走 V9 adapter，
    否则回退 super().forward_npu（bf16 mindiesd/laser）。

v1.1（2026-11-13）packed 单文档契约（计划书《H3_V9_packed契约适配修正计划书》）：
  v1.0 见 packed metadata（cu_seqlens 四件套）一票否决 → H3 主 DiT 在 USP 非
  ring 下每次 forward 都带 cu_seqlens（minimax_h3_transformer.py:748
  "npu_attn_varlen": not use_ring）→ serve 下 100% 静默回退 laser，V9 从未执行。
  修正 = 平移 45.9 R1 已验证的单文档契约（hif8_pfa_plugin.py，2026-11-04 全链
  实证：banner×5 / FAILCOUNT=0 / 50 步×2 md5 一致 / SSIM 0.9517）：
    - [1, T, N, D] BSND + cu_seqlens ≤ 3 条目（无 pad 单文档或 [real, pad]）
    - max_seqlen_q/k 为 Python int（避免 device sync）
    - 命中 → Q/K/V 零拷贝前缀切片到 real 文档 → adapter → pad 行回填 0
    - 未命中（真多文档/并发请求）→ 回退，once-per-reason 日志
  回退判定职责拆分：_should_use_v9 只管结构性约束（D/GQA/causal/spans），
  packed 判定上移到 forward_npu 由 _resolve_single_doc_packed 决定"切多少"。

回退日志纪律（45.9 误诊教训）：50 层 × 50 步 × refiner 上万次调用，回退必须
带日志且按 reason 去重（once-per-reason），验收判据 grep -c fallback == 0。
"""
from __future__ import annotations

import os
from typing import Optional

import torch

try:
    from hif8_dev.hif8_v9_adapter import Hif8V9Adapter, HIF8_V9_MOCK
except Exception:
    from hif8_v9_adapter import Hif8V9Adapter, HIF8_V9_MOCK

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
            self.causal = causal
            self.softmax_scale = softmax_scale
        def forward_npu(self, query, key, value, attn_metadata=None):
            raise NotImplementedError
    # fallback enums/dict for dry-run
    class _EnumMeta(type):
        pass

V9_HEAD_DIM = int(os.environ.get("HIF8_V9_HEAD_DIM", "128"))

# H3 单请求 packed 契约的 metadata 键（vllm-omni abstract.py 定义的 varlen 四件套）
_PACKED_KEYS = ("cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k")

# H3 extra 里会改变注意力语义的非默认模式键：v9 只实现稠密 full attention，
# 这些键出现时必须显式回退（防"悄悄算出不同结果"——45.9 误诊教训：不可见
# 的行为分叉比可见的回退更危险）
_NON_DEFAULT_MODE_KEYS = (
    "vsa_h3_sparsity",                        # VSA 块稀疏：稀疏 ≠ 稠密
    "gate_compress",                           # VSA 门控分支
    "vdn_window",                              # VDN 窗口变体
    "minimax_h3_reference_kv_post_parallel",   # Ref2VA reference-KV（未在 v9 验证）
    "minimax_h3_compact_reference_rows",
)

# once-per-reason 回退日志去重集（进程级）
_FALLBACK_LOGGED: set[str] = set()


def _get_logger():
    """真机用 vllm logger；CPU dry-run 退化为 print。"""
    try:
        import vllm.logger as _vlog
        return _vlog.init_logger(__name__)
    except Exception:
        import logging
        return logging.getLogger(__name__)


def _log_fallback_once(reason: str) -> None:
    """回退日志，按 reason 类别去重（不含 per-call 变量，防刷屏）。

    50 层 × 50 步 × 2 refiner 层每请求上万次调用：裸打日志会淹掉 serve log；
    完全静默则让我们在 A5 上绕了一整圈误诊（计划书 §0.4）。once-per-reason
    是两头的平衡——验收判据 `grep -c "HIF8_V9] fallback" serve.log == 0`。
    """
    if reason in _FALLBACK_LOGGED:
        return
    _FALLBACK_LOGGED.add(reason)
    _get_logger().warning("[HIF8_V9] fallback (%s); using parent bf16 path", reason)


def _resolve_single_doc_packed(query: torch.Tensor, key: torch.Tensor,
                               extra: dict) -> Optional[tuple[int, int]]:
    """H3 单请求 packed 契约（平移自 45.9 R1 / vllm-omni 0.30 原生实现）。

    返回 (used_q, used_k)：real 文档长度，对 Q/K/V 做零拷贝前缀切片用；
    None = 契约不通过（真多文档 / 形态不符），调用方回退父类。

    通过条件（每条都对应 45.9 实证的 metadata 形态）：
      - query/key 是 [1, T, N, D] BSND 单 packed batch；
      - cu_seqlens_q/k 形状一致且 ≤ 3 条目：2 条目 = 无 pad 单文档，
        3 条目 = [real, pad] 两文档且 real 是较长文档（与 max_seqlen 命名一致）；
      - max_seqlen_q/k 是 Python int 且 0 < used ≤ total（.shape 是 host 端
        元数据，整个解析零 device sync）。
    """
    if query.shape[0] != 1 or key.shape[0] != 1:
        return None
    if any(k not in extra for k in _PACKED_KEYS):
        return None
    cu_q, cu_k = extra["cu_seqlens_q"], extra["cu_seqlens_k"]
    used_q, used_k = extra["max_seqlen_q"], extra["max_seqlen_k"]
    # max_seqlen 必须 Python int：若是 0-dim tensor 会隐式 device sync
    if not isinstance(used_q, int) or not isinstance(used_k, int):
        return None
    total_q, total_k = int(query.shape[1]), int(key.shape[1])
    # cu 条目数不一致 / >3（真多文档打包）→ 回退
    if cu_q.shape[0] != cu_k.shape[0] or cu_q.shape[0] > 3:
        return None
    if not (0 < used_q <= total_q) or not (0 < used_k <= total_k):
        return None
    if used_q == total_q and used_k == total_k:
        # 无 padding 文档：单条全长文档
        return total_q, total_k
    if cu_q.shape[0] == 3 and used_q >= total_q - used_q and used_k >= total_k - used_k:
        # [real, pad] 两文档打包：real 必须较长（否则 max_seqlen 命名失真）
        return used_q, used_k
    return None


def _is_single_doc_real_pad(pp) -> bool:
    """packed_padding 是否为 H3 单请求 [real,pad] 单文档契约（sync-free 预检）。

    与 _resolve_single_doc_packed 的 host 元数据原则一致：只读 shape 与
    Python int，不读张量值 —— serve 的 cu_seqlens 是 device 张量
    （minimax_h3_transformer.py:1590 "attention never reads cu_seqlens
    scalars off the device"），读值会在热路径上 device-sync。
      - q_length / kv_length 是 Python int 且相等（real 前缀长）；
      - cu_seqlens_q/k 存在且各恰 2 条目（numel，零 sync）。
    值级契约（规范化 [0,used]、4 条目真多文档等）由 forward_npu 里
    _resolve_single_doc_packed 对 extra 真实张量权威校验（不符 → 回退+日志）。
    """
    if pp is None:
        return True
    try:
        if not isinstance(pp.q_length, int) or not isinstance(pp.kv_length, int):
            return False
        if pp.q_length != pp.kv_length:
            return False
        cuq, cuk = pp.cu_seqlens_q, pp.cu_seqlens_k
        if cuq is None or cuk is None:
            return False
        if cuq.numel() != 2 or cuk.numel() != 2:
            return False
        return True
    except Exception:
        return False


_V9_SHAPE_SEEN = set()


class Hif8AttnImpl(FlashAttentionImpl):
    """V9 all-hiF8 PFA 的 AttentionImpl。

    结构性约束（D=128、非 GQA、非 causal）不满足 → 回退父类；
    packed metadata 由 forward_npu 里的单文档契约解析（v1.1）。
    """

    def __init__(self, *args, **kwargs):
        self.head_size = kwargs.get("head_size", V9_HEAD_DIM)
        self.num_kv_heads = kwargs.get("num_kv_heads", kwargs.get("num_heads"))
        super().__init__(*args, **kwargs)
        self.v9_adapter = Hif8V9Adapter(mock=HIF8_V9_MOCK)

    def _run_qfa(self, q, k, v):
        """quant_flash_attn (CANN 9.2 cann_ops_transformer) all-hiF8 前向，
        与 v9_adapter 同级的另一 FA 算子实现（非 fallback）。BSND bf16 in/out。"""
        from hif8_dev.hif8_qfa import quant_fa_forward
        return quant_fa_forward(q, k, v,
                                softmax_scale=getattr(self, "softmax_scale", 1.0),
                                causal=False)

    # -- 结构性回退判定（不含 packed，packed 在 forward_npu 里解析） --------
    def _should_use_v9(self, attn_metadata) -> bool:
        if os.environ.get("HIF8_V9_DISABLE"):
            _log_fallback_once("v9 guard: HIF8_V9_DISABLE")
            return False

        # D 必须为 128（v9 kernel 约束）
        if self.head_size is not None and int(self.head_size) != V9_HEAD_DIM:
            _log_fallback_once("v9 guard: head_size!=128 head_size=%s" % self.head_size)
            return False
        # GQA：num_kv_heads != num_heads 回退
        if self.num_kv_heads is not None and self.num_heads is not None and \
                int(self.num_kv_heads) != int(self.num_heads):
            _log_fallback_once("v9 guard: GQA num_kv_heads=%s num_heads=%s" %
                               (self.num_kv_heads, self.num_heads))
            return False
        # v9 kernel 无 causal 语义（full attention）：causal=True 一律回退。
        # H3 主 attn 与 token_refiner 均为 causal=False；此条显式化原本的
        # 隐性假设，防未来接 causal 调用方时静默算错。
        if getattr(self, "causal", False):
            _log_fallback_once("v9 guard: causal=True")
            return False
        if attn_metadata is None:
            return True
        # packed_padding 非 None 且不是 H3 单请求 [real,pad] 单文档契约
        # （sync-free 预检：q_len==kv_len Python int + cu 各恰 2 条目）→ 真多文档
        # 打包，上游显式说不行的不能抢。H3 单请求（mask_free_packed_padding=True，
        # NPU+use_ring=False）照填非 None PackedPaddingMetadata（cu 是 device 张量，
        # 读值会 device-sync）；放行后真实张量契约由 forward_npu 里
        # _resolve_single_doc_packed 权威校验（4 条目真多文档在那里被拦下并回退）。
        pp = getattr(attn_metadata, "packed_padding", None)
        if pp is not None and not _is_single_doc_real_pad(pp):
            _log_fallback_once("v9 guard: multi-doc packed_padding")
            return False
        # 显式多请求
        extra = getattr(attn_metadata, "extra", None) or {}
        if extra.get("num_requests", 1) and extra.get("num_requests", 1) > 1:
            _log_fallback_once("v9 guard: num_requests>1")
            return False
        # full_attn_spans（piecewise 分段注意力）回退
        if getattr(attn_metadata, "full_attn_spans", None):
            _log_fallback_once("v9 guard: full_attn_spans")
            return False
        return True

    # -- NPU 前向 ------------------------------------------------------------
    def forward_npu(self, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor,
                    attn_metadata: "AttentionMetadata | None" = None) -> torch.Tensor:
        """NPU: v9 all-hiF8 优先；不满足约束回退父类 laser/bf16。

        v1.1 packed 流程：契约解析 → 零拷贝前缀切片 → adapter → pad 回填。
        切片后 q/k/v 仍是 [1, used, N, D] BSND，adapter 内部 BSND->(B*N,used,D)
        平移对 MQ != SKV 天然支持（_call_v9_kernel 独立读 mq/kv 传 GetWs）。
        """
        if os.environ.get("HIF8_DEBUG_SHAPES"):
            _sk = (tuple(query.shape), tuple(key.shape))
            if _sk not in _V9_SHAPE_SEEN:
                _V9_SHAPE_SEEN.add(_sk)
                _get_logger().debug(
                    "[hif8_shapes] q=%s k=%s v=%s softmax_scale=%s num_heads=%s head_size=%s",
                    tuple(query.shape), tuple(key.shape), tuple(value.shape),
                    getattr(self, "softmax_scale", None),
                    getattr(self, "num_heads", None),
                    getattr(self, "head_size", None))

        if not self._should_use_v9(attn_metadata):
            return super().forward_npu(query, key, value, attn_metadata)

        extra = (getattr(attn_metadata, "extra", None) or {}) if attn_metadata is not None else {}
        resolved = _resolve_single_doc_packed(query, key, extra)
        if resolved is None:
            # 真多文档 / 契约形态不符 → 回退（once-per-reason）
            _log_fallback_once("packed contract rejected")
            return super().forward_npu(query, key, value, attn_metadata)
        used_q, used_k = resolved
        if os.environ.get("HIF8_DEBUG_SHAPES"):
            _uk = ("used", used_q, used_k)
            if _uk not in _V9_SHAPE_SEEN:
                _V9_SHAPE_SEEN.add(_uk)
                _get_logger().debug("[hif8_shapes] used_q=%s used_k=%s", used_q, used_k)


        # 非默认注意力模式守卫：v9 只实现稠密 full，VSA 稀疏/VDN/reference-KV
        # 语义不同 → 回退，而不是悄悄算出另一个结果
        non_default = [k for k in _NON_DEFAULT_MODE_KEYS if k in extra]
        if non_default:
            _log_fallback_once("non-default attention mode: " + ",".join(sorted(non_default)))
            return super().forward_npu(query, key, value, attn_metadata)

        # ring 序列并行守卫（45.9 R1 同款）：ring 下张量是行分片 P2P 数据流，
        # 契约/cu 依然合法但单卡 v9 调用无法复现 ring 语义 → 必须回退
        if extra.get("npu_attn_varlen", False) is not True:
            _log_fallback_once("ring sequence parallel active")
            return super().forward_npu(query, key, value, attn_metadata)

        # 零拷贝前缀切片（pad 是后缀；45.9 同法）
        qv = query[:, :used_q]
        kv = key[:, :used_k]
        vv = value[:, :used_k]

        if os.environ.get("HIF8_ATTN_IMPL", "").lower() == "qfa":
            # quant_flash_attn 路径（默认 CANN 包），与 v9 同一守卫集（D=128/非GQA/非causal）。
            # 默认包 quant_flash_attn 的 head_dim 仅支持 {64,72,128,256}（EZ9903）；
            # 其它 head_dim（如 token_refiner 的 D）一律回退父类 bf16，避免算子崩。
            hd = qv.shape[-1] if qv.ndim else None
            if hd not in (64, 72, 128, 256):
                _log_fallback_once(f"qfa guard: unsupported head_dim={hd} (default cann supports 64/72/128/256)")
                return super().forward_npu(query, key, value, attn_metadata)
            if getattr(self, "causal", False):
                _log_fallback_once("qfa guard: causal=True")
                return super().forward_npu(query, key, value, attn_metadata)
            try:
                out = self._run_qfa(qv, kv, vv)
            except Exception as e:
                _log_fallback_once(f"qfa path failed: {type(e).__name__}")
                return super().forward_npu(query, key, value, attn_metadata)
            if used_q != query.shape[1]:
                full = torch.zeros_like(query)
                full[:, :used_q] = out.to(query.dtype)
                return full
            return out.to(query.dtype)

        try:
            out = self.v9_adapter.forward(qv, kv, vv, valid_kv_length=None, scale=1.0)
        except Exception as e:  # pragma: no cover - 真机回退兜底
            _log_fallback_once(f"kernel path failed: {type(e).__name__}")
            return super().forward_npu(query, key, value, attn_metadata)

        # pad 行回填 0：adapter 只写了 used_q 行，输出必须补回原 shape
        # （下游 O-proj / a2a#2 按全长 T 消费）
        if used_q != query.shape[1]:
            full = torch.zeros_like(query)
            full[:, :used_q] = out.to(query.dtype)
            return full
        return out.to(query.dtype)


class Hif8AttnBackend(FlashAttentionBackend):
    """覆盖 FLASH_ATTN 的 diffusion backend：V9 all-hiF8 impl。"""

    @staticmethod
    def get_name() -> str:
        return "HIF8_V9_ATTN"

    @staticmethod
    def get_impl_cls() -> type:
        return Hif8AttnImpl


def _register():
    """把 Hif8V9 接到 FLASH_ATTN 上（容器真实 run 通过 FLASH_ATTN 走到 v9）。"""
    if not HAS_VLLM_OMNI:
        return
    # Let the upstream interface layer dispatch to our impl.
    FlashAttentionBackend.get_impl_cls = staticmethod(lambda: Hif8AttnImpl)
    ok = False
    try:
        ok = bool(register_diffusion_backend(
            DiffusionAttentionBackendEnum.FLASH_ATTN,
            "hif8_dev.hif8_attn.Hif8AttnBackend",
        ))
    except Exception as e:  # pragma: no cover
        _get_logger().warning("[HIF8_V9] register_diffusion_backend failed: %s", e)
    # C4：注册结果必须可见——裸吞会让"backend 没接上"与"kernel 回退"两种
    # 失败混淆成同一种静默
    if ok:
        _get_logger().info("[HIF8_V9] backend registered: FLASH_ATTN -> Hif8AttnBackend")
    elif HAS_VLLM_OMNI:
        _get_logger().warning("[HIF8_V9] backend registration returned falsy")


_register()


# ---------------------------------------------------------------------------
# 自检（CPU dry-run，零占卡）
# ---------------------------------------------------------------------------
def _selftest():
    print("HAS_VLLM_OMNI:", HAS_VLLM_OMNI)
    print("HIF8_V9_MOCK:", HIF8_V9_MOCK)

    import numpy as np  # noqa: F401  （仅 selftest 临时用，跑完即释放）

    # ---- 契约单测（计划书 §1.5 六用例） ------------------------------------
    def _mk_qkv(b, tq, tk, n=2, d=4):
        q = torch.randn(b, tq, n, d)
        k = torch.randn(b, tk, n, d)
        v = torch.randn(b, tk, n, d)
        return q, k, v

    # 用例 1：无 pad 单文档（cu 2 条目，max_seqlen == total）
    q, k, v = _mk_qkv(1, 8, 8)
    extra = {"cu_seqlens_q": torch.tensor([0, 8]), "cu_seqlens_k": torch.tensor([0, 8]),
             "max_seqlen_q": 8, "max_seqlen_k": 8}
    assert _resolve_single_doc_packed(q, k, extra) == (8, 8)

    # 用例 2：[real, pad]（cu 3 条目，real 较长）→ H3 主 DiT 常态
    q, k, v = _mk_qkv(1, 10, 10)
    extra = {"cu_seqlens_q": torch.tensor([0, 7, 10]), "cu_seqlens_k": torch.tensor([0, 7, 10]),
             "max_seqlen_q": 7, "max_seqlen_k": 7}
    assert _resolve_single_doc_packed(q, k, extra) == (7, 7)

    # 用例 3：真多文档（cu 4 条目）→ None
    q, k, v = _mk_qkv(1, 10, 10)
    extra = {"cu_seqlens_q": torch.tensor([0, 4, 7, 10]), "cu_seqlens_k": torch.tensor([0, 4, 7, 10]),
             "max_seqlen_q": 4, "max_seqlen_k": 4}
    assert _resolve_single_doc_packed(q, k, extra) is None

    # 用例 4：B != 1 → None
    q, k, v = _mk_qkv(2, 8, 8)
    extra = {"cu_seqlens_q": torch.tensor([0, 8]), "cu_seqlens_k": torch.tensor([0, 8]),
             "max_seqlen_q": 8, "max_seqlen_k": 8}
    assert _resolve_single_doc_packed(q, k, extra) is None

    # 用例 5：max_seqlen 是 tensor（会隐式 sync）→ None
    q, k, v = _mk_qkv(1, 8, 8)
    extra = {"cu_seqlens_q": torch.tensor([0, 8]), "cu_seqlens_k": torch.tensor([0, 8]),
             "max_seqlen_q": torch.tensor(8), "max_seqlen_k": torch.tensor(8)}
    assert _resolve_single_doc_packed(q, k, extra) is None

    # 用例 6：[pad, real] 顺序（real 短于 pad）→ None（max_seqlen 命名失真）
    q, k, v = _mk_qkv(1, 10, 10)
    extra = {"cu_seqlens_q": torch.tensor([0, 7, 10]), "cu_seqlens_k": torch.tensor([0, 7, 10]),
             "max_seqlen_q": 3, "max_seqlen_k": 3}
    assert _resolve_single_doc_packed(q, k, extra) is None

    # 用例 7（补）：契约键缺失 → None
    q, k, v = _mk_qkv(1, 8, 8)
    assert _resolve_single_doc_packed(q, k, {"cu_seqlens_q": torch.tensor([0, 8])}) is None
    print("CONTRACT CASES: 7/7 PASS")

    # ---- 结构性判定（v1.1：packed 不再在 _should_use_v9 里否决） -----------
    impl = Hif8AttnImpl(num_heads=14, head_size=128, softmax_scale=0.1,
                               causal=False, num_kv_heads=14)
    assert impl.head_size == 128
    class M:
        packed_padding = None
        full_attn_spans = None
        extra: dict = {}
    # packed 单文档形态不再被 _should_use_v9 拒绝（决策权移交契约函数）
    m = M(); m.extra = {"cu_seqlens_q": [0, 5]}
    assert impl._should_use_v9(m) is True
    # causal=True 仍拒绝（v9 无 causal 语义，显式化）
    impl_c = Hif8AttnImpl(num_heads=14, head_size=128, softmax_scale=0.1,
                                 causal=True, num_kv_heads=14)
    assert impl_c._should_use_v9(M()) is False
    impl2 = Hif8AttnImpl(num_heads=14, head_size=64, softmax_scale=0.1,
                                causal=False, num_kv_heads=14)
    assert impl2._should_use_v9(M()) is False  # D != 128
    impl3 = Hif8AttnImpl(num_heads=14, head_size=128, softmax_scale=0.1,
                                causal=False, num_kv_heads=7)
    assert impl3._should_use_v9(M()) is False  # GQA
    m = M()
    m.packed_padding = object()
    assert impl._should_use_v9(m) is False
    # G5 fix 回归：H3 单请求 [real,pad] PackedPaddingMetadata（2 元素规范化
    # cu、q_len==kv_len、host int）必须放行，不再回退
    class PP:
        q_length = 7; kv_length = 7
        cu_seqlens_q = torch.tensor([0, 7]); cu_seqlens_k = torch.tensor([0, 7])
    m = M(); m.packed_padding = PP()
    assert impl._should_use_v9(m) is True, "G5 fix: single-doc [real,pad] must pass"
    # 3 条目 cu（非规范化单文档契约）/ 真多文档仍必须回退
    class PPMulti:
        q_length = 9; kv_length = 9
        cu_seqlens_q = torch.tensor([0, 4, 9]); cu_seqlens_k = torch.tensor([0, 4, 9])
    m = M(); m.packed_padding = PPMulti()
    assert impl._should_use_v9(m) is False, "G5: 3-elem cu / multi-doc must still revert"
    # G5 v2: serve 真实形态 —— cu 是 device 张量（meta 模拟非 CPU），预检只看
    # shape（零 sync），必须放行
    class PPDev:
        q_length = 7; kv_length = 7
        cu_seqlens_q = torch.empty(2, dtype=torch.int32, device="meta")
        cu_seqlens_k = torch.empty(2, dtype=torch.int32, device="meta")
    m = M(); m.packed_padding = PPDev()
    assert impl._should_use_v9(m) is True, "G5 v2: device-resident 2-elem cu must pass"
    # q_len != kv_len（real 与 kv 长度不一致）仍必须回退
    class PPLong:
        q_length = 7; kv_length = 8
        cu_seqlens_q = torch.tensor([0, 7]); cu_seqlens_k = torch.tensor([0, 8])
    m = M(); m.packed_padding = PPLong()
    assert impl._should_use_v9(m) is False, "G5 v2: q_len != kv_len must still revert"
    m = M(); m.full_attn_spans = [(0, 4)]
    assert impl._should_use_v9(m) is False
    print("STRUCTURAL CASES: 10/10 PASS")

    # ---- forward_npu MOCK 链路（切片 + 回填语义） --------------------------
    # 用 H3 形态 metadata：[real, pad] 打包，验证输出 shape == 输入 shape
    class M2:
        packed_padding = None
        full_attn_spans = None
        extra = {"cu_seqlens_q": torch.tensor([0, 7, 10]), "cu_seqlens_k": torch.tensor([0, 7, 10]),
                 "max_seqlen_q": 7, "max_seqlen_k": 7,
                 "npu_attn_varlen": True}
    torch.manual_seed(0)
    q, k, v = _mk_qkv(1, 10, 10, n=2, d=8)
    impl_m = Hif8AttnImpl(num_heads=2, head_size=128, softmax_scale=0.1,
                                 causal=False, num_kv_heads=2)
    impl_m.v9_adapter = Hif8V9Adapter(mock=True)   # 强制 MOCK，不占卡
    out = impl_m.forward_npu(q, k, v, M2())
    assert out.shape == q.shape, f"pad 回填失败: {out.shape} != {q.shape}"
    # MOCK 参考是 causal tril（adapter 已知口径），数值只验有限性不验精确
    assert torch.isfinite(out).all()
    print("MOCK FORWARD: shape/backfill PASS (out [1,10,2,8])")

    # MOCK 下纯单文档（无 pad）走通
    class M3:
        packed_padding = None
        full_attn_spans = None
        extra = {"cu_seqlens_q": torch.tensor([0, 10]), "cu_seqlens_k": torch.tensor([0, 10]),
                 "max_seqlen_q": 10, "max_seqlen_k": 10,
                 "npu_attn_varlen": True}
    out2 = impl_m.forward_npu(q, k, v, M3())
    assert out2.shape == q.shape
    print("MOCK FORWARD (no-pad doc): PASS")

    # ---- 守卫用例：ring / 非默认模式必须走父类 -----------------------------
    # CPU stub 的父类 forward_npu raise NotImplementedError —— "到达父类"
    # 的可观测证据（真机上等价于回退 laser）
    class M4:   # 契约通过但 ring 激活（npu_attn_varlen=False）
        packed_padding = None
        full_attn_spans = None
        extra = {"cu_seqlens_q": torch.tensor([0, 7, 10]), "cu_seqlens_k": torch.tensor([0, 7, 10]),
                 "max_seqlen_q": 7, "max_seqlen_k": 7,
                 "npu_attn_varlen": False}
    _FALLBACK_LOGGED.clear()
    try:
        impl_m.forward_npu(q, k, v, M4())
    except (NotImplementedError, AttributeError):
        # CPU stub 抛 NotImplementedError；真机框架下父类需要完整 metadata
        # （attn_mask 等），stub 抛 AttributeError——都证明"走到了父类"。
        pass
    assert "ring sequence parallel active" in _FALLBACK_LOGGED, "ring 回退日志未触发"
    class M5:   # VSA 稀疏模式键存在
        packed_padding = None
        full_attn_spans = None
        extra = {"cu_seqlens_q": torch.tensor([0, 7, 10]), "cu_seqlens_k": torch.tensor([0, 7, 10]),
                 "max_seqlen_q": 7, "max_seqlen_k": 7,
                 "npu_attn_varlen": True,
                 "vsa_h3_sparsity": object()}
    _FALLBACK_LOGGED.clear()
    try:
        impl_m.forward_npu(q, k, v, M5())
    except (NotImplementedError, AttributeError):
        pass
    assert any(r.startswith("non-default attention mode") for r in _FALLBACK_LOGGED), \
        "非默认模式回退日志未触发"
    print("RING/VSA GUARDS: PASS (fallback to parent verified)")

    # ---- once-per-reason 日志去重 ------------------------------------------
    _FALLBACK_LOGGED.clear()
    _log_fallback_once("packed contract rejected")
    _log_fallback_once("packed contract rejected")   # 同 reason 第二次应被吞
    assert len(_FALLBACK_LOGGED) == 1
    print("FALLBACK LOG once-per-reason: PASS")

    print("SELFTEST PASS")


if __name__ == "__main__":
    _selftest()
