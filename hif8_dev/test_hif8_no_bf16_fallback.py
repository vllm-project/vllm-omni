#!/usr/bin/env python
# =============================================================================
# test_hif8_no_bf16_fallback.py
# 回归测试：验证 H3 单请求 attention 不会回退到 BF16 FlashAttentionScore。
#
# 根因（见 hif8_attn_fallback_rootcause.md + commit 1facad84d）：
#   _should_use_v9 的 G5 守卫（attn_metadata.packed_padding != None）把 H3 单请求
#   [real,pad] 布局误判成"多文档打包"，静默回退父类 BF16 FA。
#   H3 单请求（minimax_h3_transformer.py:583）在 mask_free_packed_padding=True
#   （NPU 且 use_ring=False）时照填非 None 的 PackedPaddingMetadata → G5 触发。
#
# 两阶段：
#   PHASE 1 decision : CPU 确定性路由判定 —— forward_npu 是否走到 v9/qfa，
#                      而非父类 BF16 FA。不需要 NPU。
#   PHASE 2 npu      : 真实 NPU 执行 —— 跑一次 forward，日志出现 "used_q=" 且无
#                      "[HIF8_V9] fallback" 才算真走 hiF8 kernel。需要空闲卡。
#
# 退出码：0=PASS，1=FAIL。
# =============================================================================
import os, sys, argparse
import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--phase", default="decision", choices=["decision", "npu", "both"])
    p.add_argument("--impl", default="v9", choices=["v9", "qfa"])
    p.add_argument("--total", type=int, default=256, help="packed 总长 (real+pad)")
    p.add_argument("--used", type=int, default=128, help="real 前缀长")
    p.add_argument("--nheads", type=int, default=8, help="tensor 头数 (小=快; 守卫读实例属性)")
    p.add_argument("--head", type=int, default=128, help="head_dim (v9 kernel 约束=128)")
    p.add_argument("--global-heads", type=int, default=56, help="实例 num_heads/num_kv_heads (H3 MHA=56)")
    return p.parse_args()


def build_realistic_metadata(used, total, device="cpu"):
    """复刻 H3 单请求 [real,pad] AttentionMetadata (minimax_h3_transformer.py:583)。"""
    from vllm_omni.diffusion.attention.backends.abstract import (
        AttentionMetadata, PackedPaddingMetadata,
    )
    cu = torch.tensor([0, used, total], dtype=torch.int32, device=device)
    return AttentionMetadata(
        attn_mask=None,
        # mask_free_packed_padding=True 时 H3 填非 None（单请求也填！）
        packed_padding=PackedPaddingMetadata(
            q_length=used, kv_length=used,
            cu_seqlens_q=cu[:2], cu_seqlens_k=cu[:2],
        ),
        extra={
            "cu_seqlens_q": cu, "cu_seqlens_k": cu,
            "max_seqlen_q": used, "max_seqlen_k": used,
            "valid_kv_length": used,
            "npu_attn_varlen": True,   # = not use_ring (use_ring=False)
            # 注意：extra 无 num_requests 键 → _should_use_v9 默认 1
        },
    )


def phase_decision(args):
    print("=" * 72)
    print("PHASE 1  decision routing (impl=%s): forward_npu 走 v9/qfa 还是 BF16 父类?" % args.impl)
    print("=" * 72)
    import hif8_dev.hif8_v9_attn as M

    M._FALLBACK_LOGGED.clear()
    impl = M.Hif8V9AttentionImpl(
        num_heads=args.global_heads, head_size=args.head,
        softmax_scale=0.08838834764831845, causal=False,
        num_kv_heads=args.global_heads,   # MHA: kv==q 头数
    )
    meta = build_realistic_metadata(args.used, args.total)

    # (a) 结构守卫
    should = impl._should_use_v9(meta)
    print("  _should_use_v9(realistic_metadata) -> %s" % should)

    # (b) 实际路由：patch 掉 v9_adapter / qfa 记录调用；若都未调用 => 走了 BF16 父类
    calls = {"v9": 0, "qfa": 0}
    qkv_shape = (1, args.total, args.nheads, args.head)

    def rec_v9(self, *a, **kw):
        calls["v9"] += 1
        qv = a[0] if a else kw.get("query")
        return torch.zeros_like(qv)

    def rec_qfa(q, k, v):
        calls["qfa"] += 1
        return torch.zeros_like(q)

    impl.v9_adapter.forward = rec_v9
    impl._quant_fa_fallback = rec_qfa

    q = torch.randn(*qkv_shape)
    k = torch.randn(*qkv_shape)
    v = torch.randn(*qkv_shape)
    # 注意：若路由走到 BF16 父类，父类会调 torch_npu.npu_fusion_attention ——
    # CPU tensor 上必然抛 NotImplementedError。捕获它 = 确凿的 BF16 路径证据。
    crash = None
    out = None
    try:
        out = impl.forward_npu(q, k, v, meta)
    except Exception as e:
        crash = e

    print("  实际调用 -> v9=%d  qfa=%d   (任一>0 = 走 hiF8 路径)" % (calls["v9"], calls["qfa"]))
    print("  记录的 fallback -> %s" % (sorted(M._FALLBACK_LOGGED) or "无"))
    if out is not None:
        print("  输出 shape=%s (输入 %s)" % (tuple(out.shape), qkv_shape))
    if crash is not None:
        print("  forward_npu 抛异常: %s: %s" % (type(crash).__name__, str(crash).splitlines()[0][:120]))

    took_hif8 = (calls["v9"] + calls["qfa"]) > 0
    # 严格判定：hiF8 被调用 且 无任何 fallback 日志
    ok = took_hif8 and not M._FALLBACK_LOGGED
    print("\n  PHASE 1 RESULT: %s" % ("PASS" if ok else "FAIL"))
    if not ok:
        if M._FALLBACK_LOGGED:
            print("  >> 触发守卫: %s" % sorted(M._FALLBACK_LOGGED))
        else:
            print("  >> 未调用 v9/qfa，走了 BF16 父类（无日志的静默回退）")
    return 0 if ok else 1


def phase_npu(args):
    print("=" * 72)
    print("PHASE 2  NPU real execution (impl=%s): 真跑 forward，看是否走 hiF8 kernel" % args.impl)
    print("=" * 72)
    import io, contextlib
    import hif8_dev.hif8_v9_attn as M

    dev = "npu:0"
    M._FALLBACK_LOGGED.clear()
    impl = M.Hif8V9AttentionImpl(
        num_heads=args.global_heads, head_size=args.head,
        softmax_scale=0.08838834764831845, causal=False,
        num_kv_heads=args.global_heads,
    )
    meta = build_realistic_metadata(args.used, args.total, device=dev)
    q = torch.randn(1, args.total, args.nheads, args.head, device=dev)
    k = torch.randn(1, args.total, args.nheads, args.head, device=dev)
    v = torch.randn(1, args.total, args.nheads, args.head, device=dev)

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        out = impl.forward_npu(q, k, v, meta)
    torch.npu.synchronize()
    log = buf.getvalue()

    has_usedq = ("used_q=" in log)
    has_fallback = ("[HIF8_V9] fallback" in log)
    print("  NPU 执行: out=%s dtype=%s" % (tuple(out.shape), out.dtype))
    print("  日志含 'used_q=' (守卫通过, 进 v9/qfa) -> %s" % has_usedq)
    print("  日志含 '[HIF8_V9] fallback' -> %s" % has_fallback)
    for line in log.splitlines():
        if "hif8" in line.lower() or "fallback" in line.lower():
            print("    | %s" % line.strip()[:200])

    ok = has_usedq and not has_fallback
    print("\n  PHASE 2 RESULT: %s" % ("PASS" if ok else "FAIL"))
    if not ok:
        if has_fallback:
            print("  >> 触发: %s" % sorted(M._FALLBACK_LOGGED))
        else:
            print("  >> 未达 v9/qfa（守卫回退或 kernel 失败回退）")
    return 0 if ok else 1


def main():
    args = parse_args()
    os.environ.setdefault("HIF8_V9_MOCK", "0")
    os.environ["HIF8_ATTN_IMPL"] = args.impl
    os.environ.setdefault("HIF8_DEBUG_SHAPES", "1")
    rc = 0
    if args.phase in ("decision", "both"):
        rc = phase_decision(args)
    if args.phase in ("npu", "both"):
        rc |= phase_npu(args)
    print("\nOVERALL: %s" % ("PASS" if rc == 0 else "FAIL"))
    sys.exit(rc)


if __name__ == "__main__":
    main()
