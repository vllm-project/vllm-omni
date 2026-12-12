"""Correctness + performance tests for NPU LiDAR 2-D neighborhood attention.

Compares two pure-torch NPU implementations on identical inputs:

* ``vllm_gather`` -- vllm-omni's ``neighborhood_attention_2d`` NPU branch:
  for every (kh, kw) offset it gathers the key/value plane with clamped
  window indices (``index_select``) and runs an online softmax. Boundary
  semantics match the CUDA BlockMask (windows clamp inside each axis).
* ``fw_shift`` -- the cosmos-framework ``natten`` shim: a fixed (kh, kw)
  shift of the key/value planes (``F.pad`` + slice) with out-of-bounds keys
  excluded from the softmax.

``vllm_gather`` matches FlexAttention everywhere; ``fw_shift`` matches it in
the interior and differs only on the boundary rings (by design).

Measured on 910_9362 (B=20 sweeps, L0..L3): the two are within 0.2% of each
other in total, while ``fw_shift`` peaks ~30% higher in HBM, so the shipped
``vllm_gather`` path is kept. A third candidate (per-query chunk + one
225-neighbour matmul) is numerically exact but 20-70x slower on NPU because
int64 advanced indexing falls off the fast path; it stays behind
``NA2D_BENCH_CHUNK=1`` for reference only.

Standalone:

    ASCEND_RT_VISIBLE_DEVICES=2 python tests/diffusion/models/cosmos3/test_lidar_na2d_npu.py

pytest:

    ASCEND_RT_VISIBLE_DEVICES=2 python -m pytest tests/diffusion/models/cosmos3/test_lidar_na2d_npu.py -s
"""

from __future__ import annotations

import os
import time

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.models.cosmos3.lidar_vae import neighborhood_attention_2d as vllm_na2d


def _npu_available() -> bool:
    try:
        import torch_npu  # noqa: F401
    except ImportError:
        return False
    return torch.npu.is_available()


# ---------------------------------------------------------------------------
# cosmos-framework natten shim, copied verbatim (pure torch)
# ---------------------------------------------------------------------------


def _pair(value):
    return tuple(value) if isinstance(value, (tuple, list)) else (value, value)


def _shift2d(x: torch.Tensor, sh: int, sw: int, h: int, w: int) -> torch.Tensor:
    x = F.pad(x, (max(-sw, 0), max(sw, 0), max(-sh, 0), max(sh, 0)))
    h0, w0 = max(sh, 0), max(sw, 0)
    return x[..., h0 : h0 + h, w0 : w0 + w]


def _valid2d(sh: int, sw: int, h: int, w: int, dtype, device) -> torch.Tensor:
    src_h = torch.arange(h, device=device).view(h, 1) + sh
    src_w = torch.arange(w, device=device).view(1, w) + sw
    valid = (src_h >= 0) & (src_h < h) & (src_w >= 0) & (src_w < w)
    return valid.to(dtype).reshape(1, h, w, 1)


def fw_shift_na2d(query, key, value, kernel_size, dilation=1, scale=1.0):
    """Framework shim: fixed offsets + out-of-bounds key exclusion."""
    kh, kw = _pair(kernel_size)
    dh, dw = _pair(dilation)
    b, h, w, n, d = query.shape
    neg = torch.finfo(query.dtype).min
    q = query.permute(0, 3, 1, 2, 4).reshape(b * n, h, w, d)
    k = key.permute(0, 3, 4, 1, 2).reshape(b * n, d, h, w)
    v = value.permute(0, 3, 4, 1, 2).reshape(b * n, d, h, w)
    acc = torch.zeros(b * n, h, w, d, dtype=query.dtype, device=query.device)
    denom = torch.zeros(b * n, h, w, 1, dtype=query.dtype, device=query.device)
    m = torch.full((b * n, h, w, 1), neg, dtype=query.dtype, device=query.device)
    for i in range(kh):
        for j in range(kw):
            sh = (i - kh // 2) * dh
            sw = (j - kw // 2) * dw
            k_s = _shift2d(k, sh, sw, h, w).permute(0, 2, 3, 1)
            v_s = _shift2d(v, sh, sw, h, w).permute(0, 2, 3, 1)
            valid = _valid2d(sh, sw, h, w, query.dtype, query.device)
            scores = ((q * k_s).sum(-1) * scale).unsqueeze(-1)
            scores = scores.masked_fill(valid == 0, neg)
            m_new = torch.maximum(m, scores)
            alpha = (m - m_new).exp()
            p = (scores - m_new).exp() * valid
            denom = denom * alpha + p
            acc = acc * alpha + p * v_s
            m = m_new
    out = acc / denom.clamp_min(torch.finfo(query.dtype).tiny)
    return out.reshape(b, n, h, w, d).permute(0, 2, 3, 1, 4)


# ---------------------------------------------------------------------------
# Candidate: per-query chunk + one 225-neighbour matmul (exact, same clamp)
# ---------------------------------------------------------------------------


def _axis_start(q, length: int, kernel: int, dilation: int):
    group_length = (length - 1 - (q % dilation)) // dilation + 1
    return torch.minimum((q // dilation - kernel // 2).clamp(min=0), group_length - kernel)


def chunk_na2d(query, key, value, kernel_size, dilation=1, scale=1.0, chunk=256):
    kh, kw = _pair(kernel_size)
    dh, dw = _pair(dilation)
    b, h, w, n, d = query.shape
    hw = h * w
    dev = query.device
    qf = query.permute(0, 3, 1, 2, 4).reshape(b, n, hw, d)
    kf = key.permute(0, 3, 1, 2, 4).reshape(b, n, hw, d)
    vf = value.permute(0, 3, 1, 2, 4).reshape(b, n, hw, d)
    qh = torch.arange(hw, device=dev) // w
    qw = torch.arange(hw, device=dev) % w
    sh = _axis_start(qh, h, kh, dh)
    sw = _axis_start(qw, w, kw, dw)
    i = torch.arange(kh, device=dev)
    j = torch.arange(kw, device=dev)
    ph = (sh[:, None] + i[None, :]) * dh + (qh % dh)[:, None]
    pw = (sw[:, None] + j[None, :]) * dw + (qw % dw)[:, None]
    index = (ph[:, :, None] * w + pw[:, None, :]).reshape(hw, kh * kw)
    out = torch.empty_like(qf)
    for start in range(0, hw, chunk):
        stop = min(start + chunk, hw)
        idx = index[start:stop]
        kg = kf[:, :, idx]                       # [B,N,Q,K,D]
        vg = vf[:, :, idx]
        scores = torch.matmul(kg, qf[:, :, start:stop].unsqueeze(-1)).squeeze(-1) * scale
        probs = torch.softmax(scores, dim=-1)
        out[:, :, start:stop] = torch.matmul(probs.unsqueeze(-2), vg).squeeze(-2)
    return out.reshape(b, n, h, w, d).permute(0, 2, 3, 1, 4)


# ---------------------------------------------------------------------------
# Correctness
# ---------------------------------------------------------------------------

CPU_SHAPES = [
    ((1, 10, 12, 2, 8), (5, 5), (1, 1)),
    ((2, 12, 60, 2, 8), (5, 45), (1, 1)),
    ((1, 16, 40, 4, 8), (3, 7), (2, 1)),
]


def _make(shape, seed=0):
    g = torch.Generator().manual_seed(seed)
    return [torch.randn(shape, generator=g, dtype=torch.float32) for _ in range(3)]


def _check_gather_vs_flex():
    old = os.environ.get("COSMOS3_LIDAR_ROW_FA")
    os.environ["COSMOS3_LIDAR_ROW_FA"] = "0"
    rows = []
    try:
        for shape, kernel, dilation in CPU_SHAPES:
            q, k, v = _make(shape)
            ref = vllm_na2d(q, k, v, kernel_size=kernel, dilation=dilation, scale=0.7)
            out = vllm_na2d(q.npu(), k.npu(), v.npu(), kernel_size=kernel, dilation=dilation, scale=0.7).cpu()
            rows.append((shape, kernel, (out - ref).abs().max().item()))
    finally:
        if old is None:
            os.environ.pop("COSMOS3_LIDAR_ROW_FA", None)
        else:
            os.environ["COSMOS3_LIDAR_ROW_FA"] = old
    return rows


PADDED_CASES = [
    ((2, 8, 68, 2, 32), (5, 45), 22),
    ((2, 10, 30, 2, 16), (5, 5), 2),
]


def _check_row_fa_vs_flex():
    """Row-FA uses a circular band, which is exact on the caller's padded grid."""
    old = os.environ.get("COSMOS3_LIDAR_ROW_FA")
    os.environ["COSMOS3_LIDAR_ROW_FA"] = "1"
    rows = []
    try:
        for shape, kernel, band in PADDED_CASES:
            q, k, v = _make(shape, seed=7)
            ref = vllm_na2d(q, k, v, kernel_size=kernel, dilation=(1, 1), scale=0.7)
            out = vllm_na2d(q.npu(), k.npu(), v.npu(), kernel_size=kernel, dilation=(1, 1), scale=0.7).cpu()
            crop = (slice(None), slice(None), slice(band, shape[2] - band))
            rows.append((shape, kernel, (out[crop] - ref[crop]).abs().max().item()))
    finally:
        if old is None:
            os.environ.pop("COSMOS3_LIDAR_ROW_FA", None)
        else:
            os.environ["COSMOS3_LIDAR_ROW_FA"] = old
    return rows


def _check_chunk_vs_flex():
    rows = []
    for shape, kernel, dilation in CPU_SHAPES:
        q, k, v = _make(shape, seed=3)
        ref = vllm_na2d(q, k, v, kernel_size=kernel, dilation=dilation, scale=0.7)
        out = chunk_na2d(q.npu(), k.npu(), v.npu(), kernel, dilation=dilation, scale=0.7).cpu()
        rows.append((shape, kernel, (out - ref).abs().max().item()))
    return rows


def _check_shift_interior():
    """fw_shift matches flex away from the boundary rings."""
    rows = []
    for shape, kernel, dilation in CPU_SHAPES:
        q, k, v = _make(shape, seed=1)
        ref = vllm_na2d(q, k, v, kernel_size=kernel, dilation=dilation, scale=0.7)
        out = fw_shift_na2d(q.npu(), k.npu(), v.npu(), kernel, dilation=dilation, scale=0.7).cpu()
        margin_h = (kernel[0] // 2) * dilation[0]
        margin_w = (kernel[1] // 2) * dilation[1]
        crop = (slice(None), slice(margin_h, shape[1] - margin_h), slice(margin_w, shape[2] - margin_w))
        rows.append((shape, kernel, (out[crop] - ref[crop]).abs().max().item()))
    return rows


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_npu_gather_matches_cpu_flex():
    for shape, kernel, err in _check_gather_vs_flex():
        assert err < 5e-5, f"{shape} {kernel}: max|d|={err:.3e}"


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_row_fa_matches_flex_on_padded_grid():
    for shape, kernel, err in _check_row_fa_vs_flex():
        assert err < 1e-4, f"{shape} {kernel}: max|d|={err:.3e}"


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_npu_chunk_matches_cpu_flex():
    for shape, kernel, err in _check_chunk_vs_flex():
        assert err < 5e-5, f"{shape} {kernel}: max|d|={err:.3e}"


@pytest.mark.skipif(not _npu_available(), reason="requires Ascend NPU")
def test_shift_matches_flex_in_interior():
    for shape, kernel, err in _check_shift_interior():
        assert err < 5e-5, f"{shape} {kernel}: interior max|d|={err:.3e}"


# ---------------------------------------------------------------------------
# Performance at the real LiDAR VAE grids
# ---------------------------------------------------------------------------

# (name, batch, H, W_padded, heads, head_dim, iters)
LEVELS = [
    ("L0", 20, 64, 948, 4, 32, 3),
    ("L1", 20, 32, 496, 4, 64, 3),
    ("L2", 20, 16, 270, 8, 64, 3),
    ("L3", 20, 8, 157, 8, 128, 5),
]
KERNEL = (5, 45)


def _bench(fn, args, warmup=2, iters=5):
    for _ in range(warmup):
        fn(*args)
    torch.npu.synchronize()
    times = []
    for _ in range(iters):
        torch.npu.synchronize()
        t0 = time.perf_counter()
        fn(*args)
        torch.npu.synchronize()
        times.append((time.perf_counter() - t0) * 1e3)
    times.sort()
    return times[len(times) // 2]


def _bench_memory(fn, args):
    torch.npu.empty_cache()
    torch.npu.reset_peak_memory_stats()
    fn(*args)
    torch.npu.synchronize()
    return torch.npu.max_memory_allocated() / 2**20


def run_benchmark():
    rows = []
    print(f"\n{'level':<5}{'shape (B,H,W,N,D)':<28}{'impl':<13}{'median ms':>10}{'peak MB':>10}")
    for name, b, h, w, n, d, iters in LEVELS:
        shape = (b, h, w, n, d)
        q, k, v = _make(shape, seed=2)
        args = (q.npu(), k.npu(), v.npu())
        impls = {
            "vllm_gather": ("0", lambda *t: vllm_na2d(*t, kernel_size=KERNEL, dilation=(1, 1), scale=0.7)),
            "row_fa": ("1", lambda *t: vllm_na2d(*t, kernel_size=KERNEL, dilation=(1, 1), scale=0.7)),
            "fw_shift": (None, lambda *t: fw_shift_na2d(*t, KERNEL, dilation=(1, 1), scale=0.7)),
        }
        if os.environ.get("NA2D_BENCH_CHUNK"):
            impls["chunk256"] = (None, lambda *t: chunk_na2d(*t, KERNEL, dilation=(1, 1), scale=0.7, chunk=256))
        for label, (env, call) in impls.items():
            old = os.environ.get("COSMOS3_LIDAR_ROW_FA")
            if env is not None:
                os.environ["COSMOS3_LIDAR_ROW_FA"] = env
            try:
                ms = _bench(call, args, iters=iters)
                mb = _bench_memory(call, args)
            finally:
                if env is not None:
                    if old is None:
                        os.environ.pop("COSMOS3_LIDAR_ROW_FA", None)
                    else:
                        os.environ["COSMOS3_LIDAR_ROW_FA"] = old
            rows.append((name, shape, label, ms, mb))
            print(f"{name:<5}{str(shape):<28}{label:<13}{ms:>10.2f}{mb:>10.0f}")
        del args, q, k, v
        torch.npu.empty_cache()

    # summary: modeled encoder pass (one call per level) for each implementation
    print("\nmodeled one spatial pass over L0..L3 (ms):")
    labels = []
    for row in rows:
        if row[2] not in labels:
            labels.append(row[2])
    for label in labels:
        total = sum(r[3] for r in rows if r[2] == label)
        print(f"  {label:<13}{total:>10.2f}")

    if os.environ.get("NA2D_BENCH_CHUNK"):
        name, b, h, w, n, d, _ = LEVELS[0]
        q, k, v = _make((b, h, w, n, d), seed=4)
        args = (q.npu(), k.npu(), v.npu())
        print("\nL0 chunk-size sweep (ms):")
        for size in (64, 128, 256):
            ms = _bench(
                lambda *t, size=size: chunk_na2d(*t, KERNEL, dilation=(1, 1), scale=0.7, chunk=size),
                args,
                warmup=1,
                iters=1,
            )
            print(f"  chunk={size:<6}{ms:>10.2f}")
    return rows


def main():
    if not _npu_available():
        print("NPU not available")
        return
    print("=== correctness: NPU gather vs CPU FlexAttention ===")
    for shape, kernel, err in _check_gather_vs_flex():
        print(f"  shape={shape} kernel={kernel} max|d|={err:.3e}")
    print("=== correctness: row-FA vs CPU FlexAttention (padded grid, cropped W) ===")
    for shape, kernel, err in _check_row_fa_vs_flex():
        print(f"  shape={shape} kernel={kernel} max|d|={err:.3e}")
    print("=== correctness: chunked NPU vs CPU FlexAttention ===")
    for shape, kernel, err in _check_chunk_vs_flex():
        print(f"  shape={shape} kernel={kernel} max|d|={err:.3e}")
    print("=== correctness: framework shift vs CPU FlexAttention (interior) ===")
    for shape, kernel, err in _check_shift_interior():
        print(f"  shape={shape} kernel={kernel} interior max|d|={err:.3e}")
    run_benchmark()


if __name__ == "__main__":
    main()
