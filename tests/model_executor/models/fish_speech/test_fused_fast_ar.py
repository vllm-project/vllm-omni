# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fused Fish Speech Fast AR: math, best code, KV cache, sampling, batching, CUDA graph, switch.

Needs the real checkpoint: set FISH_MODEL_DIR to the folder with config.json and the safetensors files.
``test_switch_off_matches_original_codes`` also needs FISH_BASELINE_CODES, an npz of codes saved from the unchanged package.
"Old" is always the original code: ``forward_one`` with its KV cache for logits, ``forward`` for codes.
"""

from __future__ import annotations

import json
import os
import tempfile

import pytest
import torch

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.fish_speech.fast_ar_loader import (
    build_fast_ar,
    fused_logits,
    make_inputs,
    original_logits,
)

MODEL_DIR = os.environ.get("FISH_MODEL_DIR", "")
BASELINE_CODES = os.environ.get("FISH_BASELINE_CODES", "")

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="requires CUDA"),
    pytest.mark.skipif(not MODEL_DIR, reason="set FISH_MODEL_DIR to the fishaudio/s2-pro folder"),
]

DEV = "cuda"
V = 1024
G = 10
SAMPLING = dict(temperature=0.8, top_k=30, top_p=0.9)


def _mean_err(a: torch.Tensor, ref: torch.Tensor) -> float:
    return float((a.float() - ref.float()).abs().mean())


@pytest.fixture(scope="module")
def models():
    """The original Fast AR in BF16 and FP32, the fused one, and the first semantic token id."""
    from vllm_omni.model_executor.models.fish_speech.fused_fast_ar import FusedFastAR

    fa, sem_begin = build_fast_ar(MODEL_DIR)
    fa32 = build_fast_ar(MODEL_DIR)[0].float()
    fused = FusedFastAR(fa, max_batch=64)
    fused.warmup((1, 2, 15, 16, 63, 64))
    return fa, fa32, fused, sem_begin


@pytest.mark.parametrize("batch", [1, 4, 15, 16, 64])
def test_math_error_vs_fp32(models, batch):
    fa, fa32, fused, _ = models
    runs = -(-256 // batch)
    err_old = torch.zeros(G - 1, device=DEV)
    err_new = torch.zeros(G - 1, device=DEV)
    for r in range(runs):
        hid, sem, forced = make_inputs(batch, seed=1000 * batch + r)
        ref = original_logits(fa32, hid, sem, forced)[0]
        err_old += (original_logits(fa, hid, sem, forced)[0].float() - ref).abs().mean((1, 2)) / runs
        err_new += (fused_logits(fused, hid, sem, forced).float() - ref).abs().mean((1, 2)) / runs
    assert bool((err_new <= 1.2 * err_old).all()), f"new/old per step: {(err_new / err_old).tolist()}"


def test_best_code_agreement(models):
    fa, fa32, fused, _ = models
    old, new = [], []
    for seed in range(16):
        hid, sem, forced = make_inputs(64, seed=7000 + seed)
        top32 = original_logits(fa32, hid, sem, forced)[0].argmax(-1)
        top_old = original_logits(fa, hid, sem, forced)[0].argmax(-1)
        top_new = fused_logits(fused, hid, sem, forced).argmax(-1)
        old.append(top_old == top32)
        new.append(top_new == top32)
    old_rate, new_rate = (float(torch.stack(x).float().mean()) for x in (old, new))
    assert new_rate >= old_rate - 0.01


def test_kv_cache_is_as_close_to_fp32_as_the_original(models):
    fa, fa32, fused, _ = models
    hid, sem, forced = make_inputs(64, seed=11)
    fused_logits(fused, hid, sem, forced)
    old = original_logits(fa, hid, sem, forced)[1:]
    ref = original_logits(fa32, hid, sem, forced)[1:]
    rows, ok = [], True
    for name, o, n, r in zip(("k", "v"), old, (fused.k_cache, fused.v_cache), ref):
        for li in range(fused.n_layers):
            a, b, c = o[li, :, :, :G], n[li, :, :, :G], r[li, :, :, :G]
            err_old, err_new = _mean_err(a, c), _mean_err(b, c)
            rows.append((name, li, err_old, err_new))
            ok &= err_new <= 1.2 * err_old
    assert ok, rows


def _exact_probs(logits: torch.Tensor, top_k: int, top_p: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Probabilities and allowed codes, in FP64."""
    s = (logits.float() * (1.0 / 0.8)).to(torch.bfloat16).double()
    keep = torch.ones_like(s, dtype=torch.bool)
    if top_k > 0:
        keep = s >= s.topk(top_k, dim=-1).values[:, -1:]
    p = torch.softmax(s.masked_fill(~keep, float("-inf")), -1)
    if top_p < 1.0:
        above = (p.unsqueeze(1) * (p.unsqueeze(1) > p.unsqueeze(2))).sum(-1)
        keep = keep & (above < top_p)
        p = torch.softmax(s.masked_fill(~keep, float("-inf")), -1)
    return p, keep


@pytest.mark.parametrize("top_k,top_p", [(30, 0.9), (0, 0.9), (30, 1.0), (0, 1.0)])
def test_sampling_distribution(models, top_k, top_p):
    from vllm_omni.model_executor.models.fish_speech.fused_fast_ar import _fish_sample_kernel

    fused = models[2]
    hid, sem, _ = make_inputs(3, seed=3)
    gen = torch.Generator(device=DEV)
    gen.manual_seed(1234)
    rows = fused_logits(fused, hid, sem, fused.run(hid, sem, generator=gen, **SAMPLING)).flatten(0, 1)
    R = rows.shape[0]
    probs, keep = _exact_probs(rows, top_k, top_p)

    per_launch, launches = 2000, 100
    n = per_launch * launches
    lgs = rows.repeat(per_launch, 1)
    which = torch.arange(lgs.shape[0], device=DEV) % R
    codes = torch.empty(lgs.shape[0], G, device=DEV, dtype=torch.long)
    counts = torch.zeros(R * V, device=DEV, dtype=torch.long)
    for _ in range(launches):
        u = torch.rand(lgs.shape[0], V, device=DEV, dtype=torch.float32, generator=gen)
        _fish_sample_kernel[(lgs.shape[0],)](
            lgs, u, u.stride(0), codes, 1, G, fused.embed, fused._dummy, 1.0 / 0.8, top_p,
            V=V, TOPK=top_k, TOPP_ON=top_p < 1.0, HID=fused.hidden, HBLK=fused.hid_blk,
            HAS_NEXT=False, num_warps=4,
        )  # fmt: skip
        counts += torch.bincount(which * V + codes[:, 1], minlength=R * V)
    counts = counts.view(R, V).double()
    outside = int(counts[~keep].sum())
    gap = (counts / n - probs).abs()
    excess = float((gap - (5 * torch.sqrt(probs * (1 - probs) / n) + 2e-4)).max())
    assert int(counts.sum()) == n * R
    assert outside == 0
    assert excess <= 0


def test_one_user_same_in_batch(models):
    _, fa32, fused, _ = models
    hid, sem, forced = make_inputs(64, seed=21)
    in_batch = fused_logits(fused, hid, sem, forced)
    ref = original_logits(fa32, hid, sem, forced)[0]
    alone = torch.cat([fused_logits(fused, hid[i : i + 1], sem[i : i + 1], forced[i : i + 1]) for i in range(64)], 1)
    diff = (alone.float() - in_batch.float()).abs().mean((1, 2))
    budget = (alone.float() - ref).abs().mean((1, 2))
    assert bool((diff <= budget).all())


@torch.inference_mode()
def test_cuda_graph_replay(models):
    fused = models[2]
    hid, sem, forced = make_inputs(8, seed=31)
    g_logits, g_codes = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
    with torch.cuda.graph(g_logits):
        out = fused_logits(fused, hid, sem, forced)
    with torch.cuda.graph(g_codes):
        codes = fused.run(hid, sem, generator=None, **SAMPLING)
    g_logits.replay()
    first = out.clone()
    for dst, src in zip((hid, sem, forced), make_inputs(8, seed=32)):
        dst.copy_(src)
    g_logits.replay()
    replayed = out.clone()
    eager = fused_logits(fused, hid, sem, forced)
    seen = []
    for _ in range(3):
        g_codes.replay()
        seen.append(codes.clone())
    replay_diff = float((replayed.float() - eager.float()).abs().max())
    inputs_diff = float((first.float() - replayed.float()).abs().max())
    changed = [int((seen[0] != s).sum()) for s in seen[1:]]
    assert replay_diff <= 1e-3
    assert inputs_diff > 1e-2
    assert all(c > 0 for c in changed)
    assert all(torch.equal(s[:, 0], sem) and int(s.min()) >= 0 and int(s[:, 1:].max()) < V for s in seen)


@pytest.mark.skipif(not BASELINE_CODES, reason="set FISH_BASELINE_CODES to the baseline npz")
def test_switch_off_matches_original_codes(models):
    import numpy as np

    fa, _, _, sem_begin = models
    fa.process_weights_after_loading()
    assert fa._fused is None
    base = np.load(BASELINE_CODES)
    same = []
    for seed in range(4):
        hid, sem, _ = make_inputs(4, seed=100 + seed)
        codes = fa(hid, sem + sem_begin, do_sample=True, seed=seed, **SAMPLING)
        same.append(bool(np.array_equal(codes.cpu().numpy(), base[f"seed{seed}"])))
    assert all(same)


def test_switch_on(models):
    """The real entry points: build, random state, seeds, and falling back to the original code."""
    fa, _, _, sem_begin = models
    hid, sem, _ = make_inputs(4, seed=51)
    tok = sem + sem_begin
    greedy = fa(hid, tok, do_sample=False)
    state = torch.cuda.get_rng_state()
    fa._fused_requested = True
    fa._vllm_config.scheduler_config.max_num_seqs = 4
    try:
        fa.process_weights_after_loading()
        assert fa._fused is not None
        assert torch.equal(state, torch.cuda.get_rng_state())
        a, b, c = (fa(hid, tok, seed=s, **SAMPLING) for s in (1, 1, 2))
        assert torch.equal(a, b) and not torch.equal(a, c)
        assert torch.equal(fa(hid, tok, do_sample=False), greedy)
        assert not fa._fused_skip_logged - {"sampling off or temperature 0"}
        hid5, sem5, _ = make_inputs(5, seed=52)
        assert fa(hid5, sem5 + sem_begin, **SAMPLING).shape == (5, G)
        assert "batch larger than the fused cache" in fa._fused_skip_logged
    finally:
        fa._fused, fa._fused_requested = None, False


def test_kernel_count(models):
    from torch.profiler import ProfilerActivity, profile

    fused = models[2]
    hid, sem, _ = make_inputs(64, seed=104)
    for _ in range(3):
        fused.run(hid, sem, generator=None, **SAMPLING)
    torch.accelerator.synchronize()
    with profile(activities=[ProfilerActivity.CUDA]) as prof:
        fused.run(hid, sem, generator=None, **SAMPLING)
        torch.accelerator.synchronize()
    path = os.path.join(tempfile.mkdtemp(), "trace.json")
    prof.export_chrome_trace(path)
    with open(path) as f:
        kernels = sum(e.get("cat") == "kernel" for e in json.load(f)["traceEvents"])
    assert 0 < kernels < 2304 / 4
