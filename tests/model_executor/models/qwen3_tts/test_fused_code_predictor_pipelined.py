# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - kernel-style shape names
"""Non-PDL pipelined CUDA Triton chain for the fused residual-codebook predictor."""

from types import SimpleNamespace

import pytest
import torch
from vllm.triton_utils import triton

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.qwen3_tts import fused_code_predictor as fcp

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None or torch.cuda.get_device_capability()[0] < 8,
        reason="requires CUDA sm80+ for BF16 Triton pipelined chain",
    ),
]

HID, HEADS, KV_HEADS, HEAD_DIM, INTER, VOCAB, GROUPS = 1024, 16, 8, 128, 3072, 2048, 16


def build_predictor(dev: str):
    torch.manual_seed(0)
    bf = torch.bfloat16

    def lin(n, k, scale=0.03):
        return SimpleNamespace(weight=torch.randn(n, k, device=dev, dtype=bf) * scale, bias=None)

    def norm(n):
        return SimpleNamespace(weight=(1 + 0.1 * torch.randn(n, device=dev)).to(bf), variance_epsilon=1e-6)

    layers = []
    for _ in range(5):
        attn = SimpleNamespace(
            qkv_proj=lin((HEADS + 2 * KV_HEADS) * HEAD_DIM, HID), q_norm=norm(HEAD_DIM), k_norm=norm(HEAD_DIM),
            o_proj=lin(HID, HEADS * HEAD_DIM), num_heads=HEADS, num_kv_heads=KV_HEADS, head_dim=HEAD_DIM,
            scaling=HEAD_DIM**-0.5, max_seq=GROUPS + 1,
        )  # fmt: skip
        layers.append(
            SimpleNamespace(
                self_attn=attn,
                input_layernorm=norm(HID),
                post_attention_layernorm=norm(HID),
                mlp=SimpleNamespace(gate_up_proj=lin(2 * INTER, HID), down_proj=lin(HID, INTER)),
            )
        )
    inv = 1.0 / (1e6 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    ang = torch.outer(torch.arange(GROUPS + 1, dtype=torch.float32), inv)
    ang = torch.cat((ang, ang), -1)
    model = SimpleNamespace(
        layers=layers, norm=norm(HID), codec_embedding=[lin(VOCAB, 2048, 1.0) for _ in range(GROUPS - 1)],
        rotary_emb=SimpleNamespace(cos_cached=ang.cos().to(dev), sin_cached=ang.sin().to(dev)),
    )  # fmt: skip
    model.parameters = lambda: iter([model.norm.weight])
    proj = torch.nn.Linear(2048, HID, device=dev, dtype=bf)
    return SimpleNamespace(
        model=model, config=SimpleNamespace(num_code_groups=GROUPS, vocab_size=VOCAB, hidden_size=HID),
        small_to_mtp_projection=proj, lm_head=[lin(VOCAB, HID, 0.1) for _ in range(GROUPS - 1)],
    )  # fmt: skip


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("rows", [2, 16, 32])
@torch.inference_mode()
def test_pipelined_kernels_match_reference(rows: int):
    torch.manual_seed(0)
    dev, bf = "cuda", torch.bfloat16
    eps = 1e-6
    bm = 16 if rows <= 16 else 32
    mt = triton.cdiv(rows, bm)
    nt_tiles = HID // 32

    x = torch.randn(rows, HID, device=dev, dtype=bf)
    att = torch.randn(rows, 2048, device=dev, dtype=bf)
    w_o = torch.randn(HID, 2048, device=dev, dtype=bf) * 0.02
    ws = torch.empty(3 * rows * HID, device=dev, dtype=torch.float32)
    cnt = torch.zeros(nt_tiles * mt, device=dev, dtype=torch.int32)
    ss = torch.zeros(nt_tiles, rows, device=dev, dtype=torch.float32)
    x_new = x.clone()
    fcp.pipelined_splitk_add_kernel[(nt_tiles, 2, mt)](
        att, w_o, ws, cnt, x_new, ss, rows,
        K=2048, N=HID, RMAX=rows, BM=bm, BN=32, BK=128, SK=2, STAGES=3, WRITE_SS=True, num_warps=4,
    )  # fmt: skip
    assert int(cnt.abs().sum()) == 0
    ref = (x.float() + att.float() @ w_o.float().t()).to(bf)
    torch.testing.assert_close(x_new.float(), ref.float(), atol=2e-2, rtol=1e-2)
    torch.testing.assert_close(ss.sum(0), x_new.float().square().sum(1), atol=1e-3, rtol=1e-4)

    w_qkv = torch.randn(4096, HID, device=dev, dtype=bf) * 0.02
    qkv = torch.empty(rows, 4096, device=dev, dtype=bf)
    fcp.pipelined_rms_linear_kernel[(4096 // 64, mt)](
        x_new, 1, 0, w_qkv, ss, qkv, rows, eps,
        K=HID, N=4096, RMAX=rows, NT_IN=nt_tiles, BM=bm, BN=64, BK=128, STAGES=3, num_warps=4,
    )  # fmt: skip
    r = torch.rsqrt(x_new.float().square().mean(1, keepdim=True) + eps)
    torch.testing.assert_close(qkv.float(), (x_new.float() @ w_qkv.float().t()) * r, atol=2e-2, rtol=2e-2)

    w_g = torch.randn(INTER, HID, device=dev, dtype=bf) * 0.02
    w_u = torch.randn(INTER, HID, device=dev, dtype=bf) * 0.02
    w_gu = torch.stack((w_g.view(-1, 32, HID), w_u.view(-1, 32, HID)), 1).reshape(-1, HID).contiguous()
    act = torch.empty(rows, INTER, device=dev, dtype=bf)
    fcp.pipelined_gu_silu_rms_kernel[(INTER // 32, mt)](
        x_new, w_gu, ss, act, rows, eps,
        K=HID, INTER=INTER, RMAX=rows, NT_IN=nt_tiles, BM=bm, BN=64, BK=128, STAGES=3, num_warps=4,
    )  # fmt: skip
    g = ((x_new.float() @ w_g.float().t()) * r).to(bf).float()
    u = ((x_new.float() @ w_u.float().t()) * r).to(bf).float()
    torch.testing.assert_close(act.float(), torch.nn.functional.silu(g).to(bf).float() * u, atol=2e-2, rtol=2e-2)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_pipelined_predictor_matches_fallback_and_replays_in_graphs(monkeypatch):
    dev = "cuda"
    pred = build_predictor(dev)
    monkeypatch.setattr(fcp, "_pdl_supported", lambda _dev: False)
    pipelined = fcp.FusedCodePredictor(pred, 24)
    assert pipelined._pipelined_chain_enabled
    assert pipelined._splitk_enabled

    ref = fcp.FusedCodePredictor(pred, 24)
    ref._pipelined_chain_enabled = False
    ref._splitk_enabled = False

    total_rows = 0
    all_cb_exact_rows = 0
    total_codes = 0
    matched_codes = 0
    for B in (1, 2, 8, 16, 20):
        gen = torch.Generator(device=dev).manual_seed(B)
        code0 = torch.randint(0, VOCAB, (B, 1), device=dev, generator=gen)
        emb = torch.randn(B, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        hid = torch.randn(B, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        half = torch.full((B, GROUPS - 1, VOCAB), 0.5, device=dev)
        got = pipelined(code0, emb, hid, 1.0, 0, half)
        want = ref(code0, emb, hid, 1.0, 0, half)
        assert torch.equal(got[:, 0], code0[:, 0])
        assert (got[:, 1] == want[:, 1]).float().mean().item() >= 0.8
        total_rows += B
        all_cb_exact_rows += int((got[:, 1:] == want[:, 1:]).all(dim=1).sum().item())
        total_codes += B * (GROUPS - 1)
        matched_codes += int((got[:, 1:] == want[:, 1:]).sum().item())
        assert torch.equal(pipelined(code0, emb, hid, 1.0, 0, half), got)

        u = torch.rand(B, GROUPS - 1, VOCAB, device=dev, generator=gen).clamp_(1e-6, 1 - 1e-6)
        eager = pipelined(code0, emb, hid, 1 / 0.9, 50, u)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = pipelined(code0, emb, hid, 1 / 0.9, 50, u)
        graph.replay()
        torch.accelerator.synchronize()
        assert torch.equal(captured, eager)

    assert matched_codes / total_codes >= 0.70
    assert all_cb_exact_rows / total_rows >= 0.65

    peaked = build_predictor(dev)
    for g, head in enumerate(peaked.lm_head):
        head.weight.mul_(0.001)
        t0, t1 = (g * 37) % VOCAB, (g * 37 + 1) % VOCAB
        direction = torch.randn(HID, device=dev, dtype=torch.bfloat16) * 5.0
        head.weight[t0] = direction
        head.weight[t1] = -direction
    peaked_pipe = fcp.FusedCodePredictor(peaked, 24)
    peaked_ref = fcp.FusedCodePredictor(peaked, 24)
    peaked_ref._pipelined_chain_enabled = False
    peaked_ref._splitk_enabled = False
    for B in (1, 2, 8, 16, 20):
        gen = torch.Generator(device=dev).manual_seed(200 + B)
        code0 = torch.randint(0, VOCAB, (B, 1), device=dev, generator=gen)
        emb = torch.randn(B, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        hid = torch.randn(B, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        half = torch.full((B, GROUPS - 1, VOCAB), 0.5, device=dev)
        assert torch.equal(peaked_pipe(code0, emb, hid, 1.0, 0, half), peaked_ref(code0, emb, hid, 1.0, 0, half))


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_warmup_batches_compiles_all_graph_capture_variants(monkeypatch):
    dev = "cuda"
    pred = build_predictor(dev)
    monkeypatch.setattr(fcp, "_pdl_supported", lambda _dev: False)
    pipelined = fcp.FusedCodePredictor(pred, 64)
    for B in pipelined.warmup_batches():
        code0 = torch.zeros((B, 1), device=dev, dtype=torch.int64)
        emb = torch.zeros((B, 1, 2048), device=dev, dtype=torch.bfloat16)
        hid = torch.zeros((B, 1, 2048), device=dev, dtype=torch.bfloat16)
        u = torch.full((B, GROUPS - 1, VOCAB), 0.5, device=dev)
        pipelined(code0, emb, hid, 1.0, 50, u)
    torch.accelerator.synchronize()

    for B in (1, 16, 20, 32):
        code0 = torch.zeros((B, 1), device=dev, dtype=torch.int64)
        emb = torch.zeros((B, 1, 2048), device=dev, dtype=torch.bfloat16)
        hid = torch.zeros((B, 1, 2048), device=dev, dtype=torch.bfloat16)
        u = torch.full((B, GROUPS - 1, VOCAB), 0.5, device=dev)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = pipelined(code0, emb, hid, 1.0, 50, u)
        graph.replay()
        torch.accelerator.synchronize()
        assert out.shape == (B, GROUPS)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_pdl_active_skips_pipelined_buffer_allocation(monkeypatch):
    pred = build_predictor("cuda")
    monkeypatch.setattr(fcp, "_pdl_supported", lambda _dev: True)
    pdl = fcp.FusedCodePredictor(pred, 128)
    assert pdl._pdl_configs
    assert not pdl._pipelined_chain_enabled
    assert not pdl._splitk_enabled
    assert pdl._pipelined_x is None
