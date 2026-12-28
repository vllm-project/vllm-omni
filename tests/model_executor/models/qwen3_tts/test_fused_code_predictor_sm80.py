# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# ruff: noqa: N803 - kernel-style shape names
"""SM80 pipelined Triton chain and bucketed CUDA Graph tests for FusedCodePredictor."""

import types

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.qwen3_tts import fused_code_predictor as fcp

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.skipif(
        not torch.cuda.is_available() or torch.version.hip is not None,
        reason="requires CUDA",
    ),
]

HID, HEADS, KV_HEADS, HEAD_DIM, INTER, VOCAB, GROUPS = 1024, 16, 8, 128, 3072, 2048, 16


def build_mock_predictor(dev: str, peaked: bool = False) -> types.SimpleNamespace:
    """Build a BF16 stand-in with Qwen3-TTS-12Hz-1.7B CodePredictor shapes."""
    torch.manual_seed(0)
    bf = torch.bfloat16

    def make_linear(n: int, k: int, scale: float = 0.03) -> types.SimpleNamespace:
        return types.SimpleNamespace(weight=torch.randn(n, k, device=dev, dtype=bf) * scale, bias=None)

    def make_norm(n: int) -> types.SimpleNamespace:
        return types.SimpleNamespace(weight=(1 + 0.1 * torch.randn(n, device=dev)).to(bf), variance_epsilon=1e-6)

    layers = []
    for _ in range(5):
        attn = types.SimpleNamespace(
            qkv_proj=make_linear((HEADS + 2 * KV_HEADS) * HEAD_DIM, HID),
            q_norm=make_norm(HEAD_DIM),
            k_norm=make_norm(HEAD_DIM),
            o_proj=make_linear(HID, HEADS * HEAD_DIM),
            num_heads=HEADS,
            num_kv_heads=KV_HEADS,
            head_dim=HEAD_DIM,
            scaling=HEAD_DIM**-0.5,
            max_seq=GROUPS + 1,
        )
        layers.append(
            types.SimpleNamespace(
                self_attn=attn,
                input_layernorm=make_norm(HID),
                post_attention_layernorm=make_norm(HID),
                mlp=types.SimpleNamespace(
                    gate_up_proj=make_linear(2 * INTER, HID),
                    down_proj=make_linear(HID, INTER),
                ),
            )
        )
    inv = 1.0 / (1e6 ** (torch.arange(0, HEAD_DIM, 2, dtype=torch.float32) / HEAD_DIM))
    ang = torch.outer(torch.arange(GROUPS + 1, dtype=torch.float32), inv)
    ang = torch.cat((ang, ang), -1)
    model = types.SimpleNamespace(
        layers=layers,
        norm=make_norm(HID),
        codec_embedding=[make_linear(VOCAB, 2048, 1.0) for _ in range(GROUPS - 1)],
        rotary_emb=types.SimpleNamespace(cos_cached=ang.cos().to(dev), sin_cached=ang.sin().to(dev)),
    )
    model.parameters = lambda: iter([model.norm.weight])
    proj = torch.nn.Linear(2048, HID, device=dev, dtype=bf)
    lm_heads = [make_linear(VOCAB, HID, 0.1) for _ in range(GROUPS - 1)]
    if peaked:
        # Ensure channel 0 of the residual stream stays strongly positive so target logits have huge margin.
        proj.bias.data.zero_()
        proj.bias.data[0] = 8.0
        for emb in model.codec_embedding:
            emb.weight.zero_()
        model.norm.weight.fill_(1.0)
        for step_idx, head in enumerate(lm_heads):
            head.weight.mul_(0.01)
            target = (step_idx * 97 + 13) % VOCAB
            head.weight[target, 0] = 10.0
    return types.SimpleNamespace(
        model=model,
        config=types.SimpleNamespace(num_code_groups=GROUPS, vocab_size=VOCAB, hidden_size=HID),
        small_to_mtp_projection=proj,
        lm_head=lm_heads,
    )


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_sm80_chain_parity_and_bucketed_cuda_graph(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = "cuda"
    monkeypatch.setattr(fcp, "_PDL_CONFIGS", ())
    pred = build_mock_predictor(dev, peaked=False)
    sm80 = fcp.FusedCodePredictor(pred, 32)
    assert sm80.sm80_chain_enabled, "SM80 pipelined chain must enable on standard Qwen3-TTS shapes"

    # Build cuBLAS reference predictor by disabling SM80 chain.
    ref = fcp.FusedCodePredictor(pred, 32)
    ref.sm80_chain_enabled = False

    for batch in (1, 2, 3, 8, 16, 24):
        gen = torch.Generator(device=dev).manual_seed(batch + 17)
        code0 = torch.randint(0, VOCAB, (batch, 1), device=dev, generator=gen)
        emb = torch.randn(batch, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        hid = torch.randn(batch, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        half = torch.full((batch, GROUPS - 1, VOCAB), 0.5, device=dev)

        got = sm80(code0, emb, hid, 1.0, 0, half)
        want = ref(code0, emb, hid, 1.0, 0, half)
        assert torch.equal(got[:, 0], code0[:, 0])
        assert (got[:, 1] == want[:, 1]).float().mean().item() >= 0.8
        assert torch.equal(sm80(code0, emb, hid, 1.0, 0, half), got), "bucketed graph replay must be deterministic"
        assert int(sm80.sm80_cnt.abs().sum()) == 0, "split-K arrival counters must return to zero"

        # Outer CUDA Graph capture must bypass inner graph replay and match eager output bit-for-bit.
        uniforms = torch.rand(batch, GROUPS - 1, VOCAB, device=dev, generator=gen).clamp_(1e-6, 1 - 1e-6)
        eager = sm80(code0, emb, hid, 1.0 / 0.9, 50, uniforms)
        outer = torch.cuda.CUDAGraph()
        with torch.cuda.graph(outer):
            captured = sm80(code0, emb, hid, 1.0 / 0.9, 50, uniforms)
        outer.replay()
        torch.accelerator.synchronize()
        assert torch.equal(captured, eager), "outer CUDAGraph capture must match bucketed graph output"


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_sm80_peaked_logits_exact_all_15_codebooks(monkeypatch: pytest.MonkeyPatch) -> None:
    dev = "cuda"
    monkeypatch.setattr(fcp, "_PDL_CONFIGS", ())
    pred = build_mock_predictor(dev, peaked=True)
    sm80 = fcp.FusedCodePredictor(pred, 32)
    ref = fcp.FusedCodePredictor(pred, 32)
    ref.sm80_chain_enabled = False

    for batch in (1, 2, 3, 8, 16, 24):
        gen = torch.Generator(device=dev).manual_seed(batch + 99)
        code0 = torch.randint(0, VOCAB, (batch, 1), device=dev, generator=gen)
        emb = torch.randn(batch, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        hid = torch.randn(batch, 1, 2048, device=dev, generator=gen).to(torch.bfloat16)
        half = torch.full((batch, GROUPS - 1, VOCAB), 0.5, device=dev)

        got = sm80(code0, emb, hid, 1.0, 0, half)
        want = ref(code0, emb, hid, 1.0, 0, half)
        assert torch.equal(got, want), f"peaked-logit mismatch at batch={batch}"
