# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Haru-122B-A10B config, router, audio/DRY optimizations, and duplex ingress tests."""

from __future__ import annotations

import base64
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from tests.model_executor.models.haru.conftest import CHECKPOINT_CONFIG, TINY_SPEC
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.entrypoints.duplex.audio_encoding import encode_audio as encode_duplex_audio
from vllm_omni.model_executor.common.audio.pcm import decode_pcm_f32le_base64, decode_pcm_f32le_bytes
from vllm_omni.model_executor.common.duplex.pcm_buffer import FixedFramePcmAppendBuffer
from vllm_omni.model_executor.models.haru.configuration_haru import (
    HaruConfig,
    HaruHeadConfig,
    expert_quantization,
)
from vllm_omni.model_executor.models.haru.meanflow_head import MeanFlowHead
from vllm_omni.model_executor.models.haru.pipeline import HARU_PIPELINE
from vllm_omni.model_executor.models.haru.prompt import build_prompt
from vllm_omni.model_executor.models.haru.router import add_expert_bias, fused_biased_logits_topk_softmax
from vllm_omni.model_executor.models.haru.sampling import DryConfig, DryState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

DEPLOY_DIR = Path(__file__).parents[4] / "vllm_omni" / "deploy"

MOE_CHECKPOINT_CONFIG = {
    **CHECKPOINT_CONFIG,
    "router_bias": True,
    "lm": {
        "model_type": "qwen3_5_moe_text",
        "hidden_size": 3072,
        "num_hidden_layers": 4,
        "num_attention_heads": 32,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 248320,
        "num_experts": 16,
        "num_experts_per_tok": 4,
        "moe_intermediate_size": 1024,
        "shared_expert_intermediate_size": 1024,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 64,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
        "tie_word_embeddings": False,
    },
    "head": {
        **CHECKPOINT_CONFIG["head"],
        "hidden_size": 3072,
        "num_layers": 4,
    },
}


def test_haru_122b_moe_config_and_expert_quantization() -> None:
    cfg = HaruConfig(**MOE_CHECKPOINT_CONFIG)
    text = cfg.get_text_config()
    assert text.model_type == "qwen3_5_moe_text"
    assert (text.hidden_size, text.num_experts, text.num_experts_per_tok) == (3072, 16, 4)
    assert cfg.spec.router_bias is True
    assert text.tie_word_embeddings is False

    raw_q = {"quant_algo": "NVFP4", "quantized_modules": ["lm.layers.0.mlp.experts.0.gate_proj"]}
    mixed = expert_quantization(raw_q, num_layers=4)
    assert mixed is not None
    assert mixed["quant_method"] == "modelopt"
    assert mixed["quant_algo"] == "MIXED_PRECISION"
    assert "model.layers.0.mlp.experts.0.gate_proj" in mixed["quantized_layers"]


def test_haru_122b_deploy_configs_merge_cleanly() -> None:
    for fname, expected_tp in (("haru_122b_nvfp4.yaml", 1), ("haru_122b.yaml", 4)):
        deploy = load_deploy_config(DEPLOY_DIR / fname)
        (stage,) = merge_pipeline_deploy(HARU_PIPELINE, deploy)
        assert deploy.session_mode == "duplex"
        assert stage.yaml_engine_args["tensor_parallel_size"] == expected_tp
        assert stage.yaml_engine_args["enable_prefix_caching"] is False
        assert stage.yaml_engine_args["skip_tokenizer_init"] is True


@pytest.mark.parametrize("top_k", [6, 8, 12])
def test_biased_logits_topk_softmax_matches_reference(top_k: int) -> None:
    torch.manual_seed(0)
    experts = 32
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logits = torch.randn(5, experts, device=device, dtype=torch.float32)
    bias = torch.randn(experts, device=device, dtype=torch.float32) * 0.5
    weights, ids = fused_biased_logits_topk_softmax(logits, bias, top_k=top_k)

    ref_ids = torch.topk(logits + bias, top_k, dim=-1).indices
    ref_w = torch.softmax(logits.gather(-1, ref_ids), dim=-1)
    # Compare sorted by expert id (Triton top-k order may differ on ties)
    assert torch.equal(ids.sort(dim=-1).values, ref_ids.sort(dim=-1).values)
    got_sorted = weights.gather(-1, ids.argsort(dim=-1))
    ref_sorted = ref_w.gather(-1, ref_ids.argsort(dim=-1))
    assert torch.allclose(got_sorted, ref_sorted, atol=1e-5)


def test_add_expert_bias_rejects_gate_without_out_dtype() -> None:
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Module()
    layer.mlp.gate = torch.nn.Linear(16, 8, bias=False)
    layer.mlp.experts = SimpleNamespace(is_monolithic=False, global_num_experts=8)
    with pytest.raises(RuntimeError, match="out_dtype"):
        add_expert_bias(torch.nn.ModuleList([layer]), top_k=2)


def test_meanflow_head_fused_weights_match_eager() -> None:
    torch.manual_seed(1)
    cfg = HaruHeadConfig(hidden_size=64, latent_dim=16, num_layers=2, ffn_ratio=2.0, num_steps=1)
    head = MeanFlowHead(cfg).eval()
    hid = torch.randn(4, 64)
    noise = torch.randn(4, 16)
    guid = torch.tensor([1.0, 1.25, 1.5, 2.0])

    ref = head.sample(hid, noise, guid)
    head.optimize_for_inference(max_batch_size=8)
    opt = head.sample(hid, noise, guid)
    assert torch.allclose(ref, opt, atol=1e-5, rtol=1e-4)


def test_build_prompt_encoded_reference_matches_direct(tiny_codec) -> None:
    class _Tok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return SimpleNamespace(ids=[ord(c) % 64 for c in text])

    ref = torch.randn(3 * TINY_SPEC.frame_samples)
    g1 = torch.Generator(device=tiny_codec.device).manual_seed(42)
    g2 = torch.Generator(device=tiny_codec.device).manual_seed(42)

    p_direct = build_prompt(TINY_SPEC, tiny_codec, _Tok(), "hello", ref, True, g1)

    mean = tiny_codec.encode(ref)
    whole = len(ref) // TINY_SPEC.frame_samples
    quietest_idx = int(ref[: whole * TINY_SPEC.frame_samples].reshape(whole, -1).square().mean(dim=1).argmin())
    p_cached = build_prompt(TINY_SPEC, tiny_codec, _Tok(), "hello", ref, True, g2, encoded_reference=(mean, quietest_idx))

    assert torch.equal(p_direct.tokens, p_cached.tokens)
    assert torch.allclose(p_direct.model_latents, p_cached.model_latents, atol=1e-6)
    assert torch.allclose(p_direct.user_latents, p_cached.user_latents, atol=1e-6)
    assert torch.equal(p_direct.model_mask, p_cached.model_mask)
    assert torch.equal(p_direct.user_mask, p_cached.user_mask)


def test_raw_bytes_pcm_buffer_and_fast_audio_encoding() -> None:
    samples = np.linspace(-0.5, 0.5, 6400, dtype="<f4")
    b64_in = base64.b64encode(samples.tobytes()).decode("ascii")
    src_payload = {"type": "audio", "format": "pcm_f32le", "sample_rate_hz": 24000, "audio": b64_in}

    buf_b64 = FixedFramePcmAppendBuffer(sample_rate_hz=24000, frame_samples=3200, chunk_period_ms=133, raw_bytes=False)
    buf_raw = FixedFramePcmAppendBuffer(sample_rate_hz=24000, frame_samples=3200, chunk_period_ms=133, raw_bytes=True)

    r_b64 = buf_b64.prepare_append(src_payload, operation_id="op1", chunk_period_ms=133, allow_emit=True)
    r_raw = buf_raw.prepare_append(src_payload, operation_id="op1", chunk_period_ms=133, allow_emit=True)
    assert r_b64.payload is not None and r_raw.payload is not None
    assert isinstance(r_b64.payload["audio"], str)
    assert isinstance(r_raw.payload["audio"], bytes)
    assert np.allclose(
        np.frombuffer(decode_pcm_f32le_base64(r_b64.payload["audio"]), dtype="<f4"),
        np.frombuffer(decode_pcm_f32le_bytes(r_raw.payload["audio"]), dtype="<f4"),
    )
    # Strict str-only contract preserved for decode_pcm_f32le_base64
    with pytest.raises(ValueError, match="must be base64 pcm_f32le"):
        decode_pcm_f32le_base64(b"bytes")

    int16_arr = np.array([-32768, -100, 0, 100, 32767], dtype=np.int16)
    enc = encode_duplex_audio(int16_arr, 24000, "pcm16", 1.0)
    assert base64.b64decode(enc) == int16_arr.astype("<i2").tobytes()
    # Verify bfloat16 tensor fast path does not drop audio
    bf16_tensor = torch.tensor([0.0, 0.5, -0.5], dtype=torch.bfloat16)
    enc_bf16 = encode_duplex_audio(bf16_tensor, 24000, "pcm16", 1.0)
    assert enc_bf16 is not None and len(base64.b64decode(enc_bf16)) == 6


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gpu_dry_pool_matches_cpu_reference() -> None:
    from vllm_omni.model_executor.models.haru.dry_triton import GpuDryPool

    device = torch.device("cuda")
    cfg = DryConfig()
    banned = [1, 2, 3]
    pool = GpuDryPool(max_slots=4, config=cfg, exempt_ids=banned, device=device)
    cpu_states = [DryState(cfg, set(banned)) for _ in range(4)]
    for s in range(4):
        pool.reset_slot(s, enabled=True)

    rng = np.random.default_rng(123)
    vocab = 512
    for step in range(40):
        # Strided [4, 2] sampled_token_ids (mirrors vLLM SamplerOutput)
        toks = rng.integers(0, vocab, size=(4, 2), dtype=np.int64)
        toks_gpu = torch.from_numpy(toks).to(device)
        slots = torch.arange(4, device=device, dtype=torch.int64)
        pool.update(slots, toks_gpu[:, 0])
        for s in range(4):
            cpu_states[s].update(int(toks[s, 0]))

        logits_base = torch.randn(4, vocab, device=device, dtype=torch.float32)
        logits_gpu = logits_base.clone()
        pool.apply(logits_gpu, slots, slots)

        logits_cpu = logits_base.clone()
        for s in range(4):
            cpu_states[s].apply(logits_cpu[s])
        assert torch.allclose(logits_gpu, logits_cpu, atol=1e-4), f"DRY mismatch at step {step}"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_gdn_pdl_chain_matches_reference() -> None:
    from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_update
    from vllm.third_party.flash_linear_attention.ops.fused_recurrent import (
        fused_recurrent_gated_delta_rule_packed_decode,
    )
    from vllm.triton_utils import triton

    from vllm_omni.model_executor.models.haru.gdn_pdl import (
        _causal_conv1d_update_pdl_kernel,
        _fused_recurrent_gdn_pdl_kernel,
        fused_gdn_gated_rms_norm_pdl,
        is_pdl_supported,
    )

    if not is_pdl_supported():
        pytest.skip("SM90+ PDL not supported on this GPU")

    h_k, h_v, k_dim, v_dim = 4, 16, 128, 128
    qkv_dim = 2 * h_k * k_dim + h_v * v_dim
    z_dim = h_v * v_dim
    scale = k_dim**-0.5

    for batch in (1, 4, 8):
        torch.manual_seed(7 + batch)
        qkvz = torch.randn(batch, qkv_dim + z_dim, device="cuda", dtype=torch.bfloat16) * 0.2
        x_ref = qkvz[:, :qkv_dim].clone()
        x_pdl = qkvz[:, :qkv_dim].clone()
        z_view = qkvz[:, qkv_dim:]
        conv_w = torch.randn(qkv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1
        conv_b = torch.randn(qkv_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_ref = torch.randn(32, qkv_dim, 3, device="cuda", dtype=torch.bfloat16) * 0.1
        cs_pdl = cs_ref.clone()
        cs_idx = torch.arange(1, batch + 1, device="cuda", dtype=torch.int32)
        a = torch.randn(batch, h_v, device="cuda", dtype=torch.bfloat16) * 0.1
        b_t = torch.randn(batch, h_v, device="cuda", dtype=torch.bfloat16) * 0.1
        a_log = torch.randn(h_v, device="cuda", dtype=torch.float32) * 0.1
        dt_bias = torch.randn(h_v, device="cuda", dtype=torch.float32) * 0.1
        ssm_ref = torch.randn(32, h_v, v_dim, k_dim, device="cuda", dtype=torch.bfloat16) * 0.1
        ssm_pdl = ssm_ref.clone()
        norm_w = torch.randn(v_dim, device="cuda", dtype=torch.bfloat16) * 0.1 + 1.0

        out_rec_ref = torch.empty(batch, 1, h_v, v_dim, device="cuda", dtype=torch.bfloat16)
        qkv_conv_ref = causal_conv1d_update(x_ref, cs_ref, conv_w, conv_b, activation="silu", conv_state_indices=cs_idx)
        fused_recurrent_gated_delta_rule_packed_decode(
            qkv_conv_ref, a, b_t, a_log, dt_bias, scale, ssm_ref, out_rec_ref, cs_idx, use_qk_l2norm_in_kernel=True
        )
        # Reference gated RMSNorm
        x_f = out_rec_ref.view(batch, h_v, v_dim).float()
        z_f = z_view.view(batch, h_v, v_dim).float()
        out_ref = (
            x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * norm_w.float() * torch.nn.functional.silu(z_f)
        ).to(torch.bfloat16).view(batch, z_dim)

        qkv_conv_pdl = torch.empty_like(x_pdl)
        out_rec_pdl = torch.empty(batch, 1, h_v, v_dim, device="cuda", dtype=torch.bfloat16)
        out_pdl = torch.empty(batch, z_dim, device="cuda", dtype=torch.bfloat16)
        early = batch <= 4
        _causal_conv1d_update_pdl_kernel[(batch, triton.cdiv(qkv_dim, 256))](
            x_pdl,
            conv_w,
            conv_b,
            cs_pdl,
            cs_idx,
            qkv_conv_pdl,
            batch,
            dim=qkv_dim,
            stride_x_b=x_pdl.stride(0),
            stride_o_b=qkv_conv_pdl.stride(0),
            stride_cs_seq=cs_pdl.stride(0),
            stride_cs_dim=cs_pdl.stride(1),
            stride_cs_tok=cs_pdl.stride(2),
            stride_w_dim=conv_w.stride(0),
            stride_w_w=conv_w.stride(1),
            HAS_BIAS=True,
            BLOCK_N=256,
            USE_PDL=True,
            EARLY_SIGNAL=early,
            num_warps=4,
            launch_pdl=True,
        )
        _fused_recurrent_gdn_pdl_kernel[(v_dim // 32, batch * h_v)](
            qkv_conv_pdl,
            a,
            b_t,
            a_log,
            dt_bias,
            out_rec_pdl,
            ssm_pdl,
            ssm_pdl,
            cs_idx,
            scale,
            stride_mixed_qkv_tok=qkv_conv_pdl.stride(0),
            stride_a_tok=a.stride(0),
            stride_b_tok=b_t.stride(0),
            stride_init_state_token=ssm_pdl.stride(0),
            stride_final_state_token=ssm_pdl.stride(0),
            stride_indices_seq=cs_idx.stride(0),
            H=h_k,
            HV=h_v,
            K=k_dim,
            V=v_dim,
            BK=128,
            BV=32,
            SOFTPLUS_THRESHOLD=20.0,
            USE_QK_L2NORM_IN_KERNEL=True,
            PDL_MODE=2 if early else 1,
            num_warps=4,
            launch_pdl=True,
        )
        fused_gdn_gated_rms_norm_pdl(
            x=out_rec_pdl.view(batch, z_dim),
            z=z_view,
            weight=norm_w,
            out=out_pdl,
            eps=1e-6,
            num_v_heads=h_v,
            head_v_dim=v_dim,
            norm_before_gate=True,
            activation="silu",
        )
        torch.cuda.synchronize()
        assert torch.allclose(cs_pdl[1 : batch + 1], cs_ref[1 : batch + 1], atol=1e-3)
        assert torch.allclose(ssm_pdl[1 : batch + 1], ssm_ref[1 : batch + 1], atol=2e-3)
        assert torch.allclose(out_pdl, out_ref, atol=1e-2)
