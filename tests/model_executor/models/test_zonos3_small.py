# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and numerical parity tests for Zonos3-Small."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.lora.capability import audit_merged_lora_registries
from vllm_omni.model_executor.models.registry import _OMNI_MODELS
from vllm_omni.model_executor.models.zonos3_small.attnres import (
    attnres_bank_store,
    attnres_mix_reference,
    attnres_mix_rms_norm,
    qk_norm_rope,
)
from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    NUM_CODEBOOKS,
    SYSTEM_TOKEN_ID,
    TEXT_VOCAB_SIZE,
    TTS_TOKEN_ID,
)
from vllm_omni.model_executor.models.zonos3_small.prompt import (
    AudioSpan,
    ChatTurn,
    Mode,
    Reference,
    StreamedTTSBuffer,
    build_asr_prompt,
    build_chat_prompt,
    build_generate_prompt,
    build_raw_audio_prompt,
    build_raw_text_prompt,
    build_rows,
    build_translate_prompt,
    build_tts_prompt,
    shear,
    text_mask,
)
from vllm_omni.model_executor.models.zonos3_small.refcomp import (
    RefcompDequantizer,
    RefcompModule,
    apply_interleaved_rope,
    compressed_rows,
    frame_index_mixed,
    group_frames,
    rope_table,
    segment_positions,
)
from vllm_omni.model_executor.models.zonos3_small.sampling import (
    sample_audio_rows,
    sample_text_tokens,
    softcap_logits,
)
from vllm_omni.transformers_utils.configs.zonos3_small import Zonos3SmallConfig

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _DummyTextEncoder:
    """Minimal deterministic TextEncoder stub for CPU unit tests."""

    def text_ids(self, text: str) -> list[int]:
        return [100 + (ord(c) % 200) for c in text]

    def chat_text_ids(self, text: str) -> list[int]:
        return self.text_ids(text)

    def decode(self, ids) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)


def test_config_and_registries() -> None:
    cfg = Zonos3SmallConfig()
    assert cfg.model_type == "zonos3_small"
    assert cfg.num_hidden_layers == 48
    assert cfg.layers_per_block == 4
    assert cfg.num_attnres_blocks == 12
    assert cfg.num_attnres_queries == 97
    assert cfg.is_gdn_layer(0) is True
    assert cfg.is_gdn_layer(3) is False
    assert cfg.is_moe_layer(0) is False
    assert cfg.is_moe_layer(1) is True
    assert cfg.starts_attnres_block(0) is True
    assert cfg.starts_attnres_block(4) is True
    assert cfg.attnres_bank_before_attn(0) == 0
    assert cfg.attnres_bank_before_attn(1) == 1
    assert cfg.attnres_bank_before_ffn(0) == 1

    assert "Zonos3SmallForConditionalGeneration" in _OMNI_MODELS
    assert "Zonos3CodecDecoderStage" in _OMNI_MODELS
    assert "zonos3_small" in OMNI_PIPELINES
    pipeline = OMNI_PIPELINES["zonos3_small"]
    assert len(pipeline.stages) == 2
    assert pipeline.stages[0].final_output_type == "text"
    assert pipeline.stages[1].final_output_type == "audio"

    violations = audit_merged_lora_registries(verify_supported_classes=False)
    zonos_violations = [v for v in violations if "Zonos3" in v]
    assert zonos_violations == []


def test_delay_shear_and_audio_span() -> None:
    codes = torch.arange(30, dtype=torch.long).reshape(3, NUM_CODEBOOKS)
    closed = shear(codes, closed=True)
    assert closed.shape == (3 + NUM_CODEBOOKS, NUM_CODEBOOKS)
    assert int(closed[0, 0]) == 0
    assert (closed[0, 1:] == AUDIO_PAD_TOKEN_ID).all()
    assert int(closed[9, 9]) == 9
    for c in range(NUM_CODEBOOKS):
        assert int(closed[3 + c, c]) == AUDIO_EOS_TOKEN_ID

    span = AudioSpan(max_frames=5)
    emitted_all: list[torch.Tensor] = []
    for step in range(3 + NUM_CODEBOOKS):
        force, allow = span.controls()
        assert (force == -1).all()
        if step == 0:
            assert not bool(allow.any())
        row = closed[step]
        out = span.push(row)
        if out is not None:
            emitted_all.append(out)
    assert span.complete is True
    assert span.length_stop is False
    reconstructed = torch.cat(emitted_all, dim=0)
    assert torch.equal(reconstructed, codes.to(torch.int16))


def test_all_task_prompt_builders() -> None:
    tok = _DummyTextEncoder()
    ref_codes = torch.randint(0, 100, (6, NUM_CODEBOOKS))

    tts_p = build_tts_prompt(tok, "hello", voices=[Reference(ref_codes, "ref")], instructions="calm", pauses=True)
    assert tts_p.mode is Mode.AUDIO
    rows = build_rows(tts_p.ops)
    assert rows.tokens[0, NUM_CODEBOOKS] == SYSTEM_TOKEN_ID
    assert rows.tokens[1, NUM_CODEBOOKS] == TTS_TOKEN_ID
    assert len(rows.ctx) == 1
    assert rows.ctx[0].rows == compressed_rows(6, 2)

    asr_p = build_asr_prompt(tok, ref_codes, pauses=True)
    assert asr_p.mode is Mode.TEXT
    assert asr_p.text_mask_name == "TRANSCRIPT"

    tr_p = build_translate_prompt(tok, ref_codes, language="French")
    assert tr_p.mode is Mode.TEXT

    chat_p = build_chat_prompt(tok, [ChatTurn("user", (ref_codes, "describe this"))], task="caption")
    assert chat_p.mode is Mode.TEXT
    assert chat_p.text_mask_name == "PLAIN"

    gen_p = build_generate_prompt(tok, "rain on roof", max_frames=30)
    assert gen_p.mode is Mode.AUDIO

    raw_a = build_raw_audio_prompt(ref_codes, max_frames=20)
    assert raw_a.mode is Mode.AUDIO
    raw_a_rows = build_rows(raw_a.ops)
    assert raw_a_rows.tokens[0, NUM_CODEBOOKS] == BOS_TOKEN_ID
    assert raw_a_rows.tokens[1, NUM_CODEBOOKS] == EOS_TOKEN_ID

    raw_t = build_raw_text_prompt(tok, "abc", max_tokens=16)
    assert raw_t.mode is Mode.TEXT
    assert raw_t.stop_token_id == EOS_TOKEN_ID

    stream_buf = StreamedTTSBuffer(tok)
    stream_buf.feed("one two ")
    assert stream_buf.pop_chunk() is None
    stream_buf.feed("three four ")
    chunk = stream_buf.pop_chunk()
    assert chunk is not None
    chunk_rows, max_f, eot = chunk
    assert max_f > 0 and eot is False
    assert chunk_rows[-1][NUM_CODEBOOKS] == AUDIO_TOKEN_ID


def test_attnres_mix_rms_norm_parity() -> None:
    torch.manual_seed(0)
    n, max_blocks, num_queries, d = 7, 12, 9, 64
    raw_blocks = torch.randn(n, max_blocks, d, dtype=torch.float32)
    bank = torch.empty_like(raw_blocks)
    bank_logits = torch.empty(n, max_blocks, num_queries, dtype=torch.float32)
    queries = torch.randn(num_queries, d, dtype=torch.float32)
    for b in range(max_blocks):
        attnres_bank_store(raw_blocks[:, b], bank, bank_logits, queries, b, eps=1e-5)

    x = torch.randn(n, d, dtype=torch.float32)
    q_idx = 3
    query = queries[q_idx]
    norm_w = torch.randn(d, dtype=torch.float32)

    for num_completed in (0, 1, 5, 12):
        ref_mix = attnres_mix_reference(bank, num_completed, x, query, eps=1e-5)
        ref_out = F.rms_norm(ref_mix, (d,), norm_w, eps=1e-5)
        ref_out_rstd = torch.rsqrt(ref_out.pow(2).mean(dim=-1) + 1e-5)
        rstd_buf = torch.empty(n, dtype=torch.float32)
        got = attnres_mix_rms_norm(
            x,
            bank,
            num_completed,
            query,
            norm_w,
            bank_logits=bank_logits,
            query_idx=q_idx,
            rstd_out=rstd_buf,
            eps=1e-5,
        )
        assert torch.allclose(got, ref_out, atol=1e-5, rtol=1e-5)
        assert torch.allclose(rstd_buf, ref_out_rstd, atol=1e-5, rtol=1e-5)


def test_qk_norm_rope_parity() -> None:
    torch.manual_seed(1)
    n, hq, hk, d = 5, 8, 2, 64
    q = torch.randn(n, hq, d, dtype=torch.float32)
    k = torch.randn(n, hk, d, dtype=torch.float32)
    temp = torch.randn(hq, dtype=torch.float32)
    positions = torch.tensor([0, 3, 7, 15, 31], dtype=torch.long)
    cache = rope_table(d, 64, 10000.0)

    got_q, got_k = qk_norm_rope(q, k, temp, cache, positions, eps=1e-5)
    cs = cache[positions].unsqueeze(1)
    ref_q = apply_interleaved_rope(F.rms_norm(q, (d,), eps=1e-5) * temp.abs().view(1, hq, 1), cs[..., 0], cs[..., 1])
    ref_k = apply_interleaved_rope(F.rms_norm(k, (d,), eps=1e-5), cs[..., 0], cs[..., 1])
    assert torch.allclose(got_q, ref_q, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_k, ref_k, atol=1e-5, rtol=1e-5)


def test_sampling_masking_and_determinism() -> None:
    torch.manual_seed(42)
    bsz, d = 3, 32
    h = torch.randn(bsz, d)
    audio_w = torch.randn(NUM_CODEBOOKS * AUDIO_VOCAB_SIZE, d) * 0.1
    text_w = torch.randn(TEXT_VOCAB_SIZE, d) * 0.1

    force = torch.full((bsz, NUM_CODEBOOKS), -1, dtype=torch.long)
    force[0, 0] = 123
    allow_eoa = torch.zeros((bsz, NUM_CODEBOOKS), dtype=torch.bool)
    allow_eoa[1, 0] = True

    temp = torch.tensor([0.8, 0.0, 1.0])
    top_k = torch.tensor([32, -1, 64])
    top_p = torch.tensor([0.9, 1.0, 0.95])
    seeds = torch.tensor([7, 8, 9])
    steps = torch.tensor([0, 1, 2])

    c1 = sample_audio_rows(
        h,
        audio_w,
        force_codes=force,
        allow_eoa=allow_eoa,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        step_counters=steps,
    )
    c2 = sample_audio_rows(
        h,
        audio_w,
        force_codes=force,
        allow_eoa=allow_eoa,
        temperature=temp,
        top_k=top_k,
        top_p=top_p,
        seeds=seeds,
        step_counters=steps,
    )
    assert torch.equal(c1, c2)
    assert int(c1[0, 0]) == 123
    assert not bool((c1 == AUDIO_PAD_TOKEN_ID).any())
    assert not bool((c1[~allow_eoa] == AUDIO_EOS_TOKEN_ID).any())

    plain_mask = text_mask("PLAIN").unsqueeze(0).expand(bsz, -1)
    t1 = sample_text_tokens(
        h, text_w, allowed_mask=plain_mask, temperature=temp, top_k=top_k, top_p=top_p, seeds=seeds, step_counters=steps
    )
    t2 = sample_text_tokens(
        h, text_w, allowed_mask=plain_mask, temperature=temp, top_k=top_k, top_p=top_p, seeds=seeds, step_counters=steps
    )
    assert torch.equal(t1, t2)
    assert all(bool(plain_mask[i, int(t1[i])]) for i in range(bsz))

    capped = softcap_logits(torch.tensor([-1000.0, 0.0, 1000.0]), cap=15.0)
    assert torch.allclose(capped, torch.tensor([-15.0, 0.0, 15.0]), atol=1e-4)


def test_refcomp_tiny_forward() -> None:
    cfg = Zonos3SmallConfig(
        hidden_size=64,
        refcomp_enc_dim=32,
        refcomp_enc_head_dim=16,
        refcomp_enc_layers=2,
        refcomp_latent_dim=32,
        refcomp_x=4,
    )
    mod = RefcompModule(cfg)
    mod.dequantizer = RefcompDequantizer(
        n_residual=9, codebook_size=64, codebook_dim=8, width=16, hidden=32, depth=2, latent_dim=32, kernel=5
    )
    seg1 = torch.randint(0, 64, (5, NUM_CODEBOOKS))
    seg2 = torch.randint(0, 64, (3, NUM_CODEBOOKS))
    out = mod.encode_segments([(seg1, 2), (seg2, 4)])
    assert out.shape == (compressed_rows(5, 2) + compressed_rows(3, 4), 64)
    assert torch.isfinite(out).all()

    fi = frame_index_mixed([5, 3], [2, 4], 4)
    assert fi.shape == (4, 4)
    pos = segment_positions(torch.tensor([0, 5, 8]), 8)
    assert pos.tolist() == [0, 1, 2, 3, 4, 0, 1, 2]
    grouped = group_frames(torch.ones(8, 2), fi, 4)
    assert grouped.shape == (4, 8)


def test_wave_encoder_and_refcomp_x_asr(tmp_path) -> None:
    import json

    from safetensors.torch import save_file

    from vllm_omni.model_executor.models.zonos3_small.wave_encoder import WAVE_ENCODER_FILE, load_wave_encoder

    cfg_legacy = Zonos3SmallConfig()
    assert cfg_legacy.refcomp_x_user == 8
    cfg_rl = Zonos3SmallConfig(refcomp_x_asr=4, wave_encoder=WAVE_ENCODER_FILE)
    assert cfg_rl.refcomp_x_user == 4 and cfg_rl.wave_encoder == WAVE_ENCODER_FILE

    layout = {
        "sample_rate": 44100,
        "internal_sample_rate": 44160,
        "frame_samples": 2940,
        "internal_frame_samples": 2944,
        "patch_samples": 92,
        "lookahead": 2,
        "resample": {"lowpass_filter_width": 16, "rolloff": 0.99},
        "stages": [
            {"prefix": "encoder.0.stage", "heads": 2, "context": 8, "rate": 480, "merge_after": 4},
            {"prefix": "encoder.4", "heads": 2, "context": 8, "rate": 120, "merge_after": 8},
        ],
    }
    g = torch.Generator().manual_seed(7)
    r = lambda *s: torch.randn(*s, generator=g) * 0.02  # noqa: E731
    weights = {
        "encoder.0.stage.input_proj.weight": r(16, 92),
        "encoder.0.stage.layers.0.norm1.weight": torch.ones(16),
        "encoder.0.stage.layers.0.norm1.bias": torch.zeros(16),
        "encoder.0.stage.layers.0.norm2.weight": torch.ones(16),
        "encoder.0.stage.layers.0.norm2.bias": torch.zeros(16),
        "encoder.0.stage.layers.0.qkv.weight": r(48, 16),
        "encoder.0.stage.layers.0.attention_out.weight": r(16, 16),
        "encoder.0.stage.layers.0.ffn.0.weight": r(32, 16),
        "encoder.0.stage.layers.0.ffn.3.weight": r(16, 32),
        "encoder.0.stage.layers.0.attention_scale": torch.full((16,), 0.1),
        "encoder.0.stage.layers.0.ffn_scale": torch.full((16,), 0.1),
        "encoder.0.stage.output_proj.weight": r(8, 16),
        "encoder.4.input_proj.weight": r(16, 32),
        "encoder.4.layers.0.norm1.weight": torch.ones(16),
        "encoder.4.layers.0.norm1.bias": torch.zeros(16),
        "encoder.4.layers.0.norm2.weight": torch.ones(16),
        "encoder.4.layers.0.norm2.bias": torch.zeros(16),
        "encoder.4.layers.0.qkv.weight": r(48, 16),
        "encoder.4.layers.0.attention_out.weight": r(16, 16),
        "encoder.4.layers.0.ffn.0.weight": r(32, 16),
        "encoder.4.layers.0.ffn.3.weight": r(16, 32),
        "encoder.4.layers.0.attention_scale": torch.full((16,), 0.1),
        "encoder.4.layers.0.ffn_scale": torch.full((16,), 0.1),
        "encoder.4.output_proj.weight": r(4, 16),
    }
    we_path = tmp_path / WAVE_ENCODER_FILE
    save_file(weights, str(we_path), metadata={"layout": json.dumps(layout), "parameters": "1", "step": "307900"})
    enc = load_wave_encoder(we_path, "cpu")
    lat = enc.encode(torch.randn(2940 * 3 + 500, generator=g))
    assert lat.dtype == torch.float32 and lat.shape == (4, 32) and torch.isfinite(lat).all()

    cfg = Zonos3SmallConfig(
        hidden_size=64,
        refcomp_enc_dim=32,
        refcomp_enc_head_dim=16,
        refcomp_enc_layers=1,
        refcomp_latent_dim=32,
        refcomp_x=8,
        refcomp_x_asr=4,
    )
    mod = RefcompModule(cfg)
    mod.dequantizer = RefcompDequantizer(
        n_residual=9, codebook_size=64, codebook_dim=8, width=16, hidden=32, depth=1, latent_dim=32, kernel=5
    )
    codes = torch.randint(0, 64, (6, NUM_CODEBOOKS), generator=g)
    z = mod.dequantizer.latents(codes, torch.tensor([0, 6], dtype=torch.long))
    rows_codes = mod.encode_segments([(codes, 4)])
    mod.dequantizer = None
    rows_latents = mod.encode_segments([(z, 4)])
    assert rows_latents.shape == (2, 64)
    assert torch.equal(rows_latents, rows_codes)

    tok = _DummyTextEncoder()
    asr_p = build_asr_prompt(tok, lat, x_user=4)
    asr_rows = build_rows(asr_p.ops)
    assert len(asr_rows.ctx) == 1 and asr_rows.ctx[0].x == 4 and asr_rows.ctx[0].rows == 1


def test_nvfp4_quantize_round_trip_and_repack() -> None:
    from vllm_omni.model_executor.models.zonos3_small.nvfp4 import dequantize_nvfp4, quantize_nvfp4
    from vllm_omni.model_executor.models.zonos3_small.nvfp4_moe import (
        TILE_BYTES,
        UNITS_PER_EXPERT,
        pack_down_tiles,
        pack_gate_up_tiles,
        scale_code_table,
    )

    g = torch.Generator().manual_seed(3)
    w = torch.randn(2, 64, 64, generator=g) * 0.1
    packed, bscale, gscale = quantize_nvfp4(w)
    assert packed.dtype == torch.uint8 and packed.shape == (2, 64, 32)
    assert bscale.dtype == torch.float8_e4m3fn and bscale.shape == (2, 64, 4)
    assert gscale.dtype == torch.float32 and gscale.shape == (2,)
    deq = dequantize_nvfp4(packed, bscale, gscale, torch.float32)
    assert float((deq - w).norm() / w.norm()) < 0.12

    table = scale_code_table(torch.device("cpu"))
    w13_p = torch.zeros(1, 5120, 320, dtype=torch.uint8)
    w13_s = torch.ones(1, 5120, 40, dtype=torch.float32).to(torch.float8_e4m3fn)
    w2_p = torch.zeros(1, 640, 1280, dtype=torch.uint8)
    w2_s = torch.ones(1, 640, 160, dtype=torch.float32).to(torch.float8_e4m3fn)
    assert pack_gate_up_tiles(w13_p, w13_s, table).shape == (1, UNITS_PER_EXPERT, 2, TILE_BYTES)
    assert pack_down_tiles(w2_p, w2_s, table).shape == (1, UNITS_PER_EXPERT, TILE_BYTES)


def test_continue_prefix_controls_match_audiospan() -> None:
    from vllm_omni.model_executor.models.zonos3_small.sampling import (
        build_prefix_force_table,
        compute_audio_step_controls,
    )

    cb_range = torch.arange(NUM_CODEBOOKS, dtype=torch.int64)
    g = torch.Generator().manual_seed(11)
    for prefix_len in (0, 3, 14):
        max_frames = 12
        if prefix_len > 0:
            prefix = torch.randint(0, 1024, (prefix_len, NUM_CODEBOOKS), generator=g)
            prefix_table = build_prefix_force_table(prefix).unsqueeze(0)
            has_prefix = torch.tensor([True], dtype=torch.bool)
            span = AudioSpan(max_frames, prefix=prefix)
        else:
            prefix_table = torch.full((1, NUM_CODEBOOKS - 1, NUM_CODEBOOKS), -1, dtype=torch.int64)
            has_prefix = torch.tensor([False], dtype=torch.bool)
            span = AudioSpan(max_frames)

        cur_end = torch.tensor([-1], dtype=torch.int64)
        max_steps = torch.tensor([max_frames], dtype=torch.int64)
        for step in range(max_frames + 2):
            exp_force, exp_allow = span.controls()
            _, got_force, got_allow = compute_audio_step_controls(
                cb_range,
                torch.tensor([step], dtype=torch.int64),
                cur_end,
                max_steps,
                has_prefix,
                prefix_table,
            )
            assert torch.equal(got_force[0], exp_force), f"prefix_len={prefix_len} step={step}"
            assert torch.equal(got_allow[0], exp_allow), f"prefix_len={prefix_len} step={step}"
            span.push(torch.where(exp_force >= 0, exp_force, torch.zeros_like(exp_force)))


def test_resolve_codec_directory(tmp_path, monkeypatch) -> None:
    from vllm_omni.model_executor.models.zonos3_small import codec_decoder

    monkeypatch.delenv("ZONOS3_CODEC_PATH", raising=False)
    model_dir = tmp_path / "model"
    (model_dir / "zonos3").mkdir(parents=True)
    (model_dir / "zonos3" / codec_decoder.DECODER_FILE).write_bytes(b"")
    assert codec_decoder.resolve_codec_directory(model_dir) == model_dir / "zonos3"

    hf_only = tmp_path / "hf_only"
    hf_only.mkdir()
    (hf_only / "model.safetensors").write_bytes(b"")
    (hf_only / "config.json").write_text("{}", encoding="utf-8")
    dl_dir = tmp_path / "downloaded"
    dl_dir.mkdir()
    (dl_dir / codec_decoder.DECODER_FILE).write_bytes(b"")

    class _FakeApi:
        def snapshot_download(self, **kwargs):
            return str(dl_dir)

    monkeypatch.setattr(codec_decoder, "try_to_load_from_cache", lambda *a, **kw: None)
    monkeypatch.setattr("vllm_omni.transformers_utils.repo_utils.hf_api", lambda: _FakeApi())
    assert codec_decoder.resolve_codec_directory(hf_only) == dl_dir


def test_multimodal_processor_uses_refcomp_x_asr() -> None:
    from vllm_omni.model_executor.models.zonos3_small.processing import Zonos3SmallMultiModalProcessor

    class _FakeInfo:
        def __init__(self, hf_cfg: Zonos3SmallConfig) -> None:
            self._cfg = hf_cfg

        def get_hf_config(self) -> Zonos3SmallConfig:
            return self._cfg

    class _FakeMMKwargs:
        def __init__(self, num_samples: int) -> None:
            self._num_samples = num_samples

        def __contains__(self, key: object) -> bool:
            return key == "audio"

        def get_data(self) -> dict[str, torch.Tensor]:
            return {"audio_num_samples": torch.tensor([self._num_samples])}

    mm_kwargs = _FakeMMKwargs(2940 * 12)
    proc_rl = Zonos3SmallMultiModalProcessor.__new__(Zonos3SmallMultiModalProcessor)
    proc_rl.info = _FakeInfo(Zonos3SmallConfig(refcomp_x_asr=4))
    updates_rl = proc_rl._get_prompt_updates(
        mm_items={},
        hf_processor_mm_kwargs={},
        out_mm_kwargs=mm_kwargs,
    )
    assert len(updates_rl[0].replacement(0).full) == 3

    proc_legacy = Zonos3SmallMultiModalProcessor.__new__(Zonos3SmallMultiModalProcessor)
    proc_legacy.info = _FakeInfo(Zonos3SmallConfig(refcomp_x=8))
    updates_legacy = proc_legacy._get_prompt_updates(
        mm_items={},
        hf_processor_mm_kwargs={},
        out_mm_kwargs=mm_kwargs,
    )
    assert len(updates_legacy[0].replacement(0).full) == 2


def test_biased_logits_router_handles_nonfinite_logits() -> None:
    from vllm_omni.model_executor.models.haru.router import fused_biased_logits_topk_softmax

    num_experts, top_k = 32, 8
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for device in devices:
        bias = torch.zeros(num_experts, dtype=torch.float32, device=device)
        for fill_val in (float("nan"), float("-inf"), float("inf")):
            logits = torch.full((4, num_experts), fill_val, dtype=torch.float32, device=device)
            _, ids = fused_biased_logits_topk_softmax(logits, bias, top_k, indices_type=torch.int32)
            assert ids.shape == (4, top_k)
            for row in ids.tolist():
                assert len(set(row)) == top_k
                assert all(0 <= eid < num_experts for eid in row)


def test_backbone_load_weights_fuses_router_and_biases(monkeypatch: pytest.MonkeyPatch) -> None:
    from torch import nn

    from vllm_omni.model_executor.models.zonos3_small import backbone as backbone_mod

    monkeypatch.setattr(backbone_mod, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(backbone_mod, "get_tensor_model_parallel_world_size", lambda: 1)

    class _DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = Zonos3SmallConfig(hidden_size=8, moe_latent_size=4, num_experts=3)
            self.layers = nn.ModuleList([nn.Module()])
            self.layers[0].mlp = nn.Module()
            self.layers[0].mlp.fc1_router_proj = nn.Module()
            self.layers[0].mlp.fc1_router_proj.weight = nn.Parameter(torch.zeros(7, 8))
            self.layers[0].mlp.register_buffer("expert_bias", torch.zeros(3))
            self.layers[0].self_attn = nn.Module()
            self.layers[0].self_attn.temperature = nn.Parameter(torch.zeros(4))

    dummy = _DummyBackbone()
    fc1 = torch.arange(32, dtype=torch.float32).reshape(4, 8)
    gate = torch.ones(3, 8, dtype=torch.float32) * 2.0
    norm = torch.arange(1, 9, dtype=torch.float32)
    bal = torch.tensor([0.25, -0.5, 1.0])
    temp = torch.tensor([1.0, 2.0, 3.0, 4.0])

    loaded = backbone_mod.Zonos3Backbone.load_backbone_weights(
        dummy,  # type: ignore[arg-type]
        [
            ("model.layers.0.mlp.gate.balancing_biases", bal),
            ("model.layers.0.mlp.fc1_latent_proj.weight", fc1),
            ("model.layers.0.mlp.gate.weight", gate),
            ("model.layers.0.mlp.gate.norm.weight", norm),
            ("model.layers.0.self_attn.temperature", temp),
        ],
    )
    assert "layers.0.mlp.expert_bias" in loaded
    assert "layers.0.mlp.fc1_router_proj.weight" in loaded
    assert "layers.0.self_attn.temperature" in loaded
    assert torch.allclose(dummy.layers[0].mlp.expert_bias, -bal)
    expected_fused = torch.cat((fc1, gate * norm[None, :]), dim=0)
    assert torch.allclose(dummy.layers[0].mlp.fc1_router_proj.weight, expected_fused)
    assert torch.allclose(dummy.layers[0].self_attn.temperature, temp)
