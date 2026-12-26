# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit and numerical parity tests for Zonos3-Small."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
from vllm_omni.lora.capability import audit_merged_lora_registries
from vllm_omni.model_executor.models.registry import _OMNI_MODELS
from vllm_omni.model_executor.models.zonos3_small.constants import (
    AUDIO_EOS_TOKEN_ID,
    AUDIO_PAD_TOKEN_ID,
    AUDIO_VOCAB_SIZE,
    BOS_TOKEN_ID,
    EOS_TOKEN_ID,
    NUM_CODEBOOKS,
    SAMPLE_RATE_HZ,
    SAMPLES_PER_FRAME,
    SYSTEM_TOKEN_ID,
    TEXT_VOCAB_SIZE,
    TTS_TOKEN_ID,
    compressed_rows,
)
from vllm_omni.model_executor.models.zonos3_small.processing import (
    ChatTurn,
    Mode,
    Reference,
    Zonos3TextTokenizer,
    build_asr_prompt,
    build_chat_prompt,
    build_generate_prompt,
    build_raw_audio_prompt,
    build_rows,
    build_translate_prompt,
    build_tts_prompt,
    shear,
    text_mask,
)
from vllm_omni.model_executor.models.zonos3_small.reference_encoder import (
    RefcompDequantizer,
    RefcompModule,
    apply_interleaved_rope,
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


def _test_tokenizer() -> Zonos3TextTokenizer:
    def encode(text: str, add_special_tokens: bool = False) -> list[int]:
        return [100 + (ord(c) % 200) for c in text]

    return Zonos3TextTokenizer(SimpleNamespace(encode=encode), bpe_offset=0)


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


def test_delay_shear_round_trip() -> None:
    codes = torch.arange(30, dtype=torch.long).reshape(3, NUM_CODEBOOKS)
    closed = shear(codes, closed=True)
    assert closed.shape == (3 + NUM_CODEBOOKS, NUM_CODEBOOKS)
    assert int(closed[0, 0]) == 0
    assert (closed[0, 1:] == AUDIO_PAD_TOKEN_ID).all()
    assert int(closed[9, 9]) == 9
    for c in range(NUM_CODEBOOKS):
        assert int(closed[3 + c, c]) == AUDIO_EOS_TOKEN_ID

    cb = torch.arange(NUM_CODEBOOKS)
    frames = torch.arange(len(codes))[:, None]
    torch.testing.assert_close(closed[frames + cb, cb], codes)
    torch.testing.assert_close(shear(codes, closed=False), closed[: len(codes)])


def test_all_task_prompt_builders() -> None:
    tok = _test_tokenizer()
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


def test_continue_prefers_audio_codes_to_reference() -> None:
    from vllm_omni.model_executor.models.zonos3_small.model_state import Zonos3ModelState

    state = object.__new__(Zonos3ModelState)
    state.model = SimpleNamespace(config=Zonos3SmallConfig())
    state._tokenizer = _test_tokenizer()
    codes = torch.arange(3 * NUM_CODEBOOKS).view(3, NUM_CODEBOOKS)
    info = {"task": "continue", "audio_codes": codes, "ref_codes": torch.zeros_like(codes)}
    rows, mode, *_, prefix = state._build_request_rows("test", [], info, max_tokens=64)
    assert mode is Mode.AUDIO
    torch.testing.assert_close(prefix, codes)
    torch.testing.assert_close(rows.tokens[2:, :NUM_CODEBOOKS], shear(codes, closed=False))


def test_wave_encoder_only_handles_context() -> None:
    from vllm_omni.model_executor.models.zonos3_small.zonos3_model import Zonos3SmallForConditionalGeneration

    latents = torch.zeros(2, 32)
    codes = torch.zeros(2, NUM_CODEBOOKS, dtype=torch.int16)
    model = Mock()
    model._wave_encoder.encode.return_value = latents
    model._codec_encoder.encode_waveform.return_value = codes
    encode = Zonos3SmallForConditionalGeneration.encode_waveform
    wav = torch.zeros(2 * SAMPLES_PER_FRAME)
    assert encode(model, wav, SAMPLE_RATE_HZ, for_context=True) is latents
    assert encode(model, wav, SAMPLE_RATE_HZ, for_context=False) is codes
    model._wave_encoder = None
    assert encode(model, wav, SAMPLE_RATE_HZ, for_context=True) is codes


@torch.inference_mode()
def test_attnres_block_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    from vllm_omni.model_executor.models.zonos3_small import zonos3_model

    torch.manual_seed(0)

    class Layer(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.input_layernorm = torch.nn.RMSNorm(8)
            self.post_attention_layernorm = torch.nn.RMSNorm(8)
            self.mlp = torch.nn.Identity()

        def forward_mixer(self, positions: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            return x

    config = Zonos3SmallConfig(num_hidden_layers=3, hidden_size=8, block_attnres_block_size=4)
    monkeypatch.setattr(zonos3_model, "Zonos3DecoderLayer", lambda *args, **kwargs: Layer())
    model = zonos3_model.Zonos3Backbone(config, vllm_config=Mock())
    model.depth_queries.normal_()
    bank = torch.empty(4, 2, 8)
    x = torch.randn(2, 8)
    actual = model(torch.arange(2), x, bank)
    blocks: list[torch.Tensor] = []

    def mix(partial: torch.Tensor, idx: int) -> torch.Tensor:
        src = torch.stack([*blocks, partial], dim=1)
        scores = (F.rms_norm(src, (8,), eps=config.rms_norm_eps) * model.depth_queries[idx]).sum(-1)
        return F.rms_norm((scores.softmax(1).unsqueeze(-1) * src).sum(1), (8,), eps=config.rms_norm_eps)

    for i in range(3):
        attn = mix(x, 2 * i)
        if i % 2 == 0:
            blocks.append(x)
            x = attn
        else:
            x = x + attn
        x = x + mix(x, 2 * i + 1)
    torch.testing.assert_close(bank[:2], torch.stack(blocks, dim=1))
    torch.testing.assert_close(actual, mix(x, -1))


def test_qk_norm_rope_parity() -> None:
    from vllm_omni.model_executor.models.zonos3_small.zonos3_model import qk_norm_rope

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


@pytest.mark.parametrize("filtered", [False, True])
def test_sampling_masking_and_determinism(filtered: bool) -> None:
    torch.manual_seed(42)
    bsz, d = 3, 32
    device = "cuda" if torch.cuda.is_available() else "cpu"
    h = torch.randn(bsz, d, device=device)
    audio_w = torch.randn(NUM_CODEBOOKS * AUDIO_VOCAB_SIZE, d, device=device) * 0.1
    text_w = torch.randn(TEXT_VOCAB_SIZE, d, device=device) * 0.1
    force = torch.full((bsz, NUM_CODEBOOKS), -1, dtype=torch.long, device=device)
    force[0, 0] = 123
    allow_eoa = torch.zeros((bsz, NUM_CODEBOOKS), dtype=torch.bool, device=device)
    allow_eoa[1, 0] = True
    params = dict(
        temperature=torch.tensor([0.8, 0.0, 1.0], device=device),
        top_k=torch.tensor([32, -1, 64] if filtered else [-1] * bsz, device=device),
        top_p=torch.tensor([0.9, 1.0, 0.95] if filtered else [1.0] * bsz, device=device),
        seeds=torch.tensor([7, 8, 9], device=device),
        step_counters=torch.tensor([0, 1, 2], device=device),
        use_gumbel=not filtered,
    )
    codes = sample_audio_rows(h, audio_w, force_codes=force, allow_eoa=allow_eoa, **params)
    assert torch.equal(codes, sample_audio_rows(h, audio_w, force_codes=force, allow_eoa=allow_eoa, **params))
    assert int(codes[0, 0]) == 123
    assert not bool((codes == AUDIO_PAD_TOKEN_ID).any())
    assert not bool((codes[~allow_eoa] == AUDIO_EOS_TOKEN_ID).any())

    plain_mask = text_mask("PLAIN").to(device).expand(bsz, -1)
    tokens = sample_text_tokens(h, text_w, allowed_mask=plain_mask, **params)
    assert torch.equal(tokens, sample_text_tokens(h, text_w, allowed_mask=plain_mask, **params))
    assert plain_mask.gather(1, tokens[:, None]).all()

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
    deq = mod.dequantizer
    packed = deq.latents(torch.cat((seg1, seg2)), torch.tensor([0, 5, 8]))
    separate = [deq.decode(seg.T.unsqueeze(0))[0].T for seg in (seg1, seg2)]
    torch.testing.assert_close(packed, torch.cat(separate))
    history = torch.zeros(2, 2, 16, 4)
    chunks = [deq.decode(chunk.T.unsqueeze(0), history, torch.tensor([1])) for chunk in seg1.split(2)]
    torch.testing.assert_close(torch.cat(chunks, dim=-1)[0].T, separate[0])
    assert not history[:, 0].any()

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

    from vllm_omni.model_executor.models.zonos3_small.reference_encoder import WAVE_ENCODER_FILE, load_wave_encoder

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

    tok = _test_tokenizer()
    asr_p = build_asr_prompt(tok, lat, x_user=4)
    asr_rows = build_rows(asr_p.ops)
    assert len(asr_rows.ctx) == 1 and asr_rows.ctx[0].x == 4 and asr_rows.ctx[0].rows == 1


@pytest.mark.parametrize("prefix_len", [0, 3, 14])
def test_continue_prefix_controls(prefix_len: int) -> None:
    from vllm_omni.model_executor.models.zonos3_small.sampling import (
        build_prefix_force_table,
        compute_audio_step_controls,
    )

    cb = torch.arange(NUM_CODEBOOKS)
    max_frames = 12
    prefix = torch.arange(prefix_len * NUM_CODEBOOKS, dtype=torch.int32).reshape(NUM_CODEBOOKS, prefix_len).T
    table = build_prefix_force_table(prefix)
    for step in range(max_frames + 2):
        _, force, allow = compute_audio_step_controls(
            cb,
            torch.tensor([step]),
            torch.tensor([-1]),
            torch.tensor([max_frames]),
            torch.tensor([bool(prefix_len)]),
            table.unsqueeze(0),
        )
        expected = torch.full_like(cb, -1)
        for c in range(NUM_CODEBOOKS):
            frame = prefix_len + step - c
            if 0 <= frame < prefix_len:
                expected[c] = prefix[frame, c]
        if step == max_frames:
            expected[0] = AUDIO_EOS_TOKEN_ID
        torch.testing.assert_close(force[0], expected)
        torch.testing.assert_close(allow[0], step - cb >= (0 if prefix_len else 1))


def test_resolve_codec_directory(tmp_path, monkeypatch) -> None:
    from vllm_omni.model_executor.models.zonos3_small import audio_tokenizer

    monkeypatch.delenv("ZONOS3_CODEC_PATH", raising=False)
    model_dir = tmp_path / "model"
    (model_dir / "zonos3").mkdir(parents=True)
    (model_dir / "zonos3" / audio_tokenizer.DECODER_FILE).write_bytes(b"")
    assert audio_tokenizer.resolve_codec_directory(model_dir) == model_dir / "zonos3"

    hf_only = tmp_path / "hf_only"
    hf_only.mkdir()
    (hf_only / "model.safetensors").write_bytes(b"")
    (hf_only / "config.json").write_text("{}", encoding="utf-8")
    dl_dir = tmp_path / "downloaded"
    dl_dir.mkdir()
    (dl_dir / audio_tokenizer.DECODER_FILE).write_bytes(b"")

    class _FakeApi:
        def snapshot_download(self, **kwargs):
            return str(dl_dir)

    monkeypatch.setattr(audio_tokenizer, "try_to_load_from_cache", lambda *a, **kw: None)
    monkeypatch.setattr("vllm_omni.transformers_utils.repo_utils.hf_api", lambda: _FakeApi())
    assert audio_tokenizer.resolve_codec_directory(hf_only) == dl_dir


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

    from vllm_omni.model_executor.models.zonos3_small import zonos3_model

    monkeypatch.setattr(zonos3_model, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(zonos3_model, "get_tensor_model_parallel_world_size", lambda: 1)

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

    loaded = zonos3_model.Zonos3Backbone.load_backbone_weights(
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
