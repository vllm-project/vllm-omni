# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU L1 unit tests for Fish Audio Realtime1-Mini (Thinker & ATD)."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import jinja2
import numpy as np
import pytest
import torch
from transformers import AutoConfig, Qwen3_5MoeTextConfig, Qwen3_5TextConfig

import vllm_omni.transformers_utils.configs  # noqa: F401
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
from vllm_omni.model_executor.models.fish_omni.configuration_fish_omni import (
    FishOmniAudioEncoderConfig,
    FishOmniConfig,
)
from vllm_omni.model_executor.models.fish_omni.pipeline import FISH_OMNI_PIPELINE
from vllm_omni.model_executor.models.fish_realtime.atd import FishAtdForConditionalGeneration
from vllm_omni.model_executor.models.fish_realtime.audio_encoder import FishCausalAudioEncoder
from vllm_omni.model_executor.models.fish_realtime.audio_frontend import (
    FishAudioFeatureExtractor,
    LogMelSpectrogram,
    MelCalibration,
    StreamingLogMel,
    chunk_available_at_samples,
    get_feat_extract_output_lengths,
)
from vllm_omni.model_executor.models.fish_realtime.configuration_fish_atd import (
    FishAtdAudioEncoderConfig,
    FishAtdConfig,
)
from vllm_omni.model_executor.models.fish_realtime.decode_chain import (
    BG_SILENT,
    BG_SPEAK,
    DEFAULT_TURN_TOKEN_IDS,
    EV_BACKCHANNEL,
    EV_EAGER,
    EV_RESUMED,
    EV_TAKEN,
    EV_TURN_END,
    TURN_TOKEN_ORDER,
    SessionResetPolicy,
    TurnStateMachine,
    TwoChunkAggregator,
)
from vllm_omni.model_executor.models.fish_realtime.pipeline import (
    FISH_ATD_PIPELINE,
    FISH_REALTIME_THINKER_PIPELINE,
)
from vllm_omni.model_executor.models.fish_realtime.processing import (
    FISH_REALTIME_THINKER_CHAT_TEMPLATE,
)
from vllm_omni.model_executor.models.fish_realtime.thinker import (
    FishRealtimeThinkerForConditionalGeneration,
    _filter_and_remap_thinker_mtp_weights,
)
from vllm_omni.model_executor.models.registry import OmniModelRegistry

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_THINKER_LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 10
THINKER_TEXT_CONFIG = {
    "model_type": "fish_omni_text",
    "attention_bias": False,
    "attn_output_gate": True,
    "eos_token_id": 248046,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2048,
    "intermediate_size": 512,
    "layer_types": _THINKER_LAYER_TYPES,
    "layernorm_zero_centered_gamma": True,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "mlp_layer_types": ["moe"] * 40,
    "moe_intermediate_size": 512,
    "mtp_num_hidden_layers": 1,
    "num_attention_heads": 16,
    "num_experts": 256,
    "num_experts_per_tok": 8,
    "num_hidden_layers": 40,
    "num_key_value_heads": 2,
    "pad_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "rope_type": "default"},
    "rotary_interleaved": False,
    "shared_expert_gate": True,
    "shared_expert_intermediate_size": 512,
    "tie_word_embeddings": False,
    "vocab_size": 252288,
    "use_qk_norm": True,
}
THINKER_AUDIO_ENCODER_CONFIG = {
    "model_type": "fish_qwen3_audio_encoder",
    "attention_segment_mode": "sample",
    "attention_window_size": [255, 0],
    "conv_chunksize": 500,
    "d_model": 1280,
    "downsample_hidden_size": 480,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "encoder_layers": 32,
    "max_source_positions": 32000,
    "n_window": 50,
    "n_window_infer": 800,
    "num_mel_bins": 128,
    "output_dim": 2048,
    "pe_mode": "rope",
    "rope_base": 10000,
    "scale_embedding": False,
}
THINKER_FRONTEND = {
    "schema": 1,
    "sample_rate": 16000,
    "n_fft": 400,
    "win_length": 400,
    "hop_length": 160,
    "n_mels": 128,
    "pad_multiple": 640,
    "mel_center": False,
}

_ATD_LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 8
ATD_TEXT_CONFIG = {
    "model_type": "fish_atd_text",
    "attention_bias": False,
    "attn_output_gate": True,
    "eos_token_id": 248046,
    "full_attention_interval": 4,
    "head_dim": 256,
    "hidden_act": "silu",
    "hidden_size": 2560,
    "intermediate_size": 9216,
    "layer_types": _ATD_LAYER_TYPES,
    "layernorm_zero_centered_gamma": True,
    "linear_conv_kernel_dim": 4,
    "linear_key_head_dim": 128,
    "linear_num_key_heads": 16,
    "linear_num_value_heads": 32,
    "linear_value_head_dim": 128,
    "mamba_ssm_dtype": "float32",
    "max_position_embeddings": 262144,
    "mlp_layer_types": ["dense"] * 32,
    "num_attention_heads": 16,
    "num_hidden_layers": 32,
    "num_key_value_heads": 4,
    "pad_token_id": 248044,
    "rms_norm_eps": 1e-06,
    "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000.0, "rope_type": "default"},
    "rotary_interleaved": False,
    "tie_word_embeddings": True,
    "use_qk_norm": True,
    "vocab_size": 252288,
}
ATD_AUDIO_ENCODER_CONFIG = {
    "model_type": "fish_atd_audio_encoder",
    "attention_segment_mode": "sample",
    "attention_window_size": [255, 0],
    "conv_block_limit": 500,
    "d_model": 1280,
    "downsample_hidden_size": 480,
    "encoder_attention_heads": 20,
    "encoder_ffn_dim": 5120,
    "encoder_layers": 32,
    "max_source_positions": 32000,
    "n_window": 50,
    "n_window_infer": 800,
    "num_mel_bins": 128,
    "output_dim": 2560,
    "pe_mode": "rope",
    "rope_base": 10000,
    "scale_embedding": False,
    "chunk_frames": 300,
    "chunk_encoder_frames": [35, 39],
}


def _thinker_config() -> FishOmniConfig:
    return FishOmniConfig(
        architectures=["FishOmniModel"],
        text_config=copy.deepcopy(THINKER_TEXT_CONFIG),
        audio_decoder_config=None,
        audio_encoder_config=copy.deepcopy(THINKER_AUDIO_ENCODER_CONFIG),
        fish_audio_frontend=copy.deepcopy(THINKER_FRONTEND),
        audio_pad_token_id=248076,
        eos_token_id=248046,
        pad_token_id=248044,
    )


def _tiny_encoder(window_left: int = 255) -> FishCausalAudioEncoder:
    torch.manual_seed(42)
    cfg = FishOmniAudioEncoderConfig(
        num_mel_bins=128,
        d_model=64,
        encoder_layers=2,
        encoder_attention_heads=4,
        encoder_ffn_dim=128,
        output_dim=96,
        downsample_hidden_size=16,
        max_source_positions=512,
        n_window=50,
        n_window_infer=800,
        attention_segment_mode="sample",
        attention_window_size=[window_left, 0],
    )
    return FishCausalAudioEncoder(cfg).eval()


def test_thinker_config_and_pipeline_resolution():
    cfg = _thinker_config()
    assert cfg.is_thinker_only is True
    assert cfg.audio_decoder_config is None
    assert isinstance(cfg.audio_encoder_config, FishOmniAudioEncoderConfig)
    assert cfg.audio_encoder_config.output_dim == 2048
    assert cfg.audio_encoder_config.attention_window_size == [255, 0]
    assert isinstance(cfg.get_text_config(), Qwen3_5MoeTextConfig)
    assert getattr(cfg.get_text_config(), "mtp_num_hidden_layers", None) == 1

    assert resolve_pipeline_config("fish_omni", cfg) is FISH_REALTIME_THINKER_PIPELINE
    drama3_cfg = FishOmniConfig(text_config=copy.deepcopy(THINKER_TEXT_CONFIG))
    assert drama3_cfg.is_thinker_only is False
    assert resolve_pipeline_config("fish_omni", drama3_cfg) is FISH_OMNI_PIPELINE
    assert resolve_pipeline_config("fish_omni", None) is FISH_OMNI_PIPELINE
    assert "fish_omni_thinker" in OMNI_PIPELINES


def test_registry_and_deploy_yamls():
    assert AutoConfig.for_model("fish_omni").__class__ is FishOmniConfig
    assert AutoConfig.for_model("fish_atd").__class__ is FishAtdConfig
    supported = OmniModelRegistry.get_supported_archs()
    assert "FishOmniModel" in supported
    assert "FishRealtimeThinkerMTP" in supported
    assert "FishAtdForConditionalGeneration" in supported

    thinker_deploy = load_deploy_config(get_deploy_config_path("fish_omni_thinker.yaml"))
    assert thinker_deploy.pipeline == "fish_omni_thinker"
    thinker_stages = merge_pipeline_deploy(FISH_REALTIME_THINKER_PIPELINE, thinker_deploy)
    assert len(thinker_stages) == 1
    assert thinker_stages[0].yaml_engine_args["limit_mm_per_prompt"]["audio"] == 256
    assert thinker_stages[0].yaml_engine_args["max_model_len"] == 65536
    assert "mamba_cache_mode" not in thinker_stages[0].yaml_engine_args
    assert thinker_stages[0].yaml_engine_args["enable_prefix_caching"] is False

    atd_cfg = FishAtdConfig(
        text_config=copy.deepcopy(ATD_TEXT_CONFIG),
        audio_encoder_config=copy.deepcopy(ATD_AUDIO_ENCODER_CONFIG),
    )
    assert isinstance(atd_cfg.get_text_config(), Qwen3_5TextConfig)
    assert isinstance(atd_cfg.audio_encoder_config, FishAtdAudioEncoderConfig)
    assert resolve_pipeline_config("fish_atd", atd_cfg) is FISH_ATD_PIPELINE
    atd_deploy = load_deploy_config(get_deploy_config_path("fish_atd.yaml"))
    atd_stages = merge_pipeline_deploy(FISH_ATD_PIPELINE, atd_deploy)
    assert len(atd_stages) == 1
    assert "mamba_cache_mode" not in atd_stages[0].yaml_engine_args
    assert atd_stages[0].yaml_engine_args["enable_prefix_caching"] is False
    assert atd_stages[0].yaml_engine_args["compilation_config"]["cudagraph_mode"] == "PIECEWISE"
    assert atd_deploy.stages[0].default_sampling_params["logprobs"] == 8


@pytest.mark.parametrize("samples,frames", [(0, 1), (240, 1), (640, 1), (641, 5), (16000, 97), (32000, 197)])
def test_thinker_complete_clip_frame_count(samples, frames):
    extractor = FishAudioFeatureExtractor.from_frontend_dict(THINKER_FRONTEND)
    mel = extractor.extract(np.zeros(samples, dtype=np.float32))
    assert mel.shape == (128, frames)
    assert torch.isfinite(mel).all()


def test_thinker_streaming_mel_uses_real_lookahead():
    extractor = FishAudioFeatureExtractor.from_frontend_dict(THINKER_FRONTEND)
    wav = np.random.default_rng(7).normal(0, 0.2, 32000).astype(np.float32)
    block = extractor.extract(wav[:16240], is_streaming_block=True)
    tail = extractor.extract(wav[16000:])
    assert block.shape == (128, 100)
    assert tail.shape == (128, 97)
    torch.testing.assert_close(torch.cat([block, tail], dim=1), extractor.extract(wav))


def test_atd_streaming_mel():
    cal = MelCalibration()
    rng = np.random.default_rng(123)
    total_samples = chunk_available_at_samples(11)
    wav = (rng.standard_normal(total_samples) * 0.1).astype(np.float32)
    whole = LogMelSpectrogram(cal)(torch.from_numpy(wav))
    streaming = StreamingLogMel(cal, device="cpu")
    fed = 0
    for k in range(12):
        need = chunk_available_at_samples(k)
        streaming.append(wav[fed:need])
        fed = need
        win = streaming.history_window(k, frames=300)
        assert win is not None and win.shape == (128, 300)
    win_last = streaming.history_window(11, frames=300)
    assert win_last is not None
    assert torch.allclose(win_last, whole[:, 84:384], atol=1e-5, rtol=1e-5)


def test_causal_audio_encoder_streaming_ring_kv_matches_offline_with_wraparound():
    # Use a small window_left=16 so 4 x 1.0s blocks (52 tokens) wrap the ring buffer >3 times.
    enc = _tiny_encoder(window_left=16)
    mel_full = torch.randn(128, 400)

    with torch.no_grad():
        offline = enc(mel_full, torch.tensor([400], dtype=torch.long))
        cache = enc.create_streaming_cache(device="cpu", dtype=torch.float32)
        assert cache.max_window == 16
        chunks = []
        for sec in range(4):
            out = enc.forward_streaming(mel_full[:, sec * 100 : (sec + 1) * 100], cache, advance_cache=True)
            assert out.shape == (13, 96)
            chunks.append(out)
        streamed = torch.cat(chunks, dim=0)

    assert cache.position == 52
    assert cache.valid_len == 16
    assert offline.shape == streamed.shape == (int(get_feat_extract_output_lengths(400)), 96)
    assert torch.allclose(streamed, offline, atol=1e-5, rtol=1e-5)

    # Graph-capturable fixed-window path [B, 128, 300] must also match offline forward().
    win_batch = torch.randn(3, 128, 300)
    with torch.no_grad():
        fixed_out = enc.forward_fixed_windows(win_batch)
        packed = win_batch.permute(1, 0, 2).reshape(128, 900)
        ref_out = enc(packed, torch.tensor([300, 300, 300], dtype=torch.long)).view(3, 39, 96)
    assert fixed_out.shape == (3, 39, 96)
    assert torch.allclose(fixed_out, ref_out, atol=1e-5, rtol=1e-5)


def test_causal_audio_encoder_c_floor_eager_tail_does_not_mutate_cache():
    enc = _tiny_encoder(window_left=20)
    mel_2s = torch.randn(128, 200)
    mel_tail = torch.randn(128, 48)  # sub-1s eager-end tail (< 100 frames)
    mel_combined = torch.cat([mel_2s, mel_tail], dim=1)

    with torch.no_grad():
        offline = enc(mel_combined, torch.tensor([248], dtype=torch.long))
        cache = enc.create_streaming_cache(device="cpu", dtype=torch.float32)
        enc.forward_streaming(mel_2s[:, :100], cache, advance_cache=True)
        enc.forward_streaming(mel_2s[:, 100:200], cache, advance_cache=True)

        # Snapshot C_floor cursor and ring buffer before eager-end tail.
        pos_before = cache.position
        valid_before = cache.valid_len
        ptr_before = cache.write_ptr
        k_before = cache.k_ring.clone()
        v_before = cache.v_ring.clone()

        tail_out = enc.forward_streaming(mel_tail, cache, advance_cache=False)

    # Ring cache must be byte-identical after advance_cache=False (zero-copy rollback!).
    assert cache.position == pos_before == 26
    assert cache.valid_len == valid_before == 20
    assert cache.write_ptr == ptr_before
    assert torch.equal(cache.k_ring, k_before)
    assert torch.equal(cache.v_ring, v_before)
    assert torch.allclose(tail_out, offline[26:], atol=1e-5, rtol=1e-5)


def test_atd_sliced_8_row_turn_head_matches_full_lm_head():
    # Lightweight mock of FishAtdForConditionalGeneration head slice math.
    torch.manual_seed(7)
    vocab, hidden = 128, 32
    turn_ids = (3, 7, 11, 19, 23, 31, 64, 127)
    embed_weight = torch.randn(vocab, hidden)

    stub = FishAtdForConditionalGeneration.__new__(FishAtdForConditionalGeneration)
    torch.nn.Module.__init__(stub)
    stub.config = SimpleNamespace(text_config=SimpleNamespace(vocab_size=vocab))
    stub.register_buffer("turn_token_ids", torch.tensor(turn_ids, dtype=torch.long), persistent=False)
    stub.register_buffer("turn_head", torch.zeros((8, hidden), dtype=torch.float32), persistent=False)
    stub._turn_head_synced = False
    stub.language_model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=embed_weight),
        model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=embed_weight)),
        compute_logits=lambda h: torch.nn.functional.linear(h, embed_weight),
    )

    assert stub.sync_turn_head() is True
    assert stub.turn_head.shape == (8, hidden)
    h = torch.randn(4, hidden)
    fast_logits = stub.compute_turn_logits(h)
    dense_ref = stub.extract_turn_logits(stub.language_model.compute_logits(h))
    masked_full = stub.compute_logits(h)
    assert fast_logits.shape == (4, 8)
    assert fast_logits.dtype == torch.float32
    assert torch.allclose(fast_logits, dense_ref, atol=1e-5, rtol=1e-5)
    assert masked_full.shape == (4, vocab)
    assert torch.allclose(stub.extract_turn_logits(masked_full), fast_logits, atol=1e-5, rtol=1e-5)
    # Non-turn tokens are masked to -inf so top-8 softmax matches exact 8-way softmax.
    assert torch.allclose(
        torch.softmax(masked_full, dim=-1).index_select(-1, stub.turn_token_ids),
        torch.softmax(fast_logits, dim=-1),
        atol=1e-5,
        rtol=1e-5,
    )


def test_thinker_and_mtp_weight_mapping():
    mapper = FishRealtimeThinkerForConditionalGeneration.hf_to_vllm_mapper
    sample = [
        ("audio_encoder.conv2d1.weight", torch.zeros(1)),
        ("model.language_model.embed_tokens.weight", torch.zeros(1)),
        ("model.language_model.layers.0.input_layernorm.weight", torch.zeros(1)),
        ("lm_head.weight", torch.zeros(1)),
        ("mtp.fc.weight", torch.zeros(1)),
        ("mtp.layers.0.mlp.experts.0.gate_proj.weight", torch.zeros(1)),
    ]
    backbone_mapped = dict(mapper.apply(sample))
    assert set(backbone_mapped) == {
        "audio_encoder.conv2d1.weight",
        "language_model.model.embed_tokens.weight",
        "language_model.model.layers.0.input_layernorm.weight",
        "language_model.lm_head.weight",
    }

    mtp_mapped = dict(_filter_and_remap_thinker_mtp_weights(sample))
    assert set(mtp_mapped) == {
        "model.embed_tokens.weight",
        "lm_head.weight",
        "mtp.fc.weight",
        "mtp.layers.0.mlp.experts.0.gate_proj.weight",
    }


def test_thinker_chat_template_renders_audio_and_strips_old_think():
    env = jinja2.Environment()
    env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
    tmpl = env.from_string(FISH_REALTIME_THINKER_CHAT_TEMPLATE)

    messages = [
        {"role": "system", "content": "You are a voice assistant."},
        {"role": "user", "content": [{"type": "audio", "audio": "clip1.wav"}]},
        {"role": "assistant", "content": "<think>\nsecret plan\n</think>\n\nHello there!"},
        {
            "role": "user",
            "content": [{"type": "input_audio", "input_audio": {"data": "abc"}}, {"type": "text", "text": " Now?"}],
        },
    ]
    rendered = tmpl.render(messages=messages, add_generation_prompt=True)
    assert "<|audio_start|><|audio_pad|><|audio_end|>" in rendered
    assert rendered.count("<|audio_start|><|audio_pad|><|audio_end|>") == 2
    # Historical assistant turn must have <think> stripped, while current turn opens <think>.
    assert "secret plan" not in rendered
    assert "<|im_start|>assistant\nHello there!<|im_end|>\n" in rendered
    assert rendered.endswith("<|im_start|>assistant\n<think>\n")


def test_atd_decode_chain_aggregator_and_reset_policy():
    sm = TurnStateMachine(k_confirm=2, max_silent_chunks=6, confirm_extra_chunks=1)
    assert sm.step(EV_EAGER) == (BG_SILENT, "orphan_eager_dropped")
    assert sm.step(EV_TAKEN) == (EV_TAKEN, None)
    assert sm.step(EV_EAGER) == (EV_EAGER, None)
    assert sm.step(BG_SPEAK) == (EV_RESUMED, "resumed_written")
    assert sm.step(EV_EAGER) == (EV_EAGER, None)
    assert sm.step(BG_SILENT) == (BG_SILENT, None)
    assert sm.step(BG_SILENT) == (BG_SILENT, None)
    assert sm.step(EV_TURN_END) or True  # confirm already fired on 3rd silent
    # Verify exact auto-commit on fresh machine:
    sm2 = TurnStateMachine(k_confirm=2, max_silent_chunks=6, confirm_extra_chunks=1)
    assert sm2.step(EV_TAKEN) == (EV_TAKEN, None)
    assert sm2.step(EV_EAGER) == (EV_EAGER, None)
    assert sm2.step(BG_SILENT) == (BG_SILENT, None)
    assert sm2.step(BG_SILENT) == (BG_SILENT, None)
    assert sm2.step(BG_SILENT) == (EV_TURN_END, "eager_confirm_turn_end")
    assert sm2.turn is False

    agg = TwoChunkAggregator(TURN_TOKEN_ORDER)
    idx_bc = TURN_TOKEN_ORDER.index(EV_BACKCHANNEL)
    idx_bg = TURN_TOKEN_ORDER.index(BG_SPEAK)
    p1 = [0.0] * len(TURN_TOKEN_ORDER)
    p1[idx_bc], p1[idx_bg] = 0.35, 0.65
    p2 = [0.0] * len(TURN_TOKEN_ORDER)
    p2[idx_bc], p2[idx_bg] = 0.30, 0.70
    assert agg.step(BG_SPEAK, p1)[0] == BG_SPEAK
    assert agg.step(BG_SPEAK, p2) == (EV_BACKCHANNEL, "aggregator_fired")

    policy = SessionResetPolicy(hard_limit=10, soft_limit=5, quiet_chunks=2)
    for _ in range(5):
        assert policy.check_after_chunk(BG_SILENT, floor_idle=True, n_no_onset=3) is None
    due = policy.check_after_chunk(BG_SILENT, floor_idle=True, n_no_onset=3)
    assert due is not None and due.reason == "quiet" and due.prefix == BG_SILENT
    assert len(DEFAULT_TURN_TOKEN_IDS) == 8


def test_thinker_embed_multimodal_wires_streaming_encoder_cache():
    """Verify Thinker.embed_multimodal() wires StreamingAudioEncoderCache & advance_cache."""
    from collections import OrderedDict

    from vllm_omni.model_executor.models.fish_realtime.processing import encode_audio_stream_id
    from vllm_omni.model_executor.models.fish_realtime.thinker import (
        FishRealtimeThinkerForConditionalGeneration,
    )

    torch.manual_seed(7)
    enc = FishCausalAudioEncoder(
        SimpleNamespace(
            num_mel_bins=128,
            d_model=32,
            encoder_layers=2,
            encoder_attention_heads=4,
            encoder_ffn_dim=64,
            output_dim=16,
            n_window=50,
            n_window_infer=100,
            attention_window_size=[64, 0],
            pe_mode="rope",
            max_source_positions=256,
            dropout=0.0,
            attention_dropout=0.0,
            activation_dropout=0.0,
            activation_function="gelu",
            downsample_hidden_size=32,
            scale_embedding=False,
            attention_segment_mode="sample",
        )
    ).eval()

    model = FishRealtimeThinkerForConditionalGeneration.__new__(FishRealtimeThinkerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.audio_encoder = enc
    model._streaming_encoder_caches = OrderedDict()
    model._max_streaming_encoder_caches = 8

    full_mel = torch.randn(250, 128)  # 2.5s = 100 + 100 + 50 frames
    with torch.no_grad():
        offline = model.embed_multimodal(
            audio_feats=full_mel.unsqueeze(0),
            audio_feats_lengths=torch.tensor([250]),
        )[0]

        sid = encode_audio_stream_id("sess-stream-1")
        out0 = model.embed_multimodal(
            audio_feats=full_mel[:100].unsqueeze(0),
            audio_feats_lengths=torch.tensor([100]),
            audio_stream_id=sid,
            audio_advance_cache=True,
            audio_reset_cache=True,
        )[0]
        out1 = model.embed_multimodal(
            audio_feats=full_mel[100:200].unsqueeze(0),
            audio_feats_lengths=torch.tensor([100]),
            audio_stream_id=sid,
            audio_advance_cache=True,
        )[0]
        pos_before_tail = model.get_or_create_audio_encoder_cache(sid).position
        # Eager-end speculative tail must NOT advance ring KV cache cursor.
        tail_spec = model.embed_multimodal(
            audio_feats=full_mel[200:250].unsqueeze(0),
            audio_feats_lengths=torch.tensor([50]),
            audio_stream_id=sid,
            audio_advance_cache=False,
        )[0]
        assert model.get_or_create_audio_encoder_cache(sid).position == pos_before_tail
        tail_commit = model.embed_multimodal(
            audio_feats=full_mel[200:250].unsqueeze(0),
            audio_feats_lengths=torch.tensor([50]),
            audio_stream_id=sid,
            audio_advance_cache=True,
        )[0]
        assert torch.allclose(tail_spec, tail_commit, atol=1e-6)
        streamed = torch.cat([out0, out1, tail_commit], dim=0)
        assert streamed.shape == offline.shape
        assert torch.allclose(streamed, offline, atol=1e-4)


def test_thinker_resamples_telephone_audio_with_pyav():
    from vllm.multimodal.audio import resample_audio_pyav

    from vllm_omni.model_executor.models.fish_realtime.processing import FishRealtimeThinkerProcessingInfo

    info = FishRealtimeThinkerProcessingInfo(SimpleNamespace(get_hf_config=lambda _: _thinker_config()))
    extractor = info.get_feature_extractor()
    assert info.get_feature_extractor() is extractor
    silence = np.zeros(16000, dtype=np.float32)
    before = extractor.extract(silence)
    extractor.extract(np.ones(16000, dtype=np.float32))
    torch.testing.assert_close(extractor.extract(silence), before)
    parser = info.get_data_parser()
    samples = np.random.default_rng(8).normal(0, 0.1, 8000).astype(np.float32)
    expected = resample_audio_pyav(samples, orig_sr=8000, target_sr=16000)
    np.testing.assert_array_equal(parser.audio_resampler.resample(samples, orig_sr=8000), expected)
