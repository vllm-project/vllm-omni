# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for SOV-Omni-1-Mini support in vLLM-Omni."""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pytest
import torch

from vllm_omni.config.config_factory import StageConfigFactory
from vllm_omni.config.omni_config import VllmOmniConfig
from vllm_omni.config.pipeline_registry import OMNI_PIPELINES, resolve_pipeline_config
from vllm_omni.config.stage_config import _DEPLOY_DIR, load_deploy_config
from vllm_omni.model_executor.models.registry import _OMNI_MODELS, OmniModelRegistry
from vllm_omni.model_executor.models.sov_omni.pipeline import SOV_OMNI_PIPELINE

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass
class _StubAudioTower:
    dtype: torch.dtype
    max_context_length: int


@dataclass
class _StubSubConfig:
    model_type: str


@dataclass
class _StubUltravoxConfig:
    model_type: str
    architectures: list[str]
    text_config: _StubSubConfig | dict[str, str]
    audio_config: _StubSubConfig | dict[str, str]


def test_pipeline_registered_and_resolved():
    assert "ultravox" in OMNI_PIPELINES
    assert "sov_omni" in OMNI_PIPELINES
    resolved = resolve_pipeline_config("ultravox")
    assert resolved is SOV_OMNI_PIPELINE
    assert resolve_pipeline_config("sov_omni") is SOV_OMNI_PIPELINE
    assert resolved.model_arch == "SovOmniForConditionalGeneration"
    assert len(resolved.stages) == 1
    stage = resolved.stages[0]
    assert stage.final_output is True
    assert stage.final_output_type == "text"
    assert stage.requires_multimodal_data is True
    assert stage.supports_native_mrv2_data_plane is True

    # Conditional resolver matches Gemma 4 + Whisper Ultravox models only.
    gemma4_cfg = _StubUltravoxConfig(
        model_type="ultravox",
        architectures=["UltravoxModel"],
        text_config=_StubSubConfig(model_type="gemma4_text"),
        audio_config=_StubSubConfig(model_type="whisper"),
    )
    assert resolve_pipeline_config("ultravox", gemma4_cfg) is SOV_OMNI_PIPELINE

    gemma4_dict_cfg = _StubUltravoxConfig(
        model_type="ultravox",
        architectures=["UltravoxModel"],
        text_config={"model_type": "gemma4_text"},
        audio_config={"model_type": "whisper"},
    )
    assert resolve_pipeline_config("ultravox", gemma4_dict_cfg) is SOV_OMNI_PIPELINE

    # Standard Llama-backbone Ultravox or non-Whisper audio encoder must NOT be hijacked.
    llama_cfg = _StubUltravoxConfig(
        model_type="ultravox",
        architectures=["UltravoxModel"],
        text_config=_StubSubConfig(model_type="llama"),
        audio_config=_StubSubConfig(model_type="whisper"),
    )
    assert resolve_pipeline_config("ultravox", llama_cfg) is None

    non_whisper_cfg = _StubUltravoxConfig(
        model_type="ultravox",
        architectures=["UltravoxModel"],
        text_config=_StubSubConfig(model_type="gemma4_text"),
        audio_config=_StubSubConfig(model_type="hubert"),
    )
    assert resolve_pipeline_config("ultravox", non_whisper_cfg) is None


@pytest.mark.parametrize(
    "deploy_name",
    ["sov_omni.yaml", "sov_omni_fp8.yaml", "sov_omni_tp2_fp8.yaml", "sov_omni_dp4_fp8.yaml"],
)
def test_deploy_configs_valid(deploy_name: str):
    deploy_path = _DEPLOY_DIR / deploy_name
    deploy = load_deploy_config(deploy_path)
    assert deploy.pipeline == "ultravox"
    omni_cfg = VllmOmniConfig.from_pipeline_config(SOV_OMNI_PIPELINE, deploy_config_path=str(deploy_path))
    assert len(omni_cfg.stage_configs) == 1
    stage0 = omni_cfg.stage_by_id(0)
    assert stage0.model_config.model_arch == "SovOmniForConditionalGeneration"
    assert stage0.model_config.trust_remote_code is True
    assert stage0.model_config.mm_processor_cache_type == "shm"
    assert stage0.model_config.media_io_kwargs == {"audio": {"audio_backend": "soundfile"}}
    assert stage0.scheduler_config.async_scheduling is False


def test_stage_config_factory_discovers_sov_omni_dir(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "model_type": "ultravox",
                "architectures": ["UltravoxModel"],
                "audio_token_index": 258881,
                "stack_factor": 8,
                "text_config": {"model_type": "gemma4_text"},
                "audio_config": {"model_type": "whisper"},
            }
        ),
        encoding="utf-8",
    )
    pipeline = StageConfigFactory.get_pipeline_config(str(tmp_path), trust_remote_code=False)
    assert pipeline is SOV_OMNI_PIPELINE


def test_stage_config_factory_does_not_hijack_llama_ultravox(monkeypatch):
    llama_cfg = _StubUltravoxConfig(
        model_type="ultravox",
        architectures=["UltravoxModel"],
        text_config=_StubSubConfig(model_type="llama"),
        audio_config=_StubSubConfig(model_type="whisper"),
    )
    monkeypatch.setattr(StageConfigFactory, "get_hf_config", classmethod(lambda cls, *args, **kwargs: llama_cfg))
    monkeypatch.setattr(
        StageConfigFactory, "try_infer_model_type", classmethod(lambda cls, *args, **kwargs: "ultravox")
    )
    assert StageConfigFactory.get_pipeline_config("fake/llama-ultravox", trust_remote_code=False) is None


def test_model_registered_in_omni_registry():
    assert "SovOmniForConditionalGeneration" in _OMNI_MODELS
    assert "SovOmniForConditionalGeneration" in OmniModelRegistry.get_supported_archs()


def test_processor_keeps_audio_token_len_on_cpu():
    from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import SovOmniMultiModalProcessor

    proc = object.__new__(SovOmniMultiModalProcessor)
    fields = proc._get_mm_fields_config({"audio_num_chunks": torch.tensor([1, 2])}, {})
    assert fields["audio_token_len"].field.keep_on_cpu is True
    assert fields["audio_lens"].field.keep_on_cpu is True
    assert fields["audio_num_chunks"].field.keep_on_cpu is True


def test_zero_sync_audio_slicing_matches_mask_slicing():
    from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import SovOmniForConditionalGeneration

    embeddings = torch.randn(4, 16, 8)
    audio_token_len = torch.tensor([5, 16, 3, 10], dtype=torch.long)
    audio_num_chunks = torch.tensor([1, 2, 1], dtype=torch.long)

    # Upstream reference behavior
    indices = torch.arange(embeddings.shape[1]).expand(embeddings.shape[0], -1)
    mask = indices < audio_token_len[:, None]
    flat = embeddings[mask]
    embed_lens = [c.sum().item() for c in audio_token_len.split(audio_num_chunks.tolist())]
    ref = flat.split(embed_lens)

    # Optimized zero-sync behavior
    dummy = object.__new__(SovOmniForConditionalGeneration)
    dummy.pad_audio_to_max_context = False
    dummy.audio_tower = _StubAudioTower(dtype=torch.float32, max_context_length=3000)
    dummy.multi_modal_projector = None
    dummy._audio_features_to_embeddings = lambda _features, _lens, _tok_lens: embeddings

    out = dummy._process_audio_input(
        {
            "type": "audio_features",
            "data": torch.zeros(4, 128, 3000),
            "lens": torch.full((4,), 3000, dtype=torch.long),
            "token_len": audio_token_len,
            "num_chunks": audio_num_chunks,
        }
    )

    assert len(out) == len(ref) == 3
    for a, b in zip(out, ref):
        assert torch.equal(a, b)


def test_compact_mel_pad_to_max_context_and_no_state_leak(monkeypatch):
    from vllm.model_executor.models.ultravox import UltravoxModel

    from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import SovOmniForConditionalGeneration

    # 1. pad_audio_to_max_context=True must still expand compact mel with exact fill_val (not 0.0).
    dummy = object.__new__(SovOmniForConditionalGeneration)
    dummy.pad_audio_to_max_context = True
    dummy._use_audio_cudagraph = False
    dummy._audio_cudagraph_failed = False
    dummy.audio_tower = _StubAudioTower(dtype=torch.float32, max_context_length=16)
    dummy.multi_modal_projector = None
    dummy._current_pad_fill = torch.tensor([-1.5], dtype=torch.float32)

    captured_features: list[torch.Tensor] = []

    def _capture_embed(features: torch.Tensor, _lens: torch.Tensor, _tok_lens: torch.Tensor) -> torch.Tensor:
        captured_features.append(features.clone())
        return torch.ones((features.shape[0], 4, 8), dtype=features.dtype)

    dummy._audio_features_to_embeddings = _capture_embed
    active = torch.full((1, 4, 6), 0.25, dtype=torch.float32)
    out = dummy._process_audio_input(
        {
            "type": "audio_features",
            "data": active,
            "lens": torch.tensor([16], dtype=torch.long),
            "token_len": torch.tensor([2], dtype=torch.long),
            "num_chunks": torch.tensor([1], dtype=torch.long),
        }
    )
    assert len(out) == 1
    assert out[0].shape == (2, 8)
    assert len(captured_features) == 1
    assert captured_features[0].shape == (1, 4, 16)
    assert torch.all(captured_features[0][0, :, :6] == 0.25)
    assert torch.all(captured_features[0][0, :, 6:] == -1.5)
    assert dummy._current_pad_fill is None

    # 2. Failed or None validation in _parse_and_validate_audio_input must never leak _current_pad_fill.
    dummy._current_pad_fill = torch.tensor([-1.25])
    monkeypatch.setattr(UltravoxModel, "_parse_and_validate_audio_input", lambda self, **kwargs: None)
    assert dummy._parse_and_validate_audio_input(audio_pad_fill=torch.tensor([-1.5])) is None
    assert dummy._current_pad_fill is None

    dummy._current_pad_fill = torch.tensor([-1.25])

    def _raise_parse(self: object, **_kwargs: object) -> object:
        raise ValueError("invalid audio")

    monkeypatch.setattr(UltravoxModel, "_parse_and_validate_audio_input", _raise_parse)
    with pytest.raises(ValueError, match="invalid audio"):
        dummy._parse_and_validate_audio_input(audio_pad_fill=torch.tensor([-1.5]))
    assert dummy._current_pad_fill is None


def test_fast_whisper_mel_matches_hf_feature_extractor():
    from transformers.models.whisper import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.sov_omni.fast_mel import FastWhisperMelExtractor

    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30)
    fast = FastWhisperMelExtractor(fe)

    rng = np.random.default_rng(42)
    # Include non-multiple-of-160 sample counts (e.g. 16001, 71234) to verify
    # exact ceiling frame-count parity with HF WhisperFeatureExtractor.
    for n_samples in (8000, 16001, 51200, 71234, 203200, 480000):
        wav = rng.standard_normal(n_samples).astype(np.float32) * 0.1
        hf_out = fe(wav, sampling_rate=16000, padding="max_length", return_attention_mask=True, return_tensors="pt")
        ref_mel = hf_out["input_features"][0]
        ref_valid = max(1, int(hf_out["attention_mask"][0].sum().item()))

        fast_mel, fast_valid = fast.extract_chunk(wav, out_dtype=torch.float32)
        assert fast_valid == ref_valid, f"n_samples={n_samples} fast={fast_valid} ref={ref_valid}"
        max_diff = (fast_mel - ref_mel).abs().max().item()
        assert max_diff < 1e-4, f"n_samples={n_samples} max_diff={max_diff}"


def test_fused_projector_ops_match_reference():
    import torch.nn.functional as F

    from vllm_omni.model_executor.models.sov_omni.fused_ops import (
        fused_mul_and_silu_rms_norm,
        fused_pad_stack_rms_norm,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(0)

    x = torch.randn((2, 1500, 1280), device=device, dtype=dtype)
    w1 = torch.randn((1280 * 8,), device=device, dtype=dtype)
    out1 = fused_pad_stack_rms_norm(x, w1, stack_factor=8, eps=1e-6)

    x_pad = F.pad(x, (0, 0, 0, 4)).view(2, 188, 1280 * 8).float()
    ref1 = (x_pad * torch.rsqrt(x_pad.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w1.float()).to(dtype)
    torch.testing.assert_close(out1, ref1, rtol=1e-2, atol=1e-2)

    # Non-contiguous fallback with t_pad == t_in must not raise from .view().
    x_nc = torch.randn((2, 1280, 16), device=device, dtype=dtype).transpose(1, 2)
    assert not x_nc.is_contiguous()
    out1_nc = fused_pad_stack_rms_norm(x_nc, w1, stack_factor=8, eps=1e-6)
    x_nc_ref = x_nc.reshape(2, 2, 1280 * 8).float()
    ref1_nc = (x_nc_ref * torch.rsqrt(x_nc_ref.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w1.float()).to(dtype)
    torch.testing.assert_close(out1_nc, ref1_nc, rtol=1e-2, atol=1e-2)

    y = torch.randn((2, 188, 4096), device=device, dtype=dtype)
    w2 = torch.randn((2048,), device=device, dtype=dtype)
    out2 = fused_mul_and_silu_rms_norm(y, w2, eps=1e-6)

    val, gate = y.float().chunk(2, dim=-1)
    act = val * F.silu(gate)
    ref2 = (act * torch.rsqrt(act.pow(2).mean(dim=-1, keepdim=True) + 1e-6) * w2.float()).to(dtype)
    torch.testing.assert_close(out2, ref2, rtol=1e-2, atol=1e-2)


def test_fused_encoder_and_softcap_ops_match_reference():
    import torch.nn.functional as F

    from vllm_omni.model_executor.models.sov_omni.fused_ops import (
        fused_gelu_transpose_add_pos,
        fused_logit_softcap_,
        fused_residual_layer_norm_,
    )

    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    torch.manual_seed(7)

    # 1. fused_residual_layer_norm_ (in-place residual update)
    x = torch.randn((32, 1280), device=device, dtype=dtype)
    res = torch.randn((32, 1280), device=device, dtype=dtype)
    ref_res = res + x
    w = torch.randn((1280,), device=device, dtype=dtype)
    b = torch.randn((1280,), device=device, dtype=dtype)
    normed, upd_res = fused_residual_layer_norm_(x, res, w, b, eps=1e-5)
    ref_norm = F.layer_norm(ref_res.float(), (1280,), w.float(), b.float(), 1e-5).to(dtype)
    assert upd_res is res
    torch.testing.assert_close(upd_res, ref_res, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(normed, ref_norm, rtol=1e-2, atol=1e-2)

    # 2. fused_gelu_transpose_add_pos
    conv_out = torch.randn((2, 1280, 64), device=device, dtype=dtype)
    pos = torch.randn((64, 1280), device=device, dtype=dtype)
    stem = fused_gelu_transpose_add_pos(conv_out, pos)
    ref_stem = (F.gelu(conv_out.float()).permute(0, 2, 1) + pos.float()).to(dtype).reshape(-1, 1280)
    torch.testing.assert_close(stem, ref_stem, rtol=1e-2, atol=1e-2)

    # 3. fused_logit_softcap_ (contiguous + non-contiguous slice + scale != 1.0)
    logits = torch.randn((4, 262144), device=device, dtype=dtype) * 20.0
    ref_logits = (torch.tanh(logits.float() / 30.0) * 30.0).to(dtype)
    fused_logit_softcap_(logits, soft_cap=30.0, scale=1.0)
    torch.testing.assert_close(logits, ref_logits, rtol=1e-2, atol=1e-2)

    padded = torch.randn((3, 1024), device=device, dtype=dtype) * 15.0
    sliced = padded[:, :768]  # non-contiguous padded-vocab view
    ref_sliced = (torch.tanh((sliced.float() * 0.5) / 30.0) * 30.0).to(dtype)
    fused_logit_softcap_(sliced, soft_cap=30.0, scale=0.5)
    torch.testing.assert_close(sliced, ref_sliced, rtol=1e-2, atol=1e-2)

    # 3D slice with non-contiguous leading dims must safely fall back without .view() crash.
    base3d = torch.randn((2, 4, 64), device=device, dtype=dtype) * 15.0
    sliced3d = base3d[:, :2, :48]
    ref_sliced3d = (torch.tanh((sliced3d.float() * 0.5) / 30.0) * 30.0).to(dtype)
    fused_logit_softcap_(sliced3d, soft_cap=30.0, scale=0.5)
    torch.testing.assert_close(sliced3d, ref_sliced3d, rtol=1e-2, atol=1e-2)


def test_compact_mel_matches_full_mel_bit_identically():
    import numpy as np
    from transformers.models.whisper import WhisperFeatureExtractor

    from vllm_omni.model_executor.models.sov_omni.fast_mel import FastWhisperMelExtractor
    from vllm_omni.model_executor.models.sov_omni.modeling_sov_omni import SovOmniForConditionalGeneration

    fe = WhisperFeatureExtractor(feature_size=128, sampling_rate=16000, hop_length=160, n_fft=400, chunk_length=30)
    ext = FastWhisperMelExtractor(fe)
    rng = np.random.default_rng(123)
    wav_short = rng.standard_normal(int(16000 * 3.7)).astype(np.float32) * 0.2
    wav_med = rng.standard_normal(int(16000 * 6.3)).astype(np.float32) * 0.15

    # Single clip: compact BF16 expanded with fill_val must be bit-identical to full BF16.
    full = ext.extract_batch([wav_short], out_dtype=torch.bfloat16, compact=False)
    comp = ext.extract_batch([wav_short], out_dtype=torch.bfloat16, compact=True)
    assert comp["audio_features"].shape[-1] < 600  # ~6x smaller than 3000
    assert torch.equal(comp["audio_token_len"], full["audio_token_len"])
    reconstructed = torch.empty_like(full["audio_features"])
    t_act = comp["audio_features"].shape[-1]
    reconstructed[:, :, :t_act].copy_(comp["audio_features"])
    reconstructed[:, :, t_act:].fill_(float(comp["audio_pad_fill"][0].item()))
    assert torch.equal(reconstructed, full["audio_features"])

    # Multi-clip batch with mixed active lengths + nested flattening helper.
    full2 = ext.extract_batch([wav_short, wav_med], out_dtype=torch.bfloat16, compact=False)
    comp2 = ext.extract_batch([wav_short, wav_med], out_dtype=torch.bfloat16, compact=True)
    assert comp2["audio_features"].shape[0] == 2
    assert comp2["audio_features"].shape[-1] < 800
    for i in range(2):
        rec = torch.empty((128, 3000), dtype=torch.bfloat16)
        t_a = comp2["audio_features"].shape[-1]
        rec[:, :t_a].copy_(comp2["audio_features"][i])
        rec[:, t_a:].fill_(float(comp2["audio_pad_fill"][i].item()))
        assert torch.equal(rec, full2["audio_features"][i])

    flat = SovOmniForConditionalGeneration._flatten_cpu_scalars([torch.tensor([-1.5, -1.4]), torch.tensor([-1.3])])
    assert len(flat) == 3
    assert abs(flat[2] - (-1.3)) < 1e-6
