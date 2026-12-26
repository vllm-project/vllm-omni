# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device-agnostic platform hook contracts for audio/speech encoders (#12465)."""

from __future__ import annotations

import sys
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from torch import nn
from vllm.model_executor.models.interfaces import supports_encoder_cudagraph
from vllm.v1.attention.backends.registry import AttentionBackendEnum
from vllm.v1.worker.encoder_cudagraph import BudgetGraphMetadata, EncoderCudaGraphManager

from tests.helpers.mark import hardware_test
from vllm_omni.platforms.interface import OmniPlatform, UnspecifiedOmniPlatform


@pytest.mark.core_model
@pytest.mark.cpu
def test_supports_encoder_graph_capture_default_allowlist():
    assert OmniPlatform.supports_encoder_graph_capture() is True
    assert OmniPlatform.supports_encoder_graph_capture(modality="audio") is True
    assert OmniPlatform.supports_encoder_graph_capture(AttentionBackendEnum.FLASH_ATTN, modality="image") is True
    assert OmniPlatform.supports_encoder_graph_capture(AttentionBackendEnum.ROCM_AITER_FA, modality="image") is True
    assert OmniPlatform.supports_encoder_graph_capture(AttentionBackendEnum.TRITON_ATTN, modality="image") is True
    assert OmniPlatform.supports_encoder_graph_capture(AttentionBackendEnum.TORCH_SDPA, modality="image") is False
    assert OmniPlatform.supports_encoder_graph_capture(None, modality="image") is False


@pytest.mark.core_model
@pytest.mark.cpu
def test_qwen3_omni_encoder_graph_gate_queries_platform(monkeypatch):
    import vllm_omni.model_executor.models.qwen3_omni.vision_encoder_cudagraph as graph_module
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_moe_thinker import (
        Qwen3OmniMoeThinkerForConditionalGeneration,
    )

    monkeypatch.setattr(graph_module, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))

    def _make_model(backend):
        m = object.__new__(Qwen3OmniMoeThinkerForConditionalGeneration)
        nn.Module.__init__(m)
        m.visual = SimpleNamespace(attn_backend=backend)
        m.multimodal_config = SimpleNamespace(
            enable_mm_embeds=False,
            mm_encoder_attn_dtype=None,
            get_limit_per_prompt=lambda modality: 4,
        )
        return m

    m_default = _make_model(AttentionBackendEnum.TORCH_SDPA)
    m_default._enable_image_encoder_cudagraph()
    assert not supports_encoder_cudagraph(m_default)

    monkeypatch.setattr(
        graph_module,
        "current_omni_platform",
        SimpleNamespace(
            supports_encoder_graph_capture=lambda attn_backend=None, modality=None: (
                attn_backend == AttentionBackendEnum.TORCH_SDPA
            )
        ),
    )
    m_oot = _make_model(AttentionBackendEnum.TORCH_SDPA)
    m_oot._enable_image_encoder_cudagraph()
    assert supports_encoder_cudagraph(m_oot)


def _make_vllm_cfg(max_tokens: int = 64, budgets: list[int] | None = None):
    mm = SimpleNamespace(
        enable_mm_embeds=False,
        get_limit_per_prompt=lambda modality: 4 if modality == "audio" else 0,
        mm_encoder_tp_mode="weights",
    )
    return SimpleNamespace(
        model_config=SimpleNamespace(multimodal_config=mm, max_model_len=max_tokens),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=max_tokens),
        compilation_config=SimpleNamespace(
            cudagraph_mm_encoder=True,
            encoder_cudagraph_token_budgets=budgets,
            encoder_cudagraph_max_vision_items_per_batch=0,
            encoder_cudagraph_max_frames_per_batch=None,
            encoder_cudagraph_max_token_budget=5120,
        ),
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
    )


def _attach_cpu_replay(manager: EncoderCudaGraphManager, model, device: torch.device, dtype: torch.dtype):
    for path, budgets in manager.path_token_budgets.items():
        for budget in budgets:
            values = model.prepare_encoder_cudagraph_capture_inputs(
                budget, manager.max_batch_size, manager.max_frames_per_batch, device, dtype, path=path
            ).values
            output = torch.empty_like(model.encoder_cudagraph_forward(values, path=path))

            def replay(values=values, output=output, path=path):
                output.copy_(model.encoder_cudagraph_forward(values, path=path))

            manager.budget_graphs.setdefault(path, {})[budget] = BudgetGraphMetadata(
                token_budget=budget,
                max_batch_size=manager.max_batch_size,
                max_frames_per_batch=manager.max_frames_per_batch,
                graph=SimpleNamespace(replay=replay),
                input_buffers=values,
                output_buffer=output,
            )


class _TinyAudexTower(nn.Module):
    def __init__(self, mel_bins: int = 8, max_source_positions: int = 8, hidden: int = 12):
        super().__init__()
        self.config = SimpleNamespace(num_mel_bins=mel_bins, max_source_positions=max_source_positions)
        self.conv = nn.Conv1d(mel_bins, hidden, kernel_size=3, stride=2, padding=1)
        self.pool = nn.AvgPool1d(kernel_size=2, stride=2)

    def forward(self, input_features: torch.Tensor, return_dict: bool = True):
        x = self.pool(torch.relu(self.conv(input_features))).transpose(1, 2)
        return SimpleNamespace(last_hidden_state=x)


def _build_tiny_audex(monkeypatch, device: torch.device, dtype: torch.dtype = torch.float32):
    import vllm_omni.model_executor.models.audex.audio_encoder_cudagraph as audex_cg
    from vllm_omni.model_executor.models.audex.audex_omni import (
        AudexProjector,
        NemotronDenseAudexForConditionalGeneration,
    )

    monkeypatch.setattr(audex_cg, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    model = object.__new__(NemotronDenseAudexForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(hidden_size=16)
    model.vllm_config = _make_vllm_cfg(max_tokens=32, budgets=[4, 8, 12, 16])
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model.audio_tower = _TinyAudexTower(mel_bins=8, max_source_positions=8, hidden=12).to(device=device, dtype=dtype)
    model.audio_projector = AudexProjector(12, 24, 16).to(device=device, dtype=dtype)
    model._enable_audio_encoder_cudagraph()
    return model


@pytest.mark.core_model
@pytest.mark.cpu
def test_audex_encoder_cudagraph_cpu_parity_and_gate(monkeypatch):
    import vllm_omni.model_executor.models.audex.audio_encoder_cudagraph as audex_cg

    torch.manual_seed(0)
    model = _build_tiny_audex(monkeypatch, torch.device("cpu"))
    assert supports_encoder_cudagraph(model)

    del model.supports_encoder_cudagraph
    monkeypatch.setattr(
        audex_cg,
        "current_omni_platform",
        SimpleNamespace(supports_encoder_graph_capture=lambda **kw: False),
    )
    model._enable_audio_encoder_cudagraph()
    assert not supports_encoder_cudagraph(model)

    monkeypatch.setattr(
        audex_cg,
        "current_omni_platform",
        SimpleNamespace(supports_encoder_graph_capture=lambda **kw: True),
    )
    model._enable_audio_encoder_cudagraph()
    manager = EncoderCudaGraphManager(model.vllm_config, torch.device("cpu"), torch.float32, model)
    _attach_cpu_replay(manager, model, torch.device("cpu"), torch.float32)

    mm_kwargs = {
        "input_features": torch.randn(3, 8, 16),
        "audio_num_clips": torch.tensor([1, 2], dtype=torch.long),
    }
    expected = model.embed_multimodal(**mm_kwargs)
    actual = manager.execute(mm_kwargs)
    assert manager.graph_hits == 2
    assert len(actual) == 2
    assert [t.shape for t in actual] == [(4, 16), (8, 16)]
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref)

    empty = model.select_encoder_cudagraph_items(mm_kwargs, [])
    assert manager.execute(empty) == []


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_audex_encoder_cudagraph_real_cuda_capture_and_replay(monkeypatch):
    torch.manual_seed(7)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = _build_tiny_audex(monkeypatch, device, dtype=dtype).eval()
    manager = EncoderCudaGraphManager(model.vllm_config, device, dtype, model)
    manager.capture(torch.cuda.graph_pool_handle())
    assert manager.is_captured()

    mm_kwargs = {
        "input_features": torch.randn(3, 8, 16, device=device, dtype=torch.float32),
        "audio_num_clips": torch.tensor([2, 1], dtype=torch.long),
    }
    expected = model.embed_multimodal(**mm_kwargs)
    actual = manager.execute(mm_kwargs)
    assert manager.graph_hits == 2
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


class _TinyCovoWhisper(nn.Module):
    def __init__(self, mel_bins: int = 8, max_source_positions: int = 16, hidden: int = 12):
        super().__init__()
        self.conv = nn.Conv1d(mel_bins, hidden, kernel_size=3, stride=2, padding=1)

    def forward(self, audio_features: torch.Tensor):
        return SimpleNamespace(last_hidden_state=torch.relu(self.conv(audio_features)).transpose(1, 2))


def _build_tiny_covo(monkeypatch, device: torch.device, dtype: torch.dtype = torch.float32):
    import vllm_omni.model_executor.models.covo_audio.audio_encoder_cudagraph as covo_cg
    from vllm_omni.model_executor.models.covo_audio.covo_audio_llm import (
        AudioAdapter,
        CovoAudioLLMForConditionalGeneration,
    )

    monkeypatch.setattr(covo_cg, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    model = object.__new__(CovoAudioLLMForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(
        encoder_config=SimpleNamespace(num_mel_bins=8, max_source_positions=16),
        whisper_feats_dim=12,
        adapter_downsample=4,
        llm_config=SimpleNamespace(hidden_size=16),
    )
    model.vllm_config = _make_vllm_cfg(max_tokens=32, budgets=[4, 8, 12])
    model.multimodal_config = model.vllm_config.model_config.multimodal_config
    model.encoder = _TinyCovoWhisper(mel_bins=8, max_source_positions=16, hidden=12).to(device=device, dtype=dtype)
    model.audio_adapter = AudioAdapter(12, 16, downsample=4).to(device=device, dtype=dtype)
    model._enable_audio_encoder_cudagraph()
    return model


@pytest.mark.core_model
@pytest.mark.cpu
def test_covo_audio_encoder_cudagraph_cpu_parity_and_truncation(monkeypatch):
    torch.manual_seed(1)
    model = _build_tiny_covo(monkeypatch, torch.device("cpu"))
    assert supports_encoder_cudagraph(model)
    assert model._full_audio_tokens() == 4

    manager = EncoderCudaGraphManager(model.vllm_config, torch.device("cpu"), torch.float32, model)
    _attach_cpu_replay(manager, model, torch.device("cpu"), torch.float32)

    mm_kwargs = {
        "audio_features": torch.randn(2, 8, 32),
        "audio_num_tokens": torch.tensor([2, 3], dtype=torch.int64),
    }
    specs = model.get_encoder_cudagraph_item_specs(mm_kwargs)
    assert [s.output_tokens for s in specs] == [2, 3]
    assert [s.get_path_output_tokens("default") for s in specs] == [4, 4]

    expected = model.embed_multimodal(**mm_kwargs)
    actual = manager.execute(mm_kwargs)
    assert manager.graph_hits == 2
    assert [t.shape for t in actual] == [(2, 16), (3, 16)]
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref)


@pytest.mark.core_model
@pytest.mark.cpu
def test_covo_audio_dp_gather_and_wrapper_forwarding(monkeypatch):
    import vllm.v1.worker.encoder_cudagraph as ecg_mod

    import vllm_omni.model_executor.models.covo_audio.covo_audio as covo_mod
    from vllm_omni.model_executor.models.covo_audio.covo_audio_llm import AudioAdapter

    torch.manual_seed(7)
    model = _build_tiny_covo(monkeypatch, torch.device("cpu"))
    manager = EncoderCudaGraphManager(model.vllm_config, torch.device("cpu"), torch.float32, model)

    mm_kwargs = {
        "audio_features": torch.randn(2, 8, 32),
        "audio_num_tokens": torch.tensor([1, 3], dtype=torch.int64),
    }
    specs = model.get_encoder_cudagraph_item_specs(mm_kwargs)
    per_item_out_tokens = [s.output_tokens for s in specs]
    expected = model.embed_multimodal(**mm_kwargs)

    rank0_padded = torch.cat([expected[0], torch.zeros(2, 16)], dim=0)
    rank1_padded = expected[1]
    monkeypatch.setattr(
        ecg_mod,
        "tensor_model_parallel_all_gather",
        lambda tensor, dim=0: torch.cat([rank0_padded, rank1_padded], dim=dim),
    )
    gathered = manager._dp_gather(
        local_outputs=[expected[0]],
        per_item_out_tokens=per_item_out_tokens,
        image_rank_assignment=[0, 1],
        images_per_rank=[1, 1],
        max_output_tokens_per_rank=3,
    )
    assert [t.shape for t in gathered] == [(1, 16), (3, 16)]
    for got, ref in zip(gathered, expected, strict=True):
        torch.testing.assert_close(got, ref)

    model.make_empty_intermediate_tensors = lambda *a, **kw: None
    monkeypatch.setattr(covo_mod, "init_vllm_registered_model", lambda **kw: model)
    fused_cfg = SimpleNamespace(
        model_config=SimpleNamespace(model_stage="fused_thinker_talker", hf_config=model.config)
    )
    wrapper_fused = covo_mod.CovoAudioForConditionalGeneration(vllm_config=fused_cfg)
    assert supports_encoder_cudagraph(wrapper_fused)
    assert wrapper_fused.get_encoder_cudagraph_config().modalities == ["audio"]

    monkeypatch.setattr(covo_mod, "init_vllm_registered_model", lambda **kw: AudioAdapter(12, 16, downsample=4))
    wav_cfg = SimpleNamespace(model_config=SimpleNamespace(model_stage="code2wav", hf_config=model.config))
    wrapper_wav = covo_mod.CovoAudioForConditionalGeneration(vllm_config=wav_cfg)
    assert not supports_encoder_cudagraph(wrapper_wav)


@pytest.mark.core_model
@pytest.mark.cpu
def test_audex_and_covo_auto_budgets_non_power_of_two(monkeypatch):
    import vllm_omni.model_executor.models.audex.audio_encoder_cudagraph as audex_graph_mod
    import vllm_omni.model_executor.models.covo_audio.audio_encoder_cudagraph as covo_graph_mod
    from vllm_omni.model_executor.models.audex.audex_omni import (
        AudexProjector,
        NemotronDenseAudexForConditionalGeneration,
    )
    from vllm_omni.model_executor.models.covo_audio.covo_audio_llm import (
        AudioAdapter,
        CovoAudioLLMForConditionalGeneration,
    )

    monkeypatch.setattr(audex_graph_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))
    monkeypatch.setattr(covo_graph_mod, "get_pp_group", lambda: SimpleNamespace(is_first_rank=True))

    audex = object.__new__(NemotronDenseAudexForConditionalGeneration)
    nn.Module.__init__(audex)
    audex.config = SimpleNamespace(hidden_size=16)
    audex.vllm_config = _make_vllm_cfg(max_tokens=30, budgets=None)
    audex.multimodal_config = audex.vllm_config.model_config.multimodal_config
    audex.audio_tower = _TinyAudexTower(mel_bins=8, max_source_positions=12, hidden=12)
    audex.audio_projector = AudexProjector(12, 24, 16)
    audex._enable_audio_encoder_cudagraph()
    audex_mgr = EncoderCudaGraphManager(audex.vllm_config, torch.device("cpu"), torch.float32, audex)
    audex_budgets = audex_mgr.path_token_budgets["default"]
    assert audex_budgets[0] == 6
    assert all(b % 6 == 0 for b in audex_budgets)
    for budget in audex_budgets:
        audex.prepare_encoder_cudagraph_capture_inputs(budget, 4, 1, torch.device("cpu"), torch.float32)

    audex_prod = object.__new__(NemotronDenseAudexForConditionalGeneration)
    nn.Module.__init__(audex_prod)
    audex_prod.config = SimpleNamespace(hidden_size=16)
    audex_prod.vllm_config = _make_vllm_cfg(max_tokens=8192, budgets=None)
    audex_prod.multimodal_config = audex_prod.vllm_config.model_config.multimodal_config
    audex_prod.audio_tower = _TinyAudexTower(mel_bins=8, max_source_positions=1500, hidden=12)
    audex_prod.audio_projector = AudexProjector(12, 24, 16)
    audex_prod._enable_audio_encoder_cudagraph()
    audex_prod_mgr = EncoderCudaGraphManager(audex_prod.vllm_config, torch.device("cpu"), torch.float32, audex_prod)
    audex_prod_budgets = audex_prod_mgr.path_token_budgets["default"]
    assert audex_prod_budgets[0] == 750
    assert audex_prod_budgets[-1] == 4500
    assert all(b % 750 == 0 for b in audex_prod_budgets)
    for budget in audex_prod_budgets:
        audex_prod.prepare_encoder_cudagraph_capture_inputs(budget, 8, 1, torch.device("cpu"), torch.float32)

    covo = object.__new__(CovoAudioLLMForConditionalGeneration)
    nn.Module.__init__(covo)
    covo.config = SimpleNamespace(
        encoder_config=SimpleNamespace(num_mel_bins=8, max_source_positions=24),
        adapter_downsample=4,
        llm_config=SimpleNamespace(hidden_size=16),
    )
    covo.vllm_config = _make_vllm_cfg(max_tokens=30, budgets=None)
    covo.multimodal_config = covo.vllm_config.model_config.multimodal_config
    covo.encoder = _TinyCovoWhisper(mel_bins=8, max_source_positions=24, hidden=12)
    covo.audio_adapter = AudioAdapter(12, 16, downsample=4)
    covo._enable_audio_encoder_cudagraph()
    covo_mgr = EncoderCudaGraphManager(covo.vllm_config, torch.device("cpu"), torch.float32, covo)
    covo_budgets = covo_mgr.path_token_budgets["default"]
    assert covo_budgets[0] == 6
    assert all(b % 6 == 0 for b in covo_budgets)
    for budget in covo_budgets:
        covo.prepare_encoder_cudagraph_capture_inputs(budget, 4, 1, torch.device("cpu"), torch.float32)

    covo_capped = object.__new__(CovoAudioLLMForConditionalGeneration)
    nn.Module.__init__(covo_capped)
    covo_capped.config = SimpleNamespace(
        encoder_config=SimpleNamespace(num_mel_bins=8, max_source_positions=1500),
        adapter_downsample=8,
        llm_config=SimpleNamespace(hidden_size=16),
    )
    covo_capped.vllm_config = _make_vllm_cfg(max_tokens=8192, budgets=None)
    covo_capped.vllm_config.compilation_config.encoder_cudagraph_max_token_budget = 1024
    covo_capped.multimodal_config = covo_capped.vllm_config.model_config.multimodal_config
    covo_capped.encoder = _TinyCovoWhisper(mel_bins=8, max_source_positions=1500, hidden=12)
    covo_capped.audio_adapter = AudioAdapter(12, 16, downsample=8)
    covo_capped._enable_audio_encoder_cudagraph()
    covo_capped_mgr = EncoderCudaGraphManager(covo_capped.vllm_config, torch.device("cpu"), torch.float32, covo_capped)
    covo_capped_budgets = covo_capped_mgr.path_token_budgets["default"]
    assert covo_capped_budgets[0] == 188
    assert covo_capped_budgets[-1] == 940
    assert all(b % 188 == 0 for b in covo_capped_budgets)
    for budget in covo_capped_budgets:
        covo_capped.prepare_encoder_cudagraph_capture_inputs(budget, 8, 1, torch.device("cpu"), torch.float32)


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_covo_audio_encoder_cudagraph_real_cuda_capture_and_replay(monkeypatch):
    torch.manual_seed(2)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = _build_tiny_covo(monkeypatch, device, dtype=dtype).eval()
    manager = EncoderCudaGraphManager(model.vllm_config, device, dtype, model)
    manager.capture(torch.cuda.graph_pool_handle())
    assert manager.is_captured()

    mm_kwargs = {
        "audio_features": torch.randn(2, 8, 32, device=device, dtype=torch.float32),
        "audio_num_tokens": torch.tensor([1, 4], dtype=torch.int64),
    }
    expected = model.embed_multimodal(**mm_kwargs)
    actual = manager.execute(mm_kwargs)
    assert manager.graph_hits == 2
    assert [t.shape for t in actual] == [(1, 16), (4, 16)]
    for got, ref in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, ref, rtol=1e-2, atol=1e-2)


@pytest.mark.core_model
@pytest.mark.cpu
def test_breeze_reference_encoder_guards_inductor_compile(monkeypatch):
    import vllm_omni.model_executor.models.breeze_tts_2.reference_encoder as ref_mod

    fake_encoder_cfg = SimpleNamespace(_attn_implementation=None)
    fake_cfg = SimpleNamespace(
        input_sample_rate=24000,
        encode_downsample_rate=1920,
        encoder_config=fake_encoder_cfg,
        encoder_valid_num_quantizers=1,
    )

    class _FakeConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv = SimpleNamespace(stride=(1920,))

    class _FakeEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.down = _FakeConv()
            self.dummy_param = nn.Parameter(torch.zeros(1))

        def encoder_stages(self):
            return (nn.Identity(), nn.Identity(), nn.Identity())

    monkeypatch.setattr(ref_mod, "MimiConv1d", _FakeConv)
    monkeypatch.setattr(ref_mod, "BreezeReferenceConv", lambda mod, hop: mod)
    monkeypatch.setattr(ref_mod.Qwen3TTSTokenizerV2Config, "from_pretrained", lambda *a, **kw: fake_cfg)
    monkeypatch.setattr(ref_mod.Qwen3TTSTokenizerV2Encoder, "_from_config", lambda *a, **kw: _FakeEncoder())
    monkeypatch.setattr(torch.accelerator, "empty_cache", lambda: None)

    compile_calls: list[dict] = []

    def _fake_compile(fn, **kwargs):
        compile_calls.append(kwargs)
        return fn

    monkeypatch.setattr(ref_mod.torch, "compile", _fake_compile)
    vllm_cfg = SimpleNamespace(model_config=SimpleNamespace(model="dummy", revision=None))

    assert UnspecifiedOmniPlatform.supports_torch_inductor() is False
    monkeypatch.setattr(ref_mod, "current_omni_platform", UnspecifiedOmniPlatform())
    enc_unspecified = ref_mod.BreezeReferenceEncoder(vllm_cfg)
    assert compile_calls == []
    assert enc_unspecified._use_compiled_encode is False
    assert enc_unspecified._compiled_encode == enc_unspecified._encode_impl

    warmup_calls = 0

    def _count_encode_impl(waveform_frames, sample_lengths):
        nonlocal warmup_calls
        warmup_calls += 1
        return torch.zeros(waveform_frames.shape[0], 1, 2)

    monkeypatch.setattr(enc_unspecified, "_encode_impl", _count_encode_impl)
    enc_unspecified._compiled_encode = enc_unspecified._encode_impl
    enc_unspecified.warmup(max_batch_size=1)
    assert warmup_calls == 1

    monkeypatch.setattr(ref_mod, "current_omni_platform", SimpleNamespace(supports_torch_inductor=lambda: False))
    enc_no_inductor = ref_mod.BreezeReferenceEncoder(vllm_cfg)
    assert compile_calls == []
    assert enc_no_inductor._use_compiled_encode is False

    monkeypatch.setattr(ref_mod, "current_omni_platform", SimpleNamespace(supports_torch_inductor=lambda: True))
    enc_inductor = ref_mod.BreezeReferenceEncoder(vllm_cfg)
    assert len(compile_calls) == 1
    assert enc_inductor._use_compiled_encode is True
    assert compile_calls[0]["options"] == {"triton.cudagraphs": False, "epilogue_fusion": False}

    inductor_warmup_calls = 0

    def _count_inductor_encode(waveform_frames, sample_lengths):
        nonlocal inductor_warmup_calls
        inductor_warmup_calls += 1
        return torch.zeros(waveform_frames.shape[0], 1, 2)

    monkeypatch.setattr(enc_inductor, "_encode_impl", _count_inductor_encode)
    enc_inductor._compiled_encode = _count_inductor_encode
    enc_inductor.warmup(max_batch_size=1)
    assert inductor_warmup_calls == 2


@pytest.mark.core_model
@pytest.mark.cpu
def test_padded_bucket_graphs_uses_platform_hooks_on_non_cuda(monkeypatch):
    import vllm_omni.model_executor.models.ming3_tts.prompt_encoder_graph as pg_mod

    captures = 0
    replays = 0

    def fake_capture(fn):
        nonlocal captures
        captures += 1
        fn()
        return SimpleNamespace(replay=fn)

    def fake_replay(graph, eager):
        nonlocal replays
        replays += 1
        assert graph is not None
        eager()

    monkeypatch.setattr(
        pg_mod,
        "current_omni_platform",
        SimpleNamespace(
            capture_graph=fake_capture,
            replay_graph=fake_replay,
            synchronize=lambda: None,
        ),
    )

    graphs = pg_mod.PaddedBucketGraphs(
        lambda x: x * 2.0 + 1.0,
        torch.zeros(1, 4),
        in_dim=1,
        in_unit=2,
        out_dim=1,
        bucket_groups=(2, 4),
    )
    graphs.capture()
    assert captures == 2
    inp = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    with torch.inference_mode():
        out = graphs(inp)
    assert replays == 1
    torch.testing.assert_close(out, inp[:, :2] * 2.0 + 1.0)

    monkeypatch.setattr(
        pg_mod,
        "current_omni_platform",
        SimpleNamespace(
            capture_graph=lambda fn: None,
            replay_graph=lambda graph, eager: eager(),
            synchronize=lambda: None,
        ),
    )
    probed_lengths: list[int] = []

    def _track_fn(x):
        probed_lengths.append(x.shape[1])
        return x * 2.0 + 1.0

    no_graph_runner = pg_mod.PaddedBucketGraphs(
        _track_fn,
        torch.zeros(1, 4),
        in_dim=1,
        in_unit=2,
        out_dim=1,
        bucket_groups=(2, 4),
    )
    no_graph_runner.capture()
    assert no_graph_runner._graphs == {}
    assert probed_lengths == [4]
    assert no_graph_runner(inp) is None


@pytest.mark.core_model
@pytest.mark.cpu
def test_batched_campplus_non_cuda_graph_hooks(monkeypatch):
    import vllm_omni.model_executor.models.ming3_tts.batched_campplus as camp_mod

    monkeypatch.setattr(camp_mod, "FRAME_BUCKETS", (8,))
    monkeypatch.setattr(camp_mod, "ROW_BUCKETS", (1,))
    monkeypatch.setattr(camp_mod, "MAX_FRAME_ROWS", 8)

    captures = 0
    replays = 0

    def fake_capture(fn):
        nonlocal captures
        captures += 1
        fn()
        return SimpleNamespace(replay=fn)

    def fake_replay(graph, eager):
        nonlocal replays
        replays += 1
        assert graph is not None
        eager()

    monkeypatch.setattr(
        camp_mod,
        "current_omni_platform",
        SimpleNamespace(
            capture_graph=fake_capture,
            replay_graph=fake_replay,
            synchronize=lambda: None,
        ),
    )

    camp = object.__new__(camp_mod.BatchedCampplus)
    camp.device = torch.device("cpu")
    camp._graphs = {}
    camp._resamplers = {}
    camp._forward = lambda waves, lengths: waves[:, :4] + lengths[:, None].float()
    camp.capture_graphs()
    assert captures == 1
    assert (1, 8) in camp._graphs

    clip = torch.ones(camp_mod._bucket_samples(4))
    out = camp.embed([(clip, camp_mod.SAMPLE_RATE)])
    assert replays == 1
    assert len(out) == 1
    torch.testing.assert_close(out[0], torch.full((4,), 5.0))

    monkeypatch.setattr(
        camp_mod,
        "current_omni_platform",
        SimpleNamespace(
            capture_graph=lambda fn: None,
            replay_graph=lambda graph, eager: eager(),
            synchronize=lambda: None,
        ),
    )
    camp_none = object.__new__(camp_mod.BatchedCampplus)
    camp_none.device = torch.device("cpu")
    camp_none._graphs = {}
    camp_none._resamplers = {}
    camp_none._forward = lambda waves, lengths: waves[:, :4]
    camp_none.capture_graphs()
    assert camp_none._graphs == {}


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_padded_bucket_graphs_real_cuda_capture_and_replay():
    from vllm_omni.model_executor.models.ming3_tts.prompt_encoder_graph import PaddedBucketGraphs

    device = torch.device("cuda")
    proj = nn.Linear(8, 8).to(device).eval()
    graphs = PaddedBucketGraphs(
        proj,
        torch.zeros(1, 8, device=device),
        in_dim=0,
        in_unit=1,
        out_dim=0,
        bucket_groups=(2, 4),
    )
    graphs.capture()
    inp = torch.randn(3, 8, device=device)
    with torch.inference_mode():
        expected = proj(inp)
        actual = graphs(inp)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-4)


@pytest.mark.core_model
@pytest.mark.cpu
def test_moss_reference_encoder_compile_and_platform_graph_hooks(monkeypatch):
    import vllm_omni.model_executor.models.moss_tts.reference_encoder as moss_ref
    import vllm_omni.model_executor.models.moss_tts.reference_encoder_graphs as moss_graphs
    import vllm_omni.platforms as platforms_pkg

    monkeypatch.setattr(
        platforms_pkg,
        "current_omni_platform",
        SimpleNamespace(supports_torch_inductor=lambda: False),
    )
    assert moss_ref.MossReferenceEncoder._compile_graphs() is False

    replayed = []

    def _fake_replay(graph, eager):
        replayed.append(graph)
        eager()

    monkeypatch.setattr(
        moss_graphs,
        "current_omni_platform",
        SimpleNamespace(replay_graph=_fake_replay),
    )
    runner = object.__new__(moss_graphs.MossReferenceEncoderGraphs)
    runner._core = lambda a, lengths: (torch.ones(2, 1, 3, dtype=torch.long), torch.tensor([3], dtype=torch.long))
    entry = moss_graphs._Graph(
        graph=None,
        audio=torch.zeros(1, 1, 16),
        lengths=torch.tensor([16], dtype=torch.long),
        codes=torch.zeros(2, 1, 3, dtype=torch.long),
        code_lengths=torch.zeros(1, dtype=torch.long),
    )
    runner._replay_entry(entry)
    assert replayed == [None]
    assert torch.equal(entry.codes, torch.ones(2, 1, 3, dtype=torch.long))
    assert entry.code_lengths.tolist() == [3]

    captured_count = 0

    def _fake_capture(fn):
        nonlocal captured_count
        captured_count += 1
        fn()
        return SimpleNamespace(replay=fn)

    monkeypatch.setattr(
        moss_graphs,
        "current_omni_platform",
        SimpleNamespace(capture_graph=_fake_capture, replay_graph=_fake_replay, synchronize=lambda: None),
    )
    cap_runner = object.__new__(moss_graphs.MossReferenceEncoderGraphs)
    cap_runner._batch_sizes = (1, 2)
    cap_runner._singleton_buckets = (16, 32)
    cap_runner._buckets = (16,)
    cap_runner._max_batch_samples = 32
    cap_runner._channels = 1
    cap_runner._device = torch.device("cpu")
    cap_runner._graphs = {}
    cap_runner._capture_all_platform(
        lambda a, lens: (torch.ones(2, a.shape[0], 3, dtype=torch.long), torch.full((a.shape[0],), 3, dtype=torch.long))
    )
    assert captured_count == 3
    assert set(cap_runner._graphs.keys()) == {(1, 16), (1, 32), (2, 16)}

    monkeypatch.setattr(
        moss_graphs,
        "current_omni_platform",
        SimpleNamespace(capture_graph=lambda fn: None, replay_graph=_fake_replay, synchronize=lambda: None),
    )
    none_runner = object.__new__(moss_graphs.MossReferenceEncoderGraphs)
    none_runner._batch_sizes = (1,)
    none_runner._singleton_buckets = (16, 32)
    none_runner._buckets = (16,)
    none_runner._max_batch_samples = 32
    none_runner._channels = 1
    none_runner._device = torch.device("cpu")
    none_runner._graphs = {}
    none_runner._capture_all_platform(
        lambda a, lens: (torch.ones(2, a.shape[0], 3, dtype=torch.long), torch.full((a.shape[0],), 3, dtype=torch.long))
    )
    assert none_runner._graphs == {}


@pytest.mark.core_model
@pytest.mark.cpu
def test_get_api_process_torch_device_defaults_to_get_torch_device():
    assert UnspecifiedOmniPlatform.get_api_process_torch_device() == torch.device("cpu")
    assert UnspecifiedOmniPlatform.get_api_process_torch_device(0) == torch.device("cpu")

    class _FakeGpuPlatform(OmniPlatform):
        @classmethod
        def get_torch_device(cls, local_rank: int | None = None) -> torch.device:
            return torch.device("cuda") if local_rank is None else torch.device("cuda", local_rank)

    assert _FakeGpuPlatform.get_api_process_torch_device() == torch.device("cuda")
    assert _FakeGpuPlatform.get_api_process_torch_device(2) == torch.device("cuda", 2)


@pytest.mark.core_model
@pytest.mark.cpu
def test_api_process_call_sites_respect_get_api_process_torch_device(monkeypatch, tmp_path):
    cpu_platform = SimpleNamespace(
        device_type="tpu",
        get_torch_device=lambda idx=None: (_ for _ in ()).throw(AssertionError("must not call get_torch_device")),
        get_device_count=lambda: (_ for _ in ()).throw(AssertionError("must not probe device_count in API process")),
        get_api_process_torch_device=lambda idx=None: torch.device("cpu"),
    )

    import vllm_omni.platforms as platforms_pkg
    from vllm_omni.entrypoints.openai.tts_adapters.moss_tts import MossTTSAdapter

    monkeypatch.setattr(platforms_pkg, "current_omni_platform", cpu_platform)
    adapter = object.__new__(MossTTSAdapter)
    adapter._codec_stage_devices = lambda: "0"
    assert adapter._resolve_ref_encoder_device() == torch.device("cpu")

    import vllm_omni.model_executor.models.cosyvoice3.cosyvoice3 as cv3_mod

    monkeypatch.setattr(cv3_mod, "current_omni_platform", cpu_platform)
    moved_devices = []

    class _FakeS3Model:
        def to(self, dev):
            moved_devices.append(dev)
            return self

        def eval(self):
            return self

    monkeypatch.setitem(sys.modules, "s3tokenizer", SimpleNamespace(load_model=lambda name: _FakeS3Model()))
    _, _, dev = cv3_mod.CosyVoice3MultiModalProcessor._load_s3_model()
    assert dev == torch.device("cpu")
    assert moved_devices == [torch.device("cpu")]

    import vllm_omni.model_executor.models.glm_tts.glm_tts as glm_mod

    monkeypatch.setattr(glm_mod, "current_omni_platform", cpu_platform)
    glm_devices = []
    monkeypatch.setattr(glm_mod, "resolve_glm_tts_model_dir", lambda *a, **kw: str(tmp_path))
    monkeypatch.setattr(glm_mod, "load_glm_tts_tokenizer", lambda *a, **kw: MagicMock())
    monkeypatch.setattr(glm_mod, "get_glm_tts_special_token_ids", lambda tok: {"boa": 1})
    monkeypatch.setattr(glm_mod, "GLMTTSTextFrontend", lambda: MagicMock())
    monkeypatch.setattr(glm_mod, "resolve_glm_tts_campplus_path", lambda d: str(tmp_path / "campplus.onnx"))

    def _fake_load_voice_clone_frontend(model_dir, device, **kw):
        glm_devices.append(device)
        return (MagicMock(), MagicMock())

    monkeypatch.setattr(glm_mod, "load_voice_clone_frontend", _fake_load_voice_clone_frontend)
    glm_proc = object.__new__(glm_mod.GLMTTSMultiModalProcessor)
    glm_proc.info = SimpleNamespace(
        ctx=SimpleNamespace(model_config=SimpleNamespace(model=str(tmp_path), tokenizer=None, trust_remote_code=False))
    )
    glm_proc._ensure_cached_runtime_components(str(tmp_path), MagicMock(), load_voice_clone=True)
    assert glm_proc.processor_device == torch.device("cpu")
    assert glm_devices == [torch.device("cpu")]

    import transformers

    import vllm_omni.model_executor.models.higgs_audio_v2.higgs_audio_v2_tokenizer as higgs_mod

    monkeypatch.setattr(higgs_mod, "current_omni_platform", cpu_platform)
    higgs_devices = []

    class _FakeHiggsTok:
        @classmethod
        def from_pretrained(cls, path):
            return cls()

        def to(self, dev):
            higgs_devices.append(dev)
            return self

        def eval(self):
            return self

    monkeypatch.setattr(higgs_mod, "_resolve_audio_tokenizer_dir", lambda: str(tmp_path))
    monkeypatch.setattr(transformers, "HiggsAudioV2TokenizerModel", _FakeHiggsTok, raising=False)
    higgs_mod._load_audio_tokenizer()
    assert higgs_devices == [torch.device("cpu")]

    import vllm_omni.model_executor.models.mimo_audio.mimo_audio as mimo_mod

    monkeypatch.setattr(mimo_mod, "current_omni_platform", cpu_platform)
    monkeypatch.delenv("MIMO_AUDIO_TOKENIZER_DEVICE", raising=False)
    monkeypatch.setenv("MIMO_AUDIO_TOKENIZER_PATH", str(tmp_path))
    mimo_devices = []

    def _fake_get_tokenizer_worker(device, config_path, audio_tokenizer_path):
        mimo_devices.append(device)
        return MagicMock()

    monkeypatch.setattr(mimo_mod, "get_tokenizer_worker", _fake_get_tokenizer_worker)
    parser = mimo_mod.MiMoAudioDataParser(target_sr=16000)
    assert parser.device == torch.device("cpu")
    assert mimo_devices == [torch.device("cpu")]

    monkeypatch.setattr(
        mimo_mod,
        "current_omni_platform",
        SimpleNamespace(get_api_process_torch_device=lambda local_rank=None: torch.device("cuda")),
    )
    monkeypatch.setattr(torch.accelerator, "is_available", lambda: False)
    parser_no_accel = mimo_mod.MiMoAudioDataParser(target_sr=16000)
    assert parser_no_accel.device == torch.device("cpu")


@pytest.mark.core_model
@pytest.mark.cpu
def test_audio_length_and_mask_fields_keep_on_cpu():
    from vllm_omni.model_executor.models.audex.audex_omni_processing import AudexMultiModalProcessor
    from vllm_omni.model_executor.models.covo_audio.covo_audio import CovoAudioMultiModalProcessor
    from vllm_omni.model_executor.models.lfm3_omni.processing import Lfm3OmniMultiModalProcessor
    from vllm_omni.model_executor.models.mimo_audio.mimo_audio import MiMoAudioLLMMultiModalProcessor
    from vllm_omni.model_executor.models.ming_flash_omni.ming_flash_omni_thinker import (
        MingFlashOmniThinkerMultiModalProcessor,
    )
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import _minicpmo_field_config
    from vllm_omni.model_executor.models.step_audio2.step_audio2_thinker import StepAudio2MultiModalProcessor

    audex_cfg = AudexMultiModalProcessor._get_mm_fields_config(
        object.__new__(AudexMultiModalProcessor),
        {"audio_num_clips": torch.tensor([1])},
        {},
    )
    assert audex_cfg["audio_num_clips"].field.keep_on_cpu is True

    covo_cfg = CovoAudioMultiModalProcessor._get_mm_fields_config(
        object.__new__(CovoAudioMultiModalProcessor),
        {},
        {},
    )
    assert covo_cfg["audio_num_tokens"].field.keep_on_cpu is True

    step_cfg = StepAudio2MultiModalProcessor._get_mm_fields_config(
        object.__new__(StepAudio2MultiModalProcessor),
        {"audio_num_chunks": torch.tensor([2])},
        {},
    )
    assert step_cfg["audio_lens"].field.keep_on_cpu is True
    assert step_cfg["audio_num_chunks"].field.keep_on_cpu is True

    minicpm_cfg = _minicpmo_field_config({})
    assert minicpm_cfg["audio_feature_lens"].field.keep_on_cpu is True

    ming_cfg = MingFlashOmniThinkerMultiModalProcessor._get_mm_fields_config(
        object.__new__(MingFlashOmniThinkerMultiModalProcessor),
        {
            "audio_feats": torch.zeros(1, 10, 80),
            "audio_feats_lengths": torch.tensor([[10]]),
            "encoder_feats_lengths": torch.tensor([5]),
            "placeholder_audio_loc_lens": torch.tensor([5]),
        },
        {},
    )
    assert ming_cfg["audio_feats_lengths"].field.keep_on_cpu is True
    assert ming_cfg["encoder_feats_lengths"].field.keep_on_cpu is True
    assert ming_cfg["placeholder_audio_loc_lens"].field.keep_on_cpu is True

    lfm_cfg = Lfm3OmniMultiModalProcessor._get_mm_fields_config(
        object.__new__(Lfm3OmniMultiModalProcessor),
        {},
        {},
    )
    assert lfm_cfg["feature_attention_mask"].field.keep_on_cpu is True

    mimo_cfg = MiMoAudioLLMMultiModalProcessor._get_mm_fields_config(
        object.__new__(MiMoAudioLLMMultiModalProcessor),
        {},
        {},
    )
    assert mimo_cfg["audio_lengths"].field.keep_on_cpu is True


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("chunk_length", [0, 1])
def test_minicpmo_audio_hidden_states_accepts_cpu_lengths_on_cuda(chunk_length: int):
    from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
        MiniCPMO45OmniLLMForConditionalGeneration,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = object.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    nn.Module.__init__(model)
    model.config = SimpleNamespace(audio_chunk_length=chunk_length, audio_pool_step=2)

    class _FakeAPM(nn.Module):
        def __init__(self):
            super().__init__()
            self.conv1 = nn.Conv1d(8, 16, kernel_size=3, stride=2, padding=1)

        def forward(self, wavforms, attention_mask=None, output_hidden_states=False):
            assert attention_mask is not None
            assert attention_mask.device == wavforms.device
            assert attention_mask.dtype == wavforms.dtype
            out = self.conv1(wavforms).transpose(1, 2)
            return SimpleNamespace(last_hidden_state=out)

    model.apm = _FakeAPM().to(device=device, dtype=dtype)
    model.audio_projection_layer = nn.Linear(16, 12).to(device=device, dtype=dtype)
    model.audio_avg_pooler = nn.AvgPool1d(kernel_size=2, stride=2)

    data = {
        "audio_features": torch.randn(2, 8, 20, device=device, dtype=dtype),
        "audio_feature_lens": torch.tensor([[8], [10]], dtype=torch.long),
    }
    embeds = model.get_audio_hidden_states(data)
    assert len(embeds) == 2
    assert embeds[0].device.type == "cuda"
    assert embeds[1].device.type == "cuda"


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_step_audio2_process_audio_input_accepts_cpu_lens_on_cuda():
    from vllm_omni.model_executor.models.step_audio2.step_audio2_thinker import (
        Adaptor,
        AudioEncoder,
        StepAudio2ThinkerForConditionalGeneration,
    )

    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = object.__new__(StepAudio2ThinkerForConditionalGeneration)
    nn.Module.__init__(model)
    model.encoder = AudioEncoder(n_mels=8, n_ctx=32, n_state=16, n_head=2, n_layer=1).to(device=device, dtype=dtype)
    model.adapter = Adaptor(n_state=16, n_hidden=12, kernel_size=3, stride=2, adapter_state=16).to(
        device=device, dtype=dtype
    )

    audio_input = {
        "audio_mels": torch.randn(2, 8, 24, device=device, dtype=dtype),
        "audio_lens": torch.tensor([16, 24], dtype=torch.int32),
        "audio_num_chunks": torch.tensor([1, 1], dtype=torch.int32),
    }
    out = model._process_audio_input(audio_input)
    assert len(out) == 2
    assert out[0].device.type == "cuda"
    assert out[1].device.type == "cuda"
    assert out[0].shape == (2, 12)
    assert out[1].shape == (3, 12)


@pytest.mark.core_model
@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_lfm3_omni_embed_multimodal_accepts_cpu_mask_on_cuda():
    from vllm_omni.model_executor.models.lfm3_omni.model import Lfm3OmniForConditionalGeneration

    device = torch.device("cuda")
    dtype = torch.bfloat16
    model = object.__new__(Lfm3OmniForConditionalGeneration)
    nn.Module.__init__(model)

    class _FakeAudioEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.downsample = SimpleNamespace(
                conv_in=SimpleNamespace(weight=torch.zeros(1, device=device, dtype=dtype))
            )

        def forward(self, features, lengths):
            assert lengths.device == features.device
            return torch.ones(1, 6, 8, device=features.device, dtype=features.dtype), torch.tensor(
                [4], device=features.device
            )

    model.model = SimpleNamespace(
        audio_encoder=_FakeAudioEncoder(),
        audio_projector=nn.Linear(8, 12).to(device=device, dtype=dtype),
    )

    embeds = model.embed_multimodal(
        input_features=torch.randn(1, 10, 8, device=device, dtype=torch.float32),
        feature_attention_mask=torch.ones(1, 10, dtype=torch.long),
    )
    assert len(embeds) == 1
    assert embeds[0].shape == (4, 12)
    assert embeds[0].device.type == "cuda"


@pytest.mark.core_model
@pytest.mark.cpu
def test_flash_attn_selection_checks_platform_hook(monkeypatch):
    import vllm_omni.model_executor.models.voxtral_tts.voxtral_tts_audio_tokenizer as vox_mod

    fa_probe_calls = 0

    def _probe_fa():
        nonlocal fa_probe_calls
        fa_probe_calls += 1
        return False

    monkeypatch.setattr(vox_mod, "HAS_FLASH_ATTN", True)
    monkeypatch.setattr(
        vox_mod,
        "flash_attn_func",
        lambda *a, **kw: (_ for _ in ()).throw(AssertionError("CUDA flash_attn_func must not be called")),
    )
    monkeypatch.setattr(vox_mod, "current_omni_platform", SimpleNamespace(has_flash_attn_package=_probe_fa))

    args = vox_mod.AudioTokenizerArgs(
        dim=16,
        n_heads=2,
        n_kv_heads=2,
        head_dim=8,
        attn_sliding_window_size=4,
        causal=True,
    )
    attn = vox_mod.Attention(args, layer_id=0)
    assert attn.use_flash_attn is False
    assert fa_probe_calls == 1
    out1 = attn(torch.randn(1, 6, 16))
    out2 = attn(torch.randn(1, 6, 16))
    assert out1.shape == (6, 16)
    assert out2.shape == (6, 16)
    assert fa_probe_calls == 1

    import vllm_omni.model_executor.models.qwen2_5_omni.qwen2_5_omni_thinker as q25_mod

    monkeypatch.setattr(q25_mod, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(q25_mod, "current_omni_platform", SimpleNamespace(has_flash_attn_package=lambda: False))
    monkeypatch.setattr(q25_mod, "Qwen2_5OmniAudioEncoder", lambda *a, **kw: nn.Identity())
    monkeypatch.setattr(q25_mod, "Qwen2_5_VisionTransformer", lambda *a, **kw: nn.Identity())
    lm_stub = nn.Module()
    lm_stub.make_empty_intermediate_tensors = None
    monkeypatch.setattr(q25_mod, "init_vllm_registered_model", lambda *a, **kw: lm_stub)
    monkeypatch.setattr(
        q25_mod.Qwen2_5OmniThinkerForConditionalGeneration, "_mark_tower_model", lambda self, *a: nullcontext()
    )
    monkeypatch.setattr(
        q25_mod.Qwen2_5OmniThinkerForConditionalGeneration, "_mark_language_model", lambda self, *a: nullcontext()
    )

    audio_cfg = SimpleNamespace(_attn_implementation="sdpa", _attn_implementation_autoset=False)
    thinker_cfg = SimpleNamespace(
        audio_config=audio_cfg,
        vision_config=SimpleNamespace(spatial_merge_size=2, out_hidden_size=16),
        text_config=SimpleNamespace(vocab_size=32, hidden_size=16, tie_word_embeddings=False),
        position_id_per_seconds=25,
        seconds_per_chunk=2,
    )
    mm_cfg = SimpleNamespace(get_limit_per_prompt=lambda m: 1)
    vllm_cfg = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=thinker_cfg, multimodal_config=mm_cfg),
        quant_config=None,
        lora_config=None,
        with_hf_config=lambda c: SimpleNamespace(
            model_config=SimpleNamespace(hf_config=c, multimodal_config=mm_cfg),
            quant_config=None,
            lora_config=None,
        ),
    )
    q25_mod.Qwen2_5OmniThinkerForConditionalGeneration(vllm_config=vllm_cfg)
    assert audio_cfg._attn_implementation == "sdpa"

    import vllm_omni.model_executor.models.common.ming.audio_vae as ming_vae_mod

    monkeypatch.setattr(ming_vae_mod, "is_flash_attn_2_available", lambda: True)
    monkeypatch.setattr(ming_vae_mod, "current_omni_platform", SimpleNamespace(has_flash_attn_package=lambda: False))
    cfg = ming_vae_mod._qwen2_config({"hidden_size": 32, "num_attention_heads": 4, "num_hidden_layers": 1})
    assert cfg._attn_implementation == "sdpa"

    import vllm_omni.model_executor.models.common.ming.whisper_encoder as ming_whisper_mod

    monkeypatch.setattr(ming_whisper_mod, "HAS_FLASH_ATTN", True)
    monkeypatch.setattr(ming_whisper_mod, "flash_attn_varlen_func", lambda *a, **kw: None)
    monkeypatch.setattr(
        ming_whisper_mod, "current_omni_platform", SimpleNamespace(has_flash_attn_package=lambda: False)
    )
    mha = ming_whisper_mod.MultiHeadAttention(n_state=16, n_head=2, use_flash_attn=True)
    assert mha.use_flash_attn is False

    from types import ModuleType

    import vllm_omni.diffusion.attention.backends.utils.fa as fa_mod

    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a, **kw: SimpleNamespace(gcnArchName="gfx942"),
    )
    fake_xpu_platform_mod = ModuleType("vllm.platforms.xpu")
    setattr(fake_xpu_platform_mod, "XPUPlatform", object)
    monkeypatch.setitem(sys.modules, "vllm.platforms.xpu", fake_xpu_platform_mod)
    from vllm_omni.platforms.rocm.platform import RocmOmniPlatform
    from vllm_omni.platforms.xpu.platform import XPUOmniPlatform

    monkeypatch.setattr(fa_mod, "IS_AITER", True)
    monkeypatch.setattr(fa_mod, "is_flash_attn_installed", lambda: False)
    assert RocmOmniPlatform.has_flash_attn_package() is True

    monkeypatch.setattr(fa_mod, "IS_AITER", False)
    assert RocmOmniPlatform.has_flash_attn_package() is False

    monkeypatch.setattr(fa_mod, "HAS_FLASH_ATTN", True)
    assert XPUOmniPlatform.has_flash_attn_package() is True

    monkeypatch.setattr(fa_mod, "HAS_FLASH_ATTN", False)
    assert XPUOmniPlatform.has_flash_attn_package() is False
