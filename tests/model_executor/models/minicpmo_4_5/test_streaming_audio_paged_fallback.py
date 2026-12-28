# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fallback tests for Whisper streaming audio encoder paged FlashAttention capture."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import WhisperConfig

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5 import streaming_audio_encoder as audio
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_llm import (
    MiniCPMO45OmniLLMForConditionalGeneration,
    MiniCPMWhisperEncoder,
    MultiModalProjector,
)
from vllm_omni.model_executor.models.minicpmo_4_5.streaming_audio_encoder import (
    StreamingAudioChunk,
    StreamingAudioGraphEncoder,
)

pytestmark = [pytest.mark.core_model]


def _cuda_test(fn):
    marked = hardware_test(res={"cuda": "L4"}, num_cards=1)(fn)
    return pytest.mark.skipif(torch.version.cuda is None or not torch.cuda.is_available(), reason="CUDA required")(
        marked
    )


def _make_whisper_thinker(
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    *,
    d_model: int = 256,
    heads: int = 4,
    layers: int = 3,
    max_pos: int = 120,
) -> MiniCPMO45OmniLLMForConditionalGeneration:
    torch.manual_seed(34)
    config = WhisperConfig(
        num_mel_bins=16,
        d_model=d_model,
        encoder_layers=layers,
        encoder_attention_heads=heads,
        encoder_ffn_dim=d_model * 2,
        max_source_positions=max_pos,
        dropout=0.0,
        attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    thinker = MiniCPMO45OmniLLMForConditionalGeneration.__new__(MiniCPMO45OmniLLMForConditionalGeneration)
    nn.Module.__init__(thinker)
    thinker.apm = MiniCPMWhisperEncoder(config).eval()
    thinker.audio_projection_layer = MultiModalProjector(in_dim=d_model, out_dim=64)
    thinker.audio_avg_pooler = nn.AvgPool1d(5, stride=5)
    thinker.config = SimpleNamespace(audio_pool_step=5, duplex_audio_kv_page_positions=20)
    return thinker.to(device=device, dtype=dtype)


def _build_graph(
    thinker: MiniCPMO45OmniLLMForConditionalGeneration,
    *,
    batch_sizes: tuple[int, ...] = (1, 2, 4),
    cache_buckets: tuple[int, ...] = (20, 60, 100),
    use_paged_flash_pool: bool = True,
    isolated_pool: bool = True,
) -> StreamingAudioGraphEncoder:
    g = StreamingAudioGraphEncoder(
        thinker.apm,
        thinker.audio_projection_layer,
        thinker.audio_avg_pooler,
        unit_frames=24,
        pool_step=5,
        batch_sizes=batch_sizes,
        cache_buckets=cache_buckets,
        page_positions=20,
        isolated_pool=isolated_pool,
        capture_chunk0=True,
        use_paged_flash_pool=use_paged_flash_pool,
    )
    g.capture()
    return g


@_cuda_test
@torch.inference_mode()
def test_paged_capture_failure_keeps_sdpa_graphs(monkeypatch):
    # A host can pass _fa_supported(2) and still fail to run FA2, for example when the driver cannot load
    # the kernels' PTX. That failure must cost the paged pool only, not every encoder graph.
    thinker = _make_whisper_thinker("cuda", torch.bfloat16)
    ref_enc = _build_graph(thinker, use_paged_flash_pool=False)
    calls = []

    def unloadable_fa2(*args, **kwargs):
        calls.append(1)
        raise RuntimeError("CUDA error: the provided PTX was compiled with an unsupported toolchain.")

    monkeypatch.setattr(audio, "_fa_supported", lambda version: True)
    monkeypatch.setattr(audio, "_vllm_flash_attn_varlen_func", unloadable_fa2)
    enc = _build_graph(thinker, use_paged_flash_pool=True)
    assert calls
    assert not enc._use_paged_flash_pool and not enc._paged_flash_eligible()
    assert not enc._paged_graphs and not enc._paged_chunk0_graphs and enc._paged_k_pool is None
    assert set(enc._graphs) == set(ref_enc._graphs)
    assert set(enc._chunk0_graphs) == set(ref_enc._chunk0_graphs) == {1, 2, 4}

    rng = torch.Generator().manual_seed(7)
    mels0 = [torch.randn((1, 16, 22), generator=rng, dtype=torch.float32) for _ in range(2)]
    out_r, ref_caches = ref_enc.encode([StreamingAudioChunk(m, None, 0, 2, feature_length=22) for m in mels0])
    out_f, caches = enc.encode([StreamingAudioChunk(m, None, 0, 2, feature_length=22) for m in mels0])
    for _ in range(2):
        for a, b in zip(out_f, out_r):
            assert torch.equal(a, b)
        mels = [torch.randn((1, 16, 24), generator=rng, dtype=torch.float32) for _ in range(2)]
        out_r, ref_caches = ref_enc.encode(
            [StreamingAudioChunk(m, c, 2, 2, feature_length=24) for m, c in zip(mels, ref_caches)]
        )
        out_f, caches = enc.encode([StreamingAudioChunk(m, c, 2, 2, feature_length=24) for m, c in zip(mels, caches)])
    for a, b in zip(out_f, out_r):
        assert torch.equal(a, b)
    assert len(calls) == 1


@_cuda_test
@torch.inference_mode()
def test_paged_capture_out_of_memory_still_raises(monkeypatch):
    def out_of_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(audio, "_fa_supported", lambda version: True)
    monkeypatch.setattr(audio, "_vllm_flash_attn_varlen_func", out_of_memory)
    with pytest.raises(torch.OutOfMemoryError):
        _build_graph(_make_whisper_thinker("cuda", torch.bfloat16), use_paged_flash_pool=True)
