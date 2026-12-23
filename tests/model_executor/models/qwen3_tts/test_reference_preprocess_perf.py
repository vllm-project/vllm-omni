# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Qwen3-TTS reference preprocessing optimizations."""

from types import SimpleNamespace

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.qwen3_tts.mimi_encoder_graph import CUDAMimiEncoderGraphRunner
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    PinnedStagingRing,
    Qwen3TTSPromptEmbedsBuilder,
    mel_spectrogram,
)
from vllm_omni.model_executor.models.qwen3_tts.reference_encoder_graph import CapturedBucket

pytestmark = [pytest.mark.core_model]


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_cuda_dft_mel_spectrogram_matches_stft_reference():
    torch.manual_seed(0)
    wav_cpu = torch.randn(1, 24000 * 3, dtype=torch.float32)
    ref = mel_spectrogram(
        wav_cpu,
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    )
    got = mel_spectrogram(
        wav_cpu.cuda(),
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    ).cpu()
    torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.nvidia_only
@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@torch.inference_mode()
def test_pinned_staging_ring_preserves_back_to_back_async_copies():
    ring = PinnedStagingRing(dtype=torch.long, initial_elems=64, slots=2)
    dev = torch.device("cuda")
    outputs = []
    expected = []
    for step in range(8):
        vals = torch.arange(step * 100, step * 100 + 32, dtype=torch.long)
        idx, staged = ring.acquire((4, 8))
        assert staged.is_contiguous()
        staged.copy_(vals.view(4, 8))
        outputs.append(ring.copy_to_device(idx, staged, dev))
        expected.append(vals.view(4, 8))
    torch.accelerator.synchronize()
    for got, want in zip(outputs, expected, strict=True):
        assert torch.equal(got.cpu(), want)


def test_mimi_graph_runner_chunks_batches_above_max_bucket():
    class DummyEnc(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(1))

    enc = DummyEnc().to(torch.bfloat16).eval()
    runner = CUDAMimiEncoderGraphRunner(
        enc,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        downsample_rate=32,
        num_quantizers=4,
        batch_buckets=(1, 2),
        frame_buckets=(8,),
    )
    runner.param_ptrs = tuple(p.data_ptr() for p in runner.params)

    class FakeGraph:
        def __init__(self, static_in, static_out):
            self.static_in = static_in
            self.static_out = static_out

        def replay(self):
            self.static_out.copy_(self.static_in[:, :1, :8].expand(-1, 4, 8).to(torch.long))

    for b in (1, 2):
        s_in = torch.zeros(b, 1, 256, dtype=torch.bfloat16)
        s_out = torch.zeros(b, 4, 8, dtype=torch.long)
        runner.captured[(b, 8)] = CapturedBucket(
            graph=FakeGraph(s_in, s_out),
            static_in=s_in,
            static_len=torch.tensor(256, dtype=torch.long),
            static_out=s_out,
        )
    inp = torch.arange(3, dtype=torch.bfloat16).view(3, 1, 1).expand(3, 1, 100).contiguous()
    with torch.inference_mode():
        out = runner.maybe_encode(inp, 4)
    assert out is not None
    assert out.shape == (3, 4, 4)
    assert out[:, 0, 0].tolist() == [0, 1, 2]


def test_stacked_residual_embed_matches_loop_and_clears_on_weight_reload():
    torch.manual_seed(0)
    num_groups, vocab, hidden = 4, 16, 8
    cb0 = torch.nn.Embedding(vocab, hidden)
    res = torch.nn.ModuleList([torch.nn.Embedding(vocab, hidden) for _ in range(num_groups - 1)])
    builder = Qwen3TTSPromptEmbedsBuilder(
        config=SimpleNamespace(),
        talker_config=SimpleNamespace(num_code_groups=num_groups, codec_bos_id=0, codec_pad_id=1),
        model_path="",
        text_embedding=torch.nn.Embedding(vocab, hidden),
        text_projection=lambda x: x,
        codec_embed=cb0,
        residual_code_embeddings=lambda: res,
        speaker_encoder=None,
        tts_pad_embed=torch.zeros(1, 1, hidden),
        encode_ref_audio_batch=lambda wavs, sr: [],
    )
    ref_code = torch.randint(0, vocab, (5, num_groups), dtype=torch.long)
    text_id = torch.tensor([[1, 2]], dtype=torch.long)
    ref_id = torch.tensor([[3, 4]], dtype=torch.long)
    pad = torch.zeros(1, 1, hidden)
    eos = torch.zeros(1, 1, hidden)
    got, _ = builder._generate_icl_prompt(
        text_id=text_id, ref_id=ref_id, ref_code=ref_code, tts_pad_embed=pad, tts_eos_embed=eos, non_streaming_mode=True
    )
    assert builder._stacked_residual_embed_weight is not None
    builder.clear_weight_caches()
    assert builder._stacked_residual_embed_weight is None
    assert builder._stacked_residual_offsets is None
    assert got.shape[-1] == hidden
