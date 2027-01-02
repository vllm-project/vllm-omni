# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Qwen3-TTS reference preprocessing optimizations."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import soundfile as sf
import torch

from tests.helpers.mark import hardware_test
from tests.helpers.media import get_asset_path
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
@pytest.mark.parametrize("waveform", ["noise", "clone_2.wav"])
@torch.inference_mode()
def test_cuda_bucketed_mel_matches_stft_reference(waveform: str) -> None:
    if waveform == "noise":
        torch.manual_seed(0)
        wav_cpu = torch.randn(1, 24000 * 3, dtype=torch.float32)
    else:
        samples, sr = sf.read(get_asset_path("qwen3_tts/clone_2.wav"), dtype="float32")
        assert sr == 24000
        wav_cpu = torch.from_numpy(samples).unsqueeze(0)
    wav_cuda = wav_cpu.cuda()
    params = dict(
        n_fft=1024,
        num_mels=128,
        sampling_rate=24000,
        hop_size=256,
        win_size=1024,
        fmin=0,
        fmax=12000,
    )
    precision = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        got = mel_spectrogram(wav_cuda, **params).cpu()
        cpu_ref = mel_spectrogram(wav_cpu, **params)
        window = torch.hann_window(1024, dtype=torch.float32).to(wav_cuda.device)
        cuda_ref = mel_spectrogram(wav_cuda, hann_window=window, **params).cpu()
        # Under TF32, compare with the original CUDA STFT and its own mel matmul.
        torch.set_float32_matmul_precision("high")
        tf32 = mel_spectrogram(wav_cuda, **params)
        tf32_ref = mel_spectrogram(wav_cuda, hann_window=window, **params)
    finally:
        torch.set_float32_matmul_precision(precision)
    # Quiet speech bins must meet the same log-mel tolerance as noise.
    for ref in (cpu_ref, cuda_ref):
        torch.testing.assert_close(got, ref, atol=1e-4, rtol=1e-4)
    assert torch.equal(got.bfloat16(), cuda_ref.bfloat16())
    torch.testing.assert_close(tf32, tf32_ref, atol=1e-4, rtol=1e-4)


@pytest.mark.cpu
def test_pinned_staging_ring_waits_for_destination_stream() -> None:
    device = torch.device("cuda:1")
    with patch.object(torch, "empty", return_value=torch.empty(8)):
        ring = PinnedStagingRing(dtype=torch.float32, initial_elems=8, slots=1)
    idx, staged = ring.acquire((8,))
    with patch.object(staged, "to") as copy, patch.object(torch.cuda, "current_stream") as current_stream:
        ring.copy_to_device(idx, staged, device)
    copy.assert_called_once_with(device=device, non_blocking=True)
    current_stream.assert_called_once_with(device)
    ring.acquire((8,))
    current_stream.return_value.record_event.return_value.synchronize.assert_called_once_with()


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


@pytest.mark.cpu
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


@pytest.mark.cpu
@pytest.mark.parametrize("num_groups", [4, 16])
@torch.inference_mode()
def test_stacked_residual_embed_matches_loop_and_clears_on_weight_reload(num_groups: int) -> None:
    torch.manual_seed(0)
    vocab, hidden = 16, 8
    cb0 = torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16)
    res = torch.nn.ModuleList([torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16) for _ in range(num_groups - 1)])
    tables = [cb0, *res]
    # Separately rounding the residual sum loses the third codebook's contribution.
    for table, value in zip(tables, [1, -1, 2**-10] + [0] * (num_groups - 3), strict=True):
        table.weight[0].fill_(value)
    pad = torch.zeros(1, 1, hidden, dtype=torch.bfloat16)
    builder = Qwen3TTSPromptEmbedsBuilder(
        config=SimpleNamespace(),
        talker_config=SimpleNamespace(num_code_groups=num_groups, codec_bos_id=0, codec_pad_id=1),
        model_path="",
        text_embedding=torch.nn.Embedding(vocab, hidden, dtype=torch.bfloat16),
        text_projection=lambda x: x,
        codec_embed=cb0,
        residual_code_embeddings=lambda: res,
        speaker_encoder=None,
        tts_pad_embed=pad,
        encode_ref_audio_batch=lambda wavs, sr: [],
    )
    ref_code = torch.randint(0, vocab, (5, num_groups), dtype=torch.long)
    ref_code[0].zero_()
    text_id = torch.tensor([[1, 2]], dtype=torch.long)
    ref_id = torch.tensor([[3, 4]], dtype=torch.long)
    for value in (2**-10, 2**-9):
        res[1].weight[0].fill_(value)
        expected = torch.cat([table(ref_code[:, i : i + 1]) for i, table in enumerate(tables)], dim=1).sum(1)
        got, trailing = builder._generate_icl_prompt(
            text_id=text_id,
            ref_id=ref_id,
            ref_code=ref_code,
            tts_pad_embed=pad,
            tts_eos_embed=pad,
            non_streaming_mode=True,
        )
        assert builder._stacked_residual_embed_weight is not None
        assert (expected[0] == value).all()
        torch.testing.assert_close(got[0, -len(ref_code) :], expected, atol=0, rtol=0)
        torch.testing.assert_close(trailing, pad)
        builder.clear_weight_caches()
        assert builder._stacked_residual_embed_weight is None
        assert builder._stacked_residual_offsets is None
