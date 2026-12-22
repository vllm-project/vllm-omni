# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from transformers.models.mimi.modeling_mimi import MimiEuclideanCodebook

from tests.helpers.mark import hardware_marks
from tests.model_executor.models.qwen3_tts.test_mimi_encoder_graph import tiny_mimi
from tests.model_executor.models.qwen3_tts.test_speaker_encoder_graph import small_ecapa
from vllm_omni.model_executor.models.qwen3_tts.mimi_encoder_graph import CUDAMimiEncoderGraphRunner
from vllm_omni.model_executor.models.qwen3_tts.speaker_encoder_graph import (
    ECAPASpeakerGraphRunner,
    encode_ecapa_bucketed,
)

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}),
    pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
]


@torch.inference_mode()
def test_mimi_cuda_replay_matches_eager():
    torch.manual_seed(42)
    encoder = tiny_mimi()
    for book in encoder.quantizer.modules():
        if isinstance(book, MimiEuclideanCodebook):
            book.cluster_usage.fill_(1)
            book.embed_sum.normal_()
    encoder.to(device="cuda", dtype=torch.bfloat16)
    runner = CUDAMimiEncoderGraphRunner(
        encoder,
        device=torch.device("cuda"),
        dtype=torch.bfloat16,
        downsample_rate=32,
        num_quantizers=3,
        batch_buckets=(2,),
        frame_buckets=(64,),
    )
    runner.capture()
    try:
        bucket = runner.captured[2, 64]
        results = []
        for length in (2015, 831, 2015):
            values = torch.randn(2, 1, length).to(device="cuda", dtype=torch.bfloat16)
            expected = encoder.encode(input_values=values, num_quantizers=3, return_dict=True).audio_codes[:, :3]
            assert (expected[..., 1:] != expected[..., :-1]).any()
            bucket.static_out.fill_(-1)
            actual = runner.maybe_encode(values, 3)
            assert actual is not None
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            results.append((actual, expected))
        for actual, expected in results:
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    finally:
        runner.close()


@torch.inference_mode()
def test_ecapa_cuda_replay_matches_eager():
    torch.manual_seed(42)
    encoder = small_ecapa().to(device="cuda", dtype=torch.bfloat16)
    runner = ECAPASpeakerGraphRunner(
        encoder, device=torch.device("cuda"), dtype=torch.bfloat16, mel_dim=16, buckets=(64,)
    )
    runner.capture()
    results = []
    bucket = runner.captured[64]
    for length in (64, 19, 63):
        mel = torch.randn(1, length, 16, device="cuda", dtype=torch.bfloat16)
        expected = encoder(mel)
        assert expected.std() > 0
        bucket.static_out.fill_(float("nan"))
        actual = runner.maybe_encode(mel)
        assert actual is not None
        torch.testing.assert_close(actual, expected, rtol=0.016, atol=1e-3)
        bucketed = encode_ecapa_bucketed(encoder, bucket.static_in, bucket.static_len, runner.pads)
        torch.testing.assert_close(actual, bucketed, rtol=0, atol=0)
        results.append((actual, bucketed))
    for actual, bucketed in results:
        torch.testing.assert_close(actual, bucketed, rtol=0, atol=0)
