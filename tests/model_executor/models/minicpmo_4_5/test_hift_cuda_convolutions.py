# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.platforms import current_platform

from tests.helpers.mark import hardware_marks

from .test_cuda_graph_wrapper import _small_hift

pytestmark = [
    pytest.mark.core_model,
    *hardware_marks(res={"cuda": "L4"}, num_cards=1),
    pytest.mark.skipif(not torch.cuda.is_available() or not current_platform.is_cuda(), reason="NVIDIA CUDA required"),
]


@torch.inference_mode()
def test_hift_fp16_decoder_keeps_excitation_and_spectra_in_fp32() -> None:
    torch.manual_seed(0)
    hift = _small_hift()
    hift.remove_weight_norm()
    mel = torch.randn(2, 80, 12, device="cuda")
    source_cache = torch.zeros(2, 1, 0, device="cuda")
    reference, reference_source = hift.inference(mel, source_cache)

    hift.enable_cuda_fp16_convolutions()
    assert hift.conv_pre.weight.dtype == hift.conv_post.weight.dtype == torch.float16
    assert hift.f0_predictor.proj.weight.dtype == hift.m_source.l_linear.weight.dtype == torch.float32
    magnitude, phase, source = hift._inference_pre_istft(mel, source_cache)
    speech = hift._finalize_decode(magnitude, phase)
    assert source.dtype == magnitude.dtype == phase.dtype == speech.dtype == torch.float32
    torch.testing.assert_close(source, reference_source, rtol=0, atol=0)
    torch.testing.assert_close(speech, reference, rtol=1e-2, atol=2e-3)


def test_hift_channels_last_resblock_replays_dense_waveform():
    torch.manual_seed(7)
    model = _small_hift()
    model.remove_weight_norm()
    model.enable_cuda_fp16_convolutions()
    block = model.source_resblocks[0]
    channels = block.convs1[0].in_channels
    x = torch.randn(3, channels, 57, device="cuda", dtype=torch.float16)
    with torch.inference_mode():
        expected = [block(x * factor) for factor in (1, -0.25)]
        keys = set(block.state_dict())
        model.enable_cuda_fp16_convolutions(channels_last_resblocks=True)
        assert set(block.state_dict()) == keys and block.cuda_channels_last
        torch.testing.assert_close(block(x), expected[0], rtol=2e-3, atol=2e-3)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            waveform = block(x)
        x.mul_(-0.25)
        graph.replay()
        assert waveform.transpose(1, 2).is_contiguous()
        assert block.convs1[0].weight.stride(1) == 1
        torch.testing.assert_close(waveform, expected[1], rtol=2e-3, atol=2e-3)
