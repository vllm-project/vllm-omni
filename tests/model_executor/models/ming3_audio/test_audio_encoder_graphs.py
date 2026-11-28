# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
import torch.nn.functional as F

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.common.ming.audio_projector import Ming3AudioProjector
from vllm_omni.model_executor.models.common.ming.whisper_encoder import WhisperAudioEncoder
from vllm_omni.model_executor.models.ming3_audio.audio_encoder_graphs import Ming3AudioEncoderGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")]


@pytest.fixture(scope="module", params=[False, True])
@torch.inference_mode()
def captured_encoder(request):
    torch.manual_seed(0)
    encoder = WhisperAudioEncoder(
        n_mels=16, n_ctx=1500, n_state=128, n_head=2, n_layer=2, learned_positional_embedding=True
    )
    torch.nn.init.normal_(encoder.positional_embedding, std=0.02)
    projector = Ming3AudioProjector(128, 96, kernels=[3, 3, 3], strides=[2, 2, 2], paddings=[1, 1, 1])
    encoder, projector = encoder.cuda().bfloat16().eval(), projector.cuda().bfloat16().eval()
    graphs = Ming3AudioEncoderGraphs(encoder, projector, max_frames=600, normalize=request.param)
    graphs.capture()
    return graphs, encoder, projector


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_audio_encoder_graphs_match_unpadded_pass(captured_encoder):
    graphs, encoder, projector = captured_encoder
    for frames in (37, 100, 101, 250, 599):
        features = torch.randn(frames, 16, device="cuda")
        encoded, lengths = encoder.forward_padded(features.unsqueeze(0), [frames])
        expected = projector(encoded)[0, : projector.output_length(lengths[0])]
        if graphs.normalize:
            expected = F.normalize(expected, dim=-1)
        actual = graphs.encode(features)
        assert actual.shape == expected.shape
        torch.testing.assert_close(actual.float(), expected.float(), atol=3e-2, rtol=3e-2)
    assert graphs.encode(torch.randn(601, 16, device="cuda")) is None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@pytest.mark.parametrize("lengths", [(100, 101), (500, 251, 1), (101, 1, 499, 100, 37, 200, 83, 500)])
@torch.inference_mode()
def test_parallel_audio_replays_match_serial_and_preserve_outputs(captured_encoder, lengths):
    graphs, _, _ = captured_encoder
    caller = torch.cuda.Stream()
    caller.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(caller):
        clips = [torch.randn(frames, 16, device="cuda") for frames in lengths]
        changed = [clip if i == 0 else -clip for i, clip in enumerate(clips)]
        expected_first = [graphs.encode(clip) for clip in clips]
        expected_second = [graphs.encode(clip) for clip in changed]
        first = graphs.encode_batch(clips)
        assert first is not None
        # An immediate consumer on the caller stream must see all completed
        # embeddings. A second replay must leave the first results intact.
        consumed = [embedding.clone() for embedding in first]
        second = graphs.encode_batch(changed)
        assert second is not None
    torch.cuda.current_stream().wait_stream(caller)
    for actual, expected in ((first, expected_first), (consumed, expected_first), (second, expected_second)):
        for embedding, reference in zip(actual, expected, strict=True):
            torch.testing.assert_close(embedding, reference, rtol=0, atol=0)


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_parallel_audio_replay_fallback(captured_encoder):
    graphs, _, _ = captured_encoder
    short = torch.randn(37, 16, device="cuda")
    long = torch.randn(501, 16, device="cuda")
    assert graphs.encode_batch([short]) is None
    assert graphs.encode_batch([short] * (graphs.max_batch_size + 1)) is None
    assert graphs.encode_batch([short, long]) is None
    assert graphs.encode(long) is not None
