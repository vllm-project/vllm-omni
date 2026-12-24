# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch
from vllm.triton_utils import triton

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import _sample_cuda

pytestmark = [pytest.mark.core_model]


@pytest.mark.cpu
def test_cpu_fallback_preserves_rng():
    probabilities = torch.tensor([[0.1, 0.2, 0.7]])
    expected_rng = torch.Generator().manual_seed(27)
    actual_rng = torch.Generator().manual_seed(27)
    for _ in range(20):
        expected = torch.multinomial(probabilities, 1, generator=expected_rng).reshape(1)
        torch.testing.assert_close(_sample_cuda(probabilities, actual_rng), expected)
    assert torch.equal(expected_rng.get_state(), actual_rng.get_state())


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("width", [25, 626, 6562])
@pytest.mark.parametrize("sparse", [False, True])
def test_cuda_sample_and_graph_preserve_tokens_and_rng(width, sparse):
    logits = torch.randn(1, width, device="cuda")
    if sparse:
        logits[:, 20:] = -torch.inf
    probabilities = logits.softmax(-1)
    expected_rng = torch.Generator("cuda").manual_seed(987)
    actual_rng = torch.Generator("cuda").manual_seed(987)
    for _ in range(100):
        expected = torch.multinomial(probabilities, 1, generator=expected_rng).reshape(1)
        assert torch.equal(expected, _sample_cuda(probabilities, actual_rng))
    assert torch.equal(expected_rng.get_state(), actual_rng.get_state())
    graphs, outputs = [], []
    for rng, fn in (
        (expected_rng, lambda: torch.multinomial(probabilities, 1, generator=expected_rng).reshape(1)),
        (actual_rng, lambda: _sample_cuda(probabilities, actual_rng)),
    ):
        graph = torch.cuda.CUDAGraph()
        # ROCm torch rejects RNG ops on an unregistered generator during capture.
        graph.register_generator_state(rng)
        with torch.cuda.graph(graph):
            output = fn()
        graphs.append(graph)
        outputs.append(output)
    expected_rng.manual_seed(12345)
    actual_rng.manual_seed(12345)
    for _ in range(100):
        for graph in graphs:
            graph.replay()
        assert torch.equal(*outputs)
    assert torch.equal(expected_rng.get_state(), actual_rng.get_state())


@hardware_test(res={"cuda": "L4", "rocm": "MI325"}, num_cards=1)
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.1, 0.0])
def test_invalid_probability_flag(bad):
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import _validate_argmax

    # Inspect the flag without poisoning the process with a device assertion.
    probabilities = torch.zeros((1, 6562), device="cuda")
    probabilities[0, 5] = bad
    output = torch.empty(1, device="cuda", dtype=torch.long)
    valid = torch.empty(1, device="cuda", dtype=torch.bool)
    _validate_argmax[(1,)](probabilities, probabilities, output, valid, 6562, triton.next_power_of_2(6562))
    assert not valid.item()


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
@pytest.mark.parametrize(
    "k,p", [(1, 0.85), (25, 0.85), (25, 1e-10), (25, 0.5), (25, 1 - 1e-12), (32, 0.5), (8192, 0.85)]
)
def test_cuda_codec_nucleus_matches_full_filter_and_draw(k, p):
    from vllm_omni.model_executor.models.minicpmo_4_5.talker_codec_sample import VOCAB_SIZE, _truncate_codec_logits

    rng = torch.Generator(device="cuda").manual_seed(43912)
    logits = torch.randn(8, VOCAB_SIZE, device="cuda", generator=rng)
    noise = torch.empty_like(logits).exponential_(generator=rng)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        target = logits.clone()
        out = _truncate_codec_logits(target, top_k=k, top_p=p)
        tokens = (out.softmax(-1) / noise).argmax(-1)

    assert out.data_ptr() == target.data_ptr()
    for _ in range(3):
        logits.normal_(generator=rng)
        logits[1].round_()
        logits[2].fill_(0)
        logits[3, 8:] = -torch.inf
        logits[4].fill_(-torch.inf)
        logits[5, :3] = torch.inf
        logits[6, ::257] = torch.nan
        logits[6, ::277] = -float("nan")
        logits[7, ::2] = 0.0
        logits[7, 1::2] = -0.0
        noise.exponential_(generator=rng)
        state = rng.get_state()
        graph.replay()
        expected = _truncate_codec_logits(logits.clone(), top_k=k, top_p=p, fused_tail=False)
        assert torch.equal(out.view(torch.int32), expected.view(torch.int32))
        assert torch.equal(tokens, (expected.softmax(-1) / noise).argmax(-1))
        assert torch.equal(rng.get_state(), state)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA CUDA")
def test_cuda_packet_draw_preserves_nonfinite_thresholds_and_first_winning_id():
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.codec_nucleus import draw_frame_noise, filter_codec_nucleus

    logits = torch.arange(64, device="cuda", dtype=torch.float32).repeat(4, 1)
    logits[0, :17] = float("nan")
    logits[1, :32] = float("nan")
    logits[2, 1::3] = float("inf")
    logits[3].fill_(-float("inf"))
    threshold = logits.topk(25).values[:, -1:]
    expected = logits.masked_fill(logits < threshold, -float("inf"))
    result = filter_codec_nucleus(logits.clone(), 25, 0.85)
    torch.testing.assert_close(result, expected, atol=0, rtol=0, equal_nan=True)

    probabilities = torch.full_like(logits, 1 / logits.size(-1))
    noise = torch.ones((3, *logits.shape), device=logits.device)
    noise[1, 1, 25:28] = 0
    noise[2, 2, 17:20] = float("nan")
    cursor = torch.zeros((), device=logits.device, dtype=torch.long)
    for frame in range(noise.size(0)):
        cursor.fill_(frame)
        expected_ids = (probabilities / noise[frame]).argmax(-1)
        torch.testing.assert_close(draw_frame_noise(probabilities, noise, cursor), expected_ids, rtol=0, atol=0)
