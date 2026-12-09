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


@hardware_test(res={"cuda": "L4"}, num_cards=1)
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
    for fn in (
        lambda: torch.multinomial(probabilities, 1, generator=expected_rng).reshape(1),
        lambda: _sample_cuda(probabilities, actual_rng),
    ):
        graph = torch.cuda.CUDAGraph()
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


@hardware_test(res={"cuda": "L4"}, num_cards=1)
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


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None, reason="NVIDIA codec sampling")
@pytest.mark.parametrize("mode", ["float", "bf16", "tied", "flat", "masked"])
def test_batched_codec_tail_reuses_original_exponential_draws(mode):
    from vllm_omni.model_executor.models.minicpmo_4_5 import talker_codec_sample as tcs
    from vllm_omni.model_executor.models.minicpmo_4_5.ops.codec_tail_sampling import sample_codec_tail

    device = torch.device("cuda")
    rng = torch.Generator(device=device).manual_seed(197)
    scores = torch.randn(24, tcs.VOCAB_SIZE, device=device, generator=rng)
    noise = torch.empty_like(scores).exponential_(generator=rng)
    if mode == "bf16":
        scores = scores.bfloat16().float()
    elif mode == "tied":
        scores = scores.round()
    elif mode == "flat":
        scores.zero_()
    elif mode == "masked":
        scores[:, 7:] = -torch.inf
    for k, p in [(2, 0.6), (25, 0.85), (32, 0.97)]:
        expected = tcs._truncate_codec_logits(scores.clone(), top_k=k, top_p=p, fused_tail=False)
        expected = (expected.softmax(-1) / noise).argmax(-1)
        actual = sample_codec_tail(scores, noise, k, p)
        assert torch.equal(actual, expected)
