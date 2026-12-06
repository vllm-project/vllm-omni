# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.qwen3_omni.npu_codec_stream import NPUCodecStream, Replay
from vllm_omni.platforms.npu.layers.code_predictor_sampling import sample_sorted_nucleus_gumbel

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


@pytest.mark.parametrize("batch", [1, 16, 32])
def test_fused_nucleus_matches_seeded_reference(batch):
    torch.manual_seed(43)
    top_p = 0.8
    for mode in ("random", "tied", "masked"):
        logits = torch.randn(batch, 2048, device="npu", dtype=torch.bfloat16)
        uniforms = torch.rand(logits.shape, device="npu").clamp_(1e-7, 1 - 1e-7)
        if mode == "tied":
            logits[0].fill_(1.0)
            uniforms[0].fill_(0.5)
        elif mode == "masked":
            logits[0].fill_(float("-inf"))
        threshold = logits.topk(50, dim=-1).values[:, -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
        scores, order = logits.sort(dim=-1, descending=True)
        probabilities = scores.softmax(dim=-1, dtype=torch.float32)
        cdf = probabilities.cumsum(dim=-1)
        masked = scores.masked_fill(cdf - probabilities >= top_p, float("-inf"))
        reference = (masked.scatter(1, order, masked).float() - torch.log(-torch.log(uniforms))).argmax(
            dim=-1, keepdim=True
        )
        actual = sample_sorted_nucleus_gumbel(scores, order, probabilities, cdf, uniforms, top_p)
        torch.testing.assert_close(reference, actual, rtol=0, atol=0)


def test_incremental_codec_releases_slots_after_gaps_and_finish():
    stream = NPUCodecStream(1, 4, 5)
    for cold, width in [(True, 4), (False, 5)]:
        codes = torch.zeros((1, 1, width), dtype=torch.long)
        stream.graphs[cold, 1] = Replay(
            graph=SimpleNamespace(replay=lambda: None),
            codes=codes,
            slots=torch.zeros(1, dtype=torch.long),
            starts=torch.zeros(1, dtype=torch.long),
            output=codes,
        )

    def window_decode(codes, contexts, counts):
        return [row[:, left:end] for row, left, end in zip(codes, contexts, counts, strict=True)]

    model = SimpleNamespace(
        total_upsample=1, config=SimpleNamespace(num_quantizers=1), chunked_decode_streaming=window_decode
    )
    codes = torch.arange(18).reshape(2, 1, 9)
    stream.run(model, codes, [4, 4], [0, 0], ["a", "b"], [0, 0])
    assert stream.owners == {"a": (0, 1, 4)}
    assert stream.fallback_rows == 1
    stream.run(model, codes[:1], [9], [4], ["a"], [1])
    assert stream.owners == {"a": (0, 2, 9)}
    stream.run(model, codes[:1], [9], [4], ["a"], [3])
    assert not stream.owners and stream.free == [0]
    stream.run(model, codes[:1], [4], [0], ["c"], [0])
    stream.release_requests(["c", "c"])
    assert not stream.owners and stream.free == [0]
    stream.run(model, codes[:1], [2], [0], ["d"], [0])
    assert not stream.owners and stream.free == [0]
    assert (stream.first_rows, stream.continuation_rows, stream.fallback_rows) == (3, 1, 2)
