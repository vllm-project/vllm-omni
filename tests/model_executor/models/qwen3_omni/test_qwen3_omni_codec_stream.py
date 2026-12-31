# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from transformers.models.qwen3_omni_moe.modeling_qwen3_omni_moe import (
    Qwen3OmniMoeCausalConvNet,
    Qwen3OmniMoeCausalTransConvNet,
)

from vllm_omni.model_executor.models.qwen3_omni.codec_stream import (
    CodecStream,
    Replay,
    _default_rope_theta,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@torch.inference_mode()
def test_incremental_sliding_attention_and_waveform_match_full_decode():
    config = Qwen3OmniMoeCode2WavConfig(
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_hidden_layers=2,
        num_quantizers=2,
        codebook_size=16,
        sliding_window=6,
        decoder_dim=16,
        upsample_rates=[3],
        upsampling_ratios=[2],
    )
    config._attn_implementation = "sdpa"
    model = Qwen3OmniMoeCode2Wav(vllm_config=SimpleNamespace(model_config=SimpleNamespace(hf_config=config))).eval()
    codes = torch.randint(16, (2, 2, 14), generator=torch.Generator().manual_seed(719))
    expected = model(codes)
    stream = CodecStream(2, 4, 5)
    chunks = []
    start = 0
    for step, width in enumerate((4, 5, 5)):
        slots = torch.tensor([1, 0] if step % 2 else [0, 1])
        chunk = stream.decode(
            model, codes[slots, :, start : start + width], slots, torch.full_like(slots, start), step == 0
        )
        chunks.append(chunk[slots])
        start += width
    torch.testing.assert_close(torch.cat(chunks, dim=-1), expected, rtol=1e-4, atol=1e-5)


def test_overlap_and_history_follow_slot_across_batch_reordering():
    generator = torch.Generator().manual_seed(519)
    conv = Qwen3OmniMoeCausalConvNet(2, 3, kernel_size=5, dilation=3)
    transpose = Qwen3OmniMoeCausalTransConvNet(3, 1, kernel_size=8, stride=4)
    data = torch.randn(2, 2, 17, generator=generator)
    expected = transpose(conv(data))
    stream = CodecStream(2, 4, 5)
    parts = []
    start = 0
    for step, width in enumerate([4, 5, 5, 3]):
        slots = torch.tensor([1, 0] if step % 2 else [0, 1])
        chunk = data[slots, :, start : start + width]
        causal = stream._conv(conv, chunk, slots, step == 0)
        parts.append(stream._transpose(transpose, causal, slots, step == 0)[slots])
        start += width
    torch.testing.assert_close(torch.cat(parts, dim=-1), expected)


def test_slot_ownership_overflow_cancellation_and_sequence_gap():
    stream = CodecStream(1, 4, 5)
    for cold, width in [(True, 4), (False, 5)]:
        codes = torch.zeros((1, 1, width), dtype=torch.long)
        stream.graphs[cold, 1] = Replay(
            graph=SimpleNamespace(replay=lambda: None),
            codes=codes,
            slots=torch.zeros(1, dtype=torch.long),
            starts=torch.zeros(1, dtype=torch.long),
            output=codes,
        )

    def fallback(codes, contexts, counts):
        return [row[:, left:end] for row, left, end in zip(codes, contexts, counts, strict=True)]

    model = SimpleNamespace(
        total_upsample=1, config=SimpleNamespace(num_quantizers=1), chunked_decode_streaming=fallback
    )
    codes = torch.arange(18).reshape(2, 1, 9)
    stream.run(model, codes, [4, 4], [0, 0], ["a", "b"], [0, 0], [True, True])
    assert stream.owners == {"a": (0, 1, 4)}
    assert stream.fallback_rows == 1
    stream.run(model, codes[:1], [9], [4], ["a"], [1], [False])
    assert stream.owners == {"a": (0, 2, 9)}
    stream.run(model, codes[:1], [5], [0], ["a"], [2], [False])
    assert stream.owners == {"a": (0, 3, 14)}
    stream.run(model, codes[:1], [9], [4], ["a"], [4], [False])
    assert not stream.owners and stream.free == [0]
    stream.run(model, codes[:1], [4], [0], ["c"], [0], [True])
    stream.release_requests(["c", "c"])
    assert stream.free == [0]
    stream.run(model, codes[:1], [2], [0], ["d"], [0], [True])
    assert not stream.owners and stream.free == [0]
    assert (stream.first_rows, stream.continuation_rows, stream.fallback_rows) == (3, 2, 2)


def test_default_rope_theta_handles_transformers_v4_and_v5_configs():
    assert _default_rope_theta(SimpleNamespace(rope_theta=10000.0, rope_scaling=None)) == 10000.0
    v5_cfg = SimpleNamespace(rope_theta=10000.0, rope_parameters={"rope_type": "default", "rope_theta": 50000})
    assert _default_rope_theta(v5_cfg) == 50000.0
    assert _default_rope_theta(SimpleNamespace(rope_scaling={"type": "default", "rope_theta": 20000})) == 20000.0
    assert _default_rope_theta(SimpleNamespace(rope_scaling={"rope_type": "yarn", "factor": 2.0})) is None
    assert _default_rope_theta(SimpleNamespace(rope_parameters={"rope_type": "dynamic", "factor": 2.0})) is None
