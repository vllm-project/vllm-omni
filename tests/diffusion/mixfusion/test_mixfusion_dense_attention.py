# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Equal image lengths retain document isolation without per-document copies."""

import pytest
import torch
from torch.nn import functional as F

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.mixfusion.adapter import AttentionLayout, StreamSpec
from vllm_omni.diffusion.mixfusion.execution_plan import build_execution_plan
from vllm_omni.diffusion.mixfusion.packed_attention import (
    MIXFUSION_PLAN_KEY,
    MIXFUSION_STREAMS_KEY,
    run_mixfusion_packed_attention,
)

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _sdpa(q, k, v, mask=None):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, enable_gqa=True
    ).transpose(1, 2)


class _MaskCapableBackend:
    @staticmethod
    def supports_attention_mask(spec):
        return True


class _DenseAttention:
    def __init__(self):
        self.calls = []

    def supports_multi_doc_packed_varlen(self):
        return False

    def effective_attention(self):
        return self, _MaskCapableBackend, None

    def forward(self, q, k, v, metadata):
        assert MIXFUSION_PLAN_KEY not in metadata.extra
        self.calls.append(metadata)
        mask = metadata.attn_mask
        return _sdpa(q, k, v, None if mask is None else mask[:, None, None, :])


@pytest.mark.parametrize("chunks_per_row", [1, 2])
@pytest.mark.parametrize("text_lens", [(2, 4, 1), (2, 2, 2), (0, 0, 0)])
@pytest.mark.parametrize("stream_order", [("text", "image"), ("image", "text", "reference")])
def test_uniform_dense_matches_independent_attention(monkeypatch, chunks_per_row, text_lens, stream_order):
    # Two image rows belong to one request. Attention still isolates each row.
    batch, chunk_size, dim = 3, 4, 8
    image_len = chunks_per_row * chunk_size
    layout = AttentionLayout(
        tuple(StreamSpec(name, "chunked" if name == "image" else "request") for name in stream_order)
    )
    lengths = {"image": (image_len,) * batch, "text": text_lens, "reference": (1, 2, 1)}
    padded = {name: 6 for name in stream_order if name != "image"}
    plan = build_execution_plan(
        layout=layout,
        chunk_size=chunk_size,
        request_chunk_ranges=[(i * chunks_per_row, (i + 1) * chunks_per_row) for i in range(batch)],
        image_row_counts=(2, 1),
        request_stream_lens=lengths,
        stream_padded_lens=padded,
        chunk_to_request=torch.arange(batch).repeat_interleave(chunks_per_row),
        device=torch.device("cpu"),
    )
    generator = torch.Generator().manual_seed(51)
    streams = {}
    for name in stream_order:
        rows, width = (batch * chunks_per_row, chunk_size) if name == "image" else (batch, padded[name])
        # Q/K/V views have the same non-contiguous strides as a fused projection.
        qkv = torch.randn(rows, width, 8, dim, generator=generator)
        streams[name] = (qkv[:, :, :4], qkv[:, :, 4:6], qkv[:, :, 6:])
    expected = {name: torch.zeros_like(tensors[0]) for name, tensors in streams.items()}
    for row in range(batch):
        components = []
        for component in range(3):
            parts = []
            for name in stream_order:
                tensor = streams[name][component]
                if name == "image":
                    tensor = tensor.reshape(batch, image_len, *tensor.shape[2:])
                parts.append(tensor[row : row + 1, : lengths[name][row]])
            components.append(torch.cat(parts, dim=1))
        result = _sdpa(*components)
        offset = 0
        for name in stream_order:
            length = lengths[name][row]
            target = expected[name]
            if name == "image":
                target = target.view(batch, image_len, 4, dim)
            target[row : row + 1, :length] = result[:, offset : offset + length]
            offset += length

    def forbid_flat_gather(*args, **kwargs):
        pytest.fail("Equal image lengths must not gather one document at a time")

    monkeypatch.setattr("vllm_omni.diffusion.mixfusion.packed_attention._stream_rows", forbid_flat_gather)
    attn = _DenseAttention()
    metadata = AttentionMetadata(
        extra={
            MIXFUSION_PLAN_KEY: plan,
            MIXFUSION_STREAMS_KEY: {name: tensors for name, tensors in streams.items() if name != "image"},
        }
    )
    for _ in range(2):
        actual = run_mixfusion_packed_attention(attn, *streams["image"], metadata)
        for name in stream_order:
            torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    assert len(attn.calls) == 2
    assert attn.calls[0].attn_mask is attn.calls[1].attn_mask
