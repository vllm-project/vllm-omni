# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Packed attention retains document isolation across supported routes."""

from itertools import accumulate

import pytest
import torch
from torch.nn import functional as F

from vllm_omni.diffusion.attention import layer as attention_layer
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sdpa import SDPABackend, SDPAImpl
from vllm_omni.diffusion.attention.parallel.base import NoParallelAttention
from vllm_omni.diffusion.mixfusion.adapter import AttentionLayout, StreamSpec
from vllm_omni.diffusion.mixfusion.execution_plan import build_execution_plan
from vllm_omni.diffusion.mixfusion.packed_attention import (
    MIXFUSION_PLAN_KEY,
    MIXFUSION_STREAMS_KEY,
    run_mixfusion_packed_attention,
)
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def _sdpa(q, k, v, mask=None):
    return F.scaled_dot_product_attention(
        q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask, enable_gqa=True
    ).transpose(1, 2)


class _MaskCapableBackend:
    @staticmethod
    def supports_attention_mask(spec):
        return True


class _MaskFreeBackend:
    @staticmethod
    def supports_attention_mask(spec):
        return False


class _DenseAttention:
    def __init__(self, *, varlen=False, mask_capable=True):
        self.calls = []
        self.inputs = []
        self.varlen = varlen
        self.mask_capable = mask_capable

    def supports_multi_doc_packed_varlen(self):
        return self.varlen

    def effective_attention(self):
        return self, _MaskCapableBackend if self.mask_capable else _MaskFreeBackend, None

    def forward(self, q, k, v, metadata):
        assert MIXFUSION_PLAN_KEY not in metadata.extra
        self.calls.append(metadata)
        self.inputs.append((q, k, v))
        mask = metadata.attn_mask
        return _sdpa(q, k, v, None if mask is None else mask[:, None, None, :])

    def forward_packed(self, q, k, v, *, cu_seqlens, max_seqlen):
        self.inputs.append((q, k, v))
        bounds = cu_seqlens.tolist()
        return torch.cat(
            [
                _sdpa(q[start:end].unsqueeze(0), k[start:end].unsqueeze(0), v[start:end].unsqueeze(0)).squeeze(0)
                for start, end in zip(bounds, bounds[1:])
            ]
        )


def _attention_case(image_lens=(1, 1)):
    num_requests = len(image_lens)
    text_lens = (1, 2) + (1,) * (num_requests - 2)
    bounds = [0, *accumulate(image_lens)]
    plan = build_execution_plan(
        layout=AttentionLayout((StreamSpec("text", "request"), StreamSpec("image", "chunked"))),
        chunk_size=1,
        request_chunk_ranges=list(zip(bounds, bounds[1:])),
        image_row_counts=(1,) * num_requests,
        request_stream_lens={"text": text_lens, "image": image_lens},
        stream_padded_lens={"text": 2},
        chunk_to_request=torch.arange(num_requests).repeat_interleave(torch.tensor(image_lens)),
        device=torch.device("cpu"),
    )
    text = tuple(torch.ones(num_requests, 2, 1, 4) for _ in range(3))
    image = tuple(torch.ones(sum(image_lens), 1, 1, 4) for _ in range(3))
    metadata = AttentionMetadata(extra={MIXFUSION_PLAN_KEY: plan, MIXFUSION_STREAMS_KEY: {"text": text}})
    return plan, text, image, metadata


@pytest.mark.parametrize("component", [0, 1, 2])
@pytest.mark.parametrize("padding_value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("image_lens", [(1, 1), (1, 2), (1, 1, 2)])
@pytest.mark.parametrize("varlen", [False, True])
def test_nonfinite_padding_is_removed_before_attention_without_mutating_inputs(
    component, padding_value, image_lens, varlen
):
    plan, text, image, metadata = _attention_case(image_lens)
    text[component][0, 1] = padding_value
    original = tuple(tensor.clone() for tensor in text)
    attn = _DenseAttention(varlen=varlen)
    actual = run_mixfusion_packed_attention(attn, *image, metadata)
    torch.testing.assert_close(actual["image"], torch.ones_like(actual["image"]))
    for row, length in enumerate(plan.request_stream_lens["text"]):
        torch.testing.assert_close(actual["text"][row, :length], torch.ones_like(actual["text"][row, :length]))
        assert torch.count_nonzero(actual["text"][row, length:]) == 0
    assert all(torch.isfinite(tensor).all() for tensors in attn.inputs for tensor in tensors)
    for tensor, saved in zip(text, original):
        torch.testing.assert_close(tensor, saved, equal_nan=True)
    assert (plan.dense_attention_mask is not None) == (not varlen and len(set(image_lens)) == 1)
    if not varlen and image_lens == (1, 1, 2):
        assert len(attn.calls) == 2
        group_masks = [call.attn_mask for call in attn.calls]
        assert sum(mask is None for mask in group_masks) == 1
        masked_group = next(mask for mask in group_masks if mask is not None)
        assert torch.equal(masked_group, torch.tensor([[True, False, True], [True, True, True]]))


@pytest.mark.parametrize("varlen,mask_capable", [(True, True), (False, False)])
def test_other_attention_routes_do_not_build_dense_mask(varlen, mask_capable):
    plan, _, image, metadata = _attention_case()
    assert plan.dense_attention_mask is None
    actual = run_mixfusion_packed_attention(_DenseAttention(varlen=varlen, mask_capable=mask_capable), *image, metadata)
    torch.testing.assert_close(actual["image"], torch.ones_like(actual["image"]))
    assert plan.dense_attention_mask is None


@pytest.mark.parametrize("chunks_per_row", [1, 2])
@pytest.mark.parametrize("text_lens", [(2, 4, 1), (2, 2, 2), (6, 6, 6), (0, 0, 0)])
@pytest.mark.parametrize("stream_order", [("text", "image"), ("image", "text", "reference")])
@pytest.mark.parametrize("padding_value", [None, float("nan"), float("inf"), float("-inf")])
def test_uniform_dense_sdpa_matches_independent_attention(
    monkeypatch, mocker, chunks_per_row, text_lens, stream_order, padding_value
):
    """Exercise real Attention/SDPA on CPU and preserve contiguous stream outputs."""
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
        qkv = torch.randn(rows, width, 8, dim, generator=generator)
        if name != "image" and padding_value is not None:
            for row, length in enumerate(lengths[name]):
                qkv[row, length:] = padding_value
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
    monkeypatch.setattr(current_omni_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(current_omni_platform, "is_npu", lambda: False)
    monkeypatch.setattr(attention_layer, "get_attn_backend_for_role", lambda **_kwargs: (SDPABackend, None))
    monkeypatch.setattr(attention_layer, "build_parallel_attention_strategy", lambda **_kwargs: NoParallelAttention())
    attn = attention_layer.Attention(num_heads=4, num_kv_heads=2, head_size=dim, softmax_scale=dim**-0.5, causal=False)
    assert isinstance(attn.attention, SDPAImpl)
    backend_forward = mocker.spy(attn.attention, "forward_cuda")
    metadata = AttentionMetadata(
        extra={
            MIXFUSION_PLAN_KEY: plan,
            MIXFUSION_STREAMS_KEY: {name: tensors for name, tensors in streams.items() if name != "image"},
        }
    )
    assert plan.dense_attention_mask is None
    for _ in range(2):
        actual = attn(*streams["image"], metadata)
        for name in stream_order:
            assert actual[name].is_contiguous()
            torch.testing.assert_close(actual[name], expected[name], atol=1e-6, rtol=1e-5)
    assert backend_forward.call_count == 2
    first_mask = backend_forward.call_args_list[0].args[3].attn_mask
    assert first_mask is backend_forward.call_args_list[1].args[3].attn_mask
