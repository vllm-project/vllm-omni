# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run independent replicated prefix queries while image inputs are in flight."""

from functools import partial

import torch

from ...backends.utils.piecewise_attn import build_segments


def prepare_prefix_attention(signature, device):
    """Prepare existing FA3 calls and one output slot, without a probe forward."""
    from ...backends.utils.fa import flash_attn_func, flash_attn_varlen_func, vllm_varlen_version_kwargs

    world, qkv, joint, placement, _, scale, _, packing = signature
    if packing is None or packing[0] != "piecewise" or placement != "front" or not joint:
        return None
    prefix = joint[0][0][1]
    image = world * qkv[0][0][1]
    spans = packing[1][0]
    version = vllm_varlen_version_kwargs(flash_attn_varlen_func)
    if (
        not prefix
        or joint[1][0][1] != prefix
        or not spans
        or spans[-1] != (prefix, prefix + image)
        or flash_attn_func is not None
        or flash_attn_varlen_func is None
        or version != {"fa_version": 3}
    ):
        return None
    segments = build_segments(spans, 0, prefix)
    if any(segment.kv_end > prefix for segment in segments):
        return None  # A prefix that attends image tokens must wait for IN.
    heads, dim = qkv[0][0][2] // world, qkv[0][0][3]
    return PrefixAttention(segments, prefix, image, heads, dim, scale, device, flash_attn_varlen_func, version)


class PrefixAttention:
    def __init__(self, segments, prefix, image, heads, dim, scale, device, function, version):
        self.prefix, self.image, self.scale = prefix, image, scale
        self.function, self.version = function, version
        self.output = torch.empty((1, prefix + image, heads, dim), dtype=torch.bfloat16, device=device)

        def lengths(q, k):
            return (
                torch.tensor([0, q], dtype=torch.int32, device=device),
                torch.tensor([0, k], dtype=torch.int32, device=device),
            )

        self.segments = tuple(
            (segment, *lengths(segment.q_end - segment.q_start, segment.kv_end)) for segment in segments
        )
        self.image_lengths = lengths(image, prefix + image)

    def outputs(self, widths: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
        first = 0
        result: list[torch.Tensor] = []
        for width in widths:
            result.append(self.output[:, :, first : first + width])
            first += width
        return tuple(result)

    def stage(self, query, key, value, first_head):
        """Preserve the native head count and split-K choice for short segments."""
        heads = self.output.shape[2]
        q, k, v = (tensor[:, :, first_head : first_head + heads] for tensor in (query, key, value))
        for segment, cuq, cuk in self.segments:
            self.function(
                q=q[:, segment.q_start : segment.q_end].flatten(0, 1),
                k=k[:, : segment.kv_end].flatten(0, 1),
                v=v[:, : segment.kv_end].flatten(0, 1),
                cu_seqlens_q=cuq,
                cu_seqlens_k=cuk,
                max_seqlen_q=segment.q_end - segment.q_start,
                max_seqlen_k=segment.kv_end,
                causal=segment.mode == "causal",
                softmax_scale=self.scale,
                out=self.output[:, segment.q_start : segment.q_end].flatten(0, 1),
                **self.version,
            )

    def bind(self, query, key, value, output):
        # Small head counts otherwise trigger split-K and a different reduction
        # order. Keep the unsplit arithmetic of the full-head image call.
        return partial(
            self.function,
            q=query[:, self.prefix :].flatten(0, 1),
            k=key.flatten(0, 1),
            v=value.flatten(0, 1),
            cu_seqlens_q=self.image_lengths[0],
            cu_seqlens_k=self.image_lengths[1],
            max_seqlen_q=self.image,
            max_seqlen_k=self.prefix + self.image,
            causal=False,
            softmax_scale=self.scale,
            num_splits=1,
            out=output[:, self.prefix :].flatten(0, 1),
            **self.version,
        )
