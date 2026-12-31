# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Joint prefill with the model's single-device or Ulysses attention."""

import copy

import torch

from .binding import _BRIDGE, _POST, _PRE, HEAD_DIM, HEADS, ExternalAttentionPlan


class PrefillPlan(ExternalAttentionPlan):
    def __init__(self, library, freqs, prefix_len):
        # Prefix rows are already in the joint sequence. There is no cached input.
        if not 0 <= prefix_len < freqs.shape[0]:
            raise ValueError("expected a nonempty target after the prefill prefix")
        super().__init__(library, freqs, 0)
        self._phase = self._bind("q21_launch_prefill", 3)
        self._dimensions = (prefix_len,)
        self.prefix_len = prefix_len

    def __call__(self, x, blocks, weights, modulation, cache, branch, metadata, *, ulysses=False):
        if not weights or len(blocks) != len(weights) or len(cache) != len(weights):
            raise ValueError("expected one packed weight set and one cache entry per block")
        for w in weights:
            self._validate_block(x, w, modulation, modulation_rows=2)

        # Each layer owns its prefix independently of the reusable joint QKV.
        # Allocate 4D so torch-npu keeps both views in a decode-compatible
        # format. Unbinding a 5D buffer would retain its NCDHW descriptor.
        # Publish after the whole stack succeeds so a retry cannot see a partial cache.
        prefixes = [
            torch.empty((2, self.prefix_len, HEADS, HEAD_DIM), dtype=x.dtype, device=x.device).chunk(2) for _ in weights
        ]
        x = self._run(_PRE, x, weights[0], weights[0], modulation, cache=prefixes[0])
        for i, (block, w) in enumerate(zip(blocks, weights, strict=True)):
            q, k, v = self.qkv.unbind()
            md = copy.copy(metadata)
            if ulysses and self.prefix_len:
                out = block.attn.ulysses_prefill(q, k, v, md, self.prefix_len)
            else:
                out = block.attn.attn(q, k, v, md)
            out = self._attention_output(out.contiguous())
            if i + 1 < len(weights):
                x = self._run(_BRIDGE, x, w, weights[i + 1], modulation, out, cache=prefixes[i + 1])
            else:
                x = self._run(_POST, x, w, w, modulation, out, cache=(None, None))
        for entry, (key, value) in zip(cache, prefixes, strict=True):
            entry.setdefault(branch, {}).update(key=key, value=value)
        return x
