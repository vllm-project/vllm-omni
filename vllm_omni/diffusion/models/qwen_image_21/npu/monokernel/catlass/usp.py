# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CATLASS decode with attention and collectives between local launches."""

import copy

from vllm_omni.platforms.npu.monokernel.ulysses import UlyssesExchange

from .bf16.binding import _BRIDGE, _POST, _PRE, ExternalAttentionPlan


class SequencePlan(ExternalAttentionPlan):
    """One rank's target shard. All ranks must select the same execution mode."""

    def __init__(self, library, freqs, prefix_len, *, mode="bridge", peers=0, ulysses_group=None):
        super().__init__(library, freqs, prefix_len)
        if mode not in ("split", "bridge", "packed", "overlap"):
            raise ValueError(f"unknown CATLASS mode {mode}")
        self.mode = mode
        self.exchange = None
        self.peers = 0
        self.chunks = 1
        if mode in ("packed", "overlap"):
            self.chunks = 2 if mode == "overlap" else 1
            if ulysses_group is None:
                from vllm_omni.diffusion.distributed.parallel_state import get_sp_group

                ulysses_group = get_sp_group().ulysses_group
            self.peers = peers
            self.exchange = UlyssesExchange(self.qkv, peers, self.chunks, ulysses_group)
        self._phase = self._bind("q21_launch_sp", 4)
        self._dimensions = (self.peers, self.chunks)

    def __call__(self, x, blocks, weights, modulation, prefixes, metadata=None):
        if self.exchange is not None and metadata is not None:
            raise ValueError("use bridge mode for masked attention")
        if not weights or len(blocks) != len(weights) or len(weights) != len(prefixes):
            raise ValueError("expected one packed weight set and one prefix per block")
        if self.exchange is None:
            from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata

        for w, (key, value) in zip(weights, prefixes, strict=True):
            self._validate(x, w, modulation, key, value)
        for i, (block, w, (key, value)) in enumerate(zip(blocks, weights, prefixes, strict=True)):
            if i == 0 or self.mode == "split":
                self._run(_PRE, x, w, w, modulation)
            if self.exchange is None:
                q, k, v = self.qkv.unbind()
                md = copy.copy(metadata) if metadata is not None else AttentionMetadata()
                md.extra = md.extra.copy()
                md.joint_query = q[:, :0]
                md.joint_key, md.joint_value = key, value
                md.joint_strategy = "front"
                out = block.attn.attn(q, k, v, md).contiguous()
            else:
                out = self.exchange(key, value)
            out = self._attention_output(out)
            if self.mode == "split" or i + 1 == len(weights):
                x = self._run(_POST, x, w, w, modulation, out)
            else:
                x = self._run(_BRIDGE, x, w, weights[i + 1], modulation, out)
        return x
