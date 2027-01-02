# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-local CUDA graphs for the short KDA appends of LLaDA3.0-Live."""

from functools import partial
from itertools import accumulate

import torch
from vllm.model_executor.models import bailing_moe_v3 as bailing
from vllm.third_party.flash_linear_attention.ops.index import (
    prepare_chunk_indices,
    prepare_chunk_offsets,
    prepare_lens,
)
from vllm.third_party.flash_linear_attention.ops.utils import FLA_CHUNK_SIZE
from vllm.utils.gpu_sync_debug import gpu_sync_allowed

_APPEND_WIDTHS = (18, 17)


def _layouts(sizes):
    # vLLM orders decode rows first. An audio append can include a deferred im_end.
    # Bucket both total rows and leading decodes. Never pad recurrent state.
    for i, size in enumerate(sizes):
        for decodes in (0, *sizes[:i]):
            for width in _APPEND_WIDTHS:
                yield tuple(accumulate((1,) * decodes + (width,) * (size - decodes), initial=0))


def _layout(ctx, meta, sizes):
    if (
        meta is None
        or not meta.num_prefills
        or meta.spec_sequence_masks is not None
        or meta.checkpoint is not None
        or meta.num_decodes + meta.num_prefills not in sizes
        or (meta.num_decodes and meta.num_decodes not in sizes)
        or meta.num_actual_tokens > (meta.num_decodes + max(_APPEND_WIDTHS) * meta.num_prefills)
    ):
        return None
    cu = meta.non_spec_query_start_loc
    if cu is None or cu.numel() != meta.num_decodes + meta.num_prefills + 1 or cu.dtype != torch.int32:
        return None
    if cu.numel() == 2:
        return (0, meta.num_actual_tokens)
    # CUDA GDN metadata only exposes device offsets. Read once per forward,
    # never infer row boundaries from the padded token count or the mean.
    cache = ctx.additional_kwargs.setdefault("llada_kda_layouts", {})
    if cu not in cache:
        with gpu_sync_allowed():
            cache[cu] = tuple(cu.tolist())
    return cache[cu] if cache[cu][-1] == meta.num_actual_tokens else None


class _ChunkGraph:
    """One worker stream reuses these inputs and outputs serially across layers."""

    def __init__(self, layer, offsets, stream):
        device = stream.device
        shape = (1, offsets[-1], layer.local_num_heads, layer.head_dim)
        dtype = layer.model_config.dtype
        cu = torch.tensor(offsets, dtype=torch.int32, device=device)
        self.qkv = [torch.zeros(shape, dtype=dtype, device=device) for _ in range(3)]
        self.g = torch.zeros(shape, device=device, dtype=torch.float32)
        self.beta = torch.zeros(shape[:-1], device=device, dtype=torch.float32)
        self.state = torch.zeros(
            (len(offsets) - 1, *layer.get_state_shape()[1]), dtype=layer.get_state_dtype()[1], device=device
        )
        run = partial(
            bailing.chunk_kda,
            q=self.qkv[0],
            k=self.qkv[1],
            v=self.qkv[2],
            g=self.g,
            beta=self.beta,
            initial_state=self.state,
            output_final_state=True,
            use_qk_l2norm_in_kernel=True,
            safe_gate=layer.safe_gate,
            lower_bound=layer.lower_bound,
            cu_seqlens=cu,
            checkpoint_state=None,
            checkpoint_offsets=None,
        )
        run()
        # FLA's small tensor cache can evict these addresses after capture.
        self.layout = (
            cu,
            prepare_lens(cu),
            prepare_chunk_indices(cu, FLA_CHUNK_SIZE),
            prepare_chunk_offsets(cu, FLA_CHUNK_SIZE),
        )
        self.graph = torch.cuda.CUDAGraph()
        self.graph.capture_begin()
        try:
            self.out, self.last = run()
        finally:
            self.graph.capture_end()

    def replay(self, qkv, g, beta, state):
        for dst, src in zip(self.qkv, qkv, strict=True):
            dst.copy_(src)
        self.g.copy_(g)
        self.beta.copy_(beta)
        self.state.copy_(state)
        self.graph.replay()
        return self.out, self.last


class KDAGraphs:
    """Bind only this backbone's KDA prefill boundary. Keep native decode and checkpoints."""

    def __init__(self, backbone, sizes, device):
        self.sizes = frozenset(sizes)
        layers = [m for m in backbone.modules() if isinstance(m, bailing.BailingMoeV3KimiDeltaAttention)]
        self.layers = layers
        if not layers:
            return
        stream = torch.cuda.Stream(device=device)
        current = torch.cuda.current_stream(device)
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self.graphs = {key: _ChunkGraph(layers[0], key, stream) for key in _layouts(sizes)}
        current.wait_stream(stream)
        for layer in layers:
            layer._forward = partial(self._forward, layer)

    def release(self):
        for layer in self.layers:
            del layer._forward
        self.layers.clear()
        self.graphs = {}

    def _forward(self, layer, q_proj_states, k_proj_states, v_proj_states, g1, beta, core_attn_out):
        ctx = bailing.get_forward_context()
        meta = ctx.attn_metadata.get(layer.prefix) if isinstance(ctx.attn_metadata, dict) else None
        graph = None if torch.cuda.is_current_stream_capturing() else self.graphs.get(_layout(ctx, meta, self.sizes))
        if graph is None:
            return bailing.BailingMoeV3KimiDeltaAttention._forward(
                layer, q_proj_states, k_proj_states, v_proj_states, g1, beta, core_attn_out
            )

        # Mirror only the non-spec prefill around vLLM's module-level chunk_kda.
        # Convolution and both cache updates stay outside the graph.
        n = meta.num_actual_tokens
        indices = meta.non_spec_state_indices_tensor
        conv_state, recurrent = layer.kv_cache
        if not bailing.is_conv_state_dim_first():
            conv_state = conv_state.transpose(-1, -2)
        qkv = []
        for x, conv, history in zip(
            (q_proj_states, k_proj_states, v_proj_states),
            (layer.q_conv1d, layer.k_conv1d, layer.v_conv1d),
            conv_state.chunk(3, dim=-2),
            strict=True,
        ):
            y = bailing.causal_conv1d_fn(
                x[:n].transpose(0, 1),
                conv.weight.view(conv.weight.size(0), -1),
                conv.bias,
                activation="silu",
                conv_states=history,
                has_initial_state=meta.has_initial_state,
                cache_indices=indices,
                query_start_loc=meta.non_spec_query_start_loc,
                metadata=meta,
            )
            qkv.append(y.transpose(0, 1).reshape(1, n, layer.local_num_heads, layer.head_dim))
        active = recurrent[..., : layer.head_dim]
        state = active[indices]
        state.masked_fill_(~meta.has_initial_state[:, None, None, None], 0)
        out, last = graph.replay(qkv, g1[:, :n], beta[:, :n], state)
        active[indices] = last
        core_attn_out[:, :n].copy_(out)
