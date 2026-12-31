# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Optional single-stream parity kernels for the published BF16 Thinker.

Uses inclusionAI/LLaDA3.0-Live (978590d, hf/ on PYTHONPATH). Only the
arithmetic kernels are imported. vLLM owns weights, sampling and cache pages.
"""

from functools import partial
from types import SimpleNamespace

import torch
from llada_live_thinker.decoding_llada_live import prefill_chunks
from llada_live_thinker.experts_llada_live import Dense, Experts
from llada_live_thinker.gates_llada_live import residual_norm
from llada_live_thinker.modeling_llada_live_cuda import _KDA, _MLA
from torch.nn import functional as F
from vllm.forward_context import get_forward_context


class _Dense(Dense):
    def __init__(self, mlp):
        self.gate_up = mlp.gate_up_proj.weight
        self.down_proj = partial(F.linear, weight=mlp.down_proj.weight)


class _Experts(Experts):
    def __init__(self, mlp):
        self.router_weight = mlp.gate.weight
        self.expert_bias = mlp.gate.expert_bias
        self.shared_experts = _Dense(mlp.shared_experts)
        bank = mlp.experts.routed_experts
        self.w13 = bank.w13_weight
        self.w2 = bank.w2_weight
        if self.w13.shape != (128, 1024, 1536) or self.w2.shape != (128, 1536, 512):
            raise ValueError("Expected unpacked TP1 gate/up and down expert weights")


class _CausalKDA(_KDA):
    def __init__(self, index, attn):
        self.i = index
        parts = [attn.qkvb_proj] if attn.qkvb_proj is not None else [attn.qkv_proj, attn.b_proj]
        self.qkvbfg = torch.cat([m.weight for m in (*parts, attn.f_proj, attn.g_proj)])
        self.conv = torch.cat([m.weight[:, 0] for m in (attn.q_conv1d, attn.k_conv1d, attn.v_conv1d)]).float()
        self.A_log = attn.A_log.flatten()
        self.dt_bias = attn.dt_bias
        self.o_norm = attn.o_norm
        self.o_proj = partial(F.linear, weight=attn.o_proj.weight)


def _mla(i, attn):
    q, kv = attn.fused_qkv_a_proj.weight.split([256, 576])
    return _MLA(
        i,
        SimpleNamespace(
            q_a_proj=SimpleNamespace(weight=q),
            kv_a_proj_with_mqa=SimpleNamespace(weight=kv),
            q_b_proj=attn.q_b_proj,
            q_a_layernorm=attn.q_a_layernorm,
            kv_a_layernorm=attn.kv_a_layernorm,
            kv_b_proj=attn.kv_b_proj,
            g_proj=partial(F.linear, weight=attn.g_proj.weight),
            dense=partial(F.linear, weight=attn.dense.weight),
        ),
    )


class ParityKernels:
    """Use the HF reduction order with the scheduler's live KDA and MLA slots."""

    def __init__(self, model, capacity: int):
        # HF reserves 32 scratch positions. Even masked columns affect BF16
        # reductions for one-token decode and the deferred im_end commit.
        self.decode_width = capacity + 32
        self.layers = model.model.layers
        self.norm = model.model.norm.weight
        self.attention = []
        self.mlp = []
        self.kda = []
        self.mla = []
        for i, layer in enumerate(self.layers):
            a = layer.self_attn
            if i % 4 == 3:
                self.attention.append(_mla(i, a))
                self.mla.append(a.mla_attn.mla_attn)
            else:
                self.attention.append(_CausalKDA(len(self.kda), a))
                self.kda.append(a)
            self.mlp.append(_Experts(layer.mlp) if i else _Dense(layer.mlp))
        self.slots = {}
        self.graphs = {}

    def capture(self):
        from .thinker_graph import ThinkerGraph

        # Deferred im_end and the 17-token audio header are evaluated separately.
        self.graphs = {n: ThinkerGraph(self, n) for n in (1, 17)}

    @staticmethod
    def context(pos, width):
        theta = 6000000 ** (-torch.arange(0, 64, 2, device=pos.device, dtype=torch.float32) / 64)
        angle = pos[:, None, None].float() * theta
        mask = torch.arange(width, device=pos.device)[None, None, :] > pos[:, None, None]
        return pos, angle.cos(), angle.sin(), mask

    def block(self, x, residual, cache, context, start, stop):
        for i in range(start, stop):
            layer = self.layers[i]
            x, residual = residual_norm(x, residual, layer.input_layernorm.weight)
            x = self.attention[i](x, cache, "clean", [], context)
            x, residual = residual_norm(x, residual, layer.post_attention_layernorm.weight)
            x = self.mlp[i](x)
        if stop == len(self.layers):
            x = residual_norm(x, residual, self.norm)[0]
        return x, residual

    def __call__(self, embeds, positions, split, req_id, row, offset):
        ctx = get_forward_context()
        start = int(positions[0])
        end = start + len(embeds)
        slots = ctx.slot_mapping[self.mla[0].layer_name][offset : offset + len(embeds)].long()
        if start == 0:
            # The runner reuses its slot mapping buffer on the next step.
            self.slots[req_id] = slots.clone()
        elif req_id in self.slots and len(self.slots[req_id]) == start:
            self.slots[req_id] = torch.cat([self.slots[req_id], slots])
        else:
            raise ValueError("Expected one contiguous, non-preempted stream")

        # Pool strides may include page padding. The reference kernels expect
        # compact [1,3,6144] convolution and [1,16,128,128] recurrent tensors.
        device = embeds.device
        cache = SimpleNamespace(conv=[], state=[], slots=torch.zeros(1, dtype=torch.int32, device=device))
        pages = []
        for a in self.kda:
            idx = ctx.attn_metadata[a.prefix].non_spec_state_indices_tensor.reshape(-1)[row : row + 1].long()
            c, h = a.kv_cache
            if c.shape[-1] != 6144:
                c = c.transpose(-1, -2)
            pages.append((c, h, idx))
            cache.conv.append(c.index_select(0, idx) if start else c.new_zeros((1, 3, 6144)))
            cache.state.append(h.index_select(0, idx) if start else h.new_zeros((1, 16, 128, 128)))
        kv = [a.kv_cache.view(-1, 576) for a in self.mla]
        cache.kv = torch.stack([k.index_select(0, self.slots[req_id]) for k in kv])
        # GPU kernels use a half-split rotary tail. The pool uses interleaved pairs.
        cache.kv = F.pad(cache.kv, (0, 0, 0, self.decode_width - end))
        tail = cache.kv[..., 512:]
        tail.copy_(tail.unflatten(-1, (32, 2)).transpose(-1, -2).flatten(-2))
        chunks = []
        for lo, hi in ((0, split), (split, len(embeds))):
            for i, j in prefill_chunks(hi - lo):
                x = embeds[lo + i : lo + j].contiguous()
                pos = positions[lo + i : lo + j].long()
                width = self.decode_width if len(embeds) == 1 or (split == 1 and lo == 0) else start + lo + j
                context = self.context(pos, width)
                graph = self.graphs.get(len(x))
                if graph is not None and (len(x) != 1 or width == self.decode_width):
                    chunks.append(graph.run(self, x, cache, context))
                else:
                    chunks.append(self.block(x, None, cache, context, 0, len(self.layers))[0])
        for i, (c, h, idx) in enumerate(pages):
            c.index_copy_(0, idx, cache.conv[i])
            h.index_copy_(0, idx, cache.state[i])
        tail.copy_(tail.unflatten(-1, (2, 32)).transpose(-1, -2).flatten(-2))
        for k, values in zip(kv, cache.kv, strict=True):
            k.index_copy_(0, slots, values[start:end])
        return torch.cat(chunks)
