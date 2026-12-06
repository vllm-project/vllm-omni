# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Packed request-batched YuE2 NAR with independent varlen attention spans."""

from itertools import accumulate
from numbers import Integral

import torch
import torch.nn.functional as F

from vllm_omni.model_executor.models.yue2.yue2 import CachedNAR, PagedAcousticKV, _attention, _nar_kernels


class BatchedCachedNAR(CachedNAR):
    """Batch GEMMs over real tokens; cu_seqlens isolate each song's attention.

    There is no sequence padding. The two boundary tokens, rotary positions,
    condition KV and CPU noise remain request-local.
    """

    def __init__(self, model, chunks, pool=None, *, paged_views=None):
        if not chunks:
            raise ValueError("Batched NAR requires at least one chunk")
        self.model, self.chunks, self.pool = model, chunks, pool
        weight = next(model.vae2llm.parameters())
        self.device, self.dtype = weight.device, weight.dtype
        self.lengths = [len(chunk.noise) for chunk in chunks]
        self.query_offsets = list(accumulate([0, *(n + 2 for n in self.lengths)]))
        self.key_offsets = list(accumulate([0, *(len(c.ar_tokens) + len(c.noise) + 2 for c in chunks)]))
        self.max_query_length = max(n + 2 for n in self.lengths)
        self.max_key_length = max(b - a for a, b in zip(self.key_offsets, self.key_offsets[1:]))
        self.nar_length = self.query_offsets[-1]
        config = model.config
        shape = (
            int(config.num_hidden_layers),
            self.key_offsets[-1],
            int(config.num_key_value_heads),
            int(config.head_dim),
        )
        self.paged_views = paged_views
        self.paged_kv = None
        if paged_views is not None and (
            len(paged_views) != len(chunks) or any(view.layers is not paged_views[0].layers for view in paged_views)
        ):
            raise ValueError("Batched paged NAR requires one view per chunk in a shared KV pool")
        self.keys = torch.empty(shape, dtype=self.dtype, device=self.device) if paged_views is None else None
        self.values = torch.empty_like(self.keys) if self.keys is not None else None
        self.graph = None
        self.last_use = None

    def prefill_iter(self, prepared=None):
        members = []
        views = self.paged_views or [None] * len(self.chunks)
        for row, (chunk, start, end, view) in enumerate(
            zip(self.chunks, self.key_offsets, self.key_offsets[1:], views)
        ):
            if prepared is not None and prepared[row] is not None:
                member = prepared[row]
                if view is None:
                    stop = start + member.ar_length
                    self.keys[:, start:stop].copy_(member.keys[:, : member.ar_length])
                    self.values[:, start:stop].copy_(member.values[:, : member.ar_length])
                    member.keys = self.keys[:, start:end]
                    member.values = self.values[:, start:end]
            elif view is not None:
                view.wait_ready()
                member = CachedNAR(self.model, chunk, self.pool, paged_kv=view)
            else:
                member = CachedNAR(
                    self.model, chunk, self.pool, kv=(self.keys[:, start:end], self.values[:, start:end])
                )
                yield
            members.append(member)
        self.members = members
        if self.paged_views is not None:
            first = views[0]
            width = max(view.block_table.shape[1] for view in views)
            self.paged_kv = PagedAcousticKV(
                first.layers,
                torch.cat([F.pad(view.block_table, (0, width - view.block_table.shape[1])) for view in views]),
                torch.cat([view.seqused_k for view in views]),
                torch.cat([view.write_blocks for view in views]),
                torch.cat([view.write_offsets for view in views]),
                0,
                first.attention,
                first.fa_version,
            )
        nar_indices, frame_indices = [], []
        for member, query_start, key_start in zip(members, self.query_offsets, self.key_offsets):
            nar_indices.extend(range(key_start + member.ar_length, key_start + member.ar_length + member.nar_length))
            frame_indices.extend(range(query_start + 1, query_start + member.nar_length - 1))
        self.nar_indices = torch.tensor(nar_indices, device=self.device)
        self.frame_indices = torch.tensor(frame_indices, device=self.device)
        local = torch.cat([torch.arange(n + 2, device=self.device) for n in self.lengths])
        absolute = torch.cat(
            [
                torch.arange(member.ar_length, member.ar_length + member.nar_length, device=self.device)
                for member in members
            ]
        )
        cos, sin = self.model.rotary(absolute[None])
        self.cos, self.sin = cos[0], sin[0]
        self.pos_emb = self.model.latent_pos_embed(local.clamp(max=self.model.max_latent_frames - 1))
        self.query_lengths = torch.tensor([n + 2 for n in self.lengths], device=self.device)
        self.bounds_q = torch.tensor(self.query_offsets, dtype=torch.int32, device=self.device)
        self.bounds_k = torch.tensor(self.key_offsets, dtype=torch.int32, device=self.device)
        self.batch_flash = None
        self.flash_version = 2
        if self.device.type == "cuda" and self.paged_kv is None:
            from vllm.vllm_flash_attn import flash_attn_interface, flash_attn_varlen_func

            self.flash_version = 3 if members[0].fa3 is not None else 2
            if flash_attn_interface.is_fa_version_supported(self.flash_version):
                self.batch_flash = flash_attn_varlen_func

    def velocity(self, state, raw_t):
        if not isinstance(state, torch.Tensor):
            state = torch.cat(state)
        if isinstance(raw_t, list):
            raw_t = torch.tensor(raw_t, dtype=self.dtype, pin_memory=state.is_cuda).to(self.device, non_blocking=True)
        return super().velocity(state, raw_t)

    def _velocity(self, state, raw_t):
        model, config = self.model, self.model.config
        pre, post = _nar_kernels()
        eps = float(config.rms_norm_eps)
        heads, kv_heads = int(config.num_attention_heads), int(config.num_key_value_heads)
        x_nar = state.new_zeros((self.nar_length, state.shape[-1]))
        x_nar.index_copy_(0, self.frame_indices, state)
        if raw_t.ndim:
            raw_t = raw_t.repeat_interleave(self.query_lengths, output_size=self.nar_length)
        t = torch.sigmoid(raw_t)
        shift = model._timestep_shift
        shifted = shift * t / (1 + (shift - 1) * t)
        x = model.vae2llm(x_nar)
        x = x + model.time_embedder(shifted.expand(self.nar_length))
        x = x + self.pos_emb
        for index, weights in enumerate(model.nar_weights()):
            w_norm, w_qkv, w_q_norm, w_k_norm, w_o, w_mlp_norm, w_gate_up, w_down = weights
            q, k, v = pre(x, w_norm, w_qkv, w_q_norm, w_k_norm, self.cos, self.sin, eps, heads, kv_heads)
            if self.paged_kv is not None:
                h = self.paged_kv.attend(
                    index, q, k, v, self.bounds_q, max_q=self.max_query_length, max_k=self.max_key_length
                )
                x = post(x, h, w_o, w_mlp_norm, w_gate_up, w_down, eps)
                continue
            self.keys[index].index_copy_(0, self.nar_indices, k)
            self.values[index].index_copy_(0, self.nar_indices, v)
            if self.batch_flash is not None:
                h = self.batch_flash(
                    q,
                    self.keys[index],
                    self.values[index],
                    cu_seqlens_q=self.bounds_q,
                    cu_seqlens_k=self.bounds_k,
                    max_seqlen_q=self.max_query_length,
                    max_seqlen_k=self.max_key_length,
                    causal=False,
                    fa_version=self.flash_version,
                )
            else:
                # CPU/reference fallback also avoids a padded math-attention
                # batch. The large linear projections above remain batched.
                h = torch.cat(
                    [
                        _attention(q[qa:qb], self.keys[index, ka:kb], self.values[index, ka:kb], causal=False)
                        for qa, qb, ka, kb in zip(
                            self.query_offsets[:-1], self.query_offsets[1:], self.key_offsets[:-1], self.key_offsets[1:]
                        )
                    ]
                )
            x = post(x, h, w_o, w_mlp_norm, w_gate_up, w_down, eps)
        return model.llm2vae(model.model.norm(x[None]))[0].index_select(0, self.frame_indices)

    def solve_iter(self, steps=32):
        if isinstance(steps, bool) or not isinstance(steps, Integral) or steps < 1:
            raise ValueError("steps must be a positive integer")
        # Draws have already happened independently on CPU in song_chunks.
        state = torch.cat([chunk.noise for chunk in self.chunks]).to(
            device=self.device, dtype=self.dtype, non_blocking=True
        )
        dt = 1.0 / steps
        for step in range(steps):
            t = 1.0 - step * dt
            raw = torch.logit(torch.tensor(t, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
            first = self.velocity(state, raw)
            yield
            mid = state - first * (dt / 2)
            raw_mid = torch.logit(torch.tensor(t - dt / 2, dtype=torch.float64, device="cpu")).clamp(-20, 20).item()
            state = state - self.velocity(mid, raw_mid) * dt
            yield
        return state.float()

    def close(self):
        super().close()
        self.chunks = None
        self.nar_indices = self.frame_indices = None
