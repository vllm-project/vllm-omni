# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Packed request-batched YuE2 NAR with independent varlen attention spans."""

from itertools import accumulate
from numbers import Integral

import torch

from vllm_omni.model_executor.models.yue2.yue2 import (
    CachedNAR,
    PagedAcousticKV,
    _attention,
    _nar_kernels,
)


class BatchedCachedNAR(CachedNAR):
    """Batch GEMMs over real tokens; cu_seqlens isolate each song's attention.

    There is no sequence padding. The two boundary tokens, rotary positions,
    condition KV and CPU noise remain request-local. Batch one is dispatched
    to the original CachedNAR by the caller.
    """

    def __init__(self, model, chunks, pool=None, *, paged_views=None, graph_pool_obj=None):
        if not chunks or not isinstance(chunks, (list, tuple)):
            raise ValueError("Batched NAR requires a nonempty chunk sequence")
        self.model, self.chunks, self.pool = model, chunks, pool
        weight = next(model.vae2llm.parameters())
        self.device, self.dtype = weight.device, weight.dtype
        if paged_views is None:
            # Contiguous graphs own their chunk-specific KV buffers.
            graph_pool_obj = None
        self.graph_pool_obj = graph_pool_obj
        self.lengths = [len(chunk.noise) for chunk in chunks]
        self.query_offsets = list(accumulate([0, *(n + 2 for n in self.lengths)]))
        self.key_offsets = list(accumulate([0, *(len(c.ar_tokens) + len(c.noise) + 2 for c in chunks)]))
        self.nar_length = self.query_offsets[-1]
        self.graph_input_length = sum(self.lengths)
        self.rounded_query_length = (
            graph_pool_obj.roundup_query_length(self.nar_length) if graph_pool_obj is not None else self.nar_length
        )
        graph_entry = (
            graph_pool_obj.get_cached_graph(self.nar_length)
            if graph_pool_obj is not None and paged_views is not None
            else None
        )
        if graph_entry is not None:
            self.rounded_query_length = graph_entry.bucket
        self.compute_length = (
            graph_entry.bucket
            if graph_entry is not None
            else self.rounded_query_length
            if paged_views is not None
            else self.nar_length
        )
        self.paged_views = paged_views
        self.max_num_reqs = graph_pool_obj.max_num_reqs if graph_pool_obj is not None else len(chunks)
        if len(chunks) > self.max_num_reqs:
            raise ValueError("Batched NAR request count exceeds graph capacity")
        self.paged_kv = None
        if paged_views is not None and (
            len(paged_views) != len(chunks) or any(view.layers is not paged_views[0].layers for view in paged_views)
        ):
            raise ValueError("Batched paged NAR requires one shared KV pool")
        config = model.config
        shape = (
            int(config.num_hidden_layers),
            self.key_offsets[-1],
            int(config.num_key_value_heads),
            int(config.head_dim),
        )
        self.keys = torch.empty(shape, dtype=self.dtype, device=self.device) if paged_views is None else None
        self.values = torch.empty_like(self.keys) if self.keys is not None else None
        self.graph = None
        self.last_use = None

    def prefill_iter(self, prepared=None):
        members = []
        views = self.paged_views or [None] * len(self.chunks)
        for index, (chunk, start, end, view) in enumerate(
            zip(self.chunks, self.key_offsets[:-1], self.key_offsets[1:], views, strict=True)
        ):
            # The packed engine owns storage through the solve/cancellation event.
            if prepared is not None:
                member = prepared[index]
                if view is None:
                    stop = start + member.ar_length
                    self.keys[:, start:stop].copy_(member.keys[:, : member.ar_length])
                    self.values[:, start:stop].copy_(member.values[:, : member.ar_length])
            elif view is not None:
                view.wait_ready()
                member = CachedNAR(self.model, chunk, self.pool, paged_kv=view)
            else:
                member = CachedNAR(
                    self.model,
                    chunk,
                    self.pool,
                    kv=(self.keys[:, start:end], self.values[:, start:end]),
                )
            members.append(member)
            if view is None and prepared is None:
                yield
        self._members = members
        if self.paged_views is not None:
            first = views[0]
            block_size = first.layers[0][0].shape[1]
            width = (int(self.model.max_position_embeddings) + block_size - 1) // block_size
            block_table = torch.full(
                (self.max_num_reqs, width),
                self.graph_pool_obj.null_block_id if self.graph_pool_obj is not None else 0,
                dtype=first.block_table.dtype,
                device=self.device,
            )
            seqused_k = torch.zeros(self.max_num_reqs, dtype=first.seqused_k.dtype, device=self.device)
            padded_tables = []
            for view in views:
                padded = torch.full(
                    (1, width),
                    self.graph_pool_obj.null_block_id if self.graph_pool_obj is not None else 0,
                    dtype=view.block_table.dtype,
                    device=self.device,
                )
                padded[:, : view.block_table.shape[1]] = view.block_table
                padded_tables.append(padded)
            block_table[: len(views)] = torch.cat(padded_tables)
            seqused_k[: len(views)] = torch.cat([view.seqused_k for view in views])
            write_blocks = torch.full(
                (self.rounded_query_length,),
                self.graph_pool_obj.null_block_id if self.graph_pool_obj is not None else 0,
                dtype=first.write_blocks.dtype,
                device=self.device,
            )
            write_offsets = torch.zeros(self.rounded_query_length, dtype=first.write_offsets.dtype, device=self.device)
            valid_write_blocks = torch.cat([view.write_blocks for view in views])
            valid_write_offsets = torch.cat([view.write_offsets for view in views])
            write_blocks[: valid_write_blocks.numel()] = valid_write_blocks
            write_offsets[: valid_write_offsets.numel()] = valid_write_offsets
            self.paged_kv = PagedAcousticKV(
                first.layers,
                block_table,
                seqused_k,
                write_blocks,
                write_offsets,
                0,
                first.attention,
                first.fa_version,
                write_count=None,
            )
        nar_indices, frame_indices = [], []
        for member, query_start, key_start in zip(members, self.query_offsets, self.key_offsets):
            nar_indices.extend(range(key_start + member.ar_length, key_start + member.ar_length + member.nar_length))
            frame_indices.extend(range(query_start + 1, query_start + member.nar_length - 1))
        self.nar_indices = torch.tensor(nar_indices, device=self.device)
        self.frame_indices = torch.tensor(frame_indices, device=self.device)
        self.frame_indices_padded = torch.zeros(self.compute_length, dtype=torch.long, device=self.device)
        self.frame_indices_padded[: len(frame_indices)] = self.frame_indices
        self.query_lengths = torch.tensor([n + 2 for n in self.lengths], device=self.device)
        self.timestep_workspace = torch.zeros(self.compute_length, dtype=self.dtype, device=self.device)
        local = []
        absolute = []
        for member in members:
            local.extend(range(member.nar_length))
            absolute.extend(range(member.ar_length, member.ar_length + member.nar_length))
        padding = [0] * (self.compute_length - self.nar_length)
        self.position_ids = torch.tensor([absolute + padding, local + padding], device=self.device)
        if self.graph_pool_obj is not None:
            if self.graph_pool_obj.rotary_tables is None:
                positions = torch.arange(self.model.max_position_embeddings, device=self.device)
                self.graph_pool_obj.rotary_tables = tuple(
                    table[0].to(self.dtype) for table in self.model.rotary(positions[None])
                )
        self.bounds_q = torch.tensor(self.query_offsets, dtype=torch.int32, device=self.device)
        self.bounds_q_padded = torch.full(
            (self.max_num_reqs + 1,), self.nar_length, dtype=torch.int32, device=self.device
        )
        self.bounds_q_padded[: len(self.query_offsets)] = self.bounds_q

    def _graph_timesteps(self, raw_t: torch.Tensor | float) -> torch.Tensor:
        value = torch.as_tensor(raw_t, dtype=self.dtype, device=self.device)
        if value.ndim == 0:
            self.timestep_workspace.fill_(value)
            return self.timestep_workspace
        elif value.numel() == len(self.lengths):
            valid = value.reshape(-1).repeat_interleave(self.query_lengths, output_size=self.nar_length)
            self.timestep_workspace[: self.nar_length].copy_(valid)
        elif value.numel() == self.nar_length:
            self.timestep_workspace[: self.nar_length].copy_(value.reshape(-1))
        else:
            raise ValueError("Timestep shape does not match packed requests")
        self.timestep_workspace[self.nar_length :].zero_()
        return self.timestep_workspace

    def velocity(self, state, raw_t):
        if self.device.type == "cuda":
            slots = state.split(self.lengths) if isinstance(state, torch.Tensor) else state
            if len(slots) != len(self.lengths):
                raise ValueError("Expected one latent tensor per NAR request")
            addresses = []
            for slot, frames in zip(slots, self.lengths, strict=True):
                if (
                    slot.shape != (frames, 64)
                    or not slot.is_contiguous()
                    or slot.dtype != self.dtype
                    or slot.device != self.device
                ):
                    raise ValueError("Expected contiguous slot latents matching the model device and dtype")
                addresses.append(slot.data_ptr())
            addresses.extend([0] * (self.max_num_reqs - len(addresses)))
            if isinstance(raw_t, list):
                # One pinned transfer for the row pointers and their model-dtype timesteps.
                pointer_bytes = self.max_num_reqs * 8
                time_bytes = len(raw_t) * self.timestep_workspace.element_size()
                staging = torch.empty(pointer_bytes + time_bytes, dtype=torch.uint8, pin_memory=True)
                staging[:pointer_bytes].view(torch.int64).copy_(torch.tensor(addresses, dtype=torch.int64))
                staging[pointer_bytes:].view(self.dtype).copy_(torch.tensor(raw_t, dtype=self.dtype))
                metadata = staging.to(self.device, non_blocking=True)
                state = metadata[:pointer_bytes].view(torch.int64)
                raw_t = metadata[pointer_bytes:].view(self.dtype)
            else:
                state = torch.tensor(addresses, dtype=torch.int64, pin_memory=True).to(self.device, non_blocking=True)
        elif not isinstance(state, torch.Tensor):
            state = torch.cat(state)
        times = self._graph_timesteps(raw_t)
        velocity = super().velocity(state, times)
        return velocity[: self.graph_input_length]

    def _velocity(self, state, raw_t):
        model, config = self.model, self.model.config
        pre, post = _nar_kernels()
        eps = float(config.rms_norm_eps)
        heads, kv_heads = int(config.num_attention_heads), int(config.num_key_value_heads)
        if state.ndim == 1 and state.dtype == torch.int64:
            from vllm.triton_utils import triton

            from .slot_gather import gather_slot_queries

            x_nar = self.timestep_workspace.new_empty((self.compute_length, 64))
            gather_slot_queries[(self.compute_length,)](
                state, self.bounds_q_padded, x_nar, self.max_num_reqs, triton.next_power_of_2(self.max_num_reqs), 64
            )
        elif state.ndim != 2:
            raise ValueError("Batched NAR state must have shape [sum(frames), hidden]")
        else:
            if state.shape[0] < self.graph_input_length:
                raise ValueError("Batched NAR state is shorter than the packed latent input")
            x_nar = state.new_zeros((self.compute_length, state.shape[-1]))
            x_nar.index_copy_(0, self.frame_indices, state[: self.graph_input_length])
        if raw_t.ndim == 1:
            if raw_t.numel() == len(self.lengths):
                raw_t = raw_t.repeat_interleave(self.query_lengths, output_size=self.nar_length)
                self.timestep_workspace[: self.nar_length].copy_(raw_t)
                self.timestep_workspace[self.nar_length :].zero_()
                raw_t = self.timestep_workspace
            elif raw_t.numel() != self.compute_length:
                raise ValueError("Timestep shape does not match packed query workspace")
        elif raw_t.ndim == 0:
            raw_t = raw_t.expand(self.compute_length)
        else:
            raw_t = torch.cat([raw_t[: self.nar_length], raw_t.new_zeros(self.compute_length - self.nar_length)])
        t = torch.sigmoid(raw_t)
        shift = model._timestep_shift
        shifted = shift * t / (1 + (shift - 1) * t)
        x = model.vae2llm(x_nar)
        x = x + model.time_embedder(shifted)
        if self.graph_pool_obj is None:
            cos, sin = model.rotary(self.position_ids[:1])
            cos, sin = cos[0].to(self.dtype), sin[0].to(self.dtype)
        else:
            cos, sin = (table[self.position_ids[0]] for table in self.graph_pool_obj.rotary_tables)
        x = x + model.latent_pos_embed(self.position_ids[1].clamp(max=model.max_latent_frames - 1)).to(self.dtype)
        for index, weights in enumerate(model.nar_weights()):
            w_norm, w_qkv, w_q_norm, w_k_norm, w_o, w_mlp_norm, w_gate_up, w_down = weights
            q, k, v = pre(x, w_norm, w_qkv, w_q_norm, w_k_norm, cos, sin, eps, heads, kv_heads)
            if self.paged_kv is not None:
                h = self.paged_kv.attend(
                    index,
                    q,
                    k,
                    v,
                    self.bounds_q_padded,
                    max_q=self.compute_length,
                    max_k=int(model.max_position_embeddings),
                )
                x = post(x, h, w_o, w_mlp_norm, w_gate_up, w_down, eps)
                continue
            self.keys[index].index_copy_(0, self.nar_indices, k)
            self.values[index].index_copy_(0, self.nar_indices, v)
            h = torch.cat(
                [
                    _attention(q[qa:qb], self.keys[index, ka:kb], self.values[index, ka:kb], causal=False)
                    for qa, qb, ka, kb in zip(
                        self.query_offsets[:-1], self.query_offsets[1:], self.key_offsets[:-1], self.key_offsets[1:]
                    )
                ]
            )
            x = post(x, h, w_o, w_mlp_norm, w_gate_up, w_down, eps)
        latent = model.llm2vae(model.model.norm(x[None]))[0].index_select(0, self.frame_indices_padded)
        return latent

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
        self.paged_views = None
        self.nar_indices = self.frame_indices = self.query_lengths = None
