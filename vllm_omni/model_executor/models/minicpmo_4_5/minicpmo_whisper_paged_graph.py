# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import torch
import torch_npu

from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

from .minicpmo_whisper_paged import BLOCK_SIZE


class WhisperPagedTransformerGraph:
    def __init__(self, encoder, history):
        self.encoder = encoder
        self.history = history
        self.runner = NPUExactGraphRunner(
            max_graphs=20, component_name="Whisper paged transformer", use_shared_pool=False
        )
        self._workspaces = {}
        self._shared_workspace = None
        self._only_captured_shapes = False
        self._columns = {
            cap: torch.arange(cap, dtype=torch.int32, device=history.storage.device) for cap in (256, 512, 1024, 1536)
        }

    def run(self, hidden, lengths, batch):
        table, slots, query_ends, totals = batch
        cap = next((cap for cap in self._columns if cap >= max(totals)), None)
        if cap is None or any(length != 50 for length in lengths):
            return None
        width = len(lengths)
        if self._only_captured_shapes and (width, cap) not in self._workspaces:
            return None
        device_lengths = torch.tensor(totals, dtype=torch.int32).to(hidden.device)
        heads, head_dim = self.history.num_heads, self.history.head_dim
        blocks = cap // BLOCK_SIZE

        def compute(states, page_table, slot_map, kv_lengths):
            blocked = self._columns[cap].view(1, 1, 1, cap) >= kv_lengths.view(width, 1, 1, 1)
            mask = blocked.expand(width, 1, 50, cap).contiguous()
            for index, layer in enumerate(self.encoder.layers):
                key_cache, value_cache = self.history._layers[index]
                attention = layer.self_attn
                residual = states
                normed = layer.self_attn_layer_norm(states)
                query = (attention.q_proj(normed) * attention.scaling).view(-1, heads, head_dim)
                key = attention.k_proj(normed).view_as(query)
                value = attention.v_proj(normed).view_as(query)
                torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_map, cache_mode="Norm")
                kwargs = dict(
                    query=query,
                    key=key_cache.flatten(2),
                    value=value_cache.flatten(2),
                    block_table=page_table,
                    input_layout="TND",
                    block_size=BLOCK_SIZE,
                    actual_seq_lengths=query_ends,
                    actual_seq_lengths_kv=[cap] * width,
                    atten_mask=mask,
                    num_heads=heads,
                    num_key_value_heads=heads,
                    scale=1.0,
                    sparse_mode=0,
                    pre_tokens=65535,
                    next_tokens=65535,
                    inner_precise=0,
                )
                shape = width, cap
                workspace = self._workspaces.get(shape)
                if workspace is None:
                    required = torch_npu._npu_fused_infer_attention_score_get_max_workspace(**kwargs)
                    if self._shared_workspace is None:
                        self._shared_workspace = required
                    shared = self._shared_workspace
                    work = shared if shared.dtype == required.dtype and shared.numel() >= required.numel() else required
                    workspace = work, torch.empty_like(query), torch.empty(1, dtype=query.dtype, device=query.device)
                    self._workspaces[shape] = workspace
                work, attended, lse = workspace
                torch_npu.npu_fused_infer_attention_score.out(workspace=work, out=[attended, lse], **kwargs)
                states = residual + attention.out_proj(attended.reshape_as(states))
                residual = states
                states = layer.activation_fn(layer.fc1(layer.final_layer_norm(states)))
                states = residual + layer.fc2(states)
            return (states,)

        (result,) = self.runner.run(
            "paged-whisper", (hidden, table[:, :blocks].contiguous(), slots, device_lengths), (width, cap), compute
        )
        return result

    @torch.inference_mode()
    def precapture(self, shapes):
        if not self.runner.is_supported() or not hasattr(torch.npu, "graph_pool_handle"):
            return False
        self.history.storage.zero_()
        for width, cap in shapes:
            if cap not in self._columns or not 0 < width <= self.history.slots:
                raise ValueError(f"Unsupported paged Whisper graph shape {(width, cap)}")
            inputs = [
                SimpleNamespace(cache=self.history.new_session(), past=cap - 50, total=cap, length=50)
                for _ in range(width)
            ]
            hidden = self.history.storage.new_zeros((width * 50, self.history.embed_dim))
            self.run(hidden, [50] * width, self.history.prepare(inputs))
            del inputs
        self.runner.freeze()
        self._only_captured_shapes = True
        torch.npu.synchronize()
        return self.runner.stats["captures"] > 0
