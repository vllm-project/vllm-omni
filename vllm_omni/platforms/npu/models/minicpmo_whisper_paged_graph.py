# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""NPUGraph replay of the paged Whisper transformer for colocated duplex."""

from types import SimpleNamespace

import torch
import torch_npu

from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_whisper_paged import BLOCK_SIZE
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

PAGED_GRAPH_CAPS: tuple[int, ...] = (256, 512, 1024, 1536)
PAGED_GRAPH_BATCHES: tuple[int, ...] = (1, 2)
_STEADY_UNIT_LENGTH = 50


class WhisperPagedTransformerGraph:
    """Replay the steady paged unit; return ``None`` for shapes it cannot serve."""

    def __init__(self, encoder, history):
        self.encoder = encoder
        self.history = history
        self.runner = NPUExactGraphRunner(
            max_graphs=20, component_name="Whisper paged transformer", use_shared_pool=False
        )
        self._captured_shapes: set[tuple[int, int]] | None = None
        self._columns = {
            cap: torch.arange(cap, dtype=torch.int32, device=history.storage.device) for cap in PAGED_GRAPH_CAPS
        }

    def _attention_mask(self, width, cap, kv_lengths):
        blocked = self._columns[cap].view(1, 1, 1, cap) >= kv_lengths.view(width, 1, 1, 1)
        return blocked.expand(width, 1, _STEADY_UNIT_LENGTH, cap).contiguous()

    def run(self, hidden, lengths, batch):
        table, slots, _, totals = batch
        longest = max(totals)
        cap = next((cap for cap in self._columns if cap >= longest), None)
        if cap is None or any(length != _STEADY_UNIT_LENGTH for length in lengths):
            return None
        width = len(lengths)
        if self._captured_shapes is not None and (width, cap) not in self._captured_shapes:
            return None
        device_lengths = torch.tensor(totals, dtype=torch.int32).to(hidden.device)
        heads, head_dim = self.history.num_heads, self.history.head_dim
        blocks = cap // BLOCK_SIZE

        def compute(states, page_table, slot_map, kv_lengths):
            mask = self._attention_mask(width, cap, kv_lengths)
            for index, layer in enumerate(self.encoder.layers):
                key_cache, value_cache = self.history.layer_storage(index)
                attention = layer.self_attn
                residual = states
                normed = layer.self_attn_layer_norm(states)
                q, k, v = attention.q_proj(normed), attention.k_proj(normed), attention.v_proj(normed)
                query = (q * attention.scaling).reshape(-1, heads, head_dim).contiguous()
                key = k.contiguous().view_as(query)
                value = v.contiguous().view_as(query)
                torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_map, cache_mode="Norm")

                def gather(storage):
                    return (
                        storage.index_select(0, page_table.flatten().long())
                        .view(width, cap, heads, head_dim)
                        .transpose(1, 2)
                        .contiguous()
                    )

                qh = query.view(width, _STEADY_UNIT_LENGTH, heads, head_dim).transpose(1, 2).contiguous()
                attended = (
                    torch.nn.functional.scaled_dot_product_attention(
                        qh, gather(key_cache), gather(value_cache), attn_mask=~mask, dropout_p=0.0, scale=1.0
                    )
                    .transpose(1, 2)
                    .contiguous()
                )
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
    def precapture(self, shapes) -> bool:
        """Capture the steady shapes up front; an unsupported runner stays eager."""
        if not self.runner.is_supported() or not hasattr(torch.npu, "graph_pool_handle"):
            return False
        self.history.storage.zero_()
        shapes = tuple(shapes)
        for width, cap in shapes:
            if cap not in self._columns or not 0 < width <= self.history.slots:
                raise ValueError(f"Unsupported paged Whisper graph shape {(width, cap)}")
        for width, cap in shapes:
            sessions = [
                SimpleNamespace(
                    cache=self.history.new_session(),
                    past=cap - _STEADY_UNIT_LENGTH,
                    total=cap,
                    length=_STEADY_UNIT_LENGTH,
                )
                for _ in range(width)
            ]
            try:
                hidden = self.history.storage.new_zeros((width * _STEADY_UNIT_LENGTH, self.history.embed_dim))
                self.run(hidden, [_STEADY_UNIT_LENGTH] * width, self.history.prepare(sessions))
            finally:
                for entry in sessions:
                    self.history.release(entry.cache)
        self.runner.freeze()
        self._captured_shapes = set(shapes)
        torch.npu.synchronize()
        return self.runner.stats["captures"] > 0
