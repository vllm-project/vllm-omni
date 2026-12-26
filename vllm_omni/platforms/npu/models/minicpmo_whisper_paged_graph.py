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
        self.qkv = []
        for layer in encoder.layers:
            attention = layer.self_attn
            projections = (attention.q_proj, attention.k_proj, attention.v_proj)
            weight = torch.cat([projection.weight for projection in projections])
            bias = torch.cat(
                [
                    projection.bias
                    if projection.bias is not None
                    else projection.weight.new_zeros(projection.weight.size(0))
                    for projection in projections
                ]
            )
            self.qkv.append((weight, bias))
        self._workspaces: dict[tuple[int, int], tuple] = {}
        self._shared_workspace = None
        self._only_captured_shapes = False
        self._columns = {
            cap: torch.arange(cap, dtype=torch.int32, device=history.storage.device) for cap in PAGED_GRAPH_CAPS
        }

    def _attention_mask(self, width, cap, kv_lengths):
        blocked = self._columns[cap].view(1, 1, 1, cap) >= kv_lengths.view(width, 1, 1, 1)
        return blocked.expand(width, 1, _STEADY_UNIT_LENGTH, cap).contiguous()

    def _attention_kwargs(self, width, cap, query, key_cache, value_cache, page_table, query_ends, mask) -> dict:
        heads = self.history.num_heads
        return dict(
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

    def _size_shared_workspace(self, shapes) -> None:
        """Allocate one workspace large enough for the largest captured shape."""
        if not self.encoder.layers:
            return
        device = self.history.storage.device
        dtype = self.history.storage.dtype
        key_cache, value_cache = self.history.layer_storage(0)
        workspace = self._shared_workspace
        for width, cap in shapes:
            blocks = cap // BLOCK_SIZE
            page_table = torch.zeros((width, blocks), dtype=torch.int32, device=device)
            query_ends = [_STEADY_UNIT_LENGTH * i for i in range(1, width + 1)]
            kv_lengths = torch.full((width,), cap, dtype=torch.int32, device=device)
            mask = self._attention_mask(width, cap, kv_lengths)
            query = torch.empty(
                (width * _STEADY_UNIT_LENGTH, self.history.num_heads, self.history.head_dim),
                dtype=dtype,
                device=device,
            )
            kwargs = self._attention_kwargs(width, cap, query, key_cache, value_cache, page_table, query_ends, mask)
            required = torch_npu._npu_fused_infer_attention_score_get_max_workspace(**kwargs)
            if workspace is None or (required.dtype == workspace.dtype and required.numel() > workspace.numel()):
                workspace = required
        self._shared_workspace = workspace

    def run(self, hidden, lengths, batch):
        table, slots, query_ends, totals = batch
        longest = max(totals)
        cap = next((cap for cap in self._columns if cap >= longest), None)
        if cap is None or any(length != _STEADY_UNIT_LENGTH for length in lengths):
            return None
        width = len(lengths)
        if self._only_captured_shapes and (width, cap) not in self._workspaces:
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
                q, k, v = torch.nn.functional.linear(normed, *self.qkv[index]).chunk(3, dim=-1)
                query = (q * attention.scaling).reshape(-1, heads, head_dim).contiguous()
                key = k.contiguous().view_as(query)
                value = v.contiguous().view_as(query)
                torch_npu.npu_scatter_pa_kv_cache(key, value, key_cache, value_cache, slot_map, cache_mode="Norm")
                kwargs = self._attention_kwargs(width, cap, query, key_cache, value_cache, page_table, query_ends, mask)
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
    def precapture(self, shapes) -> bool:
        """Capture the steady shapes up front; an unsupported runner stays eager."""
        if not self.runner.is_supported() or not hasattr(torch.npu, "graph_pool_handle"):
            return False
        self.history.storage.zero_()
        shapes = tuple(shapes)
        for width, cap in shapes:
            if cap not in self._columns or not 0 < width <= self.history.slots:
                raise ValueError(f"Unsupported paged Whisper graph shape {(width, cap)}")
        self._size_shared_workspace(shapes)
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
        self._only_captured_shapes = True
        torch.npu.synchronize()
        return self.runner.stats["captures"] > 0
