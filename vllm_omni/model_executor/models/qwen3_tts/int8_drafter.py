# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Marlin W8A16 self-drafter for the Qwen3-TTS Stage-0 Talker."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from vllm.config import VllmConfig
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import LinearBase
from vllm.model_executor.layers.quantization.base_config import QuantizeMethodBase
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

from vllm_omni.model_executor.layers.int8_draft_linear import Int8DraftLinear
from vllm_omni.platforms import current_omni_platform

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.block_table import BlockTables

    from .qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

__all__ = ["Int8DraftLinear", "Qwen3TTSInt8Drafter"]


class Qwen3TTSInt8Drafter:
    """Captured 1-token Marlin W8A16 Talker backbone sharing the BF16 target KV cache."""

    block_tables: BlockTables
    layer_names: list[str]

    def __init__(self, model: Qwen3TTSTalkerForConditionalGeneration, vllm_config: VllmConfig) -> None:
        self.model = model
        self.vllm_config = vllm_config
        self.linears: list[tuple[LinearBase, QuantizeMethodBase | None, Int8DraftLinear]] = [
            (layer, layer.quant_method, Int8DraftLinear(layer.weight))
            for block in model.model.layers
            for layer in block.modules()
            if isinstance(layer, LinearBase)
        ]
        if not self.linears:
            raise ValueError("Qwen3-TTS INT8 drafter found no LinearBase layers in talker.model.layers")
        self.graphs: dict[
            tuple[int, int],
            tuple[object, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, FlashAttentionMetadata],
        ] = {}

    def _run_eager_backbone(self, positions: torch.Tensor, inputs_embeds: torch.Tensor) -> torch.Tensor:
        hidden_states = inputs_embeds
        residual: torch.Tensor | None = None
        for layer in self.model.model.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        norm_out = self.model.model.norm(hidden_states, residual)
        if isinstance(norm_out, tuple):
            return norm_out[0]
        return norm_out

    def forward(
        self,
        batch_rows: torch.Tensor,
        starts: torch.Tensor,
        positions: torch.Tensor,
        feedback: torch.Tensor,
        max_context: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Replay or capture the 1-token INT8 Talker graph and return ``(hidden, logits)``."""
        num_reqs = int(batch_rows.shape[0])
        tables = self.block_tables
        slots = tables.slot_mappings[0].index_select(0, starts)
        if 8 < num_reqs < 16 and self.vllm_config.scheduler_config.max_num_seqs >= 16:
            padding = 16 - num_reqs
            batch_rows = torch.cat((batch_rows, batch_rows[-1:].expand(padding)))
            positions = torch.cat((positions, positions[-1:].expand(padding)))
            feedback = torch.cat((feedback, feedback[-1:].expand(padding, -1)))
            slots = torch.cat((slots, slots.new_full((padding,), -1)))
        n = int(batch_rows.shape[0])
        block_table = tables.input_block_tables[0].index_select(0, batch_rows)
        key = (n, max_context)
        entry = self.graphs.get(key)
        if entry is None:
            graph = None
            static_positions = torch.empty_like(positions)
            static_feedback = torch.empty_like(feedback)
            meta = FlashAttentionMetadata(
                n,
                1,
                torch.arange(n + 1, dtype=torch.int32, device=positions.device),
                max_context,
                torch.empty(n, dtype=torch.int32, device=positions.device),
                torch.empty_like(block_table),
                torch.empty_like(slots),
                num_decode_reqs=n,
                num_decode_tokens=n,
            )
            hidden_out: torch.Tensor | None = None
            logits_out: torch.Tensor | None = None
        else:
            graph, hidden_out, logits_out, static_positions, static_feedback, meta = entry
        static_positions.copy_(positions)
        static_feedback.copy_(feedback)
        meta.block_table.copy_(block_table)
        meta.slot_mapping.copy_(slots)
        meta.seq_lens.copy_(positions.to(torch.int32) + 1)
        if graph is None:
            metadata = dict.fromkeys(self.layer_names, meta)
            mappings = dict.fromkeys(self.layer_names, meta.slot_mapping)

            def capture() -> None:
                nonlocal hidden_out, logits_out
                with set_forward_context(
                    metadata,
                    self.vllm_config,
                    num_tokens=n,
                    slot_mapping=mappings,
                    skip_compiled=True,
                ):
                    hidden_out = self._run_eager_backbone(static_positions, static_feedback.clone())
                    logits_out = self.model.logits_processor(self.model.lm_head, hidden_out)

            for layer, _, draft in self.linears:
                layer.quant_method = draft
            try:
                capture()
                captured = current_omni_platform.capture_graph(capture)
            finally:
                for layer, target, _ in self.linears:
                    layer.quant_method = target
            if captured is None or hidden_out is None or logits_out is None:
                raise RuntimeError("Qwen3-TTS INT8 drafter failed to capture CUDA graph")
            graph = captured
            self.graphs[key] = (graph, hidden_out, logits_out, static_positions, static_feedback, meta)
        assert hidden_out is not None and logits_out is not None
        graph.replay()  # type: ignore[attr-defined]
        return hidden_out[:num_reqs].clone(), logits_out[:num_reqs].clone()
