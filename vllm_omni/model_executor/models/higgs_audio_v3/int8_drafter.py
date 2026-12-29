# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch
from vllm.forward_context import set_forward_context
from vllm.model_executor.layers.linear import LinearBase
from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

from vllm_omni.model_executor.layers.int8_draft_linear import Int8DraftLinear
from vllm_omni.platforms import current_omni_platform


class HiggsInt8Drafter:
    def __init__(self, model, vllm_config):
        self.model = model
        self.vllm_config = vllm_config
        self.linears = [
            (layer, layer.quant_method, Int8DraftLinear(layer.weight))
            for block in model.model.layers
            for layer in block.modules()
            if isinstance(layer, LinearBase)
        ]
        self.graphs = {}

    def forward(self, batch_rows, starts, positions, feedback, max_context):
        num_reqs = len(batch_rows)
        tables = self.block_tables
        slots = tables.slot_mappings[0].index_select(0, starts)
        if 8 < num_reqs < 16 and self.vllm_config.scheduler_config.max_num_seqs >= 16:
            padding = 16 - num_reqs
            batch_rows = torch.cat((batch_rows, batch_rows[-1:].expand(padding)))
            positions = torch.cat((positions, positions[-1:].expand(padding)))
            feedback = torch.cat((feedback, feedback[-1:].expand(padding, -1)))
            # Padded rows reuse valid attention inputs without writing to KV.
            slots = torch.cat((slots, slots.new_full((padding,), -1)))
        n = len(batch_rows)
        block_table = tables.input_block_tables[0].index_select(0, batch_rows)
        key = n, max_context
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
        else:
            graph, output, static_positions, static_feedback, meta = entry
        static_positions.copy_(positions)
        static_feedback.copy_(feedback)
        meta.block_table.copy_(block_table)
        meta.slot_mapping.copy_(slots)
        meta.seq_lens.copy_(positions + 1)
        if graph is None:
            metadata = dict.fromkeys(self.layer_names, meta)
            mappings = dict.fromkeys(self.layer_names, meta.slot_mapping)
            output = None

            def capture():
                nonlocal output
                with set_forward_context(
                    metadata, self.vllm_config, num_tokens=n, slot_mapping=mappings, skip_compiled=True
                ):
                    hidden = self.model._run_qwen3_layers_eager(static_positions, static_feedback.clone())
                    output = self.model.modality_head.generate(hidden)

            for layer, _, draft in self.linears:
                layer.quant_method = draft
            try:
                capture()
                graph = current_omni_platform.capture_graph(capture)
            finally:
                for layer, target, _ in self.linears:
                    layer.quant_method = target
            assert graph is not None
            # Replay references every metadata tensor, including query_start_loc.
            self.graphs[key] = graph, output, static_positions, static_feedback, meta
        graph.replay()
        return output[:num_reqs].clone()
