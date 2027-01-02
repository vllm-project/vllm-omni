# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""BF16 Qwen3 codec transformer with worker-local vLLM FlashAttention pages."""

from copy import copy

import torch
from torch import nn
from transformers import Qwen3Config
from vllm.config.compilation import CompilationMode
from vllm.config.vllm import set_current_vllm_config
from vllm.forward_context import set_forward_context
from vllm.model_executor.models.qwen3 import Qwen3Model
from vllm.utils.torch_utils import set_default_torch_dtype
from vllm.v1.attention.backends.registry import AttentionBackendEnum

from .speech_slots import CAPACITY

_PAGE = 64
_PAGES = (CAPACITY + _PAGE - 1) // _PAGE


class PagedCodec(nn.Module):
    """Each live slot owns a block table. A separate slot prefills immutable headers."""

    def __init__(self, parent, talker, weights, embedding, device):
        super().__init__()
        # Stage 1 is a generation worker. A frame, unlike an outer scheduled
        # token, advances this model's positions. Isolate its attention layers.
        cfg = copy(parent)
        cfg.model_config = copy(parent.model_config)
        cfg.model_config.hf_config = Qwen3Config(**talker)
        cfg.model_config.hf_config.architectures = ["Qwen3ForCausalLM"]
        cfg.model_config.hf_text_config = cfg.model_config.hf_config
        cfg.model_config.model_arch_config = cfg.model_config.get_model_arch_config()
        cfg.model_config.dtype = torch.bfloat16
        cfg.compilation_config = copy(parent.compilation_config)
        cfg.compilation_config.static_forward_context = {}
        cfg.compilation_config.mode = CompilationMode.NONE
        cfg.cache_config = copy(parent.cache_config)
        cfg.cache_config.block_size = _PAGE
        cfg.cache_config.cache_dtype = "auto"
        cfg.attention_config = copy(parent.attention_config)
        cfg.attention_config.backend = AttentionBackendEnum.FLASH_ATTN
        cfg.quant_config = None
        self.cfg = cfg
        with set_current_vllm_config(cfg), torch.device(device), set_default_torch_dtype(torch.bfloat16):
            self.model = Qwen3Model(vllm_config=cfg, prefix="codec")
            params = {k.removeprefix("model."): v for k, v in weights.items()}
            self.register_buffer("head", params.pop("codec_head.weight").to(device, torch.bfloat16))
            params["embed_tokens.weight"] = embedding.bfloat16()
            loaded = self.model.load_weights(params.items())
            missing = set(dict(self.model.named_parameters())) - loaded
            if missing:
                raise ValueError(f"Incomplete codec backbone: {missing}")
        self.names = [layer.self_attn.attn.layer_name for layer in self.model.layers]

    def bind(self, count):
        # FlashAttention in vLLM 0.36 stores [block, head, token, K | V].
        # Keep one guard page for the masked legacy sentinel. It participates
        # in the stream's length and compaction only, never in attention.
        self.scratch = count
        self.pages = self.head.new_zeros((28, count + 1, _PAGES + 1, _PAGE, 8, 256))
        for layer, pages in zip(self.model.layers, self.pages, strict=True):
            layer.self_attn.attn.kv_cache = pages.flatten(0, 1).transpose(1, 2)
        self.table = (
            torch.arange((count + 1) * (_PAGES + 1), device=self.head.device, dtype=torch.int32)
            .view(count + 1, _PAGES + 1)[:, 1:]
            .contiguous()
        )
        return self.pages.flatten(2, 3)[:, :, _PAGE - 1 :]

    def unbind(self):
        for layer in self.model.layers:
            layer.self_attn.attn.kv_cache = self.head.new_empty(0)
        self.pages = self.table = None

    def _run(self, x, slots, positions, lengths, width):
        from vllm.v1.attention.backends.flash_attn import FlashAttentionMetadata

        blocks = self.table.index_select(0, slots)
        page = blocks.gather(1, (positions // _PAGE).view(-1, width))
        mapping = page.flatten().long() * _PAGE + positions % _PAGE
        meta = FlashAttentionMetadata(
            num_actual_tokens=len(x),
            max_query_len=width,
            query_start_loc=torch.arange(len(slots) + 1, device=x.device, dtype=torch.int32) * width,
            max_seq_len=_PAGE * _PAGES,
            seq_lens=lengths.int(),
            block_table=blocks,
            slot_mapping=mapping,
        )
        with set_forward_context(
            dict.fromkeys(self.names, meta),
            self.cfg,
            num_tokens=len(x),
            slot_mapping=dict.fromkeys(self.names, mapping),
        ):
            return self.model(input_ids=None, positions=positions, inputs_embeds=x.bfloat16())

    def prefill(self, header):
        n = header.size(1)
        slots = torch.tensor([self.scratch], device=header.device)
        h = self._run(header[0], slots, torch.arange(n, device=header.device), slots.new_full((1,), n), n)
        cache = self.pages[:, self.scratch].flatten(1, 2)[:, _PAGE - 1 : _PAGE + n].clone()
        return h[None].float(), tuple(x for layer in cache for x in layer.transpose(0, 1)[None].chunk(2, -1))

    def forward(self, inputs, slots, past):
        h = self._run(inputs[:, 0], slots, past - 1, past, 1)
        return h[:, None].float(), torch.nn.functional.linear(h, self.head)[:, None].float()
