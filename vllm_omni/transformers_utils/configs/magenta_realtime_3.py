# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Scheduler metadata for Google's config-less MRT3 Base checkpoint."""

from transformers import AutoConfig, PretrainedConfig


class MagentaRealtime3Config(PretrainedConfig):
    model_type = "magenta_realtime_3"

    def __init__(self, mrt3_graph_sizes=(), **kwargs):
        kwargs.setdefault("architectures", ["MagentaRT3ForConditionalGeneration"])
        kwargs.setdefault("tie_word_embeddings", False)
        super().__init__(**kwargs)
        self.mrt3_graph_sizes = list(mrt3_graph_sizes)
        self.hidden_size = int(kwargs.get("hidden_size", 3072))
        self.intermediate_size = int(kwargs.get("intermediate_size", 8192))
        self.num_attention_heads = int(kwargs.get("num_attention_heads", 24))
        self.num_key_value_heads = int(kwargs.get("num_key_value_heads", self.num_attention_heads))
        self.head_dim = int(kwargs.get("head_dim", 128))
        self.num_hidden_layers = int(kwargs.get("num_hidden_layers", 10))
        self.vocab_size = int(kwargs.get("vocab_size", 12294))
        self.max_position_embeddings = int(kwargs.get("max_position_embeddings", 90112))
        self.sample_rate = 48000
        self.audio_channels = 2
        self.audio_frame_rate = 25


AutoConfig.register(MagentaRealtime3Config.model_type, MagentaRealtime3Config)
