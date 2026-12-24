# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch

from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner


def run_transformer(module, x):
    return module(x, past_key_values=None, use_cache=False, return_dict=True)[0]


def static_mask(module, x):
    from transformers.masking_utils import create_sliding_window_causal_mask

    pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
    mask = create_sliding_window_causal_mask(
        config=module.config, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos
    )
    return pos, mask


def run_transformer_layers(module, x, pos, mask):
    rotary = module.rotary_emb(x, pos)
    for layer in module.layers:
        out = layer(x, attention_mask=mask, position_ids=pos, past_key_values=None, position_embeddings=rotary)
        x = out[0] if isinstance(out, tuple) else out
    return x


class NPUMimiEncoderGraphRunner:
    """Capture only the Transformer. SEANet, downsampling and quantization run eagerly."""

    @classmethod
    def capture(cls, model):
        _, transformer, downsample = model.encoder_stages()
        cfg = transformer.config
        if (
            model.training
            or transformer.training
            or downsample is None
            or getattr(cfg, "use_streaming", False)
            or getattr(cfg, "_attn_implementation", None) != "sdpa"
            or (getattr(cfg, "rope_parameters", None) or {}).get("rope_type", "default") != "default"
            or not all(getattr(layer.self_attn, "is_causal", False) for layer in transformer.layers)
        ):
            return None
        p = next(transformer.parameters())
        if p.device.type != "npu" or p.dtype != torch.bfloat16:
            return None
        if not NPUExactGraphRunner.is_supported() or torch.npu.is_current_stream_capturing():
            return None
        return cls(model)

    def __init__(self, model):
        self.stages = model.encoder_stages()
        self.model = model
        transformer = self.stages[1]
        p = next(transformer.parameters())
        self.device = p.device
        self.buffers = {}
        self.constants = {}
        self.stream = torch.npu.current_stream(self.device)
        stream = torch.npu.Stream(device=self.device)
        stream.wait_stream(self.stream)
        for width in (1, 4):
            with torch.npu.stream(stream):
                x = torch.zeros(width, 192, transformer.config.hidden_size, device=self.device, dtype=p.dtype)
                pos, mask = self.constants[width] = static_mask(transformer, x)
                for _ in range(3):
                    run_transformer_layers(transformer, x, pos, mask)
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=stream):
                y = run_transformer_layers(transformer, x, pos, mask)
            stream.synchronize()
            self.buffers[width] = (graph, x, y)

        self.saved = tuple((p, p.data_ptr(), p.dtype, p.device) for p in self.bindings())

    def bindings(self):
        transformer = self.stages[1]
        return (*transformer.parameters(), *transformer.buffers())

    def can_replay(self, values: torch.Tensor) -> bool:
        if (
            self.model.training
            or self.stages[1].training
            or torch.is_grad_enabled()
            or values.device != self.device
            or values.dtype != torch.bfloat16
            or values.ndim != 3
            or not 1 <= values.shape[0] <= 4
            or values.shape[1] != 1
            or values.shape[2] <= 0
            or torch.npu.current_stream(self.device) != self.stream
            or torch.npu.is_current_stream_capturing()
            or self.stages != self.model.encoder_stages()
        ):
            return False
        current = self.bindings()
        return len(current) == len(self.saved) and all(
            old is new and old.data_ptr() == ptr and old.dtype == dtype and old.device == device
            for (old, ptr, dtype, device), new in zip(self.saved, current, strict=True)
        )

    def transform(self, hidden):
        n, t, _ = hidden.shape
        if n > 4 or t > 192:
            return run_transformer(self.stages[1], hidden)
        graph, x, y = self.buffers[1 if n == 1 else 4]
        x.zero_()
        x[:n, :t].copy_(hidden)
        graph.replay()
        return y[:n, :t].contiguous()

    def close(self) -> None:
        self.buffers.clear()
        self.constants.clear()

    def maybe_encode(self, values: torch.Tensor, num_quantizers: int) -> torch.Tensor | None:
        if not self.can_replay(values):
            return None
        return self.encode(values, num_quantizers)[:, :num_quantizers]

    def encode(self, values: torch.Tensor, num_quantizers: int) -> torch.Tensor:
        seanet, _, downsample = self.stages
        hidden = seanet(values, padding_cache=None).transpose(1, 2)
        out = self.transform(hidden)
        dense = downsample(out.transpose(1, 2), padding_cache=None)
        return self.model.quantizer.encode(dense, num_quantizers).transpose(0, 1)
