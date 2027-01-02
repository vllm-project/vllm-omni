# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""On-demand Qwen3.5 staging for single-device MAGI-2 expert streaming."""

from __future__ import annotations

import torch
from torch import nn

from vllm_omni.diffusion.component_staging import (
    PinnedModuleStager,
    enable_text_encoder_staging,
    offload_encoder_layers,
)


def _stage_checkpoint_layer(layer: nn.Module, device: torch.device, copy_stream: torch.Stream) -> None:
    stage = PinnedModuleStager(layer, device, pin_memory=False, copy_stream=copy_stream)
    layer.register_forward_pre_hook(lambda module, args: stage.load())
    layer.register_forward_hook(lambda module, args, output: stage.offload(), always_call=True)


class StreamedTextEncoder(nn.Module):
    """Stage Qwen's visual tower and embeddings while streaming decoder layers."""

    def __init__(
        self, module: nn.Module, device: str | torch.device, *, pin_memory: bool, keep_checkpoint_views: bool = False
    ) -> None:
        super().__init__()
        self.module = module
        target = torch.device(device)
        qwen = module.get_submodule("model")
        language = qwen.get_submodule("language_model")
        layers = language.get_submodule("layers")
        if not isinstance(layers, nn.ModuleList) or len(layers) < 2:
            raise ValueError("MAGI-2 requires at least two Qwen decoder layers for layerwise offload")

        remainder = [child for child in qwen.children() if child is not language]
        remainder.extend(child for child in language.children() if child is not layers)
        self._stager = PinnedModuleStager(remainder, target, pin_memory=pin_memory)
        if keep_checkpoint_views:
            for layer in layers:
                _stage_checkpoint_layer(layer, target, self._stager.copy_stream)
        else:
            enable_text_encoder_staging(self, layers, target, pin_memory=pin_memory)

    def load_to_device(self) -> None:
        self._stager.load()

    def offload_to_cpu(self) -> None:
        offload_encoder_layers(self)
        self._stager.offload()

    def to(self, *_args: object, **_kwargs: object) -> StreamedTextEncoder:
        """Keep generic pipeline placement from moving staged tensors."""
        return self

    def forward(self, *args: object, **kwargs: object) -> object:
        return self.module(*args, **kwargs)
