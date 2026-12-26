# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Configuration and forward adapter for graphed LTX2 audio denoising."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch._dynamo.exc import BackendCompilerFailed
from vllm.logger import init_logger

from .ltx2_audio_transformer import LTX2AudioStaticConditioning

logger = init_logger(__name__)


@dataclass(frozen=True)
class LTX2AudioCUDAGraphConfig:
    """Model-local configuration parsed from ``additional_config``."""

    enabled: bool = False
    max_entries: int = 4

    @classmethod
    def from_additional_config(cls, additional_config: Mapping[str, Any] | None) -> LTX2AudioCUDAGraphConfig:
        if additional_config is None:
            return cls()
        if not isinstance(additional_config, Mapping):
            raise TypeError("additional_config must be a mapping or None")

        if "ltx2_audio_cuda_graph" not in additional_config:
            return cls()
        raw = additional_config["ltx2_audio_cuda_graph"]
        if not isinstance(raw, Mapping):
            raise TypeError("additional_config.ltx2_audio_cuda_graph must be a mapping")

        unknown = set(raw) - {"enabled", "max_entries"}
        if unknown:
            names = ", ".join(sorted(str(name) for name in unknown))
            raise ValueError(f"Unknown LTX2 audio CUDA Graph option(s): {names}")

        enabled = raw.get("enabled", False)
        max_entries = raw.get("max_entries", 4)
        if type(enabled) is not bool:
            raise TypeError("additional_config.ltx2_audio_cuda_graph.enabled must be a bool")
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("additional_config.ltx2_audio_cuda_graph.max_entries must be a positive integer")
        return cls(enabled=enabled, max_entries=max_entries)


class LTX2AudioGraphForward(torch.nn.Module):
    """Rebuild prepared LTX conditioning from graph-managed tensor arguments."""

    def __init__(self, transformer: torch.nn.Module) -> None:
        super().__init__()
        self.transformer = transformer
        self.restore_eager: Callable[[], None] | None = None
        self.compile_warmup_pending = False

    def forward(
        self,
        *,
        audio_encoder_hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        if rotary_emb is not None:
            kwargs["audio_static_conditioning"] = LTX2AudioStaticConditioning(audio_encoder_hidden_states, rotary_emb)
        try:
            return self.transformer(audio_encoder_hidden_states=audio_encoder_hidden_states, **kwargs)
        except BackendCompilerFailed as exc:
            if self.restore_eager is None:
                raise
            self.restore_eager()
            self.restore_eager = None
            logger.warning("LTX2 audio lazy compilation failed; restored eager Transformer forwards: %s", exc)
            if torch.cuda.is_current_stream_capturing():
                raise  # GraphedForward retries after leaving the failed capture.
        return self.transformer(audio_encoder_hidden_states=audio_encoder_hidden_states, **kwargs)
