# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""P-Image-OSS text encoder: MiniMax-H3's Qwen3-VL encoder, capturing several hidden states.

P-Image-OSS conditions on Qwen3-VL-4B through its text connector, which reads
the hidden states the reference gets from ``output_hidden_states=True``. The
MiniMax-H3 encoder returns only its last unnormalized layer, so these
subclasses add the capture and the final norm and inherit everything else:
the decoder layers, tensor parallelism, block offload and strict loading.

Text-to-image only: the vision tower is not built and image inputs are
rejected.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import nullcontext
from typing import Any

import torch

from vllm_omni.diffusion.models.minimax_h3.encoder import (
    MiniMaxH3Qwen3VLEncoder,
    MiniMaxH3Qwen3VLRMSNorm,
    MiniMaxH3Qwen3VLTextModel,
)
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3 import _SingleRankEncoderGroup


class PImageOSSQwen3VLTextModel(MiniMaxH3Qwen3VLTextModel):
    """Every decoder layer plus the final norm, returning the selected hidden states.

    ``hidden_state_indices`` use the numbering of HF ``output_hidden_states``:
    ``0`` is the embedding output, ``i`` the output of decoder layer ``i``
    (1-based), and ``num_hidden_layers`` the final normed state.
    """

    def __init__(
        self,
        group: Any,
        config: Any,
        hidden_state_indices: Sequence[int],
        dtype: torch.dtype,
        prefix: str = "text_encoder.text_model",
    ) -> None:
        num_layers = int(config.num_hidden_layers)
        super().__init__(group, config, num_layers, dtype, prefix=prefix)
        indices = tuple(hidden_state_indices)
        if not indices or any(not 0 <= index <= num_layers for index in indices):
            raise ValueError(f"hidden_state_indices must lie in [0, {num_layers}], got {indices}")
        self.hidden_state_indices = indices
        self.norm = MiniMaxH3Qwen3VLRMSNorm(config.hidden_size, eps=config.rms_norm_eps, dtype=dtype)

    def forward(  # type: ignore[override]
        self,
        inputs_embeds: torch.Tensor,
        positions: torch.Tensor,
    ) -> list[torch.Tensor]:
        """Run every layer without deepstack inputs; the last index is taken after the final norm."""
        wanted = set(self.hidden_state_indices)
        hidden_states = inputs_embeds
        captured = {0: hidden_states}
        position_embeddings = self.rotary_emb(hidden_states, positions)
        offloader = self.block_offloader
        with offloader.run() if offloader is not None else nullcontext():
            for layer_idx, decoder_layer in enumerate(self.layers):
                with offloader.layer(layer_idx) if offloader is not None else nullcontext(decoder_layer) as layer:
                    hidden_states = layer(hidden_states, position_embeddings=position_embeddings)
                if layer_idx + 1 in wanted:
                    captured[layer_idx + 1] = hidden_states
        captured[self.num_layers] = self.norm(hidden_states)
        return [captured[index] for index in self.hidden_state_indices]


class PImageOSSQwen3VLEncoder(MiniMaxH3Qwen3VLEncoder):
    """MiniMax-H3's Qwen3-VL encoder wrapper, loading P-Image-OSS's text encoder.

    ``encode_ids`` returns ``[len(hidden_state_indices), num_tokens, hidden]``,
    the stacked hidden states the text connector reads. Without text-encoder TP
    the encoder runs on a single-rank group.
    """

    def __init__(
        self,
        model_path: str,
        *,
        device: torch.device,
        load_model: bool,
        hidden_state_indices: Sequence[int],
        encoder_group: Any | None = None,
    ) -> None:
        encoder_group = encoder_group or _SingleRankEncoderGroup(rank=0)
        super().__init__(model_path, device=device, load_model=False, encoder_group=encoder_group)
        if not load_model:
            return

        from transformers import Qwen3VLConfig

        config = Qwen3VLConfig.from_pretrained(model_path, trust_remote_code=False)
        if getattr(config, "quantization_config", None):
            raise ValueError("P-Image-OSS does not support a quantized text encoder")
        self.image_token_id = int(config.image_token_id)
        self.video_token_id = int(config.video_token_id)
        self._tp_size = int(encoder_group.world_size)
        self.text_model = PImageOSSQwen3VLTextModel(
            encoder_group, config.text_config, hidden_state_indices, torch.bfloat16
        )
        self.text_model.to(dtype=torch.bfloat16)

    def _map_weight_name(self, name: str) -> tuple[str, str | int | None] | None:
        """Add the final norm and skip the vision tower, which text-to-image does not build."""
        if name == "model.language_model.norm.weight":
            return ("text_model.norm.weight", None)
        if name.startswith("model.visual."):
            return None
        return super()._map_weight_name(name)

    def _encode(
        self,
        input_ids: torch.Tensor,
        *,
        pixel_values: torch.Tensor | None = None,
        image_grid_thw: torch.Tensor | None = None,
        pixel_values_videos: torch.Tensor | None = None,
        video_grid_thw: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Text-only encode with M-RoPE positions equal to the token index on all three axes."""
        if any(x is not None for x in (pixel_values, image_grid_thw, pixel_values_videos, video_grid_thw)):
            raise NotImplementedError("P-Image-OSS image inputs are not supported yet")
        ids = input_ids.to(self.device_target, torch.long)[None]
        inputs_embeds = self.text_model.embed_tokens(ids)
        positions = torch.arange(ids.shape[1], device=ids.device).view(1, 1, -1).expand(3, 1, -1)
        hidden_states = self.text_model(inputs_embeds, positions)
        return torch.stack([h[0] for h in hidden_states])
