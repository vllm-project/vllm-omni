# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Flatten the released Alpamayo 2 Edge wrapper config for native Cosmos3-Edge."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from transformers import Cosmos3EdgeConfig


class Alpamayo2EdgeConfig(Cosmos3EdgeConfig):
    """Expose Edge's nested ``vlm_config`` to vLLM's Cosmos3-Edge runner.

    The released checkpoint wraps Cosmos3-Edge and stores the action expert
    beside it. vLLM needs the Cosmos3-Edge fields at the top level for
    multimodal sizing and KV allocation, while the original wrapper fields
    remain available to the model-owned expert hook.
    """

    model_type = "alpamayo2_edge"

    def __init__(
        self,
        *,
        vlm_config: Mapping[str, Any] | None = None,
        expert_config: Mapping[str, Any] | None = None,
        traj_ids: Mapping[str, int] | None = None,
        history_vocab_size: int = 1000,
        future_vocab_size: int = 3000,
        tokens_per_history_traj: int = 57,
        include_camera_ids: bool = True,
        **kwargs: Any,
    ) -> None:
        nested = dict(vlm_config or {})
        text_config = nested.pop("text_config", kwargs.pop("text_config", None))
        vision_config = nested.pop("vision_config", kwargs.pop("vision_config", None))
        for key in (
            "image_token_id",
            "video_token_id",
            "vision_start_token_id",
            "vision_end_token_id",
            "projector_hidden_size",
            "tie_word_embeddings",
        ):
            if key in nested:
                kwargs.setdefault(key, nested[key])
        super().__init__(
            text_config=text_config,
            vision_config=vision_config,
            **kwargs,
        )
        self.vlm_config = dict(vlm_config or {})
        self.expert_config = dict(expert_config or {})
        self.traj_ids = dict(traj_ids or {})
        self.history_vocab_size = history_vocab_size
        self.future_vocab_size = future_vocab_size
        self.traj_vocab_size = history_vocab_size + future_vocab_size
        self.tokens_per_history_traj = tokens_per_history_traj
        self.include_camera_ids = include_camera_ids
