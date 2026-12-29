# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Prompt construction and action decoding for single-step Ora inference."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from vllm.transformers_utils.repo_utils import get_hf_file_to_dict

from .action_decoder import OraActionDecoder

CAMERA_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
ACTION_TURN_TOKENS = 5


def action_token_window(model: str | Path, revision: str | None = None) -> tuple[int, int]:
    """``[start, end)`` of the action token ids, from a local checkpoint or a Hub repo id."""
    config = get_hf_file_to_dict("action_config.json", model, revision)
    if config is None:
        raise ValueError(f"{model} has no action_config.json; it is not an Ora checkpoint")
    if config["action_tokenizer"]["expected_n_tokens"] != ACTION_TURN_TOKENS:
        raise ValueError(f"Ora action turns are {ACTION_TURN_TOKENS} tokens; {model} declares another length")
    layout = config["token_layout"]
    start = layout["action_token_offset"]
    return start, start + layout["action_token_count"]


class OraPolicyIO:
    """Maps one robot observation to a vLLM prompt and five sampled action tokens back to a physical chunk."""

    def __init__(self, checkpoint_dir: str | Path) -> None:
        root = Path(checkpoint_dir)
        config = json.loads((root / "action_config.json").read_text())
        if config["action_protocol"] != "direct_action_v1" or config["state_norm_type"] != "quantile":
            raise ValueError(f"unsupported Ora action protocol in {root}")
        if config["action_norm_type"] != "quantile_regularize":
            raise ValueError(f"unsupported Ora action normalization {config['action_norm_type']!r}")
        self.action_token_offset, action_token_end = action_token_window(root)
        self.num_state_bins = config["state_tokenizer"]["num_bins"]
        self.zero_pad_state_bins = config["state_tokenizer"]["zero_pad_bin_indices"]

        embodiments = json.loads((root / "norm_stats.json").read_text())
        if len(embodiments) != 1:
            raise ValueError(f"expected norm stats for one embodiment in {root}, got {sorted(embodiments)}")
        (stats,) = embodiments.values()
        self._state_q01 = np.asarray(stats["state"]["q01"], dtype=np.float32)
        self._state_q99 = np.asarray(stats["state"]["q99"], dtype=np.float32)
        action = stats["action"]
        q01 = np.asarray(action["q01"], dtype=np.float32)
        q99 = np.asarray(action["q99"], dtype=np.float32)
        self._action_offset = np.asarray(action["offset"], dtype=np.float32)
        self._action_scale = np.maximum(np.abs(q01 - self._action_offset), np.abs(q99 - self._action_offset))
        self._action_scale[np.asarray(action["gripper_mask"], dtype=np.float32) == 1.0] = 1.0

        codec = config["action_tokenizer"]
        self.decoder = OraActionDecoder.from_checkpoint(root / codec["checkpoint_path"], codec["checkpoint_sha256"])
        if self.decoder.codebook_size != action_token_end - self.action_token_offset:
            raise ValueError("action tokenizer codebook does not match the checkpoint's action token count")
        if self.decoder.num_tokens != ACTION_TURN_TOKENS:
            raise ValueError(f"action tokenizer decodes {self.decoder.num_tokens} tokens, not {ACTION_TURN_TOKENS}")

    @property
    def num_action_tokens(self) -> int:
        return self.decoder.num_tokens

    def state_text(self, state: np.ndarray) -> str:
        state = np.asarray(state)
        if state.shape != self._state_q01.shape:
            raise ValueError(f"Ora expects a state of shape {self._state_q01.shape}, got {state.shape}")
        if not np.isfinite(state).all():
            raise ValueError("Ora state must be finite")
        norm = (state - self._state_q01) / (self._state_q99 - self._state_q01 + 1e-6) * 2.0 - 1.0
        n = self.num_state_bins
        bins = np.clip(np.digitize(norm, np.linspace(-1, 1, n + 1)[:-1]) - 1, 0, n - 1)
        width = len(str(n - 1)) if self.zero_pad_state_bins else 0
        return "State: " + " ".join(str(int(b)).zfill(width) for b in bins) + ";"

    def build_messages(self, state: np.ndarray, instruction: str) -> list[dict]:
        """One user turn: each camera label and image, the binned state, then the task text."""
        content = ""
        for key in CAMERA_KEYS:
            content += f"{key}: <|vision_start|><|image_pad|><|vision_end|>"
        content += self.state_text(state) + instruction
        return [{"role": "user", "content": content}]

    def build_prompt(
        self, tokenizer, images: Sequence[Image.Image], state: np.ndarray, instruction: str
    ) -> dict[str, object]:
        """vLLM prompt that opens an action turn; ``images`` follow ``CAMERA_KEYS`` order."""
        if len(images) != len(CAMERA_KEYS):
            raise ValueError(f"Ora expects {len(CAMERA_KEYS)} images ordered as {CAMERA_KEYS}, got {len(images)}")
        text = tokenizer.apply_chat_template(
            self.build_messages(state, instruction),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=True,
            is_action_generation=True,
        )
        return {"prompt": text, "multi_modal_data": {"image": list(images)}}

    def decode_actions(self, token_ids: Sequence[int]) -> np.ndarray:
        """Turn the five sampled vocabulary ids of an action turn into a physical ``(5, 20)`` chunk."""
        ids = torch.as_tensor(list(token_ids), dtype=torch.long) - self.action_token_offset
        if ids.shape != (self.num_action_tokens,):
            raise ValueError(f"expected {self.num_action_tokens} action tokens, got {len(token_ids)}")
        with torch.inference_mode():
            normalized = self.decoder(ids.unsqueeze(0))[0].numpy()
        return normalized * self._action_scale + self._action_offset
