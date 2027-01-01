# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Single-observation DM1-Flash inference without a separate runtime or service."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from vllm_omni.diffusion.utils.hf_utils import is_dm1_flash_config

from .backbone import Backbone, rotary
from .expert import Expert
from .vision import Vision
from .weights import Weights


def validate_config(cfg):
    vlm = cfg["vlm_config"]
    text = vlm["text_config"]
    vision = vlm["vision_config"]
    action = cfg["action_config"]
    if not (
        is_dm1_flash_config(cfg)
        and cfg.get("chunk_size") == 50
        and cfg.get("action_dim") == 64
        and cfg.get("force_fp32_action_path") is True
        and cfg.get("prefix_layer_indices") == list(range(3, 32, 4))
        and text["layer_types"] == (["linear_attention"] * 3 + ["full_attention"]) * 8
        and text["linear_key_head_dim"] == text["linear_value_head_dim"] == 128
        and text["linear_num_value_heads"] == 32
        and text["linear_num_key_heads"] == 16
        and text["linear_conv_kernel_dim"] == 4
        and text["hidden_size"] == 2560
        and action["hidden_size"] == 2048
        and action["num_hidden_layers"] == 8
        and vision["patch_size"] == 16
        and vision["temporal_patch_size"] == 2
        and vision["spatial_merge_size"] == 2
        and vision["out_hidden_size"] == text["hidden_size"]
        and all(
            c["head_dim"] == 256
            and c["num_key_value_heads"] == 4
            and c["num_attention_heads"] == 16
            and c["partial_rotary_factor"] == 0.25
            and c["rope_parameters"]["rope_theta"] == 1e7
            and c["rope_parameters"]["mrope_section"] == [11, 11, 10]
            for c in (text, action)
        )
    ):
        raise ValueError("Expected the DM1-Flash Qwen3.5 checkpoint and eight action prefix layers")


def sample_noise(seed):
    generator = torch.Generator(device="cpu")
    if seed is None:
        generator.seed()
    else:
        generator.manual_seed(seed)
    return torch.randn(1, 50, 64, generator=generator, device="cpu", dtype=torch.float32)


class DM1Flash(nn.Module):
    def __init__(self, weights, config):
        super().__init__()
        self.vision = Vision(weights, config["vlm_config"]["vision_config"])
        self.backbone = Backbone(weights, config["vlm_config"]["text_config"])
        self.expert = Expert(weights, config["action_config"])
        weights.finish()

    @classmethod
    def from_checkpoint(cls, directory: Path, device: torch.device):
        config = json.loads((directory / "config.json").read_text())
        validate_config(config)
        with safe_open(directory / "model.safetensors", framework="pt", device="cpu") as source:
            weights = Weights(source, device, torch.bfloat16)
            return cls(weights, config).eval()

    @torch.inference_mode()
    def forward(self, prompt, images, noise):
        device = self.backbone.embed.device
        ids, image_rows, axes, offset = prompt
        features = self.vision(images.to(device))
        prefix = self.backbone(ids.to(device), image_rows.to(device), axes.to(device), features)
        positions = torch.arange(self.expert.horizon, device=device) + offset
        return self.expert(noise.to(device), prefix, rotary(positions, self.backbone.inv))[0]
