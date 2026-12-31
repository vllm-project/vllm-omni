# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""DM1-Flash policy for the single-stage vLLM-Omni OpenPI runtime."""

from pathlib import Path

import numpy as np
import torch
from torch import nn

from vllm_omni.diffusion.data import DiffusionOutput, OmniDiffusionConfig
from vllm_omni.diffusion.models.pi.common import pipeline as helpers
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch

from .model import DM1Flash, sample_noise
from .processor import Processor, restore_tcp

get_dm1_flash_post_process_func = helpers.get_identity_post_process_func


class DM1FlashPipeline(nn.Module):
    def __init__(self, *, od_config: OmniDiffusionConfig, prefix: str = ""):
        super().__init__()
        self.od_config = od_config
        self.prefix = prefix
        if od_config.parallel_config.world_size != 1:
            raise ValueError("DM1-Flash requires one device per instance")
        directory = od_config.model
        if not directory:
            raise ValueError("DM1-Flash needs a checkpoint directory or Hub ID")
        if not Path(directory).is_dir():
            from vllm_omni.transformers_utils.repo_utils import hf_api

            directory = hf_api().snapshot_download(
                repo_id=directory,
                revision=od_config.revision,
                allow_patterns=["config.json", "model.safetensors", "norm_stats.json", "tokenizer.json"],
            )
        path = Path(directory)
        if not (path / "model.safetensors").is_file() or (path / "model.safetensors").stat().st_size < 1024:
            raise ValueError("Download the actual DM1-Flash checkpoint, not a Git LFS pointer")
        self.processor = Processor(path)
        self.model = DM1Flash.from_checkpoint(path, helpers.resolve_device())

    def load_weights(self, weights=()):
        """The checkpoint is loaded directly when the pipeline is constructed."""
        return None

    @torch.inference_mode()
    def forward(self, req: DiffusionRequestBatch, **kwargs) -> DiffusionOutput:
        if req.num_reqs != 1:
            raise ValueError("DM1-Flash requires one observation per request")
        params = req.sampling_params
        obs = (params.extra_args or {}).get("robot_obs")
        if obs is None:
            prompt = req.prompts[0]
            if isinstance(prompt, dict):
                prompt = prompt.get("prompt")
            if prompt == "dummy run":
                return DiffusionOutput(output={"actions": np.zeros((50, 14), dtype=np.float32)})
            return DiffusionOutput(error="DM1-Flash requires an OpenPI robot_obs")
        if helpers.resolve_num_inference_steps(params) not in (None, 10):
            raise ValueError("DM1-Flash requires ten flow steps")
        prompt, images, anchor = self.processor.prepare(obs)
        raw = self.model(prompt, images, sample_noise(params.seed))
        actions = restore_tcp(raw.cpu().numpy(), anchor, self.processor.limits)
        return DiffusionOutput(output={"actions": actions})
