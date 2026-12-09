# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Encoder CUDA graph manager that replays a group only when one graph holds it."""

from typing import Any

import torch
from vllm.logger import init_logger
from vllm.v1.worker.encoder_cudagraph import EncoderCudaGraphManager
from vllm.v1.worker.encoder_cudagraph_defs import EncoderItemSpec

logger = init_logger(__name__)


def create_single_replay_encoder_manager(vllm_config, device: torch.device, dtype: torch.dtype, model):
    """Build the single-replay manager, using Ascend ACL graphs on NPU."""
    if device.type == "npu":
        from vllm_omni.platforms.npu.models.qwen3_omni_encoder_graphs import SingleReplayEncoderNpuGraphManager

        manager_cls = SingleReplayEncoderNpuGraphManager
    else:
        manager_cls = SingleReplayEncoderCudaGraphManager
    return manager_cls(vllm_config=vllm_config, device=device, dtype=dtype, model=model)


def install_single_replay_encoder_manager(model, vllm_config, device: torch.device, dtype: torch.dtype, encoder_runner):
    """Swap vLLM's generic manager for the single-replay one.

    Model Runner V2 constructs ``EncoderCudaGraphManager`` inside ``ModelState``
    and replays it from ``EncoderRunner``. Models that set
    ``encoder_cudagraph_single_replay`` need one graph per group, so replace
    that manager before capture. A missing runner or manager means encoder
    graphs are off and there is nothing to replace.
    """
    if encoder_runner is None or not getattr(model, "encoder_cudagraph_single_replay", False):
        return
    manager = getattr(encoder_runner, "cudagraph_manager", None)
    if manager is None or isinstance(manager, SingleReplayEncoderCudaGraphManager):
        return
    encoder_runner.cudagraph_manager = create_single_replay_encoder_manager(vllm_config, device, dtype, model)


class SingleReplayEncoderCudaGraphManager(EncoderCudaGraphManager):
    """Replay an encoder group only when one captured graph holds all of it.

    Upstream ``EncoderCudaGraphManager`` already executes a fitting batch in a
    single replay per path, so fitting groups delegate to ``super().execute``.
    When a group exceeds the captured bounds or is ineligible for graph replay,
    returning ``None`` hands the whole group back to ``EncoderRunner`` for one
    ``embed_multimodal`` call instead of per-path eager execution inside the
    manager. A video whose frames are independent splits into frame chunks and
    replays the captured graph on each chunk. Models opt in by setting
    ``encoder_cudagraph_single_replay``.
    """

    def __init__(self, vllm_config, device: torch.device, dtype: torch.dtype, model):
        super().__init__(vllm_config, device, dtype, model)
        # Upstream regenerates a path that has its own minimum budget from the
        # maximum of an explicit encoder_cudagraph_token_budgets only; a model
        # may derive that path's budgets from the whole list instead.
        user_budgets = list(vllm_config.compilation_config.encoder_cudagraph_token_budgets or [])
        path_budgets = getattr(model, "get_encoder_cudagraph_path_budgets", None)
        if user_budgets and path_budgets is not None:
            for path, budgets in self.path_token_budgets.items():
                derived = path_budgets(path, user_budgets)
                if derived is None:
                    continue
                if not derived:
                    raise ValueError(f"Encoder CUDA graph path {path!r} has no budget in {user_budgets}")
                self.path_token_budgets[path] = ([0] if budgets and budgets[0] == 0 else []) + derived
        # A model may cap one path's budgets below the shared maximum, which
        # explicit encoder_cudagraph_token_budgets otherwise raise for every path.
        path_max_budget = getattr(model, "get_encoder_cudagraph_path_max_budget", None)
        if path_max_budget is not None:
            for path, budgets in self.path_token_budgets.items():
                cap = path_max_budget(path)
                if cap is None:
                    continue
                capped = [budget for budget in budgets if budget <= cap]
                if not any(capped):
                    raise ValueError(f"Encoder CUDA graph path {path!r} has no budget at or below its cap {cap}")
                self.path_token_budgets[path] = capped
            logger.info("Encoder CUDA graph budgets after per-path caps: %s", self.path_token_budgets)

    def _fits_one_replay(self, mm_kwargs: dict[str, Any], specs: list[EncoderItemSpec]) -> bool:
        replay_supported = getattr(self.model, "encoder_cudagraph_replay_supported", None)
        if replay_supported is not None and not replay_supported(mm_kwargs, self.max_frames_per_batch):
            return False
        return len(specs) <= self.max_batch_size and all(
            sum(spec.get_path_output_tokens(path) for spec in specs) <= max(budgets)
            for path, budgets in self.path_token_budgets.items()
        )

    def execute(self, mm_kwargs: dict[str, Any]) -> list[torch.Tensor] | None:  # type: ignore[override]
        # Models may keep a group eager when a graph would not reproduce it.
        specs = self._get_item_specs(mm_kwargs)
        group_eligible = getattr(self.model, "encoder_cudagraph_group_eligible", None)
        if group_eligible is not None and not group_eligible(mm_kwargs):
            self.graph_misses += len(specs)
            return None
        if self.use_dp or self._fits_one_replay(mm_kwargs, specs):
            return super().execute(mm_kwargs)
        split = getattr(self.model, "get_encoder_cudagraph_replay_chunks", None)
        chunked = None
        if split is not None:
            max_budget = max(max(budgets) for budgets in self.path_token_budgets.values())
            chunked = split(mm_kwargs, specs, max_budget, self.max_frames_per_batch)
        if chunked is None:
            self.graph_misses += len(specs)
            return None
        chunk_kwargs, owners = chunked
        grouped: list[list[torch.Tensor]] = [[] for _ in specs]
        for kwargs, owner in zip(chunk_kwargs, owners):
            misses_before = self.graph_misses
            chunk_outputs = super().execute(kwargs)
            if self.graph_misses != misses_before or len(chunk_outputs) != 1:
                return None
            grouped[owner].append(chunk_outputs[0])
        return [torch.cat(parts, dim=0) if len(parts) > 1 else parts[0] for parts in grouped]
