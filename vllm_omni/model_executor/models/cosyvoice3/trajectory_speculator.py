# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from typing import Any

import torch
from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.v1.worker.gpu.input_batch import InputBatch
from vllm.v1.worker.gpu.spec_decode.extract_hidden_states import ExtractHiddenStatesSpeculator
from vllm.v1.worker.gpu.spec_decode.extract_hidden_states_config import ExtractHiddenStatesSpeculatorConfig

from .trajectory_connector import CosyVoice3TrajectoryConnector, get_trajectory_mode


class CosyVoice3TrajectorySpeculator(ExtractHiddenStatesSpeculator):
    """Extend hidden-state extraction for CosyVoice3 trajectories."""

    def __init__(self, vllm_config: VllmConfig, device: torch.device):
        self.trajectory_mode = get_trajectory_mode(vllm_config.kv_transfer_config)
        if self.trajectory_mode == "rollout" and vllm_config.parallel_config.pipeline_parallel_size != 1:
            raise ValueError("CosyVoice3 trajectory rollout requires pipeline_parallel_size=1")
        super().__init__(vllm_config, device)

    @property
    def uses_aux_hidden_states(self) -> bool:
        return self.trajectory_mode == "replay"

    def bind_model_state(self, model_state: Any) -> None:
        self._prefix_snapshots: dict[str, torch.Tensor] = model_state.rollout_prefix_embeddings

    def propose(
        self,
        input_batch: InputBatch,
        attn_metadata: dict[str, Any],
        slot_mappings: dict[str, torch.Tensor],
        last_hidden_states: torch.Tensor,
        aux_hidden_states: list[torch.Tensor] | None,
        num_sampled: torch.Tensor,
        num_rejected: torch.Tensor,
        last_sampled: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> torch.Tensor:
        if self.trajectory_mode == "replay":
            return super().propose(
                input_batch,
                attn_metadata,
                slot_mappings,
                last_hidden_states,
                aux_hidden_states,
                num_sampled,
                num_rejected,
                last_sampled,
                *args,
                **kwargs,
            )
        if input_batch.has_prefill and has_kv_transfer_group():
            connector = get_kv_transfer_group()
            if isinstance(connector, CosyVoice3TrajectoryConnector):
                for req_id in input_batch.req_ids:
                    prefix = self._prefix_snapshots.get(req_id)
                    if prefix is not None:
                        connector.retain_prefix_embeddings(req_id, prefix)
        return last_sampled[input_batch.idx_mapping, :1]


class CosyVoice3TrajectorySpeculatorConfig(ExtractHiddenStatesSpeculatorConfig):
    speculator_class = "vllm_omni.model_executor.models.cosyvoice3.trajectory_speculator.CosyVoice3TrajectorySpeculator"
