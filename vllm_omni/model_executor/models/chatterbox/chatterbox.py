# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Chatterbox as one registered architecture with two stages.

The pipeline names this class for every stage; ``model_stage`` picks the
stage class it wraps. What vLLM inspects on the registered class itself
(``embed_input_ids``, ``compute_logits``, ``forward``, ``load_weights``)
is defined here and delegates.
``process_weights_after_loading`` is defined here and does nothing: vLLM
already runs the stage's own hook, since the stage is a submodule. Every
other attribute either model runner probes for (``has_preprocess``,
``preprocess``, ``preprocess_decode_batch``,
``preprocess_decode_batch_mrv2``, ``make_omni_output``,
``omni_pooler_payload_include_hidden``, ``have_multimodal_outputs``,
``enable_update_additional_information``, ``requires_request_ids``,
``allow_patterns_overrides``, ``on_requests_finished``) resolves on the
stage through ``__getattr__``, so a flag or hook a stage defines cannot be
forgotten here, and one it does not define stays undefined.
"""

from collections.abc import Iterable

import torch
from torch import nn
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import maybe_prefix
from vllm.sequence import IntermediateTensors

from vllm_omni.model_executor.models.chatterbox.chatterbox_original_t3 import ChatterboxOriginalT3
from vllm_omni.model_executor.models.chatterbox.chatterbox_s3gen import ChatterboxS3Gen
from vllm_omni.model_executor.models.chatterbox.chatterbox_t3 import ChatterboxT3ForConditionalGeneration
from vllm_omni.model_executor.models.output_templates import OmniOutput

# Deploy ``model_stage`` to the class that runs it.
STAGES: dict[str, type[nn.Module]] = {
    "chatterbox_original_t3": ChatterboxOriginalT3,
    "chatterbox_t3": ChatterboxT3ForConditionalGeneration,
    "chatterbox_s3gen": ChatterboxS3Gen,
}


class ChatterboxForConditionalGeneration(nn.Module):
    """Stage 0 (``chatterbox_t3`` or ``chatterbox_original_t3``) or stage 1 (``chatterbox_s3gen``)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__()
        self.model = STAGES[vllm_config.model_config.model_stage](
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

    def process_weights_after_loading(self) -> None:
        """Nothing: vLLM runs every submodule's hook, the stage's included, before this one.

        Without this method, ``__getattr__`` would hand vLLM the stage's hook a
        second time.
        """

    def __getattr__(self, name: str) -> object:
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(super().__getattr__("model"), name)

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Stage 0's speech-token embedding.

        Defined on this class because vLLM decides a model generates text,
        and so gives it the generate runner, by finding ``embed_input_ids``,
        ``forward`` and ``compute_logits`` on the registered class.
        """
        return self.model.embed_input_ids(input_ids)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Stage 0's speech logits."""
        return self.model.compute_logits(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        **runner_kwargs: object,
    ) -> torch.Tensor | OmniOutput | IntermediateTensors:
        """Run the stage: stage 0's hidden states, or stage 1's audio."""
        return self.model(input_ids, positions, intermediate_tensors, inputs_embeds, **runner_kwargs)

    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load the stage's checkpoint file.

        Returns:
            The names of every parameter filled, under this module's prefix.
        """
        return {f"model.{name}" for name in self.model.load_weights(weights)}
