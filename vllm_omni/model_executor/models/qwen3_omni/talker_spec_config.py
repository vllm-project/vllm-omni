# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Speculative method config for Qwen3-Omni Talker drafting.

vLLM loads this in every process, so it must not import the speculator.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, ClassVar

from vllm.v1.worker.gpu.spec_decode.speculator_config import SpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

QWEN3_OMNI_TALKER_SPEC_METHOD = "qwen3_omni_talker_ngram"


class Qwen3OmniTalkerSpeculatorConfig(SpeculatorConfig):
    speculator_class = "vllm_omni.model_executor.models.qwen3_omni.talker_spec_decode.Qwen3OmniTalkerSpeculator"
    supported_options: ClassVar[frozenset[str]] = frozenset({"prompt_lookup_min", "prompt_lookup_max"})
    adaptive_verification_uses_draft_logits: ClassVar[bool] = False

    @classmethod
    def configure(cls, spec: SpeculativeConfig) -> None:
        if spec.prompt_lookup_min is None:
            spec.prompt_lookup_min = 1
        if spec.prompt_lookup_max is None:
            spec.prompt_lookup_max = max(3, spec.prompt_lookup_min)
        spec.draft_model_config = spec.target_model_config
        spec.draft_parallel_config = spec.target_parallel_config

    @classmethod
    def get_request_admission_validator(cls) -> Callable[..., None]:
        from vllm_omni.model_executor.models.qwen3_omni.talker_spec_adapter import (
            validate_talker_spec_request,
        )

        return validate_talker_spec_request
