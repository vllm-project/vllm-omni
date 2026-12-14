# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Omni ModelState for Ascend 310P Model Runner V2.

The generic NPU Omni state builds on the 910B Ascend state, whose MRv2
``Sampler``, ``RopeState`` and UVA staged writes are Triton kernels. 310P
builds ship no Triton backend, so this state composes vllm-ascend's
Triton-free 310P state (CPU-built MRoPE positions, ``Ascend310PSampler``)
instead; the Omni request lifecycle, pre/postprocess hooks and output
routing are unchanged.
"""

from __future__ import annotations

import inspect
from typing import Any

from vllm_ascend._310p.worker.v2.model_state import Ascend310PModelState

from vllm_omni.platforms.npu.models.omni_model_state import NPUOmniStateMixin
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState


class NPUOmni310PModelState(NPUOmniStateMixin, OmniModelState, Ascend310PModelState):
    """Triton-free 310P sampling/RoPE with the Omni lifecycle."""

    def prepare_attn(
        self,
        input_batch: Any,
        cudagraph_mode: Any,
        block_tables: tuple[Any, ...],
        slot_mappings: Any,
        attn_groups: list[list[Any]],
        kv_cache_config: Any,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: Any | None = None,
    ) -> dict[str, Any]:
        # The 310P state builds its metadata from the Ascend batch. Its
        # ``prepare_attn`` has no model-specific metadata slot in the 310P
        # builds seen so far, while OmniModelState forwards the upstream
        # keyword; skip OmniModelState and pass the keyword only if the 310P
        # state accepts it. The 310P runner only uses eager/PIECEWISE
        # execution, for which OmniModelState's FULL-graph capture-shape
        # rewrite does not apply.
        target: Any = super(OmniModelState, self)  # type: ignore[misc]
        kwargs: dict[str, Any] = {}
        if "model_specific_attn_metadata" in inspect.signature(target.prepare_attn).parameters:
            kwargs["model_specific_attn_metadata"] = model_specific_attn_metadata
        return target.prepare_attn(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            **kwargs,
        )
