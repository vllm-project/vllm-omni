# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o 5.5 Thinker state for the Ascend V2 runner."""

from vllm_ascend.worker.v2.model_states.mamba_hybrid import AscendMambaHybridModelState

from vllm_omni.worker.model_states.omni_mamba_hybrid import OmniMambaHybridModelState


class NPUMiniCPMO55ModelState(OmniMambaHybridModelState, AscendMambaHybridModelState):
    """Keep Omni's request hooks and GDN checkpoints around Ascend's hybrid state.

    Both parents extend MambaHybridModelState cooperatively. Omni's prepare_attn
    delegates to Ascend before the upstream GPU metadata builder can run.
    """

    uses_ascend_attn_metadata = True
