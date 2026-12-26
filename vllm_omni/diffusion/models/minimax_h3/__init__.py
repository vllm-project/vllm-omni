# SPDX-License-Identifier: Apache-2.0
"""MiniMax H3 audio-video diffusion support."""

from vllm_omni.model_executor.models.minimax_h3 import reference_video

from .pipeline_minimax_h3 import (
    MiniMaxH3Pipeline,
    get_minimax_h3_post_process_func,
)

__all__ = [
    "MiniMaxH3Pipeline",
    "get_minimax_h3_post_process_func",
    "reference_video",
]

# LoRA-in-weight fold bank (int8 convrot + dense); U24_LORA_FOLD=sr to enable.
from .lora_fold_int8 import install_manager_hook as _install_curve_compose_hook
from .lora_fold_int8 import install_pipeline_hook as _install_lora_fold_hook

_install_lora_fold_hook(MiniMaxH3Pipeline)
# curve-native AdaLN sidecar merge on multi-adapter compose (see lora_fold_int8.py)
_install_curve_compose_hook()
