# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Matrix-Game 3.0 interactive world model."""

from vllm_omni.diffusion.models.matrix_game3.pipeline_matrix_game3 import (
    MatrixGame3I2VPipeline,
    get_matrix_game3_post_process_func,
)

__all__ = ["MatrixGame3I2VPipeline", "get_matrix_game3_post_process_func"]
