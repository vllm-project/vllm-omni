# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Serving configuration for the Kyutai AURA pipeline."""


def get_aura_video_fps() -> float:
    from vllm_omni.diffusion.models.kyutai_aura.config import KYUTAI_AURA_1_3B

    return float(KYUTAI_AURA_1_3B.fps)
