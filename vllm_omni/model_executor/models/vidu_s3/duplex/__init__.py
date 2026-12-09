# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Vidu S3 full-duplex integration (Avatar and Editing as AR-Diffusion ticks)."""

from .input import ViduS3PcmAppendBuffer, ViduS3VideoAppendBuffer
from .plugin import ViduS3AvatarDuplexPlugin, ViduS3DuplexPlugin, ViduS3EditingDuplexPlugin

__all__ = [
    "ViduS3AvatarDuplexPlugin",
    "ViduS3DuplexPlugin",
    "ViduS3EditingDuplexPlugin",
    "ViduS3PcmAppendBuffer",
    "ViduS3VideoAppendBuffer",
]
