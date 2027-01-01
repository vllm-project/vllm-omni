# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Shared runtime guards for MAGI-2. No device probing at import time."""

from __future__ import annotations

import torch


def deterministic() -> bool:
    """Honor the worker's existing PyTorch mode, including warn-only execution."""
    return torch.are_deterministic_algorithms_enabled()
