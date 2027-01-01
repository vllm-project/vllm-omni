# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified resident Offloader factory and public placement types."""

from ..interfaces import StartupContext
from .plan import PlacementPlan, Unit
from .planner import UnifiedOffloader

HOOK_NAMES = frozenset({"_weight_offload_ring", "_weight_offload_use", "_weight_offload_trigger"})

__all__ = ["create_offloader", "PlacementPlan", "Unit", "HOOK_NAMES"]


def create_offloader(ctx: StartupContext) -> UnifiedOffloader:
    """Create a resource-free Offloader for one startup context."""
    return UnifiedOffloader(ctx)
