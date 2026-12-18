# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified resident Offloader factory and public placement types."""

from .plan import PlacementPlan, Unit

HOOK_NAMES = frozenset({"_weight_offload_ring", "_weight_offload_use", "_weight_offload_trigger"})

__all__ = ["PlacementPlan", "Unit", "HOOK_NAMES"]
