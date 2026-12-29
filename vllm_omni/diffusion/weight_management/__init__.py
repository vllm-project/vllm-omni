# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unified weight management for diffusion pipelines.

Sub-RFC 01-1 establishes the package: the shared data types and protocols
(:mod:`vllm_omni.diffusion.weight_management.interfaces`), the error hierarchy
(:mod:`vllm_omni.diffusion.weight_management.errors`) and the resource ledger
(:mod:`vllm_omni.diffusion.weight_management.startup`).  Later sub-RFCs add the
weight backend selector (01-2), the offload execution facts (01-3), the replica-wide
confirmation protocol (01-4), the startup driver (01-5) and the worker dispatch
(01-6).

This package root exports state, errors and the execution-device query without
importing a concrete Loader, host weight manager, Offloader or configuration
implementation. Device resolution is deferred until the query is called.
"""

from __future__ import annotations

import torch

from vllm_omni.diffusion.weight_management.errors import (
    AllocationError,
    BackendUnavailableError,
    CommitError,
    ConfigError,
    ConfirmationTimeoutError,
    ConstructionError,
    DeviceCapacityError,
    FinalizeError,
    GroupConfirmationError,
    HostCapacityError,
    LifecycleError,
    PeerFailureError,
    PlanningError,
    PreflightError,
    PrepareError,
    RuntimeFault,
    WeightManagementError,
    WriteError,
)
from vllm_omni.diffusion.weight_management.interfaces import LoadState, WeightBackend

__all__ = [
    "AllocationError",
    "BackendUnavailableError",
    "CommitError",
    "ConfigError",
    "ConfirmationTimeoutError",
    "ConstructionError",
    "DeviceCapacityError",
    "FinalizeError",
    "GroupConfirmationError",
    "HostCapacityError",
    "LifecycleError",
    "LoadState",
    "PeerFailureError",
    "PlanningError",
    "PreflightError",
    "PrepareError",
    "RuntimeFault",
    "WeightBackend",
    "WeightManagementError",
    "WriteError",
    "execution_device",
]


def execution_device() -> torch.device:
    """Return this rank's execution device independently of weight placeholders."""
    from vllm_omni.diffusion.distributed.utils import get_local_device

    return get_local_device()
