# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native scheduler with the existing duplex plugin and session port."""

from vllm_omni.engine._native_orchestrator import NativeScheduler
from vllm_omni.engine.duplex_orchestrator import DuplexOrchestrator


class RustDuplexOrchestrator(NativeScheduler, DuplexOrchestrator):
    """Duplex and turn messages share one Rust request driver."""
