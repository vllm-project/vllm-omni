# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Keep failed LingBot operations' device buffers alive until worker teardown.

LingBot shares the communication layer's in-flight owner store, so a failed
collective and the model operation around it are retained together. Recovery
requires fresh workers; nothing here retries work, rolls back caches, or
supervises processes.
"""

from vllm_omni.diffusion.distributed.in_flight import retain_failure_owners

__all__ = ["retain_failure_owners"]
