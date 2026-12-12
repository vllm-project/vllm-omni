# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import torch


def is_recoverable_capture_error(error: Exception) -> bool:
    """Allow only known capture limitations, never an unexplained CUDA error."""
    pending: list[BaseException] = [error]
    seen: set[int] = set()
    known_failure = False
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        message = str(current).split("\n", 1)[0]
        if isinstance(current, torch.OutOfMemoryError) or (
            isinstance(current, RuntimeError)
            and (
                message.startswith("CUDA out of memory.")
                or message
                in {
                    "CUDA error: out of memory",
                    "CUDA error: operation not permitted when stream is capturing",
                }
            )
        ):
            known_failure = True
        elif not (
            isinstance(current, RuntimeError)
            and message == "CUDA error: operation failed due to a previous error during capture"
        ):
            return False
        # capture_end can replace a body exception with capture-invalidated.
        # The original failure must also be recoverable, even if suppressed.
        pending.extend(exc for exc in (current.__cause__, current.__context__) if exc is not None)
    return known_failure
