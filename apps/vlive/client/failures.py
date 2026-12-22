# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Use the same failure policy for session disposal and panel retries."""

from builtins import BaseExceptionGroup
from pathlib import Path
from traceback import walk_tb

from websockets.exceptions import ConnectionClosed

from vllm_omni.clients.duplex import DuplexConnectionError, DuplexSessionClosedError

from .records import trace


class CaptureError(RuntimeError):
    """A transient failure reported by a media source."""


def causes(exc):
    if isinstance(exc, BaseExceptionGroup):
        for child in exc.exceptions:
            yield from causes(child)
    else:
        yield exc


def retryable(exc):
    return all(
        isinstance(
            error,
            (
                ConnectionError,
                TimeoutError,
                ConnectionClosed,
                DuplexConnectionError,
                DuplexSessionClosedError,
                CaptureError,
            ),
        )
        for error in causes(exc)
    )


def report_failure(exc):
    """Keep code locations only. Error messages and local variables can contain private input."""
    errors = list(causes(exc))
    retry = retryable(exc)
    for error in errors:
        frames = [
            f"{Path(frame.f_code.co_filename).name}:{line}:{frame.f_code.co_name}"
            for frame, line in walk_tb(error.__traceback__)
        ]
        trace("error", message=type(error).__name__, retry=retry, stack=frames[-8:])
    return next((error for error in errors if not retryable(error)), errors[0])
