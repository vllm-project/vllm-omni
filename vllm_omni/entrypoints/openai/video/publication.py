# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Drain publication workers before their caller rolls back owned resources."""

from __future__ import annotations

import asyncio
from collections.abc import Coroutine
from typing import Any, TypeVar

_T = TypeVar("_T")


async def drain_publication(task: asyncio.Task[_T]) -> _T:
    """Wait despite repeated caller cancellation, preserving the writer's result.

    Called after the first cancellation. The caller must register any returned
    resource for rollback and re-raise its original CancelledError.
    """
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            continue
    return task.result()


async def run_rollback(cleanup: Coroutine[Any, Any, _T]) -> _T:
    """Run a rollback coroutine to completion even under repeated cancellation.

    If the caller is cancelled while rollback is waiting (for example on a
    storage semaphore), keep waiting until cleanup completes and then re-raise
    the cancellation.
    """
    task = asyncio.create_task(cleanup)
    cancelled: asyncio.CancelledError | None = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
    try:
        result = task.result()
    finally:
        if cancelled is not None:
            raise cancelled
    return result
