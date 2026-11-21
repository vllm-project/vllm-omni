# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ownership lease for storage maintenance tasks.

Only one API process at a time should run the destructive maintenance work
(TTL sweeping and startup orphan reconciliation). This module implements a
small record-backed lease with compare-and-swap updates:

* the holder refreshes ``heartbeat_at`` on every tick and **re-reads** the
  record, dropping ownership as soon as the record stops naming it (or a
  renewal deadline passes);
* acquisition and takeover use the backend's conditional write
  (``record_compare_and_swap`` / ``record_create``) so two contenders cannot
  both believe they own the lease;
* release writes an explicitly released marker instead of deleting the
  record, so a slow release cannot delete a newer owner's lease and the
  epoch/fencing token stays monotonic.

Video job writes themselves no longer require holding this lease: multiple
API workers share the job records and each job carries its own owner record
(see ``VideoStore``). The lease only elects the maintenance leader.
"""

import asyncio
import contextlib
import json
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any

from vllm.logger import init_logger

from vllm_omni.entrypoints.openai.storage.base import StorageBackend

logger = init_logger(__name__)

#: Control record holding the current maintenance owner.
OWNER_RECORD_KEY = ".owner"

#: A lease older than this is treated as abandoned (process died).
OWNER_LEASE_TTL_SECONDS = 90


class BackendLease:
    """Record-backed maintenance lease with CAS acquisition and revalidation."""

    def __init__(
        self,
        backend: StorageBackend,
        *,
        ttl_seconds: int = OWNER_LEASE_TTL_SECONDS,
        owner_id: str | None = None,
        on_acquired: Callable[[], Awaitable[None]] | None = None,
        on_lost: Callable[[], Awaitable[None]] | None = None,
    ) -> None:
        if ttl_seconds <= 0:
            raise ValueError("`ttl_seconds` must be greater than or equal to 1.")
        self._backend = backend
        self._ttl_seconds = ttl_seconds
        self._owner = owner_id or uuid.uuid4().hex
        self._on_acquired = on_acquired
        self._on_lost = on_lost
        self._task: asyncio.Task[None] | None = None
        self._callback_tasks: set[asyncio.Task[None]] = set()
        self._held = False
        self._epoch = 0
        self._last_success: float | None = None
        self._reported_foreign_owner = False

    @property
    def owner_id(self) -> str:
        return self._owner

    @property
    def held(self) -> bool:
        return self._held

    @property
    def epoch(self) -> int:
        """Monotonic fencing token, incremented on each ownership change."""
        return self._epoch

    # ---- record helpers ------------------------------------------------
    def _payload(self, epoch: int) -> bytes:
        payload = {
            "owner": self._owner,
            "heartbeat_at": time.time(),
            "pid": os.getpid(),
            "epoch": epoch,
            "released": False,
        }
        return json.dumps(payload).encode()

    def _released_payload(self, epoch: int) -> bytes:
        payload = {"owner": "", "heartbeat_at": 0, "pid": os.getpid(), "epoch": epoch, "released": True}
        return json.dumps(payload).encode()

    async def _read(self) -> tuple[dict[str, Any] | None, bytes | None, bool]:
        """Return ``(lease, raw, known)``; ``known`` is False when the read failed.

        An uncertain read must never be treated as "prefix is free".
        """
        try:
            raw = await self._backend.record_get(OWNER_RECORD_KEY)
        except Exception:
            logger.warning("Could not read the storage ownership lease", exc_info=True)
            return None, None, False
        if raw is None:
            return None, None, True
        try:
            lease = json.loads(raw)
        except ValueError:
            return None, raw, True
        if not isinstance(lease, dict):
            return None, raw, True
        return lease, raw, True

    async def _compare_and_swap(self, expected: bytes | None, data: bytes) -> bool:
        try:
            return await self._backend.record_compare_and_swap(OWNER_RECORD_KEY, expected, data)
        except Exception:
            logger.warning("Could not update the storage ownership lease", exc_info=True)
            return False

    def _epoch_of(self, lease: dict[str, Any] | None) -> int:
        if not lease:
            return 0
        epoch = lease.get("epoch")
        return int(epoch) if isinstance(epoch, int | float) and int(epoch) > 0 else 1

    def _is_fresh(self, lease: dict[str, Any], now: float) -> bool:
        if lease.get("released"):
            return False
        heartbeat_at = lease.get("heartbeat_at")
        return isinstance(heartbeat_at, int | float) and now - float(heartbeat_at) < self._ttl_seconds

    def _mark_held(self, epoch: int) -> None:
        self._held = True
        self._epoch = epoch
        self._last_success = time.monotonic()
        self._reported_foreign_owner = False

    def _schedule_callback(self, callback: Callable[[], Awaitable[None]] | None, name: str) -> None:
        if callback is None:
            return

        async def _run() -> None:
            try:
                await callback()
            except Exception:
                logger.exception("Storage lease %s callback failed", name)

        task = asyncio.create_task(_run())
        self._callback_tasks.add(task)
        task.add_done_callback(self._callback_tasks.discard)

    async def _lose(self, reason: str) -> None:
        if not self._held:
            return
        self._held = False
        self._last_success = None
        logger.error("Lost the storage maintenance lease: %s", reason)
        self._schedule_callback(self._on_lost, "on_lost")

    # ---- acquisition / renewal -----------------------------------------
    async def acquire(self) -> bool:
        """Take the lease unless another live owner holds it."""
        if self._held:
            return (await self._refresh()) is True

        lease, raw, known = await self._read()
        if not known:
            # Cannot tell whether the prefix is owned: do not write anything.
            return False

        if raw is None:
            if await self._compare_and_swap(None, self._payload(1)):
                self._mark_held(1)
                return True
            logger.warning("Another process acquired the storage lease first")
            return False

        if lease is None:
            # A corrupt record must not permanently block ownership. Replace it
            # with a fresh epoch; CAS makes sure we only replace the bytes we saw.
            logger.warning("Replacing unreadable storage ownership lease")
            if await self._compare_and_swap(raw, self._payload(1)):
                self._mark_held(1)
                return True
            return False

        now = time.time()
        if lease.get("owner") == self._owner:
            epoch = self._epoch_of(lease)
            if await self._compare_and_swap(raw, self._payload(epoch)):
                self._mark_held(epoch)
                return True
            return False

        if self._is_fresh(lease, now):
            if not self._reported_foreign_owner:
                self._reported_foreign_owner = True
                logger.error(
                    "Storage prefix is owned by another live API process (owner=%s, pid=%s, heartbeat %.0fs ago). "
                    "Skipping destructive startup recovery; run one maintenance leader per storage prefix. "
                    "Recovery retries in the background and runs once that lease goes stale.",
                    lease.get("owner"),
                    lease.get("pid"),
                    time.time() - float(lease.get("heartbeat_at", 0)),
                )
            return False

        epoch = self._epoch_of(lease) + 1
        if await self._compare_and_swap(raw, self._payload(epoch)):
            logger.warning("Taking over an abandoned storage lease (previous owner=%s)", lease.get("owner"))
            self._mark_held(epoch)
            return True
        logger.warning("Storage lease changed while taking it over; retrying later")
        return False

    async def _refresh(self) -> bool | None:
        """Refresh the heartbeat; True=renewed, False=lost, None=transient error."""
        lease, raw, known = await self._read()
        if not known:
            return None
        if raw is None or lease is None:
            return False
        if lease.get("owner") != self._owner or lease.get("released"):
            return False
        epoch = self._epoch_of(lease)
        if not await self._compare_and_swap(raw, self._payload(epoch)):
            # CAS failed: re-read to distinguish a takeover from a transient error.
            current, _, current_known = await self._read()
            if current_known and (current is None or current.get("owner") != self._owner):
                return False
            return None
        self._epoch = epoch
        return True

    async def start(self) -> None:
        """Keep the lease fresh, and take it over once a foreign owner goes stale."""
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._heartbeat_loop())

    async def release(self) -> None:
        """Stop the heartbeat and mark the lease released (preserving the epoch)."""
        if self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
        if not self._held:
            return
        self._held = False
        lease, raw, known = await self._read()
        if not known or lease is None or raw is None or lease.get("owner") != self._owner:
            return
        with contextlib.suppress(Exception):
            await self._compare_and_swap(raw, self._released_payload(self._epoch_of(lease)))

    async def _heartbeat_loop(self) -> None:
        interval = max(0.2, self._ttl_seconds / 3)
        renew_deadline = max(0.2, self._ttl_seconds * 2 / 3)
        while True:
            await asyncio.sleep(interval)
            if self._held:
                result = await self._refresh()
                now = time.monotonic()
                if result is True:
                    self._last_success = now
                elif result is False:
                    await self._lose("lease record no longer names this owner")
                else:
                    if self._last_success is None or now - self._last_success >= renew_deadline:
                        await self._lose("lease renewal deadline exceeded")
            else:
                # A previous owner may have died: retry takeover so interrupted
                # jobs are recovered without a manual restart.
                if await self.acquire():
                    logger.warning("Took over the abandoned storage lease; running startup recovery")
                    self._schedule_callback(self._on_acquired, "on_acquired")
