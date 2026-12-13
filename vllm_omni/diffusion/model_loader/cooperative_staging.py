# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Cooperative weight staging across a tensor-parallel group (RFC #4896, item 3).

Under TP, every rank drains the same full checkpoint iterator and its layer
``weight_loader`` keeps only this rank's slice. Measured on Wan2.2 fp32 TP2,
per-rank pinned staging recovered only 1.05x (vs 1.43x on one GPU) because
the whole pipeline runs N times: pin+cast burn the same cores N times, N
interleaved readers break sequential readahead, and the per-rank narrow of a
staged *pinned* tensor makes the H2D source strided — off the DMA fast path.

This iterator splits staging, not the source walk. Every rank still drains
the full iterator, and ``get_tensor()`` still materialises each tensor on
every rank. Tensors are then packed into byte buckets; each bucket has one
deterministic owner rank. The owner copies its buckets into a pooled pinned
buffer, fuses the dtype cast, pushes the packed bucket to the GPU with one
contiguous H2D copy, and broadcasts it. Non-owners do not pin, cast, or H2D
that bucket. Every rank then yields GPU-resident tensors in the original
checkpoint order, and the layer ``weight_loader`` narrows on the GPU — cheap,
and the strided-pinned problem disappears. Pin, cast and H2D drop to ~1/N;
disk faults do not, because the source iterator still touches every byte.

Buckets are processed in pipeline windows. Owner H2D finishes and is voted
across the group before any rank enters broadcast, so a transfer failure
cannot strand peers in the collective. After that schedule vote, staging for
the next window starts while the current window transfers, so pin+cast overlap
H2D/broadcast/apply. Each packed window still stays inside the byte budget; the
pinned pool holds two windows so overlap does not churn ``cudaHostAlloc``.
A single tensor larger than that budget is still staged cooperatively as a
singleton window — falling back would make every rank copy it.

Lockstep: all ranks walk identical (name, shape, dtype) streams, so the
bucket plan and ownership are computed independently yet identically — no
metadata communication. Ownership decides who stages and uploads a bucket,
not who may skip the source iterator.

Failure semantics: collectives make one-sided fallback a deadlock, so
degradation is group-wide. A pre-flight vote (all-reduce) enters cooperative
mode only if every rank is eligible; a per-window error+plan-agreement vote
coordinates staging failures and catches rank-divergent source streams. Those
failures, plus all-reduce or broadcast transport failures reported to the
participants, replay the unyielded window and remaining stream through plain
per-rank pinned staging. Checkpoint source errors are coordinated separately
and raised on every rank. The load never fails because of staging — same
contract as ``pinned_staging`` — with one exception this module cannot handle:
a collective that never returns. If the consumer abandons the stream, or the
transport times out, peers stay inside the schedule all-reduce until the
process-group timeout and the NCCL watchdog aborts them; ``_COLLECTIVE_ERRORS``
cannot catch that (see below), so the abandonment is at least logged here.

Consumer contract: identical to pinned staging — GPU views stay valid while
the consumer holds them; pinned host buffers are leased until unreferenced.
"""

import threading
import time
import zlib
from collections.abc import Generator, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from itertools import chain
from types import TracebackType

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.model_loader.pinned_staging import (
    _alloc_pinned,
    _bucket_bytes,
    _prefault,
    _resolve_out_dtype,
    pinned_staging_weights_iterator,
)

logger = init_logger(__name__)

# The bucket count IS the protocol overhead (one broadcast per bucket, one
# agreement all-reduce per window). 64 MiB packed Wan2.2's ~50 MiB tensors
# fine (444 buckets) but HunyuanImage MoE's ~31 MiB tensors barely packed:
# 4273 buckets of collectives ate the entire warm-load win. 256 MiB caps
# the count while the transient GPU/pinned footprint stays trivial.
_DEFAULT_BUCKET_BYTES = 256 << 20
# Offsets inside a bucket are aligned so a uint8 slice can be viewed as any
# dtype (largest element size is 8 bytes; 16 also keeps copies SIMD-friendly).
# The default inflight budget (4 GiB) sizes buckets at _DEFAULT_BUCKET_BYTES
# while the pinned free-list and per-window GPU payload stay bounded by it;
# measured on HunyuanImage TP=2 cold, 512 MiB inflight packed 128 MiB buckets
# whose per-bucket broadcast + per-window vote collectives cost ~20 s of GPU
# time (Nsight: 9.4 s broadcast + ~11 s votes across 1441 buckets).
_ALIGN = 16
# Buckets per pipeline window; also the stagers' plan-ahead depth.
_WINDOW_BUCKETS = 4
_STAGE_WORKERS = 4  # concurrent bucket stagings per rank
# Windows of buckets staged ahead of the forming window. Depth 2 keeps the
# stagers busy across the schedule vote and the current window's apply, which
# measured as the exposed stage tail on HunyuanImage TP=2 resident (Nsight:
# ~60 ms/window of pin+cast vs ~33 ms/window of transfer+apply).
_PIPELINE_DEPTH = 2
# Errors that let a rank stop waiting and fall back on its own. This covers a
# communicator that reports the failure to the caller - a broken pipe, a
# rejected collective, a gloo-style exception. It does NOT cover a collective
# *timeout* on NCCL: ProcessGroupNCCL's watchdog aborts the process instead of
# raising into the caller (measured: a 20 s group timeout killed the peer at
# 20.9 s with SIGABRT, so the ``except`` below never runs). That asymmetry is
# why falling back is correct for a stage/H2D error and useless when a peer has
# simply walked away: nothing here can rescue that case, only a bounded
# process-group timeout and the attribution warning in ``finally`` can.
_COLLECTIVE_ERRORS = (OSError, RuntimeError, TypeError, ValueError)


class _CapturedFailure:
    """Capture an operation's failure for coordinated cross-rank handling."""

    def __init__(self) -> None:
        self.error: BaseException | None = None

    def __enter__(self) -> None:
        self.error = None
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        traceback: TracebackType | None,
    ) -> bool:
        del exc_type, traceback
        self.error = exc
        return exc is not None


class _TorchDistComm:
    """Collectives on a torch process group (NCCL in production)."""

    # [stage_err, source_err, buckets, total, hash,
    #  -buckets, -total, -hash]
    _VEC = 8

    def __init__(self, group: torch.distributed.ProcessGroup, device: torch.device):
        self._group = group
        self.device = device
        self.rank = torch.distributed.get_rank(group)
        self.world_size = torch.distributed.get_world_size(group)
        self._flag = torch.zeros(self._VEC, dtype=torch.int64, device=device)

    def all_reduce_max(self, values: list[int]) -> list[int]:
        self._flag.zero_()
        self._flag[: len(values)] = torch.tensor(values, dtype=torch.int64)
        torch.distributed.all_reduce(self._flag, op=torch.distributed.ReduceOp.MAX, group=self._group)
        return self._flag.tolist()[: len(values)]

    def broadcast(self, tensor: torch.Tensor, src: int) -> None:
        global_src = torch.distributed.get_global_rank(self._group, src)
        torch.distributed.broadcast(tensor, src=global_src, group=self._group)


def _tp_comm() -> _TorchDistComm | None:
    """The TP group as a comm, or None when not distributed / TP degenerate."""
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return None
    try:
        from vllm.distributed.parallel_state import get_tp_group

        group = get_tp_group()
        if group.world_size <= 1:
            return None
        device = (
            torch.device("cuda", torch.accelerator.current_device_index())
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        return _TorchDistComm(group.device_group, device)
    except (ImportError, AttributeError, AssertionError, RuntimeError, ValueError):
        return None


@dataclass
class _Entry:
    name: str
    src: torch.Tensor
    out_dtype: torch.dtype
    offset: int
    nbytes: int


@dataclass
class _Bucket:
    owner: int
    entries: list[_Entry] = field(default_factory=list)
    total: int = 0  # payload bytes (last entry's offset + nbytes)
    future: Future[None] | None = None  # owner-side staging task
    stage_s: float = 0.0  # owner-side read + staging-copy time
    pinned: torch.Tensor | None = None  # owner-side staged buffer
    error: BaseException | None = None
    gpu: torch.Tensor | None = None  # broadcast payload
    h2d_start: object | None = None  # owner H2D timing event
    h2d_done: object | None = None  # owner H2D event (travels with pinned buf)
    ready: object | None = None  # transfer-stream event gating the yields


class _BucketPlanner:
    """Packs the (name, tensor) stream into owned buckets, identically on
    every rank: ownership is greedy least-loaded-by-bytes (ties to the lower
    rank), computed purely from the deterministic metadata stream."""

    def __init__(
        self,
        world_size: int,
        bucket_bytes: int,
        target_dtypes: Mapping[str, torch.dtype] | None,
        default_dtype: torch.dtype | None,
    ):
        self._world = world_size
        self._cap = bucket_bytes
        self._target_dtypes = target_dtypes
        self._default_dtype = default_dtype
        self._loads = [0] * world_size
        self._open: list[tuple[str, torch.Tensor, torch.dtype, int]] = []
        self._open_total = 0

    def _close(self) -> _Bucket | None:
        if not self._open:
            return None
        owner = min(range(self._world), key=lambda r: (self._loads[r], r))
        self._loads[owner] += self._open_total
        bucket = _Bucket(owner=owner)
        offset = 0
        for name, src, out_dtype, nbytes in self._open:
            bucket.entries.append(_Entry(name, src, out_dtype, offset, nbytes))
            offset += -(-nbytes // _ALIGN) * _ALIGN
        bucket.total = bucket.entries[-1].offset + bucket.entries[-1].nbytes
        self._open, self._open_total = [], 0
        return bucket

    def add(self, name: str, tensor: torch.Tensor) -> list[_Bucket]:
        """Add one tensor; returns the buckets this add closed (0, 1, or 2 —
        two when an oversized tensor both evicts the open bucket and closes
        solo)."""
        out_dtype = _resolve_out_dtype(name, tensor.dtype, self._target_dtypes, self._default_dtype)
        nbytes = tensor.numel() * out_dtype.itemsize
        closed = []
        if self._open and self._open_total + nbytes > self._cap:
            closed.append(self._close())
        self._open.append((name, tensor, out_dtype, nbytes))
        self._open_total += -(-nbytes // _ALIGN) * _ALIGN
        if self._open_total >= self._cap:
            closed.append(self._close())
        return closed

    def flush(self) -> _Bucket | None:
        return self._close()


class _PinnedPool:
    """Byte-bounded free list shared by the consumer and stager threads.

    A buffer may be repooled while its H2D copy is still in flight; the event
    is waited before reuse or release so page-locked storage is never recycled
    while DMA still references it.
    """

    def __init__(self, max_cached_bytes: int):
        self._max_cached_bytes = max(0, max_cached_bytes)
        self._free: list[tuple[torch.Tensor, object | None]] = []
        self._lock = threading.Lock()
        self.cached_bytes = 0
        self.drops = 0

    def get(self, nbytes: int, floor: int) -> torch.Tensor:
        need = _bucket_bytes(max(nbytes, 1))
        with self._lock:
            found = None
            for i, (free, event) in enumerate(self._free):
                if free.numel() >= need:
                    found = self._free.pop(i)
                    self.cached_bytes -= free.numel()
                    break
        if found is not None:
            buf, event = found
            if event is not None:
                event.synchronize()
            return buf
        return _alloc_pinned(max(need, _bucket_bytes(floor)))

    def put(self, buf: torch.Tensor, event=None) -> None:
        size = buf.numel()
        with self._lock:
            keep = self.cached_bytes + size <= self._max_cached_bytes
            if keep:
                self._free.append((buf, event))
                self.cached_bytes += size
                return
            self.drops += 1
        if event is not None:
            event.synchronize()


@dataclass
class CooperativeStagingContext:
    """Result of the group preflight performed before source selection."""

    comm: object | None
    pool: _PinnedPool
    bucket_bytes: int
    max_inflight_bytes: int
    window_buckets: int
    resident: bool = False
    """Group-agreed verdict that every rank already has the checkpoint in the
    page cache. Only set when every rank voted; it lets the caller skip the
    pinned-staging path entirely instead of cooperating over a warm cache."""


def _memory_plan(max_inflight_bytes: int, requested_bucket_bytes: int) -> tuple[int, int, int]:
    """Return a byte cap, bucket size, and count whose product stays capped."""
    cap = max(1, max_inflight_bytes)
    bucket_bytes = min(requested_bucket_bytes, max(1, cap // _WINDOW_BUCKETS))
    window_buckets = max(1, min(_WINDOW_BUCKETS, cap // bucket_bytes))
    return cap, bucket_bytes, window_buckets


def local_cooperative_context(
    max_inflight_bytes: int = 512 << 20,
    requested_bucket_bytes: int = _DEFAULT_BUCKET_BYTES,
) -> CooperativeStagingContext:
    """A staging context that never talks to a peer.

    Callers that must not join a group collective - a single-rank load, a
    rank-local checkpoint, or a group that already vetoed cooperation - pass
    this instead of ``None``. ``None`` means "resolve the group yourself", and
    that lazy path is a collective in its own right: reached by only some ranks
    it deadlocks exactly like an unguarded preflight.

    The default inflight budget is the single-rank measurement (512 MiB; a
    larger pool gained nothing). The cooperative path keeps its own 4 GiB
    budget in ``prepare_cooperative_staging``.
    """
    max_inflight_bytes, bucket_bytes, window_buckets = _memory_plan(max_inflight_bytes, requested_bucket_bytes)
    return CooperativeStagingContext(
        None,
        _PinnedPool(2 * max_inflight_bytes),
        bucket_bytes,
        max_inflight_bytes,
        window_buckets,
    )


def prepare_cooperative_staging(
    local_eligible: bool,
    local_resident: bool = False,
    max_inflight_bytes: int = 4 << 30,
    requested_bucket_bytes: int = _DEFAULT_BUCKET_BYTES,
    comm: object | None = None,
) -> CooperativeStagingContext:
    """Vote on cooperation before choosing a deterministic source iterator.

    Both votes travel in one collective on purpose. The residency verdict needs
    agreement - a rank that skips staging while a peer enters the bucket
    protocol hangs on the first broadcast - but the bucket protocol itself is
    also a collective, so a second, separately-gated vote cannot be made safe
    without another round trip. Callers must therefore only reach this function
    for a component that every TP rank loads (see ``ComponentSource.tp_shared``).

    ``comm`` is the group to vote on; None means the vLLM TP group. A caller that
    must not talk to any peer passes ``local_cooperative_context()`` instead.
    """
    if comm is None:
        comm = _tp_comm()
    max_inflight_bytes, bucket_bytes, window_buckets = _memory_plan(max_inflight_bytes, requested_bucket_bytes)
    pool = _PinnedPool(2 * max_inflight_bytes)
    if comm is None:
        return CooperativeStagingContext(None, pool, bucket_bytes, max_inflight_bytes, window_buckets)
    eligible = 0
    if local_eligible:
        try:
            pool.put(_alloc_pinned(_bucket_bytes(bucket_bytes)))
            eligible = 1
        except (OSError, RuntimeError, TypeError, ValueError):
            eligible = 0
    # Second slot: 1 while this rank still wants cooperation, 0 when its pages
    # are already warm and staging would only add broadcasts.
    wants_cooperation = 0 if (eligible and local_resident) else 1
    resident = False
    try:
        ineligible, any_cold = comm.all_reduce_max([1 - eligible, wants_cooperation])
        if ineligible != 0:
            comm = None
        elif any_cold == 0:
            # Every rank is resident: no disk pressure, no H2D win left.
            resident = True
            comm = None
    except _COLLECTIVE_ERRORS as exc:
        logger.warning("Cooperative staging: preflight collective failed (%s); falling back locally.", exc)
        comm = None
    return CooperativeStagingContext(comm, pool, bucket_bytes, max_inflight_bytes, window_buckets, resident)


def _stage_bucket(bucket: _Bucket, pool: _PinnedPool, cap: int) -> None:
    """Owner-side: pack all entries (fused cast) into one pinned buffer."""
    started = time.perf_counter()
    buf = pool.get(bucket.total, cap)
    bucket.pinned = buf
    for e in bucket.entries:
        view = buf[e.offset : e.offset + e.nbytes].view(e.out_dtype).view(e.src.shape)
        view.copy_(e.src)
    bucket.stage_s = time.perf_counter() - started


def _alloc_device_payload(nbytes: int, device: torch.device) -> torch.Tensor:
    return torch.empty(nbytes, dtype=torch.uint8, device=device)


def _copy_bucket_to_device(bucket: _Bucket, stream) -> None:
    if stream is not None:
        bucket.h2d_start = torch.cuda.Event(enable_timing=True)
        bucket.h2d_start.record()
    bucket.gpu.copy_(bucket.pinned[: bucket.total], non_blocking=True)
    if stream is not None:
        bucket.h2d_done = torch.cuda.Event(enable_timing=True)
        bucket.h2d_done.record()


def cooperative_staging_weights_iterator(
    weights_iter: Iterator[tuple[str, torch.Tensor]],
    comm=None,
    bucket_bytes: int = _DEFAULT_BUCKET_BYTES,
    max_inflight_bytes: int | None = None,
    target_dtypes: Mapping[str, torch.dtype] | None = None,
    default_dtype: torch.dtype | None = None,
    local_eligible: bool = True,
    context: CooperativeStagingContext | None = None,
) -> Generator[tuple[str, torch.Tensor], None, None]:
    """Stage the checkpoint cooperatively across ``comm``'s ranks.

    Yields ``(name, gpu_tensor)`` in the original order on every rank; the
    tensors live on ``comm.device`` and are valid until the next item is
    requested. Falls back to per-rank ``pinned_staging_weights_iterator``
    (CPU pinned tensors, unchanged semantics) when there is no usable group,
    when any rank votes not-eligible pre-flight, or group-wide after any
    rank's mid-stream failure; with ``local_eligible=False`` and no group it
    passes tensors through unstaged.

    ``local_eligible`` carries the caller's *runtime* staging conditions
    (CUDA present, pinnable memory, ...). They must be part of the vote, not
    a caller-side gate: a rank that skipped this call entirely while its
    peers entered the pre-flight collective would deadlock the group. Only
    rank-invariant (config-derived) conditions may gate the call itself.

    ``comm`` needs ``rank``/``world_size``/``device``/``all_reduce_max``/
    ``broadcast``. Passing ``comm`` (or a ``context`` that carries one) is the
    only way to cooperate: when neither is given the iterator stages per rank
    and never touches a group, because resolving a group here would be a
    collective the caller never voted in. That peer-free path uses the
    single-rank inflight budget unless the caller passed one explicitly; the
    4 GiB cooperative window is not the default for a call that has no group.
    """
    if context is not None:
        comm = context.comm
        pool = context.pool
        bucket_bytes = context.bucket_bytes
        max_inflight_bytes = context.max_inflight_bytes
        window_buckets = context.window_buckets
    elif comm is not None:
        # A direct caller handed us the group it wants to cooperate on, so the
        # eligibility vote is symmetric by construction. We still never *resolve*
        # a group here: resolving one is itself a collective, and a caller that
        # only reaches this iterator on some ranks would strand the others in it.
        # Omit an unset budget so prepare_cooperative_staging keeps its 4 GiB default.
        staging_kwargs: dict[str, int] = {}
        if max_inflight_bytes is not None:
            staging_kwargs["max_inflight_bytes"] = max_inflight_bytes
        context = prepare_cooperative_staging(
            local_eligible,
            comm=comm,
            requested_bucket_bytes=bucket_bytes,
            **staging_kwargs,
        )
        comm = context.comm
        pool = context.pool
        bucket_bytes = context.bucket_bytes
        max_inflight_bytes = context.max_inflight_bytes
        window_buckets = context.window_buckets
    else:
        # Do not forward the cooperative default. An omitted budget must stay
        # on the single-rank 512 MiB pool.
        if max_inflight_bytes is None:
            context = local_cooperative_context(requested_bucket_bytes=bucket_bytes)
        else:
            context = local_cooperative_context(max_inflight_bytes, bucket_bytes)
        pool = context.pool
        bucket_bytes = context.bucket_bytes
        max_inflight_bytes = context.max_inflight_bytes
        window_buckets = context.window_buckets

    src = iter(weights_iter)
    if comm is None:
        if not local_eligible:
            yield from src
            return
        yield from pinned_staging_weights_iterator(
            src,
            max_inflight_bytes=max_inflight_bytes,
            target_dtypes=target_dtypes,
            default_dtype=default_dtype,
        )
        return

    planner = _BucketPlanner(comm.world_size, bucket_bytes, target_dtypes, default_dtype)
    pending: list[_Bucket] = []
    staged: list[_Bucket] = []
    deferred: list[_Bucket] = []
    stager = ThreadPoolExecutor(max_workers=_STAGE_WORKERS, thread_name_prefix="coop-staging")
    stats = {"own_bytes": 0, "source_s": 0.0, "stage_s": 0.0, "buckets": 0, "tensors": 0, "aborted": False}
    h2d_events: list[tuple[object, object]] = []
    exhausted = False
    source_error: BaseException | None = None

    def _pending_bytes() -> int:
        return sum(bucket.total for bucket in pending)

    def _staged_bytes() -> int:
        return sum(bucket.total for bucket in staged)

    def _window_room(bucket: _Bucket) -> bool:
        """Whether ``bucket`` may join the forming window."""
        if not pending:
            return True
        if bucket.total > max_inflight_bytes:
            return False
        return len(pending) < window_buckets and _pending_bytes() + bucket.total <= max_inflight_bytes

    def _admit(bucket: _Bucket, sink: list[_Bucket]) -> None:
        # Submit staging for an owner bucket exactly once. ``staged`` buckets
        # were already submitted when they entered that list, so moving one
        # into the forming window must not submit again: a second
        # ``_stage_bucket`` would overwrite ``bucket.future`` (losing the first
        # task's exception from the error vote) and ``bucket.pinned`` (so the
        # consumer could copy the first task's still-filling buffer while the
        # second future has already completed), and it would stage every
        # bucket twice. The ``future is None`` guard keeps that invariant
        # explicit for future call sites.
        # Oversized singleton tensors still cooperate: the pipelining budget
        # is not a max-tensor-size. Falling back here made Hunyuan TP=2 stage
        # the full 154 GiB stream on every rank.
        if bucket.owner == comm.rank and bucket.future is None:
            for e in bucket.entries:
                _prefault(e.src)
            bucket.future = stager.submit(_stage_bucket, bucket, pool, bucket_bytes)
        sink.append(bucket)

    def _local_fallback(unyielded: list[_Bucket]) -> Iterator[tuple[str, torch.Tensor]]:
        # Group-wide degrade: wait out in-flight stagings, then hand every
        # not-yet-yielded tensor plus the untouched stream to plain per-rank
        # pinned staging (correct, just not cooperative). ``planner`` may hold
        # an open bucket whose tensors have already been consumed from ``src``;
        # drain it explicitly or those weights would disappear on fallback.
        stager.shutdown(wait=True, cancel_futures=True)
        tail = planner.flush()
        if tail is not None:
            unyielded.append(tail)
        seen = {id(bucket) for bucket in unyielded}
        for bucket in chain(pending, staged, deferred):
            if id(bucket) not in seen:
                unyielded.append(bucket)
        pending.clear()
        staged.clear()
        deferred.clear()
        for b in unyielded:
            if b.pinned is not None:
                pool.put(b.pinned, b.h2d_done)
                b.pinned = None
        remaining = chain(((e.name, e.src) for b in unyielded for e in b.entries), src)
        return pinned_staging_weights_iterator(
            remaining,
            max_inflight_bytes=max_inflight_bytes,
            target_dtypes=target_dtypes,
            default_dtype=default_dtype,
        )

    def _fill_staged(depth: int) -> None:
        # Read up to ``depth`` windows of buckets ahead so owner-side pin+cast
        # overlaps two windows of transfers and consumer copies, not one.
        # Fill depth is a pure function of the stream (never of timing) so
        # every rank stages the same buckets.
        nonlocal exhausted, source_error
        limit_buckets = depth * window_buckets
        limit_bytes = depth * max_inflight_bytes
        while deferred and len(staged) < limit_buckets:
            bucket = deferred.pop(0)
            _admit(bucket, staged)
            if bucket.total > max_inflight_bytes:
                return
        while not exhausted and len(staged) < limit_buckets:
            if staged and _staged_bytes() >= limit_bytes:
                return
            source_t0 = time.perf_counter()
            captured = _CapturedFailure()
            item = None
            with captured:
                item = next(src)
            stats["source_s"] += time.perf_counter() - source_t0
            if isinstance(captured.error, StopIteration):
                exhausted = True
                tail = planner.flush()
                if tail is not None:
                    if (staged or pending) and tail.total > max_inflight_bytes:
                        deferred.append(tail)
                    else:
                        _admit(tail, staged)
                break
            if captured.error is not None:
                source_error = captured.error
                exhausted = True
                break
            assert item is not None
            for closed in planner.add(*item):
                # An oversized bucket must own its window: defer it when
                # anything is already staged or forming.
                if closed.total > max_inflight_bytes and (staged or pending):
                    deferred.append(closed)
                    return
                _admit(closed, staged)
                if closed.total > max_inflight_bytes:
                    return

    def _drain_window() -> None:
        # Move staged buckets into the forming window (deterministic order:
        # staged items precede deferred ones in the stream). ``staged`` entries
        # already have their staging task (submitted by ``_fill_staged``), so
        # they are only relinked; ``deferred`` entries have not been admitted
        # yet and must be submitted now.
        while staged and _window_room(staged[0]):
            pending.append(staged.pop(0))
        while deferred and _window_room(deferred[0]):
            _admit(deferred.pop(0), pending)

    def _plan_signature(window: list[_Bucket]) -> tuple[int, int]:
        """Hash the exact collective schedule and tensor views for a window."""
        checksum = 0
        for bucket in window:
            checksum = zlib.crc32(f"B:{bucket.owner}:{bucket.total}\0".encode(), checksum)
            for entry in bucket.entries:
                descriptor = (
                    f"E:{entry.name}:{tuple(entry.src.shape)}:{entry.src.dtype}:"
                    f"{entry.out_dtype}:{entry.offset}:{entry.nbytes}\0"
                )
                checksum = zlib.crc32(descriptor.encode(), checksum)
        return sum(bucket.total for bucket in window), checksum

    # Transfers (owner H2D + broadcast) run on a dedicated stream; the
    # consumer's weight_loader copies stay on the default stream and only
    # wait on per-bucket events — so bucket k's transfers overlap bucket
    # k-1's consumption and bucket k+1's staging, instead of the whole
    # pipeline serializing through one stream sync per bucket.
    xfer = torch.cuda.Stream(device=comm.device) if comm.device.type == "cuda" else None
    # Set only when the group reached the empty terminal window, i.e. every
    # window's collectives completed. Anything else leaving the loop means this
    # rank walked away from the protocol while a peer still owes it a
    # collective.
    reached_terminal = False

    try:
        while True:
            _fill_staged(_PIPELINE_DEPTH)
            _drain_window()
            # Every rank enters one agreement for every window, including an
            # empty terminal window. This keeps an early-EOF rank in lockstep
            # long enough to detect a peer with additional buckets.
            window = list(pending)
            pending.clear()

            stage_err = 0
            for bucket in window:
                if bucket.future is not None:
                    future_error = bucket.future.exception()
                    if future_error is not None:
                        bucket.error = future_error
                    bucket.future = None
                if bucket.error is not None:
                    logger.warning("Cooperative staging: local stage failed (%s)", bucket.error)
                    stage_err = 1
                    continue
                try:
                    bucket.gpu = _alloc_device_payload(bucket.total, comm.device)
                except (OSError, RuntimeError, TypeError, ValueError) as exc:
                    logger.warning("Cooperative staging: payload alloc failed (%s)", exc)
                    stage_err = 1

            # Agree on both errors and the exact collective schedule before
            # issuing any broadcast. MAX over positive and negative values
            # gives every rank the group min and max without another call.
            total, plan_hash = _plan_signature(window)
            bucket_count = len(window)
            try:
                agreed = comm.all_reduce_max(
                    [
                        stage_err,
                        int(source_error is not None),
                        bucket_count,
                        total,
                        plan_hash,
                        -bucket_count,
                        -total,
                        -plan_hash,
                    ]
                )
            except _COLLECTIVE_ERRORS as exc:
                logger.warning(
                    "Cooperative staging: schedule collective failed (%s); all ranks falling back locally.",
                    exc,
                )
                stats["aborted"] = True
                yield from _local_fallback(window + list(pending) + list(staged))
                return
            diverged = agreed[2] != -agreed[5] or agreed[3] != -agreed[6] or agreed[4] != -agreed[7]
            if agreed[1] != 0:
                stats["aborted"] = True
                stager.shutdown(wait=True, cancel_futures=True)
                if source_error is not None:
                    raise source_error
                raise RuntimeError("A tensor-parallel peer failed while reading the checkpoint")
            if diverged:
                logger.warning(
                    "Cooperative staging: bucket plan diverged across ranks (different source "
                    "order, metadata, or length); falling back to per-rank staging."
                )
            if agreed[0] != 0 or diverged:
                stats["aborted"] = True
                yield from _local_fallback(window + list(pending) + list(staged))
                return
            if not window:
                reached_terminal = True
                return

            # Top up the staged-ahead buffer so the stagers keep working
            # through this window's H2D/broadcast and the consumer's apply —
            # transfer time to hide the pin+cast of the window after next.
            # The H2D vote below still runs before any broadcast. Fallback
            # drains `pending` and `staged`.
            _fill_staged(_PIPELINE_DEPTH)

            # Complete owner H2D first, then vote before any rank enters a
            # broadcast. Without this rendezvous an owner exception would
            # unwind while peers block forever in the collective.
            h2d_error = None
            with torch.cuda.stream(xfer) if xfer is not None else nullcontext():
                for bucket in window:
                    if bucket.owner != comm.rank:
                        continue
                    try:
                        _copy_bucket_to_device(bucket, xfer)
                    except _COLLECTIVE_ERRORS as exc:
                        h2d_error = exc
                        break
            if xfer is not None and h2d_error is None:
                try:
                    xfer.synchronize()
                except _COLLECTIVE_ERRORS as exc:
                    h2d_error = exc
            try:
                h2d_agreed = comm.all_reduce_max([int(h2d_error is not None)])
            except _COLLECTIVE_ERRORS as exc:
                logger.warning(
                    "Cooperative staging: H2D agreement failed (%s); all ranks falling back locally.",
                    exc,
                )
                stats["aborted"] = True
                yield from _local_fallback(window + list(staged))
                return
            if h2d_agreed[0] != 0:
                logger.warning(
                    "Cooperative staging: owner H2D failed (%s); all ranks falling back locally.",
                    h2d_error,
                )
                stats["aborted"] = True
                yield from _local_fallback(window + list(staged))
                return

            collective_error = None
            with torch.cuda.stream(xfer) if xfer is not None else nullcontext():
                for bucket in window:
                    try:
                        comm.broadcast(bucket.gpu, src=bucket.owner)
                    except _COLLECTIVE_ERRORS as exc:
                        collective_error = exc
                        break
                    if xfer is not None:
                        # The payload was allocated under the default stream
                        # but written here — tell the caching allocator
                        # before the reference can drop. (Consumer reads on
                        # the default/allocation stream are auto-tracked.)
                        bucket.gpu.record_stream(xfer)
                        bucket.ready = torch.cuda.Event()
                        bucket.ready.record()

            if collective_error is not None:
                logger.warning(
                    "Cooperative staging: broadcast collective failed (%s); all ranks falling back locally.",
                    collective_error,
                )
                stats["aborted"] = True
                yield from _local_fallback(window + list(pending) + list(staged))
                return

            for bucket in window:
                if bucket.ready is not None:
                    torch.cuda.current_stream().wait_event(bucket.ready)
                gpu_buf = bucket.gpu
                for e in bucket.entries:
                    stats["tensors"] += 1
                    yield e.name, gpu_buf[e.offset : e.offset + e.nbytes].view(e.out_dtype).view(e.src.shape)
                bucket.gpu = None
                # Repool the pinned buffer; its H2D may still be in flight —
                # the event travels with the buffer and is waited on REUSE,
                # keeping the sync off the consumer path.
                if bucket.pinned is not None:
                    stats["own_bytes"] += bucket.total
                    stats["stage_s"] += bucket.stage_s
                    if bucket.h2d_start is not None and bucket.h2d_done is not None:
                        h2d_events.append((bucket.h2d_start, bucket.h2d_done))
                    pool.put(bucket.pinned, bucket.h2d_done)
                    bucket.pinned = None
                stats["buckets"] += 1
    finally:
        stager.shutdown(wait=True, cancel_futures=True)
        if not reached_terminal and not stats["aborted"]:
            # The consumer closed this iterator (exception or early break) while
            # the group still had windows to exchange. There is no safe way to
            # notify peers from here - a collective in a ``finally`` can run
            # during interpreter/engine shutdown, and GeneratorExit leaves the
            # rank unable to honour the protocol - so the peers will block in
            # their next schedule all-reduce until the process-group timeout and
            # then be aborted by the NCCL watchdog (measured: a 20 s group
            # timeout aborted the peer after 20.9 s). Say so here, because the
            # peer's log only shows a bare collective timeout.
            logger.warning(
                "Cooperative staging: consumer left after %d tensor(s) in %d bucket(s) without "
                "draining the stream; tensor-parallel peers will block in the next schedule "
                "collective until their process-group timeout.",
                stats["tensors"],
                stats["buckets"],
            )
        if stats["buckets"] and not stats["aborted"]:
            h2d_s = 0.0
            if h2d_events:
                h2d_events[-1][1].synchronize()
                h2d_s = sum(start.elapsed_time(done) for start, done in h2d_events) / 1000
            h2d_bw = stats["own_bytes"] / (1 << 30) / h2d_s if h2d_s > 0 else float("inf")
            logger.info(
                "Cooperative staging: %d buckets, %.2f GiB staged by this rank (1/%d of the stream; "
                "source iterator %.2f s; read+stage copy %.2f s; H2D %.2f s, %.1f GiB/s).",
                stats["buckets"],
                stats["own_bytes"] / (1 << 30),
                comm.world_size,
                stats["source_s"],
                stats["stage_s"],
                h2d_s,
                h2d_bw,
            )
