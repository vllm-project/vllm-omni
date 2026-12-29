# ruff: noqa: N803
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Batched per-request ``exponential_(generator=...)`` that is bit-identical to torch.

Seeded sampling draws exponential noise one request at a time, which costs a
kernel launch and host overhead per request and step. This kernel reproduces
torch's CUDA distribution kernel exactly for float32 (the grid-stride
Philox4x32-10 ``curand_uniform4`` stream, the fast-math ``__logf`` transform
and the per-call Philox offset increment), so a batch draws in one launch while
every value and every generator state afterwards matches the per-request loop.
"""

from collections.abc import Sequence
from threading import Lock

import torch
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import is_pin_memory_available

_PINNED_RING_SLOTS = 8
_PIN_MEMORY = is_pin_memory_available()


class _PinnedInt64Ring:
    """Per-device ring of pinned CPU staging tensors to avoid per-step cudaHostAlloc."""

    def __init__(self, slots: int = _PINNED_RING_SLOTS) -> None:
        self._lock = Lock()
        self._slots = slots
        self._cursor = 0
        self._host: list[torch.Tensor | None] = [None] * slots
        self._done: list[torch.cuda.Event | None] = [None] * slots

    def copy_rows_to(
        self,
        rows_data: Sequence[Sequence[int]],
        device: torch.device,
        dst: torch.Tensor | None = None,
    ) -> torch.Tensor:
        n_rows = len(rows_data)
        n_cols = len(rows_data[0]) if n_rows else 0
        if any(len(values) != n_cols for values in rows_data[1:]):
            raise ValueError("all pinned RNG staging rows must have the same length")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError(f"pinned RNG staging requires a CUDA device, got {device}")
        if dst is not None and (
            dst.shape != (n_rows, n_cols) or dst.dtype != torch.int64 or dst.device != device or not dst.is_contiguous()
        ):
            raise ValueError(f"dst must be contiguous CUDA int64 with shape {(n_rows, n_cols)} on {device}")
        with torch.accelerator.device_index(device.index):
            stream = torch.cuda.current_stream()
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Pinned RNG state staging must run outside CUDA graph capture")
        with self._lock:
            slot = self._cursor
            self._cursor = (slot + 1) % self._slots
            event = self._done[slot]
            if event is not None:
                event.synchronize()
            else:
                with torch.accelerator.device_index(device.index):
                    event = torch.cuda.Event()
                self._done[slot] = event
            buf = self._host[slot]
            needed = n_rows * n_cols
            if buf is None or buf.numel() < needed:
                alloc = max(needed, 3 * 64)
                with torch.inference_mode(False):
                    buf = torch.empty(alloc, dtype=torch.int64, device="cpu", pin_memory=_PIN_MEMORY)
                self._host[slot] = buf
            with torch.inference_mode(False):
                view = buf[:needed].view(n_rows, n_cols)
                for row_idx, values in enumerate(rows_data):
                    row_view = view[row_idx]
                    for col_idx, val in enumerate(values):
                        row_view[col_idx] = val
            target = torch.empty((n_rows, n_cols), dtype=torch.int64, device=device) if dst is None else dst
            target.copy_(view, non_blocking=_PIN_MEMORY)
            try:
                event.record(stream)
            except BaseException:
                self._host[slot] = None
                self._done[slot] = None
                raise
            return target


_RNG_PINNED_RINGS: dict[int, _PinnedInt64Ring] = {}
_RNG_PINNED_RINGS_LOCK = Lock()


def _get_rng_pinned_ring(device: torch.device) -> _PinnedInt64Ring:
    device = torch.device(device)
    if device.type != "cuda":
        raise ValueError(f"pinned RNG staging requires a CUDA device, got {device}")
    idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    with _RNG_PINNED_RINGS_LOCK:
        ring = _RNG_PINNED_RINGS.get(idx)
        if ring is None:
            ring = _RNG_PINNED_RINGS[idx] = _PinnedInt64Ring()
        return ring


def categorical_sample(
    probs: torch.Tensor, generators: dict[int, torch.Generator], use_fp64_gumbel: bool = False
) -> torch.Tensor:
    """Draw model tokens with ordered Torch generators, including mixed seeds.

    The default generator draws the whole matrix before seeded rows overwrite
    their noise. Same-dtype scores reuse ``probs``; fp64 noise leaves it intact.
    """
    noise = torch.empty(probs.shape, dtype=torch.float64 if use_fp64_gumbel else probs.dtype, device=probs.device)
    if len(generators) != probs.shape[0]:
        noise.exponential_()
    for row, generator in generators.items():
        noise[row].exponential_(generator=generator)
    scores = probs.div_(noise) if noise.dtype == probs.dtype else noise.reciprocal_().mul_(probs)
    return scores.argmax(dim=-1).view(-1)


@triton.jit
def torch_exponential_noise(seed, offset, elements, threads):
    # torch's grid-stride kernel: thread t draws curand_uniform4 once per grid
    # stride and element j = t + threads * (4 * call + component).
    thread = (elements % threads).to(tl.uint64)
    stride = (elements // threads).to(tl.uint64)
    counter = offset // 4 + stride // 4
    component = stride % 4
    c0 = (counter & 0xFFFFFFFF).to(tl.uint32)
    c1 = (counter >> 32).to(tl.uint32)
    c2 = (thread & 0xFFFFFFFF).to(tl.uint32)
    c3 = (thread >> 32).to(tl.uint32)
    r0, r1, r2, r3 = tl.philox(seed, c0, c1, c2, c3, 10)
    bits = tl.where(component == 0, r0, tl.where(component == 1, r1, tl.where(component == 2, r2, r3)))
    # curand_uniform: (0, 1] from 32 bits.
    uniform = bits.to(tl.float32) * 2.3283064365386963e-10 + 1.1641532182693481e-10
    # at::exponential with lambda 1 under fast math (at::log is __logf).
    log = tl.where(
        uniform >= 1.0 - 5.960464477539063e-08,
        -5.960464477539063e-08,
        tl.extra.cuda.libdevice.fast_logf(uniform),
    )
    return -log


@triton.jit
def _generator_exponential_kernel(
    out_ptr,
    rows_ptr,
    seed_ptr,
    offset_ptr,
    numel,
    threads,
    HAS_ROWS: tl.constexpr,
    BLOCK: tl.constexpr,
    STEP_INCREMENT: tl.constexpr = 0,
):
    request = tl.program_id(0)
    elements = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    mask = elements < numel
    seed = tl.load(seed_ptr + request).to(tl.uint64)
    step = tl.program_id(2)
    offset = tl.load(offset_ptr + request).to(tl.uint64) + step * STEP_INCREMENT
    noise = torch_exponential_noise(seed, offset, elements, threads)
    row = tl.load(rows_ptr + request).to(tl.int64) if HAS_ROWS else request.to(tl.int64)
    row += step * tl.num_programs(0)
    tl.store(out_ptr + row * numel + elements, noise, mask=mask)


_POLICY_CACHE: dict[tuple[int, int], tuple[int, int]] = {}


def torch_exponential_policy(numel: int, device: torch.device) -> tuple[int, int]:
    """(grid threads, Philox offset increment) of torch's CUDA ``exponential_``."""
    device = torch.device(device)
    device_index = device.index if device.index is not None else torch.accelerator.current_device_index()
    key = (numel, device_index)
    policy = _POLICY_CACHE.get(key)
    if policy is None:
        props = torch.cuda.get_device_properties(device_index)
        blocks = min(props.multi_processor_count * (props.max_threads_per_multi_processor // 256), -(-numel // 256))
        threads = blocks * 256
        policy = _POLICY_CACHE[key] = (threads, ((numel - 1) // (threads * 4) + 1) * 4)
    return policy


def fill_exponential_rows(out: torch.Tensor, generators: list, rows: list[int] | None = None) -> torch.Tensor:
    """Draw ``out[rows[i]].exponential_(generator=generators[i])`` for all ``i`` in one launch.

    ``out`` is a contiguous float32 matrix. Without ``rows``, each generator
    owns an equal contiguous slice of the flattened output (which may span
    several codebook rows). ``None`` generators use the default generator in
    order. NVIDIA uses the batched CUDA kernel; other platforms retain
    ordered Torch draws, including direct Higgs Audio callers.
    """
    if not generators:
        if out.numel() == 0:
            return out
        raise ValueError("at least one generator is required for a non-empty exponential draw")

    if not out.is_cuda or torch.version.hip is not None or not current_platform.is_cuda():
        targets = out.reshape(len(generators), -1) if rows is None else [out[row] for row in rows]
        for target, generator in zip(targets, generators):
            target.exponential_(generator=generator)
        return out

    numel = int(out.shape[-1]) if rows is not None else int(out.numel()) // len(generators)
    if numel <= 0:
        return out
    device = out.device
    dev_idx = device.index if device.index is not None else torch.accelerator.current_device_index()
    threads, increment = torch_exponential_policy(numel, device)
    default = None
    seeds, offsets = [], []
    next_offsets: dict[int, int] = {}
    gen_by_id: dict[int, torch.Generator] = {}
    for generator in generators:
        if generator is None:
            if default is None:
                default = torch.cuda.default_generators[dev_idx]
            generator = default
        gid = id(generator)
        offset = next_offsets.get(gid)
        if offset is None:
            offset = generator.get_offset()
            gen_by_id[gid] = generator
        next_offsets[gid] = offset + increment
        seed = generator.initial_seed()
        seeds.append(seed - (1 << 64) if seed >= 1 << 63 else seed)
        offsets.append(offset)
    table = [seeds, offsets] if rows is None else [seeds, offsets, list(rows)]
    state = _get_rng_pinned_ring(device).copy_rows_to(table, device)
    block = 1024
    with torch.accelerator.device_index(dev_idx):
        _generator_exponential_kernel[(len(generators), triton.cdiv(numel, block))](
            out,
            state[2] if rows is not None else state[0],
            state[0],
            state[1],
            numel,
            threads,
            HAS_ROWS=rows is not None,
            BLOCK=block,
        )
    for gid, final_offset in next_offsets.items():
        gen_by_id[gid].set_offset(final_offset)
    return out


def stage_exponential_seeds_offsets(
    dst: torch.Tensor,
    generators: tuple[torch.Generator, ...],
    vocab: int,
) -> int:
    """Stage [2, rows] (seeds, offsets) into fixed GPU storage without advancing RNG."""
    if torch.version.hip is not None or not current_platform.is_cuda():
        raise RuntimeError("stage_exponential_seeds_offsets requires NVIDIA CUDA")
    rows = len(generators)
    if vocab <= 0:
        raise ValueError(f"vocab must be positive, got {vocab}")
    if dst.shape != (2, rows) or dst.dtype != torch.int64 or not dst.is_cuda or not dst.is_contiguous():
        raise ValueError(f"Expected contiguous CUDA int64 tensor of shape (2, {rows}), got {tuple(dst.shape)}")
    _, increment = torch_exponential_policy(vocab, dst.device)
    seeds = [generator.initial_seed() for generator in generators]
    seeds = [seed - (1 << 64) if seed >= 1 << 63 else seed for seed in seeds]
    offsets = [generator.get_offset() for generator in generators]
    _get_rng_pinned_ring(dst.device).copy_rows_to((seeds, offsets), dst.device, dst=dst)
    return increment


def fill_exponential_steps(out: torch.Tensor, generators: tuple[torch.Generator, ...]) -> int:
    """Fill [steps, requests, vocab] with per-request draws without advancing RNG."""
    if out.ndim != 3:
        raise ValueError(f"out must be a 3D tensor, got {tuple(out.shape)}")
    steps, rows, vocab = out.shape
    if len(generators) != rows:
        raise ValueError(f"generator count {len(generators)} does not match out rows {rows}")
    if vocab <= 0:
        return 0
    if not out.is_cuda or torch.version.hip is not None or not current_platform.is_cuda():
        if steps == 0 or rows == 0:
            return 0
        saved_states = [g.get_state() for g in generators]
        try:
            for step in range(steps):
                for row, g in enumerate(generators):
                    out[step, row].exponential_(generator=g)
        finally:
            for g, st in zip(generators, saved_states, strict=True):
                g.set_state(st)
        return 0
    threads, increment = torch_exponential_policy(vocab, out.device)
    if steps == 0 or rows == 0:
        return increment
    seeds = [generator.initial_seed() for generator in generators]
    seeds = [seed - (1 << 64) if seed >= 1 << 63 else seed for seed in seeds]
    offsets = [generator.get_offset() for generator in generators]
    state = _get_rng_pinned_ring(out.device).copy_rows_to((seeds, offsets), out.device)
    block = 1024
    dev_idx = out.device.index if out.device.index is not None else torch.accelerator.current_device_index()
    with torch.accelerator.device_index(dev_idx):
        _generator_exponential_kernel[(rows, triton.cdiv(vocab, block), steps)](
            out,
            state[0],
            state[0],
            state[1],
            vocab,
            threads,
            HAS_ROWS=False,
            BLOCK=block,
            STEP_INCREMENT=increment,
        )
    return increment


def batched_seeded_exponential_supported(q: torch.Tensor, generators: dict) -> bool:
    """Whether the NVIDIA CUDA kernel reproduces the per-row loop for ``q``.

    ROCm tensors also report ``is_cuda``, but HIP uses a different distribution
    implementation and cannot compile the CUDA libdevice transform above.
    Keep those draws on Torch's original per-row path, including RNG state.
    """
    return (
        current_platform.is_cuda()
        and len(generators) > 1
        and q.is_cuda
        and q.dtype == torch.float32
        and q.dim() == 2
        and q.is_contiguous()
        # A generator shared by two rows makes the loop order observable.
        and len({id(g) for g in generators.values()}) == len(generators)
    )
