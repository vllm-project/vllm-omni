# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Temporary noise-pinning and activation trace for issue #12225.

Copy this file to the checkout root; ``install_trace.py`` patches an isolated
copy of ``lingbot_world/{pipeline,dmd_block,transformer}.py`` to call into it.

Environment
-----------
``LB_TRACE``   absolute output directory. Unset => every entry point is a no-op.
``LB_REPLAY``  directory holding a previous capture's ``initial.npy`` and
               ``r000.npy`` ... ``r119.npy``. Set => replay (pin the noise),
               unset => capture (rank 0 writes the ``.npy`` files).
``LB_CHUNKS``  number of traced AR chunks, default 40. Also the warmup filter:
               a run is only traced when its initial noise has ``T == 3*CHUNKS``
               latent frames, so pipeline warmups are skipped entirely.
               ``LB_CHUNKS=2`` replays the first six latent frames of a 120
               frame capture (the saved arrays are sliced down).
``LB_TIMED``   ``1`` => timed mode, for the SP4 arms only. The first full
               session is traced exactly as before and, while it runs, the
               initial draw and all ``3*CHUNKS`` re-noise draws are cached as
               immutable on-device clones. Every later full session replays
               that cache: no hashing, no tracing, no writing, no host copy and
               no synchronization, so the session carries only the engine's own
               work. Shape, dtype and device of each replayed draw must match
               the draw it replaces, and every full session must consume
               exactly ``3*CHUNKS`` draws. Warmups stay inert and never disturb
               the cache. Unset (or ``0``) => the module behaves exactly as it
               did before, which is what the SP1 replay uses.
``LB_EXPECT_SP``  expected sequence-parallel world size of the traced run (for
               example ``4`` for the SP4 capture, ``1`` for the SP1 replay). The
               armed run fails unless ``torch.distributed.get_world_size()``
               reports exactly this; an uninitialized group counts as one rank
               and is therefore accepted only when ``1`` is expected. Unset =>
               the world size is recorded but not gated, and an NPU run still
               requires a process group.

All tracing is inert until a matching initial draw arms the module, and the
per-step window is open only between ``begin()`` and ``finish()`` -- the clean
x0 KV commit therefore records nothing.

The per-rank hash record holds normalized digests (canonical shape, contiguous
float32 CPU bytes) so the same draw hashes identically on every rank and at
every sequence-parallel degree. It carries no prompt, path or host data.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

# Fixed DMD schedule: 3 latent frames and 4 probes per AR chunk, 40 blocks.
FRAMES_PER_CHUNK = 3
# Sparse strides for the per-step arrays and the per-layer hidden-state probe.
FLAT_STRIDE = 53
TOKEN_START, TOKEN_STRIDE, TOKEN_COUNT = 0, 73, 16
CHANNEL_START, CHANNEL_STRIDE, CHANNEL_COUNT = 0, 160, 32
TOKEN_LIMIT = 1170  # SP4 rank-0 shard width; also the SP1 prefix we compare to


def _env_dir(name: str) -> Path | None:
    value = os.environ.get(name)
    return Path(value) if value else None


def _env_flag(name: str) -> bool:
    """Strict on/off setting: ``1`` enables, unset/empty/``0`` disables."""
    value = os.environ.get(name, "")
    if value in ("", "0"):
        return False
    if value == "1":
        return True
    raise RuntimeError(f"lingbot_trace: {name} must be 0 or 1, got {value!r}")


def _env_size(name: str) -> int | None:
    """Positive integer environment setting, or None when unset/empty."""
    value = os.environ.get(name)
    if not value:
        return None
    try:
        size = int(value)
    except ValueError:
        raise RuntimeError(f"lingbot_trace: {name} must be a positive integer, got {value!r}") from None
    if size < 1:
        raise RuntimeError(f"lingbot_trace: {name} must be a positive integer, got {value!r}")
    return size


class _Trace:
    """Process-local trace state. One instance, module functions delegate to it."""

    def __init__(self) -> None:
        self.out = _env_dir("LB_TRACE")
        self.replay = _env_dir("LB_REPLAY")
        self.chunks = int(os.environ.get("LB_CHUNKS", "40"))
        self.expect_sp = _env_size("LB_EXPECT_SP")
        self.enabled = self.out is not None
        self.timed = _env_flag("LB_TIMED")
        self.rank = 0
        self.world_size = 1  # actual traced world size, resolved per armed run
        self.armed = False  # a matching (non-warmup) initial draw was seen
        self.active = False  # inside one begin()/finish() window
        self.chunk = 0
        self.step = 0
        self.timestep = 0
        self.renoise_index = 0
        self.initial_hash: str | None = None
        self.renoise_hashes: list[str] = []
        self.hashes_written = False
        self.hidden: list[torch.Tensor] = []
        self.pending: dict[str, np.ndarray] = {}
        self._index_cache: dict[tuple[torch.device, str], torch.Tensor] = {}
        self._initial_npy: np.ndarray | None = None
        # Timed mode: on-device clones of the traced session's draws, plus the
        # bookkeeping that keeps replayed sessions honest. Never cleared, so a
        # warmup between two measured sessions cannot lose the cache.
        self.replaying = False  # inside a session served from the cache
        self._cached_initial: torch.Tensor | None = None
        self._cached_renoise: list[torch.Tensor] = []
        self._cache_ready = False
        self._session_kind = "none"  # last full session: none | trace | replay
        self._session_draws = 0  # re-noise draws that session consumed
        if self.enabled:
            assert self.out is not None
            self.out.mkdir(parents=True, exist_ok=True)

    # ── helpers ──────────────────────────────────────────────────────────

    @property
    def writer(self) -> bool:
        """Only rank 0 writes arrays; hashes are written by every rank."""
        return self.rank == 0

    def _path(self, name: str) -> Path:
        assert self.out is not None
        return self.out / name

    @staticmethod
    def _canonical(x: torch.Tensor) -> torch.Tensor:
        """Drop an optional leading singleton batch: [1,16,T,H,W] -> [16,T,H,W]."""
        return x[0] if x.ndim == 5 and x.shape[0] == 1 else x

    @staticmethod
    def _sha256(x: torch.Tensor) -> str:
        """Use the same contiguous FP32 byte digest as the original SP4 capture."""
        array = np.ascontiguousarray(_Trace._canonical(x).detach().to("cpu", torch.float32).numpy())
        return hashlib.sha256(array.tobytes()).hexdigest()

    def _load(self, name: str, like: torch.Tensor) -> torch.Tensor:
        """Load saved noise, slice it to ``like``'s latent-frame count, and cast."""
        assert self.replay is not None
        if name == "initial.npy":
            if self._initial_npy is None:
                self._initial_npy = np.load(self.replay / name, allow_pickle=False)
            saved = self._initial_npy
        else:
            saved = np.load(self.replay / name, allow_pickle=False)
        target = self._canonical(like)
        frames = int(target.shape[1])
        if (
            saved.dtype != np.float32
            or saved.ndim != 4
            or saved.shape[1] < frames
            or saved.shape[0] != target.shape[0]
            or saved.shape[2:] != tuple(target.shape[2:])
            or (saved.shape[1] != frames and not (name == "initial.npy" and self.chunks == 2))
        ):
            raise RuntimeError(f"lingbot_trace: {name} has shape {saved.shape}, need [16,>={frames},H,W].")
        sliced = np.ascontiguousarray(saved[:, :frames])
        loaded = torch.from_numpy(sliced).to(device=like.device, dtype=like.dtype)
        if loaded.numel() != like.numel():
            raise RuntimeError(f"lingbot_trace: {name} slice {sliced.shape} does not fit {tuple(like.shape)}.")
        return loaded.reshape(like.shape)

    def _sparse(self, x: torch.Tensor) -> np.ndarray:
        """Flatten, keep every ``FLAT_STRIDE``-th element, one CPU transfer."""
        flat = x.detach().reshape(-1)[::FLAT_STRIDE]
        return flat.to("cpu", torch.float32).numpy()

    def _indices(self, device: torch.device, kind: str) -> torch.Tensor:
        key = (device, kind)
        cached = self._index_cache.get(key)
        if cached is None:
            start, stride, count = (
                (TOKEN_START, TOKEN_STRIDE, TOKEN_COUNT)
                if kind == "token"
                else (CHANNEL_START, CHANNEL_STRIDE, CHANNEL_COUNT)
            )
            cached = torch.arange(start, start + stride * count, stride, device=device, dtype=torch.long)
            self._index_cache[key] = cached
        return cached

    def _write_hashes(self) -> None:
        """Per-rank hash record, written once the last expected draw is in."""
        if self.hashes_written or len(self.renoise_hashes) < FRAMES_PER_CHUNK * self.chunks:
            return
        payload: dict[str, Any] = {
            "rank": self.rank,
            "world_size": self.world_size,
            "mode": "replay" if self.replay is not None else "capture",
            "chunks": self.chunks,
            "initial": self.initial_hash,
            "renoise": {f"r{i:03d}": h for i, h in enumerate(self.renoise_hashes)},
        }
        self._path(f"rank{self.rank}.json").write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
        self.hashes_written = True

    def _resolve_topology(self, x: torch.Tensor) -> None:
        """Bind rank and world size for the run this draw arms.

        Every traced accelerator run must report its world size through the
        process group. Distributed workers can import this module before group
        initialization, and a genuine single-rank run never builds one, so a
        missing group counts as one rank -- accepted on an accelerator only when
        a single rank is what ``LB_EXPECT_SP`` asked for.
        """
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            self.rank = torch.distributed.get_rank()
            self.world_size = torch.distributed.get_world_size()
        else:
            if x.device.type == "npu" and self.expect_sp != 1:
                raise RuntimeError(
                    f"The Ascend trace requires a process group to report its world size "
                    f"(LB_EXPECT_SP={self.expect_sp})"
                )
            self.rank, self.world_size = 0, 1
        if self.expect_sp is not None and self.world_size != self.expect_sp:
            raise RuntimeError(f"lingbot_trace: traced world size {self.world_size}, expected {self.expect_sp}")

    # ── timed replay cache ───────────────────────────────────────────────

    @property
    def draws(self) -> int:
        """Re-noise draws one full session must consume."""
        return FRAMES_PER_CHUNK * self.chunks

    def _check_session(self) -> None:
        """Every full session must have consumed exactly ``draws`` draws."""
        if self._session_kind != "none" and self._session_draws != self.draws:
            raise RuntimeError(
                f"lingbot_trace: the previous {self._session_kind} session used {self._session_draws} "
                f"re-noise draws, expected {self.draws}"
            )

    def _cache(self, x: torch.Tensor) -> torch.Tensor:
        """Immutable on-device clone of a draw exactly as the traced run used it."""
        return self._canonical(x).detach().clone().requires_grad_(False)

    def _match(self, cached: torch.Tensor, like: torch.Tensor, name: str) -> torch.Tensor:
        """Hand back a cached draw in ``like``'s layout; shape/dtype/device gated.

        ``reshape`` only restores an optional leading singleton batch, so it is
        a view of the cached storage: no copy, no host traffic, no sync.
        """
        target = self._canonical(like)
        if tuple(cached.shape) != tuple(target.shape) or cached.dtype != like.dtype or cached.device != like.device:
            raise RuntimeError(
                f"lingbot_trace: cached {name} is {tuple(cached.shape)} {cached.dtype} on {cached.device}, "
                f"replacing {tuple(like.shape)} {like.dtype} on {like.device}"
            )
        return cached if tuple(cached.shape) == tuple(like.shape) else cached.reshape(like.shape)

    def _replay_initial(self, x: torch.Tensor) -> torch.Tensor:
        """Open a cached session: inert trace, no topology resolve, no I/O."""
        assert self._cached_initial is not None
        self.armed = False  # no head/layer sampling and no dumping while timed
        self.active = False
        self.replaying = True
        self._session_kind = "replay"
        self._session_draws = 0
        return self._match(self._cached_initial, x, "initial")

    def _replay_renoise(self, x: torch.Tensor) -> torch.Tensor:
        index = self._session_draws
        if index >= len(self._cached_renoise):
            raise RuntimeError(f"lingbot_trace: a replayed session asked for draw {index}, only {self.draws} cached")
        cached = self._cached_renoise[index]
        self._session_draws = index + 1
        return self._match(cached, x, f"r{index:03d}")

    # ── noise ────────────────────────────────────────────────────────────

    def initial(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        target = self._canonical(x)
        if target.ndim != 4 or int(target.shape[1]) != FRAMES_PER_CHUNK * self.chunks:
            # Warmup (or a differently sized rollout): stay inert for the whole
            # run. The timed cache and the last full session's count survive.
            self.armed = False
            self.active = False
            self.replaying = False
            return x
        if self.timed:
            self._check_session()
            if self._cache_ready:
                return self._replay_initial(x)
        self._resolve_topology(x)
        self.armed = True
        self.active = False
        self.replaying = False
        self.renoise_index = 0
        self.renoise_hashes = []
        self.hashes_written = False
        used = self._load("initial.npy", x) if self.replay is not None else x
        self.initial_hash = self._sha256(self._canonical(used))
        if self.replay is None and self.writer:
            np.save(self._path("initial.npy"), np.ascontiguousarray(self._canonical(used).detach().to("cpu").numpy()))
        if self.timed:
            self._cached_initial = self._cache(used)
            self._cached_renoise = []
            self._session_kind = "trace"
            self._session_draws = 0
        return used

    def renoise(self, x: torch.Tensor) -> torch.Tensor:
        if not self.enabled:
            return x
        if self.replaying:
            return self._replay_renoise(x)
        if not self.armed:
            return x
        name = f"r{self.renoise_index:03d}.npy"
        used = self._load(name, x) if self.replay is not None else x
        self.renoise_hashes.append(self._sha256(self._canonical(used)))
        if self.replay is None and self.writer:
            np.save(self._path(name), np.ascontiguousarray(self._canonical(used).detach().to("cpu").numpy()))
        self.renoise_index += 1
        self._write_hashes()
        if self.timed and self._session_kind == "trace":
            self._cached_renoise.append(self._cache(used))
            self._session_draws = len(self._cached_renoise)
            self._cache_ready = self._session_draws == self.draws
        return used

    # ── activation trace ─────────────────────────────────────────────────

    def begin(
        self,
        chunk: int,
        step: int,
        timestep: Any,
        xt: torch.Tensor,
        condition: torch.Tensor,
        camera: torch.Tensor,
        text: torch.Tensor,
    ) -> None:
        if not self.enabled or not self.armed:
            return
        self.active = True
        self.chunk, self.step = int(chunk), int(step)
        self.timestep = int(timestep.detach().to("cpu").reshape(-1)[0]) if torch.is_tensor(timestep) else int(timestep)
        self.hidden = []
        self.pending = {}
        if not self.writer:
            return
        self.pending["xt"] = self._sparse(xt)
        if self.step == 0:
            for name, tensor in (("condition", condition), ("camera", camera), ("text", text)):
                self.pending[name] = self._sparse(tensor)
                self.pending[f"{name}_shape"] = np.asarray(tuple(tensor.shape), dtype=np.int64)

    def layer(self, i: int, before: torch.Tensor, after: torch.Tensor) -> None:
        """Sample [16 tokens, 32 channels] before block 0 and after every block."""
        if not self.active or not self.writer:
            return
        if i == 0:
            self._sample(before)
        self._sample(after)

    def _sample(self, hidden_states: torch.Tensor) -> None:
        h = hidden_states if hidden_states.ndim == 3 else hidden_states.unsqueeze(0)
        if h.shape[1] < TOKEN_START + TOKEN_STRIDE * TOKEN_COUNT or h.shape[2] < CHANNEL_STRIDE * CHANNEL_COUNT:
            return
        tokens = self._indices(h.device, "token")
        channels = self._indices(h.device, "channel")
        # Clone the sparse gather so the full [1,L,5120] activation stays freeable.
        self.hidden.append(h[0].index_select(0, tokens).index_select(1, channels).detach().clone())

    def finish(self, flow: torch.Tensor, x0: torch.Tensor) -> None:
        if not self.active:
            return
        self.active = False  # closes the window before the clean-x0 KV commit
        if self.writer:
            arrays = dict(self.pending)
            arrays["timestep"] = np.asarray(self.timestep, dtype=np.int64)
            arrays["flow"] = self._sparse(flow)
            arrays["x0"] = self._sparse(x0)
            if self.hidden:
                stacked = torch.stack(self.hidden).to("cpu", torch.float32)  # one transfer per step
                arrays["hidden"] = np.ascontiguousarray(stacked.numpy())
            np.savez(self._path(f"c{self.chunk:02d}s{self.step}.npz"), **arrays)
            # Overwritten per step, so the file holds the final step's clean x0.
            clean = self._canonical(x0).detach().to("cpu", torch.float32)
            np.save(self._path(f"clean{self.chunk:02d}.npy"), np.ascontiguousarray(clean.numpy()))
        self.hidden = []
        self.pending = {}
        self._write_hashes()


_TRACE = _Trace()


def initial(x: torch.Tensor) -> torch.Tensor:
    """Pin (replay) or record (capture) the rollout's initial noise."""
    return _TRACE.initial(x)


def renoise(x: torch.Tensor) -> torch.Tensor:
    """Pin (replay) or record (capture) one inter-step re-noise draw."""
    return _TRACE.renoise(x)


def begin(
    chunk: int,
    step: int,
    timestep: Any,
    xt: torch.Tensor,
    condition: torch.Tensor,
    camera: torch.Tensor,
    text: torch.Tensor,
) -> None:
    """Open the trace window for one DMD probe."""
    _TRACE.begin(chunk, step, timestep, xt, condition, camera, text)


def layer(i: int, before: torch.Tensor, after: torch.Tensor) -> None:
    """Record block ``i``'s hidden states (``before`` only for block 0)."""
    _TRACE.layer(i, before, after)


def finish(flow: torch.Tensor, x0: torch.Tensor) -> None:
    """Close the trace window and flush this step's artifacts."""
    _TRACE.finish(flow, x0)
