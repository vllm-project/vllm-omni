# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Model-side producer of duplex action-capture payloads.

The machinery every duplex model needs to emit one capture payload per sampled
unit step: the per-scope seed derivation, the pre-truncation log-probability
measure, the per-step row identity with its derived generators, the per-scope
``seq`` counter, and the stash the sampler publishes on
``OmniSamplingOutput.action_capture``. A model adds its own unit counter,
policy measure and forcing reasons.

A step whose rows carry no capture envelope is empty: no generator is derived
and ``effective_generators`` returns the sampling metadata's own map.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from typing import Any

import torch

from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.worker_v2.omni_sampler import OmniSamplingOutput

__all__ = [
    "LISTENING_RESPONSE_INDEX",
    "CaptureRow",
    "CaptureStep",
    "DuplexActionCaptureProducer",
    "capture_log",
    "capture_log1m",
    "capture_seed",
    "masked_log_softmax",
    "publish_action_capture",
]

_MASK64 = (1 << 64) - 1
_HIT_FLOOR = torch.finfo(torch.float32).tiny
_MISS_FLOOR = 1e-7
LISTENING_RESPONSE_INDEX = -1


def capture_seed(session_seed: int, epoch: int, response_index: int) -> int:
    """The derived per-scope seed: a splitmix64 mix of ``(session_seed, epoch, response_index)``.

    Deterministic and hash-seed independent, so a trainer re-derives it from the
    record's session seed, epoch and scope index; the payload carries it as
    ``effective_seed``.

    Args:
        session_seed: The session's seed.
        epoch: The session epoch the scope's appends were submitted in.
        response_index: The capture envelope's scope index: a response's bind
            count (positive), a listening scope's ``-(serial + 1)`` (negative;
            ``LISTENING_RESPONSE_INDEX`` is a session's first listening scope),
            or ``LISTENING_RESPONSE_INDEX`` for a null index.

    Returns:
        A non-negative 63-bit integer.
    """
    value = (int(session_seed) & _MASK64) + 0x9E3779B97F4A7C15
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9 & _MASK64
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB & _MASK64
    for mix in (int(epoch), int(response_index)):
        for half in (mix & 0xFFFFFFFF, (mix >> 32) & 0xFFFFFFFF):
            value = (value ^ half) & _MASK64
            value = ((value << 17) | (value >> 47)) & _MASK64
            value = (value ^ (value >> 22)) * 0x2545F4914F6CDD1D & _MASK64
    return value & 0x7FFFFFFFFFFFFFFF


def capture_log(probability: float) -> float:
    """``log(p)`` with ``p`` floored at the fp32 ``tiny``: a saturated hit stays finite."""
    return math.log(max(float(probability), _HIT_FLOOR))


def capture_log1m(probability: float) -> float:
    """``log(1 - p)`` with ``1 - p`` floored at ``1e-7``: a saturated miss stays finite."""
    return math.log(max(1.0 - float(probability), _MISS_FLOOR))


def masked_log_softmax(
    logits: torch.Tensor,
    forbidden_index: torch.Tensor | None,
    temperatures: torch.Tensor,
) -> torch.Tensor:
    """The pre-truncation stage measure ``log_softmax(mask(logits) / T)`` in fp32.

    Args:
        logits: ``(..., vocab)`` raw logits: before the repetition penalty, any
            per-session logit scaling and the top-k/top-p truncation.
        forbidden_index: 1-D tensor of forbidden token ids, or ``None``.
        temperatures: Per-row temperatures (``logits.shape[:-1]`` values); a
            row at ``<= 0``, the greedy rule, records at 1.

    Returns:
        fp32 log-probabilities of ``logits.shape``.
    """
    masked = logits.clone().float()
    if forbidden_index is not None and forbidden_index.numel():
        masked.index_fill_(-1, forbidden_index.to(device=masked.device, dtype=torch.long), float("-inf"))
    scaled = torch.as_tensor(temperatures, dtype=torch.float32, device=masked.device)
    scaled = torch.where(scaled > 0, scaled, torch.ones_like(scaled))
    return torch.log_softmax(masked / scaled.unsqueeze(-1), dim=-1)


@dataclass(frozen=True, slots=True)
class CaptureRow:
    """One capture row's step identity, read from its ``DuplexSamplingRow``."""

    request_id: str
    session_id: str
    epoch: int
    envelope_seq: int
    response_index: int | None
    effective_seed: int | None


@dataclass(frozen=True, slots=True)
class CaptureStep:
    """The capture rows of one decode step, keyed by row index."""

    rows: Mapping[int, CaptureRow]
    generators: Mapping[int, torch.Generator]

    def targets(self, row_idxs: Iterable[int]) -> list[int]:
        """The capture rows among ``row_idxs``, in their order."""
        return [row_idx for row_idx in row_idxs if row_idx in self.rows]


class DuplexActionCaptureProducer:
    """Per-model capture state: the current step, the derived generators and the per-scope ``seq`` counters.

    One per model instance. Construction needs nothing, so a model built without
    its own ``__init__`` can create it lazily on first capture use.
    """

    def __init__(self) -> None:
        self._step = CaptureStep(rows={}, generators={})
        self._generators: dict[tuple[str, int, int], tuple[int, torch.Generator]] = {}
        self._seqs: dict[str, dict[int, int]] = {}
        self._stash: dict[str, Any] = {}

    @property
    def step(self) -> CaptureStep:
        """The step ``begin_step`` last began; empty before the first one."""
        return self._step

    def begin_step(self, rows: tuple[DuplexSamplingRow, ...], device: torch.device) -> CaptureStep:
        """Start one decode step: resolve the capture rows' identity and their generators.

        A row with a capture envelope is a capture row. Its generator is derived
        once per ``(session_id, epoch, response_index)`` and cached, so a fixed
        seed replays identically and a new scope re-derives it. The envelope's
        ``response_index`` is the scope index the append was submitted under: a
        response's bind count (positive) or a listening scope's ``-(serial + 1)``
        (negative), so every scope of a session draws from its own generator; a
        null index derives and caches under ``LISTENING_RESPONSE_INDEX``.

        Args:
            rows: The step's duplex rows as the runner built them.
            device: The step's logits device, where the draws run.

        Returns:
            The step, also remembered as ``step``; the next ``take_step`` publishes its stash.

        Raises:
            ValueError: A capture row whose envelope lacks a session id, an epoch or a seq.
        """
        identities: dict[int, CaptureRow] = {}
        generators: dict[int, torch.Generator] = {}
        for row in rows:
            envelope = getattr(row, "action_capture", None)
            if envelope is None:
                continue
            if not row.session_id or row.epoch is None or row.seq is None:
                raise ValueError(
                    f"action capture row {row.request_id!r} has no session_id, epoch or seq in its duplex envelope"
                )
            epoch = int(row.epoch)
            response_index = envelope.get("response_index")
            response_index = response_index if _is_int(response_index) else None
            seed = envelope.get("seed")
            effective_seed = None
            if _is_int(seed):
                scope_index = response_index if response_index is not None else LISTENING_RESPONSE_INDEX
                key = (row.session_id, epoch, scope_index)
                entry = self._generators.get(key)
                if entry is None:
                    effective_seed = capture_seed(seed, epoch, scope_index)
                    generator = torch.Generator(device=device)
                    generator.manual_seed(effective_seed)
                    entry = (effective_seed, generator)
                    self._generators[key] = entry
                effective_seed, generator = entry
                generators[row.row_idx] = generator
            identities[row.row_idx] = CaptureRow(
                request_id=row.request_id,
                session_id=row.session_id,
                epoch=epoch,
                envelope_seq=int(row.seq),
                response_index=response_index,
                effective_seed=effective_seed,
            )
        self._step = CaptureStep(rows=identities, generators=generators)
        self._stash = {}
        return self._step

    def effective_generators(self, sampling_metadata: Any) -> dict[int, torch.Generator]:
        """The generator map this step's draws consume: the metadata's, with the capture rows' overriding.

        Args:
            sampling_metadata: The step's sampling metadata (``generators`` is its per-row map).

        Returns:
            The metadata's own map when no capture row derived a generator, else the merged copy.
        """
        metadata_generators: dict[int, torch.Generator] = getattr(sampling_metadata, "generators", {}) or {}
        if not self._step.generators:
            return metadata_generators
        merged = dict(metadata_generators)
        merged.update(self._step.generators)
        return merged

    def next_seq(self, session_id: str, epoch: int, envelope_seq: int) -> int:
        """The capture ``seq`` of the next payload of ``(session_id, epoch)``.

        Strictly monotone per scope: the first payload takes the envelope seq
        (the ledger joins a unit to its input annotation by it), each later one
        is one more, and a request whose envelope seq outran the counter lifts it.

        Args:
            session_id: The session.
            epoch: The session epoch; a new epoch is a new counter, as ledger scopes never span epochs.
            envelope_seq: The row's append-envelope seq, frozen at request creation.
        """
        per_epoch = self._seqs.setdefault(session_id, {})
        seq = max(per_epoch.get(epoch, 0), envelope_seq - 1) + 1
        per_epoch[epoch] = seq
        return seq

    def effective_seed(self, row_idx: int) -> int | None:
        """The derived seed of ``row_idx``'s generator (the payload's ``effective_seed``), or ``None``."""
        row = self._step.rows.get(row_idx)
        return None if row is None else row.effective_seed

    def response_index(self, row_idx: int) -> int | None:
        """The scope index stamped on ``row_idx``'s capture envelope (``None`` when absent)."""
        row = self._step.rows.get(row_idx)
        return None if row is None else row.response_index

    def stash(self, row_idx: int, payload: Mapping[str, Any]) -> None:
        """Queue ``payload`` as the unit step of ``row_idx``'s request, for this step's publish.

        Args:
            row_idx: A capture row of the current step.
            payload: The wire payload (``build_unit_payload``'s output).

        Raises:
            KeyError: ``row_idx`` is not a capture row of the current step.
        """
        row = self._step.rows.get(row_idx)
        if row is None:
            raise KeyError(f"row {row_idx} is not a capture row of this step")
        self._stash[row.request_id] = dict(payload)

    def take_step(self) -> dict[str, Any]:
        """The step's stashed payloads keyed by request id, cleared; empty when the step stashed none."""
        stash, self._stash = self._stash, {}
        return stash

    def forget_sessions(self, session_ids: Iterable[str]) -> None:
        """Drop the derived generators and ``seq`` counters of ended sessions.

        Args:
            session_ids: The sessions whose requests finished.
        """
        sessions = set(session_ids)
        self._generators = {key: entry for key, entry in self._generators.items() if key[0] not in sessions}
        for session_id in sessions:
            self._seqs.pop(session_id, None)


def publish_action_capture(output: OmniSamplingOutput, entries: Mapping[str, Any]) -> OmniSamplingOutput:
    """Return ``output`` with ``action_capture`` set to ``dict(entries)`` and every other field untouched.

    The model's own ``include_hidden_states`` and ``finalize_multimodal`` decisions stay with its sampler.

    Args:
        output: The step's sampling output.
        entries: This step's payloads keyed by request id; every key must be a
            request of the step's batch (the runner rejects any other).
    """
    return replace(output, action_capture=dict(entries))


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)
