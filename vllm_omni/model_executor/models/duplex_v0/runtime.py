# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Shared runtime backend, per-session state, and lazy provider for duplex-v0.

Follows the shared-backend / per-session-state split used by
:mod:`vllm_omni.engine.duplex.smart_turn` and :mod:`vllm_omni.engine.duplex.vad`:

* :class:`DuplexV0ControllerBackend`: holds the immutable eval-mode
  :class:`DuplexV0AudioEncoder` and :class:`DuplexV0TurnController` weights on
  the target device and is safe to share across concurrent sessions.
* :class:`DuplexV0SessionState`: owns the isolated per-session streaming audio
  tail, Transformer KV caches, and a per-session lock, advanced one 80 ms
  (1280-sample, 16 kHz) frame at a time via :meth:`step` or across multiple
  sessions at once via :meth:`step_batch`.
* :class:`DuplexV0ControllerProvider`: resolves and lazily loads one shared
  backend per engine process.
* :class:`TurnPrediction` and :func:`pcm16_frame_to_float32`: typed prediction
  container and s16le PCM conversion helper.
"""

from __future__ import annotations

import threading
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.duplex_v0.checkpoint import (
    DuplexV0ControllerUnavailableError,
    load_audio_encoder,
    load_turn_controller,
    resolve_duplex_v0_artifacts,
    validate_artifact_args,
)
from vllm_omni.model_executor.models.duplex_v0.streaming import (
    FRAME_PCM16_BYTES,
    FRAME_SAMPLES,
    SAMPLE_RATE_HZ,
    TURN_LABELS,
    AudioEncoderState,
    CausalTransformerState,
    DuplexV0AudioEncoder,
    DuplexV0TurnController,
    TurnAction,
)
from vllm_omni.platforms import current_omni_platform

logger = init_logger(__name__)


@dataclass(frozen=True, slots=True)
class TurnPrediction:
    """Per-frame output of :class:`DuplexV0ControllerBackend`."""

    action: TurnAction
    probabilities: tuple[float, float, float, float]

    @property
    def label(self) -> str:
        """Return the uppercase action label string for :attr:`action`."""
        return TURN_LABELS[int(self.action)]

    def prob(self, action: TurnAction) -> float:
        """Return the predicted probability for ``action``."""
        return self.probabilities[int(action)]

    def as_dict(self) -> dict[str, float]:
        """Return probabilities keyed by action name in :data:`TURN_LABELS`."""
        return {name: self.probabilities[idx] for idx, name in enumerate(TURN_LABELS)}


@dataclass(slots=True, eq=False)
class DuplexV0SessionState:
    """Isolated per-session streaming state compared and hashed by object identity."""

    encoder: AudioEncoderState
    controller: CausalTransformerState
    frames_processed: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)


def _prediction_from_probs(probs_row: Sequence[float]) -> TurnPrediction:
    """Convert a 4-element probability sequence into a :class:`TurnPrediction`."""
    probs: tuple[float, float, float, float] = (
        float(probs_row[0]),
        float(probs_row[1]),
        float(probs_row[2]),
        float(probs_row[3]),
    )
    action = TurnAction(int(np.argmax(probs)))
    return TurnPrediction(action=action, probabilities=probs)


def pcm16_frame_to_float32(pcm16: bytes | bytearray | memoryview | np.ndarray) -> np.ndarray:
    """Convert one 80 ms 16 kHz mono s16le PCM frame into float32 ``[1280]`` in ``[-1, 1]``.

    Raises ``ValueError`` if an array is not 1D ``int16`` of length 1280 or a
    byte buffer does not contain exactly 2560 bytes.
    """
    if isinstance(pcm16, np.ndarray):
        arr = np.asarray(pcm16)
        if arr.dtype != np.int16 or arr.ndim != 1 or arr.shape[0] != FRAME_SAMPLES:
            raise ValueError(
                f"Expected 1D int16 array of shape ({FRAME_SAMPLES},); got dtype={arr.dtype}, shape={arr.shape}"
            )
        return np.ascontiguousarray(arr.astype(np.float32) / 32768.0)
    buf = memoryview(pcm16)
    if buf.nbytes != FRAME_PCM16_BYTES:
        raise ValueError(f"Expected {FRAME_PCM16_BYTES} bytes for an 80 ms 16 kHz PCM16 mono frame; got {buf.nbytes}")
    samples = np.frombuffer(buf, dtype="<i2")
    return np.ascontiguousarray(samples.astype(np.float32) / 32768.0)


def _normalize_float_frame(frame: np.ndarray | torch.Tensor, name: str) -> torch.Tensor:
    """Validate shape ``(1280,)`` and floating-point dtype, returning a float32 tensor."""
    if isinstance(frame, torch.Tensor):
        if frame.ndim != 1 or frame.shape[0] != FRAME_SAMPLES:
            raise ValueError(f"{name} must have shape ({FRAME_SAMPLES},); got {tuple(frame.shape)}")
        if not frame.is_floating_point():
            raise ValueError(f"{name} tensor must be floating-point; got dtype={frame.dtype}")
        return frame.detach().to(dtype=torch.float32)

    arr = np.asarray(frame)
    if arr.ndim != 1 or arr.shape[0] != FRAME_SAMPLES:
        raise ValueError(f"{name} must have shape ({FRAME_SAMPLES},); got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.floating):
        raise ValueError(f"{name} array must be floating-point; got dtype={arr.dtype}")
    with np.errstate(over="ignore"):
        arr_f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return torch.from_numpy(arr_f32)


def _stack_and_validate_wav(
    frames: Sequence[tuple[np.ndarray | torch.Tensor, str]],
    device: torch.device,
) -> torch.Tensor:
    """Stack float frames, verify finiteness once over the batch, and transfer to ``device``.

    Checks finiteness on CPU before H2D transfer when all inputs originate on
    CPU (zero accelerator syncs and one combined H2D copy), or runs a single
    batched finite check when inputs already reside on ``device``. Only scans
    individual rows on the error path to report the offending argument name.
    """
    tensors = [_normalize_float_frame(frame, name) for frame, name in frames]
    if all(t.device == tensors[0].device for t in tensors):
        wav = torch.stack(tensors, dim=0)
    else:
        wav = torch.stack([t.to(device=device) for t in tensors], dim=0)
    if not bool(torch.isfinite(wav).all().item()):
        for idx, (_, name) in enumerate(frames):
            if not bool(torch.isfinite(wav[idx]).all().item()):
                raise ValueError(f"{name} must contain only finite values")
    return wav if wav.device == device else wav.to(device=device)


class DuplexV0ControllerBackend:
    """Shared streaming encoder + turn controller runtime for RightNowAI/duplex-v0."""

    sample_rate_hz: int = SAMPLE_RATE_HZ
    frame_samples: int = FRAME_SAMPLES

    def __init__(
        self,
        encoder: DuplexV0AudioEncoder,
        controller: DuplexV0TurnController,
        *,
        device: torch.device | str | None = None,
        use_autocast: bool | None = None,
        autocast_dtype: torch.dtype = torch.bfloat16,
        warmup_steps: int = 0,
    ) -> None:
        """Bind eval-mode ``encoder`` and ``controller`` on ``device`` and run optional warm-up.

        Raises :class:`DuplexV0ControllerUnavailableError` if ``encoder.cfg['out_dim']``
        does not match ``controller.cfg['feat_dim']``.
        """
        if encoder.cfg["out_dim"] != controller.cfg["feat_dim"]:
            raise DuplexV0ControllerUnavailableError(
                f"Encoder out_dim ({encoder.cfg['out_dim']}) does not match "
                f"controller feat_dim ({controller.cfg['feat_dim']})"
            )
        target_device = torch.device(device) if device is not None else next(encoder.parameters()).device
        self.encoder = encoder.to(target_device).eval()
        self.device = next(self.encoder.parameters()).device
        self.controller = controller.to(self.device).eval()
        self.use_autocast = (self.device.type != "cpu") if use_autocast is None else use_autocast
        self.autocast_dtype = autocast_dtype
        if warmup_steps > 0:
            self._warm_up(warmup_steps)

    @classmethod
    def from_checkpoints(
        cls,
        encoder_path: str | Path,
        controller_path: str | Path,
        *,
        encoder_config_path: str | Path | None = None,
        controller_config_path: str | Path | None = None,
        device: torch.device | str = "cpu",
        use_autocast: bool | None = None,
        autocast_dtype: torch.dtype = torch.bfloat16,
        warmup_steps: int | None = None,
    ) -> DuplexV0ControllerBackend:
        """Load encoder and turn controller checkpoints from disk and build a shared backend."""
        target_device = torch.device(device)
        encoder = load_audio_encoder(encoder_path, config_path=encoder_config_path, device=target_device)
        controller = load_turn_controller(
            controller_path,
            config_path=controller_config_path,
            device=target_device,
        )
        resolved_warmup = (30 if target_device.type != "cpu" else 0) if warmup_steps is None else warmup_steps
        return cls(
            encoder,
            controller,
            device=target_device,
            use_autocast=use_autocast,
            autocast_dtype=autocast_dtype,
            warmup_steps=resolved_warmup,
        )

    def _warm_up(self, steps: int) -> None:
        """Run ``steps`` silent frames on a throwaway session to amortize accelerator setup."""
        session = self.new_session()
        silence = np.zeros(FRAME_SAMPLES, dtype=np.float32)
        for _ in range(steps):
            self.step(session, silence, silence)

    def new_session(self) -> DuplexV0SessionState:
        """Allocate fresh per-session streaming state (batch=2 for caller and assistant)."""
        return DuplexV0SessionState(
            encoder=self.encoder.init_state(batch=2, device=self.device),
            controller=self.controller.init_state(),
            frames_processed=0,
        )

    def reset_session(self, session: DuplexV0SessionState) -> None:
        """Reset an existing session state in place under its per-session lock."""
        fresh_enc = self.encoder.init_state(batch=2, device=self.device)
        fresh_ctl = self.controller.init_state()
        with session._lock:
            session.encoder = fresh_enc
            session.controller = fresh_ctl
            session.frames_processed = 0

    @torch.inference_mode()
    def step(
        self,
        session: DuplexV0SessionState,
        caller_frame: np.ndarray | torch.Tensor,
        own_frame: np.ndarray | torch.Tensor,
    ) -> TurnPrediction:
        """Process one 80 ms (1280-sample, 16 kHz) float32 caller/assistant frame pair.

        Validates finite inputs before acquiring ``session._lock`` so rejected
        frames never mutate session state. Raises ``ValueError`` on invalid
        shape, dtype, or non-finite values.
        """
        wav = _stack_and_validate_wav(((caller_frame, "caller_frame"), (own_frame, "own_frame")), self.device)
        autocast_ctx = current_omni_platform.create_autocast_context(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.use_autocast,
        )
        with session._lock:
            with autocast_ctx:
                feats, next_enc = self.encoder.step(wav, session.encoder)
                logits, next_ctl = self.controller.step(feats[0:1], feats[1:2], session.controller)
            probs_list = torch.softmax(logits[0, -1].float(), dim=-1).cpu().tolist()
            session.encoder = next_enc
            session.controller = next_ctl
            session.frames_processed += 1
        return _prediction_from_probs(probs_list)

    def step_pcm16(
        self,
        session: DuplexV0SessionState,
        caller_pcm16: bytes | bytearray | memoryview | np.ndarray,
        own_pcm16: bytes | bytearray | memoryview | np.ndarray,
    ) -> TurnPrediction:
        """Process one 80 ms 16 kHz mono s16le PCM caller/assistant frame pair."""
        return self.step(
            session,
            pcm16_frame_to_float32(caller_pcm16),
            pcm16_frame_to_float32(own_pcm16),
        )

    @torch.inference_mode()
    def step_batch(
        self,
        sessions: Sequence[DuplexV0SessionState],
        caller_frames: Sequence[np.ndarray | torch.Tensor],
        own_frames: Sequence[np.ndarray | torch.Tensor],
    ) -> list[TurnPrediction]:
        """Process one 80 ms frame per session in a single batched forward pass and host sync.

        Acquires per-session locks in deterministic ``id(session)`` order to
        prevent deadlocks across overlapping concurrent batches. Raises
        ``ValueError`` on mismatched sequence lengths, duplicate sessions, or
        invalid frames.
        """
        if not (len(sessions) == len(caller_frames) == len(own_frames)):
            raise ValueError(
                "sessions, caller_frames, and own_frames must have the same length; "
                f"got {len(sessions)}, {len(caller_frames)}, {len(own_frames)}"
            )
        if not sessions:
            return []
        if len({id(sess) for sess in sessions}) != len(sessions):
            raise ValueError("step_batch does not allow duplicate sessions in a single call")
        if len(sessions) == 1:
            return [self.step(sessions[0], caller_frames[0], own_frames[0])]

        named_frames: list[tuple[np.ndarray | torch.Tensor, str]] = []
        for idx, (caller_frame, own_frame) in enumerate(zip(caller_frames, own_frames)):
            named_frames.append((caller_frame, f"caller_frames[{idx}]"))
            named_frames.append((own_frame, f"own_frames[{idx}]"))
        wav = _stack_and_validate_wav(named_frames, self.device)

        autocast_ctx = current_omni_platform.create_autocast_context(
            device_type=self.device.type,
            dtype=self.autocast_dtype,
            enabled=self.use_autocast,
        )
        ordered_sessions = sorted(sessions, key=id)
        with ExitStack() as stack:
            for sess in ordered_sessions:
                stack.enter_context(sess._lock)
            with autocast_ctx:
                feats, next_encs = self.encoder.step_batched(
                    wav,
                    [sess.encoder for sess in sessions],
                    batch_per_state=2,
                )
                logits, next_ctls = self.controller.step_batched(
                    feats[0::2],
                    feats[1::2],
                    [sess.controller for sess in sessions],
                )
            probs_rows = torch.softmax(logits[:, -1].float(), dim=-1).cpu().tolist()
            for sess, next_enc, next_ctl in zip(sessions, next_encs, next_ctls):
                sess.encoder = next_enc
                sess.controller = next_ctl
                sess.frames_processed += 1
        return [_prediction_from_probs(row) for row in probs_rows]

    def step_batch_pcm16(
        self,
        sessions: Sequence[DuplexV0SessionState],
        caller_pcm16s: Sequence[bytes | bytearray | memoryview | np.ndarray],
        own_pcm16s: Sequence[bytes | bytearray | memoryview | np.ndarray],
    ) -> list[TurnPrediction]:
        """Process one 80 ms s16le PCM frame per session in a single batched forward pass."""
        if not (len(sessions) == len(caller_pcm16s) == len(own_pcm16s)):
            raise ValueError(
                "sessions, caller_pcm16s, and own_pcm16s must have the same length; "
                f"got {len(sessions)}, {len(caller_pcm16s)}, {len(own_pcm16s)}"
            )
        return self.step_batch(
            sessions,
            [pcm16_frame_to_float32(frame) for frame in caller_pcm16s],
            [pcm16_frame_to_float32(frame) for frame in own_pcm16s],
        )


class DuplexV0ControllerProvider:
    """Resolve and lazily load the single shared duplex-v0 controller backend.

    Explicit local paths (``model_path`` or ``encoder_path`` /
    ``controller_path``) never fall back to the Hugging Face cache. When no
    local paths are configured, the four checkpoint files are looked up in the
    local Hugging Face cache at the pinned :data:`DUPLEX_V0_REVISION` (without
    SHA-256 hashing so startup stays fast and local fine-tuned weights are
    supported).
    """

    def __init__(
        self,
        *,
        model_path: str | Path | None = None,
        encoder_path: str | Path | None = None,
        controller_path: str | Path | None = None,
        encoder_config_path: str | Path | None = None,
        controller_config_path: str | Path | None = None,
        device: torch.device | str = "cpu",
        use_autocast: bool | None = None,
        autocast_dtype: torch.dtype = torch.bfloat16,
        warmup_steps: int | None = None,
    ) -> None:
        """Configure artifact locations and device options; raises ``ValueError`` on conflicting path args."""
        validate_artifact_args(
            model_path=model_path,
            encoder_path=encoder_path,
            controller_path=controller_path,
            encoder_config_path=encoder_config_path,
            controller_config_path=controller_config_path,
        )

        self.model_path = str(model_path) if model_path is not None else None
        self.encoder_path = str(encoder_path) if encoder_path is not None else None
        self.controller_path = str(controller_path) if controller_path is not None else None
        self.encoder_config_path = str(encoder_config_path) if encoder_config_path is not None else None
        self.controller_config_path = str(controller_config_path) if controller_config_path is not None else None
        self.device = torch.device(device)
        self.use_autocast = use_autocast
        self.autocast_dtype = autocast_dtype
        self.warmup_steps = warmup_steps
        self._backend: DuplexV0ControllerBackend | None = None
        self._lock = threading.Lock()

    def get(self) -> DuplexV0ControllerBackend:
        """Return the shared backend, loading it once on first call.

        Normalizes resolution, I/O, and initialization errors into
        :class:`DuplexV0ControllerUnavailableError` while preserving ``__cause__``.
        """
        if self._backend is not None:
            return self._backend
        with self._lock:
            if self._backend is None:
                try:
                    artifacts = resolve_duplex_v0_artifacts(
                        model_path=self.model_path,
                        encoder_path=self.encoder_path,
                        controller_path=self.controller_path,
                        encoder_config_path=self.encoder_config_path,
                        controller_config_path=self.controller_config_path,
                    )
                    self._backend = DuplexV0ControllerBackend.from_checkpoints(
                        artifacts.encoder_weights,
                        artifacts.controller_weights,
                        encoder_config_path=artifacts.encoder_config,
                        controller_config_path=artifacts.controller_config,
                        device=self.device,
                        use_autocast=self.use_autocast,
                        autocast_dtype=self.autocast_dtype,
                        warmup_steps=self.warmup_steps,
                    )
                except DuplexV0ControllerUnavailableError:
                    raise
                except Exception as exc:
                    raise DuplexV0ControllerUnavailableError(
                        "Could not initialize RightNowAI/duplex-v0 encoder and turn controller; "
                        "check checkpoint paths and local Hugging Face cache access"
                    ) from exc
                logger.info(
                    "Loaded RightNowAI/duplex-v0 encoder (%s) and turn controller (%s) on %s",
                    artifacts.encoder_weights,
                    artifacts.controller_weights,
                    self.device,
                )
        return self._backend
