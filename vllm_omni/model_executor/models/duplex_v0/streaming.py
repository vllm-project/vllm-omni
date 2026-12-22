# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Causal streaming audio encoder and turn controller for RightNowAI/duplex-v0.

Implements the audio frame-grid constants (16 kHz mono, 80 ms / 1280-sample
frames, 10 ms mel hop, 4-frame mel patches at 25 Hz, 2 tokens per frame,
1280-d Step-Audio R1.1 encoder width) and the two lightweight streaming models
shipped with ``RightNowAI/duplex-v0`` (Apache-2.0):

* :class:`CausalTransformer` and :class:`CausalTransformerBlock`: pre-norm
  sliding-window causal Transformer with float64 rotary position angles and
  equivalent offline (:meth:`forward`) and streaming (:meth:`step`,
  :meth:`step_batched`) execution.
* :class:`StreamingMel` and :class:`DuplexV0AudioEncoder`: causal log-mel front
  end (240-sample STFT history tail, Slaney filterbank stored in checkpoint
  buffers) and distilled streaming audio encoder (~38.8M parameters).
* :class:`DuplexV0TurnController` and :class:`TurnAction`: causal streaming
  turn controller (~89.0M parameters) reading caller and assistant features
  jointly at 12.5 Hz and predicting ``WAIT``, ``START``, ``STOP``, or
  ``BACKCHANNEL``.
"""

from __future__ import annotations

from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from enum import IntEnum

import torch
import torch.nn as nn
import torch.nn.functional as F

from vllm_omni.platforms import current_omni_platform

SAMPLE_RATE_HZ: int = 16_000
FRAME_MS: int = 80
FRAME_SAMPLES: int = SAMPLE_RATE_HZ * FRAME_MS // 1000
FRAME_PCM16_BYTES: int = FRAME_SAMPLES * 2
MEL_HOP_SAMPLES: int = 160
MEL_N_FFT: int = 400
MEL_N_MELS: int = 128
MEL_PATCH_SIZE: int = 4
MEL_TAIL_SAMPLES: int = MEL_N_FFT - MEL_HOP_SAMPLES
SAMPLES_PER_ENCODER_TOKEN: int = MEL_HOP_SAMPLES * MEL_PATCH_SIZE
TOKENS_PER_FRAME: int = FRAME_SAMPLES // SAMPLES_PER_ENCODER_TOKEN
ENCODER_OUT_DIM: int = 1280


class TurnAction(IntEnum):
    """Turn-taking actions predicted by the RightNowAI/duplex-v0 controller."""

    WAIT = 0
    START = 1
    STOP = 2
    BACKCHANNEL = 3


TURN_LABELS: tuple[str, ...] = ("WAIT", "START", "STOP", "BACKCHANNEL")


@dataclass(slots=True)
class CausalTransformerState:
    """Per-session streaming state for :class:`CausalTransformer`."""

    pos: int
    cache: list[tuple[torch.Tensor, torch.Tensor] | None]


@dataclass(slots=True)
class AudioEncoderState:
    """Per-session streaming state for :class:`DuplexV0AudioEncoder`."""

    tail: torch.Tensor
    tf: CausalTransformerState


def _use_device_float64(device: torch.device) -> bool:
    """Return whether ``device`` should run float64 RoPE angle math natively."""
    if device.type == "cpu":
        return True
    if device.type in ("mps", "xpu"):
        return False
    return current_omni_platform.supports_float64() and not current_omni_platform.is_npu()


def _rope(
    pos: torch.Tensor,
    dim: int,
    device: torch.device,
    inv: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute float32 cos/sin RoPE tables ``[..., dim // 2]`` using float64 angles.

    Accepts either 1D ``pos`` ``[T]`` (uniform batch positions) or 2D ``pos``
    ``[B, T]`` (per-session positions for cross-session batching). Using
    float64 angles prevents phase precision loss during hour-long sessions; on
    devices without native float64 support (e.g. MUSA, MPS, XPU, NPU), angles
    are computed on CPU in float64 and transferred to ``device`` as float32.
    """
    compute_device = device if _use_device_float64(device) else torch.device("cpu")
    if inv is None or inv.device != compute_device:
        freqs = torch.arange(0, dim, 2, device=compute_device, dtype=torch.float64) / dim
        inv = 1.0 / (10000.0**freqs)
    ang = pos.to(device=compute_device, dtype=torch.float64)[..., None] * inv
    cos = ang.cos().float()
    sin = ang.sin().float()
    if compute_device != device:
        cos = cos.to(device=device)
        sin = sin.to(device=device)
    return cos, sin


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply rotary embeddings to ``x`` of shape ``[B, H, T, Dh]``."""
    x1, x2 = x[..., 0::2], x[..., 1::2]
    cos_t = cos.to(x.dtype)
    sin_t = sin.to(x.dtype)
    return torch.stack((x1 * cos_t - x2 * sin_t, x1 * sin_t + x2 * cos_t), dim=-1).flatten(-2)


class CausalTransformerBlock(nn.Module):
    """Pre-norm Transformer block with RoPE and sliding-window causal attention."""

    def __init__(self, dim: int, heads: int, mlp_ratio: int = 4) -> None:
        """Initialize attention and MLP projections; raises ``ValueError`` on invalid head geometry."""
        super().__init__()
        if dim <= 0 or heads <= 0 or dim % heads != 0 or (dim // heads) % 2 != 0:
            raise ValueError(
                f"dim must be positive, divisible by heads, and have even head_dim; got dim={dim}, heads={heads}"
            )
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_ratio * dim),
            nn.GELU(),
            nn.Linear(mlp_ratio * dim, dim),
        )

    def _qkv(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project ``x`` ``[B, T, D]`` to rotated queries/keys and values ``[B, H, T, Dh]``."""
        batch, seq_len, dim = x.shape
        qkv = self.qkv(self.ln1(x)).view(batch, seq_len, 3, self.heads, dim // self.heads).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        return _rotate(q, cos, sin), _rotate(k, cos, sin), v

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """Run one offline sliding-window causal attention and MLP block on ``x`` ``[B, T, D]``."""
        q, k, v = self._qkv(x, cos, sin)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attn.transpose(1, 2).flatten(2))
        return x + self.mlp(self.ln2(x))

    def step(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        mask: torch.Tensor,
        cache: tuple[torch.Tensor, torch.Tensor] | None,
        window: int,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        """Advance one chunk ``x`` ``[B, t, D]`` using a fixed-shape KV cache.

        The attention ``mask`` is computed once per :class:`CausalTransformer`
        step and shared across all layers. The cache is allocated at its full
        ``window - 1`` width on the first step so tensor shapes stay constant.
        """
        q, k, v = self._qkv(x, cos, sin)
        keep = window - 1
        if cache is None:
            cache = (
                k.new_zeros(k.shape[0], k.shape[1], keep, k.shape[3]),
                v.new_zeros(v.shape[0], v.shape[1], keep, v.shape[3]),
            )
        k = torch.cat([cache[0], k], dim=2)
        v = torch.cat([cache[1], v], dim=2)
        t = q.shape[2]
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        x = x + self.out(attn.transpose(1, 2).flatten(2))
        return x + self.mlp(self.ln2(x)), (k[:, :, t:], v[:, :, t:])


class CausalTransformer(nn.Module):
    """Sliding-window causal Transformer with equivalent offline and streaming paths.

    Steady-state (full-window) step masks are cached per ``(chunk_len, device)``
    and reused across steps. Float64 RoPE inverse frequencies are cached per
    compute device in a plain dictionary rather than registered as a module
    buffer so ``model.to(device)`` never attempts to move float64 tensors onto
    accelerators without float64 support and ``state_dict()`` stays identical
    to the upstream checkpoints.
    """

    def __init__(self, dim: int, layers: int, heads: int, window: int) -> None:
        """Build ``layers`` causal blocks with attention width ``window``; raises ``ValueError`` if non-positive."""
        super().__init__()
        if layers <= 0:
            raise ValueError(f"layers must be positive; got {layers}")
        if window <= 0:
            raise ValueError(f"window must be positive; got {window}")
        self.dim = dim
        self.heads = heads
        self.window = window
        self.blocks = nn.ModuleList([CausalTransformerBlock(dim, heads) for _ in range(layers)])
        self._steady_step_masks: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._rope_inv_cache: dict[torch.device, torch.Tensor] = {}

    def _rope_tables(self, pos: torch.Tensor, target_device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """Return cached-frequency RoPE ``(cos, sin)`` tables on ``target_device`` for ``pos``."""
        compute_device = target_device if _use_device_float64(target_device) else torch.device("cpu")
        inv = self._rope_inv_cache.get(compute_device)
        if inv is None:
            head_dim = self.dim // self.heads
            freqs = torch.arange(0, head_dim, 2, device=compute_device, dtype=torch.float64) / head_dim
            inv = 1.0 / (10000.0**freqs)
            self._rope_inv_cache[compute_device] = inv
        return _rope(pos, self.dim // self.heads, target_device, inv=inv)

    def _steady_step_mask(self, t: int, device: torch.device) -> torch.Tensor:
        """Return the cached full-window causal mask ``[t, window - 1 + t]`` on ``device``."""
        key = (t, device)
        cached = self._steady_step_masks.get(key)
        if cached is not None:
            return cached
        keep = self.window - 1
        total_keys = keep + t
        key_idx = torch.arange(total_keys, device=device)
        dist = (total_keys - t + torch.arange(t, device=device))[:, None] - key_idx[None, :]
        mask = (dist >= 0) & (dist < self.window)
        self._steady_step_masks[key] = mask
        return mask

    def _step_mask(self, t: int, seen: int, device: torch.device) -> torch.Tensor:
        """Return the step attention mask for chunk length ``t`` after ``seen`` prior tokens."""
        keep = self.window - 1
        causal = self._steady_step_mask(t, device)
        if seen >= keep:
            return causal
        total_keys = keep + t
        key_idx = torch.arange(total_keys, device=device)
        return causal & (key_idx[None, :] >= keep - seen)

    def _batched_step_mask(self, t: int, seen: Sequence[int], device: torch.device) -> torch.Tensor:
        """Return a per-row step attention mask ``[B, 1, t, window - 1 + t]`` (or shared steady mask)."""
        keep = self.window - 1
        causal = self._steady_step_mask(t, device)
        if min(seen) >= keep:
            return causal
        total_keys = keep + t
        key_idx = torch.arange(total_keys, device=device)
        seen_t = torch.tensor(seen, device=device, dtype=torch.long)
        valid_start = keep - torch.clamp(seen_t, max=keep)
        valid_keys = key_idx[None, :] >= valid_start[:, None]
        return causal[None, None, :, :] & valid_keys[:, None, None, :]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run offline banded causal attention over ``x`` ``[B, T, D]``."""
        seq_len = x.shape[1]
        rope_device = x.device if _use_device_float64(x.device) else torch.device("cpu")
        rope_idx = torch.arange(seq_len, device=rope_device)
        cos, sin = self._rope_tables(rope_idx, x.device)
        idx = rope_idx if rope_device == x.device else torch.arange(seq_len, device=x.device)
        dist = idx[:, None] - idx[None, :]
        mask = (dist >= 0) & (dist < self.window)
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        return x

    def init_state(self) -> CausalTransformerState:
        """Allocate an empty initial streaming state at position 0."""
        return CausalTransformerState(pos=0, cache=[None] * len(self.blocks))

    def step(
        self,
        x: torch.Tensor,
        state: CausalTransformerState,
    ) -> tuple[torch.Tensor, CausalTransformerState]:
        """Advance a single streaming state by chunk ``x`` ``[B, t, D]`` and return ``(out, next_state)``."""
        t = x.shape[1]
        rope_device = x.device if _use_device_float64(x.device) else torch.device("cpu")
        pos = torch.arange(state.pos, state.pos + t, device=rope_device)
        cos, sin = self._rope_tables(pos, x.device)
        mask = self._step_mask(t, state.pos, x.device)
        next_cache: list[tuple[torch.Tensor, torch.Tensor] | None] = []
        for block, layer_cache in zip(self.blocks, state.cache):
            x, updated_cache = block.step(x, cos, sin, mask, layer_cache, self.window)
            next_cache.append(updated_cache)
        return x, CausalTransformerState(pos=state.pos + t, cache=next_cache)

    def step_batched(
        self,
        x: torch.Tensor,
        states: Sequence[CausalTransformerState],
        *,
        batch_per_state: int = 1,
    ) -> tuple[torch.Tensor, list[CausalTransformerState]]:
        """Advance multiple sessions (potentially at different positions) in one forward pass.

        Each returned session state holds cloned per-session KV cache slices so
        individual sessions do not pin the full batched tensor storage in
        memory after sibling sessions disconnect. Raises ``ValueError`` if
        ``states`` is empty or ``x.shape[0] != len(states) * batch_per_state``.
        """
        if not states:
            raise ValueError("states must be non-empty")
        if batch_per_state <= 0:
            raise ValueError(f"batch_per_state must be positive; got {batch_per_state}")
        expected_batch = len(states) * batch_per_state
        if x.shape[0] != expected_batch:
            raise ValueError(
                f"Expected batch size {expected_batch} ({len(states)} states x {batch_per_state}); got {x.shape[0]}"
            )
        if len(states) == 1:
            out, next_state = self.step(x, states[0])
            return out, [next_state]

        t = x.shape[1]
        device = x.device
        rope_device = device if _use_device_float64(device) else torch.device("cpu")
        seen_per_row: list[int] = []
        for state in states:
            seen_per_row.extend([state.pos] * batch_per_state)

        if all(p == seen_per_row[0] for p in seen_per_row):
            pos_1d = torch.arange(seen_per_row[0], seen_per_row[0] + t, device=rope_device)
            cos, sin = self._rope_tables(pos_1d, device)
            mask = self._step_mask(t, seen_per_row[0], device)
        else:
            offsets = torch.arange(t, device=rope_device, dtype=torch.long)[None, :]
            pos_2d = torch.tensor(seen_per_row, device=rope_device, dtype=torch.long)[:, None] + offsets
            cos_2d, sin_2d = self._rope_tables(pos_2d, device)
            cos, sin = cos_2d.unsqueeze(1), sin_2d.unsqueeze(1)
            mask = self._batched_step_mask(t, seen_per_row, device)

        keep = self.window - 1
        head_dim = self.dim // self.heads
        num_layers = len(self.blocks)
        per_state_caches: list[list[tuple[torch.Tensor, torch.Tensor] | None]] = [[None] * num_layers for _ in states]

        for layer_idx, block in enumerate(self.blocks):
            layer_entries = [state.cache[layer_idx] for state in states]
            if all(entry is None for entry in layer_entries):
                merged_cache: tuple[torch.Tensor, torch.Tensor] | None = None
            else:
                ref_k = next(entry[0] for entry in layer_entries if entry is not None)
                ks: list[torch.Tensor] = []
                vs: list[torch.Tensor] = []
                for entry in layer_entries:
                    if entry is None:
                        zeros = torch.zeros(
                            (batch_per_state, self.heads, keep, head_dim),
                            dtype=ref_k.dtype,
                            device=ref_k.device,
                        )
                        ks.append(zeros)
                        vs.append(zeros)
                    else:
                        ks.append(entry[0])
                        vs.append(entry[1])
                merged_cache = (torch.cat(ks, dim=0), torch.cat(vs, dim=0))

            x, (next_k, next_v) = block.step(x, cos, sin, mask, merged_cache, self.window)
            split_k = next_k.split(batch_per_state, dim=0)
            split_v = next_v.split(batch_per_state, dim=0)
            for idx, (sk, sv) in enumerate(zip(split_k, split_v)):
                per_state_caches[idx][layer_idx] = (sk.clone(), sv.clone())

        next_states = [
            CausalTransformerState(pos=state.pos + t, cache=per_state_caches[idx]) for idx, state in enumerate(states)
        ]
        return x, next_states


def _disable_autocast(device_type: str) -> AbstractContextManager[object]:
    """Return a context manager disabling autocast on ``device_type``, or a no-op if unsupported.

    Unlike ``current_omni_platform.create_autocast_context(enabled=False)`` (which
    always returns ``nullcontext()``), this genuinely disables an active outer
    autocast context on supported devices while avoiding ``RuntimeError`` on
    device types that do not support autocast (such as ``meta``).
    """
    try:
        return torch.autocast(device_type=device_type, enabled=False)
    except (RuntimeError, TypeError, ValueError):
        return nullcontext()


class StreamingMel(nn.Module):
    """Causal log-mel front end carrying its Slaney mel filterbank in checkpoint buffers."""

    window: torch.Tensor
    fb: torch.Tensor

    def __init__(self, fb: torch.Tensor | None = None) -> None:
        """Register Hann window and mel filterbank buffers (loaded from checkpoint)."""
        super().__init__()
        self.register_buffer("window", torch.hann_window(MEL_N_FFT))
        self.register_buffer(
            "fb",
            fb.float() if fb is not None else torch.zeros(MEL_N_MELS, MEL_N_FFT // 2 + 1),
        )

    def forward(
        self,
        wav: torch.Tensor,
        tail: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Convert ``wav`` ``[B, T]`` (``T % 160 == 0``) to log-mel ``[B, T // 160, 128]`` and next tail.

        Uses ``torch.autocast(..., enabled=False)`` directly so FFT and log10
        always stay in float32 even inside an outer autocast block (unlike
        ``create_autocast_context(enabled=False)``, which returns a no-op
        ``nullcontext``). Raises ``ValueError`` on invalid ``wav`` or ``tail``
        shapes.
        """
        if wav.ndim != 2:
            raise ValueError(f"Expected 2D wav tensor [B, T]; got shape {tuple(wav.shape)}")
        if wav.shape[1] == 0 or wav.shape[1] % MEL_HOP_SAMPLES != 0:
            raise ValueError(f"wav length must be a positive multiple of {MEL_HOP_SAMPLES}; got {wav.shape[1]}")
        with _disable_autocast(wav.device.type):
            wav_f32 = wav.float()
            if tail is None:
                tail_f32 = wav_f32.new_zeros(wav_f32.shape[0], MEL_TAIL_SAMPLES)
            else:
                if tail.shape != (wav_f32.shape[0], MEL_TAIL_SAMPLES):
                    raise ValueError(
                        f"Expected tail shape {(wav_f32.shape[0], MEL_TAIL_SAMPLES)}; got {tuple(tail.shape)}"
                    )
                tail_f32 = tail.to(device=wav_f32.device, dtype=torch.float32)
            x = torch.cat([tail_f32, wav_f32], dim=1)
            frames = x.unfold(1, MEL_N_FFT, MEL_HOP_SAMPLES)
            power = torch.fft.rfft(frames * self.window.float(), dim=-1).abs() ** 2
            mel = power @ self.fb.float().T
            logmel = (torch.clamp(mel, min=1e-6).log10() + 4.0) / 4.0
        return logmel, x[:, -MEL_TAIL_SAMPLES:]


class DuplexV0AudioEncoder(nn.Module):
    """Causal streaming audio encoder distilled from Step-Audio R1.1's encoder."""

    def __init__(
        self,
        dim: int = 512,
        layers: int = 12,
        heads: int = 8,
        window: int = 250,
        out_dim: int = ENCODER_OUT_DIM,
        fb: torch.Tensor | None = None,
    ) -> None:
        """Initialize the streaming mel front end, patch projection, causal Transformer, and head."""
        super().__init__()
        self.cfg: dict[str, int] = {
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "window": window,
            "out_dim": out_dim,
        }
        self.mel = StreamingMel(fb)
        self.inp = nn.Linear(MEL_PATCH_SIZE * MEL_N_MELS, dim)
        self.tf = CausalTransformer(dim, layers, heads, window)
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, out_dim)

    def _tokens(self, logmel: torch.Tensor) -> torch.Tensor:
        """Fold ``MEL_PATCH_SIZE`` consecutive mel frames into input embeddings ``[B, N // 4, dim]``."""
        batch, num_frames, n_mels = logmel.shape
        if num_frames % MEL_PATCH_SIZE != 0:
            raise ValueError(f"Mel frame count must be a multiple of {MEL_PATCH_SIZE}; got {num_frames}")
        patched = logmel.reshape(batch, num_frames // MEL_PATCH_SIZE, MEL_PATCH_SIZE * n_mels)
        return self.inp(patched.to(self.inp.weight.dtype))

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """Encode offline ``wav`` ``[B, T]`` (``T % 640 == 0``) to ``[B, T // 640, out_dim]``."""
        logmel, _ = self.mel(wav)
        return self.head(self.ln(self.tf(self._tokens(logmel))))

    def init_state(self, batch: int, device: torch.device | str) -> AudioEncoderState:
        """Allocate initial streaming tail and Transformer state for ``batch`` audio channels."""
        return AudioEncoderState(
            tail=torch.zeros(batch, MEL_TAIL_SAMPLES, device=device, dtype=torch.float32),
            tf=self.tf.init_state(),
        )

    def step(
        self,
        wav: torch.Tensor,
        state: AudioEncoderState,
    ) -> tuple[torch.Tensor, AudioEncoderState]:
        """Encode streaming chunk ``wav`` ``[B, t]`` (``t % 640 == 0``) and return updated state."""
        logmel, next_tail = self.mel(wav, state.tail)
        x, next_tf = self.tf.step(self._tokens(logmel), state.tf)
        return self.head(self.ln(x)), AudioEncoderState(tail=next_tail, tf=next_tf)

    def step_batched(
        self,
        wav: torch.Tensor,
        states: Sequence[AudioEncoderState],
        *,
        batch_per_state: int = 2,
    ) -> tuple[torch.Tensor, list[AudioEncoderState]]:
        """Encode a batch of independent sessions in one forward pass with cloned per-session tails."""
        if not states:
            raise ValueError("states must be non-empty")
        if len(states) == 1:
            out, next_state = self.step(wav, states[0])
            return out, [next_state]
        merged_tail = torch.cat([state.tail for state in states], dim=0)
        logmel, next_tail = self.mel(wav, merged_tail)
        x, next_tfs = self.tf.step_batched(
            self._tokens(logmel),
            [state.tf for state in states],
            batch_per_state=batch_per_state,
        )
        split_tails = next_tail.split(batch_per_state, dim=0)
        next_states = [
            AudioEncoderState(tail=tail.clone(), tf=tf_state) for tail, tf_state in zip(split_tails, next_tfs)
        ]
        return self.head(self.ln(x)), next_states


class DuplexV0TurnController(nn.Module):
    """Causal streaming turn controller reading caller and assistant audio features."""

    def __init__(
        self,
        feat_dim: int = ENCODER_OUT_DIM,
        dim: int = 768,
        layers: int = 12,
        heads: int = 12,
        window: int = 375,
    ) -> None:
        """Initialize caller/self projections, causal Transformer, and 4-class action head."""
        super().__init__()
        self.cfg: dict[str, int] = {
            "feat_dim": feat_dim,
            "dim": dim,
            "layers": layers,
            "heads": heads,
            "window": window,
        }
        self.in_caller = nn.Linear(TOKENS_PER_FRAME * feat_dim, dim)
        self.in_self = nn.Linear(TOKENS_PER_FRAME * feat_dim, dim)
        self.tf = CausalTransformer(dim, layers, heads, window)
        self.ln = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(TURN_LABELS))

    def _embed(self, caller: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Fold 25 Hz ``[B, 2T, feat_dim]`` caller/self features to 12.5 Hz ``[B, T, dim]``."""
        if caller.ndim != 3 or own.ndim != 3:
            raise ValueError(
                f"Expected 3D caller/own feature tensors [B, 2T, F]; got {tuple(caller.shape)} and {tuple(own.shape)}"
            )
        if caller.shape != own.shape:
            raise ValueError(
                f"caller and own feature shapes must match; got {tuple(caller.shape)} vs {tuple(own.shape)}"
            )
        batch, num_tokens, feat_dim = caller.shape
        if num_tokens == 0 or num_tokens % TOKENS_PER_FRAME != 0:
            raise ValueError(f"Feature token count must be a positive multiple of {TOKENS_PER_FRAME}; got {num_tokens}")
        folded_shape = (batch, num_tokens // TOKENS_PER_FRAME, TOKENS_PER_FRAME * feat_dim)
        dtype = self.in_caller.weight.dtype
        caller_folded = caller.reshape(folded_shape).to(dtype)
        own_folded = own.reshape(folded_shape).to(dtype)
        return self.in_caller(caller_folded) + self.in_self(own_folded)

    def forward(self, caller: torch.Tensor, own: torch.Tensor) -> torch.Tensor:
        """Predict offline 4-class turn logits ``[B, T, 4]`` from 25 Hz caller/own features ``[B, 2T, F]``."""
        return self.head(self.ln(self.tf(self._embed(caller, own))))

    def init_state(self) -> CausalTransformerState:
        """Allocate an empty initial streaming state for one session."""
        return self.tf.init_state()

    def step(
        self,
        caller: torch.Tensor,
        own: torch.Tensor,
        state: CausalTransformerState,
    ) -> tuple[torch.Tensor, CausalTransformerState]:
        """Advance one session by 25 Hz caller/own feature chunk ``[B, 2t, F]`` and return logits and next state."""
        x, next_state = self.tf.step(self._embed(caller, own), state)
        return self.head(self.ln(x)), next_state

    def step_batched(
        self,
        caller: torch.Tensor,
        own: torch.Tensor,
        states: Sequence[CausalTransformerState],
    ) -> tuple[torch.Tensor, list[CausalTransformerState]]:
        """Advance multiple sessions jointly from batched 25 Hz features ``[N, 2t, F]``."""
        x, next_states = self.tf.step_batched(self._embed(caller, own), states, batch_per_state=1)
        return self.head(self.ln(x)), next_states
