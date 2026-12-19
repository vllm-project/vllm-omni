# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend graph execution for the shared codec chunk decoder."""

from collections.abc import Iterable

import torch
from vllm.logger import init_logger

from vllm_omni.model_executor.models.qwen3_tts.cuda_graph_decoder_wrapper import CUDAGraphDecoderWrapper
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

logger = init_logger(__name__)

MAX_CODE2WAV_GRAPHS = 32
_REPLAY_COST_FRAMES = 70
# Long non-streaming windows share the device with the Talker's KV cache.
# Bound both startup capture and live decoding, including eager fallbacks.
MAX_CODE2WAV_NON_STREAMING_BATCH_SIZE = 8


def prepare_code2wav_graph_runtime() -> None:
    """Select ACLNN convolution kernels in the Code2Wav stage process."""
    torch.npu.config.allow_internal_format = False
    torch.npu.set_compile_mode(jit_compile=False)


def plan_code2wav_graph_shapes(
    *,
    steady_window: int,
    start_windows: Iterable[int] = (),
    batch_sizes: Iterable[int] = (),
    max_batch_size: int = 0,
    max_graphs: int = MAX_CODE2WAV_GRAPHS,
) -> list[tuple[int, int]]:
    """Return the ``(batch, frames)`` signatures to capture before serving.

    Start windows (initial chunk or ramp) are captured for one row. The
    steady window, which a mixed streaming batch decodes at, gets every row
    count from 1 up to the remaining budget, or the configured batch sizes.
    """
    shapes = [(1, int(w)) for w in dict.fromkeys(start_windows) if 0 < int(w) != steady_window]
    rows = sorted({1, *(int(b) for b in batch_sizes if int(b) > 0)}) if batch_sizes else range(1, max_graphs + 1)
    shapes += [(b, steady_window) for b in rows if max_batch_size <= 0 or b <= max_batch_size]
    return shapes[: max(0, max_graphs)]


class NPUGraphDecoderWrapper(CUDAGraphDecoderWrapper):
    """Capture planned shapes with optional causal right padding.

    Outer generation execution stays eager. ``warmup`` captures every planned
    inner decoder signature before serving and then freezes the runner, so
    other shapes run eagerly and no capture happens on a live request.
    """

    def __init__(self, decoder: torch.nn.Module, num_quantizers: int) -> None:
        super().__init__(decoder=decoder, num_quantizers=num_quantizers)
        self.runner = NPUExactGraphRunner(
            max_graphs=MAX_CODE2WAV_GRAPHS,
            component_name="Code2Wav",
            disable_config_hint="set enforce_eager: true for the Code2Wav stage",
        )

        self._targets: list[tuple[int, int]] = []

    def plan_padded_shapes(self, shapes: list[tuple[int, int]], targets: list[list[int]]) -> list[tuple[int, int]]:
        """Validate an explicit bounded plan, preferring the fewest padded frames."""
        if not isinstance(targets, list) or not 1 <= len(targets) <= MAX_CODE2WAV_GRAPHS:
            raise ValueError("codec_npu_replay_shapes must specify 1 to 32 shapes")
        if not shapes:
            raise ValueError("A replay plan requires streaming decoder windows")
        limits = max(b for b, _ in shapes), max(t for _, t in shapes)
        pairs = set()
        for pair in targets:
            if (
                not isinstance(pair, list)
                or len(pair) != 2
                or any(type(v) is not int or not 1 <= v <= limit for v, limit in zip(pair, limits))
            ):
                raise ValueError(f"Expected positive [batch, frames] bounded by {limits}, got {pair}")
            if tuple(pair) in pairs:
                raise ValueError(f"Duplicate codec replay shape {pair}")
            pairs.add((pair[0], pair[1]))
        self._targets = sorted(pairs, key=lambda pair: (pair[0] * pair[1], pair[1]))
        return list(self._targets)

    def plan_streaming_groups(self, lengths: list[int], width: int) -> list[tuple[list[int], int]]:
        """Group rows by window length to minimize padded frames plus replay overhead."""
        count = len(lengths)
        direct = [(list(range(count)), width)]
        if not self._targets or count < 2 or min(lengths) < 1 or max(lengths) != width:
            return direct

        order = sorted(range(count), key=lengths.__getitem__)
        best = [(0, 0, 0)]
        for end in range(1, count + 1):
            longest = lengths[order[end - 1]]
            choices = []
            for rows, frames in self._targets:
                if frames >= longest:
                    start = max(0, end - rows)
                    cost, calls, _ = best[start]
                    choices.append((cost + rows * frames + _REPLAY_COST_FRAMES, calls + 1, start))
            if not choices:
                return direct
            best.append(min(choices))

        if best[count][1] == 1:
            return direct
        groups = []
        end = count
        while end:
            start = best[end][2]
            groups.append((order[start:end], lengths[order[end - 1]]))
            end = start
        return list(reversed(groups))

    def warmup(  # type: ignore[override]
        self,
        device: torch.device,
        shapes: Iterable[tuple[int, int]],
        dtype: torch.dtype = torch.long,
    ) -> None:
        with torch.inference_mode():
            for batch_size, frames in shapes:
                codes = torch.zeros(batch_size, self.num_quantizers, frames, dtype=dtype, device=device)
                self._decode(codes)
        self.runner.freeze()
        self._warmed_up = True

    def _get_padded_size(self, actual_size: int) -> int:
        return actual_size

    def _forward(self, codes: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (self.decoder(codes, graph_safe_mask=True),)

    def _decode(self, codes: torch.Tensor, *, clone_graph_output: bool = True) -> torch.Tensor:
        # The shared runner always returns owned outputs, including when the
        # caller immediately slices them. Never expose replay-owned storage.
        if self._targets and self._warmed_up:
            batch, quantizers, length = codes.shape
            target = next(((n, t) for n, t in self._targets if n >= batch and t >= length), None)
            if target is not None and target != (batch, length):
                rows, frames = target
                padded = codes.new_zeros((rows, quantizers, frames))
                padded[:batch, :, :length].copy_(codes)
                output = self.runner.run("decode", (padded,), (), self._forward)[0]
                logger.info_once("Code2Wav NPU padded replay active")
                return self._trim_replay_output(output[:batch], length, frames)
        return self.runner.run("decode", (codes,), (), self._forward)[0]
