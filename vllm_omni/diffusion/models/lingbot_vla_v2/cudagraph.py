# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CUDA Graph runner for LingBot-VLA 2.0 flow-matching action denoising loop."""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from vllm.logger import init_logger

from vllm_omni.platforms.interface import pause_gc_during_capture

if TYPE_CHECKING:
    from .modeling_lingbot_vla_v2 import LingBotVLAV2ForActionPrediction

logger = init_logger(__name__)
PrefixKV = dict[int, dict[str, torch.Tensor]]


@dataclass
class _GraphEntry:
    graph: torch.cuda.CUDAGraph
    num_steps: int
    static_state: torch.Tensor
    static_noise: torch.Tensor
    static_masks: torch.Tensor
    static_positions: torch.Tensor
    static_kv: PrefixKV
    static_dt: torch.Tensor
    static_time_init: torch.Tensor
    static_out: torch.Tensor


class LingBotActionLoopCUDAGraph:
    """Bounded LRU cache of captured multi-step Euler action denoising graphs (batch=1)."""

    def __init__(
        self, model: LingBotVLAV2ForActionPrediction, device: torch.device | str = "cuda", *, max_graphs: int = 8
    ) -> None:
        if max_graphs < 1:
            raise ValueError("max_graphs must be at least 1")
        self.model = model
        self.device = torch.device(device)
        self.max_graphs = int(max_graphs)
        self.enabled = self.device.type == "cuda"
        self._cache: OrderedDict[tuple, _GraphEntry] = OrderedDict()
        self._pool_handle: tuple[int, int] | None = None
        self._capture_stream: torch.cuda.Stream | None = None

    @staticmethod
    def _make_key(
        num_steps: int,
        state: torch.Tensor,
        masks: torch.Tensor,
        positions: torch.Tensor,
        kv: PrefixKV,
        noise: torch.Tensor,
    ) -> tuple:
        kv_sig = tuple(
            (i, tuple(kv[i]["key_states"].shape), tuple(kv[i]["value_states"].shape), str(kv[i]["key_states"].dtype))
            for i in sorted(kv)
        )
        tensors = tuple((tuple(t.shape), str(t.dtype), t.device) for t in (state, masks, positions, noise))
        return (int(num_steps), tensors, kv_sig)

    def _run_eager_loop(
        self,
        num_steps: int,
        state: torch.Tensor,
        masks: torch.Tensor,
        kv: PrefixKV,
        positions: torch.Tensor,
        noise: torch.Tensor,
        dt: torch.Tensor,
        time_init: torch.Tensor,
    ) -> torch.Tensor:
        x_t, time = noise.clone(), time_init.clone()
        cache: dict[str, object] = {}
        for _ in range(num_steps):
            velocity = self.model.predict_velocity(
                state=state,
                prefix_pad_masks=masks,
                past_key_values=kv,
                x_t=x_t,
                timestep=time.expand(state.shape[0]),
                prefix_position_ids=positions,
                _denoise_cache=cache,
            )
            x_t = x_t + dt * velocity
            time = time + dt
        return x_t

    @torch.no_grad()
    def capture(
        self,
        *,
        num_steps: int,
        state: torch.Tensor,
        masks: torch.Tensor,
        kv: PrefixKV,
        positions: torch.Tensor,
        noise: torch.Tensor,
        num_warmup: int = 3,
    ) -> _GraphEntry:
        """Warm up and capture the multi-step denoising loop into the bounded cache."""
        key = self._make_key(num_steps, state, masks, positions, kv, noise)
        with torch.inference_mode(False), torch.no_grad():
            s_state = state.detach().clone(memory_format=torch.contiguous_format)
            s_noise = noise.detach().clone(memory_format=torch.contiguous_format)
            s_masks = masks.detach().clone(memory_format=torch.contiguous_format)
            s_pos = positions.detach().clone(memory_format=torch.contiguous_format)
            s_kv: PrefixKV = {
                i: {k: v.detach().clone(memory_format=torch.contiguous_format) for k, v in d.items()}
                for i, d in kv.items()
            }
            dt = torch.full((), -1.0 / num_steps, device=s_state.device, dtype=s_state.dtype)
            t0 = torch.full((), 1.0, device=s_state.device, dtype=s_state.dtype)
            self._pool_handle = self._pool_handle or torch.cuda.graph_pool_handle()
            self._capture_stream = self._capture_stream or torch.cuda.Stream(device=self.device)
            caller_stream = torch.cuda.current_stream(self.device)
            self._capture_stream.wait_stream(caller_stream)
            try:
                with torch.cuda.stream(self._capture_stream):
                    for _ in range(num_warmup):
                        self._run_eager_loop(num_steps, s_state, s_masks, s_kv, s_pos, s_noise, dt, t0)
            finally:
                caller_stream.wait_stream(self._capture_stream)

            graph = torch.cuda.CUDAGraph()
            torch._C._cuda_clearCublasWorkspaces()
            try:
                with (
                    torch.cuda.stream(caller_stream),
                    pause_gc_during_capture(),
                    torch.cuda.graph(graph, pool=self._pool_handle, stream=self._capture_stream),
                ):
                    s_out = self._run_eager_loop(num_steps, s_state, s_masks, s_kv, s_pos, s_noise, dt, t0)
            finally:
                torch._C._cuda_clearCublasWorkspaces()

        entry = _GraphEntry(graph, num_steps, s_state, s_noise, s_masks, s_pos, s_kv, dt, t0, s_out)
        while len(self._cache) >= self.max_graphs:
            self._cache.popitem(last=False)
        self._cache[key] = entry
        logger.info(
            "Captured LingBot-VLA action CUDA graph: steps=%d prefix=%d cached=%d",
            num_steps,
            masks.shape[1],
            len(self._cache),
        )
        return entry

    @torch.no_grad()
    def replay(
        self,
        *,
        num_steps: int,
        state: torch.Tensor,
        masks: torch.Tensor,
        kv: PrefixKV,
        positions: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor | None:
        """Replay a matching cached graph, or return ``None`` on a cache miss."""
        key = self._make_key(num_steps, state, masks, positions, kv, noise)
        entry = self._cache.get(key)
        if entry is None:
            return None
        self._cache.move_to_end(key)
        entry.static_state.copy_(state)
        entry.static_noise.copy_(noise)
        entry.static_masks.copy_(masks)
        entry.static_positions.copy_(positions)
        for i, d in kv.items():
            entry.static_kv[i]["key_states"].copy_(d["key_states"])
            entry.static_kv[i]["value_states"].copy_(d["value_states"])
        entry.graph.replay()
        return entry.static_out.clone()

    @torch.no_grad()
    def run(
        self,
        *,
        num_steps: int,
        state: torch.Tensor,
        masks: torch.Tensor,
        kv: PrefixKV,
        positions: torch.Tensor,
        noise: torch.Tensor,
    ) -> torch.Tensor | None:
        """Run via captured CUDA graph (capturing on miss), or return ``None`` for eager fallback."""
        if (
            not self.enabled
            or state.device != self.device
            or state.device.type != "cuda"
            or state.shape[0] != 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        replayed = self.replay(num_steps=num_steps, state=state, masks=masks, kv=kv, positions=positions, noise=noise)
        if replayed is not None:
            return replayed
        try:
            entry = self.capture(num_steps=num_steps, state=state, masks=masks, kv=kv, positions=positions, noise=noise)
        except Exception as exc:  # noqa: BLE001 - fall back cleanly to eager on capture error
            logger.warning(
                "LingBot-VLA action CUDA graph capture failed (steps=%d): %s; falling back to eager.",
                num_steps,
                exc,
            )
            return None
        entry.graph.replay()
        return entry.static_out.clone()

    def clear(self) -> int:
        count = len(self._cache)
        self._cache.clear()
        self._pool_handle = None
        self._capture_stream = None
        return count


__all__ = ["LingBotActionLoopCUDAGraph"]
