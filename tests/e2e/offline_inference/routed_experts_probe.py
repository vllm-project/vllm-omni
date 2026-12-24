# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Observe the Qwen3-Omni Thinker's logical routes across eager and CUDA graph forwards."""

from contextlib import ExitStack
from functools import partial
from typing import TYPE_CHECKING, NamedTuple, TypedDict
from unittest.mock import patch

import numpy as np
import regex as re
import torch
from vllm.config import CUDAGraphMode
from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size

if TYPE_CHECKING:
    from vllm_omni.worker_v2.omni_ar_model_runner import OmniARModelRunner

LAYERS, TOP_K, EXPERTS = 48, 8, 128
Step = list[tuple[str, list[int], list[int], bytes]]


class RankTrace(TypedDict):
    rank: int
    world_size: int
    steps: list[Step]
    full_replay_sizes: list[int | None]
    is_prefill: list[bool]


class _Forward(NamedTuple):
    request_ids: list[str]
    bounds: list[int]
    positions: torch.Tensor
    inputs: torch.Tensor
    routes: torch.Tensor
    replay_size: int | None
    has_prefill: bool

    def to_step(self) -> Step:
        raw = self.routes.cpu().numpy()
        assert raw.min() >= 0 and raw.max() < EXPERTS, "missing or invalid logical expert ID"
        raw = raw.astype(np.uint8)
        positions = self.positions.cpu().tolist()
        inputs = self.inputs.cpu().tolist()
        return [
            (key, positions[begin:end], inputs[begin:end], raw[begin:end].tobytes())
            for key, begin, end in zip(self.request_ids, self.bounds[:-1], self.bounds[1:], strict=True)
        ]


def _bind_router_reference(runner: "OmniARModelRunner", hooks: ExitStack) -> torch.Tensor:
    # With EP and sequence parallelism off, each TP rank sees the full logical gate.
    assert not runner.parallel_config.enable_expert_parallel and not runner.parallel_config.use_sequence_parallel_moe
    shadow = torch.empty((runner.max_num_tokens, LAYERS, TOP_K), device=runner.device, dtype=torch.int64)

    def capture(layer, original, ids):
        assert ids.ndim == 2 and ids.shape[0] <= len(shadow) and ids.shape[1] == TOP_K
        assert ids.dtype in (torch.int16, torch.int32, torch.int64, torch.uint8)
        # Kernels can immediately reuse their input. Both eager execution and
        # FULL graph capture write to the same independent, rank-local buffer.
        shadow[: ids.shape[0], layer].copy_(ids)
        original(ids)

    found = set()
    for name, module in runner.model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)\.mlp\.experts$", name)
        if match:
            layer = int(match[1])
            assert 0 <= layer < LAYERS and layer not in found
            found.add(layer)
            sink = getattr(module.routed_experts, "routing_sink", None)
            [owner] = [x for x in (sink, module.router) if x is not None and callable(getattr(x, "capture_fn", None))]
            hooks.enter_context(patch.object(owner, "capture_fn", partial(capture, layer, owner.capture_fn)))
    assert len(found) == LAYERS, "missing Thinker router"
    return shadow


class RoutedExpertsProbe:
    model_runner: "OmniARModelRunner"

    def init_worker_extension(self) -> None:
        runner = self.model_runner
        initialize = runner.initialize_kv_cache
        self._router_hooks = ExitStack()

        def initialize_and_bind(kv_cache_config, *args, **kwargs):
            result = initialize(kv_cache_config, *args, **kwargs)
            if not kwargs.get("is_profiling", args[0] if args else False):
                # The real connector has installed its router callbacks, and
                # the worker has yet to capture the decode graphs.
                self._router_hooks.close()
                assert runner.aux_output_connector is not None
                with ExitStack() as hooks:
                    self._shadow = _bind_router_reference(runner, hooks)
                    self._router_hooks = hooks.pop_all()
            return result

        self._router_hooks.enter_context(patch.object(runner, "initialize_kv_cache", initialize_and_bind))

    def start_routed_experts_trace(self, request_ids: list[str]) -> int:
        assert not hasattr(self, "_trace_hooks")
        assert 1 <= len(set(request_ids)) == len(request_ids) <= 4
        assert all(isinstance(key, str) and 1 <= len(key) <= 64 for key in request_ids)
        rank = get_tensor_model_parallel_rank()
        runner = self.model_runner
        execute = runner.execute_model
        forwards: list[_Forward] = []
        replays: list[int] = []
        observed = 0

        def external_id(internal: str) -> str:
            if internal in request_ids:
                return internal
            key, _, suffix = internal.rpartition("-")
            assert key in request_ids and re.fullmatch(r"[0-9a-f]{8}", suffix), "unexpected worker request"
            return key

        @torch.inference_mode()
        def observe(scheduled, *args, **kwargs):
            nonlocal observed
            n = scheduled.total_num_scheduled_tokens
            if not n:
                return execute(scheduled, *args, **kwargs)
            assert 0 < n <= len(self._shadow) and observed + n <= 512
            self._shadow[:n].fill_(-1)
            replays.clear()
            result = execute(scheduled, *args, **kwargs)
            assert runner.execute_model_state is not None
            batch = runner.execute_model_state.input_batch
            assert batch.num_draft_tokens == 0 and batch.num_tokens == n
            keys = [external_id(rid) for rid in batch.req_ids]
            bounds = batch.query_start_loc_np[: batch.num_reqs + 1].tolist()
            assert len(set(keys)) == len(keys) == batch.num_reqs
            assert bounds[0] == 0 and bounds[-1] == n and all(a < b for a, b in zip(bounds, bounds[1:]))
            assert not replays or (replays == [batch.num_tokens_after_padding] and n == len(keys))
            # Clone on the forward stream while all buffers still refer to
            # this step. D2H waits until the end so async scheduling can overlap.
            forwards.append(
                _Forward(
                    keys,
                    bounds,
                    batch.positions[:n].clone(),
                    batch.input_ids[:n].clone(),
                    self._shadow[:n].clone(),
                    replays[0] if replays else None,
                    bool(batch.has_prefill),
                )
            )
            observed += n
            return result

        with ExitStack() as hooks:
            if runner.cudagraph_manager is not None:
                for desc, graph in runner.cudagraph_manager.graphs.items():
                    if desc.cg_mode == CUDAGraphMode.FULL and desc.uniform_token_count == 1:
                        handle = graph.register_replay_end_hook(lambda _, size=desc.num_tokens: replays.append(size))
                        hooks.callback(handle.remove)
            hooks.enter_context(patch.object(runner, "execute_model", observe))
            self._trace_hooks = hooks.pop_all()
        self._forwards = forwards
        return rank

    def finish_routed_experts_trace(self) -> RankTrace:
        self._trace_hooks.close()
        forwards = self._forwards
        del self._trace_hooks, self._forwards
        return {
            "rank": get_tensor_model_parallel_rank(),
            "world_size": get_tensor_model_parallel_world_size(),
            "steps": [forward.to_step() for forward in forwards],
            "full_replay_sizes": [forward.replay_size for forward in forwards],
            "is_prefill": [forward.has_prefill for forward in forwards],
        }

    def destroy_worker_extension(self) -> None:
        if hasattr(self, "_trace_hooks"):
            self._trace_hooks.close()
            del self._trace_hooks, self._forwards
        if hasattr(self, "_router_hooks"):
            self._router_hooks.close()


def assert_rank_routes(
    workers: list[RankTrace],
    tp: int,
    key: str,
    prompt: list[int],
    generated: list[int],
    routes: np.ndarray,
    *,
    start: int = 0,
    cached: int = 0,
    cold_routes: np.ndarray | None = None,
    recomputed: bool = False,
) -> None:
    """Compare the public completion to each replicated gate, indexed by request and token position."""
    assert len(workers) == tp and {w["rank"] for w in workers} == set(range(tp))
    assert all(w["world_size"] == tp for w in workers)
    assert prompt and generated and 0 <= cached < len(prompt) and 0 <= start <= len(prompt)
    tokens = [*prompt, *generated[:-1]]
    assert isinstance(routes, np.ndarray) and routes.dtype == np.uint8
    assert routes.shape == (len(tokens) - start, LAYERS, TOP_K)
    for worker in workers:
        rows = {}
        overlaps = 0
        for step in worker["steps"]:
            for request_id, positions, inputs, packed in step:
                if request_id != key:
                    continue
                values = np.frombuffer(packed, dtype=np.uint8).reshape(len(positions), LAYERS, TOP_K)
                for pos, token, row in zip(positions, inputs, values, strict=True):
                    assert 0 <= pos < len(tokens) and token == tokens[pos]
                    if pos in rows:
                        overlaps += 1
                    else:
                        rows[pos] = row
        assert bool(overlaps) == recomputed
        assert set(rows) == set(range(cached, len(tokens)))
        if cached:
            assert cold_routes is not None
            rows.update(enumerate(cold_routes[:cached]))
        expected = np.stack([rows[pos] for pos in range(len(tokens))])
        np.testing.assert_array_equal(routes, expected[start:], strict=True, err_msg=f"TP rank {worker['rank']}")
