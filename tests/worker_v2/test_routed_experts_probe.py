# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the same-forward oracle used by the CUDA routed-experts regression."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from vllm.config.compilation import CUDAGraphMode
from vllm.v1.serial_utils import MsgpackDecoder, MsgpackEncoder
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor

from tests.e2e.offline_inference import routed_experts_probe as probe
from tests.e2e.offline_inference.routed_experts_probe import (
    EXPERTS,
    LAYERS,
    TOP_K,
    RoutedExpertsProbe,
    assert_rank_routes,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def trace():
    # Different values in every axis make a row, layer or top-k swap observable.
    routes = (np.arange(4 * 48 * 8).reshape(4, 48, 8) % 127).astype(np.uint8)
    steps = [
        [("r3-peer", [0], [99], routes[1:2].tobytes()), ("r3-test", [0, 1, 2], [5, 7, 9], routes[:3].tobytes())],
        [("r3-test", [3], [11], routes[3:].tobytes())],
    ]
    # Collective RPC uses msgpack and the comparison uses explicit rank identities.
    workers = [
        {"rank": rank, "world_size": 2, "steps": steps, "full_replay_sizes": [None, None], "is_prefill": [True, False]}
        for rank in (1, 0)
    ]
    return MsgpackDecoder().decode(MsgpackEncoder().encode(workers)), routes


def check(workers, routes, *, cached=0, cached_routes=None):
    assert_rank_routes(
        workers, 2, "r3-test", [5, 7, 9], [11, 13], routes, start=1, cached=cached, cold_routes=cached_routes
    )


def test_each_tensor_parallel_rank_preserves_the_full_ordered_routes(trace):
    workers, routes = trace
    check(workers, routes[1:])
    for worker in workers:
        worker["steps"][0][1] = ["r3-test", [2], [9], routes[2:3].tobytes()]
    check(workers, routes[1:], cached=2, cached_routes=routes)


@pytest.mark.parametrize(
    "corruption", ["absent-rank", "duplicate-rank", "world-size", "token", "layer", "top-k", "row"]
)
def test_wrong_rank_or_same_shape_alignment_fails(trace, corruption):
    workers, routes = trace
    if corruption == "absent-rank":
        workers.pop()
    elif corruption == "duplicate-rank":
        workers[0]["rank"] = workers[1]["rank"]
    elif corruption == "world-size":
        workers[0]["world_size"] = 1
    else:
        row = workers[0]["steps"][-1][0]
        if corruption == "token":
            row[2] = [13]  # last sampled token was never consumed
        elif corruption == "layer":
            row[3] = routes[3:, ::-1].tobytes()
        elif corruption == "top-k":
            row[3] = routes[3:, :, ::-1].tobytes()
        else:
            row[1] = [2]
    with pytest.raises(AssertionError):
        check(workers, routes[1:])


def _logical_ids(tokens):
    return (
        torch.tensor(tokens)[:, None, None] * 7 + torch.arange(LAYERS)[None, :, None] + torch.arange(TOP_K)
    ) % EXPERTS


class _Graph:
    def __init__(self, owners=()):
        self.callbacks = [owner.capture_fn for owner in owners]
        self.hooks = []

    def register_replay_end_hook(self, callback):
        self.hooks.append(callback)
        return SimpleNamespace(remove=lambda: self.hooks.remove(callback))

    def replay(self, raw):
        for layer, callback in enumerate(self.callbacks):
            callback(raw[:, layer])
        for hook in self.hooks:
            hook(self)


class _Runner:
    device = torch.device("cpu")
    max_num_tokens = 8
    parallel_config = SimpleNamespace(enable_expert_parallel=False, use_sequence_parallel_moe=False)

    def __init__(self):
        self.forwarded: list[torch.Tensor] = []
        self.owners = [SimpleNamespace(capture_fn=self.forwarded.append) for _ in range(LAYERS)]
        modules = []
        for layer, owner in enumerate(self.owners):
            # Pinned vLLM uses one of the modular router and monolithic sink callbacks.
            module = SimpleNamespace(
                router=owner if layer % 2 else None,
                routed_experts=SimpleNamespace(routing_sink=None if layer % 2 else owner),
            )
            modules.append((f"thinker.model.layers.{layer}.mlp.experts", module))
        self.model = SimpleNamespace(named_modules=lambda: reversed(modules))
        self.aux_output_connector = object()
        self.cudagraph_manager = SimpleNamespace(graphs={})
        self.unrelated_graph = _Graph()

    def initialize_kv_cache(self, kv_cache_config, is_profiling=False):
        return kv_cache_config

    def capture_decode(self):
        desc = BatchExecutionDescriptor(CUDAGraphMode.FULL, num_tokens=4, num_reqs=4, uniform_token_count=1)
        # Record the operations that were bound at startup, independent of later trace sessions.
        self.cudagraph_manager.graphs[desc] = _Graph(self.owners)

    def execute_model(self, scheduled):
        if scheduled.total_num_scheduled_tokens:
            self.unrelated_graph.replay(scheduled.raw)
            if scheduled.replay:
                [graph] = self.cudagraph_manager.graphs.values()
                graph.replay(scheduled.raw)
            else:
                for layer, owner in enumerate(self.owners):
                    if layer != scheduled.omit:
                        owner.capture_fn(scheduled.raw[:, layer])
            self.execute_model_state = SimpleNamespace(input_batch=scheduled.batch)
        return "worker output"

    def step(self, keys, offsets, positions, tokens, *, has_prefill=False, replay=False, omit=None, wrong_id=None):
        width = 4  # Last slots contain invalid IDs and must be excluded from the trace.
        n = len(tokens)
        pad = width - n
        batch = SimpleNamespace(
            req_ids=[key + "-abcd1234" for key in keys],
            num_reqs=len(keys),
            num_tokens=n,
            num_tokens_after_padding=width,
            num_draft_tokens=0,
            has_prefill=has_prefill,
            query_start_loc_np=np.asarray(offsets),
            positions=torch.tensor([*positions, *[-5] * pad]),
            input_ids=torch.tensor([*tokens, *[-5] * pad]),
        )
        raw = torch.cat([_logical_ids(tokens), torch.full((pad, LAYERS, TOP_K), -7)])
        if wrong_id is not None:
            raw[0, 3, 0] = wrong_id
        scheduled = SimpleNamespace(total_num_scheduled_tokens=n, batch=batch, raw=raw, replay=replay, omit=omit)
        assert self.execute_model(scheduled) == "worker output"
        raw.zero_()
        batch.positions.zero_()
        batch.input_ids.zero_()


@pytest.fixture
def make_worker(monkeypatch):
    def make(rank):
        monkeypatch.setattr(probe, "get_tensor_model_parallel_rank", lambda: rank)
        monkeypatch.setattr(probe, "get_tensor_model_parallel_world_size", lambda: 2)
        worker = RoutedExpertsProbe()
        runner = _Runner()
        worker.model_runner = runner
        worker.init_worker_extension()
        assert runner.initialize_kv_cache("profile", is_profiling=True) == "profile"
        assert all(owner.capture_fn == runner.forwarded.append for owner in runner.owners)
        assert runner.initialize_kv_cache("real") == "real"
        runner.capture_decode()
        return worker, runner

    return make


def test_probe_observes_only_owned_replays_and_unpadded_rows_on_each_rank(make_worker):
    workers = []
    for rank in (1, 0):
        worker, runner = make_worker(rank)
        keys = ["r3-first", "r3-second"]
        # These sessions share the same recorded graph.
        for _ in range(2):
            assert worker.start_routed_experts_trace([*keys, "r3-cached"]) == rank
            runner.step(keys, [0, 2, 3], [0, 1, 0], [5, 7, 21], has_prefill=True)
            # A cache hit leaves one prefill token at position 2, eligible for a uniform decode graph.
            runner.step(["r3-cached"], [0, 1], [2], [33], has_prefill=True, replay=True)
            runner.step(keys[::-1], [0, 1, 2], [1, 2], [23, 9], replay=True)
            # Surface a decode fallback even though an earlier decode replayed the same available graph.
            runner.step(keys[:1], [0, 1], [3], [11])
            assert runner.execute_model(SimpleNamespace(total_num_scheduled_tokens=0)) == "worker output"
            observed = worker.finish_routed_experts_trace()
            assert observed["is_prefill"] == [True, True, False, False]
            assert observed["full_replay_sizes"] == [None, 4, 4, None]
            assert [row[0] for row in observed["steps"][2]] == keys[::-1]
            assert "execute_model" not in vars(runner)
            assert all(not graph.hooks for graph in runner.cudagraph_manager.graphs.values())
        assert len(runner.forwarded) == 8 * LAYERS
        worker.destroy_worker_extension()
        assert all(owner.capture_fn == runner.forwarded.append for owner in runner.owners)
        workers.append(observed)
    workers = MsgpackDecoder().decode(MsgpackEncoder().encode(workers))
    for key, prompt, generated in (("r3-first", [5, 7], [9, 11, 13]), ("r3-second", [21], [23, 25])):
        expected = _logical_ids([*prompt, *generated[:-1]]).numpy().astype(np.uint8)
        assert_rank_routes(workers, 2, key, prompt, generated, expected)
    cached = _logical_ids([31, 32, 33]).numpy().astype(np.uint8)
    assert_rank_routes(workers, 2, "r3-cached", [31, 32, 33], [35], cached, cached=2, cold_routes=cached)


@pytest.mark.parametrize("override", [{"omit": 3}, {"wrong_id": 2**32 + 5}], ids=["missing-write", "out-of-range"])
def test_probe_rejects_stale_or_out_of_range_routes_and_releases_hooks(make_worker, override):
    worker, runner = make_worker(0)
    keys = ["r3-first"]
    worker.start_routed_experts_trace(keys)
    runner.step(keys, [0, 1], [0], [5])
    runner.step(keys, [0, 1], [1], [5], **override)
    with pytest.raises(AssertionError, match="logical expert ID"):
        worker.finish_routed_experts_trace()
    assert "execute_model" not in vars(runner)
    assert all(not graph.hooks for graph in runner.cudagraph_manager.graphs.values())
    worker.start_routed_experts_trace(keys)
    worker.destroy_worker_extension()
    assert "execute_model" not in vars(runner)
    assert all(not graph.hooks for graph in runner.cudagraph_manager.graphs.values())
    assert all(owner.capture_fn == runner.forwarded.append for owner in runner.owners)


def test_incomplete_router_binding_restores_owners_at_startup():
    worker = RoutedExpertsProbe()
    runner = _Runner()
    worker.model_runner = runner
    modules = list(runner.model.named_modules())[1:]
    runner.model.named_modules = lambda: iter(modules)
    worker.init_worker_extension()
    with pytest.raises(AssertionError, match="missing Thinker router"):
        runner.initialize_kv_cache("real")
    assert "initialize_kv_cache" not in vars(runner)
    assert all(owner.capture_fn == runner.forwarded.append for owner in runner.owners)
    worker.destroy_worker_extension()
