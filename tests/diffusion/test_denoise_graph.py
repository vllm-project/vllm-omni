# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Denoise-graph policy (``vllm_omni/diffusion/graph.py``) on CPU.

The capture/replay machinery itself is ``GraphedForward``'s and is covered by
``test_xpu_graph.py``; here a CPU subclass "captures" by running the body and
"replays" by running it again into the captured output.
"""

from __future__ import annotations

import weakref
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest
import torch

import vllm_omni.diffusion.cuda_graph as cuda_graph_mod
import vllm_omni.diffusion.distributed.utils as dist_utils
import vllm_omni.diffusion.graph as graph_mod
from vllm_omni.diffusion.cuda_graph import GraphedForward, copy_into
from vllm_omni.diffusion.data import (
    AttentionConfig,
    AttentionScheduleConfig,
    AttentionSpec,
    AttnQuantSpec,
    SkipSoftmaxSpec,
)
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.graph import (
    DENOISE_GRAPH_MAX_ENTRIES,
    build_denoise_graph_runner,
    invalidate_denoise_graphs,
    release_denoise_graphs_after_denoise,
)
from vllm_omni.diffusion.worker.diffusion_model_runner import DiffusionModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


class _CPUGraphedForward(GraphedForward):
    graph_kind = "fake"
    _sync_probe = False

    def _graphs_supported(self) -> bool:
        return True

    @contextmanager
    def _warmup_stream(self) -> Iterator[None]:
        yield

    def _capture_graph(self, body: Callable[[], Any]) -> tuple[Any, Any]:
        outputs = body()
        return SimpleNamespace(replay=lambda: copy_into(outputs, body())), outputs


@pytest.fixture
def platform(monkeypatch) -> SimpleNamespace:
    fake = SimpleNamespace(device_type="cpu", outer_capture=False, graph_cls=_CPUGraphedForward)
    fake.is_graph_capturing = lambda: fake.outer_capture
    fake.get_graphed_forward_cls = lambda: fake.graph_cls
    monkeypatch.setattr(graph_mod, "current_omni_platform", fake)
    # Isolate runners left alive by reference cycles in other tests.
    monkeypatch.setattr(graph_mod, "_RUNNERS", weakref.WeakSet())
    monkeypatch.setattr(cuda_graph_mod, "current_omni_platform", fake)
    monkeypatch.setattr(dist_utils, "get_local_device", lambda: torch.device("cpu"))
    return fake


def _od_config(**overrides):
    fields = dict(
        diffusion_use_graph=True,
        enforce_eager=False,
        diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
        diffusion_attention_schedule=None,
        diffusion_graph_release_after_denoise=False,
        diffusion_kv_cache_dtype=None,
        diffusion_kv_cache_skip_step_indices=None,
        diffusion_attention_config=AttentionConfig(),
        cache_backend="none",
        enable_cpu_offload=False,
        enable_layerwise_offload=False,
        parallel_config=SimpleNamespace(pipeline_parallel_size=1, data_parallel_size=1),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _affine(*, x: torch.Tensor, scale: float = 2.0) -> torch.Tensor:
    return x * scale + 1


class _OwnerPipeline(torch.nn.Module):
    diffusion_graph_owner_paths: tuple[str, ...] = ("_denoise_graph_runner", "decoder.tiles")

    def __init__(self):
        super().__init__()
        self.decoder = torch.nn.Module()
        self.decoder.tiles = None
        self._denoise_graph_runner = build_denoise_graph_runner(_od_config(), self.step, "same name")

    def step(self, *, x):
        return x + 1


class _FrozenStepGraph(_CPUGraphedForward):
    _pool: object | None
    fail_capture = False

    def _capture_graph(self, body):
        if self.fail_capture:
            raise RuntimeError("injected capture failure")
        fn = self.module._fn
        inputs = {}
        with self.module.register_forward_pre_hook(lambda mod, args, kwargs: inputs.update(kwargs), with_kwargs=True):
            output = body()
        if self._pool is None:
            self._pool = object()
        return SimpleNamespace(replay=lambda: output.copy_(fn(**inputs))), output


class _StepPipeline(_OwnerPipeline):
    diffusion_graph_owner_paths = ("_denoise_graph_runner",)

    def other(self, *, x):
        return x + 10


@pytest.fixture
def step_pipeline(platform):
    platform.graph_cls = _FrozenStepGraph
    return _StepPipeline()


def test_rebind_denoise_graph_fresh_pool_and_changed_inputs(step_pipeline):
    pipeline, sibling = step_pipeline, _StepPipeline()
    runner = pipeline._denoise_graph_runner
    peer = sibling._denoise_graph_runner
    peer(x=torch.tensor([3]))
    peer_pool = peer._pool
    revision = graph_mod.denoise_graph_revision(pipeline)
    fences = []

    def fence():
        fences.append((runner.num_graphs, runner.pool_epoch))

    def pair():
        return [runner(x=torch.tensor([v])).item() for v in (3, 5)]

    assert pair() == [4, 6]
    start = runner._pool
    same = graph_mod.rebind_denoise_graph(pipeline, expected=revision, replacement=pipeline.step, synchronize=fence)
    assert same == revision
    assert not fences and runner._pool is start
    for epoch, (fn, values) in enumerate(((pipeline.other, [13, 15]), (pipeline.step, [4, 6])), 1):
        previous = runner._pool
        revision = graph_mod.rebind_denoise_graph(pipeline, expected=revision, replacement=fn, synchronize=fence)
        assert (revision.pool_epoch, revision.binding) == (epoch, epoch)
        assert runner._pool is None and runner.num_graphs == 0 and runner.captures == epoch
        assert pair() == values
        assert runner._pool is not None and runner._pool is not previous
        assert peer(x=torch.tensor([5])).item() == 6
        assert peer._pool is peer_pool and peer.captures == 1
    assert fences == [(1, 0), (1, 1)]
    assert (runner.captures, runner.replays, runner.eager_calls) == (3, 6, 0)
    assert pipeline.step(x=torch.tensor([5])).item() == 6


def test_rebind_denoise_graph_control_freezes_captured_method(step_pipeline):
    runner = step_pipeline._denoise_graph_runner
    assert runner(x=torch.tensor([3])).item() == 4
    runner.module._fn = step_pipeline.other
    x = torch.tensor([5])
    assert runner.module(x=x).item() == 15
    assert runner(x=x).item() == 6


def test_rebind_denoise_graph_rearms_sync_probe(step_pipeline, monkeypatch):
    pipeline = step_pipeline
    runner = pipeline._denoise_graph_runner
    runner(x=torch.tensor([3]))
    monkeypatch.setattr(runner, "_sync_probe", True)
    assert not runner._probe_pending
    graph_mod.rebind_denoise_graph(
        pipeline,
        expected=graph_mod.denoise_graph_revision(pipeline),
        replacement=pipeline.other,
        synchronize=lambda: None,
    )
    assert runner._probe_pending and runner.captures == 1 and runner.num_graphs == 0


def test_rebind_denoise_graph_requires_retired_pool(step_pipeline):
    runner = step_pipeline._denoise_graph_runner
    runner(x=torch.tensor([3]))
    with pytest.raises(RuntimeError, match="retired"):
        runner.module.rebind(runner, step_pipeline.other)
    runner.clear()
    with pytest.raises(RuntimeError, match="retired"):
        runner.module.rebind(runner, step_pipeline.other)
    assert runner.pool_epoch == 0
    runner.release_captured_graphs()
    runner.release_captured_graphs()
    assert runner.pool_epoch == 1
    assert runner.module._fn == step_pipeline.step


@pytest.mark.parametrize("reason", ["foreign", "stale", "busy", "drift", "extra", "group", "capture"])
def test_rebind_denoise_graph_rejects_before_retirement(step_pipeline, platform, reason):
    pipeline, peer = step_pipeline, _StepPipeline()
    runner = pipeline._denoise_graph_runner
    runner(x=torch.tensor([3]))
    pool = runner._pool
    revision = graph_mod.denoise_graph_revision(pipeline)
    replacement = pipeline.other
    if reason == "foreign":
        replacement = peer.other
    elif reason == "stale":
        revision = revision._replace(binding=revision.binding + 1)
    elif reason == "extra":
        pipeline.extra = peer._denoise_graph_runner
    elif reason == "group":
        runner.group = object()
    elif reason == "capture":
        platform.outer_capture = True

    def fence():
        if reason == "busy":
            raise TimeoutError("worker still busy")
        if reason == "drift":
            pipeline._denoise_graph_runner = None
            return
        pytest.fail("invalid request reached fence")

    with pytest.raises((ValueError, RuntimeError, TimeoutError)):
        graph_mod.rebind_denoise_graph(pipeline, expected=revision, replacement=replacement, synchronize=fence)
    assert runner.module._fn == pipeline.step and runner.num_graphs == 1
    assert runner._pool is pool and runner.pool_epoch == 0


def test_rebind_denoise_graph_rejects_stale_revision_without_capture(step_pipeline):
    pipeline = step_pipeline
    rev = graph_mod.denoise_graph_revision(pipeline)
    new = graph_mod.rebind_denoise_graph(pipeline, expected=rev, replacement=pipeline.other, synchronize=lambda: None)
    assert new.pool_epoch == rev.pool_epoch and new.binding == rev.binding + 1
    with pytest.raises(RuntimeError, match="Stale"):
        graph_mod.rebind_denoise_graph(pipeline, expected=rev, replacement=pipeline.step, synchronize=lambda: None)


@pytest.mark.parametrize("failure", [False, True])
def test_rebind_denoise_graph_never_enables_disabled_runner(step_pipeline, failure):
    pipeline = step_pipeline
    runner = pipeline._denoise_graph_runner
    rev = graph_mod.denoise_graph_revision(pipeline)
    if failure:
        runner.fail_capture = True
        assert runner(x=torch.tensor([3])).item() == 4 and runner.eager_calls == 1
    else:
        runner.disable("policy")
    with pytest.raises(RuntimeError, match="disabled"):
        graph_mod.rebind_denoise_graph(pipeline, expected=rev, replacement=pipeline.other, synchronize=lambda: None)
    assert not runner.enabled and runner.module._fn == pipeline.step


def test_graph_inventory_tracks_live_local_owners_without_retaining_them(platform):
    pipeline, other = _OwnerPipeline(), _OwnerPipeline()
    other._denoise_graph_runner(x=torch.ones(1))
    owned = pipeline._denoise_graph_runner
    owned(x=torch.ones(1))
    pipeline.alias = owned
    before = graph_mod.inspect_diffusion_graph_state(pipeline, rank=3)
    assert before["rank"] == 3 and before["coverage"] == "declared"
    owner_id = before["owners"][0]["owner_id"]
    assert isinstance(owner_id, int)
    assert before["owners"] == [
        {"owner_id": owner_id, "path": "_denoise_graph_runner", "kind": "fake", "enabled": True, "num_graphs": 1}
    ]
    assert not before["has_release_hook"]

    pipeline.decoder.tiles = _CPUGraphedForward(_affine, device=torch.device("cpu"), name="same name")
    late = weakref.ref(pipeline.decoder.tiles)
    pipeline.decoder.tiles.disable("test")
    after = graph_mod.inspect_diffusion_graph_state(pipeline, rank=3)
    assert after["coverage"] == "declared"
    late_id = after["owners"][1]["owner_id"]
    assert late_id != owner_id
    assert after["owners"] == [
        *before["owners"],
        {"owner_id": late_id, "path": "decoder.tiles", "kind": "fake", "enabled": False, "num_graphs": 0},
    ]
    pipeline.decoder.tiles = None
    assert late() is None
    assert graph_mod.inspect_diffusion_graph_state(pipeline, rank=3) == before
    assert owned.num_graphs == other._denoise_graph_runner.num_graphs == 1


def test_graph_inventory_distinguishes_replacements_without_retaining_them(platform):
    pipeline = _OwnerPipeline()
    seen = set()
    for _ in range(4):
        pipeline.decoder.tiles = _CPUGraphedForward(_affine, device=torch.device("cpu"))
        ref = weakref.ref(pipeline.decoder.tiles)
        state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
        assert graph_mod.inspect_diffusion_graph_state(pipeline, rank=0) == state
        owner_id = state["owners"][1]["owner_id"]
        assert owner_id not in seen
        seen.add(owner_id)
        pipeline.decoder.tiles = None
        assert ref() is None


def test_graph_inventory_does_not_construct_lazy_parents():
    class LazyPipeline(torch.nn.Module):
        diffusion_graph_owner_paths = ("decoder.tiles",)

        @property
        def decoder(self):
            pytest.fail("inspection must not materialize a child")

    state = graph_mod.inspect_diffusion_graph_state(LazyPipeline(), rank=0)
    assert state["coverage"] == "incomplete"
    assert state["unresolved"] == ["decoder.tiles"]


def test_graph_inventory_does_not_evaluate_release_properties():
    class LazyPipeline(torch.nn.Module):
        @property
        def release_captured_graphs(self):
            pytest.fail("inspection must not evaluate a release property")

    state = graph_mod.inspect_diffusion_graph_state(LazyPipeline(), rank=0)
    assert not state["has_release_hook"]
    assert state["coverage"] == "unknown"


def test_graph_inventory_does_not_probe_proxy_attributes(platform):
    class Proxy:
        def __getattribute__(self, name: str):
            if name == "__class__":
                pytest.fail("inspection must not read a proxy's apparent type")
            return super().__getattribute__(name)

    pipeline = _OwnerPipeline()
    pipeline.__dict__["unrelated"] = weakref.proxy(Proxy())
    pipeline.__dict__["release_captured_graphs"] = Proxy()
    pipeline.decoder.__dict__["tiles"] = Proxy()
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["unresolved"] == ["decoder.tiles"]
    assert not state["has_release_hook"]


@pytest.mark.parametrize("wrapped", [False, True])
def test_graph_inventory_rejects_opaque_callable_without_reading_binding(platform, wrapped):
    class OpaqueCallable:
        @property
        def __self__(self):
            pytest.fail("inspection must not evaluate a binding property")

        def __call__(self):
            pytest.fail("inspection must not run the target")

    pipeline = _OwnerPipeline()
    target = OpaqueCallable()
    pipeline.decoder.tiles = _CPUGraphedForward(
        graph_mod._StepForward(target) if wrapped else target, device=torch.device("cpu")
    )
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "incomplete"
    assert state["unresolved"] == ["decoder.tiles"]
    assert [owner["path"] for owner in state["owners"]] == ["_denoise_graph_runner"]


@pytest.mark.parametrize("target_kind", ["module", "method"])
def test_graph_inventory_rejects_foreign_targets(platform, target_kind):
    pipeline, other = _OwnerPipeline(), _OwnerPipeline()
    target = other if target_kind == "module" else other.step
    pipeline.decoder.tiles = _CPUGraphedForward(target, device=torch.device("cpu"))
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "incomplete"
    assert state["unresolved"] == ["decoder.tiles"]
    assert [owner["path"] for owner in state["owners"]] == ["_denoise_graph_runner"]


def test_graph_inventory_resolves_declared_child_alias_before_deduplication(platform):
    pipeline = _OwnerPipeline()
    decoder = pipeline.decoder
    del pipeline.decoder
    pipeline.first_name = decoder
    pipeline.decoder = decoder
    decoder.tiles = _CPUGraphedForward(decoder.forward, device=torch.device("cpu"))
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "declared"
    assert [owner["path"] for owner in state["owners"]] == ["_denoise_graph_runner", "decoder.tiles"]


def test_graph_inventory_distinguishes_idle_slots_from_no_slots(platform):
    pipeline = _OwnerPipeline()
    pipeline._denoise_graph_runner = None
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "declared" and not state["owners"]
    assert state["idle"] == ["_denoise_graph_runner", "decoder.tiles"]


def test_graph_inventory_does_not_treat_unknown_as_graph_free(platform):
    class GraphFree(torch.nn.Module):
        diffusion_graph_owner_paths = ()

    class Undeclared(GraphFree):
        def release_captured_graphs(self):
            pytest.fail("inspection must not call a release hook")

    assert graph_mod.inspect_diffusion_graph_state(GraphFree(), rank=0)["coverage"] == "declared"
    pipeline = Undeclared()
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "unknown" and state["owners"] == []
    assert state["has_release_hook"]
    pipeline.late = _CPUGraphedForward(_affine, device=torch.device("cpu"))
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "unknown"
    assert [owner["path"] for owner in state["owners"]] == ["late"]


@pytest.mark.parametrize("bad_paths", ["runner", ("",), (None,)])
def test_graph_inventory_rejects_malformed_declarations(bad_paths):
    class Malformed(torch.nn.Module):
        diffusion_graph_owner_paths = bad_paths

    with pytest.raises(TypeError, match="diffusion_graph_owner_paths"):
        graph_mod.inspect_diffusion_graph_state(Malformed(), rank=0)


@pytest.mark.parametrize("case", ["foreign", "missing", "custom", "extra"])
def test_graph_inventory_reports_unresolved_ownership(platform, case):
    pipeline = _OwnerPipeline()
    if case == "foreign":
        pipeline._denoise_graph_runner = _OwnerPipeline()._denoise_graph_runner
    elif case == "missing":
        del pipeline.decoder.tiles
    elif case == "custom":
        pipeline.decoder.tiles = object()
    else:
        pipeline.extra = _CPUGraphedForward(_affine, device=torch.device("cpu"))
    state = graph_mod.inspect_diffusion_graph_state(pipeline, rank=0)
    assert state["coverage"] == "incomplete"
    expected = {"foreign": "_denoise_graph_runner", "missing": "decoder.tiles", "custom": "decoder.tiles"}
    assert state["unresolved"] == [expected.get(case, "extra")]


def test_runner_replays_fresh_inputs_into_fresh_outputs(platform):
    runner = build_denoise_graph_runner(_od_config(), _affine, "T")
    assert isinstance(runner, _CPUGraphedForward)
    assert (runner.name, runner.max_entries) == ("T", DENOISE_GRAPH_MAX_ENTRIES)

    first = runner(x=torch.ones(3))
    second = runner(x=torch.full((3,), 2.0))

    torch.testing.assert_close(first, torch.full((3,), 3.0))
    torch.testing.assert_close(second, torch.full((3,), 5.0))
    assert runner.stats()["captures"] == 1
    assert runner.stats()["replays"] == 2


def test_a_changed_flag_captures_its_own_graph(platform):
    runner = build_denoise_graph_runner(_od_config(), _affine, "T")

    torch.testing.assert_close(runner(x=torch.ones(2), scale=2.0), torch.full((2,), 3.0))
    torch.testing.assert_close(runner(x=torch.ones(2), scale=3.0), torch.full((2,), 4.0))

    assert runner.stats()["captures"] == 2


def test_list_inputs_and_outputs_replay_per_item(platform):
    # Z-Image's step takes and returns per-sample lists, which may differ in length.
    runner = build_denoise_graph_runner(_od_config(), lambda *, xs: [x * 2 for x in xs], "T")

    runner(xs=[torch.ones(2), torch.ones(3)])
    out = runner(xs=[torch.full((2,), 2.0), torch.full((3,), 3.0)])

    assert isinstance(out, list)
    torch.testing.assert_close(out[0], torch.full((2,), 4.0))
    torch.testing.assert_close(out[1], torch.full((3,), 6.0))
    assert runner.stats()["captures"] == 1


def test_an_opaque_argument_turns_graphs_off(platform):
    # Pipelines must pass names, not modules (see Wan's ``component``): a module
    # would keep its capture-time identity on replay.
    runner = build_denoise_graph_runner(_od_config(), lambda *, model, x: model(x), "T")

    out = runner(model=torch.nn.Identity(), x=torch.ones(2))

    torch.testing.assert_close(out, torch.ones(2))
    assert not runner.enabled


def test_invalidate_denoise_graphs_drops_every_runner_and_keeps_capturing(platform):
    runners = [build_denoise_graph_runner(_od_config(), _affine, name) for name in ("A", "B")]
    for runner in runners:
        runner(x=torch.ones(2))

    invalidate_denoise_graphs("adapter changed")

    assert [runner.num_graphs for runner in runners] == [0, 0]
    torch.testing.assert_close(runners[0](x=torch.ones(2)), torch.full((2,), 3.0))
    assert runners[0].stats()["captures"] == 2
    assert runners[0].enabled


@pytest.mark.parametrize("state", ["resident", "cleared", "disabled"])
def test_model_release_only_retires_its_own_denoise_graphs(platform, state):
    """Model teardown must drop even an empty runner's pool without flushing a sibling."""
    owned = build_denoise_graph_runner(_od_config(), _affine, "owned")
    sibling = build_denoise_graph_runner(_od_config(), _affine, "sibling")
    assert owned is not None and sibling is not None
    for runner in (owned, sibling):
        runner(x=torch.ones(2), pin=True)
        assert runner.num_graphs == 1
        runner._pool = object()
    sibling_pool = sibling._pool
    if state == "cleared":
        owned.clear()
    elif state == "disabled":
        owned.disable("capture failed")
    assert owned.num_graphs == (1 if state == "resident" else 0)
    assert owned._pool is not None

    model = object.__new__(DiffusionModelRunner)
    model.pipeline = SimpleNamespace(_denoise_graph_runner=owned)
    for _ in range(2):
        model.release_captured_graphs()
        assert owned.num_graphs == 0
        assert owned._pool is None
        assert owned.enabled is (state != "disabled")
        assert sibling.num_graphs == 1 and sibling._pool is sibling_pool

    x = torch.full((2,), 2.0)
    torch.testing.assert_close(sibling(x=x), _affine(x=x))
    assert (sibling.captures, sibling.replays, sibling.eager_calls) == (1, 2, 0)


@pytest.mark.parametrize("release", [True, False])
def test_release_after_denoise_frees_graph_pools_only_when_configured(platform, release):
    emptied = []
    platform.empty_cache = lambda: emptied.append(True)
    od_config = _od_config(diffusion_graph_release_after_denoise=release)
    runner = build_denoise_graph_runner(od_config, _affine, "T")
    runner(x=torch.ones(2))
    # With release on, each capture first returns the previous decode's cached blocks.
    assert len(emptied) == (1 if release else 0)

    release_denoise_graphs_after_denoise(od_config, runner)

    assert runner.num_graphs == (0 if release else 1)
    assert len(emptied) == (2 if release else 0)
    # The next request recaptures and stays correct.
    torch.testing.assert_close(runner(x=torch.ones(2)), torch.full((2,), 3.0))
    assert runner.stats()["captures"] == (2 if release else 1) and runner.enabled
    assert len(emptied) == (3 if release else 0)


def test_release_capture_context_skips_empty_cache_inside_an_outer_capture(platform):
    platform.empty_cache = lambda: pytest.fail("empty_cache inside a capture")
    runner = build_denoise_graph_runner(_od_config(diffusion_graph_release_after_denoise=True), _affine, "T")
    platform.outer_capture = True

    torch.testing.assert_close(runner(x=torch.ones(2)), torch.full((2,), 3.0))


def test_release_after_denoise_ignores_eager_pipelines(platform):
    platform.empty_cache = lambda: pytest.fail("nothing to release")

    release_denoise_graphs_after_denoise(_od_config(diffusion_graph_release_after_denoise=True), None)


def test_platform_without_graphs_stays_eager(platform):
    platform.graph_cls = GraphedForward  # CUDA-only, so disabled on CPU

    assert build_denoise_graph_runner(_od_config(), _affine, "T") is None


_GATED_SKIP_SOFTMAX = AttentionSpec(
    backend="TRTLLM_ATTN", skip_softmax=SkipSoftmaxSpec(threshold=0.1, disabled_until_timestep=0.5)
)


@pytest.mark.parametrize(
    ("overrides", "refusal"),
    [
        ({"diffusion_use_graph": False}, None),
        ({"enforce_eager": True}, None),
        ({"diffusion_kv_mode": DiffusionKVCacheMode.PAGED_SCHEDULER}, None),
        ({"diffusion_kv_mode": "paged_scheduler"}, None),
        ({"cache_backend": "cache_dit"}, None),
        ({"enable_cpu_offload": True}, None),
        ({"enable_layerwise_offload": True}, None),
        ({"enable_distributed_layerwise_offload": True}, None),
        ({"diffusion_offload_config": {"mode": "layer", "components": ["dit"]}}, None),
        ({"parallel_config": SimpleNamespace(pipeline_parallel_size=2)}, None),
        ({"parallel_config": SimpleNamespace(pipeline_parallel_size=1, data_parallel_size=2)}, None),
        ({"diffusion_kv_cache_dtype": "fp8", "diffusion_kv_cache_skip_step_indices": (1,)}, None),
        ({"diffusion_attention_config": AttentionConfig(default=_GATED_SKIP_SOFTMAX)}, None),
        ({"diffusion_attention_config": AttentionConfig(per_role={"self": _GATED_SKIP_SOFTMAX})}, None),
        (
            {
                "diffusion_attention_schedule": AttentionScheduleConfig(
                    profiles={"sparse": AttentionConfig()}, default=[{"start": 10, "end": None, "profile": "sparse"}]
                )
            },
            None,
        ),
        ({"diffusion_attention_schedule": AttentionScheduleConfig(profiles={"sparse": AttentionConfig()})}, None),
        ({}, "pipeline-specific reason"),
    ],
)
def test_build_runner_stays_eager_when_unsafe(platform, overrides, refusal):
    assert build_denoise_graph_runner(_od_config(**overrides), _affine, "T", refusal=refusal) is None


@pytest.mark.parametrize(
    "overrides",
    [
        {"diffusion_kv_cache_dtype": "fp8", "diffusion_kv_cache_skip_step_indices": ()},
        {"diffusion_kv_cache_skip_step_indices": (1,)},
        {"diffusion_attention_config": AttentionConfig(per_role={"self": {"name": "block_sparse"}})},
        {"diffusion_kv_cache_dtype": "auto", "diffusion_kv_cache_skip_step_indices": (1,)},
        {
            "diffusion_attention_config": AttentionConfig(
                default=AttentionSpec(backend="TRTLLM_ATTN", skip_softmax=SkipSoftmaxSpec(threshold=0.1))
            )
        },
    ],
    ids=[
        "no-skip-steps",
        "skip-steps-without-kv-quant",
        "fixed-block-sparse",
        "skip-steps-with-auto-kv",
        "ungated-skip-softmax",
    ],
)
def test_build_runner_allows_step_independent_attention(platform, overrides):
    assert build_denoise_graph_runner(_od_config(**overrides), _affine, "T") is not None


@pytest.mark.parametrize("scope", ["default", "per_role"])
@pytest.mark.parametrize("precision", ["fp8", "mxfp8", "mxfp4"])
@pytest.mark.parametrize("global_dtype", [None, "auto", "float"])
@pytest.mark.parametrize("skip_steps", [(), (1,)])
def test_build_runner_respects_spec_quant_skip_steps(platform, scope, precision, global_dtype, skip_steps):
    spec = AttentionSpec(backend="FLASH_ATTN", quant=AttnQuantSpec(precision=precision))
    attention_config = AttentionConfig(**{scope: spec if scope == "default" else {"self": spec}})
    config = _od_config(
        diffusion_attention_config=attention_config,
        diffusion_kv_cache_dtype=global_dtype,
        diffusion_kv_cache_skip_step_indices=skip_steps,
    )

    runner = build_denoise_graph_runner(config, _affine, "T")

    assert (runner is None) == bool(skip_steps)


@pytest.mark.parametrize("scope", ["default", "per_role"])
def test_build_runner_allows_quant_options_without_precision(platform, scope):
    spec = AttentionSpec(backend="FLASH_ATTN", quant=AttnQuantSpec(fp8_fa_mode="C8V16_TILING512"))
    attention_config = AttentionConfig(**{scope: spec if scope == "default" else {"self": spec}})
    config = _od_config(
        diffusion_attention_config=attention_config,
        diffusion_kv_cache_skip_step_indices=(1,),
    )

    assert build_denoise_graph_runner(config, _affine, "T") is not None


@pytest.mark.parametrize(
    ("device_type", "multi_rank", "refused"), [("xpu", True, True), ("xpu", False, False), ("cuda", True, False)]
)
def test_multi_rank_xpu_stays_eager(platform, monkeypatch, device_type, multi_rank, refused):
    # XPU graphs leak the buffers of captured collectives, so multi-rank DiTs must not capture there.
    platform.device_type = device_type
    monkeypatch.setattr(graph_mod, "_capture_agreement_group", lambda: object() if multi_rank else None)
    monkeypatch.setattr(cuda_graph_mod.GraphedForward, "_agree", lambda self, ok: ok)

    runner = build_denoise_graph_runner(_od_config(), _affine, "T")

    assert (runner is None) is refused


@pytest.mark.parametrize(
    ("use_graph", "has_runner", "warns"),
    [(True, False, True), (True, True, False), (False, False, False)],
)
def test_warn_if_denoise_graph_unsupported(monkeypatch, use_graph, has_runner, warns):
    warnings = []
    monkeypatch.setattr(graph_mod.logger, "warning", lambda *args, **kwargs: warnings.append(args))
    pipeline = SimpleNamespace(_denoise_graph_runner=None) if has_runner else SimpleNamespace()

    graph_mod.warn_if_denoise_graph_unsupported(SimpleNamespace(diffusion_use_graph=use_graph), pipeline)

    assert bool(warnings) is warns
