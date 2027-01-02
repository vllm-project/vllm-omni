# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact projection reuse without model-specific schedules or artifacts."""

import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.cache.exact_projection_cache import ExactProjectionCache

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture(autouse=True)
def tp1(monkeypatch):
    import vllm.distributed

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)


@pytest.fixture(autouse=True)
def deterministic_weights():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(0)
        yield


@pytest.mark.parametrize("batch,in_features,out_features", [(2, 4, 8), (1, 8, 48), (4, 6, 18)])
def test_runtime_reuses_exact_outputs_and_tracks_changed_weights(mocker, batch, in_features, out_features):
    cache = ExactProjectionCache()
    linear = torch.nn.Linear(in_features, out_features)
    x = torch.randn(batch, in_features)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        cache.prepare(x)
        first = cache.project("block", linear, x, compute)
        first_copy = first.clone()
        first.zero_()  # The caller/provider cannot corrupt the owned cache.
        assert torch.equal(cache.project("block", linear, x, compute), first_copy)
        assert compute.call_count == 1
        linear.weight.add_(0.25)
        assert torch.equal(cache.project("block", linear, x, compute), linear(x))
        assert compute.call_count == 2
        other = x.clone()
        other[0, 0] += 1
        cache.prepare(other)
        cache.project("block", linear, other, lambda: linear(other))
        cache.prepare(x)
        cache.project("block", linear, x, compute)
        assert compute.call_count == 2
    assert cache.hits == 2


def test_runtime_budget_retains_reusable_entries_without_schedule_thrashing(mocker):
    cache = ExactProjectionCache(max_bytes=32)
    linear = torch.nn.Linear(2, 4)
    x = torch.ones(2, 2)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        cache.prepare(x)
        for name in ("first", "second", "first"):
            cache.project(name, linear, x, compute)
            assert cache._bytes <= 32
        assert compute.call_count == 2
        assert cache.hits == 1
        cache.clear()
        assert cache._bytes == 0 and not cache._entries


def test_dynamic_lora_buffers_and_suspend_mask_invalidate_entries(mocker):
    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    linear.lora_a_stacked = (torch.ones(1, 2),)
    linear.lora_b_stacked = (torch.ones(2, 1),)
    linear._diffusion_lora_active_slices = (True,)
    x = torch.ones(1, 2)

    def compute():
        result = linear(x)
        if linear._diffusion_lora_active_slices[0]:
            result = result + x @ linear.lora_a_stacked[0].T @ linear.lora_b_stacked[0].T
        return result

    counted = mocker.Mock(side_effect=compute)
    with torch.no_grad():
        cache.prepare(x)
        cache.project("a", linear, x, counted)
        cache.project("a", linear, x, counted)
        assert counted.call_count == 1
        linear.lora_b_stacked[0].add_(1)
        assert torch.equal(cache.project("a", linear, x, counted), compute())
        linear._diffusion_lora_active_slices = (False,)
        assert torch.equal(cache.project("a", linear, x, counted), compute())
        assert counted.call_count == 3


@pytest.mark.parametrize("scope", ["local", "global", "child"])
@pytest.mark.parametrize("kind", ["pre", "post"])
def test_linear_hooks_run_even_after_cache_warmup(scope, kind):
    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    projection = torch.nn.Sequential(linear) if scope == "child" else linear
    x = torch.ones(1, 2)
    with torch.no_grad():
        cache.prepare(x)
        expected = projection(x)
        cache.project("a", projection, x, lambda: projection(x))
        calls = []

        def pre_hook(module, args):
            if module is linear:
                calls.append(module)
                return (args[0] + 1,)

        def post_hook(module, args, output):
            if module is linear:
                calls.append(module)
                return output + 1

        if kind == "pre":
            expected = linear(x + 1)
            register = (
                torch.nn.modules.module.register_module_forward_pre_hook
                if scope == "global"
                else linear.register_forward_pre_hook
            )
            hook = register(pre_hook)
        else:
            expected = expected + 1
            register = (
                torch.nn.modules.module.register_module_forward_hook
                if scope == "global"
                else linear.register_forward_hook
            )
            hook = register(post_hook)
        try:
            for _ in range(2):
                assert torch.equal(cache.project("a", projection, x, lambda: projection(x)), expected)
            assert len(calls) == 2
        finally:
            hook.remove()
        assert torch.equal(cache.project("a", projection, x, lambda: projection(x)), projection(x))


@pytest.mark.parametrize("autocast_at_prepare", [False, True])
def test_numerical_settings_follow_projection_context(mocker, autocast_at_prepare):
    cache = ExactProjectionCache()
    linear = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=autocast_at_prepare):
            cache.prepare(x)
        for enabled in (False, True, False, True):
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=enabled):
                actual = cache.project("a", linear, x, compute)
                expected = linear(x)
                assert actual.dtype == expected.dtype
                assert torch.equal(actual, expected)
    assert compute.call_count == 2


@pytest.mark.parametrize(
    "setting",
    ["allow_tf32", "allow_bf16_reduced_precision_reduction", "allow_fp16_reduced_precision_reduction"],
)
def test_matmul_settings_invalidate_prepared_projection(monkeypatch, mocker, setting):
    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        cache.prepare(x)
        cache.project("a", linear, x, compute)
        monkeypatch.setattr(torch.backends.cuda.matmul, setting, not getattr(torch.backends.cuda.matmul, setting))
        assert torch.equal(cache.project("a", linear, x, compute), linear(x))
    assert compute.call_count == 2


def test_disabled_and_grad_paths_keep_original_computation(monkeypatch, mocker):
    import vllm_omni.diffusion.cache.exact_projection_cache as module

    monkeypatch.setattr(module, "tensor_digest", mocker.Mock(side_effect=AssertionError("must not hash")))
    linear = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2, requires_grad=True)
    for cache in (ExactProjectionCache(max_bytes=0), ExactProjectionCache()):
        cache.prepare(x)
        cache.project("a", linear, x, lambda: linear(x)).sum().backward()
        assert x.grad is not None
    with torch.no_grad():
        cache = ExactProjectionCache(max_bytes=0)
        cache.prepare(x)
        assert torch.equal(cache.project("a", linear, x, lambda: linear(x)), linear(x))


def test_tp_rank_miss_forces_every_rank_to_recompute(monkeypatch, mocker):
    import vllm.distributed

    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        cache.prepare(x)
        cache.project("a", linear, x, compute)
        votes = mocker.Mock(side_effect=[torch.tensor([1]), torch.tensor([2])])
        monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
        monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))
        cache.project("a", linear, x, compute)
        assert compute.call_count == 2
        cache.project("a", linear, x, compute)
        assert compute.call_count == 2
        assert votes.call_count == 2


def test_compiled_execution_bypasses_runtime_and_precomputed_results(monkeypatch, mocker):
    import vllm_omni.diffusion.cache.exact_projection_cache as module

    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    compute = mocker.Mock(side_effect=lambda: linear(x))
    with torch.no_grad():
        cache.prepare(x)
        cache.project("modulation", linear, x, compute)
        monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
        monkeypatch.setattr(module, "tensor_digest", mocker.Mock(side_effect=AssertionError("must not hash")))
        seeded = mocker.patch.object(cache, "_lookup_precomputed", side_effect=AssertionError("must not seed"))
        # An input prepared before compilation must also bypass the warm entry.
        assert torch.equal(cache.project("modulation", linear, x, compute), linear(x))
        cache.prepare(x)
        assert torch.equal(cache.project("modulation", linear, x, compute), linear(x))
        assert compute.call_count == 3
        seeded.assert_not_called()


@pytest.mark.parametrize("world_size", [1, 2])
def test_precomputed_extension_is_used_only_at_tp1(monkeypatch, mocker, world_size):
    import vllm.distributed

    cache = ExactProjectionCache()
    linear = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: world_size)
    votes = mocker.Mock(side_effect=[torch.tensor([0]), torch.tensor([world_size])])
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))
    with torch.no_grad():
        expected = linear(x)
        seeded = mocker.patch.object(cache, "_lookup_precomputed", return_value=expected)
        compute = mocker.Mock(side_effect=lambda: linear(x))
        cache.prepare(x)
        for _ in range(2):
            assert torch.equal(cache.project("conditioning.scale_shift", linear, x, compute), expected)
        assert seeded.call_count == (1 if world_size == 1 else 0)
        assert compute.call_count == (0 if world_size == 1 else 1)
        assert cache.hits == 1


def test_inference_weights_without_versions_use_safe_runtime_path(mocker):
    with torch.inference_mode():
        linear = torch.nn.Linear(2, 2)
        x = torch.ones(1, 2)
        cache = ExactProjectionCache()
        compute = mocker.Mock(side_effect=lambda: linear(x))
        cache.prepare(x)
        cache.project("a", linear, x, compute)
        linear.weight.add_(1)
        assert torch.equal(cache.project("a", linear, x, compute), linear(x))
        assert compute.call_count == 2 and not cache._entries


class _TwoRankTPCollective:
    """Lockstep two-rank TP simulator that fails immediately on collective divergence."""

    def __init__(self) -> None:
        self._barrier = threading.Barrier(2, timeout=2.0)
        self._lock = threading.Lock()
        self._pending: dict[int, torch.Tensor] = {}
        self.traces: dict[int, list[tuple[str, object]]] = {0: [], 1: []}

    def make_group(self, rank: int) -> SimpleNamespace:
        def all_reduce(tensor: torch.Tensor) -> torch.Tensor:
            self.traces[rank].append(("all_reduce", tuple(tensor.shape)))
            with self._lock:
                self._pending[rank] = tensor.detach().clone()
            self._barrier.wait()
            with self._lock:
                if self._pending[0].shape != self._pending[1].shape:
                    raise AssertionError(
                        f"TP collective shape mismatch: {self._pending[0].shape} vs {self._pending[1].shape}"
                    )
                total = self._pending[0] + self._pending[1]
            self._barrier.wait()
            return total

        return SimpleNamespace(all_reduce=all_reduce)

    def record_compute(self, rank: int, name: str, result: torch.Tensor) -> torch.Tensor:
        self.traces[rank].append(("compute", name))
        with self._lock:
            self._pending[rank] = result.detach().clone()
        self._barrier.wait()
        with self._lock:
            gathered = self._pending[0] + self._pending[1]
        self._barrier.wait()
        return gathered


def _run_two_ranks(monkeypatch, fn):
    import vllm.distributed

    tp = _TwoRankTPCollective()
    local = threading.local()
    groups = {0: tp.make_group(0), 1: tp.make_group(1)}
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: groups[local.rank])

    def worker(rank: int):
        local.rank = rank
        return fn(rank, tp)

    with ThreadPoolExecutor(max_workers=2) as pool:
        f0 = pool.submit(worker, 0)
        f1 = pool.submit(worker, 1)
        out0, out1 = f0.result(), f1.result()
    return out0, out1, tp


def test_prepare_batch_vote_coalesces_warm_tp_collectives(monkeypatch):
    x = torch.randn(2, 2)
    caches = {r: ExactProjectionCache() for r in (0, 1)}
    models = {r: [(f"block.{i}", torch.nn.Linear(2, 4)) for i in range(4)] for r in (0, 1)}

    def run_step(rank: int, tp: _TwoRankTPCollective):
        cache = caches[rank]
        linears = models[rank]
        with torch.no_grad():
            # Step 1: cold warmup populates cache on both ranks via collective compute.
            cache.prepare(x)
            first = {
                name: cache.project(name, lin, x, lambda n=name, m=lin: tp.record_compute(rank, n, m(x)))
                for name, lin in linears
            }
            tp.traces[rank].clear()
            # Step 2: warm step coalesces all 4 TP votes into 1 collective.
            cache.prepare(x)
            cache.prepare_batch_vote(linears, x)
            second = {
                name: cache.project(name, lin, x, lambda n=name, m=lin: tp.record_compute(rank, n, m(x)))
                for name, lin in linears
            }
            return first, second

    (first0, second0), (first1, second1), tp = _run_two_ranks(monkeypatch, run_step)
    assert tp.traces[0] == tp.traces[1] == [("all_reduce", (4,))]
    for name in first0:
        assert torch.equal(second0[name], first0[name])
        assert torch.equal(second1[name], first1[name])
        assert torch.equal(second0[name], second1[name])
    assert caches[0].hits == 4 and caches[1].hits == 4


@pytest.mark.parametrize("loss_mode", ["weight_mutation", "cache_eviction"])
def test_two_rank_single_rank_cache_loss_keeps_identical_collective_order_and_parity(monkeypatch, loss_mode):
    x = torch.randn(2, 2)
    caches = {r: ExactProjectionCache() for r in (0, 1)}
    models = {
        r: [("a", torch.nn.Linear(2, 4)), ("b", torch.nn.Linear(2, 4)), ("c", torch.nn.Linear(2, 4))] for r in (0, 1)
    }

    def run(rank: int, tp: _TwoRankTPCollective):
        cache = caches[rank]
        linears = models[rank]
        with torch.no_grad():
            cache.prepare(x)
            for name, lin in linears:
                cache.project(name, lin, x, lambda n=name, m=lin: tp.record_compute(rank, n, m(x)))
            tp.traces[rank].clear()

            # Only rank 0 loses the cached entry for "b" before the next step.
            if rank == 0:
                if loss_mode == "weight_mutation":
                    linears[1][1].weight.add_(0.5)
                else:
                    for key in [k for k in cache._entries if k[1] == "b"]:
                        del cache._entries[key]

            cache.prepare(x)
            cache.prepare_batch_vote(linears, x)
            outputs = {
                name: cache.project(name, lin, x, lambda n=name, m=lin: tp.record_compute(rank, n, m(x)))
                for name, lin in linears
            }
            return outputs

    out0, out1, tp = _run_two_ranks(monkeypatch, run)
    # "a" and "c" skip per-layer votes on both ranks; "b" falls back symmetrically on both ranks.
    assert (
        tp.traces[0]
        == tp.traces[1]
        == [
            ("all_reduce", (3,)),
            ("all_reduce", (1,)),
            ("compute", "b"),
        ]
    )
    expected_b = models[0][1][1](x) + models[1][1][1](x)
    for name in ("a", "b", "c"):
        assert torch.equal(out0[name], out1[name])
    assert torch.equal(out0["b"], expected_b)


def test_two_rank_scoped_hook_keeps_per_layer_vote_when_one_rank_invalidates_mid_step(monkeypatch):
    x = torch.randn(2, 2)
    caches = {r: ExactProjectionCache() for r in (0, 1)}
    scopes = {r: torch.nn.Sequential(torch.nn.Linear(2, 4), torch.nn.Linear(2, 4)) for r in (0, 1)}
    # Attach a hook only on rank 0's enclosing scope to simulate rank-local offload/mutation risk.
    hook_handle = scopes[0].register_forward_pre_hook(lambda _m, args: args)

    def run(rank: int, tp: _TwoRankTPCollective):
        cache = caches[rank]
        named = [("a", scopes[rank][0]), ("b", scopes[rank][1])]
        with torch.no_grad():
            cache.prepare(x)
            for name, lin in named:
                cache.project(name, lin, x, lambda n=name, m=lin: tp.record_compute(rank, n, m(x)))
            tp.traces[rank].clear()

            cache.prepare(x)
            cache.prepare_batch_vote(named, x, scope=scopes[rank])
            out_a = cache.project("a", named[0][1], x, lambda: tp.record_compute(rank, "a", named[0][1](x)))
            # Mutate "b" mid-step on rank 0 only.
            if rank == 0:
                named[1][1].weight.add_(0.25)
            out_b = cache.project("b", named[1][1], x, lambda: tp.record_compute(rank, "b", named[1][1](x)))
            return out_a, out_b

    try:
        (a0, b0), (a1, b1), tp = _run_two_ranks(monkeypatch, run)
    finally:
        hook_handle.remove()

    # Scoped hook kept per-layer voting active on both ranks so mid-step invalidation stayed aligned.
    assert (
        tp.traces[0]
        == tp.traces[1]
        == [
            ("all_reduce", (2,)),
            ("all_reduce", (1,)),
            ("all_reduce", (1,)),
            ("compute", "b"),
        ]
    )
    assert torch.equal(a0, a1)
    assert torch.equal(b0, b1)
    assert torch.equal(b0, scopes[0][1](x) + scopes[1][1](x))


@pytest.mark.parametrize("invalidation", ["weight_mutation", "autocast_toggle"])
def test_batch_vote_mid_step_invalidation_raises_without_unmatched_collective(monkeypatch, mocker, invalidation):
    import vllm.distributed

    cache = ExactProjectionCache()
    linear = torch.nn.Linear(4, 4)
    x = torch.randn(2, 4)
    with torch.no_grad():
        cache.prepare(x)
        cache.project("a", linear, x, lambda: linear(x))

        # TP1 must be a no-op without calling get_tp_group().
        get_tp = mocker.Mock(side_effect=AssertionError("must not query tp_group at TP1"))
        monkeypatch.setattr(vllm.distributed, "get_tp_group", get_tp)
        cache.prepare_batch_vote([("a", linear)], x)

        # TP2 unanimous batch hit followed by illegal mid-step invalidation must raise
        # immediately rather than issuing an unmatched per-layer all_reduce.
        votes = mocker.Mock(return_value=torch.tensor([2], dtype=torch.int32))
        monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
        monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))
        cache.prepare(x)
        cache.prepare_batch_vote([("a", linear)], x)
        assert votes.call_count == 1

        if invalidation == "weight_mutation":
            linear.weight.add_(0.5)
            with pytest.raises(RuntimeError, match="invalidated mid-step"):
                cache.project("a", linear, x, lambda: linear(x))
        else:
            with torch.autocast("cpu", dtype=torch.bfloat16, enabled=True):
                with pytest.raises(RuntimeError, match="invalidated mid-step"):
                    cache.project("a", linear, x, lambda: linear(x))
        assert votes.call_count == 1
