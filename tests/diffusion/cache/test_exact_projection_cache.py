# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact projection reuse without model-specific schedules or artifacts."""

import threading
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
    votes = mocker.Mock(
        side_effect=[
            torch.zeros(1 + 4 * world_size, dtype=torch.int32),
            torch.tensor([0]),
            torch.tensor([world_size]),
        ]
    )
    monkeypatch.setattr(
        vllm.distributed,
        "get_tp_group",
        lambda: SimpleNamespace(all_reduce=votes, rank_in_group=0),
    )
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
    """Lockstep 2-rank TP collective that fails immediately on schedule desync."""

    def __init__(self) -> None:
        self._barrier = threading.Barrier(2, timeout=5.0)
        self._local = threading.local()
        self._slots: list[torch.Tensor | None] = [None, None]
        self._reduced: torch.Tensor | None = None
        self.call_counts = [0, 0]

    @property
    def rank_in_group(self) -> int:
        return int(self._local.rank)

    def bind_rank(self, rank: int) -> None:
        self._local.rank = rank

    def all_reduce(self, tensor: torch.Tensor) -> torch.Tensor:
        rank = self.rank_in_group
        self._slots[rank] = tensor.detach().clone()
        self._barrier.wait()
        if rank == 0:
            t0, t1 = self._slots[0], self._slots[1]
            assert t0 is not None and t1 is not None
            if t0.shape != t1.shape or t0.dtype != t1.dtype:
                self._barrier.abort()
                raise AssertionError(f"TP collective desync: rank0=({t0.shape}, {t0.dtype}), rank1=({t1.shape}, {t1.dtype})")
            self._reduced = t0 + t1
        self._barrier.wait()
        out = self._reduced
        assert out is not None
        self.call_counts[rank] += 1
        self._barrier.wait()
        return out


def _run_two_ranks(collective: _TwoRankTPCollective, fn_rank0, fn_rank1) -> tuple[object, object]:
    results: list[object] = [None, None]
    errors: list[BaseException | None] = [None, None]

    def runner(rank: int, fn) -> None:
        collective.bind_rank(rank)
        try:
            with torch.no_grad():
                results[rank] = fn()
        except BaseException as exc:
            errors[rank] = exc
            collective._barrier.abort()

    t0 = threading.Thread(target=runner, args=(0, fn_rank0))
    t1 = threading.Thread(target=runner, args=(1, fn_rank1))
    t0.start()
    t1.start()
    t0.join(timeout=10.0)
    t1.join(timeout=10.0)
    assert not t0.is_alive() and not t1.is_alive(), "TP rank threads timed out (possible deadlock)"
    for err in errors:
        if err is not None:
            raise err
    return results[0], results[1]


def test_tp_two_rank_step_vote_skips_per_block_all_reduce_syncs(monkeypatch):
    import vllm.distributed

    collective = _TwoRankTPCollective()
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: collective)

    caches = [ExactProjectionCache(), ExactProjectionCache()]
    blocks_by_rank = [[torch.nn.Linear(4, 8) for _ in range(4)] for _ in range(2)]
    x = torch.ones(1, 4)
    baselines = [blocks_by_rank[0][i](x) + blocks_by_rank[1][i](x) for i in range(4)]

    def run_step(rank: int, expect_cached: bool) -> list[torch.Tensor]:
        cache = caches[rank]
        blocks = blocks_by_rank[rank]
        cache.prepare(x)
        outs = []
        for i, blk in enumerate(blocks):
            def compute(b=blk, idx=i):
                assert not expect_cached, f"rank {rank} recomputed block {idx} on warm step"
                return collective.all_reduce(b(x))

            outs.append(cache.project(f"b{i}", blk, x, compute))
        return outs

    # Step 1 (cold): 1 vote + 1 compute all_reduce per block on each rank.
    r0_s1, r1_s1 = _run_two_ranks(collective, lambda: run_step(0, False), lambda: run_step(1, False))
    assert collective.call_counts == [9, 9]  # 1 prepare + 4*(1 vote + 1 compute)
    for exp, a0, a1 in zip(baselines, r0_s1, r1_s1, strict=True):
        assert torch.equal(a0, exp) and torch.equal(a1, exp)

    # Step 2 (warm): exactly 1 all_reduce in prepare(), zero collectives across all 4 blocks!
    collective.call_counts = [0, 0]
    r0_s2, r1_s2 = _run_two_ranks(collective, lambda: run_step(0, True), lambda: run_step(1, True))
    assert collective.call_counts == [1, 1]
    assert [c.hits for c in caches] == [4, 4]
    for exp, a0, a1 in zip(baselines, r0_s2, r1_s2, strict=True):
        assert torch.equal(a0, exp) and torch.equal(a1, exp)


def test_tp_two_rank_asymmetric_cache_states_complete_with_baseline_output(monkeypatch):
    import vllm.distributed

    collective = _TwoRankTPCollective()
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: collective)

    x = torch.randn(1, 4)

    def make_blocks():
        return [torch.nn.Linear(4, 8) for _ in range(3)]

    def baseline(blocks0, blocks1):
        return [b0(x) + b1(x) for b0, b1 in zip(blocks0, blocks1, strict=True)]

    def run_blocks(cache: ExactProjectionCache, blocks: list[torch.nn.Linear], indices=(0, 1, 2)):
        outs = []
        for i in indices:
            outs.append(cache.project(f"b{i}", blocks[i], x, lambda b=blocks[i]: collective.all_reduce(b(x))))
        return outs

    with torch.no_grad():
        # (a) Asymmetric entry: rank 0 warm, rank 1 cleared/empty before prepare().
        blocks0, blocks1 = make_blocks(), make_blocks()
        caches = [ExactProjectionCache(), ExactProjectionCache()]
        exp = baseline(blocks0, blocks1)
        _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        caches[1].clear()
        collective.call_counts = [0, 0]
        r0, r1 = _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        assert collective.call_counts[0] == collective.call_counts[1] == 7  # 1 prepare + 3*(vote+compute)
        for e, a0, a1 in zip(exp, r0, r1, strict=True):
            assert torch.equal(a0, e) and torch.equal(a1, e)

        # Next symmetric step must re-enable the 1-collective step fast path.
        collective.call_counts = [0, 0]
        r0, r1 = _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        assert collective.call_counts == [1, 1]
        for e, a0, a1 in zip(exp, r0, r1, strict=True):
            assert torch.equal(a0, e) and torch.equal(a1, e)

        # (b) Asymmetric partial keyset (rank 1 tight max_bytes only caches b0).
        entry_bytes = blocks1[0](x).numel() * blocks1[0](x).element_size()
        caches = [ExactProjectionCache(), ExactProjectionCache(max_bytes=entry_bytes)]
        _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        assert len(caches[0]._step_entries) == 1 and len(caches[1]._step_entries) == 1
        assert len(next(iter(caches[0]._step_entries.values()))) == 3
        assert len(next(iter(caches[1]._step_entries.values()))) == 1
        collective.call_counts = [0, 0]
        r0, r1 = _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        # prepare disagrees on keyset hash -> fallback: b0 hits cleanly, b1/b2 recompute cleanly.
        assert collective.call_counts == [6, 6]  # 1 prepare + 1 vote (b0 hit) + 2*(vote+compute)
        for e, a0, a1 in zip(exp, r0, r1, strict=True):
            assert torch.equal(a0, e) and torch.equal(a1, e)

        # (c) Asymmetric rank-local weight mutation before prepare().
        caches = [ExactProjectionCache(), ExactProjectionCache()]
        _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        blocks1[1].weight.add_(0.5)
        exp_mut = baseline(blocks0, blocks1)
        r0, r1 = _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
        )
        for e, a0, a1 in zip(exp_mut, r0, r1, strict=True):
            assert torch.equal(a0, e) and torch.equal(a1, e)

        # (d) Asymmetric rank-local forward hook before prepare().
        hook = blocks1[0].register_forward_hook(lambda m, args, out: out + 1)
        try:
            exp_hook = baseline(blocks0, blocks1)
            r0, r1 = _run_two_ranks(
                collective,
                lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0))[1],
                lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1))[1],
            )
            for e, a0, a1 in zip(exp_hook, r0, r1, strict=True):
                assert torch.equal(a0, e) and torch.equal(a1, e)
        finally:
            hook.remove()

        # (e) Agreed warm subset {b0, b1} + extra uncached key b2 mid-step falls back symmetrically.
        caches = [ExactProjectionCache(), ExactProjectionCache()]
        _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0, (0, 1)))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1, (0, 1)))[1],
        )
        collective.call_counts = [0, 0]
        exp = baseline(blocks0, blocks1)
        r0, r1 = _run_two_ranks(
            collective,
            lambda: (caches[0].prepare(x), run_blocks(caches[0], blocks0, (0, 2, 1)))[1],
            lambda: (caches[1].prepare(x), run_blocks(caches[1], blocks1, (0, 2, 1)))[1],
        )
        # 1 prepare + 0 (b0 fast hit) + 2 (b2 vote+compute) + 1 (b1 per-proj fallback vote)
        assert collective.call_counts == [4, 4]
        for e, a0, a1 in zip([exp[0], exp[2], exp[1]], r0, r1, strict=True):
            assert torch.equal(a0, e) and torch.equal(a1, e)

        # (f) Warm fast-hit on b0, rank-local weight mutation mid-step, repeated b0 falls back symmetrically.
        def run_repeat_with_midstep_mutation(rank: int) -> list[torch.Tensor]:
            cache = caches[rank]
            blocks = blocks0 if rank == 0 else blocks1
            cache.prepare(x)
            first = cache.project("b0", blocks[0], x, lambda: collective.all_reduce(blocks[0](x)))
            if rank == 1:
                blocks[0].weight.add_(0.25)
            second = cache.project("b0", blocks[0], x, lambda: collective.all_reduce(blocks[0](x)))
            return [first, second]

        r0, r1 = _run_two_ranks(
            collective,
            lambda: run_repeat_with_midstep_mutation(0),
            lambda: run_repeat_with_midstep_mutation(1),
        )
        assert torch.equal(r0[0], exp[0]) and torch.equal(r1[0], exp[0])
        updated_b0 = baseline(blocks0, blocks1)[0]
        assert torch.equal(r0[1], updated_b0) and torch.equal(r1[1], updated_b0)
