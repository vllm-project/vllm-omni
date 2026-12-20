# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Exact projection reuse without model-specific schedules or artifacts."""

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


def test_prepare_batch_votes_collapses_tp_all_reduces_into_one(monkeypatch, mocker):
    import vllm.distributed

    cache = ExactProjectionCache()
    linears = [torch.nn.Linear(2, 2) for _ in range(4)]
    names = [f"block.{i}" for i in range(4)]
    x = torch.ones(1, 2)
    with torch.no_grad():
        cache.prepare(x)
        for name, lin in zip(names, linears):
            cache.project(name, lin, x, lambda lin=lin: lin(x))

        # Switch to TP=2: ranks agree on blocks 0, 2, 3 and disagree on block 1.
        monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
        votes = mocker.Mock(return_value=torch.tensor([2, 1, 2, 2], dtype=torch.int32))
        monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))

        cache.prepare_batch_votes(list(zip(names, linears)), x)
        assert votes.call_count == 1
        sent = votes.call_args.args[0]
        assert sent.dtype == torch.int32 and sent.tolist() == [1, 1, 1, 1]

        computes = [mocker.Mock(side_effect=lambda lin=lin: lin(x)) for lin in linears]
        for name, lin, comp in zip(names, linears, computes):
            out = cache.project(name, lin, x, comp)
            assert torch.equal(out, lin(x))

        # Still only 1 all_reduce total across all 4 projections; only block 1 recomputed.
        assert votes.call_count == 1
        assert [c.call_count for c in computes] == [0, 1, 0, 0]
        assert cache.hits == 3


def test_prepare_batch_votes_unvoted_key_uses_per_call_vote(monkeypatch, mocker):
    import vllm.distributed

    cache = ExactProjectionCache()
    lin_a = torch.nn.Linear(2, 2)
    lin_b = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    with torch.no_grad():
        cache.prepare(x)
        cache.project("a", lin_a, x, lambda: lin_a(x))
        cache.project("b", lin_b, x, lambda: lin_b(x))

        monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
        votes = mocker.Mock(
            side_effect=[
                torch.tensor([2], dtype=torch.int32),  # batch vote for "a"
                torch.tensor([2], dtype=torch.int32),  # per-call vote for unvoted "b"
            ]
        )
        monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))

        cache.prepare_batch_votes([("a", lin_a)], x)
        comp_a = mocker.Mock(side_effect=lambda: lin_a(x))
        assert torch.equal(cache.project("a", lin_a, x, comp_a), lin_a(x))
        assert comp_a.call_count == 0

        comp_b = mocker.Mock(side_effect=lambda: lin_b(x))
        assert torch.equal(cache.project("b", lin_b, x, comp_b), lin_b(x))
        assert comp_b.call_count == 0
        assert votes.call_count == 2


def test_prepare_batch_votes_two_rank_asymmetric_mutation_rejects_without_hang(monkeypatch):
    import threading

    import vllm.distributed

    lock = threading.Lock()
    barrier = threading.Barrier(2, timeout=2.0)
    pending: list[torch.Tensor] = []
    reduced_result: list[torch.Tensor] = []
    collective_calls = [0, 0]
    rank_tls = threading.local()

    def bounded_all_reduce(tensor: torch.Tensor) -> torch.Tensor:
        rank = rank_tls.rank
        collective_calls[rank] += 1
        with lock:
            pending.append(tensor.clone())
        if barrier.wait() == 0:
            total = pending[0] + pending[1]
            pending.clear()
            reduced_result[:] = [total]
        barrier.wait()
        return reduced_result[0].clone()

    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=bounded_all_reduce))

    x = torch.ones(1, 2)
    caches = [ExactProjectionCache(), ExactProjectionCache()]
    linears = [torch.nn.Linear(2, 2), torch.nn.Linear(2, 2)]
    linears[1].load_state_dict(linears[0].state_dict())

    with torch.no_grad():
        for cache, lin in zip(caches, linears):
            cache.prepare(x)
            # Warm both caches under TP=1 semantics by directly storing via TP=2 miss vote later
            cache._store(
                (cache._key, "a", cache._numerical_settings(x.device.type)), cache._safe_signature(lin), lin(x)
            )

    errors: list[Exception | None] = [None, None]
    outputs: list[torch.Tensor | None] = [None, None]
    post_vote_barrier = threading.Barrier(2, timeout=2.0)

    def run_rank(rank: int) -> None:
        rank_tls.rank = rank
        cache, lin = caches[rank], linears[rank]
        try:
            with torch.no_grad():
                cache.prepare_batch_votes([("a", lin)], x)
                post_vote_barrier.wait()
                if rank == 0:
                    lin.weight.add_(0.5)
                post_vote_barrier.wait()
                outputs[rank] = cache.project("a", lin, x, lambda: lin(x))
        except Exception as exc:
            errors[rank] = exc

    threads = [threading.Thread(target=run_rank, args=(r,)) for r in (0, 1)]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=3.0)
        assert not t.is_alive(), "Rank hung on an unmatched TP collective"

    # Rank 0 rejects the post-vote mutation immediately instead of entering an unmatched all_reduce.
    assert isinstance(errors[0], RuntimeError)
    assert "mutated" in str(errors[0]) or "changed after prepare_batch_votes" in str(errors[0])
    assert errors[1] is None and outputs[1] is not None
    assert collective_calls == [1, 1]


def test_prepare_batch_votes_noop_on_tp1_and_cleared_on_prepare(monkeypatch, mocker):
    import vllm.distributed

    cache = ExactProjectionCache()
    lin = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    votes = mocker.Mock(side_effect=AssertionError("must not all_reduce at TP=1"))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))
    with torch.no_grad():
        cache.prepare(x)
        cache.prepare_batch_votes([("a", lin)], x)
        assert not cache._batch_votes

        # Verify prepare() clears any stale batch votes from an earlier step.
        monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
        votes2 = mocker.Mock(return_value=torch.tensor([2], dtype=torch.int32))
        monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes2))
        cache.prepare_batch_votes([("a", lin)], x)
        assert len(cache._batch_votes) == 1
        cache.prepare(x)
        assert not cache._batch_votes


def test_prepare_batch_votes_unanimous_miss_skips_fallback_even_if_mutated(monkeypatch, mocker):
    import vllm.distributed

    cache = ExactProjectionCache()
    lin = torch.nn.Linear(2, 2)
    x = torch.ones(1, 2)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
    votes = mocker.Mock(return_value=torch.tensor([0], dtype=torch.int32))
    monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))
    with torch.no_grad():
        cache.prepare(x)
        cache.prepare_batch_votes([("a", lin)], x)
        lin.weight.add_(0.25)
        comp = mocker.Mock(side_effect=lambda: lin(x))
        assert torch.equal(cache.project("a", lin, x, comp), lin(x))
        assert comp.call_count == 1
        assert votes.call_count == 1


def test_prepare_batch_votes_hooked_layer_excluded_and_fallback_safe(monkeypatch, mocker):
    import vllm.distributed

    class _Block(torch.nn.Module):
        def __init__(self, name: str):
            super().__init__()
            self.adaln_proj = SimpleNamespace(_cache_name=name, linear=torch.nn.Linear(2, 2))
            self.add_module("linear", self.adaln_proj.linear)

    cache = ExactProjectionCache()
    blocks = [_Block(f"blocks.{i}.adaln_proj.linear") for i in range(4)]
    final_layer = _Block("final_layer.adaln_proj.linear")
    hook = blocks[2].register_forward_pre_hook(lambda m, args: None)
    x = torch.ones(1, 2)
    try:
        with torch.no_grad():
            cache.prepare(x)
            for layer in (*blocks, final_layer):
                lin = layer.adaln_proj.linear
                cache.project(layer.adaln_proj._cache_name, lin, x, lambda lin=lin: lin(x))

            monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 2)
            votes = mocker.Mock(
                side_effect=[
                    torch.tensor([2, 2, 2, 2], dtype=torch.int32),
                    torch.tensor([2], dtype=torch.int32),
                ]
            )
            monkeypatch.setattr(vllm.distributed, "get_tp_group", lambda: SimpleNamespace(all_reduce=votes))

            items = [
                (layer.adaln_proj._cache_name, layer.adaln_proj.linear)
                for layer in (*blocks, final_layer)
                if not cache._has_forward_hooks(layer)
            ]
            assert len(items) == 4
            cache.prepare_batch_votes(items, x)
            assert votes.call_count == 1
            for layer in (*blocks, final_layer):
                lin = layer.adaln_proj.linear
                comp = mocker.Mock(side_effect=lambda lin=lin: lin(x))
                assert torch.equal(cache.project(layer.adaln_proj._cache_name, lin, x, comp), lin(x))
                assert comp.call_count == 0
            assert votes.call_count == 2
    finally:
        hook.remove()
