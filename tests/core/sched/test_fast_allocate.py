# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The decode allocate_slots fast path returns exactly what the full path returns."""

import pytest
import torch
from vllm.sampling_params import SamplingParams
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager, MambaManager, SlidingWindowManager
from vllm.v1.kv_cache_interface import AttentionSpec, KVCacheConfig, KVCacheGroup, MambaSpec
from vllm.v1.request import Request, RequestStatus

from vllm_omni.core.sched.fast_allocate import install_decode_allocate_fast_path

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

BLOCK = 16


def _manager(num_blocks=40, enable_caching=False, groups=1, *, extra=None):
    # Upstream #61452 retired spec-registry manager selection: each group now
    # carries its manager via FullAttentionManager.layer_config, so no
    # registration step is needed before construction.
    spec = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16)
    layers = [FullAttentionManager.layer_config(spec)] * groups
    if extra is not None:
        layers.append(extra)
    config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroup(
                dict.fromkeys([f"layer{g}"], layer.spec),
                layer.manager_config,
                layer.spec.block_size,
                layer.spec.dcp_sharded,
            )
            for g, layer in enumerate(layers)
        ],
    )
    return KVCacheManager(
        config, max_model_len=256, scheduler_block_size=BLOCK, hash_block_size=BLOCK, enable_caching=enable_caching
    )


def _request(rid, prompt_len):
    req = Request(rid, list(range(prompt_len)), SamplingParams(max_tokens=200), None)
    return req


def _ids(blocks):
    return None if blocks is None else blocks.get_block_ids()


@pytest.mark.parametrize("skip_zeroing_group_ids", [(), (0,)])
@pytest.mark.parametrize("groups", [1, 2])
def test_fast_path_matches_full_allocation_through_block_boundaries(skip_zeroing_group_ids, groups):
    ref, fast = _manager(groups=groups), _manager(groups=groups)
    assert install_decode_allocate_fast_path(fast)
    reqs = {name: (_request("a", 13), _request("a", 13)) for name in ("a",)}
    reqs["b"] = (_request("b", 30), _request("b", 30))
    for r_ref, r_fast in reqs.values():
        assert _ids(ref.allocate_slots(r_ref, r_ref.num_tokens, skip_zeroing_group_ids=skip_zeroing_group_ids)) == _ids(
            fast.allocate_slots(r_fast, r_fast.num_tokens, skip_zeroing_group_ids=skip_zeroing_group_ids)
        )
        for r in (r_ref, r_fast):
            r.status = RequestStatus.RUNNING
            r.num_computed_tokens = r.num_tokens
    for step in range(60):
        for r_ref, r_fast in reqs.values():
            lookahead = 3 if step % 7 == 0 else 0
            a = ref.allocate_slots(
                r_ref, 1, num_lookahead_tokens=lookahead, skip_zeroing_group_ids=skip_zeroing_group_ids
            )
            b = fast.allocate_slots(
                r_fast, 1, num_lookahead_tokens=lookahead, skip_zeroing_group_ids=skip_zeroing_group_ids
            )
            assert _ids(a) == _ids(b), step
            for r in (r_ref, r_fast):
                r.num_computed_tokens += 1
            assert ref.block_pool.get_num_free_blocks() == fast.block_pool.get_num_free_blocks()
    # Reservation larger than the free pool refuses even a request that needs no block.
    r_ref, r_fast = reqs["a"]
    reserve = ref.block_pool.get_num_free_blocks() + 1
    assert ref.allocate_slots(r_ref, 1, reserved_blocks=reserve) is None
    assert fast.allocate_slots(r_fast, 1, reserved_blocks=reserve) is None


def test_fast_path_only_installs_where_it_is_exact():
    assert not install_decode_allocate_fast_path(_manager(enable_caching=True))
    spec = AttentionSpec(block_size=BLOCK, num_kv_heads=1, head_size=8, dtype=torch.float16)
    sliding = SlidingWindowManager.layer_config(spec, sliding_window=2 * BLOCK)
    assert not install_decode_allocate_fast_path(_manager(extra=sliding))


@pytest.mark.parametrize("has_scheduled", [True, False])
@pytest.mark.parametrize("status", [RequestStatus.WAITING, RequestStatus.RUNNING])
def test_full_sequence_admission_and_step_have_distinct_limits(status, has_scheduled):
    ref, fast = _manager(num_blocks=6), _manager(num_blocks=6)
    assert install_decode_allocate_fast_path(fast)
    request = _request("chunk", BLOCK)
    for manager in (ref, fast):
        manager.watermark_blocks = 1
        assert manager.allocate_slots(request, BLOCK) is not None
    request.status = status
    request.num_computed_tokens = BLOCK - 1
    free = ref.block_pool.get_num_free_blocks()
    for reserve in (free + 1, free, free - 1, -1):
        kwargs = dict(full_sequence_must_fit=True, reserved_blocks=reserve, has_scheduled_reqs=has_scheduled)
        assert _ids(fast.allocate_slots(request, 1, **kwargs)) == _ids(ref.allocate_slots(request, 1, **kwargs))
    for manager in (ref, fast):
        with pytest.raises(ValueError, match="num_new_tokens"):
            manager.allocate_slots(request, 0, full_sequence_must_fit=True)
        assert (
            manager.allocate_slots(
                request, 1, num_lookahead_tokens=1, full_sequence_must_fit=True, reserved_blocks=free
            )
            is None
        )
    request._all_token_ids.extend(range(6 * BLOCK))
    for manager in (ref, fast):
        assert manager.allocate_slots(request, 1, full_sequence_must_fit=True) is None


def test_full_sequence_clamps_both_lengths_before_fast_dispatch(monkeypatch):
    ref, fast = _manager(), _manager()
    request = _request("clamped", ref.max_model_len + BLOCK)
    for manager in (ref, fast):
        assert manager.allocate_slots(request, request.num_tokens) is not None
    assert install_decode_allocate_fast_path(fast)
    request.num_computed_tokens = request.num_tokens
    checked = []
    stock = fast.coordinator.get_num_blocks_to_allocate

    def count_checks(*args, **kwargs):
        checked.append(kwargs["num_tokens"])
        return stock(*args, **kwargs)

    monkeypatch.setattr(fast.coordinator, "get_num_blocks_to_allocate", count_checks)
    for new, lookahead in ((1, BLOCK), (1, -1), (-1, 0)):
        args = dict(num_lookahead_tokens=lookahead, full_sequence_must_fit=True)
        assert _ids(fast.allocate_slots(request, new, **args)) == _ids(ref.allocate_slots(request, new, **args))
        assert fast.get_block_ids(request.request_id) == ref.get_block_ids(request.request_id)
        assert fast.block_pool.get_num_free_blocks() == ref.block_pool.get_num_free_blocks()
        if new > 0:
            assert not checked
    assert checked == [fast.max_model_len, fast.max_model_len - 1]


def test_full_sequence_hybrid_skips_and_pending_copy_on_write():
    spec = MambaSpec(block_size=BLOCK, shapes=((8,),), dtypes=(torch.float32,))
    layer = MambaManager.layer_config(spec)
    ref, fast = _manager(extra=layer), _manager(extra=layer)
    assert install_decode_allocate_fast_path(fast)
    request = _request("hybrid", BLOCK + 2)
    for manager in (ref, fast):
        assert manager.allocate_slots(request, BLOCK + 2) is not None
    request.num_computed_tokens = BLOCK + 1
    for in_flight in (1, 0, 0):
        request.num_in_flight_tokens = in_flight
        assert _ids(fast.allocate_slots(request, 1, full_sequence_must_fit=True)) == _ids(
            ref.allocate_slots(request, 1, full_sequence_must_fit=True)
        )
        assert fast.get_block_ids(request.request_id) == ref.get_block_ids(request.request_id)
        assert fast.block_pool.get_num_free_blocks() == ref.block_pool.get_num_free_blocks()
    for manager in (ref, fast):
        group = manager.coordinator.single_type_managers[0]
        group._partial_hit_reqs[request.request_id] = (1, group.req_to_blocks[request.request_id][1])
    assert _ids(fast.allocate_slots(request, 1, full_sequence_must_fit=True)) == _ids(
        ref.allocate_slots(request, 1, full_sequence_must_fit=True)
    )
    assert fast.get_block_ids(request.request_id) == ref.get_block_ids(request.request_id)


@pytest.mark.parametrize("skip_zeroing_group_ids", [(), (0,)])
def test_external_load_blocks_preserve_zeroing_policy(skip_zeroing_group_ids):
    manager = _manager()
    assert install_decode_allocate_fast_path(manager)
    group = manager.coordinator.single_type_managers[0]
    # Enable allocation recording to observe the upstream async-load policy.
    group._record_new_block_ids = True
    request = _request("external", 32)
    blocks = manager.allocate_slots(
        request,
        0,
        num_external_computed_tokens=32,
        delay_cache_blocks=True,
        skip_zeroing_group_ids=skip_zeroing_group_ids,
    )
    assert blocks is not None
    external_ids = [block.block_id for block in group.req_to_blocks[request.request_id]]
    assert len(external_ids) == 2
    assert group.take_new_block_ids() == ([] if skip_zeroing_group_ids else external_ids)


def test_empty_computed_blocks_hits_fast_path(monkeypatch):
    ref, fast = _manager(), _manager()
    assert install_decode_allocate_fast_path(fast)
    request = _request("resumable-empty", 10)
    for manager in (ref, fast):
        assert manager.allocate_slots(request, 10, full_sequence_must_fit=True) is not None
    request.num_computed_tokens = 10
    request.status = RequestStatus.WAITING
    request._all_token_ids.extend([1, 2, 3, 4])
    request.num_prompt_tokens = len(request._all_token_ids)

    calls = 0

    def fail_if_called(*args, **kwargs):
        nonlocal calls
        calls += 1
        raise AssertionError("fast path should handle empty_kv_cache_blocks without fallback")

    monkeypatch.setattr(fast.coordinator, "get_num_blocks_to_allocate", fail_if_called)
    got = fast.allocate_slots(
        request,
        4,
        num_new_computed_tokens=0,
        new_computed_blocks=fast.empty_kv_cache_blocks,
        full_sequence_must_fit=True,
        has_scheduled_reqs=True,
    )
    exp = ref.allocate_slots(
        request,
        4,
        num_new_computed_tokens=0,
        new_computed_blocks=ref.empty_kv_cache_blocks,
        full_sequence_must_fit=True,
        has_scheduled_reqs=True,
    )
    assert calls == 0
    assert _ids(got) == _ids(exp)
    assert fast.get_block_ids(request.request_id) == ref.get_block_ids(request.request_id)
    assert fast.block_pool.get_num_free_blocks() == ref.block_pool.get_num_free_blocks()


def test_fast_allocate_handles_num_decode_step_tokens_and_unknown_kwargs() -> None:
    base = _manager(num_blocks=6)
    fallback_calls: list[int] = []

    class _DecodeStepAwareKVCacheManager(KVCacheManager):
        def allocate_slots(
            self,
            request,
            num_new_tokens,
            num_new_computed_tokens=0,
            new_computed_blocks=None,
            num_lookahead_tokens=0,
            num_external_computed_tokens=0,
            delay_cache_blocks=False,
            num_encoder_tokens=0,
            full_sequence_must_fit=False,
            reserved_blocks=0,
            has_scheduled_reqs=True,
            skip_zeroing_group_ids=(),
            num_decode_step_tokens=0,
        ):
            fallback_calls.append(num_decode_step_tokens)
            if num_decode_step_tokens > 0 and full_sequence_must_fit:
                return None
            return super().allocate_slots(
                request,
                num_new_tokens,
                num_new_computed_tokens=num_new_computed_tokens,
                new_computed_blocks=new_computed_blocks,
                num_lookahead_tokens=num_lookahead_tokens,
                num_external_computed_tokens=num_external_computed_tokens,
                delay_cache_blocks=delay_cache_blocks,
                num_encoder_tokens=num_encoder_tokens,
                full_sequence_must_fit=full_sequence_must_fit,
                reserved_blocks=reserved_blocks,
                has_scheduled_reqs=has_scheduled_reqs,
                skip_zeroing_group_ids=skip_zeroing_group_ids,
            )

    mgr = _DecodeStepAwareKVCacheManager(
        base.kv_cache_config, max_model_len=256, scheduler_block_size=BLOCK, hash_block_size=BLOCK, enable_caching=False
    )
    req = _request("r1", BLOCK)
    assert mgr.allocate_slots(req, BLOCK) is not None
    fallback_calls.clear()
    assert install_decode_allocate_fast_path(mgr) is True
    req.status = RequestStatus.RUNNING
    req.num_computed_tokens = BLOCK - 1
    free = mgr.block_pool.get_num_free_blocks()
    assert (
        mgr.allocate_slots(req, 1, full_sequence_must_fit=True, reserved_blocks=free, num_decode_step_tokens=1) is None
    )
    assert fallback_calls == [1]
    with pytest.raises(TypeError, match="unknown_option"):
        mgr.allocate_slots(req, 1, unknown_option=True)  # type: ignore[call-arg]
