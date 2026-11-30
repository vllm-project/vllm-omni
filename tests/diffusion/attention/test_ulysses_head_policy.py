# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selection and fallback on supported diffusion layouts."""

from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel.head_overlap.head_candidates import candidates, eligible
from vllm_omni.diffusion.attention.parallel.head_overlap.head_policy import candidate_index, choose

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


def test_dense_video_eligibility():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, VideoTokenLayout
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    grid = (9, 30, 52)
    rows = 14040
    layout = VideoTokenLayout(prefix_len=0, latent_grid=grid, used_len=rows)
    md = AttentionMetadata(video_layout=layout, extra={"vsa_dit_seq_shape": grid})
    assert eligible(kernel, md, rows)
    assert eligible(kernel, AttentionMetadata(), rows)
    assert not eligible(kernel, md, rows + 4)
    for unsupported in (
        replace(md, attn_mask=torch.ones(1, rows, dtype=torch.bool)),
        replace(md, extra={**md.extra, "kv_cache_dtype": "fp8"}),
        replace(md, extra={"vsa_dit_seq_shape": (9, 30, 51)}),
        replace(md, video_layout=replace(layout, prefix_len=1)),
        replace(md, video_layout=replace(layout, used_len=rows - 1)),
    ):
        assert not eligible(kernel, unsupported, rows)
    owner.causal = True
    assert not eligible(kernel, md, rows)
    owner.causal = False
    owner.effective_attention = lambda: (None, None, None)
    assert not eligible(kernel, md, rows)


def test_candidate_selection_and_fallback():
    assert choose([[100] * 10, [97] * 10]) == 0
    assert choose([[100] * 10, [90] * 10]) == 1
    assert choose([[100] * 5, [80] * 5]) == 0
    for count in range(2, 10):
        for cycle in range(6):
            assert sorted(candidate_index(cycle * count + i, count) for i in range(count)) == list(range(count))
    for heads in range(2, 33):
        choices = candidates(heads, 9216, 132)
        assert len(choices) == heads // 2
        assert all(len(p) == 2 and 0 < p[0] <= p[1] and sum(p) == heads for p in choices)
    assert candidates(8, 512, 132) == ()
    assert candidates(64, 9216, 132) == ()
    assert candidates(16, 9216, 132)[:2] == ((5, 11), (7, 9))


def test_short_trial_requires_three_consistent_gains():
    assert choose([[100] * 3, [80] * 3], minimum=3) == 1
    assert choose([[100] * 2, [80] * 2], minimum=3) == 0
    assert choose([[100] * 3, [80, 80, 105]], minimum=3) == 0
    assert choose([[100] * 3, [96] * 3], minimum=3) == 0


def test_packed_padding_preserves_document_contract():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    cu = torch.tensor([0, 239, 256], dtype=torch.int32)
    padding = PackedPaddingMetadata(239, 239, cu[:2], cu[:2])
    extra = dict(cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=239, max_seqlen_k=239)
    md = AttentionMetadata(packed_padding=padding, extra=extra)
    assert eligible(kernel, md, 256)
    assert eligible(kernel, replace(md, extra={**extra, "laser_input_scale": 8}), 256)
    for wrong in (
        replace(md, packed_padding=replace(padding, kv_length=238)),
        replace(md, packed_padding=replace(padding, cu_seqlens_q=cu[:2].clone())),
        replace(md, extra={**extra, "max_seqlen_q": 256}),
        replace(md, extra={**extra, "cu_seqlens_k": cu.to(torch.int64)}),
        replace(md, extra={**extra, "cu_seqlens_q": torch.tensor([0, 100, 239, 256], dtype=torch.int32)}),
        replace(md, extra={**extra, "minimax_h3_reference_kv_post_parallel": object()}),
        replace(md, extra={**extra, "gate_compress": torch.ones(1)}),
        replace(md, extra={**extra, "kv_cache_dtype": "fp8"}),
        replace(md, attn_mask=torch.ones(1, 256, dtype=torch.bool)),
        replace(md, joint_key=torch.ones(1, 4, 2, 128)),
    ):
        assert not eligible(kernel, wrong, 256)


def group_signature(prefix=4055):
    def spec(rows):
        return (1, rows, 32, 128), (0, 4096, 128, 1), "torch.bfloat16", "cuda"

    return 2, (spec(4608),) * 3, (spec(0), spec(prefix), spec(prefix)), "front", None, 128**-0.5, True, None


@pytest.mark.parametrize("peer_matches", [False, True])
def test_inline_group_confirms_actual_kv_before_sampling(monkeypatch, peer_matches):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    names = tuple(str(i) for i in range(32))
    policy.layer_group = hp.layout_family(group_signature()), names
    policy.begin_request()
    policy.component_key = "changed-prompt"
    current = group_signature(4074)
    trial = hp.Trial((5, 11), signature=current, alternatives=((7, 9),))
    policy.discovered[current] = trial
    policy.discovery = [("0", current)]
    policy.probe_name = "0"
    prepares = []
    monkeypatch.setattr(hp.dist, "get_world_size", lambda group: 2)

    def gather(peers, proposal, group):
        assert proposal[0] == current  # Current prompt, not the warmup length.
        peers[:] = [proposal, proposal if peer_matches else None]

    def prepare(key, value):
        prepares.append(key)
        value.plan = object()
        value.timers = [None] * 27
        policy.pending.add(key)

    monkeypatch.setattr(hp.dist, "all_gather_object", gather)
    monkeypatch.setattr(policy, "_prepare_trial", prepare)
    policy._probe_group("0")
    assert policy.probe_name is None
    if peer_matches:
        assert prepares == [current] and policy.discovery is None
        assert tuple(policy.routes) == names and len(policy.slots) == 27
        assert "0" not in policy.slots and trial.selected is None
        group = policy.layer_group
        policy.begin_request()
        assert policy.layer_group is group and policy.layouts[current] is trial and not policy.slots
    else:
        assert not prepares and not policy.routes and policy.discovery == [("0", current)]


def test_ineligible_first_visit_still_participates_in_group_confirmation(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    policy.layer_group = hp.layout_family(group_signature()), ("0", "1")
    policy.discovery = []
    calls = []
    monkeypatch.setattr(hp.dist, "get_world_size", lambda group: 2)

    def gather(peers, proposal, group):
        calls.append(proposal)
        peers[:] = [None, (group_signature(), (5, 11), (), ("0", "1"))]

    monkeypatch.setattr(hp.dist, "all_gather_object", gather)
    monkeypatch.setattr(policy, "_prepare_trial", lambda *args: pytest.fail("Unagreed layout must stay native"))
    policy._probe_group("0")
    assert calls == [None] and policy.discovery == [] and not policy.routes


def test_all_pairs_fit_one_component_and_commit_on_the_next(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hp, "kwargs_signature", lambda inputs: "shape")
    policy = hp.HeadPolicy(None, 132)
    policy.begin_request()
    trial = hp.Trial((5, 11), timers=[None] * (hp._ROTATIONS * 9))
    policy.layouts["layout"] = trial
    policy.pending.add("layout")
    policy.component_layouts["shape"] = ("layout",)
    policy.visits["shape"] = {str(i): trial for i in range(32)}
    monkeypatch.setattr(policy, "resolve_pending", lambda **kwargs: None)
    policy.begin_component(None, (), {})
    assert "0" not in policy.slots  # A real, untimed native lead call.
    assert len(policy.slots) == trial.seen == 27
    assert tuple(policy.slots) == tuple(str(i) for i in range(5, 32))
    for cycle in range(3):
        assert sorted(hp.candidate_index(i, 9) for i in range(cycle * 9, (cycle + 1) * 9)) == list(range(9))
    policy.finish_component(None, (), None)
    assert trial.commit_at == policy.step + 1


@pytest.mark.parametrize("layers,timers,first", [(32, 15, 17), (50, 45, 5), (50, 24, 26), (3, 9, 1)])
def test_unused_layers_supply_launch_lead_without_extra_calls(layers, timers, first):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    trial = hp.Trial((1, 7), timers=[None] * timers)
    policy.pending.add("layout")
    policy.routes = {str(i): trial for i in range(layers)}
    policy._assign_slots()
    assert tuple(policy.slots) == tuple(str(i) for i in range(first, min(layers, first + timers)))
    assert tuple(policy.slots.values()) == tuple(range(min(timers, layers - first)))
    previous = trial.seen
    policy._assign_slots()
    assert trial.seen == min(timers, previous + layers)


def test_mismatched_layer_order_skips_collective_preparation(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(head_policy.dist, "get_world_size", lambda group: 2)

    def gather(peers, local, group):
        peers[:] = [local, list(reversed(local))]

    monkeypatch.setattr(head_policy.dist, "all_gather_object", gather)
    policy = head_policy.HeadPolicy(None, 120)
    policy.component_key = "shape"
    policy.discovered["layout"] = head_policy.Trial((3, 5), example=("cuda", "pg"))
    policy.discovery = [("first", "layout"), ("second", "layout")]
    policy.finish_component(None, (), None)
    assert policy.visits["shape"] == {}
    assert not policy.layouts and not policy.pending and not policy.discovered


@pytest.mark.parametrize("failure,recoverable", [(MemoryError("allocation"), True), (ValueError("bad layout"), False)])
def test_prepare_local_votes_before_rendezvous(monkeypatch, failure, recoverable):
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap as ce

    def prepare():
        raise failure

    def gather(peers, local, group):
        peers[:] = [None, local]

    monkeypatch.setattr(ce.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ce.dist, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match=str(failure)) as caught:
        ce.prepare_local(prepare, object())
    assert isinstance(caught.value, ce.PreparationError) is recoverable


def make_trial(hp, *, ready=True):
    key = (2, (((1, 4608, 32, 128),),))
    plans = tuple(SimpleNamespace(widths=w) for w in ((5, 11), (7, 9)))
    count = hp._ROTATIONS * 3
    trial = hp.Trial((5, 11), plan=plans[0], plans=plans, timers=[None] * count, seen=count, commit_at=6)
    state = {"ready": ready, "syncs": 0}

    def synchronize():
        state["syncs"] += 1
        state["ready"] = True

    end = SimpleNamespace(query=lambda: state["ready"], synchronize=synchronize)
    for i in range(count):
        cost = (100, 70, 80)[hp.candidate_index(i, 3)]
        trial.observations[i] = (SimpleNamespace(elapsed_time=lambda _, c=cost: c / 1000), end, True)
    return key, trial, state


@pytest.mark.parametrize("peer_cost,expected", [(75, (5, 11)), (110, (7, 9))])
def test_async_max_commits_at_same_boundary(monkeypatch, peer_cost, expected):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, state = make_trial(hp, ready=False)
    policy.layouts[key] = trial
    policy.pending.add(key)
    calls = []
    waits = []

    def reduce(tensor, op, group, async_op):
        assert async_op and op == hp.dist.ReduceOp.MAX
        calls.append(tensor.clone())
        peer = torch.tensor([(100, peer_cost, 85)[hp.candidate_index(i, 3)] for i in range(len(tensor))])
        tensor.copy_(torch.maximum(tensor, peer))
        return SimpleNamespace(wait=lambda: waits.append(1))

    monkeypatch.setattr(hp.dist, "all_reduce", reduce)
    monkeypatch.setattr(hp.dist, "all_gather_object", lambda *a, **kw: pytest.fail("No per-step object gather"))
    policy.step = 4
    policy.resolve_pending()
    assert not calls and state["syncs"] == 0
    state["ready"] = True
    policy.resolve_pending()
    assert len(calls) == 1 and not waits and trial.selected is None
    policy.step = 5
    policy.resolve_pending(commit=True)
    assert len(calls) == 1 and not waits and trial.selected is None
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert trial.selected and trial.widths == expected
    assert len(waits) == 1 and not policy.pending and not trial.timers and not trial.observations
    policy.resolve_pending(commit=True)
    assert len(calls) == len(waits) == 1


def test_late_rank_waits_only_at_fixed_commit(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, state = make_trial(hp, ready=False)
    policy.layouts[key] = trial
    policy.pending.add(key)
    calls = []
    monkeypatch.setattr(hp.dist, "all_reduce", lambda *a, **kw: calls.append(1) or SimpleNamespace(wait=lambda: None))
    for step in (4, 5):
        policy.step = step
        policy.resolve_pending(commit=True)
        assert not calls and state["syncs"] == 0
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert state["syncs"] == 1 and calls == [1] and trial.selected


def test_next_request_keeps_agreed_choice_without_sampling(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    policy.layouts[key] = trial
    policy.pending.add(key)
    resources = policy.prepared = object()
    allocation = object()
    workspace = policy.workspace = SimpleNamespace(alloc=allocation)
    for plan in trial.plans:
        plan.alloc = allocation
    waits = []
    monkeypatch.setattr(hp.dist, "all_reduce", lambda *a, **kw: SimpleNamespace(wait=lambda: waits.append(1)))
    policy.end_request()
    assert waits == [1] and trial.selected is True
    policy.begin_request()
    assert policy.layouts[key] is trial and not policy.pending and policy.step == 0
    assert not trial.timers and not trial.plans and trial.valid_rotations == 3
    assert policy.prepared is resources and policy.workspace is workspace


def test_missing_visits_fall_back(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    for i in range(0, len(trial.timers), 3):
        trial.observations.pop(i)
    policy.layouts[key] = trial
    policy.pending.add(key)
    monkeypatch.setattr(hp.dist, "all_reduce", lambda *a, **kw: SimpleNamespace(wait=lambda: None))
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert trial.selected is None and trial.retries == 1 and key in policy.pending
    _, fresh, _ = make_trial(hp)
    trial.observations = {i: obs for i, obs in fresh.observations.items() if i % 3}
    trial.commit_at = policy.step = 7
    policy.resolve_pending(commit=True)
    assert trial.selected is False and trial.plan is None and trial.widths == (16,)
    policy.begin_request()
    assert trial.selected is None and trial.plan is trial.plans[0] and key in policy.pending


def test_workspace_growth_retires_old_routes_and_prepared_views():
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    old_allocation, allocation = object(), object()
    old = hp.Trial((1, 7), plan=SimpleNamespace(alloc=old_allocation), selected=True)
    current = hp.Trial((3, 5), plan=SimpleNamespace(alloc=allocation), selected=True)
    policy.workspace = SimpleNamespace(alloc=allocation)
    policy.layouts = {"old": old, "current": current}
    policy.component_layouts = {"old_component": ("old",), "current_component": ("current",)}
    current_routes = {"self": current}
    policy.visits = {"old_component": {"self": old}, "current_component": current_routes}
    policy.prepared = ("old", (old.plan,), ())
    policy.routes = policy.visits["old_component"]
    policy.begin_request()
    assert policy.layouts == {"current": current}
    assert policy.component_layouts == {"current_component": ("current",)}
    assert policy.visits == {"current_component": current_routes}
    assert current_routes == {"self": current} and not policy.routes
    assert policy.prepared is None


def test_partial_layout_trial_resumes_on_later_real_request(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    trial.commit_at, trial.seen = None, 3
    trial.observations = {index: trial.observations[index] for index in range(3)}
    policy.layouts[key] = trial
    policy.pending.add(key)
    policy.component_layouts["shape"] = (key,)
    policy.visits["shape"] = {str(index): trial for index in range(6)}
    monkeypatch.setattr(hp.dist, "all_reduce", lambda *a, **kw: pytest.fail("Incomplete trial submits no report"))
    policy.end_request()
    assert len(trial.observations) == 3 and trial.seen == 3
    policy.begin_request()
    monkeypatch.setattr(hp, "kwargs_signature", lambda inputs: "shape")
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    policy.begin_component(None, (), {})
    assert list(policy.slots.values()) == list(range(3, 9))
    assert trial.seen == 9 and len(trial.observations) == 3


def test_joint_prefill_keeps_piecewise_semantics_in_eligibility():
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
    from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionBackend

    owner = SimpleNamespace(causal=False, effective_attention=lambda: (None, FlashAttentionBackend, None))
    kernel = MethodType(lambda self: None, owner)
    joint = torch.ones(1, 3, 8, 16)
    md = AttentionMetadata(joint_query=joint, joint_key=joint, joint_value=joint, full_attn_spans=[[(0, 3), (3, 11)]])
    assert eligible(kernel, md, 8)
    assert eligible(kernel, replace(md, attn_mask=torch.ones(1, 1, 11, 11, dtype=torch.bool)), 8)
    for spans in ([[(0, 12)]], [[(0, 4), (3, 11)]], [[(-1, 3)]], [[(0, 3)], [(0, 3)]]):
        assert not eligible(kernel, replace(md, full_attn_spans=spans), 8)
    assert not eligible(kernel, replace(md, joint_query=None), 8)
