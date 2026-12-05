# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Selection and fallback on supported diffusion layouts."""

from dataclasses import replace
from types import MethodType, SimpleNamespace

import pytest
import torch

from vllm_omni.diffusion.attention.parallel.head_overlap.head_candidates import candidates, eligible
from vllm_omni.diffusion.attention.parallel.head_overlap.head_policy import (
    candidate_index,
    choose,
    choose_pairs,
    sample_choice,
    submission_gains,
)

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
        pairs = [p for p in choices if len(p) == 2]
        triples = [p for p in choices if len(p) == 3]
        assert 1 <= len(pairs) <= 2 and len(triples) == min(2, heads // 3)
        assert len(choices) <= 4 and len(set(choices)) == len(choices)
        assert all(0 < p[0] <= p[1] and sum(p) == heads for p in choices)
        assert all(p[0] >= p[-1] for p in triples)
        assert not triples or any(p[0] == p[-1] for p in triples)
    assert candidates(8, 512, 132) == ()
    assert candidates(64, 9216, 132) == ()
    assert candidates(16, 9216, 132)[:2] == ((5, 11), (7, 9))
    assert (1, 19) in candidates(20, 32760, 132)
    assert (1, 18, 1) in candidates(20, 32760, 132)


def test_candidate_budget_keeps_native_launch_lead():
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    for layers in (32, 40, 42, 50, 56):
        cycle = 2 * hp.candidate_limit(layers)
        assert cycle * (hp._ROTATIONS + 1) <= layers
    assert hp.candidate_limit(1) == 1


def test_small_candidate_budget_keeps_both_pipeline_depths_on_wave_ties():
    from vllm_omni.diffusion.attention.parallel.head_overlap.head_candidates import estimated_waves

    asymmetric = False
    for heads in (8, 16, 20, 28, 32):
        for rows in (1024, 4096, 9216, 32760, 63232, 111600):
            choices = candidates(heads, rows, 132)
            if not choices:
                continue
            best = estimated_waves(choices[0], rows, 132)
            depths = {len(parts) for parts in choices if estimated_waves(parts, rows, 132) == best}
            if len(depths) > 1:
                assert {len(parts) for parts in choices[:2]} == depths
            assert all(estimated_waves(parts, rows, 132) >= best for parts in choices)
            asymmetric |= any(len(parts) == 3 and parts[0] > parts[-1] for parts in choices)
    assert asymmetric  # Exercise uneven edges without prescribing a winning split.


def test_each_candidate_has_an_adjacent_native_control_in_both_orders():
    for count in range(2, 6):
        size = 2 * (count - 1)
        for cycle in range(6):
            choices = [sample_choice(cycle * size + i, count) for i in range(size)]
            assert sorted(value for value in choices if value) == list(range(1, count))
            for i in range(0, size, 2):
                assert choices[i + cycle % 2] == 0
                assert choices[i + 1 - cycle % 2] > 0
                assert sample_choice(cycle * size + i, count, reverse=True) == choices[i + 1]
                assert sample_choice(cycle * size + i + 1, count, reverse=True) == choices[i]


def test_selection_uses_each_candidates_own_native_control():
    # The second candidate has a lower absolute cost, but saves less against
    # the native layers beside it. Do not share one drifting native baseline.
    assert choose_pairs([([1000] * 6, [920] * 6), ([900] * 6, [890] * 6)]) == 1
    assert choose_pairs([([1000] * 6, [1010] * 6), ([900] * 6, [910] * 6)]) == 0


@pytest.mark.parametrize("host_window,expected", [(11200, -1000 / 12), (4800, 200)])
def test_submission_bottleneck_uses_shared_context_without_adding_cpu_and_gpu(host_window, expected):
    samples = [([1000.0] * 6, [800.0] * 6)]
    host = [([200.0] * 6, [500.0] * 6)]
    gains = submission_gains(samples, host, (10800, host_window, 12))
    assert gains == pytest.approx([expected])
    assert choose_pairs(samples, allowed=[gain > 5 for gain in gains]) == (1 if expected > 0 else 0)


@pytest.mark.parametrize("window", [(1000, 1000, 0), (float("inf"), 1000, 12)])
def test_missing_submission_evidence_keeps_native(window):
    samples = [([100.0] * 6, [80.0] * 6)]
    gains = submission_gains(samples, samples, window)
    assert gains == [float("-inf")]
    assert choose_pairs(samples, allowed=[False]) == 0


@pytest.mark.parametrize("slot", [0, 1])
@pytest.mark.parametrize("queued_at_entry", [False, True])
def test_core_can_start_while_its_remaining_commands_are_submitted(monkeypatch, slot, queued_at_entry):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    state = {"started": False}
    result = object()
    query = SimpleNamespace(
        ndim=4,
        shape=(1, 128, 16, 64),
        is_cuda=True,
        dtype=torch.bfloat16,
        device=torch.device("cuda"),
        stride=lambda dim=None: (131072, 1024, 64, 1) if dim is None else (131072, 1024, 64, 1)[dim],
    )

    def record_start():
        state["started"] = not queued_at_entry

    def core(*args, **kwargs):
        # There is enough launch lead on entry, but the GPU can reach the
        # start marker while Python submits the rest of this complete core.
        state["started"] = True
        return result

    start = SimpleNamespace(record=record_start, query=lambda: state["started"])
    end = SimpleNamespace(record=lambda: None)
    plan = SimpleNamespace(prefix=0, query_prefix=0, run=core)
    trial = hp.Trial(
        (3, 5),
        signature=(2, (hp.tensor_spec(query),) * 3, (), None, None, None, True, None),
        plan=plan,
        plans=(plan,),
        timers=[(start, end)] * 2,
    )
    policy = hp.HeadPolicy(None, 132)
    policy.routes = {"self": trial}
    policy.slots = {"self": slot}
    strategy = SimpleNamespace(
        head_layer_name="self",
        _sp_group=SimpleNamespace(ulysses_world_size=2),
        pre_attention=lambda q, k, v, md: (q, k, v, md, None),
        post_attention=lambda output, context: output,
    )
    layer = SimpleNamespace(_with_kv_cache_dtype=lambda md: md, _run_local_attention=core, borrow_ulysses_output=True)
    monkeypatch.setattr(hp, "eligible", lambda *args: True)
    stamps = iter((1000, 2000))
    monkeypatch.setattr(hp.time, "thread_time_ns", lambda: next(stamps))
    assert policy.try_run(strategy, layer, query, query, query, None) is result
    assert state["started"]
    assert policy.slots == {}  # Exactly one real native or candidate core.
    assert trial.observations[slot] == (start, end, queued_at_entry)
    assert trial.host_samples[slot] == (policy.sample_window, 1000, 2000)
    trial.selected = True
    monkeypatch.setattr(hp.time, "thread_time_ns", lambda: pytest.fail("Frozen plans must not time submissions"))
    assert policy.try_run(strategy, layer, query, query, query, None) is result
    assert len(trial.host_samples) == 1


def test_long_attention_core_accepts_small_but_consistent_savings():
    # A fixed percentage of a long video core can exceed the communication
    # being hidden. Require observed savings and reject noise/regressions.
    assert choose([[93000] * 6, [92000] * 6]) == 1
    assert choose([[93000] * 6, [93010] * 6]) == 0
    assert choose([[93000] * 6, [91900, 94000] * 3]) == 0


def test_short_trial_requires_three_consistent_gains():
    assert choose([[100] * 3, [80] * 3], minimum=3) == 1
    assert choose([[100] * 2, [80] * 2], minimum=3) == 0
    assert choose([[100] * 3, [80, 80, 105]], minimum=3) == 0
    assert choose([[100] * 3, [96] * 3], minimum=3) == 0


def test_more_real_layers_distinguish_a_native_outlier_from_a_slow_candidate():
    # Captured Wan core observations: a fast first native call and a delayed
    # second one leave three samples inconclusive despite steady later gains.
    native = [16100, 23632, 17769, 17600, 17680, 17720]
    candidate = [18056, 17333, 17245, 17000, 17060, 17100]
    assert choose([native[:3], candidate[:3]], minimum=3) == 0
    assert choose([native, candidate]) == 1
    assert choose([native[:5], candidate[:5]]) == 0
    assert choose([[17700] * 6, [17800] * 6]) == 0
    assert choose([[17700] * 6, [17000, 18000] * 3]) == 0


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
        value.timers = [None] * (hp._ROTATIONS * 9)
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


@pytest.mark.parametrize(
    "history,peer_matches",
    [
        ("homogeneous", True),
        ("homogeneous", False),
        ("heterogeneous", True),
        ("different_layers", True),
        ("unknown", True),
    ],
)
def test_inline_discovery_reuses_an_earlier_layout_family(monkeypatch, history, peer_matches):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    previous = (*group_signature(4055)[:-1], ("piecewise", ((0, 4055),)))
    current = (*group_signature(4074)[:-1], ("piecewise", ((0, 4074),)))
    names = tuple(str(i) for i in range(32))
    policy = hp.HeadPolicy(None, 132)
    policy.layer_group = hp.layout_family(group_signature()), names
    old = hp.Trial((16,), signature=previous, selected=False)
    visits = dict.fromkeys(names, old)
    if history == "heterogeneous":
        visits[names[-1]] = hp.Trial((16,), signature=current, selected=False)
    elif history == "different_layers":
        visits = dict.fromkeys(("other", *names[1:]), old)
    elif history == "unknown":
        visits = {}
    policy.visits["earlier-prefill"] = visits
    policy.component_key = "new-prefill"
    trial = hp.Trial((5, 11), signature=current)
    policy.discovered[current] = trial
    policy.discovery = [(names[0], current)]
    policy.probe_name = names[0]
    prepared, proposals = [], []
    monkeypatch.setattr(hp.dist, "get_world_size", lambda group: 2)

    def gather(peers, proposal, group):
        proposals.append(proposal)
        peers[:] = [proposal, proposal if peer_matches else None]

    monkeypatch.setattr(hp.dist, "all_gather_object", gather)
    monkeypatch.setattr(policy, "_prepare_trial", lambda key, value: prepared.append((key, value)))
    monkeypatch.setattr(policy, "_assign_slots", lambda: None)
    policy._probe_group(names[0])
    assert len(proposals) == 1  # The existing current-layout vote; no new collective.
    if history == "homogeneous" and peer_matches:
        assert prepared == [(current, trial)] and policy.discovery is None
        assert tuple(policy.routes) == names and all(value is trial for value in policy.routes.values())
        assert proposals[0][0] == current  # Never reuse a prior choice or packed length.
    else:
        assert not prepared and policy.discovery == [(names[0], current)] and not policy.routes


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
    for cycle in range(hp._ROTATIONS):
        assert sorted(hp.candidate_index(i, 9) for i in range(cycle * 9, (cycle + 1) * 9)) == list(range(9))
    while trial.seen < len(trial.timers):
        policy.begin_component(None, (), {})
    policy.finish_component(None, (), None)
    assert trial.commit_at == policy.step + 1


def test_output_head_selector_reuses_routes_but_packed_lengths_do_not(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    class Component(torch.nn.Module):
        _ulysses_head_layout_ignored_kwargs = ("pdd_step",)

    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    policy = hp.HeadPolicy(None, 132)
    policy.begin_request()
    inputs = {"x": torch.ones(1, 2080, 56), "max_seqlen": 4130}
    key = hp.kwargs_signature(((), inputs))
    trial = hp.Trial((28,), selected=False)
    policy.layouts["packed"] = trial
    policy.component_layouts[key] = ("packed",)
    policy.visits[key] = {"self_attn": trial}
    module = Component()
    for step in range(6):
        kwargs = {**inputs, "pdd_step": step}
        policy.begin_component(module, (), kwargs)
        assert policy.component_key == key and policy.discovery is None
        assert not policy.enabled_for_call and not policy.slots
        assert kwargs["pdd_step"] == step  # The actual forward still receives its selector.
    assert len(policy.component_layouts) == 1 and not policy.pending

    policy.begin_component(module, (), {**inputs, "max_seqlen": 4131, "pdd_step": 0})
    assert policy.component_key != key and policy.discovery == []
    # Without the explicit model contract, scalar kwargs keep their values.
    policy.begin_component(torch.nn.Module(), (), {**inputs, "pdd_step": 0})
    assert policy.component_key != key


@pytest.mark.parametrize(
    "rotations,layers,timers,first",
    [
        (3, 32, 15, 17),
        (3, 50, 45, 5),
        (3, 50, 24, 26),
        (3, 3, 9, 1),
        (6, 32, 30, 2),
        (6, 50, 90, 5),
        (6, 50, 48, 2),
        (6, 3, 18, 1),
    ],
)
def test_unused_layers_supply_launch_lead_without_extra_calls(monkeypatch, rotations, layers, timers, first):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp, "_ROTATIONS", rotations)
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


@pytest.mark.parametrize("rotations", [3, 6])
def test_sampling_cycles_do_not_spill_into_the_next_steps_first_layers(monkeypatch, rotations):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp, "_ROTATIONS", rotations)
    policy = hp.HeadPolicy(None, 132)
    trial = hp.Trial((4, 20, 4), timers=[None] * (17 * rotations))
    policy.pending.add("layout")
    policy.routes = {str(i): trial for i in range(50)}
    policy._assign_slots()
    assert tuple(policy.slots) == tuple(str(i) for i in range(16, 50))
    assert tuple(policy.slots.values()) == tuple(range(34))
    assert trial.seen == 34  # Two complete 17-choice rotations.
    while trial.seen < len(trial.timers):
        previous = trial.seen
        take = min(34, len(trial.timers) - previous)
        policy._assign_slots()
        assert tuple(policy.slots) == tuple(str(i) for i in range(50 - take, 50))
        assert tuple(policy.slots.values()) == tuple(range(previous, previous + take))
    assert trial.seen == 17 * rotations
    policy._assign_slots()
    assert not policy.slots and trial.seen == 17 * rotations


def test_single_layer_layout_progresses_after_one_native_lead_visit():
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    trial = hp.Trial((1, 7), timers=[None] * (2 * hp._ROTATIONS))
    policy.pending.add("layout")
    policy.routes = {"only": trial}
    policy._assign_slots()
    assert trial.seen == 0 and not policy.slots
    for index in range(len(trial.timers)):
        policy._assign_slots()
        assert policy.slots == {"only": index}
    policy._assign_slots()
    assert not policy.slots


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


def add_observation(trial, index, cost, end):
    start_us = index * 200000
    finish = SimpleNamespace(us=start_us + cost, query=end.query, synchronize=end.synchronize)
    begin = SimpleNamespace(elapsed_time=lambda target: (target.us - start_us) / 1000)
    trial.observations[index] = begin, finish, True
    trial.host_samples[index] = 1, index * 100000, index * 100000 + 10000


def make_trial(hp, *, ready=True):
    key = (2, (((1, 4608, 32, 128),),))
    plans = tuple(SimpleNamespace(widths=w) for w in ((5, 11), (7, 9)))
    count = hp._ROTATIONS * 2 * len(plans)
    trial = hp.Trial((5, 11), plan=plans[0], plans=plans, timers=[None] * count, seen=count, commit_at=6)
    state = {"ready": ready, "syncs": 0}

    def synchronize():
        state["syncs"] += 1
        state["ready"] = True

    end = SimpleNamespace(query=lambda: state["ready"], synchronize=synchronize)
    for i in range(count):
        cost = (100, 70, 80)[hp.sample_choice(i, 3)]
        add_observation(trial, i, cost, end)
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
        size = len(trial.timers)
        peer = torch.tensor([(100, peer_cost, 85)[hp.sample_choice(i, 3)] for i in range(size)])
        tensor[:size].copy_(torch.maximum(tensor[:size], peer))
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
    assert not trial.host_samples
    policy.resolve_pending(commit=True)
    assert len(calls) == len(waits) == 1


def test_late_rank_waits_only_at_fixed_commit(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, state = make_trial(hp, ready=False)
    policy.layouts[key] = trial
    policy.pending.add(key)
    calls = []

    def reduce(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(hp.dist, "all_reduce", reduce)
    for step in (4, 5):
        policy.step = step
        policy.resolve_pending(commit=True)
        assert not calls and state["syncs"] == 0
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert state["syncs"] == 1 and calls == [1] and trial.selected


def test_peer_submission_bottleneck_uses_existing_max_report_and_freezes_native(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    policy.layouts[key] = trial
    policy.pending.add(key)
    reductions, waits = [], []

    def reduce(tensor, **kwargs):
        size = len(trial.timers)
        assert len(tensor) == 2 * size + 3  # One extended existing report.
        reductions.append(1)
        for index in range(size):
            if hp.sample_choice(index, len(trial.plans) + 1):
                tensor[size + index] = 100
        tensor[-2] = 50000000  # Peer is CPU-bound, although this rank has slack.
        return SimpleNamespace(wait=lambda: waits.append(1))

    monkeypatch.setattr(hp.dist, "all_reduce", reduce)
    monkeypatch.setattr(hp.dist, "all_gather_object", lambda *a, **kw: pytest.fail("No added collective"))
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert trial.selected is False and trial.plan is None
    assert reductions == waits == [1]
    assert not trial.host_samples and not trial.observations and not trial.timers
    policy.begin_request()
    policy.resolve_pending(commit=True)
    assert reductions == [1]  # Fallback is frozen too.


def test_partial_trials_never_time_across_requests_with_repeated_step_numbers(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    policy.layouts[key] = trial
    policy.pending.add(key)
    windows = object(), object()
    size = len(trial.timers)
    for index in range(size):
        visit, position = divmod(index, size // 2)
        begin = visit * 1000000000 + position * 100000
        trial.host_samples[index] = windows[visit], begin, begin + 10000
    reports = []

    def reduce(tensor, **kwargs):
        reports.append(tensor.tolist())
        return SimpleNamespace(wait=lambda: None)

    monkeypatch.setattr(hp.dist, "all_reduce", reduce)
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert reports[0][-2:] == [2220, size]  # Excludes the one-second request gap.
    assert 4400000 < reports[0][-3] < 4401000  # Two eleven-gap GPU spans, not one twenty-three-gap span.


@pytest.mark.parametrize("confirmation_gain,expected", [(1300, True), (-2000, False)])
def test_noisy_positive_candidate_gets_one_real_layer_confirmation(monkeypatch, confirmation_gain, expected):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    # Recorded video-like paired noise: five wins, but MAD rejects this batch.
    differences = (1893, 3633, 1623, 465, 260, -137)
    assert hp.choose([[100000] * 6, [100000 - value for value in differences]]) == 0
    end = next(iter(trial.observations.values()))[1]

    def fill(gains):
        trial.observations.clear()
        trial.host_samples.clear()
        count = len(trial.plans) + 1
        cycle_size = 2 * len(trial.plans)
        for index in range(len(trial.timers)):
            choice = hp.sample_choice(index, count, reverse=trial.confirmation is not None)
            gain = gains[index // cycle_size] if choice == 1 else -1000
            cost = 100000 - gain if choice else 100000
            add_observation(trial, index, cost, end)

    fill(differences)
    policy.layouts[key] = trial
    policy.pending.add(key)
    original_events = trial.timers[:12]
    reductions, waits = [], []

    def reduce(*args, **kwargs):
        reductions.append(1)
        return SimpleNamespace(wait=lambda: waits.append(1))

    monkeypatch.setattr(hp.dist, "all_reduce", reduce)
    monkeypatch.setattr(hp.torch.cuda, "Event", lambda **kw: pytest.fail("Confirmation must reuse existing events"))
    policy.step = 6
    policy.resolve_pending(commit=True)
    assert trial.selected is None and trial.confirmation is not None
    assert trial.widths == (5, 11) and len(trial.plans) == 1
    assert trial.timers == original_events and trial.seen == -1 and trial.commit_at is None
    assert not trial.observations and len(reductions) == len(waits) == 1
    assert not trial.alternatives
    assert hp.sample_choice(0, 2, reverse=trial.confirmation is not None) == 1

    fill([confirmation_gain] * 6)
    trial.seen, trial.commit_at = len(trial.timers), 7
    policy.step = 7
    policy.resolve_pending(commit=True)
    assert trial.selected is expected and trial.valid_rotations == 12
    assert trial.widths == ((5, 11) if expected else (16,))
    assert trial.confirmation is None and not trial.timers and not trial.plans and not policy.pending
    assert len(reductions) == len(waits) == 2
    policy.begin_request()
    policy.resolve_pending(commit=True)
    assert len(reductions) == 2  # A rejected confirmation freezes native too.


def test_next_request_keeps_agreed_choice_without_sampling(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    policy = hp.HeadPolicy(None, 132)
    key, trial, _ = make_trial(hp)
    policy.layouts[key] = trial
    policy.pending.add(key)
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
    assert not trial.timers and not trial.plans and trial.valid_rotations == hp._ROTATIONS
    assert policy.workspace is workspace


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
    assert trial.selected is False and trial.plan is None and key not in policy.pending
    assert not trial.timers and not trial.plans  # The retry budget spans requests too.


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
    policy.routes = policy.visits["old_component"]
    policy.begin_request()
    assert policy.layouts == {"current": current}
    assert policy.component_layouts == {"current_component": ("current",)}
    assert policy.visits == {"current_component": current_routes}
    assert current_routes == {"self": current} and not policy.routes


def test_completed_component_cache_recycles_the_least_recently_used_entry(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp, "_MAX_LAYOUTS", 2)
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hp, "kwargs_signature", lambda value: value[0][0])
    policy = hp.HeadPolicy(None, 132)
    policy.layouts = {key: hp.Trial((16,), selected=False) for key in ("old", "hot")}
    policy.component_layouts = {key: (key,) for key in policy.layouts}
    policy.visits = {key: {"self": trial} for key, trial in policy.layouts.items()}
    policy.begin_request()
    policy.begin_component(None, ("old",), {})
    policy.begin_component(None, ("new",), {})
    assert list(policy.component_layouts) == ["old"]
    assert set(policy.layouts) == set(policy.visits) == {"old"}
    assert policy.discovery == []  # New shapes can learn, instead of falling back forever.


@pytest.mark.parametrize("request_scoped", [True, False])
def test_cache_pressure_preserves_pending_trials_and_graph_policy_resources(monkeypatch, request_scoped):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp, "_MAX_LAYOUTS", 2)
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hp, "kwargs_signature", lambda value: "new")
    policy = hp.HeadPolicy(None, 132)
    policy.request_scoped = request_scoped
    policy.layouts = {key: hp.Trial((16,), selected=None if request_scoped else False) for key in ("first", "second")}
    if request_scoped:
        policy.pending.update(policy.layouts)
    policy.component_layouts = {key: (key,) for key in policy.layouts}
    policy.begin_request()
    policy.begin_component(None, (), {})
    assert set(policy.layouts) == {"first", "second"}
    assert policy.discovery is None and not policy.enabled_for_call


def test_cache_recycling_drops_orphans_but_keeps_shared_layouts(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    monkeypatch.setattr(hp, "_MAX_LAYOUTS", 3)
    policy = hp.HeadPolicy(None, 132)
    policy.layouts = {key: hp.Trial((16,), selected=False) for key in ("orphan", "shared", "hot")}
    policy.component_layouts = {"first": ("shared",), "second": ("shared",), "hot": ("hot",)}
    policy.visits = {key: {} for key in policy.component_layouts}
    policy._make_room()
    assert set(policy.layouts) == {"shared", "hot"}
    assert set(policy.component_layouts) == set(policy.visits) == {"second", "hot"}


def test_unsampled_native_lead_does_not_validate_unused_attention_inputs():
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    class Inputs:
        @property
        def ndim(self):
            pytest.fail("An unsampled native call must not validate split inputs")

    policy = hp.HeadPolicy(None, 132)
    policy.routes = {"self": hp.Trial((5, 11), selected=None, plan=object())}
    assert policy._try_run(SimpleNamespace(head_layer_name="self"), None, Inputs(), None, None, None) is None


def test_failed_workspace_retirement_discards_partial_trials_without_submitting_them(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    synchronized: list[str] = []
    monkeypatch.setattr(hp.torch.accelerator, "synchronize", synchronized.append)
    monkeypatch.setattr(hp.dist, "all_reduce", lambda *a, **kw: pytest.fail("Partial trials cannot submit a report"))
    policy = hp.HeadPolicy(None, 132)
    policy.begin_request()
    policy.layouts = {"partial": hp.Trial((4, 12), plan=object())}
    policy.pending = {"partial"}
    policy.component_layouts = {"component": ("partial",)}
    policy.routes = policy.visits["component"] = {"self": policy.layouts["partial"]}
    policy.workspace = object()
    policy.layer_group = object()
    policy.sample_window = object()
    policy.discovery = [("self", "partial")]
    policy.discovered = dict(policy.layouts)
    policy.component_key = "component"
    policy.probe_name = "self"
    policy.enabled_for_call = True

    policy._retire_failed_workspace("device")

    assert synchronized == ["device"]
    assert not policy.active and not policy.enabled_for_call
    assert not any(
        (policy.layouts, policy.pending, policy.component_layouts, policy.routes, policy.visits, policy.slots)
    )
    assert not policy.discovered
    assert policy.discovery is policy.workspace is policy.layer_group is policy.sample_window is None
    assert policy.component_key is policy.probe_name is None
    policy.begin_request()
    assert policy.active and not policy.layouts and policy.workspace is None


def test_preparation_failure_stops_remaining_layouts_in_the_component(monkeypatch):
    from vllm_omni.diffusion.attention.parallel.head_overlap import head_policy as hp

    attempts = []

    def fail_prepare(*args):
        attempts.append(args)
        raise hp.PreparationError("one rank could not allocate")

    def agree(peers, proposal, **kwargs):
        peers[:] = [proposal] * len(peers)

    monkeypatch.setattr(hp, "prepare_local", fail_prepare)
    monkeypatch.setattr(hp.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(hp.dist, "all_gather_object", agree)
    monkeypatch.setattr(hp.torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(hp.torch.accelerator, "synchronize", lambda device: None)
    policy = hp.HeadPolicy(None, 132)
    policy.begin_request()
    policy.component_key = "component"
    policy.discovery = [("first", "first"), ("second", "second")]
    policy.discovered = {key: hp.Trial((4, 12), example=("device", None)) for key in ("first", "second")}

    policy.finish_component(None, (), None)

    assert len(attempts) == 1
    assert not policy.active and not policy.layouts and policy.workspace is None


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
    # Finish the interrupted four-call rotation, then one complete rotation.
    # One of the six real layers stays native before sampling resumes.
    assert list(policy.slots.values()) == list(range(3, 8))
    assert trial.seen == 8 and len(trial.observations) == 3
    policy.begin_component(None, (), {})
    assert list(policy.slots.values()) == list(range(8, 12))
    assert trial.seen == 12 and len(trial.observations) == 3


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
