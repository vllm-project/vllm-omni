# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Synthetic startup calibration. Never called from an attention forward.

Measurements and rank reductions live here, not in the selector. Fit observations
are reduced across the whole Ulysses group before fitting, then one finalized
profile is broadcast. Held-out whole-plan checks may disable a variant. No fit
is updated from serving requests or benchmark winners.
"""

import statistics
from copy import copy
from dataclasses import replace
from functools import partial

import regex as re
import torch
import torch.distributed as dist
from vllm.logger import init_logger

from ..ulysses_ce_overlap import PreparationError, prepare_local
from .dense import bind_dense
from .fa3_cost import (
    AffineCost,
    Fa3CostModel,
    GroupOverheadObservation,
    KernelObservation,
    KernelRegime,
    Observation,
    PlanObservation,
    TransportCost,
    fit_affine_cost,
    fit_group_overhead,
    fit_wave_cost,
    validate_model,
)
from .head_select import LayoutFacts, PolicyFacts, candidates, estimate_makespan
from .staging import prepare_staging

logger = init_logger(__name__)


def _measure(fn, control):
    for _ in range(5):
        fn()
    torch.accelerator.synchronize()
    dist.barrier(group=control)
    capture_stream = prepare_local(lambda: torch.cuda.Stream(), control)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=capture_stream):
        for _ in range(8):
            fn()
    for _ in range(5):
        graph.replay()
    torch.accelerator.synchronize()
    samples = []
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        dist.barrier(group=control)
        start.record()
        graph.replay()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end) * 1000 / 8)
    peers: list[list[float] | None] = [None] * dist.get_world_size(control)
    dist.all_gather_object(peers, samples, group=control)
    gathered = [row for row in peers if row is not None]
    assert len(gathered) == len(peers)
    return statistics.median(max(row[i] for row in gathered) for i in range(len(samples)))


def _kernel_tile(fn, control):
    with torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
    ) as prof:
        fn()
        torch.accelerator.synchronize()
    names = [event.name for event in prof.events() if "FlashAttnFwdSm90" in event.name]
    tiles = set()
    for name in names:
        match = re.search(r"VarlenDynamicPersistentTileScheduler<(\d+), (\d+),", name)
        if match:
            tiles.add(tuple(map(int, match.groups())))
    peers = [None] * dist.get_world_size(control)
    dist.all_gather_object(peers, tiles, group=control)
    if len(tiles) != 1 or any(peer != tiles for peer in peers):
        raise PreparationError("unrecognized or rank-inconsistent FA3 persistent tile scheduler")
    return (*next(iter(tiles)), 1)


def _case(pg, control, nq, prefix, dim, variant, widths):
    from .prepared import prepare_plan, tensor_spec

    n, rank = dist.get_world_size(pg), dist.get_rank(pg)
    heads = 32
    rows = nq // n

    def allocate():
        inputs = torch.randn(1, rows, 3, heads, dim, device="cuda", dtype=torch.bfloat16).unbind(2)
        inputs = (inputs[0].contiguous(), inputs[1].contiguous(), inputs[2])
        joint = (
            tuple(torch.randn(1, p, heads, dim, device="cuda", dtype=torch.bfloat16) for p in (0, prefix, prefix))
            if prefix
            else ()
        )
        return inputs, joint

    inputs, joint = prepare_local(allocate, control)
    signature = (
        n,
        tuple(tensor_spec(x) for x in inputs),
        tuple(tensor_spec(x) for x in joint),
        "front" if joint else None,
        None,
        dim**-0.5,
        True,
        (nq, nq) if variant == "packed_dense" else None,
    )
    plan = prepare_plan(signature, widths, inputs[0].device, pg, control)
    facts = LayoutFacts(
        n,
        rank,
        heads,
        dim,
        "bfloat16",
        nq,
        nq + prefix,
        prefix_rows=prefix,
        variant=variant,
        direct_output=n == 2 and variant == "packed_dense",
    )
    fn = partial(plan.run, *inputs, None, joint_kv=joint[1:] if joint else ())
    return facts, plan, inputs, fn


def _calibrate(pg, control, props, dim):
    n, rank = dist.get_world_size(pg), dist.get_rank(pg)
    width, nq = 32 // n, 4096
    observations = []
    regime = None
    for nkv in (512, 1024, 2048, 4096, 8192, 16384):

        def prepare_kernel():
            q = torch.randn(1, nq, width, dim, device="cuda", dtype=torch.bfloat16)
            k, v = [torch.randn(1, nkv, width, dim, device="cuda", dtype=torch.bfloat16) for _ in range(2)]
            fn = bind_dense(q, k, v, torch.empty_like(q), dim**-0.5)
            return fn

        fn = prepare_local(prepare_kernel, control)
        elapsed = _measure(fn, control)
        if regime is None:
            tile_m, tile_n, occupancy = _kernel_tile(fn, control)
            regime = KernelRegime((4096, 65536), (1, 131072), (1, 32), tile_m, tile_n, occupancy, AffineCost(0, 0))
        observations.append(KernelObservation(nq, nkv, width, elapsed))
    assert regime is not None
    regime = fit_wave_cost(regime, props.multi_processor_count, dim, tuple(observations))
    incoming: list[Observation] = []
    outgoing: list[Observation] = []
    local: list[Observation] = []
    for w in (1, 2, 4, 8):
        parts = (w, width - w) if w < width else (width,)
        facts, plan, inputs, _ = _case(pg, control, nq, 0, dim, "packed_dense", parts)
        rows, row_bytes = nq // n, w * dim * 2
        ready = torch.cuda.Event()
        joined = {peer: torch.cuda.Event() for peer in plan.peers}

        def transfer(direction):
            owner = torch.cuda.current_stream()
            ready.record(owner)
            for peer in plan.peers:
                stream = plan.t_in[peer] if direction == "in" else plan.t_out[peer]
                stream.wait_event(ready)
                if direction == "in":
                    for offset, value in zip(plan.peer_inputs[0][peer], inputs, strict=True):
                        plan._copy(
                            stream,
                            plan.peer_base[peer] + offset,
                            row_bytes,
                            value.data_ptr() + peer * width * dim * 2,
                            value.stride(1) * 2,
                            row_bytes,
                            rows,
                        )
                else:
                    value = plan.attention_outputs[0]
                    plan._copy(
                        stream,
                        plan.peer_base[peer] + plan.out_off + rank * width * dim * 2,
                        plan.h * dim * 2,
                        value.data_ptr() + peer * rows * value.stride(1) * 2,
                        value.stride(1) * 2,
                        row_bytes,
                        rows,
                    )
                joined[peer].record(stream)
                owner.wait_event(joined[peer])

        stage_plan = copy(plan)
        stage_plan.widths, stage_plan.offsets = (w,), (0,)
        stage_plan.local_inputs = [
            [torch.empty(1, rows, w, dim, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
        ]
        stage_plan.prefix_inputs = [[]]
        stage = prepare_staging(stage_plan, tuple(x.stride(1) for x in inputs) + (0, 0, 0))
        pointers = tuple(x.data_ptr() for x in inputs) + (0, 0, 0)
        for fn, samples, size in (
            (partial(transfer, "in"), incoming, 3 * rows * row_bytes * (n - 1)),
            (partial(transfer, "out"), outgoing, rows * row_bytes * (n - 1)),
            (partial(stage, pointers), local, 3 * rows * row_bytes),
        ):
            samples.append(Observation(size, _measure(fn, control)))
    model = Fa3CostModel(
        f"{props.name}/sm{props.multi_processor_count}/fa3-varlen-splits1/graph",
        n,
        dim,
        "bfloat16",
        "packed_dense",
        props.multi_processor_count,
        (regime,),
        TransportCost(
            fit_affine_cost(tuple(incoming)),
            fit_affine_cost(tuple(outgoing)),
            fit_affine_cost(tuple(local)),
        ),
    )
    times = []
    for parts in ((width,), (width // 2, width - width // 2)):
        facts, plan, inputs, fn = _case(pg, control, nq, 0, dim, "packed_dense", parts)
        times.append(_measure(fn, control))
    delta = estimate_makespan(facts, model, (width // 2, width - width // 2)) - estimate_makespan(
        facts, model, (width,)
    )
    overhead = fit_group_overhead((GroupOverheadObservation(1, times[1] - times[0], delta),))
    model = replace(model, transport=replace(model.transport, extra_group_us=overhead))
    result: dict[tuple[int, str], Fa3CostModel] = {}
    for variant, prefixes in (("packed_dense", (0,)), ("dense", (0,)), ("prefix_kv", (256, 8192))):
        profile = replace(model, variant=variant, validation=None)
        validations = []
        validation_samples = 0
        for prefix in prefixes:
            facts = LayoutFacts(
                n,
                rank,
                32,
                dim,
                "bfloat16",
                6144,
                6144 + prefix,
                prefix_rows=prefix,
                variant=variant,
                direct_output=n == 2 and variant == "packed_dense",
            )
            choices = candidates(facts, profile, PolicyFacts())
            winner = min(choices, key=lambda w: estimate_makespan(facts, profile, w))
            checks = []
            for parts in ((width,), winner):
                _, plan, inputs, fn = _case(pg, control, 6144, prefix, dim, variant, parts)
                checks.append(PlanObservation(None if parts == (width,) else parts, _measure(fn, control)))
            checked = validate_model(profile, facts, tuple(checks))
            assert checked.validation is not None
            validation_samples += checked.validation.samples
            validations.append(checked)
            logger.info(
                "Static Ulysses self-check variant=%s prefix=%s widths=%s measured_us=%s predicted_us=%s trusted=%s",
                variant,
                prefix,
                winner,
                tuple(sample.elapsed_us for sample in checks),
                tuple(estimate_makespan(facts, profile, sample.widths or (width,)) for sample in checks),
                checked.trusted,
            )
        profile = max(validations, key=lambda value: (not value.trusted, value.relative_error))
        assert profile.validation is not None
        report = replace(profile.validation, samples=validation_samples)
        profile = replace(profile, validation=report)
        logger.info(
            "Static Ulysses calibration d=%s variant=%s tile=%s/%s occupancy=%s "
            "trusted=%s residual=%.4f reason=%s model=%s",
            dim,
            variant,
            regime.tile_m,
            regime.tile_n,
            regime.ctas_per_sm,
            profile.trusted,
            profile.relative_error,
            report.reason,
            profile,
        )
        result[dim, variant] = profile
    return result


def calibrate_profiles(pg, control, props, dimensions):
    result: dict[tuple[int, str], Fa3CostModel] = {}
    if dist.get_world_size(pg) not in (2, 4) or dist.get_world_size(pg) != dist.get_world_size(control):
        logger.warning("Static head calibration supports pure Ulysses on two or four ranks")
        return result
    for dim in dimensions:
        if dim != 128:
            continue

        try:
            with torch.inference_mode(False), torch.no_grad():
                profile = _calibrate(pg, control, props, dim)
        except (PreparationError, ValueError) as exc:
            logger.warning("Static Ulysses calibration failed closed for d=%s: %s", dim, exc)
            continue
        shared = [profile if dist.get_rank(control) == 0 else None]
        dist.broadcast_object_list(shared, src=dist.get_process_group_ranks(control)[0], group=control)
        result.update(shared[0])
    return result
