# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Compare real FA3 plus CE execution using synthetic layouts and serving Auto.

No model, HTTP server or experimental transport patch is used. All four arms
share the prepared executor. Identical partitions share measurements, including
Auto falling back to the one-group baseline. Times are microseconds.
"""

import argparse
import gc
import hashlib
import json
import math
import os
import platform
import random
import statistics
import subprocess
from dataclasses import asdict, dataclass
from datetime import timedelta
from functools import partial
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


@dataclass(frozen=True)
class Case:
    heads: int
    nq: int
    prefix: int = 0
    physical: int = 0

    def validate(self, world: int) -> None:
        """Require an admitted dense, KV-prefix or canonical packed layout."""
        physical = self.physical or self.nq
        if self.heads <= 0 or self.heads % world or self.nq <= 0 or self.prefix < 0:
            raise ValueError("require positive/divisible heads, positive Nq and nonnegative prefix")
        if physical < self.nq or physical % world or physical >= 2 * self.nq:
            raise ValueError("physical rows must cover Nq, divide across ranks and have a shorter padding document")
        if self.physical and self.prefix:
            raise ValueError("packed and replicated-prefix layouts cannot be combined")


CASES = {
    "wan5b-f49": Case(24, 11440),
    "wan14b-f33": Case(40, 14040),
    "qwen1536-ref": Case(32, 9216, 4136),
    "h3image2048": Case(56, 4108, physical=4128),
    "h3video-f124": Case(56, 21737, physical=21760),
}


def dump(path: Path, data) -> None:
    """Write strict JSON, encoding unavailable nonfinite calibration errors as null."""

    def clean(value):
        if isinstance(value, float) and not math.isfinite(value):
            return None
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, (tuple, list)):
            return [clean(item) for item in value]
        return value

    path.write_text(json.dumps(clean(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")


def measure(functions, control, *, inner: int, warmup: int, samples: int, seed: int):
    """Randomize paired blocks and retain every rank before taking per-block MAX."""
    import torch
    import torch.distributed as dist

    for _ in range(warmup):
        for function in functions.values():
            function()
    torch.accelerator.synchronize()
    values = {name: [] for name in functions}
    order = []
    rng = random.Random(seed)
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(samples):
        block = list(functions)
        rng.shuffle(block)
        order.append(block)
        for name in block:
            dist.barrier(group=control)
            begin.record()
            functions[name]()
            end.record()
            end.synchronize()
            values[name].append(begin.elapsed_time(end) * 1000 / inner)
    peers = [None] * dist.get_world_size(control)
    dist.all_gather_object(peers, values, group=control)
    plans = {}
    for name in functions:
        raw = [max(peer[name][index] for peer in peers) for index in range(samples)]
        plans[name] = dict(
            median_us=statistics.median(raw), samples_us=raw, samples_by_rank_us=[peer[name] for peer in peers]
        )
    return dict(plans=plans, order=order, inner=inner)


def reference(inputs, joint, case: Case):
    """All-gather canonical rows and call FA3 directly, without CE partitioning."""
    import torch
    import torch.distributed as dist

    from vllm_omni.diffusion.attention.parallel.head_overlap.packed import packed_backend

    function, keywords = packed_backend()
    full = []
    for value in inputs:
        peers = [torch.empty_like(value, memory_format=torch.contiguous_format) for _ in range(dist.get_world_size())]
        dist.all_gather(peers, value.contiguous())
        full.append(torch.cat(peers, dim=1))
    q, k, v = full
    if joint:
        k, v = torch.cat((joint[1], k), dim=1), torch.cat((joint[2], v), dim=1)
    physical = case.physical or case.nq
    cuq = [0, case.nq, physical] if case.physical and case.nq < physical else [0, physical]
    cuk = cuq if case.physical else [0, k.shape[1]]
    output = function(
        q=q.flatten(0, 1),
        k=k.flatten(0, 1),
        v=v.flatten(0, 1),
        cu_seqlens_q=torch.tensor(cuq, dtype=torch.int32, device=q.device),
        cu_seqlens_k=torch.tensor(cuk, dtype=torch.int32, device=q.device),
        max_seqlen_q=case.nq if case.physical else physical,
        max_seqlen_k=case.nq if case.physical else k.shape[1],
        causal=False,
        softmax_scale=128**-0.5,
        num_splits=1,
        **keywords,
    )
    local = physical // dist.get_world_size()
    rank = dist.get_rank()
    return output.reshape_as(q)[:, rank * local : (rank + 1) * local].clone()


def run_case(case: Case, policy, control, args, round_index: int):
    """Prepare each unique partition, check eager/graph outputs, then measure it."""
    import torch
    import torch.distributed as dist

    from vllm_omni.diffusion.attention.parallel.head_overlap.head_select import LayoutFacts
    from vllm_omni.diffusion.attention.parallel.head_overlap.prepared import prepare_plan, tensor_spec
    from vllm_omni.diffusion.attention.parallel.ulysses_ce_overlap import prepare_local

    world, rank = dist.get_world_size(), dist.get_rank()
    local = (case.physical or case.nq) // world
    variant = "packed_dense" if case.physical else "prefix_kv" if case.prefix else "dense"
    facts = LayoutFacts(
        world,
        rank,
        case.heads,
        128,
        "bfloat16",
        case.nq,
        case.nq + case.prefix,
        prefix_rows=case.prefix,
        variant=variant,
        local_rows=local,
        direct_output=world == 2 and bool(case.physical),
    )
    decision = policy.choose(facts)
    heads = case.heads // world
    arms = {"base_common": (heads,)}
    for count in (2, 4):
        if heads >= count:
            width, remainder = divmod(heads, count)
            arms[f"uniform{count}"] = (width + 1,) * remainder + (width,) * (count - remainder)
    arms["auto"] = decision.widths or (heads,)
    generator = torch.Generator(device="cuda").manual_seed(args.seed + rank + 100 * round_index)
    raw = torch.randn(1, local, 3, case.heads, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
    q, k, v = raw.unbind(2)
    inputs = q.contiguous(), k.contiguous(), v
    generator.manual_seed(args.seed + 100 * round_index)
    joint = (
        tuple(
            torch.randn(1, rows, case.heads, 128, device="cuda", dtype=torch.bfloat16, generator=generator)
            for rows in (0, case.prefix, case.prefix)
        )
        if case.prefix
        else ()
    )
    signature = (
        world,
        tuple(map(tensor_spec, inputs)),
        tuple(map(tensor_spec, joint)),
        "front" if joint else None,
        None,
        128**-0.5,
        True,
        (case.nq, case.nq) if case.physical else None,
    )
    partitions = {"+".join(map(str, widths)): widths for widths in arms.values()}
    plans = {
        key: prepare_plan(signature, widths, inputs[0].device, dist.group.WORLD, control)
        for key, widths in partitions.items()
    }

    def owner_stream():
        reserved = {
            stream.cuda_stream for plan in plans.values() for stream in (*plan.t_in.values(), *plan.t_out.values())
        }
        for _ in range(64):
            stream = torch.cuda.Stream()
            if stream.cuda_stream not in reserved:
                return stream
        raise RuntimeError("Cannot obtain a compute stream disjoint from live CE streams")

    owner = prepare_local(owner_stream, control)
    owner.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(owner):
        functions = {
            key: partial(plan.run, *inputs, None, joint_kv=joint[1:] if joint else ()) for key, plan in plans.items()
        }
        graphs, checks = {}, {}

        def check(actual, expected):
            torch.testing.assert_close(actual, expected, atol=5e-3, rtol=1e-2)
            return dict(
                bit_exact=torch.equal(actual, expected), max_abs=float((actual.float() - expected.float()).abs().max())
            )

        expected = reference(inputs, joint, case)
        for key, function in functions.items():
            checks[key] = {"eager": check(function().clone(), expected)}
            if args.execution != "eager":
                for _ in range(args.warmup):
                    function()
                torch.accelerator.synchronize()
                dist.barrier(group=control)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=owner):
                    for _ in range(args.inner):
                        function()
                graph.replay()
                checks[key]["graph"] = check(plans[key].output.clone(), expected)
                graphs[key] = graph
        timings = {}
        for execution in ("eager", "graph"):
            if args.execution not in ("both", execution):
                continue
            calls = functions if execution == "eager" else {key: graph.replay for key, graph in graphs.items()}
            timings[execution] = measure(
                calls,
                control,
                inner=1 if execution == "eager" else args.inner,
                warmup=args.warmup,
                samples=args.samples,
                seed=args.seed + round_index,
            )
        for value in inputs:
            value.mul_(0.5)
        expected = reference(inputs, joint, case)
        for key, function in functions.items():
            checks[key]["changed_input_eager"] = check(function().clone(), expected)
            if key in graphs:
                graphs[key].replay()
                checks[key]["changed_input_graph"] = check(plans[key].output.clone(), expected)
        correctness = [None] * world
        dist.all_gather_object(correctness, checks, group=control)
    torch.cuda.current_stream().wait_stream(owner)
    return dict(
        facts=asdict(facts),
        selection=asdict(decision),
        arms=arms,
        timings=timings,
        correctness_by_rank=correctness,
        atol=5e-3,
        rtol=1e-2,
        compute_stream_disjoint=True,
    )


def print_result(name: str, result) -> None:
    """Print p50 for each arm, explicitly marking near-uniform controls."""
    for execution, measurement in result["timings"].items():
        base = measurement["plans"]["+".join(map(str, result["arms"]["base_common"]))]["median_us"]
        for arm, widths in result["arms"].items():
            key = "+".join(map(str, widths))
            median = measurement["plans"][key]["median_us"]
            label = arm + (" (near)" if arm.startswith("uniform") and len(set(widths)) > 1 else "")
            print(
                f"{name:18s} {execution:5s} {label:15s} {key:12s} "
                f"{median:10.3f} us {100 * (base - median) / base:+7.2f}%",
                flush=True,
            )


def main():
    """Run under torchrun on two/four SM90 GPUs; listing layouts needs no torch."""
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--case", action="append", choices=CASES)
    group.add_argument("--shape", nargs=4, type=int, metavar=("HEADS", "NQ", "PREFIX", "PHYSICAL"))
    parser.add_argument("--list-cases", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--samples", type=int, default=10)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--seed", type=int, default=11769)
    parser.add_argument("--execution", choices=("both", "eager", "graph"), default="both")
    args = parser.parse_args()
    if args.list_cases:
        print(json.dumps({name: asdict(case) for name, case in CASES.items()}, indent=2))
        return
    if args.out is None or args.out.exists():
        parser.error("--out must name a new result directory")
    if min(args.rounds, args.samples, args.inner) < 1 or args.warmup < 0:
        parser.error("rounds/samples/inner must be positive and warmup nonnegative")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world not in (2, 4):
        parser.error("launch with torchrun --nproc-per-node=2 or 4")
    cases = (
        [(name, CASES[name]) for name in args.case or CASES] if args.shape is None else [("custom", Case(*args.shape))]
    )
    for _, case in cases:
        case.validate(world)

    import torch
    import torch.distributed as dist

    from vllm_omni.diffusion.attention.backends.utils.fa import dense_flash_attn_func_for
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap
    from vllm_omni.diffusion.attention.parallel.head_overlap import (
        fa3_cost,
        fa3_warmup,
        head_policy,
        head_select,
        prepared,
    )
    from vllm_omni.platforms import current_omni_platform

    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    current_omni_platform.set_device(device)
    dist.init_process_group("nccl", timeout=timedelta(minutes=5))
    control = dist.new_group(backend="gloo", timeout=timedelta(minutes=5))
    rank = dist.get_rank()
    try:
        props = torch.cuda.get_device_properties(device)
        signature = (
            props.name,
            props.major,
            props.minor,
            props.multi_processor_count,
            getattr(dense_flash_attn_func_for(torch.bfloat16), "__module__", None),
        )
        peers = [None] * world
        dist.all_gather_object(peers, signature, group=control)
        if props.major != 9 or signature[-1] != "fa3_fwd_interface" or any(peer != signature for peer in peers):
            raise RuntimeError(f"Requires homogeneous SM90 BF16 FA3 serving support: {peers}")
        if rank == 0:
            args.out.mkdir(parents=True)
        dist.barrier(group=control)
        modules = (fa3_cost, fa3_warmup, head_policy, head_select, prepared, ulysses_ce_overlap)
        source = Path(__file__).resolve().parents[3]
        hashes = {}
        for module in modules:
            path = Path(module.__file__).resolve()
            if not path.is_relative_to(source):
                raise RuntimeError(f"Wrong imported source: {path}")
            hashes[str(path.relative_to(source))] = hashlib.sha256(path.read_bytes()).hexdigest()
        packages = {}
        for package in ("vllm", "vllm-omni", "fa3-fwd"):
            try:
                packages[package] = version(package)
            except PackageNotFoundError:
                packages[package] = None
        if rank == 0:
            revision = os.environ.get("HEAD_OVERLAP_SOURCE_SHA")
            if (source / ".git").exists():
                revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
            dump(
                args.out / "manifest.json",
                dict(
                    python=platform.python_version(),
                    torch=torch.__version__,
                    cuda=torch.version.cuda,
                    gpu=signature,
                    world=world,
                    packages=packages,
                    source_sha256=hashes,
                    source_head=revision,
                    arguments={**vars(args), "out": str(args.out)},
                    measurement="per-block rank MAX, then median; shared prepared executor",
                ),
            )
        profiles = fa3_warmup.calibrate_profiles(dist.group.WORLD, control, props, [128])
        policy = head_policy.HeadPolicy(control, profiles)
        if rank == 0:
            dump(args.out / "profiles.json", {str(key): asdict(value) for key, value in profiles.items()})
        for repeat in range(args.rounds):
            ordered = cases if repeat % 2 == 0 else list(reversed(cases))
            for name, case in ordered:
                result = run_case(case, policy, control, args, repeat)
                if rank == 0:
                    dump(args.out / f"{name}-round{repeat + 1}.json", result)
                    print_result(name, result)
                gc.collect()
                torch.accelerator.synchronize()
        if rank == 0:
            dump(args.out / "complete.json", dict(status="passed", rounds=args.rounds, world=world))
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
