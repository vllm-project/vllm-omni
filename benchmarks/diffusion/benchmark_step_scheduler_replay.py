# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Capture and benchmark dense diffusion StepScheduler decisions.

Run the Python baseline from the repository root:

    python -m benchmarks.diffusion.benchmark_step_scheduler_replay --output-dir /tmp/step-scheduler

Each .trace starts with the batch capacity and lists the arrivals, cancellations,
dispatches and worker updates. Its .expected file records the Python decisions.
Pass --binary with the path to the Rust replay example to compare both schedulers
on the same traces.

The benchmark times schedule() only. Request construction, step updates,
fixture encoding, subprocess startup and model execution are outside the timer.
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from types import SimpleNamespace

from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.diffusion_kv.config import DiffusionKVCacheMode
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.sched import DiffusionRequestStatus, StepScheduler
from vllm_omni.diffusion.sched.interface import DiffusionSchedulerOutput
from vllm_omni.diffusion.worker.utils import BatchRunnerOutput, RunnerOutput
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

_STATUS = {
    DiffusionRequestStatus.FINISHED_COMPLETED: "completed",
    DiffusionRequestStatus.FINISHED_ABORTED: "aborted",
    DiffusionRequestStatus.FINISHED_ERROR: "error",
}


class PythonReplay:
    def __init__(self, capacity: int, *, report: bool) -> None:
        self.scheduler = StepScheduler()
        self.scheduler.initialize(
            SimpleNamespace(
                diffusion_attention_schedule=None,
                stage_role=None,
                model_stage=None,
                model_class_name=None,
                max_num_seqs=capacity,
                omni_kv_config={},
                diffusion_kv_mode=DiffusionKVCacheMode.DENSE_LEGACY,
            )
        )
        self.report = report
        self.elapsed_ns = 0
        self.observations: list[str] = []
        self.batch: DiffusionSchedulerOutput | None = None

    def run(self, event: str) -> None:
        operation, *fields = event.split()
        if operation == "add":
            request_id, key, step, total, mixed = fields
            request = OmniDiffusionRequest(
                prompt="scheduler replay",
                sampling_params=OmniDiffusionSamplingParams(
                    width=64, height=64 * (int(key) + 1), step_index=int(step), num_inference_steps=int(total)
                ),
                request_id=request_id,
                allow_mixed_step_phases=mixed == "true",
            )
            self.scheduler.add_request(request)
        elif operation == "abort":
            self.scheduler.finish_requests(fields[0], DiffusionRequestStatus.FINISHED_ABORTED)
        elif operation == "schedule":
            start = perf_counter_ns()
            self.batch = self.scheduler.schedule()
            self.elapsed_ns += perf_counter_ns() - start
            if self.report:
                new = [int(row.request_id) for row in self.batch.scheduled_new_reqs]
                cached = [int(row) for row in self.batch.scheduled_cached_reqs.request_ids]
                cleanup = sorted(map(int, self.batch.finished_req_ids))
                self.observations.append(f"batch {new} {cached} {cleanup} {self.batch.num_waiting_reqs}")
        elif operation == "update":
            assert self.batch is not None
            outputs = []
            for request_id, step, status in zip(fields[::3], fields[1::3], fields[2::3], strict=True):
                result = None
                if status == "aborted":
                    result = DiffusionOutput(output=None, aborted=True)
                elif status == "error":
                    result = DiffusionOutput(output=None, error="fixture runner error")
                outputs.append(RunnerOutput(request_id, int(step), status == "completed", result))
            finished = self.scheduler.update_from_output(self.batch, BatchRunnerOutput(outputs))
            self.batch = None
            if self.report:
                terminal = "terminal"
                for request_id in sorted(finished, key=int):
                    state = self.scheduler.get_request_state(request_id)
                    assert state is not None
                    terminal += f" {request_id} {_STATUS[state.status]}"
                self.observations.append(terminal)
            for request_id in finished:
                self.scheduler.pop_request_state(request_id)
        else:
            raise ValueError(f"unknown fixture event {operation}")


def edge_case_trace() -> list[str]:
    return [
        "add 1 0 0 3 false",
        "add 2 0 0 3 false",
        "add 3 1 0 3 false",
        "add 4 0 0 3 false",
        "schedule",
        "abort 1",
        "update 1 1 running 2 1 running",
        "schedule",  # Incompatible FIFO head blocks 4.
        "abort 3",
        "update 2 2 running",
        "schedule",  # Request 4 cannot join a cached row past the first step.
        "update 2 3 completed",
        "schedule",
        "update",  # Missing output for request 4.
        "add 5 0 1 3 true",
        "add 6 0 0 3 true",
        "schedule",  # Mixed initial and continuing rows can opt in.
        "update 5 2 aborted 6 1 error",
        "add 5 0 0 1 true",  # Reuse an ID while worker cleanup is pending.
        "schedule",
        "update 5 1 completed",
        "schedule",
        "update",
    ]


def load_trace(depth: int, capacity: int) -> list[str]:
    """Capture a fixed workload once, then run both implementations on its events."""
    replay = PythonReplay(capacity, report=False)
    events: list[str] = []
    steps: dict[str, int] = {}

    def act(event: str) -> None:
        events.append(event)
        replay.run(event)

    for request_id in range(depth):
        act(f"add {request_id} {request_id // 11 % 2} 0 4 true")
        steps[str(request_id)] = 0

    tick = 0
    while replay.scheduler.has_requests():
        act("schedule")
        assert replay.batch is not None
        rows = []
        for request_id in replay.batch.scheduled_request_ids:
            if steps[request_id] == 0 and int(request_id) % 7 == 0:
                act(f"abort {request_id}")
            steps[request_id] += 1
            step = steps[request_id]
            status = "completed" if step == 4 else "running"
            rows.append(f"{request_id} {step} {status}")
        act(" ".join(["update", *rows]))
        if tick < 3:
            request_id = depth + tick
            act(f"add {request_id} 0 0 4 true")
            steps[str(request_id)] = 0
        tick += 1
    return events


def replay_python(capacity: int, events: list[str], *, report: bool) -> PythonReplay:
    replay = PythonReplay(capacity, report=report)
    for event in events:
        replay.run(event)
    assert replay.batch is None
    return replay


def compare_rust(binary: Path, fixture: str, expected: list[str], repeats: int) -> list[int]:
    lines = subprocess.run(
        [str(binary.resolve()), str(repeats)],
        input=fixture,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    ).stdout.splitlines()
    decisions, timings = lines[: len(expected)], lines[len(expected) :]
    for index, (python_row, rust_row) in enumerate(zip(expected, decisions, strict=True)):
        if python_row != rust_row:
            raise AssertionError(f"tick {index // 2}: expected {python_row}, got {rust_row}")

    samples = [int(line.removeprefix("elapsed ")) for line in timings]
    if len(samples) != repeats:
        raise AssertionError(f"expected {repeats} Rust timings, got {len(samples)}")
    return samples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", type=Path, help="also compare against this Rust replay binary")
    parser.add_argument("--output-dir", type=Path, help="save traces and expected Python decisions here")
    parser.add_argument("--repeats", type=int, default=25)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    if args.output_dir is not None:
        args.output_dir.mkdir(parents=True, exist_ok=True)

    datasets = [("edge-cases", 4, edge_case_trace())]
    datasets.extend((f"queue-{depth}", 8, load_trace(depth, 8)) for depth in (8, 32, 128, 512))
    print("Fixture | Capacity | Ticks | Python us/schedule | Rust us/schedule")
    for name, capacity, events in datasets:
        ticks = events.count("schedule")
        fixture = "\n".join([str(capacity), *events]) + "\n"
        expected = replay_python(capacity, events, report=True).observations
        if args.output_dir is not None:
            (args.output_dir / f"{name}.trace").write_text(fixture, encoding="utf-8")
            (args.output_dir / f"{name}.expected").write_text("\n".join(expected) + "\n", encoding="utf-8")

        rust_us = "-"
        if args.binary is not None:
            rust_samples = compare_rust(args.binary, fixture, expected, args.repeats)
            rust_us = f"{median(rust_samples) / ticks / 1000:.3f}"
        python_samples = [replay_python(capacity, events, report=False).elapsed_ns for _ in range(args.repeats)]
        python_us = median(python_samples) / ticks / 1000
        print(f"{name:10} | {capacity:8} | {ticks:5} | {python_us:18.3f} | {rust_us:>16}")
    if args.binary is not None:
        print("Ordered batches, cleanup IDs, waiting counts and terminal states matched Python.")


if __name__ == "__main__":
    main()
