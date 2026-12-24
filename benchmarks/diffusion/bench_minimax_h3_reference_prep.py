# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import resource
import statistics
import sys
import threading
import time
from pathlib import Path

ENV = "VLLM_OMNI_H3_REFERENCE_DECODE_WORKERS"
MIB = 2**20


def load_cases(path: str) -> tuple[Path, list[dict]]:
    spec = json.loads(Path(path).read_text())
    return Path(spec["materials"]), spec["cases"]


def request(materials: Path, case: dict):
    from vllm_omni.inputs.data import OmniDiffusionSamplingParams

    extra = {"task": "ref2va", "duration": float(case["duration"])}
    if case.get("aspect_ratio"):
        extra["aspect_ratio"] = case["aspect_ratio"]
    if case.get("start_time") is not None:
        extra["start_time_seconds"] = case["start_time"]
    media = {}
    for key, kind in (("images", "image"), ("videos", "video"), ("audios", "audio")):
        if case.get(key):
            media[kind] = [str(materials / item) for item in case[key]]
    prompt = {"prompt": (materials / case["prompt"]).read_text(encoding="utf-8"), "multi_modal_data": media}
    sampling = OmniDiffusionSamplingParams(height=case["height"], width=case["width"], fps=24, extra_args=extra)
    return prompt, sampling


def prepare(materials: Path, case: dict):
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    prompt, sampling = request(materials, case)
    return encoder_processing.prepare_encoder_inputs(prompt, sampling, task="ref2va")


def set_workers(value: str) -> None:
    if value == "unset":
        os.environ.pop(ENV, None)
    else:
        os.environ[ENV] = value


def run_wall(materials: Path, cases: list[dict], settings: list[str], rounds: int) -> dict:
    walls = {case["id"]: {s: [] for s in settings} for case in cases}
    load = []
    for rnd in range(rounds + 1):
        load.append(round(os.getloadavg()[0], 1))
        for index, case in enumerate(cases):
            shift = (rnd + index) % len(settings)
            for setting in settings[shift:] + settings[:shift]:
                set_workers(setting)
                start = time.perf_counter()
                prepare(materials, case)
                elapsed = time.perf_counter() - start
                if rnd:
                    walls[case["id"]][setting].append(round(elapsed * 1000))
        print(f"round {rnd} done, load1={os.getloadavg()[0]:.1f}", flush=True)
    load.append(round(os.getloadavg()[0], 1))
    median = {cid: {s: statistics.median(v) for s, v in row.items()} for cid, row in walls.items()}
    return {
        "settings": settings,
        "rounds": rounds,
        "load1_per_round": load,
        "wall_ms": walls,
        "median_ms": median,
        "sum_median_ms": {s: sum(row[s] for row in median.values()) for s in settings},
    }


def run_memory(materials: Path, cases: list[dict]) -> dict:
    import psutil

    me = psutil.Process()

    def pss() -> tuple[int, int, int]:
        children = me.children(recursive=True)
        total = 0
        for child in children:
            try:
                total += child.memory_full_info().pss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        return me.memory_full_info().pss, total, len(children)

    rows = {}
    for case in cases:
        prepare(materials, case)
        cpu = []
        for _ in range(3):
            s0, c0 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
            prepare(materials, case)
            s1, c1 = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
            cpu.append(
                (
                    s1.ru_utime - s0.ru_utime + s1.ru_stime - s0.ru_stime,
                    c1.ru_utime - c0.ru_utime + c1.ru_stime - c0.ru_stime,
                )
            )
        base, _, _ = pss()
        peak = {"total": 0, "self": 0, "children": 0, "processes": 0}
        stop = threading.Event()

        def sample() -> None:
            while not stop.is_set():
                try:
                    own, children, count = pss()
                except psutil.Error:
                    continue
                peak["total"] = max(peak["total"], own + children)
                peak["self"] = max(peak["self"], own)
                peak["children"] = max(peak["children"], children)
                peak["processes"] = max(peak["processes"], count)
                time.sleep(0.005)

        sampler = threading.Thread(target=sample, daemon=True)
        sampler.start()
        prepare(materials, case)
        stop.set()
        sampler.join()
        rows[case["id"]] = {
            "self_cpu_s": round(statistics.median(c[0] for c in cpu), 2),
            "children_cpu_s": round(statistics.median(c[1] for c in cpu), 2),
            "pss_before_mib": round(base / MIB),
            "peak_total_delta_mib": round((peak["total"] - base) / MIB),
            "peak_self_delta_mib": round((peak["self"] - base) / MIB),
            "peak_children_mib": round(peak["children"] / MIB),
            "peak_child_processes": peak["processes"],
        }
        print(case["id"], json.dumps(rows[case["id"]]), flush=True)
    return {"cases": rows}


def digest(value, h=None) -> str:
    import dataclasses

    import numpy as np
    import torch
    from PIL import Image

    h = hashlib.sha256() if h is None else h
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        h.update(f"<dc {type(value).__name__}>".encode())
        for field in dataclasses.fields(value):
            h.update(f"<f {field.name}>".encode())
            digest(getattr(value, field.name), h)
    elif isinstance(value, torch.Tensor):
        t = value.detach().cpu()
        h.update(f"<t {t.dtype} {tuple(t.shape)} {tuple(value.stride())} {value.device.type}>".encode())
        if t.numel():
            h.update(t.contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    elif isinstance(value, np.ndarray):
        h.update(f"<a {value.dtype} {value.shape} {value.strides}>".encode())
        h.update(np.ascontiguousarray(value).tobytes())
    elif isinstance(value, Image.Image):
        h.update(f"<im {value.mode} {value.size}>".encode())
        h.update(value.tobytes())
    elif isinstance(value, dict):
        h.update(f"<d {len(value)}>".encode())
        for key, item in value.items():
            h.update(f"<k {key!r}>".encode())
            digest(item, h)
    elif isinstance(value, (list, tuple)):
        h.update(f"<{type(value).__name__} {len(value)}>".encode())
        for item in value:
            digest(item, h)
    elif value is None or isinstance(value, (str, int, float, bool, np.generic)):
        h.update(f"<s {type(value).__name__} {value!r}>".encode())
    else:
        raise TypeError(f"no digest for {type(value)!r}")
    return h.hexdigest()


def run_digest(materials: Path, cases: list[dict]) -> dict:
    import dataclasses

    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing

    rows = {}
    for case in cases:
        prompt, sampling = request(materials, case)
        prep = encoder_processing.prepare_encoder_inputs(prompt, sampling, task="ref2va")
        fields = {f.name: digest(getattr(prep, f.name)) for f in dataclasses.fields(prep)}
        fields |= {f"media.{f.name}": digest(getattr(prep.media, f.name)) for f in dataclasses.fields(prep.media)}
        rows[case["id"]] = {
            "all": digest(prep),
            "fields": fields,
            "prompt_after": digest(prompt),
            "sampling_extra_after": digest(dict(sampling.extra_args or {})),
        }
        print(case["id"], rows[case["id"]]["all"][:16], flush=True)
    return {"cases": rows}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("wall", "memory", "digest"))
    parser.add_argument("cases")
    parser.add_argument("out")
    parser.add_argument("--settings", default="0,1,2,3,4,6,8,unset")
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        sys.exit("run with CUDA_VISIBLE_DEVICES= (CPU only)")
    materials, cases = load_cases(args.cases)
    from vllm_omni.model_executor.models.minimax_h3 import encoder_processing, reference_video

    report = {
        "mode": args.mode,
        "code": encoder_processing.__file__,
        "env": os.environ.get(ENV),
        "cpus": len(os.sched_getaffinity(0)),
        "decord": importlib.util.find_spec("decord") is not None,
        "direct_decode_supported": getattr(reference_video, "direct_reference_decode_supported", lambda: None)(),
    }
    if args.mode == "wall":
        report.update(run_wall(materials, cases, args.settings.split(","), args.rounds))
    elif args.mode == "memory":
        report.update(run_memory(materials, cases))
    else:
        report.update(run_digest(materials, cases))
    Path(args.out).write_text(json.dumps(report, indent=1))
    print("wrote", args.out, flush=True)


if __name__ == "__main__":
    main()
