# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Run separate diagnostic jobs. All paired arms stay in one process group on one allocation."""

import argparse
import hashlib
import json
import math
import os
import shutil
import socket
import subprocess
import sys
import tempfile
from importlib.metadata import version
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VERSIONS = {
    "customvoice": "0c0e3051f131929182e2c023b9537f8b1c68adfe",
    "voicedesign": "5ecdb67327fd37bb2e042aab12ff7391903235d3",
}
ARMS = {"A": "code_predictor_fused.yaml", "B": "max_num_batched_tokens.yaml"}
BLOCKS = (
    ((2, "customvoice", "BA"), (26, "voicedesign", "AB")),
    ((35, "customvoice", "AB"), (50, "voicedesign", "BA")),
    ((71, "customvoice", "BA"), (93, "voicedesign", "AB")),
    ((111, "voicedesign", "BA"), (124, "customvoice", "AB")),
    ((129, "customvoice", "BA"), (159, "voicedesign", "AB")),
)


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def cases(kind):
    if kind == "first":
        for block, order in enumerate((("voicedesign", "customvoice"), ("customvoice", "voicedesign")), 1):
            for model in order:
                modes = ("on", "off") if (model == "voicedesign") == (block == 1) else ("off", "on")
                for mode in modes:
                    config = json.loads((ROOT / "qwen-h100.json").read_text())[model]
                    config["server_params"]["serve_args"] = {
                        "deploy-config": str(ROOT / ARMS["A"]),
                        "revision": VERSIONS[model],
                    }
                    yield f"{block}-{model}-{mode}", [config]
        return
    if kind == "original":
        yield "original", json.loads((ROOT / "original-h100.json").read_text())
        return
    for block, pairs in enumerate(BLOCKS, start=1):
        for number, model, order in pairs:
            for arm in order:
                config = json.loads((ROOT / "qwen-h100.json").read_text())[model]
                config["server_params"]["serve_args"] = {
                    "deploy-config": str(ROOT / ARMS[arm]),
                    "revision": VERSIONS[model],
                }
                yield f"{block}-{number}-{model}-{arm}", [config]


def device_info(cards):
    import torch

    devices = [torch.cuda.get_device_properties(i) for i in range(torch.accelerator.device_count())]
    ids = [str(d.uuid) for d in devices]
    if len(devices) != cards or len(set(ids)) != cards or any("H100" not in d.name or "MIG" in d.name for d in devices):
        raise RuntimeError("Wrong H100 allocation")
    return {
        "hostname": socket.gethostname(),
        "gpus": ids,
        "models": [d.name for d in devices],
        "torch": version("torch"),
        "vllm": version("vllm"),
        "commit": os.environ["BUILDKITE_COMMIT"],
        "job": os.environ["BUILDKITE_JOB_ID"],
    }


def targets(case):
    matrix = {}
    for phase in case["benchmark_params"]:
        for i, count in enumerate(phase["num_prompts"]):
            key = (
                phase["dataset_name"],
                phase.get("max_concurrency", [None])[i],
                phase["request_rate"][i] if "request_rate" in phase else "inf",
            )
            if key in matrix:
                raise ValueError("Duplicate workload")
            matrix[key] = (count, {k: v[i] for k, v in phase["baseline"]["H100"].items()})
    return matrix


def check_results(folder, case):
    expected = targets(case)
    for path in sorted(folder.glob("result_*.json")):
        result = json.loads(path.read_text())
        dataset = path.name.split(case["test_name"] + "_", 1)[1].split("_", 1)[0]
        key = (dataset, result["max_concurrency"], result["request_rate"])
        n, reference = expected.pop(key)
        counts = (
            "num_prompts",
            "request_count",
            "completed",
            "successful_audio_requests",
            "num_audio_ttfp_samples",
            "num_audio_rtf_samples",
        )
        failures = ("failed", "timed_out_requests", "cancelled_after_timeout_requests")
        if (
            result["test_name"] != case["test_name"]
            or result["model_id"] != case["server_params"]["model"]
            or result["Hardware"] != "H100"
            or result["baseline"]["H100"] != reference
            or any(result[k] != n for k in counts)
            or any(result[k] != 0 for k in failures)
            or any(not math.isfinite(result[k]) or result[k] <= 0 for k in reference)
        ):
            raise ValueError(f"Inconsistent result {path}")
    if expected:
        raise ValueError(f"Missing results {list(expected)}")


def instrument(work):
    for name in ("vllm_omni", "tests", "benchmarks", "tools"):
        shutil.copytree(name, work / name, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"))
    shutil.copy2("pyproject.toml", work)
    subprocess.run(["git", "apply", str(ROOT / "first.patch")], cwd=work, check=True)
    shutil.copy2(ROOT / "first_probe.py", work / "vllm_omni/_c64_probe.py")


def check_trace(folder, enabled):
    indices = {16: [], 64: []}
    for path in folder.glob("trace-*.jsonl"):
        if not enabled:
            raise ValueError("Unexpected trace on a control")
        with path.open() as stream:
            for line in stream:
                label, record = json.loads(line)
                if label == "C64NET":
                    indices[record["concurrency"]].append(record["index"])
    if enabled and any(sorted(items) != list(range(128)) for items in indices.values()):
        raise ValueError(f"Incomplete client trace in {folder.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("kind", choices=["stage0", "original", "first"])
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    if args.kind == "first":
        with tempfile.TemporaryDirectory(prefix="tts-first-") as tmp:
            work = Path(tmp)
            instrument(work)
            return launch(args, work)
    return launch(args, Path.cwd())


def launch(args, work):
    cards = 1 if args.kind == "original" else 2
    output = args.output.resolve()
    output.mkdir()
    devices = device_info(cards) if args.execute else None
    paths = [*ROOT.glob("*.json"), *ROOT.glob("*.yaml"), ROOT / "run.py"]
    if args.kind == "first":
        paths.extend([ROOT / "first.patch", ROOT / "first_probe.py"])
    paths.extend(Path("benchmarks/build_dataset").glob("seed_tts_*/en/meta.lst"))
    digests = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    save(output / "manifest.json", {"execute": args.execute, "devices": devices, "sources": digests})
    status = 0
    for name, configs in cases(args.kind):
        folder = output / name
        folder.mkdir()
        path = folder / "case.json"
        save(path, configs)
        cmd = [
            sys.executable,
            "-m",
            "pytest",
            "-sv",
            "tests/dfx/perf/scripts/run_benchmark.py",
            "--require-baseline",
            "--test-config-file",
            str(path),
            "-m",
            f"full_model and tts and cuda and H100 and cards_{cards}",
            "--run-level",
            "full_model",
        ]
        print(name, cmd, flush=True)
        if not args.execute:
            continue
        if device_info(cards) != devices:
            raise RuntimeError("Allocation or software changed")
        env = dict(os.environ, BENCHMARK_DIR=str(folder), VLLM_ALLOW_LONG_MAX_MODEL_LEN="1", VLLM_USE_MODELSCOPE="0")
        if args.kind == "first":
            env["PYTHONPATH"] = os.pathsep.join(filter(None, [str(work), env.get("PYTHONPATH")]))
            env["QTTS_C64_TRACE"] = "1" if name.endswith("-on") else "0"
            env["QTTS_C64_TRACE_DIR"] = str(folder)
            env.pop("VLLM_OMNI_BENCH_SAVE_AUDIO_DIR", None)
        rc = subprocess.run(cmd, env=env, cwd=work, check=False).returncode
        save(folder / "status.json", {"command": cmd, "exit": rc, "devices": devices})
        if rc not in (0, 42):
            return rc
        check_results(folder, configs[0])
        if args.kind == "first":
            check_trace(folder, name.endswith("-on"))
        status = status or rc
    return status


if __name__ == "__main__":
    sys.exit(main())
