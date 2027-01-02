# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Device selection, effective Stage 0 config and CUDA preflight for the duplex prefix benchmark."""

import csv
import json
import os
import sys
from pathlib import Path

import regex as re

from . import POLICY
from .serve import PIPELINE, SCHEDULER, register_pipeline


def device_list(value):
    ids = [x.strip() for x in value.split(",")]
    if any(
        not re.fullmatch(r"(0|[1-9][0-9]*|GPU-[a-fA-F0-9]{8}(?:-[a-fA-F0-9]{4}){3}-[a-fA-F0-9]{12})", x) for x in ids
    ):
        raise ValueError("Use comma-separated non-negative GPU IDs or full GPU UUIDs")
    if len(set(x.lower() for x in ids)) != len(ids):
        raise ValueError("Duplicate GPU ID")
    return ids


def select_devices(requested, visible):
    allowed = device_list(visible) if visible is not None else None
    ids = device_list(requested) if requested is not None else (allowed or ["0"])
    if allowed is not None and not set(ids).issubset(allowed):
        raise ValueError("--gpus must be a subset of CUDA_VISIBLE_DEVICES, using the same IDs")
    if len(ids) not in (1, 2):
        raise ValueError("Select one GPU or a pair with --gpus, e.g. --gpus 0,1")
    return ids


def check_configs(dest, ids):
    """Use Omni's actual loader and pipeline merger to catch overrides and aliases."""
    import yaml

    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.entrypoints.stage_utils import resolve_stage_physical_devices

    baseline = None
    for arm in ("off", "on"):
        path = dest / f"{arm}.yaml"
        raw = yaml.safe_load(path.read_text())
        if raw.pop("enable_prefix_caching") is not (arm == "on"):
            raise ValueError(f"Wrong APC flag in {arm}")
        if baseline is not None and raw != baseline:
            raise ValueError("OFF/ON differ outside the prefix cache flag")
        baseline = raw
        cfg = load_deploy_config(path)
        if cfg.pipeline != PIPELINE or cfg.session_mode != "duplex" or cfg.async_chunk:
            raise ValueError(f"Expected the duplex Thinker-only pipeline in {arm}")
        stages = merge_pipeline_deploy(OMNI_PIPELINES[cfg.pipeline], cfg)
        if len(stages) != 1 or cfg.duplex_session.max_sessions != 1:
            raise ValueError("Expected one stage and one session")
        engine = stages[0].yaml_engine_args
        if stages[0].scheduler_cls != SCHEDULER:
            raise ValueError("Missing benchmark scheduler")
        expected = {
            "async_scheduling": False,
            "tensor_parallel_size": len(ids),
            "enable_prefix_caching": arm == "on",
            "enforce_eager": True,
            "max_num_seqs": 1,
            "dtype": "bfloat16",
            "mamba_ssm_cache_dtype": "float32",
            "model_arch": "MiniCPMO55OmniForConditionalGeneration",
        }
        for key, value in expected.items():
            if engine.get(key) != value:
                raise ValueError(f"{arm} resolved {key}={engine.get(key)!r}, expected {value!r}")
        if any(
            engine.get("hf_overrides", {}).get(key) is not False
            for key in ("duplex_cache_ref_audio", "duplex_cache_silent_prefix")
        ):
            raise ValueError("Encoder cache controls must be disabled")
        logical = stages[0].yaml_runtime["devices"]
        physical = resolve_stage_physical_devices(0, logical, visible_baseline=",".join(ids))
        if logical != ",".join(map(str, range(len(ids)))) or physical != ",".join(ids):
            raise ValueError(f"Unexpected placement {logical} -> {physical}")
        if engine.get("scheduler_prefix_policy") != POLICY:
            raise RuntimeError("GPU comparisons require the MiniCPM-o 5.5 Stage 0 prefix policy from #13173")
        print(f"{arm} {cfg.pipeline} TP{len(ids)} {logical} -> {physical}, APC={engine['enable_prefix_caching']}")
    return float(engine["gpu_memory_utilization"])


def check_devices(cuda, ids, util):
    if cuda.device_count() != len(ids):
        raise RuntimeError(f"Expected {len(ids)} visible GPUs, found {cuda.device_count()}")
    info = []
    for rank, selected in enumerate(ids):
        with cuda.device(rank):
            props = cuda.get_device_properties(rank)
            if props.major < 8 or not cuda.is_bf16_supported():
                raise RuntimeError(f"GPU {selected} requires native BF16 and compute capability >= 8.0")
            free, total = cuda.mem_get_info(rank)
            if free < util * total:
                raise RuntimeError(
                    f"GPU {selected} has {free / 2**30:.2f}/{total / 2**30:.2f} GiB free, need {util:.1%}"
                )
            uuid = "GPU-" + str(props.uuid).removeprefix("GPU-").lower()
            device_list(uuid)
            info.append(
                dict(
                    rank=rank,
                    selected=selected,
                    uuid=uuid,
                    name=props.name,
                    capability=[props.major, props.minor],
                    free_bytes=free,
                    total_bytes=total,
                )
            )
    if len({d["uuid"] for d in info}) != len(ids):
        raise RuntimeError("Two ranks refer to the same device")
    if len({tuple(d["capability"]) for d in info}) != 1:
        raise RuntimeError("Use a pair with matching compute capabilities")
    return info


def gpu_metadata(dest):
    return json.loads((dest / "devices.json").read_text())


def collect_peaks(samples, devices):
    """Track each selected card separately, including when output rows are interleaved."""
    peaks = {}
    expected = {device["uuid"] for device in devices}
    with samples.open(newline="") as f:
        for row in csv.reader(f, skipinitialspace=True):
            if len(row) != 5:
                continue
            _, uuid, used, total, _ = (v.strip() for v in row)
            uuid = "GPU-" + uuid.removeprefix("GPU-").lower()
            if uuid not in expected:
                raise RuntimeError(f"Unexpected GPU in telemetry: {uuid}")
            if used.isdigit() and total.isdigit() and 0 <= int(used) <= int(total):
                peaks[uuid] = max(peaks.get(uuid, 0), int(used))
    if peaks.keys() != expected:
        raise RuntimeError(f"Missing valid memory samples for {sorted(expected - peaks.keys())}")
    return {str(d["rank"]): peaks[d["uuid"]] for d in devices}


def main(dest):
    import torch
    import transformers
    import vllm

    import vllm_omni

    register_pipeline()
    from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5  # noqa: F401

    print(f"vllm {vllm.__version__} {vllm.__file__}, omni {vllm_omni.__version__} {vllm_omni.__file__}")
    print(f"torch {torch.__version__}, transformers {transformers.__version__}, cuda {torch.version.cuda}")
    ids = select_devices(None, os.environ["CUDA_VISIBLE_DEVICES"])
    util = check_configs(dest, ids)
    devices = check_devices(torch.cuda, ids, util)
    print(json.dumps(devices, indent=2))
    (dest / "devices.json").write_text(json.dumps(devices, indent=2) + "\n")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
