# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Materialize one shared CUDA workload with explicit backend adaptations."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import yaml

from tests.dfx.perf.scripts.experiment_metadata import file_fingerprint

ROOT = Path(__file__).resolve().parents[4]


def _one(items: list[dict], key: str, value: object) -> dict:
    matches = [item for item in items if item.get(key) == value]
    if len(matches) != 1:
        raise ValueError(f"Expected one {key}={value!r}, found {len(matches)}")
    return matches[0]


def _fingerprint(path: Path, root: Path, raw: bytes) -> dict[str, str]:
    return {"sha256": hashlib.sha256(raw).hexdigest(), "path": str(path.relative_to(root))}


def _stage(deploy: dict, stage_id: int) -> dict:
    return _one(deploy.get("stages", []), "stage_id", stage_id)


def _qwen_speech_projection(source: dict, deploy: dict, target: dict, expected: dict) -> dict:
    """Project stage 1 sampling; audit the separately configured SGLang topology."""
    cuda = deploy.get("platforms", {}).get("cuda", {})
    updates = source["server_params"].get("update", {})
    if set(updates) - {"model_runner", "async_chunk", "stages"} or source["server_params"].get("delete"):
        raise ValueError("Unsupported source deploy update/delete; review the adapter")
    if set(updates.get("stages", {})) - {"0", "1", "2"} or any(
        set(update) - {"enable_prefix_caching"} for update in updates.get("stages", {}).values()
    ):
        raise ValueError("Unsupported source stage update; review the adapter")
    if "connectors" in cuda or "async_chunk" in cuda:
        raise ValueError("Unsupported CUDA connector/async override; review the adapter")
    if sorted(stage["stage_id"] for stage in deploy["stages"]) != [0, 1, 2]:
        raise ValueError("Source stage topology changed; review the adapter")
    if len({s["stage_id"] for s in cuda.get("stages", [])}) != len(cuda.get("stages", [])) or any(
        s["stage_id"] not in (0, 1, 2) for s in cuda.get("stages", [])
    ):
        raise ValueError("CUDA stage topology changed; review the adapter")
    stages = []
    for index in range(3):
        base = _stage(deploy, index)
        platform: dict = next((s for s in cuda.get("stages", []) if s["stage_id"] == index), {})
        override = updates.get("stages", {}).get(str(index), {})
        # The DFX update rewrites the base YAML before runtime CUDA overlays.
        stage = {**base, **override, **platform}
        stage["default_sampling_params"] = {
            **base.get("default_sampling_params", {}),
            **platform.get("default_sampling_params", {}),
        }
        stages.append(stage)
    codec = deploy["connectors"]["connector_of_shared_memory"]["extra"]
    actual = {
        "model_runner": cuda.get("model_runner", updates.get("model_runner", deploy.get("model_runner"))),
        "async_chunk": updates.get("async_chunk", deploy.get("async_chunk")),
        "stage_devices": [stage.get("devices") for stage in stages],
        "stage_replicas": [stage.get("num_replicas", 1) for stage in stages],
        "stage_tp": [stage.get("tensor_parallel_size", 1) for stage in stages],
        "prefix_cache": [stage.get("enable_prefix_caching") for stage in stages],
        "codec_windows": [
            codec[key] for key in ("initial_codec_chunk_frames", "codec_chunk_frames", "codec_left_context_frames")
        ],
    }
    if actual != expected:
        raise ValueError(f"Source deployment changed; review the adapter: {actual}")
    target_stages = target["stages"]
    if target.get("config_cls") != "Qwen3OmniSpeechPipelineConfig" or target.get("processes") != {
        "code2wav": {"num_replicas": 2, "replica_devices": [1, 1]}
    }:
        raise ValueError("SGLang stage2 topology changed; review the adapter")
    if [target_stages[name].get("gpu") for name in ("thinker", "talker_ar", "code2wav")] != [0, 1, 1]:
        raise ValueError("SGLang stage placement changed; review the adapter")
    if any(
        target_stages[name].get("engine", {}).get("disable_radix_cache") is not True
        for name in ("thinker", "talker_ar")
    ):
        raise ValueError("SGLang cache policy changed; review the adapter")
    target_windows = [
        target_stages["code2wav"]["factory"][key]
        for key in ("initial_codec_chunk_frames", "stream_chunk_size", "left_context_size")
    ]
    talker_chunks = target_stages["talker_ar"]["factory"]
    if target_windows != actual["codec_windows"] or [
        talker_chunks.get("codec_coalesce_first_frames"),
        talker_chunks.get("codec_coalesce_early_frames"),
        talker_chunks.get("codec_coalesce_frames"),
    ] != [actual["codec_windows"][0], 0, actual["codec_windows"][1]]:
        raise ValueError("SGLang codec windows differ from the reviewed source")
    sampling = stages[1]["default_sampling_params"]
    mapping = {
        "seed": "seed",
        "temperature": "talker_temperature",
        "top_p": "talker_top_p",
        "top_k": "talker_top_k",
        "max_tokens": "talker_max_new_tokens",
        "repetition_penalty": "talker_repetition_penalty",
    }
    if set(sampling) - set(mapping) or set(mapping) - {"top_p"} - set(sampling):
        raise ValueError("Unsupported or incomplete stage 1 sampling; review the adapter")
    # Both audited request implementations default top_p to 1.0. Stage 2's
    # similarly named sampling fields are not Talker request settings.
    return {wire: sampling.get(field, 1.0) for field, wire in mapping.items()}


def resolve_comparison_config(adapter_path: str | Path, *, repo_root: Path = ROOT) -> list[dict]:
    root = repo_root.resolve()
    path = Path(adapter_path)
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    adapter_bytes = path.read_bytes()
    adapter = json.loads(adapter_bytes)
    if adapter["server_type"] != "sglang-omni":
        raise ValueError("This adapter profile requires the SGLang-Omni server")
    selection = adapter["source"]
    source_path = root / selection["file"]
    source_bytes = source_path.read_bytes()
    source = _one(json.loads(source_bytes), "test_name", selection["test_name"])
    workload = _one(source["benchmark_params"], "name", selection["benchmark_name"])
    if not source.get("enabled", True) or not workload.get("enabled", True):
        raise ValueError("Selected source case/workload is disabled")
    if source.get("server_type", "vllm-omni") != "vllm-omni":
        raise ValueError("Comparison source must be a vLLM-Omni CUDA case")
    if source["server_params"]["model"] != selection["model"]:
        raise ValueError("Source model changed; review the adapter")
    for field in ("backend", "endpoint"):
        if workload.get(field) != selection[field]:
            raise ValueError(f"Source {field} changed; review the adapter")
    marks = copy.deepcopy(source["mark"])
    hardware = [mark["hardware_marks"] for mark in marks if isinstance(mark, dict) and "hardware_marks" in mark]
    if len(hardware) != 1:
        raise ValueError("Expected one source hardware declaration")
    resources = hardware[0]["res"].get("cuda")
    resources = resources if isinstance(resources, list) else [resources]
    if (
        selection["hardware"]["resource"] not in resources
        or hardware[0]["num_cards"] != selection["hardware"]["num_cards"]
    ):
        raise ValueError("Source CUDA hardware changed; review the adapter")
    hardware[0]["res"] = {"cuda": selection["hardware"]["resource"]}
    params = copy.deepcopy(workload)
    for field in ("baseline", "baseline_confirmation"):
        params.pop(field, None)
    for field, change in adapter.get("benchmark_overrides", {}).items():
        if not change["reason"] or field not in params or params[field] != change["expected"]:
            raise ValueError(f"Source {field} no longer matches the reviewed override")
        params[field] = change["value"]
    server = copy.deepcopy(adapter["server_params"])
    if "model" in server:
        raise ValueError("Adapter model must be inherited from the CUDA source")
    server["model"] = source["server_params"]["model"]
    target_path = root / server["serve_args"]["config"]
    target_bytes = target_path.read_bytes()
    target = yaml.safe_load(target_bytes)
    if target["model_path"] != server["model"]:
        raise ValueError("SGLang deployment model differs from the source model")
    deploy_spec = adapter["source_deploy"]
    deploy_path = root / deploy_spec["file"]
    args = source["server_params"].get("extra_cli_args", [])
    allowed_args = {"--deploy-config", "--stage-init-timeout", "--init-timeout"}
    if (
        len(args) % 2
        or set(args[::2]) - allowed_args
        or len(args[::2]) != len(set(args[::2]))
        or "--deploy-config" not in args
    ):
        raise ValueError("Unsupported source serving arguments; review the adapter")
    if args[args.index("--deploy-config") + 1] != deploy_spec["file"]:
        raise ValueError("Source deployment path changed; review the adapter")
    if set(source["server_params"]) - {"model", "extra_cli_args", "update", "delete"}:
        raise ValueError("Unsupported source server fields; review the adapter")
    deploy_bytes = deploy_path.read_bytes()
    deploy = yaml.safe_load(deploy_bytes)
    if deploy_spec["profile"] != "qwen3-omni-speech":
        raise ValueError("Unsupported deployment adapter profile")
    sampling = _qwen_speech_projection(source, deploy, target, deploy_spec["expected"])
    if set(adapter.get("extra_body_additions", {})) & set(sampling):
        raise ValueError("Adapter request additions collide with projected stage 1 sampling")
    additions = {**adapter.get("extra_body_additions", {}), **sampling}
    extra = params.setdefault("extra_body", {})
    aliases = {"voice", "speaker", "stage_sampling_params", "tts_local_seed", "ref_audio", "ref_text"}
    if (set(extra) | set(params)) & aliases:
        raise ValueError("Source supplies speaker/reference/stage sampling controls; review the adapter")
    if set(extra) & set(additions):
        raise ValueError(f"Source now supplies adapted request fields: {sorted(set(extra) & set(additions))}")
    extra.update(additions)
    params["result_metadata"] = copy.deepcopy(adapter["result_metadata"])
    if "modalities" in extra:
        params["result_metadata"]["modalities"] = copy.deepcopy(extra["modalities"])
    params["result_metadata"]["comparison_config"] = {
        "schema_version": 1,
        "source": {
            **_fingerprint(source_path, root, source_bytes),
            "test_name": selection["test_name"],
            "benchmark_name": selection["benchmark_name"],
        },
        "adapter": _fingerprint(path, root, adapter_bytes),
        "resolver": file_fingerprint(__file__),
        "source_deploy": _fingerprint(deploy_path, root, deploy_bytes),
        "target_deploy": _fingerprint(target_path, root, target_bytes),
        "overrides": adapter.get("benchmark_overrides", {}),
        "request_additions": additions,
    }
    return [
        {
            "test_name": adapter["test_name"],
            "server_type": adapter["server_type"],
            "mark": marks,
            "server_params": server,
            "benchmark_params": [params],
        }
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    configs = resolve_comparison_config(args.adapter, repo_root=ROOT)
    evidence = configs[0]["benchmark_params"][0]["result_metadata"]["comparison_config"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for key, name in (
        ("source", "source.json"),
        ("adapter", "adapter.json"),
        ("source_deploy", "source-deploy.yaml"),
        ("target_deploy", "target-deploy.yaml"),
    ):
        raw = (ROOT / evidence[key]["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != evidence[key]["sha256"]:
            raise ValueError(f"{key} changed during materialization; retry from a fixed checkout")
        (args.output_dir / name).write_bytes(raw)
    configs[0]["server_params"]["serve_args"]["config"] = str((args.output_dir / "target-deploy.yaml").resolve())
    (args.output_dir / "resolved.json").write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
    print(args.output_dir / "resolved.json")


if __name__ == "__main__":
    main()
