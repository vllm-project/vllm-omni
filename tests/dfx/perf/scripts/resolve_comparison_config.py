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


def _workloads(source: dict, selection: dict) -> list[dict]:
    """One source case can contribute several official benches that share its server."""
    keys = [key for key in ("benchmark_name", "benchmark_names", "benchmark_match") if key in selection]
    if len(keys) != 1:
        raise ValueError("Select workloads with exactly one of benchmark_name, benchmark_names, or benchmark_match")
    if "benchmark_name" in selection:
        return [_one(source["benchmark_params"], "name", selection["benchmark_name"])]
    if "benchmark_names" in selection:
        names = selection["benchmark_names"]
        if not isinstance(names, list) or len(names) < 2 or len(set(names)) != len(names):
            raise ValueError("benchmark_names must list distinct workloads")
        return [_one(source["benchmark_params"], "name", name) for name in names]
    match = selection["benchmark_match"]
    if not match:
        raise ValueError("benchmark_match must identify one workload")
    candidates = [params for params in source["benchmark_params"] if all(params.get(k) == v for k, v in match.items())]
    if len(candidates) != 1:
        raise ValueError(f"Expected one benchmark_match={match!r}, found {len(candidates)}")
    return candidates


def _apply_benchmark_overrides(params: dict, overrides: dict, selected_names: list[str]) -> None:
    """Apply a reviewed override. A benchmarks list limits it and still rejects source drift."""
    name = params.get("name")
    for field, change in overrides.items():
        targets = change.get("benchmarks")
        if targets is not None:
            if not isinstance(targets, list) or not targets or len(set(targets)) != len(targets):
                raise ValueError(f"Override {field} must name distinct workloads")
            unknown = set(targets) - set(selected_names)
            if unknown:
                raise ValueError(f"Override {field} names workloads this adapter does not select: {sorted(unknown)}")
            if name not in targets:
                continue
        if not change.get("reason") or field not in params or params[field] != change["expected"]:
            raise ValueError(f"Source {field} no longer matches the reviewed override")
        params[field] = change["value"]


def _deploy_chain(path: Path, root: Path) -> tuple[list[dict], list[dict[str, str]]]:
    documents, evidence = [], []
    seen: set[Path] = set()
    while True:
        path = path.resolve()
        if path in seen:
            raise ValueError("Cyclic base_config inheritance")
        seen.add(path)
        raw = path.read_bytes()
        document = yaml.safe_load(raw)
        documents.append(document)
        evidence.append(_fingerprint(path, root, raw))
        if "base_config" not in document:
            return documents, evidence
        path = path.parent / document["base_config"]


def _stage(deploy: dict, stage_id: int) -> dict:
    return _one(deploy.get("stages", []), "stage_id", stage_id)


def _qwen_speech_projection(
    source: dict, deploy: dict, target: dict, expected: dict, *, layout: str = "h100-replica2"
) -> dict:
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
    if layout == "h100-session":
        return _qwen_session_h100_target(target, stages)
    target_stages = target["stages"]
    if target.get("config_cls") != "Qwen3OmniSpeechPipelineConfig":
        raise ValueError("SGLang pipeline class changed; review the adapter")
    if layout == "h100-replica2":
        if target.get("processes") != {"code2wav": {"num_replicas": 2, "replica_devices": [1, 1]}}:
            raise ValueError("SGLang stage2 topology changed; review the adapter")
        placement: list[int | list[int]] = [0, 1, 1]
    elif layout == "h100-one-replica":
        # Issue 192: one replica of each stage, Thinker on GPU 0 and Talker/Code2Wav on GPU 1.
        if "processes" in target:
            raise ValueError("H100 Qwen placement changed; review the adapter")
        placement = [0, 1, 1]
    elif layout == "npu-two-card":
        # Issue 192 keeps one code2wav on the second card. The replica2 candidate is separate.
        if "processes" in target:
            raise ValueError("NPU Qwen placement changed; review the adapter")
        for name in ("thinker", "talker_ar"):
            if target_stages[name].get("engine", {}).get("attention_backend") != "ascend":
                raise ValueError("NPU Qwen attention backend changed; review the adapter")
        placement = [0, 1, 1]
    elif layout == "npu-a3-main":
        # main platforms.npu: Thinker TP2 on 0,1 and one Talker plus one Code2Wav on 2.
        if "processes" in target:
            raise ValueError("A3 Qwen placement changed; review the adapter")
        thinker = target_stages["thinker"]
        talker = target_stages["talker_ar"]
        vocoder = target_stages["code2wav"]
        if (
            thinker.get("gpu") != [0, 1]
            or thinker.get("tp_size") != 2
            or thinker.get("gpu_memory_fraction") != 0.6
            or thinker.get("engine", {}).get("chunked_prefill_size") != 8192
            or talker.get("gpu") != 2
            or talker.get("gpu_memory_fraction") != 0.6
            or vocoder.get("gpu") != 2
            or vocoder.get("gpu_memory_fraction") != 0.3
            or vocoder.get("tp_size", 1) != 1
            or any(
                target_stages[name].get("engine", {}).get("attention_backend") != "ascend"
                for name in ("thinker", "talker_ar")
            )
        ):
            raise ValueError("A3 Qwen placement changed; review the adapter")
        placement = [[0, 1], 2, 2]
    else:
        raise ValueError(f"Unsupported Qwen target layout {layout}")
    if [target_stages[name].get("gpu") for name in ("thinker", "talker_ar", "code2wav")] != placement:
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
    return _talker_sampling(stages)


def _qwen_session_h100_target(target: dict, stages: list[dict]) -> dict:
    """Audit the official H100 session file. It already enables historical KV and async chunk."""
    target_stages = target["stages"]
    placement = [target_stages[name].get("gpu") for name in ("thinker", "talker_ar", "code2wav")]
    rendered = json.dumps(target)
    if (
        target.get("config_cls") != "Qwen3OmniSessionPipelineConfig"
        or target.get("max_sessions") != 4
        or "processes" in target
        or placement != [0, 1, 1]
        or target_stages["image_encoder"].get("gpu") != 0
        or target_stages["audio_encoder"].get("gpu") != 1
        or "disable_radix_cache" in rendered
        or "async_chunk" in rendered
    ):
        raise ValueError("Official H100 session config changed; review the adapter")
    return _talker_sampling(stages)


def _talker_sampling(stages: list[dict]) -> dict:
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


def _qwen_duplex_projection(source: dict, chain: list[dict], target: dict, expected: dict, *, layout: str) -> dict:
    """Audit the duplex deploy chain, then the reused SGLang speech layout."""
    if len(chain) != 3:
        raise ValueError("Qwen duplex deploy chain changed; review the adapter")
    duplex, codec, base = chain
    if (
        set(duplex) != {"base_config", "session_mode"}
        or duplex.get("base_config") != "qwen3_omni_moe_codec.yaml"
        or duplex.get("session_mode") != "duplex"
    ):
        raise ValueError("Qwen duplex overlay changed; review the adapter")
    codec_extra = codec.get("connectors", {}).get("connector_of_shared_memory", {}).get("extra", {})
    if (
        codec.get("base_config") != "qwen3_omni_moe.yaml"
        or codec.get("stages") != [{"stage_id": 0, "enable_prefix_caching": False}]
        or codec.get("platforms", {}).get("npu", {}).get("model_runner") != "v1"
        or codec_extra.get("codec_chunk_ramp") != [1, 2, 4, 8, 16, 25]
    ):
        raise ValueError("Qwen duplex codec parent changed; review the adapter")
    updates = source["server_params"].get("update", {})
    if updates != expected["update"] or source["server_params"].get("delete"):
        raise ValueError("Qwen duplex source deployment settings changed")
    speech_source = copy.deepcopy(source)
    speech_source["server_params"]["update"] = {
        key: value for key, value in updates.items() if key in {"model_runner", "async_chunk", "stages"}
    }
    return _qwen_speech_projection(speech_source, base, target, expected["speech"], layout=layout)


def _merged_minicpm_stages(deploy: dict, updates: dict) -> list[dict]:
    """Merge the base YAML, the case stage update, then the CUDA platform overlay."""
    cuda = deploy.get("platforms", {}).get("cuda", {})
    stages = []
    for index in range(3):
        base = _stage(deploy, index)
        platform: dict = next((stage for stage in cuda.get("stages", []) if stage.get("stage_id") == index), {})
        override = updates.get("stages", {}).get(str(index), {})
        stage = {**base, **override, **platform}
        stage["default_sampling_params"] = {
            **base.get("default_sampling_params", {}),
            **platform.get("default_sampling_params", {}),
        }
        stages.append(stage)
    for key, value in updates.items():
        prefix = "platforms.cuda.stages."
        if not key.startswith(prefix):
            continue
        index, field = key[len(prefix) :].split(".", 1)
        stages[int(index)][field] = value
    return stages


def _minicpm_direct_projection(source: dict, deploy: dict, target: dict, expected: dict, *, layout: str) -> dict:
    """Audit main's one-GPU MiniCPM deploy and the SGLang layout selected for it."""
    if deploy.get("base_config") or deploy.get("pipeline") != "minicpmo_4_5" or deploy.get("async_chunk") is not True:
        raise ValueError("MiniCPM direct deploy changed; review the adapter")
    server = source["server_params"]
    updates = server.get("update", {})
    if updates != expected["update"] or server.get("delete") != expected.get("delete"):
        raise ValueError("MiniCPM source case deployment settings changed")
    if updates.get("session_mode", deploy.get("session_mode")) != "duplex":
        raise ValueError("MiniCPM source session mode changed")
    cuda_stages = deploy.get("platforms", {}).get("cuda", {}).get("stages", [])
    if [stage.get("stage_id") for stage in cuda_stages] != [0, 1, 2]:
        raise ValueError("MiniCPM source stage topology changed")
    if [stage.get("max_num_seqs") for stage in cuda_stages] != [None, None, 8]:
        raise ValueError("MiniCPM CUDA stage capacity changed")
    stages = _merged_minicpm_stages(deploy, updates)
    devices = [stage.get("devices") for stage in stages]
    replicas = [stage.get("num_replicas", 1) for stage in stages]
    speculation = [
        stage["speculative_config"].get("method") if isinstance(stage.get("speculative_config"), dict) else None
        for stage in stages
    ]
    if devices != ["0", "0", "0,0"] or replicas != [1, 1, 2] or speculation != ["ngram", "ngram", None]:
        raise ValueError(
            f"MiniCPM source stage topology changed: devices={devices} replicas={replicas} speculation={speculation}"
        )
    if layout in {"h100-replica2", "h100-dspark"}:
        if (
            target.get("config_cls") != "MiniCPMOSpeechPipelineConfig"
            or target.get("processes") != {"code2wav": {"num_replicas": 2, "replica_devices": [0, 0]}}
            or target["stages"]["code2wav"].get("process") != "code2wav"
            or any(
                stage.get("gpu", 0) != 0 or (name != "code2wav" and "process" in stage)
                for name, stage in target["stages"].items()
            )
            or target["stages"]["thinker"]["engine"].get("disable_radix_cache") is not False
            or any(target["stages"][name]["engine"].get("max_running_requests") != 64 for name in ("thinker", "talker"))
        ):
            raise ValueError("MiniCPM target process placement or engine policy changed")
        if layout == "h100-replica2":
            thinker = target["stages"]["thinker"]["engine"]
            talker = target["stages"]["talker"]["engine"]
            if (
                thinker.get("disable_speculative_decoding")
                or thinker.get("speculative_algorithm") != "DSPARK"
                or thinker.get("speculative_draft_model_path") != "Qun1023/MiniCPM-o-4_5-thinker-DSpark-mm"
                or thinker.get("speculative_dspark_block_size") != 7
                or "speculative_draft_model_revision" in thinker
                or talker.get("speculative_algorithm")
                or talker.get("speculative_draft_model_path")
                or talker.get("disable_speculative_decoding")
            ):
                raise ValueError("MiniCPM GPU speculation no longer matches the official Thinker DSpark recipe")
        for name in ("thinker", "talker"):
            engine = target["stages"][name]["engine"]
            if layout == "h100-dspark":
                if (
                    engine.get("disable_speculative_decoding")
                    or engine.get("speculative_algorithm") != "DSPARK"
                    or not engine.get("speculative_draft_model_path")
                    or not engine.get("speculative_draft_model_revision")
                ):
                    raise ValueError(f"MiniCPM {name} requires a pinned DSpark draft")
            elif layout != "h100-replica2" and engine.get("disable_speculative_decoding") is not True:
                raise ValueError(f"MiniCPM {name} speculation changed")
    elif layout == "npu-two-card":
        stages_t = target["stages"]
        if (
            target.get("config_cls") != "MiniCPMOSpeechPipelineConfig"
            or target.get("processes")
            != {
                "talker": {"num_replicas": 2, "replica_devices": [1, 0]},
                "code2wav": {"num_replicas": 2, "replica_devices": [0, 1]},
            }
            or stages_t["thinker"].get("gpu") != 1
            or stages_t["talker"].get("process") != "talker"
            or stages_t["code2wav"].get("process") != "code2wav"
            or stages_t["thinker"]["engine"].get("disable_radix_cache") is not False
            or stages_t["talker"]["engine"].get("disable_radix_cache") is not False
            or stages_t["thinker"]["engine"].get("speculative_algorithm")
            or stages_t["talker"]["engine"].get("speculative_algorithm")
            or stages_t["thinker"]["engine"].get("disable_speculative_decoding")
            or stages_t["talker"]["engine"].get("disable_speculative_decoding")
            or stages_t["thinker"]["engine"].get("attention_backend") != "ascend"
            or stages_t["talker"]["engine"].get("attention_backend") != "ascend"
            or stages_t["thinker"]["engine"].get("max_running_requests") != 64
            or stages_t["talker"]["engine"].get("max_running_requests") != 32
        ):
            raise ValueError("NPU MiniCPM placement or engine policy changed; review the adapter")
    elif layout == "npu-replica2":
        if (
            target.get("config_cls") != "MiniCPMOSpeechPipelineConfig"
            or target.get("processes") != {"code2wav": {"num_replicas": 2, "replica_devices": [0, 0]}}
            or target["stages"]["code2wav"].get("process") != "code2wav"
            or any(
                stage.get("gpu", 0) != 0 or (name != "code2wav" and "process" in stage)
                for name, stage in target["stages"].items()
            )
            or target["stages"]["thinker"]["engine"].get("disable_radix_cache") is not False
            or any(
                target["stages"][name]["engine"].get("attention_backend") != "ascend"
                or target["stages"][name]["engine"].get("disable_speculative_decoding") is not True
                or target["stages"][name]["engine"].get("max_running_requests") != 64
                for name in ("thinker", "talker")
            )
        ):
            raise ValueError("NPU MiniCPM one-card replica placement or engine policy changed")
    else:
        raise ValueError(f"Unsupported MiniCPM target layout {layout}")
    sampling = stages[1]["default_sampling_params"]
    mapping = {
        "temperature": "talker_temperature",
        "top_p": "talker_top_p",
        "top_k": "talker_top_k",
        "repetition_penalty": "talker_repetition_penalty",
        "max_tokens": "talker_max_new_tokens",
        "seed": "seed",
    }
    if (
        set(sampling) != set(mapping) | {"detokenize", "stop_token_ids", "min_tokens"}
        or sampling["stop_token_ids"] != [1]
        or sampling["min_tokens"] != 50
        or sampling["detokenize"] is not False
        or sampling["seed"] != stages[0]["default_sampling_params"]["seed"]
    ):
        raise ValueError("MiniCPM source sampling controls changed")
    return {wire: sampling[key] for key, wire in mapping.items()}


def _minicpm_speech_projection(
    source: dict, deploy: dict, target: dict, expected: dict, parents: list[dict], *, layout: str = "h100-replica2"
) -> dict:
    """Audit the shared CUDA turn overlay and project the chat-exposed Talker controls."""
    if len(parents) != 1 or deploy.get("base_config") != "minicpmo_4_5.yaml":
        raise ValueError("MiniCPM source deployment inheritance changed")
    if (
        deploy.get("session_mode") != "turn"
        or set(deploy) != {"base_config", "session_mode", "stages", "platforms"}
        or deploy["stages"] != [{"stage_id": 0, "enable_prefix_caching": False}]
        or deploy["platforms"]["cuda"] != {"stages": [{"stage_id": 0, "kernel_config": {}, "compilation_config": {}}]}
    ):
        raise ValueError("MiniCPM turn overlay changed; review the effective source stages")
    server = source["server_params"]
    if server.get("update") != expected["update"] or server.get("delete") != expected["delete"]:
        raise ValueError("MiniCPM source case deployment settings changed")
    parent = parents[0]
    cuda = parent["platforms"]["cuda"]
    if [stage["stage_id"] for stage in parent["stages"]] != [0, 1, 2] or [
        stage["stage_id"] for stage in cuda["stages"]
    ] != [0, 1, 2]:
        raise ValueError("MiniCPM indexed source stage layout changed")
    stages = [{**_stage(parent, i), **server["update"]["stages"][str(i)], **_stage(cuda, i)} for i in range(3)]
    stages[2]["max_num_seqs"] = server["update"]["platforms.cuda.stages.2.max_num_seqs"]
    for i, stage in enumerate(stages):
        stage["default_sampling_params"] = {
            **_stage(parent, i).get("default_sampling_params", {}),
            **_stage(cuda, i).get("default_sampling_params", {}),
        }
    connector_name = "connector_of_shared_memory"
    base_connector = parent["connectors"][connector_name]
    cuda_connector = cuda.get("connectors", {}).get(connector_name, {})
    codec = {**base_connector["extra"], **cuda_connector.get("extra", {})}
    if (
        parent.get("pipeline") != "minicpmo_4_5"
        or cuda.get("model_runner", parent.get("model_runner")) != "v2"
        or cuda.get("session_mode", deploy["session_mode"]) != "turn"
        or cuda.get("async_chunk", server["update"]["async_chunk"]) is not True
        or any("async_chunk" in stage or "model_runner" in stage for stage in stages)
        or stages[1].get("speculative_config", {}).get("method") != "ngram"
        or any(stage.get("max_num_seqs") != 64 for stage in stages)
        or any(stage.get("enable_prefix_caching", parent.get("enable_prefix_caching")) for stage in stages[1:])
        or cuda_connector.get("name", base_connector["name"]) != "SharedMemoryConnector"
        or [codec.get(key) for key in ("codec_chunk_frames", "codec_left_context_frames", "initial_codec_chunk_frames")]
        != [25, 3, None]
        or stages[1].get("output_connectors") != {"to_stage_2": connector_name}
        or stages[2].get("input_connectors") != {"from_stage_1": connector_name}
    ):
        raise ValueError("MiniCPM source stage execution or codec streaming changed")
    stage_devices = [stage["devices"] for stage in stages]
    stage_replicas = [stage.get("num_replicas", 1) for stage in stages]
    if (
        len(parent["stages"]) != 3
        or len(cuda["stages"]) != 3
        or stage_devices != ["0", "0", "0,0"]
        or stage_replicas != [1, 1, 2]
        or any(stage.get("tensor_parallel_size", 1) != 1 for stage in stages)
    ):
        raise ValueError("MiniCPM source stage topology changed")
    if layout == "h100-replica2":
        if (
            target["config_cls"] != "MiniCPMOSpeechPipelineConfig"
            or target["processes"] != {"code2wav": {"num_replicas": 2, "replica_devices": [0, 0]}}
            or target["stages"]["code2wav"].get("process") != "code2wav"
            or any(
                stage.get("gpu", 0) != 0 or (name != "code2wav" and "process" in stage)
                for name, stage in target["stages"].items()
            )
            or target["stages"]["thinker"]["engine"].get("disable_radix_cache") is not False
            or any(
                target["stages"][name]["engine"].get("disable_speculative_decoding") is not True
                or target["stages"][name]["engine"].get("max_running_requests") != 64
                for name in ("thinker", "talker")
            )
        ):
            raise ValueError("MiniCPM target process placement or engine policy changed")
    elif layout == "npu-two-card":
        stages_t = target["stages"]
        if (
            "processes" in target
            or target.get("config_cls") != "MiniCPMOSpeechPipelineConfig"
            or stages_t["thinker"].get("gpu") != 0
            or stages_t["talker"].get("gpu") != 0
            or stages_t["code2wav"].get("gpu") != 1
            or stages_t["code2wav"].get("process") != "code2wav"
            or stages_t["thinker"]["engine"].get("disable_radix_cache") is not False
            or any(
                stages_t[name]["engine"].get("attention_backend") != "ascend"
                or stages_t[name]["engine"].get("disable_speculative_decoding") is not True
                or stages_t[name]["engine"].get("max_running_requests") != 64
                for name in ("thinker", "talker")
            )
        ):
            raise ValueError("NPU MiniCPM placement or engine policy changed; review the adapter")
    else:
        raise ValueError(f"Unsupported MiniCPM target layout {layout}")
    # CUDA adds stop_token_ids to the base Talker sampler. The model uses codec
    # EOS internally. Its 50-token minimum is a default, not a chat API field.
    sampling = stages[1]["default_sampling_params"]
    mapping = {
        "temperature": "talker_temperature",
        "top_p": "talker_top_p",
        "top_k": "talker_top_k",
        "repetition_penalty": "talker_repetition_penalty",
        "max_tokens": "talker_max_new_tokens",
        "seed": "seed",
    }
    if (
        set(sampling) != set(mapping) | {"detokenize", "stop_token_ids", "min_tokens"}
        or sampling["stop_token_ids"] != [1]
        or sampling["min_tokens"] != 50
        or sampling["detokenize"] is not False
        or sampling["seed"] != stages[0]["default_sampling_params"]["seed"]
    ):
        raise ValueError("MiniCPM source sampling controls changed")
    return {wire: sampling[key] for key, wire in mapping.items()}


def _load_structured(path: Path) -> tuple[dict, bytes]:
    raw = path.read_bytes()
    if path.suffix == ".json":
        loaded = json.loads(raw)
    else:
        loaded = yaml.safe_load(raw)
    if not isinstance(loaded, dict):
        raise ValueError(f"Expected a mapping in {path}")
    return loaded, raw


def _speech_projection(source: dict, spec: dict, target: dict, root: Path) -> tuple[dict, list[dict[str, str]]]:
    """Audit a vLLM speech deploy chain and the SGLang layout selected by profile."""
    profile = spec["profile"]
    deploy_path = root / spec["file"]
    args = list(source["server_params"].get("extra_cli_args", []))
    if profile.startswith("minicpm-o-speech") or profile.startswith("minicpm-o-direct"):
        if args.count("--trust-remote-code") != 1:
            raise ValueError("MiniCPM source trust-remote-code setting changed")
        args = [arg for arg in args if arg != "--trust-remote-code"]
    allowed_args = {"--deploy-config", "--stage-init-timeout", "--init-timeout"}
    if (
        len(args) % 2
        or set(args[::2]) - allowed_args
        or len(args[::2]) != len(set(args[::2]))
        or "--deploy-config" not in args
    ):
        raise ValueError("Unsupported source serving arguments; review the adapter")
    if args[args.index("--deploy-config") + 1] != spec["file"]:
        raise ValueError("Source deployment path changed; review the adapter")
    if set(source["server_params"]) - {"model", "extra_cli_args", "update", "delete"}:
        raise ValueError("Unsupported source server fields; review the adapter")
    if profile in {"qwen3-omni-duplex-h100", "qwen3-omni-duplex-npu"}:
        chain, evidence = _deploy_chain(deploy_path, root)
        layout = "npu-a3-main" if profile == "qwen3-omni-duplex-npu" else "h100-one-replica"
        return _qwen_duplex_projection(source, chain, target, spec["expected"], layout=layout), evidence
    deploy_chain, evidence = _deploy_chain(deploy_path, root)
    deploy = deploy_chain[0]
    if profile == "qwen3-omni-speech-npu":
        layout = "npu-a3-main"
    elif profile == "qwen3-omni-speech-h100":
        layout = "h100-one-replica"
    elif profile == "qwen3-omni-session-h100":
        layout = "h100-session"
    elif profile.endswith("-npu"):
        layout = "npu-two-card"
    else:
        layout = "h100-replica2"
    if profile.startswith("qwen3-omni-speech") or profile == "qwen3-omni-session-h100":
        if len(deploy_chain) != 1:
            raise ValueError("Qwen source deploy inheritance needs adapter review")
        sampling = _qwen_speech_projection(source, deploy, target, spec["expected"], layout=layout)
    elif profile in {
        "minicpm-o-direct",
        "minicpm-o-direct-dspark",
        "minicpm-o-direct-npu",
        "minicpm-o-direct-npu-replica2",
    }:
        if len(deploy_chain) != 1:
            raise ValueError("MiniCPM direct deploy inheritance needs adapter review")
        if profile == "minicpm-o-direct-dspark":
            direct_layout = "h100-dspark"
        elif profile == "minicpm-o-direct-npu-replica2":
            direct_layout = "npu-replica2"
        elif profile.endswith("-npu"):
            direct_layout = "npu-two-card"
        else:
            direct_layout = "h100-replica2"
        sampling = _minicpm_direct_projection(source, deploy, target, spec["expected"], layout=direct_layout)
    elif profile.startswith("minicpm-o-speech"):
        sampling = _minicpm_speech_projection(source, deploy, target, spec["expected"], deploy_chain[1:], layout=layout)
    else:
        raise ValueError("Unsupported speech adapter profile")
    return sampling, evidence


def _qwen3_tts_projection(source: dict, target: dict, expected: dict, *, ascend: bool) -> dict:
    """Audit the shared two-card Qwen3-TTS stage split. There is no base deploy YAML."""
    params = source["server_params"]
    if set(params) - {"model", "stage_overrides"}:
        raise ValueError("Unsupported Qwen3-TTS source server fields; review the adapter")
    if params.get("stage_overrides") != expected["stage_overrides"]:
        raise ValueError("Qwen3-TTS source stage placement changed; review the adapter")
    stages = target["stages"]
    engine = stages["tts_engine"]
    vocoder = stages["vocoder"]
    if (
        target.get("config_cls") != "Qwen3TTSPipelineConfig"
        or set(stages) != {"tts_engine", "vocoder"}
        or engine.get("gpu") != 0
        or engine.get("process") != "pipeline"
        or vocoder.get("gpu") != 1
        or vocoder.get("process") != "vocoder"
        or (ascend and engine.get("engine", {}).get("attention_backend") != "ascend")
        or (not ascend and "engine" in engine)
    ):
        raise ValueError("Qwen3-TTS placement changed; review the adapter")
    return {}


DIFFUSION_PROFILES = {
    "hunyuan-image-ar-dit-npu",
    "hunyuan-image-dit-npu",
    "hunyuan-image-ar-dit",
    "hunyuan-image-dit",
    "qwen-image-21-turbo",
    "minimax-h3-image",
}


def _diffusion_projection(source: dict, target: dict, spec: dict, root: Path) -> tuple[dict, list[dict[str, str]]]:
    """Audit one vLLM diffusion case and the SGLang flag set that must stay aligned with it."""
    params = source["server_params"]
    if set(params) - {"model", "serve_args", "stage_overrides", "update"}:
        raise ValueError("Unsupported diffusion source server fields; review the adapter")
    expected = spec["expected"]
    if params.get("serve_args") != expected["serve_args"]:
        raise ValueError("Source diffusion serve args changed; review the adapter")
    if params.get("stage_overrides") != expected.get("stage_overrides"):
        raise ValueError("Source diffusion stage overrides changed; review the adapter")
    if params.get("update") != expected.get("update"):
        raise ValueError("Source diffusion deploy update changed; review the adapter")
    serve_args = target.get("serve_args")
    if serve_args != spec["target_serve_args"] or "quantization" in serve_args:
        raise ValueError("SGLang diffusion target changed or copies CUDA quantization; review the adapter")
    evidence: list[dict[str, str]] = []
    deploy_name = params.get("serve_args", {}).get("deploy-config")
    if deploy_name:
        deploy_path = root / deploy_name
        raw = deploy_path.read_bytes()
        document = yaml.safe_load(raw)
        if document.get("pipeline") != spec.get("expected_pipeline"):
            raise ValueError("Source diffusion pipeline changed; review the adapter")
        evidence.append(_fingerprint(deploy_path, root, raw))
    elif spec.get("expected_pipeline"):
        raise ValueError("Source diffusion deploy path disappeared; review the adapter")
    return {}, evidence


def _apply_hardware(hardware: dict, selection: dict, adapter: dict) -> None:
    platform = selection["hardware"].get("platform", "cuda")
    declared = hardware["res"].get(platform)
    declared = declared if isinstance(declared, list) else [declared]
    if selection["hardware"]["resource"] not in declared or hardware["num_cards"] != selection["hardware"]["num_cards"]:
        raise ValueError("Source hardware changed; review the adapter")
    hardware["res"] = {platform: selection["hardware"]["resource"]}
    override = adapter.get("hardware_override")
    if not override:
        return
    expected = {
        "platform": platform,
        "resource": selection["hardware"]["resource"],
        "num_cards": selection["hardware"]["num_cards"],
    }
    value = override.get("value", {})
    card_count_changed = value.get("num_cards") != expected["num_cards"]
    if (
        not override.get("reason")
        or override.get("expected") != expected
        or set(value) != {"platform", "resource", "num_cards"}
        or (card_count_changed and not override.get("card_count_reason"))
    ):
        raise ValueError("Hardware override no longer matches the reviewed source card count")
    hardware["res"] = {value["platform"]: value["resource"]}
    hardware["num_cards"] = value["num_cards"]


def resolve_comparison_config(adapter_path: str | Path, *, repo_root: Path = ROOT) -> list[dict]:
    root = repo_root.resolve()
    path = Path(adapter_path)
    path = path.resolve() if path.is_absolute() else (root / path).resolve()
    adapter_bytes = path.read_bytes()
    adapter = json.loads(adapter_bytes)
    if adapter["server_type"] not in {"sglang-omni", "sglang-diffusion"}:
        raise ValueError("This adapter profile requires an SGLang server")
    selection = adapter["source"]
    source_path = root / selection["file"]
    source_bytes = source_path.read_bytes()
    source = _one(json.loads(source_bytes), "test_name", selection["test_name"])
    workloads = _workloads(source, selection)
    if not source.get("enabled", True) or any(not workload.get("enabled", True) for workload in workloads):
        raise ValueError("Selected source case/workload is disabled")
    if source.get("server_type", "vllm-omni") != "vllm-omni":
        raise ValueError("Comparison source must be a vLLM-Omni case")
    if source["server_params"]["model"] != selection["model"]:
        raise ValueError("Source model changed; review the adapter")
    for workload in workloads:
        for field in ("backend", "endpoint"):
            expected = selection[field]
            actual = workload.get(field)
            if isinstance(expected, list):
                if actual not in expected:
                    raise ValueError(f"Source {field} changed; review the adapter")
            elif actual != expected:
                raise ValueError(f"Source {field} changed; review the adapter")
    if isinstance(selection.get("endpoint"), list):
        seen = {workload.get("endpoint") for workload in workloads}
        if seen != set(selection["endpoint"]):
            raise ValueError("Selected workloads do not cover the reviewed endpoints")
    marks = copy.deepcopy(source["mark"])
    hardware = [mark["hardware_marks"] for mark in marks if isinstance(mark, dict) and "hardware_marks" in mark]
    if len(hardware) != 1:
        raise ValueError("Expected one source hardware declaration")
    _apply_hardware(hardware[0], selection, adapter)
    selected_names = [workload.get("name") for workload in workloads]
    prepared: list[dict] = []
    for workload in workloads:
        params = copy.deepcopy(workload)
        for field in ("baseline", "baseline_confirmation"):
            params.pop(field, None)
        _apply_benchmark_overrides(params, adapter.get("benchmark_overrides", {}), selected_names)
        for field, addition in adapter.get("benchmark_additions", {}).items():
            if (
                not addition["reason"]
                or field in params
                or field in {"baseline", "baseline_confirmation", "result_metadata"}
            ):
                raise ValueError(f"Source already supplies or owns added benchmark field {field}")
            params[field] = copy.deepcopy(addition["value"])
        prepared.append(params)
    server = copy.deepcopy(adapter["server_params"])
    if "model" in server:
        raise ValueError("Adapter model must be inherited from the CUDA source")
    server["model"] = source["server_params"]["model"]
    target_path = root / server["serve_args"]["config"]
    target, target_bytes = _load_structured(target_path)
    if target["model_path"] != server["model"]:
        raise ValueError("SGLang deployment model differs from the source model")
    deploy_spec = adapter["source_deploy"]
    profile = deploy_spec["profile"]
    if profile in {
        "qwen3-omni-speech",
        "qwen3-omni-speech-h100",
        "qwen3-omni-session-h100",
        "qwen3-omni-speech-npu",
        "qwen3-omni-duplex-h100",
        "qwen3-omni-duplex-npu",
        "minicpm-o-speech",
        "minicpm-o-speech-npu",
        "minicpm-o-direct",
        "minicpm-o-direct-dspark",
        "minicpm-o-direct-npu",
        "minicpm-o-direct-npu-replica2",
    }:
        sampling, deploy_evidence = _speech_projection(source, deploy_spec, target, root)
    elif profile in {"qwen3-tts", "qwen3-tts-cuda"}:
        sampling, deploy_evidence = (
            _qwen3_tts_projection(source, target, deploy_spec["expected"], ascend=profile == "qwen3-tts"),
            [],
        )
    elif profile in DIFFUSION_PROFILES:
        sampling, deploy_evidence = _diffusion_projection(source, target, deploy_spec, root)
        # The shared YAML is what A3 also loads. H100 FP8 is applied only after that audit.
        server["serve_args"] = copy.deepcopy(target["serve_args"])
        overlay = deploy_spec.get("serve_arg_overlay")
        if profile.endswith("-npu"):
            if overlay:
                raise ValueError("A3 diffusion adapters must not overlay quantization onto the shared YAML")
        elif profile.startswith("hunyuan-"):
            if overlay != {"quantization": "fp8"}:
                raise ValueError("H100 Hunyuan comparison must pass --quantization fp8")
            server["serve_args"] = {**server["serve_args"], **overlay}
        elif overlay:
            raise ValueError("This diffusion adapter must not overlay quantization")
    else:
        raise ValueError("Unsupported deployment adapter profile")
    comparison = {
        "schema_version": 1,
        "source": {
            **_fingerprint(source_path, root, source_bytes),
            "test_name": selection["test_name"],
            **{
                key: selection[key]
                for key in ("benchmark_name", "benchmark_names", "benchmark_match")
                if key in selection
            },
        },
        "adapter": _fingerprint(path, root, adapter_bytes),
        "resolver": file_fingerprint(__file__),
        "source_deploy": deploy_evidence[0] if deploy_evidence else None,
        "source_deploy_bases": deploy_evidence[1:],
        "target_deploy": _fingerprint(target_path, root, target_bytes),
        "overrides": adapter.get("benchmark_overrides", {}),
        "benchmark_additions": adapter.get("benchmark_additions", {}),
        "extra_body_overrides": adapter.get("extra_body_overrides", {}),
    }
    if adapter.get("hardware_override"):
        comparison["hardware_override"] = copy.deepcopy(adapter["hardware_override"])
    aliases = {"voice", "speaker", "stage_sampling_params", "tts_local_seed", "ref_audio", "ref_text"}
    for params in prepared:
        request_sampling = {} if params.get("endpoint") == "/v1/realtime" else dict(sampling)
        for field, change in adapter.get("extra_body_overrides", {}).items():
            if (
                not isinstance(change, dict)
                or not change.get("reason")
                or "value" not in change
                or request_sampling.get(field) != change.get("expected")
            ):
                raise ValueError(f"Projected request field {field} no longer matches the reviewed override")
            request_sampling[field] = change["value"]
        if set(adapter.get("extra_body_additions", {})) & set(request_sampling):
            raise ValueError("Adapter request additions collide with projected stage 1 sampling")
        additions = {**adapter.get("extra_body_additions", {}), **request_sampling}
        extra = params.get("extra_body", {})
        if not isinstance(extra, dict):
            raise ValueError("Source extra_body changed; review the adapter")
        if (set(extra) | set(params)) & aliases:
            raise ValueError("Source supplies speaker/reference/stage sampling controls; review the adapter")
        if set(extra) & set(additions):
            raise ValueError(f"Source now supplies adapted request fields: {sorted(set(extra) & set(additions))}")
        if additions:
            extra = params.setdefault("extra_body", {})
            extra.update(additions)
        params["result_metadata"] = copy.deepcopy(adapter["result_metadata"])
        if "modalities" in extra:
            params["result_metadata"]["modalities"] = copy.deepcopy(extra["modalities"])
        recorded = copy.deepcopy(comparison)
        recorded["source"]["benchmark_name"] = params.get("name")
        recorded["request_additions"] = additions
        params["result_metadata"]["comparison_config"] = recorded
    return [
        {
            "test_name": adapter["test_name"],
            "server_type": adapter["server_type"],
            "mark": marks,
            "server_params": server,
            "benchmark_params": prepared,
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
    snapshots = [("source", "source.json"), ("adapter", "adapter.json")]
    if evidence.get("source_deploy"):
        snapshots.append(("source_deploy", "source-deploy" + Path(evidence["source_deploy"]["path"]).suffix))
    target_name = "target-deploy" + Path(evidence["target_deploy"]["path"]).suffix
    snapshots.append(("target_deploy", target_name))
    for key, name in snapshots:
        raw = (ROOT / evidence[key]["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != evidence[key]["sha256"]:
            raise ValueError(f"{key} changed during materialization; retry from a fixed checkout")
        (args.output_dir / name).write_bytes(raw)
    for index, entry in enumerate(evidence["source_deploy_bases"]):
        raw = (ROOT / entry["path"]).read_bytes()
        if hashlib.sha256(raw).hexdigest() != entry["sha256"]:
            raise ValueError("Source deploy base changed during materialization; retry from a fixed checkout")
        (args.output_dir / f"source-deploy-base-{index}.yaml").write_bytes(raw)
    if "config" in configs[0]["server_params"].get("serve_args", {}):
        configs[0]["server_params"]["serve_args"]["config"] = str((args.output_dir / target_name).resolve())
    (args.output_dir / "resolved.json").write_text(json.dumps(configs, indent=2) + "\n", encoding="utf-8")
    print(args.output_dir / "resolved.json")


if __name__ == "__main__":
    main()
