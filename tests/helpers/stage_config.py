# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Config/message construction helpers used by tests."""

import atexit
import os
import tempfile
from pathlib import Path
from typing import Any

import yaml

from vllm_omni.config.stage_config import load_deploy_config, resolve_deploy_yaml


def modify_stage_config(
    yaml_path: str,
    updates: dict[str, Any] | None = None,
    deletes: dict[str, Any] | None = None,
) -> str:
    """
    Modify configurations in a YAML file, supporting both top-level and stage-specific modifications,
    including addition, modification, and deletion of configurations.

    Args:
        yaml_path: Path to the YAML configuration file.
        updates: Dictionary containing both top-level and stage-specific modifications to add or update.
                Format: {
                    'async_chunk': True,
                    'stages': {
                        0: {'max_model_len': 5800},
                        1: {'max_num_seqs': 2}
                    }
                }
        deletes: Dictionary containing configurations to delete.
                Format: {
                    'old_config': None,  # Delete entire key
                    'stages': {
                        0: ['old_param'],
                        1: ['unused_setting']
                    }
                }

    Returns:
        str: Path to the newly created modified YAML file with timestamp suffix.
    """
    path = Path(yaml_path)
    if not path.exists():
        raise FileNotFoundError(f"yaml does not exist: {path}")

    try:
        config = resolve_deploy_yaml(path)
    except Exception as e:
        raise ValueError(f"Cannot parse YAML file: {e}")

    # Helper function to apply update
    def apply_update(config_dict: dict, key_path: str, value: Any) -> None:
        """Apply update to dictionary using dot-separated path."""
        # Handle direct list assignment (e.g., engine_input_source: [1, 2])
        if "." not in key_path:
            # Simple key, set directly
            config_dict[key_path] = value
            return

        current = config_dict
        keys = key_path.split(".")

        for i in range(len(keys) - 1):
            key = keys[i]

            # Handle list indices
            if key.isdigit() and isinstance(current, list):
                index = int(key)
                if index < 0:
                    raise ValueError(f"Negative list index not allowed: {index}")
                if index >= len(current):
                    # Expand list if needed
                    while len(current) <= index:
                        # If we need to go deeper (more keys after this), create a dict
                        # Otherwise, create None placeholder
                        current.append({} if i < len(keys) - 2 else None)
                current = current[index]
            elif isinstance(current, dict):
                # Handle dictionary keys
                if key not in current:
                    # If there are more keys after this, create appropriate structure
                    if i < len(keys) - 1:
                        # Check if next key is a digit (list index) or string (dict key)
                        if keys[i + 1].isdigit():
                            current[key] = []
                        else:
                            current[key] = {}
                    else:
                        # This is the last key, create based on value type
                        current[key] = [] if isinstance(value, list) else {}
                elif not isinstance(current[key], (dict, list)) and i < len(keys) - 1:
                    # If current value is not dict/list but we need to go deeper, replace it
                    if keys[i + 1].isdigit():
                        current[key] = []
                    else:
                        current[key] = {}
                current = current[key]
            else:
                # Current is not a dict or list, cannot traverse further
                raise TypeError(
                    f"Cannot access {'.'.join(keys[: i + 1])} as a dict/list. It's a {type(current).__name__}"
                )

        # Set the final value
        last_key = keys[-1]
        if isinstance(current, list) and last_key.isdigit():
            # Setting a value in a list by index
            index = int(last_key)
            if index < 0:
                raise ValueError(f"Negative list index not allowed: {index}")
            if index >= len(current):
                # Expand list if needed
                while len(current) <= index:
                    current.append(None)
            current[index] = value
        elif isinstance(current, dict):
            # Special case: if the value is a list and we're setting a top-level key
            # Example: updating engine_input_source with [1, 2]
            current[last_key] = value
        else:
            # Current is not a dict, cannot set key
            raise TypeError(f"Cannot set value at {key_path}. Current type is {type(current).__name__}, expected dict.")

    # Helper function to delete by path
    def delete_by_path(config_dict: dict, path: str) -> None:
        """Delete configuration by dot-separated path."""
        if not path:
            return

        current = config_dict
        keys = path.split(".")

        # Traverse to the parent
        for i in range(len(keys) - 1):
            key = keys[i]

            # Handle list indices
            if key.isdigit() and isinstance(current, list):
                index = int(key)
                if index < 0 or index >= len(current):
                    raise KeyError(f"List index {index} out of bounds")
                current = current[index]
            elif isinstance(current, dict):
                if key not in current:
                    raise KeyError(f"Path {'.'.join(keys[: i + 1])} does not exist")
                current = current[key]
            else:
                raise TypeError(
                    f"Cannot access {'.'.join(keys[: i + 1])} as a dict/list. It's a {type(current).__name__}"
                )

        # Delete the item
        last_key = keys[-1]

        if isinstance(current, list) and last_key.isdigit():
            index = int(last_key)
            if index < 0 or index >= len(current):
                raise KeyError(f"List index {index} out of bounds")
            del current[index]
        elif isinstance(current, dict) and last_key in current:
            del current[last_key]
        else:
            print(f"Path {path} does not exist")

    stages = get_stage_entries(config)

    # Apply deletions first
    if deletes:
        for key, value in deletes.items():
            if key == "stages":
                if value and isinstance(value, dict):
                    for stage_id, delete_paths in value.items():
                        if not delete_paths:
                            continue

                        # Find stage by ID
                        target_stage = None
                        for stage in stages:
                            if stage.get("stage_id") == int(stage_id):
                                target_stage = stage
                                break

                        if target_stage is None:
                            continue

                        # Delete specified paths in this stage
                        # Avoid shadowing the original YAML Path used for the output filename below.
                        for delete_path in delete_paths:
                            if delete_path:  # Skip empty paths
                                delete_by_path(target_stage, delete_path)
            elif "." in key:
                # Delete using dot-separated path
                delete_by_path(config, key)
            elif value is None and key in config:
                # Delete entire key
                del config[key]

    # Apply updates
    if updates:
        for key, value in updates.items():
            if key == "stages":
                if value and isinstance(value, dict):
                    for stage_id, stage_updates in value.items():
                        # Find stage by ID
                        target_stage = None
                        for stage in stages:
                            if stage.get("stage_id") == int(stage_id):
                                target_stage = stage
                                break

                        if target_stage is None:
                            available_ids = [s.get("stage_id") for s in stages if "stage_id" in s]
                            raise KeyError(f"Stage ID {stage_id} not found, available: {available_ids}")

                        # Apply updates to this stage
                        for update_path, val in stage_updates.items():
                            # Check if this is a simple key (not dot-separated)
                            # Example: 'engine_input_source' vs nested 'default_sampling_params.max_tokens'
                            if "." not in update_path:
                                # Direct key assignment (e.g., updating a list value)
                                target_stage[update_path] = val
                            else:
                                # Dot-separated path (e.g., nested dict access)
                                apply_update(target_stage, update_path, val)
            elif "." in key:
                # Apply using dot-separated path
                apply_update(config, key, value)
            else:
                # Direct top-level key
                config[key] = value

    # The copy lives in a temporary directory; keep inheritance anchored to
    # the source deploy rather than resolving its relative base under /tmp.
    if base_config := config.get("base_config"):
        config["base_config"] = str((path.parent / base_config).resolve())

    # Unique suffix: multiple modify_stage_config calls in one process often run
    # within the same second (e.g. test_qwen3_omni_expansion imports both
    # get_chunk_config and get_batch_token_config). int(time.time()) would collide
    # and the later write would overwrite the earlier YAML on disk.
    # Keep generated configs outside the repo and delete them when pytest exits.
    output_fd, output_path = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".yaml")
    atexit.register(Path(output_path).unlink, missing_ok=True)

    with os.fdopen(output_fd, "w", encoding="utf-8") as f:
        yaml.dump(config, f, default_flow_style=None, sort_keys=False, allow_unicode=True, indent=2)

    return str(output_path)


def write_deploy_overlay(base_path: str, overlay: dict[str, Any]) -> str:
    """Write a deploy overlay inheriting ``base_path`` and return its path.

    For deploy YAMLs that are themselves overlays (``modify_stage_config`` only
    updates stages the file already lists, and its temp copy would break a
    relative ``base_config``). Stage entries merge by ``stage_id``.
    """
    path = Path(base_path).resolve()
    if not path.exists():
        raise FileNotFoundError(f"yaml does not exist: {path}")
    output_fd, output_path = tempfile.mkstemp(prefix=f"{path.stem}_", suffix=".yaml")
    atexit.register(Path(output_path).unlink, missing_ok=True)
    with os.fdopen(output_fd, "w", encoding="utf-8") as f:
        yaml.dump({"base_config": str(path), **overlay}, f, default_flow_style=None, sort_keys=False)
    return str(output_path)


# ``stage_config.py`` lives under ``tests/helpers/``; repo root is three parents up.
_REPO_ROOT = Path(__file__).resolve().parent.parent.parent
_DEPLOY_DIR = _REPO_ROOT / "vllm_omni" / "deploy"
_CI_GENERATED_DIR = _REPO_ROOT / "tests" / ".ci_generated"


def _npu_eager_compilation_config() -> dict[str, Any]:
    return {"mode": 0, "cudagraph_mode": "NONE", "custom_ops": ["all"]}


# CI overlays as Python dicts (LSP-friendly). Materialized on demand to
# tests/.ci_generated/<model>.yaml via get_deploy_config_path("ci/<name>.yaml").
_CI_OVERLAYS: dict[str, dict[str, Any]] = {
    "voxcpm2": {
        "base_config": "voxcpm2.yaml",
        # Run-level test modifiers inspect the raw overlay before resolving its
        # base config. Keep a stage-id anchor so those modifiers can preserve
        # the inherited stage when applying CI-only stage settings.
        "stages": [{"stage_id": 0}],
        "platforms": {
            "rocm": {
                "stages": [
                    {
                        "stage_id": 0,
                        # Qualify vLLM's native ROCm attention path for transcript
                        # quality without changing the production deploy profile.
                        "attention_backend": "ROCM_ATTN",
                        # MI325 qualification currently produces corrupted speech
                        # when VoxCPM2's internal Inductor path and LocDiT rewrites
                        # are active. Keep this correctness-first compatibility
                        # profile CI-only while preserving production and CUDA
                        # defaults. Re-enable each optimization independently after
                        # it passes transcript-quality qualification on ROCm.
                        "engine_extras": {
                            "hf_overrides": {
                                "voxcpm2_runtime_config": {
                                    "enable_torch_compile": False,
                                    "enable_loc_dit_fused_qkv": False,
                                    "enable_loc_dit_fused_mlp": False,
                                    "enable_loc_dit_zero_dt_cache": False,
                                    "enable_loc_dit_skip_qkv_contig": False,
                                },
                            },
                        },
                    },
                ],
            },
        },
    },
    "qwen2_5_omni": {
        "base_config": "qwen2_5_omni.yaml",
        "async_chunk": False,
        "stages": [
            {
                "stage_id": 0,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "max_num_seqs": 1,
                # Shared overlay: Thinker owns one card; some consumers have only two.
                # Native V2's 16K context did not fit one L4 at 0.95 in the rc3 run.
                # The four-card documentation suite adds TP2 locally; keep it there.
                "gpu_memory_utilization": 0.95,
                "skip_mm_profiling": True,
                "default_sampling_params": {"max_tokens": 128},
            },
            {
                "stage_id": 1,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.4,
                "skip_mm_profiling": True,
                "default_sampling_params": {"max_tokens": 4096},
            },
            {
                "stage_id": 2,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.5,
                "max_num_batched_tokens": 8192,
                "max_model_len": 8192,
                "devices": "2",
                "default_sampling_params": {"max_tokens": 8192},
            },
        ],
        "platforms": {
            "rocm": {
                # ROCm documentation examples request two cards. Share the
                # Talker's card with Code2Wav and reserve its DiT workspace.
                "stages": [
                    {"stage_id": 0, "gpu_memory_utilization": 0.9},
                    {"stage_id": 1, "gpu_memory_utilization": 0.3},
                    {"stage_id": 2, "devices": "1"},
                ],
            },
            "xpu": {
                "stages": [
                    {
                        "stage_id": 0,
                        "gpu_memory_utilization": 0.9,
                        "max_num_batched_tokens": 16384,
                        "max_model_len": 16384,
                    },
                    {
                        "stage_id": 1,
                        "gpu_memory_utilization": 0.5,
                        "default_sampling_params": {"max_tokens": 2048},
                    },
                    {
                        "stage_id": 2,
                        "gpu_memory_utilization": 0.3,
                        "max_num_batched_tokens": 4096,
                        "max_model_len": 4096,
                        # Shares the talker's card, as the base XPU deploy and
                        # the ROCm overlay above do: 0.5 + 0.3 of one card, so
                        # the whole pipeline fits on two.
                        "devices": "1",
                    },
                ],
            },
        },
    },
    "qwen3_omni_moe": {
        "base_config": "qwen3_omni_moe.yaml",
        "async_chunk": False,
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 5,
                "max_model_len": 32768,
                "mm_processor_cache_gb": 0,
                "default_sampling_params": {"max_tokens": 150, "ignore_eos": False},
            },
            {
                "stage_id": 1,
                "max_num_seqs": 5,
                "gpu_memory_utilization": 0.5,
                "max_model_len": 32768,
                "default_sampling_params": {"max_tokens": 1000},
            },
            {
                "stage_id": 2,
                "max_num_seqs": 5,
                "default_sampling_params": {"max_tokens": 2000},
            },
        ],
        "platforms": {
            "xpu": {
                "stages": [
                    {
                        "stage_id": 0,
                        "gpu_memory_utilization": 0.85,
                        "max_num_seqs": 1,
                        "tensor_parallel_size": 4,
                        "enforce_eager": True,
                        "max_num_batched_tokens": 4096,
                        "max_model_len": 4096,
                        "max_cudagraph_capture_size": 0,
                        "skip_mm_profiling": True,
                        "devices": "0,1,2,3",
                        "default_sampling_params": {"max_tokens": 100, "ignore_eos": False},
                    },
                    {
                        "stage_id": 1,
                        "gpu_memory_utilization": 0.6,
                        "max_num_seqs": 1,
                        "enforce_eager": True,
                        "max_num_batched_tokens": 4096,
                        "max_model_len": 4096,
                        "max_cudagraph_capture_size": 0,
                        "skip_mm_profiling": True,
                        "devices": "4",
                    },
                    {
                        "stage_id": 2,
                        "gpu_memory_utilization": 0.3,
                        "max_num_seqs": 1,
                        "max_num_batched_tokens": 100000,
                        "max_cudagraph_capture_size": 0,
                        "skip_mm_profiling": True,
                        "devices": "5",
                        "default_sampling_params": {"max_tokens": 2000},
                    },
                ],
            },
        },
    },
    "qwen3_omni_moe_colocate_async": {
        "base_config": "qwen3_omni_moe_thinking.yaml",
        "stages": [
            {
                "stage_id": 0,
                "enable_sleep_mode": True,
                "enforce_eager": True,
                "trust_remote_code": True,
                "tensor_parallel_size": 1,
                "devices": "0",
                "max_num_seqs": 1,
                "max_model_len": 8192,
                "max_num_batched_tokens": 8192,
                "enable_prefix_caching": False,
                "skip_mm_profiling": True,
            },
        ],
        "platforms": {
            "rocm": {
                "stages": [
                    {
                        "stage_id": 0,
                        # This control-plane test needs only 8K tokens. On MI300,
                        # percentage sizing attempted a ~125 GiB KV allocation
                        # after the 64.5 GiB model load and then failed while
                        # allocating the cache. Keep CUDA's existing sizing and
                        # give only ROCm a bounded cache with ample headroom.
                        "gpu_memory_utilization": None,
                        "kv_cache_memory_bytes": 2 * 1024**3,
                    },
                ],
            },
        },
    },
    "qwen3_omni_moe_multi_replicas_4gpu": {
        "base_config": "qwen3_omni_moe.yaml",
        "async_chunk": True,
        "stages": [
            {
                "stage_id": 0,
                "devices": "0",
                "gpu_memory_utilization": 0.86,
                "max_num_seqs": 6,
                "max_model_len": 32768,
                "mm_processor_cache_gb": 0,
                "load_format": "dummy",
                "default_sampling_params": {"max_tokens": 150, "ignore_eos": False},
            },
            {
                "stage_id": 1,
                "devices": "1,2,3",
                "num_replicas": 3,
                "gpu_memory_utilization": 0.6,
                "max_num_seqs": 2,
                "max_model_len": 32768,
                "load_format": "dummy",
                "default_sampling_params": {"max_tokens": 1000},
            },
            {
                "stage_id": 2,
                "devices": "1,2,3",
                "num_replicas": 3,
                "gpu_memory_utilization": 0.1,
                "max_num_seqs": 2,
                "max_num_batched_tokens": 65536,
                "load_format": "dummy",
                "default_sampling_params": {"max_tokens": 2000},
            },
        ],
    },
    "bagel_multi_replicas_4gpu": {
        "base_config": "bagel.yaml",
        "async_chunk": False,
        "stages": [
            {
                "stage_id": 0,
                "devices": "0",
                "max_num_seqs": 6,
                "max_num_batched_tokens": 16384,
                "gpu_memory_utilization": 0.45,
                "load_format": "dummy",
                "default_sampling_params": {
                    "temperature": 0.4,
                    "top_p": 0.9,
                    "top_k": 1,
                    "max_tokens": 256,
                    "detokenize": False,
                },
            },
            {
                "stage_id": 1,
                "devices": "1,2,3",
                "num_replicas": 3,
                "max_num_seqs": 1,
                "enforce_eager": True,
                "gpu_memory_utilization": 0.7,
                "load_format": "dummy",
                "default_sampling_params": {
                    "seed": 42,
                    "num_inference_steps": 2,
                    "guidance_scale": 0.0,
                    "height": 512,
                    "width": 512,
                },
            },
        ],
    },
    "bagel": {
        "base_config": "bagel.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 3,
                "gpu_memory_utilization": 0.48,
            },
            {
                "stage_id": 1,
                "max_num_seqs": 1,
            },
        ],
    },
    "bagel_think": {
        "base_config": "bagel_think.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 3,
                "gpu_memory_utilization": 0.45,
            },
            {
                "stage_id": 1,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.5,
            },
        ],
    },
    "bagel_single_stage": {
        "base_config": "bagel_single_stage.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
            },
        ],
    },
    "bagel_mooncake": {
        "base_config": "bagel.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.48,
                "output_connectors": {"to_stage_1": "mooncake_connector"},
            },
            {
                "stage_id": 1,
                "max_num_seqs": 1,
                "input_connectors": {"from_stage_0": "mooncake_connector"},
            },
        ],
        "connectors": {
            "mooncake_connector": {
                "name": "MooncakeConnector",
                "extra": {
                    "host": "${MOONCAKE_HOST}",
                    "metadata_server": "http://${MOONCAKE_HOST}:${MOONCAKE_HTTP_PORT}/metadata",
                    "master": "${MOONCAKE_HOST}:${MOONCAKE_RPC_PORT}",
                    "segment": 64000000,
                    "localbuf": 64000000,
                    "proto": "tcp",
                },
            },
        },
    },
    "ming_flash_omni": {
        "base_config": "ming_flash_omni.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.74,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "mm_processor_cache_gb": 0,
                "skip_mm_profiling": True,
                "enable_flashinfer_autotune": False,
                "load_format": "dummy",
                "default_sampling_params": {
                    "temperature": 0.0,
                    "max_tokens": 100,
                },
            },
            {
                "stage_id": 1,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.18,
                "load_format": "dummy",
            },
        ],
    },
    "ming_flash_omni_thinker_only": {
        "base_config": "ming_flash_omni_thinker_only.yaml",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.9,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "mm_processor_cache_gb": 0,
                "skip_mm_profiling": True,
                "enable_flashinfer_autotune": False,
                "load_format": "dummy",
                "default_sampling_params": {
                    "temperature": 0.4,
                    "max_tokens": 100,
                },
            },
        ],
    },
    # All three Qwen2.5-Omni stages on ONE card, for single-card CI lanes.
    # Validated on an Arc Pro B60 (24 GiB) with Qwen2.5-Omni-3B: the per-stage
    # utils sum to 0.85 of the card and left 4.98 GiB of thinker KV and
    # 2.92 GiB of talker KV. The 7B thinker needs 16.78 GiB of weights on its
    # own, so that size still needs the two-card deploy.
    "qwen2_5_omni_1card": {
        "base_config": "qwen2_5_omni.yaml",
        "async_chunk": False,
        "stages": [
            {
                "stage_id": 0,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.45,
                "enforce_eager": True,
                "skip_mm_profiling": True,
                "mm_processor_cache_gb": 0,
                "devices": "0",
                "default_sampling_params": {"max_tokens": 128},
            },
            {
                "stage_id": 1,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.25,
                "enforce_eager": True,
                "skip_mm_profiling": True,
                "devices": "0",
            },
            {
                "stage_id": 2,
                "max_model_len": 16384,
                "max_num_batched_tokens": 16384,
                "max_num_seqs": 1,
                "gpu_memory_utilization": 0.15,
                "enforce_eager": True,
                "enable_flashinfer_autotune": False,
                "async_scheduling": False,
                "devices": "0",
            },
        ],
        # The base config's own platforms: section puts the talker and code2wav
        # on device 1 and raises the utils (0.9/0.5/0.3), which is the two-card
        # XPU deploy. Re-pin them here so the single-card layout survives the
        # platform merge.
        "platforms": {
            "xpu": {
                "stages": [
                    {"stage_id": 0, "gpu_memory_utilization": 0.45, "enforce_eager": True, "devices": "0"},
                    {
                        "stage_id": 1,
                        "gpu_memory_utilization": 0.25,
                        "enforce_eager": True,
                        "devices": "0",
                        "env": {"VLLM_XPU_USE_SAMPLER_KERNEL": "0"},
                    },
                    {"stage_id": 2, "gpu_memory_utilization": 0.15, "devices": "0"},
                ],
            },
        },
    },
    # Single-stage thinker-only topology for the abort test.
    "qwen2_5_omni_thinker_only": {
        "async_chunk": False,
        "pipeline": "qwen2_5_omni_thinker_only",
        "stages": [
            {
                "stage_id": 0,
                "max_num_seqs": 1,
                # Tuned for the heavier rebased stack (vLLM v0.23.1rc1 + torch 2.11 + CUDA 13
                # + flashinfer) on a 24 GiB L4: the 16.78 GiB model weights + non-KV overhead
                # + a 16384-token activation peak left 0 KV cache at util 0.85 (build 2354
                # OOM). The abort test only needs the engine to init, so a smaller batched-
                # token budget is fine; outputs are unaffected (chunked prefill is on).
                "gpu_memory_utilization": 0.90,
                "enforce_eager": True,
                "enable_prefix_caching": False,
                "max_num_batched_tokens": 2048,
                "max_model_len": 16384,
                "skip_mm_profiling": True,
                "mm_processor_cache_gb": 0,
                "devices": "0",
                "default_sampling_params": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_tokens": 128,
                    "seed": 42,
                    "repetition_penalty": 1.1,
                },
            },
        ],
    },
    # Standalone TP2 eager turn CI deploy (decoupled from minicpmo_5_5_audio.yaml
    # so CUDA duplex Talker graphs, speculative decoding, and duplex session
    # caps cannot leak into turn E2E or Seed-TTS C16 perf runs).
    "minicpmo_5_5_turn": {
        "pipeline": "minicpmo_5_5_turn",
        "session_mode": "turn",
        "async_chunk": True,
        "trust_remote_code": True,
        "enable_prefix_caching": False,
        "dtype": "bfloat16",
        "connectors": {
            "connector_of_shared_memory": {
                "name": "SharedMemoryConnector",
                "extra": {
                    "connector_get_sleep_s": 0.01,
                    "connector_get_max_wait_first_chunk": 3000,
                    "connector_get_max_wait": 300,
                    "codec_first_chunk_frames": 50,
                    "codec_chunk_frames": 50,
                    "codec_left_context_frames": 3,
                    "token2wav_n_timesteps": 10,
                    "token2wav_cfg_rate": 0.25,
                },
            },
        },
        "stages": [
            {
                "stage_id": 0,
                "devices": "0,1",
                "tensor_parallel_size": 2,
                "max_num_seqs": 16,
                "max_model_len": 4096,
                "max_num_batched_tokens": 8192,
                "gpu_memory_utilization": 0.67,
                "enforce_eager": True,
                "compilation_config": {"custom_ops": ["all"]},
                "async_scheduling": False,
                "enable_flashinfer_autotune": False,
                "mamba_ssm_cache_dtype": "float32",
                "mm_encoder_tp_mode": "data",
                "attention_config": {"flash_attn_version": 2},
                "limit_mm_per_prompt": {"image": 1, "audio": 1},
                "hf_overrides": {
                    "text_config": {
                        "architectures": ["Qwen3_5MoeForCausalLM"],
                    },
                },
                "default_sampling_params": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_tokens": 512,
                    "repetition_penalty": 1.0,
                    "detokenize": True,
                },
            },
            {
                "stage_id": 1,
                "devices": "0",
                "max_num_seqs": 16,
                "max_model_len": 4096,
                "max_num_batched_tokens": 8192,
                "gpu_memory_utilization": 0.15,
                "enforce_eager": True,
                "output_connectors": {"to_stage_2": "connector_of_shared_memory"},
                "hf_overrides": {
                    "rope_parameters": {"rope_type": "default"},
                    "text_config": {"rope_parameters": {"mrope_section": None}},
                },
                "default_sampling_params": {
                    "temperature": 0.65,
                    "top_p": 1.0,
                    "top_k": -1,
                    "repetition_penalty": 1.05,
                    "min_tokens": 0,
                    "max_tokens": 4096,
                    "seed": 42,
                    "detokenize": False,
                },
            },
            {
                "stage_id": 2,
                "devices": "1",
                "max_num_seqs": 16,
                "gpu_memory_utilization": 0.18,
                "enforce_eager": True,
                "enable_chunked_prefill": False,
                "max_num_batched_tokens": 65536,
                "max_model_len": 65536,
                "input_connectors": {"from_stage_1": "connector_of_shared_memory"},
                "default_sampling_params": {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "top_k": -1,
                    "max_tokens": 65536,
                    "detokenize": True,
                },
            },
        ],
        "platforms": {
            # Size NPU KV pools for max_num_seqs=16 (Seed-TTS C16 Ready perf) while
            # staying within two 64 GiB 910B2/A3 cards: Thinker (TP2, ~36.5 GiB/rank
            # weights + 4 GiB hybrid GDN/GQA KV) and Talker (~0.85 GiB weights +
            # 2 GiB KV ~= 2,184 tokens/seq at C16) avoid Stage-0 preemption aborts.
            "npu": {
                "stages": [
                    {
                        "stage_id": 0,
                        "max_num_batched_tokens": 2048,
                        "gpu_memory_utilization": 0.72,
                        "kv_cache_memory_bytes": 4294967296,
                        "attention_config": {},
                        "compilation_config": _npu_eager_compilation_config(),
                        "skip_mm_profiling": True,
                        "renderer_num_workers": 1,
                    },
                    {
                        "stage_id": 1,
                        "async_scheduling": False,
                        "max_num_batched_tokens": 2048,
                        "max_logprobs": 0,
                        "kv_cache_memory_bytes": 2147483648,
                        "compilation_config": _npu_eager_compilation_config(),
                    },
                    {
                        "stage_id": 2,
                        "async_scheduling": False,
                        "compilation_config": _npu_eager_compilation_config(),
                    },
                ],
            },
        },
    },
    # Single-stage TP2 eager Thinker-only duplex deploy for Ascend NPU CI.
    "minicpmo_5_5_duplex_thinker_npu": {
        "pipeline": "minicpmo_5_5_thinker_only",
        "session_mode": "duplex",
        "async_chunk": False,
        "trust_remote_code": True,
        "enable_prefix_caching": False,
        "dtype": "bfloat16",
        "duplex_session": {
            "max_sessions": 2,
            "collect_stats": True,
            "max_pending_output_bytes_per_session": 8388608,
        },
        "stages": [
            {
                "stage_id": 0,
                "devices": "0,1",
                "tensor_parallel_size": 2,
                "max_num_seqs": "${duplex_session.max_sessions}",
                "max_model_len": 8192,
                "max_num_batched_tokens": 2048,
                "gpu_memory_utilization": 0.72,
                "kv_cache_memory_bytes": 1610612736,
                "enforce_eager": True,
                "async_scheduling": False,
                "mamba_ssm_cache_dtype": "float32",
                "mm_encoder_tp_mode": "data",
                "attention_config": {},
                "compilation_config": _npu_eager_compilation_config(),
                "limit_mm_per_prompt": {"image": 1, "audio": 1, "video": 0},
                "skip_mm_profiling": True,
                "renderer_num_workers": 1,
                "default_sampling_params": {
                    "temperature": 0.7,
                    "top_p": 0.8,
                    "top_k": 100,
                    "max_tokens": 20,
                    "repetition_penalty": 1.05,
                    "detokenize": True,
                },
                "hf_overrides": {
                    "duplex_audio_encoder_cuda_graph_batch_sizes": [],
                    "duplex_overlap_encoders": False,
                    "duplex_audio_encoder_pinned_h2d": False,
                },
            },
        ],
    },
}


def _materialize_ci_overlay(model_type: str) -> Path:
    import yaml

    if model_type not in _CI_OVERLAYS:
        raise KeyError(f"No CI overlay registered for {model_type!r}. Available: {sorted(_CI_OVERLAYS)}")

    _CI_GENERATED_DIR.mkdir(parents=True, exist_ok=True)
    out = _CI_GENERATED_DIR / f"{model_type}.yaml"

    overlay = {**_CI_OVERLAYS[model_type]}
    base = overlay.get("base_config")
    if base:
        overlay["base_config"] = str(_DEPLOY_DIR / base)

    # Other pytest workers may read this path while regenerating the overlay.
    fd, tmp_path = tempfile.mkstemp(dir=_CI_GENERATED_DIR, suffix=".yaml")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            yaml.safe_dump(overlay, f, sort_keys=False)
        os.replace(tmp_path, out)
    finally:
        Path(tmp_path).unlink(missing_ok=True)
    return out


def get_stage_entries(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Return the ``stages`` list from a new-schema deploy config dict.

    Raises ``ValueError`` when the top-level ``stages`` key is missing.
    """
    stages = cfg.get("stages")
    if stages is None:
        raise ValueError("Deploy config missing top-level 'stages'")
    return list(stages)


def load_stage_ids(resolved_config: dict[str, Any]) -> list[int]:
    """Return ``stage_id`` values from a resolved deploy config dict."""
    stage_ids = [stage["stage_id"] for stage in get_stage_entries(resolved_config) if "stage_id" in stage]
    if not stage_ids:
        raise ValueError("No stage IDs found in resolved config")
    return stage_ids


def load_stage_replica_counts(resolved_config: dict[str, Any]) -> dict[int, int]:
    """Return ``{stage_id: num_replicas}`` from flat stage entries (default 1)."""
    replica_counts: dict[int, int] = {}
    for stage in get_stage_entries(resolved_config):
        stage_id = stage.get("stage_id")
        if stage_id is None:
            continue
        replica_counts[int(stage_id)] = max(1, int(stage.get("num_replicas", 1)))
    return replica_counts


def get_deploy_config_path(rel_path: str) -> str:
    """Resolve a deploy yaml; ``ci/<model>.yaml`` materializes from ``_CI_OVERLAYS``."""
    if rel_path.startswith("ci/") and rel_path.endswith(".yaml"):
        model_type = rel_path[len("ci/") : -len(".yaml")]
        if model_type in _CI_OVERLAYS:
            return str(_materialize_ci_overlay(model_type))
    return str(_DEPLOY_DIR / rel_path)


def get_deploy_config_stage(rel_path: str, stage_id: int) -> dict[str, Any]:
    """Return one stage entry from a deploy yaml by ``stage_id``."""
    with open(get_deploy_config_path(rel_path), encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    for stage in get_stage_entries(cfg):
        if stage.get("stage_id") == stage_id:
            return stage
    raise KeyError(f"No stage_id={stage_id} in deploy config {rel_path!r}")


def get_deploy_duplex_max_sessions(rel_path: str) -> int:
    """Return the duplex session capacity a deploy yaml admits.

    Loads through ``load_deploy_config`` so ``base_config`` merging and
    ``DuplexSessionRuntimeConfig`` defaults stay in lockstep with the server
    instead of being re-implemented here.
    """
    return load_deploy_config(get_deploy_config_path(rel_path)).duplex_session.max_sessions


def _stage_ids_from_deploy_yaml(stage_config_path: str) -> list[int]:
    """Return all stage IDs, including stages inherited through ``base_config``."""
    cfg = resolve_deploy_yaml(stage_config_path)
    try:
        return load_stage_ids(cfg)
    except ValueError as exc:
        raise ValueError(f"Deploy YAML missing top-level 'stages': {stage_config_path}") from exc


def _add_dummy_load_format(
    stage_config_path: str | None,
    run_level: str,
) -> str | None:
    """For ``core_model`` runs, patch every stage in the deploy YAML to ``load_format: dummy``."""
    if run_level != "core_model" or stage_config_path is None:
        return stage_config_path
    stage_ids = _stage_ids_from_deploy_yaml(stage_config_path)
    return modify_stage_config(
        stage_config_path,
        updates={"stages": {stage_id: {"load_format": "dummy"} for stage_id in stage_ids}},
    )


def _delete_dummy_load_format(
    stage_config_path: str | None,
    run_level: str,
) -> str | None:
    """For ``advanced_model`` / ``full_model``, strip ``load_format: dummy`` so real weights load."""
    if run_level not in {"advanced_model", "full_model"} or stage_config_path is None:
        return stage_config_path
    cfg = resolve_deploy_yaml(stage_config_path)
    try:
        stages = get_stage_entries(cfg)
    except ValueError as exc:
        raise ValueError(f"Deploy YAML missing top-level 'stages': {stage_config_path}") from exc

    deletes: dict[int, list[str]] = {}
    for stage in stages:
        stage_id = stage.get("stage_id")
        if stage_id is None:
            continue
        if stage.get("load_format") == "dummy":
            deletes[stage_id] = ["load_format"]

    if not deletes:
        return stage_config_path

    return modify_stage_config(
        stage_config_path,
        deletes={"stages": deletes},
    )


def stage_config_path_for_run_level(stage_config_path: str | None, run_level: str) -> str | None:
    """Apply run-level deploy YAML tweaks for weight loading (dummy vs real)."""
    if run_level in {"advanced_model", "full_model"}:
        return _delete_dummy_load_format(stage_config_path, run_level)
    return _add_dummy_load_format(stage_config_path, run_level)


__all__ = [
    "get_deploy_config_path",
    "get_deploy_config_stage",
    "get_deploy_duplex_max_sessions",
    "get_stage_entries",
    "load_stage_ids",
    "load_stage_replica_counts",
    "modify_stage_config",
    "stage_config_path_for_run_level",
]
